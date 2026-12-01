# 案例研究：优化 Transformer
:label:`sec_fast_transformer`

本章的每一节都孤立地找出了拖慢训练步骤的一个原因及其对应的改进措施：主机调度开销、小内核带来的内存流量、过宽的数值格式，以及单 GPU 边界。真实的训练步骤会同时受到其中多个因素的影响，消除一个会将瓶颈转移到其余因素上。这里我们像实践者一样选取单个模型，追问它的训练步骤能快多少——以及应当以何种顺序应用这些改动。

模型是 :numref:`sec_gpt` 的 GPT，宽度加倍到 512（1900 万参数）。在 64 个 128 字节窗口（$8{,}192$ 个词元）上的一次训练步骤约执行 $6 \times 1.9 \times 10^{7} \times 8{,}192 \approx 9 \times 10^{11}$ 次 FLOPs：前向传播中每个参数、每个词元 2 次，反向传播中 4 次。在 RTX 4090（bf16 下 $165\text{ TFLOP/s}$）上，这些运算所需时间不足 $6\text{ ms}$。使用 AdamW 的普通 fp32 步骤约需 $25\text{ ms}$。仅数值格式一项就占这 $19\text{ ms}$ 差距中的约 $6\text{ ms}$（tf32 张量核心的运行速率是 bf16 的一半，需要 $11\text{ ms}$）；其余约 $13\text{ ms}$ 则是张量核心低于峰值运行或完全闲置的时间。

我们沿用 :numref:`sec_perf_model` 的方法：计数、预测、测量，并解释差异。在每项改动之前，前一步骤的剖析结果给出了该改动可获得的收益上界；改动之后，我们进行对比。每项改动都在之前改动的基础上累积测量。本节最后检查最快的步骤是否仍能正常训练模型，并交代其剩余时间的去向。

```{.python .input #fast-transformer-setup}
%%tab jax
# Let XLA overlap collectives with computation. JAX reads XLA_FLAGS once,
# when it starts, so this cell runs before the imports. Our outputs come
# from a run with three more settings in the environment, which you set
# before starting: --xla_gpu_enable_triton_gemm=false in XLA_FLAGS, so that
# XLA calls cuBLAS for the matrix products (the Triton kernels it would
# generate run the products of the large minibatches more slowly on the
# RTX 4090); NCCL_LOCAL_REGISTER=0, since NCCL's buffer registration fails
# on GPUs without peer-to-peer access and would print a warning at every
# collective; and XLA_PYTHON_CLIENT_ALLOCATOR=vmm, which maps each array
# into one contiguous range: the fp32 step of the training check needs
# about 13 GiB in one piece after many other arrays have come and gone.
import os
os.environ['XLA_FLAGS'] = (os.environ.get('XLA_FLAGS', '') +
                           ' --xla_gpu_enable_latency_hiding_scheduler=true')
```

```{.python .input #fast-transformer-case-study-making-a-transformer-fast}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #fast-transformer-case-study-making-a-transformer-fast}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #fast-transformer-case-study-optimizing-a-transformer-1}
%%tab jax
import re
from jax.sharding import NamedSharding, PartitionSpec as P
```

```{.python .input #fast-transformer-case-study-optimizing-a-transformer-1}
%%tab pytorch
import os
import re
from torch.utils.checkpoint import checkpoint
```

```{.python .input #fast-transformer-case-study-optimizing-a-transformer-2}
%%tab pytorch
torch.set_float32_matmul_precision('high')  # fp32 products on tf32 cores
# Detach PyTorch's profiler from the GPU when a profile ends; without this,
# every kernel launch after the first profile stays about 30% slower
os.environ['TEARDOWN_CUPTI'] = '1'
```

## 实验设置
:label:`subsec_ft-subject`

本节中的每项改动都用同一种测量来评判，因此模型、数据和吞吐量基准测试在全节中保持不变。

### 模型与数据

我们训练 `d2l.GPT`（:numref:`sec_gpt`）：六个 pre-norm 块，每块八个注意力头，旋转位置编码、RMSNorm、SwiGLU，且输入嵌入与输出层绑定。数据是在 256 字节词表上以随机偏移抽取的 WikiText-103 的 128 字节窗口（`d2l.WikiText103`，:numref:`sec_test_models`）。

我们把宽度从 256 加倍到 512，使矩阵乘法稳稳落在计算受限区间（:numref:`sec_perf_model`）。将 $n \times d$ 的激活矩阵乘以 $d \times d'$ 的权重矩阵执行 $2ndd'$ 次 FLOPs 并搬运 $b(nd + dd' + nd')$ 字节（每元素 $b$ 字节）。对 $n = 8{,}192$ 个词元、宽度 $d = 512$ 而言，块投影在 tf32 下达到 $125\text{--}185\text{ FLOP/byte}$（$b = 4$），在 bf16 下达到 $250\text{--}370\text{ FLOP/byte}$（$b = 2$），远高于 RTX 4090 的屋脊点（tf32 为 $82\text{ FLOP/byte}$，bf16 为 $164\text{ FLOP/byte}$）。因此更快的数值格式能直接缩短这些乘法。在宽度 256 时它们恰好横跨屋脊点（练习 :exref:`ex_ft-width`）。

270 MB 的训练语料以扁平字节数组的形式装得进 GPU 内存。下一个单元把它放到 GPU 上，定义 `windows` 直接在设备上采样小批量而无需主机传输，并构建模型。

```{.python .input #fast-transformer-the-subject-1}
%%tab pytorch
device = d2l.try_gpu()
data = d2l.WikiText103(batch_size=64, num_steps=128)
corpus = torch.tensor(data.train, device=device)  # One byte per token

def windows(corpus, batch_size, num_steps=128):  #@save
    """Endless minibatches of windows at random offsets, each position with
    the next byte as its target."""
    offsets = torch.arange(num_steps + 1, device=corpus.device)
    while True:
        starts = torch.randint(len(corpus) - num_steps, (batch_size, 1),
                               device=corpus.device)
        W = corpus[starts + offsets].long()
        yield W[:, :-1], W[:, 1:]

model = d2l.GPT(len(data.vocab), num_hiddens=512).to(device)
num_params = d2l.num_params(model)
print(f'{num_params / 1e6:.1f}M parameters, '
      f'{len(corpus) / 1e6:.0f}M training bytes on the GPU')
```

```{.python .input #fast-transformer-the-subject-1}
%%tab jax
data = d2l.WikiText103(batch_size=64, num_steps=128)
corpus = jnp.asarray(data.train)  # One byte per token

def windows(corpus, batch_size, num_steps=128, *, sharding=None):  #@save
    """Endless minibatches of windows at random offsets, each position with
    the next byte as its target; `sharding` spreads them over devices."""
    offsets = jnp.arange(num_steps + 1)
    while True:
        starts = jax.random.randint(d2l.get_key(), (batch_size, 1), 0,
                                    len(corpus) - num_steps)
        if sharding is not None:
            starts = jax.device_put(starts, sharding)
        W = corpus[starts + offsets].astype(jnp.int32)
        yield W[:, :-1], W[:, 1:]

model = d2l.GPT(len(data.vocab), num_hiddens=512,
                rngs=nnx.Rngs(d2l.get_key()))
num_params = d2l.num_params(model)
print(f'{num_params / 1e6:.1f}M parameters, '
      f'{len(corpus) / 1e6:.0f}M training bytes on the GPU')
```

按每参数 16 字节计（权重、梯度与两个 Adam 矩），19M 参数的训练状态只占 $0.3\text{ GiB}$，既不需要梯度累积也不需要分片（:numref:`sec_memory_precision`、:numref:`sec_sharding`）。把语料保留在 GPU 上还将训练步骤与输入流水线隔离开来（:numref:`sec_hardware`）。

### 吞吐量测量

我们以每秒词元数端到端地测量训练吞吐量，包括小批量采样、前向与反向传播，以及优化器更新：

| 设置 | 值 |
|:--|:--|
| 硬件 | 4 块 RTX 4090 GPU 中的 1 块（2 块与 4 块用于数据并行） |
| 模型 | `d2l.GPT`：6 个块、宽度 512、8 个头、字节词表、上下文 128 |
| 数据 | 每步在 GPU 上随机抽取的 WikiText-103 的 128 字节窗口 |
| 优化器 | AdamW（$\text{lr} = 10^{-3}$，权重衰减 $0.01$） |
| 精度 | fp32 配 tf32 矩阵乘法，直到引入 bf16 |
| 计时 | `d2l.Benchmark`：20 步预热，然后在设备同步之间取 3 个 50 步的窗口 |
| 结果 | 3 个窗口的中位数 tokens/s、相对上一个保留配置的比值，以及窗口相对散布 |

`tokens_per_second` 通过 `d2l.Benchmark`（:numref:`sec_perf_model`）执行这些规则。`record` 存储每个结果，并打印它相对上一个保留配置的加速比，以及三个测量窗口间的相对散布（$\text{range} / \text{median}$）。以 `kept=False` 传入的配置作为分支存储，后续配置不会在其上继续叠加。

```{.python .input #fast-transformer-the-subject-2}
%%tab pytorch, jax
def tokens_per_second(step, batches, warmup=20, repeats=50, num_windows=3):
    """Median training throughput of `step` on minibatches drawn from
    `batches`, over `num_windows` timed windows of `repeats` steps each, and
    the spread of the windows (largest minus smallest) relative to it."""
    X, _ = next(batches)
    speeds = [math.prod(X.shape) / d2l.Benchmark(
                  lambda: step(*next(batches)), warmup if i == 0 else 0,
                  repeats).time for i in range(num_windows)]
    return np.median(speeds), np.ptp(speeds) / np.median(speeds)

results, branches = {}, {}
def record(name, measured, kept=True):
    """Store a measured throughput and print it with its ratio to the last
    kept configuration and the spread of its windows; a configuration that
    is not kept is stored in `branches`."""
    speed, spread = measured
    previous = list(results.values())[-1] if results else speed
    (results if kept else branches)[name] = speed
    print(f'{name}: {speed:,.0f} tokens/s ({speed / previous:.2f}x), '
          f'windows within {spread:.1%}')
```

包含大量主机工作的步骤对后台主机活动敏感，其窗口散布比已编译或已被图捕获的步骤更宽。由于日常主机负载的波动大于单次运行中相邻窗口间的差异，我们只把加速比读到小数点后一位，并且只有当剖析结果预测了某百分之几的小幅收益时才采信它。

## 单块 GPU
:label:`subsec_ft-rungs`

我们首先在单块 GPU 上优化训练步骤，一次一项改动，从 :numref:`sec_gpt` 的基线实现出发。

### 基线
:label:`subsec_ft-baseline`

基线是 :numref:`sec_gpt` 配 AdamW 的标准训练步骤：前向传播、交叉熵损失、反向传播与参数更新。

:begin_tab:`pytorch`
该步骤以即时（eager）方式运行：Python 和 autograd 将每个前向与反向操作作为单独的内核启动来调度，而 AdamW（`fused=True`）用少数几个融合内核更新所有参数与矩。`make_step` 把训练步骤打包起来；它的 `forward` 与 `bf16` 参数为后面小节中的改动提供支持。
:end_tab:

:begin_tab:`jax`
`train_step` 与 `d2l.train_steps` 一样用 `nnx.jit` 编译（:numref:`sec_test_models`）。它以模型和优化器为参数，从 fp32 logits 计算交叉熵损失。
:end_tab:

```{.python .input #fast-transformer-rung-0-baseline-profiled}
%%tab pytorch
def make_step(model, forward=None, bf16=False, warmup=0):  #@save
    """An AdamW training step of `model` on a minibatch (X, Y); `forward`
    replaces the model's forward pass, `bf16` turns on autocast, and a
    `warmup` > 0 raises the learning rate linearly to 1e-3 over as many
    steps."""
    forward = model if forward is None else forward
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3,
                                  weight_decay=0.01, fused=True)
    if warmup:
        schedule = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda i: min(1, (i + 1) / warmup))
    def step(X, Y):
        with torch.autocast('cuda', torch.bfloat16, enabled=bf16):
            loss = F.cross_entropy(forward(X).flatten(0, 1), Y.flatten())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if warmup:
            schedule.step()
        return loss
    return step

step = make_step(model)
record('baseline', tokens_per_second(step, windows(corpus, 64)))
```

```{.python .input #fast-transformer-rung-0-baseline-profiled}
%%tab jax
def train_step(model, optimizer, X, Y):
    """Loss, gradients, and AdamW update for one minibatch."""
    def loss_fn(model):
        logits = model(X).astype(jnp.float32)
        return optax.softmax_cross_entropy_with_integer_labels(
            logits, Y).mean()
    loss, grads = nnx.value_and_grad(loss_fn)(model)
    optimizer.update(model, grads)
    return loss

adamw = optax.adamw(1e-3, weight_decay=0.01)
optimizer = nnx.Optimizer(model, adamw, wrt=nnx.Param)
jit_step = nnx.jit(train_step)
step = lambda X, Y: jit_step(model, optimizer, X, Y)
record('baseline', tokens_per_second(step, windows(corpus, 64)))
```

正如预期，由于每步的主机工作，基线窗口的散布比后面的配置大约宽十倍。要了解步骤把时间花在了哪里，`profile` 用 `d2l.kernel_times` 记录五个步骤，用 `d2l.show_profile`（:numref:`subsec_perf-profiler`）显示分解结果（设备内核总时间与墙钟步骤时间之比、矩阵乘法——含融合注意力内核——所占份额，以及最耗时的内核），并保存剖析结果供最后的账目使用。

```{.python .input #fast-transformer-the-baseline-2}
%%tab pytorch, jax
profiles = {}
def profile(step, batches):
    """Kernel profile of `step`, the configuration recorded last, on
    minibatches drawn from `batches`: printed against the throughput that
    `record` measured, and stored in `profiles` under the same name."""
    name, speed = list(results.items())[-1]
    X, _ = next(batches)
    kernels = d2l.kernel_times(lambda: step(*next(batches)), steps=5)
    d2l.show_profile(kernels, 1e3 * math.prod(X.shape) / speed, rows=4)
    profiles[name] = kernels

profile(step, windows(corpus, 64))
```

设备在整个步骤中几乎一直在运行内核，矩阵乘法约占总时间的三分之二。由于主机基本跟得上，步骤的瓶颈在设备工作。

:begin_tab:`pytorch`
矩阵乘法之外的剩余三分之一分散在许多短内核中（SwiGLU、旋转嵌入、残差加法与 RMSNorm），每个内核都要读写设备内存，因而受内存带宽限制（:numref:`subsec_comp-fusion`）。
:end_tab:

:begin_tab:`jax`
由于 `nnx.jit` 会编译整个步骤，XLA 已经把逐元素操作融合进周围的内核。设备时间中矩阵乘法之外的三分之一用于这些融合内核，它们仍受限于所搬运的字节数。
:end_tab:

### 主机开销与小内核

两项改进措施针对矩阵乘法之外的时间，剖析结果则给出每项可获得的收益上界。该上界是 *Amdahl 定律* :cite:`Amdahl.1967`：若某项改动把步骤中占比 $f$ 的部分加速 $s$ 倍，则整个步骤加速 $1/(1 - f + f/s)$，无论 $s$ 多大都不会超过 $1/(1 - f)$。应用于这两项改进：

1. *降低主机开销* 针对设备等待主机时的空闲间隙（:numref:`sec_perf_model`）；其加速比受步骤中空闲比例的约束。
2. *核融合* 把受带宽限制的逐元素内核链合并，使中间数组留在片上；其加速比受非矩阵乘法的设备时间约束。

:begin_tab:`pytorch`
我们的基线处于第二种情形：GPU 在步骤中只有百分之几的空闲，而非矩阵乘法内核在 $24.5\text{ ms}$ 设备时间中占 $8.8\text{ ms}$。即便编译能消除所有非矩阵乘法内核与空闲间隙，步骤也只会缩短到 $15.6\text{ ms}$ 的矩阵乘法——至多 $1.6\times$ 的加速。`torch.compile`（:numref:`sec_compilation`）在前向与反向传播间融合逐元素操作，同时保持矩阵乘法与融合的优化器更新不变。传入 `mode='reduce-overhead'` 和 `dynamic=False` 还会捕获静态形状的 CUDA 图（:numref:`subsec_comp-overhead`），既消除现在百分之几的主机空闲时间，也防止随着后面设备执行的缩短主机调度成为瓶颈。首先，我们验证编译后的模型与即时执行的 logits 一致。
:end_tab:

:begin_tab:`jax`
我们的步骤已被 XLA 融合，GPU 在步骤中只有 2% 的时间在等待，因此降低主机工作目前至多带来 2% 的收益。我们仍然要移除它，因为它是每步固定的成本，一旦后面的优化缩短了设备执行时间就会显现出来。每次调用时，`nnx.jit` 都会遍历 Python 模型与优化器对象以提取并更新其中的数组。下面我们在一个空操作函数上用普通 `nnx.jit`、`nnx.jit(..., graph=False)`（树模式）与 `nnx.jit_partial(..., graph=False)`（把模型与优化器状态绑定一次，使每步只传入小批量）来基准测试这一遍历开销。
:end_tab:

```{.python .input #fast-transformer-rungs-each-one-measured-1}
%%tab pytorch
compiled = torch.compile(model, dynamic=False, mode='reduce-overhead')
X, _ = next(windows(corpus, 64))
high = model(X)
error = ((compiled(X) - high).norm() / high.norm()).item()
print(f'relative difference of the compiled logits: {error:.1e}')
assert error < 1e-4
step = make_step(model, compiled)
record('+ compile', tokens_per_second(step, windows(corpus, 64)))
```

```{.python .input #fast-transformer-rungs-each-one-measured-1}
%%tab jax
print(f'{len(jax.tree.leaves(nnx.state((model, optimizer))))} arrays in '
      'the model and the optimizer')
noop = lambda model, optimizer: None
walk, tree = nnx.jit(noop), nnx.jit(noop, graph=False)
bound = nnx.jit_partial(noop, model, optimizer, graph=False)
for name, call in (('nnx.jit', lambda: walk(model, optimizer)),
                   ('nnx.jit, graph=False', lambda: tree(model, optimizer)),
                   ('nnx.jit_partial', bound)):
    seconds = d2l.Benchmark(call, repeats=100).time
    print(f'{name}: {1e3 * seconds:.2f} ms per call that does nothing')
```

:begin_tab:`pytorch`
编译后的 logits 在四位有效数字内一致（差异来自融合内核内部重排的 fp32 舍入，并被 tf32 矩阵乘法放大）。吞吐量提升超过 10%，远在 $1.6\times$ 的上界之内。
:end_tab:

:begin_tab:`jax`
通过 `nnx.jit` 的空操作调用要耗费近 $9\text{ ms}$ 的主机时间，超过步骤设备时间的三分之一。只有当主机一直领先于设备时，这笔开销才会被掩盖；改用树遍历可去掉其中大部分，而用 `nnx.jit_partial` 绑定则几乎消除其余全部。接下来，我们验证 `nnx.jit_partial` 产生的损失与权重更新与 `nnx.jit` 完全一致。
:end_tab:

```{.python .input #fast-transformer-host-overhead-1}
%%tab jax
twin = nnx.clone((model, optimizer))  # Equal states for the check
step = nnx.jit_partial(train_step, model, optimizer, graph=False)
X, Y = next(windows(corpus, 64))
loss, twin_loss = step(X, Y), jit_step(*twin, X, Y)
gaps = jax.tree.map(lambda a, b: jnp.abs(a - b).max(),
                    nnx.state(model, nnx.Param), nnx.state(twin[0], nnx.Param))
gap = max(float(g) for g in jax.tree.leaves(gaps))
print(f'losses {loss:.4f} and {twin_loss:.4f}, largest difference of the '
      f'updated weights {gap:.1e}')
assert gap < 1e-6
record('+ jit_partial', tokens_per_second(step, windows(corpus, 64)))
```

:begin_tab:`jax`
更新后的权重完全一致，吞吐量提升约 1%，在 2% 的上界与基线噪声散布之内。
:end_tab:

第二次剖析显示步骤发生了什么变化：

```{.python .input #fast-transformer-rungs-each-one-measured-5}
%%tab pytorch, jax
profile(step, windows(corpus, 64))
```

设备在几乎整个步骤中保持忙碌，矩阵乘法现在约占设备时间的三分之二或更多。

:begin_tab:`pytorch`
每步设备时间从 $24.5\text{ ms}$ 降到 $22.3\text{ ms}$，内核间间隙消失：Inductor 融合节省了 $2.2\text{ ms}$（非矩阵乘法时间的四分之一），而 CUDA 图重放关闭了约 $1\text{ ms}$ 的主机启动间隙。
:end_tab:

:begin_tab:`jax`
设备内核时间不变，因为 `nnx.jit_partial` 只降低了主机侧的调度开销。
:end_tab:

### 降低精度
:label:`subsec_ft-precision`

在 GPU 繁忙、矩阵乘法主导设备时间之后，下一步就是加速矩阵乘法。从 tf32 切换到 bf16 使 RTX 4090 张量核心的峰值吞吐量翻倍到 $165\text{ TFLOP/s}$，并把 bf16 激活的内存占用减半（:numref:`sec_memory_precision`）。若矩阵乘法占步骤的 $f \in [2/3, 0.7]$ 且只有它们速度翻倍，步骤就缩短为原来的 $1 - f/2$——约 $1.5\times$ 的加速（若非矩阵乘法内核也少搬一半字节，则趋向 $2\times$）。

我们采用 :numref:`subsec_mp-mixed` 的混合精度方案：矩阵乘法（含注意力）与中间的逐元素操作以 bf16 运行，而主权重、梯度、Adam 矩、归一化、损失与残差流保持 fp32（把残差流留在 fp32 可防止小的块更新在 bf16 的 8 位尾数中被舍入掉）。由于 bf16 与 fp32 的指数范围相同，无需损失缩放。在计时之前，我们验证 bf16 前向传播与 fp32 logits 在 bf16 精度（约 1%）内一致。

:begin_tab:`pytorch`
`torch.autocast` 按操作应用混合精度（:numref:`sec_numerics`），把矩阵乘法与注意力的输入转为 bf16，而嵌入、归一化、残差流与损失的 softmax 保持 fp32。
:end_tab:

:begin_tab:`jax`
`d2l.to_bf16`（:numref:`subsec_mp-mixed`）在线性层上设置 `dtype=jnp.bfloat16`，而让 `param_dtype` 和所有其他层（嵌入、归一化与绑定的输出投影）保持 fp32。
:end_tab:

```{.python .input #fast-transformer-rungs-each-one-measured-2}
%%tab pytorch
X, _ = next(windows(corpus, 64))
with torch.autocast('cuda', torch.bfloat16):
    low = compiled(X).float()
high = compiled(X)
error = ((low - high).norm() / high.norm()).item()
print(f'relative difference of the bf16 logits: {error:.1e}')
assert error < 0.01
step = make_step(model, compiled, bf16=True)
record('+ bf16', tokens_per_second(step, windows(corpus, 64)))
```

```{.python .input #fast-transformer-rungs-each-one-measured-2}
%%tab jax
xla16 = d2l.GPT(len(data.vocab), num_hiddens=512,
                rngs=nnx.Rngs(d2l.get_key()))
nnx.update(xla16, nnx.state(model, nnx.Param))  # The same weights
d2l.to_bf16(xla16)
X, _ = next(windows(corpus, 64))
high = model(X)
error = float(jnp.linalg.norm(xla16(X) - high) / jnp.linalg.norm(high))
print(f'relative difference of the bf16 logits: {error:.1e}')
assert error < 0.01
step = nnx.jit_partial(train_step, xla16,
                       nnx.Optimizer(xla16, adamw, wrt=nnx.Param), graph=False)
record('+ bf16', tokens_per_second(step, windows(corpus, 64)))
```

bf16 的 logits 与 fp32 在 1% 之内一致。

:begin_tab:`pytorch`
吞吐量提升约 $1.75\times$——超过仅凭矩阵乘法占 71% 减半所预测的 $1.55\times$，因为 bf16 GEMM 以更高的利用率运行，且中间的融合内核搬运的是 2 字节的 bf16 激活而非 4 字节的浮点数。值得注意的是，`F.scaled_dot_product_attention` 从基线起就一直在使用融合的 FlashAttention 内核。
:end_tab:

:begin_tab:`jax`
吞吐量提升 $1.45\times$，略低于仅凭矩阵乘法占 65% 减半所预测的 $1.48\times$，说明非矩阵乘法内核并未加速。罪魁之一是注意力：默认情况下，`jax.nn.dot_product_attention` 使用 XLA 的实现，它会在设备内存中物化完整的注意力矩阵（:numref:`sec_attention-at-scale`）。既然激活已是 16 位精度，我们可以切换到 cuDNN 融合的 FlashAttention 内核（`implementation='cudnn'`），它把注意力分数留在片上。
:end_tab:

```{.python .input #fast-transformer-rungs-each-one-measured-9}
%%tab jax
class FusedGPT(d2l.GPT):
    """d2l.GPT with cuDNN's fused attention."""
    class CausalAttention(d2l.GPT.CausalAttention):
        @staticmethod
        def attend(q, k, v):  # cuDNN takes 16-bit inputs only
            return jax.nn.dot_product_attention(q, k, v, is_causal=True,
                                                implementation='cudnn')
```

:begin_tab:`jax`
我们用 `FusedGPT` 实例化 `model16`，参数与之前相同但转换为 bf16，验证其 logits 仍在 1% 内与 fp32 参照 `high` 一致，然后对训练步骤计时：
:end_tab:

```{.python .input #fast-transformer-fused-attention}
%%tab jax
model16 = FusedGPT(len(data.vocab), num_hiddens=512,
                   rngs=nnx.Rngs(d2l.get_key()))
nnx.update(model16, nnx.state(model, nnx.Param))  # The same weights
d2l.to_bf16(model16)
error = float(jnp.linalg.norm(model16(X) - high) / jnp.linalg.norm(high))
print(f'relative difference of the bf16 logits: {error:.1e}')
assert error < 0.01
step = nnx.jit_partial(train_step, model16,
                       nnx.Optimizer(model16, adamw, wrt=nnx.Param),
                       graph=False)
record('+ fused attention', tokens_per_second(step, windows(corpus, 64)))
```

:begin_tab:`jax`
切换到 cuDNN 融合注意力使吞吐量再提升三分之一，同时保持 1% 的 logits 一致性，使 bf16 + 融合注意力的合计加速接近 $2\times$。
:end_tab:

### 更大的小批量

增大小批量规模可将每步的固定成本摊销到更多词元上。由于设备在整个步骤中本已繁忙，只有随参数量而非词元数量增长的设备工作才能被摊销：

- AdamW 读取权重、梯度和两个矩，写入权重和两个矩（fp32 下 $28\text{ bytes/param}$）。
- 混合精度在前向传播中把 fp32 主权重转为 bf16，在反向传播中把 bf16 权重梯度转回 fp32（$12\text{ bytes/param}$）。

合计它们搬运 $40\text{ bytes/param}$，即 $0.76\text{ GB/step}$。按 $1.0\text{ TB/s}$ 的内存带宽计，这部分固定工作约需 $0.75\text{ ms}$——约为批量 64 时 $12\text{--}13\text{ ms}$ bf16 步骤的 $1/16$。把小批量从 64 个窗口扩大 $8\times$ 到 512 个窗口（$65{,}536$ 个词元）可摊销这笔固定成本的 $7/8$，预测约 5% 的吞吐量收益。

即便是单 GPU 上的小幅收益也值得争取，因为数据并行只有在每 GPU 步长时间远长于梯度 allreduce 时才有良好的扩展性（:numref:`subsec_ft-dp`）。但请记住，一旦批量超过临界批量，更大的批量会降低样本效率（:numref:`sec_batch_size`，练习 :exref:`ex_ft-target`）。由于激活内存随批量线性增长，我们还要记录权重与优化器状态之外的峰值内存（:numref:`subsec_mp-measuring`）。

```{.python .input #fast-transformer-rungs-each-one-measured-3}
%%tab pytorch
torch.cuda.reset_peak_memory_stats()
start = torch.cuda.memory_allocated()
record('+ batch 512', tokens_per_second(step, windows(corpus, 512)))
memory = (torch.cuda.max_memory_allocated() - start) / 2**30
print(f'memory beyond weights and optimizer state: {memory:.1f} GiB')
```

```{.python .input #fast-transformer-rungs-each-one-measured-3}
%%tab jax
batches = windows(corpus, 512)
plan = step.lower(*next(batches)).compile().memory_analysis()
record('+ batch 512', tokens_per_second(step, batches))
memory = plan.temp_size_in_bytes / 2**30
print(f'memory beyond weights and optimizer state: {memory:.1f} GiB')
```

在批量 512 下，激活内存约占用 GPU $24\text{ GiB}$ 的三分之一，吞吐量提升百分之几（练习 :exref:`ex_ft-fixed` 在不同批量下把每步固定成本与每词元成本分离开来）。第三次剖析显示批量 512 下的分解结果：

```{.python .input #fast-transformer-larger-minibatches-1}
%%tab pytorch, jax
profile(step, windows(corpus, 512))
```

设备在整个步骤中保持忙碌：矩阵乘法（含融合注意力）占略低于 60% 的时间，而用于 RMSNorm、SwiGLU、旋转嵌入以及 fp32/bf16 转换的受带宽限制的融合内核占其余部分。

### 激活检查点

激活检查点（:numref:`subsec_mp-checkpointing`)通过在前向传播中只保存每个块的输入、在反向传播中重算其内部激活来节省内存。由于批量 512 只用掉三分之一的 GPU 内存，这里无需检查点，它只会拖慢步骤。我们可以用两种方式预测这一减速：

1. *按 FLOP 数计*：重算前向传播使每词元的块运算从 $6$ 升至 $8\text{ FLOPs/param}$，预测为未检查点吞吐量的 $6/8 = 0.75$。
2. *按前向传播计时*：下面我们在批量 512 下单独计时一次前向传播 $t_{\text{fwd}}$，并计算 $1 / (1 + t_{\text{fwd}} / t_{\text{step}})$。

```{.python .input #fast-transformer-activation-checkpointing-1}
%%tab pytorch
X512, _ = next(windows(corpus, 512))  # One minibatch of the last step
with torch.no_grad(), torch.autocast('cuda', torch.bfloat16):
    t_forward = d2l.Benchmark(lambda: compiled(X512)).time
```

```{.python .input #fast-transformer-activation-checkpointing-1}
%%tab jax
X512, _ = next(windows(corpus, 512))  # One minibatch of the last step
forward = nnx.jit_partial(lambda model, X: model(X), model16, graph=False)
t_forward = d2l.Benchmark(lambda: forward(X512)).time
```

将 `t_forward` 与批量 512 下的完整步骤时长 `t_step` 相比，可预测当每个块的前向传播被重复时保留的吞吐量比例 `1 / (1 + t_forward / t_step)`：

```{.python .input #fast-transformer-activation-checkpointing-2}
%%tab pytorch, jax
t_step = 512 * 128 / results['+ batch 512']  # Seconds per step
print(f'forward pass {1e3 * t_forward:.1f} ms of a {1e3 * t_step:.1f} ms '
      f'step: repeating it keeps at least {1 / (1 + t_forward / t_step):.2f} '
      f'of the throughput')
```

两个估计相互吻合：前向传播约占步骤的三分之一，因此重复它应至少保留四分之三的吞吐量（略高一些，因为嵌入与输出投影不做检查点）。现在我们把每个块包进 `Checkpointed`，验证 logits 相等，并测量吞吐量（`kept=False`）与激活内存。

:begin_tab:`pytorch`
`Checkpointed` 调用 `torch.utils.checkpoint.checkpoint`。
:end_tab:

:begin_tab:`jax`
`Checkpointed` 调用 `nnx.remat`。
:end_tab:

```{.python .input #fast-transformer-rungs-each-one-measured-4}
%%tab pytorch
class Checkpointed(nn.Module):
    """A module that keeps only its input for the backward pass."""
    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, X, **kwargs):
        return checkpoint(self.module, X, use_reentrant=False, **kwargs)

remat = d2l.GPT(len(data.vocab), num_hiddens=512).to(device)
remat.load_state_dict(model.state_dict())
remat.blks = nn.ModuleList(Checkpointed(blk) for blk in remat.blks)
assert torch.allclose(remat(X), model(X), atol=1e-6)
step = make_step(remat, torch.compile(remat, dynamic=False,
                                      mode='reduce-overhead'), bf16=True)
with torch.no_grad(), torch.autocast('cuda', torch.bfloat16):
    forward = d2l.kernel_times(lambda: compiled(X512), steps=5)  # Alone
torch.cuda.reset_peak_memory_stats()
start = torch.cuda.memory_allocated()
batches = windows(corpus, 512)
record('+ checkpointing', tokens_per_second(step, batches), kept=False)
memory = (torch.cuda.max_memory_allocated() - start) / 2**30
print(f'memory beyond weights and optimizer state: {memory:.1f} GiB')

def split(kernels):
    """Device ms per step of the matrix products and of all other kernels."""
    products = sum(ms for name, ms in kernels.items()
                   if re.search(d2l.PRODUCT_KERNELS, name, re.I))
    return np.array([products, sum(kernels.values()) - products])

alone = split(forward)
added = (split(d2l.kernel_times(lambda: step(*next(batches)), steps=5))
         - split(profiles['+ batch 512']))
print(f'forward pass alone:  products {alone[0]:4.1f} ms, other kernels '
      f'{alone[1]:4.1f} ms\nadded to the step:   products {added[0]:4.1f} ms, '
      f'other kernels {added[1]:4.1f} ms')
```

```{.python .input #fast-transformer-rungs-each-one-measured-4}
%%tab jax
class Checkpointed(nnx.Module):
    """A module that keeps only its input for the backward pass."""
    def __init__(self, module):
        self.module = module

    def __call__(self, X, **kwargs):
        return nnx.remat(lambda module, X, kwargs: module(X, **kwargs))(
            self.module, X, kwargs)

remat = FusedGPT(len(data.vocab), num_hiddens=512,
                 rngs=nnx.Rngs(d2l.get_key()))
nnx.update(remat, nnx.state(model16, nnx.Param))
remat.blks = nnx.List(Checkpointed(blk) for blk in remat.blks)
d2l.to_bf16(remat)
assert jnp.allclose(remat(X), model16(X), atol=1e-6)
optimizer = nnx.Optimizer(remat, adamw, wrt=nnx.Param)
step = nnx.jit_partial(train_step, remat, optimizer, graph=False)
batches = windows(corpus, 512)
plan = step.lower(*next(batches)).compile().memory_analysis()
record('+ checkpointing', tokens_per_second(step, batches), kept=False)
memory = plan.temp_size_in_bytes / 2**30
print(f'memory beyond weights and optimizer state: {memory:.1f} GiB')
```

检查点把激活内存削减约三分之二，同时保留了高于单独前向传播时间所预测的吞吐量。

:begin_tab:`pytorch`
吞吐量降到 $0.85\times$（高于 $0.77\times$ 的下界）。正如内核拆分所示，重算块的矩阵乘法增加 $14\text{ ms}$（接近包含输出投影在内所有前向乘法的 $17\text{ ms}$），而重算非矩阵乘法内核只增加 $3\text{ ms}$ 而非 $13\text{ ms}$：Inductor 把重算的逐元素操作直接融合进消费它们的反向内核，使其重算在内存流量上几乎免费。
:end_tab:

:begin_tab:`jax`
吞吐量降到 $0.79\times$（高于 $0.76\times$ 的下界），因为 XLA 同样把重算的逐元素工作融合进反向传播（练习 :exref:`ex_ft-remat`）。
:end_tab:

当模型或批量规模会超出设备内存时，检查点必不可少；但这里内存充裕，因此我们不把它纳入后续的配置。

## 数据并行
:label:`subsec_ft-dp`

我们最快的单 GPU 步骤让机器四块 RTX 4090 中的三块闲置。在多 GPU 上运行之前，我们用 :numref:`subsec_mg-accounting` 的成本模型预测数据并行的加速比。

### 预测的加速比

在数据并行（:numref:`sec_multi_gpu`）中，$k$ 块 GPU 各持有一份模型副本，在自己的小批量上计算梯度，并通过把 $S$ 字节的梯度分成 $c$ 个桶做 allreduce 来求和：

$$
t_{\textrm{compute}}(B/k) + c\,\alpha +
\frac{2(k-1)}{k}\,S\,\beta_{\textrm{link}}.
$$

在我们这台没有点对点访问的 PCIe 机器上，GPU 传输经由主机内存中转，总线带宽约 $2.4\text{ GB/s}$（:numref:`sec_multi_gpu_concise`），即 $\beta_{\textrm{link}} \approx 0.42\text{ ns/byte}$。在弱扩展（每 GPU 批量固定）下，每桶延迟 $c\,\alpha$ 不足一毫秒，相对几十毫秒的步骤时间可以忽略，于是不重叠时的步骤时间简化为：

$$t_{\textrm{step}}(k) \approx t_{\textrm{step}}(1) + t_{\textrm{allreduce}}(k),$$
:eqlabel:`eq_ft-dp`

吞吐量倍数为 $k\, t_{\textrm{step}}(1) / (t_{\textrm{step}}(1) + t_{\textrm{allreduce}}(k))$。只有当 $t_{\textrm{allreduce}}(2) < t_{\textrm{step}}(1)$ 时，增加第二块 GPU 才能提高吞吐量。

对我们的 19M 参数 GPT，fp32 梯度占 $S = 76\text{ MB}$，在两块 GPU 上 $t_{\textrm{allreduce}}(2) \approx S\beta_{\textrm{link}} \approx 31\text{ ms}$，四块 GPU 上 $t_{\textrm{allreduce}}(4) \approx 1.5\,S\beta_{\textrm{link}} \approx 47\text{ ms}$：

- *每 GPU 批量 64 的已编译 fp32*（$t_{\textrm{step}}(1) \approx 22\text{ ms}$）：allreduce 比步骤本身还长。公式 :eqref:`eq_ft-dp` 预测在 2 GPU 上*变慢*（$\sim 0.85\times$），4 GPU 上也只有 $\sim 1.3\times$。
- *每 GPU 批量 512 的已编译 bf16*（$t_{\textrm{step}}(1) \approx 90\text{--}100\text{ ms}$）：步骤远长于 allreduce，预测 2 GPU 上 $\sim 1.5\times$，4 GPU 上 $2.6\text{--}2.7\times$。

由于框架会把梯度 allreduce 桶与反向传播重叠（:numref:`fig_ddp_overlap`），:eqref:`eq_ft-dp` 通常是加速比的下界，超出它的部分衡量了多少通信被隐藏在反向计算之后。但它并非保证：NCCL 的拷贝内核与反向传播争用同一块 GPU（:numref:`subsec_mgp-scaling`），这种争用可能吃掉这部分余量。

### 测得的加速比

`data_parallel(k, bf16, batch_size)` 在 $k$ 块 GPU 上测量训练吞吐量，同时测量同一组 GPU 上 $76\text{ MB}$ 梯度缓冲区单独 allreduce 的时间。

:begin_tab:`pytorch`
`DistributedDataParallel` 通过 `d2l.torchrun` 每块 GPU 运行一个进程（:numref:`sec_multi_gpu_concise`），把分桶 allreduce 与反向传播重叠。它在编译时不使用 CUDA 图（设备执行足够长，能掩盖主机调度），并在相同条件下对 $k = 1$ 进行基准测试。
:end_tab:

:begin_tab:`jax`
JAX 在单进程中驱动全部 $k$ 块 GPU（:numref:`sec_multi_gpu_concise`），在 `Auto` 网格上复制模型、优化器与语料，同时把每个 $k \times \text{batch\_size}$ 的小批量沿 `'data'` 分片。XLA 自动插入梯度 allreduce，并通过第一个单元中启用的延迟隐藏调度器使其与反向传播重叠。
:end_tab:

```{.python .input #fast-transformer-rungs-each-one-measured-7}
%%tab pytorch
DDP_GPT = r'''
import json, sys, torch
from torch.nn.parallel import DistributedDataParallel as DDP
from d2l import torch as d2l

rank, k, device = d2l.init_distributed()
bf16, batch_size = sys.argv[1] == 'bf16', int(sys.argv[2])
torch.set_float32_matmul_precision('high')
torch._inductor.config.compile_threads = 1  # k processes compile at once
data = d2l.WikiText103(batch_size, 128)
corpus = torch.tensor(data.train, device=device)
model = DDP(d2l.GPT(len(data.vocab), num_hiddens=512).to(device))
step = d2l.make_step(model, torch.compile(model, dynamic=False), bf16)
batches = d2l.windows(corpus, batch_size)
seconds = d2l.Benchmark(lambda: step(*next(batches)), 20, 50).time
grads = torch.zeros(d2l.num_params(model), device=device)
allreduce = d2l.Benchmark(lambda: torch.distributed.all_reduce(grads),
                          repeats=10).time
if rank == 0:
    print(json.dumps({'speed': k * batch_size * 128 / seconds,
                      'allreduce': allreduce}))
torch.distributed.destroy_process_group()
'''

# The CUDA graphs of the compiled steps above hold memory on GPU 0, which
# the process of rank 0 needs: reset the compiler and return the memory
torch.compiler.reset()
torch.cuda.empty_cache()

def data_parallel(k, bf16, batch_size):
    """Tokens per second on k GPUs, and seconds per allreduce of all
    gradients."""
    r = d2l.torchrun(DDP_GPT, k, 'bf16' if bf16 else 'fp32', batch_size)[0]
    return r['speed'], r['allreduce']
```

```{.python .input #fast-transformer-rungs-each-one-measured-7}
%%tab jax
def data_parallel(k, bf16, batch_size):
    """Tokens per second on k GPUs, and seconds per allreduce of all
    gradients."""
    mesh = jax.make_mesh((k,), ('data',), devices=jax.devices()[:k],
                         # Auto: the compiler places intermediate results
                         axis_types=(jax.sharding.AxisType.Auto,))
    copy, split = NamedSharding(mesh, P()), NamedSharding(mesh, P('data'))
    net = (FusedGPT if bf16 else d2l.GPT)(len(data.vocab), num_hiddens=512,
                                          rngs=nnx.Rngs(d2l.get_key()))
    net = d2l.to_bf16(net) if bf16 else net
    optimizer = nnx.Optimizer(net, adamw, wrt=nnx.Param)
    nnx.update((net, optimizer),
               jax.device_put(nnx.state((net, optimizer)), copy))
    step = nnx.jit_partial(train_step, net, optimizer, graph=False)
    batches = windows(jax.device_put(corpus, copy), k * batch_size,
                      sharding=split)
    speed, _ = tokens_per_second(step, batches)
    grads = jnp.zeros((k, num_params), device=split)  # All gradients per GPU
    psum = jax.jit(jax.shard_map(lambda g: jax.lax.psum(g, 'data'),
                                 mesh=mesh, in_specs=P('data'),
                                 out_specs=P('data')))
    return speed, d2l.Benchmark(lambda: psum(grads), repeats=10).time
```

我们现在对较短的 fp32 步骤（`batch_size=64`）和较长的 bf16 步骤（`batch_size=512`）在 $k \in \{1, 2, 4\}$ 块 GPU 上运行 `data_parallel`，
把不重叠的预测 :eqref:`eq_ft-dp` 与测得的
加速比对比：

```{.python .input #fast-transformer-rungs-each-one-measured-8}
%%tab pytorch, jax
for bf16, batch_size in ((False, 64), (True, 512)):
    tokens = batch_size * 128  # Per GPU and step
    one, _ = data_parallel(1, bf16, batch_size)
    print(f'{"bf16" if bf16 else "fp32"}, batch {batch_size} per GPU: '
          f'{one:,.0f} tokens/s on one GPU')
    for k in (2, 4):
        if k <= d2l.num_gpus():
            speed, allreduce = data_parallel(k, bf16, batch_size)
            predicted = k * tokens / (tokens / one + allreduce)
            print(f'  {k} GPUs: allreduce {1e3 * allreduce:3.0f} ms, '
                  f'speedup predicted {predicted / one:.2f}x, '
                  f'measured {speed / one:.2f}x')
```

单独的 allreduce 在 2 块 GPU 上需 $31\text{ ms}$，4 块 GPU 上需 $48\text{ ms}$，与链路速率估计相差不到一毫秒。两个方向相反的预测都成立：批量 64 时，2 GPU 比 1 GPU 更慢，4 GPU 的收益不足 $1.5\times$；批量 512 且 bf16 时，4 GPU 达到约 $3\times$ 的单 GPU 吞吐量（本节所有单项改动中最大的加速比），通信重叠把测得的加速比推到不重叠下界 :eqref:`eq_ft-dp` 之上。（在每方向 $900\text{ GB/s}$ 的 NVLink 机器上，$76\text{ MB}$ 的 allreduce 只需一毫秒的一小部分，即使在批量 64 下也近乎线性扩展。）

## 结果
:label:`subsec_ft-waterfall`

我们现在把所有单 GPU 优化并排汇总，验证最终步骤仍能正常训练模型，并交代其剩余时间的去向。

### 累积对比

下表按顺序列出各单 GPU 配置。每个 `step` 比值都相对上一行测量，`total` 是相对基线的累积加速比，检查点则作为未保留的分支列在线下。`TFLOP/s` 按每参数、每词元 $6\text{ FLOPs}$ 把吞吐量换算为算术速率，`MFU` 再除以 RTX 4090 的 $165.2\text{ TFLOP/s}$ bf16 峰值（*模型 FLOPs 利用率*，:citet:`chowdhery2022palm`；练习 :exref:`ex_ft-mfu` 会加上注意力分数的 FLOPs）。

```{.python .input #fast-transformer-the-waterfall}
%%tab pytorch, jax
flops = 6 * num_params  # Per token, without the attention scores
peak = {'tf32': 82.6e12, 'bf16': 165.2e12}  # FLOP/s of the RTX 4090
print(f'{"configuration":18}{"tokens/s":>10}{"step":>7}{"total":>7}'
      f'{"TFLOP/s":>9}{"MFU":>6}')
first = previous = next(iter(results.values()))
for name, speed in results.items():
    print(f'{name:18}{speed:10,.0f}{speed / previous:6.2f}x'
          f'{speed / first:6.2f}x{speed * flops / 1e12:9.1f}'
          f'{speed * flops / peak["bf16"]:6.0%}')
    previous = speed
print('-' * 57)
for name, speed in branches.items():  # Measured on top of the last row
    print(f'{name:18}{speed:10,.0f}{speed / previous:6.2f}x{"":7}'
          f'{speed * flops / 1e12:9.1f}{speed * flops / peak["bf16"]:6.0%}'
          '  (not kept)')
```

累积起来，单 GPU 优化把训练吞吐量翻倍，达到 RTX 4090 bf16 峰值的约 50%。几乎所有收益都来自加速矩阵乘法（bf16）与减少其周边的内存流量（核融合），而移除主机开销与增大小批量各贡献百分之几，与剖析结果的预测一致。

注意每个加速比都取决于它在序列中的位置（练习 :exref:`ex_ft-order`）以及硬件的配比：在更快的 GPU 上（或模型更小时），设备执行更短，移除主机调度的影响会大得多。

### 训练检查

如果一项优化悄悄破坏了训练，更高的吞吐量便毫无用处。我们用两个相同初始化的模型（一个用基线步骤，一个用最终的已编译 bf16 步骤）在相同的 200 个 512 窗口小批量（$\sim 13\text{M}$ 词元）上训练来验证正确性，并使用 50 步的线性学习率预热以防出现 AdamW 后期损失尖峰（:numref:`sec_gpt`）。我们检查两个模型在最后 20 步的平均损失和验证损失（`d2l.lm_perplexity`，:numref:`sec_test_models`）上是否在 $0.15\text{ nats/byte}$ 内一致，以及两者是否都优于 :numref:`sec_gpt` 的 $2.45\text{ nats/byte}$ bigram 基线。

```{.python .input #fast-transformer-the-waterfall-1}
%%tab pytorch
learner = d2l.GPT(len(data.vocab), num_hiddens=512).to(device)
reference = d2l.GPT(len(data.vocab), num_hiddens=512).to(device)
reference.load_state_dict(learner.state_dict())  # One initialization
steps = {'baseline': make_step(reference, warmup=50),
         'final': make_step(learner, torch.compile(
             learner, dynamic=False, mode='reduce-overhead'), bf16=True,
             warmup=50)}
batches = windows(corpus, 512)
minibatches = [next(batches) for _ in range(200)]  # The same for both
losses = {name: torch.stack([step(X, Y).detach()
                             for X, Y in minibatches]).tolist()
          for name, step in steps.items()}
validation = {name: math.log(d2l.lm_perplexity(net, data.val_dataloader()))
              for name, net in (('baseline', reference), ('final', learner))}
```

```{.python .input #fast-transformer-the-waterfall-1}
%%tab jax
learner = d2l.to_bf16(FusedGPT(len(data.vocab), num_hiddens=512,
                               rngs=nnx.Rngs(d2l.get_key())))
reference = d2l.GPT(len(data.vocab), num_hiddens=512,
                    rngs=nnx.Rngs(d2l.get_key()))
nnx.update(reference, nnx.state(learner, nnx.Param))  # One initialization
# The learning rate rises linearly to 1e-3 over the first 50 steps
warm = optax.adamw(optax.linear_schedule(1e-3 / 50, 1e-3, 49),
                   weight_decay=0.01)
reference_optimizer = nnx.Optimizer(reference, warm, wrt=nnx.Param)
steps = {'baseline': lambda X, Y: jit_step(reference, reference_optimizer,
                                           X, Y),
         'final': nnx.jit_partial(train_step, learner, nnx.Optimizer(
             learner, warm, wrt=nnx.Param), graph=False)}
batches = windows(corpus, 512)
minibatches = [next(batches) for _ in range(200)]  # The same for both
losses = {name: jnp.stack([step(X, Y) for X, Y in minibatches]).tolist()
          for name, step in steps.items()}
validation = {name: math.log(d2l.lm_perplexity(net, data.val_dataloader()))
              for name, net in (('baseline', reference), ('final', learner))}
```

我们现在比较第 1、50、100 与 200 步的训练损失轨迹，
以及最后 20 步的均值（`late`）与验证的对数困惑度
（`validation`），断言两次运行都优于 $2.45\text{ nats/byte}$
的 bigram 阈值且在 $0.15\text{ nats/byte}$ 内一致：

```{.python .input #fast-transformer-training-check}
%%tab pytorch, jax
checkpoints = (1, 50, 100, 200)
late = {name: np.mean(curve[-20:]) for name, curve in losses.items()}
print(f'{"loss at step":14}' + ''.join(f'{i:>7}' for i in checkpoints)
      + f'{"mean of last 20":>17}{"validation":>12}')
for name, curve in losses.items():
    print(f'{name:14}' + ''.join(f'{curve[i - 1]:7.2f}' for i in checkpoints)
          + f'{late[name]:17.2f}{validation[name]:12.2f}')
    assert validation[name] < 2.45  # Better than the bigram model
for values in (late, validation):  # The final step trains like the baseline
    assert abs(values['baseline'] - values['final']) < 0.15
```

两条曲线都从 $\log 256 \approx 5.55$ 出发，在全部 200 步中彼此紧贴，并达到远低于 bigram 阈值的几乎相同的验证损失。但请注意，批量 512 的 200 步（$13\text{ M}$ 词元）结束时的损失高于 :numref:`sec_gpt` 中批量 64、余弦衰减的 1000 步（$8\text{ M}$ 词元）：原始词元吞吐量并不等同于达到目标损失所需的时间（练习 :exref:`ex_ft-target`）。

### 最终步骤的账目
:label:`subsec_ft-account`

最后，`account` 把基线与最终剖析结果归一化为每 $8{,}192$ 词元的毫秒数，比较总墙钟时间与理想峰值算术时间、实际的矩阵乘法内核时间以及非矩阵乘法内核时间。

```{.python .input #fast-transformer-account}
%%tab pytorch, jax
def account(kernels, tokens, speed):
    """Milliseconds per 8,192 tokens of a step of `tokens` tokens that runs
    at `speed` tokens/s: the step, its matrix products, and all its other
    kernels."""
    per_step = 8192 / tokens  # Steps per 8,192 tokens
    products = per_step * sum(  # Kernel names as in d2l.show_profile
        ms for name, ms in kernels.items()
        if re.search(d2l.PRODUCT_KERNELS, name, re.I))
    other = per_step * sum(kernels.values()) - products
    return 1e3 * 8192 / speed, products, other

print(f'{"ms per 8,192 tokens":24}{"step":>6}{"at peak":>9}'
      f'{"products":>10}{"other":>7}')
for name, tokens, fmt in (('baseline', 64 * 128, 'tf32'),
                          ('+ batch 512', 512 * 128, 'bf16')):
    wall, products, other = account(profiles[name], tokens, results[name])
    arithmetic = 1e3 * 8192 * flops / peak[fmt]  # At the peak of the format
    print(f'{name + " (" + fmt + ")":24}{wall:6.1f}{arithmetic:9.1f}'
          f'{products:10.1f}{other:7.1f}')
```

每 $8{,}192$ 词元中，最终步骤约花 $7\text{ ms}$ 在矩阵乘法上（以 bf16 理想值 $5.7\text{ ms}$ 的 80% 以上运行），约 $5\text{ ms}$ 在其间的受带宽限制内核上——一个经典的屋顶线格局：收缩完成了 99% 以上的 FLOPs，却只占约 60% 的时间 :cite:`Ivanov.Dryden.Ben-Nun.ea.2021`。由于单靠更快的算术（如 fp8）或单靠消除非矩阵乘法的内存流量都无法把 $7\text{ ms}$ 对 $5\text{ ms}$ 的步骤再减半，再来 $2\times$ 的加速需要两者同时进行。

## 小结

内核剖析为训练步骤的瓶颈分类，并在应用每项候选优化前给出其收益上界：降低主机调度至多节省设备空闲时间，核融合至多节省非矩阵乘法的设备时间，而把张量核心精度吞吐量翻倍，当矩阵乘法占步骤的 $f$ 时带来 $1/(1 - f/2)$ 到 $2$ 之间的加速。由于消除一个瓶颈会改变其余份额，优化必须验证数值等价性并累积测量。在单块 RTX 4090 上，我们的 19M 参数 GPT 步骤速度翻倍，达到 45–50% 的 MFU，几乎全部由 bf16 矩阵乘法与核融合驱动，最终步骤大致按 60/40 分配在接近峰值的矩阵收缩与受带宽限制的内核之间。最后，数据并行成本模型 $t_{\textrm{step}}(1) + t_{\textrm{allreduce}}(k)$ 同时预测了短 fp32 步骤在两块 GPU 上的减速（$22\text{ ms}$ 步骤对比 $31\text{ ms}$ 的 PCIe allreduce）与 batch-512 bf16 步骤在四块 GPU 上约 $3\times$ 的加速（$90\text{--}100\text{ ms}$ 步骤对比 $48\text{ ms}$ 的 allreduce）。

## 练习

1. [code] **模型 FLOPs 利用率。** :numref:`subsec_ft-subject` 的 GPT 有 $L = 6$ 个宽度 $d = 512$、上下文长度 $T = 128$ 的块。忽略 SwiGLU 的取整，每个块的矩阵乘法持有 $12d^2$ 个权重，训练对每个权重、每个词元约花费 $6\text{ FLOPs}$。
    1. 注意力分数乘积 $\mathbf{Q}\mathbf{K}^\top$ 与值的聚合是无权重的矩阵乘法。按每词元、每块计算它们的训练 FLOPs（把反向传播算作前向的两倍，并计入被掩码的条目）。证明它们与权重 FLOPs 之比为 $T/(6d)$，并对 $T = 128$ 与 $T = 1{,}024$ 求出这一比值。
    1. 在计入注意力 FLOPs 后重算累积表中的 `TFLOP/s` 与 `MFU` 列，以及每个配置占其原生格式峰值（bf16 下 $165\text{ TFLOP/s}$，tf32 下 $83\text{ TFLOP/s}$）的比例。
    1. 在 :numref:`subsec_ft-rungs` 中指出两处理论模型 FLOPs 与硬件执行 FLOPs 不同的配置或内核，并说明各自差异的方向。
   :exlabel:`ex_ft-mfu`

1. [code] **步骤的固定成本。** 把批量 $B$ 个窗口时的 bf16 步骤时间建模为 $t(B) = a + bB$，其中 $a$ 是每步固定成本，$b$ 是每窗口成本。
    1. 测量 $B = 32, 64, 128, 256, 512$ 时的步骤时间，用最小二乘拟合 $a$ 与 $b$，并报告 $a$ 占 $B = 64$ 步骤的比例。
    1. 正文估计 AdamW 更新与 fp32/bf16 权重转换约为 $\sim 0.75\text{ ms/step}$。这能解释 $a$ 的多大比例？找出其他与 $B$ 无关的工作，并在 $B = 32$ 的剖析中核对。
    1. 用你的线性拟合预测 $B = 1{,}024$ 与 $B = 2{,}048$ 时的吞吐量，检查它们是否装得进 $24\text{ GiB}$ 的 GPU 内存，并测量装得下的那些。
   :exlabel:`ex_ft-fixed`

1. [code] **重算的成本。** :numref:`subsec_ft-rungs` 中的激活检查点同时胜过了 FLOP 计数估计与单独前向传播计时估计。
    1. 用 `d2l.kernel_times` 剖析单独的前向传播与检查点后的步骤。把检查点新增的内核与单独前向的内核对应起来：哪些原样重现，哪些被融合进了反向内核？
    1. 单独计时六个块的前向传播（不含嵌入与输出层），并重算吞吐量下界。
    1. 只对每隔一个的块做检查点：先在运行前根据你的测量预测吞吐量与内存，然后测量并比较。
   :exlabel:`ex_ft-remat`

1. [code] **因果性闸门。** 假设有缺陷的注意力内核悄悄忽略了因果掩码。
    1. 解释若基线与学习器都使用这个有缺陷的内核，为什么 :numref:`subsec_ft-waterfall` 中的训练损失、验证窗口损失与 $2.45\text{ nats/byte}$ 的 bigram 阈值都无法发现这一缺陷。
    1. 编写一个测试：扰动小批量中每条序列的最后一个输入词元，并验证所有更早位置的 logits 在数值容差内保持不变。在 `learner` 和一个注意力不带因果掩码的副本上运行它。

1. **吞吐量与达到目标的时间。** :numref:`sec_batch_size` 的模型估计，在批量规模 $b$ 下训练需要 $E(b) = E_{\min}(1 + b / b_{\textrm{noise}})$ 个训练样本才能达到目标损失，其中 $b_{\textrm{noise}}$ 是梯度噪声尺度。
    1. 设 $\rho > 1$ 为批量 512 相对批量 64 的吞吐量比。证明批量 512 在更少的墙钟时间内达到目标损失当且仅当
       $$b_{\textrm{noise}} > \frac{512 - 64\rho}{\rho - 1},$$
       并对 $\rho = 1.2$、$\rho = 1.7$ 以及 :numref:`subsec_ft-waterfall` 中测得的 $\rho$ 求出该阈值。
    1. 对 :numref:`subsec_ft-rungs` 中的每项改动、弱扩展的数据并行以及切换到 Muon（:numref:`sec_muon`），按其改变的是 $E(b)$、词元吞吐量还是两者来分类。
   :exlabel:`ex_ft-target`

1. [code] **宽度 256。** 在 `num_hiddens=256` 时，`d2l.GPT` 与 :numref:`sec_gpt` 训练的架构一致。
    1. 对 $8{,}192 \times 256$ 乘 $256 \times 256$ 的输出投影 $\mathbf{W}_o$，计算 4 字节 tf32 与 2 字节 bf16 下的算术强度，把它们放到 RTX 4090 屋顶线上（:numref:`fig_roofline`），并预测该乘法的 bf16 加速比。
    1. 在 `num_hiddens=256` 下运行基线与 :numref:`subsec_ft-rungs` 的前两项优化，用 `profile` 与 `account` 剖析它们，并把测得的矩阵乘法加速比与你的屋顶线预测比较。
   :exlabel:`ex_ft-width`

1. [code] **改动的顺序。** 累积表中的每个加速比都依赖于在它之前应用的优化。
    1. 利用基线剖析与 :numref:`subsec_ft-precision` 中的上界，预测把 bf16 直接应用到未编译基线上的加速比。
    1. 测量该加速比，并与你的预测以及累积表中的 `+ bf16` 行比较。然后在 bf16 之上应用编译（表中的第二行），并借助内核剖析解释两个比值如何变化。
   :exlabel:`ex_ft-order`

[Discussions](https://d2l.discourse.group/t/36793)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §13.8]{.kicker}

案例研究：逐步让 Transformer 变快<br>**剖析引导的 Amdahl 上界 · 核融合与 CUDA 图 · bf16 与 FlashAttention · 批量规模 · 多 GPU 扩展 · MFU**
:::
:::

::: {.slide title="一个 GPT 步骤需要 6 ms 的数学，却耗时 25 ms"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **硬件速度极限（$5.7\text{ ms}$）：** 我们的 6 块、宽 512 的 GPT（$N = 19\text{M}$，$n = 8{,}192$ 词元）一步执行 $6Nn \approx 0.93\text{ TFLOP}$，在 $165.2\text{ TFLOP/s}$（`bf16`）下只需 $5.7\text{ ms}$。
- **实测的 `fp32` 基线（$\sim 25\text{ ms}$）：** 比 `bf16` 计算下限慢 $> 4\times$（$\sim 23\%$ MFU）。
- **分解 $19\text{ ms}$ 的差距：** 约 $6\text{ ms}$ 来自 `tf32` 与 `bf16` 张量核心的速率差；其余 $\sim 13\text{ ms}$ 来自未融合的受带宽限制内核与调度间隙。
:::

::: {.col .fig .big}
@fig:ch13-perf-gpt-gap-overview
:::
:::
:::

::: {.slide title="选择模型宽度 512：把矩阵乘法放到 I* 之上"}
[屋顶线定位]{.kicker}

::: {.cols .vc}
::: {.col}
$$I \;=\; \frac{2 n d d'}{b\,(n d + d d' + n d')}$$

- **越过屋脊点：** 在 $d = 512$、$n = 8{,}192$ 词元时，块投影在 `tf32` 下达到 $I = 125\text{--}185\text{ FLOP/B}$（$> I^* = 82$），在 `bf16` 下达到 $250\text{--}370\text{ FLOP/B}$（$> I^* = 164$）。
- **为什么宽度 512 重要：** 由于每个 GEMM 都稳稳落在计算屋顶上，把张量核心的 $P$ 从 `tf32` 加倍到 `bf16` 直接把 GEMM 时间减半。
:::

::: {.col .fig}
@fig:ch13-perf-width512-roofline
:::
:::
:::

::: {.slide title="端到端实验设置与计时规程"}
[基准测试纪律]{.kicker}

为了让每项优化在同一起跑线上评判，我们的基准测试在所有梯级上固定模型、数据流水线与计时规程：

- **零主机传输噪声：** 整个 $270\text{ MB}$ 的 WikiText-103 字节语料驻留在 GPU DRAM 中；每步直接在设备上采样随机的 $128$ 字节窗口。
- **紧凑的参数状态：** 按 $16\text{ B/param}$ 计，$19\text{M}$ 参数的 AdamW 状态只占 $0.3\text{ GiB}$，既不需要梯度累积也不需要 FSDP 分片。
- **同步的多窗口测量（`tokens_per_second`）：** 先运行 $20$ 步预热，然后在设备屏障之间取 $3$ 个 $50$ 步的计时窗口，报告中位数 $\text{tokens/s}$、增量加速比与窗口散布（$\textrm{range}/\textrm{median}$）。
- **计时前的正确性闸门：** 每个梯级在进入基准测试前都断言数值一致（对 logits 或权重更新做 `allclose`）。
:::

::: {.slide title="用前一次的剖析为下一次加速设定上界"}
[预测方法]{.kicker}

::: {.cols .vc}
::: {.col}
- **主机调度与融合上界：** 移除空闲的启动间隙的加速比至多为 $t_{\textrm{step}}/t_{\textrm{busy}}$，而融合非矩阵乘法内核（$t_{\textrm{other}}$）的加速比至多为 $t_{\textrm{step}}/t_{\textrm{products}}$。
- **精度（`tf32` $\to$ `bf16`）：** 当 GEMM 占步骤份额 $f$ 时，GEMM 速率翻倍给出 $\ge \frac{1}{1 - f/2}$（当激活流量也减半时至多 $2.0\times$）。
- **批量规模与重算：** 把 $B \to 8B$ 只能摊销固定的 $40\text{ B/param}$ 工作（$\le 1.05\times$），而重算付出 $+2N\text{ FLOPs/tok}$（$\ge 0.75\times$）。
:::

::: {.col .fig .big}
@fig:ch13-perf-amdahl-bounds
:::
:::
:::

::: {.slide title="梯级 0（基线）：剖析即时执行的 fp32 步骤" only="pytorch"}
[基线剖析]{.kicker}

在批量 $64$（$8{,}192$ 词元/步）下剖析即时执行的 `float32` 基线（`tf32` 矩阵乘法、融合的 AdamW），确定 $\sim 25\text{ ms}$ 花在了哪里：

@!fast-transformer-the-baseline-2

- **诊断：** GPU 在 $25\text{ ms}$ 的步骤中近 $100\%$ 繁忙（并非开销受限），矩阵乘法占 $\sim 64\%$（$15.6\text{ ms}$），短的受带宽限制的逐元素/归一化内核占其余 $\sim 36\%$（$8.8\text{ ms}$）。
- **编译的 Amdahl 上界：** 即使融合与 CUDA 图能消除*所有*非矩阵乘法内核与启动间隙，步骤至多从 $25\text{ ms} \to 15.6\text{ ms}$（**$\le 1.6\times$ 加速**）。
:::

::: {.slide title="梯级 0（基线）：剖析 jitted 的 fp32 步骤" only="jax"}
[基线剖析]{.kicker}

在 JAX 中，我们的基线 `train_step` 已经用 `nnx.jit` 编译，因此 XLA 已经融合了逐元素链：

@!fast-transformer-the-baseline-2

- **诊断：** GPU 在 $\sim 24\text{ ms}$ 的步骤中 $98\%$ 繁忙，矩阵乘法占 $\sim 65\%$，XLA 的融合内核（加上未融合的 XLA 注意力）占 $\sim 35\%$。
- **移除主机开销的 Amdahl 上界：** 由于目前设备在步骤中只有 $2\%$ 的时间在等待主机，降低 Python 调度工作在这一梯级**至多带来 $2\%$** 收益；不过移除它可以在设备时间缩短后，防止主机调度在后续梯级成为瓶颈。
:::

::: {.slide title="梯级 1：Inductor 融合与 CUDA 图重放" only="pytorch"}
[编译与重放]{.kicker}

我们用 `torch.compile(model, dynamic=False, mode='reduce-overhead')` 编译模型，把 Inductor 算子融合与静态形状的 CUDA 图重放结合起来：

```{.python #fast-transformer-exercises}
compiled = torch.compile(model, dynamic=False, mode='reduce-overhead')
high = model(X)
error = ((compiled(X) - high).norm() / high.norm()).item()
assert error < 1e-4      # verify numerical equivalence before timing
step = make_step(model, compiled)
```

@!fast-transformer-rungs-each-one-measured-1

- **结果（$1.16\times$ 加速）：** logits 在 $1.5 \times 10^{-5}$ 内一致；融合从非矩阵乘法内核中节省 $2.2\text{ ms}$（$24.5 \to 22.3\text{ ms}$），CUDA 图关闭 $\sim 1\text{ ms}$ 的内核间启动间隙。
:::

::: {.slide title="梯级 1：用 jit_partial 消除 PyTree 遍历" only="jax"}
[移除主机调度]{.kicker}

对经过 `nnx.jit` 的空操作调用计时可以看出，遍历 Python 的 `nnx.Module` 与 `nnx.Optimizer` 引用图要花近 **$9\text{ ms}$ 的每步 CPU 时间**——之所以一直被掩盖，只因 GPU 步骤要花 $24\text{ ms}$：

@!fast-transformer-rungs-each-one-measured-1

- **`nnx.jit_partial(..., graph=False)`：** 在树模式下把模型与优化器状态绑定一次，使每步只传入小批量 `(X, Y)`，把主机调度从 $\sim 9\text{ ms}$ 降到 $0.23\text{ ms}$（现在获得 $\sim 1\%$ 吞吐量，并为所有后续梯级移除了 $9\text{ ms}$ 的主机下限）。
:::

::: {.slide title="梯级 1 后的剖析：矩阵乘法占三分之二"}
[第二次剖析]{.kicker}

剖析梯级 1 之后的步骤可见 GPU 在步骤中 $99\text{--}100\%$ 繁忙，矩阵乘法占设备时间的 $f \approx 65\text{--}71\%$：

@!fast-transformer-rungs-each-one-measured-5

- **预测梯级 2（`bfloat16` 混合精度）：** 把张量核心 GEMM 从 `tf32`（$82.6\text{ TFLOP/s}$）切换到 `bfloat16`（$165.2\text{ TFLOP/s}$）使矩阵乘法时间减半。
- **理论上界：** 若*只有*矩阵乘法（$f \approx 0.68$）速度翻倍，加速比为 $\frac{1}{1 - f/2} \approx \mathbf{1.52\times}$；若非矩阵乘法内核也因搬运 2 字节激活而把内存流量减半，加速比接近 **$2.0\times$**。
:::

::: {.slide title="梯级 2：混合精度 bf16 将步骤提速 1.75×" only="pytorch"}
[降低精度]{.kicker}

启用 `torch.autocast('cuda', torch.bfloat16)` 后，线性层与融合的 FlashAttention（`F.scaled_dot_product_attention`）以 `bfloat16` 运行，而主权重、归一化、残差流与损失仍保持在 `float32`：

@!fast-transformer-rungs-each-one-measured-2

- **为什么 $1.74\times$ 恰好落在 $[1.55\times, 2.0\times]$ 之内：** logits 在 $0.2\%$ 内一致（$< 1\%$ 闸门）。该加速比超过 $1.55\times$ 的纯矩阵乘法上界，是因为 `bfloat16` GEMM 比 `tf32` 达到更高的张量核心效率，且中间融合内核搬运的是 2 字节的 `bfloat16` 张量而非 4 字节的 `float32` 张量。
:::

::: {.slide title="为什么 bf16 超过了纯矩阵乘法的 Amdahl 上界" only="pytorch"}
[精度与带宽]{.kicker}

分解 `torch.autocast('cuda', torch.bfloat16)` 带来的 $1.75\times$ 加速，可以看出降低的精度如何同时加速两个屋顶线状态：

- **受计算限制的内核（GEMM 与 FlashAttention）：** 张量核心峰值吞吐量翻倍，$82.6 \to 165.2\text{ TFLOP/s}$，且更小的 16 位操作数降低了寄存器文件压力与共享内存 bank 冲突。
- **受带宽限制的内核（SwiGLU、旋转嵌入、视图）：** 把激活元素大小从 $4\text{ B} \to 2\text{ B}$ 减半，使线性投影之间每个中间张量的 DRAM 读写流量减半。
- **保持 `float32` 的部分（阻止达到完整 $2.0\times$）：** 主权重、梯度、AdamW 动量（$28\text{ B/param}$）、RMSNorm 规约、残差流累加与交叉熵对数概率出于数值稳定性仍保持 32 位。
:::

::: {.slide title="梯级 2a：混合精度 bf16 将矩阵乘法提速 1.45×" only="jax"}
[降低精度]{.kicker}

应用 `d2l.to_bf16` 在所有线性投影上设置 `dtype=jnp.bfloat16`，同时保持主参数、归一化、嵌入与残差流在 `float32`：

@!fast-transformer-rungs-each-one-measured-2

- **为什么仅 `bf16` 只得到 $1.45\times$（与 $1.48\times$ 的纯矩阵乘法上界相符）：** 默认的 `jax.nn.dot_product_attention` 使用 XLA 实现，会在 DRAM 中物化完整的 $T \times T$ 注意力矩阵。
:::

::: {.slide title="梯级 2b：cuDNN 融合 FlashAttention 再增 1.35×" only="jax"}
[片上注意力]{.kicker}

既然 Q、K、V 已是 16 位 `bfloat16`，我们可以把 `jax.nn.dot_product_attention` 切换到 cuDNN 的融合 FlashAttention 内核（`implementation='cudnn'`），它把注意力分块放进片上 SRAM，而不把 $T \times T$ 分数矩阵写入 DRAM：

@!fast-transformer-fused-attention

- **`bf16` + FlashAttention 的合计增益（$\approx 1.96\times$）：** 消除片外注意力矩阵流量使步骤再提速 **$1.35\times$**，累计的精度 + 注意力加速接近 $2\times$。
:::

::: {.slide title="梯级 3：把小批量增大到 512 个窗口"}
[摊销固定工作]{.kicker}

由于 GPU 已 $100\%$ 繁忙，把批量从 $64 \to 512$ 窗口（$65{,}536$ 词元/步）放大 $8\times$ 只能摊销随参数量 $N = 19\text{M}$（而非词元数 $n$）缩放的设备工作：

- **每步固定的内存流量（$40\text{ B/param} = 0.76\text{ GB}$）：** 融合的 AdamW 读写 $28\text{ B/param}$（`fp32` 权重、梯度、两个动量），混合精度在 `fp32` 与 `bf16` 间转换权重/梯度（$12\text{ B/param}$），在 $1\text{ TB/s}$ 下耗时 $\sim 0.75\text{ ms}$（约占 $12.5\text{ ms}$ 的批量-64 步骤的 $6\%$）。
- **预测（$\le 5\%$ 增益）：** 摊销 $0.75\text{ ms}$ 的 $7/8$ 预示几个百分点的吞吐量增益，同时把步骤拉长到 $\sim 95\text{ ms}$，使多 GPU allreduce 得以扩展。

@!fast-transformer-rungs-each-one-measured-3
:::

::: {.slide title="批量 512 下的剖析：60% 矩阵乘法、40% 内存流量"}
[第三次剖析]{.kicker}

在批量 $512$ 下，激活内存占用 $\sim 8\text{ GiB}$（$24\text{ GiB}$ GPU 的三分之二空闲），剖析显示出步骤最终的单 GPU 平衡：

@!fast-transformer-larger-minibatches-1

- **时间去向：** GPU 在 $\sim 91\text{--}100\text{ ms}$ 的步骤中 $100\%$ 繁忙；矩阵乘积与融合注意力占步骤的 **$\sim 57\text{--}60\%$**，而受带宽限制的融合内核（RMSNorm、SwiGLU、RoPE 与 `fp32`/`bf16` 转换）占其余 **$\sim 40\%$**。
:::

::: {.slide title="分支测试：预测激活检查点化的代价"}
[检查点化预测]{.kicker}

尽管批量 $512$ 完全放得进 $24\text{ GiB}$，如果打开逐块的激活检查点化（`kept=False` 分支）会怎样？我们可以用两种方式为吞吐量保留率定界：

1. **按 FLOP 数：** 反向传播时重算每个块的前向传播，把块运算从 $6N \to 8N\text{ FLOPs/token}$ 增加，预示 $6/8 = \mathbf{0.75\times}$ 吞吐量。
2. **按独立前向传播时间（$t_{\textrm{fwd}}$）：** 单独对前向传播计时，预示 $\frac{1}{1 + t_{\textrm{fwd}} / t_{\textrm{step}}} \approx \mathbf{0.76\text{--}0.77\times}$ 吞吐量。

@!fast-transformer-activation-checkpointing-2
:::

::: {.slide title="测量检查点化：融合的重算优于下界"}
[检查点化实测]{.kicker}

把全部 6 个 Transformer 块包进 `Checkpointed` 将激活内存削减三分之二（$7\text{--}9\text{ GiB} \to 2.6\text{--}3.2\text{ GiB}$），同时保留 **$0.79\text{--}0.85\times$** 的吞吐量——优于 $0.75\times$ 的 FLOP 下界与 $0.77\times$ 的前向计时下界：

@!fast-transformer-rungs-each-one-measured-4

- **为什么重算比独立前向传播代价更低：** 虽然块的矩阵乘积必须完整重新执行（$+14\text{ ms}$），但编译器把重算的逐元素内核（SwiGLU、RoPE、归一化）直接融合进消费它们的反向内核，省去了它们 $13\text{ ms}$ 独立 DRAM 流量中的大部分。
:::

::: {.slide title="单 GPU 累计瀑布：~2× 加速、45–50% MFU"}
[单 GPU 结果]{.kicker}

把所有单 GPU 梯级并排汇总，将词元吞吐量换算为实际达到的 `TFLOP/s`（$6N\text{ FLOPs/token}$）与**模型 FLOPs 利用率**（$\textrm{MFU} = \textrm{achieved FLOP/s} / 165.2\text{ TFLOP/s}$）：

@!fast-transformer-the-waterfall

- **要点：** 单 GPU 累计优化使吞吐量**翻倍（$\sim 2.0\text{--}2.1\times$）**，在 RTX 4090 上达到 **$\sim 45\text{--}50\%$ MFU**——主要由 `bfloat16` 张量核心与算子/注意力融合驱动。
:::

::: {.slide title="从步骤与链路时间预测多 GPU 扩展性"}
[数据并行成本模型]{.kicker}

::: {.cols .vc}
::: {.col}
$$\textrm{Speedup}(k) \;\gtrsim\; \frac{k\, t_{\textrm{step}}(1)}{t_{\textrm{step}}(1) + t_{\textrm{allreduce}}(k)}$$

- **固定的 $76\text{ MB}$ allreduce 开销：** 经由主机中转的 PCIe（$\beta_{\textrm{link}} \approx 0.42\text{ ns/B}$），同步 $19\text{M}$ 个 `fp32` 梯度需要 $31\text{ ms}$（$k=2$）与 $47\text{ ms}$（$k=4$）。
- **两个相反的预测：** 批量 $64$ 时（$t_{\textrm{step}}(1) \approx 22\text{ ms} < 31\text{ ms}$），$k=2$ **反而变慢**（$\sim 0.85\times$）；批量 $512$ 时（$t_{\textrm{step}}(1) \approx 95\text{ ms}$），$k=4$ 达到 **$\approx 2.6\text{--}2.7\times$**。
:::

::: {.col .fig}
@fig:ch13-perf-multigpu-batch-crossover
:::
:::
:::

::: {.slide title="实测扩展性：批量 64 得不偿失，批量 512 达到 3×"}
[多 GPU 实测]{.kicker}

在 $k = 1, 2, 4$ 块 GPU 上运行生产级数据并行，检验这两个符号相反的预测：

@!fast-transformer-rungs-each-one-measured-8

::: {.d2l-note .rule}
**两个预测都成立：** 独立的 $76\text{ MB}$ allreduce 实测 $31\text{ ms}$（$k=2$）与 $48\text{ ms}$（$k=4$）。批量 $64$ 时，加第二块 GPU 反而拖慢训练（$\sim 0.85\text{--}0.95\times$）；批量 $512$ 且用 `bfloat16` 时，$4$ 块 GPU 达到 **$\sim 2.9\text{--}3.2\times$ 单 GPU 吞吐量**（$\sim 1.9\text{--}2.3\text{M tokens/s}$，即单 GPU 基线的 **$6\text{--}7\times$**），反向传播的分桶重叠提供了高于无重叠下界的余量。
:::
:::

::: {.slide title="端到端训练闸门：与基线收敛一致"}
[数值验证]{.kicker}

单 GPU 步骤快 $2\times$ 只有在学到与 `float32` 基线相同的表示时才有效。我们在完全相同的 $200$ 个 $512$ 窗口小批量（$\sim 13\text{M}$ 词元，50 步线性学习率预热）上训练两个相同初始化的模型（一个用 `baseline`，一个用 `final`、即 `bf16` 下的 `+ batch 512`）：

@!fast-transformer-training-check

- **通过闸门：** 两条曲线都从 $\ln 256 \approx 5.55$ 出发，在全部 $200$ 步中相差在 $0.05\text{ nats/byte}$ 内，并达到相同的验证损失（$1.5\text{--}1.6$，远低于 $2.45$ 的 bigram 阈值）。
:::

::: {.slide title="吞吐量与达到目标损失的时间"}
[优化注意事项]{.kicker}

::: {.cols .vc}
::: {.col}
- **临界批量大小（$b_{\textrm{noise}}$）：** 以批量大小 $b$ 训练需要 $E(b) = E_{\min}(1 + b/b_{\textrm{noise}})$ 个总词元才能达到目标验证损失。
- **超过 $b_{\textrm{noise}}$ 后收益递减：** 当 $b \gg b_{\textrm{noise}}$ 时，更干净的梯度估计带来的每步参数进展与小批量几乎相同，却需要更多总词元。
- **系统法则：** 保持批量的加速（`compile`、`bf16`、FlashAttention、强扩展 DP）总能缩短达到损失的时间；增大批量的改动只在 $b \lesssim b_{\textrm{noise}}$ 时有益。
:::

::: {.col .fig .big}
@fig:ch13-perf-critical-batch-noise
:::
:::
:::

::: {.slide title="最终步骤的毫秒级核算"}
[最终核算]{.kicker}

把内核剖析归一化为每 $8{,}192$ 词元的毫秒数，对照理想张量核心峰值时间（`bf16` 下 $5.7\text{ ms}$，`tf32` 下 $11.3\text{ ms}$）核算基线与最终步骤的每一毫秒：

@!fast-transformer-account

- **为什么最终步骤运行在 $\sim 45\text{--}50\%$ MFU（$11.4\text{--}12.5\text{ ms}$ 对比 $5.7\text{ ms}$ 理想值）：**
  - **矩阵乘积（$\sim 7\text{ ms}$）：** 在 **$5.7\text{ ms}$ 硬件峰值的 $> 80\%$** 上运行，同时完成 $> 99\%$ 的全部算术。
  - **受带宽限制的内核（$\sim 5\text{ ms}$）：** 归一化、SwiGLU、RoPE、转换与 AdamW 只执行 $< 1\%$ 的 FLOPs，却耗费 **$\sim 40\%$ 的步骤时间**在 DRAM 间搬运字节。
:::

::: {.slide title="概念检查：Amdahl 上界、扩展性与后续步骤"}
[检验你的理解]{.kicker}

用最终毫秒核算（接近 `bf16` 峰值的矩阵乘积 $7\text{ ms}$ + 受带宽限制的非矩阵乘法内核 $5\text{ ms}$ $= 12\text{ ms}$ 每 $8{,}192$ 词元）回答三个问题：

1. 假设把矩阵乘积从 `bfloat16`（$165\text{ TFLOP/s}$）切换到 `fp8`（$330\text{ TFLOP/s}$），矩阵乘积时间从 $7\text{ ms} \to 3.5\text{ ms}$ 减半，同时 $5\text{ ms}$ 的非矩阵乘法内核不变。步骤加速比是多少？
2. 反过来，假设手写巨型内核把*全部* $5\text{ ms}$ 的非矩阵乘法内存流量融合掉，而 `bfloat16` 矩阵乘积保持在 $7\text{ ms}$。步骤加速比是多少？
3. 要再获得 **$2\times$ 单 GPU 加速**（$12\text{ ms} \to 6\text{ ms}$）需要什么？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **仅 `fp8` 矩阵乘法：** 步骤时间从 $12\text{ ms} \to 3.5 + 5.0 = 8.5\text{ ms}$，加速比 **$12 / 8.5 \approx 1.41\times$**（远低于 $2\times$）。
2. **仅消除全部非矩阵乘法内核：** 步骤时间从 $12\text{ ms} \to 7.0\text{ ms}$，加速比 **$12 / 7.0 \approx 1.71\times$**（同样低于 $2\times$）。
3. **两者必须同时进行：** 由于 $12\text{ ms}$ 的步骤分为 $58\%$ 受计算限制（$7\text{ ms}$）与 $42\%$ 受带宽限制（$5\text{ ms}$），要将其减半到 $6\text{ ms}$，需要更快的 `fp8` 矩阵乘积（$7 \to 3.5\text{ ms}$）**与**更窄/融合的激活内存流量（$5 \to 2.5\text{ ms}$）**两者兼得**。
:::
:::

::: {.slide title="总结：逐步优化 Transformer" only="pytorch"}
[核心要点]{.kicker}

| 优化梯级 | 针对的瓶颈 | Amdahl 预测 | 实测增益 | 累计加速比 / MFU |
| :--- | :--- | :---: | :---: | :---: |
| **0. 基线（`fp32`/`tf32`）** | 参照（$26\text{ ms}$ / $8192$ 词元） | — | $1.00\times$ | $1.00\times$（$\sim 22\%$ MFU） |
| **1. `torch.compile`** | 非矩阵乘法流量与主机调度 | $\le 1.6\times$ | $1.16\times$ | $1.16\times$（$\sim 25\%$ MFU） |
| **2. `bf16`（FlashAttention 已开启）** | 张量核心 GEMM | $1.5\text{--}2.0\times$ | $1.74\times$ | $\approx 2.0\times$（$\sim 44\%$ MFU） |
| **3. 批量 $64 \to 512$** | 固定的 $40\text{ B/param}$ 步骤工作（$0.75\text{ ms}$） | $\approx 1.05\times$ | $1.02\times$ | **$\approx 2.1\times$（$\sim 45\%$ MFU）** |
| **分支：检查点化** | 激活内存（$8.6 \to 3.2\text{ GiB}$） | $\ge 0.77\times$ | $0.85\times$ | 节省内存（未保留） |
| **4. 4-GPU 数据并行** | 单 GPU 天花板（$48\text{ ms}$ allreduce） | $\approx 2.7\times$（批量 512） | 单 GPU 之上的 **$\approx 2.9\times$** | 1-GPU 基线之上的 **$\approx 6\times$** |
:::

::: {.slide title="总结：逐步优化 Transformer" only="jax"}
[核心要点]{.kicker}

| 优化梯级 | 针对的瓶颈 | Amdahl 预测 | 实测增益 | 累计加速比 / MFU |
| :--- | :--- | :---: | :---: | :---: |
| **0. 基线（`fp32`/`tf32`）** | 参照（$24\text{ ms}$ / $8192$ 词元） | — | $1.00\times$ | $1.00\times$（$\sim 23\%$ MFU） |
| **1. `jit_partial`** | 主机调度 | $1.02\times$ | $1.01\times$ | $1.01\times$（$\sim 24\%$ MFU） |
| **2. `bf16` + 融合注意力** | 张量核心 GEMM 与 $T \times T$ 注意力 | $1.5\text{--}2.0\times$ | $1.45\times$，随后 $1.35\times$ | $\approx 2.0\times$（$\sim 47\%$ MFU） |
| **3. 批量 $64 \to 512$** | 固定的 $40\text{ B/param}$ 步骤工作（$0.75\text{ ms}$） | $\approx 1.05\times$ | $1.06\times$ | **$\approx 2.1\times$（$\sim 50\%$ MFU）** |
| **分支：检查点化** | 激活内存（$7.4 \to 2.6\text{ GiB}$） | $\ge 0.76\times$ | $0.79\times$ | 节省内存（未保留） |
| **4. 4-GPU 数据并行** | 单 GPU 天花板（$48\text{ ms}$ allreduce） | $\approx 2.6\times$（批量 512） | 单 GPU 之上的 **$\approx 3.2\times$** | 1-GPU 基线之上的 **$\approx 7\times$** |
:::
