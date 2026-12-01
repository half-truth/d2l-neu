# 训练状态分片
:label:`sec_sharding`

如 :numref:`sec_memory_precision` 所述，用 fp32 的 Adam 训练时，每个参数要存储
16 字节——权重、其梯度以及 Adam 的两个矩估计各占 4 字节。对于我们的 18 块、
10 亿参数 GPT 来说，这份固定状态在读取一个词元之前
就占掉 24 GiB 显卡中的 15.1 GiB，而
数据并行（:numref:`sec_multi_gpu`、:numref:`sec_multi_gpu_concise`）
会在每块 GPU 上复制全部 16 字节。如果我们把 GPT 的深度翻倍到 36 块（1.92B 参数、
28.6 GiB 状态），那么在四块 24 GiB GPU 上做数据并行也无法训练它，
正如单块 GPU 训练不了它一样。

$k$ 块 GPU 能训练单卡装不下的模型吗？能，因为
GPU 只在计算某个块的前向或反向传播时才需要该块的
完整权重，而它完全不需要完整的梯度或完整的
优化器状态。因此 $k$ 块 GPU 中的每一块都可以只存储 $1/k$ 的
权重、梯度和优化器矩，在每个块即将运行之前现场
收集（gather）该块的权重，并在每个块的梯度一旦产生
就对其做归约分片（reduce-scatter）。

```{.python .input #sharding-setup}
%%tab jax
# XLA reads its flags once, when JAX starts, so this cell runs before the
# imports. The latency-hiding scheduler orders the step with its memory in
# view; without it, the sharded step needs more memory than JAX may
# allocate by default (see the note on stage 2). On GPUs without
# peer-to-peer access, such as ours, set NCCL_LOCAL_REGISTER=0 in the
# environment before starting: NCCL's buffer registration fails there and
# prints a warning at every collective.
import os
os.environ['XLA_FLAGS'] = (os.environ.get('XLA_FLAGS', '') +
                           ' --xla_gpu_enable_latency_hiding_scheduler=true')
```

```{.python .input #sharding-sharding-the-training-state}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #sharding-sharding-the-training-state}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #sharding-sharding-the-training-state-1}
%%tab pytorch
import json
```

```{.python .input #sharding-sharding-the-training-state-1}
%%tab jax
import collections
import re
from jax.sharding import NamedSharding, PartitionSpec as P
```

我们先在一个 meta/仅形状（shape-only）设备上验证，36 块 GPT 的 $16N$
字节训练状态超出了单块 RTX 4090 的 24 GiB 容量：

```{.python .input #sharding-sharding-the-training-state-2}
%%tab pytorch
config = dict(vocab_size=50257, num_hiddens=2048, num_heads=16,
              num_blks=36, pos='learned')
k = 2                       # GPUs, from the all-gather below on
with torch.device('meta'):  # Shapes and dtypes only, no data
    N = d2l.num_params(d2l.GPT(**config))
print(f'{N / 1e9:.2f} billion parameters, 16N = {16 * N / 2**30:.1f} GiB')
if d2l.num_gpus():
    total = torch.cuda.mem_get_info()[1]
    print(f'one GPU holds {total / 2**30:.1f} GiB')
```

```{.python .input #sharding-sharding-the-training-state-2}
%%tab jax
config = dict(vocab_size=50257, num_hiddens=2048, num_heads=16,
              num_blks=36, pos='learned')
k = 2                       # GPUs, from the all-gather below on
key = d2l.get_key()
N = d2l.num_params(nnx.eval_shape(lambda: d2l.GPT(**config,
                                                  rngs=nnx.Rngs(key))))
print(f'{N / 1e9:.2f} billion parameters, 16N = {16 * N / 2**30:.1f} GiB')
if jax.default_backend() == 'gpu':
    limit = jax.devices()[0].memory_stats()['bytes_limit']
    print(f'JAX may allocate {limit / 2**30:.1f} GiB of one GPU')
```

## 划分优化器状态、梯度与权重
:label:`subsec_mgp-fsdp`

在标准的数据并行中，所有 $k$ 块 GPU 都持有 Adam 矩估计的
相同副本，并执行相同的优化器更新。*ZeRO*（*Zero Redundancy Optimizer*，零冗余
优化器）系列 :cite:`Rajbhandari.Rasley.Ruwase.ea.2020` 以三个累进的阶段
（:numref:`tab_mgp-zero`）消除了这种冗余：

* **ZeRO 阶段 1** 只划分优化器状态：每块 GPU 只为 $1/k$ 的参数持有
  Adam 的两个矩（每参数 $8 + 8/k$ 字节）。GPU 不再做 allreduce
  （allreduce $=\text{reduce-scatter} + \text{all-gather}$，
  :numref:`subsec_mg-ring`），而是对梯度做归约分片，
  使每块 GPU 收到属于它的 $1/k$ 分片的求和梯度，更新自己的参数，
  再全收集更新后的权重——传输的字节量与
  数据并行完全相同。
* **ZeRO 阶段 2** 还划分梯度（每参数 $4 + 12/k$ 字节）：
  在反向传播过程中，每当一个梯度桶被填满，就立即对它做
  归约分片，并释放不属于自己的那 $1 - 1/k$ 份梯度分片，
  同样相比数据并行没有额外的字节开销。
* **ZeRO 阶段 3**，即*全分片数据并行*（Fully Sharded Data Parallelism，FSDP）
  :cite:`Zhao.Gu.Varma.ea.2023`，对权重也做分片（每参数 $16/k$
  字节）。在一个块即将以前向或反向的方式运行之前，
  一次全收集会组装出它的完整权重；该块一结束，
  不属于自己的权重分片即被释放，而该块的梯度则被
  归约分片（:numref:`fig_fsdp_lifecycle`）。

:反向传播结束时每块 GPU 上的训练状态；Adam 使用 fp32，运行在 $k$ 块 GPU 上，对应 36 块、19.2 亿参数的 GPT 在 $k = 2$ 时的情况。
:label:`tab_mgp-zero`

| 每块 GPU 持有 | 权重 | 梯度 | Adam 状态 | 每参数字节数 | GPT，$k = 2$ |
|---|---|---|---|---|---|
| 数据并行 | 全部 | 全部 | 全部 | 16 | 28.6 GiB |
| ZeRO 阶段 1 | 全部 | 全部 | $1/k$ | $8 + 8/k$ | 21.4 GiB |
| ZeRO 阶段 2 | 全部 | $1/k$ | $1/k$ | $4 + 12/k$ | 17.9 GiB |
| ZeRO 阶段 3（FSDP） | $1/k$ | $1/k$ | $1/k$ | $16/k$ | 14.3 GiB |

![在一块 GPU 上，FSDP 下某个块的权重的生命周期。在不使用的间隙，该块处于
分片状态，每块 GPU 持有它的 $1/k$；其他块始终保持
分片。一次全收集为它的前向传播组装出完整的块，
之后即被释放。第二次全收集为它的
反向传播组装出完整的块，之后再次被释放，而一次归约分片
则让每块 GPU 留下属于自己那份的
梯度。](../img/mdl-perf-fsdp-lifecycle.svg)
:label:`fig_fsdp_lifecycle`

由于 FSDP 每步要执行两次全收集（前向与反向）和一次对 $S = 4N$ 字节的
归约分片——环式 allreduce 是两个集合通信阶段，而这里是三个——
因此它传输的是**数据并行通信量的 $1.5\times$**。:numref:`tab_collectives`
总结了并行训练中用到的四种主要集合通信操作，
而 :numref:`fig_collectives` 则展示了每种操作在两块 GPU 之间
各传输什么。

![四种集合通信操作在两块 GPU 之间的数据移动，前后对照。
GPU 0 起初持有分块 $a_0, a_1$，GPU 1 持有 $b_0, b_1$；对于
全收集，GPU $g$ 起初只持有自己的分片，即分块 $g$。原始分块为
蓝色，求和结果为绿色。](../img/mdl-perf-collectives.svg)
:label:`fig_collectives`

:数据并行与分片训练背后的集合通信操作。
:label:`tab_collectives`

| 集合通信操作 | 每块 GPU 最终得到什么 | 出现的场景 |
|---|---|---|
| allreduce | 完整的和 | 数据并行中的梯度 |
| reduce-scatter | 和的一个 $1/k$ 分片 | ZeRO 和 FSDP 中的梯度 |
| all-gather | 所有分片拼接在一起 | ZeRO 和 FSDP 中的权重 |
| all-to-all | 来自每块 GPU 的一个不同切片 | 专家混合中的词元路由（:numref:`sec_moe`） |

## 显存与通信

让我们来预测 36 块的 GPT 在 $k = 2$ 块 GPU 上运行 FSDP 时的峰值显存和
单步时间，其中每块 GPU 有 2 条 1,024 词元的序列，并对每个块做激活
检查点（:numref:`subsec_mp-checkpointing`）。

* **显存：** 分片后的训练状态占每块 GPU $16N/2 = 14.3$ GiB。
  带检查点的激活约占 1 MiB/词元（2,048 词元约 2 GiB），再加上一两个
  当前已收集的块（每个约 0.2 GB），峰值显存至多达到每卡
  **约 17 GiB**——稳稳低于 24 GiB。
* **通信：** 三个集合通信阶段中的每一个都会在每块 GPU 上发送 $(k-1)S/k$
  字节，总通信时间为

  $$
  t_\textrm{comm} = \frac{3(k-1)}{k}\,S\,\beta_\textrm{link}.
  $$
  :eqlabel:`eq_fsdp_comm`

  注意 FSDP 的关键缩放特性：**增加更多 GPU 会把每块 GPU 的状态显存除以
  $k$，但每块 GPU 每步发送的字节数会从
  $1.5S$（$k = 2$ 时）增长到 $3S$（$k$ 很大时）**。只有让每块 GPU 处理更多
  词元，或使用更快的互连，才能降低通信在一步中
  所占的份额。

我们先测量 $k = 2$ 块 GPU 上一次 256 MiB 全收集的
$\beta_\textrm{link}$：

```{.python .input #sharding-memory-and-communication-1}
%%tab pytorch
GATHER = r'''
import json, torch
import torch.distributed as dist
from d2l import torch as d2l

_, k, device = d2l.init_distributed()
x = torch.zeros(2**26 // k, device=device)  # This GPU's part
y = torch.empty(2**26, device=device)       # 256 MiB, gathered
t = d2l.Benchmark(lambda: dist.all_gather_into_tensor(y, x), repeats=10).time
print(json.dumps({'beta_link': t / ((k - 1) / k * y.nbytes)}))  # Per byte sent
dist.destroy_process_group()
'''
assert d2l.num_gpus() >= k, 'The cells from here on need two GPUs'
beta_link = max(r['beta_link'] for r in d2l.torchrun(GATHER, k))
print(f'bus bandwidth = {1e-9 / beta_link:.1f} GB/s in an all-gather on {k} '
      f'GPUs (beta_link = {1e9 * beta_link:.2f} ns/byte)')
```

```{.python .input #sharding-memory-and-communication-1}
%%tab jax
assert jax.device_count() >= k, 'The cells from here on need two GPUs'
mesh = jax.make_mesh((k,), ('data',), devices=jax.devices()[:k],
                     axis_types=(jax.sharding.AxisType.Auto,))
x = jnp.zeros(2**26, device=NamedSharding(mesh, P('data')))  # 256 MiB
# Asking for the result on every GPU makes the compiler gather the parts
gather = jax.jit(lambda x: x, out_shardings=NamedSharding(mesh, P()))
t = d2l.Benchmark(lambda: gather(x), repeats=10).time
beta_link = t / ((k - 1) / k * x.nbytes)  # Seconds per byte sent per GPU
del x                       # Frees its memory before the training step
print(f'bus bandwidth = {1e-9 / beta_link:.1f} GB/s in an all-gather on {k} '
      f'GPUs (beta_link = {1e9 * beta_link:.2f} ns/byte)')
```

利用测得的 $\beta_\textrm{link}$ 和 RTX 4090 的 82.6 TFLOP/s tf32 峰值算力
（`peak_flops`），我们可以检验各理论预测：每卡状态显存
（$16N/k$）、通信时间（$3(k-1)S\beta_\textrm{link}/k$），以及
带检查点的计算时间（$8NbT/P$）：

```{.python .input #sharding-memory-and-communication-2}
%%tab pytorch, jax
b, T = 2, 1024        # Sequences of T tokens per GPU and step
S = 4 * N             # Bytes of the fp32 weights, and of the gradients
peak_flops = 82.6e12  # tf32 FLOP/s of the RTX 4090
print(f'state per GPU, 16N/k: {16 * N / k / 2**30:.1f} GiB')
print(f'communication, 3(k-1)S beta_link/k: '
      f'{3 * (k - 1) / k * S * beta_link:.1f} s per step')
print(f'arithmetic at the peak, 8N bT/P: '
      f'{8 * N * b * T / peak_flops:.2f} s per step')
```

在经由主机内存约 2.2 GB/s 的总线带宽下，每步移动 $1.5S = 11.5$ GB
约需 5 s，而 2,048 词元的计算只需约 0.4 s。由于
0.4 s 的计算无法掩盖 5 s 的通信，每步应当耗时约 5 s。

## 在两块 GPU 上进行分片训练

现在我们在两块 GPU 上运行分片后的 36 块 GPT 单步，并这样构造模型：
任何单块 GPU 都不会一次性完整物化 28.6 GiB 的状态。

:begin_tab:`pytorch`
在 PyTorch 中，我们在 `'meta'` 设备上构造模型，用
`torch.distributed.fsdp` 的 `fully_shard` 包裹每个带检查点的块和顶层模型，
通过 `model.to_empty(device=device)` 只物化本 rank 的分片，
并就地初始化它们。
:end_tab:

```{.python .input #sharding-memory-and-communication-3}
%%tab pytorch
TRAIN_FSDP = r'''
import json, sys, torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.distributed.fsdp import fully_shard
from torch.utils.checkpoint import checkpoint
from d2l import torch as d2l

class Checkpointed(nn.Module):
    """A block whose activations the backward pass recomputes."""
    def __init__(self, blk):
        super().__init__()
        self.blk = blk

    def forward(self, X, **kwargs):
        return checkpoint(self.blk, X, use_reentrant=False, **kwargs)

config, b, T = json.loads(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
_, k, device = d2l.init_distributed()
torch.set_float32_matmul_precision('high')  # fp32 products on tf32 cores
torch.manual_seed(0)        # The same seed in every process
with torch.device('meta'):  # Shapes only: no GPU holds the whole model
    model = d2l.GPT(**config)
model.blks = nn.ModuleList(Checkpointed(blk) for blk in model.blks)
for blk in model.blks:      # Each block is gathered and released on its own
    fully_shard(blk)
fully_shard(model)          # The rest: the embeddings and the final norm
model.to_empty(device=device)  # This GPU's shards, not yet initialized
with torch.no_grad():       # Initialize the shards as d2l.GPT does
    for m in model.modules():
        if isinstance(m, nn.RMSNorm):
            m.reset_parameters()
    for emb in (model.token_emb, model.pos_emb):
        nn.init.normal_(emb.weight, std=0.02)
    model.init_weights()
opt = torch.optim.Adam(model.parameters(), lr=1e-4, fused=True)
# The same tokens on every GPU: they only set the shapes of the step
X = torch.randint(0, config['vocab_size'], (b, T), device=device)

def step():
    loss = F.cross_entropy(model(X).flatten(0, 1), X.flatten())
    loss.backward()
    opt.step()
    opt.zero_grad()

step()                      # Warm-up; creates Adam's moment estimates
times = [d2l.Benchmark(step, warmup=0, repeats=1).time for _ in range(3)]
kernels = d2l.kernel_times(step, steps=1)
comm = sum(ms for name, ms in kernels.items() if 'nccl' in name.lower())
print(json.dumps({'peak': torch.cuda.max_memory_allocated(), 'times': times,
                  'comm': comm / 1e3}))
dist.destroy_process_group()
'''
```

:begin_tab:`pytorch`
现在我们用 `d2l.torchrun` 在 $k$ 个进程中启动 `TRAIN_FSDP`，并从 rank 0 收集
峰值已分配显存（`peak_bytes`）、单步时长（`times`）和 NCCL
通信时间（`comm`）：
:end_tab:

```{.python .input #sharding-memory-and-communication-4}
%%tab pytorch
ranks = d2l.torchrun(TRAIN_FSDP, k, json.dumps(config), b, T)
peak_bytes = max(r['peak'] for r in ranks)
times, comm = ranks[0]['times'], ranks[0]['comm']  # GPU 0
```

:begin_tab:`jax`
在 JAX 中，`fsdp_sharding` 沿每个参数张量第一个可被 $k$ 整除的轴对其做分片
（`P('data')`），`create` 施加这一分片约束，
使每块 GPU 只初始化 `model` 和 `opt` 中属于自己的分片：
:end_tab:

```{.python .input #sharding-memory-and-communication-5}
%%tab jax
def fsdp_sharding(x):
    """Split the first axis of x whose length k divides across the GPUs;
    replicate x if there is none."""
    for i, n in enumerate(x.shape):
        if n % k == 0:
            return NamedSharding(mesh, P(*[None] * i, 'data'))
    return NamedSharding(mesh, P())

@nnx.jit
def create(key):
    # The key is an argument: XLA would fold a constant key into the program,
    # together with every weight drawn from it, as large constants
    model = d2l.GPT(**config, rngs=nnx.Rngs(key))
    opt = nnx.Optimizer(model, optax.adam(1e-4), wrt=nnx.Param)
    state = nnx.state((model, opt))
    nnx.update((model, opt), jax.lax.with_sharding_constraint(
        state, jax.tree.map(fsdp_sharding, state)))
    return model, opt

model, opt = create(d2l.get_key())  # Each GPU computes only its shards
```

:begin_tab:`jax`
接下来，我们把每个块包进 `nnx.remat` 做激活检查点，在 `loss_fn` 中约束
每个块的激活输出保持按批分片（`data`），
使 XLA 自动发出 FSDP 的全收集和归约分片，并在 `train_step` 中
捐赠（donate）`model` 和 `opt`，让更新后的状态就地覆盖旧分片：
:end_tab:

```{.python .input #sharding-memory-and-communication-6}
%%tab jax
data = NamedSharding(mesh, P('data'))     # Split along the batch
block = nnx.remat(lambda blk, H: blk(H))  # Recomputed in the backward pass

def loss_fn(model, X):
    H = model.token_emb(X) + model.pos_emb(jnp.arange(X.shape[1]))
    for blk in model.blks:  # Every block's output stays split by batch
        H = jax.lax.with_sharding_constraint(block(blk, H), data)
    logits = model.token_emb.attend(model.norm(H))
    return optax.softmax_cross_entropy_with_integer_labels(logits, X).mean()

# Donated, the old weights and moment estimates make room for the new ones
@nnx.jit(donate_argnums=(0, 1))
def train_step(model, opt, X):
    loss, grads = nnx.value_and_grad(loss_fn)(model, X)
    opt.update(model, grads)
    return loss
```

:begin_tab:`jax`
在运行这一步之前，我们先在一个形状为 $(kb, T)$、按批分片的词元批 `X` 上
编译 `train_step`，并查询 `compiled.memory_analysis()`，
以查看捐赠状态和临时缓冲区在每块 GPU 上的占用：
:end_tab:

```{.python .input #sharding-memory-and-communication-7}
%%tab jax
X = jax.device_put(jax.random.randint(d2l.get_key(), (k * b, T), 0,
                                      config['vocab_size']), data)
compiled = train_step.lower(model, opt, X).compile()
mem = compiled.memory_analysis()  # Bytes per GPU
print(f'per GPU: weights and moments '
      f'{mem.argument_size_in_bytes / 2**30:.1f} GiB (donated: '
      f'{mem.alias_size_in_bytes / 2**30:.1f} GiB), temporaries '
      f'{mem.temp_size_in_bytes / 2**30:.1f} GiB')
```

:begin_tab:`jax`
为了验证 XLA 确实发出了预期的 FSDP 集合通信操作，`collective_megabytes`
会解析编译后的 HLO 文本，并统计每块 GPU 上每种集合通信操作
的结果字节数：
:end_tab:

```{.python .input #sharding-memory-and-communication-8}
%%tab jax
def collective_megabytes(compiled):
    """Megabytes of the results of each kind of collective in a compiled
    program, on one GPU."""
    sizes = collections.Counter()
    for line in compiled.as_text().splitlines():
        # A synchronous collective, or the -done half of an asynchronous
        # pair, whose result type lists only the arrays that it returns
        op = re.search(r' = (.*?) (all-gather|reduce-scatter|all-reduce|'
                       r'all-to-all|collective-permute)(-done)?\(', line)
        for bits, dims in re.findall(r'[a-z]+(\d+)\[([\d,]*)\]',
                                     op[1] if op else ''):
            n = math.prod(int(d) for d in dims.split(',') if d)
            sizes[op[2]] += int(bits) // 8 * n / 1e6
    return dict(sizes)
```

:begin_tab:`jax`
汇总 `compiled` 中的集合通信操作证实，`all-gather`（每步两次）和
`reduce-scatter`（每步一次）传输的字节量与预测相符：
:end_tab:

```{.python .input #sharding-memory-and-communication-9}
%%tab jax
for kind, mb in sorted(collective_megabytes(compiled).items(),
                       key=lambda kv: -kv[1]):
    print(f'{kind}: {mb / 1e3:.2f} GB')
```

:begin_tab:`jax`
现在我们预热 `train_step`，计时三次重复，并对该步做性能剖析，
记录 NCCL 通信时间（`comm`）和峰值设备显存（`peak_bytes`）：
:end_tab:

```{.python .input #sharding-memory-and-communication-10}
%%tab jax
train_step(model, opt, X).block_until_ready()  # Warm-up, finished
times = [d2l.Benchmark(lambda: train_step(model, opt, X), warmup=0,
                       repeats=1).time for _ in range(3)]
kernels = d2l.kernel_times(lambda: train_step(model, opt, X), steps=1)
comm = sum(ms for name, ms in kernels.items() if 'nccl' in name.lower()) / 1e3
peak_bytes = jax.devices()[0].memory_stats()['peak_bytes_in_use']
```

最后，我们报告测得的每卡峰值显存、单步时长的中位数，
以及 GPU 0 花在 NCCL 通信核上的时间：

```{.python .input #sharding-memory-and-communication-11}
%%tab pytorch, jax
print(f'per GPU: peak memory {peak_bytes / 2**30:.1f} GiB; '
      f'{np.median(times):.2f} s per step ({min(times):.2f} to '
      f'{max(times):.2f})\nof each step, GPU 0 spends {comm:.2f} s in '
      f'communication kernels')
```

两块 GPU 都以每卡约 16 GiB 的峰值持有这个 36 块的模型（低于我们 17
GiB 的上界），每步耗时约 5.5 s，其中 GPU 0 有 90% 以上的步时间
花在 NCCL 通信核上——与我们 5 s 的理论预测相差在六分之一以内。
在 NVLink 5（每方向 900 GB/s）上，同样的 11.5 GB 集合通信只需
约 13 ms，不到 0.4 s 计算时间的三十之一。

这组对比也显示了*何时*该分片：如果一个模型的训练状态能连同合理的
微批（micro-batch）一起装进单块 GPU（比如我们的 18 块 GPT），
那么用数据并行加梯度累积（每个全局步只通信一次）
训练会快得多，好过在 PCIe 上跑 FSDP（它在
每个微批上都要重新收集两次权重）。

## 小结

数据并行会在每块 GPU 上复制全部 $16N$ 字节的 fp32 Adam 状态。
ZeRO 把这个状态划分到 $k$ 块 GPU 上：阶段 1 对优化器
矩做分片（每参数 $8 + 8/k$ 字节），阶段 2 还对梯度做分片
（每参数 $4 + 12/k$ 字节），两者每步传输的字节量都与环式
allreduce 完全相同，为 $2(k-1)S/k$ 字节。阶段 3（FSDP）对权重也做分片（每参数 $16/k$
字节），为前向和反向传播收集每个块的权重，并对梯度做归约分片，
通信量是数据并行的 $1.5\times$（每块 GPU $3(k-1)S/k$ 字节）。
分片使得两块 24 GiB GPU 能够训练一个 36 块、状态达 28.6 GiB、
单卡都装不下的 GPT。

## Exercises

1. **分片的代价。** ● 以 $S = 4N$（一套完整 fp32 权重或梯度的字节数）为单位，
   统计每块 GPU 每步的通信量。
    1. ZeRO 阶段 3 的一个变体让每个已收集的块从它的前向传播开始一直保留在
       显存中，直到它的反向传播结束。这消除了哪种集合通信，
       又为此放弃了 :numref:`tab_mgp-zero` 中多大的显存节省？
    1. 混合精度 FSDP 以 bf16 全收集权重、以 bf16 归约分片梯度，同时把每块 GPU 的主权重和 Adam 分片保持在 fp32。与 fp32 数据并行相比，它每步传输的字节数是多少？与 :numref:`tab_mgp-zero` 的最后一行相比，它的每参数显存呢？
    1. 对于 $k = 2$ 块 GPU 上、按测得的 $\beta_\textrm{link}$ 运行的 36 块 GPT，
       一步需要每卡处理多少词元，带检查点的计算（83 TFLOP/s 下每词元
       $8N$ FLOP）才能与
       通信时间 :eqref:`eq_fsdp_comm` 相当？这些激活装得进显卡吗？
       当 FSDP 在每个微批上重新收集权重时，
       梯度累积为何无济于事？

:begin_tab:`pytorch`
2. [extended] **分片优化器状态。** ● 从 `TRAIN_DDP`
    （:numref:`sec_multi_gpu_concise`）出发，用 `torch.optim.Adam` 手动实现
    ZeRO 阶段 1 :cite:`Rajbhandari.Rasley.Ruwase.ea.2020`。
    1. 把参数张量划分到各 rank，使每个 rank 约拥有 $1/k$ 的参数，并只对自己
       拥有的张量运行 Adam，然后用 `dist.broadcast` 由其所有者广播
       每个更新后的张量。验证若干步之后参数与完整 DDP Adam 相符，
       并与 `torch.distributed.optim.ZeroRedundancyOptimizer` 比较。
    1. 在 $k = 2$ 和 $k = 4$ 下、分片与不分片两种情况，
       测量已分配与峰值 GPU 显存，并把 DDP allreduce 加上
       所有者广播发送的总字节数，与阶段 1 的
       归约分片加全收集相比较。

3. [code] **张量并行与数据并行。** ● 考虑 $k$ 个设备上的 MLP 块
    $\mathbf{Y} = \phi(\mathbf{X}\mathbf{W}_1)\mathbf{W}_2$，其中
    $\mathbf{X} \in \mathbb{R}^{n \times d}$、
    $\mathbf{W}_1 \in \mathbb{R}^{d \times 4d}$、
    $\mathbf{W}_2 \in \mathbb{R}^{4d \times d}$。张量并行
    （:numref:`fig_splitting`、:cite:`shoeybi2019megatron`）按列划分
    $\mathbf{W}_1$，按行划分 $\mathbf{W}_2$。
    1. 证明每个设备无需通信即可算出一个部分的 $n \times d$ 输出，
       且把这 $k$ 个部分输出求和便得到
       $\mathbf{Y}$。前向传播需要哪种集合通信，
       反向传播为求 $\nabla_{\mathbf{X}}$ 又需要哪种？
    1. 比较张量并行与数据并行下每设备每步发送的数值量，
       并找出词元数 $n$ 低于多少时
       张量并行发送的数据更少。为什么张量并行
       仍然被限制在快速的节点内 NVLink 域中？
    1. 在一维 `DeviceMesh` 上用 `parallelize_module` 配合
       `ColwiseParallel()` 和
       `RowwiseParallel()`，用 `CommDebugMode` 统计前向和
       反向的集合通信次数。
   :exlabel:`ex_mgp-tensor`
:end_tab:

:begin_tab:`jax`
2. [extended] **分片优化器状态。** ● 从 `train_step`
    （:numref:`sec_multi_gpu_concise`）出发，用 `optax.adam` 以声明式方式实现
    ZeRO 阶段 1 :cite:`Rajbhandari.Rasley.Ruwase.ea.2020`。保持
    模型参数为复制的（`P()`），并用 `fsdp_sharding` 放置
    `nnx.state(opt)` 的叶子。
    1. 如有需要，通过 `jax.sharding.reshard` 确保参数
       在 `train_step` 结束时仍是复制的，
       并验证多步参数更新与复制式 Adam 相符。
    1. 用 `collective_megabytes` 检查编译后的步，并在 $k = 2$ 和 $k = 4$ 下将其集合通信与活跃/峰值显存同 :numref:`tab_mgp-zero` 比较。

3. [code] **张量并行与数据并行。** ● 考虑 $k$ 个设备上的 MLP 块
    $\mathbf{Y} = \phi(\mathbf{X}\mathbf{W}_1)\mathbf{W}_2$，其中
    $\mathbf{X} \in \mathbb{R}^{n \times d}$、
    $\mathbf{W}_1 \in \mathbb{R}^{d \times 4d}$、
    $\mathbf{W}_2 \in \mathbb{R}^{4d \times d}$。张量并行
    （:numref:`fig_splitting`、:cite:`shoeybi2019megatron`）按列划分
    $\mathbf{W}_1$（`P(None, 'data')`），按行划分 $\mathbf{W}_2$
    （`P('data', None)`）。
    1. 证明每个设备无需通信即可算出一个部分的 $n \times d$ 输出，
       且把这 $k$ 个部分输出求和便得到
       $\mathbf{Y}$。前向传播需要哪种集合通信，
       反向传播为求 $\nabla_{\mathbf{X}}$ 又需要哪种？
    1. 比较张量并行与数据并行下每设备每步发送的数值量，
       并找出词元数 $n$ 低于多少时
       张量并行发送的数据更少。为什么张量并行
       仍然被限制在快速的节点内 NVLink 域中？
    1. 把 $\mathbf{W}_1$ 放置为 `P(None, 'data')`、$\mathbf{W}_2$ 为
       `P('data', None)`，并把 $\mathbf{X}$ 复制地放在 `Auto` 网格上，对前向和
       反向传播做 jit，然后检查发出的集合通信。
   :exlabel:`ex_mgp-tensor`
:end_tab:

4. **预取下一个块。** 在 FSDP 的前向传播中，设 $g$ 为一个块的
   全收集时间，$c$ 为其计算时间。不做重叠时，
   $L$ 个块耗时 $L(g + c)$；预取则是在块 $l$ 计算的同时发出块
   $l + 1$ 的全收集。
    1. 证明预取把前向传播时间降至
       $g + (L-1)\max(g, c) + c$，并解释为什么任何调度都无法优于
       $L\max(g, c)$。
    1. 对 36 块 GPT 的一个块（$50$M 参数、每卡 2,048 词元、
       83 TFLOP/s），分别在我们的 PCIe 链路与
       NVLink 5（900 GB/s）上评估 $g$ 和 $c$，并说明预取在每种
       互连上各节省多少。

[Discussions](https://d2l.discourse.group/t/36886)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §13.7]{.kicker}

ZeRO 与全分片数据并行（FSDP）<br>**16N 状态瓶颈 · ZeRO 阶段 1–3 · 全收集与归约分片 · FSDP 生命周期 · 通信对比显存**
:::
:::

::: {.slide title="当 16N 参数状态本身就超出 GPU 显存时"}
[动机]{.kicker}

把 10 亿参数的 GPT 从 $18$ 块加深到 $36$ 块（宽度 $d = 2048$），得到一个 $1.92\text{B}$ 参数的模型，其 `float32` Adam 状态（$16N$ 字节）再也装不进一块 $24\text{ GiB}$ 的 RTX 4090：

@!sharding-sharding-the-training-state-2

- **为什么数据并行帮不上忙：** 标准 DDP 会在每块 GPU 上复制全部 $16\text{ B/param}$（$28.6\text{ GiB}$），所以四块 $24\text{ GiB}$ 卡和单卡一样，还没处理一个词元就耗尽显存。
:::

::: {.slide title="为什么在 k 块 GPU 间复制状态是冗余的"}
[核心洞察]{.kicker}

::: {.cols .vc}
::: {.col}
- **权重（$\mathbf{W}_\ell$，$4\text{ B/param}$）：** 只在块 $\ell$ 执行其前向或反向传播期间需要。
- **梯度（$\nabla\mathbf{W}_\ell$，$4\text{ B/param}$）：** 只在块 $\ell$ 的反向传播之后、优化器更新之前需要。
- **Adam 矩（$\mathbf{m}, \mathbf{v}$，$8\text{ B/param}$）：** 只在步末**逐元素的 Adam 更新内部**被访问——$k$ 块 GPU 中的每一块只需拥有并更新 $1/k$ 的参数。
:::

::: {.col .fig .big}
@fig:ch13-perf-state-lifetime
:::
:::
:::

::: {.slide title="三个 ZeRO 阶段：每卡显存随阶段的变化"}
[ZeRO 分类]{.kicker}

::: {.cols .vc}
::: {.col}
- **ZeRO-1（$8 + 8/k\text{ B/param}$）：** 把 Adam 矩 $\mathbf{m}, \mathbf{v}$ 分片到 $k$ 块 GPU 上（我们的 $1.92\text{B}$ GPT 在 $k=2$ 时为 $21.4\text{ GiB}$）。
- **ZeRO-2（$4 + 12/k\text{ B/param}$）：** 对矩和梯度都做分片（$k=2$ 时 $17.9\text{ GiB}$），通信量与 DDP 相同，为 $2\,\frac{k-1}{k}S$。
- **ZeRO-3 / FSDP（$16/k\text{ B/param}$）：** 对权重、梯度和矩都做分片（$k=2$ 时 $14.3\text{ GiB}$，给激活留出约 $10\text{ GiB}$）。
:::

::: {.col .fig .big}
@fig:ch13-perf-zero-stages
:::
:::
:::

::: {.slide title="分片训练背后的集合通信原语"}
[集合通信操作]{.kicker}

::: {.cols .vc}
::: {.col}
- **环式 Allreduce = 归约分片 + 全收集：** 把一个 $\frac{2(k-1)}{k}S$ 的求和分解为两个各传输 $\frac{k-1}{k}S$ 字节的半集合通信。
- **Reduce-Scatter（$\text{Full } S \to \text{Summed } S/k$）：** 跨 GPU 对梯度求和，并把分片 $j$ 交给属主 GPU $j$。
- **All-Gather（$\text{Shard } S/k \to \text{Full } S$）：** 在层即将使用之前，或在分片优化器更新之后，跨 GPU 及时重建完整权重。
:::

::: {.col .fig .big}
@fig:ch13-perf-four-collectives
:::
:::
:::

::: {.slide title="ZeRO 阶段 1：以零额外通信分片优化器矩"}
[ZeRO 阶段 1]{.kicker}

::: {.cols .vc}
::: {.col}
- **把 Adam 插入 allreduce 的两个半程之间：** (1) 对梯度做归约分片（$\frac{k-1}{k}S$），(2) 用自己那 $1/k$ 的 Adam 矩更新自己那 $1/k$ 的权重，(3) 全收集更新后的权重（$\frac{k-1}{k}S$）。
- **零额外通信字节：** 每卡总流量为 $\frac{2(k-1)}{k}S$，与标准 DDP 相同，同时把 Adam 状态显存削减为 $1/k$。
:::

::: {.col .fig .big}
@fig:ch13-perf-zero1-pipeline
:::
:::
:::

::: {.slide title="ZeRO 阶段 2：梯度的流式归约分片"}
[ZeRO 阶段 2]{.kicker}

既然每块 GPU 只更新 $1/k$ 的参数，为什么要把全部 $4N$ 字节的梯度一直留到反向传播结束？**ZeRO 阶段 2** 把梯度释放融合进反向传播：

- **`backward()` 期间的分桶归约分片：** 反向传播一算完某个块或桶的梯度，GPU 就立即对该桶发起一次**归约分片**。
- **立即释放非自己拥有的分片：** 每块 GPU 只保留属于自己的那 $1/k$ 求和梯度切片，并在下一个反向块运行之前立即释放其余 $(k-1)/k$ 份梯度切片。
- **与 DDP 相同的通信量：** 在整个反向传播和步后权重全收集中，每块 GPU 总共仍传输 $\frac{2(k-1)}{k}S$ 字节，同时从不一次性物化完整的 $4N$ 梯度张量。
:::

::: {.slide title="ZeRO 阶段 3（FSDP）：块权重的收集与释放"}
[全分片数据并行]{.kicker}

![](../img/mdl-perf-fsdp-lifecycle.svg){width=72%}

- **权重分片（总状态 $16N/k$）：** 在两次使用之间，每块 GPU 只存储每个块权重的 $1/k$。
- **每个块的生命周期：** 在块 $\ell$ 运行**前向传播**之前，一次**全收集**在临时缓冲区中组装出它的完整权重，块 $\ell$ 一结束该缓冲区即被释放。在**反向传播**中，第二次**全收集**重新组装块 $\ell$ 的权重，随后对其梯度做一次**归约分片**，并立即释放权重。
:::

::: {.slide title="FSDP 通信开销：数据并行的 1.5 倍"}
[通信模型]{.kicker}

::: {.cols .vc}
::: {.col}
$$t_{\textrm{comm (FSDP)}} \;=\; \frac{3(k-1)}{k}\,S\,\beta_{\textrm{link}}$$

- **$1.5\times$ DDP 流量：** 由于 FSDP 在前向传播后释放已收集的权重，它在反向传播中要多付一次全收集（$3$ 个集合通信阶段对比 $2$ 个）。
- **$k$ 增大时的缩放规律：** 增加 GPU 会把稳态显存除以 $k$（$16N/k \downarrow$），而每卡通信量从 $1.5\,S$（$k=2$）升向 $3S$（$k \to \infty$）。
:::

::: {.col .fig}
@fig:ch13-perf-fsdp-comm-scaling
:::
:::
:::

::: {.slide title="在两块 RTX 4090 上测量全收集带宽"}
[链路标定]{.kicker}

在 $k = 2$ 块 GPU 上运行我们的 36 块 GPT 之前，先针对跨两块 RTX 4090 的一次 $256\text{ MiB}$ 全收集标定 $\beta_{\textrm{link}}$：

@!sharding-memory-and-communication-1

- **一致的主机中转链路速率：** 每块 GPU 发送 $256\text{ MiB}$ 输出中的 $(k-1)/k = 1/2$（$128\text{ MiB}$），总线带宽约 $2.2\text{--}2.3\text{ GB/s}$（$\beta_{\textrm{link}} \approx 0.43\text{--}0.45\text{ ns/B}$），与 §{sec_multi_gpu_concise} 的纯 allreduce 链路速率一致。
:::

::: {.slide title="预测 1.9B GPT 的显存、通信与计算"}
[单步预测]{.kicker}

现在我们预测 36 块、$1.92\text{B}$ 参数的 GPT（$S = 4N = 7.7\text{ GB}$）在 $k = 2$ 块 GPU 上、每卡 $b = 2$ 条 $T = 1{,}024$ 词元序列且逐块做激活检查点时，一次 FSDP 步的峰值显存、通信时间与计算时间：

@!sharding-memory-and-communication-2

- **显存预测（$\le 17\text{ GiB} < 24\text{ GiB}$）：** 分片状态 $16N/2 = 14.3\text{ GiB}$ + 带检查点的激活（$\sim 1\text{ MiB/token} \times 2{,}048 \approx 2\text{ GiB}$）+ 1–2 个在用的已收集块（$\sim 0.4\text{ GiB}$）$\approx 16.7\text{ GiB}$。
- **时间预测（$\sim 5\text{ s}$ 通信对比 $0.4\text{ s}$ 计算）：** 在 $k = 2$ 时，每卡要在 $2.2\text{ GB/s}$ 的 PCIe 链路上传输 $1.5\,S = 11.5\text{ GB}$（$\sim 5.0\text{ s}$），远超 `tf32` 计算的 $0.4\text{ s}$（带检查点时每词元 $8N$ FLOP）。
:::

::: {.slide title="PyTorch 中的元设备初始化与 fully_shard" only="pytorch"}
[PyTorch 中的 FSDP]{.kicker}

为了避免在启动期间于任何单块 GPU 上分配完整的 $28.6\text{ GiB}$ 状态，我们在零显存的 `'meta'` 设备上构造模型，用 `fully_shard` 对每个块做分片，并通过 `to_empty` 只物化本 rank 的分片：

```{.python #sharding-exercises-1}
with torch.device('meta'):      # zero-memory shape/dtype construction
    model = d2l.GPT(**config)
for blk in model.blks:          # unit of all-gather & release: 1 Transformer block
    fully_shard(blk)
fully_shard(model)              # shard remaining embeddings and final RMSNorm
model.to_empty(device=device)   # allocate only this rank's 1/k parameter shards
...                             # initialize local shards in-place
opt = torch.optim.Adam(model.parameters(), lr=1e-4, fused=True)
```

- **为什么 `fully_shard` 要逐块单独包裹：** 在块的边界处包裹，确保每次只全收集一个 $50\text{M}$ 参数的块（$\sim 200\text{ MB}$），而不是整个 $1.92\text{B}$ 参数的模型。
:::

::: {.slide title="多进程 FSDP 启动期间避免主机 OOM" only="pytorch"}
[初始化纪律]{.kicker}

当 `torchrun` 在单台主机上启动 $k$ 个工作进程时，朴素的模型初始化可能在 FSDP 尚未开始之前就耗尽主机内存或 GPU 显存：

- **陷阱 1 —— 在 `fully_shard` 之前在 GPU 上物化：** 在 `fully_shard` 之前调用 `d2l.GPT(**config).to(device)` 会在卡上分配 $4N = 7.7\text{ GB}$；对更大的模型（$7\text{B+}$），这会立即触发 CUDA OOM。
- **陷阱 2 —— 主机内存中的 $k$ 份副本：** 如果全部 $k = 8$ 个进程同时在 CPU 内存中构造并初始化一个 $30\text{ GB}$ 的模型，它们会占用 $8 \times 30 = 240\text{ GB}$ 的主机 DRAM。
- **生产模式：** 在 `torch.device('meta')` 上构造 $\to$ 对每个块施加 `fully_shard` $\to$ 用 `model.to_empty(device=device)` 分配本地的 $1/k$ GPU 存储 $\to$ 初始化或直接把检查点流入分片后的 `DTensor`。
:::

::: {.slide title="JAX 中的声明式参数与激活分片" only="jax"}
[JAX 中的 FSDP]{.kicker}

在 JAX 中，FSDP 不需要任何手写的全收集或归约分片代码：我们沿每个参数张量第一个可被 $k$ 整除的轴对其做分片（`fsdp_sharding`），并约束每个块的激活输出保持按批分片（`P('data')`）：

::: {.cols .vc}
::: {.col}
```{.python #sharding-exercises-2}
def fsdp_sharding(x):  # shard first axis divisible by k
    for i, n in enumerate(x.shape):
        if n % k == 0:
            return NamedSharding(
                mesh, P(*[None] * i, 'data'))
    return NamedSharding(mesh, P())
```

- 由于块权重分片在 `'data'` 上、块激活*也*分片在 `'data'` 上，XLA 会自动在矩阵乘法之前发出对每个块权重的全收集，并在反向传播中发出对其权重梯度的归约分片。
:::

::: {.col .fig}
@!sharding-memory-and-communication-9

- **流量精确吻合：** 以 HLO 结果大小计（$k=2$ 时为发送字节的 $2 \times$），全收集产生 $2S \approx 15.0\text{ GB}$（发送 $S = 7.5\text{ GB}$），归约分片产生 $S/2 \approx 3.8\text{ GB}$（发送 $3.8\text{ GB}$），合计 $11.3\text{ GB} \approx 1.5\,S$。
:::
:::
:::

::: {.slide title="检查 XLA 规划的每卡显存与缓冲区捐赠" only="jax"}
[编译器显存规划]{.kicker}

在运行单步之前查询 `compiled.memory_analysis()`，可以确认 XLA 的静态显存规划能轻松装进每块 GPU 的 $24\text{ GiB}$：

@!sharding-memory-and-communication-7

- **缓冲区捐赠（`donate_argnums=(0, 1)`）：** 把旧的分片权重和 Adam 矩缓冲区（$10.7\text{ GiB} = 12N/2$）标记为可就地复用于更新后的状态；若不做缓冲区捐赠，在优化器更新期间同时持有新旧两份状态将需要 $2 \times 10.7 = 21.4\text{ GiB}$ 并触发 OOM。
:::

::: {.slide title="实测 FSDP 单步：16 GiB 峰值，90% 时间在通信"}
[实验验证]{.kicker}

在两块 $24\text{ GiB}$ RTX 4090 上运行我们 36 块、$1.92\text{B}$ 参数的 GPT 单步，证实了显存与时间两方面的预测：

@!sharding-memory-and-communication-11

- **显存轻松装下：** 每块 GPU 峰值为**$\sim 16\text{ GiB}$**（低于我们 $17\text{ GiB}$ 的上界），训练了一个哪块卡都无法独自容纳的、状态达 $28.6\text{ GiB}$ 的模型。
- **通信在 PCIe 上占主导：** 每步耗时**$\sim 5.5\text{ s}$**，其中 GPU 0 有**超过 $90\%$ 的步时间（$\sim 5.0\text{ s}$）花在 NCCL 通信核上**，算术计算只占 $\sim 0.4\text{ s}$。
:::

::: {.slide title="主机中转 PCIe 与 NVLink 5 互连上的 FSDP"}
[互连敏感性]{.kicker}

::: {.cols .vc}
::: {.col}
- **主机中转 PCIe 4.0（$\sim 2.2\text{ GB/s}$）：** 移动 $1.5\,S = 11.5\text{ GB}$ 需要约 $5.0\text{ s}$，而计算只要 $0.40\text{ s}$，这一步深陷链路瓶颈（计算占比仅 $\sim 7\%$）。
- **NVLink 4/5（$450\text{--}900\text{ GB/s}$）：** 同样的 $11.5\text{ GB}$ 在 $13\text{--}26\text{ ms}$ 内完成，低于这些 GPU 整步的计算时间（B200/H100 的 `bf16` 峰值下为 $14\text{--}32\text{ ms}$）。
- **块预取：** 当 $g \le c$ 时，让块 $\ell+1$ 的全收集与块 $\ell$ 的计算重叠，可以完全隐藏通信。
:::

::: {.col .fig .big}
@fig:ch13-perf-fsdp-prefetch
:::
:::
:::

::: {.slide title="何时分片、何时用梯度累积做复制"}
[决策指南]{.kicker}

::: {.cols .vc}
::: {.col}
- **当 $16N$ 装得下时（如 $24\text{ GiB}$ 上的 1B GPT）：** 使用 **DDP + 梯度累积**——GPU 只在全部 $m$ 个微批完成之后的**每个全局步通信一次**。
- **为什么 PCIe 上 FSDP 在累积步上会输：** FSDP 在每个块之后都释放权重，被迫**在每个微批上重新收集全部权重两次**（多出 $2m\times$ 的 PCIe 流量）。
- **升级阶梯：** 随显存需求增长依次采用 DDP $\to$ ZeRO-1/2 $\to$ ZeRO-3（FSDP）。
:::

::: {.col .fig .big}
@fig:ch13-perf-ddp-vs-fsdp-decision
:::
:::
:::

::: {.slide title="概念检查：ZeRO 显存、FSDP 流量与互连"}
[检验你的理解]{.kicker}

推导三个分片场景（$S = 4N$：一套完整 `float32` 权重或梯度的字节数）：

1. $N = 4 \times 10^9$ 参数（`float32` Adam 状态为 $16N = 64\text{ GB}$）在 $k = 4$ 块 GPU 上：**DDP**、**ZeRO-1**、**ZeRO-2** 和 **ZeRO-3（FSDP）** 下，反向传播结束后每块 GPU 各持有多少 GB 的状态？
2. 混合精度 FSDP 保留其 `float32` 分片，但以 `bfloat16`（$2\text{ B}$）做权重的全收集和梯度的归约分片。与 `float32` DDP 相比，它每步每块 GPU 传输多少字节？
3. 当 FSDP 从 $k = 2$ 块 GPU 扩展到 $k = 64$ 块时，每卡状态显存变化多少倍，每步每卡通信量又变化多少倍？

::: {.d2l-note .fragment .fade-up}
**解答：**

1. **DDP（$16N$）：** $\mathbf{64\text{ GB}}$；**ZeRO-1（$(8 + 8/k)N = 10N$）：** $\mathbf{40\text{ GB}}$；**ZeRO-2（$(4 + 12/k)N = 7N$）：** $\mathbf{28\text{ GB}}$；**ZeRO-3 / FSDP（$16N/k = 4N$）：** $\mathbf{16\text{ GB}}$（每卡）。
2. **比 `float32` DDP 流量更少：** 把集合通信的 dtype 减半为 `bfloat16`，使 $S_{\textrm{comm}}$ 从 $4N \to 2N = S/2$ 减半，因此 FSDP 的 3 个阶段传输 $\frac{3(k-1)}{k} \frac{S}{2} = \mathbf{1.5\,\frac{k-1}{k}S}$ 字节（比 `float32` DDP 的 $\frac{2(k-1)}{k}S$ 少 $25\%$）。
3. **显存下降 $32\times$**（$16N/2 \to 16N/64$），而**每卡通信量增长近 $2\times$**（从 $k=2$ 时的 $3(1/2)S = 1.5\,S$ 到 $k=64$ 时的 $3(63/64)S \approx 2.95\,S$）。
:::
:::

::: {.slide title="小结：ZeRO 阶段 1–3 与 FSDP 的权衡"}
[关键要点]{.kicker}

| 策略 | 在 $k$ 块 GPU 上分片的内容 | 每参数显存（`fp32` Adam） | 每步集合通信 | 每卡发送字节（$S = 4N$） |
| :--- | :--- | :---: | :--- | :---: |
| **标准 DDP** | 仅小批量 | $16\text{ B}$ | 1 次 Allreduce | $\frac{2(k-1)}{k}S < 2S$ |
| **ZeRO 阶段 1** | 优化器矩（$\mathbf{m}, \mathbf{v}$） | $8 + \frac{8}{k}\text{ B}$ | 1 次 Reduce-Scatter + 1 次 All-Gather | $\frac{2(k-1)}{k}S < 2S$ |
| **ZeRO 阶段 2** | 矩 + 梯度（$\nabla \mathbf{W}$） | $4 + \frac{12}{k}\text{ B}$ | 分桶 Reduce-Scatter + 1 次 All-Gather | $\frac{2(k-1)}{k}S < 2S$ |
| **ZeRO 阶段 3（FSDP）** | 矩 + 梯度 + 权重（$\mathbf{W}$） | **$\frac{16}{k}\text{ B}$** | 2 次 All-Gather + 1 次 Reduce-Scatter | **$\frac{3(k-1)}{k}S < 3S$** |
| **`bf16` 通信 FSDP** | 全部状态（主分片为 `fp32`） | $\frac{16}{k}\text{ B}$（+ 在用块） | 2 次 `bf16` All-Gather + 1 次 `bf16` RS | $\frac{1.5(k-1)}{k}S < 1.5S$ |
:::
