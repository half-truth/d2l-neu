# 内存与精度
:label:`sec_memory_precision`

前几节讨论的是一个训练步要跑多快；而一个放不进 GPU 内存的训练步
则根本跑不起来。我们的 10 亿参数 GPT 用 Adam 在 fp32 下训练时，
每个参数要存四个 fp32 值——权重本身、它的梯度，以及
Adam 的两个矩估计——在读取第一个词元之前就要消耗掉 24 GiB
RTX 4090 中 $16N \approx 15.1$ GiB 的内存。剩下的约 9 GiB 必须容纳
前向传播为反向传播保存的*激活*，这部分每个词元要占
数兆字节。结果，卡上只放得下两三个
1,024 词元的序列，而大型语言模型训练时全局批量要用到
五十万到数百万词元 :cite:`brown2020language`。

一个训练步的内存由与 $N$ 成正比的固定参数项，以及与词元数 $n$ 成正比的
激活项组成。本节中我们针对我们的 GPT 把这两项都数一遍，
将计数与实测峰值内存对照验证，并研究作用于激活项或
微批量大小的三种技术：*混合精度*（用 16 位计算）、*激活
检查点*（在反向传播中重新计算激活而非
存储它们），以及*梯度累积*（把一个大的全局批量
拆成顺序执行的多个微批量）。三者都无法
缩小 $16N$ 字节的参数状态；把这部分状态分摊到多块
GPU 上是
:numref:`sec_sharding` 的主题。

```{.python .input #memory-precision-memory-and-precision}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #memory-precision-memory-and-precision}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #memory-precision-memory-and-precision-1}
%%tab jax
import re
```

```{.python .input #memory-precision-memory-and-precision-1}
%%tab pytorch
import os
import re
from torch.utils.checkpoint import checkpoint
# Detach PyTorch's profiler from the GPU when a profile ends; without this,
# every kernel launch after the first profile stays about 30% slower
os.environ['TEARDOWN_CUPTI'] = '1'
```

## 一个训练步的内存
:label:`subsec_mp-anatomy`

### 每参数的内存

参数内存取决于优化器：朴素 fp32 SGD 存一个权重和一个
梯度（8 字节/参数），带动量的 SGD 再加一个速度（12 字节），
Adam 则存两个矩估计（**16 字节/参数**，
:numref:`subsec_memory_during_training`）。混合精度训练将这四项
都以 fp32 保留，并在整个训练步期间持有一份 16 位权重副本（**18
字节/参数**）。

我们的参考模型是 `d2l.GPT`（:numref:`sec_gpt`），宽度 $d = 2048$、16 个
头、$L = 18$ 个 pre-norm SwiGLU 块、词表 $V = 50{,}257$，以及可学习的
位置嵌入。每个块约有 $12d^2 \approx 50$M 参数
（18 个块共约 0.9B，外加共享词元嵌入中的约 0.1B）。在 meta/仅形状设备上
检查模型即可确认 $N$，而无需分配 4 GB 的
权重（:numref:`subsec_count_without_alloc`）：

```{.python .input #memory-precision-memory-per-parameter}
%%tab pytorch
config = dict(vocab_size=50257, num_hiddens=2048, num_heads=16,
              num_blks=18, pos='learned')
with torch.device('meta'):  # Shapes and dtypes only, no data
    model = d2l.GPT(**config)
N = d2l.num_params(model)
print(f'{N / 1e9:.2f} billion parameters, 16N = {16 * N / 2**30:.1f} GiB')
```

```{.python .input #memory-precision-memory-per-parameter}
%%tab jax
config = dict(vocab_size=50257, num_hiddens=2048, num_heads=16,
              num_blks=18, pos='learned')
key = d2l.get_key()
model = nnx.eval_shape(lambda: d2l.GPT(**config, rngs=nnx.Rngs(key)))
N = d2l.num_params(model)
print(f'{N / 1e9:.2f} billion parameters, 16N = {16 * N / 2**30:.1f} GiB')
```

### 每词元的内存

前向传播时，各层保存反向传播所需的中间激活；反向传播时，随着参数梯度
被逐层生成，这些激活又被逐层
释放（:numref:`fig_memory_anatomy`）。
因此内存峰值出现在反向传播开始之时。

![以 $4N$ 字节为单位的 Adam 训练步内存。
权重（$4N$）与 Adam 的矩估计（$8N$）在整个训练步期间保持不变。
激活在前向传播中累积，在反向传播中释放，
与此同时梯度（$4N$）出现。内存峰值出现在反向传播
开始之时。](../img/mdl-perf-memory-anatomy.svg)
:label:`fig_memory_anatomy`

三条规则决定一个 Transformer 块为反向传播保存哪些内容：

1. 线性层 $\mathbf{y} = \mathbf{W}\mathbf{x}$ 保存它的输入
   $\mathbf{x}$（因为 $\nabla_{\mathbf{W}} = (\nabla_{\mathbf{y}})\mathbf{x}^\top$）。
2. 逐元素非线性函数 $f$ 保存它的输入或输出。
3. 逐元素乘积 $\mathbf{p} \odot \mathbf{q}$ 保存两个因子。

按词元计数，以宽度 $d = 2048$ 为单位：

* **注意力子层：** 注意力前的 RMSNorm 保存其输入（$d$）；QKV
  投影保存归一化后的输出（$d$）；融合的因果注意力保存
  $\mathbf{Q}, \mathbf{K}, \mathbf{V}$（$3d$）及其输出（$d$，另外每个头和词元只留一个
  标量对数归一化因子，而不是 $T \times T$ 的分数
  矩阵）；输出投影保存注意力输出（别名共享时为 $0$，因合并多头而
  复制时为 $d$）。合计：$6d\text{--}7d$。
* **SwiGLU FFN 子层：** FFN 前的 RMSNorm 保存其输入（$d$）；门控与
  上投影共享归一化后的输出（$d$）；$\textrm{SiLU}(\mathbf{g})
  \odot \mathbf{u}$ 与下投影保存门控 $\mathbf{g}$、激活后的门
  $\textrm{SiLU}(\mathbf{g})$、上投影 $\mathbf{u}$，
  以及它们的乘积——四个宽度 $\tfrac{8}{3}d \approx 10.7d$ 的向量。
  合计：约 $12.7d$。

合计起来，一个融合块每个词元保存
$18.7d\text{--}19.7d \approx \mathbf{20d}$ 个值（fp32、$d = 2048$ 时为
**160 KiB**；对比 :citet:`Korthikanti.Casper.Lym.ea.2022` 中无门控
GPT-3 块的 $16d$ 计数）。由于融合注意力在反向传播中
于片上重新计算它的 $T \times T$ 权重，这一计数中没有任何
项随序列长度 $T$ 增长。最后，交叉熵损失每个词元
保存 $V = 50{,}257$ 个 fp32 对数概率（**196 KiB**）——比一整个 Transformer 块还多。

为从经验上验证这一统计，我们先定义 `saved_bytes` 来汇总
`gpt_loss` 反向传播所保留的张量字节数：

```{.python .input #memory-precision-memory-per-token-1}
%%tab pytorch
def saved_bytes(f, *args):
    """Bytes of the tensors that autograd keeps for the backward pass of f."""
    storages = {}
    def pack(t):  # Called on every tensor saved for the backward pass
        storages[t.untyped_storage().data_ptr()] = (
            t.untyped_storage().nbytes())
        # A detached alias shares the storage. Returning t itself would form
        # a reference cycle between a saved output and the graph that made
        # it, and the graph, with all its tensors, would never be freed
        return t.detach()
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        f(*args)
    return sum(storages.values())

def gpt_loss(model, X, bf16=False):
    """Cross-entropy of a GPT's predictions, with the inputs as targets."""
    with torch.autocast(X.device.type, torch.bfloat16, enabled=bf16):
        return F.cross_entropy(model(X).flatten(0, 1), X.flatten())
```

```{.python .input #memory-precision-memory-per-token-1}
%%tab jax
def saved_bytes(f, *args):
    """Bytes of the arrays that the backward pass of f keeps."""
    _, f_vjp = jax.vjp(f, *args)  # The leaves of f_vjp are the saved arrays
    return sum(x.nbytes for x in jax.tree_util.tree_leaves(f_vjp))

def gpt_loss(model, X):
    """Cross-entropy of a GPT's predictions, with the inputs as targets."""
    logits = model(X).astype(jnp.float32)
    return optax.softmax_cross_entropy_with_integer_labels(logits, X).mean()
```

通过在 1 块和 2 块的 GPT 模型上、跨批量大小 $b \in \{1, 2\}$ 求
`saved_bytes` 的值，`bytes_per_token` 把单个 Transformer 块
（`block`）每词元的边际激活内存，与嵌入、输出头和
损失（`head`）的部分分离开来：

```{.python .input #memory-precision-memory-per-token-2}
%%tab pytorch
def bytes_per_token(config, bf16=False, num_steps=1024):
    """Bytes stored per token by one block, and by the rest of a GPT."""
    gpu, per_token = d2l.try_gpu(), []
    for L in (1, 2):  # GPTs with one and with two blocks
        model = d2l.GPT(**{**config, 'num_blks': L}).to(gpu)
        X1, X2 = (torch.randint(0, config['vocab_size'], (b, num_steps),
                                device=gpu) for b in (1, 2))
        per_token.append((saved_bytes(gpt_loss, model, X2, bf16)
                          - saved_bytes(gpt_loss, model, X1, bf16))
                         / num_steps)
    return per_token[1] - per_token[0], 2 * per_token[0] - per_token[1]

block, head = bytes_per_token(config)
print(f'one block: {block / 2**10:.0f} KiB per token '
      f'({block / (4 * config["num_hiddens"]):.1f} fp32 values of width d)')
print(f'embedding, output layer, and loss: {head / 2**10:.0f} KiB per token')
```

```{.python .input #memory-precision-memory-per-token-2}
%%tab jax
def to_bf16(model):  #@save
    """Make the linear layers of `model` compute in bf16; parameters stay
    fp32."""
    for _, layer in nnx.iter_graph(model):
        if isinstance(layer, nnx.Linear):
            layer.dtype = jnp.bfloat16
    return model

def bytes_per_token(config, bf16=False, num_steps=1024):
    """Bytes stored per token by one block, and by the rest of a GPT."""
    per_token = []
    for L in (1, 2):  # GPTs with one and with two blocks
        model = d2l.GPT(**{**config, 'num_blks': L},
                        rngs=nnx.Rngs(d2l.get_key()))
        model = to_bf16(model) if bf16 else model
        # The structure, the weights, and the other state of the model;
        # nnx.merge puts them back together, so the loss is a function of
        # the weights
        graphdef, params, rest = nnx.split(model, nnx.Param, ...)
        loss = lambda params, X: gpt_loss(nnx.merge(graphdef, params, rest), X)
        X1, X2 = (jax.random.randint(d2l.get_key(), (b, num_steps), 0,
                                     config['vocab_size']) for b in (1, 2))
        per_token.append((saved_bytes(loss, params, X2)
                          - saved_bytes(loss, params, X1)) / num_steps)
    return per_token[1] - per_token[0], 2 * per_token[0] - per_token[1]

block, head = bytes_per_token(config)
print(f'one block: {block / 2**10:.0f} KiB per token '
      f'({block / (4 * config["num_hiddens"]):.1f} fp32 values of width d)')
print(f'embedding, output layer, and loss: {head / 2**10:.0f} KiB per token')
```

:begin_tab:`pytorch`
由于 `scaled_dot_product_attention`、RMSNorm 和 SiLU 都以单个融合核
运行，PyTorch 恰好存储理论最小值：每块 $18.7d$ 个值（149
KiB），嵌入、输出投影和损失共 212 KiB。
:end_tab:

:begin_tab:`jax`
在 XLA 编译之前，`jax.vjp` 记录每块 $29.0d$ 个值（232 KiB），
因为 `nnx.RMSNorm` 和 `jax.nn.silu` 是以复合逐元素表达式写成的，
其中间数组仍留在原始 VJP 残差中。编译后的程序
是否保留所有这些数组，是 XLA 内存规划的问题，
下文我们就会读到该规划。
:end_tab:

### 内存预算

把参数状态（梯度跨微批量持续存在时为 $16N$ 字节）、每块每词元 $a$ 字节、
以及嵌入、输出头和损失的每词元 $a_\textrm{out}$ 字节结合起来，
就得到 $n$ 个词元的训练步内存
预算：

$$
M(n) \approx 16N + n \, (L a + a_\textrm{out}) \;\leq\; M_\textrm{GPU}.
$$
:eqlabel:`eq_mp-budget`

对于 24 GiB 显卡上我们这个 18 块的 GPT（$16N = 15.1$ GiB，为激活留下
8.9 GiB），原始计数预测：

:begin_tab:`pytorch`
$La + a_\textrm{out} \approx 2.8$ MiB/词元（约 3,200 词元，即 3 个
1,024 的序列）。
:end_tab:

:begin_tab:`jax`
$La + a_\textrm{out} \approx 4.3$ MiB/词元（约 2,100 词元，即 2 个
1,024 的序列）。
:end_tab:

### 实测峰值内存
:label:`subsec_mp-measuring`

为了弄清反向传播在已保存激活之上临时分配了什么，我们在一个
2 块版本的 GPT 上，测量 1,024 到 8,192 词元范围内
高于权重的峰值内存。

```{.python .input #memory-precision-measuring-memory-1}
%%tab pytorch
gpu, V = d2l.try_gpu(), config['vocab_size']
model = d2l.GPT(**{**config, 'num_blks': 2}).to(gpu)
gpt_loss(model, torch.randint(0, V, (1, 1024), device=gpu)).backward()
peaks = {}  # The step above was a warm-up
for n in (1024, 2048, 4096, 8192):  # Tokens per step, in sequences of 1,024
    X = torch.randint(0, V, (n // 1024, 1024), device=gpu)
    model.zero_grad(set_to_none=True)
    peaks[n] = d2l.peak_memory(lambda: gpt_loss(model, X).backward())
    print(f'{n:5d} tokens: peak {peaks[n] / 2**30:.2f} GiB above the weights')
for n in (2048, 4096):  # Growth per token from n to 2n tokens
    slope = (peaks[2 * n] - peaks[n]) / n
    print(f'{n:5d} to {2 * n:5d} tokens: measured {slope / 2**10:.0f} KiB '
          f'per token; counted {(2 * block + head) / 2**10:.0f} KiB')
```

```{.python .input #memory-precision-measuring-memory-3}
%%tab jax
key = d2l.get_key()
model = nnx.eval_shape(
    lambda: d2l.GPT(**{**config, 'num_blks': 2}, rngs=nnx.Rngs(key)))
graphdef, params, rest = nnx.split(model, nnx.Param, ...)
grad_fn = jax.jit(jax.grad(
    lambda params, rest, X: gpt_loss(nnx.merge(graphdef, params, rest), X)))
peaks = {}
for n in (1024, 2048, 4096, 8192):  # Tokens per step, in sequences of 1,024
    X = jax.ShapeDtypeStruct((n // 1024, 1024), jnp.int32)
    plan = grad_fn.lower(params, rest, X).compile().memory_analysis()
    peaks[n] = plan.output_size_in_bytes + plan.temp_size_in_bytes
    print(f'{n:5d} tokens: peak {peaks[n] / 2**30:.2f} GiB above the weights')
for n in (2048, 4096):  # Growth per token from n to 2n tokens
    slope = (peaks[2 * n] - peaks[n]) / n
    print(f'{n:5d} to {2 * n:5d} tokens: planned {slope / 2**10:.0f} KiB '
          f'per token; counted {(2 * block + head) / 2**10:.0f} KiB')
```

在较小规模下固定开销仍然可见。一旦它们可以忽略不计，
峰值就随词元数成比例增长，而每词元的增量
正是要与我们计数对比的数字。

:begin_tab:`pytorch`
实测峰值每词元增长约 905 KiB，比我们数出的 511 KiB 多出 393 KiB。这部分
超出发生在反向传播开始之时，此时所有前向激活都仍然存活：交叉熵的反向
传播会具体化关于对数概率的梯度和关于 logits 的梯度——
两个每个词元 $V = 50{,}257$ 个 fp32 值的临时张量
（高于已保存张量计数约
$8V \approx 393$ KiB/词元）。
:end_tab:

:begin_tab:`jax`
从 4,096 到 8,192 词元，XLA 规划的峰值每词元增长约 690 KiB，
与原始 VJP 计数的 692 KiB 相同。因此编译后的程序每词元
需要的内存与 `jax.vjp` 记录的一样多，在损失处没有
可测的超出，计数可以直接当作预算使用。
:end_tab:

:begin_tab:`pytorch`
我们可以用 PyTorch 的分配器历史 API，可视化 4,096 词元上一个 Adam
训练步的完整分配时间线：
:end_tab:

```{.python .input #memory-precision-measured-peak-memory-1}
%%tab pytorch
X = torch.randint(0, V, (4, 1024), device=gpu)
opt = torch.optim.Adam(model.parameters())
gpt_loss(model, X).backward()  # A first step creates the moment estimates
opt.step()
opt.zero_grad(set_to_none=True)

# _snapshot, _record_memory_history and the keys of their records are a
# private API of PyTorch 2.11 and may change between versions
events = lambda: torch.cuda.memory._snapshot()['device_traces'][0]
start = torch.cuda.memory_allocated()
torch.cuda.memory._record_memory_history()  # Record from here on
loss = gpt_loss(model, X)
forward_end = len(events())
loss.backward()
backward_end = len(events())
opt.step()
opt.zero_grad(set_to_none=True)
trace = events()
torch.cuda.memory._record_memory_history(enabled=None)
```

:begin_tab:`pytorch`
把 `trace` 上带符号的字节变化（`alloc` 减 `free_completed`）累加，并按
`forward_end` 和 `backward_end` 分段，就画出训练步三个阶段中活跃内存的
轨迹：
:end_tab:

```{.python .input #memory-precision-measuring-memory-2}
%%tab pytorch
sign = {'alloc': 1, 'free_completed': -1}  # Other actions change nothing
sizes = torch.tensor([sign.get(e['action'], 0) * e['size'] for e in trace])
series = ((start + sizes.cumsum(0)) / 2**30).tolist()
bounds = [0, forward_end, backward_end, len(trace)]
phases = list(zip(bounds[:-1], bounds[1:]))
d2l.plot([list(range(a, b)) for a, b in phases],
         [series[a:b] for a, b in phases], 'allocation event',
         'allocated (GiB)', legend=['forward', 'backward', 'optimizer step'])
```

:begin_tab:`pytorch`
轨迹从 $12N$（权重和两个 Adam 矩）开始，
在前向传播中随各块线性爬升，
在 logits 与反向传播开始处出现尖峰，
并随着激活被释放、梯度被分配而逐级下降。
:end_tab:

## 混合精度
:label:`subsec_mp-mixed`

混合精度训练（:numref:`sec_numerics`）将主权重、梯度、优化器矩、归一化、
残差流和损失都保持在 fp32，而让矩阵乘法和中间激活以 16 位浮点
运行（bf16 与 fp32 共享 8 位指数范围，无需损失缩放；或使用
需损失缩放的
fp16，:numref:`subsec_loss_scaling`）。

由于块归一化的两个残差流输入保持在 fp32（4 字节），而每块约 $20d$ 个
已保存值中的其余 18 个降为 bf16（2 字节），一块的已保存激活缩小到其
fp32 大小的约
$(2 \cdot 4 + 18 \cdot 2) / (20 \cdot 4) = 0.55$：

```{.python .input #memory-precision-mixed-precision-1}
%%tab pytorch
block16, head16 = bytes_per_token(config, bf16=True)
print(f'one block: {block16 / 2**10:.0f} KiB per token in bf16, '
      f'{block16 / block:.2f} of fp32')
print(f'embedding, output layer, and loss: {head16 / 2**10:.0f} KiB per token')
```

```{.python .input #memory-precision-mixed-precision-1}
%%tab jax
block16, head16 = bytes_per_token(config, bf16=True)
print(f'one block: {block16 / 2**10:.0f} KiB per token in bf16, '
      f'{block16 / block:.2f} of fp32')
print(f'embedding, output layer, and loss: {head16 / 2**10:.0f} KiB per token')
```

单块降到其 fp32 激活字节的 $0.58\text{--}0.60$。然而，在训练步中
持有 bf16 权重副本会把固定参数内存从 $16N = 15.1$ GiB 增加到
$18N = 17.0$ GiB，只给激活留下 7.0 GiB。激活的节省与额外的
权重副本大体相互抵消，24 GiB 显卡上的最大词元
容量只扩大了
15–27%。

bf16 混合精度的主要收益是速度而非容量：在 RTX 4090 上，bf16
张量核的算力为 165 TFLOP/s，是 tf32 与 fp32 的 82.6 TFLOP/s 的两倍。为了把
张量核的作用（tf32 对标量 fp32）与 16 位操作数的作用（bf16 对 tf32）
分开，我们对一个计算受限、宽度 8,192 的三层 MLP，在 2,048 个样本的批量上
做一次 SGD 训练步的基准测试（$1.1 \times 10^{12}$
FLOPs/步：82.6 TFLOP/s 下屋顶线下限 13.3 ms，165 TFLOP/s 下
6.7 ms，外加带宽受限的 SGD 更新约 1.3 ms）。

```{.python .input #memory-precision-mixed-precision-2}
%%tab pytorch
sizes = [(64 * 64, 8192), (8192, 8192), (8192, 10)]  # (inputs, outputs)
mlp = nn.Sequential(nn.Linear(*sizes[0], bias=False), nn.ReLU(),
                    nn.Linear(*sizes[1], bias=False), nn.ReLU(),
                    nn.Linear(*sizes[2], bias=False)).to(gpu)
for layer in mlp[::2]:  # Weights drawn from N(0, 0.02^2)
    nn.init.normal_(layer.weight, std=0.02)
X_mlp = torch.randn(2048, 64 * 64, device=gpu)
y_mlp = torch.randint(0, 10, (2048,), device=gpu)
opt = torch.optim.SGD(mlp.parameters(), lr=0.01)

def step(bf16):
    with torch.autocast(X_mlp.device.type, torch.bfloat16, enabled=bf16):
        l = F.cross_entropy(mlp(X_mlp), y_mlp)
    l.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
```

```{.python .input #memory-precision-mixed-precision-2}
%%tab jax
def net_fn(params, X, dtype):
    h = X.astype(dtype)
    for W in params[:-1]:
        h = jax.nn.relu(h @ W.astype(dtype))
    return h @ params[-1].astype(dtype)

sizes = [(64 * 64, 8192), (8192, 8192), (8192, 10)]  # (inputs, outputs)
mlp_params = [jax.random.normal(k, s) * 0.02
              for k, s in zip(jax.random.split(d2l.get_key(), 3), sizes)]
X_mlp = jax.random.normal(d2l.get_key(), (2048, 64 * 64))
y_mlp = jax.random.randint(d2l.get_key(), (2048,), 0, 10)

def loss_fn(params, X, y, dtype):
    logits = net_fn(params, X, dtype).astype(jnp.float32)
    return optax.softmax_cross_entropy_with_integer_labels(logits, y).mean()

def sgd_step(params, X, y, dtype):
    grads = jax.grad(loss_fn)(params, X, y, dtype)
    return [p - 0.01 * g for p, g in zip(params, grads)]

step = jax.jit(sgd_step, static_argnums=3)
args = mlp_params, X_mlp, y_mlp
```

接下来，我们精确统计 MLP 前向与反向矩阵乘法的乘加操作数（`macs`）与总
`flops`，并定义 `report` 以毫秒和 TFLOP/s 为单位对每种精度格式做
基准测试：

```{.python .input #memory-precision-mixed-precision-3}
%%tab pytorch, jax
# Two FLOPs per multiply-add, in the forward pass, the weight gradients, and
# the input gradients of every layer but the first
macs = sum(i * o for i, o in sizes)  # Per example and pass
flops = 2 * len(X_mlp) * (3 * macs - sizes[0][0] * sizes[0][1])
print(f'{flops:.2e} FLOPs per step')

def report(desc, f):
    """Print the time per call of f and the arithmetic rate it achieves."""
    t = d2l.Benchmark(f).time
    print(f'{desc}: {1000 * t:5.2f} ms, {flops / t / 1e12:3.0f} TFLOP/s')
```

现在我们在严格标量的 `'fp32'`、张量核 `'tf32'` 与混合精度 `'bf16'`
之间运行 `report`：

```{.python .input #memory-precision-mixed-precision}
%%tab pytorch
torch.set_float32_matmul_precision('highest')  # True fp32
report('fp32', lambda: step(False))
torch.set_float32_matmul_precision('high')  # fp32 matmuls may use tf32
report('tf32', lambda: step(False))
report('bf16', lambda: step(True))
```

```{.python .input #memory-precision-mixed-precision}
%%tab jax
with jax.default_matmul_precision('highest'):  # True fp32
    report('fp32', lambda: step(*args, jnp.float32))
report('tf32', lambda: step(*args, jnp.float32))
report('bf16', lambda: step(*args, jnp.bfloat16))
```

标量单元上的真 fp32 只达到其 82.6 TFLOP/s 峰值的约 60%，因为每次乘加和
地址计算都要争抢指令发射槽；张量核上的 tf32 达到同一峰值的约 90%，
在不改变存储类型的情况下把训练步时间砍去三分之一。从 tf32 换到 bf16
又把训练步加速 $1.5\text{--}1.75\times$（接近
$6.7 + 1.3 = 8.0$ ms 的下限加更新，因为 fp32 的 SGD 更新和权重转换
并不会缩小）。

## 激活检查点
:label:`subsec_mp-checkpointing`

要让卡上能容纳的词元数成倍增长，一个训练步必须存储更少的激活。
*激活检查点*（:numref:`subsec_activation_checkpointing`，
:cite:`Chen.Xu.Zhang.ea.2016`）在前向传播中只保存每个
Transformer 块的输入（$d$ 个 fp32 值，即每词元 $4d$ 字节），
并在反向传播中一次重新计算一个块的内部激活。
这用一次额外的前向传播（约多 33% 的计算，即 $8N$ 而非
$6N$ FLOPs/词元）换取把 $L$ 个块每词元的峰值内存从
$L a + a_\textrm{out} + \Delta$ 降到至多

$$
L \cdot 4d + a + a_\textrm{out} + \Delta,
$$

其中 $a$ 是当前正在重新计算的那一个块，$\Delta$ 是实测峰值高于计数的
超出量（:numref:`subsec_mp-measuring`）。

```{.python .input #memory-precision-activation-checkpointing-1}
%%tab pytorch, jax
M_gpu, d, L = 24 * 2**30, config['num_hiddens'], config['num_blks']
slope = (peaks[8192] - peaks[4096]) / 4096  # Growth per token, measured
excess = slope - (2 * block + head)  # Measured peak above the count
budgets = {  # Configuration: (fixed bytes, bytes per token at the peak)
    'fp32, count': (16 * N, L * block + head),
    'fp32, measured': (16 * N, L * block + head + excess),
    'bf16, measured': (18 * N, L * block16 + head16 + excess),
    'fp32, checkpointing': (16 * N, L * 4 * d + block + head + excess),
    'bf16, checkpointing': (18 * N, L * 4 * d + block16 + head16 + excess)}
for name, (fixed, per_token) in budgets.items():  # M(n) <= M_gpu
    print(f'{name:19s}: {per_token / 2**20:.2f} MiB per token, room for '
          f'{(M_gpu - fixed) / per_token:6,.0f} tokens')
```

使用逐块检查点后，18 个块合计只存储 $18 \times 8 = 144$
KiB/词元（少于单是输出层和损失的部分），把词元预算提高了三倍多
（达到 10,000–15,000 词元）。注意在检查点之下，bf16 实际
能容纳的词元反而比 fp32 *更少*：bf16 权重副本多出的 $2N$ 字节，
加上（PyTorch 中）更大的 bf16 输出层和损失，超过了单块重算
所节省的激活。到了这一步，输出 logits 和交叉熵损失主导每词元
内存；在一个独立的检查点内按词元分块计算输出投影和损失，
只需 $2dV / (6N) \approx 3\%$ 的额外 FLOPs
即可消除该瓶颈（练习
:exref:`ex_mp-chunked-loss`）。

我们在一个 4 块的堆叠上、用两个 1,024 词元的序列
测量逐块检查点（它应存储 $5 \times 4d = 40$ KiB/词元，
覆盖四个块的输入和最终输出）：

```{.python .input #memory-precision-activation-checkpointing}
%%tab pytorch
blocks = d2l.GPT(**{**config, 'num_blks': 4}).to(gpu).blks
def stack(H, remat):
    for blk in blocks:
        H = checkpoint(blk, H, use_reentrant=False) if remat else blk(H)
    return H.square().mean()

d = config['num_hiddens']
H1, H2 = (torch.randn(b, 1024, d, device=gpu, requires_grad=True)
          for b in (1, 2))
for remat in (False, True):
    stored = (saved_bytes(stack, H2, remat)
              - saved_bytes(stack, H1, remat)) / 1024
    stack(H2, remat).backward()  # Warm-up; allocates the gradients
    peak = d2l.peak_memory(lambda: stack(H2, remat).backward())
    t = d2l.Benchmark(lambda: stack(H2, remat).backward()).time
    print(f'checkpointing={remat!s:5}: stores {stored / 2**10:4.0f} KiB per '
          f'token, peak {peak / 2**30:.2f} GiB, {1000 * t:.0f} ms per step')
```

```{.python .input #memory-precision-activation-checkpointing}
%%tab jax
blocks = [nnx.split(blk, nnx.Param, ...) for blk in d2l.GPT(
    **{**config, 'num_blks': 4}, rngs=nnx.Rngs(d2l.get_key())).blks]
blk_params = [p for _, p, _ in blocks]
def stack(params, H, remat):
    def block(graphdef, p, rest, H):  # A block as a function of its weights
        return nnx.merge(graphdef, p, rest)(H)
    if remat:
        # On a CPU, XLA's default scheduler runs the recomputations early,
        # so that they coexist and the saving vanishes; setting XLA_FLAGS to
        # --xla_cpu_enable_concurrency_optimized_scheduler=false before JAX
        # starts restores it there
        block = jax.checkpoint(block, static_argnums=0)
    for (graphdef, _, rest), p in zip(blocks, params):
        H = block(graphdef, p, rest, H)
    return (H ** 2).mean()

d = config['num_hiddens']
H1, H2 = (jax.random.normal(d2l.get_key(), (b, 1024, d)) for b in (1, 2))
for remat in (False, True):
    f = lambda params, H: stack(params, H, remat)
    stored = (saved_bytes(f, blk_params, H2)
              - saved_bytes(f, blk_params, H1)) / 1024
    stack_grad = jax.jit(jax.grad(f))
    peak = d2l.peak_memory(stack_grad, blk_params, H2)
    t = d2l.Benchmark(lambda: stack_grad(blk_params, H2)).time
    print(f'checkpointing={remat!s:5}: stores {stored / 2**10:4.0f} KiB per '
          f'token, peak {peak / 2**30:.2f} GiB, {1000 * t:.0f} ms per step')
```

检查点把已保存张量降到精确预测的 40 KiB/词元，
大幅削减峰值激活内存，并使训练步时间延长约
25%（在单次额外前向传播 33% 的界限之内）。
*选择性重算* :cite:`Korthikanti.Casper.Lym.ea.2022` 不再重算整块，
而是保存昂贵的矩阵乘法输出，只重算 SwiGLU 门控乘积
这类便宜的逐元素
激活（练习 :exref:`ex_mp-selective`）。

## 梯度累积
:label:`subsec_mp-accumulation`

为了在不存储更多激活的情况下达到数十万词元的全局批量
$B_\textrm{global} = m \, B_\textrm{micro}$，*梯度累积*把全局批量
拆成 $m$ 个顺序执行的微批量，累积它们的梯度
（每个微批量的平均损失除以
$m$），最后运行一次优化器。

虽然梯度累积执行的算术与单个大批量相同，但第一个之后的每个微批量都要
读取运行中的梯度累加器和新梯度，并写入它们的和
（$12N$ 字节的内存流量），而微批量本身对 $n$ 个词元
执行 $6Nn$ FLOPs。相对于峰值计算时间，
这部分累加器流量的开销是

$$
\frac{12N / \beta}{6Nn / P} = \frac{2 I^*}{n},
$$

其中 $I^* = P/\beta$ 是屋脊点（:numref:`sec_perf_model`）。对 tf32
（$I^* = 82$）和 $n = 1{,}024$ 词元的微批量，这一开销在
$m - 1$ 个累积微批量的每一个上约为 16%；在 $n = 4{,}096$ 词元时
降到 4%。

我们在 2 块的 GPT 上，对按 1 个批次与按 $m = 4$ 个 1,024
词元的微批量处理的 4,096 词元，
同时验证数值等价性和内存/时间开销：

```{.python .input #memory-precision-accumulated-step}
%%tab pytorch
X = torch.randint(0, V, (4, 1024), device=gpu)  # 4,096 tokens per step

def accumulate(model, X, m):
    """Gradient of the loss on X in .grad, accumulated over m micro-batches."""
    model.zero_grad(set_to_none=True)
    for Xb in X.chunk(m):
        (gpt_loss(model, Xb) / m).backward()  # / m: the loss averages

accumulate(model, X, 1)
full = [p.grad.clone() for p in model.parameters()]  # One-batch gradient
for m in (1, 4):
    model.zero_grad(set_to_none=True)
    peak = d2l.peak_memory(accumulate, model, X, m)
    assert max((p.grad - g).norm() / g.norm()
               for p, g in zip(model.parameters(), full)) < 1e-2
    f = lambda: accumulate(model, X, m)
    times = 1000 * np.array([d2l.Benchmark(f).time for _ in range(5)])  # ms
    kernels = d2l.kernel_times(f)        # Device ms per step, per kernel
    busy = sum(kernels.values())
    products = sum(ms for name, ms in kernels.items()
                   if re.search(d2l.PRODUCT_KERNELS, name, re.I))
    print(f'{m} x {4096 // m:4d} tokens: peak {peak / 2**30:.2f} GiB above '
          f'the weights, {np.median(times):.0f} ms per step '
          f'({times.min():.0f} to {times.max():.0f}), device busy '
          f'{busy:.0f} ms\n{"":16s}matrix products {products:.0f} ms, '
          f'other kernels {busy - products:.0f} ms')
```

```{.python .input #memory-precision-accumulated-step}
%%tab jax
model = d2l.GPT(**{**config, 'num_blks': 2}, rngs=nnx.Rngs(d2l.get_key()))
graphdef, params, rest = nnx.split(model, nnx.Param, ...)
X = jax.random.randint(d2l.get_key(), (4, 1024), 0, config['vocab_size'])

def accumulate(params, rest, X, m):
    """Gradient of the loss on X, accumulated over m micro-batches."""
    loss = lambda params, Xb: gpt_loss(nnx.merge(graphdef, params, rest), Xb)
    def add(g, Xb):  # One micro-batch; / m because the loss averages
        g_b = jax.grad(loss)(params, Xb)
        return jax.tree.map(lambda a, b: a + b / m, g, g_b), None
    zeros = jax.tree.map(jnp.zeros_like, params)
    return jax.lax.scan(add, zeros, X.reshape(m, -1, X.shape[-1]))[0]

accumulate = jax.jit(accumulate, static_argnums=3)
full = accumulate(params, rest, X, 1)  # One-batch gradient
for m in (1, 4):
    plan = accumulate.lower(params, rest, X, m).compile().memory_analysis()
    peak = plan.output_size_in_bytes + plan.temp_size_in_bytes
    assert max(jax.tree.leaves(jax.tree.map(
        lambda a, b: jnp.linalg.norm(a - b) / jnp.linalg.norm(b),
        accumulate(params, rest, X, m), full))) < 1e-2
    f = lambda: accumulate(params, rest, X, m)
    times = 1000 * np.array([d2l.Benchmark(f).time for _ in range(5)])  # ms
    kernels = d2l.kernel_times(f)        # Device ms per step, per kernel
    busy = sum(kernels.values())
    products = sum(ms for name, ms in kernels.items()
                   if re.search(d2l.PRODUCT_KERNELS, name, re.I))
    print(f'{m} x {4096 // m:4d} tokens: peak {peak / 2**30:.2f} GiB above '
          f'the weights, {np.median(times):.0f} ms per step '
          f'({times.min():.0f} to {times.max():.0f}), device busy '
          f'{busy:.0f} ms\n{"":16s}matrix products {products:.0f} ms, '
          f'other kernels {busy - products:.0f} ms')
```

高于权重的峰值内存大约减半（因为 $4N = 0.77$ GiB 的持久梯度在
微批量之间保持分配，而激活内存降为四分之一），
训练步时间因累加器加法和小微批量上略低的
张量核效率而增加 10–20%。
因此最优的微批量总是能装进内存的最大
那个。

## 选择内存技术
:label:`subsec_mp-ladder`

:numref:`tab_mp-techniques` 按所对应的症状总结
这些内存技术。

:按症状划分的内存技术，及其对 :eqref:`eq_mp-budget` 的影响与代价。
:label:`tab_mp-techniques`

| 症状 | 技术 | 对内存的影响 | 代价 |
|---|---|---|---|
| 矩阵乘积主导训练步时间 | bf16 混合精度 | 激活 $\times 0.6$，权重副本使固定状态 $+2N$ | 8 位尾数舍入（fp16 还需损失缩放） |
| 有用的微批量装不进内存 | 激活检查点 | 每块存储的激活从 $a$ 到 $4d$ 字节/词元 | 一次额外前向传播（约多 25–33% 时间） |
| 输出层和损失主导 | 分块交叉熵损失 | 一次只处理一个词元分块的 $a_\textrm{out}$ 与 $\Delta$ | 输出投影多过一遍（约 3% FLOPs） |
| 全局批量超出微批量容量 | 梯度累积 | 无；全局批量增大 $m$ 倍 | 累加器流量 $2I^*/n$；每微批量重复读取权重 |
| $16N$ 参数状态单独占满显卡 | 分片权重、梯度与优化器状态（:numref:`sec_sharding`） | $k$ 块 GPU 上每块 $16N/k$ | GPU 间集合通信 |

对于单块 RTX 4090 上我们这个 10 亿参数的 GPT，bf16 混合精度
不做检查点即可容纳两三个 1,024 词元的序列，累积 256 个微批量
可达 524,288 词元的全局批量。但在 $6N$ FLOPs/词元下，
一个全局步需要 $3.2 \times 10^{15}$
FLOPs——单卡上每步至少 19 秒，10 万步（52B 词元）
要三个多星期。单块 GPU 能装下一个训练步，但跑完整个训练
需要多块 GPU（:numref:`sec_multi_gpu`）。

## 小结

训练步内存拆分为固定参数项（fp32 Adam 为 $16N$ 字节，
带 bf16 权重副本时 $18N$）和每词元激活项。
按三条微分规则（线性层保留输入，
逐元素函数保留输入或输出，乘积保留两个因子），
一个融合 SwiGLU Transformer 块每词元存储约 $20d$ 个值，
交叉熵损失存储 $V$ 个对数概率；损失处的反向临时量
可使峰值超过这一计数，所以我们要实测它。
混合精度在张量核上加速矩阵乘法，而总内存容量几乎不变；
激活检查点只存块输入（$4d$ 字节/词元），
代价是约 25% 的额外时间；梯度累积用装得下的微批量
构造大的全局批量，增加 $2I^*/n$ 的累加器流量
占比。

## 练习

1. **峰值落在哪里。** :numref:`fig_memory_anatomy`
   把训练步的峰值放在反向传播开始之时。
   考虑 $n$ 个相同层的堆叠，每层的参数占 $w$ 字节，
   其前向传播存储 $a$ 字节激活。
   假设反向传播开始时尚无梯度存在，
   且每层的反向传播释放它的 $a$ 字节激活
   并分配 $w$ 字节参数梯度。
    1. 写出反向传播处理完 $n$ 层中的 $j$ 层之后激活与梯度
       占有的字节数。证明当 $a > w$ 时峰值在反向传播
       开始处，当 $a < w$ 时在其结尾。
    1. 我们 GPT 的一个块持有约 $12d^2$ 参数，
       每词元存储约 $20d$ 个 fp32 值。
       每步词元数超过多少时峰值位于
       反向传播开始处？
    1. 在对 $m$ 个微批量做梯度累积时，
       第一个微批量的梯度在后面的微批量运行期间保持分配。
       求有累积时的峰值，以及累积使峰值低于
       单个全批量训练步的 $m$ 的取值。
   :exlabel:`ex_mp-peak`

:begin_tab:`pytorch`
2. [code] **优化器步的内存。** 用三种 `torch.optim.Adam` 配置构建
   :numref:`subsec_mp-measuring` 的两块 GPT：
   `foreach=False`、默认配置，
   以及 `fused=True`。
    1. 每种优化器各跑两个训练步。在第二步中，
       以梯度大小 $4N$ 为单位测量 `opt.step()` 期间分配的
       峰值额外字节。
    1. 从各实现更新参数张量的方式（逐个张量、
       批量多张量逐元素操作，或单个融合核）解释这三个测量值。
       优化器步何时会成为训练步的总体峰值？
:end_tab:

:begin_tab:`jax`
2. [code] **优化器步的内存。** 用 `optax.adam` 把
   :numref:`subsec_mp-measuring` 中编译后的梯度扩展成完整的 Adam
   更新。
    1. 为 512 词元编译该训练步，并以 $4N$ 为单位报告
       `memory_analysis()` 中的 `argument_size_in_bytes`、
       `output_size_in_bytes` 与 `temp_size_in_bytes`。
    1. 用覆盖参数与优化器状态的 `donate_argnums` 重新编译，报告
       `alias_size_in_bytes`，并解释缓冲区捐赠如何改变峰值内存。
:end_tab:

3. **累积下的裁剪。** 按范数 $\tau$ 的梯度裁剪用
   $\mathbf{g} \min(1, \tau / \|\mathbf{g}\|)$ 替换 $\mathbf{g}$。
   设 $\mathbf{g}_1, \ldots, \mathbf{g}_m$ 为按 $1/m$ 缩放、
   其和 $\mathbf{g}$ 即全局批量梯度的微批量梯度。
    1. 如果循环在把每个 $\mathbf{g}_i$ 加入累加器之前先裁剪它，
       累积梯度可达到的最大范数是多少？
       逐微批量裁剪何时与全局裁剪等价？
    1. 在缩放因子为 $S$ 的 fp16 损失缩放下，最后一个微批量之后
       累加器中是 $S \mathbf{g}$。循环必须以什么顺序做按 $S$ 的
       反缩放、裁剪和更新？
       如果 $S$ 在微批量之间变化会出什么问题？

:begin_tab:`pytorch`
4. [code] **fp16 梯度窗口。** ● fp16 的 5 位指数使其正规数范围为
   $2^{-14}$ 到 65,504，次正规数低至 $2^{-24}$。损失缩放
   :cite:`Micikevicius.Narang.Alben.ea.2018` 在 `backward()` 之前把损失
   乘以 $S$，之后把梯度除以 $S$。使用
   :numref:`subsec_mp-mixed` 的 `mlp`、`X_mlp` 和 `y_mlp`
   以及真 fp32 参考梯度：
    1. 对所有非零参考梯度分量画 $\log_2 |g|$ 的直方图，
       找出能把 99.9% 的缩放后分量 $Sg$ 放入 fp16
       正规数范围的缩放因子 $S$。
    1. 对 $S = 2^0, 2^2, \ldots, 2^{24}$，在
       `torch.autocast('cuda', dtype=torch.float16)` 下计算梯度，按 $S$
       反缩放，并画出相对误差
       $\|\hat{\mathbf{g}} - \mathbf{g}\| / \|\mathbf{g}\|$。
       用 `torch.bfloat16` 重复。在 $S$ 的哪个窗口内 fp16 比 bf16
       更精确，为什么？
    1. 如果批量大小从 2,048 增长到 32,768，$S$ 的有效窗口如何移动？
:end_tab:

:begin_tab:`jax`
4. [code] **fp16 梯度窗口。** ● fp16 的 5 位指数使其正规数范围为
   $2^{-14}$ 到 65,504，次正规数低至 $2^{-24}$。损失缩放
   :cite:`Micikevicius.Narang.Alben.ea.2018` 在微分之前把损失乘以
   $S$，之后把梯度除以 $S$。使用
   :numref:`subsec_mp-mixed` 的 `mlp_params`、`X_mlp`、
   `y_mlp` 和 `loss_fn` 以及真 fp32 参考梯度：
    1. 对所有非零参考梯度分量画 $\log_2 |g|$ 的直方图，
       找出能把 99.9% 的缩放后分量 $Sg$ 放入 fp16
       正规数范围的缩放因子 $S$。
    1. 对 $S = 2^0, 2^2, \ldots, 2^{24}$，用 `jnp.float16` 计算梯度，
       按 $S$ 反缩放，并画出相对误差
       $\|\hat{\mathbf{g}} - \mathbf{g}\| / \|\mathbf{g}\|$。
       用 `jnp.bfloat16` 重复。在 $S$ 的哪个窗口内
       fp16 比 bf16 更精确，
       为什么？
    1. 如果批量大小从 2,048 增长到 32,768，$S$ 的有效窗口如何移动？
:end_tab:

:begin_tab:`pytorch`
5. [code] **选择性重算。** ● 逐块检查点只存储每个块的输入。通过
   `checkpoint` 的 `context_fn` 参数传入
   `torch.utils.checkpoint.create_selective_checkpoint_contexts`，
   可缓存所选算子（如 `torch.ops.aten.mm.default`）的输出并重算其余
   部分。
    1. 对我们 GPT 的一个块，在三种策略下列出已保存张量与重算的
       矩阵乘积：完整逐块检查点、缓存所有 `mm` 输出、
       以及缓存除 FFN 门控与上投影之外的
       所有 `mm` 输出。
    1. 在 :numref:`subsec_mp-checkpointing` 的 4 块堆叠上实现
       后两种策略，比较保存的字节/词元、峰值内存和
       训练步时间。
   :exlabel:`ex_mp-selective`
:end_tab:

:begin_tab:`jax`
5. [code] **选择性重算。** ● `jax.checkpoint` 接受 `policy` 参数，
   例如 `jax.checkpoint_policies.dots_with_no_batch_dims_saveable`，
   它保存权重矩阵乘法的输出
   并重算逐元素操作。
    1. 对我们 GPT 的一个块，在无检查点、默认 `jax.checkpoint` 和
       `dots_with_no_batch_dims_saveable` 三种策略下列出已保存残差与
       重算的矩阵乘积，并用 `jax.ad_checkpoint.print_saved_residuals`
       验证。
    1. 把该策略加入 :numref:`subsec_mp-checkpointing` 的
       4 块基准测试，比较保存的字节/词元、
       规划的峰值内存和训练步时间。
   :exlabel:`ex_mp-selective`
:end_tab:

6. [extended] **分块的损失。** ●● 在逐块检查点之下，我们 GPT 的
   输出层和交叉熵损失每词元占用的内存比全部 18 个块合起来
   还多，因为损失会为每个词元具体化
   $V = 50{,}257$ 个对数概率及其梯度。
    1. 编写输出投影和交叉熵损失，使其按大小 $n_c = 1024$ 的
       分块处理词元，并把每个分块包进一个检查点，
       使 logits 和对数概率一次只在一个分块中存在。
       验证损失和梯度与不分块的版本一致。
    1. 预测使用逐块检查点和分块损失时，我们 18 块 GPT 在 24 GiB
       显卡上的最大微批量大小，并在 2 块 GPT 上测量每词元内存斜率和
       训练步时间。
   :exlabel:`ex_mp-chunked-loss`

[Discussions](https://d2l.discourse.group/t/36790)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §13.4]{.kicker}

内存层次、精度与检查点<br>**参数与激活预算 · 混合精度（`bf16`/`tf32`）· 激活检查点 · 梯度累积**
:::
:::

::: {.slide title="10 亿参数的 GPT 在读到任何数据前就占满 24 GiB 中的 15 GiB"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **固定参数状态（$16N = 15.1\text{ GiB}$）：** 在 18 块、10 亿参数的 GPT 上，`fp32` 权重（$4N$）、梯度（$4N$）与 Adam 矩（$8N$）在 $24\text{ GiB}$ RTX 4090 上只留下 $8.9\text{ GiB}$。
- **每词元激活（$\sim 3\text{--}4\text{ MiB/词元}$）：** 保留 18 个块的前向激活，每个微批量只装得下 **2–3 个** $1{,}024$ 词元的序列。
- **弥合批量差距：** 要达到 $0.5\text{M+}$ 词元的全局批量，需要混合精度、激活检查点和梯度累积。
:::

::: {.col .fig .big}
@fig:ch13-perf-24gib-squeeze
:::
:::
:::

::: {.slide title="固定训练状态：Adam 中每参数 16 字节"}
[参数内存]{.kicker}

模型参数、梯度和优化器状态占用的内存只取决于参数量 $N$、优化器选择和精度——从不取决于批量大小：

| 优化器与精度配置 | 每参数存储的数组 | 字节/参数 | 1.01B GPT 状态 |
| :--- | :--- | :---: | :---: |
| **朴素 SGD（`float32`）** | 权重（$4\text{ B}$）+ 梯度（$4\text{ B}$） | $8\text{ B}$ | $7.5\text{ GiB}$ |
| **SGD + 动量（`float32`）** | 权重 + 梯度 + 速度（$4\text{ B}$） | $12\text{ B}$ | $11.3\text{ GiB}$ |
| **Adam / AdamW（`float32`）** | 权重 + 梯度 + 一阶与二阶矩（$8\text{ B}$） | **$16\text{ B}$** | **$15.1\text{ GiB}$** |
| **Adam，混合精度（`bf16`）** | 四项均为 `fp32`（$16\text{ B}$）+ `bf16` 权重副本（$2\text{ B}$） | **$18\text{ B}$** | **$17.0\text{ GiB}$** |

@!memory-precision-memory-per-parameter
:::

::: {.slide title="激活生命周期：峰值在反向传播开始时"}
[激活内存]{.kicker}

![](../img/mdl-perf-memory-anatomy.svg){width=76%}

- **前向累积，反向释放：** 每个前向层暂存其反向 VJP 所需的激活；反向传播时，每一层在生成参数梯度的同时消费并释放其保存的激活。
- **内存峰值出现的位置：** 总分配内存恰好在**从前的损失到反向传播开始的过渡处**达到最大。
:::

::: {.slide title="三条微分规则支配已保存的激活"}
[反向传播存储]{.kicker}

::: {.cols .vc}
::: {.col}
- **线性层（$\mathbf{Y} = \mathbf{X}\mathbf{W}$）：** 必须保存输入 $\mathbf{X}$，因为权重梯度 $\nabla_{\mathbf{W}}\mathcal{L} = \mathbf{X}^\top(\nabla_{\mathbf{Y}}\mathcal{L})$ 要乘以 $\mathbf{X}$。
- **逐元素非线性（$\mathbf{y} = f(\mathbf{x})$）：** 保存 $\mathbf{x}$（或 $\mathbf{y}$）以计算导数 $f'(\mathbf{x})$。
- **Hadamard 乘积（$\mathbf{z} = \mathbf{p} \odot \mathbf{q}$）：** **同时**保存 $\mathbf{p}$ 与 $\mathbf{q}$，这正是仅 SwiGLU 就要存储四个隐藏向量（$\approx 10.7d$ 个值/词元）的原因。
:::

::: {.col .fig .big}
@fig:ch13-perf-vjp-save-rules
:::
:::
:::

::: {.slide title="统计一个 Transformer 块：每词元约 20d 个值"}
[逐词元统计]{.kicker}

::: {.cols .vc}
::: {.col}
- **归一化与注意力（$8d\text{--}9d$）：** 两个 RMSNorm + 残差输入保存 $4d$，融合的 FlashAttention 保存 $\mathbf{Q}, \mathbf{K}, \mathbf{V}, \mathbf{O}$（$4d\text{--}5d$，避免 $T \times T$）。
- **SwiGLU FFN（$\approx 10.7d$）：** 保存门控 $\mathbf{g}$、$\textrm{SiLU}(\mathbf{g})$、上投影 $\mathbf{u}$ 及其乘积，宽度为 $\frac{8}{3}d$，使每块达到 **$a \approx 18.7d\text{--}20d$**（`fp32` 下 $149\text{--}160\text{ KiB/词元}$）。
- **输出头（$a_{\textrm{out}} + \Delta$）：** 最终归一化、$V$ 个 `fp32` 对数概率（$212\text{ KiB/词元}$），加上实测峰值高于该计数的超出量 $\Delta$。
:::

::: {.col .fig .big}
@fig:ch13-perf-block-activation-tally
:::
:::
:::

::: {.slide title="验证已保存字节：融合块每块 18.7d" only="pytorch"}
[自动微分存储钩子]{.kicker}

通过挂上 `torch.autograd.graph.saved_tensors_hooks`，并在 1 与 2 个序列之间、1 与 2 个块之间取差，我们分离出单个块（$a$）与输出头（$a_{\textrm{out}}$）每词元保存的精确字节数：

@!memory-precision-memory-per-token-2

- **与理论精确吻合：** 由于 PyTorch 将 `scaled_dot_product_attention`、`RMSNorm` 和 `F.silu` 作为单个融合核运行，每块存储理论最小值 **$18.7d = 149\text{ KiB/词元}$**。
:::

::: {.slide title="验证已保存字节：未融合残差与 XLA" only="jax"}
[VJP 残差统计]{.kicker}

在 XLA 编译之前检查 `jax.vjp` 返回的原始 VJP 残差，并在 1 与 2 个序列之间、1 与 2 个块之间相减，可测得未编译时的残差足迹：

@!memory-precision-memory-per-token-2

- **为什么原始 `jax.vjp` 记录 $29.0d$（$232\text{ KiB/词元}$）：** 由于 `nnx.RMSNorm` 和 `jax.nn.silu` 在 Python 中写成复合逐元素表达式，其内部中间量出现在未编译的 VJP 树中（XLA 稍后在 `jax.jit` 中融合并重算其中许多）。
:::

::: {.slide title="24 GiB GPU 上的训练步内存预算"}
[内存预算]{.kicker}

把固定参数状态（梯度跨微批量持续存在时为 $16N$ 字节）与 $L$ 个块每词元 $a$ 字节、输出头每词元 $a_{\textrm{out}}$ 字节结合起来，即得 $n$ 个词元的总内存预算：

$$M(n) \;\approx\; 16N \;+\; n\,(L a + a_{\textrm{out}}) \;\le\; M_{\textrm{GPU}}$$

- **固定参数下限（$N = 1.01 \times 10^9$）：** $16N = 15.1\text{ GiB}$，在 $24\text{ GiB}$ RTX 4090 上留给激活和反向临时量的只有 $M_{\textrm{GPU}} - 16N = \mathbf{8.9\text{ GiB}}$。
- **最大微批量词元数（$L = 18$ 块）：** 在 $La + a_{\textrm{out}} \approx 2.8\text{--}4.3\text{ MiB/词元}$ 下，单个微批量至多容纳 **$2{,}000\text{--}3{,}200$ 词元**（2 或 3 个长度 $1{,}024$ 的序列）。
- **深度翻倍到 36 块（$N = 1.92\text{B}$）：** 固定状态 $16N = 28.6\text{ GiB} > 24\text{ GiB}$——不把 $16N$ 状态分片到多块 GPU 上，连一个词元都装不下（§{sec_sharding}）。
:::

::: {.slide title="实测峰值内存：8V 的交叉熵超出" only="pytorch"}
[峰值内存对计数]{.kicker}

在 2 块 GPT 上测量 $1{,}024$ 到 $8{,}192$ 词元的实际峰值内存（`torch.cuda.max_memory_allocated`），揭示高于已保存激活计数的额外 $\Delta \approx 393\text{ KiB/词元}$：

@!memory-precision-measuring-memory-1

- **多出的 $393\text{ KiB/词元}$ 从何而来：** 在 `backward()` 的一开始，当所有前向激活和 $V$ 个已保存对数概率仍存活时，交叉熵的反向传播会具体化两个宽度 $V = 50{,}257$ 的 `float32` 梯度张量（分别关于对数概率和 logits：$2 \times 4V = 8V \approx 393\text{ KiB/词元}$）。
:::

::: {.slide title="用 XLA memory_analysis() 规划峰值内存" only="jax"}
[峰值内存对计数]{.kicker}

在 JAX 中，XLA 提前规划静态缓冲区分配；在 `ShapeDtypeStruct` 占位符上查询 `compile().memory_analysis()`，无需分配任何一个 GPU 张量即可预测峰值内存：

@!memory-precision-measuring-memory-3

- **规划与计数吻合：** 从 $4{,}096$ 到 $8{,}192$ 词元，规划的峰值每词元增长约 $690\text{ KiB}$，与原始 VJP 计数的 $692\text{ KiB}$ 相同（$2 \times 29d$ 加输出头），因此 $\Delta \approx 0$，计数可直接当作预算。
:::

::: {.slide title="前向、反向与更新各阶段的分配时间线" only="pytorch"}
[分配器轨迹]{.kicker}

记录 $4{,}096$ 词元上一个 Adam 训练步中的每个 CUDA 缓存分配器事件，可视化激活与梯度的锯齿状生命周期：

@!memory-precision-measuring-memory-2

- **三个清晰的阶段：** 内存从 $12N$（权重 + 两个 Adam 矩）开始，在**前向传播**中沿各块阶梯式爬升，在 logits 与**反向**开始时的损失梯度处出现尖峰，随激活被释放而逐级下降，并在**优化器步**中短暂分配临时量。
:::

::: {.slide title="混合精度：fp32 主状态与 bf16 计算"}
[混合精度]{.kicker}

::: {.cols .vc}
::: {.col}
- **`bfloat16` 中的线性与注意力矩阵乘法（$2\text{ B}$）：** 张量核吞吐量翻倍至 $165\text{ TFLOP/s}$，每块激活存储削减 $\sim 40\%$。
- **`float32` 中的主状态与归约（$4\text{ B}$）：** 防止小更新（$\eta g \sim 10^{-5}w$）被舍入为零，并保持 RMSNorm、残差与交叉熵的精度。
- **无需损失缩放：** `bfloat16` 与 `float32` 共享 8 位指数（$\sim 10^{\pm 38}$ 范围）。
:::

::: {.col .fig .big}
@fig:ch13-perf-mixed-precision-flow
:::
:::
:::

::: {.slide title="bf16 把块激活削减 40% 但增加 2N 状态"}
[精度与容量]{.kicker}

在 `bfloat16` 混合精度下，每块的两个残差流输入保持 `float32`（$4\text{ B}$），而约 $20d$ 个已保存向量中的其余 $18$ 个降为 `bfloat16`（$2\text{ B}$），预测为 `float32` 块激活大小的 $(2 \cdot 4 + 18 \cdot 2) / (20 \cdot 4) = 0.55$：

@!memory-precision-mixed-precision-1

- **为什么总词元容量几乎不增长（$\sim 15\text{--}27\%$）：** 在训练步中缓存 `bfloat16` 权重副本把固定参数内存从 $16N = 15.1\text{ GiB}$ 抬到 $18N = 17.0\text{ GiB}$（激活余量从 $8.9 \to 7.0\text{ GiB}$ 收缩），而且巨大的 `float32` 损失对数概率（$a_{\textrm{out}}$）并不缩小。
:::

::: {.slide title="张量核加速：标量 fp32 与 tf32 与 bf16"}
[精度与吞吐]{.kicker}

混合精度主要是一种**速度**优化。对计算受限的 3 层宽度 8192 MLP 的一个 SGD 训练步做基准测试（$1.1 \times 10^{12}\text{ FLOPs/步}$；$82.6\text{ TFLOP/s}$ 下计算下限 $13.3\text{ ms}$，$165.2\text{ TFLOP/s}$ 下 $6.7\text{ ms}$，外加 `fp32` SGD 更新的 $1.3\text{ ms}$），以分离张量核执行与 16 位操作数的作用：

@!memory-precision-mixed-precision

- **标量 `fp32` $\to$ 张量核 `tf32`（$\sim 1.5\times$）：** 同样的 $82.6\text{ TFLOP/s}$ 理论上限和 32 位存储，但张量核分块指令达到 $\sim 90\%$ 利用率，而标量 ALU 仅 $\sim 60\%$。
- **张量核 `tf32` $\to$ `bf16`（$1.5\text{--}1.75\times$）：** 矩阵乘时间减半到约 $6.7\text{ ms}$，而带宽受限的 `fp32` SGD 更新（$1.3\text{ ms}$）与权重转换保持不变。
:::

::: {.slide title="激活检查点：O(L) 个输入，一次只活一个块"}
[激活检查点]{.kicker}

::: {.cols .vc}
::: {.col}
$$\textrm{峰值/词元} \;=\; L \cdot 4d \;+\; a \;+\; a_{\textrm{out}} \;+\; \Delta$$

- **前向传播：** 只在 $L = 18$ 个块边界中的每一处存储 `fp32` 输入（$18 \times 8\text{ KiB} = \mathbf{144\text{ KiB/词元}}$，低于原来的 $2.7\text{ MiB/词元}$）。
- **反向传播：** 恰好在穿过块 $\ell$ 反传之前重跑块 $\ell$ 的前向传播，一次只让 **1 个块**的内部激活（$a$）存活，FLOPs 额外 $\le 33\%$。
:::

::: {.col .fig}
@fig:ch13-perf-activation-checkpointing
:::
:::
:::

::: {.slide title="精度与检查点之间的词元容量"}
[容量对比]{.kicker}

对我们 18 块、10 亿参数的 GPT 评估 $M(n) \le 24\text{ GiB}$，显示检查点如何改变激活容量：

@!memory-precision-activation-checkpointing-1

- **微批量扩大 3 倍以上：** 逐块检查点把容量从约 $2{,}800$ 词元扩大到 **约 $10{,}000\text{--}15{,}000$ 词元**。
- **出人意料的交互：** 在完整逐块检查点之下，`bf16` 反而比 `fp32` 装得*更少*，因为它多出的 $2N = 1.9\text{ GiB}$ 的 `bf16` 权重副本（以及 PyTorch 中更大的输出层和损失）超过了单个重算块所节省的部分。
:::

::: {.slide title="测量检查点：40 KiB/词元与 +25% 时间"}
[检查点基准测试]{.kicker}

在 4 块堆叠上（`float32`、$d = 2048$），检查点只存储 4 个块输入加最终输出（$5 \times 4d = 40\text{ KiB/词元}$）：

@!memory-precision-activation-checkpointing

- **精确存储与适度开销：** 已保存字节降到精确的 $40\text{ KiB/词元}$ 预测值，峰值内存大幅下降，训练步时间只增加 **约 $25\%$**（低于 $33\%$ 的 FLOPs 界限，因为融合的反向核吸收了逐元素重算）。
:::

::: {.slide title="选择性重算与分块交叉熵损失"}
[定向重算]{.kicker}

当逐块检查点把全部 18 个块降到 $144\text{ KiB/词元}$ 后，两种细化手段针对剩下的瓶颈：

- **选择性重算（Korthikanti 等，2022）：** 矩阵乘法占一个块 FLOPs 的大头，而逐元素操作（SwiGLU 的约 $5d$ 个激活门与乘积，或未融合的 $T \times T$ 注意力分数）占其激活字节的大头。缓存 `mm` 输出、只重算便宜的逐元素操作，能以几乎为零的额外 FLOPs 换取可观的内存节省。
- **分块的输出投影与交叉熵损失：** 由于输出 logits 与损失（$a_{\textrm{out}} + \Delta \approx 605\text{ KiB/词元}$）现在每词元占用的内存是**全部 18 个被检查点化的块总和的 $4\times$**，在一个检查点内按 $1{,}024$ 词元的分块计算输出投影与交叉熵，只需 $2dV / (6N) \approx 3\%$ 的额外 FLOPs 即可消除宽度为 $V$ 的尖峰。
:::

::: {.slide title="梯度累积与 2I*/n 的流量开销"}
[梯度累积]{.kicker}

::: {.cols .vc}
::: {.col}
$$\frac{t_{\textrm{累加器流量}}}{t_{\textrm{微批量计算}}} \;=\; \frac{12N / \beta}{6Nn / P} \;=\; \frac{2 I^*}{n}$$

- **达到大的全局批量（$B_{\textrm{global}} = m\,B_{\textrm{micro}}$）：** 在 $m$ 个各含 $n$ 词元的顺序微批量上求和 $\frac{1}{m}\nabla\mathcal{L}_i$，最后只更新一次 Adam。
- **$2I^*/n$ 的流量税：** 每个微批量读取旧梯度（$4N$）、新梯度（$4N$）并写入其和（$4N$）；在不需要额外检查点时，总是使用装得下的最大微批量 $n$。
:::

::: {.col .fig}
@fig:ch13-perf-grad-accumulation
:::
:::
:::

::: {.slide title="测量累积：峰值减半，梯度精确一致"}
[累积基准测试]{.kicker}

把我们 2 块 GPT 上的 $4{,}096$ 词元拆成 $m = 4$ 个 $1{,}024$ 词元的微批量，在把激活内存削减为四分之一的同时复现精确的全批量梯度：

@!memory-precision-accumulated-step

- **峰值内存与训练步时间：** 高于权重的峰值内存大约减半（降到 $4N = 0.77\text{ GiB}$ 的持久梯度缓冲加 $1{,}024$ 词元的激活），训练步时间按 $2I^*/n$ 的预测增加约 $10\text{--}18\%$。
:::

::: {.slide title="概念自测：内存预算、重算与累积"}
[检验你的理解]{.kicker}

把我们 18 块、10 亿参数 GPT（$d = 2048$，`bf16` 屋脊 $I^* = 164\text{ FLOP/byte}$）的本节内存与时间公式应用到两个设计问题上：

1. 假设我们要在单块 $24\text{ GiB}$ RTX 4090 上用 `bfloat16` 达到 $524{,}288$ 词元的全局批量。**2 个序列**的微批量（$n = 2{,}048$ 词元，$m = 256$）*无需*检查点即可装下，而 **4 个序列**（$n = 4{,}096$ 词元，$m = 128$）需要逐块检查点（约 $25\%$ 重算开销）。哪种方案更快完成全局步？
2. 在 $6N\text{ FLOPs/词元}$ 和 $165\text{ TFLOP/s}$ 峰值下，单块 RTX 4090 上一个 $524{,}288$ 词元全局步的最少计算时间是多少？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **无需检查点的 2 序列（$m = 256$）更快：** 其累加器开销为 $\frac{2 I^*}{n} = \frac{2 \times 164}{2048} \approx \mathbf{16\%}$，而带检查点的 4 序列要付 $8\%$ 的累加器开销加约 $25\%$ 的重算（总开销约 $\mathbf{33\%}$）。如果足够大的微批量已经装得下，永远不要开检查点。
2. **$6 \times (1.01 \times 10^9) \times 524{,}288 \approx 3.18 \times 10^{15}\text{ FLOPs/步}$**，在 $100\%$ 峰值下至少 **$\ge 19.2\text{ s/步}$**（有累积时约 $22\text{ s}$），10 万步要 25 天以上。单块 GPU 装得下这个训练步，但跑完整个训练需要多块 GPU。
:::
:::

::: {.slide title="小结：内存拆解与优化技术"}
[要点回顾]{.kicker}

| 技术 / 组成部分 | 对训练步内存 $M(n)$ 的影响 | 时间 / 计算代价 | 何时使用 |
| :--- | :--- | :--- | :--- |
| **固定 Adam 状态** | $16N\text{ B}$（`fp32`），$18N\text{ B}$（`bf16`） | 每步固定 | 基线：参数 + 梯度 + 2 个矩缓冲 |
| **块激活（$a$）** | 每词元约 $20d$ 个值（`fp32` 下 $160\text{ KiB}$） | 基线前向/反向 | 线性输入（$4d$）+ 注意力（$4d$）+ SwiGLU（$11d$） |
| **`bf16` 混合精度** | 块激活 $\times 0.6$，状态 $+2N$ | **快 $1.5\text{--}1.75\times$** | 在张量核 GPU 上始终开启（无需损失缩放） |
| **块检查点** | 块存储 $La \to L \cdot 4d + a$ | 训练步时间 $+25\text{--}33\%$ | 当有用的微批量 $n$ 装不进 $M_{\textrm{GPU}}$ 时 |
| **分块交叉熵** | 消除宽度 $V$ 的 $a_{\textrm{out}} + 8V$ 峰值 | $+3\%$ FLOPs（$2dV$） | 当词表 $V$ 主导检查点后的内存时 |
| **梯度累积** | 在 $M(B_{\textrm{micro}})$ 中运行 $B_{\textrm{global}} = m \, B_{\textrm{micro}}$ | $+\frac{2I^*}{n}$ 累加器流量 | 在有限 GPU 上达到大的全局批量 |
:::
