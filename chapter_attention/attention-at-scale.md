# 注意力的代价
:label:`sec_attention-at-scale`

长上下文语言模型单次前向就要处理数万乃至数十万 token。由于稠密自注意力对每一对位置都计算一个分数，其运算量与朴素的内存占用都随序列长度 $n$ 二次增长。在 $n = 8{,}192$ 时，单个头要计算 $6.7 \times 10^7$ 对查询--键（float32 下 256 MiB）。

多年来，$O(n^2)$ 的内存一直被视为精确注意力不可回避的成本。随后 :citet:`Rabe.Staats.2021`——在 :citet:`Milakov.Gimelshein.2018` 的*在线 softmax*算法的基础上——证明精确注意力从不需要物化 $n \times n$ 的分数矩阵，而 *FlashAttention* :cite:`Dao.Fu.Ermon.ea.2022` 把分块在线 softmax 变成了一个 IO 感知的 GPU 核，既比朴素注意力更快，内存又是线性的。

本节计算稠密注意力的 FLOPs 与内存，在 GPU 上做基准，推导分块在线 softmax，并把分块实现与融合的 FlashAttention 核同朴素物化矩阵做对比。

```{.python .input #attention-at-scale-the-cost-of-attention}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #attention-at-scale-the-cost-of-attention}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #attention-at-scale-the-cost-of-attention-1}
%%tab pytorch
from torch.nn.attention import SDPBackend, sdpa_kernel
```

## 二次的时间与内存

### 计算 FLOPs

对于宽度为 $d$、含 $H$ 个宽度 $d_h = d/H$ 的头、在 $n$ 个 token 上运行的多头自注意力层，其多头复杂度计数（:numref:`sec_multihead-attention`）加上逐行 softmax 给出

$$
\underbrace{8 n d^2}_{\textrm{projections}} \;+\;
\underbrace{4 n^2 d}_{\textrm{scores and mixing}} \;+\; O(Hn^2)
\quad \textrm{FLOPs}.
$$
:eqlabel:`eq_attn-layer-flops`

二次项 $4n^2 d$（$H$ 个头合计的 $\mathbf{Q}\mathbf{K}^\top$ 占 $2n^2 d_h$、$\mathbf{A}\mathbf{V}$ 占 $2n^2 d_h$）一旦 $n > 2d$ 就会超过线性的 $8nd^2$ 投影项。对 GPT-2 small（$d = 768$，$n = 1{,}024$），投影仍占主导；对 $d = 4{,}096$、$n = 131{,}072$ 的模型，$n / (2d) = 16$，因此打分与混合所需的 FLOPs 是注意力投影的 $16\times$（一旦计入 :numref:`chap_transformers` 的前馈网络，则约为整个 Transformer 块的 $5\times$，把块级交叉点移到 $n \approx 6d$）。

### 计算内存
:label:`subsec_attn-counting-memory`

在超长上下文中，内存往往比算术先成为瓶颈。朴素实现会同时物化 $n \times n$ 的分数矩阵与 $n \times n$ 的 softmax 权重矩阵，在 float32 下每个头和每条序列消耗 $8n^2$ 字节（投影只需 $O(nd)$）。在 $n = 8{,}192$、$d_h = 64$ 的单个头上，$\mathbf{Q}, \mathbf{K}, \mathbf{V}$ 合计仅占 6 MiB，而两个 $n \times n$ 缓冲就要 512 MiB；$n = 131{,}072$ 时，单个 float32 注意力矩阵就需要 64 GiB。训练时，若在 $n = 8{,}192$ 下保存 GPT-2 small 全部 12 层、12 个头的注意力权重，每条序列需要 $144 \times 256\textrm{ MiB} = 36\textrm{ GiB}$。

我们用 `d2l.peak_memory`（:numref:`sec_use_gpu`）在一个 float32 头（$d_h = 64$）上验证 $8n^2$ 字节的临时内存占用：

```{.python .input #attention-at-scale-counting-memory-1}
%%tab pytorch
def attention(Q, K, V):
    """softmax(Q K^T / sqrt(d_h)) V through the full score matrix."""
    scores = Q @ K.transpose(-2, -1) / math.sqrt(Q.shape[-1])
    return torch.softmax(scores, dim=-1) @ V
```

```{.python .input #attention-at-scale-counting-memory-1}
%%tab jax
def attention(Q, K, V):
    """softmax(Q K^T / sqrt(d_h)) V through the full score matrix."""
    scores = Q @ K.swapaxes(-2, -1) / math.sqrt(Q.shape[-1])
    return jax.nn.softmax(scores, axis=-1) @ V
```

在序列长度 $n \in \{2048, 4096, 8192, 16384\}$ 上求值 `d2l.peak_memory(attention, Q, Q, Q)` 证实：$n$ 每翻一倍，临时内存分配就翻两番，与 $8n^2$ 字节完全吻合：

```{.python .input #attention-at-scale-counting-memory-3}
%%tab pytorch
d_h = 64
for n in [2048, 4096, 8192, 16384]:
    Q = torch.randn(n, d_h, device=d2l.try_gpu())
    mem = d2l.peak_memory(attention, Q, Q, Q)  # Allocator high-water mark
    print(f'n = {n:5d}: measured {mem/2**20:7.1f}'
          f' MiB, predicted 8n^2 B = {8*n*n/2**20:7.1f} MiB')
```

```{.python .input #attention-at-scale-counting-memory-3}
%%tab jax
d_h = 64
for n in [2048, 4096, 8192, 16384]:
    Q = jax.random.normal(d2l.get_key(), (n, d_h))
    mem = d2l.peak_memory(attention, Q, Q, Q)  # XLA's compile-time scratch
    print(f'n = {n:5d}: XLA temp {mem/2**20:7.1f}'
          f' MiB, predicted 8n^2 B = {8*n*n/2**20:7.1f} MiB')
```

### 测量时间

用 `d2l.Benchmark`（:numref:`sec_use_gpu`）计时同样的前向，确认了运行时间的二次增长——前提是 $n$ 大到足以摊销核启动延迟（$n \ge 8{,}192$）：

```{.python .input #attention-at-scale-counting-memory-2}
%%tab pytorch
for n in [2048, 4096, 8192, 16384]:
    Q = torch.randn(n, d_h, device=d2l.try_gpu())
    print(d2l.Benchmark(lambda: attention(Q, Q, Q), desc=f'n = {n:5d}'))
```

```{.python .input #attention-at-scale-counting-memory-2}
%%tab jax
attention_jit = jax.jit(attention)
for n in [2048, 4096, 8192, 16384]:
    Q = jax.random.normal(d2l.get_key(), (n, d_h))
    print(d2l.Benchmark(lambda: attention_jit(Q, Q, Q), desc=f'n = {n:5d}'))
```

## 无需矩阵的精确注意力

### 分块在线 softmax

乍一看，softmax 分母 $\sum_{j'} \exp(a_{j'})$ 与数值稳定所需的行最大值 $\max_{j'} a_{j'}$（:numref:`subsec_softmax-implementation-revisited`）似乎要求在加权任何值之前先看到全部 $n$ 个分数。*在线 softmax* :cite:`Milakov.Gimelshein.2018` 通过按大小为 $c$ 的块处理键、并在每个查询上维护三个运行统计量来回避这种两遍要求：运行最大分数 $m$、运行分母和 $s = \sum_j e^{a_j - m}$，以及未归一化的输出累加器 $\mathbf{o} = \sum_j e^{a_j - m} \mathbf{v}_j$。

当新的一批分数 $\{a_j\}$ 与值 $\{\mathbf{v}_j\}$ 到达时，把运行最大值更新为 $m' = \max(m, \max_j a_j)$ 需要用 $e^{m - m'}$ 缩放此前累计的和 $s$ 与输出 $\mathbf{o}$：

$$
\begin{aligned}
m' &= \max\big(m, \max_j a_j\big), \\
s' &= s\, e^{m - m'} + \sum\nolimits_j e^{a_j - m'}, \\
\mathbf{o}' &= \mathbf{o}\, e^{m - m'} + \sum\nolimits_j e^{a_j - m'}\, \mathbf{v}_j.
\end{aligned}
$$
:eqlabel:`eq_online-softmax`

例如，若块 1 的分数为 $(1, 3)$，则 $m = 3$、$s = e^{-2} + e^0 \approx 1.135$。若块 2 的分数为 $(5, 2)$，新最大值为 $m' = 5$，于是块 1 的和按 $e^{3 - 5} = e^{-2}$ 缩放，并加上 $e^{5 - 5} + e^{2 - 5}$，得到 $s' = e^{-4} + e^{-2} + e^0 + e^{-3} \approx 1.203$——与预先知道全局最大值 $5$ 时按标准 softmax 算出的分母完全相同。最后一个块处理完后，$\mathbf{o} / s$ 与 $\mathrm{softmax}(\mathbf{a})\mathbf{V}$ 在浮点舍入误差内相等，而内存中任何时刻只保留一个 $n \times c$ 的分数条带（:numref:`fig_online-softmax`, :cite:`Rabe.Staats.2021`）。

![在线 softmax 逐键块处理分数矩阵：内存中只有当前 $n \times c$ 的分数条带，外加所有查询的运行最大值、和与输出 $\mathbf{m}, \mathbf{s}, \mathbf{O}$；完整的 $n \times n$ 矩阵从不被存储。](../img/mdl-attention-online-softmax.svg)
:label:`fig_online-softmax`

### 分块实现
:label:`subsec_attn-chunked`

我们把物化完整矩阵的 `causal_attention` 与 `chunked_attention` 做对比，后者按宽度 `chunk_size=512` 逐块遍历键--值块，并利用 :eqref:`eq_online-softmax`（初始化 $m$ 时用 `finfo(dtype).min` 屏蔽未来位置，以避免整块被因果屏蔽时出现 $-\infty - (-\infty) = \mathrm{NaN}$；参见练习 :exref:`ex_attention-at-scale-running-maximum`d）。

```{.python .input #attention-at-scale-a-chunked-implementation-1}
%%tab pytorch
def causal_attention(Q, K, V):
    """Reference: causal attention with the full score matrix."""
    scores = Q @ K.transpose(-2, -1) / math.sqrt(Q.shape[-1])
    mask = d2l.causal_mask(Q.shape[-2], device=Q.device)
    scores.masked_fill_(~mask, torch.finfo(Q.dtype).min)
    return torch.softmax(scores, dim=-1) @ V

def chunked_attention(Q, K, V, chunk_size=512):
    """Exact causal attention, one n-by-chunk_size block at a time."""
    n, d_h = Q.shape
    m = torch.full((n, 1), torch.finfo(Q.dtype).min, device=Q.device)
    s = torch.zeros(n, 1, device=Q.device)
    O = torch.zeros(n, V.shape[-1], device=Q.device)
    pos_q = torch.arange(n, device=Q.device)[:, None]
    for start in range(0, n, chunk_size):
        Kc, Vc = K[start:start + chunk_size], V[start:start + chunk_size]
        pos_k = torch.arange(start, start + Kc.shape[0], device=Q.device)
        scores = Q @ Kc.T / math.sqrt(d_h)
        scores.masked_fill_(pos_k[None, :] > pos_q, torch.finfo(Q.dtype).min)
        m_new = torch.maximum(m, scores.max(dim=-1, keepdim=True).values)
        scale = torch.exp(m - m_new)                  # Rescale the past
        P = torch.exp(scores - m_new)
        s = s * scale + P.sum(dim=-1, keepdim=True)
        O = O * scale + P @ Vc
        m = m_new
    return O / s
```

```{.python .input #attention-at-scale-a-chunked-implementation-1}
%%tab jax
def causal_attention(Q, K, V):
    """Reference: causal attention with the full score matrix."""
    scores = Q @ K.swapaxes(-2, -1) / math.sqrt(Q.shape[-1])
    mask = d2l.causal_mask(Q.shape[-2])
    scores = jnp.where(mask, scores, jnp.finfo(scores.dtype).min)
    return jax.nn.softmax(scores, axis=-1) @ V

def chunked_attention(Q, K, V, chunk_size=512):
    """Exact causal attention, one n-by-chunk_size block at a time."""
    (n, d_h), d_v = Q.shape, V.shape[-1]
    assert n % chunk_size == 0, 'lax.scan needs equal-sized blocks'
    pos_q = jnp.arange(n)[:, None]
    def block(carry, chunk):
        m, s, O = carry
        Kc, Vc, start = chunk
        pos_k = start + jnp.arange(chunk_size)
        scores = Q @ Kc.T / math.sqrt(d_h)
        scores = jnp.where(pos_k[None, :] > pos_q,
                           jnp.finfo(scores.dtype).min, scores)
        m_new = jnp.maximum(m, scores.max(axis=-1, keepdims=True))
        scale = jnp.exp(m - m_new)                    # Rescale the past
        P = jnp.exp(scores - m_new)
        s = s * scale + P.sum(axis=-1, keepdims=True)
        O = O * scale + P @ Vc
        return (m_new, s, O), None
    init = (jnp.full((n, 1), jnp.finfo(Q.dtype).min), jnp.zeros((n, 1)),
            jnp.zeros((n, d_v)))
    chunks = (K.reshape(-1, chunk_size, d_h), V.reshape(-1, chunk_size, d_v),
              jnp.arange(0, n, chunk_size))           # Blocks, their starts
    (m, s, O), _ = jax.lax.scan(block, init, chunks)
    return O / s
```

`chunked_attention` 与 `causal_attention` 在 float32 精度内一致（$\sim 10^{-6}$），同时把峰值内存从 $O(n^2)$ 降到 $O(nc)$：

```{.python .input #attention-at-scale-a-chunked-implementation-2}
%%tab pytorch
n, d_h = 2048, 64
Q, K, V = (torch.randn(n, d_h, device=d2l.try_gpu()) for _ in range(3))
err = (chunked_attention(Q, K, V) - causal_attention(Q, K, V)).abs().max()
print(f'maximum deviation: {float(err):.2e}')
```

```{.python .input #attention-at-scale-a-chunked-implementation-2}
%%tab jax
n, d_h = 2048, 64
Q, K, V = (jax.random.normal(k, (n, d_h))
           for k in jax.random.split(d2l.get_key(), 3))
# Full fp32 matrix products: the GPU default (TF32) would perturb the two
# computations differently, at the 1e-4 level
with jax.default_matmul_precision('highest'):
    err = jnp.abs(chunked_attention(Q, K, V)
                  - causal_attention(Q, K, V)).max()
print(f'maximum deviation: {float(err):.2e}')
```

在 $n \in \{2048, 4096, 8192, 16384\}$ 上比较 `d2l.peak_memory`，证实 `chunked_attention` 用线性的 $O(nc)$ 扩展取代了 `causal_attention` 的二次 $O(n^2)$ 内存曲线：

```{.python .input #attention-at-scale-a-chunked-implementation-3}
%%tab pytorch
lengths, mems = [2048, 4096, 8192, 16384], [[], []]
for n in lengths:
    Q = torch.randn(n, d_h, device=d2l.try_gpu())
    mems[0].append(d2l.peak_memory(causal_attention, Q, Q, Q) / 2**20)
    mems[1].append(d2l.peak_memory(chunked_attention, Q, Q, Q) / 2**20)
print(f'n = {n:,}: full matrix {mems[0][-1]:6.1f} MiB, '
      f'chunked {mems[1][-1]:6.1f} MiB')
d2l.plot(lengths, mems, 'sequence length n', 'peak memory (MiB)',
         legend=['full matrix', 'chunked'], xscale='log', yscale='log')
```

```{.python .input #attention-at-scale-a-chunked-implementation-3}
%%tab jax
lengths, mems = [2048, 4096, 8192, 16384], [[], []]
for n in lengths:
    Q = jax.random.normal(d2l.get_key(), (n, d_h))
    mems[0].append(d2l.peak_memory(causal_attention, Q, Q, Q) / 2**20)
    mems[1].append(d2l.peak_memory(chunked_attention, Q, Q, Q) / 2**20)
print(f'n = {n:,}: full matrix {mems[0][-1]:6.1f} MiB, '
      f'chunked {mems[1][-1]:6.1f} MiB')
d2l.plot(lengths, mems, 'sequence length n', 'XLA temp memory (MiB)',
         legend=['full matrix', 'chunked'], xscale='log', yscale='log')
```

### 内存流量与融合核

GPU 的计算单元执行矩阵算术的速度，比其片外设备内存传输数据的速度快几个数量级（例如在 RTX 4090 上，float16 约 $\sim 165$ TFLOP/s，而内存带宽仅 $\sim 1$ TB/s；参见 :numref:`chap_performance`）。数据中心显卡用高带宽内存（HBM）构建这种内存，RTX 4090 则用 GDDR6X。我们沿用 FlashAttention 论文的做法，把两种设备内存都记作 HBM。朴素注意力是*受内存带宽限制*的：它把 $n \times n$ 分数矩阵写入 HBM、读回做 softmax、把 $n \times n$ 权重写入 HBM、再读回乘以 $\mathbf{V}$——即以很低的算术强度在 HBM 上搬移 $4n^2$ 个浮点数（练习 :exref:`ex_attention-at-scale-arithmetic-intensity` 与 :exref:`ex_attention-at-scale-tiled-traffic`）。像 `chunked_attention` 这样的 Python 循环仍会启动独立的 GPU 核，把每个 $n \times c$ 条带读写回 HBM，因此它减少了峰值内存分配，却没有减少 HBM 总流量。

*FlashAttention* :cite:`Dao.Fu.Ermon.ea.2022` 对查询与键都做了分块，使得每个分数块及其运行统计量 $(m, s, \mathbf{o})$ 在整个循环期间完全驻留在快速的片上 SRAM 中，从不触碰 HBM。对于反向传播，它不保存 $n \times n$ 注意力权重，而是让前向只存每个查询的标量对数归一化因子 $\ell = m + \log s$（$O(n)$ 内存），并在反向传播时在片上重算分数块。

我们把框架提供的融合 FlashAttention 核与 `causal_attention` 在 $B = 2$ 条序列、$H = 8$ 个头、$d_h = 64$、$n = 8{,}192$、float16 下做基准。加入一次不加掩码的融合运行，可以把 $O(n^2)$ HBM 流量带来的加速与跳过上三角因果块约 $1.5\times$ 的加速分开：

:begin_tab:`pytorch`
融合核是 `F.scaled_dot_product_attention`。
:end_tab:

:begin_tab:`jax`
融合核是 `jax.nn.dot_product_attention`，并设 `implementation='cudnn'`。
:end_tab:

```{.python .input #attention-at-scale-the-bottleneck-is-memory-traffic}
%%tab pytorch
def fused_attention(Q, K, V, is_causal=True):
    """Attention in PyTorch's fused FlashAttention kernel."""
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        return F.scaled_dot_product_attention(Q, K, V, is_causal=is_causal)

B, H, n = 2, 8, 8192
X = torch.randn(B, H, n, d_h, device=d2l.try_gpu(), dtype=torch.float16)
# The unmasked kernel computes every tile: it shows what skipping saves
for name, f in [('naive', causal_attention), ('fused', fused_attention),
                ('fused, no mask',
                 lambda Q, K, V: fused_attention(Q, K, V, is_causal=False))]:
    t = d2l.Benchmark(lambda: f(X, X, X)).time
    mem = d2l.peak_memory(f, X, X, X)
    print(f'{name:>14}: {t*1e3:6.2f} ms, peak memory {mem/2**20:7.1f} MiB')
```

```{.python .input #attention-at-scale-the-bottleneck-is-memory-traffic}
%%tab jax
def fused_attention(Q, K, V, is_causal=True):
    """Attention in the fused cuDNN kernel."""
    # The kernel takes (batch, length, heads, width): swap axes 1 and 2
    Q, K, V = (A.swapaxes(1, 2) for A in (Q, K, V))
    O = jax.nn.dot_product_attention(Q, K, V, is_causal=is_causal,
                                     implementation='cudnn')
    return O.swapaxes(1, 2)

B, H, n = 2, 8, 8192
X = jax.random.normal(d2l.get_key(), (B, H, n, d_h), dtype=jnp.float16)
# The unmasked kernel computes every tile: it shows what skipping saves
for name, f in [('naive', causal_attention), ('fused', fused_attention),
                ('fused, no mask',
                 lambda Q, K, V: fused_attention(Q, K, V, is_causal=False))]:
    f_jit = jax.jit(f)
    t = d2l.Benchmark(lambda: f_jit(X, X, X)).time
    mem = d2l.peak_memory(f, X, X, X)
    print(f'{name:>14}: {t*1e3:6.2f} ms, XLA temp {mem/2**20:7.1f} MiB')
```

融合核把临时内存从 $\sim 4$ GiB（$16 \cdot 4n^2$ 字节）降到输出（16 MiB）的一个小倍数，并在接近 GPU 峰值矩阵吞吐量的情况下快了几倍。然而即便有融合核，精确注意力仍要做 $\Theta(n^2 d)$ 次算术运算；要实现线性时间复杂度，必须改变注意力机制本身（:numref:`sec_windowed-linear-attention`）。

## 小结

稠密自注意力每层需要 $8nd^2 + 4n^2d$ FLOPs，因此其二次的分数与混合开销一旦 $n > 2d$ 就会超过线性投影。更糟的是，物化 $n \times n$ 的分数与权重矩阵会在 float32 下为每个头分配 $8n^2$ 字节，使朴素注意力在现代 GPU 上受内存带宽限制。在线 softmax 通过按块处理键、并在每步维护运行最大值 $m$、归一化因子 $s$ 与值累加器 $\mathbf{o}$（每当 $m$ 增大，其部分和就按 $e^{m - m'}$ 重新缩放），在不引入近似的前提下消除了两个 $n \times n$ 缓冲。FlashAttention 把这个分块递推融合进快速的片上 SRAM，把片外内存降到 $O(n)$，在保持精确注意力及其 $\Theta(n^2 d)$ 算术量的同时取得数倍的墙钟加速。

## Exercises

1. **手算在线 softmax。** 一个查询在两个各含两个键的块中与四个键相遇。第一块的分数为 $(0, 2)$，第二块为 $(1, 3)$；第一块的值是数字 $1, 2$，第二块是 $3, 4$。
    1. 从 $m = -\infty$、$s = 0$ 和 $o = 0$ 出发，按块应用 :eqref:`eq_online-softmax`。记录每块之后的 $m$、$s$ 和 $o$，再相除得到输出。
    1. 直接计算四个 softmax 权重，并验证它们给出相同的结果。
    1. 最后一个块处理完后，构造 $\ell = m + \log s$，并仅凭各自的分数把四个权重重算为 $e^{a_j - \ell}$。验证它们与上一问的权重一致且和为 1，并解释为什么融合核的反向传播可以只保留 $\ell$ 而不保留 $m$ 和 $s$。

1. [code] **运行最大值。** 从 `chunked_attention` 中去掉运行最大值，使状态累积的是 $e^{a_j}$ 的普通和。在 float16 下、以放大 $10$ 倍的查询，运行 $\mathbf{Q}$、$\mathbf{K}$、$\mathbf{V}$ 及状态 $s$、$\mathbf{O}$。
    1. 运行前，先算出使 $e^x$ 在 float16 中仍为有限的最大的指数 $x$；并估计当宽度为 $64$ 的查询与键各元素独立服从标准正态时，被缩放分数中有多大比例会超过它。
    1. 运行修改后的函数，报告在哪个操作处首次出现无穷大或未定义的值。
    1. 解释为什么携带 $m$ 能把每个指数封顶为零。形如 $e^{a_j - m'}$ 且小于 float16 最小正数的项会舍入为零。对一行 $n$ 个键，把这类项对 $s$ 的总贡献（相对于最大分数那一项）界出来。
    1. `chunked_attention` 用 dtype 最负的有限值初始化 $m$，并用同一值屏蔽分数。取 $n = 2c$（每块 $c$ 个键），并让循环逆序访问这两个键块，使第一个被访问块中的每个分数对第一块查询都被屏蔽。追踪该查询在两轮迭代中的 $m$、$s$ 和 $\mathbf{O}$，并证明最终输出仍然精确。
   :exlabel:`ex_attention-at-scale-running-maximum`

1. **合并部分状态。** 固定一个查询，其分数为 $a_j$、值为 $\mathbf{v}_j$。对一组键 $B$，称由 $B$ 中的键单独经 :eqref:`eq_online-softmax` 产生的三元组 $(m_B, s_B, \mathbf{o}_B)$ 为 $B$ 的部分状态，使 $\mathbf{o}_B / s_B$ 为限制在 $B$ 上的注意力输出。
    1. 由两个部分状态推导不相交集合 $B$ 与 $B'$ 的部分状态 $B \cup B'$，并证明 :eqref:`eq_online-softmax` 是 $B'$ 为单个块时的特例。
    1. 证明该合并满足结合律与交换律。由此得出：键块可以按任意顺序处理，或并行处理后按深度 $\lceil \log_2 (n/c) \rceil$（每块 $c$ 个键）的树合并；并解释为什么这在单个查询于生成期间关注很长的缓存时很重要。
    1. 用单个数 $\ell_B = m_B + \log s_B$ 取代对 $(m_B, s_B)$，并把三元组记作 $(\ell_B, \bar{\mathbf{o}}_B)$，其中 $\bar{\mathbf{o}}_B = \mathbf{o}_B / s_B$。用这些量表达合并后的 $\ell$ 与 $\bar{\mathbf{o}}$，并证明 $\bar{\mathbf{o}}$ 是 $\bar{\mathbf{o}}_B$ 与 $\bar{\mathbf{o}}_{B'}$ 的凸组合，其权重只依赖 $\ell_B$ 与 $\ell_{B'}$。

1. **注意力的算术强度。** 考虑一个含 $n$ 个查询与键（宽度 $d_h$）及值（宽度 $d_v$）的头。它的两个矩阵乘积 $\mathbf{Q}\mathbf{K}^\top$ 与权重乘 $\mathbf{V}$ 分别耗费 $2n^2 d_h$ 和 $2n^2 d_v$ 次浮点运算，softmax 对每个分数耗费几次运算。
    1. 假设分数矩阵被写一次、由 softmax 读一次，其输出被写一次、由值乘读一次，全部以单精度完成。数出这四次搬运的字节数，以及读 $\mathbf{Q}$、$\mathbf{K}$、$\mathbf{V}$ 并写出输出所搬运的字节数。
    1. 忽略 softmax 算术，构造运算数与字节数之比，并在 $d_h$、$d_v$ 固定时令 $n \to \infty$。证明极限为 $(d_h + d_v)/8$，并说明 softmax 算术如何改变它。
    1. 把输入与分数改为 16 位格式后重做该极限。从 :numref:`tab_gpu_specs` 取 H100 或 B200 的 16 位吞吐量与内存带宽，计算每字节的运算数，并判断 $d_h = d_v = 64$ 的注意力在该卡上是受算术限制还是受内存流量限制。
   :exlabel:`ex_attention-at-scale-arithmetic-intensity`

1. **分块调度的流量。** ● 由练习 :exref:`ex_attention-at-scale-arithmetic-intensity`a，朴素层在 $n$ 的线性项之外，还要在主存之间搬移 $4n^2$ 个浮点数，因为分数矩阵与权重矩阵各被写一次、读一次。忽略所有与 $n$ 线性相关的流量。
    1. 假设 `chunked_attention` 一次执行一个操作，每个操作从主存读入输入、把输出写回。分别数出分数条带搬移的浮点数、$\mathbf{Q}$ 与累加器 $\mathbf{O}$ 搬移的浮点数，以及启动的操作数（均表示为 $n$、$c$、$d_h$ 的函数）。分块相对朴素层降低了这些量中的哪些？
    1. 融合核则把 $b$ 个查询的一个块、其输出累加器，以及各 $b$ 个键块与 $b$ 个值块保留在容量为 $M$ 个浮点数的快速内存中，满足 $4bd_h \leq M$；某块的分数与运行中的 $m$、$s$ 同样留在快速内存中。它每个查询块只加载一次，把所有键、值块流式送过，每个输出块只写一次。证明其在线性项之外的流量为 $2n^2 d_h / b$ 个浮点数，且最大的可行块给出 $\Theta(n^2 d_h^2 / M)$——这正是 :citet:`Dao.Fu.Ermon.ea.2022` 为 FlashAttention 证明的界。
    1. 在 $d_h \in \{64, 128, 256\}$、$M = 2^{16}$ 下计算融合流量与朴素流量之比，并说明头宽度如何限制分块带来的收益。
   :exlabel:`ex_attention-at-scale-tiled-traffic`

[Discussions](https://d2l.discourse.group/t/36772)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §10.5]{.kicker}

大规模注意力：内存带宽、在线 softmax 与 FlashAttention<br>**二次的 FLOP 与内存缩放 · 算术强度 · 分块在线 softmax · SRAM 分块 · FlashAttention**
:::
:::

::: {.slide title="为什么长上下文注意力会撞上内存墙"}
[Motivation]{.kicker}

::: {.cols .vc}
::: {.col}
- **二次的临时内存占用（每头 FP32 下 $8n^2$ 字节）：** 物化 $n \times n$ 的分数与 softmax 权重矩阵，在 $n = 1{,}024$ 时消耗 $8\text{ MiB}$、$n = 8{,}192$ 时消耗 $512\text{ MiB}$、在 $n = 131{,}072$ 时每头高达 **$128\text{ GiB}$**。
- **训练的乘数效应：** 在 $n = 8{,}192$ 下保存 GPT-2 small 全部 $144$ 个头的权重，每条序列需要 $36\text{ GiB}$。
- **突破：** 在线 softmax（Milakov & Gimelshein, 2018；Rabe & Staats, 2021）与 **FlashAttention**（Dao et al., 2022）以 **$O(n)$ 内存**计算*精确*注意力。
:::

::: {.col .fig .big}
@fig:ch10-attn-scale-memory-wall
:::
:::
:::

::: {.slide title="计算 FLOPs：分数何时超过投影"}
[Arithmetic Scaling]{.kicker}

::: {.cols .vc}
::: {.col}
- **每层 FLOP 分解：**
  $$\textrm{FLOPs} = 8 n d^2 + 4 n^2 d + O(H n^2)$$
- **交叉比值：** 把二次的分数与混合开销（$4n^2d$）除以线性的投影开销（$8nd^2$）得到 $n / (2d)$。
- **短上下文 vs. 长上下文：** $d = 768$、$n = 1{,}024$ 时投影占主导（$n/2d = 0.67$）；$d = 4{,}096$、$n = 131{,}072$ 时，注意力打分与混合的 FLOPs 超过全部投影之和的 **$16\times$**。
:::

::: {.col .fig}
@fig:ch10-attn-scale-flop-crossover
:::
:::
:::

::: {.slide title="计算内存：$8n^2$ 字节的临时占用"}
[Memory Allocation]{.kicker}

为什么朴素注意力在 `float32` 下每个头要分配 $8n^2$ 字节的临时内存？

::: {.cols .vc}
::: {.col}
- **两次 $n \times n$ 物化：** `scores = Q @ K.T / sqrt(d_h)` 分配 $4n^2$ 字节，而 `softmax(scores)` 在乘以 `V` 之前还要为权重分配第二个 $4n^2$-字节缓冲。
- **相比之下输入很小：** 在 $n = 8{,}192$、$d_h = 64$ 时，输入张量 $\mathbf{Q}, \mathbf{K}, \mathbf{V}$ 仅占 $3 \times 8{,}192 \times 64 \times 4\text{ B} = 6\text{ MiB}$，而两个 $n \times n$ 缓冲消耗 **$512\text{ MiB}$**（大 $85\times$）。
:::

::: {.col .fig}
@attention-at-scale-counting-memory-1
:::
:::
:::

::: {.slide title="在 GPU 上测量二次的内存与运行时间"}
[Empirical Benchmarks]{.kicker}

在单个 `float32` 头（$d_h = 64$）上测量峰值临时内存（`d2l.peak_memory`）与墙钟执行时间（`d2l.Benchmark`），证实了精确的 $8n^2$ 字节占用，以及 $n \ge 8{,}192$ 后每翻一倍 $n$ 就出现 $4\times$ 的时间跃升：

@!attention-at-scale-counting-memory-3

@!attention-at-scale-counting-memory-2
:::

::: {.slide title="为什么朴素 softmax 看似需要两遍"}
[The Two-Pass Bottleneck]{.kicker}

::: {.cols .vc}
::: {.col}
- **需要两个全局统计量：** 标准稳定 softmax 在加权任何值 $\mathbf{v}_j$ 之前，需要全局的行最大值 $m = \max_j a_j$ 与分母 $s = \sum_j \exp(a_j - m)$。
- **为什么必须保留 $m$？** 不减去 $m$ 时，$a_j \approx 11.09$ 以上 $\exp(a_j)$ 会在 `float16` 中溢出、$a_j \approx 88.7$ 以上在 `float32` 中溢出。
- **在线的洞见：** 按块处理键，并在新块包含更大的最大值 $m' > m$ 时*重新缩放*运行和。
:::

::: {.col .fig .big}
@fig:ch10-attn-scale-two-pass-vs-online
:::
:::
:::

::: {.slide title="推导分块在线 softmax"}
[Online Softmax Recurrence]{.kicker}

::: {.cols .vc}
::: {.col}
- **每个查询三个运行统计量：** 运行最大值 $m$、未归一化和 $s = \sum_j e^{a_j - m}$、未归一化输出 $\mathbf{o} = \sum_j e^{a_j - m}\mathbf{v}_j$。
- **块更新规则：**
  $$m' = \max\!\big(m, \max_j a_j\big), \quad s' = s\,e^{m - m'} + \sum_j e^{a_j - m'}$$
  $$\mathbf{o}' = \mathbf{o}\,e^{m - m'} + \sum_j e^{a_j - m'}\mathbf{v}_j$$
- **精确的输出：** 处理完所有块后，$\mathbf{o} / s = \mathrm{softmax}(\mathbf{a})\mathbf{V}$。
:::

::: {.col .fig}
@fig:ch10-attn-scale-online-recurrence
:::
:::
:::

::: {.slide title="实例演示：跨两个块的在线 softmax"}
[Step-by-Step Numerical Trace]{.kicker}

::: {.cols .vc}
::: {.col}
- **块 1（分数 $1, 3$）：** 令 $m_1 = 3$、$s_1 = e^{-2} + e^0 \approx 1.1353$。
- **块 2（分数 $5, 2$）：** 把最大值更新为 $m_2 = \max(3, 5) = 5$，按 $e^{3-5} = e^{-2}$ 缩放 $s_1$，再加 $e^0 + e^{-3}$，得到 $s_2 \approx 1.2034$。
- **满足结合律与交换律：** 先处理块 2 再处理块 1 时 $m = 5$（$e^{m-m'} = 1$），得到完全相同的和 $1.2034$。
:::

::: {.col .fig .big}
@fig:ch10-attn-scale-online-trace
:::
:::
:::

::: {.slide title="可视化条带化的在线 softmax 内存"}
[Linear Working Memory]{.kicker}

::: {.cols .vc}
::: {.col}
- **一次只持有一条条带：** 不物化 $n \times n$ 的分数矩阵，而只在内存中保留当前 $c$ 键块对应的 $n \times c$ 分数条带。
- **查询的运行状态：** 条带之外，我们存储 $\mathbf{m} \in \mathbb{R}^{n \times 1}$、$\mathbf{s} \in \mathbb{R}^{n \times 1}$ 和 $\mathbf{O} \in \mathbb{R}^{n \times d_v}$（合计 $O(n d_v)$ 个浮点数）。
- **内存降低：** 峰值分数内存从 $O(n^2)$ 降到 $O(nc)$，在块大小 $c$ 固定时**对 $n$ 是线性的**。
:::

::: {.col .fig}
![在线 softmax 沿键块扫过一个 $n \times c$ 条带，同时更新 $m$、$s$ 与 $\mathbf{O}$。](../img/mdl-attention-online-softmax.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="实现分块的因果注意力"}
[Code Implementation]{.kicker}

参考实现 `causal_attention` 物化完整的 $n \times n$ 分数矩阵；它是每个更快的核都必须对齐的基线：

@-attention-at-scale-a-chunked-implementation-1[1-6]
:::

::: {.slide title="实现分块的因果注意力（续）"}
[Code Implementation]{.kicker}

用 `finfo(dtype).min` 而非 $-\infty$ 做屏蔽，可让整块被屏蔽的块免于 $-\infty - (-\infty) = \mathrm{NaN}$：

@-attention-at-scale-a-chunked-implementation-1[8-]
:::

::: {.slide title="验证精确性与线性内存增长"}
[Chunked vs. Full-Matrix Benchmark]{.kicker}

::: {.cols .vc}
::: {.col}
- **精确到机器精度：** 在 $n = 2{,}048$、$d_h = 64$ 下，`chunked_attention` 与 `causal_attention` 在 $\sim 10^{-7}$ 内一致（`float32` 舍入）：

@!attention-at-scale-a-chunked-implementation-2

- **二次 $\to$ 线性内存：** 在 $n = 16{,}384$ 下，完整矩阵注意力消耗 $2{,}048\text{--}2{,}308\text{ MiB}$（$>2\text{ GiB}$），而 `chunked_attention`（$c = 512$）仅用 $\approx 36\text{--}132\text{ MiB}$（少 $>17\times$）。
:::

::: {.col .fig}
@!attention-at-scale-a-chunked-implementation-3
:::
:::
:::

::: {.slide title="硬件瓶颈：GPU HBM 与片上 SRAM"}
[GPU Memory Hierarchy]{.kicker}

::: {.cols .vc}
::: {.col}
- **张量核心 vs. HBM：** GPU 以 16 位矩阵算术执行 $\sim 165\text{--}1{,}000\text{ TFLOP/s}$，而片外设备内存仅能以 $\sim 1.0\text{ TB/s}$（GDDR6X，RTX 4090）到 $3.35\text{ TB/s}$（HBM，H100）传输数据：在 RTX 4090 上每传输 1 字节约 $164$ FLOPs。两种内存我们都记作 HBM。
- **片上 SRAM（数十 $\text{TB/s}$）：** 寄存器与 L1/共享内存比设备内存快一个数量级，但总共只容纳 $\sim 0.1\text{ GB}$。
- **为什么 Python 分块仍然慢：** 启动独立核会把每个 $n \times c$ 条带读写到缓慢的 HBM。
:::

::: {.col .fig .big}
@fig:ch10-attn-scale-sram-hierarchy
:::
:::
:::

::: {.slide title="朴素注意力的算术强度"}
[Roofline Analysis]{.kicker}

::: {.cols .vc}
::: {.col}
- **对 $n^2$ 个浮点数的四次 HBM 往返：** 朴素注意力把 $\mathbf{S}$ 写入 HBM、读回做 softmax、把 $\mathbf{A}$ 写入 HBM、读回乘 $\mathbf{V}$。
- **低的算术强度：**
  $$\textrm{Intensity} \;\xrightarrow{n \to \infty}\; \frac{d_h + d_v}{4}\;\textrm{FLOPs/byte (fp16)}$$
- **受内存限制的区间：** FP16 下 $d_h = d_v = 64$ 时，强度只有 $32\text{ FLOPs/byte}$——远低于 RTX 4090 约 $164\text{ FLOPs/byte}$ 的脊点。
:::

::: {.col .fig}
@fig:ch10-attn-scale-hbm-passes
:::
:::
:::

::: {.slide title="FlashAttention：在 SRAM 中对查询与键分块"}
[IO-Aware Kernel Fusion]{.kicker}

::: {.cols .vc}
::: {.col}
- **零 HBM 分数流量：** FlashAttention 把查询块 $\mathbf{Q}_i$ 与 $(m_i, s_i, \mathbf{O}_i)$ 载入片上 SRAM，把 $(\mathbf{K}_j, \mathbf{V}_j)$ 块从 HBM 流式送入，且只把 $\mathbf{O}_i / s_i$ 写回 HBM 一次。
- **HBM 流量界：** 选最大块大小 $b \propto M / d_h$，把二次的 HBM 流量从 $4n^2$ 降到 $\Theta(n^2 d_h^2 / M)$ 个浮点数。
- **$O(n)$ 的反向重算：** 只保存 $\ell_i = m_i + \log s_i$（每查询 1 个浮点数），并在反向传播时在片上重算 $\alpha_{ij} = \exp(a_{ij} - \ell_i)$。
:::

::: {.col .fig .big}
@fig:ch10-attn-scale-flash-tiling
:::
:::
:::

::: {.slide title="基准测试：融合的 FlashAttention vs. 朴素注意力" except="jax"}
[Code & Wall-Clock Speedup]{.kicker}

在 $B = 2$ 条序列、$H = 8$ 个头、$d_h = 64$、$n = 8{,}192$、`float16` 下，把 `causal_attention` 与框架的融合 FlashAttention 核做基准：

@attention-at-scale-the-bottleneck-is-memory-traffic
:::

::: {.slide title="基准测试：融合的 FlashAttention vs. 朴素注意力" only="jax"}
[Code & Wall-Clock Speedup]{.kicker}

我们把 `causal_attention` 与框架的融合 FlashAttention 核做基准。融合的 cuDNN 核要求 (batch, length, heads, width) 的布局，因此包装函数在进出时交换轴：

@-attention-at-scale-the-bottleneck-is-memory-traffic[1-7]
:::

::: {.slide title="基准测试：融合的 FlashAttention vs. 朴素注意力（续）" only="jax"}
[Code & Wall-Clock Speedup]{.kicker}

在 $B = 2$ 条序列、$H = 8$ 个头、$d_h = 64$、$n = 8{,}192$、`float16` 下对三者计时：

@attention-at-scale-the-bottleneck-is-memory-traffic[9-]
:::

::: {.slide title="分析融合核的加速与因果跳过"}
[Dissecting the Benchmark]{.kicker}

比较 `naive`、`fused`（因果）与 `fused, no mask`，可以把两种不同的加速来源分开：

- **1. 消除 HBM 分数流量（`naive` $\to$ `fused, no mask`）：** 把峰值临时内存从 $\sim 4{,}096\text{ MiB}$（$16 \times 4n^2$ 字节）降到输出张量（16 MiB）的一个小倍数（内存降低 $> 80\times$），并在接近峰值张量核心吞吐量（$2.7 \times 10^{11}\text{ FLOPs}$）下把执行快了几倍。
- **2. 因果块跳过（`fused, no mask` $\to$ `fused`）：** 因果掩码把对角线上方（$j > i$）的所有项清零，因此分块核可以跳过整片空的上三角块而不去计算它们。
- **为什么因果跳过是 $\sim 1.5\times$ 而非 $2\times$：** 对角块横跨 $j = i$，必须施加逐元素掩码；且跨变长因果行的线程块调度会带来少量负载均衡开销。
:::

::: {.slide title="融合核解决了什么——以及什么仍是 $O(n^2)$"}
[Architectural Perspective]{.kicker}

::: {.cols .vc}
::: {.col}
- **FlashAttention 解决的问题：** 消除 $\Theta(n^2)$ 的 HBM 分数与权重矩阵，把峰值临时内存降到 $\Theta(n d_h)$，把 HBM 流量降到 $\Theta(n^2 d_h^2 / M)$。
- **仍是 $\Theta(n^2)$ 的部分：** 总算术 FLOPs 仍按 $\Theta(n^2 d)$ 缩放，自回归 KV 缓存仍以 $O(n d)$ 增长——这引出**滑窗**与**线性注意力**（§{sec_windowed-linear-attention}）。
:::

::: {.col .fig .big}
@fig:ch10-attn-scale-solved-vs-open
:::
:::
:::

::: {.slide title="概念检查：在线 softmax 与内存流量"}
[Check Your Understanding]{.kicker}

逐一推演这三个系统与算法问题：

1. **对数和指数的反向重建：** 在线 softmax 的最后一个块产生 $(m, s, \mathbf{o})$ 之后，反向传播如何仅凭键 $j$ 的分数 $a_j$ 与唯一保存的标量 $\ell = m + \log s$ 恢复精确的 softmax 权重 $\alpha_j$？
2. **无运行最大值时的 float16 溢出：** 在 `float16`（最大有限值 $65{,}504 \approx e^{11.09}$）中，被缩放分数达到 $a_j = 12$ 时，若不减去运行最大值 $m$ 而直接累积原始的 $\sum_j e^{a_j}$，会发生什么？
3. **块大小 vs. 头宽度：** 用 FlashAttention 的 HBM 流量界 $\Theta(n^2 d_h^2 / M)$（片上 SRAM 大小为 $M$），在总宽度 $d$ 固定时把头宽度从 $d_h = 64$ 加倍到 $d_h = 128$，对最大块大小 $b$ 与 HBM 流量有何影响？
:::

::: {.slide title="概念检查：在线 softmax 与内存流量（答案）"}
[Check Your Understanding]{.kicker}

::: {.d2l-note}
**答案：**

1. **$\alpha_j = \exp(a_j - \ell)$**，因为 $\exp(a_j - m - \log s) = \exp(a_j - m) / s = \alpha_j$，每查询只需 1 个浮点数，而不必保存 $(m, s)$ 或全部 $n$ 个权重。
2. **立即溢出为 `inf`**，随后在输出归一化器中 `inf / inf = NaN`。携带 $m$ 保证 $a_j - m' \le 0$，使每个指数都落在 $(0, 1]$ 内。
3. **块大小 $b \le M / (4d_h)$ 减半**，因此需要两倍的 $\mathbf{K}, \mathbf{V}$ 遍数，且每头的二次 HBM 流量增长 $4\times$；在总宽度 $d$ 固定时头数减半，故总流量翻倍。
:::
:::

::: {.slide title="小结：注意力的计算代价"}
[Key Takeaways]{.kicker}

::: {.cols .vc}
::: {.col}
- **$O(n^2)$ 的 HBM 墙：** 朴素注意力每头分配 $8n^2$ 字节（$n = 128\text{K}$ 时 $128\text{ GiB}$），且严重受 HBM 带宽限制。
- **在线 softmax 递推：** 通过 $e^{m - m'}$ 重缩放，在一趟流式中更新运行量 $(m, s, \mathbf{o})$。
- **FlashAttention 分块：** 在片上 SRAM 内融合 $\mathbf{Q}\mathbf{K}^\top$、softmax 与 $\mathbf{P}\mathbf{V}$，HBM 内存为 $\Theta(n)$，并跳过空的上三角因果块。
:::

::: {.col .fig .big}
@fig:ch10-attn-scale-summary
:::
:::
:::
