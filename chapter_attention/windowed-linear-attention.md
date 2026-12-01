# 窗口与线性注意力
:label:`sec_windowed-linear-attention`

融合核（:numref:`sec_attention-at-scale`）消除了 $O(n^2)$ 中间分数矩阵，但它们的 $\Theta(n^2 d)$ FLOP 计数与键--值缓存仍随序列长度 $n$ 增长。然而处理 100,000 token 的文档时，多数 token 主要依赖局部上下文，只有偶尔的查找需要长程检索。

两种主要架构策略把注意力的计算代价降到 $O(n)$：

1. **滑窗注意力** :cite:`child2019generating,beltagy2020longformer` 把每个查询限制在它最近的 $w$ 个键上，把每层工作量降到 $O(nw)$，并把键--值缓存封顶在 $w$ 个 token。
2. **线性注意力** :cite:`Katharopoulos.Vyas.Pappas.ea.2020` 用分解核 $\phi(\mathbf{q})^\top \phi(\mathbf{k})$ 取代 softmax 核 $\exp(\mathbf{q}^\top\mathbf{k}/\sqrt{d_h})$，使键与值能累积进固定大小 $d_h \times d_v$ 的循环状态矩阵。

两种方法计算的都是与稠密 softmax 注意力不同的函数。本节分析滑窗如何以 tile 稀疏性换取单跳可达，推导线性注意力的并行、循环与分块形式，并说明为什么分解特征映射缺少 softmax 的锐化温度。

```{.python .input #windowed-linear-attention-windowed-and-linear-attention-1}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #windowed-linear-attention-windowed-and-linear-attention-1}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #windowed-linear-attention-windowed-and-linear-attention-2}
%%tab pytorch
from torch.nn.attention.flex_attention import create_block_mask, flex_attention
```

## 滑窗注意力

### 带状掩码

在宽度 $w$ 的因果*滑窗注意力*中，查询 $i$ 仅当 $j \le i$ 且 $i - j < w$ 时才关注键 $j$。因果性与局部性的这一合取，把 $n(n+1)/2$ 个活跃对的下三角替换为至多 $nw$ 对的对角带：

```{.python .input #attention-at-scale-attention-through-a-window}
%%tab pytorch
def window_mask(n, w, device=None):
    """Causal band: query i may attend to keys i - w + 1, ..., i."""
    i = torch.arange(n, device=device)
    return d2l.causal_mask(n, device=device) & (i[:, None] - i[None, :] < w)
```

```{.python .input #attention-at-scale-attention-through-a-window}
%%tab jax
def window_mask(n, w):
    """Causal band: query i may attend to keys i - w + 1, ..., i."""
    i = jnp.arange(n)
    return d2l.causal_mask(n) & (i[:, None] - i[None, :] < w)
```

### 深度上的感受野增长
:label:`subsec_attn-receptive-field`

正如堆叠的卷积随深度扩展感受野（:numref:`chap_cnn`），堆叠 $L$ 个宽度 $w$ 的滑窗层使信息每层向后传播 $w - 1$ 步，给出理论感受野

$$1 + L(w - 1)$$

个 token。例如，Mistral 7B v0.1 :cite:`Jiang.Sablayrolles.Mensch.ea.2023` 在 $L = 32$ 层用 $w = 4{,}096$，覆盖多达 $131{,}041$ 个 token。然而理论可达与直接检索不同：全自注意力在单跳内连接任意两个 token，而窗口堆叠要跨层经 $\lceil \Delta / (w - 1) \rceil$ 次顺序跳把事实传过距离 $\Delta$。中继的事实还在每一跳被稀释。:numref:`fig_window-receptive-field` 展示最小的情形：在均匀窗口平均（$w = 4$，$L = 4$）下，$\Delta = 12$ 边界的 token 沿单条四跳路径到达，权重 $(1/4)^4 = 1/256$，对比单个全局层的 $1/13$。

![堆叠的窗口对比一个全局层。左：四个宽度 $w = 4$ 的窗口层，右上角的输出依赖更早位置的一个锥形区域，$\Delta = 12$ 位置之前的输入沿单条四跳路径（蓝）到达，在均匀注意力权重下权重为 $(1/4)^4 = 1/256$。右：一个全局层以一跳连接同样两个位置，权重 $1/13$。](../img/mdl-attention-window-receptive-field.svg)
:label:`fig_window-receptive-field`

### 全局层

为在保留局部窗口大部分内存与计算节省的同时保住单跳长程检索，现代长上下文架构把 $r$ 个窗口层与一个全（*全局*）注意力层交错——例如 Gemma 3 每全局层用 $r = 5$ 个窗口层（$w = 1{,}024$） :cite:`Gemma.Team.2025`。由于窗口层在生成时只缓存最近 $\min(n, w)$ 个键与值（:numref:`sec_kv-cache`），交错把总 KV 缓存降到全全局堆叠的分数

$$
\frac{r \min(n, w) + n}{(r + 1)\, n} \;\xrightarrow{n \gg w}\; \frac{1}{r + 1}
$$

（$r = 5, w = 1{,}024$ 时在 $n = 8{,}192$ 处约 $27\%$、渐近 $1/6$）。

### Tiles in a Fused Kernel

在稠密 $n \times n$ 矩阵乘法内施加 `window_mask` 仍会计算全部 $n^2$ 个分数。要实现 $O(nw)$ 的时间与内存，实现必须只求值活跃带——例如把查询分组成大小 $w$ 的块、只关注当前与紧邻的前一个键块（共 $2nw$ 个分数）：

```{.python .input #attention-at-scale-a-linear-cost-implementation-1}
%%tab pytorch
def windowed_attention(Q, K, V, w):
    """Causal sliding-window attention in O(nw) time and memory."""
    n, d_h = Q.shape
    assert n % w == 0, 'blocks must tile the sequence exactly'
    Qb, Kb, Vb = (X.reshape(n // w, w, -1) for X in (Q, K, V))
    # Each query block attends to its own key block and the one before it
    prev = lambda X: torch.cat([torch.zeros_like(X[:1]), X[:-1]])
    Kb, Vb = torch.cat([prev(Kb), Kb], 1), torch.cat([prev(Vb), Vb], 1)
    i = torch.arange(w, device=Q.device)[:, None]      # Query in its block
    j = torch.arange(-w, w, device=Q.device)[None, :]  # Key offset from it
    first = torch.arange(n // w, device=Q.device)[:, None, None] == 0
    mask = (j <= i) & (i - j < w) & ~(first & (j < 0))  # No keys before 0
    scores = Qb @ Kb.transpose(-1, -2) / math.sqrt(d_h)
    return (d2l.masked_softmax(scores, mask) @ Vb).reshape(n, -1)
```

```{.python .input #attention-at-scale-a-linear-cost-implementation-1}
%%tab jax
def windowed_attention(Q, K, V, w):
    """Causal sliding-window attention in O(nw) time and memory."""
    n, d_h = Q.shape
    assert n % w == 0, 'blocks must tile the sequence exactly'
    Qb, Kb, Vb = (X.reshape(n // w, w, -1) for X in (Q, K, V))
    # Each query block attends to its own key block and the one before it
    prev = lambda X: jnp.concatenate([jnp.zeros_like(X[:1]), X[:-1]])
    Kb = jnp.concatenate([prev(Kb), Kb], 1)
    Vb = jnp.concatenate([prev(Vb), Vb], 1)
    i = jnp.arange(w)[:, None]                         # Query in its block
    j = jnp.arange(-w, w)[None, :]                     # Key offset from it
    first = jnp.arange(n // w)[:, None, None] == 0
    mask = (j <= i) & (i - j < w) & ~(first & (j < 0))  # No keys before 0
    scores = Qb @ Kb.swapaxes(-1, -2) / math.sqrt(d_h)
    return (d2l.masked_softmax(scores, mask) @ Vb).reshape(n, -1)
```

在 FlashAttention 或 FlexAttention 这类分块 GPU 核 :cite:`Dong.Feng.Guessous.ea.2025` 中，计算以 $b \times b$ tile 进行（FlexAttention 默认 $b = 128$），只有当 tile 的*全部* $b^2$ 个条目都被掩码时才跳过。在 $n = 2{,}048$、$b = w = 128$ 时，因果掩码访问 $T^2$ 个 tile 中的 $T(T+1)/2$ 个（$T = n/b = 16$ 时为 $53.1\%$），而滑窗只访问每个 tile 行的对角 tile 及其左邻（$2T - 1 = 31$ 个 tile，即 $12.1\%$；:numref:`fig_window-tiles`）：

```{.python .input #attention-at-scale-a-linear-cost-implementation-3}
%%tab pytorch
def tiles_visited(mask, b):
    """Fraction of b-by-b tiles of a mask that hold at least one True."""
    T = mask.shape[0] // b
    return mask.reshape(T, b, T, b).any(dim=(1, 3)).float().mean().item()

n, b, w = 2048, 128, 128
print(f'causal:  {tiles_visited(d2l.causal_mask(n), b):.1%} of tiles')
print(f'window:  {tiles_visited(window_mask(n, w), b):.1%} of tiles')
```

```{.python .input #attention-at-scale-a-linear-cost-implementation-3}
%%tab jax
def tiles_visited(mask, b):
    """Fraction of b-by-b tiles of a mask that hold at least one True."""
    T = mask.shape[0] // b
    return float(mask.reshape(T, b, T, b).any(axis=(1, 3)).mean())

n, b, w = 2048, 128, 128
print(f'causal:  {tiles_visited(d2l.causal_mask(n), b):.1%} of tiles')
print(f'window:  {tiles_visited(window_mask(n, w), b):.1%} of tiles')
```

![Tiles visited by a fused kernel, for $T = 16$ tile rows. Solid entries are allowed scores, and the faint remainder of a square marks a tile that the mask cuts but the kernel must still visit. The causal mask (left) visits $T(T+1)/2 = 136$ tiles and cuts only the $16$ on the diagonal. The window of width $w = b$ (right) visits the diagonal tile and its left neighbor in each row, $2T - 1 = 31$ tiles, and cuts every one of them.](../img/mdl-attention-window-tiles.svg)
:label:`fig_window-tiles`

Both `windowed_attention` and the framework's fused sliding-window kernel
match the
dense masked definition up to float32 round-off:

:begin_tab:`pytorch`
The fused kernel is `flex_attention` with `create_block_mask`.
:end_tab:

:begin_tab:`jax`
The fused kernel is `dot_product_attention` with `local_window_size=(w - 1, 0)`.
:end_tab:

```{.python .input #attention-at-scale-a-linear-cost-implementation-2}
%%tab pytorch
n, w, d_h = 2048, 128, 64
Q, K, V = (torch.randn(n, d_h, device=d2l.try_gpu()) for _ in range(3))
reference = d2l.masked_softmax(Q @ K.T / math.sqrt(d_h),
                               window_mask(n, w, Q.device)) @ V
# create_block_mask evaluates the band at every position and records which
# tiles are empty, full or cut by it; compiled, the kernel skips the empty ones
band = lambda batch, head, q, k: (k <= q) & (q - k < w)
block_mask = create_block_mask(band, None, None, n, n, device=Q.device)
fused = torch.compile(flex_attention)(Q[None, None], K[None, None],
                                      V[None, None], block_mask=block_mask)
for name, O in (('blocked', windowed_attention(Q, K, V, w)),
                ('fused kernel', fused[0, 0])):
    print(f'{name:>12}: maximum deviation '
          f'{float((O - reference).abs().max()):.2e}')
```

```{.python .input #attention-at-scale-a-linear-cost-implementation-2}
%%tab jax
n, w, d_h = 2048, 128, 64
Q, K, V = (jax.random.normal(k, (n, d_h))
           for k in jax.random.split(d2l.get_key(), 3))
with jax.default_matmul_precision('highest'):
    reference = d2l.masked_softmax(Q @ K.T / math.sqrt(d_h),
                                   window_mask(n, w)) @ V
    # The window as an argument: w - 1 keys back, none ahead. The default
    # XLA implementation runs in float32; cuDNN's needs 16-bit inputs
    fused = jax.nn.dot_product_attention(
        Q[None, :, None], K[None, :, None], V[None, :, None],
        is_causal=True, local_window_size=(w - 1, 0))
    for name, O in (('blocked', windowed_attention(Q, K, V, w)),
                    ('fused kernel', fused[0, :, 0])):
        print(f'{name:>12}: maximum deviation '
              f'{float(jnp.abs(O - reference).max()):.2e}')
```

### Windowed and Dense Kernels Compared

With $T = n / 128$ tile rows, the ratio of active causal tiles to active
windowed tiles ($w = b = 128$) is $T(T + 1) / (2(2T - 1)) \approx T/4$,
predicting a $64\times$ theoretical tile reduction at $n = 32{,}768$ ($T =
256$). We benchmark both masks inside the same fused bfloat16 kernel across
$n \in [512, 32{,}768]$ ($H = 32$ heads, $d_h = 64$):

```{.python .input #attention-at-scale-the-price-of-attention-measured}
%%tab pytorch
flex = torch.compile(flex_attention)
w = b = 128  # Window width; tile size of the kernel
masks = {'dense causal': lambda batch, head, q, k: k <= q,
         f'window (w={w})': lambda batch, head, q, k: (k <= q) & (q - k < w)}
H, lengths = 32, [512, 1024, 2048, 4096, 8192, 16384, 32768]
times = {name: [] for name in masks}
for n in lengths:
    X = torch.randn(1, H, n, d_h, device=d2l.try_gpu(), dtype=torch.bfloat16)
    for name, rule in masks.items():
        block_mask = create_block_mask(rule, None, None, n, n, device=X.device)
        times[name].append(d2l.Benchmark(
            lambda: flex(X, X, X, block_mask=block_mask)).time * 1e3)
    T = n // b  # Rows of b x b tiles; causal T(T+1)/2, window 2T - 1
    dense, window = (t[-1] for t in times.values())
    print(f'n = {n:6,}: window {dense / window:4.1f}x faster, '
          f'tile count predicts {T * (T + 1) / 2 / (2 * T - 1):4.1f}x')
d2l.plot(lengths, list(times.values()), 'sequence length n', 'time (ms)',
         legend=list(times), xscale='log', yscale='log', figsize=(4.5, 3))
```

```{.python .input #attention-at-scale-the-price-of-attention-measured}
%%tab jax
# cuDNN takes (batch, length, heads, width); it skips the tiles outside the
# band only together with is_causal=True
w = b = 128  # Window width; tile size of the kernel
masks = {'dense causal': {},
         f'window (w={w})': {'local_window_size': (w - 1, 0)}}
kernels = {name: jax.jit(lambda X, kw=kw: jax.nn.dot_product_attention(
    X, X, X, is_causal=True, implementation='cudnn', **kw))
    for name, kw in masks.items()}
H, lengths = 32, [512, 1024, 2048, 4096, 8192, 16384, 32768]
times = {name: [] for name in masks}
for n in lengths:
    X = jax.random.normal(d2l.get_key(), (1, n, H, d_h), dtype=jnp.bfloat16)
    for name, f in kernels.items():
        times[name].append(d2l.Benchmark(lambda: f(X)).time * 1e3)
    T = n // b  # Rows of b x b tiles; causal T(T+1)/2, window 2T - 1
    dense, window = (t[-1] for t in times.values())
    print(f'n = {n:6,}: window {dense / window:4.1f}x faster, '
          f'tile count predicts {T * (T + 1) / 2 / (2 * T - 1):4.1f}x')
d2l.plot(lengths, list(times.values()), 'sequence length n', 'time (ms)',
         legend=list(times), xscale='log', yscale='log', figsize=(4.5, 3))
```

超过 $n \approx 2{,}048$ 后，稠密因果运行按二次方缩放，而滑窗运行按线性缩放，在 $n = 32{,}768$ 处达到 $> 30\times$ 的加速。这是 tile 计数所预测的 $64\times$ 的一半到四分之三之间。计数把每个被访问的 tile 视为同样工作量，因此它是增益的上界而非估计值。

:begin_tab:`pytorch`
在 FlexAttention 中，宽度-$b$ 带的每个被访问 tile 都被掩码边界切割（:numref:`fig_window-tiles`）并付出逐元素掩码的代价，而因果三角的内部 tile 无掩码运行。
:end_tab:

:begin_tab:`jax`
cuDNN 不公开它如何对分数矩阵分块，因此这里取 $b = 128$ 为假设。
:end_tab:

## 线性注意力

### 核化得分

*线性注意力* :cite:`Katharopoulos.Vyas.Pappas.ea.2020` 不限制哪些配对被打分，而是用分解核
$K(\mathbf{q}, \mathbf{k}) = \phi(\mathbf{q})^\top \phi(\mathbf{k})$ 取代指数相似度
$\exp(\mathbf{q}^\top\mathbf{k}/\sqrt{d_h})$，其中 $\phi: \mathbb{R}^{d_h} \to
\mathbb{R}_+^{d_h}$ 是非负的逐元素特征映射。由矩阵乘法的结合律，

$$
\bigl(\phi(\mathbf{Q})\,\phi(\mathbf{K})^\top\bigr)\,\mathbf{V}
= \phi(\mathbf{Q})\,\bigl(\phi(\mathbf{K})^\top \mathbf{V}\bigr),
$$

avoiding the $n \times n$ matrix $\phi(\mathbf{Q})\phi(\mathbf{K})^\top$ in
favor of a $d_h \times d_v$ summary matrix. Under a causal mask ($s \le t$),
factoring $\phi(\mathbf{q}_t)^\top$ out of the numerator and denominator sums
yields

$$
\begin{aligned}
\mathbf{o}_t^\top
&= \frac{\sum_{s \leq t} \phi(\mathbf{q}_t)^\top \phi(\mathbf{k}_s)\,
        \mathbf{v}_s^\top}
       {\sum_{s \leq t} \phi(\mathbf{q}_t)^\top \phi(\mathbf{k}_s)}
= \frac{\phi(\mathbf{q}_t)^\top \mathbf{S}_t}
       {\phi(\mathbf{q}_t)^\top \mathbf{z}_t}, \\
\mathbf{S}_t &= \sum_{s \leq t} \phi(\mathbf{k}_s) \mathbf{v}_s^\top,
\qquad
\mathbf{z}_t = \sum_{s \leq t} \phi(\mathbf{k}_s).
\end{aligned}
$$
:eqlabel:`eq_linear-attn`

Following :citet:`Katharopoulos.Vyas.Pappas.ea.2020`, we choose $\phi(x) =
\mathrm{elu}(x) + 1 > 0$ elementwise (with a small $\epsilon = 10^{-6}$ in
the denominator against float32 underflow). The prefix sums $(\mathbf{S}_t,
\mathbf{z}_t)$ satisfy the linear recurrence

$$
\begin{aligned}
\mathbf{S}_t &= \mathbf{S}_{t-1} + \phi(\mathbf{k}_t)\, \mathbf{v}_t^\top, \\
\mathbf{z}_t &= \mathbf{z}_{t-1} + \phi(\mathbf{k}_t),
\end{aligned}
$$
:eqlabel:`eq_linear-attn-recurrence`

把因果注意力变成一个 RNN，其隐状态是经外积更新的 $d_h \times d_v$ 关联记忆矩阵（一个*快速权重程序员*，:cite:`Schlag.Irie.Schmidhuber.2021`）。我们可经累积和（`cumsum`）并行、或逐步循环地以 $O(d_h d_v)$ 内存求值 :eqref:`eq_linear-attn`：

```{.python .input #attention-at-scale-kernelizing-the-score-1}
%%tab pytorch
def phi(X):
    return F.elu(X) + 1

def linear_attention_parallel(Q, K, V, eps=1e-6):
    """Training form: all outputs at once via cumulative sums."""
    Qp, Kp = phi(Q), phi(K)
    S = torch.cumsum(Kp[:, :, None] * V[:, None, :], dim=0)  # (n, d_h, d_v)
    z = torch.cumsum(Kp, dim=0)                              # (n, d_h)
    den = (Qp * z).sum(-1, keepdim=True) + eps
    return (Qp[:, :, None] * S).sum(1) / den

def linear_attention_recurrent(Q, K, V, eps=1e-6):
    """Generation form: a (d_h, d_v) state, updated token by token."""
    Qp, Kp = phi(Q), phi(K)
    S = torch.zeros(Q.shape[-1], V.shape[-1], device=Q.device)
    z = torch.zeros(Q.shape[-1], device=Q.device)
    outputs = []
    for t in range(Q.shape[0]):
        S = S + Kp[t][:, None] * V[t][None, :]   # Outer-product write
        z = z + Kp[t]
        outputs.append(Qp[t] @ S / (Qp[t] @ z + eps))  # Query the memory
    return torch.stack(outputs)
```

```{.python .input #attention-at-scale-kernelizing-the-score-1}
%%tab jax
def phi(X):
    return jax.nn.elu(X) + 1

def linear_attention_parallel(Q, K, V, eps=1e-6):
    """Training form: all outputs at once via cumulative sums."""
    Qp, Kp = phi(Q), phi(K)
    S = jnp.cumsum(Kp[:, :, None] * V[:, None, :], axis=0)  # (n, d_h, d_v)
    z = jnp.cumsum(Kp, axis=0)                              # (n, d_h)
    den = (Qp * z).sum(-1, keepdims=True) + eps
    return (Qp[:, :, None] * S).sum(1) / den

def linear_attention_recurrent(Q, K, V, eps=1e-6):
    """Generation form: a (d_h, d_v) state, updated token by token."""
    Qp, Kp = phi(Q), phi(K)
    def step(carry, qkv):
        S, z = carry
        q, k, v = qkv
        S = S + k[:, None] * v[None, :]          # Outer-product write
        z = z + k
        return (S, z), q @ S / (q @ z + eps)     # Query the memory
    init = (jnp.zeros((Q.shape[-1], V.shape[-1])), jnp.zeros(Q.shape[-1]))
    _, outputs = jax.lax.scan(step, init, (Qp, Kp, V))
    return outputs
```

### 分块计算

在 GPU 上训练时，物化 `linear_attention_parallel` 中的全部 $n$ 个中间矩阵 $\mathbf{S}_t \in \mathbb{R}^{d_h \times d_v}$ 要消耗 $O(n d_h d_v)$ 内存（$n = 16{,}384, d_h = d_v = 64$ 时每头 256 MiB），而 `linear_attention_recurrent` 执行 $n$ 个顺序向量步、利用率不足 GPU 矩阵核。把序列划分为长度 $c$ 的块 :cite:`Yang.Wang.Shen.ea.2024` 结合两者：对从 $t_0$ 开始、预块状态为 $(\mathbf{S}, \mathbf{z})$ 的块，

$$
\mathbf{o}_t^\top = \frac{\phi(\mathbf{q}_t)^\top \mathbf{S}
  + \sum_{t_0 \le s \le t} \phi(\mathbf{q}_t)^\top\phi(\mathbf{k}_s)\,
    \mathbf{v}_s^\top}
  {\phi(\mathbf{q}_t)^\top \mathbf{z}
  + \sum_{t_0 \le s \le t} \phi(\mathbf{q}_t)^\top\phi(\mathbf{k}_s)},
$$
:eqlabel:`eq_linear-attn-chunked`

so both intra-chunk attention ($c \times c$) and inter-chunk state propagation
use dense matrix multiplications in $O(nc(d_h + d_v) + n d_h d_v)$ FLOPs and
store only $n/c$ chunk states:

```{.python .input #attention-at-scale-chunked-computation-1}
%%tab pytorch
def linear_attention_chunked(Q, K, V, c=64, eps=1e-6):
    """Training form in chunks: quadratic within, recurrent across."""
    n, d_h = Q.shape
    assert n % c == 0, 'chunks must tile the sequence exactly'
    Qp, Kp = phi(Q).reshape(n // c, c, d_h), phi(K).reshape(n // c, c, d_h)
    Vc = V.reshape(n // c, c, -1)
    # The state each chunk starts from: sums over all earlier chunks
    S = torch.cumsum(Kp.transpose(-1, -2) @ Vc, dim=0)   # (n/c, d_h, d_v)
    z = torch.cumsum(Kp.sum(1), dim=0)                   # (n/c, d_h)
    S = torch.cat([torch.zeros_like(S[:1]), S[:-1]])
    z = torch.cat([torch.zeros_like(z[:1]), z[:-1]])
    A = torch.tril(Qp @ Kp.transpose(-1, -2))            # (n/c, c, c)
    num = Qp @ S + A @ Vc                                # Past + this chunk
    den = Qp @ z[..., None] + A.sum(-1, keepdim=True) + eps
    return (num / den).reshape(n, -1)
```

```{.python .input #attention-at-scale-chunked-computation-1}
%%tab jax
def linear_attention_chunked(Q, K, V, c=64, eps=1e-6):
    """Training form in chunks: quadratic within, recurrent across."""
    n, d_h = Q.shape
    assert n % c == 0, 'chunks must tile the sequence exactly'
    Qp, Kp = phi(Q).reshape(n // c, c, d_h), phi(K).reshape(n // c, c, d_h)
    Vc = V.reshape(n // c, c, -1)
    # The state each chunk starts from: sums over all earlier chunks
    S = jnp.cumsum(Kp.swapaxes(-1, -2) @ Vc, axis=0)     # (n/c, d_h, d_v)
    z = jnp.cumsum(Kp.sum(1), axis=0)                    # (n/c, d_h)
    S = jnp.concatenate([jnp.zeros_like(S[:1]), S[:-1]])
    z = jnp.concatenate([jnp.zeros_like(z[:1]), z[:-1]])
    A = jnp.tril(Qp @ Kp.swapaxes(-1, -2))               # (n/c, c, c)
    num = Qp @ S + A @ Vc                                # Past + this chunk
    den = Qp @ z[..., None] + A.sum(-1, keepdims=True) + eps
    return (num / den).reshape(n, -1)
```

三种形式都计算出完全相同的输出（误差在 float32 舍入内），而循环状态无论序列多长都固定占每头 16 KiB（$64 \times 64 + 64$ 个浮点）：

```{.python .input #attention-at-scale-kernelizing-the-score-2}
%%tab pytorch
n = 512
Q, K, V = (torch.randn(n, d_h, device=d2l.try_gpu()) for _ in range(3))
recurrent = linear_attention_recurrent(Q, K, V)
for name, f in (('parallel', linear_attention_parallel),
                ('chunked', linear_attention_chunked)):
    err = (f(Q, K, V) - recurrent).abs().max()
    print(f'{name:>8}: maximum deviation {float(err):.2e}')
print(f'recurrent state: {d_h}x{d_h} + {d_h} floats '
      f'= {(d_h * d_h + d_h) * 4 / 1024:.0f} KiB at any sequence length')
```

```{.python .input #attention-at-scale-kernelizing-the-score-2}
%%tab jax
n = 512
Q, K, V = (jax.random.normal(k, (n, d_h))
           for k in jax.random.split(d2l.get_key(), 3))
with jax.default_matmul_precision('highest'):
    recurrent = linear_attention_recurrent(Q, K, V)
    for name, f in (('parallel', linear_attention_parallel),
                    ('chunked', linear_attention_chunked)):
        err = jnp.abs(f(Q, K, V) - recurrent).max()
        print(f'{name:>8}: maximum deviation {float(err):.2e}')
print(f'recurrent state: {d_h}x{d_h} + {d_h} floats '
      f'= {(d_h * d_h + d_h) * 4 / 1024:.0f} KiB at any sequence length')
```

### 容量与锐度

把任意数量的键--值对压缩进 $d_h \times d_v$ 状态矩阵，付出两个根本代价：

1. **有限关联容量：** 由于 $\phi(\mathbf{k}_s) \in \mathbb{R}_+^{d_h}$ 非负，查询只有在键特征向量近似正交（近似不相交支撑）时才能无串扰地隔离单个存储值，把精确检索限制为至多 $d_h$ 个键。
2. **缺少温度锐化：** 在 softmax 注意力中，把查询乘 $\beta > 1$ 会指数化分数差（$e^{\beta \Delta}$），驱动分布向 one-hot 查找（$\beta \to \infty$）。在 $\phi(x) = \mathrm{elu}(x) + 1$ 的线性注意力中，把 $\mathbf{q}$ 乘大 $\beta$ 得 $\phi(\beta \mathbf{q}) \approx \beta\, \mathrm{relu}(\mathbf{q})$，于是尺度因子 $\beta$ 在分子分母间抵消（习题 :exref:`ex_attention-at-scale-feature-map`）：

```{.python .input #windowed-linear-attention-sharpening}
%%tab pytorch
Q = torch.randn(1000, d_h, device=d2l.try_gpu())
K = torch.randn(8, d_h, device=d2l.try_gpu())
for beta in (1, 4, 16):  # Scale the queries up; 8 keys: uniform is 0.125
    soft = torch.softmax(beta * Q @ K.T / math.sqrt(d_h), dim=-1)
    lin = phi(beta * Q) @ phi(K).T
    lin = lin / lin.sum(-1, keepdim=True)
    print(f'queries x{beta:<2}: mean largest weight, softmax '
          f'{soft.amax(-1).mean():.2f}, elu+1 {lin.amax(-1).mean():.2f}')
```

```{.python .input #windowed-linear-attention-sharpening}
%%tab jax
kq, kk = jax.random.split(d2l.get_key())
Q, K = jax.random.normal(kq, (1000, d_h)), jax.random.normal(kk, (8, d_h))
for beta in (1, 4, 16):  # Scale the queries up; 8 keys: uniform is 0.125
    soft = jax.nn.softmax(beta * Q @ K.T / math.sqrt(d_h), axis=-1)
    lin = phi(beta * Q) @ phi(K).T
    lin = lin / lin.sum(-1, keepdims=True)
    print(f'queries x{beta:<2}: mean largest weight, softmax '
          f'{soft.max(-1).mean():.2f}, elu+1 {lin.max(-1).mean():.2f}')
```

### 各机制下的召回

两个极限与窗口的极限，都出现在我们能提出的最简单的查找中。我们存储 $N$ 对宽度 $d_h = 64$ 的随机键--值对，用其中一个存储键查询，当输出与正确值的内积大于与任何其他存储值的内积时记为命中。四种机制回答查询：稠密 softmax 注意力；只看最近 $w = 16$ 对的窗口；带 elu+1 特征映射的线性注意力；以及*外积状态* $\mathbf{q}^\top \sum_i \mathbf{k}_i \mathbf{v}_i^\top$，即无归一化的恒等特征映射线性注意力。最后一个把特征映射放在一边，从而单独展示 $d_h \times d_v$ 状态的容量：

```{.python .input #windowed-linear-attention-recall-under-each-mechanism}
%%tab pytorch
def recall(N, w=16, trials=1000):
    """Look up one of N stored pairs by its key; fraction of hits per rule."""
    K, V = (torch.randn(trials, N, d_h, device=d2l.try_gpu())
            for _ in range(2))
    target = torch.randint(0, N, (trials,), device=K.device)
    rows = torch.arange(trials, device=K.device)
    q = K[rows, target][:, None]                       # (trials, 1, d_h)
    scores = q @ K.transpose(1, 2) / math.sqrt(d_h)    # (trials, 1, N)
    recent = torch.arange(N, device=K.device) >= N - w  # The last w pairs
    lin = phi(q) @ phi(K).transpose(1, 2)
    outputs = {'softmax': torch.softmax(scores, -1) @ V,
               f'window (w={w})': d2l.masked_softmax(scores, recent) @ V,
               'elu+1': lin / lin.sum(-1, keepdim=True) @ V,
               'outer-product state': q @ (K.transpose(1, 2) @ V)}
    # A hit: of the N stored values, the target is nearest to the output
    return {name: float(((O @ V.transpose(1, 2)).argmax(-1)[:, 0] == target)
                        .float().mean()) for name, O in outputs.items()}

for N in (16, 64, 256, 1024):
    print(f'N = {N:4}: ' + ', '.join(f'{name} {hit:.2f}'
                                     for name, hit in recall(N).items()))
```

```{.python .input #windowed-linear-attention-recall-under-each-mechanism}
%%tab jax
def recall(N, w=16, trials=1000):
    """Look up one of N stored pairs by its key; fraction of hits per rule."""
    key_K, key_V, key_t = jax.random.split(d2l.get_key(), 3)
    K, V = (jax.random.normal(k, (trials, N, d_h)) for k in (key_K, key_V))
    target = jax.random.randint(key_t, (trials,), 0, N)
    q = K[jnp.arange(trials), target][:, None]         # (trials, 1, d_h)
    scores = q @ K.swapaxes(1, 2) / math.sqrt(d_h)     # (trials, 1, N)
    recent = jnp.arange(N) >= N - w                    # The last w pairs
    lin = phi(q) @ phi(K).swapaxes(1, 2)
    outputs = {'softmax': jax.nn.softmax(scores, axis=-1) @ V,
               f'window (w={w})': d2l.masked_softmax(scores, recent) @ V,
               'elu+1': lin / lin.sum(-1, keepdims=True) @ V,
               'outer-product state': q @ (K.swapaxes(1, 2) @ V)}
    # A hit: of the N stored values, the target is nearest to the output
    return {name: float(((O @ V.swapaxes(1, 2)).argmax(-1)[:, 0] == target)
                        .mean()) for name, O in outputs.items()}

for N in (16, 64, 256, 1024):
    print(f'N = {N:4}: ' + ', '.join(f'{name} {hit:.2f}'
                                     for name, hit in recall(N).items()))
```

Softmax 注意力在任何 $N$ 都找到这对。窗口只在配对位于最近 $w$ 个内才找到它，因此召回约为 $w/N$：$N = 16$ 时完美，$N = 64$ 时四分之一，$N = 1{,}024$ 时百分之几。更惊人的是 elu+1 线性注意力，在 $N = 16$ 处就失败了——此时状态的行数是待存储对数目的四倍。它的权重无法锐化，因此输出接近所有存储值的平均，正确的那个几乎不突出。

外积状态好得多，并干净地展示了容量极限。对查询 $\mathbf{q} = \mathbf{k}_j$，其输出为 $\|\mathbf{k}_j\|^2\, \mathbf{v}_j \approx d_h \mathbf{v}_j$ 加上来自其他配对的串扰 $\sum_{i \ne j} (\mathbf{k}_j^\top \mathbf{k}_i)\, \mathbf{v}_i$。每个串扰系数大小约 $\sqrt{d_h}$，因此相对信号的噪声约为 $\sqrt{(N - 1)/d_h}$。召回在 $N \approx d_h$ 之前近乎完美，在 $N = 4 d_h$ 处降到约三分之二，在 $N = 16 d_h$ 处已崩溃。Softmax 注意力保留全部 $N$ 对、在任何 $N$ 都召回；固定大小的状态只在 $N$ 接近其宽度时召回。

## 选择机制

* **精确融合注意力**是短到中等上下文的默认选择，以 $O(n)$ 工作内存提供精确的一跳检索。
* **交错滑窗与全局层**是长上下文 transformer（如 Gemma 3）的标准做法，在局部层削减 KV 缓存内存与 tile FLOPs，同时在周期性全局层保留一跳全局路由。
* **线性注意力**需要数据相关的衰减门（使旧条目可被遗忘；见习题 :exref:`ex_attention-at-scale-decaying-state` 与 :numref:`chap_modern_rnn`）及与全 softmax 层的混合交错（如 MiniMax-01，:cite:`MiniMax.2025`）来处理精确关联召回 :cite:`Arora.Eyuboglu.Zhang.ea.2024,Yang.Wang.Shen.ea.2024`。

## 小结

滑窗注意力把每个查询限制在最近的 $w$ 个键上，把算术降到 $O(nw)$、缓存内存降到 $O(w)$，同时把有效感受野跨 $L$ 层扩展到 $1 + L(w - 1)$ 个 token；现代长上下文模型把这些局部层与周期性全局注意力层交错，以保留单跳检索。在 GPU 上，分块核通过跳过完全被掩码的 $b \times b$ 分数 tile（至多加上边界掩码开销）实现这一加速。线性注意力则走代数路线，用分解相似度核 $\phi(\mathbf{q})^\top \phi(\mathbf{k})$ 取代指数得分，把因果注意力坍缩成固定 $d_h \times d_v$ 矩阵状态上的 $O(n)$ 递推、可并行分块训练。由于固定大小状态配非负特征无法经查询缩放锐化权重、也无法无串扰地存储超过 $O(d_h)$ 个正交键，实用线性注意力架构引入了数据相关的衰减门与混合 softmax 层。

## Exercises

1. [code] **Tiles of a fused kernel.** A fused kernel works on tiles of
   $b \times b$ scores and skips a tile only if the mask excludes all of it.
   Let $T = n/b$.
    1. Show that a causal mask leaves $T(T+1)/2$ of the $T^2$ tiles, and
       that a window of width $w = kb$, for a whole number $k < T$, leaves
       $T(k + 1) - k(k + 1)/2$. Check both counts with `tiles_visited`.
       How does the count change when $w$ is not a multiple of $b$?
    1. Several documents are packed into one sequence of $n = 2048$ tokens,
       and the mask combines causality with "same document" as in the
       masks of :numref:`sec_attention-scoring-functions`. Using
       `tiles_visited` with $b = 128$, compare four documents of 512 tokens
       with documents of 1,000, 600, 300, and 148 tokens. Explain why
       documents whose boundaries do not fall on tile boundaries cost more
       tiles.

1. [code] **The feature map.** The feature map $\phi(x) =
   \mathrm{elu}(x) + 1$ in `phi` is one choice among many. Compare it with
   $\phi(x) = \mathrm{relu}(x)$ and $\phi(x) = \exp(x)$, both applied
   elementwise, on $n = 512$ random queries and keys of width `d_h`.
    1. For each map, compute the causal linear-attention weight matrix
       with entries
       $$\frac{\phi(\mathbf{q}_t)^\top \phi(\mathbf{k}_s)}{\sum_{s' \leq t} \phi(\mathbf{q}_t)^\top \phi(\mathbf{k}_{s'})}, \qquad s \leq t,$$
       and measure its maximum absolute difference from the causal softmax
       weight matrix `d2l.masked_softmax(Q @ K.T / math.sqrt(d_h),
       d2l.causal_mask(n))`, and the mean entropy of its rows.
    1. Under which condition on $\mathbf{q}_t$ and the keys
       $\mathbf{k}_1, \ldots, \mathbf{k}_t$ does the ReLU map produce an
       undefined row? Derive the probability of this event for row $t$
       when all entries are independent standard normal, and evaluate it
       for $t = 1$ at width $64$ and at width $4$.
    1. The section scaled the queries by $\beta \in \{1, 4, 16\}$ and
       watched the largest weight. Do the same for the ReLU and exponential
       maps, measuring the mean row entropy instead. Derive, for each of
       the three maps, the limit of the normalized weights as
       $\beta \to \infty$, and explain why none of them becomes one-hot
       where softmax does.
   :exlabel:`ex_attention-at-scale-feature-map`

1. **An exact feature map.** ● The softmax kernel $K(\mathbf{q},
   \mathbf{k}) = \exp(\mathbf{q}^\top \mathbf{k} / \sqrt{d_h})$ also
   factorizes, but only with infinitely many features.
    1. Expand $K$ in its Taylor series, and show that the degree-$p$
       term equals $\phi_p(\mathbf{q})^\top \phi_p(\mathbf{k})$ for a
       feature map $\phi_p$ of dimension $d_h^p$ built from the $p$-fold
       tensor product of its argument.
    1. Truncate the series after degree $2$. Show that the truncated kernel
       is positive for every pair of $\mathbf{q}$ and $\mathbf{k}$, so the
       normalizer of :eqref:`eq_linear-attn` cannot vanish, and give the
       dimension of the feature map that concatenates $\phi_0$, $\phi_1$,
       and $\phi_2$. For $d_h = 64$ and values of width $64$, compute the
       size of the state $(\mathbf{S}, \mathbf{z})$ in single precision and
       the length $n$ at which the key--value cache of a softmax head
       reaches the same size. A truncation of this kind is the feature map
       of Based :cite:`Arora.Eyuboglu.Zhang.ea.2024`.
    1. Take as given that the $n \times n$ matrix with entries
       $K(\mathbf{x}_i, \mathbf{x}_j)$ is positive definite for
       distinct $\mathbf{x}_1, \ldots, \mathbf{x}_n$. Show that no feature
       map of dimension $D < n$ reproduces $K$ exactly on these points
       when queries and keys coincide.

1. [code] **A decaying state.** ● Give the state of
   :eqref:`eq_linear-attn-recurrence` a scalar decay $\gamma \in (0, 1)$,
   $$\mathbf{S}_t = \gamma\, \mathbf{S}_{t-1} + \phi(\mathbf{k}_t)\,\mathbf{v}_t^\top, \qquad \mathbf{z}_t = \gamma\, \mathbf{z}_{t-1} + \phi(\mathbf{k}_t).$$
    1. Show that the parallel form now weights the contribution of position
       $s$ to the output at $t$ by $\gamma^{t-s}$, and implement it by
       rescaling the cumulative sums of `linear_attention_parallel` with
       powers of $\gamma$.
    1. Add the decay to `linear_attention_recurrent`, and verify that the
       two forms agree for $n = 512$ and $\gamma = 0.99$.
    1. The rescaling multiplies position $s$ by $\gamma^{-s}$ before the
       cumulative sum. For which $n$ does this overflow single precision at
       $\gamma = 0.9$ and at $\gamma = 0.5$?
    1. Add the decay to `linear_attention_chunked`: rescale each position
       relative to the start of its chunk, and carry the state from one
       chunk to the next with the decayed recurrence. Show that no factor
       larger than $\gamma^{-c}$ appears, run the result for $\gamma = 0.5$,
       $n = 512$, and $c = 64$, and compare it with the recurrent form.
    1. Compute the lag at which the weight $\gamma^{t-s}$ falls below
       $0.01$ for $\gamma = 0.99$. A task requires recalling one token
       from $2000$ positions back, while the tokens in between are filler.
       Explain why no fixed $\gamma$ serves both that token and the
       filler, and what a decay computed from each token's own input could
       do instead.
   :exlabel:`ex_attention-at-scale-decaying-state`

[Discussions](https://d2l.discourse.group/t/36882)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §10.6]{.kicker}

Windowed, Sparse, and Linear Attention<br>**滑窗掩码 · 多跳感受野 · tile 稀疏性 · 核化线性注意力 · 循环与分块形式**
:::
:::

::: {.slide title="为什么精确融合注意力仍耗费 O(n²) 时间"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- FlashAttention 消除了 HBM 中的 $O(n^2)$ 分数矩阵，但在 $n = 32{,}768$（$b = 128$ 的 $T = 256$ 个 tile 行）处它仍访问 $T(T+1)/2 = \mathbf{32{,}896}$ 个 tile，并缓存全部 $32{,}768$ 个 KV token。
- 要使算术低于 $\Theta(n^2 d)$ 并限制生成内存，我们必须**少打分**（窗口：$511$ 个 tile）或**分解相似度核**（线性注意力：$d_h \times d_v$ 状态）。
:::

::: {.col .fig .big}
@fig:ch10-attn-win-tile-wall
:::
:::
:::

::: {.slide title="通往 O(n) 注意力的两条架构路线"}
[设计权衡]{.kicker}

::: {.cols .vc}
::: {.col}
- **路线 1——滑窗注意力：** 把每个查询 $i$ 限制在它最近的 $w$ 个键上（$i - w < j \le i$），以 $O(nw)$ 代价在局部保留精确 softmax 锐度。
- **路线 2——线性注意力：** 用非负特征映射乘积 $\phi(\mathbf{q})^\top\phi(\mathbf{k})$ 取代 $\exp(\mathbf{q}^\top\mathbf{k}/\sqrt{d_h})$，把全部过去的键/值坍缩进固定 $d_h \times d_v$ 状态矩阵。
:::

::: {.col .fig .big}
@fig:ch10-attn-win-two-routes
:::
:::
:::

::: {.slide title="滑窗注意力：因果带状掩码"}
[局部注意力]{.kicker}

宽度 $w$ 的因果滑窗允许查询 $i$ 关注键 $j$，当且仅当 $j \le i$（因果性）且 $i - j < w$（局部性）：

@attention-at-scale-attention-through-a-window

- **布尔合取：** `window_mask(n, w)` 是 `d2l.causal_mask(n)` 与偏移约束 `i[:, None] - i[None, :] < w` 的逻辑与（`&`）。
- **线性对数：** 因果三角保留 $n(n+1)/2$ 个活跃对，而滑带至多保留 $nw$ 对（$n = 32{,}768, w = 128$ 时约 $4.2 \times 10^6$ 对对比 $5.4 \times 10^8$ 对）。
:::

::: {.slide title="堆叠窗口层的感受野增长"}
[多跳传播]{.kicker}

::: {.cols .vc}
::: {.col}
- 堆叠 $L$ 个宽度 $w$ 的滑窗层，每层把最多 $w - 1$ 个位置向后推进：
  $$\textrm{Receptive Field}(L, w) = 1 + L(w - 1)$$
- **理论可达对比有效衰减：** 到达距离 $\Delta$ 需要跨层 $\lceil \Delta / (w - 1) \rceil$ 次跳；在均匀窗口权重（$w = 4, L = 4$）下，$\Delta = 12$ 处的边界 token 以权重 $(1/4)^4 = 1/256$ 到达。
:::

::: {.col .fig}
@fig:ch10-attn-win-receptive-field
:::
:::
:::

::: {.slide title="交错窗口层与全局注意力层"}
[混合长上下文架构]{.kicker}

::: {.cols .vc}
::: {.col}
- 现代长上下文 transformer 把 $r$ 个窗口层与 $1$ 个全全局层交错：
  $$\frac{\textrm{混合缓存}}{\textrm{全全局缓存}} = \frac{r \min(n, w) + n}{(r + 1)\,n} \;\xrightarrow{\;n \gg w\;}\; \frac{1}{r + 1}$$
- **Gemma 3（$r = 5, w = 1{,}024$）：** 在 $n = 128\text{K}$ 处把 KV 缓存压到 **$17.3\%$**，同时保证每第 6 层有一条一跳全局注意力路径。
:::

::: {.col .fig}
@fig:ch10-attn-win-hybrid-schedule
:::
:::
:::

::: {.slide title="经分块带状求值实现 O(nw) 代价"}
[分块实现]{.kicker}

把 `window_mask(n, w)` 传入稠密 $n \times n$ 矩阵乘积仍会计算全部 $n^2$ 个分数。要以真正的 $O(nw)$ 时间与内存运行，`windowed_attention` 把查询分块为大小 $w$ 的块，只对每个块与它自身及前一个键块打分（$2nw$ 个分数）：

@attention-at-scale-a-linear-cost-implementation-1
:::

::: {.slide title="融合核如何利用分块掩码的 tile 稀疏性"}
[硬件 tile 跳过]{.kicker}

::: {.cols .vc}
::: {.col}
- 分块 GPU 核（FlashAttention、flex-attention 风格核、cuDNN）把 $n \times n$ 分数矩阵划分为 $b \times b$ tile（通常 $b = 128$），只有当 tile 的**全部** $b^2$ 个条目都被掩码时才跳过。
- 在 $n = 2{,}048$、$b = w = 128$（$T = n/b = 16$ 个 tile 行）时：
  - **因果掩码：** 访问 $256$ 个 tile 中的 $T(T+1)/2 = 136$ 个（**$53.1\%$**）。
  - **滑窗（$w = 128$）：** 每行只访问对角 tile 及其紧邻左邻：$2T - 1 = 31$ 个 tile（**$12.1\%$**）。
:::

::: {.col .fig}
@!attention-at-scale-a-linear-cost-implementation-3

@!attention-at-scale-a-linear-cost-implementation-2
:::
:::
:::

::: {.slide title="基准测试：滑窗对比稠密因果核" layout="tight"}
[至 32K 的墙钟缩放]{.kicker}

::: {.cols .vc}
::: {.col}
- 我们在同一编译后的 `bfloat16` 融合核（$H = 32, d_h = 64$）内，从 $n = 512$ 到 $n = 32{,}768$ 对稠密因果与滑窗（$w = 128$）注意力计时：
- **线性对比二次斜率：** 超过 $n = 2{,}048$，稠密运行时间每翻倍 $n$ 翻四倍，而滑窗运行线性增长（每翻倍 $2\times$）。
- **$32\text{K}$ 处 $> 30\times$ 加速：** 为 tile 比值 $64.4\times$ 的一半到四分之三。tile 计数把每个被访问 tile 视为等量工作，因此它是增益的上界。

@!attention-at-scale-the-price-of-attention-measured[out=1]
:::

::: {.col .fig .narrow}
@!attention-at-scale-the-price-of-attention-measured[out=2]
:::
:::
:::

::: {.slide title="线性注意力：分解相似度核"}
[分解核]{.kicker}

::: {.cols .vc}
::: {.col}
- **线性注意力**（Katharopoulos 等，2020）用 $K(\mathbf{q}, \mathbf{k}) = \phi(\mathbf{q})^\top \phi(\mathbf{k})$ 取代 $\exp(\mathbf{q}^\top\mathbf{k}/\sqrt{d_h})$，其中 $\phi(x) = \mathrm{elu}(x) + 1 > 0$：
  $$\bigl(\phi(\mathbf{Q})\,\phi(\mathbf{K})^\top\bigr)\,\mathbf{V} \;=\; \phi(\mathbf{Q})\,\bigl(\phi(\mathbf{K})^\top \mathbf{V}\bigr)$$
- **结合律技巧：** 先算 $\phi(\mathbf{K})^\top \mathbf{V} \in \mathbb{R}^{d_h \times d_v}$，把代价从 $\Theta(n^2 d_h)$ 降到 **$\Theta(n d_h d_v)$**，且永不形成 $n \times n$ 矩阵。
:::

::: {.col .fig}
@fig:ch10-attn-win-associativity
:::
:::
:::

::: {.slide title="因果线性注意力作为快速权重 RNN"}
[循环矩阵状态]{.kicker}

::: {.cols .vc}
::: {.col}
- 在因果掩码（$s \le t$）下，把 $\phi(\mathbf{q}_t)^\top$ 从求和中提出，因果线性注意力变成精确递推：
  $$\mathbf{o}_t^\top = \frac{\phi(\mathbf{q}_t)^\top \mathbf{S}_t}{\phi(\mathbf{q}_t)^\top \mathbf{z}_t + \epsilon}, \qquad \mathbf{S}_t = \mathbf{S}_{t-1} + \phi(\mathbf{k}_t)\,\mathbf{v}_t^\top$$
- **常量生成状态：** $(\mathbf{S}_t, \mathbf{z}_t)$ 大小固定为 $d_h d_v + d_h$（$d_h = d_v = 64$ 时 `float32` 中 $16.25\text{ KiB}$），与任何序列长度 $n$ 无关。
:::

::: {.col .fig}
@fig:ch10-attn-win-fast-weight-rnn
:::
:::
:::

::: {.slide title="代码中的并行与线性注意力循环"}
[两种等价求值]{.kicker}

由于状态递推 $\mathbf{S}_t = \sum_{s \le t} \phi(\mathbf{k}_s)\mathbf{v}_s^\top$ 是前缀和，我们可经 `cumsum` 并行、或逐步顺序地求值。并行（训练）形式：

@-attention-at-scale-kernelizing-the-score-1[1-10]
:::

::: {.slide title="代码中的并行与线性注意力循环（续）"}
[两种等价求值]{.kicker}

循环（生成）形式携带 $(d_h, d_v)$ 状态并逐 token 更新：

@-attention-at-scale-kernelizing-the-score-1[12-]
:::

::: {.slide title="分块线性注意力：硬件友好的训练"}
[分块并行形式]{.kicker}

::: {.cols .vc}
::: {.col}
- **分块分解（Yang 等，2024）：** 把序列切成 $n/c$ 个长度 $c$（$c = 64$）的块；对从 $t_0$ 开始、预块状态为 $(\mathbf{S}, \mathbf{z})$ 的块：
  $$\mathbf{o}_t^\top = \frac{\phi(\mathbf{q}_t)^\top \mathbf{S} + \sum_{t_0 \le s \le t} \big(\phi(\mathbf{q}_t)^\top\phi(\mathbf{k}_s)\big)\,\mathbf{v}_s^\top}{\phi(\mathbf{q}_t)^\top \mathbf{z} + \sum_{t_0 \le s \le t} \phi(\mathbf{q}_t)^\top\phi(\mathbf{k}_s) + \epsilon}$$
- 块间（$\mathbf{Q}_p \mathbf{S}$）与块内（$\mathrm{tril}(\mathbf{Q}_p \mathbf{K}_p^\top)\mathbf{V}_c$）两项都作为稠密 Tensor Core GEMM 运行，且只存储 $n/c$ 个块状态。
:::

::: {.col .fig}
@fig:ch10-attn-win-chunked-gemm
:::
:::
:::

::: {.slide title="实现并验证分块线性注意力"}
[分块代码与等价性]{.kicker}

`linear_attention_chunked` 与另两种形式都匹配到 `float32` 精度（$\sim 10^{-7}$）：

@attention-at-scale-chunked-computation-1

@!attention-at-scale-kernelizing-the-score-2
:::

::: {.slide title="线性注意力三种执行模式对比"}
[系统比较]{.kicker}

::: {.cols .vc}
::: {.col}
- **并行（`cumsum`）：** 物化全部 $n$ 个状态矩阵（$n = 16\text{K}$ 时 256 MiB）；只适用于短调试序列。
- **循环：** 常量 $16\text{ KiB}$ 状态（每步 $O(1)$）；适合逐 token 生成。
- **分块（$c = 64$）：** 组合 Tensor Core GEMM 与 $64\times$ 更小的状态内存，快速并行训练与 prefill。
:::

::: {.col .fig .big}
@fig:ch10-attn-win-three-modes
:::
:::
:::

::: {.slide title="线性注意力的极限：容量与锐度"}
[根本局限]{.kicker}

把无界的键--值对历史压缩进带有限特征映射 $\phi$ 的固定 $d_h \times d_v$ 矩阵，付出两个根本检索代价：

::: {.cols .vc}
::: {.col}
- **1. 有限正交容量（$\le d_h$ 个键）：** 由于 $\mathbf{S}_t = \sum_{s \le t} \phi(\mathbf{k}_s)\mathbf{v}_s^\top$ 在 $\mathbb{R}^{d_h \times d_v}$ 中对外积求和，无串扰地检索 $\mathbf{v}_s$ 要求 $\phi(\mathbf{q}_t)$ 与 $s' \neq s$ 的 $\phi(\mathbf{k}_{s'})$ 正交——至多对 $d_h$ 个键可行。
- **2. 无温度锐化：** 在 softmax 中，$\mathbf{q} \mapsto \beta \mathbf{q}$ 指数化分数差（$e^{\beta\Delta} \to \infty$），收敛到 one-hot 查找。对 $\phi(x) = \mathrm{elu}(x) + 1$，大 $\beta$ 给出 $\phi(\beta \mathbf{q}) \approx \beta\,\mathrm{relu}(\mathbf{q})$，于是 $\beta$ **在分子分母间抵消**。
:::

::: {.col .fig}
@!windowed-linear-attention-sharpening
:::
:::
:::

::: {.slide title="工程指南：选择注意力机制"}
[架构决策指南]{.kicker}

::: {.cols .vc}
::: {.col}
- **短/中等上下文（$n \le 32\text{K}$）：** 精确融合 FlashAttention（$\Theta(n^2 d)$ 时间，全一跳召回）。
- **长上下文（$n = 128\text{K}\text{--}1\text{M}$）：** 交错滑窗 + 周期性全局层（如 Gemma 3 的 $5{:}1$ 调度把 KV 缓存压到 $17\%$）。
- **常量状态流式：** 带输入相关衰减门 $\gamma_t$ 的门控线性注意力 / 现代 RNN + 混合 softmax 层。
:::

::: {.col .fig .big}
@fig:ch10-attn-win-decision-guide
:::
:::
:::

::: {.slide title="概念检验：tile、缓存与线性核"}
[检验你的理解]{.kicker}

1. **亚 tile 宽度窗口：** 在 tile 大小 $b = 128$、序列长度 $n = 2{,}048$（$T = 16$ 个 tile 行）的融合核中，宽度 $w = 128$ 的因果窗口访问 $2T - 1 = 31$ 个 tile。若把窗口缩到 $w = 32$，核访问多少个 $128 \times 128$ tile？
2. **ReLU 特征映射缩放：** 若线性注意力用 $\phi(x) = \mathrm{relu}(x)$ 并把查询向量 $\mathbf{q}_t$ 乘 $\beta = 16$（假设 $\phi(\mathbf{q}_t)^\top \mathbf{z}_t > 0$），注意力权重改变多少？
3. **二次泰勒特征映射（基于）：** 把 $\exp(\mathbf{q}^\top\mathbf{k}/\sqrt{d_h}) \approx 1 + \frac{\mathbf{q}^\top\mathbf{k}}{\sqrt{d_h}} + \frac{(\mathbf{q}^\top\mathbf{k})^2}{2d_h}$ 分解为维度 $D = 1 + d_h + d_h^2$ 的特征映射。对 $d_h = 64$，状态 $\mathbf{S}_t \in \mathbb{R}^{D \times d_v}$（$d_v = 64$）多大？在什么序列长度 $n$ 处 softmax KV 缓存超过它？
:::

::: {.slide title="概念检验：tile、缓存与线性核（答案）"}
[检验你的理解]{.kicker}

::: {.d2l-note}
**答案：**

1. **仍是 $31$ 个 tile。** 由于核只跳过完全空白的 $128 \times 128$ tile，任何窗口 $2 \le w \le 128$ 都跨越边界进入左邻 tile，访问完全相同的 $2T - 1 = 31$ 个 tile。
2. **零变化。** 由于 $\mathrm{relu}(16x) = 16\,\mathrm{relu}(x)$ 是 1 次正齐次，因子 $16$ 在分子分母间恒等抵消。
3. **$D = 1 + 64 + 4{,}096 = 4{,}161$**，因此 $\mathbf{S}_t$ 存 $4{,}161 \times 64$ 个浮点（fp32 中 $1.02\text{ MiB}$），与 softmax KV 缓存（每 token $2 \times 64$ 个浮点）在 **$n = 2{,}081$ 个 token** 处打平。
:::
:::

::: {.slide title="小结：窗口与线性注意力"}
[要点]{.kicker}

| 概念/变体 | 数学规则 | 时间与内存代价 | 关键权衡/工程教训 |
| :--- | :--- | :--- | :--- |
| **因果滑窗** | $j \le i$ 且 $i - j < w$ | $\Theta(nwd)$ FLOPs，$O(wd)$ 缓存 | $L$ 层经多跳中继到达 $1 + L(w-1)$ 个 token |
| **混合窗口 + 全局** | 每 $1$ 个全局层配 $r$ 个窗口层 | $n \gg w$ 时缓存分数 $\to \dfrac{1}{r+1}$ | 以 KV 缓存的分数保留一跳长程检索 |
| **分块 tile 稀疏** | 仅当全部 $b^2$ 个条目为 `False` 时跳过 $b \times b$ tile | 窗口 $w=b$ 访问 $2T-1$ 个 tile（对比 $T(T+1)/2$ 个） | $n=32\text{K}$ 处 $> 30\times$ 加速；把 $w$ 与打包文档对齐到 tile 大小 $b$ |
| **线性注意力** | $\mathbf{o}_t^\top = \dfrac{\phi(\mathbf{q}_t)^\top \mathbf{S}_t}{\phi(\mathbf{q}_t)^\top \mathbf{z}_t + \epsilon}$ | $\Theta(n d_h d_v)$ FLOPs，**$O(d_h d_v)$ 状态** | 结合律 $(\phi(\mathbf{Q})\phi(\mathbf{K})^\top)\mathbf{V} = \phi(\mathbf{Q})(\phi(\mathbf{K})^\top\mathbf{V})$ 消除 $n^2$ |
| **分块线性形式** | 块内 $c \times c$ + 块间 $\mathbf{Q}_p\mathbf{S}$ | $\Theta(nc d_h + n d_h d_v)$ FLOPs | 在 GPU Tensor Core 上运行而不存储全部 $n$ 个状态矩阵 |
| **容量与锐度** | $\operatorname{rank}(\mathbf{S}_t) \le d_h$；$\mathrm{elu}+1$ 下 $\beta$ 抵消 | 至多存 $d_h$ 个正交键 | 需要数据相关衰减门 $\gamma_t$ 与混合 softmax 层 |
:::
