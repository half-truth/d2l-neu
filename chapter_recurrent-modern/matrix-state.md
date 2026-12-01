# 矩阵值状态递推
:label:`sec_matrix-state`

:numref:`sec_mamba` 的选择性状态空间模型逐词元地决定保留什么、保留多久，但我们还没有追问：一个固定大小的状态究竟能存储并检索多少个互不相同的联想。语言建模的很大一部分需要*联想召回*——把某个键绑定到某个值（`rate = 0.05`，或*“Mira is the ship's engineer”*），并在数百个词元之后该键再次出现时把值取回来。Transformer 通过把过去所有的键与值保存在不断增长的 KV 缓存中、并把查询与它们逐一比较来解决联想召回。那么，固定大小的循环状态是否也能存储并检索键值对？它的容量又如何随状态大小扩展？

可以——只要状态是一个*矩阵* $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$，通过累加外积 $\mathbf{v}_t \mathbf{k}_t^\top$ 更新，并通过矩阵-向量乘法 $\mathbf{S}_t \mathbf{q}_t$ 查询。我们已经见过这种结构的两个实例：未归一化的线性注意力（:numref:`sec_windowed-linear-attention`）与 Mamba 的 $H \times N$ 通道×状态矩阵（:numref:`sec_mamba`）。下面我们推导外积矩阵记忆的精确检索误差与容量扩展规律，加入一个由输入决定的标量衰减以遗忘过时的键值对，在带衰减的矩阵递推与因果掩码线性注意力之间建立*状态空间对偶*，实现硬件友好的分块训练算法（`chunked_linear_attention`），并检验训练后的 `GatedLinearAttention` 层在多查询联想召回上是否遵守该理论容量规律。

```{.python .input #matrix-state-matrix-state-recurrences}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #matrix-state-matrix-state-recurrences}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 联想记忆

### 写入与读取键值对

最简单的联想记忆通过累加外积来存储键值对。在 $\mathbb{R}^2$ 中做一个玩具式的演示：把正交单位键 $\mathbf{k}_1 = (1, 0)^\top$ 与 $\mathbf{k}_2 = (0, 1)^\top$ 分别绑定到标量值 $v_1 = 3$ 与 $v_2 = 5$，得到行向量 $\mathbf{S} = v_1 \mathbf{k}_1^\top + v_2 \mathbf{k}_2^\top = (3, 5)$。用任一键去乘都能无误差地取回其值：$\mathbf{S}\mathbf{k}_1 = 3$、$\mathbf{S}\mathbf{k}_2 = 5$。然而，一旦加入第三对 $\mathbf{k}_3 = (1, 1)^\top / \sqrt{2}$（对应 $v_3 = 7$），$\mathbf{k}_3$ 就与 $\mathbf{k}_1$、$\mathbf{k}_2$ 重叠：$\mathbf{S}$ 变成 $(3 + 7/\sqrt{2}, 5 + 7/\sqrt{2}) \approx (7.95, 9.95)$，此时查询 $\mathbf{k}_1$ 返回的是 $7.95$ 而不是 $3$。两个键维度最多只能容纳两个互不串扰的正交键。

一般来说，给定键向量 $\mathbf{k}_t \in \mathbb{R}^{d_k}$、值向量 $\mathbf{v}_t \in \mathbb{R}^{d_v}$ 与查询向量 $\mathbf{q}_t \in \mathbb{R}^{d_k}$，状态是一个矩阵 $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$，它在每一步按下式更新与读取：

$$
\mathbf{S}_t = \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top, \qquad
\mathbf{y}_t = \mathbf{S}_t \mathbf{q}_t.
$$
:eqlabel:`eq_ms-recurrence`

每次写入都加上一个秩一矩阵 $\mathbf{v}_t \mathbf{k}_t^\top$，它把方向 $\mathbf{k}_t$ 映射到 $\mathbf{v}_t$；其中 $(\mathbf{q}_t, \mathbf{k}_t, \mathbf{v}_t)$ 是词元表示的可学习线性投影。

### 线性注意力

从 $\mathbf{S}_0 = \mathbf{0}$ 出发展开 :eqref:`eq_ms-recurrence` 即可看出，加性矩阵递推计算的正是未归一化的因果线性注意力（:numref:`sec_windowed-linear-attention`，:citet:`Katharopoulos.Vyas.Pappas.ea.2020`）：

$$\mathbf{y}_t = \Big(\sum_{s \le t} \mathbf{v}_s \mathbf{k}_s^\top\Big)
\mathbf{q}_t = \sum_{s \le t} (\mathbf{k}_s^\top \mathbf{q}_t)\,
\mathbf{v}_s.$$

从右侧求值时，每个输出 $\mathbf{y}_t$ 用点积相似度 $\mathbf{k}_s^\top \mathbf{q}_t$ 对过去的值 $\mathbf{v}_s$ 加权；从左侧求值时，外积之和则在固定大小的循环状态 $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$ 中向前传递。

### 串扰

$\mathbf{S} = \sum_{i=1}^n \mathbf{v}_i \mathbf{k}_i^\top$ 在串扰淹没信号之前能存下多少对键值？用已存储的单位键 $\mathbf{k}_j$（$\|\mathbf{k}_j\| = 1$）去查询，可以把目标值与其他 $n - 1$ 对键值的干扰分开：

$$
\mathbf{S}\mathbf{k}_j = \mathbf{v}_j + \sum_{i \neq j}
(\mathbf{k}_i^\top \mathbf{k}_j)\, \mathbf{v}_i.
$$
:eqlabel:`eq_ms-retrieval-error`

要做到精确的零误差读取，键必须两两正交，而 $\mathbb{R}^{d_k}$ 中最多只有 $d_k$ 个这样的键。对于随机单位键，我们可以精确地算出期望干扰。

**命题.** 设 $\mathbf{k}_1, \ldots, \mathbf{k}_n$ 独立且均匀地分布在 $\mathbb{R}^{d_k}$ 的单位球面上，并设 $\mathbf{v}_1, \ldots, \mathbf{v}_n \in \mathbb{R}^{d_v}$ 是独立于键而选取的单位向量。则每个已存储的键上的期望平方检索误差为：

$$
\mathbb{E}\,\big\|\mathbf{S}\mathbf{k}_j - \mathbf{v}_j\big\|^2 =
\frac{n - 1}{d_k}.
$$
:eqlabel:`eq_ms-capacity-law`

**证明.** 把 $\sum_{i \neq j} (\mathbf{k}_i^\top \mathbf{k}_j)\mathbf{v}_i$ 的平方范数展开，$i \neq l$ 的交叉项在期望下为零，因为给定 $\mathbf{k}_j$ 后，$\mathbf{k}_i^\top \mathbf{k}_j$ 与 $\mathbf{k}_l^\top \mathbf{k}_j$ 相互独立且均值皆为零。由于 $\|\mathbf{v}_i\|^2 = 1$，只剩下 $n - 1$ 个对角项 $\mathbb{E}[(\mathbf{k}_i^\top \mathbf{k}_j)^2]$。由 $\mathbb{R}^{d_k}$ 中单位球面的旋转对称性，$\mathbf{k}_i$ 的每个坐标的期望平方为 $1/d_k$，故 $\mathbb{E}[(\mathbf{k}_i^\top \mathbf{k}_j)^2] = 1/d_k$。对 $n - 1$ 个干扰对求和即得 $(n - 1)/d_k$。$\blacksquare$

值得注意的是，检索误差只取决于负载比 $(n - 1)/d_k$，而与某一对是在*何时*写入的无关：加性记忆是因拥挤、而非因老化而丢失键值对的。

为了在 NumPy 中实测 :eqref:`eq_ms-capacity-law`，`matrix_memory` 把 $n$ 对单位键与码本值写入 $\mathbf{S} = \sum_{i=1}^n \mathbf{v}_i \mathbf{k}_i^\top$（可选共享方向相关性 $\rho$），并返回平均平方检索误差以及在 256 个向量构成的单位码本上的最近邻召回率：

```{.python .input #matrix-state-interference-1}
%%tab pytorch, jax
def matrix_memory(d_k, nums, rho=0, num_values=256, trials=20, seed=0):
    """Read error and recall of S = sum_i v_i k_i^T over random unit keys."""
    rng = np.random.default_rng(seed)
    unit = lambda X: X / np.linalg.norm(X, axis=-1, keepdims=True)
    codebook = unit(rng.standard_normal((num_values, d_k)))
    errors, recalls = [], []
    for n in nums:
        error = recall = 0
        for _ in range(trials):
            K = unit(rng.standard_normal((n, d_k)))  # Keys as rows
            shared = unit(rng.standard_normal(d_k))  # A common direction
            K = unit(np.sqrt(1 - rho**2) * K + rho * shared)
            ids = rng.integers(0, num_values, n)
            S = codebook[ids].T @ K  # Sum of v_i k_i^T
            reads = K @ S.T  # Row j is S k_j
            error += ((reads - codebook[ids]) ** 2).sum(1).mean() / trials
            recall += ((reads @ codebook.T).argmax(1) == ids).mean() / trials
        errors.append(error)
        recalls.append(recall)
    return errors, recalls
```

我们在键值对负载 $n \in \{8, 16, \ldots, 512\}$ 上评估 `matrix_memory`：既用独立的随机键（$d_k \in \{32, 64, 128\}, \rho = 0$），也用相关键（$d_k = 64, \rho = 0.5$），并把平方读取误差同理论直线 $(n - 1)/d_k$ 画在一起：

```{.python .input #matrix-state-interference-2}
%%tab pytorch, jax
nums = [8, 16, 32, 64, 128, 256, 512]
results = {f'dₖ = {d_k}': matrix_memory(d_k, nums) for d_k in (32, 64, 128)}
results['dₖ = 64, ρ = 0.5'] = matrix_memory(64, nums, rho=0.5)
predictions = [[(n - 1) / d_k for n in nums] for d_k in (32, 64, 128)]
d2l.plot(nums, [err for err, _ in results.values()] + predictions,
         'stored pairs n', 'squared read error',
         legend=list(results) + ['$(n-1)/d_k$'], xscale='log', yscale='log',
         fmts=('-o', '-o', '-o', '-s', 'k:', 'k:', 'k:'), figsize=(5, 3.5))
print('recall at n =    ', ' '.join(f'{n:4d}' for n in nums))
for name, (_, recalls) in results.items():
    print(f'{name:17s}', ' '.join(f'{r:4.2f}' for r in recalls))
```

图中与表中凸显出两个性质：

1. **召回规模随状态元素总数 $d_k d_v$ 扩展：** 平方误差曲线正好落在 $(n - 1)/d_k$ 上。然而在 $n = d_k = d_v = 64$ 时，总平方误差 $\approx 1$（与单位信号 $\|\mathbf{v}_j\|^2 = 1$ 一样大），最近邻召回率仍是 $1.00$（$n = 128$ 时为 $96\%$）。为什么？因为干扰向量在各向同性地散布于全部 $d_v$ 个值维度上，所以它在任一候选码本向量上的投影方差 $\approx n / (d_k d_v)$。取 $d_v = d_k$ 时，$d_k$ 翻倍会使状态元素数 $d_k d_v$ 变为四倍，也使给定精度下可召回的键值对数量变为四倍（$d_k = 32$ 时在 $n = 32$、$d_k = 64$ 时在 $n = 128$ 达到 $96\%$；$d_k = 128$ 时在 $n = 512$ 为 $94\%$；练习 :exref:`ex_ms-value-width` 则独立地改变 $d_k$ 与 $d_v$）。
2. **键的相关性会造成无法消除的误差下限：** 当各键以权重 $\rho$ 共享一个方向时，键对之间的重叠平均为 $\approx \rho^2$，由此得到期望平方误差：

   $$
   \mathbb{E}\,\big\|\mathbf{S}\mathbf{k}_j - \mathbf{v}_j\big\|^2 \approx
   (n - 1)\Big(\rho^4 + \frac{(1 - \rho^2)^2}{d_k}\Big)
   $$

   这里假设各值均值为零（此外还有一项由有限码本样本均值带来的 $n$ 的二次项；见练习 :exref:`ex_ms-correlated-keys`）。由于 $\rho^4$ 并不随 $d_k$ 缩小，相关键（$\rho = 0.5$）会把 $n = d_k = 64$ 时的召回率从 $1.00$ 压到 $0.49$。

## 衰减

### 遗忘旧的键值对

若不衰减，曾经写入的每一对都以全权重留在 $\mathbf{S}_t$ 中，干扰便随序列长度无界增长。在每次写入之前用一个标量衰减 $a_t \in (0, 1)$ 乘状态，可以让较旧的键值对逐渐淡出：

$$
\mathbf{S}_t = a_t\, \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top,
\qquad a_t \in (0, 1).
$$
:eqlabel:`eq_ms-decay`

在恒定衰减 $a$ 下，$\ell$ 步之前写入的一对携带权重 $a^\ell$。这些权重之和为 $1/(1 - a)$（相当于有效窗口为 $1/(1 - a)$ 对），而进入干扰方差的平方权重之和为 $1/(1 - a^2)$，因此无论总序列长度如何，稳态期望干扰都被限制在 $1 / ((1 - a^2) d_k)$ 以内（练习 :exref:`ex_ms-sliding-window`）。由输入词元计算 $a_t$，可以让每个头在一段跨度内保持其状态，并在话题或从句的边界处将其清空。（相关的变体包括 RetNet 中每个头固定的衰减 :cite:`Sun.Dong.Huang.ea.2023`、Mamba-2 中每个头由输入决定的标量衰减 :cite:`Dao.Gu.2024`，以及门控线性注意力中按键坐标的向量衰减 $\mathbf{S}_{t-1}\textrm{diag}(\boldsymbol{\alpha}_t)$ :cite:`Yang.Wang.Shen.ea.2024`；我们采用每个头一个由输入决定的标量衰减。）

### 选择性状态空间模型即矩阵记忆

把 Mamba 选择性 SSM 的 $H$ 个通道状态 $\mathbf{h}_t^{(c)} \in \mathbb{R}^N$（:numref:`sec_mamba`，略去跳跃连接 $D_c x_{t,c}$）堆叠为矩阵 $\mathbf{S}_t \in \mathbb{R}^{H \times N}$ 的各行，就会发现 Mamba 本身已经是一个带衰减的矩阵值状态递推：

$$
\begin{aligned}
\mathbf{S}_t &= \mathbf{E}_t \odot \mathbf{S}_{t-1} + (\boldsymbol{\Delta}_t
\odot \mathbf{x}_t)\, \mathbf{B}_t^\top, \\
\mathbf{y}_t &= \mathbf{S}_t \mathbf{C}_t, \qquad
\mathbf{E}_t = \exp(\textrm{diag}(\boldsymbol{\Delta}_t)\,
\boldsymbol{\Lambda}).
\end{aligned}
$$

与 :eqref:`eq_ms-decay` 逐项对照，值向量是 $\mathbf{v}_t = \boldsymbol{\Delta}_t \odot \mathbf{x}_t \in \mathbb{R}^H$，键向量是 $\mathbf{k}_t = \mathbf{B}_t \in \mathbb{R}^N$，查询向量是 $\mathbf{q}_t = \mathbf{C}_t \in \mathbb{R}^N$。唯一的差别在于，Mamba 的衰减矩阵 $\mathbf{E}_t \in \mathbb{R}^{H \times N}$ 同时随通道与状态而变化；把 $\mathbf{E}_t$ 限制为每个头一个标量 $a_t$ 就得到 Mamba-2 :cite:`Dao.Gu.2024`（练习 :exref:`ex_ms-mamba`），并因此解锁下面基于矩阵乘法的对偶形式。

## 对偶形式

### 带衰减的展开

从 $\mathbf{S}_0 = \mathbf{0}$ 出发展开 :eqref:`eq_ms-decay` 可知，第 $s$ 步写入的一对到达第 $t \ge s$ 步时，会被累积衰减乘积 $L_{ts} = a_{s+1} a_{s+2} \cdots a_t$ 削弱：

$$\mathbf{y}_t = \sum_{s \le t} L_{ts}\, (\mathbf{k}_s^\top \mathbf{q}_t)\,
\mathbf{v}_s, \qquad L_{ts} = a_{s+1} a_{s+2} \cdots a_t.$$

把 $\mathbf{q}_t, \mathbf{k}_t, \mathbf{v}_t, \mathbf{y}_t$ 堆叠为 $\mathbf{Q}, \mathbf{K}, \mathbf{V}, \mathbf{Y}$ 的各行，并对 $s > t$ 置 $L_{ts} = 0$，即得*对偶形式*：

$$\mathbf{Y} = (\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top)\, \mathbf{V}.$$
:eqlabel:`eq_ms-semiseparable`

式 :eqref:`eq_ms-semiseparable` 就是带有*可学习的、由输入决定的衰减掩码* $\mathbf{L}$ 的因果线性注意力——:citet:`Dao.Gu.2024` 把这种对应关系称为*状态空间对偶*（SSD）。把 :eqref:`eq_ms-semiseparable` 当作逐步递推来求值需要 $O(T d_v d_k)$ 的运算量与 $O(d_v d_k)$ 的内存；而通过完整的 $T \times T$ 矩阵 $\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top$ 求值，则以并行的矩阵乘法运行，运算量为 $O(T^2(d_k + d_v))$、内存为 $O(T^2)$。我们把两种形式都显式写出，先从逐步顺序递推 `linear_attention_recurrent` 开始：

```{.python .input #matrix-state-unrolling-with-decay-1}
%%tab pytorch
def linear_attention_recurrent(Q, K, V, a):
    """y_t = S_t q_t with S_t = a_t S_{t-1} + v_t k_t^T, step by step."""
    S, outputs = Q.new_zeros(V.shape[-1], K.shape[-1]), []
    for q, k, v, a_t in zip(Q, K, V, a):
        S = a_t * S + torch.outer(v, k)
        outputs.append(S @ q)
    return torch.stack(outputs)
```

```{.python .input #matrix-state-unrolling-with-decay-1}
%%tab jax
def linear_attention_recurrent(Q, K, V, a):
    """y_t = S_t q_t with S_t = a_t S_{t-1} + v_t k_t^T, step by step."""
    def step(S, inputs):
        q, k, v, a_t = inputs
        S = a_t * S + jnp.outer(v, k)
        return S, S @ q
    S0 = jnp.zeros((V.shape[-1], K.shape[-1]))
    return jax.lax.scan(step, S0, (Q, K, V, a))[1]
```

接着，`decay_mask(log_a)` 用累积和构造下三角衰减矩阵 $L_{ts} = \exp(\sum_{r=s+1}^t \log a_r)$，从而使 `linear_attention_dual` 能一次性地在全部位置上求出 $\mathbf{Y} = (\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top)\mathbf{V}$：

```{.python .input #matrix-state-unrolling-with-decay-2}
%%tab pytorch
def decay_mask(log_a):  #@save
    """L[t, s] = a_{s+1} * ... * a_t for s <= t, and 0 for s > t."""
    cum = log_a.cumsum(-1)
    log_L = cum[..., :, None] - cum[..., None, :]  # Sum of log a over (s, t]
    causal = torch.ones(log_L.shape[-2:], dtype=torch.bool,
                        device=log_a.device).tril()
    return torch.exp(log_L.masked_fill(~causal, -torch.inf))

def linear_attention_dual(Q, K, V, a):
    """The same outputs as Y = (L * Q K^T) V, all positions at once."""
    return (decay_mask(torch.log(a)) * (Q @ K.T)) @ V
```

```{.python .input #matrix-state-unrolling-with-decay-2}
%%tab jax
def decay_mask(log_a):  #@save
    """L[t, s] = a_{s+1} * ... * a_t for s <= t, and 0 for s > t."""
    cum = log_a.cumsum(-1)
    log_L = cum[..., :, None] - cum[..., None, :]  # Sum of log a over (s, t]
    causal = jnp.tril(jnp.ones(log_L.shape[-2:], dtype=bool))
    return jnp.exp(jnp.where(causal, log_L, -jnp.inf))

def linear_attention_dual(Q, K, V, a):
    """The same outputs as Y = (L * Q K^T) V, all positions at once."""
    return (decay_mask(jnp.log(a)) * (Q @ K.T)) @ V
```

### 分块计算

两种纯粹的形式都不适合 GPU 训练：词元级递推要跑 $T$ 个很小的顺序步，而完整对偶形式要为每个头物化一个 $T \times T$ 矩阵。*分块*（chunking）把序列划分为 $T / m$ 个长度为 $m$ 的块（:numref:`fig_ms-semiseparable`），从而兼得两者之长。由于任意跨块衰减 $L_{ts}$ 都可分解为（键到其所在块末尾的衰减）$\times$（中间各块的衰减）$\times$（查询自其所在块起点的衰减），$\mathbf{L}$ 的每个非对角块秩都为 $1$——而 $\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top$ 的每个非对角块秩至多为 $d_k$，它们完全可以由跨块边界传递的 $d_v \times d_k$ 状态矩阵概括（练习 :exref:`ex_ms-rank-one`）。

![随机衰减下 :eqref:`eq_ms-semiseparable` 的掩码 $\mathbf{L}$，按块划分。对角块（蓝色轮廓）是并行计算的小型掩码注意力乘积。对角以下的每个块（橙色轮廓）在 $\mathbf{L}$ 中秩为一、在 $\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top$ 中秩至多为 $d_k$，它们由逐块传递的状态（箭头）来计入；阴影随衰减的累积而变淡。](../img/mdl-modernrnn-semiseparable.svg)
:label:`fig_ms-semiseparable`

把每个块内的位置从 $1$ 编号到 $m$，`chunked_linear_attention` 以三个批量步骤进行：

1. **块内（对角块）：** 在每个长度为 $m$ 的块内，用其 $m \times m$ 衰减掩码并行地求值对偶形式 :eqref:`eq_ms-semiseparable`。
2. **跨块（块边界状态）：** 设 $\gamma^{(c)} = a_1 \cdots a_m$ 为第 $c$ 块的总衰减。第 $c$ 块末尾的状态满足块级线性递推

   $$\mathbf{S}^{(c)} = \gamma^{(c)}\, \mathbf{S}^{(c-1)} + \sum_{t=1}^{m}
   L_{mt}\, \mathbf{v}_t \mathbf{k}_t^\top,$$

   `d2l.linear_scan` 用 $\lceil \log_2(T/m) \rceil$ 轮在全部 $T / m$ 个块上求值该递推。
3. **过去状态读取（非对角块）：** 为第 $c$ 块中的每个位置 $t$ 加上 $(a_1 \cdots a_t)\,\mathbf{S}^{(c-1)}\mathbf{q}_t$。

此时几乎所有 FLOPs 都是稠密矩阵乘法，峰值工作内存则从 $O(T^2)$ 降到 $O(Tm + (T/m) d_v d_k)$。

```{.python .input #matrix-state-chunked-computation-1}
%%tab pytorch
def chunked_linear_attention(Q, K, V, log_a, chunk_size):  #@save
    """y_t = S_t q_t with S_t = a_t S_{t-1} + v_t k_t^T, computed in chunks.

    Q, K: (batch_size, T, d_k); V: (batch_size, T, d_v); log_a: (batch_size, T)
    """
    B, T, m = Q.shape[0], Q.shape[1], chunk_size
    Q, K, V = (X.reshape(B, T // m, m, -1) for X in (Q, K, V))
    log_a = log_a.reshape(B, T // m, m)
    # 1. Within chunks: the dual form, one m x m mask per chunk
    Y = (decay_mask(log_a) * (Q @ K.mT)) @ V
    # 2. Across chunks: S^(c) = gamma^(c) S^(c-1) + sum_t L_mt v_t k_t^T
    cum = log_a.cumsum(-1).unsqueeze(-1)  # Log decay from the chunk's start
    writes = V.mT @ (K * torch.exp(cum[:, :, -1:] - cum))
    S = d2l.linear_scan(torch.exp(cum[:, :, -1:]), writes)  # At chunk ends
    S = torch.cat([torch.zeros_like(S[:, :1]), S[:, :-1]], 1)  # At the starts
    # 3. Every step reads the state at its chunk's start, decayed to it
    return (Y + (Q * torch.exp(cum)) @ S.mT).reshape(B, T, -1)
```

```{.python .input #matrix-state-chunked-computation-1}
%%tab jax
def chunked_linear_attention(Q, K, V, log_a, chunk_size):  #@save
    """y_t = S_t q_t with S_t = a_t S_{t-1} + v_t k_t^T, computed in chunks.

    Q, K: (batch_size, T, d_k); V: (batch_size, T, d_v); log_a: (batch_size, T)
    """
    B, T, m = Q.shape[0], Q.shape[1], chunk_size
    Q, K, V = (X.reshape(B, T // m, m, -1) for X in (Q, K, V))
    log_a = log_a.reshape(B, T // m, m)
    # 1. Within chunks: the dual form, one m x m mask per chunk
    Y = (decay_mask(log_a) * (Q @ K.mT)) @ V
    # 2. Across chunks: S^(c) = gamma^(c) S^(c-1) + sum_t L_mt v_t k_t^T
    cum = log_a.cumsum(-1)[..., None]  # Log decay from the chunk's start
    writes = V.mT @ (K * jnp.exp(cum[:, :, -1:] - cum))
    S = d2l.linear_scan(jnp.exp(cum[:, :, -1:]), writes)  # At chunk ends
    S = jnp.concatenate([jnp.zeros_like(S[:, :1]), S[:, :-1]], 1)  # Starts
    # 3. Every step reads the state at its chunk's start, decayed to it
    return (Y + (Q * jnp.exp(cum)) @ S.mT).reshape(B, T, -1)
```

我们来验证：在长度为 $T = 512$ 的序列上，顺序递推、完整对偶形式以及在块大小 $m \in \{16, 64, 256\}$ 下的分块算法，在 float32 精度内彼此一致。

```{.python .input #matrix-state-chunked-computation-2}
%%tab pytorch
gen = torch.Generator().manual_seed(0)  # Local: later training stays unseeded
T, d_k, d_v = 512, 64, 64
Q, K, V = (torch.randn(T, d, generator=gen) for d in (d_k, d_k, d_v))
a = 0.8 + 0.19 * torch.rand(T, generator=gen)  # Decays in (0.8, 0.99)
Y = linear_attention_recurrent(Q, K, V, a)
forms = {'dual form': linear_attention_dual(Q, K, V, a)}
for m in (16, 64, 256):
    forms[f'chunks of {m}'] = chunked_linear_attention(
        Q[None], K[None], V[None], torch.log(a)[None], m)[0]
for name, Y_form in forms.items():
    print(f'{name:13s} relative deviation from the recurrence: '
          f'{(Y_form - Y).abs().max() / Y.abs().max():.1e}')
```

```{.python .input #matrix-state-chunked-computation-2}
%%tab jax
T, d_k, d_v = 512, 64, 64
key_q, key_k, key_v, key_a = jax.random.split(jax.random.key(0), 4)
Q, K = jax.random.normal(key_q, (T, d_k)), jax.random.normal(key_k, (T, d_k))
V = jax.random.normal(key_v, (T, d_v))
a = 0.8 + 0.19 * jax.random.uniform(key_a, (T,))  # Decays in (0.8, 0.99)
with jax.default_matmul_precision('highest'):  # Full float32, not TF32
    Y = linear_attention_recurrent(Q, K, V, a)
    forms = {'dual form': linear_attention_dual(Q, K, V, a)}
    for m in (16, 64, 256):
        forms[f'chunks of {m}'] = chunked_linear_attention(
            Q[None], K[None], V[None], jnp.log(a)[None], m)[0]
for name, Y_form in forms.items():
    print(f'{name:13s} relative deviation from the recurrence: '
          f'{jnp.abs(Y_form - Y).max() / jnp.abs(Y).max():.1e}')
```

所有形式在 $\sim 10^{-6}$ 的相对误差内一致（练习 :exref:`ex_ms-operations` 分析最优块大小 $m$）。

## 门控线性注意力层

### 层结构

`GatedLinearAttention` 把多头分块线性注意力封装成一个序列混合器。对每个头 $h$，它计算一个由输入决定的标量衰减 $a_{t,h} = \sigma(\mathbf{w}_h^\top \mathbf{x}_t + b_h)$；偏置经 `init_decays` 初始化，使初始时间尺度 $\tau_h$（$a_{t,h} \approx e^{-1/\tau_h}$）在各头之间按对数均匀地覆盖 $[4, 256]$ 步。

```{.python .input #matrix-state-the-layer-1}
%%tab pytorch
class GatedLinearAttention(nn.Module):  #@save
    """Multi-head linear attention with one input-dependent decay per head."""
    def __init__(self, num_hiddens, num_heads, chunk_size=16, conv_width=4,
                 timescales=(4, 256)):
        super().__init__()
        d = num_hiddens
        self.num_heads, self.chunk_size = num_heads, chunk_size
        self.W_qkv = nn.Linear(d, 3 * d, bias=False)
        self.conv = nn.Conv1d(3 * d, 3 * d, conv_width, groups=3 * d,
                              padding=conv_width - 1)  # One filter per channel
        self.W_a = nn.Linear(d, num_heads)  # Decay gate, one per head
        self.W_g = nn.Linear(d, d)  # Output gate
        self.W_o = nn.Linear(d, d, bias=False)
        d2l.init_lecun(self)
        self.init_decays(*timescales)  # Memories of 4 to 256 steps by default

    def init_decays(self, tau_min, tau_max):
        """Start the decays at exp(-1/tau), tau log-uniform in range."""
        b = self.W_a.bias
        tau = torch.logspace(math.log10(tau_min), math.log10(tau_max), len(b))
        with torch.no_grad():  # log sigmoid(b) = -1 / tau
            b.copy_(-torch.log(torch.expm1(1 / tau)))
```

```{.python .input #matrix-state-the-layer-1}
%%tab jax
class GatedLinearAttention(nnx.Module):  #@save
    """Multi-head linear attention with one input-dependent decay per head."""
    def __init__(self, num_hiddens, num_heads, chunk_size=16, conv_width=4,
                 timescales=(4, 256), *, rngs):
        d = num_hiddens
        self.num_heads, self.chunk_size = num_heads, chunk_size
        self.W_qkv = nnx.Linear(d, 3 * d, use_bias=False, rngs=rngs)
        self.conv = nnx.Conv(3 * d, 3 * d, (conv_width,),  # Causal, one
                             feature_group_count=3 * d,  # filter per channel
                             padding=((conv_width - 1, 0),), rngs=rngs)
        self.W_a = nnx.Linear(d, num_heads, rngs=rngs)  # Decay, per head
        self.W_g = nnx.Linear(d, d, rngs=rngs)  # Output gate
        self.W_o = nnx.Linear(d, d, use_bias=False, rngs=rngs)
        self.init_decays(*timescales)  # Memories of 4 to 256 steps by default

    def init_decays(self, tau_min, tau_max):
        """Start the decays at exp(-1/tau), tau log-uniform in range."""
        b = self.W_a.bias
        tau = jnp.logspace(math.log10(tau_min), math.log10(tau_max), len(b))
        b[...] = -jnp.log(jnp.expm1(1 / tau))  # log sigmoid(b) = -1 / tau
```

我们把记忆更新单独放进 `memory` 方法，这样 :numref:`sec_deltanet` 就能继承 `GatedLinearAttention` 并换入 delta 规则，而无需重复该块的其余部分。`heads_to_batch` 与 `batch_to_heads` 负责把头轴折叠进批次轴、再展开回来。

```{.python .input #matrix-state-the-layer-3}
%%tab pytorch
def heads_to_batch(Z, num_heads):  #@save
    """(batch_size, T, num_heads * e) -> (batch_size * num_heads, T, e)."""
    B, T, _ = Z.shape
    return Z.reshape(B, T, num_heads, -1).transpose(1, 2).flatten(0, 1)

def batch_to_heads(Y, batch_size):  #@save
    """(batch_size * num_heads, T, e) -> (batch_size, T, num_heads * e)."""
    _, T, e = Y.shape
    return Y.reshape(batch_size, -1, T, e).transpose(1, 2).flatten(2)

@d2l.add_to_class(GatedLinearAttention)  #@save
def decays(self, X):
    """Log decays, (batch_size * num_heads, T)."""
    return heads_to_batch(F.logsigmoid(self.W_a(X)), self.num_heads)[..., 0]

@d2l.add_to_class(GatedLinearAttention)  #@save
def memory(self, X, Q, K, V, log_a):
    """Outputs of the decayed matrix memory of every head. X is unused here;
    the delta rule of the next section reads its write strengths from it."""
    return chunked_linear_attention(Q, K, V, log_a, self.chunk_size)
```

```{.python .input #matrix-state-the-layer-3}
%%tab jax
def heads_to_batch(Z, num_heads):  #@save
    """(batch_size, T, num_heads * e) -> (batch_size * num_heads, T, e)."""
    B, T, _ = Z.shape
    return Z.reshape(B, T, num_heads, -1).swapaxes(1, 2).reshape(
        B * num_heads, T, -1)

def batch_to_heads(Y, batch_size):  #@save
    """(batch_size * num_heads, T, e) -> (batch_size, T, num_heads * e)."""
    _, T, e = Y.shape
    return Y.reshape(batch_size, -1, T, e).swapaxes(1, 2).reshape(
        batch_size, T, -1)

@d2l.add_to_class(GatedLinearAttention)  #@save
def decays(self, X):
    """Log decays, (batch_size * num_heads, T)."""
    return heads_to_batch(jax.nn.log_sigmoid(self.W_a(X)),
                          self.num_heads)[..., 0]

@d2l.add_to_class(GatedLinearAttention)  #@save
def memory(self, X, Q, K, V, log_a):
    """Outputs of the decayed matrix memory of every head. X is unused here;
    the delta rule of the next section reads its write strengths from it."""
    return chunked_linear_attention(Q, K, V, log_a, self.chunk_size)
```

前向传播的过程是（:numref:`fig_ms-gla-layer`）：

1. 一个宽度为 4 的深度可分离因果卷积与 SiLU 把相邻词元混合成 $(\mathbf{Q}, \mathbf{K}, \mathbf{V})$，使位置 $t$ 的值词元能在单层内直接绑定到位置 $t - 1$ 的键词元（:numref:`sec_hybrids` 对该卷积做了消融）。
2. 查询与键经 $\ell_2$ 归一化为单位长度（与 :eqref:`eq_ms-capacity-law` 的设定一致）。
3. 每个头的读取结果经 RMS 归一化，由 $\textrm{SiLU}(\mathbf{W}_g \mathbf{x}_t)$ 门控，再投影回宽度 $d$ :cite:`Yang.Wang.Shen.ea.2024`。

![门控线性注意力层。一次投影加一个短的因果卷积给出每个头的查询、键与值，第二次投影则为每个头给出其衰减 $a_t$。矩阵记忆按块计算。其读取结果按头做 RMS 归一化，乘以由输入算出的门，再投影回宽度 $d$。](../img/mdl-modernrnn-gla-layer.svg)
:label:`fig_ms-gla-layer`

```{.python .input #matrix-state-the-layer-2}
%%tab pytorch
@d2l.add_to_class(GatedLinearAttention)  #@save
def forward(self, X):  # X: (batch_size, num_steps, num_hiddens)
    B, T = X.shape[:2]
    QKV = self.conv(self.W_qkv(X).mT)[..., :T].mT  # Causal: drop the tail
    Q, K, V = (heads_to_batch(Z, self.num_heads)
               for Z in F.silu(QKV).chunk(3, -1))
    Q, K = F.normalize(Q, dim=-1), F.normalize(K, dim=-1)  # Unit length
    Y = self.memory(X, Q, K, V, self.decays(X))  # (B * num_heads, T, d / h)
    Y = F.rms_norm(Y, Y.shape[-1:], eps=1e-6)  # Unit RMS per head
    return self.W_o(batch_to_heads(Y, B) * F.silu(self.W_g(X)))
```

```{.python .input #matrix-state-the-layer-2}
%%tab jax
@d2l.add_to_class(GatedLinearAttention)  #@save
def __call__(self, X):  # X: (batch_size, num_steps, num_hiddens)
    QKV = jax.nn.silu(self.conv(self.W_qkv(X)))
    Q, K, V = (heads_to_batch(Z, self.num_heads)
               for Z in jnp.split(QKV, 3, -1))
    Q, K = (Z / jnp.maximum(jnp.linalg.norm(Z, axis=-1, keepdims=True), 1e-12)
            for Z in (Q, K))  # Unit length
    Y = self.memory(X, Q, K, V, self.decays(X))  # (B * num_heads, T, d / h)
    Y = Y / jnp.sqrt((Y ** 2).mean(-1, keepdims=True) + 1e-6)  # Unit RMS
    return self.W_o(batch_to_heads(Y, X.shape[0]) * jax.nn.silu(self.W_g(X)))
```

### 联想召回

训练好的神经网络会按照为随机键推导出的 $O(d_k d_v)$ 容量规律来填充其矩阵状态吗？我们用合成的*多查询联想召回*基准 :cite:`Arora.Eyuboglu.Timalsina.ea.2024` 来检验这一点。每个序列先给出 $n$ 对键值（一个互不相同的键词元，后跟一个取自 4 个类别的值词元），然后是可选填充词元，最后把全部 $n$ 个键以随机顺序再次作为查询给出。（选项 `num_rebound` 与 `gap` 会把一部分键改写为新值，供 :numref:`sec_deltanet` 使用。）

```{.python .input #hybrids-associative-recall-1}
%%tab pytorch, jax
def associative_recall(rng, batch_size, num_pairs, num_keys=512,  #@save
                       num_values=4, num_steps=256, num_rebound=0, gap=None):
    """Key-value pairs, filler, then every key again as a query. The first
    num_rebound keys are written twice, the second time with a new value,
    at any later write or, given gap, gap writes after the first one.
    Returns the tokens (values, then keys, then the filler), the latest
    value of each query's key, and a mask of the queries for rebound keys."""
    n, r = num_pairs, num_rebound
    keys = np.argsort(rng.random((batch_size, num_keys)), 1)[:, :n]
    values = rng.integers(0, num_values, (batch_size, n + r))
    values[:, n:] = (values[:, :r] + rng.integers(  # A new value
        1, num_values, (batch_size, r))) % num_values
    if gap is None:  # Random write order, each second write after the first
        slots = np.argsort(rng.random((batch_size, n + r)), 1)
        slots[:, :r], slots[:, n:] = (np.minimum(slots[:, :r], slots[:, n:]),
                                      np.maximum(slots[:, :r], slots[:, n:]))
    else:  # First writes in random order, second ones gap first writes later
        first = np.argsort(rng.random((batch_size, n)), 1)
        times = np.concatenate([first, first[:, :r] + gap - 0.5], 1)
        slots = np.argsort(np.argsort(times, 1), 1)
    X = np.full((batch_size, num_steps), num_values + num_keys)  # Filler
    rows = np.arange(batch_size)[:, None]
    X[rows, 2 * slots] = num_values + np.concatenate([keys, keys[:, :r]], 1)
    X[rows, 2 * slots + 1] = values
    order = np.argsort(rng.random((batch_size, n)), 1)  # Queries
    X[:, -n:] = num_values + np.take_along_axis(keys, order, 1)
    latest = np.concatenate([values[:, n:], values[:, r:n]], 1)
    return X, np.take_along_axis(latest, order, 1), order < r
```

我们来查看一条含 4 对键值与 1 个改写键的短序列（词元 `0..3` 是值，`4..515` 是键，`516` 是填充词元）：

```{.python .input #matrix-state-associative-recall-1}
%%tab pytorch, jax
X, Y, rebound = associative_recall(np.random.default_rng(0), 1, 4,
                                   num_steps=16, num_rebound=1)
print('tokens: ', X[0])
print('answers:', Y[0], ' written twice:', rebound[0])
```

下面的训练框架 `train_recall` 用 AdamW 训练模型 2,000 步（峰值学习率 $0.01$，带余弦预热），在键值对负载 $n \in \{4, 8, 16, 32, 64\}$ 之间循环，并在每个负载上用 1,024 条新序列评估召回率。

```{.python .input #hybrids-the-recall-sweep-1}
%%tab pytorch
def train_recall(model, pairs=(4, 8, 16, 32, 64), num_updates=2000,  #@save
                 **task):
    """Train on associative recall (task: options of associative_recall)
    with a cycling number of pairs, 256 sequences per update, AdamW at peak
    rate 0.01; return the accuracy per number of pairs."""
    rng = np.random.default_rng()
    length = lambda n: 32 * math.ceil(
        (3 * n + 2 * task.get('num_rebound', 0)) / 32)
    data = lambda n, size: associative_recall(
        rng, size, n, num_steps=length(n), **task)[:2]
    model.to(d2l.try_gpu())
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2,
                                  weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda t: (
        d2l.cosine_warmup(t, num_updates, num_updates // 10)))
    d2l.train_queries(model, lambda step: data(pairs[step % len(pairs)],
                      256), num_updates, optimizer, scheduler)
    return {n: float(d2l.query_accuracy(model, *data(n, 1024)))
            for n in pairs}
```

```{.python .input #hybrids-the-recall-sweep-1}
%%tab jax
def train_recall(model, pairs=(4, 8, 16, 32, 64), num_updates=2000,  #@save
                 **task):
    """Train on associative recall (task: options of associative_recall)
    with a cycling number of pairs, 256 sequences per update, AdamW at peak
    rate 0.01; return the accuracy per number of pairs."""
    rng = np.random.default_rng()
    length = lambda n: 32 * math.ceil(
        (3 * n + 2 * task.get('num_rebound', 0)) / 32)
    data = lambda n, size: associative_recall(
        rng, size, n, num_steps=length(n), **task)[:2]
    schedule = lambda t: 1e-2 * d2l.cosine_warmup(t, num_updates,
                                                  num_updates // 10)
    optimizer = nnx.Optimizer(model, optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(schedule, weight_decay=0.01)), wrt=nnx.Param)
    d2l.train_queries(model, lambda step: data(pairs[step % len(pairs)],
                      256), num_updates, optimizer)
    return {n: float(d2l.query_accuracy(model, *data(n, 1024)))
            for n in pairs}
```

为了在*不*改变模型宽度或参数量的前提下改变矩阵状态容量，我们在 `memory_model(num_heads)` 中固定一个宽度 $d = 32$ 的两块 `SeqLM`，并把宽度划分为 $h \in \{8, 4, 2\}$ 个头，每个头的维度为 $e = d / h \in \{4, 8, 16\}$：

```{.python .input #matrix-state-associative-recall-2}
%%tab pytorch
def memory_model(num_heads, num_hiddens=32, vocab_size=4 + 128 + 1):
    """Two blocks of gated linear attention; tokens: values, keys, filler."""
    return d2l.SeqLM(vocab_size, num_hiddens, [GatedLinearAttention(
        num_hiddens, num_heads, timescales=(256, 2048)) for _ in range(2)])
```

```{.python .input #matrix-state-associative-recall-2}
%%tab jax
def memory_model(num_heads, num_hiddens=32, vocab_size=4 + 128 + 1):
    """Two blocks of gated linear attention; tokens: values, keys, filler."""
    rngs = nnx.Rngs(d2l.get_key())  # A new initialization each call
    return d2l.SeqLM(vocab_size, num_hiddens, [GatedLinearAttention(
        num_hiddens, num_heads, timescales=(256, 2048), rngs=rngs)
        for _ in range(2)], rngs=rngs)
```

由于每个头维护一个 $e \times e$ 的状态矩阵，每层的状态元素总数为 $h \cdot e^2 = d \cdot e \in \{128, 256, 512\}$，而总参数量几乎不变（约 $37{,}000$）。我们用 `train_recall` 对每种头配置各训练两次：

```{.python .input #matrix-state-associative-recall-3}
%%tab pytorch, jax
recall = {}
for num_heads in (8, 4, 2):
    d_h = 32 // num_heads
    name = f'{num_heads} heads of {d_h}, {num_heads * d_h ** 2} entries'
    models = [memory_model(num_heads) for _ in range(2)]
    recall[name] = [train_recall(model, num_keys=128) for model in models]
    print(f'{name:26s} {d2l.num_params(models[0]):,} parameters')
```

把平均召回准确率对键值对数量 $n \in \{4, 8, 16, 32, 64\}$ 作图并制表，即可看出检索容量如何随状态元素总数扩展：

```{.python .input #matrix-state-associative-recall-4}
%%tab pytorch, jax
pairs = list(recall[name][0])
d2l.plot(pairs, [[np.mean([run[n] for run in runs]) for n in pairs]
                 for runs in recall.values()], 'pairs in the sequence',
         'recall, mean of two runs', legend=list(recall), xscale='log',
         ylim=(0.2, 1.02), fmts=('-o', '-s', '-^'), figsize=(4.5, 3))
d2l.plt.xticks(pairs, pairs)  # Ticks at the numbers of pairs
print(f'{"pairs":26s}', ''.join(f'{n:>11d}' for n in pairs))
for name, runs in recall.items():
    print(f'{name:26s}', ''.join(f'{runs[0][n]:6.2f}/{runs[1][n]:.2f}'
                                 for n in pairs))
```

三种配置都能解决 4 对键值（$\ge 98\%$），且随着键值对负载增大，召回率直接随状态元素数扩展：把状态容量从 128 个元素（$8 \times 4^2$）翻倍到 256 个元素（$4 \times 8^2$），在给定精度下可召回的键值对数量大约翻倍（64 对时从 $\sim 0.50$ 升到 $\sim 0.75$），而 512 个元素（$2 \times 16^2$）在所有 $\ge 16$ 的负载上都优于 128 个元素。

所有加性矩阵记忆都留下一个结构性缺陷：写入 $\mathbf{v}_t \mathbf{k}_t^\top$ 只是在 $\mathbf{k}_t$ 下已存储的值上做*加法*。若某个键被第二次绑定到新值，查询该键返回的便是新旧值的叠加。教会记忆*覆写*某个键的值，正是 :numref:`sec_deltanet` 的主题。

## 小结

矩阵值状态 $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$ 通过外积写入 $\mathbf{v}_t \mathbf{k}_t^\top$ 存储键值对，并通过线性查询 $\mathbf{S}_t \mathbf{q}_t$ 取回它们。展开之后，该递推就是因果线性注意力——而 Mamba 的选择性 SSM 是键为 $\mathbf{B}_t$、查询为 $\mathbf{C}_t$ 的一个实例。在随机单位键下，$n$ 次写入之后键对之间的串扰会带来 $(n - 1)/d_k$ 的期望平方检索误差，而最近邻召回容量随状态元素总数 $d_k d_v$ 扩展。为每个头加入一个由输入决定的标量衰减 $a_t \in (0, 1)$，可使旧的键值对淡出，并与因果掩码线性注意力 $\mathbf{Y} = (\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top)\mathbf{V}$ 建立*状态空间对偶*。按块求值该对偶形式，把并行的块内矩阵乘法与块间扫描结合起来，内存为 $O(T)$。在参数量固定的多查询联想召回任务上，把 `GatedLinearAttention` 层的状态元素数翻倍，大致能把可召回的键值对数量翻倍，不过纯加性写入仍无法覆写先前绑定的键。

## 练习

1. **将 Mamba 视为矩阵记忆。** 在形式
   $\mathbf{S}_t = \mathbf{E}_t \odot \mathbf{S}_{t-1} +
   (\boldsymbol{\Delta}_t \odot \mathbf{x}_t)\, \mathbf{B}_t^\top$ 中，
   $\mathbf{E}_t = \exp(\textrm{diag}(\boldsymbol{\Delta}_t)\,
   \boldsymbol{\Lambda})$，衰减的对数是速率矩阵，其中
   第 $c$ 行按步长 $\Delta_{t,c}$ 缩放。
    1. 在 $\boldsymbol{\Delta}_t$ 与速率
       $\boldsymbol{\Lambda}$ 上需满足哪些条件，才能使 $\mathbf{E}_t$ 成为
       全 1 矩阵的标量倍数，从而让更新具有
       :eqref:`eq_ms-decay` 的形式？Mamba-2 施加了其中哪些
       条件，又把什么保留为依赖输入的量？
    1. 对本节中的每种衰减形式（RetNet、Mamba-2、门控
       线性注意力、Mamba），数出每个词元上决定单个头的
       $d_v \times d_k$ 元素衰减的、依赖输入的数字
       个数。
   :exlabel:`ex_ms-mamba`

1. **秩一块。** 设 $p_t = a_1 a_2 \cdots a_t$ 为
   :eqref:`eq_ms-semiseparable` 中各衰减的乘积。
    1. 用 $p_t$ 表示 $L_{ts}$，并证明 $\mathbf{L}$ 的每个
       行索引均不小于列索引的子矩阵
       其秩都为一。
    1. 由此推出：$\mathbf{L} \odot
       \mathbf{Q}\mathbf{K}^\top$ 中每个把某块与更早的块耦合起来的块，
       秩至多为 $d_k$。指出 `chunked_linear_attention`
       在何处施加此类块的查询侧与键侧衰减。
    1. 若按每个键坐标施加衰减，$\mathbf{S}_t = \mathbf{S}_{t-1}
       \textrm{diag}(\boldsymbol{\alpha}_t) + \mathbf{v}_t
       \mathbf{k}_t^\top$，则没有单个掩码 $\mathbf{L}$ 能乘以
       $\mathbf{Q}\mathbf{K}^\top$。写出查询 $t$ 与键 $s$ 的
       带衰减分数，并证明耦合两个块的块其
       秩仍至多为 $d_k$。
   :exlabel:`ex_ms-rank-one`

1. **运算计数。** 把一次乘加记为两次浮点
   运算，令 $d_k = d_v = d$，并只保留主导项。
    1. 数出递推、对偶形式与分块在长度
       $T$、块大小 $m$ 下的运算量，并把分块的
       计数拆成算法的三个部分。
    1. 证明当 $m \le d$ 时分块形式的代价至多是
       递推的某个小常数倍，并计算 $T = 4096$、
       $d = 64$、$m = 256$ 时分块与对偶的运算量之比。
    1. 把某个方案的运行时间建模为运算量除以
       吞吐量 $P$，再加上每个顺序步的固定时间 $\tau$：递推为
       $T$ 步，分块形式为 $T/m$ 步。求使分块
       时间最小的块大小，并对
       $T = 4096$、$d = 64$、$P = 10^{13}$ 次运算每秒、
       $\tau = 5\,\mu\textrm{s}$ 求值。按该模型，分块形式
       比递推快多少？
   :exlabel:`ex_ms-operations`

1. **相关键。** ● `matrix_memory` 中满足 $\rho > 0$ 的键，是
   $\sqrt{1-\rho^2}\, \mathbf{g}_i + \rho\,
   \mathbf{c}$ 的归一化版本，其中各 $\mathbf{g}_i$ 为相互独立的随机单位向量，
   而 $\mathbf{c}$ 为一个共享的单位向量。正文中的公式把两个不同键的重叠
   建模为 $\rho^2 + \epsilon_{ij}$，其中各 $\epsilon_{ij}$ 相互独立、均值为零、
   方差为 $(1-\rho^2)^2/d_k$，
   并假定各值的均值为零。
    1. `matrix_memory` 中的值来自一个含 256 个随机
       向量的码本，其均值 $\bar{\mathbf{v}}$ 并不精确为零。证明
       这会给期望平方误差增加一项，正比于 $(n-1)(n-2)\,
       \|\bar{\mathbf{v}}\|^2$，并把你的
       完整预测与实测误差相比较。
    1. 对码本去中心化（减去其均值，再把每个元素
       重新归一化），并检验曲线的上翘是否消失。
    1. 在 $d_k = 64$ 与 $d_k = 256$ 下，测量 $\rho \in \{0, 0.25, 0.5,
       0.75\}$ 时的误差与召回率。对哪些 $\rho$，
       更宽的键仍然有帮助？误差又在何处趋近 $(n-1)
       \rho^4$？
   :exlabel:`ex_ms-correlated-keys`

1. [code] **键与值取不同宽度。** ● 让 `matrix_memory` 拥有
   自己的值宽度 `d_v`，使码本中保存 256 个位于
   $\mathbb{R}^{d_v}$ 的随机单位向量。
    1. 保持 $n/(d_k d_v) = 1/32$，测量 $(d_k, d_v) = (64,
       64)$、$(256, 16)$ 与 $(16, 256)$ 时的召回率。召回率是否只取决于
       乘积 $d_k d_v$？
    1. 证明期望平方读取误差并不依赖 $d_v$，
       因此它无法解释你所测到的现象。
    1. 每个码本元素大约被存储在 $n/256$ 个键之下。证明
       它们与读取键的重叠会沿该元素方向
       增加一份约为 $n/(256\, d_k)$ 的方差分量，并用它来解释
       乘积规律在哪些形状下失效。
   :exlabel:`ex_ms-value-width`

1. [code] **把衰减视为滑动窗口。** ● 给 `matrix_memory` 加入
   一个恒定衰减 $a$，使序列结束前 $\ell$ 步写入的那一对
   以权重 $a^\ell$ 进入最终记忆。
    1. 在 $d_k = 64$、$n = 256$ 时，对 $a \in \{1, 0.99,
       0.95, 0.9\}$，分别测量最旧与最新四分之一
       键值对的召回率。衰减给了最新的键值对什么，
       又让最旧的付出了什么代价？
    1. 仿照命题的证明，证明任一键上的期望平方
       干扰至多为 $1 / ((1-a^2)\, d_k)$。
       证明平方信号 $a^{2\ell}$ 超过该界的键值对
       数量至多约为 $d_k / e$，无论 $a < 1$ 取何值。
   :exlabel:`ex_ms-sliding-window`

[Discussions](https://d2l.discourse.group/t/36783)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §12.6]{.kicker}

矩阵值状态递推与门控线性注意力<br>**外积键值记忆 · 容量与串扰规律 · 状态空间对偶 · 分块训练**
:::
:::

::: {.slide title="从向量状态到联想键值矩阵"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{S}_t = \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top, \qquad \mathbf{y}_t = \mathbf{S}_t \mathbf{q}_t$$

- **联想召回：** 语言与代码不断地把某个键绑定到某个值（`rate = 0.05`），并在数百个词元之后把它取回来。
- **外积矩阵状态：** 把 $\mathbf{h}_t \in \mathbb{R}^d$ 升级为 $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$，以按键寻址的秩一外积写入，并通过 $\mathbf{S}_t \mathbf{q}_t$ 查询。
:::

::: {.col .fig}
@fig:ch12-mrnn-vector-vs-matrix-state
:::
:::
:::

::: {.slide title="二维玩具维度下的外积写入与串扰"}
[几何直觉]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{S} = 3\,\mathbf{k}_1^\top + 5\,\mathbf{k}_2^\top \implies \mathbf{S}\mathbf{k}_1 = 3, \quad \mathbf{S}\mathbf{k}_2 = 5$$

- **最多 $d_k$ 个正交键时精确：** 在 $\mathbb{R}^2$ 中，正交的 $\mathbf{k}_1 = (1, 0)^\top, \mathbf{k}_2 = (0, 1)^\top$ 之间零干扰（$\mathbf{k}_1^\top \mathbf{k}_2 = 0$）。
- **一旦 $n > d_k$ 就有串扰：** 加入带 $v_3 = 7$ 的第 3 个键 $\mathbf{k}_3 = (1, 1)^\top / \sqrt{2}$，会让 $7/\sqrt{2}$ 泄漏进 $\mathbf{S}\mathbf{k}_1 \approx 7.95$。
:::

::: {.col .fig}
@fig:ch12-mrnn-orthogonal-vs-crosstalk
:::
:::
:::

::: {.slide title="矩阵递推即未归一化的线性注意力"}
[左结合与右结合]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{y}_t = \Big(\sum_{s=1}^{t} \mathbf{v}_s \mathbf{k}_s^\top\Big)\mathbf{q}_t = \sum_{s=1}^{t} (\mathbf{k}_s^\top \mathbf{q}_t)\,\mathbf{v}_s$$

- **左结合（循环）：** 在 $O(d_v d_k)$ 的状态中累积 $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$，每个解码出的词元耗 $O(d_v d_k)$ 的运算量。
- **右结合（注意力）：** 通过并行的 Tensor Core GEMM 分块计算点积 $\mathbf{k}_s^\top \mathbf{q}_t$。
:::

::: {.col .fig}
@fig:ch12-mrnn-left-vs-right-assoc
:::
:::
:::

::: {.slide title="随机单位键的精确检索误差规律"}
[信号与干扰]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{S}\mathbf{k}_j = \mathbf{v}_j + \sum_{i \neq j} (\mathbf{k}_i^\top \mathbf{k}_j)\,\mathbf{v}_i, \qquad \mathbb{E}\,\|\mathbf{S}\mathbf{k}_j - \mathbf{v}_j\|^2 = \frac{n - 1}{d_k}$$

- **拥挤而非老化：** 对 $\mathbb{R}^{d_k}$ 球面上的随机单位键，每个已存储的键值对的期望平方误差都是 $(n - 1)/d_k$。
- **一维码本投影：** 沿任一错误码本向量 $\mathbf{c} \in \mathbb{R}^{d_v}$，方差降为 $(n - 1)/(d_k d_v)$。
:::

::: {.col .fig}
@fig:ch12-mrnn-retrieval-error-law
:::
:::
:::

::: {.slide title="经验误差与码本召回率随键值对负载 n 的变化"}
[理论容量与实测容量]{.kicker}

实测平方误差与最近邻召回率（256 向量码本）同直线 $(n - 1)/d_k$ 的对比：

@!matrix-state-interference-2
:::

::: {.slide title="最近邻召回率为何随元素数 dk dv 扩展"}
[各向同性误差投影]{.kicker}

请看表里 $d_k = d_v = 64$ 那一行：在 $n = 64$ 对时，平方误差为 $(64-1)/64 \approx 1.0$（与单位信号 $\|\mathbf{v}_j\|^2 = 1$ 一样大），最近邻召回率却仍是 **$1.00$**（$n = 128$ 时为 $0.96$）。为什么？

- **在 $d_v$ 个值维度上各向同性地散布：** 总干扰向量的平方范数 $\approx n / d_k$，但它在 $\mathbb{R}^{d_v}$ 中指向一个随机方向。
- **到任一错误码本向量 $\mathbf{c} \in \mathbb{R}^{d_v}$ 的一维投影：** 只有沿 $\mathbf{c}$ 的分量与真值 $\mathbf{v}_j$ 竞争，而该一维投影的方差为：
  $$\textrm{Var}\big(\mathbf{c}^\top (\mathbf{S}\mathbf{k}_j - \mathbf{v}_j)\big) = \frac{n - 1}{d_k\, d_v}$$
- **$O(d_k d_v)$ 的元素数规律：** 当 $d_v = d_k$ 时，$d_k$ 翻倍会使状态元素数 $d_k^2$ 变为**四倍**，也使在 $\sim 95\%$ 精度下可召回的键值对数量变为**四倍**（$32 \to 128 \to 512$ 对）。
:::

::: {.slide title="陷阱：键的相关性造成无法消除的下限"}
[各向异性干扰]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbb{E}\,\big\|\mathbf{S}\mathbf{k}_j - \mathbf{v}_j\big\|^2 \approx (n - 1)\Big(\rho^4 + \frac{(1 - \rho^2)^2}{d_k}\Big)$$

- **不会消失的重叠下限：** 当各键以权重 $\rho > 0$ 共享一个公共方向 $\mathbf{c}$ 时，下限 $(n - 1)\rho^4$ 在 $d_k \to \infty$ 时也不会缩小。
- **实测崩塌：** 在 $d_k = 64, \rho = 0.5$ 时，64 对键值的召回率从 $1.00$ 掉到 $0.49$。
:::

::: {.col .fig}
@fig:ch12-mrnn-correlated-key-cone
:::
:::
:::

::: {.slide title="借助输入相关衰减实现干扰有界的记忆"}
[遗忘过时的键值对]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{S}_t = a_t\, \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top, \qquad a_t \in (0, 1)$$

- **有效滑动窗口：** 在恒定衰减 $a$ 下，$\ell$ 步之前写入的一对携带权重 $a^\ell$，其总和为 $\frac{1}{1 - a}$（$a = 0.9$ 时为 $10$ 对；$a = 0.99$ 时为 $100$ 对）。
- **有界的稳态干扰：** 平方权重之和为 $\frac{1}{1 - a^2}$，从而把任意长度 $T$ 下的期望平方干扰限制在 $\frac{1}{(1 - a^2)d_k}$ 以内。
:::

::: {.col .fig}
@fig:ch12-mrnn-sliding-window-decay
:::
:::
:::

::: {.slide title="Mamba 与 Mamba-2 即带衰减的矩阵值状态递推"}
[统一 SSM 与线性注意力]{.kicker}

把 Mamba 选择性 SSM 的 $H$ 个通道状态 $\mathbf{h}_t^{(c)} \in \mathbb{R}^N$（§{sec_mamba}）堆叠为矩阵 $\mathbf{S}_t \in \mathbb{R}^{H \times N}$ 的各行，呈现出的正是同一套外积记忆结构：

$$\mathbf{S}_t = \mathbf{E}_t \odot \mathbf{S}_{t-1} + (\boldsymbol{\Delta}_t \odot \mathbf{x}_t)\,\mathbf{B}_t^\top, \qquad \mathbf{y}_t = \mathbf{S}_t \mathbf{C}_t$$

| 架构 | 值 $\mathbf{v}_t$ | 键 $\mathbf{k}_t$ 与查询 $\mathbf{q}_t$ | $\mathbf{S}_{t-1} \in \mathbb{R}^{d_v \times d_k}$ 上的衰减结构 |
| :--- | :--- | :--- | :--- |
| **线性注意力** | $\mathbf{v}_t \in \mathbb{R}^{d_v}$ | $\mathbf{k}_t, \mathbf{q}_t \in \mathbb{R}^{d_k}$ | 无衰减（$a_t = 1$） |
| **RetNet** | $\mathbf{v}_t \in \mathbb{R}^{d_v}$ | $\mathbf{k}_t, \mathbf{q}_t \in \mathbb{R}^{d_k}$ | 每个头固定标量 $a \in (0, 1)$ |
| **Mamba-2 / 标量 GLA** | $\mathbf{v}_t \in \mathbb{R}^{d_v}$ | $\mathbf{k}_t, \mathbf{q}_t \in \mathbb{R}^{d_k}$ | 每个头由输入决定的标量 $a_t \in (0, 1)$ |
| **向量衰减 GLA** | $\mathbf{v}_t \in \mathbb{R}^{d_v}$ | $\mathbf{k}_t, \mathbf{q}_t \in \mathbb{R}^{d_k}$ | 按键坐标 $\mathbf{S}_{t-1}\textrm{diag}(\boldsymbol{\alpha}_t)$（$\boldsymbol{\alpha}_t \in (0, 1)^{d_k}$） |
| **Mamba-1（§{sec_mamba}）** | $\boldsymbol{\Delta}_t \odot \mathbf{x}_t \in \mathbb{R}^H$ | $\mathbf{B}_t, \mathbf{C}_t \in \mathbb{R}^N$ | 逐元素的完整矩阵 $\mathbf{E}_t = \exp(\textrm{diag}(\boldsymbol{\Delta}_t)\boldsymbol{\Lambda})$ |
:::

::: {.slide title="状态空间对偶（SSD）：递推与掩码对偶"}
[原始形式与对偶形式]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{y}_t = \sum_{s=1}^{t} L_{ts}\,(\mathbf{k}_s^\top \mathbf{q}_t)\,\mathbf{v}_s \iff \mathbf{Y} = (\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top)\,\mathbf{V}$$

- **状态空间对偶（Dao & Gu, 2024）：** 代价为 $O(T d_v d_k)$ 的原始递推 $\mathbf{S}_t = a_t \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top$ 与代价为 $O(T^2 d)$ 的因果掩码线性注意力对偶，在 $L_{ts} = \prod_{r=s+1}^t a_r$ 下计算出完全相同的输出 $\mathbf{Y}$。
:::

::: {.col .fig}
@fig:ch12-mrnn-ssd-duality
:::
:::
:::

::: {.slide title="块半可分结构与分块训练"}
[硬件友好的分块]{.kicker}

::: {.cols .vc}
::: {.col}
把 $T$ 个词元划分成 $T/m$ 个长度为 $m$ 的块，可以兼得 Tensor Core GEMM 与线性扩展：

1. **块内（蓝色对角 $m \times m$ 块）：** 通过批量矩阵乘法在所有块上并行求值 $(\mathbf{L}_{\text{diag}} \odot \mathbf{Q}_c \mathbf{K}_c^\top)\mathbf{V}_c$。
2. **块间扫描（橙色非对角块）：** 由于 $L_{ts}$ 可跨块边界分解，$\mathbf{L}$ 的每个非对角块都**秩为 $1$**（在 $\mathbf{L}\odot\mathbf{Q}\mathbf{K}^\top$ 中秩 $\le d_k$）。在 $T/m$ 个块上扫描 $d_v \times d_k$ 的块末状态 $\mathbf{S}^{(c)} = \gamma^{(c)}\mathbf{S}^{(c-1)} + \text{writes}^{(c)}$ 需要 $\lceil\log_2(T/m)\rceil$ 轮。
3. **过去状态读取：** 为块中的每个位置加上 $(a_1\cdots a_t)\mathbf{S}^{(c-1)}\mathbf{q}_t$。
:::

::: {.col .fig}
![](../img/mdl-modernrnn-semiseparable.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="验证循环、对偶与分块三者等价"}
[数值验证]{.kicker}

在 $T = 512, d_k = d_v = 64$ 下比较逐顺序的 `linear_attention_recurrent`、完整的 $T \times T$ `linear_attention_dual` 与 `chunked_linear_attention`（$m \in \{16, 64, 256\}$）：

@!matrix-state-chunked-computation-2

::: {.d2l-note}
三种算法在 $\sim 10^{-6}$ 的相对误差内一致，而分块把峰值工作内存从 $O(T^2)$ 降到 $O(Tm + (T/m)d_v d_k)$。
:::
:::

::: {.slide title="门控线性注意力（GLA）序列混合器"}
[层结构]{.kicker}

::: {.cols .vc}
::: {.col}
- **宽度 4 的因果卷积 + SiLU：** 在外积写入之前把相邻的键、值词元 $(t-1, t)$ 绑定起来。
- **$\ell_2$ 归一化的 $\mathbf{Q}, \mathbf{K}$ 与对数均匀衰减：** 强制键为单位范数，并使各头的初始视野 $\tau_h \in [4, 256]$ 覆盖该范围。
- **逐头 RMSNorm 与 SiLU 门：** 在输出投影 $\mathbf{W}_o$ 之前稳定读取结果的尺度。
:::

::: {.col .fig .big}
@fig:ch12-mrnn-gla-block
:::
:::
:::

::: {.slide title="多查询联想召回基准的设置"}
[合成的压力测试]{.kicker}

训练好的神经网络会遵守为随机单位键推导出的 $O(d_k d_v)$ 容量规律吗？我们在**多查询联想召回**（Arora et al., 2024）上检验：

- **序列格式：** 先给出 $n$ 对键值（从 $128$ 个可能的键中取出的互不相同的键词元，每个后跟一个取自 $4$ 个类别的值词元），然后是填充词元，最后把全部 $n$ 个键以随机排列再次作为查询给出。

@!matrix-state-associative-recall-1
:::

::: {.slide title="在参数量不变的前提下改变状态元素数"}
[实验设计与结果]{.kicker}

我们固定一个宽度 $d = 32$ 的两块 `SeqLM`（约 $37{,}000$ 个参数），并把宽度划分为 $h \in \{8, 4, 2\}$ 个头，每个头的维度 $d_h = 32/h \in \{4, 8, 16\}$。每个头持有一个 $d_h \times d_h$ 矩阵，因此每层的状态元素总数为 $h \cdot d_h^2 \in \{128, 256, 512\}$，而**参数量几乎相同**：

@!matrix-state-associative-recall-4
:::

::: {.slide title="训练后的 GLA 遵守矩阵容量规律——直到出现改写"}
[解读召回结果与下一步]{.kicker}

多查询召回曲线印证了理论扩展规律，并暴露出一个仍然存在的缺陷：

- **容量随状态元素数 $h \cdot d_h^2$ 扩展：** $4$ 对时，三种头配置的准确率都达到 $\ge 98\%$。$64$ 对时，把状态元素数从 $128$（$8 \times 4^2$）翻倍到 $256$（$4 \times 8^2$），召回率从 $\sim 0.50$ 升到 $\sim 0.75$——在不增加任何可训练参数的情况下，把给定精度下可召回的键值对数量大约翻倍。
- **加性写入的覆写缺陷：** 由于 $\mathbf{S}_t = a_t \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top$ 只是*加*上外积，把已有的键 $\mathbf{k}$ 绑定到新值 $\mathbf{v}^{\text{new}}$ 会返回新旧值的叠加。教会矩阵状态**先读后写**，正是 §{sec_deltanet} 的目标。
:::

::: {.slide title="概念自测：容量、分块内存与对偶"}
[检验你的理解]{.kicker}

请解答以下三个问题：

1. 在宽度 $d = 256$ 时，比较 8 头的 `GatedLinearAttention` 层（$d_h = 32$）与 4 头层（$d_h = 64$）的每层状态元素数。哪个能存下更多键值对，多几倍？
2. 对 $T = 4{,}096$、$d_k = d_v = 64$ 的单个头，在 `float32`（$4$ 字节）下，完整的 $T \times T$ 对偶掩码 $\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top$ 占用多少内存？与块大小 $m = 64$ 的分块求值相比又如何？
3. 在恒定衰减 $a = 0.95$ 下，保留的有效历史键值对数 $1/(1 - a)$ 是多少？$d_k = 64$ 时的最大期望平方干扰 $1/((1 - a^2)d_k)$ 又是多少？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. $8$ 个 $32 \times 32$ 的头持有 $8 \times 1{,}024 = \mathbf{8{,}192\text{ entries}}$；$4$ 个 $64 \times 64$ 的头持有 $4 \times 4{,}096 = \mathbf{16{,}384\text{ entries}}$——在 $W_{qkv}$ 参数量完全相同的情况下，**状态元素数翻倍、键值对容量约为 $\sim 2\times$**。
2. 完整对偶矩阵：$4{,}096^2 \times 4\text{ B} = \mathbf{64\text{ MB}}$；分块（$64$ 个 $64 \times 64$ 掩码块 + $64$ 个 $64 \times 64$ 的块状态）：$2 \times 64 \times 64^2 \times 4\text{ B} = \mathbf{2\text{ MB}}$（小 $32\times$，且随 $T$ 线性扩展）。
3. 有效窗口：$1/(1 - 0.95) = \mathbf{20\text{ pairs}}$；稳态干扰上界：$1 / ((1 - 0.95^2) \times 64) \approx 1 / (0.0975 \times 64) \approx \mathbf{0.16}$。
:::
:::

::: {.slide title="小结：矩阵值状态递推与线性注意力"}
[要点回顾]{.kicker}

| 性质 / 机制 | 数学形式 | 扩展性与建模作用 |
| :--- | :--- | :--- |
| **外积记忆** | $\mathbf{S}_t = \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top \in \mathbb{R}^{d_v \times d_k}$，$\mathbf{y}_t = \mathbf{S}_t \mathbf{q}_t$ | 等价于因果线性注意力 $\sum_{s \le t} (\mathbf{k}_s^\top \mathbf{q}_t)\mathbf{v}_s$ |
| **随机键干扰** | $\mathbb{E}\|\mathbf{S}\mathbf{k}_j - \mathbf{v}_j\|^2 = (n - 1)/d_k$ | 各向同性的误差以方差 $(n-1)/(d_k d_v)$ 投影到码本上 |
| **召回容量扩展** | 每个头 $n_{\max} \propto d_k d_v$（每层 $d^2 / h$） | 参数量相同时，头更少更宽可按比例存下更多键值对 |
| **状态空间对偶（SSD）** | $\mathbf{Y} = (\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top)\mathbf{V}$，$L_{ts} = \prod_{r=s+1}^t a_r$ | 统一了带衰减的矩阵递推与掩码线性注意力 |
| **分块训练** | 长度为 $m$ 的对角 GEMM + $(T/m)$ 步扫描 | 利用秩一的非对角衰减块换取 $O(T)$ 内存与 Tensor Core 速度 |
:::

