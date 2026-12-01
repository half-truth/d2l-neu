# 自注意力与多头
:label:`sec_multihead-attention`

在 :numref:`sec_attention-scoring-functions` 的例子中，查询来自一个序列，而键和值来自另一个序列。解码器语言模型只有一个序列：为了给每个词元提供上下文，查询、键和值都必须由该序列自身导出。

考虑句子 *"Alice gave Bob the book"*。理解 *gave* 需要确定施动者（*Alice*）、接受者（*Bob*）和宾语（*book*）。在*自注意力*
:cite:`Cheng.Dong.Lapata.2016,Lin.Feng.Santos.ea.2017,Vaswani.Shazeer.Parmar.ea.2017`中，
每个词元将其表示投影为一个查询、一个键和一个值，从而使 *gave* 可以查询句子中的其他词元并聚合它们的值。

然而，单次注意力查找每个查询只产生*一个*概率分布，并返回一个混合向量。一个词元如何在避免把所有参数坍缩为一个平均值的情况下检索出多个不同的参数？我们先在五词句子上追踪单个自注意力头的轨迹，然后证明一个信息论下界，说明为什么一个头无法恢复两个相互独立的值，最后构造*多头注意力*和*分组查询注意力*（GQA）。

```{.python .input #multihead-attention-multi-head-and-cross-attention}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #multihead-attention-multi-head-and-cross-attention}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 自注意力

在自注意力中，每个词元表示 $\mathbf{x}_i \in \mathbb{R}^d$
（$\mathbf{X} \in \mathbb{R}^{n \times d}$ 的第 $i$ 行）通过可学习的线性投影
$\mathbf{W}_q, \mathbf{W}_k \in \mathbb{R}^{d \times d_h}$ 和
$\mathbf{W}_v \in \mathbb{R}^{d \times d_v}$ 扮演三个不同的角色：*查询*
$\mathbf{x}_i\mathbf{W}_q$ 指明该词元寻求什么，*键*
$\mathbf{x}_i\mathbf{W}_k$ 指明它向其他查询提供什么，*值*
$\mathbf{x}_i\mathbf{W}_v$ 指明被选中时返回的内容。应用缩放点积注意力即得到宽度为 $d_h$ 的一个注意力*头*：

$$
\mathrm{softmax}\left(\frac{(\mathbf{X}\mathbf{W}_q)(\mathbf{X}\mathbf{W}_k)^\top}{\sqrt{d_h}}\right)\mathbf{X}\mathbf{W}_v \in \mathbb{R}^{n \times d_v}.
$$
:eqlabel:`eq_self-attention`

### 单个头在一个句子上

为了具体追踪 :eqref:`eq_self-attention`，用 9 维向量表示 *"Alice gave Bob the book"* 中的每个词元：将 4 维独热语法角色（person／action／thing／function word）与 5 维独热词元标识拼接而成。令 $\mathbf{W}_q$ 和 $\mathbf{W}_k$ 只读取 4 维角色部分并映射到 $d_h = 2$ 维，而 $\mathbf{W}_v$ 提取 5 维词元标识：

| 角色 | 查询 | 键 |
|:--|:--|:--|
| person（Alice、Bob） | $(1, -1)$ | $(1, 1)$ |
| action（*gave*） | $(1, 1)$ | $(1, -1)$ |
| thing（book） | $(1, -1)$ | $(1, 1)$ |
| function word（"the"） | $(0, 0)$ | $(0, 0)$ |

```{.python .input #multihead-attention-self-attention}
%%tab pytorch, jax
tokens = ['Alice', 'gave', 'Bob', 'the', 'book']
# Role of each token: person, action, thing, function word
roles = d2l.tensor([[1.0, 0, 0, 0], [0, 1, 0, 0], [1, 0, 0, 0],
                    [0, 0, 0, 1], [0, 0, 1, 0]])
X = d2l.concat((roles, d2l.eye(5)), 1)  # (5, 9): the role, then the word
# Queries and keys read the role part (rows: person, action, thing,
# function word), values the word part
W_q = d2l.concat((d2l.tensor([[1.0, -1], [1, 1], [1, -1], [0, 0]]),
                  d2l.zeros((5, 2))))
W_k = d2l.concat((d2l.tensor([[1.0, 1], [1, -1], [1, 1], [0, 0]]),
                  d2l.zeros((5, 2))))
W_v = d2l.concat((d2l.zeros((4, 5)), d2l.eye(5)))
Q, K, V = X @ W_q, X @ W_k, X @ W_v  # (5, 2), (5, 2), (5, 5)
```

对于 *gave*，其查询 $(1, 1)$ 与每个名词的键 $(1, 1)$ 的点积为 $2$，与 *gave* 和 *"the"* 的点积为 $0$。除以 $\sqrt{2}$ 后，每个名词得到缩放分数 $1.41$，其余为 $0$；softmax 将每个名词的权重变成 $e^{1.41}/(3e^{1.41} + 2) \approx 0.29$，而 *gave* 和 *"the"* 的权重为 $0.07$（:numref:`fig_self-attention`）。

![对 "Alice gave Bob the book" 做单个自注意力头的示意图，使用上面代码中手工设定的映射（$d_h = 2$）。每个词元发出一个查询、一个键和一个值。*gave* 的查询 $(1, 1)$ 通过 $\mathbf{q} \cdot \mathbf{k}/\sqrt{2}$ 对所有键打分；softmax 把分数 $1.41$ 和 $0$ 变为权重 $0.29$ 和 $0.07$；*gave* 的输出是值的加权和，这些值标注了五个词元。](../img/mdl-attention-self-attention.svg)
:label:`fig_self-attention`

```{.python .input #multihead-attention-self-attention-1}
%%tab pytorch, jax
attention = d2l.DotProductAttention()
Y = attention(Q[None], K[None], V[None])  # A minibatch of one sentence
weights = attention.attention_weights[0]
scores = Q[1] @ K.T / math.sqrt(Q.shape[-1])  # Scaled by sqrt(d_h)
print('scores of gave: ', np.asarray(scores).round(2))
print('weights of gave:', np.asarray(weights[1]).round(2))
print('weights of the: ', np.asarray(weights[3]).round(2))
print('output of gave: ', np.asarray(Y[0, 1]).round(2))
attention(Q[None], K[None], V[None], d2l.causal_mask(5))
print('causal weights of gave:',
      np.asarray(attention.attention_weights[0, 1]).round(2))
d2l.show_heatmaps(weights[None, None], xlabel='keys', ylabel='queries',
                  figsize=(3.2, 3.2), cmap='Blues',
                  xticklabels=tokens, yticklabels=tokens)
```

反过来，每个名词的查询 $(1, -1)$ 在 *gave* 上得到 $1.41$（权重 $0.51$），在其他地方为 $0$，而 *"the"* 的查询为零，于是均匀地关注所有词元（五个词元各为 $0.20$）。应用因果掩码把 *gave* 的关注范围限制为 *Alice* 和它自身，并把它们的分数 $(1.41, 0)$ 重新归一化为 $(0.80, 0.20)$。

### 为查询和键设置不同的投影矩阵

为什么要使用分开的矩阵 $\mathbf{W}_q$ 和 $\mathbf{W}_k$？如果单一投影 $\mathbf{u}_i = \mathbf{x}_i\mathbf{W}$ 同时充当查询和键，那么分数矩阵 $s_{ij} = \mathbf{u}_i^\top \mathbf{u}_j / \sqrt{d_h}$ 将是对称且半正定的，由 Cauchy--Schwarz 不等式满足 $s_{ij} \le \sqrt{s_{ii}\, s_{jj}} \le \max(s_{ii}, s_{jj})$。于是有两点不可能实现。动词不可能比名词更强烈地寻找名词，因为 $s_{ij} = s_{ji}$。两个词元也不可能各自给对方打出高于给自己的分数：只有当名词的范数更大时，动词才会偏好名词而不是自己，而那样一来名词又会偏好自己而不是动词。分立的查询、键和值投影把*谁在查找*、*谁被找到*以及*传递什么内容*解耦。

## 单头的局限
:label:`subsec_one-mixture-bottleneck`

在我们的五词句子中，*gave* 把 *Alice*、*Bob* 和 *book* 混合成了一个单一的加权平均。为了量化每个查询只有一个注意力分布这一瓶颈，考虑*双重拷贝任务*：两个源位置持有相互独立的标准高斯值向量 $\mathbf{v}_1, \mathbf{v}_2 \in \mathbb{R}^{d_v}$，且它们的键只依赖位置；一个查询必须通过线性读出输出它们的拼接结果 $\mathbf{t} = [\mathbf{v}_1; \mathbf{v}_2] \in \mathbb{R}^{2d_v}$。

由于键只依赖位置，单个头分配固定的 softmax 权重 $(\alpha_1, \alpha_2)$ 且 $\alpha_1 + \alpha_2 = 1$，并把单一混合 $\mathbf{m} = \alpha_1 \mathbf{v}_1 + \alpha_2 \mathbf{v}_2 \in \mathbb{R}^{d_v}$ 传给线性读出。

**命题。** 对于一个具有两个固定位置键、相互独立的标准高斯值 $\mathbf{v}_1, \mathbf{v}_2 \in \mathbb{R}^{d_v}$ 和线性读出的注意力头，在双重拷贝任务上，任何 softmax 权重对 $(\alpha_1, \alpha_2)$ 所能达到的最小相对平方误差都是 $1/2$。

**证明。** 给定 $\mathbf{m} = \alpha_1 \mathbf{v}_1 + \alpha_2 \mathbf{v}_2$，$\mathbf{v}_1$ 的最小均方误差估计是条件期望 $\mathbb{E}[\mathbf{v}_1 \mid \mathbf{m}] = \tfrac{\alpha_1}{\alpha_1^2 + \alpha_2^2}\, \mathbf{m}$，它对 $\mathbf{m}$ 是线性的，且每个坐标留下残差方差 $1 - \tfrac{\alpha_1^2}{\alpha_1^2 + \alpha_2^2} = \tfrac{\alpha_2^2}{\alpha_1^2 + \alpha_2^2}$。由对称性，估计 $\mathbf{v}_2$ 每个坐标留下残差方差 $\tfrac{\alpha_1^2}{\alpha_1^2 + \alpha_2^2}$。两者之和在每个坐标上为 $1$，而总目标方差每个坐标是 $2$，因此相对平方误差为 $1/2$，与 $(\alpha_1, \alpha_2)$ 无关。$\blacksquare$

解决双重拷贝任务需要两个要素：(1) 至少两个在键上*线性无关的权重*，以及 (2) 足够的*输出维度*（空间）来容纳全部 $2d_v$ 个检索到的坐标（练习 :exref:`ex_multihead-what-the-bound-counts`）。我们验证单头的 $\sqrt{1/2} \approx 0.707$ 均方根相对误差下界，并说明两个具有不同权重（即使是软的，如 $(0.88, 0.12)$ 和 $(0.12, 0.88)$）的头能让线性读出以浮点精度反解 $2 \times 2$ 混合矩阵（:numref:`fig_one-head-averages`）。

```{.python .input #multihead-attention-one-head-must-average-1}
%%tab pytorch
N, d_v = 10000, 8
V1, V2 = torch.randn(N, d_v), torch.randn(N, d_v)
target = torch.cat([V1, V2], dim=1)

def readout_error(M, target):
    """Best linear readout of target from M, relative error."""
    W = torch.linalg.lstsq(M, target).solution
    return ((M @ W - target).norm() / target.norm()).item()

M = 0.7 * V1 + 0.3 * V2
print(f'one head, weights (0.70, 0.30): relative error '
      f'{readout_error(M, target):.3f}; sqrt(1/2) = {0.5 ** 0.5:.3f}')
for a in (1.0, 0.88):
    M2 = torch.cat([a * V1 + (1 - a) * V2, (1 - a) * V1 + a * V2], dim=1)
    print(f'two heads, weights ({a:.2f}, {1 - a:.2f}) and '
          f'({1 - a:.2f}, {a:.2f}): '
          f'relative error {readout_error(M2, target):.1e}')
```

```{.python .input #multihead-attention-one-head-must-average-1}
%%tab jax
N, d_v = 10000, 8
key1, key2 = jax.random.split(d2l.get_key())
V1, V2 = jax.random.normal(key1, (N, d_v)), jax.random.normal(key2, (N, d_v))
target = jnp.concatenate([V1, V2], axis=1)

def readout_error(M, target):
    """Best linear readout of target from M, relative error."""
    # Full fp32 products: TF32, the default on recent NVIDIA cards, would
    # stop the two-head errors near 1e-4
    with jax.default_matmul_precision('highest'):
        W = jnp.linalg.lstsq(M, target)[0]
        err = jnp.linalg.norm(M @ W - target) / jnp.linalg.norm(target)
    return float(err)

M = 0.7 * V1 + 0.3 * V2
print(f'one head, weights (0.70, 0.30): relative error '
      f'{readout_error(M, target):.3f}; sqrt(1/2) = {0.5 ** 0.5:.3f}')
for a in (1.0, 0.88):
    M2 = jnp.concatenate([a * V1 + (1 - a) * V2, (1 - a) * V1 + a * V2],
                         axis=1)
    print(f'two heads, weights ({a:.2f}, {1 - a:.2f}) and '
          f'({1 - a:.2f}, {a:.2f}): '
          f'relative error {readout_error(M2, target):.1e}')
```

![每个查询一个权重还是两个。单个头用单一 softmax 权重服务双重拷贝任务，因此其输出混合了这两个待取回的值。两个具有不同权重的头提供两个混合向量，线性读出从中恢复出两个值。](../img/mdl-attention-one-head-averages.svg)
:label:`fig_one-head-averages`

## 多头注意力

### 投影头

*多头注意力* :cite:`Vaswani.Shazeer.Parmar.ea.2017` 并行运行 $H$ 个相互独立的注意力头，每个头都有自己的查询、键和值投影 $\mathbf{W}_i^{(q)}, \mathbf{W}_i^{(k)}, \mathbf{W}_i^{(v)} \in \mathbb{R}^{d \times d_h}$：

$$
\mathbf{Z}_i = \mathrm{softmax}\left(\frac{(\mathbf{X}\mathbf{W}_i^{(q)})(\mathbf{X}\mathbf{W}_i^{(k)})^\top}{\sqrt{d_h}}\right)\mathbf{X}\mathbf{W}_i^{(v)} \in \mathbb{R}^{n \times d_h}, \qquad i = 1, \ldots, H,
$$
:eqlabel:`eq_multihead-head`

并在应用最终线性投影 $\mathbf{W}_o \in \mathbb{R}^{H d_h \times d}$ 之前拼接它们的输出（:numref:`fig_multi-head-attention`）：

$$
[\mathbf{Z}_1, \ldots, \mathbf{Z}_H]\, \mathbf{W}_o \in \mathbb{R}^{n \times d}.
$$
:eqlabel:`eq_multihead-output`

![多头注意力。每个头读取相同的查询、键和值，把它们投影到自己独有的子空间并在那里计算注意力；各头的输出被拼接后由单一输出投影重新组合。](../img/mdl-attention-multi-head.svg)
:label:`fig_multi-head-attention`

### 参数量与 FLOP 计数

把头宽设为 $d_h = d/H$ 可使所有头的总维度保持为 $H d_h = d$。并排堆叠时，$H$ 个查询投影构成一个 $d \times d$ 矩阵，键、值和输出投影也是如此。把一次乘加计为 $2$ FLOP，$n$ 个词元上的多头自注意力层需要

$$
\underbrace{8nd^2}_{\textrm{projections}} \;+\; \underbrace{4n^2 d}_{\textrm{scores and mixing}} \quad \textrm{FLOPs,} \qquad 4d^2 \ \textrm{parameters.}
$$
:eqlabel:`eq_multihead-flops`

对 GPT-2 small 的一层（$d = 768$，$n = 1{,}024$），这相当于投影 $4.8$ GFLOP、分数与值混合 $3.2$ GFLOP，以及 $2.4 \times 10^6$ 个参数。值得注意的是，参数量和主要 FLOP 数都不依赖于头的数量 $H$：把 $d$ 拆成 $H$ 个头会使每个头的内积缩小 $1/H$，同时运行 $H$ 个头（只有 $O(Hn^2)$ 的 softmax 开销随 $H$ 增长）。反过来，$d_h$ 不能任意小：在 $d_h = 1$ 时，标量分数 $q k_j$ 对 $k_j$ 单调，因此查询只能聚焦在极端键上（练习 :exref:`ex_multihead-narrow-heads`）。实践中，$d_h \in \{64, 128\}$ 是标准取值。

### 与卷积和循环的比较

:numref:`fig_cnn-rnn-self-attention` 和 :numref:`tab_cnn-rnn-attn` 比较了作为 $n$ 个宽度为 $d$ 的词元上序列到序列层的 1D 卷积（:numref:`chap_cnn`）、循环（:numref:`sec_rnn`）和自注意力。

![五个词元的序列层连接。高亮边显示了输入如何在一层内到达第三个输出：核大小为 $k = 3$ 的卷积能看到其邻居，循环沿链逐步传递信息，而自注意力直接连接每个位置。每个面板下方标出了远处词元之间的路径长度以及输出是否并行计算。](../img/mdl-attention-cnn-rnn-self-attention.svg)
:label:`fig_cnn-rnn-self-attention`

:把 $n$ 个维度为 $d$ 的词元映射为 $n$ 个维度为 $d$ 的词元的每层开销。
:label:`tab_cnn-rnn-attn`

| 层类型 | 复杂度 | 顺序操作 | 最大路径长度 |
|:--|:--|:--|:--|
| 卷积（核 $k$） | $O(knd^2)$ | $O(1)$ | $O(n/k)$ |
| 循环 | $O(nd^2)$ | $O(n)$ | $O(n)$ |
| 自注意力 | $O(nd^2+n^2d)$ | $O(1)$ | $O(1)$ |

自注意力把 $O(1)$ 个顺序步骤（完全的训练并行度）与任意两个词元之间 $O(1)$ 的最大路径长度结合起来，消除了 $O(n)$ 步的循环梯度链（:numref:`sec_bptt`）。代价是二次的 $4n^2 d$ 分数与混合项，一旦 $n > 2d$（GPT-2 small 中即 $n > 1{,}536$）它就超过 $8nd^2$ 的投影开销。

### 实现

在 `MultiHeadAttention` 中，单一线性层一次性计算全部 $H$ 个头的投影，`split_heads` 把 `(batch, length, H * d_h)` 重塑为 `(batch, H, length, d_h)`，从而让 `DotProductAttention` 在一次批量操作中执行所有头（:numref:`fig_head-split`）。按现代 transformer 惯例，投影默认不加偏置（`bias=False`）。参数 `num_kv_heads` 支持键—值头共享（:numref:`subsec_kv-head-sharing`）。

```{.python .input #multihead-attention-linear-init}
%%tab jax
class Linear(nnx.Linear):  #@save
    """nnx.Linear with weights and biases drawn from U(-a, a), where
    a = 1/sqrt(in_features)."""
    def __init__(self, in_features, out_features, *, use_bias=True, rngs,
                 **kwargs):
        a = in_features ** -0.5
        init = lambda key, shape, dtype=jnp.float32: jax.random.uniform(
            key, shape, dtype, -a, a)
        super().__init__(in_features, out_features, use_bias=use_bias,
                         kernel_init=init, bias_init=init, rngs=rngs,
                         **kwargs)
```

```{.python .input #multihead-attention-implementation-1}
%%tab pytorch
class MultiHeadAttention(nn.Module):  #@save
    """Multi-head attention with heads as an explicit axis; num_kv_heads <
    num_heads shares each key-value head across a group of query heads."""
    def __init__(self, num_hiddens, num_heads, dropout=0.0, bias=False,
                 num_kv_heads=None):
        super().__init__()
        assert num_hiddens % num_heads == 0, 'heads must divide num_hiddens'
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads or num_heads
        assert num_heads % self.num_kv_heads == 0
        kv_hiddens = self.num_kv_heads * (num_hiddens // num_heads)
        self.attention = d2l.DotProductAttention(dropout)
        self.W_q = nn.Linear(num_hiddens, num_hiddens, bias=bias)
        self.W_k = nn.Linear(num_hiddens, kv_hiddens, bias=bias)
        self.W_v = nn.Linear(num_hiddens, kv_hiddens, bias=bias)
        self.W_o = nn.Linear(num_hiddens, num_hiddens, bias=bias)

    def forward(self, queries, keys, values, mask=None):
        # queries: (batch, no. of queries, num_hiddens); keys and values:
        # (batch, no. of key-value pairs, num_hiddens). mask: boolean,
        # broadcastable to (batch, no. of queries, no. of keys), shared by
        # all heads, or to (batch, num_heads, no. of queries, no. of keys)
        q = self.split_heads(self.W_q(queries), self.num_heads)
        k = self.split_heads(self.W_k(keys), self.num_kv_heads)
        v = self.split_heads(self.W_v(values), self.num_kv_heads)
        group = self.num_heads // self.num_kv_heads
        k, v = k.repeat_interleave(group, 1), v.repeat_interleave(group, 1)
        if mask is not None and mask.dim() == 3:
            mask = mask[:, None]           # The same mask for every head
        # Shape of Y: (batch, num_heads, no. of queries, head width)
        Y = self.attention(q, k, v, mask)
        return self.W_o(self.merge_heads(Y))

    @property
    def attention_weights(self):
        """Weights of the last call: (batch, num_heads, queries, keys)."""
        return self.attention.attention_weights
```

```{.python .input #multihead-attention-implementation-1}
%%tab jax
class MultiHeadAttention(nnx.Module):  #@save
    """Multi-head attention with heads as an explicit axis; num_kv_heads <
    num_heads shares each key-value head across a group of query heads."""
    def __init__(self, num_hiddens, num_heads, dropout=0.0, bias=False,
                 num_kv_heads=None, *, rngs):
        assert num_hiddens % num_heads == 0, 'heads must divide num_hiddens'
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads or num_heads
        assert num_heads % self.num_kv_heads == 0
        kv_hiddens = self.num_kv_heads * (num_hiddens // num_heads)
        self.attention = d2l.DotProductAttention(dropout, rngs=rngs)
        self.W_q = Linear(num_hiddens, num_hiddens, use_bias=bias, rngs=rngs)
        self.W_k = Linear(num_hiddens, kv_hiddens, use_bias=bias, rngs=rngs)
        self.W_v = Linear(num_hiddens, kv_hiddens, use_bias=bias, rngs=rngs)
        self.W_o = Linear(num_hiddens, num_hiddens, use_bias=bias, rngs=rngs)

    def __call__(self, queries, keys, values, mask=None):
        # queries: (batch, no. of queries, num_hiddens); keys and values:
        # (batch, no. of key-value pairs, num_hiddens). mask: boolean,
        # broadcastable to (batch, no. of queries, no. of keys), shared by
        # all heads, or to (batch, num_heads, no. of queries, no. of keys)
        q = self.split_heads(self.W_q(queries), self.num_heads)
        k = self.split_heads(self.W_k(keys), self.num_kv_heads)
        v = self.split_heads(self.W_v(values), self.num_kv_heads)
        group = self.num_heads // self.num_kv_heads
        k, v = jnp.repeat(k, group, axis=1), jnp.repeat(v, group, axis=1)
        if mask is not None and mask.ndim == 3:
            mask = mask[:, None]           # The same mask for every head
        # Shape of Y: (batch, num_heads, no. of queries, head width)
        Y = self.attention(q, k, v, mask)
        return self.W_o(self.merge_heads(Y))

    @property
    def attention_weights(self):
        """Weights of the last call: (batch, num_heads, queries, keys)."""
        return self.attention.attention_weights
```

![头是单一投影的切片。$n$ 个词元的投影查询被切成 $H$ 个宽度为 $d_h = d/H$ 的列切片，构成独立的头轴；每个头各自计算注意力，各头的输出并排放回输出投影 $\mathbf{W}_o$ 之前。键和值以同样的方式切分。](../img/mdl-attention-head-split.svg)
:label:`fig_head-split`

两个重塑与转置辅助函数 `split_heads` 和 `merge_heads`（:numref:`fig_head-split`）在注意力之前把最后一维 $H d_h$ 折叠成显式的头轴 `(batch, num_heads, length, width)`，并在之后重新拼接 $H$ 个头的输出：

```{.python .input #multihead-attention-implementation-2}
%%tab pytorch
@d2l.add_to_class(MultiHeadAttention)  #@save
def split_heads(self, X, num_heads):
    """(batch, length, num_heads * width) -> (batch, num_heads, length,
    width)."""
    return X.reshape(X.shape[0], X.shape[1], num_heads, -1).transpose(1, 2)

@d2l.add_to_class(MultiHeadAttention)  #@save
def merge_heads(self, X):
    """Reverse split_heads: (batch, num_heads, length, width) -> (batch,
    length, num_heads * width)."""
    return X.transpose(1, 2).reshape(X.shape[0], X.shape[2], -1)
```

```{.python .input #multihead-attention-implementation-2}
%%tab jax
@d2l.add_to_class(MultiHeadAttention)  #@save
def split_heads(self, X, num_heads):
    """(batch, length, num_heads * width) -> (batch, num_heads, length,
    width)."""
    return X.reshape(X.shape[0], X.shape[1], num_heads, -1).swapaxes(1, 2)

@d2l.add_to_class(MultiHeadAttention)  #@save
def merge_heads(self, X):
    """Reverse split_heads: (batch, num_heads, length, width) -> (batch,
    length, num_heads * width)."""
    return X.swapaxes(1, 2).reshape(X.shape[0], X.shape[2], -1)
```

### 在双重拷贝任务上学习到的头
:label:`subsec_copy-both-learned`

现在我们在双重拷贝任务上测试宽度为 $d = 16$ 的 `MultiHeadAttention`
（$d_v = 8$，用零填充到宽度 $16$；键为 $\mathbf{e}_1, \mathbf{e}_2$，查询为 $\mathbf{e}_3$）。

```{.python .input #multihead-attention-learned-heads-on-the-copy-both-task-1}
%%tab pytorch
def copy_both_data(n, d=16, d_v=8):
    """One query, two position-only keys, values of width d_v padded to d."""
    V = torch.randn(n, 2, d_v)
    keys = torch.eye(d)[:2].expand(n, 2, d)    # e_1, e_2 mark the positions
    query = torch.eye(d)[2].expand(n, 1, d)    # e_3 asks for both values
    values = F.pad(V, (0, d - d_v))
    return query, keys, values, V.reshape(n, 1, 2 * d_v)

def train_copy_both(num_heads, num_kv_heads=None, num_steps=2000):
    model = MultiHeadAttention(16, num_heads, num_kv_heads=num_kv_heads)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(num_steps):
        query, keys, values, target = copy_both_data(256)
        loss = ((model(query, keys, values) - target) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model

def evaluate_copy_both(model, n=10000):
    """Relative error on fresh examples; each head's weight on v_1."""
    query, keys, values, target = copy_both_data(n)
    with torch.inference_mode():
        err = (model(query, keys, values) - target).norm() / target.norm()
    return err.item(), model.attention_weights[0, :, 0, 0].tolist()
```

```{.python .input #multihead-attention-learned-heads-on-the-copy-both-task-1}
%%tab jax
def copy_both_data(key, n, d=16, d_v=8):
    """One query, two position-only keys, values of width d_v padded to d."""
    V = jax.random.normal(key, (n, 2, d_v))
    keys = jnp.broadcast_to(jnp.eye(d)[:2], (n, 2, d))  # e_1, e_2: positions
    query = jnp.broadcast_to(jnp.eye(d)[2], (n, 1, d))  # e_3 asks for both
    values = jnp.pad(V, ((0, 0), (0, 0), (0, d - d_v)))
    return query, keys, values, V.reshape(n, 1, 2 * d_v)

@nnx.jit
def copy_both_step(model, optimizer, key):
    query, keys, values, target = copy_both_data(key, 256)
    loss = lambda model: ((model(query, keys, values) - target) ** 2).mean()
    optimizer.update(model, nnx.grad(loss)(model))

def train_copy_both(num_heads, num_kv_heads=None, num_steps=2000):
    model = MultiHeadAttention(16, num_heads, num_kv_heads=num_kv_heads,
                               rngs=nnx.Rngs(d2l.get_key()))
    optimizer = nnx.Optimizer(model, optax.adam(1e-2), wrt=nnx.Param)
    # Full fp32 products: TF32, the default on recent NVIDIA cards, would
    # stop the error of a solved task near 1e-3 instead of fp32 rounding
    with jax.default_matmul_precision('highest'):
        for key in jax.random.split(d2l.get_key(), num_steps):
            copy_both_step(model, optimizer, key)
    return model

def evaluate_copy_both(model, n=10000):
    """Relative error on fresh examples; each head's weight on v_1."""
    query, keys, values, target = copy_both_data(d2l.get_key(), n)
    with jax.default_matmul_precision('highest'):
        Y = model(query, keys, values)
    err = jnp.linalg.norm(Y - target) / jnp.linalg.norm(target)
    return float(err), model.attention_weights[0, :, 0, 0].tolist()
```

在每个头数 $H \in \{1, 2, 4\}$ 上各训练两个种子（所有模型共享相同的总宽度 $d = 16$ 和参数量 $1{,}024$），比较它们的相对重构误差以及每个头对第一个值向量 $\mathbf{v}_1$ 赋予的注意力权重 $\alpha_1$：

```{.python .input #multihead-attention-learned-heads-on-the-copy-both-task-2}
%%tab pytorch, jax
print('H  run  parameters  error    weight on v_1, per head')
for num_heads in (1, 2, 4):
    for run in (1, 2):
        model = train_copy_both(num_heads)
        err, alpha_1 = evaluate_copy_both(model)
        print(f'{num_heads}  {run:3d}  {d2l.num_params(model):10d}  '
              f'{err:<#8.2g} ' + ' '.join(f'{a:.2f}' for a in alpha_1))
```

所有配置都有 $4 \times 16^2 = 1{,}024$ 个参数。正如命题所预测，$H = 1$ 在 $\sqrt{1/2} \approx 0.71$ 的下界处停滞，而 $H \in \{2, 4\}$ 自动学出不同的头权重，并把误差降到 $\sim 10^{-7}$。

### 共享的键和值
:label:`subsec_kv-head-sharing`

在自回归生成过程中，过往的键和值被缓存在内存中，使每个新词元无需重算它们的投影即可关注所有先前位置（:numref:`sec_kv-cache`）。*分组查询注意力*（GQA）
:cite:`Ainslie.Lee-Thorp.Jong.ea.2023` 通过让每个键—值头被 $H / H_\textrm{kv}$ 个查询头共享，把该缓存压缩 $H / H_\textrm{kv}$ 倍；令 $H_\textrm{kv} = 1$ 即得到*多查询注意力*（MQA） :cite:`Shazeer.2019`。

在双重拷贝任务上，共享的值头每个值最多覆盖 $H_\textrm{kv} d_h$ 个坐标，因此要恢复一个 $d_v$ 维的值需要 $H_\textrm{kv} d_h \ge d_v$（练习 :exref:`ex_multihead-sharing-keys-and-values`）。当 $d = 16$、$d_v = 8$ 时，布局 $(H, H_\textrm{kv}) = (2, 1)$ 和 $(4, 2)$ 有 $H_\textrm{kv} d_h = 8$，能以 fp32 精度解决任务；而 $(4, 1)$ 有 $H_\textrm{kv} d_h = 4$，尽管其四个查询头学出了不同的权重，仍回到 $0.71$ 的瓶颈：

```{.python .input #multihead-attention-sharing-keys-and-values}
%%tab pytorch, jax
print('H  H_kv  run  parameters  error    weight on v_1, per head')
for num_heads, num_kv_heads in ((2, 1), (4, 2), (4, 1)):
    for run in (1, 2):
        model = train_copy_both(num_heads, num_kv_heads)
        err, alpha_1 = evaluate_copy_both(model)
        print(f'{num_heads}  {num_kv_heads:4d}  {run:3d}  '
              f'{d2l.num_params(model):10d}  {err:<#8.2g} '
              + ' '.join(f'{a:.2f}' for a in alpha_1))
```

## 交叉注意力

自注意力把同一个序列 $\mathbf{X}$ 同时作为查询、键和值传入（`attention(X, X, X)`），而*交叉注意力*从目标序列 $\mathbf{A}$ 取查询、从源序列 $\mathbf{B}$ 取键和值（`attention(A, B, B)`），从而为 $\mathbf{A}$ 的每个词元产生一行输出。编码器—解码器 transformer 在翻译时利用交叉注意力读取编码后的源句子，多模态模型则用它让文本词元查询视觉特征 :cite:`alayrac2022flamingo`。

即便有多个头，自注意力仍对词序视而不见：在 *"Alice gave Bob the book"* 中交换 *Alice* 和 *Bob*，*gave* 处的输出不变。注入序列顺序是 :numref:`sec_positional-information` 的主题。

## 总结

自注意力把序列中每个词元投影为一个查询、一个键和一个值，以 $O(nd^2 + n^2d)$ 的 FLOP 在 $O(1)$ 个顺序步骤和 $O(1)$ 路径长度内连接所有位置对。由于单个头对每个查询只能形成一个凸混合，当任务要求同时检索两个相互独立的值时，任何单个头都会承受至少 $1/2$ 的相对平方误差。多头注意力通过并行运行 $H$ 个宽度为 $d_h = d/H$ 的子空间头并通过 $\mathbf{W}_o$ 组合它们的输出来突破这一瓶颈，参数量与 FLOP 数分别为 $4d^2$ 和 $8nd^2 + 4n^2d$，均与 $H$ 无关。分组查询和多查询注意力在查询组之间共享 $H_\textrm{kv} < H$ 个键—值头，把生成缓存按 $H/H_\textrm{kv}$ 缩小，只要共享的值宽 $H_\textrm{kv} d_h$ 能容纳被检索的特征，就保持检索能力。

## 练习

1. [code] **窄头。** 当 $d_h = d/H$ 时，:eqref:`eq_multihead-flops` 的主要计数不依赖于 $H$，因此头的数量看似直到 $H = d$ 都是免费的。考虑一个没有掩码、对键 $\mathbf{k}_1, \ldots, \mathbf{k}_m \in \mathbb{R}^{d_h}$ 计算分数 $\mathbf{q}^\top \mathbf{k}_j / \sqrt{d_h}$ 的头。当查询被一个无界增长的因子缩放时其权重集中在 $\mathbf{k}_j$ 上，就称该查询在键 $j$ 上是尖锐的。
    1. 对 $d_h = 1$ 和互不相同的标量键，说明每个查询的权重对 $k_j$ 单调。由此得出这种头的查询只能在最大或最小的键上尖锐。
    1. 说明对 $d_h = 2$ 可以选取键和查询，使 $n$ 个查询中的每一个都在它自选的一个键上尖锐，对任意的查询—键指派都成立。
    1. 利用这两个结果，说明当 $H$ 趋近 $d$ 时一个头放弃了哪些注意力模式。
    1. 对 $d = 256$、$n = 512$、批量 $8$ 条序列的自注意力，在 $H \in \{1, 2, 4, 8, 16, 32, 64\}$ 上计时 `MultiHeadAttention`（dropout 为 0）的前向传播。先做一次预热调用并等待结果，再停表。报告最慢与最快配置的比值。找出随 $H$ 增长而被 :eqref:`eq_multihead-flops` 忽略的开销，并检查它是否解释了这一趋势。
   :exlabel:`ex_multihead-narrow-heads`

1. [code] **头作为切片。** `MultiHeadAttention` 对查询、键和值的每一个都计算一个宽度为 $d$ 的投影，并用 `split_heads` 把它切分成头。
    1. 头 $i$ 拥有 `W_q`、`W_k` 和 `W_v` 输出特征的一个切片。确定 `W_o` 的哪些输入特征接收该头的输出。写一个循环遍历各头的前向传播，应用切片的投影，并为每个头调用一次 `d2l.DotProductAttention`。在带填充掩码的随机输入上验证它与 dropout 为 0 的 `MultiHeadAttention` 一致，并把你的循环扩展到 `num_kv_heads < num_heads`。
    1. 把 `split_heads` 的函数体替换为 `X.reshape(X.shape[0], num_heads, X.shape[1], -1)`，它返回形状相同的张量。描述此时每个"头"持有的是哪些数字，在随机输入上说明输出发生了变化，并解释为什么形状检查无法发现这一错误。哪些输入长度与宽度（如果有的话）能让两个版本一致？

1. **置换源。** 在交叉注意力中，查询来自 $\mathbf{A} \in \mathbb{R}^{n \times d}$，键和值来自 $\mathbf{B} \in \mathbb{R}^{m \times d}$，两者都不携带位置信息。设 $\boldsymbol{\Pi}$ 为一个 $m \times m$ 置换矩阵。
    1. 说明在无掩码时，把键和值参数中的 $\mathbf{B}$ 都替换为 $\boldsymbol{\Pi}\mathbf{B}$ 使 `MultiHeadAttention` 的输出不变，而只替换键参数中的 $\mathbf{B}$ 一般会改变输出。
    1. 现在令填充掩码只把 $\mathbf{B}$ 的前 $\ell$ 行标记为有效。当掩码保持不变时，哪些置换使输出不变？
   :exlabel:`ex_multihead-permuting-the-source`

1. [code] **几乎相同的头。** ● 权重为 $(0.5 + \epsilon, 0.5 - \epsilon)$ 和 $(0.5 - \epsilon, 0.5 + \epsilon)$ 的两个头提供两个不同的混合，因此线性读出对每个 $\epsilon > 0$ 都能精确反解它们。
    1. 写出 $2 \times 2$ 混合矩阵，计算它的特征值和特征向量，并把其条件数表示为 $\epsilon$ 的函数。
    1. 给两个混合都加上标准差 $\sigma = 0.01$ 的独立高斯噪声，对 $\epsilon \in \{0.4, 0.1, 0.03, 0.01, 0.003, 0.001\}$ 用 `readout_error` 测量误差。在对数坐标轴上把误差对 $\epsilon$ 作图，读出曲线为直线处的斜率，并用 (a) 的条件数解释它。
    1. 一个新初始化的层中每个头对双重拷贝任务的这两个位置的权重都接近 $(0.5, 0.5)$。修改 `train_copy_both`，每 20 步记录一次相对误差和每个头的权重，对 $H = 2$ 两者都作图。用混合矩阵的条件数解释头几百步内误差曲线的形状。对 $H = 8$ 重复，并把最终的头分为几乎 one-hot 的、软但互不相同的，以及几乎重复另一个头的三类。
   :exlabel:`ex_multihead-nearly-identical-heads`

1. **下界计的是什么。** ● :numref:`subsec_one-mixture-bottleneck` 的命题固定了 softmax 权重，但它的误差下界建立在一个较弱的事实上：读出只接收一个向量 $\mathbf{m} \in \mathbb{R}^{d_v}$，却必须产出目标 $\mathbf{t} \in \mathbb{R}^{2d_v}$。
    1. 令 $\mathbf{m} \in \mathbb{R}^{d_v}$ 为 $\mathbf{v}_1$ 和 $\mathbf{v}_2$ 的任意函数（包括权重依赖值的混合），并令 $\mathbf{W}_o \in \mathbb{R}^{d_v \times 2d_v}$ 为任意矩阵。说明
       $$\mathbb{E}\,\|\mathbf{m}\mathbf{W}_o - \mathbf{t}\|^2 \geq \tfrac{1}{2}\, \mathbb{E}\,\|\mathbf{t}\|^2.$$
       由此得出：只要读出是线性的且接收 $d_v$ 个数，依赖内容的键、更多层或残差连接都不会改变这一下界。
    1. 一个宽度为 $d$、两个头宽均为 $d_h = d/2$ 的层接收值 $\mathbf{v}_1, \mathbf{v}_2 \in \mathbb{R}^{d/2}$（用零填充到宽度 $d$）。给出每个头的注意力权重、值投影 $\mathbf{W}_i^{(v)}$ 和一个能精确解决任务的输出投影 $\mathbf{W}_o$。把你的权重与 :numref:`subsec_copy-both-learned` 中打印出的权重比较。
    1. 把命题推广到 $k$ 个源位置，其值为相互独立的标准高斯值 $\mathbf{v}_1, \ldots, \mathbf{v}_k \in \mathbb{R}^{d_v}$，目标为 $[\mathbf{v}_1; \ldots; \mathbf{v}_k]$。$H$ 个头中的每个头对值施加固定权重，头 $i$ 的权重构成矩阵 $\mathbf{A} \in \mathbb{R}^{H \times k}$ 的一行，线性读出看到全部 $H$ 个混合。说明最佳相对平方误差为
       $$1 - \frac{\operatorname{rank}(\mathbf{A})}{k},$$
       并说明 softmax 权重（其元素全部为正）可以达到 $\operatorname{rank}(\mathbf{A}) = \min(H, k)$。
   :exlabel:`ex_multihead-what-the-bound-counts`

1. [code] **在双重拷贝任务上共享键和值。** ● 设一个宽度为 $d$ 的层有 $H$ 个宽度为 $d_h = d/H$ 的查询头和 $H_\textrm{kv} < H$ 个键—值头。
    1. 用练习 :exref:`ex_multihead-what-the-bound-counts` 的计数法说明它能解决任务当且仅当 $H_\textrm{kv} d_h \ge d_v$，且该条件充分。
    1. 训练一个 `train_copy_both(2, 1)` 的层，其中两个查询头共享一个键—值头。找出两个头之间有差异的参数和它们共享的参数，并从双重拷贝任务出发解释为什么差异必须恰在你找到的位置。
   :exlabel:`ex_multihead-sharing-keys-and-values`

[Discussions](https://d2l.discourse.group/t/36770)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §10.3]{.kicker}

自注意力、多头注意力与键--值共享<br>**自注意力 · 单头混合瓶颈 · 并行子空间头 · FLOP 与参数计数 · GQA 与 MQA**
:::
:::

::: {.slide title="为什么一个序列必须以多种方式查询自身"}
[Motivation]{.kicker}

::: {.cols .vc}
::: {.col}
- **多个句法论元：** 在 *"Alice gave Bob the book"* 中，理解动词 *gave* 需要确定施动者（*Alice*）、接受者（*Bob*）和宾语（*book*）。
- **单头瓶颈：** 单个注意力头对每个查询只计算*一个*概率分布，并返回一个混合向量（GPT-2 small 中是 $64$ 个浮点数），把被关注的所有论元平均在一起。
- **并行子空间头：** 并行运行 $H$ 次独立查找使一个词元能同时检索多个不同的论元。
:::

::: {.col .fig .big}
@fig:ch10-attn-mha-multi-arg
:::
:::
:::

::: {.slide title="自注意力：每个词元的三个可学习投影"}
[Self-Attention Formulation]{.kicker}

::: {.cols .vc}
::: {.col}
- **一个输入 $\mathbf{X} \in \mathbb{R}^{n \times d}$ 的三个不同角色：**
  $$\textrm{SelfAttention}(\mathbf{X}) = \mathrm{softmax}\!\left(\frac{(\mathbf{X}\mathbf{W}_q)(\mathbf{X}\mathbf{W}_k)^\top}{\sqrt{d_h}}\right)\mathbf{X}\mathbf{W}_v$$
- **查询（$\mathbf{q}_i = \mathbf{x}_i \mathbf{W}_q$）：** 位置 $i$ 寻求哪些上下文特征。
- **键（$\mathbf{k}_j = \mathbf{x}_j \mathbf{W}_k$）与值（$\mathbf{v}_j = \mathbf{x}_j \mathbf{W}_v$）：** 位置 $j$ 宣传什么，以及被选中时返回什么内容向量。
:::

::: {.col .fig}
@fig:ch10-attn-mha-qkv-projections
:::
:::
:::

::: {.slide title="为什么查询和键需要分开的矩阵"}
[Asymmetry of Lookup]{.kicker}

::: {.cols .vc}
::: {.col}
- **对称 PSD 陷阱（$\mathbf{W}_q = \mathbf{W}_k = \mathbf{W}$）：** 令 $\mathbf{u}_i = \mathbf{x}_i \mathbf{W}$ 会使分数矩阵 $s_{ij} = \mathbf{u}_i^\top \mathbf{u}_j / \sqrt{d_h}$ 对称且半正定。
- **Cauchy–Schwarz 自亲和界：**
  $$s_{ij} \le \sqrt{s_{ii}\,s_{jj}}$$
- **语言学上的失效模式：** 分数是对称的（$s_{ij} = s_{ji}$），且由于 $s_{ij} \le \max(s_{ii}, s_{jj})$，动词和名词不可能*各自*偏好对方胜过自己。分开的 $\mathbf{W}_q \neq \mathbf{W}_k$ 去掉了这两个限制。
:::

::: {.col .fig}
@fig:ch10-attn-mha-asymmetry
:::
:::
:::

::: {.slide title="实例：一个头在一个五词句子上"}
[Tracing Self-Attention]{.kicker}

用 $9\text{D}$ 向量表示 *"Alice gave Bob the book"* 中的每个词元：它由 $4\text{D}$ 独热语法角色和 $5\text{D}$ 独热词标识拼接而成，头宽 $d_h = 2$：

::: {.cols .vc}
::: {.col}
| 词元 | 语法角色 | 查询 $\mathbf{x}_i\mathbf{W}_q$ | 键 $\mathbf{x}_i\mathbf{W}_k$ |
| :--- | :--- | :---: | :---: |
| *Alice, Bob* | Person | $(1, -1)$ | $(1, 1)$ |
| *gave* | Action（动词） | $(1, 1)$ | $(1, -1)$ |
| *book* | Thing | $(1, -1)$ | $(1, 1)$ |
| *the* | Function word | $(0, 0)$ | $(0, 0)$ |
:::

::: {.col}
- **给 *gave* 打分：** 其查询 $(1, 1)$ 与每个名词的键 $(1, 1)$ 的点积为 $2$，与 *gave* 和 *the* 的点积为 $0$。
- **缩放与 softmax：** 除以 $\sqrt{2}$ 使三个名词得到分数 $1.41$，其余为 $0$，得到每个名词权重 $e^{1.41}/(3e^{1.41}+2) \approx \mathbf{0.29}$，而 *gave* 和 *the* 的权重为 $\mathbf{0.07}$。
:::
:::
:::

::: {.slide title="可视化 'Alice gave Bob the book' 上的一个头"}
[Geometry & Causal Masking]{.kicker}

![一个自注意力头对 "gave" 与全部五个词元打分的示意图。](../img/mdl-attention-self-attention.svg){.nostretch width=90%}
:::

::: {.slide title="计算 'Alice gave Bob the book' 上的一个头"}
[Geometry & Causal Masking]{.kicker}

@!multihead-attention-self-attention-1
:::

::: {.slide title="单头瓶颈：双重拷贝任务"}
[Information-Theoretic Limit]{.kicker}

在我们的句子中，*gave* 收到了等权混合 $0.29\,\mathbf{v}_{\textrm{Alice}} + 0.29\,\mathbf{v}_{\textrm{Bob}} + 0.29\,\mathbf{v}_{\textrm{book}}$。为量化为什么一个头无法解耦多个论元，定义**双重拷贝任务**：

::: {.cols .vc}
::: {.col}
- **设置：** 两个源位置持有独立的高斯值 $\mathbf{v}_1, \mathbf{v}_2 \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{d_v})$，且键只依赖固定位置；一个查询必须通过线性读出输出 $\mathbf{t} = [\mathbf{v}_1; \mathbf{v}_2] \in \mathbb{R}^{2d_v}$。
- **单混合瓶颈：** 由于键是固定的，单个头分配固定权重 $(\alpha_1, \alpha_2)$，只交给读出*一个* $d_v$ 维向量 $\mathbf{m} = \alpha_1 \mathbf{v}_1 + \alpha_2 \mathbf{v}_2$。
:::

::: {.col .fig}
![一个头产生单一混合混合；两个头提供两个独立混合。](../img/mdl-attention-one-head-averages.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="定理：任何单个头都损失一半方差"}
[Lower Bound Proof]{.kicker}

::: {.cols .vc}
::: {.col}
- **最优贝叶斯估计器：** 给定 $\mathbf{m} = \alpha_1 \mathbf{v}_1 + \alpha_2 \mathbf{v}_2$，$\mathbf{v}_1$ 的最小均方误差估计为 $\mathbb{E}[\mathbf{v}_1 \mid \mathbf{m}] = \frac{\alpha_1}{\alpha_1^2 + \alpha_2^2}\,\mathbf{m}$，留下残差方差 $\frac{\alpha_2^2}{\alpha_1^2 + \alpha_2^2}$。
- **误差守恒：** 估计 $\mathbf{v}_2$ 留下残差方差 $\frac{\alpha_1^2}{\alpha_1^2 + \alpha_2^2}$；两者之和为 $1$，而目标方差为 $2$，因此对任意 $(\alpha_1, \alpha_2)$ 相对均方误差都是 **$1/2$**（均方根误差 $\sqrt{1/2} \approx 0.707$）。
- **两个头精确反解：** 两个不同的权重构成一个可逆的 $2 \times 2$ 混合矩阵。
:::

::: {.col .fig}
@fig:ch10-attn-mha-copy-both-bound
:::
:::
:::

::: {.slide title="两个头把混合反解到机器精度"}
[Empirical Verification]{.kicker}

两个具有不同权重的头（即使是软的，如 $(0.88, 0.12)$ 和 $(0.12, 0.88)$）提供两个线性独立的混合 $[\mathbf{m}_1; \mathbf{m}_2] \in \mathbb{R}^{2d_v}$，线性读出可把它们反解到 `float32` 精度：

@!multihead-attention-one-head-must-average-1

::: {.d2l-note .rule}
检索 $k$ 个相互独立的 $d_v$ 维值需要两种资源同时具备：(1) **至少 $k$ 个线性无关的注意力权重**（$\operatorname{rank}(\mathbf{A}) = k$），以及 (2) **至少 $k\,d_v$ 个输出坐标**（空间）。
:::
:::

::: {.slide title="多头注意力：并行子空间查找"}
[Multi-Head Architecture]{.kicker}

::: {.cols .vc}
::: {.col}
- **子空间投影（$i = 1, \ldots, H$）：** 每个头 $i$ 通过 $\mathbf{W}_i^{(q)}, \mathbf{W}_i^{(k)}, \mathbf{W}_i^{(v)} \in \mathbb{R}^{d \times d_h}$ 把 $\mathbf{X} \in \mathbb{R}^{n \times d}$ 投影为宽度 $d_h = d/H$：
  $$\mathbf{Z}_i = \mathrm{softmax}\!\left(\frac{(\mathbf{X}\mathbf{W}_i^{(q)})(\mathbf{X}\mathbf{W}_i^{(k)})^\top}{\sqrt{d_h}}\right)\mathbf{X}\mathbf{W}_i^{(v)}$$
- **拼接与输出投影：** 把全部 $H$ 个头的输出拼接为 $n \times H d_h$，并用 $\mathbf{W}_o \in \mathbb{R}^{H d_h \times d}$ 跨头混合：
  $$\textrm{MHA}(\mathbf{X}) = [\mathbf{Z}_1, \ldots, \mathbf{Z}_H]\,\mathbf{W}_o \in \mathbb{R}^{n \times d}$$
:::

::: {.col .fig}
![多头注意力运行 H 次并行子空间查找并投影其拼接后的输出。](../img/mdl-attention-multi-head.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="参数量与 FLOP 计数不依赖于 H"}
[Computational Complexity]{.kicker}

::: {.cols .vc}
::: {.col}
- **主要复杂度（取 $d_h = d / H$）：**
  $$\textrm{Params} = 4d^2, \qquad \textrm{FLOPs} = 8nd^2 + 4n^2 d$$
- **GPT-2 small 层（$d = 768, n = 1{,}024$）：** $2.36\text{M}$ 参数、投影 $4.83\text{ GFLOPs}$、分数与值混合 $3.22\text{ GFLOPs}$——无论 $H = 1$ 还是 $H = 12$ 都相同。
- **为什么不能取 $H = d$（$d_h = 1$）？** 在 $d_h = 1$ 时，标量分数 $q_i k_j$ 对 $k_j$ 单调，因此查询只能聚焦到极端键上。
:::

::: {.col .fig}
@fig:ch10-attn-mha-flop-invariance
:::
:::
:::

::: {.slide title="比较卷积、循环与注意力"}
[Sequence Layer Taxonomy]{.kicker}

::: {.cols .vc}
::: {.col}
| 层类型 | FLOP 复杂度 | 顺序步骤 | 最大路径长度 |
| :--- | :--- | :---: | :---: |
| **1D 卷积（核 $k$）** | $O(knd^2)$ | $O(1)$ | $O(n/k)$ |
| **循环（RNN）** | $O(nd^2)$ | $O(n)$ | $O(n)$ |
| **自注意力** | $O(nd^2 + n^2d)$ | **$O(1)$** | **$O(1)$** |

- 自注意力同时达到 $O(1)$ 的并行训练深度和 $O(1)$ 的直接词元到词元路径长度；只有当 $n > 2d$ 时其 $4n^2d$ 项才超过 $8nd^2$。
:::

::: {.col .fig}
![卷积、循环与自注意力的连接、路径长度与并行度。](../img/mdl-attention-cnn-rnn-self-attention.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="通过张量重塑与转置把头向量化"}
[Batched Head Axis]{.kicker}

::: {.cols .vc}
::: {.col}
- 与其在 Python 循环中启动 $H$ 次独立的矩阵乘法，不如把全部头一次性投影为 `(batch, n, H * d_h)`。
- **`split_heads`：** 把特征轴重塑为 `(batch, n, H, d_h)` 并转置第 `1`、`2` 轴为 `(batch, H, n, d_h)`，使 `H` 成为批维度。
- **`merge_heads`：** 在 $\mathbf{W}_o$ 之前把第 `1`、`2` 轴换回，并把 `(H, d_h)` 展平为 `H * d_h`。
:::

::: {.col .fig}
![把投影后的 (n, d) 张量切成宽度为 d_h = d/H 的 H 个头。](../img/mdl-attention-head-split.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="实现 MultiHeadAttention"}
[Module Implementation]{.kicker}

一个模块同时覆盖多头（`num_kv_heads = num_heads`）和分组查询注意力（`num_kv_heads < num_heads`）。构造函数为 `num_kv_heads` 设定键和值投影的宽度：

@-multihead-attention-implementation-1[1-16]
:::

::: {.slide title="实现 MultiHeadAttention（续）"}
[Module Implementation]{.kicker}

前向传播把头切分、把每个键--值头在其查询组内重复，并做注意力计算：

@multihead-attention-implementation-1[17-]
:::

::: {.slide title="陷阱：直接重塑为 (B, H, n, d_h)"}
[Silent Tensor Bug]{.kicker}

::: {.cols .vc}
::: {.col}
- **正确（先 reshape，再交换第 1、2 轴）：** 把每个词元的 $d$ 维向量切成 $H$ 个宽度为 $d_h$ 的块。
- **有 bug（`X.reshape(B, H, n, d_h)`）：** 由于内存沿序列轴 $n$ 按行主序排列，直接重塑会把前 $n/H$ 个*词元*打包进"头 0"。
- **隐蔽的形状匹配：** 两者都返回 `(B, H, n, d_h)`，因此没有形状检查能发现这个 bug。
:::

::: {.col .fig}
@fig:ch10-attn-mha-reshape-bug
:::
:::

@multihead-attention-implementation-2
:::

::: {.slide title="双重拷贝任务上训练好的多头层"}
[Empirical Verification]{.kicker}

我们在双重拷贝任务上训练 `MultiHeadAttention`（$d = 16$，值 $d_v = 8$ 填充到 $16$，所有模型都有 $4 \times 16^2 = 1{,}024$ 个参数），并进行 $2{,}000$ 步 Adam 优化：

@!multihead-attention-learned-heads-on-the-copy-both-task-2

- **$H = 1$ 个头：** 在相对误差 $0.71 \approx \sqrt{1/2}$ 处停滞，注意力权重接近 $(0.50, 0.50)$，与我们的定理相符。
- **$H \in \{2, 4\}$ 个头：** 自动特化（一个头对 $\mathbf{v}_1$ 赋予 $> 0.80$ 的权重，另一个对 $\mathbf{v}_1$ 赋予 $< 0.20$ 的权重），把相对误差压到 `float32` 舍入水平（$\sim 10^{-7}$）。
:::

::: {.slide title="分组查询（GQA）与多查询注意力（MQA）"}
[Key–Value Head Sharing]{.kicker}

::: {.cols .vc}
::: {.col}
- **生成瓶颈：** 自回归解码把过往的键和值缓存在 GPU 内存中（每词元每层 $2 \cdot H \cdot d_h$ 个浮点数）。
- **GQA（$H_{\textrm{kv}} < H$）与 MQA（$H_{\textrm{kv}} = 1$）：** 让每个键—值头被 $H / H_{\textrm{kv}}$ 个查询头共享，把 KV 缓存按 $H / H_{\textrm{kv}}$ 削减（例如 16 位 GPT-2 small 中 $12 \to 4$ 时 $36\text{ KiB} \to 12\text{ KiB}$/词元）。
- **子空间容量条件：** 共享的值头每个词元覆盖 $H_{\textrm{kv}} d_h$ 个坐标，因此拷贝 $d_v$ 维的值要求 $H_{\textrm{kv}} d_h \ge d_v$：
:::

::: {.col .fig}
![MHA、GQA 与 MQA 的键—值头共享拓扑。](../img/mdl-transformers-gqa.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="在双重拷贝任务上测试键—值头共享"}
[GQA & MQA Experiments]{.kicker}

对 $d = 16$、$d_v = 8$ 评估 $(H, H_{\textrm{kv}}) \in \{(2, 1), (4, 2), (4, 1)\}$，验证子空间容量阈值 $H_{\textrm{kv}} d_h \ge d_v$：

@!multihead-attention-sharing-keys-and-values

- **足够的值宽（$(2, 1)$ 与 $(4, 2)$）：** 两者都有 $H_{\textrm{kv}} d_h = 8 = d_v$，用 $768$ 个参数而不是 $1{,}024$ 个即以机器精度（$\sim 10^{-7}$）解决双重拷贝任务。
- **值瓶颈（$(4, 1)$）：** 有四个查询头（四个不同的权重），但只有 $H_{\textrm{kv}} d_h = 1 \times 4 = 4 < 8$ 个共享值坐标，回到 $0.71$ 的误差界。
:::

::: {.slide title="自注意力 vs. 交叉注意力"}
[Input Routing]{.kicker}

::: {.cols .vc}
::: {.col}
- **自注意力（`attention(X, X, X)`）：** 查询、键和值都来自同一个序列 $\mathbf{X} \in \mathbb{R}^{n \times d}$，产生 $n \times n$ 分数矩阵。
- **交叉注意力（`attention(A, B, B)`）：** 查询来自目标 $\mathbf{A} \in \mathbb{R}^{n \times d}$，键和值来自源 $\mathbf{B} \in \mathbb{R}^{m \times d}$，产生 $n \times m$ 分数矩阵。
- **源置换不变性：** 在无掩码的交叉注意力中，把 $\mathbf{B}$ 的行置换为 $\boldsymbol{\Pi}\mathbf{B}$，不影响 $\mathbf{A}$ 每个查询处的输出。
:::

::: {.col .fig .big}
@fig:ch10-attn-mha-self-vs-cross
:::
:::
:::

::: {.slide title="概念检查：头、FLOP 与 GQA 容量"}
[Check Your Understanding]{.kicker}

检验你对多头缩放与容量界的理解：

1. **FLOP 交叉点：** 对隐藏宽度 $d = 4{,}096$、$H = 32$ 个头（$d_h = 128$）的层，二次的分数与混合 FLOP 数（$4n^2 d$）等于线性的 QKVO 投影 FLOP 数（$8nd^2$）的序列长度 $n$ 是多少？把 $H$ 改为 $64$ 会改变这个交叉点吗？
2. **一般 $k$ 值拷贝界：** 如果一个查询用 $H$ 个头和固定注意力权重矩阵 $\mathbf{A} \in \mathbb{R}^{H \times k}$ 检索 $k$ 个独立的高斯值 $[\mathbf{v}_1; \ldots; \mathbf{v}_k]$，最小相对平方误差是多少？
3. **词序不变性：** 如果交换 *Alice* 和 *Bob* 构成 *"Bob gave Alice the book"*，*gave* 处的无掩码自注意力输出会在 $H = 12$ 个头下改变吗？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **$n = 2d = 8{,}192$ 个词元**（$4n^2d = 8nd^2 \iff n = 2d$）。把 $H$ 改为 $64$ 不改变两个主要 FLOP 计数和交叉点。
2. **$1 - \operatorname{rank}(\mathbf{A}) / k$**（前提是输出有足够空间 $H d_h \ge k d_v$）；对 $H = 1$、$k = 2$，$\operatorname{rank}(\mathbf{A}) = 1$ 给出 $1 - 1/2 = 1/2$。
3. **不会。** 交换两个词元会在每个头上同时置换它们的键和值，因此 *gave* 处的加权和完全相同——这正是需要位置编码的原因（§{sec_positional-information}）。
:::
:::

::: {.slide title="总结：自注意力与多头"}
[Key Takeaways]{.kicker}

| 概念 / 变体 | 数学形式 / 维度 | 参数与 FLOPs | 关键能力 / 瓶颈 |
| :--- | :--- | :--- | :--- |
| **单头（$H=1$）** | $\mathrm{softmax}\!\left(\frac{\mathbf{X}\mathbf{W}_q(\mathbf{X}\mathbf{W}_k)^\top}{\sqrt{d_h}}\right)\mathbf{X}\mathbf{W}_v$ | $3d d_h$ 参数；$O(nd d_h + n^2 d_h)$ | 每个查询形成 1 个混合；双值拷贝上 $\ge 1/2$ 均方误差 |
| **分开的 $\mathbf{W}_q \neq \mathbf{W}_k$** | 非对称分数矩阵 $\mathbf{Q}\mathbf{K}^\top$ | 解耦合查询与键子空间 | 逃逸共享映射的 PSD 界 $s_{ij} \le \sqrt{s_{ii}s_{jj}}$ |
| **多头（MHA）** | $[\mathbf{Z}_1, \ldots, \mathbf{Z}_H]\mathbf{W}_o$，$d_h = d/H$ | **$4d^2$ 参数；$8nd^2 + 4n^2d$ FLOPs** | 每个查询 $H$ 个不同混合，且代价与 $H$ 无关 |
| **分组查询（GQA）** | $H$ 个查询头共享 $H_{\textrm{kv}}$ 个 KV 头 | $(2 + 2 H_{\textrm{kv}}/H)d^2$ 参数 | 按 $H/H_{\textrm{kv}}$ 削减生成 KV 缓存；需要 $H_{\textrm{kv}}d_h \ge d_v$ |
| **多查询（MQA）** | 全部 $H$ 个查询头共享 $H_{\textrm{kv}} = 1$ 个 KV 头 | $(2 + 2/H)d^2$ 参数 | KV 缓存最大 $H\times$ 削减 |
| **交叉注意力** | `attention(A, B, B)`（$n$ 个查询，$m$ 个键） | $O((n+m)d^2 + nmd)$ FLOPs | 把信息从源 $\mathbf{B}$ 路由到目标 $\mathbf{A}$ |
:::
