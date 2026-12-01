# 注意力打分与掩码
:label:`sec_attention-scoring-functions`

在 :numref:`sec_attention-pooling` 中，注意力权重由输入空间上欧几里得距离的
固定高斯核确定。然而在序列模型中，相似性必须是学出来的——一个动词寻找其主语
时，需要的是承担该句法角色的那个词，而不是最接近的原始嵌入。把软查找变成可训练
的网络层会引出两个问题：该层应计算哪种打分函数 $a(\mathbf{q}, \mathbf{k})$，
以及哪些查询—键对应被排除在查找之外？

由于一个读取 $n = 1{,}024$ 个词元的注意力头要对每个序列评估 $n^2 = 1{,}048{,}576$
个查询—键对，打分函数必须开销低廉，并能干净地映射到矩阵乘法硬件上。此外，无效
的查询—键对——例如变长小批量中的填充词元，或自回归语言模型中的未来词元——必须在
归一化之前被置零。

本节推导*缩放点积注意力*
($\mathbf{q}^\top\mathbf{k}/\sqrt{d}$)，解释 $1/\sqrt{d}$ 因子如何防止初始化时
的 softmax 饱和，实现布尔掩码与掩码组合，并演示仅凭输出监督就能让学得的注意力
恢复序列对齐。

```{.python .input #attention-scoring-attention-scoring-and-masking}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #attention-scoring-attention-scoring-and-masking}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 点积注意力

展开 :numref:`sec_attention-pooling` 中单位带宽高斯核的负平方距离，可以得到一个
内积加上两个平方范数：

$$
a(\mathbf{q}, \mathbf{k}_i) = -\frac{1}{2} \|\mathbf{q} - \mathbf{k}_i\|^2 = \mathbf{q}^\top \mathbf{k}_i -\frac{1}{2} \|\mathbf{k}_i\|^2 -\frac{1}{2} \|\mathbf{q}\|^2.
$$
:eqlabel:`eq_gaussian-expansion`

由于 $-\tfrac{1}{2}\|\mathbf{q}\|^2$ 对所有键 $i$ 都是常数，softmax 归一化会把它消掉。
如果所有键的范数都相等，$-\tfrac{1}{2}\|\mathbf{k}_i\|^2$ 也会被消去。即使键的范数
各不相同也丢掉这两个范数项，就得到*点积打分* $\mathbf{q}^\top \mathbf{k}_i$。
高斯核会惩罚很大的 $\|\mathbf{k}_i\|$，而点积则允许键范数充当一个乘法先验：较长的键
会从每个与其对齐的查询那里吸引更大的权重（练习 :exref:`ex_queries-keys-values-average-two-values`c）。

早期神经机器翻译模型则使用一种称为*加性注意力*的、单隐藏层的 MLP
:cite:`Bahdanau.Cho.Bengio.2014`：

$$a(\mathbf{q}, \mathbf{k}) = \mathbf{w}_v^\top \tanh(\mathbf{W}_q \mathbf{q} + \mathbf{W}_k \mathbf{k}) \in \mathbb{R},$$
:eqlabel:`eq_additive-attn`

其中 $\mathbf{W}_q \in \mathbb{R}^{r \times d_q}$、$\mathbf{W}_k \in \mathbb{R}^{r \times d_k}$
为可学习矩阵，$\mathbf{w}_v \in \mathbb{R}^{r}$ 为权重向量。尽管加性打分与点积打分的
渐近计算量相近（分别是 $n$ 个查询、$m$ 个键下 $O(nmr)$ 与 $O(nmd)$），加性注意力
必须物化一个 $n \times m \times r$ 的隐藏激活张量并逐元素施加 $\tanh$。点积注意力则在
一次矩阵乘法 $\mathbf{Q}\mathbf{K}^\top$ 中算出全部 $n \times m$ 个分数。双线性打分
不如 MLP 一般，但由于查询与键本身是由可学习的投影
$(\mathbf{W}_q \mathbf{q})^\top (\mathbf{W}_k \mathbf{k})$ 产生的，这一损失没有实际
影响（另见练习 :exref:`ex_attention-scoring-additive-near-zero`）。

还剩下一个至关重要的缩放因子。设 $\mathbf{q}, \mathbf{k} \in \mathbb{R}^d$ 的各坐标
是均值为 $0$、方差为 $1$ 的独立随机变量，则每一项 $q_j k_j$ 的均值为 $0$、方差为 $1$，
于是和 $\mathbf{q}^\top \mathbf{k}$ 的均值为 $0$、方差为 $d$（在 $d = 64$ 时标准差为 $8$）。
为防止大的点积在 $d$ 较大时把 softmax 推入梯度消失的区域，
:citet:`Vaswani.Shazeer.Parmar.ea.2017` 除以 $\sqrt{d}$ 以恢复单位方差，得到
*缩放点积*打分：

$$a(\mathbf{q}, \mathbf{k}_i) = \mathbf{q}^\top \mathbf{k}_i / \sqrt{d}.$$
:eqlabel:`eq_dot_product_attention`

这里 $1/\sqrt{d}$ 扮演着 :numref:`sec_attention-pooling` 中逆温度 $1/\sigma^2$ 的
角色，并按向量宽度 $d$ 自动校准。softmax 归一化于是给出注意力权重

$$\alpha(\mathbf{q}, \mathbf{k}_i) = \mathrm{softmax}(a(\mathbf{q}, \mathbf{k}_i)) = \frac{\exp(\mathbf{q}^\top \mathbf{k}_i / \sqrt{d})}{\sum_{j=1}^m \exp(\mathbf{q}^\top \mathbf{k}_j / \sqrt{d})},$$
:eqlabel:`eq_attn-scoring-alpha`

以及输出 $\sum_{i=1}^m \alpha(\mathbf{q}, \mathbf{k}_i)\, \mathbf{v}_i$。

### 一个手算示例
:label:`subsec_attention-worked-example`

设 $d = 4$（于是 $1/\sqrt{d} = 1/2$），有两个查询和三个键—值对：

$$
\begin{aligned}
\mathbf{q}_1 &= (2, 2, 0, 0), & \mathbf{k}_1 &= (1, 1, 0, 0), & \mathbf{v}_1 &= (1, 0),\\
\mathbf{q}_2 &= (0, 0, 2, 0), & \mathbf{k}_2 &= (0, 0, 1, 1), & \mathbf{v}_2 &= (0, 1),\\
& & \mathbf{k}_3 &= (0, 0, 1, -1), & \mathbf{v}_3 &= (1, 1).
\end{aligned}
$$

1. *分数：* $\mathbf{q}_1$ 对三个键的原始点积为 $(4, 0, 0)$；$\mathbf{q}_2$ 为 $(0, 2, 2)$。
2. *缩放：* 除以 $\sqrt{4} = 2$ 得到 $(2, 0, 0)$ 和 $(0, 1, 1)$。
3. *softmax：* $\mathbf{q}_1$ 赋予权重
   $\big(e^2/(e^2 + 2),\, 1/(e^2 + 2),\, 1/(e^2 + 2)\big) \approx
   (0.787, 0.107, 0.107)$；$\mathbf{q}_2$ 赋予
   $\big(1/(1 + 2e),\, e/(1 + 2e),\, e/(1 + 2e)\big) \approx
   (0.155, 0.422, 0.422)$。
4. *加权求和：* $\mathbf{o}_1 = 0.787\,\mathbf{v}_1 + 0.107\,\mathbf{v}_2
   + 0.107\,\mathbf{v}_3 \approx (0.893, 0.213)$，$\mathbf{o}_2 \approx
   (0.578, 0.845)$。

即使是与查询正交的键也会收到非零的 softmax 权重（$0.107$），而在查询的活跃坐标上打平的键
（$\mathbf{q}_2$ 下的 $\mathbf{k}_2$ 与 $\mathbf{k}_3$）会把剩余权重平分。去掉 $1/2$
缩放因子会把 $\mathbf{q}_1$ 对 $\mathbf{k}_1$ 的权重从 $0.787$ 变为
$e^4/(e^4 + 2) \approx 0.96$。

### 分数方差与 $1/\sqrt{d}$ 因子

当一个分数大幅超过其余分数时，权重向量 $\boldsymbol{\alpha}$ 会接近 one-hot 向量，
softmax 便*饱和*。$\boldsymbol{\alpha} = \mathrm{softmax}(\mathbf{a})$ 的雅可比矩阵为

$$
\frac{\partial \boldsymbol{\alpha}}{\partial \mathbf{a}} = \mathrm{diag}(\boldsymbol{\alpha}) - \boldsymbol{\alpha} \boldsymbol{\alpha}^\top,
$$
:eqlabel:`eq_softmax-jacobian`

在 $\boldsymbol{\alpha}$ 变为 one-hot 时收敛到零矩阵（练习 :exref:`ex_attention-scoring-softmax-jacobian`）。
在饱和的行中，关于分数的反向传播梯度消失，使未被选中的键难以在训练中获得权重。

我们可以在随机标准正态查询（$2{,}048$ 个查询，每个注意力范围覆盖 $64$ 个随机键）上，
对维度 $d \in \{4, \ldots, 512\}$ 测量这一效应，比较未缩放分数与按 $1/\sqrt{d}$ 缩放的
分数。均匀权重在 $64$ 个键上的熵为 $\log 64 \approx 4.16$ 奈特，而 one-hot 分布的熵为 $0$。

```{.python .input #attention-scoring-softmax-saturation-and-the-1-sqrt-d-factor-1}
%%tab pytorch
def softmax_weights(d, scale, num_keys=64, num_queries=2048):
    """Log-weights of random queries over random keys, scores scaled."""
    q = torch.randn(num_queries, d)
    keys = torch.randn(num_queries, num_keys, d)
    scores = (keys @ q[..., None]).squeeze(-1) * scale
    return F.log_softmax(scores, dim=-1)

def entropy(log_alpha):
    return -(log_alpha.exp() * log_alpha).sum(-1).mean().item()

def largest_weight(log_alpha):
    return log_alpha.exp().max(-1).values.mean().item()

def jacobian_norm(log_alpha):
    """Mean Frobenius norm of the Jacobian diag(alpha) - alpha alpha^T."""
    alpha = log_alpha.exp()
    J = torch.diag_embed(alpha) - alpha[..., :, None] * alpha[..., None, :]
    return torch.linalg.matrix_norm(J).mean().item()
```

```{.python .input #attention-scoring-softmax-saturation-and-the-1-sqrt-d-factor-1}
%%tab jax
def softmax_weights(d, scale, num_keys=64, num_queries=2048):
    """Log-weights of random queries over random keys, scores scaled."""
    q = jax.random.normal(d2l.get_key(), (num_queries, d))
    keys = jax.random.normal(d2l.get_key(), (num_queries, num_keys, d))
    scores = (keys @ q[..., None]).squeeze(-1) * scale
    return jax.nn.log_softmax(scores, axis=-1)

def entropy(log_alpha):
    return float(-(jnp.exp(log_alpha) * log_alpha).sum(-1).mean())

def largest_weight(log_alpha):
    return float(jnp.exp(log_alpha).max(-1).mean())

def jacobian_norm(log_alpha):
    """Mean Frobenius norm of the Jacobian diag(alpha) - alpha alpha^T."""
    alpha = jnp.exp(log_alpha)
    J = (alpha[..., None] * jnp.eye(alpha.shape[-1])
         - alpha[..., :, None] * alpha[..., None, :])
    return float(jnp.linalg.norm(J, axis=(-2, -1)).mean())
```

在对数坐标轴上把头宽 $d$ 从 $4$ 扫到 $512$ 表明：未缩放的点积注意力随着 $d$ 增大
熵迅速坍缩，而按 $1/\sqrt{d}$ 缩放则使注意力熵在所有宽度上保持平稳：

```{.python .input #attention-scoring-score-variance-and-the-1-sqrt-d-factor-1}
%%tab pytorch, jax
ds = [2**k for k in range(2, 10)]
entropies = [[entropy(softmax_weights(d, 1.0)) for d in ds],
             [entropy(softmax_weights(d, 1 / math.sqrt(d))) for d in ds]]
d2l.plot(ds, entropies, 'width d', 'entropy (nats)',
         legend=['unscaled', 'scaled by 1/sqrt(d)'], xscale='log')
```

下表报告五个宽度下的熵、平均最大权重和 softmax 雅可比的平均 Frobenius 范数。

```{.python .input #attention-scoring-softmax-saturation-and-the-1-sqrt-d-factor-2}
%%tab pytorch, jax
print('      entropy (nats)    largest weight     Jacobian norm')
print('  d' + '   unscaled scaled' * 3)
for d in (4, 16, 64, 128, 512):
    stats = [(entropy(la), largest_weight(la), jacobian_norm(la))
             for la in (softmax_weights(d, 1.0),
                        softmax_weights(d, 1 / math.sqrt(d)))]
    print(f'{d:3d}' + ''.join(f'   {u:8.3f} {s:6.3f}'
                              for u, s in zip(*stats)))
```

采用 $1/\sqrt{d}$ 缩放时，在所有宽度上熵都保持在 $\log 64 - \tfrac{1}{2}
\approx 3.66$ 奈特附近（练习
:exref:`ex_attention-scoring-entropy-of-random-scores`），最大权重约为
$0.11$，雅可比范数约为 $0.18$。不缩放时，分数的标准差按 $\sqrt{d}$ 增长：到
$d = 512$ 时熵坍缩到约 $0.2$ 奈特，随机初始化时排名最靠前的键拿走超过 $90\%$ 的权重，
雅可比范数减半。按 $1/\sqrt{d}$ 缩放使初始化时 softmax 的锐度与头宽 $d$ 解耦，同时
让可学习的投影在训练中仍能锐化权重（一旦查询与键对齐，点积会以 $O(d)$ 增长，这正是
极大更新参数化中 $1/d$ 缩放的动机，见 :numref:`sec_scaling`）。许多近期模型干脆不把
温度交给投影：它们把查询和键归一化为单位长度，并把分数缩放作为单独参数来学习，这种
设计称为*QK-norm*，我们将在 :numref:`sec_transformer-block` 中遇到。

缩放使锐度与宽度 $d$ 解耦，但并未与键数 $m$ 解耦。若分数为方差 $1$，熵约为
$\log m - \tfrac{1}{2}$，于是权重散布在约 $0.6\,m$ 个键上——无论上下文多长，都是
固定比例。查找也会以同样方式被稀释。如果匹配的键比其余每个键都高出分数间隔
$g$，它获得的权重为 $1/(1 + (m-1)e^{-g})$。间隔 $g = 9$ 在 $1{,}000$ 个键中约给出
$0.9$，而在 $100{,}000$ 个键中不足 $0.1$。要保持锐度，间隔必须按 $\log m$ 增长。
因此，在某个上下文长度上训练的模型会在更长的上下文上注意得更弥散，这就是有些模型
随上下文长度提升分数缩放的原因（:numref:`sec_attention-further-reading`）。

## 掩码

有两种标准情形会把特定的查询—键对排除在注意力之外：

1. **填充：** 当不等长的序列用 `<blank>` 词元填充成小批量时，任何查询
   都不应关注填充位置。
2. **因果性：** 在自回归语言建模中，位置 $t$ 处的查询只能关注位置
   $j \le t$ 处的键。

两种约束都由一个布尔*掩码*张量表示，查询 $i$ 允许关注键 $j$ 的位置为 `True`。

### 带掩码的 softmax 操作

为保持稠密张量形状，*带掩码的 softmax* 在调用 `softmax` 之前，把被排除的分数
（`~mask`）替换为一个很大的负数。填充值的选择需要谨慎对待各种浮点格式：

* 硬编码常数 $-10^6$ 会溢出 float16（其最大有限值为 $65{,}504$）。
* 字面值 $-\infty$ 在整行查询都被掩码时会产生 `NaN`，因为数值稳定的 softmax 要减去行最大值
  $-\infty$，得到 $-\infty - (-\infty) = \mathrm{NaN}$。
* 使用张量数据类型的最小*有限*值（`finfo(dtype).min`）会将被排除的指数在 float16、bfloat16
  和 float32 中下溢为精确的零，且不产生 `NaN`。对于所有键都被掩码掉的查询行（`~mask.any(-1)`），
  `masked_softmax` 会显式地把结果权重置零。

```{.python .input #attention-scoring-the-masked-softmax-operation-1}
%%tab pytorch
def masked_softmax(X, mask=None):  #@save
    """Softmax over the last axis with zero weight where mask is False."""
    if mask is None:
        return F.softmax(X, dim=-1)
    # Most negative finite value: zero weight at any precision, no NaN
    X = X.masked_fill(~mask, torch.finfo(X.dtype).min)
    weights = F.softmax(X, dim=-1)
    # A query without any valid key gets zero weights, not a uniform row
    return torch.where(mask.any(-1, keepdim=True), weights, 0.0)
```

```{.python .input #attention-scoring-the-masked-softmax-operation-1}
%%tab jax
def masked_softmax(X, mask=None):  #@save
    """Softmax over the last axis with zero weight where mask is False."""
    if mask is None:
        return jax.nn.softmax(X, axis=-1)
    # Most negative finite value: zero weight at any precision, no NaN
    X = jnp.where(mask, X, jnp.finfo(X.dtype).min)
    weights = jax.nn.softmax(X, axis=-1)
    # A query without any valid key gets zero weights, not a uniform row
    return jnp.where(mask.any(-1, keepdims=True), weights, 0.0)
```

由于 `mask` 只需与 `X` 广播，在整个序列中所有查询共享的填充掩码
可以存成形状 `(batch, 1, keys)`。

```{.python .input #attention-scoring-the-masked-softmax-operation-4}
%%tab pytorch
def padding_mask(valid_lens, num_keys):  #@save
    """Boolean mask that is True for the first valid_lens keys."""
    # valid_lens of shape (batch,) gives (batch, 1, keys); per-query
    # lengths of shape (batch, queries) give (batch, queries, keys)
    if valid_lens.dim() == 1:
        valid_lens = valid_lens[:, None]
    keys = torch.arange(num_keys, device=valid_lens.device)
    return keys < valid_lens[..., None]
```

```{.python .input #attention-scoring-the-masked-softmax-operation-4}
%%tab jax
def padding_mask(valid_lens, num_keys):  #@save
    """Boolean mask that is True for the first valid_lens keys."""
    # valid_lens of shape (batch,) gives (batch, 1, keys); per-query
    # lengths of shape (batch, queries) give (batch, queries, keys)
    if valid_lens.ndim == 1:
        valid_lens = valid_lens[:, None]
    return jnp.arange(num_keys) < valid_lens[..., None]
```

在一个批量为 $2$、每条序列长度为 $4$、有效长度分别为 $2$ 和 $3$ 的零分序列上，
`masked_softmax` 把权重均匀分布到每行有效前缀上：

```{.python .input #attention-scoring-the-masked-softmax-operation-2}
%%tab pytorch
masked_softmax(torch.zeros(2, 2, 4), padding_mask(torch.tensor([2, 3]), 4))
```

```{.python .input #attention-scoring-the-masked-softmax-operation-2}
%%tab jax
masked_softmax(jnp.zeros((2, 2, 4)), padding_mask(jnp.array([2, 3]), 4))
```

### 因果掩码

因果掩码仅当 $j \le i$ 时才允许查询 $i$ 关注键 $j$，形成一个排除 $n^2$ 个对中
$n(n-1)/2$ 个（共 $523{,}776$ 对）的下三角矩阵。当 `num_queries < num_keys`（例如
缓存生成期间）时，`causal_mask` 把查询对齐到序列的末尾位置。

```{.python .input #attention-scoring-causal-masking}
%%tab pytorch
def causal_mask(num_queries, num_keys=None, device=None):  #@save
    """Boolean (queries, keys) mask, True where a query may see a key."""
    # Queries are the last positions, as when new tokens attend to a
    # cache: query i sees key j if j <= i + num_keys - num_queries
    num_keys = num_queries if num_keys is None else num_keys
    i = torch.arange(num_queries, device=device)[:, None]
    j = torch.arange(num_keys, device=device)[None, :]
    return j <= i + (num_keys - num_queries)
```

```{.python .input #attention-scoring-causal-masking}
%%tab jax
def causal_mask(num_queries, num_keys=None):  #@save
    """Boolean (queries, keys) mask, True where a query may see a key."""
    # Queries are the last positions, as when new tokens attend to a
    # cache: query i sees key j if j <= i + num_keys - num_queries
    num_keys = num_queries if num_keys is None else num_keys
    i = jnp.arange(num_queries)[:, None]
    j = jnp.arange(num_keys)[None, :]
    return j <= i + (num_keys - num_queries)
```

### 组合掩码
:label:`subsec_composing-masks`

当多个约束同时生效时，只有每个约束都允许该对，对应对才有效，因此布尔掩码在广播下通过逻辑与
（`&`）组合（:numref:`fig_mask-algebra`）。

![掩码按逻辑与组合。对于一条长度为 $6$、有效长度为 $3$ 的序列，填充掩码存储一行键，
广播后对每个查询重复一次（浅色）；因果掩码是下三角；两者的与只有两个都允许时才允许该对。
行是查询，列是键，实心条目是允许的。](../img/mdl-attention-mask-algebra.svg)
:label:`fig_mask-algebra`

把填充掩码（有效长度 $6$ 和 $3$）与因果掩码在等分分数上组合，第一条序列会得到完整的因果三角形，
而第二条序列的所有行在键 $3$ 处被截断：

```{.python .input #attention-scoring-composing-masks}
%%tab pytorch
n = 6
padding = padding_mask(torch.tensor([6, 3]), n)  # (batch, 1, key)
causal = causal_mask(n)                          # (query, key)
mask = padding & causal                          # (batch, query, key)
weights = masked_softmax(torch.zeros(2, n, n), mask)  # Equal scores
d2l.show_heatmaps(weights[None], xlabel='keys', ylabel='queries',
                  titles=['valid length 6', 'valid length 3'],
                  figsize=(5, 2.5))
```

```{.python .input #attention-scoring-composing-masks}
%%tab jax
n = 6
padding = padding_mask(jnp.array([6, 3]), n)  # (batch, 1, key)
causal = causal_mask(n)                       # (query, key)
mask = padding & causal                       # (batch, query, key)
weights = masked_softmax(jnp.zeros((2, n, n)), mask)  # Equal scores
d2l.show_heatmaps(weights[None], xlabel='keys', ylabel='queries',
                  titles=['valid length 6', 'valid length 3'],
                  figsize=(5, 2.5))
```

在较短的序列中，查询 $4$ 到 $6$ 本身就是填充，但每个查询仍拥有有效键，因为因果三角形总会回溯到
键 $1$。这是形状的属性，而不是与运算。如果我们把填充掩码与一个*滑动窗口*组合（后者只允许每个查询
看到其最近几个键），一个窗口完全落在填充内部的查询将没有任何有效键。单独无害的掩码合在一起可能
留出空行，而这正是 `masked_softmax` 置零的情形。

同样的布尔代数也处理*打包序列*：把多个短文档拼接成一行以避免填充开销。把同文档指示
`doc[:, None] == doc[None, :]` 与 `causal_mask` 相与，得到一个块对角因果掩码：

```{.python .input #attention-scoring-composing-masks-1}
%%tab pytorch
doc = torch.tensor([0, 0, 0, 1, 1, 2])  # Document of each position
same_doc = doc[:, None] == doc[None, :]
packed = same_doc & causal_mask(6)
d2l.show_heatmaps(packed.float()[None, None], xlabel='keys',
                  ylabel='queries', cbar=False)
```

```{.python .input #attention-scoring-composing-masks-1}
%%tab jax
doc = jnp.array([0, 0, 0, 1, 1, 2])  # Document of each position
same_doc = doc[:, None] == doc[None, :]
packed = same_doc & causal_mask(6)
d2l.show_heatmaps(packed.astype(jnp.float32)[None, None], xlabel='keys',
                  ylabel='queries', cbar=False)
```

## 小批量上的注意力

把 $n$ 个查询堆叠成 $\mathbf{Q} \in \mathbb{R}^{n \times d}$，$m$ 个键堆叠成
$\mathbf{K} \in \mathbb{R}^{m \times d}$，$m$ 个值堆叠成 $\mathbf{V} \in \mathbb{R}^{m \times d_v}$，
缩放点积注意力就表达为两次矩阵乘法加一个逐行 softmax
(:numref:`fig_attention-shapes`)：

$$\mathrm{softmax}\left(\frac{\mathbf{Q} \mathbf{K}^\top}{\sqrt{d}}\right) \mathbf{V} \in \mathbb{R}^{n \times d_v}.$$
:eqlabel:`eq_softmax_QK_V`

![缩放点积注意力中的形状。$\mathbf{Q}\mathbf{K}^\top/\sqrt{d}$ 保存全部 $n \times m$ 个查询—键对的分数；
掩码加逐行 softmax 把它们变成权重 $\mathbf{A}$（这里带因果掩码，上三角为空）；再乘以 $\mathbf{V}$ 给出
每个查询一个值的加权和。](../img/mdl-attention-shapes.svg)
:label:`fig_attention-shapes`

对于带前导批量（及头）轴的批量输入，批量矩阵乘法 `@` 在最后两个维度上运算并自动广播前导轴。
对 GPT-2 small 的一个头（$n = m = 1{,}024$，$d = d_v = 64$），分数矩阵保存 $1{,}048{,}576$ 个浮点数
（fp32 下 4 MiB），两次乘积约需 $4n^2 d \approx 0.27$ GFLOPs——两者都对 $n$ 是二次的。

### `DotProductAttention` 类
:label:`subsec_dot-product-attention-class`

`DotProductAttention` 用可选的掩码和注意力权重 dropout（默认 $0.0$）实现
:eqref:`eq_softmax_QK_V`，并把最近的注意力权重存入 `attention_weights` 以供检查。

```{.python .input #attention-scoring-the-dotproductattention-class-1}
%%tab pytorch
class DotProductAttention(nn.Module):  #@save
    """Scaled dot-product attention over the last two axes."""
    def __init__(self, dropout=0.0):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.attention_weights = None

    # Leading axes (batch, and heads if present) are carried along.
    # Shape of queries: (..., no. of queries, d)
    # Shape of keys: (..., no. of key-value pairs, d)
    # Shape of values: (..., no. of key-value pairs, value dimension)
    # mask: boolean, broadcastable to (..., no. of queries, no. of keys),
    # True where a query may attend to a key
    def forward(self, queries, keys, values, mask=None):
        d = queries.shape[-1]
        scores = queries @ keys.transpose(-2, -1) / math.sqrt(d)
        self.attention_weights = masked_softmax(scores, mask)
        return self.dropout(self.attention_weights) @ values
```

```{.python .input #attention-scoring-the-dotproductattention-class-1}
%%tab jax
class DotProductAttention(nnx.Module):  #@save
    """Scaled dot-product attention over the last two axes."""
    def __init__(self, dropout=0.0, *, rngs=None):
        # rngs is needed only to draw dropout masks (dropout > 0)
        self.dropout = nnx.Dropout(dropout, rngs=rngs)
        # A Variable, so that views of the module (nnx.view) share it
        self.last_weights = nnx.Intermediate(None)

    # Leading axes (batch, and heads if present) are carried along.
    # Shape of queries: (..., no. of queries, d)
    # Shape of keys: (..., no. of key-value pairs, d)
    # Shape of values: (..., no. of key-value pairs, value dimension)
    # mask: boolean, broadcastable to (..., no. of queries, no. of keys),
    # True where a query may attend to a key
    def __call__(self, queries, keys, values, mask=None):
        d = queries.shape[-1]
        scores = queries @ keys.swapaxes(-2, -1) / math.sqrt(d)
        weights = masked_softmax(scores, mask)
        if not isinstance(weights, jax.core.Tracer):
            # Record the weights of eager calls for inspection; inside
            # jit-compiled code skip it, so the module state keeps a
            # fixed structure and the compiled step is reused
            self.last_weights.set_value(weights)
        return self.dropout(weights) @ values

    @property
    def attention_weights(self):
        """Weights of the last eager call: (..., queries, keys)."""
        return self.last_weights.get_value()
```

在 :numref:`subsec_attention-worked-example` 的向量上评估 `DotProductAttention`，
会复现我们的手算结果：

```{.python .input #attention-scoring-the-dotproductattention-class-2}
%%tab pytorch, jax
queries = d2l.tensor([[[2.0, 2, 0, 0], [0, 0, 2, 0]]])           # (1, 2, 4)
keys = d2l.tensor([[[1.0, 1, 0, 0], [0, 0, 1, 1], [0, 0, 1, -1]]])  # (1, 3, 4)
values = d2l.tensor([[[1.0, 0], [0, 1], [1, 1]]])                   # (1, 3, 2)
attention = DotProductAttention()
output = attention(queries, keys, values)
print('weights:', np.asarray(attention.attention_weights[0]).round(3))
print('output: ', np.asarray(output[0]).round(3))
```

### 匹配两个单词的字母
:label:`subsec_cross-attention-alignment`

要看出未投影的内容匹配能区分什么、不能区分什么，给 `"attention"` 和 `"translation"` 中
每个不同的字母分配一个随机标准正态嵌入 $\mathbf{e} \in \mathbb{R}^{32}$，并让 `"attention"` 的字母
查询 `"translation"` 的字母。相同字母的期望缩放分数为
$\mathbb{E}[\|\mathbf{e}\|^2]/\sqrt{32} = \sqrt{32} \approx 5.7$，而不同字母的期望分数为 $0$、方差为 $1$。

```{.python .input #multihead-attention-an-alignment-you-can-read}
%%tab pytorch
words = 'attention', 'translation'
letters = sorted(set(''.join(words)))
emb = torch.randn(len(letters), 32)
queries, keys = (emb[[letters.index(c) for c in w]][None] for w in words)
attention = DotProductAttention()
attention(queries, keys, keys)
d2l.show_heatmaps(attention.attention_weights[None], xlabel='keys',
                  ylabel='queries', figsize=(4, 3.5), cmap='Blues',
                  xticklabels=words[1], yticklabels=words[0])
```

```{.python .input #multihead-attention-an-alignment-you-can-read}
%%tab jax
words = 'attention', 'translation'
letters = sorted(set(''.join(words)))
emb = jax.random.normal(d2l.get_key(), (len(letters), 32))
queries, keys = (emb[jnp.array([letters.index(c) for c in w])][None]
                 for w in words)
attention = DotProductAttention()
attention(queries, keys, keys)
d2l.show_heatmaps(attention.attention_weights[None], xlabel='keys',
                  ylabel='queries', figsize=(4, 3.5), cmap='Blues',
                  xticklabels=words[1], yticklabels=words[0])
```

有三种行为格外醒目：

1. 唯一匹配（`i`、`o`）几乎把所有权重集中在自己的对应字母上。
2. 重复匹配（`a`、`t`、`n`）把权重平分到 `"translation"` 中该字母的每个出现上，因为仅含内容
   的键不携带位置身份。
3. 未匹配的查询（`e`）把概率质量散布到随机键上，因为即使没有相关键，softmax 权重也必须和为 $1$
   （在训练好的语言模型中，初始词元常把这些未使用的质量吸收为*注意力汇聚*，:cite:`Xiao.Tian.Chen.ea.2024`）。

## 注意力作为学得的对齐

学得的注意力起源于神经机器翻译
:cite:`Bahdanau.Cho.Bengio.2014`，用以缓解序列到序列 RNN 的固定向量瓶颈
(:numref:`sec_seq2seq`)。在每个解码步，解码器查询所有编码器状态，而学得的注意力权重
自发地恢复了源语言与目标语言之间的词对齐——一条单调对角线，在语序不同的地方有对角交叉
（例如英语 *"black cat"* 对法语 *"chat noir"*）。

我们可以在一个极简模型 `ToyAligner` 中观察对齐的出现。源序列由来自大小为 $16$ 的词表的
$8$ 个词元组成，目标序列施加一个置换 $\pi$ 交换位置 $3$ 和 $4$。每个输出位置 $j$ 有一个可学习
的查询向量；每个源键是拼接后的 one-hot 词元与 one-hot 源位置的线性投影；值是 one-hot 的源词元。

```{.python .input #attention-scoring-attention-as-learned-alignment-1}
%%tab pytorch
class ToyAligner(nn.Module):
    """One learned query per output position; keys from token and position."""
    def __init__(self, seq_len=8, vocab_size=16, d=16):
        super().__init__()
        self.vocab_size, n_in = vocab_size, vocab_size + seq_len
        self.queries = nn.Parameter(torch.randn(seq_len, d))
        self.W_k = nn.Parameter(torch.randn(n_in, d) / math.sqrt(n_in))
        self.attention = DotProductAttention()

    def forward(self, X):
        # X: (batch, seq_len) token ids; the values are their one-hot vectors
        tokens = F.one_hot(X, self.vocab_size).float()
        eye = torch.eye(X.shape[1], device=X.device)
        positions = eye.expand(len(X), -1, -1)
        keys = torch.cat((tokens, positions), -1) @ self.W_k
        # The queries broadcast over the batch: (batch, seq_len, vocab_size)
        return self.attention(self.queries, keys, tokens)
```

```{.python .input #attention-scoring-attention-as-learned-alignment-1}
%%tab jax
class ToyAligner(nnx.Module):
    """One learned query per output position; keys from token and position."""
    def __init__(self, seq_len=8, vocab_size=16, d=16, *, rngs):
        self.vocab_size, n_in = vocab_size, vocab_size + seq_len
        self.queries = nnx.Param(
            jax.random.normal(rngs.params(), (seq_len, d)))
        self.W_k = nnx.Param(jax.random.normal(rngs.params(), (n_in, d))
                             / math.sqrt(n_in))
        self.attention = DotProductAttention()

    def __call__(self, X):
        # X: (batch, seq_len) token ids; the values are their one-hot vectors
        tokens = jax.nn.one_hot(X, self.vocab_size)
        n = X.shape[1]
        positions = jnp.broadcast_to(jnp.eye(n), (len(X), n, n))
        keys = jnp.concatenate((tokens, positions), -1) @ self.W_k
        # The queries broadcast over the batch: (batch, seq_len, vocab_size)
        return self.attention(self.queries, keys, tokens)
```

我们以 Adam 训练 `ToyAligner` 共 $100$ 步，目标是置换后目标词元的负对数似然。

```{.python .input #attention-scoring-attention-as-learned-alignment-2}
%%tab pytorch
perm = torch.tensor([0, 1, 2, 4, 3, 5, 6, 7])  # Output j copies source perm[j]

def align_data(n, seq_len=8, vocab_size=16):
    X = torch.randint(0, vocab_size, (n, seq_len))
    return X, X[:, perm]

def train_aligner(num_steps=100):
    model = ToyAligner()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
    for _ in range(num_steps):
        X, Y = align_data(128)
        loss = -model(X).gather(-1, Y[..., None]).log().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model
```

```{.python .input #attention-scoring-attention-as-learned-alignment-2}
%%tab jax
perm = jnp.array([0, 1, 2, 4, 3, 5, 6, 7])  # Output j copies source perm[j]

def align_data(key, n, seq_len=8, vocab_size=16):
    X = jax.random.randint(key, (n, seq_len), 0, vocab_size)
    return X, X[:, perm]

@nnx.jit
def align_step(model, optimizer, key):
    X, Y = align_data(key, 128)
    loss = lambda model: -jnp.log(
        jnp.take_along_axis(model(X), Y[..., None], -1)).mean()
    optimizer.update(model, nnx.grad(loss)(model))

def train_aligner(num_steps=100):
    model = ToyAligner(rngs=nnx.Rngs(d2l.get_key()))
    optimizer = nnx.Optimizer(model, optax.adam(0.05), wrt=nnx.Param)
    for key in jax.random.split(d2l.get_key(), num_steps):
        align_step(model, optimizer, key)
    return model
```

把未训练模型与在 $1{,}000$ 条测试序列上的三次独立训练运行作比较，表明梯度下降可靠地收敛到
$100\%$ 的准确率，在输出位置上平均超过 $99\%$ 的权重落在 $\pi(j)$ 上：

```{.python .input #attention-scoring-attention-as-learned-alignment-3}
%%tab pytorch
X, Y = align_data(1000)

def evaluate_aligner(model, X, Y, name):
    with torch.inference_mode():
        accuracy = (model(X).argmax(-1) == Y).float().mean()
    weights = model.attention.attention_weights  # (1000, 8, 8)
    largest = (weights.argmax(-1) == perm).float().mean()
    on_perm = weights[:, torch.arange(8), perm].mean()
    print(f'{name:>9}: accuracy {accuracy:.3f}, largest weight on pi(j) '
          f'{largest:.3f}, mean weight on pi(j) {on_perm:.3f}')

untrained = ToyAligner()
evaluate_aligner(untrained, X, Y, 'untrained')
for run in range(1, 4):
    model = train_aligner()
    evaluate_aligner(model, X, Y, f'run {run}')
```

```{.python .input #attention-scoring-attention-as-learned-alignment-3}
%%tab jax
X, Y = align_data(d2l.get_key(), 1000)

def evaluate_aligner(model, X, Y, name):
    accuracy = (model(X).argmax(-1) == Y).mean()
    weights = model.attention.attention_weights  # (1000, 8, 8)
    largest = (weights.argmax(-1) == perm).mean()
    on_perm = weights[:, jnp.arange(8), perm].mean()
    print(f'{name:>9}: accuracy {accuracy:.3f}, largest weight on pi(j) '
          f'{largest:.3f}, mean weight on pi(j) {on_perm:.3f}')

untrained = ToyAligner(rngs=nnx.Rngs(d2l.get_key()))
evaluate_aligner(untrained, X, Y, 'untrained')
for run in range(1, 4):
    model = train_aligner()
    evaluate_aligner(model, X, Y, f'run {run}')
```

在训练前后对第一条测试序列的注意力权重矩阵可视化，确认 `ToyAligner` 把无结构的初始分布
变成了 $\pi$ 的精确置换矩阵（在位置 $3$ 和 $4$ 处有对角交换）：

```{.python .input #attention-scoring-attention-as-learned-alignment-4}
%%tab pytorch, jax
letters = 'abcdefghijklmnop'  # One letter per token id
maps = d2l.stack([untrained.attention.attention_weights[0],
                  model.attention.attention_weights[0]])
d2l.show_heatmaps(maps[None], xlabel='source', ylabel='target',
                  titles=['untrained', 'trained'], figsize=(5.5, 3),
                  cmap='Blues', xticklabels=[letters[int(i)] for i in X[0]],
                  yticklabels=[letters[int(i)] for i in Y[0]])
```

训练后的注意力热图恢复了 $\pi$ 的精确置换矩阵，即使源序列中词元重复出现，因为键在词元身份之外
还编码了位置。然而在一般的序列建模中，查询必须从序列本身导出，单个位置可能需要同时检索多个不同的值
(:numref:`sec_multihead-attention`)，而位置编码必须能跨序列长度泛化
(:numref:`sec_positional-information`)。

## 小结

缩放点积打分 $a(\mathbf{q}, \mathbf{k}) = \mathbf{q}^\top \mathbf{k} / \sqrt{d}$ 去掉了高斯核的平方范数惩罚，
并在一次矩阵乘法 $\mathbf{Q}\mathbf{K}^\top$ 中算出所有成对分数。除以 $\sqrt{d}$ 对方差为 $1$ 的输入
保持分数方差为 $1$，防止 softmax 饱和与分数梯度随头宽 $d$ 增大而消失。序列填充、因果解码等结构约束
通过布尔掩码来强制施行，掩码在逻辑与下组合，并配合 `finfo(dtype).min` 与显式置零空行，避免 float16
溢出与 `NaN` 传播。最后，仅含内容的键会把注意力平分给重复词元，而带位置的键则允许序列对齐端到端地学得。

## 练习

1. **分数的变换不变性。** 高斯分数
   :eqref:`eq_gaussian-expansion` 与缩放点积
   :eqref:`eq_dot_product_attention` 都通过 softmax
   :eqref:`eq_attn-scoring-alpha` 定义注意力权重。
    1. 对两种分数各确定下列哪些变换使权重保持不变：把一个向量
       $\mathbf{c}$ 加到每个键上；把 $\mathbf{c}$ 加到查询和每个键上；用同一个
       正交矩阵乘查询和每个键。
    1. 查询和键通常由仿射映射由输入算出，
       $\mathbf{q} = \mathbf{W}_q \mathbf{x} + \mathbf{b}_q$ 与
       $\mathbf{k}_i = \mathbf{W}_k \mathbf{y}_i + \mathbf{b}_k$。把
       $\mathbf{q}^\top \mathbf{k}_i$ 展开为四项，证明权重不依赖于 $\mathbf{b}_k$。
       损失对 $\mathbf{b}_k$ 的梯度是什么？
    1. $\mathbf{b}_q$ 通过四项中的哪几项影响权重？它能表达出无偏差分数所不能表达的、
       关于键的什么偏好？

1. [code] **softmax 雅可比。** `jacobian_norm` 测量雅可比
   :eqref:`eq_softmax-jacobian` 的 Frobenius 范数。
    1. 从 :eqref:`eq_attn-scoring-alpha` 推导 :eqref:`eq_softmax-jacobian`，
       证明对有限分数，其零空间由全 $1$ 向量张成，并在随机分数向量上对照自动微分检验公式。
    1. 计算权重在 $m$ 个键中的 $k$ 个上均匀分布时的范数，求出使其最大的 $k$，并通过对随机权重
       采样验证没有超过该最大值。用这一结果解释为什么表中未缩放的范数从 $d = 4$ 升到
       $d = 16$ 然后又下降。
   :exlabel:`ex_attention-scoring-softmax-jacobian`

1. **完全掩码的行。** `masked_softmax` 用数据类型最负的有限值覆盖被排除的分数，然后把
   没有有效键的查询行置零。
    1. 构造一行四个分数，其中每个键都被排除。在 float16 中用 $-10^6$、float32 中用 $-\infty$、float32 中用
       `finfo(dtype).min` 填充，并对每个（不执行 `masked_softmax` 的最终置零）施加框架的 softmax。
       报告结果，并把每个结果沿减去行最大值的过程追溯清楚。
    1. 在自注意力层中，查询、键和值都来自同一序列。让一个位于填充位置的查询没有任何有效键——
       :numref:`subsec_composing-masks` 的组合掩码可以做到这种安排——并让被排除的分数被覆盖为
       $-\infty$，使该位置的输出为 NaN。该输出被丢弃，而在下一个注意力层中每个有效查询都把
       该填充位置排除在键之外。解释为什么 NaN 仍然会污染下一层该序列所有有效位置的输出。

1. **组合掩码。** :numref:`subsec_composing-masks` 用逻辑与组合掩码，并警告单独无害的掩码
   可能让查询没有有效键。宽度为 $w$ 的因果滑动窗口让位置 $t$ 的查询关注位置
   $t - w + 1, \ldots, t$ 的键。
    1. 对一条长度为 $6$、有效长度为 $3$ 的序列，把填充掩码和宽度为 $2$ 的因果滑动窗口写成
       $6 \times 6$ 的布尔矩阵。验证每个查询都至少有一个键，并找出其与运算后行为空的查询。
    1. 证明：如果每个掩码都允许每个查询关注自己的位置，则掩码的与运算不会产生空行。填充、因果、
       滑动窗口和打包序列掩码中哪些满足这一条件，这与你在上一问找到的空行有什么关系？
    1. 有些实现添加一个偏置矩阵，允许的对应为 $0$、被排除的为 $c < 0$，并通过对偏置相加来组合
       掩码。取 $c$ 为最负的单精度有限值，约 $-3.4 \times 10^{38}$。在单精度下计算两个这样的偏置之和，
       并确定 softmax 对下述两种行返回什么：一个键被两个掩码全部排除的行，和一个键被全部排除、
       但部分键只被一个掩码排除的行。
   :exlabel:`ex_attention-scoring-composite-masks`

1. **随机分数的熵。** ● 上面缩放后的熵曲线保持在约 $3.7$ 奈特，低于均匀值
   $\log 64 \approx 4.16$。固定一个查询 $\mathbf{q} \in \mathbb{R}^d$，按 `softmax_weights`
   的方式抽取 $m$ 个坐标独立的键。
    1. 证明缩放分数 $a_i = \mathbf{q}^\top \mathbf{k}_i / \sqrt{d}$ 是独立正态变量，均值 $0$、方差
       $s^2 = \|\mathbf{q}\|^2 / d$，并当 $\mathbf{q}$ 按 `softmax_weights` 的方式抽取时计算 $s^2$ 的期望值。
    1. 权重的熵为 $H = \log Z - \sum_i \alpha_i a_i$，其中 $Z = \sum_j \exp(a_j)$。对大的 $m$，用期望值
       代替 $Z/m$ 与 $\sum_i \exp(a_i)\, a_i / m$，推导
       $$H \approx \log m - \frac{s^2}{2}.$$
       对 $m = 64$、$s = 1$ 求该近似。
    1. 该近似要求 $Z$ 集中在均值附近。把 $Z$ 的相对标准差表示为 $s$ 与 $m$ 的函数，由此推出近似成立时
       对 $s^2$ 的一个条件。未缩放分数的 $s^2 = \|\mathbf{q}\|^2$，其期望值为 $d$。在 $m = 64$ 时对
       $s^2 = 4$ 与 $s^2 = 8$ 求相对标准差，并把近似与上面 $d = 4$ 和 $d = 8$ 处绘制的未缩放熵作比较。
   :exlabel:`ex_attention-scoring-entropy-of-random-scores`

1. [code] **接近零的加性分数。** ● 加性分数
   :eqref:`eq_additive-attn` 在 $\tanh$ 内部把投影后的查询与投影后的键相加。
    1. 把 $\tanh$ 换成恒等函数，证明此时权重不依赖于查询。
    1. 在零附近把 $\tanh$ 展开到三阶，找出权重依赖查询的最低阶项，并说明当 $\mathbf{W}_q$ 与
       $\mathbf{W}_k$ 都乘以一个小因子 $\epsilon$ 时这种依赖如何缩放。
    1. 在 $\mathbb{R}^8$ 中对 $3$ 个查询、$6$ 个键实现加性分数，元素取标准正态、隐藏宽度
       $r = 16$，按各自输入宽度的平方根归一的标准正态元素抽取 $\mathbf{W}_q$、$\mathbf{W}_k$ 和
       $\mathbf{w}_v$。把 $\mathbf{W}_q$ 与 $\mathbf{W}_k$ 乘以 $\epsilon \in \{1, 0.3, 0.1, 0.03\}$，
       测量三个查询权重行之间最大差异（在多次抽取上平均），检验你推导的缩放。对这些缩放中的哪些，
       权重对查询有可观的依赖？
   :exlabel:`ex_attention-scoring-additive-near-zero`

1. [code] **对齐变体。** ● :numref:`subsec_learned-alignment` 中的 `ToyAligner`
   每个输出位置一个可学习查询，键携带词元与位置，从而学会置换 $\pi$。
    1. 从键中去掉 one-hot 位置，使它们只依赖词元。在训练之前预测：输出位置 $j$ 是否仍能把权重放在
       $\pi(j)$ 上，模型大致能到达什么准确率；然后训练它并比较。把结果与 :numref:`subsec_cross-attention-alignment`
       的字母联系起来。
    1. 把分数换成加性规则 :eqref:`eq_additive-attn`，比较两个模型到达 $99\%$ 准确率所需的步数。
       训练之前，用练习 :exref:`ex_attention-scoring-additive-near-zero` 预测当加性模型的投影以小值
       初始化时它如何起步，并检验预测。
    1. 给查询和键宽度 $d \in \{16, 256, 1024\}$，标准正态初始化，在有与没有 $1/\sqrt{d}$ 因子
       两种情况下训练。把训练曲线与初始化时权重的熵联系起来。
    1. 证明 `ToyAligner` 学不会依赖词元的重排，例如只在第一个词元属于词表某个指定子集时才交换两个相邻词元。
       （提示：它的分数是一个所有位置共享的词元项加一个位置项；比较两个邻居的分数。）说明查询或键
       需要依赖什么。

[Discussions](https://d2l.discourse.group/t/36769)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §10.2]{.kicker}

注意力打分函数、缩放点积与掩码<br>**点积 vs. 加性打分 · 1/√d 方差缩放 · softmax 雅可比 · 布尔掩码代数 · 学得的对齐**
:::
:::

::: {.slide title="可训练注意力层的两个要求"}
[Motivation]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 快速、可学的打分（$n^2$ 对）：** 一个读取 $n = 1{,}024$ 个词元的注意力头每层要评估
  $1{,}024^2 = 1{,}048{,}576$ 个查询—键对；打分规则 $a(\mathbf{q}, \mathbf{k})$ 必须直接映射到稠密 GPU 矩阵乘法硬件上。
- **2. 排除无效对（掩码）：** 填充的小批量含 `<blank>` 词元，因果语言模型必须屏蔽
  $n(n-1)/2 = 523{,}776$ 个未来对，使位置 $t$ 不能偷看词元 $> t$。
:::

::: {.col .fig .big}
@fig:ch10-attn-score-two-reqs
:::
:::
:::

::: {.slide title="从高斯距离到点积分数"}
[Deriving the Score]{.kicker}

::: {.cols .vc}
::: {.col}
- **高斯距离展开：**
  $$-\frac{1}{2}\|\mathbf{q} - \mathbf{k}_i\|^2 = \mathbf{q}^\top \mathbf{k}_i - \frac{1}{2}\|\mathbf{k}_i\|^2 - \frac{1}{2}\|\mathbf{q}\|^2$$
- **查询范数消去：** 因为 $-\frac{1}{2}\|\mathbf{q}\|^2$ 对所有键 $i$ 都是常数，softmax 的平移不变性把它消去。
- **键长度作为先验：** 去掉 $-\frac{1}{2}\|\mathbf{k}_i\|^2$ 得到 $a(\mathbf{q}, \mathbf{k}_i) = \mathbf{q}^\top \mathbf{k}_i$，
  使 $\|\mathbf{k}_i\|$ 能充当乘法显著性先验。
:::

::: {.col .fig}
@fig:ch10-attn-score-gaussian-to-dot
:::
:::
:::

::: {.slide title="加性（MLP）打分与点积打分"}
[Hardware Efficiency]{.kicker}

::: {.cols .vc}
::: {.col}
- **加性注意力（Bahdanau et al., 2014）：** $a_{\textrm{add}}(\mathbf{q}, \mathbf{k}) = \mathbf{w}_v^\top \tanh(\mathbf{W}_q \mathbf{q} + \mathbf{W}_k \mathbf{k})$ 会物化一个三维 $(n, m, r)$ 中间激活张量。
- **小权重隐患：** 在 $0$ 附近 $\tanh(u) \approx u$ 是线性的，于是查询项 $\mathbf{W}_q\mathbf{q}$ 在 softmax 中跨键相互抵消。
- **缩放点积（$\mathbf{Q}\mathbf{K}^\top / \sqrt{d}$）：** 一次 Tensor Core GEMM 算出全部 $n \times m$ 个分数，
  并把所有尺度下的 $\mathbf{q}$ 与 $\mathbf{k}$ 双线性地耦合。
:::

::: {.col .fig .big}
@fig:ch10-attn-score-additive-vs-dot
:::
:::
:::

::: {.slide title="为什么未缩放的点积按 $\sqrt{d}$ 增长"}
[Variance Calibration]{.kicker}

::: {.cols .vc}
::: {.col}
- **方差线性增长：** 对独立、单位方差的坐标 $q_j, k_j$：
  $$\mathbb{E}[\mathbf{q}^\top \mathbf{k}] = 0, \qquad \textrm{Var}(\mathbf{q}^\top \mathbf{k}) = d$$
- **散布扩大：** 未缩放的点积标准差为 $\sqrt{d}$（$d = 64$ 时为 $8$；$d = 512$ 时为 $22.6$），把 softmax 推向饱和。
- **自动温度（$1/\sqrt{d}$）：** 除以 $\sqrt{d}$ 在所有头宽 $d$ 上恢复单位分数方差。
:::

::: {.col .fig}
@fig:ch10-attn-score-variance-scaling
:::
:::
:::

::: {.slide title="手算示例：缩放点积逐步推演"}
[Step-by-Step Trace]{.kicker}

::: {.cols .vc}
::: {.col}
- **设置（$d = 4$，缩放 $1/\sqrt{4} = 1/2$）：** 查询 $\mathbf{q}_1 = (2,2,0,0)$、$\mathbf{q}_2 = (0,0,2,0)$ 关注键
  $\mathbf{k}_1 = (1,1,0,0)$、$\mathbf{k}_2 = (0,0,1,1)$、$\mathbf{k}_3 = (0,0,1,-1)$。
- **正交键仍获权重：** 键 $\mathbf{k}_2, \mathbf{k}_3$ 与 $\mathbf{q}_1$ 的点积为 $0$，但 $e^0 = 1$ 仍各给 $10.7\%$ 权重。
- **缩放的效果：** 去掉 $1/2$ 缩放因子会使 $\mathbf{q}_1$ 对 $\mathbf{k}_1$ 的权重从 $0.787$ 变为 $0.965$。
:::

::: {.col .fig .big}
@fig:ch10-attn-score-worked-trace
:::
:::
:::

::: {.slide title="softmax 饱和与 softmax 雅可比"}
[Gradient Dynamics]{.kicker}

::: {.cols .vc}
::: {.col}
- **对称的 softmax 雅可比：**
  $$\frac{\partial \boldsymbol{\alpha}}{\partial \mathbf{a}} = \mathrm{diag}(\boldsymbol{\alpha}) - \boldsymbol{\alpha}\boldsymbol{\alpha}^\top$$
- **在 one-hot 角上消失：** 当 $\boldsymbol{\alpha} \to \mathbf{e}_{i^*}$ 时，每个对角项
  $\alpha_i(1 - \alpha_i) \to 0$，非对角项 $-\alpha_i \alpha_j \to 0$。
- **训练后果：** 在饱和的行中，反向传播的分数梯度 $\partial \mathcal{L} / \partial \mathbf{a}$ 消失，
  冻结未被选中的键。
:::

::: {.col .fig}
@fig:ch10-attn-score-jacobian-saturation
:::
:::
:::

::: {.slide title="跨头宽测量熵坍缩"}
[Empirical Verification]{.kicker}

::: {.cols .vc}
::: {.col}
- **实验设置：** $2{,}048$ 个标准正态查询在宽度 $d \in \{4, \ldots, 512\}$ 上各关注 $m = 64$ 个标准正态键。
- **缩放不变性：** 乘以 $1/\sqrt{d}$ 时，权重熵在所有宽度上保持在 $\log 64 - \frac{1}{2} \approx 3.66$ 奈特附近
  （有效池约 $39$ 个键）。
- **未缩放坍缩：** 不乘 $1/\sqrt{d}$ 时，到 $d = 512$ 熵跌至约 $0.2$ 奈特，在一次梯度更新之前就几乎变成 one-hot。
:::

::: {.col .fig}
@!attention-scoring-score-variance-and-the-1-sqrt-d-factor-1
:::
:::
:::

::: {.slide title="最大权重与雅可比范数随维度 $d$ 的变化"}
[Quantitative Diagnostics]{.kicker}

比较平均最大权重 $\max_i \alpha_i$ 与平均 Frobenius 范数 $\|\mathrm{diag}(\boldsymbol{\alpha}) - \boldsymbol{\alpha}\boldsymbol{\alpha}^\top\|_F$，
可以确认 $1/\sqrt{d}$ 如何稳定梯度：

@!attention-scoring-softmax-saturation-and-the-1-sqrt-d-factor-2

::: {.d2l-note}
为什么未缩放的雅可比范数从 $d = 4$（约 $0.26$）升到 $d = 16$（约 $0.29$）然后又下降？
当权重在 $k = 2$ 个竞争键之间均分时 $\|\mathbf{J}\|_F$ 最大（$\|\mathbf{J}\|_F = 1/2$），
这种情况会在权重从均匀（$m = 64$）向 one-hot（$k = 1$）转变的过程中短暂出现。
:::
:::

::: {.slide title="为什么序列模型需要布尔注意力掩码"}
[Attention Masking]{.kicker}

稠密的 GPU 矩阵乘法一次性评估全部 $n \times m$ 个查询—键对，因此结构约束通过在 softmax 归一化之前
掩掉被禁的对来强制施行：

::: {.cols}
::: {.col}
- **1. 填充掩码（变长批量）：** 当长度为 $2, 3, 4$ 的序列用 `<blank>` 词元填充以共享一个
  `(batch, 4)` 张量时，任何查询都不应读取任何 `<blank>` 键。
- 广播形状 `(batch, 1, keys)` 把同样的有效键前缀应用到序列中每个查询。
:::

::: {.col}
- **2. 因果掩码（自回归解码）：** 当从位置 $\le t$ 预测词元 $t + 1$ 时，查询 $i$ 只能关注键 $j$，
  且仅当 $j \le i$。
- 形状 `(queries, keys)` 的下三角布尔矩阵排除全部 $n(n-1)/2$ 个上三角未来对。
:::
:::
:::

::: {.slide title="陷阱：为带掩码 softmax 选择填充值"}
[Floating-Point Hazards]{.kicker}

::: {.cols .vc}
::: {.col}
- **硬编码 `-1e6`：** 会溢出 `float16`（其最大有限值为 $65{,}504$）。
- **字面值 `-inf`：** 对任何完全掩码的行（`all False`），行最大值为 $-\infty$，于是最大值减法
  求出 $-\infty - (-\infty) = \mathrm{NaN}$，并污染下一层 GEMM 的每个词元。
- **`finfo(dtype).min` + 置零：** 在 `float16`、`bfloat16` 和 `float32` 中把被排除的指数下溢为 `0.0`，
  同时 `where(mask.any(-1))` 干净地置零空行。
:::

::: {.col .fig .big}
@fig:ch10-attn-score-mask-fill-hazards
:::
:::
:::

::: {.slide title="实现安全的带掩码 softmax 与填充掩码"}
[Implementation]{.kicker}

`masked_softmax` 用 `finfo(X.dtype).min` 填充被排除的条目，并显式置零任何没有有效键的查询行：

@attention-scoring-the-masked-softmax-operation-1

@attention-scoring-the-masked-softmax-operation-2
:::

::: {.slide title="通过布尔代数（逻辑与）组合掩码"}
[Mask Composition]{.kicker}

::: {.cols .vc}
::: {.col}
- **合取规则：** 当多个约束同时生效时，查询 $i$ 关注键 $j$ 当且仅当*每个*约束都允许 $(i, j)$：
  $$\texttt{mask} = \texttt{padding\_mask} \;\mathbin{\&}\; \texttt{causal\_mask}$$
- **广播交集：** `(batch, 1, n)` 的填充掩码与 `(n, n)` 的因果掩码在 `&` 下广播为 `(batch, n, n)`，干净利落。
:::

::: {.col .fig}
![填充掩码与因果掩码在广播下按逻辑与组合。](../img/mdl-attention-mask-algebra.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="可视化组合后的填充—因果掩码"}
[Mask Heatmaps]{.kicker}

::: {.cols .vc}
::: {.col}
- **填充与因果相与：** 在均匀零分数上，第 $i$ 行对 $\min(i+1, \ell_{\textrm{valid}})$ 个键求平均，
  把第二条序列在键 $3$ 处截断。
:::

::: {.col .fig}
@!attention-scoring-composing-masks
:::
:::
:::

::: {.slide title="可视化打包文档的掩码"}
[Mask Heatmaps]{.kicker}

::: {.cols .vc}
::: {.col}
- **文档打包：** 把短文档 `doc = [0,0,0, 1,1, 2]` 拼接成一行并计算
  `(doc[:, None] == doc[None, :]) & causal_mask(6)`，形成块对角因果掩码，跨文档泄漏为零。
:::

::: {.col .fig}
@!attention-scoring-composing-masks-1
:::
:::
:::

::: {.slide title="批量注意力即两次矩阵乘法"}
[Matrix Formulation]{.kicker}

::: {.cols .vc}
::: {.col}
- 把 $n$ 个查询堆叠成 $\mathbf{Q} \in \mathbb{R}^{n \times d}$，$m$ 个键堆叠成 $\mathbf{K} \in \mathbb{R}^{m \times d}$，
  $m$ 个值堆叠成 $\mathbf{V} \in \mathbb{R}^{m \times d_v}$，用两次 GEMM 完成全部 $n$ 次查找：
  $$\textrm{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \mathrm{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d}}\right)\mathbf{V} \in \mathbb{R}^{n \times d_v}$$
- **GPT-2 small 的头（$n=m=1{,}024, d=d_v=64$）：** 分数矩阵保存 $1{,}024^2 = 1{,}048{,}576$ 个浮点数
  （`float32` 中 $4\text{ MiB}$）；两次乘积开销 $4n^2 d \approx 0.27\text{ GFLOPs}$。
:::

::: {.col .fig}
![批量缩放点积注意力中的张量形状。](../img/mdl-attention-shapes.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="DotProductAttention 模块"}
[Module Implementation]{.kicker}

`DotProductAttention` 在最后两个轴上工作，并携带任何前导的批量与头轴：

@attention-scoring-the-dotproductattention-class-1
:::

::: {.slide title="在代码中验证手算结果"}
[Sanity Check]{.kicker}

把手算示例中的两个 $4\text{D}$ 查询和三个 $4\text{D}$ 键传入 `DotProductAttention`，
即可复现我们精确手算的权重与输出：

@attention-scoring-the-dotproductattention-class-2

::: {.d2l-note}
在大规模训练之前，先在小输入上、用已知闭式 softmax 输出的自定义注意力与掩码模块做验证。
:::
:::

::: {.slide title="仅靠内容匹配能做什么、不能做什么"}
[Content-Only Lookup]{.kicker}

::: {.cols .vc}
::: {.col}
- 给 `"attention"` 与 `"translation"` 中每个不同字母分配随机嵌入 $\mathbf{e} \in \mathbb{R}^{32}$
  （相同字母得分约 $\sqrt{32} \approx 5.7$；不同字母得分约 $0 \pm 1$）：
- **唯一匹配（`i`、`o`）：** 几乎 $100\%$ 的权重集中在自己的对应字母上。
- **重复匹配（`a`、`t`、`n`）：** 把权重*均分*到所有副本上——仅凭内容无法区分位置。
- **未匹配的查询（`e`）：** 被迫和为 $1$，把质量散布到随机键上（催生了 LLM 中的**注意力汇聚**）。
:::

::: {.col .fig}
@!multihead-attention-an-alignment-you-can-read
:::
:::
:::

::: {.slide title="端到端学习序列对齐"}
[Learned Alignment]{.kicker}

仅凭输出监督，梯度下降能发现词的重排吗？在 `ToyAligner` 中，输出位置 $j$ 必须复制源词元 $\pi(j)$，
其中 $\pi = (0, 1, 2, 4, 3, 5, 6, 7)$ 交换位置 $3$ 与 $4$：

- **模型架构：** 每个输出位置 $j$ 持有一个可训练查询 $\mathbf{q}_j \in \mathbb{R}^{16}$。
- **带位置的键：** 源位置 $i$ 把自己的 one-hot 词元（$16\text{D}$）与 one-hot 位置（$8\text{D}$）
  拼接后，再乘以 $\mathbf{W}_k \in \mathbb{R}^{24 \times 16}$。
- **值：** one-hot 源词元，因此注意力输出直接给出预测词元分布。
:::

::: {.slide title="端到端学习序列对齐（续）"}
[Learned Alignment]{.kicker}

`ToyAligner` 构造带位置的键，并让 `DotProductAttention` 读出 one-hot 值：

@attention-scoring-attention-as-learned-alignment-1
:::

::: {.slide title="ToyAligner 中置换矩阵的出现"}
[Training Results]{.kicker}

::: {.cols .vc}
::: {.col}
- 在随机序列上最小化负对数似然 $100$ 步 Adam 后，三次运行全部达到 $100\%$ 测试准确率，并平均把超过
  $99\%$ 的权重放在 $\pi(j)$ 上：
- 即使源词元重复，学得的键投影仍把每个查询干净地路由到 $\pi(j)$，表现为位置 $3$ 与 $4$ 处的对角交换
  （从 $0$ 计数）。
:::

::: {.col .fig}
@!attention-scoring-attention-as-learned-alignment-4
:::
:::
:::

::: {.slide title="概念检查：缩放、掩码与变换不变性"}
[Check Your Understanding]{.kicker}

检验你对缩放点积打分与布尔掩码的理解：

1. **无缩放时的分数比：** 在宽度为 $d = 64$ 的头中，两个键在原始点积分数上相差一个标准差
   （$\Delta = \sqrt{64} = 8$）。不除以 $1/\sqrt{d}$ 与除以 $1/\sqrt{d}$ 时，它们的 softmax 权重之比分别是多少？
2. **仿射键偏差的不变性：** 设键由仿射层 $\mathbf{k}_i = \mathbf{W}_k \mathbf{y}_i + \mathbf{b}_k$ 产生。
   为什么在点积注意力中偏置向量 $\mathbf{b}_k$ 的梯度为零（$\nabla_{\mathbf{b}_k} \mathcal{L} = \mathbf{0}$）？
3. **组合窗口 + 填充的隐患：** 设序列 $2$ 在填充长度为 $6$ 的张量中有效长度为 $3$，我们施加
   `padding_mask & sliding_window(w=2)`。查询位置 $i = 5$ 的掩码行会发生什么？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **未缩放：** $e^8 \approx 2{,}981 : 1$。**按 $1/\sqrt{64} = 1/8$ 缩放：** $\Delta' = 1$，给出 $e^1 \approx 2.72 : 1$。
2. 展开 $\mathbf{q}^\top(\mathbf{W}_k\mathbf{y}_i + \mathbf{b}_k) = \mathbf{q}^\top\mathbf{W}_k\mathbf{y}_i + \mathbf{q}^\top\mathbf{b}_k$ 表明
   $\mathbf{q}^\top\mathbf{b}_k$ 与键下标 $i$ 无关，于是 softmax 的平移不变性把它完全消去。
3. **行 $i = 5$ 完全为空（`all False`）。** 窗口允许键 $\{4, 5\}$，填充允许 $\{0, 1, 2\}$，
   交集为 $\emptyset$——这正是 `masked_softmax` 必须安全置零空行的原因。
:::
:::

::: {.slide title="小结：注意力打分与掩码"}
[Key Takeaways]{.kicker}

::: {.cols .vc}
::: {.col}
- **缩放点积（$\mathbf{q}^\top\mathbf{k} / \sqrt{d}$）：** 一次 GEMM（$2nmd$ FLOPs）算出全部 $n \times m$ 对，
  同时保持 $\textrm{Var}(a) = 1$，使 softmax 雅可比 $\mathrm{diag}(\boldsymbol{\alpha}) - \boldsymbol{\alpha}\boldsymbol{\alpha}^\top$ 永不消失。
- **加性打分：** 通过 $\mathbf{w}_v^\top \tanh(\mathbf{W}_q\mathbf{q} + \mathbf{W}_k\mathbf{k})$ 处理 $d_q \neq d_k$，
  内存开销 $O(nmr)$。
- **安全的掩码代数：** 用布尔 `&` 组合填充掩码与因果掩码，并在 softmax 之前填充被禁的分数。
:::

::: {.col .fig .big}
@fig:ch10-attn-score-summary
:::
:::
:::
