# 查询、键与值
:label:`sec_queries-keys-values`

循环神经网络（:numref:`sec_rnn`）在还不知道后来的预测需要哪些细节之前，就把所读的一切压缩成固定大小的状态向量。例如，隐维 768 的循环模型读 1,024 个 token，必须把全部 1,024 个位置概括成 768 个数字。

数据库通过逐字存储记录、只在查询到达时才决定检索什么，来避免过早压缩。然而精确的数据库查找是不连续的：给定键--值对 $\mathcal{D}=\{(2,10),(5,20)\}$，精确查询 $q=5$ 返回 $20$，而 $q=4$ 匹配不到任何键。要用梯度下降训练，我们用*软*查找取代硬查找——对每个键打分（例如按负平方距离 $a(q,k)=-(q-k)^2$）——再经 softmax 把分数转成凸权重。在 $q=4$ 处，键 $2$ 与 $5$ 的分数为 $-4$ 与 $-1$，权重为 $e^{-4}/(e^{-4}+e^{-1}) \approx 0.05$ 与 $0.95$，加权值为 $0.05 \cdot 10 + 0.95 \cdot 20 \approx 19.5$。输出随查询平滑变化，可扩展到任意数量的存储记录，且查询前无需固定大小的瓶颈。

这一可微分的键--值查找就是*注意力机制* :cite:`Bahdanau.Cho.Bengio.2014`。我们先为向量查询、键、值建立注意力池化的形式，再考察它的经典非参数前身——Nadaraya–Watson 核回归，其中单个带宽参数控制查找的锐度。

```{.python .input #queries-keys-values-queries-keys-and-values}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #queries-keys-values-queries-keys-and-values}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 注意力作为可微分查找

设 $\mathcal{D} \stackrel{\textrm{def}}{=} \{(\mathbf{k}_1, \mathbf{v}_1),
\ldots, (\mathbf{k}_m, \mathbf{v}_m)\}$ 为 $m$ 个键--值对的数据库，键
$\mathbf{k}_i \in \mathbb{R}^{d}$、值 $\mathbf{v}_i \in \mathbb{R}^{d_v}$。给定查询
$\mathbf{q} \in \mathbb{R}^{d}$，*注意力池化*返回值的加权和：

$$\textrm{Attention}(\mathbf{q}, \mathcal{D}) \stackrel{\textrm{def}}{=} \sum_{i=1}^m \alpha(\mathbf{q}, \mathbf{k}_i) \mathbf{v}_i,$$
:eqlabel:`eq_attention_pooling`

其中 $\alpha(\mathbf{q},\mathbf{k}_i) \ge 0$ 且 $\sum_{i=1}^m
\alpha(\mathbf{q},\mathbf{k}_i) = 1$。因此输出是值的凸组合，介于精确查找（one-hot 权重向量）与平均池化（均匀权重 $1/m$）之间插值。

要把任意实值兼容性分数 $a(\mathbf{q}, \mathbf{k}_i)$ 映射为凸权重，我们施加 softmax 函数（:numref:`sec_softmax`）：

$$\alpha(\mathbf{q}, \mathbf{k}_i) = \frac{\exp(a(\mathbf{q}, \mathbf{k}_i))}{\sum_j \exp(a(\mathbf{q}, \mathbf{k}_j))}.$$
:eqlabel:`eq_softmax_attention`

由于 $\alpha_i = 1 / \big(1 + \sum_{j \neq i} e^{a_j - a_i}\big)$，权重只依赖分数差 $a_j - a_i$，对全部键加同一常数不变。softmax 与线性组合都对 $\mathbf{q}$、$\mathbf{k}_i$、$\mathbf{v}_i$ 可微。

作为具体的向量例子，取 $a(\mathbf{q}, \mathbf{k}) = -\|\mathbf{q}
- \mathbf{k}\|^2$，查询 $\mathbf{q} = (1, 1)$，键 $\mathbf{k}_1 = (1,
1)$、$\mathbf{k}_2 = (2, 1)$、$\mathbf{k}_3 = (0, 0)$，值
$\mathbf{v}_1 = (1, 3)$、$\mathbf{v}_2 = (0, 0)$、$\mathbf{v}_3 = (4, 1)$。
分数为 $0$、$-1$、$-2$，softmax 权重为
$(1, e^{-1}, e^{-2}) / (1 + e^{-1} + e^{-2}) \approx (0.67, 0.24, 0.09)$，输出

$$\mathbf{o} = 0.67\,(1, 3) + 0.24\,(0, 0) + 0.09\,(4, 1) \approx (1.0, 2.1).$$

注意 :numref:`fig_qkv` 所示的两个性质。其一，尽管 $\mathbf{k}_1$ 与 $\mathbf{q}$ 完全匹配，它也只得到三分之二的权重；把分数乘以 $10$（变为 $0, -10, -20$）会把 $99.995\%$ 的权重集中在 $\mathbf{k}_1$ 上。因此分数的大小决定 softmax 承诺得多尖锐。其二，尽管 $\mathbf{v}_2 = (0, 0)$ 对求和贡献为零，它那 $0.24$ 的权重仍通过稀释其他值把输出拉向原点。

![三个键--值对中查询 $\mathbf{q} = (1, 1)$ 的软查找，键为 $(1, 1)$、$(2, 1)$、$(0, 0)$，值为 $(1, 3)$、$(0, 0)$、$(4, 1)$。分数 $s_i = -\|\mathbf{q} - \mathbf{k}_i\|^2$ 经 softmax 变为和为 1 的权重 $\alpha_i$（左），输出 $\mathbf{o} \approx (1.0, 2.1)$ 是值的加权和，即以值为顶点的三角形内部的一点（右）。](../img/mdl-attention-soft-lookup.svg)
:label:`fig_qkv`

注意力规则 :eqref:`eq_attention_pooling` 对任意数量的记录 $m$ 同样适用，使单层能处理任意长度的序列而不把它们压缩成固定大小状态。代价转移到内存：宽度 768 的循环层只保留 768 个数，而 GPT-2 small 的一个 12 头注意力层（$d = 64$ 每头）在 1,024 个 token 上每头存储 $2 \times 1{,}024 \times 64 = 131{,}072$ 个键与值条目，全部 12 头合计约 $1.6 \times 10^6$ 个数。

## 固定核的注意力池化
:label:`sec_attention-pooling`

远早于深度学习，*Nadaraya–Watson 核回归* :cite:`Nadaraya.1964,Watson.1964` 就用 :eqref:`eq_attention_pooling` 做非参数回归：把训练输入当键、训练标签当值、固定相似度核当打分规则。

### 核与 Nadaraya–Watson 估计量

给定非负相似度核 $K(\mathbf{q}, \mathbf{k})$，例如带*带宽* $\sigma > 0$ 的高斯核，

$$K(\mathbf{q}, \mathbf{k}) = \exp\left(-\frac{\|\mathbf{q} - \mathbf{k}\|^2}{2\sigma^2}\right),$$

normalizing across keys yields the *Nadaraya--Watson estimator*:

$$f(\mathbf{q}) = \sum_i \mathbf{v}_i \frac{K(\mathbf{q}, \mathbf{k}_i)}{\sum_j K(\mathbf{q}, \mathbf{k}_j)}.$$
:eqlabel:`eq_nadaraya-watson`

For any strictly positive kernel, :eqref:`eq_nadaraya-watson` is softmax
attention :eqref:`eq_softmax_attention` with score $a(\mathbf{q}, \mathbf{k})
= \log K(\mathbf{q}, \mathbf{k})$. For the Gaussian kernel, $a(\mathbf{q},
\mathbf{k}) = -\|\mathbf{q} - \mathbf{k}\|^2 / (2\sigma^2)$, which recovers
our opening example when $2\sigma^2 = 1$. Under regularity conditions on the
density and target function, as $m \to \infty$ and $\sigma \to 0$ at an
appropriate rate, $f(\mathbf{q})$ converges to the conditional expectation
$\mathbb{E}[y \mid \mathbf{q}]$ :cite:`mack1982weak`.

### The Bandwidth

To see how the bandwidth $\sigma$ controls the estimator, we draw $n = 40$
noisy training observations from $y = 2\sin(x) + x + \epsilon$ with $\epsilon
\sim \mathcal{N}(0, 1)$ on $[0, 5)$ and evaluate predictions on a dense grid.

```{.python .input #queries-keys-values-nadaraya-watson-regression-in-action-1}
%%tab pytorch
n = 40
x_train, _ = torch.sort(torch.rand(n) * 5)
y_train = 2 * torch.sin(x_train) + x_train + torch.randn(n)
x_val = torch.arange(0, 5, 0.1)
y_val = 2 * torch.sin(x_val) + x_val
```

```{.python .input #queries-keys-values-nadaraya-watson-regression-in-action-1}
%%tab jax
n = 40
x_train = jnp.sort(jax.random.uniform(d2l.get_key(), (n,)) * 5)
y_train = (2 * jnp.sin(x_train) + x_train
           + jax.random.normal(d2l.get_key(), (n,)))
x_val = jnp.arange(0, 5, 0.1)
y_val = 2 * jnp.sin(x_val) + x_val
```

这一实现计算全部两两查询--键距离、施加高斯核、对每个查询行归一化、再乘以 `y_train`。

```{.python .input #queries-keys-values-nadaraya-watson-regression-in-action-2}
%%tab pytorch, jax
def nadaraya_watson(x_train, y_train, x_val, sigma):
    dists = x_val[:, None] - x_train[None, :]  # (queries, keys)
    k = d2l.exp(-dists**2 / (2 * sigma**2))
    attention_w = k / k.sum(1, keepdims=True)  # Normalize over the keys
    return attention_w @ y_train, attention_w
```

当 $\sigma \to 0$ 时，全部权重集中在最近的训练点（1 近邻插值）；当 $\sigma \to \infty$ 时，各权重趋近 $1/n$（全局样本均值）。下面我们绘制 $\sigma \in \{0.1, 0.5, 2.0\}$。

```{.python .input #queries-keys-values-nadaraya-watson-regression-1}
%%tab pytorch, jax
sigmas = (0.1, 0.5, 2.0)
estimates = [nadaraya_watson(x_train, y_train, x_val, s)[0] for s in sigmas]
d2l.plot([x_val] * 4 + [x_train], estimates + [y_val, y_train], 'x', 'y',
         legend=[rf'$\sigma$ = {s:g}' for s in sigmas] + ['truth'],
         fmts=('-', 'm--', 'g-.', 'k:', 'C7o'), ylim=(-2.5, 9),
         figsize=(5, 3), legend_loc='upper left')
```

窄带宽（$\sigma = 0.1$）过拟合单个带噪标签，宽带宽（$\sigma = 2.0$）过度平滑成水平线。中间值 $\sigma = 0.5$ 除边界附近（那里所有邻居都在一侧）外紧密跟踪真实曲线。实践中 $\sigma$ 可由留一交叉验证选择，只需把权重矩阵的对角清零再对行重新归一化（习题 :exref:`ex_queries-keys-values-learned-metric`）。

更广泛地说，$1/\sigma^2$ 作为逆温度，在 softmax 之前乘在原始分数 $-\tfrac{1}{2}(q - k)^2$ 上。放大分数会拉开两两差距、把 softmax 驱向 one-hot 查找；缩小分数会压缩差距、把 softmax 驱向均匀平均。我们将在点积注意力（:numref:`sec_attention-scoring-functions`）中看到同样的温度缩放。

## 注意力权重作为诊断

由于注意力矩阵 $\mathbf{A}$ 的每一行都是键上的概率分布，把 $\mathbf{A}$ 画成热力图即可显示每个查询查阅了哪些键。

```{.python .input #queries-keys-values-nadaraya-watson-regression-in-action-3}
%%tab pytorch, jax
w_narrow, w_wide = (nadaraya_watson(x_train, y_train, x_val, s)[1]
                    for s in (0.1, 2.0))
# show_heatmaps takes (rows of panels, columns of panels, queries, keys)
d2l.show_heatmaps(d2l.stack([w_narrow, w_wide])[None],
                  xlabel='training inputs (keys)',
                  ylabel='test inputs (queries)',
                  titles=[r'$\sigma$ = 0.1', r'$\sigma$ = 2'],
                  figsize=(7, 3), cbar='each')
```

在 $\sigma = 0.1$ 处，权重集中在最近训练输入周围的一条窄对角带内；在 $\sigma = 2.0$ 处，权重在整个数据集上广泛铺开：没有权重超过均匀值 $1/40 = 0.025$ 的约两倍；最大的约 $0.05$ 属于处于边缘的查询，其远处键仍只得到约 $0.002$。

在深度网络中检视注意力热力图时要注意两点：

1. **权重显示层看向哪里，而非它传输什么：** 即使某个值的向量为零（如我们向量例子中的 $\mathbf{v}_2 = (0, 0)$）或位于下游投影的零空间中，键仍可得到很大的注意力权重。验证一个头的因果角色需要干预实验（:numref:`sec_what-attention-computes`）。
2. **固定核强制静态相似度度量：** 在 :eqref:`eq_nadaraya-watson` 中，每个查询使用输入空间中同样的欧几里得距离。然而在序列建模中，相关性依赖上下文与任务——一个动词可能需要它数 token 之前的句法主语。因此可学习的注意力层在打分之前先把输入投影到可训练的查询、键、值空间。

## 小结

注意力池化计算值向量的凸组合 $\sum_i \alpha(\mathbf{q}, \mathbf{k}_i)\mathbf{v}_i$，其 softmax 权重 $\alpha(\mathbf{q}, \mathbf{k}_i)$ 在精确字典查找与均匀平均池化之间平滑插值。与固定大小的循环状态不同，注意力用一条与对数量 $m$ 无关的规则直接访问全部存储的键--值对，而工作内存随 $m$ 线性增长。Nadaraya–Watson 核回归对应于固定欧几里得相似度核的注意力池化，其带宽 $\sigma$ 作为 softmax 温度支配偏差--方差权衡。尽管注意力热力图可视化查询--键对齐，但要超越固定输入空间距离，仍需要可训练投影与学到的打分函数。

## Exercises

1. **两个值的平均。** 设键 $\mathbf{k}_1, \ldots, \mathbf{k}_m$ 标准正交，得分 $a(\mathbf{q}, \mathbf{k}) = \mathbf{q}^\top \mathbf{k}$，权重取 :eqref:`eq_softmax_attention`。
    1. 对查询 $\mathbf{q} = c\,(\mathbf{k}_a + \mathbf{k}_b)$（$c > 0$），算出全部 $m$ 个权重，并证明当 $c \to \infty$ 时输出趋于 $\tfrac{1}{2}(\mathbf{v}_a + \mathbf{v}_b)$。
    1. 当 $m = 10$ 时，$c$ 需多大才能使选中的两个键合计至少得到 99% 的总权重？
    1. 现在设键正交且 $\|\mathbf{k}_b\| = 2\,\|\mathbf{k}_a\|$。找出仍能平均 $\mathbf{v}_a$ 与 $\mathbf{v}_b$ 的查询，并说明当 $c \to \infty$ 时 $\mathbf{q} = c\,(\mathbf{k}_a + \mathbf{k}_b)$ 返回什么。

    *改编自斯坦福 CS224N，
    [作业 4](https://web.stanford.edu/class/cs224n/assignments_w25/a4.pdf)，
    第 1(b)、1(c) 题。*

1. [code] **有效键数。** 对单个查询的权重 $\alpha_i(q)$，定义有效键数
   $n_{\textrm{eff}}(q) = 1 / \sum_i \alpha_i(q)^2$。
    1. 设值 $y_i = g(x_i) + \epsilon_i$，噪声独立、方差 $s^2$，键固定。证明 :eqref:`eq_nadaraya-watson` 在 $q$ 处的估计方差为 $s^2 / n_{\textrm{eff}}(q)$。
    1. 从 `nadaraya_watson` 返回的权重，对 `sigmas` 中每个带宽算出 `x_val` 中每个查询的 $n_{\textrm{eff}}$，并绘制三条曲线。再在 `x_train` 固定下把 `y_train` 的噪声重画 200 次，把每个查询处估计的标准差与 $1 / \sqrt{n_{\textrm{eff}}(q)}$ 比较。

1. [code] **The gradient of attention.** ● Suppose that $a(\mathbf{q},
   \mathbf{k}_i) = \mathbf{q}^\top \mathbf{k}_i$ and that $\mathbf{k}_i =
   \mathbf{v}_i$ for $i = 1, \ldots, m$. Denote by $p(\mathbf{k}_i;
   \mathbf{q})$ the distribution over keys defined by the softmax
   normalization :eqref:`eq_softmax_attention`.
    1. Prove that
       $$\nabla_{\mathbf{q}} \mathop{\textrm{Attention}}(\mathbf{q}, \mathcal{D}) = \textrm{Cov}_{p(\mathbf{k}_i; \mathbf{q})}[\mathbf{k}_i].$$
    1. Conclude that this Jacobian is positive semidefinite, and determine
       for which databases it is the zero matrix.
    1. Let $\mathbf{q} = c\,\mathbf{u}$ for a fixed direction $\mathbf{u}$
       for which exactly one key attains the largest score
       $\mathbf{u}^\top \mathbf{k}_i$. Find the limit of the Jacobian as
       $c \to \infty$, and state what it implies for training the query by
       gradient descent.
    1. Verify the identity and the limit with automatic differentiation on
       a random database with $m = 8$ and $d = 4$.

1. [code] **Soft lookup as retrieval.** ● Build a database of $m$ keys
   drawn uniformly from the unit sphere in $\mathbb{R}^{16}$, with value
   $\mathbf{v}_i$ the one-hot indicator of index $i$, and weight them with
   the Gaussian kernel of bandwidth $\sigma$ normalized as
   in :eqref:`eq_nadaraya-watson`, so that the output is the vector of
   weights. Query with a noisy copy $\mathbf{q} = \mathbf{k}_i +
   \boldsymbol{\epsilon}$ of a stored key, with $\boldsymbol{\epsilon} \sim
   \mathcal{N}(\mathbf{0}, \tau^2 \mathbf{I})$.
    1. Show that the largest weight goes to the key nearest the query for
       every $\sigma > 0$, so the bandwidth does not affect which index
       wins. It does affect how much of the weight the winner takes.
    1. Without noise, the weight on the correct key is
       $$\alpha_i = \frac{1}{1 + \sum_{j \neq i} \exp\big(-\|\mathbf{k}_i - \mathbf{k}_j\|^2 / 2\sigma^2\big)}.$$
       Approximate $\mathbf{k}_i^\top \mathbf{k}_j \approx 0$ for random
       unit vectors, so that $\|\mathbf{k}_i - \mathbf{k}_j\|^2 \approx 2$,
       and derive the bandwidth at which $\alpha_i$ falls to $0.9$ for
       $m = 20$ and for $m = 200$. How must $\sigma$ shrink as $m$ grows?
    1. A lookup whose output the next layer can use needs most of the
       weight on one key, not merely the largest share. Call the query
       retrieved when $\alpha_i \geq 0.5$. Sweep $\tau$ from $0$ to $1$ at
       $m = 20$ and $m = 200$, with the bandwidth from (b) for each $m$,
       and plot the retrieval accuracy against $\tau$. Compute the weights as the softmax
       :eqref:`eq_softmax_attention` of the scores
       $-\|\mathbf{q} - \mathbf{k}_j\|^2 / 2\sigma^2$. Explain why a larger
       $m$ lowers the accuracy at fixed $\tau$ although the distance from
       the query to the correct key is unchanged.

1. [extended] **学到的度量。** ● 带学习距离的核回归 :cite:`Weinberger.Tesauro.2007` 用学到的相似度取代 :eqref:`eq_nadaraya-watson` 的固定相似度。从 $[0, 5]^5$ 均匀抽取 $n = 200$ 个输入 $\mathbf{x}_i$，标签 $y_i = 2\sin(x_{i1}) + x_{i1} + \epsilon_i$ 带标准高斯噪声，使只有第一个坐标起作用。用
   $$a(\mathbf{q}, \mathbf{k}) = -\tfrac{1}{2} \|\mathbf{W}(\mathbf{q} - \mathbf{k})\|^2, \qquad \mathbf{W} = \textrm{diag}(w_1, \ldots, w_5),$$
   按 :eqref:`eq_softmax_attention` 归一化，并把 $\mathbf{W}$ 拟合到留一误差（在 $\mathbf{x}_i$ 处的估计排除对 $(\mathbf{x}_i, y_i)$）。在 $1000$ 个新输入上相对无噪函数度量测试误差。
    1. 经对 $\sigma$ 的网格搜索拟合各向同性核 $w_1 = \cdots = w_5 = 1/\sigma$。
    1. 从各向同性解出发，用梯度下降拟合五个尺度。把学到的尺度与每个坐标的重要性比较，把测试误差与各向同性核以及只用第一个坐标、最佳带宽的 oracle 比较。
    1. 把学到的与 oracle 度量的留一误差与其测试误差比较，并在 $n = 1000$ 处重复。这一结果对从有限样本学习相似度说明什么？
    1. 完整矩阵 $\mathbf{W} \in \mathbb{R}^{5 \times 5}$ 用同一线性映射映射查询与键，而可学习的注意力用分离矩阵 $\mathbf{W}_q$ 与 $\mathbf{W}_k$。说明共享映射保证、分离映射失去的得分 $a$ 的两个性质。
   :exlabel:`ex_queries-keys-values-learned-metric`

[Discussions](https://d2l.discourse.group/t/36768)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §10.1]{.kicker}

Queries, Keys, and Values: From Nonparametric Smoothing to Attention<br>**differentiable lookup · convex combinations · Nadaraya–Watson kernel regression · bandwidth as temperature**
:::
:::

::: {.slide title="为什么固定大小的循环状态会丢失早期上下文"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **具体的容量差距：** 在 GPT-2 small 规模模型（$d = 768$）读 $n = 1{,}024$ 个 token 时，token 表示持有 $1{,}024 \times 768 = 786{,}432$ 个数，而循环状态只保留 $768$ 个数。
- **过早概括：** RNN 在第 $t$ 步写出 $\mathbf{h}_t$，却不知道 token $t$ 是否会在 $900$ 步之后被需要。
- **数据库替代方案：** 在 $O(md)$ 内存中逐字存储全部 $m$ 条记录，只在**查询**到达时检索相关值。
:::

::: {.col .fig .big}
@fig:ch10-attn-qkv-state-vs-db
:::
:::
:::

::: {.slide title="为什么精确的数据库查找无法训练"}
[从硬查找到软查找]{.kicker}

::: {.cols .vc}
::: {.col}
- **不连续的硬查找：** 给定 $\mathcal{D} = \{(2, 10), (5, 20)\}$，精确查询 $q = 5$ 返回 $20$，而 $q = 4$ 匹配不到（或在中点 $q = 3.5$ 处突变）。
- **处处零梯度：** 由于分段常数的阶跃函数除跳变处外平坦，它对查询与键的导数几乎处处为零。
- **可微分松弛：** 对*每个*键与查询打分，返回全部存储值的平滑 softmax 加权平均。
:::

::: {.col .fig .big}
@fig:ch10-attn-qkv-hard-vs-soft
:::
:::
:::

::: {.slide title="实例：两条标量记录上的软查找"}
[标量软查找]{.kicker}

::: {.cols .vc}
::: {.col}
- **负平方距离打分：** 在查询 $q = 4$ 处，键 $k_1 = 2$ 与 $k_2 = 5$ 的分数为 $a_1 = -(4-2)^2 = -4$ 与 $a_2 = -(4-5)^2 = -1$。
- **经 softmax 归一化：** 取指数并除以 $e^{-4} + e^{-1}$，得权重 $\alpha_1 \approx 0.047$ 与 $\alpha_2 \approx 0.953$。
- **凸值求和：**
  $$\textrm{Attention}(q=4, \mathcal{D}) = 0.047(10) + 0.953(20) \approx 19.53$$
:::

::: {.col .fig}
@fig:ch10-attn-qkv-scalar-trace
:::
:::
:::

::: {.slide title="向量记录上注意力池化的形式化"}
[数学表述]{.kicker}

::: {.cols .vc}
::: {.col}
- **注意力池化：** 对 $m$ 条记录 $\mathcal{D} = \{(\mathbf{k}_i, \mathbf{v}_i)\}_{i=1}^m$，$\mathbf{q}, \mathbf{k}_i \in \mathbb{R}^d$、$\mathbf{v}_i \in \mathbb{R}^{d_v}$：
  $$\textrm{Attention}(\mathbf{q}, \mathcal{D}) \stackrel{\textrm{def}}{=} \sum_{i=1}^m \alpha(\mathbf{q}, \mathbf{k}_i)\,\mathbf{v}_i \in \mathbb{R}^{d_v}$$
- **单纯形约束：** $\alpha(\mathbf{q}, \mathbf{k}_i) \ge 0$ 且 $\sum_{i=1}^m \alpha(\mathbf{q}, \mathbf{k}_i) = 1$，把输出限制在 $\{\mathbf{v}_i\}$ 的凸包内。
- **插值谱：** one-hot 权重 $\mathbf{e}_{i^*}$ 恢复精确查找；均匀权重 $1/m$ 恢复平均池化。
:::

::: {.col .fig}
@fig:ch10-attn-qkv-simplex-spectrum
:::
:::
:::

::: {.slide title="从兼容性分数到 softmax 权重"}
[softmax 归一化]{.kicker}

::: {.cols .vc}
::: {.col}
- **softmax 映射：** 任意实值兼容性分数 $a(\mathbf{q}, \mathbf{k}_i) \in \mathbb{R}$ 经
  $$\alpha(\mathbf{q}, \mathbf{k}_i) = \frac{\exp(a(\mathbf{q}, \mathbf{k}_i))}{\sum_{j=1}^m \exp(a(\mathbf{q}, \mathbf{k}_j))}$$
  映射到单纯形。
- **平移不变：** 给全部分数加任意与键无关的常数 $c(\mathbf{q})$ 会被抵消，因此权重只依赖差 $a_j - a_i$。
- **数值稳定性：** 减去 $M = \max_j a_j$ 使所有指数上界为 $0$，防止溢出或 $0/0$ 下溢。
:::

::: {.col .fig}
@fig:ch10-attn-qkv-shift-invariance
:::
:::
:::

::: {.slide title="实例：平面上的向量软查找"}
[二维向量查找]{.kicker}

::: {.cols .vc}
::: {.col}
- **查询 $\mathbf{q} = (1, 1)$ 对 3 条记录：** 在 $s_i = -\|\mathbf{q} - \mathbf{k}_i\|^2$ 下，键 $(1,1)$、$(2,1)$、$(0,0)$ 的分数为 $0, -1, -2$，得到权重 $(0.67, 0.24, 0.09)$。
- **不完全承诺：** 即便精确匹配 $\mathbf{k}_1 = \mathbf{q}$，也只捕获 $67\%$ 的权重，除非把分数放大。
- **零值稀释：** 记录 2 的值为 $\mathbf{v}_2 = (0, 0)$，对求和贡献为零，却吸收 $24\%$ 的权重，把 $\mathbf{o} \approx (1.03, 2.09)$ 拉向原点。
:::

::: {.col .fig .big}
@fig:ch10-attn-qkv-vector-trace
:::
:::
:::

::: {.slide title="几何视角：存储值的凸包"}
[注意力的几何]{.kicker}

::: {.cols .vc}
::: {.col}
- **凸包不变：** 由于 $\alpha_i \ge 0$ 且 $\sum_{i=1}^m \alpha_i = 1$，输出 $\mathbf{o}$ 严格限制在 $\{\mathbf{v}_1, \ldots, \mathbf{v}_m\}$ 的凸包内（以 $(1,3)$、$(0,0)$、$(4,1)$ 为顶点的三角形）。
- **分数缩放锐化承诺：** 把所有分数乘以 $10$（变为 $0, -10, -20$）把 $99.995\%$ 的权重集中在 $\mathbf{k}_1$ 上，把 $\mathbf{o}$ 拉到顶点 $\mathbf{v}_1 = (1, 3)$。
- **不外推：** softmax 注意力在存储值之间插值，永远无法输出其凸包之外的 points。
:::

::: {.col .fig}
![Soft lookup maps scores to simplex weights and outputs a point inside the triangle of values.](../img/mdl-attention-soft-lookup.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="长度无关对比线性内存缩放"}
[系统缩放]{.kicker}

::: {.cols .vc}
::: {.col}
- **与长度无关的规则：** 注意力池化算子 $\sum_{i=1}^m \alpha(\mathbf{q}, \mathbf{k}_i)\mathbf{v}_i$ 没有与上下文长度 $m$ 绑定的参数。
- **线性键--值内存：** 在 GPT-2 small（$d = 768, H = 12, d_h = 64$）的 $m = 1{,}024$ 处，单个头存储 $2 \times 1{,}024 \times 64 = 131{,}072$ 个浮点数（12 个头合计 $1.57\text{M}$ 个浮点，对比 RNN 的 $768$）。
- **直接一跳访问：** token $m$ 经 $\alpha(\mathbf{q}_m, \mathbf{k}_1)$ 直接给 token $1$ 打分，无需循环压缩。
:::

::: {.col .fig .big}
@fig:ch10-attn-qkv-memory-scaling
:::
:::
:::

::: {.slide title="经典前身：Nadaraya–Watson 回归"}
[非参数统计（1964）]{.kicker}

远早于深度学习，Nadaraya（1964）与 Watson（1964）把非参数回归形式化为训练数据集 $\{(x_i, y_i)\}_{i=1}^n$ 上的注意力池化：

$$f(q) = \sum_{i=1}^n y_i \, \frac{K(q, x_i)}{\sum_{j=1}^n K(q, x_j)}, \qquad K(q, k) = \exp\!\left(-\frac{\|q - k\|^2}{2\sigma^2}\right)$$

- **数据库对应：** 训练输入 $x_i$ 充当**键**，训练标签 $y_i$ 充当**值**，测试位置 $q$ 充当**查询**。
- **与 softmax 注意力等价：** 对任何严格为正的核 $K(q, k) > 0$，跨键归一化 $K(q, x_i)$ 与得分 $a(q, k) = \log K(q, k) = -\|q - k\|^2 / (2\sigma^2)$ 的 softmax 注意力完全相同。
- **统计一致性：** 当 $n \to \infty$ 且带宽 $\sigma$ 以适当速率趋于 $0$ 时，$f(q)$ 收敛到真实条件期望 $\mathbb{E}[y \mid x = q]$。
:::

::: {.slide title="合成基准与向量化实现"}
[代码实现]{.kicker}

我们从 $[0, 5)$ 上 $y = 2\sin(x) + x + \epsilon$（$\epsilon \sim \mathcal{N}(0, 1)$）抽取 $n = 40$ 个带噪观测，并经广播计算全部查询--键距离：

::: {.cols .vc}
::: {.col}
- **广播的距离矩阵：** `x_val[:, None] - x_train[None, :]` 把 `(50, 1)` 与 `(1, 40)` 广播成 `(50, 40)` 的两两差 $q - k_i$ 矩阵。
- **逐行归一化：** `k / k.sum(1, keepdims=True)` 在全部 $40$ 个键上归一化每个查询行，`attention_w @ y_train` 一次矩阵--向量乘积算出全部 $50$ 个预测。
:::

::: {.col .fig}
@queries-keys-values-nadaraya-watson-regression-in-action-2
:::
:::
:::

::: {.slide title="带宽如何控制偏差--方差权衡"}
[估计量的可视化]{.kicker}

::: {.cols .vc}
::: {.col}
- **窄带宽（$\sigma = 0.1$）：** 偏差低、方差高；权重集中在最近的训练点（$\sigma \to 0$ 时趋近 1 近邻插值），追逐单个噪声尖峰。
- **中间（$\sigma = 0.5$）：** 在内部紧密跟踪真实曲线 $2\sin(x) + x$，只在邻居全在一侧的边界附近滞后。
- **宽带宽（$\sigma = 2.0$）：** 偏差高、方差低；权重摊平向 $1/n$，过度平滑向全局样本均值 $\bar{y}$。
:::

::: {.col .fig}
@!queries-keys-values-nadaraya-watson-regression-1
:::
:::
:::

::: {.slide title="带宽作为 softmax 的逆温度"}
[锐度旋钮]{.kicker}

::: {.cols .vc}
::: {.col}
- **逆方差当温度（$\beta = 1/\sigma^2$）：**
  $$\alpha_i(q) = \mathrm{softmax}_i\!\left(\frac{1}{\sigma^2} \cdot \left(-\frac{1}{2}\|q - k_i\|^2\right)\right)$$
- **低温（$\sigma \to 0$，$1/\sigma^2$ 大）：** 拉开两两分数差 $\Delta a / \sigma^2 \to \infty$，把 softmax 驱向 **one-hot argmax** 查找。
- **高温（$\sigma \to \infty$，$1/\sigma^2$ 小）：** 分数差压缩向零，把权重驱向 **均匀 $1/n$** 平均（把 $\sigma$ 从 $2.0 \to 0.1$ 使分数差放大 $400\times$）。
:::

::: {.col .fig}
@fig:ch10-attn-qkv-temperature-dial
:::
:::
:::

::: {.slide title="有效键数与估计方差"}
[统计诊断]{.kicker}

有多少个键有效地参与一个查询的预测？若 $y_i = g(x_i) + \epsilon_i$，观测噪声独立且 $\textrm{Var}(\epsilon_i) = s^2$，注意力估计的条件下方差为：

$$\textrm{Var}\!\left(\sum_{i=1}^n \alpha_i(q)\, y_i \,\middle|\, \mathbf{x}\right) = s^2 \sum_{i=1}^n \alpha_i(q)^2 = \frac{s^2}{n_{\textrm{eff}}(q)}, \qquad n_{\textrm{eff}}(q) \stackrel{\textrm{def}}{=} \frac{1}{\sum_{i=1}^n \alpha_i(q)^2}$$

- **有效样本量 $n_{\textrm{eff}}(q) \in [1, n]$：** 度量查询 $q$ 处实际上平均了多少个训练值。
- **one-hot 极限（$\sigma \to 0$）：** $\sum_i \alpha_i^2 = 1$ $\to$ $n_{\textrm{eff}}(q) = 1$，保留完整的单观测噪声方差 $s^2$。
- **均匀极限（$\sigma \to \infty$）：** $\alpha_i = 1/n$ $\to$ $\sum_i \alpha_i^2 = 1/n$ $\to$ $n_{\textrm{eff}}(q) = n$，噪声方差降到 $s^2/n$。
:::

::: {.slide title="检视注意力权重热力图"}
[可视化诊断]{.kicker}

::: {.cols .vc}
::: {.col}
- **行随机矩阵：** $\mathbf{A} \in \mathbb{R}^{n_q \times n_k}$ 的每一行是单个查询对键的概率分布。
- **$\sigma = 0.1$ 处的对角带：** 排序后的查询与键形成一条细对角脊，每个查询只查阅 $2$–$3$ 个局部键。
- **$\sigma = 2.0$ 处的弥散片：** 概率质量散布在几乎全部 $40$ 个键上，至多为均匀基线 $1/40 = 0.025$ 的约两倍（边缘峰值 $\approx 0.05$）。
:::

::: {.col .fig}
@!queries-keys-values-nadaraya-watson-regression-in-action-3
:::
:::
:::

::: {.slide title="陷阱 1：范围外的查询与下溢"}
[数值与统计陷阱]{.kicker}

::: {.cols .vc}
::: {.col}
- **凸包钳制：** 当 $q \to \infty$ 超出 $[0, 5)$，最近的边界键 $x_{\max}$ 压倒其他全部键，所以 $f(q) \to y_{\max}$（一条无法跟随线性趋势的平坦渐近线）。
- **float32 下溢成 `NaN`：** 在 $q = 15, \sigma = 0.5$ 处，指数 $-(q - x_i)^2/(2\sigma^2) < -200$ 使 `float32` 的 $\exp(-200) \to 0.0$，于是 `k / k.sum()` 算出 `0.0 / 0.0 = NaN`。
- **修复：** 把对数分数 $-(q - k_i)^2/(2\sigma^2)$ 直接传给做最大减法的 `softmax`。
:::

::: {.col .fig .big}
@fig:ch10-attn-qkv-underflow-pitfall
:::
:::
:::

::: {.slide title="陷阱 2：为什么固定核与热力图会误导"}
[可解释性与建模局限]{.kicker}

在构建深层注意力层之前，先记住固定核池化的两个根本局限：

- **1. 注意力权重显示层*看向哪里*，而非它*传输什么*：** 在我们的二维向量例子中，键 $\mathbf{k}_2 = (2, 1)$ 捕获了 $24\%$ 的注意力权重，尽管它的值 $\mathbf{v}_2 = (0, 0)$ 没有传输任何东西。在深度网络中，一个被高度关注的 token 若其值位于下游投影的零空间中，就没有因果效应。
- **2. 固定输入空间度量无法捕捉句法或任务相关性：** Nadaraya–Watson 用单个各向同性带宽 $\sigma$ 在原始输入坐标中度量欧几里得距离 $\|q - k\|^2$。
- **为什么深层网络要学投影：** 在语言或视觉中，寻找主语的动词、寻找先行词的代词，都需要**可学习的查询、键、值投影**（$\mathbf{W}_q, \mathbf{W}_k, \mathbf{W}_v$），使任务定义相似度。
:::

::: {.slide title="概念检验：软查找、带宽与缩放"}
[检验你的理解]{.kicker}

从 softmax 注意力方程解出这三个问题：

1. **带宽减半：** 在带宽 $\sigma$ 下，两个键以权重比 $\alpha_1 / \alpha_2 = 2 : 1$ 收到注意力权重。若把带宽减半到 $\sigma / 2$，新的权重比 $\alpha_1' / \alpha_2'$ 是多少？
2. **正交键平均：** 设 $\mathbf{k}_1, \ldots, \mathbf{k}_m$ 标准正交，点积得分 $a(\mathbf{q}, \mathbf{k}_i) = \mathbf{q}^\top \mathbf{k}_i$。当 $c \to \infty$ 时，查询 $\mathbf{q} = c\,(\mathbf{k}_1 + \mathbf{k}_2)$ 的注意力输出会怎样？
3. **查询梯度消失：** 当 $c \to \infty$ 且 $\boldsymbol{\alpha}$ 收敛于单个胜出键上的 one-hot 向量时，梯度 $\nabla_{\mathbf{q}} \textrm{Attention}(\mathbf{q}, \mathcal{D})$ 会怎样？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **$16 : 1$。** 减半 $\sigma$ 使 $1/\sigma^2$ 乘以 $4$，于是分数差 $\Delta$ 变为 $4\Delta$，$e^{4\Delta} = (e^\Delta)^4 = 2^4 = 16$。
2. **收敛到 $\frac{1}{2}(\mathbf{v}_1 + \mathbf{v}_2)$。** 键 $1$ 与 $2$ 以得分 $c$ 并列，其余键得分 $0$，于是它们各自的权重趋近 $e^c / (2e^c + m - 2) \to 1/2$。
3. **消失（$\to \mathbf{0}$）。** 一旦单个键持有权重 $1$，对 $\mathbf{q}$ 的小扰动几乎不改变权重，使 softmax 雅可比饱和。
:::
:::

::: {.slide title="小结：可微分的键--值查找"}
[要点]{.kicker}

::: {.cols .vc}
::: {.col}
- **软凸池化：** $\textrm{Attention}(\mathbf{q}, \mathcal{D}) = \sum_{i=1}^m \alpha(\mathbf{q}, \mathbf{k}_i)\,\mathbf{v}_i$，其中 $\boldsymbol{\alpha} \in \Delta^{m-1}$。
- **温度与有效键：** 带宽 $\sigma$ 在最近邻（$\sigma \to 0, n_{\textrm{eff}} \to 1$）与均匀均值（$\sigma \to \infty, n_{\textrm{eff}} \to m$）之间插值。
- **最大减法稳定性：** 减去 $m(\mathbf{q}) = \max_j a(\mathbf{q}, \mathbf{k}_j)$ 防止 `0/0 = NaN` 下溢。
:::

::: {.col .fig .big}
@fig:ch10-attn-qkv-summary
:::
:::
:::
