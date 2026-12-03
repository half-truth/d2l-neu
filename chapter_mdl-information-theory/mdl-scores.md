# 基于分数的分布比较
:label:`sec_mdl-scores`

softmax 层把十个类别上的 logits 汇成一个和，再也没人在意这个和。现在设想让网络
不再给十个类别打分，而是给每一个可能的输入打分。按惯例符号取反：网络输出一个能量
$E(\mathbf{x})$，对貌似合理的输入取低值（相当于 logit 取高值），对不合理的输入取
高值，从而定义了一个正比于 $\tilde{q}(\mathbf{x}) = e^{-E(\mathbf{x})}$ 的密度。
十个类别上的求和变成了对所有可能输入的积分，
$Z = \int \tilde{q}(\mathbf{x})\, d\mathbf{x}$，而在高维空间中这个积分是完全无法
处理的。这样的*基于能量的模型*（energy-based model）能告诉我们一个输入相对于另一个
输入有多合理，却给不出它真实的概率。

到目前为止我们构造的所有分布比较方法都无法处理这种情形。最大似然要求归一化后的
密度 $q = \tilde{q}/Z$。基于样本的方法——无论建立在判别器（critic）
（:numref:`sec_mdl-f-gan-dual`）、核函数还是传输方案之上
（:numref:`sec_mdl-test-functions-transport`）——虽然绕开了 $Z$，但它们要求从模型
中抽取样本，而能量函数并不直接给出样本。每个样本都必须由一条漫长的随机游走生成：
朝能量更低的方向迈出许多小而带噪的步伐，而每一步都需要一次穿过网络的梯度计算
（:numref:`sec_mdl-langevin-sampling`）。

不过，计算一次梯度是很便宜的：只需一次反向传播，而且事实证明这就足够了。
$\log \tilde{q}$ 关于输入 $\mathbf{x}$ 的梯度刻画了对数密度的斜率，由于常数项的
斜率为零，它把 $Z$ 彻底消掉了。这个梯度被称为*分数*（score），本节将仅凭分数来
比较分布。两个分数之间的均方差给出了分数匹配（score matching）的目标函数，它是
扩散模型的基础（:numref:`chap_diffusion`）。然而比较斜率带有训练分数模型的人都应
理解的一个重要盲区：斜率纯粹是局部的，它无法分辨相距很远的众数之间概率质量是如何
分配的。我们将实际测量它到底有多盲。

与前面几节一样，$P$ 表示数据分布，我们只能通过样本观察它；$Q$ 表示模型，如今我们
只通过它的分数 $s_Q$ 了解它。我们提出两个核心问题：斜率的差异能告诉我们关于两个
分布的什么信息（又漏掉了什么），以及当数据只是有限点集、根本没有斜率时，我们要
如何比较斜率。:numref:`sec_mdl-score-matching` 直接建立在这两个答案之上。我们还
探讨第三个问题——如何检验一个样本是否来自一个无法采样的模型，初读时可跳过。最后，
我们把本章的所有比较方法汇总成一张训练目标表格，并给出在实践中如何取舍的指导。

```{.python .input #mdl-scores-score-based-comparisons-1}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #mdl-scores-score-based-comparisons-1}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #mdl-scores-score-based-comparisons-1}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #mdl-scores-score-based-comparisons-1}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #mdl-scores-score-based-comparisons-2}
from scipy import integrate
```

贯穿全节的示例是一维高斯分布以及两个高斯的混合。我们从三个小助手函数开始：
`log_components` 和 `log_mix` 通过分离出最大的那一项来稳定地计算高斯混合的
对数密度，从而避免尾部下溢（:numref:`subsec_mdl-stable-softmax`）；`kl` 在网格上
以数值积分计算两个密度之间的 KL 散度，单位为 nat。

```{.python .input #mdl-scores-score-based-comparisons-3}
def log_components(x, w, mus, sigmas):
    """log(w_k N(x; mu_k, sigma_k^2)) for every component k; shape (k, len(x))."""
    return (np.log(w)[:, None] - 0.5 * np.log(2 * np.pi * sigmas[:, None] ** 2)
            - (x - mus[:, None]) ** 2 / (2 * sigmas[:, None] ** 2))

def log_mix(x, w, mus, sigmas):
    """Log-density of the mixture sum_k w_k N(mu_k, sigma_k^2), computed stably."""
    c = log_components(x, w, mus, sigmas)
    c_max = c.max(axis=0)
    return c_max + np.log(np.exp(c - c_max).sum(axis=0))

def kl(log_a, log_b, x):
    """D_KL(A||B) by quadrature on the grid x; in nats."""
    return integrate.trapezoid(np.exp(log_a) * (log_a - log_b), x)
```

## 分数与 Fisher 散度
:label:`sec_mdl-fisher-divergence`

### 分数

在空间中的每一点，分数都回答一个简单的几何问题：密度朝哪个方向上升，上升得有多
陡？形式化地说，对一个具有可微密度 $p$ 的分布 $P$，**分数**（score）是对数密度
*关于数据点*的梯度：

$$
s_P(\mathbf{x}) = \nabla_{\mathbf{x}} \log p(\mathbf{x}).
$$
:eqlabel:`eq_mdl-score-def`

小心不要把它与经典统计学中的"score"混淆——在那里，"score"指对数似然*关于参数*的
梯度（:numref:`sec_mdl-maximum_likelihood`）；而这里我们对 $\mathbf{x}$ 求导。
对于一维高斯分布 $\mathcal{N}(\mu, \sigma^2)$，分数就是

$$
s(x) = -\frac{x - \mu}{\sigma^2},
$$

它像一个弹簧，把 $x$ 以刚度 $1/\sigma^2$ 拉回均值 $\mu$。对于混合分布
$p = \sum_k w_k\, p_k$，应用链式法则得到 $s(x) = \sum_k r_k(x)\, s_k(x)$，其中
$r_k(x) = w_k p_k(x) / p(x)$ 是 $x$ 来自第 $k$ 个分量的后验概率，即*责任*
（responsibility）。因此每个点感受到的是各分量弹簧的加权组合。在任一模态附近，
该模态的责任接近 $1$，所以该点几乎只感受到那个模态的弹簧；而在众数之间的谷底，
责任从一个吸引子平滑地交接给下一个，如 :numref:`fig_mdl-score-field` 所示。我们在
下面直接实现这个公式，并在对数空间中计算责任以保证数值稳定性。

![双分量高斯混合的分数场。箭头表示对数密度的梯度：在每个模态附近，场表现得像一个把点拉向该模态均值的弹簧；而在众数之间的谷底，责任把点从一个吸引子交接给另一个。底层叠加了密度等高线作为参照。](../img/mdl-it-score-field.svg)
:label:`fig_mdl-score-field`

```{.python .input #divergences-distances-score}
def mix_score(x, w, mus, sigmas):
    """Score of a Gaussian mixture: responsibility-weighted component scores."""
    r = np.exp(log_components(x, w, mus, sigmas) - log_mix(x, w, mus, sigmas))
    return np.sum(r * -(x - mus[:, None]) / sigmas[:, None] ** 2, axis=0)
```

分数对基于能量的模型如此有用，是因为它忽略了任何归一化常数。如果
$q(\mathbf{x}) = \tilde{q}(\mathbf{x}) / Z$，那么

$$
\nabla_{\mathbf{x}} \log q(\mathbf{x})
= \nabla_{\mathbf{x}} \log \tilde{q}(\mathbf{x})
- \nabla_{\mathbf{x}} \log Z
= \nabla_{\mathbf{x}} \log \tilde{q}(\mathbf{x}),
$$

因为 $Z$ 不依赖于 $\mathbf{x}$。例如，未归一化的四次密度
$\tilde{q}(x) = e^{-x^4/4}$ 的分数是 $-x^3$，我们在任何位置都能计算它，而无须知道
$Z \approx 2.56$。

### Fisher 散度

由于分数丢掉了 $Z$，任何基于分数构造的比较都直接适用于未归一化的模型。最自然的
选择是在数据分布下平均的两个分数场之间的均方差，称为 **Fisher 散度**（Fisher
divergence）：

$$
D_{\textrm{F}}(P\|Q) = \frac{1}{2}\, \mathbb{E}_{\mathbf{x} \sim P}\!\left[
\big\| s_P(\mathbf{x}) - s_Q(\mathbf{x}) \big\|^2 \right].
$$
:eqlabel:`eq_mdl-fisher-div-def`

显然 $D_{\textrm{F}}(P\|Q) \geq 0$，且它是一个真正的散度：当且仅当 $P = Q$ 时为零
（:numref:`sec_mdl-what-is-a-divergence`），前提是两个密度在同一个连通区域上严格
为正。在连通区域上，匹配分数迫使 $\log p - \log q$ 为常数，而由于两个密度都必须
积分到 $1$，这个常数必为零。

比较两个高斯分布揭示了 Fisher 散度与 KL 散度之间的一个重要差别。当两个分布的方差
都是 $\sigma^2$、均值相距 $\Delta$ 时，它们的分数在每个 $x$ 处都相差常数
$\Delta/\sigma^2$，于是

$$
D_{\textrm{F}} = \frac{\Delta^2}{2\sigma^4}
\qquad \textrm{whereas} \qquad
D_{\textrm{KL}} = \frac{\Delta^2}{2\sigma^2},
$$

其中 KL 公式来自 :numref:`sec_mdl-information_theory`。当 $\sigma = 1$ 时两者相等。
现在把坐标 $x$ 缩放 $2$ 倍，使 $\Delta$ 与 $\sigma$ 都翻倍：KL 散度保持不变，而
Fisher 散度降到原来的四分之一。与无量纲（以 nat 计）的 KL 散度不同，Fisher 散度
带有 $1/x^2$ 的单位——平方斜理应如此。因此它的数值取决于数据的缩放方式：一个数据
集上的分数匹配损失不能与另一个数据集上的损失直接比较，也不能解读为以 nat 计的
编码预算。习题
:exref:`ex_mdl-divergences-distances-fisher-stein`a 推导了方差不相等的情形。

### 远距离众数的混合权重

:eqref:`eq_mdl-fisher-div-def` 中的期望在数据分布 $P$ 下平均了斜率之差。当数据
具有多个相距很远的众数时，这两种成分会以糟糕的方式相互叠加。考虑两个由完全相同的
高斯分量构成、但混合权重互换的混合分布：

$$
P_w = w\,\mathcal{N}(-m, 1) + (1 - w)\,\mathcal{N}(m, 1),
\qquad w = 0.7 \textrm{ against } w = 0.3.
$$

作为分布，这两个混合相差甚远。一旦众数充分分开，它们的 KL 散度就趋近于离散权重
向量 $(0.7, 0.3)$ 与 $(0.3, 0.7)$ 之间的 KL 散度，即
$0.7 \log\tfrac{7}{3} + 0.3 \log\tfrac{3}{7} = 0.339$ nat，无论 $m$ 多大都如此。

然而它们的分数几乎毫无差别。在任一模态附近，*两个*混合中该模态的责任都接近
$1$，所以两个分数场都退化为那个模态的弹簧。明确地（推导见习题
:exref:`ex_mdl-divergences-distances-score-blindness`b），$P_w$ 的分数是

$$
s_w(x) = -x + m \tanh(m x - c_w), \qquad c_w = \tfrac{1}{2} \log\frac{w}{1 - w}.
$$

这个表达式在最左侧表现得像弹簧 $-(x + m)$，在最右侧像 $-(x - m)$，并在 $x = c_w/m$
附近在两者之间过渡。注意混合权重 $w$ *只*通过过渡位置进入表达式。在 $m = 5$ 时，
过渡点在 $w = 0.7$ 时位于 $x = 0.085$，在 $w = 0.3$ 时位于 $x = -0.085$，恰在两个
众数之间的空旷谷底中央，那里的密度为
$e^{-m^2/2}/\sqrt{2\pi} \approx 1.5 \times 10^{-6}$。数据几乎从不造访两个分数产生
分歧的唯一位置。让我们随着 $m$ 的增大用数值积分计算两个散度；我们预期 KL 散度
稳定在 $0.339$ nat 附近，而 Fisher 散度大致按 $e^{-m^2/2}$ 的速度崩塌。

```{.python .input #mdl-divergences-distances-the-score-and-the-fisher-divergence-1}
xs = np.linspace(-14.0, 14.0, 14001)
w_a, w_b, unit = np.array([0.7, 0.3]), np.array([0.3, 0.7]), np.ones(2)
for m in (1.0, 3.0, 5.0):
    mus_m = np.array([-m, m])
    log_a, log_b = log_mix(xs, w_a, mus_m, unit), log_mix(xs, w_b, mus_m, unit)
    score_gap = mix_score(xs, w_a, mus_m, unit) - mix_score(xs, w_b, mus_m, unit)
    fisher = 0.5 * integrate.trapezoid(np.exp(log_a) * score_gap ** 2, xs)
    print(f'm = {m:.0f}: KL = {kl(log_a, log_b, xs):.3f} nats, '
          f'Fisher = {fisher:.1e}')
```

正如预期，KL 散度稳定在 $0.339$ nat，而 Fisher 散度下坠超过四个数量级，从约
$0.1$ 降到约 $4 \times 10^{-6}$。在 $m = 5$ 时，它的量级是
$e^{-m^2/2} = e^{-12.5} \approx 4 \times 10^{-6}$，正如那个几乎空旷的谷底所预言的。
纯粹由分数构造的损失无法看到概率质量在远距离众数之间如何分配。这正是我们此前坚持
*连通*区域的原因：在两个不连通的区域内，相同的分数允许 $\log p - \log q$ 在每个
区域取不同的常数。于是，通过最小化 Fisher 散度训练出的模型可以把每个众数的位置和
形状都弄对，却仍把 $30\%$ 的质量放在数据放了 $70\%$ 的地方
:cite:`Wenliang.Kanagawa.2020`。

幸运的是，加入噪声可以填满谷底。若给两个混合都加上标准差为 $2$ 的独立高斯噪声，
每个分量的方差就从 $1$ 增到 $5$。原本相距十个标准差的众数现在只相距 $4.5$ 个标准
差，谷底密度从 $1.5 \times 10^{-6}$ 升到约 $0.015$。现在数据确实会造访两个分数
产生分歧的区域（习题
:exref:`ex_mdl-divergences-distances-score-blindness`c 量化了这一收益）。这正是
扩散模型要在多个尺度上用噪声扰动数据之后才匹配分数的一个重要原因；
:numref:`sec_diffusion-denoising` 在训练好的神经网络上测量了这一盲区。

## Stein 恒等式
:label:`sec_mdl-stein-discrepancy`

Fisher 散度还有第二个、也更直接的障碍：它依赖于 $s_P$，即数据分布的分数，而我们
只能以样本形式观察数据——有限点集没有斜率。为了看清 $s_P$ 在何处进入，让我们在
一维下展开这个平方：

$$
D_{\textrm{F}}(P\|Q) = \tfrac{1}{2}\, \mathbb{E}_P\big[s_P^2\big]
- \mathbb{E}_P\big[s_P\, s_Q\big] + \tfrac{1}{2}\, \mathbb{E}_P\big[s_Q^2\big].
$$
:eqlabel:`eq_mdl-fisher-expanded`

第三项是模型提供的函数在数据下的期望，可以直接从样本估计。第一项完全不依赖 $Q$，
在拟合或排序模型时是不相干的常数。所有麻烦都落在中间的交叉项上：未知的数据分数
乘上了模型分数。令人惊叹的是，每个光滑密度都满足的一条恒等式把这个交叉项彻底
消掉了。我们针对一维密度陈述并证明它，然后两次将其投入使用：第一次作用于数据
分布以消去交叉项，第二次作用于模型分布以检验一个样本是否来自 $Q$。

**命题（Stein 恒等式）。** *设 $p > 0$ 是 $\mathbb{R}$ 上可微的密度，其分数为
$s = (\log p)'$，设 $g$ 可微，且当 $x \to \pm\infty$ 时 $g(x)\, p(x) \to 0$，
$\mathbb{E}_p|g'| < \infty$，$\mathbb{E}_p|g\, s| < \infty$。则*

$$
\mathbb{E}_{x \sim p}\big[ g'(x) + g(x)\, s(x) \big] = 0.
$$
:eqlabel:`eq_mdl-stein-identity`

**证明。** 由定义 $s = p'/p$，故 $p' = s\, p$。分部积分
（:numref:`subsec_mdl-integration-by-parts`）给出

$$
\int g'\, p\, dx = \big[ g\, p \big]_{-\infty}^{\infty} - \int g\, p'\, dx
= -\int g\, s\, p\, dx,
$$

其中边界项为零，且由对 $g$ 的假设两个积分都收敛。$\blacksquare$

对标准正态分布，$s(x) = -x$，Stein 恒等式读作
$\mathbb{E}[g'(X)] = \mathbb{E}[X g(X)]$。例如取 $g(x) = x$，立即得到
$\mathbb{E}[X^2] = 1$。这个高斯情形即 Stein 引理
:cite:`Stein.1981`，一般形式则归功于 :cite:`Stein.1986`。这条恒等式的威力在于：
它把关于斜率的知识转化为关于期望的方程，而期望正是样本所能估计的东西。

### 分数匹配

假设数据分布 $P$ 有光滑密度，尽管我们只看到来自它的样本。对 $P$ 应用 Stein 恒等式
（$s = s_P$），并取模型的分数作为检验函数（$g = s_Q$），得到
$\mathbb{E}_P[s_Q' + s_Q\, s_P] = 0$。于是
:eqref:`eq_mdl-fisher-expanded` 中的交叉项变为 $-\mathbb{E}_P[s_Q']$，把 $s_P$
彻底消去：

$$
D_{\textrm{F}}(P\|Q) = \mathbb{E}_{x \sim P}\Big[ \tfrac{1}{2}\, s_Q(x)^2 + s_Q'(x) \Big]
+ \tfrac{1}{2}\, \mathbb{E}_P\big[s_P^2\big].
$$
:eqlabel:`eq_mdl-score-matching-line`

分部积分把求导从数据（数据没有导数可言）挪到了模型身上。由于末项
$\tfrac{1}{2}\mathbb{E}_P[s_P^2]$ 对每个模型都相同，最小化 Fisher 散度等价于最小化
第一个期望：它是模型自身提供的量在数据点上的平均，既不需要 $Z$，也不需要 $s_P$。
这一过程称为*分数匹配*（score matching）；:citet:`Hyvarinen.2005` 为拟合未归一化
模型专门提出了它，并在自然图像块上演示了它。

我们在 :numref:`sec_mdl-fisher-divergence` 中那个未归一化的四次密度表明这一方法
在实践中多么干净利落。通过 $\tilde{q}_\theta(x) = e^{-\theta x^4/4}$ 引入尺度参数
$\theta > 0$，可得 $s_Q(x) = -\theta x^3$ 与 $s_Q'(x) = -3\theta x^2$。用横杠表示
样本均值，:eqref:`eq_mdl-score-matching-line` 中依赖模型的部分由一个关于 $\theta$
的简单二次式估计：

$$
\overline{\tfrac{1}{2}\, s_Q^2 + s_Q'}
= \tfrac{1}{2}\, \theta^2\, \overline{x^6} - 3\, \theta\, \overline{x^2},
\qquad \textrm{which is minimized at} \qquad
\hat\theta = \frac{3\, \overline{x^2}}{\overline{x^6}}.
$$

只需两个样本矩就拟合了参数，完全不必积分 $e^{-\theta x^4/4}$。最大似然需要
$Z(\theta)$ 并导出另一个估计量（习题 :exref:`ex_mdl-scores-unnormalized-quartic`），
不过对高斯模型两者恰好一致（习题
:exref:`ex_mdl-scores-gaussian-score-matching`）。

在一维下，$s_Q'$ 只是一个额外的导数。但在 $\mathbb{R}^n$ 中，它变为雅可比矩阵的
迹，即 $n$ 个二阶导数之和（每个坐标一个），于是计算分数的那一次反向传播变成了
$n$ 次反向传播，对图像来说代价过于高昂。
:numref:`sec_mdl-score-matching` 把分数匹配推广到 $\mathbb{R}^n$，展示如何通过向
数据加噪避免计算这些二阶导数，并由此导出扩散模型的训练损失。

### 一个样本检验

Stein 恒等式也可以反方向使用：检验一个给定样本是否来自模型 $Q$。把恒等式应用于
模型自身，陈述是：对每个合法的检验函数 $g$，量 $g' + g\, s_Q$ 在 $Q$ 下均值为零。
把 $g$ 映到 $g' + g\, s_Q$ 的线性算子称为 $Q$ 的 *Stein 算子*（Stein operator）。
如果对某个 $g$，$g' + g\, s_Q$ 的样本均值明显偏离零，我们就有证据表明该样本并非
来自 $Q$。注意这个检验需要什么：只需在样本点上取值的模型分数，既无归一化常数
$Z$，也无来自模型的样本。

单个检验函数能捕获多少？设模型为 $Q = \mathcal{N}(0, 1)$，其分数为 $-x$，于是
Stein 算子把 $g$ 映到 $g'(x) - x\, g(x)$。取 $g(x) = 1$ 得到 $-x$，它检验样本
均值；取 $g(x) = x$ 得到 $1 - x^2$，它把二阶矩与 $1$ 对照。作为第三个没有简单矩
解释的选择，让我们试试 $g(x) = \sin x$。下面我们从三个来源各抽 $200{,}000$ 个
点：真模型 $\mathcal{N}(0, 1)$、平移后的分布 $\mathcal{N}(0.5, 1)$、展宽后的分布
$\mathcal{N}(0, 4)$，并打印每个检验均值及其标准误。仅凭前两个矩，我们预期平移
样本上得到 $-0.5$ 与 $1 - 1.25 = -0.25$，展宽样本上得到 $0$ 与 $1 - 4 = -3$。

```{.python .input #divergences-distances-stein}
rng = np.random.default_rng()
n = 200_000
# Stein operator of the model Q = N(0, 1), whose score is -x:  g'(x) - x g(x)
tests = [('g = 1', np.ones_like, np.zeros_like),
         ('g = x', lambda t: t, np.ones_like),
         ('g = sin x', np.sin, np.cos)]
samples = [('N(0, 1)', rng.normal(0.0, 1.0, n)),
           ('N(0.5, 1)', rng.normal(0.5, 1.0, n)),
           ('N(0, 4)', rng.normal(0.0, 2.0, n))]
print(f'{"sample":10s}' + ''.join(f'{name:>18s}' for name, _, _ in tests))
for s_name, x in samples:
    vals = [g_prime(x) - x * g(x) for _, g, g_prime in tests]
    print(f'{s_name:10s}' + ''.join(f'{v.mean():+10.3f} ± {v.std() / np.sqrt(n):.3f}'
                                    for v in vals))
```

在模型自身的样本上，每个均值都落在离零两三个标准误之内。三个检验函数都轻松捕获
平移样本，报告约 $-0.50$、$-0.25$ 与 $-0.15$。展宽样本则讲了另一个故事：由于其
均值仍为零，$g = 1$ 报告的值接近零（在百分之一左右以内），完全漏掉了方差的四倍
误差。只有 $g(x) = x$（约 $-3$）与 $g(x) = \sin x$（约 $-0.4$）标记出了失配。
任何单个检验函数只探测样本的一个侧面，而一个错误的分布很容易在这个侧面上与模型
一致。

要解释为什么 $g = 1$ 能捕获平移却漏掉方差，注意任何光滑的数据分布 $P$ 都满足自身
的 Stein 恒等式 $\mathbb{E}_P[g'] = -\mathbb{E}_P[g\, s_P]$。把它代入模型的 Stein
期望得到

$$
\mathbb{E}_P\big[ g' + g\, s_Q \big] = \mathbb{E}_P\big[ (s_Q - s_P)\, g \big].
$$
:eqlabel:`eq_mdl-stein-score-diff`

因此，检验均值就是两个分数之差以 $g$ 加权后的结果。对平移样本，这个分数差是常数
$-x + (x - 0.5) = -0.5$，被 $g = 1$ 完整捕获。对展宽样本，分数差是
$-x + x/4 = -\tfrac{3}{4}x$，一个奇函数，在以 $g = 1$ 加权时与任何对称密度的积分
为零。没有任何单个检验函数能与所有可能的分数差都相关。

## 核 Stein 散度
:label:`sec_mdl-ksd`

既然一个检验函数只检验一个性质，我们就采用 :numref:`sec_mdl-ipm-mmd` 处理最大均值
差异（MMD）时的做法：一次在整族函数上检验，即再生核希尔伯特空间单位球中的全部
函数，并取最大的违背量。令人惊叹的是，这个对无穷多检验函数的上确界再一次化简为
由数据点对上的核求值构成的闭式。

设 $\mathcal{A}_Q$ 表示 $Q$ 的 Stein 算子，定义为
$(\mathcal{A}_Q g)(x) = g'(x) + s_Q(x)\, g(x)$。Stein 恒等式陈述
$\mathbb{E}_Q[\mathcal{A}_Q g] = 0$，于是我们用
$\sup_g \mathbb{E}_P[\mathcal{A}_Q g]$ 来度量 $P$ 违背模型恒等式的程度。

考虑形如 $g(x) = \langle \mathbf{w}, \boldsymbol{\varphi}(x) \rangle$ 的检验函数，
其特征映射为 $\boldsymbol{\varphi}$ 且 $\|\mathbf{w}\| \leq 1$。由线性性，Stein
算子直接作用于特征：
$(\mathcal{A}_Q g)(x) = \langle \mathbf{w}, \boldsymbol{\psi}(x) \rangle$，其中
$\boldsymbol{\psi} = \boldsymbol{\varphi}' + s_Q\, \boldsymbol{\varphi}$。由
Cauchy--Schwarz 不等式，$\langle \mathbf{w}, \mathbb{E}_P[\boldsymbol{\psi}] \rangle$
在单位球上的上确界就是
$\big\| \mathbb{E}_P[\boldsymbol{\psi}] \big\|$。把这个范数平方，对两个独立抽样
$x, x' \sim P$ 得到 $\mathbb{E}\langle \boldsymbol{\psi}(x), \boldsymbol{\psi}(x') \rangle$。
展开内积产生四项，每一项都可用核
$k(x, x') = \langle \boldsymbol{\varphi}(x), \boldsymbol{\varphi}(x') \rangle$
及其偏导数表达：

$$
\begin{aligned}
\langle \boldsymbol{\varphi}'(x), \boldsymbol{\varphi}(x') \rangle &= \partial_x k, \qquad
\langle \boldsymbol{\varphi}(x), \boldsymbol{\varphi}'(x') \rangle = \partial_{x'} k, \\
\langle \boldsymbol{\varphi}'(x), \boldsymbol{\varphi}'(x') \rangle &= \partial_x \partial_{x'} k.
\end{aligned}
$$

把这四项连同分数权重收集起来，就定义了 $Q$ 的 **Stein 核**（Stein kernel）：

$$
\begin{aligned}
k_Q(x, x') &= s_Q(x)\, s_Q(x')\, k(x, x') + s_Q(x)\, \partial_{x'} k(x, x') \\
&\quad + \partial_x k(x, x')\, s_Q(x') + \partial_x \partial_{x'} k(x, x').
\end{aligned}
$$
:eqlabel:`eq_mdl-stein-kernel`

**核 Stein 散度**（kernel Stein discrepancy，KSD）的平方就是 Stein 核在两个独立
数据抽样下的期望：

$$
\mathrm{KSD}^2(P, Q) = \mathbb{E}_{x, x' \sim P}\big[ k_Q(x, x') \big].
$$
:eqlabel:`eq_mdl-ksd-def`

由于这个期望只依赖于 $P$，来自 $P$ 的样本 $x_1, \ldots, x_N$ 给出无偏估计量

$$
\widehat{\mathrm{KSD}}^2 = \frac{1}{N(N-1)} \sum_{i \neq j} k_Q(x_i, x_j),
$$

即与 MMD 使用的相同的非对角成对平均。在统计学中，这种在互异元组上取平均的形式
称为 U 统计量，这正是下文函数名 `ksd2_ustat` 的由来。

要理解 KSD 究竟度量什么，把 :eqref:`eq_mdl-stein-score-diff` 应用于
$\boldsymbol{\varphi}$ 的每个坐标。这给出
$\mathbb{E}_P[\boldsymbol{\psi}] = \mathbb{E}_P[(s_Q - s_P)\, \boldsymbol{\varphi}]$，
取范数平方得

$$
\mathrm{KSD}^2(P, Q) = \mathbb{E}_{x, x' \sim P}\big[ (s_Q - s_P)(x)\, k(x, x')\, (s_Q - s_P)(x') \big].
$$
:eqlabel:`eq_mdl-ksd-score-diff`

因此，KSD 是 Fisher 散度 $D_{\textrm{F}}(P\|Q)$ 的一个经核平滑的近亲：它不是在
每个点上单独平方分数差，而是在数据点对之间以 $k(x, x')$ 加权地相乘分数差。遗憾的
是，这意味着 KSD 继承了众数权重的盲区，而且情况更糟。对
:numref:`sec_mdl-fisher-divergence` 中分开的混合分布，一对点中的*两个*点现在都必须
落在分数不同的空旷谷底，于是 $\mathrm{KSD}^2$ 大致按 $e^{-m^2}$ 衰减，即 Fisher
散度衰减率的平方（习题
:exref:`ex_mdl-divergences-distances-score-blindness`e）。

当两个分数都已知时，:eqref:`eq_mdl-ksd-score-diff` 让我们预测出精确的总体值。
设数据为 $P = \mathcal{N}(0, 1)$，用三个候选模型来检验它。对照真模型
$\mathcal{N}(0, 1)$，分数差为零，$\mathrm{KSD}^2 = 0$。对照平移后的模型
$\mathcal{N}(1, 1)$，分数差处处为 $-(x - 1) - (-x) = 1$，于是
$\mathrm{KSD}^2 = \mathbb{E}[k(X, X')]$。对长度尺度为 $\ell$ 的 RBF 核
$k(x, x') = e^{-(x - x')^2/(2\ell^2)}$，这正是我们在
:numref:`sec_mdl-ipm-mmd` 中遇到过的那个高斯积分：由于 $X - X' \sim \mathcal{N}(0, 2)$，
期望等于 $(1 + 2/\ell^2)^{-1/2}$，在 $\ell = 1$ 时给出
$\mathrm{KSD}^2 = 1/\sqrt{3} \approx 0.577$。

第三个候选是来自 :numref:`sec_mdl-fisher-divergence` 的未归一化四次密度
$\tilde{q}(x) = e^{-x^4/4}$，其归一化常数我们始终不需要。它的分数是 $-x^3$，分数差
为 $x - x^3$；:eqref:`eq_mdl-ksd-score-diff` 中相应的二重积分没有初等闭式，所以
下文的 `ksd2_population` 在网格上用数值积分求值（之所以能这样做，只是因为我们
知道这个合成基准的真实数据密度）。

对一维 RBF 核，:eqref:`eq_mdl-stein-kernel` 中的导数为
$\partial_{x'} k = \frac{x - x'}{\ell^2}\, k$、
$\partial_x k = -\frac{x - x'}{\ell^2}\, k$ 以及
$\partial_x \partial_{x'} k = \big(\frac{1}{\ell^2} - \frac{(x - x')^2}{\ell^4}\big)\, k$。
在下面的代码中，`dk_dy` 是对第二个参数的导数，`kappa` 存储矩阵
$k_Q(x_i, x_j)$。我们把来自 $\mathcal{N}(0, 1)$ 的 $2{,}000$ 个点的单个样本对全部
三个模型进行检验，传给 `ksd2_ustat` 的不过是每个模型的分数函数。

```{.python .input #divergences-distances-ksd}
def ksd2_ustat(x, score, ell=1.0):
    """U-statistic KSD^2 with the RBF kernel exp(-(a-b)^2 / (2 ell^2))."""
    d = x[:, None] - x[None, :]
    k = np.exp(-d ** 2 / (2 * ell ** 2))
    dk_dx = -d / ell ** 2 * k
    dk_dy = d / ell ** 2 * k
    d2k = (1 / ell ** 2 - d ** 2 / ell ** 4) * k
    s = score(x)
    kappa = (s[:, None] * s[None, :] * k + s[:, None] * dk_dy
             + dk_dx * s[None, :] + d2k)
    n = len(x)
    return (kappa.sum() - np.trace(kappa)) / (n * (n - 1))

def ksd2_population(score, ell=1.0):
    """KSD^2 of the data P = N(0, 1) against a model with this score, from
    the score difference s_Q - s_P weighted by the kernel, by quadrature."""
    t = np.linspace(-10.0, 10.0, 2001)
    h = np.exp(-t ** 2 / 2) / np.sqrt(2 * np.pi) * (score(t) + t)
    k = np.exp(-(t[:, None] - t[None, :]) ** 2 / (2 * ell ** 2))
    return h @ k @ h * (t[1] - t[0]) ** 2

x_p = rng.standard_normal(2000)          # the data sample, P = N(0, 1)
for name, s in [('true model  N(0,1)', lambda t: -t),
                ('wrong model N(1,1)', lambda t: -(t - 1)),
                ('quartic exp(-x^4/4)', lambda t: -t ** 3)]:
    print(f'KSD^2 vs the {name:19s}: {ksd2_ustat(x_p, s):+.4f}  '
          f'(population {ksd2_population(s):.4f})')
```

对照真模型，估计落在离零千分之几以内（甚至可能略为负值，正如零的任何无偏估计量
都可能如此）。对照平移后的模型，它接近我们预测的 $1/\sqrt{3} \approx 0.58$，通常
在 $0.1$ 左右以内。对照四次模型，它是几 tenths 的量级，明显远离零。这里总体值是
$0.32$，不过单个样本很容易偏离它 $0.1$ 甚至更多，因为三次分数 $-x^3$ 在尾部增长
迅速，让少数极端点主导了平均值。

注意在全部三次检验中，只有分数函数发生了变化。数据样本是固定的，我们从未从任何
模型采样，四次模型的归一化常数 $Z \approx 2.56$ 也从未在代码中出现。

使用 RBF 核时，总体值为零是可信的：在分数满足温和正则性条件的前提下，对光滑的
数据密度有 $\mathrm{KSD}^2(P, Q) = 0$ 当且仅当 $P = Q$
:cite:`Liu.Lee.Jordan.2016,Chwialkowski.Strathmann.Gretton.2016`。尽管如此，我们的
双混合例子仍是一个有益的提醒："理论上非零"并不能阻止这个值对相距甚远的分布小到
近乎天文零。

把 KSD 推广到 $\mathbb{R}^n$ 只改变记号：$g$ 成为向量场，Stein 算子变为
$s_Q^\top g + \nabla \cdot g$，:eqref:`eq_mdl-stein-kernel` 中的标量积变为向量
内积，最后一项变为 $\sum_i \partial_{x_i} \partial_{x'_i} k$。在实践中，KSD 用作
未归一化模型的拟合优度检验以及 MCMC 采样器的诊断工具。把 Stein 算子作用于核本身
还给出一个把粒子推向 $Q$ 的确定性更新方向，该算法称为 Stein 变分梯度下降
:cite:`Liu.Wang.2016`。本书中的训练目标都不直接使用 KSD。

## 训练目标及其散度
:label:`sec_mdl-divergence-objective-map`

在前两节中我们构造了三大族分布比较方法，而本节又增加了两个基于分数的比较。
:numref:`fig_mdl-divergence-taxonomy` 画出了这三族及其共有的成员。它省略了不属于
任何一族的 Fisher 散度，也省略了 KSD：虽然 KSD 具有积分概率度量（在检验函数上的
上确界）的形式，但其检验类依赖于模型的分数，因此随 $Q$ 变化。

![比值族、检验函数族与传输族及其共有成员。f-散度对密度比的凸函数取平均；积分概率度量在检验函数类上最大化均值差；最优传输距离度量搬运质量的最小代价。全变差属于前两族，Wasserstein-1 属于后两族。（全变差也是一种传输代价，对以任何非零距离搬运质量都计费 1，为清晰起见未画入图中。）加框的名字是度量；JS 与平方 Hellinger 散度 $d_{\mathrm{H}}^2$ 是度量的平方。](../img/mdl-it-divergence-taxonomy.svg)
:label:`fig_mdl-divergence-taxonomy`

:numref:`tab_mdl-divergence-objectives` 整理了建立在这些比较之上的训练目标。对每个
目标，表格列出它对模型和数据各要求什么，以及它在期望精确、判别器最优的理想极限下
最小化的散度（判别器即 :numref:`sec_mdl-f-gan-dual` 中为区分真实样本与生成样本而
训练的辅助网络）。第四列 revisit 了开启 :numref:`sec_mdl-divergences-distances`
的诊断案例：数据集中在一个点 $P = \delta_0$，模型样本在距离 $d$ 之外的
$Q = \delta_d$。任何随 $d$ 变化而保持不变的比较，都会让这样的模型得不到指向数据
的梯度。

:Training objectives, ordered by what they need, and the divergences they minimize when averages are exact and the critic is optimal. The column on point masses is the value for $\delta_0$ against $\delta_d$ with $d \neq 0$; $f(0)$ and $f'(\infty)$ are the limits of $f(u)$ at $0$ and of $f(u)/u$ at infinity, and the MMD entry uses the RBF kernel with length scale $\ell$.
:label:`tab_mdl-divergence-objectives`

| What the objective needs | Objective | Divergence | Two point masses $d$ apart | Treated in |
|:----|:----|:----|:----|:----|
| model density at data points | maximum likelihood (autoregressive models, flows) | forward KL | $\infty$ | :numref:`sec_mdl-fwd-vs-rev-kl` |
| samples of both, through a critic | original GAN | Jensen--Shannon | $\log 2$, constant | :numref:`sec_mdl-f-gan-dual` |
| samples of both, through a critic | f-GAN | the chosen $D_f$ | $f(0) + f'(\infty)$, constant | :numref:`sec_mdl-f-gan-dual` |
| samples of both, no critic for a fixed kernel | moment matching, two-sample tests | MMD | $\textrm{MMD}^2 = 2 - 2e^{-d^2/(2\ell^2)}$, flat beyond a few $\ell$ | :numref:`sec_mdl-ipm-mmd` |
| samples of both, a 1-Lipschitz critic | WGAN | $W_1$ | $d$ | :numref:`sec_mdl-optimal-transport` |
| model samples, the model's density at them, the unnormalized target | variational inference, VAE posterior | reverse KL | $\infty$ | :numref:`sec_mdl-fwd-vs-rev-kl` |
| model score, data samples | score matching, diffusion models | Fisher | undefined (a point mass has no score) | :numref:`sec_mdl-fisher-divergence` |
| model score, data samples | goodness-of-fit tests, sampler quality | KSD | undefined (a point mass has no score) | :numref:`sec_mdl-ksd` |

从上往下读，这张表就是一份实用的决策指南，因为它的行是按模型能提供什么来排序的。
只要你能计算模型的归一化密度，且它在数据可能出现之处恒为正，就用最大似然训练：
forward KL 只需要数据，给出无偏的样本估计，并对遗漏任何数据众数施加惩罚。当模型
只能生成样本时，你有三个选择。像 GAN 中那样训练一个可学习的判别器
（:numref:`sec_basic_gan`）是图像等复杂数据的仅样本模型的标准选择，因为我们无法
预先知道哪些特征能区分真实样本与生成样本。如今这些大多是蒸馏自扩散模型的单步
生成器与隐式自编码器的解码器。可学习判别器的缺点是估计出的散度向下有偏，且当模型
远离数据时会变得平坦（:numref:`sec_mdl-f-gan-dual`）。最优的 1-Lipschitz 判别器
没有这样的平坦区段，因为 $W_1$ 在每个距离上都保持恒定斜率。不过，训练出的判别器
未必表现得像其最优版本：在 :numref:`subsec_gan_objectives_separated_start` 的实验
中，训练出的 logistic 判别器在远处的生成样本上仍有斜率，而由通常的双侧梯度惩罚
维持在单位斜率附近的 $W_1$ 判别器会把它的生成器带到数据处并越过它。固定核完全
免去训练第二个网络，并在任何维度上达到 $O(N^{-1/2})$ 的估计误差
（:numref:`sec_mdl-ipm-mmd`），是双样本检验与样本评估的理想选择。它通常作用于
学到的特征，因为固定核的 MMD 随原始数据维度增长而减弱，且其梯度在几个长度尺度
之外消失。

最后三行覆盖归一化常数未知的情形。当*目标*密度未归一化而*模型*同时提供样本与
可计算的密度时（如变分推断），适用 reverse KL，但冒着坍缩到单个众数的风险。当
模型本身只能通过其分数了解时，Fisher 散度（经分数匹配）是自然的选择，前提是我们在
多个尺度上加噪，以免它看不见远处的众数权重，正如扩散模型所做的那样
（:numref:`sec_diffusion-denoising`）。

这张表告诉我们每个目标针对*哪种*比较，却没有告诉我们从有限数据估计它有多可靠。
前三节的每个基于样本的估计量（判别器界、$\textrm{MMD}^2$ 与 $\mathrm{KSD}^2$）
都带有估计误差，而判别器界还向下有偏。接下来两节从比较两个分布转向度量两个随机
变量之间的依赖：:numref:`sec_mdl-mutual-information` 用 KL 散度定义一个变量能告诉
我们多少关于另一个变量的信息，:numref:`sec_mdl-mi-estimation` 则问 $n$ 对样本实际
能认证多少依赖。

## 小结

即使模型的归一化常数难以计算，我们也能通过它的分数——对数密度关于输入的梯度——
把它与数据比较，因为常数在求导时消失了。Fisher 散度平均了数据分数与模型分数之间
的平方差，而 Stein 恒等式通过一次分部积分消去了未知的数据分数，从而得到分数匹配。
然而由于分数纯粹是局部的，它们看不到概率质量在远距离众数之间如何分配：对两个相距
十个标准差的混合分布，Fisher 散度降到 $4 \times 10^{-6}$，而 KL 散度保持在
$0.339$ nat。把 Stein 恒等式改用于模型则得到核 Stein 散度，它仅用模型的分数即可
检验样本。归根结底，正确的训练目标取决于你的模型能提供什么：归一化密度、样本，
还是分数。

## 练习

1. **Fisher 散度与 Stein 矩。** 回忆 $\mathcal{N}(\mu, \sigma^2)$ 的分数是
   $-(x - \mu)/\sigma^2$。
    1. 计算闭式下 :eqref:`eq_mdl-fisher-div-def` 中 $\mathcal{N}(\mu_1, \sigma_1^2)$
       与 $\mathcal{N}(\mu_2, \sigma_2^2)$ 之间的 Fisher 散度，并验证当方差相等时
       它化简为 $(\mu_1 - \mu_2)^2 / (2\sigma^4)$。Fisher 散度是对称的吗？
    1. 把 $\mathcal{N}(0, 1)$ 的 Stein 恒等式 :eqref:`eq_mdl-stein-identity` 应用于
       $g(x) = x^k$，推导递推式 $\mathbb{E}[X^{k+1}] = k\, \mathbb{E}[X^{k-1}]$，
       并用它计算 $\mathbb{E}[X^4]$ 与 $\mathbb{E}[X^6]$。对任何满足恒等式条件的
       密度，$g(x) = 1$ 给出什么？
    1. 设 $\mathbb{R}$ 上的分布 $P$ 有各阶有限的矩，且对每个多项式 $g$ 满足
       $\mathbb{E}_P[g'(X) - X g(X)] = 0$。利用正态分布由其矩唯一确定这一事实，
       解释为什么 $P = \mathcal{N}(0, 1)$。现在令
       $P(X = 1) = P(X = -1) = \tfrac{1}{2}$，证明它对每个次数不超过 $2$ 的多项式
       $g$ 都满足恒等式，却对 $g(x) = x^3$ 失败。这对只在固定次数以下的多项式上
       检验 Stein 恒等式的拟合优度检验意味着什么？
   :exlabel:`ex_mdl-divergences-distances-fisher-stein`

1. [code] **分数对混合权重的盲区。** ● 设
   $P_w = w\, \mathcal{N}(-m, 1) + (1 - w)\, \mathcal{N}(m, 1)$。
    1. 正文计算了 $m \in \{1, 3, 5\}$ 时的 $D_{\textrm{F}}(P_{0.7}\|P_{0.3})$ 与
       $D_{\textrm{KL}}(P_{0.7}\|P_{0.3})$。把计算扩展到 $m \in \{1, \ldots, 6\}$。
       证明 KL 散度趋近于 $0.4 \log\tfrac{7}{3} \approx 0.339$，并通过将
       $\log D_{\textrm{F}}$ 对 $m^2$ 拟合来确定 Fisher 散度的衰减率。
    1. 从分量的责任出发推导分数公式 $s_w(x) = -x + m \tanh(m x - c_w)$。证明
       $s_{0.7}$ 与 $s_{0.3}$ 在 $x = 0$ 处相差最大，差为 $0.8\,m$；并把 $u = m x$
       代入 Fisher 散度积分，证明它在大 $m$ 时按 $C\, m\, e^{-m^2/2}$ 缩放，其中
       $C$ 只依赖于权重。将此与你在 (a) 中拟合的速率比较。这对分数匹配学到的
       混合权重意味着什么 :cite:`Wenliang.Kanagawa.2020`？
    1. 给两个混合的样本都加上独立的 $\mathcal{N}(0, \sigma^2)$ 噪声，把每个分量
       变为 $\mathcal{N}(\pm m, 1 + \sigma^2)$。在 $m = 5$ 时对
       $\sigma \in \{0, 0.5, 1, 2\}$ 重复 (a)。加噪如何影响每个散度？重噪声揭示
       混合权重但模糊每个众数的形状，轻噪声则相反。为什么在多个噪声水平上匹配
       分数的模型能同时恢复两者 :cite:`song2019generative`？
    1. 设 $P_t$ 与 $Q_t$ 表示对两者都加上独立 $\mathcal{N}(0, t)$ 噪声之后的两个
       分布。对两个方差同为 $\sigma^2$（加噪后升为 $\sigma^2 + t$）的高斯，从正文
       中的闭式验证
       $\frac{d}{dt} D_{\textrm{KL}}(P_t\|Q_t) = -D_{\textrm{F}}(P_t\|Q_t)$。
       该恒等式对每一对光滑密度都成立。在 $m = 5$、$t \in \{1, 4, 9\}$ 时用有限
       差分对这两个混合确认它，并得出结论
       $D_{\textrm{KL}}(P\|Q) = \int_0^\infty D_{\textrm{F}}(P_t\|Q_t)\, dt$。
       在哪个噪声水平上 Fisher 散度最大？这个积分告诉我们，在单一噪声水平上匹配
       分数与在所有噪声水平上匹配分数相比如何 :cite:`Song.Durkan.Murray.ea.2021`？
    1. 核 Stein 散度有同样的盲区。在网格上用数值积分对这两个混合求
       :eqref:`eq_mdl-ksd-score-diff`，使用 $\ell = 1$ 的 RBF 核与
       $m \in \{1, 3, 5\}$，并与正文中的 Fisher 散度比较（在 $m = 5$ 时你应当
       得到大约 $10^{-11}$）。改编正文中的 `ksd2_population`，把数据分布从
       $\mathcal{N}(0, 1)$ 换成 $P_{0.7}$。一对点中的两个点必须都落在哪里才能
       有贡献，该区域相对于 $\ell$ 有多宽？由此得出 $\mathrm{KSD}^2$ 按 $e^{-m^2}$
       衰减的结论。选择更小的长度尺度会有帮助吗？
   :exlabel:`ex_mdl-divergences-distances-score-blindness`

1. **高斯模型的分数匹配。** 设数据分布 $P$ 的均值为 $a$、方差为 $v$，取模型
   $Q = \mathcal{N}(\mu, \sigma^2)$，并记
   $J = \mathbb{E}_P\big[\tfrac{1}{2} s_Q^2 + s_Q'\big]$ 为
   :eqref:`eq_mdl-score-matching-line` 中依赖模型的部分。
    1. 证明 $J = \big(v + (a - \mu)^2\big)/(2\sigma^4) - 1/\sigma^2$，并验证无论
       $P$ 的其余部分如何，它都在 $\mu = a$ 与 $\sigma^2 = v$ 处最小。将此与最小化
       forward KL 散度的高斯（:numref:`sec_mdl-fwd-vs-rev-kl`）比较。
    1. 在最小值处 $J = -1/(2v)$，于是从 $P$ 到其最佳高斯近似的 Fisher 散度为
       $\tfrac{1}{2}\big(\mathbb{E}_P[s_P^2] - 1/v\big)$。对 $g(x) = x - a$ 应用
       $P$ 的 Stein 恒等式，再用 Cauchy--Schwarz 不等式，证明
       $\mathbb{E}_P[s_P^2] \geq 1/v$，且当且仅当 $P$ 是高斯分布时取等号。哪个
       给定方差的密度具有最小的均方分数？
    1. 把模型重新参数化为
       $\tilde{q}_{\boldsymbol{\theta}}(x) = \exp(\theta_1 x + \theta_2 x^2)$。
       证明 $J$ 是 $\boldsymbol{\theta}$ 的二次函数，因此分数匹配归结为求解关于
       数据矩的两个线性方程。证明对任何指数族模型
       $\tilde{q}_{\boldsymbol{\theta}}(x) = \exp\big(\boldsymbol{\theta}^\top \boldsymbol{\phi}(x)\big)$
       亦是如此。最大似然反而需要计算什么？
   :exlabel:`ex_mdl-scores-gaussian-score-matching`

1. [code] **一个未归一化的四次分布。** 设
   $\tilde{q}_\theta(x) = e^{-\theta x^4/4}$，$\theta > 0$。
    1. 计算分数。对 $g(x) = x$ 与 $g(x) = x^3$ 应用 Stein 恒等式，证明在模型下
       $\mathbb{E}[X^4] = 1/\theta$ 与 $\mathbb{E}[X^6] = (3/\theta)\, \mathbb{E}[X^2]$，
       而无须计算归一化常数。带多项式 $g$ 的 Stein 恒等式也能确定
       $\mathbb{E}[X^2]$ 吗？
    1. 正文导出了分数匹配估计量
       $\hat\theta = 3\, \overline{x^2} / \overline{x^6}$，其中横杠表示样本均值。
       证明归一化常数按 $Z(\theta) = \theta^{-1/4} Z(1)$ 缩放，且最大似然给出
       $\hat\theta = 1 / \overline{x^4}$。利用 (a) 论证：在来自该模型的大样本上，
       两个估计量都收敛到真实的 $\theta$，即使它们是数据的不同函数。
    1. 若 $U$ 服从形状参数 $\tfrac{1}{4}$、尺度 $1$ 的 Gamma 分布，则带随机符号的
       $(4U/\theta)^{1/4}$ 的密度为 $\tilde{q}_\theta / Z(\theta)$。在 $\theta = 1$
       时抽取 $1{,}000$ 个点，计算两个估计量，并重复 $2{,}000$ 次。哪个估计量的
       标准差更小，相差多少倍？分数匹配为避开 $Z$ 付出了什么代价？
    1. 现在假设数据是标准正态的（如 KSD 实验中那样），因此没有四次模型是精确的。
       在大样本上，(b) 中的两个估计量分别收敛到
       $3\, \mathbb{E}[X^2]/\mathbb{E}[X^6] = \tfrac{1}{5}$ 与
       $1/\mathbb{E}[X^4] = \tfrac{1}{3}$。在两个拟合的分数处求
       `ksd2_population` 的值，并找到使其最小的 $\theta$。三个准则选出了三个不同
       的四次分布。为什么这不是矛盾？在什么条件下三者会一致？
   :exlabel:`ex_mdl-scores-unnormalized-quartic`

1. [code] **Stein 核的长度尺度。** 设数据为 $P = \mathcal{N}(0, 1)$（如 KSD 实验
   中那样），使用长度尺度为 $\ell$ 的 RBF 核。
    1. 对模型 $\mathcal{N}(\mu, 1)$，用 :eqref:`eq_mdl-ksd-score-diff` 证明
       $\mathrm{KSD}^2 = \mu^2\, (1 + 2/\ell^2)^{-1/2}$。它在 $\ell \to \infty$ 时的
       极限是什么？哪个单个检验函数 $g$ 能产生与 $\mathbb{E}_P[g' + g\, s_Q]$ 的
       平方相同的极限？
    1. 对模型 $\mathcal{N}(0, 4)$（其分数为 $-x/4$），证明
       $\mathrm{KSD}^2 = \tfrac{9}{16}\, \ell\, (\ell^2 + 2)^{-3/2}$。
       （提示：用独立变量 $X + X'$ 与 $X - X'$ 改写 $X X'$。）证明该值在数据的
       标准差 $\ell = 1$ 处最大，并在 $\ell \to \infty$ 时趋于零。用你在 (a) 中的
       答案解释这个极限。
    1. 在 $\ell \in \{0.25, 1, 4, 16\}$ 处用 `ksd2_population` 验证这两个公式，并
       对分数为 $-x^3$ 的四次模型计算相应的四个值。为什么没有哪个单一长度尺度
       能对所有错误的模型都最优？
   :exlabel:`ex_mdl-scores-ksd-length-scale`

[Discussions](https://d2l.discourse.group/t/36896)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §37.5]{.kicker}

基于分数的分布比较<br>**Stein 分数函数 · Fisher 散度 · 众数权重盲区 · Stein 恒等式 · 分数匹配 · KSD**
:::
:::

::: {.slide title="基于能量的模型中难以处理的归一化常数"}
[Motivation: Unnormalized Densities]{.kicker}

::: {.cols .vc}
::: {.col}
**基于能量的模型（EBM）** 定义 $q_{\boldsymbol{\theta}}(\mathbf{x}) = e^{-E_{\boldsymbol{\theta}}(\mathbf{x})} / Z(\boldsymbol{\theta})$，其归一化积分为 $Z(\boldsymbol{\theta}) = \int_{\mathbb{R}^n} e^{-E_{\boldsymbol{\theta}}(\mathbf{x})}\,d\mathbf{x}$：

$$s_Q(\mathbf{x}) = \nabla_{\mathbf{x}}\log q_{\boldsymbol{\theta}}(\mathbf{x}) = -\nabla_{\mathbf{x}} E_{\boldsymbol{\theta}}(\mathbf{x})$$

- **为什么 MLE 与 GAN 举步维艰：** MLE 需要难以处理的 $\nabla_{\boldsymbol{\theta}}\log Z(\boldsymbol{\theta})$，而 GAN/MMD/$W_1$ 需要来自 $Q_{\boldsymbol{\theta}}$ 的昂贵的 Langevin MCMC 样本。
- **分数的逃生通道：** 对输入 $\mathbf{x}$ 求导在一次次反向传播中消去 $\log Z(\boldsymbol{\theta})$。
:::

::: {.col .fig}
@fig:ch37-info-ebm-score-escape
:::
:::
:::

::: {.slide title="分数函数消去归一化常数 Z"}
[Log-Density Gradients]{.kicker}

在每一点 $\mathbf{x} \in \mathbb{R}^n$，**(Stein) 分数**都指向对数密度上升最陡的方向：

::: {.cols .vc}
::: {.col}
- **定义与 $Z$ 不变性：** 由于 $\nabla_{\mathbf{x}} \log Z = \mathbf{0}$：
  $$s_Q(\mathbf{x}) = \nabla_{\mathbf{x}} \log q(\mathbf{x}) = -\nabla_{\mathbf{x}} E(\mathbf{x})$$
- **高斯回复弹簧：** 对 $\mathcal{N}(\mu, \sigma^2)$，$s(x) = -\frac{x - \mu}{\sigma^2}$ 以刚度 $1/\sigma^2$ 把 $x$ 拉向 $\mu$。
- **混合分布的交接：** 对 $p(x) = \sum_k w_k p_k(x)$，链式法则把每个分量的分数按其后验责任 $r_k(x) = \frac{w_k p_k(x)}{p(x)}$ 加权：
  $$s(x) = \sum_k r_k(x)\,s_k(x)$$
:::

::: {.col .fig}
@fig:mdl-it-score-field
:::
:::
:::

::: {.slide title="代码中的稳定混合分数"}
[Log-Domain Responsibility Weighting]{.kicker}

减去最大的对数分量 $c_{\max}(x)$ 可以避免混合对数密度与分数在尾部下溢：

@mdl-scores-score-based-comparisons-3

@divergences-distances-score
:::

::: {.slide title="Fisher 散度比较分数场"}
[Mean Squared Score Discrepancy]{.kicker}

**Fisher 散度**度量数据分数 $s_P(\mathbf{x})$ 与模型分数 $s_Q(\mathbf{x})$ 之间的期望平方欧氏距离，在数据分布 $P$ 下平均：

$$D_{\textrm{F}}(P \| Q) = \frac{1}{2}\mathbb{E}_{\mathbf{x} \sim P}\Big[\big\|s_P(\mathbf{x}) - s_Q(\mathbf{x})\big\|_2^2\Big]$$

- **连通支撑上的不可辨别性：** 显然 $D_{\textrm{F}}(P \| Q) \ge 0$。若 $p$ 与 $q$ 在**连通**区域上严格为正且光滑，则 $s_P = s_Q$ $\implies$ $\nabla(\log p - \log q) = \mathbf{0}$ $\implies$ $p(\mathbf{x}) = c\,q(\mathbf{x})$，而 $\int p = \int q = 1$ 迫使 $c = 1$（$P = Q$）。
- **坐标尺度依赖（$1/x^2$ 单位 vs. 无量纲 nat）：**
  对相距 $\Delta = |\mu_1 - \mu_2|$ 的两个高斯 $\mathcal{N}(\mu_1, \sigma^2)$ 与 $\mathcal{N}(\mu_2, \sigma^2)$，分数差恒为 $\Delta/\sigma^2$，给出：
  $$D_{\textrm{F}}(P \| Q) = \frac{\Delta^2}{2\sigma^4} \qquad \text{whereas} \qquad D_{\textrm{KL}}(P \| Q) = \frac{\Delta^2}{2\sigma^2}$$
  坐标尺度翻倍（$x \mapsto 2x$）使 $D_{\textrm{KL}}$ 不变，却把 $D_{\textrm{F}}$ 除以 $4$。
:::

::: {.slide title="分数比较的众数权重盲区"}
[Why Connected Support Matters]{.kicker}

::: {.cols .vc}
::: {.col}
在间隔 $m = 5$ 下比较 $P_w = w\,\mathcal{N}(-m, 1) + (1 - w)\,\mathcal{N}(m, 1)$ 的 $P_{0.7}$ 与 $P_{0.3}$：

$$s_w(x) = -x + m\tanh(mx - c_w), \qquad c_w = \tfrac12\log\frac{w}{1 - w}$$

- **在两个众数内部完全一致：** 在 $x \approx \pm m$ 附近，对 $w = 0.7$ 与 $w = 0.3$ 都有 $\tanh(\pm m^2 - c_w) \approx \pm 1$，所以 $s_{0.7}(x) \approx s_{0.3}(x) \approx -(x \mp m)$。
- **分歧藏在空旷的谷底：** 在 $x \approx 0$ 处，$p(0) \approx 1.5 \times 10^{-6}$，导致 $D_{\textrm{F}}(P_{0.7} \| P_{0.3}) \approx 4 \times 10^{-6} \approx 0$。
:::

::: {.col .fig}
@fig:ch37-info-fisher-mode-blindness
:::
:::
:::

::: {.slide title="度量 Fisher 散度的指数式崩塌"}
[Quadrature Demonstration]{.kicker}

随着众数间隔 $m$ 从 $1$ 增到 $5$，$D_{\textrm{KL}}(P_{0.7} \| P_{0.3})$ 收敛到离散权重散度 $0.7\ln\frac{7}{3} + 0.3\ln\frac{3}{7} = 0.339\text{ nats}$，而 $D_{\textrm{F}}(P_{0.7} \| P_{0.3})$ 崩塌四个数量级（$\sim e^{-m^2/2}$）：

@!mdl-divergences-distances-the-score-and-the-fisher-divergence-1
:::

::: {.slide title="多尺度噪声如何修复众数权重盲区"}
[Why Diffusion Models Perturb Data]{.kicker}

::: {.cols .vc}
::: {.col}
- **干净混合（$\sigma_{\textrm{noise}} = 0$）：** 位于 $\pm 5$ 的众数相距 $10\sigma$，谷底密度 $p(0) = 1.5 \times 10^{-6}$，使 $D_{\textrm{F}}$ 对混合权重 $w$ 失明。
- **加噪混合（$\sigma_{\textrm{noise}} = 2$）：** 与 $\mathcal{N}(0, 2^2)$ 卷积把方差展宽到 $\sigma_{\textrm{tot}}^2 = 5$（间隔 $4.47\sigma$），谷底密度提升 $10{,}000\times$ 至 $1.5 \times 10^{-2}$。
- **多尺度扩散配方（Song & Ermon, 2019）：** 高噪声架桥跨越谷底以学习全局众数权重；低噪声解析局部形状。
:::

::: {.col .fig .big}
@fig:ch37-info-multiscale-noise-bridge
:::
:::
:::

::: {.slide title="展开 Fisher 散度：未知的数据分数"}
[The Sample-Estimation Obstacle]{.kicker}

即便在单个连通的众数上，当我们只能以有限样本 $\{x_i\}_{i=1}^N$ 观察数据 $P$、没有数据分数 $s_P(x)$ 的公式时，如何最小化 $D_{\textrm{F}}(P \| Q)$？

- **在一维下展开平方分数差：**
  $$D_{\textrm{F}}(P \| Q) = \underbrace{\frac{1}{2}\mathbb{E}_{x \sim P}\big[s_P(x)^2\big]}_{\text{constant independent of } Q} - \underbrace{\mathbb{E}_{x \sim P}\big[s_P(x)\,s_Q(x)\big]}_{\text{cross term containing unknown } s_P} + \underbrace{\frac{1}{2}\mathbb{E}_{x \sim P}\big[s_Q(x)^2\big]}_{\text{direct data average of model score}}$$
- **隔离障碍：** 只有中间的交叉项 $-\mathbb{E}_P[s_P(x)s_Q(x)]$ 同时涉及未知的数据斜率 $s_P(x) = p'(x)/p(x)$ 与模型 $Q$。
- **关键洞察：** 由于 $p(x) s_P(x) = p'(x)$，交叉项是积分 $-\int p'(x) s_Q(x)\,dx$，可借分部积分消去。
:::

::: {.slide title="Stein 恒等式：对密度分部积分"}
[Eliminating Unknown Derivatives]{.kicker}

::: {.cols .vc}
::: {.col}
对任何光滑密度 $p(x) > 0$ 与在 $\pm\infty$ 处满足 $g(x)p(x) \to 0$ 的检验函数 $g(x)$：

$$\mathbb{E}_{x \sim p}\big[g'(x) + g(x)\,s_p(x)\big] = 0$$

- **一行 IBP 证明：** 由于 $p'(x) = p(x)s_p(x)$，$\int g'(x)p(x)\,dx = [gp]_{-\infty}^\infty - \int g(x)p'(x)\,dx = -\mathbb{E}_p[g(x)s_p(x)]$。
- **高斯 Stein 引理（$s_p(x) = -x$）：** 对 $X \sim \mathcal{N}(0, 1)$，$\mathbb{E}[g'(X)] = \mathbb{E}[Xg(X)]$。
:::

::: {.col .fig}
@fig:ch37-info-stein-ibp-identity
:::
:::
:::

::: {.slide title="经 Stein 恒等式的 Hyvärinen 分数匹配"}
[Training Unnormalized Models]{.kicker}

::: {.cols .vc}
::: {.col}
在 Stein 恒等式中取 $g(x) = s_Q(x)$，把未知的交叉项 $-\mathbb{E}_P[s_P s_Q]$ 替换为 $+\mathbb{E}_P[s_Q'(x)]$：

$$J(Q) = \mathbb{E}_{\mathbf{x} \sim P}\!\left[\tfrac12\|s_Q(\mathbf{x})\|_2^2 + \textrm{tr}(\nabla_{\mathbf{x}} s_Q(\mathbf{x}))\right]$$

- **既不需要 $Z$ 也不需要 $s_P$：** 最小化 $J(Q) = D_{\textrm{F}}(P \| Q) - \tfrac12\mathbb{E}_P\|s_P\|^2$ 直接在数据样本上训练未归一化模型。
- **两项的几何：** $\tfrac12\|s_Q\|^2$ 在数据点把斜率拉向 $\mathbf{0}$，而 $\textrm{tr}(\nabla s_Q) < 0$ 把对数密度向下弯成一个峰。
:::

::: {.col .fig}
@fig:ch37-info-hyvarinen-two-terms
:::
:::
:::

::: {.slide title="算例：拟合未归一化的四次分布"}
[Closed-Form Score Matching]{.kicker}

考虑把未归一化的四次密度 $\tilde{q}_\theta(x) = e^{-\theta x^4/4}$（$\theta > 0$）拟合到数据 $x_1, \ldots, x_N$，而从不计算 $Z(\theta) = \int_{-\infty}^\infty e^{-\theta x^4/4}\,dx$：

- **第 1 步（计算模型分数及其导数）：**
  $$s_Q(x) = \frac{d}{dx}\!\left(-\frac{\theta x^4}{4}\right) = -\theta x^3, \qquad s_Q'(x) = -3\theta x^2$$
- **第 2 步（写出经验分数匹配目标）：** 记 $\overline{f(x)} = \frac{1}{N}\sum_{i=1}^N f(x_i)$：
  $$\hat{J}(\theta) = \overline{\frac{1}{2}s_Q(x)^2 + s_Q'(x)} = \frac{1}{2}\theta^2\,\overline{x^6} - 3\theta\,\overline{x^2}$$
- **第 3 步（解关于 $\theta$ 的二次方程）：** 令 $\hat{J}'(\theta) = \theta\,\overline{x^6} - 3\overline{x^2} = 0$，得到由两个经验矩给出的闭式估计量 $\hat{\theta}_{\textrm{SM}} = \frac{3\overline{x^2}}{\overline{x^6}}$。
  *（注：在 $\mathbb{R}^n$ 中，计算 $\textrm{tr}(\nabla_{\mathbf{x}} s_Q(\mathbf{x})) = \sum_{i=1}^n \partial_{x_i} s_{Q,i}(\mathbf{x})$ 需要 $n$ 次反向传播，这促使了第 §{num:chap_diffusion} 章与 §{sec_mdl-score-matching-diffusion-flow} 中的 sliced 与 denoising score matching。）*
:::

::: {.slide title="作为拟合优度诊断的 Stein 算子"}
[Testing Samples Against a Score]{.kicker}

如果把角色反过来，把 Stein 恒等式应用于*模型* $Q$ 而非数据 $P$ 会怎样？定义模型 $Q$ 的线性 **Stein 算子** $\mathcal{A}_Q$：

$$(\mathcal{A}_Q g)(x) = g'(x) + s_Q(x)\,g(x) \implies \mathbb{E}_{x \sim Q}\big[(\mathcal{A}_Q g)(x)\big] = 0 \quad \text{for all test functions } g$$

- **不需要 $Z$ 或模型样本的拟合优度检验：** 给定数据样本 $x_1, \ldots, x_N \sim P$，若经验平均 $\frac{1}{N}\sum_{i=1}^N (\mathcal{A}_Q g)(x_i)$ 显著偏离 $0$，我们就能只用 $s_Q(x_i)$ 拒绝 $P = Q$。
- **$\mathbb{E}_P[\mathcal{A}_Q g]$ 究竟度量什么：** 由于 $P$ 满足自身的 Stein 恒等式 $\mathbb{E}_P[g'(x)] = -\mathbb{E}_P[s_P(x)g(x)]$，代入 $\mathbb{E}_P[g' + s_Q g]$ 得到：
  $$\mathbb{E}_{x \sim P}\big[(\mathcal{A}_Q g)(x)\big] = \mathbb{E}_{x \sim P}\Big[\big(s_Q(x) - s_P(x)\big)\,g(x)\Big]$$
  每个检验函数 $g(x)$ 探测分数差 $s_Q - s_P$ 在 $g$ 上的投影。
:::

::: {.slide title="在代码中探查平移与展宽的样本"}
[Single Test Functions Have Blind Spots]{.kicker}

把 $Q = \mathcal{N}(0, 1)$（$s_Q(x) = -x$，故 $(\mathcal{A}_Q g)(x) = g'(x) - x g(x)$）应用于来自 $\mathcal{N}(0, 1)$、$\mathcal{N}(0.5, 1)$ 与 $\mathcal{N}(0, 4)$ 的 $200{,}000$ 个抽样，说明为什么没有单个检验函数 $g$ 就足够：

@!divergences-distances-stein

- 由于 $P = \mathcal{N}(0, 4)$ 的分数差 $s_Q(x) - s_P(x) = -x - (-x/4) = -\tfrac34 x$ 是奇函数，偶函数 $g(x) = 1$ 积分为 $0$，完全漏掉了 $4\times$ 的方差误差。
:::

::: {.slide title="核 Stein 散度（KSD）与 Stein 核"}
[Supremum Over an RKHS Ball]{.kicker}

::: {.cols .vc}
::: {.col}
在 RKHS 单位球 $\|\mathbf{w}\|_2 \le 1$ 上最大化 $\mathbb{E}_P[(\mathcal{A}_Q g)(x)]$ 得到**核 Stein 散度**：

$$\mathrm{KSD}^2(P, Q) = \mathbb{E}_{x, x' \sim P}\big[k_Q(x, x')\big] = \mathbb{E}_{x, x' \sim P}\big[\Delta s(x)\,k(x, x')\,\Delta s(x')\big]$$

- **Stein 核 $k_Q(x, x')$：** 只用模型分数 $s_Q(x)$ 与 $k(x, x')$ 的导数——仅凭数据样本即可做拟合优度检验，不需要 $Z$ 或对 $Q$ 采样。
:::

::: {.col .fig}
@fig:ch37-info-ksd-stein-kernel
:::
:::
:::

::: {.slide title="在代码中计算无偏 KSD U 统计量"}
[Goodness-of-Fit Without Sampling Q]{.kicker}

使用来自 $P = \mathcal{N}(0, 1)$ 的 $N = 2{,}000$ 个数据点的单个样本，非对角 U 统计量 $\widehat{\mathrm{KSD}}^2 = \frac{1}{N(N-1)}\sum_{i \neq j} k_Q(x_i, x_j)$ 仅用它们的分数 $s_Q$ 就干净地分离了真模型与平移模型、四次模型：

@!divergences-distances-ksd
:::

::: {.slide title="分布比较族系总览"}
[Ratio, Test-Function, Transport, Score]{.kicker}

跨 §§{sec_mdl-divergences-distances}–§{num:sec_mdl-scores}，我们构造了四个分布比较族：

::: {.cols .vc}
::: {.col}
- **$f$-散度（$\mathbb{E}_Q[f(p/q)]$）：** KL、Reverse KL、$\chi^2$、Hellinger、JS、TV。尺度不变，但在不连通支撑上冻结。
- **积分概率度量（$\sup_{g \in \mathcal{G}}(\mathbb{E}_P g - \mathbb{E}_Q g)$）：** TV（$|g| \le 1/2$）、MMD（RKHS 球）、$W_1$（$\textrm{Lip}_1$）。可直接从样本估计。
- **最优传输（$\inf_\gamma \mathbb{E}_\gamma[c(x, y)]$）：** $W_1$、$W_2$（FID）、Sinkhorn。在所有距离上都有几何感。
- **基于分数（$D_{\textrm{F}}, \mathrm{KSD}$）：** 在没有归一化常数 $Z$ 的情况下比较 $\nabla_{\mathbf{x}} \log q$，但对远处的众数权重失明。
:::

::: {.col .fig}
@fig:mdl-it-divergence-taxonomy
:::
:::
:::

::: {.slide title="主决策指南：选择训练损失"}
[Matching Objectives to Model Capabilities]{.kicker}

::: {.cols .vc}
::: {.col}
- **显式归一化密度 $q_{\boldsymbol{\theta}} > 0$：** 最大似然最小化 **Forward KL**（mode-covering）。
- **可计算的 $q_{\boldsymbol{\theta}}$ + 未归一化目标 $\tilde{p}$：** 变分推断（ELBO）最小化 **Reverse KL**（mode-seeking）。
- **隐式样本生成器或 EBM：** 使用 **MMD**（闭式双样本检验）、**WGAN / Sinkhorn $W_1$**（尾部梯度不消失），或 **Score Matching / KSD**（无归一化常数 $Z$）。
:::

::: {.col .fig .big}
@fig:ch37-info-master-loss-guide
:::
:::
:::

::: {.slide title="概念自查：Fisher 缩放、KSD、归一化常数"}
[Check Your Understanding]{.kicker}

检验你对基于分数的比较的理解：

1. **坐标重缩放（$D_{\textrm{F}}$ vs. $D_{\textrm{KL}}$）：** 对 $P = \mathcal{N}(0, 1)$ vs. $Q = \mathcal{N}(1, 1)$ 计算 $D_{\textrm{F}}(P \| Q) = \frac{\Delta^2}{2\sigma^4}$ 与 $D_{\textrm{KL}}(P \| Q) = \frac{\Delta^2}{2\sigma^2}$，再对坐标翻倍的一对 $P = \mathcal{N}(0, 4)$ vs. $Q = \mathcal{N}(2, 4)$ 计算。为什么一个变了而另一个没有？
2. **闭式 KSD 预测：** 用 $\mathrm{KSD}^2(P, Q) = \mathbb{E}_{x, x' \sim P}[(s_Q - s_P)(x)k(x, x')(s_Q - s_P)(x')]$，在 RBF 核 $k(x, x') = e^{-(x-x')^2/2}$（$\ell = 1$）下计算数据 $P = \mathcal{N}(0, 1)$ 与平移模型 $Q = \mathcal{N}(1, 1)$ 之间精确的总体 $\mathrm{KSD}^2$。
3. **基于能量的模型审计：** 给定一个 EBM $\tilde{q}(\mathbf{x}) = e^{-E(\mathbf{x})}$，其 $Z$ 难以处理且没有 MCMC 采样器，再加一个数据集 $\{\mathbf{x}_i\}_{i=1}^N \sim P$，$D_{\textrm{KL}}(P \| Q)$、$\textrm{JS}$、$\textrm{MMD}$、$W_1$、$D_{\textrm{F}}$ 与 $\mathrm{KSD}$ 中哪些你能计算或优化？
:::

::: {.slide title="概念自查：Fisher 缩放、KSD、归一化常数（续）"}
[Check Your Understanding]{.kicker}

::: {.d2l-note}
**答案：**

1. **重缩放：** 在 $\mathcal{N}(0,1)\|\mathcal{N}(1,1)$（$\Delta=1, \sigma^2=1$）上，两者都等于 $1/2$。在 $\mathcal{N}(0,4)\|\mathcal{N}(2,4)$（$\Delta=2, \sigma^2=4$）上，$D_{\textrm{KL}} = \frac{4}{2(4)} = 1/2$ 保持不变，而 $D_{\textrm{F}} = \frac{4}{2(16)} = 1/8$ 降为 $1/4$，因为分数带有 $1/x$ 的单位。
2. **平移 KSD：** 由于 $s_P(x) = -x$ 且 $s_Q(x) = -(x-1)$，分数差处处为 $s_Q(x) - s_P(x) = 1$。于是 $\mathrm{KSD}^2 = \mathbb{E}_{X, X' \sim \mathcal{N}(0,1)}[e^{-(X-X')^2/2}] = (1 + 2/1)^{-1/2} = 1/\sqrt{3} \approx 0.577$（因为 $X - X' \sim \mathcal{N}(0, 2)$）。
3. **EBM 审计：** $\mathrm{KSD}^2(P, Q)$ 可直接计算，而 $D_{\textrm{F}}(P \| Q)$ 可经 Hyvärinen 分数匹配优化到数据常数 $\tfrac12\mathbb{E}_P[s_P^2]$ 的程度。Forward KL 需要 $Z$，而 JS、MMD 与 $W_1$ 需要来自 $Q$ 的样本。
:::
:::

::: {.slide title="总结：基于分数的比较与目标"}
[Key Takeaways]{.kicker}

| 概念 / 方法 | 数学公式 | 关键性质 / 要求 | 深度学习角色与局限 |
|:--|:---|:---|:---|
| **Stein 分数** | $s_Q(\mathbf{x}) = \nabla_{\mathbf{x}} \log q(\mathbf{x}) = -\nabla_{\mathbf{x}} E(\mathbf{x})$ | 消去归一化常数 $Z = \int e^{-E(\mathbf{x})}\,d\mathbf{x}$ | 指向高密度众数的回复力向量场 |
| **Fisher 散度** | $D_{\textrm{F}}(P \| Q) = \tfrac12\mathbb{E}_P[\|s_P(\mathbf{x}) - s_Q(\mathbf{x})\|_2^2]$ | 单位 $1/x^2$；在连通支撑上 $0 \iff P = Q$ | 在权重互换的隔离众数上按 $\sim e^{-m^2/2}$ 衰减 |
| **Stein 恒等式** | $\mathbb{E}_{x \sim p}[g'(x) + g(x)s_p(x)] = 0$ | 分部积分，假定 $g(x)p(x) \to 0$ | 把未知的密度导数转化为样本期望 |
| **分数匹配** | $J(Q) = \mathbb{E}_P[\tfrac12\|s_Q(\mathbf{x})\|_2^2 + \textrm{tr}(\nabla_{\mathbf{x}} s_Q(\mathbf{x}))]$ | 等于 $D_{\textrm{F}}(P \| Q) - \tfrac12\mathbb{E}_P[\|s_P\|^2]$ | 无须 $Z$ 训练 EBM 与扩散模型（配合多尺度噪声） |
| **核 Stein（KSD）** | $\mathrm{KSD}^2(P, Q) = \mathbb{E}_{x,x' \sim P}[k_Q(x, x')]$ | 核平滑的分数差 $\mathbb{E}_P[\Delta s(x) k(x,x') \Delta s(x')]$ | 只需 $s_Q$ 与数据样本的非参数拟合优度检验 |
:::




