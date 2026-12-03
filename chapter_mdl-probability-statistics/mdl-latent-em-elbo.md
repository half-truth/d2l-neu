# 潜变量、EM 与 ELBO
:label:`sec_mdl-latent-em-elbo`

我们在 :numref:`sec_mdl-maximum_likelihood` 中遇到的每一个似然，都是干净的因子乘积，每个观测对应一个因子，因此取对数就把它变成了可以逐项求导的和。这种便利建立在一个不声张的假设上：模型生成的一切我们都能观测到。

实践中，我们常常缺失关键的一块数据。想象收集了来自两个不同总体的 $500$ 个测量值，$300$ 个来自其中一个、$200$ 个来自另一个，结果却发现没人记录过哪个测量来自哪个总体。如果那些标签还在，拟合模型时每个总体只需一行：一个混合比例、一个均值和一个方差。没有它们，每个测量值的概率就变成对它可能来自的两个总体的求和。不幸的是，和的对数无法拆开；每个参数都纠缠在每一项里，令梯度为零得到的方程没有闭式解。只要一个模型通过隐藏结构解释观测，同样的障碍就会出现：客户的聚类、文档的主题，或生成器转成图像的那个随机编码。这类未被观测的量称为*潜变量*。

本节的核心思想简单却出人意料地有效：用概率而非硬标签去猜测我们看不到的东西，然后把这些软猜测当作真实数据来拟合模型。这个思想之所以可行，是因为我们的猜测甚至不必正确。对*任何*概率猜测，由此得到的简单目标都位于真实对数似然之下，并且恰在猜测等于隐藏标签上的后验分布时与对数似然相切。这个下界是要记住的关键结果。期望最大化直接爬升它，而变分推断与变分自编码器则在精确后验不可及时近似地爬升它。

我们将把这一个思想从头到尾展开：先建立混合模型，再推导下界并度量它的间隙，最后在我们那 $500$ 个点上运行由此得到的算法——一次从能恢复两个总体的起点出发，一次从会卡住的对称起点出发。


```{.python .input #mdl-latent-em-elbo-latent-variables-em-and-the-elbo}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #mdl-latent-em-elbo-latent-variables-em-and-the-elbo}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #mdl-latent-em-elbo-latent-variables-em-and-the-elbo}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #mdl-latent-em-elbo-latent-variables-em-and-the-elbo}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 混合模型

让我们把这个缺失标签的谜题翻译成符号。带潜变量 $z$ 的概率模型指定了隐藏量与观测量上的联合分布，

$$
p(x, z\mid\boldsymbol{\theta}) = p(z\mid\boldsymbol{\theta})\, p(x \mid z, \boldsymbol{\theta}),
$$

而我们只观测到其中的 $x$。为计算我们实际所见之物的似然，必须把隐藏变量的所有可能取值求和消去（当 $z$ 连续时则是积分消去），得到*边缘*似然：

$$
p(x\mid\boldsymbol{\theta}) = \sum_{z} p(z\mid\boldsymbol{\theta})\, p(x\mid z, \boldsymbol{\theta}).
$$
:eqlabel:`eq_mdl-marginal-lik`

也就是说，模型对 $x$ 的概率把模型可能生成 $x$ 的每一种方式都加了起来，隐藏变量的每个取值对应一项。

最典型的例子是**高斯混合模型**（GMM）。这里潜变量 $z \in \{1,\ldots,K\}$ 以混合概率 $\pi_k$ 选中分量 $k$，观测随后从该分量的高斯分布中抽取，$x \mid z{=}k \sim \mathcal{N}(\mu_k, \sigma_k^2)$。把 $n$ 个观测放在一起，负对数似然（NLL）为

$$
\ell(\boldsymbol{\theta})
  = -\sum_{i=1}^n \log\Big(\sum_{k=1}^K \pi_k\, \mathcal{N}(x_i;\, \mu_k, \sigma_k^2)\Big),
\qquad \boldsymbol{\theta} = (\pi_k, \mu_k, \sigma_k)_{k=1}^K.
$$

所有麻烦都来自那个坐在对数*内部*的求和。对数停在混合处，永远到不了各个高斯密度，而它若到达那里，本会抵消指数、只留下一个简单的二次式。与*完整数据*问题比较一下：如果有神谕把每个标签 $z_i$ 交给我们，似然就会按分量干净地分开，极大似然也就归结为我们已经知道的估计量。每个混合权重 $\pi_k$ 就简单地是归属于分量 $k$ 的点的比例，正如 :numref:`sec_mdl-maximum_likelihood` 中的硬币偏置估计量 $\hat\theta = n_H/n$；而 $\mu_k$ 与 $\sigma_k^2$ 就是这些点的普通样本均值与方差。既然问题只在标签缺失时才变难，一个自然的策略便浮现出来：把缺失的标签估计为概率，然后求解那个容易的完整数据问题。

对单个点，这样的概率猜测是什么样子？考虑两个等权分量 $\mathcal{N}(-1, 1)$ 与 $\mathcal{N}(1, 1)$ 下位于 $x = 0.5$ 的一个观测。它们在 $x = 0.5$ 处的密度分别正比于 $e^{-(1.5)^2/2} = e^{-1.125}$ 与 $e^{-(0.5)^2/2} = e^{-0.125}$，于是贝叶斯法则给左侧分量分配后验概率

$$
\frac{e^{-1.125}}{e^{-1.125}+e^{-0.125}} = \frac{1}{1+e} = 0.27.
$$

贝叶斯法则并不强求一个硬性选择，而是把这个点按 $27\%$ 对 $73\%$ 分给两个分量。把观测移到很靠右处，比如 $x = 3$，后验便有 $99.8\%$ 的把握认为它属于右侧分量；把它放在中点 $x = 0$，划分就是均匀的 $50\%$--$50\%$。软猜测在数据清晰处自信，在分量重叠处恰当地犹豫（:numref:`fig_mdl-prob-soft-resp`）。

![软分配即密度高度之比，作用于两个等权分量 $\mathcal{N}(-1,1)$ 与 $\mathcal{N}(1,1)$。(a) 在 $x=0.5$ 处密度高度为 $h_1$ 与 $h_2$，左侧分量分得的份额为 $r_1=h_1/(h_1+h_2)=0.27$。(b) 两个后验概率 $r_1(x)$ 与 $r_2(x)$：在 $x=0$ 处均分，在 $x=0.5$ 处为 $0.27$ 对 $0.73$，在 $x=3$ 处右侧分量的概率为 $0.998$。](../img/mdl-prob-soft-resp.svg)
:label:`fig_mdl-prob-soft-resp`

## 证据下界

要把这个直觉策略变成带数学保证的算法，我们构造对数似然的一个下界，让对数重新回到求和内部。设 $q(z)$ 是潜变量上的*任意*概率分布，代表我们的软猜测。我们在边缘似然内部乘除 $q(z)$，并应用詹森不等式：由于对数函数是凹的，$\log \mathbb{E}[\cdot] \ge \mathbb{E}[\log(\cdot)]$（:numref:`subsec_mdl-jensen`）。于是得到

$$
\log p(x\mid\boldsymbol{\theta})
  = \log \sum_z q(z)\, \frac{p(x,z\mid\boldsymbol{\theta})}{q(z)}
  \;\ge\; \sum_z q(z) \log \frac{p(x,z\mid\boldsymbol{\theta})}{q(z)}
  \;=:\; \mathcal{L}(q, \boldsymbol{\theta}).
$$
:eqlabel:`eq_mdl-elbo`

这里求和遍历所有满足 $q(z) > 0$ 的 $z$。如果 $q$ 恰好在某个联合分布为正的 $z$ 上取了零概率，第一个等号就变成 $\ge$，界仍然成立。注意边缘 $p(x\mid\boldsymbol{\theta})$ 对潜变量 $z$ 扮演的角色，与证据 $P(X)$（:numref:`subsec_mdl-map` 中贝叶斯法则的分母）对模型参数扮演的角色相同：它是把所有未观测量求和消去之后，观测数据的概率。正因如此它也被称为*证据*，而右端 $\mathcal{L}(q, \boldsymbol{\theta})$ 被称为**证据下界**（**ELBO**）。把比值的对数拆开，ELBO 就分成两块一目了然的部分：

$$
\mathcal{L}(q,\boldsymbol{\theta})
  = \mathbb{E}_{q}\big[\log p(x,z\mid\boldsymbol{\theta})\big] + H(q).
$$

第一项是期望*完整数据*对数似然，即我们的简单目标在软猜测 $q$ 下的平均。第二项是猜测的熵，它完全不依赖 $\boldsymbol{\theta}$。更好的是，我们可以精确度量 ELBO 与真实对数似然之间的间隙：它是一个 KL 散度，而 EM 与变分推断都建立在这一个恒等式上。

**命题（ELBO 间隙是一个 KL 散度）。** *对每个 $\boldsymbol{\theta}$ 以及每个在后验 $p(z\mid x,\boldsymbol{\theta})$ 的支撑集之外不分配任何质量的分布 $q$，*

$$
\log p(x\mid\boldsymbol{\theta})
  = \mathcal{L}(q,\boldsymbol{\theta})
  + D_{\textrm{KL}}\big(q(z)\,\|\,p(z\mid x,\boldsymbol{\theta})\big).
$$
:eqlabel:`eq_mdl-elbo-gap`

*因此 $\mathcal{L}(q,\boldsymbol{\theta}) \le \log p(x\mid\boldsymbol{\theta})$，等号成立当且仅当 $q$ 等于后验 $p(z\mid x,\boldsymbol{\theta})$。*

**证明。** 把贝叶斯法则 $p(z\mid x,\boldsymbol{\theta}) = p(x,z\mid\boldsymbol{\theta})/p(x\mid\boldsymbol{\theta})$ 直接代入 KL 散度的定义：

$$
D_{\textrm{KL}}\big(q \,\|\, p(z\mid x,\boldsymbol{\theta})\big)
  = \mathbb{E}_q\!\left[\log \frac{q(z)\, p(x\mid\boldsymbol{\theta})}{p(x,z\mid\boldsymbol{\theta})}\right]
  = \log p(x\mid\boldsymbol{\theta}) - \mathcal{L}(q,\boldsymbol{\theta}),
$$

其中 $\log p(x\mid\boldsymbol{\theta})$ 因为不依赖 $z$ 而直接从期望中提出来。整理即得 :eqref:`eq_mdl-elbo-gap`。由吉布斯不等式（:numref:`subsec_mdl-max-entropy-derivation`），KL 散度总是非负，且当且仅当它的两个参数相同时为零。$\blacksquare$

让我们在上一小节的 $x = 0.5$ 这个具体例子上检验该恒等式。那里真实的对数证据为 $\log p(x) = -1.42$。若采用犹豫不决的猜测 $q = (\tfrac{1}{2}, \tfrac{1}{2})$，ELBO 的值为 $-1.54$，缺掉的 $0.12$ 奈特正是从 $(\tfrac{1}{2}, \tfrac{1}{2})$ 到后验 $(0.27, 0.73)$ 的精确 KL 散度。换句话说，界之所以低于对数证据，只是因为我们的猜测与真实后验不匹配，别无其他原因。:numref:`fig_mdl-prob-elbo` 展示了这个下界随 $\boldsymbol{\theta}$ 变化的情形。

![证据与其下界。对固定的猜测 $q$，ELBO $\mathcal{L}(q,\theta)$ 在每个 $\theta$ 处都位于证据 $\log p(x\mid\theta)$ 之下，两条曲线之间的垂直间隙是从 $q$ 到后验 $p(z\mid x,\theta)$ 的 KL 散度。在 EM 中，E 步把 $q$ 设为当前迭代 $\theta^{(t)}$ 处的后验，使间隙闭合，于是界在那里与证据相切；M 步接着把界爬升到它的峰值 $\theta^{(t+1)}$。因为界在 $\theta^{(t)}$ 处与证据相切且从不升到它之上，$\theta^{(t+1)}$ 处的证据保证不低于 $\theta^{(t)}$ 处。](../img/mdl-prob-elbo.svg)
:label:`fig_mdl-prob-elbo`

## 期望最大化

ELBO 恒等式把我们困难的优化问题变成了 $\mathcal{L}(q, \boldsymbol{\theta})$ 上的**坐标上升**：固定一个自变量、对另一个求极大，然后交换角色、重复。给定由独立观测组成的数据集 $X = \{x_1,\ldots,x_n\}$，界分别作用于每个观测并在数据集上求和，每个数据点对应一个猜测 $q_i$。**期望最大化**（EM）算法就在这两个坐标之间交替 :cite:`Dempster.Laird.Rubin.1977`：

* **E 步。** 固定 $\boldsymbol{\theta}^{(t)}$，对猜测 $q_i$ 求极大。由 :eqref:`eq_mdl-elbo-gap` 的等号条件，每个点的最优选择就是它的精确后验 $q_i^{(t)}(z) = p(z \mid x_i, \boldsymbol{\theta}^{(t)})$。这使每个 KL 间隙都归零，并让界在当前参数处*变紧*：$\sum_i \mathcal{L}(q_i^{(t)}, \boldsymbol{\theta}^{(t)}) = \log P(X\mid\boldsymbol{\theta}^{(t)})$。
* **M 步。** 固定猜测 $q_i^{(t)}$，对参数 $\boldsymbol{\theta}$ 求极大：

  $$
  \boldsymbol{\theta}^{(t+1)} = \mathop{\mathrm{argmax}}_{\boldsymbol{\theta}} \sum_i \mathbb{E}_{q_i^{(t)}}\big[\log p(x_i, z\mid\boldsymbol{\theta})\big],
  $$

  其中熵项 $H(q_i^{(t)})$ 因为不依赖 $\boldsymbol{\theta}$ 而消失。我们又回到了容易的完整数据目标，只是用软概率替代了缺失的神谕标签。

为什么可以信任这个交替过程？因为 :numref:`fig_mdl-prob-elbo` 中的几何形状保证每一步都改进（或至少保持）真实对数似然。

**命题（EM 从不降低似然）。** *每次 EM 迭代都满足 $\log P(X\mid\boldsymbol{\theta}^{(t+1)}) \ge \log P(X\mid\boldsymbol{\theta}^{(t)})$。*

**证明。** 把三条一行即可写出的事实串联起来：

$$
\log P(X\mid\boldsymbol{\theta}^{(t+1)})
  \;\ge\; \sum_i \mathcal{L}\big(q_i^{(t)}, \boldsymbol{\theta}^{(t+1)}\big)
  \;\ge\; \sum_i \mathcal{L}\big(q_i^{(t)}, \boldsymbol{\theta}^{(t)}\big)
  \;=\; \log P(X\mid\boldsymbol{\theta}^{(t)}).
$$

第一个不等式是在新参数处取值的 ELBO 界 :eqref:`eq_mdl-elbo`，第二个成立是因为 M 步在 $\boldsymbol{\theta}$ 上极大化该界，最后的等号则是 E 步所保证的紧性。$\blacksquare$

对我们的高斯混合模型，两步都有闭式解。E 步计算**责任度**，即点 $i$ 由分量 $k$ 生成的后验概率，正如我们为 $x = 0.5$ 手工做过的那样：

$$
r_{ik} = \frac{\pi_k\, \mathcal{N}(x_i;\, \mu_k, \sigma_k^2)}
              {\sum_{j} \pi_j\, \mathcal{N}(x_i;\, \mu_j, \sigma_j^2)}.
$$

M 步随后用责任度加权的计数与平均重新拟合每个分量。记 $n_k = \sum_i r_{ik}$ 为分配给分量 $k$ 的有效点数，得到

$$
\pi_k = \frac{n_k}{n}, \qquad
\mu_k = \frac{1}{n_k}\sum_{i} r_{ik}\, x_i, \qquad
\sigma_k^2 = \frac{1}{n_k}\sum_{i} r_{ik}\,(x_i - \mu_k)^2.
$$
:eqlabel:`eq_mdl-gmm-mstep`

注意这些公式多么眼熟：它们就是普通的完整数据估计量（混合比例、样本均值与样本方差），只是被软化了。每个数据点不再为单个分量投一张硬票，而是按自己的责任度把票分配在各分量之间。事实上，若强制所有分量共享一个固定方差 $\sigma^2$ 并令 $\sigma^2 \to 0$，责任度就会硬化为对最近均值的 $0/1$ 分配，EM 直接退化为 K-means 算法。

整个算法只需十几行代码。让我们从 $\mathcal{N}(-2, 0.8^2)$ 生成 $300$ 个点、从 $\mathcal{N}(1.5, 0.6^2)$ 生成 $200$ 个点，并写一个短函数 `em`，对 $K$ 个高斯的一维混合记录每一步的对数似然以及最终拟合的参数。

```{.python .input #maximum-likelihood-em-gmm}
rng = np.random.default_rng()
x = np.concatenate([rng.normal(-2.0, 0.8, 300), rng.normal(1.5, 0.6, 200)])

def gauss(x, mu, sigma):
    return np.exp(-0.5 * ((x - mu) / sigma)**2) / (sigma * np.sqrt(2 * np.pi))

def em(x, pi, mu, sigma, steps):
    """EM for a 1-D Gaussian mixture: log-likelihood trace and final fit."""
    pi, mu, sigma = (np.array(v, dtype=float) for v in (pi, mu, sigma))
    lls = []
    for _ in range(steps):
        joint = pi * gauss(x[:, None], mu, sigma)  # (n, K)
        lls.append(np.log(joint.sum(axis=1)).sum())
        r = joint / joint.sum(axis=1, keepdims=True)  # E-step
        n_k = r.sum(axis=0)  # M-step
        pi, mu = n_k / len(x), (r * x[:, None]).sum(axis=0) / n_k
        sigma = np.sqrt((r * (x[:, None] - mu)**2).sum(axis=0) / n_k)
    return np.array(lls), pi, mu, sigma
```

我们的命题保证对数似然永不下降，却没有说明 EM 爬升得多快。让我们从一个相当糟糕的初始猜测出发检验它：两个严重重叠、中心在 $\pm 0.5$ 的单位方差分量；运行 $30$ 次迭代，并考察前六个对数似然值与最后一步。

```{.python .input #mdl-maximum-likelihood-expectation-maximization-1}
lls, pi, mu, sigma = em(x, [0.5, 0.5], [-0.5, 0.5], [1, 1], 30)
print('steps 0-5:', lls[:6].round(1), ' step 29:', lls[-1].round(1))
print(f'pi = {pi.round(2)}, mu = {mu.round(2)}, sigma = {sigma.round(2)}')
```

对数似然爬升约 $400$ 奈特，从约 $-1{,}280$ 升到约 $-860$（这两个数字会随随机样本波动几十奈特）。值得注意的是，几乎全部增益都是立刻发生的：仅六步之后，对数似然就已在其最终值约一奈特之内，恢复出的权重、均值与尺度与真实生成参数 $(0.6, 0.4)$、$(-2, 1.5)$、$(0.8, 0.6)$ 相差约 $0.2$ 以内。

尽管收敛得如此干净，EM 仍带有四个值得了解的局限。第一个无害：置换 $K$ 个分量的标签会为每个极大值产生 $K!$ 个相同的副本。这种*标签互换*与置换神经网络隐藏单元时遇到的不可识别性是同一回事，它不会让任何一个解比另一个更差。

第二个局限后果更严重：EM 停在它遇到的第一个驻点，无论该点是否是全局极大。对称初始化尖锐地说明了这一点。在运行下一个单元之前，请停下来预测：如果两个分量以完全相同的均值与尺度出发，EM 会怎样。

```{.python .input #mdl-maximum-likelihood-expectation-maximization-2}
lls2, pi2, mu2, sigma2 = em(x, [0.5, 0.5], [0, 0], [1, 1], 30)
print(f'log-likelihood {lls2[0]:.1f} -> {lls2[-1]:.1f}, '
      f'{lls[-1] - lls2[-1]:.1f} below the previous fit')
print(f'pi = {pi2.round(2)}, mu = {mu2.round(2)}, sigma = {sigma2.round(2)}')
print(f'mean of x = {x.mean():.2f}, standard deviation of x = {x.std():.2f}')
```

两个分量从未分开。因为它们开始时完全相同，它们在每一个数据点上都得到相同的责任度，于是 M 步把它们锁在一起。EM 停在单高斯拟合上，即整个数据集的总体均值与标准差，比双聚类解低 $100$ 奈特以上。EM 的每个不动点都是似然的驻点，未必是极大值，这就是实践者要从若干随机初始化重启 EM 的原因。随机初始化打破的正是神经网络层中隐藏单元之间的同一对称性（:numref:`sec_numerical_stability`）：起始相等的单元收到相等的梯度，并永远保持相等。

第三个局限是连续混合模型的一个怪癖：似然本身无界。把第二个分量直接放在第一个数据点上，$\mu_2 = x_1$，权重 $\pi_2 = 1/n$，标准差 $\epsilon$。它在 $x_1$ 处的密度为 $\tfrac{1}{n}(2\pi)^{-1/2}\epsilon^{-1}$，而第一个分量继续覆盖其余 $n - 1$ 个点，于是

$$
\ell(\boldsymbol{\theta}) \le \log\big(n\sqrt{2\pi}\big) + \log\epsilon + \textrm{const},
$$

其中常数收集了其余 $n - 1$ 个点的贡献。当 $\epsilon \to 0$ 时，负对数似然跌向 $-\infty$：全局极大似然“解”不过是一个栖在单个数据点上的无限尖锐的尖峰（:numref:`fig_mdl-prob-gmm-spikes`）。对方差施加一个下限，或在它们之上放置先验，就能消除这些退化尖峰。一旦至少与起点一样好的参数集合是紧的，EM 的每个极限点都保证是正则化问题的驻点 :cite:`Wu.1983`。

![高斯混合似然的退化极大值。第一个分量（蓝色）覆盖 $n-1$ 个数据点（圆点）。第二个（橙色）栖在剩余的那个点上，$\mu_2=x_1$，标准差 $\sigma_2=\epsilon$。当 $\epsilon$ 从 $0.3$ 缩小到 $0.1$ 再到 $0.03$ 时，它在 $x_1$ 处的密度像 $1/\epsilon$ 一样增长，似然也随之无界增长。](../img/mdl-prob-gmm-spikes.svg)
:label:`fig_mdl-prob-gmm-spikes`

第四个局限则引我们完全走出 EM。我们的单调性证明依赖于把*精确*后验代入 E 步；一旦只能退而使用近似的 E 步，那个保证就消失了。例如，*变分自编码器* :cite:`Kingma.Welling.2014` 保留完全相同的 ELBO 目标，但用一个与解码器联合训练的编码器神经网络 $q_{\boldsymbol{\phi}}(z\mid x)$ 替换每个点的精确后验，因为深度非线性生成器没有闭式后验。它不用精确的 EM 步，而是用随机梯度爬升 ELBO。

在这里，这个界超越了引出它的算法。ELBO 中没有任何东西要求隐藏变量 $z$ 必须是聚类标签：如果把模型参数本身放在 $z$ 的位置，E 步所要求的后验就是参数上的后验，正是我们在 :numref:`sec_mdl-maximum_likelihood` 结尾处仍求之不得的那个对象。那个后验同样少有闭式形式，于是 :numref:`sec_mdl-bayesian-computation` 转向我们用来近似它并从中采样的实用方法。

## 小结

当模型包含隐藏变量时，它的边缘似然把求和困在对数内部，使本应是简单计数与平均的问题变成一个没有闭式解的优化问题。在隐藏变量上引入概率猜测 $q$，就把容易的完整数据目标恢复为一个下界：ELBO 低于对数证据的量恰是从 $q$ 到真实潜变量后验的 KL 散度。EM 在闭合该间隙（E 步）与在参数上极大化所得之界（M 步）之间交替。虽然每次迭代都保证不降低似然，EM 可能停在非最优的驻点，需要方差下限或先验来防止连续混合模型中的退化尖峰，并且需要精确后验才能维持其单调性保证。

## 习题

1. [code] **EM 速度与缺失信息。** ● 考虑混合
   $p(x\mid\pi)=\pi f_0(x)+(1-\pi)f_1(x)$，分量
   $f_0=\mathcal N(\cdot\,;0,1)$ 与 $f_1=\mathcal N(\cdot\,;\Delta,1)$ 已知，
   只有混合权重 $\pi$ 未知。
    1. 证明 EM 按 $\pi^{(t+1)}=M(\pi^{(t)})$ 更新权重，其中
       $M(\pi)=\tfrac1n\sum_i r_i(\pi)$，责任度
       $r_i(\pi)=\pi f_0(x_i)/p(x_i\mid\pi)$。
    1. 在不动点 $\hat\pi=M(\hat\pi)$ 附近，每次迭代把误差大约乘以
       $M'(\hat\pi)$。定义 $\hat\pi$ 处的观测信息
       $I_{\textrm{obs}}=-\frac{d^2}{d\pi^2}\sum_i\log p(x_i\mid\pi)$，
       以及若标签被观测到时所携带的完整数据信息
       $I_{\textrm{com}}=n/(\hat\pi(1-\hat\pi))$（比较 :numref:`sec_mdl-maximum_likelihood`）。证明

       $$M'(\hat\pi)=1-\frac{I_{\textrm{obs}}}{I_{\textrm{com}}}.$$

       用责任度表示等式两边，并利用 $\sum_i r_i(\hat\pi)=n\hat\pi$。:citet:`Dempster.Laird.Rubin.1977`
       证明了这一结果的一般形式：EM 的收敛速率由潜变量所隐藏的信息占比决定。
    1. 对每个 $\Delta\in\{0.5,1,2,4\}$，以 $\pi=0.3$ 抽取 $n=10{,}000$ 个点，
       从 $\pi^{(0)}=0.5$ 运行 EM，并把实测的相邻误差之比与 (b) 的预测
       比较。取长跑得到的 $\hat\pi$，每个 $\Delta$ 需要多少次迭代才能把
       误差降到 $10^{-6}$ 以下？
    1. 与同样大小但标签被观测到的数据集相比，比值
       $I_{\textrm{obs}}/I_{\textrm{com}}$ 对 $\hat\pi$ 的标准误意味着什么？
   :exlabel:`ex_mdl-maximum-likelihood-em-missing-information`

1. **手工计算下界。** 取正文中的单个观测 $x=0.5$ 以及两个等权分量
   $\mathcal N(-1,1)$ 与 $\mathcal N(1,1)$。
    1. 计算 $\log p(x)$，以及均匀猜测 $q=(\tfrac12,\tfrac12)$ 与后验
       $q=(0.27,0.73)$ 下的 ELBO :eqref:`eq_mdl-elbo`，验证正文引用的
       数值。
    1. 直接计算 KL 散度，验证均匀猜测下的 :eqref:`eq_mdl-elbo-gap`。
    1. 硬猜测把 $q$ 全部放在右侧分量上。计算它的 ELBO 与间隙。一个用
       硬猜测与 M 步交替的算法仍然从不降低 ELBO；为什么它的对数似然
       不再保证上升？
   :exlabel:`ex_mdl-latent-elbo-by-hand`

1. **K-means 作为极限。** 让高斯混合的所有 $K$ 个分量共享相等权重与
   单一固定方差 $\sigma^2$，于是只拟合均值。
    1. 把责任度 $r_{ik}$ 写成 $-(x_i-\mu_k)^2/(2\sigma^2)$ 在 $k$ 上的
       softmax。哪个量扮演温度的角色？证明当 $\sigma^2\to0$ 时，只要
       最近的均值唯一，最近均值的责任度就趋于 $1$。
    1. 证明此时 M 步 :eqref:`eq_mdl-gmm-mstep` 把每个均值设为其所分得
       的点的平均，且两步合起来从不增大
       $\sum_i (x_i-\mu_{z_i})^2$，其中 $z_i$ 是分配给点 $i$ 的分量。
    1. 在正文的对称起点中，两个均值从同一点出发。K-means 从这样的起点
       会怎样做？这对实现应如何处理平局意味着什么？
   :exlabel:`ex_mdl-latent-kmeans-limit`

[讨论区](https://d2l.discourse.group/t/36881)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §36.7]{.kicker}

潜变量模型、EM 与 ELBO<br>**混合模型 · 边缘对数似然 · 软责任度 · 证据下界 · 坐标上升 · 常见陷阱**
:::
:::

::: {.slide title="来自两个总体的 500 个点，标签丢失"}
[Motivation & Core Problem]{.kicker}

::: {.cols .vc}
::: {.col}
- **标签可观测时（完整数据）：** 拟合 $K$ 个高斯总体只需每个聚类的闭式样本比例、均值与方差。
- **标签缺失时（潜变量）：** 每个观测的概率要对隐藏总体求和，把求和困在似然的对数内部。
- **统一策略：** 用软后验概率 $q(z)$ 替代缺失标签，并极大化**证据下界（ELBO）**。
:::

::: {.col .fig .big}
@fig:ch36-prob-lost-labels
:::
:::
:::

::: {.slide title="带潜变量的联合似然与边缘似然"}
[Generative Structure]{.kicker}

::: {.cols .vc}
::: {.col}
$$p(x, z \mid \boldsymbol{\theta}) = p(z \mid \boldsymbol{\theta})\,p(x \mid z, \boldsymbol{\theta}), \qquad p(x \mid \boldsymbol{\theta}) = \sum_{z} p(x, z \mid \boldsymbol{\theta})$$

- **生成故事（$z \to x$）：** 先抽取隐藏原因 $z \sim p(z \mid \boldsymbol{\theta})$，再生成观测 $x \sim p(x \mid z, \boldsymbol{\theta})$。
- **边缘似然（证据）：** 由于只观测到 $x$，$p(x \mid \boldsymbol{\theta})$ 对所有可能的潜状态 $z$ 求和或积分。
:::

::: {.col .fig}
@fig:ch36-prob-latent-dag
:::
:::
:::

::: {.slide title="完整数据神谕对比观测数据混合 NLL"}
[Gaussian Mixture Models]{.kicker}

::: {.cols .vc}
::: {.col}
$$\ell(\boldsymbol{\theta}) = -\sum_{i=1}^n \log \Biggl(\sum_{k=1}^K \pi_k\,\mathcal{N}(x_i;\, \mu_k, \sigma_k^2)\Biggr)$$

- **完整数据神谕（$z_i$ 已知）：** 对数直接作用到 $\mathcal{N}(x_i; \mu_{z_i}, \sigma_{z_i}^2)$，解耦成 $K$ 个闭式二次式。
- **观测混合（$z_i$ 隐藏）：** 求和 $\sum_{k=1}^K$ 位于 $\log(\cdot)$ *内部*，把全部 $3K$ 个参数在每个数据点上耦合起来。
:::

::: {.col .fig}
@fig:ch36-prob-oracle-vs-mixture
:::
:::
:::

::: {.slide title="经由贝叶斯法则的软概率猜测"}
[Posterior Responsibilities]{.kicker}

::: {.cols .vc}
::: {.col}
$$P(z = 1 \mid x = 0.5) = \frac{0.5\,e^{-(0.5 + 1)^2 / 2}}{0.5\,e^{-(0.5 + 1)^2 / 2} + 0.5\,e^{-(0.5 - 1)^2 / 2}} = \frac{1}{1 + e} \approx 0.27$$

- **分数责任度：** 在 $0.5\,\mathcal{N}(-1, 1) + 0.5\,\mathcal{N}(1, 1)$ 下，贝叶斯法则把 $x = 0.5$ 软分配（$27\%$ 给分量 $1$，$73\%$ 给分量 $2$）。
- **平滑的不确定性：** 责任度在 $x = 0$ 处按 $50/50$ 对分，在 $x = 3$ 处锐化为 $0.2\% / 99.8\%$。
:::

::: {.col .fig}
@fig:ch36-prob-soft-resp
:::
:::
:::

::: {.slide title="推导证据下界（ELBO）"}
[Jensen's Inequality]{.kicker}

::: {.cols .vc}
::: {.col}
$$\log p(x \mid \boldsymbol{\theta}) = \log \sum_{z} q(z)\,\frac{p(x, z \mid \boldsymbol{\theta})}{q(z)} \ge \sum_{z} q(z) \log \frac{p(x, z \mid \boldsymbol{\theta})}{q(z)} =: \mathcal{L}(q, \boldsymbol{\theta})$$

- **把 $\log$ 推进求和内部：** 对潜状态上的*任意*分布 $q(z)$，$\log$ 的凹性（$\log \mathbb{E}_q[Y] \ge \mathbb{E}_q[\log Y]$）给出一个全局下界。
- **可处理的联合对数密度：** 在 $\mathcal{L}(q, \boldsymbol{\theta})$ 内部，对数直接作用于完整数据乘积 $p(x, z \mid \boldsymbol{\theta})$。
:::

::: {.col .fig}
@fig:ch36-prob-jensen-elbo
:::
:::
:::

::: {.slide title="ELBO 的解剖：能量加熵"}
[Decomposing the Lower Bound]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathcal{L}(q, \boldsymbol{\theta}) = \mathbb{E}_{q(z)}\bigl[\log p(x, z \mid \boldsymbol{\theta})\bigr] + H(q)$$

- **期望完整数据对数似然（$\mathbb{E}_q[\log p(x, z \mid \boldsymbol{\theta})]$）：** 以软概率 $q(z)$ 加权的、可处理的神谕目标。
- **香农熵奖励（$H(q) = -\sum_z q(z)\log q(z)$）：** 奖励分散的猜测 $q(z)$，并在对 $\boldsymbol{\theta}$ 优化时消失。
:::

::: {.col .fig}
@fig:ch36-prob-elbo-anatomy
:::
:::
:::

::: {.slide title="基本的 ELBO–KL 分解"}
[Exact Gap Identity]{.kicker}

::: {.cols .vc}
::: {.col}
- **间隙的精确恒等式：** 把 $p(x, z \mid \boldsymbol{\theta}) = p(z \mid x, \boldsymbol{\theta})\,p(x \mid \boldsymbol{\theta})$ 代入 $\mathcal{L}(q, \boldsymbol{\theta})$ 即证得：
  $$\log p(x \mid \boldsymbol{\theta}) = \mathcal{L}(q, \boldsymbol{\theta}) + D_{\mathrm{KL}}\bigl(q(z) \,\|\, p(z \mid x, \boldsymbol{\theta})\bigr)$$
- **非负性与紧性：** 由于 $D_{\mathrm{KL}} \ge 0$，处处有 $\mathcal{L}(q, \boldsymbol{\theta}) \le \log p(x \mid \boldsymbol{\theta})$，且等号（$\mathcal{L} = \log p$）成立当且仅当 $q(z) = p(z \mid x, \boldsymbol{\theta})$。
- **几何相切：** 把 $q$ 设为 $\boldsymbol{\theta}^{(t)}$ 处的后验，会使下界曲线在 $\boldsymbol{\theta}^{(t)}$ 处与真实对数似然曲线相切。
:::

::: {.col .fig}
@fig:mdl-prob-elbo
:::
:::
:::

::: {.slide title="算例：手工度量 ELBO 间隙"}
[Numerical Verification at x = 0.5]{.kicker}

::: {.cols .vc}
::: {.col}
- **$x = 0.5$ 处的精确恒等式（$\log p(x) = -1.42$）：** 对每个猜测 $q(z)$，$\mathcal{L}(q) + D_{\mathrm{KL}}(q \,\|\, p(z \mid x)) = -1.42$ 奈特。
- **精确后验 $q = (0.27, 0.73)$：** 达到 $\mathcal{L} = -1.42$，KL 间隙为零。
- **为何硬分配 $(0, 1)$ 的损失是均匀 $(0.5, 0.5)$ 的两倍：** 取 $q = (0, 1)$ 放弃了熵奖励（$H(q) = 0$），造成 $0.31$ 奈特的 KL 间隙，而 $(0.5, 0.5)$ 只有 $0.12$ 奈特。
:::

::: {.col .fig .big}
@fig:ch36-prob-elbo-gap-bars
:::
:::
:::

::: {.slide title="期望最大化即坐标上升"}
[The EM Algorithm]{.kicker}

::: {.cols .vc}
::: {.col}
- **E 步（期望）：** 固定 $\boldsymbol{\theta}^{(t)}$，令每个 $q_i^{(t)}(z) = p(z \mid x_i, \boldsymbol{\theta}^{(t)})$，把 KL 间隙闭合为零，使 ELBO 与 $\log P(X \mid \boldsymbol{\theta}^{(t)})$ 相切。
- **M 步（极大化）：** 固定责任度 $q_i^{(t)}$，在 $\boldsymbol{\theta}$ 上极大化期望完整数据对数似然：
  $$\boldsymbol{\theta}^{(t+1)} = \mathop{\mathrm{argmax}}_{\boldsymbol{\theta}} \sum_{i=1}^n \mathbb{E}_{q_i^{(t)}(z)}\bigl[\log p(x_i, z \mid \boldsymbol{\theta})\bigr]$$
:::

::: {.col .fig}
@fig:ch36-prob-em-loop
:::
:::
:::

::: {.slide title="定理：EM 单调改进似然"}
[Convergence Guarantee]{.kicker}

为什么一步 EM 永远不会降低真实观测数据对数似然 $\log P(X \mid \boldsymbol{\theta})$？串联三个关系即可一行证明单调性：

$$\log P(X \mid \boldsymbol{\theta}^{(t+1)}) \ge \sum_{i=1}^n \mathcal{L}\bigl(q_i^{(t)}, \boldsymbol{\theta}^{(t+1)}\bigr) \ge \sum_{i=1}^n \mathcal{L}\bigl(q_i^{(t)}, \boldsymbol{\theta}^{(t)}\bigr) = \log P(X \mid \boldsymbol{\theta}^{(t)})$$

1. **全局下界（$\ge$）：** 对新参数 $\boldsymbol{\theta}^{(t+1)}$ 和任意 $q_i^{(t)}$，ELBO 都是 $\log P(X \mid \boldsymbol{\theta})$ 的合法下界。
2. **M 步优化（$\ge$）：** 选择 $\boldsymbol{\theta}^{(t+1)}$ 以极大化该界，保证了 $\sum_i \mathcal{L}(q_i^{(t)}, \boldsymbol{\theta}^{(t+1)}) \ge \sum_i \mathcal{L}(q_i^{(t)}, \boldsymbol{\theta}^{(t)})$。
3. **E 步的紧性（$=$）：** 因为 $q_i^{(t)}$ 被设为 $\boldsymbol{\theta}^{(t)}$ 处的精确后验，$\boldsymbol{\theta}^{(t)}$ 处的 KL 间隙为零。

::: {.d2l-note .rule}
**为什么精确后验重要：** 如果一个算法用硬 $0/1$ 分配替换 E 步，它仍然单调爬升 ELBO；但由于第三步不再是等号，真实对数似然 $\log P(X \mid \boldsymbol{\theta})$ 不再保证上升。
:::
:::

::: {.slide title="高斯混合的闭式 EM 更新"}
[Soft Counting and Averaging]{.kicker}

把 E 步与 M 步应用于 $K$ 分量高斯混合模型，得到简单的责任度加权样本统计量：

- **E 步（后验责任度 $r_{ik} = q_i(z=k)$）：**
  $$r_{ik} = \frac{\pi_k\,\mathcal{N}(x_i;\, \mu_k, \sigma_k^2)}{\sum_{j=1}^K \pi_j\,\mathcal{N}(x_i;\, \mu_j, \sigma_j^2)}$$
- **M 步（以 $n_k = \sum_{i=1}^n r_{ik}$ 加权的计数、均值与方差）：**
  $$\pi_k \leftarrow \frac{n_k}{n}, \qquad \mu_k \leftarrow \frac{1}{n_k}\sum_{i=1}^n r_{ik}\,x_i, \qquad \sigma_k^2 \leftarrow \frac{1}{n_k}\sum_{i=1}^n r_{ik}(x_i - \mu_k)^2$$
- **K-means 即零方差极限：** 当 $\pi_k = 1/K$ 且所有分量共享固定方差 $\sigma^2 \to 0$ 时，softmax 责任度 $r_{ik} \propto \exp\bigl(-(x_i-\mu_k)^2/(2\sigma^2)\bigr)$ 硬化为最近质心的 $0/1$ 指示。
:::

::: {.slide title="在 NumPy 中实现一维高斯混合 EM"}
[Code Implementation]{.kicker}

在向量化的 NumPy 中，对来自 $0.6\,\mathcal{N}(-2.0, 0.8^2) + 0.4\,\mathcal{N}(1.5, 0.6^2)$ 的 $n = 500$ 个观测，整个 EM 循环只需十几行：

@maximum-likelihood-em-gmm
:::

::: {.slide title="在 NumPy 中实现一维高斯混合 EM（续）"}
[Code Implementation]{.kicker}

::: {.d2l-note}
把形状为 `(n, 1)` 的 `x[:, None]` 与形状为 `(K,)` 的参数数组广播，可一步算出 `(n, K)` 的联合密度矩阵 `joint`；按行归一化得到 `r`（E 步），按列求和得到 `n_k`（M 步）。
:::
:::

::: {.slide title="从非对称初始化快速收敛"}
[Empirical Trajectory]{.kicker}

从两个严重重叠、中心在 $\mu = (-0.5, 0.5)$ 的单位方差分量出发，权重相等 $\pi = (0.5, 0.5)$，我们运行 $30$ 次 EM 迭代：

@!mdl-maximum-likelihood-expectation-maximization-1

- **单调爬升：** 对数似然爬升约 $400$ 奈特（从 $\approx -1{,}280$ 到 $\approx -860$），几乎全部增益都在前 $6$ 步获得。
- **缺失信息决定速度：** 在不动点附近，EM 的线性收敛速率等于 $1 - I_{\mathrm{obs}}/I_{\mathrm{com}}$——即缺失标签所隐藏的 Fisher 信息占比。分离良好的聚类（$I_{\mathrm{obs}} \approx I_{\mathrm{com}}$）几步即可收敛。
:::

::: {.slide title="陷阱 1：标签互换与对称陷阱"}
[Non-Identifiability & Saddle Points]{.kicker}

置换 $K$ 个分量的编号会产生 $K!$ 个相同的全局极大（*标签互换*）。危险得多的是把两个分量完全相同地初始化为 $\mu = (0, 0)$ 与 $\sigma = (1, 1)$：

@!mdl-maximum-likelihood-expectation-maximization-2

- **锁死的责任度：** 由于两个分量起始完全相同，它们在每个观测 $x_i$ 上都得到相同的责任度 $r_{i1} = r_{i2} = 0.5$，于是 M 步永远把它们更新为完全相同的总体均值与标准差。
- **驻点而非极大值：** EM 被困在单高斯鞍点，比双聚类拟合低 $100$ 奈特以上——这正是神经网络层的隐藏单元以相同权重初始化时出现的同一个对称陷阱。
:::

::: {.slide title="陷阱 2：无界似然与方差尖峰"}
[Degenerate Global Maxima]{.kicker}

::: {.cols .vc}
::: {.col}
$$\ell(\boldsymbol{\theta}) \le \log\bigl(n\sqrt{2\pi}\bigr) + \log\epsilon + \mathrm{const} \xrightarrow{\epsilon \to 0} -\infty$$

- **方差尖峰的机制：** 把分量 $2$ 居中在单个点上（$\mu_2 = x_1$）并让 $\sigma_2 = \epsilon \to 0$，会使其密度 $\frac{1}{\sqrt{2\pi}\epsilon} \to \infty$（正如异方差回归 NLL 在 $\hat{y}_i = y_i$ 且 $\hat{\sigma}_i \to 0$ 时的情形）。
- **实用修正：** 强制方差下限 $\sigma_k^2 \ge \sigma_{\min}^2 > 0$，或在 $\sigma_k^2$ 上放置逆 Gamma 先验。
:::

::: {.col .fig}
@fig:ch36-prob-gmm-spikes
:::
:::
:::

::: {.slide title="从精确 EM 到变分自编码器（VAE）"}
[Amortized Variational Inference]{.kicker}

::: {.cols .vc}
::: {.col}
- **难以处理的深度后验：** 当连续潜编码 $z \in \mathbb{R}^d$ 经过深度非线性解码器 $p_{\boldsymbol{\theta}}(x \mid z)$ 时，精确后验 $p(z \mid x, \boldsymbol{\theta})$ 没有闭式形式。
- **摊销编码器 $q_{\boldsymbol{\phi}}(z \mid x)$：** 一个神经网络直接从 $x$ 预测 $(\boldsymbol{\mu}_{\boldsymbol{\phi}}(x), \log\boldsymbol{\sigma}_{\boldsymbol{\phi}}(x))$。
- **在 ELBO 上联合 SGD：** 重参数化 $z = \boldsymbol{\mu} + \boldsymbol{\sigma} \odot \boldsymbol{\epsilon}$，通过对 $\sum_i \mathcal{L}(q_{\boldsymbol{\phi}}(\cdot \mid x_i), \boldsymbol{\theta})$ 反向传播联合训练 $(\boldsymbol{\theta}, \boldsymbol{\phi})$。
:::

::: {.col .fig .big}
@fig:ch36-prob-vae-amortized
:::
:::
:::

::: {.slide title="统一 EM、VAE 与贝叶斯变分推断"}
[Three Instances of One Bound]{.kicker}

分解 $\log \text{Evidence} = \mathrm{ELBO}(q) + D_{\mathrm{KL}}(q \,\|\, \text{Posterior})$ 统一了统计学习与深度生成建模中的三大算法：

| 方法 | 未观测变量 | 变分分布 $q$ | 如何极大化 $\mathrm{ELBO}$ | KL 间隙是否闭合到 $0$？ |
| :--- | :--- | :--- | :--- | :--- |
| **EM 算法** | 逐样本的离散聚类 $z_i \in \{1,\dots,K\}$ | 每个点的精确表格分布 $q_i(z_i)$ | 坐标上升（闭式 E 步与 M 步） | **是**（每次 E 步后 $q_i = p(z_i \mid x_i, \boldsymbol{\theta}^{(t)})$） |
| **变分自编码器** | 逐样本的连续编码 $\mathbf{z}_i \in \mathbb{R}^d$ | 摊销编码器网络 $q_{\boldsymbol{\phi}}(\mathbf{z}_i \mid \mathbf{x}_i)$ | 经重参数化对 $(\boldsymbol{\theta}, \boldsymbol{\phi})$ 做联合 SGD | **否**（受编码器族容量限制） |
| **贝叶斯 VI（§{sec_mdl-bayesian-computation}）** | 全局模型参数 $\boldsymbol{\theta} \in \mathbb{R}^p$ | 参数族 $q_{\boldsymbol{\psi}}(\boldsymbol{\theta})$（例如高斯） | 在变分参数 $\boldsymbol{\psi}$ 上对 $\mathcal{L}(\boldsymbol{\psi})$ 做梯度上升 | **否**（最小化反向 KL $D_{\mathrm{KL}}(q_{\boldsymbol{\psi}} \,\|\, p(\boldsymbol{\theta}\mid\mathcal{D}))$） |
:::

::: {.slide title="概念检查：潜变量、EM 与 ELBO"}
[Check Your Understanding]{.kicker}

1. **ELBO 中的熵奖励：** 在 $x = 0.5$ 处真实后验为 $(0.27, 0.73)$，为什么硬猜测 $q = (0, 1)$ 的 ELBO 间隙（$0.31$ 奈特）比犹豫不决的 $50/50$ 猜测（$0.12$ 奈特）更大？
2. **GMM EM 的温度极限：** 若全部 $K$ 个高斯分量具有相等混合权重 $\pi_k = 1/K$ 与共享固定方差 $\sigma^2$，当 $\sigma^2 \to 0$ 时，E 步责任度 $r_{ik}$ 与 M 步均值 $\mu_k$ 会怎样？
3. **为什么硬 EM 可能降低似然：** 若一个算法用硬分配 $q_i(z) = \mathbf{1}\{z = k^*(x_i)\}$ 替换 E 步，它仍单调增大 ELBO。为什么真实对数似然 $\log P(X \mid \boldsymbol{\theta})$ 可能下降？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 硬猜测在分量 $1$ 上放零质量（$H(q) = 0$），产生 $D_{\mathrm{KL}} = 1 \cdot \log\frac{1}{0.73} = 0.31$ 奈特；而 $50/50$ 猜测保留 $H(q) = \log 2 = 0.69$ 奈特的熵，与 $(0.27, 0.73)$ 的 KL 散度更近。
2. 责任度 $r_{ik} = \frac{\exp(-(x_i-\mu_k)^2/(2\sigma^2))}{\sum_j \exp(-(x_i-\mu_j)^2/(2\sigma^2))}$ 构成温度为 $2\sigma^2$ 的 softmax；当 $\sigma^2 \to 0$ 时，最近质心 $\mu_k$ 的 $r_{ik} \to 1$，EM 直接退化为 **K-means**。
3. 因为硬分布 $q_i$ 永远不会等于软后验 $p(z \mid x_i, \boldsymbol{\theta}^{(t)})$，KL 间隙 $D_{\mathrm{KL}}(q_i \,\|\, p) > 0$ 在 $\boldsymbol{\theta}^{(t)}$ 处不消失，破坏了相等等式 $\mathcal{L}(q^{(t)}, \boldsymbol{\theta}^{(t)}) = \log P(X \mid \boldsymbol{\theta}^{(t)})$。
:::
:::

::: {.slide title="小结：潜变量、EM 与 ELBO"}
[Key Takeaways]{.kicker}

| 概念 | 数学形式 | 统计与深度学习中的作用 |
| :--- | :--- | :--- |
| **边缘对数似然** | $\log p(x \mid \boldsymbol{\theta}) = \log \sum_z p(z \mid \boldsymbol{\theta})\,p(x \mid z, \boldsymbol{\theta})$ | $\log$ 内部的求和耦合所有参数，阻碍闭式 MLE |
| **证据下界** | $\mathcal{L}(q, \boldsymbol{\theta}) = \mathbb{E}_q[\log p(x, z \mid \boldsymbol{\theta})] + H(q)$ | 经由詹森不等式把 $\log$ 移回联合密度上 |
| **精确 KL 间隙恒等式** | $\log p(x \mid \boldsymbol{\theta}) = \mathcal{L}(q, \boldsymbol{\theta}) + D_{\mathrm{KL}}\bigl(q(z) \,\|\, p(z \mid x, \boldsymbol{\theta})\bigr)$ | 表明处处 $\mathcal{L} \le \log p$，且当且仅当 $q$ 为真实后验时取等号 |
| **EM 坐标上升** | E 步：$q_i^{(t)} = p(z \mid x_i, \boldsymbol{\theta}^{(t)})$；M 步：$\operatorname{argmax}_{\boldsymbol{\theta}} \sum_i \mathcal{L}$ | 每次迭代都单调增大 $\log P(X \mid \boldsymbol{\theta})$ |
| **GMM 软计数** | $r_{ik} \propto \pi_k \mathcal{N}(x_i; \mu_k, \sigma_k^2)$；$\mu_k = \frac{1}{n_k}\sum_i r_{ik}x_i$ | 软化神谕估计量；当共享 $\sigma^2 \to 0$ 时退化为 K-means |
| **EM 的陷阱** | 对称陷阱（$\mu_1 = \mu_2$）与方差尖峰（$\sigma_k \to 0$） | 需要随机重启，以及方差下限或 $\sigma_k^2$ 上的先验 |
:::
