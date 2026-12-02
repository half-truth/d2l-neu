# 去噪与得分
:label:`sec_diffusion-denoising`

用平方误差训练的网络，学到的是给定输入时目标的条件期望（:numref:`sec_gan_beyond`）。当我们用各向同性高斯噪声 $\sigma \boldsymbol\epsilon$ 破坏干净数据点 $\mathbf{x}_0 \sim p$，得到 $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma \boldsymbol\epsilon$ 时，最优的最小二乘去噪器就是后验均值 $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$。由 *Tweedie 公式* :cite:`Robbins.1956,Miyasawa.1961,Efron.2011`，这个后验均值直接由含噪数据的对数密度梯度 $\nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}})$ 决定，该梯度被称为*得分*函数。此外，:citet:`Vincent.2011` 证明，把网络回归到高斯扰动核的得分上，就能拟合 $\nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}})$，而无需获知底层数据密度 $p$。

学习得分而非密度本身，绕开了基于能量的模型所必需的、难以处理的归一化常数，同时仍提供了通过基于梯度的 MCMC（如 Langevin 动力学）生成样本所需的向量场。本节先引入一个二维高斯混合模型，其密度、得分和后验均值在任意噪声水平下都有精确解。我们用这个基准验证 Tweedie 公式，考察为何在任一单一噪声水平 $\sigma$ 下训练的得分模型无法同时分辨局部模式结构与全局模式权重，最后把单水平去噪应用于 Fashion-MNIST 图像。

```{.python .input #denoising-denoising-score-matching}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #denoising-denoising-score-matching}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #denoising-denoising-and-the-score-1}
%%tab pytorch
torch.set_float32_matmul_precision('high')  # tf32 matmuls on tensor cores
```

## 贯穿全章的例子

我们希望找一个分布，使本章的每个量在任意噪声水平下都精确可解，这样每个学出的场和采样器都能与真值对照检验。平面上的高斯混合就可以胜任。我们的混合有三个分量，均值分别为 $(-2.5, -1.5)$、$(2.5, -1.5)$ 和 $(0, 2.5)$，混合权重 $\pi_k = 0.5, 0.3, 0.2$，每个坐标上共同的标准差 $s = 0.5$。各模式之间的距离远大于其宽度，因此密度在模式之间形成深谷；而不相等的权重则给采样器提供了犯错的机会。

密度 $p$ 的*得分*是其对数的梯度 $\nabla \log p(\mathbf{x})$，这个向量场指向密度增长最快的方向。对于混合 $p(\mathbf{x}) = \sum_k \pi_k\, \mathcal{N}(\mathbf{x}; \boldsymbol\mu_k, s^2\mathbf{I})$，它写作

$$
\begin{aligned}
\nabla \log p(\mathbf{x}) &= \sum_k r_k(\mathbf{x})\, \frac{\boldsymbol\mu_k - \mathbf{x}}{s^2}, \\
r_k(\mathbf{x}) &= \frac{\pi_k\, \mathcal{N}(\mathbf{x}; \boldsymbol\mu_k, s^2\mathbf{I})}{p(\mathbf{x})}.
\end{aligned}
$$
:eqlabel:`eq_diffusion-mixture-score`

每个分量都把点拉向自己的均值，这些拉力以*责任度* $r_k(\mathbf{x})$ 加权平均——即 $\mathbf{x}$ 来自分量 $k$ 的后验概率（:numref:`fig_diffusion-score-field`）。权重 $\pi_k$ 只通过责任度进入。在模式附近，无论权重如何，总有一个责任度接近 1，因此权重只在点迹稀少的谷地改变得分。这句话看似无关紧要，却决定了一个得分模型能学到什么。

![得分是对数密度的梯度。左：一维双峰密度（上）及其得分（下），在两个模式处以及它们之间的谷地处均为零。右：贯穿全章的例子，阴影等高线表示其密度，箭头表示其得分场并指向各模式（箭头长度经过截断）。](../img/mdl-diffusion-score-field.svg)
:label:`fig_diffusion-score-field`

噪声使高斯混合仍保持为高斯混合。给一个样本加上标准差为 $\sigma$ 的高斯噪声，会使每个分量的方差增加 $\sigma^2$，于是 $s^2$ 变为 $s^2 + \sigma^2$，密度、得分和后验均值在任意噪声水平下都有闭式解。下面的类计算这三者；其参数 `alpha` 是干净点上的缩放系数，直到下一节都保持为 1。

```{.python .input #denoising-the-running-example-1}
%%tab pytorch
class GaussianMixture:  #@save
    """A mixture of isotropic Gaussians, exact at every noise level."""
    def __init__(self, means, weights, std, device=None):
        self.means = torch.tensor(means, dtype=torch.float32, device=device)
        self.weights = torch.tensor(weights, dtype=torch.float32,
                                    device=device)
        self.std = std

    @staticmethod
    def three_modes(device=None):
        """The chapter's running example, with mode weights 0.5/0.3/0.2."""
        return GaussianMixture([[-2.5, -1.5], [2.5, -1.5], [0.0, 2.5]],
                               [0.5, 0.3, 0.2], 0.5, device)

    def sample(self, n):
        """n draws from the mixture."""
        k = torch.multinomial(self.weights, n, replacement=True)
        return self.means[k] + self.std * torch.randn(
            n, self.means.shape[1], device=self.means.device)

    def _modes(self, x, alpha, sigma):
        """Per-mode log densities, offsets x - alpha mu_k, variances, alpha."""
        a, s = (torch.as_tensor(v, dtype=x.dtype, device=x.device)
                .reshape(-1, 1, 1) for v in (alpha, sigma))
        var = (a * self.std) ** 2 + s ** 2
        r = x[:, None] - a * self.means
        log_p = (torch.log(self.weights) - (r ** 2).sum(-1) / (2 * var[..., 0])
                 - x.shape[1] / 2 * torch.log(2 * torch.pi * var[..., 0]))
        return log_p, r, var, a

    def log_prob(self, x, alpha=1.0, sigma=0.0):
        """log p(x) for x = alpha x0 + sigma eps."""
        return torch.logsumexp(self._modes(x, alpha, sigma)[0], 1)

    def score(self, x, alpha=1.0, sigma=0.0):
        """The gradient of log p(x) for x = alpha x0 + sigma eps."""
        log_p, r, var, _ = self._modes(x, alpha, sigma)
        return -(torch.softmax(log_p, 1)[..., None] * r / var).sum(1)

    def posterior_mean(self, x, alpha, sigma):
        """E[x0 | x]; finite at alpha = 0 and at sigma = 0."""
        log_p, r, var, a = self._modes(x, alpha, sigma)
        return (torch.softmax(log_p, 1)[..., None]
                * (self.means + a * self.std ** 2 / var * r)).sum(1)
```

```{.python .input #denoising-the-running-example-1}
%%tab jax
class GaussianMixture:  #@save
    """A mixture of isotropic Gaussians, exact at every noise level."""
    def __init__(self, means, weights, std):
        self.means = jnp.array(means, dtype=jnp.float32)
        self.weights = jnp.array(weights, dtype=jnp.float32)
        self.std = std

    @staticmethod
    def three_modes():
        """The chapter's running example, with mode weights 0.5/0.3/0.2."""
        return GaussianMixture([[-2.5, -1.5], [2.5, -1.5], [0.0, 2.5]],
                               [0.5, 0.3, 0.2], 0.5)

    def sample(self, key, n):
        """n draws from the mixture."""
        k1, k2 = jax.random.split(key)
        k = jax.random.choice(k1, len(self.weights), (n,), p=self.weights)
        return self.means[k] + self.std * jax.random.normal(
            k2, (n, self.means.shape[1]))

    def _modes(self, x, alpha, sigma):
        """Per-mode log densities, offsets x - alpha mu_k, variances, alpha."""
        a, s = (jnp.asarray(v, x.dtype).reshape(-1, 1, 1)
                for v in (alpha, sigma))
        var = (a * self.std) ** 2 + s ** 2
        r = x[:, None] - a * self.means
        log_p = (jnp.log(self.weights) - (r ** 2).sum(-1) / (2 * var[..., 0])
                 - x.shape[1] / 2 * jnp.log(2 * jnp.pi * var[..., 0]))
        return log_p, r, var, a

    def log_prob(self, x, alpha=1.0, sigma=0.0):
        """log p(x) for x = alpha x0 + sigma eps."""
        return jax.nn.logsumexp(self._modes(x, alpha, sigma)[0], 1)

    def score(self, x, alpha=1.0, sigma=0.0):
        """The gradient of log p(x) for x = alpha x0 + sigma eps."""
        log_p, r, var, _ = self._modes(x, alpha, sigma)
        return -(jax.nn.softmax(log_p, 1)[..., None] * r / var).sum(1)

    def posterior_mean(self, x, alpha, sigma):
        """E[x0 | x]; finite at alpha = 0 and at sigma = 0."""
        log_p, r, var, a = self._modes(x, alpha, sigma)
        return (jax.nn.softmax(log_p, 1)[..., None]
                * (self.means + a * self.std ** 2 / var * r)).sum(1)
```

本章自始至终用同一套尺子评判这个混合上的采样器：其样本在真实密度下的平均负对数似然，以及 `summary` 给出的三个数。*模式权重*把每个点计入离它最近的均值。*离群点*是到所有均值的距离都超过 $3s = 1.5$ 的点的比例。*展布*是其余点到最近均值的均方距离；由于它忽略离群点，永远不会超过 $(3s)^2 = 2.25$，而过于分散的采样器主要表现为离群点。

```{.python .input #denoising-the-running-example-3}
%%tab pytorch
@d2l.add_to_class(GaussianMixture)  #@save
def nll(self, x):
    """Mean negative log-likelihood of clean points, in nats."""
    return -self.log_prob(x).mean()

@d2l.add_to_class(GaussianMixture)  #@save
def summary(self, x):
    """Mode weights by nearest mean, stray fraction, spread of the rest."""
    d2 = ((x[:, None] - self.means) ** 2).sum(-1)
    near, k = d2.min(1)
    inside = near < (3 * self.std) ** 2
    weights = torch.bincount(k, minlength=len(self.weights)) / len(x)
    return dict(weights=[round(w, 3) for w in weights.tolist()],
                stray=round(1 - inside.float().mean().item(), 4),
                spread=round(near[inside].mean().item(), 3))
```

```{.python .input #denoising-the-running-example-3}
%%tab jax
@d2l.add_to_class(GaussianMixture)  #@save
def nll(self, x):
    """Mean negative log-likelihood of clean points, in nats."""
    return -self.log_prob(x).mean()

@d2l.add_to_class(GaussianMixture)  #@save
def summary(self, x):
    """Mode weights by nearest mean, stray fraction, spread of the rest."""
    d2 = ((x[:, None] - self.means) ** 2).sum(-1)
    near, k = d2.min(1), d2.argmin(1)
    inside = near < (3 * self.std) ** 2
    weights = jnp.bincount(k, length=len(self.weights)) / len(x)
    return dict(weights=[round(float(w), 3) for w in weights],
                stray=round(1 - float(inside.mean()), 4),
                spread=round(float(near[inside].mean()), 3))
```

为了把这些数值摘要与二维点云直观地并列比较，
`scatter_panels` 在共享坐标轴上并排绘制一组或多组样本
（可选地在上面叠加浅灰色的参考数据集 `data`）：

```{.python .input #denoising-the-running-example-2}
%%tab pytorch, jax
def scatter_panels(samples, titles=None, data=None, lim=4.5,  #@save
                   size=3.0):
    """Scatter 2-D point sets side by side on equal, shared axes."""
    _, axes = d2l.plt.subplots(1, len(samples), squeeze=False,
                               figsize=(size * len(samples), size))
    for i, (ax, pts) in enumerate(zip(axes[0], samples)):
        if data is not None:
            ax.scatter(*d2l.numpy(data).T, s=2, c='lightgray')
        ax.scatter(*d2l.numpy(pts).T, s=2)
        ax.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect='equal')
        if titles:
            ax.set_title(titles[i])
    return axes[0]
```

完美的采样器应该打印出什么？在抽样噪声允许的范围内，应当是 $0.5$、$0.3$ 和 $0.2$ 这几个权重。在二维中，高斯样本到其均值的平方距离服从均值为 $2s^2 = 0.5$ 的指数分布，因此有 $e^{-(3s)^2/(2s^2)} = e^{-4.5} \approx 1\%$ 的点成为离群点，其余点的展布略低于 $0.5$。我们在 2,000 个样本上验证这一点，它们正是本节二维实验的训练集。

```{.python .input #denoising-the-running-example-4}
%%tab pytorch
torch.manual_seed(0)
mix = d2l.GaussianMixture.three_modes()
data = mix.sample(2000)
print(mix.summary(data), f'NLL {mix.nll(data):.3f}')
d2l.scatter_panels([data], ['2,000 draws']);
```

```{.python .input #denoising-the-running-example-4}
%%tab jax
mix = d2l.GaussianMixture.three_modes()
data = mix.sample(jax.random.key(0), 2000)
print(mix.summary(data), f'NLL {mix.nll(data):.3f}')
d2l.scatter_panels([data], ['2,000 draws']);
```

样本打印出的结果正如我们预测。这就是这个混合上每个采样器追求的数值。负对数似然需要多说一句。每点约 $2.5$ nat 是该混合的熵：没有任何密度模型能让新数据的平均得分更低，而正确采样器的样本在 $p$ 下大约就是这样的得分。对采样器而言，这是一个要逼近的目标，而非需要超越的下界：挤在模式处的点得分更低，落在谷地的点得分更高。

## 最优去噪器

开头的回归有两个自然的目标：干净点，以及指向它的向量。把二者的极小值联系起来的恒等式，是本节最重要的结果。

### 噪声与回归目标

取一个噪声水平 $\sigma > 0$，抽取干净点 $\mathbf{x}_0 \sim p$ 和标准高斯噪声 $\boldsymbol\epsilon \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$，构成含噪点 $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma \boldsymbol\epsilon$。其密度 $p_\sigma$ 是数据密度被宽度为 $\sigma$ 的高斯模糊后的结果，即使 $p$ 不处处为正、不光滑，$p_\sigma$ 也处处为正且光滑。去噪器 $D$ 的训练目标是最小化 $\mathbb{E}\|D(\tilde{\mathbf{x}}) - \mathbf{x}_0\|^2$。平方误差由给定输入时目标的条件均值最小化——这是本节开头回顾的事实（:numref:`sec_gan_beyond`）——因此最优去噪器就是*后验均值* $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$：所有可能产生 $\tilde{\mathbf{x}}$ 的干净点的平均，每个点按其产生该含噪点的可能性加权。

同一个回归也可以瞄准另一个目标。给定干净点后，含噪点服从以它为中心的高斯分布，这个条件密度的得分为

$$
\nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}_0)
= \frac{\mathbf{x}_0 - \tilde{\mathbf{x}}}{\sigma^2}
= -\frac{\boldsymbol\epsilon}{\sigma},
$$
:eqlabel:`eq_diffusion-conditional-score`

这是一个从含噪点指回干净点的向量。*去噪得分匹配*把向量场 $\mathbf{s}_{\boldsymbol\theta}$ 回归到它上面 :cite:`Vincent.2011`：

$$
\begin{aligned}
J_{\mathrm{DSM}}(\boldsymbol\theta)
&= \tfrac12\, \mathbb{E}_{\mathbf{x}_0, \boldsymbol\epsilon}
\Big\| \mathbf{s}_{\boldsymbol\theta}(\mathbf{x}_0 + \sigma \boldsymbol\epsilon) + \frac{\boldsymbol\epsilon}{\sigma} \Big\|^2.
\end{aligned}
$$
:eqlabel:`eq_diffusion-dsm`

极小值同样是一个条件均值，这次是条件得分的条件均值，Vincent 定理给出了它的身份：*含噪数据的得分就是条件得分的后验均值*，

$$
\mathbb{E}\Big[ -\frac{\boldsymbol\epsilon}{\sigma} \,\Big|\, \tilde{\mathbf{x}} \Big] = \nabla \log p_\sigma(\tilde{\mathbf{x}}).
$$
:eqlabel:`eq_diffusion-posterior-mean-score`

证明只需两行贝叶斯公式。含噪密度是干净密度被噪声模糊的结果，$p_\sigma(\tilde{\mathbf{x}}) = \int p(\mathbf{x}_0)\, p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}_0)\, d\mathbf{x}_0$。在积分号下求导，把核的梯度写成核乘以它的对数梯度，再除以 $p_\sigma(\tilde{\mathbf{x}})$：

$$
\begin{aligned}
\nabla \log p_\sigma(\tilde{\mathbf{x}})
&= \int \frac{p(\mathbf{x}_0)\, p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}_0)}{p_\sigma(\tilde{\mathbf{x}})}\, \nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}_0)\, d\mathbf{x}_0.
\end{aligned}
$$

这个分式正是后验 $p(\mathbf{x}_0 \mid \tilde{\mathbf{x}})$ 的贝叶斯公式，所以右边就是条件得分的后验均值，即 :eqref:`eq_diffusion-posterior-mean-score`。这两行都没有用到噪声是高斯的；梯度可以移入积分号的条件见 :numref:`sec_mdl-denoising-score-matching`。

因此，对逐对目标的回归拟合出了我们从未写出的 $p_\sigma$ 的得分。这正是本章能够完全靠回归训练生成器的原因：我们无法计算数据的得分，但可以计算自己添加的噪声的得分。

### Tweedie 公式

两个回归的目标——干净点和 $-\boldsymbol\epsilon/\sigma$——由映射 $\mathbf{x}_0 \mapsto (\mathbf{x}_0 - \tilde{\mathbf{x}})/\sigma^2$ 联系；给定 $\tilde{\mathbf{x}}$ 后该映射是仿射的，所以两个极小值（两个条件均值）也由同一个映射联系。解出后验均值即得 *Tweedie 公式* :cite:`Efron.2011`，

$$
\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}] = \tilde{\mathbf{x}} + \sigma^2\, \nabla \log p_\sigma(\tilde{\mathbf{x}}).
$$
:eqlabel:`eq_diffusion-tweedie`

最优去噪器沿着含噪密度的得分向上迈出一步，步长为 $\sigma^2$（:numref:`fig_mdl-dyn-tweedie`）。因此，去噪器、得分和噪声预测器只是同一个后验均值的三种写法：

$$
\begin{aligned}
\hat{\mathbf{x}}_0(\tilde{\mathbf{x}}) &= \tilde{\mathbf{x}} + \sigma^2\, \hat{\mathbf{s}}(\tilde{\mathbf{x}}), \\
\hat{\boldsymbol\epsilon}(\tilde{\mathbf{x}}) &= \frac{\tilde{\mathbf{x}} - \hat{\mathbf{x}}_0(\tilde{\mathbf{x}})}{\sigma} = -\sigma\, \hat{\mathbf{s}}(\tilde{\mathbf{x}}).
\end{aligned}
$$
:eqlabel:`eq_diffusion-three-predictions`

训练一个网络输出其中任意一个，就得到了另外两个。

最简单的情形能说明这一步的作用。设数据服从高斯分布 $\mathcal{N}(\boldsymbol\mu, v\mathbf{I})$。此时 $p_\sigma = \mathcal{N}(\boldsymbol\mu, (v + \sigma^2)\mathbf{I})$ 的得分为 $-(\tilde{\mathbf{x}} - \boldsymbol\mu)/(v + \sigma^2)$，由 Tweedie 公式得

$$
\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}] = \boldsymbol\mu + \frac{v}{v + \sigma^2}\, (\tilde{\mathbf{x}} - \boldsymbol\mu).
$$

去噪器把含噪点相对均值的偏移按因子 $v/(v + \sigma^2)$ 收缩，每个坐标上的后验方差为 $v\sigma^2/(v + \sigma^2)$。取 $v = s^2 = 0.25$、$\sigma = 0.3$ 时，该因子为 $0.74$，每个坐标的平方误差从 $\sigma^2 = 0.09$ 降到 $0.066$。在谷地之外，贯穿全章例子的后验均值正是这种朝最近均值的收缩，因此对一个点的两个坐标而言，去噪应把平方误差从 $0.18$ 降到约 $0.13$。

### 训练得到的得分

学出的得分能达到这个最优去噪器吗？为此需要一个网络，本章所有二维实验都用一个小型 MLP。除了点本身，它还读取噪声水平的正弦和余弦（从下一节起，读取的是沿数据到噪声路径上的时间 $t \in [0, 1]$）。这里噪声水平固定，这些特征不起作用。从下一节起，一个网络要服务所有水平，并区分相邻水平，因此频率范围从每单位 $t$ 1 到 64 弧度，最快的特征在 $[0, 1]$ 上完成约十个周期。:numref:`sec_positional-information` 的位置编码是为数千量级的整数词元位置设计的，在这个区间上几乎恒定或呈线性。:numref:`sec_diffusion-few-step` 的少步生成器又把频率降了下来，原因在那里给出。

```{.python .input #denoising-noise-and-the-regression-target}
%%tab pytorch
def time_embedding(t, dim, freqs=(1.0, 64.0)):  #@save
    """Sines and cosines of t at dim / 2 frequencies, geometric from freqs[0]
    to freqs[1] radians per unit of t (t in [0, 1])."""
    f = torch.exp(torch.linspace(math.log(freqs[0]), math.log(freqs[1]),
                                 dim // 2, device=t.device))
    args = t.float()[:, None] * f
    return torch.cat([args.sin(), args.cos()], 1)

class TimeMLP(nn.Module):  #@save
    """An MLP on a point x and the time features of one or more times;
    time_freqs: see time_embedding."""
    def __init__(self, hidden=256, depth=3, *, dim=2, num_times=1,
                 time_dim=64, time_freqs=(1.0, 64.0)):
        super().__init__()
        self.time_dim, self.time_freqs = time_dim, time_freqs
        self.embed = d2l.make_mlp([time_dim * num_times, hidden, hidden],
                                  nn.SiLU())
        self.inp = nn.Linear(dim, hidden)
        self.body = nn.Sequential(  # depth layers, each after a SiLU
            nn.SiLU(), d2l.make_mlp([hidden] * depth + [dim], nn.SiLU()))

    def forward(self, x, *ts):
        feats = [time_embedding(t, self.time_dim, self.time_freqs) for t in ts]
        return self.body(self.inp(x) + self.embed(torch.cat(feats, 1)))
```

```{.python .input #denoising-noise-and-the-regression-target}
%%tab jax
def time_embedding(t, dim, freqs=(1.0, 64.0)):  #@save
    """Sines and cosines of t at dim / 2 frequencies, geometric from freqs[0]
    to freqs[1] radians per unit of t (t in [0, 1])."""
    f = jnp.exp(jnp.linspace(math.log(freqs[0]), math.log(freqs[1]), dim // 2))
    args = jnp.asarray(t, jnp.float32)[:, None] * f
    return jnp.concatenate([jnp.sin(args), jnp.cos(args)], 1)

class TimeMLP(nnx.Module):  #@save
    """An MLP on a point x and the time features of one or more times;
    time_freqs: see time_embedding."""
    def __init__(self, hidden=256, depth=3, *, dim=2, num_times=1,
                 time_dim=64, time_freqs=(1.0, 64.0), rngs):
        self.time_dim, self.time_freqs = time_dim, time_freqs
        self.embed = d2l.make_mlp([time_dim * num_times, hidden, hidden],
                                  nnx.silu, rngs=rngs)
        self.inp = d2l.Linear(dim, hidden, rngs=rngs)
        self.body = nnx.Sequential(  # depth layers, each after a SiLU
            nnx.silu,
            d2l.make_mlp([hidden] * depth + [dim], nnx.silu, rngs=rngs))

    def __call__(self, x, *ts):
        feats = [time_embedding(t, self.time_dim, self.time_freqs) for t in ts]
        return self.body(self.inp(x) + self.embed(jnp.concatenate(feats, 1)))
```

一个训练循环贯穿全章：每一步都在新的小批量上用新的噪声做 Adam 更新。它还维护权重的指数移动平均（EMA），从 :numref:`sec_diffusion-images` 起这一点变得重要；其他选项见其文档字符串。

```{.python .input #gaussian-paths-experiments-on-the-running-example}
%%tab pytorch
def train_regression(model, loss_fn, batch_fn, num_steps, *,  #@save
                     lr=1e-3, cosine=False, ema_half_life=1000,
                     compiled=True):
    """Adam on loss_fn(model, batch_fn()) -> (model, EMA model, losses).

    The learning rate is constant or, with cosine=True, decays to zero along
    a cosine. The EMA model averages the weights (d2l.EMA): the weights of
    ema_half_life updates ago count half as much as the current ones. On a
    GPU, Adam is fused into one kernel and, with compiled=True, the loss and
    its gradient run as CUDA graphs: the networks of this chapter are so
    small that launching their kernels one at a time would cost more time
    than running them."""
    params = list(model.parameters())
    opt = torch.optim.Adam(params, lr=lr, fused=params[0].is_cuda)
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, num_steps)
             if cosine else None)
    if compiled and params[0].is_cuda:  # loss and gradient as CUDA graphs
        loss_fn = torch.compile(loss_fn, mode='reduce-overhead',
                                dynamic=False)
    ema, losses = d2l.EMA(model, ema_half_life), []
    for _ in range(num_steps):
        loss = loss_fn(model, batch_fn())
        opt.zero_grad()
        loss.backward()
        opt.step()
        if sched:
            sched.step()
        ema.update(model)
        losses.append(loss.detach().clone())  # the graph reuses its output
    return model, ema.model, torch.stack(losses)
```

```{.python .input #gaussian-paths-experiments-on-the-running-example}
%%tab jax
def train_regression(model, loss_fn, batch_fn, num_steps, key, *,  #@save
                     lr=1e-3, cosine=False, ema_half_life=1000, chunk=500):
    """Adam on loss_fn(model, batch_fn(k1), k2) -> model, EMA model, losses.

    The learning rate is constant or, with cosine=True, decays to zero along
    a cosine. The EMA model averages the weights (d2l.EMA): the weights of
    ema_half_life updates ago count half as much as the current ones. Each
    chunk of updates is one jitted scan, a single dispatch to the device:
    the networks of this chapter are so small that dispatching their
    updates one at a time would cost more time than running them."""
    schedule = optax.cosine_decay_schedule(lr, num_steps) if cosine else lr
    opt = nnx.Optimizer(model, optax.adam(schedule), wrt=nnx.Param)
    ema = d2l.EMA(model, ema_half_life)

    @nnx.jit
    def run(model, opt, avg, batches, keys):
        @nnx.scan(in_axes=(nnx.Carry, 0, 0), out_axes=(nnx.Carry, 0))
        def step(carry, batch, key):
            model, opt, avg = carry
            loss, grads = nnx.value_and_grad(loss_fn)(model, batch, key)
            opt.update(model, grads)
            ema.average(avg, model, ema.decay)    # on the carried copy
            return (model, opt, avg), loss
        return step((model, opt, avg), batches, keys)[1]

    chunks = [min(chunk, num_steps - i)           # steps per jitted dispatch
              for i in range(0, num_steps, chunk)]
    losses = []
    for key, n in zip(jax.random.split(key, len(chunks)), chunks):
        k1, k2 = jax.random.split(key)            # batches drawn outside jit
        batches = jax.vmap(batch_fn)(jax.random.split(k1, n))
        losses.append(run(model, opt, ema.model, batches,
                          jax.random.split(k2, n)))
    return model, ema.model, jnp.concatenate(losses)
```

对这个混合，一个含两层、每层 128 个单元隐藏层的网络在 :eqref:`eq_diffusion-dsm` 上训练 2,000 步，每步从 2,000 个训练点中取 256 个并重新加噪；我们保留训练好的得分，作为仅关于点的函数。

```{.python .input #denoising-noise-and-the-regression-target-1}
%%tab pytorch
def dsm_loss(net, x, sigma):
    """Denoising score matching at one noise level: regress onto -eps/sigma."""
    eps = torch.randn_like(x)
    s = net(x + sigma * eps, torch.full((len(x),), sigma))
    return 0.5 * ((s + eps / sigma) ** 2).sum(1).mean()

def fit_score(data, sigma, seed=1, num_steps=2000):
    """Train a score network at one noise level and return it as a function."""
    torch.manual_seed(seed)
    batch_fn = lambda: data[torch.randint(0, len(data), (256,))]
    net, _, _ = d2l.train_regression(
        d2l.TimeMLP(128, 2), lambda net, x: dsm_loss(net, x, sigma),
        batch_fn, num_steps)
    return lambda x: net(x, torch.full((len(x),), sigma)).detach()
```

```{.python .input #denoising-noise-and-the-regression-target-1}
%%tab jax
def dsm_loss(net, x, key, sigma):
    """Denoising score matching at one noise level: regress onto -eps/sigma."""
    eps = jax.random.normal(key, x.shape)
    s = net(x + sigma * eps, jnp.full((len(x),), sigma))
    return 0.5 * ((s + eps / sigma) ** 2).sum(1).mean()

def fit_score(data, sigma, seed=1, num_steps=2000):
    """Train a score network at one noise level and return it as a function."""
    batch_fn = lambda key: data[jax.random.randint(key, (256,), 0, len(data))]
    net, _, _ = d2l.train_regression(
        d2l.TimeMLP(128, 2, rngs=nnx.Rngs(seed)),
        lambda net, x, key: dsm_loss(net, x, key, sigma), batch_fn,
        num_steps, jax.random.key(seed))
    return lambda x: net(x, jnp.full((len(x),), sigma))
```

在 $\sigma = 0.3$ 下，我们给 20,000 个新点加噪，并比较对干净点的三种猜测：含噪点本身、精确后验均值，以及用训练得分做的 Tweedie 步。

```{.python .input #denoising-tweedie-s-formula}
%%tab pytorch
sigma = 0.3
score = fit_score(data, sigma)
x0 = mix.sample(20000)
xt = x0 + sigma * torch.randn_like(x0)
exact = mix.posterior_mean(xt, 1.0, sigma)
for name, x0_hat in (('noisy point', xt), ('posterior mean', exact),
                     ('Tweedie, trained score', xt + sigma ** 2 * score(xt))):
    print(f'{name}: squared error {((x0_hat - x0) ** 2).sum(1).mean():.4f}')
```

```{.python .input #denoising-tweedie-s-formula}
%%tab jax
sigma = 0.3
score = fit_score(data, sigma)
k1, k2 = jax.random.split(jax.random.key(1))
x0 = mix.sample(k1, 20000)
xt = x0 + sigma * jax.random.normal(k2, x0.shape)
exact = mix.posterior_mean(xt, 1.0, sigma)
for name, x0_hat in (('noisy point', xt), ('posterior mean', exact),
                     ('Tweedie, trained score', xt + sigma ** 2 * score(xt))):
    print(f'{name}: squared error {((x0_hat - x0) ** 2).sum(1).mean():.4f}')
```

正如高斯情形所预测，精确后验均值把平方误差从 $0.18$ 降到约 $0.13$，而用训练得分做的 Tweedie 步与之相差约百分之一。在 2,000 个点上训练 2,000 步后，这个网络已接近最优去噪器，因而也是一个可用的得分。

但作为得分，它没有听上去那么好。得分进入去噪器时乘以 $\sigma^2 = 0.09$，而期望意义上，Tweedie 步相对于后验均值的额外误差恰好是得分均方误差的 $\sigma^4$ 倍；交叉项消失，是因为给定 $\tilde{\mathbf{x}}$ 后后验均值的误差均值为零。因此约 $0.001$ 的差距对应着约 $0.06$ 的得分误差 $\tfrac12\mathbb{E}\|\hat{\mathbf{s}} - \nabla \log p_\sigma\|^2$。去噪器看起来可以近乎完美，而其得分却明显有偏；采样器跟随的正是得分。

### 得分与归一化项

为什么要学习得分而不是密度？一个输出标量的网络 $E_{\boldsymbol\theta}$（称为*能量*）通过*基于能量的模型*定义一个密度：

$$
p_{\boldsymbol\theta}(\mathbf{x}) = \frac{\exp(-E_{\boldsymbol\theta}(\mathbf{x}))}{Z_{\boldsymbol\theta}},
\qquad
Z_{\boldsymbol\theta} = \int \exp(-E_{\boldsymbol\theta}(\mathbf{x}))\, d\mathbf{x}.
$$
:eqlabel:`eq_diffusion-ebm`

归一化项使学习有了意义：总质量固定，因此在训练点上抬高密度就会降低其他地方的密度。遗憾的是，$Z_{\boldsymbol\theta}$ 是遍及整个输入空间的积分，每次更新都会变化，而对数似然的梯度含有 $\nabla_{\boldsymbol\theta} \log Z_{\boldsymbol\theta} = -\mathbb{E}_{p_{\boldsymbol\theta}}[\nabla_{\boldsymbol\theta} E_{\boldsymbol\theta}]$，这个期望必须通过对模型采样来估计，实践中要用马尔可夫链。得分则完全看不到 $Z_{\boldsymbol\theta}$，因为 $Z_{\boldsymbol\theta}$ 不依赖 $\mathbf{x}$：$\nabla_{\mathbf{x}} \log p_{\boldsymbol\theta} = -\nabla_{\mathbf{x}} E_{\boldsymbol\theta}$。

把场 $\mathbf{s}$ 与数据比较的指标是*Fisher 散度*，即数据所在处两个场之间的均方距离：

$$
D_{\mathrm{F}}(p, \mathbf{s}) = \tfrac12\, \mathbb{E}_{\mathbf{x} \sim p} \big\| \mathbf{s}(\mathbf{x}) - \nabla \log p(\mathbf{x}) \big\|^2.
$$
:eqlabel:`eq_diffusion-esm`

它含有未知的数据得分，而 *Hyvärinen 恒等式* :cite:`Hyvarinen.2005` 通过分部积分把它消掉：相差一个常数，$D_{\mathrm{F}}$ 等于 $\mathbb{E}_{p}[\tfrac12\|\mathbf{s}\|^2 + \nabla \cdot \mathbf{s}]$，这是对数据求的平均，既不需要归一化项也不需要马尔可夫链（:numref:`sec_mdl-score-matching`）。其中第二项 $\nabla \cdot \mathbf{s}$ 是 $\mathbf{s}$ 的 Jacobian 的迹，每个输入维度要一次反向传播，对图像来说代价过高。去噪也消除了这一代价：由 Vincent 定理，:eqref:`eq_diffusion-dsm` 就是相差一个常数的、到 $p_\sigma$ 的 Fisher 散度。

## 单一噪声水平的局限

在单一噪声水平上训练的去噪器给出的是一个模糊分布 $p_\sigma$ 的得分。要从 $p$ 采样，我们需要 $p$ 的得分，所以第一个问题是该选哪个 $\sigma$。

### 噪声水平的选择

噪声水平小有两个问题。第一个是统计上的。对于密度光滑的数据（如贯穿全章的例子），目标 $-\boldsymbol\epsilon/\sigma$ 按 $1/\sigma$ 增长，而它所平均到的得分却保持有界，因此在 $\sigma$ 很小时目标主要是噪声，网络拟合得很差。即使是精确得分，损失中仍留有目标围绕其条件均值的方差；在 $d$ 维中，随着 $\sigma$ 缩小，这个下界按 $d/\sigma^2$ 增长（:numref:`sec_mdl-denoising-score-matching`）。因此，去噪损失停在一个远高于零的水平，并不是网络不好的迹象。

第二个问题对图像最为要紧：人们认为图像位于像素空间中一个低维集合附近 :cite:`Bengio.Courville.Vincent.2013`。考虑平面中数据落在一条直线上的极端情形。噪声把这条线加粗成一个带，带内的 $p_\sigma$ 是方差为 $\sigma^2$ 的高斯，因此在距直线 $\tilde{x}_2$ 处，跨带的得分为 $-\tilde{x}_2/\sigma^2$（练习 :exref:`ex_denoising-data-on-a-line`）。其斜率 $-1/\sigma^2$ 随 $\sigma \to 0$ 无界增长。在带内，目标 $-\epsilon_2/\sigma$ 恰好等于这个得分，所以麻烦不在噪声：网络必须表示一个在横穿数据集时变成悬崖的场，而沿数据集方向目标却主要是噪声。

噪声水平大则问题相反。回归条件良好，但答案是 $p_\sigma$ 的得分，而不是 $p$ 的。对 $d$ 维中的单个高斯分量 $\mathcal{N}(\boldsymbol\mu, s^2\mathbf{I})$，两个得分分别是 $-(\mathbf{x} - \boldsymbol\mu)/(s^2 + \sigma^2)$ 和 $-(\mathbf{x} - \boldsymbol\mu)/s^2$，在 $p$ 下对两者之差的范数平方取平均，得到偏差

$$
\begin{aligned}
\tfrac12\, \mathbb{E}_p \big\| \nabla \log p_\sigma - \nabla \log p \big\|^2
&= \frac{d\, \sigma^4}{2 s^2 (s^2 + \sigma^2)^2}.
\end{aligned}
$$

偏差起初按 $\sigma^4$ 增长。对 $s = 0.5$、$d = 2$，在 $\sigma = 0.05$ 时为 $0.0004$，$\sigma = 0.3$ 时为 $0.28$，$\sigma = 1$ 时为 $2.6$；分离良好的混合也几乎取相同的值。除以干净得分的大小 $\tfrac12 \mathbb{E}_p\|\nabla \log p\|^2 = d/(2s^2)$ 后，它变成 $(\sigma^2/(s^2 + \sigma^2))^2$，只依赖于 $\sigma/s$。按均方根衡量，只要 $\sigma < s/3 \approx 0.17$，平滑后的得分与干净得分的差距就在 $10\%$ 以内，因此可以预期偏差大约在附近开始起作用。

在这两个问题之间应当存在一个最佳水平。我们在 $0.05$ 到 $1$ 之间的七个水平上各训练一个网络，各用两个随机种子，并在 20,000 个测试点上估计每个网络相对于干净得分的 Fisher 散度 :eqref:`eq_diffusion-esm`，同时列出精确平滑得分的偏差。

```{.python .input #denoising-the-loss-floor-and-the-noise-level}
%%tab pytorch
sigmas, seeds = [0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0], (1, 2)
scores = {(sg, seed): fit_score(data, sg, seed)
          for seed in seeds for sg in sigmas}
x_test = mix.sample(20000)
target = mix.score(x_test)                     # the clean score
def score_error(score, x, target):
    return 0.5 * ((score(x) - target) ** 2).sum(1).mean().item()
learned = {seed: [score_error(scores[sg, seed], x_test, target)
                  for sg in sigmas] for seed in seeds}
bias = [score_error(lambda x: mix.score(x, 1.0, sg), x_test, target)
        for sg in sigmas]
for seed in seeds:
    print(f'trained, seed {seed}:', [round(e, 3) for e in learned[seed]])
print('exact smoothed: ', [round(e, 4) for e in bias])
d2l.plot(sigmas, [*learned.values(), bias], 'sigma',
         'error against the clean score', xscale='log', yscale='log',
         legend=[f'network, seed {seed}' for seed in seeds]
         + ['exact score of p_sigma'])
```

```{.python .input #denoising-the-loss-floor-and-the-noise-level}
%%tab jax
sigmas, seeds = [0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0], (1, 2)
scores = {(sg, seed): fit_score(data, sg, seed)
          for seed in seeds for sg in sigmas}
x_test = mix.sample(jax.random.key(2), 20000)
target = mix.score(x_test)                     # the clean score
def score_error(score, x, target):
    return float(0.5 * ((score(x) - target) ** 2).sum(1).mean())
learned = {seed: [score_error(scores[sg, seed], x_test, target)
                  for sg in sigmas] for seed in seeds}
bias = [score_error(lambda x: mix.score(x, 1.0, sg), x_test, target)
        for sg in sigmas]
for seed in seeds:
    print(f'trained, seed {seed}:', [round(e, 3) for e in learned[seed]])
print('exact smoothed: ', [round(e, 4) for e in bias])
d2l.plot(sigmas, [*learned.values(), bias], 'sigma',
         'error against the clean score', xscale='log', yscale='log',
         legend=[f'network, seed {seed}' for seed in seeds]
         + ['exact score of p_sigma'])
```

学出的误差呈 U 形。右侧它沿着偏差线走，从 $\sigma = 0.5$ 起相差约 $0.1$ 以内：网络很好地拟合了模糊后的目标，而目标本身是错的。左侧偏差虽然消失，误差却再次上升，因为目标主要是噪声，第二个种子在那里的一些误差相差一半甚至更多。最佳水平位于 $\sigma = 0.1$ 与 $0.2$ 之间，相当于分量宽度的五分之一到五分之二，也在偏差法则给出的 $s/3$ 附近，误差约为 $0.15$ 到 $0.25$。这就是单一水平的经验法则：用数据尺度为单位度量 $\sigma$，并在网络仍能拟合的前提下尽量取小。

### 对模式权重的盲视

Fisher 散度中 $0.2$ 的误差听起来很小，但相对于什么算小？把贯穿全章的例子与它的等权重版本比较。权重错误的模型每点损失 $0.07$ nat 的似然，即二者的 Kullback--Leibler 散度。然而它的得分只有在 :eqref:`eq_diffusion-mixture-score` 中的责任度上与真实得分不同，而这些责任度只在 $p$ 近乎为零的谷地里有差别，所以作为 $p$ 下平均的 Fisher 散度几乎看不到差异。

我们在 $721 \times 721$ 网格上用数值积分而非采样来计算两种散度，因为 Fisher 散度的被积函数集中在谷地，而蒙特卡洛抽样很少落到那里；随后在两种混合都被同一噪声模糊的情况下重复这一比较。

```{.python .input #denoising-blindness-to-mode-weights}
%%tab pytorch
mix_eq = d2l.GaussianMixture(mix.means.tolist(), [1 / 3] * 3, mix.std)
g = torch.linspace(-9, 9, 721)
grid = torch.stack(torch.meshgrid(g, g, indexing='ij'), -1).reshape(-1, 2)
area = (g[1] - g[0]) ** 2                      # of one grid cell
for sigma in (0.0, 0.5, 1.0):
    log_p = mix.log_prob(grid, 1.0, sigma)
    diff = mix.score(grid, 1.0, sigma) - mix_eq.score(grid, 1.0, sigma)
    fisher = area * (log_p.exp() * 0.5 * (diff ** 2).sum(1)).sum()
    kl = area * (log_p.exp()
                 * (log_p - mix_eq.log_prob(grid, 1.0, sigma))).sum()
    print(f'sigma = {sigma}: Fisher divergence {fisher:.1e}, KL {kl:.3f} nats')
```

```{.python .input #denoising-blindness-to-mode-weights}
%%tab jax
mix_eq = d2l.GaussianMixture(mix.means.tolist(), [1 / 3] * 3, mix.std)
g = jnp.linspace(-9, 9, 721)
grid = jnp.stack(jnp.meshgrid(g, g, indexing='ij'), -1).reshape(-1, 2)
area = (g[1] - g[0]) ** 2                      # of one grid cell
for sigma in (0.0, 0.5, 1.0):
    log_p = mix.log_prob(grid, 1.0, sigma)
    diff = mix.score(grid, 1.0, sigma) - mix_eq.score(grid, 1.0, sigma)
    fisher = area * (jnp.exp(log_p) * 0.5 * (diff ** 2).sum(1)).sum()
    kl = area * (jnp.exp(log_p)
                 * (log_p - mix_eq.log_prob(grid, 1.0, sigma))).sum()
    print(f'sigma = {sigma}: Fisher divergence {fisher:.1e}, KL {kl:.3f} nats')
```

在干净的混合之间，Fisher 散度约为 $10^{-5}$，比训练网络的误差低四个数量级——没有一个网络的误差低于 $0.1$——而 KL 散度为 $0.07$ nat。因此，在干净数据附近训练的得分模型学不到权重：权重错误的场与权重正确的场合合得一样好（:numref:`sec_mdl-fisher-divergence`；:numref:`sec_mdl-scores` 的练习 :exref:`ex_mdl-divergences-distances-score-blindness`）。一个得分可以在数据附近非常出色，却对每种模式出现的频率一无所知。

噪声让权重变得可见。随着 $\sigma$ 增大，各分量向谷地扩散（:numref:`fig_diffusion-noise-ladder`），责任度在 $p_\sigma$ 有质量的地方出现差异，Fisher 散度在 $\sigma = 0.5$ 时升到约 $10^{-3}$，在 $\sigma = 1$ 时升到 $10^{-2}$，而 KL 散度几乎不变。即使在 $\sigma = 1$，这个 Fisher 散度仍比扫描中的任何误差小十倍以上，所以单靠噪声并不会让权重变得容易学。它首先改变的是：链可以跨越谷地了。

![贯穿全章的例子被标准差不断增大的高斯噪声模糊后的结果；叉号标出各分量的均值。随着 $\sigma$ 增大，模式之间的谷地被填平，直到 $\sigma = 2$ 时只剩一个宽阔的鼓包。](../img/mdl-diffusion-noise-ladder.svg)
:label:`fig_diffusion-noise-ladder`

### 用得分采样

仅凭得分就足以抽取样本，而最简单的做法已有一个多世纪的历史。Paul Langevin 在 1908 年为流体中的粒子写下了这样一类方程：粒子受到力的推动，又被周围分子随机踢动。以离散形式，*Langevin 动力学*从任意点出发，反复执行

$$
\mathbf{x} \leftarrow \mathbf{x} + \frac{h}{2}\, \mathbf{s}(\mathbf{x}) + \sqrt{h}\, \boldsymbol\xi,
\qquad \boldsymbol\xi \sim \mathcal{N}(\mathbf{0}, \mathbf{I}),
$$
:eqlabel:`eq_diffusion-langevin`

其中步长 $h$ 很小。漂移把点沿对数密度向上推，噪声则防止它坍缩到某个模式上。在连续时间极限下，只要 $\mathbf{s} = \nabla \log p$，$p$ 就是平稳分布（:numref:`sec_mdl-langevin-sampling`），运行足够长的链会忘记起点。离散更新略有偏差：对方差为 $v$ 的高斯，其平稳方差为 $v/(1 - h/(4v))$，在我们的分量上取 $h = 0.05$ 时会多出约百分之五。更新式中没有任何地方涉及密度，因此任何向量场都能驱动它，包括一个并非任何函数梯度的训练所得场。

```{.python .input #denoising-sampling-with-a-score}
%%tab pytorch
@torch.no_grad()  #@save
def langevin(score_fn, x, step, num_steps):
    """Langevin steps x <- x + step / 2 * score + sqrt(step) * noise."""
    for _ in range(num_steps):
        x = x + step / 2 * score_fn(x) + step ** 0.5 * torch.randn_like(x)
    return x
```

```{.python .input #denoising-sampling-with-a-score}
%%tab jax
def langevin(score_fn, x, step, num_steps, key):  #@save
    """Langevin steps x <- x + step / 2 * score + sqrt(step) * noise."""
    def move(x, key):
        noise = jax.random.normal(key, x.shape)
        return x + step / 2 * score_fn(x) + step ** 0.5 * noise, None
    return jax.lax.scan(move, x, jax.random.split(key, num_steps))[0]
```

我们从 $\mathcal{N}(\mathbf{0}, 9\mathbf{I})$ 出发启动 2,000 条链，使每个模式大约分到三分之一，然后用五个场在 $h = 0.05$ 下运行 2,000 步：$p$ 的精确得分；$\sigma = 1$ 和 $\sigma = 0.3$ 时 $p_\sigma$ 的精确得分，打印为 `p_1` 和 `p_0.3`；以及扫描中在 $\sigma = 0.3$ 训练的两个网络，把它们当作 $p$ 的得分来用。$0.3$ 处的精确场正是网络被训练去模仿的对象，因此它能告诉我们，网络的行为哪些来自噪声水平，哪些是它们自己的。

用 $p$ 的精确得分，链最终是否应当得到 $0.5$、$0.3$、$0.2$ 的权重？如果 2,000 步足够让链忘记起点，就应当如此。$\sigma = 1$ 的链应当采样 $p_\sigma$，其分量每个坐标的方差为 $s^2 + \sigma^2 = 1.25$，是 $p$ 的五倍。把完美采样器的计算中的 $2s^2$ 换成 $2 \cdot 1.25$，可预测约 $e^{-2.25/2.5} \approx 41\%$ 的离群点和接近 $1$ 的展布，仅为数据的两倍左右。

```{.python .input #denoising-sampling-with-a-score-1}
%%tab pytorch
torch.manual_seed(2)
x_init = 3 * torch.randn(2000, 2)
fields = {'p': mix.score,                     # exact scores of p, p_1, p_0.3
          'p_1': lambda x: mix.score(x, 1, 1),
          'p_0.3': lambda x: mix.score(x, 1, 0.3),
          'net 0.3, seed 1': scores[0.3, 1],   # trained at sigma = 0.3
          'net 0.3, seed 2': scores[0.3, 2]}
samples = [d2l.langevin(f, x_init, 0.05, 2000) for f in fields.values()]
print(f'{"start":>15}:', mix.summary(x_init))
print(f'{"data":>15}:', mix.summary(data))
for name, x in zip(fields, samples):
    print(f'{name:>15}:', mix.summary(x))
d2l.scatter_panels(samples, list(fields), data=data, size=2.3);
```

```{.python .input #denoising-sampling-with-a-score-1}
%%tab jax
fields = {'p': mix.score,                     # exact scores of p, p_1, p_0.3
          'p_1': lambda x: mix.score(x, 1, 1),
          'p_0.3': lambda x: mix.score(x, 1, 0.3),
          'net 0.3, seed 1': scores[0.3, 1],   # trained at sigma = 0.3
          'net 0.3, seed 2': scores[0.3, 2]}
key, *keys = jax.random.split(jax.random.key(2), len(fields) + 1)
x_init = 3 * jax.random.normal(key, (2000, 2))
samples = [d2l.langevin(f, x_init, 0.05, 2000, k)
           for f, k in zip(fields.values(), keys)]
print(f'{"start":>15}:', mix.summary(x_init))
print(f'{"data":>15}:', mix.summary(data))
for name, x in zip(fields, samples):
    print(f'{name:>15}:', mix.summary(x))
d2l.scatter_panels(samples, list(fields), data=data, size=2.3);
```

$p$ 的精确得分把每条链都驱入某个模式，局部展布正确，但模式权重仍停留在初始值（各约 $1/3$）。因为在 $-\log p$ 下，模式之间的谷地比模式高 10 到 12 nat，在 $h = 0.05$ 时预期的 Kramers 逃逸时间约为 $10^6$ 步（练习 :exref:`ex_denoising-escaping-mode`）；2,000 步不足以实现跨模式混合。反过来，在 $\sigma = 1$ 时噪声填平了谷地，链得以混合并恢复真实权重（$0.5, 0.3, 0.2$），但它们采样的是宽分布 $p_1$（分量方差 $s^2 + \sigma^2 = 1.25$，产生约 $41\%$ 的离群点和接近 $1$ 的展布）。

在 $\sigma = 0.3$ 训练的网络近似的是 $p_{0.3}$ 的得分（分量方差 $0.34$、约 $4\%$ 离群点、展布约 $0.6$）。虽然 $p_{0.3}$ 的精确得分在 2,000 步内几乎无法越过其 7 到 9 nat 的势垒（最重模式最多移动 $0.03$），但学出的网络在模式之间搬运了更多质量，因为它们在数据稀疏谷地中的逼近误差制造了人为的漂移通道。

因此，单一噪声水平面临根本性的权衡：小 $\sigma$ 保留尖锐的模式，却会困住链，并使 Fisher 散度对模式权重盲视；大 $\sigma$ 能快速跨模式混合，却只能采样高度平滑的密度。:numref:`sec_diffusion-gaussian-paths` 通过从粗到细地遍历所有噪声水平进行退火，解决了这一矛盾。

## 图像去噪

这些结论在平面之外还成立吗？去噪损失中没有任何东西依赖数据的维度，因此它原封不动地适用于图像。我们失去的是那把尺子：图像的后验均值无法计算，于是只能把网络与能算出的最优去噪器——线性去噪器——比较。我们使用 Fashion-MNIST（:numref:`sec_fashion_mnist`），像素值缩放到 $[-1, 1]$，由两个小辅助函数加载和显示，噪声标准差为 $\sigma = 0.5$。网络是四层 $3 \times 3$ 卷积，32 个通道，SiLU 激活，用与得分网络相同的循环训练 600 步，小批量为 128 张图像，每步重新加噪。我们用两个种子各训练一次，这样无论它取得什么结果，旁边都有第二次运行作对照。它预测噪声 $\boldsymbol\epsilon$，因此由 :eqref:`eq_diffusion-three-predictions`，其输出除以 $-\sigma$ 就是 $784$ 维中含噪图像的得分——整个过程从未写出密度——而 $\tilde{\mathbf{x}} - \sigma\hat{\boldsymbol\epsilon}$ 即去噪后的图像。

```{.python .input #denoising-denoising-images}
%%tab pytorch
def load_fashion_mnist_pm1(binary=False):  #@save
    """Fashion-MNIST (X, y, X_test, y_test), images in [-1, 1] or binary."""
    data, device = d2l.FashionMNIST(), d2l.try_gpu()  # on the GPU if any
    def prep(X):  # (n, 1, 28, 28) floats or (n, 28, 28) binary pixels
        return (X > 127).long() if binary else X[:, None].float() / 127.5 - 1
    return (prep(data.train.data).to(device), data.train.targets.to(device),
            prep(data.val.data).to(device), data.val.targets.to(device))

def show_gray(imgs, num_rows, num_cols, titles=None, scale=1.0):  #@save
    """Show images (n, 1, h, w) in [-1, 1], or binary (n, h, w), in gray."""
    imgs = imgs.detach().cpu()
    imgs = ((imgs[:, 0] + 1) / 2).clamp(0, 1) if imgs.is_floating_point() \
        else imgs.float()
    return d2l.show_images(imgs[..., None].expand(-1, -1, -1, 3), num_rows,
                           num_cols, titles, scale)
```

```{.python .input #denoising-denoising-images}
%%tab jax
def load_fashion_mnist_pm1(binary=False):  #@save
    """Fashion-MNIST (X, y, X_test, y_test), images in [-1, 1] or binary."""
    data = d2l.FashionMNIST()
    def prep(X):  # (n, 28, 28, 1) floats or (n, 28, 28) binary pixels
        return (jnp.asarray(X > 127, jnp.int32) if binary
                else jnp.asarray(X[..., None], jnp.float32) / 127.5 - 1)
    return (prep(data.train[0]), jnp.asarray(data.train[1], jnp.int32),
            prep(data.val[0]), jnp.asarray(data.val[1], jnp.int32))

def show_gray(imgs, num_rows, num_cols, titles=None, scale=1.0):  #@save
    """Show images (n, h, w, 1) in [-1, 1], or binary (n, h, w), in gray."""
    imgs = jnp.asarray(imgs)
    imgs = jnp.clip((imgs[..., 0] + 1) / 2, 0, 1) \
        if jnp.issubdtype(imgs.dtype, jnp.floating) else imgs.astype(float)
    return d2l.show_images(jnp.repeat(imgs[..., None], 3, -1), num_rows,
                           num_cols, titles, scale)
```

有了这两个辅助函数，我们加载 $[-1, 1]$ 范围的 Fashion-MNIST 图像，定义
$\sigma = 0.5$ 下的噪声预测目标 `noise_loss`，并训练两个种子的
四层卷积去噪器，各 600 步，使用
`d2l.train_regression`：

```{.python .input #denoising-denoising-images-1}
%%tab pytorch
X, _, X_test, _ = d2l.load_fashion_mnist_pm1()
sigma = 0.5
def noise_loss(net, x, sigma):
    """Squared error of the predicted noise; the score is -net / sigma."""
    eps = torch.randn_like(x)
    return ((net(x + sigma * eps) - eps) ** 2).mean()

batch_fn = lambda: X[torch.randint(0, len(X), (128,), device=X.device)]
nets = {}
for seed in (0, 1):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.SiLU(),
                        nn.Conv2d(32, 32, 3, padding=1), nn.SiLU(),
                        nn.Conv2d(32, 32, 3, padding=1), nn.SiLU(),
                        nn.Conv2d(32, 1, 3, padding=1)).to(X.device)
    nets[seed], _, losses = d2l.train_regression(
        net, lambda net, x: noise_loss(net, x, sigma), batch_fn, 600)
    print(f'seed {seed}: last training loss {losses[-50:].mean():.3f}')
```

```{.python .input #denoising-denoising-images-1}
%%tab jax
X, _, X_test, _ = d2l.load_fashion_mnist_pm1()
sigma = 0.5
def noise_loss(net, x, key, sigma):
    """Squared error of the predicted noise; the score is -net / sigma."""
    eps = jax.random.normal(key, x.shape)
    return ((net(x + sigma * eps) - eps) ** 2).mean()

batch_fn = lambda key: X[jax.random.randint(key, (128,), 0, len(X))]
nets = {}
for seed in (0, 1):
    rngs = nnx.Rngs(seed)
    net = nnx.Sequential(nnx.Conv(1, 32, (3, 3), rngs=rngs), nnx.silu,
                         nnx.Conv(32, 32, (3, 3), rngs=rngs), nnx.silu,
                         nnx.Conv(32, 32, (3, 3), rngs=rngs), nnx.silu,
                         nnx.Conv(32, 1, (3, 3), rngs=rngs))
    nets[seed], _, losses = d2l.train_regression(
        net, lambda net, x, key: noise_loss(net, x, key, sigma), batch_fn,
        600, jax.random.key(seed))
    print(f'seed {seed}: last training loss {losses[-50:].mean():.3f}')
```

这个损失（每像素预测噪声的平方误差）在两个种子上都稳定在 $0.12$ 附近，远高于零。乘以 $\sigma^2 = 0.25$ 后，它就是去噪图像的平方误差，约每像素 $0.03$；下面的测试在网络未见过的图像上证实了这一点。

现在来看参照物：最优的*线性*去噪器。如果图像服从均值为 $\boldsymbol\mu$、协方差为 $\boldsymbol\Sigma$ 的高斯分布，Tweedie 公式就会给出上文高斯情形的收缩，沿 $\boldsymbol\Sigma$ 的每个特征向量各用一个因子 $\lambda/(\lambda + \sigma^2)$：

$$
D_{\mathrm{lin}}(\tilde{\mathbf{x}}) = \boldsymbol\mu + \boldsymbol\Sigma (\boldsymbol\Sigma + \sigma^2 \mathbf{I})^{-1} (\tilde{\mathbf{x}} - \boldsymbol\mu).
$$
:eqlabel:`eq_diffusion-wiener`

这个*维纳滤波器*保留图像变化大于噪声的方向，抑制其余方向；对于任何具有该均值和协方差的分布，它都是最优仿射去噪器（练习 :exref:`ex_denoising-linear-denoiser`）。我们用 60,000 张训练图像估计 $\boldsymbol\mu$ 和 $\boldsymbol\Sigma$，并在 1,000 张测试图像上比较含噪输入、维纳滤波器和两个网络的每像素平方误差；该单元在每个平均值旁打印其跨图像的标准误。图中的各行依次显示干净图像、它们的含噪版本、滤波器的输出以及第一个网络的输出。

```{.python .input #denoising-denoising-images-2}
%%tab pytorch
Xf = X.reshape(len(X), -1)
mu = Xf.mean(0)
Sigma = (Xf - mu).T @ (Xf - mu) / len(Xf)      # (784, 784) pixel covariance
A = torch.linalg.solve(Sigma + sigma ** 2 * torch.eye(784, device=X.device),
                       Sigma)                  # (Sigma + sigma^2 I)^-1 Sigma
torch.manual_seed(1)
with torch.no_grad():
    x = X_test[:1000]
    xt = x + sigma * torch.randn_like(x)
    x_lin = (mu + (xt.reshape(1000, -1) - mu) @ A).reshape(x.shape)
    x_net = {seed: xt - sigma * net(xt)        # Tweedie: xt + sigma^2 * score
             for seed, net in nets.items()}
outputs = {'noisy': xt, 'Wiener': x_lin,
           **{f'network, seed {seed}': xh for seed, xh in x_net.items()}}
for name, xh in outputs.items():               # error of each of 1,000 images
    err = ((xh - x) ** 2).flatten(1).mean(1)
    print(f'{name:>16}: per-pixel squared error {err.mean():.4f} '
          f'(standard error {err.std() / math.sqrt(len(err)):.4f})')
d2l.show_gray(torch.cat([x[:8], xt[:8], x_lin[:8], x_net[0][:8]]), 4, 8);
```

```{.python .input #denoising-denoising-images-2}
%%tab jax
Xf = X.reshape(len(X), -1)
mu = Xf.mean(0)
Sigma = (Xf - mu).T @ (Xf - mu) / len(Xf)      # (784, 784) pixel covariance
A = jnp.linalg.solve(Sigma + sigma ** 2 * jnp.eye(784),
                     Sigma)                    # (Sigma + sigma^2 I)^-1 Sigma
x = X_test[:1000]
xt = x + sigma * jax.random.normal(jax.random.key(1), x.shape)
x_lin = (mu + (xt.reshape(1000, -1) - mu) @ A).reshape(x.shape)
x_net = {seed: xt - sigma * net(xt)            # Tweedie: xt + sigma^2 * score
         for seed, net in nets.items()}
outputs = {'noisy': xt, 'Wiener': x_lin,
           **{f'network, seed {seed}': xh for seed, xh in x_net.items()}}
for name, xh in outputs.items():               # error of each of 1,000 images
    err = ((xh - x) ** 2).reshape(len(x), -1).mean(1)
    print(f'{name:>16}: per-pixel squared error {err.mean():.4f} '
          f'(standard error {err.std() / math.sqrt(len(err)):.4f})')
d2l.show_gray(jnp.concatenate([x[:8], xt[:8], x_lin[:8], x_net[0][:8]]), 4, 8);
```

含噪输入的每像素平方误差为 $\sigma^2 = 0.25$，最优线性（维纳）滤波器约为 $0.045$，两个四层卷积网络都达到约 $0.031$（误差低 $30\%$，相差超过 20 个标准误）。维纳滤波器把每张图像都朝单一的全局线性子空间收缩，留下模糊的边缘和背景颗粒；卷积网络则把含噪点投影到衣物图像的非线性流形上（对比练习 :exref:`ex_denoising-data-on-a-line`）。然而，由于后验均值要对所有与 $\tilde{\mathbf{x}}$ 相符的干净图像求平均，被噪声破坏的精细高频纹理仍被平滑的平均值取代。要把去噪器变成保持锐度的生成器，需要跨噪声水平积分（:numref:`sec_diffusion-gaussian-paths` 和 :numref:`sec_diffusion-integration`）。

## 小结

对 $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma\boldsymbol\epsilon$ 最小化平方去噪误差 $\mathbb{E}\|D(\tilde{\mathbf{x}}) - \mathbf{x}_0\|^2$，得到的正是后验均值 $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$。由 Vincent 定理和 Tweedie 公式，$\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}] = \tilde{\mathbf{x}} + \sigma^2 \nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}})$，因此预测干净点 $\hat{\mathbf{x}}_0$、噪声 $\hat{\boldsymbol\epsilon}$ 和得分 $\hat{\mathbf{s}} = -\hat{\boldsymbol\epsilon}/\sigma$，只是同一个条件期望的仿射重参数化。学习得分既避开了基于能量的模型难以处理的归一化常数 $Z_{\boldsymbol\theta}$，也避开了显式得分匹配的 Jacobian 迹 $\nabla \cdot \mathbf{s}$。然而单一噪声水平 $\sigma$ 面临尖锐的权衡：小 $\sigma$ 带来高方差的目标、低维数据流形附近的陡峭梯度、Fisher 散度对模式权重的盲视以及无法混合的 Langevin 链；大 $\sigma$ 虽然快速混合并恢复模式权重，却只能采样高度平滑的密度 $p_\sigma$。

## 练习

1. **不归一化的学习。** 考虑一维模型
   $\tilde{p}(x) = \exp(-E(x))$，其中 $E(x) = (x - \mu)^2 / (2 \tau^2)$，
   用至少取两个不同值的数据 $x_1, \ldots, x_n$ 拟合。
     1. 对 $\mu$ 和 $\tau$ 最大化 $\sum_i \log \tilde{p}(x_i)$，但不做
        归一化。当目标趋近其上确界时，远离数据处的
        $\tilde{p}$ 是什么样子？
     1. 用归一化模型 $\tilde{p} / Z$ 重复上述过程。目标中的哪一项
        避免了第一部分出现的失败？
        极大值点是什么？
     1. 网络的能量通常以带输出偏置 $c$ 的线性层结束。
        证明归一化密度 :eqref:`eq_diffusion-ebm` 不依赖于
        $c$。如果只对 $-\sum_i E_{\boldsymbol{\theta}}(\mathbf{x}_i)$
        做梯度上升，会对 $c$ 产生什么影响？
   :exlabel:`ex_denoising-learning-without-normalization`
1. [代码] **估计归一化项。** 计算某个能量的归一化项
   $Z = \int e^{-E(\mathbf{x})}\, d\mathbf{x}$ 的一个直接方法是重要性采样
   （:numref:`sec_mdl-bayes-importance`）：从提议分布 $q$ 中抽取
   $\mathbf{x}_1, \ldots, \mathbf{x}_n$，并对权重
   $w_i = e^{-E(\mathbf{x}_i)} / q(\mathbf{x}_i)$ 求平均，其均值为
   $Z$。取 $E(\mathbf{x}) = \|\mathbf{x} - \mathbf{m}\|^2 / 2$，于是
   目标分布除归一化常数外就是 $\mathcal{N}(\mathbf{m}, \mathbf{I})$，
   提议分布取 $q = \mathcal{N}(\mathbf{0}, \mathbf{I})$。
     1. 推导
        $w / Z = \exp(\mathbf{m}^\top \mathbf{x} - \|\mathbf{m}\|^2 / 2)$，
        并用高斯的矩生成函数证明
        $\mathbb{E}_q[w / Z] = 1$ 与
        $\mathbb{E}_q[(w / Z)^2] = \exp(\|\mathbf{m}\|^2)$。由此得出，
        $n$ 样本估计的相对标准误为
        $\sqrt{(e^{\|\mathbf{m}\|^2} - 1) / n}$。当 $\|\mathbf{m}\|^2 = 20$ 时，
        需要多少样本才能得到 $0.1$ 的相对误差？
     1. 令 $\mathbf{m}$ 为 $d$ 维全 1 向量，于是
        提议分布在每个坐标上只偏离一个标准差。
        取 $n = 10^5$，对 $d \in \{2, 4, 8, 16, 32\}$ 估计 $Z$，报告
        估计值与真值 $Z = (2\pi)^{d/2}$ 的比值，以及
        *有效样本量* $(\sum_i w_i)^2 / \sum_i w_i^2$，并把二者
        与第一部分的预测比较（有效样本量
        应接近 $n\, e^{-\|\mathbf{m}\|^2}$）。为什么当
        $d$ 很大时它会超过预测值？这对其作为诊断指标意味着什么？
     1. 一幅图像有数十万个坐标。你的结果
        对估计图像基于能量的模型的归一化项，以及
        用最大似然训练这样的模型，说明了什么？
   :exlabel:`ex_denoising-log-normal-weight`
1. **直线上的数据。** 设数据位于
   $\mathbb{R}^2$ 的第一条坐标轴上，$\mathbf{x}_0 = (u, 0)$，其中 $u \sim q$，$q$ 是
   $\mathbb{R}$ 上的光滑正密度，因此 $p$ 在 $\mathbb{R}^2$ 上没有密度。
     1. 证明
       $p_\sigma(\tilde{\mathbf{x}}) = q_\sigma(\tilde{x}_1)\, \mathcal{N}(\tilde{x}_2;\, 0, \sigma^2)$,
        其中 $q_\sigma$ 是 $q$ 被 $\mathcal{N}(0, \sigma^2)$ 模糊后的结果，并
        写出得分 $\nabla \log p_\sigma$。
     1. 证明得分的第二个分量在 $p_\sigma$ 下
        的均方为 $1 / \sigma^2$，且关于 $\tilde{x}_2$ 的斜率为
        $-1 / \sigma^2$。当 $\sigma \to 0$ 时二者会怎样？这对一个
        必须在小噪声水平下表示得分的网络
        意味着什么？
     1. 应用 Tweedie 公式 :eqref:`eq_diffusion-tweedie`。最优去噪器
        对 $\tilde{\mathbf{x}}$ 的每个坐标做了什么？
        它执行的是哪种几何操作？
     1. 设数据改为位于
        $\mathbb{R}^d$ 的 $k$ 维线性子空间上。计算得分中
        与子空间正交的分量的均方。
   :exlabel:`ex_denoising-data-on-a-line`
1. **两点数据与损失下界。** 设
   在一维中 $p = \tfrac12 \delta_{-1} + \tfrac12 \delta_{+1}$，
   在水平 $\sigma$ 下加噪。
     1. 用贝叶斯公式计算后验均值 $\mathbb{E}[x_0 \mid \tilde{x}]$，
        并证明它等于
       $\tilde{x} + \sigma^2 \frac{d}{d\tilde{x}} \log p_\sigma(\tilde{x})$,
        正如 Tweedie 公式 :eqref:`eq_diffusion-tweedie` 所要求的那样。
     1. 对 $\tilde{x} = 0$，最优去噪器返回什么？为什么
        它不是一个可能的干净取值，却在平方误差下仍是
        最好的答案？
     1. 把 :eqref:`eq_diffusion-dsm` 的最小值写成
       $\frac{1}{2 \sigma^4}\, \mathbb{E}\big[\operatorname{tr} \textrm{Cov}(\mathbf{x}_0 \mid \tilde{\mathbf{x}})\big]$,
        并证明对任何不集中于单点的数据分布，
        它都是正的。
     1. 对两点数据，把最小值写成关于 $\tilde{x}$ 的一维积分，
        并对 $\sigma \in \{0.25, 0.5, 1, 2\}$ 用数值积分求值。
        把每个值乘以 $2\sigma^2$，
        用噪声预测损失的单位表示。解释为什么这个
        重标定后的下界在 $\sigma \to 0$ 时消失，以及为什么在
        $\sigma \to \infty$ 时也消失。
   :exlabel:`ex_denoising-regression-identity`
1. [代码] **最优线性去噪器。**
     1. 证明维纳滤波器 :eqref:`eq_diffusion-wiener` 在所有仿射
        映射 $D$ 中最小化
        $\mathbb{E}\|D(\tilde{\mathbf{x}}) - \mathbf{x}_0\|^2$——对均值为
        $\boldsymbol{\mu}$、协方差为 $\boldsymbol{\Sigma}$ 的任何数据分布
        都成立——且其每像素平方误差为
        $\frac{1}{d} \sum_i \sigma^2 \lambda_i / (\lambda_i + \sigma^2)$，其中
        $\lambda_1, \ldots, \lambda_d$ 是 $\boldsymbol{\Sigma}$ 的特征值。
     1. 用 `Sigma` 在 $\sigma = 0.5$ 下计算这个预测值，并与
        `x_lin` 打印出的误差比较。
     1. 统计 $\sigma \in \{0.25, 0.5, 1\}$ 时 `Sigma` 中
        大于 $\sigma^2$ 的特征值，并把几个对应的
        特征向量画成图像。每个噪声水平下滤波器保留了什么？
   :exlabel:`ex_denoising-linear-denoiser`
1. [代码] **逃离模式。** ● 把贯穿全章例子中两个较低模式之间的
    谷地在一维中建模为
    $\mathcal{N}(-2.5, 0.25)$ 与 $\mathcal{N}(2.5, 0.25)$ 的等权重混合，
    势为 $U = -\log p$，势阱位于 $a = \pm 2.5$，势垒位于 $b = 0$。当
    势垒高度 $\Delta U = U(b) - U(a)$ 远大于 1 时，
    Kramers 公式 :cite:`Kramers.1940` 给出扩散
    $dX = -\tfrac12 U'(X)\, dt + dW$（即 :eqref:`eq_diffusion-langevin` 的
    连续时间极限）从一个势阱穿越到另一个的期望时间：

   $$
   \tau \approx \frac{4 \pi}{\sqrt{U''(a)\, |U''(b)|}}\, e^{\Delta U}.
   $$

     1. 计算 $\Delta U$、$U''(a)$ 和 $U''(b)$，并把 $\tau$ 换算成
        在 $h = 0.05$ 下的 Langevin 步数。
     1. 贯穿全章例子的模式 3 距模式 1（以及模式 2）约
        $4.7$，比两个较低模式之间的 $5$ 更近。沿
        两个均值之间的线段计算该例子的 $U = -\log p$，读出势垒高度，
        并以同样方式估计穿越时间。在 2,000 步中，2,000 条链里
        有多少条应从模式 1 穿越到模式 3？
     1. 对 $\sigma = 0.3$ 和 $\sigma = 1$ 的 $p_\sigma$ 重复第一部分，
        在 $\Delta U$ 较小时把结果视为数量级估计，
        并用它解释 $\sigma = 1$ 时链的权重。
        在 $\sigma = 0.3$ 下，2,000 步中应有多少条链穿越？
        `p_0.3` 打印的那一行是否吻合？
        在 $\sigma = 0.3$ 训练的网络搬运的质量至少多一倍。
        这说明模式之间学出的场有什么特点？
   :exlabel:`ex_denoising-escaping-mode`

[Discussions](https://d2l.discourse.group/t/36818)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §17.1]{.kicker}

去噪与得分函数<br>**后验均值 · 去噪得分匹配 · Tweedie 公式 · Fisher 散度盲视 · Langevin 动力学**
:::
:::

::: {.slide title="为什么去噪是通向生成建模的门户"}
[动机]{.kicker}

用最小二乘去除高斯噪声 $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma\boldsymbol\epsilon$，能让网络学到数据的局部几何：

::: {.cols .vc}
::: {.col}
- **非线性流形投影：** 在噪声水平 $\sigma = 0.5$（每像素 $\textrm{MSE} = 0.25$）下，四层卷积网络把 Fashion-MNIST 测试误差降到 **$0.031$**——比最优的 $784 \times 784$ 线性维纳滤波器（$0.045$）低 $30\%$。
- **去噪 $\iff$ 得分估计：** 由 Tweedie 公式，最优最小二乘去噪器 $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$ 等于 $\tilde{\mathbf{x}} + \sigma^2\nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}})$：它对 $\tilde{\mathbf{x}}$ 的修正量是得分的 $\sigma^2$ 倍。
- **单一水平之问：** 如果去噪器隐式学到了得分向量场 $\nabla \log p_\sigma$，能否从噪声出发沿该场向上走，生成新的图像？
:::

::: {.col .fig}
@!denoising-denoising-images-2
:::
:::
:::

::: {.slide title="得分向量场指向对数密度的上坡方向"}
[运行基准：二维高斯混合]{.kicker}

为了用精确真值检验学出的去噪器和采样器，我们使用 $\mathbb{R}^2$ 中的三峰高斯混合，均值 $(-2.5, -1.5)$、$(2.5, -1.5)$、$(0, 2.5)$，权重 $\pi_k = (0.5, 0.3, 0.2)$，宽度 $s = 0.5$：

::: {.cols .vc}
::: {.col}
- **精确得分场：** 得分 $\nabla_{\mathbf{x}} \log p(\mathbf{x})$ 用后验责任度 $r_k(\mathbf{x}) = \pi_k \mathcal{N}(\mathbf{x}; \boldsymbol\mu_k, s^2\mathbf{I}) / p(\mathbf{x})$ 对每个模式的回复拉力加权：
  $$\nabla_{\mathbf{x}} \log p(\mathbf{x}) = \sum_{k=1}^3 r_k(\mathbf{x})\,\frac{\boldsymbol\mu_k - \mathbf{x}}{s^2}$$
- **闭式高斯卷积：** 加入各向同性噪声 $\sigma\boldsymbol\epsilon$ 只是把每个分量的方差从 $s^2$ 扩大到 $s^2 + \sigma^2$。
- **模式权重藏在哪里：** 在模式 $k$ 附近，无论 $\pi_k$ 如何，$r_k(\mathbf{x}) \approx 1$；混合权重*只*在模式之间的低密度谷地里改变得分。
:::

::: {.col .fig}
![](../img/mdl-diffusion-score-field.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="三峰混合上的量化标尺" layout="tight"}
[评估二维采样器]{.kicker}

::: {.cols .vc}
::: {.col}
- **模式权重（`weights`）：** 按最近均值分配给每个模式的点的比例；校准良好的采样器能在二项误差（$\pm 0.011$）范围内恢复 $[0.500, 0.300, 0.200]$。
- **离群点比例（`stray`）：** 到每个模式中心的距离都超过 $3s = 1.5$ 的点；对二维高斯，径向距离的平方服从指数分布，尾部为 $e^{-4.5} \approx 1.1\%$。
- **模式内展布（`spread`）：** 非离群点到最近均值的均方距离（约 $2s^2 = 0.50$，上限 $2.25$）。
- **负对数似然（`NLL`）：** 真实混合的熵约为每点 $2.47$ nat（这是要逼近的目标，因为坍缩到模式中心会人为降低 NLL）。
:::

::: {.col}
本章每个二维实验都用 $2{,}000$ 个样本，把生成的点集与四项真值基准对照：

@!denoising-the-running-example-4
:::
:::
:::

::: {.slide title="最小二乘去噪学到的是后验均值"}
[最优去噪]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbb{E}\big[\|D(\tilde{\mathbf{x}}) - \mathbf{x}_0\|^2 \,\big|\, \tilde{\mathbf{x}}\big] = \big\|D(\tilde{\mathbf{x}}) - \mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]\big\|^2 + \operatorname{tr}\mathrm{Cov}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$$

- **正交分解：** 以 $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma\boldsymbol\epsilon$ 为条件，交叉项因迭代期望而消失。
- **贝叶斯最优去噪器：** 对每个 $\tilde{\mathbf{x}}$，平方误差由**后验均值** $D^\star(\tilde{\mathbf{x}}) = \mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$ 唯一最小化。
:::

::: {.col .fig}
@fig:ch17-diff-mse-posterior
:::
:::
:::

::: {.slide title="去噪得分匹配：Vincent 恒等式"}
[从条件得分到边缘得分]{.kicker}

::: {.cols .vc}
::: {.col}
$$J_{\mathrm{DSM}}(\boldsymbol\theta) = \frac{1}{2}\mathbb{E}_{\mathbf{x}_0, \boldsymbol\epsilon}\!\left[\Big\|\mathbf{s}_{\boldsymbol\theta}(\mathbf{x}_0 + \sigma\boldsymbol\epsilon) + \frac{\boldsymbol\epsilon}{\sigma}\Big\|^2\right]$$

- **已知的条件得分：** 对 $p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}_0) = \mathcal{N}(\mathbf{x}_0, \sigma^2\mathbf{I})$，条件得分为 $\nabla_{\tilde{\mathbf{x}}}\log p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}_0) = (\mathbf{x}_0 - \tilde{\mathbf{x}})/\sigma^2 = -\boldsymbol\epsilon/\sigma$。
- **Vincent 定理（2011）：** 对 $p_\sigma(\tilde{\mathbf{x}}) = \int p(\mathbf{x}_0)p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}_0)\,d\mathbf{x}_0$ 求导可得 $\nabla_{\tilde{\mathbf{x}}}\log p_\sigma(\tilde{\mathbf{x}}) = \mathbb{E}[-\boldsymbol\epsilon/\sigma \mid \tilde{\mathbf{x}}]$，因此回归到 $-\boldsymbol\epsilon/\sigma$ 上就能精确拟合 $\nabla\log p_\sigma$。
:::

::: {.col .fig}
@fig:ch17-diff-vincents-dsm
:::
:::
:::

::: {.slide title="Tweedie 公式与预测对照表"}
[去噪器、得分与噪声的等价性]{.kicker}

由于条件得分 $(\mathbf{x}_0 - \tilde{\mathbf{x}})/\sigma^2$ 在给定 $\tilde{\mathbf{x}}$ 时是 $\mathbf{x}_0$ 的仿射函数，取条件期望即得 **Tweedie 公式**：

::: {.cols .vc}
::: {.col}
$$\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}] = \tilde{\mathbf{x}} + \sigma^2 \nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}})$$

- **几何解释：** 最优去噪器沿模糊密度 $p_\sigma$ 的得分向上走一步确定性的步子，步长为 $\sigma^2$。
- **三种等价的参数化：** 训练好其中任意一个预测器，立刻就能得到另外两个：
  $$\hat{\mathbf{x}}_0(\tilde{\mathbf{x}}) = \tilde{\mathbf{x}} + \sigma^2 \hat{\mathbf{s}}(\tilde{\mathbf{x}}) = \tilde{\mathbf{x}} - \sigma\hat{\boldsymbol\epsilon}(\tilde{\mathbf{x}})$$
:::

::: {.col .fig}
![](../img/mdl-dyn-tweedie.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="实例：高斯分布上的解析收缩"}
[Tweedie 公式的闭式形式]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}] = \tilde{\mathbf{x}} - \frac{\sigma^2}{v + \sigma^2}(\tilde{\mathbf{x}} - \boldsymbol\mu) = \boldsymbol\mu + \frac{v}{v + \sigma^2}(\tilde{\mathbf{x}} - \boldsymbol\mu)$$

- **James–Stein / 维纳收缩：** 对 $\mathbf{x}_0 \sim \mathcal{N}(\boldsymbol\mu, v\mathbf{I})$，Tweedie 步按信噪总方差比 $v/(v + \sigma^2)$ 把含噪偏移朝模式中心 $\boldsymbol\mu$ 收缩。
- **定量检验（$v = s^2 = 0.25, \sigma = 0.3$）：** 收缩因子为 $0.25/0.34 = \mathbf{0.735}$，把二维点的 MSE 从 $2\sigma^2 = 0.180$ 降低 $27\%$ 至 $0.132$。
:::

::: {.col .fig}
@fig:ch17-diff-gaussian-shrinkage
:::
:::
:::

::: {.slide title="用训练好的得分 MLP 验证 Tweedie 步"}
[实验验证]{.kicker}

我们在 $\sigma = 0.3$ 下，用 $2{,}000$ 步 Adam 在 $J_{\mathrm{DSM}}$ 上训练一个两层 MLP（`TimeMLP(128, 2)`），并在 $20{,}000$ 个新测试样本上验证 Tweedie 公式：

@denoising-tweedie-s-formula

::: {.d2l-note .warn}
**被掩盖的得分误差放大：** 相对于精确后验均值，去噪 MSE 的超出量为 $\mathbb{E}\|\sigma^2(\hat{\mathbf{s}} - \nabla \log p_\sigma)\|^2 = \sigma^4\,\mathbb{E}\|\hat{\mathbf{s}} - \nabla \log p_\sigma\|^2$。由于 $\sigma^4 = 0.0081$，仅 $0.001$ 的去噪差距就掩盖了 **$0.06$ 的 Fisher 得分误差**。
:::
:::

::: {.slide title="为什么学习得分而非能量密度？"}
[绕开配分函数]{.kicker}

基于能量的模型（EBM）用一个标量网络 $E_{\boldsymbol\theta}(\mathbf{x})$ 定义密度 $p_{\boldsymbol\theta}(\mathbf{x}) = \exp(-E_{\boldsymbol\theta}(\mathbf{x})) / Z_{\boldsymbol\theta}$：

::: {.cols .vc}
::: {.col}
- **难以处理的归一化项 $Z_{\boldsymbol\theta}$：** 要保证总概率质量为 $1$，就必须对整个 $\mathbb{R}^d$ 积分：
  $$Z_{\boldsymbol\theta} = \int \exp(-E_{\boldsymbol\theta}(\mathbf{x}))\,d\mathbf{x}$$
- **昂贵的似然梯度：** 最大化 $\log p_{\boldsymbol\theta}(\mathbf{x})$ 需要 $\nabla_{\boldsymbol\theta} \log Z_{\boldsymbol\theta} = -\mathbb{E}_{p_{\boldsymbol\theta}}[\nabla_{\boldsymbol\theta} E_{\boldsymbol\theta}]$，这要求在每个梯度步内做代价高昂的 MCMC 采样。
- **得分的不变性：** 对 $\log p_{\boldsymbol\theta}(\mathbf{x})$ 关于 $\mathbf{x}$ 求导会完全消去 $\log Z_{\boldsymbol\theta}$：$\nabla_{\mathbf{x}} \log p_{\boldsymbol\theta}(\mathbf{x}) = -\nabla_{\mathbf{x}} E_{\boldsymbol\theta}(\mathbf{x})$。
:::

::: {.col .fig}
![](../img/mdl-diffusion-energy-density.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="三种得分匹配目标的比较"}
[从 Fisher 散度到去噪]{.kicker}

::: {.cols .vc}
::: {.col}
- **精确 Fisher 散度 $D_{\mathrm{F}}(p, \mathbf{s}_{\boldsymbol\theta}) = \frac{1}{2}\mathbb{E}_p[\|\mathbf{s}_{\boldsymbol\theta} - \nabla\log p\|^2]$：** 理想的目标，但难以处理，因为真值数据得分 $\nabla\log p(\mathbf{x})$ 未知。
- **显式得分匹配（Hyvärinen，2005）：** 通过分部积分消去 $\nabla\log p$，但 Jacobian 散度 $\nabla \cdot \mathbf{s}_{\boldsymbol\theta}$ 需要 $O(d)$ 次反向传播。
- **去噪得分匹配（Vincent，2011）：** 在任意维度 $d$ 下只需快速的 $O(1)$ 噪声回归，用尺度 $\sigma$ 上可控的平滑偏差换取不再计算 Jacobian 迹。
:::

::: {.col .fig .big}
@fig:ch17-diff-three-sm-losses
:::
:::
:::

::: {.slide title="单一噪声水平的两难：方差与偏差"}
[σ 上的统计权衡]{.kicker}

::: {.cols .vc}
::: {.col}
$$\text{Bias}(\sigma) = \frac{1}{2}\mathbb{E}_p\big[\|\nabla \log p_\sigma - \nabla \log p\|^2\big] = \frac{d\,\sigma^4}{2s^2(s^2 + \sigma^2)^2}$$

- **小 $\sigma$（目标方差爆炸）：** 条件目标 $-\boldsymbol\epsilon/\sigma$ 的方差为 $d/\sigma^2$，随 $\sigma \to 0$ 趋于无穷，放大估计量方差，并把链困在局部模式中。
- **大 $\sigma$（平滑偏差）：** 回归条件良好，但 $\nabla\log p_\sigma$ 低估了尖锐的干净得分 $\nabla\log p$（偏差从 $\sigma = 0.05$ 时的 $0.0004$ 攀升到 $\sigma = 1.0$ 时的 $2.6$）。
:::

::: {.col .fig}
@fig:ch17-diff-sigma-dilemma
:::
:::
:::

::: {.slide title="低维流形附近的病态梯度"}
[小 σ 下的几何失效]{.kicker}

::: {.cols .vc}
::: {.col}
$$\nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}}) = \begin{bmatrix} \partial_{\tilde{x}_1} \log q_\sigma(\tilde{x}_1) \\ -\tilde{x}_2 / \sigma^2 \end{bmatrix}$$

- **各向异性的高斯加粗：** 对支集为 $\mathbb{R}^2$ 中一维直线 $x_2 = 0$ 的数据，切向得分 $\partial_{\tilde{x}_1}\log q_\sigma$ 为 $O(1)$，而法向得分为 $-\tilde{x}_2/\sigma^2$。
- **流形悬崖的风险：** 当 $\sigma \to 0$ 时，网络必须拟合无限陡峭的法向悬崖（斜率 $-1/\sigma^2$），同时平均掉沿流形切向的 $O(1/\sigma)$ 噪声。
:::

::: {.col .fig}
@fig:ch17-diff-manifold-cliff
:::
:::
:::

::: {.slide title="得分估计误差随 σ 变化的 U 形曲线" layout="tight"}
[经验偏差-方差扫描]{.kicker}

在七个噪声水平 $\sigma \in [0.05, 1.0]$ 上训练 `TimeMLP` 模型，并以干净得分 $\nabla \log p$ 为参照评估其 Fisher 散度，呈现出一条经典的 U 形曲线：

::: {.cols .vc}
::: {.col}
- **偏差主导区（$\sigma \ge 0.5$）：** 两个训练种子都与解析平滑偏差曲线相差约 $0.1$ 以内——网络准确学到了 $\nabla \log p_\sigma$，但 $p_\sigma \neq p$。
- **方差主导区（$\sigma < 0.1$）：** 平滑偏差消失，但 $1/\sigma$ 的目标噪声使测试误差急剧反弹，且在不同种子间波动很大。
- **单一水平的最佳点：** 误差在 $\sigma \approx s/3 \in [0.1, 0.2]$ 附近最小（约 $0.15$–$0.25$）。
:::

::: {.col}
@!denoising-the-loss-floor-and-the-noise-level
:::
:::
:::

::: {.slide title="为什么 Fisher 散度对模式权重盲视"}
[局部得分的结构性局限]{.kicker}

用 $721 \times 721$ 网格上的二维数值积分，把真实混合 $\pi = (0.5, 0.3, 0.2)$ 与等权重混合 $\pi_{\textrm{eq}} = (1/3, 1/3, 1/3)$ 比较：

::: {.cols .vc}
::: {.col}
@!denoising-blindness-to-mode-weights

- **比网络误差低四个数量级：** 在 $\sigma = 0$ 时，KL 散度为 $0.069$ nat，而 Fisher 散度仅为 **$1.5 \times 10^{-5}$**（我们训练最好的 MLP 则为 $\ge 0.15$）。
- **原因：** 在每个模式 $k$ 内，$\nabla \log p(\mathbf{x}) \approx (\boldsymbol\mu_k - \mathbf{x})/s^2$ 与 $\pi_k$ 无关；得分只在 $p(\mathbf{x}) \approx 0$ 的空谷地里有差异。
:::

::: {.col .fig}
![](../img/mdl-diffusion-noise-ladder.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="Langevin 动力学：仅凭得分场采样"}
[基于得分的 MCMC]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{x}_{k+1} = \mathbf{x}_k + \frac{h}{2}\,\mathbf{s}(\mathbf{x}_k) + \sqrt{h}\,\boldsymbol\xi_k, \qquad \boldsymbol\xi_k \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$$

- **平稳性保证与步长膨胀：** 当 $\mathbf{s} = \nabla\log p$ 且 $h \to 0$ 时，上坡漂移与布朗噪声平衡，使 $p(\mathbf{x})$ 保持不变（而有限的 $h$ 会把方差膨胀到 $v/(1 - h/4v)$）。
- **Kramers 势垒瓶颈：** 跨越模式间 $\Delta U \approx 10\text{--}12$ nat 的谷地，需要约 $\tau \propto e^{\Delta U} \approx 10^6$ 步的期望时间。
:::

::: {.col .fig}
@fig:ch17-diff-langevin-step
:::
:::
:::

::: {.slide title="精确得分场与学出得分场上的 Langevin 链"}
[经验混合检验]{.kicker}

从 $\mathcal{N}(\mathbf{0}, 9\mathbf{I})$ 出发启动 $2{,}000$ 条链（每个模式约 $1/3$），我们在五个得分场上各运行 $2{,}000$ 步 Langevin 更新（$h = 0.05$）：

@!denoising-sampling-with-a-score-1
:::

::: {.slide title="诊断单一水平采样的失效"}
[混合与锐度]{.kicker}

::: {.cols .vc}
::: {.col}
- **精确干净得分（$\nabla\log p$）：** 产生尖锐的模式（$\text{spread} \approx 0.50, \text{strays} = 1\text{--}2\%$），但 $10\text{--}12$ nat 的谷地把链困在初始的各约三分之一的比例中。
- **宽模糊得分（$\nabla\log p_{1.0}$）：** 填平谷地，恢复接近真实 $[0.5, 0.3, 0.2]$ 的权重，但把模式内展布翻倍到 $\approx 0.97$（$\text{strays} = 41\text{--}42\%$）。
- **训练得到的 MLP 得分（$\sigma = 0.3$）：** 仍被 $7\text{--}9$ nat 的势垒阻挡；模式间的漂移大概来自空谷地中的逼近误差。
:::

::: {.col .fig .big}
@fig:ch17-diff-single-level-table
:::
:::
:::

::: {.slide title="高维去噪：卷积网络与维纳滤波器"}
[扩展到 784 维衣物图像]{.kicker}

::: {.cols .vc}
::: {.col}
$$D_{\mathrm{lin}}(\tilde{\mathbf{x}}) = \boldsymbol\mu + \boldsymbol\Sigma(\boldsymbol\Sigma + \sigma^2\mathbf{I})^{-1}(\tilde{\mathbf{x}} - \boldsymbol\mu)$$

- **线性子空间与弯曲流形（Fashion-MNIST 上 $\sigma = 0.5$）：** 最优 $784 \times 784$ 维纳滤波器按 $\lambda_i/(\lambda_i + \sigma^2)$ 收缩每个 PCA 分量（$\textrm{MSE} = 0.045$），而我们的四层卷积网络投影到非线性的衣物流形上（$\textrm{MSE} \approx 0.031$，低出 20 个以上的标准误）。
- **为何单步去噪不是生成：** 在高噪声下，$\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$ 会把所有相符的衣物平均成一片模糊。
:::

::: {.col .fig}
@fig:ch17-diff-wiener-vs-cnn
:::
:::
:::

::: {.slide title="概念检查：Tweedie 公式与噪声尺度"}
[检查你的理解]{.kicker}

用三道基础的得分匹配计算题检验你的直觉：

1. **把噪声换算成得分与干净点：** 在噪声水平 $\sigma = 0.5$ 下，一个噪声预测网络对含噪输入 $\tilde{\mathbf{x}} = (1.0, 1.0)$ 输出 $\hat{\boldsymbol\epsilon} = (0.6, -0.3)$。相应的得分 $\hat{\mathbf{s}}(\tilde{\mathbf{x}})$ 和 Tweedie 去噪估计 $\hat{\mathbf{x}}_0(\tilde{\mathbf{x}})$ 是什么？
2. **计算平滑偏差：** 对宽度 $s = 0.5$ 的二维高斯分量（$d = 2$），在 $\sigma = 0.5$ 时解析的 Fisher 偏差 $\frac{1}{2}\mathbb{E}_p\|\nabla \log p_\sigma - \nabla \log p\|^2$ 是多少？当 $\sigma \to \infty$ 时它趋于什么极限？
3. **单一水平的权衡：** 为什么没有任何单一噪声水平 $\sigma$ 能在 Langevin 动力学下同时给出准确的全局模式权重和尖锐的局部样本？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **得分：** $\hat{\mathbf{s}} = -\hat{\boldsymbol\epsilon}/\sigma = \mathbf{(-1.2, 0.6)}$。**去噪点：** $\hat{\mathbf{x}}_0 = \tilde{\mathbf{x}} - \sigma\hat{\boldsymbol\epsilon} = \tilde{\mathbf{x}} + \sigma^2\hat{\mathbf{s}} = (1, 1) - (0.3, -0.15) = \mathbf{(0.7, 1.15)}$。
2. **$\sigma = s = 0.5$ 时的偏差：** $\frac{d\sigma^4}{2s^2(s^2+\sigma^2)^2} = \frac{2(0.0625)}{2(0.25)(0.5)^2} = \mathbf{1.0}$。当 $\sigma \to \infty$ 时，$\nabla \log p_\sigma \to \mathbf{0}$，偏差饱和于干净得分的完整范数 $d/(2s^2) = \mathbf{4.0}$。
3. 小 $\sigma$ 时，低密度谷地隔离了模式（$D_{\mathrm{F}}$ 对权重盲视，Kramers 逃逸需要 $\sim 10^6$ 步）；大 $\sigma$ 时谷地被填平，链得以混合，但平稳样本服从宽密度 $p_\sigma$。
:::
:::

::: {.slide title="小结：去噪、得分与单一水平的局限"}
[要点回顾]{.kicker}

| 概念 / 工具 | 数学形式 | 行为 / 复杂度 | 在生成扩散中的作用 |
| :--- | :--- | :--- | :--- |
| **最优 MSE 去噪器** | $D^\star(\tilde{\mathbf{x}}) = \mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$ | 对干净点的后验平均 | 用直接回归取代对抗博弈 |
| **去噪得分匹配** | $\frac{1}{2}\mathbb{E}\big[\|\mathbf{s}_{\boldsymbol\theta}(\mathbf{x}_0 + \sigma\boldsymbol\epsilon) + \boldsymbol\epsilon/\sigma\|^2\big]$ | $O(1)$ 次反向传播；无需 $Z_{\boldsymbol\theta}$ 或 Jacobian 迹 | 拟合模糊后的边缘得分 $\nabla \log p_\sigma(\tilde{\mathbf{x}})$ |
| **Tweedie 公式** | $\hat{\mathbf{x}}_0 = \tilde{\mathbf{x}} + \sigma^2\hat{\mathbf{s}} = \tilde{\mathbf{x}} - \sigma\hat{\boldsymbol\epsilon}$ | 联系 $\hat{\mathbf{x}}_0$、$\hat{\mathbf{s}}$ 与 $\hat{\boldsymbol\epsilon}$ 的仿射映射 | 统一去噪器、噪声与得分预测器 |
| **小 $\sigma$ 区域** | 目标 $-\boldsymbol\epsilon/\sigma$，法向斜率 $-1/\sigma^2$ | 损失下界 $\propto d/\sigma^2$；Kramers 时间 $\propto e^{\Delta U}$ | 局部模式尖锐，但链被困住且丢失权重 |
| **大 $\sigma$ 区域** | 模糊密度 $p_\sigma = p * \mathcal{N}(\mathbf{0}, \sigma^2\mathbf{I})$ | 得分偏差 $\propto \sigma^4$；模式方差 $s^2 + \sigma^2$ | 全局模式快速混合，但样本高度模糊 |
| **下一步（§{sec_diffusion-gaussian-paths} 路径）** | $\mathbf{x}_t = \alpha_t\mathbf{x}_0 + \sigma_t\boldsymbol\epsilon$ ($t \in [0, 1]$) | 从纯噪声（$t=1$）退火到数据（$t=0$） | 结合粗尺度的混合与细尺度的锐度 |
:::
