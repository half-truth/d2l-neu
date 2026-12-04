```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('pytorch')
```

# 高斯过程先验

理解高斯过程（Gaussian processes, GPs）对于思考模型构建与泛化非常重要，也是在主动学习、深度学习中的超参数调优等多种应用中取得最先进性能的关键。高斯过程无处不在，了解它们是什么、如何使用，对我们大有裨益。

在本节中，我们介绍函数上的高斯过程_先验_（priors）。在下一个 notebook 中，我们将展示如何利用这些先验进行_后验推断_（posterior inference）并做出预测。下一节可以看作"一目了然的高斯过程"，快速给出在实践中应用高斯过程所需的一切。

```{.python .input #gp-priors-gaussian-process-priors}
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #gp-priors-gaussian-process-priors-1}
from scipy.spatial import distance_matrix
```

```{.python .input #gp-priors-gaussian-process-priors-2}
d2l.set_figsize()
```

## 定义

高斯过程定义为_一组随机变量，其中任意有限个随机变量都服从联合高斯分布_。如果函数 $f(x)$ 是一个高斯过程，具有_均值函数_（mean function）$m(x)$ 和_协方差函数_（covariance function）即_核函数_（kernel）$k(x,x')$，记作 $f(x) \sim \mathcal{GP}(m, k)$，那么在任意一组输入点 $x$（时间、空间位置、图像像素等）处查询得到的任意一组函数值，都服从均值为 $\mu$、协方差矩阵为 $K$ 的联合多元高斯分布：$f(x_1),\dots,f(x_n) \sim \mathcal{N}(\mu, K)$，其中 $\mu_i = \mathbb{E}[f(x_i)] = m(x_i)$，$K_{ij} = \textrm{Cov}(f(x_i),f(x_j)) = k(x_i,x_j)$。

这个定义看起来抽象而难以接近，但高斯过程实际上是非常简单的对象。任何形如

$$f(x) = w^{\top} \phi(x) = \langle w, \phi(x) \rangle,$$
:eqlabel:`eq_gp-function`

的函数，其中 $w$ 采自高斯（正态）分布，$\phi$ 是任意一组基函数构成的向量，例如 $\phi(x) = (1, x, x^2, ..., x^d)^{\top}$，都是一个高斯过程。此外，任何高斯过程 $f(x)$ 都可以表示为 :eqref:`eq_gp-function` 式的形式。让我们来看几个具体的例子，以便初步熟悉高斯过程，之后就能体会到它们是多么简单而有用。

## 一个简单的高斯过程

假设 $f(x) = w_0 + w_1 x$，且 $w_0, w_1 \sim \mathcal{N}(0,1)$，其中 $w_0, w_1, x$ 都是一维的。我们可以等价地把这个函数写成内积的形式 $f(x) = (w_0, w_1)(1, x)^{\top}$。在上面的 :eqref:`eq_gp-function` 式中，$w = (w_0, w_1)^{\top}$，$\phi(x) = (1,x)^{\top}$。

对任意 $x$，$f(x)$ 是两个高斯随机变量之和。由于高斯分布对加法封闭，所以对任意 $x$，$f(x)$ 也是高斯随机变量。事实上，对任意特定的 $x$，我们可以算出 $f(x)$ 服从 $\mathcal{N}(0,1+x^2)$。类似地，对任意一组输入 $x_1,\dots,x_n$，任意一组函数值 $(f(x_1),\dots,f(x_n))$ 的联合分布都是多元高斯分布。因此 $f(x)$ 是一个高斯过程。

简言之，$f(x)$ 是一个_随机函数_（random function），即_函数上的一个分布_（distribution over functions）。我们可以通过反复采样 $w_0, w_1$ 的值，并可视化对应的函数 $f(x)$——它们是斜率和截距各不相同的直线——来窥见这个分布的一些特征，如下所示：

```{.python .input #gp-priors-a-simple-gaussian-process}
def lin_func(x, n_sample):
    preds = np.zeros((n_sample, x.shape[0]))
    for ii in range(n_sample):
        w = np.random.normal(0, 1, 2)
        y = w[0] + w[1] * x
        preds[ii, :] = y
    return preds

x_points = np.linspace(-5, 5, 50)
outs = lin_func(x_points, 10)
lw_bd = -2 * np.sqrt((1 + x_points ** 2))
up_bd = 2 * np.sqrt((1 + x_points ** 2))

d2l.plt.fill_between(x_points, lw_bd, up_bd, alpha=0.25)
d2l.plt.plot(x_points, np.zeros(len(x_points)), linewidth=4, color='black')
d2l.plt.plot(x_points, outs.T)
d2l.plt.xlabel("x", fontsize=20)
d2l.plt.ylabel("f(x)", fontsize=20)
d2l.plt.show()
```

如果 $w_0$ 和 $w_1$ 改为采自 $\mathcal{N}(0,\alpha^2)$，你觉得改变 $\alpha$ 会如何影响函数上的分布？

## 从权重空间到函数空间

在上图中，我们看到了模型中参数上的分布如何诱导出函数上的分布。虽然我们通常对自己想要建模的函数有所想法——它们是平滑的、周期性的、快速变化的等等——但对很大程度上不可解释的参数进行推理却相当繁琐。幸运的是，高斯过程提供了一种_直接_对函数进行推理的简便机制。由于高斯分布完全由它的前两阶矩——均值和协方差矩阵——确定，因此高斯过程相应地由其均值函数和协方差函数定义。

在上面的例子中，均值函数为

$$m(x) = \mathbb{E}[f(x)] = \mathbb{E}[w_0 + w_1x] = \mathbb{E}[w_0] + \mathbb{E}[w_1]x = 0+0 = 0.$$

类似地，协方差函数为

$$
\begin{aligned}
k(x,x') &= \textrm{Cov}(f(x),f(x')) = \mathbb{E}[f(x)f(x')]-\mathbb{E}[f(x)]\mathbb{E}[f(x')] \\
&= \mathbb{E}[w_0^2 + w_0w_1x' + w_1w_0x + w_1^2xx'] = 1 + xx'.
\end{aligned}
$$

现在，我们函数上的分布可以直接指定并从中采样，而无需从参数的分布中采样。例如，要从 $f(x)$ 中抽样，我们只需对想要查询的任意一组 $x$ 构造相应的多元高斯分布，然后直接从中采样。我们将逐渐看到这种表述的优势所在。

首先，我们注意到，对上面简单的直线模型所做的推导，基本上同样适用于求出_任何_形如 $f(x) = w^{\top} \phi(x)$（其中 $w \sim \mathcal{N}(u,S)$）的模型的均值函数和协方差函数。在这种情况下，均值函数为 $m(x) = u^{\top}\phi(x)$，协方差函数为 $k(x,x') = \phi(x)^{\top}S\phi(x')$。由于 $\phi(x)$ 可以表示由任意非线性基函数构成的向量，我们考虑的是一个十分一般的模型类，甚至包括具有_无限_多个参数的模型。

## 径向基函数（RBF）核

_径向基函数_（radial basis function, RBF）核是高斯过程以及一般核机器中最流行的协方差函数。
该核的形式为 $k_{\textrm{RBF}}(x,x') = a^2\exp\left(-\frac{1}{2\ell^2}||x-x'||^2\right)$，其中 $a$ 是幅度（amplitude）参数，$\ell$ 是_长度尺度_（lengthscale）超参数。

让我们从权重空间出发推导这个核。考虑函数

$$f(x) = \sum_{i=1}^J w_i \phi_i(x), w_i  \sim \mathcal{N}\left(0,\frac{\sigma^2}{J}\right), \phi_i(x) = \exp\left(-\frac{(x-c_i)^2}{2\ell^2 }\right).$$

$f(x)$ 是一系列径向基函数的和，这些基函数的宽度为 $\ell$，中心位于各点 $c_i$，如下图所示。

```{.python .input #gp-priors-rbf-basis-figure}
# Plot a handful of radial basis functions phi_i(x) centred at points c_i,
# and a sample f(x) = sum_i w_i phi_i(x) with w_i ~ N(0, sigma^2/J).
ell = 0.4
centres = np.linspace(-2, 2, 9)
xs = np.linspace(-3, 3, 400)
basis = np.exp(-((xs[:, None] - centres[None, :]) ** 2) / (2 * ell ** 2))

rng = np.random.default_rng(0)
w = rng.normal(0., 1. / np.sqrt(len(centres)), size=len(centres))
f = basis @ w

fig, ax = d2l.plt.subplots(1, 2, figsize=(7, 2.6))
ax[0].plot(xs, basis, alpha=0.7)
ax[0].set_title(r"Basis functions $\phi_i(x)$")
ax[0].set_xlabel("x")
ax[1].plot(xs, f, color="C3")
ax[1].set_title(r"$f(x) = \sum_i w_i \phi_i(x)$")
ax[1].set_xlabel("x")
d2l.plt.tight_layout()
d2l.plt.show()
```

我们可以认出 $f(x)$ 具有形如 $w^{\top} \phi(x)$ 的形式，其中 $w = (w_1,\dots,w_J)^{\top}$，而 $\phi(x)$ 是一个包含各个径向基函数的向量。该高斯过程的协方差函数为

$$k(x,x') = \frac{\sigma^2}{J} \sum_{i=1}^{J} \phi_i(x)\phi_i(x').$$

现在我们考虑当参数（也就是基函数）的个数趋于无穷时会发生什么。令 $c_J = \log J$，$c_1 = -\log J$，$c_{i+1}-c_{i} = \Delta c = 2\frac{\log J}{J}$，并令 $J \to \infty$。协方差函数变成黎曼和：

$$k(x,x') = \lim_{J \to \infty} \frac{\sigma^2}{J} \sum_{i=1}^{J} \phi_i(x)\phi_i(x') = \int_{c_0}^{c_\infty} \phi_c(x)\phi_c(x') dc.$$

令 $c_0 = -\infty$、$c_\infty = \infty$，我们把无穷多个基函数铺满整个实数轴，相邻基函数相距 $\Delta c \to 0$：

$$
\begin{aligned}
k(x,x') &= \int_{-\infty}^{\infty} \exp(-\frac{(x-c)^2}{2\ell^2}) \exp(-\frac{(x'-c)^2}{2\ell^2 }) dc \\
&= \sqrt{\pi}\ell \sigma^2 \exp(-\frac{(x-x')^2}{2(\sqrt{2} \ell)^2}) \propto k_{\textrm{RBF}}(x,x').
\end{aligned}
$$

值得花一点时间来消化我们在这里所做的事情。通过转向函数空间的表示，我们用有限的计算量推导出了如何表示一个具有_无限_多个参数的模型。带 RBF 核的高斯过程是一个_万能逼近器_（universal approximator），能够以任意精度表示任何连续函数。从上面的推导中我们可以直观地看出原因：令 $\ell \to 0$，我们可以把每个径向基函数坍缩成一个点质量，并给每个点质量任意的高度。

因此，带 RBF 核的高斯过程是一个拥有无限个参数的模型，比任何有限神经网络都要灵活得多。也许所有关于_过参数化_（overparametrized）神经网络的喧嚷都放错了重点。正如我们将看到的，带 RBF 核的高斯过程不会过拟合，事实上在小数据集上提供了格外令人信服的泛化性能。此外，:cite:`zhang2021understanding` 中的例子——比如能够完美拟合带随机标签的图像，同时在结构化问题上仍然泛化良好——可以用高斯过程完美复现 :cite:`wilson2020bayesian`。神经网络并没有我们通常认为的那么独特。

通过直接从函数的分布中采样，我们可以对带 RBF 核的高斯过程以及_长度尺度_（length-scale）等超参数建立更进一步的直觉。与之前一样，这涉及一个简单的流程：

1. 选择我们想要查询 GP 的输入点 $x$：$x_1,\dots,x_n$。
2. 计算 $m(x_i)$（$i = 1,\dots,n$）以及 $k(x_i,x_j)$（$i,j = 1,\dots,n$），分别构成均值向量 $\mu$ 和协方差矩阵 $K$，其中 $(f(x_1),\dots,f(x_n)) \sim \mathcal{N}(\mu, K)$。
3. 从这个多元高斯分布中采样，得到样本函数值。
4. 多采样几次，以可视化在这些查询点处的更多样本函数。

我们在下图中演示这一过程。

```{.python .input #gp-priors-the-radial-basis-function-rbf-kernel}
def rbfkernel(x1, x2, ls=4.):  #@save
    dist = distance_matrix(np.expand_dims(x1, 1), np.expand_dims(x2, 1))
    return np.exp(-(1. / ls**2 / 2) * (dist ** 2))

x_points = np.linspace(0, 5, 50)
meanvec = np.zeros(len(x_points))
covmat = rbfkernel(x_points,x_points, 1)

prior_samples= np.random.multivariate_normal(meanvec, covmat, size=5);
d2l.plt.plot(x_points, prior_samples.T, alpha=0.5)
d2l.plt.show()
```

## 神经网络核

机器学习中关于高斯过程的研究是由神经网络研究引发的。Radford Neal 一直在追求越来越大的贝叶斯神经网络，并最终在 1994 年证明（后于 1996 年发表，因为它是 NeurIPS 最著名的拒稿之一）：当隐藏单元数量趋于无穷时，这样的网络会变成具有特定核函数的高斯过程 :cite:`neal1996bayesian`。对这一推导的兴趣重新浮现，诸如神经正切核（neural tangent kernel）之类的思想被用于研究神经网络的泛化性质 :cite:`matthews2018gaussian` :cite:`novak2018bayesian`。我们可以如下推导神经网络核。

考虑一个具有单个隐藏层的神经网络函数 $f(x)$：

$$f(x) = b + \sum_{i=1}^{J} v_i h(x; u_i).$$

$b$ 是偏置，$v_i$ 是隐藏层到输出的权重，$h$ 是任意有界的隐藏单元传递函数，$u_i$ 是输入到隐藏层的权重，$J$ 是隐藏单元的个数。设 $b$ 和 $v_i$ 相互独立、均值为零，方差分别为 $\sigma_b^2$ 和 $\sigma_v^2/J$，并设 $u_i$ 独立同分布。于是我们可以用中心极限定理证明：任意一组函数值 $f(x_1),\dots,f(x_n)$ 服从联合多元高斯分布。

相应高斯过程的均值函数和协方差函数为：

$$m(x) = \mathbb{E}[f(x)] = 0$$

$$k(x,x') = \textrm{Cov}[f(x),f(x')] = \mathbb{E}[f(x)f(x')] = \sigma_b^2 + \frac{1}{J} \sum_{i=1}^{J} \sigma_v^2 \mathbb{E}[h_i(x; u_i)h_i(x'; u_i)]$$

在某些情况下，我们基本上能以封闭形式求出这个协方差函数。令 $h(x; u) = \textrm{erf}(u_0 + \sum_{j=1}^{P} u_j x_j)$，其中 $\textrm{erf}(z) = \frac{2}{\sqrt{\pi}} \int_{0}^{z} e^{-t^2} dt$，且 $u \sim \mathcal{N}(0,\Sigma)$。令 $\tilde{x} = (1, x_1, \dots, x_P)^{\top}$ 表示输入 $x$ 在前面补上 $1$ 以吸收偏置 $u_0$ 后的形式。则

$$k(x,x') = \frac{2}{\pi} \arcsin\left(\frac{2 \tilde{x}^{\top} \Sigma \tilde{x}'}{\sqrt{(1 + 2 \tilde{x}^{\top} \Sigma \tilde{x})(1 + 2 \tilde{x}'^{\top} \Sigma \tilde{x}')}}\right).$$

RBF 核是_平稳的_（stationary），也就是说它是_平移不变的_（translation invariant），因此可以写成 $\tau = x-x'$ 的函数。直观地说，平稳性意味着函数的高层次性质（例如变化速率）不会随我们在输入空间中的移动而改变。然而，神经网络核是_非平稳的_（non-stationary）。下面，我们展示来自具有该核的高斯过程的样本函数。可以看到，函数在原点附近的形态在质上有明显的不同。

## 小结

进行贝叶斯推断的第一步是指定先验。高斯过程可以用来指定函数上的整个先验。从传统的"权重空间"建模视角出发，我们可以先确定模型的函数形式，再为参数引入一个分布，从而诱导出函数上的先验。我们也可以直接在函数空间中指定先验分布，其性质由核来控制。函数空间的方法有许多优点。我们可以构建实际上对应于无限多个参数的模型，却只使用有限的计算量！此外，虽然这些模型非常灵活，但它们也对先验上可能出现的函数类型做出了较强的假设，从而在小数据集上取得相对良好的泛化。

函数空间中模型的假设由核直观地控制，核通常编码了函数更高层次的性质，例如平滑性和周期性。许多核是平稳的，即它们是平移不变的。从带平稳核的高斯过程中抽取的函数，无论我们在输入空间的哪个位置观察，都具有大致相同的高层次性质（例如变化速率）。

高斯过程是一个相对一般的模型类，只要我们对参数有高斯先验，它就包含许多我们早已熟悉的模型，例如多项式、傅里叶级数等等。它们还包括具有无限个参数的神经网络，即使参数上没有高斯分布。这一由 Radford Neal 发现的联系，促使机器学习研究者从神经网络转向了高斯过程。


## 练习

1. 从带 Ornstein-Uhlenbeck（OU）核 $k_{\textrm{OU}}(x,x') = \exp\left(-\frac{|x - x'|}{\ell}\right)$ 的 GP 中抽取先验样本函数。如果固定长度尺度 $\ell$ 相同，这些函数与带 RBF 核的 GP 的样本函数看起来有何不同？

2. 改变 RBF 核的_幅度_ $a^2$会如何影响函数上的分布？

3. 假设我们构造 $u(x) = f(x) + 2g(x)$，其中 $f(x) \sim \mathcal{GP}(m_1,k_1)$，$g(x) \sim \mathcal{GP}(m_2,k_2)$。$u(x)$ 是高斯过程吗？如果是，它的均值函数和协方差函数是什么？

4. 假设我们构造 $g(x) = a(x)f(x)$，其中 $f(x) \sim \mathcal{GP}(0,k)$，$a(x) = x^2$。$g(x)$ 是高斯过程吗？如果是，它的均值函数和协方差函数是什么？$a(x)$ 有什么影响？从 $g(x)$ 中抽取的样本函数看起来是什么样的？

5. 假设我们构造 $u(x) = f(x)g(x)$，其中 $f(x) \sim \mathcal{GP}(m_1,k_1)$，$g(x) \sim \mathcal{GP}(m_2,k_2)$。$u(x)$ 是高斯过程吗？如果是，它的均值函数和协方差函数是什么？

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/12116)
:end_tab:

<!-- slides -->

::: {.slide title="高斯过程先验"}
**高斯过程** = *函数*上的概率分布。任取一组有限的输入点
$\{x_1, \ldots, x_n\}$；对应的值 $\{f(x_1), \ldots,
f(x_n)\}$ 服从联合高斯分布：

$$f(\mathbf{x}) \sim \mathcal{GP}(m(\mathbf{x}), k(\mathbf{x}, \mathbf{x}')).$$

由**均值函数** $m$（常为 0）和**协方差核** $k$ 指定。在有限个
点上从 GP 采样 = 从一个多元高斯分布采样，其协方差矩阵由 $k$
填充。

GP 是非参数的——模型容量随数据增长。免费得到封闭形式的贝叶斯
回归；处处有原则性的不确定性。它是贝叶斯优化、主动学习和不确
定性量化的基石。
:::

::: {.slide title="设置"}
@gp-priors-gaussian-process-priors
:::

::: {.slide title="从简单 GP 采样" except="pytorch"}
选定一个核，在网格上求值 → 协方差矩阵 → 多元正态采样。每个
样本都是一个平滑函数：

@gp-priors-a-simple-gaussian-process
:::

::: {.slide title="从简单 GP 采样" only="pytorch"}
选定一个核，在网格上求值 → 协方差矩阵 → 多元正态采样。每个
样本都是一个平滑函数：

::: {.cols .vc}
::: {.col}
@-gp-priors-a-simple-gaussian-process
:::

::: {.col .fig}
@!gp-priors-a-simple-gaussian-process
:::
:::
:::

::: {.slide title="RBF 核" except="pytorch"}
$$k(x, x') = \sigma^2 \exp\!\left(-\frac{(x - x')^2}{2 \ell^2}\right).$$

两个超参数：幅度 $\sigma$ 和长度尺度 $\ell$。$\ell$ 长 → 平滑的
函数；$\ell$ 短 → 起伏多的函数。通用回归中最常用的核：

@gp-priors-the-radial-basis-function-rbf-kernel
:::

::: {.slide title="RBF 核" only="pytorch"}
$$k(x, x') = \sigma^2 \exp\!\left(-\frac{(x - x')^2}{2 \ell^2}\right).$$

两个超参数：幅度 $\sigma$ 和长度尺度 $\ell$。$\ell$ 长 → 平滑的
函数；$\ell$ 短 → 起伏多的函数。通用回归中最常用的核：

::: {.cols .vc}
::: {.col}
@-gp-priors-the-radial-basis-function-rbf-kernel
:::

::: {.col .fig}
@!gp-priors-the-radial-basis-function-rbf-kernel
:::
:::
:::

::: {.slide title="神经网络核"}
无限宽的单隐藏层贝叶斯神经网络变成一个高斯过程：

$$f(x) = b + \sum_{i=1}^{J} v_i h(x; u_i).$$

在权重独立、均值为零的条件下，有限组函数值服从联合高斯分布，
其中

$$m(x)=\mathbb{E}[f(x)]=0,$$
$$k(x,x')=\mathbb{E}[f(x)f(x')].$$

RBF 核是平稳的：行为只取决于 $x-x'$。神经网络核是非平稳的，
因此函数类可以随输入空间变化。
:::

::: {.slide title="回顾"}
- GP = 由均值 + 核定义的函数上的分布。
- 有限维边缘分布 = 多元高斯；这正是 GP 可解的原因。
- 核设计 = 函数类设计（平滑性、周期性、ARD、深核等）。
- 后验推断（下一讲）是封闭形式的高斯运算。
:::
