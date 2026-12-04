```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('pytorch')
#required_libs("gpytorch")
```

# 高斯过程推断

在本节中，我们将展示如何利用上一节介绍的高斯过程先验进行后验推断并做出预测。我们从回归开始，在回归中可以进行_闭式_（closed form）推断。这是一节"高斯过程速览"，帮助你在实践中快速上手高斯过程。我们会先从零开始编写所有基本运算的代码，然后介绍 [GPyTorch](https://gpytorch.ai/)，它会让我们使用最先进的高斯过程并将其与深度神经网络集成变得更加方便。我们将在下一节深入探讨这些更高级的主题。在那节中，我们还会考虑需要近似推断的情形——分类、点过程，或任何非高斯似然。

## 回归的后验推断

_观测_（observation）模型把我们想要学习的函数 $f(x)$ 与我们的观测 $y(x)$ 联系起来，二者都以某个输入 $x$ 为索引。在分类中，$x$ 可以是图像的像素，$y$ 是对应的类别标签。在回归中，$y$ 通常表示连续的输出，例如地表温度、海平面、$CO_2$ 浓度等等。

在回归中，我们常常假设输出由一个无噪声的隐函数 $f(x)$ 加上独立同分布的高斯噪声 $\epsilon(x)$ 给出：

$$y(x) = f(x) + \epsilon(x),$$
:eqlabel:`eq_gp-regression`

其中 $\epsilon(x) \sim \mathcal{N}(0,\sigma^2)$。令 $\mathbf{y} = y(X) = (y(x_1),\dots,y(x_n))^{\top}$ 表示训练观测构成的向量，$\mathbf{f} = (f(x_1),\dots,f(x_n))^{\top}$ 表示在训练输入 $X = {x_1, \dots, x_n}$ 处查询得到的无噪声隐函数值构成的向量。

我们假设 $f(x) \sim \mathcal{GP}(m,k)$，这意味着任意一组函数值 $\mathbf{f}$ 都服从联合多元高斯分布，其均值向量为 $\mu_i = m(x_i)$，协方差矩阵为 $K_{ij} = k(x_i,x_j)$。RBF 核 $k(x_i,x_j) = a^2 \exp\left(-\frac{1}{2\ell^2}||x_i-x_j||^2\right)$ 是协方差函数的标准选择。为了记号简洁，我们假设均值函数 $m(x)=0$；我们的推导之后可以很容易地推广。

假设我们想在一组输入 $$X_* = x_{*1},x_{*2},\dots,x_{*m}.$$ 处做出预测。那么我们希望求出 $p(\mathbf{f}_* | \mathbf{y}, X)$。在回归情形下，我们可以在求出 $\mathbf{f}_* = f(X_*)$ 与 $\mathbf{y}$ 的联合分布之后，利用高斯恒等式方便地得到这个分布。

如果在训练输入 $X$ 处计算 :eqref:`eq_gp-regression` 式，我们有 $\mathbf{y} = \mathbf{f} + \mathbf{\epsilon}$。根据高斯过程的定义（见上一节），$\mathbf{f} \sim \mathcal{N}(0,K(X,X))$，其中 $K(X,X)$ 是把我们的协方差函数（又称_核_）在所有输入对 $x_i, x_j \in X$ 上求值得到的 $n \times n$ 矩阵。$\mathbf{\epsilon}$ 只是由来自 $\mathcal{N}(0,\sigma^2)$ 的独立同分布样本构成的向量，因此服从 $\mathcal{N}(0,\sigma^2I)$ 分布。$\mathbf{y}$ 是两个独立的多元高斯变量之和，因此服从 $\mathcal{N}(0, K(X,X) + \sigma^2I)$ 分布。还可以证明 $\textrm{Cov}(\mathbf{f}_*, \mathbf{y}) = \textrm{Cov}(\mathbf{y},\mathbf{f}_*)^{\top} = K(X_*,X)$，其中 $K(X_*,X)$ 是在所有测试输入与训练输入对上对核求值得到的 $m \times n$ 矩阵。

$$
\begin{bmatrix}
\mathbf{y} \\
\mathbf{f}_*
\end{bmatrix}
\sim
\mathcal{N}\left(0, 
\mathbf{A} = \begin{bmatrix}
K(X,X)+\sigma^2I & K(X,X_*) \\
K(X_*,X) & K(X_*,X_*)
\end{bmatrix}
\right)
$$

然后我们可以使用标准的高斯恒等式，从联合分布求出条件分布（例如参见 Bishop 第 2 章），
$\mathbf{f}_* | \mathbf{y}, X, X_* \sim \mathcal{N}(m_*,S)$，其中

$$
\begin{aligned}
m_* &= K(X_*,X)[K(X,X)+\sigma^2I]^{-1}\mathbf{y}, \\
S &= K(X_*,X_*) - K(X_*,X)[K(X,X)+\sigma^2I]^{-1}K(X,X_*).
\end{aligned}
$$

通常我们并不需要使用完整的预测协方差矩阵 $S$，而是使用 $S$ 的对角线来表示每个预测的不确定性。因此我们常常写成单个测试点 $x_*$ 的预测分布，而不是一组测试点的预测分布。

核矩阵带有我们也希望估计的参数 $\theta$，例如上面 RBF 核的幅度 $a$ 和长度尺度 $\ell$。为此我们使用_边际似然_（marginal likelihood）$p(\mathbf{y} | \theta, X)$，我们在求 $\mathbf{y},\mathbf{f}_*$ 联合分布、计算边际分布时已经推导过它。正如我们将看到的，边际似然可以分解为模型拟合与模型复杂度两项，并自动地编码了用于学习超参数的奥卡姆剃刀思想。完整讨论见 MacKay 第 28 章 :cite:`mackay2003information`，以及 Rasmussen and Williams 第 5 章 :cite:`rasmussen2006gaussian`。

```{.python .input #gp-inference-posterior-inference-for-regression}
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #gp-inference-posterior-inference-for-regression-1}
import gpytorch
import matplotlib.pyplot as plt
import os
from scipy import optimize
from scipy.spatial import distance_matrix
```

```{.python .input #gp-inference-posterior-inference-for-regression-2}
# Seed RNGs so the from-scratch fit and the GPyTorch optimization land
# at reproducible values for the prose numbers below.
np.random.seed(2)
torch.manual_seed(2)

d2l.set_figsize()
```

## 用于 GP 回归预测与学习核超参数的方程

这里我们列出在高斯过程回归中用于学习超参数和进行预测的方程。同样，我们假设有一个回归目标向量 $\mathbf{y}$，以输入 $X = \{x_1,\dots,x_n\}$ 为索引，并希望在测试输入 $x_*$ 处做出预测。我们假设有方差为 $\sigma^2$ 的独立同分布加性零均值高斯噪声。我们对无噪声隐函数使用高斯过程先验 $f(x) \sim \mathcal{GP}(m,k)$，其均值为函数 $m$、核为函数 $k$。核本身带有我们想要学习的参数 $\theta$。例如，如果我们使用 RBF 核，$k(x_i,x_j) = a^2\exp\left(-\frac{1}{2\ell^2}||x-x'||^2\right)$，我们想要学习 $\theta = \{a^2, \ell^2\}$。令 $K(X,X)$ 表示对 $n$ 个训练输入的所有可能输入对计算核所得到的 $n \times n$ 矩阵。令 $K(x_*,X)$ 表示通过计算 $k(x_*, x_i)$（$i=1,\dots,n$）得到的 $1 \times n$ 向量。令 $\mu$ 表示在每个训练点 $x$ 处计算均值函数 $m(x)$ 得到的均值向量。

通常在使用高斯过程时，我们遵循一个两步流程。

1. 通过关于这些超参数最大化边际似然，学习核超参数 $\hat{\theta}$。
2. 以预测均值作为点预测，并以 2 倍预测标准差构成 95\% 可信集，条件在这些已学习的超参数 $\hat{\theta}$ 上。

对数边际似然就是一个对数高斯密度，其形式为：
$$\log p(\mathbf{y} | \theta, X) = -\frac{1}{2}\mathbf{y}^{\top}[K_{\theta}(X,X) + \sigma^2I]^{-1}\mathbf{y} - \frac{1}{2}\log|K_{\theta}(X,X) + \sigma^2I| + c$$

预测分布的形式为：
$$p(y_* | x_*, \mathbf{y}, \theta) = \mathcal{N}(a_*,v_*)$$
$$a_* = K_{\theta}(x_*,X)[K_{\theta}(X,X)+\sigma^2I]^{-1}(\mathbf{y}-\mu) + \mu$$
$$v_* = k_{\theta}(x_*,x_*) - K_{\theta}(x_*,X)[K_{\theta}(X,X)+\sigma^2I]^{-1}K_{\theta}(X,x_*)$$

## 解读学习与预测的方程

关于高斯过程的预测分布，有一些关键点需要注意：

* 尽管这一模型类非常灵活，但对 GP 回归进行_精确_的贝叶斯推断是可能的，而且是_闭式的_。除了学习核超参数之外，不存在任何_训练_。我们可以准确写下想要用来做预测的方程。高斯过程在这方面相当特殊，这极大地促成了它的便利性、通用性和持久的流行度。

* 预测均值 $a_*$ 是训练目标 $\mathbf{y}$ 的线性组合，权重为核 $K_{\theta}(x_*,X)[K_{\theta}(X,X)+\sigma^2I]^{-1}$。正如我们将看到的，核（及其超参数）因此在模型的泛化性质中扮演着关键角色。

* 预测均值显式地依赖于目标值 $\mathbf{y}$，而预测方差则不然。相反，预测的不确定性随着测试输入 $x_*$ 远离目标位置 $X$ 而增大，这由核函数决定。不过，不确定性会通过从数据学到的核超参数 $\theta$ 隐式地依赖于目标值 $\mathbf{y}$。

* 边际似然可分解为模型拟合与模型复杂度（对数行列式）两项。边际似然倾向于选择那些与数据一致的最简单拟合的超参数。

* 计算上的主要瓶颈来自求解一个线性系统，以及对 $n$ 个训练点的 $n \times n$ 对称正定矩阵 $K(X,X)$ 计算对数行列式。朴素地做，这些操作各自需要 $O(n^3)$ 的计算量，以及为核（协方差）矩阵每个条目付出的 $O(n^2)$ 存储，且往往从一次 Cholesky 分解开始。历史上，这些瓶颈把 GP 限制在大约 10000 个训练点以内的问题上，并给 GP 冠上了"很慢"的名声，而这在过去近十年里已经不准确了。在高级主题中，我们将讨论如何把 GP 扩展到数百万个点的问题。

* 对于流行的核函数选择，$K(X,X)$ 常常接近奇异，这会在进行 Cholesky 分解或其他旨在求解线性系统的运算时引发数值问题。幸运的是，在回归中我们通常处理的是 $K_{\theta}(X,X)+\sigma^2I$，噪声方差 $\sigma^2$ 被加到 $K(X,X)$ 的对角线上，显著改善了它的条件数。如果噪声方差很小，或者我们在做无噪声回归，常见的做法是在对角线上加入 $10^{-6}$ 量级的少量"抖动"（jitter），以改善条件数。


## 从零开始的完整示例

我们先创建一些回归数据，然后用一个 GP 来拟合数据，并把每一步都从零实现。
我们将从下面这个过程采样数据

$$y(x) = \sin(x) + \frac{1}{2}\sin(4x) + \epsilon,$$

其中 $\epsilon \sim \mathcal{N}(0,\sigma^2)$。我们想要找的无噪声函数是 $f(x) = \sin(x) + \frac{1}{2}\sin(4x)$。我们先用噪声标准差 $\sigma = 0.25$。

```{.python .input #gp-inference-worked-example-from-scratch-1}
def data_maker1(x, sig):
    return np.sin(x) + 0.5 * np.sin(4 * x) + np.random.randn(x.shape[0]) * sig

sig = 0.25
train_x, test_x = np.linspace(0, 5, 50), np.linspace(0, 5, 500)
train_y, test_y = data_maker1(train_x, sig=sig), data_maker1(test_x, sig=0.)

d2l.plt.scatter(train_x, train_y)
d2l.plt.plot(test_x, test_y)
d2l.plt.xlabel("x", fontsize=20)
d2l.plt.ylabel("Observations y", fontsize=20)
d2l.plt.show()
```

图中圆圈是带噪声的观测，蓝色曲线是我们想要寻找的无噪声函数。

现在，让我们为无噪声隐函数指定一个 GP 先验，$f(x)\sim \mathcal{GP}(m,k)$。我们使用均值函数 $m(x) = 0$，以及 RBF 协方差函数（核）
$$k(x_i,x_j) = a^2\exp\left(-\frac{1}{2\ell^2}||x-x'||^2\right).$$

```{.python .input #gp-inference-worked-example-from-scratch-2}
mean = np.zeros(test_x.shape[0])
cov = d2l.rbfkernel(test_x, test_x, ls=0.2)
```

我们从长度尺度 0.2 开始。在拟合数据之前，重要的是先考虑我们指定的先验是否合理。让我们把这个先验的一些样本函数可视化，同时画出 95\% 可信集（我们相信真实函数有 95\% 的概率位于这个区域内）。

```{.python .input #gp-inference-worked-example-from-scratch-3}
prior_samples = np.random.multivariate_normal(mean=mean, cov=cov, size=5)
d2l.plt.plot(test_x, prior_samples.T, color='black', alpha=0.5)
d2l.plt.plot(test_x, mean, linewidth=2.)
d2l.plt.fill_between(test_x, mean - 2 * np.sqrt(np.diag(cov)),
                 mean + 2 * np.sqrt(np.diag(cov)), alpha=0.25)
d2l.plt.show()
```

这些样本看起来合理吗？这些函数的宏观性质与我们试图建模的数据类型一致吗？

现在我们来构造在任意测试点 $x_*$ 处的后验预测分布的均值和方差。

$$
\bar{f}_{*} = K(x, x_*)^T (K(x, x) + \sigma^2 I)^{-1}y
$$

$$
V(f_{*}) = K(x_*, x_*) - K(x, x_*)^T (K(x, x) + \sigma^2 I)^{-1}K(x, x_*)
$$

在做预测之前，我们应当先学习核超参数 $\theta$ 和噪声方差 $\sigma^2$。为此，我们将关于这些参数最大化边际似然。

$$
\log p(y | X) = \log \int p(y | f, X)p(f | X)df
$$
$$
\log p(y | X) = -\frac{1}{2}y^T(K(x, x) + \sigma^2 I)^{-1}y - \frac{1}{2}\log |K(x, x) + \sigma^2 I| - \frac{n}{2}\log 2\pi
$$


也许我们之前的先验函数变化得太快了。让我们猜测长度尺度为 0.4，同时猜测噪声标准差为 0.75。这些只是超参数的初始值——我们将从边际似然中学习这些参数。

```{.python .input #gp-inference-worked-example-from-scratch-4}
ell_est = 0.4
post_sig_est = 0.5

def neg_MLL(pars):
    K = d2l.rbfkernel(train_x, train_x, ls=pars[0])
    # Solve (K + sigma^2 I) z = y rather than inverting the matrix; this is
    # numerically more stable and a bit cheaper.
    A = K + pars[1] ** 2 * np.eye(train_x.shape[0])
    alpha = np.linalg.solve(A, train_y)
    kernel_term = -0.5 * train_y @ alpha
    sign, logabsdet = np.linalg.slogdet(A)
    logdet = -0.5 * logabsdet
    const = -train_x.shape[0] / 2. * np.log(2 * np.pi)

    return -(kernel_term + logdet + const)


learned_hypers = optimize.minimize(neg_MLL, x0=np.array([ell_est,post_sig_est]), 
                                   bounds=((0.01, 10.), (0.01, 10.)))
ell = learned_hypers.x[0]
post_sig_est = learned_hypers.x[1]
```

在这个例子中，我们学到长度尺度为 0.325，噪声标准差为 0.275。注意，学到的噪声相当接近真实噪声（0.25），这有助于表明我们的 GP 对这个问题是设定恰当的。

一般而言，仔细考虑核的选择并初始化超参数至关重要。虽然边际似然优化对初始化相对稳健，但它并非对糟糕的初始化免疫。试着用不同的初始化运行上面的脚本，看看你会得到什么结果。

现在，让我们用这些学到的超参数来做预测。

```{.python .input #gp-inference-worked-example-from-scratch-5}
K_x_xstar = d2l.rbfkernel(train_x, test_x, ls=ell)
K_x_x = d2l.rbfkernel(train_x, train_x, ls=ell)
K_xstar_xstar = d2l.rbfkernel(test_x, test_x, ls=ell)

# Solve against (K_x_x + sigma^2 I) once rather than inverting the matrix:
# `np.linalg.solve` is numerically more stable and a bit cheaper.
A = K_x_x + post_sig_est ** 2 * np.eye(train_x.shape[0])
post_mean = K_x_xstar.T @ np.linalg.solve(A, train_y)
post_cov = K_xstar_xstar - K_x_xstar.T @ np.linalg.solve(A, K_x_xstar)

lw_bd = post_mean - 2 * np.sqrt(np.diag(post_cov))
up_bd = post_mean + 2 * np.sqrt(np.diag(post_cov))

d2l.plt.scatter(train_x, train_y)
d2l.plt.plot(test_x, test_y, linewidth=2.)
d2l.plt.plot(test_x, post_mean, linewidth=2.)
d2l.plt.fill_between(test_x, lw_bd, up_bd, alpha=0.25)
d2l.plt.legend(['Observed Data', 'True Function', 'Predictive Mean', '95% Set on True Func'])
d2l.plt.show()
```

我们看到橙色的后验均值几乎完美地匹配了真实的无噪声函数！注意，我们展示的 95\% 可信集是针对隐_无噪声_（真实）函数的，而不是针对数据点的。我们看到这个可信集完全包含了真实函数，并且看起来既不显得过宽也不过窄。我们既不希望也不预期它包含数据点。如果我们想要一个针对观测的可信集，应该计算

```{.python .input #gp-inference-worked-example-from-scratch-6}
lw_bd_observed = post_mean - 2 * np.sqrt(np.diag(post_cov) + post_sig_est ** 2)
up_bd_observed = post_mean + 2 * np.sqrt(np.diag(post_cov) + post_sig_est ** 2)
```

不确定性有两种来源：_认知_（epistemic）不确定性，表示_可约减_的不确定性；以及_偶然_（aleatoric）或称_不可约减_的不确定性。这里的_认知_不确定性表示关于无噪声函数真实值的不确定性。随着我们远离数据点，这种不确定性应当增大，因为在远离数据的地方，与我们的数据相容的函数值更加多样。随着我们观测到越来越多的数据，我们对真实函数的信念变得更加自信，认知不确定性随之消失。这里的_偶然_不确定性就是观测噪声，因为数据是带着这种噪声交给我们的，它无法被约减。

数据中的_认知_不确定性由隐无噪声函数的方差 `np.diag(post_cov)` 刻画。_偶然_不确定性由噪声方差 `post_sig_est**2` 刻画。

遗憾的是，人们常常在表示不确定性时不够严谨：许多论文展示的误差棒完全没有定义，看不清楚可视化的是认知不确定性还是偶然不确定性，或两者兼有；还混淆了噪声方差与噪声标准差、标准差与标准误、置信区间与可信集等等。如果不讲清楚不确定性代表什么，它基本上就没有意义。

本着密切关注不确定性含义的精神，有一点至关重要：我们取的是无噪声函数方差估计的_两倍__平方根_。由于我们的预测分布是高斯的，这个量使我们能够构成一个 95\% 可信集，表示我们关于最有可能以 95\% 的概率包含真值函数的区间的信念。噪声_方差_处在完全不同的量级上，可解释性差得多。

最后，让我们来看 20 个后验样本。这些样本告诉我们，在事后看来，我们认为哪些类型的函数可能拟合我们的数据。

```{.python .input #gp-inference-worked-example-from-scratch-7}
post_samples = np.random.multivariate_normal(post_mean, post_cov, size=20)
d2l.plt.scatter(train_x, train_y)
d2l.plt.plot(test_x, test_y, linewidth=2.)
d2l.plt.plot(test_x, post_mean, linewidth=2.)
d2l.plt.plot(test_x, post_samples.T, color='gray', alpha=0.25)
d2l.plt.fill_between(test_x, lw_bd, up_bd, alpha=0.25)
d2l.plt.legend(['Observed Data', 'True Function', 'Predictive Mean', 'Posterior Samples'])
d2l.plt.show()
```

在基本的回归应用中，最常见的做法是使用后验预测均值和标准差分别作为点预测和不确定性度量。在更高级的应用中，例如带蒙特卡洛采集函数的贝叶斯优化，或用于基于模型的强化学习的高斯过程，通常需要采后验样本。不过，即使在基本应用中并非严格必需，这些样本也能让我们对自己对数据的拟合有更多直觉，并且常常值得放进可视化中。

## 用 GPyTorch 让事情变简单

正如我们所见，完全从零实现基本的高斯过程回归其实相当容易。然而，一旦我们想探索各种核的选择、考虑近似推断（即使是分类也需要它）、把 GP 与神经网络结合，或者数据集超过大约 10000 个点，从零开始的实现就会变得笨重而麻烦。一些最有效的可扩展 GP 推断方法，例如 SKI（也称为 KISS-GP），可能需要数百行代码来实现高级的数值线性代数例程。

在这些情形下，_GPyTorch_ 库会让我们的生活轻松许多。我们将在之后关于高斯过程数值方法与高级方法的 notebook 中更详细地讨论 GPyTorch。GPyTorch 库包含[许多示例](https://github.com/cornellius-gp/gpytorch/tree/master/examples)。为了感受一下这个库，我们将过一遍[简单回归示例](https://github.com/cornellius-gp/gpytorch/blob/master/examples/01_Exact_GPs/Simple_GP_Regression.ipynb)，展示如何把它改编成用 GPyTorch 复现上面的结果。乍看之下，为了复现上面的基本回归似乎要写很多代码，从某种意义上说确实如此。但我们只需改动下面代码中的几行，就能立即使用各种核、可扩展的推断技术和近似推断，而不必编写可能上千行的新代码。

```{.python .input #gp-inference-making-life-easy-with-gpytorch-1}
# First let's convert our data into tensors for use with PyTorch
train_x = torch.from_numpy(np.asarray(train_x)).float()
train_y = torch.from_numpy(np.asarray(train_y)).float()
test_y = torch.from_numpy(np.asarray(test_y)).float()

# We are using exact GP inference with a zero mean and RBF kernel
class ExactGPModel(gpytorch.models.ExactGP):
    def __init__(self, train_x, train_y, likelihood):
        super(ExactGPModel, self).__init__(train_x, train_y, likelihood)
        self.mean_module = gpytorch.means.ZeroMean()
        self.covar_module = gpytorch.kernels.ScaleKernel(
            gpytorch.kernels.RBFKernel())
    
    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)
```

这个代码块把数据转换成 GPyTorch 需要的格式，并指定我们使用精确推断，以及我们想要使用的均值函数（零均值）和核函数（RBF）。我们可以非常容易地换成任何其他核，例如调用 `gpytorch.kernels.MaternKernel()` 或 `gpytorch.kernels.SpectralMixtureKernel()`。到目前为止，我们只讨论了精确推断，即不做任何近似就能推断出预测分布的情形。对于高斯过程，只有当似然是高斯的时候才能进行精确推断；更具体地说，当我们假设观测由一个用高斯过程表示的无噪声函数加上高斯噪声生成时。在之后的 notebook 中，我们会考虑其他情形，例如无法做这些假设的分类。

```{.python .input #gp-inference-making-life-easy-with-gpytorch-2}
# Initialize Gaussian likelihood
likelihood = gpytorch.likelihoods.GaussianLikelihood()
model = ExactGPModel(train_x, train_y, likelihood)
training_iter = 50
# Find optimal model hyperparameters
model.train()
likelihood.train()
# Use the adam optimizer, includes GaussianLikelihood parameters
optimizer = torch.optim.Adam(model.parameters(), lr=0.1)  
# Set our loss as the negative log GP marginal likelihood
mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)
```

这里我们显式指定了要使用的似然（高斯）、用于训练核超参数的目标（这里是边际似然），以及优化该目标要用的方法（这里是 Adam）。需要指出，虽然我们使用的是 Adam 这个"随机"优化器，但在这里它是全批量的 Adam。因为边际似然不会在数据实例上分解，我们无法使用在数据"小批量"上运行的优化器并保证收敛。GPyTorch 也支持其他优化器，例如 L-BFGS。与标准深度学习不同，把边际似然优化好与良好的泛化强相关，这常常使我们倾向于使用 L-BFGS 这类强大的优化器，前提是它们的开销可以承受。

```{.python .input #gp-inference-making-life-easy-with-gpytorch-3}
for i in range(training_iter):
    # Zero gradients from previous iteration
    optimizer.zero_grad()
    # Output from model
    output = model(train_x)
    # Calc loss and backprop gradients
    loss = -mll(output, train_y)
    loss.backward()
    if i % 10 == 0:
        print(f'Iter {i+1:d}/{training_iter:d} - Loss: {loss.item():.3f} '
              f'squared lengthscale: '
              f'{model.covar_module.base_kernel.lengthscale.item():.3f} '
              f'noise variance: {model.likelihood.noise.item():.3f}')
    optimizer.step()
```

这里我们真正运行优化流程，每隔 10 次迭代输出一次损失的值。

```{.python .input #gp-inference-making-life-easy-with-gpytorch-4}
# Get into evaluation (predictive posterior) mode
test_x = torch.from_numpy(np.asarray(test_x)).float()
model.eval()
likelihood.eval()
observed_pred = likelihood(model(test_x)) 
```

上面的代码块使我们能够在测试输入上做出预测。

```{.python .input #gp-inference-making-life-easy-with-gpytorch-5}
with torch.no_grad():
    # Initialize plot
    f, ax = d2l.plt.subplots(1, 1, figsize=(4, 3))
    # Get upper and lower bounds for 95\% credible set (in this case, in
    # observation space)
    lower, upper = observed_pred.confidence_region()
    ax.scatter(train_x.numpy(), train_y.numpy())
    ax.plot(test_x.numpy(), test_y.numpy(), linewidth=2.)
    ax.plot(test_x.numpy(), observed_pred.mean.numpy(), linewidth=2.)
    ax.fill_between(test_x.numpy(), lower.numpy(), upper.numpy(), alpha=0.25)
    ax.set_ylim([-1.5, 1.5])
    ax.legend(['Observed Data', 'True Function', 'Predictive Mean', '95% Credible Set'])
```

最后，我们绘制拟合结果。

我们看到两者得到的拟合几乎完全相同。几点说明：GPyTorch 处理的是_平方_长度尺度和_平方_观测噪声。例如，我们在从零实现的代码中学到的噪声标准差约为 0.275。GPyTorch 找到的噪声方差是 $0.078 \approx 0.279^2$。在 GPyTorch 的图中，我们还展示了_观测空间_而非隐函数空间中的可信集，以表明它确实覆盖了观测到的数据点。

## 小结

我们可以把高斯过程先验与数据结合形成后验，并用它来做预测。我们还可以构造边际似然，它对自动学习核超参数很有用，这些超参数控制着诸如高斯过程变化速率之类的性质。为回归构造后验和学习核超参数的机制都很简单，只需大约十几行代码。对于任何想快速"上手"高斯过程的读者，本 notebook 都是一个很好的参考。我们还介绍了 GPyTorch 库。虽然用于基本回归的 GPyTorch 代码相对较长，但只要稍作修改，它就能用于其他核函数，或者我们将在之后的 notebook 中讨论的更高级的功能，例如可扩展推断，或用于分类的非高斯似然。


## 练习

1. 我们强调了_学习_核超参数的重要性，以及超参数和核对高斯过程泛化性质的影响。试着跳过学习超参数这一步，改为猜测各种长度尺度和噪声方差，并检验它们对预测的影响。使用很大的长度尺度会发生什么？很小的长度尺度呢？很大的噪声方差？很小的噪声方差呢？
2. 我们说过边际似然不是一个凸目标，但长度尺度和噪声方差这类超参数可以在 GP 回归中得到可靠估计。这通常成立——事实上，在长度尺度超参数的学习上，边际似然_远_优于空间统计学中的传统方法，后者需要拟合经验自相关函数（"协方差图"，covariogram）。可以说，在可扩展推断方面的近期工作之前，机器学习对高斯过程研究最大的贡献就是引入了用于超参数学习的边际似然。

   *不过*，即便是这些参数的不同配对，也会对许多数据集给出可解释但不同的合理解释，从而导致目标函数的局部最优。如果我们使用很大的长度尺度，就等于假设真实的潜在函数变化缓慢。如果观测数据_确实_变化显著，那么要让很大的长度尺度说得通，唯一的办法就是同时有很大的噪声方差。反过来，如果使用很小的长度尺度，我们的拟合将对数据中的变化非常敏感，几乎没有留下用噪声（偶然不确定性）解释变化的空间。

   试试看你是否能找到这些局部最优：分别用"很大的长度尺度配大噪声"和"很小的长度尺度配小噪声"做初始化。你会收敛到不同的解吗？

3. 我们说过，贝叶斯方法的一个根本优势在于自然地表示_认知_不确定性。在上面的例子中，我们还不能完全看到认知不确定性的作用。试着改用 `test_x = np.linspace(0, 10, 1000)` 来做预测。当你的预测超出数据范围时，95\% 可信集会发生什么？在那个区间内它覆盖了真实函数吗？如果你在那个区域只可视化偶然不确定性，又会发生什么？

4. 试着运行上面的例子，但改用 10000、20000 和 40000 个训练点，并测量运行时间。训练时间如何随规模缩放？或者，运行时间如何随测试点数量缩放？对预测均值和预测方差来说是否不同？请既通过从理论上推导训练和测试的时间复杂度，也通过用不同点数运行上面的代码来回答这个问题。

5. 试着用不同的协方差函数运行 GPyTorch 示例，例如 Matern 核。结果有什么变化？GPyTorch 库中的谱混合（spectral mixture）核呢？是否有些核比其他核更容易用边际似然训练？对于长程预测与短程预测，是否有些核更有价值？

6. 在我们的 GPyTorch 示例中，我们画的是包含观测噪声的预测分布，而在"从零开始"的例子中，我们只包含了认知不确定性。重做 GPyTorch 示例，但这次只画认知不确定性，并与从零实现的结果比较。现在的预测分布看起来一样吗？（应该一样。）

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/12117)
:end_tab:

<!-- slides -->

::: {.slide title="GP 回归推断"}
GP 回归有闭式后验。给定训练数据 $(\mathbf{X}, \mathbf{y})$
和噪声 $\sigma_n^2$，在新测试点 $\mathbf{x}_*$ 处的后验
是高斯的，其均值与方差为：

$$\mu(\mathbf{x}_*) = \mathbf{k}_*^\top (\mathbf{K} + \sigma_n^2 \mathbf{I})^{-1} \mathbf{y},$$
$$\sigma^2(\mathbf{x}_*) = k(\mathbf{x}_*, \mathbf{x}_*) - \mathbf{k}_*^\top (\mathbf{K} + \sigma_n^2 \mathbf{I})^{-1} \mathbf{k}_*.$$

均值 = 最优线性无偏估计。方差 = 校准的
不确定性。两者都是多元高斯条件化的直接推论。

超参数（长度尺度、噪声、信号方差）
通过最大化**对数边际似然**来学习——闭式形式的
贝叶斯奥卡姆剃刀。
:::

::: {.slide title="后验方程"}
@gp-inference-posterior-inference-for-regression
:::

::: {.slide title="从零实现的准备" except="pytorch"}
构建训练与测试输入，选择一个核，并准备好
GP 后验要用的协方差矩阵：

@gp-inference-worked-example-from-scratch-1
:::

::: {.slide title="从零实现的准备" only="pytorch"}
构建训练与测试输入，选择一个核，并准备好
GP 后验要用的协方差矩阵：

::: {.cols .vc}
::: {.col}
@-gp-inference-worked-example-from-scratch-1
:::

::: {.col .fig}
@!gp-inference-worked-example-from-scratch-1
:::
:::
:::

::: {.slide title="后验均值与方差"}
预测均值和协方差是高斯条件化公式。当把这个
实现扩展到玩具示例之外时，请用线性求解而非
显式矩阵求逆：

@gp-inference-worked-example-from-scratch-2
:::

::: {.slide title="学习核超参数"}
最大化对数边际似然来拟合长度尺度、信号
方差和观测噪声。输出应朝向平滑的拟合，
同时不把噪声压到零：

@gp-inference-worked-example-from-scratch-3
:::

::: {.slide title="预测可视化"}
均值预测 + 2σ 阴影带——不确定性在训练点之间
以及数据边缘处增大：

@gp-inference-worked-example-from-scratch-4
:::

::: {.slide title="潜函数的不确定性" except="pytorch"}
下方的阴影区域是**无噪声潜函数**的可信集，
而不是未来带噪声观测的可信集。它应当包含
真实函数，但不应指望它包含每一个数据点：

@gp-inference-worked-example-from-scratch-5
:::

::: {.slide title="潜函数的不确定性" only="pytorch"}
右侧的阴影区域是**无噪声潜函数**的可信集，
而不是未来带噪声观测的可信集。它应当包含
真实函数，但不应指望它包含每一个数据点：

::: {.cols .vc}
::: {.col}
@-gp-inference-worked-example-from-scratch-5
:::

::: {.col .fig}
@!gp-inference-worked-example-from-scratch-5
:::
:::
:::

::: {.slide title="两类不确定性" except="pytorch"}
对于带噪声的观测，不确定性有两个组成部分：

- **认知**（epistemic）：关于潜函数的可约减不确定性，
  由 `diag(post_cov)` 刻画。
- **偶然**（aleatoric）：不可约减的观测噪声，由
  `post_sig_est**2` 刻画。

@gp-inference-worked-example-from-scratch-6

. . .

@gp-inference-worked-example-from-scratch-7
:::

::: {.slide title="两类不确定性" only="pytorch"}
对于带噪声的观测，不确定性有两个组成部分：

- **认知**（epistemic）：关于潜函数的可约减不确定性，
  由 `diag(post_cov)` 刻画。
- **偶然**（aleatoric）：不可约减的观测噪声，由
  `post_sig_est**2` 刻画。

@gp-inference-worked-example-from-scratch-6
:::

::: {.slide title="两类不确定性（续）" only="pytorch"}
绘制后验均值、后验样本和两条带：

::: {.cols .vc}
::: {.col}
@-gp-inference-worked-example-from-scratch-7
:::

::: {.col .fig}
@!gp-inference-worked-example-from-scratch-7
:::
:::
:::

::: {.slide title="用 GPyTorch 的生产级 GP"}
同一个模型，改用库实现。它处理了批量
推断、GPU 以及更大的 GP 模型所依赖的
线性代数抽象：

@gp-inference-making-life-easy-with-gpytorch-1
:::

::: {.slide title="GPyTorch 训练目标"}
高斯似然贡献了噪声参数；负边际对数似然
就是核超参数的训练损失：

@gp-inference-making-life-easy-with-gpytorch-2
:::

::: {.slide title="优化 GP 超参数"}
随着边际似然改善，长度尺度和噪声逐渐稳定；这是全批量而非小批量 SGD：

@gp-inference-making-life-easy-with-gpytorch-3
:::

::: {.slide title="立方复杂度从何而来"}
精确 GP 回归需要矩阵
$\mathbf{K}+\sigma_n^2\mathbf{I}$。

- 训练对数边际似然需要一次 Cholesky 分解：
  $O(n^3)$ 时间和 $O(n^2)$ 内存。
- 预测均值需要三角求解；预测方差
  通常比均值更昂贵。
- 瓶颈是线性代数，而不是计算核。

可扩展的 GP 改变的是代数结构：诱导点、结构化
核/KISS-GP、共轭梯度和变分目标。
它们的复杂度取决于诱导点数量、网格结构、
求解器容差等假设；并非一般性地关于 $n$ 线性。
:::

::: {.slide title="GPyTorch（续）" except="pytorch"}
切换到评估模式以计算预测后验，然后在
观测空间中绘制均值和 95% 可信集：

@gp-inference-making-life-easy-with-gpytorch-4

. . .

@gp-inference-making-life-easy-with-gpytorch-5
:::

::: {.slide title="GPyTorch（续）" only="pytorch"}
切换到评估模式以计算预测后验，然后在
观测空间中绘制均值和 95% 可信集：

@gp-inference-making-life-easy-with-gpytorch-4
:::

::: {.slide title="GPyTorch（续）：预测后验" only="pytorch"}
得到的预测均值和 95% 可信集：

::: {.cols .vc}
::: {.col}
@-gp-inference-making-life-easy-with-gpytorch-5
:::

::: {.col .fig}
@!gp-inference-making-life-easy-with-gpytorch-5
:::
:::
:::

::: {.slide title="小结"}
- GP 回归后验是闭式高斯；均值 +
  方差由共轭更新直接给出。
- 超参数通过最大化对数边际似然来拟合——
  自动的容量控制。
- 精确训练的开销来自 Cholesky 分解的立方复杂度；
  可扩展的近似以精确性换取结构化或
  迭代式的线性代数。
- 贝叶斯优化、主动学习和
  不确定性感知回归的主力工具。
:::



