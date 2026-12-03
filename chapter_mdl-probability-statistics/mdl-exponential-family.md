# The Exponential Family
:label:`sec_mdl-exponential-family`

线性回归、逻辑斯谛回归和 softmax 回归各自最小化不同的损失函数。然而，当我们对这些损失关于模型权重求导时，三者给出的训练规则完全相同：输入乘以预测与观测之差。当三个看似独立的推导汇聚到同一个公式时，其下通常藏着同一个结构。:numref:`sec_mdl-distributions` 中的分布目录里，每个分布的均值和方差似乎都需要自己巧妙的代数技巧，这也指向了同样的怀疑。

考虑贯穿本章的那枚硬币，它在 13 次投掷中正面朝上了 9 次。对其偏差的自然估计是 $9/13\approx0.69$。如果我们只用一个偏置项对这些同样的 13 次投掷拟合逻辑斯谛回归模型，它会通过一条间接的路径得到 $9/13$：其最后一层计算出对数几率（log-odds）$\log(9/4)\approx0.81$，再用 sigmoid 把这个数映射回 $9/13$。为什么要绕道对数几率，而不直接处理概率呢？

一个想法可以同时解释这两个谜题。目录中几乎每个分布都可以写成同一个规范形式，其中参数只通过少数几个数据统计量的线性组合的指数进入。具有这种结构的分布构成*指数族*（exponential family），而对硬币来说，位于指数中的参数恰恰就是对数几率。值得注意的是，四条核心性质仅由这个形式便可推出：均值和方差就是单个函数的前两阶导数；最大似然变成一个凸优化问题，其梯度永远是预测减观测；当我们对类别标签建模时 softmax 自动浮现；而同形式的先验通过累加计数来更新。

对深度学习而言，第二条性质是核心结果，第一条则是证明它的工具（:numref:`subsec_mdl-moment-matching` 与 :numref:`subsec_mdl-glm`）。它们合起来告诉我们：面对一种新的标签类型（比如计数）应当搭配哪个损失函数，以及最大似然拟合何时根本没有有限解——硬币每次投掷都是正面时就是如此。本节有两部分可以在初读时跳过：最大熵推导（:numref:`subsec_mdl-max-entropy-derivation`），它解释指数形式从何而来；以及从带噪声的选择和统计物理出发对 softmax 的替代推导。

```{.python .input #mdl-exponential-family-the-exponential-family}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #mdl-exponential-family-the-exponential-family}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #mdl-exponential-family-the-exponential-family}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #mdl-exponential-family-the-exponential-family}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #mdl-exponential-family-the-exponential-family-1}
#@tab mxnet
from mxnet import nd
```

## 一个形式涵盖众多分布

让我们从目录中最简单的分布——单次硬币投掷——开始，不断改写它，直到对数几率独自现身。这一小步代数运算将向我们展示一般形式必须长什么样。

### 指数形式下的伯努利分布

偏差为 $p$ 的硬币以概率 $p$ 正面朝上（$x=1$），以概率 $1-p$ 反面朝上（$x=0$）。在上一节中我们把两种情形写进了一个表达式 $p^x(1-p)^{1-x}$。为了看清结果 $x$ 与参数 $p$ 如何相互作用，取对数并把含 $x$ 的项归组：

$$
\log P(X=x) = x\log p + (1-x)\log(1-p) = x\log\frac{p}{1-p} + \log(1-p).
$$

注意两个角色分离得多么干净：结果只通过 $x$ 乘以对数几率 $\log\frac{p}{1-p}$ 进入，而第二项只依赖于 $p$。让我们给对数几率起个名字，$\eta=\log\frac{p}{1-p}$，并把第二项用 $\eta$ 改写。解出 $p$ 得 $p=e^\eta/(1+e^\eta)$，于是 $1-p=1/(1+e^\eta)$，$\log(1-p)=-\log(1+e^\eta)$。两边取指数得

$$
P(X=x) = \exp\bigl(x\eta - \log(1+e^\eta)\bigr), \qquad x\in\{0,1\}.
$$

硬币的概率现在是 $x$ 的线性函数的指数，减去一个完全不依赖于 $x$ 的项。这第二项就是归一化因子：两个未归一化的权重分别是 $e^{0}=1$ 和 $e^\eta$，它们相加得 $1+e^\eta$。

这个表达式中的三个要素将贯穿本节反复出现。*统计量*（statistic）$T(x)=x$ 是结果中起作用的部分。*自然参数*（natural parameter）$\eta$ 与它相乘；对伯努利分布而言，它就是对数几率，也称为 *logit*。最后，*对数配分函数*（log-partition function）$A(\eta)=\log(1+e^\eta)$ 是归一化常数的对数，你可能认出这个函数就是 *softplus*。把前面的代入反着读回去，

$$
p = \frac{e^\eta}{1+e^\eta} = \operatorname{sigmoid}(\eta),
\qquad \operatorname{sigmoid}(\eta)=\frac{1}{1+e^{-\eta}}.
$$

逻辑斯谛回归中的 sigmoid 因此不过是把硬币的自然参数映射回其均值的手段。它不是任何人发明的，而是自然产生的。

对于贯穿本节的硬币例子，经验偏差 $9/13$ 对应自然参数

$$
\hat\eta = \log\frac{9/13}{4/13} = \log\frac94 \approx 0.811,
$$

而 sigmoid 又立即把它映射回去：
$\operatorname{sigmoid}(\log\frac94)=\frac{9/4}{1+9/4}=\frac{9}{13}$。
稍后我们会看到为什么 $\hat\eta$ 是对数几率的极大似然值，以及损失在 $\hat\eta$ 附近的曲率如何告诉我们这一估计有多不确定。

### 定义与成员

我们对伯努利的改写有三个活动部件：数据的一个统计量、与它相乘的参数，以及一个归一化因子。同时推广到多个统计量，并允许每个结果带一个固定的、无参数的权重，就得到一个囊括目录中大多数分布的单一模板。

如果一个分布族的概率质量函数或密度函数可以写成

$$
p(\mathbf x\mid\boldsymbol\eta) = h(\mathbf x)\,\exp\bigl(\boldsymbol\eta^\top T(\mathbf x) - A(\boldsymbol\eta)\bigr).
$$
:eqlabel:`eq_mdl-exp_family`

那么它就是一个*指数族*（exponential family）。

在这种形式中，数据与参数只通过内积 $\boldsymbol\eta^\top T(\mathbf x)$ 相互作用。*基础测度*（base measure）$h(\mathbf x)\ge0$ 给每个结果赋予一个独立于参数的固定权重，而 $h>0$ 的区域定义了分布的支撑集。*自然参数* $\boldsymbol\eta\in\mathbb R^d$ 是可调节的参数，*充分统计量*（sufficient statistics）$T(\mathbf x)\in\mathbb R^d$ 是它们所乘的数据特征。*对数配分函数*是归一化常数的对数，

$$
A(\boldsymbol\eta) = \log\int h(\mathbf x)\,\exp\bigl(\boldsymbol\eta^\top T(\mathbf x)\bigr)\,d\mathbf x,
$$
:eqlabel:`eq_mdl-log_partition`

对连续密度是积分，对离散的 $\mathbf x$ 是求和。直白地说，$A$ 就是使 :eqref:`eq_mdl-exp_family` 积分或求和为 $1$ 的那个常数，而有效的自然参数正是使 $A(\boldsymbol\eta)$ 有限的那些。伯努利分布是 $h(x)=1$、$T(x)=x$、$A(\eta)=\log(1+e^\eta)$ 的特例。

为什么特征 $T(\mathbf x)$ 被称为*充分*的？因为它们包含了数据能告诉我们的关于 $\boldsymbol\eta$ 的一切。对 $n$ 个独立观测，联合似然分解为

$$
\prod_{i=1}^n p(\mathbf x_i\mid\boldsymbol\eta)
= \Bigl(\prod_{i=1}^n h(\mathbf x_i)\Bigr)
\exp\Bigl(\boldsymbol\eta^\top\sum_{i=1}^n T(\mathbf x_i) - nA(\boldsymbol\eta)\Bigr).
$$

参数只通过和 $\sum_i T(\mathbf x_i)$ 与数据接触。任何两个共享同一和的数据集，其似然只相差一个与 $\boldsymbol\eta$ 无关的常数因子，因此给出相同的参数估计。对硬币而言，这个和就是正面朝上的总次数。13 次投掷的任何一种排列在每一偏差下的概率都相同，所以一旦知道有 9 次正面，它们出现的顺序就不再提供关于硬币的任何额外信息。

把各部分与 :eqref:`eq_mdl-exp_family` 对照，很快就能识别出这个族的其他成员。对速率为 $\lambda$ 的泊松分布，$k$ 个事件发生的概率是
$\frac{\lambda^k e^{-\lambda}}{k!}=\frac{1}{k!}\exp(k\log\lambda-\lambda)$，
于是可读出 $h(k)=1/k!$、$T(k)=k$、$\eta=\log\lambda$、$A(\eta)=e^\eta=\lambda$。均值和方差都未知的 Gaussian 需要两个统计量。展开其指数中的平方并收集 $x$ 与 $x^2$ 的项，得

$$
\frac{1}{\sqrt{2\pi}}\exp\Bigl(\underbrace{\tfrac{\mu}{\sigma^2}}_{\eta_1}\,x
+ \underbrace{\bigl(-\tfrac{1}{2\sigma^2}\bigr)}_{\eta_2}\,x^2
- \underbrace{\bigl(\tfrac{\mu^2}{2\sigma^2}+\log\sigma\bigr)}_{A(\boldsymbol\eta)}\Bigr),
$$

所以 $T(x)=(x,x^2)^\top$，$h(x)=1/\sqrt{2\pi}$。注意第二个自然参数必须严格为负：当 $\eta_2<0$ 时，因子 $e^{\eta_2 x^2}$ 提供了 Gaussian 的快速尾部衰减；而当 $\eta_2\ge0$ 时，$A$ 的归一化积分发散。
:numref:`tab_mdl-exp-family-members` 汇集了这些以及另外几个常见成员。

:指数族的成员。每行中的概率或密度为 $h(\mathbf x)\exp(\boldsymbol\eta^\top T(\mathbf x)-A(\boldsymbol\eta))$；二项分布要求试验次数 $n$ 固定，拉普拉斯分布要求位置参数 $\mu$ 固定。
:label:`tab_mdl-exp-family-members`

| 分布 | $h(\mathbf x)$ | $T(\mathbf x)$ | $\boldsymbol\eta$ | $A(\boldsymbol\eta)$ |
|:--|:--|:--|:--|:--|
| Bernoulli($p$) | $1$ | $x$ | $\log\frac{p}{1-p}$ | $\log(1+e^\eta)$ |
| Binomial($n,p$) | $\binom nx$ | $x$ | $\log\frac{p}{1-p}$ | $n\log(1+e^\eta)$ |
| Poisson($\lambda$) | $1/k!$ | $k$ | $\log\lambda$ | $e^\eta$ |
| Categorical，独热 $\mathbf y$ | $1$ | $\mathbf y$ | logits $\mathbf z$ | $\log\sum_k e^{z_k}$ |
| Exponential($\lambda$) | $x\ge0$ 时为 $1$ | $x$ | $-\lambda$ | $-\log(-\eta)$ |
| $\mathcal N(\mu,\sigma^2)$ | $1/\sqrt{2\pi}$ | $(x,x^2)$ | $\bigl(\frac{\mu}{\sigma^2},-\frac{1}{2\sigma^2}\bigr)$ | $-\frac{\eta_1^2}{4\eta_2}-\frac12\log(-2\eta_2)$ |
| Laplace($\mu,b$) | $1$ | $\lvert x-\mu\rvert$ | $-1/b$ | $\log(-2/\eta)$ |

分类分布这一行通过 logits 表达类别概率，从而引出 softmax，其起源我们将在
:numref:`subsec_mdl-softmax-origins` 中探究。还有两个成员生活在更高维中：多元 Gaussian，其充分统计量为 $\mathbf x$ 和 $\mathbf x\mathbf x^\top$，自然参数为
$\boldsymbol\Sigma^{-1}\boldsymbol\mu$ 和 $-\frac12\boldsymbol\Sigma^{-1}$；以及抽取次数固定的多项分布。请记住，$h$、$\boldsymbol\eta$、$T$ 的划分并不唯一。稍后会变得重要的那处冗余就藏在分类分布这一行里：因为独热向量的 $K$ 个分量之和恒为 $1$，$K$ 个 logit 中有一个是冗余的
（:numref:`subsec_mdl-moment-matching`）。

### 族外分布

并非每个分布都能装进 :eqref:`eq_mdl-exp_family`，两个经典的反例因截然不同且富有启发性的原因而失败。

首先考虑均匀分布 $U(0,\theta)$，其密度在 $[0,\theta]$ 上为 $1/\theta$，在其外为 $0$。这里支撑集本身随参数 $\theta$ 移动。相比之下，每个指数族都有固定的支撑集，即 $h>0$ 的集合，因为指数因子永不为零。移动的支撑集从根本上改变了估计问题。假设我们观测到三个样本：$0.1$、$0.2$、$0.9$。似然在 $\theta\ge0.9$ 时为 $\theta^{-3}$，在 $\theta<0.9$ 时为 $0$（更小的 $\theta$ 不可能生成 $0.9$），所以极大似然估计是样本最大值 $\hat\theta=\max_i x_i=0.9$。

在指数族内部——我们很快会证明——极大似然总是令充分统计量的模型均值等于其样本均值。把这一法则用在这里，会令均值 $\theta/2$ 等于 $\bar x=0.4$，得 $\theta=0.8$，而在这个值下观测到的 $0.9$ 是不可能的。因为均匀分布的似然通过最大值而非和依赖于数据，本节的机制在此不适用。
:numref:`sec_mdl-maximum_likelihood` 中的 Exercise
:exref:`ex_mdl-maximum-likelihood-moving-support` 比较了这两个估计量随样本量增长的表现。

重尾分布出于第二个原因落在族外。*Student-$t$* 分布的产生方式是：取一个精度 $1/\sigma^2$ 本身随机的 Gaussian；对这个精度取平均，就把快速衰减的 $e^{-x^2}$ 尾部换成了多项式尾部（Exercise
:exref:`ex_mdl-distributions-student-t` 推导其密度）。在单位尺度、自由度为 $\nu$ 时，$n$ 个观测的似然是因子 $\bigl(1+(x_i-\mu)^2/\nu\bigr)^{-(\nu+1)/2}$ 的乘积，它无法被压缩进任何固定数目的数据求和中。事实上，Pitman、Koopman 与 Darmois 的一个经典定理指出：在支撑固定的正则族中，只有指数族才拥有固定维数的充分统计量 :cite:`Darmois.1935,Koopman.1936,Pitman.1936`。

一个实际的推论是：负对数似然的凸性——我们将证明它对每个指数族都成立——在族外可能失效。对 Student-$t$ 分布，当数据分成两个相距很远的簇时，关于位置 $\mu$ 的负对数似然会在每个簇附近各自发展出一个局部极小值。

## 最大熵
:label:`subsec_mdl-max-entropy-derivation`

到目前为止，指数形式只是通过改写熟悉的分布而出现。一个更深层的问题是：这个形式最初从何而来。假设关于一个随机量，我们只知道它少数几个统计量的平均值。我们应该选择哪个分布？令人惊叹的是，在这些平均值之外不作任何额外假设的分布，永远是指数族的成员。

### 熵与灌了铅的骰子

要把“在平均值之外不作假设”说精确，我们需要一种度量分布有多分散、多不武断的方法。对有限集合上的分布 $p=(p_1,\dots,p_K)$，*熵*（entropy）定义为

$$
H[p] = -\sum_{k=1}^K p_k\log p_k,
$$

以 nat 为单位，约定 $0\log0=0$。每一项用结果 $k$ 的概率为其惊喜度 $-\log p_k$ 加权，所以熵就是平均惊喜度。一枚均匀的六面骰给每个面同样的惊喜度 $\log6$，熵为 $\log6\approx1.79$ nat。一枚总是掷出六的骰子毫无惊喜，熵为 $0$。在 $K$ 个结果的所有分布中，均匀分布取得最大的熵 $\log K$，这个事实我们稍后证明。

E. T. Jaynes 用一个具体谜题提出了这个问题 :cite:`Jaynes.1957`。假设有人告诉你一枚六面骰的平均点数是 $4.5$ 而非 $3.5$，此外别无他知。$\{1,\dots,6\}$ 上均值等于 $4.5$ 的分布有很多。在 $3$ 上放概率 $1/2$、在 $6$ 上放 $1/2$ 是其中之一，但它公然断言 $1$、$2$、$4$、$5$ 永远不会出现——这一断言在我们得到的信息中毫无依据。它的熵只有 $\log2\approx0.69$。

Jaynes 的*最大熵原理*在所有匹配已知平均值的分布中选择熵最大的那个，即与我们的知识相一致的最不武断的选择。让我们先陈述答案再证明。唯一的最大化子是均匀分布的*指数倾斜*（exponential tilt），

$$
p_k = \frac{e^{\eta k}}{\sum_{j=1}^6 e^{\eta j}}, \qquad k=1,\dots,6,
$$

其中 $\eta$ 经过调节使均值等于 $4.5$。集中在三和六上的分布为了达到这个均值，交出了均匀骰 $1.79$ nat 中的 $\log6-\log2\approx1.10$ nat。在运行下面的代码之前，先猜一猜指数倾斜必须交出多少熵。因为倾斜分布的均值随 $\eta$ 单调增加，简单的二分法就能找到 $\eta$ 的精确值。

```{.python .input #mdl-exponential-family-entropy-and-a-loaded-die}
k = np.arange(1, 7)
def tilt(eta):                                   # p_k proportional to exp(eta k)
    w = np.exp(eta * k)
    return w / w.sum()

lo, hi = -5.0, 5.0
for _ in range(50):                              # bisection: the mean increases with eta
    eta = (lo + hi) / 2
    lo, hi = (eta, hi) if (tilt(eta) * k).sum() < 4.5 else (lo, eta)
p = tilt(eta)
print('eta =', round(eta, 3), ' p =', p.round(3))
print('H =', round(-(p * np.log(p)).sum(), 3), ' log 6 =', round(np.log(6), 3))
```

得到的分布在各个面上呈几何递减：每个面的概率是下一个较低面的 $e^{0.371}\approx1.45$ 倍。它的熵是 $1.61$ nat，与均匀骰相比只交出 $0.18$ nat，而令 $\eta=0$ 就恢复均匀骰。:numref:`fig_mdl-prob-maxent-die` 比较了三个不同要求均值下的指数倾斜。

![平均点数被固定为 $3.5$、$4.5$ 和 $5.5$（黑色三角）的骰子的最大熵分布。每一个都是均匀分布的指数倾斜 $p_k\propto e^{\eta k}$；随着要求的均值升高，倾斜量 $\eta$ 增大，熵 $H$ 下降。](../img/mdl-prob-maxent-die.svg)
:label:`fig_mdl-prob-maxent-die`

注意这个倾斜已经具有指数族形式 :eqref:`eq_mdl-exp_family`，其中 $h\equiv1$ 于六个面，统计量 $T(k)=k$，自然参数 $\eta$。固定统计量的均值并最大化熵，直接把我们带到了该统计量某个倍数的指数。这不是骰子的巧合。

### 最大熵命题

为了陈述一般定理，我们需要对熵做一个小小的推广，因为有些结果空间自带天然的基准权重。对分布 $q$ 与基础测度 $h$，*相对于 $h$ 的熵*是

$$
H_h[q] = -\sum_{\mathbf x} q(\mathbf x)\log\frac{q(\mathbf x)}{h(\mathbf x)}
$$

对离散结果如此，连续密度则把求和换成积分。取 $h\equiv1$ 即恢复上文定义的普通熵。

证明把任何候选分布 $q$ 直接与指数族的成员 $p$ 比较。给定同一空间上的两个分布 $p$ 与 $q$，其中 $p(\mathbf x)>0$ 处处有 $q(\mathbf x)>0$，$q$ 相对于 $p$ 的 *Kullback--Leibler 散度*是
$D_{\textrm{KL}}(q\|p)=\sum q\log(q/p)$，对 $q>0$ 的结果求和，密度情形则用相应的积分 :cite:`Cover.Thomas.1999`。
:numref:`sec_mdl-information_theory` 深入研究熵与这种散度。这里我们只需要一个初等事实，由一条切线即可证明：因为对数是凹函数，对每个 $u>0$ 有 $\log u\le u-1$，且等号仅在 $u=1$ 处取得（:numref:`fig_mdl-prob-gibbs-tangent`）。

![切线界 $\log u\le u-1$。凹的对数函数（蓝色）对每个 $u>0$ 都位于其在 $u=1$ 处的切线（橙色）之下，且仅在该点相切。](../img/mdl-prob-gibbs-tangent.svg)
:label:`fig_mdl-prob-gibbs-tangent`

**引理（Gibbs 不等式）。** *Kullback--Leibler 散度永不为负，*

$$
D_{\textrm{KL}}(q\|p) = \sum_{\mathbf x:\,q(\mathbf x)>0} q(\mathbf x)\log\frac{q(\mathbf x)}{p(\mathbf x)} \ge 0,
$$
:eqlabel:`eq_mdl-exp_family_gibbs`

*且等号成立当且仅当 $q=p$。*

**证明。**取 $u=p(\mathbf x)/q(\mathbf x)$ 应用切线界 $\log u \le u-1$，并对所有 $q(\mathbf x)>0$ 的结果求和：

$$
-D_{\textrm{KL}}(q\|p) = \sum_{q>0} q\log\frac pq \le \sum_{q>0} q\Bigl(\frac pq-1\Bigr) = \sum_{q>0} p - 1 \le 0.
$$

第一个不等式取等要求在 $q>0$ 处 $p=q$。这迫使 $\sum_{q>0}p=1$，即 $p$ 在 $q$ 的支撑之外不再有剩余概率质量，故处处 $p=q$。$\blacksquare$

**命题（最大熵）。***设
$p(\mathbf x)=h(\mathbf x)\exp(\boldsymbol\eta^\top T(\mathbf x)-A(\boldsymbol\eta))$
为指数族的一个成员，并设 $q$ 是任意分布（连续情形下带密度），它在 $h$ 取零处取零，具有有限的统计量均值 $\mathbb{E}_q[T(\mathbf x)]$，并在该均值上与 $p$ 匹配：$\mathbb{E}_q[T(\mathbf x)]=\mathbb{E}_p[T(\mathbf x)]$。则
$H_h[q]\le H_h[p]$，等号成立当且仅当 $q=p$。*

**证明。**在 $H_h[q]$ 中插入 $p$ 来拆分对数：
$\log\frac qh=\log\frac qp+\log\frac ph$。第一项由 Gibbs 不等式给出
$-D_{\textrm{KL}}(q\|p)\le0$，该不等式适用是因为在 $h>0$ 处有 $p>0$。第二项关于充分统计量是线性的，
$\log\frac ph=\boldsymbol\eta^\top T-A(\boldsymbol\eta)$，所以 $q$ 只通过其 $T$ 的均值进入：

$$
-\sum_{\mathbf x} q\log\frac ph = -\boldsymbol\eta^\top\mathbb{E}_q[T] + A(\boldsymbol\eta)
= -\boldsymbol\eta^\top\mathbb{E}_p[T] + A(\boldsymbol\eta) = H_h[p].
$$

中间的等号使用均值约束，最后一步是把 $q$ 换成 $p$ 重复同一计算。合并两项得
$H_h[q]=H_h[p]-D_{\textrm{KL}}(q\|p)\le H_h[p]$，等号仅在 $q=p$ 时成立。$\blacksquare$

关键在第二步：因为 $\log(p/h)$ 关于 $T$ 是线性的，交叉项只通过 $\mathbb{E}_q[T]$ 依赖 $q$，而约束把这个均值固定住了。用直白的话说，*只要指数族的一个成员满足均值约束，它就是满足这些约束的所有分布中熵最大的那一个，且是唯一的*。值得注意的是，这里完全不需要拉格朗日乘子，而且证明给出的是全局最大值，而不只是一个驻点。

对灌铅的骰子，$\eta\approx0.371$ 的倾斜属于 $h\equiv1$、$T(k)=k$ 的族，且均值为 $4.5$，所以它是唯一的最大化子。三个熟悉的分布作为推论立即得出：

* *无约束*（$T\equiv0$）：每个 $q$ 都是允许的，最大化子为 $p\propto h$，前提是 $h$ 的和有限。在 $h\equiv1$ 的有限集合上，这就是熵为 $\log K$ 的均匀分布；均匀骰即 $K=6$ 的情形。
* *$\mathbb R$ 上的均值与方差*：取 $T(x)=(x,x^2)$ 与常数 $h$，最大化子是 Gaussian。因为常数 $h$ 只把 $H_h$ 平移一个固定常数，Gaussian 在所有给定均值与方差的密度中熵最大。
* *计数集 $\{0,1,2,\dots\}$ 上的均值，$T(k)=k$*：取 $h(k)=1/k!$ 使均值为 $m$ 的 $H_h$ 的最大化子是速率 $\lambda=m$ 的泊松分布；而取 $h\equiv1$ 则得到几何分布 $p_k=(1-r)r^k$，$r=m/(1+m)$。基础测度决定了浮现哪个分布，Exercise
  :exref:`ex_mdl-distributions-max-entropy-integers` 对此作了探索。

小心不要丢掉“族中存在满足约束的成员”这一前提。假设我们在整个 $\mathbb R$ 上只固定均值 $m$，且 $h\equiv1$。候选密度 $e^{\eta x}$ 对任何 $\eta$ 在 $\mathbb R$ 上都不可积，所以不存在任何成员。同样根本不存在任何最大化子：Gaussian $\mathcal N(m,s^2)$ 的均值为 $m$，熵为
$\frac12\log(2\pi e s^2)$，它随 $s\to\infty$ 无界增长。

## 对数配分函数

在 :numref:`sec_mdl-distributions` 的目录中，每个均值和方差似乎都要求自己的技巧：伯努利用 $X^2=X$，二项用独立投掷求和，泊松用级数中的指标平移，Gaussian 用分部积分。而在指数族内部，所有这些计算都坍缩成一个操作：对对数配分函数 $A$ 求导。一阶导给出均值，二阶导给出方差，而同一个函数还支配着极大似然。

### 矩性质

回忆 $A(\boldsymbol\eta)$ 是指数 $\exp(\boldsymbol\eta^\top T(\mathbf x))$ 的积分或和的对数。对这样的对数求导会拉下一个 $T(\mathbf x)$ 因子，权重是 $\mathbf x$ 的概率，这恰恰就是 $T$ 的期望。

**命题（充分统计量的均值）。***对指数族分布 :eqref:`eq_mdl-exp_family`，*

$$
\nabla_{\boldsymbol\eta} A(\boldsymbol\eta) = \mathbb{E}[T(\mathbf x)].
$$
:eqlabel:`eq_mdl-exp_family_moment`

**证明。**在积分号下对 :eqref:`eq_mdl-log_partition` 求导。这一交换在 $A(\boldsymbol\eta)<\infty$ 的自然参数集合内部是合理的 :cite:`Folland.1999`；该集合是凸的（由 Hölder 不等式），今后我们取 $\boldsymbol\eta$ 在其内部。记
$Z(\boldsymbol\eta)=e^{A(\boldsymbol\eta)}=\int h(\mathbf x)e^{\boldsymbol\eta^\top T(\mathbf x)}d\mathbf x$，
链式法则给出 $\nabla A = (\nabla Z)/Z$，其中

$$
\nabla_{\boldsymbol\eta} Z
= \int h(\mathbf x)\,T(\mathbf x)\,e^{\boldsymbol\eta^\top T(\mathbf x)}\,d\mathbf x .
$$

除以 $Z=e^{A}$ 把因子 $e^{-A}$ 拉进积分内，补全成密度 :eqref:`eq_mdl-exp_family`：

$$
\begin{aligned}
\nabla_{\boldsymbol\eta} A
&= \frac{1}{Z}\int h(\mathbf x)\,T(\mathbf x)\,e^{\boldsymbol\eta^\top T(\mathbf x)}\,d\mathbf x \\
&= \int T(\mathbf x)\,\underbrace{h(\mathbf x)\,e^{\boldsymbol\eta^\top T(\mathbf x) - A(\boldsymbol\eta)}}_{p(\mathbf x\mid\boldsymbol\eta)}\,d\mathbf x
= \mathbb{E}[T(\mathbf x)] . \quad\blacksquare
\end{aligned}
$$

在同样的交换条件下对 $\nabla A=(\nabla Z)/Z$ 再求一次导，得到充分统计量的协方差矩阵：

$$
\nabla^2 A
= \frac{\nabla^2 Z}{Z} - \frac{(\nabla Z)(\nabla Z)^\top}{Z^2}
= \mathbb{E}[T\,T^\top] - \mathbb{E}[T]\,\mathbb{E}[T]^\top
= \textrm{Cov}(T).
$$

简言之，$A$ 的斜率是 $T$ 的均值，其曲率是 $T$ 的协方差。因为每个协方差矩阵都半正定（对所有 $\mathbf v$ 有
$\mathbf v^\top\textrm{Cov}(T)\mathbf v=\textrm{Var}(\mathbf v^\top T)\ge0$；
:numref:`subsec_mdl-psd`），对数配分函数 $A$ 总是凸的。

让我们在两个熟悉的例子上验证。对硬币，$A(\eta)=\log(1+e^\eta)$ 给出 $A'(\eta)=\operatorname{sigmoid}(\eta)=p$，即伯努利均值，而
$A''(\eta)=\operatorname{sigmoid}(\eta)\bigl(1-\operatorname{sigmoid}(\eta)\bigr)=p(1-p)$，
即其方差。在 $\hat\eta=\log\frac94$ 处，它们分别等于 $9/13\approx0.692$
和 $\frac{9}{13}\cdot\frac{4}{13}=\frac{36}{169}\approx0.213$。对泊松分布，$A(\eta)=e^\eta$ 的导数是它自己，所以在
$\lambda=4$（$\eta=\log4$）处 $A'$ 与 $A''$ 都等于 $4$。既然矩就是导数，自动微分就能对任何我们能在代码中写出的 $A$ 直接计算它们。让我们验证这两种情形。

```{.python .input #distributions-exp-family}
#@tab mxnet
def derivatives(A, eta):
    """First and second derivative of the scalar function A at eta."""
    x = nd.array([eta], dtype='float64')
    x.attach_grad()
    with autograd.record():           # the np-module ops lack second derivatives
        dA = autograd.grad(A(x), [x], create_graph=True)[0]
    dA.backward()
    return dA.asscalar(), x.grad.asscalar()

cases = [('Bernoulli', lambda x: nd.log(1 + nd.exp(x)), math.log(9 / 4), 9 / 13, 36 / 169),
         ('Poisson', nd.exp, math.log(4), 4, 4)]
for name, A, eta, mean, var in cases:
    dA, d2A = derivatives(A, eta)
    print(f"{name:9s} A' = {dA:.4f} (mean {mean:.4f})  A'' = {d2A:.4f} (variance {var:.4f})")
```

```{.python .input #distributions-exp-family}
#@tab pytorch
def derivatives(A, eta):
    """First and second derivative of the scalar function A at eta."""
    eta = torch.tensor(eta, dtype=torch.float64, requires_grad=True)
    (dA,) = torch.autograd.grad(A(eta), eta, create_graph=True)
    (d2A,) = torch.autograd.grad(dA, eta)
    return dA.item(), d2A.item()

cases = [('Bernoulli', torch.nn.functional.softplus, math.log(9 / 4), 9 / 13, 36 / 169),
         ('Poisson', torch.exp, math.log(4), 4, 4)]
for name, A, eta, mean, var in cases:
    dA, d2A = derivatives(A, eta)
    print(f"{name:9s} A' = {dA:.4f} (mean {mean:.4f})  A'' = {d2A:.4f} (variance {var:.4f})")
```

```{.python .input #distributions-exp-family}
#@tab tensorflow
def derivatives(A, eta):
    """First and second derivative of the scalar function A at eta."""
    eta = tf.Variable(eta, dtype=tf.float64)
    with tf.GradientTape() as outer:
        with tf.GradientTape() as inner:
            a = A(eta)
        dA = inner.gradient(a, eta)
    d2A = outer.gradient(dA, eta)
    return float(dA), float(d2A)

cases = [('Bernoulli', tf.math.softplus, math.log(9 / 4), 9 / 13, 36 / 169),
         ('Poisson', tf.exp, math.log(4), 4, 4)]
for name, A, eta, mean, var in cases:
    dA, d2A = derivatives(A, eta)
    print(f"{name:9s} A' = {dA:.4f} (mean {mean:.4f})  A'' = {d2A:.4f} (variance {var:.4f})")
```

```{.python .input #distributions-exp-family}
#@tab jax
def derivatives(A, eta):
    """First and second derivative of the scalar function A at eta."""
    return float(jax.grad(A)(eta)), float(jax.grad(jax.grad(A))(eta))

cases = [('Bernoulli', jax.nn.softplus, math.log(9 / 4), 9 / 13, 36 / 169),
         ('Poisson', jnp.exp, math.log(4), 4, 4)]
for name, A, eta, mean, var in cases:
    dA, d2A = derivatives(A, eta)
    print(f"{name:9s} A' = {dA:.4f} (mean {mean:.4f})  A'' = {d2A:.4f} (variance {var:.4f})")
```

两个导数都与解析的均值和方差在打印出的全部四位数字上一致。注意泊松著名的均值方差相等性——在目录中需要一次幂级数计算——现在化为单独一行：对 $A(\eta)=e^\eta$ 有 $A=A'=A''$。

### 作为矩匹配的极大似然
:label:`subsec_mdl-moment-matching`

矩性质把极大似然变成一个关于期望的异常干净的条件：拟合出的模型必须复现充分统计量的样本均值。给定独立观测
$\mathbf x_1,\dots,\mathbf x_n$，对来自 :eqref:`eq_mdl-exp_family` 的乘积似然取负对数，得

$$
-\sum_{i=1}^{n} \log p(\mathbf x_i\mid\boldsymbol\eta)
= n\,A(\boldsymbol\eta) - \boldsymbol\eta^\top \sum_{i=1}^{n} T(\mathbf x_i)
- \sum_{i=1}^{n} \log h(\mathbf x_i).
$$
:eqlabel:`eq_mdl-exp_family_nll`

这里数据只通过和 $\sum_{i=1}^n T(\mathbf x_i)$ 进入。因为 $A$ 是凸的且第二项关于 $\boldsymbol\eta$ 是线性的，负对数似然关于 $\boldsymbol\eta$ 是凸的。令其梯度为零并应用矩性质 :eqref:`eq_mdl-exp_family_moment`，得

$$
\nabla A(\hat{\boldsymbol\eta}) = \bar T, \qquad \bar T=\frac1n\sum_{i=1}^n T(\mathbf x_i).
$$

因此，极大似然令模型的期望充分统计量等于其观测到的样本均值，这一原理称为*矩匹配*（moment matching）。而且因为目标函数是凸的，这个方程的任何解都自动是全局极小值点。

看看这对 13 次投掷 9 次正面的硬币给出什么。它的负对数似然是 $13A(\eta)-9\eta=13\log(1+e^\eta)-9\eta$。导数
$13\operatorname{sigmoid}(\eta)-9$ 恰在 $\operatorname{sigmoid}(\hat\eta)=9/13$ 处为零，给出
$\hat\eta=\log\frac94\approx0.811$。在这个极小值处，损失等于

$$
13\log\frac{13}{4} - 9\log\frac94 \approx 8.02 \text{ nats},
$$

即偏差为 $9/13$ 的硬币熵 $-\frac9{13}\log\frac9{13}-\frac4{13}\log\frac4{13}\approx0.617$ 的 13 倍。在最优值处，每次投掷的平均损失等于拟合硬币的熵。

这一恒等式对每个 $h\equiv1$ 的指数族都成立：在 $\hat{\boldsymbol\eta}$ 处的平均负对数似然是
$A(\hat{\boldsymbol\eta})-\hat{\boldsymbol\eta}^\top\bar T$，而拟合分布的熵是
$A(\hat{\boldsymbol\eta})-\hat{\boldsymbol\eta}^\top\nabla A(\hat{\boldsymbol\eta})$。
因为 $\nabla A(\hat{\boldsymbol\eta})=\bar T$，两个数相等。

损失在极小值处的二阶导数是
$13A''(\hat\eta)=13\cdot\frac{36}{169}=\frac{36}{13}\approx2.77$。曲率大意味着损失在 $\hat\eta$ 附近陡峭上升，把对数几率牢牢固定住。13 次投掷留下了不小的回旋余地：从 $\hat\eta\approx0.81$ 移动 $1/\sqrt{2.77}\approx0.60$ 只使损失增加约半个 nat。:numref:`sec_mdl-maximum_likelihood` 把这个曲率识别为 Fisher 信息并把它变成误差条。
:numref:`fig_mdl-prob-log-partition` 同时画出了 $A$ 在 $\hat\eta$ 处的切线与负对数似然的形状。

![左：伯努利对数配分函数 $A(\eta)=\log(1+e^\eta)$，及其渐近线与在 $\hat\eta=\log(9/4)$ 处的切线，切线斜率为均值 $9/13$。右：13 次投掷中 $x=9$ 次正面的负对数似然 $13A(\eta)-x\eta$，其在 $\hat\eta$ 处取极小；以及 $x=13$ 次正面的情形，它对每个 $\eta$ 都单调下降，没有有限的极小值点。](../img/mdl-prob-log-partition.svg)
:label:`fig_mdl-prob-log-partition`

有一个重要的告诫：矩匹配方程
$\nabla A(\hat{\boldsymbol\eta})=\bar T$ 只有当 $\bar T$ 是族中某个成员能够实际达到的均值时才有解。对伯努利硬币，可达到的均值是实数 $\eta$ 上的 $\operatorname{sigmoid}(\eta)$，即开区间 $(0,1)$。如果 13 次投掷全是正面，那么 $\bar T=1$ 位于边界上，不可达到。负对数似然变为 $13A(\eta)-13\eta=13\log(1+e^{-\eta})$，它对每个 $\eta$ 都单调下降：在 $\eta=0$ 时等于 $9.01$，$\eta=5$ 时为 $0.087$，$\eta=10$ 时为 $0.0006$。它趋近 $0$ 却永远达不到，所以不存在有限的极小值点；拟合概率随 $\hat\eta\to\infty$ 趋近 $1$。

每当一个超平面能把训练集中的两类分开时，逻辑斯谛回归就会撞上完全相同的墙：随着权重按比例放大，损失持续下降，把权重推向无穷。给参数加先验（我们将在本节末尾引入）或使用权重衰减可以恢复有限的最优值；:numref:`sec_mdl-maximum_likelihood` 中的 Exercise
:exref:`ex_mdl-maximum-likelihood-small-samples-boundary` 给出细节。

当极小值点确实存在时，只要负对数似然严格凸，它就是唯一的。这要求 $\textrm{Cov}(T)$ 正定，即充分统计量没有非平凡的线性组合在支撑集上恒为常数。这样的参数化称为*极小*（minimal）的。用全部 $K$ 个 logit 参数化的分类分布不是极小的：$K$ 个独热坐标之和恒为 $1$，所以给每个 logit 加同一个常数不改变任何概率。结果，其负对数似然沿方向 $\mathbf 1$ 是平坦的，其极小值点构成一条直线而非一点。深度学习库还是保留全部 $K$ 个 logit，并利用这种平移不变性在指数化前减去最大 logit 以保证数值稳定性（:numref:`sec_softmax_concise`）。

### 广义线性模型
:label:`subsec_mdl-glm`

监督学习模型预测给定输入 $\mathbf x$ 时标签 $y$ 的条件分布。*广义线性模型*（generalized linear model）从指数族 :eqref:`eq_mdl-exp_family` 中选取该分布，并让输入通过线性映射 $\mathbf W^\top\mathbf x$ 进入（把任何偏置项并入一个常数特征）。最干净的选择是让这个线性映射直接等于自然参数，
$\boldsymbol\eta = \mathbf W^\top\mathbf x$，这一搭配称为*规范联系*（canonical link）。记
$\boldsymbol\mu(\mathbf x) = \nabla A(\boldsymbol\eta) = \mathbb{E}[T(y)\mid\mathbf x]$
为模型对充分统计量均值的预测，则单个样本的负对数似然是
$A(\boldsymbol\eta) - \boldsymbol\eta^\top T(y) - \log h(y)$。由矩性质
:eqref:`eq_mdl-exp_family_moment`，它关于 $\boldsymbol\eta$ 的梯度就是 $\boldsymbol\mu(\mathbf x) - T(y)$。通过 $\boldsymbol\eta = \mathbf W^\top\mathbf x$ 应用链式法则，立即得

$$
\nabla_{\mathbf W}\bigl(-\log p(y\mid\mathbf x)\bigr)
= \mathbf x\,\bigl(\boldsymbol\mu(\mathbf x) - T(y)\bigr)^\top .
$$
:eqlabel:`eq_mdl-glm-gradient`

无论哪个指数族，梯度永远是输入乘以预测误差：预测均值减观测统计量。有了矩性质，本节开头的谜团两行之内便可解开。此外，损失关于 $\mathbf W$ 是凸的，因为它把凸函数 $A$ 与 $\mathbf W$ 的线性函数复合，再加上一个线性项。注意这个整洁的梯度专属于规范联系：:numref:`subsec_mdl-softmax-origins` 中的 probit 模型把同样的线性分数喂进 Gaussian CDF，其梯度会多出一个随预测变化的因子。只需更换指数族，四个熟悉的模型便随之而来：

| 标签 $y$ | 分布族 | $T(y)$ | 均值 $\boldsymbol\mu(\mathbf x)$ | 模型 |
|:--|:--|:--|:--|:--|
| 实数 | Gaussian，方差 $1$ | $y$ | $\eta$ | 线性回归 |
| 是或否 | Bernoulli | $y \in \{0, 1\}$ | $\operatorname{sigmoid}(\eta)$ | 逻辑斯谛回归 |
| $K$ 类之一 | categorical | 独热 $\mathbf y$ | $\mathrm{softmax}(\boldsymbol\eta)$ | softmax 回归 |
| 计数 | Poisson | $y$ | $e^{\eta}$ | 泊松回归 |

在一个不那么熟悉的标签上看这条法则：考虑计数数据的泊松模型。如果模型对某个输入预测均值 $e^\eta=3$，而观测计数是 $y=5$，那么损失关于 $\eta$ 的梯度是
$3-5=-2$。梯度下降的一步因此会增大 $\eta$，把预测均值向上推向 $5$。

第一行中，把 Gaussian 方差固定为 $1$ 会把二次项 $e^{-y^2/2}$ 放进基础测度 $h(y)$，于是负对数似然在相差一个加性常数的意义下化为 :numref:`sec_linear_regression` 的平方损失。深度神经网络保留这个最终层（一个进入自然参数的线性映射，后接该分布族的负对数似然），同时把原始输入 $\mathbf x$ 换成学到的表示。尽管总损失关于网络权重不再是凸的，它关于输出层自然参数的梯度仍然是预测减观测 :cite:`Bishop.2006`。

## softmax 的起源
:label:`subsec_mdl-softmax-origins`

在整个正文中，分类器都用 *softmax* 把 $K$ 个 logit 的向量 $\mathbf z$ 转换为类别概率，

$$
\mathrm{softmax}(\mathbf z)_k = \frac{e^{z_k}}{\sum_{j=1}^K e^{z_j}}, \qquad k=1,\dots,K.
$$
:eqlabel:`eq_mdl-exp_family_softmax`

我们刚刚看到这个映射从指数族表格的分类分布一行中浮现。它具有显然合意的性质：每个概率随自己的 logit 增大，所有概率为正且和为 $1$。然而许多其他映射同样具有这些性质；比如，归一化 $\log(1+e^{z_k})$ 而不是 $e^{z_k}$，同样产生保持 logit 排序的正概率。把 softmax 区分开的是：logit 之差就是对数几率，$z_i-z_j=\log(p_i/p_j)$。令人惊叹的是，来自三个不同领域的三条独立论证都汇聚到这个精确的公式：带噪声的人类选择模型、统计物理的 Boltzmann 分布，以及指数族。第三条最短，也是本节其余部分唯一依赖的一条。

### 带噪声的选择与 Gumbel 噪声

第一条论证对离散标签最初如何生成进行建模。想象一个决策者——比如挑选商品的购物者，或给图像打标签的标注者——给每个选项 $k$ 赋予一个潜在分数 $z_k$，但偶尔会出错。给每个分数加上独立的随机噪声 $\epsilon_k$ 并选取扰动后分数最高的选项，这是为带噪声的选择建模的自然方式：

$$
y = \operatorname*{argmax}_{k}\,(z_k+\epsilon_k).
$$

在这个模型下，类别 $k$ 的概率就是选项 $k$ 赢得这场带噪声竞赛的机会，所以它的公式由噪声的分布决定。Gaussian 噪声是大多数人首先想到的。有两个选项且 $\epsilon_k\sim\mathcal N(0,s^2)$ 时，只要 $\epsilon_2-\epsilon_1<z_1-z_2$，选项 1 就获胜。因为差
$\epsilon_2-\epsilon_1$ 本身是方差 $2s^2$ 的 Gaussian，获胜概率为

$$
P(y=1) = \Phi\Bigl(\frac{z_1-z_2}{\sqrt2\,s}\Bigr),
$$

其中 $\Phi$ 表示标准 Gaussian CDF（$\phi$ 为其密度）。这就是 *probit* 模型：选择概率只依赖于以噪声尺度为单位的分数差距。

遗憾的是，一旦选项超过两个，probit 模型就失去闭式。选项 $k$ 击败全部 $K-1$ 个对手的概率变成 $K-1$ 个 Gaussian CDF 乘积的积分，没有初等公式，对每个训练样本的每一步都得连同其梯度一起数值积分。

把 Gaussian 噪声换成 Gumbel 噪声则完全消除了这个积分。标准 *Gumbel* 分布的 CDF 是 $G(x)=\exp(-e^{-x})$。它自然地出现在极值理论中：对许多独立抽取自指数衰减尾部（如 Gaussian 或指数分布）的样本，适当平移和缩放后的最大值的极限分布就是它
:cite:`Gumbel.1954`；:citet:`McFadden.1974` 把它引入以建模经济选择。

**命题（Gumbel 噪声给出 softmax）。***若
$\epsilon_1,\dots,\epsilon_K$ 是独立的标准 Gumbel 随机变量，则带噪声的 argmax 服从 softmax 分布，*

$$
P\Bigl(\operatorname*{argmax}_j\,(z_j+\epsilon_j)=k\Bigr) = \frac{e^{z_k}}{\sum_{j=1}^K e^{z_j}} .
$$

**证明。**记 $S=\sum_j e^{z_j}$。每个扰动后的分数 $z_j+\epsilon_j$ 的 CDF 为 $G(t-z_j)=\exp(-e^{z_j}e^{-t})$。在选项 $k$ 取到分数 $t=z_k+\epsilon_k$ 的条件下，独立性意味着其余 $K-1$ 个选项都以概率
$\prod_{j\ne k}\exp(-e^{z_j}e^{-t})=\exp\bigl(-(S-e^{z_k})e^{-t}\bigr)$
落在 $t$ 之下。乘上 $t=z_k+\epsilon_k$ 的密度 $e^{z_k}e^{-t}\exp(-e^{z_k}e^{-t})$，对 $t$ 积分并代入 $v=e^{-t}$，得

$$
P(y=k) = \int_{-\infty}^{\infty} e^{z_k}e^{-t}\exp\bigl(-Se^{-t}\bigr)\,dt
= e^{z_k}\int_0^{\infty} e^{-Sv}\,dv = \frac{e^{z_k}}{S} . \quad\blacksquare
$$

这个计算之所以成功，是因为 Gumbel CDF 的乘积仍是 Gumbel CDF。跨全部 $K$ 个选项，最大分数满足
$P\bigl(\max_j(z_j+\epsilon_j)\le t\bigr)=\exp(-Se^{-t})=G(t-\log S)$，即获胜分数就是一个平移了 log-sum-exp $\log\sum_j e^{z_j}$ 的标准 Gumbel 变量。从这个角度看，log-sum-exp 充当 logits 的光滑最大值，而它的梯度（即 softmax）给出每个选项取得该最大值的概率。Exercise
:exref:`ex_mdl-distributions-exponential-races` 用相互竞争的指数等待时间给出同一恒等式的第二种证明。

倒过来读，这个命题同时是一个采样算法：要从 $\mathrm{softmax}(\mathbf z)$ 中抽取一个类别，给每个 logit 加上独立的标准 Gumbel 噪声再取 argmax。这就是广泛使用的 *Gumbel-max 技巧*。

在 :numref:`subsec_mdl-softmax-origins` 的剩余部分，我们效仿正文，用 $T$ 表示温度而非充分统计量。因为对任意 $T>0$ 有
$\operatorname{argmax}_k(z_k+T\epsilon_k)=\operatorname{argmax}_k(z_k/T+\epsilon_k)$，
把 Gumbel 噪声按 $T$ 缩放相当于从 $\mathrm{softmax}(\mathbf z/T)$ 采样：噪声越大的决策对应越高的温度。让我们直接测试 Gumbel-max 技巧：在 $T=1$ 和 $T=2$ 下对四个 logits 抽取 $10^5$ 次选择，把经验获胜率与精确的 softmax 概率比较。

```{.python .input #mdl-exponential-family-noisy-choices-and-gumbel-noise}
z = np.array([2.0, 1.0, 0.1, -1.0])                      # four logits
softmax = lambda v: np.exp(v) / np.exp(v).sum()
rng = np.random.default_rng()
n = 100_000
for T in (1.0, 2.0):                                      # noise scale = temperature
    winners = np.argmax(z + T * rng.gumbel(size=(n, 4)), axis=1)
    freq = np.bincount(winners, minlength=4) / n
    print(f'T = {T:.0f}: argmax frequencies {freq.round(3)}')
    print(f'      softmax(z / T)        {softmax(z / T).round(3)}'
          f'  max diff {np.abs(freq - softmax(z / T)).max():.3f}')
```

经验频率与 $\mathrm{softmax}(\mathbf z/T)$ 在千分之几的误差内一致，恰好在 $10^5$ 次抽取的 Monte Carlo 噪声底上。把噪声尺度加倍使获胜率变平的方式，与把 logits 减半的方式完全相同。

两个选项时，两个独立标准 Gumbel 随机变量之差服从逻辑斯谛分布，其 CDF 为
$\operatorname{sigmoid}(x)=1/(1+e^{-x})$，所以这个 *logit* 模型给出
$P(y=1)=\operatorname{sigmoid}(z_1-z_2)$。因为 sigmoid 与缩放后的 Gaussian CDF 十分接近（对所有 $x$ 有
$|\operatorname{sigmoid}(1.7x)-\Phi(x)|<0.01$），拟合出的 probit 与 logit 模型在普通样本上给出几乎相同的概率。它们的分歧在尾部：在一个被自信地错标的离群点上，logit 损失关于分数差只线性增长，而 probit 损失按平方增长，这使得离群点对 probit 拟合的拉扯强得多（Exercise :exref:`ex_mdl-distributions-probit-logit`）。

### 温度与 Boltzmann 分布

第二条论证来自统计物理，其中完全相同的指数规律支配着能态。温度 $T$ 下处于热平衡的物理系统——比如气体中的一个分子——以概率

$$
p_k = \frac{\exp\bigl(-E_k/(k_{\mathrm B}T)\bigr)}{\sum_j \exp\bigl(-E_j/(k_{\mathrm B}T)\bigr)},
$$

占据能量为 $E_k$ 的状态 $k$，其中 $k_{\mathrm B}$ 是 Boltzmann 常数。能量越低的状态越可能出现，温度 $T$ 控制概率向它们集中的锐利程度。Boltzmann 为气体分子发现了这个分布，:citet:`Gibbs.1902` 在其上建立了统计力学。如果我们用能量单位度量温度（取 $k_{\mathrm B}=1$）并把能量等同于负 logit（$E_k=-z_k$），Boltzmann 定律就变成
$\mathrm{softmax}(\mathbf z/T)$。在这种语言里，logit 是负能量，最可能的类别就是能量最低的状态。

我们的最大熵命题在不借助任何物理的情况下推导出同一个公式。物理学家固定平均能量并不作其他假设；在分类中，类似的约束固定平均 logit
$\sum_k p_k z_k$。于是：

### 作为指数族的分类分布

第三条论证正是本节前文已经揭开的。把类别标签编码为独热向量 $\mathbf y$，分类分布就是 $P(\mathbf y)=\exp\bigl(\mathbf z^\top\mathbf y-A(\mathbf z)\bigr)$，其对数配分函数为 $A(\mathbf z)=\log\sum_k e^{z_k}$，这是一个以 logits 为自然参数的指数族。由矩性质，其均值为 $\nabla A(\mathbf z)=\mathrm{softmax}(\mathbf z)=\mathbb{E}[\mathbf y]$。它的负对数似然关于 $\mathbf z$ 自动是凸的，且由
:eqref:`eq_mdl-glm-gradient`，其梯度就是
$\mathrm{softmax}(\mathbf z)-\mathbf y$。

三条论证抵达同一个函数，却各自照亮它不同的侧面：带噪声的选择给了我们一个精确的采样器，Boltzmann 分布解释了温度缩放，而指数族递给我们一个凸损失及其轻松得到的梯度。

## 共轭先验

极大似然把 13 次投掷中的 9 次正面压缩成一个数字 $9/13$。仅有点估计无法告诉我们对它该有多自信：13 次中 9 次正面与 1300 次中 900 次正面给出完全相同的比值。把我们的知识表示为硬币偏差上的一个概率分布，可以直接捕捉这种不确定性，而且理想情况下，它应当通过简单的更新吸收每次新的投掷，而不是从头再来。

从现在起，我们把偏差本身当作未知的随机量，记作 $\theta$，与随后几节的记号一致。看到数据之前 $\theta$ 上的分布是*先验*（prior）。贝叶斯法则把先验乘以似然并归一化，
$p(\theta\mid x)\propto p(\theta)\,P(x\mid\theta)$，产生*后验*（posterior）。当后验与先验属于同一个分布族时，先验对该似然是*共轭*的，此时观测数据只是更新其参数。

### 硬币的 Beta 先验

硬币偏差的先验必须是 $[0,1]$ 上的密度。作为 $\theta$ 的函数，$n$ 次投掷中 $x$ 次正面的似然是
$\theta^x(1-\theta)^{n-x}$，所以具有相同代数形式的先验只需把指数相加即可与之结合。其归一化常数用到 :numref:`sec_mdl-distributions` 中的 Gamma 函数
$\Gamma(z)=\int_0^\infty t^{z-1}e^{-t}\,dt$，它经由
$\Gamma(z+1)=z\,\Gamma(z)$ 和 $\Gamma(n+1)=n!$ 推广了阶乘。参数为 $a,b>0$ 的 *Beta* 分布密度为

$$
\mathrm{Beta}(\theta\mid a,b) = \frac{\theta^{a-1}(1-\theta)^{b-1}}{B(a,b)}, \qquad 0\le\theta\le1,
$$
:eqlabel:`eq_mdl-beta_pdf`

其中归一化常数 $B(a,b)=\int_0^1\theta^{a-1}(1-\theta)^{b-1}d\theta$
等于 $\Gamma(a)\Gamma(b)/\Gamma(a+b)$。均值从这个归一化常数轻松可得，因为密度乘以 $\theta$ 只是把 $a$ 增一：

$$
\mathbb{E}[\theta]
= \frac{1}{B(a,b)}\int_0^1 \theta^{a}(1-\theta)^{b-1}\,d\theta
= \frac{B(a+1,b)}{B(a,b)}
= \frac{a}{a+b},
$$

这里用了 $\Gamma(a+1)=a\,\Gamma(a)$ 与
$\Gamma(a+b+1)=(a+b)\Gamma(a+b)$ 来消去 Gamma 因子。同一技巧用两次即得方差；记均值为 $m=a/(a+b)$，

$$
\textrm{Var}(\theta) = \frac{ab}{(a+b)^2(a+b+1)} = \frac{m(1-m)}{a+b+1}.
$$

$a+b$ 越大，密度在其均值附近越紧；而 $a=b=1$ 给出 $[0,1]$ 上的平坦均匀密度。

现在假设我们观测到 $n$ 次投掷中 $x$ 次正面。把先验乘以似然直接把指数相加，

$$
\underbrace{\theta^{a-1}(1-\theta)^{b-1}}_{\text{prior}}\cdot
\underbrace{\theta^{x}(1-\theta)^{n-x}}_{\text{likelihood}}
= \theta^{(a+x)-1}(1-\theta)^{(b+n-x)-1},
$$

归一化之后，又是一个参数被观测计数平移过的 Beta 密度：

$$
\theta \mid x \;\sim\; \mathrm{Beta}\bigl(a+x,\ b+n-x\bigr).
$$
:eqlabel:`eq_mdl-beta_posterior`

这个更新有一个干净的*伪计数*（pseudo-count）解释：$a$ 和 $b$ 充当正面和反面的先验计数，看到 $x$ 次正面和 $n-x$ 次反面只是把它们加进计数。后验均值

$$
\mathbb{E}[\theta\mid x] = \frac{a+x}{a+b+n},
$$

就是把伪计数折算进来之后的正面比例。它位于先验均值 $a/(a+b)$ 与极大似然估计 $x/n$ 之间，并在 $n$ 变大时收敛到 $x/n$。

要小心一个微妙的区别：先验值多少次投掷，取决于你计算哪个摘要。当后验两个参数都超过 $1$ 时，后验众数是 $(a+x-1)/(a+b+n-2)$，所以先验对众数贡献 $a-1$ 次正面和 $b-1$ 次反面。为把约定一次讲清：*$a$ 和 $b$ 是后验均值的伪计数，而 $a-1$ 和 $b-1$ 是后验众数的伪计数*。在均匀先验
$\mathrm{Beta}(1,1)$ 下，均值包含一次假想的正面和一次假想的反面，而众数不包含。

回到本章的硬币与均匀先验：13 次投掷中 9 次正面把 $\mathrm{Beta}(1,1)$ 更新为 $\mathrm{Beta}(10,5)$。其后验均值是
$10/15=2/3$，这就是经典公式*拉普拉斯继承法则*（Laplace's rule of succession）
$(x+1)/(n+2)$ :cite:`Laplace.1814`。其众数 $9/13$ 与极大似然估计一致，标准差为
$\sqrt{(2/3)(1/3)/16}\approx0.118$。

如果我们改为看到 130 次投掷中 90 次正面，后验收紧为 $\mathrm{Beta}(91,41)$，均值 $0.689$，标准差 $0.040$。多收集十倍的投掷把标准差缩小约 $2.9\approx\sqrt{133/16}$ 倍：后验不确定性以 $1/\sqrt n$ 的速率收窄，与我们在
:numref:`sec_mdl-statistics` 中将看到的标准误的缩放规律相同。

下一次投掷正面朝上的概率是多少？给定 $\theta$，该概率是 $\theta$；对我们的后验信念取平均得
$P(\text{heads}\mid x)=\int_0^1\theta\,p(\theta\mid x)\,d\theta=\mathbb{E}[\theta\mid x]$。
对这枚硬币，预测概率是 $2/3$：拉普拉斯法则直接给出下一次正面的概率。

共轭性使我们免于在贝叶斯法则中计算归一化积分。如果先验不是共轭的呢？在一维情形，我们可以直接在 $\theta$ 的细网格上求先验与似然的乘积并归一化其和。考虑自然参数上的 Gaussian 先验，
$\eta\sim\mathcal N(0,1)$，这正是 :numref:`sec_mdl-bayesian-computation`
加在逻辑斯谛回归权重上的那类先验。它表达了“硬币可能接近公平”的信念，但它与伯努利似然不共轭：经变量替换，它在 $\theta$ 中的密度是 $\phi(\eta)/\bigl(\theta(1-\theta)\bigr)$，其中 $\phi$ 是标准 Gaussian 密度，这不是 Beta 密度。让我们在同一网格上计算两个先验下的后验并比较其摘要。

```{.python .input #distributions-conjugate}
x, n = 9, 13                                     # 9 heads in 13 flips
theta = np.linspace(0, 1, 100_001)[1:-1]         # interior grid points
eta = np.log(theta) - np.log1p(-theta)           # natural parameter
priors = {'Beta(1, 1)': np.ones_like(theta),     # densities in theta
          'eta ~ N(0, 1)': np.exp(-eta**2 / 2) / (theta * (1 - theta))}
for name, prior in priors.items():
    post = prior * theta**x * (1 - theta)**(n - x)
    post /= post.sum()                           # grid weights sum to one
    mean = post @ theta
    sd = math.sqrt(post @ (theta - mean)**2)
    print(f'{name:13s}: mean {mean:.3f}, sd {sd:.3f}, '
          f'mode {theta[post.argmax()]:.3f}')
```

在均匀先验下，网格复现了 $\mathrm{Beta}(10,5)$ 的精确矩：均值 $0.667$，标准差 $0.118$，众数
$9/13\approx0.692$。对数几率上的 Gaussian 先验把后验拉近公平的硬币：均值降到 $0.644$，众数降到 $0.665$，标准差略降到 $0.111$。网格处理非共轭先验与处理共轭先验同样轻松，但这只因 $\theta$ 是标量；:numref:`sec_mdl-bayesian-computation` 发展了能扩展到高维参数向量的方法。
:numref:`fig_mdl-prob-beta-posterior` 可视化了 Beta 后验随投掷累积而收紧的过程。

![硬币偏差 $\theta$ 的贝叶斯更新。左：平坦的 $\mathrm{Beta}(1,1)$ 先验。中：真实偏差 $\theta^\ast=0.7$（虚线）的硬币投掷 13 次得 9 次正面后的 $\mathrm{Beta}(10,5)$ 后验，均值 $2/3$，标准差 $0.12$。右：130 次投掷后的 $\mathrm{Beta}(91,41)$ 后验，标准差 $0.04$。每次更新把观测到的正面与反面加进伪计数，后验宽度以 $1/\sqrt{n}$ 收缩。](../img/mdl-prob-beta-posterior.svg)
:label:`fig_mdl-prob-beta-posterior`

### 每个指数族的共轭性

乍一看，Beta 更新像是幸运的代数巧合。事实上，它是指数族的普遍性质：每个指数族都有共轭先验，而更新它永远等价于把充分统计量加上。

**命题（共轭先验）。***考虑似然
:eqref:`eq_mdl-exp_family` 及其自然参数上的先验*

$$
p(\boldsymbol\eta) \propto \exp\bigl(\boldsymbol\nu^\top\boldsymbol\eta - \kappa\,A(\boldsymbol\eta)\bigr),
$$
:eqlabel:`eq_mdl-exp_family_conjugate`

*其中 $\boldsymbol\nu\in\mathbb R^d$ 与 $\kappa\in\mathbb R$ 的选取使密度可归一化。在 $n$ 个独立观测
$\mathbf x_1,\dots,\mathbf x_n$ 之后，后验保持完全相同的形式，
$\boldsymbol\nu$ 更新为 $\boldsymbol\nu+\sum_i T(\mathbf x_i)$，
$\kappa$ 更新为 $\kappa+n$。*

**证明。**舍弃与 $\boldsymbol\eta$ 无关的因子，似然贡献
$\exp\bigl(\boldsymbol\eta^\top\sum_i T(\mathbf x_i)-nA(\boldsymbol\eta)\bigr)$。
与先验相乘，把指数在一行内合并：

$$
e^{\boldsymbol\nu^\top\boldsymbol\eta-\kappa A(\boldsymbol\eta)}\cdot
e^{\boldsymbol\eta^\top\sum_iT(\mathbf x_i)-nA(\boldsymbol\eta)}
= e^{(\boldsymbol\nu+\sum_iT(\mathbf x_i))^\top\boldsymbol\eta-(\kappa+n)A(\boldsymbol\eta)} .
$$

把这个乘积归一化即得后验，因此后验属于同一族，参数更新为 $\boldsymbol\nu+\sum_i T(\mathbf x_i)$
与 $\kappa+n$。$\blacksquare$

先验的参数 $\boldsymbol\nu$ 与 $\kappa$ 称为*超参数*（hyperparameters），其行为如同*伪数据*：$\boldsymbol\nu$ 充当充分统计量的先验和，$\kappa$ 充当先验样本量
:cite:`Bishop.2006`。对伯努利硬币，这个先验以 logit $\eta=\log\frac{\theta}{1-\theta}$ 写出；从 $\eta$ 换元到 $\theta$ 把它变成 $\mathrm{Beta}(\nu,\kappa-\nu)$，而一般更新 $\nu\to\nu+x$、$\kappa\to\kappa+n$ 复现了 Beta 更新
$a\to a+x$、$b\to b+n-x$。Exercise
:exref:`ex_mdl-distributions-conjugate-recipe` 完整演算这一变量替换，包括其雅可比行列式。

### Gamma–Poisson 与 Dirichlet–Multinomial
:label:`subsec_mdl-other-conjugate-pairs`

另外两个广泛使用的共轭对遵循同一模式，一个用于事件发生率，一个用于词或类别上的分类概率。作为速率 $\lambda$ 的函数，$n$ 个泊松计数 $x_1,\dots,x_n$ 的似然正比于 $\lambda^{\sum_i x_i}e^{-n\lambda}$。与之匹配的共轭先验是形状 $a>0$、速率 $b>0$ 的 *Gamma* 分布，其密度为
$\mathrm{Gamma}(\lambda\mid a,b)=\frac{b^a}{\Gamma(a)}\lambda^{a-1}e^{-b\lambda}$（$\lambda>0$，均值 $a/b$）。先验与似然相乘得后验
$\mathrm{Gamma}\bigl(a+\sum_i x_i,\ b+n\bigr)$，所以先验编码了铺在 $b$ 个假想时间周期上的 $a$ 个假想事件。Exercise
:exref:`ex_mdl-distributions-conjugate-recipe` 直接从一般命题推导出这一对。

要把 Beta 先验从两个结果推广到 $K$ 个类别，我们使用 *Dirichlet* 分布，它是概率向量 $\mathbf p$（满足 $p_k\ge0$、$\sum_k p_k=1$）上的密度。取集中参数 $a_k>0$，其密度为

$$
\mathrm{Dir}(\mathbf p\mid\mathbf a)=\frac{\Gamma(\sum_ka_k)}{\prod_k\Gamma(a_k)}\prod_{k=1}^K p_k^{a_k-1},
$$

其均值为 $\mathbb{E}[p_k]=a_k/\sum_j a_j$，并在 $K=2$ 时退化为 Beta 分布。观测到类别计数 $x_1,\dots,x_K$ 给出正比于 $\prod_k p_k^{x_k}$ 的似然，所以后验是
$\mathrm{Dir}(\mathbf a+\mathbf x)$：每个类别的观测计数被加到其伪计数上。

为看清这在实践中的意义，假设一个三词词表产生计数 $(3,0,1)$。极大似然估计 $(0.75,0,0.25)$ 给未见过的第二个词赋零概率，这会让任何将来包含该词的文档显得不可能。在 $\mathbf p$ 上加均匀先验
$\mathrm{Dir}(1,1,1)$ 得后验 $\mathrm{Dir}(4,1,2)$，其均值为
$(4/7,1/7,2/7)\approx(0.571,0.143,0.286)$。归一化前给每个计数加一，即所谓的*加一平滑*（add-one smoothing），正是这个 Dirichlet 先验下的后验均值；:numref:`sec_mdl-naive_bayes` 中的朴素贝叶斯分类器用的是两类情形。

闭式后验是例外而非常规：在共轭对之外，贝叶斯推断需要数值近似
（:numref:`sec_mdl-bayesian-computation`）。不过在着手它之前，我们需要先回答一个关于点估计的更基本的问题。从 13 次投掷我们得到 $9/13$，一个没有误差条的数字：$9/13$ 距真实偏差可能有多远，13 次中 11 次正面的硬币与 9 次正面的真的不同吗？:numref:`sec_mdl-statistics` 将处理这些问题。

## 小结

目录中几乎每个分布都具有指数族形式
$h(\mathbf x)\exp(\boldsymbol\eta^\top T(\mathbf x)-A(\boldsymbol\eta))$，
其中数据与参数只通过内积
$\boldsymbol\eta^\top T(\mathbf x)$ 相互作用，而在固定平均统计量的约束下最大化熵恰好产生这个形式。对对数配分函数 $A$ 求导生成矩：$\nabla A$ 是 $T$ 的均值，$\nabla^2 A$ 是其协方差，这立即证明 $A$ 是凸的。因此，极大似然是一个把模型的期望充分统计量匹配到其样本均值的凸优化问题，只要该样本均值可达到就存在有限解。把指数族与其规范联系配对，得到一个梯度永远是输入乘以（预测减观测）的广义线性模型，统一了线性、逻辑斯谛、softmax 与泊松回归，同时解释了为什么 probit 这类非规范联系表现不同。softmax 作为分类分布族的均值映射浮现（也来自 Gumbel 噪声与 Boltzmann 分布）。最后，每个指数族都有共轭先验，更新它只需把充分统计量加上；对硬币，$\mathrm{Beta}(a,b)$ 为后验均值贡献 $a$ 和 $b$ 个伪计数，为众数贡献 $a-1$ 和 $b-1$ 个。

## 习题

1. **指数赛跑。**设 $X_1,\dots,X_m$ 相互独立且 $X_i\sim\mathrm{Exp}(\lambda_i)$，例如 $m$ 条独立事件流中下一次事件的等待时间。
    1. 证明 $\min_i X_i\sim\mathrm{Exp}\bigl(\sum_i\lambda_i\bigr)$。
    1. 证明第 $j$ 条流最先触发的概率为
       $P\bigl(X_j=\min_i X_i\bigr)=\lambda_j/\sum_i\lambda_i$。
    1. 设 $V_1,\dots,V_K$ 是独立的 $\mathrm{Exp}(1)$ 变量，$\mathbf z\in\mathbb R^K$ 是 logits 向量。利用 (b) 证明
       $\operatorname{argmax}_k\,(z_k-\log V_k)$ 按 softmax 概率 :eqref:`eq_mdl-exp_family_softmax` 分布。因为
       $-\log V_k$ 服从标准 Gumbel 分布，这是“Gumbel 噪声给出 softmax”的第二种证明。
   :exlabel:`ex_mdl-distributions-exponential-races`

1. **整数上的最大熵。**考虑 $\{0,1,2,\dots\}$ 上均值为固定 $m>0$ 的分布
   $(p_0,p_1,p_2,\dots)$。
    1. 用拉格朗日乘子
       （:numref:`subsec_mdl-lagrange-multipliers`）在约束
       $\sum_k p_k=1$ 与 $\sum_k k\,p_k=m$ 下最大化 Shannon 熵 $H[p]=-\sum_k p_k\log p_k$。证明驻点是几何分布 $p_k=(1-r)\,r^k$，并用 $m$ 表示 $r$。
    1. 对相对于 $h(k)=1/k!$ 的熵
       $H_h[p]=-\sum_k p_k\log\bigl(p_k/h(k)\bigr)$ 重复该推导，证明驻点是 $\mathrm{Poisson}(m)$。
    1. 在 $m=4$ 处数值计算两个分布的 Shannon 熵。哪个更大？为什么必然如此？比较两个分布下的
       $P(X\ge15)$。基础测度的选择对大计数编码了哪种假设？
    1. 拉格朗日函数的驻点未必是最大值。用最大熵命题证明 (a) 与 (b) 的两个分布是全局最大化子，方法是把每一个表示为其均值等于 $m$ 的指数族成员。
   :exlabel:`ex_mdl-distributions-max-entropy-integers`

1. **来自对数配分函数的矩。**矩性质
   :eqref:`eq_mdl-exp_family_moment` 及其二阶形式
   $\nabla^2A=\textrm{Cov}(T)$ 把矩的计算化为求导。
    1. 对泊松分布，$A(\eta)=e^\eta$。从 $A$ 推出均值和方差。$A$ 的哪个性质使二者相等？
    1. 对 Gaussian，自然参数是 $\eta_1=\mu/\sigma^2$
       与 $\eta_2=-1/(2\sigma^2)$。证明
       $A=-\eta_1^2/(4\eta_2)-\frac12\log(-2\eta_2)$，并对其求导以恢复
       $\mathbb{E}[x]$、$\mathbb{E}[x^2]$、$\textrm{Var}(x)$ 与
       $\textrm{Cov}(x,x^2)$。
    1. 位置 $\mu$ 固定、尺度为 $b$ 的拉普拉斯分布有充分统计量 $T(x)=|x-\mu|$。把它写成
       :eqref:`eq_mdl-exp_family` 的形式，并用 $A$ 计算
       $\mathbb{E}\,|x-\mu|$ 与 $\textrm{Var}|x-\mu|$。把结果与拉普拉斯方差 $2b^2$ 核对。
    1. 对 $n$ 个 Gaussian 观测，写出两个矩匹配方程
       $\nabla A(\hat{\boldsymbol\eta})=\bar T$，并解出 $\hat\mu$ 与 $\hat\sigma^2$。$n=1$ 时会怎样？把你的答案与“$\bar T$ 必须是可达到的均值”这一条件联系起来。
   :exlabel:`ex_mdl-distributions-log-partition-moments`

1. [code] **Probit 与 logit。**对分数差为
   $m=z_1-z_2$ 的两个类别，logit 模型给出 $P(y=1)=\operatorname{sigmoid}(m)$，而噪声尺度为 $s$ 的 probit 模型给出
   $P(y=1)=\Phi\bigl(m/(\sqrt2\,s)\bigr)$。
    1. 证明两个独立标准 Gumbel 变量之差的 CDF 为 $\operatorname{sigmoid}(x)$。标准 Gumbel
       分布的方差为 $\pi^2/6$。求使 CDF 为 $\operatorname{sigmoid}(cx)$ 的分布方差为 $1$（与标准 Gaussian 相同）的尺度 $c$。
    1. 数值求出最小化
       $\max_x|\operatorname{sigmoid}(cx)-\Phi(x)|$ 的尺度 $c$，以及这个最大值的取值。为什么这个尺度比 (a) 的小？
    1. 一个类别 2 的样本落在决策边界的错误一侧，$m>0$。证明在 logit 模型下其负对数似然
       $-\log\operatorname{sigmoid}(-m)$ 位于
       $m$ 与 $m+e^{-m}$ 之间，且它关于 $m$ 的导数小于 1。利用界
       $\frac{x}{1+x^2}\,\phi(x)\le1-\Phi(x)\le\frac{\phi(x)}{x}$（$x>0$）
       证明在 probit 模型下其负对数似然
       $-\log\Phi\bigl(-m/(\sqrt2\,s)\bigr)$ 按
       $m^2/(4s^2)$ 增长，且其导数关于 $m$ 线性增长。
    1. 抽取类别 1 的 100 个输入 $x\sim\mathcal N(1,1)$ 和类别 2 的 100 个输入
       $x\sim\mathcal N(-1,1)$，并令 $m=wx+b$。在两个模型下用极大似然拟合 $(w,b)$。然后加入三个标为类别 2 的样本
       $x=6$，再拟合一次。对每个模型，计算带有这些错标样本时的斜率 $w$ 与不带它们时的斜率之比，并结合 (c) 解释两个模型的差别。
       用数值稳定的例程（如
       `scipy.special.log_ndtr`）计算 $\log\Phi$。
   :exlabel:`ex_mdl-distributions-probit-logit`

1. **极小分类族。** ● 把类别结果编码为独热向量 $\mathbf x\in\{0,1\}^K$，类别概率
   $\mathbf p=\mathrm{softmax}(\mathbf z)$，写成指数族
   $T(\mathbf x)=\mathbf x$、自然参数 $\mathbf z$、
   $A(\mathbf z)=\log\sum_ke^{z_k}$。
    1. 计算 $\nabla^2 A(\mathbf z)$，证明它等于独热向量 $\mathbf x$ 的协方差
       $\operatorname{diag}(\mathbf p)-\mathbf p\mathbf p^\top$。每个独热向量满足
       $\mathbf x\mathbf x^\top=\operatorname{diag}(\mathbf x)$。证明
       $\nabla^2A(\mathbf z)\,\mathbf 1=\mathbf 0$，且数据集负对数似然的梯度在每个 $\mathbf z$ 处都与 $\mathbf 1$ 正交。小步长的梯度下降从起点 $\mathbf z_0$ 出发在 logits 上运行，且每个类别都在数据中出现。梯度下降永远不会改变 $\mathbf z$ 的哪个函数？因此它会逼近哪个极小值点？
    1. 固定 $z_K=0$。这给出一个极小表示，其中
       $\boldsymbol\eta=(z_1,\dots,z_{K-1})$、
       $T(\mathbf x)=(x_1,\dots,x_{K-1})$。证明只要每个 $p_k>0$，$\nabla^2A(\boldsymbol\eta)$
       就正定。给定类别计数
       $n_1,\dots,n_K$，解矩匹配条件
       $\nabla A(\hat{\boldsymbol\eta})=\bar T$ 求极大似然的
       $\hat{\boldsymbol\eta}$。当某个类别 $n_k=0$ 时会怎样？
   :exlabel:`ex_mdl-distributions-minimal-categorical`

1. [code] **泊松回归。** ● 计数的广义线性模型把泊松的自然参数取为特征的仿射函数：$y_i\mid\mathbf x_i\sim\mathrm{Poisson}(e^{\eta_i})$，其中
   $\eta_i=\mathbf w^\top\mathbf x_i+b$。
    1. 用负对数似然 :eqref:`eq_mdl-exp_family_nll` 把损失写成 $(\mathbf w,b)$ 的函数，并计算其梯度和 Hessian。证明损失是凸的。零梯度对拟合均值
       $\hat m_i=e^{\hat\eta_i}$ 施加了哪些方程？
    1. 生成 $n=1000$ 个样本，$\mathbf x_i\sim\mathcal N(\mathbf 0,\mathbf I_2)$、
       $\mathbf w=(-0.3,1.0)$、$b=0.5$。从零出发，用牛顿法拟合
       $\mathbf u=(\mathbf w,b)$——即对损失 $L$ 重复步
       $\mathbf u\leftarrow\mathbf u-\bigl(\nabla^2L(\mathbf u)\bigr)^{-1}\nabla L(\mathbf u)$——并在解处核对 (a) 的方程。
    1. 把每个速率乘以一个独立的 $g_i\sim\mathrm{Gamma}(1,1)$（均值为 $1$），使计数变得过散，而其条件均值保持 $e^{\eta_i}$。把泊松模型分别拟合到 $200$
       个这样的数据集和 $200$ 个不带乘子的数据集。比较各数据集间估计的均值和标准差，并用 (a) 的方程解释均值的这种行为。
   :exlabel:`ex_mdl-distributions-poisson-regression`

1. **来自自然参数的共轭先验。** ● 对标量自然参数 $\eta$，共轭先验
   :eqref:`eq_mdl-exp_family_conjugate` 读作
   $p(\eta)\propto\exp\bigl(\nu\,\eta-\kappa\,A(\eta)\bigr)$，而 $n$
   个观测通过 $\nu\to\nu+\sum_i T(x_i)$ 与
   $\kappa\to\kappa+n$ 更新它。
    1. 对泊松分布，$\eta=\log\lambda$、$A(\eta)=e^\eta$。从 $\eta$
       换元到 $\lambda$（包括雅可比行列式），证明 $\lambda$ 上的先验是 Gamma 分布。指出其形状与速率，并核对该更新复现
       :numref:`subsec_mdl-other-conjugate-pairs` 的 Gamma 后验。
    1. 对伯努利，$\eta=\log\frac{\theta}{1-\theta}$、
       $A(\eta)=\log(1+e^\eta)$。证明 $\theta$ 上的先验是
       $\mathrm{Beta}(\nu,\kappa-\nu)$，并求出使其可归一化的 $(\nu,\kappa)$ 取值。
    1. 取 logit 上的平坦先验 $\nu=\kappa=0$。它在 $\theta$ 上诱导哪个密度？该密度可归一化吗？在 $n$ 次投掷 $x$ 次正面之后，后验何时可归一化？其均值是多少？把它与 $\theta$ 上均匀先验
       $\mathrm{Beta}(1,1)$ 下 :eqref:`eq_mdl-beta_posterior`
       的后验均值比较。这个比较对“平坦先验”这一说法说明了什么？
   :exlabel:`ex_mdl-distributions-conjugate-recipe`

[Discussions](https://d2l.discourse.group/t/36862)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §36.4]{.kicker}

指数族：充分统计量、累积量、最大熵与共轭性<br>**规范形式 $h(\mathbf{x})\exp(\boldsymbol{\eta}^\top T(\mathbf{x}) - A(\boldsymbol{\eta}))$ · 最大熵 · $\nabla A = \mathbb{E}[T]$ 与 $\nabla^2 A = \mathrm{Cov}(T)$ · GLM · softmax 起源 · 共轭先验**
:::
:::

::: {.slide title="四个回归、四个损失、一个梯度"}
[Motivation]{.kicker}

::: {.cols .vc}
::: {.col}
$$\nabla_{\mathbf{W}} \mathcal{L} = \mathbf{x}\bigl(\text{prediction} - \text{observation}\bigr)^\top$$

- **一条普适的训练规则：**线性、逻辑斯谛、softmax 与泊松回归都共享完全相同的梯度公式，因为它们的目标分布都属于**指数族**。
- **规范形式的四个回报：**累积量导数（$\nabla A = \mathbb{E}[T]$、$\nabla^2 A = \mathrm{Cov}(T)$）、凸的矩匹配 MLE、最大熵，以及加性共轭先验。
:::

::: {.col .fig}
@fig:ch36-prob-four-regressions
:::
:::
:::

::: {.slide title="把伯努利改写成指数形式"}
[How Log-Odds and Softplus Emerge]{.kicker}

::: {.cols .vc}
::: {.col}
$$\log P(X = x) = x\underbrace{\log\frac{p}{1 - p}}_{\eta} - \underbrace{\log(1 + e^\eta)}_{A(\eta)}$$

- **自然参数（logit）：**$\eta = \log\frac{p}{1-p} \in \mathbb{R}$，由逻辑斯谛 sigmoid $p = \mathrm{sigmoid}(\eta) = (1 + e^{-\eta})^{-1}$ 逆转。
- **对数配分函数（softplus）：**$A(\eta) = -\log(1-p) = \log(1 + e^\eta)$ 使 $P(X = x) = \exp(\eta x - A(\eta))$ 归一化。
:::

::: {.col .fig}
@fig:ch36-prob-bernoulli-logit
:::
:::
:::

::: {.slide title="规范的指数族"}
[General Definition & Sufficient Statistics]{.kicker}

::: {.cols .vc}
::: {.col}
$$p(\mathbf{x} \mid \boldsymbol{\eta}) = h(\mathbf{x})\,\exp\bigl(\boldsymbol{\eta}^\top T(\mathbf{x}) - A(\boldsymbol{\eta})\bigr)$$

- **四个构件：**无参数的基础测度 $h(\mathbf{x}) \ge 0$、充分统计量 $T(\mathbf{x}) \in \mathbb{R}^d$、自然参数 $\boldsymbol{\eta} \in \mathbb{R}^d$，以及对数配分归一化常数 $A(\boldsymbol{\eta}) = \log \int h(\mathbf{x})e^{\boldsymbol{\eta}^\top T(\mathbf{x})}\,d\mathbf{x}$。
- **为什么 $T(\mathbf{x})$ 是充分的：**对 $n$ 个 i.i.d. 样本，$\boldsymbol{\eta}$ 仅通过固定规模的和 $\sum_{i=1}^n T(\mathbf{x}_i)$ 与数据集相互作用。
:::

::: {.col .fig}
@fig:ch36-prob-exp-anatomy
:::
:::
:::

::: {.slide title="指数族成员目录"}
[Unifying Discrete and Continuous Distributions]{.kicker}

下表每一行都写的是 $p(\mathbf{x} \mid \boldsymbol{\eta}) = h(\mathbf{x})\exp(\boldsymbol{\eta}^\top T(\mathbf{x}) - A(\boldsymbol{\eta}))$：

| 分布 | 基础测度 $h(\mathbf{x})$ | 充分统计量 $T(\mathbf{x})$ | 自然参数 $\boldsymbol{\eta}$ | 对数配分 $A(\boldsymbol{\eta})$ |
| :--- | :--- | :--- | :--- | :--- |
| **$\mathrm{Bernoulli}(p)$** | $1$ | $x \in \{0, 1\}$ | $\log\frac{p}{1-p}$ | $\log(1 + e^\eta)$ |
| **$\mathrm{Binomial}(n, p)$**（$n$ 固定） | $\binom{n}{x}$ | $x \in \{0, \dots, n\}$ | $\log\frac{p}{1-p}$ | $n\log(1 + e^\eta)$ |
| **$\mathrm{Poisson}(\lambda)$** | $1/k!$ | $k \in \{0, 1, \dots\}$ | $\log \lambda$ | $e^\eta$ |
| **$\mathrm{Categorical}(\mathbf{p})$** | $1$ | 独热 $\mathbf{y} \in \{0, 1\}^K$ | Logits $\mathbf{z} \in \mathbb{R}^K$ | $\log \sum_{k=1}^K e^{z_k}$ |
| **$\mathrm{Exp}(\lambda)$** | $\mathbf{1}_{x \ge 0}$ | $x$ | $-\lambda < 0$ | $-\log(-\eta)$ |
| **$\mathcal{N}(\mu, \sigma^2)$** | $1/\sqrt{2\pi}$ | $(x,\ x^2)^\top$ | $\left(\frac{\mu}{\sigma^2},\ -\frac{1}{2\sigma^2}\right)^\top$ | $-\frac{\eta_1^2}{4\eta_2} - \frac{1}{2}\log(-2\eta_2)$ |
| **$\mathrm{Laplace}(\mu, b)$**（$\mu$ 固定） | $1$ | $\|x - \mu\|$ | $-1/b < 0$ | $\log(-2/\eta)$ |
:::

::: {.slide title="什么在指数族之外？"}
[Moving Support & Heavy-Tailed Non-Convexity]{.kicker}

::: {.cols .vc}
::: {.col}
- **移动的支撑集（$\mathrm{Unif}(0, \theta)$）：**由于支撑集 $[0, \theta]$ 依赖于 $\theta$，MLE 是样本极值 $\hat{\theta}_{\mathrm{MLE}} = \max_i x_i$ 而非矩匹配的平均。
- **代数的重尾（Student's $t_\nu(\mu)$）：**乘积 $\prod_{i=1}^n \bigl(1 + (x_i-\mu)^2/\nu\bigr)^{-(\nu+1)/2}$ 没有固定规模的充分统计量（Pitman–Koopman–Darmois 定理），使其 NLL **非凸**且有多个局部极小。
:::

::: {.col .fig .big}
@fig:ch36-prob-outside-exp
:::
:::
:::

::: {.slide title="Jaynes 的灌铅骰子与最大熵"}
[Where the Exponential Form Comes From]{.kicker}

::: {.cols .vc}
::: {.col}
- **Shannon 熵**度量平均惊喜度（单位 nat）：
  $$H[p] = -\sum_{k=1}^K p_k \log p_k \quad (\text{fair die: } H = \log 6 \approx 1.792)$$
- **Jaynes 的谜题：**一枚六面骰的平均点数 $\mathbb{E}[k] = 4.5$ 而非 $3.5$。把质量 $1/2$ 放在 $\{3, 6\}$ 上可达到均值 $4.5$，但假设了面 $\{1, 2, 4, 5\}$ 不可能出现（$H = \log 2 \approx 0.693$）。
- **最大熵原理：**匹配 $\mathbb{E}[k] = 4.5$ 的最不武断的分布是**指数倾斜**：
  $$p_k = \frac{e^{\eta k}}{\sum_{j=1}^6 e^{\eta j}}, \quad \eta \approx 0.371 \quad (H \approx 1.614)$$
:::

::: {.col .fig}
@fig:mdl-prob-maxent-die
:::
:::
:::

::: {.slide title="用二分法求最大熵倾斜"}
[Monotonicity of the Mean Statistic]{.kicker}

平均点数 $\sum_k k\,p_k(\eta)$ 随 $\eta$ 严格递增（导数 $\mathrm{Var}_\eta(k) > 0$），所以 50 步二分即得 $\eta \approx 0.371$：

@mdl-exponential-family-entropy-and-a-loaded-die

::: {.d2l-note}
**最小的熵牺牲：**指数倾斜只交出 $\log 6 - 1.614 \approx 0.18\text{ nats}$ 的熵就把均值从 $3.5$ 移到 $4.5$，而 $\{3, 6\}$ 上的两点分布损失了 $1.10\text{ nats}$。
:::
:::

::: {.slide title="Gibbs 不等式：KL 散度非负"}
[One Tangent Line Proves Global Optimality]{.kicker}

::: {.cols .vc}
::: {.col}
$$D_{\mathrm{KL}}(q \| p) = \sum_{\mathbf{x}:\,q(\mathbf{x}) > 0} q(\mathbf{x})\log\frac{q(\mathbf{x})}{p(\mathbf{x})} \ge 0$$

- **切线证明（$\log u \le u - 1$）：**代入 $u = p(\mathbf{x})/q(\mathbf{x})$ 得 $-D_{\mathrm{KL}}(q \| p) \le \sum_{q>0} q(\mathbf{x})\bigl(\frac{p(\mathbf{x})}{q(\mathbf{x})} - 1\bigr) = \sum_{q>0} p(\mathbf{x}) - 1 \le 0$。
- **唯一性：**等式 $\log u = u - 1$ 仅在 $u = 1$ 处成立，迫使处处 $p(\mathbf{x}) = q(\mathbf{x})$。
:::

::: {.col .fig}
@fig:ch36-prob-gibbs-tangent
:::
:::
:::

::: {.slide title="最大熵定理及其推论"}
[Why Every Moment-Constrained MaxEnt Distribution Is Exponential Family]{.kicker}

定义相对于基础测度 $h(\mathbf{x})$ 的熵为 $H_h[q] = -\sum_{\mathbf{x}} q(\mathbf{x})\log\frac{q(\mathbf{x})}{h(\mathbf{x})}$。

**命题（最大熵）：**设 $p(\mathbf{x}) = h(\mathbf{x})\exp(\boldsymbol{\eta}^\top T(\mathbf{x}) - A(\boldsymbol{\eta}))$，并设 $q$ 是*任意*匹配其均值统计量的分布，$\mathbb{E}_q[T(\mathbf{x})] = \mathbb{E}_p[T(\mathbf{x})]$。则：

$$H_h[q] = H_h[p] - D_{\mathrm{KL}}(q \| p) \le H_h[p] \qquad (\text{with equality iff } q = p)$$

- **两行证明：**拆分 $\log\frac{q}{h} = \log\frac{q}{p} + \log\frac{p}{h}$。第一个和是 $-D_{\mathrm{KL}}(q \| p) \le 0$。因为 $\log\frac{p}{h} = \boldsymbol{\eta}^\top T(\mathbf{x}) - A(\boldsymbol{\eta})$ 关于 $T$ 线性，第二个和只通过受约束的均值依赖 $q$：$-\boldsymbol{\eta}^\top\mathbb{E}_q[T] + A(\boldsymbol{\eta}) = -\boldsymbol{\eta}^\top\mathbb{E}_p[T] + A(\boldsymbol{\eta}) = H_h[p]$。$\blacksquare$
- **著名推论：**
  - **无约束（$T \equiv 0$，$K$ 个结果上 $h \equiv 1$）：**均匀分布（$H = \log K$）。
  - **$\mathbb{R}$ 上固定均值 $\mu$ 与方差 $\sigma^2$（$T(x) = (x, x^2)$，$h \equiv 1$）：**Gaussian $\mathcal{N}(\mu, \sigma^2)$。
  - **$\{0, 1, 2, \dots\}$ 上固定均值 $m$（$T(k) = k$）：**$h(k) = 1/k!$ 时为 $\mathrm{Poisson}(m)$，$h(k) = 1$ 时为 $\mathrm{Geometric}$。
:::

::: {.slide title="矩性质：A(η) 的导数"}
[Cumulant Generation & Convexity]{.kicker}

::: {.cols .vc}
::: {.col}
$$\nabla_{\boldsymbol{\eta}} A(\boldsymbol{\eta}) = \mathbb{E}\bigl[T(\mathbf{x})\bigr], \qquad \nabla_{\boldsymbol{\eta}}^2 A(\boldsymbol{\eta}) = \mathrm{Cov}\bigl(T(\mathbf{x})\bigr) \succeq \mathbf{0}$$

- **用求导生成矩：**对 $A(\boldsymbol{\eta}) = \log \int h(\mathbf{x})e^{\boldsymbol{\eta}^\top T(\mathbf{x})}\,d\mathbf{x}$ 求一次导得 $T(\mathbf{x})$ 的均值；求两次导得其协方差矩阵。
- **普适的凸性：**由于每个协方差矩阵都半正定，$A(\boldsymbol{\eta})$ 与负对数似然关于 $\boldsymbol{\eta}$ **总是凸的**。
:::

::: {.col .fig}
@fig:ch36-prob-cumulant-derivs
:::
:::
:::

::: {.slide title="用自动微分计算矩"}
[Analytical & Autograd Verification]{.kicker}

- **伯努利（$A(\eta) = \log(1 + e^\eta)$）：**$A'(\eta) = \mathrm{sigmoid}(\eta) = p$，$A''(\eta) = \mathrm{sigmoid}(\eta)(1 - \mathrm{sigmoid}(\eta)) = p(1 - p)$。
- **泊松（$A(\eta) = e^\eta$，$\eta = \log\lambda$）：**由于 $e^\eta$ 的导数是它自己，$A'(\eta) = A''(\eta) = e^\eta = \lambda$，一行解释了泊松均值为何等于方差。
:::

::: {.slide title="用自动微分计算矩（续）"}
[Analytical & Autograd Verification]{.kicker}

@distributions-exp-family
:::

::: {.slide title="作为凸矩匹配的极大似然"}
[Global Optimization of the Log-Likelihood]{.kicker}

::: {.cols .vc}
::: {.col}
- 对 $n$ 个 i.i.d. 观测 $\mathbf{x}_1, \dots, \mathbf{x}_n$，负对数似然（NLL）关于 $\boldsymbol{\eta}$ 是凸的：
  $$\mathcal{L}(\boldsymbol{\eta}) = n\,A(\boldsymbol{\eta}) - \boldsymbol{\eta}^\top \sum_{i=1}^n T(\mathbf{x}_i) - \sum_{i=1}^n \log h(\mathbf{x}_i)$$
- **矩匹配最优性条件（$\nabla_{\boldsymbol{\eta}} \mathcal{L} = \mathbf{0}$）：**
  $$\nabla A(\hat{\boldsymbol{\eta}}) = \bar{T} = \frac{1}{n}\sum_{i=1}^n T(\mathbf{x}_i)$$
- **硬币（$9/13$ 次正面）：**$\mathrm{sigmoid}(\hat{\eta}) = \frac{9}{13} \implies \hat{\eta} = \log\frac{9}{4} \approx 0.811$。在 $\hat{\eta}$ 处，平均 NLL 等于拟合硬币的熵（$0.617\text{ nats/flip}$）。
:::

::: {.col .fig}
@fig:mdl-prob-log-partition
:::
:::
:::

::: {.slide title="边界发散与冗余 logits"}
[When Moment Matching Has No Finite or Unique Solution]{.kicker}

::: {.cols .vc}
::: {.col}
- **不可达到的边界均值（$13/13$ 次正面）：**由于 $\mathrm{sigmoid}(\eta) \in (0, 1)$ 是开区间，$\bar{T} = 1$ 没有有限解（$\hat{\eta} \to +\infty$，与不带权重衰减的线性可分逻辑斯谛回归如出一辙）。
- **非极小的 softmax logits：**由于独热坐标之和为 $\mathbf{1}^\top \mathbf{y} = 1$，平移 $\mathbf{z} \to \mathbf{z} + c\mathbf{1}$ 不改变概率——`logsumexp`（$c = \max_k z_k$）正是利用这一点防止溢出。
:::

::: {.col .fig .big}
@fig:ch36-prob-boundary-minimal
:::
:::
:::

::: {.slide title="广义线性模型与规范联系"}
[Why Every Standard Loss Has Gradient Input × (Prediction − Target)]{.kicker}

::: {.cols .vc}
::: {.col}
$$\nabla_{\mathbf{W}}\bigl(-\log p(y \mid \mathbf{x})\bigr) = \mathbf{x}\,\bigl(\boldsymbol{\mu}(\mathbf{x}) - T(y)\bigr)^\top$$

- **规范联系（$\boldsymbol{\eta} = \mathbf{W}^\top\mathbf{x}$）：**经由 $\nabla_{\boldsymbol{\eta}} A(\boldsymbol{\eta}) = \boldsymbol{\mu}(\mathbf{x})$ 的链式法则对每个指数族损失都给出输入乘以预测误差。
- **四个 GLM 输出头：**恒等 $\eta$（线性回归）、$\mathrm{sigmoid}(\eta)$（逻辑斯谛）、$\mathrm{softmax}(\boldsymbol{\eta})$（多分类）与 $e^\eta$（泊松计数回归）。
:::

::: {.col .fig}
@fig:ch36-prob-glm-head
:::
:::
:::

::: {.slide title="softmax 的起源：带噪声的效用与 Gumbel-Max"}
[Discrete Choice Theory & Exact Categorical Sampling]{.kicker}

假设决策者选取噪声扰动后分数最高的类别 $y = \operatorname{argmax}_{k \in \{1,\dots,K\}}(z_k + \epsilon_k)$：

- **为什么 Gaussian 噪声（$\epsilon_k \sim \mathcal{N}(0, s^2)$）在 $K > 2$ 时失灵：****probit** 模型 $P(y=1) = \Phi\!\left(\frac{z_1 - z_2}{\sqrt{2}s}\right)$ 在 $K \ge 3$ 时就需要一个没有闭式的 $(K-1)$ 维数值积分。
- **命题（Gumbel 噪声给出 softmax）：**若 $\epsilon_1, \dots, \epsilon_K$ 是 CDF 为 $G(t) = \exp(-e^{-t})$ 的 i.i.d. 标准 **Gumbel** 变量，则 $z_j + \epsilon_j$ 的 CDF 为 $\exp(-e^{z_j}e^{-t})$。对获胜分数 $t = z_k + \epsilon_k$ 积分，取 $S = \sum_{j=1}^K e^{z_j}$、$v = e^{-t}$，积分可解析闭 合：
  $$P\Bigl(\operatorname*{argmax}_j (z_j + \epsilon_j) = k\Bigr) = \int_{-\infty}^{\infty} e^{z_k}e^{-t}\exp(-Se^{-t})\,dt = e^{z_k}\int_0^{\infty} e^{-Sv}\,dv = \frac{e^{z_k}}{\sum_{j=1}^K e^{z_j}}$$
- **作为光滑最大值的 log-sum-exp：**获胜分数本身满足 $\max_j(z_j + \epsilon_j) \sim \mathrm{Gumbel}(\log \sum_j e^{z_j})$，而它关于 $\mathbf{z}$ 的梯度就是 softmax 向量。
:::

::: {.slide title="Gumbel-Max 技巧与温度缩放"}
[Three Converging Views of Softmax]{.kicker}

- **1. Gumbel-Max 采样器：**由于 $\operatorname{argmax}_k(z_k + T\epsilon_k) = \operatorname{argmax}_k(z_k/T + \epsilon_k)$，加上尺度 $T > 0$ 的 Gumbel 噪声再取 argmax，即从 $\mathrm{softmax}(\mathbf{z}/T)$ 精确采样。
- **2. 统计物理（Boltzmann 定律）：**在温度 $T$、状态能量 $E_k = -z_k$ 下，热平衡给出 $p_k \propto e^{-E_k/T} = e^{z_k/T}$（也是固定期望 logit $\sum_k p_k z_k$ 时的 MaxEnt 分布）。
- **3. Probit 与 logit 的尾部：**虽然 $|\mathrm{sigmoid}(1.7x) - \Phi(x)| < 0.01$，但在错标的离群点（$m \gg 0$）上，logit 损失线性增长（$\sim m$），而 probit 损失按平方增长（$\sim m^2/4s^2$）。
:::

::: {.slide title="Gumbel-Max 技巧与温度缩放（续）"}
[Three Converging Views of Softmax]{.kicker}

在 $\mathbf{z} = (2, 1, 0.1, -1)$、$T = 1$ 与 $T = 2$ 下各做 $10^5$ 次试验，验证 Gumbel-max 采样器：

@mdl-exponential-family-noisy-choices-and-gumbel-noise
:::

::: {.slide title="贝叶斯更新与 Beta 共轭先验"}
[From Point Estimates to Posterior Distributions]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathrm{Beta}(\theta \mid a, b) \cdot \theta^x(1-\theta)^{n-x} \propto \mathrm{Beta}(\theta \mid a + x,\ b + n - x)$$

- **加性伪计数：**先验参数 $(a, b)$ 充当虚拟的正面与反面，直接加到观测计数 $(x, n-x)$ 上。
- **均值与众数：**后验均值 $\frac{a+x}{a+b+n}$ 使用伪计数 $(a, b)$（在 $\mathrm{Beta}(1,1)$ 下给出拉普拉斯法则 $\frac{x+1}{n+2} = \frac{2}{3}$），而后验众数 $\frac{a+x-1}{a+b+n-2}$ 使用 $(a-1, b-1)$。
:::

::: {.col .fig}
@fig:ch36-prob-conjugate-add
:::
:::
:::

::: {.slide title="后验收缩与非共轭的网格先验"}
[Analytical Beta Updating vs. 1D Numerical Integration]{.kicker}

::: {.cols .vc}
::: {.col}
- **以 $1/\sqrt{n}$ 的速率收缩：**从 $\mathrm{Beta}(1, 1)$ 出发，$9/13$ 次正面得 $\mathrm{Beta}(10, 5)$（$\mathrm{sd} \approx 0.118$）；$90/130$ 次正面得 $\mathrm{Beta}(91, 41)$（$\mathrm{sd} \approx 0.040$，缩小约 $\sqrt{133/16} \approx 2.9\times$）。
- **非共轭先验（对数几率上 $\eta \sim \mathcal{N}(0, 1)$）：**经变量替换，$p(\theta) = \frac{\phi(\eta)}{\theta(1-\theta)}$ 不是 Beta 密度，但在一维，细网格可直接归一化 $p(\theta)P(x\mid\theta)$：

@!distributions-conjugate
:::

::: {.col .fig}
@fig:mdl-prob-beta-posterior
:::
:::
:::

::: {.slide title="普适共轭性与 Dirichlet 平滑"}
[General Exponential-Family Priors]{.kicker}

**命题（普适共轭先验）：**每个指数族似然 $p(\mathbf{x} \mid \boldsymbol{\eta}) = h(\mathbf{x})\exp(\boldsymbol{\eta}^\top T(\mathbf{x}) - A(\boldsymbol{\eta}))$ 都有由伪统计量和 $\boldsymbol{\nu} \in \mathbb{R}^d$ 与伪样本量 $\kappa > 0$ 参数化的共轭先验：

$$p(\boldsymbol{\eta} \mid \boldsymbol{\nu}, \kappa) \propto \exp\bigl(\boldsymbol{\nu}^\top \boldsymbol{\eta} - \kappa\,A(\boldsymbol{\eta})\bigr) \;\;\xrightarrow{n \text{ observations}}\;\; p(\boldsymbol{\eta} \mid \mathbf{x}_{1:n}) \propto \exp\!\left(\Bigl(\boldsymbol{\nu} + \sum_{i=1}^n T(\mathbf{x}_i)\Bigr)^\top \boldsymbol{\eta} - (\kappa + n)A(\boldsymbol{\eta})\right)$$

| 共轭对 | 先验密度 | 观测数据（$n$ 次抽取） | 后验更新 | 实际的 ML 应用 |
| :--- | :--- | :--- | :--- | :--- |
| **Beta–Binomial** | $\mathrm{Beta}(\theta \mid a, b)$ | $x$ 次正面，$n - x$ 次反面 | $\mathrm{Beta}(a + x,\ b + n - x)$ | 二分类准确率与 A/B 点击率 |
| **Gamma–Poisson** | $\mathrm{Gamma}(\lambda \mid a, b)$ | 总计数 $\sum_{i=1}^n x_i$ | $\mathrm{Gamma}(a + \sum_i x_i,\ b + n)$ | 到达率估计（$b$ 个窗口中的 $a$ 个事件） |
| **Dirichlet–Multinomial** | $\mathrm{Dir}(\mathbf{p} \mid \mathbf{a}) \propto \prod_{k=1}^K p_k^{a_k - 1}$ | 类别计数向量 $\mathbf{x}$ | $\mathrm{Dir}(\mathbf{a} + \mathbf{x})$ | **加一平滑：**计数 $(3,0,1)$ 加 $\mathrm{Dir}(\mathbf{1}) \to$ 均值 $(4/7, 1/7, 2/7) \ne 0$ |
:::

::: {.slide title="概念检查：累积量、GLM 与共轭性"}
[Check Your Understanding]{.kicker}

用三道题检验你对指数族的掌握：

1. **来自对数配分函数的矩：**指数分布 $\mathrm{Exp}(\lambda)$ 有 $T(x) = x$、自然参数 $\eta = -\lambda < 0$、$A(\eta) = -\log(-\eta)$。计算 $A'(\eta)$ 与 $A''(\eta)$ 以恢复 $\mathbb{E}[X]$ 与 $\mathrm{Var}(X)$。
2. **泊松 GLM 的梯度步：**规范联系的泊松回归模型（$\hat{\lambda} = e^\eta$，$\eta = \mathbf{w}^\top\mathbf{x}$）对输入 $\mathbf{x}$ 预测 $\hat{\lambda} = 3$，观测计数 $y = 5$。NLL 关于 $\eta$ 与 $\mathbf{w}$ 的梯度是什么？
3. **Dirichlet 加一平滑：**一个 4 词词表的观测计数为 $\mathbf{x} = (5, 0, 1, 0)$（$n = 6$）。MLE 概率向量与均匀 $\mathrm{Dir}(1, 1, 1, 1)$ 先验下的后验均值各是什么？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. $A'(\eta) = -\frac{1}{\eta} = \mathbf{\frac{1}{\lambda} = \mathbb{E}[X]}$，且 $A''(\eta) = \frac{1}{\eta^2} = \mathbf{\frac{1}{\lambda^2} = \mathrm{Var}(X)}$。
2. 由 $\nabla_\eta \mathcal{L} = \mu - T(y)$，关于 $\eta$ 的梯度是 **$3 - 5 = -2$**，关于 $\mathbf{w}$ 的是 **$-2\mathbf{x}$**（因此梯度下降会增大 $\eta$，把 $\hat{\lambda}$ 推向 $5$）。
3. $\hat{\mathbf{p}}_{\mathrm{MLE}} = (5/6, 0, 1/6, 0)$ 给未见过的词赋零概率。$\mathrm{Dir}(1,1,1,1)$ 的后验是 $\mathrm{Dir}(6, 1, 2, 1)$，后验均值为 **$(0.6, 0.1, 0.2, 0.1)$**。
:::
:::

::: {.slide title="小结：指数族"}
[Key Takeaways]{.kicker}

| 核心性质 | 数学表述 | 硬币 / 基准结果 | 深度学习意义 |
| :--- | :--- | :--- | :--- |
| **规范形式** | $p(\mathbf{x}\mid\boldsymbol{\eta}) = h(\mathbf{x})\exp(\boldsymbol{\eta}^\top T(\mathbf{x}) - A(\boldsymbol{\eta}))$ | Bernoulli：$\eta = \log\frac{p}{1-p}$，$A(\eta) = \log(1+e^\eta)$ | 统一 Bernoulli、Categorical、Gaussian、Poisson |
| **充分统计量** | $\prod_{i=1}^n p(\mathbf{x}_i\mid\boldsymbol{\eta}) \propto \exp(\boldsymbol{\eta}^\top \sum_i T(\mathbf{x}_i) - nA(\boldsymbol{\eta}))$ | 总正面数 $\sum_i x_i = 9$ 包含全部信息 | 把任意数据集压缩成固定规模的和 |
| **最大熵** | $H_h[q] = H_h[p] - D_{\mathrm{KL}}(q \| p) \le H_h[p]$，当 $\mathbb{E}_q[T]=\mathbb{E}_p[T]$ | 灌铅骰子（$\mathbb{E}=4.5$）：倾斜 $p_k \propto e^{0.371k}$ | 解释 Gaussian、泊松与 Boltzmann 的由来 |
| **累积量导数** | $\nabla A(\boldsymbol{\eta}) = \mathbb{E}[T(\mathbf{x})]$；$\nabla^2 A(\boldsymbol{\eta}) = \mathrm{Cov}(T(\mathbf{x})) \succeq \mathbf{0}$ | 泊松 $A(\eta) = e^\eta \implies \text{mean} = \text{var} = \lambda$ | 证明 $A(\boldsymbol{\eta})$ 与 NLL 全局凸 |
| **矩匹配与 GLM** | $\nabla A(\hat{\boldsymbol{\eta}}) = \bar{T}$；$\nabla_{\mathbf{W}}\mathcal{L} = \mathbf{x}(\boldsymbol{\mu}(\mathbf{x}) - T(y))^\top$ | $\mathrm{sigmoid}(\hat{\eta}) = 9/13$；$\bar{T} \in \{0, 1\}$ 时发散 | 跨损失普适的输出层梯度 |
| **softmax 与共轭性** | $\operatorname{argmax}_k(z_k + T\epsilon_k) \sim \mathrm{softmax}(\mathbf{z}/T)$；$\boldsymbol{\nu} \to \boldsymbol{\nu}+\sum_i T_i$ | $\mathrm{Beta}(1,1) \to \mathrm{Beta}(10,5)$，均值 $2/3$ | Gumbel-max 采样、温度与拉普拉斯平滑 |
:::
