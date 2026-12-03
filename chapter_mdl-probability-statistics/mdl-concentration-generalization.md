# 集中不等式
:label:`sec_mdl-concentration-generalization`

每当报告模型的测试精度时，我们报告的都是在有限样本上做的一次测量。在 :numref:`sec_mdl-statistics` 中，我们援引中心极限定理，为那次测量配上了误差棒 $\pm1.96\,\hat\sigma/\sqrt n$。这一高斯近似既方便又往往准确，但它只在 $n\to\infty$ 的极限下才精确，并且依赖于代入估计的标准差 $\hat\sigma$。此前在 :numref:`sec_mdl-random_variables` 中，我们见过一个在每个有限 $n$ 下无需任何近似就成立的界，即切比雪夫不等式，但事实证明它弱得令人痛苦。于是我们面临一个自然的问题：如果我们想要一个在实际拥有的样本量下成立、而且即使要求它几乎从不失效也仍然有用的保证，那么测试集误差究竟能偏离真值多远？

为了让这一差距具体化，考虑一个在 10,000 张测试图像上犯 830 个错误的分类器，其观测错误率为 8.3%。切比雪夫不等式把 $n$ 个独立抽样之均值偏离其均值至少 $t$ 的概率界定为 $\sigma^2/(nt^2)$。由于 0/1 结果的方差至多为 $\sigma^2\leq\tfrac14$，切比雪夫保证真实错误率以 95% 置信度落在 8.3% 的 $\pm2.2\%$ 之内。这已经比高斯区间更宽，更糟的是，当我们要求高可靠性时它就崩溃了：要求一个百万次中只失败一次的保证，切比雪夫给出 $\pm500\%$，这完全没有告诉我们任何信息。然而，0/1 结果的平均值远离其均值的真实概率随 $n$ *指数式*衰减，而不是像 $1/n$ 那样。能刻画这种指数衰减的界在 95% 置信度下给出 $\pm1.4\%$，在百万分之一下给出 $\pm2.7\%$。

这些更紧的界背后的关键技巧出奇地简单：把马尔可夫不等式不是用在平均值本身，而是用在它的指数上，从而把独立项之和变成乘积。Sergei Bernstein 在 1920 年代发展了这类界，Herman Chernoff 在 1952 年用该方法度量统计检验变可靠的快慢，Wassily Hoeffding 在 1963 年给出了机器学习中通行的简洁形式 :cite:`Hoeffding.1963`。

为什么实践者会要求一个百万次中只失败一次的保证？实践中我们很少只评估一个模型：学习器会比较许多候选并保留最好的一个。要保证它们*没有*任何一个凭运气看起来不错，就要求每个候选都有极小的失败概率，而只有指数式收缩的尾部才能在现实的样本量下使这一点变得可负担——这一主题我们将在 :numref:`sec_mdl-generalization-bounds` 中充分展开。本节我们首先用指数尾界来为一给定精度确定测试集的大小。然后我们把完全相同的机制用于 $\mathbb{R}^d$ 中随机向量的坐标，揭示两个惊人的几何事实：$\mathbb{R}^{784}$ 中的标准高斯向量几乎总具有与 28 相差几个百分点以内的长度，而两个独立的随机方向几乎正交。这两个事实支撑着神经网络初始化与高维嵌入。

本节有三个结果值得记住：Chernoff 方法 :eqref:`eq_mdl-chernoff`、Hoeffding 置信区间 :eqref:`eq_mdl-hoeffding-interval`，以及欧几里得范数的集中 :eqref:`eq_mdl-norm-concentration`。

```{.python .input #mdl-concentration-generalization-concentration-and-generalization}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #mdl-concentration-generalization-concentration-and-generalization}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #mdl-concentration-generalization-concentration-and-generalization}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #mdl-concentration-generalization-concentration-and-generalization}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #mdl-concentration-generalization-concentration-inequalities-1}
rng = np.random.default_rng()
```

## 指数尾界

高斯置信区间之所以窄，是因为高斯尾部像 $e^{-z^2/2}$ 那样衰减——这一速率继承自中心极限定理，因而只在大 $n$ 的极限下才有保证。我们希望把同样快速的衰减与在每个有限样本量下都成立的保证结合起来。在构造这样的界之前，让我们先看看切比雪夫不等式离真值究竟有多远。

### 切比雪夫的速率

切比雪夫界不过是对平方偏差应用马尔可夫不等式（:numref:`sec_mdl-random_variables`）。考虑 $n$ 个独立抽样的样本均值 $\bar X$，每个抽样均值为 $\mu$、方差有限为 $\sigma^2$。由于期望平方偏差为 $\mathbb{E}[(\bar X-\mu)^2]=\textrm{Var}(\bar X)=\sigma^2/n$，马尔可夫不等式给出

$$
P\bigl(|\bar X-\mu|\geq t\bigr)\leq\frac{\sigma^2}{nt^2}.
$$

这里失手概率只按 $1/n$ 收缩。要在固定偏差 $t$ 下把失败概率从 $1$ 降到 $10^{-6}$，我们必须把样本量扩大一百万倍。

实际失手概率有多小？能精确计算的最简单设置是公平硬币。令 $\hat p$ 表示 $n$ 次独立抛掷中正面的比例，并求 $\hat p$ 以 $t=0.1$ 或更多偏离 $\tfrac12$ 的概率。每次抛掷的方差为 $\tfrac14$，因此切比雪夫界为 $0.25/(0.01\,n)=25/n$。精确概率是二项概率之和，我们在对数空间中计算它，以免 $n=5{,}000$ 时下溢为零。

```{.python .input #mdl-concentration-generalization-chebyshev-s-rate-1}
def exact_tail(n, t):
    """P(|p_hat - 1/2| >= t) for n fair flips, a binomial sum in log space."""
    k = np.arange(n + 1)
    log_pmf = n * np.log(0.5) + np.concatenate(
        ([0.0], np.cumsum(np.log((n - k[1:] + 1) / k[1:]))))
    in_tail = log_pmf[np.abs(k / n - 0.5) >= t - 1e-12]  # fp-safe boundary
    m = in_tail.max()
    return np.exp(m) * np.exp(in_tail - m).sum()  # stable log-sum-exp
```

在 $n=1{,}000$ 时切比雪夫允许四十次实验中失手一次。在读表之前，猜一猜这种失手实际发生的频率。

```{.python .input #mdl-concentration-generalization-chebyshev-s-rate-2}
t = 0.1
print(f'{"n":>6} {"exact":>10} {"Chebyshev":>10}')
for n in (10, 100, 1000, 5000):
    print(f'{n:6d} {exact_tail(n, t):10.2e} {0.25 / (n * t**2):10.2e}')
```

在 $n=10$ 时精确尾部为 $0.75$，而界 $2.5$ 毫无意义。在 $n=100$ 时界降到 $0.25$，约为精确值 $0.057$ 的四倍。此后两条曲线急剧分开。在 $n=1{,}000$ 时精确尾部为 $2.7\times10^{-10}$，而切比雪夫仍允许 $0.025$，大了八个数量级；到 $n=5{,}000$ 时差距已扩大到四十二个数量级。$n$ 每增加十倍只把切比雪夫界除以十，而精确尾部每抛掷一百次就减少固定数量的十进制位：在对数尺度上它沿直线下降。

遗憾的是，不假设更多关于分布的信息，切比雪夫界就无法收紧。正如我们在 :numref:`sec_mdl-random_variables` 中所见，它对支撑在三个点上的分布取等号，因此任何仅依赖均值与方差的界一般都无法改进它。然而，抛硬币的结构远不止两个有限矩：它的取值有界，这使它的所有高阶矩也都很小。为了同时利用所有矩，我们转向矩母函数。

### Chernoff 方法

为看清如何使用高阶矩，考察马尔可夫不等式与切比雪夫不等式的共同点。假设函数 $g$ 处处位于示性函数 $\mathbf 1\{x\geq t\}$ 之上，即示性函数的一个*强函数*（majorant）。取期望立即得到
$P(X\geq t)=\mathbb{E}[\mathbf 1\{X\geq t\}]\leq\mathbb{E}[g(X)]$。马尔可夫不等式对非负 $X$ 选取线性强函数 $g(x)=x/t$，而切比雪夫选取二次函数 $g(x)=(x/t)^2$（作用于中心化偏差 $X-\mu$）。现在注意，对任意 $\lambda>0$，指数函数 $e^{\lambda(x-t)}$ 也在整条实轴上都位于示性函数之上。:numref:`fig_mdl-conc-majorants` 的 (a) 面板对非负 $X$ 比较了这三种强函数。由于界不过是 $g(X)$ 的平均，决定其紧致程度的是：在 $X$ 的概率质量实际所在之处，$g$ 能保持多小。

![尾界是位于示性函数之上的函数的期望。(a) 对阈值 $t=2$，示性函数 $\mathbf{1}\{x\geq t\}$（黑色）及其上方的三个函数：马尔可夫的 $x/t$、切比雪夫的 $(x/t)^2$，以及 $\lambda=1.5$ 时 Chernoff 的 $e^{\lambda(x-t)}$。阴影凸起标出 $X$ 的质量所在；每个界都是其函数在该质量下的平均，增大 $\lambda$ 会使其在此处变小。(b) $n=100$ 枚公平硬币之均值在 $t=0.1$ 时的 Chernoff 指数 $-\lambda nt+n\lambda^2/8$。每个 $\lambda>0$ 都给出有效界；最好的一个（在抛物线的极小点 $\lambda=4t$ 处）为 $e^{-2}$。](../img/mdl-prob-conc-majorants.svg)
:label:`fig_mdl-conc-majorants`

这个指数的期望有一个标准名字。$X$ 的*矩母函数*（MGF）是 $\mathbb{E}[e^{\lambda X}]$，把它视为 $\lambda$ 的函数，在期望有限处有定义。对以零为中心的公平硬币，$Z\in\{-\tfrac12,\tfrac12\}$，它不过是
$\tfrac12(e^{\lambda/2}+e^{-\lambda/2})=\cosh(\lambda/2)$。只要 $X$ 有界，MGF 对每个 $\lambda$ 都有限；而当右尾只多项式衰减时，例如 Student-$t$ 变量，它对每个 $\lambda>0$ 都无限；对这类重尾变量，下面的指数方法不适用。

对非负随机变量 $e^{\lambda X}$ 应用马尔可夫不等式，一行就得到该界。因为 $x\mapsto e^{\lambda x}$ 在 $\lambda>0$ 时严格递增，事件 $\{X\geq t\}$ 与 $\{e^{\lambda X}\geq e^{\lambda t}\}$ 相同，所以

$$
P(X \geq t)
 = P\bigl(e^{\lambda X} \geq e^{\lambda t}\bigr)
 \leq e^{-\lambda t}\,\mathbb{E}\bigl[e^{\lambda X}\bigr],
\qquad\textrm{hence}\qquad
P(X \geq t) \leq \inf_{\lambda > 0}\, e^{-\lambda t}\,
\mathbb{E}\bigl[e^{\lambda X}\bigr].
$$
:eqlabel:`eq_mdl-chernoff`

每个 $\lambda>0$ 的选择都给出有效上界；取下确界只是保留最紧的一个。这一两步配方就是 *Chernoff 方法*。

指数函数是正确的强函数还有第二个同样决定性的理由。当 $S=X_1+\cdots+X_n$ 是独立随机变量之和时，$e^{\lambda S}=\prod_{i=1}^n e^{\lambda X_i}$ 变成独立因子之积，而独立变量之积的期望等于它们期望之积：

$$
\mathbb{E}\bigl[e^{\lambda S}\bigr]=\prod_{i=1}^n\mathbb{E}\bigl[e^{\lambda X_i}\bigr].
$$

于是和的矩母函数分解为其各项 MGF 之积，因此 Chernoff 界的对数分裂为 $n$ 项之和并随 $n$ 线性缩放。任何多项式强函数都不具备这一性质：$\mathbb{E}[S^4]$ 不会分解为四阶矩之积。剩下的只是界住单个被加项的 MGF。

### 公平硬币

让我们把公平硬币一路算到底，因为这个最简单的情形已经包含了通用证明的每一步。中心化抛掷 $Z=X-\tfrac12$ 以等概率取值 $\pm\tfrac12$，故其 MGF 为 $\mathbb{E}[e^{\lambda Z}]=\cosh(\lambda/2)$。逐项比较 $\cosh u$ 与 $e^{u^2/2}$ 的泰勒级数得到

$$
\cosh u=\sum_{k\geq0}\frac{u^{2k}}{(2k)!}
\leq\sum_{k\geq0}\frac{(u^2/2)^k}{k!}=e^{u^2/2},
$$

因为 $(2k)!\geq2\cdot4\cdots(2k)=2^kk!$：单是 $(2k)!$ 的偶数因子就已产生 $2^kk!$，而每个奇数因子至少为 $1$。令 $u=\lambda/2$，我们看到单次中心化抛掷对每个 $\lambda$ 都满足 $\mathbb{E}[e^{\lambda Z}]\leq e^{\lambda^2/8}$。作为比较，高斯 $\mathcal N(0,\sigma^2)$ 有 $\mathbb{E}[e^{\lambda X}]=e^{\lambda^2\sigma^2/2}$（在积分中配方可得），因此中心化硬币的 MGF 永远不大于标准差为 $\tfrac12$ 的高斯的 MGF。

现在考虑 $n$ 次独立抛掷。事件 $\hat p-\tfrac12\geq t$ 与 $\sum_{i=1}^n Z_i\geq nt$ 相同，故 Chernoff 方法与乘积法则给出

$$
P\bigl(\hat p-\tfrac12\geq t\bigr)
\leq e^{-\lambda nt}\prod_{i=1}^n\mathbb{E}\bigl[e^{\lambda Z_i}\bigr]
\leq\exp\Bigl(-\lambda nt+\frac{n\lambda^2}{8}\Bigr).
$$

该指数是 $\lambda$ 的简单抛物线。:numref:`fig_mdl-conc-majorants` 的 (b) 面板在 $n=100$、$t=0.1$ 时画出它，那里它等于 $-10\lambda+12.5\lambda^2$。任何 $\lambda>0$ 都给出有效界，例如 $\lambda=0.1$ 时的 $e^{-0.875}\approx0.42$。最紧的界位于抛物线顶点 $\lambda=4t$，那里指数简化为 $-4nt^2+2nt^2=-2nt^2$。由对称性，下尾服从同样的界，把两个尾部相加得到

$$
P\bigl(|\hat p-\tfrac12|\geq t\bigr)\leq2e^{-2nt^2}.
$$

偏离 $t$ 的概率现在随 $nt^2$ 指数衰减。在 $n=100$、$t=0.1$ 时这给出 $2e^{-2}\approx0.27$，而在 $n=1{,}000$ 时它降到 $2e^{-20}\approx4.1\times10^{-9}$，相比切比雪夫的 $0.025$ 是巨大的改进。

为什么指数强函数如此有效？在阈值 $S=nt$ 处，函数 $e^{\lambda(S-nt)}$ 等于 $1$，而在均值 $S=0$ 处——几乎全部概率质量所在之处——它缩小到 $e^{-\lambda nt}$，在 $n$ 上指数式地小。阻止我们把 $\lambda$ 推到无穷的是：函数在 $S>0$ 时增长陡峭，因此向上的涨落带有不成比例的权重。MGF 之积被 $e^{n\lambda^2/8}$ 界住，度量了这一惩罚，而最优的 $\lambda=4t$ 恰好在两者之间取得平衡。

注意整个推导只依赖硬币的一个性质：中心化抛掷的 MGF 被 $e^{\lambda^2/8}$ 界住，即标准差为 $\tfrac12$（硬币极差的一半）的高斯的 MGF。Hoeffding 引理推广了这一单步，证明*每个*局限于区间 $[a,b]$ 的随机变量都以 $(b-a)/2$ 代替 $\tfrac12$ 服从同样的界。

### Hoeffding 引理与 Hoeffding 不等式

测试集损失很少是公平硬币。8.3% 的错误率表现得像一枚严重偏斜的硬币，而截断损失取连续值而非只有 $0$ 与 $1$。我们希望公平硬币的指数界对*任意*有界随机变量都成立。给出这一结果的引理是本节的主要技术步骤，其证明依赖一个关于方差的初等事实。

**命题（有界变量的方差）。** *若 $Y$ 取值于 $[a,b]$，则 $\textrm{Var}(Y)\leq(b-a)^2/4$，当 $Y$ 以各 $\tfrac12$ 的概率取 $a$ 与 $b$ 时取等号。*

**证明。** 均值最小化期望平方偏差，因为对任意中心 $c$ 的选择有
$\mathbb{E}[(Y-c)^2]=\textrm{Var}(Y)+(\mathbb{E}[Y]-c)^2$。取 $c=(a+b)/2$，$[a,b]$ 中每一点都在中点 $(b-a)/2$ 的范围之内，所以

$$
\textrm{Var}(Y)\leq\mathbb{E}\Bigl[\Bigl(Y-\frac{a+b}{2}\Bigr)^2\Bigr]
\leq\Bigl(\frac{b-a}{2}\Bigr)^2.
$$

当 $Y$ 在两个端点 $a$ 与 $b$ 处放置相等质量时，两个不等式都取等号。$\blacksquare$

$[0,1]$ 上的公平硬币正是这一极端情形，方差为 $\tfrac14$。有了这一方差界，我们就能证明 Hoeffding 引理。

**命题（Hoeffding 引理）。** *设 $X$ 是满足 $\mathbb{E}[X]=0$、取值于 $[a,b]$ 的随机变量。则对每个 $\lambda\in\mathbb{R}$，*

$$
\mathbb{E}\bigl[e^{\lambda X}\bigr] \leq \exp\!\left(\frac{\lambda^2 (b-a)^2}{8}\right).
$$
:eqlabel:`eq_mdl-hoeffding-lemma`

**证明。** 我们要证明对数 MGF $\psi(\lambda)=\log\mathbb{E}[e^{\lambda X}]$ 的增长不快于抛物线 $\lambda^2(b-a)^2/8$。由于 $X$ 有界，$\psi$ 处处有限且光滑，允许我们在期望下求导。在 $\lambda=0$ 处，$\psi(0)=\log 1=0$，且

$$
\psi'(\lambda) = \frac{\mathbb{E}[X e^{\lambda X}]}{\mathbb{E}[e^{\lambda X}]},
\qquad\textrm{so}\qquad
\psi'(0) = \mathbb{E}[X] = 0 .
$$

正如指数族的对数配分函数（:numref:`sec_mdl-exponential-family`），$\psi$ 的二阶导数是方差。用 $e^{\lambda x}$ 重新加权 $X$ 的分布并归一化，定义*倾斜*分布 $q_\lambda$。在 $q_\lambda$ 下，$\psi'(\lambda)$ 是 $X$ 的均值，再求一次导得到

$$
\psi''(\lambda)
 = \frac{\mathbb{E}[X^2 e^{\lambda X}]}{\mathbb{E}[e^{\lambda X}]}
 - \left(\frac{\mathbb{E}[X e^{\lambda X}]}{\mathbb{E}[e^{\lambda X}]}\right)^{\!2}
 = \textrm{Var}_{q_\lambda}(X).
$$

关键在于，指数倾斜只重新加权各点，从不把质量移到 $[a,b]$ 之外。因此我们的方差界对每个 $\lambda$ 都适用于 $q_\lambda$，给出 $\psi''(\lambda)\leq(b-a)^2/4$。带 Lagrange 余项的泰勒定理现在完成证明：对某个介于 $0$ 与 $\lambda$ 之间的 $\xi$，

$$
\psi(\lambda)
 = \psi(0) + \lambda\,\psi'(0) + \frac{\lambda^2}{2}\,\psi''(\xi)
 \leq \frac{\lambda^2 (b-a)^2}{8},
$$

对两边取指数即得 :eqref:`eq_mdl-hoeffding-lemma`。
$\blacksquare$

用文字说，任何有界中心化随机变量的矩母函数都不大于标准差为 $(b-a)/2$ 的高斯的矩母函数。对中心化硬币，$b-a=1$，故该引理立即恢复我们用泰勒级数证明的界
$\cosh(\lambda/2)\leq e^{\lambda^2/8}$。有了这唯一成分，我们的硬币证明可逐字搬到任何独立有界变量的平均上。

**命题（Hoeffding 不等式）。** *设 $X_1,\ldots,X_n$ 是独立随机变量，$X_i\in[a,b]$，并令 $\bar X = \frac1n\sum_i X_i$。则对每个 $t>0$，*

$$
P\bigl(|\bar X - \mathbb{E}[\bar X]| \geq t\bigr)
 \leq 2\exp\!\left(-\frac{2 n t^2}{(b-a)^2}\right).
$$
:eqlabel:`eq_mdl-hoeffding`

**证明。** 令 $Z_i = X_i - \mathbb{E}[X_i]$。每个 $Z_i$ 均值为零且位于长度为 $b-a$ 的区间内，故 Hoeffding 引理适用于每一项。对任意 $\lambda>0$，Chernoff 方法 :eqref:`eq_mdl-chernoff` 与乘积法则给出

$$
\begin{aligned}
P(\bar X - \mathbb{E}[\bar X] \geq t)
 &= P\Bigl(\sum_i Z_i \geq nt\Bigr)
 \leq e^{-\lambda n t} \prod_{i=1}^n \mathbb{E}\bigl[e^{\lambda Z_i}\bigr] \\
 &\leq \exp\!\left(-\lambda n t + \frac{n\lambda^2 (b-a)^2}{8}\right).
\end{aligned}
$$

这就是我们为硬币最小化的同一条抛物线，只是以 $(b-a)^2$ 代替 $1$。其极小出现在 $\lambda = 4t/(b-a)^2$，那里指数等于 $-2nt^2/(b-a)^2$。对 $-Z_i$ 应用同样的论证，用同一量界住下尾，把两个尾部相加便产生因子 $2$。
$\blacksquare$

于是 $n$ 个独立有界变量的样本均值以 $t$ 偏离其期望的概率随 $nt^2$ 指数衰减，其中 $t$ 以极差 $b-a$ 为单位度量。注意该界*不*要求什么：不要求高斯性，不要求方差估计，也不要求渐近极限。它只要求有界性与独立性，并且在每个有限 $n$ 下成立。然而独立性是真正的要求：该界不适用于马尔可夫链的相关样本。

回看证明，你会注意到我们其实从未需要所有区间长度相同。若独立中心化变量满足
$Y_i\in[a_i,b_i]$，Hoeffding 引理界之积把 $n(b-a)^2$ 换成 $\sum_i(b_i-a_i)^2$，同样的二次最小化给出

$$
P\Bigl(\Bigl|\sum_iY_i\Bigr|\geq s\Bigr)
\leq2\exp\Bigl(-\frac{2s^2}{\sum_i(b_i-a_i)^2}\Bigr).
$$
:eqlabel:`eq_mdl-hoeffding-unequal`

稍后分析高维随机方向时，我们将用到这个不等极差版本。

让我们把 Hoeffding 不等式翻译成实用的测试集大小。对 $[0,1]$ 中的损失，$b-a=1$，故一旦 $n\geq\log(2/\delta)/(2t^2)$，失败概率至多为 $\delta$。要在失败概率 $\delta=0.05$ 下把错误率估计到 $t=0.01$ 以内，我们需要
$n\geq\log 40/(2\cdot10^{-4})=18{,}444.4$，即 $18{,}445$ 个测试样本。这就是 :numref:`chap_classification_generalization` 中引用的数字，约为渐近高斯近似所建议的 9,604 个样本的两倍。

等价地，令 :eqref:`eq_mdl-hoeffding` 的右端等于 $\delta$ 并解出 $t$，便得到实践中使用的置信区间形式：以至少 $1-\delta$ 的概率，

$$
\bigl|\bar X - \mathbb{E}[\bar X]\bigr|
 \leq (b-a)\sqrt{\frac{\log(2/\delta)}{2n}} .
$$
:eqlabel:`eq_mdl-hoeffding-interval`

正如高斯区间 $\hat\mu\pm1.96\,\hat\sigma/\sqrt n$，半宽以 $1/\sqrt n$ 的速率收缩，但它带有严格的有限样本保证。

回到我们的分类器，在 $\delta=0.05$ 时于 10,000 张图像上犯 830 个错误，Hoeffding 给出 $\pm1.36\%$，而高斯区间为
$\pm1.96\sqrt{0.083\cdot0.917/10^4}=\pm0.54\%$。两者只在常数上不同：Hoeffding 把经验标准差 $\hat\sigma=0.28$ 换为其最坏情况值 $(b-a)/2=0.5$，并把高斯分位数 $1.96$ 换成 $\sqrt{2\log(2/\delta)}=2.72$，使区间宽了 $2.5$ 倍。只要数据的实际散布远小于其极差，Hoeffding 就不可避免地保守——这一差距将由下面的 Bernstein 不等式弥合。

有人可能会问，Hoeffding 引理中的常数 $\tfrac18$ 能否改进。不能：一个在 $[a,b]$ 两端各放 $\tfrac12$ 概率的变量在 $\lambda$ 的二阶意义下达到 $\tfrac18$（习题
:exref:`ex_mdl-concentration-generalization-random-signs`）。

### 公平硬币的数值结果
:label:`subsec_mdl-tail-bounds-numerical`

让我们看看 Hoeffding 界 $2e^{-2nt^2}$ 在 $t=0.1$ 时与公平硬币精确尾部有多接近。我们打印两者及其比值，并把它们与切比雪夫界一起在对数尺度上对 $n$ 绘图。

```{.python .input #mdl-concentration-generalization-the-tail-race-in-code}
print(f'{"n":>6} {"exact":>10} {"Hoeffding":>10} {"ratio":>8}')
for n in (10, 100, 1000, 5000):
    hoeffding = 2 * np.exp(-2 * n * t**2)
    print(f'{n:6d} {exact_tail(n, t):10.2e} {hoeffding:10.2e} '
          f'{hoeffding / exact_tail(n, t):8.1f}')

ns = np.arange(10, 701, 10)
d2l.plot(ns, [np.array([exact_tail(n, t) for n in ns]),
              0.25 / (ns * t**2), 2 * np.exp(-2 * ns * t**2)],
         'n', 'P(|p_hat - 1/2| >= 0.1)',
         legend=['exact', 'Chebyshev', 'Hoeffding'], yscale='log')
```

在 $n=10$ 时两个界都超过 $1$，没有信息量。在 $n=100$ 时，切比雪夫的 $0.25$ 实际上比 Hoeffding 的 $0.27$ 略紧：在小样本量下起决定作用的是首项常数，而切比雪夫得益于知道精确方差 $\tfrac14$。然而一旦 $n$ 增大，指数速率就完全占主导。Hoeffding 在 $n=1{,}000$ 时与精确尾部相差不超过 15 倍，在 $n=5{,}000$ 时不超过 57 倍。

在对数图上，精确尾部与 Hoeffding 界几乎描出平行的直线。Hoeffding 界的对数每次抛掷下降 $2t^2=0.02$，而精确尾部每次抛掷下降约 $0.0201$。这一更陡的斜率就是概率为 $0.6$ 的偏斜硬币与公平硬币之间的 Kullback–Leibler 散度
$D_{\textrm{KL}}(0.6\|0.5)=0.6\log1.2+0.4\log0.8$（:numref:`sec_mdl-divergences-distances`）。用 Bernoulli 变量的精确 MGF 应用 Chernoff 方法就能恢复这一精确速率（习题 :exref:`ex_mdl-concentration-generalization-chernoff-coins`）。

当然，当 $n$ 很小时，任何不等式都无法造出并不存在的证据。回想章引言中的硬币，13 次抛掷中 9 次正面，偏离 $\tfrac12$ 达 $t=2.5/13$。Hoeffding 界对这种偏离为 $2e^{-2\cdot13\cdot(2.5/13)^2}=2e^{-0.96}\approx0.77$，什么也排除不了。就连精确的双侧二项概率也是 $0.27$：13 次抛掷根本无法排除公平硬币。

### 次高斯与次指数变量

Hoeffding 对我们 8.3% 分类器的区间比高斯区间宽 2.5 倍，因为它只知道 0/1 损失的极差而忽略了它的小方差。*Bernstein 不等式*把两者都纳入。

**命题（Bernstein 不等式）。** *设 $X_1,\ldots,X_n$ 独立，$\textrm{Var}(X_i)\leq\sigma^2$ 且
$|X_i-\mathbb{E}[X_i]|\leq M$。则对每个 $t>0$，*

$$
P\bigl(|\bar X - \mathbb{E}[\bar X]| \geq t\bigr)
 \leq 2\exp\!\left(-\frac{n t^2}{2\bigl(\sigma^2 + M t/3\bigr)}\right).
$$
:eqlabel:`eq_mdl-bernstein`

证明同样是 Chernoff 方法
:cite:`Boucheron.Lugosi.Massart.2013`，配上一个同时追踪方差与极差的 MGF 界（在习题
:exref:`ex_mdl-concentration-generalization-bernstein` 中给出）。看分母中的两个区域。当 $t$ 小时，$\sigma^2$ 主导 $Mt/3$，界表现得像带有*真实*方差 $\sigma^2$ 的高斯尾。当 $t$ 大时，线性项 $Mt/3$ 占主导，尾部只随 $t$ 指数衰减，而不再是随 $t^2$ 的高斯衰减。

在实践中考虑方差有多大帮助？考虑一个在 $n=10{,}000$ 个测试样本上错误率为 2% 的分类器：每个 0/1 损失的方差为 $\sigma^2=0.02\cdot0.98$，而其中心化偏差满足 $M=1$。令 :eqref:`eq_mdl-bernstein` 的右端等于 $\delta$ 会产生关于 $t$ 的二次方程，即
$nt^2/(2(\sigma^2+t/3))=\log(2/\delta)$。下面我们在 $\delta=0.05$ 时对这个二次方程求解，覆盖 8.3% 与 2% 两个错误率，并与 Hoeffding 和高斯区间并列，既计算代入估计（在方差中使用观测到的错误率），也计算一个完全有保证的版本——我们在输出之后立即说明它。

```{.python .input #mdl-concentration-generalization-sub-gaussian-and-sub-exponential-variables}
def half_widths(p, n, delta=0.05, z=1.96):
    """Hoeffding, Bernstein (plug-in, guaranteed), Gaussian half-widths."""
    L = np.log(2 / delta)
    hoeffding = np.sqrt(L / (2 * n))
    c = 2 * L / 3  # Bernstein with M = 1: n t^2 - c t - 2 L var = 0
    bernstein = lambda var: (c + np.sqrt(c**2 + 8 * n * L * var)) / (2 * n)
    plug_in = t = bernstein(p * (1 - p))
    for _ in range(20):  # true rate at most p + t: a fixed point in t
        t = bernstein((p + t) * (1 - p - t))
    return hoeffding, plug_in, t, z * np.sqrt(p * (1 - p) / n)
```

在 $8.3\%$ 与 $2.0\%$ 两个错误率处求值 `half_widths(p, 10000)`，比较四种方法得到的 95% 置信半宽：

```{.python .input #mdl-concentration-generalization-sub-gaussian-and-sub-exponential-variables-1}
for p in (0.083, 0.02):
    hoeffding, plug_in, bernstein, gauss = half_widths(p, 10000)
    print(f'error {p:.1%}: Hoeffding ±{hoeffding:.2%}, Bernstein '
          f'±{plug_in:.2%} (plug-in) ±{bernstein:.2%} (guaranteed), '
          f'Gaussian ±{gauss:.2%}')
```

在 2% 错误率下，Bernstein 的代入半宽收缩到 $\pm0.39\%$，而 Hoeffding 为 $\pm1.36\%$：约紧三倍半，与渐近高斯 $\pm0.27\%$ 相差不超过 $1.4$ 倍。在 8.3% 错误率下改进较小但仍可观，把 $\pm1.36\%$ 收窄到 $\pm0.76\%$。

严格说来，这两个代入数字（$\pm0.39\%$ 与 $\pm0.76\%$）还不是真正的有限样本保证。代码把观测到的错误率 $\hat p$ 代入方差 $p(1-p)$，而 Bernstein 不等式要求对*真实*方差的上界，这正是我们对高斯区间提出的同一个代入质疑。幸运的是，修正它代价很小。只要该界成立，真实错误率至多为 $\hat p+t$，所以我们只需用最坏情况方差 $(\hat p+t)(1-\hat p-t)$ 求解同一方程。迭代这个不动点方程（如该单元所做）只把半宽稍稍推动，得到完全有保证的 $\pm0.43\%$ 与 $\pm0.79\%$。这为我们的开篇问题给出了尖锐答案：对在 10,000 张图像上犯 830 个错误的分类器，其真实错误率以 95% 置信度落在 8.3% 的约 $0.8\%$ 之内。由于实际模型的错误率通常只有几个百分点，考虑方差的界确实带来实质差别。

退一步看，Hoeffding 的证明只依赖被加项的一个性质：它们的矩母函数被高斯的矩母函数界住。给这一性质命名，使我们能把同一证明推广到无界随机变量，并清楚它在哪里失效。若随机变量 $X$ 的中心化 MGF 永不超过 $\mathcal N(0,\sigma^2)$ 的，则称它**次高斯**，*方差代理*为 $\sigma^2$：

$$
\mathbb{E}\bigl[e^{\lambda (X - \mathbb{E}[X])}\bigr] \leq \exp\!\left(\frac{\lambda^2\sigma^2}{2}\right)
\qquad\textrm{for all } \lambda\in\mathbb{R}.
$$
:eqlabel:`eq_mdl-subgaussian`

任何次高斯变量的尾部至少和高斯一样轻：用 $\lambda=t/\sigma^2$ 应用 Chernoff 方法得到
$P(|X-\mathbb{E}[X]|\geq t)\leq2e^{-t^2/(2\sigma^2)}$。请记住这里 $\sigma^2$ 是一个*代理*，未必是真实方差。把 :eqref:`eq_mdl-subgaussian` 两边比较到 $\lambda$ 的二阶可见，代理从不小于 $\textrm{Var}(X)$，而且可能大得多：错误率 2% 的 0/1 结果方差为 $0.0196$，而 Hoeffding 引理给出的代理为 $\tfrac14$——这正是 Hoeffding 区间如此之宽的原因。

有三类标准分布是次高斯的。高斯 $\mathcal N(\mu,\sigma^2)$ 的代理为 $\sigma^2$ 且取等号；$[a,b]$ 上的任何变量由 Hoeffding 引理代理为 $(b-a)^2/4$；均匀随机符号 $\xi\in\{-1,+1\}$ 的代理为 $1$，因为由先前的级数比较 $\mathbb{E}[e^{\lambda\xi}]=\cosh\lambda\leq e^{\lambda^2/2}$。最好的是，次高斯性在平均下保持：若 $X_1,\ldots,X_n$ 独立且代理为 $\sigma^2$，乘积法则给 $\bar X$ 代理 $\sigma^2/n$，从而
$P(|\bar X-\mathbb{E}\bar X|\geq t)\leq2e^{-nt^2/(2\sigma^2)}$。

然而并非每个性态良好的随机变量都是次高斯的，我们接下来恰好需要的那个量就不是。高斯向量的平方长度是标准高斯平方之和，而对单个标准高斯 $x$，配方得到

$$
\mathbb{E}\bigl[e^{\lambda(x^2-1)}\bigr]=\frac{e^{-\lambda}}{\sqrt{1-2\lambda}}
\qquad\textrm{for }\lambda<\tfrac12,
$$

而当 $\lambda\geq\tfrac12$ 时期望发散到无穷。由于 MGF 在 $\lambda=\tfrac12$ 处爆掉，:eqref:`eq_mdl-subgaussian` 对 $x^2$ 在任何方差代理下都不能成立：它的右尾像 $e^{-t/2}$ 那样衰减，对高斯型的界来说太慢。

即便如此，在 $\lambda=0$ 附近的一个受限窗口内，*确实*有高斯形状的 MGF 界成立。若随机变量 $X$ 满足

$$
\mathbb{E}\bigl[e^{\lambda (X - \mathbb{E}[X])}\bigr] \leq \exp\!\left(\frac{\lambda^2\nu^2}{2}\right)
\qquad\textrm{for } |\lambda| \leq \frac{1}{\alpha}.
$$
:eqlabel:`eq_mdl-subexponential`

则称它是**次指数**的，参数为 $(\nu,\alpha)$。

这里 $\nu^2$ 充当 $\lambda=0$ 附近的局部方差代理，而 $1/\alpha$ 设定允许窗口的半宽，从而限制 Chernoff 方法可选用的 $\lambda$ 有多大。在 :numref:`subsec_mdl-thin-shell` 中我们将看到 $x^2$ 是次指数的，$\nu=2$、$\alpha=4$。当把 Chernoff 方法用于次指数变量的平均时，优化会自然地在这个窗口的边界处分裂。首次阅读可以跳过证明；下一小节只使用结论。

**命题（次指数尾界）。** *设 $X_1,\ldots,X_n$ 独立且为 $(\nu,\alpha)$-次指数。则对每个 $t>0$，*

$$
P\bigl(|\bar X-\mathbb{E}[\bar X]|\geq t\bigr)
\leq2\exp\!\left(-\frac n2\min\Bigl(\frac{t^2}{\nu^2},\,\frac{t}{\alpha}\Bigr)\right).
$$
:eqlabel:`eq_mdl-subexponential-tail`

**证明。** 对任意 $0<\lambda\leq1/\alpha$，Chernoff 方法与乘积法则把 $P(\bar X-\mathbb{E}[\bar X]\geq t)$ 界为
$\exp(-\lambda nt+n\lambda^2\nu^2/2)$。当 $t\leq\nu^2/\alpha$ 时，无约束极小点 $\lambda=t/\nu^2$ 落在窗口内并给出
$e^{-nt^2/(2\nu^2)}$。当 $t>\nu^2/\alpha$ 时，该极小点位于窗口外，故我们把 $\lambda$ 截到最大允许值
$\lambda=1/\alpha$。指数变为 $-nt/\alpha+n\nu^2/(2\alpha^2)$；由于 $\nu^2/\alpha<t$，它至多为 $-nt/\alpha+nt/(2\alpha)=-nt/(2\alpha)$。合并两个区域，指数至多为
$-\tfrac n2\min(t^2/\nu^2,t/\alpha)$。用 $\lambda\in[-1/\alpha,0)$ 同样可得下尾。$\blacksquare$

与次高斯平均的对比现在一清二楚。有界或次高斯变量的平均在每个尺度上都享有高斯型尾部 $e^{-ct^2}$。次指数平均在低于 $\nu^2/\alpha$ 的中等偏离处有同样的高斯尾，而在更远处过渡到较慢的指数尾 $e^{-nt/(2\alpha)}$。

## 高维概率

到目前为止，我们的界保护的只是单个样本平均。现在考虑 $\mathbb{R}^d$ 中坐标为 $d$ 个独立的随机向量：它的平方长度以及它与其他向量的内积都是对这 $d$ 个坐标求和。因此集中不等式支配着高维空间的几何。如果你是直接跳到这里，只需本节前半部分的两个结果：用于平方长度的次指数尾界
:eqref:`eq_mdl-subexponential-tail`，以及用于内积的不等极差
Hoeffding 界 :eqref:`eq_mdl-hoeffding-unequal`。

### 薄壳
:label:`subsec_mdl-thin-shell`

抽取一个标准高斯向量 $\mathbf x\sim\mathcal N(\mathbf 0,\mathbf
I_{784})$，它的坐标数与 $28\times28$ 图像一样多。其概率密度在原点最高。然而令人惊讶的是，$\mathbf x$ 落在距原点 14 以内（其典型长度的一半）的概率约为 $10^{-110}$，即 784 个标准高斯平方之和至多为 196 的概率。你在计算机上可能抽取的任何样本都不会包含靠近众数的点。相反，典型抽样的范数为 $28.0\pm0.7$。

解释是：$\|\mathbf x\|^2=\sum_{i=1}^d x_i^2$ 是 $d$ 个独立项之和，每项均值为 $1$，故 $\|\mathbf x\|^2/d$ 不过是一个样本均值。由于 $x_i^2$ 无界，Hoeffding 不等式不适用，但我们的次指数界能干净地处理它。

**命题（范数集中）。** *设
$\mathbf x\sim\mathcal N(\mathbf 0,\mathbf I_d)$。对每个
$0<\varepsilon\leq 1$，*

$$
P\!\left(\Bigl|\frac{\|\mathbf x\|}{\sqrt d} - 1\Bigr| \geq \varepsilon\right)
 \leq 2\exp\!\left(-\frac{d\,\varepsilon^2}{8}\right).
$$
:eqlabel:`eq_mdl-norm-concentration`

**证明。** 论证分三个简短步骤。第一，幂级数比较（习题 :exref:`ex_mdl-concentration-generalization-chi-square-tail`）表明中心化平方的 MGF $e^{-\lambda}/\sqrt{1-2\lambda}$ 满足

$$
\mathbb{E}\bigl[e^{\lambda (x_i^2 - 1)}\bigr] \leq e^{2\lambda^2}
\qquad\textrm{for } |\lambda| \leq \tfrac14 .
$$
:eqlabel:`eq_mdl-chi2-mgf`

用 :eqref:`eq_mdl-subexponential` 的术语，$x_i^2$ 是次指数的，$\nu=2$、$\alpha=4$。第二，取 $n=d$、$t=\varepsilon$ 应用次指数尾界
:eqref:`eq_mdl-subexponential-tail` 得到

$$
P\Bigl(\Bigl|\frac{\|\mathbf x\|^2}{d}-1\Bigr|\geq\varepsilon\Bigr)
\leq2\exp\Bigl(-\frac d2\min\Bigl(\frac{\varepsilon^2}{4},\frac{\varepsilon}{4}\Bigr)\Bigr)
=2e^{-d\varepsilon^2/8}
\qquad\textrm{for }\varepsilon\leq1.
$$

第三，我们从平方范数过渡到范数本身。令
$z=\|\mathbf x\|/\sqrt d\geq0$。只要 $|z-1|\geq\varepsilon$，由于 $z+1\geq1$，也有
$|z^2-1|=|z-1|\,(z+1)\geq\varepsilon$。因此关于范数的事件包含在关于平方范数的事件中，并继承其界。$\blacksquare$

简言之，标准高斯向量的长度以固定比例错过 $\sqrt d$ 的概率随维数 $d$ 指数衰减。注意限制 $\varepsilon\leq1$ 是界住*平方*范数的产物，它在 $\varepsilon=1$ 之外的右尾只按 $e^{-d\varepsilon/8}$ 指数衰减（习题
:exref:`ex_mdl-concentration-generalization-chi-square-tail`）。范数本身在每个尺度上都保持高斯尾：超过 $(1+\varepsilon)\sqrt d$ 迫使平方范数高于 $(1+2\varepsilon+\varepsilon^2)d$，其概率至多为 $e^{-d\min(s,s^2)/8}$，其中 $s=2\varepsilon+\varepsilon^2$；由于
$s\geq\varepsilon^2$ 且 $s^2\geq4\varepsilon^2$，这至多为
$e^{-d\varepsilon^2/8}$。

这个典型范数的壳有多厚？由于 $\mathbb{E}[x^4]=3$，每个坐标平方的 $\textrm{Var}(x^2)=3-1=2$，给出
$\textrm{Var}(\|\mathbf x\|^2)=2d$。在 $d$ 附近线性化平方根得
$\|\mathbf x\|\approx\sqrt d+(\|\mathbf x\|^2-d)/(2\sqrt d)$，故 $\|\mathbf x\|$ 的标准差约为 $\sqrt{2d}/(2\sqrt d)=1/\sqrt2
\approx0.71$，与维数无关。值得注意的是，$\mathbb{R}^d$ 中的标准高斯集中在一个半径为 $\sqrt d$ 的薄壳上，其厚度无论 $d$ 多大都保持 1 的量级。

为什么所有概率质量都离众数那么远？联合密度
$(2\pi)^{-d/2}e^{-\|\mathbf x\|^2/2}$ 只通过半径 $r=\|\mathbf x\|$ 依赖 $\mathbf x$，而半径为 $r$ 的球面面积按 $r^{d-1}$ 增长。密度乘以表面积，半径 $\|\mathbf x\|$ 的分布正比于 $r^{d-1}e^{-r^2/2}$。随 $r$ 增大，体积因子 $r^{d-1}$ 爆炸而密度 $e^{-r^2/2}$ 骤降；二者之积在 $(d-1)\log r-r^2/2$ 的导数消失处达到峰值，即
$r=\sqrt{d-1}$。:numref:`fig_mdl-conc-shell` 的 (a) 面板在 $d=20$ 时图示了体积与密度之间的这种竞争。

在范数为 $\sqrt d$ 的典型点处，逐点密度是原点处值的 $e^{-d/2}$ 倍（当 $d=784$ 时是个微小的 $10^{-170}$），然而半径为 $\sqrt d$ 处的表面积大得多，以至于几乎全部质量都住在那里。(b) 面板显示 $d=2$ 到 $d=512$ 时 $\|\mathbf x\|$ 的精确密度：峰值像 $\sqrt d$ 那样向外推进，而宽度则固定在 $1/\sqrt2$ 附近。

![薄壳。(a) 在 $d=20$ 时，高斯密度 $e^{-r^2/2}$ 随半径 $r$ 下降，半径为 $r$ 处壳的体积 $r^{d-1}$ 增长，二者之积即 $\|\mathbf{x}\|$ 的密度在 $\sqrt{d-1}$ 处达到峰值——远离密度最大的原点；每条曲线都缩放到最大值 1。(b) $\mathbf{x}\sim\mathcal{N}(\mathbf{0},\mathbf{I}_d)$ 且 $d=2,8,32,128,512$ 时 $\|\mathbf{x}\|$ 的精确密度。中心像 $\sqrt{d}$ 那样外移；宽度保持在 $1/\sqrt{2}$ 附近。](../img/mdl-prob-conc-shell.svg)
:label:`fig_mdl-conc-shell`

注意我们的界抓住了对 $d$ 的指数缩放，尽管不是精确的数值。$d=784$ 时范数低于 14 对应
$\varepsilon=\tfrac12$，:eqref:`eq_mdl-norm-concentration` 给出
$2e^{-784/32}=2e^{-24.5}\approx5\times10^{-11}$，而精确值为 $10^{-110}$。分母中的常数 $8$ 是松的，但定性结论——随 $d$ 指数衰减——完全正确。

### 随机方向的近似正交性

在 :numref:`sec_mdl-geometry-linear-algebraic-ops` 中我们看到，固定单位向量与 $\mathbb{R}^d$ 中随机方向之间夹角的余弦方差为 $1/d$。配合切比雪夫不等式，这给出 $1/(d\varepsilon^2)$ 量级的弱尾。集中把这一点加强为指数尾，从而让我们能数出有多少随机方向可以同时近似正交。

随机符号向量给出最干净的计算。固定任意单位向量
$\mathbf u$，抽取独立均匀符号 $x_i\in\{-1,+1\}$。内积 $\langle\mathbf x,\mathbf u\rangle$ 的每一项 $u_ix_i$ 均值为零，且位于 $[-|u_i|,|u_i|]$，即长度为 $2|u_i|$ 的区间。把这些极差代入我们的不等极差 Hoeffding 界 :eqref:`eq_mdl-hoeffding-unequal`，分母变为 $4\sum_i u_i^2=4$，留下

$$
P\bigl(|\langle\mathbf x,\mathbf u\rangle| \geq s\bigr)
 \leq 2 e^{-s^2/2}.
$$
:eqlabel:`eq_mdl-inner-product-tail`

随机符号向量与任意固定单位向量的内积以高斯尾保持在 1 的量级，因为 $\pm|u_i|$ 的贡献大体相消。与此同时，$\mathbf x$ 的范数为 $\sqrt d$。令
$s=\varepsilon\sqrt d$ 立即得到
$P(|\cos(\mathbf x,\mathbf u)|\geq\varepsilon)\leq2e^{-d\varepsilon^2/2}$。对标准高斯向量 $\mathbf x$，同样的行为成立：内积
$\langle\mathbf x,\mathbf u\rangle$ 对每个单位向量 $\mathbf u$ 本身就是标准高斯，故服从完全相同的尾 $2e^{-s^2/2}$，而薄壳把 $\|\mathbf x\|$ 保持在 $\sqrt d$ 的几个百分点之内。

有了指数尾，我们就能用一个额外工具同时控制*许多*对：*并集界*，它指出若干事件中至少一个发生的概率至多为它们各自概率之和，无论这些事件是否独立。取 $m$ 个独立随机符号向量。它们构成 $m(m-1)/2<m^2/2$ 个不同的对，任何单个对满足 $|\cos|\geq\varepsilon$ 的概率至多为
$2e^{-d\varepsilon^2/2}$。由并集界，*任何*对超过 $\varepsilon$ 的概率至多为 $m^2e^{-d\varepsilon^2/2}$。因此，只要 $m\leq\sqrt\delta\,e^{d\varepsilon^2/4}$，所有两两余弦以至少 $1-\delta$ 的概率保持在 $\varepsilon$ 以下。在高维空间中，你可以把*指数级多*的近似正交向量塞进 $\mathbb{R}^d$。

让我们代入 $d=784$ 与 $\delta=0.05$。即便这个松界也保证约 570 个方向两两 $|\cos|<0.2$，以及约 $10^7$ 个方向两两 $|\cos|<0.3$。而这些都是对所有对的最坏情况保证；单个典型对的 $|\cos|$ 小得多，约为
$\sqrt{2/(\pi d)}\approx0.028$，即标准差为 $1/\sqrt d$ 的高斯的平均绝对值。

当然，学到的神经网络嵌入并不是独立随机向量，而这正是这一计算有用的原因。在 $d=784$ 时，$0.3$ 的余弦相似度比独立随机方向产生的值高出八个以上标准差（$1/\sqrt{784}=0.036$）。因此随机方向充当零模型，用来度量训练后嵌入中真正的几何结构。

### 薄壳的数值结果
:label:`subsec_mdl-measuring-shell`

由于我们的理论界常数较松，让我们直接测量真实数字。我们的切线论证预测 $\|\mathbf x\|$ 的标准差在每个维数 $d$ 下都保持在 $1/\sqrt2\approx0.71$ 附近，而高斯近似预测平均 $|\cos|$ 为
$\sqrt{2/(\pi d)}$。下面我们在 $d=2,20,200,2000$ 时抽取 10,000 对标准高斯向量来检验这两个预测；注意有一行会不匹配。

```{.python .input #mdl-distributions-multivariate-gaussian-1}
for d in (2, 20, 200, 2000):
    x, y = rng.standard_normal((2, 10000, d))
    nx = np.linalg.norm(x, axis=1)
    cos = (x * y).sum(1) / (nx * np.linalg.norm(y, axis=1))
    print(f'd = {d:4d}: mean ||x||/sqrt(d) = {(nx / np.sqrt(d)).mean():.3f}, '
          f'sd ||x|| = {nx.std():.2f}, mean |cos| = {np.abs(cos).mean():.4f}'
          f' vs {np.sqrt(2 / (np.pi * d)):.4f}')
```

正如所料，范数的标准差在 $d=2$ 时约为 $0.65$，此后稳定在 $0.7$ 左右，即便范数本身从约 1.3 攀升到 45。唯一不匹配渐近公式的一行是
$d=2$，那里平均 $|\cos|$ 约为 $0.64$：在平面上，两个各向同性向量之间的夹角均匀分布，给出 $\mathbb{E}|\cos\theta|=2/\pi$，而 $\sqrt{2/(\pi d)}$ 是高维近似。从 $d=20$ 起，测量值（约 $0.18$、$0.057$ 与 $0.018$）与公式吻合到几个百分点以内。

两个后续问题会让几何图像更加生动。第一，有多大比例的概率质量落在典型范数的 10% 以内，即壳 $(1\pm0.1)\sqrt d$ 中？第二，欧几里得距离还能把近点与远点区分开吗？为度量分离度，我们计算一个查询点的*对比度*，即它到 200 个随机点的距离上的 $(d_{\max}-d_{\min})/d_{\min}$，并报告 100 个查询上的中位对比度。

```{.python .input #mdl-concentration-generalization-measuring-the-shell}
eps = 0.1
for d in (2, 20, 200, 2000):
    x = rng.standard_normal((10000, d))
    ratio = np.linalg.norm(x, axis=1) / np.sqrt(d)
    shell = np.mean(np.abs(ratio - 1) <= eps)          # mass in the 10% shell
    query, points = x[:100], x[100:300]                # 100 queries, 200 points
    dist = np.linalg.norm(query[:, None] - points[None], axis=2)  # (100, 200)
    contrast = (dist.max(1) - dist.min(1)) / dist.min(1)
    print(f'd = {d:4d}: mass in (1 ± 0.1) sqrt(d) = {shell:6.1%}, '
          f'median contrast = {np.median(contrast):.3f}')
```

在 $d=2$ 时，10% 的壳只容纳约 15% 的质量；到 $d=20$ 时约 47%，到 $d=200$ 时约 95%。这个 95% 与我们的切线估计吻合：在 $d=200$ 时，比值 $\|\mathbf x\|/\sqrt d$ 的标准差为 $1/\sqrt{2d}=0.05$，故 $\pm0.1$ 跨均值两侧各两个标准差。到 $d=2000$ 时，全部 10,000 次抽样都落在壳内。与此同时，中位距离对比度从 $d=2$ 时的约 30（逐次运行在约 25 到 40 之间波动）坍缩到约 1.2、0.27，最后到 0.08。在 $d=2000$ 时，对典型查询，200 个随机点中最远的那个只比最近的那个远不到 10%。

### 对深度学习的影响
:label:`subsec_mdl-concentration-dl`

深度学习中的三项标准做法直接建立在这一高维几何之上。

**初始化。** LeCun 初始化 :cite:`LeCun.Bottou.Orr.ea.1998` 以方差 $1/d$ 独立采样 $d\times d$ 权重矩阵的元素，He 初始化 :cite:`He.Zhang.Ren.ea.2015` 对 ReLU 网络使用方差 $2/d$（:numref:`sec_numerical_stability`）。这些尺度的经典推导是在权重所有随机抽样的期望下进行的：在 LeCun 的尺度下，每个预激活 $\langle\mathbf w,\mathbf x\rangle$ 的方差为 $\|\mathbf x\|^2/d$，而对单位方差坐标的输入，范数集中使这一方差保持在 $1$ 附近。然而在实践中，我们初始化并训练的是*单个*网络，而不是对无穷多个网络的平均。集中告诉我们这个期望何时真正描述了我们这一次抽样。

对单个宽度为 $d$ 的 He 初始化 ReLU 层，平方激活范数之比 $\rho=\|\mathbf h_k\|^2/\|\mathbf h_{k-1}\|^2$ 的均值为 $1$、方差为 $5/d$（习题
:exref:`ex_mdl-concentration-generalization-depth-norms`），故一层把平方范数扰动约 $\sqrt{5/d}$，在 $d=512$ 时约为 10%。跨 $K$ 层，这些乘性涨落在对数尺度上相加，给 $\log(\|\mathbf h_K\|^2/\|\mathbf h_0\|^2)$ 约 $5K/d$ 的方差。因此期望方差启发式只在 $K\ll d$ 时才描述一个典型网络。在 $K=50$、$d=512$ 时，对数方差达到约 $0.5$，意味着典型初始化网络的平方范数已经向任一方向偏离了两倍。

**距离与最近邻。** 对两个独立标准高斯抽样，其差满足
$\mathbf x-\mathbf y\sim\mathcal N(\mathbf 0,2\mathbf I)$，故范数集中可直接用于 $(\mathbf x-\mathbf y)/\sqrt2$：除概率为 $2e^{-d\varepsilon^2/8}$ 的例外，每个两两距离都落在 $(1\pm\varepsilon)\sqrt{2d}$ 内。把我们用于方向的同一并集界应用于 $n$ 个点，就能在
$d\geq(8/\varepsilon^2)\log(n^2/\delta)$ 时使*所有*两两距离同时落入这一窄带——该阈值只随 $n$ 对数增长。当每个距离都几乎相同时，最近邻与最远邻只差一个很小的相对余量，正如我们的对比度实验所示。真实学到的嵌入之所以保留有意义的距离对比度，只是因为真实数据位于一个低得多的维结构附近。反过来，同一计算也给出一个强大工具：一旦 $k$ 为 $\log n$ 的量级，降到 $k$ 维的随机投影就能保持 $n$ 个点之间的所有两两距离，与所在维数无关（习题
:exref:`ex_mdl-concentration-generalization-johnson-lindenstrauss`）。

**潜码。** 在潜码
$\mathbf z\sim\mathcal N(\mathbf 0,\mathbf I_d)$ 上训练的生成式解码器几乎只见到范数接近 $\sqrt d$ 的输入。先验均值（范数 $0$）与连接两个独立码的直线弦的中点（范数接近
$\sqrt{d/2}$）都深藏在解码器从未训练过的空虚内部。因此，实践者通常沿球面弧而不是直线在潜码之间插值，如
:numref:`fig_mdl-conc-slerp-vs-lerp` 所示（习题
:exref:`ex_mdl-concentration-generalization-latent-interpolation`）。

![在潜码 $\mathbf{z}_1,\mathbf{z}_2\sim\mathcal{N}(\mathbf{0},\mathbf{I}_d)$ 之间插值的两种方式。(a) 两个码都位于半径为 $\sqrt d$ 的薄壳（阴影）内且几乎正交。直线弦（lerp）穿过内部，其中点范数约为 $\sqrt{d/2}$；球面弧（slerp）留在壳内。(b) $d=512$ 时一对随机码沿每条路径的范数除以 $\sqrt d$。](../img/mdl-prob-conc-slerp-vs-lerp.svg)
:label:`fig_mdl-conc-slerp-vs-lerp`

还有一个关键限制。本节每个界保护的都是在数据抽取*之前*固定的单个量。相比之下，学习算法会检视数据并在事后从众多候选中挑选最佳模型，而许多公平硬币中的最佳者总会显得有偏。在
:numref:`sec_mdl-generalization-bounds` 中，我们将展示如何扩展集中不等式以计入这种选择。

## 总结

$n$ 个独立项的平均在有限样本量 $n$ 下能偏离其期望多远？切比雪夫不等式给出的尾概率只按 $1/n$ 衰减，当我们想要一个几乎从不失效的保证时这太慢了。Chernoff 方法把马尔可夫不等式应用于 $e^{\lambda X}$，将独立和的矩母函数变成乘积，然后对 $\lambda$ 优化。结合 Hoeffding 引理，这为 $[0,1]$ 中的损失产生指数尾 $2e^{-2nt^2}$，以及半宽为 $\sqrt{\log(2/\delta)/(2n)}$ 的有限样本置信区间；当方差相对极差较小时，Bernstein 不等式显著收紧该区间。应用于随机向量的 $d$ 个坐标，同样的思想表明标准高斯集中在半径为 $\sqrt d$、厚度约 $1/\sqrt2$ 的薄壳上，且指数级多的随机方向两两近似正交。这些结果合起来告诉我们如何确定测试集大小、初始化启发式何时对单个训练网络成立，以及如何判断高维嵌入中的余弦相似度与距离。

## 习题

1. **次高斯随机符号。** 随机符号 $\xi$ 以各 $\tfrac12$ 的概率取 $-1$
   与 $+1$，因此
   $\mathbb{E}[e^{\lambda\xi}]=\cosh\lambda\leq e^{\lambda^2/2}$。
    1. 用 Chernoff 方法 :eqref:`eq_mdl-chernoff` 得出：$n$ 个独立随机符号的平均 $\bar\xi$ 满足
       $P(|\bar\xi|\geq t)\leq 2e^{-nt^2/2}$。
    1. 取 $[a,b]=[-1,1]$ 的 Hoeffding 引理 :eqref:`eq_mdl-hoeffding-lemma`
       也给出 $\xi$ 的一个方差代理。把它与界
       $\cosh\lambda\leq e^{\lambda^2/2}$ 比较。在
       $\lambda=0$ 附近展开
       $\log\cosh\lambda=\lambda^2/2-\lambda^4/12+\cdots$，
       并解释为什么对所有有界变量，都不能用比 $\tfrac18$ 更小的常数替换
       :eqref:`eq_mdl-hoeffding-lemma` 中的 $\tfrac18$。
   :exlabel:`ex_mdl-concentration-generalization-random-signs`

1. **潜码插值。** 一个生成模型解码潜码
   $\mathbf z\sim\mathcal N(\mathbf 0,\mathbf I_d)$，其中 $d=512$。令
   $\mathbf z_1,\mathbf z_2$ 为两个独立码，并令
   $\mathbf z(\gamma)=(1-\gamma)\mathbf z_1+\gamma\mathbf z_2$（$\gamma\in[0,1]$）为它们的线性插值。
    1. 求 $\mathbf z(\gamma)$ 的分布以及
       $\|\mathbf z(\gamma)\|$ 的近似值。范数在哪个 $\gamma$ 处最小？
    1. 用 :eqref:`eq_mdl-norm-concentration` 界住中点 $\mathbf z(\tfrac12)$ 的范数至少为 $0.9\sqrt d$ 的概率，即达到典型码所在的壳 $(1\pm 0.1)\sqrt d$ 的概率。然后计算精确概率，即自由度为 512 的卡方变量的
       $P(\chi^2_{512}\geq 2\cdot0.81\cdot512)$
       （`scipy.stats.chi2.sf`）。该界松了多少个数量级？
    1. 球面插值 :cite:`White.2016` 把弦替换为弧

       $$\tilde{\mathbf z}(\gamma)=\frac{\sin((1-\gamma)\theta)}{\sin\theta}\,\mathbf z_1+\frac{\sin(\gamma\theta)}{\sin\theta}\,\mathbf z_2,$$

       其中 $\theta$ 是 $\mathbf z_1$ 与 $\mathbf z_2$ 之间的夹角。证明当
       $\|\mathbf z_1\|=\|\mathbf z_2\|=r$ 时，对所有 $\gamma$ 都有 $\|\tilde{\mathbf z}(\gamma)\|=r$。对 $d=512$，$\theta$ 近似取什么值，为什么？
   :exlabel:`ex_mdl-concentration-generalization-latent-interpolation`

1. [code] **硬币的 Chernoff 界。** ● 令 $\hat p$ 为偏斜概率为 $p$ 的硬币在 $n$ 次独立抛掷中正面的比例，并令 $a>p$。
    1. 把 Chernoff 方法 :eqref:`eq_mdl-chernoff` 应用于 $n\hat p$，其矩母函数为 $(1-p+pe^\lambda)^n$。对
       $\lambda$ 优化并证明 $P(\hat p\geq a)\leq e^{-n\,D_{\textrm{KL}}(a\|p)}$，
       其中
       $D_{\textrm{KL}}(a\|p)=a\log\frac ap+(1-a)\log\frac{1-a}{1-p}$。
    1. 通过考察对 $a$ 的二阶导数证明 $D_{\textrm{KL}}(a\|p)\geq 2(a-p)^2$，从而 (a) 的界永远不弱于 Hoeffding 界的一侧。对
       $p=\tfrac12$ 与 $a=0.6$ 计算两个指数。
    1. 把双侧界 $2e^{-n\,D_{\textrm{KL}}(0.6\|0.5)}$ 作为一列加入 :numref:`subsec_mdl-tail-bounds-numerical` 的表格，取 $n\in\{10,100,1000,5000\}$。精确尾部与该界之比仍随 $n$ 减小。它如何随 $n$ 缩放，这一缩放对 Chernoff 方法损失的因子说明了什么？
   :exlabel:`ex_mdl-concentration-generalization-chernoff-coins`

1. **卡方尾。** ● :eqref:`eq_mdl-norm-concentration` 的证明依赖于对 $x\sim\mathcal N(0,1)$ 的 $x^2-1$ 的界 :eqref:`eq_mdl-chi2-mgf`，而证明中未加推导地引用了它。
    1. 在高斯积分中配方，证明对 $\lambda<\tfrac12$ 有 $\mathbb{E}[e^{\lambda(x^2-1)}]=e^{-\lambda}/\sqrt{1-2\lambda}$。
    1. 把 $\log\mathbb{E}[e^{\lambda(x^2-1)}]$ 展开为 $2\lambda$ 的幂级数，并证明 :eqref:`eq_mdl-chi2-mgf`。该级数从二次项开始。
    1. :eqref:`eq_mdl-norm-concentration` 的证明取
       $\lambda=\varepsilon/4$，这只在
       $\varepsilon\leq 1$ 时允许。对 $\varepsilon>1$，令 $\lambda=\tfrac14$ 并界住 $P(\|\mathbf x\|^2\geq(1+\varepsilon)d)$。结果随
       $\varepsilon$ 是像 $e^{-c\varepsilon^2}$ 还是像 $e^{-c\varepsilon}$ 衰减，它属于
       :eqref:`eq_mdl-subexponential-tail` 的哪个区域？
   :exlabel:`ex_mdl-concentration-generalization-chi-square-tail`

1. [code] **跨深度的激活范数。** ● 考虑宽度为 $d$、深度为 $K$ 且无偏置的 ReLU 网络，
   $\mathbf h_k=\mathrm{ReLU}(\mathbf W_k\mathbf h_{k-1})$，其权重是
   $\mathcal N(0,2/d)$ 的独立抽样（He
   初始化，:numref:`sec_numerical_stability`）。令
   $\rho_k=\|\mathbf h_k\|^2/\|\mathbf h_{k-1}\|^2$。这些范数如何随深度与宽度涨落，已由 :citet:`Hanin.Nica.2020` 分析。
    1. 证明：给定 $\mathbf h_{k-1}\ne\mathbf 0$，无论 $\mathbf h_{k-1}$ 的方向如何，比值 $\rho_k$ 都分布为 $\frac2d\sum_{j=1}^d\mathrm{ReLU}(g_j)^2$，其中 $g_j\sim\mathcal N(0,1)$ 独立。用 $\mathbb{E}[g^2]=1$ 与
       $\mathbb{E}[g^4]=3$ 得出 $\mathbb{E}[\rho_k]=1$ 与
       $\textrm{Var}(\rho_k)=5/d$。
    1. 把 $\log(\|\mathbf h_K\|^2/\|\mathbf h_0\|^2)$ 写成 $K$ 个独立项之和（每层 $\rho_k=0$ 的概率为 $2^{-d}$；忽略它）。在 $1$ 附近把 $\log\rho$ 展开到二阶，并用 $K/d$ 预测该和的均值与方差。
    1. 对每个宽度 $d\in\{32,128\}$ 与深度
       $K\in\{1,10,50\}$ 模拟 $1{,}000$ 个网络，每个都用新的标准高斯输入。把 $\log(\|\mathbf h_K\|^2/\|\mathbf h_0\|^2)$ 的均值与方差同 (b) 比较，并报告比值
       $\|\mathbf h_K\|^2/\|\mathbf h_0\|^2$ 本身的均值与中位数。:numref:`sec_numerical_stability` 的方差计算给出每个深度下
       $\mathbb{E}[\|\mathbf h_K\|^2/\|\mathbf h_0\|^2]=1$。在 $K=50$、$d=32$ 时重复运行几次。为什么 $1{,}000$ 个网络上的样本均值会在 $1$ 附近散布得如此之广？为什么那里期望不能描述典型网络？
   :exlabel:`ex_mdl-concentration-generalization-depth-norms`

1. [code] **随机投影保持距离。** ● 令
   $\mathbf A\in\mathbb{R}^{k\times d}$ 的元素为独立的 $\mathcal N(0,1/k)$。
    1. 证明对固定 $\mathbf v\neq\mathbf 0$，比值
       $\|\mathbf A\mathbf v\|^2/\|\mathbf v\|^2$ 的分布为
       $\|\mathbf g\|^2/k$，其中 $\mathbf g\sim\mathcal N(\mathbf 0,\mathbf I_k)$，
       从而由 :eqref:`eq_mdl-norm-concentration`
       $P(|\|\mathbf A\mathbf v\|/\|\mathbf v\|-1|\geq\varepsilon)\leq
       2e^{-k\varepsilon^2/8}$。提示：旋转使 $\mathbf v$ 沿第一根轴。
    1. 对 $n$ 个点，把 (a) 应用于 $n(n-1)/2$ 个差并搭配并集界。证明只要
       $k\geq(8/\varepsilon^2)\log(n^2/\delta)$，所有两两距离就以至少 $1-\delta$ 的概率保持在 $1\pm\varepsilon$ 因子内——该界不依赖 $d$。这就是 Johnson–Lindenstrauss 引理。对
       $n=1{,}000$、$\varepsilon=0.3$ 与 $\delta=0.05$ 求值。
    1. 在 $d=2{,}000$ 的 $1{,}000$ 个标准高斯点上验证它。投影到 $k\in\{50,200,800\}$ 并报告所有对上最大的畸变
       $|\|\mathbf A(\mathbf x_i-\mathbf x_j)\|/\|\mathbf x_i-\mathbf x_j\|-1|$，
       以及典型涨落
       $1/\sqrt{2k}$。从 Gram 矩阵计算两两距离，
       $\|\mathbf x_i-\mathbf x_j\|^2=\|\mathbf x_i\|^2+\|\mathbf x_j\|^2-2\,
       \mathbf x_i^\top\mathbf x_j$，而不是广播一个
       $1{,}000\times1{,}000\times2{,}000$ 的数组。用对的数量解释这两个数字之比。在
       $k=200$ 时最大畸变就已低于 $\varepsilon=0.3$，而 (b) 要求大得多的 $k$。该界的哪一部分是松的：常数 8 还是 $\log n$？
   :exlabel:`ex_mdl-concentration-generalization-johnson-lindenstrauss`

1. **Bernstein 不等式。** ● 令 $X$ 中心化，$|X|\leq M$，且
   $\textrm{Var}(X)=\sigma^2$。
    1. 证明对 $k\geq2$ 有 $\mathbb{E}[X^k]\leq\sigma^2M^{k-2}$，从而对
       $\lambda>0$ 有
       $\mathbb{E}[e^{\lambda X}]\leq1+\sigma^2(e^{\lambda M}-1-\lambda M)/M^2$。
    1. 通过比较
       $u^k/k!$ 与 $(u^2/2)(u/3)^{k-2}$，即利用
       $k!\geq2\cdot3^{k-2}$，证明对 $0\leq u<3$ 有 $e^u-1-u\leq u^2/(2(1-u/3))$。用 $1+y\leq e^y$ 得出对
       $0<\lambda<3/M$ 有
       $\mathbb{E}[e^{\lambda X}]\leq\exp(\lambda^2\sigma^2/(2(1-\lambda M/3)))$。
    1. 对 $n$ 个此类变量的平均应用 Chernoff 方法，取
       $\lambda=t/c$，其中 $c=\sigma^2+Mt/3$。验证 $\lambda<3/M$ 且
       $1-\lambda M/3=\sigma^2/c$，并得出指数恰为 $-nt^2/(2c)$，从而证明 :eqref:`eq_mdl-bernstein`。
    1. 证明 (b) 使 $X$ 在
       :eqref:`eq_mdl-subexponential` 的意义下是次指数的，$\nu^2=2\sigma^2$ 且
       $\alpha=2M/3$。
    1. 取 $n=10{,}000$、$\delta=0.05$，证明在 0/1 结果的最坏情况方差 $\sigma^2=\tfrac14$ 处，Bernstein 界弱于 Hoeffding 界。它在哪个方差以下获胜，这对应哪些错误率？
   :exlabel:`ex_mdl-concentration-generalization-bernstein`

[Discussions](https://d2l.discourse.group/t/36834)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §36.9]{.kicker}

集中不等式与高维测度<br>**Chernoff 方法 · Hoeffding 与 Bernstein 界 · 次高斯与次指数尾 · 高斯薄壳 · 近似正交性**
:::
:::

::: {.slide title="10,000 张图像中的 830 个错误：我们能否相信这个平均？"}
[Motivation & Core Problem]{.kicker}

::: {.cols .vc}
::: {.col}
- **渐近 CLT（$95\%$ 置信度下 $\pm 0.54\%$）：** 区间窄，但只在 $n \to \infty$ 时精确，且依赖代入的 $\hat{\sigma}$。
- **切比雪夫的多项式尾（$\sigma^2 / nt^2 \le \delta$）：** 在 $\delta = 0.05$ 时给出 $\pm 2.24\%$，而在 $\delta = 10^{-6}$ 时爆炸到毫无用处的 **$\pm 500\%$**。
- **指数集中（Hoeffding 与 Bernstein）：** 在 $\delta = 0.05$ 时保证 **$\pm 1.36\%$**，在 $\delta = 10^{-6}$ 时保证 **$\pm 2.69\%$**（考虑方差的 Bernstein 将其收紧到 **$\pm 0.79\%$** 与 **$\pm 1.66\%$**）。
:::

::: {.col .fig .big}
@fig:ch36-prob-three-intervals
:::
:::
:::

::: {.slide title="切比雪夫的多项式尾为何不够用"}
[Polynomial vs. Exponential Decay]{.kicker}

把马尔可夫不等式应用于平方偏差 $(\bar{X} - \mu)^2$ 得到切比雪夫不等式 $P(\lvert\bar{X} - \mu\rvert \ge t) \le \frac{\sigma^2}{nt^2}$，它只按 $1/n$ 衰减。把切比雪夫的 $25/n$ 与 $n$ 次公平抛硬币的精确二项尾 $P(\lvert\hat{p} - 0.5\rvert \ge 0.1)$ 比较，差距便暴露出来：

@!mdl-concentration-generalization-chebyshev-s-rate-2

- **在 $n = 1{,}000$ 时松了八个数量级：** 精确尾部为 $2.7 \times 10^{-10}$，而切比雪夫允许 $2.5 \times 10^{-2}$；到 $n = 5{,}000$ 时，差距达到 $42$ 个数量级。
- **为什么两个矩不够：** 切比雪夫对离散三点分布是紧的；要击败 $1/n$，需要借助矩母函数同时利用*所有*高阶矩。
:::

::: {.slide title="Chernoff 方法：指数强函数"}
[Harnessing All Moments at Once]{.kicker}

::: {.cols .vc}
::: {.col}
- **对阶跃示性函数取强函数：** 任何非负函数 $g(x) \ge \mathbf{1}\{x \ge t\}$ 都满足 $P(X \ge t) \le \mathbb{E}[g(X)]$。马尔可夫用 $x/t$，切比雪夫用 $(x/t)^2$，而 Chernoff 对 $\lambda > 0$ 用 $e^{\lambda(x-t)}$：
  $$P(X \ge t) = P\bigl(e^{\lambda X} \ge e^{\lambda t}\bigr) \le \inf_{\lambda > 0}\, e^{-\lambda t}\,\mathbb{E}\bigl[e^{\lambda X}\bigr]$$
- **独立和分解为乘积：** 对独立的 $X_1, \dots, X_n$，令 $S = \sum_{i=1}^n X_i$，则 $\mathbb{E}[e^{\lambda S}] = \prod_{i=1}^n \mathbb{E}[e^{\lambda X_i}]$，把指数变成 $n$ 项之和。
:::

::: {.col .fig}
@fig:mdl-prob-conc-majorants
:::
:::
:::

::: {.slide title="完整推导：公平硬币的指数尾"}
[Chernoff on Centered Coin Flips]{.kicker}

::: {.cols .vc}
::: {.col}
$$P\bigl(\lvert\hat{p} - \tfrac{1}{2}\rvert \ge t\bigr) \le 2\,e^{-2nt^2}$$

- **1. 单次抛掷的 MGF 界：** 对 $Z_i \in \{-\frac{1}{2}, +\frac{1}{2}\}$，$\mathbb{E}[e^{\lambda Z_i}] = \cosh(\lambda/2) \le e^{\lambda^2/8}$，因为 $(2k)! \ge 2^k k!$。
- **2. 分解并优化：** 对 $\sum_{i=1}^n Z_i \ge nt$ 应用 Chernoff 得到 $\exp(-\lambda nt + n\lambda^2/8)$，在顶点 $\lambda^* = 4t$ 处最小化得到 $e^{-2nt^2}$。
:::

::: {.col .fig}
@fig:ch36-prob-fair-coin-mgf
:::
:::
:::

::: {.slide title="一般有界变量的 Hoeffding 引理"}
[Bounding the Cumulant Generating Function]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbb{E}\bigl[e^{\lambda X}\bigr] \le \exp\!\left(\frac{\lambda^2(b-a)^2}{8}\right) \quad \text{for } X \in [a, b],\ \mathbb{E}[X] = 0$$

- **$[a, b]$ 上的最大方差：** $[a, b]$ 上的任何分布都满足 $\operatorname{Var}(Y) \le (b-a)^2/4$。
- **倾斜分布的曲率界：** 对数 MGF $\psi(\lambda) = \log \mathbb{E}[e^{\lambda X}]$ 满足 $\psi(0) = \psi'(0) = 0$，二阶导数为 $\psi''(\lambda) = \operatorname{Var}_{q_\lambda}(X) \le (b-a)^2/4$，故泰勒定理给出 $\psi(\lambda) \le \lambda^2(b-a)^2/8$。
:::

::: {.col .fig}
@fig:ch36-prob-hoeffding-tilting
:::
:::
:::

::: {.slide title="有界独立和的 Hoeffding 不等式"}
[Finite-Sample Tail Guarantee]{.kicker}

对独立随机变量 $X_1, \dots, X_n \in [a, b]$ 用 Hoeffding 引理应用 Chernoff 方法，并在 $\lambda^* = \frac{4t}{(b-a)^2}$ 处最小化 $-\lambda nt + \frac{n\lambda^2(b-a)^2}{8}$，就建立了 **Hoeffding 不等式**：

$$P\bigl(\lvert\bar{X} - \mathbb{E}[\bar{X}]\rvert \ge t\bigr) \le 2\exp\!\left(-\frac{2nt^2}{(b-a)^2}\right)$$

- **除有界性与独立性外无任何分布假设：** 在每个有限样本量 $n$ 下成立，无需知道真实方差，也无需援引中心极限定理。
- **不等极差推广：** 当独立中心化变量满足 $Y_i \in [a_i, b_i]$ 时，各 MGF 界相乘把 $n(b-a)^2$ 换成 $\sum_{i=1}^n (b_i - a_i)^2$：
  $$P\Biggl(\Biggl\lvert\sum_{i=1}^n Y_i\Biggr\rvert \ge s\Biggr) \le 2\exp\!\left(-\frac{2s^2}{\sum_{i=1}^n (b_i - a_i)^2}\right)$$
:::

::: {.slide title="用 Hoeffding 置信区间确定测试集大小"}
[Sample Complexity of Evaluation]{.kicker}

令失败概率 $2\exp\bigl(-\frac{2nt^2}{(b-a)^2}\bigr) = \delta$ 并解出半宽 $t$ 或样本量 $n$，便得到以至少 $1 - \delta$ 的概率成立的严格有限样本保证：

$$\bigl\lvert\bar{X} - \mathbb{E}[\bar{X}]\bigr\rvert \le (b-a)\sqrt{\frac{\log(2/\delta)}{2n}}, \qquad n \ge \frac{(b-a)^2\log(2/\delta)}{2t^2}$$

- **基准测试集规模（$[a,b] = [0,1]$）：** 要在 $95\%$ 置信度（$\delta = 0.05$）下保证错误率在 $t = \pm 0.01$（$1\%$）以内，需要 $n = \frac{\log 40}{2 \cdot 10^{-4}} = 18{,}445$ 个测试样本（约为渐近高斯数字 $9{,}604$ 的两倍）。
- **极端置信度的对数代价：** 把可靠性从 $\delta = 0.05$ 提高到 $\delta = 10^{-6}$ 只使 $\log(2/\delta)$ 增大不到 $4\times$（$n = 72{,}544$ 个样本），而切比雪夫的 $1/\delta$ 缩放将需要 $2.5 \times 10^9$ 个样本。
:::

::: {.slide title="代码中的尾部竞赛：精确二项对阵 Hoeffding"}
[Empirical Verification]{.kicker}

::: {.cols .vc}
::: {.col}
- **平行的指数衰减：** 在对数轴上，Hoeffding 界 $2e^{-2nt^2}$ 与精确二项尾几乎描出平行的直线。
- **每次抛掷的衰减率：** Hoeffding 每次抛掷下降 $2t^2 = 0.0200$ 奈特，与精确的 Cramér–Chernoff KL 速率 $D_{\mathrm{KL}}(0.6 \,\|\, 0.5) = 0.0201$ 奈特/次吻合到 $1\%$ 以内。
- **小 $n$ 区域（$n \le 13$）：** $13$ 次抛掷中 $9$ 次正面（$t = 2.5/13$），Hoeffding 给出 $0.77$，而精确尾为 $0.27$——没有任何不等式能从 $13$ 次抛掷中造出证据。
:::

::: {.col .fig}
@!mdl-concentration-generalization-the-tail-race-in-code
:::
:::
:::

::: {.slide title="次高斯随机变量与方差代理"}
[Generalizing Beyond Bounded Support]{.kicker}

Hoeffding 的证明只要求中心化 MGF 被高斯的 MGF 界住。若随机变量 $X$ 满足下式，则称它**次高斯**，*方差代理*为 $\sigma^2$：

$$\mathbb{E}\bigl[e^{\lambda(X - \mathbb{E}[X])}\bigr] \le \exp\!\left(\frac{\lambda^2 \sigma^2}{2}\right) \qquad \text{for all } \lambda \in \mathbb{R}$$

- **典型的次高斯族：** (1) $\mathcal{N}(\mu, \sigma^2)$ 的代理为 $\sigma^2$ 且取等号；(2) 任何有界变量 $X \in [a,b]$ 由 Hoeffding 引理代理为 $\sigma^2 = (b-a)^2/4$；(3) Rademacher 符号 $\xi \in \{-1, +1\}$ 的代理为 $\sigma^2 = 1$。
- **平均下保持：** 若 $X_1, \dots, X_n$ 独立且为 $\sigma^2$-次高斯，则 $\bar{X}$ 为 $(\sigma^2/n)$-次高斯，并满足 $P(\lvert\bar{X} - \mathbb{E}[\bar{X}]\rvert \ge t) \le 2e^{-nt^2/(2\sigma^2)}$。
- **为什么 $\sigma^2$ 是代理：** 把两边展开到 $O(\lambda^2)$ 可见 $\operatorname{Var}(X) \le \sigma^2$；对错误率 $2\%$ 的 $0/1$ 损失，$\operatorname{Var}(X) = 0.0196$ 比 Hoeffding 的最坏情况代理 $1/4$ 小 $12.7\times$。
:::

::: {.slide title="平方高斯为何只是次指数的"}
[Two-Regime MGF Bounds]{.kicker}

::: {.cols .vc}
::: {.col}
$$P\bigl(\lvert\bar{X} - \mathbb{E}[\bar{X}]\rvert \ge t\bigr) \le 2\exp\!\left(-\frac{n}{2}\min\!\left(\frac{t^2}{\nu^2},\, \frac{t}{\alpha}\right)\right)$$

- **$\lambda = 1/2$ 处的 MGF 极点：** 对 $x_i \sim \mathcal{N}(0, 1)$，$\mathbb{E}[e^{\lambda(x_i^2 - 1)}] = e^{-\lambda}/\sqrt{1 - 2\lambda}$ 在 $\lambda \ge 1/2$ 处爆掉，故只在 $|\lambda| \le 1/\alpha$ 内被 $e^{\lambda^2\nu^2/2}$ 界住。
- **两个尾区域：** 小 $t \le \nu^2/\alpha$ 时为无约束高斯尾 $e^{-nt^2/(2\nu^2)}$；大 $t > \nu^2/\alpha$ 时为在边界处截断的指数尾 $e^{-nt/(2\alpha)}$。
:::

::: {.col .fig}
@fig:ch36-prob-subexp-window
:::
:::
:::

::: {.slide title="Bernstein 不等式：利用小方差"}
[Variance-Aware Concentration]{.kicker}

当有界变量 $\lvert X_i - \mathbb{E}[X_i]\rvert \le M$ 的方差也很小，即 $\operatorname{Var}(X_i) \le \sigma^2 \ll M^2$ 时，**Bernstein 不等式**同时追踪两个矩，从而在次高斯与次指数区域之间架起桥梁：

$$P\bigl(\lvert\bar{X} - \mathbb{E}[\bar{X}]\rvert \ge t\bigr) \le 2\exp\!\left(-\frac{nt^2}{2\bigl(\sigma^2 + Mt/3\bigr)}\right)$$

@!mdl-concentration-generalization-sub-gaussian-and-sub-exponential-variables-1

- **弥合与 CLT 的差距：** 在 $n = 10{,}000$ 张图像、$2\%$ 错误率时，用最坏情况真实方差 $(\hat{p}+t)(1-\hat{p}-t)$ 求解不动点方程，得到严格有保证的半宽 **$\pm 0.43\%$**——比 Hoeffding 的 $\pm 1.36\%$ 紧 $3\times$ 以上。
:::

::: {.slide title="高维悖论：高斯的空虚众数"}
[Concentration of Measure in R^d]{.kicker}

::: {.cols .vc}
::: {.col}
- **$\mathbf{x} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{784})$ 住在哪里？** 尽管密度 $(2\pi)^{-d/2}e^{-\|\mathbf{x}\|^2/2}$ 在原点 $\mathbf{0}$ 最高，落进距原点 $14$ 以内的概率为 $\approx 10^{-110}$。
- **密度对阵球面体积：** 在半径 $r = \|\mathbf{x}\|$ 的球壳上积分，是用爆炸的表面积 $\propto r^{d-1}$ 乘以衰减的密度 $e^{-r^2/2}$：
  $$p(r) \propto r^{d-1}e^{-r^2/2}$$
- **薄壳：** 径向密度在 $r_{\mathrm{mode}} = \sqrt{d - 1} \approx \sqrt{d}$ 处达到峰值。在 $d = 784$ 时，几乎所有概率质量都位于半径 $\sqrt{784} = 28.0 \pm 0.7$ 的薄壳中。
:::

::: {.col .fig}
@fig:mdl-prob-conc-shell
:::
:::
:::

::: {.slide title="定理：欧几里得范数的集中"}
[The Thin Shell Bound]{.kicker}

把 $\frac{1}{d}\|\mathbf{x}\|^2 = \frac{1}{d}\sum_{i=1}^d x_i^2$ 视为 $d$ 个独立平方高斯变量的样本平均，就把高维几何变成了一个集中不等式：

$$P\!\left(\Biggl\lvert\frac{\|\mathbf{x}\|}{\sqrt{d}} - 1\Biggr\rvert \ge \varepsilon\right) \le 2\exp\!\left(-\frac{d\varepsilon^2}{8}\right) \qquad \text{for all } 0 < \varepsilon \le 1$$

1. **次指数坐标：** 幂级数展开表明，对 $\lvert\lambda\rvert \le \frac{1}{4}$ 有 $\mathbb{E}[e^{\lambda(x_i^2 - 1)}] = \frac{e^{-\lambda}}{\sqrt{1-2\lambda}} \le e^{2\lambda^2}$，故每个 $x_i^2$ 都是 $(\nu = 2, \alpha = 4)$-次指数的。
2. **平方范数的集中：** 取 $n = d$、$t = \varepsilon \le 1$ 应用次指数尾界得到 $P\bigl(\bigl\lvert\frac{\|\mathbf{x}\|^2}{d} - 1\bigr\rvert \ge \varepsilon\bigr) \le 2\exp\bigl(-\frac{d}{2}\min(\frac{\varepsilon^2}{4}, \frac{\varepsilon}{4})\bigr) = 2e^{-d\varepsilon^2/8}$。
3. **从平方范数到范数：** 令 $z = \|\mathbf{x}\|/\sqrt{d} \ge 0$，只要 $\lvert z - 1\rvert \ge \varepsilon$，由于 $z + 1 \ge 1$ 就有 $\lvert z^2 - 1\rvert = \lvert z - 1\rvert(z + 1) \ge \varepsilon$。
:::

::: {.slide title="壳的厚度在所有维数下保持不变"}
[O(1) Width at Radius sqrt(d)]{.kicker}

半径 $\sqrt{d}$ 周围的壳有多厚？由于 $\mathbb{E}[x_i^4] = 3$，每个平方坐标的方差为 $\operatorname{Var}(x_i^2) = 3 - 1 = 2$，故 $\operatorname{Var}(\|\mathbf{x}\|^2) = 2d$。在 $d$ 附近线性化平方根表明，壳的厚度与维数无关：

$$\|\mathbf{x}\| = \sqrt{\|\mathbf{x}\|^2} \approx \sqrt{d} + \frac{\|\mathbf{x}\|^2 - d}{2\sqrt{d}} \implies \operatorname{sd}\bigl(\|\mathbf{x}\|\bigr) \approx \frac{\sqrt{2d}}{2\sqrt{d}} = \frac{1}{\sqrt{2}} \approx 0.71$$

@!mdl-distributions-multivariate-gaussian-1
:::

::: {.slide title="高维随机向量的近似正交性"}
[Angles in High Dimension]{.kicker}

::: {.cols .vc}
::: {.col}
$$P\bigl(\lvert\cos(\mathbf{x}, \mathbf{u})\rvert \ge \varepsilon\bigr) \le 2e^{-d\varepsilon^2 / 2}, \qquad \mathbb{E}\bigl[\lvert\cos(\mathbf{x}, \mathbf{y})\rvert\bigr] \approx \sqrt{\frac{2}{\pi d}}$$

- **不等极差 Hoeffding：** 对单位向量 $\mathbf{u}$ 与随机符号 $\mathbf{x} \in \{\pm 1\}^d$，$Y_i = u_i x_i \in [-|u_i|, |u_i|]$ 满足 $\sum (2|u_i|)^2 = 4$，使 $\langle\mathbf{x}, \mathbf{u}\rangle = O(1)$ 而 $\|\mathbf{x}\| = \sqrt{d}$。
- **嵌入基线（$d = 784$）：** 随机向量的 $\mathrm{sd}(\cos) = 1/\sqrt{784} = 0.036$（$90^\circ \pm 2.1^\circ$），故 $\cos = 0.30$ 是一个 $>8\sigma$ 的信号。
:::

::: {.col .fig}
@fig:ch36-prob-random-ortho
:::
:::
:::

::: {.slide title="打包指数级多的准正交向量"}
[The Union Bound in R^d]{.kicker}

::: {.cols .vc}
::: {.col}
$$P\Bigl(\max_{i < j} \lvert\cos(\mathbf{x}_i, \mathbf{x}_j)\rvert \ge \varepsilon\Bigr) < m^2 e^{-d\varepsilon^2 / 2} \le \delta \iff m \le \sqrt{\delta}\,\exp\!\left(\frac{d\varepsilon^2}{4}\right)$$

- **严格正交对阵准正交容量：** 严格正交（$\cos = 0$）在 $\mathbb{R}^d$ 中至多容纳 $m = d$ 个向量。
- **$\mathbb{R}^{784}$ 中的指数级空间：** 允许 $|\cos| < \varepsilon$ 时，$\varepsilon = 0.2$ 可打包 $m \approx 570$ 个向量，$\varepsilon = 0.3$ 时可打包 **$m \approx 10^7$ 个向量**（$\delta = 0.05$）。
:::

::: {.col .fig}
@fig:ch36-prob-exponential-packing
:::
:::
:::

::: {.slide title="成对欧氏距离对比度的坍缩"}
[Curse of Dimensionality for Nearest Neighbors]{.kicker}

对两个独立高斯向量 $\mathbf{x}, \mathbf{y} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_d)$，其差服从 $\mathbf{x} - \mathbf{y} \sim \mathcal{N}(\mathbf{0}, 2\mathbf{I}_d)$，故 $\|\mathbf{x} - \mathbf{y}\| / \sqrt{2d}$ 以尾 $2e^{-d\varepsilon^2/8}$ 集中在 $1$ 附近：

@!mdl-concentration-generalization-measuring-the-shell

- **所有随机点都变得等距：** 对 $\binom{n}{2}$ 个对应用并集界，只要 $d \ge \frac{8}{\varepsilon^2}\log(n^2/\delta)$，$n$ 个随机点之间的所有两两距离就都落在 $(1 \pm \varepsilon)\sqrt{2d}$ 内。在 $d = 2000$ 时，$200$ 个随机邻居中最远的只比最近的远 $8\%$。
:::

::: {.slide title="推论 1：跨深度的权重初始化"}
[LeCun & He Initialization Fluctuations]{.kicker}

::: {.cols .vc}
::: {.col}
$$\rho_k = \frac{\|\mathbf{h}_k\|^2}{\|\mathbf{h}_{k-1}\|^2}, \qquad \mathbb{E}[\rho_k] = 1, \qquad \operatorname{Var}(\rho_k) = \frac{5}{d}$$

- **单层涨落：** 在 He 初始化（$W_{ij} \sim \mathcal{N}(0, 2/d)$）下，宽度为 $d$ 的 ReLU 层的涨落为 $\operatorname{sd}(\rho_k) = \sqrt{5/d} \approx 10\%$（$d = 512$）。
- **纵横比 $K/d$：** 跨深度 $K$，$\operatorname{Var}\bigl(\log\frac{\|\mathbf{h}_K\|^2}{\|\mathbf{h}_0\|^2}\bigr) \approx \frac{5K}{d}$，需要 $K \ll d$（或 LayerNorm / 残差连接）来防止范数漂移。
:::

::: {.col .fig}
@fig:ch36-prob-depth-norm-drift
:::
:::
:::

::: {.slide title="Johnson–Lindenstrauss 与球面潜码弧"}
[Random Projections & Generative Interpolation]{.kicker}

::: {.cols .vc}
::: {.col}
- **Johnson–Lindenstrauss 投影：** 元素为 $\mathcal{N}(0, 1/k)$ 的随机矩阵 $\mathbf{A} \in \mathbb{R}^{k \times d}$ 一旦满足 $k \ge \frac{8}{\varepsilon^2}\log\frac{n^2}{\delta}$，就能把 $n$ 个点之间的所有两两距离保持在 $1 \pm \varepsilon$ 以内（与 $d$ 无关）。
- **球面插值（Slerp）对阵线性插值（Lerp）：** 因为 $\mathbf{z}_1, \mathbf{z}_2 \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_d)$ 的范数为 $\approx \sqrt{d}$、夹角约为 $\theta \approx 90^\circ$，它们的线性中点范数为 $\sqrt{d/2} \approx 0.71\sqrt{d}$（落入空虚内部），而 Slerp 留在 $\sqrt{d}$ 的训练壳上。
:::

::: {.col .fig .big}
@fig:ch36-prob-slerp-vs-lerp
:::
:::
:::

::: {.slide title="陷阱：单平均界在模型选择后失效"}
[The Bridge to Uniform Convergence]{.kicker}

本节每个集中不等式（Hoeffding、Bernstein 与次指数范数界）都建立在一个关键假设之上：

::: {.d2l-note .warn}
**固定变量假设：** 被平均的随机变量（测试集上的分类器 $f$，或被投影的向量 $\mathbf{v}$）必须在随机样本 $S$ 抽取**之前**选定并固定。
:::

- **训练与模型选择期间会发生什么？** 学习算法检视数据集 $S$，评估成千上万个（乃至无穷多个）候选函数 $f \in \mathcal{F}$，并选出经验上的赢家 $\hat{f} = \operatorname{argmin}_{f \in \mathcal{F}} \hat{R}_S(f)$。
- **最小值的选择偏差：** 即便每个候选的真实风险都是 $R(f) = 0.5$，在 $n = 100$ 个样本上 $1{,}000$ 个经验平均中的最佳者也会系统性地落在 $0.34$ 附近。要为依赖数据的选择 $\hat{f}$ 提供保证，需要对整个函数类 $\mathcal{F}$ 的**一致收敛**（§{sec_mdl-generalization-bounds}）。
:::

::: {.slide title="比较各种集中尾界"}
[Markov, Chebyshev, Hoeffding, Bernstein, Sub-Exponential]{.kicker}

::: {.cols .vc}
::: {.col}
- **多项式对阵指数：** 马尔可夫（$1/\delta$）与切比雪夫（$1/(\delta t^2)$）只用一两个矩，在小 $\delta$ 处会爆炸。
- **由 MGF 驱动的指数尾：** 次指数、Hoeffding 与 Bernstein 界借助 $e^{\lambda X}$ 利用所有矩，样本量只按 $\log(2/\delta)$ 对数增长。
- **方差意识：** Bernstein 用真实方差 $\sigma^2$ 替换 Hoeffding 的最坏情况极差 $(b-a)^2$。
:::

::: {.col .fig .big}
@fig:ch36-prob-tail-bounds-ladder
:::
:::
:::

::: {.slide title="概念检查：集中与高维"}
[Check Your Understanding]{.kicker}

1. **$99\%$ 置信度的测试集规模：** 对 $0/1$ 分类损失使用 Hoeffding 不等式，要保证经验精度在真实精度的 $\pm 1\%$（$t = 0.01$）以内且置信度为 $99\%$（$\delta = 0.01$），需要多少个留出测试样本？
2. **潜码弦中点对阵薄壳：** 两个独立潜向量 $\mathbf{z}_1, \mathbf{z}_2 \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{512})$ 被线性平均成中点 $\mathbf{z}_{\mathrm{mid}} = \frac{1}{2}(\mathbf{z}_1 + \mathbf{z}_2)$。$\mathbf{z}_1$、$\mathbf{z}_2$ 与 $\mathbf{z}_{\mathrm{mid}}$ 的典型欧氏范数各是多少？
3. **为什么低错误率时 Bernstein 胜过 Hoeffding：** 对在 $n = 10{,}000$ 张图像上错误率为 $1\%$ 的分类器，为什么 Hoeffding 的置信区间比 Bernstein 的宽 $3\times$ 以上？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. $n \ge \frac{\log(2/\delta)}{2t^2} = \frac{\log(200)}{2 \times 10^{-4}} \approx \frac{5.2983}{0.0002} = 26{,}492$ 个测试样本。
2. 典型抽样的 $\|\mathbf{z}_1\| \approx \|\mathbf{z}_2\| \approx \sqrt{512} \approx 22.6 \pm 0.7$，而 $\mathbf{z}_{\mathrm{mid}} \sim \mathcal{N}(\mathbf{0}, \frac{1}{2}\mathbf{I}_{512})$ 的典型范数为 $\sqrt{256} = 16.0 \pm 0.5$，比训练壳低 $9$ 个以上壳标准差。
3. Hoeffding 用最坏情况方差代理 $\sigma^2 = 1/4 = 0.25$（只在 $p = 0.5$ 处达到）界住每个 $[0,1]$ 变量，而 Bernstein 使用真实 Bernoulli 方差 $\sigma^2 = 0.01 \times 0.99 \approx 0.01$，后者小 $25\times$。
:::
:::

::: {.slide title="总结：集中与高维几何"}
[Key Takeaways]{.kicker}

| 概念 | 数学形式 | 统计与深度学习中的作用 |
| :--- | :--- | :--- |
| **Chernoff 方法** | $P(S \ge nt) \le \inf_{\lambda > 0} e^{-\lambda nt}\prod_{i=1}^n \mathbb{E}[e^{\lambda X_i}]$ | 把独立和变成 MGF 之积以获得指数衰减 |
| **Hoeffding 不等式** | $\lvert\bar{X} - \mu\rvert \le (b-a)\sqrt{\frac{\log(2/\delta)}{2n}}$ w.p. $\ge 1-\delta$ | 无分布的有限样本误差棒；$\log(1/\delta)$ 使并集界可行 |
| **Bernstein 不等式** | $P(\lvert\bar{X} - \mu\rvert \ge t) \le 2\exp\!\left(-\frac{nt^2}{2(\sigma^2 + Mt/3)}\right)$ | 当误差方差 $\sigma^2 \ll (b-a)^2/4$ 时收紧置信区间 |
| **高斯薄壳** | $P\bigl(\bigl\lvert\frac{\|\mathbf{x}\|}{\sqrt{d}} - 1\bigr\rvert \ge \varepsilon\bigr) \le 2e^{-d\varepsilon^2/8}$；$\operatorname{sd}(\|\mathbf{x}\|) \approx \frac{1}{\sqrt{2}}$ | $\mathcal{N}(\mathbf{0}, \mathbf{I}_d)$ 住在半径为 $\sqrt{d}$、厚度 $O(1)$ 的壳上；需要 Slerp |
| **近似正交性** | $P(\lvert\cos(\mathbf{x}, \mathbf{u})\rvert \ge \varepsilon) \le 2e^{-d\varepsilon^2/2}$ | $\mathbb{R}^d$ 可容纳指数级多（$e^{d\varepsilon^2/4}$）的准正交方向 |
| **深度与随机投影** | $\operatorname{Var}\bigl(\log\frac{\|\mathbf{h}_K\|^2}{\|\mathbf{h}_0\|^2}\bigr) \approx \frac{5K}{d}$；JL $k \ge \frac{8}{\varepsilon^2}\log\frac{n^2}{\delta}$ | 解释为何 He 初始化需要 $K \ll d$，以及为何 $O(\log n)$ 的投影能保持距离 |
:::
