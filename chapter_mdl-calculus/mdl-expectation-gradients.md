# 期望及其梯度
:label:`sec_mdl-expectation-gradients`

到目前为止我们最小化的几乎所有损失都是平均：示例小批量上的平均、随机 dropout 掩码上的平均，或注入到输入中的噪声上的平均。只要随机性的来源不依赖于模型参数，对这种平均求微分就很简单：平均的导数等于导数的平均，因此小批量梯度下降直接计算它而不需要任何额外机制。困难出现在参数控制概率分布本身时：变分自编码器从由其编码器产生均值和方差的分布中抽取潜变量码；策略梯度智能体 (:numref:`sec_policygradient`) 从它正在改进的策略本身中采样动作。在这两种情况下，目标都是对样本分布随参数变动而变动的期望，然而样本一旦抽取出来就只是一个数，它不携带生成它的参数的任何记忆。

考虑这类问题中最简单的一个。设 $X\sim\mathcal N(\theta,1)$ 为均值为 $\theta$、方差为 $1$ 的正态随机变量，取期望平方损失

$$
\ell(\theta)=\mathbb{E}\bigl[X^2\bigr]=\theta^2+1 .
$$

闭式解立即可得，写 $X=\theta+Z$ 其中 $Z$ 为标准正态：$\mathbb{E}[(\theta+Z)^2]=\theta^2+2\theta\,\mathbb{E}[Z]+\mathbb{E}[Z^2]$，其中由对称性 $\mathbb{E}[Z]=0$ 且 $\mathbb{E}[Z^2]=1$ (:numref:`subsec_mdl-integration-by-parts`)。在 $\theta=1.5$ 处，精确导数为 $\ell'(1.5)=3$。然而在实践中，模型可以抽取 $X$ 的样本，却无法闭式计算 $\ell(\theta)$。那么，如何仅从样本估计 $\ell'(\theta)$？

微积分提供了两种根本不同的答案。两者都把期望写成积分 (:numref:`sec_mdl-integral_calculus`)，再把导数移入其中。往后它们分道扬镳：*得分函数（score-function）* 估计器对概率密度求微分而不动样本，而 *路径式（pathwise）* 估计器对样本求微分而不动噪声密度。两种方法没有一种在所有场景中都占优，比较它们 (:numref:`subsec_mdl-stochastic-gradient-estimators`) 是本节的核心目标。首先，我们简要回顾期望如何写成积分，并确立何时可以把导数移入积分——因为这一步正是微妙错误可能潜入之处。

```{.python .input #mdl-expectation-gradients-expectations-and-their-gradients}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #mdl-expectation-gradients-expectations-and-their-gradients}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #mdl-expectation-gradients-expectations-and-their-gradients}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #mdl-expectation-gradients-expectations-and-their-gradients}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 期望作为积分
:label:`subsec_mdl-integration-in-probability`

在求微分之前，先固定密度与期望的记号。概率章节详细发展了这两个概念 (:numref:`sec_mdl-random_variables`)；在此我们用上一节的积分语言重述之。定义域 $\mathcal X$ 上的概率 **密度** 是取值为非负且总积分等于 $1$ 的函数：

$$
p(x)\ge 0, \qquad \int_{\mathcal X} p(x)\,dx = 1 .
$$
:eqlabel:`eq_mdl-density`

具有密度 $p$ 的随机变量 $X$ 落在区间 $[a, b]$ 上的概率，就是 $p$ 在该区间上的面积，$P(a\le X\le b)=\int_a^b p(x)\,dx$ (:numref:`sec_mdl-random_variables`)。由于密度度量的是单位长度上的概率而非概率本身，其值可以超过 $1$；例如 $[\frac12]$ 上的均匀密度在其支集上处处等于 $2$。我们主要的运行例子是 **标准正态** 分布 $\mathcal N(0,1)$，其密度 $p(z)=e^{-z^2/2}/\sqrt{2\pi}$ 由 :numref:`sec_mdl-integral_calculus` 中的高斯积分归一化。

**期望（expectation）** 计算 $X$（或函数 $g(X)$）的加权平均，按各结果出现的概率密度加权：

$$
\mathbb{E}[X] = \int_{\mathcal X} x\,p(x)\,dx,
\qquad
\mathbb{E}[g(X)] = \int_{\mathcal X} g(x)\,p(x)\,dx .
$$
:eqlabel:`eq_mdl-expectation`

只要积分绝对收敛，$\int_{\mathcal X}|g(x)|\,p(x)\,dx<\infty$，期望 $\mathbb{E}[g(X)]$ 就有定义。重尾分布可能违反这个条件；例如练习 :exref:`ex_mdl-integral-calculus-heavy-tails` 中的 Cauchy 密度就没有有限的均值。

在深度学习中，期望很少具有闭式解，而且经常居住在数干维的空间里，在网格上做数值求积根本行不通。取而代之的是，我们从 $p$ 中抽取独立样本 $x_1,\ldots,x_n$ 并形成样本平均 $\frac1n\sum_{i=1}^n g(x_i)$，即 *蒙特卡洛（Monte Carlo）* 估计。若单个样本 $g(X)$ 的标准差为 $\sigma$，则蒙特卡洛平均的均方根误差为 $\sigma/\sqrt n$，与维数无关 (:numref:`subsec_mdl-monte-carlo`)。本节中的两个梯度估计器都是这种形式的蒙特卡洛平均。因为两者对同一真实梯度都无偏，它们只差在单个样本的散布上，因此单个样本的标准差 $\sigma$ 是比较它们的天然标尺。

## ，积分号下求微分

### 交换导数与积分

我们的玩具损失 $\ell(\theta)=\mathbb{E}[X^2]$ 是一个随参数 $\theta$ 变化的积分。一般地，参数可以通过两个位置影响积分：通过积分限（微积分基本定理，见 :numref:`sec_mdl-integral_calculus`），或通过被积函数本身。

当积分限固定、只有被积函数依赖于 $\theta$ 时，我们通过把导数移入积分来求微分：

$$
\frac{d}{d\theta} \int f(x, \theta)\,dx
= \int \frac{\partial f}{\partial\theta}(x, \theta)\,dx .
$$
:eqlabel:`eq_mdl-diff-under-integral`

几何上，总面积的变化率等于高度的逐点变化率的积分。我们将这种导数与积分的交换称为 *交换（swap）*；两个梯度估计器都依赖它。初看起来这个恒等式无害：导数是差商的极限，积分是和的极限，有限的和与差总是可交换的。然而交换两个极限从来不是自动的，需要正则条件。在 $x$ 的有界区间上，$\partial_\theta f$ 对两个变量的联合连续性就够了。在无界域上，我们还需要一个可积的控制函数 $M(x)$，使得对 $\theta$ 附近的所有 $\theta'$ 都有 $|\partial_\theta f(x,\theta')|\le M(x)$（这直接来自支配收敛定理，此处引自 :cite:`Folland.1999` 不加证明）。对于运行示例 $f(x,\theta)=x^2p_\theta(x)$ 与正态密度，这样的控制界总是存在，因为高斯尾部比任何多项式的增长衰减得都更快。

### 莱布尼茨法则

当积分限也随 $\theta$ 移动时，简单的交换不完整且给出错误答案。莱布尼茨法则提供了缺失的边界项：内部的改变与扫过的边界简单相加 (:numref:`fig_mdl-leibniz-boundary`)。

**命题（莱布尼茨法则）。** *设 $f$ 与 $\partial_\theta f$ 在区域 $\{(x,\theta):x\in[a(\theta),b(\theta)]\}$（其中 $\theta$ 取开区间）上连续，且 $a$、$b$ 可微。则*

$$
\frac{d}{d\theta} \int_{a(\theta)}^{b(\theta)} f(x, \theta)\,dx
= \int_{a(\theta)}^{b(\theta)} \frac{\partial f}{\partial\theta}(x,\theta)\,dx
+ f\bigl(b(\theta), \theta\bigr)\,b'(\theta)
- f\bigl(a(\theta), \theta\bigr)\,a'(\theta) .
$$
:eqlabel:`eq_mdl-leibniz`

**证明。** 定义 $H(\alpha,\beta,\theta)=\int_\alpha^\beta f(x,\theta)\,dx$。由微积分基本定理，$\partial_\beta H=f(\beta,\theta)$ 且 $\partial_\alpha H=-f(\alpha,\theta)$，而在有界区间 $[\alpha,\beta]$ 上的交换给出 $\partial_\theta H=\int_\alpha^\beta\partial_\theta f\,dx$。由于三个偏导数都连续，多元链式法则 (:numref:`sec_mdl-chain-rule-graphs`) 适用于复合 $\theta\mapsto H(a(\theta),b(\theta),\theta)$，并把三项分别按 $a'(\theta)$、$b'(\theta)$ 和 $1$ 加权相加。$\blacksquare$

![$[0,\theta]$ 上 $f(x,\theta)=x/\theta$（均匀分布的例子）的莱布尼茨法则。当 $\theta$ 增加 $d\theta$ 时，被积函数曲线移到 $f(\cdot,\theta+d\theta)$（虚线；此处它下降，因此阴影区域代表失去的面积），同时右边界向外移动，扫过一条高度为 $f(b,\theta)$、宽度为 $b'\,d\theta$ 的窄条。](../img/mdl-cal-leibniz-boundary.svg)
:label:`fig_mdl-leibniz-boundary`

忽略边界项并不是小瑕疵；它可能翻转导数的符号。设 $X$ 在 $[0,\theta]$ 上均匀分布，密度在该区间上为 $1/\theta$。其均值为

$\mathbb{E}[X]=\int_0^\theta\frac x\theta\,dx=\frac\theta2$，导数为 $+\tfrac12$。只对被积函数求微分得到 $\int_0^\theta-\frac{x}{\theta^2}\,dx=-\tfrac12$，符号错了。加上上边界贡献 $f(\theta,\theta)\,b'(\theta)=\frac\theta\theta\cdot1=1$ 恢复真导数 $-\tfrac12+1=+\tfrac12$。只要分布的支集依赖于参数，单独的交换就不合法（练习 :exref:`ex_mdl-integral-calculus-moving-support` 算出了 $\mathbb{E}[X^2]$）。

### 对数-积分-指数（Log-Integral-Exp）

交换也产生对数-求和-指数函数在连续情形下的对应物。对 $\log\int e^{\theta x}p(x)\,dx$ 应用链式法则并与 :eqref:`eq_mdl-diff-under-integral` 结合得到

$$
\frac{d}{d\theta}\log\int e^{\theta x}p(x)\,dx=\frac{\int x\,e^{\theta x}p(x)\,dx}{\int e^{\theta x}p(x)\,dx}.
$$

右端是 $x$ 在指数 *倾斜* 密度（与 $e^{\theta x}p(x)$ 成正比）之下的均值。对标准正态密度，通过 $\theta z-\tfrac12z^2=\tfrac12\theta^2-\tfrac12(z-\theta)^2$ 配方可知倾斜密度为 $\mathcal N(\theta,1)$，且 $\log\mathbb{E}[e^{\theta Z}]=\theta^2/2$，其导数 $\theta$ 正是倾斜均值。正如对数-求和-指数的梯度是 softmax 向量，对数-积分-指数的梯度是一个期望。我们将在 :numref:`sec_mdl-exponential-family` 中把这一恒等式再次遇到，即对数配分函数的导数 $A'(\eta)$。

## 得分函数与路径式梯度
:label:`subsec_mdl-stochastic-gradient-estimators`

把交换应用于期望损失得到 $\int g(x)\,\partial_\theta p_\theta(x)\,dx$。很遗憾，我们无法直接用蒙特卡洛采样估计这个积分：$\partial_\theta p_\theta$ 不是概率密度（它可正可负且积分为零），因此我们没法从它采样。两个简单的恒等式把这个积分改写成样本能估计的期望。

### 得分函数估计器

设 $p_{\boldsymbol\theta}$ 是由 $\boldsymbol\theta$ 参数化的密度。对 $\log p_{\boldsymbol\theta}(x)$ 应用链式法则得到 **对数-导数恒等式**：

$$
\nabla_{\boldsymbol\theta}\,p_{\boldsymbol\theta}(x)=p_{\boldsymbol\theta}(x)\,\nabla_{\boldsymbol\theta}\log p_{\boldsymbol\theta}(x).
$$
:eqlabel:`eq_mdl-log-derivative`

文字地说，密度的梯度等于密度本身乘以其对数的梯度，该向量称为 **得分（score）** $\nabla_{\boldsymbol\theta}\log p_{\boldsymbol\theta}$。只要交换合法且 $p_{\boldsymbol\theta}$ 的支集不随 $\boldsymbol\theta$ 移动，得分的期望为零：
$\mathbb{E}[\nabla_{\boldsymbol\theta}\log p_{\boldsymbol\theta}(X)]=\int\nabla_{\boldsymbol\theta}p_{\boldsymbol\theta}\,dx=\nabla_{\boldsymbol\theta}\int p_{\boldsymbol\theta}\,dx=\nabla_{\boldsymbol\theta}1=\mathbf 0$。$[0,\theta]$ 上的均匀密度说明了固定支集为何必不可少：其得分为 $\partial_\theta\log(1/\theta)=-1/\theta$，期望为 $-1/\theta\ne0$，因为对 $\int_0^\theta p_\theta(x)\,dx=1$ 求微分还带出边界项 $p_\theta(\theta)=1/\theta$。得分均值为零的属性也是 Fisher 信息 (:numref:`sec_mdl-maximum_likelihood`) 的出发点。

把 :eqref:`eq_mdl-log-derivative` 乘以不依赖于 $\boldsymbol\theta$ 的函数 $g(x)$ 并积分，得到 **得分函数恒等式**：

$$
\nabla_{\boldsymbol{\theta}}\,\mathbb{E}_{X\sim p_{\boldsymbol{\theta}}}[g(X)]
=\int g(x)\,\nabla_{\boldsymbol\theta}p_{\boldsymbol\theta}(x)\,dx
= \mathbb{E}\bigl[g(X)\,\nabla_{\boldsymbol{\theta}}\log
p_{\boldsymbol{\theta}}(X)\bigr].
$$
:eqlabel:`eq_mdl-score-function-gradient`

这个恒等式把期望损失的梯度改写为在 $p_{\boldsymbol\theta}$ 下的期望：每个样本的损失 $g(x)$ 都按 $\boldsymbol\theta$ 增强该样本对数概率的强度加权。要用蒙特卡洛估计它，我们抽取样本 $x_i\sim p_{\boldsymbol\theta}$ 并对 $g(x_i)\nabla_{\boldsymbol\theta}\log p_{\boldsymbol\theta}(x_i)$ 取平均。在强化学习中，这是策略梯度方法的 REINFORCE 估计器 (:numref:`sec_policygradient`) :cite:`Williams.1992`。（若 $g$ 也直接依赖于 $\boldsymbol\theta$，乘积法则只需加上项 $\mathbb{E}[\nabla_{\boldsymbol\theta}g(X,\boldsymbol\theta)]$。）

由于得分均值为零，我们可以从 $g(X)$ 中减去任意常数 **基线（baseline）** $b$（不依赖于 $x$）而不引入偏差 (:numref:`sec_baselines`)：
$\mathbb{E}[(g(X)-b)\nabla_{\boldsymbol\theta}\log p_{\boldsymbol\theta}(X)]=\mathbb{E}[g(X)\nabla_{\boldsymbol\theta}\log p_{\boldsymbol\theta}(X)]$。选好 $b$ 可以显著降低估计的方差。

### 路径式估计器

第二个恒等式恢复了样本对 $\boldsymbol\theta$ 的记忆。通常，从 $p_{\boldsymbol\theta}$ 抽样可以通过对辅助噪声变量 $\mathbf z\sim q$（其分布不依赖于 $\boldsymbol\theta$）施加确定性变换 $x=T_{\boldsymbol\theta}(\mathbf z)$ 来实现。例如正态随机变量 $\mathcal N(\mu,\sigma^2)$ 就是 $\mu+\sigma z$，其中 $z\sim\mathcal N(0,1)$。把期望改写为关于 $\mathbf z$ 的积分就完全把 $\boldsymbol\theta$ 从密度中移除，于是交换给出 **路径式恒等式**：

$$
\nabla_{\boldsymbol\theta}\,
\mathbb{E}_{X\sim p_{\boldsymbol\theta}}[g(X)]
=\nabla_{\boldsymbol\theta}\int g\bigl(T_{\boldsymbol\theta}(\mathbf z)\bigr)\,q(\mathbf z)\,d\mathbf z
=\mathbb{E}_{\mathbf z\sim q}
\Bigl[\nabla_{\boldsymbol\theta}\,
 g\bigl(T_{\boldsymbol\theta}(\mathbf z)\bigr)\Bigr].
$$
:eqlabel:`eq_mdl-pathwise-gradient`

该估计器不是对密度求微分，而是直接从样本内部求微分：自动微分追踪从 $\boldsymbol\theta$ 经 $T_{\boldsymbol\theta}$ 进入 $g$ 的路径。这一技巧称为 *重参数化（reparameterization）*，正是变分自编码器反向传播穿过高斯潜变量的方式 :cite:`Kingma.Welling.2014,rezende2014stochastic`。估计器本身更古老：模拟文献早已在路径式与无穷小扰动导数之名下使用它 :cite:`Mohamed.Rosca.Figurnov.ea.2020`。正确使用要求 $T_{\boldsymbol\theta}$ 对 $\boldsymbol\theta$ 可微、$g$ 沿路径可微（当 $X$ 具有连续密度时 Lipschitz 的 $g$ 就够），以及交换所需的可积控制界。注意，即使 $X$ 的支集随 $\boldsymbol\theta$ 移动，边界项也从不出现，因为积分是关于 $\mathbf z$（其密度 $q$ 保持固定）取的。

对 $g$ 的可微性要求不是可以忽略的技术细节。考虑阶跃函数 $g(x)=\mathbf{1}(x>0)$（$x>0$ 时为 $1$，否则为 $0$），其中 $X=\theta+z$。真期望 $\mathbb{E}[g(X)]=P(z>-\theta)$ 的导数为 $\varphi(\theta)=e^{-\theta^2/2}/\sqrt{2\pi}$，在 $\theta=1.5$ 处约为 $0.13$。然而路径式样本 $\partial_\theta\mathbf{1}(\theta+z>0)$ 对除单点 $z=-\theta$（概率为零的事件）以外的每个 $z$ 都是 $0$，因此路径式估计器以概率 $1$ 返回 $0$。相比之下，得分函数样本 $\mathbf{1}(x>0)\,z$ 的期望是 $\int_{-\theta}^\infty z\,\varphi(z)\,dz=\bigl[-\varphi(z)\bigr]_{-\theta}^\infty=\varphi(\theta)$，恢复精确导数。由于得分函数估计器从不从 $g$ 或采样步微分，它同样适用于不连续损失和诸如伯努利或类别选择等离散分布——在这些情形中从 $\boldsymbol\theta$ 到样本不存在可微路径。

### 两种估计器的比较

现在我们有了同一导数的两种无偏估计器，而运行示例 $\ell(\theta)=\mathbb{E}[X^2]$（其中 $X=\theta+z$）足够简单，可以手工计算两者的方差。对路径式估计器，单个样本贡献 $\partial_\theta(\theta+z)^2 = 2X$，其方差为 $\textrm{Var}(2X)=4$。对得分函数估计器，正态位置族的得分为 $\partial_\theta\log p_\theta(X)=X-\theta=z$，一个样本贡献 $X^2z$，使用基线 $b$ 时为 $(X^2-b)z$。为求 $X^2z$ 的方差，我们使用标准正态矩 $\mathbb{E}[z^2]=1$、$\mathbb{E}[z^4]=3$ 与 $\mathbb{E}[z^6]=15$，它们都源自 Stein 恒等式 $\mathbb{E}[g'(Z)]=\mathbb{E}[Z\,g(Z)]$ (:numref:`subsec_mdl-integration-by-parts`)。由对称性，$z$ 的所有奇次幂在二阶矩中为零：

$$
\mathbb{E}\bigl[(\theta+z)^4z^2\bigr]=\theta^4\,\mathbb{E}[z^2]+6\theta^2\,\mathbb{E}[z^4]+\mathbb{E}[z^6]=\theta^4+18\theta^2+15.
$$

减去平方均值 $(2\theta)^2$ 剩下方差 $\theta^4+14\theta^2+15$。使方差最小的常数基线恰为 $b^\star=\theta^2+3$，方差降为 $8\theta^2+6$（练习 :exref:`ex_mdl-integral-calculus-quartic-estimators`）。在 $\theta=1.5$ 处，三个单个样本标准差为：路径式 $2$、普通得分函数 $7.18$、带最优基线的得分函数 $4.90$。虽然基线帮助明显，但对这个损失它无法弥合差距，因为对每个 $\theta$ 都有 $8\theta^2+6>4$。

让我们在一次蒙特卡洛模拟中检验全部三个闭式预测。由于路径式导数就是 $2x_i$，这里甚至不需要自动微分。如果代数正确，三个样本标准分别应落在 $2$、$7.18$ 和 $4.90$ 附近，每个样本均值应落在真导数 $3$ 的几个标准误 $\mathrm{sd}/\sqrt n$ 之内。

```{.python .input #mdl-integral-calculus-score-function-and-pathwise-gradients-1}
theta, n = 1.5, 200_000
z = np.random.default_rng().standard_normal(n)     # noise, independent of theta
x = theta + z                                      # samples of N(theta, 1)
pathwise = 2 * x                                   # d/dtheta (theta + z_i)^2
score = x**2 * z                                   # g(x) times the score x - theta
baseline = (x**2 - (theta**2 + 3)) * z             # with the optimal baseline
exact_sd = {'pathwise': 2, 'score': math.sqrt(theta**4 + 14 * theta**2 + 15),
            'score+baseline': math.sqrt(8 * theta**2 + 6)}
print(f'true derivative 2*theta = {2 * theta}')
for name, s in zip(exact_sd, [pathwise, score, baseline]):
    print(f'{name:15s} mean={s.mean():.4f}  sd={s.std():.3f} '
          f'(exact {exact_sd[name]:.3f})  se={s.std() / math.sqrt(n):.4f}')
```

典型运行中，三个均值都落在 $3$ 的几个标准误内，经验标准差与闭式预测相差百分之几。对固定样本预算，路径式估计比普通得分函数估计大约精确 $3.6$ 倍；等价地，普通得分函数估计器需要大约十三倍的样本才能达到同样精度。

然而得出路径式估计器方差总是更小的结论就错了。考虑振荡损失 $g(x)=\sin(\omega x)$，此时期望的导数为 $\omega\cos(\omega\theta)e^{-\omega^2/2}$。路径式样本 $\omega\cos(\omega X)$ 随频率 $\omega$ 缩放，标准差接近 $\omega/\sqrt2$，而得分函数样本 $\sin(\omega X)\,z$ 的标准差至多 $\sqrt{\mathbb{E}[z^2]}=1$，因为 $|\sin|\le1$。只要被积函数振荡剧烈，其导数可以很大而其函数值仍然有界。让我们在 $\omega=1$ 与 $\omega=3$ 处比较两种估计器，复用已抽好的样本。

```{.python .input #integral-score-wins}
for omega in [1, 3]:
    true = omega * math.cos(omega * theta) * math.exp(-omega**2 / 2)
    path, score = omega * np.cos(omega * x), np.sin(omega * x) * z
    print(f'omega={omega}  true={true:+.4f}  pathwise {path.mean():+.4f} '
          f'(sd {path.std():.2f})  score {score.mean():+.4f} (sd {score.std():.2f})')
```

即使在 $\omega=1$，得分函数估计器的散布也更小（大约 $0.5$ 对 $0.7$），而在 $\omega=3$ 处它以三倍优势胜出（大约 $0.7$ 对 $2.1$）。两个样本均值都在几个标准误内与精确导数一致。

没有哪一种估计器在每个问题上都占优。路径式估计器微分 $g$，每当 $g'$ 大时方差就增长；得分函数估计器把 $g$ 乘以得分，每当 $g$ 本身大时方差就增长。在这两种情况下，单个样本的标准差 $\sigma$ 决定达到给定精度所需的样本数。由于 $\sigma$ 也依赖于我们抽样的分布，选择使 $\sigma$ 小的提议分布直接引出重要性采样，我们将在 :numref:`sec_mdl-bayesian-computation` 中讨论。

## 小结

当模型的参数支配其样本的分布时，期望损失的梯度必须先改写为期望，蒙特卡洛采样才能估计它。两种做法都把导数移入积分，这一步需要可积的控制界，且当积分限随参数移动时还需要莱布尼茨法则的边界项。得分函数恒等式对数密度求微分：它适用于任意损失 $g$ 和离散随机变量，尽管其样本与 $g$ 的幅度同量级，没有好基线时会很噪。路径式恒等式穿过重参数化后的样本求微分：它要求 $g$ 可微，且常常（但并非总是）实现低得多的方差。因为两种估计器的均方根误差都是 $\sigma/\sqrt n$ (:numref:`subsec_mdl-monte-carlo`)，单个样本的标准差 $\sigma$ 决定哪个对给定问题更可取。

## 练习

1. **移动的支集。** 设 $X$ 在 $[0,\theta]$ 上均匀分布，$\theta>0$，于是
   $\ell(\theta)=\mathbb{E}[X^2]=\int_0^\theta \tfrac{x^2}{\theta}\,dx=\tfrac{\theta^2}{3}$
   且 $\ell'(\theta)=\tfrac{2\theta}{3}$。
    1. 用莱布尼茨法则 :eqref:`eq_mdl-leibniz` 对 $\ell$ 求微分。结果的哪一部分来自普通交换 :eqref:`eq_mdl-diff-under-integral`，哪一部分被遗漏？
    1. 在支集上，$\log p_\theta(x)=-\log\theta$。计算得分函数估计器
       $X^2\,\partial_\theta\log p_\theta(X)$
       的期望（:eqref:`eq_mdl-score-function-gradient`）。再令 $g$ 在
       $[0,\infty)$ 上连续。
       证明 $g(X)\,\partial_\theta\log p_\theta(X)$ 的均值等于对
       $\mathbb{E}[g(X)]=\int_0^\theta g(x)\,p_\theta(x)\,dx$ 应用普通交换 :eqref:`eq_mdl-diff-under-integral`。
       它作为 $\frac{d}{d\theta}\mathbb{E}[g(X)]$ 的估计偏差是多少（用 $g(\theta)$ 和 $\theta$ 表示）？
    1. 写 $X=\theta U$，其中 $U$ 在 $[0,1]$ 上均匀分布，并计算
       路径式估计器 :eqref:`eq_mdl-pathwise-gradient} 的
       期望。为何它不需要边界项，尽管 $X$ 的支集随 $\theta$ 移动？
   :exlabel:`ex_mdl-integral-calculus-moving-support`

1. [code] **四次损失的估计器方差。** ● 设
   $X\sim\mathcal N(\theta,1)$，写 $X=\theta+z$，并令
   $s(X)=\partial_\theta\log p_\theta(X)=z$ 为得分。
    1. 取 $g(X)=X^4$，于是
       $\frac{d}{d\theta}\mathbb{E}[X^4]=4\theta^3+12\theta$。从
       :eqref:`eq_mdl-pathwise-gradient` 推出单个样本路径式估计器，从
       :eqref:`eq_mdl-score-function-gradient} 推出单个样本得分函数估计器。
       利用练习 :exref:`ex_mdl-integral-calculus-gaussian-normalizers` (b) 的恒等式证明两者均值都是 $4\theta^3+12\theta$。
    1. 对常数基线 $b$，证明 $(g(X)-b)\,s(X)$ 的方差在
       $b^\star=\mathbb{E}[g(X)s(X)^2]/\mathbb{E}[s(X)^2]$ 处最小。对 $g(X)=X^2$，证明 $b^\star=\theta^2+3$，并用 $\mathbb{E}[z^2]=1$、$\mathbb{E}[z^4]=3$、$\mathbb{E}[z^6]=15$ 推出文中引用的三个方差 $4$、$\theta^4+14\theta^2+15$ 与 $8\theta^2+6$。
    1. 在 $g(X)=X^4$ 处求 $b^\star$。在 $\theta\in\{0,1,2\}$ 处用 $10^6$ 个样本估计路径式估计器、得分函数估计器和带基线的得分函数估计器的标准差。基线收益在哪个 $\theta$ 处最大，它能否弥合与路径式估计器的差距？从 $g'$ 与 $g$ 的尺寸阐明排序。
    1. 在 $\theta=1.5$ 处取 $g(x)=\mathbf{1}(x>0)$。文中证明了路径式估计器对几乎每个样本都是 $0$，而得分函数估计器 $\mathbf{1}(x>0)\,z$ 的正确均值为 $\varphi(\theta)=0.1295$。用模拟验证两者。
   :exlabel:`ex_mdl-integral-calculus-quartic-estimators`

1. [extended] **穿过抛硬币的梯度。** ●● 当 $x$ 是离散选择时，从 $\theta$ 到样本不存在可微路径，路径式估计器不存在。诸如 Gumbel-softmax :cite:`Jang.Gu.Poole.2017,Maddison.Mnih.Teh.2017` 的连续松弛构造可微替身，而直通（straight-through）估计器 :cite:`Bengio.Leonard.Courville.2013` 前向用硬样本、反向用替身；两者对原目标都有偏。本问题度量这种偏差。
   :citet:`Tucker.Mnih.Maddison.ea.2017` 在一个玩具问题上演示它。单个伯努利变量 $b\in\{0,1\}$ 满足 $P(b=1)=\sigma(\theta)$，其中 $\theta$ 为 logit，目标是 $\ell(\theta)=\mathbb{E}[(b-t)^2]$，目标值 $t=0.45$。设 $U$ 在 $(0,1)$ 上均匀，令 $\zeta=\log U-\log(1-U)$，对温度 $\tau>0$ 令 $z=\sigma\bigl((\theta+\zeta)/\tau\bigr)$，即 Gumbel-softmax 松弛的二类情形。
    1. 闭式计算 $\ell(\theta)$ 与 $\ell'(\theta)$。哪个概率 $\sigma(\theta)$ 最小化 $\ell$，有限的 $\theta$ 能否达到它？
    1. 证明 $b=\mathbf{1}(z>\tfrac12)$ 对每个 $\tau$ 都满足 $P(b=1)=\sigma(\theta)$。
    1. 实现 $\ell'(\theta)$ 的三种单样本估计器：带基线 $\ell(\theta)$ 的 REINFORCE :eqref:`eq_mdl-score-function-gradient}；松弛估计器 $\frac{d}{d\theta}(z-t)^2$；以及直通估计器 $2(b-t)\frac{dz}{d\theta}$，它在损失中用硬样本、在导数中用松弛样本。列出每种估计器在 $\theta\in\{-2,0,2\}$ 与 $\tau\in\{1,0.5,0.1\}$ 下对 $\ell'(\theta)$ 的均值和标准差。每种估计器的偏差如何依赖于 $\theta$ 与 $\tau$？
    1. 从 $\theta=0$ 出发，步长 $1$ 做 $5000$ 步随机梯度下降，分别用 REINFORCE 与每个 $\tau$ 下的松弛和直通估计器，将 REINFORCE 基线替换为过去损失的指数移动平均。绘制每次运行的 $\ell(\theta)$。用 $U$ 上的求积计算松弛目标 $R_\tau(\theta)=\mathbb{E}[(z-t)^2]$，并比较其极小值与松弛运行稳定下来的 $\theta$ 值。降低 $\tau$ 如何权衡松弛估计器的偏差与方差？
   :exlabel:`ex_mdl-integral-calculus-coin-flip`

[Discussions](https://d2l.discourse.group/t/36878)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §34.7]{.kicker}

Expectations and Their Gradients<br>**differentiation under the integral sign · Leibniz rule · score-function (REINFORCE) · pathwise reparameterization · variance trade-offs**
:::
:::

::: {.slide title="当参数支配采样分布时"}
[Motivation]{.kicker}

::: {.cols .vc}
::: {.col}
- **参数依赖性采样出现之处：** VAE 从 $\boldsymbol{x} \sim \mathcal{N}(\boldsymbol{\mu}_{\boldsymbol{\theta}}, \operatorname{diag}(\boldsymbol{\sigma}_{\boldsymbol{\theta}}^2))$ 采样潜变量码，RL 策略从 $\pi_{\boldsymbol{\theta}}(a \mid s)$ 采样动作。
- **图断裂障碍：** 原始样本 $x_i \sim p_{\boldsymbol{\theta}}$ 只是一个与 $\boldsymbol{\theta}$ 没有计算图连接的数字。
- **运行基准：** 对 $X \sim \mathcal{N}(\theta, 1)$ 与 $\ell(\theta) = \mathbb{E}[X^2] = \theta^2 + 1$，$\theta = 1.5$ 处真斜率为 $\ell'(1.5) = 2\theta = 3$。
:::

::: {.col .fig .big}
@fig:ch34-calc-param-dependent-sampling
:::
:::
:::

::: {.slide title="期望作为积分与蒙特卡洛误差"}
[Foundations]{.kicker}

::: {.cols .vc}
::: {.col}
- **期望作为积分：** $\mathbb{E}_{X \sim p}[g(X)] = \int_{\mathcal{X}} g(x)p(x)\,dx$，近似为 $\hat{\mu}_n = \frac{1}{n}\sum_{i=1}^n g(x_i)$。
- **维度无关的均方根误差（$\sigma/\sqrt{n}$）：** 均方根误差按 $\sigma/\sqrt{n}$ 缩放，与维数 $d$ 无关。
- **标尺：** 任何无偏梯度估计器的样本效率由其单样本标准差 $\sigma$ 支配。
:::

::: {.col .fig .big}
@fig:ch34-calc-mc-rmse-scaling
:::
:::
:::

::: {.slide title="积分号下求微分：交换"}
[Exchanging Limits]{.kicker}

::: {.cols .vc}
::: {.col}
- **内部交换：** 在固定支集 $\mathcal{X}$ 上，$\frac{d}{d\theta}\int_{\mathcal{X}} f(x, \theta)\,dx = \int_{\mathcal{X}} \frac{\partial f}{\partial\theta}(x, \theta)\,dx$。
- **正则条件：** 有界 $[a, b]$ 上 $\partial_\theta f$ 的联合连续性，加上无界 $\mathbb{R}$ 上可积控制界 $|\partial_\theta f(x, \theta')| \le M(x)$（高斯尾部满足）。
:::

::: {.col .fig .big}
@fig:ch34-calc-integral-swap
:::
:::
:::

::: {.slide title="对数-积分-指数与指数族的倾斜"}
[Continuous Softmax]{.kicker}

::: {.cols .vc}
::: {.col}
- **对数配分函数的导数：** 对 $\log\int e^{\theta x}p(x)\,dx$ 用交换求微分得到倾斜分布 $\tilde{p}_\theta(x) \propto e^{\theta x}p(x)$ 下的倾斜期望 $\mathbb{E}_{X \sim \tilde{p}_\theta}[X]$。
- **标准正态检验：** 对 $Z \sim \mathcal{N}(0, 1)$，$\log\mathbb{E}[e^{\theta Z}] = \tfrac{1}{2}\theta^2$ 的导数为 $\theta$，匹配 $\tilde{p}_\theta = \mathcal{N}(\theta, 1)$ 的均值。
:::

::: {.col .fig .big}
@fig:ch34-calc-exponential-tilting
:::
:::
:::

::: {.slide title="莱布尼茨法则：移动积分边界"}
[Moving Support]{.kicker}

$$\frac{d}{d\theta}\int_{a(\theta)}^{b(\theta)} f(x, \theta)\,dx = \int_{a(\theta)}^{b(\theta)} \frac{\partial f}{\partial \theta}(x, \theta)\,dx + f\bigl(b(\theta), \theta\bigr)b'(\theta) - f\bigl(a(\theta), \theta\bigr)a'(\theta)$$

::: {.cols .vc}
::: {.col}
- **内部位移 + 扫过边界：** 当 $a(\theta)$ 与 $b(\theta)$ 随 $\theta$ 移动时，总面积既因被积函数屋顶竖向平移而改变（$\int_a^b \partial_\theta f\,dx$），也因端点横向扫过而改变（$f(b,\theta)b' - f(a,\theta)a'$）。
- **经多元链式法则的证明（§{sec_mdl-chain-rule-graphs}）：** 设 $H(\alpha, \beta, \theta) = \int_\alpha^\beta f(x, \theta)\,dx$。由微积分基本定理，$\partial_\beta H = f(\beta, \theta)$ 且 $\partial_\alpha H = -f(\alpha, \theta)$，而有界交换给出 $\partial_\theta H = \int_\alpha^\beta \partial_\theta f\,dx$。计算 $\frac{d}{d\theta}H(a(\theta), b(\theta), \theta)$ 将三条路径乘积求和。
:::

::: {.col .fig}
![](../img/mdl-cal-leibniz-boundary.svg){width=100%}
:::
:::
:::

::: {.slide title="为何忽略边界项会翻转符号"}
[Moving-Support Pitfall]{.kicker}

::: {.cols .vc}
::: {.col}
- **Uniform$(0, \theta)$ 均值：** $\mathbb{E}[X] = \int_0^\theta \frac{x}{\theta}\,dx = \frac{\theta}{2}$ 的真导数为 $+\frac{1}{2}$。
- **朴素交换符号错误：** 只对内部求微分得到 $\int_0^\theta -\frac{x}{\theta^2}\,dx = -\frac{1}{2}$。
- **莱布尼茨边界项：** 加上上壁扫过 $f(\theta, \theta)b'(\theta) = 1 \cdot 1 = +1$ 恢复 $-\frac{1}{2} + 1 = +\frac{1}{2}$。
:::

::: {.col .fig .big}
@fig:ch34-calc-moving-support-sign
:::
:::
:::

::: {.slide title="为何原始密度梯度不可采样"}
[The Monte Carlo Obstacle]{.kicker}

::: {.cols .vc}
::: {.col}
- **$\nabla_{\boldsymbol{\theta}}p_{\boldsymbol{\theta}}(x)$ 不是密度：** 在 $\int g(x)\nabla_{\boldsymbol{\theta}}p_{\boldsymbol{\theta}}(x)\,dx$ 中，$\nabla_{\boldsymbol{\theta}}p_{\boldsymbol{\theta}}$ 取负值且积分为 $\mathbf{0}$。
- **两条回到期望的路：**
  1. *得分函数：* 乘以除以 $p_{\boldsymbol{\theta}}(x)$（即 $\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}$）。
  2. *路径式：* 换元 $X = T_{\boldsymbol{\theta}}(\mathbf{z})$，其中 $\mathbf{z} \sim q(\mathbf{z})$。
:::

::: {.col .fig .big}
@fig:ch34-calc-two-escape-routes
:::
:::
:::

::: {.slide title="对数-导数技巧与得分函数"}
[Score-Function Identity]{.kicker}

::: {.cols .vc}
::: {.col}
- **REINFORCE 恒等式：** 利用 $\nabla_{\boldsymbol{\theta}}p_{\boldsymbol{\theta}} = p_{\boldsymbol{\theta}}\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}$ 得到 $\nabla_{\boldsymbol{\theta}}\mathbb{E}_{p_{\boldsymbol{\theta}}}[g(X)] = \mathbb{E}_{p_{\boldsymbol{\theta}}}[g(X)\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}(X)]$。
- **零均值得分：** 在固定支集上，$\mathbb{E}[\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}(X)] = \mathbf{0}$（对 $\mathcal{N}(\theta, 1)$，$s_\theta(X) = X - \theta = Z$）。
- **普适性：** 从不对 $g(x)$ 求微分，因此适用于离散动作与黑箱奖励。
:::

::: {.col .fig .big}
@fig:ch34-calc-score-log-deriv
:::
:::
:::

::: {.slide title="通过控制变量基线降低方差"}
[Baseline Subtraction]{.kicker}

::: {.cols .vc}
::: {.col}
- **无偏差的基线减去：** 由于 $\mathbb{E}[s_\theta(X)] = 0$，用 $g(X) - b$ 替换 $g(X)$ 对任何常数 $b$ 都保持均值不变。
- **最优常数基线：** $b^\star = \frac{\mathbb{E}[g(X)s_\theta(X)^2]}{\mathbb{E}[s_\theta(X)^2]}$（$g(X) = X^2$ 时为 $\theta^2 + 3$），把方差从 $O(\theta^4)$ 降为 $8\theta^2 + 6 = O(\theta^2)$。
:::

::: {.col .fig .big}
@fig:ch34-calc-baseline-variance
:::
:::
:::

::: {.slide title="路径式（重参数化）估计器"}
[Differentiating Through Samples]{.kicker}

::: {.cols .vc}
::: {.col}
- **重参数化（$X = T_{\boldsymbol{\theta}}(\mathbf{z})$，$\mathbf{z} \sim q$）：** 换元到不含参数的噪声 $\mathbf{z}$，得 $\nabla_{\boldsymbol{\theta}}\mathbb{E}_{p_{\boldsymbol{\theta}}}[g(X)] = \mathbb{E}_{\mathbf{z} \sim q}[\nabla_{\boldsymbol{\theta}}g(T_{\boldsymbol{\theta}}(\mathbf{z}))]$。
- **穿过 $g$ 的直接链式法则：** 对 $\mathbf{x} = \boldsymbol{\mu} + \boldsymbol{\sigma}\odot\mathbf{z}$，反向传播直接低方差地微分 $g(\boldsymbol{\mu} + \boldsymbol{\sigma}\odot\mathbf{z})$。
:::

::: {.col .fig .big}
@fig:ch34-calc-pathwise-reparam
:::
:::
:::

::: {.slide title="路径式失效之时：阶跃损失与离散选择"}
[Differentiability Boundary]{.kicker}

::: {.cols .vc}
::: {.col}
- **$\theta = 1.5$ 处的阶跃损失 $g(x) = \mathbf{1}(x > 0)$：** $\Phi(\theta)$ 的真导数为 $\varphi(1.5) \approx 0.1295$。
- **路径式几乎必然返回 $0$：** 映射 $\theta \mapsto \mathbf{1}(\theta + z > 0)$ 在除零概率跳变 $z = -\theta$ 之外处处平坦。
- **得分函数成功：** $\mathbb{E}[\mathbf{1}(\theta + Z > 0)Z] = \varphi(\theta) \approx 0.1295$。
:::

::: {.col .fig .big}
@fig:ch34-calc-step-loss-failure
:::
:::
:::

::: {.slide title="在 E[X²] 上的分析方差比较"}
[Exact Moment Calculation]{.kicker}

::: {.cols .vc}
::: {.col}
- **$\ell(\theta) = \mathbb{E}[X^2]$ 在 $\theta = 1.5$ 处的精确方差：**
  - *路径式（$2X$）：* $\operatorname{Var} = 4 \implies \sigma = 2.000$。
  - *得分 + 基线（$b^\star = \theta^2+3$）：* $\operatorname{Var} = 8\theta^2+6 \implies \sigma = 4.899$。
  - *普通 REINFORCE（$X^2 Z$）：* $\operatorname{Var} = \theta^4+14\theta^2+15 \implies \sigma = 7.181$（方差高 $12.9$ 倍）。
:::

::: {.col .fig .big}
@fig:ch34-calc-estimator-variance-bars
:::
:::
:::

::: {.slide title="蒙特卡洛验证：路径式 vs. REINFORCE"}
[Empirical Benchmark]{.kicker}

在 $\theta = 1.5$ 处抽取 $n = 200{,}000$ 个样本证实三个估计器对 $\ell'(1.5) = 3.0000$ 都无偏，并重现精确理论标准差 $2.000$、$7.181$ 与 $4.899$：

@!mdl-integral-calculus-score-function-and-pathwise-gradients-1
:::

::: {.slide title="得分胜出具式之时：剧烈振荡的损失"}
[High-Frequency Regime]{.kicker}

路径式估计器的方差总是比得分函数估计器低吗？**不是。** 考虑振荡损失 $g(x) = \sin(\omega x)$，其中 $\frac{d}{d\theta}\mathbb{E}[\sin(\omega X)] = \omega\cos(\omega\theta)e^{-\omega^2/2}$：

- **路径式方差按 $|g'|^2 = O(\omega^2)$ 缩放：** 一个路径式样本是 $\omega\cos(\omega X)$，其标准差随频率线性增长，约为 $\omega/\sqrt{2}$。
- **得分函数方差被 $|g|^2 \le 1$ 束缚：** 一个得分样本是 $\sin(\omega X)\,Z$；由于 $|\sin(\omega X)| \le 1$，其二阶矩至多 $\mathbb{E}[Z^2] = 1$，无论 $\omega$ 多大。

@!integral-score-wins
:::

::: {.slide title="决策指南：选择梯度估计器"}
[Design Trade-Offs]{.kicker}

| 属性 / 要求 | 得分函数（REINFORCE） | 路径式（重参数化） | 松弛 / 直通（如 Gumbel-Softmax） |
| :--- | :--- | :--- | :--- |
| **核心公式** | $g(X)\,\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}(X)$ | $\nabla_{\boldsymbol{\theta}}g(T_{\boldsymbol{\theta}}(\mathbf{z}))$ $= \mathbf{J}_{T}^\top \nabla_x g$ | 微分光滑替身 $z_\tau = \sigma((\theta+\zeta)/\tau)$ |
| **要求 $g$ 可微？** | **否**（适用于阶跃与黑箱奖励） | **是**（$g$ 必须可微 / Lipschitz） | **是**（替身损失必须可微） |
| **离散 $X$？** | **是**（伯努利、类别动作） | **否**（无非连续路径 $T_{\boldsymbol{\theta}}(\mathbf{z})$） | **是**（在温度 $\tau$ 下逼近离散选择） |
| **偏差** | **无偏**（固定支集上） | **无偏**（光滑 $g$） | **有偏**（偏差随 $\tau \to 0$ 缩小，方差爆炸） |
| **单样本方差** | 与 $\|g(X)\|^2$ 同阶（需要基线 $b$） | 与 $\|\nabla_x g(X)\|^2$ 同阶（光滑 $g$ 时低） | 由温度 $\tau$ 控制（偏差-方差权衡） |
:::

::: {.slide title="概念检验：期望微分"}
[Review & Practice]{.kicker}

完成关于莱布尼茨法则、得分函数与路径式估计器的三个问题：

1. **移动支集的偏差：** 对密度 $p_\theta(x) = 1/\theta$ 的 $X \sim \mathrm{Uniform}(0, \theta)$，得分为 $\partial_\theta \log(1/\theta) = -1/\theta$。对 $\ell(\theta) = \mathbb{E}[X^2] = \theta^2/3$，得分函数估计器 $X^2 \partial_\theta \log p_\theta(X)$ 的期望是多少，为何漏掉 $\ell'(\theta) = 2\theta/3$？
2. **重参数化 Uniform$(0, \theta)$：** 如何用 $U \sim \mathrm{Uniform}(0, 1)$ 重参数化 $X \sim \mathrm{Uniform}(0, \theta)$，使路径式估计器无需边界项即给出精确无偏导数 $\ell'(\theta) = 2\theta/3$？
3. **高维方差比较：** 若 $g(\mathbf{x}) = \|\mathbf{x}\|_2^2$ 且 $\mathbf{X} \sim \mathcal{N}(\boldsymbol{\theta}, \mathbf{I}_d)$，$g(\mathbf{X})$（进入 REINFORCE）与 $\nabla_{\mathbf{x}} g(\mathbf{X}) = 2\mathbf{X}$（进入路径式）的幅度如何随维数 $d$ 缩放？
:::

::: {.slide title="概念检验：期望微分（续）"}
[Review & Practice]{.kicker}

::: {.d2l-note}
**答案：**

1. $\mathbb{E}[X^2(-1/\theta)] = -\frac{1}{\theta}\frac{\theta^2}{3} = -\frac{\theta}{3}$——等于朴素内部交换 $\int_0^\theta x^2 \partial_\theta(1/\theta)\,dx$，漏掉莱布尼茨上边界项 $f(\theta, \theta)b'(\theta) = \theta^2(1/\theta)(1) = +\theta$（$-\frac{\theta}{3} + \theta = +\frac{2\theta}{3}$）。
2. 在固定支集 $U \in [0, 1]$ 上写 $X = T_\theta(U) = \theta U$：路径式估计器为 $\partial_\theta(\theta U)^2 = 2\theta U^2$，其期望 $2\theta\mathbb{E}[U^2] = 2\theta(\tfrac{1}{3}) = \frac{2\theta}{3}$。
3. 标量损失 $g(\mathbf{X}) = \sum_{j=1}^d X_j^2 = O(d)$ 乘以得分向量的全部 $d$ 个坐标，使 REINFORCE 方差按 $O(d^2)$ 增长（有基线时为 $O(d)$），而第 $k$ 个坐标的路径式导数只是 $2X_k$，方差为 $O(1)$、与 $d$ 无关。
:::
:::

::: {.slide title="小结：期望梯度工具箱"}
[Key Takeaways]{.kicker}

| 法则 / 估计器 | 数学恒等式 | 条件与方差行为 |
| :--- | :--- | :--- |
| **内部交换** | $\frac{d}{d\theta}\int f(x,\theta)\,dx = \int \frac{\partial f}{\partial \theta}(x,\theta)\,dx$ | 固定积分限；连续 $\partial_\theta f$ + 可积控制界 |
| **莱布尼茨边界法则** | $\frac{d}{d\theta}\int_{a(\theta)}^{b(\theta)} f\,dx = \int_a^b \partial_\theta f\,dx + f(b,\theta)b' - f(a,\theta)a'$ | 每当积分上限 / 支集随 $\theta$ 移动时必须使用 |
| **对数-积分-指数** | $\frac{d}{d\theta}\log\int e^{\theta x}p(x)\,dx = \mathbb{E}_{\tilde{p}_\theta}[X]$（$\tilde{p}_\theta \propto e^{\theta x}p$） | $\nabla\operatorname{LSE}(\mathbf{z}) = \operatorname{softmax}(\mathbf{z})$ 的连续对应物 |
| **得分函数（REINFORCE）** | $\nabla_{\boldsymbol{\theta}}\mathbb{E}_{p_{\boldsymbol{\theta}}}[g(X)] = \mathbb{E}_{p_{\boldsymbol{\theta}}}\bigl[(g(X)-b)\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}(X)\bigr]$ | 适用不连续 $g$ 与离散 $X$；方差按 $\|g-b\|^2$ 缩放 |
| **最优基线 $b^\star$** | $b^\star = \mathbb{E}[g(X)s_\theta(X)^2] / \mathbb{E}[s_\theta(X)^2]$ | 无偏，因为在固定支集上 $\mathbb{E}[\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}(X)] = \mathbf{0}$ |
| **路径式（重参数化）** | $\nabla_{\boldsymbol{\theta}}\mathbb{E}_{p_{\boldsymbol{\theta}}}[g(X)] = \mathbb{E}_{\mathbf{z}\sim q}\bigl[\nabla_{\boldsymbol{\theta}}g(T_{\boldsymbol{\theta}}(\mathbf{z}))\bigr]$ | 要求光滑 $g$ 与连续 $X = T_{\boldsymbol{\theta}}(\mathbf{z})$；方差按 $\|\nabla g\|^2$ 缩放 |
:::