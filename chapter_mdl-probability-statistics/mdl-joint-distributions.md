# 联合分布与变换
:label:`sec_mdl-joint-distributions`

在 :numref:`sec_mdl-random_variables` 中，我们把落在半径为 $1$ 的圆盘上的飞镖简化成了一个单独的数：它到圆心的距离 $R$，其密度为 $2r$。然而，飞镖实际上是落在一个点上的，同时具有横坐标 $X$ 和纵坐标 $Y$。我们在机器学习中建模的大多数量都是以这样的组合形式出现的。一幅图像由数千个彼此取值相关的像素组成，而每个监督学习问题都把一个输入与一个目标配成一对。只知道每个变量各自的密度是不够的，因为单独的密度完全不能说明这些变量如何一起变动。

本节由两个问题引领。第一个问题是：一个变量能告诉我们关于另一个变量的什么信息。如果飞镖落在靠近圆盘顶部的地方，比如 $Y=0.9$，那么 $X$ 必定落在距中心线 $0.44$ 的范围内，所以观测到 $Y$ 无疑告诉了我们关于 $X$ 的某些信息。然而，令人惊讶的是，我们将发现无论 $Y$ 取什么值，我们对 $X$ 的最佳单点猜测仍然是 $0$，并且两个坐标之间的协方差为零。依赖性、可预测性和相关性是三个不同的概念，我们需要这一对变量的联合密度才能把它们区分开。第二个问题是：当我们变换一个随机变量时，密度会发生什么，比如神经网络的一层作用在其输入上，或者一个采样器对均匀噪声进行整形。我们已经看到，飞镖的距离可以由均匀变量 $U$ 通过 $R=\sqrt U$ 生成，而开平方把平坦的密度变成了线性密度 $2r$。显然，变换对一个密度所做的事，远不止是重新标注它的坐标轴。

本节的三个结果将在本书后面承担大部分分量：全方差公式 :eqref:`eq_mdl-tower`、作为最优平方误差预测子的条件均值 :eqref:`eq_mdl-best_predictor`，以及变量替换公式 :eqref:`eq_mdl-cov_density`。协方差矩阵以及“相关系数是一个余弦”这一几何观察，在初次阅读时可以放心跳过。


```{.python .input #mdl-joint-distributions-joint-distributions-and-transformations-1}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #mdl-joint-distributions-joint-distributions-and-transformations-1}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #mdl-joint-distributions-joint-distributions-and-transformations-1}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #mdl-joint-distributions-joint-distributions-and-transformations-1}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #mdl-joint-distributions-joint-distributions-and-transformations-2}
rng = np.random.default_rng()
```

## 联合密度与条件密度

关于一对连续随机变量，我们想问的任何问题都由一个二元函数刻画。让我们定义这个函数，然后看看如何从中提取三个基本的量：一个坐标自身的分布、观测到另一个坐标之后该坐标的分布，以及给定其中一个时另一个的平均值——也就是回归模型所估计的东西。

### 联合密度与边缘密度

正如一维密度度量短区间上单位长度的概率，它的二维对应物度量小正方形上单位面积的概率。一对 $(X,Y)$ 的*联合密度* $p_{X,Y}$ 给出落在 $(x,y)$ 处边长为 $\epsilon$ 的小正方形中的概率，约等于其面积乘以密度，

$$
P\bigl(X\in[x,x+\epsilon],\ Y\in[y,y+\epsilon]\bigr)\approx\epsilon^2\,p_{X,Y}(x,y).
$$

与一维情形一样，用这样的小正方形铺满平面的一个区域 $\mathcal D$，就得到我们作为正式定义的性质：$p_{X,Y}\ge0$，且 $P((X,Y)\in\mathcal{D})=\iint_{\mathcal{D}} p_{X,Y}(x,y)\,dx\,dy$，从而联合密度在整个平面上的总体积等于 $1$。对 $n$ 个变量，同样的定义用 $n$ 维方盒和 $n$ 重积分成立。

对我们的飞镖而言，单位圆盘的每一处都同等可能，而靶盘的面积为 $\pi$，所以联合密度在圆盘内为 $p_{X,Y}(x,y)=1/\pi$，在圆盘外为 $0$。注意，尽管这个密度在圆盘上是平坦的，它却不能写成一个只含 $x$ 的函数与一个只含 $y$ 的函数之积：靶盘的圆形边缘把两个坐标绑定在了一起。

通常我们知道一个联合密度，却只关心其中一个坐标自身的分布，称为它的*边缘分布*。一条细的竖直条带 $X\in[x,x+\epsilon]$ 的概率约为 $\epsilon\,p_X(x)$。把该条带沿着 $y$ 切成小正方形并把它们的概率相加，得到

$$
\epsilon\,p_X(x) \approx \sum_i P\bigl(X\in[x,x{+}\epsilon],\ Y\in[\epsilon i,\epsilon(i{+}1)]\bigr)
                 \approx \sum_i \epsilon^{2}\,p_{X,Y}(x,\epsilon i).
$$

约去一个 $\epsilon$ 因子，并把剩下的和识别为关于 $y$ 的黎曼和，我们得到

$$
p_X(x) = \int_{-\infty}^\infty p_{X, Y}(x, y)\,dy.
$$
:eqlabel:`eq_mdl-marginal`

换句话说，在 $x$ 处的边缘密度就是联合密度沿着 $x$ 处的竖直条带的积分，如 :numref:`fig_mdl-prob-marginal` 所示：我们只是把不需要的那个变量*积分掉*。对飞镖来说，$x$ 处的竖直条带从 $-\sqrt{1-x^2}$ 到 $\sqrt{1-x^2}$ 横穿靶盘，给出

$$
p_X(x)=\int_{-\sqrt{1-x^2}}^{\sqrt{1-x^2}}\frac1\pi\,dy=\frac2\pi\sqrt{1-x^2},
\qquad -1\le x\le 1,
$$

它描出一条半圆弧。作为快速检验，$\int_{-1}^1\sqrt{1-x^2}\,dx$ 是单位圆盘一半的面积 $\pi/2$，所以 $p_X$ �实积分到 $1$。尽管联合密度是平坦的，边缘密度却是弯曲的：穿过靶盘中部的竖直条带比靠近边缘的更长。

![连续联合密度 $p_{X,Y}(x,y)$ 以其等高线显示，其中在 $x$ 处的一条竖直条带被高亮。沿着该条带在所有 $y$ 上对联合密度积分，就得到在下方 $\mathit{x}$ 轴上绘出的边缘密度 $p_X(x)$ 的高度。让条带扫过 $x$，就描出整条边缘密度。](../img/mdl-prob-marginal.svg)
:label:`fig_mdl-prob-marginal`

### 条件密度与独立性

一旦我们观测到 $Y=y$，我们关于 $X$ 的密度应该如何改变？对离散变量，答案很简单：$P(X=x\mid Y=y)=P(X=x,Y=y)/P(Y=y)$。但对连续密度而言，这个公式变成零比零，因为 $P(Y)=0$。出路正是当初定义密度时用过的取极限论证：我们先在一个具有正概率的细横条带 $Y\in[y,y+\epsilon]$ 上取条件，然后让条带收缩。把小正方形近似用于分子、把单变量规则用于分母，得到

$$
P\bigl(X\in[x,x+\epsilon]\bigm| Y\in[y,y+\epsilon]\bigr)
\approx\frac{\epsilon^2\,p_{X,Y}(x,y)}{\epsilon\,p_Y(y)}
=\epsilon\,\frac{p_{X,Y}(x,y)}{p_Y(y)}.
$$

在条带之内，短的 $x$ 区间的概率是其长度 $\epsilon$ 乘以 $p_{X,Y}(x,y)/p_Y(y)$。这个比值就是给定 $Y=y$ 时 $X$ 的单位长度概率，于是我们定义*条件密度*为

$$
p_{X\mid Y}(x\mid y) = \frac{p_{X,Y}(x,y)}{p_Y(y)}, \qquad p_Y(y) > 0.
$$
:eqlabel:`eq_mdl-cond_density`

对每个满足 $p_Y(y)>0$ 的固定 $y$，它是关于 $x$ 的一个合法密度：非负，并且由边缘化规则 :eqref:`eq_mdl-marginal` 它积分到 $p_Y(y)/p_Y(y)=1$。从几何上看，我们沿着水平线 $Y=y$ 切开联合密度，并把该截面重新缩放到单位面积。对飞镖来说，水平线 $Y=y$ 沿弦 $[-\sqrt{1-y^2},\sqrt{1-y^2}]$ 横穿靶盘，所以

$$
p_{X\mid Y}(x\mid y)=\frac{1/\pi}{(2/\pi)\sqrt{1-y^2}}=\frac{1}{2\sqrt{1-y^2}}
\qquad\textrm{for } |x|\le\sqrt{1-y^2}.
$$

给定 $Y=y$，水平位置 $X$ 在高度为 $y$ 的弦上均匀分布。因为这条弦随 $|y|$ 增大而收缩，观测 $Y$ 确实改变了 $X$ 的分布。

重新整理 :eqref:`eq_mdl-cond_density` 得到*链式法则*
$p_{X,Y}(x,y)=p_{X\mid Y}(x\mid y)\,p_Y(y)$。把联合密度按两种方式写出，$p_{X\mid Y}\,p_Y=p_{Y\mid X}\,p_X$，再解出 $p_{X\mid Y}$，就得到*密度的贝叶斯法则*，

$$
p_{X\mid Y}(x\mid y) = \frac{p_{Y\mid X}(y\mid x)\,p_X(x)}{p_Y(y)}.
$$
:eqlabel:`eq_mdl-bayes_density`

正如贝叶斯定理在 :numref:`sec_prob` 中为离散变量所做的那样，这条恒等式把一个“$Y$ 如何由 $X$ 生成”的模型，转化为看到 $Y$ 之后关于 $X$ 的分布。

在特殊情形下，观测 $Y$ 对 $X$ 没有提供任何新信息，即只要 $p_Y(y)>0$ 就有 $p_{X\mid Y}(x\mid y)=p_X(x)$，我们称这两个变量*独立*，记作 $X\perp Y$。由链式法则，独立等价于说联合密度可以因子分解，$p_{X,Y}(x,y)=p_X(x)\,p_Y(y)$（在概率为零的集合上除外）：往一个方向乘以 $p_Y(y)$，往另一个方向除以它即可。

直观地说，独立意味着 $X$ 的条件密度在每一个高度 $y$ 上都是关于 $x$ 的同一个函数，位置相同、形状相同。考虑单位正方形 $[0,1]^2$ 上的联合密度 $p_{X,Y}(x,y)=4xy$。它的边缘密度是 $p_Y(y)=\int_0^1 4xy\,dx=2y$，从而给出 $p_{X\mid Y}(x\mid y)=4xy/(2y)=2x$，与 $y$ 无关，所以 $X\perp Y$。飞镖则是相反的情形：它的条件密度在每个 $y$ 处都是均匀的，但它生活在一条长度依赖于 $y$ 的弦上。

如 :numref:`fig_mdl-prob-conditional-slice` 所示，形状相同并不足以推出独立。对一个相关的配对，三个高度处的条件密度形状相同但中心平移了，所以这对变量是相依的；只有当联合密度可以因子分解时，三个切片才完全重合。

![作为切片的条件化。左：一个联合密度及其在 $y_0=-1,0,1$ 处的三个水平切片。右：每个切片重新归一化到单位面积后即为条件密度 $p(x\mid y_0)$。上：一对相关的变量；三个条件密度形状相同但中心平移，因此条件密度依赖于 $y_0$，这对变量相依。下：一对联合密度可因子分解的变量；三个条件密度完全重合，此即独立。](../img/mdl-prob-conditional-slice.svg)
:label:`fig_mdl-prob-conditional-slice`

独立也给出了和的密度的一个干净公式。当 $X\perp Y$ 时，$(X,X+Y)$ 这一对在 $(x,s)$ 处的联合密度为 $p_X(x)\,p_Y(s-x)$，用 :eqref:`eq_mdl-marginal` 把 $x$ 积分掉，剩下的就是*卷积* $p_{X+Y}(s)=\int p_X(x)\,p_Y(s-x)\,dx$。

### 条件期望
:label:`subsec_mdl-conditional-expectation`

回归模型从输入预测目标。为与上一小节保持一致，我们让 $X$ 作为目标、$Y$ 作为观测到的输入（而正文把这一对写法互换了）。用平方损失训练，就是在寻找使 $\mathbb{E}[(X-h(Y))^2]$ 尽可能小的函数 $h$。哪个函数最好？在任何一个细条带 $Y\approx y$ 内，模型必须为整片可能的目标值预测一个单独的数。对任何随机变量 $X$，在均方距离意义下与它最接近的常数是它的均值 $\mu_X$，因为在 $\mu_X$ 周围展开平方给出 $\mathbb{E}[(X-c)^2]=\textrm{Var}(X)+(\mu_X-c)^2$。这提示我们：在每个条带内预测 $X$ 的平均值。于是，给定 $Y=y$ 时 $X$ 的*条件期望*就是条件密度的均值，

$$
\mathbb{E}[X\mid Y{=}y] = \int x\,p_{X\mid Y}(x\mid y)\,dx.
$$
:eqlabel:`eq_mdl-cond_exp`

它就是所有满足 $Y=y$ 的结果中 $X$ 的平均值。随着 $y$ 变化，$\mathbb{E}[X\mid Y{=}y]$ 描出 $y$ 的一个函数；在随机变量 $Y$ 处取值时，它变成一个只依赖于 $Y$ 的随机变量 $\mathbb{E}[X\mid Y]$。同样的条带平均定义了 $\mathbb{E}[g(X,Y)\mid Y{=}y]=\int g(x,y)\,p_{X\mid Y}(x\mid y)\,dx$，其中 $g$ 是任意函数。因为因子 $h(Y)$ 在每个条带内是常数，它可以直接从条件期望中提出来：

$$
\mathbb{E}[h(Y)\,g(X,Y)\mid Y]=h(Y)\,\mathbb{E}[g(X,Y)\mid Y].
$$

类似地，$X$ 在条带内的散布是*条件方差* $\textrm{Var}(X\mid Y)=\mathbb{E}[X^2\mid Y]-(\mathbb{E}[X\mid Y])^2$，它不过是把 :numref:`sec_mdl-random_variables` 中的方差计算恒等式应用在每个条带之内。

直观上，“条带平均的平均”应该恢复总体平均，而总体方差应该分解为条带内的散布加上条带之间的散布。这两条都成立，并且第二条后来被证明特别有用。

**命题（全期望公式与全方差公式）。** *设 $X,Y$ 具有联合密度，且 $X$ 具有有限方差（对离散的一对变量，把积分换成求和后同样的恒等式成立）。那么*

$$
\begin{aligned}
\mathbb{E}[X] &= \mathbb{E}\bigl[\mathbb{E}[X\mid Y]\bigr], \\
\textrm{Var}(X) &= \mathbb{E}\bigl[\textrm{Var}(X\mid Y)\bigr] + \textrm{Var}\bigl(\mathbb{E}[X\mid Y]\bigr).
\end{aligned}
$$
:eqlabel:`eq_mdl-tower`

**证明。** 对第一条恒等式，即所谓的*塔性质*，把内层期望展开，并应用链式法则
$p_{X\mid Y}(x\mid y)\,p_Y(y)=p_{X,Y}(x,y)$ 把条带重新拼合成联合密度：

$$
\mathbb{E}\bigl[\mathbb{E}[X\mid Y]\bigr]
 = \int\!\Bigl(\int x\,p_{X\mid Y}(x\mid y)\,dx\Bigr)p_Y(y)\,dy
 = \iint x\,p_{X,Y}(x,y)\,dx\,dy
 = \mathbb{E}[X].
$$

满足 $p_Y(y)=0$ 的 $y$ 值处条件密度无定义，但由于 $Y$ 落在那里的事件概率为零，它们对两边都无贡献。用 $g(x,y)$ 代替 $x$ 做同样的计算给出
$\mathbb{E}\bigl[\mathbb{E}[g(X,Y)\mid Y]\bigr]=\mathbb{E}[g(X,Y)]$。对第二条恒等式，展开右边的两项。对 $X^2$ 应用塔性质给出

$$
\begin{aligned}
\mathbb{E}\bigl[\textrm{Var}(X\mid Y)\bigr]
&=\mathbb{E}\bigl[\mathbb{E}[X^2\mid Y]\bigr]-\mathbb{E}\bigl[(\mathbb{E}[X\mid Y])^2\bigr] \\
&=\mathbb{E}[X^2]-\mathbb{E}\bigl[(\mathbb{E}[X\mid Y])^2\bigr].
\end{aligned}
$$

把 $\textrm{Var}(Z)=\mathbb{E}[Z^2]-(\mathbb{E}[Z])^2$（:numref:`sec_mdl-random_variables`）应用于随机变量
$\mathbb{E}[X\mid Y]$——由塔性质其均值为 $\mathbb{E}[X]$——得到

$$
\textrm{Var}\bigl(\mathbb{E}[X\mid Y]\bigr)
=\mathbb{E}\bigl[(\mathbb{E}[X\mid Y])^2\bigr]-\mathbb{E}[X]^2 .
$$

把两行相加，中间项 $\mathbb{E}[(\mathbb{E}[X\mid Y])^2]$ 相消，剩下
$\mathbb{E}[X^2]-\mathbb{E}[X]^2=\textrm{Var}(X)$。
$\blacksquare$

第二条恒等式常被称为 *Eve 公式（Eve's law）*，得名于其右端 E、V、V、E 的模式。它把 $X$ 的总方差分成两部分：每个条带内部的平均方差——知道 $Y$ 永远无法消除它——以及条带平均自身的方差，即 $Y$ 所能解释的那部分。统计学家用这个分解把数据中的变异归因到各个组，称之为方差分析。正如我们接下来要展示的，同样的分解也回答了我们的回归问题。

**命题（条件均值是最优平方误差预测子）。**
*设 $X$ 具有有限方差，并设 $h$ 是任何满足
$\mathbb{E}[h(Y)^2]<\infty$ 的函数。那么*

$$
\mathbb{E}\bigl[(X-h(Y))^2\bigr]
=\mathbb{E}\bigl[\textrm{Var}(X\mid Y)\bigr]
+\mathbb{E}\bigl[(\mathbb{E}[X\mid Y]-h(Y))^2\bigr].
$$
:eqlabel:`eq_mdl-best_predictor`

**证明。** 记 $m(Y)=\mathbb{E}[X\mid Y]$，并把预测误差拆成两部分：$X-h(Y)=(X-m(Y))+(m(Y)-h(Y))$。平方后产生两个平方项和一个交叉项，只有交叉项需要小心。第一个平方项的期望由塔性质是 $\mathbb{E}[\textrm{Var}(X\mid Y)]$。交叉项 $2(X-m(Y))(m(Y)-h(Y))$ 的条件均值为零：因子 $m(Y)-h(Y)$ 只依赖于 $Y$，可以从条带平均中提出来，剩下 $\mathbb{E}[X-m(Y)\mid Y]=m(Y)-m(Y)=0$。再由塔性质，它的总体均值也为零。$\blacksquare$

看右边的两项。第一项根本不依赖于 $h$，而第二项非负，且当 $h(Y)=\mathbb{E}[X\mid Y]$ 时为零。于是条件均值是平方误差下的最优预测子，任何预测子都无法达到比条带内平均方差更低的期望平方误差。因此，用平方损失训练的网络是在估计 $\mathbb{E}[\textrm{target}\mid\textrm{input}]$，这正是 :numref:`sec_linear_regression` 解释其模型的方式（在那里写作 $\mathbb{E}[y\mid\mathbf x]$）。

两个例子让这个分解变得具体。首先，回到飞镖，尝试从 $Y$ 预测 $X$。给定 $Y=y$，横坐标 $X$ 在一条关于 $0$ 对称的弦上均匀分布，所以 $\mathbb{E}[X\mid Y=y]=0$。半宽为 $w$ 的区间上的均匀变量方差为 $w^2/3$，给出 $\textrm{Var}(X\mid Y=y)=(1-y^2)/3$。由对称性 $\mathbb{E}[X^2]=\mathbb{E}[Y^2]=\tfrac12\mathbb{E}[R^2]=\tfrac14$，所以 Eve 公式给出

$$
\textrm{Var}(X)=\mathbb{E}\Bigl[\frac{1-Y^2}{3}\Bigr]+\textrm{Var}(0)
=\frac{1-1/4}{3}+0=\frac14 .
$$

全部方差都留在未被解释的那一项中。知道 $Y$ 缩小了 $X$ 的范围却从不移动它的中心，所以从 $Y$ 预测 $X$ 的最优平方误差预测子就是常数 $0$，尽管 $X$ 与 $Y$ 是相依的。

再看第二个例子，抽一个二值标签 $Z$，它以概率 $0.2$ 等于 $1$，以概率 $0.8$ 等于 $0$。给定 $Z=1$，从均值为 $3$、方差为 $1$ 的正态分布 $\mathcal N(3,1)$ 中抽取 $X$；给定 $Z=0$，从 $\mathcal N(-1,1)$ 中抽取 $X$。这个混合产生 :numref:`fig_mdl-prob-pdf-area` 中的双峰密度。它的总体均值是 $0.2\cdot3+0.8\cdot(-1)=-0.2$。每个成分内的方差是 $1$，所以 $\mathbb{E}[\textrm{Var}(X\mid Z)]=1$。在成分之间，$\mathbb{E}[X\mid
Z]$ 取值为 $3$ 和 $-1$，其方差为
$0.2\cdot0.8\cdot(3-(-1))^2=2.56$。因此总方差是 $3.56$，而标签 $Z$ 解释了其中的 $2.56/3.56=72\%$。在一百万次抽样的样本中，经验上的组内项和组间项会落在 $1$ 和 $2.56$ 附近。在运行代码之前，先问问自己：它们的和是只近似等于样本方差，还是精确等于？

```{.python .input #mdl-random-variables-conditional-expectation}
n = 10**6
z = rng.uniform(size=n) < 0.2                          # component label Z
x = np.where(z, rng.normal(3, 1, n), rng.normal(-1, 1, n))
w = np.array([np.mean(~z), np.mean(z)])                # P(Z=0), P(Z=1)
cond_mean = np.array([x[~z].mean(), x[z].mean()])      # E[X | Z]
within = w @ np.array([x[~z].var(), x[z].var()])       # E[Var(X | Z)]
between = w @ (cond_mean - x.mean())**2                # Var(E[X | Z])
print(f'Var(X) {x.var():.3f} = within {within:.3f} + between {between:.3f}')
```

精确等于。每一项都落在其理论值（$1$ 和 $2.56$）附近，第三位小数处带有采样噪声，但它们的和在一次次运行中都等于样本方差（在最后一位打印数字的舍入之内）。Eve 公式对样本本身是一条精确的恒等式，经验组比例与组方差分别扮演了概率与条件方差的角色。

## 协方差与相关性

条件均值描述了 $X$ 的平均值如何随 $Y$ 变动，这使它成为一个完整的函数。通常我们更想要一个单独的汇总数字：$X$ 与 $Y$ 是否倾向于一起变大，还是一个变大时另一个倾向于变小？协方差就是那个数字。它有两个局限——本节其余部分要么解决要么揭示它们：它带着两个变量的量纲，相关性会把量纲去掉；而且它只能检测直线趋势，这是任何重缩放都无法补救的。

### 协方差
:label:`subsec_mdl-covariance`

:numref:`sec_prob` 把*协方差*定义为两个偏离各自均值的偏差之积的期望。对以概率 $p_{ij}$ 取 $(x_i,y_j)$ 的离散 $X,Y$，它是

$$\sigma_{XY} = \textrm{Cov}(X, Y) = \sum_{i, j} (x_i - \mu_X)(y_j-\mu_Y)\,p_{ij} = \mathbb{E}[XY] - \mathbb{E}[X]\,\mathbb{E}[Y],$$
:eqlabel:`eq_mdl-cov_def`

其中第二种形式由展开乘积得到，与方差的计算形式一样。特别地，$\textrm{Cov}(X,X)=\textrm{Var}(X)$。本节始终假设两个方差都有限；由于 $|xy|\le(x^2+y^2)/2$，此时 $XY$ 的期望保证存在。

作为一个具体例子，设 $X\in\{1,3\}$ 与 $Y\in\{-1,3\}$，联合概率为

$$
\begin{aligned}
P(X{=}1, Y{=}{-}1) &= \tfrac{\theta}{2}, &\quad P(X{=}1, Y{=}3) &= \tfrac{1-\theta}{2}, \\
P(X{=}3, Y{=}{-}1) &= \tfrac{1-\theta}{2}, &\quad P(X{=}3, Y{=}3) &= \tfrac{\theta}{2},
\end{aligned}
$$

其中 $\theta\in[0,1]$ 是参数。我们称之为*四格例子*。每个变量都以概率 $\tfrac12$ 取它的两个值，所以 $\mu_X=2$ 且 $\mu_Y=1$。乘积的期望是

$$
\mathbb{E}[XY]=\tfrac12\bigl(-\theta+3(1-\theta)-3(1-\theta)+9\theta\bigr)=4\theta,
$$

从而 $\textrm{Cov}(X,Y)=4\theta-2$：它在 $\theta=1$ 时为 $+2$，在 $\theta=0$ 时为 $-2$，在 $\theta=\tfrac12$ 时为 $0$。

对具有联合密度的连续变量，求和变成二重积分，

$$
\sigma_{XY} = \iint (x-\mu_X)(y-\mu_Y)\,p_{X,Y}(x, y)\,dx\,dy ,
$$
:eqlabel:`eq_mdl-cov_cont`

即在联合密度上平均偏差之积。对我们的飞镖，两个坐标的均值都是 $0$，而
$\textrm{Cov}(X,Y)=\mathbb{E}[XY]=\frac1\pi\iint_{\textrm{disk}}xy\,dx\,dy=0$，
因为被积函数关于 $x$ 是奇函数而圆盘是对称的。然而正如不断收缩的弦所展示的，$X$ 与 $Y$ 是相依的。协方差只寻找线性趋势，而飞镖的圆形依赖中没有线性趋势，所以零协方差并不意味着独立（:numref:`sec_prob` 给出一个离散的例子：$Y=X^2$）。:numref:`fig_mdl-prob-dart-three-questions` 在圆盘上同时展示了这两个事实。

![飞镖的两个坐标是相依的，却在均值上不可预测且不相关。(a) 高度 $Y=0.9$ 处的弦把 $X$ 限制在 $|X|\le0.44$，而靠近中部的弦要长得多，所以 $X$ 依赖于 $Y$。每条弦都以 $x=0$ 为中心（绿点），所以 $\mathbb{E}[X\mid Y]=0$。(b) 乘积 $xy$ 在两个象限为正、在另两个象限为负，且面积相等，所以 $\mathrm{Cov}(X,Y)=0$。](../img/mdl-prob-dart-three-questions.svg)
:label:`fig_mdl-prob-dart-three-questions`

协方差还带着两个变量的量纲。在 :numref:`fig_mdl-prob-covariance` 中，下排与上排画的是完全相同的抽样点，只是 $Y$ 从美元换成了美分。每个样本协方差都跳大了 $100$ 倍，尽管没有一个点云改变形状。没有量纲的话，协方差只有符号是有意义的；下面介绍的相关系数则把量纲彻底去除。

![上排：协方差分别调为负、零、正的 $(X,Y)$ 散点云（从左到右），$Y$ 以美元计：负协方差使点云向右下倾斜，零协方差使其保持圆形，正协方差使其向右上倾斜。下排：完全相同的抽样点，但 $Y$ 以美分计。每个样本协方差都被乘以 $100$，而每个面板的相关系数 $\rho$（标在其顶部角落）不变：协方差的大小带有量纲，只有其符号与尺度无关。](../img/mdl-prob-covariance.svg)
:label:`fig_mdl-prob-covariance`

协方差对每个参数都是线性的。加常数把变量和它的均值平移相同的量，所以平移会从偏差中消失；而乘法因子可以直接提出来：
$\textrm{Cov}(cX+d,Y)=c\,\textrm{Cov}(X,Y)$。同样，和的偏差是偏差的和，所以由期望的线性性 $\textrm{Cov}(X+Z,Y)=\textrm{Cov}(X,Y)+\textrm{Cov}(Z,Y)$，同样的规则在第二个参数上也成立。此外，独立的变量的协方差总是为零：只要联合密度可以因子分解，$\mathbb{E}[XY]$ 的二重积分就分裂成 $\mathbb{E}[X]\,\mathbb{E}[Y]$。

协方差还补全了和的方差规则。记 $\tilde X=X-\mu_X$ 与 $\tilde Y=Y-\mu_Y$。由线性性，$X+Y$ 的均值为 $\mu_X+\mu_Y$，从而其偏差为 $\tilde X+\tilde Y$。展开 $\mathbb{E}[(\tilde X+\tilde Y)^2]=\mathbb{E}[\tilde X^2]+2\,\mathbb{E}[\tilde X\tilde Y]+\mathbb{E}[\tilde Y^2]$ 得到

$$
\textrm{Var}(X+Y) = \textrm{Var}(X) + \textrm{Var}(Y) + 2\,\textrm{Cov}(X, Y).
$$
:eqlabel:`eq_mdl-var_sum`

当 $X$ 与 $Y$ 独立时，协方差为零，方差简单地相加。

这条规则最重要的推论是我们对许多次抽样求平均时会发生什么。用同样的方式展开 $n$ 个偏差之和的平方，给出 $\textrm{Var}(\sum_i X_i)=\sum_i\sum_j\textrm{Cov}(X_i,X_j)$。设 $X_1,\ldots,X_n$ 独立且具有共同方差 $\sigma^2$。每个交叉项都为零，所以和的方差为 $n\sigma^2$，而乘以 $c=1/n$ 把这个方差除以 $n^2$。于是平均 $\bar X_n=\frac1n\sum_{i=1}^n X_i$ 的方差为

$$
\textrm{Var}(\bar X_n)=\frac{1}{n^2}\cdot n\sigma^2=\frac{\sigma^2}{n}.
$$
:eqlabel:`eq_mdl-var_mean`

对 $n$ 个独立抽样求平均，把方差除以 $n$、把标准差除以 $\sqrt n$：要把典型误差减半，需要四倍多的抽样。这个 $\sigma/\sqrt n$ 的标度是每一个 *Monte Carlo* 估计的基础，其中用模拟样本的平均来代替期望（:numref:`subsec_mdl-monte-carlo`）。对我们的飞镖，$n$ 次独立投掷的平均距离的方差为 $1/(18n)$，所以 $556$ 枚飞镖足以把它的标准差降到 $0.01$。注意 $\sigma/\sqrt n$ 的速率要求方差有限。而陈述 $\bar X_n$ 收敛到均值的*大数定律*本身只要求均值有限（:numref:`sec_mdl-statistics`）。柯西分布两者都没有，无论 $n$ 多大，它的抽样平均永远不会安定下来。

### 相关系数

在我们四格例子中，协方差 $4\theta-2$ 算不算大，取决于 $X$ 与 $Y$ 的量纲。为了剥离量纲，我们除以带相同量纲的两个标准差。*相关系数*是

$$\rho(X, Y) = \frac{\textrm{Cov}(X, Y)}{\sigma_{X}\sigma_{Y}}.$$
:eqlabel:`eq_mdl-cor_def`

:numref:`sec_prob` 陈述过 $\rho$ 总在 $-1$ 与 $1$ 之间。让我们证明这个界，并弄清楚等号何时成立。

**命题（相关系数的界）。** *对任何方差有限且非零的 $X,Y$，有 $-1\le\rho(X,Y)\le 1$。等号成立当且仅当 $Y=cX+d$ 以概率一成立，其中 $c\ne0$ 与 $d$ 为常数，且 $c>0$ 时 $\rho=1$，$c<0$ 时 $\rho=-1$。*

**证明。** 方差从不为负，所以对每个实数 $t$ 都有 $\textrm{Var}(tX+Y)\ge 0$。应用和的方差规则与仿射缩放规则，把它化为关于 $t$ 的二次式，

$$
\textrm{Var}(tX+Y) = \textrm{Var}(X)\,t^2 + 2\,\textrm{Cov}(X,Y)\,t + \textrm{Var}(Y) \;\ge\; 0
\quad\textrm{for every } t.
$$

首项系数为正且从不下穿的二次式至多有一个实根，所以其判别式必须非正：

$$
\bigl(2\,\textrm{Cov}(X,Y)\bigr)^2 - 4\,\textrm{Var}(X)\,\textrm{Var}(Y)\le 0,
\qquad\textrm{that is}\qquad
\textrm{Cov}(X,Y)^2 \le \textrm{Var}(X)\,\textrm{Var}(Y).
$$

两边同除以 $\sigma_X^2\sigma_Y^2$ 得 $\rho^2\le 1$。若 $\rho^2=1$，判别式为零，二次式有一个二重根 $t^\star$，满足 $\textrm{Var}(t^\star X+Y)=0$。方差为零的随机变量以概率一为常数，所以 $Y=-t^\star X+d$ 以概率一成立，且由 $\textrm{Var}(Y)>0$ 知 $t^\star\ne0$。反之，若 $Y=cX+d$ 且 $c\ne0$，则 $\textrm{Cov}(X,Y)=c\,\textrm{Var}(X)$ 且 $\sigma_Y=|c|\sigma_X$，给出 $\rho=c/|c|=\pm1$。$\blacksquare$

相关系数度量 $X$ 与 $Y$ 贴合一条直线的紧密程度，连同这条直线斜率的符号，但它忽略斜率的大小：$Y=0.5X$ 与 $Y=2X$ 都有 $\rho=1$。在四格例子中，$\sigma_X=1$ 且 $\sigma_Y=2$，所以 $\rho=(4\theta-2)/2=2\theta-1$，随着 $\theta$ 从 $0$ 到 $1$ 从 $-1$ 扫到 $1$。:numref:`fig_mdl-prob-correlation` 突出了 $\rho$ 的两个盲点：两个相关系数相同但斜率不同的点云，以及一条落在抛物线上、相关系数为零的点云。

![相关系数度量线性关系的紧密程度和符号，而不是其斜率：(a) 与 (b) 在斜率 $0.5$ 和 $2$ 下有相同的 $\rho\approx0.9$。它也测不到非线性关系：在 (c) 中 $Y$ 是 $X$ 的函数而 $\rho\approx0$。](../img/mdl-prob-correlation.svg)
:label:`fig_mdl-prob-correlation`

注意，上面的证明正是柯西–施瓦茨不等式 $|\mathbf u^\top\mathbf v|\le\|\mathbf u\|\,\|\mathbf v\|$ 的经典证明，而这并非巧合：相关系数字面上就是一个余弦。在均值为零、方差有限的随机变量构成的空间上，期望乘积充当内积（以概率一相等的两个变量视为同一个）。对中心化后的变量 $\tilde X$ 与 $\tilde Y$，这个内积是 $\langle \tilde X,\tilde Y\rangle=\mathbb{E}[\tilde X\tilde Y]=\textrm{Cov}(X,Y)$，它诱导的长度是标准差 $\|\tilde X\|=\sqrt{\mathbb{E}[\tilde X^2]}=\sigma_X$，而相关系数就是余弦 $\langle \tilde X,\tilde Y\rangle/(\|\tilde X\|\,\|\tilde Y\|)$。几何上，不相关的变量是正交的，而 $\rho=\pm1$ 意味着它们平行。

### 协方差矩阵

当我们同时跟踪 $n$ 个变量时，每一对都有一个协方差，把它们组织起来的自然方式是矩阵。对均值为 $\boldsymbol\mu$ 的随机向量 $\mathbf X=(X_1,\ldots,X_n)^\top$，*协方差矩阵*是偏差与自身外积的期望，

$$
\boldsymbol\Sigma=\mathbb{E}\bigl[(\mathbf X-\boldsymbol\mu)(\mathbf X-\boldsymbol\mu)^\top\bigr],
\qquad \Sigma_{ij}=\textrm{Cov}(X_i,X_j).
$$
:eqlabel:`eq_mdl-cov_matrix`

它的对角线放各个方差，非对角线元素放两两之间的协方差。因为 $\textrm{Cov}(X_i,X_j)=\textrm{Cov}(X_j,X_i)$，矩阵是对称的。它还是半正定的：对任意固定向量 $\mathbf a$，标量投影 $\mathbf a^\top\mathbf X=\sum_i a_iX_i$ 的偏差为 $\mathbf a^\top(\mathbf X-\boldsymbol\mu)$，所以

$$
\textrm{Var}(\mathbf a^\top\mathbf X)
 = \mathbb{E}\bigl[\mathbf a^\top(\mathbf X-\boldsymbol\mu)(\mathbf X-\boldsymbol\mu)^\top\mathbf a\bigr]
 = \mathbf a^\top \boldsymbol\Sigma\,\mathbf a \;\ge\; 0 .
$$

换句话说，二次型 $\mathbf a^\top\boldsymbol\Sigma\,\mathbf a$ 就是数据投影到方向 $\mathbf a$ 上的方差，而方差从不为负。对飞镖，$\boldsymbol\Sigma=\operatorname{diag}(\tfrac14,\tfrac14)$：它的两个坐标不相关且散布相同。在本书后面，$\boldsymbol\Sigma$ 的特征向量将作为主成分分析的方向出现（:numref:`sec_mdl-svd-low-rank`），也作为多元高斯分布的椭圆等高线的轴出现（:numref:`sec_mdl-distributions`）。

## 随机变量的变换

机器学习不断地变换随机变量：激活函数作用在预激活值上，采样器对均匀噪声整形，归一化流把简单的高斯分布弯折成复杂的数据分布。如果 $X$ 具有已知密度，而我们令 $Y=g(X)$，那么 $Y$ 的密度是什么？

### 一维规则
:label:`subsec_mdl-change-of-variables`

你可能首先会猜 $p_Y(y)=p_X(g^{-1}(y))$，但这是错的，而我们的飞镖已经说明了原因。它的距离可以由 $[0,1]$ 上均匀的 $U$ 通过 $R=\sqrt U$ 生成，但这个映射把 $U$ 的平坦密度变成了倾斜的密度 $2r$。原因在于：在变换之下守恒的是概率质量，而不是密度高度。$x$ 周围宽 $\Delta x$ 的窄区间携带的概率约为 $p_X(x)\,\Delta x$，而 $g$ 把它送到 $y=g(x)$ 周围宽约 $\Delta y=|g'(x)|\,\Delta x$ 的区间，后者必须携带同样的概率：

$$
p_Y(y)\,|g'(x)|\,\Delta x\approx p_X(x)\,\Delta x .
$$

$g$ 拉伸直线的地方，同样的概率被摊到更宽的区间上，所以密度必须按拉伸因子 $|g'(x)|$ 变稀；$g$ 压缩直线的地方，密度必须升高。:numref:`fig_mdl-prob-change-of-variables` 以 $Y=e^X$ 为例展示了这两条等面积的条带。

![变量替换。$p_X$ 下方（底部）宽 $\Delta x$ 的区间被 $g$ 映射成 $p_Y$ 下方（左侧）宽 $\Delta y=g'(x)\,\Delta x$ 的区间。两个阴影面积是同一份概率，所以在 $g$ 拉伸的地方（$\Delta y>\Delta x$），密度 $p_Y$ 必须按因子 $|g'(x)|$ 变低。这里 $X\sim\mathcal N(0,1)$，$Y=e^X$。](../img/mdl-prob-change-of-variables.svg)
:label:`fig_mdl-prob-change-of-variables`

**命题（一维变量替换）。** *设 $X$ 具有密度 $p_X$，它在开区间 $I$ 上连续且 $P(X\in I)=1$，并设 $g:I\to\mathbb{R}$ 连续可微且在 $I$ 上 $g'\ne0$，从而 $g$ 严格单调且一一。那么 $Y=g(X)$ 具有密度*

$$
p_Y(y) = p_X\!\big(g^{-1}(y)\big)\,\left|\frac{d g^{-1}}{dy}(y)\right|
$$
:eqlabel:`eq_mdl-cov_density_1d`

*在区间 $g(I)$ 上，在其外为 $0$。*

**证明。** 先设 $g$ 递增。那么 $g(X)\le y$ 恰好在 $X\le g^{-1}(y)$ 时成立，所以对 $y\in g(I)$ 有 $F_Y(y)=F_X(g^{-1}(y))$。用链式法则和 $F_X' = p_X$（:numref:`sec_mdl-random_variables`）求导，给出 $p_Y(y)=p_X(g^{-1}(y))\,\frac{dg^{-1}}{dy}(y)$。若 $g$ 递减，则 $g(X)\le y$ 在 $X\ge g^{-1}(y)$ 时成立，所以 $F_Y(y)=1-F_X(g^{-1}(y))$。求导引入一个负号，它与 $dg^{-1}/dy$ 的负号相消；取绝对值把两种情形一并覆盖。无论哪种情形，$F_Y$ 在 $g(I)$ 上连续可微，而 $g(I)$ 承载了全部概率，所以由微积分基本定理，其导数就是 $Y$ 的一个密度。$\blacksquare$

用文字来读：新密度在 $y$ 处的值，等于旧密度在映射到 $y$ 的那个点处的值，再乘以逆映射的局部压缩因子。由于在 $x=g^{-1}(y)$ 处 $dg^{-1}/dy=1/g'(x)$，这正是我们从拉伸论证中得到的同一个 $1/|g'(x)|$ 因子。

逆变换采样就是一次变量替换，而这条规则立刻从采样器恢复了飞镖的距离密度。取 $X=U$ 在 $I=(0,1)$ 上均匀，$g(u)=\sqrt u$，于是 $g^{-1}(r)=r^2$ 且 $|dg^{-1}/dr|=2r$。公式 :eqref:`eq_mdl-cov_density_1d` 给出 $p_R(r)=1\cdot 2r$，即飞镖距离的密度。

当 $g$ 不是一一映射时，多个输入点可以映到同一个输出 $y$，它们的概率贡献简单地相加：

$$
p_Y(y)=\sum_{x:\,g(x)=y}\frac{p_X(x)}{|g'(x)|},
$$

对只有有限个原像的 $y$ 值成立，且每个原像满足 $g'(x)\ne0$。对 $Y=X^2$ 和 $y>0$，两个原像 $\pm\sqrt y$ 都有 $|g'|=2\sqrt y$，所以 $p_Y(y)=[p_X(\sqrt y)+p_X(-\sqrt y)]/(2\sqrt y)$。假设 $g'\ne0$ 是要紧的。ReLU 激活在整个负半轴 $(-\infty,0)$ 上有 $g'=0$，把那一整片质量塌缩到单点 $0$ 上，产生一个点原子而非纯密度
（练习 :exref:`ex_mdl-random-variables-rectified-gaussian`）。

作为一个完整的例子，设 $X\sim\mathcal N(0,1)$ 具有标准正态密度 $p_X(x)=e^{-x^2/2}/\sqrt{2\pi}$，并令 $Y=e^X$。这里 $g^{-1}(y)=\log y$ 且对 $y>0$ 有 $|dg^{-1}/dy|=1/y$，于是变量替换规则产生*对数正态*密度

$$
p_Y(y) = \frac{1}{y\sqrt{2\pi}}\,\exp\!\Big(-\tfrac12(\log y)^2\Big), \qquad y>0.
$$

前导因子 $1/y$ 正是变量替换的修正。令 $\log p_Y(y)=-\log y-\tfrac12(\log y)^2+\textrm{const}$ 的导数为零，给出 $\log y=-1$，所以真实密度在 $y=e^{-1}\approx0.368$ 处达到峰值。相比之下，朴素的猜测 $p_X(\log y)$ 在 $y=1$ 处取峰值，而且它根本不是一个合法密度：代入 $y=e^x$，它的总面积是 $\int p_X(x)\,e^x\,dx=\mathbb{E}[e^X]=e^{1/2}\approx1.65$（配方给出 $x-x^2/2=\tfrac12-\tfrac12(x-1)^2$）。

同样的计算给出所有矩 $\mathbb{E}[Y^k]=\mathbb{E}[e^{kX}]=e^{k^2/2}$，每一个都有限。即便如此，上尾 $P(Y>t)=P(X>\log t)$ 的衰减比 $t$ 的任何指数都慢。因此对数正态分布是重尾的，但与柯西分布不同，它仍有各阶有限的矩。

让我们把 $10^5$ 个 $e^X$ 样本的直方图与两条候选曲线画在一起。我们已经知道朴素曲线多围了 $0.65$ 的面积；在看图之前，先猜猜这些多余的部分落在哪里。

```{.python .input #random-variables-change-of-variables}
y = np.exp(rng.standard_normal(10**5))                 # Y = e^X
edges = np.linspace(0, 5, 101)
mids = (edges[:-1] + edges[1:]) / 2
hist = np.histogram(y, edges)[0] / (len(y) * (edges[1] - edges[0]))
p_X = lambda x: np.exp(-x**2 / 2) / np.sqrt(2 * np.pi)
d2l.plot(mids, [hist, p_X(np.log(mids)) / mids, p_X(np.log(mids))],
         'y', 'p(y)', figsize=(5, 3),
         legend=['histogram of exp(X)', 'log-normal', 'naive p_X(log y)'])
```

直到采样噪声的精度，直方图都紧贴对数正态密度，其峰值明显在 $y=1$ 的左边，靠近 $e^{-1}$。朴素曲线把峰值放在了错误的位置：因为它等于真实密度乘以 $y$，它在 $y<1$ 时低于数据、在 $y>1$ 时高于数据，偏离因子在尾部不断增大。

### 多元规则

在多维情形，变换拉伸的是面积和体积而非长度，所以拉伸因子变成行列式。从最简单的情形开始：线性映射 $\mathbf Y=\mathbf A\mathbf X$，其中 $\mathbf A=\operatorname{diag}(2,3)$。这个映射把一个单位正方形变成面积为 $6=\det\mathbf A$ 的 $2\times3$ 矩形。由于矩形必须携带与原正方形相同的概率，$\mathbf Y$ 的密度必须是相应点上 $\mathbf X$ 的密度的六分之一：
$p_{\mathbf Y}(\mathbf y)=p_{\mathbf X}(\mathbf A^{-1}\mathbf y)/6$。

对非线性映射，局部拉伸随点而变，重积分的变量替换定理正好刻画了它
（:numref:`sec_mdl-integral_calculus`）。设 $g$ 是 $\mathbb{R}^n$ 中两个区域之间的连续可微双射且逆映射连续可微，记 $J_{g^{-1}}$ 为逆映射的偏导数雅可比矩阵。局部地，$g^{-1}$ 把体积缩放 $|\det J_{g^{-1}}|$ 倍，于是把 $\mathbf x=g^{-1}(\mathbf y)$ 代入区域 $\mathcal D$ 的原像上的积分，给出

$$
\int_{g^{-1}(\mathcal D)} f(\mathbf x)\,d\mathbf x=\int_{\mathcal D} f\bigl(g^{-1}(\mathbf y)\bigr)\,\bigl|\det J_{g^{-1}}(\mathbf y)\bigr|\,d\mathbf y .
$$

现在令 $\mathbf Y=g(\mathbf X)$。事件 $\mathbf Y\in\mathcal D$ 与事件 $\mathbf X\in g^{-1}(\mathcal D)$ 是同一回事，所以把定理用于 $f=p_{\mathbf X}$ 得到

$$
P(\mathbf Y\in \mathcal D)=\int_{g^{-1}(\mathcal D)}p_{\mathbf X}(\mathbf x)\,d\mathbf x
=\int_{\mathcal D} p_{\mathbf X}\bigl(g^{-1}(\mathbf y)\bigr)\,\bigl|\det J_{g^{-1}}(\mathbf y)\bigr|\,d\mathbf y .
$$

因此右边的被积函数就是 $\mathbf Y$ 的密度：

$$
\begin{aligned}
p_{\mathbf Y}(\mathbf y) &= p_{\mathbf X}\!\big(g^{-1}(\mathbf y)\big)\,\big|\det J_{g^{-1}}(\mathbf y)\big|, \\
\log p_{\mathbf Y}(\mathbf y) &= \log p_{\mathbf X}(\mathbf x) - \log\big|\det J_{g}(\mathbf x)\big| \\
&\quad\textrm{(equivalently, at }\mathbf x = g^{-1}(\mathbf y)\textrm{)}.
\end{aligned}
$$
:eqlabel:`eq_mdl-cov_density`

第二行用了 $J_{g^{-1}}(\mathbf y)=J_g(\mathbf x)^{-1}$。把一个样本经过 $g$，只是从它的对数密度中减去局部体积拉伸的对数。因为 $\log|\det(J_2 J_1)| = \log|\det J_1| + \log|\det J_2|$，映射的复合要减去它们的对数行列式之和。这正是*归一化流*计算精确似然的机制：它们堆叠可逆层，而这些层的对数行列式计算很便宜
:cite:`rezende2015variational`，
并且 :numref:`sec_mdl-continuous-normalizing-flows` 构建了一种各层是微分方程步进的流。
练习 :exref:`ex_mdl-random-variables-affine-coupling` 从零实现了一个耦合层。

我们的飞镖提供了最后一个例证。用极坐标描述它的位置，即距离 $R$ 和角度 $\Theta$，通过
$(x,y)=(r\cos\theta,r\sin\theta)$。这个从 $(r,\theta)$ 到 $(x,y)$ 的映射的雅可比行列式是
$\cos\theta\cdot r\cos\theta-(-r\sin\theta)\sin\theta=r$，所以多元规则给出

$$
p_{R,\Theta}(r,\theta)=\frac1\pi\cdot r=2r\cdot\frac{1}{2\pi},
\qquad 0\le r\le1,\ 0\le\theta<2\pi .
$$

联合密度干净地因子分解。角度 $\Theta$ 在 $[0,2\pi)$ 上均匀，距离 $R$ 再次恢复密度 $2r$（这次直接来自雅可比行列式），且两个变量独立。在直角坐标下，飞镖的 $X$ 与 $Y$ 是相依的；而在正确的坐标系下，同一枚飞镖由两个独立的变量描述。

本节留下了一个关于平均的中心问题。我们现在知道 $n$ 个独立抽样的平均具有方差 $\sigma^2/n$
:eqref:`eq_mdl-var_mean`，但还不知道它的分布。切比雪夫不等式（:numref:`sec_mdl-random_variables`）把这个方差转化为“平均至少偏差 $\epsilon$”的概率的 $\sigma^2/(n\epsilon^2)$ 界，但对有界或高斯的抽样，这个界太过悲观：真实的误差概率随 $n$ 指数式下降。我们将在
:numref:`subsec_mdl-gaussian-clt` 中确定平均趋近于哪个分布，并在
:numref:`sec_mdl-concentration-generalization` 中建立指数衰减速率。不过在着手这两件事之前，我们需要一个比飞镖更丰富的分布目录。

## 练习

1. **不相关但相依。** 例如用 :numref:`sec_mdl-svd-low-rank` 的主成分做白化，会使坐标不相关。下面这一对变量具有高斯坐标且协方差为零。设 $X \sim \mathcal{N}(0, 1)$，设 $S$ 是与 $X$ 独立的随机符号，满足 $P(S = 1) = P(S = -1) = \tfrac12$，并令 $Y = SX$。
    1. 通过计算 $Y$ 的分布函数证明 $Y \sim \mathcal{N}(0, 1)$，并证明 $\textrm{Cov}(X, Y) = 0$。
    1. 比较 $P(|X| \le 1, |Y| \le 1)$ 与 $P(|X| \le 1)\,P(|Y| \le 1)$。$X$ 与 $Y$ 独立吗？
    1. 证明 $X + Y$ 在 $0$ 处有一个原子，从而 $X + Y$ 不是高斯的。以概率一，点 $(X, Y)$ 落在两条直线 $y = \pm x$ 之一上，而直线上的二重积分为零，因为直线没有面积。由此得出结论：虽然每个坐标各自都有密度，但这对 $(X, Y)$ 没有联合密度。
   :exlabel:`ex_mdl-random-variables-uncorrelated-dependent`

1. **对相关估计求平均。** 正文对独立抽样推导了 $\textrm{Var}(\bar X_n) = \sigma^2/n$。相依估计的平均行为则不同。
    1. 设 $Y_1, \ldots, Y_n$ 各有方差 $\sigma^2$，每一对之间的相关系数为 $\rho$，就像在同一数据上训练的 $n$ 个集成成员的预测那样。证明

       $$\textrm{Var}\Bigl(\frac1n\sum_{i=1}^n Y_i\Bigr) = \sigma^2\Bigl(\rho + \frac{1-\rho}{n}\Bigr).$$

       当 $n \to \infty$ 时，求平均能达到什么效果？
    1. 对 $Y_1, \ldots, Y_n$ 的协方差矩阵 $\boldsymbol\Sigma$ 使用 $\mathbf{a}^\top \boldsymbol\Sigma\, \mathbf{a} \ge 0$，证明 $\rho \ge -1/(n-1)$。给出达到这个界的变量。
   :exlabel:`ex_mdl-random-variables-using-textrmvar-x-y`

1. [code] **高斯的 sigmoid。** 设 $X \sim \mathcal{N}(0, s^2)$ 是一个 sigmoid 单元的预激活值，并令 $Y = \operatorname{sigmoid}(X)$，其逆为 $\operatorname{logit}(y) = \log\bigl(y/(1-y)\bigr)$。
    1. 用 :eqref:`eq_mdl-cov_density_1d` 求 $(0, 1)$ 上的密度 $p_Y$。
    1. 对哪个 $s$，$y = \tfrac12$ 是 $p_Y$ 的局部极小值？把 $\log p_Y$ 写成 $z = \operatorname{logit}(y)$ 的函数可以简化计算。
    1. 修改 `#random-variables-change-of-variables` 单元，对 $s \in \{1, \sqrt{2}, 3\}$ 比较 $Y$ 的直方图与 $p_Y$。$s = 3$ 时的直方图对导数 $\operatorname{sigmoid}'(X) = Y(1 - Y)$——反向传播正是通过它传递这些单元的梯度——意味着什么？
   :exlabel:`ex_mdl-random-variables-sigmoid-gaussian`

1. **被解释的方差。** ● 回归模型 $h$ 从输入 $Y$ 预测目标 $X$。它解释的方差比例是 $R^2 = 1 - \mathbb{E}\bigl[(X - h(Y))^2\bigr]/\textrm{Var}(X)$。
    1. 用 :eqref:`eq_mdl-best_predictor` 和全方差公式 :eqref:`eq_mdl-tower` 证明每个预测子都满足 $R^2 \le \textrm{Var}\bigl(\mathbb{E}[X \mid Y]\bigr)/\textrm{Var}(X)$。对这个上界分别在正文的两成分混合例子（从标签 $Z$ 预测 $X$）和飞镖（从 $Y$ 预测 $X$）上求值。
    1. 给定输入，目标以各 $\tfrac12$ 的概率取 $-1$ 或 $+1$。哪个预测最小化期望平方误差？目标取该值的频率是多少？哪些预测最小化期望绝对误差 $\mathbb{E}\bigl[|X - h(Y)|\bigr]$？
   :exlabel:`ex_mdl-random-variables-best-predictor`

1. [code] **仿射耦合层与 Box--Muller。** ● 归一化流堆叠可逆映射，其 :eqref:`eq_mdl-cov_density` 中的对数行列式计算便宜。RealNVP 的仿射耦合层 :cite:`dinh2017density` 把 $\mathbf{x} \in
   \mathbb{R}^2$ 映射为

   $$y_1 = x_1, \qquad y_2 = x_2\, e^{s(x_1)} + t(x_1),$$

   其中 $s$ 和 $t$ 是任意函数，例如小型神经网络。
    1. 写出逆映射和雅可比 $J_g(\mathbf{x})$。证明无论 $s$ 和 $t$ 多复杂，都有 $\log|\det J_g(\mathbf{x})| = s(x_1)$。
    1. 设 $X_1$ 和 $X_2$ 是独立的标准正态变量，取 $s(x_1) = \tanh(x_1)$ 和 $t(x_1) = x_1^2/2$。用 :eqref:`eq_mdl-cov_density` 把 $\log p_{\mathbf{Y}}(\mathbf{y})$
       写成闭式。用 NumPy 在 $[-6, 6] \times [-12, 24]$ 上以间距 $0.02$ 的网格求值 $p_{\mathbf{Y}}$，并检验其黎曼和接近 $1$。在几个随机点处，用有限差分雅可比的行列式检验对数行列式。
    1. 第一个坐标原样穿过该层。无论 $s$ 和 $t$ 是什么，$Y_1$ 的分布是什么？必须如何安排第二个耦合层，使复合能够同时改变两个边缘分布？复合的对数行列式是多少？
    1. 流也可以从均匀噪声跑向高斯。设 $U_1, U_2$ 独立且在 $(0, 1)$ 上均匀，并令 $R = \sqrt{-2\log U_1}$、$\Theta = 2\pi U_2$、$(Z_1, Z_2) = (R\cos\Theta, R\sin\Theta)$。先用一维规则求 $R$ 的密度，再求 $(R, \Theta)$ 的联合密度，然后用正文的极坐标雅可比换到直角坐标，证明 $Z_1$ 和 $Z_2$ 是独立的标准正态变量。这就是 Box--Muller 方法。用 $10^5$ 个样本检验 $(Z_1, Z_2)$ 的样本协方差矩阵接近单位矩阵。
   :exlabel:`ex_mdl-random-variables-affine-coupling`

[Discussions](https://d2l.discourse.group/t/36880)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §36.2]{.kicker}

联合分布与变换：条件化、协方差与雅可比<br>**联合与边缘密度 · 条件切片 · Eve 公式 · 最优 MSE 预测子 · 协方差与相关系数 · 雅可比变量替换**
:::
:::

::: {.slide title="依赖、可预测性与相关性各不相同"}
[Motivation]{.kicker}

::: {.cols .vc}
::: {.col}
- **相依（$p_{X,Y} \ne p_X p_Y$）：** 在单位圆盘上，观测到 $Y = 0.9$ 把 $|X| \le \sqrt{1 - 0.9^2} \approx 0.44$ 限制住。
- **均值不可预测（$\mathbb{E}[X \mid Y = y] = 0$）：** 每条水平弦都关于 $0$ 对称，所以知道 $Y$ 缩小了 $X$ 的范围却不移动其中心。
- **不相关（$\mathrm{Cov}(X, Y) = 0$）：** 独立蕴含 $\mathbb{E}[X \mid Y] = \mathbb{E}[X]$，进而蕴含 $\mathrm{Cov}(X, Y) = 0$，但**两个箭头都不可反向**。
:::

::: {.col .fig .big}
@fig:ch36-prob-dart-three-questions
:::
:::
:::

::: {.slide title="联合密度：单位面积的概率"}
[Multivariate Densities]{.kicker}

::: {.cols .vc}
::: {.col}
$$P\bigl((X, Y) \in \mathcal{D}\bigr) = \iint_{\mathcal{D}} p_{X,Y}(x, y)\,dx\,dy$$

- **飞镖联合密度：** 在单位圆盘 $x^2 + y^2 \le 1$ 内（面积 $\pi$）为常数 $p_{X,Y}(x, y) = 1/\pi$，圆盘外为 $0$。
- **为什么平坦 $\ne$ 可因子分解：** 尽管 $1/\pi$ 在圆盘内是常数，圆形支撑的示性函数 $\mathbf{1}_{x^2 + y^2 \le 1}$ 不能分解为 $a(x)\,b(y)$。
:::

::: {.col .fig}
@fig:ch36-prob-joint-disk
:::
:::
:::

::: {.slide title="边缘密度：把变量积分掉"}
[The Sum Rule for Continuous Densities]{.kicker}

::: {.cols .vc}
::: {.col}
- 要恢复 $X$ 自身的密度，把 $x$ 处竖直条带上的小正方形概率 $\epsilon^2 p_{X,Y}(x, \epsilon i)$ 求和并约去 $\epsilon$：
  $$p_X(x) = \int_{-\infty}^{\infty} p_{X,Y}(x, y)\,dy$$
- **飞镖的边缘是半圆：** 在水平位置 $x \in [-1, 1]$ 处，竖直条带从 $y = -\sqrt{1-x^2}$ 到 $+\sqrt{1-x^2}$ 横穿圆盘：
  $$p_X(x) = \int_{-\sqrt{1-x^2}}^{\sqrt{1-x^2}} \frac{1}{\pi}\,dy = \frac{2}{\pi}\sqrt{1 - x^2}$$
- 平坦的联合密度产生弯曲的边缘密度，因为穿过中心的弦比靠近边缘的弦更长。
:::

::: {.col .fig}
@fig:mdl-prob-marginal
:::
:::
:::

::: {.slide title="条件密度：切片与重新归一化"}
[Conditioning on Zero-Probability Events]{.kicker}

::: {.cols .vc}
::: {.col}
- 因为 $P(Y = y) = 0$，离散公式 $P(X, Y)/P(Y)$ 变成零比零。在细条带 $Y \in [y, y+\epsilon]$ 上取条件并让 $\epsilon \downarrow 0$，给出**条件密度**：
  $$p_{X \mid Y}(x \mid y) = \frac{p_{X,Y}(x, y)}{p_Y(y)} \quad \text{for } p_Y(y) > 0$$
- **几何图景：** 沿水平线 $Y = y$ 切开联合曲面 $p_{X,Y}$，再除以切片面积 $p_Y(y)$，使剖面积分到 $1$。
- **飞镖的条件：** 给定 $Y = y$，$X$ 沿弦 $[-\sqrt{1-y^2}, \sqrt{1-y^2}]$ 均匀分布，密度为 $\frac{1}{2\sqrt{1-y^2}}$。
:::

::: {.col .fig}
@fig:mdl-prob-conditional-slice
:::
:::
:::

::: {.slide title="链式法则、贝叶斯法则与独立性"}
[Factorization & Sum of Independent Variables]{.kicker}

::: {.cols .vc}
::: {.col}
$$p_{X \mid Y}(x \mid y) = \frac{p_{Y \mid X}(y \mid x)\,p_X(x)}{\int p_{Y \mid X}(y \mid x')\,p_X(x')\,dx'}$$

- **独立（$X \perp Y$）：** 当且仅当 $p_{X,Y}(x, y) = p_X(x)\,p_Y(y)$ 时成立（例如 $[0, 1]^2$ 上的 $4xy = (2x)(2y)$，不同于圆盘上的 $1/\pi$）。
- **和的卷积：** 当 $X \perp Y$ 时，对 $(X, X+Y)$ 做边缘化给出 $p_{X+Y}(s) = \int_{-\infty}^\infty p_X(x)\,p_Y(s - x)\,dx$。
:::

::: {.col .fig}
@fig:ch36-prob-bayes-convolution
:::
:::
:::

::: {.slide title="条件期望与塔性质"}
[Averaging Within Strips]{.kicker}

**条件期望** $\mathbb{E}[X \mid Y = y]$ 是切片 $Y = y$ 上条件密度的质心：

$$\mathbb{E}[X \mid Y = y] = \int_{-\infty}^{\infty} x\,p_{X \mid Y}(x \mid y)\,dx, \qquad \mathrm{Var}(X \mid Y) = \mathbb{E}[X^2 \mid Y] - \bigl(\mathbb{E}[X \mid Y]\bigr)^2$$

- **提出已知因子：** 在条带 $Y = y$ 内，任何函数 $h(Y)$ 都表现为常数：
  $$\mathbb{E}\bigl[h(Y)\,g(X, Y) \mid Y\bigr] = h(Y)\,\mathbb{E}\bigl[g(X, Y) \mid Y\bigr]$$
- **全期望公式（塔性质）：** 条带平均的平均恢复总体均值：
  $$\mathbb{E}\bigl[\mathbb{E}[X \mid Y]\bigr] = \int \left(\int x\,p_{X \mid Y}(x \mid y)\,dx\right) p_Y(y)\,dy = \iint x\,p_{X,Y}(x, y)\,dx\,dy = \mathbb{E}[X]$$
:::

::: {.slide title="全方差公式（Eve 公式）"}
[Splitting Variance Into Within-Strip and Between-Strip Parts]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathrm{Var}(X) = \mathbb{E}\bigl[\mathrm{Var}(X \mid Y)\bigr] + \mathrm{Var}\bigl(\mathbb{E}[X \mid Y]\bigr)$$

- **未解释（条带内）：** $\mathbb{E}[\mathrm{Var}(X \mid Y)] = \mathbb{E}[X^2] - \mathbb{E}[(\mathbb{E}[X \mid Y])^2]$ 度量每个切片 $Y = y$ 内残留的平均散布。
- **已解释（条带间）：** $\mathrm{Var}(\mathbb{E}[X \mid Y]) = \mathbb{E}[(\mathbb{E}[X \mid Y])^2] - (\mathbb{E}[X])^2$ 度量切片中心随 $Y$ 移动的幅度。
:::

::: {.col .fig}
@fig:ch36-prob-eves-law
:::
:::
:::

::: {.slide title="条件均值最小化平方误差"}
[Theoretical Foundation of Regression]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbb{E}\bigl[(X - h(Y))^2\bigr] = \mathbb{E}\bigl[\mathrm{Var}(X \mid Y)\bigr] + \mathbb{E}\bigl[(\mathbb{E}[X \mid Y] - h(Y))^2\bigr]$$

- **正交分解：** 记 $X - h(Y) = (X - m(Y)) + (m(Y) - h(Y))$，其中 $m(Y) = \mathbb{E}[X \mid Y]$，交叉项在每个条带 $Y = y$ 内都为零。
- **唯一的 MSE 最小化子与 $R^2$ 上界：** 取 $h(Y) = \mathbb{E}[X \mid Y]$ 消去第二项，最多解释 $\mathrm{Var}(X)$ 的 $R^2 \le \frac{\mathrm{Var}(\mathbb{E}[X \mid Y])}{\mathrm{Var}(X)}$ 比例。
:::

::: {.col .fig}
@fig:ch36-prob-optimal-mse
:::
:::
:::

::: {.slide title="Eve 公式实战：飞镖 vs 高斯混合"}
[Analytic & Empirical Variance Decomposition]{.kicker}

::: {.cols .vc}
::: {.col}
- **圆盘上的飞镖（$0\%$ 被解释）：** 高度 $y$ 处的每条弦都对称（$\mathbb{E}[X \mid Y=y] = 0$）且方差为均匀分布的 $(1 - y^2)/3$。由于 $\mathbb{E}[Y^2] = \frac{1}{2}\mathbb{E}[R^2] = \frac{1}{4}$：
  $$\mathrm{Var}(X) = \frac{1 - 1/4}{3} + \mathrm{Var}(0) = \frac{1}{4} + 0$$
- **两成分混合（$72\%$ 被解释）：** 标签 $Z \sim \mathrm{Bernoulli}(0.2)$ 在 $\mathcal{N}(3, 1)$ 与 $\mathcal{N}(-1, 1)$ 之间选择。组内方差为 $1$；组间方差为 $0.2(0.8)(3 - (-1))^2 = 2.56$（总共 $3.56$）。
:::

::: {.col}
对 $10^6$ 个混合抽样做模拟，证实 Eve 公式对经验样本本身*精确*成立：

@mdl-random-variables-conditional-expectation
:::
:::
:::

::: {.slide title="协方差：度量线性共同变动"}
[Bivariate Second Moment]{.kicker}

::: {.cols .vc}
::: {.col}
- **协方差**对偏离两个均值的偏差之积求平均：
  $$\sigma_{XY} = \mathrm{Cov}(X, Y) = \mathbb{E}\bigl[(X - \mu_X)(Y - \mu_Y)\bigr] = \mathbb{E}[XY] - \mu_X\mu_Y$$
- **双线性与平移不变性：**
  - $\mathrm{Cov}(X, X) = \mathrm{Var}(X)$
  - $\mathrm{Cov}(cX + d, Y) = c\,\mathrm{Cov}(X, Y)$
  - $\mathrm{Cov}(X + Z, Y) = \mathrm{Cov}(X, Y) + \mathrm{Cov}(Z, Y)$
- **尺度敏感性：** 把 $Y$ 从美元换算成美分会使 $\mathrm{Cov}(X, Y)$ 乘以 $100$，而点云的形状不变。
:::

::: {.col .fig}
@fig:mdl-prob-covariance
:::
:::
:::

::: {.slide title="和的方差与 1/√n 的 Monte Carlo 速率"}
[Why Averaging Reduces Noise]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathrm{Var}\!\left(\sum_{i=1}^n X_i\right) = \sum_{i=1}^n \mathrm{Var}(X_i) + \sum_{i \ne j} \mathrm{Cov}(X_i, X_j)$$

- **独立抽样（$\mathrm{Cov} = 0$）：** $\mathrm{Var}(\bar{X}_n) = \sigma^2/n \implies \sigma_{\bar{X}_n} = \sigma/\sqrt{n}$（误差减半需要 $4\times$ 样本）。
- **相关集成（$\mathrm{Corr} = \rho$）：** $\mathrm{Var}(\bar{Y}_n) = \sigma^2\bigl(\rho + \frac{1-\rho}{n}\bigr) \to \rho\sigma^2$，留下一个不可消除的相关性地板。
:::

::: {.col .fig}
@fig:ch36-prob-sum-var-mc
:::
:::
:::

::: {.slide title="相关系数与余弦几何"}
[Scale-Free Linear Association]{.kicker}

::: {.cols .vc}
::: {.col}
- 除以两个标准差剥离物理量纲，定义**相关系数**：
  $$\rho(X, Y) = \frac{\mathrm{Cov}(X, Y)}{\sigma_X \sigma_Y} \in [-1, 1]$$
- **$|\rho| \le 1$ 的证明（柯西–施瓦茨）：** 对每个 $t \in \mathbb{R}$，
  $$\mathrm{Var}(tX + Y) = \sigma_X^2 t^2 + 2\,\mathrm{Cov}(X, Y)t + \sigma_Y^2 \ge 0$$
  非负二次式的判别式 $\Delta \le 0$，给出 $\mathrm{Cov}(X,Y)^2 \le \sigma_X^2\sigma_Y^2$，且 $\rho = \pm 1 \iff Y = cX + d$。
- **希尔伯特空间视角：** 在内积 $\langle \tilde{X}, \tilde{Y} \rangle = \mathbb{E}[\tilde{X}\tilde{Y}]$ 下，相关系数字面上就是 $\cos\angle(\tilde{X}, \tilde{Y})$。
:::

::: {.col .fig}
@fig:mdl-prob-correlation
:::
:::
:::

::: {.slide title="陷阱：不相关不等于独立"}
[Three Classic Counterexamples]{.kicker}

::: {.cols .vc}
::: {.col}
- **为什么 $\mathrm{Cov}(X, Y) = 0$ 弱于 $X \perp Y$：** 零协方差只排除*线性*斜率；对称的非线性耦合让 $\mathbb{E}[XY] = \mathbb{E}[X]\mathbb{E}[Y]$ 保持成立。
- **三个反例：** 圆形圆盘（$x^2+y^2 \le 1$）、抛物线（$Y = X^2$）和随机符号高斯（$Y = SX$，其中 $|Y| = |X|$）。
- **表示学习启示：** 线性 PCA 白化（$\boldsymbol{\Sigma} = \mathbf{I}$）去除线性相关，但除非特征是*联合*高斯的，它并不会使特征独立。
:::

::: {.col .fig .big}
@fig:ch36-prob-uncorr-dep
:::
:::
:::

::: {.slide title="协方差矩阵与方向方差"}
[Second Moments of Random Vectors]{.kicker}

对均值向量为 $\boldsymbol{\mu} = \mathbb{E}[\mathbf{X}]$ 的随机向量 $\mathbf{X} = (X_1, \dots, X_n)^\top$，$n \times n$ 的**协方差矩阵**把所有方差放在对角线上、把两两协方差放在非对角线上：

$$\boldsymbol{\Sigma} = \mathbb{E}\bigl[(\mathbf{X} - \boldsymbol{\mu})(\mathbf{X} - \boldsymbol{\mu})^\top\bigr], \qquad \Sigma_{ij} = \mathrm{Cov}(X_i, X_j)$$

- **对称性：** $\boldsymbol{\Sigma}^\top = \boldsymbol{\Sigma}$，因为 $\mathrm{Cov}(X_i, X_j) = \mathrm{Cov}(X_j, X_i)$。
- **半正定性（$\boldsymbol{\Sigma} \succeq \mathbf{0}$）：** 把 $\mathbf{X}$ 投影到任意固定方向向量 $\mathbf{a} \in \mathbb{R}^n$ 上，产生标量随机变量 $\mathbf{a}^\top \mathbf{X}$，其方差是二次型：
  $$\mathrm{Var}(\mathbf{a}^\top \mathbf{X}) = \mathbb{E}\bigl[\mathbf{a}^\top (\mathbf{X} - \boldsymbol{\mu})(\mathbf{X} - \boldsymbol{\mu})^\top \mathbf{a}\bigr] = \mathbf{a}^\top \boldsymbol{\Sigma}\mathbf{a} \ge 0$$
- **谱解释：** $\boldsymbol{\Sigma}$ 的特征向量指向方差的主轴（PCA），而对我们关于单位圆盘对称的飞镖，$\boldsymbol{\Sigma} = \mathrm{diag}(1/4, 1/4)$。
:::

::: {.slide title="一维变量替换：概率守恒"}
[How Transformations Reshape a Density]{.kicker}

::: {.cols .vc}
::: {.col}
- 若 $X$ 有密度 $p_X$，$Y = g(X)$，且 $g$ 是光滑的严格单调映射，为什么 $p_Y(y) \ne p_X(g^{-1}(y))$？
- **守恒的是概率质量，不是密度高度：** 宽 $\Delta x$ 的区间携带概率 $p_X(x)\Delta x$，并被拉伸到宽 $\Delta y \approx |g'(x)|\Delta x$：
  $$p_Y(y)\,\Delta y \approx p_X(x)\,\Delta x \implies p_Y(y) = \frac{p_X(x)}{|g'(x)|}$$
- **一维正式规则：** 在像区间 $g(I)$ 上，
  $$p_Y(y) = p_X\bigl(g^{-1}(y)\bigr)\left|\frac{dg^{-1}}{dy}(y)\right|$$
:::

::: {.col .fig}
@fig:mdl-prob-change-of-variables
:::
:::
:::

::: {.slide title="完整算例：对数正态 vs 朴素代入"}
[Why the Jacobian Factor 1/y Shifts the Peak]{.kicker}

::: {.cols .vc}
::: {.col}
- 设 $X \sim \mathcal{N}(0, 1)$，$Y = e^X > 0$。这里 $g^{-1}(y) = \log y$ 且 $\left|\frac{dg^{-1}}{dy}\right| = \frac{1}{y}$，得到**对数正态**密度：
  $$p_Y(y) = \frac{1}{y\sqrt{2\pi}}\exp\!\left(-\frac{(\log y)^2}{2}\right), \quad y > 0$$
- **峰值偏移：** 对 $\log p_Y(y) = -\log y - \frac{1}{2}(\log y)^2 + C$ 求导给出众数 **$y = e^{-1} \approx 0.368$**。
- **朴素 $p_X(\log y)$ 的失败：** 省掉 $1/y$ 把峰值放在 $y = 1$，且总面积为 $\int p_X(x)e^x\,dx = \mathbb{E}[e^X] = e^{1/2} \approx 1.65 \ne 1$。
:::

::: {.col .fig}
@!random-variables-change-of-variables
:::
:::
:::

::: {.slide title="多元变量替换与归一化流"}
[Jacobian Determinants in Deep Generative Models]{.kicker}

::: {.cols .vc}
::: {.col}
$$\log p_{\mathbf{Y}}(\mathbf{y}) = \log p_{\mathbf{X}}(\mathbf{x}) - \log\bigl|\det J_g(\mathbf{x})\bigr|$$

- **局部体积拉伸：** 可逆映射 $\mathbf{y} = g(\mathbf{x})$ 把体积放大 $|\det J_g(\mathbf{x})|$ 倍，所以堆叠 $L$ 个流层要减去 $\sum_{\ell=1}^L \log|\det J_{g_\ell}|$。
- **三角仿射耦合（RealNVP）：** 令 $y_1 = x_1$、$y_2 = x_2 e^{s(x_1)} + t(x_1)$ 使 $J_g$ 为下三角，其 $O(1)$ 对数行列式为 $s(x_1)$。
:::

::: {.col .fig}
@fig:ch36-prob-flow-coupling
:::
:::
:::

::: {.slide title="坐标的选择：极坐标下的飞镖"}
[Unknotting Dependence via a Jacobian]{.kicker}

把飞镖的直角坐标位置 $(x, y)$ 用极坐标 $(r, \theta)$ 表示，$(x, y) = (r\cos\theta, r\sin\theta)$：

$$J_g(r, \theta) = \begin{pmatrix} \frac{\partial x}{\partial r} & \frac{\partial x}{\partial \theta} \\ \frac{\partial y}{\partial r} & \frac{\partial y}{\partial \theta} \end{pmatrix} = \begin{pmatrix} \cos\theta & -r\sin\theta \\ \sin\theta & r\cos\theta \end{pmatrix} \implies \det J_g(r, \theta) = r(\cos^2\theta + \sin^2\theta) = r$$

- **应用多元变量替换规则**，从 $(x, y)$（其中 $p_{X,Y} = 1/\pi$）变换到 $(r, \theta) \in [0, 1] \times [0, 2\pi)$：
  $$p_{R,\Theta}(r, \theta) = p_{X,Y}(r\cos\theta, r\sin\theta)\,\bigl|\det J_g(r, \theta)\bigr| = \frac{1}{\pi}\cdot r = \underbrace{2r}_{p_R(r)} \cdot \underbrace{\frac{1}{2\pi}}_{p_\Theta(\theta)}$$
- **分解为独立坐标：** 在直角坐标下，$X$ 与 $Y$ 被圆形边缘耦合；在极坐标下，联合密度干净地分解为 $R \perp \Theta$，其中 $p_R(r) = 2r$ 且 $\Theta \sim \mathrm{Unif}[0, 2\pi)$。
:::

::: {.slide title="概念检验：条件化、方差与雅可比"}
[Check Your Understanding]{.kicker}

用三个问题检验你对联合分布与密度变换的掌握：

1. **被解释方差（$R^2$）的上界：** 用 Eve 公式和最优预测子分解，从 $Y$ 预测飞镖的 $X$ 时，任何模型 $h(Y)$ 能达到的最大 $R^2 = 1 - \frac{\mathbb{E}[(X - h(Y))^2]}{\mathrm{Var}(X)}$ 是多少？
2. **$n$ 个可交换变量的最小相关系数：** 若 $Y_1, \dots, Y_n$ 各有方差 $\sigma^2$、两两相关系数为 $\rho$，用 $\mathrm{Var}(\sum_{i=1}^n Y_i) \ge 0$ 求可能的最小负相关 $\rho$。
3. **无界的变换密度：** 若 $U \sim \mathrm{Unif}(0, 1)$，$Y = U^2$ 在 $(0, 1)$ 上的密度 $p_Y(y)$ 是什么？为什么它在 $y = 0$ 附近爆炸却仍然积分到 $1$？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. $R^2 \le \frac{\mathrm{Var}(\mathbb{E}[X \mid Y])}{\mathrm{Var}(X)}$。对飞镖，$\mathbb{E}[X \mid Y] = 0$ 是常数，所以 $\mathrm{Var}(\mathbb{E}[X \mid Y]) = 0$，对*每个*预测子 $h(Y)$ 上界都是 **$R^2 = 0$**。
2. $\mathrm{Var}(\sum_{i=1}^n Y_i) = n\sigma^2(1 + (n-1)\rho) \ge 0 \implies \boldsymbol{\rho \ge -\frac{1}{n-1}}$（当 $\sum_{i=1}^n Y_i = 0$ 时取到，例如 $Y_2 = -Y_1$ 在 $n=2$ 时给出 $\rho = -1$）。
3. $g^{-1}(y) = \sqrt{y}$ 的导数为 $\frac{1}{2\sqrt{y}}$，所以 $(0, 1)$ 上 **$p_Y(y) = \frac{1}{2\sqrt{y}}$**。平方强烈压缩 $0$ 附近的区间，使概率密度随 $y \downarrow 0$ 堆到 $\infty$，但 $\int_0^1 \frac{1}{2\sqrt{y}}\,dy = [\sqrt{y}]_0^1 = 1$。
:::
:::

::: {.slide title="小结：联合分布与变换"}
[Key Takeaways]{.kicker}

| 运算 / 定理 | 数学公式 | 飞镖 / 基准算例 | 深度学习中的角色 |
| :--- | :--- | :--- | :--- |
| **边缘化** | $p_X(x) = \int_{-\infty}^\infty p_{X,Y}(x, y)\,dy$ | 平坦圆盘 $1/\pi \to$ 半圆 $\frac{2}{\pi}\sqrt{1-x^2}$ | 把隐变量积分掉 |
| **条件化与独立** | $p_{X\mid Y}(x\mid y) = \frac{p_{X,Y}(x,y)}{p_Y(y)}$；$X \perp Y \iff p_{X,Y} = p_X p_Y$ | 在弦 $\|x\| \le \sqrt{1-y^2}$ 上均匀（相依） | 判别式与自回归模型 |
| **最优 MSE 预测子** | $\mathbb{E}[(X-h(Y))^2] = \mathbb{E}[\mathrm{Var}(X\mid Y)] + \mathbb{E}[(\mathbb{E}[X\mid Y]-h(Y))^2]$ | 最优预测子 $h^\star(Y) = \mathbb{E}[X \mid Y]$ | 用 $L_2$ 损失训练的神经网络 |
:::

::: {.slide title="小结：联合分布与变换（续）"}
[Key Takeaways]{.kicker}

| 运算 / 定理 | 数学公式 | 飞镖 / 基准算例 | 深度学习中的角色 |
| :--- | :--- | :--- | :--- |
| **全方差公式** | $\mathrm{Var}(X) = \mathbb{E}[\mathrm{Var}(X \mid Y)] + \mathrm{Var}(\mathbb{E}[X \mid Y])$ | 混合：$1.00\text{ (组内)} + 2.56\text{ (组间)} = 3.56$ | ANOVA、$R^2$ 上界与噪声分解 |
| **协方差与和的方差** | $\mathrm{Cov}(X,Y) = \mathbb{E}[XY]-\mu_X\mu_Y$；$\mathrm{Var}(\bar{X}_n) = \sigma^2/n$ | 圆盘上 $\mathrm{Cov}(X,Y)=0$，尽管相依 | Monte Carlo $\sigma/\sqrt{n}$ 与集成多样性 |
| **协方差矩阵 $\boldsymbol{\Sigma}$** | $\boldsymbol{\Sigma} = \mathbb{E}[(\mathbf{X}-\boldsymbol{\mu})(\mathbf{X}-\boldsymbol{\mu})^\top]$；$\mathrm{Var}(\mathbf{a}^\top\mathbf{X}) = \mathbf{a}^\top\boldsymbol{\Sigma}\mathbf{a} \ge 0$ | 圆盘 $\boldsymbol{\Sigma} = \mathrm{diag}(1/4, 1/4)$ | PCA、特征白化与马氏度量 |
| **雅可比密度规则** | $\log p_{\mathbf{Y}}(\mathbf{y}) = \log p_{\mathbf{X}}(\mathbf{x}) - \log\|\det J_g(\mathbf{x})\|$ | 对数正态峰值 $e^{-1}$；极坐标 $p_{R,\Theta} = 2r \cdot \frac{1}{2\pi}$ | 归一化流与重参数化密度 |
:::

## 小结

边缘密度来自把不需要的变量积分掉；条件密度来自沿一条细条带切开联合密度再重新归一化。条件均值是最优的平方误差预测子，而全方差公式把变量的方差分成条件变量能解释的部分和它不能解释的部分。协方差和相关系数量度的是线性关联而非一般的依赖，对 $n$ 个方差有限的独立抽样求平均把方差降到 $\sigma^2/n$。在一个光滑可逆的映射下，密度被局部体积拉伸——由雅可比行列式的绝对值给出——所除。我们的飞镖把这些思想聚在一起：它的直角坐标相依却不相关，而在极坐标下它们变成两个独立的变量。
