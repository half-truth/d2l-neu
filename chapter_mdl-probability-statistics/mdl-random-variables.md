# Random Variables
:label:`sec_mdl-random_variables`

在 :numref:`sec_prob` 中，我们通过计数来构建概率。一枚骰子有六个面，一个标签
属于十个类别之一，一个事件的概率就是它的各结果的概率之和。而神经网络处理的大
多数数字并非如此。一个像素的强度、初始化时抽取的一个权重，或者扩散模型加到图
像上的高斯噪声，都可以取到某个区间内的任意值，取值多得无法一一列举。那么，其
中单独某一个值的概率是多少？

想象一支飞镖被随意地掷向一块圆形标靶，它落在靶上任意位置的可能性都相同，并设
想它停在半径一半的距离处。若问这有多大概率发生，我们会把距离取整（比如说，介
于 $0.45$ 与 $0.55$ 个半径之间），这大约十分之一的时间会发生一次。多要求一位
精度，概率就缩小十倍；再要求一位，概率又缩小十倍。若有无穷多位数字，概率便是
零，然而飞镖显然落在某处。

出路在于不再追问单个点的概率，而是改问概率在它附近累积得有多快。每当我们将区
间收窄十倍，它的概率就缩小十倍，因此概率与宽度之比保持不变。这个单位长度上的
概率就是*密度*。有了它，离散概率的每一件工具都可以照搬到连续变化的量上，只须
把求和换成积分。

下文有些内容会重访 :numref:`sec_prob`，现在扩展到连续变量并配上证明：我们在那
里已经引出过均值和方差，所以这里直接进入它们的连续形式与代数运算。除此之外，
我们还将介绍密度本身、一个从累积分布函数抽样的通用方法、Markov 与 Chebyshev
的尾部界，以及一种尾部如此之重以至于这两个界都失效的钟形密度。如果这一节你只
带走两个结论，那就带上密度与累积分布函数之间的关系
:eqref:`eq_mdl-cdf_deriv`，以及 Markov 不等式 :eqref:`eq_mdl-markov`——本章其
余的尾部界都由它们衍生而来。我们全程围绕这支飞镖展开，聚焦单个数字——它到圆心
的距离，而把它的两个坐标以及密度的变换留待
:numref:`sec_mdl-joint-distributions`。

```{.python .input #random-variables-imports}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #random-variables-imports}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #random-variables-imports}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #random-variables-imports}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 密度

我们分三步展开密度的想法：先在单点上，把它看作不断收窄的区间的极限；再到区间
上，把它看作曲线下的面积；最后通过累积这块面积的函数来理解它，这个函数同时也
给了我们一种抽样的实用方法。

### 从区间到密度

要把“单位长度上的概率”说清楚，我们首先需要飞镖落在给定距离范围内的概率。设
$R$ 为飞镖到半径为 $1$ 的标靶圆心的距离。只要飞镖击中半径 $r$ 的圆盘，它就在
距圆心 $r$ 之内。因为靶上每一处都同等可能，这个概率就是该圆盘占靶面积的比例：

$$
P(R\le r)=\frac{\pi r^2}{\pi}=r^2,\qquad 0\le r\le 1.
$$

一半的半径只占四分之一的概率，因为它只占四分之一的面积。于是，以 $0.5$ 为中
心、宽度为 $\epsilon$ 的区间的概率为
$(0.5+\epsilon/2)^2-(0.5-\epsilon/2)^2=\epsilon$，这正好给出了开篇例子中的数字：

| 区间 | 宽度 $\epsilon$ | 概率 | 概率 $/\ \epsilon$ |
|:--|--:|--:|--:|
| $[0.45, 0.55]$ | $0.1$ | $0.1$ | $1$ |
| $[0.495, 0.505]$ | $0.01$ | $0.01$ | $1$ |
| $[0.4995, 0.5005]$ | $0.001$ | $0.001$ | $1$ |

每收窄十倍，概率便除以十，而比值保持不变。这个极限比值正是我们要命名的东西。
随机变量 $X$ 在 $x$ 处的*概率密度*是 $x$ 附近单位长度上的概率，

$$
p(x)=\lim_{\epsilon\downarrow0}\frac{P(x\le X<x+\epsilon)}{\epsilon},
$$

只要该极限存在。等价地，对一段小区间而言，概率约等于其长度乘以密度，

$$P(x\leq X<x+\epsilon)\approx\epsilon\, p(x),$$
:eqlabel:`eq_mdl-pdf_def`

误差比 $\epsilon$ 收缩得更快。这描述的是逐点意义的密度，目前这就够了；下一小
节我们再用区间给出正式定义。对我们的飞镖，对 $(0,1)$ 中任一距离 $r$，区间
$[r,r+\epsilon)$ 的概率为 $(r+\epsilon)^2-r^2=2r\epsilon+\epsilon^2$。除以宽度
$\epsilon$ 得 $2r+\epsilon$，令 $\epsilon\to 0$ 即得

$$p(r)=2r,\qquad 0\le r\le 1.$$

密度从圆心到边缘线性增长，映照出半径 $r$ 处圆周的长短：离圆心越远，靶面就越
多。在 $r=0.5$ 处密度等于 $1$，与上表中的比值一致。

请注意，密度不是概率。在 $r=0.9$ 处，飞镖的密度是 $1.8$；而一个在 $[0,0.1]$
上处处等可能的变量在该区间上的密度为 $10$，因为它把总概率 $1$ 压进了长度
$0.1$ 的一段。密度可以取任何非负值，不过它只有在总长度小于 $1/10$ 的集合上才
可能超过 $10$，否则该集合的概率就会超过 $1$。不妨把密度当作一种速率，就像速
度一样。汽车的速度告诉你距离累积得多快，而不是汽车走了多远。同样，$r=0.9$ 处
的密度 $1.8$ 告诉你概率随 $r$ 越过 $0.9$ 累积得多快，而不是点 $0.9$ 本身占有
多少概率。

因为单个点长度为零，它携带的概率也是零。对每个 $\epsilon>0$，点 $x$ 都落在
$[x,x+\epsilon)$ 内，所以 $P(X=x)$ 至多约为 $\epsilon\,p(x)$，而它随 $\epsilon$
缩到零而消失。于是，对任何有密度的随机变量，

$$P(X=x)=0\qquad\textrm{for every } x.$$

这化解了开篇的谜题：飞镖以零概率落在距离 $0.5$ 处，正如它落在其他任何精确距离
上一样，然而它必然落在某处。在连续概率中，概率为零的事件并非不可能。

携带正概率的单个点称为*原子*。有密度的变量没有原子，而骰子投掷这样的离散变量
完全由原子构成。有些变量两者兼有。例如，输入为标准正态的 ReLU 单元的输出以
$\tfrac12$ 的概率等于 $0$（一个原子），并把剩下的一半概率以密度铺在
$(0,\infty)$ 上（习题
:exref:`ex_mdl-random-variables-rectified-gaussian` 给出细节）。

上面的表来自精确的面积公式，但模拟根本不需要公式。要把飞镖均匀地掷向圆形靶，
计算机可以先对包围它的正方形 $[-1,1]^2$ 均匀投掷，只保留落在圆内的那些，这样
靶上每一处仍同等可能。下面我们统计落在三个区间各自中的飞镖比例，再除以区间宽
度。

```{.python .input #random-variables-density-to-probability}
rng = np.random.default_rng()
xy = rng.uniform(-1, 1, size=(4 * 10**6, 2))           # darts on the square
on_board = (xy**2).sum(axis=1) <= 1                    # keep those on the board
r_dart = np.linalg.norm(xy[on_board], axis=1)          # distances R
for width in [0.1, 0.01, 0.001]:
    prob = np.mean(np.abs(r_dart - 0.5) <= width / 2)  # fraction in the bin
    print(f'width {width:<5}  probability {prob:.5f}  ratio {prob / width:.3f}')
```

正如所料，每收窄十倍，比例便缩小十倍，而比值始终接近 $1=p(0.5)$。但精确的表
没有揭示的是，实践中非常窄的区间会有多嘈杂。四百万支飞镖中约 $3.1$ 百万支落在
靶上，其中只有约 $3{,}000$ 支落入宽度 $0.001$ 的区间，所以最后的比值每次运行会
波动百分之几。

### 概率即面积

到目前为止，我们都是从极小区间的概率出发读出密度。现在反过来：给定密度，如何
求出整个区间的概率？把实数轴分割成宽度为 $\epsilon$ 的区间
$[\epsilon i,\epsilon(i+1))$。由 :eqref:`eq_mdl-pdf_def`，每个区间的概率约为
$\epsilon\,p(\epsilon i)$，又因为这些区间互不相交，它们的概率可以相加。宽度乘
高度求和构成黎曼和，当 $\epsilon$ 缩到零时它趋近曲线下的面积，即积分
(:numref:`sec_mdl-integral_calculus`)。由于 $X$ 必然取某个实数值，所有区间合
起来的概率为一：

$$
1=P(X\in\mathbb{R})\approx\sum_i \epsilon\, p(\epsilon i)
\;\xrightarrow[\epsilon\to0]{}\; \int_{-\infty}^{\infty} p(x)\,dx .
$$

只对 $a$ 与 $b$ 之间的区间求和提示我们：一个区间的概率就是密度在其上方覆盖的
面积。严格说来，这个论证是动因而非证明：区间大约有 $1/\epsilon$ 个，它们各自
的误差虽都远小于 $\epsilon$，但只有当它们在 $x$ 上一致收缩时，总和才可以忽略。
为了把事情建立在坚实的基础上，我们把这条面积公式升格为正式定义。

**定义。** 当 $p\ge0$ 且对所有 $a<b$ 满足

$$P(X\in(a, b]) = \int_{a}^{b} p(x)\,dx.$$
:eqlabel:`eq_mdl-pdf_int_int`

时，我们称随机变量 $X$ *具有密度* $p$。

令 $a\to-\infty$、$b\to\infty$ 可确认任何密度下的总面积都是 $1$。事实上，非负
性（$p\ge 0$）与总面积为一这两个条件，正是一个函数成为合法密度的全部要求。
:numref:`fig_mdl-prob-pdf-area` 以一个双峰密度演示了这一定义。我们的飞镖同样
通过检验：对 $0\le a<b\le 1$，积分 $\int_a^b 2r\,dr=b^2-a^2$ 恰好还原了基于面
积的概率 $P(a<R\le b)$，确认 $2r$ 确实是它的密度。特别地，落在外半径上的概率
为 $\int_{0.5}^1 2r\,dr=1-0.25=0.75$：靶面足足有四分之三位于半径一半之外。

![一个概率密度 $p(x)$。曲线下总面积为 $1$；$X$ 落在从 $a$ 到 $b$ 的区间内的概率是其上方阴影窄条的面积 $\int_a^b p(x)\,dx$。密度本身不是概率（它可以超过 $1$）；只有它在一个区间上的积分才是。](../img/mdl-prob-pdf-area.svg)
:label:`fig_mdl-prob-pdf-area`

### 累积分布函数

有时用一个取值本身就是真正概率的函数会很方便，而且它对离散与连续变量一视同
仁。$X$ 的*累积分布函数*（c.d.f.）给出 $X$ 落在不大于 $x$ 处的概率。当 $X$ 有
密度时，这就是密度在 $x$ 左侧的面积：

$$
F(x) = P(X \le x) = \int_{-\infty}^{x} p(t)\,dt.
$$
:eqlabel:`eq_mdl-cdf_def`

换言之，$F$ 从左到右扫过实数轴，一路累积概率。当 $x\to-\infty$ 时它从 $0$ 起
步，当 $x\to\infty$ 时升到 $1$。它永远不会下降，因为非负密度 $p$ 只会加面积；
且只要 $X$ 有密度，$F$ 就是连续的。对我们的飞镖，我们在最开头就算过它：
$r<0$ 时 $F(r)=0$，$0\le r\le 1$ 时 $F(r)=r^2$，$r>1$ 时 $F(r)=1$。那个函数正
是我们的出发点，密度 $2r$ 直接由它而来。

与密度不同，c.d.f. 对每一个随机变量都有定义。报告 $0$ 或 $1$ 的均匀硬币的 c.d.f.
为

$$
F(x) = \begin{cases}
0 & x < 0, \\
\tfrac12 & 0 \le x < 1, \\
1 & x \ge 1,
\end{cases}
$$

它是一条*阶梯*，在每个原子处向上跳起该原子的概率那么高。由于
$F(x)=P(X\le x)$ 把恰好位于 $x$ 处的原子也计入，这个函数在每次跳跃处取上方的
值。更一般地，每个 c.d.f. 都是*右连续*的，即
$\lim_{y\downarrow x}F(y)=F(x)$。混合变量兼有两种行为：前文提到的 ReLU 输出的
c.d.f. 在 $x<0$ 时为 $0$，在 $x=0$ 处跳到 $\tfrac12$，然后平滑地爬向 $1$。于
是单个函数统一了离散、连续与混合随机变量；:numref:`fig_mdl-prob-cdf-types` 各
画出一个。

![三个累积分布函数。(a) 飞镖到圆心的距离：$F(r)=r^2$ 从 $0$ 连续升到 $1$。(b) 报告 $0$ 或 $1$ 的均匀硬币：一条在每个原子处跳起 $\tfrac12$ 并在该处取上方值的阶梯（实心圆点）。(c) 标准高斯的 ReLU：$x<0$ 时 $F$ 为 $0$，在 $x=0$ 处跳到 $\tfrac12$，此后沿高斯 c.d.f. $\Phi(x)$ 平滑上升。](../img/mdl-prob-cdf-types.svg)
:label:`fig_mdl-prob-cdf-types`

当密度存在时，c.d.f. 与密度携带同样的信息：对 $p$ 积分得到 $F$，对 $F$ 求导
还原出 $p$。这把我们开篇那个区间不断收窄的极限找了回来，如今它已是一条定理。

**命题（密度是 c.d.f. 的导数）。** *若 $X$ 有在 $x$ 处连续的密度 $p$，则 $F$
在 $x$ 处可导，且*

$$
F'(x) = p(x).
$$
:eqlabel:`eq_mdl-cdf_deriv`

*特别地，单位长度上的概率
$P(x\le X<x+\epsilon)/\epsilon$ 在 $\epsilon\downarrow0$ 时趋于 $p(x)$。*

**证明。** 由 :eqref:`eq_mdl-cdf_def`，$F$ 是 $p$ 的“迄今为止面积”函数。微积
分基本定理说，“迄今为止面积”函数的导数在被积函数连续的每一点等于被积函数
(:numref:`sec_mdl-integral_calculus`)。对第二个论断，对每个 $\delta>0$，单个
点 $x$ 的概率至多为 $\int_{x-\delta}^{x}p(t)\,dt$，而这些积分随 $\delta$ 趋于
零。因此包含或去掉一个端点毫无影响，故
$P(x\le X<x+\epsilon)=F(x+\epsilon)-F(x)$，而这个比值正是 $F$ 的一个差商。
$\blacksquare$

对飞镖，$(0,1)$ 上 $F'(r)=2r$，还原了我们从区间得到的密度。
:numref:`fig_mdl-prob-pdf-cdf` 把两个函数并排放置：左侧的阴影面积 $\int_a^b p$
等于右侧的竖直增量 $F(b)-F(a)$。

![左：一个密度 $p$，从 $a$ 到 $b$ 区间上的面积加阴影。右：对应的 c.d.f. $F(x)=\int_{-\infty}^x p$，一条从 $0$ 到 $1$ 的递增曲线；增量 $F(b)-F(a)$ 等于左侧的阴影面积。密度是 c.d.f. 的斜率 $\left(F'=p\right)$，而 c.d.f. 是密度下累积的面积。](../img/mdl-prob-pdf-cdf.svg)
:label:`fig_mdl-prob-pdf-cdf`

### 分位数与逆变换抽样

计算机让我们随手可得在 $0$ 与 $1$ 之间处处等可能的随机数。要模拟飞镖，或任何
其他连续分布，我们需要一种方法把这些均匀抽到的数变成来自目标分布的样本。

我们的构件是一切密度中最简单的一种。若随机变量 $U$ 的密度在 $[0,1]$ 上为
$1$、在别处为 $0$，则称 $U$ *在 $[0,1]$ 上均匀*。此时 $[0,1]$ 的每个子区间的
概率都等于其长度，且 c.d.f. 就是简单的 $F_U(u)=u$（$0\le u\le 1$）。

c.d.f. 把一个值 $x$ 映到概率水平 $u$。反转这一映射，问给定的比例 $u$ 的概率
位于哪个值之下，就得到*分位数函数*。只要 $F$ 在满足 $0<F<1$ 的区间 $I$ 上连
续且严格递增，它就把 $I$ 一一映到 $(0,1)$ 上，其逆 $F^{-1}:(0,1)\to I$ 就是分
位数函数。它在 $u=0.25, 0.5, 0.75$ 处的值是*四分位数*，其中中间的四分位数
$F^{-1}(0.5)$ 称为*中位数*。对我们的飞镖，$F(r)=r^2$ 反演为
$F^{-1}(u)=\sqrt{u}$，给出四分位数 $0.5$、$0.707$ 与 $0.866$。注意中位数的飞
镖落在 $0.707$，远超半径一半，因为靶面有四分之三位于 $0.5$ 之外。

值得注意的是，分位数函数还是一个通用抽样器。

**命题（逆变换抽样）。** *设 $F$ 是一个在满足 $0<F<1$ 的区间 $I$ 上严格递增的
连续 c.d.f.，$U$ 在 $[0,1]$ 上均匀。则 $X=F^{-1}(U)$ 的 c.d.f. 为 $F$。*

**证明。** 以概率一，$U$ 落在 $(0,1)$ 内，故 $X$ 有定义且落在 $I$ 中。对 $I$
中的 $x$，事件 $F^{-1}(U)\le x$ 与 $U\le F(x)$ 重合，因为 $F$ 在 $I$ 上递增。
由于 $U$ 在 $[0,1]$ 上均匀，第二个事件的概率等于 $[0,F(x)]$ 的长度：

$$
P\bigl(F^{-1}(U)\le x\bigr) = P\bigl(U\le F(x)\bigr) = F(x).
$$

对 $I$ 左侧的 $x$，$F(x)=0$ 且恒有 $X>x$；对 $I$ 右侧的 $x$，$F(x)=1$ 且恒有
$X\le x$。$\blacksquare$

注意这个假设允许 $F$ 在区间之外是平的，正如飞镖的 c.d.f. 那样（$r<0$ 时
$F=0$，$r>1$ 时 $F=1$）。把 $F^{-1}$ 换成*广义逆*
$F^{-}(u)=\min\{x:F(x)\ge u\}$ 则可以完全去掉这个假设，并且同样能对阶梯型
c.d.f. 抽样。

对飞镖，逆变换抽样给出 $R=\sqrt{U}$。人们很想走捷径取 $R=U$，而不必运行任何
一行代码，我们就能立刻看出这为何行不通：$R=U$ 会把一半的飞镖放进 $r<0.5$，而
那里只应有四分之一。:numref:`fig_mdl-prob-inverse-transform` 在我们的双峰密度
上展示了这个构造的几何。密度越高处，c.d.f. 上升越陡，于是竖直轴上等距分布的
水平线在水平轴上被压缩成一团密集的样本。

![逆变换抽样。竖直轴上的均匀水平线 $U$（左）经 c.d.f. $F$ 反射到水平轴上的值 $x=F^{-1}(U)$。在 $F$ 陡峭之处，也就是密度 $p=F'$ 大之处，均匀分布的水平线被压缩成密集的样本团，因此反射点的直方图重现了 $p$。](../img/mdl-prob-inverse-transform.svg)
:label:`fig_mdl-prob-inverse-transform`

现在我们有两种截然不同的方法生成飞镖的距离：向正方形掷飞镖并保留落在靶上的
那些，或者干脆计算 $\sqrt{U}$。下面的单元比较这两种方法，以及天真的捷径
$R=U$。

```{.python .input #mdl-random-variables-quantiles-and-inverse-transform-sampling}
u = rng.uniform(size=10**6)
r = np.sqrt(u)                                         # R = F^{-1}(U)
print(f'P(R < 0.5): darts {np.mean(r_dart < 0.5):.3f}, sqrt(U) '
      f'{np.mean(r < 0.5):.3f}, naive U {np.mean(u < 0.5):.3f}')
print(f'mean distance: darts {r_dart.mean():.3f}, sqrt(U) {r.mean():.3f}')
```

两种有效的方法结果一致：都有四分之一的距离落在 $0.5$ 以下，平均距离都接近
$0.667$，这个数字我们将在下一小节推导。天真的捷径 $U$ 把一半样本放在 $0.5$ 以
下，因为它把距离均匀地铺在 $[0,1]$ 上，忽略了靶面靠边缘处远比靠圆心处面积大这
一事实。

## 均值与方差

一个密度规定了整个分布，而两个汇总的数字往往就告诉我们需要知道的大部分信息：
分布中心在哪里，散布得有多宽。:numref:`sec_prob` 对离散变量介绍过这两个量并给
出了它们的动机；这里我们把它们推广到密度，并证明我们所依赖的代数法则。

### 均值

均值对 $X$ 的取值求平均，按各自的概率加权。对有密度的变量，像前面那样把实数轴
切成宽度为 $\epsilon$ 的区间，可知位于 $\epsilon i$ 的那个区间贡献其值
$\epsilon i$ 乘以其概率（约 $\epsilon\,p(\epsilon i)$），所得的和趋于一个积分。
因此 $X$ 的*均值*，或*期望*，为

$$
\mu_X=\mathbb{E}[X]=\sum_i x_i\,p_i\quad\textrm{(discrete)},\qquad
\mu_X=\mathbb{E}[X]=\int_{-\infty}^{\infty} x\,p(x)\,dx\quad\textrm{(density)}.
$$
:eqlabel:`eq_mdl-exp_def`

与离散情形一样，均值起着平衡点的作用：一根沿线密度为 $p$ 的细杆在 $\mu_X$ 处
平衡。为使这个定义有意义，我们要求离散情形 $\sum_i|x_i|\,p_i<\infty$，密度情
形 $\int|x|\,p(x)\,dx<\infty$。当这一条件不成立时，均值不存在，我们很快就会遇
到一个具体的密度发生这种情况。用同样的概率权重，我们可以直接对任意函数 $g(X)$
求平均，

$$
\mathbb{E}[g(X)]=\sum_i g(x_i)\,p_i,\qquad
\mathbb{E}[g(X)]=\int_{-\infty}^{\infty} g(x)\,p(x)\,dx,
$$

同样要求 $|g|$ 的和或积分有限。注意这有多方便：我们用 $X$ 的概率给 $g$ 的取值
加权，而不必先求出变换后的变量 $g(X)$ 的分布。这条法则有个著名的名字，叫“无
意识统计学家定律”，因为它用起来如此自然，以至于人们很容易忘记它是一条定理而
非 $\mathbb{E}[g(X)]$ 的定义。请记住 $\mathbb{E}[g(X)]$ 一般不同于
$g(\mathbb{E}[X])$；当 $g$ 是凸函数时，Jensen 不等式
(:numref:`subsec_mdl-jensen`) 告诉我们哪一边更大。

对我们的飞镖，

$$
\mathbb{E}[R]=\int_0^1 r\cdot 2r\,dr=\tfrac23 .
$$

平均距离是 $0.667$ 而非 $0.5$，这同样是因为靶面靠边缘处比靠圆心处面积大。还要
注意均值略低于中位数 $0.707$：落在圆心附近的为数不多的飞镖把平均值往下拉，比
它们把中间值推移得更多。

期望的性质中我们用得最多的是线性性。我们在 :numref:`sec_prob` 中依赖过它；这
里来证明它。

**命题（期望的线性性）。** *对均值存在的随机变量 $X,Y$ 与常数 $c,d$，*

$$
\mathbb{E}[cX+d]=c\,\mathbb{E}[X]+d,
\qquad
\mathbb{E}[X+Y]=\mathbb{E}[X]+\mathbb{E}[Y].
$$
:eqlabel:`eq_mdl-exp_linear`

**证明。** 两个恒等式都来自定义均值的和（或积分）的线性性。对第一个，
$\mathbb{E}[cX+d]=\sum_i(cx_i+d)p_i = c\sum_i x_i p_i + d\sum_i p_i =
c\,\mathbb{E}[X]+d$，其中用到 $\sum_i p_i=1$。对第二个，设 $p_{ij}$ 为
$(X,Y)=(x_i,y_j)$ 的概率，即如 :numref:`sec_prob` 中那对变量的联合分布。拆开
求和并认出边缘 $\sum_j p_{ij}=P(X=x_i)$ 与 $\sum_i p_{ij}=P(Y=y_j)$，得

$$
\mathbb{E}[X+Y]=\sum_{i,j}(x_i+y_j)\,p_{ij}
=\sum_{i,j} x_i\,p_{ij} + \sum_{i,j} y_j\,p_{ij} = \mathbb{E}[X]+\mathbb{E}[Y].
$$

对密度，完全相同的计算换成一维联合密度（$p_{ij}$ 的连续对应物，
由 :numref:`sec_mdl-joint-distributions` 定义）上的积分即可。$\blacksquare$

关键在于，第二个恒等式完全不需要独立性：无论 $X$ 与 $Y$ 相互依赖得多紧，和的
均值总等于均值的和。每当我们把期望损失当作数据集上的平均来计算时，依赖的都是
这个事实。

### 方差与标准差

均值告诉我们分布坐落在哪里，却对它在那里聚得有多紧只字未提。如同
:numref:`sec_prob`，我们用离均值的平均平方距离来度量散布，称为*方差*，

$$\sigma_X^2 = \textrm{Var}(X) = \mathbb{E}\bigl[(X-\mu_X)^2\bigr],$$
:eqlabel:`eq_mdl-var_def`

只要 $\mathbb{E}[X^2]<\infty$ 它就有定义。展开平方并应用线性性
:eqref:`eq_mdl-exp_linear`（把 $\mu_X$ 当作常数），得到一个通常容易算得多的形
式：平方的均值减去均值的平方，

$$
\textrm{Var}(X)
 = \mathbb{E}\bigl[X^2 - 2\mu_X X + \mu_X^2\bigr]
 = \mathbb{E}[X^2] - 2\mu_X\,\mathbb{E}[X] + \mu_X^2
 = \mathbb{E}[X^2] - \mu_X^2.
$$
:eqlabel:`eq_mdl-var_comp`

对有密度的变量，均值与方差因此由两个积分给出

$$
\mu_X = \int_{-\infty}^\infty x\,p(x)\,dx,
\qquad
\sigma^2_X = \int_{-\infty}^\infty x^2 p(x)\,dx - \mu_X^2 .
$$
:eqlabel:`eq_mdl-cont_mean_var`

对飞镖，$\mathbb{E}[R^2]=\int_0^1 r^2\cdot 2r\,dr=\tfrac12$，于是
$\textrm{Var}(R)=\tfrac12-\tfrac49=\tfrac1{18}\approx 0.056$。对 $[0,1]$ 上的
均匀变量 $U$，$\mu_U=\int_0^1 u\,du=\tfrac12$，
$\textrm{Var}(U)=\tfrac13-\tfrac14=\tfrac1{12}$。

改变单位或对数据中心化都是仿射变换。在仿射映射 $cX+d$ 下，平移量 $d$ 从方差
中消失，而尺度因子 $c$ 以平方出现。的确，线性性给出
$\mu_{cX+d}=c\mu_X+d$，于是离均值的偏差为
$(cX+d)-\mu_{cX+d}=c(X-\mu_X)$；平方后取期望得

$$
\textrm{Var}(cX+d) = c^2\,\textrm{Var}(X).
$$
:eqlabel:`eq_mdl-var_affine`

还有两条性质值得记在心上。第一，方差永远非负，且当且仅当 $X$ 以概率一为常数
时才等于零，因为非负量 $(X-\mu_X)^2$ 的期望只有在它以概率一为零时才能消失。
第二，独立随机变量的方差相加（:numref:`sec_prob`）；我们将在
:numref:`subsec_mdl-covariance` 中证明这一点，同时给出当变量相互作用时取代独
立性假设的协方差项。

由于方差对偏差取了平方，它带着平方的单位，比如以美元计的利润对应“美元的平
方”。取平方根便恢复原单位，得到*标准差*，

$$
\sigma_X = \sqrt{\textrm{Var}(X)},
$$
:eqlabel:`eq_mdl-std_def`

它在仿射映射下按 $\sigma_{cX+d}=|c|\,\sigma_X$ 线性缩放。对我们的飞镖，
$\sigma_R=\sqrt{1/18}\approx 0.236$，以靶的半径为单位。

## 尾部

标准差为围绕均值的典型波动设定了自然尺度。下一个自然的问题是：当我们只知道均
值，或均值与方差时，最多能有多少概率停留在很远的尾部？两条经典不等式同时对所
有分布回答了这个问题。这两个界都相当粗糙，但出人意料的是，在不多加假设的前提
下它们已经是最尖锐的——一个简单的三点分布将证明这一点。随后我们转向一个既无均
值也无方差的钟形密度，看看那两条假设到底在保护我们什么。

### Markov 与 Chebyshev 不等式

第一个界只用均值，适用于任何非负随机变量。它的证明只有一行，然而本章几乎每条
尾部界都来自把它应用到变量某个精心挑选的函数上。

**命题（Markov 不等式）。** *若 $X\ge 0$ 的均值存在且 $t>0$，则*

$$
P(X \ge t) \le \frac{\mathbb{E}[X]}{t}.
$$
:eqlabel:`eq_mdl-markov`

**证明。** 设 $\mathbf{1}_{X\ge t}$ 为示性变量，当 $X\ge t$ 时等于 $1$，否则为
$0$。则对每个结果都有 $X \ge t\,\mathbf{1}_{X\ge t}$：当 $X\ge t$ 时右边是
$t\le X$，否则是 $0\le X$。两边取期望并用
$\mathbb{E}[\mathbf{1}_{X\ge t}]=P(X\ge t)$，得
$\mathbb{E}[X]\ge t\,P(X\ge t)$。$\blacksquare$

从几何上看，在 $[0,\infty)$ 上，$t$ 以下取 $0$、$t$ 起取 $t$ 的阶梯函数始终处
于直线 $y=x$ 之下（:numref:`fig_mdl-prob-markov-step`），所以它的平均值
$t\,P(X\ge t)$ 必须处于 $X$ 的平均值之下。把 $t$ 取为均值的十倍立刻得到一条经
验法则：任何非负总体中，至多十分之一可以超过其平均的十倍——无论我们看的是收
入、文件大小还是梯度范数。

![Markov 不等式的几何。对 $x\ge0$，阶梯函数 $t\,\mathbf{1}\{x\geq t\}$（橙）位于直线 $y=x$（蓝）之下，因此其平均 $t\,P(X\geq t)$ 不能超过 $\mathbb{E}[X]$。阴影缺口正是这个界让出去的部分。](../img/mdl-prob-markov-step.svg)
:label:`fig_mdl-prob-markov-step`

因为 Markov 不等式只用均值，它必然粗糙。把它应用到平方偏差 $(X-\mu_X)^2$（其
均值即方差）上，可同时约束两条尾部。这个结果归功于 Bienaymé 与
Chebyshev :cite:`Chebyshev.1867`。

**命题（Chebyshev 不等式）。** *对任何方差有限且非零的 $X$ 与任何 $\alpha>0$，*

$$P\bigl(|X - \mu_X| \ge \alpha\sigma_X\bigr) \le \frac{1}{\alpha^2}.$$
:eqlabel:`eq_mdl-chebyshev`

**证明。** 变量 $Z=(X-\mu_X)^2$ 非负，其均值为
$\textrm{Var}(X)=\sigma_X^2$，而事件 $|X-\mu_X|\ge\alpha\sigma_X$ 与事件
$Z\ge\alpha^2\sigma_X^2$ 相同。由于 $\sigma_X>0$，阈值
$t=\alpha^2\sigma_X^2$ 为正，故 Markov 不等式 :eqref:`eq_mdl-markov` 给出
$P(|X-\mu_X|\ge\alpha\sigma_X) \le \sigma_X^2/(\alpha^2\sigma_X^2) = 1/\alpha^2$。
$\blacksquare$

特别地，任何分布中至多 $1\%$ 可以落在离均值十个标准差之外。把同样的证明中的
$\alpha\sigma_X$ 换成绝对阈值 $\epsilon>0$，得到一个只要求方差有限、且也涵盖
退化情形 $\sigma_X=0$ 的等价形式：

$$
P\bigl(|X-\mu_X| \ge \epsilon\bigr) \le \frac{\textrm{Var}(X)}{\epsilon^2}.
$$

对我们的飞镖，$\mu_R=0.667$，$\sigma_R=0.236$。均值以下两个标准差是 $0.195$，
而以上两个标准差已完全在靶外，所以
$P(|R-\mu_R|\ge 2\sigma_R)=P(R\le 0.195)=0.195^2\approx 0.038$，远小于
Chebyshev 的界 $\tfrac14$。

既然 $\tfrac14$ 对飞镖如此宽松，那么对一切分布都成立的界还可能再收紧吗？不加
更多假设便不能，一个只支撑在三个点上的分布就是证明。设 $X$ 以概率 $q$ 各取值
$a-2$ 与 $a+2$，以剩下的概率 $1-2q$ 取值 $a$，其中 $0<q\le\tfrac12$。我们称
之为*三原子例子*。由对称性其均值为 $a$，方差为
$\textrm{Var}(X)=\mathbb{E}[(X-a)^2]=4q+4q=8q$，故 $\sigma_X=2\sqrt{2q}$。取
$\alpha=2$。当 $q$ 缩小时，阈值 $2\sigma_X=4\sqrt{2q}$ 随之缩小，而两个外侧原
子仍固定在离 $a$ 距离 $2$ 处。:numref:`fig_mdl-prob-chebyshev` 展示了由此产生
的三种情形。当 $q>\tfrac18$ 时阈值超过 $2$，两个外侧原子都不落入尾部，概率为
$0$。当 $q=\tfrac18$ 时阈值恰落在 $2$，给出 $\sigma_X=1$，并把 $a\pm 2$ 置于
离均值两个标准差处；两个外侧原子此时都计入，其总概率为 $2q=\tfrac14$，
Chebyshev 的界取到等号。当 $q<\tfrac18$ 时，两个外侧原子仍在阈值之外，但其合
计质量 $2q$ 低于 $\tfrac14$。

![三原子例子上的 Chebyshev 界：质量 $q$、$1-2q$、$q$ 画为 $a-2$、$a$、$a+2$ 处的竖条，阈值距离 $\alpha\sigma_X=4\sqrt{2q}$（$\alpha=2$）标为从 $a-\alpha\sigma_X$ 到 $a+\alpha\sigma_X$ 的水平括号。三个面板分别对应情形 $q>1/8$、$q=1/8$（界取到等号）与 $q<1/8$。橙色原子位于阈值处或之外，计入事件 $|X-a|\ge\alpha\sigma_X$。](../img/mdl-prob-chebyshev.svg)
:label:`fig_mdl-prob-chebyshev`

同一构造对每个 $\alpha\ge 1$ 都适用。取 $q=1/(2\alpha^2)$（它至多
$\tfrac12$），得 $\sigma_X=2\sqrt{2q}=2/\alpha$，于是阈值 $\alpha\sigma_X=2$
恰好落在外侧原子上，且 $P(|X-a|\ge\alpha\sigma_X)=2q=1/\alpha^2$。等号成立，
证明不存在比 $1/\alpha^2$ 更小的常数能对所有分布都成立。（对 $\alpha<1$，该
界超过 $1$，什么也没说。）

因此 Chebyshev 不等式刻画了在给定方差的一切分布中的最坏情形。对我们通常遇到
的分布，它相当宽松。一个均值为 $\mu$、标准差为 $\sigma$ 的高斯——密度为
$e^{-(x-\mu)^2/(2\sigma^2)}/(\sigma\sqrt{2\pi})$ 的钟形曲线，将在
:numref:`subsec_mdl-gaussian-clt` 中完整研究——在两个与三个标准差之外放入的概
率远小于 Chebyshev 所允许的：

| 离均值的距离 | Chebyshev 的界 | 高斯 |
|:--|--:|--:|
| $2\sigma$ 或更远 | $25\%$ | $4.6\%$ |
| $3\sigma$ 或更远 | $11\%$ | $0.27\%$ |

最坏情形的分布把全部尾部质量都堆在单一距离上，正如我们的三原子例子那样。典型
分布则把尾部摊开并迅速变薄。

### 重尾

Chebyshev 不等式要求方差有限，而均值本身就要求
$\int|x|\,p(x)\,dx<\infty$。出人意料的是，对一个光滑、看似无害的钟形曲线，这
两个条件都可能不成立。*柯西分布*的密度为

$$
p(x)=\frac{1}{\pi(1+x^2)} .
$$

这是一个合法的密度，因为 $\int_{-\infty}^\infty\frac{dx}{1+x^2}=[\arctan
x]_{-\infty}^{\infty}=\pi$。与尾部如 $e^{-x^2/2}$ 般骤降的高斯不同，柯西的尾部
只是代数式衰减，像 $1/(\pi x^2)$。二阶矩先失效。在 $[-L,L]$ 上积分得

$$
\int_{-L}^{L} x^2 p(x)\,dx=\frac{2}{\pi}\bigl(L-\arctan L\bigr),
$$

在 $L=10$、$100$、$1000$ 时分别算得 $5.43$、$62.7$ 与 $636$，无界增长，因为
被积函数 $x^2/(\pi(1+x^2))$ 趋近非零常数 $1/\pi$。于是
$\mathbb{E}[X^2]=\infty$，柯西分布没有有限方差。

均值则以更隐蔽的方式失效。因为被积函数 $x\,p(x)$ 是奇函数，人们很想由对称性宣
布均值为 $0$，的确对每个 $L$ 都有 $\int_{-L}^{L}x\,p(x)\,dx=0$。然而期望的定义
要求绝对收敛，而

$$
\int_{-L}^{L}|x|\,p(x)\,dx=\frac1\pi\log(1+L^2)
$$

随 $L\to\infty$ 无界增长。因此柯西均值不存在。没有绝对收敛时，积分的值取决于
取极限的方式：例如在不对称的区间 $[-L,2L]$ 上，

$$
\int_{-L}^{2L}x\,p(x)\,dx=\frac{1}{2\pi}\log\frac{1+4L^2}{1+L^2}
\;\xrightarrow[L\to\infty]{}\;\frac{\log 2}{\pi}\approx0.221 .
$$

既然没有均值可以收敛过去，那么对独立柯西抽样取平均会发生什么？人们或许仍希望
对 $1000$ 次抽样取平均会比单次抽样更接近 $0$——单次抽样以概率
$P(|X|>1)=1-\tfrac2\pi\arctan 1=\tfrac12$ 落在 $[-1,1]$ 之外。下面的单元画出
$10^5$ 次柯西抽样的滚动均值，与 $10^5$ 次标准高斯抽样的滚动均值并列，然后统计
$1000$ 个独立的平均（各对 $1000$ 次柯西抽样取平均）中还有多少离 $0$ 超过 $1$。

```{.python .input #random-variables-cauchy-diverges}
n = 10**5
idx = np.unique(np.logspace(0, 5, 500).astype(int)) - 1  # log-spaced n
running_mean = lambda x: (np.cumsum(x) / np.arange(1, n + 1))[idx]
d2l.plot(idx + 1, [running_mean(rng.standard_normal(n)),
                   running_mean(rng.standard_cauchy(n))],
         'n', 'running mean', legend=['Gaussian', 'Cauchy'],
         xscale='log', ylim=[-4, 4], figsize=(5, 3))
averages = rng.standard_cauchy((1000, 1000)).mean(axis=1)
print(f'averages of 1000 Cauchy draws with |average| > 1: '
      f'{np.mean(np.abs(averages) > 1):.2f}')
```

高斯的滚动均值平滑地趋近 $0$。柯西的滚动均值从不安定下来：它突然跳跃，每次跳
跃都由一次极端抽样触发，而一阶的跳跃可以在任意 $n$ 处袭来。取平均毫无改进。
$1000$ 次抽样的平均中约有半数仍离 $0$ 超过 $1$，与单次抽样的比例相当。事实上，
如我们所不加证明地陈述的，$n$ 个独立标准柯西变量的平均与单个标准柯西变量同分
布。

当一个分布的尾部比每个 $\lambda>0$ 的指数 $e^{-\lambda t}$ 都衰减得慢时，称其
为*重尾*。幂律尾部——$P(|X|>t)$ 如 $t^{-\alpha}$ 衰减——是典型例子：它们迫使
每个满足 $k\ge\alpha$ 的矩 $\mathbb{E}[|X|^k]$ 都为无穷，柯西分布对应
$\alpha=1$。但重尾并不自动意味着矩为无穷；我们在
:numref:`subsec_mdl-change-of-variables` 中推导的对数正态分布是重尾的，却所有
矩都有限。重尾在深度学习中很重要，因为其上的样本平均收敛缓慢甚至完全不收敛。
例如，有论证指出小批量梯度噪声是重尾的
:cite:`Simsekli.Sagun.Gurbuzbalaban.2019`，习题
:exref:`ex_mdl-random-variables-heavy-tail-averages` 让你检验这一假设。

本节的一切都逐个处理单个数字，而我们的飞镖落在一个平面上，有两个坐标。这两个
坐标不相关却远非独立，要弄清这一点就需要平面上的密度，我们将在
:numref:`sec_mdl-joint-distributions` 中处理。

## 小结

连续随机变量对每个单独的取值都赋予零概率，所以我们通过密度——单位长度上的概
率——来描述它的分布。对密度在一个区间上积分得到该区间的概率，c.d.f. 从左到右
累积这块面积且 $F'=p$，反演 c.d.f. 则把均匀噪声变成来自该分布的样本。Markov
与 Chebyshev 不等式仅凭均值或方差就能约束任何分布的尾部；Chebyshev 的界在最
坏情形下是紧的，但对典型分布却很宽松。像柯西这样的重尾分布既无均值也无方差，
对其抽样取平均也无助于缩小散布。最重要的是把 Markov 不等式带在身上：
:numref:`sec_mdl-concentration-generalization` 中的每条尾部界都由它衍生而来。

## 习题

1. **幂律尾部。** 设 $X$ 在 $x \ge 1$ 时有密度 $p(x) = 1/x^2$，其他情形
   $p(x) = 0$。
    1. 验证 $p$ 是一个密度，并计算 $P(X > 2)$ 与对每个实数 $x$ 的 c.d.f.
       $F(x)$。
    1. 求对 $u \in (0, 1)$ 的分位数函数 $F^{-1}(u)$、中位数以及另外两个四分位
       数。写出该分布的逆变换抽样器 $X = F^{-1}(U)$（见
       :numref:`fig_mdl-prob-inverse-transform`）。
    1. 证明 $\mathbb{E}[X] = \infty$。像梯度裁剪对梯度范数所做的那样，把 $X$
       在水平 $c > 1$ 处截断，得到 $\min(X, c)$。计算
       $\mathbb{E}[\min(X, c)]$，并描述它随 $c$ 如何增长。
    1. 对柯西密度 $p_C(x) = 1/\bigl(\pi(1+x^2)\bigr)$，推导正文中引用的
       $\int_{-L}^{L} x\,p_C(x)\,dx$ 与 $\int_{-L}^{2L} x\,p_C(x)\,dx$ 的值，
       以及它们在 $L \to \infty$ 时的极限。这两个极限对柯西分布的均值说明了
       什么？为什么对 (a) 中非负变量 $X$ 的均值不会出现这样的歧义？
   :exlabel:`ex_mdl-random-variables-power-law-tail`

1. **整流高斯。** 设 $X \sim \mathcal{N}(0, 1)$ 具有标准高斯密度
   $p_X(x) = \tfrac{1}{\sqrt{2\pi}}e^{-x^2/2}$ 与 c.d.f.
   $\Phi(x) = \int_{-\infty}^x p_X(t)\,dt$，并设 $Y = \max(0, X)$。这是一个预
   激活为标准正态的 ReLU 单元的输出，是初始化时单元的常见模型。
    1. 用 $\Phi$ 表示 c.d.f. $F_Y$ 并画出它的草图。$Y$ 在哪里有原子，质量是
       多少？$Y$ 是离散的、有密度的，还是混合的？
    1. 解释为什么 $Y$ 没有密度。对一个严格单调、连续可微的变换 $Y = g(X)$，
       :numref:`subsec_mdl-change-of-variables` 的换元法则给出密度
       $p_Y(y) = p_X(g^{-1}(y))\,|(g^{-1})'(y)|$。它的哪条假设对 ReLU 不成立？
    1. 以阈值 $c > 0$ 裁剪到 $[-c, c]$，正如 hard-tanh 激活在 $c = 1$ 时所做
       的那样，得到 $C = \min(\max(X, -c), c)$。写出 $C$ 的 c.d.f.，并求出使
       $C$ 的原子合计占有 $10\%$ 概率的阈值 $c$。该方程没有闭式解；使用 $\Phi$
       的函数表，或用 `math.erf` 与
       $\Phi(z) = \tfrac12\bigl(1 + \operatorname{erf}(z/\sqrt{2})\bigr)$。
    1. 证明 $\mathbb{E}[Y^2] = \tfrac12$ 与
       $\mathbb{E}[Y] = 1/\sqrt{2\pi}$。提示：写出
       $X^2 = Y^2 + \min(0, X)^2$ 并利用 $X$ 的对称性。
       :numref:`subsec_he_init` 的 He 初始化把权重方差乘以 $2$；这个因子补偿
       的是这两个矩中的哪一个？
   :exlabel:`ex_mdl-random-variables-rectified-gaussian`

1. [code] **Logistic 分布与校准。** Logistic 分布的 c.d.f. 为
   $F(x) = \operatorname{sigmoid}(x) = 1/(1 + e^{-x})$。
    1. 用 :eqref:`eq_mdl-cdf_deriv` 求它的密度及其分位数函数。它的四分位数是
       什么？
    1. 设 $X$ 具有连续、严格递增的 c.d.f. $F$。证明 $F(X)$ 在 $[0, 1]$ 上均
       匀。这是逆变换抽样的逆命题。
    1. 一个概率回归模型对每个输入 $i$ 预测目标 $y_i$ 的一个 logistic 分布，
       中心在正确位置 $\mu_i$ 但尺度为 $s$，即 c.d.f.
       $\operatorname{sigmoid}\bigl((y - \mu_i)/s\bigr)$。实际误差
       $y_i - \mu_i$ 服从标准 logistic 分布。用 (a) 的分位数函数抽取 $10^4$
       个误差，对 $s \in \{0.5, 1, 2\}$ 计算
       $u_i = \operatorname{sigmoid}\bigl((y_i - \mu_i)/s\bigr)$，并画出
       $u_i$ 的三个直方图。哪个形状揭示预测分布过窄，哪个揭示预测分布过宽？
       这样的直方图是概率预测校准性的标准检验
       :cite:`Gneiting.Balabdaoui.Raftery.2007`。
   :exlabel:`ex_mdl-random-variables-logistic-calibration`

1. **单侧 Chebyshev。** ● Chebyshev 不等式
   :eqref:`eq_mdl-chebyshev` 同时约束两条尾部。Cantelli 不等式约束单条尾部：
   对均值为 $\mu$、方差为 $\sigma^2$ 的 $X$ 与每个 $t > 0$，

   $$P(X - \mu \ge t) \le \frac{\sigma^2}{\sigma^2 + t^2}.$$

    1. 对每个 $u \ge 0$，把 Markov 不等式 :eqref:`eq_mdl-markov` 应用到
       $(X - \mu + u)^2$，证明
       $P(X - \mu \ge t) \le (\sigma^2 + u^2)/(t + u)^2$。选择 $u$ 证明
       Cantelli 不等式。
    1. 写出 $t = \alpha\sigma$ 时的界，并在 $\alpha = 1$ 与 $\alpha = 2$ 时与
       :eqref:`eq_mdl-chebyshev` 比较。
    1. 对给定的 $\mu$、$\sigma$ 与 $t$，找一个支撑在两点上、均值为 $\mu$、方
       差为 $\sigma^2$ 且取到该界的分布。
   :exlabel:`ex_mdl-random-variables-one-sided-chebyshev`

1. [extended] **重尾的平均。** ●●
   :citet:`Simsekli.Sagun.Gurbuzbalaban.2019` 论证了深度网络中 SGD 的梯度噪声
   是重尾的，用 $\alpha$-稳定分布（当 $\alpha < 2$ 时其方差为无穷）描述比用高
   斯更好。本项目测量蒙特卡洛平均在该机制下的行为，然后在一个小模型上检验这一
   前提。$x \ge 1$ 上的 Pareto 密度 $p(x) = \alpha x^{-\alpha-1}$（$\alpha > 0$）
   把习题 :exref:`ex_mdl-random-variables-power-law-tail` 的密度作为
   $\alpha = 1$ 的情形包含在内。
    1. 把习题 :exref:`ex_mdl-random-variables-power-law-tail` 的 b、c 两问推
       广到这一族：证明 $\mathbb{E}[X^k] < \infty$ 当且仅当 $k < \alpha$，对
       $\alpha > 1$ 计算均值 $\mu$，并写出一个逆变换抽样器。
    1. 设 $1 < \alpha < 2$，即均值有限而方差无穷。证明当 $n t^{-\alpha}$ 很小
       时，$n$ 次独立抽样中的最大者超过 $t$ 的概率接近
       $n t^{-\alpha}$，并求出最大抽样通常达到的尺度 $t_n$。启发式地论证样本
       均值的误差 $|\bar X_n - \mu|$ 的量级为 $n^{1/\alpha - 1}$ 而非
       $n^{-1/2}$。Simsekli 等人引用的广义中心极限定理使这一论证变得精确。
    1. 对 $\alpha \in \{1.5, 2.5, 3\}$ 与 $n \in \{10, 10^2, \ldots, 10^5\}$，
       在 $400$ 次重复上估计 $|\bar X_n - \mu|$ 的中位数，并把中位数误差的对数
       对 $\log n$ 拟合斜率。把 $\alpha = 1.5$ 时的斜率与 (b) 的速率
       $n^{1/\alpha - 1}$ 比较；把 $\alpha = 2.5$ 与 $\alpha = 3$ 时的斜率与
       方差有限时成立的速率 $n^{-1/2}$ 比较。
    1. 在每次重复中，构造区间
       $\bar X_n \pm 1.96\,\hat\sigma_n/\sqrt{n}$，其中 $\hat\sigma_n$ 是样本
       标准差；对高斯平均它以约 $95\%$ 的概率覆盖 $\mu$。记录它覆盖 $\mu$ 的
       频率。已知 $\hat\sigma_n$ 在每次运行中都有限，解释 $\alpha = 1.5$、
       $n = 10^5$ 时的覆盖率。这对由重尾样本（如小批量梯度）计算出的误差棒意味
       着什么？
    1. Hill 估计量 :cite:`Hill.1975` 从 $m$ 个正抽样的最大 $k$ 个
       $X_{(1)} \ge X_{(2)} \ge \cdots \ge X_{(m)}$ 估计尾部指数：

       $$\hat\alpha_k = \Bigl(\frac1k \sum_{i=1}^k \log\frac{X_{(i)}}{X_{(k+1)}}\Bigr)^{-1}.$$

       对 $\alpha \in \{1.5, 3\}$、$k \in \{10^2, 10^3, 10^4\}$，在 $10^5$ 个
       Pareto 抽样上检验它。然后训练 :numref:`sec_softmax_concise` 的
       softmax 回归。在训练后的参数处，对批量大小 $32$ 与 $256$，在 $1000$
       个小批量上收集小批量梯度与全批量梯度之差的坐标。对两种批量大小画出其绝
       对值的 $\hat\alpha_k$ 对 $k$ 的图。估计是否低于 $2$？结论对 $k$ 的依赖
       程度如何？
   :exlabel:`ex_mdl-random-variables-heavy-tail-averages`

:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/415)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/1094)
:end_tab:


:begin_tab:`tensorflow`
[Discussions](https://d2l.discourse.group/t/1095)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/1095)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §36.1]{.kicker}

随机变量：密度、累积分布、矩与尾部界<br>**概率密度 $p(x)$ · CDF $F'(x) = p(x)$ · 逆变换抽样 · 期望与方差 · Markov 与 Chebyshev · 重尾**
:::
:::

::: {.slide title="飞镖落在距离 0.5 处：概率是多少？"}
[The Continuous Paradox]{.kicker}

::: {.cols .vc}
::: {.col}
- **连续结果：** 均匀落在单位圆盘上的飞镖，其径向距离 $R \in [0, 1]$ 满足圆盘面积占比 $P(R \le r) = r^2$。
- **围绕 $r = 0.5$ 收窄区间：** 当区间宽度 $\epsilon$ 从 $0.1 \to 0.01 \to 0.001$ 收窄时，概率 $P(R \in \text{bin})$ 同步缩小，而比值 $P/\epsilon = 1$ 保持不变。
- **零概率 $\ne$ 不可能：** 每个单点都有 $P(R = r) = 0$，因为点的宽度为零，但概率仍以有限的局部速率累积。
:::

::: {.col .fig .big}
@fig:ch36-prob-dart-bins
:::
:::
:::

::: {.slide title="概率密度是单位长度上的概率"}
[Local Rate of Accumulation]{.kicker}

::: {.cols .vc}
::: {.col}
$$p(x) = \lim_{\epsilon \downarrow 0} \frac{P(x \le X < x + \epsilon)}{\epsilon}$$

- **推导飞镖的密度：** 将 $P(r \le R < r+\epsilon) = (r+\epsilon)^2 - r^2 = 2r\epsilon + \epsilon^2$ 除以 $\epsilon$，得 $p(r) = 2r$（$[0, 1]$ 上）。
- **几何意义：** 密度随 $r$ 线性增长，因为圆环周长 $2\pi r$ 在靠近外缘处更大。
- **速率而非概率：** 密度可以超过 $1$（如 $p(0.9) = 1.8$，或 $p(x) = 10$ 于 $[0, 0.1]$ 上）。
:::

::: {.col .fig}
@fig:ch36-prob-dart-density
:::
:::
:::

::: {.slide title="概率即密度曲线下的面积"}
[Formal Integral Definition]{.kicker}

::: {.cols .vc}
::: {.col}
- 将 $(a, b]$ 分割成宽度为 $\epsilon$ 的区间，对其概率求和 $\sum_i \epsilon\,p(\epsilon i)$ 构成黎曼和，收敛到定积分：
  $$P(X \in (a, b]) = \int_a^b p(x)\,dx$$
- **两个条件定义任意合法密度：**
  1. **非负性：** 对所有 $x \in \mathbb{R}$，$p(x) \ge 0$。
  2. **总面积为一：** $\int_{-\infty}^{\infty} p(x)\,dx = 1$。
- **飞镖外环：** $\int_{0.5}^1 2r\,dr = [r^2]_{0.5}^1 = 0.75$——靶面足足有四分之三位于半径一半之外。
:::

::: {.col .fig}
@fig:mdl-prob-pdf-area
:::
:::
:::

::: {.slide title="模拟飞镖靶：从区间到比值"}
[Monte Carlo Verification]{.kicker}

无须公式即可向单位圆盘均匀投掷飞镖：在包围正方形 $[-1, 1]^2$ 上均匀抽样，保留满足 $x^2 + y^2 \le 1$ 的点，再把 $r = 0.5$ 处的区间频率除以宽度 $\epsilon$：

@random-variables-density-to-probability

::: {.d2l-note}
**有限样本的区间噪声：** 把 $\epsilon$ 收窄十倍会使命中数缩小十倍（$3.14 \times 10^6$ 支飞镖中只有约 $3{,}100$ 支落入 $\epsilon = 0.001$ 的区间），导致经验比值在 $p(0.5) = 1$ 附近波动百分之几。
:::
:::

::: {.slide title="深度学习中的原子、密度与混合变量"}
[Discrete vs. Continuous vs. Mixed]{.kicker}

::: {.cols .vc}
::: {.col}
- **原子 vs. 密度：** 满足 $P(X = x) > 0$ 的点 $x$ 是**原子**（离散类别标签 $Y \in \{1,\dots,K\}$），而纯连续的权重 $W_{ij} \sim \mathcal{N}(0, \sigma^2)$ 没有原子。
- **混合分布（整流高斯 / ReLU）：** 将 $X \sim \mathcal{N}(0, 1)$ 通过 $Y = \max(0, X)$，会把所有负输入坍缩到**原子 $P(Y = 0) = 1/2$** 上。
- **正半轴：** 剩下 $50\%$ 的概率以高斯密度 $\frac{1}{\sqrt{2\pi}}e^{-y^2/2}$ 连续地铺在 $(0, \infty)$ 上。
:::

::: {.col .fig .big}
@fig:ch36-prob-mixed-relu
:::
:::
:::

::: {.slide title="累积分布函数（CDF）"}
[Unifying Discrete, Continuous, and Mixed Variables]{.kicker}

::: {.cols .vc}
::: {.col}
$$F(x) = P(X \le x) = \int_{-\infty}^x p(t)\,dt$$

- **普适法则：** 每个 CDF 都单调不减、右连续（$\lim_{y \downarrow x} F(y) = F(x)$），且从 $F(-\infty) = 0$ 走到 $F(+\infty) = 1$。
- **视觉特征：** 连续密度对应光滑曲线（$F(r) = r^2$），离散原子对应阶梯，混合的 ReLU 输出则是跳跃加平滑爬升。
:::

::: {.col .fig}
@fig:ch36-prob-cdf-types
:::
:::
:::

::: {.slide title="密度是 CDF 的导数"}
[Fundamental Theorem of Calculus]{.kicker}

::: {.cols .vc}
::: {.col}
- **命题：** 若 $X$ 有在 $x$ 处连续的密度 $p$，则 $F$ 在 $x$ 处可导，且
  $$F'(x) = p(x)$$
- **证明思路：** 由于 $F(x) = \int_{-\infty}^x p(t)\,dt$ 是“迄今为止面积”函数，微积分基本定理给出 $F'(x) = p(x)$。因为单点携带零质量，
  $$\frac{P(x \le X < x + \epsilon)}{\epsilon} = \frac{F(x + \epsilon) - F(x)}{\epsilon} \xrightarrow{\epsilon \downarrow 0} F'(x)$$
- **面积–斜率对偶：** 左侧的阴影面积 $\int_a^b p(x)\,dx$ 等于右侧的竖直增量 $F(b) - F(a)$。
:::

::: {.col .fig}
@fig:mdl-prob-pdf-cdf
:::
:::
:::

::: {.slide title="分位数、四分位数与逆变换抽样"}
[Turning Uniform Noise into Target Samples]{.kicker}

::: {.cols .vc}
::: {.col}
- **分位数函数 $F^{-1}(u)$：** $F$ 把值 $x$ 映到概率水平 $u \in (0, 1)$，而其逆 $F^{-1}(u)$ 返回分布的比例 $u$ 所在阈值之下的值。
  - 飞镖（$F(r) = r^2 \implies F^{-1}(u) = \sqrt{u}$）：四分位数为 $0.50$、**中位数 $\sqrt{0.5} \approx 0.707$** 与 $0.866$。
- **命题（逆变换抽样）：** 若 $U \sim \mathrm{Unif}(0, 1)$，则 $X = F^{-1}(U)$ 的 CDF 为 $F$：
  $$P\bigl(F^{-1}(U) \le x\bigr) = P\bigl(U \le F(x)\bigr) = F(x)$$
- 在 $p = F'$ 大之处，$F$ 上升陡峭，把均匀的竖直水平线压缩成密集的水平样本。
:::

::: {.col .fig}
@fig:mdl-prob-inverse-transform
:::
:::
:::

::: {.slide title="天真的捷径 R = U 为何在圆盘上失败"}
[Sampling Pitfall & Verification]{.kicker}

将 $10^6$ 次逆变换抽样 $R = \sqrt{U}$ 与二维拒绝采样飞镖及天真的捷径 $R = U$ 比较：

@mdl-random-variables-quantiles-and-inverse-transform-sampling

::: {.d2l-note .warn}
**$R = U$ 的几何失真：** 取 $R = U$ 会把径向距离均匀铺在 $[0, 1]$ 上，使 $50\%$ 的飞镖落在 $r < 0.5$ 内而非 $25\%$，并低估平均半径（$0.500$ 对 $0.667$）。
:::
:::

::: {.slide title="期望：分布的质心"}
[First Moment & Law of the Unconscious Statistician]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mu_X = \mathbb{E}[X] = \int_{-\infty}^{\infty} x\,p(x)\,dx, \qquad \mathbb{E}[g(X)] = \int_{-\infty}^{\infty} g(x)\,p(x)\,dx$$

- **飞镖的均值 vs. 中位数：** $\mathbb{E}[R] = \int_0^1 r(2r)\,dr = \frac{2}{3} \approx 0.667$，略低于中位数 $\sqrt{0.5} \approx 0.707$，因为较长的左尾把质心往内拉。
- **LOTUS 与存在性：** 只要 $\int |g(x)|\,p(x)\,dx < \infty$，任何函数 $g(X)$ 都可直接对 $p(x)$ 求平均，而无须推导 $p_{g(X)}$。
:::

::: {.col .fig}
@fig:ch36-prob-mean-lotus
:::
:::
:::

::: {.slide title="期望的线性性不需要独立性"}
[Algebra of the Mean]{.kicker}

**命题（期望的线性性）：** 对任何均值有限的随机变量 $X, Y$ 与常数 $c, d \in \mathbb{R}$，

$$\mathbb{E}[cX + d] = c\,\mathbb{E}[X] + d, \qquad \mathbb{E}[X + Y] = \mathbb{E}[X] + \mathbb{E}[Y]$$

::: {.cols}
::: {.col}
- **可加性的证明：** 用联合分布 $p_{ij} = P(X=x_i, Y=y_j)$ 给 $x_i + y_j$ 加权，并对每个和分别边缘化，得
  $$\sum_{i,j} (x_i + y_j)p_{ij} = \sum_i x_i \underbrace{\sum_j p_{ij}}_{p_X(x_i)} + \sum_j y_j \underbrace{\sum_i p_{ij}}_{p_Y(y_j)}$$
:::

::: {.col}
- **为什么这在深度学习中重要：**
  - $\mathbb{E}[X + Y] = \mathbb{E}[X] + \mathbb{E}[Y]$ **即使 $X$ 与 $Y$ 强烈相关也成立**。
  - 相关小批量或 token 序列上的期望平均损失总等于各期望损失的平均。
:::
:::
:::

::: {.slide title="方差与标准差"}
[Second Central Moment]{.kicker}

::: {.cols .vc}
::: {.col}
$$\sigma_X^2 = \mathrm{Var}(X) = \mathbb{E}\bigl[(X - \mu_X)^2\bigr] = \mathbb{E}[X^2] - \mu_X^2$$

- **仿射变换法则：** 平移 $d$ 不改变散布，而缩放 $c$ 使方差取平方（$\mathrm{Var}(cX + d) = c^2\,\mathrm{Var}(X)$ 且 $\sigma_{cX + d} = |c|\,\sigma_X$）。
- **算好的基准：** 飞镖半径 $R$ 有 $\mathbb{E}[R^2] = 1/2 \implies \mathrm{Var}(R) = 1/2 - 4/9 = 1/18$（$\sigma_R \approx 0.236$）；均匀 $U(0, 1)$ 有 $\mathrm{Var}(U) = 1/3 - 1/4 = 1/12$。
:::

::: {.col .fig}
@fig:ch36-prob-var-affine
:::
:::
:::

::: {.slide title="Markov 不等式：仅凭均值的尾部界"}
[The Ancestor of All Concentration Bounds]{.kicker}

::: {.cols .vc}
::: {.col}
$$P(X \ge t) \le \frac{\mathbb{E}[X]}{t} \quad \text{for } X \ge 0,\ t > 0$$

- **一行证明：** 由于 $X \ge t\,\mathbf{1}_{X \ge t}$ 对每个结果 $X \ge 0$ 逐点成立，取期望得 $\mathbb{E}[X] \ge t\,P(X \ge t)$。
- **经验法则与谱系：** 任何非负总体中至多 $10\%$ 可以超过其平均的 $10\times$；把 Markov 应用到 $(X-\mu)^2$ 得 Chebyshev，应用到 $e^{\lambda X}$ 得 Chernoff/Hoeffding。
:::

::: {.col .fig}
@fig:ch36-prob-markov-step
:::
:::
:::

::: {.slide title="Chebyshev 不等式与其三原子紧性"}
[Two-Sided Variance Bound]{.kicker}

::: {.cols .vc}
::: {.col}
- **命题（Chebyshev 不等式）：** 对任何方差 $\sigma_X^2 > 0$ 有限的 $X$ 与任何 $\alpha > 0$，
  $$P\bigl(|X - \mu_X| \ge \alpha\sigma_X\bigr) \le \frac{1}{\alpha^2}$$
- **证明：** 把 Markov 不等式应用到非负变量 $Z = (X - \mu_X)^2$（均值为 $\sigma_X^2$），阈值取 $t = \alpha^2\sigma_X^2$。
- **为什么 $1/\alpha^2$ 无法改进：** 位于 $a - 2, a, a + 2$、概率为 $q, 1-2q, q$ 的三原子分布有 $\sigma_X = 2\sqrt{2q}$。取 $q = \frac{1}{2\alpha^2}$ 把外侧原子恰放在 $\alpha\sigma_X = 2$ 处，取到等号 $P(|X - a| \ge \alpha\sigma_X) = 2q = 1/\alpha^2$。
:::

::: {.col .fig}
@fig:mdl-prob-chebyshev
:::
:::
:::

::: {.slide title="最坏情形 vs. 典型尾部"}
[Chebyshev vs. Smooth Distributions]{.kicker}

Chebyshev 不等式必须覆盖把全部尾部质量恰好堆在阈值 $\pm \alpha\sigma$ 处的最坏情形分布。光滑分布要稀薄得多：

| 离均值的距离 $|X - \mu|$ | Chebyshev 上界（$1/\alpha^2$） | 飞镖距离 $R$（$p(r)=2r$） | 高斯 $\mathcal{N}(\mu, \sigma^2)$ |
| :--- | ---: | ---: | ---: |
| $\ge 2\sigma$（$\alpha = 2$） | $25.0\%$ | $3.8\%$（$R \le 0.195$） | $4.55\%$ |
| $\ge 3\sigma$（$\alpha = 3$） | $11.1\%$ | $0.0\%$（在 $[0,1]$ 外） | $0.27\%$ |
| $\ge 5\sigma$（$\alpha = 5$） | $4.0\%$ | $0.0\%$ | $5.7 \times 10^{-5}\%$ |
| $\ge 10\sigma$（$\alpha = 10$） | $1.0\%$ | $0.0\%$ | $1.5 \times 10^{-21}\%$ |

::: {.d2l-note}
**分布无关界的价值：** 尽管 $1/\alpha^2$ 对单个高斯很宽松，把它应用到样本平均 $\bar{X}_n$（方差为 $\sigma^2/n$）上，就足以对*任何*方差有限的分布证明弱大数定律。
:::
:::

::: {.slide title="重尾与柯西分布"}
[When Moments Fail to Exist]{.kicker}

::: {.cols .vc}
::: {.col}
$$p(x) = \frac{1}{\pi(1 + x^2)}, \qquad x \in \mathbb{R}$$

- **二阶矩为无穷（$\mathbb{E}[X^2] = \infty$）：** 由于尾部如 $1/(\pi x^2)$ 般代数式衰减，$\int_{-L}^L x^2 p(x)\,dx = \frac{2}{\pi}(L - \arctan L) \to \infty$。
- **均值无定义（$\mathbb{E}[|X|] = \infty$）：** 由于 $\int_{-L}^L |x|\,p(x)\,dx = \frac{1}{\pi}\log(1+L^2) \to \infty$，不对称的极限 $[-L, 2L]$ 使 $\int x\,p(x)\,dx \to \frac{\log 2}{\pi} \approx 0.221$。
:::

::: {.col .fig}
@fig:ch36-prob-cauchy-tail
:::
:::
:::

::: {.slide title="取平均失效时：高斯 vs. 柯西抽样"}
[Breakdown of the Law of Large Numbers]{.kicker}

::: {.cols .vc}
::: {.col}
- **灾难性跳跃：** 当 $n$ 增到 $10^5$，高斯滚动均值以 $1/\sqrt{n}$ 的速率平滑趋近 $0$，而柯西滚动均值在每次极端尾部抽样到来时都会突然出现 $O(1)$ 的跳跃。
- **柯西平均的尺度不变性：** $n$ 个独立标准柯西抽样的平均与单个柯西抽样*同分布*（$P(|\bar{X}_{1000}| > 1) = 0.50$，与 $P(|X_1| > 1) = 0.50$ 相同）。
- **对深度学习的影响：** 当小批量 SGD 梯度噪声呈现重幂律尾部（$P(|X| > t) \sim t^{-\alpha}$，$\alpha < 2$）时，朴素取平均失效，需要梯度裁剪。
:::

::: {.col .fig}
@!random-variables-cauchy-diverges
:::
:::
:::

::: {.slide title="概念自查：密度、分位数与尾部界"}
[Check Your Understanding]{.kicker}

用本节三个基础计算检验你的直觉：

1. **幂律抽样器与截断：** 设 $p(x) = 1/x^2$（$x \ge 1$，其他为 $0$）。它的 CDF $F(x)$、逆变换抽样器 $X = F^{-1}(U)$ 与期望 $\mathbb{E}[X]$ 是什么？
2. **仿射方差与 Chebyshev：** 若 $\mathrm{Var}(X) = 2$，$\mathrm{Var}(3X - 7)$ 是多少？对任何 $\sigma_X > 0$ 的随机变量，$|X - \mu_X| \ge 4\sigma_X$ 的概率最大可能是多少？
3. **He 初始化与整流高斯：** 对 ReLU 输出 $Y = \max(0, X)$（$X \sim \mathcal{N}(0, 1)$），用对称性（$X^2 = Y^2 + \min(0, X)^2$）求 $\mathbb{E}[Y^2]$。为什么 He 初始化把权重方差乘以 $2$？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 对 $x \ge 1$，$F(x) = \int_1^x t^{-2}\,dt = 1 - 1/x$。解 $1 - 1/x = U$ 得抽样器 **$X = 1/(1 - U)$**（中位数 $= 2$）。其均值 $\int_1^\infty x(1/x^2)\,dx = [\log x]_1^\infty = \boldsymbol{\infty}$（在 $c$ 处截断得有限均值 $1 + \log c$）。
2. $\mathrm{Var}(3X - 7) = 3^2 \mathrm{Var}(X) = \mathbf{18}$（平移消失，缩放取平方）。由 Chebyshev，$P(|X - \mu_X| \ge 4\sigma_X) \le 1/4^2 = \mathbf{1/16 = 6.25\%}$。
3. 由于 $\mathbb{E}[X^2] = 1$、$Y^2$ 与 $\min(0, X)^2$ 同分布且 $Y \cdot \min(0, X) = 0$，得 $2\mathbb{E}[Y^2] = 1 \implies \boldsymbol{\mathbb{E}[Y^2] = 1/2}$。He 初始化把权重方差乘以 $2$，以在各层间恢复单位激活二阶矩。
:::
:::

::: {.slide title="小结：随机变量、矩与尾部"}
[Key Takeaways]{.kicker}

| 概念 | 数学定义 / 法则 | 飞镖基准（单位圆盘上的 $R$） | 深度学习中的角色 |
| :--- | :--- | :--- | :--- |
| **概率密度 $p(x)$** | $P(a < X \le b) = \int_a^b p(x)\,dx$，$p \ge 0$，$\int p = 1$ | $p(r) = 2r$ 于 $[0, 1]$（$P(R = r) = 0$） | 连续表示、权重与噪声 |
| **CDF 与导数** | $F(x) = P(X \le x) = \int_{-\infty}^x p(t)\,dt$，$F'(x) = p(x)$ | $F(r) = r^2$，$P(R > 0.5) = 1 - 0.5^2 = 0.75$ | 统一连续、离散与混合（ReLU） |
| **逆变换抽样器** | $X = F^{-1}(U)$，$U \sim \mathrm{Unif}(0, 1)$，CDF 为 $F$ | $R = \sqrt{U}$（中位数 $F^{-1}(0.5) \approx 0.707$） | 采样任意一维分布与校准 |
| **期望与线性性** | $\mathbb{E}[g(X)] = \int g(x)p(x)\,dx$；$\mathbb{E}[X+Y] = \mathbb{E}[X]+\mathbb{E}[Y]$ | $\mathbb{E}[R] = \int_0^1 2r^2\,dr = 2/3 \approx 0.667$ | 无偏经验风险与 SGD 梯度 |
| **方差与仿射缩放** | $\mathrm{Var}(X) = \mathbb{E}[X^2] - \mu^2$；$\mathrm{Var}(cX+d) = c^2\mathrm{Var}(X)$ | $\mathbb{E}[R^2] = 1/2 \implies \mathrm{Var}(R) = 1/18$ | 激活尺度控制与层归一化 |
| **Markov 与 Chebyshev 界** | $P(X \ge t) \le \mathbb{E}[X]/t$；$P(\|X-\mu\| \ge \alpha\sigma) \le 1/\alpha^2$ | 精确 $2\sigma$ 尾部 $3.8\% \le 25\%$ 界 | 分布无关的尾部与收敛保证 |
| **重尾（柯西）** | 代数衰减 $p(x) \sim x^{-(\alpha+1)}$（$\mathbb{E}[\|X\|^k] = \infty, k \ge \alpha$） | 柯西（$\alpha=1$）：无均值/方差，$\bar{X}_n \stackrel{d}{=} X_1$ | 重尾 SGD 噪声下的梯度裁剪 |
:::

