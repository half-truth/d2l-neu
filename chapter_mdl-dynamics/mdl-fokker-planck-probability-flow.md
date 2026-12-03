# Fokker--Planck 方程与概率流
:label:`sec_mdl-fokker-planck-probability-flow`

上一节模拟了 Ornstein--Uhlenbeck 过程，即随机微分方程 $dX=-X\,dt+\sqrt2\,dW$：它把粒子拉向原点，同时用噪声踢它。每次运行得到的路径都不同，任何单条路径都无法预测。然而有些东西在每次运行之间是重复的。把十万个粒子从 $x=2$ 出发，在时刻 $t=0.5$ 看它们的直方图：每一次运行它都是同一条钟形曲线，中心在 $1.21$ 附近，标准差约 $0.80$。路径的随机性被平均掉了，而粒子云的密度在确定性地移动。是哪个方程在移动它？

Adriaan Fokker 和 Max Planck 为受恒定力与随机踢动的粒子写下了这个方程 :cite:`Fokker.1914,Planck.1917`，而 Andrey Kolmogorov 证明了它支配着每一个扩散过程的密度 :cite:`Kolmogorov.1931`。它有两项：漂移项携带密度前进，噪声项把密度抹平。这种抹平也可以写成输运，即一股把概率从密度高处搬向密度低处的流动。从密度的层面看，噪声表现得像一个确定性的速度场。

这对生成模型至关重要。扩散模型通过把一个加噪过程倒着运行来生成数据。没有哪张映射能把一条噪声路径的终点送回它的起点，因为许多起点通向同一个终点。但我们知道整个粒子云的密度是如何变化的，并且可以构造密度朝反方向变化的过程。其一是常微分方程，由噪声换成向外流动得到；它的粒子在每一时刻的直方图都与那个随机过程相同。其二是又一个随机过程，它把噪声变成数据。在这两者中，漂移和噪声的大小都可以由我们选择。唯一不能选的量是：对数密度在每个点、每个时刻增长的方向。

我们在 Ornstein--Uhlenbeck 过程以及一个双峰"数据"密度上检验每一步，对这个密度而言该方向有闭式表达。对真实数据它是未知的，这正是我们留下开放的问题。如果那些推导淡忘了，有三幅图景应当留下：Fokker--Planck 方程
:eqref:`eq_mdl-dyn-fokker-planck`、把它的抹平项变成输运的恒等式
:eqref:`eq_mdl-dyn-diffusion-as-transport`，以及一族逆向过程
:eqref:`eq_mdl-dyn-reverse-family`。熟悉散度定理的读者可以跳过 :numref:`sec_mdl-dyn-vector-calculus`，末尾的似然公式与偏差计算也可以留待第二遍阅读。

```{.python .input #fokker-planck-imports}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #fokker-planck-imports}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #fokker-planck-imports}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #fokker-planck-imports}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 从路径到密度
:label:`sec_mdl-paths-to-densities`

### 路径与边缘分布

本节中的每个 SDE 都是

$$
d\mathbf{X} = \mathbf{f}(\mathbf{X}, t)\,dt + g(t)\,d\mathbf{W},
$$

其中漂移 $\mathbf{f} : \mathbb{R}^d \times [0, T] \to \mathbb{R}^d$，标量噪声幅度 $g(t)$，$d$ 维布朗运动 $\mathbf W$，以及随机初始值 $\mathbf{X}_0 \sim p_0$。在一小步内，粒子移动 $\mathbf f\,dt$，外加每个坐标上方差为 $g^2\,dt$ 的独立高斯踢动。

布朗运动的一次实现产生一条路径 $\mathbf{X}_t$，每次运行都不同。本节的对象改为随机变量 $\mathbf{X}_t$ 的密度 $p_t(\mathbf{x})$，称为**时间边缘分布**（time-marginal）。它对两处随机性来源求平均——$\mathbf{X}_0$ 的抽取与沿途的噪声——而正是这种平均使它成为确定性的。

我们贯穿使用的过程是 :numref:`sec_mdl-ornstein-uhlenbeck` 的 Ornstein--Uhlenbeck（OU）过程，$dX = -\theta X\,dt + g\,dW$。从点 $X_0 = x_0$ 出发，它的边缘分布是高斯核，我们写作

$$
X_t \sim \mathcal{N}\big(\alpha_t x_0,\; \sigma_t^2\big),
\qquad \alpha_t = e^{-\theta t},\quad
\sigma_t^2 = \frac{g^2}{2\theta}\left(1 - e^{-2\theta t}\right).
$$
:eqlabel:`eq_mdl-dyn-ou-marginal`

我们全程取 $\theta = 1$ 和 $g = \sqrt{2}$，于是方差饱和于 $g^2/(2\theta)=1$，平稳律为 $\mathcal{N}(0, 1)$。漂移移动粒子云的中心，噪声把它加宽；Fokker--Planck 方程将把这两种作用变成作用于 $p_t$ 的算子。

### 模拟出的边缘分布

SDE 一节曾把这样的粒子云的矩与核进行比较。这里我们看整个直方图：$100{,}000$ 个粒子从 $x_0 = 2$ 出发，按步长 $\Delta t = 0.002$ 的 Euler--Maruyama 步进（:numref:`sec_mdl-euler-maruyama`），在 $t=0.1$、$0.5$ 和 $2$ 时把粒子云与其精确高斯密度画在一起。

```{.python .input #fokker-planck-cloud-marginals}
theta, g = 1.0, np.sqrt(2.0)            # OU: dX = -theta X dt + g dW

def ou_mean_var(x0, t, theta=theta, g=g):
    """Mean and variance of X_t started at x0: N(alpha_t x0, sigma_t^2)."""
    alpha = np.exp(-theta * t)
    return alpha * x0, g**2 / (2 * theta) * (1 - alpha**2)

rng = np.random.default_rng()
n, dt, snap_at = 100_000, 0.002, {50: 0.1, 250: 0.5, 1000: 2.0}  # step -> t
x, snaps = np.full(n, 2.0), {}          # every particle starts at x0 = 2
for k in range(1, max(snap_at) + 1):    # Euler--Maruyama
    x += -theta * x * dt + g * np.sqrt(dt) * rng.standard_normal(n)
    if k in snap_at:
        snaps[snap_at[k]] = x.copy()

grid = np.linspace(-3.5, 4.5, 400)
d2l.set_figsize((6, 2.5))
for (t, cloud), c in zip(snaps.items(), ('C0', 'C1', 'C2')):
    m, v = ou_mean_var(2.0, t)
    d2l.plt.hist(cloud, bins=80, density=True, alpha=0.35, color=c)
    d2l.plt.plot(grid, np.exp(-(grid - m)**2 / (2 * v)) / np.sqrt(2 * np.pi * v),
                 color=c, label=f't = {t}')
d2l.plt.xlabel('x'); d2l.plt.ylabel('density'); d2l.plt.legend();
```

在三个时刻中的每一个，直方图都落在它的曲线上。由
:eqref:`eq_mdl-dyn-ou-marginal`，这些曲线的均值为 $2e^{-t}$，标准差为
$\sqrt{1-e^{-2t}}$；它们是由公式画出的，而不是拟合粒子云得到的。在 $t = 2$ 时均值仍是 $2e^{-2}\approx0.27$，离开平稳分布 $\mathcal{N}(0, 1)$ 约
四分之一个标准差：忘记初始位置需要时间。这只是次运行，但它匹配的三条曲线不含任何随机性。第二次运行会在每条路径上都不同，却匹配同样的曲线。是时候找出移动它们的方程了。

## Fokker--Planck 方程
:label:`sec_mdl-fokker-planck`

路径无法对时间求导，但 $\mathbf X_t$ 的光滑函数在所有路径上的平均值却可以。要把关于平均值的陈述变成关于密度的陈述，需要把导数从函数转移到密度上，而这需要 $\mathbb R^d$ 中场的三个事实。

### 散度、拉普拉斯算子与分部积分
:label:`sec_mdl-dyn-vector-calculus`

这三者都建立在 :numref:`sec_mdl-multivariable_calculus` 的梯度之上，且每一个都有一个我们还会再用到的物理含义。设 $\mathbf{u} : \mathbb{R}^d \to \mathbb{R}^d$ 是光滑向量场（我们把它想象成流体的速度），$\psi : \mathbb{R}^d \to \mathbb{R}$ 是光滑标量场。

**散度。** 我们想知道单位时间内有多少流体离开一个小盒子。$\mathbf u$ 的**散度**（divergence）是标量场

$$
\nabla \cdot \mathbf{u} = \sum_{i=1}^d \frac{\partial u_i}{\partial x_i}.
$$
:eqlabel:`eq_mdl-dyn-divergence`

它是流体离开 $\mathbf{x}$ 周围一个无穷小盒子的净速率除以盒子体积：在源处为正，在汇处为负。两个平面场展示了它的取值范围。扩张场
$\mathbf u=(x_1,x_2)$ 有 $\nabla\cdot\mathbf u=1+1=2$，于是每个面积为
$A$ 的盒子都以速率 $2A$ 流失流体，无论它在哪里。旋转场
$\mathbf u=(-x_2,x_1)$ 有 $\nabla\cdot\mathbf u=0+0=0$：流体在环流，任何
盒子都不增不减。因此零散度并不意味着零场。:numref:`fig_mdl-dyn-divergence-boxes` 在一个盒子上检验这两个论断。

![散度作为净流出，边长为 $0.5$、中心在 $(0.6,0.4)$ 的盒子。每支绿色箭头是场在一条边中点处的法向分量，流出时指向边外，流入时指向边内。(a) 对 $\mathbf u=(x_1,x_2)$，流体从左边和下边进入，从右边和上边离开；流出超过流入 $2\times$ 面积。(b) 对旋转场 $\mathbf u=(-x_2,x_1)$，从右边和下边流入的量等于从另外两条边流出的量。](../img/mdl-dyn-divergence-boxes.svg)
:label:`fig_mdl-dyn-divergence-boxes`

把许多小盒子的流出量相加，每个内部面都被抵消，剩下穿过外边界的通量。这就是**散度定理**（divergence theorem）：对有界区域 $\Omega$ 与外法向单位向量 $\mathbf{n}$，

$$
\int_\Omega \nabla \cdot \mathbf{u}\; d\mathbf{x} = \oint_{\partial\Omega} \mathbf{u} \cdot \mathbf{n}\; dS.
$$
:eqlabel:`eq_mdl-dyn-divergence-theorem`

区域内散度之和等于穿过边界的净流出。在一维它是微积分基本定理
$\int_a^b u'(x)\,dx = u(b) - u(a)$。我们不加证明地使用该定理；任何多元微积分教材中都有它的证明。

$$
\Delta \psi = \nabla \cdot (\nabla \psi) = \sum_{i=1}^d \frac{\partial^2 \psi}{\partial x_i^2}.
$$
:eqlabel:`eq_mdl-dyn-laplacian`

它把一点处的 $\psi$ 与其在以该点为中心、半径 $r$ 的小球面上的平均作比较：该平均是
$\psi(\mathbf{x}) + \frac{r^2}{2d}\Delta \psi(\mathbf{x}) + O(r^4)$，
练习 :exref:`ex_mdl-fokker-planck-probability-flow-laplacian-averaging`
给出了证明。在一维，取 $\psi(x)=x^2$，"球面"就是两点 $x\pm r$，平均是
$\frac12\big((x-r)^2+(x+r)^2\big)=x^2+r^2$，而
$\frac{r^2}{2}\psi''=r^2$，于是公式成立且无余项（在 $x=1$、
$r=0.3$ 时平均为 $1.09$）。所以 $\Delta \psi > 0$ 意味着 $\psi$ 低于其邻域平均。拉普拉斯为零不等于函数为常数：$\psi=x_1^2-x_2^2$ 有 $\Delta \psi=2-2=0$，且它在每个圆上都等于自己的平均。

**分部积分。** 它是 :numref:`subsec_mdl-integration-by-parts` 中一维规则的
$d$ 维形式，也是把导数从一个因子转移到另一个因子上的工具。若 $\psi$
与 $\mathbf{u}$ 光滑且 $\psi\,\mathbf u$ 在无穷远处衰减得足够快（在本节中，
或因为 $\psi$ 在有界集之外为零，或因为两个因子都有高斯尾部），则

$$
\int \psi\, (\nabla \cdot \mathbf{u})\; d\mathbf{x} = -\int \nabla \psi \cdot \mathbf{u}\; d\mathbf{x}.
$$
:eqlabel:`eq_mdl-dyn-integration-by-parts`

导数从 $\mathbf u$ 移到 $\psi$ 上，符号翻转。

**证明。** 乘积法则给出
$\nabla \cdot (\psi \mathbf{u}) = \nabla \psi \cdot \mathbf{u} + \psi\, \nabla \cdot \mathbf{u}$。
对半径 $R$ 的球两侧积分并令 $R \to \infty$。由散度定理，左边是
$\psi\mathbf{u}$ 穿过半径 $R$ 球面的通量，在衰减假设下趋于零。
$\blacksquare$

应用两次——先取 $\mathbf{u} = \nabla p$，再交换两者角色——它就把整个拉普拉斯算子移过积分号，且两个符号相消：
$\int \psi\, \Delta p = -\int\nabla \psi\cdot\nabla p = \int p\, \Delta \psi$。

### 从 Itô 引理到偏微分方程

现在我们来推导 $p_t$ 的方程。全文我们假设 $\mathbf f$ 关于 $\mathbf x$ 连续可微、关于 $t$ 连续，$g$ 连续，$p_t$ 光滑且为正，且对 $t$ 的导数可以移入积分号下。

想法是通过平均值来观察粒子云。若 $\phi$ 是一个光滑凸起，在一个小盒子内等于 $1$、在稍大的盒子外等于 $0$，则
$\mathbb{E}[\phi(\mathbf{X}_t)]$ 近似于该盒子的概率。知道每个这样的平均如何随时间变化，就确定了密度如何变化。于是取任意光滑的**检验函数**（test function）$\phi : \mathbb{R}^d \to \mathbb{R}$，它在某个有界集之外为零。

Itô 引理（:numref:`sec_mdl-ito-lemma`）是 SDE 路径的链式法则。对
$d\mathbf X=\mathbf f\,dt+\mathbf G\,d\mathbf W$，它在普通链式法则之外加上二阶项
$\tfrac12\sum_{ij}(\mathbf G\mathbf G^\top)_{ij}\,\partial_i\partial_j\phi$，
因为布朗增量的平方 $(dW)^2$ 是 $dt$ 量级而非可忽略。当
$\mathbf{G} = g(t)\, \mathbf I$ 时，该量为 $\tfrac12 g^2$ 乘以 $\phi$ 的拉普拉斯：

$$
d\phi(\mathbf{X}_t) = \left(\nabla\phi \cdot \mathbf{f} + \tfrac12 g^2 \Delta\phi\right) dt + g\, \nabla\phi \cdot d\mathbf{W}.
$$

函数的改变量由一个漂移部分——链式法则加上拉普拉斯修正——和一个噪声部分组成。现在取期望。$g\nabla\phi$ 的 Itô 积分均值为零，因为每个布朗增量都独立于该增量起点的被积函数（:numref:`sec_mdl-ito-integral`）。噪声部分消失：

$$
\frac{d}{dt}\, \mathbb{E}[\phi(\mathbf{X}_t)] = \mathbb{E}\!\left[\nabla\phi \cdot \mathbf{f} + \tfrac12 g^2 \Delta\phi\right].
$$
:eqlabel:`eq_mdl-dyn-expectation-evolution`

$\phi$ 的平均以 Itô 引理给出的速率的平均值变化。两边都是对边缘密度的积分。写出
$\mathbb{E}[\,\cdot\,] = \int (\cdot)\, p_t(\mathbf{x})\, d\mathbf{x}$，
并把 $d/dt$ 移入积分号下，

$$
\int \phi\; \partial_t p_t\; d\mathbf{x} = \int (\nabla\phi \cdot \mathbf{f})\, p_t\; d\mathbf{x} + \tfrac12 g^2 \int (\Delta\phi)\, p_t\; d\mathbf{x}.
$$

右边的导数仍作用在 $\phi$ 上；我们用分部积分
:eqref:`eq_mdl-dyn-integration-by-parts` 把它们移到 $p_t$ 上。因为 $\phi$
在有界集之外为零，不出现边界项，也不需要 $p_t$ 的衰减性。漂移项需要移一次，
取 $\psi=\phi$ 与 $\mathbf u=\mathbf fp_t$；扩散项需要移两次，且其符号相消：

$$
\int (\nabla\phi\cdot\mathbf f)\,p_t\,d\mathbf x=-\int\phi\,\nabla\cdot(\mathbf f\,p_t)\,d\mathbf x,
\qquad
\int(\Delta\phi)\,p_t\,d\mathbf x=\int\phi\,\Delta p_t\,d\mathbf x.
$$

代入两者，得到一个对 $\phi$ 的积分：

$$
\int \phi\, \Big(\partial_t p_t +\nabla \cdot (\mathbf{f}\, p_t) - \tfrac12 g^2 \Delta p_t\Big)\, d\mathbf{x}=0.
$$

这对每个检验函数 $\phi$ 都成立。括号是连续的，而对每个凸起积分都为零的连续函数必为零（放在它取正处的凸起会给出正的积分）。所以括号逐点为零，$p_t$ 满足**Fokker--Planck 方程**，也称*Kolmogorov 前向方程*（Kolmogorov forward equation）：

$$
\partial_t p_t(\mathbf{x}) = -\nabla \cdot \big(\mathbf{f}(\mathbf{x}, t)\, p_t(\mathbf{x})\big) + \tfrac12 g(t)^2\, \Delta p_t(\mathbf{x}).
$$
:eqlabel:`eq_mdl-dyn-fokker-planck`

第一项是漂移的贡献，第二项是噪声的。对矩阵噪声 $\mathbf G\,d\mathbf W$，第二项变为
$\tfrac12\sum_{ij}\partial_i\partial_j(a_{ij}p_t)$，其中
$\mathbf a=\mathbf G\mathbf G^\top$；练习
:exref:`ex_mdl-fokker-planck-probability-flow-state-dependent-noise` 推演了
变化之处。:citet:`Risken.1996` 收集了物理学中该方程的众多变体。

推导只给了一个方向：SDE 的边缘分布满足该方程。后面我们需要逆命题，
即从 $p_0$ 出发的解*就是*边缘分布，为此方程必须只有唯一解。在温和的条件下确实如此，而我们使用的每个漂移都满足这些条件：$g>0$，且漂移关于 $\mathbf x$ 对 $t$ 一致地 Lipschitz，即其在 $\mathbf x$ 上的斜率对所有 $t$ 被同一个常数界定。于是在给定初始律的概率密度中解唯一
（:citet:`Bogachev.Krylov.Rockner.ea.2015` 给出了精确表述）。我们不加证明地使用这一唯一性，并在使用处予以说明。

### 热方程与两项

把漂移关掉。Fokker--Planck 方程此时成为**热方程**（heat equation），

$$
\mathbf{f} = \mathbf{0} : \qquad \partial_t p_t = \tfrac12 g^2\, \Delta p_t.
$$
:eqlabel:`eq_mdl-dyn-heat-equation`

密度在其低于邻域平均的地方上升。在给出任何一般性论断之前，我们先在一点上检验。取 $g=1$、$d=1$ 与
$p_t=\mathcal N(0,t)$，即从 $0$ 出发的布朗运动的律。在
$p=e^{-x^2/(2t)}/\sqrt{2\pi t}$ 下，直接求导给出
$\partial_tp=p\,\big(\tfrac{x^2}{2t^2}-\tfrac1{2t}\big)$ 与
$\partial_{xx}p=p\,\big(\tfrac{x^2}{t^2}-\tfrac1t\big)$。在 $x=0$、$t=1$：
$p=0.399$，$\partial_tp=-0.1995$ 而 $\tfrac12\partial_{xx}p=-0.1995$。峰值下沉的速率正是拉普拉斯预测的速率。

更一般地，当方差按 $v_t=v_0+g^2t$ 增长（常数 $g$），或按
$v_t=v_0+\int_0^tg(\tau)^2\,d\tau$ 增长（$g$ 随时间变化）时，高斯
$\mathcal N(\mathbf m,v_t\mathbf I)$ 满足热方程。这就是布朗运动的
$\textrm{Var}(W_t)=t$ 律。仅噪声一项就是 :numref:`sec_mdl-why-randomness`
的*方差爆炸*（variance-exploding）族，扩散模型以增长的 $g(t)$ 使用它。

现在来读 :eqref:`eq_mdl-dyn-fokker-planck` 的两项。第一项
$-\nabla \cdot (\mathbf{f} p)$ 是*对流*（advection）：当漂移把更多的质量带出小盒子而非带入时，它就移走密度。第二项
$\tfrac12 g^2 \Delta p$ 是*扩散*（diffusion）：密度低于其邻域平均处它抬升密度，高于处它压低密度。它就是 Itô 的
$(dW)^2 = dt$ 修正，在密度层面上的表现。

### OU 方程的高斯解

对 OU 过程我们知道闭式答案，这使我们能在整整一族解上检验方程。取一维
$f(x) = -\theta x$，:eqref:`eq_mdl-dyn-fokker-planck` 读作

$$
\partial_t p = \theta\, \partial_x (x\, p) + \tfrac12 g^2\, \partial_{xx} p.
$$

偏微分方程的未知量是一个整函数，很难徒手求得。这里我们运气不错。结果发现，对高斯而言，方程坍缩为两个常微分方程，一个关于均值，一个关于方差。

**命题（OU 方程的高斯解）。** *设
$p(x, t) = \mathcal{N}(x; m(t), v(t))$ 是均值为可微的 $m(t)$、方差为
$v(t) > 0$ 的高斯密度。则 $p$ 满足 OU 的 Fokker--Planck 方程当且仅当*

$$
\dot{m} = -\theta m, \qquad \dot{v} = g^2 - 2\theta v.
$$
:eqlabel:`eq_mdl-dyn-moment-odes`

**证明。** 对高斯，$\partial_x p = -\frac{x - m}{v}\, p$。直接求导把 PDE
的每一边都变成 $p$ 乘以关于 $(x - m)$ 的二次多项式：

$$
\partial_t p = p \left[\frac{\dot m}{v}(x - m) + \frac{\dot v}{2v^2}\big((x - m)^2 - v\big)\right],
$$

而在漂移项中写 $x = (x - m) + m$，则

$$
\theta\, \partial_x(x p) + \tfrac{g^2}{2} \partial_{xx} p = p \left[-\frac{\theta m}{v}(x - m) + \Big(\frac{g^2}{2v^2} - \frac{\theta}{v}\Big)\big((x - m)^2 - v\big)\right].
$$

函数 $1, (x - m), (x - m)^2$ 线性无关，所以两边对所有 $x$ 一致当且仅当系数匹配：线性项给出
$\dot{m} = -\theta m$，二次项给出 $\dot{v} = g^2 - 2\theta v$（常数项重复了后者）。$\blacksquare$

均值衰减，方差朝 $g^2/(2\theta)$ 弛豫。从 $m(0)=m_0$、$v(0)=v_0$ 解这两个 ODE 得

$$
m(t)=m_0e^{-\theta t},\qquad v(t)=v_0e^{-2\theta t}+\frac{g^2}{2\theta}\big(1-e^{-2\theta t}\big).
$$

对点状初始位置 $v_0=0$，这正是每个 $t>0$ 处的核
:eqref:`eq_mdl-dyn-ou-marginal`，于是
:numref:`sec_mdl-ornstein-uhlenbeck` 的转移密度满足 Fokker--Planck 方程。

不动点 $\dot m = \dot v = 0$ 是 $m = 0$、$v = g^2/(2\theta)$：平稳高斯就是
PDE 的稳态 $\partial_t p = 0$（练习
:exref:`ex_mdl-fokker-planck-probability-flow-stationary-density`
在不假设高斯形式的情况下推导了它）。令 $\theta = 0$ 则恢复热方程的
$\dot v = g^2$。

这份运气有其原因，也有其限度。漂移是线性的，所以高斯保持高斯，其前两矩构成封闭系统。对同一练习中的双井漂移 $f(x)=x-x^3$，
$\mathbb{E}[X^2]$ 的方程含有 $\mathbb{E}[X^4]$，$\mathbb{E}[X^4]$ 的方程含有
$\mathbb{E}[X^6]$，链条永不闭合。

### 线性与混合

真实数据也不是高斯的，所以我们需要一个结构更丰富、但仍有闭式表达的密度。线性漂移下，高斯混合就是这样的密度。我们贯穿使用的"数据"密度是

$$
p_0=\tfrac12\,\mathcal N(-2,\,0.25)+\tfrac12\,\mathcal N(2,\,0.25),
$$

两个相距很远的模态，标准差 $0.5$。从 $p_0$ 抽取一个点：先选一个分量
$\mathcal N(\mu_k,v_k)$，再从中选一点。由核
:eqref:`eq_mdl-dyn-ou-marginal`，$X_t$ 等于 $\alpha_tX_0$ 加上独立的
$\mathcal N(0,\sigma_t^2)$ 变量。给定分量，它是两个独立高斯之和，均值为
$\alpha_t\mu_k$，方差为 $\alpha_t^2v_k+\sigma_t^2$；对分量求平均即得边缘分布：演化后分量的混合。取 $\theta=1$、$g=\sqrt2$，它是
$\mathcal N\big(\pm2e^{-t},\,1-0.75\,e^{-2t}\big)$ 的混合，在每时每刻都有闭式表达。

同一事实也可以从 Fokker--Planck 方程读出：它对 $p$ 是线性的。因此解的混合
$w_1p^{(1)}_t+w_2p^{(2)}_t$ 仍是解，而由
:eqref:`eq_mdl-dyn-fokker-planck` 之后陈述的唯一性，它正是混合初始位置的边缘分布。在 OU 下每个高斯分量各自遵循矩 ODE
:eqref:`eq_mdl-dyn-moment-odes`。

从这里开始的每个实验都使用这一边缘分布，所以我们把它连同其 CDF 与采样器定义一次。参数都是显式参数，练习因此可以修改它们。

```{.python .input #fokker-planck-mixture-setup}
ws, mus, v0s = np.array([0.5, 0.5]), np.array([-2.0, 2.0]), np.array([0.25, 0.25])
erf = np.vectorize(math.erf)            # the error function, on arrays

def mixture_params(t, mus=mus, v0s=v0s, theta=theta, g=g):
    """Means and variances of the OU-evolved components (moment ODEs)."""
    alpha = np.exp(-theta * t)
    return alpha * mus, alpha**2 * v0s + g**2 / (2 * theta) * (1 - alpha**2)

def gauss(x, m, v):
    return np.exp(-(x - m)**2 / (2 * v)) / np.sqrt(2 * np.pi * v)

def p_t(x, t, ws=ws, mus=mus, v0s=v0s):
    """Exact marginal density of the mixture at time t."""
    m, v = mixture_params(t, mus, v0s)
    return sum(w * gauss(x, mk, vk) for w, mk, vk in zip(ws, m, v))

def mixture_cdf(x, t, ws=ws, mus=mus, v0s=v0s):
    m, v = mixture_params(t, mus, v0s)
    return sum(w * 0.5 * (1 + erf((x - mk) / np.sqrt(2 * vk)))
               for w, mk, vk in zip(ws, m, v))

def sample_p0(n, rng, ws=ws, mus=mus, v0s=v0s):
    k = rng.choice(len(ws), size=n, p=ws)   # component of each draw
    return mus[k] + np.sqrt(v0s[k]) * rng.standard_normal(n)
```

有了闭式的代码，我们可以直接把它代入 PDE。两边在 $t=0.25$、$1$ 和 $3$
的网格上求值，$\partial_t$ 用时间上的中心差分，$x$ 方向的导数用
`np.gradient`。有限差分即便对精确解也会留下残差，所以这个单元用两套网格，
第二套精细一倍：这些二阶模板的截断误差必须下降为四分之一。

```{.python .input #fokker-planck-ou-residual}
def fp_residual(t, points, eps=1e-5):
    """Largest Fokker--Planck residual on a grid of `points`, and max|dp/dt|."""
    xs = np.linspace(-5.0, 5.0, points)
    dx = xs[1] - xs[0]
    dpdt = (p_t(xs, t + eps) - p_t(xs, t - eps)) / (2 * eps)
    p = p_t(xs, t)
    rhs = (np.gradient(theta * xs * p, dx)                 # -d/dx(f p)
           + 0.5 * g**2 * np.gradient(np.gradient(p, dx), dx))
    res = (dpdt - rhs)[5:-5]            # trim the one-sided edge stencils
    return np.abs(res).max(), np.abs(dpdt).max()

for t in (0.25, 1.0, 3.0):
    (r1, dpdt), (r2, _) = fp_residual(t, 4001), fp_residual(t, 8001)
    print(f't={t}: max|dp/dt| = {dpdt:.1e}; max|residual| at 4001, 8001 points: '
          f'{r1:.1e}, {r2:.1e} (ratio {r1 / r2:.1f})')
```

在每个时刻，残差都比 $\partial_tp$ 低三到五个数量级（$t=0.25$ 时是
$4\times10^{-6}$ 对 $0.44$；$t=3$ 时密度几乎不动，是 $10^{-6}$ 对
$3\times10^{-3}$），且在所有三个时刻，更细的网格都把残差除以四。剩下的就是截断误差。上述论证并不需要这个计算；这个单元防范的是后续所有实验所依赖的代码中的疏漏。

## Score 函数
:label:`sec_mdl-score-function`

Fokker--Planck 方程的抹平项将证明是伪装起来的输运，而该输运的速度由一个场构成——$\log p_t$ 的梯度。恒等式
$\nabla p=p\,\nabla\log p$ 把它放进了拉普拉斯算子之内
（:numref:`sec_mdl-continuity-equation`）。此后的每个构造都需要这个场，所以我们先看它，以混合分布为主要例子。

### 定义与几何

问题是：从一点 $\mathbf x$ 出发，哪个方向最快地通向更概然的点。密度 $p_t$ 的
**score** 回答了它：

$$
\mathbf{s}_t(\mathbf{x}) = \nabla_{\mathbf{x}} \log p_t(\mathbf{x}).
$$
:eqlabel:`eq_mdl-dyn-score-def`

score 是数据空间上的一个向量场，指向对数密度的上坡方向。梯度是关于输入
$\mathbf{x}$ 的，而不是关于模型参数的；:numref:`sec_mdl-fisher-divergence`
引入了这个数据 score，并与极大似然的参数 score 作了对比。

$\mathbf s_t$ 的长度是 $\log p_t$ 增长的速率，$\|\nabla p_t\|/p_t$。因此在密度虽小却在变化的地方——尾部以及模态之间的谷底——它很大，而不是在密度大的地方。score 在 $p_t$ 的临界点处为零：极大、极小与鞍点，其导数可以区分它们。

先看高斯。对
$p(\mathbf{x}) = \mathcal{N}(\mathbf{x}; \boldsymbol{\mu}, v\mathbf I)$，
对数密度是 $-\|\mathbf{x} - \boldsymbol{\mu}\|^2 / (2v) + \textrm{const}$，于是

$$
\nabla \log p(\mathbf{x}) = -\frac{\mathbf{x} - \boldsymbol{\mu}}{v}.
$$
:eqlabel:`eq_mdl-dyn-gaussian-score`

这就是 :numref:`sec_mdl-fisher-divergence` 的线性弹簧：它拉向均值，方差越小刚度越大。取 $\mu=0$、$v=0.25$ 与 $x=1$，它为 $-4$，是单位方差下拉力的四倍。对一般协方差，弹簧是
$-\boldsymbol\Sigma^{-1}(\mathbf{x} - \boldsymbol{\mu})$。
:numref:`fig_mdl-dyn-score-field` 展示了二维双峰密度的 score 场。

![双分量高斯混合的 score $\mathbf{s}(\mathbf{x})=\nabla\log p(\mathbf{x})$，画在密度等值线之上。箭头指向上坡方向，并在临界点处消失；橙色点标记两个模态，它们之间的对称点也是另一个零点，但曲率不同。箭头具有真实长度 $\|\nabla p\|/p$，在远尾部截断于 $4$——那里它无界增长；在模态与鞍点附近它们很短。](../img/mdl-dyn-score-field.svg)
:label:`fig_mdl-dyn-score-field`

### 高斯混合的 Score

我们的数据密度是混合分布，所以需要一个可计算、可解读的 score 形式。对
$p(x) = \sum_k w_k\, N_k(x)$，权重为 $w_k$，分量为
$N_k(x)=\mathcal{N}(x; \mu_k, v_k)$，直接对 $\log p$ 求导：

$$
\nabla \log p(x) = \frac{\sum_k w_k \nabla N_k(x)}{\sum_j w_j N_j(x)} = \sum_k r_k(x) \left(-\frac{x - \mu_k}{v_k}\right), \qquad r_k(x) = \frac{w_k N_k(x)}{\sum_j w_j N_j(x)}.
$$
:eqlabel:`eq_mdl-dyn-mixture-score`

混合分布的 score 是各分量弹簧的加权平均。权重
$r_k(x)$ 是分量 $k$ 的*责任*（responsibility），即处于 $x$ 的点来自它的后验概率，如
:numref:`sec_mdl-fisher-divergence` 所述。对权重相等、均值 $\pm\mu$、共同方差
$v_0$ 的两个分量，责任化简为 $x$ 的 logistic 函数，score 具有闭式

$$
s_0(x) = \frac{\mu \tanh\!\left(\mu x / v_0\right) - x}{v_0}.
$$
:eqlabel:`eq_mdl-dyn-tanh-score`

在每个模态附近 $\tanh \to \pm 1$，score 就是局部弹簧
$-(x \mp \mu)/v_0$。对贯穿使用的混合 $\mu=2$、$v_0=0.25$，它是
$s_0(x)=8\tanh(8x)-4x$。在 $x = 0$ 处 score 为零，这是第三个临界点，且它从零开始以斜率

$$
s_0'(0)=\frac{\mu^2-v_0}{v_0^2}=60.
$$

增长。正的斜率意味着 $x=0$ 是密度的一个极小点，是上坡流
$\dot x=s_0(x)$ 的排斥子。混合分布恰在 $\mu^2>v_0$ 时有两个模态；当
$\mu^2\le v_0$ 时它们合并为一个（练习
:exref:`ex_mdl-fokker-planck-probability-flow-mode-merging`）。

在代码中我们使用一般公式 :eqref:`eq_mdl-dyn-mixture-score`，责任用一个数值稳定的 softmax 计算，因为后面的实验需要 $p_t$ 在每个时刻的 score。tanh 形式、零点位置与斜率 $60$ 则充当实现的检验。

```{.python .input #fokker-planck-mixture-score}
def score_t(x, t, ws=ws, mus=mus, v0s=v0s):
    """Exact score of p_t: responsibility-weighted component springs."""
    m, v = mixture_params(t, mus, v0s)
    logw = np.stack([np.log(w) - 0.5 * np.log(2 * np.pi * vk)
                     - (x - mk)**2 / (2 * vk) for w, mk, vk in zip(ws, m, v)])
    r = np.exp(logw - logw.max(axis=0))
    r /= r.sum(axis=0)                  # responsibilities, a stable softmax
    return sum(rk * -(x - mk) / vk for rk, mk, vk in zip(r, m, v))

gs = np.linspace(-3.5, 3.5, 1400)
mu, v0 = mus[1], v0s[1]
s = score_t(gs, 0.0)
s_tanh = (mu * np.tanh(mu * gs / v0) - gs) / v0
print(f'max|responsibility form - tanh form| = {np.abs(s - s_tanh).max():.1e}')
mid = (gs[:-1] + gs[1:]) / 2
print('score changes sign near', np.round(mid[s[:-1] * s[1:] < 0], 2) + 0.0)
delta = 1e-5                            # centered difference at x = 0
print(f'slope at 0: {(score_t(delta, 0.0) - score_t(-delta, 0.0)) / (2 * delta):.2f}, '
      f'formula (mu^2 - v0) / v0^2 = {(mu**2 - v0) / v0**2:.2f}')
dens = p_t(gs, 0.0)
d2l.plot(gs, [s, dens * np.abs(s).max() / dens.max()], 'x', '',
         legend=['score s(x)', 'density (rescaled)'], figsize=(5.5, 3))
```

检验全部通过：两个公式在机器精度上一致，零点与斜率也在我们计算的位置。图补充的是 score 在哪里大：在模态之间的谷底——那里密度几乎为零，但它的对数朝任一模态陡峭攀升——以及在尾部。

## 连续性方程与概率流 ODE
:label:`sec_mdl-continuity-equation`

Fokker--Planck 方程描述的是随机运动的粒子。支配确定性运动粒子的定律是什么？结果发现，一旦把噪声写成一个速度场，两条定律就重合了。

### 概率的守恒

暂时忘掉噪声。设每个粒子都沿一个速度场运动，$\dot{\mathbf{x}} = \mathbf{u}(\mathbf{x}, t)$。它们的密度 $q_t$ 服从什么 PDE？概率既不产生也不消灭，所以固定区域 $\Omega$ 内的质量只能通过流过边界而改变。粒子穿过一小片边界的速率是密度乘以速度。我们把这一通量密度称为**概率流**（probability current）$\mathbf j=q\,\mathbf u$：在每一点，它给出单位面积内概率穿过置于该处曲面的速率。区域的质量平衡是

$$
\frac{d}{dt} \int_\Omega q_t\; d\mathbf{x} = -\oint_{\partial\Omega} \mathbf j \cdot \mathbf{n}\; dS = -\int_\Omega \nabla \cdot (q_t \mathbf{u})\; d\mathbf{x},
$$
:eqlabel:`eq_mdl-dyn-mass-balance`

其中散度定理 :eqref:`eq_mdl-dyn-divergence-theorem` 把边界通量变成了体积分。区域内的质量以负的净流出速率变化。由于 $\Omega$ 任意，被积函数逐点一致，这给出**连续性方程**（continuity equation）：

$$
\partial_t q_t + \nabla \cdot (q_t\, \mathbf{u}) = 0.
$$
:eqlabel:`eq_mdl-dyn-continuity`

一点处的密度以该处流的散度的速率下降。在一维，平衡写作
$\partial_t \int_a^b q\,dx = j(a) - j(b)$：在 $a$ 流入的减去在 $b$ 流出的。
:numref:`fig_mdl-dyn-fokker-planck-flux` 把它画了出来。

![连续性方程作为通量平衡。此处速度是常值漂移 $f$，密度写作 $p$：密度 $p(x)$（蓝）被 $f$ 携带，给出概率流 $j(x)=f\,p(x)$。在凸起右翼从 $a$ 到 $b$ 的窗口上，其内质量（橙）以 $j(a)-j(b)$ 的速率增长，即净流入：在 $a$ 进入的流多于在 $b$ 离开的，因为 $a$ 处密度更高。](../img/mdl-dyn-fokker-planck-flux.svg)
:label:`fig_mdl-dyn-fokker-planck-flux`

这个平衡也说明了区域边缘发生的事。在整个 $\mathbb R^d$ 上，我们假设流在无穷远处衰减。对 Fokker--Planck 方程，这意味着 $\mathbf fp_t$ 与
$\nabla p_t$ 衰减，即使 OU 漂移线性增长，高斯尾部也保证了这一点。把
:eqref:`eq_mdl-dyn-continuity` 在 $\mathbb{R}^d$ 上积分得
$\frac{d}{dt}\int q_t = 0$：总概率守恒。在有界区域上，*反射*边界要求
$\mathbf j\cdot\mathbf n=0$，质量同样守恒；而*吸收*边界要求 $q=0$，质量可以离开。

两个小例子展示了方程在一维的作用。对平移 $u=c$，方程是
$\partial_tq+c\,\partial_xq=0$，解为 $q_t(x)=q_0(x-ct)$：轮廓平移而不变形。对收缩 $u=-x$，每个粒子按 $x(t)=x(0)e^{-t}$ 运动，粒子云以因子
$e^{-t}$ 收缩，由于每段区间内的质量保持不变，沿每条轨迹携带的密度以
$e^{t}$ 上升。

收缩提示了一个运动粒子所见密度的一般规则。用乘积法则展开散度，

$$
\nabla\cdot(q\,\mathbf u)=\mathbf u\cdot\nabla q+q\,\nabla\cdot\mathbf u,
$$

连续性方程变为 $\partial_tq+\mathbf u\cdot\nabla q=-q\,\nabla\cdot\mathbf u$。左边按链式法则正是 $q$ 沿 $\dot{\mathbf x}=\mathbf u$ 的轨迹
$\mathbf x(t)$ 的变化率。除以 $q$，

$$
\frac{d}{dt}\log q_t(\mathbf{x}(t)) = -\nabla \cdot \mathbf{u}(\mathbf{x}(t), t).
$$
:eqlabel:`eq_mdl-dyn-log-density-rule`

沿一条轨迹，对数密度以局部扩张的速率下降。对收缩，$\nabla\cdot u=-1$，对数密度以速率 $1$ 上升，与上面的计算一致。$\dot{\mathbf x}=\mathbf u$ 的轨迹称为连续性方程的**特征线**（characteristics）。这条规则就是
:numref:`sec_mdl-continuous-normalizing-flows` 的瞬时变量替换，并在那里沿轨迹给出了证明。

### 扩散即输运

Fokker--Planck 方程 :eqref:`eq_mdl-dyn-fokker-planck` 还不是连续性方程：在输运项 $-\nabla \cdot (\mathbf{f} p)$ 之旁有一个拉普拉斯算子。链式法则把拉普拉斯变成一个输运项。这是一行计算，却是本节影响最深远的一行。在 $p > 0$ 的每处，

$$
\nabla p = p\, \nabla \log p,
$$
:eqlabel:`eq_mdl-dyn-grad-log`

这就是倒着写的 $\log p$ 的导数，因此

$$
\tfrac12 g^2\, \Delta p = \tfrac12 g^2\, \nabla \cdot (\nabla p) = \nabla \cdot \big(p \cdot \tfrac12 g^2 \nabla \log p\big).
$$
:eqlabel:`eq_mdl-dyn-diffusion-as-transport`

扩散项是一个流的散度，即密度乘以 $+\tfrac12 g^2\nabla\log p$。把它移到连续性方程的左侧时以负号出现，成为速度 $-\tfrac12 g^2\nabla\log p$。

**命题（Fokker--Planck 是一个连续性方程）。** *在 $p_t > 0$ 的每处，
Fokker--Planck 方程 :eqref:`eq_mdl-dyn-fokker-planck` 等价于*

$$
\partial_t p_t + \nabla \cdot (p_t\, \mathbf{u}_t) = 0, \qquad \mathbf{u}_t(\mathbf{x}) = \mathbf{f}(\mathbf{x}, t) - \tfrac12 g(t)^2\, \nabla \log p_t(\mathbf{x}).
$$
:eqlabel:`eq_mdl-dyn-pf-velocity`

**证明。** 把 :eqref:`eq_mdl-dyn-diffusion-as-transport` 代入
:eqref:`eq_mdl-dyn-fokker-planck` 并合并两个散度：

$$
\begin{aligned}
\partial_t p
&= -\nabla \cdot (\mathbf{f} p) + \nabla \cdot \big(p \cdot \tfrac12 g^2 \nabla \log p\big) \\
&= -\nabla \cdot \big(p\, [\mathbf{f} - \tfrac12 g^2 \nabla \log p]\big). \qquad \blacksquare
\end{aligned}
$$

在密度的层面上，SDE 移动概率，就好像每个粒子都沿着速度 $\mathbf u_t$ 运动：漂移加上沿对数密度梯度下坡的推力。相应的流为

$$
\mathbf j=\mathbf f\,p_t-\tfrac12g^2\,\nabla p_t=p_t\,\mathbf u_t.
$$
:eqlabel:`eq_mdl-dyn-probability-current`

热方程展示了这个速度的样子。取一维 $\mathbf f=0$、$p_t=\mathcal N(0,v_t)$
且 $v_t=v_0+g^2t$。score 是 $-x/v_t$，于是

$$
u_t(x)=-\tfrac12g^2\Big(-\frac{x}{v_t}\Big)=\frac{g^2}{2v_t}\,x.
$$

速度指向远离中心的方向，与到中心的距离成正比，并随密度加宽而减弱。ODE
$\dot x=g^2x/(2v_t)$ 可分离变量：$\frac{d}{dt}\log x=\frac{g^2}{2v_t}=\frac12\frac{d}{dt}\log v_t$，于是

$$
x(t)=x(0)\sqrt{v_t/v_0}.
$$
:eqlabel:`eq_mdl-dyn-heat-pf-solution`

每个粒子都被同一因子拉伸，而被 $\sqrt{v_t/v_0}$ 拉伸的高斯方差恰为
$v_t$，正是布朗运动产生的方差。取 $v_0=g=1$ 与 $t=3$，每个粒子到中心的距离翻倍。而一颗从 $x=1$ 出发的布朗粒子却落在 $1$ 加一个标准差
$\sqrt3\approx1.73$ 的抽样上。两个过程在每个时刻的直方图上一致，但移动单个粒子的方式不同（:numref:`fig_mdl-dyn-diffusion-outward-flow`）。

![热方程 $\partial_tp=\frac12\partial_{xx}p$ 从 $p_0=\mathcal N(0,1)$ 出发作为流求解。(a) $t=0$ 与 $t=3$ 时的密度，速度 $u_0(x)=x/2$ 画为轴上的箭头：指向外且与距离成正比。$x=1$ 处的粒子到 $t=3$ 移动到 $x=2$，其携带的密度减半。(b) 流轨迹 $x(0)\sqrt{1+t}$，光滑且互不相交，与之对照的是从 $x=1$ 出发的三条布朗路径及其一倍标准差包络 $1\pm\sqrt t$。](../img/mdl-dyn-diffusion-outward-flow.svg)
:label:`fig_mdl-dyn-diffusion-outward-flow`

这一构造有其限度。当 $v_0\to0$，小时刻的速度是 $g^2x/(2g^2t)=x/(2t)$，
在 $t\to0$ 时无界。确定性流要把一个点质量摊成高斯，只能通过一个在起点处爆炸的场，因为 Lipschitz 流把一个点映到一个点。

下一个单元运行这个例子。从 $\mathcal N(0,1)$ 的 $20{,}000$ 个点的一次抽样出发，它在 $t=3$ 构造一个布朗粒子云（加入独立的 $\mathcal N(0,3)$ 增量），并用 Heun 方法（:numref:`sec_mdl-euler-runge-kutta`）积分
$\dot x=x/(2(1+t))$ 构造一个流粒子云。它打印两个标准差，以及流粒子云与起始样本加倍后相差多远。

```{.python .input #fokker-planck-diffusion-identity}
def heat_velocity(x, t, v0=1.0, g=1.0):  # u_t = -(1/2) g^2 score = g^2 x / (2 v_t)
    return g**2 * x / (2 * (v0 + g**2 * t))

n, T, steps = 20_000, 3.0, 600
dt = T / steps
z = rng.standard_normal(n)              # p_0 = N(0, 1)
x_bm = z + np.sqrt(T) * rng.standard_normal(n)   # Brownian motion to time T
x_ode = z.copy()
for k in range(steps):                  # Heun steps for the probability flow
    k1 = heat_velocity(x_ode, k * dt)
    k2 = heat_velocity(x_ode + dt * k1, (k + 1) * dt)
    x_ode += 0.5 * dt * (k1 + k2)
print(f'std at t={T}: Brownian {x_bm.std():.3f}, flow {x_ode.std():.3f}, '
      f'exact {np.sqrt(1 + T):.3f}')
print(f'max|x_ode - 2 z| = {np.abs(x_ode - 2 * z).max():.1e}')
```

两团粒子云的标准差都在 $2.00$，抽样误差约 $0.01$ 量级，且流映射在
$10^{-5}$ 以下的 Heun 误差内等于 $x\mapsto2x$。随机踢动与确定性拉伸给出了同一个直方图。

### 概率流 ODE
:label:`sec_mdl-probability-flow-ode`

热方程只是一个例子。上面的命题说，同样的构造对我们形式的每个 SDE 都成立：跟随速度 $\mathbf u_t$ 得到一个 ODE，

$$
\frac{d\mathbf{x}}{dt} = \mathbf{u}_t(\mathbf{x}) = \mathbf{f}(\mathbf{x}, t) - \tfrac12 g(t)^2\, \nabla \log p_t(\mathbf{x}),
$$
:eqlabel:`eq_mdl-dyn-pf-ode`

即**概率流 ODE**（probability-flow ODE） :cite:`song2021score`。下一个命题是生成模型从本节带回的两大结果中的第一个。

**命题（确定性孪生）。** *设 $p_t$ 是 $d\mathbf{X} = \mathbf{f}\,dt + g\,d\mathbf{W}$、$\mathbf{X}_0 \sim p_0$ 的边缘密度，设其光滑且为正，从而满足
Fokker--Planck 方程。再设 $\mathbf u_t$ 关于 $t$ 连续，关于 $\mathbf x$ 连续可微，且关于 $\mathbf x$ Lipschitz，常数与 $t$ 无关。令
$\mathbf{x}(t)$ 从 $\mathbf{x}(0) \sim p_0$ 出发求解
:eqref:`eq_mdl-dyn-pf-ode`。则对每个 $t$ 都有 $\mathbf{x}(t) \sim p_t$：ODE 与 SDE 共享全部时间边缘分布。*

**证明。** 由 :numref:`sec_mdl-ode-existence-uniqueness` 的存在唯一性定理，一个 Lipschitz 常数与 $t$ 无关的场经过每一点恰有一条轨迹，可前可后，故其 $t$ 时刻映射是 $\mathbb R^d$ 上的双射。令 $q_t$ 为 ODE 状态的密度。这里没有循环论证：场
$\mathbf{u}_t$ 由 $p$ 而非 $q$ 构造，所以它是一个已知的速度，$q_t$ 满足连续性方程
$\partial_t q + \nabla \cdot (q \mathbf{u}_t)=0$。由上一个命题，$p_t$
满足同一个方程，且两者都从 $q_0 = p_0$ 出发。对数密度规则
:eqref:`eq_mdl-dyn-log-density-rule` 的推导只用了这个 PDE，所以沿每条特征线
$\log q_t$ 与 $\log p_t$ 以相同的速率 $-\nabla\cdot\mathbf u_t$ 变化，而它们起初相等。由于特征线到达每一点，处处 $q_t = p_t$。$\blacksquare$

Lipschitz 假设对 OU 漂移以及高斯或分量方差为正的高斯混合的 score 成立，其斜率在
$t\in[0,T]$ 上有界。

边缘分布一致；路径并不一致。SDE 路径是锯齿状的，且会与其他路径相交。ODE
轨迹是光滑的，且由唯一性，两条轨迹从不同时到达同一点
（:numref:`fig_mdl-dyn-diffusion-outward-flow` 的图 (b)）。

ODE 还给出一个似然。把对数密度规则
:eqref:`eq_mdl-dyn-log-density-rule` 取 $q_t=p_t$ 沿轨迹从 $0$ 积分到 $T$ 得

$$
\log p_0(\mathbf{x}(0)) = \log p_T(\mathbf{x}(T)) + \int_0^T \nabla \cdot \mathbf{u}_t(\mathbf{x}(t))\; dt.
$$
:eqlabel:`eq_mdl-dyn-pf-likelihood`

一个数据点的对数密度，等于它的像在时刻 $T$ 的对数密度——那里几乎是高斯，易于求值——加上沿途累积的膨胀。把精确 score 换成学到的 score 后，这在求解器误差之内就是该场所定义的*模型*的对数密度
:cite:`song2021score`。它是扩散模型报告似然时两个数字之一；另一个是变分界
（:numref:`sec_diffusion-design-space`）。

### SDE 与 ODE 边缘分布的比较

热流是一段单一高斯的拉伸。在混合分布上，命题有更多事要做：密度改变形状，从两个模态变为一个，而锯齿过程与光滑过程仍必须在每个时刻一致。从 $p_0$ 的一次抽样出发，我们发射两团 $20{,}000$ 个粒子的云：一团沿 SDE 以
Euler--Maruyama 步进，另一团沿概率流 ODE 以 Heun 步进并使用精确 score。作为标尺，我们计算每团云对 $p_t$ 的精确 CDF 的单样本
Kolmogorov--Smirnov 距离，即经验 CDF 与精确 CDF 之间的最大间隙。对大小为
$n$ 的精确样本，这个距离超过 $1.36/\sqrt n$ 的概率只有 $5\%$。在看到输出之前，先猜猜哪团云的距离在相邻快照之间变化更大。

```{.python .input #fokker-planck-pf-ode-overlay}
def pf_velocity(x, t, score=score_t, theta=theta, g=g):
    return -theta * x - 0.5 * g**2 * score(x, t)   # u_t = f - (1/2) g^2 s_t

def ks_exact(sample, t, **mixture):
    """One-sample Kolmogorov--Smirnov distance to the exact p_t."""
    xs_sorted, n = np.sort(sample), len(sample)
    F = mixture_cdf(xs_sorted, t, **mixture)
    return max((np.arange(1, n + 1) / n - F).max(), (F - np.arange(n) / n).max())

n, T, steps = 20_000, 3.0, 600
dt = T / steps
x_sde = sample_p0(n, rng)
x_ode = x_sde.copy()                    # both clouds start from one sample
snaps = {}
for k in range(steps):
    t = k * dt
    x_sde += -theta * x_sde * dt + g * np.sqrt(dt) * rng.standard_normal(n)
    k1 = pf_velocity(x_ode, t)          # Heun steps for the ODE
    k2 = pf_velocity(x_ode + dt * k1, t + dt)
    x_ode += 0.5 * dt * (k1 + k2)
    if k + 1 in (50, 200, 600):         # t = 0.25, 1, 3
        snaps[(k + 1) * dt] = (x_sde.copy(), x_ode.copy())
print(f'95% band for n = {n}: {1.36 / np.sqrt(n):.4f}')
for t, (a, b) in snaps.items():
    print(f't={t:.2f}: KS(SDE) = {ks_exact(a, t):.4f}, KS(ODE) = {ks_exact(b, t):.4f}')
gx = np.linspace(-3.5, 3.5, 400)
d2l.set_figsize((5.5, 3))
d2l.plt.hist(snaps[0.25][0], bins=80, density=True, alpha=0.4, label='SDE')
d2l.plt.hist(snaps[0.25][1], bins=80, density=True, alpha=0.4, label='PF-ODE')
d2l.plt.plot(gx, p_t(gx, 0.25), 'k', label='exact $p_t$, t = 0.25')
d2l.plt.xlabel('x'); d2l.plt.legend(loc='upper center', fontsize=8);
```

在大多数运行中，两团云在所有三个时刻都停留在 $0.0096$ 的带宽之内，距离约在
$0.003$ 与 $0.01$ 之间。略高于带宽一次并不值得惊慌：带宽是 $5\%$ 的阈值，
精确样本二十次中也会越界一次。在 $t=0.25$ 时边缘分布仍是双峰的，两幅直方图都重现出它的两个模态；到 $t=1$ 它已是单峰（合并时刻是 $0.78$，练习
:exref:`ex_mdl-fokker-planck-probability-flow-mode-merging`）。

现在揭晓猜测。ODE 的距离在所有三个时刻都相同，精确到打印出的每一位数字。一个把
$p_0$ 送到 $p_t$ 的严格递增映射把样本的经验 CDF 也一并带走，所以 ODE
粒子云保持其起始样本的距离，只增加了求解器误差。SDE 粒子云在每一步都被噪声重新洗牌，其距离因此波动。

## 时间反演
:label:`sec_mdl-time-reversal`

前向 SDE 把数据变成噪声。生成需要把这个过程倒放，从噪声到数据。这听起来也许不可能：热方程无法从任意的终末密度倒着求解，因为抹平破坏的细节无可恢复。我们并不倒着求解。前向族 $p_t$ 是给定的，我们只要一个按逆序访问它的过程
（:numref:`fig_mdl-dyn-forward-reverse`）；它的漂移将含有
$\nabla\log p_t$，那里携带着被破坏的细节。概率流 ODE 就是这样一个过程，倒着积分即可。对 SDE 答案则不那么显然：逆向过程又是一个扩散，其漂移带有两倍于 ODE 的 score 修正。

![贯穿使用的混合分布 $p_0=\frac12\mathcal N(-2,0.25)+\frac12\mathcal N(2,0.25)$ 在 OU（$\theta=1$、$g=\sqrt2$）下的前向边缘分布，每个时刻均为精确值。本节的逆向过程把同样的边缘分布从右往左运行。$t\approx0.78$ 处的平顶是两个模态合并之处。](../img/mdl-dyn-forward-reverse.svg)
:label:`fig_mdl-dyn-forward-reverse`

### 无穷小一步上的贝叶斯法则

要反转一小步，我们用贝叶斯法则追问粒子从何处来。在短区间 $\tau$ 内，前向一步是
Euler--Maruyama 高斯（:numref:`sec_mdl-euler-maruyama`）：

$$
p(\mathbf{x}_{t+\tau} \mid \mathbf{x}_t) \approx \mathcal{N}\big(\mathbf{x}_{t+\tau};\; \mathbf{x}_t + \mathbf{f}(\mathbf{x}_t, t)\,\tau,\; g^2 \tau\, \mathbf I\big).
$$

现在以终点 $\mathbf{x}_{t+\tau} = \mathbf{y}$ 为条件。贝叶斯法则给出：可能的起点，就是被时刻 $t$ 的边缘分布重新加权后的前向核

$$
p(\mathbf{x}_t = \mathbf{x} \mid \mathbf{x}_{t+\tau} = \mathbf{y}) \propto p(\mathbf{y} \mid \mathbf{x})\; p_t(\mathbf{x}).
$$

一个起点是概然的，当且仅当它本可能到达 $\mathbf y$，而且它本来就概然。取对数，并在终点附近展开 $\log p_t(\mathbf{x})$：
$\log p_t(\mathbf{x}) \approx \log p_t(\mathbf{y}) + (\mathbf{x} - \mathbf{y}) \cdot \nabla \log p_t(\mathbf{y})$。
步子 $\mathbf x-\mathbf y$ 是 $\sqrt{\tau}$ 量级，所以被忽略的二次项是
$\tau$ 量级，只以更高阶影响后验。同样到这个阶，我们可以把 $\mathbf f$ 在
$\mathbf y$ 而非 $\mathbf x$ 处取值，因为 $\mathbf f(\mathbf x,t)-\mathbf f(\mathbf y,t)$ 是 $\sqrt\tau$ 量级且要乘以 $\tau$。现在，加到高斯指数上的一个线性项把均值移动"方差乘以斜率"那么多，而方差不动（配方）。指数是
$-\|\mathbf{x} - (\mathbf{y} - \mathbf{f}(\mathbf y,t)\,\tau)\|^2 / (2 g^2 \tau)$，
方差是 $g^2\tau$，斜率是 $\nabla \log p_t(\mathbf{y})$：

$$
p(\mathbf{x} \mid \mathbf{y}) \approx \mathcal{N}\big(\mathbf{x};\; \mathbf{y} - [\mathbf{f}(\mathbf{y}, t) - g^2 \nabla \log p_t(\mathbf{y})]\,\tau,\; g^2 \tau\, \mathbf I\big).
$$
:eqlabel:`eq_mdl-dyn-reverse-step`

倒着的一步是同样方差 $g^2\tau$ 的高斯踢动，其漂移是前向漂移再加上完整的
$g^2$ 倍 score 的修正。边缘分布 $p_t$ 扮演先验的角色，把反向的一步弯向数据密度曾经所在之处。

### 逆时 SDE

一步的计算只是启发式的：它展开到一阶，且从近似核出发。:citet:`Anderson.1982`
证明它对整个过程给出正确答案。我们不加证明地陈述他的定理：扩散
$d\mathbf{X} = \mathbf{f}\,dt + g\,d\mathbf{W}$ 的时间反演是**逆时 SDE**
（reverse-time SDE）

$$
d\mathbf{X} = \big[\mathbf{f}(\mathbf{X}, t) - g(t)^2\, \nabla_{\mathbf{x}} \log p_t(\mathbf{X})\big]\,dt + g(t)\, d\bar{\mathbf{W}},
$$
:eqlabel:`eq_mdl-dyn-reverse-sde`

从 $t = T$ 向下积分到 $t = 0$。这里的 $\bar{\mathbf{W}}$ 是一条时间倒流的布朗运动；在模拟中意味着每个反向步一个新鲜的高斯增量。从
$\mathbf{X}_T \sim p_T$ 出发，该过程在每个中间时刻的边缘分布都是 $p_t$，
并在 $t=0$ 交付数据密度。该定理把逆向过程作为一个整体来刻画；下面我们只证明关于边缘分布的论断，那正是采样所需要的部分。

按步来读，这个式子就是上一小节的计算。从 $t+\tau$ 下到 $t$ 是一步
$dt=-\tau$，于是粒子移动 $-[\mathbf f-g^2\nabla\log p_t]\,\tau$ 外加方差
$g^2\tau$ 的踢动，这正是高斯 :eqref:`eq_mdl-dyn-reverse-step`。顺走的时钟更容易计算。在**反向时钟** $\bar t=T-t$ 下，同一过程是漂移为
$-\mathbf f+g^2\,\nabla\log p_t$、噪声为 $g$ 的普通 SDE：漂移随时间方向改变符号，噪声却不在乎。

最小的情形可以手工检验。取平稳态的 OU，对一切 $t$ 有
$p_t=\mathcal N(0,1)$，其中 $\theta=1$、$g=\sqrt2$、score 为
$-x$。概率流速度是
$-x-\tfrac12\cdot2\cdot(-x)=0$：ODE 粒子不动，粒子云保持
$\mathcal N(0,1)$。在反向时钟中，逆 SDE 的漂移为
$-f+g^2s_t=x-2x=-x$，噪声为 $\sqrt2$，正是同一个 OU 过程。平稳 OU
就是它自己的反演。

若以 $\tfrac12g^2$ 代替 $g^2$，反向漂移将是 $x-x=0$，粒子云就会像布朗运动那样扩散而不是保持原位。所以逆时 SDE 需要完整的因子 $g^2$，
两倍于 ODE 的修正。一族采样器解释了这个因子。

**命题（一族过程，边缘分布固定）。** *设 $p_t$ 是前向 SDE 的边缘密度，
满足确定性孪生命题的假设，且 $\mathbf f$ 关于 $\mathbf x$ Lipschitz。对任意
$\lambda \ge 0$，噪声幅度为 $\lambda g$、漂移为*

$$
\mathbf{b}_\lambda = \mathbf{f} - \tfrac{1 + \lambda^2}{2}\, g^2\, \nabla \log p_t
$$
:eqlabel:`eq_mdl-dyn-reverse-family`

*的逆时 SDE 从 $p_T$ 出发时具有边缘分布 $p_t$。取 $\lambda = 1$ 是
Anderson 的逆 SDE :eqref:`eq_mdl-dyn-reverse-sde`；取 $\lambda = 0$ 是概率流 ODE
:eqref:`eq_mdl-dyn-pf-ode`。*

采样器注入的噪声越多，其 score 修正就越大。

**证明。** 在反向时钟 $\bar t = T - t$ 中工作，令
$q_{\bar t} = p_{T-\bar t}$，即倒放的密度演化，于是
$\partial_{\bar t} q = -\partial_t p = \nabla \cdot (\mathbf{f} q) - \tfrac12 g^2 \Delta q$，
其中 $\mathbf f$ 与 $g$ 在前向时刻 $T-\bar t$ 处取值。反向时钟中过程
$d\mathbf{Y} = \mathbf{b}'\,d\bar t + \lambda g\, d\mathbf{W}$ 有其自己的
Fokker--Planck 方程
$\partial_{\bar t} q = -\nabla \cdot (q\, \mathbf{b}') + \tfrac{\lambda^2}{2} g^2 \Delta q$。
要两者一致，需要

$$
-\nabla \cdot (q\, \mathbf{b}') = \nabla \cdot (\mathbf{f} q) - \tfrac{1 + \lambda^2}{2} g^2 \Delta q = \nabla \cdot \Big(q \Big[\mathbf{f} - \tfrac{1 + \lambda^2}{2} g^2 \nabla \log q\Big]\Big),
$$

其中*两个*拉普拉斯都用 :eqref:`eq_mdl-dyn-diffusion-as-transport`
化成了输运形式。方程对
$\mathbf{b}' = -\mathbf{f} + \tfrac{1+\lambda^2}{2} g^2 \nabla \log q$
成立。反向时钟中的漂移 $\mathbf b'$ 对应前向时间中的漂移 $-\mathbf b'$，
这给出 :eqref:`eq_mdl-dyn-reverse-family`。剩下要从演化方程相同与起点相同
$q_0 = p_T$ 过渡到边缘分布相同，而这一步需要唯一性。对 $\lambda = 0$，
它是确定性孪生中沿特征线的论证。对 $\lambda > 0$，它是
:eqref:`eq_mdl-dyn-fokker-planck` 之后陈述的唯一性，我们未予证明；它适用是因为当 $\mathbf f$ 与 $\mathbf u_t$ 为 Lipschitz 时 $\mathbf b'$ 也是。$\blacksquare$

证明还解释了因子二。带噪声 $\lambda g$ 的逆向过程会抹平它自己的密度，所以其漂移必须抵消两次抹平。一个
$\tfrac12 g^2 \nabla \log p_t$ 抵消前向的抹平；这是概率流 ODE 的全部修正，
它不注入噪声。再加一个 $\tfrac{\lambda^2}2 g^2 \nabla \log p_t$
补偿逆向过程自身噪声的抹平。Anderson 的 $\lambda = 1$ 同时包含这两半。不过边缘分布并不决定漂移：具有相同边缘分布的任何其他漂移与 $\mathbf b'$
相差一个满足 $\nabla\cdot(q\mathbf w)=0$ 的场 $\mathbf w$，练习
:exref:`ex_mdl-fokker-planck-probability-flow-divergence-free` 构造了这样的场。

这份自由有什么用？噪声让采样器得以遗忘。状态分布中的误差——来自一个并不完全是
$p_T$ 的起点，或来自此前某一步——会被 ODE 一路带到 $t=0$：其映射是双射，
什么也不丢失。SDE 的噪声把误差的一部分冲刷掉（练习
:exref:`ex_mdl-fokker-planck-probability-flow-prior-mismatch` 把这两个论断都变成精确的）。作为交换，score 项更大，而一个长的带噪步会带来它自己的误差。扩散模型采样器正是带着这些考量选择 $\lambda$
（:numref:`sec_diffusion-samplers`）。无论怎么选，采样器需要的都是同一个场
$\nabla\log p_t$，所以 score 的一次估计服务于整个族。

:numref:`fig_mdl-dyn-lambda-family` 在贯穿使用的混合分布上展示了 $\lambda$
的三个取值。确定性路径在 $\bar t\approx2.2$ 附近、即前向时刻 $0.78$ 附近分开奔向两个模态，那里边缘分布不再是双峰的。

![从 $t=T$ 的同样四个起点出发的逆时轨迹，使用贯穿混合分布的精确 score，漂移为 $\mathbf{f} - \tfrac{1+\lambda^2}{2} g^2 \nabla \log p_t$，噪声为 $\lambda g$。概率流 ODE（$\lambda = 0$）是确定性的；$\lambda = 0.5$ 与 Anderson 的逆 SDE（$\lambda = 1$）加入噪声与更大的 score 修正。右侧 $t=0$ 处的三幅直方图（每幅 $20{,}000$ 个粒子）与数据密度 $p_0$ 一致。](../img/mdl-dyn-lambda-family.svg)
:label:`fig_mdl-dyn-lambda-family`

### 逆时采样

让我们来生成数据，用精确 score 代替训练好的网络。为这一个实验，我们把数据做成不对称的。模态的位置与宽度不变，但五分之四的质量归左边：
$p_0=0.8\,\mathcal N(-2,0.25)+0.2\,\mathcal N(2,0.25)$。从对称噪声出发的采样器于是既要找对模态，也要找对比例，这是一个它可以失败的检验。

我们从 $\mathcal{N}(0, 1)$ 抽 $20{,}000$ 个点，让它在 $T = 3$ 时充当
$p_T$，并在反向时钟中以 Euler--Maruyama 步进把 Anderson 的逆 SDE 一路积分到
$t = 0$。单元先度量 $p_T$ 离 $\mathcal N(0,1)$ 有多远，再把样本与数据比较：原点左侧的质量、各模态的均值与宽度，以及到 $p_0$ 的
KS 距离（与同尺寸精确样本的 KS 距离并排）。

```{.python .input #fokker-planck-reverse-sde}
uneven = dict(ws=np.array([0.8, 0.2]))  # four fifths of the data on the left
pT = p_t(gs, 3.0, **uneven)
print(f'max|p_T - N(0,1)| at T=3: {np.abs(pT - gauss(gs, 0.0, 1.0)).max():.4f} '
      f'(peak {pT.max():.2f})')
x = rng.standard_normal(n)              # N(0, 1) stands in for p_T
for k in range(steps):                  # reversed clock: t_bar = k dt
    t = T - k * dt                      # forward time
    x += (theta * x + g**2 * score_t(x, t, **uneven)) * dt \
         + g * np.sqrt(dt) * rng.standard_normal(n)
left, right = x[x < 0], x[x >= 0]
print(f'mass on the left: {len(left) / n:.3f} (data 0.800)')
print(f'means {left.mean():+.3f}, {right.mean():+.3f} (data -2, +2)')
print(f'widths {left.std():.3f}, {right.std():.3f} (data 0.5)')
x_ref = sample_p0(n, rng, **uneven)     # an exact sample of the same size
print(f'KS to the exact p_0: sampler {ks_exact(x, 0.0, **uneven):.4f}, '
      f'exact sample {ks_exact(x_ref, 0.0, **uneven):.4f}')
d2l.set_figsize((5.5, 3))
d2l.plt.hist(x, bins=80, density=True, alpha=0.4, color='C1',
             label='reverse-SDE samples')
d2l.plt.plot(gs, p_t(gs, 0.0, **uneven), 'k', lw=1, label='data density $p_0$')
d2l.plt.xlabel('x'); d2l.plt.ylabel('density'); d2l.plt.legend();
```

采样器恢复了数据。它的模态落在 $\pm2$ 附近约 $0.02$ 之内，宽度接近
$0.5$，五分之四的粒子终结在左边，误差在百分之一之内。这最后一个数字正是要看的地方。一半的粒子从原点右侧出发，而采样器里提到权重的只有 score。score
在哪里保存着它们？不在 $t=0$ 附近。那里只要密度不可忽略，:eqref:`eq_mdl-dyn-mixture-score`
中的责任就是 $0$ 或 $1$，score 是两个弹簧 $-(x\pm2)/0.25$ 之一，与权重无关。这正是
:numref:`sec_mdl-fisher-divergence` 发现的 score 对远处模态权重的盲区。也不在
$t=3$。那里两个分量几乎是同一个高斯，无论粒子在哪里，左边分量的责任都接近其权重
$0.8$。但两个弹簧也几乎重合：它们相差 $2m_t/v_t$（分量均值 $\mp m_t$、方差
$v_t$），在 $t=3$ 时是 $0.2$，而 $t=0$ 时是 $16$。用权重 $0.8$ 与 $0.2$
平均两个几乎相等的弹簧，只给出一个向左的微弱稳定推力，决定不了任何粒子的模态。

权重在中间起作用，趁模态分离之时。在点 $x^*_t=v_t\ln(0.8/0.2)/(2m_t)$
处两个分量的责任相等。位于该点左侧的粒子更可能来自左分量，而它在逆过程之下也更可能终结于那里。在 $t=3$ 时分水岭位于 $x^*\approx7$，
远在每个粒子的右侧。在 $t=1$ 时它已推进到 $0.85$，所以 $x=+0.5$
处的粒子终结于左边仍比终结于右边更可能。在 $t=0$ 时它位于 $0.09$，
在谷底，而那时谷已空了。高噪声时权重无处不在却决定不了什么；低噪声时它们本可决定，
却已没有粒子在那里。

起点并不完全正确，而这几乎不要紧。权重不等时，$p_T$ 并未把数据忘得一干二净：
它的均值是 $-1.2\,e^{-3}\approx-0.06$，第一行显示与 $\mathcal N(0,1)$
最大 $0.0145$ 的差距，而峰值为 $0.40$。逆 SDE 的噪声把这一失配的绝大部分冲刷掉：
它损失左模态质量约 $0.002$，小于打印分数的二项噪声 $0.003$。什么都不遗忘的概率流
ODE 会损失几倍于此（练习
:exref:`ex_mdl-fokker-planck-probability-flow-prior-mismatch`）。

采样器并不精确，KS 那一行只给出了一个提示。两个距离都是 $0.0096$
带宽的量级。采样器的通常更大，约六次运行中有一次落在带宽之上，而精确样本二十次中才有一次。单次这样规模的运行无法把这样的采样器与精确采样器区分开。除起点之外还有第二个误差来源：离散化。Euler--Maruyama 的弱阶是一阶
（:numref:`sec_mdl-euler-maruyama`），所以其输出带有与步长成正比的偏差。
偏差藏在宽度里，但单次运行在那里测不出它：从 $M$ 个样本估计的宽度的
蒙特卡洛误差是宽度除以 $\sqrt{2M}$，对左模态约 $16{,}000$ 个样本是约
$0.003$，对右模态约 $4{,}000$ 个样本是 $0.006$。

偏差可以不经采样而分离出来。对高斯数据
$\mathcal N(2,0.25)$——即右模态本身——边缘分布是高斯
$\mathcal N(m_t,v_t)$，score 为 $-(x-m_t)/v_t$，于是每个反向步对 $x$
都是仿射的，采样器状态的均值 $m$ 与方差 $V$ 遵循一个精确的递推。记
$\kappa_t=\theta-g^2/v_t$ 为反向漂移的斜率，递推读作
$m\leftarrow m+\Delta t\,(\kappa_tm+g^2m_t/v_t)$ 与
$V\leftarrow(1+\kappa_t\Delta t)^2V+g^2\Delta t$。从精确的
$p_T$ 出发，递推除离散化外没有误差。单元在 $300$ 到 $2{,}400$
步的均匀网格上求值它，然后以两种方式花 $1{,}500$ 步：均匀地，以及把其中
$1{,}000$ 步放在 $t\le0.5$ 上。

```{.python .input #mdl-fokker-planck-probability-flow-reverse-time-sampling-1}
def em_reverse_width(ts, mu=2.0, v0=0.25):
    """Exact output width of reverse Euler--Maruyama on data N(mu, v0),
    stepping down the time grid ts = (0, t_1, ..., T) from T to 0."""
    mu, v0 = np.array([mu]), np.array([v0])
    (m,), (V,) = mixture_params(ts[-1], mu, v0)     # start from the exact p_T
    for t, dt in zip(ts[:0:-1], np.diff(ts)[::-1]):
        (mt,), (vt,) = mixture_params(t, mu, v0)
        kappa = theta - g**2 / vt       # slope of the reverse drift in x
        m, V = (m + dt * (kappa * m + g**2 * mt / vt),
                (1 + kappa * dt)**2 * V + g**2 * dt)
    return np.sqrt(V)

grids = {f'{N} uniform steps': np.linspace(0, T, N + 1)
         for N in (300, 600, 1200, 2400, 1500)}
grids['1500 steps, 1000 on t <= 0.5'] = np.concatenate(
    [np.linspace(0, 0.5, 1001), np.linspace(0.5, T, 501)[1:]])
for name, ts in grids.items():
    print(f'{name:>28}: width excess {em_reverse_width(ts) - 0.5:.4f}')
```

在前四个网格上，宽度对 $0.5$ 的超出量为 $0.0096$、$0.0047$、$0.0024$ 与
$0.0012$：步长减半它就减半，一阶偏差理当如此。在 $600$ 步——采样那次运行的网格——它是 $0.005$。这约是打印宽度中可预期的超出量，而且正是它们蒙特卡洛误差的量级：一次采样运行分辨不出它，递推却可以。

最后两行追问步子该放在哪里。把 $1{,}500$ 步均匀地花掉，去掉 $600$ 步偏差的十分之六。只在 $t\le0.5$ 上把步子加密十倍——同样总共 $1{,}500$
步——去掉将近十分之九。十倍加密把来自被加密部分的偏差除以十，所以从
$0.0047$ 到 $0.0006$ 的下降说明，输出的偏差几乎全部来自 $t\le0.5$
上的步子，即反向运行的最后六分之一。

两件事在这里叠加。反向漂移在那里最陡，$t=0$ 处斜率为
$\theta-g^2/v_0=1-8=-7$，而 $t=T$ 附近是 $-1$，所以每一步错得更多。
而且反向运行早期犯下的误差会被之后的每一步收缩——通过递推中的因子
$(1+\kappa_t\Delta t)^2<1$——而最后几步犯下的误差原样到达输出。对更窄的数据，
斜率 $\theta-g^2/v_0$ 无界增长，步长便会碰到
:numref:`sec_mdl-stiffness-implicit` 的稳定性极限；这里我们离它还很远。练习
:exref:`ex_mdl-fokker-planck-probability-flow-step-placement` 度量了这两种效应，
并寻找最优的步长布置。

以上一切都建立在一个我们写得出来的 score 上。数据是双分量混合，剩下的误差只有
Euler--Maruyama 的偏差与 $p_T$ 和 $\mathcal N(0,1)$ 之间的小差距。真实数据不提供这样的公式，而由 Fokker--Planck 方程计算 $p_t$ 更是无从谈起：
每轴 $100$ 个格子的网格有 $100^d$ 个未知数，而 $d$ 数的是像素。score 必须被学习
（:numref:`sec_mdl-score-matching-diffusion-flow`）。对图像，我们只有 $p_0$
的样本，别无其他。

## 总结

SDE $d\mathbf X=\mathbf f\,dt+g\,d\mathbf W$ 的密度满足 Fokker--Planck 方程
$\partial_tp=-\nabla\cdot(\mathbf fp)+\tfrac12g^2\Delta p$：漂移输运密度，
噪声把它抹平。由于 $\nabla p=p\nabla\log p$，抹平本身就是输运，速度为
$-\tfrac12g^2\nabla\log p$，于是同一密度由一个常微分方程——概率流 ODE
$\dot{\mathbf x}=\mathbf f-\tfrac12g^2\nabla\log p_t$——移动。这个 ODE
在每个时刻都有 SDE 的边缘分布、光滑而互不相交的轨迹，以及一个似然。同一族密度可以按逆序访问，用的是一族噪声为 $\lambda g$、漂移为
$\mathbf f-\tfrac{1+\lambda^2}2g^2\nabla\log p_t$ 的过程。score
修正的一半抵消前向的抹平，其余补偿采样器自身的噪声，这正是 Anderson 的逆 SDE
（$\lambda=1$）带有两倍于 ODE（$\lambda=0$）修正的原因。我们针对边缘分布证明了这一点，
并给出 Fokker--Planck 方程的唯一性；Anderson 关于整个过程的定理是引用的。由精确 score 驱动，逆 SDE 把对称噪声变成了权重为 $0.8$ 与 $0.2$
的混合，模态与比例俱得；比例在中间噪声处决定，此时模态正在分离。在所有这些采样器中，
唯一的未知量就是 score $\nabla\log p_t$。

## 练习

1. **作为平均的拉普拉斯算子。** 把光滑的 $\psi$ 在以 $\mathbf{x}$ 为中心、
   半径 $r$ 的球面上平均，得
   $\psi(\mathbf{x}) + \frac{r^2}{2d}\Delta \psi(\mathbf{x}) + O(r^4)$，
   如 :numref:`sec_mdl-dyn-vector-calculus` 所述。
    1. 设 $\mathbf{e}$ 在 $\mathbb{R}^d$ 的单位球面上均匀分布。用对称性证明
       $\mathbb{E}[e_i] = 0$、
       $\mathbb{E}[e_i e_j] = \delta_{ij}/d$ 与
       $\mathbb{E}[e_i e_j e_k] = 0$。在 $\psi(\mathbf{x} + r\mathbf{e})$
       的泰勒展开中使用这些矩来证明平均公式。为什么没有出现 $r^3$ 项？
    1. 在一维，"球面"是两点 $x \pm \delta$。证明热方程
       $\partial_t p = D\,\partial_{xx} p$ 的一步前向 Euler——其中
       $\partial_{xx} p$ 用中心差分 $(p_{i+1} - 2p_i + p_{i-1})/\delta^2$
       代替——把每个新的 $p_i$ 设为 $p_{i-1}$、$p_i$ 与 $p_{i+1}$
       的一个权重和为 1 的加权组合。求出三个权重全部非负的最大步长
       $\Delta t$。为什么这样的迭代从此永远不能产生新的最大值？
   :exlabel:`ex_mdl-fokker-planck-probability-flow-laplacian-averaging`

1. **由弱形式求矩。** 演化律
   :eqref:`eq_mdl-dyn-expectation-evolution` 是对在有界集之外为零的检验函数推导的。假设它对多项式 $\phi$ 也成立，本节密度的高斯尾为此提供了依据。
    1. 对一维 OU 过程，代入 $\phi(x) = x$ 与 $\phi(x) = x^2$，推导 $X_t$
       的均值 $m(t)$ 与方差 $v(t)$ 的 ODE。证明对每个初始律 $p_0$——高斯与否——它们都是矩 ODE
       :eqref:`eq_mdl-dyn-moment-odes`。用 `mixture_params` 通过计算双峰混合在时刻
       $t$ 的均值与方差来核对。
    1. 对 $\mathbb{R}^d$ 中的线性 SDE
       $d\mathbf{X} = \mathbf A\mathbf{X}\,dt + g\,d\mathbf{W}$（$\mathbf A$
       为常值矩阵），用 $\phi(\mathbf{x}) = x_i$ 与 $\phi(\mathbf{x}) = x_i x_j$
       证明均值与协方差满足
       $\dot{\mathbf{m}} = \mathbf A\mathbf{m}$ 与
       $\dot{\boldsymbol\Sigma} = \mathbf A\boldsymbol\Sigma + \boldsymbol\Sigma\mathbf A^\top + g^2 \mathbf I$。
       平稳协方差必须满足哪个矩阵方程？
   :exlabel:`ex_mdl-fokker-planck-probability-flow-moments-weak-form`

1. **由零流求平稳密度。**
    1. 在 OU 的 Fokker--Planck 方程中令 $\partial_t p = 0$，即
       $0 = \theta\,\partial_x(x p) + \tfrac12 g^2 \partial_{xx} p$。
       对 $x$ 积分一次，并由无穷远处的衰减论证积分常数——即概率流
       :eqref:`eq_mdl-dyn-probability-current` 的相反数——为零。解所得的一阶 ODE，
       并在不假设高斯形式的情况下证明
       $p_\infty = \mathcal{N}(0, g^2/(2\theta))$。
    1. 对常值 $g$ 的一般漂移 $f(x)$ 重复该论证，并把 $p_\infty$ 通过满足
       $f = -U'$ 的势 $U$ 表达。反之，给定密度
       $p \propto e^{-E(x)}$，求使 $p$ 平稳的漂移，并用 $p$ 的 score 写出它。
    1. 把结果应用于双井漂移 $f(x) = x - x^3$、$g = \sqrt{2}$，求
       $p_\infty$ 的模态。对不稳定的漂移 $f(x) = \theta x$（$\theta > 0$），
       什么出了问题？
   :exlabel:`ex_mdl-fokker-planck-probability-flow-stationary-density`

1. **模态合并。** 考虑具有 score :eqref:`eq_mdl-dyn-tanh-score`
   的对称双分量混合。
    1. 从责任公式 :eqref:`eq_mdl-dyn-mixture-score` 推导
       :eqref:`eq_mdl-dyn-tanh-score`。
    1. 证明当 $\mu^2 > v_0$ 时 score 有三个零点，而当 $\mu^2 \le v_0$
       时只有零点 $x = 0$。把每个零点分类为密度的局部极大或局部极小。
       （提示：在 $0$ 处的斜率是
       $(\mu^2-v_0)/v_0^2$。）
    1. 在 OU 过程下混合保持对称，分量均值为 $\pm\mu e^{-\theta t}$，
       分量方差由 `mixture_params` 计算。求本节参数
       $\mu = 2$、$v_0 = 0.25$、$\theta = 1$、$g = \sqrt{2}$ 下 $p_t$
       不再是双峰的时刻 $t^*$。
    1. $t^*$ 处的这一变化对一个从噪声出发的逆时采样器意味着什么？
       （:citet:`Biroli.Bonnaire.deBortoli.ea.2024` 分析了这一对称性破缺的高维对应物，
       并称之为物种形成（speciation）。）
   :exlabel:`ex_mdl-fokker-planck-probability-flow-mode-merging`

1. [code] **状态依赖的噪声。** ● 对带矩阵噪声的 SDE
   $d\mathbf X=\mathbf f\,dt+\mathbf G(\mathbf X,t)\,d\mathbf W$，记
   $\mathbf a=\mathbf G\mathbf G^\top$。Itô 修正为
   $\tfrac12\sum_{ij}a_{ij}\,\partial_i\partial_j\phi$，两次分部积分
   $\int p\,a_{ij}\,\partial_i\partial_j\phi=\int\phi\,\partial_i\partial_j(a_{ij}p)$
   给出 $\partial_tp=-\nabla\cdot\mathbf j$，流为

   $$
   j_i=f_i\,p-\tfrac12\sum_k\partial_k(a_{ik}\,p)
   $$

   且除以 $p$ 后，概率流速度为

   $$
   \mathbf u=\mathbf f-\tfrac12\,\mathbf a\,\nabla\log p-\tfrac12\,\nabla\cdot\mathbf a,
   \qquad(\nabla\cdot\mathbf a)_i=\sum_k\partial_ka_{ik}.
   $$

   常值矩阵只是在 score 项中把 $g^2$ 换成 $\mathbf a$；状态依赖的
   $\mathbf a$ 则添上最后一项。现在取无漂移、光滑正函数 $g$ 的
   $dX = g(X)\,dW$，在带有周期边界的圆 $[0, 1)$ 上。
    1. 把上述矩阵流与一般速度特化到这个 SDE。证明平稳密度的流必为常数，
       周期性迫使该常数为零，并求出 $p_\infty$。
    1. 把 :eqref:`eq_mdl-dyn-fokker-planck` 中的常值 $g^2$ 换成
       $g(x)^2$ 得到 PDE $\partial_t p = \tfrac12 g(x)^2\,\partial_{xx} p$。
       这个 PDE 预言什么样的平稳密度？
    1. 用 Euler--Maruyama 模拟从均匀分布出发的 $50{,}000$ 个粒子，取
       $g(x) = 1 + \tfrac12 \sin(2\pi x)$、$\Delta t = 10^{-3}$，模拟到
       $t = 2$，位置按模 $1$ 回绕。把直方图与两个预言都作比较。粒子在哪里聚集，为什么？
   :exlabel:`ex_mdl-fokker-planck-probability-flow-state-dependent-noise`

1. [code] **网格上的 Fokker--Planck。** ● 把 $[-6, 6]$ 分成 $N$
   个宽 $\delta = 12/N$、中心为 $x_i$ 的格子，令 $p_i(t)$ 近似格子 $i$
   中的密度。OU 方程的一个守恒型离散化给每个内部面 $x_{i+1/2}$ 指定流

   $$j_{i+1/2} = f(x_{i+1/2})\,\frac{p_i + p_{i+1}}{2} - \frac{g^2}{2}\,\frac{p_{i+1} - p_i}{\delta},$$

   把穿过两个外侧面的流设为零，并演化
   $\dot{p}_i = -(j_{i+1/2} - j_{i-1/2})/\delta$。这是一个线性系统
   $\dot{\mathbf{p}} = \mathbf F\mathbf{p}$。
    1. 证明对每个 $\mathbf{p}$，$\sum_i p_i\,\delta$ 守恒——这是散度定理
       :eqref:`eq_mdl-dyn-divergence-theorem` 的离散对应——并说明零外流施加的是
       :numref:`sec_mdl-continuity-equation` 的哪一种边界条件。
    1. 对 $\theta = 1$、$g = \sqrt{2}$、$\delta = 0.05$ 构造
       $\mathbf F$。从格子中心上的双峰混合 `p_t(x, 0.0)` 出发，分别以步长
       $\Delta t = 10^{-3}$ 的前向 Euler 与步长 $\Delta t = 10^{-2}$ 的后向
       Euler（每步一次 `np.linalg.solve`）积分到 $t = 0.5$。把两个结果都与
       `p_t(x, 0.5)` 比较。
    1. 从 $10^{-3}$ 增大前向 Euler 步长，找出在跑到 $t = 5$
       （足以让舍入误差种下的不稳定模态生长）的运行中保持稳定的最大步长。
       通过界 $\Delta t < 2/\nu$（:numref:`sec_mdl-stiffness-implicit`）把这个步长与
       $\mathbf F$ 最负的特征值 $-\nu$ 联系起来。$\delta$ 减半时极限如何变化？
       与练习 :exref:`ex_mdl-fokker-planck-probability-flow-laplacian-averaging`b
       的条件比较。
    1. $d$ 维中每轴 $100$ 个格子的网格有 $100^d$
       个未知数。对 $d = 2$ 与 $d = 784$（一幅 $28 \times 28$
       图像的像素数）求值这一计数。它对扩散模型如何使用 Fokker--Planck
       方程有何含义？

   *改编自 :citet:`Sarkka.Solin.2019`，练习 5.3。*
   :exlabel:`ex_mdl-fokker-planck-probability-flow-grid`

1. **无散度的速度场。** ● 设 $\mathbf R$ 是常值反对称 $d \times d$
   矩阵。
    1. 证明对每个光滑正密度 $p$ 有 $\nabla \cdot (p\,\mathbf R\nabla \log p) = 0$。进而证明对每个
       $\beta \in \mathbb{R}$，ODE
       $\dot{\mathbf{x}} = \mathbf{u}_t(\mathbf{x}) + \beta \mathbf R \nabla \log p_t(\mathbf{x})$
       （$\mathbf{u}_t$ 取 :eqref:`eq_mdl-dyn-pf-velocity`）与概率流 ODE
       具有相同的边缘分布。
    1. 取平稳态的二维 OU 过程，对一切 $t$ 有
       $p_t = \mathcal{N}(\mathbf{0}, \frac{g^2}{2\theta} \mathbf I)$，且
       $\mathbf R = \left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$。
       证明概率流速度为零，并描述修改后 ODE 的轨迹。
    1. 现在把旋转放进 SDE 本身：在 $\mathbb{R}^2$ 中取
       $d\mathbf{X} = (-\theta \mathbf I + \beta \mathbf R)\mathbf{X}\,dt + g\,d\mathbf{W}$。用练习
       :exref:`ex_mdl-fokker-planck-probability-flow-moments-weak-form`b
       的协方差方程证明 $\frac{g^2}{2\theta} \mathbf I$ 对每个 $\beta$
       都是平稳协方差，于是 SDE 的平稳密度与 (b) 中相同。计算它的平稳流，即这个
       SDE 的 :eqref:`eq_mdl-dyn-probability-current`。为什么练习
       :exref:`ex_mdl-fokker-planck-probability-flow-stationary-density`a
       中迫使平稳流为零的论证在二维失效？
    1. 设 $\mathbf{f} = -\nabla U$，从而 $\mathbf{u}_t$
       是梯度场。在所有被 $p_t$ 满足其连续性方程
       :eqref:`eq_mdl-dyn-continuity` 的速度场 $\mathbf{w}$
       中，证明 $\mathbf{u}_t$ 的动能
       $\mathbb{E}_{p_t}\|\mathbf{w}\|^2$ 最小。Benamou--Brenier 形式
       :cite:`Benamou.Brenier.2000` 则沿路径 $p_t$ 也将同一能量极小化。
   :exlabel:`ex_mdl-fokker-planck-probability-flow-divergence-free`

1. **精确的高斯逆向步。** ● 设 $p_t = \mathcal{N}(m_t, v_t)$ 是高斯 OU
   边缘分布。在一步 $\tau$ 内，精确的前向转移是
   $X_{t+\tau} \mid X_t = x \sim \mathcal{N}(\alpha_\tau x, \sigma_\tau^2)$，
   其中 $\alpha_\tau = e^{-\theta\tau}$、
   $\sigma_\tau^2 = \frac{g^2}{2\theta}(1 - e^{-2\theta\tau})$，
   由核 :eqref:`eq_mdl-dyn-ou-marginal` 给出。
    1. 用高斯条件化证明

       $$X_t \mid X_{t+\tau} = y \;\sim\; \mathcal{N}\!\left(\frac{\sigma_\tau^2\, m_t + \alpha_\tau v_t\, y}{v_{t+\tau}},\; \frac{\sigma_\tau^2\, v_t}{v_{t+\tau}}\right).$$

       这里 $v_{t+\tau} = \alpha_\tau^2 v_t + \sigma_\tau^2$ 是时刻
       $t + \tau$ 的边缘方差。
    1. 把均值与方差展开到 $\tau$ 的一阶，恢复逆向步
       :eqref:`eq_mdl-dyn-reverse-step`，包括 score 前面完整的因子 $g^2$。
   :exlabel:`ex_mdl-fokker-planck-probability-flow-gaussian-reverse-step`

1. [code] **步长布置。** ● 函数 `em_reverse_width` 对任意时间网格给出数据
   $\mathcal N(2, 0.25)$ 上逆 Euler--Maruyama 的精确输出宽度。正文比较了
   $1{,}500$ 步的两个网格。
    1. 从 $600$ 步的均匀网格出发，仅在 $t \le c$ 上把步子加密十倍，
       $c \in \{0.1, 0.25, 0.5, 1, 2\}$。记录步数与宽度超出量。十倍加密把来自被加密部分的偏差除以十。用它计算 $600$ 步偏差中来自 $t \le c$
       上步子的份额。在 $t \le 0.1$ 上要多少额外步才抵得上正文 $900$
       个额外均匀步的工作？正文给出了这些步占主导的两个原因。在均匀网格上把每个都度量出来：对离开
       $t \in \{0.1, 0.5, 3\}$ 的单步，计算它从精确 $v_t$
       出发时在 $V$ 上犯下的误差，以及后续各步在 $t = 0$
       之前把这一误差放大的倍数。
    1. 在 $N = 1{,}500$ 步的预算下，尝试网格
       $t_i = T\,(i/N)^\rho$，$\rho \in \{1, 1.5, 2, 3, 4, 6\}$。哪个
       $\rho$ 给出最小的超出量？为什么大的 $\rho$ 反而又变差？
    1. 平方网格（$\rho = 2$）上的偏差对 $1/N$ 还是一阶的吗？用
       $N = 750$、$1{,}500$ 与 $3{,}000$ 检验。网格改变的是阶还是常数？
    1. 对更窄的数据 $v_0 = 0.01$（反向漂移在 $t = 0$ 处的斜率为
       $1 - 2/0.01 = -199$）重复 (b)，并把每个超出量与目标宽度 $0.1$
       比较。最优的 $\rho$ 如何移动？这对在某些方向上方差很小的数据有何启示？
       （:numref:`sec_diffusion-samplers` 用噪声水平上的幂律网格把图像采样器的步子挤向低噪声。）
   :exlabel:`ex_mdl-fokker-planck-probability-flow-step-placement`

1. [extended] **先验失配：ODE 与 SDE 的对比。** ●● 采样器从参考分布
   $q_T = \mathcal{N}(0, 1)$ 而非精确的 $p_T$ 出发。本项目比较逆 SDE
   与逆概率流 ODE 如何把这一失配带到 $t = 0$。使用
   :numref:`sec_mdl-time-reversal` 中逆采样器的不等权重
   $w=(0.8, 0.2)$，它使 $p_T$ 在小 $T$ 时与 $q_T$ 明显不同：把
   `**uneven` 传给 `p_t`、`score_t`、`mixture_cdf` 与 `sample_p0`，
   并把 `score=lambda x, t: score_t(x, t, **uneven)` 传给 `pf_velocity`。
    1. 如正文那样运行 Anderson 的逆 SDE，并以 Heun 步运行逆时概率流
       ODE，都从 $q_T$ 出发，对 $T \in \{0.25, 0.5, 1, 2, 3\}$ 取步长
       $\Delta t = 0.005$。记录满足 $x < 0$ 的样本比例，其目标是
       $0.8$。$T = 3$ 的 SDE 就是正文的那次运行。
    1. Anderson 的定理对整个过程成立：从 $X_T = y$ 出发，逆 SDE 产生
       $X_0 \sim p(x_0 \mid x_T = y)$。用它把 SDE 的左模态质量预测为
       $y \sim q_T$ 上 $p_T$ 的某个责任的期望
       （:eqref:`eq_mdl-dyn-mixture-score`）。对 ODE，利用其从 $x_T$ 到
       $x_0$ 的映射递增且把 $p_T$ 送到 $p_0$，由标准正态 CDF 以及 $p_T$
       与 $p_0$ 的 CDF 预测左模态质量。用求积法求值两个预测，并与测量比较。
    1. 设 $q_0$ 为采样器输出的律。用 :numref:`sec_mdl-tv-pinsker`
       的数据处理不等式证明 ODE 输出满足
       $D_{\textrm{KL}}(q_0 \| p_0) = D_{\textrm{KL}}(q_T \| p_T)$，
       而 SDE 输出满足
       $D_{\textrm{KL}}(q_0 \| p_0) \le D_{\textrm{KL}}(q_T \| p_T)$。
    1. 对每个 $T$ 用求积法计算 $D_{\textrm{KL}}(q_T \| p_T)$ 与 SDE 的
       $D_{\textrm{KL}}(q_0 \| p_0)$。后验 $p(x_0 \mid x_T = y)$ 是一个双分量高斯混合，其分量由练习
       :exref:`ex_mdl-fokker-planck-probability-flow-gaussian-reverse-step`a
       给出，所以 $q_0$ 是对 $y$ 的一维积分。在 $T = 1$ 时 SDE
       把失配缩小了多少倍？
    1. 在 $T = 1$ 时对族 :eqref:`eq_mdl-dyn-reverse-family` 中
       $\lambda \in \{0, 0.5, 1, 2\}$ 的采样器重复 (a)
       的测量。当前向视界 $T$ 必须很短时，你会用哪个采样器？在固定步长下，
       什么限制了 $\lambda$ 的大小？
   :exlabel:`ex_mdl-fokker-planck-probability-flow-prior-mismatch`

[Discussions](https://d2l.discourse.group/t/36839)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §38.5]{.kicker}

The Fokker–Planck Equation, Reverse SDEs, and Probability Flow<br>**marginal density PDE · score function · diffusion as transport · probability-flow ODE · Anderson time reversal**
:::
:::

::: {.slide title="100,000 条随机路径画出完全相同的直方图"}
[Motivation]{.kicker}

在 Ornstein–Uhlenbeck SDE $dX = -X\,dt + \sqrt{2}\,dW$ 之下，每一条单粒子路径都不可预测。然而从 $x_0 = 2$ 出发的 $100{,}000$ 个粒子在每次运行中都产生完全相同的钟形曲线直方图 $\mathcal{N}(2e^{-t}, 1 - e^{-2t})$：

@!fokker-planck-cloud-marginals

::: {.d2l-note}
**从随机路径到确定性密度：** 是哪个偏微分方程在移动 SDE 粒子云的边缘密度 $p_t(\mathbf{x})$？我们又如何能把这个密度演化从噪声倒放到数据？
:::
:::

::: {.slide title="向量微积分：散度、拉普拉斯算子与分部积分"}
[Mathematical Preliminaries]{.kicker}

把粒子平均值的 Itô 引理变成 $p_t(\mathbf{x})$ 的 PDE，依赖三个多元算子：

::: {.cols .vc}
::: {.col}
- **散度（$\nabla \cdot \mathbf{u} = \sum_{i=1}^d \partial_i u_i$）：** 单位体积的净流出（$\nabla\cdot(x_1, x_2) = 2$；纯旋转 $\nabla\cdot(-x_2, x_1) = 0$）。由**散度定理**，$\int_\Omega \nabla\cdot\mathbf{u}\,d\mathbf{x} = \oint_{\partial\Omega} \mathbf{u}\cdot\mathbf{n}\,dS$。
- **拉普拉斯算子（$\Delta \psi = \nabla \cdot \nabla \psi = \sum_{i=1}^d \partial_i^2 \psi$）：** 度量 $\psi(\mathbf{x})$ 低于其局部球面平均多少（$\bar{\psi}_r(\mathbf{x}) - \psi(\mathbf{x}) \approx \frac{r^2}{2d}\Delta\psi(\mathbf{x})$）。
- **分部积分：** 对在无穷远处衰减的场，移走 $\nabla\cdot$ 翻转符号一次，移走 $\Delta$ 翻转两次：
  $$\int \psi\,(\nabla\cdot\mathbf{u})\,d\mathbf{x} = -\int \nabla\psi \cdot \mathbf{u}\,d\mathbf{x}, \quad \int \psi\,\Delta p\,d\mathbf{x} = \int p\,\Delta\psi\,d\mathbf{x}$$
:::

::: {.col .fig}
![](../img/mdl-dyn-divergence-boxes.svg)
:::
:::
:::

::: {.slide title="推导 Fokker–Planck，I：凸起的期望演化"}
[Weak-Form Derivation]{.kicker}

锯齿状的 SDE 路径 $\mathbf{X}_t$ 没有时间导数，但任意光滑、紧支撑的检验函数（"凸起"）$\phi: \mathbb{R}^d \to \mathbb{R}$ 的期望 $\mathbb{E}[\phi(\mathbf{X}_t)]$ 对时间可微：

1. **应用多元 Itô 引理：** 沿 $d\mathbf{X} = \mathbf{f}(\mathbf{X}, t)\,dt + g(t)\,d\mathbf{W}$，$(dW)^2 = dt$ 修正加入 $\frac{1}{2}g(t)^2\Delta\phi$：
   $$d\phi(\mathbf{X}_t) = \left(\nabla\phi(\mathbf{X}_t) \cdot \mathbf{f}(\mathbf{X}_t, t) + \frac{1}{2}g(t)^2\,\Delta\phi(\mathbf{X}_t)\right)dt + g(t)\,\nabla\phi(\mathbf{X}_t) \cdot d\mathbf{W}_t$$
2. **对所有路径取期望：** 由于 Itô 积分均值为零（$\mathbb{E}[\int g\nabla\phi \cdot d\mathbf{W}] = 0$），随机项完全消失：
   $$\frac{d}{dt}\mathbb{E}\!\left[\phi(\mathbf{X}_t)\right] = \mathbb{E}\!\left[\nabla\phi(\mathbf{X}_t) \cdot \mathbf{f}(\mathbf{X}_t, t) + \frac{1}{2}g(t)^2\,\Delta\phi(\mathbf{X}_t)\right]$$
:::

::: {.slide title="推导 Fokker–Planck，II：分部积分"}
[The Density PDE]{.kicker}

::: {.cols .vc}
::: {.col}
通过分部积分把导数从检验凸起 $\phi(\mathbf{x})$ 移到 $p_t(\mathbf{x})$ 上，得到 **Fokker–Planck PDE**：

$$\partial_t p_t(\mathbf{x}) = -\nabla \cdot \big(\mathbf{f}(\mathbf{x}, t)\,p_t(\mathbf{x})\big) + \frac{1}{2}g(t)^2\,\Delta p_t(\mathbf{x})$$

- **两个相互竞争的算子：** 一阶**对流** $-\nabla\cdot(\mathbf{f}p_t)$ 沿漂移 $\mathbf{f}$ 输运质量，而二阶**扩散** $\tfrac12 g^2\Delta p_t$ 把峰抹向谷。
:::

::: {.col .fig}
@fig:ch38-dyn-fp-weak-derivation
:::
:::
:::

::: {.slide title="对流、扩散与热方程"}
[Physical Interpretation]{.kicker}

$\partial_t p_t = -\nabla\cdot(\mathbf{f}p_t) + \frac{1}{2}g(t)^2\Delta p_t$ 右边的每个算子以互补的方式重塑概率云：

- **对流（$-\nabla\cdot(\mathbf{f}p_t)$）：** 一阶确定性漂移输运。$\mathbf{f}$ 把更多概率质量带入小盒子而非带出之处，它抬升密度。
- **扩散（$\frac{1}{2}g(t)^2\Delta p_t$）：** 二阶拉普拉斯抹平，即密度层面上的 Itô $(dW)^2 = dt$ 修正。它压低峰（$\Delta p_t < 0$）并填补谷（$\Delta p_t > 0$）。
- **热方程（$\mathbf{f} = \mathbf{0}$）：** 关掉漂移即得 $\partial_t p_t = \frac{1}{2}g(t)^2\Delta p_t$。任何各向同性高斯 $\mathcal{N}(\mathbf{m}, v_t\mathbf{I})$ 都满足它，方差线性增长 $v_t = v_0 + \int_0^t g(\tau)^2\,d\tau$（在 $x=0, t=1, g=1$ 处，$\partial_t p$ 与 $\frac{1}{2}\partial_{xx}p$ 都等于 $-\frac{1}{2\sqrt{2\pi}} \approx -0.1995$）。
:::

::: {.slide title="Ornstein–Uhlenbeck 的高斯矩 ODE"}
[Exact Moment Closure]{.kicker}

::: {.cols .vc}
::: {.col}
把高斯拟设 $p(x, t) = \mathcal{N}(x; m(t), v(t))$ 代入一维 OU Fokker–Planck PDE $\partial_t p = \theta\partial_x(xp) + \tfrac12 g^2\partial_{xx}p$，PDE 归结为两个标量 ODE：

$$\dot{m} = -\theta m, \qquad \dot{v} = g^2 - 2\theta v$$

- **平稳平衡（$\dot{m} = \dot{v} = 0$）：** 在 $m_\infty = 0$ 与 $v_\infty = \frac{g^2}{2\theta}$ 处，向内的漂移压缩处处抵消向外的拉普拉斯扩散。
:::

::: {.col .fig}
@fig:ch38-dyn-ou-moment-odes
:::
:::
:::

::: {.slide title="Fokker–Planck 的线性与混合边缘分布"}
[Bimodal Benchmark]{.kicker}

由于 Fokker–Planck PDE 对 $p_t$ 线性，高斯解 $p_0(x) = \sum_k w_k \mathcal{N}(x; \mu_k, v_{0,k})$ 的任何凸混合都按矩 ODE 逐分量独立演化：

$$p_0 = \frac{1}{2}\mathcal{N}(-2, 0.25) + \frac{1}{2}\mathcal{N}(2, 0.25) \;\xrightarrow{\text{OU }(\theta=1, g=\sqrt{2})}\; p_t = \frac{1}{2}\mathcal{N}\!\left(-2e^{-t}, 1 - 0.75e^{-2t}\right) + \frac{1}{2}\mathcal{N}\!\left(+2e^{-t}, 1 - 0.75e^{-2t}\right)$$

@!fokker-planck-ou-residual

::: {.d2l-note}
把空间网格从 $4{,}001$ 加密到 $8{,}001$ 个点，使中心差分 PDE 残差在每个时刻 $t$ 除以 $4.0\times$，证实二阶模板收敛于零。
:::
:::

::: {.slide title="Score 函数：指向对数密度的上坡方向"}
[The Score Field]{.kicker}

概率密度 $p_t(\mathbf{x})$ 的 **score** 是其对数密度关于状态 $\mathbf{x}$ 的梯度：

$$\mathbf{s}_t(\mathbf{x}) = \nabla_{\mathbf{x}}\log p_t(\mathbf{x}) = \frac{\nabla_{\mathbf{x}} p_t(\mathbf{x})}{p_t(\mathbf{x})}$$

::: {.cols .vc}
::: {.col}
- **高斯 score 是线性弹簧：** 对 $p(\mathbf{x}) = \mathcal{N}(\mathbf{x}; \boldsymbol{\mu}, v\mathbf{I})$，
  $$\nabla_{\mathbf{x}}\log p(\mathbf{x}) = -\frac{\mathbf{x} - \boldsymbol{\mu}}{v}$$
  以刚度 $1/v$ 把粒子拉向均值 $\boldsymbol{\mu}$。
- **临界点与尾部：** $\mathbf{s}_t(\mathbf{x}) = \mathbf{0}$ 位于 $p_t$ 的模态、局部极小与鞍点，而 $\|\mathbf{s}_t(\mathbf{x})\|$ 在低密度谷底与远尾部——$\log p_t$ 陡峭变化之处——最大。
:::

::: {.col .narrow}
![](../img/mdl-dyn-score-field.svg)
:::
:::
:::

::: {.slide title="高斯混合的闭式 Score"}
[Responsibility-Weighted Springs]{.kicker}

对混合 $p(x) = \sum_k w_k N_k(x)$（高斯分量 $N_k(x) = \mathcal{N}(x; \mu_k, v_k)$），对 $\log p(x)$ 求导即把 score 表达为各分量弹簧按后验权重的平均：

$$\nabla\log p(x) = \sum_{k} r_k(x)\left(-\frac{x - \mu_k}{v_k}\right), \qquad r_k(x) = \frac{w_k N_k(x)}{\sum_j w_j N_j(x)} = P(\text{component } k \mid x)$$

- **对称双模公式（$w_1 = w_2 = \frac{1}{2}$，$\mu_k = \pm\mu$，$v_k = v_0$）：** 责任化简为 logistic sigmoid，得到双曲正切 score：
  $$s_0(x) = \frac{\mu\tanh(\mu x / v_0) - x}{v_0} = 8\tanh(8x) - 4x \qquad (\mu = 2, v_0 = 0.25)$$
- **双峰判据：** 原点 $x = 0$ 处的斜率为 $s_0'(0) = \frac{\mu^2 - v_0}{v_0^2} = 60 > 0$（一个分隔两个 $\approx \pm 2$ 模态的密度极小点，条件是 $\mu^2 > v_0$；当 $\mu_t^2 \le v_t$ 时两模态合并为一）。
:::

::: {.slide title="验证混合 Score 及其谷底几何"}
[Numerical Verification]{.kicker}

把一般的 softmax-责任 score `score_t(x, 0)` 与解析的 `tanh` 公式比较，证实机器精度上一致，并凸显横跨中央谷底的陡峭回复力：

@!fokker-planck-mixture-score
:::

::: {.slide title="概率的守恒与连续性方程"}
[Deterministic Transport]{.kicker}

当粒子沿 ODE 速度场 $\dot{\mathbf{x}} = \mathbf{u}(\mathbf{x}, t)$ 确定性运动时，概率质量守恒。单位面积、单位时间穿过曲面的通量是**概率流** $\mathbf{j}(\mathbf{x}, t) = q_t(\mathbf{x})\mathbf{u}(\mathbf{x}, t)$：

::: {.cols .vc}
::: {.col}
- **积分质量平衡：** 由散度定理，任意区域 $\Omega$ 内概率的变化率等于负的净边界流出：
  $$\frac{d}{dt}\int_\Omega q_t\,d\mathbf{x} = -\oint_{\partial\Omega} \mathbf{j}\cdot\mathbf{n}\,dS = -\int_\Omega \nabla\cdot(q_t\mathbf{u})\,d\mathbf{x}$$
- **连续性方程：** 逐点守恒要求：
  $$\partial_t q_t + \nabla \cdot (q_t\,\mathbf{u}) = 0$$
- **沿特征线的对数密度：** 展开 $\nabla\cdot(q_t\mathbf{u}) = \mathbf{u}\cdot\nabla q_t + q_t\nabla\cdot\mathbf{u}$ 即恢复 Liouville 迹规则 $\frac{d}{dt}\log q_t(\mathbf{x}(t)) = -\nabla\cdot\mathbf{u}(\mathbf{x}(t), t)$。
:::

::: {.col .fig}
![](../img/mdl-dyn-fokker-planck-flux.svg)
:::
:::
:::

::: {.slide title="关键恒等式：把扩散改写为输运"}
[Bridging SDEs and ODEs]{.kicker}

::: {.cols .vc}
::: {.col}
用 $\nabla p_t = p_t\nabla\log p_t$ 把二阶拉普拉斯 $\tfrac12 g^2\Delta p_t$ 化成一阶输运散度：

$$\partial_t p_t + \nabla \cdot \big(p_t\,\mathbf{u}_t\big) = 0, \qquad \mathbf{u}_t(\mathbf{x}) = \mathbf{f}(\mathbf{x}, t) - \frac{1}{2}g(t)^2\,\nabla\log p_t(\mathbf{x})$$

- **概率流速度 $\mathbf{u}_t$：** 在边缘密度层面上，随机布朗踢动与把概率推下坡的确定性速度 $-\tfrac12 g^2\nabla\log p_t$ 作用完全相同。
:::

::: {.col .fig}
@fig:ch38-dyn-laplacian-to-score-flow
:::
:::
:::

::: {.slide title="算例：把热方程作为流来求解"}
[Outward Probability Flow]{.kicker}

考虑从 $p_0 = \mathcal{N}(0, v_0)$ 出发的纯布朗运动（$\mathbf{f} = \mathbf{0}, g = 1$），则 $p_t = \mathcal{N}(0, v_t)$，其中 $v_t = v_0 + t$，score 为 $\nabla\log p_t(x) = -x/v_t$：

::: {.cols .vc}
::: {.col}
- **向外的流速度：**
  $$u_t(x) = -\frac{1}{2}g^2\nabla\log p_t(x) = \frac{x}{2v_t} = \frac{x}{2(v_0 + t)}$$
- **精确的 ODE 轨迹：** 在 $\dot{x} = \frac{x}{2(v_0 + t)}$ 中分离变量，得到光滑、互不相交的射线：
  $$x(t) = x(0)\sqrt{\frac{v_0 + t}{v_0}}$$
- **同一方框图，不同路径：** 取 $v_0 = 1$、$t = 3$，ODE 把每个粒子确定性拉伸 $\sqrt{4} = 2\times$，与锯齿布朗路径的 $\mathcal{N}(0, 4)$ 边缘分布吻合。
:::

::: {.col .fig}
![](../img/mdl-dyn-diffusion-outward-flow.svg)
:::
:::
:::

::: {.slide title="模拟热流：布朗踢动对 Heun ODE"}
[Numerical Verification]{.kicker}

从 $20{,}000$ 个抽样 $z \sim \mathcal{N}(0, 1)$ 出发，加入布朗增量 $\mathcal{N}(0, 3)$ 与用 Heun 方法积分 $\dot{x} = \frac{x}{2(1+t)}$，都在 $T = 3$ 产生 $\mathcal{N}(0, 2^2)$ 粒子云：

@!fokker-planck-diffusion-identity
:::

::: {.slide title="概率流 ODE：SDE 的确定性孪生"}
[Probability-Flow ODE]{.kicker}

对任意 SDE $d\mathbf{X} = \mathbf{f}(\mathbf{X}, t)\,dt + g(t)\,d\mathbf{W}$，以速度 $\mathbf{u}_t$ 定义 ODE 得到一个确定性过程，它与 SDE 在每个时刻 $t \in [0, T]$ 共享完全相同的边缘密度 $p_t(\mathbf{x})$：

$$\frac{d\mathbf{x}}{dt} = \mathbf{u}_t(\mathbf{x}) = \mathbf{f}(\mathbf{x}, t) - \frac{1}{2}g(t)^2\,\nabla_{\mathbf{x}}\log p_t(\mathbf{x})$$

- **为什么边缘分布一致：** 由于 $\mathbf{u}_t$ 满足 $\partial_t p_t + \nabla\cdot(p_t\mathbf{u}_t) = 0$，ODE 密度 $q_t$ 与 SDE 密度 $p_t$ 从 $q_0 = p_0$ 出发满足完全相同的连续性方程，所以 $\log q_t$ 与 $\log p_t$ 沿每条特征线轨迹以相同的速率 $-\nabla\cdot\mathbf{u}_t$ 变化。
- **精确的似然求值：** 把 Liouville 迹规则从 $0$ 积分到 $T$，任何一个基于 score 的扩散模型都变成一个连续归一化流：
  $$\log p_0(\mathbf{x}(0)) = \log p_T(\mathbf{x}(T)) + \int_0^T \nabla \cdot \mathbf{u}_t(\mathbf{x}(t))\,dt$$
:::

::: {.slide title="在混合分布上比较 SDE 与 PF-ODE 边缘分布"}
[Bimodal Evolution]{.kicker}

让 $20{,}000$ 个粒子从双峰混合 $p_0 = \frac{1}{2}\mathcal{N}(-2, 0.25) + \frac{1}{2}\mathcal{N}(2, 0.25)$ 出发，一路 OU SDE 用 Euler–Maruyama 演化，一路概率流 ODE 用 Heun 方法演化：

@!fokker-planck-pf-ode-overlay
:::

::: {.slide title="在混合分布上比较 SDE 与 PF-ODE 边缘分布（续）"}
[Bimodal Evolution]{.kicker}

::: {.d2l-note}
为什么 `KS(ODE)` 在每个 $t$ 都相同？在一维，ODE 流映射 $\Phi_t$ 严格递增，把真 CDF $F_0$ 映到 $F_t$，因此它搬运初始样本的经验分位数而不添加任何随机重采样噪声。
:::
:::

::: {.slide title="时间反演：按逆序访问前向边缘分布"}
[Generative Reversal]{.kicker}

前向 SDE 把数据 $p_0$ 抹成噪声 $p_T \approx \mathcal{N}(\mathbf{0}, \mathbf{I})$（在 $t^* \approx 0.78$ 处合并两个模态）。我们如何把过程从右往左运行（$t: T \to 0$）以从噪声生成数据？

![](../img/mdl-dyn-forward-reverse.svg)

- **为什么这里的倒放热流是可能的：** 从未知轮廓倒着求解原始热方程 $\partial_t p = \frac{1}{2}g^2\Delta p$ 是不适定的。但这里前向边缘分布 $p_t$ **已经固定**，其 score $\nabla\log p_t$ 恰好提供抵消抹平的上坡回复力。
:::

::: {.slide title="单个逆向步上的无穷小贝叶斯法则"}
[Deriving the Reverse Drift]{.kicker}

::: {.cols .vc}
::: {.col}
由贝叶斯法则，$p(\mathbf{x}_t = \mathbf{x} \mid \mathbf{x}_{t+\tau} = \mathbf{y}) \propto p(\mathbf{y} \mid \mathbf{x})\,p_t(\mathbf{x})$。展开 $\log p_t(\mathbf{x}) \approx \log p_t(\mathbf{y}) + (\mathbf{x} - \mathbf{y})\cdot\nabla\log p_t(\mathbf{y})$ 并在高斯指数上配方，会把反向均值移动 $+g^2\tau\nabla\log p_t(\mathbf{y})$，得到 **Anderson 的逆时 SDE**（$t : T \to 0$）：

$$d\mathbf{X} = \Big[\mathbf{f}(\mathbf{X}, t) - g(t)^2\,\nabla_{\mathbf{x}}\log p_t(\mathbf{X})\Big]\,dt + g(t)\,d\bar{\mathbf{W}}$$
:::

::: {.col .fig}
@fig:ch38-dyn-anderson-bayes-tilt
:::
:::
:::

::: {.slide title="Anderson 的逆时 SDE 与因子二"}
[Reverse-Time Diffusion]{.kicker}

取连续极限 $\tau \to 0$ 得到 **Anderson 的逆时 SDE**，从 $t = T$ 向下积分到 $t = 0$：

$$d\mathbf{X} = \Big[\mathbf{f}(\mathbf{X}, t) - g(t)^2\,\nabla_{\mathbf{x}}\log p_t(\mathbf{X})\Big]\,dt + g(t)\,d\bar{\mathbf{W}}$$

- **前向时钟倒放（$\bar{t} = T - t \in [0, T]$）：** 在 $\bar{t}$ 中向前步进（$d\bar{t} = -dt > 0$）把确定性漂移变号，同时保持噪声幅度 $g$：
  $$d\mathbf{Y}_{\bar{t}} = \Big[-\mathbf{f}(\mathbf{Y}_{\bar{t}}, T - \bar{t}) + g(T - \bar{t})^2\,\nabla\log p_{T-\bar{t}}(\mathbf{Y}_{\bar{t}})\Big]\,d\bar{t} + g(T - \bar{t})\,d\mathbf{W}_{\bar{t}}$$
- **平稳 OU 的检验（$p_t \equiv \mathcal{N}(0, 1)$，$f = -x$，$g = \sqrt{2}$，$s_t = -x$）：**
  - **概率流 ODE：** $u_t(x) = f - \frac{1}{2}g^2 s_t = -x - 1(-x) = 0$（粒子原地不动）。
  - **反向时钟中的逆 SDE：** 漂移为 $-f + g^2 s_t = +x + 2(-x) = -x$，噪声为 $\sqrt{2}$（平稳 OU 就是它自己的时间反演）。若只有 $\frac{1}{2}g^2$，反向漂移将为 $0$，粒子云会像纯布朗运动一样爆炸。
:::

::: {.slide title="共享边缘分布的 λ 族逆采样器"}
[Unifying ODE and SDE Samplers]{.kicker}

为什么逆 SDE 带有**两倍**于概率流 ODE 的 score 修正（$g^2\nabla\log p_t$ 对 $\frac{1}{2}g^2\nabla\log p_t$）？两者同属一个带单参数的逆向过程族，噪声幅度为 $\lambda g$（$\lambda \ge 0$）：

::: {.cols .vc}
::: {.col}
- **逆过程族漂移（$t: T \to 0$）：**
  $$\mathbf{b}_\lambda(\mathbf{x}, t) = \mathbf{f}(\mathbf{x}, t) - \frac{1 + \lambda^2}{2}g(t)^2\,\nabla\log p_t(\mathbf{x})$$
- **为什么需要两半：** 在反向时钟 $\bar{t} = T - t$ 中，第一个 $+\frac{1}{2}g^2\nabla\log p_t$ 抵消前向的 Fokker–Planck 抹平（$\lambda = 0$，即**概率流 ODE**）。注入逆向噪声 $\lambda g\,d\mathbf{W}_{\bar{t}}$ 带来新的拉普拉斯抹平 $+\frac{\lambda^2}{2}g^2\Delta p_t$，需要额外一个 $+\frac{\lambda^2}{2}g^2\nabla\log p_t$ 上坡拉力来抵消（$\lambda = 1$，即 **Anderson 的逆 SDE**）。
:::

::: {.col .fig}
![](../img/mdl-dyn-lambda-family.svg)
:::
:::
:::

::: {.slide title="从对称噪声生成不对称模态"}
[Reverse-Time Sampling]{.kicker}

在**不对称**混合 $p_0 = 0.8\,\mathcal{N}(-2, 0.25) + 0.2\,\mathcal{N}(2, 0.25)$ 上，从对称先验噪声 $\mathcal{N}(0, 1)$ 出发 $20{,}000$ 个粒子，在 $T = 3$ 处沿 Anderson 的逆 SDE 一路积分到 $t = 0$：

@!fokker-planck-reverse-sde
:::

::: {.slide title="从对称噪声生成不对称模态（续）"}
[Reverse-Time Sampling]{.kicker}

- **Score 在何时分配 80% / 20% 的模态权重？**
  - **不在 $t = 0$：** 在每个模态内 $r_k(x) \in \{0, 1\}$，故 $s_0(x) \approx -(x \pm 2)/0.25$ 对混合权重 $(0.8, 0.2)$ 视而不见。
  - **不在 $t = 3$：** 两个分量在 $\mathcal{N}(0, 1)$ 附近重叠，它们的弹簧几乎重合。
  - **在中间噪声处（$t \approx 1$）：** 责任相等的分水岭 $x_t^* = \frac{v_t}{2m_t}\ln\frac{0.8}{0.2}$ 扫过 $+0.85$，在两峰分离之时把 $x \in (0, 0.85)$ 中的粒子引向更重的左模态。
:::

::: {.slide title="离散化偏差与 t = 0 附近的步长布置"}
[Where Solver Steps Matter Most]{.kicker}

对单个高斯模态 $\mathcal{N}(2, 0.25)$（真实宽度 $= 0.5$）追踪逆 Euler–Maruyama 的精确方差递推，可以在无蒙特卡洛噪声下隔离出离散化偏差：

@!mdl-fokker-planck-probability-flow-reverse-time-sampling-1

- **97% 的偏差来自 $t \le 0.5$：** 只在反向运行的最后六分之一（$t \in [0, 0.5]$）把步子加密 $10\times$，就把宽度超出量从 $0.0047$ 降到 $0.0006$。
- **两个叠加的原因：** (1) 反向漂移斜率 $\kappa_t = \theta - g^2/v_t$ 在 $t = 0$ 最陡（$1 - 2/0.25 = -7$，而 $t = T$ 附近是 $-1$）；(2) 大 $t$ 处的早期误差被后续每步的因子 $(1 + \kappa_t\Delta t)^2 < 1$ 收缩，而 $t = 0$ 附近的误差原样到达输出。
:::

::: {.slide title="概念检验：Fokker–Planck、Score 与时间反演"}
[Concept Check]{.kicker}

检验你对密度演化与逆时过程的理解：

1. **窄高斯的 score：** 对 $p(x) = \mathcal{N}(x; 3, 0.1^2)$，score $s(x) = \nabla_x \log p(x)$ 在 $x = 3.2$ 处是多少？它指向哪边？
2. **自定义逆向噪声（$\lambda = \sqrt{3}$）：** 若 $d\mathbf{X} = \mathbf{f}\,dt + g\,d\mathbf{W}$ 的逆时采样器注入幅度 $\sqrt{3}\,g$ 的噪声，它必须用怎样的漂移 $\mathbf{b}(\mathbf{x}, t)$ 才能保持精确的边缘分布 $p_t$？
3. **$t = T$ 处的先验失配：** 为什么 Anderson 的逆 SDE（$\lambda = 1$）在 $T = 3$ 时比确定性概率流 ODE（$\lambda = 0$）更准确地从 $\mathcal{N}(0, 1)$ 恢复 $0.8 / 0.2$ 的模态权重？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. $s(x) = -\frac{x - 3}{0.01} = -100(x - 3)$，故 $s(3.2) = -20$，强烈指向左边（回到模态 $\mu = 3$）。
2. 用 $\mathbf{b}_\lambda = \mathbf{f} - \frac{1+\lambda^2}{2}g^2\nabla\log p_t$ 与 $\lambda^2 = 3$ 得 $\mathbf{b}_{\sqrt{3}} = \mathbf{f} - 2g^2\nabla\log p_t$。
3. 在有限的 $T = 3$ 处，$p_T$ 的均值仍是 $-1.2e^{-3} \approx -0.06 \ne 0$。PF-ODE 是确定性双射，它把失配的 $\mathcal{N}(0, 1)$ 起点的精确 CDF 分位数一路保持到 $t = 0$；而逆 SDE 的噪声注入把初始先验失配混合并冲刷掉。
:::
:::

::: {.slide title="总结：Fokker–Planck、概率流与时间反演"}
[Key Takeaways]{.kicker}

| 方程 / 对象 | 数学形式 | 在生成建模中的角色 |
| :--- | :--- | :--- |
| **Fokker–Planck PDE** | $\partial_t p_t = -\nabla\cdot(\mathbf{f}p_t) + \frac{1}{2}g(t)^2\Delta p_t$ | SDE 边缘密度 $p_t(\mathbf{x})$ 的确定性演化 |
| **Score 函数** | $\mathbf{s}_t(\mathbf{x}) = \nabla_{\mathbf{x}}\log p_t(\mathbf{x}) = \frac{\nabla p_t(\mathbf{x})}{p_t(\mathbf{x})}$ | 指向对数密度的上坡方向；反演所需的唯一未知量 |
| **扩散即输运** | $\frac{1}{2}g^2\Delta p_t = \nabla\cdot\big(p_t \cdot \frac{1}{2}g^2\nabla\log p_t\big)$ | 把拉普拉斯抹平化成连续性速度 $-\frac{1}{2}g^2\mathbf{s}_t$ |
| **概率流 ODE** | $\dot{\mathbf{x}} = \mathbf{u}_t(\mathbf{x}) = \mathbf{f}(\mathbf{x}, t) - \frac{1}{2}g(t)^2\nabla\log p_t(\mathbf{x})$ | 共享全部 SDE 边缘分布 $p_t$ 的确定性孪生；给出精确似然 |
| **Anderson 的逆 SDE** | $d\mathbf{X} = \big[\mathbf{f}(\mathbf{X}, t) - g(t)^2\nabla\log p_t(\mathbf{X})\big]\,dt + g(t)\,d\bar{\mathbf{W}}$ | 从噪声 $p_T$ 生成数据 $p_0$；完整的 $g^2$ 抵消前向 + 逆向噪声 |
| **$\lambda$ 采样器族** | 漂移 $\mathbf{f} - \frac{1+\lambda^2}{2}g^2\nabla\log p_t$，噪声 $\lambda g$ | 在确定性 ODE（$\lambda=0$）与逆 SDE（$\lambda=1$）之间插值 |
:::











