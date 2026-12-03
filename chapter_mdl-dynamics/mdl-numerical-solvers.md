# 数值求解器
:label:`sec_mdl-euler-runge-kutta`

任何训练过网络的人都见过这样的情形：因为学习率太大，一轮训练直接爆炸了。人们很容易把责任推给损失面——它有着尖锐的山谷和平台。然而同样的事情在最简单的损失上也会发生。在碗状损失 $\mathcal L(x)=25x^2$ 上，梯度下降的迭代步是 $x\leftarrow x-\eta\cdot 50x$，只要学习率超过 $\eta=0.04$，迭代就会无界增长，尽管这个碗只有一个极小点，毫无困难之处。如果损失不是问题所在，那问题出在哪里？

答案来自一门更古老的学科。梯度下降是微分方程 $\dot x=-50x$ 的逐步求解过程，这个方程说的是：以正比于斜率的速度向山下移动。这正是 :numref:`sec_mdl-odes-solvers` 中求解过的衰减方程，快了五十倍，而它的精确解 $x(t)=e^{-50t}x_0$ 从任何起点出发都衰减到零。Euler 在 1768 年提出，沿着箭头前进一小段时间 $h$ 再重新读一次箭头，以此来求解这样的方程，而学习率扮演的正是 $h$ 的角色。每一步将 $x$ 乘以 $1-50h$。取 $h=0.01$ 时这个因子是 $0.5$，计算出的解像真解一样衰减。取 $h=0.05$ 时它是 $-1.5$，而精确因子是 $e^{-2.5}=0.08$，于是计算出的解翻转符号并增长。方程是稳定的；步子不是。上一节中，一个方程的特征值决定了它的精确运动。这里，同样的特征值决定了多大的步子能跟上这个运动。

深度学习在一切迈步之处都会遇到方程与其步子之间的这道鸿沟：在梯度下降中（:numref:`sec_gd`），在残差网络的各层中（:numref:`sec_resnet`），在扩散模型与流匹配模型的采样器中（:numref:`sec_diffusion-samplers`）。采样器每一步都要对网络求值一两次，因此步数决定了生成一张图像的代价。

三个问题决定了一个逐步求解的方法价值几何。它离真解有多远？同样的工作量如何让它偏得更少？一步可以迈多大，误差才会增长而不是消亡？事实证明，一个对象可以同时回答这三个问题：一步将解乘上的那个因子，对碗上的 Euler 法来说就是 $1-50h$。在本章末尾，我们会回到梯度下降，并追问一个更好的求解器能为训练做些什么。

```{.python .input #mdl-numerical-solvers-imports}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #mdl-numerical-solvers-imports}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #mdl-numerical-solvers-imports}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #mdl-numerical-solvers-imports}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 前向欧拉法

一条轨迹是它的起点加上沿途累积的速度。在一小步之内，Euler 的提议是最粗糙的一种：假装速度保持它在起点处的取值。让我们先在一个答案已知的方程上看看这样做的效果。

取 $\dot x=x$，从 $x_0=1$ 积分到 $T=1$，答案是 $e=2.718$。把区间分成 $n$ 个长度为 $h=1/n$ 的小步，每一步都以其起点处的速度前进：$x\leftarrow x+hx=(1+1/n)x$。$n$ 步之后，$x_n=(1+1/n)^n$。这正是一美元按 100% 年利率、每年复利 $n$ 次的终值：

| $n$ | 1 | 2 | 4 | 8 | 16 | 32 | 365 |
|---|---|---|---|---|---|---|---|
| $(1+1/n)^n$ | 2.000 | 2.250 | 2.441 | 2.566 | 2.638 | 2.677 | 2.7146 |
| 误差 | 0.718 | 0.468 | 0.277 | 0.153 | 0.080 | 0.041 | 0.0037 |

相邻误差的比值是 $1.53,1.69,1.82,1.90,1.95$：步数翻倍越来越接近把误差减半。即使按天复利，也比 $e$ 美元差了超过三分之一美分。

我们以前遇到过这个缓慢的极限。:numref:`sec_mdl-odes-solvers` 中的复合 $(\mathbf I+t\mathbf A/n)^n$ 在有名无实之前就是 Euler 方法：$n$ 个长度为 $t/n$ 的步子沿着线性场前进。那里得到的展开式
$(1+\lambda t/n)^n\approx e^{\lambda t}\bigl(1-\tfrac{(\lambda t)^2}{2n}\bigr)$
在 $\lambda t=1$ 时给出了那个美元的误差。它约为 $e/(2n)=1.36\,h$。与 $h$ 成正比的误差，正是我们即将称为一阶的东西。

对一般的场 $\mathbf f(\mathbf x,t)$，取步长 $h$ 和网格
$t_n = nh$（从现在起 $n$ 数的是迄今已走的步数），
**前向欧拉法**（forward Euler）是

$$
\mathbf{x}_{n+1} = \mathbf{x}_n + h\, \mathbf{f}(\mathbf{x}_n, t_n) .
$$
:eqlabel:`eq_mdl-ode-euler-update`

该方法在当前点处沿箭头前进时间 $h$，然后重新读一次场。等价地，它是真解的泰勒展开在去掉线性项之后的部分，单步误差就是被丢掉的第一项。如果沿解有 $\|\ddot{\mathbf{x}}(t)\| \le M$，那么

$$
\mathbf{x}(t_{n+1}) = \mathbf{x}(t_n) + h\,\mathbf{f}(\mathbf{x}(t_n), t_n) + \mathbf{r}_n,
\qquad
\|\mathbf{r}_n\| \le \tfrac{M h^2}{2}.
$$

余项 $\mathbf r_n$ 是**局部误差**（local error）：一步从真解上出发时损失的东西。我们想知道的是**全局误差**（global error）：走过全部步数、到达固定终点 $T$ 时与真解的距离。$h^2$ 量级的局部误差并不会给出 $h^2$ 量级的全局误差。到达 $T$ 需要走 $T/h$ 步，它们的局部误差会累积，而且每一步还可能放大已经犯下的误差。一个 $h$ 的幂次就这样丢失了。证明很短，而它的结构比它的常数更重要。

**命题（Euler 法以 1 阶收敛）。** *设 $\mathbf{f}$ 关于 $\mathbf{x}$ 是 $L$-Lipschitz 的，即对一切 $\mathbf x$、$\mathbf y$ 和 $t$ 有
$\|\mathbf f(\mathbf x,t)-\mathbf f(\mathbf y,t)\|\le L\|\mathbf x-\mathbf y\|$，
并设 $\dot{\mathbf x}=\mathbf f(\mathbf x,t)$ 从 $\mathbf x(0)=\mathbf x_0$ 出发的解在 $[0, T]$ 上满足 $\|\ddot{\mathbf{x}}(t)\| \le M$。那么从同一出点出发的 Euler 迭代 :eqref:`eq_mdl-ode-euler-update` 满足*

$$
\max_{n \le T/h} \|\mathbf{x}_n - \mathbf{x}(t_n)\|
\;\le\; \frac{M h}{2L}\left(e^{LT} - 1\right)
\;=\; O(h).
$$

**证明。**令 $\varepsilon_n = \|\mathbf{x}_n - \mathbf{x}(t_n)\|$，并从更新式
:eqref:`eq_mdl-ode-euler-update` 中减去上面的泰勒恒等式：

$$
\begin{aligned}
\varepsilon_{n+1}
&\le \underbrace{\|\mathbf{x}_n - \mathbf{x}(t_n)\| + h\,\|\mathbf{f}(\mathbf{x}_n, t_n) - \mathbf{f}(\mathbf{x}(t_n), t_n)\|}_{\le\, (1 + hL)\, \varepsilon_n \textrm{ by Lipschitz}} \\
&\quad + \underbrace{\|\mathbf{r}_n\|}_{\le\, Mh^2/2} .
\end{aligned}
$$

每一步把已有误差至多乘上 $1 + hL$，再加至多 $Mh^2/2$。从 $\varepsilon_0 = 0$ 出发展开递推，就把一个几何级数求了和：

$$
\varepsilon_n \le \frac{Mh^2}{2} \sum_{j=0}^{n-1} (1 + hL)^j
= \frac{Mh^2}{2} \cdot \frac{(1 + hL)^n - 1}{hL}
\le \frac{Mh}{2L}\left(e^{LT} - 1\right),
$$

其中用到 $(1 + hL)^n \le e^{nhL} \le e^{LT}$。$\blacksquare$

对 $[0,1]$ 上的 $\dot x=x$，有 $M=\max|\ddot x|=e$、$L=1$，于是界为 $\tfrac e2(e-1)h=2.3\,h$，对比真实误差 $1.36\,h$：阶是对的，常数偏悲观。这个界的结构对每个求解器都会重现。每步 $h^{p+1}$ 量级的局部误差，在 $T/h$ 步之后变成 $h^p$ 量级的全局误差，并被因子 $e^{LT}$ 放大，这个因子衡量动力学把旧错误放大的强度。全局误差为 $h^p$ 量级的方法称为有**阶**（order）$p$；Euler 法的阶是 $1$。

因子 $e^{LT}$ 是粗糙的部分。常数 $L$ 只记录场有多陡，而不记录它朝哪个方向倾斜，因此这个界无法区分一个把轨迹推开的场和一个把轨迹拉拢的场。对 $[0,1]$ 上碗的方程 $\dot x=-50x$，这个因子是 $e^{50}\approx5\times10^{21}$，对计算机能取的任何步长都毫无用处，尽管小步能很好地跟上衰减。收缩型场需要属于它自己的分析，我们在提高阶数之后再来谈它。

## Runge--Kutta 方法

Euler 法在迈步的一开始就认定了斜率，而轨迹却在偏离它。Runge--Kutta 方法则在步内的一些点上测量斜率，再把测量结果组合起来。:numref:`fig_mdl-dyn-solver-geometry` 展示了在 $\dot x=x$ 上从 $x=1$ 出发、步长 $h=1$ 的一步。

![在 $\dot x=x$ 上从 $x=1$ 出发、步长 $h=1$ 的一步。(a) Euler 法沿着起始斜率前进，落在 $2$。(b) 中点法走半步只是为了测量那里的斜率 $1.5$，然后落在 $2.5$。(c) RK4 测量四个斜率 $1$、$1.5$、$1.75$ 和 $2.75$，用权重 $\tfrac16(1,2,2,1)$ 对它们取平均，落在 $2.708$；精确值是 $e=2.718$。](../img/mdl-dyn-solver-geometry.svg)
:label:`fig_mdl-dyn-solver-geometry`

### 中点法、Heun 法与 RK4

最简单的改进是**中点法**（midpoint method）：先走半个 Euler 步只为测量那里的斜率，然后用那个斜率走真正的一步。记 $\mathbf f(\mathbf x)$ 为不依赖于时间的场，则它是
$\mathbf{x}_{n+1} = \mathbf{x}_n + h\,\mathbf{f}\!\left(\mathbf{x}_n + \tfrac{h}{2}\mathbf{f}(\mathbf{x}_n)\right)$。
一维情形下的一行泰勒展开说明了它为什么有帮助：

$$
x + h f\!\left(x + \tfrac{h}{2} f(x)\right)
= x + h f + \tfrac{h^2}{2} f' f + O(h^3).
$$

真解的展开是 $x(t+h) = x + h\dot{x} + \tfrac{h^2}{2}\ddot{x} + O(h^3)$，
其中 $\ddot{x} = \tfrac{d}{dt} f(x(t)) = f' f$，所以 $h^2$ 项现在是对的，而不是缺失的。局部误差是 $O(h^3)$，全局阶为 $2$，代价是每步两次场求值。

中点法把它的第一次求值花在半个试探步上。**Heun 法**（Heun's method）改为走一个完整的试探 Euler 步，并对步的两端处的斜率取平均：

$$
\mathbf{x}_{n+1} = \mathbf{x}_n + \tfrac{h}{2}\Bigl[\mathbf{f}(\mathbf{x}_n) + \mathbf{f}\bigl(\mathbf{x}_n + h\,\mathbf{f}(\mathbf{x}_n)\bigr)\Bigr] .
$$
:eqlabel:`eq_mdl-ode-heun-update`

如果中点法对应于积分的中点法则，那么这就是梯形法则。同一行泰勒展开给它同样的阶 $2$，同样是两次求值。两者之中值得记住的是 Heun 法，因为许多扩散采样器用的正是它（:numref:`sec_diffusion-samplers`）。

四次斜率测量给出科学计算中标准的通用方法，**经典 Runge--Kutta（RK4）**，它可以追溯到 Kutta 在 1901 年的工作：

$$
\begin{aligned}
\mathbf{k}_1 &= \mathbf{f}(\mathbf{x}_n,\, t_n), \\
\mathbf{k}_2 &= \mathbf{f}(\mathbf{x}_n + \tfrac{h}{2}\mathbf{k}_1,\, t_n + \tfrac{h}{2}), \\
\mathbf{k}_3 &= \mathbf{f}(\mathbf{x}_n + \tfrac{h}{2}\mathbf{k}_2,\, t_n + \tfrac{h}{2}), \\
\mathbf{k}_4 &= \mathbf{f}(\mathbf{x}_n + h\,\mathbf{k}_3,\, t_n + h), \\
\mathbf{x}_{n+1} &= \mathbf{x}_n + \tfrac{h}{6}\left(\mathbf{k}_1 + 2\mathbf{k}_2 + 2\mathbf{k}_3 + \mathbf{k}_4\right).
\end{aligned}
$$
:eqlabel:`eq_mdl-ode-rk4-update`

更新式对四次斜率测量取平均，给中点处的两次加权两倍。这些正是 Simpson 公式
$\int_a^b g \approx \tfrac{b-a}{6}\bigl(g(a) + 4g(\tfrac{a+b}{2}) + g(b)\bigr)$
的权重——它对三次多项式精确——只是把中点的份额分给了两次测量。

### 稳定性函数

为什么是 4 阶？在非线性场上，答案需要一整次泰勒展开。但在线性场上，一次计算就能回答。考虑标量方程 $\dot y=\lambda y$，$\lambda$ 取实数或复数。它被称为*测试方程*（test equation），并同时代表每一个线性场：$\dot{\mathbf x}=\mathbf A\mathbf x$ 的每个模态都服从它，其中 $\lambda$ 是 $\mathbf A$ 的一个特征值（:numref:`sec_mdl-odes-solvers`）。它的真解在时间 $h$ 内获得因子 $e^{h\lambda}$。每种方法每步把 $y$ 乘以一个关于 $z=h\lambda$ 的固定函数，我们可以拿这个函数与 $e^z$ 比较。

**命题（稳定性函数）。***在测试方程上，取 $z=h\lambda$，每种方法的一步把 $y$ 乘以它的**稳定性函数**（stability function）$R(z)$：*

$$
\begin{aligned}
R_{\textrm{Euler}}(z) &= 1+z, \qquad
R_{\textrm{mid}}(z) = R_{\textrm{Heun}}(z) = 1+z+\frac{z^2}{2}, \\
R_{\textrm{RK4}}(z) &= 1+z+\frac{z^2}{2}+\frac{z^3}{6}+\frac{z^4}{24}.
\end{aligned}
$$
:eqlabel:`eq_mdl-ode-stability-function`

**证明。**对 RK4，四次测量是 $k_1=\lambda y$、
$k_2=\lambda y(1+\tfrac z2)$、
$k_3=\lambda y(1+\tfrac z2+\tfrac{z^2}4)$ 和
$k_4=\lambda y(1+z+\tfrac{z^2}2+\tfrac{z^3}4)$，每一个都由代入前一个得到。更新式是
$y+\tfrac z6\left(6+3z+z^2+\tfrac{z^3}4\right)y$，即所断言的多项式乘以 $y$。对 Euler 法是 $y+zy$。对中点法是
$y+h\lambda(y+\tfrac z2y)$，对 Heun 法是 $y+\tfrac z2(y+(1+z)y)$；二者都是
$(1+z+\tfrac{z^2}2)y$。$\blacksquare$

每个 $R$ 都是精确因子 $e^z$ 的泰勒多项式，在该方法的阶数处截断。对 RK4，$e^z-R_{\textrm{RK4}}(z)=z^5/120+O(z^6)$，所以在这个方程上单步误差为 $O(h^5)$，$T/h$ 步之后为 $O(h^4)$。对四次连续可微且关于 $\mathbf x$ Lipschitz 的非线性场，更长的泰勒匹配给出相同的阶：中点法和 Heun 法是 $2$ 阶，RK4 是 $4$ 阶 :cite:`Hairer.Norsett.Wanner.1993`。我们不证明这一点；四重嵌套求值的展开要占好几页，却教不会人什么东西。稳定性函数是本节值得记住的对象。它在 $z=0$ 附近多贴近 $e^z$，决定了一个方法的精度；它在远离零处变得多大，将决定哪些步长是稳定的。

### 等代价下的阶

剩下要做的是测量各方法的阶，并在相同的场求值次数下比较它们。在代码里，这个家族的两端各占几行，针对不依赖于时间的场 `f`。

```{.python .input #mdl-numerical-solvers-runge-kutta-methods-2}
def euler(f, x0, T, n):
    """Forward Euler: n steps of size h = T/n."""
    x, h = np.asarray(x0, dtype=float), T / n
    for _ in range(n):
        x = x + h * f(x)
    return x

def rk4(f, x0, T, n):
    """Classical Runge-Kutta: four slope measurements per step."""
    x, h = np.asarray(x0, dtype=float), T / n
    for _ in range(n):
        k1 = f(x)
        k2 = f(x + 0.5 * h * k1)
        k3 = f(x + 0.5 * h * k2)
        k4 = f(x + h * k3)
        x = x + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
    return x
```

在双对数坐标下，$\textrm{error} \approx C h^p$ 是一条斜率为 $p$ 的直线，所以测得的斜率应当是 $1$ 和 $4$。我们在 :numref:`fig_mdl-dyn-ode-field` 的螺旋线
$\dot{\mathbf x}=\mathbf A\mathbf x$（特征值 $-0.5\pm\mathrm i$）上检验这一点。它上面的一点在以单位速率转身的同时以速率 $\tfrac12$ 损失长度，所以从 $\mathbf x_0=(2,0)$ 出发，$T=2$ 时的精确状态是 $e^{-1}(2\cos 2,\,2\sin 2)=(-0.306,\,0.669)$，长度 $0.736$（:numref:`sec_mdl-odes-solvers`）。

```{.python .input #mdl-numerical-solvers-runge-kutta-methods-1}
A = np.array([[-0.5, -1.0], [1.0, -0.5]])      # the spiral, eigenvalues -0.5 +- i
x0, T = np.array([2.0, 0.0]), 2.0
x_true = np.exp(-1) * np.array([2 * np.cos(2), 2 * np.sin(2)])  # e^{AT} x0
```

在线性场上，我们不但能预测斜率，还能预测常数。在螺旋线上，两个求解器的任何一步都是一次旋转与一次缩放的复合，正如精确运动一样。因此一个求解器若在每个模态里把因子差了某个比例，它对真终点的长度 $0.736$ 也就差同样的比例。对 Euler 法，这个比例就是前面为复利找到的那个，$|\lambda T|^2/(2n)$。这里 $|\lambda T|^2=5$，所以 Euler 应该偏差长度的 $2.5/n$，即 $1.84/n$。

对 RK4，这个比例来自稳定性函数。一步偏差比例 $|z|^5/120$，其中 $|z|=|\lambda T|/n=\sqrt5/n$，而 $n$ 步的误差相加。总和是长度的 $5^{5/2}/(120\,n^4)$，即 $0.343/n^4$。下面的代码单元把步数减半六次，从 $8$ 步到 $512$ 步。

```{.python .input #odes-solvers-euler-rk4-order}
f = lambda x: A @ x                            # the spiral field
ns = 2 ** np.arange(3, 10)                     # 8, 16, ..., 512 steps
hs = T / ns
err_eu = np.array([np.linalg.norm(euler(f, x0, T, n) - x_true) for n in ns])
err_rk = np.array([np.linalg.norm(rk4(f, x0, T, n) - x_true) for n in ns])
print('measured slope, Euler:', f'{np.polyfit(np.log(hs), np.log(err_eu), 1)[0]:.3f}')
print('measured slope, RK4  :', f'{np.polyfit(np.log(hs), np.log(err_rk), 1)[0]:.3f}')
print(f'error at 512 steps: Euler {err_eu[-1]:.1e}, RK4 {err_rk[-1]:.1e}')
print('RK4 with 128 steps (the same 512 evaluations):',
      f'{np.linalg.norm(rk4(f, x0, T, 128) - x_true):.1e}')
d2l.plot(hs, [err_eu, err_rk, err_eu[-1] * (hs / hs[-1]),
              err_rk[-1] * (hs / hs[-1]) ** 4],
         'step size h', 'global error at T', xscale='log', yscale='log',
         legend=['Euler', 'RK4', 'slope 1', 'slope 4'])
```

拟合出的斜率是 $1.04$ 和 $4.02$，比 $1$ 和 $4$ 略高，因为拟合中包含了粗到 $h=0.25$ 的步长，那里展开式的后几项仍然可观。在 $512$ 步时误差为 $3.6\times10^{-3}$ 和 $5.0\times10^{-12}$，正是 $1.84/n$ 和 $0.343/n^4$ 所预测的。不过斜率掩盖了代价。RK4 每步要读场四次，所以公平的比较应当给它四分之一的步数。在同样的 $512$ 次场求值下——即 $128$ 步——RK4 达到 $1.3\times10^{-9}$，比 Euler 低六个数量级。要赶上它，Euler 的规律 $1.84/n$ 需要超过十亿步。一般地，$p$ 阶方法要达到误差 $\varepsilon$，所需步数正比于 $\varepsilon^{-1/p}$。

实用的求解器还会在前进过程中自行选择步长。诸如 Dormand--Prince 这样的*嵌入式方法对*（embedded pair）用同一批求值计算 $4$ 阶和 $5$ 阶两个解，并取它们的差作为局部误差的估计
:cite:`Dormand.Prince.1980`。求解器在估计大的地方缩短步长，在估计小的地方放长步长。习题
:exref:`ex_mdl-odes-solvers-adaptive-steps` 要你构造最简单的这类控制器。

所有这些方法每一步都从零开始，把前一步测得的斜率丢弃。*多步*（multistep）方法则把它们保留下来。最简单的，两步 **Adams--Bashforth 方法**，每步只读一次场，并从最近两次读数外推：

$$
\mathbf{x}_{n+1} = \mathbf{x}_n + h\Bigl[\tfrac32\,\mathbf{f}(\mathbf{x}_n) - \tfrac12\,\mathbf{f}(\mathbf{x}_{n-1})\Bigr] .
$$
:eqlabel:`eq_mdl-ode-ab2-update`

方括号里的式子是
$\mathbf f(\mathbf x_n)+\tfrac12[\mathbf f(\mathbf x_n)-\mathbf f(\mathbf x_{n-1})]$，
即过两次读数的直线再多走半步。它是即将到来那一步中点处斜率的估计，所以这就是中点法，只是中点斜率来自记忆而非第二次求值：以 Euler 的代价得到 $2$ 阶。代价是丢了两样东西。第一步没有前驱，必须由单步方法完成；权重 $\tfrac32$ 和 $-\tfrac12$ 只对等步长成立，步长变化时必须重新计算。当一次求值意味着穿过一个大网络时，节省盖过了这两点，:numref:`sec_diffusion-samplers` 的多步采样器正是建立在这一步之上的。

## 刚性与隐式方法
:label:`sec_mdl-stiffness-implicit`

阶衡量的是步子小的时候有多准。稳定性问的则是另一个问题：许多步的误差会消亡还是会复利增长。对 Euler 法和 RK4，答案给步长封了顶，无论我们需要多少精度。

表现这个问题的最小系统有两个解耦的模态，
$\dot{\mathbf x}=\mathrm{diag}(-50,-1)\,\mathbf x$，从 $(1,1)$ 出发积分到
$T=1$。到那时，快模态已衰减到 $e^{-50}\approx10^{-22}$，慢模态则停在 $e^{-1}=0.368$。在 $t\approx0.1$ 之后只剩下慢模态，而 $h=0.1$ 的步子本可以很好地跟上它。然而快坐标正是开篇的方程 $\dot x=-50x$，Euler 法在积分的每一步都把它乘以 $1-50h$。当某些雅可比特征值相对于感兴趣的解变化的速率有很大的负实部时，这个系统就是**刚性的**（stiff）：一个早已消亡的模态仍然决定着步长。

哪些步长是被允许的？稳定性函数回答了这个问题。在测试方程 $\dot y=\lambda y$ 上——它的解当且仅当 $\operatorname{Re}\lambda<0$ 时衰减——一个方法在 $n$ 步之后把 $y_0$ 变成 $R(z)^ny_0$。因此计算出的模态当且仅当 $|R(z)|<1$ 时衰减。对前向欧拉法，这读作 $|1+z|<1$，而对实数 $\lambda<0$ 就是 $-2<h\lambda<0$，即

$$
h < \frac{2}{|\lambda|} .
$$

对开篇的碗，$2/|\lambda|=2/50=0.04$ 正是开篇迭代增长与否的那个学习率阈值。

在阈值之下，我们还得到了 Euler 法误差界所缺少的东西：对一个收缩场的分析。一步现在把已有误差乘以 $|1+h\lambda|<1$，而一般性的证明只能把这一因子界定在 $1+hL$。对 $h\le1/|\lambda|$，那个证明里的几何级数和保持在 $1/(h|\lambda|)$ 之下，于是界变成 $Mh/(2|\lambda|)$：旧界去掉了它的指数。对从 $x_0=1$ 出发的碗的方程，其中 $M=2500$，这是 $25\,h$，与真实误差相差不到三倍。

### 反向欧拉法

缩短步长是一条出路。另一条起初看起来很怪：用步子*终点*处的斜率来走 Euler 的步子，

$$
\mathbf{x}_{n+1} = \mathbf{x}_n + h\,\mathbf{f}(\mathbf{x}_{n+1}, t_{n+1}) .
$$

这就是**反向欧拉法**（backward Euler）。未知的 $\mathbf x_{n+1}$ 出现在等号两边，这是个麻烦，我们等到看过这个方法能成就什么之后再处理它。

**命题（反向欧拉法在任意步长下稳定）。***在 $\operatorname{Re}\lambda<0$ 的测试方程上，反向欧拉法的稳定性函数为 $R(z)=1/(1-z)$，且对每一个步长 $h>0$ 都有 $|R(z)|<1$。*

**证明。**一步是 $y_{n+1}=y_n+h\lambda y_{n+1}$，于是
$y_{n+1}=y_n/(1-z)$；当
$\operatorname{Re}z<0$ 时
$|1-z|\ge\operatorname{Re}(1-z)=1-\operatorname{Re}z>1$。$\blacksquare$

不用代数也能看出原因。前向欧拉法用它所站之处的斜率外推，而在陡峭的模态上，这个斜率若保持一个长步，会把它远远带过零点。反向欧拉法要找的是这样的点：它自身的斜率把我们引回现在所在之处。一个几乎衰减完的点几乎没有斜率，因此没有哪一步能长到过冲。

现在来处理那个麻烦：场在一个尚未已知的点处求值，于是每一步都是一个待解的方程——场是线性时是一个线性系统，否则是几次牛顿迭代（习题
:exref:`ex_mdl-odes-solvers-stiff-newton`）。这类方法被称为*隐式的*（implicit）；Euler 法和 RK4 用公式直接算出新状态，是*显式的*（explicit）。当显式方法的步长被稳定性而非精度所限定时，隐式一步的求解代价是值得的。

我们现在在五个步长下对双模态系统运行两种方法，反向欧拉法每步做一次线性求解。读者可以预测第一行：在 $h=0.1$ 时，前向欧拉法把快坐标乘以 $1-5=-4$，共十次。

```{.python .input #odes-solvers-stiffness-sweep}
def backward_euler_linear(A, x0, T, n):
    """Backward Euler on dx/dt = A x: solve (I - h A) x_new = x at each step."""
    x, h = np.asarray(x0, dtype=float), T / n
    for _ in range(n):
        x = np.linalg.solve(np.eye(len(x)) - h * A, x)
    return x

A_stiff = np.diag([-50.0, -1.0])               # one fast mode, one slow mode
x0_stiff = np.array([1.0, 1.0])
T = 1.0
print(f'exact at T = 1: fast {np.exp(-50):.1e}, slow {np.exp(-1):.4f}')
print(f'{"h":>5} {"fwd fast":>10} {"fwd slow":>9} {"bwd fast":>10} {"bwd slow":>9}')
for n in [10, 20, 25, 50, 100]:
    fwd = euler(lambda x: A_stiff @ x, x0_stiff, T, n)
    bwd = backward_euler_linear(A_stiff, x0_stiff, T, n)
    print(f'{T / n:5.2f} {fwd[0]:10.1e} {fwd[1]:9.4f} {bwd[0]:10.1e} {bwd[1]:9.4f}')
```

在 $h=0.1$ 时，两种方法的慢模态都在真值的 $5\%$ 左右（$0.349$ 和 $0.386$ 对 $0.368$），对许多用途已经足够准。但前向欧拉法给快分量的返回值是 $4^{10}\approx10^6$，而它的真值是 $10^{-22}$。在 $h=0.05$ 时，它的因子是开篇那个 $-1.5$，被应用二十次。在 $h=0.04$ 时因子是 $-1$，快分量每步翻转符号且永不收缩。（表中 $h=0.02$ 那行的零是精确的：那里 $1-50h=0$，一步就消灭了快模态。）前向欧拉法需要 $h<0.04$，而在这样的步长下它的慢模态早已达到约 $2\%$ 的精度。我们本想要 $5\%$，稳定性却让我们算了 $2\%$。

反向欧拉法在一切步长下都稳定。它的慢模态误差是一阶方法的 $O(h)$ 误差，所以稳定性并没有带来精度。

### 稳定域

前向欧拉法有步长上限，反向欧拉法没有。其他方法处在什么位置？一幅 $z$ 平面的图可以同时展示所有方法。一个方法的**稳定域**（stability region）是集合 $\{z:|R(z)|<1\}$，即它的更新式衰减的区域。如果一个方法的稳定域包含整个开的左半平面 $\operatorname{Re}z<0$，就称它是 **A-稳定的**（A-stable）：它让每一个衰减的模态衰减，无论步长多大 :cite:`Dahlquist.1963`。反向欧拉法是 A-稳定的，因为它的稳定域是围绕 $+1$ 的闭圆盘之外的一切。

:numref:`fig_mdl-dyn-stability-regions` 标出了这些例子。开篇的方程 $\dot x=-50x$ 上步长 $h=0.05$ 对应点 $z=-2.5$，在 Euler 的圆盘之外；$h=0.01$ 是 $z=-0.5$，在圆盘之内。螺旋线取 $\lambda=-0.5\pm\mathrm i$，给出 $|1+z|^2=(1-h/2)^2+h^2$，当且仅当 $h<0.8$ 时它低于 $1$；在 $h=0.8$ 处它的两个点 $-0.4\pm0.8\,\mathrm i$ 恰在圆上。纯旋转把 $z$ 放在虚轴上，而虚轴与 Euler 的圆盘只在原点相切，所以前向欧拉法让无阻尼振荡在一切步长下都增长（习题 :exref:`ex_mdl-odes-solvers-rotating-modes` 和
:exref:`ex_mdl-odes-solvers-symplectic-euler`）。:numref:`subsec_mdl-ode-driven-linear` 的精确步 $e^{z}$ 在整个左半平面上模小于一，这正是反向欧拉法所模仿、而前向欧拉法所不具备的行为。

![对测试方程 $\dot{y} = \lambda y$，复平面 $z = h\lambda$ 中的稳定域；衰减的模态位于左半平面。前向欧拉法只在圆盘 $\lvert 1 + z \rvert < 1$ 内衰减，其实轴截段为 $-2 < h\lambda < 0$；RK4 将它扩大为一个瓣状区域，在实轴上延伸到约 $-2.79$；反向欧拉法在除围绕 $+1$ 的圆盘之外的处处稳定，特别在整个左半平面上稳定，这就是 A-稳定性。图中标出的点是开篇方程的 $h=0.05$ 步、$h=0.01$ 步，以及 $h=0.8$ 处、恰在 Euler 圆盘边缘上的螺旋线。](../img/mdl-dyn-stability-regions.svg)
:label:`fig_mdl-dyn-stability-regions`

没有任何显式 Runge--Kutta 方法是 A-稳定的，无论它有多少个阶段。它的 $R$ 是一个多项式（习题 :exref:`ex_mdl-odes-solvers-rotating-modes`），而非常数的多项式当 $z$ 沿负实轴趋于无穷时会无界增长。因此更高的阶治不好刚性。RK4 的稳定域在实轴上止于 $z=-2.79$，即 $R_{\textrm{RK4}}(z)=1$ 的负根。在碗的方程上它允许 $h<2.79/50=0.056$，而 Euler 允许 $0.04$，且它每步要读场四次。这正是隐式方法被留给刚性场、而显式方法在其余场合是默认选择的原因。本书读者最常遇到的刚性场，是一个曲率在某些方向很大、在另一些方向很小的损失的梯度。

## 作为求解器的梯度下降
:label:`sec_mdl-gd-as-solver`

开篇处理的是一个坐标。有多个坐标时，同样的因子会对黑塞矩阵的每个特征值各出现一次。在损失 $\mathcal L$ 上沿负梯度方向连续下行，就是**梯度流**（gradient flow）

$$
\dot{\mathbf{x}} = -\nabla \mathcal L(\mathbf{x}),
$$

这个场在 $\mathcal L$ 的临界点处为零，且沿着它的轨迹损失只会下降：
$\tfrac{d}{dt}\mathcal L(\mathbf{x}(t)) = \nabla \mathcal L^\top \dot{\mathbf{x}} = -\|\nabla \mathcal L\|^2 \le 0$。
学习率为 $\eta$ 的梯度下降，
$\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\, \nabla \mathcal L(\mathbf{x}_k)$，
就是在这一流上以 $h = \eta$ 作前向欧拉法 :eqref:`eq_mdl-ode-euler-update`。

:numref:`sec_mdl-gradient-based-optimization` 推导了黑塞矩阵为 $\mathbf H$ 的二次型上的学习率上限 $\eta<2/\lambda_{\max}(\mathbf H)$，并研究了这个上限之下的收敛速度。我们不重复速度的研究。但这个上限我们要再推导一次，只用三支箭头，因为这条路径正是求解器视角的增益所在。记
$\boldsymbol\delta=\mathbf x-\mathbf x^\star$ 为到一个黑塞矩阵为 $\mathbf H$ 的极小点 $\mathbf x^\star$ 的位移。在极小点附近流是线性的，$\mathbf H$ 的每个特征值 $\lambda_i$ 成为一个以速率 $-\lambda_i$ 衰减的模态，是测试方程的一个副本：

$$
\begin{aligned}
\dot{\mathbf{x}} = -\nabla \mathcal L(\mathbf{x})
\;\;&\xrightarrow{\textrm{linearize}}\;\;
\dot{\boldsymbol{\delta}} = -\mathbf H\boldsymbol{\delta} \\
&\xrightarrow{\textrm{Euler}, \, h = \eta}\;\;
\boldsymbol{\delta}_{k+1} = (\mathbf I - \eta \mathbf H)\,\boldsymbol{\delta}_k
\;\;\xrightarrow{\textrm{stability}}\;\;
\eta < \frac{2}{\lambda_{\max}(\mathbf H)} .
\end{aligned}
$$

于是学习率上限就是 Euler 稳定性圆盘的边界，由最陡的模态在 $z=-\eta\lambda_{\max}=-2$ 处触及。第一支箭头假定黑塞矩阵固定，所以这个上限是关于二次型的论断。在一个网络上，黑塞矩阵在训练过程中移动，超过上限的运行往往不会爆炸：它的最大特征值会回落到 $2/\eta$ 附近，损失长期仍在下降，尽管不是每一步都如此（:numref:`subsec_mdl-edge-of-stability`）。

如果这个解读是对的，那么上限来自 Euler 方法，而另一个求解器应当有另一个上限。让我们在 :numref:`sec_mdl-gradient-based-optimization` 扫描学习率的那条山谷上检验这个预言：
$\mathcal L(\mathbf x)=\tfrac12\mathbf x^\top\mathbf H\mathbf x$，其中
$\mathbf H=\mathrm{diag}(10,1)$（那一节把平的坐标列在前面）。它的梯度流 $\dot{\mathbf x}=-\mathbf H\mathbf x$ 有一个速率 $-10$ 的陡模态和一个速率 $-1$ 的平模态。从 $(1,1)$ 出发，我们用三个求解器各走 $100$ 个大小为 $\eta$ 的步子。前向欧拉法就是梯度下降，上限在 $2/10=0.2$。RK4 每步读梯度四次，由于它的稳定域在实轴上延伸到 $-2.79$（:numref:`fig_mdl-dyn-stability-regions`），它的上限应当是 $0.279$。反向欧拉法
$\mathbf x_{k+1}=(\mathbf I+\eta\mathbf H)^{-1}\mathbf x_k$ 则应当没有上限。对每次运行，代码单元打印一步把两个模态各乘上的因子 $R(-10\eta)$ 和 $R(-\eta)$，以及 $100$ 步之后迭代点的长度。这些因子是通过把一步作用在单位矩阵上测得的。

```{.python .input #mdl-odes-solvers-gradient-descent-is-a-solver}
H = np.diag([10.0, 1.0])                       # Hessian of L(x) = x^T H x / 2
flow = lambda x: -H @ x                        # the gradient flow
solvers = {                                    # n steps of size eta on the flow
    'forward Euler': lambda x0, eta, n: euler(flow, x0, n * eta, n),
    'RK4': lambda x0, eta, n: rk4(flow, x0, n * eta, n),
    'backward Euler': lambda x0, eta, n: backward_euler_linear(-H, x0, n * eta, n)}
print(f'{"solver":<15}{"eta":>6}{"steep factor":>14}{"flat factor":>13}{"||x_100||":>12}')
for name, eta in [('forward Euler', 0.19), ('forward Euler', 0.21), ('RK4', 0.27),
                  ('RK4', 0.29), ('backward Euler', 0.25), ('backward Euler', 25)]:
    steep, flat = np.diag(solvers[name](np.eye(2), eta, 1))  # one step's matrix
    x_100 = solvers[name](np.array([1.0, 1.0]), eta, 100)
    print(f'{name:<15}{eta:6.2f}{steep:14.3f}{flat:13.3f}{np.linalg.norm(x_100):12.1e}')
```

每个求解器都有自己的上限，即它的稳定域终结之处。前向欧拉法在 $\eta=0.19$ 时收敛，陡模态因子为 $-0.9$；在 $\eta=0.21$ 时发散，因子为 $-1.1$。RK4 在 $\eta=0.27$ 时仍收敛，在 $0.29$ 时发散。反向欧拉法在 $\eta=0.25$ 时收敛，已高于梯度下降的上限；在 $\eta=25$ 时——远高于两者——它也收敛，此时它的因子是 $0.004$ 和 $0.038$，一百步之后迭代点已不剩任何可测的东西。开篇问的是：如果不是损失的问题，那问题是什么。答案是，上限是一个商。损失提供分母 $\lambda_{\max}$，求解器提供分子——对前向欧拉法是 $2$，对 RK4 是 $2.79$。反向欧拉法则根本没有上限。

那么我们该用 RK4 来训练吗？不。它的上限只高了 $1.4$ 倍，而它的一步要花四个梯度，所以每个梯度至多推进流的演化 $0.07$，对比梯度下降的 $0.2$。多出来的那些梯度只是为了更紧地跟随梯度流的路径，而优化器要的不是路径，是路径的终点。离开路径也不只是误差。精确到 $\eta$ 的二阶，梯度下降的迭代点跟随的是一个惩罚大梯度的修正损失的流，所以 Euler 作为求解器犯下的误差起到了正则化的作用（习题
:exref:`ex_mdl-odes-solvers-implicit-gradient-regularization`）。

两种方法的失败方式也不同。Euler 的陡模态因子从 $-1$ 处离开稳定区间，迭代点跨过谷底来回跳动，每次落得更远。RK4 的因子在整个实轴上为正，从 $+1$ 处离开：在 $\eta=0.29$ 时它是 $1.187$，迭代点一路远离极小点而不曾变号。之字形跳动也属于 Euler 方法。惯用的补救是动量，而动量解的是另一个方程：Polyak 的重球法离散化的是
$m\ddot{\mathbf x}+c\dot{\mathbf x}=-\nabla\mathcal L(\mathbf x)$，
一个有质量有摩擦的球的运动 :cite:`Polyak.1964`（习题
:exref:`ex_mdl-odes-solvers-heavy-ball-ode`）。

反向欧拉法只会随着步长增大而变得更好，因为它的因子 $1/(1+\eta\lambda_i)$ 在缩小。代价在求解上。它的步子
$\mathbf x_{k+1}=\mathbf x_k-\eta\nabla\mathcal L(\mathbf x_{k+1})$ 说明
$\mathcal L(\mathbf x)+\tfrac1{2\eta}\|\mathbf x-\mathbf x_k\|^2$
的梯度在 $\mathbf x_{k+1}$ 处为零——对凸损失而言，这就是把 :numref:`subsec_mdl-proximal-operators` 的邻近步
$\mathrm{prox}_{\eta\mathcal L}(\mathbf x_k)$ 直接作用在损失本身上。在我们的二次型上那是一个线性系统。在一个网络上，它是每一步都要面对的一个独立的优化问题，而当 $\eta$ 很大时，它就是我们出发时要解决的那个问题。

这条山谷是 :numref:`sec_mdl-stiffness-implicit` 的刚性系统的温和版本，速率用 $10$ 和 $1$ 代替 $50$ 和 $1$，$\eta$ 代替 $h$。在一切 $\eta<0.2$ 下，梯度下降的平模态因子 $1-\eta$ 保持在 $0.8$ 以上（表中 $\eta=0.19$ 时是 $0.81$），所以平的方向每步损失不到其长度的五分之一，无论陡的方向表现如何。一般地，它损失不到比例 $2\lambda_{\min}/\lambda_{\max}$——对条件数 $1000$ 来说是五百分之一。稳定性通过 $\lambda_{\max}$ 定死 $\eta$，而 $\lambda_{\min}$ 随之决定速度，所以黑塞矩阵的条件数就是梯度流的刚性。在二次型上，发散的学习率是一种求解器失稳。

我们在走出第一步之前就知道本节中每一个场的特征值，因为场是我们自己写下的。一个作为网络的场可没有这样的清单。:numref:`sec_mdl-neural-odes-cnf` 把一个学到的场当作模型本身，用网络层充当 Euler 步，并追问这样的模型如何训练、它对概率密度做了什么。

## 小结

一个数值求解器用步子代替轨迹，评判它的有两个性质。它的阶 $p$ 说明误差随步长下降多快：$O(h^{p+1})$ 的局部误差累积成 $O(h^p)$ 的全局误差，Euler 的 $p=1$，RK4 的 $p=4$。它的稳定域说明哪些步长不会爆炸：前向欧拉法需要 $|1+h\lambda|<1$，反向欧拉法在整个左半平面上稳定、且每步要解一个方程，而当一个早已衰减的快模态仍决定步长时，系统就是刚性的。在线性场上，两个性质都从稳定性函数 $R(h\lambda)$——一步把一个模态乘上的因子——读出。梯度下降是 $\dot{\mathbf x}=-\nabla\mathcal L$ 上的前向欧拉法，所以它的上限 $\eta<2/\lambda_{\max}(\mathbf H)$ 是 Euler 稳定域的边缘，而病态条件就是刚性。

## 习题

1. [code] **自适应步长。** ● 嵌入式方法对用两个不同阶的方法估计局部误差。最简单的一对使用 Heun 法的阶段 $\mathbf{k}_1 = \mathbf{f}(\mathbf{x})$ 和
   $\mathbf{k}_2 = \mathbf{f}(\mathbf{x} + h\mathbf{k}_1)$：
   Euler 值 $\mathbf{x} + h\mathbf{k}_1$ 与 Heun 值
   $\mathbf{x} + \tfrac{h}{2}(\mathbf{k}_1 + \mathbf{k}_2)$ 相差
   $\Delta = \tfrac{h}{2}\|\mathbf{k}_2 - \mathbf{k}_1\|$。当 $\Delta \le \texttt{tol}$ 时，控制器接受该步（保留 Heun 值）；无论接受与否，都按下式继续下一步长

   $$
   h \leftarrow h \min\!\Big(2,\ \max\!\big(0.2,\ 0.9\sqrt{\texttt{tol}/\Delta}\,\big)\Big).
   $$

    1. 指数 $1/2$ 假设了局部误差的哪一阶？
    1. 实现这个控制器，从 $h = 0.1$ 出发，并缩短最后一步使其恰好终止于 $T$。把螺旋场 `f` 从
       `x0` 积分到 $T = 2$，取 $\texttt{tol} = 10^{-2}, 10^{-3}, \ldots, 10^{-6}$。
       统计场求值次数（包括被拒绝步的求值），并把误差与精确终点 `x_true` 比较。求值次数随 $\texttt{tol}$ 如何缩放？
    1. 把 `A_stiff` 的场从 $(1, 1)$ 积分到 $T = 10$，取
       $\texttt{tol} = 10^{-3}$，并画出被接受的步长随时间的变化。快模态衰减之后，步长稳定在哪个值？用 Heun 法的稳定性函数
       $1 + z + z^2/2$（:eqref:`eq_mdl-ode-stability-function`）解释这个值。
   :exlabel:`ex_mdl-odes-solvers-adaptive-steps`

1. **旋转模态。** ● 上文的刚性例子有实的特征值。复特征值 $\lambda$ 通过 $z = h\lambda$ 进入，即
   :numref:`fig_mdl-dyn-stability-regions` 的坐标，而它的虚部可以决定一步是否稳定。
    1. 对 :numref:`fig_mdl-dyn-ode-field` 的螺旋场（特征值 $-0.5 \pm \mathrm i$），正文发现前向欧拉法在 $h < 0.8$ 时衰减。从 Heun 法在 :eqref:`eq_mdl-ode-stability-function` 中的稳定性函数出发，求它的最大步长（条件是 $h$ 的三次方程；数值求解），再对 RK4 求一次。
       Heun 法每步读场两次，RK4 四次。三种方法中，哪一种每次场求值覆盖的时间最多而不增长？
    1. 对旋转场
       $\dot{\mathbf{x}} = \left(\begin{smallmatrix}0&-b\\b&0\end{smallmatrix}\right)\mathbf{x}$，
       证明前向欧拉法每步把 $\|\mathbf{x}\|$ 乘以
       $\sqrt{1 + h^2 b^2}$，而反向欧拉法每步把它除以同一因子。当 $hb = 0.1$ 时，每种方法在一个完整旋转（即 $2\pi/(hb)$ 步）后把 $\|\mathbf{x}\|$ 改变了多少倍？
    1. RK4 的稳定性函数是
       :eqref:`eq_mdl-ode-stability-function` 的最后一个公式，它在虚轴上的模的平方决定旋转。证明对实数 $y$ 有
       $|R(\mathrm iy)|^2 = 1 - y^6/72 + y^8/576$，并求出 RK4 不放大旋转的 $hb$ 范围。
    1. 有 $s$ 个阶段的显式 Runge--Kutta 方法计算
       $\mathbf{k}_i = \mathbf{f}\big(\mathbf{x}_n + h\sum_{j<i} a_{ij}\mathbf{k}_j\big)$
       （$i = 1, \ldots, s$）和
       $\mathbf{x}_{n+1} = \mathbf{x}_n + h\sum_{i} b_i\mathbf{k}_i$，正如 RK4 在 :eqref:`eq_mdl-ode-rk4-update` 中所做的那样。证明它的稳定性函数是 $z$ 的次数至多 $s$ 的多项式。为什么这就排除了显式方法的 A-稳定性？
   :exlabel:`ex_mdl-odes-solvers-rotating-modes`

1. [code] **刚性非线性场上的隐式步。** ● 上文的刚性系统是线性对角的，所以每个反向欧拉步都是一次线性求解。现在改取有强阻尼 $c=50$ 的阻尼摆
   $\dot\phi=\omega$，$\dot\omega=-\sin\phi-c\,\omega$（
   :numref:`subsec_mdl-ode-linearization`），从
   $(\phi,\omega)=(1,0)$ 积分到 $T=2$。
    1. 计算其雅可比
       $\mathbf J(\phi,\omega)=\left(\begin{smallmatrix}0&1\\-\cos\phi&-c\end{smallmatrix}\right)$
       在最低点 $(0,0)$ 处的特征值，以及它们所蕴含的前向欧拉法与 RK4 的步长上限。
    1. 证明快的暂态过后，运动近似满足
       $\dot\phi=-\sin\phi/c$，并由这个一维方程计算 $\phi(2)$。
    1. 一个反向欧拉步求解
       $\mathbf g(\mathbf y)=\mathbf y-\mathbf x_n-h\mathbf f(\mathbf y)=\mathbf 0$
       得 $\mathbf y=\mathbf x_{n+1}$。为它写出牛顿迭代
       $\mathbf y\leftarrow\mathbf y-(\mathbf I-h\mathbf J(\mathbf y))^{-1}\mathbf g(\mathbf y)$，并实现每步做三次牛顿迭代的反向欧拉法，从 $\mathbf x_n$ 出发。
    1. 以 $n=20$、$33$、$36$ 和 $100$ 个等步（$h=0.1$、$0.061$、$0.056$ 和 $0.02$）运行前向欧拉法、RK4 和反向欧拉法，对照用 `rk4` 以 $2^{16}$ 步计算的参考解。哪些运行爆炸了？小题 a 的极限预测到它们了吗？然后对每种方法找出终点误差低于 $10^{-4}$ 的最小 $n$，并统计所需的场与雅可比求值次数。对哪种方法精度决定 $n$，对哪种方法稳定性决定 $n$？
   :exlabel:`ex_mdl-odes-solvers-stiff-newton`

1. [code] **辛欧拉法与分裂。** ● 谐振子 $\dot q=p$、$\dot p=-q$ 守恒 $q^2+p^2$。前向欧拉法从它的圆形轨道螺旋向外，反向欧拉法螺旋向内。*辛欧拉法*（symplectic Euler）的更新先用旧的 $p$ 推进 $q$，再用新的 $q$ 推进 $p$：
   $q_{n+1}=q_n+hp_n$，$p_{n+1}=p_n-hq_{n+1}$。
    1. 把该更新写成作用在 $(q,p)$ 上的矩阵 $\mathbf S_h$，并证明对每个 $h$ 都有 $\det\mathbf S_h=1$，所以这个更新像精确流一样保持面积，而前向欧拉法的矩阵行列式为 $1+h^2$。
    1. 证明 $\mathbf S_h$ 的特征值互异且落在单位圆上当且仅当 $0<h<2$。在 $h=2$ 和 $h>2$ 时会发生什么？
    1. 证明 $q^2+p^2+hqp$ 被这个更新精确守恒。它过 $(1,0)$ 的水平集长什么样？在 $h=0.5$ 和 $h=1$ 时，计算出的轨道离原点最远能到多远？（提示：该二次型的轴长之比为
       $\sqrt{(2+h)/(2-h)}$。）
    1. 从 $(1,0)$ 积分到 $T=200$，在 $h=0.1$ 和 $h=1$ 下分别用前向欧拉法、反向欧拉法和辛欧拉法，并报告每条运行中 $\|(q,p)\|$ 的最大值和最小值。
    1. 这个更新是 $\dot q=p$ 的精确流（$p$ 冻结，历时 $h$）接 $\dot p=-q$ 的精确流（$q$ 冻结）。写出两个生成元 $\mathbf P$ 和 $\mathbf Q$（其和即振子的矩阵），计算 $e^{h\mathbf P}$、$e^{h\mathbf Q}$ 和
       $e^{h(\mathbf P+\mathbf Q)}$，并证明
       $e^{h\mathbf Q}e^{h\mathbf P}=\mathbf S_h$ 与
       $e^{h(\mathbf P+\mathbf Q)}$ 相差 $h^2$ 量级的项。:numref:`sec_mdl-odes-solvers` 中螺旋线的闭式形式曾无误差地分裂一个指数。它用的哪条性质在这里失效了？对称分裂
       $e^{h\mathbf Q/2}e^{h\mathbf P}e^{h\mathbf Q/2}$ 是哈密顿蒙特卡洛的 *leapfrog* 积分器 :cite:`Neal.2011`；它的阶是多少？
   :exlabel:`ex_mdl-odes-solvers-symplectic-euler`

1. [code] **隐式梯度正则化。** ●● 梯度下降是梯度流上的前向欧拉法（:numref:`sec_mdl-gd-as-solver`），所以每步偏离 $\mathcal L$ 的流 $O(\eta^2)$。反向误差分析寻找一个修正场
   $\tilde{\mathbf{f}} = \mathbf{f} + \eta\mathbf{f}_1$，使它的精确时间-$\eta$ 流与一个 Euler 步在 $O(\eta^3)$ 内一致。
   :citet:`Barrett.Dherin.2021` 发现对梯度下降而言，这个场仍是梯度场，属于修正损失

   $$
   \tilde{\mathcal L}(\mathbf{x}) = \mathcal L(\mathbf{x}) + \frac{\eta}{4}\|\nabla \mathcal L(\mathbf{x})\|^2 .
   $$

    1. 把 $\tilde{\mathbf{f}}$ 的精确流展开到时间 $\eta$ 的二阶，证明
       $\mathbf{f}_1 = -\tfrac12(\partial\mathbf{f}/\partial\mathbf{x})\,\mathbf{f}$。
       对 $\mathbf{f} = -\nabla \mathcal L$ 推导 $\tilde{\mathcal L}$。新增的项惩罚参数空间的哪些区域？
    1. 对 $\mathcal L(x) = \tfrac{\lambda}{2}x^2$ 和 $0 < \eta\lambda < 1$，证明梯度下降的迭代点恰好落在
       $\tfrac{\tilde{\lambda}}{2}x^2$ 的梯度流上，其中
       $\tilde{\lambda} = -\log(1 - \eta\lambda)/\eta$。把 $\tilde{\lambda}$ 按 $\eta$ 展开，并与 $\tilde{\mathcal L}$ 的曲率比较。
    1. 梯度下降在这个二次型上对 $1 < \eta\lambda < 2$ 仍然收敛，迭代点符号交替。李普希茨常数为标量自治场的轨迹不能相交，所以这种场的时间-$\eta$ 映射保序。由此推出：没有任何这样的场能在时刻 $k\eta$ 取到那些迭代点的值。对 $d$ 维空间中黑塞矩阵为 $\mathbf H$ 的二次型，证明对每个沿最高特征向量有分量的起点，一旦 $\eta \ge 1/\lambda_{\max}(\mathbf H)$，迭代点就不落在任何梯度场
       $-\nabla\big(\tfrac12\mathbf{x}^\top\tilde{\mathbf H}\mathbf{x}\big)$
       的流上。
    1. 对 $\mathcal L(x) = x^4/4 + x^2/2$ 和 $x_0 = 1.5$，以 $\eta = 0.1, 0.05, 0.025, 0.0125$ 把梯度下降运行到 $T = 1$。用 `rk4` 和很多步把 $\mathcal L$ 和 $\tilde{\mathcal L}$ 的梯度流（后者对每个 $\eta$ 单独计算）积分到 $T = 1$。把梯度下降的两个终点误差对 $\eta$ 拟合斜率。
   :exlabel:`ex_mdl-odes-solvers-implicit-gradient-regularization`

1. **重球法作为离散化的 ODE。** ● 重球动量
   $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\nabla \mathcal L(\mathbf{x}_k) + \beta(\mathbf{x}_k - \mathbf{x}_{k-1})$
   离散化了质量 $m$、摩擦 $c$ 的小球的方程
   $m\ddot{\mathbf{x}} + c\dot{\mathbf{x}} = -\nabla \mathcal L(\mathbf{x})$。
    1. 把 $\ddot{\mathbf{x}}(t_k)$ 换成中心差分
       $(\mathbf{x}_{k+1} - 2\mathbf{x}_k + \mathbf{x}_{k-1})/h^2$，把 $\dot{\mathbf{x}}(t_k)$ 换成后向差分
       $(\mathbf{x}_k - \mathbf{x}_{k-1})/h$。证明结果就是重球更新，并把 $\eta$ 和 $\beta$ 用 $m$、$c$、$h$ 表示出来。
    1. 对 $\mathcal L(x) = \tfrac{\lambda}{2}x^2$，这个 ODE 是一个阻尼振子，在 $c = 2\sqrt{m\lambda}$ 时为临界阻尼。用 $\eta$、$\beta$、$\lambda$ 表示这个条件。重球递推在其特征多项式
       $z^2 - (1 + \beta - \eta\lambda)z + \beta$ 有重根时为临界阻尼。求相应的 $\beta$，并在 $\eta\lambda$ 小时比较这两个条件。
    1. 这个二次型上的重球递推当且仅当
       $0 < \eta\lambda < 2(1 + \beta)$（$0 \le \beta < 1$）时收敛（
       :numref:`sec_mdl-gradient-based-optimization` 的习题
       :exref:`ex_mdl-gradient-based-optimization-edge-of-stability-momentum`a
       要求证明）。把该条件翻译成对 $h$、$m$、$c$、$\lambda$ 的条件。这个 ODE 对每个 $\lambda > 0$ 都衰减，但它的离散化不是。当 $c \to 0$ 时，用振子的角频率 $\sqrt{\lambda/m}$ 表示的最大稳定步长 $h$ 是多少？病态条件二次型的黑塞矩阵的哪个特征值设定了步长限制？
   :exlabel:`ex_mdl-odes-solvers-heavy-ball-ode`

[Discussions](https://d2l.discourse.group/t/36897)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §38.2]{.kicker}

Numerical ODE Solvers: Accuracy, Stiffness, and Optimization<br>**Euler & Runge–Kutta · local vs. global error · stability function R(z) · stiffness & A-stability · gradient descent**
:::
:::

::: {.slide title="为什么梯度下降在一个简单碗上爆炸"}
[Motivation]{.kicker}

当训练在大学习率 $\eta$ 下发散时，人们很容易归咎于病态的损失面。然而发散同样发生在最简单的凸抛物线 $\mathcal{L}(x) = 25x^2$ 上：

- **梯度下降即 Euler 方法：**更新 $x_{k+1} = x_k - \eta \cdot 50x_k = (1 - 50\eta)x_k$ 正是梯度流 ODE $\dot{x} = -50x$ 上步长为 $h = \eta$ 的一个前向欧拉步。
- **精确流与离散步：**真实的连续轨迹 $x(t) = e^{-50t}x_0$ 从任何起点出发都单调衰减到零。
- **步长失稳：**在 $h = 0.01$ 时，Euler 乘上 $1 - 50(0.01) = 0.5$，收敛；在 $h = 0.05$ 时，精确流收缩 $e^{-2.5} \approx 0.082$，而 Euler 乘上 $1 - 50(0.05) = -1.5$，翻转符号并爆炸。

::: {.d2l-note .warn}
微分方程 $\dot{x} = -50x$ 完全稳定——每当 $h > 2/50 = 0.04$ 时，不稳定的恰恰是**数值步子**。
:::
:::

::: {.slide title="前向欧拉法：向量场上的复利"}
[First-Order Solver]{.kicker}

::: {.cols .vc}
::: {.col}
以步长 $h = T/n$、网格时刻 $t_n = nh$，**前向欧拉法**把速度箭头冻结在每一步的起点：

$$\mathbf{x}_{n+1} = \mathbf{x}_n + h\,\mathbf{f}(\mathbf{x}_n, t_n)$$

- **$\dot{x} = x$ 上的复利（$x_0 = 1, T = 1$）：**$n$ 步算出 $x_n = (1 + 1/n)^n \to e \approx 2.7183$。
- **一阶精度（$p = 1$）：**$n$ 翻倍使终点误差 $|x_n - e| \approx \frac{e}{2n} \approx 1.36\,h$ 减半。
:::

::: {.col .fig}
@fig:ch38-dyn-euler-compound-table
:::
:::
:::

::: {.slide title="局部截断误差与全局误差累积"}
[Error Analysis I]{.kicker}

::: {.cols .vc}
::: {.col}
- **局部截断误差（$\|\mathbf{r}_n\| \le \frac12 M h^2$）：**从真实轨迹出发的单个 Euler 步误差为 $O(h^2)$。
- **单步误差递推：**对 $L$-Lipschitz 的场，全局误差 $\varepsilon_n = \|\mathbf{x}_n - \mathbf{x}(t_n)\|$ 满足 $\varepsilon_{n+1} \le (1 + hL)\varepsilon_n + \frac12 M h^2$。
- **为什么丢失一个 $h$ 的幂次：**对 $n = T/h$ 步求和要除以 $h$，得到全局阶 $p = 1$：$\varepsilon_n \le \frac{Mh}{2L}(e^{LT} - 1) = O(h)$。
:::

::: {.col .fig .big}
@fig:ch38-dyn-local-to-global-error
:::
:::
:::

::: {.slide title="前向欧拉法一阶全局收敛的证明"}
[Error Analysis II]{.kicker}

从 $\varepsilon_0 = 0$ 出发，把递推 $\varepsilon_{n+1} \le (1 + hL)\varepsilon_n + \frac{1}{2}Mh^2$ 展开到 $n \le T/h$ 步，即对一个几何级数求和：

$$\varepsilon_n \le \frac{M h^2}{2}\sum_{j=0}^{n-1}(1 + hL)^j = \frac{M h^2}{2}\cdot\frac{(1 + hL)^n - 1}{hL} \le \frac{M h}{2L}\left(e^{LT} - 1\right) = O(h)$$

- **一个 $h$ 的幂次在哪里丢失：**累积 $T/h$ 个大小为 $O(h^{p+1})$ 的局部误差要除以 $h$，得到**阶 $p$** 的全局误差（$O(h^p)$）。
- **$e^{LT}$ 何时紧、何时悲观：**对扩张的 $\dot{x} = x$（$L=1, M=e$），界给出 $2.3h$，而真实误差是 $1.36h$。对收缩的 $\dot{x} = -50x$，$L = 50$ 无视斜率的符号，预测出 $e^{50} \approx 5 \times 10^{21}$，而稳定的步子实际上以 $|1 - 50h| < 1$ 收缩旧误差。
:::

::: {.slide title="在步子内部探测斜率：Runge–Kutta 几何"}
[Higher-Order Solvers]{.kicker}

前向欧拉法在轨迹弯曲离开时仍认定初始斜率。**Runge–Kutta 方法**在步子内部的中间点上探测向量场，以消去更高阶的泰勒项：

![](../img/mdl-dyn-solver-geometry.svg)

::: {.d2l-note}
在 $\dot{x} = x$ 上从 $x_0 = 1$ 出发走单个巨大的步子 $h = 1$（精确值 $e \approx 2.718$）：Euler 落在 $2.0$，中点法落在 $2.5$，四阶段 RK4 落在 $2.708$（误差在 $0.4\%$ 以内）。
:::
:::

::: {.slide title="二阶求解器：中点法与 Heun 法"}
[Order-2 Methods]{.kicker}

每步**两次**向量场求值即可匹配真解泰勒展开的 $O(h^2)$ 二阶导数项 $\ddot{x} = f'(x)f(x)$，留下 $O(h^3)$ 局部误差和**阶 $p = 2$** 的全局误差：

::: {.cols}
::: {.col}
- **显式中点法：**走一个半长的试探 Euler 步以采样中点 $t_n + h/2$ 处的斜率：
  $$\mathbf{x}_{n+1} = \mathbf{x}_n + h\,\mathbf{f}\!\left(\mathbf{x}_n + \frac{h}{2}\mathbf{f}(\mathbf{x}_n)\right)$$
- **泰勒验证（一维）：**
  $$x + h f\!\left(x + \tfrac{h}{2}f\right) = x + hf + \tfrac{h^2}{2}f'f + O(h^3)$$
:::

::: {.col}
- **Heun 法（显式梯形法则）：**走一个完整的试探 Euler 步，并对起点与终点斜率取平均：
  $$\mathbf{x}_{n+1} = \mathbf{x}_n + \frac{h}{2}\Big[\mathbf{f}(\mathbf{x}_n) + \mathbf{f}\big(\mathbf{x}_n + h\mathbf{f}(\mathbf{x}_n)\big)\Big]$$
- **在扩散模型中的角色：**现代扩散与流匹配采样器（如 EDM）用 Heun 法大幅削减步数。
:::
:::
:::

::: {.slide title="经典四阶 Runge–Kutta（RK4）"}
[The Workhorse Solver]{.kicker}

::: {.cols .vc}
::: {.col}
**经典 RK4**每步探测四个斜率（起点 $\mathbf{k}_1$、两个中点 $\mathbf{k}_2, \mathbf{k}_3$、终点 $\mathbf{k}_4$），并按 Simpson 权重组合：

$$\mathbf{x}_{n+1} = \mathbf{x}_n + \frac{h}{6}\left(\mathbf{k}_1 + 2\mathbf{k}_2 + 2\mathbf{k}_3 + \mathbf{k}_4\right)$$

- **四阶精度（$O(h^4)$）：**$h$ 减半使全局误差缩小 $2^4 = 16$ 倍（Euler 是 $2$ 倍，Heun 是 $4$ 倍），代价是每步 $4$ 次场求值。
:::

::: {.col .fig}
@fig:ch38-dyn-rk4-four-stage-probes
:::
:::
:::

::: {.slide title="测试方程上的稳定性函数 R(z)"}
[Unifying Polynomial]{.kicker}

::: {.cols .vc}
::: {.col}
在标量特征模态 $\dot{y} = \lambda y$（$z = h\lambda$）上，求解器的一步把状态乘以它的**稳定性函数** $y_{n+1} = R(z)y_n$：

- **显式的泰勒多项式：**Euler $R(z) = 1 + z$（$p=1$）；中点/Heun $R(z) = 1 + z + \tfrac12 z^2$（$p=2$）；RK4 截断 $e^z$ 到 $\frac{1}{24}z^4$（$p=4$）。
- **$R(z)$ 的两个角色：**在 $z = 0$ 附近贴合 $e^z$ 的程度设定**精度阶** $p$；区域 $\{|R(z)| < 1\}$ 设定**数值稳定性**。
:::

::: {.col .fig .big}
@fig:ch38-dyn-stability-polynomials
:::
:::
:::

::: {.slide title="在代码中实现前向欧拉法与 RK4"}
[Clean Implementation]{.kicker}

两个显式求解器都只需要一个对 $n$ 个步长为 $h = T/n$ 的步子的循环，以及向量场求值 `f(x)`：

@mdl-numerical-solvers-runge-kutta-methods-2
:::

::: {.slide title="同等计算量下的精度阶"}
[Benchmarking on the Spiral]{.kicker}

::: {.cols .vc}
::: {.col}
在平面螺旋 $\mathbf{A} = -\frac{1}{2}\mathbf{I} + \mathbf{K}$（$\lambda = -0.5 \pm \mathrm{i}$，$T = 2$ 时 $|\lambda T|^2 = 5$）上，$R(z)$ 预测 Euler 的全局误差为 $1.84/n$、RK4 的为 $0.343/n^4$：

- **实测的双对数斜率：**线性回归确认 Euler 为 $1.04$ 阶、RK4 为 $4.02$ 阶。
- **等预算（512 次求值）：**$512$ 个 Euler 步给出误差 $3.6 \times 10^{-3}$，而 $128$ 个 RK4 步（$4 \times 128 = 512$ 次求值）达到 $1.3 \times 10^{-9}$——精确六个数量级。
- **Euler 追平 RK4 的代价：**Euler 要达到 $1.3 \times 10^{-9}$ 需要 $n \approx 1.4 \times 10^9$ 次求值。
:::

::: {.col .fig .narrow}
@!odes-solvers-euler-rk4-order
:::
:::
:::

::: {.slide title="自适应步长与辛积分器"}
[Specialized Solvers]{.kicker}

::: {.cols .vc}
::: {.col}
- **自适应步长控制（Dormand–Prince RK45）：**在同一批阶段上比较嵌入的 $p$ 阶与 $p+1$ 阶（$\Delta = \|\hat{\mathbf{x}} - \mathbf{x}\|$），并按 $h \leftarrow 0.9\,h(\text{tol}/\Delta)^{1/(p+1)}$ 缩放。
- **辛欧拉法与 Leapfrog（HMC）：**在哈密顿振子上先更新 $q_{n+1} = q_n + h p_n$ 再更新 $p_{n+1} = p_n - h q_{n+1}$，在每个 $h$ 下都精确保持相空间面积（$\det\mathbf{S}_h = 1$），并在 $h < 2$ 时使轨道有界。
:::

::: {.col .fig .big}
@fig:ch38-dyn-adaptive-and-symplectic
:::
:::
:::

::: {.slide title="刚性：早已消失的快模态仍然封顶步长"}
[The Stiffness Bottleneck]{.kicker}

::: {.cols .vc}
::: {.col}
当一个快速衰减的模态早已消失却仍迫使显式方法取极小的步长时，系统就是**刚性的**：

$$\dot{\mathbf{x}} = \begin{pmatrix}-50 & 0 \\ 0 & -1\end{pmatrix}\mathbf{x} \;\Longrightarrow\; \mathbf{x}(t) = \begin{pmatrix}e^{-50t} \\ e^{-t}\end{pmatrix}$$

- **稳定性陷阱：**到 $t = 0.1$ 时，$x_1(t) = e^{-50t}$ 早已消失，而 $h = 0.1$ 能把 $e^{-t}$ 跟到 $5\%$ 以内。然而前向欧拉法每步把 $x_1$ 乘以 $1 - 50(0.1) = -4$，除非 $h < 2/50 = 0.04$ 否则爆炸。
:::

::: {.col .fig}
@fig:ch38-dyn-stiff-two-mode-trap
:::
:::
:::

::: {.slide title="反向欧拉法与无条件 A-稳定性"}
[Implicit Solvers]{.kicker}

::: {.cols .vc}
::: {.col}
**反向欧拉法**在步子的*终点*处求速度箭头：

$$\mathbf{x}_{n+1} = \mathbf{x}_n + h\,\mathbf{f}(\mathbf{x}_{n+1}, t_{n+1}) \implies R_{\text{bwd}}(z) = \frac{1}{1 - z}$$

- **无条件的 A-稳定性：**在整个左半平面 $\operatorname{Re}z < 0$ 上都有 $|(1 - z)^{-1}| < 1$（在 $h = 0.1, \lambda = -50$ 时，它每步衰减到 $1/6$ 而不是爆炸）。
- **计算代价：**每步需要一次线性求解或牛顿迭代。
:::

::: {.col .fig}
@fig:ch38-dyn-backward-euler-implicit
:::
:::
:::

::: {.slide title="测量刚性：显式步与隐式步对比"}
[Numerical Experiment]{.kicker}

在 $\dot{\mathbf{x}} = \mathrm{diag}(-50, -1)\mathbf{x}$、$T = 1$ 上，对一系列步长 $h \in [0.01, 0.10]$ 比较前向与反向欧拉法：

@!odes-solvers-stiffness-sweep

::: {.d2l-note .rule}
在 $h = 0.10$ 时，两种求解器都把慢模态 $e^{-1} \approx 0.3679$ 跟到 $5\%$ 以内（$0.3487$ 和 $0.3855$），但前向欧拉法把快模态炸到 $1.0 \times 10^6$，而反向欧拉法把它衰减到 $1.7 \times 10^{-8}$。
:::
:::

::: {.slide title="复平面 z = hλ 中的稳定域"}
[A-Stability]{.kicker}

求解器的**稳定域** $\{z \in \mathbb{C} : |R(z)| < 1\}$ 显示步长 $h$ 与特征值 $\lambda$ 的哪些组合会衰减：

::: {.cols .vc}
::: {.col}
- **前向欧拉圆盘（$|1 + z| < 1$）：**以 $-1$ 为心的单位圆盘，在实轴上到达 $z = -2$。无阻尼旋转（$z = \mathrm{i}hb$）位于圆盘之外，在任何 $h > 0$ 下都螺旋外扩。
- **RK4 瓣状区域：**在负实轴上到达 $z \approx -2.79$，并覆盖虚轴上的一段区间。
- **没有显式 RK 方法是 A-稳定的：**每个 $s$ 阶段显式 Runge–Kutta 方法的 $R(z)$ 都是次数 $\le s$ 的多项式，当 $|z| \to \infty$ 时必然发散。只有反向欧拉法这类隐式求解器覆盖整个左半平面 $\operatorname{Re}z < 0$（**A-稳定性**）。
:::

::: {.col .narrow}
![](../img/mdl-dyn-stability-regions.svg)
:::
:::
:::

::: {.slide title="梯度下降是梯度流上的前向欧拉法"}
[Optimization as Dynamics]{.kicker}

在损失 $\mathcal{L}(\mathbf{x})$ 上连续最速下降定义了**梯度流** $\dot{\mathbf{x}} = -\nabla\mathcal{L}(\mathbf{x})$，沿它有 $\frac{d}{dt}\mathcal{L}(\mathbf{x}(t)) = -\|\nabla\mathcal{L}\|^2 \le 0$。学习率为 $\eta$ 的梯度下降就是以 $h = \eta$ 作前向欧拉法：

$$\dot{\mathbf{x}} = -\nabla\mathcal{L}(\mathbf{x}) \;\xrightarrow{\text{linearize near } \mathbf{x}^\star}\; \dot{\boldsymbol{\delta}} = -\mathbf{H}\boldsymbol{\delta} \;\xrightarrow{\text{Euler, } h = \eta}\; \boldsymbol{\delta}_{k+1} = (\mathbf{I} - \eta\mathbf{H})\boldsymbol{\delta}_k$$

- **学习率上限：**黑塞矩阵 $\mathbf{H}$ 的每个特征值 $\lambda_i > 0$ 以 $z_i = -\eta\lambda_i$ 演化。要求所有模态都满足稳定性 $|1 - \eta\lambda_i| < 1$，即需要：
  $$\eta < \frac{2}{\lambda_{\max}(\mathbf{H})}$$
- **病态条件即刚性：**$\eta$ 被最尖的曲率 $\lambda_{\max}$ 封顶，于是最平的方向 $\lambda_{\min}$ 每步至多收缩 $2\lambda_{\min}/\lambda_{\max} = 2/\kappa$。
:::

::: {.slide title="三个求解器在病态条件的二次型山谷上"}
[Numerical Experiment]{.kicker}

在 $\mathcal{L}(\mathbf{x}) = \frac{1}{2}\mathbf{x}^\top\mathrm{diag}(10, 1)\mathbf{x}$ 上积分梯度流 $\dot{\mathbf{x}} = -\mathbf{H}\mathbf{x}$，走 $100$ 个大小为 $\eta$ 的步子：

@!mdl-odes-solvers-gradient-descent-is-a-solver

::: {.d2l-note .rule}
**上限是一个商：**损失的黑塞矩阵提供分母 $\lambda_{\max} = 10$，而求解器的实稳定边界提供分子（Euler 为 $2 / 10 = 0.20$，RK4 为 $2.79 / 10 = 0.279$，反向欧拉法为 $\infty$）。
:::
:::

::: {.slide title="为什么深度学习优化器使用 Euler（与动量）"}
[Systems Trade-Offs]{.kicker}

::: {.cols .vc}
::: {.col}
- **每个梯度的流时间最大化：**在 $\lambda_{\max} = 10$ 上，Euler 每次梯度求值推进 $0.200$ 单位的流时间，而四阶段 RK4 每个梯度只推进 $0.279/4 = 0.070$ 单位。
- **终点重于路径：**优化只在乎到达 $\mathbf{x}^\star$，而 Euler 的反向误差隐式地正则化了 $\mathcal{L}(\mathbf{x}) + \frac{\eta}{4}\|\nabla\mathcal{L}(\mathbf{x})\|^2$。
- **动量改变的是 ODE：**重球动量离散化的是二阶阻尼振子 $m\ddot{\mathbf{x}} + c\dot{\mathbf{x}} = -\nabla\mathcal{L}$，以每步 $1$ 个梯度的代价达到 $\sqrt{\kappa}$ 的缩放。
:::

::: {.col .fig .big}
@fig:ch38-dyn-why-gd-uses-euler
:::
:::
:::

::: {.slide title="概念自检：阶、刚性与稳定域"}
[Concept Check]{.kicker}

动笔做做这三个关于求解器的问题：

1. **误差缩放与工作量：**在一个光滑 ODE 上把步长减半 $h \to h/2$。对 **Heun 法**和 **RK4**，全局误差各缩小多少倍？
2. **螺旋线的步长上限：**对特征值为 $\lambda = -0.5 \pm \mathrm{i}$ 的平面螺旋，前向欧拉法有 $|1 + h\lambda|^2 = (1 - 0.5h)^2 + h^2$。Euler 迭代衰减的最大步长 $h$ 是多少？
3. **发散的方式：**当 $\eta$ 略微超过 $\dot{x} = -10x$ 上的稳定性上限时，**Euler** 在 $\eta = 0.21$ 的发散与 **RK4** 在 $\eta = 0.29$ 的发散在视觉上有什么不同？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. Heun（2 阶）缩小 $2^2 = 4$ 倍；RK4（4 阶）缩小 $2^4 = 16$ 倍。
2. $(1 - 0.5h)^2 + h^2 = 1 - h + 1.25h^2 < 1 \iff 1.25h^2 < h \iff h < 0.8$。
3. Euler 的乘子 $R(-2.1) = 1 - 2.1 = -1.1 < -1$ 为负，所以迭代点跨过谷底之字形跳动且幅度增长。RK4 的多项式 $R(-2.9) = +1.187 > 1$ 为正，所以迭代点在一侧**单调爬升**而不变号。
:::
:::

::: {.slide title="小结：数值求解器与稳定性"}
[Key Takeaways]{.kicker}

| 求解器 / 概念 | 更新式或公式 | 阶 $p$ | 稳定性条件（$z = h\lambda$） | 深度学习中的角色 |
| :--- | :--- | :--- | :--- | :--- |
| **前向欧拉法** | $\mathbf{x}_{n+1} = \mathbf{x}_n + h\mathbf{f}(\mathbf{x}_n, t_n)$ | $1$ ($O(h)$) | $\|1 + z\| < 1$ ($h < 2/\|\lambda\|$) | 梯度下降、ResNet 块、DDIM |
| **Heun 法** | $\mathbf{x}_n + \frac{h}{2}[\mathbf{f}(\mathbf{x}_n) + \mathbf{f}(\mathbf{x}_n + h\mathbf{f}(\mathbf{x}_n))]$ | $2$ ($O(h^2)$) | $\|1 + z + \frac{1}{2}z^2\| < 1$ | 两阶段扩散与流匹配采样器 |
| **经典 RK4** | $\mathbf{x}_n + \frac{h}{6}(\mathbf{k}_1 + 2\mathbf{k}_2 + 2\mathbf{k}_3 + \mathbf{k}_4)$ | $4$ ($O(h^4)$) | $\|1 + z + \frac{z^2}{2} + \frac{z^3}{6} + \frac{z^4}{24}\| < 1$ | 高精度连续归一化流 |
| **反向欧拉法** | $\mathbf{x}_{n+1} = \mathbf{x}_n + h\mathbf{f}(\mathbf{x}_{n+1}, t_{n+1})$ | $1$ ($O(h)$) | $\|(1 - z)^{-1}\| < 1$（在 $\operatorname{Re}z < 0$ 上 A-稳定） | 刚性系统与邻近优化 |
| **梯度流** | $\dot{\mathbf{x}} = -\nabla\mathcal{L}(\mathbf{x})$，$\mathbf{J} = -\mathbf{H}$ | — | Euler 下 $\eta < 2/\lambda_{\max}(\mathbf{H})$ | 解释学习率爆炸与条件数 $\kappa$ |
:::