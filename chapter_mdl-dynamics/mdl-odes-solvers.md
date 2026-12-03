# 常微分方程
:label:`sec_mdl-odes-solvers`

正如本章引言所说，梯度下降的一步、残差模块（residual block）和扩散采样器的一步有共同之处：它们都是沿着一个箭头作短程移动，而这个箭头标明了状态变化有多快。下一节要问的是这样的步子好不好，本节要问的则是它们究竟是*什么的*步子。设想在每个点上都有一个给定的速度，就像天气图上的风一样，然后放一只气球进去。它的路径是确定的吗？同一地点放出的两只气球会不会分道扬镳？我们能知道气球一小时前在哪里吗？它最终又会到哪里去？

1687 年的牛顿定律就是这类规则：它们说的是物体的状态如何变化，而不是它将位于何处。这样一条规则恰好有一个解，并不是理所当然的。保证这一点的定理由 Picard 与 Lindelöf 在 19 世纪 90 年代证明，它要求速度不至过于剧烈地随点而变，而我们将会遇到一条看似无害、却通不过该检验的规则。

模型需要这一定理。当网络给出速度、而模型的输出是运动把输入带到的地方时，唯一性使输出成为输入的函数；把运动倒着运行则反演该函数，这正是生成式流（generative flow）所需要的。对于线性规则，我们能做得更多：把解显式地写下来。其矩阵的特征值告诉我们运动是衰减、增长还是转动；状态空间模型的记忆（:numref:`sec_ssm`）与训练运行的收敛性都由它们读出。

我们从两个可以手算的运动开始，证明该定理，然后完全地求解线性方程。后文的一切都建立在两个结果之上：变化平缓的速度规则在每一点恰有一条轨迹穿过，而线性规则的特征值实部决定其运动是否衰减。最后两小节——关于一个先增长后衰减的衰减系统，以及关于摆——在初读时可以跳过。

```{.python .input #odes-solvers-imports}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #odes-solvers-imports}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #odes-solvers-imports}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #odes-solvers-imports}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 向量场与流
:label:`sec_mdl-vector-fields-trajectories`

### 衰减、旋转与螺旋

最简单的运动是*衰减*。"以与距离成正比的速度向零移动"这一规则就是方程 $\dot x=-x$，其中点号表示对时间的导数。从 $x(0)=x_0$ 出发的解是

$$
x(t)=e^{-t}x_0,
$$

求导即可验证：$\dot x=-e^{-t}x_0=-x$。每经过一个单位时间，到原点的距离就被乘以 $e^{-1}\approx0.37$。

接下来是*旋转*。在平面上，令速度是位置转过一个直角，

$$
\dot{\mathbf x}=\mathbf K\mathbf x,
\qquad
\mathbf K=\begin{pmatrix}0&-1\\1&0\end{pmatrix},
$$

即 $\dot x_1=-x_2$ 与 $\dot x_2=x_1$。速度垂直于位置，因为 $\mathbf x^\top\mathbf K\mathbf x=-x_1x_2+x_2x_1=0$，所以 $\mathbf x$ 的长度从不改变：

$$
\frac{d}{dt}\|\mathbf x\|^2=2\,\mathbf x^\top\dot{\mathbf x}
=2\,\mathbf x^\top\mathbf K\mathbf x=0 .
$$

一个点在圆上运动，由于它的速度 $\|\mathbf K\mathbf x\|$ 等于它的半径 $\|\mathbf x\|$，它以每单位时间一弧度的速率转动：转满一圈需要 $2\pi$。

把一半的衰减加到旋转上，就得到本节以及接下来两节的贯穿示例方程：

$$
\dot{\mathbf x}=\mathbf A\mathbf x,
\qquad
\mathbf A=-\tfrac12\mathbf I+\mathbf K
=\begin{pmatrix}-0.5&-1\\1&-0.5\end{pmatrix}.
$$

旋转部分不改变长度，衰减部分使其收缩：
$\tfrac{d}{dt}\|\mathbf x\|^2=2\mathbf x^\top\mathbf A\mathbf x
=-\|\mathbf x\|^2$。这又是衰减方程，只不过现在是对平方长度而言，于是 $\|\mathbf x(t)\|^2=e^{-t}\|\mathbf x_0\|^2$，
$\|\mathbf x(t)\|=e^{-t/2}\|\mathbf x_0\|$。一个点在以单位速度转动的同时，以
$\tfrac12$ 的速率失去长度：它螺旋式地卷入原点
（:numref:`fig_mdl-dyn-ode-field`）。$\mathbf A$ 的特征值是
$-0.5\pm\mathrm i$。其实部 $-\tfrac12$ 给出衰减，虚部 $\pm1$ 给出角速度。这并非巧合：
:numref:`sec_mdl-linear-odes-stability` 将证明，每一个这类线性方程都是衰减、增长与旋转之和，每个特征值对应一项。

![作为速度场的常微分方程。浅色网格箭头是场 $\mathbf{f}(\mathbf{x})=\mathbf{A}\mathbf{x}$，其中 $\mathbf{A}=\left(\begin{smallmatrix}-0.5&-1\\1&-0.5\end{smallmatrix}\right)$，特征值为 $-0.5\pm\mathrm{i}$。两条彩色曲线是轨迹：每条曲线在每一时刻都沿着当地的箭头前进，螺旋式卷入原点——场在那里消失的唯一一点（不动点）。](../img/mdl-dyn-ode-field.svg)
:label:`fig_mdl-dyn-ode-field`

### 初值问题

大多数运动规则都不是线性的，所以我们需要一种能覆盖所有情形的形式。一般问题给出一条速度规则和一个起点：

$$
\dot{\mathbf{x}}(t) = \mathbf{f}(\mathbf{x}(t), t),
\qquad \mathbf{x}(0) = \mathbf{x}_0 .
$$
:eqlabel:`eq_mdl-ode-ivp`

这里 $\mathbf x(t)\in\mathbb R^d$ 是状态。函数
$\mathbf f:\mathbb R^d\times\mathbb R\to\mathbb R^d$ 是一个**向量场**：
它在每个时刻给每个点附上一个箭头。**轨迹（trajectory）**是一条可微路径，它在每个时刻的切线就是其当前位置处的箭头。

向量 $\mathbf x_0$ 是**初始值**，而 :eqref:`eq_mdl-ode-ivp`
被称为一个**初值问题**。当 $\mathbf f$ 不依赖于
$t$ 时，系统是**自治的（autonomous）**：箭头保持不动，只有状态在移动。衰减、旋转与螺旋都是自治场
$\mathbf f(\mathbf x)=-\mathbf x$、$\mathbf K\mathbf x$ 与
$\mathbf A\mathbf x$。天气图不是自治的，因为气球飞行时风在不断变化。

将两边从 $0$ 到 $t$ 积分（:numref:`sec_mdl-integral_calculus`），得到等价的**积分形式**

$$
\mathbf{x}(t) = \mathbf{x}_0 + \int_0^t \mathbf{f}(\mathbf{x}(s), s)\,ds .
$$
:eqlabel:`eq_mdl-ode-integral-form`

解是起点加上累积的速度。未知路径出现在两边，所以这仍是一个方程而非公式，但下面的存在性证明正是围绕它展开的。

### 存在与唯一性
:label:`sec_mdl-ode-existence-uniqueness`

初值问题一定有解吗？解只有唯一一个吗？未必。考虑从 $x_0=0$ 出发的 $\dot x=\sqrt{|x|}$。常值路径 $x\equiv0$
是它的解。而且对每个等待时间 $c\ge0$，下式同样是解：

$$
x_c(t) =
\begin{cases}
0, & t \le c, \\
(t - c)^2/4, & t > c,
\end{cases}
$$

因为对 $t>c$ 有 $\dot x_c=(t-c)/2=\sqrt{x_c}$。一个静止的粒子可以在任意时刻离开。解从坐标轴扇形展开，每个出发时刻对应一个解（:numref:`fig_mdl-dyn-uniqueness-fan` 的面板 (a)），我们把这个图景称为*扇形（fan）*。由这个场定义的模型不会给输入指定唯一的输出。原因在于 $\sqrt{|x|}$ 的斜率在 $0$ 处无界：微小的位移 $x$ 产生大得多的速度 $\sqrt{|x|}$。

![下面定理不覆盖的两个场。(a) 过 $x(0) = 0$ 的 $\dot{x} = \sqrt{|x|}$ 的解：常值解 $x \equiv 0$，以及对应每个出发时刻 $c$ 的抛物线解 $x_c(t) = (t-c)^2/4$。$\sqrt{|x|}$ 的斜率在原点处无界，因此没有任何常数能约束速度在该处变化的快慢（定理的 Lipschitz 条件不成立），解不唯一。(b) 从 $x_0 = 2$、$1$ 和 $1/2$（圆点）出发的 $\dot x = x^2$ 的解。这里场的斜率在每一点附近都有界，却不能用一个常数对所有 $x$ 一致约束，且每个解 $x_0/(1 - x_0 t)$ 只存在到时刻 $t = 1/x_0$（虚线）为止，在那里它趋于无穷。](../img/mdl-dyn-uniqueness-fan.svg)
:label:`fig_mdl-dyn-uniqueness-fan`

对于一个性质良好的场，解可以通过反复迭代积分形式 :eqref:`eq_mdl-ode-integral-form` 来构造：先猜一条路径，读出场沿它规定的速度，从起点开始把它们累加起来得到一条新路径，然后重复。这就是**Picard 迭代**。对 $\dot x=x$、$x_0=1$，从常值路径 $\varphi_0\equiv1$ 出发，
令 $\varphi_{k+1}(t)=1+\int_0^t\varphi_k(s)\,ds$：

$$
\varphi_1(t) = 1 + t,
\qquad
\varphi_2(t) = 1 + t + \tfrac{t^2}{2},
\qquad
\varphi_3(t) = 1 + t + \tfrac{t^2}{2} + \tfrac{t^3}{6} .
$$

迭代序列收敛到解 $e^t$。这里每次迭代都添上 $e^t$ 的一项 Taylor 展开项；对其他场，迭代结果看起来不同，但只要场不至过于剧烈地随点而变，它们仍然收敛。定理把"过于剧烈"说得更精确了。

**定理（Picard--Lindelöf）。** *设 $\mathbf{f}(\mathbf{x}, t)$ 对 $t$ 连续、对 $\mathbf{x}$ 全局 Lipschitz：存在 $L$ 使得*

$$
\|\mathbf{f}(\mathbf{x}, t) - \mathbf{f}(\mathbf{y}, t)\| \le L\,\|\mathbf{x} - \mathbf{y}\|
\qquad \textrm{for all } \mathbf{x}, \mathbf{y}, t.
$$

*那么对每个 $\mathbf{x}_0$ 与每个 $T>0$，初值问题 :eqref:`eq_mdl-ode-ivp` 在 $[0, T]$ 上恰有一个解*
:cite:`Coddington.Levinson.1955`。

这正是允许我们用场来定义模型的定理。常数 $L$ 约束了箭头随点而变的速度上限。衰减的 $L=1$，线性场 $\mathbf A\mathbf x$ 的
$L=\|\mathbf A\|$，此处以及本节其余部分中，矩阵的范数都是它的谱范数：矩阵拉伸一个向量的最大倍数（:numref:`subsec_mdl-normal-matrices`）。扇形就是 $0$ 附近不存在这样的 $L$ 时发生的事。证明表明 Picard 迭代收敛，且收敛到唯一的那个解。

**证明。** 一条在 $[0,\delta]$ 上的连续路径 $\boldsymbol\varphi$ 是问题的解，当且仅当它是**Picard 算子**

$$
(P\boldsymbol{\varphi})(t) = \mathbf{x}_0 + \int_0^t \mathbf{f}(\boldsymbol{\varphi}(s), s)\,ds .
$$

的不动点。换言之，$P$ 就是一轮 Picard 迭代：它读出沿一条猜测路径的速度，并从起点开始累加。（解满足积分形式；反过来，连续的不动点由微积分基本定理可微，且导数与初值都正确。）

非平凡的一步是把 Lipschitz 界穿过积分。对 $[0,\delta]$ 上的两条路径，记
$d(\boldsymbol\varphi,\boldsymbol\psi)=\max_{t\le\delta}\|\boldsymbol\varphi(t)-\boldsymbol\psi(t)\|$。
则对 $t\le\delta$，

$$
\|(P\boldsymbol{\varphi})(t) - (P\boldsymbol{\psi})(t)\|
\le \int_0^t L\,\|\boldsymbol{\varphi}(s) - \boldsymbol{\psi}(s)\|\,ds
\le L\,\delta\; d(\boldsymbol\varphi,\boldsymbol\psi) .
$$

取 $\delta=1/(2L)$，每应用一次 $P$ 就把两条候选路径间的距离减半。

从常值路径 $\boldsymbol\varphi_0\equiv\mathbf x_0$ 出发，令
$\boldsymbol\varphi_{k+1}=P\boldsymbol\varphi_k$。于是相邻迭代项之差不超过 $2^{-k}d(\boldsymbol\varphi_1,\boldsymbol\varphi_0)$，而这些差如几何级数般累加。所以迭代序列在距离 $d$ 下——即在 $[0,\delta]$ 上一致地——收敛到一条路径
$\boldsymbol\varphi$。这里我们不加证明地借用分析学的一个事实：连续路径的一致极限仍连续。由于
$d(P\boldsymbol\varphi_k,P\boldsymbol\varphi)\le\tfrac12d(\boldsymbol\varphi_k,\boldsymbol\varphi)\to0$，
路径 $P\boldsymbol\varphi_k=\boldsymbol\varphi_{k+1}$ 既收敛于
$\boldsymbol\varphi$，也收敛于 $P\boldsymbol\varphi$。因此
$\boldsymbol\varphi=P\boldsymbol\varphi$：极限是一个解。若存在两个解
$\boldsymbol\varphi,\boldsymbol\psi$，它们将满足
$d(\boldsymbol\varphi,\boldsymbol\psi)=d(P\boldsymbol\varphi,P\boldsymbol\psi)\le\tfrac12d(\boldsymbol\varphi,\boldsymbol\psi)$，
故二者重合。

最后从 $\boldsymbol\varphi(\delta)$ 出发在 $t=\delta$ 处重新启动。步长
$1/(2L)$ 不依赖于解所在的位置，因为 $L$ 处处相同，所以 $\lceil 2LT\rceil$ 段这样的长度覆盖 $[0,T]$，
每段上各有一个解。$\blacksquare$

定理要求一个 Lipschitz 界，且要求该界全局成立，这两条要求各自排除一种失败情形。没有 Lipschitz 界时出现的是扇形。没有全局界时，解可能爆炸。场 $\dot x=x^2$ 光滑，而且我们能显式求解它。由于
$\tfrac{d}{dt}(-1/x)=\dot x/x^2=1$，量 $-1/x$ 以单位速率增长：
$-1/x(t)=t-1/x_0$，于是

$$
x(t) = \frac{x_0}{1 - x_0 t},
$$

从起点 $x_0>0$ 出发，它在有限时刻 $t=1/x_0$ 达到无穷
（:numref:`fig_mdl-dyn-uniqueness-fan` 的面板 (b)）。证明的最后一步恰好说明了定理为何不覆盖它。在区间
$|x|\le\rho$ 上场是 $L=2\rho$ 的 Lipschitz，因为
$|x^2-y^2|=|x+y|\,|x-y|$。于是重启步长 $1/(2L)=1/(4\rho)$ 随解的增长而缩短，各次重启的时间可能加起来只有有限的长度。仅在有界集上 Lipschitz 的场只保证解在一段时间内存在。

### 流映射
:label:`subsec_mdl-ode-flow-map`

生成式模型一次性移动整团起始点，所以我们现在固定场、改变起点。先取简单情形：一个不随时间变化的场；本小节末尾再回到风。对自治的、全局 Lipschitz 的场，记

$$
\Phi_t(\mathbf x_0)=\mathbf x(t)
$$

为从 $\mathbf x_0$ 出发的那条轨迹在时刻 $t$ 的状态。这个**流映射** $\Phi_t:\mathbb R^d\to\mathbb R^d$ 沿着箭头把整个空间向前移动 $t$。

对衰减而言，流映射是 $\Phi_t(x)=e^{-t}x$。先流动 $s$ 再流动
$t$ 给出 $\Phi_t(\Phi_s(x))=e^{-t}e^{-s}x=e^{-(t+s)}x=\Phi_{t+s}(x)$，而
$\Phi_{-t}(x)=e^{t}x$ 抵消 $\Phi_t$。同样的法则对每一个自治场都成立：

$$
\Phi_0 = \mathrm{id},
\qquad
\Phi_{t+s} = \Phi_t \circ \Phi_s .
$$
:eqlabel:`eq_mdl-ode-flow-group`

原因在于箭头不随时间变化：路径
$\tau\mapsto\mathbf x(s+\tau)$ 从 $\Phi_s(\mathbf x_0)$ 出发且沿着相同的箭头，由唯一性，它就是从那个点出发的轨迹。衰减的例子暗示该法则对负时刻也成立。事实确实如此，因为把场倒着运行，不过是同一个定理应用到另一个场上。

**推论（流映射是双射）。** *设 $\mathbf f(\mathbf x)$ 自治且全局 Lipschitz。则 $\Phi_t$ 对每个
$t\in\mathbb R$ 都存在，且每个 $\Phi_t$ 都是 $\mathbb R^d$ 上的双射，
其逆为 $\Phi_{-t}$。若 $\mathbf f(\mathbf x,t)$ 依赖时间并满足定理的假设，则对每个 $T>0$，把时刻 $0$ 的状态带到时刻 $T$ 的状态的映射是 $\mathbb R^d$ 上的双射。*

**证明。** 场 $\mathbf g(\mathbf y)=-\mathbf f(\mathbf y)$ 以同一个 $L$ 为 Lipschitz 常数。路径 $\mathbf x(t)$ 在
$[-T,0]$ 上解 $\dot{\mathbf x}=\mathbf f$，当且仅当 $\mathbf y(s)=\mathbf x(-s)$ 在 $[0,T]$ 上解
$\dot{\mathbf y}=\mathbf g$，因为
$\dot{\mathbf y}(s)=-\dot{\mathbf x}(-s)=-\mathbf f(\mathbf y(s))$。把定理应用到 $\mathbf g$，即对每个起点给出倒着时间的唯一解，所以 $\Phi_t$ 对所有实数 $t$ 有定义。复合律
:eqref:`eq_mdl-ode-flow-group`——其论证并未用到 $s$ 或
$t$ 的符号——于是给出
$\Phi_{-t}\circ\Phi_t=\Phi_t\circ\Phi_{-t}=\Phi_0=\mathrm{id}$。

倒放并不要求箭头静止。对依赖时间的场，从时刻 $T$ 开始倒放影片：路径 $\mathbf x(t)$
在 $[0,T]$ 上解 $\dot{\mathbf x}=\mathbf f(\mathbf x,t)$，当且仅当
$\mathbf y(s)=\mathbf x(T-s)$ 解 $\dot{\mathbf y}=\mathbf g(\mathbf y,s)$，
其中 $\mathbf g(\mathbf y,s)=-\mathbf f(\mathbf y,T-s)$。这个 $\mathbf g$ 仍
对时间连续且以同一个 $L$ 为 Lipschitz 常数，故由定理，每个点 $\mathbf z$ 恰有一条倒放的路径离开。正着读，它就是在时刻 $T$ 终于 $\mathbf z$ 的唯一一条轨迹：每个终点状态都恰来自一个起点。$\blacksquare$

依赖时间的场只是失去这一形式下的法则 :eqref:`eq_mdl-ode-flow-group`。正午起的一小时风与午夜起的一小时风是不同的映射，所以该映射既依赖于持续时间也依赖于起始时刻。记 $\Phi_{s\to t}(\mathbf x)$ 为在时刻 $s$ 位于 $\mathbf x$ 的那条轨迹在时刻 $t$ 的状态。从 $s$ 到 $r$、再从 $r$ 到 $t$ 的行进，就是从 $s$ 到 $t$ 的行进，论证与前面同样的唯一性论证相同：

$$
\Phi_{s\to s} = \mathrm{id},
\qquad
\Phi_{r\to t}\circ\Phi_{s\to r} = \Phi_{s\to t} .
$$
:eqlabel:`eq_mdl-ode-two-time-flow`

三个时刻的先后次序任意，所以 $\Phi_{t\to s}$ 是
$\Phi_{s\to t}$ 的逆。对自治场 $\Phi_{s\to t}=\Phi_{t-s}$，且
:eqref:`eq_mdl-ode-two-time-flow` 就是旧的法则。对依赖时间的场我们仍保留记号 $\Phi_t$，作为 $\Phi_{0\to t}$ 的简写。双时间法则并非形式主义：
:numref:`sec_diffusion-few-step` 的少步采样器训练一个网络去模仿
$\Phi_{s\to t}$ 本身，其中一些还把该法则当作训练信号：网络的两小跳必须合成它的那一大跳。

一个推论是：两条不同的轨迹从不在同一时刻位于同一点——从这样的相遇处倒着运行，定理只允许一条路径。对 Lipschitz 的风而言，这回答了开头的三个问题。气球的路径是确定的，同时放出的两只气球始终在一起，而把天气图倒放就能看出它们一小时前在哪里。

一个从噪声到数据、且逆可计算的可逆映射，正是生成式流所需要的，而许多神经网络构成的场都符合条件。由线性映射和 Lipschitz 激活构成的场，例如
$\mathbf f(\mathbf x)=\mathbf W_2\tanh(\mathbf W_1\mathbf x+\mathbf b_1)+\mathbf b_2$，
是全局 Lipschitz 的，$L$ 至多为权重范数与激活常数之积（此处为
$\|\mathbf W_2\|\,\|\mathbf W_1\|$）。因此
:numref:`sec_mdl-neural-odes-cnf` 的模型——其场也可以依赖时间——是适定的，且由推论，其从输入到输出的映射是双射。

## 线性 ODE 与稳定性
:label:`sec_mdl-linear-odes-stability`

开头最后一个问题——运动最终去向何方——对一个家族有完整的答案。线性场可以闭式求解，而且它们在场地消失的点的附近描述了大多数其他的场。

### 矩阵指数

标量方程 $\dot x=ax$ 由 $x(t)=e^{at}x_0$ 求解。对线性系统

$$
\dot{\mathbf{x}} = \mathbf A\mathbf{x},
\qquad
\mathbf{x}(0) = \mathbf{x}_0,
\qquad \mathbf A \in \mathbb{R}^{d \times d},
$$

我们寻找指数中带矩阵的同一形式。对任何方阵 $\mathbf C$，用定义 $e^z$ 的幂级数定义**矩阵指数**：

$$
e^{\mathbf C} = \sum_{k=0}^{\infty} \frac{\mathbf C^k}{k!}
= \mathbf I + \mathbf C + \frac{\mathbf C^2}{2} + \frac{\mathbf C^3}{6} + \cdots .
$$
:eqlabel:`eq_mdl-ode-matrix-exp-series`

该级数对每个矩阵都收敛。先被一个矩阵拉伸再被另一个拉伸，至多被两个因子之积拉伸，
$\|\mathbf C\mathbf D\|\le\|\mathbf C\|\,\|\mathbf D\|$，于是
$\|\mathbf C^k\| \le \|\mathbf C\|^k$，逐项地，该级数被收敛的标量级数 $e^{\|\mathbf C\|}$ 所控制。

**命题（矩阵指数解线性 ODE）。**
*$\mathbf{x}(t) = e^{\mathbf At}\mathbf{x}_0$ 是
$\dot{\mathbf{x}} = \mathbf A\mathbf{x}$、$\mathbf{x}(0) = \mathbf{x}_0$ 的唯一解。*

**证明。** 将级数 :eqref:`eq_mdl-ode-matrix-exp-series` 在
$\mathbf C = \mathbf At$ 处逐项求导（合法：在任何有界的 $t$ 区间上，求导后的级数由同样的控制仍然一致收敛）：

$$
\frac{d}{dt} e^{\mathbf At}
= \sum_{k=1}^{\infty} \frac{\mathbf A^k\, t^{k-1}}{(k-1)!}
= \mathbf A \sum_{j=0}^{\infty} \frac{(\mathbf At)^j}{j!}
= \mathbf A\, e^{\mathbf At}.
$$

所以 $\mathbf{x}(t) = e^{\mathbf At}\mathbf{x}_0$ 满足 ODE，而在
$t = 0$ 处级数坍缩为 $\mathbf I$，故 $\mathbf{x}(0) = \mathbf{x}_0$。
唯一性来自 Picard--Lindelöf：场 $\mathbf{x} \mapsto \mathbf A\mathbf{x}$
是 $L = \|\mathbf A\|$ 的 Lipschitz。$\blacksquare$

矩阵幂构成的无穷级数还不是一个我们能读懂的公式。特征分解把它变成 $d$ 个标量指数。回顾
:numref:`sec_mdl-eigendecompositions`：若 $\mathbf A$ 有 $d$
个独立特征向量 $\mathbf v_j$，
$\mathbf A\mathbf v_j=\lambda_j\mathbf v_j$，则令
$\mathbf V=(\mathbf v_1,\ldots,\mathbf v_d)$、
$\boldsymbol\Lambda=\mathrm{diag}(\lambda_1,\ldots,\lambda_d)$，有
$\mathbf A=\mathbf V\boldsymbol\Lambda\mathbf V^{-1}$。

于是幂发生伸缩求和（telescoping），
$(\mathbf At)^k = \mathbf V (\boldsymbol\Lambda t)^k \mathbf V^{-1}$，因为
每个相邻的 $\mathbf V^{-1} \mathbf V$ 相消，而把级数
:eqref:`eq_mdl-ode-matrix-exp-series` 求和给出

$$
e^{\mathbf At} = \mathbf V e^{\boldsymbol\Lambda t} \mathbf V^{-1},
\qquad
e^{\boldsymbol\Lambda t} = \mathrm{diag}\!\left(e^{\lambda_1 t}, \ldots, e^{\lambda_d t}\right).
$$
:eqlabel:`eq_mdl-ode-matrix-exp-eig`

特征值一节引用了这个公式并把它的推导留给我们。它说的是系统解耦了。把起点在特征基下展开，
$\mathbf{x}_0 = \sum_j c_j \mathbf{v}_j$；则

$$
\mathbf{x}(t) = \sum_{j=1}^{d} c_j\, e^{\lambda_j t}\, \mathbf{v}_j .
$$

沿每个特征方向，系统都是标量方程
$\dot{x} = \lambda_j x$，独立于其余方向演化。
每一项 $c_je^{\lambda_jt}\mathbf v_j$ 被称为系统的一个**模态（mode）**。

对螺旋我们可以比一般公式做得更好。它的矩阵是一个和式，$\mathbf A=-\tfrac12\mathbf I+\mathbf K$，我们想把指数按 $e^{p+q}=e^pe^q$ 对数成立的方
式拆开。对矩阵，规则
$e^{\mathbf P+\mathbf Q}=e^{\mathbf P}e^{\mathbf Q}$ 在
$\mathbf P\mathbf Q=\mathbf Q\mathbf P$ 时成立，因为此时
$(\mathbf P+\mathbf Q)^k$ 象对数那样按二项式定理展开。单位矩阵与每个矩阵交换，所以
$e^{\mathbf At}=e^{-t/2}e^{\mathbf Kt}$。由于 $\mathbf K^2=-\mathbf I$，
$\mathbf K$ 的幂在
$\mathbf I,\mathbf K,-\mathbf I,-\mathbf K$ 中循环，$e^{\mathbf Kt}$ 的级数分成偶部与奇部，即 $\cos t$ 与
$\sin t$ 的级数：

$$
e^{\mathbf At}
=e^{-t/2}\left(\cos t\,\mathbf I+\sin t\,\mathbf K\right)
=e^{-t/2}\begin{pmatrix}\cos t&-\sin t\\\sin t&\cos t\end{pmatrix}.
$$

流以 $e^{-t/2}$ 收缩并转动 $t$ 弧度，正如我们从场本身得出的。从 $\mathbf x_0=(2,0)$ 出发在 $t=2$ 时状态为
$e^{-1}(2\cos2,\,2\sin2)=(-0.306,\,0.669)$，长度为 $2e^{-1}=0.736$。对这个 $\mathbf A$，特征向量与特征值
$-0.5\pm\mathrm i$ 是复的，但乘积
$\mathbf Ve^{\boldsymbol\Lambda t}\mathbf V^{-1}$ 是实的。

一个提醒：当两个矩阵不交换时，拆分会失败。取
$\mathbf P=\left(\begin{smallmatrix}0&1\\0&0\end{smallmatrix}\right)$ 与
$\mathbf Q=\mathbf P^\top$，二者平方皆为
零，则 $e^{\mathbf P}e^{\mathbf Q}=(\mathbf I+\mathbf P)(\mathbf I+\mathbf Q)
=\left(\begin{smallmatrix}2&1\\1&1\end{smallmatrix}\right)$，
而 $e^{\mathbf P+\mathbf Q}$ 的两个对角元都是 $\cosh1\approx1.54$。

通向 $e^{\mathbf At}$ 还有第三条路，它既不需要级数也不需要特征向量：复合利息极限 $(\mathbf I+t\mathbf A/n)^n$（$n\to\infty$）。每个因子把状态沿场移动短暂时间
$t/n$。这个极限多快到达？在特征基下乘积是
$\mathbf V\,\mathrm{diag}\bigl((1+\lambda_jt/n)^n\bigr)\mathbf V^{-1}$，所以
只需问单个特征值。由于 $\log(1+z)=z-z^2/2+\cdots$，

$$
\left(1+\frac{\lambda t}{n}\right)^{n}
=\exp\Bigl(n\log\bigl(1+\tfrac{\lambda t}{n}\bigr)\Bigr)
\approx e^{\lambda t}\left(1-\frac{(\lambda t)^2}{2n}\right),
$$

所以每个 $(1+\lambda_jt/n)^n$ 趋于 $e^{\lambda_jt}$，偏差是其大小的
$|\lambda_jt|^2/(2n)$ 的比例。对 $t=2$ 的螺旋，两个特征值的这一比例都是
$2.5/n$，且 $|e^{\lambda t}|=e^{-1}$，
预测误差约为 $0.9/n$。该代码单元从特征分解计算 $e^{\mathbf At}$，并在三个
$n$ 值上把复合与它比较。

```{.python .input #odes-solvers-matrix-exponential}
A = np.array([[-0.5, -1.0], [1.0, -0.5]])      # spiral: eigenvalues -0.5 +- i
t, x0 = 2.0, np.array([2.0, 0.0])
lam, V = np.linalg.eig(A)                      # A = V diag(lam) V^{-1}
expAt = (V @ np.diag(np.exp(lam * t)) @ np.linalg.inv(V)).real
x = expAt @ x0
print('eigenvalues of A:', lam.round(4))
print('x(2) =', x.round(4), f' length {np.linalg.norm(x):.6f}')
for n in [2 ** 10, 2 ** 16, 2 ** 24]:          # compounding (I + tA/n)^n
    err = np.abs(np.linalg.matrix_power(np.eye(2) + (t / n) * A, n) - expAt).max()
    print(f'n = 2^{int(np.log2(n))}: error {err:.1e}, n * error = {n * err:.2f}')
```

状态 $(-0.3062,\,0.6690)$ 及其长度 $0.735759$ 与手算的值一致。复合收敛于预测的速率，且不会更快：其误差的最大分量乘以 $n$ 后，从 $n=2^{10}$ 到 $n=2^{24}$ 都停在
$0.90$。这是利率为矩阵的复合利息。它很好地定义了指数，却算得很糟。复利近一千七百万期之后，误差仍有
$5\times10^{-8}$。

### 由特征值看稳定性

解耦的形式让我们一眼看出线性系统是否安定下来。把每个特征值写成 $\lambda_j = a_j + \mathrm i\, b_j$。它的模态的幅度为
$|e^{\lambda_j t}| = e^{a_j t}$，因为
$e^{\mathrm i b_jt}=\cos b_jt+\mathrm i\sin b_jt$ 的模为一。实部决定增长或衰减；虚部决定旋转。对可对角化的 $\mathbf A$，这给出如下分类。

* 若对所有 $j$ 有 $\operatorname{Re}\lambda_j < 0$，则每个模态都衰减，
  且从任何起点都有 $\mathbf{x}(t) \to \mathbf{0}$：原点是
  **渐近稳定的**。最慢的模态定出衰减率
  $-\max_j \operatorname{Re}\lambda_j$。
* 若对某个 $j$ 有 $\operatorname{Re}\lambda_j > 0$，则该模态指数增长，
  任何沿 $\mathbf v_j$ 有分量的起点都会逃逸：原点是
  **不稳定的**。
* 介于两者之间，$\operatorname{Re}\lambda_j=0$ 的模态既不增长也不
  衰减。它或静止，或永远转圈，正如旋转那样。

复对 $a\pm\mathrm ib$ 是带一般速率的螺旋：角速度为 $b$ 的旋转，按 $a$ 的符号衰减或增长。为看清这一点，把 $\lambda=a+\mathrm ib$ 的特征向量写成
$\mathbf v=\mathbf p+\mathrm i\mathbf q$，其中 $\mathbf p,\mathbf q$ 为实向量
（二者独立，因为 $b\ne0$）。$\mathbf A\mathbf v=(a+\mathrm ib)\mathbf v$ 的实部与虚部是

$$
\mathbf A\mathbf p=a\mathbf p-b\mathbf q,
\qquad
\mathbf A\mathbf q=b\mathbf p+a\mathbf q .
$$

所以 $\mathbf A$ 把 $\mathbf p$ 与 $\mathbf q$ 张成的平面映到自身，而在基 $(\mathbf q,\mathbf p)$ 下它是矩阵
$a\mathbf I+b\mathbf K$。对螺旋的计算于是给出

$$
e^{(a\mathbf I+b\mathbf K)t}=e^{at}\left(\cos bt\,\mathbf I+\sin bt\,\mathbf K\right):
$$

即以 $e^{at}$ 的缩放复合以角度 $bt$ 的旋转。同一个块在离散时间中迭代（而非流动）的情形出现在
:numref:`subsec_mdl-complex-rotation`。

在二维情形，剩下六种图景，:numref:`fig_mdl-dyn-phase-portraits` 为每种画了一个场。特征值为实数时，原点是**稳定结点**（两个皆负）、**不稳定结点**（两个皆正）或**鞍点**（一正一负）。特征值为复对时，它是**稳定螺旋**、**不稳定螺旋**，或在实部为零时是**中心**。（零特征值被略去：它给出一条整线的静止点。）稳定螺旋就是我们的贯穿示例。

![六个平面线性系统。上排，实特征值：稳定结点（两个皆负）、不稳定结点（两个皆正）与鞍点（异号），特征方向用虚线画出；轨迹沿它们进入或离开。下排，复对 $a\pm\mathrm{i}b$：稳定螺旋（$a<0$）、不稳定螺旋（$a>0$）与中心（$a=0$，闭轨道）。](../img/mdl-dyn-phase-portraits.svg)
:label:`fig_mdl-dyn-phase-portraits`

在训练中我们最常遇到上排。二次损失 $\tfrac12\mathbf x^\top\mathbf H\mathbf x$ 上连续时间的梯度下降是线性场 $\dot{\mathbf x}=-\mathbf H\mathbf x$，而对称的
$\mathbf H$ 有实特征值，所以这样的损失只产生结点与鞍点。旋转需要一个不是梯度的场，例如最小 GAN 的两个玩家——它们绕着平衡位置在一个中心里转圈
（:numref:`sec_gan_convergence`）。

当 $\mathbf A$ 的特征向量太少而无法对角化时，各模态获得多项式因子 $t^ke^{\lambda t}$。它只对虚轴上的特征值改变结论，且习题
:exref:`ex_mdl-odes-solvers-repeated-eigenvalue` 处理了最小的情形。

### 带输入的线性系统
:label:`subsec_mdl-ode-driven-linear`

到目前为止没有任何东西从外部推动系统。读取序列的状态空间模型（:numref:`sec_ssm`）的状态服从一个带输入 $\mathbf u(t)$ 的线性方程，输入经由矩阵 $\mathbf B$ 进入状态：

$$
\dot{\mathbf x}=\mathbf A\mathbf x+\mathbf B\mathbf u(t),
\qquad \mathbf x(0)=\mathbf x_0 .
$$

矩阵指数同样解这个方程，而一个巧妙的观察即可找出解来。没有输入时，量
$e^{-\mathbf At}\mathbf x(t)$ 在 $\mathbf x_0$ 处静止不动：它是沿自由运动被带回时刻 $0$ 的状态。有输入时，它只能以输入推动它的速度移动。的确，由于
$\tfrac{d}{dt}e^{-\mathbf At}=-e^{-\mathbf At}\mathbf A$，乘积法则给出
$\tfrac{d}{dt}\bigl(e^{-\mathbf At}\mathbf x\bigr)
=e^{-\mathbf At}(\dot{\mathbf x}-\mathbf A\mathbf x)
=e^{-\mathbf At}\mathbf B\mathbf u$，
右边不再含 $\mathbf x$。从 $0$ 到 $t$ 积分并乘以 $e^{\mathbf At}$，得到

$$
\mathbf x(t)=e^{\mathbf At}\mathbf x_0
+\int_0^t e^{\mathbf A(t-s)}\,\mathbf B\mathbf u(s)\,ds .
$$
:eqlabel:`eq_mdl-ode-variation-of-constants`

这就是**常数变易（variation of constants）**公式，得名于自由解 $e^{\mathbf At}\mathbf x_0$ 中的常数
$\mathbf x_0$ 被允许随时间变易。状态是衰减后的起点加上过去的每一次输入，每次输入按其抵达至今的时间衰减。

序列模型每步接收一个样本，而非每个瞬间都接收。于是把时间切成长度为 $h$ 的步，网格时刻 $t_n=nh$，网格状态 $\mathbf x_n=\mathbf x(t_n)$，并假设输入在每步内为常数，即 $\mathbf u(s)=\mathbf u_n$ 对 $s\in[t_n,t_n+h)$。这称为
*零阶保持（zero-order hold）*。把 :eqref:`eq_mdl-ode-variation-of-constants` 应用于从时刻 $t_n$ 的
$\mathbf x_n$ 出发的一步。常数
$\mathbf u_n$ 提出积分之外，令 $\tau=t_{n+1}-s$ 后剩下的
是 $\int_0^he^{\mathbf A\tau}d\tau$，每步都是同一个矩阵。因此网格状态服从一个线性递推，没有任何近似：

$$
\mathbf x_{n+1}=\bar{\mathbf A}\,\mathbf x_n+\bar{\mathbf B}\,\mathbf u_n,
\qquad
\bar{\mathbf A}=e^{\mathbf Ah},
\qquad
\bar{\mathbf B}=\int_0^h e^{\mathbf A\tau}\,d\tau\;\mathbf B
=\mathbf A^{-1}\bigl(e^{\mathbf Ah}-\mathbf I\bigr)\mathbf B ,
$$
:eqlabel:`eq_mdl-ode-zoh`

其中最后一种形式需要 $\mathbf A$ 可逆。在一维情形，它们是 $\bar a=e^{h\lambda}$ 与 $\bar b=(e^{h\lambda}-1)\,b/\lambda$，
:numref:`subsec_zoh` 的状态空间模型正是建立在这些系数之上（在那里步长是 $\Delta$，状态是 $h$）。

要记住的要点是：只要 $\operatorname{Re}\lambda<0$，对每个步长 $h>0$ 都有
$|e^{h\lambda}|=e^{h\operatorname{Re}\lambda}<1$：方程稳定时，精确递推也稳定。对照单个复合周期的因子 $1+h\lambda$——它沿场走了一段时间 $h$，中途不再回看。在
$\dot x=-50x$ 与 $h=0.05$ 上，精确因子是 $e^{-2.5}=0.08$，而
$1+h\lambda=-1.5$ 翻转状态的符号并将其放大。这样沿场迈步就是 Euler 方法，
:numref:`sec_mdl-euler-runge-kutta` 展示了因子 $-1.5$ 会给训练运行带来什么。

只有当输入在每步内为常数时递推才是精确的，而序列模型读取的是在步间移动的信号的样本。那么保持的代价是什么？该代码单元在
$\dot x=\lambda x+\sin t$ 上从 $x(0)=1$ 运行递推到 $T=2$，输入在每个步内保持为其起始时刻的值，并把结果与闭式解比较。它对慢速率 $\lambda=-1$ 和快速率
$\lambda=-50$ 各做一遍，并把 $1+h\lambda$ 与精确因子
$e^{h\lambda}$ 一并打印。

```{.python .input #mdl-odes-zero-order-hold}
def zoh(lam, h, u, x0=1.0, T=2.0):
    """Exact steps of dx/dt = lam x + u(t), u held at u(t_n) over each step."""
    a, b = np.exp(h * lam), np.expm1(h * lam) / lam
    x = x0
    for n in range(round(T / h)):
        x = a * x + b * u(n * h)
    return x

def exact_sin(lam, T=2.0):
    """Solution of dx/dt = lam x + sin t with x(0) = 1, at time T."""
    c = 1 + lam ** 2
    return np.exp(lam * T) * (1 + 1 / c) - (lam * np.sin(T) + np.cos(T)) / c

print(f'{"lam":>5} {"h":>5} {"e^(h lam)":>10} {"1 + h lam":>10}'
      f' {"error at T":>11}')
for lam in [-1.0, -50.0]:
    for h in [0.5, 0.1, 0.02]:
        err = abs(zoh(lam, h, np.sin) - exact_sin(lam))
        print(f'{lam:5.0f} {h:5.2f} {np.exp(h * lam):10.3g}'
              f' {1 + h * lam:10.2f} {err:11.1e}')
```

递推本身没有任何近似，所以唯一的误差来自保持——它假装正弦在每个步内静止不动。该误差大致与步长成比例地缩小：对 $\lambda=-1$，在 $h=0.5$、$0.1$、$0.02$ 时误差分别为 $0.068$、
$0.0097$ 与 $0.0018$。值得研究的一行是 $\lambda=-50$、$h=0.5$——步长是状态遗忘所需时间
$1/|\lambda|$ 的二十五倍。那里精确因子是
$1.4\times10^{-11}$，误差是 $0.0016$，而因子
$1+h\lambda=-24$ 本会令状态爆炸。
:numref:`subsec_zoh` 的模型正依赖于此事实。只要速率保持为负，训练所选的任何步长都不会令递推增长。

### 瞬态增长
:label:`subsec_mdl-ode-transient-growth`

按特征值下的结论还欠一条警告。当每个模态都衰减时，状态趋于零，但它的长度 $\|\mathbf x(t)\|$ 在途中未必要单调下降。一个三角矩阵可以说明这一点：

$$
\dot{\mathbf x}=\begin{pmatrix}-1&10\\0&-2\end{pmatrix}\mathbf x,
\qquad \mathbf x_0=(0,1),
$$

特征值为 $-1$ 与 $-2$，皆为负。第二行只涉及
$x_2$，所以 $x_2(t)=e^{-2t}$。第一行于是成为 $\dot x_1=-x_1+10e^{-2t}$，
一个带输入的衰减方程，:eqref:`eq_mdl-ode-variation-of-constants` 给出

$$
x_1(t)=10\int_0^te^{-(t-s)}e^{-2s}\,ds=10\left(e^{-t}-e^{-2t}\right).
$$

第一坐标从 $0$ 出发上升，直到其导数
$10(2e^{-2t}-e^{-t})$ 在 $e^{-t}=\tfrac12$ 处为零。在那里，
$t=\log2\approx0.69$，它等于 $10(\tfrac12-\tfrac14)=2.5$，而
$x_2=\tfrac14$，于是长度从 $1$ 出发的状态此刻长度为
$\sqrt{2.5^2+0.25^2}\approx2.51$。此后 $x_1$ 衰减，长期来看如 $10e^{-t}$，即较慢模态的速率
（:numref:`fig_mdl-dyn-nonnormal-transient`）。

![三角系统的状态的长度 $\|\mathbf x(t)\|$，从 $\mathbf x_0=(0,1)$ 出发，画在对数轴上。它在 $t=\log 2$ 处升至 $2.51$，然后像 $10e^{-t}$ 那样衰减。虚线：$\|e^{\boldsymbol\Lambda t}\|_2=e^{-t}$，其中 $\boldsymbol\Lambda=\mathrm{diag}(-1,-2)$，即在同一组特征值下对角矩阵所允许的单位起点在时刻 $t$ 的最大长度。两条曲线以相同的斜率结束，而这也正是特征值所能决定的全部。](../img/mdl-dyn-nonnormal-transient.svg)
:label:`fig_mdl-dyn-nonnormal-transient`

原因就是 :numref:`subsec_mdl-transient-growth` 所全面处理的离散时间情形：特征向量 $\mathbf v_1=(1,0)$ 与
$\mathbf v_2=(0.995,\,-0.0995)$ 张成的两条线仅相距 $5.7^\circ$，所以短向量 $\mathbf x_0=10.0\,\mathbf v_1-10.05\,\mathbf v_2$ 是两个长向量之差。它们以不同速率衰减，而相消在两者都消亡之前就停止了。特征值给出渐近衰减率，而不是瞬态的大小。面对训练曲线时这一点值得记住：一个最终收敛的动量运行，最初几步可能是在增长（习题
:exref:`ex_mdl-odes-solvers-transient-growth`）。

### 不动点处的线性化
:label:`subsec_mdl-ode-linearization`

很少有非线性场有闭式解，但在场消失的点附近，它们表现得像线性的场。自治场的**不动点**是满足
$\mathbf f(\mathbf x^\star)=\mathbf 0$ 的状态 $\mathbf x^\star$：放在那里的粒子永远不动。对连续可微的 $\mathbf f$ 与小位移
$\boldsymbol\delta(t)=\mathbf x(t)-\mathbf x^\star$，Taylor 定理
（:numref:`sec_mdl-multivariable_calculus`）给出

$$
\dot{\boldsymbol{\delta}}
= \mathbf{f}(\mathbf{x}^\star + \boldsymbol{\delta})
= \mathbf J\,\boldsymbol{\delta} + o(\|\boldsymbol{\delta}\|),
\qquad
\mathbf J = \frac{\partial \mathbf{f}}{\partial \mathbf{x}}(\mathbf{x}^\star) .
$$

在不动点附近，场就是其雅可比矩阵 $\mathbf J$ 的线性场，外加一个比位移消失得更快的余项。我们可以忽略余项吗？多数情形下可以。若 $\mathbf J$ 的任何特征值实部都不为零，则不动点是**双曲的**。对双曲不动点，我们不加证明地引用 Hartman--Grobman 定理
:cite:`Hartman.1960,Grobman.1959`：在 $\mathbf x^\star$ 附近，非线性场的轨迹是 $\dot{\boldsymbol\delta}=\mathbf J\boldsymbol\delta$ 的轨迹，相差一个连续的坐标变换。于是雅可比矩阵的特征值按上述分类决定局部稳定性。

对连续时间的梯度下降，
$\dot{\mathbf x}=-\nabla\mathcal L(\mathbf x)$，这是用新语言表达的熟悉陈述。不动点是损失的临界点，雅可比是 $-\mathbf H$，即负的黑塞矩阵。因此在每个方向都有正曲率的极小值是稳定结点，损失的鞍点是流的鞍点。

阻尼摆是我们唯一完整算出的非线性场。在使重力与长度之比 $g/\ell$ 等于 1 的时间单位下，其偏离最低点的角度
$\phi$ 服从 $\ddot\phi=-\sin\phi-c\dot\phi$，其中 $c\ge0$ 为阻尼系数。令角速度 $\omega=\dot\phi$，它成为一阶系统，这里连同其雅可比一起写出：

$$
\dot\phi=\omega,\qquad \dot\omega=-\sin\phi-c\,\omega,
\qquad
\mathbf J(\phi,\omega)=\begin{pmatrix}0&1\\-\cos\phi&-c\end{pmatrix}.
$$

不动点满足 $\omega=0$ 与 $\sin\phi=0$：摆在 $\phi=0$ 处悬垂，或在 $\phi=\pi$ 处倒立平衡。

* 在最低点，$\mathbf J$ 的特征多项式为
  $\lambda^2+c\lambda+1$，当 $c<2$ 时根为
  $\lambda=-c/2\pm\mathrm i\sqrt{1-c^2/4}$。在 $c=0.5$ 处它们是
  $-0.25\pm0.97\,\mathrm i$，一个稳定螺旋。这是被释放的摆的余振：它以约 $2\pi/0.97$ 的周期摆动，同时幅度像 $e^{-t/4}$ 那样衰减。
* 在最高点，多项式是 $\lambda^2+c\lambda-1$，其根
  $(-c\pm\sqrt{c^2+4})/2$ 之积为 $-1$，故对每个 $c$ 都一正一负。在 $c=0.5$ 处它们是 $0.78$ 与 $-1.28$：一个鞍点。
  只有一条曲线上的起点会趋近最高点。它们是以恰到好处的速度被荡上去的摆，像立在笔尖上的铅笔那样静止平衡。

同样的计算——一个雅可比及其特征值——可以分类任何光滑场的不动点，只有一种例外。当没有特征值有正实部、但有一个落在虚轴上时，线性化不能判定稳定性。场 $\dot x=-x^3$ 与 $\dot x=x^3$ 在原点处的雅可比都是 $0$。前者稳定，$x(t)=x_0/\sqrt{1+2x_0^2t}\to0$；后者在
$t=1/(2x_0^2)$ 逃逸到无穷。

我们能区分这两个场，只是因为我们能求解它们。Lyapunov 在 1892 年的想法无需求解即可判定这类情形：找一个运动只能使之减少的量。不动点 $\mathbf x^\star$ 的**Lyapunov 函数**是一个对状态连续可微的函数 $V$，满足 $V(\mathbf x^\star)=0$ 且在附近每个其他点上有 $V(\mathbf x)>0$，其值沿任何轨迹都不上升：

$$
\frac{d}{dt}V(\mathbf x(t))
=\nabla V(\mathbf x(t))^\top\mathbf f(\mathbf x(t))\le0 .
$$

中间的表达式是链式法则，它只需要场而不需要轨迹。从 $V$ 较小处出发的状态永远到不了 $V$ 更大处，所以它留在 $\mathbf x^\star$ 附近：不动点稳定。若不等式在离开 $\mathbf x^\star$ 处严格成立，则附近的态收敛于它。对两个三次场取 $V(x)=x^2$，其导数为 $2x\dot x$。在 $\dot x=-x^3$ 下它是 $-2x^4$，原点稳定。在 $\dot x=x^3$ 下它是 $+2x^4$：此时 $x^2$ 沿每条轨迹增长，原点不稳定。

事实上我们已经用过这个想法。对螺旋，平方长度
$V=\|\mathbf x\|^2$ 满足 $\dot V=-V$。对连续时间的梯度下降，从孤立极小值处的值起算的损失，在该极小值附近是一个 Lyapunov 函数，因为
$\tfrac{d}{dt}\mathcal L=\nabla\mathcal L^\top\dot{\mathbf x}=-\|\nabla\mathcal L\|^2$
（习题 :exref:`ex_mdl-odes-solvers-gradient-flow-orbits`）。而摆有其能量 $E=\tfrac12\omega^2+1-\cos\phi$，即动能加势能，它在最低点为零，且变化速率为

$$
\dot E=\omega\,\dot\omega+\sin\phi\,\dot\phi
=\omega(-\sin\phi-c\,\omega)+\omega\sin\phi=-c\,\omega^2\le0 .
$$

阻尼只能移除能量。这对远离最低点、任意大小的摆动都成立，而雅可比在那里无话可说。不等式不严格，因为能量在每个转折点——$\omega=0$ 处——会有一瞬间静止不前。阻尼摆终究归于静止还需要一个论证，此处从略。雅可比自带一份操作指南，而 Lyapunov 函数不然：它必须靠猜，能量或损失通常就是第一猜。

至此都是公式在做全部的工作。对由网络给出的场，根本没有公式，计算机只能迈步：读箭头，挪一点，再读一遍。这样的步子会偏离它所模仿的轨迹多远？它们会在方程本身不出错的地方出错吗？

## 小结

常微分方程在每个点规定一个速度，第一个问题是这是否确定一个运动。当场全局 Lipschitz 时它确实如此：每一点恰有一条轨迹穿过，前后皆然，所以流映射是双射，模型可以由场定义。线性系统由
$e^{\mathbf At}=\mathbf Ve^{\boldsymbol\Lambda t}\mathbf V^{-1}$ 求解：特征值的实部决定衰减，虚部决定旋转。每步内保持不变的输入把方程变成一个精确的递推，且当方程稳定时它在任何步长下都稳定。特征值给出长期的衰减率，而不是瞬态的大小；在双曲不动点处，它们经由雅可比分类非线性场。在雅可比无法判定之处，或位移较大之处，Lyapunov 函数可以：一个诸如能量或损失、任何轨迹都无法使之增加的量。以上种种，都不能在没有公式的场合算出一条轨迹来。

## 练习

1. **一个指数，两种失败。** 考虑 $\dot x=|x|^\alpha$，$\alpha>0$。
    1. 对 $0<\alpha<1$，找出所有满足 $x(0)=0$ 的解，并验证
       $\alpha=\tfrac12$ 给出 :numref:`fig_mdl-dyn-uniqueness-fan` 的扇形。
       Picard--Lindelöf 定理的哪个假设失败？在哪个点上失败？
    1. 对 $\alpha=1$，定理适用。$L$ 是多少？从 $x(0)=0$ 出发的解是什么？
    1. 对 $\alpha>1$ 与 $x_0>0$，按正文求解 $\dot x=x^2$ 的方式求解该方程
       （对 $x^{1-\alpha}$ 求导），并求出解达到无穷的时刻。这次哪个假设失败了？
       证明从 $x(0)=0$ 出发的解仍然是唯一的。（两个解都会在短时间内停留在
       $|x|\le1$ 内，而场在这里以常数 $\alpha$ 为 Lipschitz；在一小段区间上
       应用证明的唯一性步骤，然后再重启。）
    1. 在 $\alpha=\tfrac12$ 的情形把时间倒过来。方程
       $\dot x=-\sqrt x$（$x\ge0$）在合适的单位下描述了水从桶底的孔中
       流出时桶内水位的变化（托里拆利定律）。证明每个解都在有限时间内达到 $0$ 并停留在那里。
       空桶不会说明它是什么时候流干的：关于流映射的推论中哪一条陈述失败了？
   :exlabel:`ex_mdl-odes-solvers-uniqueness-exponent`

1. **轨迹的分离。** 考虑形如
   $\mathbf{f}(\mathbf{x}) = \mathbf W_2 \tanh(\mathbf W_1\mathbf{x} + \mathbf{b}_1) + \mathbf{b}_2$ 的场，
   即神经 ODE 所积分的那类场
   （:numref:`sec_mdl-neural-odes-cnf`）。
    1. 证明 $\mathbf{f}$ 在谱范数下是常数为
       $L = \|\mathbf W_2\|\,\|\mathbf W_1\|$ 的 Lipschitz。证明用到了
       $\tanh$ 的哪个性质？把 $\tanh$ 换成 ReLU 时，这个界会改变吗？
    1. 设 $\mathbf{x}(t)$ 与 $\mathbf{y}(t)$ 是某自治场（Lipschitz 常数为 $L$）的两条轨迹。
       对 $\|\mathbf{x}(t) - \mathbf{y}(t)\|^2$ 求导，并证明

       $$
       e^{-Lt}\|\mathbf{x}(0) - \mathbf{y}(0)\|
       \le \|\mathbf{x}(t) - \mathbf{y}(t)\|
       \le e^{Lt}\|\mathbf{x}(0) - \mathbf{y}(0)\| .
       $$

       对从不同点出发的两条轨迹，下界意味着什么？这两个界对 $\Phi_T$ 及其逆的
       Lipschitz 常数又意味着什么？
   :exlabel:`ex_mdl-odes-solvers-trajectory-separation`

1. **一个重复的特征值。** 矩阵
   $\mathbf A=\left(\begin{smallmatrix}\lambda&1\\0&\lambda\end{smallmatrix}\right)$
   （$\lambda$ 为实数）只有一个特征值、只有一个特征方向，
   因此 :eqref:`eq_mdl-ode-matrix-exp-eig` 不适用于它。
    1. 写 $\mathbf A=\lambda\mathbf I+\mathbf N$，利用
       $\mathbf N^2=\mathbf 0$ 证明
       $e^{\mathbf At}=e^{\lambda t}\left(\begin{smallmatrix}1&t\\0&1\end{smallmatrix}\right)$。
       为什么这里的指数可以拆开？
    1. 从 $\mathbf x_0=(0,1)$ 出发，第一坐标是 $te^{\lambda t}$。对
       $\lambda<0$，求出它的峰值及其发生的时刻。对哪些
       $\lambda$，因子 $t$ 会改变单凭 $\lambda$ 的符号所得出的结论？
    1. 令 :numref:`subsec_mdl-ode-transient-growth` 的矩阵的两个特征值
       彼此靠近。对
       $\left(\begin{smallmatrix}-1&10\\0&-1-\varepsilon\end{smallmatrix}\right)$
       与 $\mathbf x_0=(0,1)$，计算 $x_1(t)$ 及其在
       $\varepsilon\to0$ 时的极限。这一极限下两个特征方向之间的夹角发生了
       什么？这对一个不可对角化的矩阵说明了什么？
   :exlabel:`ex_mdl-odes-solvers-repeated-eigenvalue`

1. [code] **零阶保持。** 考虑标量方程
   $\dot x=\lambda x+b\,u(t)$，$\lambda<0$。（:numref:`sec_ssm` 中关于离散化
   规则的习题将把保持与其他三种把该方程变成递推的方法进行比较。）
    1. 把 :eqref:`eq_mdl-ode-zoh` 特化到一维，得到
       $\bar a=e^{h\lambda}$ 与 $\bar b=(e^{h\lambda}-1)\,b/\lambda$，
       并求出 $\lambda\to0$ 时 $\bar b$ 的极限。证明对常数输入，递推与方程
       停在同一值处。
    1. 在移动输入的样本 $u(t_n)$ 上，递推解出的是被一个阶梯波驱动的方程。
       论证在平均意义上阶梯波是延迟了 $h/2$ 的输入，并得出：在 $h$ 的一阶
       近似下，时刻 $T$ 的误差大小为
       $\tfrac h2\bigl|\int_0^Te^{\lambda(T-s)}\,b\,u'(s)\,ds\bigr|$。
       对 $\lambda=-1$、$b=1$、$u=\sin$ 与 $T=2$ 求值。它与
       :numref:`subsec_mdl-ode-driven-linear` 的代码单元对 $\lambda=-1$ 打印的
       三个误差有多接近？
    1. 修改该小节的代码单元，使其在每步的中点采样输入，即 $u(t_n+h/2)$。
       此时 $\lambda=-1$ 的误差如何随 $h$ 下降？为什么？
   :exlabel:`ex_mdl-odes-solvers-zero-order-hold`

1. [code] **瞬态增长与非正规性。** ● 正文展示了一个有瞬态增长的矩阵。本习题
   研究增长如何依赖于特征向量之间的夹角，并在动量法中与之重逢。
    1. 对 $\mathbf A_\nu=\left(\begin{smallmatrix}-1&\nu\\0&-2\end{smallmatrix}\right)$
       与 $\mathbf x_0=(0,1)$，证明 $x_1(t)=\nu(e^{-t}-e^{-2t})$，并求出
       $x_1$ 的峰值及其发生的时刻。数值求出使 $\|\mathbf x(t)\|$ 曾经超过
       $\|\mathbf x_0\|$ 的最小 $\nu$。
    1. 把 $\mathbf A_\nu$ 的两个特征向量之间的夹角表示为 $\nu$ 的函数，在特征基下
       表示 $\mathbf x_0$，并把增长解释为两个大分量的相消。
    1. 数值计算 $\max_t\|e^{\mathbf A_\nu t}\|_2$（$\nu=1,5,10,20$），
       并与从 $(0,1)$ 出发的轨迹的峰值比较。为什么前者永不可能小于后者？
    1. $\mathcal L(x)=\tfrac\lambda2x^2$ 上的 heavy-ball 动量法是递推
       $x_{k+1}=(1+\beta-\eta\lambda)x_k-\beta x_{k-1}$，
       它由 :numref:`sec_mdl-euler-runge-kutta` 的习题
       :exref:`ex_mdl-odes-solvers-heavy-ball-ode` 从阻尼振子导出。
       它是线性映射 $(x_{k+1},x_k)=\mathbf M(x_k,x_{k-1})$，其中
       $\mathbf M=\left(\begin{smallmatrix}1+\beta-\eta\lambda&-\beta\\1&0\end{smallmatrix}\right)$。
       证明 $\mathbf M$ 不是正规的，即
       $\mathbf M\mathbf M^\top\ne\mathbf M^\top\mathbf M$（正规矩阵有正交的
       特征向量，无瞬态增长，
       :numref:`subsec_mdl-transient-growth`）。对 $\beta=0.9$，在
       $\eta\lambda=0.1$ 与 $\eta\lambda=3$ 处计算其特征值，并验证两种情形下
       模都是 $\sqrt\beta\approx0.95$。从静止出发运行两者，$x_0=x_{-1}=1$。
       哪次运行中 $\|(x_{k+1},x_k)\|$ 先增长后衰减？增长多少步、达到什么峰值？
       损失的第一步发生了什么？这对把动量运行的最初几次迭代读作发散有何启示？
   :exlabel:`ex_mdl-odes-solvers-transient-growth`

1. **梯度流不会转圈。** 设 $\mathcal L$ 二次连续可微且下有界，考虑梯度流
   $\dot{\mathbf x}=-\nabla\mathcal L(\mathbf x)$。
    1. 证明
       $\tfrac{d}{dt}\mathcal L(\mathbf x(t))=-\|\nabla\mathcal L(\mathbf x(t))\|^2$。
       由此得出：任何轨迹都不会回到它离开过的点，因此梯度流既没有闭轨道
       也没有中心。
    1. 把该恒等式从 $0$ 到 $T$ 积分，证明
       $\min_{t\le T}\|\nabla\mathcal L(\mathbf x(t))\|^2\le(\mathcal L(\mathbf x_0)-\inf\mathcal L)/T$。
       这个界没有用到对损失的哪些假设？
    1. 博弈 $\min_{x_1}\max_{x_2}x_1x_2$——$x_1$ 下降、$x_2$ 上升
       值 $x_1x_2$——具有场 $\dot x_1=-x_2$、
       $\dot x_2=x_1$：即旋转 $\mathbf K$。证明这个场不是任何函数的负梯度。
       （比较 $\partial f_1/\partial x_2$ 与 $\partial f_2/\partial x_1$。）
       于是 (a) 的结论对"训练一个损失"与"训练两个相互对抗的玩家"之间的差异
       说明了什么？
   :exlabel:`ex_mdl-odes-solvers-gradient-flow-orbits`

1. **线性化的边界。**
    1. 场 $\dot x=x^2$ 在原点处的雅可比为 $0$，与正文的两个三次场一样。它的解
       （:numref:`sec_mdl-ode-existence-uniqueness`）对每个起点
       $x_0$ 都成立。找出状态趋近原点的起点。原点是稳定的、不稳定的，还是
       单侧稳定的？Hartman--Grobman 定理对这三个场各有什么结论？
    1. 对阻尼摆，求出最低点静止点从螺旋变为结点时的阻尼 $c$。画出
       $c=0.5$、$c=2$ 与 $c=4$ 时最低点附近的相图，并描述被释放的摆在每种
       情形下如何运动。
    1. 损失 $\mathcal L(w_1,w_2)=\tfrac12(w_1w_2-1)^2$ 是最小深度线性网络的
       损失：两个权重的乘积拟合目标 $1$。写出其梯度流
       $\dot{\mathbf w}=-\nabla\mathcal L(\mathbf w)$，找出所有不动点，
       并分类原点。证明在曲线 $w_1w_2=1$ 的每一点，雅可比的特征值为 $0$ 与
       $-(w_1^2+w_2^2)$。为什么不动点曲线上的任何点都不可能是双曲的？这个负
       特征值仍然告诉了你什么？
   :exlabel:`ex_mdl-odes-solvers-linearization-limits`

[讨论](https://d2l.discourse.group/t/36837)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §38.1]{.kicker}

常微分方程、相图与流<br>**vector fields · Picard–Lindelöf uniqueness · flow bijections · matrix exponential · phase portraits**
:::
:::

::: {.slide title="速度场何时确定唯一的运动？"}
[Motivation]{.kicker}

::: {.cols .vc}
::: {.col}
- **全局 Lipschitz（$\dot{x} = -x, x_0 = 1$）：** 在整个 $[0, T]$ 上有唯一解 $x(t) = e^{-t}$，定义可逆流 $\Phi_t(x_0) = e^{-t}x_0$。
- **非 Lipschitz（$\dot{x} = \sqrt{|x|}, x_0 = 0$）：** 无穷多个解 $x_c(t) = (t-c)^2/4$ 从 $0$ 分叉，破坏唯一性与可逆性。
- **仅局部 Lipschitz（$\dot{x} = x^2, x_0 > 0$）：** 局部唯一，但在有限时刻 $t^\star = 1/x_0$ 爆破到 $\infty$。
:::

::: {.col .fig .big}
@fig:ch38-dyn-well-posed-triad
:::
:::
:::

::: {.slide title="基本运动：指数衰减与旋转"}
[Building Blocks]{.kicker}

::: {.cols .vc}
::: {.col}
- **径向衰减（$\dot{x} = -x$）：** 速度按与距离成正比的方式指向内部，$|x(t)| = e^{-t}|x_0|$ 收缩。
- **正交旋转（$\dot{\mathbf{x}} = \mathbf{K}\mathbf{x}$，$\mathbf{K} = \left(\begin{smallmatrix}0 & -1 \\ 1 & 0\end{smallmatrix}\right)$）：** 由于 $\mathbf{x}^\top\mathbf{K}\mathbf{x} = 0$，速度垂直于位置，在单位角速度下保持长度 $\frac{d}{dt}\|\mathbf{x}\|^2 = 0$。
- **组合的平面螺旋（$\mathbf{A} = -\tfrac12\mathbf{I} + \mathbf{K}$）：** 特征值 $\lambda = -0.5 \pm \mathrm{i}$ 以 $e^{-t/2}$ 衰减，同时以 $1\text{ rad/s}$ 旋转。
:::

::: {.col .fig .big}
@fig:ch38-dyn-decay-plus-rotation
:::
:::
:::

::: {.slide title="贯穿示例：衰减加旋转是螺旋"}
[Vector Fields]{.kicker}

把一半的衰减率与单位旋转组合，得到我们的贯穿平面系统 $\dot{\mathbf{x}} = \mathbf{A}\mathbf{x}$：

::: {.cols .vc}
::: {.col}
- **系统矩阵：** $\mathbf{A} = -\tfrac{1}{2}\mathbf{I} + \mathbf{K} = \left(\begin{smallmatrix}-0.5 & -1 \\ 1 & -0.5\end{smallmatrix}\right)$。
- **长度演化：** 旋转项 $\mathbf{K}$ 保持长度，而 $-\tfrac{1}{2}\mathbf{I}$ 使其收缩：
  $$\frac{d}{dt}\|\mathbf{x}\|^2 = 2\,\mathbf{x}^\top \mathbf{A}\mathbf{x} = -\|\mathbf{x}\|^2$$
- **螺旋轨迹：** 范数按 $\|\mathbf{x}(t)\| = e^{-t/2}\|\mathbf{x}_0\|$ 衰减，同时以 $1$ rad/s 转入不动点 $\mathbf{x}^\star = \mathbf{0}$。
- **特征值特征：** $\mathbf{A}$ 有复特征值 $\lambda = -0.5 \pm \mathrm{i}$（实部 $=$ 衰减率 $-\tfrac{1}{2}$，虚部 $=$ 角速度 $\pm 1$）。
:::

::: {.col .fig}
![](../img/mdl-dyn-ode-field.svg)
:::
:::
:::

::: {.slide title="初值问题及其积分形式"}
[Formal Definitions]{.kicker}

一般的一阶常微分方程在每个点、每个时刻规定一个速度向量，并与一个起始状态配对：

$$\dot{\mathbf{x}}(t) = \mathbf{f}(\mathbf{x}(t), t), \qquad \mathbf{x}(0) = \mathbf{x}_0 \in \mathbb{R}^d$$

- **向量场（$\mathbf{f}: \mathbb{R}^d \times \mathbb{R} \to \mathbb{R}^d$）：** 给每个位置 $\mathbf{x}$ 在时刻 $t$ 分配一个速度箭头 $\mathbf{f}(\mathbf{x}, t)$。当 $\mathbf{f}(\mathbf{x})$ 不依赖 $t$ 时（箭头静止而粒子移动），系统是**自治的**。
- **轨迹（$\mathbf{x}(t)$）：** 经过 $\mathbf{x}_0$ 的可微曲线，其切线 $\dot{\mathbf{x}}(t)$ 在每个时刻都与当地的箭头 $\mathbf{f}(\mathbf{x}(t), t)$ 一致。
- **等价的积分形式：** 用微积分基本定理把两边从 $0$ 到 $t$ 积分，状态可表达为初始值加上累积速度：
  $$\mathbf{x}(t) = \mathbf{x}_0 + \int_0^t \mathbf{f}(\mathbf{x}(s), s)\,ds$$
:::

::: {.slide title="唯一性何时失效：非 Lipschitz 分叉"}
[Counterexample]{.kicker}

若速度在一点附近变化过快，单一初始条件可以生出无穷多条合法轨迹：

::: {.cols .vc}
::: {.col}
- **扇形方程：** 考虑从静止出发（$x_0 = 0$）的 $\dot{x} = \sqrt{|x|}$。
- **无穷多解：** 除 $x(t) \equiv 0$ 外，粒子可以在 $0$ 处等待任意出发时刻 $c \ge 0$，然后沿一条抛物线离开：
  $$x_c(t) = \begin{cases} 0, & t \le c \\ (t - c)^2 / 4, & t > c \end{cases}$$
- **根源：** 当 $x \to 0^+$ 时 $\frac{d}{dx}\sqrt{x} = \frac{1}{2\sqrt{x}} \to \infty$。在原点附近，没有线性常数 $L$ 能约束 $|f(x) - f(0)| \le L|x - 0|$。
:::

::: {.col .fig}
![](../img/mdl-dyn-uniqueness-fan.svg)
:::
:::
:::

::: {.slide title="Picard 迭代：用积分构造解"}
[Constructive Existence]{.kicker}

::: {.cols .vc}
::: {.col}
**Picard 积分算子** $P$ 把任何连续路径 $\boldsymbol{\varphi}$ 映到一条改进的路径：

$$(P\boldsymbol{\varphi})(t) = \mathbf{x}_0 + \int_0^t \mathbf{f}(\boldsymbol{\varphi}(s), s)\,ds$$

- **不动点等价：** $\boldsymbol{\varphi} = P\boldsymbol{\varphi}$ 当且仅当 $\boldsymbol{\varphi}$ 解该 ODE。
- **Banach 压缩：** 当 $\mathbf{f}$ 全局 $L$-Lipschitz 时，取 $\delta = 1/(2L)$ 使路径距离每步减半，且 $\lceil 2LT \rceil$ 次一致重启覆盖任何时间跨度 $[0, T]$。
:::

::: {.col .fig}
@fig:ch38-dyn-picard-fixed-point
:::
:::
:::

::: {.slide title="Picard–Lindelöf 存在唯一性定理"}
[Core Theorem]{.kicker}

一个对向量场随点变化速度的全局界，使 Picard 算子 $P$ 成为严格压缩：

::: {.d2l-note .rule}
**Theorem (Picard–Lindelöf):** If $\mathbf{f}(\mathbf{x}, t)$ is continuous in $t$ and **globally $L$-Lipschitz** in $\mathbf{x}$,
$$\|\mathbf{f}(\mathbf{x}, t) - \mathbf{f}(\mathbf{y}, t)\| \le L\,\|\mathbf{x} - \mathbf{y}\| \qquad \text{for all } \mathbf{x}, \mathbf{y} \in \mathbb{R}^d,\; t \in [0, T],$$
then $\dot{\mathbf{x}} = \mathbf{f}(\mathbf{x}, t)$, $\mathbf{x}(0) = \mathbf{x}_0$ has **exactly one** solution on $[0, T]$ for every $\mathbf{x}_0$ and every $T > 0$.
:::

- **短区间上的压缩：** 以 $d(\boldsymbol{\varphi}, \boldsymbol{\psi}) = \max_{t \le \delta}\|\boldsymbol{\varphi}(t) - \boldsymbol{\psi}(t)\|$ 度量路径距离，把 Lipschitz 常数穿过积分给出：
  $$d(P\boldsymbol{\varphi}, P\boldsymbol{\psi}) \le \int_0^\delta L\,\|\boldsymbol{\varphi}(s) - \boldsymbol{\psi}(s)\|\,ds \le L\delta\,d(\boldsymbol{\varphi}, \boldsymbol{\psi})$$
- **全局延拓：** 取 $\delta = \frac{1}{2L}$，距离在每一步 Picard 迭代中减半，保证了 $[0, \delta]$ 上的收敛与唯一性。由于 $L$ 是全局的，$\delta$ 不依赖于状态，所以 $\lceil 2LT \rceil$ 次重启覆盖整个 $[0, T]$。
:::

::: {.slide title="仅局部 Lipschitz 而无全局界：爆破"}
[Limits of the Theorem]{.kicker}

::: {.cols .vc}
::: {.col}
当 $f(x) = x^2$ 只是*局部* Lipschitz（在 $|x| \le \rho$ 上 $L_\rho = 2\rho$）时，解在有限时间内逃逸到 $+\infty$：

$$\dot{x} = x^2, \quad x(0) = x_0 > 0 \;\Longrightarrow\; x(t) = \frac{x_0}{1 - x_0 t}$$

- **定理为何失效：** 随 $x(t)$ 增长，安全的 Picard 步长 $\delta_\rho = 1/(2L_\rho) = 1/(4\rho)$ 收缩，各次重启的时间可能加起来只有有限的长度。它们只保证解在一段时间内存在；爆破时刻 $t^\star = 1/x_0$ 可从公式读出。
:::

::: {.col .fig}
@fig:ch38-dyn-finite-time-blowup
:::
:::
:::

::: {.slide title="流映射是空间上的光滑双射"}
[Flow Maps & Invertibility]{.kicker}

::: {.cols .vc}
::: {.col}
固定一个全局 Lipschitz 的向量场并改变 $\mathbf{x}_0$，定义了**流映射** $\Phi_t(\mathbf{x}_0) = \mathbf{x}(t)$：

$$\Phi_0 = \mathrm{id}, \qquad \Phi_{t+s} = \Phi_t \circ \Phi_s, \qquad \Phi_t^{-1} = \Phi_{-t}$$

- **双射与不交叉：** 时间反转（$\dot{\mathbf{y}} = -\mathbf{f}(\mathbf{y}, T-s)$）同样全局 $L$-Lipschitz，因此不同轨迹在时空中永不交叉，且 $\Phi_T : \mathbb{R}^d \to \mathbb{R}^d$ 是光滑双射。
:::

::: {.col .fig}
@fig:ch38-dyn-flow-group-bijection
:::
:::
:::

::: {.slide title="线性系统与矩阵指数级数"}
[Linear ODEs]{.kicker}

正如 $\dot{x} = ax$ 由 $x(t) = e^{at}x_0$ 求解，$d$ 维线性系统 $\dot{\mathbf{x}} = \mathbf{A}\mathbf{x}$ 由**矩阵指数**幂级数求解：

$$e^{\mathbf{A}t} = \sum_{k=0}^\infty \frac{(\mathbf{A}t)^k}{k!} = \mathbf{I} + t\mathbf{A} + \frac{t^2}{2}\mathbf{A}^2 + \frac{t^3}{6}\mathbf{A}^3 + \cdots$$

- **普遍收敛：** 谱范数的次可乘性（$\|\mathbf{A}^k\| \le \|\mathbf{A}\|^k$）保证级数逐项被收敛的标量指数 $e^{\|\mathbf{A}\||t|}$ 控制。
- **逐项求导：** 对级数求导表明 $\mathbf{x}(t) = e^{\mathbf{A}t}\mathbf{x}_0$ 是唯一的 Picard–Lindelöf 解（$L = \|\mathbf{A}\|_2$）：
  $$\frac{d}{dt}e^{\mathbf{A}t} = \sum_{k=1}^\infty \frac{\mathbf{A}^k t^{k-1}}{(k-1)!} = \mathbf{A}\sum_{j=0}^\infty \frac{(\mathbf{A}t)^j}{j!} = \mathbf{A}e^{\mathbf{A}t}$$
:::

::: {.slide title="谱解耦为独立的特征模态"}
[Eigendecomposition]{.kicker}

::: {.cols .vc}
::: {.col}
对角化 $\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$ 使 $(\mathbf{A}t)^k = \mathbf{V}(\boldsymbol{\Lambda}t)^k\mathbf{V}^{-1}$ 发生伸缩相消，并解耦矩阵指数：

$$e^{\mathbf{A}t} = \mathbf{V}\,\mathrm{diag}\!\left(e^{\lambda_1 t}, \ldots, e^{\lambda_d t}\right)\mathbf{V}^{-1}$$

- **模态叠加：** 展开 $\mathbf{x}_0 = \sum_{j=1}^d c_j\mathbf{v}_j$ 把系统解耦为 $d$ 个独立的标量指数 $\mathbf{x}(t) = \sum_{j=1}^d c_j e^{\lambda_j t}\mathbf{v}_j$。
:::

::: {.col .fig}
@fig:ch38-dyn-spectral-decoupling
:::
:::
:::

::: {.slide title="平面螺旋的闭式矩阵指数"}
[Commuting Matrices]{.kicker}

::: {.cols .vc}
::: {.col}
由于 $-\tfrac12\mathbf{I}$ 与 $\mathbf{K}$ 交换，$e^{(-\frac12\mathbf{I} + \mathbf{K})t} = e^{-t/2\mathbf{I}}e^{\mathbf{K}t}$：

$$e^{\mathbf{A}t} = e^{-t/2}\begin{pmatrix}\cos t & -\sin t \\ \sin t & \cos t\end{pmatrix}$$

- **$\mathbf{K}$ 的循环幂：** 因为 $\mathbf{K}^2 = -\mathbf{I}$，偶数次幂之和为 $\cos t\,\mathbf{I}$，奇数次幂之和为 $\sin t\,\mathbf{K}$。
- **不交换的警告：** 当 $\mathbf{P}\mathbf{Q} \neq \mathbf{Q}\mathbf{P}$ 时，$e^{\mathbf{P}+\mathbf{Q}} \neq e^{\mathbf{P}}e^{\mathbf{Q}}$。
:::

::: {.col .fig}
@fig:ch38-dyn-spiral-matrix-exp
:::
:::
:::

::: {.slide title="矩阵复合利息只以 O(1/n) 收敛"}
[Numerical Verification]{.kicker}

沿线性场取 $n$ 个长度为 $t/n$ 的短步，得到复合利息近似 $(\mathbf{I} + t\mathbf{A}/n)^n \approx e^{\mathbf{A}t}$，其在每个特征值上的误差由 $\log(1 + z) = z - z^2/2 + \cdots$ 支配：

$$\left(1 + \frac{\lambda t}{n}\right)^n \approx e^{\lambda t}\left(1 - \frac{(\lambda t)^2}{2n}\right) \;\Longrightarrow\; \text{error at } t = 2 \text{ is } \frac{|\lambda t|^2}{2n}e^{-1} = \frac{2.5\,e^{-1}}{n} \approx \frac{0.92}{n}$$

@!odes-solvers-matrix-exponential
:::

::: {.slide title="特征值谱与平面相图"}
[Stability Classification]{.kicker}

把每个特征值写成 $\lambda_j = a_j + \mathrm{i}\,b_j$，模态幅度按 $|e^{\lambda_j t}| = e^{a_j t}$ 缩放，同时以角速度 $b_j$ 旋转：

::: {.cols .vc}
::: {.col}
- **渐近稳定性（$\max_j a_j < 0$）：** 每个模态都以最慢特征值 $-\max_j \operatorname{Re}\lambda_j$ 定下的速率衰减到 $\mathbf{0}$。
- **不稳定性（$\max_j a_j > 0$）：** 任何沿扩张特征向量 $\mathbf{v}_j$ 有分量的初始状态都指数逃逸。
- **梯度流与博弈：** 连续时间的梯度下降 $\dot{\mathbf{x}} = -\mathbf{H}\mathbf{x}$ 有对称黑塞矩阵 $\mathbf{H}$，特征值纯为实数（只产生结点与鞍点，上排）；而 GAN 这类 min-max 博弈有复特征值，在中心或螺旋中转圈（下排）。
:::

::: {.col .fig}
![](../img/mdl-dyn-phase-portraits.svg)
:::
:::
:::

::: {.slide title="受驱线性系统与常数变易"}
[State Space Models]{.kicker}

在连续时间状态空间模型（SSM）中，外部输入序列 $\mathbf{u}(t)$ 通过输入矩阵 $\mathbf{B}$ 驱动隐状态：

$$\dot{\mathbf{x}}(t) = \mathbf{A}\mathbf{x}(t) + \mathbf{B}\mathbf{u}(t), \qquad \mathbf{x}(0) = \mathbf{x}_0$$

- **积分因子（$e^{-\mathbf{A}t}$）：** 沿自由运动把状态拉回 $t = 0$，用乘积法则消去 $\mathbf{A}\mathbf{x}$ 项：
  $$\frac{d}{dt}\left(e^{-\mathbf{A}t}\mathbf{x}(t)\right) = e^{-\mathbf{A}t}\big(\dot{\mathbf{x}}(t) - \mathbf{A}\mathbf{x}(t)\big) = e^{-\mathbf{A}t}\mathbf{B}\mathbf{u}(t)$$
- **常数变易公式：** 从 $0$ 到 $t$ 积分并乘以 $e^{\mathbf{A}t}$，状态可表达为衰减后的起点加上对所有过去输入的卷积：
  $$\mathbf{x}(t) = e^{\mathbf{A}t}\mathbf{x}_0 + \int_0^t e^{\mathbf{A}(t-s)}\,\mathbf{B}\mathbf{u}(s)\,ds$$
:::

::: {.slide title="零阶保持：SSM 的精确离散化"}
[Exact Recurrence]{.kicker}

::: {.cols .vc}
::: {.col}
让输入在每步内保持常数（在 $[t_n, t_n + h)$ 上 $\mathbf{u}(s) = \mathbf{u}_n$），得到状态空间模型（S4、Mamba）的**精确 ZOH 递推**：

$$\mathbf{x}_{n+1} = \bar{\mathbf{A}}\,\mathbf{x}_n + \bar{\mathbf{B}}\,\mathbf{u}_n, \quad \bar{\mathbf{A}} = e^{\mathbf{A}h}, \quad \bar{\mathbf{B}} = \mathbf{A}^{-1}\big(e^{\mathbf{A}h} - \mathbf{I}\big)\mathbf{B}$$

- **无条件稳定：** 只要 $\operatorname{Re}\lambda < 0$，对*每个*步长 $h > 0$ 都有 $|\bar{a}| = e^{h\operatorname{Re}\lambda} < 1$（在 $\lambda = -50, h = 0.05$ 时，$\bar{a} = e^{-2.5} \approx 0.082$，而 Euler 的 $1 + h\lambda = -1.5$ 会爆炸）。
:::

::: {.col .fig}
@fig:ch38-dyn-zoh-exact-ssm
:::
:::
:::

::: {.slide title="跨快慢模态度量零阶保持"}
[Numerical Experiment]{.kicker}

以每步内保持常数的方式把 $\dot{x} = \lambda x + \sin t$ 积分到 $T = 2$，对移动的正弦波只带来 $O(h)$ 的保持误差，永不失稳——即使 $h|\lambda| = 25$：

@!mdl-odes-zero-order-hold

::: {.d2l-note}
在 $\lambda = -50$ 与 $h = 0.5$ 时，步长是弛豫时间 $1/|\lambda|$ 的 $25\times$，ZOH 递推却依然稳如磐石（$e^{h\lambda} = 1.4 \times 10^{-11}$，误差 $1.6 \times 10^{-3}$），而 $1 + h\lambda = -24$ 会爆炸。
:::
:::

::: {.slide title="非正规矩阵与衰减前的瞬态增长"}
[Transient Dynamics]{.kicker}

::: {.cols .vc}
::: {.col}
当 $\mathbf{A}\mathbf{A}^\top \neq \mathbf{A}^\top\mathbf{A}$ 时，近乎平行的特征向量可在渐近衰减之前造成可观的瞬态增长：

$$\dot{\mathbf{x}} = \begin{pmatrix}-1 & 10 \\ 0 & -2\end{pmatrix}\mathbf{x}, \quad \mathbf{x}_0 = \begin{pmatrix}0 \\ 1\end{pmatrix} \;\Longrightarrow\; x_1(t) = 10\left(e^{-t} - e^{-2t}\right)$$

- **$2.5\times$ 范数尖峰：** 虽然 $\lambda_1 = -1, \lambda_2 = -2 < 0$，特征向量相距 $5.7^\circ$，因此 $\|\mathbf{x}(t)\|$ 在 $t = \log 2$ 处攀升到 $2.51$ 后才衰减（解释了动量法早期的尖峰）。
:::

::: {.col .fig}
@fig:ch38-dyn-nonnormal-transient
:::
:::
:::

::: {.slide title="双曲不动点处的局部线性化"}
[Nonlinear Systems]{.kicker}

::: {.cols .vc}
::: {.col}
在不动点 $\mathbf{f}(\mathbf{x}^\star) = \mathbf{0}$ 附近，光滑的非线性 ODE 表现得像其雅可比线性化 $\dot{\boldsymbol{\delta}} = \mathbf{J}(\mathbf{x}^\star)\boldsymbol{\delta}$：

- **Hartman–Grobman 定理：** 若 $\mathbf{x}^\star$ 是**双曲的**（对所有 $j$ 有 $\operatorname{Re}\lambda_j \neq 0$），则局部非线性流在拓扑共轭意义下等同于 $\dot{\boldsymbol{\delta}} = \mathbf{J}\boldsymbol{\delta}$。
- **阻尼摆（$\ddot{\phi} + 0.5\dot{\phi} + \sin\phi = 0$）：** 悬垂的最低点 $(0, 0)$ 有 $\lambda = -0.25 \pm 0.97\mathrm{i}$（稳定螺旋）；倒立的最高点 $(\pi, 0)$ 有 $\lambda = +0.78, -1.28$（不稳定鞍点）。
:::

::: {.col .fig .big}
@fig:ch38-dyn-hartman-grobman-pendulum
:::
:::
:::

::: {.slide title="概念自检：唯一性、谱与离散化"}
[Concept Check]{.kicker}

检验你对向量场、矩阵指数与局部稳定性的理解：

1. **全局存在与唯一性：** 标量场 $\dot{x} = \tanh(x)$、$\dot{x} = x^3$ 与 $\dot{x} = |x|^{1/3}$ 中，哪一个保证从每个起点 $x_0 \in \mathbb{R}$ 出发在 $[0, T]$ 上都有唯一轨迹？
2. **梯度流相图：** 二次可微损失 $\mathcal{L}$ 上的连续时间梯度下降 $\dot{\mathbf{x}} = -\nabla\mathcal{L}(\mathbf{x})$，可能绕某个临界点 $\mathbf{x}^\star$ 转圈吗？
3. **SSM 步长稳定性：** 对以步长 $h = 0.1$ 离散化的 $\dot{x} = -100x + u(t)$，比较精确 ZOH 状态乘子 $\bar{a}$ 与朴素的线性乘子 $1 + h\lambda$。

::: {.d2l-note .fragment .fade-up}
**Answers:**

1. 只有 $\dot{x} = \tanh(x)$（全局 Lipschitz，$L = \max \operatorname{sech}^2(x) = 1$）。场 $x^3$ 对 $x_0 \ne 0$ 在有限时间爆破，而 $|x|^{1/3}$ 在 $x_0 = 0$ 处违反 Lipschitz 唯一性。
2. **不能：** 在任何临界点，$-\nabla\mathcal{L}$ 的雅可比是负的对称黑塞矩阵 $-\mathbf{H}(\mathbf{x}^\star)$，其特征值纯为实数（$\mathrm{i}b_j = 0$）。梯度流形成结点与鞍点，永不是螺旋或中心。
3. 精确 ZOH 给出 $\bar{a} = e^{-10} \approx 4.5 \times 10^{-5}$（稳定收缩），而 $1 + h\lambda = 1 - 10 = -9$ 每步放大 $9\times$。
:::
:::

::: {.slide title="总结：常微分方程与流"}
[Key Takeaways]{.kicker}

| 概念 | 数学形式 | 深度学习与系统中的角色 |
| :--- | :--- | :--- |
| **Picard–Lindelöf 定理** | $\|\mathbf{f}(\mathbf{x},t) - \mathbf{f}(\mathbf{y},t)\| \le L\|\mathbf{x} - \mathbf{y}\|$ | 保证 $[0, T]$ 上轨迹唯一、不交叉 |
| **双射流映射** | $\Phi_T(\mathbf{x}_0) = \mathbf{x}(T)$，$\Phi_T^{-1} = \Phi_{-T}$ | 使神经 ODE 与连续归一化流可逆 |
| **矩阵指数** | $e^{\mathbf{A}t} = \mathbf{V}\mathrm{diag}(e^{\lambda_1 t}, \ldots, e^{\lambda_d t})\mathbf{V}^{-1}$ | 把线性动力学解耦为 $d$ 个独立特征模态 |
| **特征值稳定性** | $\lambda_j = a_j + \mathrm{i}b_j \implies |e^{\lambda_j t}| = e^{a_j t}$ | 实部 $a_j < 0$ 定衰减率；虚部 $b_j$ 定旋转 |
| **零阶保持（ZOH）** | $\mathbf{x}_{n+1} = e^{\mathbf{A}h}\mathbf{x}_n + \mathbf{A}^{-1}(e^{\mathbf{A}h}-\mathbf{I})\mathbf{B}\mathbf{u}_n$ | 状态空间模型的精确、无条件稳定递推 |
| **雅可比线性化** | $\dot{\boldsymbol{\delta}} = \mathbf{J}(\mathbf{x}^\star)\boldsymbol{\delta} + o(\|\boldsymbol{\delta}\|)$ | 分类不动点（梯度流中的极小值与鞍点） |
:::
