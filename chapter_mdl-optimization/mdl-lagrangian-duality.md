# Duality
:label:`sec_mdl-lagrangian-duality`

当一个迭代求解器停止改进并报告收敛时，一个自然的问题是：它返回的点真的是最优的吗？对于无约束的凸函数，梯度为零便可立刻了结这个问题
（:numref:`sec_mdl-convexity`）。然而在带有约束时，最优解通常落在边界上且梯度不为零
（:numref:`sec_mdl-constrained-optimization-duality`），于是这个简单的检验就失效了。因此，无论是数值求解器还是数学证明，都需要另一种工具：关于最优值的可靠下界。在本节中，我们将建立一套系统的方法来构造这样的界，并揭示 KKT 条件中的拉格朗日乘子究竟度量了什么。

为了具体感受其中的困难，回到 :numref:`subsec_mdl-kkt-conditions` 中的裁剪问题。在那里，我们在单位圆盘 $\|\mathbf{x}\| \le 1$ 上极小化到目标点 $\mathbf{x}_0 = (3, 4)$ 的平方距离
$\tfrac12\|\mathbf{x} - \mathbf{x}_0\|^2$，得到最优解
$\mathbf{x}^\star = (0.6, 0.8)$，最优值为 $8$。（这里我们写 $\mathbf{x}_0$ 而不是 $\mathbf{y}$，把 $\mathbf{y}$ 留给标签以及后文凸共轭的自变量。）现在假设某个迭代求解器停在了 $\mathbf{x} = (0.55, 0.835)$。这个点是可行的，因为
$\|\mathbf{x}\|^2 = 0.9997 \le 1$，其目标函数值为 $8.01$。我们如何判断 $8.01$ 是已接近最优，还是圆盘内的其他某个点能取到 $7$？真正最优点的梯度是 $(-2.4, -3.2)$，远非零，而圆盘内有无穷多个点，逐点检查根本不可行。

关键思想是把约束折入目标函数。在目标函数上加上约束函数
$\tfrac12(\|\mathbf{x}\|^2 - 1)$ 的非负倍数 $\lambda \ge 0$。在每个可行点处，这一项都非正，因此在*整个* $\mathbb{R}^2$ 上极小化修改后的目标函数，所得值必然不超过约束最优值。每个 $\lambda \ge 0$ 的选择都通过一次无约束极小化给出一个下界，而 $\lambda = 4$ 给出的界是 $8$——这立刻证明求解器的 $8.01$ 距最优解不超过 $0.01$。寻找最紧的这样的界，就定义了一个伴随的优化问题，即*对偶问题*。令人惊讶的是，即使原问题不是凸的，对偶问题也总是凸的。对于具有严格可行点的凸问题，其最优值与约束最优值相等，且它的最优乘子告诉我们：放松每条约束时，最优值会以多快的速度改善。

接下来，我们先用这个构造界的思想证明裁剪问题的最优性，并陈述*弱对偶性*——一个对任何优化问题都成立的两行论证。然后我们为凸问题建立*强对偶性*，其证明包含本节唯一一个微妙的几何步骤，并把最优乘子解释为*影子价格*，从而把权重衰减与范数约束直接联系起来。在引入*凸共轭*这一便捷工具来计算线性约束问题的对偶（初次阅读时可略过）之后，我们将逐一研究三个富有启发性的例子：支持向量机、注水功率分配，以及一个最佳对偶界严格低于其最优值的非凸问题。所有计算都小到 NumPy 足以胜任，绘图则交给 `d2l`。

```{.python .input #mdl-lagrangian-duality-duality}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #mdl-lagrangian-duality-duality}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #mdl-lagrangian-duality-duality}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #mdl-lagrangian-duality-duality}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## The Dual Problem
:label:`subsec_mdl-dual-problem`

我们的第一个目标是证明裁剪问题没有任何可行点能取得低于 $8$ 的值，而无需逐点检查。本节中的每个下界都建立在一个初等观察之上：在任何可行点处，每个不等式约束函数都非正。

### A Lower Bound from One Multiplier

回顾裁剪问题：极小化
$f(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{x}_0\|^2$，其中
$\mathbf{x}_0 = (3, 4)$，约束为
$g(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|^2 - 1) \le 0$。在 $g$ 中带上因子
$\tfrac12$ 只是让它的梯度恰好等于 $\mathbf{x}$。由 KKT 条件我们已经知道解：
$\mathbf{x}^\star = \mathbf{x}_0 / \|\mathbf{x}_0\| = (0.6, 0.8)$，最优值
$p^\star = \tfrac12(5 - 1)^2 = 8$，最优乘子
$\lambda^\star = 4$，由平稳性条件
$\nabla f(\mathbf{x}^\star) + \lambda^\star \mathbf{x}^\star = (-2.4, -3.2) + 4\,(0.6, 0.8) = \mathbf{0}$ 确定。

现在任取一个乘子 $\lambda \ge 0$ 和任意可行点 $\mathbf{x}$。
由于 $g(\mathbf{x}) \le 0$ 且 $\lambda \ge 0$，二者的乘积
$\lambda g(\mathbf{x})$ 非正，也就是说
$f(\mathbf{x}) + \lambda g(\mathbf{x}) \le f(\mathbf{x})$。在
整个 $\mathbb{R}^2$ 上极小化左端只会让它更小，所以那个无约束极小值至多为 $f(\mathbf{x})$。由于这对每个可行的 $\mathbf{x}$ 都成立，它对最好的可行 $\mathbf{x}$ 也成立：

$$
\min_{\mathbf{x} \in \mathbb{R}^2} \bigl[ f(\mathbf{x}) + \lambda g(\mathbf{x}) \bigr]
\;\le\; \min_{\|\mathbf{x}\| \le 1} f(\mathbf{x}) \;=\; p^\star
\qquad \textrm{for every } \lambda \ge 0 .
$$

让我们显式地计算左端。被极小化的函数是拉格朗日函数
$\mathcal{L}(\mathbf{x}, \lambda) = \tfrac12\|\mathbf{x} - \mathbf{x}_0\|^2 + \tfrac\lambda2(\|\mathbf{x}\|^2 - 1)$。
对任意 $\lambda \ge 0$，它是 $\mathbf{x}$ 的凸二次函数，其 Hessian 为 $(1 + \lambda)\mathbf{I}$，所以它唯一的极小点出现在梯度
$(\mathbf{x} - \mathbf{x}_0) + \lambda \mathbf{x}$ 为零之处：
$\mathbf{x}(\lambda) = \mathbf{x}_0 / (1 + \lambda)$。增大 $\lambda$
会把 $\mathbf{x}_0$ 更强地收缩向原点。把
$\mathbf{x}(\lambda)$ 代回拉格朗日函数——利用
$\mathbf{x}(\lambda) - \mathbf{x}_0 = -\lambda\mathbf{x}_0 / (1 + \lambda)$ 与
$\|\mathbf{x}_0\|^2 = 25$——得到
$\tfrac12\|\mathbf{x}(\lambda) - \mathbf{x}_0\|^2 = \tfrac{25}{2}\lambda^2/(1+\lambda)^2$
和 $\tfrac\lambda2\|\mathbf{x}(\lambda)\|^2 = \tfrac{25}{2}\lambda/(1+\lambda)^2$。
把这两个分式合并会约去一个因子 $(1 + \lambda)$，留下作为 $\lambda$ 的简单函数的极小值：

$$
q(\lambda) \;=\; \frac{25}{2}\,\frac{\lambda}{1 + \lambda} \;-\; \frac{\lambda}{2}.
$$
:eqlabel:`eq_mdl-opt-ball-dual`

这两项朝相反的方向拉扯。随着 $\lambda$ 增大，第一项升向 $12.5$，而第二项——来自 $g$ 内部的常数 $-\tfrac12$——线性地无界下降。最紧的下界就在这两种效应平衡之处。

代入几个具体数值可以让这个平衡变得直观：$q(0) = 0$、
$q(1) = 5.75$、$q(2) = 7.33$、$q(3) = 7.875$、$q(4) = 8$、$q(5) = 7.92$、
$q(8) = 7.11$。这些值中的每一个都是 $p^\star$ 的有效下界。求导得
$q'(\lambda) = \tfrac{25}{2(1 + \lambda)^2} - \tfrac12$，它在
$(1 + \lambda)^2 = 25$，即 $\lambda = 4$ 时为零。由于
$q''(\lambda) = -25/(1 + \lambda)^3 < 0$，$\lambda = 4$ 是唯一的最大值点，
取值 $q(4) = 10 - 2 = 8 = p^\star$。最佳下界等于真正的最优值，而达到它的乘子正是 KKT 乘子。这证明求解器的值 $8.01$ 距最优不超过 $0.01$；即便是像 $\lambda = 3$ 这样未经优化的猜测，也已经能证明它不超过 $0.135$。

为什么 $\lambda = 4$ 恰好命中最优值？看拉格朗日极小点处的约束值：
$g(\mathbf{x}(\lambda)) = \tfrac12\bigl(25/(1 + \lambda)^2 - 1\bigr)$。当
$\lambda < 4$ 时，乘子太弱，不足以把极小点拉入单位圆盘（例如
$\mathbf{x}(1) = (1.5, 2)$ 的范数是 $2.5$），于是
$g(\mathbf{x}(\lambda)) > 0$，界反映的是一个不可行点。当
$\lambda > 4$ 时，乘子把极小点拉得过于靠内（例如
$\mathbf{x}(8)$ 的范数是 $\tfrac59$），于是
$\lambda g(\mathbf{x}(\lambda)) < 0$ 把界重新拉低。恰好在 $\lambda = 4$ 时，
极小点 $\mathbf{x}(4) = (0.6, 0.8)$ 落在边界圆上，惩罚项
$\lambda g(\mathbf{x}(\lambda))$ 为零，界与某个可行点的目标值重合。

让我们在 $\lambda$ 的一组网格上画出 $q(\lambda)$ 与 $p^\star$，
看看这些界的表现如何。

```{.python .input #mdl-lagrangian-duality-a-lower-bound-from-one-multiplier}
x0 = np.array([3.0, 4.0])                             # the point to clip
f = lambda x: 0.5 * np.sum((x - x0) ** 2)             # objective
g = lambda x: 0.5 * (np.sum(x ** 2) - 1.0)            # constraint g(x) <= 0
x_of = lambda lam: x0 / (1 + lam)                     # minimizer of L(., lam)
q = lambda lam: f(x_of(lam)) + lam * g(x_of(lam))     # dual function
p_star = f(x0 / np.linalg.norm(x0))                   # value at the clipped point
lams = np.linspace(0.0, 12.0, 1201)
qs = np.array([q(l) for l in lams])
d2l.plot(lams, [qs, np.full_like(lams, p_star)], 'lambda', 'value',
         legend=['dual function q(lambda)', 'p* = 8'])
```

所得曲线是凹的，并且处处位于水平线 $p^\star = 8$ 之下，仅在 $\lambda = 4$ 处与其相切。令人意外的是，这里的凹性与圆盘的几何毫无关系：正如我们即将证明的，对偶函数对*每一个*优化问题都是凹的。

### The Lagrange Dual Function

上面的构造界论证没有用到裁剪问题的任何特殊性。让我们把同样的构造应用于
:numref:`subsec_mdl-kkt-conditions` 中的一般约束问题，

$$
\min_{\mathbf{x} \in \mathcal{D}}\; f(\mathbf{x}) \quad \textrm{subject to} \quad
g_i(\mathbf{x}) \le 0,\; i = 1, \ldots, m, \qquad h_j(\mathbf{x}) = 0,\; j = 1, \ldots, p,
$$

其最优值为 $p^\star$，定义为 $f$ 在所有可行点上的下确界（若不存在可行点，则 $p^\star = +\infty$）。这里
$\mathcal{D}$ 是 $f$ 和所有约束函数定义其上的定义域；除非我们把某个集合保留为硬约束——正如本节末尾对偶间隙例子中对 $[0, 1]$ 的处理——它就是 $\mathbb{R}^n$。拉格朗日函数为每条约束引入一个乘子，

$$
\mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu})
= f(\mathbf{x}) + \sum_{i=1}^m \lambda_i\, g_i(\mathbf{x}) + \sum_{j=1}^p \nu_j\, h_j(\mathbf{x}),
$$

其中不等式约束对应 $\lambda_i \ge 0$，等式约束对应 $\nu_j \in \mathbb{R}$（符号不受限制）。我们写 $\boldsymbol{\lambda} \succeq 0$ 表示对每个分量 $i$ 都有 $\lambda_i \ge 0$。

固定乘子、在 $\mathbf{x}$ 上极小化拉格朗日函数，就把我们的下界构造变成了
$(\boldsymbol{\lambda}, \boldsymbol{\nu})$ 的函数。
**拉格朗日对偶函数**是

$$
q(\boldsymbol{\lambda}, \boldsymbol{\nu}) = \inf_{\mathbf{x} \in \mathcal{D}}\; \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu}).
$$
:eqlabel:`eq_mdl-opt-dual-function`

换言之，$q(\boldsymbol{\lambda}, \boldsymbol{\nu})$ 问的是：一旦我们去掉硬约束、代之以由 $\boldsymbol{\lambda}$ 和 $\boldsymbol{\nu}$ 加权的线性惩罚，$f$ 能降到多低。对裁剪问题，这给出了 :eqref:`eq_mdl-opt-ball-dual`。一般而言，下确界未必取到，甚至可能是 $-\infty$。例如，设在约束 $-x \le 0$ 下极小化 $x$：拉格朗日函数 $(1 - \lambda)x$ 除 $\lambda = 1$ 外都下方无界，所以 $q(1) = 0$，而对所有其他 $\lambda$ 有 $q(\lambda) = -\infty$。$-\infty$ 的界虽然平凡地有效，却毫无用处。使 $q(\boldsymbol{\lambda}, \boldsymbol{\nu}) > -\infty$ 的乘子集合称为 $q$ 的*有效定义域*；当我们在下文推导支持向量机对偶时，这个隐式的定义域限制会以显式等式约束的形式浮现。

$q$ 的两条基本性质对 $f$、$g_i$、$h_j$ 不做任何假设——连凸性或可微性都不需要。

**命题（对偶函数是凹的）。** *对任意原问题，:eqref:`eq_mdl-opt-dual-function` 中的
$q(\boldsymbol{\lambda}, \boldsymbol{\nu})$ 都是凹的。*

**证明。**固定任意 $\mathbf{x} \in \mathcal{D}$。由于乘子以线性方式进入
$\mathcal{L}$，映射
$(\boldsymbol{\lambda}, \boldsymbol{\nu}) \mapsto \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu})$
是仿射的。对偶函数 $q$ 是这族仿射函数的逐点下确界。它的**下方图**——位于其图象上或下方的点的集合——因此是这些仿射函数下方半空间的交。由于凸集的任意交仍是凸的，所以 $q$ 是凹的。
$\blacksquare$

:numref:`fig_mdl-opt-dual-envelope` 为裁剪问题画出了这一构造。每条虚线是某个固定 $\mathbf{x}$ 的拉格朗日函数作为 $\lambda$ 的函数，而 $q$ 是位于它们全体之下的曲线。裁剪问题的目标函数碰巧是凸的，但论证从未用到这一点：无论 $f$ 和 $g$ 形状如何，直线的下包络都是凹的。

![裁剪问题的对偶函数作为下包络。每个固定 $\mathbf{x}$ 贡献一条直线 $\lambda \mapsto \mathcal{L}(\mathbf{x}, \lambda)$（虚线），而 $q(\lambda)$ 是这些直线在 $\lambda$ 处取到的最低值。图中画出的直线属于极小点 $\mathbf{x}(\lambda) = \mathbf{x}_0/(1+\lambda)$ 的若干 $\lambda$ 值，每条都在自己的 $\lambda$ 处与 $q$ 相切（圆点）。$\mathbf{x}^\star = \mathbf{x}(4)$ 对应的直线是平的，因为 $g(\mathbf{x}^\star) = 0$；它在最大值 $d^\star = q(4) = p^\star = 8$ 处与 $q$ 相切。](../img/mdl-opt-dual-envelope.svg)
:label:`fig_mdl-opt-dual-envelope`

**命题（弱对偶性）。** *若 $\mathbf{x}$ 可行且
$\boldsymbol{\lambda} \succeq 0$，则
$q(\boldsymbol{\lambda}, \boldsymbol{\nu}) \le f(\mathbf{x})$。因此，*

$$
d^\star \;=\; \sup_{\boldsymbol{\lambda} \succeq 0,\, \boldsymbol{\nu}} q(\boldsymbol{\lambda}, \boldsymbol{\nu})
\;\le\; \inf_{\mathbf{x}\ \textrm{feasible}} f(\mathbf{x}) \;=\; p^\star.
$$
:eqlabel:`eq_mdl-opt-weak-duality`

**证明。**对任意可行 $\mathbf{x}$ 和任意 $\boldsymbol{\lambda} \succeq 0$，
有 $\lambda_i g_i(\mathbf{x}) \le 0$（因为 $\lambda_i \ge 0$ 且
$g_i(\mathbf{x}) \le 0$）以及 $\nu_j h_j(\mathbf{x}) = 0$。因此，

$$
q(\boldsymbol{\lambda}, \boldsymbol{\nu})
\;\le\; \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu})
\;=\; f(\mathbf{x}) + \sum_i \lambda_i g_i(\mathbf{x}) + \sum_j \nu_j h_j(\mathbf{x})
\;\le\; f(\mathbf{x}).
$$

左端在满足 $\boldsymbol{\lambda} \succeq 0$ 的
$(\boldsymbol{\lambda}, \boldsymbol{\nu})$ 上取上确界、右端在可行 $\mathbf{x}$ 上取下确界，即得 :eqref:`eq_mdl-opt-weak-duality`。$\blacksquare$

弱对偶性就是把裁剪问题中每个 $q(\lambda)$ 变成经过认证的下界的那条两行不等式。它也正是 :numref:`subsec_mdl-kkt-conditions` 中 KKT 充分性背后的引擎：在那里，在 KKT 乘子处求值同一条不等式链，借助互补松弛使两个不等式都取等。

在 $\boldsymbol{\lambda} \succeq 0$ 和 $\boldsymbol{\nu}$ 上最大化
$q(\boldsymbol{\lambda}, \boldsymbol{\nu})$ 称为**对偶问题**。因为它是在凸集上最大化凹函数，所以对偶问题*总是*凸优化问题，即使原问题严重非凸。它的最优值 $d^\star$ 是这个构造所能提供的最紧下界，而每个对偶可行的
$(\boldsymbol{\lambda}, \boldsymbol{\nu})$ 都给出一个有效下界。非负差 $p^\star - d^\star \ge 0$ 就是**对偶间隙**。对裁剪问题而言间隙为零，而我们最后的完整例子将展现一个严格的间隙。自然的下一个问题是：什么时候我们能事先保证间隙消失。

## Strong Duality
:label:`subsec_mdl-strong-duality`

在裁剪问题中，最佳对偶界与原问题最优值恰好相等。然而对非凸问题，对偶界可能严格偏低，只能认证答案的一部分。幸运的是，两个温和的要素——凸性与单个严格可行点——就足以弥合间隙。对可达到的约束值与目标值的一个简单几何视角会说明为什么两者都不可或缺。

### Slater's Condition

**命题（Slater 条件蕴含强对偶性）。** *设问题是凸的（$f$ 与每个 $g_i$ 凸，每个 $h_j$ 仿射）且满足 Slater 条件（:numref:`subsec_mdl-constraint-qualifications`）：存在位于 $\mathcal{D}$ 相对内部的可行点 $\bar{\mathbf{x}}$，使得对每条非仿射的不等式约束 $g_i$ 都有 $g_i(\bar{\mathbf{x}}) < 0$。则 $d^\star = p^\star$，且只要 $p^\star$ 有限，对偶最优值便可取到。*

这就是 :numref:`subsec_mdl-kkt-conditions` 中为凸问题引入的同一个约束规范：必须至少有一个点严格位于所有弯曲的不等式约束之内。（多维情形的完整证明见
:citet:`Boyd.Vandenberghe.2004` 第 5.3.2 节。）裁剪问题轻而易举地满足 Slater 条件：$f$ 与 $g$ 都是凸的，且原点 $\mathbf{0}$ 满足
$g(\mathbf{0}) = -\tfrac12 < 0$。因此在我们尚未求导之前，$q(4) = p^\star$ 就已被保证。

要理解凸性与严格可行性*为什么*能弥合间隙，考虑一个只带单条不等式约束 $g(\mathbf{x}) \le 0$ 的问题。把每个点 $\mathbf{x} \in \mathcal{D}$ 映到其约束值与目标值构成的数对 $(g(\mathbf{x}), f(\mathbf{x}))$，并收集位于这些数对上方及右侧的所有点：

$$
\mathcal{A} = \bigl\{ (u, t) : u \ge g(\mathbf{x}),\ t \ge f(\mathbf{x})
\ \textrm{for some } \mathbf{x} \in \mathcal{D} \bigr\}.
$$

在这个 $(u, t)$ 平面中，可行点对应 $u \le 0$，所以原问题最优值 $p^\star$ 就是 $\mathcal{A}$ 在竖直轴 $u = 0$ 上达到的最低高度 $t$。现在固定 $\lambda \ge 0$。在某个给定 $\mathbf{x}$ 贡献的所有 $(u, t)$ 中，线性函数 $t + \lambda u$ 在 $(g(\mathbf{x}), f(\mathbf{x}))$ 处取最小，所以
$q(\lambda) = \inf_{(u, t) \in \mathcal{A}} (t + \lambda u)$。从几何上看，我们取一条斜率为 $-\lambda$ 的直线 $t + \lambda u = c$，从下方向上推它，直到它恰好支撑 $\mathcal{A}$；它在竖直轴 $u = 0$ 上的截距就是 $q(\lambda)$。由于整个集合 $\mathcal{A}$ 都位于这条支撑线之上或其上，截距 $q(\lambda)$ 永远不会超过 $p^\star$。这就是变得可见的弱对偶性（:numref:`fig_mdl-opt-primal-dual-gap`）。

![对偶的支撑线几何。每个 $\mathbf{x}$ 被映到 $(g(\mathbf{x}),f(\mathbf{x}))$；阴影集合 $\mathcal{A}$ 包含这些数对以及它们上方和右侧的所有点。在对偶点 $\lambda$ 处求值，把一条斜率为 $-\lambda$ 的直线上推，直到它从下方支撑 $\mathcal{A}$，其在 $u=0$ 处的截距为 $q(\lambda)$。(a) 裁剪问题：$\mathcal{A}$ 是凸的且 $\mathbf{0}$ 严格可行，因此最优支撑线以斜率 $-4$ 在 $(0,p^\star)$ 处相触，给出 $d^\star=p^\star=8$。(b) 在 $[0,1]$ 上极小化 $-x^2$、约束 $x\le\tfrac12$：$\mathcal{A}$ 非凸，因此最高的支撑线严格从 $(0,p^\star)$ 下方经过，留下 $d^\star=-\tfrac12<-\tfrac14=p^\star$。](../img/mdl-opt-primal-dual-gap.svg)
:label:`fig_mdl-opt-primal-dual-gap`

有了这个几何图景，单条不等式约束下强对偶性的证明就变得透明了。

**证明（单条不等式约束，$g(\bar{\mathbf{x}}) < 0$，$p^\star$ 有限）。**
首先，$\mathcal{A}$ 是凸的。取 $\mathcal{A}$ 中由 $\mathbf{x}_1$ 与 $\mathbf{x}_2$ 贡献的任意两点 $(u_1, t_1)$ 和
$(u_2, t_2)$，以及任意 $\theta \in [0, 1]$。由 $g$ 的凸性，中点
$\mathbf{x}_\theta = \theta\mathbf{x}_1 + (1 - \theta)\mathbf{x}_2$ 满足
$g(\mathbf{x}_\theta) \le \theta g(\mathbf{x}_1) + (1 - \theta) g(\mathbf{x}_2) \le \theta u_1 + (1 - \theta) u_2$，
且同样的不等式对 $f$ 也成立。故 $(u_1, t_1)$ 与 $(u_2, t_2)$ 的凸组合属于 $\mathcal{A}$。

其次，$(0, p^\star)$ 位于 $\mathcal{A}$ 的边界上：它是 $\mathcal{A}$ 中点列的极限，而对每个 $\varepsilon > 0$ 都有 $(0, p^\star - \varepsilon) \notin \mathcal{A}$。凸集的每个边界点都有一条支撑线：存在非零向量 $(\lambda, \gamma) \neq (0, 0)$，使得对一切
$(u, t) \in \mathcal{A}$ 有 $\gamma t + \lambda u \ge \gamma p^\star$（:citet:`Boyd.Vandenberghe.2004` 第 2.5.2 节；这正是 :numref:`sec_mdl-convexity` 中产生次梯度的同一个几何事实）。由于 $\mathcal{A}$ 向上和向右无限延伸，必有 $\gamma \ge 0$ 且 $\lambda \ge 0$。

$\gamma$ 会不会等于零？若等于零，支撑线是竖直的且 $\lambda > 0$，
在 $\mathcal{A}$ 上处处强使 $\lambda u \ge 0$（从而 $u \ge 0$）。这与严格可行点 $\bar{\mathbf{x}}$ 矛盾，后者贡献
$u = g(\bar{\mathbf{x}}) < 0$。因此 $\gamma > 0$。除以 $\gamma$
得 $t + (\lambda/\gamma)\,u \ge p^\star$ 对一切 $(u, t) \in \mathcal{A}$ 成立，
即 $q(\lambda/\gamma) \ge p^\star$。与弱对偶性合并，
$q(\lambda/\gamma) = p^\star$：对偶最优值取到且等于
$p^\star$。$\blacksquare$

注意这两个假设在证明中分离得多干净。凸性只用了一次，用来使 $\mathcal{A}$ 为凸，从而 $(0, p^\star)$ 处存在支撑线。Slater 条件也只用了一次，用来阻止那条支撑线变成竖直的——那将对应无穷大的乘子。在 :numref:`fig_mdl-opt-primal-dual-gap` 的 (a) 面板中，对裁剪问题，范数为 $\|\mathbf{x}\| = r$ 的点有最小目标值 $\tfrac12(5 - r)^2$ 与约束值 $u = \tfrac12(r^2 - 1)$，因此 $\mathcal{A}$ 的下边界是曲线 $t = \tfrac12\bigl(5 - \sqrt{1 + 2u}\bigr)^2$。它在 $u = 0$ 处的斜率为 $-4$，与斜率为 $-\lambda^\star = -4$ 的最优支撑线相匹配。(b) 面板预演了本节末尾的非凸例子：那里 $\mathcal{A}$ 朝错误的方向弯曲，因此 $\mathcal{A}$ 下方的每条直线都严格从 $(0, p^\star)$ 下方经过。

### Saddle Points

强对偶性也可以完全用拉格朗日函数重述，甚至不必提及对偶函数。注意，原问题可以改写为一个极小—极大问题：对任意 $\mathbf{x} \in \mathcal{D}$，

$$
\sup_{\boldsymbol{\lambda} \succeq 0,\, \boldsymbol{\nu}} \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu})
= \begin{cases} f(\mathbf{x}) & \textrm{if } \mathbf{x} \textrm{ is feasible}, \\ +\infty & \textrm{otherwise}. \end{cases}
$$

若 $\mathbf{x}$ 违反任何约束，我们可以把相应的乘子放大，使 $\mathcal{L}$ 趋于 $+\infty$；若 $\mathbf{x}$ 可行，乘子最好的做法是在每条松弛约束上取 $\lambda_i = 0$，留下 $f(\mathbf{x})$。于是，
$p^\star = \inf_{\mathbf{x}} \sup_{\boldsymbol{\lambda} \succeq 0, \boldsymbol{\nu}} \mathcal{L}$，
而由定义
$d^\star = \sup_{\boldsymbol{\lambda} \succeq 0, \boldsymbol{\nu}} \inf_{\mathbf{x}} \mathcal{L}$。
弱对偶性不过是普适不等式 $\sup \inf \le \inf \sup$，它对任何二元函数都成立。强对偶性则说：交换极小化与极大化的次序不会改变值。当两个最优值都可取到时，这种可交换性等价于拉格朗日函数鞍点的存在性。

**命题（强对偶性即鞍点）。** *设强对偶性成立且两个最优值都可取到，分别在原问题最优点 $\mathbf{x}^\star$ 与对偶最优点 $(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ 处。则
$(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ 是拉格朗日函数的*
**鞍点***：对所有 $\mathbf{x} \in \mathcal{D}$、所有
$\boldsymbol{\lambda} \succeq 0$ 以及所有 $\boldsymbol{\nu}$，*

$$
\mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}, \boldsymbol{\nu})
\;\le\; \mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)
\;\le\; \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star).
$$
:eqlabel:`eq_mdl-opt-saddle-point`

*反之，$\mathcal{L}$ 在
$\mathbf{x} \in \mathcal{D}$ 与 $(\boldsymbol{\lambda} \succeq 0, \boldsymbol{\nu})$
上的任何鞍点都弥合对偶间隙，鞍点值为 $p^\star = d^\star$。*

**证明。**由 $q$ 的定义与弱对偶性，

$$
d^\star
= q(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)
= \inf_{\mathbf{x}} \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)
\;\le\; \mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)
\;\le\; f(\mathbf{x}^\star)
= p^\star,
$$

其中最后一个不等式成立，是因为 $\lambda_i^\star \ge 0$ 与
$g_i(\mathbf{x}^\star) \le 0$ 使每个惩罚项都非正。强
对偶性（$d^\star = p^\star$）迫使这条链上的每个不等式都取等。左端取等意味着 $\mathbf{x}^\star$ 极小化
$\mathcal{L}(\cdot, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$，
给出 :eqref:`eq_mdl-opt-saddle-point` 的右侧不等式。右端取等迫使 $\sum_i \lambda_i^\star g_i(\mathbf{x}^\star) = 0$，
即互补松弛。于是，对任意 $\boldsymbol{\lambda} \succeq 0$ 与
$\boldsymbol{\nu}$，
$\mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}, \boldsymbol{\nu})
= f(\mathbf{x}^\star) + \sum_i \lambda_i g_i(\mathbf{x}^\star)
\le f(\mathbf{x}^\star)
= \mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$，
给出 :eqref:`eq_mdl-opt-saddle-point` 的左侧不等式。

反之，若 $(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$
是鞍点，则

$$
\begin{aligned}
\inf_{\mathbf{x}} \sup_{\boldsymbol{\lambda} \succeq 0,\, \boldsymbol{\nu}} \mathcal{L}
&\le \sup_{\boldsymbol{\lambda} \succeq 0,\, \boldsymbol{\nu}} \mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}, \boldsymbol{\nu})
= \mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star) \\
&= \inf_{\mathbf{x}} \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)
\le \sup_{\boldsymbol{\lambda} \succeq 0,\, \boldsymbol{\nu}} \inf_{\mathbf{x}} \mathcal{L},
\end{aligned}
$$

这表明 $p^\star \le d^\star$。弱对偶性给出反向不等式，所以 $p^\star = d^\star$。$\blacksquare$

在我们的裁剪例子中，鞍点是
$(\mathbf{x}^\star, \lambda^\star) = ((0.6, 0.8), 4)$：把 $\mathbf{x}$
从 $\mathbf{x}^\star$ 处挪开会增大 $\mathcal{L}(\cdot, 4)$，而变动
$\lambda$ 时 $\mathcal{L}(\mathbf{x}^\star, \lambda) = 8$ 保持不变，因为
$g(\mathbf{x}^\star) = 0$。

强对偶性带来三方面的实际好处：

- *对偶问题可以比原问题更简单或规模更小。*支持向量机对偶每个数据点一个变量，约束只是简单的符号约束加上至多一条等式；
  Exercise :exref:`ex_mdl-lagrangian-duality-ridge-dual` 中的岭回归对偶则化归为一个规模等于样本数而非特征维数的线性方程组。
- *每个对偶点都给出一个停止准则。*对任意原问题可行的
  $\mathbf{x}$ 和任意对偶可行的 $(\boldsymbol{\lambda}, \boldsymbol{\nu})$，
  间隙 $f(\mathbf{x}) - q(\boldsymbol{\lambda}, \boldsymbol{\nu})$ 给出 $f(\mathbf{x})$ 距 $p^\star$ 的多远之上界。
- *对偶解帮助恢复原问题解。*由
  :eqref:`eq_mdl-opt-saddle-point`，$\mathbf{x}^\star$ 是
  $\mathcal{L}(\cdot, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ 极小点*之中*的一个。
  当该极小点唯一时（例如 $f$ 严格凸时），它立刻给出 $\mathbf{x}^\star$，就像裁剪问题中
  $\mathbf{x}(4) = \mathbf{x}_0 / 5 = \mathbf{x}^\star$ 那样。当极小点
  不唯一时，可行性与互补松弛从极小点集合中挑出 $\mathbf{x}^\star$。在线性规划中，
  $\mathcal{L}(\cdot, \boldsymbol{\lambda}^\star)$ 关于 $\mathbf{x}$ 是平坦的；在下文带无惩罚偏置的 SVM 中，极小化拉格朗日函数不能确定偏置，而互补松弛恰好把它钉住。

鞍点命题还解决了 KKT 条件的必要性，
而 :numref:`subsec_mdl-kkt-conditions` 已经证明它们对凸问题是充分的。设 $\mathcal{D} = \mathbb{R}^n$ 上 $f$、$g_i$、$h_j$ 可微的凸问题满足 Slater 条件，并在 $\mathbf{x}^\star$ 处取得最优。那么强对偶性成立，且对偶最优 $(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ 可取到。由于
$\mathbf{x}^\star$ 在整个 $\mathbb{R}^n$ 上极小化
$\mathcal{L}(\cdot, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$，其梯度 $\nabla_{\mathbf{x}} \mathcal{L}$ 在该处为零，且正如刚才所见，互补松弛也成立。结合原始与对偶可行性，这些恰好就是四条 KKT 条件：在 Slater 条件下，它们既必要又充分。

最后，这种极小—极大结构甚至出现在没有显式约束的深度学习问题中。生成对抗网络
（:numref:`sec_basic_gan`）与对抗训练被直接表述为
$\min_{\boldsymbol{\theta}} \max_{\boldsymbol{\phi}}$ 博弈
:cite:`Goodfellow.Pouget-Abadie.Mirza.ea.2014,Madry.Makelov.Schmidt.ea.2018`。
若没有鞍点，它们的 $\min\max$ 与 $\max\min$
值之间可能出现间隙。即使鞍点确实存在，在极小化变量上同时做梯度下降、在极大化变量上做梯度上升也可能不收敛：对于简单的双线性目标 $xy$——其鞍点是原点——同时下降—上升在任意正步长下都螺旋外扩
（Exercise :exref:`ex_mdl-lagrangian-duality-descent-ascent`）。

## Multipliers as Prices
:label:`subsec_mdl-shadow-prices`

一条约束值多少钱？在裁剪问题中，如果把单位圆盘稍微扩大，我们能离 $\mathbf{x}_0$ 近多少？最优拉格朗日乘子直接回答了这个问题。更进一步，同样的敏感性论证揭示：对凸损失而言，权重衰减与对权重的范数约束描出的是完全相同的解族。

### Shadow Prices

为了度量每条约束的价值，扰动它的右端并跟踪最优目标值如何变化。对扰动向量
$\mathbf{u} \in \mathbb{R}^m$ 和 $\mathbf{v} \in \mathbb{R}^p$，定义扰动后的最优值

$$
p^\star(\mathbf{u}, \mathbf{v}) = \inf\,\{ f(\mathbf{x}) : g_i(\mathbf{x}) \le u_i,\; h_j(\mathbf{x}) = v_j \}.
$$

在 $(\mathbf{0}, \mathbf{0})$ 处我们恢复原来的最优值
$p^\star(\mathbf{0}, \mathbf{0})$，而取 $u_i > 0$ 则放松第 $i$ 条不等式约束。我们已经从几何上见过这个函数：对单条不等式约束，$p^\star(u)$ 是 :numref:`fig_mdl-opt-primal-dual-gap` 中集合 $\mathcal{A}$ 在横坐标 $u$ 处达到的最低高度 $t$。$\mathcal{A}$ 的下边界就是 $p^\star(u)$ 的图象，而斜率为 $-\lambda^\star$ 的支撑线处处位于它之下。下一条命题把这条几何不等式推广到任意多条约束。

**命题（乘子是影子价格）。** *设强对偶性成立，对偶最优为 $(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$。
则对一切 $\mathbf{u}$ 和 $\mathbf{v}$，*

$$
p^\star(\mathbf{u}, \mathbf{v}) \;\ge\; p^\star(\mathbf{0}, \mathbf{0}) - \boldsymbol{\lambda}^{\star\top} \mathbf{u} - \boldsymbol{\nu}^{\star\top} \mathbf{v},
$$
:eqlabel:`eq_mdl-opt-shadow-price`

*且若 $p^\star$ 在 $(\mathbf{0}, \mathbf{0})$ 处可微，则在该处
$\nabla_{\mathbf{u}} p^\star = -\boldsymbol{\lambda}^\star$ 且
$\nabla_{\mathbf{v}} p^\star = -\boldsymbol{\nu}^\star$。*

**证明。**设 $\mathbf{x}$ 是扰动后问题的任意可行点，即
$g_i(\mathbf{x}) \le u_i$ 且 $h_j(\mathbf{x}) = v_j$。利用强对偶性、$q$ 作为下确界的定义、$\lambda_i^\star \ge 0$ 以及扰动后的约束，得到

$$
\begin{aligned}
p^\star(\mathbf{0}, \mathbf{0}) &= q(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)
\le f(\mathbf{x}) + \sum_i \lambda_i^\star g_i(\mathbf{x}) + \sum_j \nu_j^\star h_j(\mathbf{x}) \\
&\le f(\mathbf{x}) + \boldsymbol{\lambda}^{\star\top}\mathbf{u} + \boldsymbol{\nu}^{\star\top}\mathbf{v}.
\end{aligned}
$$

对所有扰动可行的 $\mathbf{x}$ 取下确界，即得
:eqref:`eq_mdl-opt-shadow-price`。若 $p^\star$ 在原点可微，则非负函数
$p^\star(\mathbf{u}, \mathbf{v}) - p^\star(\mathbf{0}, \mathbf{0}) + \boldsymbol{\lambda}^{\star\top}\mathbf{u} + \boldsymbol{\nu}^{\star\top}\mathbf{v}$
在 $(\mathbf{0}, \mathbf{0})$ 处取得其全局最小值 $0$，因此它的梯度在该处必为零。$\blacksquare$

最优乘子 $\lambda_i^\star$ 称为第 $i$ 条约束的**影子价格**：它度量放松该约束时最优值改善的速率。注意 :eqref:`eq_mdl-opt-shadow-price` 是全局的，对*任意*大小的扰动都成立。把第 $i$ 条约束放松 $u_i > 0$，最优值至多降低 $\lambda_i^\star u_i$；而收紧同样幅度，最优值至少升高
$\lambda_i^\star u_i$；一阶近似下，当 $p^\star$ 可微时，变化量为 $-\lambda_i^\star u_i$。松弛约束的 $\lambda_i^\star = 0$，这是互补松弛的直接推论，也符合直觉：放松一条不起作用的约束不可能改进最优值。

让我们在裁剪问题上验证这一点。把 $g(\mathbf{x}) \le 0$ 放松为
$g(\mathbf{x}) \le u$ 会把圆盘扩大到半径 $r = \sqrt{1 + 2u}$，给出
$p^\star(u) = \tfrac12\bigl(5 - \sqrt{1 + 2u}\bigr)^2$——即我们之前算出的 $\mathcal{A}$ 的下边界——它在 $u = 0$ 处的导数确实是
$-4 = -\lambda^\star$。若把约束放松 $u = \tfrac12$（半径 $\sqrt2$ 的圆盘），新的最优值为
$p^\star(\tfrac12) = \tfrac12(5 - \sqrt2)^2 \approx 6.43$，安全地高于
:eqref:`eq_mdl-opt-shadow-price` 保证的全局下界 $8 - 4 \cdot \tfrac12 = 6$。

有一个微妙之处值得记住：乘子依赖于约束的缩放方式。这里 $\lambda^\star = 4$ 定价的是 $u$，它是*一半*的半径平方，而不是半径 $r$ 本身。按每单位半径计，链式法则给出 $\mathrm{d}p^\star / \mathrm{d}r = -(5 - r)$，它等于 $r$ 乘以对 $u$ 的导数，只因 $r = 1$ 才与 $-\lambda^\star$ 相等。缩放约束会相应缩放其乘子：若把约束写成不带 $\tfrac12$ 因子的 $\|\mathbf{x}\|^2 - 1 \le 0$，乘子就会减半为 $2$。

:numref:`subsec_mdl-closest-point` 的最近点问题展示了等式约束的情形。在那里，$\tfrac12\|\mathbf{x}\|^2$ 在超平面 $\mathbf{a}^\top\mathbf{x} = b$ 上的最小值为
$p^\star(b) = b^2 / (2\|\mathbf{a}\|^2)$，而
$\partial p^\star / \partial b = -\nu^\star$ 不过是把 :eqref:`eq_mdl-opt-shadow-price` 应用于扰动
$h(\mathbf{x}) = \mathbf{a}^\top\mathbf{x} - b = v$ 的结果，该扰动把超平面移动到 $b + v$。这解释了我们在那一节中数值观察到的增量 $0.02 = 0.2 \cdot 0.1$。

### Weight Decay and Norm Constraints
:label:`subsec_mdl-weight-decay-duality`

在深度学习中，我们经常通过两种方式控制模型复杂度：在训练损失 $\ell(\mathbf{w})$ 中加入权重衰减（:numref:`sec_weight_decay`），或对权重施加硬范数约束。按本书的记号约定，这两个问题是

$$
\min_{\mathbf{w}}\; \ell(\mathbf{w}) + \frac{\lambda}{2} \|\mathbf{w}\|^2
\qquad \textrm{and} \qquad
\min_{\mathbf{w}}\; \ell(\mathbf{w}) \quad \textrm{subject to} \quad \tfrac12\|\mathbf{w}\|^2 \le \tfrac12 r^2 .
$$

在带惩罚问题的驻点处，
$\nabla\ell(\mathbf{w}) + \lambda\mathbf{w} = \mathbf{0}$。对约束问题，为
$g(\mathbf{w}) = \tfrac12\|\mathbf{w}\|^2 - \tfrac12 r^2$ 引入乘子 $\lambda \ge 0$ 得到 KKT 平稳条件 $\nabla\ell(\mathbf{w}) + \lambda\mathbf{w} = \mathbf{0}$：
是同一个方程，权重衰减系数扮演了拉格朗日乘子的角色。

当损失 $\ell$ *凸*时，这种等价在两个方向都成立。从惩罚到约束：设 $\mathbf{w}_\lambda$ 极小化带惩罚的目标，并取范数预算 $r = \|\mathbf{w}_\lambda\|$。
则 $\mathbf{w}_\lambda$ 可行，约束取等（满足互补松弛），且 KKT 平稳条件自动成立。由于 KKT 条件对凸问题是充分的
（:numref:`subsec_mdl-kkt-conditions`），$\mathbf{w}_\lambda$ 解出约束问题。

从约束到惩罚：取任意预算 $r > 0$。原点
$\mathbf{w} = \mathbf{0}$ 严格可行，所以 Slater 条件成立。若约束极小值在 $\mathbf{w}^\star$ 处取得，KKT 必要性给出乘子 $\lambda^\star(r) \ge 0$，且 $\mathbf{w}^\star$ 极小化
凸的带惩罚目标 $\ell(\mathbf{w}) + \tfrac{\lambda^\star}{2}\|\mathbf{w}\|^2$。
只要 $\lambda^\star > 0$，二次项使这个目标严格凸，所以 $\mathbf{w}^\star$ 是它唯一的极小点；当预算松弛时，$\lambda^\star = 0$，带惩罚问题退化为无正则化的极小化。由影子价格命题，
$\lambda^\star(r) = -\partial p^\star / \partial(\tfrac12 r^2)$：权重衰减系数是每单位半平方范数带来的训练损失的边际降低。

事实上，两个方向都不依赖于 $\ell_2$ 范数的特殊地位。把
$\tfrac12\|\mathbf{w}\|^2$ 换成任意凸惩罚 $\Omega(\mathbf{w})$，例如
lasso 中使用的 $\ell_1$ 范数 $\|\mathbf{w}\|_1$
（:numref:`subsec_mdl-proximal-operators`）。$\ell + \lambda\Omega$ 的任意极小点 $\mathbf{w}_\lambda$ 解出预算为
$\Omega(\mathbf{w}) \le \Omega(\mathbf{w}_\lambda)$ 的约束问题，因为预算内的每个 $\mathbf{w}$
都满足
$\ell(\mathbf{w}) \ge \ell(\mathbf{w}_\lambda) + \lambda\,(\Omega(\mathbf{w}_\lambda) - \Omega(\mathbf{w})) \ge \ell(\mathbf{w}_\lambda)$。
反之，对凸的 $\ell$ 和任何严格高于 $\inf \Omega$ 的预算，
Slater 条件成立，且鞍点命题保证任何约束极小点也极小化 $\ell + \lambda^\star\Omega$。

然而，$\ell$ 的凸性对完整等价至关重要。对非凸损失，带惩罚的驻点仍是匹配的约束问题的 KKT 点，但全局解集可能不同，且某些范数预算可能是*任何*惩罚权重 $\lambda$ 都达不到的
（Exercise :exref:`ex_mdl-lagrangian-duality-penalty-nonconvex`）。

同一个二次项还有第三种解释，值得一提。对噪声方差为 $\sigma^2$、权重先验为各向同性高斯
$\mathcal{N}(\mathbf{0}, \tau^2\mathbf{I})$ 的平方损失而言，取 $\lambda = \sigma^2/\tau^2$ 的惩罚
$\tfrac\lambda2\|\mathbf{w}\|^2$ 在相差一个常数和整体尺度下就是负对数先验
（:numref:`sec_mdl-maximum_likelihood`）。于是同一个数 $\lambda$ 可以读作三种身份：权重衰减系数、范数预算的拉格朗日乘子，以及噪声方差与先验方差之比。

让我们数值验证这个等价。对随机数据上的凸最小二乘损失
$\ell(\mathbf{w}) = \tfrac12\|\mathbf{A}\mathbf{w} - \mathbf{b}\|^2$，我们通过
$(\mathbf{A}^\top\mathbf{A} + \lambda\mathbf{I})\mathbf{w} = \mathbf{A}^\top\mathbf{b}$ 闭式求解带惩罚问题，
取 $r = \|\mathbf{w}_\lambda\|$，再用步长 $1/\lambda_{\max}(\mathbf{A}^\top\mathbf{A})$ 的投影梯度下降解约束问题，投影通过截断到 $r$-球实现。约束求解器能恢复同样的权重吗？由平稳条件计算的乘子——把 $\nabla\ell(\mathbf{w}) + \lambda\mathbf{w} = \mathbf{0}$ 与
$\mathbf{w}$ 做内积得 $\lambda = -\mathbf{w}^\top\nabla\ell(\mathbf{w}) / r^2$——与 $\lambda$ 一致吗？

```{.python .input #constrained-weight-decay}
rng = np.random.default_rng()
A, b = rng.normal(size=(30, 5)), rng.normal(size=30)
grad = lambda w: A.T @ (A @ w - b)                    # gradient of 1/2 |Aw - b|^2
step = 1.0 / np.linalg.eigvalsh(A.T @ A).max()        # 1 / lambda_max(A^T A)
print(' lambda   r = |w_pen|   |w_con - w_pen|   recovered multiplier')
for lam in [0.1, 1.0, 10.0]:
    w_pen = np.linalg.solve(A.T @ A + lam * np.eye(5), A.T @ b)  # penalty form
    r = np.linalg.norm(w_pen)                         # its norm becomes the budget
    w = np.zeros(5)                                   # constraint form: PGD
    for _ in range(5000):
        w -= step * grad(w)
        w *= min(1.0, r / np.linalg.norm(w))          # project onto the r-ball
    lam_rec = -(w @ grad(w)) / r ** 2                 # KKT: grad l + lam w = 0
    print(f'{lam:7.2f}  {r:10.4f}  {np.linalg.norm(w - w_pen):15.2e}  {lam_rec:20.6f}')
```

每一行中，约束解与带惩罚解在机器精度内一致，由平稳条件恢复的乘子在全部六个打印的小数位上与 $\lambda$ 相符（确切预算 $r$ 随随机抽样而变）。
惩罚与约束只是同一条解路径的两种参数化，拉格朗日乘子在其中充当换算。

## The Convex Conjugate
:label:`subsec_mdl-convex-conjugate`

计算对偶函数 $q$ 通常要对每组乘子重新求解一次无约束极小化。然而当约束是线性的时候，我们可以把共同的计算提取出来，把那次极小化一次性做完。对约束 $\mathbf{A}\mathbf{x} \preceq \mathbf{b}$，拉格朗日函数是
$f(\mathbf{x}) + \boldsymbol{\lambda}^\top(\mathbf{A}\mathbf{x} - \mathbf{b})$，
于是

$$
q(\boldsymbol{\lambda}) = \inf_{\mathbf{x}} \bigl[ f(\mathbf{x}) + (\mathbf{A}^\top\boldsymbol{\lambda})^\top \mathbf{x} \bigr] - \mathbf{b}^\top \boldsymbol{\lambda}.
$$

注意，下确界只依赖于 $f$ 和单个向量
$\mathbf{A}^\top\boldsymbol{\lambda}$，而不分别依赖于 $\mathbf{A}$ 或 $\mathbf{b}$。
如果我们对每个共同目标 $f$ 只算一次
$\inf_{\mathbf{x}} [f(\mathbf{x}) - \mathbf{y}^\top\mathbf{x}]$ 作为 $\mathbf{y}$ 的函数，那么以 $f$ 为目标的*任何*线性约束问题的对偶都能直接查表得到。这张查找表就是凸共轭。

### Supporting Lines

从一维的 $f(x) = \tfrac12 x^2$ 开始，取斜率 $y = 2$。
哪些斜率为 $2$ 的直线 $t = 2x + c$ 处处位于抛物线之下或其上？
我们需要 $2x + c \le \tfrac12 x^2$ 对所有 $x$ 成立，即
$c \le \min_x (\tfrac12 x^2 - 2x) = -2$，在 $x = 2$ 处取到，而那里 $f'(2) = 2$。把斜率为 $2$ 的直线一直下移直到触到图象，其竖直截距落在 $-2$，而数
$\max_x (2x - \tfrac12 x^2) = 2$ 恰是该截距的相反数，如
:numref:`fig_mdl-opt-conjugate-intercept`(a) 所示。

![作为支撑线的凸共轭。(a) 对 $f(x)=\tfrac12x^2$ 与斜率 $2$，把斜率为 $2$ 的虚线下移直到触到图象，在 $x=2$ 处相触且截距为 $-2$，给出 $f^*(2)=2$。(b) 对 $f(x)=|x|$，斜率 $\tfrac12$ 的直线在原点处支撑图象且截距为 $0$，而斜率 $2$ 的直线无论截距多低都比 $|x|$ 上升得更快，给出 $f^*(\tfrac12)=0$ 和 $f^*(2)=+\infty$。因此共轭恰在那些能从图象下方作支撑线的斜率处取有限值。](../img/mdl-opt-conjugate-intercept.svg)
:label:`fig_mdl-opt-conjugate-intercept`

函数 $f : \mathbb{R}^n \to \mathbb{R} \cup \{+\infty\}$ 的**凸共轭**（也称为 Fenchel--Legendre 变换）对每个斜率向量 $\mathbf{y}$ 记录这个取负的截距（我们用星号 $*$
表示共轭，用五角星 $\star$ 表示最优值）：

$$
f^*(\mathbf{y}) \;=\; \sup_{\mathbf{x}} \;\left( \mathbf{y}^\top \mathbf{x} - f(\mathbf{x}) \right).
$$
:eqlabel:`eq_mdl-opt-conjugate`

用几何的语言说，$f^*(\mathbf{y})$ 是斜率为 $\mathbf{y}$、处处位于 $f$ 图象下方的最高仿射函数之竖直截距的相反数。共轭不是用逐点的函数值描述 $f$，而是用 $f$ 的支撑线族来描述它。对 $f(x) = \tfrac12 x^2$ 和任意斜率 $y$，上确界在 $x = y$ 处取得，给出
$f^*(y) = \tfrac12 y^2$：二次函数是它自己的共轭。

允许 $f$ 取值 $+\infty$ 是编码受限定义域的便捷方式：$f(\mathbf{x}) = +\infty$ 的点从不为上确界做贡献，而这类扩展值函数的凸性就是其上图的凸性。

上确界本身也可能是 $+\infty$。取 $f(x) = |x|$ 和斜率 $y = 2$。
对 $x > 0$，$2x - |x| = x$ 无界增长：无论截距多低，斜率为 $2$ 的直线都无法保持在这个 V 形图象之下。而当 $|y| \le 1$ 时，
$yx - |x| \le 0$ 且在 $x = 0$ 处取等，所以过原点、斜率为 $y$ 的直线支撑图象。因此，$|y| \le 1$ 时 $f^*(y) = 0$，否则 $f^*(y) = +\infty$
（:numref:`fig_mdl-opt-conjugate-intercept`(b)）。换句话说，绝对值函数的共轭是区间 $[-1, 1]$ 的*示性函数*——集合内取 $0$、集合外取 $+\infty$ 的函数。

两条直接的性质从 :eqref:`eq_mdl-opt-conjugate` 一眼可得。
第一，无论 $f$ 是否凸，$f^*$ 都*总是*凸的。对每个固定的 $\mathbf{x}$，表达式 $\mathbf{y}^\top\mathbf{x} - f(\mathbf{x})$
是 $\mathbf{y}$ 的仿射函数，而仿射函数的逐点上确界是凸的，因为其上图是它们上方半空间的交
（正是使 $q$ 为凹的那个论证的镜像）。

第二，由于 $f^*(\mathbf{y})$ 是对所有 $\mathbf{x}$ 取的上确界，对每个
$\mathbf{x}$ 和 $\mathbf{y}$ 都有 $f^*(\mathbf{y}) \ge \mathbf{y}^\top\mathbf{x} - f(\mathbf{x})$。整理即得**Fenchel--Young
不等式**，

$$
\mathbf{y}^\top \mathbf{x} \;\le\; f(\mathbf{x}) + f^*(\mathbf{y})
\qquad \textrm{for all } \mathbf{x}, \mathbf{y}.
$$
:eqlabel:`eq_mdl-opt-fenchel-young`

等号成立当且仅当 $\mathbf{x}$ 取到 :eqref:`eq_mdl-opt-conjugate` 中的上确界。当 $f$ 凸且可微时，这恰好发生在 $\mathbf{y} = \nabla f(\mathbf{x})$ 时，因为此时
$\mathbf{x} \mapsto \mathbf{y}^\top\mathbf{x} - f(\mathbf{x})$ 是凹的，且在其梯度为零处最大。这里凸性至关重要：非凸的双阱函数
$\phi_0(x) = (x^2 - 1)^2$ 有 $\phi_0'(0) = 0$，然而
$\phi_0^*(0) = -\min \phi_0 = 0$ 且 $\phi_0(0) + \phi_0^*(0) = 1 > 0$，
因为 $x = 0$ 是局部极大值点，而非水平线从下方支撑图象的点。对自共轭对
$\tfrac12\|\mathbf{x}\|^2$，Fenchel--Young 退化为熟悉的不等式
$\mathbf{y}^\top\mathbf{x} \le \tfrac12\|\mathbf{x}\|^2 + \tfrac12\|\mathbf{y}\|^2$。

过渡到共轭会丢失信息吗？对任何*正常*（从不取 $-\infty$ 且不恒为 $+\infty$）且*闭*（其上图为闭集）的凸函数 $f$，它的支撑线完全确定其图象，再做一次共轭就恢复出 $f$：$f^{**} = f$
:cite:`Rockafellar.1970`。当 $f$ 非凸时（且被至少一个仿射函数从下方界定），
$f^{**}$ 是位于 $f$ 之下最紧的闭凸函数——它的凸包络
（Exercise :exref:`ex_mdl-convexity-conjugate-pairs`d）。

以下是我们在本节及其练习中用到的四对共轭：

- $\tfrac12\|\mathbf{x}\|^2$ 与 $\tfrac12\|\mathbf{y}\|^2$，自共轭
  对；
- $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ 与
  $\tfrac12\mathbf{y}^\top\mathbf{A}^{-1}\mathbf{y}$，其中 $\mathbf{A} \succ 0$
  （在 $\mathbf{x} = \mathbf{A}^{-1}\mathbf{y}$ 处取到）；
- $e^x$ 与 $y \log y - y$（$y > 0$），在 $y = 0$ 处取值 $0$、对
  $y < 0$ 取 $+\infty$（在 $x = \log y$ 处取到，例如
  $f^*(1) = -1$、$f^*(e) = 0$）；
- $\lambda\|\mathbf{x}\|_1$ 与盒子的示性函数
  $\{\mathbf{y} : \|\mathbf{y}\|_\infty \le \lambda\}$，即上面绝对值的向量版本。

### Duals of Linearly Constrained Problems

现在回到促成共轭概念的线性约束问题：在约束 $\mathbf{A}\mathbf{x} \preceq \mathbf{b}$ 下极小化 $f(\mathbf{x})$。
从下确界中提出一个负号，它就直接变成定义 $f^*$ 的上确界：

$$
\begin{aligned}
q(\boldsymbol{\lambda})
&= \inf_{\mathbf{x}} \left[ f(\mathbf{x}) + (\mathbf{A}^\top\boldsymbol{\lambda})^\top\mathbf{x} \right] - \mathbf{b}^\top\boldsymbol{\lambda} \\
&= -\sup_{\mathbf{x}} \left[ (-\mathbf{A}^\top\boldsymbol{\lambda})^\top\mathbf{x} - f(\mathbf{x}) \right] - \mathbf{b}^\top\boldsymbol{\lambda} \\
&= -f^*(-\mathbf{A}^\top\boldsymbol{\lambda}) - \mathbf{b}^\top\boldsymbol{\lambda}.
\end{aligned}
$$
:eqlabel:`eq_mdl-opt-dual-conjugate`

对等式约束 $\mathbf{A}\mathbf{x} = \mathbf{b}$，完全相同的三行给出
$q(\boldsymbol{\nu}) = -f^*(-\mathbf{A}^\top\boldsymbol{\nu}) - \mathbf{b}^\top\boldsymbol{\nu}$，
其中 $\boldsymbol{\nu}$ 符号不受限制。注意这为 $q$ 的凹性提供了第二种解释：$f^*$ 是凸的，其自变量对
$\boldsymbol{\lambda}$ 是线性的，而负号把凸性翻转为凹性。

让我们在最小的例子上试一试 :eqref:`eq_mdl-opt-dual-conjugate`：
求半平面内离原点最近的点，即约束 $\mathbf{a}^\top\mathbf{x} \le b$ 下
$\min_{\mathbf{x}} \tfrac12\|\mathbf{x}\|^2$，其中 $\mathbf{a} = (1, 2)$、$b = -1$。
由于原点违反约束（$\mathbf{a}^\top\mathbf{0} = 0 > -1$），
约束在最优点处必然取等。把 $f^*(\mathbf{y}) = \tfrac12\|\mathbf{y}\|^2$ 与 $\|\mathbf{a}\|^2 = 5$ 代入
:eqref:`eq_mdl-opt-dual-conjugate`，一步得到对偶函数：

$$
q(\lambda) = -\tfrac12 \lambda^2 \|\mathbf{a}\|^2 - b\lambda = \lambda - \tfrac52 \lambda^2 .
$$

令 $q'(\lambda) = 1 - 5\lambda = 0$ 得 $\lambda^\star = \tfrac15$ 与
$d^\star = \tfrac15 - \tfrac1{10} = \tfrac1{10}$。拉格朗日函数在 $\lambda^\star$ 处的极小点就是取到共轭上确界的点，
$\mathbf{x} = -\lambda^\star\mathbf{a} = (-0.2, -0.4)$。直接验证：
$\mathbf{a}^\top\mathbf{x} = -1 = b$ 且
$f(\mathbf{x}) = \tfrac12(0.04 + 0.16) = \tfrac1{10} = d^\star$，所以弱
对偶性认证 $\mathbf{x}$ 是最优的。这与 :numref:`subsec_mdl-closest-point` 的投影公式
$(b / \|\mathbf{a}\|^2)\,\mathbf{a}$ 相符，只是针对另一个超平面——而且原问题有两个变量，对偶问题只有一个变量，且解落在一行之内。

### Log-Sum-Exp and Entropy

纵观深度学习，softmax 通过指数化和归一化把原始得分转换成概率。为什么用指数函数，而不是其他什么正函数？log-sum-exp 函数
$\mathrm{lse}(\mathbf{x}) = \log \sum_i e^{x_i}$ 的共轭给出了一个干净的答案。令
$\Delta = \{\mathbf{p} : \mathbf{p} \succeq 0,\ \mathbf{1}^\top\mathbf{p} = 1\}$
为概率单纯形，$H(\mathbf{p}) = -\sum_i p_i \log p_i$ 为香农熵。

要计算
$\mathrm{lse}^*(\mathbf{p}) = \sup_{\mathbf{x}} \bigl(\mathbf{p}^\top\mathbf{x} - \mathrm{lse}(\mathbf{x})\bigr)$，
先检查上确界何时可以是有限的。若任一分量 $p_i$ 为负，让 $x_i \to -\infty$ 会把 $\mathbf{p}^\top\mathbf{x}$ 推向
$+\infty$，而 $\mathrm{lse}(\mathbf{x})$ 保持有界，所以上确界为
$+\infty$。若 $\mathbf{1}^\top\mathbf{p} \neq 1$，把所有分量平移一个常数 $\mathbf{x} = c\mathbf{1}$ 得
$c(\mathbf{1}^\top\mathbf{p} - 1) - \log n$（因为
$\mathrm{lse}(c\mathbf{1}) = c + \log n$），它在 $c \to \pm\infty$ 时同样爆掉。因此 $\mathrm{lse}^*(\mathbf{p})$ 只在
概率单纯形 $\Delta$ 上有限。

对位于 $\Delta$ 内部（所有 $p_i > 0$）的 $\mathbf{p}$，令对 $\mathbf{x}$ 的梯度为零给出
$\mathrm{softmax}(\mathbf{x}) = \mathbf{p}$，它由
$\mathbf{x} = \log\mathbf{p}$ 解出（相差一个加性常数），取值为
$\sum_i p_i \log p_i$。若 $\mathbf{p}$ 位于 $\Delta$ 的边界、某些 $p_i = 0$，则因 softmax 的输出总是严格为正而不存在有限的最大值点；尽管如此，让这些分量 $x_i \to -\infty$
逼近同一个值，所以在标准约定 $0 \log 0 = 0$ 下，公式连续延拓到整个
$\Delta$。由于 $\mathrm{lse}$
凸且处处有限，$\mathrm{lse}^{**} = \mathrm{lse}$，得到共轭对

$$
\begin{aligned}
\mathrm{lse}^*(\mathbf{p}) &=
\begin{cases}
\sum_i p_i \log p_i = -H(\mathbf{p}), & \mathbf{p} \in \Delta, \\
+\infty, & \textrm{otherwise,}
\end{cases} \\
\mathrm{lse}(\mathbf{x}) &= \max_{\mathbf{p} \in \Delta} \left( \mathbf{p}^\top \mathbf{x} + H(\mathbf{p}) \right) \quad \textrm{(dually)}.
\end{aligned}
$$
:eqlabel:`eq_mdl-opt-lse-entropy`

用文字解读 :eqref:`eq_mdl-opt-lse-entropy` 的第二行：log-sum-exp 是期望得分 $\mathbf{p}^\top\mathbf{x}$ 加上熵奖励 $H(\mathbf{p})$ 在 $n$ 个结果的全部分布上的最大值。哪个分布取到这个最大值？由 Fenchel--Young 的取等条件，
它是 $\mathbf{p} = \nabla\mathrm{lse}(\mathbf{x})$，其第 $i$ 个分量为
$\partial\,\mathrm{lse}/\partial x_i = e^{x_i} / \sum_j e^{x_j}$——正是
softmax（我们在 :numref:`sec_mdl-convexity` 中算过它的 Hessian）。换一种说法：在取得同样期望得分
$\mathbf{p}^\top\mathbf{x}$ 的所有分布中，softmax 是熵最大的那个，
与 :numref:`subsec_mdl-max-entropy-derivation` 的最大熵推导一致（
Exercise :exref:`ex_mdl-lagrangian-duality-max-entropy` 从约束一侧推导 softmax）。若没有熵项，在 $\Delta$ 上最大化
$\mathbf{p}^\top\mathbf{x}$ 会把全部质量压在 $\arg\max_i x_i$ 上；
加入熵就把这种硬性选择软化成光滑的概率分布。把完全相同的共轭构造应用于 $f$-散度的凸生成元，就得到训练 $f$-GAN 时的变分界（:numref:`sec_mdl-f-gan-dual`）。

## Worked Examples
:label:`subsec_mdl-worked-duals`

现在我们研究三个例子，看看对偶性在实践中揭示了什么。在支持向量机中，互补松弛把解集中在少数几个数据点上，而对偶只通过内积暴露数据。在注水问题中，拉格朗日乘子带有切实的工程单位——每单位功率的通信速率。最后，一个一维非凸问题展示了凸性所阻止的严格对偶间隙。

### The Support Vector Machine Dual
:label:`subsec_mdl-svm-dual`

给定线性可分的训练数据 $(\mathbf{x}_i, y_i)$，标签
$y_i \in \{\pm 1\}$，支持向量机
:cite:`Boser.Guyon.Vapnik.1992`
寻找具有最宽间隔的分隔超平面 $\mathbf{w}^\top\mathbf{x} + b = 0$。其原问题为

$$
\min_{\mathbf{w}, b}\; \tfrac12 \|\mathbf{w}\|^2
\quad \textrm{subject to} \quad y_i\,(\mathbf{w}^\top \mathbf{x}_i + b) \ge 1, \;\; i = 1, \ldots, n.
$$
:eqlabel:`eq_mdl-opt-svm-primal`

由于点 $\mathbf{x}$ 到超平面的距离是
$|\mathbf{w}^\top\mathbf{x} + b| / \|\mathbf{w}\|$
（:numref:`sec_mdl-geometry-linear-algebraic-ops`），两条间隔超平面
$\mathbf{w}^\top\mathbf{x} + b = \pm 1$ 位于决策边界两侧、距离各 $1/\|\mathbf{w}\|$ 处，彼此相距 $2/\|\mathbf{w}\|$。因此极小化
$\tfrac12\|\mathbf{w}\|^2$ 就是最大化间隔。这是一个凸二次规划，每个训练点带一条仿射不等式。由于约束是仿射的，Slater 条件只需要一个可行点——把任意分隔性的 $(\mathbf{w}, b)$ 重新缩放直到每个点的间隔至少为 $1$ 即可得到。因此强对偶性得到保证。

为每条约束引入一个非负乘子 $\alpha_i \ge 0$，构成拉格朗日函数，

$$
\mathcal{L}(\mathbf{w}, b, \boldsymbol{\alpha})
= \tfrac12\|\mathbf{w}\|^2 + \sum_i \alpha_i \left(1 - y_i(\mathbf{w}^\top\mathbf{x}_i + b)\right).
$$

要计算对偶函数
$q(\boldsymbol{\alpha}) = \inf_{\mathbf{w}, b} \mathcal{L}$，先注意
$\mathcal{L}$ 对未受惩罚的偏置 $b$ 是仿射的，系数为
$-\sum_i \alpha_i y_i$。除非该系数为零，让
$b \to \pm\infty$ 会把 $\mathcal{L}$ 推向 $-\infty$，所以只要 $\sum_i \alpha_i y_i \neq 0$ 就有
$q(\boldsymbol{\alpha}) = -\infty$。这里我们看到了 :eqref:`eq_mdl-opt-dual-function` 的有效定义域在起作用：
有限性条件 $\sum_i \alpha_i y_i = 0$ 在对偶中变成显式的等式约束。在这个定义域上 $b$ 项消失，剩下 $\mathbf{w}$ 的严格凸二次函数，其唯一极小点出现在 $\nabla_{\mathbf{w}} \mathcal{L} = \mathbf{0}$ 处：

$$
\mathbf{w} = \sum_i \alpha_i y_i\, \mathbf{x}_i,
\qquad\textrm{on the domain}\qquad
\sum_i \alpha_i y_i = 0.
$$

于是最优权重向量是训练输入的线性组合，权重是各自的乘子。把这个表达式代回
$\mathcal{L}$ 得到 **SVM 对偶**：

$$
\max_{\boldsymbol{\alpha} \succeq 0,\ \sum_i \alpha_i y_i = 0}\;\;
\sum_i \alpha_i \;-\; \tfrac12 \sum_{i,j} \alpha_i \alpha_j\, y_i y_j\, \mathbf{x}_i^\top \mathbf{x}_j.
$$
:eqlabel:`eq_mdl-opt-svm-dual`

还没选求解器，两个惊人的结论就已经浮现。第一，互补松弛
$\alpha_i (1 - y_i(\mathbf{w}^\top\mathbf{x}_i + b)) = 0$
告诉我们，任何 $\alpha_i > 0$ 的点必须满足
$y_i(\mathbf{w}^\top\mathbf{x}_i + b) = 1$，恰好落在某条间隔超平面上。这些点就是**支持向量**。在
:numref:`fig_mdl-opt-svm-margin` 中，它们只可能是那四个带圈的点。它们的约束起作用，其法向量平衡 $\nabla f$，正如
:numref:`fig_mdl-opt-kkt-active-set` 所示；而每个 $\alpha_i = 0$ 的点则完全从 $\mathbf{w}$ 中消失。第二，训练输入进入
:eqref:`eq_mdl-opt-svm-dual` 的方式只有内积
$\mathbf{x}_i^\top\mathbf{x}_j$。把这些内积换成核函数 $k(\mathbf{x}_i, \mathbf{x}_j)$ 就立刻得到一个非线性
分类器——这是原问题的表述所隐藏的结构。

![下方的代码单元所用的八个点的最大间隔分离。实线是决策边界 $\mathbf{w}^{\star\top}\mathbf{x} + b^\star = 0$，其中 $\mathbf{w}^\star = (\tfrac47, \tfrac47)$、$b^\star = -\tfrac37$。虚线是间隔超平面 $\mathbf{w}^{\star\top}\mathbf{x} + b^\star = \pm 1$，相距 $2/\|\mathbf{w}^\star\|$。只有落在间隔超平面上的四个带圈点才可能携带 $\alpha_i > 0$。](../img/mdl-opt-svm-margin.svg)
:label:`fig_mdl-opt-svm-margin`

注意，等式约束 $\sum_i \alpha_i y_i = 0$ 完全源于未受惩罚的偏置 $b$ 使拉格朗日函数沿一个方向为仿射。为了把对偶可行集保持为与非负卦限一样简单（那里的投影只是把负分量截断为零），我们在代码中通过把偏置折入权重来求解一个密切相关的变体：给每个输入附加常数特征 $\tilde{\mathbf{x}}_i = (\mathbf{x}_i, 1)$，令
$\tilde{\mathbf{w}} = (\mathbf{w}, b)$，并在约束
$y_i \tilde{\mathbf{w}}^\top \tilde{\mathbf{x}}_i \ge 1$ 下极小化
$\tfrac12\|\tilde{\mathbf{w}}\|^2$。由于这个变体同样惩罚 $b$，其决策边界可能与
:eqref:`eq_mdl-opt-svm-primal` 略有不同；作为回报，其拉格朗日函数对每个原始变量都是严格凸的，从而消除了等式约束。定义
$\mathbf{Q}_{ij} = y_i y_j \tilde{\mathbf{x}}_i^\top \tilde{\mathbf{x}}_j$，
对偶变为

$$
\max_{\boldsymbol{\alpha} \succeq 0}\;\; \mathbf{1}^\top \boldsymbol{\alpha} - \tfrac12 \boldsymbol{\alpha}^\top \mathbf{Q}\, \boldsymbol{\alpha},
$$
:eqlabel:`eq_mdl-opt-svm-dual-folded`

即非负卦限上的凹二次最大化。应用投影梯度上升——把 :numref:`subsec_mdl-projected-gd` 的更新翻转步长符号——迭代
$\boldsymbol{\alpha} \leftarrow \max(\mathbf{0},\, \boldsymbol{\alpha} + \eta\,(\mathbf{1} - \mathbf{Q}\boldsymbol{\alpha}))$，
采用安全步长 $\eta = 1/\lambda_{\max}(\mathbf{Q})$。让我们对平面上的八个点执行这一上升，并检验三个预测：恢复出的超平面能分开数据吗？所有正乘子是否都落在间隔为 $1$ 的点上？对偶值与原问题值是否一致？

```{.python .input #constrained-svm-dual}
X = np.array([[1.0, 1.5], [2.0, 0.5], [2.5, 2.0], [1.5, 3.0],
              [-1.0, -0.5], [-2.0, 1.0], [-1.5, -2.0], [0.5, -1.5]])
y = np.array([1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0])
Xa = np.hstack([X, np.ones((len(X), 1))])     # fold the offset b into w
G = y[:, None] * Xa                           # rows y_i x~_i
Q = G @ G.T                                   # Q_ij = y_i y_j x~_i^T x~_j
alpha = np.zeros(len(X))
eta = 1.0 / np.linalg.eigvalsh(Q).max()       # 1 / lambda_max(Q)
for _ in range(5000):                         # projected gradient ascent
    alpha = np.maximum(0.0, alpha + eta * (1.0 - Q @ alpha))
w = G.T @ alpha                               # w~* = sum_i alpha_i y_i x~_i
margins = y * (Xa @ w)
dual, primal = alpha.sum() - 0.5 * alpha @ Q @ alpha, 0.5 * w @ w
print('alpha* =', alpha.round(4))
print('rank of Q =', np.linalg.matrix_rank(Q), '  multipliers > 0:', int((alpha > 1e-8).sum()))
print('w* =', w[:2].round(4), ' b* =', w[2].round(4),
      ' separates data:', bool((np.sign(Xa @ w) == y).all()))
print('margins y_i (w^T x_i + b) =', margins.round(4))
print(f'primal = {primal:.6f}, dual = {dual:.6f}, gap = {abs(primal - dual):.1e}, '
      f'comp. slack = {np.abs(alpha * (margins - 1.0)).max():.1e}')
```

三个预测全部成立。四个乘子为正，且恰好这四个点的间隔为 $1$；另外四个点的间隔在 $1.29$ 到
$2.43$ 之间，且 $\alpha_i = 0$。打印的数字与精确解
$\tilde{\mathbf{w}}^\star = (\tfrac47, \tfrac47, -\tfrac37)$——即
$\mathbf{w}^\star = (\tfrac47, \tfrac47)$、$b^\star = -\tfrac37$——相符，
$p^\star = d^\star = \tfrac{41}{98} \approx 0.418367$，对偶间隙接近
$10^{-16}$。（原问题值与对偶值相等也可以从最优处恒等式 $\sum_i \alpha_i^\star = \|\tilde{\mathbf{w}}^\star\|^2$ 直接推出；见
Exercise :exref:`ex_mdl-constrained-optimization-duality-offset-folded-svm-dual`a。）

打印输出还凸显了解读对偶解时的一个微妙之处。因为原问题目标 $\tfrac12\|\tilde{\mathbf{w}}\|^2$ 严格
凸，原问题最优 $\tilde{\mathbf{w}}^\star$ 唯一。而对偶最优 $\boldsymbol{\alpha}^\star$
*不唯一*。这里
$\mathbf{Q} = \mathbf{G}\mathbf{G}^\top$，其中 $\mathbf{G}$ 是行为 $y_i\tilde{\mathbf{x}}_i^\top$ 的
$8 \times 3$ 矩阵，所以 $\mathbf{Q}$
的秩至多为 $3$。由于四个支持向量对应 $\mathbb{R}^3$ 中的四个向量，它们线性相关：存在由这四个下标支撑的非零向量 $\mathbf{d}$ 使
$\mathbf{G}^\top\mathbf{d} = \mathbf{0}$。沿 $\mathbf{d}$ 移动 $\boldsymbol{\alpha}^\star$
不改变二次项（因为
$\mathbf{Q}\mathbf{d} = \mathbf{0}$），也不改变线性项，因为每个支持向量的间隔都是 $1$：
$\mathbf{1}^\top\mathbf{d} = \sum_i d_i\, y_i\tilde{\mathbf{w}}^{\star\top}\tilde{\mathbf{x}}_i = \tilde{\mathbf{w}}^{\star\top}\mathbf{G}^\top\mathbf{d} = 0$。
于是一整段乘子向量的线段都是最优的，都给出同一个 $\tilde{\mathbf{w}}^\star$ 和同一个对偶值；从
$\mathbf{0}$ 出发的投影上升只是返回该线段上的一个点。在线段的每个端点处，四个间隔为 $1$ 的点中有一个实际上 $\alpha_i = 0$
（Exercise :exref:`ex_mdl-constrained-optimization-duality-offset-folded-svm-dual`c）。
记住，互补松弛是单向的：$\alpha_i > 0$
保证间隔为 $1$，但间隔为 $1$ 并不强制 $\alpha_i > 0$。

### Water-Filling

我们的第二个完整例子既有闭式解，又有一幅令人过目难忘的物理图景。设发射机必须把总功率预算 $P$
分配到 $n$ 条独立的通信信道上。信道 $i$ 的背景噪声功率为 $N_i > 0$，分配功率 $P_i \ge 0$ 给它产生的传输速率为每次使用 $\log(1 + P_i / N_i)$ nats
:cite:`Cover.Thomas.1999`。（Cover 与 Thomas 对实高斯信道带因子 $\tfrac12$，那只会重新缩放下面的拉格朗日乘子而不改变最优分配。）为最大化总速率，我们解

$$
\max_{\mathbf{P}}\; U(\mathbf{P}) = \sum_{i=1}^n \log\left(1 + \frac{P_i}{N_i}\right)
\quad \textrm{subject to} \quad P_i \ge 0, \;\; \sum_i P_i = P.
$$
:eqlabel:`eq_mdl-opt-waterfilling`

最大化凹函数 $U$ 等价于在仿射约束下极小化凸函数 $-U$。由于存在严格为正的可行分配，Slater 条件成立，KKT 条件既必要又充分。对预算等式 $\sum_i P_i - P = 0$ 引入乘子 $\nu$，对非负性约束 $-P_i \le 0$ 引入乘子 $\lambda_i \ge 0$，$-U$ 的拉格朗日函数的平稳条件为

$$
\frac{1}{N_i + P_i} = \nu - \lambda_i .
$$

现在分两种情形读出结论。只要信道 $i$ 获得正功率
（$P_i > 0$），互补松弛就迫使 $\lambda_i = 0$，于是
$N_i + P_i = 1/\nu$：每条活跃信道最终都处于完全相同的总电平 $1/\nu$。只要信道 $i$ 未获得功率（$P_i = 0$），对偶可行性
$\lambda_i = \nu - 1/N_i \ge 0$ 要求 $N_i \ge 1/\nu$。记 $\theta = 1/\nu$ 为这个公共阈值，最优分配取紧致形式

$$
P_i^\star = \max(\theta - N_i,\, 0),
\qquad \textrm{with } \theta \textrm{ set by } \sum_i \max(\theta - N_i,\, 0) = P.
$$

这就是经典的**注水**（water-filling）法则。把每条信道想象成一个底面高度为 $N_i$ 的水槽，把体积 $P$ 的水倒入这组水槽。如
:numref:`fig_mdl-opt-water-filling` 所示，水面沉降到统一的水平面高度 $\theta$，把最多的功率倒进最安静的信道，而任何底面高于 $\theta$ 的水槽完全干燥。因为 $\sum_i \max(\theta - N_i, 0)$ 连续、分段线性、在 $\theta \le \min_i N_i$ 时为零且在
$\theta > \min_i N_i$ 时严格递增，任何预算 $P > 0$ 都确定唯一的水位 $\theta$，二分法轻而易举地就能找到它。
（:numref:`subsec_mdl-projected-gd` 中的单纯形投影具有同样但反向的阈值结构：从每个分量减去公共电平并截断到零。）

![对下方的代码单元的噪声底面与预算做注水：把 $P=3$ 单位的功率倒入底面为 $N_i$ 的水槽，会把三条最安静的信道填到公共水位 $\theta=1/\nu^\star\approx1.43$，各分配 $P_i^\star=\theta-N_i$，而底面高于 $\theta$ 的两个水槽什么都不分，正如互补松弛所要求。](../img/mdl-opt-water-filling.svg)
:label:`fig_mdl-opt-water-filling`

影子价格命题赋予 $\nu^\star$ 直接的工程含义。由于最大化 $U$ 等价于极小化 $-U$，把预算从 $P$ 放松到 $P + v$ 使 $-U^\star$ 以变化率 $-\nu^\star$ 变化，所以
$\mathrm{d}U^\star / \mathrm{d}P = \nu^\star = 1/\theta$：最优乘子就是每单位额外功率获得的额外通信速率。让我们为五条信道计算注水分配，并在 $P \pm 10^{-4}$ 处用有限差分检验这一影子价格的预测。

```{.python .input #constrained-water-filling}
N = np.array([0.1, 0.4, 0.8, 1.6, 2.5])       # channel noise levels
P = 3.0                                       # total power budget

def water_fill(P, N, steps=60):
    lo, hi = N.min(), N.min() + P             # bracket for the water level
    for _ in range(steps):                    # bisection on the level theta
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if np.maximum(0, mid - N).sum() < P else (lo, mid)
    theta = 0.5 * (lo + hi)
    return theta, np.maximum(0.0, theta - N)

theta, power = water_fill(P, N)
print('water level theta =', f'{theta:.6f}', ' P* =', power.round(4),
      ' total =', f'{power.sum():.6f}')
print('wet channels at the common level:', (N + power)[power > 0].round(6))
print('dry channels above the level:    ', bool((N[power == 0] >= theta).all()))
rate = lambda power: np.log(1.0 + power / N).sum()
dP = 1e-4                                     # shadow price, two ways
nu = 1.0 / theta
sens = (rate(water_fill(P + dP, N)[1]) - rate(water_fill(P - dP, N)[1])) / (2 * dP)
print(f'nu = 1/theta = {nu:.6f} vs finite-difference dU*/dP = {sens:.6f}')
```

功率预算在机器精度内满足，三条活跃信道都处于公共水位 $\theta = (3 + 0.1 + 0.4 + 0.8)/3 \approx 1.4333$，位于 $1.6$ 和 $2.5$ 的嘈杂信道保持干燥，正如对偶可行性所要求。此外，乘子 $\nu^\star = 1/\theta = 0.697674$ 在全部六个打印的小数位上与有限差分敏感度
$\mathrm{d}U^\star / \mathrm{d}P$ 相符。

### An Explicit Duality Gap
:label:`subsec_mdl-explicit-duality-gap`

弱对偶性对每个问题都成立，但强对偶性不然。一个一维非凸例子让间隙变得具体。在定义域
$\mathcal{D} = [0, 1]$ 上考虑

$$
\min_{x \in [0, 1]}\; f(x) = -x^2
\quad \textrm{subject to} \quad g(x) = x - \tfrac12 \le 0 .
$$

由于 $f(x) = -x^2$ 是凹的而非凸的，问题非凸。可行集为 $[0, \tfrac12]$，最小值在右端点处，$p^\star = f(\tfrac12) = -\tfrac14$。我们只对约束
$g(x) \le 0$ 做对偶化，把 $\mathcal{D} = [0, 1]$ 保留为硬定义域约束，
使 :eqref:`eq_mdl-opt-dual-function` 中的下确界在 $[0, 1]$ 上取（弱
对偶性照常适用）。对任意 $\lambda \ge 0$，拉格朗日函数
$\mathcal{L}(x, \lambda) = -x^2 + \lambda(x - \tfrac12)$ 关于 $x$ 是凹的，因此它在 $[0, 1]$ 上的最小值必在两个端点之一处：
$\mathcal{L}(0, \lambda) = -\lambda/2$ 或
$\mathcal{L}(1, \lambda) = \lambda/2 - 1$。因此，

$$
q(\lambda) = \min\!\left(-\frac{\lambda}{2},\; \frac{\lambda}{2} - 1\right),
$$

它是分段线性的凹函数，正如所保证的那样。两条直线相交于 $\lambda^\star = 1$，那里 $d^\star = -\tfrac12 < -\tfrac14 = p^\star$：一个大小为 $\tfrac14$ 的严格对偶间隙。让我们画出 $q(\lambda)$ 与 $p^\star$，把这条非凸对偶曲线与本节开头裁剪问题的图对比。

```{.python .input #constrained-duality-gap}
xs = np.linspace(0.0, 1.0, 4001)              # the domain D = [0, 1]
fx, gx = -xs**2, xs - 0.5                     # objective and constraint on D
p_star = fx[gx <= 0.0].min()                  # primal optimum: -1/4
lams = np.linspace(0.0, 3.0, 601)
q = np.array([(fx + lam * gx).min() for lam in lams])  # dual function on D
d_star, lam_star = q.max(), lams[q.argmax()]
print(f'p* = {p_star:.4f},  d* = {d_star:.4f} at lambda = {lam_star:.2f},'
      f'  gap = {p_star - d_star:.4f}')
d2l.plot(lams, [q, np.full_like(lams, p_star)], 'lambda', 'value',
         legend=['dual function q(lambda)', 'primal optimum p*'])
```

不同于光滑上升并触到 $p^\star$ 的裁剪曲线，这条帐篷形曲线在 $-\tfrac12$ 处达到峰值，比原问题最优值整整低四分之一。注意严格可行点当然存在——$x = \tfrac14$ 位于 $\mathcal{D}$ 内部且 $g(\tfrac14) = -\tfrac14 < 0$——所以间隙完全由缺乏凸性造成，而非 Slater 条件的失败。回到
:numref:`fig_mdl-opt-primal-dual-gap` 的 (b) 面板，映像曲线
$\{(u, -(u + \tfrac12)^2) : u \in [-\tfrac12, \tfrac12]\}$ 向下弯曲，因此 $\mathcal{A}$ 下方的任何支撑线都到不了 $(0, p^\star)$；最高的一条，斜率为 $-1$，只能认证出 $-\tfrac12$。

两个悬而未决的挑战仍然存在。第一，对非凸问题，对偶能给出最优值的界却未必能到达它。第二，即使鞍点存在，同时更新 $\mathbf{x}$ 和 $\boldsymbol{\lambda}$ 也可能不收敛，这是极小极大训练中的一个核心困难。虽然训练整个深度网络是非凸的，但它的许多构件（投影、截断更新、最后一层拟合以及凸信赖域子问题）都是凸的，本节的一切都直接适用于它们。不过到目前为止，本章的每个推导都假定了精确的实数算术；下一节我们转向：当决定答案的是有限浮点精度而非优化算法本身时，会发生什么。

## Summary

对任何带约束的优化问题，拉格朗日对偶函数
$q(\boldsymbol{\lambda}, \boldsymbol{\nu}) = \inf_{\mathbf{x} \in \mathcal{D}} \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu})$
都是凹的，且满足弱对偶性 $q(\boldsymbol{\lambda}, \boldsymbol{\nu}) \le p^\star$，
因此每一组 $\boldsymbol{\lambda} \succeq 0$ 都认证原问题最优值的一个下界。当原问题凸且满足 Slater 条件（对全部非仿射不等式有严格可行点）时，强
对偶性弥合间隙（$d^\star = p^\star$），且可取到的原始—对偶最优点构成拉格朗日函数的鞍点。对线性约束，对偶化归为凸共轭，
$q(\boldsymbol{\lambda}) = -f^*(-\mathbf{A}^\top\boldsymbol{\lambda}) - \mathbf{b}^\top\boldsymbol{\lambda}$，
它把诸如 log-sum-exp 与负熵这样的共轭对直接转化为对偶表述。在强对偶性下，最优乘子充当
影子价格（在 $p^\star$ 可微处
$\lambda_i^\star = -\partial p^\star / \partial u_i$、
$\nu_j^\star = -\partial p^\star / \partial v_j$），解释了为什么凸损失下权重衰减与范数约束等价、为什么 SVM 乘子在支持向量之外为零，以及为什么注水乘子
$1/\theta$ 度量每单位功率的通信速率。没有凸性时，可能留下严格对偶间隙，如在约束 $x \le \tfrac12$ 下在 $[0, 1]$ 上极小化 $-x^2$ 所示。

## Exercises

1. **共轭对。** 从 :eqref:`eq_mdl-opt-conjugate`
   出发计算每个共轭。
    1. $f(\mathbf{x}) = \lambda\|\mathbf{x}\|_1$，$\lambda > 0$。
    1. $f(\mathbf{x}) = \tfrac12 \mathbf{x}^\top \mathbf{A} \mathbf{x}$，$\mathbf{A} \succ 0$。Fenchel--Young 不等式
       :eqref:`eq_mdl-opt-fenchel-young` 对这一对给出什么陈述？
    1. $\mathbb{R}$ 上的 softplus $f(t) = \log(1 + e^t)$。logit $t$ 对软标签 $p \in [0, 1]$ 的二元
       交叉熵是
       $\log(1 + e^t) - pt$。用 Fenchel--Young 证明它至少是二元熵 $H(p) = -p\log p - (1-p)\log(1-p)$，且当且仅当 $p = 1/(1 + e^{-t})$（$t$ 的 sigmoid）时取等。把差写成一个 KL 散度。
    1. :numref:`subsec_mdl-recognizing-convexity` 的双阱函数 $\phi_0(x) = (x^2 - 1)^2$（那里的函数 $\phi$
       去掉其倾斜项 $x/2$）不是凸的。求它的凸包络
       $\phi_0^{**}$ 以及 $\phi_0^{**} < \phi_0$ 的集合。

   *改编自 Boyd and Vandenberghe,
   [Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/),
   Examples 3.22 and 3.26。*
   :exlabel:`ex_mdl-convexity-conjugate-pairs`

1. **最大熵与温度。** 概率向量
   $\mathbf{p} \in \mathbb{R}^n$ 的熵是 $H(\mathbf{p}) = -\sum_i p_i \log p_i$。
   本练习从约束一侧推导 softmax。
    1. 只用一个拉格朗日乘子，在约束 $\sum_i p_i = 1$ 下最大化 $H$，忽略符号约束 $p_i \ge 0$。证明唯一的驻点是均匀分布。为什么忽略符号约束不改变答案？
    1. 固定得分 $s_1, \ldots, s_n$（不全相等）和一个严格介于 $\min_i s_i$ 与 $\max_i s_i$ 之间的目标 $\bar s$，并加入约束
       $\sum_i p_i s_i = \bar s$。证明最大化者为
       $\mathbf{p} = \mathrm{softmax}(\beta\mathbf{s})$，其中标量 $\beta$
       由得分约束的乘子确定。证明 $\mathrm{softmax}(\beta\mathbf{s})$ 下的平均得分关于 $\beta$ 严格递增，因此恰好有一个 $\beta$ 达到目标。
    1. 设 $H^\star(\bar s)$ 为最大熵。证明
       $\mathrm{d}H^\star / \mathrm{d}\bar s = -\beta$，即该乘子为得分约束定价，正如
       :numref:`subsec_mdl-closest-point` 的乘子为偏置 $b$ 定价。对哪些目标 $\bar s$ 而言 $\beta$ 为负？当 $\bar s$ 逼近 $\max_i s_i$ 时，softmax 温度 $1/\beta$ 会怎样？
   :exlabel:`ex_mdl-lagrangian-duality-max-entropy`

1. **$\ell_1$ 极小化的对偶证书。** Basis pursuit，

   $$\min_{\mathbf{x}}\; \|\mathbf{x}\|_1 \quad \textrm{subject to} \quad \mathbf{A}\mathbf{x} = \mathbf{b},$$

   其中 $\mathbf{A} \in \mathbb{R}^{m \times n}$ 且 $m < n$，为一个欠定线性方程组选出稀疏解。它的约束是仿射的，
   所以 Slater 条件只需要一个可行点，且只要方程组有解就给出
   $d^\star = p^\star$。$\|\cdot\|_1$ 的共轭是盒子
   $\{\mathbf{y} : \|\mathbf{y}\|_\infty \le 1\}$ 的示性函数。
    1. 使用 :eqref:`eq_mdl-opt-dual-conjugate` 的等式形式证明：把 $\boldsymbol{\nu}$ 换成 $-\boldsymbol{\nu}$ 后，
       对偶问题为 $\max_{\boldsymbol{\nu}} \mathbf{b}^\top \boldsymbol{\nu}$
       subject to $\|\mathbf{A}^\top \boldsymbol{\nu}\|_\infty \le 1$。
    1. 对 $\mathbf{A} = (1\;\; 2)$ 与 $b = 2$ 手工求解两个问题，
       并验证 $d^\star = p^\star$。
    1. 设 $\mathbf{x}^\star$ 与 $\boldsymbol{\nu}^\star$ 为最优。证明：凡
       $|(\mathbf{A}^\top \boldsymbol{\nu}^\star)_i| < 1$ 处必有
       $x_i^\star = 0$，而凡 $x_i^\star \neq 0$ 处必有
       $(\mathbf{A}^\top \boldsymbol{\nu}^\star)_i = \mathrm{sign}(x_i^\star)$。已知一个满足
       $\mathbf{A}\mathbf{x} = \mathbf{b}$ 的候选 $\mathbf{x}$。一个向量 $\boldsymbol{\nu}$ 须满足哪些条件才能不求解问题本身而认证 $\mathbf{x}$ 最优？

1. **支持向量与对偶值。** 对偏置折入的 SVM 对偶
   :eqref:`eq_mdl-opt-svm-dual-folded`，设 $\boldsymbol{\alpha}^\star$ 为最优且
   $\tilde{\mathbf{w}}^\star = \sum_i \alpha_i^\star y_i \tilde{\mathbf{x}}_i$。
    1. 通过写出对偶在卦限上的 KKT 条件，证明 $\sum_i \alpha_i^\star = \|\tilde{\mathbf{w}}^\star\|^2$。由此得出对偶最优值等于原问题值
       $\tfrac12 \|\tilde{\mathbf{w}}^\star\|^2$。
    1. 证明删除一个 $\alpha_j^\star = 0$ 的训练点后，其余乘子对缩小后的问题仍是最优的，且 $\tilde{\mathbf{w}}^\star$ 不变。在留一法（leave-one-out）验证中，$n$ 个点中的每一个都由在其余
       $n - 1$ 个点上训练的 SVM 分类。由此得出：留一法错误率至多是 $\alpha_i^\star > 0$ 的点的比例，且对每个最优
       $\boldsymbol{\alpha}^\star$ 都成立。哪个最优 $\boldsymbol{\alpha}^\star$ 给出最好的界？
    1. [code] SVM 单元的矩阵 $\mathbf{Q}$ 秩为 $3$。设 $S$
       为 $\alpha_i^\star > 0$ 的四个下标，$\mathbf{G}_S$ 为
       `G` 的对应行。求非零的 $\mathbf{d} \in \mathbb{R}^4$
       使 $\mathbf{G}_S^\top\mathbf{d} = \mathbf{0}$（用 $\mathbf{G}_S^\top$ 的
       `np.linalg.svd`），并把 $\boldsymbol{\alpha}^\star_S + t\mathbf{d}$ 沿
       每个方向移动直到某个分量到零。验证两个端点都是对偶可行的、对偶值为 $\tfrac{41}{98}$，并给出同一个
       $\tilde{\mathbf{w}}^\star$。每个端点处哪个间隔为 $1$ 的点 $\alpha_i = 0$？这对从乘子读出
       “支持向量”意味着什么？（你应找到端点
       $(0, 0.204, 0, 0, 0, 0.192, 0, 0.441)$ 与
       $(0.204, 0, 0, 0, 0, 0.273, 0, 0.359)$。）
   :exlabel:`ex_mdl-constrained-optimization-duality-offset-folded-svm-dual`

1. [code] **梯度下降—上升。** ● 原始—对偶方法与 GAN
   训练同时用梯度下降更新极小化变量、用梯度上升更新极大化变量。
    1. 对双线性博弈 $\min_x \max_y\, xy$（其鞍点是原点），把同时下降—上升，
       $x \leftarrow x - \eta y$ 与 $y \leftarrow y + \eta x$，写成一个线性
       映射。证明对每个 $\eta > 0$，任何非零起点都螺旋远离鞍点。证明交替版本（$y$-更新使用新的 $x$）是行列式为 $1$ 的线性映射。当 $\eta < 2$ 时它的迭代点如何运动？
    1. 在 :numref:`subsec_mdl-closest-point` 最近点问题的拉格朗日函数
       $\mathcal{L}(\mathbf{x}, \nu) = \tfrac12\mathbf{x}^\top \mathbf{x} + \nu(\mathbf{a}^\top \mathbf{x} - b)$
       上运行同时下降—上升，此处取 $\mathbf{a} = (1, 2)$、$b = 1$，起点
       $\mathbf{x} = \mathbf{0}$、$\nu = 0$。找出迭代点收敛到
       $(\mathbf{x}^\star, \nu^\star)$ 的步长。从更新作用于数对
       $(\mathbf{a}^\top \mathbf{x} / \|\mathbf{a}\|, \nu)$ 以及 $\mathbf{x}$ 中与 $\mathbf{a}$ 正交的分量的特征值出发推导它们。
    1. 给双线性博弈的目标加上 $\tfrac{\epsilon}{2} x^2$（$0 < \epsilon \le 2$）。哪些步长下同时下降—上升现在收敛？上一部分拉格朗日函数的哪一项扮演 $\epsilon$ 的角色？
   :exlabel:`ex_mdl-lagrangian-duality-descent-ascent`

1. [code] **没有凸性时的惩罚与约束。** ● 对凸损失，
   :numref:`subsec_mdl-weight-decay-duality` 表明权重衰减与范数约束描出相同的解。改为取非凸
   一维损失 $\ell(w) = (w - 1)^2 (w - 3)^2 - w$，其局部极小在 $w = 1.16$ 与 $w = 3.11$ 附近。
    1. 在 $w$ 的细网格上，对对数网格上的 $\lambda$ 计算带惩罚的极小点
       $w_\lambda = \mathrm{argmin}_w\, \ell(w) + \tfrac\lambda2 w^2$，并对 $r \in [0, 3.2]$ 计算约束最优
       $p^\star(r) = \min \{\ell(w) : w^2 \le r^2\}$。把点 $(w_\lambda^2, \ell(w_\lambda))$ 叠画在曲线
       $(r^2, p^\star(r))$ 之上。哪些预算 $r$ 永远不是某个带惩罚极小点的范数 $|w_\lambda|$？
    1. 证明 $w_\lambda$ 极小化 $\ell(w) + \tfrac\lambda2 w^2$ 当且
       仅当过 $(w_\lambda^2, \ell(w_\lambda))$、斜率为 $-\tfrac\lambda2$ 的直线位于集合
       $\{(w^2, \ell(w)) : w \in \mathbb{R}\}$ 的每个点之下。用这一点和 :numref:`fig_mdl-opt-primal-dual-gap` 的支撑线图景解释缺失的预算。
    1. 在缺失范围内选一个约束起作用的预算 $r$。计算约束解的 KKT 乘子 $\lambda$，约束按正文写成 $\tfrac12 w^2 \le \tfrac12 r^2$，并找出使带该 $\lambda$ 的惩罚目标更低的一个点。计算约束问题的对偶间隙 $p^\star(r) - d^\star(r)$。
   :exlabel:`ex_mdl-lagrangian-duality-penalty-nonconvex`

1. [extended] **熵正则化的最优传输。** ●● 给定概率向量
   $\mathbf{p} \in \mathbb{R}^n$、$\mathbf{r} \in \mathbb{R}^m$ 和代价
   矩阵 $\mathbf{C} \in \mathbb{R}^{n \times m}$，最优传输求把质量 $\mathbf{p}$ 搬到质量 $\mathbf{r}$ 的最便宜方案 $\boldsymbol{\Gamma}$，

   $$\mathrm{OT} = \min_{\boldsymbol{\Gamma} \ge 0}\; \sum_{i,j} C_{ij} \Gamma_{ij} \quad \textrm{subject to} \quad \boldsymbol{\Gamma} \mathbf{1} = \mathbf{p}, \;\; \boldsymbol{\Gamma}^\top \mathbf{1} = \mathbf{r},$$

   一个带 $nm$ 个变量的线性规划。熵正则化
   :cite:`Cuturi.2013` 在目标上加入 $\varepsilon \sum_{i,j} \Gamma_{ij} (\log \Gamma_{ij} - 1)$，
   其中 $\varepsilon > 0$；记 $\boldsymbol{\Gamma}_\varepsilon$
   为正则化后的最优解。用 Sinkhorn 迭代求解它，被用来比较分布
   :cite:`Peyre.Cuturi.2019`。
    1. 对边际约束构造含项
       $\boldsymbol{\phi}^\top (\mathbf{p} - \boldsymbol{\Gamma} \mathbf{1}) + \boldsymbol{\psi}^\top (\mathbf{r} - \boldsymbol{\Gamma}^\top \mathbf{1})$
       的拉格朗日函数。证明
       $\boldsymbol{\Gamma}_\varepsilon = \mathrm{diag}(\mathbf{u})\, \mathbf{K}\, \mathrm{diag}(\mathbf{v})$，其中
       $K_{ij} = e^{-C_{ij} / \varepsilon}$、$u_i = e^{\phi_i / \varepsilon}$、
       且 $v_j = e^{\psi_j / \varepsilon}$。为什么符号约束
       $\Gamma_{ij} \ge 0$ 可以不放进拉格朗日函数？
    1. 证明对偶函数为

       $$q(\boldsymbol{\phi}, \boldsymbol{\psi}) = \mathbf{p}^\top \boldsymbol{\phi} + \mathbf{r}^\top \boldsymbol{\psi} - \varepsilon \sum_{i,j} e^{(\phi_i + \psi_j - C_{ij}) / \varepsilon},$$

       且固定 $\boldsymbol{\psi}$、对 $\boldsymbol{\phi}$ 精确最大化它给出 Sinkhorn 更新
       $\mathbf{u} = \mathbf{p} / (\mathbf{K} \mathbf{v})$（逐元素）。
       由此得出：Sinkhorn 算法是凹函数上的块坐标上升，其对偶值从不减小。为什么每个对偶值都是 $\mathrm{OT}$ 的下界？
    1. 设 $H(\boldsymbol{\Gamma}) = -\sum_{i,j} \Gamma_{ij} \log \Gamma_{ij}$，并容许使用：每个可行方案都满足
       $\max(H(\mathbf{p}), H(\mathbf{r})) \le H(\boldsymbol{\Gamma}) \le H(\mathbf{p}) + H(\mathbf{r})$。
       证明
       $0 \le \sum_{i,j} C_{ij} (\boldsymbol{\Gamma}_\varepsilon)_{ij} - \mathrm{OT} \le \varepsilon \min(H(\mathbf{p}), H(\mathbf{r}))$。
    1. 设代价都在 $[0, 1]$ 内。在 float64 中，$x$ 超过约 $745$ 时 $e^{-x}$ 舍入为零。对哪些 $\varepsilon$，$\mathbf{K}$ 的元素可能为零？那时乘性
       更新 $\mathbf{u} = \mathbf{p} / (\mathbf{K}\mathbf{v})$ 会怎样？解释为什么直接更新
       $\boldsymbol{\phi}$ 与 $\boldsymbol{\psi}$（用 log-sum-exp 替代与 $\mathbf{K}$ 的乘积）能避免这个问题。
   :exlabel:`ex_mdl-lagrangian-duality-entropic-ot`

1. [code] **岭回归的对偶。** 把
   $\min_{\mathbf{w}}\tfrac12\|\mathbf{A}\mathbf{w} - \mathbf{b}\|^2 + \tfrac\lambda2\|\mathbf{w}\|^2$，
   其中 $\mathbf{A} \in \mathbb{R}^{n \times d}$，写成
   $\min_{\mathbf{w}, \mathbf{z}}\tfrac12\|\mathbf{z}\|^2 + \tfrac\lambda2\|\mathbf{w}\|^2$
   subject to $\mathbf{A}\mathbf{w} - \mathbf{b} - \mathbf{z} = \mathbf{0}$，
   乘子为 $\boldsymbol{\alpha} \in \mathbb{R}^n$。
    1. 对 $\mathbf{z}$ 和 $\mathbf{w}$ 极小化拉格朗日函数，得
       $\mathbf{z} = \boldsymbol{\alpha}$、$\mathbf{w} = -\mathbf{A}^\top\boldsymbol{\alpha}/\lambda$，
       以及对偶函数
       $q(\boldsymbol{\alpha}) = -\tfrac12\|\boldsymbol{\alpha}\|^2 - \tfrac1{2\lambda}\boldsymbol{\alpha}^\top\mathbf{A}\mathbf{A}^\top\boldsymbol{\alpha} - \mathbf{b}^\top\boldsymbol{\alpha}$。
       为什么强对偶性成立？
    1. 最大化 $q$ 得
       $\boldsymbol{\alpha}^\star = -\lambda(\mathbf{A}\mathbf{A}^\top + \lambda\mathbf{I})^{-1}\mathbf{b}$
       与
       $\mathbf{w}^\star = \mathbf{A}^\top(\mathbf{A}\mathbf{A}^\top + \lambda\mathbf{I})^{-1}\mathbf{b}$。
       解释为什么解是 $\mathbf{A}$ 各行的组合，正如 SVM 权重向量是数据点的组合；以及为什么数据只通过 $\mathbf{A}\mathbf{A}^\top$ 进入。
    1. 对 $n = 20$ 个样本与 $d = 50$ 个特征，数值验证原始求解
       $(\mathbf{A}^\top\mathbf{A} + \lambda\mathbf{I})\mathbf{w} = \mathbf{A}^\top\mathbf{b}$
       与对偶公式在约 $10^{-14}$ 精度内一致，且原问题值与对偶值相等。当 $n \ll d$ 时哪个求解更便宜？把 $\mathbf{A}\mathbf{A}^\top$ 换成核矩阵会得到什么？
   :exlabel:`ex_mdl-lagrangian-duality-ridge-dual`

[Discussions](https://d2l.discourse.group/t/36860)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §35.7]{.kicker}

Duality<br>**Lagrange dual function · weak & strong duality · Slater's condition · shadow prices · Fenchel conjugates · SVM & water-filling**
:::
:::

::: {.slide title="梯度非零时认证最优性"}
[Motivation]{.kicker}

::: {.cols .vc}
::: {.col}
设 $\min_{\|\mathbf{x}\|_2 \le 1}\tfrac12\|\mathbf{x} - \mathbf{x}_0\|_2^2$（$\mathbf{x}_0 = (3, 4)$）的迭代求解器停在可行点 $\mathbf{x} = (0.55, 0.835)$，$f(\mathbf{x}) = 8.01 \ge p^\star$：

- **无约束检验为何失效：**在约束最优 $\mathbf{x}^\star = (0.6, 0.8)$ 处，$\nabla f(\mathbf{x}^\star) = (-2.4, -3.2) \neq \mathbf{0}$。
- **对偶下界证书：**对任意 $\lambda \ge 0$，在圆盘上 $\lambda g(\mathbf{x}) \le 0$，故在 $\mathbb{R}^2$ 全域极小化 $f(\mathbf{x}) + \lambda g(\mathbf{x})$ 认证出铁打的下界 $q(\lambda) \le p^\star$。
:::

::: {.col .fig .big}
@fig:ch35-opt-dual-lower-bound-cert
:::
:::
:::

::: {.slide title="把约束折入无约束下界"}
[The Dual Problem]{.kicker}

对裁剪问题（$f(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{x}_0\|^2$，$g(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|^2 - 1) \le 0$，$\|\mathbf{x}_0\|^2 = 25$），固定任意 $\lambda \ge 0$：

$$\min_{\mathbf{x} \in \mathbb{R}^2} \big[f(\mathbf{x}) + \lambda\,g(\mathbf{x})\big] \le \min_{\|\mathbf{x}\| \le 1} \big[f(\mathbf{x}) + \underbrace{\lambda\,g(\mathbf{x})}_{\le 0}\big] \le \min_{\|\mathbf{x}\| \le 1} f(\mathbf{x}) = p^\star$$

- **闭式无约束极小化：**令 $\nabla_{\mathbf{x}}\mathcal{L}(\mathbf{x}, \lambda) = (\mathbf{x} - \mathbf{x}_0) + \lambda\mathbf{x} = \mathbf{0}$ 得唯一极小点 $\mathbf{x}(\lambda) = \frac{\mathbf{x}_0}{1 + \lambda}$。
- **计算下界 $q(\lambda) = \mathcal{L}(\mathbf{x}(\lambda), \lambda)$：**
  $$q(\lambda) = \frac{25}{2}\frac{\lambda^2}{(1+\lambda)^2} + \frac{\lambda}{2}\left(\frac{25}{(1+\lambda)^2} - 1\right) = \frac{25}{2}\frac{\lambda}{1 + \lambda} - \frac{\lambda}{2}$$
- **最紧下界：**令 $q'(\lambda) = \frac{25}{2(1+\lambda)^2} - \frac12 = 0$ 选出 $\lambda^\star = 4$，此处 $q(4) = 10 - 2 = \mathbf{8 = p^\star}$，立刻证明 $8.01$ 距最优不超过 $0.01$。
:::

::: {.slide title="在单位圆盘上可视化对偶函数"}
[The Dual Problem]{.kicker}

::: {.cols .vc}
::: {.col}
每个 $\lambda \ge 0$ 都提供有效下界 $q(\lambda) \le p^\star = 8$：

| $\lambda$ | $0$ | $1$ | $2$ | $3$ | **$4$** | $5$ | $8$ |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| $q(\lambda)$ | $0.00$ | $5.75$ | $7.33$ | $7.88$ | **$8.00$** | $7.92$ | $7.11$ |

- 当 $\lambda < 4$ 时，$\mathbf{x}(\lambda)$ 位于圆盘之外（$g > 0$）。
- 当 $\lambda > 4$ 时，$\mathbf{x}(\lambda)$ 被拉得严格靠内（$g < 0$）。
- 当 $\lambda^\star = 4$ 时，$\mathbf{x}(4) = (0.6, 0.8)$ 落在边界圆上（$g = 0$）。
:::

::: {.col .fig}
@!mdl-lagrangian-duality-a-lower-bound-from-one-multiplier
:::
:::
:::

::: {.slide title="拉格朗日对偶函数总是凹的"}
[The Dual Problem]{.kicker}

::: {.cols .vc}
::: {.col}
**拉格朗日对偶函数**是 $\mathcal{L}$ 在 $\mathbf{x} \in \mathcal{D}$ 上的无约束下确界：

$$q(\boldsymbol{\lambda}, \boldsymbol{\nu}) = \inf_{\mathbf{x} \in \mathcal{D}}\left[f(\mathbf{x}) + \sum_{i=1}^m \lambda_i\,g_i(\mathbf{x}) + \sum_{j=1}^p \nu_j\,h_j(\mathbf{x})\right]$$

- **普适凹性：**对每个固定 $\mathbf{x}$，$\mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu})$ 对 $(\boldsymbol{\lambda}, \boldsymbol{\nu})$ 是仿射的。由于仿射直线的逐点下确界总是凹的，**即使原问题非凸，$q$ 也凹**。
:::

::: {.col .fig}
@fig:ch35-opt-concave-infimum-envelope
:::
:::
:::

::: {.slide title="弱对偶性与对偶间隙"}
[The Dual Problem]{.kicker}

在 $\boldsymbol{\lambda} \succeq \mathbf{0}$ 与 $\boldsymbol{\nu}$ 上最大化 $q(\boldsymbol{\lambda}, \boldsymbol{\nu})$ 定义了凸的**对偶问题**：

$$d^\star = \sup_{\boldsymbol{\lambda} \succeq \mathbf{0},\, \boldsymbol{\nu}} q(\boldsymbol{\lambda}, \boldsymbol{\nu}) \le \inf_{\mathbf{x}\text{ feasible}} f(\mathbf{x}) = p^\star$$

- **弱对偶性（$d^\star \le p^\star$）的两行证明：**对任意原始可行 $\mathbf{x}$（$g_i(\mathbf{x}) \le 0, h_j(\mathbf{x}) = 0$）与任意对偶可行 $(\boldsymbol{\lambda} \succeq \mathbf{0}, \boldsymbol{\nu})$，每个惩罚项都满足 $\lambda_i g_i(\mathbf{x}) \le 0$ 且 $\nu_j h_j(\mathbf{x}) = 0$：
  $$q(\boldsymbol{\lambda}, \boldsymbol{\nu}) = \inf_{\mathbf{z} \in \mathcal{D}}\mathcal{L}(\mathbf{z}, \boldsymbol{\lambda}, \boldsymbol{\nu}) \le \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu}) = f(\mathbf{x}) + \sum_{i=1}^m \lambda_i g_i(\mathbf{x}) + \sum_{j=1}^p \nu_j h_j(\mathbf{x}) \le f(\mathbf{x})$$
- **对偶间隙与停止证书：**非负差 $p^\star - d^\star \ge 0$ 就是**对偶间隙**。任何对偶可行对 $(\boldsymbol{\lambda}, \boldsymbol{\nu})$ 都立刻通过 $f(\mathbf{x}) - p^\star \le f(\mathbf{x}) - q(\boldsymbol{\lambda}, \boldsymbol{\nu})$ 界住任意原始可行候选 $\mathbf{x}$ 的次优程度。
:::

::: {.slide title="Slater 条件与强对偶性"}
[Strong Duality]{.kicker}

::: {.cols .vc}
::: {.col}
- **Slater 条件（$\Rightarrow d^\star = p^\star$）：**若原问题凸（$f, g_i$ 凸，$h_j$ 仿射）且存在 $\bar{\mathbf{x}} \in \mathrm{relint}(\mathcal{D})$ 满足 $g_i(\bar{\mathbf{x}}) < 0$（对非仿射 $g_i$）、$g_i(\bar{\mathbf{x}}) \le 0$（对仿射 $g_i$）与 $h_j(\bar{\mathbf{x}}) = 0$，则**强对偶性成立（$d^\star = p^\star$）**且存在对偶最优乘子 $(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$。
- **仿射捷径：**当所有不等式都是线性/仿射时（LP、SVM），仅需可行性即可。
:::

::: {.col .fig .big}
@fig:ch35-opt-slater-interior-point
:::
:::
:::

::: {.slide title="强对偶性的支撑线几何"}
[Strong Duality]{.kicker}

::: {.cols .vc}
::: {.col}
对单条不等式 $g(\mathbf{x}) \le 0$，构造可达到的约束值与目标值的上图集合：

$$\mathcal{A} = \big\{(u, t) : u \ge g(\mathbf{x}),\; t \ge f(\mathbf{x})\text{ for some }\mathbf{x} \in \mathcal{D}\big\}$$

- **可视化 $p^\star$ 与 $q(\lambda)$：**$p^\star$ 是 $\mathcal{A}$ 在竖直轴 $u = 0$ 上的最低高度 $t$。求值 $q(\lambda) = \inf_{(u,t)\in\mathcal{A}}(t + \lambda u)$ 相当于把斜率 $-\lambda$ 的直线从下方上推，直到它支撑 $\mathcal{A}$；其在 $u = 0$ 处的截距为 $q(\lambda)$。
- **为何凸性 + Slater 有效：**凸性使 $\mathcal{A}$ 为凸，从而 $(0, p^\star)$ 处存在支撑线；Slater 点 $u = g(\bar{\mathbf{x}}) < 0$ 阻止该线变成竖直的。
:::

::: {.col .fig}
@fig:mdl-opt-primal-dual-gap
:::
:::
:::

::: {.slide title="鞍点与极小—极大可交换性"}
[Strong Duality]{.kicker}

::: {.cols .vc}
::: {.col}
原始与对偶最优点是 $\mathcal{L}$ 上极小—极大博弈的两种次序：

$$d^\star = \sup_{\boldsymbol{\lambda} \succeq \mathbf{0}, \boldsymbol{\nu}}\inf_{\mathbf{x} \in \mathcal{D}}\mathcal{L} \;\le\; \inf_{\mathbf{x} \in \mathcal{D}}\sup_{\boldsymbol{\lambda} \succeq \mathbf{0}, \boldsymbol{\nu}}\mathcal{L} = p^\star$$

- **鞍点等价：**$d^\star = p^\star$ 且最优点取到，当且仅当 $(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ 是鞍点（$\mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}, \boldsymbol{\nu}) \le \mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star) \le \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$）。
- **KKT 必要性：**对 $\mathbf{x}$ 极小化给出 $\nabla_{\mathbf{x}}\mathcal{L} = \mathbf{0}$，而 $d^\star = p^\star$ 迫使 $\sum_i \lambda_i^\star g_i(\mathbf{x}^\star) = 0$。
:::

::: {.col .fig}
@fig:ch35-opt-saddle-minmax-game
:::
:::
:::

::: {.slide title="深度学习中的极小—极大博弈：GAN 与鲁棒性"}
[Strong Duality]{.kicker}

::: {.cols .vc}
::: {.col}
- **原始解恢复与降维：**当 $f$ 严格凸时，$\mathbf{x}^\star = \mathrm{argmin}_{\mathbf{x}}\mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ 从 $n$ 变量的对偶恢复原问题解（例如 $n \ll d$ 时的核 SVM）。
- **GAN 与对抗训练的旋转失稳：**在双线性博弈 $\min_x\max_y xy$ 上，同时梯度下降—上升每一步把半径乘以 $\sqrt{1 + \eta^2} > 1$，除非用 extragradient 或阻尼稳定，否则螺旋外扩。
:::

::: {.col .fig .big}
@fig:ch35-opt-bilinear-gda-spiral
:::
:::
:::

::: {.slide title="作为影子价格的拉格朗日乘子"}
[Sensitivity & Prices]{.kicker}

把约束放松为 $g_i(\mathbf{x}) \le u_i$ 与 $h_j(\mathbf{x}) = v_j$ 后，最优值改善多少？记 $p^\star(\mathbf{u}, \mathbf{v})$ 为扰动后的最优值：

- **全局敏感性下界：**在强对偶性与对偶最优 $(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ 下，任何对 $(\mathbf{u}, \mathbf{v})$ 可行的 $\mathbf{x}$ 满足：
  $$p^\star(\mathbf{0}, \mathbf{0}) = q(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star) \le f(\mathbf{x}) + \sum_{i=1}^m \lambda_i^\star g_i(\mathbf{x}) + \sum_{j=1}^p \nu_j^\star h_j(\mathbf{x}) \le f(\mathbf{x}) + \boldsymbol{\lambda}^{\star\top}\mathbf{u} + \boldsymbol{\nu}^{\star\top}\mathbf{v}$$
  对扰动可行的 $\mathbf{x}$ 取下确界得：
  $$p^\star(\mathbf{u}, \mathbf{v}) \ge p^\star(\mathbf{0}, \mathbf{0}) - \boldsymbol{\lambda}^{\star\top}\mathbf{u} - \boldsymbol{\nu}^{\star\top}\mathbf{v}$$
- **微分形式的影子价格：**凡 $p^\star(\mathbf{u}, \mathbf{v})$ 在 $(\mathbf{0}, \mathbf{0})$ 处可微，就有
  $$\lambda_i^\star = -\frac{\partial p^\star}{\partial u_i}(\mathbf{0}, \mathbf{0}), \qquad \nu_j^\star = -\frac{\partial p^\star}{\partial v_j}(\mathbf{0}, \mathbf{0})$$
:::

::: {.slide title="权重衰减与范数预算的等价性"}
[Sensitivity & Prices]{.kicker}

::: {.cols .vc}
::: {.col}
对凸的 $\ell(\mathbf{w})$，加 $\ell_2$ 惩罚与把权重约束到范数球是解路径等价的：

$$\min_{\mathbf{w}}\;\ell(\mathbf{w}) + \frac{\lambda}{2}\|\mathbf{w}\|_2^2 \;\Longleftrightarrow\; \min_{\tfrac12\|\mathbf{w}\|_2^2 \le \tfrac12 r^2}\;\ell(\mathbf{w})$$

- **同一 KKT 平稳条件：**二者共享 $\nabla\ell(\mathbf{w}) + \lambda\mathbf{w} = \mathbf{0}$。
- **双射对应：**带惩罚极小点 $\mathbf{w}_\lambda$ 解出半径 $r = \|\mathbf{w}_\lambda\|_2$ 的球问题，且球问题的乘子满足 $\lambda^\star = -\partial p^\star/\partial(\tfrac12 r^2)$。
:::

::: {.col .fig}
@fig:ch35-opt-weight-decay-norm-ball
:::
:::
:::

::: {.slide title="数值验证：惩罚 vs. 球投影"}
[Sensitivity & Prices]{.kicker}

在凸最小二乘损失 $\ell(\mathbf{w}) = \tfrac12\|\mathbf{A}\mathbf{w} - \mathbf{b}\|_2^2$（$30 \times 5$）上，我们对 $\lambda \in \{0.1, 1.0, 10.0\}$ 闭式求解带惩罚的岭问题，取 $r = \|\mathbf{w}_\lambda\|_2$，并在 $r$-球上运行 PGD：

@!constrained-weight-decay

- 范数球上的 PGD 在机器精度内（$10^{-16}$）恢复带惩罚解 $\mathbf{w}_\lambda$，由 $-\mathbf{w}^\top\nabla\ell(\mathbf{w})/r^2$ 恢复的乘子在全部六位小数上与 $\lambda$ 相符。
:::

::: {.slide title="Fenchel 凸共轭：支撑线"}
[Convex Conjugates]{.kicker}

::: {.cols .vc}
::: {.col}
**凸共轭**（或 Fenchel 共轭）$f^*(\mathbf{y})$ 用斜率为 $\mathbf{y}$ 的支撑超平面的截距编码函数 $f(\mathbf{x})$：

$$f^*(\mathbf{y}) = \sup_{\mathbf{x} \in \mathcal{D}}\big(\mathbf{y}^\top\mathbf{x} - f(\mathbf{x})\big)$$

- **总是凸且双共轭：**$f^*$ 是 $\mathbf{y}$ 的仿射函数的逐点上确界，因此总是凸的。若 $f$ 正常、闭且凸，则 $f^{**} = f$。
- **Fenchel–Young 不等式（$\forall\,\mathbf{x}, \mathbf{y}$）：**
  $$\mathbf{y}^\top\mathbf{x} \le f(\mathbf{x}) + f^*(\mathbf{y})$$
  对凸可微的 $f$，取等当且仅当 $\mathbf{y} = \nabla f(\mathbf{x})$。
:::

::: {.col .fig}
@fig:mdl-opt-conjugate-intercept
:::
:::
:::

::: {.slide title="四个必备的 Fenchel 共轭对"}
[Convex Conjugates]{.kicker}

::: {.cols .vc}
::: {.col}
- **二次型：**$\tfrac12\|\mathbf{x}\|_2^2$ 自共轭（$\tfrac12\|\mathbf{y}\|_2^2$），而 $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$（$\mathbf{A} \succ \mathbf{0}$）的共轭是 $\tfrac12\mathbf{y}^\top\mathbf{A}^{-1}\mathbf{y}$。
- **指数 $\leftrightarrow$ 熵：**$f(x) = e^x$ 的共轭为 $f^*(y) = y\log y - y$（$y > 0$，在 $x^\star = \log y$ 处取到）。
- **$\ell_1$ 惩罚 $\leftrightarrow$ $\ell_\infty$ 盒子：**$f(\mathbf{x}) = \lambda\|\mathbf{x}\|_1$ 的共轭是 $I_{\{\|\mathbf{y}\|_\infty \le \lambda\}}(\mathbf{y})$。
:::

::: {.col .fig .big}
@fig:ch35-opt-fenchel-conjugate-pairs
:::
:::
:::

::: {.slide title="线性约束问题的一行对偶"}
[Convex Conjugates]{.kicker}

对任何线性约束问题 $\min_{\mathbf{x}} f(\mathbf{x})$（约束 $\mathbf{A}\mathbf{x} \preceq \mathbf{b}$ 或 $\mathbf{A}\mathbf{x} = \mathbf{b}$），对偶函数 $q(\boldsymbol{\lambda})$ 直接化归为 Fenchel 共轭 $f^*$：

$$q(\boldsymbol{\lambda}) = \inf_{\mathbf{x}}\big[f(\mathbf{x}) + (\mathbf{A}^\top\boldsymbol{\lambda})^\top\mathbf{x}\big] - \mathbf{b}^\top\boldsymbol{\lambda} = -\sup_{\mathbf{x}}\big[(-\mathbf{A}^\top\boldsymbol{\lambda})^\top\mathbf{x} - f(\mathbf{x})\big] - \mathbf{b}^\top\boldsymbol{\lambda} = -f^*(-\mathbf{A}^\top\boldsymbol{\lambda}) - \mathbf{b}^\top\boldsymbol{\lambda}$$

- **完整例子（半平面内的最近点）：**在 $\mathbf{a}^\top\mathbf{x} \le b$ 下极小化 $f(\mathbf{x}) = \tfrac12\|\mathbf{x}\|_2^2$，其中 $\mathbf{a} = (1, 2)$（$\|\mathbf{a}\|^2 = 5$）、$b = -1$。
- **经由 $f^*(\mathbf{y}) = \tfrac12\|\mathbf{y}\|_2^2$ 的一行对偶：**
  $$q(\lambda) = -f^*(-\lambda\mathbf{a}) - b\lambda = -\tfrac12\lambda^2\|\mathbf{a}\|_2^2 - b\lambda = \lambda - \tfrac52\lambda^2 \quad (\lambda \ge 0)$$
- 令 $q'(\lambda) = 1 - 5\lambda = 0$ 得 $\lambda^\star = \tfrac15$、$d^\star = p^\star = \tfrac{1}{10}$，原始最优点 $\mathbf{x}^\star = -\lambda^\star\mathbf{a} = (-0.2, -0.4)$。
:::

::: {.slide title="Log-Sum-Exp 与负香农熵"}
[Convex Conjugates]{.kicker}

::: {.cols .vc}
::: {.col}
$\mathrm{lse}(\mathbf{x}) = \log\sum_{i=1}^n e^{x_i}$ 的 Fenchel 共轭在概率单纯形 $\Delta$ 上是负香农熵：

$$\mathrm{lse}^*(\mathbf{p}) = \sum_{i=1}^n p_i\log p_i = -H(\mathbf{p}) \quad (\mathbf{p} \in \Delta)$$

- **双共轭变分律（$\mathrm{lse}^{**} = \mathrm{lse}$）：**$\mathrm{lse}(\mathbf{x}) = \max_{\mathbf{p} \in \Delta}(\mathbf{p}^\top\mathbf{x} + H(\mathbf{p}))$，唯一在 $\mathbf{p}^\star = \mathrm{softmax}(\mathbf{x})$ 处取到。
:::

::: {.col .fig}
@fig:ch35-opt-lse-entropy-duality
:::
:::
:::

::: {.slide title="推导支持向量机（SVM）对偶"}
[Worked Duals: SVM]{.kicker}

对线性可分数据 $\{(\mathbf{x}_i, y_i)\}_{i=1}^n$（$y_i \in \{\pm 1\}$），硬间隔 SVM 通过求解凸二次规划最大化几何间隔 $2/\|\mathbf{w}\|_2$：

$$\min_{\mathbf{w}, b}\;\tfrac12\|\mathbf{w}\|_2^2 \quad \text{subject to} \quad g_i(\mathbf{w}, b) = 1 - y_i(\mathbf{w}^\top\mathbf{x}_i + b) \le 0, \quad i = 1, \ldots, n$$

- **构造并极小化拉格朗日函数（$\alpha_i \ge 0$）：**
  $$\mathcal{L}(\mathbf{w}, b, \boldsymbol{\alpha}) = \tfrac12\|\mathbf{w}\|_2^2 + \sum_{i=1}^n \alpha_i\big(1 - y_i(\mathbf{w}^\top\mathbf{x}_i + b)\big)$$
  1. **对 $b$ 极小化：**$\partial_b\mathcal{L} = -\sum_{i=1}^n \alpha_i y_i = 0$（否则 $\inf_b \mathcal{L} = -\infty$）。
  2. **对 $\mathbf{w}$ 极小化：**$\nabla_{\mathbf{w}}\mathcal{L} = \mathbf{w} - \sum_{i=1}^n \alpha_i y_i \mathbf{x}_i = \mathbf{0} \implies \mathbf{w}^\star = \sum_{i=1}^n \alpha_i^\star y_i \mathbf{x}_i$。
:::

::: {.slide title="支持向量与核技巧"}
[Worked Duals: SVM]{.kicker}

::: {.cols .vc}
::: {.col}
把 $\mathbf{w}^\star = \sum_i \alpha_i^\star y_i \mathbf{x}_i$ 与 $\sum_i \alpha_i y_i = 0$ 代入 $\mathcal{L}$ 得 **SVM 对偶**：

$$\max_{\boldsymbol{\alpha} \succeq \mathbf{0},\, \sum \alpha_i y_i = 0}\;\sum_{i=1}^n \alpha_i - \frac12\sum_{i,j=1}^n \alpha_i \alpha_j\,y_i y_j\,(\mathbf{x}_i^\top\mathbf{x}_j)$$

- **支持向量稀疏性：**由互补松弛，$\alpha_i^\star > 0$ 只出现在间隔 $y_i(\mathbf{w}^{\star\top}\mathbf{x}_i + b^\star) = 1$ 上的活跃点。
- **核技巧：**训练与预测只通过内积 $\mathbf{x}_i^\top\mathbf{x}_j \mapsto k(\mathbf{x}_i, \mathbf{x}_j)$ 依赖 $\mathbf{x}_i$。
:::

::: {.col .fig}
@fig:ch35-opt-svm-margin-support
:::
:::
:::

::: {.slide title="用投影梯度上升求解 SVM 对偶"}
[Worked Duals: SVM]{.kicker}

把偏置 $b$ 折入 $\tilde{\mathbf{w}} = (\mathbf{w}, b)$（$\tilde{\mathbf{x}}_i = (\mathbf{x}_i, 1)$）后，对偶变为非负卦限上的 $\max_{\boldsymbol{\alpha} \succeq \mathbf{0}}\big(\mathbf{1}^\top\boldsymbol{\alpha} - \tfrac12\boldsymbol{\alpha}^\top\mathbf{Q}\boldsymbol{\alpha}\big)$，用投影梯度上升求解：

@!constrained-svm-dual

- 全部 $4$ 个正乘子都落在间隔 $1.0000$ 处，$p^\star = d^\star = 41/98 \approx 0.418367$，间隙 $10^{-16}$。
:::

::: {.slide title="跨信道的注水功率分配"}
[Worked Duals: Water-Filling]{.kicker}

::: {.cols .vc}
::: {.col}
把总功率 $P > 0$ 分配到 $n$ 条噪声底面为 $N_i > 0$ 的信道，以最大化总香农容量：

$$\max_{\mathbf{P} \succeq \mathbf{0},\; \sum_{i=1}^n P_i = P}\;\; U(\mathbf{P}) = \sum_{i=1}^n \log\!\left(1 + \frac{P_i}{N_i}\right)$$

- **KKT 平稳条件：**对 $\sum_i P_i = P$ 乘子 $\nu$、对 $-P_i \le 0$ 乘子 $\lambda_i \ge 0$（$\lambda_i P_i = 0$），平稳性要求 $\frac{1}{N_i + P_i} = \nu - \lambda_i$。
- **统一水位 $\theta = 1/\nu^\star$：**活跃信道填到 $\theta$（$P_i^\star = \max(\theta - N_i,\, 0)$），其中 $\theta$ 由下式确定：
  $$\sum_{i=1}^n \max(\theta - N_i,\, 0) = P$$
:::

::: {.col .fig}
@fig:mdl-opt-water-filling
:::
:::
:::

::: {.slide title="验证注水及其影子价格"}
[Worked Duals: Water-Filling]{.kicker}

取噪声底面 $\mathbf{N} = (0.1, 0.4, 0.8, 1.6, 2.5)$、总预算 $P = 3.0$，二分法求出水位 $\theta$，并验证拉格朗日乘子 $\nu^\star = 1/\theta$ 等于边际容量 $\mathrm{d}U^\star / \mathrm{d}P$：

@!constrained-water-filling

- 三条最安静的信道填到 $N_i + P_i^\star = \theta = 1.433333$，两条嘈杂信道（$N_i > \theta$）保持干燥（$P_4^\star = P_5^\star = 0$），且 $\nu^\star = 1/\theta = 0.697674$ 在六位小数上与 $\mathrm{d}U^\star/\mathrm{d}P$ 相符。
:::

::: {.slide title="当强对偶性失效：显式对偶间隙"}
[Nonconvex Duality]{.kicker}

为看清强对偶性为何需要凸性，在 $\mathcal{D} = [0, 1]$ 上、约束 $g(x) = x - \tfrac12 \le 0$ 下极小化*凹*目标 $f(x) = -x^2$（$p^\star = f(\tfrac12) = -\tfrac14$）：

$$q(\lambda) = \min_{x \in [0, 1]}\big(-x^2 + \lambda(x - \tfrac12)\big) = \min\!\left(-\frac{\lambda}{2},\; \frac{\lambda}{2} - 1\right) \implies d^\star = q(1) = -\frac12 < -\frac14 = p^\star$$

@!constrained-duality-gap

- 尽管 $x = 1/4$ 严格可行（$g(1/4) = -1/4 < 0$），非凸性仍留下严格对偶间隙 $p^\star - d^\star = 1/4$。
:::

::: {.slide title="概念自检：对偶界、价格与水位"}
[Concept Check]{.kicker}

检验你对对偶证书、影子价格与注水的理解：

1. 在圆盘裁剪问题（$p^\star = 8$）中，求解器停在一个 $f(\mathbf{x}) = 8.01$ 的可行点。不求出 $\lambda^\star = 4$，未优化的乘子 $\lambda = 3$（$q(3) = 7.875$）能认证怎样的次优界？
2. 把 $(3, 4)$ 裁剪到单位圆盘（$\tfrac12(\|\mathbf{x}\|^2 - 1) \le 0$）有 $p^\star(0) = 8$ 与最优乘子 $\lambda^\star = 4$。若把约束放松 $u = \tfrac12$（把圆盘扩大到半径 $r = \sqrt{2}$），影子价格保证 $p^\star(\tfrac12)$ 的什么下界？它与真实的 $p^\star(\tfrac12)$ 相比如何？
3. 在噪声底面 $(0.1, 0.4, 0.8, 1.6, 2.5)$ 的注水问题中，我们如何手工算出 $P = 3$ 时的精确水位 $\theta = 1.433333$？

::: {.d2l-note .fragment .fade-up}
**答案：** **(1)** 弱对偶性保证 $p^\star \ge q(3) = 7.875$，立刻认证 $f(\mathbf{x}) - p^\star \le 8.01 - 7.875 = \mathbf{0.135}$。**(2)** 全局敏感性界保证 $p^\star(\tfrac12) \ge p^\star(0) - \lambda^\star u = 8 - 4(\tfrac12) = \mathbf{6.00}$。确切的新最优值为 $\tfrac12(5 - \sqrt{2})^2 \approx \mathbf{6.43} > 6.00$。**(3)** 猜测 $3$ 条最安静的信道活跃，$\sum_{i=1}^3(\theta - N_i) = 3\theta - (0.1 + 0.4 + 0.8) = 3 \implies 3\theta = 4.3 \implies \theta = \mathbf{4.3/3 \approx 1.4333}$，与 $0.8 < 1.4333 < 1.6$ 相容。
:::
:::

::: {.slide title="总结：拉格朗日对偶与共轭"}
[Key Takeaways]{.kicker}

| 概念 / 定理 | 数学表述 | 所需假设 | 实际意义 |
| :--- | :--- | :--- | :--- |
| **拉格朗日对偶 $q(\boldsymbol{\lambda}, \boldsymbol{\nu})$** | $\inf_{\mathbf{x} \in \mathcal{D}}\big(f(\mathbf{x}) + \sum_i \lambda_i g_i(\mathbf{x}) + \sum_j \nu_j h_j(\mathbf{x})\big)$ | 无 | 即使原问题非凸，也对 $(\boldsymbol{\lambda}, \boldsymbol{\nu})$ 总是凹的 |
| **弱对偶性** | $d^\star = \sup_{\boldsymbol{\lambda} \succeq \mathbf{0}, \boldsymbol{\nu}} q(\boldsymbol{\lambda}, \boldsymbol{\nu}) \le p^\star$ | 无 | 任何对偶可行的 $(\boldsymbol{\lambda}, \boldsymbol{\nu})$ 都认证 $p^\star$ 的一个下界 |
| **强对偶性（Slater）** | $d^\star = p^\star$ 且 $\mathcal{L}$ 有鞍点 | 原问题凸 + 严格内点 $\bar{\mathbf{x}}$ | 对偶间隙为零；KKT 条件既必要又充分 |
| **影子价格** | $p^\star(\mathbf{u}, \mathbf{v}) \ge p^\star(\mathbf{0}, \mathbf{0}) - \boldsymbol{\lambda}^{\star\top}\mathbf{u} - \boldsymbol{\nu}^{\star\top}\mathbf{v}$ | 强对偶性（$d^\star = p^\star$） | $\lambda_i^\star = -\partial p^\star/\partial u_i$；把权重衰减等同于范数预算 |
| **Fenchel 共轭 $f^*(\mathbf{y})$** | $\sup_{\mathbf{x}}(\mathbf{y}^\top\mathbf{x} - f(\mathbf{x}))$；$\mathbf{y}^\top\mathbf{x} \le f(\mathbf{x}) + f^*(\mathbf{y})$ | 正常、闭、凸时 $f^{**} = f$ | 线性约束对偶为 $-f^*(-\mathbf{A}^\top\boldsymbol{\lambda}) - \mathbf{b}^\top\boldsymbol{\lambda}$；$\mathrm{lse}^* = -H$ |
:::
