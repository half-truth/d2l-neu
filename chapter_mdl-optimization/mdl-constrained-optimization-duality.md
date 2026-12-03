# 约束优化
:label:`sec_mdl-constrained-optimization-duality`

到目前为止，我们优化的每一个参数都可以自由取任何实数值，因此求最小值意味着寻找梯度消失的点。深度学习中的许多量却没有这种自由。注意力权重必须非负且之和为一，梯度裁剪把更新的范数限制在阈值之内，范数预算约束权重向量的大小，而支持向量机要求每个训练间隔至少为一。当变量必须停留在可行集内部时，梯度在最优处很少消失，前面各节的零梯度检验随之失效。在约束之下我们如何识别最优点，又如何把它计算出来？

梯度裁剪提供了最简单的具体例子。假设我们想把向量 $\mathbf{y} = (3, 4)$ 裁剪到范数至多为 $1$。把它缩放到单位长度得到 $(0.6, 0.8)$，这是单位圆盘上离 $\mathbf{y}$ 最近的点。换句话说，$(0.6, 0.8)$ 在圆盘 $\|\mathbf{x}\| \le 1$ 上最小化平方距离 $f(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{y}\|^2$，达到最优值 $f = 8$。然而那里的梯度是 $(-2.4, -3.2)$，远不为零。$(0.6, 0.8)$ 之所以最优，是因为任何*允许*的方向都无法降低 $f$：每一个保持 $\|\mathbf{x}\| \le 1$ 的移动，在一阶上要么增大 $f$ 要么使其不变。要处理这类问题，我们既需要零梯度条件的替代品，也需要普通梯度下降的替代品——后者单靠自己就会一步踏出可行集。

“梯度为零”的替代方案为每个约束引入一个标量，称为它的*乘子*（multiplier），用以度量最优点对该约束的挤压强度。在 $(0.6, 0.8)$ 处，边界沿外法向以强度 $4$ 反推，使得
$(-2.4, -3.2) + 4\,(0.6, 0.8) = \mathbf{0}$。乘子为我们带来一阶最优性条件：等式约束的拉格朗日条件，以及不等式约束的 Karush--Kuhn--Tucker（KKT）条件。与此同时，把 $(3, 4)$ 映到 $(0.6, 0.8)$ 的这一投影暗示了一条直接的算法：先走一步普通的梯度步，再投影回最近的可行点。而当硬边界被一个带拐折的惩罚所替代时——比如 lasso 施加在每个权重上的绝对值惩罚——这个投影就推广为*邻近步*（proximal step），它能把小的权重驱动到精确的零。纵观全节，正是凸性
(:numref:`sec_mdl-convexity`)把这些条件变成全局最优性的保证，并确保我们的算法收敛。

三个想法贯穿本节：KKT 条件及其对凸问题的充分性，刻画投影的钝角不等式，以及软阈值。

```{.python .input #constrained-imports}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #constrained-imports}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #constrained-imports}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #constrained-imports}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 等式约束与拉格朗日乘子
:label:`subsec_mdl-lagrange-multipliers`

### 相切与拉格朗日条件

等式约束比不等式简单，所以我们从把裁剪例子中的实心圆盘换成它的边界开始：在单位圆上最小化
$f(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{y}\|^2$，其中
$\mathbf{y} = (3, 4)$，单位圆写作
$h(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|^2 - 1) = 0$。更一般地，我们想在单个等式约束下最小化可微目标 $f : \mathbb{R}^n \to \mathbb{R}$，即

$$
\min_{\mathbf{x}}\; f(\mathbf{x}) \quad \textrm{subject to} \quad h(\mathbf{x}) = 0.
$$

由于可行集是一个曲面（在二维中是一条曲线）而非全维区域，每个可行移动都必须留在该曲面之上。

:numref:`fig_mdl-opt-lagrange-tangency` 展示了最优点的几何特征。假设我们站在一个可行点处，$f$ 的某个水平集在那里*横穿*圆周。于是 $\nabla f$ 沿圆周方向有一个非零分量，因此沿圆周朝该分量相反的方向滑动就能在不离开可行集的情况下降低 $f$。这样的点不可能最优。最优点只能出现在水平集与圆周*相切*之处，此时沿圆周的每个移动在一阶上都不改变 $f$。由于相切的曲线共享平行的法向量，在最优点处 $\nabla f$ 必是 $\nabla h$ 的标量倍。

![在单位圆 $h(\mathbf{x})=0$ 上最小化 $f=\tfrac12\|\mathbf{x}-\mathbf{y}\|^2$，其中 $\mathbf{y}=(3,4)$。在水平集横穿圆周之处，$\nabla f$ 有沿约束方向的分量，从而给出可行的下降方向。在 $\mathbf{x}^\star=(0.6,0.8)$ 处，水平集与圆周相切，且 $\nabla f=-4\,\nabla h$。对径点 $(-0.6,-0.8)$ 也满足相切条件，此时 $\nu=-6$，它是最优点对面的最大值点。](../img/mdl-opt-lagrange-tangency.svg)
:label:`fig_mdl-opt-lagrange-tangency`

**命题（拉格朗日条件）。** *设 $\mathbf{x}^\star$ 是 $f$ 在 $\{\mathbf{x} : h(\mathbf{x}) = 0\}$ 上的局部极小值。假设 $f$ 在 $\mathbf{x}^\star$ 处可微，$h$ 在 $\mathbf{x}^\star$ 附近连续可微，且 $\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$。那么存在唯一的标量 $\nu^\star$，即**拉格朗日乘子**，使得*

$$
\nabla f(\mathbf{x}^\star) + \nu^\star\,\nabla h(\mathbf{x}^\star) = \mathbf{0}.
$$
:eqlabel:`eq_mdl-opt-lagrange-condition`

换言之，目标的梯度被约束法向量的一个倍数所平衡。这与
:numref:`subsec_mdl-lagrange` 中证明的拉格朗日条件相同，只是在那里约束写作 $g(\mathbf{x}) = c$，条件写作 $\nabla f = \mu\,\nabla g$。取
$h = g - c$、$\nu = -\mu$ 即可调和两种形式；我们这里用加号，是因为它与下文引入的拉格朗日函数的符号一致。

核验 :numref:`fig_mdl-opt-lagrange-tangency` 中的切点 $(0.6, 0.8)$：我们有 $\nabla f = \mathbf{x} - \mathbf{y} = (-2.4, -3.2)$ 与
$\nabla h = \mathbf{x} = (0.6, 0.8)$。这两个向量确实平行，$\nabla f = -4\,\nabla h$，从而给出 $\nu^\star = 4$。

假设 $\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$ 是我们遇到的第一个**约束资格**（constraint qualification）的例子，它至关重要，而非无谓的技术细节。考虑在约束
$h(\mathbf{x}) = x_1^2 + x_2^2 = 0$ 下最小化 $f(\mathbf{x}) = x_1$。可行集只含单点 $\mathbf{0}$，它自动就是最小值点。然而
$\nabla f(\mathbf{0}) = (1, 0)$ 而 $\nabla h(\mathbf{0}) = \mathbf{0}$，于是任何乘子 $\nu^\star$ 都无法满足
:eqref:`eq_mdl-opt-lagrange-condition`。因为可行集已坍缩为没有切向方向的单个点，相切论证无从着力。

### 拉格朗日函数

注意我们有两个未知数 $\mathbf{x}$ 和 $\nu$，以及两个要求：梯度平行与可行性。这两个要求可以被一并打包成单个函数 $(\mathbf{x}, \nu)$ 的驻点性，这个函数称为**拉格朗日函数**（Lagrangian），它把加权了乘子的约束加到目标上：

$$
\mathcal{L}(\mathbf{x}, \nu) = f(\mathbf{x}) + \nu\, h(\mathbf{x}).
$$
:eqlabel:`eq_mdl-opt-lagrangian-eq`

Setting all partial derivatives of $\mathcal{L}$ to zero yields

$$
\nabla_{\mathbf{x}} \mathcal{L} = \nabla f + \nu\, \nabla h = \mathbf{0}
\qquad\textrm{and}\qquad
\frac{\partial \mathcal{L}}{\partial \nu} = h(\mathbf{x}) = 0,
$$

便一并恢复了 :eqref:`eq_mdl-opt-lagrange-condition` 与等式约束本身。这样一来，$\mathbf{x}$ 上的约束优化问题就变成了 $(\mathbf{x}, \nu)$ 上的无约束驻点问题。

让我们用拉格朗日函数求解单位圆问题。关于 $\mathbf{x}$ 的驻点性给出
$\nabla_{\mathbf{x}}\mathcal{L} = (\mathbf{x} - \mathbf{y}) + \nu\mathbf{x} = \mathbf{0}$，
因此 $\mathbf{x} = \mathbf{y}/(1 + \nu)$ 必须位于过原点与 $\mathbf{y}$ 的直线上。再施加可行性 $\|\mathbf{x}\| = 1$，就要求
$|1 + \nu| = \|\mathbf{y}\| = 5$，从而得到两个解：

* $\nu = 4$：$\mathbf{x} = (0.6, 0.8)$，距 $\mathbf{y}$ 的距离为 $4$，$f = 8$；
* $\nu = -6$：$\mathbf{x} = (-0.6, -0.8)$，距 $\mathbf{y}$ 的距离为 $6$，$f = 18$。

第二个解是圆周上离 $\mathbf{y}$ *最远*的点。这凸显了一个重要告诫：拉格朗日条件是必要的而非充分的，因为它在 $f$ 沿曲面的每个驻点处都成立，包括极大值点与鞍点。在这里，乘子的符号区分了极小值与极大值。下一节转向不等式约束时，KKT 条件将把这个符号变成一条一般的规则。

当有多个等式约束 $h_j(\mathbf{x}) = 0$（$j = 1, \ldots, p$）时，每个约束拥有自己的乘子，拉格朗日函数变为 $\mathcal{L} = f + \sum_j \nu_j h_j$。只要约束梯度 $\nabla h_j(\mathbf{x}^\star)$ 线性无关，同样的推理表明 $\nabla f(\mathbf{x}^\star)$ 落在约束法向量的*张成空间*之中——也就是说，目标梯度被约束梯度的线性组合所平衡。

### 超平面上的最近点
:label:`subsec_mdl-closest-point`

带线性约束的最简约束问题要求超平面上离原点最近的点：在约束
$h(\mathbf{x}) = \mathbf{a}^\top\mathbf{x} - b = 0$ 下最小化
$f(\mathbf{x}) = \tfrac12\|\mathbf{x}\|^2$。令
$\mathcal{L} = \tfrac12\|\mathbf{x}\|^2 + \nu(\mathbf{a}^\top\mathbf{x} - b)$
的梯度为零，给出 $\mathbf{x} + \nu\mathbf{a} = \mathbf{0}$，因此最近点必位于法向量 $\mathbf{a}$ 的方向上。把
$\mathbf{x} = -\nu\mathbf{a}$ 代入约束得到
$-\nu\|\mathbf{a}\|^2 = b$，从而定出 $\nu^\star = -b/\|\mathbf{a}\|^2$。解与最优值因此为

$$
\mathbf{x}^\star = \frac{b}{\|\mathbf{a}\|^2}\,\mathbf{a},
\qquad
p^\star = \frac{b^2}{2\,\|\mathbf{a}\|^2}.
$$

几何上，最近点位于沿单位法向 $\mathbf{a}/\|\mathbf{a}\|$ 方向、距离为 $b/\|\mathbf{a}\|$ 处，与
:numref:`sec_mdl-geometry-linear-algebraic-ops` 的投影公式一致。

取 $\mathbf{a} = (3, 4)$、$b = 5$，我们再一次落在 $(0.6, 0.8)$，这次是
$\nu^\star = -0.2$、$p^\star = \tfrac12$：直线
$3x_1 + 4x_2 = 5$ 恰与单位圆相切于 $(0.6, 0.8)$。注意，乘子不只是代数上的帮手。若把 $b$ 从 $5$ 微调到
$5.1$，把直线稍稍推离原点，最优值就升高约 $0.02 = -\nu^\star \cdot 0.1$。正如
:numref:`subsec_mdl-shadow-prices` 将以完全一般的方式证明的那样，这正是乘子始终度量的东西：最优值对其约束移动的敏感度。

## 不等式约束与 KKT 条件
:label:`subsec_mdl-kkt-conditions`

### 有效约束与无效约束

机器学习中的大多数约束都是单边的：范数至多为 $r$，概率至少为 $0$，资源预算不得超支。我们把不等式约束写成标准形式

$$
\min_{\mathbf{x}}\; f(\mathbf{x}) \quad \textrm{subject to} \quad g_i(\mathbf{x}) \le 0,\; i = 1, \ldots, m,
$$

于是每个 $g_i$ 在其区域内部严格为负，在边界上为零。在解 $\mathbf{x}^\star$ 处，每个不等式落入两种情形之一。若 $g_i(\mathbf{x}^\star) < 0$，约束是**无效的**（inactive）：解严格位于区域内部，因此局部上该约束不起作用。若 $g_i(\mathbf{x}^\star) = 0$，约束是**有效的**（active）：解正落在边界上，不等式在这里如同等式般起作用。

梯度裁剪干净地展示了这两种情形。假设我们通过在约束
$g(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|^2 - r^2) \le 0$ 下最小化
$f(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{y}\|^2$，把向量 $\mathbf{y}$ 投影到半径 $r$ 的欧氏球上。引入乘子 $\lambda$，$f + \lambda g$ 的驻点性给出
$(\mathbf{x} - \mathbf{y}) + \lambda\mathbf{x} = \mathbf{0}$，因此
$\mathbf{x} = \mathbf{y}/(1 + \lambda)$ 总是 $\mathbf{y}$ 的径向缩放。适用哪种情形取决于 $\|\mathbf{y}\|$：

* 若 $\|\mathbf{y}\| \le r$，则 $\mathbf{y}$ 已可行，直接最小化 $f$。约束无效，$\lambda^\star = 0$，且
  $\mathbf{x}^\star = \mathbf{y}$；例如 $\mathbf{y} = (0.3, 0.4)$、$r = 1$ 时原样不动。
* 若 $\|\mathbf{y}\| > r$，任何内点都不可能最优，因为内点的极小值必是 $f$ 的无约束极小值，而唯一的无约束极小值正是不可行的点 $\mathbf{y}$。因此约束必有效，且 $\|\mathbf{x}^\star\| = r$ 迫使
  $\lambda^\star = \|\mathbf{y}\|/r - 1 > 0$。取 $\mathbf{y} = (3, 4)$、
  $r = 1$，得 $\lambda^\star = 4$、$\mathbf{x}^\star = (0.6, 0.8)$、
  $p^\star = \tfrac12 \cdot 4^2 = 8$。

两种情形合并为单一公式，

$$
\mathbf{x}^\star = \frac{\mathbf{y}}{\max\left(1,\; \|\mathbf{y}\|/r\right)},
$$

它让短向量保持原样，把长向量缩放到范数 $r$。作用于梯度向量时，这就是*梯度裁剪*
:cite:`Pascanu.Mikolov.Bengio.2013`。在代码中，情形分裂变成了一个 `max`，并且我们可以直接验证：在被裁剪的点处，$f$ 的梯度被 $\lambda^\star$ 乘以约束梯度
$\nabla g(\mathbf{x}) = \mathbf{x}$ 所抵消。

```{.python .input #mdl-constrained-optimization-duality-active-and-inactive-constraints}
y, r = np.array([3.0, 4.0]), 1.0
lam = max(np.linalg.norm(y) / r - 1, 0.0)    # multiplier: 0 if y is inside the ball
x = y / (1 + lam)                            # x* = y / max(1, |y|/r)
print('x* =', x, ' lambda* =', lam, ' f(x*) =', 0.5 * ((x - y)**2).sum())
print('grad f(x*) =', x - y, ' lambda* grad g(x*) =', lam * x,
      ' sum =', (x - y) + lam * x)
```

即便 $\nabla f$ 远不为零，驻点性仍成立：目标梯度 $(-2.4, -3.2)$ 与边界的推力 $(2.4, 3.2)$ 之和为零，乘子 $\lambda^\star = 4$ 给出两者长度之比。

注意乘子符号的几何含义。由于 $g(\mathbf{x})$ 在我们离开球时增大，其梯度 $\nabla g = \mathbf{x}$ 指向外部。写成 $-\nabla f = \lambda\nabla g$ 且
$\lambda > 0$ 的驻点性说明：下坡方向 $-\nabla f$ 向外拉，而边界墙向内推。若 $-\nabla f$ 指向内部，我们就可以踏进球的内部去降低 $f$，该点便不可能最优。因此负的乘子被排除在外：$\lambda = -6$ 会选出圆上的远点 $(-0.6, -0.8)$，那是在圆盘上的最大值而非最小值。与等式约束不同，不等式之墙只朝一个方向推。

### Karush--Kuhn--Tucker 条件

把不等式约束与等式约束合并，就得到一般的优化问题

$$
\min_{\mathbf{x}}\; f(\mathbf{x}) \quad \textrm{subject to} \quad
g_i(\mathbf{x}) \le 0,\; i = 1, \ldots, m, \qquad h_j(\mathbf{x}) = 0,\; j = 1, \ldots, p.
$$
:eqlabel:`eq_mdl-opt-standard-problem`

它的**拉格朗日函数**为每个约束指派一个乘子，并要求不等式乘子非负：

$$
\mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu})
= f(\mathbf{x}) + \sum_{i=1}^m \lambda_i\, g_i(\mathbf{x}) + \sum_{j=1}^p \nu_j\, h_j(\mathbf{x}),
\qquad \lambda_i \ge 0.
$$
:eqlabel:`eq_mdl-opt-lagrangian`

在任何约束资格成立的局部极小值 $\mathbf{x}^\star$ 处（下一小节会说明具体是哪些约束资格），存在满足如下四条 **Karush--Kuhn--Tucker（KKT）条件**
:cite:`Karush.1939,Kuhn.Tucker.1951` 的乘子：

$$
\begin{aligned}
&\textrm{stationarity:}
&& \nabla f(\mathbf{x}^\star) + \textstyle\sum_i \lambda_i^\star \nabla g_i(\mathbf{x}^\star) + \sum_j \nu_j^\star \nabla h_j(\mathbf{x}^\star) = \mathbf{0}, \\
&\textrm{primal feasibility:}
&& g_i(\mathbf{x}^\star) \le 0, \qquad h_j(\mathbf{x}^\star) = 0, \\
&\textrm{dual feasibility:}
&& \lambda_i^\star \ge 0, \\
&\textrm{complementary slackness:}
&& \lambda_i^\star\, g_i(\mathbf{x}^\star) = 0 \quad \textrm{for every } i.
\end{aligned}
$$
:eqlabel:`eq_mdl-opt-kkt`

前三个条件已在我们此前的例子里见过：梯度的平衡、约束本身的满足，以及对不等式乘子的单边符号限制。第四条，**互补松弛**（complementary slackness），断言对每个 $i$，$\lambda_i^\star$ 与
$g_i(\mathbf{x}^\star)$ 之中至少有一个必须为零。因此，每个无效约束
（$g_i(\mathbf{x}^\star) < 0$）自动得到 $\lambda_i^\star = 0$，并从驻点性方程中消失。请记住一个微妙的不对称：正的乘子保证约束有效，但有效的约束仍可能 $\lambda_i^\star = 0$，如果它恰好接触 $\mathbf{x}^\star$ 却不施加任何力。在球投影的例子里，互补松弛恰好编码了我们手工进行过的情形分裂；而在 $(0.6, 0.8)$ 处，$\lambda^\star g(\mathbf{x}^\star) = 4 \cdot 0 = 0$。

:numref:`fig_mdl-opt-kkt-active-set` 一并展示了驻点性与对偶可行性的几何。在最优点处，下降方向 $-\nabla f$ 必是有效约束外法向量的非负线性组合。等价地说，$-\nabla f$ 落在这些外法向量张成的锥（*法锥*）之内，而无效约束不贡献任何东西。

![两条不等式约束所定义的可行域上的 KKT 条件几何。在 (a) 中，一个约束在 $\mathbf{x}^\star$ 处有效而另一个无效：$-\nabla f$ 与有效约束的外法向对齐，$\lambda_1 > 0$，而 $\lambda_2 = 0$。在 (b) 中，两个约束在一个角点处同时有效，因此 $-\nabla f$ 必落在由两个外法向量张成的阴影法锥内。橙色弧线画出 $f$ 围绕其无约束极小值点（+）的水平集。](../img/mdl-opt-kkt-active-set.svg)
:label:`fig_mdl-opt-kkt-active-set`

与拉格朗日条件一样，KKT 条件是一阶条件，本身并不充分。考虑在 $[-1, 1]$ 上最小化 $f(x) = -x^2$，约束写作 $x - 1 \le 0$ 与 $-1 - x \le 0$。在 $x = 0$ 处梯度为零，两个约束都无效，把两个乘子都取为零便满足全部四条 KKT 条件——然而 $x = 0$ 却是*最大值点*。真正的极小值点 $x = \pm 1$ 也是 KKT 点，各自在其有效边界约束上带有乘子 $2$。

### 约束资格与充分性
:label:`subsec_mdl-constraint-qualifications`

这留下了两个互补的问题。第一，局部极小值什么时候*必然*满足 KKT 条件？第二，KKT 点什么时候*必然*是极小值？

对于第一个问题，答案与等式情形平行：只要某个约束资格成立，极小值就必须满足 KKT 条件。最常见的一般性条件是*线性无关约束资格*（LICQ）。设 $\mathbf{x}^\star$ 是
:eqref:`eq_mdl-opt-standard-problem` 的局部极小值，$f$、$g_i$、$h_j$ 连续可微。如果所有有效不等式约束的梯度连同所有等式约束的梯度，
$\{\nabla g_i(\mathbf{x}^\star) : g_i(\mathbf{x}^\star) = 0\} \cup \{\nabla h_j(\mathbf{x}^\star) : j = 1, \ldots, p\}$，
线性无关，那么满足 :eqref:`eq_mdl-opt-kkt` 的乘子必然存在
（:citet:`Nocedal.Wright.2006`, chapter 12）。LICQ 直接推广了 $\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$，而
Exercise :exref:`ex_mdl-constrained-degenerate-constraints` 展示了它失效时会出什么问题。

对于凸问题，存在一个简单得多的检验：只需找到一个可行点，而不必在未知的解处检查梯度。当 $f$ 与每个 $g_i$ 都是凸函数、每个 $h_j$ 都是仿射函数时，称问题 :eqref:`eq_mdl-opt-standard-problem` 为*凸*问题。凸问题满足 **Slater 条件** :cite:`Slater.1950`，若存在一点
$\bar{\mathbf{x}}$ 使得

$$
\begin{aligned}
g_i(\bar{\mathbf{x}}) &< 0 \quad\textrm{for every } g_i \textrm{ that is not affine}, \\
g_i(\bar{\mathbf{x}}) &\le 0 \quad\textrm{for every affine } g_i, \\
h_j(\bar{\mathbf{x}}) &= 0 \quad\textrm{for every } j.
\end{aligned}
$$
:eqlabel:`eq_mdl-opt-slater`

简言之，$\bar{\mathbf{x}}$ 必须可行，并且严格落在每一条弯曲的不等式约束内部；若所有约束都是仿射的，那么仅仅可行就已满足 Slater 条件。（当 $f$ 或某个 $g_i$ 只定义在 $\mathbb{R}^n$ 的一个子集上时——本节不会出现这种情形——$\bar{\mathbf{x}}$ 还必须落在该定义域的相对内部。）对欧氏球而言，$\bar{\mathbf{x}} = \mathbf{0}$ 立即可用，因为
$g(\mathbf{0}) = -r^2/2 < 0$。只要 Slater 条件对具有可微 $f$ 与 $g_i$ 的凸问题成立，每个极小值点都是 KKT 点
:cite:`Boyd.Vandenberghe.2004`。更深层的原因是强对偶性，:numref:`subsec_mdl-strong-duality` 将从同一个条件把它推导出来。

凸性还解决了第二个问题，给出了本节最有用的结论。

**命题（凸性下 KKT 的充分性）。** *在问题
:eqref:`eq_mdl-opt-standard-problem` 中，设 $f$ 与每个 $g_i$ 凸且可微，每个 $h_j$ 为仿射。若
$(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$
满足 KKT 条件 :eqref:`eq_mdl-opt-kkt`，则 $\mathbf{x}^\star$ 是全局极小值点。*

**证明。** 令
$\varphi(\mathbf{x}) = \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$。
由于 $\lambda_i^\star \ge 0$，$\varphi$ 是凸函数的非负组合再加上仿射项，故 $\varphi$ 凸。驻点性说
$\nabla\varphi(\mathbf{x}^\star) = \mathbf{0}$，这意味着 $\mathbf{x}^\star$
是 $\varphi$ 在整个 $\mathbb{R}^n$ 上的*全局*极小值点。现在任取可行的 $\mathbf{x}$。由于 $\lambda_i^\star \ge 0$、$g_i(\mathbf{x}) \le 0$、$h_j(\mathbf{x}) = 0$，我们有

$$
f(\mathbf{x}) \;\ge\; f(\mathbf{x}) + \sum_i \lambda_i^\star g_i(\mathbf{x}) + \sum_j \nu_j^\star h_j(\mathbf{x})
= \varphi(\mathbf{x}) \;\ge\; \varphi(\mathbf{x}^\star)
= f(\mathbf{x}^\star),
$$

其中最后的等号来自互补松弛
（$\sum_i \lambda_i^\star g_i(\mathbf{x}^\star) = 0$）与原始可行性
（$h_j(\mathbf{x}^\star) = 0$）。$\blacksquare$

留意藏在这段简短证明里的一个更广的原则。对任意固定的乘子（$\boldsymbol{\lambda} \ge 0$），第一个不等式对每个可行的 $\mathbf{x}$ 都成立，因此在 $\mathbf{x}$ 上最小化拉格朗日函数总给出约束最优值的下界；而在 KKT 乘子处，该下界是紧的。:numref:`sec_mdl-lagrangian-duality` 正是从这一观察出发建立起整个对偶理论。于是对凸问题，KKT 条件总是充分的——而在 Slater 条件下它们还是必要的，从而完全刻画了全局极小值。

## 投影与投影梯度下降
:label:`subsec_mdl-projected-gd`

KKT 条件告诉我们如何*识别*最优点，对简单的约束还能让我们手工把解求出来。为了更一般地*计算*解，我们把梯度下降与最近可行点运算配对：先走一步标准的梯度步，一旦它离开可行集，就立刻投影回去。

### 向凸集投影

对非空闭凸集 $C \subseteq \mathbb{R}^n$，点 $\mathbf{y}$ 到 $C$ 的**投影**是 $C$ 中离 $\mathbf{y}$ 最近的唯一点，

$$
\Pi_C(\mathbf{y}) = \mathop{\mathrm{argmin}}_{\mathbf{x} \in C}\; \tfrac12 \|\mathbf{x} - \mathbf{y}\|^2.
$$

为什么唯一的最小值点总是存在？因为我们可以在不排除最优值点的前提下，把 $C$ 与以 $\mathbf{y}$ 为中心的一个大闭球相交；该交集既闭又有界（因而紧），于是连续的目标函数在其上取得最小值。平方距离的严格凸性继而排除了并列，使 $\Pi_C$ 成为良定义的映射。

我们已经闭式计算过两个投影：到超平面的投影（最近点问题）与到球的投影（裁剪公式）。到半空间 $\{\mathbf{x} : \mathbf{a}^\top\mathbf{x} \ge b\}$ 的投影可立即由超平面公式得到。若 $\mathbf{y}$ 已满足不等式，就原样保留；若违反，就沿 $\mathbf{a}$ 直线移动到边界超平面上：

$$
\Pi(\mathbf{y}) = \mathbf{y} + \frac{\max(0,\; b - \mathbf{a}^\top\mathbf{y})}{\|\mathbf{a}\|^2}\,\mathbf{a}.
$$

到闭凸集的投影服从一个极为干净的几何刻画。设 $\hat{\mathbf{x}} = \Pi_C(\mathbf{y})$ 是 $\tfrac12\|\mathbf{x} - \mathbf{y}\|^2$ 在 $C$ 上的最小值点。对任何其他点 $\mathbf{x} \in C$，凸性保证从 $\hat{\mathbf{x}}$ 到 $\mathbf{x}$ 的整条线段都留在 $C$ 内。因此从 $\hat{\mathbf{x}}$ 向 $\mathbf{x}$ 移动不可能在一阶上降低目标，故其方向导数非负：
$(\hat{\mathbf{x}} - \mathbf{y})^\top(\mathbf{x} - \hat{\mathbf{x}}) \ge 0$。变号后得到**钝角不等式**（或变分不等式）：

$$
\left(\mathbf{y} - \Pi_C(\mathbf{y})\right)^\top \left(\mathbf{x} - \Pi_C(\mathbf{y})\right) \;\le\; 0
\qquad \textrm{for all } \mathbf{x} \in C.
$$
:eqlabel:`eq_mdl-opt-proj-variational`

几何上，*残差*向量 $\mathbf{y} - \Pi_C(\mathbf{y})$ 与从 $\Pi_C(\mathbf{y})$ 指向每个点 $\mathbf{x} \in C$ 的向量构成至少 $90^\circ$ 的角（:numref:`fig_mdl-opt-projection-inequality`，面板
(a)）。换句话说，过 $\Pi_C(\mathbf{y})$、以 $\mathbf{y} - \Pi_C(\mathbf{y})$ 为法向的超平面是 $C$ 的一个*支撑超平面*，把整个集合 $C$ 都保持在它的远侧。

![(a) 残差 $\mathbf{y}-\Pi_C(\mathbf{y})$ 与指向 $C$ 内部的每个方向都成至少 $90^\circ$ 的角，因此 $C$ 整体落在过 $\Pi_C(\mathbf{y})$ 的支撑线的远侧。(b) 到闭凸集的投影从不增大距离：$\|\mathbf{u}-\mathbf{v}\|\le\|\mathbf{x}-\mathbf{x}'\|$。](../img/mdl-opt-projection-inequality.svg)
:label:`fig_mdl-opt-projection-inequality`

让我们在贯穿全节的例子上检验这条不等式。把 $\mathbf{y} = (3, 4)$ 投影到单位圆盘上，残差是
$(2.4, 3.2) = 4\,(0.6, 0.8)$——又一次，是乘子乘以外法向。对任何满足 $\|\mathbf{x}\| \le 1$ 的 $\mathbf{x}$，

$$
(2.4, 3.2)^\top\bigl(\mathbf{x} - (0.6, 0.8)\bigr) = 4\,(0.6x_1 + 0.8x_2) - 4 \;\le\; 4\,\|\mathbf{x}\| - 4 \;\le\; 0,
$$

其中第一个不等式使用了 Cauchy--Schwarz，
$\mathbf{u}^\top\mathbf{v} \le \|\mathbf{u}\|\,\|\mathbf{v}\|$。这里的支撑线是 $3x_1 + 4x_2 = 5$，正是我们最近点例子中的那条超平面。

同样重要的是，钝角不等式还是*充分的*。设某点 $\hat{\mathbf{x}} \in C$ 满足
:eqref:`eq_mdl-opt-proj-variational`，并记
$\varphi(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{y}\|^2$，其在 $\hat{\mathbf{x}}$ 处的梯度为 $\hat{\mathbf{x}} - \mathbf{y}$。由于凸的可微函数总位于其切平面之上
（:numref:`sec_mdl-convexity`），我们有
$\varphi(\mathbf{x}) \ge \varphi(\hat{\mathbf{x}}) + (\hat{\mathbf{x}} - \mathbf{y})^\top(\mathbf{x} - \hat{\mathbf{x}})$。
由假设，最后一项对每个 $\mathbf{x} \in C$ 都非负，故在整个 $C$ 上 $\varphi(\mathbf{x}) \ge \varphi(\hat{\mathbf{x}})$，从而证明
$\hat{\mathbf{x}} = \Pi_C(\mathbf{y})$。因此
:eqref:`eq_mdl-opt-proj-variational` *完全刻画*了投影。投影算法所需的一切性质都由它直接给出，首先就是投影从不拉伸距离这一事实。

**命题（投影是非扩张的）。** *对非空闭凸集 $C$ 与所有 $\mathbf{x}, \mathbf{y} \in \mathbb{R}^n$，*

$$
\|\Pi_C(\mathbf{x}) - \Pi_C(\mathbf{y})\| \;\le\; \|\mathbf{x} - \mathbf{y}\|.
$$

**证明。** 令 $\mathbf{u} = \Pi_C(\mathbf{x})$、$\mathbf{v} = \Pi_C(\mathbf{y})$。
把 :eqref:`eq_mdl-opt-proj-variational` 用两次——先在 $\mathbf{x}$ 处取 $\mathbf{v} \in C$，再在 $\mathbf{y}$ 处取 $\mathbf{u} \in C$——给出

$$
(\mathbf{x} - \mathbf{u})^\top(\mathbf{v} - \mathbf{u}) \le 0,
\qquad
(\mathbf{y} - \mathbf{v})^\top(\mathbf{u} - \mathbf{v}) \le 0.
$$

把这两条不等式相加得到
$(\mathbf{x} - \mathbf{y} - (\mathbf{u} - \mathbf{v}))^\top(\mathbf{v} - \mathbf{u}) \le 0$，
整理为

$$
\|\mathbf{u} - \mathbf{v}\|^2 \;\le\; (\mathbf{x} - \mathbf{y})^\top (\mathbf{u} - \mathbf{v})
\;\le\; \|\mathbf{x} - \mathbf{y}\|\, \|\mathbf{u} - \mathbf{v}\|
$$

由 Cauchy--Schwarz。除以 $\|\mathbf{u} - \mathbf{v}\|$ 即完成证明（当 $\|\mathbf{u} - \mathbf{v}\| = 0$ 时命题平凡成立）。
$\blacksquare$

:numref:`fig_mdl-opt-projection-inequality` 的面板 (b) 直观地描绘了这一点：圆盘外的两点总不会比它们的投影更近。$C$ 的凸性在这里至关重要。取非凸的两点集 $C = \{-1, 1\}$：$y = 0.01$ 投影到 $1$，而 $y = -0.01$ 投影到 $-1$，把 $0.02$ 的输入间距变成了 $2$ 的输出间距——而且在 $y = 0$ 处投影甚至不唯一。向非凸集投影既可以不连续，也可以多值。

### 投影梯度下降

**投影梯度下降**（PGD）让投影成为迭代求解器：在每一步梯度之后进行投影，

$$
\mathbf{x}_{k+1} = \Pi_C\left(\mathbf{x}_k - \eta\, \nabla f(\mathbf{x}_k)\right).
$$
:eqlabel:`eq_mdl-opt-pgd`

每个迭代点按构造都可行。更好的是，PGD 的不动点恰好就是约束驻点。对任何可微的 $f$、闭凸 $C$ 与步长 $\eta > 0$，不动点方程
$\mathbf{x}^\star = \Pi_C(\mathbf{x}^\star - \eta \nabla f(\mathbf{x}^\star))$
当且仅当 $\mathbf{x}^\star \in C$ 满足取
$\mathbf{y} = \mathbf{x}^\star - \eta\nabla f(\mathbf{x}^\star)$ 的钝角不等式
:eqref:`eq_mdl-opt-proj-variational` 时成立。消去 $\mathbf{x}^\star$ 并除以 $\eta > 0$，就把那条不等式变成

$$
\nabla f(\mathbf{x}^\star)^\top (\mathbf{x} - \mathbf{x}^\star) \;\ge\; 0
\qquad \textrm{for all } \mathbf{x} \in C.
$$

用平实的话说：没有任何可行方向是下降方向。这就是一般约束下的一阶条件，当 $C = \mathbb{R}^n$ 时退化为
$\nabla f(\mathbf{x}^\star) = \mathbf{0}$。当 $f$ 凸时，切平面不等式立即使这一条件成为全局极小值的充分条件；当 $f$ 非凸时，它给出驻点性的证明。而当 $C = \{\mathbf{x} : g_i(\mathbf{x}) \le 0\}$、诸可微凸 $g_i$ 满足 Slater 条件时，它等价于 KKT 条件。

额外的投影步骤会拖慢梯度下降吗？出人意料地不会——而且非扩张性给出了一个三行证明。

**命题（PGD 至少与 GD 收缩得一样快）。** *设 $C$ 非空、闭且凸，设 $f$ 二次连续可微且
$\mu\mathbf{I} \preceq \nabla^2 f \preceq L\mathbf{I}$（$0 < \mu \le L$），设 $\mathbf{x}^\star$ 是 $f$ 在 $C$ 上的极小值点，并设 $\eta > 0$。那么 :eqref:`eq_mdl-opt-pgd` 的迭代满足*

$$
\|\mathbf{x}_{k+1} - \mathbf{x}^\star\| \;\le\; \rho\, \|\mathbf{x}_k - \mathbf{x}^\star\|,
\qquad \rho = \max\left(|1 - \eta\mu|,\; |1 - \eta L|\right).
$$
:eqlabel:`eq_mdl-opt-pgd-contraction`

**证明。** (i) 由于 $\mathbf{x}^\star$ 是 PGD 的不动点，可以写成
$\mathbf{x}^\star = \Pi_C(\mathbf{b})$，其中
$\mathbf{b} = \mathbf{x}^\star - \eta\nabla f(\mathbf{x}^\star)$。
(ii) $\mathbf{b}$ 的这一取法是关键一步：把非扩张性应用于
$\mathbf{x}_k - \eta\nabla f(\mathbf{x}_k)$ 与 $\mathbf{b}$，就把投影整个剥掉了，

$$
\|\mathbf{x}_{k+1} - \mathbf{x}^\star\| \;\le\; \left\|(\mathbf{x}_k - \mathbf{x}^\star) - \eta\left(\nabla f(\mathbf{x}_k) - \nabla f(\mathbf{x}^\star)\right)\right\|.
$$

(iii) 沿连接 $\mathbf{x}^\star$ 与 $\mathbf{x}_k$ 的线段使用微积分基本定理，有
$\nabla f(\mathbf{x}_k) - \nabla f(\mathbf{x}^\star) = \bar{\mathbf{H}}(\mathbf{x}_k - \mathbf{x}^\star)$，其中
$\bar{\mathbf{H}} = \int_0^1 \nabla^2 f(\mathbf{x}^\star + t(\mathbf{x}_k - \mathbf{x}^\star))\,dt$。
这个平均 Hessian 对称，且全部特征值落在 $[\mu, L]$ 内，因此 $\mathbf{I} - \eta\bar{\mathbf{H}}$ 的每个特征值都具有 $1 - \eta h$（$h \in [\mu, L]$）的形式，模至多为 $\rho$。于是右端至多是 $\rho\,\|\mathbf{x}_k - \mathbf{x}^\star\|$。$\blacksquare$

一旦步骤 (ii) 移除了投影，剩下的就只是无约束梯度下降的收缩。对二次函数
$f = \tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$，有
$\bar{\mathbf{H}} = \mathbf{A}$，步骤 (iii) 恢复出
:numref:`sec_mdl-gradient-based-optimization` 中精确的逐模式因子 $|1 - \eta\lambda_i(\mathbf{A})|$，只要 $0 < \eta < 2/L$ 它就严格小于 $1$。对凸但不强凸的 $L$-光滑 $f$，取 $\eta = 1/L$ 的 PGD 同样保持梯度下降 $O(1/k)$ 的目标值速率 :cite:`Nesterov.2018`。

让我们检验收缩因子 $\rho$ 在实践中有多紧。考虑病态二次函数
$f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$，条件数
$\kappa = 10^3$，在半空间 $x_1 + x_2 \ge 1$（写作
$g(\mathbf{x}) = 1 - x_1 - x_2 \le 0$）上最小化。我们可以手工求解 KKT 条件：无约束极小值点 $\mathbf{0}$ 不可行，因此约束必有效。驻点性
$(x_1, 1000\,x_2) - \lambda(1, 1) = \mathbf{0}$
给出 $x_1 = \lambda$ 与 $x_2 = \lambda/1000$，把它们代入
$x_1 + x_2 = 1$ 得 $\lambda^\star = 1000/1001 \approx 0.999$、
$\mathbf{x}^\star = (1000/1001,\; 1/1001) \approx (0.999, 0.001)$、
$p^\star = 500/1001 \approx 0.4995$。

现在以步长 $\eta = 0.0015$（安全地低于稳定性极限
$2/L = 0.002$）运行 PGD。命题保证每步因子
$\rho = \max(1 - \eta,\ |1 - 1000\,\eta|) = 0.9985$。从距 $\mathbf{x}^\star$ 为 $4.47$ 的 $(3, 4)$ 出发，该界预测到达距离 $10^{-6}$ 最多需要
$\log(4.47 \times 10^6)/\log(1/\rho) \approx 10{,}200$ 步。下面的代码运行 PGD，并检视最差的单步比率、实际步数、每一步都开始撞边界的时刻、沿边界的收缩比率以及最终的梯度。

```{.python .input #mdl-constrained-optimization-duality-projected-gradient-descent}
A = np.diag([1.0, 1000.0])                         # f(x) = 1/2 x^T A x, kappa = 1000
x_star = np.array([1000 / 1001, 1 / 1001])         # KKT point of x1 + x2 >= 1
project = lambda y: y + max(0.0, 1 - y.sum()) / 2  # onto the half-space x1 + x2 >= 1
eta = 1.5e-3
rho = max(abs(1 - eta), abs(1 - 1000 * eta))       # the GD contraction factor
x, dist, projected = np.array([3.0, 4.0]), [], []
for k in range(1000):
    y = x - eta * A @ x
    projected.append(y.sum() < 1)                  # did the step leave C?
    x = project(y)
    dist.append(np.linalg.norm(x - x_star))
dist, projected = np.array(dist), np.array(projected)
ratios = dist[1:] / dist[:-1]
steps = np.argmax(dist < 1e-6) + 1
on_line = np.flatnonzero(~projected).max() + 2     # every step from here on is projected
print(f'bound rho = {rho:.4f}   largest ratio in a step = '
      f'{ratios[dist[:-1] > 1e-12].max():.4f}')
print(f'steps to |x - x*| < 1e-6: {steps}   every step projected from step {on_line} on')
print(f'ratio per step on the line: {np.median(ratios[on_line:steps - 1]):.4f}'
      f'   1 - 500.5 eta = {1 - 500.5 * eta:.4f}')
print(f'grad f at the end = {A @ x}')
```

最大的单步比率 $0.9977$ 接近 $\rho = 0.9985$，因此最坏情形的每步界几乎是紧的。然而总步数令人惊喜：$738$ 步而非 $10{,}200$ 步。打印出的诊断揭示了原因——轨迹分为两个截然不同的阶段。在第一阶段，初始一步之后约束无效：刚性的坐标 $x_2$ 在几十次迭代内塌缩，而平缓的坐标 $x_1$ 以每步 $1 - \eta$ 的因子向内爬行，正如无约束梯度下降中那样。从 $x_1 = 3$ 到达边界线大约需要 $\log 3 / \eta \approx 730$ 步。从第 $733$ 步起，每一次更新都撞上边界并被投影到直线 $x_1 + x_2 = 1$ 上。沿这条直线，二次函数的曲率为 $(1 + 1000)/2 = 500.5$，因此到 $\mathbf{x}^\star$ 的距离每步收缩 $1 - 500.5\,\eta = 0.249$——正是沿直线的一维梯度下降的速率——再几步就完成了整个运行。$\rho$ 必须防范平面上任何地方的最坏曲率，而一旦约束变得有效，就只有*沿边界*的曲率才重要。最后，注意终止时的梯度：$(0.999, 0.999) = \lambda^\star(1, 1) = -\lambda^\star\nabla g$。它非但不为零，反而把我们手工推导出的乘子 $\lambda^\star = 1000/1001$ 交还给我们。

只要 $\Pi_C$ 的计算足够廉价，PGD就是一匹干活的好马。非负性约束只需把负的分量置零即可投影到非负卦限；权重矩阵各行上的最大范数约束则在每次更新后把每一行重新缩放到一个球上。也许最著名的深度学习应用是通过在输入扰动 $\boldsymbol{\delta}$（满足
$\|\boldsymbol{\delta}\|_\infty \le \epsilon$）上做投影梯度上升来生成对抗样本，那里的投影只是把每个分量裁剪到
$[-\epsilon, \epsilon]$ :cite:`Madry.Makelov.Schmidt.ea.2018`。请记住，梯度裁剪同样使用球投影，但它投影的是*梯度向量*而非参数，因此对权重上的任何约束而言它都不是 PGD
（Exercise :exref:`ex_mdl-constrained-projected-fixed-points` 突出了这一区别）。裁剪真正做到的，是在曲率随梯度增长的场合提供一个保持安全的步子
（:numref:`subsec_mdl-relaxed-smoothness`）。

### 向单纯形投影

注意力权重与类别概率生活在**概率单纯形**
$\Delta = \{\mathbf{x} : \mathbf{x} \ge 0,\; \sum_i x_i = 1\}$ 上。给定实值分数向量 $\mathbf{y}$，如何找到 $\Delta$ 上离它最近的点？问题

$$
\min_{\mathbf{x}}\; \tfrac12\|\mathbf{x} - \mathbf{y}\|^2
\quad \textrm{subject to} \quad \textstyle\sum_i x_i = 1, \;\; -x_i \le 0,
$$

是一个小型的**二次规划**（QP）——仿射约束下的凸二次目标——而 KKT 条件把它简化为求单个标量。为和约束引入乘子 $\tau$，为非负性约束 $-x_i \le 0$ 引入乘子
$\lambda_i \ge 0$。驻点性给出 $x_i - y_i + \tau - \lambda_i = 0$，互补松弛把坐标分成两组。凡 $x_i > 0$ 处，必有
$\lambda_i = 0$，于是 $x_i = y_i - \tau$。凡 $x_i = 0$ 处，驻点性给出 $\lambda_i = \tau - y_i$，而对偶可行性 $\lambda_i \ge 0$ 迫使
$y_i \le \tau$。把两种情形合在一起即得

$$
x_i^\star = \max(y_i - \tau,\, 0),
\qquad \textrm{with } \tau \textrm{ set by } \sum_i \max(y_i - \tau,\, 0) = 1.
$$
:eqlabel:`eq_mdl-opt-simplex`

换句话说，向单纯形投影只是把每个分数向下平移同一个阈值 $\tau$，并把负的结果截断为零。值得注意的是，这条阈值公式对*任何* $\tau$ 都自动满足驻点性、互补松弛、对偶可行性与非负性；单凭 $\sum_i x_i = 1$ 的和为一预算就定住了 $\tau$。由于左端
$\varphi(\tau) = \sum_i \max(y_i - \tau, 0)$ 连续、分段线性，且在其为正处严格递减，所以存在唯一的 $\tau$ 满足 $\varphi(\tau) = 1$。

一个快速的手算示例展示了如何求 $\tau$。取已排序的向量 $\mathbf{y} = (0.9, 0.5, -0.2)$，并猜测最大的 $k$ 个分数在零之上存活。那么预算 $\sum_{j \le k}(y_j - \tau) = 1$ 预测出候选阈值 $\tau_k = (\sum_{j \le k} y_j - 1)/k$，它只有当第 $k$ 个分数严格高于 $\tau_k$ 时才自洽：

* $k = 1$：$\tau_1 = -0.1$，且 $y_1 = 0.9 > \tau_1$；
* $k = 2$：$\tau_2 = 0.2$，且 $y_2 = 0.5 > \tau_2$；
* $k = 3$：$\tau_3 \approx 0.067$，但 $y_3 = -0.2 < \tau_3$。

最大的合法选择是 $k = 2$，给出 $\tau = 0.2$ 与
$\mathbf{x}^\star = (0.7, 0.3, 0)$（:numref:`fig_mdl-opt-simplex-threshold`）。
作为对比，把 softmax 用于同样的分数得到 $(0.50, 0.33, 0.17)$，每个分量都严格为正。

![把 $\mathbf{y}=(0.9,0.5,-0.2)$ 投影到概率单纯形上（a）：每个分数被向下平移阈值 $\tau=0.2$ 并在零处截断，$\tau$ 由 $\sum_i x_i=1$ 唯一确定。(b) 中对同样分数使用 softmax，每个坐标都严格为正。](../img/mdl-opt-simplex-threshold.svg)
:label:`fig_mdl-opt-simplex-threshold`

两个简单的观察把这次手算变成一般算法。第一，*支撑* $\{i : x_i^\star > 0\}$ 总是由最大的分数构成：若 $y_i > y_j$ 且 $x_j^\star > 0$，则
$x_i^\star \ge y_i - \tau > y_j - \tau = x_j^\star > 0$。（*有效的*符号约束就是其余为零的坐标。）第二，一旦分数排序为 $u_1 \ge \cdots \ge u_n$，检验 $u_k > \tau_k$ 对直到真实支撑大小为止的每个 $k$ 都成立，在其之后失效。事实上，整理 $u_k > \tau_k$ 给出 $\sum_{j < k}(u_j - u_k) < 1$，这正是
$\varphi(u_k) < 1 = \varphi(\tau)$；由于 $\varphi$ 严格递减，这等价于 $u_k > \tau$。因此我们对 $\mathbf{y}$ 排序，选出使 $u_k > \tau_k$ 的最大 $k$，并置 $\tau = \tau_k$，耗时 $O(n \log n)$
:cite:`Held.Wolfe.Crowder.1974,Duchi.Shalev-Shwartz.Singer.ea.2008`。

当作用于注意力分数时，这一单纯形投影被称为
*sparsemax* :cite:`Martins.Astudillo.2016`，因为它给低分位置赋以精确为零的权重。softmax 与 sparsemax 只差一个正则项：展开平方距离可以看出，sparsemax 在
$\Delta$ 上最大化 $\mathbf{y}^\top\mathbf{x} - \tfrac12\|\mathbf{x}\|^2$，而 softmax 最大化 $\mathbf{y}^\top\mathbf{x} + H(\mathbf{x})$，把二次惩罚换成了香农熵
（:numref:`sec_mdl-lagrangian-duality`）。

每当实现一个投影，验证其输出都是好习惯。KKT 残差是自然的第一个检验，但我们必须小心哪些残差真正具有区分力。下面的代码格测试六个随机分数在算得的 $\tau$ 与扰动的 $\tau + 0.3$ 两处的情况，然后检查来自钝角不等式
:eqref:`eq_mdl-opt-proj-variational` 的最优性证书。由于
:eqref:`eq_mdl-opt-proj-variational` 的左端关于 $\mathbf{x}$ 是仿射的，其在 $\Delta$ 上的最大值出现在顶点处，因此检验 $n$ 个标准基向量
$\mathbf{e}_i$ 就足以认证整个单纯形。

```{.python .input #constrained-simplex-projection}
def project_simplex(y):
    """Sort-and-threshold projection onto {x >= 0, sum x = 1}; returns x* and tau."""
    u = np.sort(y)[::-1]
    tau_k = (np.cumsum(u) - 1) / np.arange(1, len(y) + 1)   # tau_k for k = 1..n
    k = np.nonzero(u > tau_k)[0][-1]                          # largest k with u_k > tau_k
    return np.maximum(y - tau_k[k], 0.0), tau_k[k]

y = np.random.default_rng().normal(size=6)
x, tau = project_simplex(y)
print('x* =', x.round(3), ' zeros:', int((x == 0).sum()), ' tau =', round(tau, 3))
for t in (tau, tau + 0.3):                     # three conditions hold for every tau ...
    xt, lam = np.maximum(y - t, 0), np.maximum(0, t - y)
    print(f'tau = {t:6.3f}: stationarity {abs(xt - y + t - lam).max():.0e}, '
          f'comp. slack {abs(lam * xt).max():.0e}, dual feas. {lam.min() >= 0}, '
          f'sum x = {xt.sum():.3f}')            # ... only the budget differs
cert = ((y - x) @ (np.eye(6) - x).T).max()     # max_i (y - x*)^T (e_i - x*)
print(f'certificate max_i (y - x*)^T(e_i - x*) = {cert:.0e}  '
      f'(<= 0 up to rounding: {cert <= 1e-12})')
```

通常六个坐标中有三到五个被置为精确的零；这些正是有效的非负性约束，各带正乘子
$\tau - y_i$。注意这个诊断上的陷阱：对*正确*的 $\tau$ 与*错误*的 $\tau$，驻点性、互补松弛与对偶可行性都在舍入误差内通过。只有和约束能抓住错误，所以仅检查这三个残差无法确认解。顶点证书则可以：看到
$\max_i (\mathbf{y} - \mathbf{x}^\star)^\top(\mathbf{e}_i - \mathbf{x}^\star) \le 0$
（在舍入误差内）就证明了单纯形上没有任何点离 $\mathbf{y}$ 更近。

## 邻近算子与坐标下降

### 软阈值与邻近算子
:label:`subsec_mdl-proximal-operators`

硬边界并不是把权重控制在掌握之中的唯一方式。**lasso** :cite:`Tibshirani.1996`
用一条拐折的 $\ell_1$ 惩罚替换硬墙，把它加到最小二乘损失上，

$$
F(\mathbf{w}) = \tfrac12\|\mathbf{A}\mathbf{w} - \mathbf{b}\|^2 + \lambda\|\mathbf{w}\|_1,
\qquad \mathbf{A} \in \mathbb{R}^{n \times d},
$$

其极小值点通常把许多坐标置为精确的零。我们有意把惩罚权重写成 $\lambda$，因为它像一个范数约束 $\|\mathbf{w}\|_1 \le c$ 的拉格朗日乘子：$F$ 的每个极小值点也在它所用的 $\ell_1$ 预算 $c$ 下最小化最小二乘损失，反之每个预算 $c > 0$ 都对应某个惩罚 $\lambda$。
:numref:`subsec_mdl-weight-decay-duality` 对 lasso 和 $\ell_2$ 权重衰减都证明了这两个方向。

为了看看数值上会发生什么，我们在 $\mathbb{R}^8$ 中植入一个带五个零坐标的稀疏向量 $\mathbf{w}$，生成 $n = 100$ 个带噪线性观测，并取 $\lambda = 3$。我们选择步长 $\eta = 1/L$，其中 $L = \lambda_{\max}(\mathbf{A}^\top\mathbf{A})$ 是 $\mathbf{A}^\top\mathbf{A}$ 的最大特征值，即最小二乘项的光滑常数。

```{.python .input #mdl-constrained-optimization-duality-soft-thresholding-and-the-proximal-operator-1}
rng = np.random.default_rng()
w_planted = np.array([2.0, 0, 0, -1.5, 0, 0, 0, 1.0])
A = rng.normal(size=(100, 8))
b = A @ w_planted + 0.05 * rng.normal(size=100)
lam = 3.0
L = np.linalg.eigvalsh(A.T @ A).max()
eta = 1 / L
F = lambda w: 0.5 * ((A @ w - b)**2).sum() + lam * np.abs(w).sum()
soft = lambda z, t: np.sign(z) * np.maximum(np.abs(z) - t, 0.0)  # derived below
print(f'L = lambda_max(A^T A) = {L:.1f};  |a_j|^2 range from '
      f'{(A**2).sum(0).min():.0f} to {(A**2).sum(0).max():.0f}')
```

这里 $L$ 通常落在 $130$ 到 $190$ 之间，而 $\mathbf{A}$ 的平方列范数 $\|\mathbf{a}_j\|^2$ 约为 $100$。

能试到的最朴素的算法是次梯度下降。回忆 :numref:`sec_mdl-convexity`：$|w|$ 的次梯度在 $w \neq 0$ 时是 $\mathrm{sign}(w)$，在拐点 $w = 0$ 处是整个区间 $[-1, 1]$。每步取 $\mathrm{sign}(\mathbf{w})$ 就得到更新
$\mathbf{w} \leftarrow \mathbf{w} - \eta\left(\mathbf{A}^\top(\mathbf{A}\mathbf{w} - \mathbf{b}) + \lambda\,\mathrm{sign}(\mathbf{w})\right)$。
它能恢复那五个零吗？

```{.python .input #mdl-constrained-optimization-duality-soft-thresholding-and-the-proximal-operator-2}
w_sub, signs = np.zeros(8), []
for k in range(50):                                # subgradient descent, step 1/L
    w_sub = w_sub - eta * (A.T @ (A @ w_sub - b) + lam * np.sign(w_sub))
    signs.append(np.sign(w_sub))
null = w_planted == 0
S = np.array(signs)[-20:, null]
print(f'exact zeros: {int((w_sub == 0).sum())} of 8;  sign flips of the null '
      f'coordinates, last 20 steps: {(S[1:] != S[:-1]).sum()} of 95')
print(f'largest null coordinate: {np.abs(w_sub[null]).max():.3f};  '
      f'eta * lam = {eta * lam:.3f}')
```

它彻底失败了，根本产生不出精确的零。没有一个坐标落在零上，而且五个植入为零的 *null* 坐标几乎每次迭代都变号，以大约 $\eta\lambda$ 的振幅来回弹跳。罪魁祸首是零处的拐折。在真正的 lasso 解处，null 坐标上光滑梯度的幅值严格小于 $\lambda$。于是在零附近，惩罚项 $-\eta\lambda\,\mathrm{sign}(w_j)$ 占据主导，每次都把该坐标踢过零大约 $\eta\lambda$。因为次梯度下降在每一步都从区间 $[-\lambda, \lambda]$ 中选定单一斜率，固定步长永远无法停驻在恰好抵消光滑梯度的那个斜率上。

补救很简单：不再对拐折的惩罚做线性化，而是*精确地*处理它。先从一维入手，在 $x \in \mathbb{R}$ 上最小化
$\lambda|x| + \tfrac12(x - z)^2$。由于目标凸，$x$ 最优当且仅当 $0$ 属于其次梯度集合：

* 若 $x \neq 0$，目标在 $x$ 处可微，故
  $\lambda\,\mathrm{sign}(x) + x - z = 0$。当 $x > 0$ 时给出
  $x = z - \lambda$，要求 $z > \lambda$；当 $x < 0$ 时给出
  $x = z + \lambda$，要求 $z < -\lambda$。
* 若 $x = 0$，次梯度构成区间 $[-\lambda, \lambda] - z$，它包含 $0$ 当且仅当 $|z| \le \lambda$。

这两种情形划分了实轴，合并成**软阈值**（soft-thresholding），

$$
\mathrm{prox}_{\lambda|\cdot|}(z) \;=\; \mathrm{sign}(z)\, \max\left(|z| - \lambda,\, 0\right).
$$
:eqlabel:`eq_mdl-opt-soft-threshold`

幅值至多为 $\lambda$ 的任何输入都被吸附到精确的零，而更大的输入则向零收缩 $\lambda$。例如取 $\lambda = 0.7$，$z = 0.5$ 映到 $0$，$z = 2$ 映到 $1.3$，$z = -2$
映到 $-1.3$（:numref:`fig_mdl-opt-soft-threshold`）。这个死区
$[-\lambda, \lambda]$ 正是 $\ell_1$ 正则化制造精确稀疏性的方式，而 $\ell_2$ 正则化只是把权重向零收缩，从不把它们归零。

![软阈值 $\mathrm{prox}_{\lambda|\cdot|}(z)$，$\lambda = 0.7$（实线）。死区 $[-\lambda, \lambda]$ 内的输入映到 $0$，如 $z = 0.5$；其余每个输入都向 $0$ 移动 $\lambda$，如 $z = 2$。虚线是恒等映射。点线是平方惩罚 $\tfrac12 x^2$ 对应的映射，它把每个输入减半，且除 $z = 0$ 外不把任何输入送到零。](../img/mdl-opt-soft-threshold.svg)
:label:`fig_mdl-opt-soft-threshold`

软阈值只是一个远为一般的运算的特例。函数 $\psi$ 的**邻近算子**在降低 $\psi(\mathbf{x})$ 与靠近参考点 $\mathbf{z}$ 之间做权衡：

$$
\mathrm{prox}_{\psi}(\mathbf{z}) \;=\; \mathop{\mathrm{argmin}}_{\mathbf{x}}\; \left( \psi(\mathbf{x}) + \tfrac12\, \|\mathbf{x} - \mathbf{z}\|^2 \right).
$$
:eqlabel:`eq_mdl-opt-prox`

对每个*正常闭凸*（proper closed convex）函数 $\psi$——即凸、取值于 $\mathbb{R} \cup \{+\infty\}$、至少在某处有限、且上图为闭集——这个映射都是良定义的。在这些条件下，:eqref:`eq_mdl-opt-prox` 中的目标是 $1$-强凸的，因此有唯一的最小值点 :cite:`Parikh.Boyd.2014`。

三个特例揭示了邻近算子如何统一我们已然熟悉的思想：

* 当 $\psi = 0$ 时，邻近算子就是恒等映射。
* 当 $\psi$ 是闭凸集 $C$ 的*指示函数*（在 $C$ 上取 $0$，在 $C$ 外取 $+\infty$）时，任何最小值点必落在 $C$ 内，于是邻近算子退化为欧氏投影 $\mathrm{prox}_\psi = \Pi_C$。邻近算子是把投影从集合推广到函数的产物。
* 当 $\psi = \lambda\|\cdot\|_1$ 时，目标在各坐标间完全分离，于是邻近算子逐坐标地应用软阈值
  :eqref:`eq_mdl-opt-soft-threshold`。

Exercise :exref:`ex_mdl-constrained-group-lasso-prox` 推导了欧氏范数的邻近算子，它一次就把整块权重归零；Exercise
:exref:`ex_mdl-convexity-moreau-decomposition` 则表明一个范数的邻近算子与到其对偶球的投影之和为恒等映射。

### 邻近梯度下降

lasso 目标具有复合形式 $F = s + \psi$：把光滑损失 $s$ 与一个非光滑惩罚 $\psi$ 组合在一起，而后者的邻近算子求值低廉。设 $s$ 凸且梯度 $L$-Lipschitz，$\psi$ 正常闭凸，且 $0 < \eta \le 1/L$。由下降引理
（:numref:`sec_mdl-gradient-based-optimization`，取 $1/\eta \ge L$），$s$ 被二次模型
$s(\mathbf{x}_k) + \nabla s(\mathbf{x}_k)^\top(\mathbf{x} - \mathbf{x}_k) + \tfrac{1}{2\eta}\|\mathbf{x} - \mathbf{x}_k\|^2$
从上方控制。我们不再把 $\psi$ 也线性化，而是把 $s$ 的这个二次上界连同*精确的* $\psi$ 一起最小化。配方表明最小值点是

$$
\mathop{\mathrm{argmin}}_{\mathbf{x}}\; \psi(\mathbf{x}) + \frac{1}{2\eta}\left\|\mathbf{x} - \left(\mathbf{x}_k - \eta\nabla s(\mathbf{x}_k)\right)\right\|^2
\;=\; \mathrm{prox}_{\eta\psi}\left(\mathbf{x}_k - \eta\, \nabla s(\mathbf{x}_k)\right),
$$

它是光滑部分上普通的一步梯度，接着在拐折部分上做一步邻近步。迭代这一更新，

$$
\mathbf{x}_{k+1} = \mathrm{prox}_{\eta\psi}\left(\mathbf{x}_k - \eta\, \nabla s(\mathbf{x}_k)\right),
$$
:eqlabel:`eq_mdl-opt-ista`

就是**邻近梯度下降**；当 $\psi = \lambda\|\cdot\|_1$ 时它被称为 **ISTA**（迭代收缩阈值算法）。它同时涵盖了投影梯度下降（取 $\psi$ 为 $C$ 的指示函数）与普通梯度下降（取 $\psi = 0$）。

尽管 $F$ 不可微，取 $\eta = 1/L$ 的邻近梯度下降仍达到与光滑梯度下降相同的 $O(1/k)$ 速率：
$F(\mathbf{x}_k) - F^\star \le L\|\mathbf{x}_0 - \mathbf{x}^\star\|^2/(2k)$
（:citet:`Beck.Teboulle.2009`, Theorem 3.1）。此外，若 $s$ 二次连续可微且 $\mu$-强凸
（$\mu\mathbf{I} \preceq \nabla^2 s$），我们的 PGD 收缩证明可以逐字照搬过来，因为它需要的只是 $\mathbf{x}^\star$ 是不动点、以及 $\mathrm{prox}_{\eta\psi}$ 与 $\Pi_C$ 一样非扩张
（Exercise :exref:`ex_mdl-convexity-accelerated-proximal-gradient` 证明了这一点）。

对 lasso 而言，邻近步就是以 $\eta\lambda$ 为阈值的软阈值，它把每个距零 $\eta\lambda$ 之内的坐标直接吸附为零。这一阈值恰好等于次梯度下降振颤的幅值，因此 ISTA 应当能把 null 坐标干净地保持在零。让我们来验证。

```{.python .input #convexity-prox-ista}
w = np.zeros(8)
for k in range(50):                                # ISTA: gradient step, then prox
    w = soft(w - eta * A.T @ (A @ w - b), eta * lam)
print(f'exact zeros: {int((w == 0).sum())} of 8;  support recovered: '
      f'{np.array_equal(w != 0, w_planted != 0)};  '
      f'max deviation on the support: {np.abs(w - w_planted)[~null].max():.3f}')
```

在同样五十次迭代之后——每步代价与次梯度下降相同——ISTA 恢复了精确的支撑集，把五个 null 坐标全部置零，同时让三个有效坐标保持非零。这三个分量落在植入值约 $0.05$ 的范围内；它们无法更接近了，因为 $\ell_1$ 惩罚把即使真正的 lasso 解也向零收缩了大约 $\lambda/\|\mathbf{a}_j\|^2 \approx 0.03$。

### 坐标下降
:label:`subsec_mdl-coordinate-descent`

首次阅读时可以跳过本小节：坐标下降是 lasso 的标准求解器，但它并不是训练神经网络的方式。

在 lasso 上，固定其他坐标、沿单个坐标 $w_j$ 最小化，正好化为我们刚刚解决的那个一维问题。令 $\mathbf{r}_{-j} = \mathbf{b} - \sum_{i \neq j}\mathbf{a}_i w_i$ 为不含坐标 $j$ 计算的残差。第 $j$ 个子问题
$\tfrac12\|\mathbf{a}_j w_j - \mathbf{r}_{-j}\|^2 + \lambda|w_j|$ 在相差一个加性常数的意义下等于
$\|\mathbf{a}_j\|^2\left(\tfrac12(w_j - c_j/\|\mathbf{a}_j\|^2)^2 + (\lambda/\|\mathbf{a}_j\|^2)|w_j|\right)$，其中 $c_j = \mathbf{a}_j^\top\mathbf{r}_{-j}$。以 $\lambda/\|\mathbf{a}_j\|^2$ 为阈值的软阈值把它闭式求解：

$$
w_j \leftarrow \frac{\mathrm{sign}(c_j)\,\max(|c_j| - \lambda,\, 0)}{\|\mathbf{a}_j\|^2},
\qquad c_j = \mathbf{a}_j^\top\mathbf{r}_{-j}.
$$
:eqlabel:`eq_mdl-opt-lasso-coordinate`

每当某特征与当前残差的相关 $c_j$ 幅值至多为 $\lambda$，其权重立即被置为零。以这一更新循环遍历各坐标，就是广泛使用的 `glmnet`
包背后的算法 :cite:`Friedman.Hastie.Tibshirani.2010`。通过在每次坐标改变后增量式地更新残差，对全部 $d$
个坐标做一整轮扫描的代价与一次梯度求值相同。

同一原则适用于任何具有逐坐标光滑常数 $L_j$ 的可微目标 $f$，

$$
f(\mathbf x+t\mathbf e_j)
\le f(\mathbf x)+t\,\partial_jf(\mathbf x)+\tfrac12L_jt^2,
$$
:eqlabel:`eq_mdl-coordinate-smoothness`

其中沿 $t$ 最小化该二次上界就得到**坐标下降**更新

$$
x_j\leftarrow x_j-\frac{1}{L_j}\partial_jf(\mathbf x).
$$
:eqlabel:`eq_mdl-coordinate-step`

由于 $L_j$ 度量的是沿单一坐标轴的曲率，它可以远小于全局光滑常数 $L$，从而允许更大的步子：在我们的 lasso 问题中，$L_j = \|\mathbf{a}_j\|^2 \approx 100$，而 $L \in [130, 190]$。对正定二次函数
$f(\mathbf x)=\tfrac12\mathbf x^\top\mathbf{A}\mathbf x-\mathbf b^\top\mathbf x$，取 $L_j = A_{jj}$ 时上界是精确的，且更新

$$
x_j\leftarrow x_j-\frac{(\mathbf{A}\mathbf x-\mathbf b)_j}{A_{jj}}
$$
:eqlabel:`eq_mdl-quadratic-coordinate`

沿坐标 $j$ 精确地最小化 $f$。按循环次序扫过全部坐标，就恢复出求解
$\mathbf{A}\mathbf x = \mathbf b$ 的经典 Gauss--Seidel 迭代。

一轮坐标扫描比同代价的一步 ISTA 快多少？让我们数一数两种方法各需要多少遍数据扫描，才能在 lasso 问题中把目标间隙 $F(\mathbf{w}) - F^\star$ 推到 $10^{-8}$ 以下。

```{.python .input #mdl-convexity-coordinate-descent}
w_ref = np.zeros(8)
for k in range(5000):                              # reference optimum by ISTA
    w_ref = soft(w_ref - eta * A.T @ (A @ w_ref - b), eta * lam)
F_star, col2 = F(w_ref), (A**2).sum(0)             # col2[j] = |a_j|^2
w_i, w_c, r = np.zeros(8), np.zeros(8), b.copy()   # r = b - A w_c, kept up to date
gap_i, gap_c = [], []
for sweep in range(30):
    w_i = soft(w_i - eta * A.T @ (A @ w_i - b), eta * lam)   # one ISTA step
    for j in range(8):                                       # one coordinate sweep
        c_j = A[:, j] @ r + col2[j] * w_c[j]                 # a_j^T r_{-j}
        w_new = soft(c_j, lam) / col2[j]
        r -= A[:, j] * (w_new - w_c[j])
        w_c[j] = w_new
    gap_i.append(F(w_i) - F_star); gap_c.append(F(w_c) - F_star)
passes = lambda gap: next((k + 1 for k, g in enumerate(gap) if g < 1e-8),
                          '> 30')                  # not reached in 30 passes
print(f'passes to gap < 1e-8: ISTA {passes(gap_i)}, coordinate descent {passes(gap_c)}')
d2l.plot(np.arange(1, 31), [np.maximum(gap_i, 1e-16), np.maximum(gap_c, 1e-16)],
         'passes over the data', 'F - F*', legend=['ISTA', 'coordinate descent'],
         yscale='log')                             # gaps floored at rounding level
```

在对数坐标图上，两种方法都画出直线——线性收敛——但坐标下降陡峭得多，通常在四到六遍扫描内到达 $10^{-8}$ 的间隙，而 ISTA 需要十二到二十五步。我们在本节证明过的任何结论都没有预测这一精确的加速。坐标下降最锐利的速率是对随机选取的坐标证明的
:cite:`Nesterov.2012`；像我们这样的循环扫描也以有保证的速率收敛，但常数较弱
:cite:`Beck.Tetruashvili.2013`。

坐标下降确实有一个重要局限。如果非光滑拐折不能在坐标间分离，坐标下降可能被困在离最优值很远的地方：对 $f(x, y) = \max(|x|, |y|)$ 在 $(1, 1)$ 处，只沿 $x$ 或只沿 $y$ 移动都无法降低 $f$，尽管全局最小值 $0$ 就在原点。坐标下降之所以在 lasso 上成功，恰恰是因为其非光滑惩罚 $\lambda\sum_j |w_j|$ 在坐标间可分离
:cite:`Tseng.2001`。对稀疏线性模型与分块交替最小化，它仍是首选方法。然而对训练稠密神经网络，它毫无用武之地，因为现代加速器是为并行矩阵乘法而非串行的标量更新而设计的。

注意贯穿本节所做一切的一个模式：每次我们想求一个乘子，都先解出 $\mathbf{x}$。在
:numref:`sec_mdl-lagrangian-duality` 中，我们将把问题翻转过来，问如何*直接*求解乘子——以及任意一组乘子如何提供一个证书，证明没有可行点能胜过某个给定的下界。我们的裁剪例子（$\lambda^\star = 4$、$p^\star = 8$）将成为它的开篇案例。

## 小结

在约束最优处，梯度未必为零；取而代之的是，没有任何可行方向能降低目标。对带
$\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$ 的单个等式约束，这意味着
$\nabla f + \nu\nabla h = \mathbf{0}$，其中拉格朗日乘子 $\nu$ 度量解对约束的挤压强度。加入不等式约束后得到四条 KKT 条件，其中对偶可行性
（$\lambda_i \ge 0$）强制单边之墙，互补松弛
（$\lambda_i g_i = 0$）把每个无效约束的乘子归零。对凸问题，每个 KKT 点都是全局极小值点；而在某个约束资格（如 LICQ 或 Slater 条件）之下，每个极小值点都是 KKT 点。

为了迭代地计算约束解，投影梯度下降在每一步梯度之后跟一个欧氏投影 $\Pi_C$。由于到闭凸集的投影唯一、由钝角不等式刻画且非扩张，投影梯度下降保持无约束梯度下降的收敛速率。到球、半空间与概率单纯形的投影各自都归结为求单个标量乘子。最后，邻近算子把投影从集合推广到非光滑函数：软阈值是 $\lambda|\cdot|$ 的邻近算子，ISTA 与坐标下降都用它求解 lasso，达到次梯度下降无法企及的精确零。

## 练习

1. **退化约束。** 拉格朗日条件
   :eqref:`eq_mdl-opt-lagrange-condition` 与 KKT 条件
   :eqref:`eq_mdl-opt-kkt` 只有在某个约束资格之下才在极小值点处成立。下面每个问题各违反一条。
    1. 在 $\mathbb{R}^3$ 中于约束 $h_1(\mathbf{x}) = x_3 = 0$ 与 $h_2(\mathbf{x}) = x_3 - x_1^2 = 0$ 下最小化 $f(\mathbf{x}) = x_1 + x_2^2$。
       证明可行集是一条直线，求出极小值点，并证明两个约束梯度处处非零。证明没有乘子 $\nu_1, \nu_2$ 能在极小值点处满足
       $\nabla f + \nu_1 \nabla h_1 + \nu_2 \nabla h_2 = \mathbf{0}$。用另外两个等式约束描述同一条直线，使得乘子存在。约束资格是可行集的性质，还是描述它的函数的性质？
    1. 在 $\mathbb{R}$ 上于约束 $x^2 \le 0$ 下最小化 $f(x) = x$。求
       $p^\star$，并证明没有 $\lambda \ge 0$ 在极小值点处满足 KKT 驻点条件。LICQ 与 Slater 条件各哪个失效？分别解释原因。
    1. 在 $\mathbb{R}$ 上于约束 $-x \le 0$ 写两遍（$g_1(x) = g_2(x) = -x$）下最小化 $f(x) = x$。证明 LICQ 失效而 Slater 条件成立。求在极小值点处满足 KKT 条件的所有数对
       $(\lambda_1^\star, \lambda_2^\star)$。在放松的约束 $-x \le u_1$ 与
       $-x \le u_2$ 下计算最优值 $p^\star(u_1, u_2)$，并验证每个 KKT 数对都满足
       $p^\star(\mathbf{u}) \ge p^\star(\mathbf{0}) - \boldsymbol{\lambda}^{\star\top}\mathbf{u}$
       对所有 $\mathbf{u}$。$p^\star$ 在 $\mathbf{0}$ 处可微吗，什么取代了关系
       $\boldsymbol{\lambda}^\star = -\nabla p^\star(\mathbf{0})$？
   :exlabel:`ex_mdl-constrained-degenerate-constraints`

1. **投影不动点。** 对闭凸集 $C$，投影梯度下降 :eqref:`eq_mdl-opt-pgd` 的不动点就是约束驻点，与步长 $\eta > 0$ 无关。
    1. 令 $C = \{\mathbf{x} : \mathbf{x} \ge 0\}$。证明 $\mathbf{x}^\star$ 是不动点当且仅当对每个坐标 $i$，要么 $\partial f / \partial x_i (\mathbf{x}^\star) = 0$
       且 $x_i^\star \ge 0$，要么
       $\partial f / \partial x_i (\mathbf{x}^\star) > 0$ 且 $x_i^\star = 0$。
       证明这些条件正是约束 $-x_i \le 0$ 的 KKT 条件，并用
       $\nabla f(\mathbf{x}^\star)$ 表出乘子。
    1. 梯度裁剪更新
       $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\,\Pi_{B_c}(\nabla f(\mathbf{x}_k))$，
       其中 $B_c = \{\mathbf{z} : \|\mathbf{z}\| \le c\}$。求这一更新的不动点，并与投影到参数球
       $\{\mathbf{x} : \|\mathbf{x}\| \le r\}$ 的投影梯度下降的不动点比较。两个更新中哪一个在解一个约束问题？
    1. 二值权重把参数限制在非凸集
       $C = \{-1, 1\}$ 上，向 $C$ 投影则四舍五入到较近的元素（平局取 $1$）。令 $f(x) = \tfrac12 (x - a)^2$，$0 < a < 1$。对哪些步长 $x = 1$ 是
       :eqref:`eq_mdl-opt-pgd` 的不动点，哪些步长下 $x = -1$ 是？当 $\eta$ 超出两个范围时迭代点如何？哪个点在 $C$ 上最小化
       $f$？有没有哪个点对所有 $x \in C$ 满足
       $f'(x^\star)(x - x^\star) \ge 0$？对该集合而言不动点论证的哪一步失效？
    1. 在半空间上运行 PGD 代码格，取 $\eta = 2.2/1000$ 而非
       $0.0015$。投影是非扩张的；为什么运行仍然发散？收缩命题中的哪个因子超过了 $1$？
   :exlabel:`ex_mdl-constrained-projected-fixed-points`

1. [code] **Sparsemax 与 $\ell_1$ 球。** 函数 `project_simplex`
   计算单纯形投影 :eqref:`eq_mdl-opt-simplex`，即 sparsemax；其第一个输出是投影后的向量。
    1. 证明给每个分数加同一个常数不改变投影。把分数除以温度 $T > 0$，并设 $u_1 > u_2$ 为 $\mathbf{y}$ 的两个最大分量。证明 $\mathbf{y} / T$ 的投影恰在
       $T \le u_1 - u_2$ 时是 one-hot 的，并求 $T \to \infty$ 时的极限。对十个标准正态分数，画出 $\mathbf{y} / T$ 投影的非零分量个数随 $T$ 变化的曲线。
    1. 设 $S$ 是 $\mathbf{x}^\star$ 的支撑，并假设没有 $y_i$ 等于阈值 $\tau$。从
       :eqref:`eq_mdl-opt-simplex` 推导 Jacobian
       $\partial \mathbf{x}^\star / \partial \mathbf{y}$
       :cite:`Martins.Astudillo.2016`，并用中心有限差分核验。对长度为
       $n$ 的输入，sparsemax 的反向传播需要多少次算术运算？
    1. 证明到 $\ell_1$ 球
       $\{\mathbf{x} : \|\mathbf{x}\|_1 \le z\}$ 的投影保持 $\mathbf{y}$ 的符号，且当 $\|\mathbf{y}\|_1 > z$ 时等于
       $\mathrm{sign}(\mathbf{y}) \odot z\,\Pi_\Delta(|\mathbf{y}| / z)$
       :cite:`Duchi.Shalev-Shwartz.Singer.ea.2008`。用
       `project_simplex` 实现它。用变分不等式
       $(\mathbf{y} - \hat{\mathbf{x}})^\top(\mathbf{x} - \hat{\mathbf{x}}) \le 0$
       认证结果，在 $2n$ 个点 $\pm z\,\mathbf{e}_i$ 处检查。为什么这些点就够了？

1. **球面上的二阶条件。** ● 拉格朗日条件是一阶条件，无法区分极小值与鞍点。二阶检验必须考虑约束的曲率。
    1. 设 $f$ 与 $h$ 二次连续可微，并设 $\mathbf{x}^\star$ 以乘子 $\nu^\star$ 满足 :eqref:`eq_mdl-opt-lagrange-condition`。对 $\{h = 0\}$ 上满足 $\mathbf{x}(0) = \mathbf{x}^\star$ 与
       $\dot{\mathbf{x}}(0) = \mathbf{v}$ 的每条曲线 $\mathbf{x}(t)$，证明

       $$\left.\frac{d^2}{dt^2} f(\mathbf{x}(t))\right|_{t=0} = \mathbf{v}^\top \nabla^2_{\mathbf{x}} \mathcal{L}(\mathbf{x}^\star, \nu^\star)\, \mathbf{v},$$

       其中拉格朗日函数为 :eqref:`eq_mdl-opt-lagrangian-eq`。由此得出：在局部极小值点处，对每个切向方向 $\mathbf{v}$ 都有
       $\mathbf{v}^\top \nabla^2_{\mathbf{x}} \mathcal{L}\, \mathbf{v} \ge 0$。为什么仅 $f$ 的 Hessian 是这一检验的错误矩阵？反之，切空间上的正定性蕴含严格的局部极小
       （:citet:`Nocedal.Wright.2006`, chapter 12）。
    1. 设 $\mathbf{A}$ 对称、特征值互不相同
       $a_1 < a_2 < \cdots < a_n$、特征向量 $\mathbf{q}_1, \ldots, \mathbf{q}_n$ 为单位向量，并在约束
       $\mathbf{x}^\top \mathbf{x} = 1$ 下最小化
       $f(\mathbf{x}) = \mathbf{x}^\top \mathbf{A} \mathbf{x}$。证明拉格朗日点为
       $\pm \mathbf{q}_i$ 且 $\nu^\star = -a_i$，并求
       $\nabla^2_{\mathbf{x}} \mathcal{L}$ 在 $\mathbf{q}_i$ 处切空间上的特征值。哪些拉格朗日点是局部极小，哪些是局部极大，哪些是鞍点？$\mathbf{q}_i$ 有多少个独立的下降方向？
    1. 向球面投影的投影梯度下降
       $\mathbf{x} \leftarrow (\mathbf{x} - \eta \nabla f(\mathbf{x})) / \|\mathbf{x} - \eta \nabla f(\mathbf{x})\|$
       是向非凸集投影。证明对这个 $f$ 它就是 $\mathbf{I} - 2\eta \mathbf{A}$ 的幂迭代。设 $a_1 + a_n > 0$。从随机起点出发，迭代点 $\mathbf{x}_k$ 与数值
       $f(\mathbf{x}_k)$ 如何变化？答案如何依赖于 $\eta > 0$？

1. **分块软阈值（组 lasso）。** 作用在整个向量上的惩罚
   $\lambda\|\mathbf{w}\|_2$ 只在 $\mathbf{w} = \mathbf{0}$ 处拐折。其次梯度在 $\mathbf{w} \neq \mathbf{0}$ 时为 $\mathbf{w}/\|\mathbf{w}\|$，在 $\mathbf{0}$ 处为单位球中的每个向量（乘以 $\lambda$）。
    1. 证明
       $\mathrm{prox}_{\lambda\|\cdot\|_2}(\mathbf{z}) = \max\left(0,\; 1 - \lambda/\|\mathbf{z}\|\right)\mathbf{z}$。
    1. 将其零模式与逐坐标的软阈值 :eqref:`eq_mdl-opt-soft-threshold` 比较。块 prox 何时恰好返回
       $\mathbf{0}$，它能把一个块里的单个坐标置零吗？
    1. 惩罚 $\lambda\sum_u\|\mathbf{w}_u\|_2$ 对网络中隐藏单元 $u$ 的输出权重向量 $\mathbf{w}_u$ 求和，它对网络有什么作用？
    1. [code] 对 $\mathbf{z} = (0.3, 0.4)$ 与 $\mathbf{z} = (3, 4)$、$\lambda = 1$，用二维网格上的暴力最小化核验 (a)。
       答案是 $\mathbf{0}$ 与 $(2.4, 3.2)$；$(2.4, 3.2)$ 曾在本节的哪里出现过？
   :exlabel:`ex_mdl-constrained-group-lasso-prox`

1. **Moreau 分解。** ● $\psi$ 的*凸共轭*是
   $\psi^*(\mathbf{y}) = \sup_{\mathbf{x}}\left(\mathbf{y}^\top\mathbf{x} - \psi(\mathbf{x})\right)$。
   对正常闭凸的 $\psi$，两个事实把它与邻近算子 :eqref:`eq_mdl-opt-prox` 联系起来：$\mathbf{x} = \mathrm{prox}_\psi(\mathbf{z})$ 当且仅当 $\mathbf{z} - \mathbf{x} \in \partial \psi(\mathbf{x})$（次梯度集合），且 $\mathbf{y} \in \partial \psi(\mathbf{x})$
   当且仅当 $\mathbf{x} \in \partial \psi^*(\mathbf{y})$
   :cite:`Parikh.Boyd.2014`。
    1. 推导 Moreau 分解
       $\mathbf{z} = \mathrm{prox}_\psi(\mathbf{z}) + \mathrm{prox}_{\psi^*}(\mathbf{z})$。
    1. $\psi = \lambda\|\cdot\|_1$ 的共轭是盒子
       $\{\mathbf{y} : \|\mathbf{y}\|_\infty \le \lambda\}$ 的指示函数。证明该分解把软阈值
       :eqref:`eq_mdl-opt-soft-threshold` 写成 $\mathbf{z}$ 减去 $\mathbf{z}$ 的一个裁剪副本。
    1. $\psi = \lambda\|\cdot\|_2$ 的共轭是半径 $\lambda$ 的 $\ell_2$ 球的指示函数，其 prox 是到球的投影，即梯度裁剪的 clip-by-norm 映射。用该分解从裁剪公式恢复组 lasso 练习的分块软阈值公式。取 $\mathbf{z} = (3, 4)$
       与 $\lambda = 1$，本节中哪两个向量相加等于 $\mathbf{z}$？
   :exlabel:`ex_mdl-convexity-moreau-decomposition`

1. [code] **加速邻近梯度。** ● FISTA
   :cite:`Beck.Teboulle.2009` 在 ISTA 更新
   :eqref:`eq_mdl-opt-ista` 上为 $F = s + \psi$ 加入动量。取
   $\mathbf{v}_1 = \mathbf{x}_0$ 与 $t_1 = 1$，对 $k \ge 1$ 迭代

   $$\begin{aligned}\mathbf{x}_k &= \mathrm{prox}_{\eta \psi}\bigl(\mathbf{v}_k - \eta \nabla s(\mathbf{v}_k)\bigr), \\ t_{k+1} &= \tfrac12\Bigl(1 + \sqrt{1 + 4t_k^2}\Bigr), \\ \mathbf{v}_{k+1} &= \mathbf{x}_k + \frac{t_k - 1}{t_{k+1}}\,(\mathbf{x}_k - \mathbf{x}_{k-1}).\end{aligned}$$

   取 $\eta = 1/L$ 时，其目标间隙满足
   $F(\mathbf{x}_k) - F^\star \le 2L\|\mathbf{x}_0 - \mathbf{x}^\star\|^2/(k+1)^2$，
   而 ISTA 为 $O(1/k)$。
    1. 证明 prox 非扩张，即
       $\|\mathrm{prox}_{\eta\psi}(\mathbf{u}) - \mathrm{prox}_{\eta\psi}(\mathbf{v})\| \le \|\mathbf{u} - \mathbf{v}\|$，
       办法是把刻画
       $\mathrm{prox}_{\eta\psi}(\mathbf{u})$ 与
       $\mathrm{prox}_{\eta\psi}(\mathbf{v})$ 的两条次梯度不等式相加，一如投影情形的证明。
    1. 在同一 lasso 上把 FISTA 加入 ISTA 代码格，在对数坐标上画出两种方法 100 步内的
       $F(\mathbf{x}_k) - F^\star$，其中 $F^\star$ 取自 $10^4$ 步 ISTA。10 步后哪种方法领先，30 步后呢？用 PGD 收缩命题与 (a) 解释 ISTA 的直线。
    1. $F(\mathbf{x}_k)$ 沿 FISTA 迭代点单调吗？
    1. 把 $\mathbf{A}$ 换成 $30 \times 100$ 的高斯矩阵，植入同样的三个非零系数，并让两种方法各跑 1000 步。在哪个 $k$ 范围内 FISTA 领先？既然 $\mathbf{A}^\top\mathbf{A}$ 奇异，为什么 ISTA 仍以一个快速的线性阶段收尾？
   :exlabel:`ex_mdl-convexity-accelerated-proximal-gradient`

[Discussions](https://d2l.discourse.group/t/36831)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §35.6]{.kicker}

约束优化<br>**Lagrange multipliers · KKT conditions · Euclidean & simplex projections · proximal operators & ISTA · coordinate descent**
:::
:::

::: {.slide title="当最优点处梯度非零时"}
[Motivation]{.kicker}

::: {.cols .vc}
::: {.col}
把 $\mathbf{y} = (3, 4)$ 投影到单位圆盘 $g(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|_2^2 - 1) \le 0$ 上，即最小化 $f(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{y}\|_2^2$：

$$\nabla f(\mathbf{x}^\star) + 4\,\nabla g(\mathbf{x}^\star) = (-2.4, -3.2) + 4(0.6, 0.8) = \mathbf{0}$$

- **在 $\mathbf{x}^\star = (0.6, 0.8)$ 处梯度非零：** $\nabla f(\mathbf{x}^\star) = (-2.4, -3.2) \neq \mathbf{0}$。
- **力的平衡：** 没有可行移动能降低 $f$，因为朝外的边界法向 $\nabla g(\mathbf{x}^\star)$ 以乘子 $\lambda^\star = 4$ 向内反推。
:::

::: {.col .fig}
@fig:ch35-opt-boundary-force-balance
:::
:::
:::

::: {.slide title="等式约束与水平集的相切"}
[Lagrange Multipliers]{.kicker}

::: {.cols .vc}
::: {.col}
考虑在等值面 $h(\mathbf{x}) = 0$（如单位圆 $h(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|^2 - 1) = 0$）上最小化可微目标 $f(\mathbf{x})$：

- **横穿的水平集不可能最优：** 若 $f$ 的某个水平集横穿 $\{h = 0\}$，则 $\nabla f$ 有切于该面的非零分量，从而提供可行的下降方向。
- **相切条件：** 在任何 $\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$ 的局部极值点 $\mathbf{x}^\star$ 处，$f$ 的水平集与 $\{h = 0\}$ 相切，因此两者的法向量平行：
  $$\nabla f(\mathbf{x}^\star) + \nu^\star\,\nabla h(\mathbf{x}^\star) = \mathbf{0}$$
:::

::: {.col .fig}
@fig:mdl-opt-lagrange-tangency
:::
:::
:::

::: {.slide title="拉格朗日函数与圆上的驻点性"}
[Lagrange Multipliers]{.kicker}

我们把两个要求——法向量平行与可行性 $h(\mathbf{x}) = 0$——打包成单个函数 $(\mathbf{x}, \nu)$，即**拉格朗日函数**：

$$\mathcal{L}(\mathbf{x}, \nu) = f(\mathbf{x}) + \nu\,h(\mathbf{x}) \implies \nabla_{\mathbf{x}}\mathcal{L} = \nabla f(\mathbf{x}) + \nu\,\nabla h(\mathbf{x}) = \mathbf{0}, \qquad \frac{\partial\mathcal{L}}{\partial\nu} = h(\mathbf{x}) = 0$$

- **求解单位圆问题（$\mathbf{y} = (3, 4)$）：**
  1. 驻点性 $\nabla_{\mathbf{x}}\mathcal{L} = (\mathbf{x} - \mathbf{y}) + \nu\mathbf{x} = \mathbf{0}$ 把 $\mathbf{x} = \frac{\mathbf{y}}{1 + \nu}$ 放在过 $\mathbf{y}$ 的射线上。
  2. 可行性 $\|\mathbf{x}\|_2 = 1$ 要求 $|1 + \nu| = \|\mathbf{y}\|_2 = 5$，给出两个解：
     - **$\nu^\star = +4$：** $\mathbf{x}^\star = (0.6, 0.8)$，距 $\mathbf{y}$ 为 $4$（$f = 8$，**全局极小值**）。
     - **$\nu = -6$：** $\mathbf{x} = (-0.6, -0.8)$，距 $\mathbf{y}$ 为 $6$（$f = 18$，**全局最大值**）。
- **为什么 $\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$ 要紧：** 在 $\min x_1$ 受约束 $h(x_1, x_2) = x_1^2 + x_2^2 = 0$ 时，唯一可行点 $\mathbf{0}$ 处 $\nabla f(\mathbf{0}) = (1, 0)$ 而 $\nabla h(\mathbf{0}) = \mathbf{0}$，因此不存在乘子 $\nu$。
:::

::: {.slide title="超平面上的最近点与影子价格"}
[Lagrange Multipliers]{.kicker}

::: {.cols .vc}
::: {.col}
在超平面 $h(\mathbf{x}) = \mathbf{a}^\top\mathbf{x} - b = 0$ 上最小化 $f(\mathbf{x}) = \tfrac12\|\mathbf{x}\|_2^2$ 给出 $\mathbf{x} = -\nu\mathbf{a}$，以及

$$\nu^\star = -\frac{b}{\|\mathbf{a}\|^2}, \qquad \mathbf{x}^\star = \frac{b}{\|\mathbf{a}\|^2}\,\mathbf{a}, \qquad p^\star(b) = \frac{b^2}{2\|\mathbf{a}\|^2}$$

- **影子价格：** 把 $p^\star(b)$ 对阈值 $b$ 求导揭示 $\frac{\partial p^\star(b)}{\partial b} = -\nu^\star$。
:::

::: {.col .fig}
@fig:ch35-opt-hyperplane-shadow-price
:::
:::
:::

::: {.slide title="不等式约束：有效之墙与无效之墙"}
[Inequality Constraints]{.kicker}

::: {.cols .vc}
::: {.col}
在实心球 $g(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|_2^2 - r^2) \le 0$ 上最小化 $\tfrac12\|\mathbf{x} - \mathbf{y}\|_2^2$ 分为两种情形：

$$\mathbf{x}^\star = \frac{\mathbf{y}}{\max\big(1,\, \|\mathbf{y}\|/r\big)}, \qquad \lambda^\star = \max\!\left(0,\, \frac{\|\mathbf{y}\|}{r} - 1\right)$$

- **无效（$g(\mathbf{x}^\star) < 0$，$\|\mathbf{y}\| < r$）：** $\mathbf{x}^\star = \mathbf{y}$ 落在球内，且 $\lambda^\star = 0$。
- **有效（$g(\mathbf{x}^\star) = 0$，$\|\mathbf{y}\| \ge r$）：** $\mathbf{x}^\star = r\mathbf{y}/\|\mathbf{y}\|$ 落在边界球面上，且 $\lambda^\star \ge 0$。
:::

::: {.col .fig}
@fig:ch35-opt-active-vs-inactive-ball
:::
:::
:::

::: {.slide title="在梯度裁剪中验证力的平衡"}
[Inequality Constraints]{.kicker}

取 $\mathbf{y} = (3, 4)$、半径 $r = 1$，有效约束公式给出 $\lambda^\star = 5/1 - 1 = 4$ 与 $\mathbf{x}^\star = (0.6, 0.8)$：

@!mdl-constrained-optimization-duality-active-and-inactive-constraints

::: {.d2l-note .rule}
**为什么不等式乘子必须非负（$\lambda^\star \ge 0$）：** 由于 $\nabla g(\mathbf{x}^\star)$ 从可行集 $\{g \le 0\}$ 指向*外部*，驻点性 $-\nabla f(\mathbf{x}^\star) = \lambda^\star \nabla g(\mathbf{x}^\star)$ 配上 $\lambda^\star \ge 0$ 保证下坡方向 $-\nabla f$ 向外拉入墙中。若 $\lambda^\star < 0$，$-\nabla f$ 将指向*内部*，踏进内部就能降低 $f$。
:::
:::

::: {.slide title="四条 Karush–Kuhn–Tucker（KKT）条件"}
[KKT Conditions]{.kicker}

::: {.cols .vc}
::: {.col}
在约束 $g_i(\mathbf{x}) \le 0$ 与 $h_j(\mathbf{x}) = 0$ 下考虑 $\min_{\mathbf{x}} f(\mathbf{x})$，构造 $\mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu}) = f(\mathbf{x}) + \sum_i \lambda_i g_i(\mathbf{x}) + \sum_j \nu_j h_j(\mathbf{x})$：

$$\nabla f(\mathbf{x}^\star) + \sum_{i=1}^m \lambda_i^\star\nabla g_i(\mathbf{x}^\star) + \sum_{j=1}^p \nu_j^\star\nabla h_j(\mathbf{x}^\star) = \mathbf{0}$$

- **可行性：** 原始（$g_i(\mathbf{x}^\star) \le 0, h_j(\mathbf{x}^\star) = 0$）与对偶（$\lambda_i^\star \ge 0$）。
- **互补松弛：** $\lambda_i^\star g_i(\mathbf{x}^\star) = 0$ 对每个 $i$（无效之墙不施力）。
:::

::: {.col .fig}
@fig:ch35-opt-kkt-four-conditions
:::
:::
:::

::: {.slide title="有效约束的法锥几何"}
[KKT Conditions]{.kicker}

::: {.cols .vc}
::: {.col}
由互补松弛，无效约束（$g_i(\mathbf{x}^\star) < 0$）的 $\lambda_i^\star = 0$，从驻点性和中消失。设 $\mathcal{A}(\mathbf{x}^\star) = \{i : g_i(\mathbf{x}^\star) = 0\}$ 为有效集，且 $\lambda_i^\star \ge 0$：

$$-\nabla f(\mathbf{x}^\star) = \sum_{i \in \mathcal{A}(\mathbf{x}^\star)} \lambda_i^\star\,\nabla g_i(\mathbf{x}^\star)$$

- **法锥：** 在最优点处，最速下降方向 $-\nabla f(\mathbf{x}^\star)$ 必落在有效之墙的外法向量 $\nabla g_i(\mathbf{x}^\star)$ 张成的凸锥之内。
- **非凸告诫：** 在 $\min_{x \in [-1, 1]} -x^2$ 上，内点 $x = 0$ 以 $\lambda_1 = \lambda_2 = 0$ 满足全部四条 KKT 条件，然而 $x = 0$ 是全局*最大值点*。
:::

::: {.col .fig}
@fig:mdl-opt-kkt-active-set
:::
:::
:::

::: {.slide title="约束资格：LICQ 与 Slater 法则"}
[KKT Necessity & Sufficiency]{.kicker}

两个正则性条件保证每个局部极小值点都是 KKT 点（防止约束梯度坍缩的退化边界尖点）：

- **1. 线性无关约束资格（LICQ —— 一般光滑问题）：**
  所有有效不等式与所有等式在 $\mathbf{x}^\star$ 处的梯度，
  $$\big\{\nabla g_i(\mathbf{x}^\star) : i \in \mathcal{A}(\mathbf{x}^\star)\big\} \cup \big\{\nabla h_j(\mathbf{x}^\star) : j = 1, \ldots, p\big\},$$
  线性无关。
- **2. Slater 条件（凸问题 —— $f, g_i$ 凸，$h_j$ 仿射）：**
  存在单个严格可行点 $\bar{\mathbf{x}}$ 满足：
  $$g_i(\bar{\mathbf{x}}) < 0 \;\text{ (for all non-affine } g_i\text{)}, \qquad g_i(\bar{\mathbf{x}}) \le 0 \;\text{ (for affine } g_i\text{)}, \qquad h_j(\bar{\mathbf{x}}) = 0 \;\forall\,j$$
  检查 Slater 条件只需找到一个内点（例如对任何半径 $r > 0$ 的范数球取 $\bar{\mathbf{x}} = \mathbf{0}$），无需预知 $\mathbf{x}^\star$。
:::

::: {.slide title="证明凸性下 KKT 的充分性"}
[KKT Necessity & Sufficiency]{.kicker}

对凸问题（$f$ 与 $g_i$ 凸且可微，$h_j$ 仿射），KKT 条件**总是**全局最优的充分条件——完全不需要约束资格：

- **命题：** 若 $(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ 在凸问题上满足 KKT 条件，则对每个可行 $\mathbf{x}$ 有 $f(\mathbf{x}^\star) \le f(\mathbf{x})$。
- **三行证明：**
  1. 固定 KKT 乘子并考虑 $\varphi(\mathbf{x}) = \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star) = f(\mathbf{x}) + \sum_i \lambda_i^\star g_i(\mathbf{x}) + \sum_j \nu_j^\star h_j(\mathbf{x})$。由于 $\lambda_i^\star \ge 0$，$\varphi(\mathbf{x})$ 是凸函数的非负加权和再加上仿射函数，故 $\varphi$ 在 $\mathbb{R}^n$ 上凸。
  2. 由 KKT 驻点性，$\nabla\varphi(\mathbf{x}^\star) = \mathbf{0}$，于是 $\mathbf{x}^\star$ 是 $\varphi$ 的无约束全局极小值点：对所有 $\mathbf{x} \in \mathbb{R}^n$ 有 $\varphi(\mathbf{x}) \ge \varphi(\mathbf{x}^\star)$。
  3. 对任何可行的 $\mathbf{x}$（$g_i(\mathbf{x}) \le 0, h_j(\mathbf{x}) = 0$），互补松弛（$\lambda_i^\star g_i(\mathbf{x}^\star) = 0$）给出：
     $$f(\mathbf{x}) \ge f(\mathbf{x}) + \sum_{i=1}^m \lambda_i^\star g_i(\mathbf{x}) + \sum_{j=1}^p \nu_j^\star h_j(\mathbf{x}) = \varphi(\mathbf{x}) \ge \varphi(\mathbf{x}^\star) = f(\mathbf{x}^\star)$$
:::

::: {.slide title="到闭凸集的欧氏投影"}
[Projections]{.kicker}

对任何非空闭凸集 $C \subseteq \mathbb{R}^n$，**欧氏投影** $\Pi_C(\mathbf{y})$ 把 $\mathbf{y} \in \mathbb{R}^n$ 映到 $C$ 中唯一的最近点：

$$\Pi_C(\mathbf{y}) = \mathop{\mathrm{argmin}}_{\mathbf{x} \in C}\;\tfrac12\|\mathbf{x} - \mathbf{y}\|_2^2$$

- **存在与唯一：** 把 $C$ 与围绕 $\mathbf{y}$ 的闭球相交得到一个紧集（由连续性保证存在性），而 $\tfrac12\|\mathbf{x} - \mathbf{y}\|^2$ 的 $1$-强凸性保证唯一性。
- **基本投影的闭式字典：**
  - *欧氏球 $\{ \|\mathbf{x}\|_2 \le r \}$：* $\Pi_C(\mathbf{y}) = \frac{\mathbf{y}}{\max(1,\, \|\mathbf{y}\|_2 / r)}$。
  - *轴对齐盒子 $[a_i, b_i]$：* $\Pi_C(\mathbf{y})_i = \min\big(b_i, \max(a_i, y_i)\big)$（逐坐标裁剪）。
  - *半空间 $\{ \mathbf{a}^\top\mathbf{x} \ge b \}$：* $\Pi_C(\mathbf{y}) = \mathbf{y} + \frac{\max(0,\, b - \mathbf{a}^\top\mathbf{y})}{\|\mathbf{a}\|_2^2}\,\mathbf{a}$。
:::

::: {.slide title="钝角变分不等式"}
[Projections]{.kicker}

::: {.cols .vc}
::: {.col}
点 $\hat{\mathbf{x}} \in C$ 是投影 $\Pi_C(\mathbf{y})$ 当且仅当残差向量 $\mathbf{y} - \hat{\mathbf{x}}$ 与伸入 $C$ 的每条可行弦 $\mathbf{x} - \hat{\mathbf{x}}$（$\forall\,\mathbf{x} \in C$）都成至少 $90^\circ$ 的钝角（或直角）：

$$\big(\mathbf{y} - \Pi_C(\mathbf{y})\big)^\top\big(\mathbf{x} - \Pi_C(\mathbf{y})\big) \le 0$$

- **必要性：** 沿 $(1-\theta)\hat{\mathbf{x}} + \theta\mathbf{x} \in C$ 移动不能降低 $\varphi(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{y}\|^2$，故 $\nabla\varphi(\hat{\mathbf{x}})^\top(\mathbf{x} - \hat{\mathbf{x}}) = (\hat{\mathbf{x}} - \mathbf{y})^\top(\mathbf{x} - \hat{\mathbf{x}}) \ge 0$。
- **充分性：** 由凸 $\varphi$ 的切线上界，$\varphi(\mathbf{x}) \ge \varphi(\hat{\mathbf{x}}) + (\hat{\mathbf{x}} - \mathbf{y})^\top(\mathbf{x} - \hat{\mathbf{x}}) \ge \varphi(\hat{\mathbf{x}})$。
:::

::: {.col .fig}
@fig:mdl-opt-projection-inequality
:::
:::
:::

::: {.slide title="证明投影是非扩张的"}
[Projections]{.kicker}

::: {.cols .vc}
::: {.col}
把两点投影到闭凸集 $C$ 上从不增大它们之间的欧氏距离：

$$\|\Pi_C(\mathbf{x}) - \Pi_C(\mathbf{y})\|_2 \le \|\mathbf{x} - \mathbf{y}\|_2$$

- **三行证明：** 把钝角不等式 $(\mathbf{x} - \mathbf{u})^\top(\mathbf{v} - \mathbf{u}) \le 0$ 与 $(\mathbf{y} - \mathbf{v})^\top(\mathbf{u} - \mathbf{v}) \le 0$（其中 $\mathbf{u} = \Pi_C(\mathbf{x}), \mathbf{v} = \Pi_C(\mathbf{y})$）相加得到 $\|\mathbf{u} - \mathbf{v}\|_2^2 \le (\mathbf{x} - \mathbf{y})^\top(\mathbf{u} - \mathbf{v})$，再应用 Cauchy–Schwarz。
:::

::: {.col .fig}
@fig:ch35-opt-projection-nonexpansive
:::
:::
:::

::: {.slide title="投影梯度下降与不动点"}
[Projected Gradient Descent]{.kicker}

::: {.cols .vc}
::: {.col}
**投影梯度下降（PGD）**交替进行梯度步与到 $C$ 的欧氏投影：

$$\mathbf{x}_{k+1} = \Pi_C\big(\mathbf{x}_k - \eta\,\nabla f(\mathbf{x}_k)\big)$$

- **不动点证书：** $\mathbf{x}^\star = \Pi_C(\mathbf{x}^\star - \eta\nabla f(\mathbf{x}^\star))$ 当且仅当 $\nabla f(\mathbf{x}^\star)^\top(\mathbf{x} - \mathbf{x}^\star) \ge 0$ 对所有 $\mathbf{x} \in C$（没有可行的下降方向；$f$ 凸时即为全局最优）。
:::

::: {.col .fig}
@fig:ch35-opt-pgd-step-cycle
:::
:::
:::

::: {.slide title="为什么 PGD 收缩得和无约束 GD 一样快"}
[Projected Gradient Descent]{.kicker}

在每次梯度更新后加一步投影会拖慢收敛吗？在 $\mu$-强凸、$L$-光滑的函数上（$\mu\mathbf{I} \preceq \nabla^2 f(\mathbf{x}) \preceq L\mathbf{I}$），非扩张性保证与无约束梯度下降*完全相同*的最坏情形收缩因子 $\rho = \max(|1 - \eta\mu|, |1 - \eta L|)$：

- **第 1 步：把 $\mathbf{x}^\star$ 写成不动点：** $\mathbf{x}^\star = \Pi_C\big(\mathbf{x}^\star - \eta\nabla f(\mathbf{x}^\star)\big)$。
- **第 2 步：借非扩张性剥掉 $\Pi_C$：**
  $$\|\mathbf{x}_{k+1} - \mathbf{x}^\star\| = \big\|\Pi_C(\mathbf{x}_k - \eta\nabla f(\mathbf{x}_k)) - \Pi_C(\mathbf{x}^\star - \eta\nabla f(\mathbf{x}^\star))\big\| \le \big\|(\mathbf{x}_k - \mathbf{x}^\star) - \eta\big(\nabla f(\mathbf{x}_k) - \nabla f(\mathbf{x}^\star)\big)\big\|$$
- **第 3 步：应用微积分基本定理：** 取 $\bar{\mathbf{H}} = \int_0^1 \nabla^2 f(\mathbf{x}^\star + t(\mathbf{x}_k - \mathbf{x}^\star))\,dt$（$\mu\mathbf{I} \preceq \bar{\mathbf{H}} \preceq L\mathbf{I}$），
  $$\|\mathbf{x}_{k+1} - \mathbf{x}^\star\| \le \big\|(\mathbf{I} - \eta\bar{\mathbf{H}})(\mathbf{x}_k - \mathbf{x}^\star)\big\| \le \max\big(|1 - \eta\mu|,\, |1 - \eta L|\big)\,\|\mathbf{x}_k - \mathbf{x}^\star\|$$
:::

::: {.slide title="κ = 1000 谷上的两阶段 PGD 动力学"}
[Projected Gradient Descent]{.kicker}

在半空间 $x_1 + x_2 \ge 1$（$\mathbf{x}^\star = (\frac{1000}{1001}, \frac{1}{1001})$，$\lambda^\star = \frac{1000}{1001}$）上，从 $(3, 4)$ 出发以 $\eta = 1.5 \times 10^{-3}$ 用 PGD 最小化 $f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$：

@!mdl-constrained-optimization-duality-projected-gradient-descent

- **为什么是 $738$ 步而非 $10{,}200$ 步？** 投影的第一步之后，迭代点以慢速率 $1 - \eta = 0.9985$ 在内部漂移，直到第 $732$ 步。一旦在第 $733$ 步撞上边界线 $x_1 + x_2 = 1$，沿该直线的受限二次函数曲率为 $500.5$，每步以 $1 - 500.5\eta = 0.249$ 收缩。
:::

::: {.slide title="向概率单纯形投影（Sparsemax）"}
[Simplex Projection]{.kicker}

::: {.cols .vc}
::: {.col}
把分数向量 $\mathbf{y} \in \mathbb{R}^n$ 投影到概率单纯形 $\Delta = \{\mathbf{x} \succeq \mathbf{0} : \mathbf{1}^\top\mathbf{x} = 1\}$ 上，即解 $\min_{\mathbf{x} \in \Delta}\tfrac12\|\mathbf{x} - \mathbf{y}\|^2$：

- **KKT 驻点性与松弛性：** 在 $\sum_i x_i = 1$ 上取乘子 $\tau$、在 $-x_i \le 0$ 上取 $\lambda_i \ge 0$，驻点性 $x_i - y_i + \tau - \lambda_i = 0$ 与 $\lambda_i x_i = 0$ 合并为 $x_i^\star = \max(y_i - \tau,\, 0)$，其中 $\tau$ 由和为一预算唯一确定：
  $$\sum_{i=1}^n \max(y_i - \tau,\, 0) = 1$$
- **精确的 $O(n\log n)$ 排序加阈值：** 排序 $u_1 \ge \cdots \ge u_n$，构造 $\tau_k = \frac{1}{k}\big(\sum_{j=1}^k u_j - 1\big)$，选使 $u_k > \tau_k$ 的最大 $k$。
:::

::: {.col .fig}
@fig:mdl-opt-simplex-threshold
:::
:::
:::

::: {.slide title="用顶点检验认证单纯形投影"}
[Simplex Projection]{.kicker}

由于 $x_i(\tau) = \max(y_i - \tau, 0)$ 与 $\lambda_i(\tau) = \max(0, \tau - y_i)$ 对*任何*标量 $\tau$ 都满足驻点性、对偶可行性与互补松弛，仅检查这三条 KKT 残差可能被错误的 $\tau$ 欺骗：

@!constrained-simplex-projection

- 只有和为一预算 $\sum_i x_i = 1$ 与在 $n$ 个单纯形顶点 $\mathbf{e}_i$ 处检验的钝角证书 $\max_{1 \le i \le n}(\mathbf{y} - \mathbf{x}^\star)^\top(\mathbf{e}_i - \mathbf{x}^\star) \le 0$，才能认证 $\mathbf{x}^\star = \Pi_\Delta(\mathbf{y})$。
:::

::: {.slide title="为什么次梯度下降产生不出稀疏性"}
[Proximal Operators]{.kicker}

**lasso** 最小化 $F(\mathbf{w}) = \tfrac12\|\mathbf{A}\mathbf{w} - \mathbf{b}\|_2^2 + \lambda\|\mathbf{w}\|_1$（$\mathbf{A} \in \mathbb{R}^{100 \times 8}$，$5$ 个植入的零权重，$\lambda = 3$）。若以 $\eta = 1/L$ 运行次梯度下降 $\mathbf{w}_{k+1} = \mathbf{w}_k - \eta\big(\mathbf{A}^\top(\mathbf{A}\mathbf{w}_k - \mathbf{b}) + \lambda\,\mathrm{sign}(\mathbf{w}_k)\big)$ 会怎样？

@!mdl-constrained-optimization-duality-soft-thresholding-and-the-proximal-operator-2

::: {.d2l-note .warn}
**为什么次梯度步在零附近振颤：** 在植入的零坐标处，光滑梯度的幅值 $< \lambda$，于是次梯度的踢动 $\pm\eta\lambda$ 压过它，几乎每步都翻转该坐标的符号，留下 $0$ 个精确零。
:::
:::

::: {.slide title="软阈值与邻近算子"}
[Proximal Operators]{.kicker}

::: {.cols .vc}
::: {.col}
**邻近算子**在最小化非光滑凸惩罚 $\psi(\mathbf{x})$ 与被二次缰绳拴在 $\mathbf{z}$ 附近之间做权衡：

$$\mathrm{prox}_\psi(\mathbf{z}) = \mathop{\mathrm{argmin}}_{\mathbf{x} \in \mathbb{R}^d}\left(\psi(\mathbf{x}) + \tfrac12\|\mathbf{x} - \mathbf{z}\|_2^2\right)$$

- **一维软阈值（$\psi(x) = \lambda|x|$）：** 由 Fermat 法则 $0 \in \lambda\partial|x| + (x - z)$，$\mathrm{prox}_{\lambda|\cdot|}(z) = \mathrm{sign}(z)\max(|z| - \lambda, 0)$，对 $|z| \le \lambda$ 有精确为零的**死区**。
:::

::: {.col .fig}
@fig:ch35-opt-soft-thresholding-prox
:::
:::
:::

::: {.slide title="邻近梯度下降（ISTA）恢复精确零"}
[Proximal Operators]{.kicker}

对复合目标 $F(\mathbf{w}) = s(\mathbf{w}) + \psi(\mathbf{w})$（$s$ 凸且 $L$-光滑，$\psi$ 正常闭凸），**邻近梯度下降**最小化 $s$ 的 $L$-光滑二次上界加上*精确的*惩罚 $\psi$：

$$\mathbf{w}_{k+1} = \mathrm{prox}_{\eta\psi}\big(\mathbf{w}_k - \eta\,\nabla s(\mathbf{w}_k)\big)$$

@!convexity-prox-ista

- 当 $\psi(\mathbf{w}) = \lambda\|\mathbf{w}\|_1$ 时，这一更新就是 **ISTA**（迭代收缩阈值算法）：其死区 $[-\eta\lambda, \eta\lambda]$ 恰好吸收次梯度下降的振颤幅值，干净地恢复全部 $5$ 个植入的零。
:::

::: {.slide title="lasso 上的循环坐标下降"}
[Coordinate Descent]{.kicker}

::: {.cols .vc}
::: {.col}
由于 $\|\mathbf{w}\|_1 = \sum_{j=1}^d |w_j|$ 在坐标间可分离，沿单个权重 $w_j$ 最小化 lasso（取部分残差 $\mathbf{r}_{-j} = \mathbf{b} - \sum_{i \neq j}\mathbf{a}_i w_i$ 与相关 $c_j = \mathbf{a}_j^\top\mathbf{r}_{-j}$）具有精确的闭式解：

$$w_j \leftarrow \frac{\mathrm{sign}(c_j)\,\max(|c_j| - \lambda,\, 0)}{\|\mathbf{a}_j\|_2^2}$$

- **为什么坐标扫描胜过 ISTA：** 每个坐标步用的是自己的单列曲率 $L_j = \|\mathbf{a}_j\|_2^2 \approx 100$，而非全局特征值上限 $L = \lambda_{\max}(\mathbf{A}^\top\mathbf{A}) \approx 160$，$4$–$6$ 遍就到达 $10^{-8}$，而 ISTA 需要 $12$–$25$ 步。
:::

::: {.col .fig}
@!mdl-convexity-coordinate-descent
:::
:::
:::

::: {.slide title="概念检验：KKT、单纯形投影与 Prox"}
[Concept Check]{.kicker}

用 KKT 与邻近规则完成以下三个计算：

1. 把 $\mathbf{y}_1 = (1.5, 2.0)$ 与 $\mathbf{y}_2 = (0.3, 0.4)$ 投影到单位圆盘 $g(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|_2^2 - 1) \le 0$ 上。各自的最优点 $\mathbf{x}^\star$ 与 KKT 乘子 $\lambda^\star$ 是什么？
2. 把分数向量 $\mathbf{y} = (0.9, 0.5, -0.2)$ 投影到概率单纯形 $\Delta$ 上：哪些坐标存活（$k$），阈值 $\tau$ 是多少，$\Pi_\Delta(\mathbf{y})$ 是什么？
3. 取 $\lambda = 0.7$，在 $z = 0.5$ 与 $z = -2.0$ 处求软阈值算子 $\mathrm{prox}_{\lambda|\cdot|}(z)$ 的值。

::: {.d2l-note .fragment .fade-up}
**答案：** **(1)** $\|\mathbf{y}_1\|_2 = 2.5 > 1$（有效）：$\lambda^\star = 2.5 - 1 = \mathbf{1.5}$，$\mathbf{x}^\star = \mathbf{y}_1 / 2.5 = \mathbf{(0.6, 0.8)}$。$\|\mathbf{y}_2\|_2 = 0.5 < 1$（无效）：$\lambda^\star = \mathbf{0}$，$\mathbf{x}^\star = \mathbf{(0.3, 0.4)}$。**(2)** 候选阈值 $\tau_k = (\sum_{j \le k} y_j - 1)/k$：$\tau_1 = -0.1 < 0.9$（合法），$\tau_2 = (1.4 - 1)/2 = 0.2 < 0.5$（合法），$\tau_3 = 0.2/3 \approx 0.067 \not< -0.2$（不合法）。于是 $k = 2$，$\tau = \mathbf{0.2}$，$\Pi_\Delta(\mathbf{y}) = \mathbf{(0.7, 0.3, 0.0)}$。**(3)** 在 $z = 0.5$ 处，$|0.5| \le 0.7$ 落在死区内，故 $\mathrm{prox}_{0.7|\cdot|}(0.5) = \mathbf{0}$。在 $z = -2.0$ 处，$\mathrm{prox}_{0.7|\cdot|}(-2.0) = -(2.0 - 0.7) = \mathbf{-1.3}$。
:::
:::

::: {.slide title="小结：约束优化与算子"}
[Key Takeaways]{.kicker}

| 问题 / 方法 | 数学条件 / 更新 | 最优性 / 速率保证 | 深度学习与机器学习中的角色 |
| :--- | :--- | :--- | :--- |
| **等式拉格朗日** | $\nabla f(\mathbf{x}^\star) + \sum_j \nu_j^\star \nabla h_j(\mathbf{x}^\star) = \mathbf{0}$，$h_j = 0$ | LICQ 下必要；$\nu_j^\star = -\partial p^\star/\partial b_j$ | 超平面投影、归一化约束 |
| **不等式 KKT** | 驻点性、原始/对偶可行性（$\lambda_i^\star \ge 0$）、$\lambda_i^\star g_i(\mathbf{x}^\star) = 0$ | 凸问题下充分；Slater 条件下必要 | 梯度裁剪、SVM、范数预算正则化 |
| **欧氏投影 $\Pi_C$** | $(\mathbf{y} - \Pi_C(\mathbf{y}))^\top(\mathbf{x} - \Pi_C(\mathbf{y})) \le 0\;\forall\mathbf{x}\in C$ | 唯一且非扩张（$\|\Pi_C(\mathbf{x}) - \Pi_C(\mathbf{y})\| \le \|\mathbf{x}-\mathbf{y}\|$） | PGD $\mathbf{x}_{k+1} = \Pi_C(\mathbf{x}_k - \eta\nabla f(\mathbf{x}_k))$ 收缩得至少与 GD 一样快（同一 $\rho$） |
| **单纯形投影** | $x_i^\star = \max(y_i - \tau, 0)$ 且 $\sum_i x_i^\star = 1$ | 精确的 $O(n\log n)$ 排序加阈值 | `sparsemax` 注意力权重带精确零分量 |
| **邻近梯度（ISTA）** | $\mathbf{w}_{k+1} = \mathrm{prox}_{\eta\psi}(\mathbf{w}_k - \eta\nabla s(\mathbf{w}_k))$ | 凸 $O(1/k)$，强凸线性 $(1-\mu/L)^k$ | 软阈值 $\mathrm{prox}_{\lambda\|\cdot\|_1}$ 制造精确的权重稀疏性 |
:::

