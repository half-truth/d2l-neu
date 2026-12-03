# 凸性
:label:`sec_mdl-convexity`

当一次训练结束时，对于它停下的那个点，我们通常只知道一件事：损失在那里不再下降。采用安全步长的梯度下降能可靠地到达这样一个点，即梯度几乎为零的点
(:numref:`sec_mdl-gradient-based-optimization`)，而牛顿法则能更快地到达那里，即使这个驻点最终被证明是一个鞍点
(:numref:`sec_mdl-curvature-methods`)。这两种保证都不能告诉我们，是否有一个好得多的点藏在别处。本节要问的是：驻点什么时候才真正是可得的最好点，以及梯度下降以多快的速度收敛到它。

一个简单的一维实验表明这并非一个无谓的问题。假设我们从 $500$ 个随机起点运行完全相同的梯度下降循环，先在碗状函数 $f(x) = (x - \tfrac12)^2$ 上运行，再在倾斜双井 $\phi(x) = (x^2 - 1)^2 + x/2$ 上运行。在碗上，每一次运行都落在同一个极小值点。在双井上，将近一半的运行被困在一个更浅的谷里，其损失比全局极小值高出几乎整整一个单位。这些搁浅的运行仍然具有零梯度——而这正是驻点性保证所承诺的全部——并且只看梯度，完全看不出附近还存在一个更深的谷。

两个函数之间的差别归结为一条几何性质。在碗上任意两点之间画出的每一条弦都位于其图像之上，而双井却有一些弦从曲线下方切过。弦总是位于其图像上或之上的函数称为*凸*函数；对它们而言，我们的开篇问题有着最干净利落的答案：每个局部极小值都是全局极小值。证明只需三行
(:numref:`subsec_mdl-local-global`)。在它之下还隐藏着一个更有用的事实：凸函数的任意一条切线在整个定义域上都位于图像之下，因此单一点的局部信息约束着整处的函数。把这条切线下界沿梯度下降的迭代点求和，就得到对任意起点都成立的收敛速率。将它对随机变量取平均，就得到琴生不等式（Jensen's inequality），它是概率论与信息论两章中的主力工具。

我们在这里覆盖的内容不少，但并非每个结论的分量都相同。有三个想法值得信手拈来：切线下界、局部极小即全局极小这一事实，以及梯度下降的线性收敛速率——其证明只依赖一个即便凸性失效也依然成立的不等式。我们先从凸集和凸函数的三个等价判据入手，推导它们的主要推论，并搭建一套识别凸损失函数的简短微积分。由于深度网络的损失并不凸，我们最后要问：理论的哪些部分能延续到它们身上。如果你赶时间，可以阅读
:numref:`subsec_mdl-three-lenses` 中的弦条件与切线条件，然后直接跳到
:numref:`subsec_mdl-why-convexity-matters`。两个例子将伴随我们贯穿全节：用来度量收敛速率的本章贯穿二次函数 $\tfrac12(x_1^2 + 1000\,x_2^2)$，以及在每一项凸性检验中都不合格的双井 $\phi$。

```{.python .input #convexity-imports}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #convexity-imports}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #convexity-imports}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #convexity-imports}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 凸集
:label:`subsec_mdl-convex-sets`

由于凸函数是沿其定义域中点与点之间的线段来定义的，我们先从这些点所在的集合讲起。损失的定域、约束问题的可行域、以及全体极小值点构成的集合，都是集合。幸运的是，我们只需要一套短小的工具：一个定义、三个标准的例子族，以及一条从旧凸集构造新凸集的规则。

### 定义与例子

从几何上看，一个集合是凸的，如果连接其中任意两点的直线段完全留在集合之内。形式化地，一个由 $d$ 维点构成的集合 $C \subseteq \mathbb{R}^d$ 是**凸**的，如果

$$
\theta \mathbf{x} + (1 - \theta)\, \mathbf{y} \in C
\qquad \textrm{for all } \mathbf{x}, \mathbf{y} \in C \textrm{ and all } \theta \in [0, 1].
$$
:eqlabel:`eq_mdl-opt-convex-set`

当 $\theta$ 从 $1$ 变到 $0$ 时，组合 $\theta\mathbf{x} + (1-\theta)\mathbf{y}$ 扫出从 $\mathbf{x}$ 到 $\mathbf{y}$ 的线段。:numref:`fig_mdl-opt-convex-vs-nonconvex-set` 对比了一个凸集与一个非凸的月牙形，并画出了深度学习中最常出现的两种凸集：概率单纯形与半空间。

![凸集与非凸集。左：凸集，任意两点之间的线段都在集合之内。中：非凸的月牙形，其两点之间的一条弦穿过集合之外。右：概率单纯形 $\{\mathbf{p}\succeq0,\ \mathbf{1}^\top\mathbf{p}=1\}$ 与半空间 $\{\mathbf{x}:\mathbf{a}^\top\mathbf{x}\leq b\}$，二者都是凸的。](../img/mdl-opt-convex-vs-nonconvex-set.svg)
:label:`fig_mdl-opt-convex-vs-nonconvex-set`

为了看清这个定义排除了什么，考虑圆环 $\{\mathbf{x} : 1 \le \|\mathbf{x}\| \le 2\}$。它既包含 $(\tfrac32, 0)$ 也包含 $(-\tfrac32, 0)$，但它们的中点是原点，而原点位于中心的空洞里。一个缺失的中点就足以违反 :eqref:`eq_mdl-opt-convex-set`。

三族凸集几乎覆盖了我们在本章遇到的一切。第一，任意超平面 $\{\mathbf{x} : \mathbf{a}^\top\mathbf{x} = b\}$ 与任意半空间 $\{\mathbf{x} : \mathbf{a}^\top\mathbf{x} \le b\}$ 都是凸的，因为 $\mathbf{a}^\top\mathbf{x}$ 是线性的：两个等于 $b$（或至多 $b$）的数的加权平均仍然等于 $b$（或至多 $b$）。第二，任意范数球 $\{\mathbf{x} : \|\mathbf{x}\| \le r\}$ 由三角不等式与齐次性可知是凸的：
$\|\theta\mathbf{x} + (1-\theta)\mathbf{y}\| \le \theta\|\mathbf{x}\| + (1-\theta)\|\mathbf{y}\| \le r$。
这一条检验同时覆盖了权重衰减与梯度裁剪中的 $\ell_2$ 球，以及诱导稀疏的正则化中的 $\ell_1$ 球。第三是概率单纯形
$\Delta = \{\mathbf{p} \in \mathbb{R}^d : \mathbf{p} \succeq 0,\ \mathbf{1}^\top\mathbf{p} = 1\}$，
其中 $\mathbf{p} \succeq 0$ 表示每个分量都非负。注意力权重、类别概率与混合权重都生活在 $\Delta$ 上，而它的凸性可由我们接下来的一条规则立即得出。

### 由旧凸集构造新凸集

任意一族凸集（有限或无限）的交总是凸的。如果两个点位于交集之中，那么它们位于该族的每个集合里，于是它们之间的线段留在每个集合内，因而也留在交集中。直观地说，凸集没有凹痕，而用一个无凹痕的集合去切削另一个无凹痕的集合，不可能造出凹痕。相比之下，并没有这样的保证：$[0,1] \cup [2,3]$ 是两个凸区间的并，但从 $1$ 到 $2$ 的线段却跑到了集合之外。

这条简单的交规则一举证认了两个核心集合。概率单纯形是一个超平面（$\mathbf{1}^\top\mathbf{p} = 1$）与 $d$ 个半空间（$-p_i \le 0$）的交，因此是凸的。同样，对称半正定（PSD）矩阵的集合也是凸的，因为它是无穷多个半空间的交：对每个固定的向量 $\mathbf{z}$，约束 $\mathbf{z}^\top \mathbf{A} \mathbf{z} \ge 0$ 是关于 $\mathbf{A}$ 的元素的一条线性不等式。

我们也可以从内向外构造凸集。一个集合 $S$ 的**凸包**是所有加权平均 $\sum_i \theta_i \mathbf{x}_i$ 的全体，其中 $\mathbf{x}_i \in S$，$\theta_i \ge 0$ 且 $\sum_i \theta_i = 1$。它是凸的，而且事实上它是包含 $S$ 的最小凸集（练习 :exref:`ex_mdl-convexity-prove-jensen-s-finite`）。照此看来，概率单纯形不过就是标准基向量 $\mathbf{e}_1, \ldots, \mathbf{e}_d$ 的凸包：每个概率分布都是“确定性”的加权平均。

## 凸函数
:label:`subsec_mdl-three-lenses`

正如凸集没有凹痕，凸函数是其图像向上弯曲、从不下探到第二个谷底的函数。我们现在给出三个等价的凸性判据——分别需要零阶、一阶与二阶导数——随后是两个精炼：控制梯度下降收敛快慢的强凸性，以及处理带角点损失的次梯度。如果三个判据你只想记住一个，请记第二个：切线下界是本节几乎所有证明背后的发动机。

### 弦条件

第一个判据完全不需要导数，这意味着它对绝对值函数与合页损失的适用性与对光滑目标一样容易。定义在凸定域 $C$ 上的函数 $f : C \to \mathbb{R}$ 是**凸**的，如果它的图像位于连接其任意两点的每一条弦之上或其下：

$$
f\left(\theta \mathbf{x} + (1 - \theta)\, \mathbf{y}\right)
\;\le\; \theta f(\mathbf{x}) + (1 - \theta) f(\mathbf{y})
\qquad \textrm{for all } \mathbf{x}, \mathbf{y} \in C,\ \theta \in [0, 1].
$$
:eqlabel:`eq_mdl-opt-chord`

这里左边在线段位于 $\mathbf{x}$ 与 $\mathbf{y}$ 之间的某一点处计算 $f$ 的值，而右边给出连接 $(\mathbf{x}, f(\mathbf{x}))$ 与 $(\mathbf{y}, f(\mathbf{y}))$ 的直线弦在该点正上方的高度。让我们检查一个具体情形：对 $f(x) = x^2$，取 $x = 0$、$y = 2$、$\theta = \tfrac12$，图像位于 $f(1) = 1$，而弦位于 $\tfrac12 \cdot 0 + \tfrac12 \cdot 4 = 2$，确实 $1 \le 2$。对任意的 $x$、$y$ 与 $\theta$，展开平方可以证明弦与图像之间的高度差为

$$
\theta x^2 + (1-\theta) y^2 - \left(\theta x + (1-\theta) y\right)^2 = \theta(1-\theta)(x-y)^2 \;\ge\; 0.
$$

因此 $x^2$ 是凸的，其差距随两点间距按二次方增长。稍后我们会在琴生不等式中以“方差”的身份再次遇到这个表达式。

两个相邻的概念值得马上命名。如果 :eqref:`eq_mdl-opt-chord` 中的不等式在 $\mathbf{x} \neq \mathbf{y}$ 且 $\theta \in (0, 1)$ 时总是严格成立，我们称 $f$ 是**严格凸**的；如果 $-f$ 是凸的，我们称 $f$ 是**凹**的。注意线性函数 $f(x) = x$ 是凸的（也是凹的）但不是严格凸的，因为每条弦都恰好落在它的图像上。也请注意为什么定域 $C$ 必须是凸的：没有这一要求，中间点 $\theta\mathbf{x} + (1-\theta)\mathbf{y}$ 可能根本不属于 $f$ 的定义域。

凸函数与凸集是同一枚几何硬币的两面。$f$ 的**上图**（epigraph）是其图像上及其上方的区域 $\{(\mathbf{x}, t) : t \ge f(\mathbf{x})\}$。函数 $f$ 是凸的当且仅当其上图是凸集，因为上图中两点之间的弦保持在图像之上，恰好当 :eqref:`eq_mdl-opt-chord` 成立时。凸性还通过**下水平集** $\{\mathbf{x} \in C : f(\mathbf{x}) \le c\}$ 从函数传递到集合：若 $f(\mathbf{x}) \le c$ 且 $f(\mathbf{y}) \le c$，弦不等式立即给出 $f(\theta\mathbf{x} + (1-\theta)\mathbf{y}) \le \theta c + (1-\theta) c = c$。这就是为什么任何带凸 $g$ 的不等式约束 $g(\mathbf{x}) \le 0$ 都自动刻出一个凸的可行域。:numref:`fig_mdl-opt-epigraph-sublevel`(a) 为一条抛物线同时画出这两种集合。

![上图与下水平集。(a) 凸函数 $f(x) = \tfrac12 x^2 + \tfrac14$ 的上图（阴影，向上无限延伸）是凸集，其任意两点之间的弦都在集合之内。在高度 $c$ 处切割上图并投影到 $x$ 轴，得到下水平集 $\{f \le c\}$。(b) $f(x) = \sqrt{|x|}$ 的每个下水平集都是区间，但上图并非凸集：弦的中点位于图像之下。](../img/mdl-opt-epigraph-sublevel.svg)
:label:`fig_mdl-opt-epigraph-sublevel`

不过要小心：逆命题不成立。$f(x) = \sqrt{|x|}$ 的每个下水平集都是凸区间 $\{|x| \le c^2\}$，但 $f$ 本身并不凸。在 $x = 0$、$y = 1$、$\theta = \tfrac12$ 处，图像位于 $\sqrt{1/2} \approx 0.71$，而弦位于其下方的 $0.5$ 处
(:numref:`fig_mdl-opt-epigraph-sublevel`(b))。

### 局部极小即全局极小
:label:`subsec_mdl-local-global`

出人意料的是，仅凭弦条件就已足以回答我们在开篇提出的问题。:numref:`fig_mdl-opt-local-equals-global` 对比了两种地形：凸目标上的单一盆地，与双井上的两个相互竞争的盆地。

![(a) 在凸目标上，采用小而固定步长的梯度下降从任一起点都能到达全局极小值点。(b) 在双井上，同样的更新从不同起点到达不同的极小值；两个盆地相遇于局部极大值。](../img/mdl-opt-local-equals-global.svg)
:label:`fig_mdl-opt-local-equals-global`

**命题（局部极小即全局极小）。** *若 $f$ 在凸集 $C$ 上是凸的，则 $f$ 在 $C$ 上的每个局部极小值点都是全局极小值点。*

**证明。** 设 $\mathbf{x}^\star$ 为一个局部极小值点，$\mathbf{y} \in C$ 为任意另一点。对足够小的 $\theta > 0$，沿朝向 $\mathbf{y}$ 的线段上的点 $\mathbf{z}_\theta = (1-\theta)\mathbf{x}^\star + \theta\mathbf{y}$ 落在 $\mathbf{x}^\star$ 为极小的邻域之内。把局部极小性与弦不等式结合起来，得

$$
f(\mathbf{x}^\star) \;\le\; f(\mathbf{z}_\theta)
\;\le\; (1-\theta)f(\mathbf{x}^\star) + \theta f(\mathbf{y}).
$$

两边减去 $(1-\theta)f(\mathbf{x}^\star)$ 并除以 $\theta > 0$，即得 $f(\mathbf{x}^\star) \le f(\mathbf{y})$。$\blacksquare$

几何图景同样清晰：如果 $C$ 中任何地方存在一个严格更优的点 $\mathbf{y}$，那么从 $\mathbf{x}^\star$ 朝向 $\mathbf{y}$ 的弦就会立即下倾，迫使图像在距离 $\mathbf{x}^\star$ 任意近处降到 $f(\mathbf{x}^\star)$ 之下，与局部极小性矛盾。

现在让我们运行开篇的实验，看看命题在数值上如何兑现。我们把同一个梯度下降循环（步长 $0.05$，$600$ 步）应用到碗 $(x - \tfrac12)^2$ 与双井 $\phi$ 上，起点取自 $[-1.5, 1.5]$ 上均匀分布的同样 $500$ 个点。由于步长很小，每个迭代点都顺坡而下而不会跳过中央的隆起，因此 $\phi$ 上的运行应落入位于局部极大值自己这一侧的那个井。我们把该局部极大值计算为 $\phi'(x) = 4x^3 - 4x + \tfrac12$ 的一个根，并检查位于其右侧的起点比例是否与落入较浅右井的运行比例相符。

```{.python .input #convexity-basins}
def gd(grad_fn, x, eta=0.05, steps=600):
    for _ in range(steps):
        x = x - eta * grad_fn(x)
    return x

phi = lambda x: (x**2 - 1)**2 + 0.5 * x        # tilted double well
dphi = lambda x: 4 * x * (x**2 - 1) + 0.5      # its derivative
rng = np.random.default_rng()
inits = rng.uniform(-1.5, 1.5, size=500)       # 500 random starting points
bowl = gd(lambda x: 2 * (x - 0.5), inits)      # convex: (x - 1/2)^2
well = gd(dphi, inits)
left, right = well[well < 0], well[well > 0]
print(f'bowl: all {bowl.size} runs end at x = {bowl.mean():.6f}'
      f' (spread {np.ptp(bowl):.0e})')
for name, w in (('left ', left), ('right', right)):
    print(f'well, {name}: {w.size} runs, x = {w.mean():.4f}, phi = {phi(w.mean()):.4f}')
x_max = np.sort(np.roots([4, 0, -4, 0.5]).real)[1]   # local max of phi
print(f'local max at {x_max:.4f}: predicted share right {(1.5 - x_max) / 3:.3f},'
      f' observed {right.size / inits.size:.3f}')
```

在碗上，全部 $500$ 次运行都收敛到 $x = 0.5$，误差只在数值舍入的量级。在双井上，运行干净地分成两派：一派在 $x \approx -1.0575$ 处（$\phi \approx -0.515$），另一派在 $x \approx 0.9304$ 处（$\phi \approx 0.483$）——几乎差了整整一个单位。分隔两个盆地的局部极大值位于 $x \approx 0.127$，于是均匀起点中有 $(1.5 - 0.127)/3 \approx 0.458$ 的比例落在其右侧。跨随机抽取来看，观测到的份额在 $46\%$ 附近几个百分点之内波动，与预测相符（差异只是 $500$ 个起点的抽样噪声）。

两个实验运行的是完全相同的优化器；只有目标函数变了。凸性消除了第二个盆地，但它本身并不保证梯度下降能到达极小值点——那还需要光滑性与安全步长，如 :numref:`subsec_mdl-gd-smoothness` 所述。

### 一阶条件

弦条件的优点是不需要导数，但优化中的证明是用梯度搭建的。当 $f$ 可微时，凸性有一个等价的一阶形式：任意一点处的切平面都是函数的*全局低估器*，

$$
f(\mathbf{y}) \;\ge\; f(\mathbf{x}) + \nabla f(\mathbf{x})^\top (\mathbf{y} - \mathbf{x})
\qquad \textrm{for all } \mathbf{x}, \mathbf{y} \in C.
$$
:eqlabel:`eq_mdl-opt-first-order`

在 $f(x) = x^2$ 于 $x = 1$ 处检验一下：切线是 $1 + 2(y - 1) = 2y - 1$，图像与切线之间的竖直差为 $y^2 - (2y - 1) = (y - 1)^2 \ge 0$，对每个 $y$ 成立。请停下来体会一下 :eqref:`eq_mdl-opt-first-order` 有多强：在单一点 $\mathbf{x}$ 处计算的一个梯度，就在定义域中的每个其他点给出 $f$ 的下界。本节其余部分的几乎每一个证明都建立在这一个不等式之上。:numref:`fig_mdl-opt-chord-above-graph` 把前两个判据并排放在一起：弦位于图像之上，而切线位于图像之下。

![两个等价条件。(a) 连接图像上两点的弦位于图像之上：$f(\theta\mathbf{x}+(1-\theta)\mathbf{y})\le\theta f(\mathbf{x})+(1-\theta)f(\mathbf{y})$。(b) 任意一点处的切线位于图像之下：$f(\mathbf{y})\ge f(\mathbf{x})+\nabla f(\mathbf{x})^\top(\mathbf{y}-\mathbf{x})$。](../img/mdl-opt-chord-above-graph.svg)
:label:`fig_mdl-opt-chord-above-graph`

### 二阶条件

对于光滑目标，验证凸性最快的方法通常是一个矩阵判据。当 $f$ 在**开**凸定域 $C$ 上二阶可微时，$f$ 是凸的当且仅当其 Hessian 处处半正定：

$$
\nabla^2 f(\mathbf{x}) \succeq 0 \qquad \textrm{for all } \mathbf{x} \in C.
$$

在一维情形，它退化为熟悉的微积分法则 $f''(x) \ge 0$：曲线向上弯曲。在 $d$ 维情形，它说的是经过 $\mathbf{x}$ 的每个一维切片都向上弯曲，因为 $\mathbf{v}^\top \nabla^2 f(\mathbf{x})\, \mathbf{v}$ 是 $f$ 沿方向 $\mathbf{v}$ 的直线的二阶导数
(:numref:`sec_mdl-multivariable_calculus`)。

这个矩阵判据一举解决了三个常用例子。第一，对称 $\mathbf{A}$ 的二次函数 $\tfrac12\mathbf{x}^\top \mathbf{A} \mathbf{x} + \mathbf{b}^\top\mathbf{x}$ 具有常值 Hessian $\mathbf{A}$，因此它是凸的当且仅当 $\mathbf{A} \succeq 0$。第二，设计矩阵 $\mathbf{X} \in \mathbb{R}^{n \times d}$（$n$ 个样本，$d$ 个权重）的最小二乘损失 $\tfrac12\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ 具有 Hessian $\mathbf{X}^\top \mathbf{X}$；由于对每个 $\mathbf{v}$ 都有 $\mathbf{v}^\top \mathbf{X}^\top\mathbf{X} \mathbf{v} = \|\mathbf{X}\mathbf{v}\|^2 \ge 0$，最小二乘总是凸的
(:numref:`subsec_mdl-psd`)。第三，标量函数 $e^x$、$-\log x$ 与 $x \log x$ 在各自的定义域上都是凸的，因为它们的二阶导数 $e^x$、$1/x^2$ 与 $1/x$ 处处为正。

为什么我们坚持定域 $C$ 必须是开的？在更低维的定域上，只有保持在 $C$ 内的方向才重要：例如 $x^2 - y^2$ 限制在直线 $y = 0$ 上时是凸的，尽管它完整的二维 Hessian 是不定的。

现在我们验证这三个判据挑出的恰好是同一类函数。证明有四个短小的部分，其中第二个值得记住：在弦的*中间*点处应用切线下界，会让梯度项相互抵消——这正是我们后面证明琴生不等式要用的同一技巧。

**命题（三种刻画彼此一致）。** *设 $f$ 在开凸定域 $C$ 上可微。则弦条件 :eqref:`eq_mdl-opt-chord` 与一阶条件 :eqref:`eq_mdl-opt-first-order` 等价。若 $f$ 二阶可微，则二者都等价于 $C$ 上的 $\nabla^2 f(\mathbf{x}) \succeq 0$。*

**证明。** *(弦 $\Rightarrow$ 一阶。)* 固定 $\mathbf{x}, \mathbf{y} \in C$ 与 $\theta \in (0, 1]$。在中间点 $\mathbf{x} + \theta(\mathbf{y} - \mathbf{x})$ 处应用弦不等式，两边减去 $f(\mathbf{x})$，再除以 $\theta$：

$$
\frac{f(\mathbf{x} + \theta(\mathbf{y} - \mathbf{x})) - f(\mathbf{x})}{\theta}
\;\le\; f(\mathbf{y}) - f(\mathbf{x}).
$$

令 $\theta \downarrow 0$，左边趋于方向导数 $\nabla f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x})$，即得 :eqref:`eq_mdl-opt-first-order`。

*(一阶 $\Rightarrow$ 弦。)* 设 $\mathbf{z} = \theta\mathbf{x} + (1-\theta)\mathbf{y}$，并在 $\mathbf{z}$ 处应用切线下界两次，各朝一个端点：

$$
f(\mathbf{x}) \ge f(\mathbf{z}) + \nabla f(\mathbf{z})^\top(\mathbf{x} - \mathbf{z}),
\qquad
f(\mathbf{y}) \ge f(\mathbf{z}) + \nabla f(\mathbf{z})^\top(\mathbf{y} - \mathbf{z}).
$$

把第一个不等式乘以 $\theta$，第二个乘以 $1 - \theta$，然后相加。线性项合并为
$\nabla f(\mathbf{z})^\top(\theta\mathbf{x} + (1-\theta)\mathbf{y} - \mathbf{z}) = 0$，
留下 :eqref:`eq_mdl-opt-chord`。

*(二阶 $\Rightarrow$ 一阶。)* 通过定义 $g(t) = f(\mathbf{x} + t(\mathbf{y} - \mathbf{x}))$ 把 $f$ 限制到 $\mathbf{x}$ 与 $\mathbf{y}$ 之间的线段上。其二阶导数为
$g''(t) = (\mathbf{y} - \mathbf{x})^\top \nabla^2 f(\mathbf{x} + t(\mathbf{y} - \mathbf{x}))\,(\mathbf{y} - \mathbf{x}) \ge 0$。
由带拉格朗日余项的泰勒定理
(:numref:`sec_mdl-single_variable_calculus`)，
$g(1) = g(0) + g'(0) + \tfrac12 g''(\tau)$（某个 $\tau \in (0, 1)$）。丢掉非负的余项即得 :eqref:`eq_mdl-opt-first-order`。

*(一阶 $\Rightarrow$ 二阶。)* 反设对某个 $\mathbf{x} \in C$ 与方向 $\mathbf{v}$ 有 $\mathbf{v}^\top \nabla^2 f(\mathbf{x})\, \mathbf{v} < 0$。把 $f$ 沿 $\mathbf{v}$ 展开得

$$
f(\mathbf{x} + t\mathbf{v}) = f(\mathbf{x}) + t\, \nabla f(\mathbf{x})^\top\mathbf{v}
+ \frac{t^2}{2}\, \mathbf{v}^\top \nabla^2 f(\mathbf{x})\, \mathbf{v} + o(t^2).
$$

对足够小的 $t > 0$，负的二次项压过 $o(t^2)$ 余项，于是 $f(\mathbf{x} + t\mathbf{v})$ 严格降到切线值 $f(\mathbf{x}) + t \nabla f(\mathbf{x})^\top\mathbf{v}$ 之下，与 :eqref:`eq_mdl-opt-first-order` 矛盾。$\blacksquare$

### 三种判据的数值检验

让我们在两个损失上把三种判据都放到数值上检验：具有 $n = 20$ 个随机样本与 $d = 2$ 个权重的最小二乘目标 $f(\mathbf{w}) = \tfrac12\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$，以及来自开篇实验的双井 $\phi$。对最小二乘，我们已经知道违反量的精确公式：像对 $x^2$ 那样展开平方，可得弦差距（图像减弦）为
$-\tfrac12\theta(1-\theta)\|\mathbf{X}(\mathbf{u} - \mathbf{v})\|^2$，切线差距（切线减图像）为
$-\tfrac12\|\mathbf{X}(\mathbf{v} - \mathbf{u})\|^2$，二者都非正。对每个损失，下面的代码在 $[-1.5, 1.5]^d$ 中采样 $1{,}000$ 条随机弦与切线，报告每种违反的最大值，并检查采样点处最小的 Hessian 特征值。

```{.python .input #convexity-three-lenses}
X, y = rng.normal(size=(20, 2)), rng.normal(size=20)  # least squares, d = 2
losses = {'least squares': (2, lambda w: 0.5 * ((X @ w - y) ** 2).sum(),
                            lambda w: X.T @ (X @ w - y), lambda w: X.T @ X),
          'double well': (1, lambda w: phi(w[0]), dphi,  # phi'' = 12 x^2 - 4
                          lambda w: np.diag(12 * w**2 - 4))}
print('               worst chord gap  worst tangent gap  smallest Hessian eig')
for name, (d, f, grad, hess) in losses.items():
    U, V = rng.uniform(-1.5, 1.5, size=(2, 1000, d))  # 1000 random pairs
    T = rng.uniform(size=1000)
    chord = [f(t * u + (1 - t) * v) - (t * f(u) + (1 - t) * f(v))
             for u, v, t in zip(U, V, T)]             # graph minus chord
    tangent = [f(u) + grad(u) @ (v - u) - f(v)        # tangent minus graph
               for u, v in zip(U, V)]
    eig = min(np.linalg.eigvalsh(hess(u))[0] for u in U)
    print(f'{name:15s}{max(chord):15.3f}{max(tangent):19.3f}{eig:22.3f}')
i = int(np.argmax(chord))                             # the double well's worst
print(f'worst chord of the double well: from {U[i, 0]:.2f} to {V[i, 0]:.2f}')
```

对最小二乘，没有一条采样弦降到图像之下，没有一条切线升到图像之上，Hessian 特征值保持为正，正如代数所预言。双井则在全部三项检验中都不及格：它最差的一条弦在两个谷的点之间从图像下方切近一个单位，它的切线横穿曲线，而其二阶导数在中央隆起处（$\phi''(0) = -4$）降到接近 $-4$。不过要注意各判据之间的不对称性。随机采样可以*反驳*凸性——对 $\phi$ 来说，一条糟糕的弦就是完整的反例——但它永远无法*证明*凸性；对最小二乘，它只是没有找到违反而已。真正证明最小二乘凸性的是 Hessian 判据，因为 $\mathbf{X}^\top \mathbf{X}$ 在每个 $\mathbf{w}$ 处都是同一个 PSD 矩阵。

### 严格凸与强凸

朴素的凸性仍然允许任意平坦的区段，而在平坦区段上梯度下降可以慢得任意。为了保证快速收敛，我们需要处处都远离零的有界曲率。三个简单的函数（见
:numref:`fig_mdl-opt-convexity-hierarchy`(a)）展示了这个层级。直线 $f(x) = x$ 是凸的但不是严格凸的，因为它的弦就落在其图像上。四次函数 $x^4$ 是严格凸的——其二阶导数 $12x^2$ 只在 $0$ 处为零，因此其斜率处处严格增加——但 $f''(0) = 0$ 使它在极小值点处完全平坦。相比之下，二次函数 $x^2$ 在每个点都有常值曲率 $f''(x) = 2$。

强凸性把这一观察变成一个量化的界。对 $\mu > 0$，函数 $f$ 是 **$\mu$-强凸**的，如果减去一个曲率为 $\mu$ 的二次函数后仍是凸函数——也就是说，如果 $h(\mathbf{x}) = f(\mathbf{x}) - \tfrac{\mu}{2}\|\mathbf{x}\|^2$ 是凸的。当 $f$ 可微时，对 $h$（其梯度为 $\nabla f(\mathbf{x}) - \mu\mathbf{x}$）应用一阶条件，并利用恒等式
$\|\mathbf{y}\|^2 - \|\mathbf{x}\|^2 - 2\mathbf{x}^\top(\mathbf{y} - \mathbf{x}) = \|\mathbf{y} - \mathbf{x}\|^2$，
得到等价的不等式

$$
f(\mathbf{y}) \;\ge\; f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x})
+ \frac{\mu}{2}\, \|\mathbf{y} - \mathbf{x}\|^2
\qquad \textrm{for all } \mathbf{x}, \mathbf{y}.
$$
:eqlabel:`eq_mdl-opt-strong-convexity`

从几何上看，$f$ 的图像不仅必须位于它在 $\mathbf{x}$ 处的切线之上，还必须位于该点与切线相切、曲率为 $\mu$ 的一条抛物线之上。对 $h$ 应用二阶条件即得矩阵判据：二阶可微的 $f$ 是 $\mu$-强凸的当且仅当处处有 $\nabla^2 f(\mathbf{x}) \succeq \mu\mathbf{I}$，其中 $\mathbf{I}$ 是单位矩阵。于是 $x^2$ 是 $2$-强凸的，而 $x^4$ 在 $0$ 的任何邻域内都不是强凸的，因为对每个 $\mu > 0$ 都有 $f''(0) = 0 < \mu$。还要注意一个实用上的好处：给任何凸损失加上岭惩罚 $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$，立即令其和为 $\lambda$-强凸的，因为减去 $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ 就恢复出原来的凸损失。权重衰减不只是缩小参数；它保证了强凸性。

![凸、严格凸、强凸：$x$ 的弦落在其图像上，$x^4$ 在原点处平坦，$x^2$ 处处弯曲。(b) 一个 $\mu$-强凸且 $L$-光滑的函数（这里是 $f(x)=\tfrac12x^2+3\log\cosh x$）夹在两条在 $x_0=1$ 处相切的抛物线之间，曲率分别为 $\mu=1$ 和 $L=4$；二者的比值即 $\kappa$。](../img/mdl-opt-convexity-hierarchy.svg)
:label:`fig_mdl-opt-convexity-hierarchy`

强凸性是光滑性的天然对偶。回想 :numref:`subsec_mdl-gd-smoothness`：当 $f$ 的梯度是 $L$-Lipschitz 的，即
$\|\nabla f(\mathbf{x}) - \nabla f(\mathbf{y})\| \le L\|\mathbf{x} - \mathbf{y}\|$ 时，
称 $f$ 是 **$L$-光滑**的；对凸的二阶可微函数，这意味着 $\nabla^2 f \preceq L\mathbf{I}$。光滑性在图像上方架起一个二次天花板
$f(\mathbf{y}) \le f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x}) + \tfrac{L}{2}\|\mathbf{y} - \mathbf{x}\|^2$，
而强凸性则在图像下方铺出一个二次地板 :eqref:`eq_mdl-opt-strong-convexity`。二者合起来把 $f$ 夹在曲率为 $\mu$ 与 $L$ 的两条切抛物线之间，如
:numref:`fig_mdl-opt-convexity-hierarchy`(b) 中对
$f(x) = \tfrac12 x^2 + 3\log\cosh x$ 的图示，其二阶导数 $f''(x) = 1 + 3/\cosh^2 x$ 在 $\mu = 1$ 与 $L = 4$ 之间取值。

比值 $\kappa = L/\mu$ 是**条件数**，它推广了我们在 :numref:`subsec_mdl-quadratic-model` 中对二次函数遇到的特征值之比。在本章贯穿的二次函数 $\tfrac12(x_1^2 + 1000\,x_2^2)$ 上，极端曲率为 $\mu = 1$ 与 $L = 1000$，给出 $\kappa = 10^3$。

### 次梯度

$\ell_1$ 范数 $\|\mathbf{x}\|_1$ 与合页损失 $\max(0, 1 - z)$ 等重要的损失带有尖锐的角点，在那里梯度不存在，:eqref:`eq_mdl-opt-first-order` 无法按原样写出。我们并不因此放弃切线下界，而是保留梯度所履行的*职责*——产生一个全局的线性低估器——并把这份职责变成一个定义。向量 $\mathbf{g}$ 是 $f$ 在 $\mathbf{x}$ 处的**次梯度**，如果

$$
f(\mathbf{y}) \;\ge\; f(\mathbf{x}) + \mathbf{g}^\top (\mathbf{y} - \mathbf{x})
\qquad \textrm{for all } \mathbf{y}.
$$
:eqlabel:`eq_mdl-opt-subgradient`

$\mathbf{x}$ 处全体次梯度构成的集合称为**次微分**，记作 $\partial f(\mathbf{x})$。凡凸函数 $f$ 可微之处，次微分都收缩为单个向量 $\{\nabla f(\mathbf{x})\}$。然而在角点处，它会展开成一组支撑斜率的集合（:numref:`fig_mdl-opt-subgradient-fan`）。对 $f(x) = |x|$ 在 $x = 0$ 处，每个斜率 $g \in [-1, 1]$ 都满足对一切 $y$ 有 $|y| \ge g y$，因此 $\partial f(0) = [-1, 1]$；同样，对合页损失 $\max(0, 1 - z)$ 在扭结 $z = 1$ 处，我们得到 $\partial f(1) = [-1, 0]$。

![在 $f(x) = |x|$ 的扭结处梯度不存在，但次微分是一个集合：每个斜率 $g \in \left(-1, 1\right)$ 都定义一条位于 V 形下方的支撑线，而两条极端斜率 $\pm 1$ 就沿着两支本身，因此 $\partial f(0)$ 是从 $-1$ 到 $1$ 的整个区间。零斜率成员（橙色）是最优性证书 $0 \in \partial f(0)$：这个角点是一个不需要可微性即可认证的极小值。](../img/mdl-opt-subgradient-fan.svg)
:label:`fig_mdl-opt-subgradient-fan`

这立即给出一个不依赖导数的最优性判据：$\mathbf{x}^\star$ 极小化 $f$ 当且仅当 $\mathbf{0} \in \partial f(\mathbf{x}^\star)$。证明是一行字的同义反复：在 :eqref:`eq_mdl-opt-subgradient` 中取 $\mathbf{g} = \mathbf{0}$，读出对一切 $\mathbf{y}$ 有 $f(\mathbf{y}) \ge f(\mathbf{x}^\star)$，而这恰恰就是全局极小值点的定义。

凸函数总拥有次梯度吗？在其定域的每个内点处，答案是肯定的——我们将依赖这一事实来证明琴生不等式。在一维中，理由是初等的。对 $f$ 为凸的开区间中的任意三点 $a < b < c$，在 $b$ 处重新整理弦不等式得

$$
\frac{f(b) - f(a)}{b - a} \;\le\; \frac{f(c) - f(a)}{c - a} \;\le\; \frac{f(c) - f(b)}{c - b},
$$

即弦的斜率从左到右单调不减。于是，任意内点 $x_0$ 处的差商 $q(x) = (f(x) - f(x_0))/(x - x_0)$ 关于 $x$ 单调不减，因此它的两个单侧极限——左、右导数 $f'_-(x_0) \le f'_+(x_0)$——都存在且有限。每个斜率 $g \in [f'_-(x_0), f'_+(x_0)]$ 都是次梯度：对 $y > x_0$ 有 $q(y) \ge f'_+(x_0) \ge g$，整理得 $f(y) \ge f(x_0) + g(y - x_0)$，而 $y < x_0$ 的情形是对称的。

同样的保证可以推广到 $d$ 维：在其定域的每个内点处，凸函数至少有一个次梯度，因此支撑超平面总能垫在它的图像之下（:citet:`Rockafellar.1970`；
:citet:`Boyd.Vandenberghe.2004`，第 2.5 节）。我们将不加证明地使用这一结果。不过请记住，作为搜索方向，次梯度比真正的梯度弱得多：沿 $-\mathbf{g}$ 迈步完全可能不减反增 $f$（在 $|x|$ 的极小值 $x = 0$ 处，合法的次梯度 $g = \tfrac12$ 会走到 $-\eta/2$，抬高损失）。正因如此，次梯度方法需要递减的步长，而且收敛缓慢，误差只以 $1/\sqrt{k}$ 的速度下降。

## 凸性的推论
:label:`subsec_mdl-why-convexity-matters`

本书其余部分将用到凸性的三个重要推论，而这三者都源自同一个几何根源：一条或一个在处处从下方界定函数的支撑线或支撑超平面。对随机变量取平均，这个界就给出琴生不等式。在驻点处取值，它认证全局最优性——把 :numref:`subsec_mdl-local-global` 仅从弦条件推出的结论磨得更尖。沿梯度下降的各步求和，它把局部进展转化为全局的收敛速率。琴生不等式自身独立成章，所以如果你纯粹为优化而来，可以直接跳到下一小节。

### 琴生不等式
:label:`subsec_mdl-jensen`

期望损失、平均对数似然与 KL 散度都面临同一个基本问题：函数在平均值上的取值，与函数取值的平均相比如何？最简单的两点例子指明了不等式的方向。设 $Z$ 以各 $\tfrac12$ 的概率取值 $0$ 与 $2$，并令 $f(x) = x^2$。在均值处求 $f$ 得 $f(\mathbb{E}[Z]) = f(1) = 1$，而对结果取 $f$ 的平均得 $\mathbb{E}[f(Z)] = \tfrac12 \cdot 0 + \tfrac12 \cdot 4 = 2$。这个差距 $1$ 恰是 $Z$ 的方差；事实上，对 $f(x) = x^2$，差 $\mathbb{E}[Z^2] - (\mathbb{E}[Z])^2$ 永远是方差。回头看
:numref:`fig_mdl-opt-chord-above-graph`(a)：弦不等式正在为权重为 $\theta$ 与
$1 - \theta$ 的两点分布做这个比较，而我们先前对 $x^2$ 算出的差距 $\theta(1-\theta)(x - y)^2$ 正是该分布的方差。

这一论证没有任何局限于两点的东西。对 :eqref:`eq_mdl-opt-chord` 归纳应用（练习
:exref:`ex_mdl-convexity-prove-jensen-s-finite`）得到有限形式

$$
f\left(\sum_i \theta_i \mathbf{x}_i\right) \;\le\; \sum_i \theta_i\, f(\mathbf{x}_i),
\qquad \theta_i \ge 0,\ \sum_i \theta_i = 1.
$$
:eqlabel:`eq_mdl-opt-jensen-finite`

由于和为一的非负权重恰好定义了点 $\mathbf{x}_i$ 上的一个离散概率分布，自然的推广就是把有限平均换成任意期望。

**命题（琴生不等式）。** *设 $f$ 在凸集 $C \subseteq \mathbb{R}^d$ 上是凸的，$\mathbf{Z}$ 是取值于 $C$ 的随机向量，$\mathbb{E}\|\mathbf{Z}\| < \infty$，且均值 $\mathbf{m} = \mathbb{E}[\mathbf{Z}]$ 位于 $C$ 的内部。则*

$$
f\left(\mathbf{m}\right) \;\le\; \mathbb{E}\left[f(\mathbf{Z})\right].
$$
:eqlabel:`eq_mdl-opt-jensen`

*若 $f$ 严格凸，则等式成立当且仅当 $\mathbf{Z} = \mathbf{m}$ 以概率一成立。*

**证明。** 由于 $\mathbf{m}$ 在 $C$ 的内部，$f$ 至少有一个次梯度 $\mathbf{g} \in \partial f(\mathbf{m})$。$\mathbf{m}$ 处的支撑超平面同时对每个结果界定 $f$：由
:eqref:`eq_mdl-opt-subgradient`，

$$
f(\mathbf{Z}) \;\ge\; f(\mathbf{m}) + \mathbf{g}^\top (\mathbf{Z} - \mathbf{m}).
$$

现在对两边取期望。因为 $\mathbb{E}[\mathbf{Z} - \mathbf{m}] = \mathbf{0}$，线性项消失，留下 $\mathbb{E}[f(\mathbf{Z})] \ge f(\mathbf{m})$。当 $f$ 严格凸时，这条支撑超平面*只*在 $\mathbf{m}$ 处触及图像：如果它也在某个 $\mathbf{x} \neq \mathbf{m}$ 处触及，严格凸性将迫使
$f\bigl(\tfrac{\mathbf{x} + \mathbf{m}}{2}\bigr) < \tfrac12 f(\mathbf{x}) + \tfrac12 f(\mathbf{m})$，
使图像在中点处严格位于支撑超平面之下，矛盾。因此只要 $\mathbf{Z} \neq \mathbf{m}$，逐点不等式就是严格的，于是期望中的等式迫使 $\mathbf{Z} = \mathbf{m}$ 以概率一成立。$\blacksquare$

作为附赠，同一个逐点界表明 $f(\mathbf{Z})$ 被一个可积随机变量从下方界定，因此 $\mathbb{E}[f(\mathbf{Z})]$ 总是有良定义的（可能为 $+\infty$，此时不等式平凡成立）。用通俗的话说，在保持均值不变的前提下把一个随机变量摊开，只会增大凸函数的期望。对凹函数 $f$，不等式反向：
$\mathbb{E}[f(\mathbf{Z})] \le f(\mathbb{E}[\mathbf{Z}])$。

在机器学习中，琴生不等式最常见的应用是证明 KL 散度永不为负；:numref:`sec_mdl-information_theory`
以吉布斯不等式的名义遇到了同一个结果。

**推论（KL 散度的非负性）。** *对同一有限字母表上的概率分布 $p$ 与 $q$，其中凡 $p(x) > 0$ 处皆有 $q(x) > 0$，则*

$$
D_{\textrm{KL}}(p \,\|\, q) \;=\; \sum_x p(x) \log \frac{p(x)}{q(x)} \;\ge\; 0,
$$

*且等式成立当且仅当 $p = q$。*

**证明。** 取 $Z \sim p$，对严格凸函数 $-\log$ 与正随机变量 $R = q(Z)/p(Z)$ 应用琴生不等式：

$$
D_{\textrm{KL}}(p \,\|\, q)
= \mathbb{E}_p\left[-\log R\right]
\;\ge\; -\log \mathbb{E}_p[R]
= -\log \sum_{x : p(x) > 0} p(x)\, \frac{q(x)}{p(x)}
\;\ge\; -\log 1 = 0,
$$

最后一步用了 $\sum_{x : p(x) > 0} q(x) \le 1$。由琴生不等式的等式条件，等式成立当且仅当 $R$ 以概率一为常数，且 $q$ 在 $p$ 的支撑之外没有质量——即 $q = c\,p$，其中 $c = 1$。$\blacksquare$

把同样的想法应用到凹函数 $\log$ 上，就得到经典的**算术–几何平均不等式**：对任意正数
$x_1, \ldots, x_N$，凹性给出
$\log\bigl(\tfrac1N \sum_i x_i\bigr) \ge \tfrac1N \sum_i \log x_i$，两边取指数便得

$$
\frac{1}{N} \sum_{i=1}^N x_i \;\ge\; \left(\prod_{i=1}^N x_i\right)^{1/N},
$$

且等式成立当且仅当所有 $x_i$ 相等，因为 $\log$ 严格凹。同样，:numref:`sec_mdl-latent-em-elbo` 的证据下界（ELBO）从下方界定一个期望的对数，也是琴生不等式对 $\log$ 的另一个直接应用。

让我们对琴生差距与 KL 等式情形都做一次数值检验。第一，对 $Z \sim \mathcal{N}(0, 1)$ 与 $f(x) = e^x$，两边都有闭式——$\mathbb{E}[e^Z] = \sqrt{e} \approx 1.649$ 对
$e^{\mathbb{E}[Z]} = 1$——我们可以看看蒙特卡洛能多接近它们。第二，当我们通过 $(1 - \varepsilon)p + \varepsilon q$ 把 $q$ 掺入 $p$ 时，KL 散度消失得多快：线性于 $\varepsilon$，还是更快？

```{.python .input #convexity-jensen-mc}
rng = np.random.default_rng()
z = rng.normal(size=1_000_000)                 # Z ~ N(0, 1)
print(f'E[exp(Z)] = {np.exp(z).mean():.2f} vs exp(E[Z]) = {np.exp(z.mean()):.2f}'
      f'  (population: {np.exp(0.5):.4f} vs 1)')
kl = lambda p, q: (p * np.log(p / q)).sum(axis=1)
p = rng.dirichlet(np.ones(10), size=1000)      # 1000 random pairs, 10 symbols
q = rng.dirichlet(np.ones(10), size=1000)
print('median KL(p || (1-eps) p + eps q), eps = 1e-2, 1e-3, 1e-4:',
      *[f'{np.median(kl(p, (1 - e) * p + e * q)):.1e}' for e in (1e-2, 1e-3, 1e-4)])
```

蒙特卡洛平均值正好落在 $1.65$ 对 $1.00$ 附近；多抽样本能缩小估计噪声，但结构性的琴生差距保持不变。在 KL 实验中，散度消失得远快于 $\varepsilon$：$\varepsilon$ 每缩小十倍，中位散度大约缩小百倍。展开对数可以解释原因：只要 $\varepsilon\,q(x)/p(x)$ 对每个 $x$ 都很小，就有
$D_{\textrm{KL}}(p \,\|\, (1-\varepsilon)p + \varepsilon q) \approx \tfrac{\varepsilon^2}{2}\sum_x (q(x) - p(x))^2/p(x)$。
（那些 $p$ 对某个符号赋予极小概率的对，最晚进入这个二次区制，这也是我们报告中位数而非最大值的原因。）等式是以二次方式逼近的，并且只在极限 $q \to p$ 中取得。

### 局部与全局极小值

我们已经证明凸函数的每个局部极小值都是全局的
(:numref:`subsec_mdl-local-global`)。还有三个伴生的事实同样不费力地随之而来，各只需一行。第一，全体全局极小值点构成的集合是凸的：若 $\mathbf{x}$ 与 $\mathbf{y}$ 都取得最小值 $f^\star$，弦不等式迫使它们之间的每个点都位于 $f^\star$ 之上或之下。第二，对开集上可微的凸 $f$，$\nabla f(\mathbf{x}) = \mathbf{0}$ 立即蕴含
$f(\mathbf{x}) = f^\star$，因为零梯度的一阶条件读作对一切 $\mathbf{y}$ 有
$f(\mathbf{y}) \ge f(\mathbf{x})$。第三，一个小的梯度保证一个小的次优性差距：把一阶条件指向极小值点 $\mathbf{x}^\star$ 得
$f(\mathbf{x}) - f^\star \le \nabla f(\mathbf{x})^\top(\mathbf{x} - \mathbf{x}^\star) \le \|\nabla f(\mathbf{x})\|\,\|\mathbf{x} - \mathbf{x}^\star\|$。
于是 :numref:`subsec_mdl-gd-smoothness` 的驻点性结果——步长 $\eta = 1/L$ 的梯度下降把最小的梯度范数压到零——对凸目标升级为对*损失值本身*的保证，前提是迭代点保持在距
$\mathbf{x}^\star$ 有界距离之内。在 :numref:`subsec_mdl-convergence-rates` 中我们将证明确实如此，并钉住精确的速率。

要注意朴素的凸性*不*保证的两件事：极小值点不必唯一（凸函数可以沿一整条线段平坦），它甚至不必存在（$e^x$ 在 $x \to -\infty$ 时趋近 $0$ 却永远取不到它）。严格凸排除多个极小值点，而强凸同时保证存在性与唯一性。

**命题（唯一性）。** *严格凸的 $f$ 至多有一个极小值点。非空闭凸集 $C$ 上（且 $C$ 有非空内部）的连续 $\mu$-强凸 $f$ 恰有一个。*

**证明。** 设 $\mathbf{x} \neq \mathbf{y}$ 同为取值 $f^\star$ 的全局极小值点。由 $\theta = \tfrac12$ 处的严格弦不等式，它们的中点将满足
$f\bigl(\tfrac{\mathbf{x} + \mathbf{y}}{2}\bigr) < f^\star$，矛盾。由于强凸蕴含严格凸，剩下只需证明存在性。我们对 $C = \mathbb{R}^d$ 上的可微 $f$ 证明之，这已覆盖本书中的无约束损失；一般情形按同样步骤、使用 $f - \tfrac{\mu}{2}\|\cdot\|^2$ 在 $C$ 的某个内点处的次梯度即可。任取起点 $\mathbf{x}_0$。在
:eqref:`eq_mdl-opt-strong-convexity` 中，线性项至少为
$-\|\nabla f(\mathbf{x}_0)\|\,\|\mathbf{y} - \mathbf{x}_0\|$，因此当
$\|\mathbf{y} - \mathbf{x}_0\| > 2\|\nabla f(\mathbf{x}_0)\|/\mu$ 时有
$f(\mathbf{y}) > f(\mathbf{x}_0)$。于是下水平集 $\{\mathbf{y} : f(\mathbf{y}) \le f(\mathbf{x}_0)\}$ 有界，而 $f$ 的连续性保证它闭。连续函数在非空的有界闭集上必取得最小值，而这个下水平集上的最小值自动就是 $\mathbb{R}^d$ 上的全局最小值。
$\blacksquare$

关于 $C$ 与连续性的技术性假设只是为了排除那些在其定域边界处向上跳变的病态函数，本书的损失中从不出现这种情形。相比之下，$e^x$ 缺失的极小值点却出现在真实的机器学习中：练习
:exref:`ex_mdl-convexity-minimizer-existence` 把它直接追溯到线性可分数据上的逻辑斯谛回归。

### 收敛速率
:label:`subsec_mdl-convergence-rates`

凸性告诉我们梯度下降*在哪里*停下，却不告诉我们*多快*到达那里——而在速度上，朴素的凸性许诺得出奇地少。比较 $f(x) = x^2$ 与 $f(x) = x^4$：二者都严格凸、极小值点唯一为 $0$，但只有 $x^2$ 是强凸的。让我们对两个函数运行完全相同的梯度下降循环（$\eta = \tfrac18$，从 $x_0 = 1$ 出发）各 $10^4$ 步，看看它们的行为有多不同。

```{.python .input #mdl-convexity-strict-and-strong-convexity}
eta, steps = 1 / 8, 10_000
x2, x4 = np.ones(steps + 1), np.ones(steps + 1)  # iterates from x_0 = 1
for j in range(steps):                         # same start, same step
    x2[j + 1] = x2[j] - eta * 2 * x2[j]        # f(x) = x^2
    x4[j + 1] = x4[j] - eta * 4 * x4[j]**3     # f(x) = x^4
k = np.arange(1, steps + 1)
print('x^2: first k with x_k < 1e-6:', k[x2[1:] < 1e-6][0])
print('x^4: x_k * sqrt(k) at k = 1e2, 1e3, 1e4:',
      (x4[1:] * np.sqrt(k))[[99, 999, 9999]].round(3))
d2l.plot(k, [x4[1:]**4, x2[1:]**2], 'k', 'f(x_k)', xscale='log',
         yscale='log', ylim=(1e-12, 1), legend=['x^4', 'x^2'])
```

对比是戏剧性的。在 $x^2$ 上，每一步都以常数因子 $1 - 2\eta = 0.75$ 乘以迭代点，仅仅 $49$ 步就把它压到 $10^{-6}$ 之下；损失几乎立即跌出图像的底端。而在 $x^4$ 上，每一步把 $x_k$ 乘以 $1 - 4\eta x_k^2$，随着迭代点接近 $0$ 处平坦的谷底，这个收缩因子越来越贴近 $1$。打印出的乘积 $x_k\sqrt{k}$ 稳定在 $1$ 附近，表明 $x_k$ 只以 $1/\sqrt{k}$ 的速度衰减，$10{,}000$ 步之后仍停在 $0.01$。在双对数坐标图上，损失差距 $x_k^4$ 因此描出一条斜率为 $-2$ 的直线。严格凸排除了多个极小值点，却无法保证快速收敛；几何速率需要 $\mu > 0$。

接下来的两个命题把这个对比完全一般化：每个光滑的强凸函数都像 $x^2$ 那样以几何速率收敛，而没有 $\mu > 0$ 时我们只能保证 $O(1/k)$ 的衰减。两个证明都从 :numref:`subsec_mdl-gd-smoothness` 的**下降引理**出发：对 $L$-光滑的函数 $f$ 与梯度步
$\mathbf{x}_{k+1} = \mathbf{x}_k - \tfrac1L\nabla f(\mathbf{x}_k)$，

$$
f(\mathbf{x}_{k+1}) \;\le\; f(\mathbf{x}_k) - \frac{1}{2L}\, \|\nabla f(\mathbf{x}_k)\|^2.
$$

每一步都把目标至少降低 $\|\nabla f(\mathbf{x}_k)\|^2/(2L)$。在一般的非凸函数上，这只能证明梯度收缩到零。凸性补上了梯度与次优性差距之间缺失的一环：只要 $f(\mathbf{x}_k) - f^\star$ 仍然很大，梯度就必须大到足以继续取得进展，因此迭代点不可能在远离最优值的地方停滞。

**命题（光滑凸函数上的梯度下降）。** *设 $f$ 为凸且 $L$-光滑，极小值点为 $\mathbf{x}^\star$。步长 $\eta = 1/L$ 的梯度下降满足，对每个 $k \ge 1$，*

$$
f(\mathbf{x}_k) - f(\mathbf{x}^\star) \;\le\; \frac{L\, \|\mathbf{x}_0 - \mathbf{x}^\star\|^2}{2k}.
$$
:eqlabel:`eq_mdl-opt-rate-convex`

于是损失差距至少以 $1/k$ 的速度衰减，其尺度由光滑常数与到极小值点的初始距离的平方决定。给个数字：若 $L = 1$ 且 $\|\mathbf{x}_0 - \mathbf{x}^\star\| = 10$，则界为 $50/k$，保证在 $5{,}000$ 步之内差距低于 $10^{-2}$。

**证明。** 把下降引理与在 $\mathbf{x}_k$ 处朝最优点应用的一阶条件 :eqref:`eq_mdl-opt-first-order`（即
$f(\mathbf{x}_k) - f(\mathbf{x}^\star) \le \nabla f(\mathbf{x}_k)^\top(\mathbf{x}_k - \mathbf{x}^\star)$）结合起来：

$$
f(\mathbf{x}_{k+1}) - f(\mathbf{x}^\star)
\;\le\; \nabla f(\mathbf{x}_k)^\top (\mathbf{x}_k - \mathbf{x}^\star) - \frac{1}{2L} \|\nabla f(\mathbf{x}_k)\|^2.
$$

接下来是点睛之笔：配方，使右边变成两个到 $\mathbf{x}^\star$ 的平方距离之差，

$$
\begin{aligned}
\nabla f(\mathbf{x}_k)^\top (\mathbf{x}_k - \mathbf{x}^\star) &- \frac{1}{2L} \|\nabla f(\mathbf{x}_k)\|^2 \\
&= \frac{L}{2} \left( \|\mathbf{x}_k - \mathbf{x}^\star\|^2
- \left\|\mathbf{x}_k - \mathbf{x}^\star - \tfrac{1}{L}\nabla f(\mathbf{x}_k)\right\|^2 \right).
\end{aligned}
$$

注意第二个范数恰是 $\|\mathbf{x}_{k+1} - \mathbf{x}^\star\|^2$。对 $j = 0, \ldots, k - 1$ 求和，右边干净地裂项相消：

$$
\begin{aligned}
\sum_{j=0}^{k-1} \left( f(\mathbf{x}_{j+1}) - f(\mathbf{x}^\star) \right)
&\le \frac{L}{2} \left( \|\mathbf{x}_0 - \mathbf{x}^\star\|^2 - \|\mathbf{x}_k - \mathbf{x}^\star\|^2 \right) \\
&\le \frac{L}{2}\, \|\mathbf{x}_0 - \mathbf{x}^\star\|^2.
\end{aligned}
$$

由于下降引理保证 $f(\mathbf{x}_j)$ 从不增加，末项 $f(\mathbf{x}_k) - f(\mathbf{x}^\star)$ 是和中最小的一项，于是 $k\left(f(\mathbf{x}_k) - f(\mathbf{x}^\star)\right)$ 被总和界定。除以 $k$ 即得 :eqref:`eq_mdl-opt-rate-convex`。$\blacksquare$

这个证明有两点值得注意。第一，维数 $d$ 从未出现：一个有十亿个权重的模型，在同样的 $L$ 与初始距离下，享有完全相同的最坏情形保证。第二，求和之前，每步不等式的左边非负（$f(\mathbf{x}_{k+1}) - f^\star \ge 0$），这迫使
$\|\mathbf{x}_{k+1} - \mathbf{x}^\star\| \le \|\mathbf{x}_k - \mathbf{x}^\star\|$：
每一步都单调地靠近每一个极小值点。

加入强凸性，就把这个 $1/k$ 的衰减变成了几何速率。

**命题（强凸下的线性速率）。** *设 $f$ 为 $\mu$-强凸且 $L$-光滑，极小值点为 $\mathbf{x}^\star$。步长 $\eta = 1/L$ 的梯度下降满足*

$$
f(\mathbf{x}_k) - f(\mathbf{x}^\star)
\;\le\; \left(1 - \frac{\mu}{L}\right)^{k} \left( f(\mathbf{x}_0) - f(\mathbf{x}^\star) \right).
$$
:eqlabel:`eq_mdl-opt-rate-strong`

换句话说，每次迭代至少削去剩余损失差距的 $\mu/L = 1/\kappa$ 这么多份额。

**证明。** 证明分两个短步骤。第一，强凸性用次优性差距把梯度范数的平方从下方界定。把 :eqref:`eq_mdl-opt-strong-convexity` 的两边对 $\mathbf{y}$ 取最小：左边取得最小值 $f(\mathbf{x}^\star)$，而右边是关于 $\mathbf{y}$ 的简单二次函数，在
$\mathbf{y} = \mathbf{x} - \tfrac{1}{\mu}\nabla f(\mathbf{x})$ 处取得最小值，其值为
$f(\mathbf{x}) - \tfrac{1}{2\mu}\|\nabla f(\mathbf{x})\|^2$。整理得

$$
\frac12\, \|\nabla f(\mathbf{x})\|^2 \;\ge\; \mu \left( f(\mathbf{x}) - f(\mathbf{x}^\star) \right)
\qquad \textrm{for all } \mathbf{x}.
$$
:eqlabel:`eq_mdl-opt-pl`

第二，把 :eqref:`eq_mdl-opt-pl` 直接代入下降引理：

$$
\begin{aligned}
f(\mathbf{x}_{k+1}) - f(\mathbf{x}^\star)
&\le f(\mathbf{x}_k) - f(\mathbf{x}^\star) - \frac{1}{2L} \|\nabla f(\mathbf{x}_k)\|^2 \\
&\le \left(1 - \frac{\mu}{L}\right) \left( f(\mathbf{x}_k) - f(\mathbf{x}^\star) \right).
\end{aligned}
$$

把这个收缩应用 $k$ 次，证明即告完成。$\blacksquare$

细看这个证明的后半部分：它完全没有用到凸性，只用了不等式 :eqref:`eq_mdl-opt-pl`。我们将在 :numref:`subsec_mdl-beyond-convexity` 回到这个令人惊讶的事实。还请注意相对非强凸情形的巨大加速：现在达到相对精度 $\epsilon$ 大约需要 $\kappa \log(1/\epsilon)$ 步，而不是 $O(1/\epsilon)$ 步。在 $\kappa = 10^3$ 的本章贯穿二次函数上，要获得六位精度的损失差距，即 $(1 - 10^{-3})^k \le 10^{-6}$，按这个界大约需要 $13{,}800$ 步。

:eqref:`eq_mdl-opt-rate-strong` 在实践中有多紧？让我们在一个最小二乘问题上度量它，其 Hessian $\mathbf{X}^\top\mathbf{X}$ 按构造具有特征值 $1$ 与 $10$（$\mu = 1$，$L = 10$，$\kappa = 10$）。我们以 $\eta = 1/L$ 运行梯度下降，并追踪相邻损失差距的实际逐步比值
$(f(\mathbf{w}_{k+1}) - f^\star)/(f(\mathbf{w}_k) - f^\star)$。

```{.python .input #convexity-rate-check}
rng = np.random.default_rng()
Q, _ = np.linalg.qr(rng.normal(size=(20, 2)))  # orthonormal columns
R, _ = np.linalg.qr(rng.normal(size=(2, 2)))   # random rotation
X = Q @ np.diag([1.0, np.sqrt(10.0)]) @ R      # X^T X has eigenvalues 1, 10
y = rng.normal(size=20)
f = lambda w: 0.5 * ((X @ w - y) ** 2).sum()
mu, L = np.linalg.eigvalsh(X.T @ X)[[0, -1]]
w_star = np.linalg.lstsq(X, y, rcond=None)[0]
w, gaps = np.zeros(2), [f(np.zeros(2)) - f(w_star)]
for _ in range(60):                            # gradient descent, eta = 1/L
    w = w - X.T @ (X @ w - y) / L
    gaps.append(f(w) - f(w_star))
r = np.array(gaps[1:]) / np.array(gaps[:-1])   # per-step contraction of f - f*
print(f'mu = {mu:.4f}, L = {L:.4f}: bound 1 - mu/L = {1 - mu / L:.4f},'
      f' its square {(1 - mu / L)**2:.4f}')
print('first three ratios:', r[:3].round(4), ' largest ratio:', r.max().round(4))
```

我们的界承诺每步 $0.9$ 的收缩因子，但从第二步起，实测比值是 $0.81$——即 $(1 - \mu/L)^2$。（最初的那个比值取决于随机起始方向，逐次运行各不相同。）在 $\mathbf{X}^\top\mathbf{X}$ 的特征向量坐标下审视这个更新，就解释了发生了什么。取 $\eta = 1/L$，第一步把 $\mathbf{w} - \mathbf{w}^\star$ 的刚性特征分量乘以 $1 - L/L = 0$，将其彻底清除。在二维中只剩慢速分量；它到 $\mathbf{w}^\star$ 的距离每步缩小 $1 - \mu/L$，而对该距离为二次的损失差距因此每步缩小 $(1 - \mu/L)^2$。在更高维中，随着更快的特征分量衰减，比值爬向 $(1 - \mu/L)^2$。

我们简短的证明在收缩因子上让出了一个平方。更精细的分析表明，以 $\eta = 1/L$ 运行的梯度下降在*每个* $L$-光滑 $\mu$-强凸函数上实际每步把 $f - f^\star$ 收缩 $(1 - \mu/L)^2$ 倍 :cite:`Taylor.Hendrickx.Glineur.2018`，二次函数恰好取到等号；练习 :exref:`ex_mdl-convexity-distance-contraction`
证明密切相关的界 $\kappa(1 - \mu/L)^{2k}$。回到我们 $\kappa = 10^3$ 的贯穿二次函数：按我们的简单界，损失差距六位精度（到极小值点的距离三位精度）大约花 $13{,}800$ 步，按真实的 $(1 - \mu/L)^2$ 速率约花 $6{,}900$ 步，而按最优固定步长 $\eta = 2/(\mu + L)$ 则只要一半，即 $3{,}454$ 步。这恰是 :numref:`sec_mdl-gradient-based-optimization` 中在同一精度下为六位距离所数的 $6{,}908$ 步的一半。其中一个因子二来自我们证明的宽松，第二个来自步长的加倍。

## 识别凸性
:label:`subsec_mdl-recognizing-convexity`

全局最优性与干净的收敛速率只有在能判定某个损失函数是否凸的前提下才有用。手工计算 Hessian 很快变得乏味（而且在扭结处完全失效），因此实践中我们很少从头检验凸性。相反，我们通过从简单的凸构件组装来识别凸目标。

### 凸函数的微积分

四种初等运算保持凸性，而机器学习中几乎每一个凸损失都只用这四条规则从基本的凸原子构建而来。

1. **非负加权和。** 若 $f_1, \ldots, f_m$ 凸且
   $w_i \ge 0$，则 $\sum_i w_i f_i$ 凸：只需把每个 $f_i$ 的弦不等式乘以 $w_i$ 再相加。特别地，把逐样本的凸损失在训练集上取平均，总得到凸目标。
2. **仿射预复合。** 若 $f$ 凸，则
   $\mathbf{x} \mapsto f(\mathbf{A}\mathbf{x} + \mathbf{b})$ 也凸：仿射映射把 $\mathbf{x}$ 与 $\mathbf{y}$ 之间的线段按完全相同的权重 $\theta$ 带到其像之间的线段上，于是弦不等式直接转移。结果是，任何对模型*预测*凸的损失，对产生这些预测的*线性模型的权重*自动凸。
3. **逐点最大与上确界。** 若每个 $f_i$ 凸，则 $\max_i f_i$ 凸。最快的证明用上图：逐点最大的上图是个体的上图的交，而凸集的交是凸的。于是，任意一族仿射函数的上包络都是凸的，不管这族有多大。
4. **单调复合。** 若 $g$ 凸且 $h$ 既凸*又非减*，则复合 $h \circ g$ 凸。两行即可证明：

   $$
   h\bigl(g(\theta\mathbf{x} + (1-\theta)\mathbf{y})\bigr)
   \;\le\; h\bigl(\theta g(\mathbf{x}) + (1-\theta) g(\mathbf{y})\bigr)
   \;\le\; \theta\, h(g(\mathbf{x})) + (1-\theta)\, h(g(\mathbf{y})),
   $$

   其中第一个不等式用了 $g$ 的凸性与 $h$ 的单调性，第二个用了 $h$ 的凸性。不要忘记对 $h$ 的单调性要求：$h(t) = t^2$ 凸但不非减，把它与凸函数 $g(x) = x^2 - 1$ 复合得到的正是非凸的双井 $(x^2 - 1)^2$（加上 $x/2$ 后就是 $\phi$）。

这四条规则一举证认了几乎所有标准的凸损失。合页损失 $\max(0, 1 - y\,\mathbf{w}^\top\mathbf{x})$ 是 $\mathbf{w}$ 的两个仿射函数的最大值（规则 3 与 2）。$\ell_1$ 范数
$\|\mathbf{w}\|_1 = \sum_i \max(w_i, -w_i)$ 是仿射函数最大值之和（规则 1、3 与 2）。逻辑斯谛损失
$\log(1 + e^{-y\,\mathbf{w}^\top\mathbf{x}})$ 从标量函数
$t \mapsto \log(1 + e^t)$ 出发——它凸，因为其二阶导数
$e^t/(1 + e^t)^2$ 严格为正——先与仿射映射复合（规则 2），再在训练样本上求和（规则 1）。给其中任何一个加上岭惩罚 $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ 都产生强凸目标。不过要注意，在规则 3 下凸性并不自动升级为强凸性：$\max(x^2, 1 - x)$ 凸，但它在 $x^2 = 1 - x$ 的两个根之间的整段区间 $(-1.618, 0.618)$ 上都等于平坦的仿射线 $1 - x$，因此不是强凸的。

注意我们的清单里明显缺席的：与既非仿射也非凸的内层映射的复合。两层神经网络 $\mathbf{W}_2\,\mathrm{relu}(\mathbf{W}_1\mathbf{x})$ 关于其权重正是这样一种复合，而这正是凸性瓦解的确切位置
(:numref:`subsec_mdl-beyond-convexity`)。

### 对数-求和-指数与 Softmax 协方差

有一个基本损失恰好落在上面四条规则之外：位于每个 softmax 交叉熵损失核心的对数-求和-指数函数 $\mathrm{lse}(\mathbf{x}) = \log \sum_{i=1}^d e^{x_i}$。从几何上看，$\mathrm{lse}(\mathbf{x})$ 是 $\max_i x_i$ 的一个光滑上近似，超出量从不超过 $\log d$。与其硬塞进复合规则，不如直接通过它的 Hessian 证认其凸性——而它恰好有一个非常干净的概率论解释。

**命题（对数-求和-指数是凸的）。** *$\mathrm{lse}$ 在 $\mathbf{x}$ 处的 Hessian 为*

$$
\nabla^2 \mathrm{lse}(\mathbf{x}) = \mathrm{diag}(\mathbf{s}) - \mathbf{s}\mathbf{s}^\top,
\qquad \mathbf{s} = \mathrm{softmax}(\mathbf{x}),
$$
:eqlabel:`eq_mdl-opt-lse-hessian`

*它是从 $\mathbf{s}$ 中抽取的一个类别的独热编码的协方差矩阵。由于每个协方差矩阵都是 PSD 的，故 $\mathrm{lse}$ 凸。*

**证明。** 求一次导得
$\partial\, \mathrm{lse} / \partial x_i = e^{x_i} / \sum_k e^{x_k} = s_i$，因此
$\mathrm{lse}$ 的梯度就是 softmax 向量 $\mathbf{s}$。对 $s_i = e^{x_i}/\sum_k e^{x_k}$ 用商法则再求一次导，得

$$
\frac{\partial s_i}{\partial x_j}
= \frac{\delta_{ij}\, e^{x_i}}{\sum_k e^{x_k}} - \frac{e^{x_i}\, e^{x_j}}{\left(\sum_k e^{x_k}\right)^2}
= s_i\,(\delta_{ij} - s_j),
$$

这正是 $\mathrm{diag}(\mathbf{s}) - \mathbf{s}\mathbf{s}^\top$ 的 $(i, j)$ 元（与 :numref:`sec_mdl-matrix-calculus` 中导出的 softmax 雅可比矩阵相同）。现在设 $Y$ 为按概率 $P(Y = i) = s_i$ 抽取的随机类别下标，$\mathbf{e}_Y$ 为其独热向量。则 $\mathbb{E}[\mathbf{e}_Y] = \mathbf{s}$ 且
$\mathbb{E}[\mathbf{e}_Y \mathbf{e}_Y^\top] = \mathrm{diag}(\mathbf{s})$，
于是 Hessian 恰为
$\textrm{Cov}(\mathbf{e}_Y) = \mathrm{diag}(\mathbf{s}) - \mathbf{s}\mathbf{s}^\top$。
每个协方差矩阵都是 PSD 的；明确地，对任意方向 $\mathbf{v}$，

$$
\mathbf{v}^\top \nabla^2 \mathrm{lse}(\mathbf{x})\, \mathbf{v}
= \sum_i s_i v_i^2 - \left(\sum_i s_i v_i\right)^2
= \mathbb{E}\left[v_Y^2\right] - \left(\mathbb{E}[v_Y]\right)^2
= \textrm{Var}(v_Y) \;\ge\; 0. \;\blacksquare
$$

换言之，对数-求和-指数沿方向 $\mathbf{v}$ 的曲率不过就是坐标 $v_Y$ 在 softmax 分布下的方差。

三条实用推论立即随之而来。第一，作为 logits 的函数的交叉熵损失 $\ell(\mathbf{z}) = \mathrm{lse}(\mathbf{z}) - z_y$（真实类别为 $y$）等于对数-求和-指数减去一个线性项，因此凸。第二，softmax 回归
(:numref:`sec_softmax`) 把仿射的 logits $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$
送入 $\ell(\mathbf{z})$，由规则 2 损失对权重是凸的：在固定特征上训练线性分类器总是凸问题。第三，方差公式立即预言沿全一向量 $\mathbf{1}$ 存在一个*零*特征值，因为当所有分量 $v_i$ 相等时 $\textrm{Var}(v_Y) = 0$。这个平坦方向反映了平移不变性
$\mathrm{lse}(\mathbf{x} + c\mathbf{1}) = \mathrm{lse}(\mathbf{x}) + c$，
正是它使数值稳定的 softmax 成为可能。同一个雅可比矩阵 $\mathrm{diag}(\mathbf{s}) - \mathbf{s}\mathbf{s}^\top$ 也支配着每个注意力头的反向传播，其注意力权重是查询–键分数的 softmax
(:numref:`sec_attention-scoring-functions`)。

对数-求和-指数的曲率能有多大？如练习
:exref:`ex_mdl-convexity-smoothing-maximum` 所证明的，无论 logits 如何，其 Hessian 的任何特征值都不超过 $\tfrac12$，因此 $\tfrac12$ 是一个全局的光滑常数。这个天花板在哪里被逼近？损失在典型 logits 下的曲率又如何？下面我们抽取 $10{,}000$ 个随机的六类 logit 向量，用温度乘子 $c$ 对其缩放，并报告所有抽取中最大的 Hessian 特征值与中位数。

```{.python .input #convexity-lse-hessian}
z = rng.normal(size=(10_000, 6))               # 10,000 draws of six logits
print('  c   largest eigenvalue   median')
for c in (0.1, 1.0, 3.0, 10.0, 30.0):
    s = np.exp(c * z - (c * z).max(axis=1, keepdims=True))
    s /= s.sum(axis=1, keepdims=True)          # softmax of each row
    hess = s[:, :, None] * np.eye(6) - s[:, :, None] * s[:, None, :]
    top = np.linalg.eigvalsh(hess)[:, -1]      # largest eigenvalue per draw
    print(f'{c:5.1f}  {top.max():14.4f}  {np.median(top):12.4f}')
```

如所预言，最大特征值从不超过 $\tfrac12$，证实 softmax 交叉熵在每个温度下都是 $\tfrac12$-光滑的（关于 logits）。当 logits 很小（$c = 0.1$）时，softmax 在六个类别上接近均匀，曲率在 $\tfrac16$ 附近徘徊。在中等尺度下，典型曲率以接近 $0.3$ 的中位数达到峰值。然而把 $c$ 推大，就会出现分化：一次典型抽取变得异常自信（接近独热），其中位曲率坍向零——损失在自信的预测附近几乎完全平坦。与此同时，$10{,}000$ 次抽取的*最大值*爬向 $\tfrac12$，它来自那些最上面的两个 logits 几乎打平、softmax 把概率在两个类间均分的罕见抽取。

## 超越凸性
:label:`subsec_mdl-beyond-convexity`

深度神经网络并不具有凸的损失地形。在这最后一小节里，我们仅用两个标量权重说明原因，指出在凸性缺失时仍保持梯度下降线性收敛速率的更弱条件，并追问当存在无穷多全局极小值点时优化器如何选定其中一个。

### 非凸的网络

考虑 $f(a, b) = (ab - 1)^2$：一个在平方损失下依次堆叠两个标量权重的线性模型——可能的最简单的“深”网络。如
:numref:`fig_mdl-opt-factored-model` 所示，其全局极小值点构成双曲线 $\{ab = 1\}$。我们在 :numref:`subsec_mdl-why-convexity-matters` 中证明过任何凸函数的极小值点集必为凸集，然而双曲线显然不凸：两个极小值点 $(1, 1)$ 与 $(-1, -1)$ 的中点是原点 $(0, 0)$，那里 $f(0, 0) = 1$，远高于最小值 $0$。原点是一个驻点而非极小值点——其 Hessian
$\nabla^2 f(0, 0)$ 的特征值为 $\pm 2$，使其成为一个鞍点。

![双权重模型 $(ab-1)^2$。其极小值点构成双曲线 $ab=1$，它不凸：$(1,1)$ 与 $(-1,-1)$ 的中点是原点，那里 $f=1$ 且 Hessian 的特征值为 $\pm2$。](../img/mdl-opt-factored-model.svg)
:label:`fig_mdl-opt-factored-model`

真实的神经网络出于一个密切相关的结构性原因失去凸性。置换任何一层的隐藏单元——连同其入边与出边权重——不改变网络的输入–输出函数，因此每个极小值点都自动携带散布在参数空间中的大量对称副本。一般而言这些副本各不相同，而对其中两个取平均会改变函数并抬高损失，正如对 $(1, 1)$ 与 $(-1, -1)$ 取平均落在了原点的鞍点上。一个包含不同点却不包含其中点的极小值点集，不可能属于一个凸目标。

哪怕只有两个 ReLU 单元的微型网络也已显现这种失败。参数向量 $(w_1, v_1, w_2, v_2) = (1, 1, -1, 1)$ 在
$v_1\,\mathrm{relu}(w_1 x) + v_2\,\mathrm{relu}(w_2 x)$ 中计算 $|x|$，交换两个单元后计算出的仍是同一个 $|x|$。然而对两个参数向量取平均会把输入权重抵消为零，使网络塌缩成零函数。

### Polyak–Łojasiewicz 条件
:label:`subsec_mdl-pl-condition`

还记得强凸性下线性收敛速率的证明是怎么运作的吗？它*只*在第一步用了凸性，用来导出
:eqref:`eq_mdl-opt-pl`；第二步完全没有碰过凸性。那条中间不等式有自己的名字。下确界为 $f^\star$ 的函数 $f$ 以常数 $\mu > 0$ 满足 **Polyak–Łojasiewicz（PL）不等式**，如果对一切 $\mathbf{x}$ 有
$\tfrac12\|\nabla f(\mathbf{x})\|^2 \ge \mu\,(f(\mathbf{x}) - f^\star)$，这一条件由 Polyak 与
Łojasiewicz 于 1963 年独立提出 :cite:`Polyak.1963,Lojasiewicz.1963`。直观地说，它断言：梯度只允许在损失已经接近最优的地方才很小。

**命题（PL 下的线性速率）。** *设 $f$ 为 $L$-光滑、下有界且 $f^\star = \inf f$，并以常数 $\mu$ 满足 PL 不等式。则步长 $\eta = 1/L$ 的梯度下降满足
$f(\mathbf{x}_k) - f^\star \le (1 - \mu/L)^k\,(f(\mathbf{x}_0) - f^\star)$。*

**证明。** 逐字重复强凸性证明的后半：把下降引理与 PL 不等式结合，得
$f(\mathbf{x}_{k+1}) - f^\star \le (1 - \mu/L)(f(\mathbf{x}_k) - f^\star)$
:cite:`Karimi.Nutini.Schmidt.2016`，迭代 $k$ 次即完成证明。
$\blacksquare$

PL 条件之所以如此吸引人，在于它能容忍多少非凸性。PL 函数可以有多个极小值点、由极小值点构成的平坦流形，以及负曲率的区域。但有两件事不可商量的：每个驻点都必须是全局极小值点（因为
$\nabla f(\mathbf{x}) = \mathbf{0}$ 迫使 $f(\mathbf{x}) = f^\star$），*并且*
$f - f^\star$ 必须在远离极小值点集处至少以二次方增长。四次函数 $x^4$ 说明了第二个要求为何重要：它只有一个驻点，即其全局最小值，却不满 PL，因为
$\tfrac12 f'(x)^2 = 8x^6$ 无法在 $x \to 0$ 时保持在 $\mu x^4$ 之上（对任何 $\mu > 0$）。这一失败正是 :numref:`subsec_mdl-convergence-rates` 中梯度下降在 $x^4$ 上爬行的原因。总之，强凸蕴含 PL（如我们先前证明的），但反之不然。

非凸 PL 函数的经典例子是 $f(x) = x^2 + 3\sin^2 x$，其二阶导数 $2 + 6\cos 2x$ 一路下探到 $-4$，峰值在 $L = 8$。让我们在 $[-5, 5]$ 上数值估计它的 PL 常数，并以步长 $\eta = \tfrac1{16} = 1/(2L)$ 从 $x_0 = 4.5$ 运行梯度下降。（我们选 $1/(2L)$ 而非 $1/L$，因为在 $\eta = 1/L$ 下，局部收缩因子 $1 - f''(0)\,\eta$ 在原点处为零，会掩盖渐近速率。）在 $\eta = 1/(2L)$ 处，二次天花板保证每步下降 $\tfrac{3}{8L} f'(x_k)^2$，而 PL 不等式把它转化为收缩因子 $1 - \tfrac{3\mu}{4L}$。

```{.python .input #convexity-pl-rate}
f_pl = lambda x: x**2 + 3 * np.sin(x)**2       # nonconvex; f* = 0 at x = 0
df_pl = lambda x: 2 * x + 3 * np.sin(2 * x)
xs = np.linspace(-5, 5, 100001)
xs = xs[np.abs(xs) > 1e-3]                     # avoid 0/0 at the minimizer
mu = (0.5 * df_pl(xs)**2 / f_pl(xs)).min()
print(f'PL constant on [-5, 5]: mu = {mu:.4f}')
print(f"min f'' = {(2 + 6 * np.cos(2 * xs)).min():.2f}  (f is not convex)")
path = [4.5]
for _ in range(80):                            # gradient descent, eta = 1/16
    path.append(path[-1] - df_pl(path[-1]) / 16.0)
path = np.array(path)
ratios = f_pl(path[1:]) / f_pl(path[:-1])      # per-step contraction of f - f*
j = ratios.argmax()
print(f'guaranteed {1 - 3 * mu / 32:.4f}; largest ratio {ratios[j]:.4f}'
      f' from x = {path[j]:.2f}; last ratio {ratios[-1]:.4f}')
```

$[-5, 5]$ 上的 PL 常数为 $\mu \approx 0.1755$，而 $f''$ 的最小值为 $-4$：这个函数非凸却满足 PL。这个窗口就够了，因为在窗口之外，比值 $\tfrac12 f'(x)^2 / f(x)$ 保持在远高于此值的水平，并在 $|x| \to \infty$ 时趋于 $2$；练习
:exref:`ex_mdl-convexity-show-that-polyak-ojasiewicz` 证明了该界。

取这个 $\mu$，每步保证的因子约为 $0.98$。实测的最大比值约 $0.978$，来自 $x \approx 2.2$ 处，那里 $\tfrac12 f'(x)^2/f(x)$ 取得其最小值 $\mu$，因此保证在那里几乎取等。靠近极小值点时，比值稳定在 $0.25$。这个极限来自局部二次函数：在 $0$ 附近，$f \approx \tfrac12 f''(0)\,x^2$，其中 $f''(0) = 8$，每步把 $x$ 乘以 $1 - 8/16 = \tfrac12$，而对 $x$ 为二次的差距则乘以 $\tfrac14$。

PL 也可以只在空间的一部分上成立。对 $(ab - 1)^2$，梯度满足 $\tfrac12\|\nabla f\|^2 = 2(a^2 + b^2) f$，因此 PL 在区域 $\{a^2 + b^2 \ge r^2\}$ 上以常数 $2r^2$ 成立，而在原点的鞍点附近不存在任何常数。对宽网络的分析在内插解附近建立了这类局部 PL 不等式
:cite:`Liu.Zhu.Belkin.2022`，它给出了训练损失的速率，但对泛化什么也没说。

### 隐式偏置

当一个损失有许多全局极小值点时——无论凸与非凸——由优化器决定它到达哪一个：它具有**隐式偏置**。对深度学习而言，这不是什么猎奇现象。一个权重多于训练样本数的网络可以以许多方式拟合其数据，它们的训练损失相同，但在别处的预测各不相同，因此在其中做出选择就决定了模型如何泛化。最简单的情形是欠定最小二乘：样本少于权重，且 $\mathbf{X}$ 行满秩。每个梯度
$\mathbf{X}^\top(\mathbf{X}\mathbf{w} - \mathbf{y})$ 都位于 $\mathbf{X}$ 的行空间中，因此从 $\mathbf{w}_0 = \mathbf{0}$ 出发的迭代点从不离开它。于是极限就是行空间中的那个内插解，即伪逆计算的*最小范数*内插解（练习
:exref:`ex_mdl-svd-low-rank-ridgeless-gradient-descent`，见
:numref:`sec_mdl-svd-low-rank`）。对可分数据上的逻辑斯谛回归，损失根本没有极小值点，但迭代点的方向收敛到最大间隔分离超平面，即硬间隔支持向量机的解 :cite:`Soudry.Hoffer.Nacson.ea.2018`（练习
:exref:`ex_mdl-convexity-max-margin-bias`）。选定哪个极小值点取决于模型、损失、起点与更新规则。例如，一个固定的对角预条件子 $\mathbf{D}$ 会导向最小化 $\mathbf{w}^\top\mathbf{D}^{-1}\mathbf{w}$ 而非 $\|\mathbf{w}\|^2$ 的内插解（练习
:exref:`ex_mdl-convexity-implicit-bias-verified`），因此 Adam
(:numref:`sec_adam`) 的逐坐标步长未必选中梯度下降会选中的解。

本节的每个结果都假定使用精确梯度、且权重可在整个 $\mathbb{R}^d$ 上自由取值。训练使用只在平均意义下正确的迷你批量梯度
(:numref:`sec_mdl-stochastic-gradient-methods`)，而被限制在球、单纯形或半空间中的权重向量则需要
:numref:`sec_mdl-constrained-optimization-duality` 中的投影与乘子。

## 总结

凸函数位于其每条弦之下。对可微函数，这等价于位于每条切线之上；对二阶可微函数，等价于 Hessian 为 PSD；在角点处，次梯度取代了梯度。由于一个梯度就处处界定函数，驻点就是全局极小值点，而下降引理转化为梯度下降的全局速率：对光滑凸 $f$ 为
$L\|\mathbf{x}_0 - \mathbf{x}^\star\|^2/(2k)$，在强凸下每步收缩因子 $1 - \mu/L$，故约需 $\kappa\log(1/\epsilon)$ 步。琴生不等式是弦不等式对期望的版本，并给出 $D_{\textrm{KL}} \ge 0$。四条封闭规则证认了合页损失、$\ell_1$ 与逻辑斯谛损失；对数-求和-指数——进而 softmax 交叉熵——凸，因为其 Hessian 是一个协方差。网络损失一般非凸。凡 PL 不等式成立之处，线性速率无需凸性即存续；而在众多极小值点之中，由优化器的动力学挑选其一。

## 练习

1. **范数与最大值的次微分。** 从定义 :eqref:`eq_mdl-opt-subgradient` 出发计算每个次微分。
    1. 在每个 $\mathbf{x} \in \mathbb{R}^d$（包括 $\mathbf{x} = \mathbf{0}$）处计算 $\partial \|\mathbf{x}\|_2$。
    1. 设 $f(\mathbf{x}) = \max_i x_i$，并设
       $\mathcal{A}(\mathbf{x}) = \{i : x_i = f(\mathbf{x})\}$ 为其活跃坐标集。证明 $\partial f(\mathbf{x})$ 是 $\{\mathbf{e}_i : i \in \mathcal{A}(\mathbf{x})\}$ 的凸包。
       通过最大池化的反向传播把到来的梯度传给单个最大输入，因此它使用这个包的一个顶点 $\mathbf{e}_i$。假设有两个或更多输入打平。证明沿 $-\mathbf{e}_i$ 的一小步不减小 $f$。对哪些
       $\mathbf{g} \in \partial f(\mathbf{x})$，$-\mathbf{g}$ 是下降方向？其中哪一个使 $f$
       沿 $-\mathbf{g}/\|\mathbf{g}\|$ 的方向导数最负？
    1. 利用 (a) 与最优性判据 $\mathbf{0} \in \partial(\cdot)$ 最小化
       $\lambda\|\mathbf{w}\|_2 + \tfrac12\|\mathbf{w} - \mathbf{z}\|^2$（变量为
       $\mathbf{w} \in \mathbb{R}^d$），它给出 $\lambda\|\cdot\|_2$ 的邻近算子。把解的零模式与逐坐标软阈值
       $w_i = \mathrm{sign}(z_i)\max(|z_i| - \lambda, 0)$ 的零模式比较。当 $\mathbf{w}$ 收集某个隐藏单元的出边权重时，这个惩罚起什么作用？
   :exlabel:`ex_mdl-convexity-compute-full-subdifferential-f`

1. **凸组合与琴生不等式。** 以 $\sum_{i=1}^N \theta_i \mathbf{x}_i$（$\theta_i \ge 0$ 且
   $\sum_i \theta_i = 1$）表示 $N$ 个点的凸组合。
    1. 用对 $N$ 的归纳法证明：凸集 $C$ 包含其点的每个凸组合。这正是补全
       :numref:`subsec_mdl-convex-sets` 中凸包描述的那个包含关系。
    1. 把 (a) 应用于凸函数 $f$ 的上图，推导琴生不等式的有限形式 :eqref:`eq_mdl-opt-jensen-finite`。
    1. 设 $f$ 二阶可微，在一个包含随机变量 $Z$ 的取值（均值为 $m$、方差为 $s^2$）的区间上满足 $\alpha \le f'' \le \beta$。证明琴生差距
       $\mathbb{E}[f(Z)] - f(m)$ 介于 $\alpha s^2/2$ 与 $\beta s^2/2$ 之间。在正文的两点例子 $Z \in \{0, 2\}$、$f(x) = x^2$（$\alpha = \beta = 2$）上检验这些界。然后把结果应用于 $f = -\log$，对取值于
       $[a, b] \subset (0, \infty)$ 的 $Z$ 界定
       $\log \mathbb{E}[Z] - \mathbb{E}[\log Z]$。
   :exlabel:`ex_mdl-convexity-prove-jensen-s-finite`

1. **极小值点的存在性。** 设
   $\ell(\mathbf{w}) = \sum_i \log\bigl(1 + e^{-y_i \mathbf{w}^\top \mathbf{x}_i}\bigr)$
   为标签 $y_i \in \{\pm 1\}$ 的逻辑斯谛损失，并设 $\mathbf{X}$ 为行为 $\mathbf{x}_i^\top$ 的矩阵。:numref:`subsec_mdl-why-convexity-matters`
   的唯一性命题指出：严格凸函数至多有一个极小值点，而非空闭凸集（有非空内部）上的连续强凸函数恰有一个。
    1. 假设某个 $\mathbf{w}$ 对每个 $i$ 都满足
       $y_i \mathbf{w}^\top \mathbf{x}_i > 0$，即数据可被一个过原点的超平面线性分离。证明
       $\inf_{\mathbf{w}} \ell(\mathbf{w}) = 0$ 且 $\ell$ 没有极小值点。
    1. 证明当 $\mathbf{X}$ 列满秩时 $\ell$ 严格凸。为什么这与 (a) 不矛盾？
    1. 证明对每个 $\lambda > 0$ 与每个数据集，$\ell(\mathbf{w}) + \tfrac{\lambda}{2}\|\mathbf{w}\|^2$ 恰有一个极小值点。唯一性命题的哪个假设由惩罚补上了？
   :exlabel:`ex_mdl-convexity-minimizer-existence`

1. **超越凸性的 PL 条件。** 研究 $f(x) = x^2 + 3\sin^2 x$ 的代码单元在窗口 $[-5, 5]$ 上度量其 PL 常数 $\mu \approx 0.1755$。
    1. 对 $|x| \ge 5$ 从下方界定 $|f'(x)|$、从上方界定 $f(x)$。由此推出 PL 不等式 :eqref:`eq_mdl-opt-pl` 在整个 $\mathbb{R}$ 上以窗口内度量的常数成立。
    1. 设 $\mathbf{X} \in \mathbb{R}^{n \times d}$（$n < d$）行满秩，并设
       $f(\mathbf{w}) = \tfrac12\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$。
       证明 $f$ 不是强凸的、有无穷多极小值点，但以
       $\mu = \lambda_{\min}(\mathbf{X}\mathbf{X}^\top)$（即 $\mathbf{X}\mathbf{X}^\top$ 的最小特征值）满足 PL 不等式。此时步长 $\eta = 1/L$ 的梯度下降达到怎样的线性速率？$L$ 与 $\mathbf{X}\mathbf{X}^\top$ 有何关系？
   :exlabel:`ex_mdl-convexity-show-that-polyak-ojasiewicz`

1. [code] **距离的收缩。** ● 速率
   :eqref:`eq_mdl-opt-rate-strong` 对 $f - f^\star$ 保证每步因子
   $1 - \mu/L$，但速率检验单元度量的是
   $(1 - \mu/L)^2$。设 $f$ 二阶连续可微，满足
   $\mu \mathbf{I} \preceq \nabla^2 f \preceq L \mathbf{I}$，并设
   $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta \nabla f(\mathbf{x}_k)$。用到
   :numref:`sec_mdl-gradient-based-optimization` 的两个事实：二次天花板
   $f(\mathbf{y}) \le f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x}) + \tfrac{L}{2}\|\mathbf{y} - \mathbf{x}\|^2$
   与步长
   $\eta^\star = 2/(\mu + L)$——二次函数上最好的固定步长。
    1. 写
       $\nabla f(\mathbf{x}_k) = \bar{\mathbf{H}}_k (\mathbf{x}_k - \mathbf{x}^\star)$，
       其中
       $\bar{\mathbf{H}}_k = \int_0^1 \nabla^2 f\bigl(\mathbf{x}^\star + s(\mathbf{x}_k - \mathbf{x}^\star)\bigr)\,ds$。
       证明

       $$\|\mathbf{x}_{k+1} - \mathbf{x}^\star\| \le \max\bigl(|1 - \eta\mu|,\, |1 - \eta L|\bigr)\, \|\mathbf{x}_k - \mathbf{x}^\star\|.$$

    1. 取 $\eta = 1/L$ 与 $\kappa = L/\mu$。把 (a) 与在 $\mathbf{x}^\star$ 处取的下界 :eqref:`eq_mdl-opt-strong-convexity` 及二次天花板结合起来，证明
       $f(\mathbf{x}_k) - f^\star \le \kappa\,(1 - \mu/L)^{2k}\,(f(\mathbf{x}_0) - f^\star)$。
       从哪个 $k$ 起，这个界比 :eqref:`eq_mdl-opt-rate-strong` 更强？
    1. 预测在速率检验单元的 $\kappa = 10$ 设计上取 $\eta^\star = 2/11$ 时 $f - f^\star$ 的每步收缩。
       （提示：两个特征分量都被绝对值为 $9/11$ 的数相乘。）通过修改该单元中的步长验证这个预测，并解释为什么与 $\eta = 1/L$ 时不同，第一个比值不再特殊。
   :exlabel:`ex_mdl-convexity-distance-contraction`

1. **光滑化最大值。** ● 仿射函数的最大值——合页型与最坏情形目标的形状——在两段打平之处有一个扭结。对温度 $\tau > 0$，设
   $\mathrm{lse}_\tau(\mathbf{z}) = \tau\, \mathrm{lse}(\mathbf{z}/\tau)$（$\mathbf{z} \in \mathbb{R}^m$）。这一光滑化技术归功于
   :citet:`Nesterov.2005`。
    1. 证明
       $\max_j z_j \le \mathrm{lse}(\mathbf{z}) \le \max_j z_j + \log m$，
      并推出
       $\max_j z_j \le \mathrm{lse}_\tau(\mathbf{z}) \le \max_j z_j + \tau\log m$。
    1. 用 :eqref:`eq_mdl-opt-lse-hessian` 证明 $\nabla^2 \mathrm{lse}_\tau(\mathbf{z})$ 的最大特征值至多为
       $1/(2\tau)$，方法是把 $\textrm{Var}(v_Y)$ 用某个选得好的常数 $c$ 的
       $\mathbb{E}[(v_Y - c)^2]$ 界定。这个界能取到吗？
    1. 设 $F(\mathbf{w}) = \max_j (\mathbf{A}\mathbf{w} + \mathbf{r})_j$ 与
       $F_\tau(\mathbf{w}) = \mathrm{lse}_\tau(\mathbf{A}\mathbf{w} + \mathbf{r})$，
       并假设 $F_\tau$ 在 $\mathbf{w}_0$ 的距离 $R$ 内有一个极小值点。用 (b) 证明 $F_\tau$ 是 $L$-光滑的，其中
       $L = \|\mathbf{A}\|_2^2/(2\tau)$，且在 $F_\tau$ 上以 $\eta = 1/L$ 运行 $k$ 步梯度下降给出

       $$F(\mathbf{w}_k) - \min F \le \tau \log m + \frac{\|\mathbf{A}\|_2^2 R^2}{4\tau k}.$$

       选择 $\tau$ 使这个界最小，并给出保证精度 $\epsilon$ 的步数。当误差为 $O(LR^2/k^2)$ 的加速方法取代梯度下降时，步数如何变化？
   :exlabel:`ex_mdl-convexity-smoothing-maximum`

1. [code] **隐式偏置与优化器。** ● 练习
   :exref:`ex_mdl-svd-low-rank-ridgeless-gradient-descent`（见
   :numref:`sec_mdl-svd-low-rank`）在纸面上证明了：对
   $\tfrac12\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$（其中
   $\mathbf{X} \in \mathbb{R}^{n \times d}$，$n < d$，行满秩）以 $\mathbf{w}_0 = \mathbf{0}$ 出发的梯度下降保持在 $\mathbf{X}$ 的行空间中，并收敛到最小范数内插解
   $\mathbf{X}^+\mathbf{y}$。这里起点固定在
   $\mathbf{w}_0 = \mathbf{0}$，而算法在变。取一个随机的 $4 \times 10$ 线性方程组，比较每种方法的极限及其范数与 `np.linalg.pinv(X) @ y`。
    1. 以
       $\eta = 1/\lambda_{\max}(\mathbf{X}^\top \mathbf{X})$ 运行梯度下降，并用投影子 $\mathbf{I} - \mathbf{X}^+\mathbf{X}$ 追踪 $\mathbf{w}_k$ 与行空间正交的分量的范数。
    1. 重球动量更新
       $\mathbf{w}_{k+1} = \mathbf{w}_k - \eta\nabla f(\mathbf{w}_k) + \beta(\mathbf{w}_k - \mathbf{w}_{k-1})$。
       证明其迭代点保持在行空间中，并预测其极限。用 (a) 的步长与 $\beta = 0.9$ 验证预测。
    1. 把更新换成对角预条件的步
       $\mathbf{w}_{k+1} = \mathbf{w}_k - \eta\, \mathbf{D} \mathbf{X}^\top (\mathbf{X}\mathbf{w}_k - \mathbf{y})$，
       其中 $\mathbf{D}$ 是元素从 $[0.1, 10]$ 中均匀抽取的固定对角矩阵，且
       $\eta = 1/\lambda_{\max}(\mathbf{D}^{1/2} \mathbf{X}^\top \mathbf{X} \mathbf{D}^{1/2})$。
       用代换 $\mathbf{u} = \mathbf{D}^{-1/2}\mathbf{w}$ 以闭式求出极限，并数值验证。极限仍是最小范数内插解吗？这对 Adam 这类逐坐标步长（
       :numref:`sec_adam`）表现得像 $\mathbf{D}$ 的自适应方法的隐式偏置意味着什么？
    1. 运行精确的循环坐标下降 1000 轮，取
       $\mathbf{A} = \mathbf{X}^\top \mathbf{X}$、
       $\mathbf{b} = \mathbf{X}^\top \mathbf{y}$，并对 $j = 1, \ldots, d$ 依次使用更新
       $w_j \leftarrow (b_j - \sum_{i \ne j} A_{ji} w_i)/A_{jj}$。检查极限是否内插数据。它是最小范数内插解吗？行空间论证的哪一步失效了？以均匀随机抽取的坐标顺序重复运行三次。极限是否依赖抽取顺序？
   :exlabel:`ex_mdl-convexity-implicit-bias-verified`

1. [extended] **梯度下降的最大间隔偏置。** ●● 在能被一个过原点的超平面分离的数据上，逻辑斯谛损失没有极小值点
   （练习 :exref:`ex_mdl-convexity-minimizer-existence` 的 (a) 部分）。
   :citet:`Soudry.Hoffer.Nacson.ea.2018` 证明，其上的梯度下降仍沿一个确定的方向发散：迭代点满足
   $\mathbf{w}_k = \hat{\mathbf{w}} \log k + \boldsymbol{\rho}_k$，其中
   $\boldsymbol{\rho}_k$ 对几乎每个数据集都有界，而

   $$\hat{\mathbf{w}} = \mathop{\mathrm{argmin}}_{\mathbf{w}} \|\mathbf{w}\| \quad \textrm{subject to} \quad y_i \mathbf{w}^\top \mathbf{x}_i \ge 1 \textrm{ for all } i$$

   是硬间隔 SVM 的解，间隔为
   $\gamma = 1/\|\hat{\mathbf{w}}\|$。向量 $\hat{\mathbf{w}}$ 由
   $\hat{\mathbf{w}} = \sum_i \alpha_i y_i \mathbf{x}_i$
   （$\alpha_i \ge 0$）刻画，其中除非
   $y_i \hat{\mathbf{w}}^\top \mathbf{x}_i = 1$，否则 $\alpha_i = 0$；取等号的点就是支持向量。
    1. 启发式地导出这个方向。在间隔 $q = y_i \mathbf{w}^\top \mathbf{x}_i$ 中把逻辑斯谛损失换成其尾部 $e^{-q}$，并设
       $\mathbf{w}_k = g(k)\,\mathbf{u} + O(1)$，其中 $\|\mathbf{u}\| = 1$、$g(k) \to \infty$。证明负梯度渐近地是具有最小间隔 $y_i \mathbf{u}^\top \mathbf{x}_i$ 的点 $y_i\mathbf{x}_i$ 的非负组合。由此推出 $\mathbf{u}$ 与 $\hat{\mathbf{w}}$ 成正比。
    1. 导出增长率。在梯度流 $\dot{\mathbf{w}} = -\nabla \ell(\mathbf{w})$ 中只保留支持向量，证明
       $\dot g \approx c\, e^{-\gamma g}$（某个常数 $c > 0$），并推出
       $\|\mathbf{w}(t)\| \approx \|\hat{\mathbf{w}}\| \log t$。
    1. 取支持向量 $\mathbf{x}_1 = (0.5, 1.5)$ 与
       $\mathbf{x}_2 = (1.5, 0.5)$，标签为 $+1$，其负向量标签为 $-1$，再加 12 个随机点（每类 6 个），满足
       $y_i \hat{\mathbf{w}}^\top \mathbf{x}_i > 1$，其中
       $\hat{\mathbf{w}} = (\tfrac12, \tfrac12)$。设 $\mathbf{X}$ 为行为 $\mathbf{x}_i^\top$ 的
       $16 \times 2$ 矩阵。从 $\mathbf{w}_0 = \mathbf{0}$ 出发、以
       $\eta = 1/\|\mathbf{X}\|_2^2$ 对求和的逻辑斯谛损失运行 $10^6$ 步梯度下降，向量化 NumPy 下只需数秒。在对数轴的 $k$ 上画出范数 $\|\mathbf{w}_k\|$、训练损失、$\mathbf{w}_k$ 与 $\hat{\mathbf{w}}$ 之间的夹角，以及间隔差距
       $\gamma - \min_i y_i \mathbf{w}_k^\top \mathbf{x}_i / \|\mathbf{w}_k\|$。把 $\|\mathbf{w}_k\|$ 对 $\log k$ 的斜率与 (b) 比较。
    1. 训练误差在前几步内就降到零。在 $k = 10^3$ 与 $k = 10^6$ 之间，间隔差距与训练损失各改变了多少倍？这一比较对“训练误差一降为零就停止训练”意味着什么？
   :exlabel:`ex_mdl-convexity-max-margin-bias`

1. **对数配分函数的凸性。** 本练习把对数-求和-指数命题推广到
   :numref:`sec_mdl-exponential-family` 所依赖的对数配分函数。对有限集
   $\mathcal{X}$、权重 $h(x) > 0$、统计量
   $\mathbf{T}(x) \in \mathbb{R}^p$ 与自然参数
   $\boldsymbol{\eta} \in \mathbb{R}^p$（这里不是步长），令
   $A(\boldsymbol{\eta}) = \log\sum_{x \in \mathcal{X}} h(x)\exp(\boldsymbol{\eta}^\top\mathbf{T}(x))$
   与 $p_{\boldsymbol{\eta}}(x) = h(x)\exp(\boldsymbol{\eta}^\top\mathbf{T}(x) - A(\boldsymbol{\eta}))$。
    1. 证明 $\nabla A(\boldsymbol{\eta}) = \mathbb{E}_{\boldsymbol{\eta}}[\mathbf{T}]$
       与 $\nabla^2 A(\boldsymbol{\eta}) = \textrm{Cov}_{\boldsymbol{\eta}}[\mathbf{T}]$，
      其中期望与协方差都在 $p_{\boldsymbol{\eta}}$ 下取。
    1. 推出 $A$ 凸，且严格凸当且仅当没有非零的 $\mathbf{v}$ 使 $\mathbf{v}^\top\mathbf{T}(x)$
       在 $\mathcal{X}$ 上为常数。
    1. 取 $\mathcal{X} = \{1, \ldots, d\}$、$\mathbf{T}(x) = \mathbf{e}_x$、$h \equiv 1$ 恢复
       :eqref:`eq_mdl-opt-lse-hessian`，并指出 $A$ 在哪个方向上是平坦的。
    1. 对统计量平均值为
       $\bar{\mathbf{T}} = \tfrac1n\sum_i \mathbf{T}(x_i)$ 的观测 $x_1, \ldots, x_n$，证明平均负对数似然
       $A(\boldsymbol{\eta}) - \boldsymbol{\eta}^\top\bar{\mathbf{T}} - \tfrac1n\sum_i \log h(x_i)$
       对 $\boldsymbol{\eta}$ 凸，且极小值点满足
       $\mathbb{E}_{\boldsymbol{\eta}}[\mathbf{T}] = \bar{\mathbf{T}}$
       （矩匹配）。对 (c) 的 softmax 情形，为什么当某个类别从未被观测到时不存在极小值点？
   :exlabel:`ex_mdl-convexity-log-partition`

[Discussions](https://d2l.discourse.group/t/36830)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §35.3]{.kicker}

凸性<br>**凸集 · 弦、切线与 Hessian · 次梯度 · 琴生不等式 · 收敛速率 · PL 条件**
:::
:::

::: {.slide title="驻点何时全局最优？"}
[Motivation]{.kicker}

取 $\eta = 1/L$ 的梯度下降能可靠地到达一个 $\nabla f(\mathbf{x}) \approx \mathbf{0}$ 的点，牛顿法还能更快。然而仅有局部驻点性，无法告诉我们是否在别处还藏着一个深得多的谷：

::: {.cols}
::: {.col}
- **实验（在 $[-1.5, 1.5]$ 上 $500$ 个随机起点）：** 对两个一维函数运行完全相同的梯度下降（$600$ 步，$\eta = 0.05$）：
  - **二次碗** $f(x) = (x - \tfrac12)^2$：每一次运行都收敛到唯一的全局极小值 $x^\star = 0.5$。
  - **倾斜双井** $\phi(x) = (x^2 - 1)^2 + \tfrac12 x$：大约 $46\%$ 的运行被困在 $x \approx 0.93$（$\phi \approx 0.48$），比 $x \approx -1.06$（$\phi \approx -0.52$）处的全局极小值差了几乎整整一个单位。
:::

::: {.col}
- **几何分界：** 在碗上任意两点之间画出的每一条弦都位于其图像之上，而横跨双井中央隆起的弦却从曲线下方切过。
- **凸性换来什么：** 在凸函数上，每条切线超平面都全局地低估目标——把 $\nabla f(\mathbf{x}^\star) = \mathbf{0}$ 变成全局最优性的铁证。
:::
:::
:::

::: {.slide title="凸集：线段留在集合之内"}
[Convex Sets]{.kicker}

::: {.cols .vc}
::: {.col}
集合 $C \subseteq \mathbb{R}^d$ 是**凸**的，如果对一切 $\theta \in [0, 1]$，连接任意两点 $\mathbf{x}, \mathbf{y} \in C$ 的线段完全留在 $C$ 内：

$$\theta\mathbf{x} + (1 - \theta)\mathbf{y} \in C$$

- **非凸反例：** 圆环 $\{1 \le \|\mathbf{x}\|_2 \le 2\}$ 包含 $(\pm\tfrac32, 0)$，但它们的中点 $\mathbf{0}$ 落在中央的空洞里。
- **三个核心族：**
  1. **超平面与半空间：** $\{\mathbf{x} : \mathbf{a}^\top\mathbf{x} = b\}$ 与 $\{\mathbf{x} : \mathbf{a}^\top\mathbf{x} \le b\}$（由线性性）。
  2. **范数球：** 任意范数的 $\{\mathbf{x} : \|\mathbf{x}\| \le r\}$（由三角不等式与齐次性）。
  3. **概率单纯形：** $\Delta = \{\mathbf{p} \succeq \mathbf{0} : \mathbf{1}^\top\mathbf{p} = 1\}$。
:::

::: {.col .fig}
@fig:mdl-opt-convex-vs-nonconvex-set
:::
:::
:::

::: {.slide title="交与凸包构造新集合"}
[Convex Sets]{.kicker}

::: {.cols .vc}
::: {.col}
- **任意交保持凸性：** 若每个 $C_i$ 凸，则 $\bigcap_{i \in \mathcal{I}} C_i$ 凸（例如单纯形 $\Delta$ 与 PSD 锥 $\mathbb{S}_+^d$）。
- **凸包（从内向外）：** 包含 $S$ 的最小凸集是全部凸组合构成的集合：
  $$\mathrm{conv}(S) = \left\{\sum_{i=1}^m \theta_i \mathbf{x}_i : \mathbf{x}_i \in S,\; \theta_i \ge 0,\; \sum_{i=1}^m \theta_i = 1\right\}$$
:::

::: {.col .fig}
@fig:ch35-opt-intersection-hull
:::
:::
:::

::: {.slide title="零阶判据：弦位于图像之上"}
[Convex Functions]{.kicker}

::: {.cols .vc}
::: {.col}
定义在凸集 $C$ 上的函数 $f : C \to \mathbb{R}$ 是**凸**的，如果每条弦都位于其图像之上或其上（$\theta \in [0, 1]$）：

$$f\big(\theta\mathbf{x} + (1 - \theta)\mathbf{y}\big) \le \theta\,f(\mathbf{x}) + (1 - \theta)\,f(\mathbf{y})$$

- **上图：** $f$ 凸当且仅当 $\mathrm{epi}(f) = \{(\mathbf{x}, t) : t \ge f(\mathbf{x})\}$ 是凸集。
- **下水平集：** 凸函数的每个下水平集 $\{\mathbf{x} : f(\mathbf{x}) \le c\}$ 都是凸的（尽管对 $\sqrt{|x|}$ 逆命题不成立）。
:::

::: {.col .fig}
@fig:ch35-opt-epigraph-sublevel
:::
:::
:::

::: {.slide title="凸函数的每个局部极小值都是全局的"}
[Global Optimality]{.kicker}

::: {.cols .vc}
::: {.col}
零阶的弦不等式立即排除了虚假的局部极小值：

- **定理：** 若 $f$ 在凸集 $C$ 上凸，则 $f$ 在 $C$ 上的每个局部极小值点 $\mathbf{x}^\star$ 都是全局极小值点。
- **三行证明：** 对任意 $\mathbf{y} \in C$ 与小 $\theta > 0$，点 $\mathbf{z}_\theta = (1 - \theta)\mathbf{x}^\star + \theta\mathbf{y}$ 落在 $\mathbf{x}^\star$ 为极小的局部邻域内：
  $$f(\mathbf{x}^\star) \le f(\mathbf{z}_\theta) \le (1 - \theta)f(\mathbf{x}^\star) + \theta f(\mathbf{y})$$
- 两边减去 $(1-\theta)f(\mathbf{x}^\star)$ 并除以 $\theta > 0$，即得对一切 $\mathbf{y} \in C$ 有 $f(\mathbf{x}^\star) \le f(\mathbf{y})$。
:::

::: {.col .fig}
@fig:mdl-opt-local-equals-global
:::
:::
:::

::: {.slide title="倾斜双井上的竞争盆地"}
[Global Optimality]{.kicker}

从 $[-1.5, 1.5]$ 上 $500$ 个均匀随机初始点出发、运行 $600$ 步梯度下降（$\eta = 0.05$），对比 $(x - \tfrac12)^2$ 的单一盆地与 $\phi(x) = (x^2 - 1)^2 + \tfrac12 x$ 的两个盆地：

@!convexity-basins

- 分隔 $\phi$ 两个盆地的局部极大值是 $\phi'(x) = 4x^3 - 4x + \tfrac12 = 0$ 在 $x_{\max} \approx 0.127$ 的中间根，因此有 $(1.5 - 0.127)/3 \approx 45.8\%$ 的起点落入次优的右井。
:::

::: {.slide title="一阶判据：切线低估 f"}
[Convex Functions]{.kicker}

::: {.cols .vc}
::: {.col}
当 $f$ 在凸集 $C$ 上可微时，凸性等价于要求任意点 $\mathbf{x} \in C$ 处的切超平面是对一切 $\mathbf{y} \in C$ 的 $f$ 的**全局低估器**：

$$f(\mathbf{y}) \ge f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x})$$

- **为什么它驱动优化证明：** 在 $\mathbf{x}$ 处计算的*单个*梯度，就在整个定义域上从下方界定 $f(\mathbf{y})$。
- **立得的最优性证书：** 若 $\nabla f(\mathbf{x}^\star) = \mathbf{0}$，则对每个 $\mathbf{y} \in C$ 有 $f(\mathbf{y}) \ge f(\mathbf{x}^\star) + \mathbf{0}^\top(\mathbf{y} - \mathbf{x}^\star) = f(\mathbf{x}^\star)$。
:::

::: {.col .fig}
@fig:mdl-opt-chord-above-graph
:::
:::
:::

::: {.slide title="二阶判据：半正定 Hessian"}
[Convex Functions]{.kicker}

当 $f$ 在*开*凸集 $C$ 上二阶可微时，$f$ 凸当且仅当其 Hessian 矩阵处处半正定：

$$\nabla^2 f(\mathbf{x}) \succeq \mathbf{0} \iff \mathbf{v}^\top \nabla^2 f(\mathbf{x})\,\mathbf{v} \ge 0 \qquad \forall\,\mathbf{x} \in C,\; \mathbf{v} \in \mathbb{R}^d$$

- **几何解释：** 每条一维切片 $g(t) = f(\mathbf{x} + t\mathbf{v})$ 都有非负二阶导数 $g''(0) = \mathbf{v}^\top \nabla^2 f(\mathbf{x})\mathbf{v} \ge 0$，因此曲面沿每个方向向上弯曲。
- **一行证认的常用例子：**
  - *二次函数：* $f(\mathbf{x}) = \tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x} + \mathbf{b}^\top\mathbf{x}$ 有 $\nabla^2 f(\mathbf{x}) = \mathbf{A}$，故凸 $\iff \mathbf{A} \succeq \mathbf{0}$。
  - *线性最小二乘：* $f(\mathbf{w}) = \tfrac12\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ 有 $\nabla^2 f(\mathbf{w}) = \mathbf{X}^\top\mathbf{X}$，且对一切 $\mathbf{v}$ 有 $\mathbf{v}^\top\mathbf{X}^\top\mathbf{X}\mathbf{v} = \|\mathbf{X}\mathbf{v}\|^2 \ge 0$。
  - *标量原子：* $e^x$（$f'' = e^x > 0$）、$x > 0$ 上的 $-\log x$（$f'' = 1/x^2 > 0$）、以及 $x > 0$ 上的 $x\log x$（$f'' = 1/x > 0$）。
:::

::: {.slide title="三种刻画如何相互证明"}
[Equivalence Proof]{.kicker}

::: {.cols .vc}
::: {.col}
三个判据定义的恰是同一类光滑函数：

- **0 阶 $\Rightarrow$ 1 阶：** 在 $\mathbf{x} + \theta(\mathbf{y} - \mathbf{x})$ 处的弦不等式除以 $\theta$，再令 $\theta \downarrow 0$。
- **1 阶 $\Rightarrow$ 0 阶：** 在 $\mathbf{z} = \theta\mathbf{x} + (1-\theta)\mathbf{y}$ 处朝 $\mathbf{x}$ 与 $\mathbf{y}$ 各应用一次切线界，再取加权和。
- **1 阶 $\iff$ 2 阶：** 沿 $\mathbf{x} + t(\mathbf{y}-\mathbf{x})$ 作一维泰勒展开，切线上方的差距为 $\tfrac12(\mathbf{y}-\mathbf{x})^\top\nabla^2 f(\mathbf{z}_\tau)(\mathbf{y}-\mathbf{x}) \ge 0$。
:::

::: {.col .fig .big}
@fig:ch35-opt-three-tests-triangle
:::
:::
:::

::: {.slide title="在代码中检验弦、切线与 Hessian"}
[Empirical Verification]{.kicker}

在 $[-1.5, 1.5]^d$ 上采样 $1{,}000$ 个随机点对，检验最小二乘 $\tfrac12\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ 与双井 $\phi(x)$ 的全部三个条件：

@!convexity-three-lenses

::: {.d2l-note}
**数值检验的不对称性：** 一条正的弦差距或切线差距就是完整的反例，足以*反驳*双井的凸性（$\phi''(0) = -4 < 0$）；而为最小二乘*证明*凸性则需要解析证明 $\mathbf{X}^\top\mathbf{X} \succeq \mathbf{0}$。
:::
:::

::: {.slide title="严格凸、强凸与二次地板"}
[Strong Convexity]{.kicker}

朴素的甚至严格的凸性都允许任意平坦的区域，使梯度下降在其中爬行（例如 $f(x) = x^4$ 在 $x = 0$ 附近，$f''(0) = 0$）。**$\mu$-强凸性**（$\mu > 0$）要求 $f(\mathbf{x}) - \tfrac{\mu}{2}\|\mathbf{x}\|^2$ 是凸的：

$$f(\mathbf{y}) \ge f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x}) + \frac{\mu}{2}\|\mathbf{y} - \mathbf{x}\|^2 \qquad \forall\,\mathbf{x}, \mathbf{y}$$

- **矩阵刻画：** 对二阶可微的 $f$，$\mu$-强凸当且仅当处处有 $\nabla^2 f(\mathbf{x}) \succeq \mu\mathbf{I}$（每个 Hessian 特征值都至少为 $\mu$）。
- **存在性与唯一性：** 闭凸集上每个连续的 $\mu$-强凸函数都有有界的下水平集，因而拥有*唯一的*全局极小值点 $\mathbf{x}^\star$。
- **为什么权重衰减有助于优化：** 给任何凸损失加上 $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$，立即令目标 $\lambda$-强凸。
:::

::: {.slide title="曲率夹层与条件数"}
[Strong Convexity]{.kicker}

::: {.cols .vc}
::: {.col}
把 $\mu$-强凸与 $L$-光滑（$\mu\mathbf{I} \preceq \nabla^2 f(\mathbf{x}) \preceq L\mathbf{I}$）结合起来，在每个点 $\mathbf{x}$ 处把 $f(\mathbf{y})$ 夹在两条切抛物线之间：

- **二次地板（$\mu$）：**
  $$f(\mathbf{y}) \ge f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y}-\mathbf{x}) + \tfrac{\mu}{2}\|\mathbf{y}-\mathbf{x}\|^2$$
- **二次天花板（$L$）：**
  $$f(\mathbf{y}) \le f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y}-\mathbf{x}) + \tfrac{L}{2}\|\mathbf{y}-\mathbf{x}\|^2$$
- **一般条件数：** $\kappa = L/\mu \ge 1$（右图 $\tfrac12 x^2 + 3\log\cosh x$ 有 $\mu = 1, L = 4 \implies \kappa = 4$）。
:::

::: {.col .fig}
![](../img/mdl-opt-convexity-hierarchy.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="次梯度：角点处的支撑超平面"}
[Nonsmooth Convexity]{.kicker}

::: {.cols .vc}
::: {.col}
$\|\mathbf{x}\|_1$ 与合页损失 $\max(0, 1 - z)$ 等非光滑凸损失带有梯度不存在的扭结。向量 $\mathbf{g} \in \mathbb{R}^d$ 是 $f$ 在 $\mathbf{x}$ 处的**次梯度**，如果它对一切 $\mathbf{y}$ 定义了一条全局支撑超平面：

$$f(\mathbf{y}) \ge f(\mathbf{x}) + \mathbf{g}^\top(\mathbf{y} - \mathbf{x})$$

- **次微分 $\partial f(\mathbf{x})$：** $\mathbf{x}$ 处全体次梯度的集合（例如 $\partial|x|(0) = [-1, 1]$）。
- **普适最优性规则：** $\mathbf{x}^\star$ 是 $f$ 的全局极小值点当且仅当 $\mathbf{0} \in \partial f(\mathbf{x}^\star)$。
:::

::: {.col .fig}
@fig:mdl-opt-subgradient-fan
:::
:::
:::

::: {.slide title="琴生不等式：凸函数的期望"}
[Consequences of Convexity]{.kicker}

::: {.cols .vc}
::: {.col}
对任意凸的 $f : C \to \mathbb{R}$ 与均值 $\mathbf{m} = \mathbb{E}[\mathbf{Z}]$ 的随机向量 $\mathbf{Z} \in C$：

$$f\big(\mathbb{E}[\mathbf{Z}]\big) \le \mathbb{E}\big[f(\mathbf{Z})\big]$$

- **三行证明：** 取次梯度 $\mathbf{g} \in \partial f(\mathbf{m})$，使 $f(\mathbf{Z}) \ge f(\mathbf{m}) + \mathbf{g}^\top(\mathbf{Z} - \mathbf{m})$；取期望即消去线性项 $\mathbf{g}^\top\mathbb{E}[\mathbf{Z} - \mathbf{m}] = 0$。
- **严格等式证书：** 对严格凸的 $f$，等式成立当且仅当 $\mathbf{Z} = \mathbf{m}$ 几乎必然成立。
:::

::: {.col .fig}
@fig:ch35-opt-jensen-gap-variance
:::
:::
:::

::: {.slide title="琴生不等式证明 KL 散度 ≥ 0"}
[Information Theory]{.kicker}

琴生不等式是概率、统计与变分推断中诸多基本不等式背后的主力工具：

- **KL 散度的非负性（吉布斯不等式）：** 对分布 $p, q$，取 $R = q(Z)/p(Z)$（$Z \sim p$），对严格凸函数 $-\log$ 应用琴生不等式：
  $$D_{\mathrm{KL}}(p \,\|\, q) = \mathbb{E}_p\big[-\log R\big] \ge -\log\big(\mathbb{E}_p[R]\big) = -\log\sum_x p(x)\frac{q(x)}{p(x)} = -\log 1 = 0$$
  $-\log$ 的严格凸性保证 $D_{\mathrm{KL}}(p \,\|\, q) = 0 \iff R = 1$ 几乎必然 $\iff p = q$。
- **算术–几何平均不等式：** 对凹的 $\log$ 应用琴生不等式，对 $x_i > 0$ 得 $\frac{1}{N}\sum_{i=1}^N x_i \ge \big(\prod_{i=1}^N x_i\big)^{1/N}$。
- **证据下界（ELBO）：** 界定 $\log \mathbb{E}_{q(z)}[p(x, z)/q(z)] \ge \mathbb{E}_{q(z)}[\log(p(x, z)/q(z))]$，驱动变分自编码器与 EM。
:::

::: {.slide title="琴生与 KL 缩放的蒙特卡洛验证"}
[Information Theory]{.kicker}

抽取 $10^6$ 个标准正态样本 $Z \sim \mathcal{N}(0, 1)$，证实 $f(x) = e^x$ 的结构性琴生差距固定不变；而把 $q$ 掺入 $p$，显示 KL 散度以二次的 $O(\varepsilon^2)$ 收敛：

@!convexity-jensen-mc

- 对 $Z \sim \mathcal{N}(0, 1)$，$\mathbb{E}[e^Z] = e^{1/2} \approx 1.6487 > 1 = e^{\mathbb{E}[Z]}$。
- $\varepsilon$ 每缩小 $10\times$，就把 $D_{\mathrm{KL}}(p \,\|\, (1-\varepsilon)p + \varepsilon q) \approx \frac{\varepsilon^2}{2}\sum_x \frac{(q(x)-p(x))^2}{p(x)}$ 缩小 $100\times$。
:::

::: {.slide title="为什么朴素凸性仍然爬行：x² 对 x⁴"}
[Convergence Rates]{.kicker}

$f(x) = x^2$ 与 $f(x) = x^4$ 都光滑、严格凸、全局极小值点唯一为 $x^\star = 0$，但只有 $x^2$ 强凸。运行梯度下降（$\eta = 1/8$，$x_0 = 1$）显出悬殊的速度差：

@!mdl-convexity-strict-and-strong-convexity

- 在 $x^2$ 上（$\mu = 2$），$x_k = (0.75)^k$ 仅 $49$ 步就降到 $10^{-6}$ 之下；在 $x^4$ 上（$f''(0) = 0$），收缩因子 $1 - 4\eta x_k^2 \to 1$，且 $x_k \sim 1/\sqrt{k}$（$f(x_k) \sim 1/k^2$）。
:::

::: {.slide title="光滑凸下降的 O(1/k) 速率证明"}
[Convergence Proof]{.kicker}

对任意凸且 $L$-光滑、极小值点为 $\mathbf{x}^\star$ 的 $f$，步长 $\eta = 1/L$ 的梯度下降满足：

$$f(\mathbf{x}_k) - f(\mathbf{x}^\star) \le \frac{L\,\|\mathbf{x}_0 - \mathbf{x}^\star\|^2}{2k}$$

- **第 1 步：结合下降引理与切线下界：** 由 $f(\mathbf{x}_k) - f^\star \le \nabla f(\mathbf{x}_k)^\top(\mathbf{x}_k - \mathbf{x}^\star)$，
  $$f(\mathbf{x}_{j+1}) - f^\star \le \nabla f(\mathbf{x}_j)^\top(\mathbf{x}_j - \mathbf{x}^\star) - \frac{1}{2L}\|\nabla f(\mathbf{x}_j)\|^2$$
- **第 2 步：配方成距离的下降：**
  $$f(\mathbf{x}_{j+1}) - f^\star \le \frac{L}{2}\Big(\|\mathbf{x}_j - \mathbf{x}^\star\|^2 - \big\|\mathbf{x}_j - \tfrac{1}{L}\nabla f(\mathbf{x}_j) - \mathbf{x}^\star\big\|^2\Big) = \frac{L}{2}\Big(\|\mathbf{x}_j - \mathbf{x}^\star\|^2 - \|\mathbf{x}_{j+1} - \mathbf{x}^\star\|^2\Big)$$
- **第 3 步：对 $j = 0, \ldots, k-1$ 裂项求和：** 由 $f(\mathbf{x}_j)$ 单调不增，$k(f(\mathbf{x}_k) - f^\star) \le \sum_{j=0}^{k-1}(f(\mathbf{x}_{j+1}) - f^\star) \le \frac{L}{2}\|\mathbf{x}_0 - \mathbf{x}^\star\|^2$，与维数 $d$ 无关。
:::

::: {.slide title="强凸下线性速率的证明"}
[Convergence Proof]{.kicker}

加入 $\mu$-强凸，把次线性的 $O(1/k)$ 速率升级为几何（线性）收敛：

- **第 1 步：用次优性差距下界梯度范数：** 对 $\mathbf{y}$ 最小化二次地板 $f(\mathbf{y}) \ge f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y}-\mathbf{x}) + \tfrac{\mu}{2}\|\mathbf{y}-\mathbf{x}\|^2$ 的两边（右边在 $\mathbf{y} = \mathbf{x} - \tfrac{1}{\mu}\nabla f(\mathbf{x})$ 处取最小）：
  $$f^\star \ge f(\mathbf{x}) - \frac{1}{2\mu}\|\nabla f(\mathbf{x})\|^2 \implies \frac12\|\nabla f(\mathbf{x})\|^2 \ge \mu\big(f(\mathbf{x}) - f^\star\big)$$
- **第 2 步：以 $\eta = 1/L$ 代入下降引理：**
  $$f(\mathbf{x}_{k+1}) - f^\star \le \big(f(\mathbf{x}_k) - f^\star\big) - \frac{1}{2L}\|\nabla f(\mathbf{x}_k)\|^2 \le \left(1 - \frac{\mu}{L}\right)\big(f(\mathbf{x}_k) - f^\star\big)$$
- **几何收缩：** 展开 $k$ 步得 $f(\mathbf{x}_k) - f^\star \le (1 - 1/\kappa)^k(f(\mathbf{x}_0) - f^\star)$，在 $O(\kappa \log(1/\epsilon))$ 次迭代内达到相对精度 $\epsilon$。
:::

::: {.slide title="在二次函数上度量真实收缩因子"}
[Empirical Verification]{.kicker}

以 $\eta = 1/L$ 在特征值为 $\mu = 1$ 与 $L = 10$（$\kappa = 10$）的最小二乘问题上检验梯度下降，显示实际损失差距按 $(1 - \mu/L)^2 = 0.81$ 收缩，而非 $1 - \mu/L = 0.90$：

@!convexity-rate-check

- **为什么因子被平方：** 在 $\eta = 1/L$ 下，第一步把刚性特征向量方向的误差乘以 $1 - L/L = 0$；余下的慢速距离每步缩小 $1 - \mu/L = 0.9$，于是对该距离为二次的损失差距每步缩小 $(1 - \mu/L)^2 = 0.81$。
:::

::: {.slide title="识别凸损失的四条封闭规则"}
[Convex Calculus]{.kicker}

::: {.cols .vc}
::: {.col}
- **非负和与仿射输入：** $\sum_{i=1}^m w_i f_i(\mathbf{x})$（$w_i \ge 0$）与 $\mathbf{w} \mapsto f(\mathbf{X}\mathbf{w} + \mathbf{b})$ 都保持凸性。
- **逐点最大：** $\max_i f_i(\mathbf{x})$ 凸，因为 $\mathrm{epi}(\max_i f_i) = \bigcap_i \mathrm{epi}(f_i)$（证认合页损失与 $\|\mathbf{w}\|_1$）。
- **单调复合：** 当 $g$ 凸且 $h$ 凸*且非减*时，$h(g(\mathbf{x}))$ 凸（丢掉单调性就得到非凸的双井 $(x^2 - 1)^2$）。
:::

::: {.col .fig .big}
@fig:ch35-opt-closure-rules
:::
:::
:::

::: {.slide title="对数-求和-指数与 Softmax 协方差 Hessian"}
[Convex Calculus]{.kicker}

对多类交叉熵，$\mathrm{lse}(\mathbf{x}) = \log\sum_{i=1}^d e^{x_i}$ 的梯度为 $\nabla\mathrm{lse}(\mathbf{x}) = \mathbf{s} = \mathrm{softmax}(\mathbf{x})$，其 Hessian 等于从 $Y \sim \mathbf{s}$ 抽取的独热类向量 $\mathbf{e}_Y$ 的协方差：

$$\nabla^2\mathrm{lse}(\mathbf{x}) = \mathrm{diag}(\mathbf{s}) - \mathbf{s}\mathbf{s}^\top = \mathrm{Cov}(\mathbf{e}_Y) \implies \mathbf{v}^\top\nabla^2\mathrm{lse}(\mathbf{x})\,\mathbf{v} = \mathrm{Var}(v_Y) \ge 0$$

@!convexity-lse-hessian

- 由于 $v_Y$ 有界，处处有 $\lambda_{\max}(\nabla^2\mathrm{lse}(\mathbf{x})) \le \tfrac12$（$\tfrac12$-光滑），沿 $\mathbf{1}$ 曲率为零（平移不变性），而在预测自信时曲率接近零。
:::

::: {.slide title="为什么深度神经网络非凸"}
[Beyond Convexity]{.kicker}

::: {.cols .vc}
::: {.col}
就连双权重标量网络 $f(a, b) = (ab - 1)^2$ 也破坏凸性，因为与非仿射内层的复合违反了封闭规则：

- **非凸的极小值点集：** 全局极小值点构成双曲线 $\{ab = 1\}$。$(1, 1)$ 与 $(-1, -1)$ 的中点是原点 $(0, 0)$，那是一个鞍点，$f(0, 0) = 1$，Hessian 特征值为 $\pm 2$。
- **深网中的置换对称性：** 置换一层的 $m$ 个隐藏单元产生 $m!$ 个损失相同的相异参数向量，其两两的中点会使隐藏特征塌缩并抬高损失。
:::

::: {.col .fig}
![](../img/mdl-opt-factored-model.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="Polyak–Łojasiewicz 条件与隐式偏置"}
[Beyond Convexity]{.kicker}

回看我们的强凸性证明：它*只*用凸性建立 **Polyak–Łojasiewicz（PL）不等式**：

$$\frac12\|\nabla f(\mathbf{x})\|^2 \ge \mu\big(f(\mathbf{x}) - f^\star\big) \implies f(\mathbf{x}_k) - f^\star \le \left(1 - \frac{\mu}{L}\right)^{\!k}\big(f(\mathbf{x}_0) - f^\star\big)$$

@!convexity-pl-rate

- **非凸的 PL 地形：** $f(x) = x^2 + 3\sin^2 x$ 满足 $f''(x) \in [-4, 8]$（非凸），却以 $\mu \approx 0.1755$ 满足 PL 并线性收敛。宽的过参数化网络在内插极小值流形附近满足局部 PL 条件，优化器的**隐式偏置**在那里选定一个具体的解（如最小 $\ell_2$ 范数或最大间隔）。
:::

::: {.slide title="随堂检测：凸性、速率与次梯度"}
[Concept Check]{.kicker}

检验你对凸性判据、次梯度与收敛速率的掌握：

1. 考虑 $f(x) = x\log x$（$x > 0$）。$f$ 在 $(0, \infty)$ 上凸吗？在 $(0, 1]$ 上 $\mu$-强凸吗？在 $(0, \infty)$ 上 $\mu$-强凸吗？
2. 合页损失 $f(z) = \max(0, 1 - z)$ 在扭结 $z = 1$ 处的次微分 $\partial f(z)$ 是什么？
3. 对 $f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$ 取 $\eta = 1/L = 10^{-3}$，按一般的 $(1 - \mu/L)^k$ 界与精确的二次 $(1 - \mu/L)^{2k}$ 速率，各需多少步才能把 $f(\mathbf{x}_k) - f^\star$ 缩小 $10^{-6}$？

::: {.d2l-note .fragment .fade-up}
**答案：** **(1)** 由于 $f''(x) = 1/x > 0$，$f$ 在 $(0, \infty)$ 上严格凸。在 $(0, 1]$ 上 $f''(x) \ge 1$，故它是 $1$-强凸的。在 $(0, \infty)$ 上 $f''(x) = 1/x \to 0$（当 $x \to \infty$），因此没有任何正的 $\mu > 0$ 能全局下界 $f''(x)$。**(2)** 左导数为 $f'_-(1) = -1$，右导数为 $f'_+(1) = 0$，故 $\partial f(1) = [-1, 0]$。**(3)** 一般的类界 $(1 - 10^{-3})^k \le 10^{-6}$ 给出 $k \approx 13{,}815$ 步；精确的二次收缩 $(1 - 10^{-3})^{2k}$ 把它减半为约 $6{,}908$ 步（而最优的 $\eta^\star = 2/(\mu+L)$ 再减半为 $3{,}454$ 步）。
:::
:::

::: {.slide title="总结：凸性与优化保证"}
[Key Takeaways]{.kicker}

| 函数类 | 数学界定条件 | 极小值点性质 | GD 速率（$\eta = 1/L$） | 典型例子 |
| :--- | :--- | :--- | :--- | :--- |
| **凸（$L$-光滑）** | $f(\mathbf{y}) \ge f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y}-\mathbf{x})$（$\nabla^2 f \succeq \mathbf{0}$） | 局部 = 全局；极小值点集为凸 | $f(\mathbf{x}_k) - f^\star \le \frac{L\|\mathbf{x}_0 - \mathbf{x}^\star\|^2}{2k}$ | 最小二乘、逻辑斯谛与 softmax 交叉熵 |
| **严格凸** | 对 $\mathbf{x} \neq \mathbf{y}$ 弦/切线不等式严格 | 至多一个全局极小值点 | 若 $f''(\mathbf{x}^\star) = 0$ 则次线性（如 $x^4 \sim 1/k^2$） | $x^4$、$e^x$、KL 散度 $D_{\mathrm{KL}}(p \,\|\, q)$ |
| **$\mu$-强凸** | $\nabla^2 f(\mathbf{x}) \succeq \mu\mathbf{I} \succ \mathbf{0}$（$\kappa = L/\mu$） | 唯一的全局极小值点 $\mathbf{x}^\star$ 必存在 | $f(\mathbf{x}_k) - f^\star \le (1 - 1/\kappa)^k(f_0 - f^\star)$ | 任意凸损失 + 岭权重衰减 $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ |
| **非光滑凸** | $\mathbf{g} \in \partial f(\mathbf{x})$ 支撑超平面 | $\mathbf{x}^\star$ 最优 $\iff \mathbf{0} \in \partial f(\mathbf{x}^\star)$ | 次梯度递减步长下 $O(1/\sqrt{k})$ | $\ell_1$ 惩罚 $\|\mathbf{w}\|_1$、SVM 合页损失 |
| **非凸 PL** | $\tfrac12\|\nabla f(\mathbf{x})\|^2 \ge \mu(f(\mathbf{x}) - f^\star)$ | 每个驻点都是全局最小值 | $f(\mathbf{x}_k) - f^\star \le (1 - \mu/L)^k(f_0 - f^\star)$ | $x^2 + 3\sin^2 x$；宽内插网络（局部） |
:::
