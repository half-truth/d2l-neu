# 向量、夹角与投影
:label:`sec_mdl-geometry-linear-algebraic-ops`

在基础篇中，我们把每个输入都表示为向量：一幅图像变成一串像素值，一个词变成一个嵌入。从根本上说，机器学习模型对这些向量执行三种几何操作。它们会*比较*向量，比如衡量两个嵌入是否相似；会*拟合*向量，比如寻找最能匹配一组目标的特征组合；还会*分离*向量，比如分类器判定输入落在决策边界的哪一侧。在二维平面上，这每一种操作都是一幅由长度、夹角和影子构成的熟悉图像。然而，真实的输入生活在数百乃至数千维、无人能够画出的空间中。那些几何图像在那里还依然有意义吗？

区分 T 恤和长裤提供了一个具体的检验。每张 $28 \times 28$ 的 Fashion-MNIST 图像（:numref:`sec_fashion_mnist`）是 $784$ 个像素强度值的列表，因此它是 $\mathbb{R}^{784}$ 中的一个点。考虑能想到的最简单规则：计算 T 恤的平均图像和长裤的平均图像，然后把每张新图像指派给离它更近的那个平均图像。在平面上，“更近”可以用眼睛判断；而在 $\mathbb{R}^{784}$ 中，它变成每张图像只需一次点积的计算。在这两类的 $2{,}000$ 张测试图像上，这条规则的正确率约为 $92\%$。如此简单的规则竟如此有效，这说明这两团点彼此相距甚远，也说明距离这样的几何概念即使在我们看不见的地方仍然有意义。

把平面几何带入任意维度的正是点积。长度是点积的平方根，一个向量在另一个向量上的影子是点积之比，两个向量之间的夹角也直接由点积定义。我们将分三个阶段展开这种几何。首先，我们研究一对向量：向一条直线的投影、两向量间的夹角，以及柯西–施瓦茨不等式（Cauchy–Schwarz inequality）——它曾在 :numref:`sec_linear-algebra` 中被代数地证明，这里我们将从一个直角三角形出发重新证明。其次，我们引入本章其余部分所依赖的子空间语言（张成、无关性、基与维度），并把最小二乘作为一种投影来求解，以 QR 分解作为计算工具。第三，我们把这些思想带到高维图像上，探究 $\mathbb{R}^d$ 中不相关的向量有多相似，并把线性分类器读作一个超平面。

有三个结果最为突出：投影的残差与被投影的直线或子空间正交，这正是投影成为最近点的原因；柯西–施瓦茨不等式保证了夹角在任何维度都有良好定义；以及 $\mathbb{R}^d$ 中随机方向之间余弦的典型尺度 $1/\sqrt{d}$。除加载数据集外，本节所有代码都是纯 NumPy 写成，在各框架上运行结果完全一致。

```{.python .input #geometry-linear-algebraic-ops-imports}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #geometry-linear-algebraic-ops-imports}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #geometry-linear-algebraic-ops-imports}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #geometry-linear-algebraic-ops-imports}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 向量及其几何

### 点与方向

我们可以用两种互补的方式来看待向量。把向量看作*点*时，$\mathbf{v} = (3, 2)$ 标记了距*原点*向右 $3$ 个单位、向上 $2$ 个单位的位置。这种视角把整个数据集变成一团点云，把诸如区分 T 恤和长裤这样的分类任务变成分离两团点云的几何问题。把向量看作*方向*（direction，即位移）时，同一个向量指示我们向右移动 $3$ 步、向上移动 $2$ 步。由于位移可以从任何位置开始，:numref:`fig_mdl-la-vectors` 中所有平行的箭头都表示同一个向量。

![读取向量的两种方式：作为带坐标 $(x, y)$ 的*点*（左），或作为*方向*——一支可以从任何位置出发的箭头，因此图中每支箭头都表示同一个向量 $(3, 2)$（右）。](../img/mdl-la-vectors.svg)
:label:`fig_mdl-la-vectors`

方向的视角让向量加法变得直观：先沿第一支箭头走，再从它的末端出发沿第二支箭头走，如 :numref:`fig_mdl-la-vector-add` 所示。

![向量加法的首尾相接可视化：先沿第一支箭头走，再从第一支箭头的末端出发沿第二支箭头走。](../img/mdl-la-vector-add.svg)
:label:`fig_mdl-la-vector-add`

减法同理。因为 $\mathbf{u} = \mathbf{v} + (\mathbf{u}-\mathbf{v})$，差 $\mathbf{u}-\mathbf{v}$ 就是把我们从点 $\mathbf{v}$ 带到点 $\mathbf{u}$ 的那支位移箭头。

本节其余的一切都源自一个运算，即 :numref:`sec_linear-algebra` 中引入的*点积*（dot product）。给定两个向量 $\mathbf{u}, \mathbf{v} \in \mathbb{R}^d$，它把对应分量相乘再求和：

$$\mathbf{u}^\top\mathbf{v} = \sum_{i=1}^d u_i v_i.$$
:eqlabel:`eq_mdl-dot_def`

由于点积是对称的，$\mathbf{u}^\top\mathbf{v} = \mathbf{v}^\top\mathbf{u}$，我们常把它写作 $\mathbf{u}\cdot\mathbf{v}$：在想象两支箭头时用点，而当乘积出现在矩阵表达式中时用转置。对于 $\mathbf{u} = (1, 3)$ 和 $\mathbf{v} = (2, 1)$，有 $\mathbf{u}\cdot\mathbf{v} = 2 + 3 = 5$，且 $\mathbf{u}$ 的长度平方为 $\mathbf{u}\cdot\mathbf{u} = 1 + 9 = 10$。

### 向一条直线的投影

向量 $\mathbf{v}$ 有多少指向另一个向量 $\mathbf{w}$ 的方向？等价地说，哪个标量倍数 $t\mathbf{w}$ 离 $\mathbf{v}$ 最近？这是线性代数中最简单的拟合问题：我们用单一方向近似 $\mathbf{v}$，并寻找最佳系数 $t$。

让我们在向量对 $\mathbf{v} = (1, 3)$ 和 $\mathbf{w} = (2, 1)$ 上试几个 $t$ 的取值。当 $t = 1$ 时，误差 $\mathbf{v} - t\mathbf{w} = (-1, 2)$ 的长度平方为 $5$。当 $t = 0.5$ 时，误差是 $(0, 2.5)$，长度平方为 $6.25$；当 $t = 1.5$ 时，误差是 $(-2, 1.5)$，长度平方同样是 $6.25$。最小值出现在 $t = 1$，给出最近点 $(2, 1)$。我们把剩下的误差称为*残差*（residual）。这里残差是 $\mathbf{r} = (-1, 2)$，注意它与 $\mathbf{w}$ 的点积：$\mathbf{r}\cdot\mathbf{w} = -2 + 2 = 0$。最短误差与直线成直角相交。更好的是，长度平方满足直角三角形关系：$\|\mathbf{v}\|^2 = 10$，最近点的长度平方为 $5$，残差的长度平方为 $5$，而 $10 = 5 + 5$。

这个模式在任意维度都成立。

**命题（正交投影）。** *设 $\mathbf{w} \neq \mathbf{0}$。$\mathbf{w}$ 的倍数中离 $\mathbf{v}$ 最近的是*

$$
\operatorname{proj}_{\mathbf{w}}\mathbf{v}
 = \frac{\mathbf{v}\cdot\mathbf{w}}{\mathbf{w}\cdot\mathbf{w}}\,\mathbf{w},
$$
:eqlabel:`eq_mdl-projection`

*且残差 $\mathbf{r} = \mathbf{v} - \operatorname{proj}_{\mathbf{w}}\mathbf{v}$ 满足 $\mathbf{r}\cdot\mathbf{w} = 0$。*

**证明。** 我们把平方误差作为 $t$ 的函数求最小值。将 $\mathbf{v} - t\mathbf{w}$ 与自身的点积展开，得到 $t$ 的二次多项式

$$
q(t) = \|\mathbf{v} - t\mathbf{w}\|^2
 = \|\mathbf{w}\|^2\, t^2 - 2\,(\mathbf{v}\cdot\mathbf{w})\, t + \|\mathbf{v}\|^2.
$$

由于其首项系数 $\|\mathbf{w}\|^2$ 为正，$q(t)$ 在其导数 $q'(t) = 2\|\mathbf{w}\|^2 t - 2\,\mathbf{v}\cdot\mathbf{w}$ 为零处取得唯一最小值，即在 $t^\star = (\mathbf{v}\cdot\mathbf{w}) / (\mathbf{w}\cdot\mathbf{w})$ 处。代入 $t^\star$ 即得 :eqref:`eq_mdl-projection`。检验残差，我们发现 $\mathbf{r}\cdot\mathbf{w} = \mathbf{v}\cdot\mathbf{w} - t^\star\,\mathbf{w}\cdot\mathbf{w} = 0$。$\blacksquare$

对于我们的例子，$q(t) = 5t^2 - 10t + 10$，它在 $t^\star = 5/5 = 1$ 处取得最小值 $5$，与我们尝试的数值一致。我们称 $\operatorname{proj}_{\mathbf{w}}\mathbf{v}$ 为 $\mathbf{v}$ 在 $\mathbf{w}$ 上的*投影*（projection），或称*影子*。投影捕捉了 $\mathbf{v}$ 中与 $\mathbf{w}$ 对齐的部分，而残差捕捉了与之成直角的部分。注意为什么要求 $\mathbf{w} \neq \mathbf{0}$：零向量不定义任何方向，且令 $\mathbf{w} = \mathbf{0}$ 会导致除以零。

正是那个直角使长度平方能够干净地相加。当 $\mathbf{a}\cdot\mathbf{b} = 0$ 时，称向量 $\mathbf{a}$ 与 $\mathbf{b}$ *正交*（orthogonal）。展开它们之和的长度平方便得到*勾股定理*（Pythagoras' theorem）：

$$
\|\mathbf{a} + \mathbf{b}\|^2
 = \|\mathbf{a}\|^2 + 2\,\mathbf{a}\cdot\mathbf{b} + \|\mathbf{b}\|^2
 = \|\mathbf{a}\|^2 + \|\mathbf{b}\|^2 .
$$
:eqlabel:`eq_mdl-pythagoras`

在任何维度，正交分量的长度平方相加时没有交叉项。把这个结论用于分解 $\mathbf{v} = \operatorname{proj}_{\mathbf{w}}\mathbf{v} + \mathbf{r}$，得 $\|\mathbf{v}\|^2 = \|\operatorname{proj}_{\mathbf{w}}\mathbf{v}\|^2 + \|\mathbf{r}\|^2$，在我们的例子中即 $10 = 5 + 5$。

我们还需要影子的长度，外加一个表明它与 $\mathbf{w}$ 同向还是反向的符号。把系数 $t^\star$ 乘以 $\|\mathbf{w}\|$ 便得到这个*带符号长度*（signed length）：

$$
\frac{\mathbf{v}\cdot\mathbf{w}}{\|\mathbf{w}\|}.
$$
:eqlabel:`eq_mdl-signed-length`

在我们的例子中它等于 $5/\sqrt{5} = \sqrt{5}$，即 $(2, 1)$ 的长度。这个带符号长度将在本节末尾以点到超平面的带符号距离的形式再次出现。:numref:`fig_mdl-la-projection` 展示了全部几何。

![（a）$\mathbf{v}=(1, 3)$ 在 $\mathbf{w}=(2, 1)$ 上的投影（影子）是 $(2, 1)$；残差 $(-1, 2)$ 与 $\mathbf{w}$ 成直角相交，因此 $\|\mathbf{v}\|^2 = 10 = 5 + 5$。（b）柯西–施瓦茨不等式的等号情形：$\mathbf{v}$ 与 $\mathbf{w}$ 共线，残差为零。](../img/mdl-la-projection.svg)
:label:`fig_mdl-la-projection`

### 柯西–施瓦茨不等式与夹角

在 $784$ 维空间中没有量角器。“两幅图像之间的夹角”还能有意义吗？出人意料的是，答案来自一个简单得多的问题：一个向量的影子会不会比向量本身更长？:numref:`fig_mdl-la-projection` 的面板 (a) 表明不会，因为影子是直角三角形的一条直角边，其斜边为 $\mathbf{v}$。勾股定理把这幅图变成一个在任何维度都适用的证明。

**命题（柯西–施瓦茨）。** *对所有向量 $\mathbf{v}, \mathbf{w}$，*

$$
|\mathbf{v}\cdot\mathbf{w}| \le \|\mathbf{v}\|\,\|\mathbf{w}\|,
$$
:eqlabel:`eq_mdl-cauchy-schwarz`

*当且仅当 $\mathbf{v}$ 与 $\mathbf{w}$ 共线（其中一个是另一个的标量倍数）时取等号。*

**证明。** 若 $\mathbf{w} = \mathbf{0}$，两边均为零，两向量共线。否则，把 $\mathbf{v}$ 分解为它在 $\mathbf{w}$ 上的投影和正交残差 $\mathbf{r}$。由勾股定理 :eqref:`eq_mdl-pythagoras`，

$$
\|\mathbf{v}\|^2
 = \|\operatorname{proj}_{\mathbf{w}}\mathbf{v}\|^2 + \|\mathbf{r}\|^2
 \ge \|\operatorname{proj}_{\mathbf{w}}\mathbf{v}\|^2
 = \frac{(\mathbf{v}\cdot\mathbf{w})^2}{\|\mathbf{w}\|^2}.
$$

两边乘以 $\|\mathbf{w}\|^2$ 再开平方即得不等式。等号恰好当 $\mathbf{r} = \mathbf{0}$ 时成立，即 $\mathbf{v} = t^\star\mathbf{w}$。反之，若 $\mathbf{v} = t\mathbf{w}$，则 $|\mathbf{v}\cdot\mathbf{w}| = |t|\,\|\mathbf{w}\|^2 = \|\mathbf{v}\|\,\|\mathbf{w}\|$。$\blacksquare$

用通俗的话说，向量的影子永远不会比向量本身更长，只有当残差中什么都不剩时才与向量等长。:numref:`sec_linear-algebra` 用代数方法证明了柯西–施瓦茨不等式，而这里它直接从 :numref:`fig_mdl-la-projection` 的面板 (a) 中得出，面板 (b) 展示了取等号的情形。

现在我们可以在任意维度定义夹角了。在平面上，余弦定理给出 $\mathbf{v}\cdot\mathbf{w} = \|\mathbf{v}\|\|\mathbf{w}\|\cos\theta$（:numref:`sec_linear-algebra`）。在 $\mathbb{R}^d$ 中没有可供测量的物理三角形，于是我们把这个恒等式升级为定义。对非零向量 $\mathbf{v}, \mathbf{w} \in \mathbb{R}^d$，它们之间的*夹角*（angle）定义为

$$\theta = \arccos\left(\frac{\mathbf{v}\cdot\mathbf{w}}{\|\mathbf{v}\|\|\mathbf{w}\|}\right) \in [0, \pi].$$
:eqlabel:`eq_mdl-angle_formula`

由于 $\arccos$ 只在 $[-1, 1]$ 上有定义，这个公式仅当比值落在该区间内才有意义，而柯西–施瓦茨不等式保证了它总是落在其中。因此夹角在每个维度都有良好定义，平面上的点积公式也随之处处成立：

$$
\mathbf{v}\cdot\mathbf{w} = \|\mathbf{v}\|\|\mathbf{w}\|\cos\theta.
$$
:eqlabel:`eq_mdl-dot_geom`

柯西–施瓦茨的两种取等情形分别对应 $\theta = 0$（向量指向同一方向）和 $\theta = \pi$（向量指向相反方向）。

一个自然的疑问是：这个代数定义与量角器实际测出的夹角一致吗？一致。任意两个向量都位于同一个平面内（若共线则在一条直线上），而在这个平面内普通几何仍然适用。投影为我们给出该平面的直角坐标：令 $\mathbf{q}_1 = \mathbf{w}/\|\mathbf{w}\|$，并且当 $\mathbf{r} \neq \mathbf{0}$ 时令 $\mathbf{q}_2 = \mathbf{r}/\|\mathbf{r}\|$。这两个向量长度为 $1$ 且相互正交，因此它们的组合的点积表现得与 $\mathbb{R}^2$ 中的点积一样。在这个坐标系中，$\mathbf{w} = (\|\mathbf{w}\|, 0)$ 而 $\mathbf{v} = (\mathbf{v}\cdot\mathbf{w}/\|\mathbf{w}\|,\ \|\mathbf{r}\|)$。量角器测出的这两支平面箭头之间的夹角，其余弦为 $(\mathbf{v}\cdot\mathbf{w}/\|\mathbf{w}\|)/\|\mathbf{v}\|$，与 :eqref:`eq_mdl-angle_formula` 相符。对我们的示例向量对 $\mathbf{v} = (1, 3)$ 和 $\mathbf{w} = (2, 1)$，可得 $\cos\theta = 5/(\sqrt{10}\sqrt{5}) = 1/\sqrt{2}$，于是 $\theta = 45^\circ$。

对非零向量，正交意味着 $\theta = \pi/2$。用 $\mathbf{v}\cdot\mathbf{w} = 0$ 定义正交有一个小便利：零向量也包含在内——它与任何向量都正交，尽管对它没有定义夹角。

把 :eqref:`eq_mdl-angle_formula` 变成代码只需两行，其中有一个值得注意的实用防护。让我们在示例向量对以及一对故意构造的共线向量 $\mathbf{v} = (10^8 + 1, 3, 7)$ 与 $3\mathbf{v}$ 上测试它，后者的真实余弦为 $1$、真实夹角为 $0$。对于共线对，我们还打印原始余弦减 $1$ 以及未做截断的 `arccos`。

```{.python .input #geometry-linear-algebraic-ops-dot-products-and-angles}
def angle(v, w):
    cos = v @ w / (np.linalg.norm(v) * np.linalg.norm(w))
    return np.arccos(np.clip(cos, -1, 1))  # roundoff can push |cos| past 1

v = np.array([1e8 + 1, 3, 7])
cos = v @ (3 * v) / (np.linalg.norm(v) * np.linalg.norm(3 * v))
with np.errstate(invalid='ignore'):        # silence the warning for nan
    print(angle(np.array([1., 3]), np.array([2., 1])), cos - 1,
          np.arccos(cos), angle(v, 3 * v))
```

第一个数是 $0.785 = \pi/4$，与示例向量对的 $45^\circ$ 夹角相符。其余三个值说明了 `np.clip` 为何必不可少。在精确算术中，柯西–施瓦茨不等式使比值保持在 $[-1, 1]$ 内。而在浮点算术中，舍入可能把它推过边界一个末位单位：这里共线对得到 $1 + 2.2 \times 10^{-16}$，导致 `np.arccos` 返回 `nan`。截断到 $[-1, 1]$ 恢复了正确答案 $0$。

柯西–施瓦茨不等式还表明，和的长度不超过长度之和。展开 $\|\mathbf{v} + \mathbf{w}\|^2$，并用 :eqref:`eq_mdl-cauchy-schwarz` 把交叉项 $2\,\mathbf{v}\cdot\mathbf{w}$ 放缩到 $2\,\|\mathbf{v}\|\|\mathbf{w}\|$，便得到*三角不等式*（triangle inequality）$\|\mathbf{v} + \mathbf{w}\| \le \|\mathbf{v}\| + \|\mathbf{w}\|$，与 :numref:`sec_linear-algebra` 中一样。

## 子空间与最小二乘

### 张成、基与子空间

假设我们对某个量在 $t = 0, 1, 2$ 三次测量，想为数据拟合最佳直线 $C + Dt$。把测量值堆叠成向量 $\mathbf{y} \in \mathbb{R}^3$，把时刻收集在 $\mathbf{t} = (0, 1, 2)$ 中，并令 $\mathbf{1} = (1, 1, 1)$。在三个时刻处计算直线的值得到向量 $C\mathbf{1} + D\mathbf{t}$。因此，寻找最佳直线意味着在形如 $C\mathbf{1} + D\mathbf{t}$ 的向量中找到离 $\mathbf{y}$ 最近的那个。当 $C$ 和 $D$ 取遍所有实数时，这些候选向量扫出 $\mathbb{R}^3$ 中一个过原点的平面。向一条直线的投影处理的是单一方向；要处理平面及其更高维的对应物，我们需要一小套标准术语。已经熟悉张成（span）、基与子空间的读者可以直接跳到下一个小节，在那里我们完成直线拟合。

加权和 $a_1\mathbf{v}_1 + \cdots + a_k\mathbf{v}_k$ 称为 $\mathbf{v}_1, \ldots, \mathbf{v}_k$ 的*线性组合*（linear combination）。所有这类组合构成的整体是它们的*张成*（span）：

$$
\operatorname{span}(\mathbf{v}_1, \ldots, \mathbf{v}_k)
 = \bigl\{ a_1\mathbf{v}_1 + \cdots + a_k\mathbf{v}_k
   : a_1, \ldots, a_k \in \mathbb{R} \bigr\}.
$$

在 $\mathbb{R}^2$ 中（:numref:`fig_mdl-la-span`），单个非零向量的张成是沿其方向过原点的直线，而两个不落在同一条过原点的直线上的向量的张成是整个平面。在我们的直线拟合问题中，所有候选拟合构成的集合是 $\operatorname{span}(\mathbf{1}, \mathbf{t})$。

![左：单个非零向量 $\mathbf{v}$ 的张成是它的所有标量倍数构成的集合，形成一条过原点的直线，因而是一个一维子空间。右：两个不在同一条过原点的直线上的向量张成整个平面；虚线平行四边形把 $\mathbf{x}$ 分解为 $2\mathbf{u} + \mathbf{w}$，由于 $\mathbf{u}$ 与 $\mathbf{w}$ 线性无关，坐标唯一。](../img/mdl-la-span.svg)
:label:`fig_mdl-la-span`

注意，张成总是对加法和标量乘法封闭：两个线性组合相加，或把一个线性组合乘以实数，得到的仍是线性组合。任何具备这两种封闭性质的非空向量集合称为*子空间*（subspace）。每个子空间必包含零向量 $\mathbf{0}$（只需把任一元素乘以 $0$），这意味着不过原点的直线或平面不是子空间。在 $\mathbb{R}^2$ 中，子空间只有原点本身、过原点的直线以及 $\mathbb{R}^2$ 自身；在 $\mathbb{R}^3$ 中，过原点的平面也加入了这一行列。

张成子空间的向量列表可能包含冗余。只要某个向量已经落在其余向量的张成中，我们就可以把它去掉而不缩小张成。当不存在这种冗余时，称这个向量列表*线性无关*（linearly independent），即线性组合 $a_1\mathbf{v}_1 + \cdots + a_k\mathbf{v}_k$ 等于 $\mathbf{0}$ 仅出现在每个 $a_i = 0$ 的平凡情形。我们的向量 $\mathbf{1}$ 和 $\mathbf{t}$ 线性无关：$a_1\mathbf{1} + a_2\mathbf{t} = (a_1,\, a_1 + a_2,\, a_1 + 2a_2)$ 仅当 $a_1 = a_2 = 0$ 时才为零。

子空间的*基*（basis）是张成它的线性无关向量列表。我们熟悉的向量 $\mathbf{e}_1 = (1, 0)$ 和 $\mathbf{e}_2 = (0, 1)$ 构成 $\mathbb{R}^2$ 的*标准基*（standard basis），不过 :numref:`fig_mdl-la-span` 中的斜向向量对同样是合格的基。线性代数的一个基本定理（我们不加证明地使用）指出：给定子空间的每个基都含有相同数目的向量；这个共同的数目就是子空间的*维度*（dimension）。这为"$d$ 维空间"中的 $d$ 给出了清晰的含义：$\mathbb{R}^d$ 的维度为 $d$，因为 $\mathbf{e}_1, \ldots, \mathbf{e}_d$ 是一个基。同样，我们的候选直线拟合构成 $\mathbb{R}^3$ 的一个二维子空间。

线性无关性使子空间中的每个点都有唯一坐标。若 $\mathbf{v}_1, \ldots, \mathbf{v}_k$ 是子空间 $S$ 的基，则每个 $\mathbf{x} \in S$ 都能写成 $\mathbf{x} = a_1\mathbf{v}_1 + \cdots + a_k\mathbf{v}_k$ 且写法唯一。至少存在一种表示，因为基张成 $S$。若存在系数为 $a_i$ 和 $b_i$ 的两种表示，两式相减得 $\sum_i (a_i - b_i)\,\mathbf{v}_i = \mathbf{0}$，而无关性迫使每个 $i$ 都有 $a_i = b_i$。

一旦固定一个基，$k$ 维子空间的行为就与 $\mathbb{R}^k$ 完全一样：每个点都由其系数元组 $(a_1, \ldots, a_k)$ 唯一命名。对我们的直线拟合，这些坐标就是截距 $C$ 和斜率 $D$。

### 向子空间的投影

让我们带着具体测量值 $\mathbf{y} = (6, 0, 0)$ 回到直线拟合问题。我们要找平面 $\operatorname{span}(\mathbf{1}, \mathbf{t})$ 中离 $\mathbf{y}$ 最近的点 $C\mathbf{1} + D\mathbf{t}$。向单条直线投影时，最近点留下的残差与该直线正交。向平面投影应留下与整个平面正交的残差，因而与 $\mathbf{1}$ 和 $\mathbf{t}$ 都正交（这一点我们稍后证明）。令两个点积为零，得到两个未知数的两个线性方程：

$$
\begin{aligned}
\mathbf{1}\cdot(\mathbf{y} - C\mathbf{1} - D\mathbf{t}) &= 6 - 3C - 3D = 0,\\
\mathbf{t}\cdot(\mathbf{y} - C\mathbf{1} - D\mathbf{t}) &= 0 - 3C - 5D = 0.
\end{aligned}
$$

从第二个方程减去第一个得 $2D = -6$，于是 $D = -3$，$C = 5$。最佳拟合直线是 $5 - 3t$。它在 $t = 0, 1, 2$ 处的预测值为 $(5, 2, -1)$，留下残差 $\mathbf{r} = \mathbf{y} - (5, 2, -1) = (1, -2, 1)$。两个正交性检验都成立：$\mathbf{r}\cdot\mathbf{1} = 1 - 2 + 1 = 0$ 且 $\mathbf{r}\cdot\mathbf{t} = 0 - 2 + 2 = 0$。勾股定理再次把 $\mathbf{y}$ 的长度平方干净地分解：$36 = 30 + 6$。作为对比，把 $\mathbf{y}$ 只投影到 $\mathbf{1}$ 上得到常数拟合 $\mathbf{y}\cdot\mathbf{1}/\mathbf{1}\cdot\mathbf{1} = 2$（样本均值），其残差 $(4, -2, -2)$ 的长度平方为 $24$。允许沿 $\mathbf{t}$ 的斜率使平方误差从 $24$ 降到 $6$。:numref:`fig_mdl-la-least-squares` 在 $\mathbb{R}^3$ 中展示了这个投影。

![最小二乘即投影：测量值 $\mathbf{y}=(6, 0, 0)$ 位于候选直线平面 $C\mathbf{1}+D\mathbf{t}$ 之外；平面中最近的点是 $(5, 2, -1)$（即直线 $5-3t$），残差 $(1, -2, 1)$ 与 $\mathbf{1}$ 和 $\mathbf{t}$ 都垂直。](../img/mdl-la-least-squares.svg)
:label:`fig_mdl-la-least-squares`

为了干净地陈述并证明一般结果，选取一个由相互正交、长度为 $1$ 的向量构成的基会很有帮助。子空间 $S \subseteq \mathbb{R}^n$ 的基 $\mathbf{q}_1, \ldots, \mathbf{q}_k$ 称为*标准正交*（orthonormal）的，如果每个向量满足 $\|\mathbf{q}_i\| = 1$ 且不同向量满足 $\mathbf{q}_i\cdot\mathbf{q}_j = 0$。每个有限张成列表都容许这样的基：:numref:`subsec_mdl-gram-schmidt` 仅用向一条直线的投影就构造出一个。若把这些基向量作为 $n \times k$ 矩阵 $\mathbf{Q}$ 的列，则标准正交性取紧凑形式 $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}_k$，因为 $\mathbf{Q}^\top\mathbf{Q}$ 的 $(i, j)$ 元是 $\mathbf{q}_i\cdot\mathbf{q}_j$。在本章中，我们保留字母 $\mathbf{Q}$ 专指列标准正交的矩阵。下面的命题是本章其余部分最常引用的主力结果。

**命题（向子空间的投影）。** *设 $\mathbf{Q}$ 的标准正交列张成 $S$，并令 $\mathbf{P} = \mathbf{Q}\mathbf{Q}^\top$。则对每个 $\mathbf{x} \in \mathbb{R}^n$：* (i) *$\mathbf{P}\mathbf{x} \in S$，且残差 $\mathbf{x} - \mathbf{P}\mathbf{x}$ 与 $S$ 中每个向量正交；* (ii) *$\mathbf{P}\mathbf{x}$ 是 $S$ 中离 $\mathbf{x}$ 唯一的最近点；* (iii) *$\mathbf{P}^2 = \mathbf{P}$ 且 $\mathbf{P}^\top = \mathbf{P}$。*

**证明。** 对 (i)，$\mathbf{P}\mathbf{x} = \mathbf{Q}(\mathbf{Q}^\top\mathbf{x})$ 是 $\mathbf{Q}$ 各列的线性组合，故落在 $S$ 中。把残差左乘 $\mathbf{Q}^\top$ 得

$$
\mathbf{Q}^\top(\mathbf{x} - \mathbf{P}\mathbf{x})
 = \mathbf{Q}^\top\mathbf{x} - (\mathbf{Q}^\top\mathbf{Q})\,\mathbf{Q}^\top\mathbf{x}
 = \mathbf{0},
$$

因此残差与每一列 $\mathbf{q}_i$ 正交，从而与它们的任何线性组合正交。对 (ii)，任取 $\mathbf{s} \in S$ 并写成 $\mathbf{x} - \mathbf{s} = (\mathbf{x} - \mathbf{P}\mathbf{x}) + (\mathbf{P}\mathbf{x} - \mathbf{s})$。由于 $\mathbf{P}\mathbf{x} - \mathbf{s}$ 落在 $S$ 中，而 $\mathbf{x} - \mathbf{P}\mathbf{x}$ 与 $S$ 正交，由勾股定理 :eqref:`eq_mdl-pythagoras` 得

$$
\|\mathbf{x} - \mathbf{s}\|^2
 = \|\mathbf{x} - \mathbf{P}\mathbf{x}\|^2 + \|\mathbf{P}\mathbf{x} - \mathbf{s}\|^2
 \ge \|\mathbf{x} - \mathbf{P}\mathbf{x}\|^2,
$$

等号仅当 $\mathbf{s} = \mathbf{P}\mathbf{x}$ 时成立。对 (iii)，$\mathbf{P}^2 = \mathbf{Q}(\mathbf{Q}^\top\mathbf{Q})\mathbf{Q}^\top = \mathbf{Q}\mathbf{Q}^\top = \mathbf{P}$，且 $\mathbf{P}^\top = (\mathbf{Q}^\top)^\top\mathbf{Q}^\top = \mathbf{P}$。$\blacksquare$

反过来，(i) 中的正交性条件唯一确定了最近点。若某个 $\mathbf{s} \in S$ 留下与 $S$ 正交的残差 $\mathbf{x} - \mathbf{s}$，则差 $\mathbf{P}\mathbf{x} - \mathbf{s} = (\mathbf{x} - \mathbf{s}) - (\mathbf{x} - \mathbf{P}\mathbf{x})$ 既落在 $S$ 中又与 $S$ 正交，因而与自己正交，这迫使 $\mathbf{s} = \mathbf{P}\mathbf{x}$。这就是为什么在直线拟合中解那两个正交方程必然产生最近点。

性质 (iii) 的每一半都有清晰的几何含义。恒等式 $\mathbf{P}^2 = \mathbf{P}$ 说明再投影一次不会改变任何东西，因为第一次投影已经落在 $S$ 中。对称性 $\mathbf{P}^\top = \mathbf{P}$ 使投影成为*正交*投影。满足 $\mathbf{P}^2 = \mathbf{P}$ 但不对称的矩阵是*斜*投影算子（oblique projector）：它沿一个倾斜方向把向量映入其列空间，一般得不到最近点（:exref:`ex_mdl-geometry-linear-algebraic-ops-projectors`）。在一维情形 $k = 1$ 中，取单个单位列 $\mathbf{q} = \mathbf{w}/\|\mathbf{w}\|$ 可把 $\mathbf{P} = \mathbf{q}\mathbf{q}^\top$ 直接化归为我们先前的直线投影 :eqref:`eq_mdl-projection`。

我们的直线拟合是*最小二乘*（least squares）的一个例子，后者是线性回归核心的优化问题。设 $\mathbf{A}$ 为数据矩阵，其行是样本、列是特征，并设 $\mathbf{y}$ 为目标向量。最小二乘寻找使平方误差最小的系数向量 $\mathbf{x}$：

$$
\min_{\mathbf{x}} \|\mathbf{A}\mathbf{x} - \mathbf{y}\|^2 .
$$
:eqlabel:`eq_mdl-least-squares`

当 $\mathbf{x}$ 取遍所有系数向量时，$\mathbf{A}\mathbf{x}$ 描出 $\mathbf{A}$ 各列的张成，即其*列空间*（column space）$\operatorname{col}(\mathbf{A})$。因此最小二乘要求的是 $\operatorname{col}(\mathbf{A})$ 中离 $\mathbf{y}$ 最近的点。由我们的投影命题，该点是残差 $\mathbf{y} - \mathbf{A}\hat{\mathbf{x}}$ 与 $\mathbf{A}$ 每一列正交的那一点。把这个正交条件写成 $\mathbf{A}^\top(\mathbf{y} - \mathbf{A}\hat{\mathbf{x}}) = \mathbf{0}$ 便得到*正规方程*（normal equations）：

$$
\mathbf{A}^\top\mathbf{A}\,\hat{\mathbf{x}} = \mathbf{A}^\top\mathbf{y}.
$$
:eqlabel:`eq_mdl-normal-equations`

这就是我们手算的 $2 \times 2$ 方程组的矩阵形式：对直线拟合，$\mathbf{A} = [\mathbf{1}\ \mathbf{t}]$ 给出 $\mathbf{A}^\top\mathbf{A} = \left(\begin{smallmatrix}3&3\\3&5\end{smallmatrix}\right)$ 和 $\mathbf{A}^\top\mathbf{y} = (6, 0)$。只要 $\mathbf{A}$ 的列线性无关，$\mathbf{A}^\top\mathbf{A}$ 就可逆，最优系数 $\hat{\mathbf{x}}$ 唯一。即使列相关，拟合向量 $\mathbf{A}\hat{\mathbf{x}}$ 仍唯一，因为它仍是 $\operatorname{col}(\mathbf{A})$ 中最近的点，只是可有不止一个系数向量 $\hat{\mathbf{x}}$ 产生它。

在代码中，我们因此有两种方式计算拟合 $5 - 3t$：直接解正规方程，或用 $\mathbf{P} = \mathbf{Q}\mathbf{Q}^\top$ 投影。为得到 $\mathbf{Q}$，我们调用 `np.linalg.qr`，它为列独立的矩阵的列空间构造标准正交基（下一小节我们将手工构造一个）。

```{.python .input #mdl-geometry-linear-algebraic-ops-projection-onto-a-subspace}
A = np.array([[1., 0], [1, 1], [1, 2]])     # columns 1 and t
y = np.array([6., 0, 0])
x_hat = np.linalg.solve(A.T @ A, A.T @ y)   # normal equations
Q, R = np.linalg.qr(A)                      # orthonormal basis of col(A)
P = Q @ Q.T
r = y - P @ y
print(x_hat.round(6), (P @ y).round(6), r.round(6))
print(np.linalg.norm(P @ P - P), np.linalg.norm(Q.T @ r))
```

两条路径都复现了手算结果：系数 $C = 5$ 与 $D = -3$、投影值 $(5, 2, -1)$，以及残差 $(1, -2, 1)$。第二行的两个检验范数在浮点舍入范围内为零，确认了 $\mathbf{P}^2 = \mathbf{P}$ 和 $\mathbf{Q}^\top\mathbf{r} = \mathbf{0}$。

对于这样一个小而良态的问题，两种方法完全一致。然而当 $\mathbf{A}$ 的列接近相关时，构造 $\mathbf{A}^\top\mathbf{A}$ 会把问题的条件数（condition number）平方，即放大其对舍入误差的敏感性（我们将在 :numref:`subsec_mdl-condition-number` 中说明）。因此，生产级最小二乘求解器避免使用正规方程，改用列空间的标准正交基。

### Gram–Schmidt 与 QR
:label:`subsec_mdl-gram-schmidt`

实际上如何构造标准正交基？通过反复投影。给定两个线性无关的向量，保留第一个的方向，并从第二个中减去它沿第一个方向的影子。由我们的投影命题，剩下的部分与第一个向量正交。

让我们在 $\mathbf{a}_1 = (3, 4)$ 和 $\mathbf{a}_2 = (1, 0)$ 上执行这一做法。把 $\mathbf{a}_1$ 归一化得 $\mathbf{q}_1 = \mathbf{a}_1/5 = (0.6, 0.8)$。$\mathbf{a}_2$ 在 $\mathbf{q}_1$ 上的影子是 $(\mathbf{q}_1\cdot\mathbf{a}_2)\,\mathbf{q}_1 = 0.6\,(0.6, 0.8) = (0.36, 0.48)$。减去它剩下 $(1, 0) - (0.36, 0.48) = (0.64, -0.48)$，这是一个长度为 $0.8$、确实与 $\mathbf{q}_1$ 正交的向量（$0.384 - 0.384 = 0$）。把这个剩余部分归一化得 $\mathbf{q}_2 = (0.8, -0.6)$。倒过来读这些步骤，就把每个原向量写成新标准正交基的组合：

$$
\mathbf{a}_1 = 5\,\mathbf{q}_1,
\qquad
\mathbf{a}_2 = 0.6\,\mathbf{q}_1 + 0.8\,\mathbf{q}_2 .
$$

用矩阵记号，这就是 $\mathbf{A} = \mathbf{Q}\mathbf{R}$，其中 $\mathbf{A} = [\mathbf{a}_1\ \mathbf{a}_2]$、$\mathbf{Q} = [\mathbf{q}_1\ \mathbf{q}_2]$，而 $\mathbf{R} = \left(\begin{smallmatrix}5&0.6\\0&0.8\end{smallmatrix}\right)$ 收集了点积 $\mathbf{q}_i\cdot\mathbf{a}_j$。注意 $\mathbf{R}$ 为何是上三角的：按构造，每个 $\mathbf{a}_j$ 只依赖于 $\mathbf{q}_1, \ldots, \mathbf{q}_j$。

把这个思想推广到任意线性无关列表 $\mathbf{a}_1, \ldots, \mathbf{a}_k$，就得到 *Gram–Schmidt 过程*（Gram–Schmidt process，格拉姆–施密特过程）。我们按顺序处理向量：对每个 $\mathbf{a}_j$，减去它在已构造的单位向量 $\mathbf{q}_1, \ldots, \mathbf{q}_{j-1}$ 上的投影 :eqref:`eq_mdl-projection`，再把剩余部分归一化得到 $\mathbf{q}_j$。结果既是 $\operatorname{span}(\mathbf{a}_1, \ldots, \mathbf{a}_k)$ 的标准正交基，也是 *QR 分解*（QR factorization）$\mathbf{A} = \mathbf{Q}\mathbf{R}$，其中 $\mathbf{Q}$ 的列标准正交，$\mathbf{R}$ 是对角元为正的上三角矩阵。线性无关对分解至关重要，因为已经落在前面向量张成中的向量会留下无法归一化的零剩余。如果只想要张成的标准正交基，我们可以直接跳过剩余为零的向量并继续。因此每个有限张成列表都给出一个标准正交基，这也为我们先前依赖的存在性断言提供了依据。

数值库计算 QR 分解时使用一种基于反射的不同算法，它在浮点算术中表现好得多。其输出与 Gram–Schmidt 只在符号上不同：把 $\mathbf{Q}$ 的一列连同 $\mathbf{R}$ 的对应行一起取负，乘积 $\mathbf{Q}\mathbf{R}$ 不变。当 $\mathbf{A}$ 的列独立时，这些符号翻转是唯一的不确定性。让我们把两步 Gram–Schmidt 计算与 `np.linalg.qr` 比较，并验证二者在相差符号的意义下产生相同的列。

```{.python .input #mdl-geometry-linear-algebraic-ops-gram-schmidt-and-qr}
a1, a2 = np.array([3., 4]), np.array([1., 0])
q1 = a1 / np.linalg.norm(a1)
v = a2 - (q1 @ a2) * q1                     # remove the shadow on q1
q2 = v / np.linalg.norm(v)
Q_qr, R_qr = np.linalg.qr(np.stack([a1, a2], axis=1))
print(np.stack([q1, q2], axis=1).round(6))
print(Q_qr.round(6))
print(R_qr.round(6))
```

Gram–Schmidt 产生 $(0.6, 0.8)$ 和 $(0.8, -0.6)$，而 `np.linalg.qr` 返回两列的负值以及 $\mathbf{R}$ 中对角元 $-5$ 和 $-0.8$：同样的基，且在相差符号的意义下与我们手工得到的点积 $5$、$0.6$ 和 $0.8$ 相同。在浮点运算中，执行减法的次序也有影响。在接近相关的列上，上面这种表述（称为*经典*（classical）Gram–Schmidt）会逐渐失去正交性（:exref:`ex_mdl-geometry-linear-algebraic-ops-gram-schmidt`）。

## 高维空间中的相似性

到目前为止，每个结果都配有 $\mathbb{R}^2$ 或 $\mathbb{R}^3$ 中的图像。现在我们转向无法作图的空间，追问两幅真实图像有多相似，以及仅凭巧合，不相关的向量之间应有多大的相似度。我们通过 `d2l.FashionMNIST` 以 NumPy 数组的形式加载 Fashion-MNIST 数据集（:numref:`sec_fashion_mnist`），把每幅图像摊平成缩放到 $[0, 1]$ 的 $784$ 像素行。

```{.python .input #geometry-linear-algebraic-ops-hyperplanes-1}
#@tab mxnet
data = d2l.FashionMNIST()
X_train, y_train = (a.asnumpy() for a in data.read(train=True))
X_test, y_test = (a.asnumpy() for a in data.read(train=False))
X_train = X_train.reshape(-1, 784) / 255
X_test = X_test.reshape(-1, 784) / 255
X_train.shape, X_test.shape
```

```{.python .input #geometry-linear-algebraic-ops-hyperplanes-1}
#@tab pytorch
data = d2l.FashionMNIST()
X_train = data.train.data.numpy().reshape(-1, 784) / 255
y_train = data.train.targets.numpy()
X_test = data.val.data.numpy().reshape(-1, 784) / 255
y_test = data.val.targets.numpy()
X_train.shape, X_test.shape
```

```{.python .input #geometry-linear-algebraic-ops-hyperplanes-1}
#@tab tensorflow, jax
data = d2l.FashionMNIST()
(X_train, y_train), (X_test, y_test) = data.train, data.val
X_train = X_train.reshape(-1, 784) / 255
X_test = X_test.reshape(-1, 784) / 255
X_train.shape, X_test.shape
```

这 $70{,}000$ 幅图像中的每一幅现在都是 $\mathbb{R}^{784}$ 中的一个点。

### 余弦相似度

:eqref:`eq_mdl-angle_formula` 中的比值就是*余弦相似度*（cosine similarity）（:numref:`sec_linear-algebra`）：

$$
\cos\theta = \frac{\mathbf{v}\cdot\mathbf{w}}{\|\mathbf{v}\|\,\|\mathbf{w}\|}
 \;\in\; [-1, 1].
$$
:eqlabel:`eq_mdl-cosine-sim`

余弦相似度比较方向而忽略长度：一幅图像和把它调暗到 $10\%$ 亮度的副本在欧氏距离上相距甚远，但它们的余弦相似度仍是 $1$。

这种尺度不变性使余弦相似度成为嵌入上的最近邻检索以及对比学习目标（如 SimCLR :cite:`Chen.Kornblith.Norouzi.ea.2020`）的标准度量，后者对齐同一图像的两个视角所产生的嵌入的方向。原始 transformer 的注意力层做了不同的选择：它使用按 $1/\sqrt{d}$ 缩放的*未归一化*点积（原因我们很快推导），因此向量长度在那里仍然携带信息。许多后来的模型先对查询和键归一化（:numref:`subsec_qk-norm`），这又把得分变回缩放后的余弦。

### 随机方向的近正交性

假设我们取两幅不相关的图像或两个不相关的嵌入。纯凭机会，它们之间的余弦相似度应该是多大？没有基线，我们就无法判断观测到的余弦是否算得上大。最干净的基线是在单位球面上均匀随机选取的方向，对空间的任何区域都无偏好。

**命题（近正交性）。** *固定单位向量 $\mathbf{u} \in \mathbb{R}^d$，并设 $\mathbf{v}$ 从 $\mathbb{R}^d$ 的单位球面上均匀抽取。则 $\cos\theta = \mathbf{u}\cdot\mathbf{v}$ 满足*

$$
\mathbb{E}[\cos\theta] = 0,
\qquad
\textrm{Var}(\cos\theta) = \frac{1}{d},
\qquad
\Pr\bigl(|\cos\theta| \ge \varepsilon\bigr) \le \frac{1}{d\,\varepsilon^2}
\quad \textrm{for every } \varepsilon > 0.
$$

**证明。** 由于球面上的均匀分布在旋转下不变，我们可以旋转坐标使 $\mathbf{u} = \mathbf{e}_1$；于是 $\cos\theta = v_1$。分布在符号翻转 $\mathbf{v} \mapsto -\mathbf{v}$ 下也不变，故 $\mathbb{E}[v_1] = 0$。由对称性，每个坐标有相同的二阶矩 $\mathbb{E}[v_i^2]$。由于 $\sum_{i=1}^d v_i^2 = \|\mathbf{v}\|^2 = 1$，取期望得 $d\,\mathbb{E}[v_1^2] = \mathbb{E}\bigl[\sum_{i=1}^d v_i^2\bigr] = 1$，因此 $\textrm{Var}(\cos\theta) = \mathbb{E}[v_1^2] = 1/d$。尾部不等式直接由切比雪夫不等式（Chebyshev's inequality）$\Pr(|X - \mathbb{E}[X]| \ge \varepsilon) \le \textrm{Var}(X)/\varepsilon^2$（:numref:`sec_prob`）得到。$\blacksquare$

因此两个随机方向之间的典型余弦是 $1/\sqrt{d}$ 的量级。在 $d = 784$ 时，标准差为 $1/28 \approx 0.036$，也就是说图像空间中两个随机方向几乎总是离正交只差几度。切比雪夫不等式把看到 $|\cos\theta| \ge 0.1$ 的概率放缩到 $1/(784 \cdot 0.01) \approx 0.13$，而真实概率低于 $0.01$。切比雪夫不等式偏松是因为它只用到了方差；更尖锐的指数型界见 :numref:`sec_mdl-concentration-generalization`。

低维度的情形完全不同（:numref:`fig_mdl-la-cosine-highd`）。在平面（$d = 2$）中，固定方向与随机方向之间的夹角在 $[0, \pi]$ 上均匀分布，因此落在离正交 $0.1$ 弧度以内的概率与落在离共线 $0.1$ 弧度以内的概率一样大（各约 $6\%$）。然而*余弦*却堆积在 $\pm 1$ 附近，因为 $\cos\theta$ 在 $\theta = 0$ 和 $\theta = \pi$ 附近变得平坦：$|\cos\theta| > 0.9$ 的概率约为 $0.29$，相比之下 $|\cos\theta| < 0.1$ 的概率只有 $0.06$。在 $d = 3$ 时，余弦在 $[-1, 1]$ 上均匀分布，这是阿基米德（Archimedes）早已知道的经典结果。从 $d = 4$ 起，密度在 $0$ 处达到峰值；到 $d = 10$ 时它形成宽度为 $1/\sqrt{10} \approx 0.32$ 的钟形，到 $d = 1000$ 时已收窄成宽度约 $0.03$ 的尖峰。

![维度 $d = 2$、$10$ 和 $1000$ 下独立随机单位向量之间余弦的直方图。在 $d = 2$ 中，尽管夹角均匀分布，余弦仍堆积在 $\pm 1$ 附近。到 $d = 10$ 时它形成围绕 $0$ 的钟形，到 $d = 1000$ 时集中为宽度 $\approx 1/\sqrt{d}$ 的窄尖峰，与命题相符。](../img/mdl-la-cosine-highd.svg)
:label:`fig_mdl-la-cosine-highd`

让我们在 $d = 784$ 下用模拟检验这个各向同性基线。由于标准高斯向量的分布在旋转下不变，将其归一化便产生均匀随机单位向量。在同一个单元里，我们还估计稍后推导注意力时需要的一个方差：$64$ 维中独立标准正态向量的 $\mathbf{q}\cdot\mathbf{k}$ 的方差。

```{.python .input #mdl-geometry-linear-algebraic-ops-near-orthogonality-of-random-directions-1}
rng = np.random.default_rng()
d = 784
U = rng.standard_normal((10000, d))
U /= np.linalg.norm(U, axis=1, keepdims=True)
V = rng.standard_normal((10000, d))
V /= np.linalg.norm(V, axis=1, keepdims=True)
q, k = rng.standard_normal((10000, 64)), rng.standard_normal((10000, 64))
np.std((U * V).sum(axis=1)), 1 / np.sqrt(d), np.var((q * k).sum(axis=1))
```

经验标准差与 $1/\sqrt{784} \approx 0.036$ 相符，未归一化点积的方差接近 $64$，即维度数。

然而，真实数据很少呈各向同性。两幅不相关的 Fashion-MNIST 图像表现得像接近正交的向量吗？让我们抽取 $5{,}000$ 对随机的测试图像并测量它们的余弦，先在原始像素上测，再在减去平均训练图像之后测。

```{.python .input #mdl-geometry-linear-algebraic-ops-near-orthogonality-of-random-directions-2}
def cosines(A, B):
    """Cosine similarity between corresponding rows of A and B."""
    return (A * B).sum(axis=1) / (np.linalg.norm(A, axis=1)
                                  * np.linalg.norm(B, axis=1))

i, j = rng.integers(0, len(X_test), (2, 5000))
mean_image = X_train.mean(axis=0)
raw = cosines(X_test[i], X_test[j])
centered = cosines(X_test[i] - mean_image, X_test[j] - mean_image)
raw.mean(), raw.std(), centered.mean(), centered.std()
```

差得很远。原始图像的平均余弦约为 $0.6$，标准差约 $0.18$，远非 $0 \pm 0.036$。原因很简单：像素强度非负，所以每幅图像都位于 $\mathbb{R}^{784}$ 的同一正卦限（positive orthant）中，负点积根本不可能出现。减去平均图像把余弦的中心移到 $0$，但它们约 $0.34$ 的标准差仍是各向同性值的近十倍。按我们的命题，$0.34$ 的散布对应于只有八九个维度中的随机方向（$1/0.34^2$ 介于 $8$ 和 $9$ 之间）。以余弦而论，中心化后的图像表现得像一团生活在不到十个维度而非 $784$ 个维度中的点云，这是我们在 :numref:`sec_mdl-svd-low-rank` 中将研究的低秩结构的初次一瞥。实践中，这意味着一个余弦只有当它显著超出*同一*数据集中不相关对的散布时才可算作大；而训练嵌入模型所做的，正是把相关对推到这个背景之上。

### 注意力得分的尺度

点积注意力（:numref:`sec_attention-scoring-functions`）用 $\mathbf{q}\cdot\mathbf{k}_j/\sqrt{d}$ 为查询 $\mathbf{q} \in \mathbb{R}^d$ 对键 $\mathbf{k}_1, \mathbf{k}_2, \ldots$ 打分，并把这些得分送入 softmax :cite:`Vaswani.Shazeer.Parmar.ea.2017`。一个简短的方差计算解释了 $\sqrt{d}$ 从何而来。设 $\mathbf{q}$ 与 $\mathbf{k}$ 的全部 $2d$ 个分量相互独立、均值为 $0$、方差为 $1$。那么每个乘积 $q_i k_i$ 的均值为 $0$、方差为 $\mathbb{E}[q_i^2]\,\mathbb{E}[k_i^2] = 1$，且不同项互不相关，因为 $\mathbb{E}[(q_i k_i)(q_j k_j)] = \mathbb{E}[q_i]\,\mathbb{E}[k_i]\,\mathbb{E}[q_j]\,\mathbb{E}[k_j] = 0$（$i \neq j$ 时）。因此 $d$ 项的方差相加：

$$
\textrm{Var}(\mathbf{q}\cdot\mathbf{k})
 = \sum_{i=1}^d \textrm{Var}(q_i k_i) = d.
$$

于是原始点积的标准差为 $\sqrt{d}$，随头维度增长；除以 $\sqrt{d}$ 恢复单位方差。没有这一缩放，softmax 会饱和成接近独热（one-hot）的权重。在 $d = 64$ 时，原始得分的标准差为 $8$，相差 $8$ 的两个得分得到的 softmax 权重是 $0.9997$ 和 $0.0003$；除以 $\sqrt{d} = 8$ 后权重回到健康的 $0.73$ 和 $0.27$。几何给出完全相同的缩放：每个向量的长度约为 $\sqrt{d}$，而不相关方向之间的余弦约为 $1/\sqrt{d}$，因此它们的点积的典型大小为 $\sqrt{d}\cdot\sqrt{d}\cdot (1/\sqrt{d}) = \sqrt{d}$。

然而，当不相关的键很多时，近正交性并不能使它们变得无害。虽然任何单个不相关余弦的尺度是 $1/\sqrt{d}$，但 $n$ 个独立键中的*最大*余弦在主导阶上按 $\sqrt{2\ln n / d}$ 增长。在大型检索索引中，这种最坏情形的背景匹配比 $1/\sqrt{d}$ 大好几倍，因此相关键必须跨过一道高得多的门槛，而这正是训练所安排的（:exref:`ex_mdl-geometry-linear-algebraic-ops-random-cosines` 给出了这个效应的具体数字）。

## 超平面与决策边界

线性分类器就输入 $\mathbf{x}$ 提出两个几何问题：它落在决策边界的哪一侧，以及它离边界有多远？本节自始至终把边界写作 $\mathbf{w}\cdot\mathbf{x} + b = 0$。

### 超平面与带符号距离

在平面上，这个方程定义一条直线，一个简单的例子可以说明 $\mathbf{w}$ 和 $b$ 的分工。取 $\mathbf{w} = (2, 1)$ 和 $b = -1$。满足 $2x + y - 1 = 0$ 的点构成直线 $y = 1 - 2x$。这条直线上的每个点 $\mathbf{x}$ 都满足 $\mathbf{w}\cdot\mathbf{x} = -b$，因此它的影子在 $\mathbf{w}$ 上具有相同的带符号长度 :eqref:`eq_mdl-signed-length`：

$$
\frac{\mathbf{w}\cdot\mathbf{x}}{\|\mathbf{w}\|} = \frac{-b}{\|\mathbf{w}\|} = \frac{1}{\sqrt{5}}.
$$

从几何上看，这条直线与 $\mathbf{w}$ 垂直，并在带符号位置 $-b/\|\mathbf{w}\|$ 处与它相交，距原点 $|b|/\|\mathbf{w}\| = 1/\sqrt{5} \approx 0.45$。

在高维空间中一切不变。$\mathbb{R}^d$ 中的*超平面*（hyperplane）是集合 $\{\mathbf{x} : \mathbf{w}\cdot\mathbf{x} + b = 0\}$，其中 $\mathbf{w} \neq \mathbf{0}$；我们称 $\mathbf{w}$ 为它的*法向量*（normal vector），$b$ 为它的*偏移*（offset）。它就是子空间 $\mathbf{w}\cdot\mathbf{x} = 0$ 平移后的副本，后者的维度为 $d - 1$（:numref:`subsec_mdl-rank`）：在 $\mathbb{R}^2$ 中是一条直线，在 $\mathbb{R}^3$ 中是一个平面，在图像空间中则是一张 $783$ 维的平坦薄片。超平面把 $\mathbb{R}^d$ 分成两个*半空间*（half-spaces）：$\mathbf{w}\cdot\mathbf{x} + b > 0$ 和 $\mathbf{w}\cdot\mathbf{x} + b < 0$。调整 $b$ 使超平面沿 $\mathbf{w}$ 平行于自身平移而不倾斜。

任意一点 $\mathbf{x}$ 离超平面有多远？取超平面上的任意一点 $\mathbf{x}_0$，即 $\mathbf{w}\cdot\mathbf{x}_0 = -b$。$\mathbf{x}$ 到超平面的距离是位移 $\mathbf{x} - \mathbf{x}_0$ 在法向量 $\mathbf{w}$ 上影子的带符号长度，由此得到*带符号距离*（signed distance）：

$$
\frac{\mathbf{w}\cdot(\mathbf{x} - \mathbf{x}_0)}{\|\mathbf{w}\|}
 = \frac{\mathbf{w}\cdot\mathbf{x} + b}{\|\mathbf{w}\|}.
$$
:eqlabel:`eq_mdl-signed-distance`

注意 $\mathbf{x}_0$ 完全消去了：带符号距离只依赖 $\mathbf{x}$、$\mathbf{w}$ 和 $b$。它在 $\mathbf{w}$ 指向的一侧为正，在相反一侧为负，在超平面本身上为零。在我们的平面例子里，原点位于带符号距离 $-1/\sqrt{5}$ 处，而点 $(1, 1)$ 的得分为 $\mathbf{w}\cdot\mathbf{x} + b = 2$，把它放在正侧带符号距离 $+2/\sqrt{5} \approx 0.89$ 处；它在直线上的最近点是 $(1, 1) - (2/5)(2, 1) = (0.2, 0.6)$。点 $(0, 1)$ 得分为 $0$，恰好落在直线上（:numref:`fig_mdl-la-hyperplane`）。

![带法向量 $\mathbf{w}$ 的超平面 $\mathbf{w}\cdot\mathbf{x}+b=0$。左：取 $\mathbf{w}=(2, 1)$、$b=-1$ 时，超平面是距原点 $1/\sqrt{5}$ 的直线 $2x+y=1$；点 $(1, 1)$ 位于 $\mathbf{w}$ 指向一侧、带符号距离 $2/\sqrt{5}$ 处，阴影半平面为 $\mathbf{w}\cdot\mathbf{x}+b>0$。右：在三维中同一方程定义一个平面。](../img/mdl-la-hyperplane.svg)
:label:`fig_mdl-la-hyperplane`

对带标签的样本 $(\mathbf{x}, y)$（$y \in \{-1, +1\}$），我们还想知道它是否落在*正确*的一侧。把带符号距离乘以标签便定义了*间隔*（margin）$y\,(\mathbf{w}\cdot\mathbf{x} + b)/\|\mathbf{w}\|$，它在分类正确时为正，且点在其所属半空间中陷得越深，间隔越大。对任意 $c > 0$ 做重标度 $(\mathbf{w}, b) \to (c\mathbf{w}, cb)$ 使超平面和间隔都不变，而原始得分 $\mathbf{w}\cdot\mathbf{x} + b$ 却乘上了 $c$。因此任何最大化原始得分的学习目标都必须约束 $\mathbf{w}$ 的尺度。

### 最近均值分类器
:label:`subsec_mdl-nearest-mean`

应当选哪个超平面来分开两个类？最简单的规则根本不需要迭代训练：把 $\mathbf{x}$ 指派给均值离它更近的类。值得注意的是，这条规则本身就是一个超平面。设 $\bar{\mathbf{x}}_0$ 和 $\bar{\mathbf{x}}_1$ 表示两个类均值。把两个平方距离都展开，二次项 $\|\mathbf{x}\|^2$ 在两边相消：

$$
\begin{aligned}
\|\mathbf{x} - \bar{\mathbf{x}}_1\|^2 < \|\mathbf{x} - \bar{\mathbf{x}}_0\|^2
&\iff -2\,\mathbf{x}\cdot\bar{\mathbf{x}}_1 + \|\bar{\mathbf{x}}_1\|^2
      < -2\,\mathbf{x}\cdot\bar{\mathbf{x}}_0 + \|\bar{\mathbf{x}}_0\|^2 \\
&\iff (\bar{\mathbf{x}}_1 - \bar{\mathbf{x}}_0)\cdot\mathbf{x}
      - \tfrac12\bigl(\|\bar{\mathbf{x}}_1\|^2 - \|\bar{\mathbf{x}}_0\|^2\bigr) > 0.
\end{aligned}
$$

利用恒等式 $\|\mathbf{a}\|^2 - \|\mathbf{c}\|^2 = (\mathbf{a} - \mathbf{c})\cdot(\mathbf{a} + \mathbf{c})$，最后的不等式变成 $\mathbf{w}\cdot\mathbf{x} + b > 0$，其中

$$
\mathbf{w} = \bar{\mathbf{x}}_1 - \bar{\mathbf{x}}_0,
\qquad
b = -\mathbf{w}\cdot\tfrac12\left(\bar{\mathbf{x}}_0 + \bar{\mathbf{x}}_1\right).
$$

所以“最近均值”就是垂直平分超平面（perpendicular bisector）：其法向量从一个均值指向另一个，并且正好穿过它们的中点。没有需要手工调节的阈值，而且这条规则对统一的像素重标度不变：把每个像素乘以 $c > 0$ 使 $\mathbf{w} \to c\mathbf{w}$、$b \to c^2 b$，每个得分都乘上 $c^2$ 而任何预测都不变（:exref:`ex_mdl-geometry-linear-algebraic-ops-nearest-centroid` 把这种不变性推广到旋转和平移，并构造出一个*确实会*改变预测的逐像素重标度）。

在 T 恤和长裤上检验这个分类器之前，让我们先看看两个类均值并计算它们之间的夹角。

```{.python .input #geometry-linear-algebraic-ops-hyperplanes-2}
X0, X1 = X_train[y_train == 0], X_train[y_train == 1]    # t-shirts, trousers
mean_0, mean_1 = X0.mean(axis=0), X1.mean(axis=0)
d2l.show_images([mean_0.reshape(28, 28), mean_1.reshape(28, 28)], 1, 2,
                titles=['mean t-shirt', 'mean trousers'], cmap='Greys')
np.degrees(angle(mean_0, mean_1))
```

两幅均值图像都很模糊却一眼可辨。它们之间只有约 $33^\circ$（余弦为 $0.84$），远非正交，因为两种服装都占据画面明亮的中心。看到两个均值在角度上如此接近可能让我们悲观，但最近均值分类器并不要求均值正交；它只依赖二者的*差*。让我们在全部 $2{,}000$ 张 T 恤和长裤测试图像上评估它。

```{.python .input #geometry-linear-algebraic-ops-hyperplanes-4}
w = mean_1 - mean_0
b = -w @ (mean_0 + mean_1) / 2
mask = (y_test == 0) | (y_test == 1)
X2, y2 = X_test[mask], y_test[mask]
predictions = X2 @ w + b > 0                              # True: trousers
np.mean(predictions == (y2 == 1))
```

这条规则正确分类了约 $92\%$ 的测试图像，$2{,}000$ 张中只有 $169$ 张落到错误一侧。我们所做的不过是求每类的平均，再检查每张测试图像落在一个超平面的哪一侧。

为理解剩余误差从何而来，我们把每张测试图像压缩成一个数，即它到边界的带符号距离 :eqref:`eq_mdl-signed-distance`，并为每个类别绘制直方图。

```{.python .input #geometry-linear-algebraic-ops-projection-histogram}
dist = (X2 @ w + b) / np.linalg.norm(w)         # signed distance to boundary
bins = np.linspace(dist.min(), dist.max(), 51)
counts = [np.histogram(dist[y2 == c], bins)[0] for c in (0, 1)]
top = max(counts[0].max(), counts[1].max())
d2l.plot([bins[:-1]] * 2 + [[0, 0]], counts + [[0, top]], 'signed distance',
         'number of images', fmts=('-', 'm--', 'k:'),
         legend=['t-shirts', 'trousers', 'boundary'], figsize=(5, 3))
```

两个类形成彼此分开的峰，其尾部越过边界。T 恤形成以 $-4$ 为中心的宽峰，而长裤在 $+4$ 附近形成更尖的峰，并有一条向零延伸的长尾。平均而言，每类都位于其训练均值的带符号距离附近，即 $\mp\|\mathbf{w}\|/2 \approx \mp 3.2$。让我们计算每类沿 $\mathbf{w}$ 的标准差并统计落在错误一侧的样本数，把这幅图定量化。

```{.python .input #mdl-geometry-linear-algebraic-ops-the-nearest-mean-classifier-1}
(dist[y2 == 0].std(), dist[y2 == 1].std(),
 int((dist[y2 == 0] > 0).sum()), int((dist[y2 == 1] < 0).sum()))
```

沿 $\mathbf{w}$ 方向，T 恤的标准差约为 $2.4$，长裤约为 $1.7$，有 $101$ 件 T 恤和 $68$ 条长裤被误分类。由于每个类中心离边界不到两个标准差，百分之几的错误率完全在预料之中。注意中点规则的内在局限：它只看两个类均值，没有办法顾及任何一团点云的大小或形状。当我们把它用于外观更为相似的更难类别对，比如 T 恤对衬衫或套头衫对外套时，会发生什么？

```{.python .input #mdl-geometry-linear-algebraic-ops-the-nearest-mean-classifier-2}
# t-shirt/trouser, t-shirt/shirt, pullover/coat
for a, c in [(0, 1), (0, 6), (2, 4)]:
    m_a = X_train[y_train == a].mean(axis=0)
    m_c = X_train[y_train == c].mean(axis=0)
    w_ac, b_ac = m_c - m_a, -(m_c - m_a) @ (m_a + m_c) / 2
    pair = (y_test == a) | (y_test == c)
    acc = np.mean((X_test[pair] @ w_ac + b_ac > 0) == (y_test[pair] == c))
    dist_ac = (X_test[pair] @ w_ac + b_ac) / np.linalg.norm(w_ac)
    sd_a, sd_c = (dist_ac[y_test[pair] == k].std() for k in (a, c))
    names = data.text_labels([a, c])
    print(f'{names[0]:>8} vs {names[1]:<9}accuracy {acc:.3f}   '
          f'||w||/2 {np.linalg.norm(w_ac) / 2:.2f}   '
          f'std along w {sd_a:.2f}, {sd_c:.2f}')
```

准确率急剧下降：T 恤对衬衫降到约 $79\%$，套头衫对外套降到约 $72\%$。其余各列解释了原因。每个训练均值距边界 $\|\mathbf{w}\|/2$，而决定重叠程度的是这段距离以每类沿 $\mathbf{w}$ 的标准差为单位来度量时的大小。对 T 恤和长裤，间隙是 $1.4$ 到 $1.9$ 个标准差；对两个更难的对，它缩小到只有 $0.6$ 到 $1.0$ 个标准差，于是放在中点的边界正好从两类的主体中穿过。解决办法是把 $\mathbf{w}$ 偏离那些类内变化剧烈的方向，这正是 Fisher 线性判别（Fisher's linear discriminant）背后的思想（:exref:`ex_mdl-geometry-linear-algebraic-ops-fisher-direction`）。softmax 回归更进一步，直接从数据学习倾角和偏移，而深度网络则把输入本身变换成一种表示，使各类变得几乎可被单个超平面分开。

### 作为堆叠超平面的层

线性神经网络层并行地执行许多超平面检验。矩阵-向量乘积 $\mathbf{A}\mathbf{x}$ 的第 $i$ 个分量是 $\mathbf{A}$ 第 $i$ 行与 $\mathbf{x}$ 的点积，即关于法向量 $\mathbf{a}_i$ 的得分 $\mathbf{a}_i\cdot\mathbf{x}$，而加上偏置向量就把每个分量变成一个超平面得分。例如，:numref:`sec_softmax` 在 Fashion-MNIST 上的十分类 softmax 层存储了十个法向量 $\mathbf{w}_1, \ldots, \mathbf{w}_{10}$ 和十个偏移。由于它预测得分最高的类，分开类 $i$ 和类 $j$ 的决策边界是两个得分打平的超平面 $(\mathbf{w}_i - \mathbf{w}_j)\cdot\mathbf{x} + (b_i - b_j) = 0$。

为了具体看到这一点，取本章反复使用的矩阵 $\mathbf{A} = \left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$ 和输入 $\mathbf{x} = (2, -1)$。第一行给出 $1\cdot 2 + 2\cdot(-1) = 0$，即 $\mathbf{x}$ 恰好落在以 $(1, 2)$ 为法向量、过原点的超平面上。第二行给出 $-2 - 3 = -5$，把 $\mathbf{x}$ 放在以 $(-1, 3)$ 为法向量的超平面的负侧，带符号距离 $-5/\sqrt{10} \approx -1.58$。把两个结果堆叠起来就是 $\mathbf{A}\mathbf{x} = (0, -5)$。

逐行观察 $\mathbf{A}\mathbf{x}$ 把线性层看成一组堆叠的超平面检验，但它还有两个关键问题没有回答：这个变换把哪些输入压缩为零，以及它的作用何时可以求逆？在 :numref:`sec_mdl-linear-maps` 中，按列读同一个乘积将同时回答这两个问题。

## 小结

点积用完全相同的公式把长度、夹角和投影从平面推广到任意维度。向直线或子空间投影产生唯一的最近点，其特征是残差与目标空间正交；由这一个几何事实导出柯西–施瓦茨不等式（它使高维夹角有良好定义）和最小二乘的正规方程。Gram–Schmidt 过程把任何张成列表变成标准正交基，给出 QR 分解的 $\mathbf{Q}$ 因子。虽然 $\mathbb{R}^d$ 中的随机方向接近正交、典型余弦为 $1/\sqrt{d}$ 的量级，但真实图像数据集远非各向同性，因此观测到的余弦只有相对于来自同一分布的不相关对才有意义。最后，最近均值分类器定义了平分两个类均值的单个超平面：它在 T 恤对长裤上达到约 $92\%$ 的准确率，但在视觉上相似的类别对上降到 $72\%$–$79\%$，此时类沿边界法向的散布至关重要。

## 练习

1. [code] **随机向量之间的余弦。**
    1. 通过归一化标准高斯向量，在 $d = 10{,}000$ 维中抽取 $1{,}000$ 对独立的随机单位向量，并计算每对的余弦。把经验标准差与近正交命题的预测 $1/\sqrt{d} = 0.01$ 比较，并报告观测到的最大 $|\cos\theta|$。
    1. 一个检索系统将一个查询与 $n$ 个键比较，返回余弦最大的键。把查询和键建模为 $d = 256$ 维中的独立随机单位向量。对 $n = 10$、$10^3$ 和 $10^5$ 计算 $n$ 个余弦的最大值，并与 $\sqrt{2\ln n / d}$（方差为 $1/d$ 的 $n$ 个独立高斯抽样的最大值的主导阶估计）比较。当从 $10^5$ 个键中挑选最优匹配时，不相关的键能达到多大的余弦？判定两个嵌入相关的阈值应如何随 $n$ 和 $d$ 缩放？
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-random-cosines`

1. **最近均值与不变性。** 当 $\mathbf{w}\cdot\mathbf{x} + b > 0$ 时，最近均值规则把 $\mathbf{x}$ 指派给类 $1$，其中 $\mathbf{w} = \bar{\mathbf{x}}_1 - \bar{\mathbf{x}}_0$ 且 $b = -\mathbf{w}\cdot\tfrac12(\bar{\mathbf{x}}_0 + \bar{\mathbf{x}}_1)$。
    1. 设每张训练和测试图像都经历同一变换 $\mathbf{x} \mapsto c\mathbf{Q}\mathbf{x} + \mathbf{z}$，其中 $c > 0$，$\mathbf{Q}$ 是满足 $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}$ 的方阵，$\mathbf{z}$ 是固定向量，并且我们重新计算类均值和 $b$。证明任何预测都不变，并把这与正文讨论的重标度 $\mathbf{w} \to c\mathbf{w}$、$b \to c^2 b$ 联系起来。
    1. 把每个像素标准化到单位方差，相当于用一个正对角矩阵 $\mathbf{D}$ 把 $\mathbf{x}$ 替换为 $\mathbf{D}\mathbf{x}$。构造 $\mathbb{R}^2$ 中的两个类均值和一个测试点，使预测类在这种 $\mathbf{D}$ 下发生翻转。
    1. 在最近均值规则下有 $q$ 个类时，证明指派给类 $i$ 的区域是 $q - 1$ 个半空间 $(\bar{\mathbf{x}}_i - \bar{\mathbf{x}}_j)\cdot\mathbf{x} + b_{ij} > 0$（$j \neq i$）的交集，并求 $b_{ij}$。把它与 softmax 层的两两边界 $(\mathbf{w}_i - \mathbf{w}_j)\cdot\mathbf{x} + (b_i - b_j) = 0$ 比较：权重和偏置取何值时，softmax 层能复现最近均值分类器？
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-nearest-centroid`

1. **正交与斜投影算子。**
    1. 设 $\mathbf{P}$ 满足 $\mathbf{P}^2 = \mathbf{P}$ 且 $\mathbf{P}^\top = \mathbf{P}$。证明对每个 $\mathbf{x}$，$\mathbf{P}\mathbf{x}$ 落在 $\mathbf{P}$ 的列空间中，且 $\mathbf{x} - \mathbf{P}\mathbf{x}$ 与该列空间正交。再用勾股定理推出 $\mathbf{P}\mathbf{x}$ 是列空间中的最近点，而不借助标准正交基。
    1. 矩阵 $\mathbf{P}_{\mathrm{o}} = \left(\begin{smallmatrix}1&1\\0&0\end{smallmatrix}\right)$ 满足 $\mathbf{P}_{\mathrm{o}}^2 = \mathbf{P}_{\mathrm{o}}$ 但不对称。对 $\mathbf{x} = (1, 1)$，计算 $\mathbf{P}_{\mathrm{o}}\mathbf{x}$ 以及 $\mathbf{x}$ 到同一列空间（第一个坐标轴）的正交投影，并给出各自到 $\mathbf{x}$ 的距离。$\mathbf{P}_{\mathrm{o}}$ 沿什么方向投影点？
    1. 证明任何满足 $\mathbf{P}^2 = \mathbf{P}$ 的矩阵 $\mathbf{P}$ 把每个 $\mathbf{x}$ 分解为 $\mathbf{P}\mathbf{x} + (\mathbf{x} - \mathbf{P}\mathbf{x})$，第一项落在 $\mathbf{P}$ 的列空间中，第二项落在其零空间 $\{\mathbf{z} : \mathbf{P}\mathbf{z} = \mathbf{0}\}$ 中。证明这两个子空间正交当且仅当 $\mathbf{P}^\top = \mathbf{P}$。
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-projectors`

1. [code] **倾斜边界。** ● 均值差法向量 $\boldsymbol{\Delta} = \bar{\mathbf{x}}_1 - \bar{\mathbf{x}}_0$ 忽略了每类图像围绕其均值的散布方式。设 $\mathbf{C}$ 为训练集上两类类内协方差矩阵的平均。Fisher 线性判别 :cite:`Fisher.1936` 选取使

   $$
   J(\mathbf{w}) = \frac{(\mathbf{w}\cdot\boldsymbol{\Delta})^2}{\mathbf{w}^\top\mathbf{C}\mathbf{w}},
   $$

   （投影后类均值间的平方间隔除以投影的类内方差）最大化的法向量 $\mathbf{w}$。当 $\mathbf{C}$ 正定（对所有 $\mathbf{v} \neq \mathbf{0}$ 有 $\mathbf{v}^\top\mathbf{C}\mathbf{v} > 0$）时，其逆 $\mathbf{C}^{-1}$ 存在，且最大化子为 $\mathbf{w} \propto \mathbf{C}^{-1}\boldsymbol{\Delta}$。（本题用到 :numref:`subsec_mdl-inverses` 的矩阵逆、:numref:`subsec_mdl-psd` 的正定性，以及 :numref:`subsec_mdl-condition-number` 的条件数。）
    1. 证明对每个 $c \neq 0$ 有 $J(c\mathbf{w}) = J(\mathbf{w})$。当 $\mathbf{C} = s^2\mathbf{I}$ 时，应用柯西–施瓦茨不等式证明 $\boldsymbol{\Delta}$ 最大化 $J$。
    1. 使用正文中 T 恤和长裤的数组 `X0` 与 `X1`，计算 $\mathbf{C}$，并令 $\bar s^2 = \operatorname{tr}(\mathbf{C})/784$ 为平均像素方差。对这些图像，$\mathbf{C}$ 的条件数约为 $10^9$，因为一些边界像素几乎不变。对 $\gamma \in \{10^{-4}, 10^{-2}, 1, 10^{2}, 10^{4}\}$，构造正则化法向量 $\mathbf{w}_\gamma = (\mathbf{C} + \gamma\bar s^2\mathbf{I})^{-1}\boldsymbol{\Delta}$，把边界放在两个均值的中点处，并评估训练和测试准确率。接着，从每个类留出 $1{,}000$ 张训练图像，在其余图像上重新计算 $\mathbf{C}$ 和类均值，用留出集上的验证准确率选择 $\gamma$，并用该 $\mathbf{w}_\gamma$ 重绘带符号距离直方图。
    1. 为什么当 $\gamma \to \infty$ 时 $\mathbf{w}_\gamma$ 与 $\boldsymbol{\Delta}$ 对齐？为什么用 $\bar s^2$ 缩放正则项，而不是加上 $\mathbf{I}$ 的固定倍数？
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-fisher-direction`

1. [code] **浮点中的 Gram–Schmidt。** ● Gram–Schmidt 过程可以按两种代数上等价的次序执行。经典 Gram–Schmidt（CGS）通过归一化 $\mathbf{a}_j - \sum_{i<j}(\mathbf{q}_i\cdot\mathbf{a}_j)\,\mathbf{q}_i$ 计算 $\mathbf{q}_j$，如我们的两向量示例。修正 Gram–Schmidt（MGS）初始化 $\mathbf{v} = \mathbf{a}_j$，对 $i = 1, \ldots, j-1$ 依次更新 $\mathbf{v} \leftarrow \mathbf{v} - (\mathbf{q}_i\cdot\mathbf{v})\,\mathbf{q}_i$，然后归一化 $\mathbf{v}$。
    1. 证明 CGS 与 MGS 在精确算术中产生相同的向量。
    1. 实现两种算法，并在元素为 $1/(i + j - 1)$ 的希尔伯特矩阵（Hilbert matrix）$\mathbf{H}_n$（$n = 4, 6, 8, 10, 12$，其列接近线性相关）上运行。对 CGS、MGS 和 `np.linalg.qr` 绘制 $\|\mathbf{Q}^\top\mathbf{Q} - \mathbf{I}\|_F$ 随 $n$ 的变化。对每种方法，以 $\|\mathbf{P}^2 - \mathbf{P}\|_F$ 度量，$\mathbf{P} = \mathbf{Q}\mathbf{Q}^\top$ 从哪个 $n$ 起不再起到投影算子的作用？
    1. 把 CGS 的减法步骤对每一列执行两次，第二次在第一次留下的向量上进行。与单次 CGS 以及 MGS 相比，所得列离标准正交有多近？通过比较进入第一次与第二次减法的沿 $\mathbf{q}_1, \ldots, \mathbf{q}_{j-1}$ 分量的大小来解释这一改进。
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-gram-schmidt`

1. [extended] **打包近正交方向。** ●● 虽然 $\mathbb{R}^d$ 最多容纳 $d$ 个相互正交的方向，它却可以打包多得多的方向使其两两余弦保持很小。:citet:`Elhage.Hume.Olsson.ea.2022` 利用这种几何解释了宽度为 $d$ 的层如何在*叠加*（superposition）中以近正交方向表示多于 $d$ 个特征。它们的特征是*稀疏*的：每个特征只在输入的一小部分上激活，因此同一时刻只需读出少数几个。设 $\mathbf{u}_1, \ldots, \mathbf{u}_n$ 为 $\mathbb{R}^d$ 中的单位向量，堆叠成 $\mathbf{U} \in \mathbb{R}^{n \times d}$ 的行，并设 $\mu = \max_{i \neq j}|\mathbf{u}_i\cdot\mathbf{u}_j|$ 表示其最坏的两两干扰。
    1. 在坐标下展开 $\sum_{i,j}(\mathbf{u}_i\cdot\mathbf{u}_j)^2$，证明它等于 $\sum_{k,l}\bigl(\sum_i u_{ik}u_{il}\bigr)^2$，即 $d \times d$ 矩阵 $\mathbf{U}^\top\mathbf{U}$ 各元素平方之和。用它的 $d$ 个对角项以及形如 $\sum_{k=1}^d a_k^2 \ge \bigl(\sum_k a_k\bigr)^2/d$ 的柯西–施瓦茨不等式给出该和的下界，注意 $\sum_k (\mathbf{U}^\top\mathbf{U})_{kk} = n$。把原来的和上界放缩到 $n + n(n-1)\mu^2$，推导 *Welch 界*（Welch bound）:cite:`Welch.1974`：

       $$
       \mu^2 \ge \frac{n - d}{d\,(n - 1)}.
       $$

       对 $d = 32$、$n = 64$ 和 $n = 512$ 求这个界的值。
    1. 对所有点对做联合界（union bound）表明：独立随机方向使 $\mu \le \varepsilon$ 对量级为 $e^{d\varepsilon^2/4}$ 的 $n$ 成立（:numref:`sec_mdl-concentration-generalization`）。对 $d = 32$ 和 $n \in \{64, 128, 256, 512\}$，计算随机单位向量的 $\mu$，并与 Welch 界比较。
    1. 直接通过优化减小 $\mu$：对偶数幂如 $p = 10$ 最小化 $\sum_{i \neq j}(\mathbf{u}_i\cdot\mathbf{u}_j)^{p}$，在 $\mathbf{U}$ 上做梯度步并在每步之后重新归一化每一行。对 $d \in \{16, 32, 48, 64\}$ 和 $n \in \{d, 2d, 4d, 8d, 16d\}$，绘制随机向量、优化后的向量以及 Welch 界下 $\mu$ 随 $n$ 的变化。
    1. 用这些曲线估计：对每个 $d$，优化后的方向保持 $\mu \le 0.2$ 的最大 $n$ 是多少。与随机方向的增长率 $e^{d\varepsilon^2/4}$ 相比，这一容量如何随 $d$ 增长？如果某些特征比其他特征更重要，或者许多特征同时激活，你的结论会如何改变？
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-packing-directions`

:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/410)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/1084)
:end_tab:

:begin_tab:`tensorflow`
[Discussions](https://d2l.discourse.group/t/1085)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/1085)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §33.1]{.kicker}

向量、夹角与投影<br>**点积 · 正交投影 · 柯西–施瓦茨 · 子空间与 QR · 高维余弦 · 超平面**
:::
:::

::: {.slide title="一个点积将 92% 的测试图像分类正确"}
[Motivation]{.kicker}

::: {.cols .vc}
::: {.col}
- **机器学习中的三种几何操作：**模型会*比较*表示（相似性）、*拟合*目标（最小二乘投影）、*分离*类别（超平面边界）。
- **$\mathbb{R}^{784}$ 中的具体检验：**每张 $28 \times 28$ 的 Fashion-MNIST 图像是 $784$ 维空间中的一个点，那里无法作图。
- **最简单的分类器：**对所有训练 T 恤和所有训练长裤分别求平均，然后把每张测试图像指派给更近的那个类均值——这条规则化归为一次点积，达到 **$92\%$ 测试准确率**。
:::

::: {.col .fig}
@!geometry-linear-algebraic-ops-hyperplanes-2
:::
:::
:::

::: {.slide title="向量作为点与作为位移"}
[Vector Geometry]{.kicker}

::: {.cols .vc}
::: {.col}
- **点的视角：**向量 $\mathbf{v} = (3, 2)$ 命名了相对原点 $\mathbf{0}$ 的固定坐标位置，把 $n$ 个样本的数据集变成 $\mathbb{R}^d$ 中 $n$ 个点的点云。
- **方向的视角：**同一向量表示一个可以从任何位置开始的位移（向右 $3$ 步、向上 $2$ 步）；所有长度相等的平行箭头都表示同一个向量。
- **点积引擎：**$\mathbb{R}^d$ 中的每个几何量都源自一个对称运算（$|\mathbf{u}| = \sqrt{\mathbf{u}\cdot\mathbf{u}}$）：
  $$\mathbf{u}^\top\mathbf{v} = \mathbf{u}\cdot\mathbf{v} = \sum_{i=1}^d u_i v_i$$
:::

::: {.col .fig}
![](../img/mdl-la-vectors.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="首尾相接的加法与相对位移"}
[Vector Geometry]{.kicker}

::: {.cols .vc}
::: {.col}
- **向量加法（$\mathbf{u} + \mathbf{v}$）：**在位移视角下，向量相加意味着先沿箭头 $\mathbf{u}$ 走，再从它的末端出发沿箭头 $\mathbf{v}$ 走。
- **向量减法（$\mathbf{u} - \mathbf{v}$）：**由于 $\mathbf{u} = \mathbf{v} + (\mathbf{u} - \mathbf{v})$，差 $\mathbf{u} - \mathbf{v}$ 正是把点 $\mathbf{v}$ 带到点 $\mathbf{u}$ 的那支位移箭头。
- **欧氏距离：**两个数据点 $\mathbf{u}, \mathbf{v} \in \mathbb{R}^d$ 之间的距离就是其差箭头的长度，$\|\mathbf{u} - \mathbf{v}\| = \sqrt{(\mathbf{u} - \mathbf{v})\cdot(\mathbf{u} - \mathbf{v})}$。
:::

::: {.col .fig}
![](../img/mdl-la-vector-add.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="向一条直线的投影：最近的倍数"}
[Orthogonal Projection]{.kicker}

::: {.cols .vc}
::: {.col}
- **一维拟合问题：**给定 $\mathbf{v} = (1, 3)$ 和方向 $\mathbf{w} = (2, 1)$，哪个标量倍数 $t\mathbf{w}$ 离 $\mathbf{v}$ 最近？
- **二次误差曲线：**展开平方误差得到 $t$ 的凸抛物线：
  $$q(t) = \|\mathbf{v} - t\mathbf{w}\|^2 = \|\mathbf{w}\|^2 t^2 - 2(\mathbf{v}\cdot\mathbf{w})t + \|\mathbf{v}\|^2$$
- **唯一最小值（$q'(t^\star) = 0$）：**令 $2\|\mathbf{w}\|^2 t - 2(\mathbf{v}\cdot\mathbf{w}) = 0$ 得 $t^\star = (\mathbf{v}\cdot\mathbf{w})/(\mathbf{w}\cdot\mathbf{w})$。对我们的向量对，$t^\star = 5/5 = 1$，影子为 $(2, 1)$，残差为 $\mathbf{r} = (-1, 2)$。
:::

::: {.col .fig}
![](../img/mdl-la-projection.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="任意维度中的正交性与勾股定理"}
[Orthogonal Projection]{.kicker}

::: {.cols .vc}
::: {.col}
- **正交投影公式：**$\mathbf{w} \neq \mathbf{0}$ 的倍数中离 $\mathbf{v}$ 最近的是 $\operatorname{proj}_{\mathbf{w}}\mathbf{v} = \frac{\mathbf{v}\cdot\mathbf{w}}{\mathbf{w}\cdot\mathbf{w}}\mathbf{w}$，残差 $\mathbf{r} = \mathbf{v} - \operatorname{proj}_{\mathbf{w}}\mathbf{v} \perp \mathbf{w}$。
- **勾股定理（$\mathbf{a}\cdot\mathbf{b} = 0$）：**交叉项消失，于是 $\|\mathbf{v}\|^2 = \|\operatorname{proj}_{\mathbf{w}}\mathbf{v}\|^2 + \|\mathbf{r}\|^2$（$10 = 5 + 5$）。
- **带符号影子长度：**把 $t^\star$ 乘以 $\|\mathbf{w}\|$ 得 $(\mathbf{v}\cdot\mathbf{w})/\|\mathbf{w}\|$。
:::

::: {.col .fig .big}
@fig:ch33-la-pythagoras-split
:::
:::
:::

::: {.slide title="从直角三角形到柯西–施瓦茨"}
[Angles in High Dimensions]{.kicker}

::: {.cols .vc}
::: {.col}
- **柯西–施瓦茨不等式：**对所有 $\mathbf{v}, \mathbf{w} \in \mathbb{R}^d$，$|\mathbf{v}\cdot\mathbf{w}| \le \|\mathbf{v}\|\,\|\mathbf{w}\|$，当且仅当 $\mathbf{v}$ 与 $\mathbf{w}$ 共线时取等号。
- **一行证明：**从勾股定理中丢掉 $\|\mathbf{r}\|^2 \ge 0$ 得 $\|\mathbf{v}\|^2 \ge \|\operatorname{proj}_{\mathbf{w}}\mathbf{v}\|^2 = (\mathbf{v}\cdot\mathbf{w})^2/\|\mathbf{w}\|^2$。
- **三角不等式：**用 $2\mathbf{v}\cdot\mathbf{w} \le 2\|\mathbf{v}\|\|\mathbf{w}\|$ 放缩即证 $\|\mathbf{v} + \mathbf{w}\| \le \|\mathbf{v}\| + \|\mathbf{w}\|$。
:::

::: {.col .fig .big}
@fig:ch33-la-cauchy-schwarz
:::
:::
:::

::: {.slide title="定义夹角并防范舍入误差"}
[Angles in High Dimensions]{.kicker}

::: {.cols .vc}
::: {.col}
- **高维夹角：**柯西–施瓦茨不等式使余弦比值保持在 $[-1, 1]$ 内，从而定义 $\theta = \arccos\!\left(\frac{\mathbf{v}\cdot\mathbf{w}}{\|\mathbf{v}\|\|\mathbf{w}\|}\right) \in [0, \pi]$。
- **浮点防护：**共线向量可能舍入成 $1 + 2.2\times 10^{-16}$；务必把比值套上 `np.clip(cos, -1, 1)`。

@geometry-linear-algebraic-ops-dot-products-and-angles
:::

::: {.col .narrow}
@fig:ch33-la-angle-clip
:::
:::
:::

::: {.slide title="张成、线性无关、基与维度"}
[Subspaces]{.kicker}

::: {.cols .vc}
::: {.col}
- **张成与子空间：**所有线性组合的集合 $\operatorname{span}(\mathbf{v}_1, \ldots, \mathbf{v}_k) = \{\sum_{i=1}^k a_i \mathbf{v}_i\}$ 对加法和缩放封闭，构成过原点 $\mathbf{0}$ 的*子空间*。
- **线性无关：**向量 $\mathbf{v}_1, \ldots, \mathbf{v}_k$ 无关，当且仅当没有任何向量是冗余的——使 $\sum_i a_i \mathbf{v}_i = \mathbf{0}$ 的唯一组合是 $a_1 = \cdots = a_k = 0$。
- **基与唯一坐标：**子空间 $S$ 的基是无关的张成集合；其向量个数即*维度* $\dim S$，且每个 $\mathbf{x} \in S$ 都有唯一坐标 $(a_1, \ldots, a_k)$。
:::

::: {.col .fig}
![](../img/mdl-la-span.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="拟合直线就是向平面投影"}
[Least Squares]{.kicker}

::: {.cols .vc}
::: {.col}
- **$\mathbb{R}^3$ 中的候选子空间：**在时刻 $\mathbf{t} = (0, 1, 2)$ 上为 $\mathbf{y} = (6, 0, 0)$ 拟合 $C + Dt$，就是在二维平面 $S = \operatorname{span}(\mathbf{1}, \mathbf{t})$ 中寻找最近的向量 $C\mathbf{1} + D\mathbf{t}$。
- **正交性方程：**残差 $\mathbf{r} = \mathbf{y} - C\mathbf{1} - D\mathbf{t}$ 必须垂直于整个平面 $S$，因而垂直于两个基向量（$\mathbf{1}\cdot\mathbf{r} = 6 - 3C - 3D = 0$ 且 $\mathbf{t}\cdot\mathbf{r} = -3C - 5D = 0$）：
  $$3C + 3D = 6 \implies C = 5, \; D = -3$$
- **解与误差分解：**最佳直线 $5 - 3t$ 给出预测向量 $(5, 2, -1)$ 和残差 $\mathbf{r} = (1, -2, 1)$，且 $\|\mathbf{y}\|^2 = 36 = 30 + 6$。
:::

::: {.col .fig}
![](../img/mdl-la-least-squares.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="子空间投影矩阵 P = QQᵀ"}
[Least Squares]{.kicker}

::: {.cols .vc}
::: {.col}
- **标准正交基矩阵 $\mathbf{Q} \in \mathbb{R}^{n \times k}$：**列 $\mathbf{q}_1, \ldots, \mathbf{q}_k$ 张成 $S$，且 $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}_k$。
- **唯一最近点：**$\mathbf{P} = \mathbf{Q}\mathbf{Q}^\top$ 向 $S$ 投影，$\mathbf{x} - \mathbf{P}\mathbf{x} \perp S$，最小化 $\|\mathbf{x} - \mathbf{s}\|^2 = \|\mathbf{x} - \mathbf{P}\mathbf{x}\|^2 + \|\mathbf{P}\mathbf{x} - \mathbf{s}\|^2$。
- **投影算子代数：**幂等（$\mathbf{P}^2 = \mathbf{P}$）且对称（$\mathbf{P}^\top = \mathbf{P}$）。
:::

::: {.col .fig .big}
@fig:ch33-la-projector-qqt
:::
:::
:::
