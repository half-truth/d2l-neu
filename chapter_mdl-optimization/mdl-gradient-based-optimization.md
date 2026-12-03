# 梯度下降与曲率
:label:`sec_mdl-gradient-based-optimization`

实践中，学习率通常由试错决定：选一个值，观察损失，训练发散就将其调低。因为每一步都沿损失梯度的反方向前进，梯度固定了方向，学习率只决定距离。距离选得差，训练要么疼痛地缓慢，要么不稳定。沿梯度的一步能信任多远，这个限制又迫使我们迭代多少次？

仅两个变量的函数就已暴露出困难。考虑椭圆形碗 $f(x, y) = \tfrac12(x^2 + 10\,y^2)$，它沿 $y$ 方向比沿 $x$ 方向陡十倍，从 $(2, 1)$ 开始，$f = 7$ 且 $\nabla f = (2, 10)$。沿反梯度方向步长为 $\eta$ 的一步会落到 $(2 - 2\eta,\, 1 - 10\eta)$。当 $\eta = 0.01$ 时，损失几乎没动，降至 $6.01$。当 $\eta = 0.1$ 时，损失陡降到 $1.62$。当 $\eta = 0.25$ 时，损失反而上升到 $12.4$。每一步都朝下山；只有步长变了。

元凶是曲率。沿陡峭 $y$ 轴足够短以安全的步长，沿平缓 $x$ 轴却缓慢爬行。即使是最好的固定学习率，也要花 69 次迭代才能将误差缩小 $10^6$ 倍（六位有效数字）。将曲率比拉到 1000——本章运行的例子 $\tfrac12(x_1^2 + 1000\,x_2^2)$——梯度下降需要 6908 步。加入动量后，步数降到 315。我们将在较缓的碗上逐步推导，其黑塞矩阵 $\mathrm{diag}(1, 10)$ 保证每个数字都易于核对，并给出更刚性运行例子对应的步数。

分析分为三个阶段。首先，形式化光滑度，将 :numref:`sec_mdl-multivariable_calculus` 中的局部线性逼近转化为有限步长的保证，得到下降引理 :eqref:`eq_mdl-opt-descent-lemma`。接着，在二次型上精确求解梯度下降，曲率比显现为条件数并决定最优步长 :eqref:`eq_mdl-opt-optimal-step`。最后，引入动量并推导其 $\sqrt\kappa$ 收敛定律 :eqref:`eq_mdl-opt-hb-rate`。本节中，我们的方法只尊重曲率而不建模曲率；直接建模曲率的方法（如牛顿法）出现在 :numref:`sec_mdl-curvature-methods`。我们还假设梯度精确，将小批量训练中的噪声梯度留给 :numref:`sec_mdl-stochastic-gradient-methods`。下面所有代码均为纯 NumPy，因此每次更新都可以直接对应其方程。

```{.python .input #gradient-based-optimization-imports}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #gradient-based-optimization-imports}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #gradient-based-optimization-imports}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #gradient-based-optimization-imports}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 下降方向与光滑度
:label:`subsec_mdl-gd-smoothness`

每个梯度步都要回答两个问题：往哪里走，走多远。第一个问题由一阶泰勒展开立即得出答案。第二个需要知道梯度自身变化有多快——这一假设将局部线性逼近转化为有限长度步长的保证。

### 最陡下降方向
:label:`subsec_mdl-descent-directions`

在开头的例子中，我们沿 $-\nabla f$ 前进，并未询问另一个方向是否更好。为看清负梯度为何是自然选择，将 $f : \mathbb{R}^d \to \mathbb{R}$ 一阶展开。长度为 $\eta > 0$ 的小步沿方向 $\mathbf{d}$ 前进，将函数值变更为

$$
f(\mathbf{x} + \eta\,\mathbf{d}) = f(\mathbf{x}) + \eta\, \nabla f(\mathbf{x})^\top \mathbf{d} + o(\eta).
$$

一阶近似下，变化量仅为 $\eta$ 乘以方向导数 $\nabla f(\mathbf{x})^\top \mathbf{d}$。当 $\nabla f(\mathbf{x})^\top \mathbf{d} < 0$ 时，我们称 $\mathbf{d}$ 为 $\mathbf{x}$ 处的**下降方向**。

**Proposition (下降方向，及最陡的下降方向).** *设 $f$ 在 $\mathbf{x}$ 处可微且 $\nabla f(\mathbf{x}) \neq \mathbf{0}$。*

1. *若 $\nabla f(\mathbf{x})^\top \mathbf{d} < 0$，则对每个足够小的 $\eta > 0$，都有 $f(\mathbf{x} + \eta\,\mathbf{d}) < f(\mathbf{x})$。*
2. *在所有单位向量中，方向导数由归一化负梯度唯一最小化：*

$$
\begin{aligned}
\min_{\|\mathbf{d}\| = 1} \nabla f(\mathbf{x})^\top \mathbf{d} &= -\|\nabla f(\mathbf{x})\|, \\
\textrm{仅在 }\mathbf{d} &= -\frac{\nabla f(\mathbf{x})}{\|\nabla f(\mathbf{x})\|}\textrm{ 时取得}
\end{aligned}
$$
:eqlabel:`eq_mdl-opt-steepest`

**Proof.** 对第一个结论，定义 $\varphi(\eta) = f(\mathbf{x} + \eta\,\mathbf{d})$。由链式法则，$\varphi'(0) = \nabla f(\mathbf{x})^\top \mathbf{d} < 0$，故差商 $(\varphi(\eta) - \varphi(0))/\eta$ 对所有足够小的 $\eta > 0$ 都严格为负；因此 $\varphi(\eta) < \varphi(0)$。对第二个结论，柯西-施瓦茨不等式给出每个单位向量 $\mathbf{d}$ 都有 $\nabla f(\mathbf{x})^\top \mathbf{d} \ge -\|\nabla f(\mathbf{x})\|\,\|\mathbf{d}\| = -\|\nabla f(\mathbf{x})\|$，当且仅当 $\mathbf{d}$ 是 $\nabla f(\mathbf{x})$ 的负数倍时取等号。唯一的单位向量为 $-\nabla f(\mathbf{x})/\|\nabla f(\mathbf{x})\|$，它达到了下界。$\blacksquare$

在开头的碗上，$(2, 1)$ 处的最陡单位方向为 $-(2, 10)/\sqrt{104} = (-0.196, -0.981)$，斜率为 $-\|\nabla f\| = -10.198$。坐标方向 $(-1, 0)$ 也朝下山，但斜率要温和得多，为 $-2$。实际上，下降方向填满了与 $-\nabla f$ 成锐角的整个开半空间；负梯度只是挑出了最陡的那个。由于此结果管辖的是斜率（无限短步长的极限），我们接下来检查这些斜率在小有限步 $\eta = 0.01$ 上如何可靠地预测实际减小量，跨越四个单位方向。

```{.python .input #gradient-based-optimization-steepest-direction}
def f(v):
    return 0.5 * (v[0]**2 + 10 * v[1]**2)

def grad(v):
    return np.array([v[0], 10 * v[1]])

x = np.array([2.0, 1.0])
g = grad(x)
steepest = -g / np.linalg.norm(g)
candidates = [('steepest -grad/|grad|', steepest),
              ('diagonal -(1,1)/sqrt(2)', -np.ones(2) / np.sqrt(2)),
              ('axis     (-1,0)', np.array([-1.0, 0.0])),
              ('uphill   +(1,1)/sqrt(2)', np.ones(2) / np.sqrt(2))]
eta = 0.01
for name, d in candidates:
    print(f'{name}:  slope = {g @ d:+8.4f},  '
          f'f(x + eta d) - f(x) = {f(x + eta * d) - f(x):+.6f}')
```

在 $\eta = 0.01$ 时，每个实际变化都与 $\eta$ 乘以方向斜率相差不到百分之一，因此一阶模型是短步的可靠向导。可微性承诺的不止于此：仅对足够小的步有减小量。什么算“足够小”，是我们接下来要探讨的问题。

### 光滑度与下降引理

**梯度下降**以固定的**步长**（或学习率）$\eta > 0$ 重复最陡下降步：

$$
\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\, \nabla f(\mathbf{x}_k).
$$
:eqlabel:`eq_mdl-opt-gd-step`

本节中，$k$ 索引迭代，我们缩写 $\mathbf{g}_k = \nabla f(\mathbf{x}_k)$。一阶泰勒展开证明了方向 $-\mathbf{g}_k$，但对能信任多远一无说明：一旦迭代移动得足够远，梯度发生显著变化，$\mathbf{g}_k$ 就不再描述 $f$。为保证有限步长，我们需要梯度变化率的上限。

**Definition ($L$-光滑度).** 可微函数 $f$ 是**$L$-光滑**的，若其梯度每单位距离变化最多为 $L$：

$$
\|\nabla f(\mathbf{x}) - \nabla f(\mathbf{y})\| \;\le\; L\, \|\mathbf{x} - \mathbf{y}\|
\qquad \textrm{对所有 } \mathbf{x}, \mathbf{y} 成立.
$$
:eqlabel:`eq_mdl-opt-smoothness`

当 $f$ 为二阶连续可微时，$L$-光滑度等价于要求其黑塞矩阵的每个特征值落在 $[-L, L]$ 中。有界特征值通过沿 $\mathbf{y}$ 到 $\mathbf{x}$ 的线段对黑塞矩阵积分蕴含 :eqref:`eq_mdl-opt-smoothness`，逆命题由取差商极限得出（练习 :exref:`ex_mdl-gradient-based-optimization-smoothness-constants`a）。简而言之，$L$ 在每个方向上限制了曲率。我们开头的碗具有常数黑塞矩阵 $\mathrm{diag}(1, 10)$，故 $L = 10$。相比之下，曲率无界增长的函数没有全局光滑常数：$\tfrac14 x^4$ 具有 $f''(x) = 3x^2$，故不存在有限的全局 $L$。我们将很快用回溯线搜索处理那种情况。

光滑度将局部切平面提升为全局上界——一个二次天花板：

$$
f(\mathbf{y}) \;\le\; f(\mathbf{x}) + \nabla f(\mathbf{x})^\top (\mathbf{y} - \mathbf{x}) + \tfrac{L}{2}\, \|\mathbf{y} - \mathbf{x}\|^2.
$$
:eqlabel:`eq_mdl-opt-quadratic-ceiling`

几何上，$f$ 的图像在 $\mathbf{x}$ 处的切平面之上的上升量，不超过 $\tfrac{L}{2}$ 乘以平方距离。在证明不等式前，代入梯度步 $\mathbf{y} = \mathbf{x} - \eta\,\mathbf{g}$，观察两项如何竞争。一阶线性减小量 $\eta\,\|\mathbf{g}\|^2$ 与 $\eta$ 成正比增长，而二次曲率惩罚 $\tfrac{L}{2}\eta^2\|\mathbf{g}\|^2$ 以 $\eta^2$ 增长。对小 $\eta$，线性减小占优；在 $\eta = 2/L$ 处，两项正好抵消。

**Proposition (下降引理).** *若 $f$ 是 $L$-光滑的，则梯度步 :eqref:`eq_mdl-opt-gd-step` 满足*

$$
f(\mathbf{x}_{k+1}) \;\le\; f(\mathbf{x}_k) - \eta \left(1 - \tfrac{L\eta}{2}\right) \|\mathbf{g}_k\|^2.
$$
:eqlabel:`eq_mdl-opt-descent-lemma`

*特别是，当 $0 < \eta < 2/L$ 且 $\mathbf{g}_k \neq \mathbf{0}$ 时，$f$ 严格下降。保证的减小量在 $\eta = 1/L$ 处最大，此时 $f(\mathbf{x}_{k+1}) \le f(\mathbf{x}_k) - \tfrac{1}{2L}\|\mathbf{g}_k\|^2$。*

**Proof.** 我们首先建立二次天花板 :eqref:`eq_mdl-opt-quadratic-ceiling`。将 $f$ 限制在 $\mathbf{x}$ 与 $\mathbf{y}$ 之间的线段上，定义 $\psi(t) = f(\mathbf{x} + t(\mathbf{y} - \mathbf{x}))$ 对 $t \in [0, 1]$，使得 $\psi'(t) = \nabla f(\mathbf{x} + t(\mathbf{y}-\mathbf{x}))^\top (\mathbf{y} - \mathbf{x})$。应用微积分基本定理、柯西-施瓦茨和利普希茨条件 :eqref:`eq_mdl-opt-smoothness` 得到

$$
\begin{aligned}
f(\mathbf{y}) - f(\mathbf{x}) &- \nabla f(\mathbf{x})^\top (\mathbf{y}-\mathbf{x}) \\
&= \int_0^1 \big(\nabla f(\mathbf{x} + t(\mathbf{y}-\mathbf{x})) - \nabla f(\mathbf{x})\big)^\top (\mathbf{y}-\mathbf{x})\, dt \\
&\le \int_0^1 L\,t\, \|\mathbf{y}-\mathbf{x}\|^2\, dt = \tfrac{L}{2}\|\mathbf{y}-\mathbf{x}\|^2.
\end{aligned}
$$

代入梯度步 $\mathbf{y} = \mathbf{x}_k - \eta\,\mathbf{g}_k$ 得到

$$
f(\mathbf{x}_{k+1}) \;\le\; f(\mathbf{x}_k) - \eta\,\|\mathbf{g}_k\|^2 + \tfrac{L}{2}\,\eta^2\, \|\mathbf{g}_k\|^2.
$$

因子 $\eta(1 - L\eta/2)$ 当且仅当 $0 < \eta < 2/L$ 时严格为正，并在 $\eta = 1/L$ 处取得最大值。$\blacksquare$

请注意，证明只比较 $\mathbf{x}_k$ 与 $\mathbf{x}_{k+1}$ 之间线段上的梯度，因此只要求 $\nabla f$ 在该线段上为 $L$-利普希茨。让我们在开头的碗上检验该引理，其中 $\|\mathbf{g}\|^2 = 104$ 且 $L = 10$。在 $\eta = 1/L = 0.1$ 处，界保证 $f \le 7 - 104/20 = 1.8$。在 $\eta = 0.01$ 处，界保证 $f \le 7 - 104 \cdot 0.01 \cdot 0.95 = 6.012$。在 $\eta = 0.25 > 2/L$ 处，因子 $1 - L\eta/2$ 为负，界高于起始值，不提供任何保证。这些界与三步实际到达的值相比有多紧？

```{.python .input #mdl-gradient-based-optimization-smoothness-and-the-descent-lemma}
x, L = np.array([2.0, 1.0]), 10.0
g = grad(x)
for eta in (0.01, 0.1, 0.25):
    bound = f(x) - eta * (1 - L * eta / 2) * (g @ g)
    print(f'eta = {eta:4.2f}:  bound {bound:7.4f},  actual {f(x - eta * g):7.4f}')
```

对两个稳定步，界异常紧：$6.0102$ 刚好低于 $6.012$，$1.62$ 清楚地低于 $1.8$。在 $\eta = 0.25$ 处，界 $13.5$ 远高于起始值 $f = 7$，该步确实过冲到 $12.375$。:numref:`fig_mdl-opt-descent-lemma-slice` 将两条曲线作为 $\eta$ 的函数绘制出来。沿搜索方向，$\mathbf{g}^\top\mathrm{diag}(1, 10)\,\mathbf{g} = 1004$，故真实目标是抛物线 $7 - 104\,\eta + 502\,\eta^2$，而二次天花板是 $7 - 104\,\eta + 520\,\eta^2$。两条抛物线如此贴近，因为该梯度几乎沿刚性轴，其方向曲率接近 $L$。

![在开头例子上展示下降引理。沿从 $(2,1)$ 出发的 $-\mathbf{g}$ 方向，真实目标是较低的抛物线，而二次天花板 $f-\eta\|\mathbf{g}\|^2+\tfrac{L}{2}\eta^2\|\mathbf{g}\|^2$ 是上方的抛物线，在 $\eta=0$ 处相切。在 $\eta=1/L=0.1$ 处最小化天花板，保证 $f\le 1.8$，而该步达到 $1.62$。在 $2/L=0.2$ 之后，天花板超过起始值，不再提供任何保证；在 $\eta=0.25$ 处，目标函数上升到 $12.4$。](../img/mdl-opt-descent-lemma-slice.svg)
:label:`fig_mdl-opt-descent-lemma-slice`

简而言之，步长 $\eta = 1/L$ 最小化二次天花板，且 $f$ 保证位于该天花板之下。:numref:`sec_mdl-single_variable_calculus` 在一元情形下发展了相同的几何论证。

### 无凸性下的驻点

出人意料的是，无需任何凸性假设，单靠下降引理就已对一次长期运行定下定量限制：梯度无法永远保持较大。

**Proposition (梯度下降找到近似驻点).** *设 $f$ 是 $L$-光滑且由 $f_{\mathrm{low}}$ 从下界限，并按 :eqref:`eq_mdl-opt-gd-step` 以 $\eta = 1/L$ 运行。则对每个 $K \ge 1$。*

$$
\min_{0 \le k < K} \|\nabla f(\mathbf{x}_k)\|^2 \;\le\; \frac{2L\,\big(f(\mathbf{x}_0) - f_{\mathrm{low}}\big)}{K}.
$$
:eqlabel:`eq_mdl-opt-stationarity-rate`

**Proof.** 在 $\eta = 1/L$ 处，下降引理变换为 $\|\mathbf{g}_k\|^2 \le 2L\,(f(\mathbf{x}_k) - f(\mathbf{x}_{k+1}))$。对 $k = 0, \ldots, K-1$ 求和，右边折叠求和为 $2L\,(f(\mathbf{x}_0) - f(\mathbf{x}_K)) \le 2L\,(f(\mathbf{x}_0) - f_{\mathrm{low}})$。由于 $K$ 个数的最小值不超过其平均值，除以 $K$ 得到界。$\blacksquare$

因此，在前 $K$ 次迭代中，至少有一次迭代的梯度模长平方为 $O(1/K)$，仅用 $f$ 的下界和光滑度常数即可。请记住，此结果假设存在全局 $L$；ReLU 网络不光滑，因此对它们来说该界是理想化模型而非正式保证。

不过，小梯度并不保证是极小值。考虑 $f(x, y) = \tfrac12 x^2 + \cos y$，其下界为 $-1$ 且为 $1$-光滑（其黑塞矩阵 $\mathrm{diag}(1, -\cos y)$ 的特征值落在 $[-1, 1]$ 中）。从 $(1, 0)$ 开始以 $\eta = 1$ 运行梯度下降，一步内将 $x$ 驱动至 $0$，且从不改变 $y$，因为 $\partial f/\partial y = -\sin y$ 在 $y = 0$ 处消失。算法在 $(0, 0)$ 处停止，$f = 1$——这是一个鞍点，$f$ 沿 $x$ 方向向上弯曲而沿 $y$ 方向向下弯曲，远离 $(0, \pi)$ 处的真实最小值 $-1$。该定理仍然成立，因为鞍点处梯度消失，但它无法告诉我们到达了哪种驻点。停滞本身是起点的意外。改从 $(1, y_0)$ 开始，取任意小的 $y_0 \neq 0$ 代替，则每步 $y \leftarrow y + \eta \sin y$ 将 $y$ 进一步推离 $0$，直到运行收敛于极小值。一般来说，梯度下降收敛于带有负曲率方向的鞍点的起点集合构成零测度集合 (:numref:`subsec_opt-intro-saddles`)，因此随机初始化可避免它，尽管迭代可能在附近徘徊很长时间。对凸目标，这个问题不会出现：每个驻点自动是全局极小值 (:numref:`sec_mdl-convexity`)。

### 回溯线搜索

使用 $\eta = 1/L$ 假设我们知道 $L$。实践中我们很少知道，即使存在全局 $L$，损失景观上的局部曲率也各不相同，使得单个全局常数过于保守。**线搜索**在运行时自适应步长。给定候选步长 $\eta$，仅当实际减小量至少达到一阶模型预测减小量的固定比例 $c \in (0, 1)$ 时才接受该步长——即**Armijo 条件**（或充分减小条件） :cite:`Armijo.1966`：

$$
f\big(\mathbf{x} - \eta\, \nabla f(\mathbf{x})\big) \;\le\; f(\mathbf{x}) - c\,\eta\, \|\nabla f(\mathbf{x})\|^2.
$$
:eqlabel:`eq_mdl-opt-armijo`

右边仅是一阶泰勒预测，其斜率由 $c$ 缩小。**回溯**从乐观的试探步长 $\eta_0$ 开始，反复将 $\eta$ 对半减直到 :eqref:`eq_mdl-opt-armijo` 满足。由下降引理，一旦 $1 - L\eta/2 \ge c$，即等价地 $\eta \le 2(1-c)/L$，测试保证通过。因此，循环总是在有限次对半后终止，并返回一个步长 $\eta \ge \min\big(\eta_0,\, (1-c)/L\big)$——在理论阈值范围内——而无需事先知道 $L$。

更好的是，该保证仅要求迭代实际访问区域上的 $L$。取四次函数 $f(x) = \tfrac14 x^4$，它没有全局 $L$，从 $x_0 = 3$ 开始取 $c = \tfrac12$。由于回溯从不增加 $f$，每次迭代都留在 $[-3, 3]$ 中，其中 $f''(x) = 3x^2 \le 27$。试探步长 $\eta \le 1/27$ 将 $x$ 送到 $x(1 - \eta x^2)$，其值介于 $\tfrac23 x$ 与 $x$ 之间，使得整条线段留在 $[-3, 3]$ 内，因此局部 $L = 27$ 就足够了。由于四次函数在远离原点处曲率陡峭，在零附近曲率消失，没有单个固定步长适合整个轨迹。让我们从 $x_0 = 3$ 比较两种策略：固定步长 $\eta = 0.3$（在原点附近完全安全）和从 $\eta_0 = 1$ 开始的回溯。

```{.python .input #gradient-based-optimization-backtracking}
quartic = lambda v: 0.25 * (v ** 4).sum()
quartic_grad = lambda v: v ** 3

x = np.array([3.0])
for _ in range(6):                            # fixed step, too large at x0
    x = x - 0.3 * quartic_grad(x)
print(f'fixed eta = 0.3 from x0 = 3:  |x_6| = {abs(x[0]):.2e}  (diverged)')

x, etas = np.array([3.0]), []
for _ in range(25):                           # backtracking line search
    g = quartic_grad(x)
    eta = 1.0
    while quartic(x - eta * g) > quartic(x) - 0.5 * eta * (g * g).sum():
        eta *= 0.5                            # Armijo fails: halve the step
    x = x - eta * g
    etas.append(eta)
print('accepted steps:', np.array(etas[:8]), '...')
print(f'backtracking from x0 = 3:  f(x_25) = {quartic(x):.2e}  (monotone descent)')
```

固定步长立即爆炸：仅经过六次迭代，$|x_6| \approx 6.5 \times 10^{103}$。由于更新 $x \mapsto x(1 - \eta x^2)$ 当且仅当 $\eta x^2 < 2$ 时收缩 $|x|$，固定步长从 $x_0 = 3$ 开始在 $\eta < 2/9 \approx 0.22$ 时收敛，在其上方发散。请注意这个稳定性阈值是 $2/9$，而非 $2/f''(x_0) = 2/27$；$2/f''(x_0)$ 规则属于二次型。向原点的一步体验的是 $0$ 到 $x$ 之间 $f''$ 的平均值（即 $x^2$），而非其峰值 $3x^2$。下降引理必须防护线段上的最坏情况曲率，因此只认证真实安全范围的三分之一。

相比之下，回溯在第一步接受 $0.031$。其前一次试探 $0.0625$ 失败 Armijo 测试，该测试在四次函数上当且仅当 $\eta x^2 \le 0.456$（在 $x_0 = 3$ 时大约 $\eta \le 0.05$）成立。随着迭代趋向原点，曲率变平，接受的步长自动增长（$0.0625, 0.125, 0.25, 0.5, 1.0$，每个都接近 $0.3/x^2$），因为线搜索在实时探测局部曲率。深度学习训练很少使用回溯，因为小批量损失太吵，无法可靠比较两个候选步长，且每次试探都需要额外的前向传递。相反，训练通常通过计划表预先指定步长 (:numref:`sec_scheduler`)。

### 放宽光滑度与梯度裁剪
:label:`subsec_mdl-relaxed-smoothness`

计划表无法在迭代进入高曲率区域时作出反应。训练对此采用的保障是梯度裁剪，四次函数展示了它为何有效。曲率 $f''(x) = 3x^2$ 无界，但它仅在梯度 $f'(x) = x^3$ 也较大时才大：对每个 $x$ 都有 $3x^2 \le 4 + |x|^3$。若其曲率以这种方式由梯度界定，则二次可微函数是**$(L_0, L_1)$-光滑**的 :cite:`Zhang.He.Sra.ea.2020`：

$$
\|\nabla^2 f(\mathbf{x})\| \;\le\; L_0 + L_1\, \|\nabla f(\mathbf{x})\|
\qquad \textrm{对所有 } \mathbf{x} 成立，
$$
:eqlabel:`eq_mdl-opt-relaxed-smoothness`

左侧范数为黑塞矩阵最大绝对特征值。设 $L_1 = 0$ 恢复 $L$-光滑度，而四次函数符合 $L_0 = 4$ 和 $L_1 = 1$。在此条件下，下降引理能认证的步长不再是常数 $1/L$。它的阶是 $1/(L_0 + L_1\|\mathbf{g}\|)$：梯度较小时为固定步长，梯度较大时则为固定距离 $\eta\,\|\mathbf{g}\|$，阶为 $1/L_1$。梯度裁剪将 $\mathbf{g}$ 替换为 $\min(1, c/\|\mathbf{g}\|)\,\mathbf{g}$（阈值为 $c$），无需额外成本即采取这种形式的步长。在四次函数中取 $c = 1$，之前发散的步长 $\eta = 0.3$ 现每步将 $x$ 移动 $0.3$ 直到 $|x| \le 1$，之后从那里收敛（练习 :exref:`ex_mdl-gradient-based-optimization-relaxed-smoothness`）。

## 二次型模型与条件数
:label:`subsec_mdl-quadratic-model`

开头，我们承诺解释为何一个碗花 69 步，另一个花 6908 步。两个目标均为二次型，在二次型上我们能以闭式求解梯度下降。令人惊讶的是，迭代次数归结为单一量：最大曲率与最小曲率之比。

### 病态狭谷

在写代数前，请看 :numref:`fig_mdl-opt-gd-bowl-vs-valley`，它对比了梯度下降在两个二次型上的表现。在圆形碗上，迭代几乎笔直地走向极小值。在细长狭谷中，谷壁陡峭而谷底平坦：任何接近谷壁所施加稳定性上限的步长都会跨过谷底，在谷壁之间反弹，而沿谷底仅缓慢前进。结果是经典的锯齿轨迹。（图示狭谷使用 $\mathrm{diag}(1, 20)$ 和 $\eta = 0.097$，略低于其稳定性上限 $0.1$，产生注脚中提到的收缩因子。）

![梯度下降在两个二次型 $f(\mathbf{x})=\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ 上的表现。左：在条件良好的碗上，迭代几乎笔直走向极小值。右：在病态狭谷中，接近稳定性上限的步长导致陡峭模式过冲并反弹（因子 $-0.94$），而慢轴每步仅收缩 $0.90$。](../img/mdl-opt-gd-bowl-vs-valley.svg)
:label:`fig_mdl-opt-gd-bowl-vs-valley`

二次型值得完整分析，因为每个光滑函数在严格极小值附近都像二次型。在具有正定黑塞矩阵 $\mathbf{A}$ 的极小值 $\mathbf{x}^\star$ 附近，二阶泰勒展开将 $f$ 逼近为 $f(\mathbf{x}^\star) + \tfrac12 (\mathbf{x}-\mathbf{x}^\star)^\top \mathbf{A}\, (\mathbf{x}-\mathbf{x}^\star)$。将极小值平移到原点并丢掉加法常数，得出我们的模型问题：

$$
\begin{aligned}
f(\mathbf{x}) &= \tfrac12\, \mathbf{x}^\top \mathbf{A}\, \mathbf{x}, \\
&\quad \mathbf{A} \textrm{ 对称正定，特征值 } 0 < \lambda_{\min} = \lambda_1 \le \cdots \le \lambda_d = \lambda_{\max}.
\end{aligned}
$$

其梯度为 $\mathbf{A}\mathbf{x}$，黑塞矩阵为 $\mathbf{A}$，故其光滑常数仅为 $L = \lambda_{\max}$。最大曲率与最小曲率之比

$$
\kappa = \frac{\lambda_{\max}}{\lambda_{\min}},
$$

称为问题的**条件数**。它对开头碗 $\mathrm{diag}(1, 10)$ 等于 10，对本章运行例子等于 $10^3$。由于 $\mathbf{A}$ 是对称正定，$\kappa$ 与 :numref:`subsec_mdl-condition-number` 中引入的奇异值比值 $\kappa(\mathbf{A})$ 一致。

### 每模式收缩与稳定性上限

:numref:`fig_mdl-opt-gd-bowl-vs-valley` 中的锯齿直接源于最陡方向施加的步长上限。为精确定位该上限并看到它在多大程度上拖慢平坦方向，让我们精确求解二次型上的梯度下降——始终从单变量开始。

取 $f(u) = \tfrac{\lambda}{2} u^2$ 且 $\lambda > 0$。一个梯度步将 $u_k$ 送至 $u_{k+1} = u_k - \eta\lambda u_k$，因此

$$
u_{k+1} = (1 - \eta\lambda)\, u_k, \qquad u_k = (1 - \eta\lambda)^k\, u_0 .
$$

每次迭代只是用相同的标量因子乘积误差。收敛当且仅当 $|1 - \eta\lambda| < 1$，即 $0 < \eta < 2/\lambda$。在甜点处 $\eta = 1/\lambda$，迭代在一步内落到 $0$。对 $1/\lambda < \eta < 2/\lambda$，因子为负，因此 $u_k$ 每步翻号并趋于零收缩。例如，$\lambda = 10$ 时，$\eta = 0.1$ 给出因子 $0$，$\eta = 0.19$ 给出 $-0.9$，$\eta = 0.21$ 给出 $-1.1$，发散。

$d$ 维二次型保持完全相同的结构。由于 $\nabla f(\mathbf{x}) = \mathbf{A}\mathbf{x}$，更新 :eqref:`eq_mdl-opt-gd-step` 变为

$$
\mathbf{x}_{k+1} = (\mathbf{I} - \eta \mathbf{A})\, \mathbf{x}_k .
$$

每步应用相同的线性算子，因此 $k$ 步后 $\mathbf{x}_k = (\mathbf{I} - \eta\mathbf{A})^k\mathbf{x}_0$。由于 $\mathbf{A}$ 对称，它接受一组正交归一特征向量（:numref:`sec_mdl-eigendecompositions`）。用该特征基表示 $\mathbf{x}_k$ 的坐标 $u_i^{(k)}$。矩阵 $\mathbf{I} - \eta\mathbf{A}$ 与 $\mathbf{A}$ 具有相同的特征向量，特征值为 $1 - \eta\lambda_i$，因此坐标完全解耦并独立演化：

$$
u_i^{(k+1)} = (1 - \eta \lambda_i)\, u_i^{(k)},
\qquad \textrm{hence} \qquad
u_i^{(k)} = (1 - \eta \lambda_i)^k\, u_i^{(0)}.
$$
:eqlabel:`eq_mdl-opt-per-mode`

因此，$d$ 维二次型上的梯度下降无非是 $d$ 个独立的一变量递归的副本——每个特征值一个模式。**模式**。立即从因子 $1 - \eta\lambda_i$ 得出两个结果：

* **收敛**要求每个模式下 $|1 - \eta \lambda_i| < 1$，归约为 $0 < \eta < 2/\lambda_{\max} = 2/L$。这个阈值即**稳定性上限**。在二次型上，下降引理保证的充分上界 $2/L$ 也是严格必要的。将 $\eta$ 推过此界，最刚性模式的因子将低于 $-1：该坐标的振荡幅度会增长，即使所有其他模式都干净地衰减。
* **速度**由最慢模式决定。误差范数按 $\rho(\eta)^k$ 衰减，其中 $\rho(\eta) = \max_i |1 - \eta\lambda_i|$ 是 $\mathbf{I} - \eta\mathbf{A}$ 的**光谱半径**——最大特征值模长。

在 $\mathbf{A} = \mathrm{diag}(1, 10)$ 上，稳定性上限为 $\eta = 0.2$。在下面的扫描前，预测哪个步长从 $(1, 1)$ 开始 60 步后误差最小：谨慎的 $0.02$，下降引理最爱的 $0.1 = 1/L$，还是更接近上限的某个值？

```{.python .input #gradient-based-optimization-eta-sweep}
A = np.diag([1.0, 10.0])                      # eigenvalues 1 and 10, so L = 10
x0 = np.array([1.0, 1.0])

def run_gd(A, x0, eta, steps):
    xs = [x0]
    for _ in range(steps):
        xs.append(xs[-1] - eta * (A @ xs[-1]))
    return np.array(xs)

print(' eta    |1-eta*1|  |1-eta*10|  spectral radius   |x_60|')
for eta in [0.02, 0.10, 2 / 11, 0.19, 0.20, 0.21]:
    f1, f10 = abs(1 - eta * 1.0), abs(1 - eta * 10.0)
    print(f'{eta:5.3f}    {f1:6.3f}     {f10:6.3f}        {max(f1, f10):6.3f}     '
          f'{np.linalg.norm(run_gd(A, x0, eta, 60)[-1]):9.1e}')
```

谨慎的 $\eta = 0.02$ 安全但迟缓（$\rho = 0.98$，60 步后误差为 $0.3$）。在 $\eta = 0.1$ 处，刚性模式在一步内消失，但慢模式仍将总体速率限制为 $\rho = 0.9$。有趣的是，$\eta = 0.19$ 正好共享同样的速率 $\rho = 0.9$，原因正好相反：此时刚性模式以因子 $-0.9$ 振荡。在两者之间，$\eta = 2/11 \approx 0.182$ 平衡两端，以两个数量级击败所有其他选择（$\rho = 0.818$，误差 $8.3 \times 10^{-6}$）。在上限 $\eta = 0.2$ 处，刚性模式的因子为 $-1$，在 $\pm 1$ 之间无限翻转，因此 $\|\mathbf{x}_{60}\| = 1.0$。再进一步到 $\eta = 0.21$，六十次迭代将误差膨胀到 $3 \times 10^{2}$。

### 最优步长

在稳定范围内，哪个固定步长 $\eta$ 收敛最快？扫描直接指向答案：平衡两个极端模式。对任何固定 $\eta$，映射 $\lambda \mapsto |1 - \eta\lambda|$ 描出顶点在 $\lambda = 1/\eta$ 的 V 形。在区间 $[\lambda_{\min}, \lambda_{\max}]$ 上，V 形函数在端点处取最大值，因此 $\rho(\eta) = \max\big(|1 - \eta\lambda_{\min}|,\, |1 - \eta\lambda_{\max}|\big)$。一旦 $\eta$ 超过 $1/\lambda_{\max}$，再增加它将帮助 $\lambda_{\min}$ 处的慢模式，但损害 $\lambda_{\max}$ 处的刚性模式。

**Proposition (二次型上的最优固定步长).** *对 $f(\mathbf{x}) = \tfrac12 \mathbf{x}^\top \mathbf{A} \mathbf{x}$，收敛因子 $\rho(\eta) = \max_i |1 - \eta\lambda_i|$ 在以下步长处最小化：*

$$
\eta^\star = \frac{2}{\lambda_{\min} + \lambda_{\max}},
\qquad
\rho(\eta^\star) = \frac{\kappa - 1}{\kappa + 1},
\qquad \kappa = \frac{\lambda_{\max}}{\lambda_{\min}}.
$$
:eqlabel:`eq_mdl-opt-optimal-step`

**Proof.** 对每个 $\eta$，都有 $\rho(\eta) \ge \max(1 - \eta\lambda_{\min},\, \eta\lambda_{\max} - 1)$，而两个数的最大值至少等于它们的任意凸组合。选择权重 $\lambda_{\max}/(\lambda_{\min}+\lambda_{\max})$ 和 $\lambda_{\min}/(\lambda_{\min}+\lambda_{\max})$ 使 $\eta$ 项干净地抵消：

$$
\rho(\eta) \;\ge\; \frac{\lambda_{\max}(1 - \eta\lambda_{\min}) + \lambda_{\min}(\eta\lambda_{\max} - 1)}{\lambda_{\min} + \lambda_{\max}}
= \frac{\lambda_{\max} - \lambda_{\min}}{\lambda_{\max} + \lambda_{\min}} = \frac{\kappa - 1}{\kappa + 1}.
$$

等号仅在两项相等时成立，$1 - \eta\lambda_{\min} = \eta\lambda_{\max} - 1$，解得 $\eta = \eta^\star$。在 $\eta^\star$ 处，两端都等于 $(\kappa - 1)/(\kappa + 1)$，V 形保持每个内部特征值低于该高度，因此界被取得。$\blacksquare$

:numref:`fig_mdl-opt-eta-tent` 在 $\mathrm{diag}(1, 10)$ 上说明了此证明：最优 V 是两端处于相同高度的那个。这里 $\eta^\star = 2/11$ 且 $\rho = 9/11 = 0.818$，因此获得六位数字需要 $\log 10^6/\log(11/9) \approx 69$ 步。在本章运行例子（$\kappa = 1000$）中，$\rho = 999/1001$，同样的六位数字需要 6908 步。

![每模式收缩因子 $|1-\eta\lambda|$ 形成一个顶点在 $\lambda = 1/\eta$ 处的 V 形，而收敛因子 $\rho(\eta)$ 是极端特征值 $\lambda_{\min} = 1$ 和 $\lambda_{\max} = 10$ 处取值的较大者。选择 $\eta = 0.1$ 立即消除刚性模式，但慢模式收缩为 $0.9$；最优步长 $\eta^\star = 2/(\lambda_{\min} + \lambda_{\max})$ 使两端相等，均为 $(\kappa-1)/(\kappa+1) = 9/11$。降低任何一端都会提高另一端。](../img/mdl-opt-eta-tent.svg)
:label:`fig_mdl-opt-eta-tent`

当 $\kappa = 1$（完美圆形碗）时，$\rho = 0$，单步落在极小值上。对大 $\kappa$，$(\kappa-1)/(\kappa+1) \approx 1 - 2/\kappa$，因此 $\log(1/\rho) \approx 2/\kappa$，将误差缩小因子 $\epsilon$ 约需 $\tfrac{\kappa}{2}\log\tfrac1\epsilon$ 次迭代：**梯度下降的迭代次数与条件数线性增长**。瓶颈一句话说明：稳定性迫使步长遵守最刚性模式，$\eta \lesssim 2/\lambda_{\max}$，留下最平缓模式每步仅推进 $\eta\,\lambda_{\min} \approx 2/\kappa$。

在 $\eta^\star$ 处，因子 $\rho$ 比渐近速率更强。在 $\mathrm{diag}(1, 10)$ 上，两个每模式因子为 $+9/11$ 和 $-9/11$（扫描中的 $\eta = 2/11$ 行）：慢模式单调收缩，刚性模式符号交替。由于两个坐标以相同幅度收缩，$\|\mathbf{x}_k\|$ 在每一步都按 $(\kappa-1)/(\kappa+1)$ 收缩，而不仅仅是平均收缩。

### 边缘稳定性
:label:`subsec_mdl-edge-of-stability`

稳定性上限暗示了神经网络的一个简单方案：计算**尖锐度**，即最大黑塞特征值 $\lambda_{\max}(\nabla^2 f)$，并设定 $\eta < 2/\lambda_{\max}$。实践中，训练神经网络并不配合，因为黑塞矩阵随轨迹演化。在全批量梯度下降下，尖锐度通常上升直到接近 $2/\eta$，然后在该阈值附近徘徊；同时，损失在许多单个步骤中向上跳跃的情况下仍随时间减少 :cite:`Cohen.Kaur.Li.ea.2021`。:numref:`subsec_gd-edge-of-stability` 在一个小 $\tanh$ 网络上运行此实验并详细检查它。这里我们问一个更狭窄的问题：二次型模型能解释这种行为的多少？

大约一半。在黑塞矩阵特征基中，顶端模式的乘数为 $1 - \eta\lambda_{\max}$，当且仅当 $\lambda_{\max} > 2/\eta$ 时下降到 $-1$。该坐标随后以增长幅度交替符号，解释了损失整体趋向下降但在单个步骤中出现尖峰的原因。然而，在固定二次型上，该增长会逃逸到无穷大。真正将尖锐度拉回的是二次型逼近之外的东西：二次型模型忽略的三阶泰勒项，将振荡转化为向低尖锐度区域的逐渐漂移 :cite:`Damian.Nichani.Lee.2023`。练习 :exref:`ex_mdl-gradient-based-optimization-edge-of-stability-momentum` 展示添加动量将稳定性阈值移至 $(2 + 2\beta)/\eta$。

### 从二次型到凸函数

超越二次型的，是与 $\kappa$ 的线性依赖。可微函数在每个切平面之上或之上时为凸函数，且如果它以二次间隔清除切平面，即对所有 $\mathbf{x}, \mathbf{y}$ 满足 $f(\mathbf{y}) \ge f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x}) + \tfrac{\mu}{2}\|\mathbf{y} - \mathbf{x}\|^2$，则为 $\mu$-强凸；:numref:`sec_mdl-convexity` 发展了两种概念。若 $f$ 为 $L$-光滑且 $\mu$-强凸，则在每个点上，它被两个曲率为 $\mu$ 和 $L$ 的二次型夹在中间。比值 $\kappa = L/\mu$ 替代 $\lambda_{\max}/\lambda_{\min}$，梯度下降以 $\eta = 1/L$ 满足

$$
f(\mathbf{x}_k)-f^\star \le \Big(1-\frac{1}{\kappa}\Big)^k\big(f(\mathbf{x}_0)-f^\star\big),
$$
:eqlabel:`eq_mdl-opt-gd-rate-strongly-convex`

这再次需要 $O(\kappa\log\tfrac1\epsilon)$ 次迭代。若 $f$ 光滑且凸但不强凸，梯度下降仍收敛到全局最优，但速率较慢的次线性 $O(1/k)$；完全放弃凸性，则只剩下稳定性边界 :eqref:`eq_mdl-opt-stationarity-rate`。证明依赖凸性并在 :numref:`subsec_mdl-convergence-rates` 中发展，该节还将这些一般界与二次型上达到的更锐利速率进行对比。

## 动量与加速
:label:`subsec_mdl-momentum-acceleration`

梯度下降需要 $O(\kappa)$ 次迭代，因为单个步长必须同时容纳最刚性和最平缓的模式。动量保持相同的单次梯度评估每步，却改变更新规则，使两种模式可以以相同速率收缩。

### 重球动量

狭谷的几何立即暗示了要改变什么。沿陡峭谷壁，连续梯度指向相反方向（:numref:`fig_mdl-opt-gd-bowl-vs-valley` 中的锯齿），因此对最近梯度求平均可以消除振荡。沿平坦谷底，连续梯度虽小但始终一致，累积它们可以积累速度。一种简单机制同时完成两者：给迭代一个带记忆的速度。**重球动量** :cite:`Polyak.1964` 将普通梯度步替换为

$$
\mathbf{v}_{k+1} = \beta\, \mathbf{v}_k - \eta\, \nabla f(\mathbf{x}_k),
\qquad
\mathbf{x}_{k+1} = \mathbf{x}_k + \mathbf{v}_{k+1},
$$
:eqlabel:`eq_mdl-opt-heavy-ball`

其中 $\beta \in [0, 1)$ 是动量参数。速度 $\mathbf{v}_k$ 是过去梯度的指数衰减求和。由于 $\mathbf{v}_k = \mathbf{x}_k - \mathbf{x}_{k-1}$，消除 $\mathbf{v}$ 给出等价的两步形式

$$
\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\, \nabla f(\mathbf{x}_k) + \beta\,(\mathbf{x}_k - \mathbf{x}_{k-1}).
$$

每次更新执行梯度步并加上前一次位移的 $\beta$ 倍；设 $\beta = 0$ 恢复普通梯度下降。

在二次型上，模式再次解耦。在单模式中，梯度为 $\lambda u_k$，两步更新为 $u_{k+1} = (1 + \beta - \eta\lambda)\, u_k - \beta\, u_{k-1}$，因此每个迭代依赖于其两个前驱。这种二阶递归是受阻谐振振荡器的离散对应物——一个带摩擦 $1 - \beta$ 在碗中滚动的重球——其中 $\beta$ 控制阻尼。

:numref:`fig_mdl-opt-momentum-damping` 在 $\mathrm{diag}(1, 10)$ 上展示了三种生成的制度，全部使用梯度下降的最优步长 $\eta = 2/11$。动量太少时，路径与普通梯度下降一样锯齿。动量恰到好处时，单次过冲后平稳安定。动量太多时，球携带过量惯性并在极小值周围螺旋。接下来，我们将为所有三种制度附上精确收敛速率——并发现达到最快可能速率也需要较大步长。

![重球在 $\kappa=10$ 山谷 $\tfrac12(x^2+10y^2)$ 上，三次运行均使用梯度下降步长 $\eta=2/11$。动量太少时锯齿如梯度下降（刚性模式系数 $1+\beta-\eta\lambda_{\max}$ 为负，给出负实根）；对这个步长，临界阻尼 $\beta$ 最快；动量太多时，球带有过多惯性并在极小值周围螺旋。达到最优 $\sqrt\kappa$ 速率 $0.52$ 需要 :eqref:`eq_mdl-opt-hb-tuning` 的较大步长 $\eta_{\mathrm{HB}}$，在该步长下 $\beta=0.05$ 将发散。](../img/mdl-opt-momentum-damping.svg)
:label:`fig_mdl-opt-momentum-damping`

### $\sqrt{\kappa}$ 定律

我们现在表明，通过合适的 $(\eta, \beta)$ 对，每个模式都以相同速率 $(\sqrt\kappa - 1)/(\sqrt\kappa + 1)$ 收缩。对 $\kappa = 10$，最优对为 $\beta^\star \approx 0.27$ 与 $\eta_{\mathrm{HB}} \approx 0.23$，将收缩因子从梯度下降的 $0.82$ 降至 $0.52$——在 27 步而非 69 步内达到六位数字。令人惊讶的是，整个结果完全来自关于单模式的一个代数事实。

**Proposition (重球使每个模式以 $\sqrt\beta$ 收缩).** *设 $0 < \beta < 1$。在 $f(u) = \tfrac{\lambda}{2}u^2$ 上，重球迭代服从 $u_{k+1} = (1 + \beta - \eta\lambda)u_k - \beta u_{k-1}$。每当 $(1 - \sqrt\beta)^2 \le \eta\lambda \le (1 + \sqrt\beta)^2$，特征多项式的两个根模均为 $\sqrt\beta$，且 $|u_k| \le C\,k\,\beta^{k/2}$ 对 $k \ge 1$ 成立，其中 $C$ 取决于 $u_0$、$u_1$ 和 $\eta\lambda$。线性因子 $k$ 仅在两个端点处需要，根在端点处为重根。*

**Proof.** 将试探解 $u_k = z^k$ 代入递归并除以 $z^{k-1}$ 得到特征方程

$$
z^2 - (1 + \beta - \eta\lambda)\, z + \beta = 0.
$$
:eqlabel:`eq_mdl-opt-hb-char-poly`

两根乘积为 $\beta$。当判别式 $(1 + \beta - \eta\lambda)^2 - 4\beta$ 为负时，它们形成共轭复根对，即 $|1 + \beta - \eta\lambda| < 2\sqrt\beta$，这重排为 $(1 - \sqrt\beta)^2 < \eta\lambda < (1 + \sqrt\beta)^2$。由于共轭复数 $z, \bar z$ 满足 $|z|^2 = z\bar z = \beta$，两根的模无论 $\lambda$ 如何都是 $\sqrt\beta$，而一般解 $u_k = a z^k + b \bar z^k$ 满足 $|u_k| \le (|a| + |b|)\beta^{k/2}$。在两个端点处，判别式消失，我们得到重实根 $(1 + \beta - \eta\lambda)/2 = \pm\sqrt\beta$。重根 $z$ 产生一般解 $u_k = (a + bk)z^k$，这解释了额外因子 $k$。$\blacksquare$

**Corollary (调优)。** 将两个极端模式置于复根区间的端点：$\eta\lambda_{\min} = (1 - \sqrt\beta)^2$ 和 $\eta\lambda_{\max} = (1 + \sqrt\beta)^2$。每个中间特征值都落在区间内，因此每个模式的根模均为 $\sqrt\beta$。开平方得 $\sqrt{\eta\lambda_{\max}} - \sqrt{\eta\lambda_{\min}} = 2\sqrt\beta$ 和 $\sqrt{\eta\lambda_{\max}} + \sqrt{\eta\lambda_{\min}} = 2$。用第二个方程求解 $\eta$ 并将第一个除以第二个，得到 $\sqrt\beta = (\sqrt\kappa - 1)/(\sqrt\kappa + 1)$。带调优

$$
\eta_{\mathrm{HB}} = \left(\frac{2}{\sqrt{\lambda_{\max}} + \sqrt{\lambda_{\min}}}\right)^{\!2},
\qquad
\beta^\star = \left(\frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1}\right)^{\!2},
$$
:eqlabel:`eq_mdl-opt-hb-tuning`

重球以速率

$$
\rho_{\mathrm{HB}} = \sqrt{\beta^\star} = \frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1}
\;\approx\; 1 - \frac{2}{\sqrt{\kappa}}.
$$
:eqlabel:`eq_mdl-opt-hb-rate`

收缩每个模式。与 :eqref:`eq_mdl-opt-optimal-step` 比较：动量将 $\kappa$ 替换为 $\sqrt\kappa$，将迭代复杂度从 $O(\kappa \log \tfrac1\epsilon)$ 削减为 $O(\sqrt{\kappa} \log \tfrac1\epsilon)$ :cite:`Polyak.1964`。在有限 $k$ 处，两个极端模式的重根增加了适度的对数开销：误差按 $k\rho^k$ 缩放，因此在 $\log(1/\rho) \approx 2/\sqrt\kappa$ 时，达到精度 $\epsilon$ 需求解 $k \approx \tfrac{\sqrt\kappa}{2}\big(\log\tfrac1\epsilon + \log k\big)$——渐近定律加上 $\sqrt\kappa\log\kappa$ 阶的修正。

:numref:`fig_mdl-opt-hb-eigenvalues` 对 $\kappa = 10$ 使该证明可视化。左边，在复根区间整个范围内，主根模保持恒定为 $\sqrt\beta$。右边，在复平面上，每个模式的根对都位于半径为 $\sqrt{\beta^\star} = 0.52$ 的圆上，而梯度下降的实乘数则伸展到实轴上的 $\pm 0.82$。通过允许根移离实轴，动量让刚性和平缓模式共享单个小模，而非强迫平缓模式以 $1 - 2/\kappa$ 爬行。

该命题也解释了 :numref:`fig_mdl-opt-momentum-damping` 中三条轨迹的精确速率，在其中 $\eta = 2/11$ 将两个模式置于 $\eta\lambda = 0.18$ 和 $1.82$。在 $\beta = 0.85$ 时，两个模式都严格位于区间内：收缩率为 $\sqrt{0.85} = 0.92$，复根产生螺旋过冲。区间仍能捕捉慢模式的最小 $\beta$ 为 $\beta = (1 - \sqrt{2/11})^2 \approx 0.33$，是该步长下的最快选择，达到速率 $0.57$。在 $\beta = 0.05$ 时，区间 $[0.60, 1.50]$ 未能覆盖任何模式：慢模式获得实根 $0.81$，而刚性模式获得负实根，每步翻号——这是连续时间物理振荡器永远无法产生的交替。

![在 :eqref:`eq_mdl-opt-hb-tuning` 的调优下，重球在 $\kappa=10$ 例子上的表现。(a) 对固定 $\beta$，只要根为复数，较大根的模就在 $\sqrt\beta$ 处平坦；最优调优将两个极端模式置于该区间的两端。(b) 在复平面上，每个模式的根对（按其特征值 $\lambda$ 标记）都位于半径为 $\sqrt{\beta^\star}=0.52$ 的圆上，而梯度下降的因子则分布在实轴上的 $[-0.82,0.82]$。极端模式是重根，产生误差中的因子 $k$。](../img/mdl-opt-hb-eigenvalues.svg)
:label:`fig_mdl-opt-hb-eigenvalues`

请注意，此 $\sqrt\kappa$ 定理严格成立于二次型。:citet:`Lessard.Recht.Packard.2016` 构造了一个一维、光滑、强凸函数，重球带调优 :eqref:`eq_mdl-opt-hb-tuning` 在某些初始化下无法收敛，将迭代困在稳定极限循环中（练习 :exref:`ex_mdl-gradient-based-optimization-heavy-ball-limit-cycle`）。因此，深度学习中重球动量的广泛使用 :cite:`Sutskever.Martens.Dahl.ea.2013` 依赖于局部二次型图景和经验成功，而非全局收敛定理。

### Nesterov 的展望一步

微小修改可恢复全局保证：不在当前位置 $\mathbf{x}_k$ 评估梯度，而是在即将由动量携带过去的展望点 $\mathbf{x}_k + \beta\,\mathbf{v}_k$ 处评估。**Nesterov 加速梯度** :cite:`Nesterov.1983` 通过

$$
\mathbf{v}_{k+1} = \beta\, \mathbf{v}_k - \eta\, \nabla f(\mathbf{x}_k + \beta\, \mathbf{v}_k),
\qquad
\mathbf{x}_{k+1} = \mathbf{x}_k + \mathbf{v}_{k+1}.
$$
:eqlabel:`eq_mdl-opt-nesterov`

评估点的这种转变是与重球唯一的区别。直觉上，如果动量即将将迭代带过极小值，展望点处的梯度已经指向上坡，并在过冲发生前施加刹车。

**Proposition (二次型上的 Nesterov).** *设 $\kappa = L/\mu$。以 $\eta = 1/L$ 和 $\beta = (\sqrt\kappa - 1)/(\sqrt\kappa + 1)$，每个特征值在 $[\mu, L]$ 中的二次型模式都有模不超过 $1 - 1/\sqrt\kappa$ 的特征根，慢模式 $\lambda = \mu$ 处有一重根。因此，误差受 $C\,k\,(1 - 1/\sqrt\kappa)^k$ 界定。*

**Proof.** 在单模式下，特征值为 $\lambda$，写 $a = 1 - \eta\lambda \in [0, 1 - 1/\kappa]$。速度更新变为 $v_{k+1} = a\beta v_k - \eta\lambda u_k$，给出 $u_{k+1} = a u_k + a\beta v_k$。代入 $v_k = u_k - u_{k-1}$ 得到递归 $u_{k+1} = (1 + \beta)a\,u_k - \beta a\,u_{k-1}$，其特征多项式 $z^2 - (1 + \beta)a\,z + \beta a$ 的判别式为 $a\,[(1 + \beta)^2 a - 4\beta]$。对我们的 $\beta$ 选择，$(1 + \beta)^2 = 4\kappa/(\sqrt\kappa + 1)^2$。在慢模式下，$a = (\kappa - 1)/\kappa$，括号计算为 $4(\kappa - 1)/(\sqrt\kappa + 1)^2 - 4\beta = 4\beta - 4\beta = 0$，给出双重根 $(1 + \beta)a/2 = (\sqrt\kappa - 1)/\sqrt\kappa = 1 - 1/\sqrt\kappa$。每个更刚性模式具有更小的 $a$，使括号严格为负并产生复根（或当 $a = 0$ 时为 0 的根），模为 $\sqrt{\beta a} < \sqrt{\beta(1 - 1/\kappa)} = 1 - 1/\sqrt\kappa$。$\blacksquare$

在二次型上，Nesterov 的收缩因子对 $\kappa = 10$ 为 $0.684$，对 $\kappa = 100$ 为 $0.900$，对 $\kappa = 1000$ 为 $0.968$——略慢于重球的 $0.519$、$0.818$ 和 $0.939$，却保持相同的 $\sqrt\kappa$ 缩放。关键的是，与重球不同，Nesterov 的方法在二次型之外仍保持其保证，这里无证明陈述 :cite:`Nesterov.2018`。在每个 $\mu$-强凸、$L$-光滑函数上，Nesterov 更新带相同常数 $\beta$ 满足 $f(\mathbf{x}_k) - f^\star \le C\,(1 - 1/\sqrt\kappa)^k$。（注意单位：此边界函数间隙 $f - f^\star$，其规模与距离平方成正比，故其指数是二次型命题中指数的一半。）在没有强凸性的光滑凸函数上，调度 $\beta_k \to 1$ 达到 $f(\mathbf{x}_k) - f^\star = O(1/k^2)$，改进于梯度下降的 $O(1/k)$。此外，一般来说无法击败此速度：任何仅由过去梯度构建迭代的方法，在维度相对于迭代次数较大的最坏情况下，都无法超过 $O(1/k^2)$ 或 $\sqrt\kappa$ 依赖 :cite:`Nemirovski.Yudin.1983`。练习 :exref:`ex_mdl-gradient-based-optimization-first-order-lower-bound` 构造了证明这一极限的最坏情况函数。

让我们验证本节开头引用的迭代次数。在 $\mathrm{diag}(1, \kappa)$ 上从 $(1, 1)$ 开始，获得六位数字应花费梯度下降约 $\tfrac{\kappa}{2}\log 10^6 \approx 6.9\,\kappa$ 步，而重球花费略多于 $6.9\sqrt\kappa$ 步。

```{.python .input #gradient-based-optimization-momentum}
def iterations(lam, eta, beta=0.0, lookahead=False, tol=1e-6):
    """Steps until |x_k| <= tol |x_0| on f(x) = sum_i lam_i x_i^2 / 2."""
    x, v = np.array([1.0, 1.0]), np.zeros(2)
    n0 = np.linalg.norm(x)
    for k in range(1, 10**6):
        g = lam * (x + beta * v) if lookahead else lam * x
        v = beta * v - eta * g
        x = x + v
        if np.linalg.norm(x) <= tol * n0:
            return k

print('kappa      GD   heavy ball   Nesterov     GD/kappa   HB/sqrt(kappa)')
for kappa in [10.0, 100.0, 1000.0]:
    lam, sk = np.array([1.0, kappa]), np.sqrt(kappa)
    gd = iterations(lam, 2 / (1 + kappa))
    hb = iterations(lam, (2 / (1 + sk))**2, ((sk - 1) / (sk + 1))**2)
    na = iterations(lam, 1 / kappa, (sk - 1) / (sk + 1), lookahead=True)
    print(f'{kappa:5.0f} {gd:7d} {hb:9d} {na:10d}      '
          f'{gd / kappa:7.1f}     {hb / sk:7.1f}')
```

表格证实了每项预测。梯度下降的步数除以 $\kappa$ 保持在 6.9，在 $\kappa = 1000$ 时达到 6908 次迭代，而重球仅需 315 次。注意，重球的比值 $k/\sqrt\kappa$ 平缓上升（8.5、9.3、10.0），因为每个极端模式都有重根：其 $2\times 2$ 迭代矩阵形成一个约当块，即只有一个特征向量的重复特征值 (:numref:`subsec_mdl-jordan`)，其 $k$ 次幂带来因子 $k$。改进预测 $k \approx \tfrac{\sqrt\kappa}{2}(\log 10^6 + \log k)$ 吻合良好（8.6、9.2、9.8），在 $\kappa = 10^4$ 时，重球需 1056 步，比值为 10.6（练习 :exref:`ex_mdl-gradient-based-optimization-write-heavy-ball-eqref`）。Nesterov 在 $\kappa = 1000$ 时用 508 次迭代，正好位于两者之间，正如其收缩因子 0.968 与重球的 0.939 预测的那样。由于三种方法每步仅评估一次梯度，动量的加速不需要额外梯度计算。然而 $\sqrt\kappa$ 也是仅由梯度所能达到的极限：按一阶下界，仅由过去梯度构建的方法在高维下无法击败它。完全消除对 $\kappa$ 的依赖需要真正建模曲率的步长 (:numref:`sec_mdl-curvature-methods`)。

## 总结

光滑度限制了梯度步可以信任多远：在 $L$-光滑目标上，下降在 $\eta = 2/L$ 以内得到保证。在二次型上，最佳固定步长以每步 $(\kappa - 1)/(\kappa + 1)$ 收缩误差，迫使步数随条件数 $\kappa$ 线性增长，因为稳定性由最刚性模式管辖，而进展由最平缓模式管辖。动量将每个模式等效化为共享收缩率 $\sqrt\beta$，其调优因子 $(\sqrt\kappa - 1)/(\sqrt\kappa + 1)$ 将迭代次数从 $O(\kappa)$ 降至 $O(\sqrt\kappa)$，且不增加梯度计算成本。在神经网络中，尖锐度上升到所选步长的稳定性上限 $2/\eta$，二次型模型仅部分解释了这一现象。三个问题仍然悬而未决：当优化器直接建模曲率时能实现什么（:numref:`sec_mdl-curvature-methods`），何时驻点保证是全局最小值（:numref:`sec_mdl-convexity`），以及当梯度有噪声时会如何变化（:numref:`sec_mdl-stochastic-gradient-methods`）。

## 练习

1. **预条件下降方向。** :numref:`subsec_mdl-descent-directions` 的命题用欧氏范数衡量方向长度。选择不同的范数会产生不同的最陡下降方向。

    1. 证明 $\mathbf{d} = -\mathbf{P}^{-1}\nabla f(\mathbf{x})$ 对每个正定矩阵 $\mathbf{P}$ 都是下降方向。

    1. 以 $\|\mathbf{d}\|_{\mathbf{P}} = \sqrt{\mathbf{d}^\top \mathbf{P}\, \mathbf{d}}$ 衡量长度。证明在 $\|\mathbf{d}\|_{\mathbf{P}} = 1$ 上，$\nabla f(\mathbf{x})^\top \mathbf{d}$ 的最小化器与 $-\mathbf{P}^{-1}\nabla f(\mathbf{x})$ 成正比，并找出恢复牛顿方向 $-\big(\nabla^2 f(\mathbf{x})\big)^{-1}\nabla f(\mathbf{x})$ 的 $\mathbf{P}$，即 :numref:`sec_mdl-curvature-methods` 的主题。变量变换 $\mathbf{u} = \mathbf{P}^{1/2}\mathbf{d}$ 将问题归约为欧氏情形。
    :exlabel:`ex_mdl-gradient-based-optimization-show-that-is-de`

1. [code] **光滑度常数。** :eqref:`eq_mdl-opt-smoothness` 的光滑度常数 $L$ 界定了 $f$ 的曲率，对于逻辑损失可直接由数据计算。

    1. 设 $f$ 二阶连续可微且 $L$-光滑。证明对所有 $\mathbf{x}$ 和 $\mathbf{v}$，$\|\nabla^2 f(\mathbf{x})\,\mathbf{v}\| \le L\,\|\mathbf{v}\|$，并得出每个黑塞特征值落在 $[-L, L]$ 中。这建立了在 :eqref:`eq_mdl-opt-smoothness` 之后陈述的等价性的逆方向。

    1. 考虑

       $$
       f(\mathbf{w}) = \frac1n \sum_{i=1}^n \log\big(1 + \exp(-y_i\, \mathbf{x}_i^\top \mathbf{w})\big) + \frac{\nu}{2}\|\mathbf{w}\|^2
       $$

       带标签 $y_i = \pm 1$ 和 $\nu = 0.1$——即 :numref:`subsec_mdl-why-not-newton` 数据单元中将使用的 `loss` 函数，其中 $\mathbf{x}_i^\top$ 是 $\mathbf{X} \in \mathbb{R}^{n \times d}$ 的第 $i$ 行（$n = 200$，$d = 5$，具有独立标准高斯项）。证明 $L = \lambda_{\max}(\mathbf{X}^\top \mathbf{X})/(4n) + \nu$ 是有效光滑常数，且黑塞矩阵在 $\mathbf{w} = \mathbf{0}$ 处达到此界。

    1. 对于 $200 \times 5$ 标准高斯矩阵 $\mathbf{X}$ 和标签 $y_i \in \{\pm 1\}$，按 $P(y_i = 1) = 1/(1 + \exp(-\mathbf{x}_i^\top \mathbf{w}_{\mathrm{true}}))$ 绘制，其中 $\mathbf{w}_{\mathrm{true}} = (1, -2, 1.5, 0, 2)$。该 $L$ 对每次绘制都接近 0.4；用 $\lambda_{\max}(\mathbf{X}^\top\mathbf{X})/n \approx (1 + \sqrt{d/n})^2$ 对标准高斯项解释原因。从 $\mathbf{w} = \mathbf{0}$ 计算 $\eta = 0.5$（参考步长）和 $\eta = 1/L$ 各需多少步才能达到 $\|\nabla f(\mathbf{w})\| \le 10^{-10}$。哪个更快，$\eta = 0.5$ 是否低于 $2/L$？
   :exlabel:`ex_mdl-gradient-based-optimization-smoothness-constants`

1. [code] **四次函数上的裁剪。** 取 $f(x) = \tfrac14 x^4$ 和裁剪更新 $x \leftarrow x - \eta \min(1, c/|g|)\, g$，其中 $g = x^3$。

    1. 证明对所有 $x$ 都有 $3x^2 \le 4 + |x|^3$，在 $|x| = 2$ 时取等号，因此 $f$ 以 $L_0 = 4$ 和 $L_1 = 1$ 满足 :eqref:`eq_mdl-opt-relaxed-smoothness`。同时证明无 $L_0$ 在 $L_1 = 0$ 时有效。

    1. 从 $x_0 = 3$ 用 $\eta = 0.3$ 和 $c = 1$ 运行裁剪更新，这是未裁剪迭代在六步内达到 $6.5 \times 10^{103}$ 的步长。有多少步被裁剪，每步移动 $x$ 多少？

    1. 证明只要 $\eta\, c^{2/3} < 2$，裁剪更新从任何起点 $x_0 \neq 0$ 每步都减小 $|x|$。分别处理裁剪情形 $|x| > c^{1/3}$ 和未裁剪情形。为何没有裁剪的固定步长不具备此性质？
   :exlabel:`ex_mdl-gradient-based-optimization-relaxed-smoothness`

1. **其他范数下的最陡下降。** ● 问题 :exref:`ex_mdl-gradient-based-optimization-show-that-is-de`b 用由内积诱导的范数 $\|\cdot\|_{\mathbf{P}}$ 衡量长度。不源自内积的范数会产生非常不同的最陡方向。

    1. 在 $\|\mathbf{d}\|_\infty = 1$ 和 $\|\mathbf{d}\|_1 = 1$ 上找出 $\nabla f(\mathbf{x})^\top \mathbf{d}$ 的最小化器及其最小斜率，并说明每个最小化器何时唯一。

    1. 设参数为矩阵，其梯度 $\mathbf{G}$ 有缩减 SVD $\mathbf{G} = \mathbf{U}\, \mathrm{diag}(\sigma_i)\, \mathbf{V}^\top$，令 $\mathbf{D}$ 的方向斜率为 $\operatorname{tr}(\mathbf{G}^\top \mathbf{D})$，并以谱范数 $\|\mathbf{D}\|_2$ 衡量长度。证明在 $\|\mathbf{D}\|_2 \le 1$ 上的最小斜率为 $-\sum_i \sigma_i$，在 $\mathbf{D} = -\mathbf{U} \mathbf{V}^\top$ 处取得——Muon 应用于其动量矩阵的极化因子（:numref:`sec_muon`）。将 $\operatorname{tr}(\mathbf{G}^\top \mathbf{D}) = \sum_i \sigma_i\, \mathbf{u}_i^\top \mathbf{D}\, \mathbf{v}_i$ 写出是有用的第一步。这是 :citet:`Bernstein.Newhouse.2024` 的最陡下降视角。
   :exlabel:`ex_mdl-gradient-based-optimization-steepest-other-norms`

1. [code] **重球：重根与因子 $k$。** ● 将重球 :eqref:`eq_mdl-opt-heavy-ball` 应用于 $f(u) = \tfrac{\lambda}{2} u^2$。

    1. 将一次迭代写为状态 $(u_k, u_{k-1})$ 上的线性映射，并证明其 $2\times 2$ 矩阵的特征多项式是 :eqref:`eq_mdl-opt-hb-char-poly`。

    1. 在调优 :eqref:`eq_mdl-opt-hb-tuning` 处，两个极端模式有重特征值 $\sqrt{\beta^\star}$ 和 $-\sqrt{\beta^\star}$。证明矩阵此时只有一个特征向量，且约当块 $\left(\begin{smallmatrix}\rho&1\\0&\rho\end{smallmatrix}\right)$ 的 $k$ 次幂在对角线上方有项 $k\rho^{k-1}$。

    1. 在 $\|\mathbf{e}_k\| \approx k\rho^k$ 和 $\log(1/\rho) \approx 2/\sqrt\kappa$ 下，对 $\epsilon = 10^{-6}$ 和 $\kappa \in \{10, 100, 1000\}$ 数值求解 $k = \tfrac{\sqrt\kappa}{2}\big(\log\tfrac1\epsilon + \log k\big)，并将 $k/\sqrt\kappa$ 与动量单元列中的 8.5、9.3、10.0 比较。

    1. 在 $\kappa = 10^4$ 处运行动量单元中的重球，并将其步数与预测比较。解释为什么随着 $\kappa$ 增长，比值 $k/\sqrt\kappa$ 永远不会趋于常数。
   :exlabel:`ex_mdl-gradient-based-optimization-write-heavy-ball-eqref`

1. [code] **超出二次型的重球。** ● :citet:`Lessard.Recht.Packard.2016` 通过其梯度定义一维函数：

   $$
   \nabla f(x) = \begin{cases} 25x, & x < 1, \\ x + 24, & 1 \le x < 2, \\ 25x - 24, & x \ge 2. \end{cases}
   $$

    1. 证明 $f$ 以 $\mu = 1$ 强凸且以 $L = 25$ 光滑。

    1. 从 $x_0 = 3.3$ 和零初始速度运行重球，带调优 :eqref:`eq_mdl-opt-hb-tuning` 共 300 步，并以相同起点运行 Nesterov 方法 :eqref:`eq_mdl-opt-nesterov`，取 $\eta = 1/L$ 和 $\beta = (\sqrt{\kappa} - 1)/(\sqrt{\kappa} + 1)$，其中 $\kappa = L/\mu$。对两种方法绘制 $x_k$ 对 $k$ 的图。

    1. 重球迭代趋近一个周期三循环，访问两次 $x < 1$ 片段和一次 $x \ge 2$ 片段。将重球跨越这些片段的更新表示为三个循环点的线性系统，求解并与模拟比较。

    1. 从 $[-6, 6]$ 上的起点网格重复重球运行，并报告落入循环的比例。$f$ 的每个片段都是曲率在 $[\mu, L]$ 中的二次型；为何 :eqref:`eq_mdl-opt-hb-rate` 背后的逐模式分析不适用于 $f$？
   :exlabel:`ex_mdl-gradient-based-optimization-heavy-ball-limit-cycle`

1. [code] **一阶方法的下界。** ● 此问题推导 :citet:`Nemirovski.Yudin.1983` 在 :numref:`subsec_mdl-momentum-acceleration` 中引用的 $O(1/k^2)$ 部分（光滑凸情况），遵循 :citet:`Nesterov.2018` 的构造。此处一阶方法是任何其迭代满足 $\mathbf{x}_k \in \mathbf{x}_0 + \mathrm{span}\{\nabla f(\mathbf{x}_0), \ldots, \nabla f(\mathbf{x}_{k-1})\}$ 的算法；取 $\mathbf{x}_0 = \mathbf{0}$。对 $p \le d$，令 $\mathbf{A}_p \in \mathbb{R}^{d \times d}$ 除其首个 $p\times p$ 块外均为零，该块为对角线为 2、两条副对角线为 -1 的三对角矩阵，并定义

   $$
   f_p(\mathbf{x}) = \frac{L}{4} \left( \tfrac12\, \mathbf{x}^\top \mathbf{A}_p\, \mathbf{x} - x_1 \right).
   $$

    1. 证明 $f_p$ 凸且 $L$-光滑。

    1. 证明若 $\mathbf{x}$ 支持于首 $j$ 坐标，则 $\nabla f_p(\mathbf{x})$ 支持于首 $j+1$ 坐标。推出每一阶方法的第 $k$ 次迭代支持于首 $k$ 坐标。

    1. 证明 $f_p$ 的极小点具有 $x_i^\star = 1 - i/(p+1)$ 对 $i \le p$ 且其余为零，最小值为 $-\frac{L}{8}\big(1 - \frac{1}{p+1}\big)，且 $\|\mathbf{x}^\star\|^2 \le (p+1)/3$。

    1. 设 $2k + 1 \le d$。函数 $f_{2k+1}$ 和 $f_k$ 在支持于首 $k$ 坐标的所有向量上一致。用此事实证明，每一阶方法对 $f_{2k+1}$ 应用时，满足（其中 $\mathbf{x}^\star$ 为 $f_{2k+1}$ 的极小点）

       $$
       f_{2k+1}(\mathbf{x}_k) - \min f_{2k+1} \;\ge\; \frac{3L\, \|\mathbf{x}_0 - \mathbf{x}^\star\|^2}{32\,(k+1)^2}.
       $$

       由于构造要求 $d \ge 2k + 1$，该界管辖大约前 $d/2$ 次迭代。在固定维度下，长期运行最终在渐近上可做得更好，但对于 $d$ 为百万量级的神经网络，此限制从不触发。

    1. 对 $k \in \{5, 10, 25, 50, 100, 200, 400\}$，在 $d = 2k + 1$ 上的 $f_{2k+1}$ 中，以 $\eta = 1/L$ 运行梯度下降 $k$ 步，以及以 $\eta = 1/L$ 和步骤 $j = 1, 2, \ldots$ 处 $\beta_j = (j-1)/(j+2)$ 运行 Nesterov 更新 :eqref:`eq_mdl-opt-nesterov`，将每个次优差除以下界。随着 $k$ 增长，哪个比值保持有界？
   :exlabel:`ex_mdl-gradient-based-optimization-first-order-lower-bound`

1. [code] **带动量的边缘稳定性。** ●● :citet:`Cohen.Kaur.Li.ea.2021` 报告添加动量时，尖锐度会在不同于 $2/\eta$ 的阈值处安定。

    1. 利用问题 :exref:`ex_mdl-gradient-based-optimization-write-heavy-ball-eqref`a 中的迭代矩阵，证明重球 :eqref:`eq_mdl-opt-heavy-ball` 在 $f(x) = \tfrac{\lambda}{2} x^2$ 和 $0 \le \beta < 1$ 上当且仅当 $0 < \eta\lambda < 2 + 2\beta$ 时收敛。推导 Nesterov 更新 :eqref:`eq_mdl-opt-nesterov` 的相应稳定区间。

    1. 修改 :numref:`subsec_gd-edge-of-stability` 的边缘稳定性实验，分别用重球和 Nesterov 更新训练，取 $\beta \in \{0.25, 0.5\}$，每次运行选择一个使预测阈值介于 5 与 12 之间的步长。将尖锐度与 $2/\eta$ 和 (a) 中的阈值一起跟踪。

    1. 尖锐度在哪个阈值处安定？这对从初始化时测得的尖锐度选定 $\eta$ 进行带动量训练有何暗示？
   :exlabel:`ex_mdl-gradient-based-optimization-edge-of-stability-momentum`

[Discussions](https://d2l.discourse.group/t/36828)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §35.1]{.kicker}

梯度下降与曲率<br>**最陡下降 · $L$-光滑度 · 下降引理 · 条件数 · 重球与 Nesterov 动量**
:::
:::

::: {.slide title="一个下山方向，三个步长"}
[Motivation]{.kicker}

::: {.cols .vc}
::: {.col}
在 $f(x, y) = \tfrac12(x^2 + 10y^2)$ 上，从 $\mathbf{x}_0 = (2, 1)$ ($f = 7, \nabla f = (2, 10)$) 开始，$-\nabla f$ 固定方向而 $\eta$ 设定步长：

- **太保守 ($\eta = 0.01$):** 移动到 $(1.98, 0.90)$，$f = 6.01$——安全但疼痛地缓慢。
- **恰好 ($\eta = 0.10 = 1/L$):** 一步消除陡峭 $y$ 模式 ($f = 1.62$)，而平缓 $x$ 模式以每步 $0.9\times$ 缓慢爬行。
- **太激进 ($\eta = 0.25 > 2/L$):** 过冲陡峭墙壁到 $(1.50, -1.50)$ ($f = 12.38$) 并发散。
:::

::: {.col .fig .big}
@fig:ch35-opt-three-step-regimes
:::
:::
:::

::: {.slide title="一阶泰勒模型与下降方向"}
[最陡下降]{.kicker}

::: {.cols .vc}
::: {.col}
对单位向量 $\|\mathbf{d}\| = 1$ 和小 $\eta > 0$，在 $\mathbf{x}$ 处展开 $f$：

$$f(\mathbf{x} + \eta\,\mathbf{d}) = f(\mathbf{x}) + \eta\,\nabla f(\mathbf{x})^\top \mathbf{d} + o(\eta)$$

- **下降半空间：** 任意满足 $\nabla f(\mathbf{x})^\top \mathbf{d} < 0$ 的方向对足够小的 $\eta > 0$ 都会降低 $f$。
- **柯西-施瓦茨最优性：** $\nabla f(\mathbf{x})^\top \mathbf{d} \ge -\|\nabla f(\mathbf{x})\|$，唯一由 $\mathbf{d}^\star = -\nabla f(\mathbf{x}) / \|\nabla f(\mathbf{x})\|$ 达到。
:::

::: {.col .fig}
@fig:ch35-opt-steepest-descent-cone
:::
:::
:::

::: {.slide title="有限步长上的方向斜率比较"}
[最陡下降]{.kicker}

在 $f(x, y) = \tfrac12(x^2 + 10y^2)$ 的 $(2, 1)$ 处，归一化负梯度为 $(-0.196, -0.981)$，方向斜率为 $-\|\nabla f\| = -10.198$。对短步 $\eta = 0.01$，实际损失变化在 1\% 以内跟踪 $\eta \nabla f^\top \mathbf{d}$：

@!gradient-based-optimization-steepest-direction

::: {.d2l-note}
仅可微性保证仅在无限小步下下降。为认证有限步长 $\eta > 0$，必须限制梯度自身沿步长变化的速度。
:::
:::

::: {.slide title="$L$-光滑度与全局二次天花板"}
[光滑度]{.kicker}

::: {.cols .vc}
::: {.col}
可微函数 $f$ 是**$L$-光滑**的，当且仅当其梯度为 $L$-利普希茨（$\|\nabla f(\mathbf{x}) - \nabla f(\mathbf{y})\| \le L\|\mathbf{x} - \mathbf{y}\|$）：

$$f(\mathbf{y}) \le f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x}) + \tfrac{L}{2}\|\mathbf{y} - \mathbf{x}\|^2$$

- **黑塞检验：** 对 $C^2$ 函数，$L$-光滑度当且仅当所有 $\nabla^2 f(\mathbf{x})$ 的特征值落在 $[-L, L]$。
- **几何保证：** $f$ 的图像永不高于其切平面异向抛物线 $\tfrac{L}{2}\|\mathbf{y} - \mathbf{x}\|^2$。
:::

::: {.col .fig}
@fig:ch35-opt-lipschitz-quadratic-ceiling
:::
:::
:::

::: {.slide title="下降引理与 2/L 步长上限"}
[光滑度]{.kicker}

将梯度下降更新 $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\,\mathbf{g}_k$（其中 $\mathbf{g}_k = \nabla f(\mathbf{x}_k)$）代入二次天花板，得到**下降引理**：

$$f(\mathbf{x}_{k+1}) \le f(\mathbf{x}_k) - \eta\,\|\mathbf{g}_k\|^2 + \tfrac{L}{2}\eta^2\|\mathbf{g}_k\|^2 = f(\mathbf{x}_k) - \eta\left(1 - \tfrac{L\eta}{2}\right)\|\mathbf{g}_k\|^2$$

- **线性增益 vs. 曲率惩罚：** 对小 $\eta$，一阶下降 $-\eta\|\mathbf{g}_k\|^2$ 占优，而最坏情况曲率惩罚 $+\tfrac{L}{2}\eta^2\|\mathbf{g}_k\|^2$ 随 $\eta$ 二次增长。
- **严格下降窗口：** 因子 $\eta(1 - L\eta/2)$ 当且仅当 $0 < \eta < 2/L$ 时严格为正。在 $\eta = 2/L$ 处，线性增益与曲率惩罚完全抵消。
- **最优最坏情况步长：** 最小化二次天花板选择 $\eta = 1/L$，认证每步至少下降 $f(\mathbf{x}_{k+1}) \le f(\mathbf{x}_k) - \tfrac{1}{2L}\|\mathbf{g}_k\|^2$。
:::

::: {.slide title="可视化一步沿线的二次天花板"}
[光滑度]{.kicker}

::: {.cols .vc}
::: {.col}
在 $f(x,y) = \tfrac12(x^2 + 10y^2)$ 上，从 $(2, 1)$ 处，$L = 10$ 且 $\|\mathbf{g}_0\|^2 = 104$：

@!mdl-gradient-based-optimization-smoothness-and-the-descent-lemma

- 在 $\eta = 1/L = 0.1$ 处，天花板保证 $f \le 1.8$，而步长达到 $1.62$。
- 超过 $2/L = 0.2$ 后，天花板超过 $f(\mathbf{x}_0) = 7$，并在 $\eta = 0.25$ 处实际损失爬升到 $12.375$。
:::

::: {.col .fig}
@fig:mdl-opt-descent-lemma-slice
:::
:::
:::

::: {.slide title="在无凸性下寻找驻点"}
[非凸性保证]{.kicker}

即使在非凸景观中，只要 $f$ 由 $f_{\mathrm{low}}$ 从下界限，单靠下降引理也能防止梯度范长期保持较大：

- **每步下降折叠求和：** 在 $\eta = 1/L$ 处，重排下降引理为 $\|\mathbf{g}_k\|^2 \le 2L\big(f(\mathbf{x}_k) - f(\mathbf{x}_{k+1})\big)$ 并对 $k = 0, \ldots, K-1$ 求和：
  $$\sum_{k=0}^{K-1} \|\nabla f(\mathbf{x}_k)\|^2 \le 2L\big(f(\mathbf{x}_0) - f(\mathbf{x}_K)\big) \le 2L\big(f(\mathbf{x}_0) - f_{\mathrm{low}}\big)$$
- **次线性驻点速率：** 因为 $K$ 步上的最小值不超过平均值，
  $$\min_{0 \le k < K} \|\nabla f(\mathbf{x}_k)\|^2 \le \frac{2L\big(f(\mathbf{x}_0) - f_{\mathrm{low}}\big)}{K}$$

::: {.d2l-note}
在前 $K$ 次迭代中，至少有一次梯度范 $\|\nabla f(\mathbf{x}_k)\| = O(1/\sqrt{K})$，仅需 $L$-光滑度和目标下界。
:::
:::

::: {.slide title="驻点不保证极小值"}
[非凸性陷阱]{.kicker}

::: {.cols .vc}
::: {.col}
无凸性时，$\nabla f(\mathbf{x}) = \mathbf{0}$ 无法区分极小值与鞍点：

- **鞍点陷阱：** $f(x, y) = \tfrac12 x^2 + \cos y$ 下界为 $-1$ 且全局 $1$-光滑（$\nabla^2 f = \mathrm{diag}(1, -\cos y)$）。
- **一步停止：** 从 $(1, 0)$ 处以 $\eta = 1/L = 1$，梯度下降直接步到 $(0, 0)$，其中 $\nabla f(0, 0) = \mathbf{0}$。
- **次优平原：** GD 永久冻结于鞍点 $f(0, 0) = +1$，高于全局最小值 $f(0, \pi) = -1$ 两个单位。
- **零测度事故：** 只有从直线 $y = 0$ 出发才停在此处；从任何小 $y_0 \neq 0$ 开始，GD 逃离到极小值。
:::

::: {.col .fig .big}
@fig:ch35-opt-saddle-halt
:::
:::
:::

::: {.slide title="回溯线搜索与 Armijo 规则"}
[自适应步长]{.kicker}

::: {.cols .vc}
::: {.col}
当 $L$ 未知或局部变化时（如 $f(x) = \tfrac14 x^4$），**回溯线搜索**反复将试探步长 $\eta \leftarrow \eta/2$ 直到 Armijo 条件成立（$c \in (0, 1)$）：

$$f\big(\mathbf{x}_k - \eta\,\nabla f(\mathbf{x}_k)\big) \le f(\mathbf{x}_k) - c\,\eta\,\|\nabla f(\mathbf{x}_k)\|^2$$

- **充分下降：** 一旦实际损失减小达到线性泰勒下降的分数 $c$，接受 $\eta$。
- **自动终止：** 一旦 $\eta \le 2(1-c)/L_{\mathrm{loc}}$ 保证通过，返回 $\eta \ge \min(\eta_0, (1-c)/L_{\mathrm{loc}})$，无需预先知道 $L_{\mathrm{loc}}$。
:::

::: {.col .fig}
@fig:ch35-opt-armijo-backtracking
:::
:::
:::

::: {.slide title="四次函数碗上的回溯与固定步长对比"}
[自适应步长]{.kicker}

在 $f(x) = \tfrac14 x^4$ 上，从 $x_0 = 3$ 和 $c = \tfrac12$ 处，更新 $x \mapsto x(1 - \eta x^2)$ 当且仅当 $\eta x_0^2 < 2$（$\eta < 2/9 \approx 0.22$）时收缩 $|x|$，而在 $x_0 = 3$ 处局部曲率为 $f''(3) = 27$：

@!gradient-based-optimization-backtracking

::: {.d2l-note .warn}
固定步长 $\eta = 0.3$（原点附近安全）在从 $x_0 = 3$ 处 6 步内爆炸到 $6.5 \times 10^{103}$。回溯从 $\eta = 0.031 < 1/27$ 开始，并在迭代进入零附近更平坦区域时自动将 $\eta$ 加倍。
:::
:::

::: {.slide title="二次型模型与条件数"}
[二次型几何]{.kicker}

::: {.cols .vc}
::: {.col}
在任意严格局部极小值 $\mathbf{x}^\star$ 附近，其正定黑塞矩阵 $\mathbf{A} = \nabla^2 f(\mathbf{x}^\star) \succ \mathbf{0}$，将 $\mathbf{x}^\star$ 平移到原点后得到规范二次型模型：

$$f(\mathbf{x}) = \tfrac12\,\mathbf{x}^\top \mathbf{A}\,\mathbf{x}$$

- **谱：** $0 < \lambda_{\min} = \lambda_1 \le \cdots \le \lambda_d = \lambda_{\max} = L$。
- **条件数：** $\kappa = \lambda_{\max} / \lambda_{\min} \ge 1$ 度量最陡与最平缓曲率之比（在我们的平缓碗上 $\kappa = 10$，在本章基准上 $\kappa = 1000$）。
:::

::: {.col .fig}
@fig:mdl-opt-gd-bowl-vs-valley
:::
:::
:::

::: {.slide title="光谱解耦为标量递归"}
[二次型几何]{.kicker}

由于 $\nabla f(\mathbf{x}) = \mathbf{A}\mathbf{x}$，梯度下降应用线性算子 $\mathbf{x}_{k+1} = (\mathbf{I} - \eta\mathbf{A})\mathbf{x}_k$。将 $\mathbf{x}_k$ 在 $\mathbf{A}$ 的正交归一特征基中展开，坐标为 $u_i^{(k)}$，则将 $d$ 个变量完全解耦：

$$u_i^{(k+1)} = (1 - \eta\lambda_i)\,u_i^{(k)} \implies u_i^{(k)} = (1 - \eta\lambda_i)^k\,u_i^{(0)}$$

- **精确稳定性上限：** 每个模式当且仅当对所有 $i$ 满足 $|1 - \eta\lambda_i| < 1$ 时收缩，这要求 $0 < \eta < 2/\lambda_{\max} = 2/L$。因此，下降引理的充分阈值 $2/L$ 在二次型上也是*严格必要*的。
- **光谱半径决定速度：** 最坏情况误差范数按 $\rho(\eta)^k$ 衰减，其中 $\rho(\eta) = \max_i |1 - \eta\lambda_i| = \max\big(|1 - \eta\lambda_{\min}|,\, |1 - \eta\lambda_{\max}|\big)$ 由两个极端特征值决定。
:::

::: {.slide title="跨稳定性极限的步长扫描"}
[二次型几何]{.kicker}

在 $\mathbf{A} = \mathrm{diag}(1, 10)$ 上，从 $\mathbf{x}_0 = (1, 1)$ 开始，稳定性上限为 $2/\lambda_{\max} = 0.20$：

@!gradient-based-optimization-eta-sweep

- 在 $\eta = 0.10 = 1/L$ 处，刚性模式在 1 步内消失（$1 - 10\eta = 0$），但慢模式以每步 $0.90$ 爬行。
- 在 $\eta = 2/11 \approx 0.182$ 处，两个模式均以 $9/11 \approx 0.818$ 收缩（$+9/11$ 和 $-9/11$），将 60 步误差减小两个数量级。
:::

::: {.slide title="最优固定步长平衡极端模式"}
[二次型几何]{.kicker}

::: {.cols .vc}
::: {.col}
由于 $\lambda \mapsto |1 - \eta\lambda|$ 在 $[\lambda_{\min}, \lambda_{\max}]$ 上为 V 形，$\rho(\eta)$ 通过使两端收缩幅度相等来最小化：

$$1 - \eta^\star\lambda_{\min} = \eta^\star\lambda_{\max} - 1 \implies \eta^\star = \frac{2}{\lambda_{\min} + \lambda_{\max}}$$

- **最优收缩率：**
  $$\rho(\eta^\star) = \frac{\kappa - 1}{\kappa + 1} \approx 1 - \frac{2}{\kappa}$$
- **线性迭代复杂度：** 达到 $\|\mathbf{x}_k\| \le \epsilon\|\mathbf{x}_0\|$ 约需 $k \approx \frac{\kappa}{2}\log\frac{1}{\epsilon}$ 步（$\kappa=10$ 时 69 步，$\kappa=1000$ 时 6908 步）。
:::

::: {.col .fig}
@fig:mdl-opt-eta-tent
:::
:::
:::

::: {.slide title="神经网络训练处于边缘稳定性"}
[深度学习动态]{.kicker}

::: {.cols .vc}
::: {.col}
- **渐进尖锐化：** 在深度网络上的全批 GD 中，顶部黑塞尖锐度 $\lambda_{\max}(\nabla^2 f(\mathbf{x}_k))$ 上升直到接近稳定性极限 $2/\eta$，然后在其附近徘徊。
- **为何发生损失尖峰：** 一旦 $\lambda_{\max} > 2/\eta$，顶模式乘数 $1 - \eta\lambda_{\max} < -1$ 以增长幅度振荡。
- **超出二次型的自稳：** 三阶泰勒项将振荡与变化曲率耦合，将迭代引导向 $\lambda_{\max} \approx 2/\eta$ 的更平坦区域。
:::

::: {.col .fig .big}
@fig:ch35-opt-edge-of-stability
:::
:::
:::

::: {.slide title="凸性如何提升收敛保证"}
[速率层级]{.kicker}

对 $f$ 增加结构假设，将梯度下降（$\eta = 1/L$）从局部驻点提升到全局最优和几何收敛：

| 目标类别 | 数学假设 | 在 $\eta = 1/L$ 处的保证速率 | 达到精度 $\epsilon$ 的步数 |
| :--- | :--- | :--- | :--- |
| **光滑非凸** | $\nabla f$ 为 $L$-利普希茨，$f \ge f_{\mathrm{low}}$ | $\min_{k < K}\|\nabla f(\mathbf{x}_k)\|^2 \le \frac{2L(f_0 - f_{\mathrm{low}})}{K}$ | 达到 $\|\nabla f\| \le \epsilon$ 需 $O(1/\epsilon^2)$ |
| **光滑凸** | $L$-光滑且 $\nabla^2 f(\mathbf{x}) \succeq \mathbf{0}$ | $f(\mathbf{x}_k) - f^\star \le \frac{L\|\mathbf{x}_0 - \mathbf{x}^\star\|^2}{2k}$ | 达到 $f - f^\star \le \epsilon$ 需 $O(1/\epsilon)$ |
| **强凸** | $\mu\mathbf{I} \preceq \nabla^2 f(\mathbf{x}) \preceq L\mathbf{I}$（$\kappa = L/\mu$） | $f(\mathbf{x}_k) - f^\star \le (1 - 1/\kappa)^k(f_0 - f^\star)$ | $O(\kappa \log(1/\epsilon))$ |
| **在 $\eta^\star$ 处的二次型** | $f(\mathbf{x}) = \tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$，$\eta^\star = \frac{2}{\mu + L}$ | $f(\mathbf{x}_k) - f^\star \le \bigl(\frac{\kappa - 1}{\kappa + 1}\bigr)^{2k}(f_0 - f^\star)$ | 达到 $f - f^\star \le \epsilon$ 需约 $\frac{\kappa}{4}\log(1/\epsilon)$ |
:::

::: {.slide title="重球动量：带记忆的速度"}
[动量]{.kicker}

::: {.cols .vc}
::: {.col}
梯度下降需 $O(\kappa)$ 步，因为无记忆的步长无法在抑制陡峭振荡的同时不牺牲平坦方向。Polyak 的**重球动量**维护指数加权速度 $\mathbf{v}_k$，并更新 $\mathbf{x}_{k+1} = \mathbf{x}_k + \mathbf{v}_{k+1}$：

$$\mathbf{v}_{k+1} = \beta\,\mathbf{v}_k - \eta\,\nabla f(\mathbf{x}_k)$$

- **两步递归：** 消除 $\mathbf{v}_k = \mathbf{x}_k - \mathbf{x}_{k-1}$ 得 $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\nabla f(\mathbf{x}_k) + \beta(\mathbf{x}_k - \mathbf{x}_{k-1})$。
- **双重作用：** 沿陡峭墙壁，相反梯度相互抵消；沿平坦谷底，一致梯度累积速度。
:::

::: {.col .fig}
@fig:mdl-opt-momentum-damping
:::
:::
:::

::: {.slide title="动量模式的特征多项式"}
[动量分析]{.kicker}

在二次型 $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ 的特征基中，特征值为 $\lambda$ 的每个模式 $u_k$ 服从二阶线性递归 $u_{k+1} = (1 + \beta - \eta\lambda)u_k - \beta u_{k-1}$。代入 $u_k = z^k$ 得到特征方程：

$$z^2 - (1 + \beta - \eta\lambda)\,z + \beta = 0$$

- **复共轭根制度：** 当 $(1 - \sqrt{\beta})^2 \le \eta\lambda \le (1 + \sqrt{\beta})^2$ 时，判别式 $(1 + \beta - \eta\lambda)^2 - 4\beta$ 非正。
- **等根模：** 当根 $z, \bar{z}$ 为复共轭时，其乘积为常数项 $z\bar{z} = |z|^2 = \beta$，因此**两根的模均为 $|z| = \sqrt\beta$，与 $\lambda$ 无关**。
- **端点重根：** 在两个边界 $\eta\lambda = (1 \pm \sqrt{\beta})^2$ 处，重实根 $z = \pm\sqrt{\beta}$ 引入线性前置因子 $|u_k| \le C\,k\,\beta^{k/2}$。
:::

::: {.slide title="最优重球调谐与 $\sqrt\kappa$ 定律"}
[动量分析]{.kicker}

::: {.cols .vc}
::: {.col}
将极端特征值 $\lambda_{\min}$ 和 $\lambda_{\max}$ 置于复根区间的端点，$\eta\lambda_{\min} = (1 - \sqrt{\beta})^2$ 和 $\eta\lambda_{\max} = (1 + \sqrt{\beta})^2$，迫使每个模式落在半径为 $\sqrt{\beta^\star}$ 的圆上，步长为 $\eta_{\mathrm{HB}} = 4 / (\sqrt{\lambda_{\max}} + \sqrt{\lambda_{\min}})^2$：

$$\beta^\star = \left(\frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1}\right)^{\!2}$$

- **加速收缩率：** 每个模式以速率 $\rho_{\mathrm{HB}} = \sqrt{\beta^\star} = \frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1} \approx 1 - \frac{2}{\sqrt{\kappa}}$ 收缩。
- **加速：** 迭代复杂度从 $O(\kappa\log\tfrac{1}{\epsilon})$ 降至 $O(\sqrt{\kappa}\log\tfrac{1}{\epsilon})$。
:::

::: {.col .fig}
@fig:mdl-opt-hb-eigenvalues
:::
:::
:::

::: {.slide title="Nesterov 加速与全局保证"}
[加速方法]{.kicker}

::: {.cols .vc}
::: {.col}
**Nesterov 加速梯度**在展望点 $\tilde{\mathbf{x}}_k = \mathbf{x}_k + \beta\mathbf{v}_k$ 处评估 $\nabla f$：

$$\mathbf{v}_{k+1} = \beta\,\mathbf{v}_k - \eta\,\nabla f(\mathbf{x}_k + \beta\,\mathbf{v}_k)$$

- **展望刹车：** 若动量将迭代带向上坡，$\nabla f(\tilde{\mathbf{x}}_k)$ 指向后方并在过冲*前*刹车。
- **极小最优速率：** 在所有 $L$-光滑、$\mu$-强凸目标上实现 $O(\sqrt{\kappa}\log(1/\epsilon))$ 全局速率，以及在光滑凸目标上实现 $O(1/k^2)$（达到 Nemirovski–Yudin 下界）。
:::

::: {.col .fig}
@fig:ch35-opt-nesterov-lookahead
:::
:::
:::

::: {.slide title="跨 $\kappa$ 的迭代缩放基准"}
[实证验证]{.kicker}

测量在 $\mathrm{diag}(1, \kappa)$ 上从 $(1, 1)$ 达到 $\|\mathbf{x}_k\| \le 10^{-6}\|\mathbf{x}_0\|$ 所需的精确迭代次数，验证了线性 $\kappa$ 与 $\sqrt\kappa$ 缩放定律：

@!gradient-based-optimization-momentum

- **梯度下降**保持 $k/\kappa \approx 6.9$（在 $\kappa = 1000$ 时 6908 步）。
- **重球**在 $\kappa = 1000$ 时仅需 315 步；其比值 $k/\sqrt{\kappa}$ 平缓漂移（8.5 $\to$ 10.0），归因于约当块双根前置因子 $k\rho_{\mathrm{HB}}^k$，与 $k \approx \frac{\sqrt{\kappa}}{2}(\log 10^6 + \log k)$ 吻合。
:::

::: {.slide title="概念检查：步长与动量速率"}
[概念检查]{.kicker}

考虑二次型目标 $f(x_1, x_2) = \tfrac12(x_1^2 + 100\,x_2^2)$，特征值 $\lambda_{\min} = 1$、$\lambda_{\max} = 100$（$\kappa = 100$）：

1. 梯度下降的最大稳定学习率、最优固定步长 $\eta^\star$ 和每步收缩因子 $\rho(\eta^\star)$ 分别是多少？
2. 将 $\|\mathbf{x}_k\|$ 缩小 $10^{-6}$ 约需多少梯度下降步？
3. 调谐的重球动量达到的收缩因子 $\rho_{\mathrm{HB}}$ 是多少，约需多少步（包括双根对数项）？

::: {.d2l-note .fragment .fade-up}
**答案：** **(1)** 稳定性上限：$2/L = 0.02$。最优步长：$\eta^\star = 2/(1 + 100) = 2/101 \approx 0.0198$。收缩因子：$\rho(\eta^\star) = 99/101 \approx 0.9802$。**(2)** $\log(10^6)/\log(101/99) \approx \frac{100}{2}\ln(10^6) \approx 691$ 步。**(3)** $\sqrt{\kappa} = 10$ 时，$\rho_{\mathrm{HB}} = (10 - 1)/(10 + 1) = 9/11 \approx 0.818$。纯几何衰变预测 69 步，双根因子 $k\rho_{\mathrm{HB}}^k$ 增加 $\frac{\sqrt{\kappa}}{2}\ln k \approx 24$ 步，与测得的 93 步吻合。
:::
:::

::: {.slide title="总结：一阶方法与曲率"}
[关键收获]{.kicker}

| 方法 / 概念 | 步长规则 / 公式 | 收缩 / 保证 | 核心收获 |
| :--- | :--- | :--- | :--- |
| **下降引理** | $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\mathbf{g}_k$，$0 < \eta < 2/L$ | $\Delta f \le -\eta(1 - L\eta/2)\|\mathbf{g}_k\|^2$ | 最陡曲率 $L$ 将安全步长封顶于 $2/L$ |
| **回溯 (Armijo)** | 将 $\eta$ 对半减直到 $f(\mathbf{x} - \eta\mathbf{g}) \le f(\mathbf{x}) - c\eta\|\mathbf{g}\|^2$ | 找到 $\eta \ge \min(\eta_0, (1-c)/L_{\mathrm{loc}})$ | 在不知 $L$ 的情况下适应局部曲率 |
| **最优固定步 GD** | $\eta^\star = \frac{2}{\lambda_{\min} + \lambda_{\max}}$ | $\rho_{\mathrm{GD}} = \frac{\kappa - 1}{\kappa + 1} \approx 1 - \frac{2}{\kappa}$ | 迭代次数与 $\kappa = L/\mu$ 线性缩放 |
| **重球动量** | $\mathbf{v}_{k+1} = \beta^\star\mathbf{v}_k - \eta_{\mathrm{HB}}\mathbf{g}_k$ | $\rho_{\mathrm{HB}} = \frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1} \approx 1 - \frac{2}{\sqrt{\kappa}}$ | 复根使所有模式在模 $\sqrt{\beta^\star}$ 处等效 |
| **Nesterov 展望一步** | $\mathbf{v}_{k+1} = \beta\mathbf{v}_k - \frac{1}{L}\nabla f(\mathbf{x}_k + \beta\mathbf{v}_k)$ | $\rho_{\mathrm{NAG}} = 1 - \frac{1}{\sqrt{\kappa}}$（$\mu=0$ 时为 $O(1/k^2)$） | 在二次型之外实现最优 $O(\sqrt{\kappa})$ |
:::
