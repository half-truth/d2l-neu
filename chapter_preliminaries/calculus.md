```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# Calculus
:label:`sec_calculus`

在古希腊，阿基米德通过内接边数 $n \to \infty$ 的正多边形来计算圆的面积（:numref:`fig_circle_area`）：当三角形越来越薄时，其高趋近于 $r$，其底边之和趋近于周长 $2\pi r$，从而面积为 $\frac{1}{2} r (2\pi r) = \pi r^2$。在小步长的极限下用简单的线性片段逼近弯曲的量，正是积分计算与*微分计算*共同的源头。

![内接于圆的 4、5、6、8 边正多边形。随着边数增长，多边形的面积趋近于圆的面积。](../img/polygon-circle.svg)
:label:`fig_circle_area`

在深度学习中，微分计算是*优化*的引擎。训练模型意味着调整其参数，使度量模型对训练样本拟合好坏的标量损失函数最小化。参数动辄数百万乃至数十亿，若靠试错逐个探测每个参数，每次更新就需要数百万次前向传播。而*导数*给出了损失关于每个参数的瞬时变化率；把所有偏导数汇集成*梯度*向量即可指出上升最陡的方向，*链式法则*则在一次反向传播中组装起跨嵌套各层的梯度。

在本节中，我们在一个贯穿始终的线性回归示例上展开导数、梯度和链式法则，它小到每个数都可以手工验证。在 :numref:`sec_autograd` 中，我们将看到深度学习框架如何为任意程序自动化这些计算。

```{.python .input #calculus}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #calculus}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #calculus}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #calculus}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## Derivatives

### The Derivative as a Limit

设想一个单参数模型对每个样本都预测常数 $w$，我们在标签为 $1$、$1$、$0$ 的三个训练样本上评估它。对平方误差求和得到

$$L(w) = (w-1)^2 + (w-1)^2 + (w-0)^2 = 3w^2 - 4w + 2.$$

在 $w = 1$ 处，损失为 $L(1) = 1$：

```{.python .input #calculus-derivatives-and-differentiation-1}
def loss(w):
    return 3 * w ** 2 - 4 * w + 2
```

要考察 $L(w)$ 对小扰动 $h \neq 0$ 的响应，我们让 $h$ 从 $10^{-1}$ 缩小到 $10^{-5}$，求值差商 $\frac{L(1+h) - L(1)}{h}$：

```{.python .input #calculus-derivatives-and-differentiation-2}
for h in 10.0 ** -np.arange(1, 6):
    print(f'h = {h:.0e}   ratio = {(loss(1 + h) - loss(1)) / h:.5f}')
```

展开 $L(1+h) = 1 + 2h + 3h^2$ 可见 $\frac{L(1+h) - L(1)}{h} = 2 + 3h \to 2$（当 $h \to 0$）。正式地，对 $f: \mathbb{R} \rightarrow \mathbb{R}$，$f$ 在 $x$ 处的*导数*是如下极限：

$$f'(x) = \lim_{h \rightarrow 0} \frac{f(x+h) - f(x)}{h}.$$
:eqlabel:`eq_derivative`

从几何上看，差商是过 $P = (x, f(x))$ 与 $Q = (x+h, f(x+h))$ 的*割线*的斜率；当 $h \to 0$ 时，割线旋转成 $P$ 处斜率为 $f'(x)$ 的*切线*（:numref:`fig_calc_secant_tangent`）。

![差商 $(f(x+h)-f(x))/h$ 是过 $P$ 与 $Q$ 的割线的斜率。当 $h \to 0$ 时，$Q$ 滑向 $P$，割线变成 $P$ 处的切线，其斜率为 $f'(x)$。](../img/calculus-secant-tangent.svg)
:label:`fig_calc_secant_tangent`

并非每个函数都处处可微：$|x|$ 在 $x = 0$ 处有一个拐角（左侧斜率 $-1$，右侧 $+1$）。更糟的是，离散的分类准确率几乎处处平坦（$f'(x) = 0$），而在预测翻转处不连续跳变，不提供任何梯度信号。这就是为什么分类器要通过最小化平滑的代理损失（如交叉熵）来训练（:numref:`fig_calc_surrogate`）。

![0–1 误差（预测错为 $1$，对为 $0$）与一条平滑的代理损失，横轴是分数 $z$，分类器正确时 $z$ 为正。0–1 误差在其跳变两侧都平坦，斜率毫无信息；代理损失处处下斜，告诉参数该往哪个方向移动。](../img/calculus-surrogate-loss.svg)
:label:`fig_calc_surrogate`

### Rules of Differentiation

给定 $y = f(x)$，我们记 $f'(x) = y' = \frac{dy}{dx} = \frac{df}{dx} = \frac{d}{dx} f(x) = Df(x)$。常用的初等导数有

$$
\frac{d}{dx} C = 0, \quad \frac{d}{dx} x^n = n x^{n-1}, \quad
\frac{d}{dx} e^x = e^x, \quad \frac{d}{dx} \log x = \frac{1}{x} \quad (x > 0),
$$

而可微函数 $f, g$ 的组合满足

$$
\begin{aligned}
\frac{d}{dx} [C f(x)] & = C f'(x), &
\frac{d}{dx} [f(x) + g(x)] & = f'(x) + g'(x), \\
\frac{d}{dx} [f(x) g(x)] & = f'(x) g(x) + f(x) g'(x), &
\frac{d}{dx} \frac{f(x)}{g(x)} & = \frac{f'(x) g(x) - f(x) g'(x)}{g(x)^2}.
\end{aligned}
$$

:numref:`fig_calc_product_rule` 借助 $f(x) \times g(x)$ 矩形的面积从几何上说明乘积法则（完整证明见 :numref:`sec_mdl-single_variable_calculus`）。把这些法则应用于 $L(w) = 3w^2 - 4w + 2$ 立刻得到 $L'(w) = 6w - 4$，于是 $L'(1) = 2$。

![矩形面积视角下的乘积法则。当 $x$ 增大 $h$ 时，边 $f(x)$ 与 $g(x)$ 分别增大约 $f'(x) h$ 与 $g'(x) h$，面积增加了两条细带和一个面积为 $f'(x) g'(x) h^2$ 的角，后者在 $h$ 很小时可以忽略。](../img/calculus-product-rule.svg)
:label:`fig_calc_product_rule`

### First-Order Linear Approximation and Minima

把 $\frac{f(x+h) - f(x)}{h} \approx f'(x)$ 两边乘以 $h$，得到*一阶线性近似*

$$f(x + h) \approx f(x) + f'(x)\, h.$$
:eqlabel:`eq_calculus-linear-1d`

由于 $L'(1) = 2 > 0$，减小 $w$ 会降低损失。沿导数的反方向以步长 $\eta = 0.1$ 迈步，$w \leftarrow w - \eta L'(w)$ 把 $w$ 从 $1$ 移到 $1 - 0.1(2) = 0.8$，损失从 $1$ 降到 $L(0.8) = 0.72$，接近切线预测的 $1 + 2(-0.2) = 0.60$（$0.12$ 的差距就是被忽略的二次曲率 $3h^2$）。在任何光滑的局部极小值处，切线必须是水平的（$f'(x) = 0$）；令 $L'(w) = 6w - 4 = 0$ 得到唯一的全局极小点 $w^* = 2/3$，即三个标签 $1, 1, 0$ 的样本均值。

```{.python .input #calculus-visualization-utilities-5}
w = np.linspace(0, 2, 101)
d2l.plot(w, [loss(w), 2 * w - 1], 'w', 'L(w)',
         legend=['L(w)', 'tangent at w = 1'])
```

## Partial Derivatives and Gradients
:label:`subsec_calculus-grad`

### Partial Derivatives

现在给三样本问题配上标量输入 $0$、$1$、$2$，标签为 $1$、$1$、$0$，并拟合仿射线 $w_1 + w_2 \cdot \textrm{input}$：

$$L(w_1, w_2) = (w_1 - 1)^2 + (w_1 + w_2 - 1)^2 + (w_1 + 2 w_2 - 0)^2.$$

对多元函数 $y = f(x_1, \ldots, x_n)$，关于 $x_i$ 的*偏导数*只扰动第 $i$ 个坐标，而保持其他所有变量固定：

$$\frac{\partial f}{\partial x_i} = \lim_{h \rightarrow 0} \frac{f(x_1, \ldots, x_i + h, \ldots, x_n) - f(x_1, \ldots, x_i, \ldots, x_n)}{h}.$$

在 $(w_1, w_2) = (1, 0)$ 处，固定 $w_2 = 0$ 得 $L(w_1, 0) = 3w_1^2 - 4w_1 + 2$，因此 $\frac{\partial L}{\partial w_1}(1, 0) = 2$；固定 $w_1 = 1$ 得 $L(1, w_2) = 5w_2^2 + 4w_2 + 1$，其导数为 $10w_2 + 4$，因此 $\frac{\partial L}{\partial w_2}(1, 0) = 4$（:numref:`fig_calc_partial_slices`）。

![线形模型在 $\mathbf{w} = (1, 0)$（黑点）附近的损失 $L(w_1, w_2)$。固定 $w_2 = 0$ 切出橙色曲线，即常数模型的损失；固定 $w_1 = 1$ 切出绿色曲线。二者在黑点处的切线（虚线）斜率分别为 $\partial L / \partial w_1 = 2$ 与 $\partial L / \partial w_2 = 4$。](../img/calculus-partial-slices.svg)
:label:`fig_calc_partial_slices`

写成矩阵–向量形式（:numref:`sec_linear-algebra`），把每个样本作为 $\mathbf{X}$ 的一行 $(1, \textrm{input}_i)$，可得

$$\mathbf{X} = \begin{bmatrix} 1 & 0 \\ 1 & 1 \\ 1 & 2 \end{bmatrix}, \quad \mathbf{y} = \begin{bmatrix} 1 \\ 1 \\ 0 \end{bmatrix}, \quad L(\mathbf{w}) = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2.$$

我们可以数值地检验这些偏导数：定义 `line_loss(w)` 和一个有限差分辅助函数 `numerical_gradient(f, w, h=1e-6)`，它以 `float64` 按 $h = 10^{-6}$ 逐个扰动 `w` 的一个坐标：

```{.python .input #calculus-partial-derivatives-1}
X = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])  # rows [1, input]
y = np.array([1.0, 1.0, 0.0])

def line_loss(w):
    return np.sum((X @ w - y) ** 2)

def numerical_gradient(f, w, h=1e-6):
    """Finite differences of f at w, moving one coordinate at a time."""
    grad = np.zeros_like(w)
    for i in range(len(w)):
        step = np.zeros_like(w)
        step[i] = h
        grad[i] = (f(w + step) - f(w)) / h
    return grad
```

在 $\mathbf{w} = (1, 0)$ 处求值 `numerical_gradient(line_loss, w)`，在 $O(h) \approx 10^{-6}$ 的截断误差内复现了我们的解析偏导数 $(2, 4)$：

```{.python .input #calculus-partial-derivatives-2}
w = np.array([1.0, 0.0])
numerical_gradient(line_loss, w)
```

注意 `numerical_gradient` 对 $n$ 个参数需要额外求值 $n$ 次 $f$，当 $n = 10^8$ 时代价将难以承受。

### Numerical Precision Limits of Finite Differences

当 $h$ 太小时，有限差分还会受到浮点抵消的影响。在有限精度下（`float64` 的机器精度 $\epsilon \approx 2.2 \times 10^{-16}$，`float32` 的 $\epsilon \approx 1.2 \times 10^{-7}$），相减两个近乎相等的数 $f(x+h) - f(x)$ 会抵消掉前导有效数字（*灾难性抵消*），并把约 $\epsilon$ 的舍入残差除以 $h$。于是*截断误差*（$\propto h$）与*舍入误差*（$\propto \epsilon / h$）相互竞争：

```{.python .input #calculus-derivatives-and-differentiation-3}
def quotient_error(f, x, df, h):
    """Error of (f(x + h) - f(x)) / h as an estimate of f'(x) = df."""
    return abs((f(x + h) - f(x)) / h - df)

h = np.logspace(-1, -16, 61)  # 61 values of h, evenly spaced on a log scale
```

为了把 64 位 NumPy 算术与深度学习默认使用的 32 位浮点格式进行比较，我们把步长网格 `h` 转型为 `float32` 框架张量 `h32`：

```{.python .input #calculus-finite-differences-1}
%%tab mxnet
h32 = mnp.array(h, dtype='float32')
```

```{.python .input #calculus-finite-differences-1}
%%tab pytorch
h32 = torch.tensor(h, dtype=torch.float32)
```

```{.python .input #calculus-finite-differences-1}
%%tab tensorflow
h32 = tf.constant(h, dtype=tf.float32)
```

```{.python .input #calculus-finite-differences-1}
%%tab jax
h32 = jnp.asarray(h, dtype=jnp.float32)
```

现在我们在 $w = 1$（此处精确导数为 $L'(1) = 2$）处，对 `float64`（`h`）和 `float32`（`h32`）的全部 $61$ 个步长求值 `quotient_error(loss, 1, 2, ...)`，并叠加截断误差线 $3h$ 与 `float32` 的舍入渐近线 $\epsilon / h$：

```{.python .input #calculus-finite-differences-2}
eps32 = np.finfo(np.float32).eps
d2l.plot(h, [quotient_error(loss, 1, 2, h), quotient_error(loss, 1, 2, h32),
             3 * h, eps32 / h], 'h', 'error', xscale='log', yscale='log',
         ylim=(1e-10, 1e1), legend=['float64', 'float32', '3h', 'ε/h'],
         figsize=(5, 3.5))
```

平衡 $3h \approx \epsilon / h$ 把最优步长放在 $h^* \approx \sqrt{\epsilon / 3}$，损失一半的有效数字（`float64` 下在 $h \approx 10^{-8}$ 处最佳误差约 $10^{-8}$；`float32` 下在 $h \approx 10^{-4}$ 处约 $10^{-4}$）。经由链式法则的解析求导同时避开了 $O(n)$ 的开销和 $\sqrt{\epsilon}$ 的精度损失；`float64` 有限差分只留给单元测试中的梯度检查。

### The Gradient and Steepest Descent

把 $f: \mathbb{R}^n \to \mathbb{R}$ 的全部 $n$ 个偏导数拼接起来，就构成*梯度*向量 $\nabla_{\mathbf{x}} f(\mathbf{x}) = (\frac{\partial f}{\partial x_1}, \ldots, \frac{\partial f}{\partial x_n})^\top$（与 $\mathbf{x}$ 同形），它把 :eqref:`eq_calculus-linear-1d` 推广到同时扰动 $\mathbf{h} \in \mathbb{R}^n$ 的情形：

$$f(\mathbf{x} + \mathbf{h}) \approx f(\mathbf{x}) + \nabla f(\mathbf{x})^\top \mathbf{h}.$$
:eqlabel:`eq_calculus-linear`

对沿单位向量 $\mathbf{d}$（$\|\mathbf{d}\|_2 = 1$）、长度为 $t > 0$ 的一步 $\mathbf{h} = t\mathbf{d}$，:eqref:`eq_dot_cos` 给出 $f(\mathbf{x} + t\mathbf{d}) - f(\mathbf{x}) \approx t\,\|\nabla f(\mathbf{x})\|\cos\theta$。因此 $\nabla f(\mathbf{x})$ 指向*最陡上升*方向（$\theta = 0^\circ$），$-\nabla f(\mathbf{x})$ 指向*最陡下降*方向（$\theta = 180^\circ$），而 $\nabla f(\mathbf{x})$ 垂直于过 $\mathbf{x}$ 的水平集（$\theta = 90^\circ$）（:numref:`fig_calc_gradient_field`）。

![线形模型损失 $L(w_1, w_2)$ 的水平集。梯度（红色）垂直于过其基点的水平集并指向上坡方向。从 $\mathbf{w} = (1, 0)$（黑点）出发、$\eta = 0.1$ 的梯度下降（橙色）先沿 $-\nabla L$ 前进——它并不直指极小点——然后以锯齿形逼近。](../img/calculus-gradient-field.svg)
:label:`fig_calc_gradient_field`

这就引出了*梯度下降* $\mathbf{w} \leftarrow \mathbf{w} - \eta \nabla L(\mathbf{w})$：从 $\mathbf{w} = (1, 0)$、学习率 $\eta = 0.1$ 出发，一步移到 $(1, 0) - 0.1(2, 4) = (0.8, -0.4)$，损失从 $1.0$ 降到 $0.4$。为什么最陡下降在 :numref:`fig_calc_gradient_field` 中跨越山谷锯齿前进，而不是直指全局极小点 $\mathbf{w}^* = (7/6, -1/2)$？因为"最陡"是按单位欧氏步长 $\|\mathbf{h}\|_2$ 度量的，而它依赖于每个坐标的单位：拉伸某一特征轴会使其等高线变平，并使 $-\nabla L$ 偏离极小点——这正是实践中特征标准化（:numref:`sec_pandas`）与曲率预处理（:numref:`chap_optimization`）如此重要的原因。

### Matrix Calculus Identities

三条向量梯度恒等式（:numref:`sec_mdl-matrix-calculus`）让我们无需展开坐标即可对向量表达式求导：

$$
\begin{aligned}
\nabla_{\mathbf{x}}\, (\mathbf{a}^\top \mathbf{x}) &= \mathbf{a}, \qquad
\nabla_{\mathbf{x}}\, (\mathbf{x}^\top \mathbf{A} \mathbf{x}) = (\mathbf{A} + \mathbf{A}^\top)\mathbf{x}, \\
\nabla_{\mathbf{x}} \|\mathbf{x}\|^2 &= 2\mathbf{x}.
\end{aligned}
$$

展开 $L(\mathbf{w}) = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2 = \mathbf{w}^\top(\mathbf{X}^\top\mathbf{X})\mathbf{w} - 2(\mathbf{X}^\top\mathbf{y})^\top\mathbf{w} + \mathbf{y}^\top\mathbf{y}$ 并应用上述法则，得到

$$\nabla L(\mathbf{w}) = 2\mathbf{X}^\top \mathbf{X} \mathbf{w} - 2\mathbf{X}^\top \mathbf{y} = 2\mathbf{X}^\top (\mathbf{X}\mathbf{w} - \mathbf{y}).$$
:eqlabel:`eq_calculus-line-grad`

换言之，梯度的每个分量是 $\mathbf{X}$ 的对应特征列与残差向量 $\mathbf{r} = \mathbf{X}\mathbf{w} - \mathbf{y}$ 的点积的两倍；在最优值 $\nabla L(\mathbf{w}^*) = \mathbf{0}$ 处，预测误差与每个特征都正交。

## The Chain Rule
:label:`subsec_calculus-chain-rule`

深度网络组合许多嵌套的层 $y = f_L(f_{L-1}(\cdots f_1(\mathbf{x})\cdots))$；对复合函数求导而不展开它们，靠的是*链式法则*。

对标量函数 $z = f(u)$ 与 $u = g(x)$，变化率相乘：$\frac{dz}{dx} = \frac{dz}{du}\frac{du}{dx}$。更一般地，若 $z = f(u_1, \ldots, u_m)$，其中每个 $u_j = g_j(x_1, \ldots, x_n)$，则变化率沿每条路径 $x_i \to u_j \to z$ 相乘，并在所有并行路径上求和：

$$\frac{\partial z}{\partial x_i} = \sum_{j=1}^m \frac{\partial z}{\partial u_j} \frac{\partial u_j}{\partial x_i} \quad \Longrightarrow \quad \nabla_{\mathbf{x}} z = \mathbf{J}^\top \nabla_{\mathbf{u}} z,$$

其中 $\mathbf{J} \in \mathbb{R}^{m \times n}$ 是 $\mathbf{u}$ 关于 $\mathbf{x}$ 的*雅可比矩阵*，条目为 $J_{ji} = \frac{\partial u_j}{\partial x_i}$。对仿射映射 $\mathbf{u} = \mathbf{A}\mathbf{x} - \mathbf{y}$，雅可比就是 $\mathbf{J} = \mathbf{A}$。

一个小例子值得手工演算。设 $z = u^2 + v$，其中 $u = x_1 x_2$、$v = x_2^2$，在 $(x_1, x_2) = (1, 2)$ 处求值。输入 $x_2$ 沿两条路径到达 $z$：一条经过 $u$，一条经过 $v$（:numref:`fig_calc_chain_paths`）。每条路径贡献其局部导数的乘积，两个贡献相加：$\partial z / \partial x_2 = 4 \cdot 1 + 1 \cdot 4 = 8$。

![$z = u^2 + v$（其中 $u = x_1 x_2$、$v = x_2^2$）在 $(x_1, x_2) = (1, 2)$ 处的链式法则。每个方框显示一个变量的值（黑色）和 $z$ 对它的导数（红色），每条红色箭头携带一个局部导数。导数沿路径相乘，在路径汇合处相加，例如在 $x_2$ 处。](../img/calculus-parallel-dag.svg)
:label:`fig_calc_chain_paths`

把线形损失 $L(\mathbf{w}) = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ 分解为两个阶段：(1) 内层残差 $\mathbf{r} = \mathbf{X}\mathbf{w} - \mathbf{y}$，雅可比为 $\mathbf{J} = \mathbf{X}$；(2) 外层平方范数 $L = \|\mathbf{r}\|^2$，梯度为 $\nabla_{\mathbf{r}} L = 2\mathbf{r}$。多变量链式法则用两次传递恢复出 $\nabla_{\mathbf{w}} L = \mathbf{X}^\top(2\mathbf{r})$：

```{.python .input #calculus-functions-of-many-variables}
r = X @ w - y    # forward: errors, from which the loss is r @ r
grad_r = 2 * r   # backward: gradient of the loss with respect to r
X.T @ grad_r     # backward: gradient with respect to w
```

*前向传播*计算 $\mathbf{r} = \mathbf{X}\mathbf{w} - \mathbf{y}$ 与 $L = \mathbf{r}^\top\mathbf{r}$；*反向传播*（*backpropagation*）把 $2\mathbf{r}$ 乘以 $\mathbf{X}^\top$，以约一次前向求值的代价计算出关于所有参数的精确梯度。在 :numref:`sec_autograd` 中，我们将把这个机械的反向传播交给框架的自动微分引擎。

## Summary

导数 $f'(x) = \lim_{h \to 0} \frac{f(x+h) - f(x)}{h}$ 给出切线的斜率和局部线性近似 $f(x+h) \approx f(x) + f'(x)h$。对 $f: \mathbb{R}^n \to \mathbb{R}$，梯度 $\nabla_{\mathbf{x}} f(\mathbf{x})$ 汇集全部偏导数，满足 $f(\mathbf{x}+\mathbf{h}) \approx f(\mathbf{x}) + \nabla f(\mathbf{x})^\top \mathbf{h}$，并指向最陡上升方向（垂直于水平集），由此引出梯度下降 $\mathbf{w} \leftarrow \mathbf{w} - \eta \nabla L(\mathbf{w})$。与需要 $O(n)$ 次求值、且因灾难性抵消损失精度（约 $\sqrt{\epsilon}$）的有限差分不同，多变量链式法则 $\nabla_{\mathbf{x}} z = \mathbf{J}^\top \nabla_{\mathbf{u}} z$ 在单次反向传播中把精确梯度从损失一路传播到所有参数（*反向传播*）。

## Exercises

1. **Differentiating $x^x$ when both base and exponent vary.** For $x > 0$, consider the function $f(x) = x^x$, in which $x$ appears in both the base and the exponent.
    1. Explain why applying the power rule alone (treating the exponent as constant to get $x \cdot x^{x-1} = x^x$) and applying the exponential rule alone (treating the base as constant to get $x^x \log x$) are both incorrect.
    1. Rewrite $x^x = e^{x \log x}$ and apply the chain rule and product rule to find $f'(x)$. Notice that the true derivative is the *sum* of the two naive answers from Part 1; explain why this happens using the two-variable chain rule applied to $g(u, v) = u^v$ along $u = x, v = x$.

1. **Why squared error yields the mean and absolute error yields the median.** Suppose a single-parameter model predicts the constant value $w \in \mathbb{R}$ for $n$ training examples with scalar labels $y_1, \ldots, y_n$.
    1. Differentiate the sum of squared errors $L_2(w) = \sum_{i=1}^n (w - y_i)^2$ with respect to $w$, set the derivative to zero, and prove that the unique minimizer is the sample *mean* $w^* = \frac{1}{n}\sum_{i=1}^n y_i$.
    1. 现在考虑绝对误差之和 $L_1(w) = \sum_{i=1}^n |w - y_i|$。证明在任一不等于标签 $y_i$ 的点 $w$ 处，导数 $L_1'(w)$ 等于严格小于 $w$ 的标签个数减去严格大于 $w$ 的标签个数。$L_1'(w)$ 在哪些 $w$ 值处不存在？由此得出结论：$L_1(w)$ 被 $\{y_1, \ldots, y_n\}$ 的任一样本*中位数*最小化。
    1. 对四个标签 $\{1, 1, 0, 10\}$，计算 $L_2$ 极小点（均值）与 $L_1$ 极小点（中位数）。若离群标签 $10$ 被污染为 $100$，两个极小点各发生什么变化？

1. **Gradient of the Euclidean norm.** 对任意非零向量 $\mathbf{x} \neq \mathbf{0}$，计算未平方的欧氏范数 $f(\mathbf{x}) = \|\mathbf{x}\|_2 = \sqrt{\sum_{i=1}^n x_i^2}$ 的梯度 $\nabla_{\mathbf{x}} f(\mathbf{x})$，并验证在其存在的每一点处 $\|\nabla_{\mathbf{x}} f(\mathbf{x})\|_2 = 1$。在原点 $\mathbf{x} = \mathbf{0}$ 处梯度发生了什么，为什么？

1. **Step-size stability of gradient descent.** 考虑用梯度下降更新 $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta \nabla f(\mathbf{x}_k)$（学习率 $\eta > 0$）来最小化各向同性的二次碗 $f(\mathbf{x}) = \|\mathbf{x}\|_2^2$。
    1. 从 $\mathbf{x}_0 = (1, 1)^\top$ 出发，对三种学习率 $\eta = 0.1$、$\eta = 1.0$、$\eta = 2.0$，分别计算一步后的 $\mathbf{x}_1$ 与新的目标值 $f(\mathbf{x}_1)$。
    1. 用 $\mathbf{x}_k$ 与 $\eta$ 写出 $\mathbf{x}_{k+1}$ 的闭式表达。对哪些学习率 $\eta > 0$，梯度下降一步能从任意非零起点 $\mathbf{x}_k \neq \mathbf{0}$ 严格降低 $f(\mathbf{x})$？哪个特殊的 $\eta$ 值能一步直接跳到全局极小点 $\mathbf{x}^* = \mathbf{0}$？当 $\eta > 1$ 时会发生什么？
    1. 刻画梯度下降一步后参数向量不变（$\mathbf{x}_{k+1} = \mathbf{x}_k$）的驻点 $\mathbf{x}$——既对 $f(\mathbf{x}) = \|\mathbf{x}\|_2^2$，也对一般可微目标 $f$。

1. [code] **Central differences versus forward differences.** ● 本节分析的单侧*前向差分* $\frac{f(x+h) - f(x)}{h}$ 的截断误差为 $O(h)$。对称的*中心差分*

   $$\frac{f(x+h) - f(x-h)}{2h}$$

   在 $x+h$ 与 $x-h$ 两处求值 $f$，使 $O(h)$ 的二次项相互抵消。写出 `quotient_error` 的中心差分版本，并在我们的对数步长网格上以 `float64` 求值：
    1. 对 $w = 1$ 处的二次损失 $L(w) = 3w^2 - 4w + 2`，在同一组 log–log 坐标轴上画出前向差分与中心差分的误差曲线。为什么在二次函数上，即使 $h = 10^{-1}$ 很大，中心差分的误差也直接降到机器精度（约 $10^{-16}$）？
    1. 现在在非二次函数 $f(x) = e^x$（在 $x = 0$ 处，$f'(0) = 1$）上重复这一比较。比较中心差分曲线在大 $h$ 处截断段的斜率与斜率为 1 的前向差分段，指出每种方法的最优步长 $h^*$ 与可达到的最小误差，并利用泰勒展开 $e^{\pm h} = 1 \pm h + \frac{h^2}{2} \pm \frac{h^3}{6} + \cdots$ 解释二者。

1. [code] **Gradient checking in `float64` versus `float32`.** ● 尽管有限差分对训练而言太慢，中心有限差分却是单元测试手推梯度或自定义核函数梯度的黄金标准。
    1. 编写函数 `central_gradient(f, x, h=1e-5)`，用中心差分估计 $f: \mathbb{R}^n \to \mathbb{R}$ 的 $\nabla f(\mathbf{x})$。在 `float64` 下，用它在随机*非对称* $5 \times 5$ 矩阵 $\mathbf{A}$ 和随机向量 $\mathbf{x} \in \mathbb{R}^5$ 上检验二次型梯度恒等式 $\nabla_{\mathbf{x}}(\mathbf{x}^\top \mathbf{A} \mathbf{x}) = (\mathbf{A} + \mathbf{A}^\top)\mathbf{x}$，并报告五个坐标上的最大相对误差。
    1. 现在用*有 bug 的*公式 $2\mathbf{A}\mathbf{x}$（忘记 $\mathbf{A}$ 不对称时的常见错误）重复同一检验。此时相对误差有多大？
    1. 最后，用框架张量在 32 位 `float32` 下、对 $h \in \{10^{-1}, 10^{-2}, \ldots, 10^{-6}\}$ 重复正确公式 $(\mathbf{A} + \mathbf{A}^\top)\mathbf{x}$ 的检验。哪个 $h$ 在 `float32` 下达到最小相对误差？它为何不同于前向差分的最优值 $h^* \approx 10^{-4}$？在 `float32` 下，哪个相对误差阈值能干净地区分正确与有 bug 的梯度实现？

:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/32)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/33)
:end_tab:

:begin_tab:`tensorflow`
[Discussions](https://d2l.discourse.group/t/197)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/17969)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §1.4]{.kicker}

Differential Calculus: Derivatives, Gradients, Jacobians, and the Chain Rule<br>**局部线性近似 · 切线斜率 · 最陡下降 · 计算图 · 有限差分的极限**
:::
:::

::: {.slide title="Why Calculus Drives Learning: The Compass of Optimization"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **平滑代理替代平坦的 0–1 准确率：** 阶跃式误差几乎处处斜率为零；平滑损失（交叉熵、MSE）提供局部切线 $f(x+h) \approx f(x) + f'(x)h$。
- **一个梯度 vs. $d+1$ 次盲探：** 逐个扰动 $d = 10^9$ 个权重需要 $10^9$ 次前向传播，而 $\nabla_{\mathbf{w}}\mathcal{L}$ 在一次反向传播中指出全部 $d$ 个坐标的上坡方向。
:::

::: {.col .fig .big}
@fig:calculus-surrogate-vs-step
:::
:::
:::

::: {.slide title="From Secant Slopes to the Derivative"}
[单变量微积分]{.kicker}

::: {.cols .vc}
::: {.col}
- **导数** $f'(x)$ 是瞬时变化率——$(x, f(x))$ 与 $(x+h, f(x+h))$ 之间**割线斜率**在 $h \to 0$ 时的极限：
  $$f'(x) = \lim_{h \to 0} \frac{f(x+h) - f(x)}{h}$$
- 在 $w = 1$ 处的 $L(w) = 3w^2 - 4w + 2$ 上，展开 $L(1+h) = 1 + 2h + 3h^2$ 给出 $\frac{L(1+h)-L(1)}{h} = 2 + 3h \to 2$：

@calculus-derivatives-and-differentiation-2
:::

::: {.col .fig}
@fig:calculus-secant-tangent
:::
:::
:::

::: {.slide title="Visualizing the Tangent Line as a Local Linear Approximation"}
[局部线性]{.kicker}

::: {.cols .vc}
::: {.col}
- **在 $a$ 处的一阶泰勒展开：**
  $$f(x) \approx f(a) + f'(a)(x - a)$$
  在 $w = 1$（$L(1) = 1$、$L'(1) = 2$）处，切线为 $T(w) = 1 + 2(w - 1) = 2w - 1$。
- **局部线性为何支撑梯度下降：** 对小步 $\Delta w = -\eta L'(w)$（学习率 $\eta > 0$）：
  $$L\big(w - \eta L'(w)\big) \approx L(w) - \eta \big[L'(w)\big]^2 < L(w)$$
- 从 $w = 1$ 出发、$\eta = 0.1$ 的一步给出 $w = 1 - 0.1(2) = 0.8$，把 $L$ 从 $1.0$ 降到 $0.72$（切线预测：$0.60$）。令 $L'(w^*) = 6w^* - 4 = 0$ 定位全局极小点 $w^* = 2/3$。
:::

::: {.col .fig .big}
@!calculus-visualization-utilities-5
:::
:::
:::

::: {.slide title="Elementary Differentiation Rules and the Product Rule"}
[解析求导]{.kicker}

::: {.cols .vc}
::: {.col}
| 函数 | 导数 $\frac{d}{dx}$ | 法则 | 公式 |
| :--- | :--- | :--- | :--- |
| 常数 $C$ | $0$ | **线性** | $(\alpha u + \beta v)' = \alpha u' + \beta v'$ |
| 幂 $x^n$ | $n x^{n-1}$ | **乘积** | $(u\,v)' = u'v + u\,v'$ |
| 指数 $e^x$ | $e^x$ | **商** | $(u/v)' = (u'v - u\,v')/v^2$ |
| 对数 $\ln x$ | $1/x$ | **$3w^2 - 4w + 2$** | $3(2w) - 4(1) = 6w - 4$ |

- **乘积法则的几何：** 把矩形 $f(x)g(x)$ 扩大 $h$，会增加两条带子 $g(x)f'(x)h + f(x)g'(x)h` 以及一个 $O(h^2)$ 的角，后者在 $h \to 0$ 时消失。
:::

::: {.col .fig}
@fig:calculus-product-rule
:::
:::
:::

::: {.slide title="Partial Derivatives: Slicing a Multivariate Surface"}
[多变量微积分]{.kicker}

::: {.cols .vc}
::: {.col}
- 对 $f: \mathbb{R}^n \to \mathbb{R}$，**偏导数** $\frac{\partial f}{\partial x_i}$ 固定除 $x_i$ 之外的所有坐标，度量一条一维切片的斜率：
  $$\frac{\partial f}{\partial x_i} = \lim_{h \to 0} \frac{f(x_1, \ldots, x_i + h, \ldots, x_n) - f(x_1, \ldots, x_n)}{h}$$
- 在我们的线形损失 $L(w_1, w_2) = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2` 上、$\mathbf{w} = (1, 0)$ 处，切片给出 $L(w_1, 0) = 3w_1^2 - 4w_1 + 2$ 与 $L(1, w_2) = 5w_2^2 + 4w_2 + 1`，因此 $\frac{\partial L}{\partial w_1} = 2$、$\frac{\partial L}{\partial w_2} = 4$：

@calculus-partial-derivatives-2
:::

::: {.col .fig}
@fig:calculus-partial-slices
:::
:::
:::

::: {.slide title="The Gradient Vector: Steepest Ascent, Descent, and Level Curves"}
[梯度几何]{.kicker}

::: {.cols .vc}
::: {.col}
- 把全部 $n$ 个偏导数堆叠起来即构成**梯度** $\nabla_{\mathbf{x}} f(\mathbf{x}) = \big[\frac{\partial f}{\partial x_1}, \ldots, \frac{\partial f}{\partial x_n}\big]^\top \in \mathbb{R}^n$。
- 由柯西–施瓦茨不等式，沿与 $\nabla f(\mathbf{x})$ 夹角为 $\theta$ 的单位向量 $\mathbf{u}$ 的方向变化率为 $D_{\mathbf{u}} f(\mathbf{x}) = \nabla f(\mathbf{x})^\top \mathbf{u} = \|\nabla f(\mathbf{x})\|_2 \cos\theta$：
  - **最陡上升（$\theta = 0^\circ$）：** $\nabla f(\mathbf{x})$ 直指上坡。
  - **最陡下降（$\theta = 180^\circ$）：** $-\nabla f(\mathbf{x})$ 直指下坡。
  - **正交于水平曲线（$\theta = 90^\circ$）：** 沿等值线 $f(\mathbf{x}) = c$ 有 $D_{\mathbf{u}} f = 0$。
:::

::: {.col .fig}
@fig:calculus-gradient-field
:::
:::
:::

::: {.slide title="Multivariate Linear Approximation and the Gradient Descent Step"}
[一阶优化]{.kicker}

同时扰动全部 $n$ 个坐标 $\boldsymbol{\epsilon} \in \mathbb{R}^n$，把每个轴上的线性变化加总起来：

$$f(\mathbf{x} + \boldsymbol{\epsilon}) \approx f(\mathbf{x}) + \nabla_{\mathbf{x}} f(\mathbf{x})^\top \boldsymbol{\epsilon}$$

::: {.cols}
::: {.col}
- **保证局部下降：** 取梯度下降步 $\boldsymbol{\epsilon} = -\eta \nabla_{\mathbf{x}} f(\mathbf{x})$（学习率 $\eta > 0$ 足够小）得到：
  $$f\big(\mathbf{x} - \eta \nabla_{\mathbf{x}} f(\mathbf{x})\big) \approx f(\mathbf{x}) - \eta \big\|\nabla_{\mathbf{x}} f(\mathbf{x})\big\|_2^2 \le f(\mathbf{x})$$
- 只要 $\nabla_{\mathbf{x}} f(\mathbf{x}) \neq \mathbf{0}$ 且 $\eta$ 小到线性近似成立，每一步都严格降低 $f$。
:::

::: {.col}
- **梯度下降为何锯齿前进：** 在我们的线形模型上、$\mathbf{w}_0 = [1, 0]^\top$ 处，$\nabla L(\mathbf{w}_0) = [2, 4]^\top$。取 $\eta = 0.1$ 的一步更新为：
  $$\mathbf{w}_1 = \begin{bmatrix} 1 \\ 0 \end{bmatrix} - 0.1 \begin{bmatrix} 2 \\ 4 \end{bmatrix} = \begin{bmatrix} 0.8 \\ -0.4 \end{bmatrix}, \quad L(\mathbf{w}_1) = 0.40 < 1.0$$
- 由于 $-\nabla L$ 垂直于*椭圆*等值线而非直指中心 $\mathbf{w}^* = [7/6, -1/2]^\top$，轨迹便沿山谷锯齿下行。
:::
:::
:::

::: {.slide title="The Multivariate Chain Rule and Computation DAGs"}
[复合与 DAG]{.kicker}

::: {.cols .vc}
::: {.col}
- **单路径链式法则：** 当 $z = f(u)$、$u = g(x)$ 时，局部敏感度沿边序列 $x \to u \to z$ 相乘：
  $$\frac{dz}{dx} = \frac{dz}{du}\frac{du}{dx}$$
- **DAG 上的多变量链式法则：** 当 $y = f(\mathbf{u})$ 依赖中间节点 $u_1, \ldots, u_m$，而每个 $u_i = g_i(\mathbf{x})$ 依赖输入 $x_1, \ldots, x_n$ 时：
  $$\frac{\partial y}{\partial x_j} = \sum_{i=1}^m \frac{\partial y}{\partial u_i} \frac{\partial u_i}{\partial x_j} \quad \Longleftrightarrow \quad \nabla_{\mathbf{x}} y = \mathbf{J}^\top \nabla_{\mathbf{u}} y$$
- **图规则：** 沿从 $x_j$ 到 $y$ 的每条有向路径把边权（局部导数）相乘，然后**对所有并行路径求和**。
:::

::: {.col .fig .big}
@fig:calculus-chain-graph
:::
:::
:::

::: {.slide title="Worked Example: Summing Parallel Paths on a Computation DAG"}
[多变量链式法则实战]{.kicker}

::: {.cols .vc}
::: {.col}
对 $z = u^2 + v$（其中 $u = x_1 x_2$、$v = x_2^2$）在 $(x_1, x_2) = (1, 2)$ 处：

- **前向（蓝色）：** $u = 2,\; v = 4 \implies z = 2^2 + 4 = 8$。
- **反向（红色）：** 上游伴随值为 $\frac{\partial z}{\partial u} = 2u = 4$ 与 $\frac{\partial z}{\partial v} = 1$：
  $$\frac{\partial z}{\partial x_1} = 4 \cdot 2 = 8, \quad \frac{\partial z}{\partial x_2} = 4(1) + 1(4) = 8$$
- 复用 $\frac{\partial z}{\partial u} = 4$ 避免了对 $z(x_1, x_2)$ 的符号展开。
:::

::: {.col .fig}
@fig:calculus-parallel-dag
:::
:::
:::

::: {.slide title="Matrix Calculus Identities and Vector-Valued Jacobians"}
[向量与矩阵微积分]{.kicker}

| 表达式 | 函数 $f(\mathbf{x})$ | 梯度 / 雅可比 | 深度学习应用 |
| :--- | :--- | :--- | :--- |
| **线性形式** | $\mathbf{a}^\top \mathbf{x}$ | $\nabla_{\mathbf{x}}(\mathbf{a}^\top \mathbf{x}) = \mathbf{a}$ | 线性神经元 $\mathbf{w}^\top \mathbf{x} + b$ |
| **二次型** | $\mathbf{x}^\top \mathbf{A} \mathbf{x}$ | $\nabla_{\mathbf{x}}(\mathbf{x}^\top \mathbf{A} \mathbf{x}) = (\mathbf{A} + \mathbf{A}^\top)\mathbf{x}$ | Hessian 项（$\mathbf{A} = \mathbf{A}^\top$ 时为 $2\mathbf{A}\mathbf{x}$） |
| **平方 $L_2$ 范数** | $\|\mathbf{x}\|_2^2 = \mathbf{x}^\top \mathbf{x}$ | $\nabla_{\mathbf{x}}\|\mathbf{x}\|_2^2 = 2\mathbf{x}$ | 权重衰减与 MSE 残差 |
| **最小二乘** | $\|\mathbf{X}\mathbf{w} - \mathbf{y}\|_2^2$ | $\nabla_{\mathbf{w}} L = 2\mathbf{X}^\top(\mathbf{X}\mathbf{w} - \mathbf{y})$ | 线性回归批量梯度 |
| **向量映射** | $\mathbf{f}: \mathbb{R}^n \to \mathbb{R}^m$ | $\mathbf{J}_{\mathbf{f}}(\mathbf{x}) \in \mathbb{R}^{m \times n},\; (\mathbf{J}_{\mathbf{f}})_{ij} = \frac{\partial f_i}{\partial x_j}$ | 层间链接：$\mathbf{J}_{\mathbf{f} \circ \mathbf{g}} = \mathbf{J}_{\mathbf{f}}\mathbf{J}_{\mathbf{g}}$ |

::: {.d2l-note}
对任意仿射映射 $\mathbf{u} = \mathbf{A}\mathbf{x} + \mathbf{b}$，$\mathbf{J}_{\mathbf{u}}(\mathbf{x}) = \mathbf{A}$，因此把 $\nabla_{\mathbf{u}} y` 向后传播只需乘以 `$\mathbf{A}^\top$：$\nabla_{\mathbf{x}} y = \mathbf{A}^\top \nabla_{\mathbf{u}} y$。
:::
:::

::: {.slide title="From Chain Rule to Backpropagation: Vector–Jacobian Products"}
[前向与反向传播]{.kicker}

::: {.cols .vc}
::: {.col}
- **两阶段图（$\mathbf{w} \to \mathbf{r} \to L$）：** 前向计算 $\mathbf{r} = \mathbf{X}\mathbf{w} - \mathbf{y}$ 与 $L = \|\mathbf{r}\|_2^2$。
- **反向 VJP：** 以 $O(mn)$ FLOPs 把 $\nabla_{\mathbf{r}} L = 2\mathbf{r}$ 传播为 $\nabla_{\mathbf{w}} L = \mathbf{X}^\top (2\mathbf{r})$：

@calculus-functions-of-many-variables
:::

::: {.col .fig}
@fig:calculus-vjp-pipeline
:::
:::
:::

::: {.slide title="Why Not Just Use Numerical Finite Differences?"}
[数值 vs. 解析微分]{.kicker}

::: {.cols .vc}
::: {.col}
用 $f'(x) \approx \frac{f(x+h) - f(x)}{h}$ 作近似在深度学习中有**两个致命缺陷**：

1. **数值的 V 形曲线：**
   - **$h$ 太大：** 泰勒截断误差按 $O(h)$ 增长（中心差分为 $O(h^2)$）。
   - **$h$ 太小：** 相减近乎相等的浮点数 $f(x+h) - f(x)$ 会抹掉尾数位（**灾难性抵消**，误差 $\sim \epsilon / h`，把 `float32` 限制在约 4 位有效数字）。
2. **计算上 $O(d)$ 的爆炸：** 扰动 $d = 10^9$ 个权重每步需要 **$10^9 + 1$ 次前向传播**，而反向模式自动微分（§{sec_autograd}）只需**一次反向传播**。
:::

::: {.col .fig .big}
@!calculus-finite-differences-2
:::
:::
:::

::: {.slide title="Concept Check: Gradients, Level Curves, and the Chain Rule"}
[检验理解]{.kicker}

1. **梯度几何：** 在 $\mathbf{x} = (1, 2)$ 处 $\nabla f(\mathbf{x}) = [3, -4]^\top`。**最陡下降**的单位向量 $\mathbf{u}^*$、变化率 $D_{\mathbf{u}^*} f(\mathbf{x})$ 以及与水平曲线相切的向量分别是什么？
2. **矩阵微积分陷阱：** 对非对称的 $\mathbf{A} = [[1, 2], [0, 1]]$ 与 $\mathbf{x} = [1, 1]^\top$，$\nabla_{\mathbf{x}}(\mathbf{x}^\top \mathbf{A} \mathbf{x})` 是什么？为什么 $2\mathbf{A}\mathbf{x}$ 是错的？
3. **扩展到深度网络：** 对 $d = 10^8$ 个参数，中心差分每步需要多少次前向传播？反向传播呢？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. $\|\nabla f\|_2 = 5 \implies \mathbf{u}^* = \mathbf{[-3/5,\, 4/5]^\top}$，变化率为 $-\|\nabla f\|_2 = \mathbf{-5}$。切向量为 $\mathbf{[4, 3]^\top}$（$3(4) - 4(3) = 0$）。
2. $\nabla_{\mathbf{x}}(\mathbf{x}^\top \mathbf{A} \mathbf{x}) = (\mathbf{A} + \mathbf{A}^\top)\mathbf{x} = \mathbf{[4, 4]^\top}$（由于 $\mathbf{A} \neq \mathbf{A}^\top$，$2\mathbf{A}\mathbf{x} = [6, 2]^\top$ 漏掉了转置的乘积法则项）。
3. 中心差分需要 **$2d = 2 \times 10^8$ 次前向传播**；反向传播只需 **1 次前向 + 1 次反向**（约等于 $2\text{--}3$ 次前向传播的开销）。
:::
:::

::: {.slide title="Summary: Calculus Objects, Shapes, Geometry, and Optimization Roles"}
[要点回顾]{.kicker}

| 微积分对象 | 公式 | 形状 | 几何意义 | 深度学习角色 |
| :--- | :--- | :--- | :--- | :--- |
| **导数** $f'(x)$ | $\lim_{h \to 0} \frac{f(x+h)-f(x)}{h}$ | `()` | 在 $x$ 处的切线斜率 | 一维线性近似 $f(x+h) \approx f(x) + f'(x)h$ |
| **偏导数** $\frac{\partial f}{\partial x_i}$ | 固定 $x_{j \neq i}$ 时的导数 | `()` | 轴 $i$ 切片的斜率 | 损失对单个权重 $w_i$ 的敏感度 |
| **梯度** $\nabla_{\mathbf{x}} f(\mathbf{x})$ | $[\partial f/\partial x_1, \ldots, \partial f/\partial x_n]^\top$ | **`(n,)`** | 指向上坡、垂直于等值线 | 下降步 $\mathbf{w} \leftarrow \mathbf{w} - \eta \nabla_{\mathbf{w}}\mathcal{L}$ |
| **雅可比** $\mathbf{J}_{\mathbf{f}}(\mathbf{x})$ | $(\mathbf{J}_{\mathbf{f}})_{ij} = \partial f_i / \partial x_j$ | **`(m, n)`** | 局部线性映射 $\mathbf{J}\mathbf{h}$ | 层间敏感度矩阵 |
| **链式法则（VJP）** | $\nabla_{\mathbf{x}} y = \mathbf{J}_{\mathbf{u}}(\mathbf{x})^\top \nabla_{\mathbf{u}} y$ | `(n,)` | 对全部 DAG 路径求和 | 反向模式反向传播（§{sec_autograd}） |
| **有限差分** | $\frac{f(x+h)-f(x-h)}{2h}$ | $2d$ 次求值 | $[x-h, x+h]$ 上的割线斜率 | `float64` 下的单元测试梯度检查 |
:::

