# 景观与梯度下降
:label:`sec_gd`

在动量、自适应预条件或学习率调度这些差异之下，所有标准深度学习优化器迭代的都是同一个基本操作：评估损失梯度并沿反方向迈步。为什么这一步在某些目标函数上进展迅速、在另一些上却寸步难行？为什么学习率超过某个阈值后会突然发散？

一个具有 $d$ 个参数的网络定义了参数向量 $\mathbf{x}$ 上的 $d$ 维经验风险 $f: \mathbb{R}^d \to \mathbb{R}$。泛化最终取决于未见数据上的期望风险（:numref:`subsec_empirical-risk-and-risk`），但优化算法的主要任务是把经验目标 $f(\mathbf{x})$ 尽可能快、尽可能可靠地降下来。传统非凸优化论述常强调困在糟糕局部极小值的危险。然而在高度维神经网络中，另外两个几何特征主导了训练动态：**病态**（各方向曲率差异巨大）与**鞍点**。

在本节中，我们先在一个病态的二维二次山谷上分析梯度下降，以建立曲率、最大稳定学习率与迭代次数之间的精确关系。接着我们考察高维损失景观中的临界点、鞍点与平台区，证明光滑函数的一般下降保证，说明学习率如何按尖锐度在局部极小值之间做出选择（由此引出神经网络训练中的*稳定边缘*），并引入*预条件*作为病态的补救。

```{.python .input #gd-one-dimensional-gradient-descent-1}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #gd-one-dimensional-gradient-descent-1}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #gd-one-dimensional-gradient-descent-5}
%%tab jax
import functools
```

## 优化景观与条件数
:label:`sec_optimization-intro`

为了分离不均匀曲率的影响，考虑二维二次目标

$$f(\mathbf{x}) = 0.1 x_1^2 + 2 x_2^2,$$
:eqlabel:`eq_opt-intro-valley`

其唯一最小值位于原点。沿平轴 $x_1$ 的二阶导数（曲率）为 $\lambda_1 = 0.2$，沿陡轴 $x_2$ 为 $\lambda_2 = 4$，产生拉长的椭圆等值线，构成一条窄谷。

学习率为 $\eta > 0$ 的梯度下降按 $\mathbf{x} \leftarrow \mathbf{x} - \eta \nabla f(\mathbf{x})$ 更新迭代。由于 $\nabla f(\mathbf{x}) = (0.2 x_1, 4 x_2)$，两个坐标解耦并在每步乘法式演化：

$$
\begin{aligned}
x_1 &\leftarrow (1 - 0.2\eta)\, x_1, \\
x_2 &\leftarrow (1 - 4\eta)\, x_2.
\end{aligned}
$$

每个坐标都对 $\eta$ 施加相互竞争的约束：

* **稳定上限（陡方向）：** 陡坐标 $x_2$ 收敛当且仅当 $|1 - 4\eta| < 1$，由此给出硬性稳定上限 $\eta < 0.5$。
* **收敛速度（平方向）：** 对任何稳定步长 $\eta < 0.5$，平方向收缩因子满足 $1 - 0.2\eta > 0.9$，意味着每步只消除 $x_1$ 方向剩余误差不到 $10\%$。

We save the valley objective `f_valley`, its gradient `valley_grad`, a two-dimensional trajectory runner `train_2d` starting from $(-5, -2)$, and the plain gradient descent step `gd_2d` in `d2l` so that subsequent sections can benchmark every optimizer on the exact same surface.

```{.python .input #gd-multivariate-gradient-descent-4}
%%tab pytorch, jax
VALLEY_CURVATURES = (0.2, 4.0)  #@save
h1, h2 = VALLEY_CURVATURES  # Curvatures of the valley along x1 and x2

def f_valley(x1, x2):  #@save
    """The ill-conditioned quadratic valley h1/2 x1^2 + h2/2 x2^2, with
    (h1, h2) = VALLEY_CURVATURES."""
    h1, h2 = VALLEY_CURVATURES
    return h1 / 2 * x1 ** 2 + h2 / 2 * x2 ** 2

def valley_grad(x1, x2):  #@save
    """Gradient of f_valley."""
    h1, h2 = VALLEY_CURVATURES
    return h1 * x1, h2 * x2

def train_2d(trainer, f_grad, steps=20, **hparams):  #@save
    """Run a 2D update rule from (-5, -2) and return the iterates."""
    x1, x2, s1, s2 = -5, -2, 0, 0  # s1, s2: state of stateful optimizers
    results = [(x1, x2)]
    for _ in range(steps):
        x1, x2, s1, s2 = trainer(x1, x2, s1, s2, f_grad, **hparams)
        results.append((x1, x2))
    print(f'step {steps}, x1: {float(x1):f}, x2: {float(x2):f}')
    return results

def gd_2d(x1, x2, s1, s2, f_grad, eta):  #@save
    """One step of gradient descent in 2D; the state stays zero."""
    g1, g2 = f_grad(x1, x2)
    return x1 - eta * g1, x2 - eta * g2, 0, 0
```

At $\eta = 0.45$, just below the stability ceiling, the steep multiplier is $1 - 4(0.45) = -0.8$, so $x_2$ overshoots the valley floor and flips sign on every step while shrinking by $20\%$ in magnitude. Meanwhile, the flat multiplier is $1 - 0.2(0.45) = 0.91$, so after $30$ steps from $(-5, -2)$ the flat coordinate still remains near $-5 \times 0.91^{30} \approx -0.3$.

```{.python .input #optimization-intro-an-ill-conditioned-valley}
%%tab pytorch, jax
h = np.array([0.2, 4.0])  # Curvatures h1, h2 along x1 and x2

def gd_valley(eta, steps, x0=(-5.0, -2.0)):
    """Gradient descent on the valley; returns all iterates."""
    xs = [np.array(x0)]
    for _ in range(steps):
        xs.append(xs[-1] - eta * h * xs[-1])  # The gradient is h * x
    return np.stack(xs)

xs = gd_valley(0.45, steps=30)
d2l.plot(np.arange(31), [xs[:, 0], xs[:, 1]], 'step', 'coordinate',
         legend=['$x_1$', '$x_2$'])
```

Sweeping $\eta$ across $(0, 0.5]$ shows how the overall convergence time (measured by the number of steps required to bring both coordinates within $1\%$ of their initial distance from the origin) depends on balancing these two factors:

```{.python .input #optimization-intro-an-ill-conditioned-valley-1}
%%tab pytorch, jax
print('  eta   factor x1   factor x2   steps to 1%')
for eta in [0.1, 0.2, 0.3, 0.4, 0.45, 2 / 4.2, 0.49, 0.5]:
    xs = gd_valley(eta, steps=1000)
    done = np.all(np.abs(xs) <= 0.01 * np.abs(xs[0]), axis=1)
    steps = int(np.argmax(done)) if done.any() else 'never'
    print(f'{eta:5.3f}   {1 - 0.2 * eta:9.3f}   {1 - 4 * eta:9.3f}   '
          f'{steps:>11}')
```

最优步长使平方向与陡方向的收缩因子大小相等，$1 - 0.2\eta = -(1 - 4\eta)$，给出 $\eta^\star = 2 / 4.2 \approx 0.476$，此时两个因子的绝对值都是 $0.905$，收敛到 $1\%$ 需要 $47$ 步。注意稳定阈值附近的不对称性：略低于 $\eta^\star$ 到 $\eta = 0.45$ 只多花两步（$49$ 步），而略高到 $\eta = 0.49$ 则使步数翻倍多（$113$ 步）。

这一分析立即推广到任何具有对称正定 Hessian $\mathbf{H} \succ \mathbf{0}$ 的 $d$ 维正定二次目标 $f(\mathbf{x}) = \frac{1}{2} \mathbf{x}^\top \mathbf{H} \mathbf{x}$。把 $\mathbf{x} = \sum_{i=1}^d c_i \mathbf{v}_i$ 展开为 $\mathbf{H}$ 的标准正交特征基（$\mathbf{H}\mathbf{v}_i = \lambda_i \mathbf{v}_i$ 且 $0 < \lambda_{\min} = \lambda_1 \le \cdots \le \lambda_d = \lambda_{\max}$），梯度下降步沿每个特征向量解耦：

$$(\mathbf{I} - \eta\mathbf{H}) \sum_{i=1}^d c_i \mathbf{v}_i = \sum_{i=1}^d (1 - \eta\lambda_i)\, c_i \mathbf{v}_i.$$

稳定性要求对所有 $i$ 都有 $|1 - \eta\lambda_i| < 1$，由最大特征值决定：

$$\eta < \frac{2}{\lambda_{\max}}.$$

在此上限之下，沿最平坦特征向量 $\mathbf{v}_1$ 的进展只取决于**条件数**

$$\kappa = \frac{\lambda_{\max}}{\lambda_{\min}}.$$

把目标 $f$ 乘以常数 $c > 0$ 会把所有特征值放大 $c$ 倍、把稳定学习率除以 $c$，轨迹不变；无量纲比值 $\kappa$ 捕捉了曲面的内在几何难度。令极端收缩因子 $1 - \eta\lambda_{\min} = -(1 - \eta\lambda_{\max})$ 相等，得最优常学习率 $\eta^\star = 2 / (\lambda_{\min} + \lambda_{\max})$，最差每步收缩因子 $(\kappa - 1)/(\kappa + 1) \approx 1 - 2/\kappa$（:numref:`subsec_mdl-quadratic-model`）。因此把误差缩减一个因子 $\epsilon$ 需要

$$t \approx \frac{\kappa}{2} \log \frac{1}{\epsilon}$$

步。在我们的山谷上（$\kappa = 4 / 0.2 = 20$，$\epsilon = 0.01$），该公式预测 $10 \log 100 \approx 46$ 步，与上面观测的 $47$ 步吻合。由于 $t$ 随 $\kappa$ 线性增长，没有任何标量学习率能克服病态；加速收敛需要改变更新方向本身。

## 临界点、鞍点与平台区
:label:`subsec_opt-intro-saddles`

与凸二次碗不同，神经网络损失面是非凸的，拥有许多 $\nabla f(\mathbf{x}) = \mathbf{0}$ 的**临界点**，以及 $\|\nabla f(\mathbf{x})\|$ 微乎其微的**平台区**。对二阶可微函数 $f: \mathbb{R}^d \to \mathbb{R}$ 的任一点临界点，Hessian $\mathbf{H} = \nabla^2 f(\mathbf{x})$ 的特征值刻画局部几何：

* **局部极小值：** 全部 $d$ 个特征值严格为正（$\mathbf{H} \succ \mathbf{0}$）。
* **局部极大值：** 全部 $d$ 个特征值严格为负（$\mathbf{H} \prec \mathbf{0}$）。
* **鞍点：** $\mathbf{H}$ 同时有正特征值与负特征值，沿某些特征向量向上弯曲、沿另一些向下弯曲，如原点处的 $f(x, y) = x^2 - y^2$（:numref:`fig_mdl-opt-saddle`）。
* **退化临界点：** $\mathbf{H}$ 有零特征值且无异号特征值，更高阶导数决定该点是极值（如 $x^4$）还是拐点（如 $x^3$）。

在高维中，鞍点数远多于局部极小值。一个临界点成为局部极小值，要求 $d$ 个 Hessian 特征值全部为正；在简单的随机符号启发下，全部 $d$ 个特征值为正的概率是 $2^{-d}$（随机矩阵理论也确认，对称随机矩阵的特征值在基线损失很低之前均等地分布在零的两侧；见习题 :exref:`ex_optimization-intro-eigenvalues-symmetric-random-matrices`）。神经网络上 Hessian 的实测确认：高损失处的临界点绝大多数是带很多负特征值的鞍点，只有当损失降到很低时负特征值占比才趋近于零 :cite:`Dauphin.Pascanu.Gulcehre.ea.2014`。

关键在于，**严格鞍点**（至少有一个负特征值 $\lambda < 0$ 的临界点）并不会困住梯度下降。沿一个曲率 $-\mu < 0$ 的向下弯曲特征向量，每个梯度步把位移放大 $(1 + \eta\mu) > 1$。收敛进严格鞍点的初始化稳定流形测度为零，因此从随机初始化出发的梯度下降以概率一逃离 :cite:`Lee.Simchowitz.Jordan.ea.2016`。从距山脊 $\delta$ 处出发，沿不稳定方向到达距离 $1$ 需要 $\log(1/\delta)/\log(1 + \eta\mu) \approx \log(1/\delta)/(\eta\mu)$ 步——对 $\delta$ 是对数级，却与负曲率 $\mu$ 成反比。此外，即便 $\delta = 0$，小批量梯度噪声也会主动把迭代踢离山脊（习题 :exref:`ex_optimization-intro-saddle-escape-time`）。

![从 $x=4$ 最小化 $f(x)=\tanh x$ 时，尽管没有任何临界点，却在激活饱和的平台区停滞，$f'(4) \approx 0.0013$。](../img/mdl-opt-tanh-flat.svg)
:label:`fig_mdl-opt-tanh-flat`

相比之下，**平台区**可以在没有任何临界点的情况下出现——激活导数饱和时，例如 $x = 4$ 处的 $f(x) = \tanh(x)$（:numref:`fig_mdl-opt-tanh-flat`），那里 $f'(4) = 1 - \tanh^2(4) \approx 0.0013$，使 $\eta = 1$ 的梯度下降要花 $370$ 步才从 $x = 4$ 挪到 $x = 2$。在深度网络中，这类消失梯度（:numref:`sec_numerical_stability`）主要靠架构设计消除：不饱和激活（:numref:`subsec_activation-functions`）、归一化层（:numref:`sec_batch_norm`）与残差连接（:numref:`sec_resnet`），把病态留给了优化器这个中心挑战。

即便神经网络损失整体非凸（例如，把某层的 $d$ 个隐藏单元置换会得到 $d!$ 个损失相同、却平均坍缩成更高损失的单单元网络的参数向量；习题 :exref:`ex_optimization-intro-permutation-symmetric-minima`），任意迭代点周围的局部几何也由其 Hessian 谱主导。深度网络的实测谱呈现、近零处的大片特征值 bulk 加上少数大的正离群特征值 :cite:`Ghorbani.Krishnan.Xiao.2019`。最大特征值即所谓**尖锐度** $\lambda_{\max}$，封顶稳定学习率，而平坦 bulk 以 $\eta\lambda_i \ll 1$ 的速率进展，在高维重现窄谷瓶颈。

## 下降保证与极小值的稳定性
:label:`subsec_gd-local-minima`

在非二次目标上，曲率逐点变化。为什么 $2/\lambda_{\max}$ 规则仍主导步长稳定性？

由一阶泰勒展开 $f(\mathbf{x} + \boldsymbol{\epsilon}) \approx f(\mathbf{x}) + \boldsymbol{\epsilon}^\top \nabla f(\mathbf{x})$ 与 Cauchy–Schwarz 不等式，负梯度 $-\nabla f(\mathbf{x})$ 是最陡局部下降方向。要保证有限步 $\mathbf{x} - \eta \nabla f(\mathbf{x})$ 确实降低 $f$，设 $f$ 是 **$L$-光滑的**，即其梯度 $L$-Lipschitz 连续（单变量，$|f'(y) - f'(x)| \le L|y - x|$，或 $|f''(x)| \le L$）。沿步长 $\epsilon$ 积分斜率差，把 $f$ 上界为一个曲率为 $L$ 的相切抛物线：

$$
\begin{aligned}
f(x + \epsilon) - f(x) - \epsilon f'(x) &= \int_0^\epsilon \big(f'(x + s) - f'(x)\big)\, ds \\
&\leq \int_0^\epsilon L s \, ds = \frac{L}{2} \epsilon^2.
\end{aligned}
$$

代入梯度步 $\epsilon = -\eta f'(x)$（$d$ 维时为 $\boldsymbol{\epsilon} = -\eta \nabla f(\mathbf{x})$，其中 $\|\nabla^2 f(\mathbf{x})\|_2 \le L$；:numref:`subsec_mdl-gd-smoothness`），即得**下降引理**：

$$f(\mathbf{x} - \eta \nabla f(\mathbf{x})) \leq f(\mathbf{x}) - \eta \Big(1 - \frac{\eta L}{2}\Big) \|\nabla f(\mathbf{x})\|^2.$$
:eqlabel:`gd-guarantee`

只要 $0 < \eta < 2/L$，每个梯度步在任何非临界点都严格降低 $f$，最大保证单步下降 $\|\nabla f(\mathbf{x})\|^2 / (2L)$ 出现在 $\eta = 1/L$ 处。

现在反过来想：在具有不同曲率多个局部极小值的损失面上固定学习率 $\eta$。在曲率 $\lambda = f''(x^\star) > 0$ 的局部极小值 $x^\star$ 附近，一个梯度步把小位移 $x - x^\star$ 乘以 $1 - \eta\lambda$。于是：

* 若 $\lambda < 2/\eta$，则 $|1 - \eta\lambda| < 1$，该极小值**线性稳定**（吸引附近迭代）。
* 若 $\lambda > 2/\eta$，则 $1 - \eta\lambda < -1$，该极小值**不稳定**（排斥任何未恰好落在 $x^\star$ 上的迭代）。

因此，学习率 $\eta$ 按**尖锐度**而非深度过滤局部极小值：梯度下降只能收敛到满足 $\lambda_{\max} \le 2/\eta$ 的极小值。我们可以在 $f(x) = x\cos(0.15\pi x)$ 上直接观察这一选择，它有一个深而更尖锐的极小值（$x = 7.27$ 附近，$f'' \approx 1.81$）和一个更浅更平的极小值（$x = -1.83$ 附近，$f'' \approx 0.98$），见 :numref:`tab_gd-minima-factors` 的汇总。

:函数 $f(x) = x \cos(0.15\pi x)$ 的两个极小值处的曲率 $f''$ 与每步位移乘子 $1 - \eta f''$。
:label:`tab_gd-minima-factors`

| 极小值 | 曲率 $f''$ | $\eta = 0.5$ 时的乘子 | $\eta = 2$ 时的乘子 |
|:--|--:|--:|--:|
| 深（$x = 7.27$） | $1.81$ | $0.09$（稳定） | $-2.62$（不稳定） |
| 浅（$x = -1.83$） | $0.98$ | $0.51$（稳定） | $-0.96$（稳定） |

我们先定义一维梯度下降运行器 `gd` 与轨迹绘制器 `show_trace`：

```{.python .input #gd-one-dimensional-gradient-descent-3}
%%tab pytorch, jax
def gd(eta, f_grad, x=10.0, steps=10):
    """Gradient descent from x; returns all iterates."""
    xs = [x]
    for _ in range(steps):
        x = x - eta * f_grad(x)
        xs.append(float(x))
    return xs

def show_trace(f, *runs, legend=None):
    """Draw the iterates of one or more runs on the graph of f."""
    n = max(abs(x) for xs in runs for x in xs)
    grid = d2l.arange(-n, n, 0.01)
    d2l.plot([grid, *runs], [f(grid), *[[f(x) for x in xs] for xs in runs]],
             '$x$', '$f(x)$', legend=legend, fmts=['-', '-o', '-s'])
```

Next we define $f(x) = x\cos(0.15\pi x)$ along with its first derivative `f_cos_grad` and second derivative `f_cos_hess`:

```{.python .input #gd-local-minima-1}
%%tab pytorch, jax
c = d2l.tensor(0.15 * np.pi)

def f_cos(x):  # Objective function
    return x * d2l.cos(c * x)

def f_cos_grad(x):  # Its derivative
    return d2l.cos(c * x) - c * x * d2l.sin(c * x)

def f_cos_hess(x):  # Its second derivative
    return -2 * c * d2l.sin(c * x) - c**2 * x * d2l.cos(c * x)
```

Evaluating `f_cos_hess` at the two local minima and running `gd` from $x = 10$ at $\eta \in \{0.5, 2\}$ demonstrates how the stability ceiling $2/\eta$ selects between the deep sharp minimum and the shallow flat minimum:

```{.python .input #gd-local-minima}
%%tab pytorch, jax
minima = [gd(0.5, f_cos_grad, x=x, steps=50)[-1] for x in (10.0, 0.0)]
print(', '.join(f"f''({x:.2f}) = {float(f_cos_hess(x)):.2f}" for x in minima))
runs = {eta: gd(eta, f_cos_grad, steps=100) for eta in (0.5, 2)}
for eta, xs in runs.items():
    print(f'eta {eta}, 2/eta = {2/eta:.0f}: x = {xs[10]:.3f} after 10 steps, '
          f'{xs[100]:.3f} after 100')
show_trace(f_cos, *[xs[:11] for xs in runs.values()],
           legend=['$f$', r'$\eta = 0.5$', r'$\eta = 2$'])
```

Starting from $x = 10$, the run with $\eta = 0.5$ ($2/\eta = 4 > 1.81$) converges rapidly into the deep minimum at $x = 7.269$. At $\eta = 2$ ($2/\eta = 1 < 1.81$), the deep minimum is unstable ($1 - \eta f'' = -2.62$), and the iterate settles instead into the flatter minimum near $x = -1.83$, where $f'' = 0.98 < 2/\eta$.

## The Edge of Stability
:label:`subsec_gd-edge-of-stability`

在神经网络训练中，尖锐度 $\lambda_{\max}$ 与稳定上限 $2/\eta$ 之间的关系变成动态的。:citet:`Cohen.Kaur.Li.ea.2021` 证明，在全批量梯度下降下，Hessian 尖锐度 $\lambda_{\max}(\nabla^2 f(\mathbf{x}_t))$ 随损失下降而**稳步增大**（**渐进尖锐化**），直到达到稳定阈值 $2/\eta$。尖锐度并不发散，而是在训练余下时间徘徊在 $2/\eta$ 附近，同时损失继续非单调地下降。这一运行区间称为**稳定边缘**。

我们可以在拟合 $[-2, 2]$ 上 $y = \sin(3x)$ 的 $16$ 个点的 25 参数单隐层 $\tanh$ 网络上直接度量这一现象。由于 $d = 25$，我们可以每 $500$ 步跨 $10$ 个随机初始化计算精确的 $25 \times 25$ Hessian 及其最大特征值 $\lambda_{\max}$，对 $\eta = 0.4$（$2/\eta = 5$）与 $\eta = 0.25$（$2/\eta = 8$）：

```{.python .input #optimization-intro-the-edge-of-stability-1}
%%tab pytorch
X = torch.linspace(-2, 2, 16)
Y = torch.sin(3 * X)

def mlp_loss(p):  # 8 hidden units: weights, biases, output weights, bias
    W1, b1, W2, b2 = p[:8], p[8:16], p[16:24], p[24]
    return 0.5 * ((torch.tanh(X[:, None] * W1 + b1) @ W2 + b2 - Y) ** 2).mean()

def sharpness(P):  # Largest eigenvalue of the Hessian, for each row of P
    H = torch.func.vmap(torch.func.hessian(mlp_loss))(P)
    return torch.linalg.eigvalsh(H)[:, -1]

def gd_sharpness(eta, P, steps=20000, every=500, last=1000):
    """Full-batch gradient descent from each row of P. Returns the sharpness
    every `every` steps, the final loss, and the fraction of the last `last`
    steps on which the loss rose."""
    grad_and_loss = torch.func.vmap(torch.func.grad_and_value(mlp_loss))
    sharp, losses = [], []
    for k in range(steps + 1):
        if k % every == 0:
            sharp.append(sharpness(P))
        g, loss = grad_and_loss(P)
        losses.append(loss)
        if k < steps:  # The last pass only measures
            P = P - eta * g
    losses = torch.stack(losses[-last - 1:])  # (last + 1, starts)
    return (torch.stack(sharp, 1), losses[-1],
            (losses[1:] > losses[:-1]).float().mean(0))

P0 = 0.5 * torch.randn(10, 25)  # Ten random starts, shared by both runs
```

```{.python .input #optimization-intro-the-edge-of-stability-1}
%%tab jax
X = jnp.linspace(-2, 2, 16)
Y = jnp.sin(3 * X)

def mlp_loss(p):  # 8 hidden units: weights, biases, output weights, bias
    W1, b1, W2, b2 = p[:8], p[8:16], p[16:24], p[24]
    return 0.5 * ((jnp.tanh(X[:, None] * W1 + b1) @ W2 + b2 - Y) ** 2).mean()

def sharpness(P):  # Largest eigenvalue of the Hessian, for each row of P
    return jnp.linalg.eigvalsh(jax.vmap(jax.hessian(mlp_loss))(P))[:, -1]

@functools.partial(jax.jit, static_argnames=('steps', 'every', 'last'))
def gd_sharpness(eta, P, steps=20000, every=500, last=1000):
    """Full-batch gradient descent from each row of P. Returns the sharpness
    every `every` steps, the final loss, and the fraction of the last `last`
    steps on which the loss rose."""
    grad_and_loss = jax.vmap(jax.value_and_grad(mlp_loss))
    def step(P, _):
        loss, g = grad_and_loss(P)
        return P - eta * g, loss
    def block(P, _):  # Measure the sharpness, then take `every` steps
        P_next, losses = jax.lax.scan(step, P, length=every)
        return P_next, (sharpness(P), losses)
    P, (sharp, losses) = jax.lax.scan(block, P, length=steps // every)
    losses = jnp.vstack([losses.reshape(steps, -1), jax.vmap(mlp_loss)(P)])
    losses = losses[-last - 1:]  # (last + 1, starts)
    return (jnp.vstack([sharp, sharpness(P)]).T, losses[-1],
            jnp.mean(losses[1:] > losses[:-1], axis=0))

P0 = 0.5 * jax.random.normal(d2l.get_key(), (10, 25))  # Ten random starts
```

从十个共享初始化 `P0` 出发，在 $\eta = 0.4$（$2/\eta = 5$）与 $\eta = 0.25$（$2/\eta = 8$）下运行 `gd_sharpness`，汇总初始与最终尖锐度、最终损失以及损失上升的后期步占比：

```{.python .input #optimization-intro-the-edge-of-stability-2}
%%tab pytorch, jax
runs = {eta: gd_sharpness(eta, P0) for eta in (0.4, 0.25)}
print('      start      |' + '|'.join(
    f'    eta {eta}, 2/eta = {2 / eta:.0f}     ' for eta in runs))
print('sharpness   loss |' + '|'.join([' sharpness    loss  rising '] * 2))
for i in range(len(P0)):
    print(f'{float(runs[0.4][0][i, 0]):9.2f} {float(mlp_loss(P0[i])):6.3f} |'
          + '|'.join(f' {float(s[i, -1]):9.2f} {float(l[i]):7.1e} '
                     f'{float(r[i]):6.0%} ' for s, l, r in runs.values()))
```

把按稳定阈值归一化的尖锐度 $\lambda_{\max} / (2/\eta)$ 在全部 $20{,}000$ 步上作图，可见两种学习率下尖锐度都向稳定边缘的 $1$ 攀升：

```{.python .input #gd-the-edge-of-stability-1}
%%tab pytorch, jax
curves = {rf'$\eta = {eta}$': eta / 2 * s for eta, (s, _, _) in runs.items()}
d2l.plot_curves(curves, 'step', r'sharpness$\,/\,(2/\eta)$',
                x=np.arange(0, 20001, 500), reference=1)
```

从完全相同的初始化出发，归一化尖锐度 $\lambda_{\max} / (2/\eta)$ 攀升到 $1$ 并在那里走平：$\eta = 0.4$ 的运行停在尖锐度 $\lambda_{\max} \approx 5.0$，而多数 $\eta = 0.25$ 的运行爬到 $\lambda_{\max} \approx 8.0$。并非每次运行都到达那里：在 $\eta = 0.25$ 下，少数初始化在尖锐度达到 $8$ 之前就拟合了数据，一直略低于阈值，几乎没有上升步地下降。对处于阈值 $2/\eta$ 的运行，损失在约 $50\%$ 的步上升，因为迭代沿最尖锐特征向量振荡（$1 - \eta\lambda_{\max} \approx -1$），同时沿其余 $24$ 个更平方向继续下降。每当 $\lambda_{\max}$ 暂时超过 $2/\eta$，沿最尖锐特征向量增长的振荡就与损失的三阶导数耦合，诱导出向更平区域的回复漂移，把 $\lambda_{\max}$ 稳定在 $2/\eta$ :cite:`Damian.Nichani.Lee.2023`。这种自稳定也解释了为什么在训练开始时逐步爬升 $\eta$（*学习率预热*，:numref:`sec_scheduler`）能把网络引入一个足够平坦、能容忍峰值学习率的区域 :cite:`Kalra.Barkeshli.2024`。

本实验用的是全批量梯度下降，而本章其余部分用动量、Adam 与小批量训练。稳定边缘在三者中都存活，只是阈值各异。系数为 $\beta$ 的重球动量（:numref:`sec_momentum`）把稳定上限从 $\eta\lambda_{\max} < 2$ 抬到 $\eta\lambda_{\max} < 2(1 + \beta)$，尖锐度相应地稳定在 $2(1 + \beta)/\eta$ :cite:`Cohen.Kaur.Li.ea.2021`。Adam（:numref:`sec_adam`）把步的每个坐标除以自身的梯度尺度，于是稳定下来的量是同一重缩放后 Hessian 的尖锐度，即*预条件尖锐度*。取 Adam 惯用的动量系数 $\beta_1 = 0.9$，其阈值约为 $38/\eta$ :cite:`Cohen.Ghorbani.Krishnan.ea.2022`。用小批量梯度时，尖锐度在低于 $2/\eta$ 处就不再上升，批量越小停得越早。每种情况下，更大的学习率都意味着尖锐度上限更低，因此预热论证对我们此后使用的优化器都成立。

## 牛顿法，预条件
:label:`subsec_gd-preconditioning`

### 二阶步与牛顿法
:label:`subsec_gd-newton`

梯度下降为什么在山谷 :eqref:`eq_opt-intro-valley` 上挣扎？在 $(-5, -2)$ 处，负梯度 $(1, 8)$ 几乎直指陡墙，而非指向原点 $(0, 0)$。陡坐标 $x_2$ 需要 $\eta = 1/4 = 0.25$ 一步到达谷底，而平坐标 $x_1$ 需要 $\eta = 1/0.2 = 5$。

**牛顿法**通过最小化 $\mathbf{x}$ 周围的二阶泰勒近似，为每个方向提供其自身局部曲率的倒数：

$$f(\mathbf{x} + \boldsymbol{\epsilon}) \approx f(\mathbf{x}) + \boldsymbol{\epsilon}^\top \nabla f(\mathbf{x}) + \frac{1}{2} \boldsymbol{\epsilon}^\top \mathbf{H} \boldsymbol{\epsilon}.$$

令关于 $\boldsymbol{\epsilon}$ 的梯度为零，即得牛顿更新：

$$\mathbf{x} \leftarrow \mathbf{x} - \mathbf{H}^{-1} \nabla f(\mathbf{x}).$$

在任何正定二次上，二阶展开精确成立，单个牛顿步无论条件数 $\kappa$ 多大都直达最小值。在一般光滑函数的正则局部极小值附近，牛顿法达到*二次收敛*，每步使准确数字数翻倍（:numref:`sec_mdl-curvature-methods`）。

尽管局部收敛如此快速，精确牛顿步对深度神经网络仍不实用，原因有三：

1. **计算代价：** 即使用 Hessian--向量积（:numref:`subsec_mdl-hvp`）避开存储 $d \times d$ Hessian（$d = 10^9$ 时有 $10^{18}$ 个元素），迭代求解 $\mathbf{H}\boldsymbol{\epsilon} = -\nabla f(\mathbf{x})$ 每次参数更新仍需几十趟反向传播。
2. **负曲率：** 由于 $\mathbf{H}$ 在所有临界点上对称地作用，负特征值会反转步向，把迭代驱向鞍点或局部极大值，除非经阻尼或绝对谱投影修正（:numref:`subsec_mdl-why-not-newton`）。
3. **对小批量噪声敏感：** 在近零处求逆噪声曲率估计会灾难性地放大抽样噪声。

### 对角预条件

实用深度学习优化器不求逆整个 Hessian，而是保留二阶方法中可负担的核心：按曲率的廉价估计重缩放每个坐标（或每层矩阵）。一般地，形如 $\mathbf{x} \leftarrow \mathbf{x} - \eta \mathbf{P}^{-1} \nabla f(\mathbf{x})$ 的更新都称为*预条件梯度下降*，其中**预条件子** $\mathbf{P}$ 降低 $\mathbf{P}^{-1/2}\mathbf{H}\mathbf{P}^{-1/2}$ 的有效条件数。

最简单选择是**对角预条件子** $\mathbf{P} = \operatorname{diag}(\mathbf{H})$，把梯度的每个坐标除以自身的二阶导数：

$$\mathbf{x} \leftarrow \mathbf{x} - \eta \, \textrm{diag}(\mathbf{H})^{-1} \nabla f(\mathbf{x}).$$
:eqlabel:`eq_gd-diag-precond`

在 $\operatorname{diag}(\mathbf{H}) = (0.2, 4)$ 的轴对齐山谷上，:eqref:`eq_gd-diag-precond` 使两个坐标每步以同一因子 $1 - \eta$ 收缩，把有效条件数从 $\kappa = 20$ 降到 $1$。在 $\eta = 0.5$ 时，两个坐标只花 $7$ 步（$0.5^7 \approx 0.0078$）就降到初始值的 $1\%$ 以下，而非 $47$ 步：

```{.python .input #gd-preconditioning}
%%tab pytorch, jax
def precond_gd_2d(x1, x2, s1, s2, f_grad, eta):
    g1, g2 = f_grad(x1, x2)
    return x1 - eta * g1 / h1, x2 - eta * g2 / h2, 0, 0  # diag(H) = (h1, h2)

def steps_to_1pct(xs):  # First step with both coordinates within 1% of start
    return next(t for t, (x1, x2) in enumerate(xs)
                if abs(x1) <= 0.01 * 5 and abs(x2) <= 0.01 * 2)

plain = train_2d(gd_2d, valley_grad, steps=100, eta=2 / (h1 + h2))
precond = train_2d(precond_gd_2d, valley_grad, steps=10, eta=0.5)
print(f'steps to 1%: plain at its best rate {steps_to_1pct(plain)}, '
      f'preconditioned {steps_to_1pct(precond)}')
d2l.show_trace_2d(f_valley, precond)
```

在深度网络中，我们拿不到 $\operatorname{diag}(\mathbf{H})$，主曲率方向也不与坐标轴对齐（把山谷旋转 $45^\circ$ 会使 $\mathbf{H}$ 的对角元素相等，使对角预条件失效；习题 :exref:`ex_gd-diagonal-preconditioning`）。后续各节解决这两个局限：Adam（:numref:`sec_adam`）从平方梯度在线估计逐坐标尺度，而动量（:numref:`sec_momentum`）与 Muon（:numref:`sec_muon`）加速非轴对齐方向的进展。不过在此之前，我们先看精确梯度被带噪小批量估计取代后会发生什么（:numref:`sec_sgd`）。

## 小结

在 Hessian 特征值 $\lambda_{\min} \le \cdots \le \lambda_{\max}$ 的正定二次上，梯度下降稳定当且仅当 $\eta < 2/\lambda_{\max}$，而在最优常步长 $\eta^\star = 2/(\lambda_{\min} + \lambda_{\max})$ 处达到相对精度 $\epsilon$ 需要 $t \approx (\kappa/2)\log(1/\epsilon)$ 步，其中 $\kappa = \lambda_{\max}/\lambda_{\min}$ 是条件数。在高维非凸景观中，高损失处的临界点绝大多数是梯度下降沿负曲率特征向量逃离的严格鞍点，而激活平台区基本被现代激活、归一化层与残差连接消除。对任何 $L$-光滑目标，下降引理保证 $0 < \eta < 2/L$ 时单调下降；反之，固定学习率 $\eta$ 会破坏任何比 $2/\eta$ 更尖锐的极小值，而全批量神经网络训练会渐进尖锐化，直到 $\lambda_{\max}$ 在这个*稳定边缘* $2/\eta$ 附近徘徊。用曲率预条件子重缩放梯度降低有效条件数，对角预条件以 $O(d)$ 内存消除轴对齐病态，引出 :numref:`sec_adam` 的自适应逐坐标方法。

## 习题

1. [code] **鞍点逃离时间。** 考虑鞍点面 $f(x, y) = x^2 - \mu y^2$（$\mu > 0$，向下曲率 $2\mu$），从 $(1, \delta)$ 以学习率 $\eta$ 开始梯度下降。
    1. 证明：对小 $\eta\mu$，直到 $|y| \geq 1$ 的步数约为 $\log(1/\delta)/(2\eta\mu)$。在 $\delta = 10^{-2}$、$\eta = 0.1$、$\mu \in \{1, 0.01\}$ 下数值验证该估计，并与把曲率 $2\mu$ 的正曲率坐标缩小 $\delta$ 倍所需步数比较。
    1. 取 $\mu = 1$、$\delta = 0$，给每次梯度评估加标准差 $\sigma \in \{10^{-3}, 10^{-1}\}$ 的零均值高斯噪声，度量逃离时间。把你的发现与 :numref:`subsec_opt-intro-saddles` 中测度为零的稳定流形结果调和。
   :exlabel:`ex_optimization-intro-saddle-escape-time`

1. [code] **学习率与尖锐度。** 一个两层标量线性网络在输入 1 上预测 $ab$，平方损失 $\ell(a, b) = \frac{1}{2}(ab - 1)^2$，因此双曲线 $ab = 1$ 上每一点都是全局极小点。
    1. 证明：在 $ab = 1$ 上的极小点 $(a, b)$ 处，Hessian 的最大特征值为 $\lambda_{\max} = a^2 + b^2$。哪些极小点最平坦？
    1. 从 $(a, b) = (4, 0.1)$ 出发在 $\eta \in \{0.05, 0.1, 0.15, 0.2\}$ 下跑 $200$ 步梯度下降，把最终尖锐度 $\lambda_{\max}$ 与稳定阈值 $2/\eta$ 比较。
   :exlabel:`ex_optimization-intro-learning-rate-sharpness`

1. **置换对称的极小值与非凸性。** ● 设 $\boldsymbol{\theta}^\star$ 是一个 $d \ge 2$ 隐单元单隐层 MLP 的局部极小值，且没有两个隐单元共享相同的入权重。
    1. 证明：置换隐单元给出 $d!$ 个损失相同的不同参数向量，并证明若损失是凸的，它们的平均也会是一个等价于单隐单元网络的全局极小点。
    1. 对 $\tanh$ 激活，识别每个隐单元的符号翻转对称性，给出等价极小点的数目。
   :exlabel:`ex_optimization-intro-permutation-symmetric-minima`

1. **对称随机矩阵的特征值。** ● 设 $\mathbf{M}$ 为对称 $k \times k$ 随机矩阵，独立元素 $M_{ij} = M_{ji}$（$i \le j$）取自对称分布 $p_{ij}(x) = p_{ij}(-x)$ :cite:`Wigner.1958`。
    1. 证明：均匀抽取的特征值 $\lambda$ 满足 $P(\lambda > 0) = P(\lambda < 0)$，并用 $[-2\sigma, 2\sigma]$ 上的 Wigner 半圆律给出 $\mathbf{M}/\sqrt{k}$ 单次大实现中负特征值的极限占比。
    1. 对 $k = 2$、$M_{ii} \sim \mathcal{N}(0, 1)$、$M_{12} \sim \mathcal{N}(0, 1/2)$，计算两个特征值都为正的精确概率，与独立掷硬币估计 $2^{-2}$ 比较。
   :exlabel:`ex_optimization-intro-eigenvalues-symmetric-random-matrices`

1. **多步的下降保证。** 设 $f$ 为 $L$-光滑且下有界 $f^\star$，从 $\mathbf{x}_0$ 以 $\eta = 1/L$ 跑梯度下降。
    1. 对 $T$ 步求和 :eqref:`gd-guarantee`，证明 $\min_{0 \le t < T} \|\nabla f(\mathbf{x}_t)\|^2 \le 2L\,(f(\mathbf{x}_0) - f^\star)/T$。这个界需要凸性吗？
    1. 在山谷上从 $(-5, -2)$ 跑 $T = 100$ 步，把该上界与迭代实际达到的平方梯度范数比较。
   :exlabel:`ex_gd-guarantee-long-run`

1. [code] **可及的极小值与稳定边缘之下的运行。**
    1. 在 $(-20, 30)$ 上定位 $f(x) = x\cos(0.15\pi x)$ 的四个局部极小值，计算各自的 $f''$ 与稳定阈值 $2/f''$，并在每个极小值 $0.01$ 远处以阈值的 $0.9\times$ 与 $1.1\times$ 初始化梯度下降做检验。
       :exlabel:`ex_gd-minima-within-reach`
    1. 在 :numref:`subsec_gd-edge-of-stability` 的 25 参数网络上，先预测 `gd_sharpness(0.5, P0)` 的最终尖锐度再运行；然后测 $\eta = 0.1$、$50{,}000$ 步（$2/\eta = 20$），解释为什么在达到 $2/\eta$ 之前就拟合了数据的运行保持单调（`rising = 0%`）。
       :exlabel:`ex_gd-below-the-edge`

1. [code] **旋转下的对角预条件与牛顿法的收敛阶。** ●
    1. 经 $\mathbf{H}_\theta = \mathbf{R}_\theta \operatorname{diag}(0.2, 4)\mathbf{R}_\theta^\top$ 把山谷旋转角度 $\theta$。计算对角预条件 Hessian $\mathbf{D}^{-1/2}\mathbf{H}_\theta\mathbf{D}^{-1/2}$（$\mathbf{D} = \operatorname{diag}(\mathbf{H}_\theta)$）的条件数对 $\theta$ 的函数，并在 $\theta = 45^\circ$ 处数值验证对角预条件退化为标量学习率变化、有效 $\kappa = 20$。
       :exlabel:`ex_gd-diagonal-preconditioning`
    1. 在 $f(x) = \cosh(0.5x)$ 上从 $x_0 = 10$ 跑一维牛顿法 $x_{t+1} = x_t - f'(x_t)/f''(x_t)$，在 $0$ 附近估计 $|x_{t+1}| \approx C|x_t|^p$ 中的局部收敛阶 $p$，并由 $x - 2\tanh(0.5x)$ 的泰勒展开导出 $p = 3$。
       :exlabel:`ex_gd-newton-order`

[Discussions](https://d2l.discourse.group/t/351)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §9.1]{.kicker}

Landscapes and Gradient Descent<br>**病态山谷 · 条件数 κ · 鞍点与平台区 · 下降引理 · 稳定边缘 · 预条件**
:::
:::

::: {.slide title="为什么梯度下降会爬行或突然发散"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **经验风险最小化：** 在高维（$d \gg 10^6$）中更新 $\mathbf{x} \leftarrow \mathbf{x} - \eta \nabla f(\mathbf{x})$ 由三个几何性质主导，而非糟糕的局部极小值：
- **1. 病态（$\kappa = \lambda_{\max}/\lambda_{\min} \gg 1$）：** 巨大的曲率比封顶稳定步长 $\eta < 2/\lambda_{\max}$，并使平方向挨饿。
- **2. 高维鞍点与渐进尖锐化：** 高损失处的临界点绝大多数是鞍点，尖锐度 $\lambda_{\max}(\nabla^2 f(\mathbf{x}_t))$ 动态攀升直到在 $2/\eta$ 处停住。
:::

::: {.col .fig .big}
@fig:ch09-opt-gd-obstacles
:::
:::
:::

::: {.slide title="二次山谷：曲率 0.2 与 4.0"}
[二次模型]{.kicker}

::: {.cols .vc}
::: {.col}
考虑轴对齐山谷 $f(\mathbf{x}) = 0.1x_1^2 + 2x_2^2$，梯度 $\nabla f(\mathbf{x}) = (0.2x_1, 4x_2)$，曲率 $\lambda_1 = 0.2, \lambda_2 = 4.0$：

- **解耦的乘法更新：**
  $$x_i \leftarrow (1 - \lambda_i \eta)\, x_i$$
- **稳定上限（$x_2$，$\lambda_2 = 4$）：** 收敛要求 $|1 - 4\eta| < 1$，即 **$\eta < 0.5$**。
- **收敛速度（$x_1$，$\lambda_1 = 0.2$）：** 对任何稳定 $\eta < 0.5$，平方向乘子满足 $1 - 0.2\eta > 0.9$，每步只消除 $x_1$ 误差的 $<10\%$。
:::

::: {.col .fig}
@-gd-multivariate-gradient-descent-4
:::
:::
:::

::: {.slide title="$\eta = 0.45$ 处的动态：陡振荡对比平爬行"}
[山谷轨迹]{.kicker}

::: {.cols .vc}
::: {.col}
- 在 $\eta = 0.45$（略低于稳定上限 $2/\lambda_2 = 0.5$）下，从 $(-5, -2)$ 出发的两个坐标以截然不同的速率演化：
  - **陡墙（$x_2$）：** 乘子 $1 - 4(0.45) = -0.80$ 每步翻转符号，越过谷底同时每步缩小 $20\%$。
  - **平底（$x_1$）：** 乘子 $1 - 0.2(0.45) = 0.91$ 单调爬行、不翻转符号；$30$ 步后 $x_1 \approx -5 \times 0.91^{30} \approx -0.30$。
- 在 $(-5, -2)$ 处的负梯度 $(1, 8)$ 几乎直指陡墙，而非原点。
:::

::: {.col .fig}
@!optimization-intro-an-ill-conditioned-valley
:::
:::
:::

::: {.slide title="平衡两轴：最优步长 $\eta^\star = 0.476$"}
[步长扫描]{.kicker}

::: {.cols .vc}
::: {.col}
- Convergence requires *both* coordinates to shrink below $1\%$ of their initial distance:
  $$1 - \lambda_1 \eta^\star = -(1 - \lambda_2 \eta^\star)$$
- Solving gives $\eta^\star = \frac{2}{\lambda_1 + \lambda_2} = \frac{2}{4.2} \approx 0.476$, where both multipliers have magnitude $0.905$ and reach $1\%$ in **$47$ steps**.
- **Sharp cliff above $\eta^\star$:** Dropping slightly below to $\eta = 0.45$ costs only $2$ extra steps ($49$), whereas pushing slightly above to $\eta = 0.49$ more than doubles the step count ($113$ steps).
:::

::: {.col .fig}
@!optimization-intro-an-ill-conditioned-valley-1
:::
:::
:::

::: {.slide title="一般二次与条件数 κ"}
[特征基分析]{.kicker}

::: {.cols .vc}
::: {.col}
- **解耦的特征模态：** 对特征值 $0 < \lambda_{\min} \le \cdots \le \lambda_{\max}$ 的 $f(\mathbf{x}) = \frac{1}{2}\mathbf{x}^\top \mathbf{H}\mathbf{x}$，每个特征向量 $\mathbf{v}_i$ 独立地以 $(1 - \eta\lambda_i)^t$ 收缩。
- **全局稳定上限：** 使每个模态收敛要求 $|1 - \eta\lambda_i| < 1$，瓶颈在最尖锐模态：**$\eta < 2/\lambda_{\max}$**。
- **条件数 $\kappa = \lambda_{\max}/\lambda_{\min}$：** 在 $\eta^\star = \frac{2}{\lambda_{\min} + \lambda_{\max}}$ 处，最差收缩为 $\frac{\kappa - 1}{\kappa + 1} \approx 1 - \frac{2}{\kappa}$，需要 **$t \approx \frac{\kappa}{2}\ln\frac{1}{\epsilon}$** 步。
:::

::: {.col .fig .big}
@fig:ch09-opt-gd-eigenmodes
:::
:::
:::

::: {.slide title="临界点：为什么高维中鞍点占多数"}
[非凸几何]{.kicker}

::: {.cols .vc}
::: {.col}
在任一点临界点（$\nabla f(\mathbf{x}) = \mathbf{0}$）处，Hessian $\mathbf{H} = \nabla^2 f(\mathbf{x})$ 的特征值刻画局部几何：

- **局部极小值（$\mathbf{H} \succ \mathbf{0}$）：** 全部 $d$ 个特征值严格为正。
- **局部极大值（$\mathbf{H} \prec \mathbf{0}$）：** 全部 $d$ 个特征值严格为负。
- **鞍点：** 同时有正特征值与负特征值（例如 $z = x^2 - y^2$）。
- **高损失极小值的组合稀有性：** 若高损失处特征值符号大致对称分布于零两侧，全部 $d$ 个特征值为正的概率约 $2^{-d}$，因此高损失临界点绝大多数是**鞍点**。
:::

::: {.col .fig}
![](../img/mdl-opt-saddle.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="为什么严格鞍点困不住梯度下降"}
[逃离鞍点]{.kicker}

::: {.cols .vc}
::: {.col}
- **不稳定模态上的指数排斥：** 在有负特征值 $\lambda = -\mu < 0$ 的严格鞍点，每步梯度把任何位移 $c_t$ 放大：
  $$c_{t+1} = (1 + \eta\mu)\, c_t$$
- **测度为零的稳定流形：** 随机初始化以概率 $1$ 具有非零的不稳定投影（Lee 等，2016）。
- **对数逃离时间：** 从初始偏移 $\delta > 0$ 逃离到距离 $1$ 只花 $t \approx \frac{\ln(1/\delta)}{\eta\mu}$ 步——即便 $\delta = 0$，小批量噪声也会把迭代踢离山脊。
:::

::: {.col .fig}
@fig:ch09-opt-gd-saddle-escape
:::
:::
:::

::: {.slide title="激活平台区对比离群--bulk Hessian 谱"}
[平台区与神经谱]{.kicker}

::: {.cols .vc}
::: {.col}
- **激活平台区：** 没有任何临界点，饱和非线性就制造广袤平坦区——在 $x = 4$ 处的 $f(x) = \tanh(x)$，$f'(4) = 1 - \tanh^2(4) \approx 0.0013$，使 $\eta = 1$ 的 GD 光从 $x = 4$ 挪到 $x = 2$ 就要 $370$ 步。
- **架构缓解：** 现代网络经 ReLU/GELU 激活、LayerNorm/BatchNorm 与残差连接消除饱和平台区。
- **实测 Hessian 谱：** 剩下的就是严重**病态**：近零处大片特征值 bulk 加上少数大的正离群值，其最大值（**尖锐度** $\lambda_{\max}$）封顶 $\eta < 2/\lambda_{\max}$。
:::

::: {.col .fig}
![](../img/mdl-opt-tanh-flat.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="$L$-光滑性与下降引理"}
[非二次保证]{.kicker}

::: {.cols .vc}
::: {.col}
- **二次上界（$L$-光滑性）：** 若处处 $\|\nabla^2 f(\mathbf{x})\|_2 \le L$，则 $f(\mathbf{x}+\boldsymbol{\epsilon}) \le f(\mathbf{x}) + \boldsymbol{\epsilon}^\top\nabla f(\mathbf{x}) + \frac{L}{2}\|\boldsymbol{\epsilon}\|^2$。
- **下降引理（$\boldsymbol{\epsilon} = -\eta\nabla f(\mathbf{x})$）：**
  $$f(\mathbf{x} - \eta\nabla f(\mathbf{x})) \le f(\mathbf{x}) - \eta\Big(1 - \frac{\eta L}{2}\Big)\|\nabla f(\mathbf{x})\|^2$$
- **保证下降：** 每个 $0 < \eta < 2/L$ 都严格降低 $f$，最大保证单步下降 $\frac{\|\nabla f\|^2}{2L}$ 出现在 $\eta = 1/L$。
:::

::: {.col .fig}
@fig:ch09-opt-gd-descent-lemma
:::
:::
:::

::: {.slide title="学习率如何按尖锐度选择极小值"}
[极小值的线性稳定性]{.kicker}

::: {.cols .vc}
::: {.col}
- **曲率过滤器：** 在曲率 $\lambda = f''(x^\star) > 0$ 的极小值 $x^\star$ 附近，一步把位移 $x - x^\star$ 乘以 $1 - \eta\lambda$：
  - **稳定（$\lambda < 2/\eta$）：** $|1 - \eta\lambda| < 1$ 把迭代吸进 $x^\star$。
  - **不稳定（$\lambda > 2/\eta$）：** $1 - \eta\lambda < -1$ 把迭代弹出盆地。
- **在 $f(x) = x\cos(0.15\pi x)$ 上：** $\eta = 0.5$（$2/\eta = 4$）时，深而尖锐的极小值（$f'' = 1.81$）与浅而平坦的极小值（$f'' = 0.98$）都稳定；升到 $\eta = 2.0$（$2/\eta = 1$）则破坏深极小值（$-2.62$），迫使收敛到平坦的那个。
:::

::: {.col .fig .big}
@fig:ch09-opt-gd-sharpness-filter
:::
:::
:::

::: {.slide title="尖锐度选择的实证演示：$\eta = 0.5$ 对比 $\eta = 2.0$"}
[实证演示]{.kicker}

::: {.cols .vc}
::: {.col}
- 在 $f(x) = x\cos(0.15\pi x)$ 上从 $x_0 = 10$ 出发：
  - **$\eta = 0.5$（$2/\eta = 4 > 1.81$）：** 快速收敛进 $x = 7.269$ 处深而更尖锐的极小值。
  - **$\eta = 2.0$（$2/\eta = 1 < 1.81$）：** 深极小值不稳定（$1 - \eta f'' = -2.62$），迭代被弹出深盆地，落在 $x = -1.83$ 附近更浅更平的极小值处（$f'' = 0.98 < 1$）。
- **关键原则：** 学习率 $\eta$ 按**曲率（$\lambda_{\max} \le 2/\eta$）**而非损失深度过滤解。
:::

::: {.col .fig}
@!gd-local-minima[out=2]
:::
:::

@!gd-local-minima[out=1]
:::

::: {.slide title="渐进尖锐化与稳定边缘"}
[神经网络动态]{.kicker}

::: {.cols .vc}
::: {.col}
- 在用全批量梯度下降训练的神经网络中，Hessian 尖锐度 $\lambda_{\max}(\nabla^2 f(\mathbf{x}_t))$ 不是静态的——它随损失下降而**稳步增大**（**渐进尖锐化**，Cohen 等，2021）。
- 在拟合 $y = \sin(3x)$ 的 25 参数 $\tanh$ MLP 上，我们每 $500$ 步算一次精确的 $25 \times 25$ Hessian，跨 $10$ 个随机初始化：
  - 归一化尖锐度 $\frac{\lambda_{\max}}{2/\eta}$ 攀升直到命中 **$1.0$**（$\lambda_{\max} \approx 2/\eta$），并在训练余下时间走平在那里。
:::

::: {.col .fig}
@!gd-the-edge-of-stability-1
:::
:::
:::

::: {.slide title="在稳定边缘：非单调下降" layout="tall-output"}
[$2/\eta$ 处的自稳定]{.kicker}

- **全部 $10$ 个随机初始化：** $\eta = 0.4$ 的运行停在尖锐度 $\lambda_{\max} \approx 5.0 = 2/0.4$；多数 $\eta = 0.25$ 的运行爬得更高，到 $\lambda_{\max} \approx 8.0 = 2/0.25$（少数先拟合数据、一直略低于阈值，上升步约 $0\%$）。
- **为什么运行不发散？** 一旦 $\lambda_{\max}$ 暂时超过 $2/\eta$，沿最尖锐特征向量增长的振荡（$1 - \eta\lambda_{\max} \approx -1$，使损失在约 $50\%$ 的步上升）就与损失的三阶导数耦合，把迭代推向更平的区域（Damian 等，2023）。

@!optimization-intro-the-edge-of-stability-2
:::

::: {.slide title="牛顿法：为什么精确求逆 Hessian 失败"}
[二阶优化]{.kicker}

::: {.cols .vc}
::: {.col}
- **牛顿步（$\mathbf{x} \leftarrow \mathbf{x} - \mathbf{H}^{-1}\nabla f(\mathbf{x})$）：** 把每个特征方向重缩放 $1/\lambda_i$，$\kappa \to 1$，一步解任何正定二次。
- **为什么精确牛顿步在深度学习中失败：**
  1. **$O(d^2)$ 存储与 $O(d^3)$ 求逆：** $d = 10^9$ 时 $\mathbf{H}$ 有 $10^{18}$ 个元素。
  2. **鞍点吸引：** 负特征值 $\lambda_i < 0$ 反转步的符号，把迭代*向上*驱向鞍点或极大值。
  3. **噪声放大：** 求逆微小带噪曲率估计会爆炸式放大小批量方差。
:::

::: {.col .fig .big}
@fig:ch09-opt-gd-newton-hazards
:::
:::
:::

::: {.slide title="对角预条件：重缩放每个坐标"}
[可负担的曲率缩放]{.kicker}

::: {.cols .vc}
::: {.col}
- **预条件梯度下降** $\mathbf{x} \leftarrow \mathbf{x} - \eta\mathbf{P}^{-1}\nabla f(\mathbf{x})$ 用廉价 $O(d)$ 近似 $\mathbf{P}$ 取代 $\mathbf{H}$，降低 $\mathbf{P}^{-1/2}\mathbf{H}\mathbf{P}^{-1/2}$ 的有效条件数。
- **对角预条件（$\mathbf{P} = \operatorname{diag}(\mathbf{H})$）：**
  $$x_i \leftarrow x_i - \eta\,\frac{\partial_i f(\mathbf{x})}{H_{ii}}$$
- 在我们的轴对齐山谷上（$\operatorname{diag}(\mathbf{H}) = (0.2, 4)$），两个坐标都以 $1 - \eta$ 收缩，$\kappa = 20 \to 1$，在 $\eta = 0.5$ 时 $7$ 步（$0.5^7 \approx 0.0078$）即达 $1\%$ 误差，而非 $47$ 步。

@!gd-preconditioning[out=1]
:::

::: {.col .fig .narrow}
@!gd-preconditioning[out=2]
:::
:::
:::

::: {.slide title="概念检验：条件、稳定与尖锐度"}
[检验你的理解]{.kicker}

算出每个情形的精确数值答案：

1. **条件数与步数：** 一个二次目标特征值从 $\lambda_{\min} = 0.05$ 到 $\lambda_{\max} = 10$。最大稳定学习率 $\eta_{\max}$、条件数 $\kappa$ 各是多少？在最优 $\eta^\star$ 处达到 $\epsilon = e^{-4} \approx 1.8\%$ 误差约需多少步 $t \approx \frac{\kappa}{2}\ln(1/\epsilon)$？
2. **稳定边缘预测：** 在 25 参数 $\tanh$ 网络上跑全批量梯度下降 $\eta = 0.5$ 时，渐进尖锐化会在哪个 Hessian 尖锐度 $\lambda_{\max}$ 处走平？
3. **旋转山谷陷阱：** 把 $f(\mathbf{x}) = 0.1x_1^2 + 2x_2^2$ 旋转 $45^\circ$ 后，旋转 Hessian 的对角元素 $H_{11}, H_{22}$ 是多少？对角预条件后的条件数是多少？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **$\eta_{\max} = 2/\lambda_{\max} = 0.2$**；**$\kappa = 10 / 0.05 = 200$**；**$t \approx \frac{200}{2} \times 4 = 400$ 步**。
2. 尖锐度停在稳定上限 **$\lambda_{\max} \approx 2/\eta = 2/0.5 = 4.0$**。
3. 在 $45^\circ$ 处，$H_{11} = H_{22} = \frac{0.2 + 4.0}{2} = 2.1$ 相同。除以 $\operatorname{diag}(\mathbf{H})$ 只把 $\eta$ 重缩放 $1/2.1$，**$\kappa = 20$ 不变**——这引出动量（§{sec_momentum}）与全矩阵预条件（§{sec_muon}）。
:::
:::

::: {.slide title="小结：景观、条件数与梯度下降"}
[要点]{.kicker}

| 概念/现象 | 数学公式 | 缩放与稳定行为 | 实践含义 |
| :--- | :--- | :--- | :--- |
| **二次稳定上限** | $\eta < \frac{2}{\lambda_{\max}}$ | 若 $\eta\lambda_{\max} \ge 2$，最陡特征向量翻转符号并发散 | 最尖锐的 Hessian 离群值封顶全局学习率 |
| **条件数 $\kappa$** | $\kappa = \frac{\lambda_{\max}}{\lambda_{\min}} \ge 1$ | 在 $\eta^\star = \frac{2}{\lambda_{\min}+\lambda_{\max}}$ 处达到精度 $\epsilon$ 的步数按 $t \approx \frac{\kappa}{2}\log\frac{1}{\epsilon}$ 缩放 | 没有标量 $\eta$ 能加速病态山谷（$\kappa \gg 1$） |
| **严格鞍点逃离** | $c_{t+1} = (1 + \eta\mu)c_t$（$\lambda = -\mu < 0$） | 从随机初始化 $O(\frac{1}{\eta\mu}\log\frac{1}{\delta})$ 步逃离 | 高维鞍点困不住梯度下降 |
| **$L$-光滑下降引理** | $\Delta f \le -\eta(1 - \frac{\eta L}{2})\|\nabla f\|^2$ | $0 < \eta < 2/L$ 时严格下降；保证下降最优的步 $\eta = 1/L$ | 当 $\|\nabla^2 f(\mathbf{x})\|_2 \le L$ 时界定单步进展 |
| **稳定边缘** | $\lambda_{\max}(\nabla^2 f(\mathbf{x}_t)) \to \frac{2}{\eta}$ | 渐进尖锐化在 $2/\eta$ 处停住，伴随非单调步 | 更大 $\eta$ 选择更平的盆地；预热把运行引入平坦区 |
| **对角预条件** | $\mathbf{x} \leftarrow \mathbf{x} - \eta\,\operatorname{diag}(\mathbf{H})^{-1}\nabla f(\mathbf{x})$ | 轴对齐 $\kappa \to 1$，$O(d)$ 内存（$47 \to 7$ 步） | 引出 AdaGrad、RMSProp 与 Adam 的在线坐标缩放 |
:::

