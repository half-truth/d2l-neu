# 曲率方法：牛顿法、拟牛顿法与信赖域
:label:`sec_mdl-curvature-methods`

梯度下降从不测量其所最小化函数的曲率；它只是忍受曲率。最陡方向限制步长，随后最平缓方向爬行，迭代次数随条件数 $\kappa$ 增长，或加入动量后随 $\sqrt\kappa$ 增长（:numref:`subsec_mdl-momentum-acceleration`）。在我们的运行例子 $\tfrac12(x_1^2 + 1000\,x_2^2)$ 上，这相当于梯度下降 $6{,}908$ 步，或带动量 $315$ 步。然而，任何人都能一眼看出这个问题的解法：把梯度每个坐标除以各自的曲率（$1$ 或 $1000$），一步直接落到极小值。当优化器考虑曲率而不只是忍受曲率时，它能达到什么？

经典答案是牛顿法——比梯度下降早一百五十年出现。在每个迭代点处，它为目标拟合一个二次逼近，并直接跳到该二次模型的极小值点。本节研究该步收敛有多快、代价多大、在哪里失效，以及当二阶导数不可得时，能从梯度本身恢复多少曲率信息。在极小值附近，牛顿法快得惊人；但对神经网络而言，构造黑塞矩阵太昂贵，而且在非凸函数上，这种方法被鞍点吸引的程度与极小值一样强烈。接着我们转向两种补救方案：拟牛顿法，它从相继的梯度差重建曲率；信赖域方法，它把每步限制在二次模型与函数确实吻合的邻域内。

对于深度网络训练，这些经典方法的使用频率远低于一阶优化器，值得坦率说明原因：完整黑塞矩阵太大而无法构造，且小批量噪声会毁掉由梯度差构建的曲率估计。即便如此，其核心思想在深度学习中反复出现：Adam 的逐坐标缩放充当牛顿逆黑塞的对角替身（:numref:`sec_mdl-adaptive-stochastic-methods`）， 加入曲率矩阵的阻尼则起到与信赖域相同的稳定作用。要记住的中心结果是牛顿法的二次收敛 :eqref:`eq_mdl-opt-newton-error`；拟牛顿法一节可在初读时略过。从 :numref:`sec_mdl-gradient-based-optimization` 我们沿用两个要素：回溯线搜索的 Armijo 条件，以及让我们测试的试验函数 $\tfrac12 x^2 + \cos y$（它的鞍点让梯度下降停滞）。

```{.python .input #mdl-curvature-methods-curvature-methods-newton-quasi-newton-and-trust-regions}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #mdl-curvature-methods-curvature-methods-newton-quasi-newton-and-trust-regions}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #mdl-curvature-methods-curvature-methods-newton-quasi-newton-and-trust-regions}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #mdl-curvature-methods-curvature-methods-newton-quasi-newton-and-trust-regions}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 牛顿法
:label:`subsec_mdl-why-not-newton`

梯度下降在当前点构造 $f$ 的线性逼近。由于线性函数没有最小值，算法无法自己决定步长，必须依赖外部的学习率。相反，二次逼近只要向上弯曲就有唯一的极小值，于是步长长度由局部几何自动设定。

### 牛顿步

牛顿法让局部曲率同时决定步的方向与长度（:numref:`subsec_gd-newton`）。记 $\mathbf{g}_k = \nabla f(\mathbf{x}_k)$，我们用位移 $\mathbf{p}$ 的二阶泰勒展开在 $\mathbf{x}_k$ 附近逼近 $f$：

$$
m_k(\mathbf{p}) = f(\mathbf{x}_k) + \mathbf{g}_k^\top \mathbf{p} + \tfrac12\, \mathbf{p}^\top \nabla^2 f(\mathbf{x}_k)\, \mathbf{p}.
$$
:eqlabel:`eq_mdl-opt-newton-model`

当黑塞矩阵 $\nabla^2 f(\mathbf{x}_k)$ 正定时，模型 $m_k$ 是严格凸的碗，具有唯一的极小值点，由令 $\nabla m_k(\mathbf{p}) = \mathbf{g}_k + \nabla^2 f(\mathbf{x}_k)\,\mathbf{p} = \mathbf{0}$ 求得。解出 $\mathbf{p}$ 并移过去，就得到**牛顿法**：

$$
\mathbf{x}_{k+1} = \mathbf{x}_k - \big(\nabla^2 f(\mathbf{x}_k)\big)^{-1} \nabla f(\mathbf{x}_k).
$$
:eqlabel:`eq_mdl-opt-newton-step`

![在 $f(x) = \tfrac14 x^4 + \tfrac12 x^2$ 上从 $x_k = 1$ 出发的单个牛顿步。模型 $m_k$（虚线）在 $x_k$ 处与 $f$ 共享函数值、斜率与曲率，步长 $p$ 移动到模型的极小值点 $x_{k+1} = \tfrac12$。$f$ 的极小点是 $x^\star = 0$。](../img/mdl-opt-newton-model.svg)
:label:`fig_mdl-opt-newton-model`

:numref:`fig_mdl-opt-newton-model` 展示了一维中的这样一个步。请注意 :eqref:`eq_mdl-opt-newton-step}` 中不出现步长：逆黑塞矩阵按各方向曲率重新缩放。更广泛地说，牛顿方向属于预条件步族 $\mathbf{d} = -\mathbf{P}^{-1}\nabla f$，其中 $\mathbf{P}$ 为正定矩阵（此处 $\mathbf{P} = \nabla^2 f$）。每个这样的方向都是下降方向，因为 $\nabla f^\top \mathbf{d} = -\nabla f^\top \mathbf{P}^{-1}\nabla f < 0$。事实上，牛顿方向只是当步长以 Hessian 范数（而非欧氏范数）衡量时的最陡下降方向（练习 :exref:`ex_mdl-gradient-based-optimization-show-that-is-de`）。

在正定二次型 $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ 上，泰勒模型是精确的，因此单个牛顿步立即落到极小值点 $\mathbf{x}_1 = \mathbf{x}_0 - \mathbf{A}^{-1}\mathbf{A}\mathbf{x}_0 = \mathbf{0}$——与条件数 $\kappa$ 无关。这一原因比矩阵相消更深。牛顿法是**仿射不变的**：其轨迹不依赖坐标选择。在任何可逆线性变量变换 $\mathbf{x} = \mathbf{T}\mathbf{y}$ 下，在 $f(\mathbf{T}\mathbf{y})$ 上运行牛顿法产生 $f$ 的牛顿迭代的精确镜像。相比之下，梯度下降在每一个非正交变换 $\mathbf{T}$ 下都改变路径，而正交矩阵的纯标量倍数只是缩放有效步长（练习 :exref:`ex_mdl-gradient-based-optimization-newton-show-that-any`）。由于存在把任一正定二次型变成立方体的线性变换，牛顿法看不到条件数。对牛顿法而言，修长的山谷只是画在拉长的纸上的圆碗。

### 二次收敛

对一个一般的非二次目标，泰勒模型只是局部近似，单步不再足够。但令人惊叹的速度仍然保留：一旦迭代进入极小值点的邻域，牛顿法收敛得远快于几何速度，而其证明几乎不需要微积分基本定理之外的工具。令 $\mathbf{e}_k = \mathbf{x}_k - \mathbf{x}^\star$ 表示第 $k$ 次迭代的误差。

**Proposition（二次收敛）。** *设 $\nabla f(\mathbf{x}^\star) = \mathbf{0}$，且 $\mathbf{x}^\star$ 周围的球上黑塞矩阵满足 $\nabla^2 f(\mathbf{x}) \succeq \mu\mathbf{I}$ 与 $\|\nabla^2 f(\mathbf{x}) - \nabla^2 f(\mathbf{y})\| \le L_2\|\mathbf{x} - \mathbf{y}\|$。若 $\mathbf{x}_k$ 在该球内，则*

$$
\|\mathbf{e}_{k+1}\| \;\le\; \frac{L_2}{2\mu}\, \|\mathbf{e}_k\|^2.
$$
:eqlabel:`eq_mdl-opt-newton-error`

**Proof.** 简记 $\nabla^2 f_k = \nabla^2 f(\mathbf{x}_k)$。由于 $\nabla f(\mathbf{x}^\star) = \mathbf{0}$，从牛顿更新中减去 $\mathbf{x}^\star$ 得 $\mathbf{e}_{k+1} = \mathbf{e}_k - (\nabla^2 f_k)^{-1}\mathbf{g}_k = (\nabla^2 f_k)^{-1}\big[\nabla^2 f_k\,\mathbf{e}_k - (\nabla f(\mathbf{x}_k) - \nabla f(\mathbf{x}^\star))\big]$。沿 $\mathbf{x}^\star$ 到 $\mathbf{x}_k$ 的线段应用微积分基本定理，将梯度差表达为 $\int_0^1 \nabla^2 f(\mathbf{x}^\star + t\mathbf{e}_k)\,\mathbf{e}_k\,dt$，于是方括号项变为 $\int_0^1 \big[\nabla^2 f_k - \nabla^2 f(\mathbf{x}^\star + t\mathbf{e}_k)\big]\mathbf{e}_k\,dt$。由于 $\mathbf{x}_k$ 与 $\mathbf{x}^\star + t\mathbf{e}_k$ 相距 $(1 - t)\mathbf{e}_k$，黑塞矩阵的利普希茨界给出该积分的模长至多为 $\int_0^1 L_2(1 - t)\|\mathbf{e}_k\|^2\,dt = \tfrac{L_2}{2}\|\mathbf{e}_k\|^2$。结合 $\|(\nabla^2 f_k)^{-1}\| \le 1/\mu$ 即完成证明。$\blacksquare$

要读出 :eqref:`eq_mdl-opt-newton-error` 的含义，将两边乘以 $L_2/(2\mu)$：$\tfrac{L_2}{2\mu}\|\mathbf{e}_{k+1}\| \le \big(\tfrac{L_2}{2\mu}\|\mathbf{e}_k\|\big)^2$。缩放后的误差每步平方。一旦它低于 $1$，就单调收缩，且后续迭代保持在该球内；一旦它低于 $0.1$，就骤降到 $10^{-2}$、$10^{-4}$、$10^{-8}$——每轮迭代大约让有效数字数目翻倍。相比之下，我们例子上的梯度下降获得一位数字就需要约 $1{,}150$ 步。陷阱直接写在假设中：这一二次率严格局部，在迭代已接近 $\mathbf{x}^\star$ 之前不保证任何东西。

在远离 $\mathbf{x}^\star$ 处，即使黑塞矩阵正定，纯牛顿步也可能过冲。标准防护是**阻尼**：沿牛顿方向 $\mathbf{p}_k = -(\nabla^2 f(\mathbf{x}_k))^{-1}\mathbf{g}_k$ 通过 $\mathbf{x}_k + \alpha_k\mathbf{p}_k$ 更新，用回溯选择 $\alpha_k \le 1$，直到 Armijo 条件 $f(\mathbf{x}_k + \alpha\mathbf{p}_k) \le f(\mathbf{x}_k) + c\,\alpha\,\mathbf{g}_k^\top\mathbf{p}_k$ 成立（见 :numref:`sec_mdl-gradient-based-optimization` 中的任意方向 Armijo 规则）。在具有正定黑塞矩阵的极小值附近，只要 $c < \tfrac12$，全步 $\alpha = 1$ 自动通过该测试，因此阻尼在二次收敛启动后不增加开销。

为在代码中检验这些预测，我们用 $d = 5$ 维的 $n = 200$ 个合成样本做 $\ell_2$ 正则化逻辑回归，

$$
f(\mathbf{w}) = \frac1n \sum_{i=1}^n \log\big(1 + \exp(-y_i\,\mathbf{x}_i^\top \mathbf{w})\big) + \frac{\nu}{2}\|\mathbf{w}\|^2,
\qquad \nu = 0.1,
$$

二元标签 $y_i = \pm 1$ 由逻辑模型采样（我们用 $\nu$ 表示权重衰减系数，以把 $\lambda$ 留给特征值）。下面的设置单元还用 $4{,}000$ 步大小 $\eta = 0.5$ 的梯度计算了参考最优解 $\mathbf{w}^\star$，该值安全低于 $2/L$，因为此处 $L = \lambda_{\max}(\mathbf{X}^\top\mathbf{X})/(4n) + \nu$ 约为 $0.4$（练习 :exref:`ex_mdl-gradient-based-optimization-smoothness-constants`）。

```{.python .input #mdl-gradient-based-optimization-newton-s-method-and-its-computational-cost-1}
rng = np.random.default_rng()
n, d, nu = 200, 5, 0.1
w_true = np.array([1.0, -2.0, 1.5, 0.0, 2.0])
X = rng.normal(size=(n, d))
y = np.where(rng.random(n) < 1 / (1 + np.exp(-X @ w_true)), 1.0, -1.0)

def loss(w, X, y, nu):
    return np.logaddexp(0, -y * (X @ w)).mean() + nu / 2 * (w @ w)

def grad_rows(w, X, y, nu):                   # row i: gradient of example i
    s = 1 / (1 + np.exp(y * (X @ w)))         # sigmoid(-y_i x_i^T w)
    return -(y * s)[:, None] * X + nu * w

w_star = np.zeros(d)
for _ in range(4000):                         # full-batch reference optimum
    w_star = w_star - 0.5 * grad_rows(w_star, X, y, nu).mean(axis=0)
```

我们现在可以直接检验两个预测。在运行二次例子 $\mathrm{diag}(1, 1000)$ 上，单个牛顿步应当取代最优固定步长梯度下降所需的 $\log 10^6/\log(1001/999) \approx 6{,}908$ 步（见 :numref:`subsec_mdl-momentum-acceleration`）。在非二次逻辑损失上，一旦局部阶段开始，梯度范数的指数大致每轮翻倍。

```{.python .input #gradient-based-optimization-newton}
A2 = np.diag([1.0, 1000.0])                   # the running example, kappa = 1000
x = np.array([1.0, 1.0])
x_new = x - np.linalg.solve(A2, A2 @ x)       # one Newton step
rate = (1000 - 1) / (1000 + 1)
print(f'Newton on the quadratic: |x_1| = {np.linalg.norm(x_new):.1e} after one step')
print(f'GD at the optimal step contracts by {rate:.4f}; it needs '
      f'{int(np.ceil(np.log(1e-6) / np.log(rate)))} steps for |x_k| <= 1e-6 |x_0|')
w = np.zeros(d)                               # Newton on the logistic loss
for it in range(6):
    s = 1 / (1 + np.exp(y * (X @ w)))
    g = grad_rows(w, X, y, nu).mean(axis=0)
    hess = (X * (s * (1 - s))[:, None]).T @ X / n + nu * np.eye(d)
    w = w - np.linalg.solve(hess, g)
    print(f'Newton iteration {it + 1}:  |grad| = {np.linalg.norm(g):.1e}')
print(f'max |w - w_star| = {np.abs(w - w_star).max():.1e}')
```

两个预测都成立。在二次型上，单个牛顿步把误差驱至零，而最优固定步梯度下降每步只能收缩 $0.998$、需要 $6{,}908$ 次迭代。在逻辑损失上，梯度范数从零点几开始，到第五次迭代降到 $10^{-8}$ 以下，指数在变小时大致每步翻倍。仅六次迭代后，牛顿迭代与参考最优解吻合到约 $10^{-15}$，达到参考精度本身。六个线性方程组解完成了原本需要 $4{,}000$ 步梯度的工作。

### 单步的代价

不幸，仅比较迭代次数会美化牛顿法。黑塞矩阵有 $d^2$ 个元素，而 :eqref:`eq_mdl-opt-newton-step` 的线性系统一般每步需要 $O(d^3)$ 次运算。对 $d = 5$ 这一代价可忽略，但对一个哪怕只有适度 $10^8$ 参数的神经网络，黑塞矩阵就有 $10^{16}$ 个元素——在迈出第一步之前，精确的牛顿法就被排除在外（:numref:`subsec_gd-newton`）。实际替代方案要么从梯度近似黑塞，如下面的拟牛顿法；要么使用廉价的对角与结构化预条件子（:numref:`sec_mdl-adaptive-stochastic-methods`）。

### 鞍点

计算代价不是牛顿法的唯一缺陷，也不是最有教益的一个。因为牛顿步求解 $\nabla m_k = \mathbf{0}$，它跳向二次模型的驻点——无论那点是极小值、极大还是鞍点。回到 :numref:`sec_mdl-gradient-based-optimization} 中的函数 $f(x, y) = \tfrac12 x^2 + \cos y$，它在原点有一个鞍点、在 $(0, \pi)$ 处有极小值 $-1$，从 $(0.5, 0.3)$ 出发。此时梯度为 $(0.5, -\sin 0.3) = (0.5, -0.296)$，黑塞矩阵 $\mathrm{diag}(1, -\cos 0.3) = \mathrm{diag}(1, -0.955)$ 不定：曲面沿 $x$ 向上弯、沿 $y$ 向下弯。牛顿法会把 $y$ 往哪个方向移动，与大小为 $\eta = 1$ 的普通梯度步相比？

```{.python .input #mdl-gradient-based-optimization-newton-s-method-1}
def f_s(v):
    return 0.5 * v[0]**2 + np.cos(v[1])

def grad_s(v):
    return np.array([v[0], -np.sin(v[1])])

def hess_s(v):
    return np.diag([1.0, -np.cos(v[1])])

x_n = x_g = np.array([0.5, 0.3])
ys_n, ys_g = [], []
for _ in range(6):
    x_n = x_n - np.linalg.solve(hess_s(x_n), grad_s(x_n))    # Newton
    x_g = x_g - 1.0 * grad_s(x_g)                            # GD, eta = 1
    ys_n.append(x_n[1])
    ys_g.append(x_g[1])
print('Newton y:', np.array(ys_n[:3]), f'  f = {f_s(x_n):.4f}')
print('GD     y:', np.array(ys_g).round(4), f'  f = {f_s(x_g):.4f}')
```

牛顿的第一个步把 $x$ 送到 $0$、$y$ 送到 $0.3 - \tan 0.3 = -0.0093$；第二个步把 $y$ 送到 $2.7 \times 10^{-7}$。我们看到了牛顿的快速局部收敛（这里甚至是三次的，因为 $y - \tan y \approx -y^3/3$），把迭代直接驱入鞍点 $(0, 0)$，$f = 1$。梯度下降沿相反方向移动 $y$，经过 $0.60$、$1.16$、$2.07$、$2.95$、$3.140$、$3.1416$，到达极小值 $(0, \pi)$，$f = -1$。更丰富的模型却导向更差点。由于沿 $y$ 的曲率为负，二次模型的驻点是鞍点，而牛顿法无法区分鞍点与众数。信赖域（:numref:`subsec_mdl-trust-region`）修补了这一缺陷。

## 拟牛顿法

牛顿法需要显式的二阶导数。我们能否从已经在计算的梯度中推断曲率？当梯度沿步变化迅速时，目标在该方向必有大的曲率。记录这些变化的优化器可以逐步拼装出黑塞模型的模型，而从不评估二阶导数。

### 割线法

一维情形下思想立现：连接最近两个梯度的割线斜率估计 $f''$，

$$
h_k = \frac{f'(x_k) - f'(x_{k-1})}{x_k - x_{k-1}},
\qquad
x_{k+1} = x_k - \frac{f'(x_k)}{h_k}.
$$

这就是**割线法**——牛顿法用梯度差商替换 $f''(x_k)$。考虑 $f(x) = e^x - 2x$，其极小值点为 $\log 2 \approx 0.6931$，从 $x_0 = 0$ 与 $x_1 = 1$ 出发。第一个割线斜率 $h_1 = (e - 2) - (1 - 2) = e - 1 \approx 1.718$，给出 $x_2 = 1 - (e - 2)/1.718 \approx 0.582$。此后误差以 $1.1 \times 10^{-1}$、$1.6 \times 10^{-2}$、$9.3 \times 10^{-4}$、$7.7 \times 10^{-6}$、$3.6 \times 10^{-9}$ 收缩。每个误差约为前两个误差之积的一半（因子来自极小点处的 $f'''/(2f'')$），于是每步正确数字数按接近 $1.6$ 的因子增长。这比牛顿的因子 $2$ 稍慢，但每轮只需一次梯度评估、无需二阶导数。在一维二次 $\tfrac{\lambda}{2}x^2$ 上，割线斜率恰为 $\lambda$，从 $x_1$ 的步直接落到极小点。

在 $d$ 维，类似的割线条件只是一个向量方程，远不足以确定 $d \times d$ 矩阵：一步只揭示一个方向的曲率。我们需要一个原则性规则来填充其余方向。

### BFGS
:label:`subsec_mdl-quasi-newton`

**拟牛顿法**维护逆黑塞的近似 $\mathbf{M}_k$，并利用所观察到的梯度变化更新它。从 $\mathbf{x}_k$ 移动到 $\mathbf{x}_{k+1}$ 后，我们记录割线对

$$
\mathbf s_k=\mathbf x_{k+1}-\mathbf x_k,
\qquad
\mathbf y_k=\nabla f(\mathbf x_{k+1})-\nabla f(\mathbf x_k).
$$

在二次型 $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ 上，梯度差满足 $\mathbf{y}_k = \mathbf{A}\mathbf{s}_k$，因此真正的逆黑塞把 $\mathbf{y}_k$ 映回 $\mathbf{s}_k$。我们要求更新后的近似 $\mathbf{M}_{k+1}$ 满足相同的**割线方程**：

$$
\mathbf{M}_{k+1}\,\mathbf{y}_k = \mathbf{s}_k .
$$
:eqlabel:`eq_mdl-opt-secant`

在所有满足割线方程的对称矩阵中，**BFGS**（以 Broyden、Fletcher、Goldfarb、Shanno 命名）选择距先前估计 $\mathbf{M}_k$ 在适当加权 Frobenius 范数下最近的一个：

$$
\mathbf{M}_{k+1}
=(\mathbf{I}-\gamma_k\mathbf s_k\mathbf y_k^\top)\,\mathbf{M}_k\,
 (\mathbf{I}-\gamma_k\mathbf y_k\mathbf s_k^\top)
 +\gamma_k\mathbf s_k\mathbf s_k^\top,
\qquad
\gamma_k=\frac{1}{\mathbf y_k^\top\mathbf s_k}.
$$
:eqlabel:`eq_mdl-opt-bfgs`

即使不推导 :eqref:`eq_mdl-opt-bfgs`，也能读出它的运作（为清晰起见，对该对略去下标 $k$）。右因子 $\mathbf{I} - \gamma\mathbf{y}\mathbf{s}^\top$ 把 $\mathbf{y}$ 映为零，因为 $\gamma\,\mathbf{s}^\top\mathbf{y} = 1$，同时保持所有与 $\mathbf{s}$ 正交的向量不变。因此第一项抹去 $\mathbf{M}_k$ 先前沿 $\mathbf{y}$ 的预测，第二项写入新观察：$\mathbf{M}_{k+1}\mathbf{y} = \gamma\,\mathbf{s}\,(\mathbf{s}^\top\mathbf{y}) = \mathbf{s}$，满足割线方程。

同样重要的是，该更新保持正定性，保证下一步搜索方向 $-\mathbf{M}_{k+1}\nabla f(\mathbf{x}_{k+1})$ 仍是下降方向。对任意非零向量 $\mathbf{z}$，令 $\mathbf{w} = (\mathbf{I} - \gamma\mathbf{y}\mathbf{s}^\top)\mathbf{z}$，则 $\mathbf{z}^\top\mathbf{M}_{k+1}\mathbf{z} = \mathbf{w}^\top\mathbf{M}_k\mathbf{w} + \gamma(\mathbf{s}^\top\mathbf{z})^2$。当 $\mathbf{M}_k \succ 0$ 且 $\gamma > 0$ 时，两项均非负且不能同时消失：$\mathbf{w} = \mathbf{0}$ 迫使 $\mathbf{z} = \gamma(\mathbf{s}^\top\mathbf{z})\,\mathbf{y}$，这要求 $\mathbf{s}^\top\mathbf{z} \neq 0$。要求 $\gamma > 0$ 即**曲率条件** $\mathbf{y}_k^\top\mathbf{s}_k > 0$：方向斜率沿步增大。它在任何严格凸目标上自动成立；在一般目标上，线搜索通过称为 Wolfe 条件的第二道检查来强制执行 :cite:`Nocedal.Wright.2006`。

割线对复原真实曲率有多快？让我们在二维二次型 $\mathrm{diag}(1, 10)$ 上从 $(1, 1)$ 运行 BFGS，取 $\mathbf{M}_0 = \mathbf{I}$，并用精确线搜索 $\alpha = -\mathbf{g}^\top\mathbf{p}/(\mathbf{p}^\top\mathbf{A}\mathbf{p})$，每步检查 $\mathbf{x}$ 与 $\mathbf{M}$。

```{.python .input #mdl-gradient-based-optimization-bfgs-1}
def bfgs_update(M, s, y):
    gamma = 1.0 / (y @ s)
    V = np.eye(len(s)) - gamma * np.outer(s, y)
    return V @ M @ V.T + gamma * np.outer(s, s)

A = np.diag([1.0, 10.0])
x, M = np.array([1.0, 1.0]), np.eye(2)
for k in range(2):
    g = A @ x
    p = -M @ g
    alpha = -(g @ p) / (p @ A @ p)            # exact line search
    s = alpha * p
    M = bfgs_update(M, s, A @ s)              # y = A s on a quadratic
    x = x + s
    print(f'step {k + 1}: x = {x.round(4)},  M = {M.round(4).tolist()}')
print(f'A^-1 = {np.linalg.inv(A).tolist()},  '
      f'max |M_2 - A^-1| = {np.abs(M - np.linalg.inv(A)).max():.0e}')
```

单步之后，$\mathbf{M}_1 \approx \mathrm{diag}(1.009, 0.100)$ 已在刚刚探测的陡方向上接近 $\mathbf{A}^{-1}$。第二步之后，$\mathbf{M}_2$ 与 $\mathbf{A}^{-1}$ 在浮点舍入范围内相等，且 $\mathbf{x}_2 = \mathbf{0}$。这种二维行为整齐地推广：在具有精确线搜索的任意 $d$ 维正定二次型上，每个割线方程在此后更新中保持满足，且各步相互 $\mathbf{A}$-共轭（$\mathbf{s}_i^\top\mathbf{A}\mathbf{s}_j = 0$，$i \neq j$）。$d$ 步之后，$\mathbf{M}_d\mathbf{A} = \mathbf{I}$，BFGS 到达精确极小点（练习 :exref:`ex_mdl-gradient-based-optimization-bfgs-quadratic`）。

然而，有限终止只对带精确线搜索的二次形成立，不应视为一般保证。在非二次目标上，线搜索不精确，真实黑塞逐变化，且随机梯度毁掉 $\mathbf{y}_k$：两个小批量梯度之差常被采样噪声而非曲率主导。此外，完整 BFGS 存储一个稠密 $d \times d$ 矩阵。**L-BFGS** 只保留最近 $m$ 个割线对，以 $O(md)$ 的时间与内存应用由此产生的逆黑塞近似（一个缩放恒等加至多秩 $2m$ 的修正） :cite:`Liu.Nocedal.1989`。它在确定性中等规模问题上表现极佳，但当新小批量噪声使梯度差不可靠时仍然笨拙。

## 信赖域
:label:`subsec_mdl-trust-region`

牛顿法在 $(0.5, 0.3)$ 上失足，因为它信任其局部二次模型于整个空间。该模型由单点导数构造，只在附近准确反映 $f$。信赖域方法字面地对待这一限制：它保留全部曲率信息（包括负曲率方向），而把步限制在模型可被信任的区域内。

### 子问题

在 $(0.5, 0.3)$ 处，$\tfrac12 x^2 + \cos y$ 的二次模型沿 $y$ 的曲率为 $-0.955$。由于它无界地向下弯曲，要求其无约束最小值没有意义。**信赖域方法**转而把二次模型限制在半径 $\Delta_k$ 的球内最小化，$\Delta_k$ 代表我们相信近似成立的范围：

$$
\min_{\|\mathbf p\|\le\Delta_k}
 m_k(\mathbf p)
 =f(\mathbf x_k)+\nabla f(\mathbf x_k)^\top\mathbf p
  +\tfrac12\mathbf p^\top \mathbf{B}_k\mathbf p.
$$
:eqlabel:`eq_mdl-opt-trust-region`

这里 $\mathbf{B}_k$ 是精确黑塞或对它的对称近似。把 $\mathbf{p}$ 限制在闭球上保证了极小点存在——即使 $\mathbf{B}_k$ 有负特征值——因为连续函数在紧集上取得最小值。更好的是，该约束问题的精确解有完美的刻画。

**Proposition（子问题的解）。** *一个满足 $\|\mathbf{p}\| \le \Delta$ 的步 $\mathbf{p}$ 求解 :eqref:`eq_mdl-opt-trust-region`，当且仅当存在 $\tau \ge 0$ 使得*

$$
(\mathbf{B} + \tau\mathbf{I})\,\mathbf{p} = -\mathbf{g},
\qquad \mathbf{B} + \tau\mathbf{I} \succeq \mathbf{0},
\qquad \tau\,(\Delta - \|\mathbf{p}\|) = 0.
$$

这一结果是 :citet:`Nocedal.Wright.2006` 的定理 4.1；练习 :exref:`ex_mdl-gradient-based-optimization-trust-region-saddle` 证明这些条件的充分性。从几何上，信赖域向 $\mathbf{B}$ 的每个特征值均匀平移 $\tau$，恰好使平移后的二次凸化。两种情形。当 $\mathbf{B}$ 正定且无约束牛顿步已位于球内时，$\tau = 0$，我们直接取牛顿步。否则解位于边界 $\|\mathbf{p}\| = \Delta$，$\tau$ 是标量方程 $\|(\mathbf{B} + \tau\mathbf{I})^{-1}\mathbf{g}\| = \Delta$ 在 $\tau > -\lambda_{\min}(\mathbf{B})$ 上的根，左端随 $\tau$ 增大严格递减。

该标量方程仅在退化的**硬情形**无解：$\mathbf{g}$ 与 $\mathbf{B}$ 最小特征值对应的特征向量正交（练习 :exref:`ex_mdl-gradient-based-optimization-trust-region-saddle` 的部分 d 探讨它）。正如 :numref:`sec_mdl-constrained-optimization-duality` 所示，平移 $\tau$ 只是强制约束 $\tfrac12\|\mathbf{p}\|^2 \le \tfrac12\Delta^2$ 的拉格朗日乘子。

在迭代之间，半径 $\Delta_k$ 按模型预测 $f$ 实际下降的准确程度调整。解出子问题后，我们构造实际下降与预测下降之比：

$$
r_k=
\frac{f(\mathbf x_k)-f(\mathbf x_k+\mathbf p_k)}
     {m_k(\mathbf 0)-m_k(\mathbf p_k)}.
$$
:eqlabel:`eq_mdl-opt-trust-ratio`

比值接近 $1$ 表示二次模型与目标吻合良好。在下面的实现中，只要 $r_k > 0.1$ 就接受步。独立地，当 $r_k < \tfrac14$ 时把半径缩到 $\Delta \leftarrow \Delta/4$；当 $r_k > \tfrac34$ 且步触及边界 $\|\mathbf{p}_k\| = \Delta_k$ 时把半径加倍。

### 鞍点处的一步信赖域

让我们在 $(0.5, 0.3)$ 处、取 $\Delta = 0.5$ 手工计算一个信赖域步。此时 $\mathbf{g} = (0.5, -0.296)$，$\mathbf{B} = \mathrm{diag}(1, -0.955)$。使 $\mathbf{B} + \tau\mathbf{I}$ 半正定要求 $\tau \ge 0.955$，故 $\tau = 0$ 不可能，步必在球边界上。最优性方程组给出 $(1 + \tau)p_1 = -0.5$ 与 $(\tau - 0.955)p_2 = 0.296$，受制于 $p_1^2 + p_2^2 = 0.25$，其解为 $\tau \approx 1.60$、$\mathbf{p} \approx (-0.19, 0.46)$。移动到 $(0.31, 0.76)$ 把 $f$ 从 $1.080$ 降到 $0.771$。模型预测下降 $0.316$、实际下降 $0.309$，比值 $r = 0.98$，故接受步并加倍半径。关键的是，信赖域步沿模型下降的负曲率方向*远离*鞍点移动，而无约束牛顿步 $(-0.5, -0.31)$ 径直冲向它。

为看清该子问题解在数轮迭代后通向何处，我们先实现 `tr_step(g, B, Delta)`：当 $\mathbf{B} \succ \mathbf{0}$ 且 $\|\mathbf{B}^{-1}\mathbf{g}\| \le \Delta$ 时返回无约束牛顿步，否则二分 $\tau$ 直到 $\|(\mathbf{B} + \tau\mathbf{I})^{-1}\mathbf{g}\| = \Delta$：

```{.python .input #mdl-gradient-based-optimization-the-trust-region-step-at-a-saddle-1}
def tr_step(g, B, Delta):
    """Minimize g p + p B p / 2 over |p| <= Delta; return (p, tau)."""
    eig_min = np.linalg.eigvalsh(B).min()
    if eig_min > 0 and np.linalg.norm(np.linalg.solve(B, -g)) <= Delta:
        return np.linalg.solve(B, -g), 0.0     # Newton step fits: tau = 0
    lo = hi = max(0.0, -eig_min)
    hi += 1e3
    for _ in range(100):                       # bisection for |p(tau)| = Delta
        tau = (lo + hi) / 2
        p = np.linalg.solve(B + tau * np.eye(len(g)), -g)
        lo, hi = (tau, hi) if np.linalg.norm(p) > Delta else (lo, tau)
    return p, tau
```

从 $\mathbf{x} = (0.5, 0.3)$、$\Delta = 0.5$ 出发，在 $f_s$ 上运行六轮信赖域迭代，每步打印迭代点、目标值、步长范数 $\|\mathbf{p}\|$、平移 $\tau$、吻合比 $r$ 与半径 $\Delta$：

```{.python .input #mdl-gradient-based-optimization-the-trust-region-step-at-a-saddle-2}
x, Delta = np.array([0.5, 0.3]), 0.5
print(' k        x            f      |p|    tau      r  Delta')
for k in range(6):
    g, B = grad_s(x), hess_s(x)
    p, tau = tr_step(g, B, Delta)
    r = (f_s(x) - f_s(x + p)) / -(g @ p + 0.5 * p @ B @ p)
    print(f'{k:2d} ({x[0]:6.3f},{x[1]:6.3f}) {f_s(x):7.4f} '
          f'{np.linalg.norm(p):6.3f} {tau:6.3f} {r:6.2f} {Delta:5.2f}')
    if r > 0.1:                                # accept the step
        x = x + p
    if r < 0.25:
        Delta /= 4                             # poor prediction: shrink
    elif r > 0.75 and np.linalg.norm(p) > 0.99 * Delta:
        Delta *= 2                             # good, and on the boundary
print(f'final x = ({x[0]:.4f}, {x[1]:.4f}),  f = {f_s(x):.4f}')
```

第一行与我们的手工计算一致。半径从 $0.5$ 加倍到 $1$，再到 $2$，而第三步（比值 $0.41$）不改变半径即被接受。到第三个迭代点 $(0.18, 1.75)$，算法已进入黑塞为正定的盆地。从下一迭代点起，无约束牛顿步以 $\tau = 0$ 装入信赖域球内，于是方法无缝地转变为牛顿法，二次收敛到极小值 $(0, \pi)$，$f = -1$。六轮迭代足够；:numref:`fig_mdl-opt-trust-region-saddle` 对比两条轨迹。

![Newton's method and a trust-region method from $(0.5,0.3)$ on $\tfrac12 x^2 + \cos y$, where the Hessian is $\mathrm{diag}(1,-0.96)$. (a) The local quadratic model forms a saddle surface: Newton's step moves to its stationary point, whereas minimizing the model over the ball of radius $\Delta = 0.5$ follows the negative-curvature direction away from the saddle. (b) Newton's method converges quadratically to the saddle $(0,0)$ with $f = 1$, while the trust-region method (shown with its initial radius) reaches the minimum $(0,\pi)$ with $f = -1$ in six steps as its radius expands through $0.5, 1, 2$.](../img/mdl-opt-trust-region-saddle.svg)
:label:`fig_mdl-opt-trust-region-saddle`

精确求解信赖域子问题需要为每个试探 $\tau$ 分解 $\mathbf{B}_k + \tau\mathbf{I}$。大规模实现改用黑塞-向量积近似求解，每次花销约与一次梯度评估相当（:numref:`sec_mdl-matrix-calculus-autodiff}`）。即便有这一加速，BFGS 与信赖域方法都不能在大规模、带噪的深度学习目标上取代随机梯度下降。

$\tfrac12 x^2 + \cos y$ 的鞍点已经绊倒两个优化器：梯度下降从直线 $y = 0$ 上的起点在其处停滞，牛顿法则从一般起点径直冲入。信赖域能脱身，但只能靠把每个局部模型与真实目标对照。然而有一大类函数不需要这些防范：没有鞍点、没有虚假盆地、每个驻点都是全局极小值。识别这些函数正是 :numref:`sec_mdl-convexity}` 的主题。

## 总结

牛顿法在每个迭代点最小化 $f$ 的局部二次模型。它对任意正定二次型单步求解、与条件数无关，并在具有正定 Lipschitz 黑塞的极小点附近每轮平方误差。这一速度伴随两个障碍：每步需要 $O(d^2)$ 内存与 $O(d^3)$ 次运算，远超神经网络所能承受；且无约束步对鞍点的吸引与对极小值一样强烈。BFGS 通过从既往步长与梯度差重建逆黑塞而避免显式二阶导数，在 $d$ 维二次型上 $d$ 步完全复原它。信赖域方法通过把每步限制在球内、比较预测与实际下降、再相应扩张或收缩球，使任意二次模型都可安全使用。

## 练习

1. **重参数化与预条件。** 设 $\mathbf{T}$ 为可逆矩阵，$h(\mathbf{y}) = f(\mathbf{T}\mathbf{y})$，即 $\mathbf{x} = \mathbf{T}\mathbf{y}$ 是坐标变换。
    1. 用 $f$ 的导数表达 $\nabla h$ 与 $\nabla^2 h$。证明对 $h$ 从 $\mathbf{y}_0 = \mathbf{T}^{-1}\mathbf{x}_0$ 出发的牛顿法迭代 :eqref:`eq_mdl-opt-newton-step}` 满足 $\mathbf{y}_k = \mathbf{T}^{-1}\mathbf{x}_k$，其中 $\mathbf{x}_k$ 是 $f$ 的牛顿法迭代。
    1. 在 $h$ 上以步长 $\eta$ 运行梯度下降，并用 $\mathbf{x}_k = \mathbf{T}\mathbf{y}_k$ 把每个迭代映回。证明映回后的迭代遵循 $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\, \mathbf{P}^{-1} \nabla f(\mathbf{x}_k)$，其中 $\mathbf{P}$ 为正定矩阵，并找出 $\mathbf{P}$。由问题 :exref:`ex_mdl-gradient-based-optimization-show-that-is-de`b，该方向是范数 $\|\cdot\|_{\mathbf{P}}$ 下的最陡方向。在 $\mathbf{y}$ 坐标中 $\|\mathbf{x}\|_{\mathbf{P}}$ 是什么？
    1. 对 $f(\mathbf{x}) = \tfrac12\mathbf{x}^\top \mathbf{A}\,\mathbf{x}$、$\mathbf{A} = \mathrm{diag}(1, 1000)$（即牛顿法小节中 $\kappa = 1000$ 的二次型），找出一个对角 $\mathbf{T}$，使 $h$ 上 $\eta = 1$ 的梯度下降一步到达极小点。对一般正定 $\mathbf{A}$，构造这样的 $\mathbf{T}$ 需要什么？
   :exlabel:`ex_mdl-gradient-based-optimization-newton-show-that-any`

1. [code] **BFGS 与二次型。** 设 $f(\mathbf{x}) = \tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x} - \mathbf{b}^\top\mathbf{x}$，$\mathbf{A}$ 正定，从 $\mathbf{M}_0 = \mathbf{I}$ 出发以精确线搜索运行 BFGS :eqref:`eq_mdl-opt-bfgs}`。
    1. 证明沿 $\mathbf{p}_k$ 的精确线搜索给出 $\nabla f(\mathbf{x}_{k+1})^\top\mathbf{p}_k = 0$，且 $\mathbf{y}_k = \mathbf{A}\mathbf{s}_k$。
    1. 证明继承性质：若对所有 $j < k$ 有 $\mathbf{M}_k\mathbf{y}_j = \mathbf{s}_j$，且步 $\mathbf{s}_0, \ldots, \mathbf{s}_{k-1}$、$\mathbf{s}_k$ 相互 $\mathbf{A}$-共轭，则对所有 $j \le k$ 有 $\mathbf{M}_{k+1}\mathbf{y}_j = \mathbf{s}_j$。（提示：对 $j < k$，有 $\mathbf{s}_j^\top\mathbf{y}_k = \mathbf{s}_j^\top\mathbf{A}\mathbf{s}_k = 0$。）得出 $d$ 个线性无关步后 $\mathbf{M}_d\mathbf{A} = \mathbf{I}$。
    1. 在 $d = 6$ 维、特征值从 $1$ 到 $1000$ 的随机旋转二次型上运行正文 BFGS 循环。每步打印 $\max_{j \le k}\|\mathbf{M}_{k+1}\mathbf{y}_j - \mathbf{s}_j\|$，确认其保持舍入量级且 $\mathbf{M}_6 = \mathbf{A}^{-1}$。同样六个梯度后，梯度下降在其最优固定步长下离极小点多远？
    1. 对称秩一更新 $\mathbf{M}_{k+1} = \mathbf{M}_k + \frac{(\mathbf{s} - \mathbf{M}_k\mathbf{y})(\mathbf{s} - \mathbf{M}_k\mathbf{y})^\top}{(\mathbf{s} - \mathbf{M}_k\mathbf{y})^\top\mathbf{y}$ 也满足割线方程。用一个 $2 \times 2$ 例子证明，即使 $\mathbf{y}^\top\mathbf{s} > 0$，它也可能失去正定性，并说明正文哪一道检查对它失效。
   :exlabel:`ex_mdl-gradient-based-optimization-bfgs-quadratic`

1. [code] **鞍点处的信赖域。** 设模型 $m(\mathbf{p}) = \mathbf{g}^\top\mathbf{p} + \tfrac12\mathbf{p}^\top\mathbf{B}\mathbf{p}$，$\mathbf{B} = \mathrm{diag}(1, -1)$，$\mathbf{g} = (\tfrac12, -\tfrac{3}{10})$。
    1. 证明 $m$ 在 $\mathbb{R}^2$ 上无下界，且牛顿点 $-\mathbf{B}^{-1}\mathbf{g} = (-\tfrac12, -\tfrac{3}{10})$ 是 $m$ 的鞍点而非极小值。
    1. 证明子问题命题的条件是充分的：若 $(\mathbf{B} + \tau\mathbf{I})\mathbf{p} = -\mathbf{g}$，$\tau \ge 0$，$\mathbf{B} + \tau\mathbf{I} \succeq \mathbf{0}$，$\tau(\Delta - \|\mathbf{p}\|) = 0$，则每个 $\|\mathbf{q}\| \le \Delta$ 满足 $m(\mathbf{q}) \ge m(\mathbf{p}) + \tfrac{\tau}{2}(\|\mathbf{p}\|^2 - \|\mathbf{q}\|^2) \ge m(\mathbf{p})$。（提示：在 $\mathbf{p}$ 附近展开 $m(\mathbf{q}) - m(\mathbf{p})$ 并用 $\mathbf{g} = -(\mathbf{B} + \tau\mathbf{I})\mathbf{p}$。）
    1. 对 $\Delta = \tfrac12$，在 $\|(\mathbf{B} + \tau\mathbf{I})^{-1}\mathbf{g}\| = \Delta$ 上二分求 $\tau \ge 1$（答案为 $\tau \approx 1.65$，$\mathbf{p} \approx (-0.19, 0.46)$），并验证该步增大了负曲率方向的坐标，而牛顿步会减小它。
    1. 将 $\mathbf{g}$ 替换为 $(\tfrac12, 0)$。证明对所有 $\tau > 1$，$\|(\mathbf{B} + \tau\mathbf{I})^{-1}\mathbf{g}\| = \tfrac12/(1 + \tau) \le \tfrac14$，故边界方程在 $\tau > 1$ 时无解。直接求球面上的极小点（它们有 $\tau = 1$，$p_2 = \pm\sqrt{\Delta^2 - p_1^2}$），并用一句话说明球对一个梯度看不见的负曲率方向做了什么。
   :exlabel:`ex_mdl-gradient-based-optimization-trust-region-saddle`

[Discussions](https://d2l.discourse.group/t/36879)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §35.2]{.kicker}

Curvature Methods: Newton, Quasi-Newton, and Trust Regions<br>**Newton's step · affine invariance · quadratic convergence · BFGS · trust-region subproblem**
:::
:::

::: {.slide title="尊重曲率 vs. 建模曲率"}
[Motivation]{.kicker}

::: {.cols .vc}
::: {.col}
On $f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$ from $(1, 1)$, modeling curvature transforms the iteration count:

- **Gradient Descent ($6{,}908$ steps):** Uses a single scalar ceiling $L = 1000$, so the steep axis caps $\eta < 2/L$ while the flat axis crawls.
- **Heavy-Ball Momentum ($315$ steps):** Uses $\mu = 1, L = 1000$ to equalize mode decay to $\sqrt{\kappa}$.
- **Newton's Method ($1$ step):** Uses the full Hessian $\nabla^2 f = \mathrm{diag}(1, 1000)$ to rescale each coordinate by its exact curvature.
:::

::: {.col .fig .big}
@fig:ch35-opt-curvature-vs-first-order
:::
:::
:::

::: {.slide title="二阶泰勒模型与牛顿步"}
[Newton's Method]{.kicker}

::: {.cols .vc}
::: {.col}
**牛顿法**在 $\mathbf{x}_k$ 附近最小化局部二次泰勒逼近 $m_k(\mathbf{p})$：

$$m_k(\mathbf{p}) = f(\mathbf{x}_k) + \mathbf{g}_k^\top \mathbf{p} + \tfrac12\,\mathbf{p}^\top \nabla^2 f(\mathbf{x}_k)\,\mathbf{p}$$

- **唯一的碗形极小：** 当 $\nabla^2 f(\mathbf{x}_k) \succ \mathbf{0}$，令 $\nabla m_k(\mathbf{p}) = \mathbf{0}$ 得 $\mathbf{x}_{k+1} = \mathbf{x}_k - (\nabla^2 f(\mathbf{x}_k))^{-1}\nabla f(\mathbf{x}_k)$。
- **天然的单位步长：** 逆黑塞自动设定步的方向与物理单位（$\eta = 1$）。
:::

::: {.col .fig}
@fig:ch35-opt-newton-quadratic-model
:::
:::
:::

::: {.slide title="预条件最陡下降与几何"}
[Newton's Method]{.kicker}

::: {.cols .vc}
::: {.col}
对任何对称正定预条件子 $\mathbf{P} \succ \mathbf{0}$，步 $\mathbf{d} = -\mathbf{P}^{-1}\nabla f(\mathbf{x})$ 是 Mahalanobis 范数 $\|\mathbf{d}\|_{\mathbf{P}} = \sqrt{\mathbf{d}^\top \mathbf{P}\mathbf{d}}$ 下的最陡下降：

$$\nabla f(\mathbf{x})^\top \mathbf{d} = -\nabla f(\mathbf{x})^\top \mathbf{P}^{-1}\nabla f(\mathbf{x}) < 0$$

- **统一优化家族：** $\mathbf{P} = \mathbf{I}$ 还原 GD；对角 $\mathbf{P}$ 给出 AdaGrad/Adam；$\mathbf{P} = \nabla^2 f(\mathbf{x}_k)$ 给出牛顿法。
:::

::: {.col .fig}
@fig:ch35-opt-mahalanobis-steepest
:::
:::
:::

::: {.slide title="仿射不变性消除条件数"}
[Newton's Method]{.kicker}

::: {.cols .vc}
::: {.col}
在任何可逆坐标变换 $\mathbf{x} = \mathbf{T}\mathbf{y}$（令 $h(\mathbf{y}) = f(\mathbf{T}\mathbf{y})$）下，梯度与黑塞变换为 $\nabla h = \mathbf{T}^\top \nabla f$，$\nabla^2 h = \mathbf{T}^\top \nabla^2 f\,\mathbf{T}$，因此：

$$\mathbf{T}\mathbf{y}_{k+1} = \mathbf{x}_k - \big(\nabla^2 f(\mathbf{x}_k)\big)^{-1}\nabla f(\mathbf{x}_k) = \mathbf{x}_{k+1}$$

- **完全的 $\kappa$ 不变性：** 由于 $\mathbf{T} = \mathbf{A}^{-1/2}$ 能把任一拉长二次型山谷 $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ 映为各向同性球（$\kappa = 1$），牛顿轨迹对条件数完全无感。
:::

::: {.col .fig}
@fig:ch35-opt-affine-invariance
:::
:::
:::

::: {.slide title="局部二次收敛：误差分解"}
[Convergence Proof]{.kicker}

在非二次极小点 $\mathbf{x}^\star$（$f(\mathbf{x}^\star) = \mathbf{0}$）附近，误差 $\mathbf{e}_k = \mathbf{x}_k - \mathbf{x}^\star$ 收缩得多快？

- **第 1 步：用 $\mathbf{x}_k$ 处黑塞表达新误差：** 从牛顿更新中减去 $\mathbf{x}^\star$ 并提出 $(\nabla^2 f_k)^{-1}$：
  $$\mathbf{e}_{k+1} = \mathbf{e}_k - (\nabla^2 f_k)^{-1}\mathbf{g}_k = (\nabla^2 f_k)^{-1}\Big[\nabla^2 f_k\,\mathbf{e}_k - \big(\nabla f(\mathbf{x}_k) - \nabla f(\mathbf{x}^\star)\big)\Big]$$
- **第 2 步：应用微积分基本定理：** 把梯度差写成沿 $\mathbf{x}^\star + t\mathbf{e}_k$ 线段黑塞的积分：
  $$\nabla f(\mathbf{x}_k) - \nabla f(\mathbf{x}^\star) = \int_0^1 \nabla^2 f(\mathbf{x}^\star + t\mathbf{e}_k)\,\mathbf{e}_k\,dt$$
- **第 3 步：合并积分内：** 方括号残差为 $\int_0^1 \big[\nabla^2 f(\mathbf{x}_k) - \nabla^2 f(\mathbf{x}^\star + t\mathbf{e}_k)\big]\mathbf{e}_k\,dt$。
:::

::: {.slide title="局部二次收敛：数字翻倍"}
[Convergence Proof]{.kicker}

::: {.cols .vc}
::: {.col}
当 $\nabla^2 f(\mathbf{x}) \succeq \mu\mathbf{I}$ 且 $\nabla^2 f$ 在 $\mathbf{x}^\star$ 附近为 $L_2$-Lipschitz 时，积分残差至多为 $\tfrac{L_2}{2}\|\mathbf{e}_k\|^2$：

$$\|\mathbf{e}_{k+1}\| \le \frac{L_2}{2\mu}\,\|\mathbf{e}_k\|^2$$

- **有效数字翻倍：** 一旦缩放误差 $\frac{L_2}{2\mu}\|\mathbf{e}_k\| < 10^{-1}$，每个牛顿步对误差平方（$10^{-1} \to 10^{-2} \to 10^{-4} \to 10^{-8} \to 10^{-16}$）。
- **阻尼牛顿：** 远离 $\mathbf{x}^\star$ 时，沿 $\mathbf{p}_k$ 的 Armijo 回溯保证下降，并在 $\mathbf{x}^\star$ 附近自动接受 $\alpha_k = 1$。
:::

::: {.col .fig}
@fig:ch35-opt-quadratic-doubling-digits
:::
:::
:::

::: {.slide title="山谷与逻辑损失上的牛顿法"}
[Empirical Verification]{.kicker}

我们在 $\kappa = 1000$ 的二次型 $\mathrm{diag}(1, 1000)$ 与 $\ell_2$ 正则化逻辑回归（$n = 200$ 样本、$d = 5$ 权重、$\nu = 0.1$）上检验牛顿法：

@!gradient-based-optimization-newton

- 在 $\kappa = 1000$ 的山谷上，1 个牛顿步取代 $6{,}908$ 步梯度下降。
- 在非二次逻辑损失上，$\|\nabla f\|$ 每步平方（$10^{-1}$ $\to$ $10^{-2}$ $\to$ $10^{-3}$ $\to$ $10^{-6}$ $\to$ $10^{-11}$ $\to$ $10^{-17}$），6 个线性求解完成与 $4{,}000$ 步梯度下降相当的工作。
:::

::: {.slide title="精确牛顿法为何在深度学习尺度上失败"}
[Computational Cost]{.kicker}

::: {.cols .vc}
::: {.col}
- **二次内存与立方算力：** 存储 $\nabla^2 f(\mathbf{x}_k)$ 每步需要 $O(d^2)$ 内存，解 $(\nabla^2 f_k)\mathbf{p}_k = -\mathbf{g}_k$ 需要 $O(d^3)$ 次 FLOPs。
- **尺度墙：** 对 $d = 10^4$ 线性层尚可管理（$400\text{ MB}$），但 $d = 10^8$ 的 ConvNet/ViT 需要 $40\text{ PB}$，$d = 10^{11}$ 的 LLM 需要 $10^{33}\text{ FLOPs}$。
- **补救：** 低内存拟牛顿更新（L-BFGS）与对角/Kronecker 预条件子。
:::

::: {.col .fig .big}
@fig:ch35-opt-hessian-scale-wall
:::
:::
:::

::: {.slide title="非凸曲面上的鞍点吸引"}
[Nonconvex Pitfalls]{.kicker}

::: {.cols .vc}
::: {.col}
因为牛顿跳到 $\nabla m_k(\mathbf{p}) = \mathbf{0}$，每当 $\nabla^2 f$ 有负特征值，它就受鞍点与众数吸引：

$$y_{k+1} = y_k - \frac{-\sin y_k}{-\cos y_k} = y_k - \tan y_k \approx -\frac{y_k^3}{3}$$

- **方向错误的步：** 在 $f(x,y) = \tfrac12 x^2 + \cos y$ 的 $(0.5, 0.3)$ 处，把 $-\sin y$ 除以 $f_{yy} = -\cos y < 0$ 翻转了更新符号，把牛顿拉上坡进鞍点 $(0, 0)$。
:::

::: {.col .fig}
@fig:ch35-opt-saddle-wrong-way
:::
:::
:::

::: {.slide title="鞍点附近牛顿法 vs. 梯度下降"}
[Nonconvex Pitfalls]{.kicker}

在 $f(x, y) = \tfrac12 x^2 + \cos y$ 上从 $(0.5, 0.3)$ 同时启动两种方法，展示了更丰富的局部模型如何收敛到更差驻点：

@!mdl-gradient-based-optimization-newton-s-method-1

::: {.d2l-note .warn}
牛顿法三步入鞍点 $(0, 0)$（$f = 1$），而梯度下降（$\eta = 1$）沿负梯度下山到达全局极小值 $(0, \pi)$（$f = -1$）。
:::
:::

::: {.slide title="从梯度推断曲率：割线规则"}
[Quasi-Newton Methods]{.kicker}

::: {.cols .vc}
::: {.col}
在一维中，**割线法**从最近两个梯度估计 $f''(x_k)$：

$$h_k = \frac{f'(x_k) - f'(x_{k-1})}{x_k - x_{k-1}}, \qquad x_{k+1} = x_k - \frac{f'(x_k)}{h_k}$$

- **超线性收敛：** 误差满足 $e_{k+1} \approx C e_k e_{k-1}$，每步使有效数字按黄金比例 $\approx 1.618$ 相乘，仅用一阶导数。
:::

::: {.col .fig}
@fig:ch35-opt-secant-chord-slope
:::
:::
:::

::: {.slide title="多元割线方程与 BFGS"}
[Quasi-Newton Methods]{.kicker}

在 $d$ 维，**拟牛顿法**维护对称正定近似 $\mathbf{M}_k \approx (\nabla^2 f(\mathbf{x}_k))^{-1}$，并从观察到的步长与梯度差更新它：

$$\mathbf{s}_k = \mathbf{x}_{k+1} - \mathbf{x}_k, \qquad \mathbf{y}_k = \nabla f(\mathbf{x}_{k+1}) - \nabla f(\mathbf{x}_k)$$

- **割线方程：** 在二次型 $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ 上，$\mathbf{y}_k = \mathbf{A}\mathbf{s}_k$，我们要求 $\mathbf{M}_{k+1}$ 把 $\mathbf{y}_k$ 映回 $\mathbf{s}_k$：
  $$\mathbf{M}_{k+1}\,\mathbf{y}_k = \mathbf{s}_k$$
- **BFGS 更新：** 因为 $d$ 个方程不能唯一确定 $d \times d$ 对称矩阵，**BFGS** 选择（在加权 Frobenius 范数下）距 $\mathbf{M}_k$ 最近、满足 $\mathbf{M}_{k+1}\mathbf{y}_k = \mathbf{s}_k$ 的对称矩阵：
  $$\mathbf{M}_{k+1} = \big(\mathbf{I} - \gamma_k\mathbf{s}_k\mathbf{y}_k^\top\big)\,\mathbf{M}_k\,\big(\mathbf{I} - \gamma_k\mathbf{y}_k\mathbf{s}_k^\top\big) + \gamma_k\mathbf{s}_k\mathbf{s}_k^\top, \qquad \gamma_k = \frac{1}{\mathbf{y}_k^\top \mathbf{s}_k}$$
:::

::: {.slide title="BFGS 如何保持正定性"}
[Quasi-Newton Methods]{.kicker}

::: {.cols .vc}
::: {.col}
令 $\mathbf{w} = (\mathbf{I} - \gamma_k\mathbf{y}_k\mathbf{s}_k^\top)\mathbf{z}$ 且 $\gamma_k = 1/(\mathbf{y}_k^\top\mathbf{s}_k)$，BFGS 二次型为：

$$\mathbf{z}^\top \mathbf{M}_{k+1}\mathbf{z} = \mathbf{w}^\top \mathbf{M}_k\mathbf{w} + \gamma_k(\mathbf{s}_k^\top\mathbf{z})^2$$

- **先擦后写：** $(\mathbf{I} - \gamma_k\mathbf{y}_k\mathbf{s}_k^\top)$ 消去 $\mathbf{y}_k$，而 $+\gamma_k\mathbf{s}_k\mathbf{s}_k^\top$ 写入 $\mathbf{M}_{k+1}\mathbf{y}_k = \mathbf{s}_k$。
- **曲率条件：** 只要 $\mathbf{M}_k \succ \mathbf{0}$ 且 $\mathbf{y}_k^\top\mathbf{s}_k > 0$（由 Wolfe 线搜索强制），$\mathbf{M}_{k+1} \succ \mathbf{0}$ 有保证。
:::

::: {.col .fig}
@fig:ch35-opt-bfgs-erase-write
:::
:::
:::

::: {.slide title="BFGS 在 d 步内复原精确逆黑塞"}
[Quasi-Newton Methods]{.kicker}

在 $\mathbf{A} = \mathrm{diag}(1, 10)$ 上从 $(1, 1)$ 出发、$\mathbf{M}_0 = \mathbf{I}$、精确线搜索，BFGS 第一步探测陡方向，第二步精确地复原 $\mathbf{A}^{-1} = \mathrm{diag}(1, 0.1)$：

@!mdl-gradient-based-optimization-bfgs-1

- **大 $d$ 的 L-BFGS：** 存储稠密 $d \times d$ 矩阵 $\mathbf{M}_k$ 仍需 $O(d^2)$ 内存。**L-BFGS** 只存最近 $m$ 对 $\{(\mathbf{s}_j, \mathbf{y}_j)\}$，以 $O(md)$ 时间与内存应用 $\mathbf{M}_k\mathbf{g}_k$——适合确定性问题，但 $\mathbf{y}_k$ 中的小批量噪声使它易受攻击。
:::

::: {.slide title="信赖域方法：限制模型半径"}
[Trust Regions]{.kicker}

牛顿法在 $\tfrac12 x^2 + \cos y$ 的鞍点处失足，因为它信任其局部泰勒近似于整个 $\mathbb{R}^d$。**信赖域方法**保留完整二次模型（包括负曲率方向），同时把步 $\mathbf{p}$ 限制在半径 $\Delta_k$ 的球内：

$$\min_{\|\mathbf{p}\| \le \Delta_k} m_k(\mathbf{p}) = f(\mathbf{x}_k) + \mathbf{g}_k^\top\mathbf{p} + \tfrac12\,\mathbf{p}^\top\mathbf{B}_k\mathbf{p}$$

- **总良定：** 闭球 $\{\mathbf{p} : \|\mathbf{p}\| \le \Delta_k\}$ 紧且 $m_k$ 连续，子问题的全局极小总存在——即使 $\mathbf{B}_k = \nabla^2 f(\mathbf{x}_k)$ 不定或负定。
- **逃离鞍点：** 沿 $\mathbf{B}_k$ 的任一负特征值特征方向，二次模型向下弯球内最小化 $m_k$ 自动把 $\mathbf{p}$ 推到边界 $\|\mathbf{p}\| = \Delta_k$ 处，远离鞍点。
:::

::: {.slide title="信赖域球的最优性条件"}
[Trust Regions]{.kicker}

::: {.cols .vc}
::: {.col}
向量 $\|\mathbf{p}\| \le \Delta$ 在球内全局极小化 $m_k(\mathbf{p})$，当且仅当存在 $\tau \ge 0$ 满足：

$$(\mathbf{B} + \tau\mathbf{I})\,\mathbf{p} = -\mathbf{g}, \quad \mathbf{B} + \tau\mathbf{I} \succeq \mathbf{0}, \quad \tau(\Delta - \|\mathbf{p}\|) = 0$$

- **内部（$\tau = 0$）：** 当 $\mathbf{B} \succ \mathbf{0}$ 且 $\|\mathbf{B}^{-1}\mathbf{g}\| \le \Delta$ 时，取纯牛顿步。
- **边界（$\tau > -\lambda_{\min}(\mathbf{B})$）：** 把所有特征值上移直到 $\mathbf{B} + \tau\mathbf{I} \succ \mathbf{0}$ 且 $\|(\mathbf{B} + \tau\mathbf{I})^{-1}\mathbf{g}\| = \Delta$，把负曲率方向翻转为逃离鞍点。
:::

::: {.col .fig}
@fig:ch35-opt-trust-region-damping
:::
:::
:::

::: {.slide title="用信赖域步逃离鞍点"}
[Trust Regions]{.kicker}

在 $f(x,y) = \tfrac12 x^2 + \cos y$ 的 $\mathbf{x}_0 = (0.5, 0.3)$ 处、半径 $\Delta = 0.5$ 时解信赖域子问题：

- **局部导数：** $\mathbf{g} = (0.5, -0.296)$ 与 $\mathbf{B} = \mathrm{diag}(1, -0.955)$。
- **正定阈值：** 要求 $\mathbf{B} + \tau\mathbf{I} = \mathrm{diag}(1 + \tau,\, \tau - 0.955) \succeq \mathbf{0}$ 迫使 $\tau \ge 0.955 > 0$，故步必在边界 $\|\mathbf{p}\| = 0.5$ 上。
- **边界系统：** 解 $(1 + \tau)p_1 = -0.5$ 与 $(\tau - 0.955)p_2 = 0.296$，受制于 $p_1^2 + p_2^2 = 0.25$：
  $$\tau \approx 1.60, \qquad \mathbf{p} \approx (-0.19,\, +0.46), \qquad \mathbf{x}_1 = \mathbf{x}_0 + \mathbf{p} \approx (0.31,\, 0.76)$$
- **与牛顿对比：** 无约束牛顿步到 $(-0.5, -0.31)$ *冲向*，而平移矩阵 $(\mathbf{B} + \tau\mathbf{I}) \succ \mathbf{0}$ 翻转 $p_2$ 符号，*远离*鞍点移动，把 $f$ 从 $1.080$ 降到 $0.771$。
:::

::: {.slide title="经吻合比的自适应半径控制"}
[Trust Regions]{.kicker}

计算候选步 $\mathbf{p}_k$ 后，算法比较实际损失下降与二次模型预测的下降：

$$r_k = \frac{f(\mathbf{x}_k) - f(\mathbf{x}_k + \mathbf{p}_k)}{m_k(\mathbf{0}) - m_k(\mathbf{p}_k)}$$

@!mdl-gradient-based-optimization-the-trust-region-step-at-a-saddle-2

- 当边界处 $r_k > 0.75$ 时，$\Delta_k$ 加倍（$0.5 \to 1 \to 2$）；一旦牛顿步装入球内（$k \ge 3$），$\tau = 0$，方法变为纯牛顿，6 步到达 $(0, \pi)$。
:::

::: {.slide title="轨迹对比：牛顿法 vs. 信赖域"}
[Trust Regions]{.kicker}

::: {.cols .vc}
::: {.col}
- **面板 局部鞍点曲面：** 在 $(0.5, 0.3)$ 处，二次模型 $m_0(\mathbf{p})$ 是双曲鞍点。纯牛顿跳到原点处它的驻点，而在球 $\|\mathbf{p}\| \le 0.5$ 内极小化 $m_0$ 沿向下弯的 $y$ 轴。
- **面板 全局轨迹：** 信赖域两步逃出不定区，扩张 $\Delta$，从第四步起取纯牛顿步（$\tau = 0$），二次收敛到全局极小值 $(0, \pi)$。
:::

::: {.col .fig}
@fig:mdl-opt-trust-region-saddle
:::
:::
:::

::: {.slide title="概念检查：曲率、代价与阻尼"}
[Concept Check]{.kicker}

检验你对二阶与拟牛顿方法的理解：

1. 设牛顿法已进入二次收敛盆地，缩放误差 $\frac{L_2}{2\mu}\|\mathbf{e}_k\| = 10^{-1}$。到达 $10^{-8}$ 需要多少个牛顿步，与 $\kappa = 10^3$ 的梯度下降相比？
2. 在 $\mathbf{B} = \mathrm{diag}(1, 4)$、$\mathbf{g} = (1, 4)$、半径 $\Delta = 2$ 的信赖域子问题中，最优乘子 $\tau$ 与步 $\mathbf{p}$ 是什么？
3. 为什么 BFGS 需要曲率条件 $\mathbf{y}_k^\top \mathbf{s}_k > 0$？

::: {.d2l-note .fragment .fade-up}
**答案：** **(1) 3 个牛顿步：** 缩放误差每步平方（$10^{-1}$ $\to$ $10^{-2}$ $\to$ $10^{-4}$ $\to$ $10^{-8}$）。$\kappa = 10^3$ 的梯度下降每位数字约需 $1{,}150$ 步，七位数字约 **$8{,}050$ 步**。**(2) $\tau = 0$ 与 $\mathbf{p} = (-1, -1)$：** 此处 $\mathbf{B} \succ \mathbf{0}$ 且无约束牛顿步 $-\mathbf{B}^{-1}\mathbf{g} = (-1, -1)$ 范数为 $\sqrt{2} \approx 1.414 < \Delta = 2$，严格位于球内。**(3) 为保持 $\mathbf{M}_{k+1} \succ \mathbf{0}$：** 在二次型 $\mathbf{z}^\top\mathbf{M}_{k+1}\mathbf{z} = \mathbf{w}^\top\mathbf{M}_k\mathbf{w} + (\mathbf{s}_k^\top\mathbf{z})^2/(\mathbf{y}_k^\top\mathbf{s}_k)$ 中，正定性当且仅当 $\mathbf{y}_k^\top\mathbf{s}_k > 0$ 才保持。
:::
:::

::: {.slide title="总结：二阶与曲率方法"}
[Key Takeaways]{.kicker}

| Method | Step / Subproblem | Convergence Rate | Per-Step Memory & Compute | Deep Learning Role & Limitation |
| :--- | :--- | :--- | :--- | :--- |
| **Pure Newton** | $\mathbf{p}_k = -(\nabla^2 f_k)^{-1}\mathbf{g}_k$ | Quadratic ($\|\mathbf{e}_{k+1}\| \le \frac{L_2}{2\mu}\|\mathbf{e}_k\|^2$), affine-invariant | $O(d^2)$ memory, $O(d^3)$ solve | Prohibitive for large $d$; attracted to saddle points |
| **Damped Newton** | $\mathbf{x}_k + \alpha_k \mathbf{p}_k$ via Armijo line search | Global descent when $\nabla^2 f_k \succ \mathbf{0}$; local quadratic ($\alpha_k = 1$) | $O(d^2)$ memory, $O(d^3)$ solve | Prevents overshooting far from $\mathbf{x}^\star$, still needs $\nabla^2 f_k \succ \mathbf{0}$ |
| **BFGS / L-BFGS** | Rank-2 update solving $\mathbf{M}_{k+1}\mathbf{y}_k = \mathbf{s}_k$ | Superlinear ($d$ steps on $d$-D quadratic) | BFGS: $O(d^2)$; L-BFGS: $O(md)$ | Standard for deterministic medium-scale fits; sensitive to minibatch noise |
| **Trust Region** | $\min_{\|\mathbf{p}\| \le \Delta_k} m_k(\mathbf{p})$ $\iff$ $(\mathbf{B}_k + \tau\mathbf{I})\mathbf{p} = -\mathbf{g}_k$ | Escapes negative-curvature saddles; local quadratic | Subproblem solve per step | Motivated spectral damping ($\mathbf{B} + \tau\mathbf{I}$) in second-order preconditioners |
:::