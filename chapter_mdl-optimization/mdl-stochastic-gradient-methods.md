# 随机梯度方法
:label:`sec_mdl-stochastic-gradient-methods`

训练神经网络几乎从不使用损失的精确梯度。它不会在每次更新时遍历整个数据集，而是每一步都在一个几百个样本的随机小批量（minibatch）上计算梯度。到目前为止的每一节都假设梯度是精确的：在那里，曲率决定所需步数，凸性保证任何驻点都是全局极小值点。而小批量梯度平均而言方向正确，却带有噪声，这种噪声把优化的核心问题从"一次运行需要多少步"变成了"它能离极小值点多近"。本节要问的是：梯度噪声的代价是什么，我们如何克服它。

连最简单的损失都能揭示这一代价。考虑 $f(x) = \tfrac12 x^2$，其极小值点为 $0$，并假设我们在每一步梯度上加入方差为 1 的独立噪声，同时以固定步长 $\eta = 0.1$ 前进。若梯度精确，每步会把 $x$ 缩小十分之一，使迭代点任意接近 $0$。而在带噪梯度下，迭代点永不平静：其均方收敛到 $0.1/1.9 \approx 0.053$，于是无论走多少步，它总在离极小值点大约 $0.23$ 处游荡。决定损失能降到多低的量有三个：噪声的大小、步长，以及我们负担得起的步数。

我们首先量化一个小批量梯度的噪声。在一个二次目标上，我们随后计算固定步长会停滞在哪里、走到那里需要多少步。接着，我们说明衰减的步长如何消除这一停滞、$1/k$ 时间表需要多大的常数，然后在凸与非凸损失上，为调到固定预算的常数步所达到的误差给出上界。最后，我们说明如何用一份存储的快照梯度，在有限训练集上抵消噪声。贯穿全节有三点值得记住：噪声地板与步长成正比；$1/k$ 时间表需要足够大的常数才能达到其速率；固定预算 $K$ 步要求的步长与 $1/\sqrt{K}$ 成正比。关于方差缩减的最后一小节在初次阅读时可以跳过。

```{.python .input #mdl-stochastic-gradient-methods-stochastic-gradient-methods}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #mdl-stochastic-gradient-methods-stochastic-gradient-methods}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #mdl-stochastic-gradient-methods-stochastic-gradient-methods}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #mdl-stochastic-gradient-methods-stochastic-gradient-methods}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 小批量梯度
:label:`subsec_mdl-stochastic-gradients`

### 完整梯度的代价

一个典型的训练目标是对 $n$ 个样本的损失取平均，

$$
f(\mathbf{x}) = \frac{1}{n} \sum_{i=1}^n f_i(\mathbf{x}),
$$

其中 $f_i$ 是第 $i$ 个样本上的损失，$\mathbf{x} \in \mathbb{R}^d$ 是模型参数。因为它的梯度
$\nabla f = \tfrac1n \sum_i \nabla f_i$ 也是一个平均，求值它需要触及全部 $n$ 个样本。当 $n = 10^9$ 时，梯度下降的单步就要完整扫描一遍数据集，而梯度下降通常需要数千步。即便是本章的贯穿示例 $\tfrac12(x_1^2 + 1000\,x_2^2)$——两个方向的曲率相差 $1000$ 倍——其最优固定步长也需要约 $7{,}000$ 次迭代才能把误差缩小一百万倍（:numref:`sec_mdl-gradient-based-optimization`）。**随机梯度下降**（SGD）通过用 $b$ 个下标的随机**小批量** $\mathcal{B}$ 上的平均替代完整平均来避免这一代价，

$$
\hat{\mathbf{g}}_b(\mathbf{x}) = \frac{1}{b} \sum_{i \in \mathcal{B}} \nabla f_i(\mathbf{x}),
\qquad
\mathbf{x}_{k+1} = \mathbf{x}_k - \eta_k\, \hat{\mathbf{g}}_b(\mathbf{x}_k).
$$
:eqlabel:`eq_mdl-opt-minibatch`

现在每一步只查看 $b$ 个样本而非 $n$ 个：在 $10^9$ 个样本中取 $b = 256$ 的小批量，比一次完整扫描便宜约四百万倍。在本节中，$k$ 为优化步的下标，步长 $\eta_k$ 可以随 $k$ 变化。为了便于分析，我们在每一步抽取一个全新小批量，其 $b$ 个下标在 $\{1, \ldots, n\}$ 上独立且均匀分布（有放回抽样）。真实的训练循环通常打乱数据集并无放回抽样，这会把下文推导的梯度方差乘上因子 $(n-b)/(n-1)$——只要 $b \ll n$，该因子就接近 1（:numref:`sec_sgd`）。

### 无偏性与 $1/b$ 定律

一个小批量梯度有多准确？两个量刻画它的品质：它的均值——告诉我们它平均而言是否指向正确方向；以及它与真实梯度之间的均方距离——我们称之为它的*噪声功率*。噪声功率取决于各个样本梯度围绕其均值的散布宽度，用它们的协方差矩阵来度量。

**命题（小批量梯度无偏，噪声功率为
$\operatorname{tr}\boldsymbol{\Sigma}/b$）。** *固定 $\mathbf{x}$，令*

$$
\boldsymbol{\Sigma} = \frac{1}{n} \sum_{i=1}^n \big(\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x})\big)\big(\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x})\big)^\top
$$

*为单个均匀抽取的样本梯度的协方差。如果 $\mathcal{B}$ 的 $b$ 个下标在 $\{1, \ldots, n\}$ 上独立且均匀分布，则*

$$
\mathbb{E}\big[\hat{\mathbf{g}}_b(\mathbf{x})\big] = \nabla f(\mathbf{x}),
\qquad
\mathbb{E}\big[\|\hat{\mathbf{g}}_b(\mathbf{x}) - \nabla f(\mathbf{x})\|^2\big] = \frac{\operatorname{tr} \boldsymbol{\Sigma}}{b}.
$$
:eqlabel:`eq_mdl-opt-variance`

**证明。** 对单个均匀下标 $i$，
$\mathbb{E}[\nabla f_i(\mathbf{x})] = \tfrac1n \sum_i \nabla f_i(\mathbf{x}) = \nabla f(\mathbf{x})$。
因此小批量中的每一项均值都是 $\nabla f(\mathbf{x})$，其平均亦然。由于 $b$ 个下标相互独立且每项协方差为 $\boldsymbol{\Sigma}$，它们之和的协方差为 $b\boldsymbol{\Sigma}$，除以 $b$ 后协方差按 $1/b^2$ 缩放，得到 $\boldsymbol{\Sigma}/b$。最后，任何均值为零的随机向量其期望范数平方等于其协方差矩阵的迹。
$\blacksquare$

在优化过程中，$\mathbf{x}$ 是当前迭代点 $\mathbf{x}_k$，且小批量与过去的步骤独立抽取，所以两条恒等式都在给定 $\mathbf{x}_k$ 的条件下成立。注意无偏性依赖于均匀抽样：若某个采样器以概率 $p_i$ 抽取样本 $i$，则每个梯度必须按 $1/(np_i)$ 加权，估计量才保持无偏。

由于噪声功率按 $1/b$ 衰减，其均方根幅度只按 $1/\sqrt{b}$ 衰减：要把梯度噪声缩小十倍，每步需要的样本数要多上一百倍。与此同时，真实梯度信号的范数平方 $\|\nabla f\|^2$ 与批量大小无关。在批量
$b_{\textrm{noise}} = \operatorname{tr}\boldsymbol{\Sigma}/\|\nabla f\|^2$
处，信号与噪声功率相等，正文称之为*梯度噪声尺度*（:numref:`sec_batch_size`）；练习 :exref:`ex_mdl-gradient-based-optimization-use-eqref-eq-mdl` 推导其按曲率加权的对应量。

为了看清在具体数据上这一噪声有多大，我们搭建一个小型逻辑回归问题，并在下文的步长实验中复用它。它有 $n = 200$ 个标准正态特征的样本 $\mathbf{a}_i \in \mathbb{R}^5$，标签 $y_i \in \{-1, +1\}$ 由真实权重为 $(1, -2, 1.5, 0, 2)$ 的逻辑模型生成，损失带正则化项

$$
f(\mathbf{x}) = \frac{1}{n} \sum_{i=1}^n \log\big(1 + e^{-y_i \mathbf{a}_i^\top \mathbf{x}}\big) + \frac{0.1}{2} \|\mathbf{x}\|^2.
$$

二次惩罚项使 $f$ 成为 $\mu \ge 0.1$ 的强凸函数。样本 $i$ 的梯度为
$\nabla f_i(\mathbf{x}) = -y_i s_i \mathbf{a}_i + 0.1\,\mathbf{x}$，其中
$s_i = 1/(1 + e^{y_i \mathbf{a}_i^\top \mathbf{x}})$ 是模型赋予错误标签的概率。下面的代码单元生成数据集，定义损失，并配一个向量化辅助函数，把全部 $n$ 个逐样本梯度作为 $n \times d$ 矩阵的各行返回。

```{.python .input #mdl-stochastic-gradient-methods-unbiasedness-and-the-1-b-law-1}
n, d, reg = 200, 5, 0.1                          # examples, parameters, l2 weight
x_true = np.array([1.0, -2.0, 1.5, 0.0, 2.0])
rng = np.random.default_rng()
A = rng.normal(size=(n, d))                       # row i: the features a_i
y = np.where(rng.random(n) < 1 / (1 + np.exp(-A @ x_true)), 1.0, -1.0)

def loss(x, A, y, reg):
    """The regularized logistic loss f(x)."""
    return np.mean(np.log1p(np.exp(-y * (A @ x)))) + 0.5 * reg * x @ x

def example_grads(x, A, y, reg):
    """The n x d matrix whose row i is the gradient of f_i at x."""
    s = 1 / (1 + np.exp(y * (A @ x)))             # probability of the wrong label
    return -(y * s)[:, None] * A + reg * x
```

由于命题本身是精确的，模拟主要作为健全性检查，并展示在这个问题上 $\operatorname{tr}\boldsymbol{\Sigma}$ 的实际量级。下面对每个批量大小在 $\mathbf{x} = \mathbf{0}$ 处评估 $10{,}000$ 个随机小批量，并将经验误差与 $\operatorname{tr}\boldsymbol{\Sigma}/b$ 比较。

```{.python .input #gradient-based-optimization-sgd-variance}
G = example_grads(np.zeros(d), A, y, reg)        # per-example gradients at x = 0
g = G.mean(axis=0)                                # the full gradient
tr_sigma = ((G - g)**2).sum(axis=1).mean()
print(f'tr Sigma = {tr_sigma:.3f}')
for b in [1, 4, 16, 64]:
    idx = rng.integers(0, n, size=(10000, b))    # minibatches, with replacement
    err = ((G[idx].mean(axis=1) - g)**2).sum(axis=1).mean()
    print(f'b = {b:2d}: measured {err:.4f}, tr Sigma / b = {tr_sigma / b:.4f}, '
          f'ratio {err * b / tr_sigma:.3f}')
```

单样本噪声功率 $\operatorname{tr}\boldsymbol{\Sigma}$ 约为 $1.1$，而且在全部四个批量大小上，测得的误差与 $\operatorname{tr}\boldsymbol{\Sigma}/b$ 的偏差都在抽样涨落的几个百分点之内。知道了单步的噪声，我们接下来问：在一次完整的优化运行中，这些噪声会造成什么。

### 噪声地板

梯度噪声会在多步之间被平均掉，还是会累积？:numref:`sec_sgd` 曾测量 SGD 在山谷中稳定下来的云团并推导其半径。这里我们把整条轨迹以闭式解出，这同时告诉我们到达那片云需要多少步。最简单的情形已经包含全部机制：一个二次函数的某个坐标，$f(x) = \tfrac12 \lambda x^2$，曲率 $\lambda > 0$，极小值点为 $0$。把随机梯度建模为真实梯度 $\lambda x_k$ 加上随机噪声 $\xi_k$，后者在给定 $x_k$ 时均值为零、方差为 $\sigma^2$。这里 $\sigma^2$ 扮演 $\boldsymbol{\Sigma}/b$ �个对角元的角色，因此每个与 $\sigma^2$ 成正比的量都按 $1/b$ 缩放。一步 SGD 读作

$$
x_{k+1} = x_k - \eta\,(\lambda x_k + \xi_k) = \rho\, x_k - \eta\, \xi_k,
\qquad \rho = 1 - \eta\lambda.
$$

每一步中，确定性部分像精确梯度下降那样把迭代点按因子 $\rho$ 拉向极小值点，而随机部分则给出一记随机冲量 $-\eta\xi_k$。为追踪迭代点的大小，我们跟随它的二阶矩 $e_k = \mathbb{E}[x_k^2]$。把更新式平方并取期望，交叉项 $-2\rho\eta\,\mathbb{E}[x_k \xi_k]$ 因 $\xi_k$ 在给定 $x_k$ 时均值为零而消失，剩下

$$
e_{k+1} = \rho^2 e_k + \eta^2 \sigma^2.
$$

每一步把二阶矩收缩 $\rho^2$ 倍，并注入新的噪声功率 $\eta^2\sigma^2$。本节几乎每一个结论都能从这一条递推式读出。带常数驱动项的线性递推可通过求其不动点 $V$ 求解，其中 $V = \rho^2 V + \eta^2\sigma^2$。把不动点方程从递推式中减去可知余项 $e_k - V$ 每步按 $\rho^2$ 缩小，得到

$$
e_k = V + \rho^{2k}\,(e_0 - V)
$$
:eqlabel:`eq_mdl-opt-noise-floor-trajectory`

其中**噪声地板**为

$$
V = \frac{\eta^2 \sigma^2}{1 - \rho^2}
= \frac{\eta\, \sigma^2}{\lambda\, (2 - \eta\lambda)}
\;\approx\; \frac{\eta\, \sigma^2}{2\lambda}
\qquad (\eta\lambda \ll 1).
$$
:eqlabel:`eq_mdl-opt-noise-ball`

地板随步长和噪声方差线性增长，随曲率反比缩小。两个公式都要求 $0 < \eta < 2/\lambda$，与二次函数上精确梯度下降相同的稳定性上限；超过它，即便没有噪声，二阶矩也会发散。

轨迹清晰地分为两个阶段。暂态 $\rho^{2k}(e_0 - V)$ 按几何速度衰减，正如确定性梯度下降；而地板 $V$ 纯粹是噪声的效应。远离极小值点时，暂态占主导，SGD 的表现与梯度下降非常相似。接近极小值点时，向内的拉力 $\eta\lambda x$ 减弱，而随机冲量保持同样的方差 $\eta^2\sigma^2$，直到二者在 $e = V$ 处达到平衡。从那时起迭代点不再收敛；相反，它的分布稳定在极小值点周围的一个**噪声球**内，其均方根半径约为 $\sqrt{\eta\sigma^2/(2\lambda)}$，按 $\sqrt{\eta}$ 缩放。:numref:`fig_mdl-opt-sgd-noise-ball` 在一个二维二次碗上展示了这两个阶段。

![固定步长梯度下降与 SGD 在 $\tfrac12\|\mathbf{x}\|^2$ 上的对比，$\eta=0.15$，梯度噪声标准差 $0.6$。全批路径收敛到极小值点，而 SGD 先像梯度下降一样下降，然后在一个噪声球内波动。虚线圆标出该步长及一半步长下的噪声球；为把散点包住，半径按每坐标均方根距离 $\sqrt{\eta\sigma^2/(2\lambda)}$ 的三倍绘制，二者相差 $\sqrt{2}$ 倍。](../img/mdl-opt-sgd-noise-ball.svg)
:label:`fig_mdl-opt-sgd-noise-ball`

实践中我们关心的是期望损失而非距离平方。因为 $\mathbb{E} f(x_k) = \tfrac12 \lambda e_k$，损失地板为

$$
\tfrac12 \lambda V = \frac{\eta\, \sigma^2}{2\,(2 - \eta\lambda)} \;\approx\; \frac{\eta\, \sigma^2}{4}.
$$

令人惊讶的是，对小步长而言曲率 $\lambda$ 完全消去：更平坦的方向让迭代点游荡得更远，而它游荡得远的倍数恰好被其平坦程度在损失中折掉的倍数抵消。

在 $d$ 维二次函数上，沿 Hessian 特征向量的各坐标解耦为这一标量递推的 $d$ 份独立拷贝，每份有自己的特征值 $\lambda_i$ 与噪声方差 $\sigma_i^2$。因此总期望损失地板是和式
$\sum_i \eta\sigma_i^2/(2(2 - \eta\lambda_i))$。由于 $\sigma_i^2$ 是 $\boldsymbol{\Sigma}/b$ 在特征基下的对角元，它们的和为
$\operatorname{tr}\boldsymbol{\Sigma}/b$。只要每个 $\eta\lambda_i \ll 1$，总损失地板就近似化简为
$\eta\operatorname{tr}\boldsymbol{\Sigma}/(4b)$，它只通过比值 $\eta/b$ 依赖步长与批量大小。因此，把步长减半、批量加倍，会以同样的倍数降低地板——这正是 :numref:`sec_batch_size` 中大批量学习率规则背后的耦合。

一次运行多快能到达它的地板？取 $\lambda = \sigma = 1$，如开篇例子，其中 $\eta = 0.1$ 给出 $V = 0.053$。把步长升到 $\eta = 0.3$ 使地板升到 $V = 0.176$（略高于三倍，损失地板为 $0.088$）。从 $x_0 = 3$（$e_0 = 9$）出发，暂态 $e_k - V$ 在 $\eta = 0.1$ 时（$\rho^2 = 0.81$）于 $36$ 步后降到 $V$ 的十分之一以下，而 $\eta = 0.3$ 时（$\rho^2 = 0.49$）只需 $9$ 步。把步长缩到三分之一使地板缩到约三分之一，却要求四倍的步数才能到达。本节余下的每种方法，都是在速度与精度之间驾驭这一权衡的不同方式。

现在回到我们的贯穿示例 $\tfrac12(x_1^2 + 1000\,x_2^2)$：直接对噪声建模，在每一步给梯度 $(x_1, 1000\,x_2)$ 的每个坐标加上方差 $\sigma^2 = 1$ 的独立零均值噪声。两个坐标分别服从 $\lambda_1 = 1$ 与 $\lambda_2 = 1000$ 的标量递推。取 $\eta = 1/L = 10^{-3}$，即稳定性上限 $2/1000$ 的一半。刚性坐标有 $\rho_2 = 0$：一步就完全抹去其暂态，把它留在自己的地板 $V_2 = 10^{-3}/1000 = 10^{-6}$ 上。缓慢坐标有 $\rho_1 = 0.999$、地板 $V_1 = 10^{-3}/1.999 = 5.0 \times 10^{-4}$，其暂态需要 $\log 1000/(-2\log 0.999) \approx 3{,}450$ 步才能缩小一千倍。总损失地板为 $7.5 \times 10^{-4}$，其中 $2.5 \times 10^{-4}$ 来自缓慢坐标、$5 \times 10^{-4}$ 来自刚性坐标。注意这个讽刺：梯度下降一步就能消除的刚性坐标，竟占损失地板的三分之二，因为在 $\eta\lambda_2 = 1$ 处它的损失地板是 $\eta\sigma^2/2$，是小步长值 $\eta\sigma^2/4$ 的两倍。病态条件拖慢了平坦方向，而噪声则在两个方向上都抬高损失。

我们的闭式地板只在带加性噪声的二次函数上是精确的。接下来，我们检验"地板与 $\eta$ 成正比"这一缩放律在非二次的逻辑回归损失上是否仍然成立，并看看衰减步长如何突破地板。

## 步长衰减
:label:`subsec_mdl-step-size-decay`

### Robbins--Monro 条件

由于噪声地板随 $\eta$ 线性缩放，真正到达极小值点需要把步长缩向零。然而缩得太快，迭代点会在半途停滞：在梯度量级为 1 的情况下，走过的总距离不超过 $\sum_k \eta_k$。:citet:`Robbins.Monro.1951` 的经典条件把两个要求同时捕捉在

$$
\sum_{k} \eta_k = \infty,
\qquad
\sum_{k} \eta_k^2 < \infty.
$$
:eqlabel:`eq_mdl-opt-robbins-monro`

之中。第一个条件保证迭代点能离开起点任意远，第二个条件把噪声注入的累计方差 $\sigma^2 \sum_k \eta_k^2$ 保持在有限。时间表 $\eta_k = c/k$ 同时满足两个条件，而 $\eta_k = c/\sqrt{k}$ 与常数步只满足第一个。再加上无偏梯度的方差至多随到极小值点的距离二次增长，这两个条件保证 SGD 收敛到任何强凸损失的极小值点
:cite:`Robbins.Monro.1951,Bottou.Curtis.Nocedal.2018`。

在我们的标量二次函数上，均方收敛实际需要的更少。展开递推可知，只要 $\eta_k \to 0$ 且
$\sum_k \eta_k = \infty$（同时 $\eta_k < 2/\lambda$），就有 $e_k \to 0$；特别地，
$\eta_k = c/\sqrt{k}$ 给出 $e_k \approx c\sigma^2/(2\lambda\sqrt{k})$，只是紧跟当前步的瞬时地板。一般定理之所以需要更强的平方可和条件，是为了保证沿几乎每条样本路径都收敛。

对非二次目标还剩两个问题：噪声地板是否仍随 $\eta$ 线性缩放，以及衰减时间表能否压到它之下？为了在我们的逻辑回归问题上检验，我们先以 $4{,}000$ 步完整梯度计算参考最优值 $f^\star$，再定义一个小批量 SGD 循环，记录每一步的次优差距 $f(\mathbf{x}_k) - f^\star$。

```{.python .input #mdl-stochastic-gradient-methods-the-robbins-monro-conditions-1}
x_star = np.zeros(d)
for _ in range(4000):                             # full-gradient reference optimum
    x_star -= 0.5 * example_grads(x_star, A, y, reg).mean(axis=0)
f_star = loss(x_star, A, y, reg)

def sgd(schedule, A, y, reg, f_star, rng, steps=4000, b=8):
    """Minibatch SGD from x = 0; returns the gap f(x_k) - f* after every step."""
    x, gaps = np.zeros(A.shape[1]), np.empty(steps)
    for k in range(steps):
        idx = rng.integers(0, len(y), size=b)
        x -= schedule(k) * example_grads(x, A[idx], y[idx], reg).mean(axis=0)
        gaps[k] = loss(x, A, y, reg) - f_star
    return gaps
```

如果二次模型是可靠的向导，固定步长减半应使 SGD 停滞的差距减半。我们以 $b = 8$ 跑 $4{,}000$ 步，使用固定步长 $\eta = 0.8$ 与 $\eta = 0.4$，以及衰减时间表 $\eta_k = 80/(k + 100) = 0.8/(1 + k/100)$——它从 $0.8$ 出发。该单元打印每次运行最后 $1{,}000$ 步的平均差距，报告它们之间的比值，并在对数--对数坐标上画出 $100$ 步滑动平均。

```{.python .input #gradient-based-optimization-sgd-schedule}
rules = {'fixed 0.8': lambda k: 0.8, 'fixed 0.4': lambda k: 0.4,
         'decay 0.8/(1+k/100)': lambda k: 0.8 / (1 + k / 100)}
gaps = {name: sgd(s, A, y, reg, f_star, rng) for name, s in rules.items()}
tail = [gap[-1000:].mean() for gap in gaps.values()]
print('mean gap, last 1000 steps: ' + ', '.join(f'{t:.1e}' for t in tail))
print(f'floor(0.8) / floor(0.4) = {tail[0] / tail[1]:.2f}, '
      f'floor(0.8) / decay = {tail[0] / tail[2]:.0f}')
window = np.ones(100) / 100                       # plot 100-step moving averages
d2l.plot(np.arange(100, 4001), [np.convolve(gap, window, 'valid') for gap in gaps.values()],
         'step k', 'f(x_k) - f*', xscale='log', yscale='log', legend=list(gaps))
```

两个固定步长的运行都停滞了。在 $\eta = 0.8$ 时，最后 $1{,}000$ 步的平均差距稳定在 $1$ 到 $2 \times 10^{-2}$ 之间，步长减半使它大致减半：在重复运行中，比值在约 $1.7$ 与 $2.8$ 之间波动，以二次模型预测的因子 $2$ 为中心，尽管逻辑回归损失并非二次。与此同时，衰减时间表的最终结果比 $\eta = 0.8$ 的地板低大约 $20$ 到 $90$ 倍，而且尽管有小批量的抖动，它在双对数图上的曲线仍在向下走。它早期的大步快速覆盖到极小值点的距离，晚期的小步则缩小噪声球。

### $1/k$ 时间表中的常数

时间表 $\eta_k = c/(k + k_0)$ 对任何 $c > 0$ 都满足 Robbins--Monro 条件，偏移 $k_0$ 保证最初的几步安全地位于稳定性上限之下。是不是 $c$ 的每种选择都能达到 $O(1/k)$ 的速率？曲率 $\lambda = \mu$ 的标量二次函数给出精确答案。记 $t = k + k_0$，二阶矩递推变为

$$
e_{k+1} = \Big(1 - \frac{c\mu}{t}\Big)^2 e_k + \frac{c^2 \sigma^2}{t^2}.
$$

这里收缩随 $1/t$ 减弱，而注入的噪声功率按 $1/t^2$ 下降。哪个效应占主导，关键取决于 $c$：若 $c$ 太小，步长缩小的速度超过迭代点向极小值点收缩的速度，时间表本身而非噪声就成了瓶颈。

**命题（$1/k$ 时间表的常数）。** *在曲率为 $\mu$、步长 $\eta_k = c/(k + k_0)$ 的标量模型上，若 $2c\mu > 1$，则
$k\, e_k \to A$，其中*

$$
A = \frac{c^2 \sigma^2}{2c\mu - 1}.
$$
:eqlabel:`eq_mdl-opt-one-over-k-constant`

*若 $2c\mu < 1$，则 $e_k$ 按 $k^{-2c\mu}$ 衰减，严格慢于 $1/k$；在边界 $2c\mu = 1$ 处，它按 $\log k / k$ 衰减。对每个 $c > 0$，$e_k \to 0$。*

我们在此略去完整证明，常数 $A$ 通过匹配主导项导出，另两个情形只作非正式概述；练习
:exref:`ex_mdl-gradient-based-optimization-one-over-k-constant` 在阈值之上用归纳法、在其下用展开递推给出完整证明。

**常数的推导。** 尝试渐近形式 $e_k \approx A/t$。递推式的左边是 $A/(t+1) \approx A/t - A/t^2$。右边把 $(1 - c\mu/t)^2 \approx 1 - 2c\mu/t$ 展开到 $t^{-3}$ 阶，给出
$A/t - 2c\mu A/t^2 + c^2\sigma^2/t^2$。$1/t$ 项自动匹配，令 $1/t^2$ 系数相等得
$-A = -2c\mu A + c^2\sigma^2$，即 $A(2c\mu - 1) = c^2\sigma^2$。注意左边那个不起眼的项：从 $t$ 前进到 $t+1$ 贡献 $-A/t^2$，与收缩项同阶，正是它制造了阈值 $2c\mu > 1$。忽略这一偏移会错误地对每个 $c > 0$ 预言 $A = c\sigma^2/(2\mu)$。

**阈值之下（非正式）。** 当 $2c\mu < 1$ 时，累计收缩为初始误差与早期噪声设定衰减速率。由于 $\log(1 - u) \approx -u$ 且 $\sum_{j \le t} 1/j \approx \log t$，收缩之积的行为如
$\prod_{j}(1 - c\mu/(j + k_0))^2 \approx (k_0/t)^{2c\mu}$，比 $1/t$ 慢。在边界 $2c\mu = 1$ 处，第 $j$ 步注入的噪声到第 $t$ 步仍带着约 $c^2\sigma^2/(jt)$ 的权重存活，对 $j$ 求和便产生额外的 $\log k$ 因子。

为了在数字上感受这种敏感性，取 $\mu = \sigma = 1$。设 $c = 1$ 得 $A = 1$，从 $e_0 = 1$、$k_0 = 10$ 出发迭代递推，在 $k = 10^6$ 时得到 $k\, e_k = 1.0001$。加倍到 $c = 2$ 只把常数温和地抬到 $A = 4/3$。跌破阈值的代价则大得多：$c = 0.25$ 在 $k = 10^5$ 与 $10^6$ 之间的对数--对数斜率为 $-0.50$，$c = 0.1$ 的斜率只有 $-0.20$。对 $c$ 最小化 $A$ 给出最优常数 $c = 1/\mu$，此时 $A = \sigma^2/\mu^2$、$e_k \approx \sigma^2/(\mu^2 k)$。值得注意的是，把常数步运行的迭代点取平均，完全可以不衰减步长而达到同样的最优常数（练习
:exref:`ex_mdl-stochastic-gradient-methods-iterate-averaging`）。$c = 1/(2\mu)$ 处的尖锐阈值使 $1/k$ 时间表在实践中相当脆弱：最小的曲率 $\mu$ 很少已知，而低估 $c$ 会牺牲掉收敛速率本身。这种脆弱性是实用的学习率时间表衰减得比 $1/k$ 慢的一个重要原因。

在贯穿示例 $\tfrac12(x_1^2 + 1000\,x_2^2)$ 上，偏移 $k_0$ 带来第二重困难。第一步的稳定性要求 $c/k_0 < 2/L$，即 $k_0 > cL/2$。为缓慢坐标选择最优常数 $c = 1/\mu = 1$ 迫使 $k_0 > 500$。取 $k_0 = 1000$ 与 $\mathbf{x}_0 = (1, 1)$，缓慢坐标的暂态在 $k = 10^4$ 步后仍保有初始误差的 $(k_0/(k + k_0))^2 \approx 0.008$，期望损失停留在 $4.2 \times 10^{-3}$——比常数步的地板 $7.5 \times 10^{-4}$ 差五倍以上。刚性坐标所要求的小初始步饿死了缓慢坐标，条件数又从 $k_0$ 里冒了出来。

### 精确递推下的时间表形状

现代训练很少使用 $1/k$ 衰减；实践者更偏爱余弦衰减与 warmup--stable--decay，:numref:`sec_scheduler` 在神经网络上对它们做过比较。虽然没有一般定理在深度网络上给这些时间表排序，我们的二次模型却能精确计算*任何*时间表的期望损失，无需采样、没有随机噪声。因为我们此前对二阶矩递推的推导在 $\eta_k$ 变化时也逐点成立，我们直接有

$$
e_{k+1} = (1 - \eta_k \lambda)^2 e_k + \eta_k^2 \sigma^2,
\qquad
\mathbb{E} f(x_k) = \tfrac12 \lambda e_k.
$$

迭代这一更新，用 $K$ 次乘法就能算出预算 $K$ 步内精确的期望损失曲线。我们在同一预算 $K$ 下比较四种形状，如 :numref:`fig_mdl-opt-schedule-zoo` 所示：常数步 $\eta_0$；$1/k$ 时间表 $c/(k + k_0)$，其中 $c = \eta_0 k_0$ 使它同样从 $\eta_0$ 出发；**余弦衰减** :cite:`Loshchilov.Hutter.2016`；以及 **warmup--stable--decay**（WSD）:cite:`Hu.Tu.Han.ea.2024`，它在预算的前 $80\%$ 保持 $\eta_0$ 不变，然后线性衰减到零：

$$
\begin{aligned}
\eta_k^{\textrm{cos}} &= \tfrac12 \eta_0 \Big(1 + \cos\frac{\pi k}{K}\Big), \\
\eta_k^{\textrm{WSD}} &=
\begin{cases}
\eta_0, & k < 0.8K, \\
\eta_0\, \dfrac{K - k}{0.2K}, & k \ge 0.8K.
\end{cases}
\end{aligned}
$$

余弦和 WSD 都从 $\eta_0$ 出发、到零结束，但余弦在整个运行中持续衰减，而 WSD 把所有衰减推迟到最后五分之一。我们省略简短的初始 warmup 斜坡（在
:numref:`subsec_mdl-schedules-warmup` 中讨论），因为二次模型从第零步起在 $\eta_0$ 处就已经稳定。WSD 在大规模预训练中流行有一个操作层面的原因：其常数平台上的任何检查点都可以被衰减到任意选定的时程，因此总预算无需事先承诺。我们的二次模型评估的是最终期望损失，而非这种灵活性。

![一个预算 $K$ 内的时间表形状：常数、$1/k$ 衰减（标为 $c/k$）、余弦、warmup--stable--decay（WSD），每个之前都有一小段线性 warmup，在下面的计算中被省略。图中画的是步长序列；每种在二次模型上产生的期望损失在下方计算。](../img/mdl-opt-schedule-zoo.svg)
:label:`fig_mdl-opt-schedule-zoo`

四种时间表哪一种能达到最低的最终损失？在运行数字之前值得先猜一猜。下面的单元以 $\lambda = \sigma = 1$、$K = 2000$、$\eta_0 = 0.3$、$x_0 = 3$、$1/k$ 时间表的 $k_0 = 50$ 迭代精确递推，在预算的 $80\%$ 处和结尾打印期望损失，然后绘出 $\mathbb{E} f(x_k)$。

```{.python .input #adaptive-stochastic-methods-schedules}
lam, sigma, K, eta0, x0 = 1.0, 1.0, 2000, 0.3, 3.0

def expected_loss(schedule, lam, sigma, K, x0):
    """E f(x_k) = lam e_k / 2 for k = 1..K from the exact second-moment recursion."""
    e, Ef = x0**2, np.empty(K)
    for k in range(K):
        eta = schedule(k)
        e = (1 - eta * lam)**2 * e + eta**2 * sigma**2
        Ef[k] = 0.5 * lam * e
    return Ef

schedules = {
    'constant': lambda k: eta0,
    'c/k': lambda k: eta0 / (1 + k / 50),
    'cosine': lambda k: 0.5 * eta0 * (1 + np.cos(np.pi * k / K)),
    'WSD': lambda k: eta0 if k < 0.8 * K else eta0 * (K - k) / (0.2 * K)}
traces = {name: expected_loss(s, lam, sigma, K, x0) for name, s in schedules.items()}
print(f'floor {eta0 * sigma**2 / (2 * (2 - eta0 * lam)):.4f}   '
      + ''.join(f'{name:>10s}' for name in traces))
for label, k in [('E f at 80%', int(0.8 * K) - 1), ('E f at end', K - 1)]:
    print(f'{label:15s}' + ''.join(f'{Ef[k]:10.2e}' for Ef in traces.values()))
d2l.plot(np.arange(1, K + 1), list(traces.values()), 'step k', 'E f(x_k)',
         yscale='log', legend=list(traces))
```

由于递推是确定性的，每次运行的数字都完全相同。常数步在第 $9$ 步就进入其损失地板 $0.0882$ 的十分之一以内并停留在那里。WSD 在其衰减阶段开始前*就是*那次常数运行，所以在预算的 $80\%$ 处它恰在同一地板上；随后最后 $400$ 步把损失降低 $14.4$ 倍，降到 $6.1 \times 10^{-3}$，其全部收益都来自这里。余弦衰减与 $1/k$ 衰减的终点接近，分别为 $1.7 \times 10^{-3}$ 和 $1.9 \times 10^{-3}$，比 WSD 低大约三到四倍。

$1/k$ 的终点与我们的命题吻合得很好：这里 $c = 0.3 \cdot 50 = 15$，给出 $A = 225/29 \approx 7.8$、
$\mathbb{E} f(x_K) \approx \tfrac12 A/(K + k_0) = 1.9 \times 10^{-3}$。请记住，这一排序对这些二次参数是精确的，未必直接迁移到神经网络。就二次函数本身而言，保持常数平台并不改善最终损失：拉长 WSD 的衰减阶段单调降低最终损失，在整个运行上线性衰减可达 $2.7 \times 10^{-3}$。

## 固定预算下的速率
:label:`subsec_mdl-fixed-budget-rates`

衰减时间表是为无限期的运行设计的。但实践中我们通常事先就知道计算预算 $K$，这便把问题重新表述为：为 $K$ 步应选多大的常数步长，它能保证什么精度？没有强凸性时，不存在几何收缩因子，也没有精确的噪声地板，所以我们证明的是上界而非精确轨迹。下面两个界共享同一个两项结构：一个随 $1/(\eta K)$ 下降的暂态项，加上一个随 $\eta$ 增长的噪声项。平衡两者选出 $\eta \propto 1/\sqrt{K}$，如
:numref:`fig_mdl-opt-budget-tradeoff` 所示。

![界 $D^2/(2\eta K)+\eta G^2/2$（:eqref:`eq_mdl-opt-convex-averaged`）的两项结构随步长 $\eta$ 的变化，取 $D=G=1$ 与两个预算。暂态随 $\eta$ 下降而地板随之上升；其和的最小值 $DG/\sqrt{K}$ 在 $\eta^\star=D/(G\sqrt{K})$ 处取得，因此预算大 $100$ 倍使最优步长与界都降低 $10$ 倍。](../img/mdl-opt-budget-tradeoff.svg)
:label:`fig_mdl-opt-budget-tradeoff`

### 凸损失上的平均迭代点

我们的第一个界除凸性外别无所需，凸性通过 :numref:`sec_mdl-convexity` 的次梯度不等式应用：
$f(\mathbf{y}) \ge f(\mathbf{x}) + \mathbf{s}^\top(\mathbf{y} - \mathbf{x})$
对所有 $\mathbf{y}$ 与每个次梯度
$\mathbf{s} \in \partial f(\mathbf{x})$（在 $f$ 可微处即化为 $\nabla f(\mathbf{x})$）。

**命题（凸损失上 SGD 的平均迭代点）。** *设 $f$ 凸，有极小值点 $\mathbf{x}^\star$ 与最优值
$f^\star = f(\mathbf{x}^\star)$。从满足 $\|\mathbf{x}_0 - \mathbf{x}^\star\| \le D$ 的初始点出发运行
$\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\, \mathbf{g}_k$，其中每个随机梯度满足
$\mathbb{E}[\mathbf{g}_k \mid \mathbf{x}_k] \in \partial f(\mathbf{x}_k)$ 且
$\mathbb{E}[\|\mathbf{g}_k\|^2 \mid \mathbf{x}_k] \le G^2$。则平均迭代点 $\bar{\mathbf{x}}_K = \frac1K \sum_{k=0}^{K-1} \mathbf{x}_k$ 满足*

$$
\mathbb{E}\big[f(\bar{\mathbf{x}}_K)\big] - f^\star \;\le\; \frac{D^2}{2\eta K} + \frac{\eta\, G^2}{2},
$$
:eqlabel:`eq_mdl-opt-convex-averaged`

*且取 $\eta = D/(G\sqrt{K})$ 得
$\mathbb{E}[f(\bar{\mathbf{x}}_K)] - f^\star \le DG/\sqrt{K}$。*

**证明。** 我们追踪到极小值点的距离平方。展开一次更新得

$$
\|\mathbf{x}_{k+1} - \mathbf{x}^\star\|^2
= \|\mathbf{x}_k - \mathbf{x}^\star\|^2 - 2\eta\, \mathbf{g}_k^\top(\mathbf{x}_k - \mathbf{x}^\star) + \eta^2 \|\mathbf{g}_k\|^2.
$$

现在取给定 $\mathbf{x}_k$ 的条件期望。记
$\mathbf{s}_k = \mathbb{E}[\mathbf{g}_k \mid \mathbf{x}_k]$，交叉项变为 $-2\eta\, \mathbf{s}_k^\top(\mathbf{x}_k - \mathbf{x}^\star)$。由 $\mathbf{y} = \mathbf{x}^\star$ 处的次梯度不等式，
$\mathbf{s}_k^\top(\mathbf{x}_k - \mathbf{x}^\star) \ge f(\mathbf{x}_k) - f^\star$。整个论证的关键就在这一步：只要损失差距大，梯度就与离开 $\mathbf{x}^\star$ 的位移方向对齐，把迭代点拉近。把最后一项用 $\eta^2 G^2$ 控制，取全期望，并设
$r_k = \mathbb{E}\|\mathbf{x}_k - \mathbf{x}^\star\|^2$，得

$$
2\eta\, \mathbb{E}\big[f(\mathbf{x}_k) - f^\star\big] \;\le\; r_k - r_{k+1} + \eta^2 G^2 .
$$

对 $k = 0, \ldots, K-1$ 求和时距离相消（telescoping），而
$r_0 - r_K \le r_0 \le D^2$，故
$2\eta \sum_{k<K} \mathbb{E}[f(\mathbf{x}_k) - f^\star] \le D^2 + K\eta^2 G^2$。除以 $2\eta K$，并把 Jensen 不等式用于凸函数
$f$，$f(\bar{\mathbf{x}}_K) \le \frac1K \sum_{k<K} f(\mathbf{x}_k)$，即得
:eqref:`eq_mdl-opt-convex-averaged`。两项在
$\eta = D/(G\sqrt{K})$ 处相等，各为 $DG/(2\sqrt{K})$。$\blacksquare$

两项的含义一目了然：$D^2/(2\eta K)$ 是用 $K$ 步、每步 $\eta$ 走过距离 $D$ 的暂态代价，而 $\eta G^2/2$ 是每步注入的噪声地板。值得注意的是，证明完全不需要光滑性，因此对带拐角的非光滑损失（如合页损失）界也成立。把预算乘 $100$ 使最优步长与保证误差都缩小 $10$ 倍。这一 $O(1/\sqrt{K})$ 的速率在最坏情形下不可改进：在命题所含的问题类上，任何只看到满足 $\mathbb{E}\|\mathbf{g}\|^2 \le G^2$ 的无偏随机梯度的算法，都无法保证优于 $DG/\sqrt{K}$ 的常数倍
:cite:`Nemirovski.Yudin.1983`。

加入强凸性会戏剧性地改变缩放律。在我们的标量二次函数上，预算 $K$ 下的最优常数步达到
$e_K = \Theta(\log K / K)$，因为强凸性使暂态像 $\rho^{2K}$ 那样几何收缩，而非像 $1/(\eta K)$ 那样代数收缩。

有两点值得注意。第一，命题控制的是*平均*迭代点 $\bar{\mathbf{x}}_K$；最终迭代点只满足更弱的界，而对已知预算下的最终迭代点，最坏情形最优的时间表线性衰减到零
:cite:`Defazio.Cutkosky.Mehta.ea.2023`。第二，假设
$\mathbb{E}\|\mathbf{g}_k\|^2 \le G^2$ 排除了无界梯度损失，例如整个 $\mathbb{R}^d$ 上的二次函数，不过它对特征有界的 Lipschitz 损失（如不带正则化的逻辑回归）或迭代点停留在有界集内的情形成立。由于这是最坏情形的界，它在良性问题上也可能保守：在我们限制在某个球内的逻辑回归任务上，它把真实差距高估了约一个数量级。

### 非凸损失上的随机迭代点
:label:`subsec_mdl-nonconvex-sgd`

神经网络同时把非凸损失*和*带噪梯度摆在我们面前，而我们此前的结果每次只对付一个困难。对梯度为 $L$-Lipschitz 的函数（$L$-光滑函数），损失曲面处处位于一条曲率为 $L$ 的切抛物线之下：

$$
f(\mathbf{y}) \;\le\; f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x}) + \frac{L}{2}\|\mathbf{y} - \mathbf{x}\|^2
\quad \textrm{for all } \mathbf{x}, \mathbf{y}.
$$

在精确梯度与 $\eta = 1/L$ 下，这一二次上界给出
$\min_{k<K}\|\nabla f(\mathbf{x}_k)\|^2 \le 2L\Delta/K$，无需任何凸性假设，其中 $f^\star$ 是 $f$ 的下界、
$\Delta = f(\mathbf{x}_0) - f^\star$
（:numref:`sec_mdl-gradient-based-optimization`）。在带噪梯度的二次函数上，常数步会停滞在噪声地板上。:citet:`Ghadimi.Lan.2013` 的定理把这两种成分结合起来。把每步 SGD 建模为
$\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\, \mathbf{g}_k$，其中随机梯度满足

$$
\mathbb{E}\left[\mathbf{g}_k \mid \mathbf{x}_k\right] = \nabla f(\mathbf{x}_k),
\qquad
\mathbb{E}\left[\|\mathbf{g}_k - \nabla f(\mathbf{x}_k)\|^2 \mid \mathbf{x}_k\right] \;\le\; \sigma^2.
$$
:eqlabel:`eq_mdl-opt-sgd-oracle`

换句话说，随机梯度无偏，且其噪声功率被 $\sigma^2$ 一致控制。由 :eqref:`eq_mdl-opt-variance`，小批量梯度在
$\sigma^2 = \sup_{\mathbf{x}} \operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x})/b$
时满足两个假设，只要该上确界有限。对下面有界的 $\tanh$ 模型它有限，但对整个 $\mathbb{R}^d$ 上的最小二乘则无穷大——那里梯度噪声随离极小值点的距离增长。

**命题（SGD 找到近似驻点）。** *设 $f$ 为 $L$-光滑且下方有界 $f^\star$，令
$\Delta = f(\mathbf{x}_0) - f^\star$，用满足 :eqref:`eq_mdl-opt-sgd-oracle` 的随机梯度与常数步长
$\eta \le 1/L$ 运行 SGD。则*

$$
\frac{1}{K} \sum_{k=0}^{K-1} \mathbb{E}\left[\|\nabla f(\mathbf{x}_k)\|^2\right]
\;\le\; \frac{2\Delta}{\eta K} + L\eta\sigma^2,
$$
:eqlabel:`eq_mdl-opt-ghadimi-lan`

*且取
$\eta = \min\bigl(1/L,\ \sqrt{2\Delta/(L\sigma^2 K)}\bigr)$ 可保证：对独立于该运行、从 $\{0, \ldots, K-1\}$ 均匀抽取的下标 $R$，*

$$
\mathbb{E}\left[\|\nabla f(\mathbf{x}_R)\|^2\right]
\;\le\; \frac{2L\Delta}{K} + 2\sigma\,\sqrt{\frac{2L\Delta}{K}}.
$$
:eqlabel:`eq_mdl-opt-ghadimi-lan-balanced`

**证明。** 把 $L$-光滑上界用于实际步长
$\mathbf{y} - \mathbf{x} = -\eta\, \mathbf{g}_k$：

$$
f(\mathbf{x}_{k+1}) \;\le\; f(\mathbf{x}_k) - \eta\, \nabla f(\mathbf{x}_k)^\top \mathbf{g}_k + \tfrac{L\eta^2}{2}\, \|\mathbf{g}_k\|^2.
$$

取给定 $\mathbf{x}_k$ 的条件期望一举完成两件事：无偏性把中间项变为
$-\eta\,\|\nabla f(\mathbf{x}_k)\|^2$，方差分解把二次项拆成信号加噪声，
$\mathbb{E}[\|\mathbf{g}_k\|^2 \mid \mathbf{x}_k] = \|\nabla f(\mathbf{x}_k)\|^2 + \mathbb{E}[\|\mathbf{g}_k - \nabla f(\mathbf{x}_k)\|^2 \mid \mathbf{x}_k] \le \|\nabla f(\mathbf{x}_k)\|^2 + \sigma^2$。
整理各项得

$$
\mathbb{E}\left[f(\mathbf{x}_{k+1}) \mid \mathbf{x}_k\right]
\;\le\; f(\mathbf{x}_k) - \eta\left(1 - \tfrac{L\eta}{2}\right) \|\nabla f(\mathbf{x}_k)\|^2 + \tfrac{L\eta^2 \sigma^2}{2}.
$$

这就是标准的下降引理，每步多出一项方差惩罚
$\tfrac12 L\eta^2\sigma^2$。只要 $\eta \le 1/L$，就有
$1 - \tfrac{L\eta}{2} \ge \tfrac12$。取全期望并对 $k = 0, \ldots, K-1$ 求和，损失相消得
$\mathbb{E}[f(\mathbf{x}_K)] - f(\mathbf{x}_0) \ge -\Delta$；两边除以 $\eta K/2$ 得 :eqref:`eq_mdl-opt-ghadimi-lan`。左边正是均匀随机下标 $R$ 的 $\mathbb{E}[\|\nabla f(\mathbf{x}_R)\|^2]$。最后，对平衡步长分两种情形。若
$\sqrt{2\Delta/(L\sigma^2 K)} \le 1/L$，:eqref:`eq_mdl-opt-ghadimi-lan` 中两项相等，各为
$\sigma\sqrt{2L\Delta/K}$。否则 $\eta = 1/L$ 且
$\sigma^2 < 2L\Delta/K$，界为
$2L\Delta/K + \sigma^2 \le 2L\Delta/K + \sigma\sqrt{2L\Delta/K}$。两种情形都被 :eqref:`eq_mdl-opt-ghadimi-lan-balanced` 控制。$\blacksquare$

当 $\sigma = 0$ 时第二项消失，我们回到确定性速率 $2L\Delta/K$。当有噪声且预算大到 $K > 2L\Delta/\sigma^2$（故 $\eta < 1/L$）时，噪声项占主导，只按 $K^{-1/2}$ 衰减。例如取 $L = \Delta = \sigma = 1$、$K = 10^4$，平衡步长为 $\eta \approx 0.014$，界为
$2 \times 10^{-4} + 0.028$——噪声项是确定性项的 $140$ 倍。还要注意这个界控制的是*平方*梯度范数：把预算乘 $100$ 使 $\mathbb{E}\|\nabla f\|^2$ 缩小 $10$ 倍，这意味着要把梯度范数本身缩小 $10$ 倍，需要 $10^4$ 倍的步数。如果梯度估计量有偏，证明中会多出一个内积，留下一个随 $K$ 永不消失的常数地板（练习
:exref:`ex_mdl-stochastic-gradient-methods-biased-estimators`）。

为什么定理返回的是*随机*迭代点 $\mathbf{x}_R$ 而非最好的那个？在精确梯度下，我们在每一步都能观察 $\|\nabla f(\mathbf{x}_k)\|$，直接挑梯度最小的迭代点即可。在随机梯度下，真实的梯度范数对算法是隐藏的；均匀随机挑一个下标 $R$ 是可实现的规则，而 :eqref:`eq_mdl-opt-ghadimi-lan` 中的时间平均恰是它的期望平方梯度范数。

与凸情形相比，有两处变化：我们控制平方梯度范数而非损失差距，并且在随机迭代点而非平均处评估。没有凸性时，小的梯度是一阶方法所能证明的全部，因为驻点不必是全局极小值点。与凸的界一样，这一 $K^{-1/2}$ 的速率对任何只能得到满足
:eqref:`eq_mdl-opt-sgd-oracle` 的随机梯度的方法都是最坏情形最优的
:cite:`Arjevani.Carmon.Duchi.ea.2023`。

### 单个 $\tanh$ 神经元上的速率

由于命题是一个上界，实验无法证明速率是紧的，只能检验真实运行相对 $K^{-1/2}$ 上限的表现。下面，我们在一个小的非凸问题上同时测量随机迭代点量与最佳迭代点——用最小二乘在五维拟合单个 $\tanh$ 神经元，$n = 64$ 个含噪样本：

$$
f(\mathbf{x}) = \frac1n \sum_{i=1}^n \big(\tanh(\mathbf{a}_i^\top \mathbf{x}) - y_i\big)^2 .
$$

每个分量光滑且有界，但都不是凸的，因为 $\tanh$ 在大自变量处饱和成平坦平台。下面的单元生成数据，并定义一个向量化辅助函数，为一批参数向量（`X` 的每行一个）计算精确的完整梯度。

```{.python .input #mdl-stochastic-gradient-methods-the-measured-slope-1}
n_nc, d_nc = 64, 5                                # a small nonconvex problem
A_nc = rng.normal(size=(n_nc, d_nc))
y_nc = np.tanh(A_nc @ rng.normal(size=d_nc)) + 0.5 * rng.normal(size=n_nc)

def full_grad(X, A, y):
    """Exact gradient of mean_i (tanh(a_i^T x) - y_i)^2 at each row x of X."""
    t = np.tanh(X @ A.T)                          # (runs, n)
    return 2 * ((t - y) * (1 - t**2)) @ A / len(y)
```

我们按定理的缩放 $\eta = 0.5/\sqrt{K}$，对预算 $K \in \{125, 500, 2000, 8000\}$ 运行单样本 SGD，$20$ 条独立运行以 `X` 的各行并行执行。对每个预算，该单元记录整个运行中 $\|\nabla f(\mathbf{x}_k)\|^2$ 的平均（随机迭代点度量）与最小值（最佳迭代点），打印它们对 $K$ 的对数--对数斜率，并把随机迭代点曲线画在斜率 $-1/2$ 的参考线旁。

```{.python .input #adaptive-stochastic-methods-ghadimi-lan}
runs, Ks, avg, best = 20, np.array([125, 500, 2000, 8000]), [], []
for K in Ks:
    eta = 0.5 / np.sqrt(K)                        # the theorem's eta ~ 1/sqrt(K)
    X = np.zeros((runs, d_nc))                    # one row per independent run
    total, low = np.zeros(runs), np.full(runs, np.inf)
    for k in range(K):
        g2 = (full_grad(X, A_nc, y_nc)**2).sum(axis=1)   # |grad f(x_k)|^2
        total, low = total + g2, np.minimum(low, g2)
        i = rng.integers(0, n_nc, size=runs)             # one example per run
        t = np.tanh((X * A_nc[i]).sum(axis=1))
        X -= eta * (2 * (t - y_nc[i]) * (1 - t**2))[:, None] * A_nc[i]
    avg.append(total.mean() / K), best.append(low.mean())

def slope(v):
    return np.polyfit(np.log(Ks), np.log(v), 1)[0]

for name, v in [('random iterate', avg), ('best iterate', best)]:
    print(f'{name:15s}' + ' '.join(f'{u:.1e}' for u in v) + f'   slope {slope(v):.2f}')
d2l.plot(Ks, [avg, avg[0] * (Ks / Ks[0])**-0.5], 'budget K', 'E |grad f(x_R)|^2',
         xscale='log', yscale='log', legend=['random iterate', 'slope -1/2'])
```

预算增加 $64$ 倍，随机迭代点度量下降约 $12$ 倍（各次运行间通常在 $9$ 到 $16$ 之间），对应接近 $-0.6$ 的对数--对数斜率。这比定理 $-1/2$ 的上界略陡，符合预期。最佳迭代点下降得快得多——斜率约 $-1$ 或更陡——但如前所述，只看到带噪梯度的算法无从识别它。

## 方差缩减
:label:`sec_mdl-variance-reduction`

### 控制变量

衰减步长通过缩小 $\eta$ 消除了噪声地板，但代价是把进展放慢到代数速率。当目标是 $n$ 个样本的*有限*和时，还有第二个选择：直接消除梯度噪声本身。在极小值点 $\mathbf{x}^\star$，完整梯度为零，而各样本梯度 $\nabla f_i(\mathbf{x}^\star)$ 一般不为零——这些非零的分量梯度正是常数步长不断注入的噪声。

有一个重要的情形根本不需要任何补救。如果模型插值了训练集（以零损失拟合每一个样本），那么每个 $\nabla f_i(\mathbf{x}^\star)$ 在极小值点都为零，强凸目标上的常数步 SGD 就以线性速率收敛且没有噪声地板（练习 :exref:`ex_mdl-stochastic-gradient-methods-interpolation`）。大型神经网络常常插值其训练集，这有助于解释为什么常数步 SGD 在其上的表现远好于加性噪声地板的预言。

当分量梯度在 $\mathbf{x}^\star$ 不为零时，我们必须直接抵消其方差。一个标准的蒙特卡洛技巧可以做到：从带噪估计量 $\nabla f_i(\mathbf{x})$ 中减去一个相关的随机变量——其精确均值我们已知——再把该均值加回去。这样的校正称为**控制变量**（control variate）；我们在策略梯度的基线中还会遇到它（:numref:`sec_baselines`）。在有限和上，一个自然的控制变量是同一样本在保存的快照 $\tilde{\mathbf{x}}$ 处的梯度 $\nabla f_i(\tilde{\mathbf{x}})$，它对所有 $i$ 的平均就是完整梯度 $\nabla f(\tilde{\mathbf{x}})$，每扫一遍数据集只需计算一次。由此得到 **SVRG**（随机方差缩减梯度）估计量 :cite:`Johnson.Zhang.2013`，

$$
\tilde{\mathbf{g}}_i(\mathbf{x})
= \nabla f_i(\mathbf{x}) - \nabla f_i(\tilde{\mathbf{x}}) + \nabla f(\tilde{\mathbf{x}}).
$$
:eqlabel:`eq_mdl-opt-svrg`

换言之，SVRG 从快照处的精确完整梯度出发，再用单个样本的梯度在 $\tilde{\mathbf{x}}$ 与 $\mathbf{x}$ 之间的变化量对它作校正。对均匀抽取的下标 $i$，估计量保持无偏，

$$
\mathbb{E}_i\big[\tilde{\mathbf{g}}_i(\mathbf{x})\big]
= \nabla f(\mathbf{x}) - \nabla f(\tilde{\mathbf{x}}) + \nabla f(\tilde{\mathbf{x}})
= \nabla f(\mathbf{x}),
$$

而它的方差随迭代点与快照的收敛而缩到零。

**命题（SVRG 的方差被到快照的距离控制）。**
*若每个分量 $f_i$ 有 $L_i$-Lipschitz 梯度且
$L_{\max} = \max_i L_i$，则对均匀抽取的下标 $i$，*

$$
\mathbb{E}_i\big\|\tilde{\mathbf{g}}_i(\mathbf{x}) - \nabla f(\mathbf{x})\big\|^2
\;\le\; \mathbb{E}_i\big\|\nabla f_i(\mathbf{x}) - \nabla f_i(\tilde{\mathbf{x}})\big\|^2
\;\le\; L_{\max}^2\, \|\mathbf{x} - \tilde{\mathbf{x}}\|^2 .
$$
:eqlabel:`eq_mdl-opt-svrg-variance`

**证明。** 左边是随机向量
$\nabla f_i(\mathbf{x}) - \nabla f_i(\tilde{\mathbf{x}})$ 的方差，其均值为
$\nabla f(\mathbf{x}) - \nabla f(\tilde{\mathbf{x}})$。由于任何随机向量的方差不超过其二阶矩，第一个不等式立即可得。把 $L_i$-Lipschitz 界用于二阶矩的每一项即得第二个不等式。$\blacksquare$

由于噪声功率被 $\|\mathbf{x} - \tilde{\mathbf{x}}\|^2$ 的某个倍数控制，当 $\mathbf{x}$ 与 $\tilde{\mathbf{x}}$ 都趋近 $\mathbf{x}^\star$ 时它自动消失，即便对常数步长也去除了噪声地板。直观地说，在两个邻近的点评估同一个样本得到的梯度几乎共享同一份噪声；取其差便消去了这份共同的噪声，只保留梯度中那点真实的微小变化。

### SVRG 与 SAGA

为了让界 :eqref:`eq_mdl-opt-svrg-variance` 持续缩小，快照必须周期性地追上迭代点；然而每一步都重算完整梯度会毁掉随机优化的初衷。SVRG 以轮次（epoch）方式运行来解决：每个轮次开始时，它把当前迭代点存为快照 $\tilde{\mathbf{x}}$ 并计算其完整梯度
$\nabla f(\tilde{\mathbf{x}})$。然后用新的随机下标执行 $m$ 次内更新
$\mathbf{x} \leftarrow \mathbf{x} - \eta\, \tilde{\mathbf{g}}_i(\mathbf{x})$，并把最后一个内层迭代点设为下一个快照。于是一个轮次花费 $n + 2m$ 次样本梯度求值。:citet:`Johnson.Zhang.2013`（定理 1）证明：若每个 $f_i$ 凸且梯度 $L_{\max}$-Lipschitz，$f$ 是 $\mu$-强凸的，$\eta < 1/(4L_{\max})$，且 $m$ 大到每轮次的收缩因子低于 1，则期望次优性
$\mathbb{E}[f(\tilde{\mathbf{x}})] - f^\star$ 随轮次数按几何速率衰减。（该定理选取随机的内层迭代点作为下一个快照；我们的实现用最后一个迭代点，实践中二者表现相近。）

我们在岭回归上测试 SVRG：一个强凸的有限和，其中
$f_i(\mathbf{x}) = \tfrac12(\mathbf{a}_i^\top\mathbf{x} - y_i)^2 + \tfrac{0.1}{2}\|\mathbf{x}\|^2$，
$n = 300$ 个样本、$d = 12$ 个参数。它的精确极小值点解正规方程，每个分量梯度为 $L_i$-Lipschitz，其中
$L_i = \|\mathbf{a}_i\|^2 + 0.1$。下面的单元生成数据，定义分量梯度与完整梯度，并打印 $L_{\max}$ 与理论步长上限 $1/(4L_{\max})$。

```{.python .input #mdl-stochastic-gradient-methods-svrg-and-saga-1}
n_r, d_r, reg_r = 300, 12, 0.1                    # ridge regression, a finite sum
A_r = rng.standard_normal((n_r, d_r))
y_r = A_r @ rng.standard_normal(d_r) + 0.5 * rng.standard_normal(n_r)
H_r = A_r.T @ A_r / n_r + reg_r * np.eye(d_r)     # Hessian of f
x_star_r = np.linalg.solve(H_r, A_r.T @ y_r / n_r)

def component_grad(x, i, A, y, reg):
    """Gradient of f_i(x) = (a_i^T x - y_i)^2 / 2 + reg |x|^2 / 2 (i: index or array)."""
    return A[i] * (A[i] @ x - y[i])[..., None] + reg * x

def full_grad_sum(x, A, y, reg):
    """Gradient of the finite sum f = mean_i f_i."""
    return A.T @ (A @ x - y) / len(y) + reg * x

def objective(x, A, y, reg):
    """The ridge objective f(x)."""
    return 0.5 * np.mean((A @ x - y)**2) + 0.5 * reg * x @ x

L_max = (A_r**2).sum(axis=1).max() + reg_r       # largest per-example smoothness
print(f'L_max = {L_max:.0f}, 1 / (4 L_max) = {1 / (4 * L_max):.4f}')
```

在不同的随机数据下，$L_{\max}$ 通常介于 $25$ 与 $40$ 之间，使定理的步长上限 $1/(4L_{\max})$ 大约落在 $0.006$ 到 $0.01$ 之间。

接下来，我们把 SVRG（$m = n$）与同常数步长 $\eta = 0.02$（超过定理界限的两倍多）的单样本 SGD 比较，各跑 $12$ 个轮次、每轮次花费 $3n$ 次样本梯度求值。我们还在 SGD 上检验早先的二次地板公式：其稳态损失差距应等于 $\eta\sigma_i^2/(2(2 - \eta\lambda_i))$ 对 Hessian 各特征向量的求和，其中 $\sigma_i^2$ 是样本梯度在
$\mathbf{x}^\star$ 处沿特征向量 $i$ 的方差。

```{.python .input #mdl-adaptive-svrg}
eta, epochs = 0.02, 12
f_star_r = objective(x_star_r, A_r, y_r, reg_r)
snap, gaps_svrg = np.zeros(d_r), []
for _ in range(epochs):                           # n + 2n example gradients per epoch
    g_snap = full_grad_sum(snap, A_r, y_r, reg_r)
    x = snap.copy()
    for i in rng.integers(0, n_r, size=n_r):
        x -= eta * (component_grad(x, i, A_r, y_r, reg_r)
                    - component_grad(snap, i, A_r, y_r, reg_r) + g_snap)
    snap = x
    gaps_svrg.append(objective(snap, A_r, y_r, reg_r) - f_star_r)
x, gaps_sgd = np.zeros(d_r), []
for _ in range(epochs):
    for i in rng.integers(0, n_r, size=3 * n_r):  # the same 3n budget per epoch
        x -= eta * component_grad(x, i, A_r, y_r, reg_r)
    gaps_sgd.append(objective(x, A_r, y_r, reg_r) - f_star_r)
G_r = component_grad(x_star_r, np.arange(n_r), A_r, y_r, reg_r)  # noise at x*
ev, Q = np.linalg.eigh(H_r)                       # Hessian eigenvalues, eigenvectors
s2 = ((G_r @ Q)**2).mean(axis=0)                  # noise variance per eigenvector
floor = (eta * s2 / (2 * (2 - eta * ev))).sum()   # the loss floors add
print(f'SGD: predicted floor {floor:.1e}, mean gap in epochs 4-12 '
      f'{np.mean(gaps_sgd[3:]):.1e}')
print('SVRG: gap after epochs 1, 4, 12: '
      + ', '.join(f'{gaps_svrg[e - 1]:.0e}' for e in (1, 4, 12)))
d2l.plot(np.arange(1, epochs + 1), [gaps_sgd, gaps_svrg], 'epoch (3n gradients)',
         'f(x) - f*', yscale='log', legend=['SGD', 'SVRG'])
```

SGD 起初下降很快，然后停在 $10^{-2}$ 的几倍处，恰在我们地板公式预测的位置。跨运行看，测得的平台大致在预测值下方 $10\%$ 与上方 $40\%$ 之间——略多于上方的情形，因为公式只在 $\mathbf{x}^\star$ 处评估梯度方差，而样本梯度在远离极小值点处散布得稍多。SVRG 起步落后，收尾远远领先。第一个轮次之后（它只用了 $n$ 次锚定在起点的内层步），其差距仍大于 SGD。但从轮次 $2$ 起，它大约每轮次缩小 $8$ 倍（跨运行在五到十三之间），到轮次 $12$ 时达到 $10^{-13}$ 到 $10^{-8}$。值得注意的是，它在超过定理界限两倍多的步长下就实现了这一线性收敛，说明理论的步长条件是充分的而非必要的。请记住这场胜利背后的三个前提：有限和、多遍扫描，以及线性速率所需的强凸性。在流式数据上每个样本只见到一次，便没有有限和可供快照。

**SAGA** :cite:`Defazio.Bach.Lacoste-Julien.2014` 干脆避开周期性的完整扫描：它用一张表
$\mathbf{t}_1, \ldots, \mathbf{t}_n$ 替代快照，存下每个样本最近一次评估的梯度。每一步它构造估计量
$\nabla f_i(\mathbf{x}) - \mathbf{t}_i + \tfrac1n\sum_j \mathbf{t}_j$，然后用 $\nabla f_i(\mathbf{x})$ 覆写 $\mathbf{t}_i$。SAGA 每步只计算一个新的样本梯度，代价是存储 $n \times d$ 个数（对广义线性模型每个样本只需一个标量；见练习
:exref:`ex_mdl-adaptive-stochastic-methods-svrg-inner-loop`）。

可惜在深度神经网络上，SVRG 与 SAGA 都未带来稳定的收益：当损失曲面快速漂移、或数据增广在每遍扫描中都扰动每个样本时，控制变量很快过期。与此同时，第二个局限从病态山谷那时起就伴随着我们：本节每种方法都对所有坐标使用单一的全局步长，迫使我们贯穿示例中最刚性的方向把 $\eta$ 压到 $2/1000$。下一节中，我们将让每个坐标根据它观察到的梯度调整自己的步长，从而移除这一瓶颈。

## 小结

大小为 $b$ 的小批量梯度是 $\nabla f$ 的无偏估计量，其噪声功率为 $\operatorname{tr}\boldsymbol{\Sigma}/b$。在二次函数上，固定步长 $\eta$ 使每个坐标的二阶矩以 $(1 - \eta\lambda)^2$ 的速率几何收缩到噪声地板
$\eta\sigma^2/(\lambda(2 - \eta\lambda))$，且各坐标的损失地板
$\eta\sigma^2/(2(2 - \eta\lambda))$ 跨维度相加。由于地板随 $\eta$ 线性增长而暂态在 $\eta$ 更大时收缩得更快，没有常数步能到达极小值点，本节的每种技术都在驾驭这一权衡。Robbins--Monro 时间表移除地板，其中 $\eta_k = c/k$ 仅当 $c > 1/(2\mu)$ 时达到 $O(1/k)$。在 $K$ 步的固定预算上，常数步 $\eta \propto 1/\sqrt{K}$ 在凸损失上为平均迭代点保证
$DG/\sqrt{K}$，在光滑非凸损失上为随机迭代点的期望平方梯度保证
$O(\sigma\sqrt{L\Delta/K})$。最后，在有限和上，SVRG 控制变量保持无偏且方差至多
$L_{\max}^2\|\mathbf{x} - \tilde{\mathbf{x}}\|^2$，使固定步长也能在强凸问题上线性收敛。

## 练习

1. [code] **噪声尺度与临界批量大小。** ● 一次小批量更新能把损失降低多少，这一收益如何依赖 $b$？记
   $\mathbf{g} = \nabla f(\mathbf{x})$ 与 $\mathbf{H} = \nabla^2 f(\mathbf{x})$，并把
   :eqref:`eq_mdl-opt-minibatch` 的更新步
   $\mathbf{x} - \eta\,\hat{\mathbf{g}}_b$
   之后的损失用其在 $\mathbf{x}$ 处的二阶泰勒展开来近似。该分析遵循
   :citet:`McCandlish.Kaplan.Amodei.ea.2018`。
    1. 利用 :eqref:`eq_mdl-opt-variance` 证明中建立的 $\hat{\mathbf{g}}_b$ 的协方差 $\boldsymbol{\Sigma}/b$，证明更新后的期望损失在
       $\eta_{\textrm{opt}}(b) = \eta_{\max} / (1 + B_{\textrm{noise}}/b)$
       处最小，期望改进为 $\Delta_{\max} / (1 + B_{\textrm{noise}}/b)$，其中

       $$
       \eta_{\max} = \frac{\|\mathbf{g}\|^2}{\mathbf{g}^\top \mathbf{H} \mathbf{g}},
       \qquad
       \Delta_{\max} = \frac{\|\mathbf{g}\|^4}{2\,\mathbf{g}^\top \mathbf{H} \mathbf{g}},
       \qquad
       B_{\textrm{noise}} = \frac{\operatorname{tr}(\mathbf{H} \boldsymbol{\Sigma})}{\mathbf{g}^\top \mathbf{H} \mathbf{g}}.
       $$

    1. :citet:`Goyal.Dollar.Girshick.ea.2017` 的线性缩放规则把 $\eta$ 与 $b$ 乘以同一因子。对哪些批量大小，这条规则可由 $\eta_{\textrm{opt}}(b)$ 推出？当 $b \gg B_{\textrm{noise}}$ 时，更大的批量每步能多获得什么？
    1. 当 $\mathbf{H}$ 与单位阵成比例时，$B_{\textrm{noise}}$
       化为 $B_{\textrm{simple}} = \operatorname{tr}\boldsymbol{\Sigma} / \|\mathbf{g}\|^2$，
       即正文的梯度噪声尺度 $b_{\textrm{noise}}$。对本节的逻辑回归问题，在 $\mathbf{x} = \mathbf{0}$ 处以及以 $\eta = 0.5$ 走 $5$、$10$、$20$ 步完整梯度之后，用 `example_grads` 与 Hessian
       $\mathbf{H}(\mathbf{x}) = \frac1n \sum_i s_i(1 - s_i)\,\mathbf{a}_i \mathbf{a}_i^\top + 0.1\,\mathbf{I}$
       （其中 $s_i = 1/(1 + e^{y_i \mathbf{a}_i^\top \mathbf{x}})$）计算
       $B_{\textrm{simple}}$ 与 $B_{\textrm{noise}}$。随着迭代点逼近最优值，噪声尺度如何变化？把 $B_{\textrm{noise}}$ 视作区分 (b) 两种情形的临界批量大小。一次训练过程中批量大小应如何变化？
   :exlabel:`ex_mdl-gradient-based-optimization-use-eqref-eq-mdl`

1. [code] **$1/k$ 时间表中的常数。** ●● 正文在主导阶上找到了 :eqref:`eq_mdl-opt-one-over-k-constant` 的常数 $A$。本题把它严格化并带到贯穿示例上。
    1. 设 $t = k + k_0$，且对一切 $k \ge 0$ 有
       $u_{k+1} \le (1 - a/t)\, u_k + q/t^2$，其中 $a > 1$、
       $q > 0$、$u_k \ge 0$、$k_0 \ge a$。用归纳法证明
       $u_k \le \nu/(k + k_0)$，其中 $\nu = \max\{q/(a - 1),\ k_0 u_0\}$。
       （提示：$1 - a/t \ge 0$，且 $1/t - 1/t^2 \le 1/(t + 1)$。）
    1. 把该引理用于递推
       $e_{k+1} = (1 - c\mu/t)^2 e_k + c^2\sigma^2/t^2$。证明当 $t \ge k_0$ 时
       $(1 - c\mu/t)^2 \le 1 - (2c\mu - (c\mu)^2/k_0)/t$，从而任何 $2c\mu > 1$ 在 $k_0$ 足够大时给出 $e_k = O(1/k)$。
       指出 $a$ 与 $q$，并证明当 $k_0 \to \infty$ 时 $q/(a - 1) \to A$。
    1. 对 $2c\mu < 1$，从乘积
       $\prod_{j<k}(1 - c\mu/(j + k_0))^2$ 与展开的噪声和证明 $e_k = \Theta(k^{-2c\mu})$。
    1. 取 $\mu = \sigma = 1$、$k_0 = 10$、$e_0 = 1$，对 $c \in \{0.1, 0.25, 0.5, 1, 2\}$ 把递推迭代到 $k = 10^6$。报告 $k = 10^5$ 与 $10^6$ 之间的对数--对数斜率以及 $10^6$ 处的 $k\, e_k$ 值。哪个代价更大：常数取 $A$ 的极小值点的两倍，还是一半？
    1. 在贯穿示例 $\tfrac12(x_1^2 + 1000\,x_2^2)$ 上且每坐标为单位噪声时，第一步的稳定性迫使
       $c/k_0 < 2/1000$。取 $c = 1/\mu = 1$、$k_0 = 1000$、
       $\mathbf{x}_0 = (1, 1)$、$K = 10^4$。用双坐标递推计算期望损失（约为 $4.2 \times 10^{-3}$），并与常数步 $\eta = 10^{-3}$（$7.5 \times 10^{-4}$）以及从同一 $\eta_0$ 出发的余弦衰减（$1.0 \times 10^{-4}$）比较。$1/k$ 衰减饿死了哪个坐标，条件数为何又在 $k_0$ 中重现？
   :exlabel:`ex_mdl-gradient-based-optimization-one-over-k-constant`

1. [code] **SVRG 内循环与 SAGA。** 使用本节的岭回归数据与函数
   `component_grad`、`full_grad_sum`、`objective`，预算为 $36n = 10{,}800$ 次样本梯度求值，即 SVRG 单元所报 $12$ 个轮次背后的预算。以把差距压到 $10^{-10}$ 以下所需的求值次数衡量每次运行，每个轮次检查一次。
    1. 让内循环跑 $m$ 步，则一个轮次花费 $n + 2m$ 次求值；在
       $\eta \in \{0.01, 0.02\}$ 下取 $m \in \{10, 30, 75, 300, 1200\}$。每个步长下哪个 $m$ 最好？解释摊销快照梯度与让控制变量过期之间的权衡，以及最好的 $m$ 为何随 $\eta$ 移动。
    1. 实现 SAGA：维护一张存有每个样本最近梯度的表，在 $\mathbf{x}_0$ 处花 $n$ 次求值填满，并用
       $\nabla f_i(\mathbf{x}) - \mathbf{t}_i + \tfrac1n \sum_j \mathbf{t}_j$
       作为估计量，其中 $\mathbf{t}_i$ 是样本 $i$ 的表项。在两个步长下比较 SAGA 与最好的 SVRG 运行。这个问题里表要存多少个数？若每个样本只存标量 $\mathbf{a}_i^\top\mathbf{x} - y_i$，多少个就够？
   :exlabel:`ex_mdl-adaptive-stochastic-methods-svrg-inner-loop`

1. **有偏梯度估计量。** ● 保留 :eqref:`eq_mdl-opt-sgd-oracle` 的方差界——现在围绕条件均值度量——但把无偏性换成
   $\mathbb{E}[\mathbf{g}_k \mid \mathbf{x}_k] = \nabla f(\mathbf{x}_k) + \boldsymbol{\delta}_k$
   且 $\|\boldsymbol{\delta}_k\| \le \delta$。
    1. 对 $\eta \le 1/L$ 重做 :eqref:`eq_mdl-opt-ghadimi-lan` 的证明，并证明

       $$\frac{1}{K} \sum_{k=0}^{K-1} \mathbb{E}\left[\|\nabla f(\mathbf{x}_k)\|^2\right] \;\le\; \frac{2\Delta}{\eta K} + L\eta\sigma^2 + \delta^2.$$

       在展开它之前，对项
       $\tfrac{L\eta^2}{2}\|\nabla f(\mathbf{x}_k) + \boldsymbol{\delta}_k\|^2$
       先用 $L\eta \le 1$。
    1. 证明项 $\delta^2$ 无法移除：给出一个一维 $f$ 与一个常数偏差，使 $\sigma = 0$ 的 SGD 收敛到 $|f'|^2 = \delta^2$ 的点。
    1. 一次均匀无放回抽取的小批量仍是完整梯度的无偏估计量。下列估计量中哪些在此意义下有偏：随机重排（:numref:`sec_sgd`）中某一步的样本梯度——它每个轮次以新的随机顺序访问每个样本一次；被截断到固定最大范数的随机梯度；在 $\tau$ 步之前的迭代点处评估的梯度，如异步训练中那样？
   :exlabel:`ex_mdl-stochastic-gradient-methods-biased-estimators`

1. [code] **迭代点平均。** ● :citet:`Polyak.Juditsky.1992` 证明，对缓慢衰减或常数步的运行取迭代点平均，可以达到最优可能的常数。考虑常数步
   $\eta \in (0, 2/\lambda)$、从其平稳分布出发的标量模型。
    1. 证明 $\textrm{Cov}(x_j, x_k) = V\rho^{|j - k|}$。
    1. 证明平均 $\bar{x}_K = \frac1K \sum_{k<K} x_k$ 满足
       $\mathbb{E}[\bar{x}_K^2] = \frac{V}{K}\cdot\frac{1 + \rho}{1 - \rho} - O(K^{-2})$，
       且对每个这样的 $\eta$ 都有 $V(1 + \rho)/(1 - \rho) = \sigma^2/\lambda^2$：在一阶意义上，平均迭代点不依赖步长。
    1. 用模拟检验：$K = 2000$、$4{,}000$ 次运行，$\eta = 0.3$ 与
       $\eta = 0.1$，$\lambda = \sigma = 1$。两种情形下你都应发现
       $\mathbb{E}[\bar{x}_K^2] \approx 5 \times 10^{-4}$，而末次迭代点的地板分别为 $0.18$ 与 $0.053$。
    1. 改为从 $x_0 = 3$ 出发时，平均值会记住暂态。证明它对 $\mathbb{E}[\bar{x}_K^2]$ 的贡献约为
       $(x_0/(\eta\lambda K))^2$，并判断何时只平均运行的后一半更好。
    1. 与最好的 $1/k$ 时间表（其常数为
       $A = \sigma^2/\mu^2$）比较。到达速率 $\sigma^2/(\mu^2 K)$ 的这两条路各自需要什么？
   :exlabel:`ex_mdl-stochastic-gradient-methods-iterate-averaging`

1. [code] **插值与线性收敛。** ●● 设每个 $f_i$ 凸且梯度 $L_i$-Lipschitz，$f$ 是 $\mu$-强凸的，且每个 $f_i$ 都在同一点 $\mathbf{x}^\star$ 处最小——如模型以零损失精确拟合每个训练样本的情形。该分析遵循
   :citet:`Vaswani.Bach.Schmidt.2019`。
    1. 证明 $\mathbb{E}_i\|\nabla f_i(\mathbf{x})\|^2 \le 2L_{\max}(f(\mathbf{x}) - f^\star)$。
       （提示：在 $\mathbf{x}^\star$ 处最小的凸 $L$-光滑函数 $h$ 满足
       $\|\nabla h(\mathbf{x})\|^2 \le 2L(h(\mathbf{x}) - h(\mathbf{x}^\star))$。）
    1. 由此推出：常数 $\eta \le 1/L_{\max}$ 的单样本 SGD 满足
       $\mathbb{E}\|\mathbf{x}_{k+1} - \mathbf{x}^\star\|^2 \le (1 - \eta\mu)\,\mathbb{E}\|\mathbf{x}_k - \mathbf{x}^\star\|^2$：
       线性收敛且没有地板。此时 $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)$ 是多少？
    1. 在 $n = 50$ 个样本、$d = 100$ 个参数、$\eta = 1/L_{\max}$、$\mathbf{x}_0 = \mathbf{0}$ 的最小二乘上检验。迭代点停留在 $\mathbf{A}$ 的行空间内，那里 $f$ 强凸，故 (b) 在其上适用。证明差距在标签一致时线性下降，在标签被标准差 $0.5$ 的噪声污染时也线性下降，并解释为什么这里的噪声无关紧要。
    1. 换 $n = 200$、$d = 100$ 重复。此时含噪标签把地板带了回来。为什么？
   :exlabel:`ex_mdl-stochastic-gradient-methods-interpolation`

[Discussions](https://d2l.discourse.group/t/36859)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §35.4]{.kicker}

随机梯度方法<br>**minibatch variance · stationary noise floor · Robbins–Monro decay · fixed-budget rates · variance reduction**
:::
:::

::: {.slide title="为什么小批量噪声改变了优化问题"}
[Motivation]{.kicker}

在 $n = 10^9$ 个样本上训练基础模型从不评估精确梯度 $\nabla f(\mathbf{x}) = \frac{1}{n}\sum_{i=1}^n \nabla f_i(\mathbf{x})$：

::: {.cols}
::: {.col}
- **精确梯度的代价：** 在 $\tfrac12(x_1^2 + 1000\,x_2^2)$ 上达到六位精度需要 $\approx 7{,}000$ 步全批更新——即 $7 \times 10^{12}$ 次样本求值。
- **小批量捷径：** 对大小 $b = 256$ 的随机小批量 $\mathcal{B}$ 取平均，每步便宜约 $4 \times 10^6$ 倍，且平均而言方向正确。
:::

::: {.col}
- **梯度噪声的代价：** 在 $f(x) = \tfrac12 x^2$ 上，单位方差梯度噪声、常数步长 $\eta = 0.1$ 时，迭代点永不收敛到 $x^\star = 0$。
- 相反，其均方稳定在 $\mathbb{E}[x_k^2] \to \frac{0.1}{1.9} \approx 0.053$，永远在离最小值约 $0.23$ 处游荡。
:::
:::

::: {.d2l-note}
梯度噪声把核心问题从优化器*需要多少步*，变成了给定步长与预算*能离最小值多近*。
:::
:::

::: {.slide title="小批量梯度与 1/b 方差定律"}
[Minibatch Statistics]{.kicker}

::: {.cols .vc}
::: {.col}
对 $b$ 个逐样本协方差为 $\boldsymbol{\Sigma}$ 的独立样本梯度，小批量平均 $\hat{\mathbf{g}}_b(\mathbf{x}) = \frac{1}{b}\sum_{i \in \mathcal{B}}\nabla f_i(\mathbf{x})$ 无偏，方差为：

$$\mathbb{E}\big[\|\hat{\mathbf{g}}_b(\mathbf{x}) - \nabla f(\mathbf{x})\|^2\big] = \frac{\operatorname{tr}\boldsymbol{\Sigma}}{b}$$

- **平方根幅度定律：** RMS 噪声幅度按 $1/\sqrt{b}$ 下降，因此把噪声缩小 $10\times$ 需要 $100\times$ 更大的批量。
- **梯度噪声尺度：** 在 $b_{\mathrm{noise}} = \operatorname{tr}\boldsymbol{\Sigma}/\|\nabla f(\mathbf{x})\|^2$ 处信号与噪声功率相等。
:::

::: {.col .fig}
@fig:ch35-opt-minibatch-variance-law
:::
:::
:::

::: {.slide title="1/b 噪声定律的实证检验"}
[Minibatch Statistics]{.kicker}

在 $\ell_2$ 正则化逻辑回归（$n = 200$ 个样本、$d = 5$ 个特征）上于 $\mathbf{x} = \mathbf{0}$ 处评估，单样本噪声功率为 $\operatorname{tr}\boldsymbol{\Sigma} \approx 1.1$，每个批量大小 $10{,}000$ 个随机小批量在所有尺度上都与 $\operatorname{tr}\boldsymbol{\Sigma}/b$ 吻合：

@!gradient-based-optimization-sgd-variance

::: {.d2l-note}
无放回抽样（标准的轮次打乱）把这一方差乘上有限总体因子 $(n - b)/(n - 1)$，只要 $b \ll n$ 它便接近 $1$。
:::
:::

::: {.slide title="梯度噪声下的精确二阶矩递推"}
[The Noise Floor]{.kicker}

::: {.cols .vc}
::: {.col}
对标量模态 $f(x) = \tfrac12\lambda x^2$ 与带噪梯度 $g_k = \lambda x_k + \xi_k$（$\mathbb{E}[\xi_k \mid x_k] = 0, \mathbb{E}[\xi_k^2 \mid x_k] = \sigma^2$），二阶矩 $e_k = \mathbb{E}[x_k^2]$ 满足（$\rho = 1 - \eta\lambda$）：

$$e_{k+1} = \rho^2\,e_k + \eta^2\sigma^2$$

- **正交的噪声注入：** 交叉项 $\mathbb{E}[x_k\xi_k] = 0$ 由重期望（iterated expectations）消失。
- **物理平衡：** 每步把已有方差收缩 $\rho^2$ 倍，同时注入新的噪声功率 $\eta^2\sigma^2$。
:::

::: {.col .fig}
@fig:ch35-opt-second-moment-balance
:::
:::
:::

::: {.slide title="闭式轨迹与平稳噪声球"}
[The Noise Floor]{.kicker}

::: {.cols .vc}
::: {.col}
当 $0 < \eta < 2/\lambda$（$|\rho| < 1$）时，线性递推 $e_{k+1} = \rho^2 e_k + \eta^2\sigma^2$ 有唯一的平稳不动点 $V = \rho^2 V + \eta^2\sigma^2$：

$$e_k = V + \rho^{2k}(e_0 - V)$$

- **平稳噪声地板：**
  $$V = \frac{\eta^2\sigma^2}{1 - \rho^2} = \frac{\eta\,\sigma^2}{\lambda(2 - \eta\lambda)} \approx \frac{\eta\,\sigma^2}{2\lambda}$$
- **两阶段动力学：** 确定性暂态 $\rho^{2k}(e_0 - V)$ 按几何速度衰减，落入 RMS 半径 $\sqrt{V} \propto \sqrt{\eta}$ 的平稳**噪声球**。
:::

::: {.col .fig}
@fig:mdl-opt-sgd-noise-ball
:::
:::
:::

::: {.slide title="损失地板的相加性与线性批量缩放"}
[The Noise Floor]{.kicker}

深度学习中我们关心的是期望次优差距 $\mathbb{E}[f(\mathbf{x}_k)] - f^\star$ 而非参数距离：

- **损失地板中的曲率消去：** 对标量模态 $f(x) = \tfrac12\lambda x^2$，把 $V$ 乘以 $\tfrac12\lambda$ 在小步长区间（$\eta\lambda \ll 1$）消去 $\lambda$：
  $$\mathbb{E}[f(x_\infty)] = \tfrac12\lambda V = \frac{\eta\,\sigma^2}{2(2 - \eta\lambda)} \approx \frac{\eta\,\sigma^2}{4}$$
  更平坦的方向让迭代点游荡得更远（$\propto 1/\lambda$），其倍数恰被平坦度从损失中折掉的倍数（$\propto \lambda$）抵消。
- **跨 $d$ 个特征模态求和：** 在 $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ 上且小批量协方差为 $\boldsymbol{\Sigma}/b$ 时，各模态方差之和为 $\sum_{i=1}^d \sigma_i^2 = \operatorname{tr}\boldsymbol{\Sigma}/b$，总期望损失地板为：
  $$\mathbb{E}[f(\mathbf{x}_\infty)] = \sum_{i=1}^d \frac{\eta\,\sigma_i^2}{2(2 - \eta\lambda_i)} \approx \frac{\eta\,\operatorname{tr}\boldsymbol{\Sigma}}{4b}$$
- **线性缩放规则：** 因为地板只通过 $\eta/b$ 依赖 $(\eta, b)$，批量加倍、学习率减半以完全相同的倍数降低噪声地板。
:::

::: {.slide title="κ = 1000 山谷上的速度与精度"}
[Running Benchmark]{.kicker}

::: {.cols .vc}
::: {.col}
在 $f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$ 上，$\eta = 1/L = 10^{-3}$，单位噪声（$\sigma_1^2 = \sigma_2^2 = 1$）：

- **平坦模态（$\lambda_1 = 1$）：** 以 $\rho_1 = 0.999$ 收缩，需 $\approx 3{,}450$ 步才把暂态衰减到地板 $\tfrac12\lambda_1 V_1 = 2.5 \times 10^{-4}$（$33\%$）。
- **陡峭模态（$\lambda_2 = 1000$）：** $1$ 步内收缩完（$\rho_2 = 0$），但由于 $2 - \eta\lambda_2 = 1$，它贡献 $\tfrac12\lambda_2 V_2 = 5.0 \times 10^{-4}$（占总损失地板 $7.5 \times 10^{-4}$ 的 $67\%$）。
:::

::: {.col .fig .big}
@fig:ch35-opt-valley-noise-penalty
:::
:::
:::

::: {.slide title="突破地板：Robbins–Monro 条件"}
[Step-Size Decay]{.kicker}

::: {.cols .vc}
::: {.col}
要突破常数步的噪声地板，衰减时间表 $\eta_k \to 0$ 必须平衡两个级数：

$$\sum_{k=1}^\infty \eta_k = \infty, \qquad \sum_{k=1}^\infty \eta_k^2 < \infty$$

- **无限可达（$\sum \eta_k = \infty$）：** 保证迭代点能离开 $\mathbf{x}_0$ 任意远、到达 $\mathbf{x}^\star$。
- **有限累计噪声（$\sum \eta_k^2 < \infty$）：** 保证注入的总方差 $\sigma^2\sum \eta_k^2$ 保持有限（$\eta_k = c/(k + k_0)$ 满足）。
:::

::: {.col .fig}
@fig:ch35-opt-robbins-monro-balance
:::
:::
:::

::: {.slide title="逻辑回归上的固定步长 vs. 1/k 衰减"}
[Step-Size Decay]{.kicker}

在我们的 $\ell_2$ 正则化逻辑回归基准（$n = 200, d = 5, b = 8$）上，比较常数步 $\eta = 0.8$ 与 $\eta = 0.4$ 及衰减时间表 $\eta_k = 0.8 / (1 + k/100)$：

@!gradient-based-optimization-sgd-schedule

- 把常数步从 $0.8$ 减半到 $0.4$ 使渐近损失平台减半（在非二次目标上确认 $V \propto \eta$），而 $1/k$ 时间表低 $20\times$–$90\times$ 且仍在下降。
:::

::: {.slide title="为什么 c/k 时间表中的常数 c 至关重要"}
[Step-Size Decay]{.kicker}

::: {.cols .vc}
::: {.col}
把 $\eta_k = c/t$（$t = k + k_0$）代入二阶矩递推得：

$$e_{k+1} = \left(1 - \frac{c\mu}{t}\right)^{\!2} e_k + \frac{c^2\sigma^2}{t^2}$$

- **临界阈值（$2c\mu > 1$）：** 匹配 $e_k \approx A/t$ 得 $A = \frac{c^2\sigma^2}{2c\mu - 1}$，在 $c^\star = 1/\mu$ 处最小（$e_k \approx \frac{\sigma^2}{\mu^2 k}$）。
- **灾难性变慢（$2c\mu < 1$）：** 步长缩小得比迭代点收缩更快，速率退化为 $\Theta(k^{-2c\mu})$。
:::

::: {.col .fig}
@fig:ch35-opt-one-over-k-threshold
:::
:::
:::

::: {.slide title="1/k 时间表的敏感性与条件数"}
[Step-Size Decay]{.kicker}

阈值 $2c\mu > 1$ 解释了为什么裸的 $1/k$ 衰减在深度学习中脆弱、为什么现代流程偏爱更慢的衰减时间表或迭代点平均：

- **最优常数 $c^\star = 1/\mu$：** 对 $A(c) = \frac{c^2\sigma^2}{2c\mu - 1}$ 在 $c > \frac{1}{2\mu}$ 上最小化选出 $c^\star = \frac{1}{\mu}$，达到 minimax 速率 $e_k \approx \frac{\sigma^2}{\mu^2 k}$。
- **不对称的敏感性：** 把 $c$ 选大两倍（$c = 2/\mu$）只使 $A$ 高 $33\%$（$A = \frac{4}{3}\frac{\sigma^2}{\mu^2}$）；而选小四倍（$c = 1/(4\mu)$）会把指数从 $O(k^{-1})$ 毁成 $O(k^{-1/2})$。
- **病态条件经 $k_0$ 重现：** 在 $\tfrac12(x_1^2 + 1000\,x_2^2)$ 上，为平坦模态设 $c = 1/\mu = 1$，同时为刚性模态保持 $\eta_0 = c/k_0 < 2/L = 2/1000$，迫使 $k_0 > 500$，饿死了平坦模态的早期进展。
:::

::: {.slide title="现代时间表形状：余弦与 WSD"}
[Practical Schedules]{.kicker}

::: {.cols .vc}
::: {.col}
在以基础学习率 $\eta_0$ 出发、共 $K$ 步的固定训练时程上，现代预训练偏爱早期保持较大、随后平滑衰减到零（$k = K$）的时间表：

- **余弦衰减：**
  $$\eta_k^{\mathrm{cos}} = \tfrac12\eta_0\left(1 + \cos\frac{\pi k}{K}\right)$$
- **Warmup–Stable–Decay（WSD）：** 前 $80\%$ 预算保持 $\eta_0$ 不变，最后 $20\%$ 线性衰减，使平台上的检查点可以分支到任意时程 $K$。
:::

::: {.col .fig}
@fig:mdl-opt-schedule-zoo
:::
:::
:::

::: {.slide title="用精确递推为时间表形状排序"}
[Practical Schedules]{.kicker}

由于 $e_{k+1} = (1 - \eta_k\lambda)^2 e_k + \eta_k^2\sigma^2$ 对任意时变序列 $\eta_k$ 逐点成立，我们能在零采样噪声下算出 $K = 2000$ 步内精确的期望损失曲线 $\mathbb{E}[f(x_k)] = \tfrac12\lambda e_k$：

@!adaptive-stochastic-methods-schedules

- WSD 在前 $1{,}600$ 步停在常数步的地板（$0.0882$）上，随后在 $400$ 步线性冷却中下降 $14.4\times$；余弦与 $c/(k+k_0)$ 持续衰减，达到 $\approx 1.8 \times 10^{-3}$。
:::

::: {.slide title="固定计算预算：暂态与噪声的平衡"}
[Fixed-Budget Rates]{.kicker}

::: {.cols .vc}
::: {.col}
当计算预算 $K$ 事先固定且 $\mu = 0$（无强凸性）时，什么常数学习率 $\eta$ 最小化最终误差？

- **普适的两项界结构：**
  $$\text{Error}(K, \eta) \le \underbrace{\frac{\text{Initial Gap}}{\eta K}}_{\text{transient progress}} + \underbrace{\eta \cdot (\text{Noise Scale})}_{\text{stationary noise floor}}$$
- **最优预算缩放：** 平衡两个竞争项总选出 $\eta^\star \propto 1/\sqrt{K}$，给出整体收敛速率 $O(1/\sqrt{K})$。
:::

::: {.col .fig}
@fig:mdl-opt-budget-tradeoff
:::
:::
:::

::: {.slide title="凸 SGD 的 O(1/√K) 速率证明"}
[Convex Budget Proof]{.kicker}

::: {.cols .vc}
::: {.col}
对凸 $f$，在 $\|\mathbf{x}_0 - \mathbf{x}^\star\| \le D$ 与 $\mathbb{E}[\|\mathbf{g}_k\|^2 \mid \mathbf{x}_k] \le G^2$ 下，把距离展开逐项相消并对 $\bar{\mathbf{x}}_K = \frac{1}{K}\sum_{k=0}^{K-1}\mathbf{x}_k$ 用 Jensen 不等式得：

$$\mathbb{E}\big[f(\bar{\mathbf{x}}_K)\big] - f^\star \le \frac{D^2}{2\eta K} + \frac{\eta G^2}{2}$$

- **Minimax 预算步：** 取 $\eta^\star = \frac{D}{G\sqrt{K}}$ 平衡两项，达到 $\mathbb{E}[f(\bar{\mathbf{x}}_K)] - f^\star \le \frac{DG}{\sqrt{K}}$，且无需光滑性。
:::

::: {.col .fig}
@fig:ch35-opt-convex-sgd-telescoping
:::
:::
:::

::: {.slide title="非凸 SGD：Ghadimi–Lan 驻点界"}
[Nonconvex Budget Proof]{.kicker}

对非凸神经网络，设 $f$ 为 $L$-光滑，$\Delta = f(\mathbf{x}_0) - f^\star$，且随机梯度满足 $\mathbb{E}[\mathbf{g}_k \mid \mathbf{x}_k] = \nabla f(\mathbf{x}_k)$、$\mathbb{E}[\|\mathbf{g}_k - \nabla f(\mathbf{x}_k)\|^2 \mid \mathbf{x}_k] \le \sigma^2$：

- **第 1 步：随机下降引理：** 把 $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\mathbf{g}_k$ 代入 $L$-光滑二次上界，并用 $\mathbb{E}[\|\mathbf{g}_k\|^2 \mid \mathbf{x}_k] \le \|\nabla f(\mathbf{x}_k)\|^2 + \sigma^2$：
  $$\mathbb{E}\big[f(\mathbf{x}_{k+1}) \mid \mathbf{x}_k\big] \le f(\mathbf{x}_k) - \eta\left(1 - \frac{L\eta}{2}\right)\|\nabla f(\mathbf{x}_k)\|^2 + \frac{L\eta^2\sigma^2}{2}$$
- **第 2 步：对 $\eta \le 1/L$（故 $1 - L\eta/2 \ge \tfrac12$）逐项相消：** 对 $k = 0, \ldots, K-1$ 求和并除以 $\eta K / 2$，控制平均平方梯度范数：
  $$\frac{1}{K}\sum_{k=0}^{K-1}\mathbb{E}\big[\|\nabla f(\mathbf{x}_k)\|^2\big] \le \frac{2\Delta}{\eta K} + L\eta\sigma^2$$
:::

::: {.slide title="非凸最优步长与样本复杂度"}
[Nonconvex Budget Proof]{.kicker}

::: {.cols .vc}
::: {.col}
返回均匀抽取的迭代点 $\mathbf{x}_R$（$R \sim \mathrm{Uniform}\{0, \ldots, K-1\}$），取 $\eta^\star = \min\!\big(\frac{1}{L}, \sqrt{\frac{2\Delta}{L\sigma^2 K}}\big)$ 可证明：

$$\mathbb{E}\big[\|\nabla f(\mathbf{x}_R)\|^2\big] \le \frac{2L\Delta}{K} + 2\sigma\sqrt{\frac{2L\Delta}{K}}$$

- **为什么随机停止？** SGD 无法观察精确的 $\|\nabla f(\mathbf{x}_k)\|$ 来挑最好的迭代点，因此随机抽 $R$ 把平均变成期望。
- **$O(1/\epsilon^4)$ 样本复杂度：** 把 $\mathbb{E}\|\nabla f\|^2$ 缩小 $100\times$（即 RMS 梯度缩小 $10\times$）需要 $10^4\times$ 更多的步数。
:::

::: {.col .fig}
@fig:ch35-opt-ghadimi-lan-random-stop
:::
:::
:::

::: {.slide title="在 tanh 神经元上测量非凸速率"}
[Empirical Verification]{.kicker}

训练非凸单神经元回归模型 $f(\mathbf{x}) = \frac{1}{n}\sum_{i=1}^n \big(\tanh(\mathbf{a}_i^\top\mathbf{x}) - y_i\big)^2$（$n = 64, d = 5$），$\eta = 0.5/\sqrt{K}$，跨预算 $K \in \{125, 500, 2000, 8000\}$，追踪理论的 $K^{-1/2}$ 定律：

@!adaptive-stochastic-methods-ghadimi-lan

- 随机迭代点度量 $\mathbb{E}\|\nabla f(\mathbf{x}_R)\|^2$ 以对数--对数斜率 $\approx -0.60$ 衰减，紧贴最坏情形 $-0.50$ 的保证。
:::

::: {.slide title="有限和目标：插值与噪声的对决"}
[Variance Reduction]{.kicker}

为什么常数步 SGD 会停在噪声地板上？在全局极小值点 $\mathbf{x}^\star$，平均梯度为零（$\nabla f(\mathbf{x}^\star) = \frac{1}{n}\sum_{i=1}^n \nabla f_i(\mathbf{x}^\star) = \mathbf{0}$），但各样本梯度 $\nabla f_i(\mathbf{x}^\star)$ 一般不为零：

- **插值情形（$\nabla f_i(\mathbf{x}^\star) = \mathbf{0}$ 对所有 $i$）：** 当过参数化网络以零损失拟合每个训练样本时，每个分量梯度在 $\mathbf{x}^\star$ 都为零。噪声方差 $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star) = 0$ 在最优值处自动消失，常数步 SGD 无噪声地板地线性收敛。
- **非插值的有限和（$\nabla f_i(\mathbf{x}^\star) \neq \mathbf{0}$）：** 当各样本在 $\mathbf{x}^\star$ 处意见不一时，我们可以用蒙特卡洛**控制变量**抵消其持续的方差——减去一个相关的梯度，其在 $n$ 个样本上的精确均值已知。
:::

::: {.slide title="SVRG：快照控制变量收缩方差"}
[Variance Reduction]{.kicker}

::: {.cols .vc}
::: {.col}
**SVRG** 周期性地保存快照 $\tilde{\mathbf{x}}$ 及其精确完整梯度 $\nabla f(\tilde{\mathbf{x}})$，并构造无偏的控制变量估计量：

$$\tilde{\mathbf{g}}_i(\mathbf{x}) = \nabla f_i(\mathbf{x}) - \nabla f_i(\tilde{\mathbf{x}}) + \nabla f(\tilde{\mathbf{x}})$$

- **消失的方差：** 由每个 $f_i$ 的 $L_{\max}$-光滑性，$\mathbb{E}_i\|\tilde{\mathbf{g}}_i(\mathbf{x}) - \nabla f(\mathbf{x})\|^2 \le L_{\max}^2\|\mathbf{x} - \tilde{\mathbf{x}}\|^2$。
- **固定 $\eta$ 下的线性收敛：** 当 $\mathbf{x}, \tilde{\mathbf{x}} \to \mathbf{x}^\star$ 时，梯度噪声消失而无需衰减 $\eta$。
:::

::: {.col .fig}
@fig:ch35-opt-svrg-control-variate
:::
:::
:::

::: {.slide title="岭回归上的 SVRG vs. SGD"}
[Variance Reduction]{.kicker}

在岭回归（$n = 300, d = 12$）上，以同一常数步长 $\eta = 0.02$、每轮次同为 $3n$ 次样本梯度的预算，比较单样本 SGD 与 SVRG：

@!mdl-adaptive-svrg

- **SGD** 永久停在精确的理论噪声地板 $\sum_i \frac{\eta\sigma_i^2}{2(2-\eta\lambda_i)} \approx 2 \times 10^{-2}$；而 **SVRG** 每轮次几何收缩约 $8\times$，一直降到机器精度（$10^{-11}$）。
:::

::: {.slide title="概念自检：噪声地板、时间表与预算"}
[Concept Check]{.kicker}

检验你对随机梯度动力学的理解：

1. 在 $\lambda = \sigma = 1$ 的标量二次函数上，$\eta = 0.3$ 时的期望损失地板是多少？若同时把 $\eta$ 减半到 $0.15$、批量大小 $b$ 翻倍，地板下降几倍？
2. 设强凸目标的最小曲率 $\mu = 0.25$。时间表 $\eta_k = c/(k + k_0)$ 要达到 $O(1/k)$ 速率，$c$ 须满足什么条件？哪个 $c$ 使渐近常数最小？
3. 对光滑非凸损失，$L = \Delta = \sigma = 1$、预算 $K = 10^6$ 时，Ghadimi–Lan 定理给出什么步长 $\eta$ 与驻点界？

::: {.d2l-note .fragment .fade-up}
**答案：** **(1)** 在 $\eta = 0.3$ 处，损失地板为 $\frac{\eta\sigma^2}{2(2 - \eta\lambda)} = \frac{0.3}{3.4} \approx 0.0882$。$\eta$ 减半、$b$ 翻倍使 $\eta/b$ 缩小 **$4\times$**（还略多，$\approx 4.3\times$，因为 $2 - \eta\lambda$ 从 $1.7$ 增到 $1.85$）。**(2)** 要求 $2c\mu > 1$ 且 $\mu = 0.25$，迫使 **$c > 2$**；低于 $c = 2$ 时收敛变慢为 $O(k^{-c/2})$。最优常数为 $c^\star = 1/\mu = \mathbf{4}$。**(3)** $\eta = \sqrt{2\Delta/(L\sigma^2 K)} = \sqrt{2} \times 10^{-3} \approx \mathbf{0.00141}$，保证 $\mathbb{E}\|\nabla f(\mathbf{x}_R)\|^2 \le 2 \times 10^{-6} + 2\sqrt{2} \times 10^{-3} \approx \mathbf{0.00283}$。
:::
:::

::: {.slide title="总结：随机梯度方法与速率"}
[Key Takeaways]{.kicker}

| 情形 / 算法 | 步长 / 估计量 | 收敛速率 / 地板 | 关键机制与实践要点 |
| :--- | :--- | :--- | :--- |
| **常数步 SGD** | 固定 $\eta \in (0, 2/L)$，小批量 $b$ | 暂态 $\rho^{2k} \to$ 损失地板 $\approx \frac{\eta \operatorname{tr}\boldsymbol{\Sigma}}{4b}$ | 初期下降快，停在 $\propto \eta/b$ 的噪声球内 |
| **Robbins–Monro 衰减** | $\eta_k = \frac{c}{k + k_0}$，$2c\mu > 1$ | $\mathbb{E}\|\mathbf{x}_k - \mathbf{x}^\star\|^2 \approx \frac{c^2\sigma^2}{(2c\mu - 1)k}$ | 突破噪声地板；若 $c < \frac{1}{2\mu}$ 退化为 $O(k^{-2c\mu})$ |
| **凸固定预算** | 固定 $\eta = \frac{D}{G\sqrt{K}}$，平均 $\bar{\mathbf{x}}_K$ | $\mathbb{E}[f(\bar{\mathbf{x}}_K)] - f^\star \le \frac{DG}{\sqrt{K}}$ | 无需光滑性的 minimax 最优 $O(K^{-1/2})$ |
| **非凸固定预算** | 固定 $\eta = \sqrt{\frac{2\Delta}{L\sigma^2 K}}$，随机 $\mathbf{x}_R$ | $\mathbb{E}\|\nabla f(\mathbf{x}_R)\|^2 \le \frac{2L\Delta}{K} + 2\sigma\sqrt{\frac{2L\Delta}{K}}$ | 以 $O(1/\epsilon^4)$ 步证明近似驻点性 |
| **SVRG / SAGA** | $\nabla f_i(\mathbf{x}) - \nabla f_i(\tilde{\mathbf{x}}) + \nabla f(\tilde{\mathbf{x}})$ | 方差 $\le L_{\max}^2\|\mathbf{x} - \tilde{\mathbf{x}}\|^2 \to 0$；线性速率 | 在常数 $\eta$ 下消除有限和噪声地板 |
:::
