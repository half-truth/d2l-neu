# 动量
:label:`sec_momentum`

在 :numref:`sec_gd` 中，我们看到普通梯度下降为何会在病态山谷上举步维艰：最陡的曲率 $\lambda_{\max}$ 施加了稳定性上限 $\eta < 2/\lambda_{\max}$，迫使最平坦的方向 $\lambda_{\min}$ 每步至多收缩 $O(1/\kappa)$，其中 $\kappa = \lambda_{\max}/\lambda_{\min}$ 是条件数。普通梯度下降之所以缓慢，是因为每一步只依赖瞬时梯度 $\mathbf{g}_t$。然而近期梯度的历史携带清晰的几何信息：沿谷底，连续梯度始终指向同一方向；而跨越陡壁时，随着迭代点在两侧来回越过，梯度的符号逐步交替。

:citet:`Polyak.1964` 提出沿过去梯度的指数加权求和迈步，称之为**速度**（velocity），使平坦方向上的持续分量得以累积，而陡峭方向上的振荡分量相互抵消。这与一个重球顶着摩擦滚下沟槽类似，**重球动量**（heavy-ball momentum）把二次碗上的最坏迭代次数从 $O(\kappa)$ 降到 $O(\sqrt{\kappa})$，代价是每个参数只需存储一个速度缓冲。

在本节中，我们分析速度递推、有效步长与记忆时标，以及经临界阻尼得到的 $\sqrt{\kappa}$ 加速律。随后我们在全批量 softmax 回归与 `FashionCNN` 的小批量训练上检验动量，引入 Nesterov 前瞻动量，并为调参 $\beta$ 与 $\eta$ 建立实用规则。

```{.python .input #momentum}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #momentum}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #momentum-1}
%%tab pytorch
import random
```

## 动量法

### 速度与有效步长

给定第 $t$ 步的梯度 $\mathbf{g}_t$（精确梯度或小批量），重球动量维护一个初值为 $\mathbf{v}_0 = \mathbf{0}$ 的速度向量 $\mathbf{v}_t$ 并更新：

$$
\begin{aligned}
\mathbf{v}_t &= \beta\, \mathbf{v}_{t-1} + \mathbf{g}_t, \\
\mathbf{x}_{t+1} &= \mathbf{x}_t - \eta\, \mathbf{v}_t,
\end{aligned}
$$
:eqlabel:`eq_momentum`

其中 $\beta \in [0, 1)$ 是动量系数（$\beta = 0$ 即梯度下降）。展开递推式，速度可表为所有过去梯度的指数加权求和：

$$\mathbf{v}_t = \sum_{k=0}^{t-1} \beta^k \mathbf{g}_{t-k} = \mathbf{g}_t + \beta\, \mathbf{g}_{t-1} + \beta^2\, \mathbf{g}_{t-2} + \cdots + \beta^{t-1}\, \mathbf{g}_1.$$

考虑这个加权求和对山谷 $f(\mathbf{x}) = 0.1 x_1^2 + 2 x_2^2$（$\lambda_1 = 0.2, \lambda_2 = 4$）两个坐标在 $\eta = 0.6$ 时的作用——这高于普通梯度下降的稳定上限 $2/\lambda_2 = 0.5$，此时普通梯度下降沿 $x_2$ 每步以因子 $1 - 4(0.6) = -1.4$ 发散。加入动量 $\beta = 0.5$ 稳定了轨迹，并在 $20$ 步内使两个坐标都进入原点 $0.01$ 以内：

```{.python .input #momentum-the-momentum-method-1}
%%tab pytorch, jax
h1, h2 = d2l.VALLEY_CURVATURES
f_valley, valley_grad = d2l.f_valley, d2l.valley_grad

def momentum_2d(x1, x2, v1, v2, f_grad, eta, beta):
    g1, g2 = f_grad(x1, x2)
    v1, v2 = beta * v1 + g1, beta * v2 + g2
    return x1 - eta * v1, x2 - eta * v2, v1, v2

d2l.show_trace_2d(f_valley, d2l.train_2d(momentum_2d, valley_grad, eta=0.6,
                                         beta=0.5))
```

两个极限情形解释了动量为何同时加速平坦坐标并稳定陡坐标：

* **持续梯度（平坦谷底）：** 当连续梯度几乎不变（$\mathbf{g}_{t-k} \approx \mathbf{g}$）时，速度累积到 $\mathbf{v}_t \approx (1 + \beta + \beta^2 + \cdots)\mathbf{g} = \frac{1}{1-\beta}\mathbf{g}$，得到**有效步长**
  $$\eta_\textrm{eff} = \frac{\eta}{1-\beta}.$$
* **交替梯度（陡壁）：** 当连续梯度符号交替（$\mathbf{g}_{t-k} \approx (-1)^k \mathbf{g}$）时，几何级数求和为 $1 - \beta + \beta^2 - \cdots = \frac{1}{1+\beta}$，被抑制为有效步长 $\frac{\eta}{1+\beta}$。

:numref:`fig_opt_momentum_gain` 给出了单位梯度两种情形的演示。

![速度 $v_t = \beta v_{t-1} + g_t$（蓝色）对单位梯度 $g_t$（灰色柱）在 $\beta = 0.5$ 时的行为。左图：同号梯度叠加，$v_t$ 趋向 $1/(1-\beta) = 2$。右图：符号交替的梯度大体抵消，$v_t$ 稳定为振幅 $1/(1+\beta) = 2/3$ 的振荡。](../img/mdl-opt-momentum-gain.svg)
:label:`fig_opt_momentum_gain`

在 $\eta = 0.6$、$\beta = 0.5$ 时，动量把谷底方向的进展放大到 $\eta_{\text{eff}} = 0.6 / 0.5 = 1.2$，同时把陡壁方向的振荡抑制到 $0.6 / 1.5 = 0.4 < 0.5$。因此曲率 $\lambda$ 的稳定性上限从 $\eta\lambda < 2$ 抬升到 $\eta\lambda < 2(1 + \beta)$（习题 :exref:`ex_momentum-stability`）。

### $\beta$ 的时标与小批量噪声
:label:`subsec_momentum-timescale`

由于权重 $1, \beta, \beta^2, \ldots$ 之和为 $1/(1-\beta)$，速度的有效记忆窗口为 $\tau = 1/(1-\beta)$ 步，半衰期为 $\log(1/2)/\log\beta$ 步：

```{.python .input #momentum-effective-sample-weight}
%%tab pytorch, jax
print('beta   window   half-life   weight inside the window')
for beta in [0.5, 0.9, 0.99]:
    window = 1 / (1 - beta)
    half_life = np.log(0.5) / np.log(beta)
    inside = 1 - beta ** window
    print(f'{beta:4}   {window:6.0f}   {half_life:9.1f}   {inside:24.2f}')
```

把 $\beta$ 从 $0.9$ 提到 $0.99$，记忆视野与有效步长 $\eta_{\text{eff}} = \eta/(1-\beta)$ 都扩大十倍（从 $10$ 步到 $100$ 步）。

在随机梯度 $\mathbf{g}_t = \nabla f(\mathbf{x}_t) + \boldsymbol{\xi}_t$ 下，对 $1/(1-\beta)$ 步的平均能否缩小 :numref:`sec_sgd` 的驻留噪声球？不能：每个噪声扰动 $\boldsymbol{\xi}_t$ 以权重 $1$ 进入 $\mathbf{v}_t$，并在随后各步按 $\beta^k$ 衰减，贡献的累计位移为 $\eta(1 + \beta + \beta^2 + \cdots)\boldsymbol{\xi}_t = \eta_{\text{eff}}\boldsymbol{\xi}_t$。因此在有效步长相同 $\eta_{\text{eff}} = \eta/(1-\beta)$ 时，带动量与不带动量的 SGD 收敛到方差几乎相同的驻留噪声球（习题 :exref:`ex_momentum-momentum-under-minibatch-noise`）。在受噪声限制的运行中增大 $\beta$ 时，$\eta$ 应当按 $1 - \beta$ 的比例缩小，以保持 $\eta_{\text{eff}}$ 不变。

## 加速与临界阻尼
:label:`subsec_momentum_acceleration`

特征值 $\lambda_{\min} \le \cdots \le \lambda_{\max}$、条件数 $\kappa = \lambda_{\max}/\lambda_{\min}$ 的二次函数上，$(\eta, \beta)$ 的什么选择最优？:citet:`Polyak.1964` 证明取

$$
\eta^\star = \frac{4}{\left(\sqrt{\lambda_{\max}} + \sqrt{\lambda_{\min}}\right)^2},
\qquad
\beta^\star = \left(\frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1}\right)^{2}
$$
:eqlabel:`eq_momentum-optimal`

达到最坏情形下的每步收缩因子

$$\rho^\star = \sqrt{\beta^\star} = \frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1} \approx 1 - \frac{2}{\sqrt{\kappa}},$$

把达到相对精度 $\epsilon$ 所需步数从 $\frac{\kappa}{2}\log(1/\epsilon)$ 降到 $\frac{\sqrt{\kappa}}{2}\log(1/\epsilon)$（:numref:`subsec_mdl-momentum-acceleration`）。

要看出收缩因子为何等于 $\sqrt{\beta^\star}$，把 $\eta v_t = x_t - x_{t+1}$ 代入曲率 $\lambda$ 某个特征向量上的一维速度更新，得到二阶线性递推

$$x_{t+1} = (1 + \beta - \eta\lambda)\, x_t - \beta\, x_{t-1},$$
:eqlabel:`eq_momentum-recurrence`

其特征多项式为 $z^2 - (1 + \beta - \eta\lambda)z + \beta = 0$。由韦达定理，两根之积为 $z_1 z_2 = \beta$。只要判别式 $\Delta = (1 + \beta - \eta\lambda)^2 - 4\beta$ 非正（对所有 $\beta \ge \beta_{\text{c}}(\lambda) = (1 - \sqrt{\eta\lambda})^2$ 成立），两根就是相同模长 $|z_1| = |z_2| = \sqrt{\beta}$ 的复共轭对，与曲率 $\lambda$ 无关（:numref:`fig_opt_critical_damping`）。

![重球动量沿曲率 $\lambda$ 的每步收缩因子随 $\beta$ 的变化。在临界阻尼阈值 $\beta_\textrm{c} = (1 - \sqrt{\eta\lambda})^2$ 处收敛最快；低于 $\beta_\textrm{c}$ 模式过阻尼，高于 $\beta_\textrm{c}$ 则以模长 $\sqrt{\beta}$ 振荡。](../img/mdl-opt-critical-damping.svg)
:label:`fig_opt_critical_damping`

最优参数 :eqref:`eq_momentum-optimal` 使最平与最陡特征值的临界阻尼阈值相等，$(1 - \sqrt{\eta^\star\lambda_{\min}})^2 = (\sqrt{\eta^\star\lambda_{\max}} - 1)^2 = \beta^\star$，对两个极端模式实现临界阻尼，同时保证每个中间特征值 $\lambda \in [\lambda_{\min}, \lambda_{\max}]$ 都落在欠阻尼复根区间并按 $\sqrt{\beta^\star}$ 的速率收缩。

在我们的山谷（$\kappa = 20$）上，:eqref:`eq_momentum-optimal` 给出 $\eta^\star \approx 0.668, \beta^\star \approx 0.403$，渐近收缩因子从 $0.905$ 降到 $\sqrt{\beta^\star} \approx 0.635$，达到 $10^{-6}$ 相对误差所需步数从 $139$ 降到 $40$：

```{.python .input #momentum-acceleration-and-damping-1}
%%tab pytorch, jax
def steps_to(tol, eta, beta, steps=400):
    """Steps after which |x1|, |x2| stay below tol times their start."""
    x1, x2, v1, v2, last = -5.0, -2.0, 0.0, 0.0, 0
    for t in range(1, steps + 1):
        x1, x2, v1, v2 = momentum_2d(x1, x2, v1, v2, valley_grad, eta, beta)
        if abs(x1) > 5 * tol or abs(x2) > 2 * tol:
            last = t
    return last + 1

def contraction(eta, beta):
    return max(abs(np.roots([1, -(1 + beta - eta * lam), beta])).max()
               for lam in (h1, h2))

eta_opt = 4 / (np.sqrt(h2) + np.sqrt(h1)) ** 2
beta_opt = ((np.sqrt(h2 / h1) - 1) / (np.sqrt(h2 / h1) + 1)) ** 2
print('  eta   beta   factor   steps to 1%   steps to 1e-6')
for eta, beta in [(2 / (h1 + h2), 0), (0.6, 0.5), (eta_opt, beta_opt),
                  (0.3, 0.8)]:
    print(f'{eta:5.3f}  {beta:5.3f}  {contraction(eta, beta):7.3f}  '
          f'{steps_to(1e-2, eta, beta):12d}  {steps_to(1e-6, eta, beta):14d}')
```

注意第四行（$\eta = 0.3, \beta = 0.8$）：$\beta$ 选得远高于临界阈值 $\beta_{\text{c}}$，会使两个坐标都欠阻尼、模长 $\sqrt{0.8} \approx 0.894$，轨迹越过原点在其周围来回振荡：

```{.python .input #momentum-acceleration-and-damping}
%%tab pytorch, jax
d2l.show_trace_2d(f_valley, d2l.train_2d(momentum_2d, valley_grad, eta=0.3,
                                         beta=0.8))
```

## 数据上的动量

我们的分析预言在数据上训练时存在两种截然不同的情形：

1. **曲率受限情形（梯度准确、$\kappa$ 大）：** 动量允许更大的有效步长 $\eta_{\text{eff}}$，并把所需迭代数降低很大的倍数。
2. **噪声受限情形（小批量）：** 驻留噪声下限由 $\eta_{\text{eff}} = \eta/(1-\beta)$ 决定，因此加入 $\beta = 0.9$ 使最优学习率按 $1 - \beta = 0.1$ 的比例下调，同时收敛速度相当。

我们在 Fashion-MNIST 上验证这两种情形，比较 $\beta = 0$ 与 $\beta = 0.9$ 在 (1) 全批量 softmax 回归（$b = 60{,}000$，精确梯度，因非负像素强度而病态）和 (2) 小批量 $b = 32$ 的 `FashionCNN`（:numref:`subsec_fashioncnn`）。我们先在一个内存中的 `Batches` 加载器里把归一化后的 Fashion-MNIST 张量预取到加速器上：

```{.python .input #momentum-momentum-on-a-network-1}
%%tab pytorch
fashion = d2l.FashionMNIST()
X = fashion.train.data[:, None].to(d2l.try_gpu()) / 255  # NCHW
y = fashion.train.targets.to(d2l.try_gpu())

class Batches:
    """The examples X, y on the GPU, in a new random order on every pass."""
    def __init__(self, X, y, batch_size):
        self.X, self.y, self.batch_size = X, y, batch_size

    def train_dataloader(self):
        order = torch.randperm(len(self.y), device=self.y.device)
        return ((self.X[i], self.y[i])
                for i in order.view(-1, self.batch_size))
```

```{.python .input #momentum-momentum-on-a-network-1}
%%tab jax
fashion = d2l.FashionMNIST()
X = jnp.asarray(fashion.train[0][..., None], jnp.float32) / 255  # NHWC
y = jnp.asarray(fashion.train[1], jnp.int32)

class Batches:
    """The examples X, y on the device, in a new random order on every pass."""
    def __init__(self, X, y, batch_size):
        self.X, self.y, self.batch_size = X, y, batch_size
        self.key = d2l.get_key()  # Advanced on every pass

    def train_dataloader(self):
        self.key, key = jax.random.split(self.key)
        order = jax.random.permutation(key, len(self.y))
        return ((self.X[i], self.y[i])
                for i in order.reshape(-1, self.batch_size))
```

接下来我们定义零初始化的线性 `softmax_regression` 模型与带动量参数的 SGD 构造器 `make_sgd(beta)`：

```{.python .input #momentum-momentum-on-data-1}
%%tab pytorch
def softmax_regression():
    """A linear layer from the pixels to the logits, starting at zero."""
    net = nn.Sequential(nn.Flatten(), nn.Linear(28 * 28, 10))
    nn.init.zeros_(net[1].weight)
    nn.init.zeros_(net[1].bias)
    return net

make_sgd = lambda beta: lambda model, lr: torch.optim.SGD(
    model.parameters(), lr, momentum=beta)
new_seed = lambda: random.getrandbits(31)
```

```{.python .input #momentum-momentum-on-data-1}
%%tab jax
def softmax_regression(rngs):
    """A linear layer from the pixels to the logits, starting at zero."""
    return nnx.Sequential(lambda X: X.reshape(len(X), -1),
                          nnx.Linear(28 * 28, 10, rngs=rngs,
                                     kernel_init=nnx.initializers.zeros))

make_sgd = lambda beta: lambda lr: optax.sgd(lr, momentum=beta)
new_seed = d2l.get_seed
```

现在我们对两个模型在 $\beta \in \{0.0, 0.9\}$ 上扫描 `d2l.lr_sweep` 的 `grids`，记录每个配置的最优学习率、达到目标损失的步数与最终损失：

```{.python .input #momentum-momentum-on-a-network-2}
%%tab pytorch, jax
# Model, batch size, steps, target loss
setups = {'softmax regression': (softmax_regression, 60000, 1000, 0.5),
          'FashionCNN': (d2l.FashionCNN, 32, 3000, 0.3)}
grids = {('softmax regression', 0.0): [0.0625, 0.125, 0.25, 0.5, 1],
         ('softmax regression', 0.9): [0.1, 0.2, 0.4, 0.8],
         ('FashionCNN', 0.0): [0.05, 0.1, 0.2, 0.4],
         ('FashionCNN', 0.9): [0.005, 0.01, 0.02, 0.04]}
best = {}
for (name, beta), lrs in grids.items():
    make_model, b, num_steps, target = setups[name]
    curves, _ = d2l.lr_sweep(make_model, make_sgd(beta), Batches(X, y, b),
                             lrs, new_seed(), num_steps, verbose=False)
    best[name, beta] = min(lrs, key=lambda lr: d2l.final_loss(curves[lr]))
    c = curves[best[name, beta]]
    print(f'{name:<18}  beta={beta}  best lr {best[name, beta]:<5g}  steps to '
          f'{target}: {d2l.steps_to_reach(c, target)}  final loss '
          f'{d2l.final_loss(c):.3f}')
```

两条预言都定量成立：

* 在全批量 **softmax 回归**上，加入动量 $\beta = 0.9$ 把最优学习率从 $\eta = 0.125$ 提到 $\eta = 0.4$（$\eta_{\text{eff}} = 4.0$，有效步长大 $32$ 倍），把达到损失 $0.5$ 所需步数削减逾 $6$ 倍（$625 \to 100$ 步），并把最终损失从 $0.472$ 降到 $0.365$。
* 在小批量 **`FashionCNN`**（$b = 32$）上，运行受噪声限制：最优学习率从 $\beta = 0$ 时的 $\eta \approx 0.1$–$0.2$ 降到 $\beta = 0.9$ 时的 $\eta \approx 0.02$–$0.04$（约 $5$–$10$ 倍的缩小，使有效步长 $\eta_{\text{eff}}$ 落在其 $\beta = 0$ 值的两倍网格之内一步），两种配置都在 :numref:`sec_test_models` 的单种子波动内达到损失 $0.3$，最终损失为 $0.26$–$0.30$。

## Nesterov 动量

在欠阻尼运行（$\eta = 0.3, \beta = 0.8$）中，重球动量越过最小值，因为它在当前位置 $\mathbf{x}_t$ 而非速度即将把迭代带到的位置处求梯度。:citet:`Nesterov.1983` 提出在**前瞻点** $\mathbf{x}_t - \eta\beta\mathbf{v}_{t-1}$ 处求梯度（:numref:`fig_opt_nesterov_lookahead`）：

$$
\begin{aligned}
\mathbf{v}_t &= \beta\, \mathbf{v}_{t-1} + \nabla f(\mathbf{x}_t - \eta \beta\, \mathbf{v}_{t-1}), \\
\mathbf{x}_{t+1} &= \mathbf{x}_t - \eta\, \mathbf{v}_t.
\end{aligned}
$$
:eqlabel:`eq_nesterov`

![从同一迭代与速度出发的重球动量与 Nesterov 动量各一步。重球在 $\mathbf{x}_t$ 处求梯度并越过；Nesterov 在前瞻点 $\mathbf{x}_t - \eta\beta\mathbf{v}_{t-1}$ 处求梯度，立即施加恢复性修正。](../img/mdl-opt-nesterov-lookahead.svg)
:label:`fig_opt_nesterov_lookahead`

在前瞻点求梯度引入了预见性阻尼，抑制陡峭方向的振荡。其保证也比重球动量更宽。在常数 $\beta = (\sqrt{\kappa} - 1)/(\sqrt{\kappa} + 1)$ 下，Nesterov 动量在每个光滑强凸函数上达到 $\sqrt{\kappa}$ 速率，而不仅限于二次函数。在递增调度 $\beta_t = (t-1)/(t+2)$ 下，它在一般光滑凸目标上达到最优 $O(1/t^2)$ 收敛速率 :cite:`Nesterov.2018`（:numref:`subsec_mdl-momentum-acceleration`）。这里我们使用常数 $\beta$：

```{.python .input #momentum-nesterov-momentum-1}
%%tab pytorch, jax
def nesterov_2d(x1, x2, v1, v2, f_grad, eta, beta):
    g1, g2 = f_grad(x1 - eta * beta * v1,  # Gradient at the look-ahead
                    x2 - eta * beta * v2)  # point, not at (x1, x2)
    v1, v2 = beta * v1 + g1, beta * v2 + g2
    return x1 - eta * v1, x2 - eta * v2, v1, v2

d2l.show_trace_2d(f_valley, d2l.train_2d(nesterov_2d, valley_grad, eta=0.3,
                                         beta=0.8))
```

实践中，$\beta = 0.9$ 在大多数架构中是稳健默认值，学习率经有效步长 $\eta_{\text{eff}} = \eta/(1-\beta)$ 调优。然而动量仍对所有坐标施加单一标量步长。当各层梯度尺度相差数量级，如 Transformer 中，需要逐坐标自适应缩放（:numref:`sec_adam`）。

## 小结

重球动量沿指数衰减的速度 $\mathbf{v}_t = \beta\mathbf{v}_{t-1} + \mathbf{g}_t$ 更新参数，记忆视野 $1/(1-\beta)$，把持续梯度方向放大为有效步长 $\eta_{\text{eff}} = \eta/(1-\beta)$，把符号交替方向抑制为 $\eta/(1+\beta)$，并把稳定性上限抬到 $\eta\lambda < 2(1+\beta)$。在条件数 $\kappa$ 的二次碗上，在 $(\eta^\star, \beta^\star)$ 处对极端特征值实现临界阻尼，把迭代复杂度从 $O(\kappa)$ 降到 $O(\sqrt{\kappa})$。Nesterov 动量在前瞻点 $\mathbf{x}_t - \eta\beta\mathbf{v}_{t-1}$ 处求梯度，提供预见性阻尼以抑制欠阻尼振荡，并把加速推广到一般光滑凸函数。在小批量噪声下，动量在有效步长 $\eta_{\text{eff}} = \eta/(1-\beta)$ 相同时保持驻留噪声球，在曲率受限情形带来大幅加速，而在噪声受限情形要求 $\eta \propto 1 - \beta$。

## 习题

1. [code] **动量与学习率网格。** 在 `f_valley` 上对 $\beta \in \{0, 0.25, 0.5, 0.8\}$ 与 $\eta \in \{0.1, 0.3, 0.6, 1.0\}$ 运行 `momentum_2d`，最多 $1{,}000$ 步。列出达到 $\|\mathbf{x}_t\| \le 10^{-3}$（或发散）所需步数，并把每个 $\eta$ 下的经验最优与 $\beta^\star$ :eqref:`eq_momentum-optimal` 及 $\beta_{\text{c}}(\lambda) = (1 - \sqrt{\eta\lambda})^2$ 对比。
   :exlabel:`ex_momentum-momentum-learning-rate-together`

1. **速度的噪声信噪比。** 对 $\mathbf{g}_t = \mathbf{g} + \boldsymbol{\xi}_t$，每个坐标为独立同分布零均值、方差 $\sigma^2$ 的噪声，证明 :eqref:`eq_momentum` 的 $\mathbf{v}_t$ 具有驻留均值 $\mathbf{g}/(1-\beta)$ 与驻留方差 $\sigma^2/(1-\beta^2)$，速度的信噪比降低 $\sqrt{(1-\beta)/(1+\beta)}$。
   :exlabel:`ex_momentum-velocity-noise`

1. **Nesterov 动量的等价形式与稳定性。**
    1. 用归纳法证明库形式 $\mathbf{v}_t = \beta\mathbf{v}_{t-1} + \nabla f(\mathbf{y}_t)$，$\mathbf{y}_{t+1} = \mathbf{y}_t - \eta(\nabla f(\mathbf{y}_t) + \beta\mathbf{v}_t)$ 在 $\mathbf{y}_t = \mathbf{x}_t - \eta\beta\mathbf{v}_{t-1}$ 下产生与 :eqref:`eq_nesterov` 完全相同的速度。
       :exlabel:`ex_momentum-two-forms-nesterov-momentum`
    1. 由 :eqref:`eq_momentum-recurrence` 证明 $z^2 - (1 + \beta - \eta\lambda)z + \beta = 0$ 的两根对 $0 \le \beta < 1$ 严格位于单位圆内，当且仅当 $0 < \eta\lambda < 2(1+\beta)$。
       :exlabel:`ex_momentum-stability`

1. **指数平均形式的动量。** 把 :eqref:`eq_momentum` 与 Adam（:numref:`sec_adam`）中归一化的 EMA 形式 $\mathbf{m}_t = \beta\mathbf{m}_{t-1} + (1-\beta)\mathbf{g}_t$，$\mathbf{x}_{t+1} = \mathbf{x}_t - \alpha\mathbf{m}_t$ 对比。证明 $\mathbf{m}_t = (1-\beta)\mathbf{v}_t$，因此当 $\alpha = \eta/(1-\beta) = \eta_{\text{eff}}$ 时两条轨迹重合。
   :exlabel:`ex_momentum-averaged-form`

1. [code] **不同批量大小下的小批量噪声中的动量。** ●
    1. 在带噪声梯度 $g_t = \lambda x_t + \xi_t$ 的 $f(x) = \frac{\lambda}{2}x^2$ 上，对比步长 $\alpha$ 的普通 SGD 与 $\eta = (1-\beta)\alpha$、$\beta = 0.9$ 的动量在 $\alpha\lambda \in \{0.05, 0.2\}$ 时的驻留迭代方差。
    1. 在批量大小 $b \in \{32, 500, 6000\}$、$\beta \in \{0, 0.9\}$、匹配有效步长 $\eta/(1-\beta) = 0.2$ 下训练 `d2l.FashionCNN` $1{,}000$ 步，然后在 $b = 6000$ 时扫描 $\eta$，验证批量大小足够大、进入曲率受限情形后动量能加速训练。
   :exlabel:`ex_momentum-momentum-under-minibatch-noise`

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/1070)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/1071)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §9.4]{.kicker}

动量与 Nesterov 加速梯度<br>**速度递推 · 有效步长 · 记忆时标 · 临界阻尼与 √κ 加速 · Nesterov 前瞻**
:::
:::

::: {.slide title="为何无记忆的梯度下降在山谷上举步维艰"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **无记忆的 $O(\kappa)$ 瓶颈：** 在 $f(\mathbf{x}) = 0.1x_1^2 + 2x_2^2$（$\kappa = 20$）上，普通梯度下降需 $47$ 步才到 $1\%$ 误差（$10^{-6}$ 需 $139$ 步），因为它忽略了梯度的时间对齐：
  - **沿平坦谷底（$x_1$）：** 梯度**持续指向同一方向**。
  - **跨越陡壁（$x_2$）：** 每步梯度**符号交替**。
- **Polyak 的重球思想（1964）：** 累积指数衰减的速度求和，使谷底梯度相互增强、陡壁振荡相互抵消。
:::

::: {.col .fig .big}
@fig:ch09-opt-mom-persistent-vs-alt
:::
:::
:::

::: {.slide title="重球动量：速度递推"}
[更新方程]{.kicker}

::: {.cols .vc}
::: {.col}
- **速度更新（$\beta \in [0, 1)$，$\mathbf{v}_0 = \mathbf{0}$）：**
  $$\mathbf{v}_t = \beta\,\mathbf{v}_{t-1} + \mathbf{g}_t, \qquad \mathbf{x}_{t+1} = \mathbf{x}_t - \eta\,\mathbf{v}_t$$
- **展开的几何历史：**
  $$\mathbf{v}_t = \sum_{k=0}^{t-1} \beta^k \mathbf{g}_{t-k}$$
- **物理类比：** 重球带着惯性 $\beta$ 与黏性摩擦 $1 - \beta$ 滚下 $f(\mathbf{x})$，记忆窗口 $\tau = \frac{1}{1-\beta}$。
:::

::: {.col .fig}
@fig:ch09-opt-mom-velocity-unroll
:::
:::
:::

::: {.slide title="动量稳定发散的学习率（$\eta = 0.6$）"}
[山谷轨迹]{.kicker}

::: {.cols .vc}
::: {.col}
- 在 $\eta = 0.6 > 2/\lambda_2 = 0.5$ 时，普通梯度下降因 $x_2$ 每步乘以 $1 - 4(0.6) = -1.4$（$1.4^{20} \approx 837$）而在陡壁上剧烈发散。
- 在*完全相同*的 $\eta = 0.6$ 下加入**$\beta = 0.5$** 的重球动量，抑制横向壁振荡，并在 **$20$ 步**内把两个坐标带入原点 $1\%$ 以内。
- **表面悖论：** 累加过去梯度会增大谷底方向的步幅——它*同时*如何稳定陡壁？

@!momentum-the-momentum-method-1[out=1]
:::

::: {.col .fig}
@!momentum-the-momentum-method-1[out=2]
:::
:::
:::

::: {.slide title="持续放大与交替抵消"}
[有效步长]{.kicker}

::: {.cols .vc}
::: {.col}
- **持续谷底模式（$\mathbf{g}_{t-k} \approx \mathbf{g}$）：** 几何和 $\sum_{k \ge 0}\beta^k = \frac{1}{1-\beta}$ 给出有效步长 **$\eta_{\text{eff}} = \frac{\eta}{1-\beta}$**（$\eta=0.6, \beta=0.5$ 时为 $1.2$）。
- **交替陡壁模式（$\mathbf{g}_{t-k} \approx (-1)^k\mathbf{g}$）：** 交错和 $\sum_{k \ge 0}(-\beta)^k = \frac{1}{1+\beta}$ 把步长抑制为 **$\eta_{\text{alt}} = \frac{\eta}{1+\beta}$**（$0.4 < 0.5$，稳定）。
- **抬升的稳定性上限：** $\eta\lambda_{\max} < 2(1+\beta)$，比普通梯度下降解锁 $\frac{1+\beta}{1-\beta}$ 倍更大的谷底步长。
:::

::: {.col .fig .big}
@fig:ch09-opt-mom-dual-filter
:::
:::
:::

::: {.slide title="动量如何抬升稳定性上限"}
[稳定性与最大加速]{.kicker}

符号翻转模式 $x_t \propto (-1)^t$ 经历的步长被抑制为 $\frac{\eta}{1+\beta}$，因此稳定性阈值 $\frac{\eta}{1+\beta}\lambda < 2$ 按 $1 + \beta$ 的因子抬升：

| Optimizer | Sign-Flipping Step Size | Stability Ceiling for Curvature $\lambda$ | Ceiling on Valley ($\lambda_{\max} = 4$) | Maximum Stable Floor Step $\eta_{\text{eff}}$ |
| :--- | :---: | :---: | :---: | :---: |
| **Plain Gradient Descent ($\beta = 0$)** | $\eta$ | $\eta\lambda < 2$ | $\eta < 0.50$ | $0.50$ |
| **Heavy-Ball Momentum ($\beta$)** | $\frac{\eta}{1 + \beta}$ | **$\eta\lambda < 2(1 + \beta)$** | $\eta < 0.75$ (at $\beta = 0.5$) | **$\frac{2(1+\beta)}{(1-\beta)\lambda_{\max}} = 1.50$** (at $\beta = 0.5$) |

- At $\beta = 0.5$, momentum can take an effective step along the valley floor up to $\frac{1+\beta}{1-\beta} = 3\times$ larger than the maximum stable step of plain gradient descent.
:::

::: {.slide title="The Memory Timescale and Half-Life of β"}
[Exponential Horizon]{.kicker}

::: {.cols .vc}
::: {.col}
- Because the geometric weights $1, \beta, \beta^2, \ldots$ sum to $\frac{1}{1-\beta}$, the velocity averages gradients over a characteristic **memory window**:
  $$\tau = \frac{1}{1 - \beta} \text{ steps}$$
- **Half-life:** A gradient's weight $\beta^k$ drops to $0.5$ after $k_{1/2} = \frac{\ln 0.5}{\ln\beta} \approx 0.693\,\tau$ steps, and the first $\tau$ steps always capture $1 - \beta^{1/(1-\beta)} \approx 1 - e^{-1} \approx 63\text{--}75\%$ of the total weight.
- Shifting $\beta$ from $0.9 \to 0.99$ expands both $\tau$ and $\eta_{\text{eff}}$ **tenfold** ($10 \to 100$ steps).
:::

::: {.col .fig}
@!momentum-effective-sample-weight
:::
:::
:::

::: {.slide title="Momentum Under Minibatch Noise: Same Noise Floor"}
[Interaction with Stochastic Noise]{.kicker}

::: {.cols .vc}
::: {.col}
- **Integrated impulse of a single noise kick $\boldsymbol{\xi}_t$:** Persists in $\mathbf{v}_{t+k}$ with weight $\beta^k$, contributing total cumulative displacement:
  $$-\eta\,(1 + \beta + \beta^2 + \cdots)\,\boldsymbol{\xi}_t = -\frac{\eta}{1 - \beta}\,\boldsymbol{\xi}_t = -\eta_{\text{eff}}\,\boldsymbol{\xi}_t$$
- **No free noise-ball reduction at matched $\eta_{\text{eff}}$:** Momentum spreads each noise kick across $\tau = \frac{1}{1-\beta}$ steps, settling into the same stationary variance as plain SGD at step size $\eta_{\text{eff}}$.
- **Tuning rule:** When enabling $\beta = 0.9$ in a noise-limited run, scale $\eta$ down by $1 - \beta = 0.1$.
:::

::: {.col .fig}
@fig:ch09-opt-mom-noise-impulse
:::
:::
:::

::: {.slide title="Optimal Quadratic Acceleration: From O(κ) to O(√κ)"}
[Polyak's Acceleration Law]{.kicker}

::: {.cols .vc}
::: {.col}
- **Polyak's optimal tuning (1964):**
  $$\eta^\star = \frac{4}{\left(\sqrt{\lambda_{\max}} + \sqrt{\lambda_{\min}}\right)^2}, \qquad \beta^\star = \left(\frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1}\right)^2$$
- **From $O(\kappa)$ to $O(\sqrt{\kappa})$ steps:** Contraction improves from $\frac{\kappa-1}{\kappa+1} \approx 1 - \frac{2}{\kappa}$ (plain GD) to **$\sqrt{\beta^\star} = \frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1} \approx 1 - \frac{2}{\sqrt{\kappa}}$** ($37\times$ fewer steps at $\kappa = 1{,}400$).
- **Why $\sqrt{\beta}$?** For $\beta \ge \beta_{\text{c}}(\lambda) = (1-\sqrt{\eta\lambda})^2$, characteristic roots $z_1, z_2$ are complex conjugates with $z_1 z_2 = \beta \implies |z| = \sqrt{\beta}$.
:::

::: {.col .fig}
@fig:ch09-opt-mom-sqrt-kappa
:::
:::
:::

::: {.slide title="Second-Order Recurrence and the √β Complex-Root Law"}
[Why Contraction Equals √β]{.kicker}

Why do *all* intermediate eigenmodes contract at the exact same rate $\sqrt{\beta^\star}$ independent of their curvature $\lambda$?

- Along an eigenvector of curvature $\lambda$ ($g_t = \lambda x_t$), substituting $\eta v_{t-1} = x_{t-1} - x_t$ into $x_{t+1} = x_t - \eta(\beta v_{t-1} + \lambda x_t)$ yields a second-order linear recurrence:
  $$x_{t+1} - (1 + \beta - \eta\lambda)\,x_t + \beta\,x_{t-1} = 0$$
- **Characteristic polynomial:** Trying $x_t = z^t$ gives $z^2 - (1 + \beta - \eta\lambda)z + \beta = 0$, whose two roots satisfy Vieta's product formula **$z_1 z_2 = \beta$**.
- **The complex-conjugate regime:** Whenever the discriminant $\Delta = (1 + \beta - \eta\lambda)^2 - 4\beta \le 0$ (which holds for all $\beta \ge \beta_{\text{c}}(\lambda) = (1 - \sqrt{\eta\lambda})^2$), the roots $z_1, z_2 = z_1^*$ are complex conjugates with identical modulus:
  $$|z_1| = |z_2| = \sqrt{z_1 z_2} = \sqrt{\beta}$$
:::

::: {.slide title="Overdamped, Critically Damped, and Underdamped Modes"}
[Critical Damping Geometry]{.kicker}

::: {.cols .vc}
::: {.col}
- **Three damping regimes for a mode of curvature $\lambda$:**
  - **Overdamped ($\beta < \beta_{\text{c}}$):** Two distinct real roots; the larger root creeps slowly toward zero without oscillating.
  - **Critically damped ($\beta = \beta_{\text{c}} = (1 - \sqrt{\eta\lambda})^2$):** Roots collide at $z_1 = z_2 = \sqrt{\beta_{\text{c}}}$, giving the fastest possible contraction for that mode.
  - **Underdamped ($\beta > \beta_{\text{c}}$):** Complex roots oscillate and decay at envelope rate $\sqrt{\beta}$.
- **Polyak's optimal tuning $(\eta^\star, \beta^\star)$** equates the critical thresholds of $\lambda_{\min}$ and $\lambda_{\max}$: $(1 - \sqrt{\eta^\star\lambda_{\min}})^2 = (\sqrt{\eta^\star\lambda_{\max}} - 1)^2 = \beta^\star$.
:::

::: {.col .fig}
![](../img/mdl-opt-critical-damping.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="Quantitative Verification on the κ = 20 Valley"}
[40 Steps vs. 139 Steps]{.kicker}

::: {.cols .vc}
::: {.col}
- On our valley ($\lambda_1 = 0.2, \lambda_2 = 4.0, \kappa = 20$):
  - Optimal tuning gives $\eta^\star \approx 0.668$ and $\beta^\star \approx 0.403$.
  - The per-step contraction factor drops from $0.905$ (plain GD) to $\sqrt{\beta^\star} \approx 0.635$.
  - Steps to reach $10^{-6}$ relative error fall **$3.5\times$** from **$139$ steps to $40$ steps**.
:::

::: {.col .fig}
@!momentum-acceleration-and-damping-1
:::
:::
:::

::: {.slide title="Underdamped Ringing When β Exceeds Critical Damping"}
[Overshoot Hazard]{.kicker}

::: {.cols .vc}
::: {.col}
- What happens if we set $\beta = 0.8$ at $\eta = 0.3$—well above the critical damping thresholds of both coordinates ($\beta_{\text{c}}(\lambda_1) = 0.57, \beta_{\text{c}}(\lambda_2) = 0.01$)?
- Both coordinates lie deep in the underdamped complex-root regime with modulus $\sqrt{0.8} \approx 0.894$ (barely faster than plain GD's $0.905$).
- Because the velocity remembers $\tau = \frac{1}{1-0.8} = 5$ steps of downhill push, the iterate overshoots the origin and rings back and forth along both axes.
:::

::: {.col .fig}
@!momentum-acceleration-and-damping
:::
:::
:::

::: {.slide title="Two Regimes on Real Data: Curvature vs. Noise"}
[Empirical Test on Fashion-MNIST]{.kicker}

::: {.cols .vc}
::: {.col}
我们的理论预测，在 Fashion-MNIST 上比较 $\beta = 0$ 与 $\beta = 0.9$ 时会出现两种相反的结果：

- **1. Curvature-limited (full-batch softmax regression, $b = 60{,}000$):** Exact gradients, ill-conditioned pixel covariance. Adding $\beta = 0.9$ raises the optimal effective step $32\times$ ($\eta_{\text{eff}}: 0.125 \to 4.0$) and cuts steps to loss $0.5$ by **$6.25\times$** ($625 \to 100$ steps).
- **2. Noise-limited (`FashionCNN`, small batch $b = 32$):** Optimal $\eta$ drops by $\sim 10\times$ ($0.2 \to 0.02$) to preserve $\eta_{\text{eff}} = \frac{\eta}{1-\beta}$, finishing at comparable step counts and losses.
:::

::: {.col .fig}
@!momentum-momentum-on-a-network-2
:::
:::
:::

::: {.slide title="Nesterov Accelerated Gradient: Look-Ahead Correction"}
[Anticipatory Damping]{.kicker}

::: {.cols .vc}
::: {.col}
- Why did underdamped heavy-ball momentum overshoot? Because it evaluated $\nabla f(\mathbf{x}_t)$ at the current position rather than where the momentum step $-\eta\beta\mathbf{v}_{t-1}$ was about to carry it.
- **Nesterov momentum (1983)** evaluates the gradient at the **look-ahead point** $\tilde{\mathbf{x}}_t = \mathbf{x}_t - \eta\beta\,\mathbf{v}_{t-1}$:
  $$\mathbf{v}_t = \beta\,\mathbf{v}_{t-1} + \nabla f(\mathbf{x}_t - \eta\beta\,\mathbf{v}_{t-1})$$
- Look-ahead curvature evaluation brakes the velocity *before* the overshoot occurs and, with the schedule $\beta_t = (t-1)/(t+2)$, achieves the optimal $O(1/t^2)$ rate on general smooth convex functions.
:::

::: {.col .fig}
![](../img/mdl-opt-nesterov-lookahead.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="Nesterov Look-Ahead Suppresses Underdamped Ringing"}
[Heavy-Ball vs. Nesterov]{.kicker}

::: {.cols .vc}
::: {.col}
- Running Nesterov momentum at the exact same underdamped hyperparameters ($\eta = 0.3, \beta = 0.8$) on the valley demonstrates immediate anticipatory damping:
  - Steep wall oscillation along $x_2$ decays below $|x_2| < 10^{-4}$ within $20$ steps (versus $-0.25$ under heavy-ball).
  - Longitudinal overshoot along $x_1$ is reduced by nearly half.
- In practice, $\beta = 0.9$ (with heavy-ball or Nesterov look-ahead) is a standard default, tuned via $\eta_{\text{eff}} = \frac{\eta}{1-\beta}$.
:::

::: {.col .fig}
@!momentum-nesterov-momentum-1
:::
:::
:::

::: {.slide title="Concept Check: Effective Step, Timescales, and √κ"}
[Check Your Understanding]{.kicker}

算出每个动量场景下的定量答案：

1. **Adjusting $\eta$ when changing $\beta$:** A minibatch SGD run trains well at $\eta = 0.02$ with $\beta = 0.9$. If you increase momentum to $\beta = 0.98$, what learning rate $\eta$ preserves the effective step size $\eta_{\text{eff}}$ and stationary noise ball, and how does the memory window $\tau$ change?
2. **$\sqrt{\kappa}$ acceleration:** For a quadratic with condition number $\kappa = 10{,}000$, what is the optimal momentum $\beta^\star$, and by what factor does optimal momentum reduce the steps needed to shrink error by $10^{-2}$ compared to optimal plain gradient descent?
3. **Batch size transition:** Why did adding $\beta = 0.9$ cut the step count by $6\times$ on full-batch softmax regression ($b = 60{,}000$) but not on `FashionCNN` at $b = 32$?
:::

::: {.slide title="Concept Check: Effective Step, Timescales, and √κ (answers)"}
[Check Your Understanding]{.kicker}

::: {.d2l-note}
**Answers:**

1. At $\beta = 0.9$, $\eta_{\text{eff}} = \frac{0.02}{1 - 0.9} = 0.2$ and $\tau = 10$ steps. At $\beta = 0.98$ ($1 - \beta = 0.02$), keeping $\eta_{\text{eff}} = 0.2$ requires **$\eta = 0.2 \times 0.02 = 0.004$** ($5\times$ smaller), while the memory window expands **$5\times$ from $10 \to 50$ steps**.
2. Since $\sqrt{\kappa} = 100$, **$\beta^\star = (99/101)^2 \approx 0.9608$**, reducing the required step count by **$\frac{\kappa}{\sqrt{\kappa}} = \sqrt{\kappa} = 100\times$** ($\approx 230$ steps vs. $23{,}000$ steps).
3. At $b = 32$, training is **noise-limited** ($b \ll b_{\text{crit}}$), so $\eta_{\text{eff}}$ is capped by the noise ball; at full batch ($b = 60{,}000$), gradient noise is zero and training is **curvature-limited**, unlocking momentum's $32\times$ larger $\eta_{\text{eff}}$.
:::
:::

::: {.slide title="Summary: Heavy-Ball and Nesterov Momentum"}
[Key Takeaways]{.kicker}

| Concept / Rule | Mathematical Expression | Key Property | Practical Guideline |
| :--- | :--- | :--- | :--- |
| **Heavy-Ball Velocity** | $\mathbf{v}_t = \beta\mathbf{v}_{t-1} + \mathbf{g}_t,\; \mathbf{x}_{t+1} = \mathbf{x}_t - \eta\mathbf{v}_t$ | Unrolls to $\sum_{k=0}^{t-1} \beta^k \mathbf{g}_{t-k}$ | Default $\beta = 0.9$; adds 1 state buffer per parameter |
| **Effective Step & Window** | $\eta_{\text{eff}} = \frac{\eta}{1-\beta},\quad \tau = \frac{1}{1-\beta}$ | Damps alternating steps to $\frac{\eta}{1+\beta}$; ceiling $\eta\lambda < 2(1+\beta)$ | Scale $\eta \propto (1-\beta)$ when changing $\beta$ under noise |
| **Critical Damping & $\sqrt{\kappa}$** | $\beta_{\text{c}}(\lambda) = (1 - \sqrt{\eta\lambda})^2,\; \rho^\star = \frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1}$ | Complex roots for $\beta \ge \beta_{\text{c}}$ have modulus $|z| = \sqrt{\beta}$ | Cuts curvature-limited step complexity from $O(\kappa)$ to $O(\sqrt{\kappa})$ |
| **Nesterov Look-Ahead** | $\mathbf{v}_t = \beta\mathbf{v}_{t-1} + \nabla f(\mathbf{x}_t - \eta\beta\mathbf{v}_{t-1})$ | Evaluates curvature at predicted position $\tilde{\mathbf{x}}_t$ | Suppresses underdamped ringing; forms the base of Muon (§{sec_muon}) |
:::

