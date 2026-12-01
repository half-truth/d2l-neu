# Stochastic and Minibatch Gradient Descent
:label:`sec_sgd`

在 :numref:`sec_gd` 中，每次参数更新都使用了目标函数的精确梯度，这要求每一步都要在整个训练集上评估损失。在深度学习中，全批量梯度下降的计算代价高得难以承受：在 ImageNet 的 $1.28$ 百万张图片上以 $256$ 张图片的小批量训练 ResNet-50 共 $90$ 个 epoch，只需 $450{,}000$ 次更新 :cite:`Goyal.Dollar.Girshick.ea.2017`，而 $450{,}000$ 次全批量步骤则需要对数据集进行 $450{,}000$ 次完整遍历——计算量是前者的 $5{,}000$ 倍。

取而代之的是，**随机梯度下降**（SGD）从单个随机采样的样本或由 $b$ 个样本组成的小**批量**（:numref:`subsec_linear-regression-minibatch-sgd`）来估计梯度。这一估计是无偏的，其方差随 $1/b$ 减小，但采样噪声从根本上改变了优化的后期行为：在恒定学习率 $\eta$ 下，迭代序列不会收敛到一个点状最小值，而是会在一个稳定的**噪声球**内来回波动。

在本节中，我们将梯度噪声与不均匀曲率结合起来。利用 :numref:`sec_optimization-intro` 中的二维山谷，我们推导出恒定步长 SGD 在各曲率方向上的稳定方差，在真实回归数据集上检验由此得到的超额损失预测，考察无放回采样和硬件并行性如何影响小批量的选取，并由此引出学习率衰减（:numref:`sec_scheduler`）和动量（:numref:`sec_momentum`）。

```{.python .input #sgd-stochastic-gradient-descent}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #sgd-stochastic-gradient-descent}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 随机梯度下降

### 采样梯度与山谷

对于 $n$ 个训练样本上的经验风险 $f(\mathbf{x}) = \frac{1}{n} \sum_{i=1}^n f_i(\mathbf{x})$，精确梯度是每个样本梯度的平均：

$$\nabla f(\mathbf{x}) = \frac{1}{n} \sum_{i = 1}^n \nabla f_i(\mathbf{x}).$$

单样本 SGD 每一步均匀随机地抽取一个索引 $i \in \{1, \ldots, n\}$，并更新

$$\mathbf{x} \leftarrow \mathbf{x} - \eta \nabla f_i(\mathbf{x}).$$

由于 $\mathbb{E}_i[\nabla f_i(\mathbf{x})] = \nabla f(\mathbf{x})$，随机梯度可以分解为 $\nabla f_i(\mathbf{x}) = \nabla f(\mathbf{x}) + \boldsymbol{\xi}$，其中梯度噪声 $\boldsymbol{\xi}$ 的均值为零。

为了看清 $\boldsymbol{\xi}$ 如何与曲率相互作用，我们首先定义 `sgd_2d`，它向两个梯度坐标各添加独立的零均值、单位方差的高斯噪声：

```{.python .input #sgd-stochastic-gradient-updates-2}
%%tab pytorch, jax
def sgd_2d(x1, x2, s1, s2, f_grad, eta, rng):
    g1, g2 = f_grad(x1, x2)
    n1, n2 = rng.normal(size=2)  # Unit-variance gradient noise
    return x1 - eta * (g1 + n1), x2 - eta * (g2 + n2), 0, 0
```

然后我们在山谷 $f(\mathbf{x}) = 0.1 x_1^2 + 2 x_2^2$（:numref:`sec_optimization-intro`）上以 $\eta = 0.1$ 从点 $(-5, -2)$ 出发运行 `sgd_2d` 共 $300$ 步：

```{.python .input #sgd-stochastic-gradient-updates-3}
%%tab pytorch, jax
rng = np.random.default_rng()
trace = d2l.train_2d(sgd_2d, d2l.valley_grad, steps=300, eta=0.1, rng=rng)
d2l.show_trace_2d(d2l.f_valley, trace)
```

在前 $\sim 100$ 步中，确定性梯度占主导，迭代点向原点逼近。一旦接近原点，$\|\nabla f(\mathbf{x})\|$ 变得很小，而噪声幅度保持不变，于是迭代点被困在一个沿平坦轴 $x_1$ 拉伸的狭长云团中。

### 噪声球

我们可以解析地求出这个云团的尺寸。在曲率为 $\lambda > 0$ 的特征方向上，加上独立零均值、方差为 $\sigma^2$ 的梯度噪声 $\xi_t$，单步 SGD 的演化满足

$$x_{t+1} = x_t - \eta\, (\lambda x_t + \xi_t) = (1 - \eta\lambda)\, x_t - \eta\, \xi_t.$$

对等式两边平方并取期望（利用 $\mathbb{E}[x_t \xi_t] = 0$），得到二阶矩递推式

$$\mathbb{E}\big[x_{t+1}^2\big] = (1 - \eta\lambda)^2\, \mathbb{E}\big[x_t^2\big] + \eta^2 \sigma^2.$$

对于任何稳定步长 $0 < \eta < 2/\lambda$，均值 $\mathbb{E}[x_t]$ 衰减到零，二阶矩收敛到这样一个稳定方差：确定性收缩恰与噪声注入相平衡，即 $\mathbb{E}[x_\infty^2] = (1 - \eta\lambda)^2 \mathbb{E}[x_\infty^2] + \eta^2 \sigma^2$：

$$\mathbb{E}\big[x_\infty^2\big] = \frac{\eta\, \sigma^2}{\lambda\, (2 - \eta\lambda)} \approx \frac{\eta\, \sigma^2}{2\lambda} \quad \textrm{for } \eta\lambda \ll 1.$$
:eqlabel:`eq_sgd-noise-ball`

等式 :eqref:`eq_sgd-noise-ball` 描述了**噪声球**（:numref:`subsec_mdl-stochastic-gradients` 推导了完整的有限时间轨迹）：

1. **稳定性上界保持不变：** 随着 $\eta \to 2/\lambda$，分母 $(2 - \eta\lambda) \to 0$，方差发散。
2. **与王曲率成反比：** 稳定方差与曲率 $\lambda$ 成反比。在山谷上取 $\eta = 0.1$、$\sigma^2 = 1$，平坦坐标 $x_1$ 方向的稳定方差为 $0.1 / (0.2 \times 1.98) \approx 0.2525$（$\text{std} \approx 0.50$），陡峭坐标 $x_2$ 方向为 $0.1 / (4 \times 1.6) \approx 0.0156$（$\text{std} \approx 0.125$）。平坦方向要受两次苦：瞬态阶段收敛缓慢，而稳态下波动剧烈。
3. **与步长线性缩放：** 对于 $\eta\lambda \ll 1$，学习率 $\eta$ 每减半一次，各方向的稳定方差就减半，这可以通过模拟 $10{,}000$ 条独立轨迹得到验证：

```{.python .input #sgd-the-noise-ball}
%%tab pytorch, jax
def noise_ball(eta, lam, num_runs=10000, num_steps=2000):
    """Variance of SGD iterates on sum(lam * x**2 / 2) with unit noise."""
    rng = np.random.default_rng()
    x = np.zeros((num_runs, len(lam)))
    for _ in range(num_steps):
        x = x - eta * (lam * x + rng.normal(size=x.shape))
    return x.var(axis=0)

lam = np.array(d2l.VALLEY_CURVATURES)  # Curvatures of the valley
for eta in (0.1, 0.05):
    print(f'eta={eta}: measured {noise_ball(eta, lam).round(4)}, '
          f'predicted {(eta / (lam * (2 - eta * lam))).round(4)}')
```

### 学习率递减

恒定步长的 SGD 面临一个根本性的权衡：较小的学习率 $\eta$ 能按 $\propto \eta$ 的比例缩小噪声球，但由于每步收缩率 $\eta\lambda$ 变小，也拖慢了初始收敛。要消除噪声下界，就必须随时间使学习率 $\eta_t$ 递减。:citet:`Robbins.Monro.1951` 证明，对于梯度方差有界的平滑强凸目标函数，只要步长满足

$$\sum_{t=1}^{\infty} \eta_t = \infty \qquad \textrm{and} \qquad \sum_{t=1}^{\infty} \eta_t^2 < \infty.$$
:eqlabel:`eq_sgd-robbins-monro`

第一个条件保证累计步长预算为无穷大，使迭代点能从任意初始点到达最优解；第二个条件保证累计注入的噪声方差 $\propto \sum_t \eta_t^2$ 保持有限。形如 $\eta_t = c / (t + t_0)$（其中 $c > 1/(2\lambda_{\min})$）的多项式调度满足这两个条件，并将期望平方误差以 $\mathbb{E}[\|\mathbf{x}_t - \mathbf{x}^\star\|^2] = O(1/t)$ 的速率降低（:numref:`subsec_mdl-step-size-decay`；练习 :exref:`ex_sgd-one-over-t`）。在固定的 $T$ 步训练预算下，实际的深度学习用余弦、线性或 warmup–稳定–衰减调度取代了渐近的 $1/t$ 调度（:numref:`sec_scheduler`）。

## 小批量

### 梯度方差与批量大小
:label:`subsec_sgd-variance`

小批量 SGD 不是取单个样本，而是对 $b$ 个样本构成的随机子集 $\mathcal{B}_t$ 上的梯度取平均：

$$\mathbf{g}_t = \frac{1}{b} \sum_{i \in \mathcal{B}_t} \nabla f_i(\mathbf{x}_t).$$

设 $\boldsymbol{\Sigma}(\mathbf{x}) = \mathbb{E}_i\big[(\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x}))(\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x}))^\top\big]$ 表示每个样本的梯度协方差矩阵，其迹 $\operatorname{tr}\boldsymbol{\Sigma} = \mathbb{E}_i\|\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x})\|^2$ 是每个样本的总梯度方差。对于有放回独立抽取的 $b$ 个样本，取平均使协方差除以 $b$：

$$\mathbb{E} \big\|\mathbf{g}_t - \nabla f(\mathbf{x}_t)\big\|^2 = \frac{\operatorname{tr} \boldsymbol{\Sigma}}{b}.$$
:eqlabel:`eq_sgd-variance`

将 $\sigma^2 \leftarrow \sigma^2 / b$ 代入 :eqref:`eq_sgd-noise-ball`，得到曲率 $\lambda$ 方向上的小批量稳定方差：

$$\mathbb{E}\big[x_\infty^2\big] = \frac{\eta\, \sigma^2}{b\,\lambda\, (2 - \eta\lambda)} \approx \frac{\eta}{b} \cdot \frac{\sigma^2}{2\lambda} \quad \textrm{for } \eta\lambda \ll 1.$$

在小步长区间 $\eta\lambda \ll 1$ 内，学习率与批量大小仅通过其比值 **$\eta / b$** 共同决定稳定的噪声球：批量大小 $b$ 加倍对噪声下界的影响，与学习率 $\eta$ 减半完全相同。

### 数据上的超额损失
:label:`subsec_sgd-where-stops`

噪声球内部的波动使训练损失比其最小值 $f(\mathbf{x}^\star)$ 高多少？在 Hessian $\mathbf{H}$ 的第 $k$ 个特征方向（特征值 $\lambda_k$、每个样本的梯度方差 $\sigma_k^2$）上，方差为 $v_k \approx \frac{\eta \sigma_k^2}{2 \lambda_k b}$ 的稳定位移对期望二次损失贡献了 $\frac{1}{2}\lambda_k v_k$：

$$\frac{1}{2} \lambda_k \left(\frac{\eta\, \sigma_k^2}{2 \lambda_k b}\right) = \frac{\eta\, \sigma_k^2}{4b}.$$

注意曲率 $\lambda_k$ 被抵消了：平坦方向虽然波动半径更宽（$\propto 1/\lambda_k$），但沿平坦方向单位位移对损失的抬升更小（$\propto \lambda_k$）。对所有 $d$ 个正交特征方向求和（$\sum_{k=1}^d \sigma_k^2 = \operatorname{tr}\boldsymbol{\Sigma}$），得到稳定的**超额损失**：

$$\mathbb{E}\big[f(\mathbf{x}_\infty)\big] - f(\mathbf{x}^\star) \approx \frac{\eta \operatorname{tr} \boldsymbol{\Sigma}(\mathbf{x}^\star)}{4b}.$$
:eqlabel:`eq_sgd-excess-loss`

我们在 NASA 翼型自噪声回归数据集（$n = 1{,}500$ 条风洞测量数据，含 $5$ 个标准化特征和 $1$ 个标准化声压目标值）上检验 :eqref:`eq_sgd-excess-loss`：

```{.python .input #minibatch-sgd-reading-the-dataset}
%%tab pytorch
#@save
d2l.DATA_HUB['airfoil'] = (d2l.DATA_URL + 'airfoil_self_noise.dat',
                           '76e5be1548fd8222e5074cf0faae75edff8cf93f')

#@save
def get_airfoil(batch_size=10, n=1500):
    """Load the standardized airfoil self-noise data as minibatches."""
    data = np.genfromtxt(d2l.download('airfoil'),
                         dtype=np.float32, delimiter='\t')
    data = torch.from_numpy((data - data.mean(axis=0)) / data.std(axis=0))
    dataset = torch.utils.data.TensorDataset(
        *(t.to(d2l.try_gpu()) for t in (data[:n, :-1], data[:n, -1])))
    sampler = torch.utils.data.BatchSampler(  # Whole minibatches of indices
        torch.utils.data.RandomSampler(dataset), batch_size, drop_last=False)
    data_iter = torch.utils.data.DataLoader(dataset, sampler=sampler,
                                            batch_size=None)
    return data_iter, data.shape[1]-1
```

```{.python .input #minibatch-sgd-reading-the-dataset}
%%tab jax
#@save
d2l.DATA_HUB['airfoil'] = (d2l.DATA_URL + 'airfoil_self_noise.dat',
                           '76e5be1548fd8222e5074cf0faae75edff8cf93f')

#@save
def get_airfoil(batch_size=10, n=1500):
    """Load the standardized airfoil self-noise data as minibatches."""
    data = np.genfromtxt(d2l.download('airfoil'),
                         dtype=np.float32, delimiter='\t')
    data = (data - data.mean(axis=0)) / data.std(axis=0)
    data_iter = d2l.load_array(
        (jnp.array(data[:n, :-1]), jnp.array(data[:n, -1])),
        batch_size, is_train=True)
    return data_iter, data.shape[1]-1
```

对于平方损失的线性回归（把偏置表示为常量特征上的第 $6$ 个权重），我们计算精确 Hessian $\mathbf{H} = \frac{1}{n}\mathbf{X}^\top\mathbf{X}$、闭式解最小值点 $\mathbf{w}^\star$、最大曲率 $L = \lambda_{\max}(\mathbf{H}) \approx 2.10$，以及每个样本的梯度方差 $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{w}^\star) \approx 3.24$：

```{.python .input #sgd-where-the-model-stops-1}
%%tab pytorch, jax
data_iter, num_features = get_airfoil(batch_size=1500)
X, y = map(d2l.numpy, next(iter(data_iter)))  # All 1,500 examples
X = np.hstack([X, np.ones((len(X), 1), np.float32)])  # Bias as a 6th weight
H = X.T @ X / len(X)  # Hessian of the loss
w_star = np.linalg.lstsq(X, y)[0]  # The minimizer, in closed form
G = X * (X @ w_star - y)[:, None]  # Per-example gradients at w_star
tr_Sigma = (G ** 2).sum(axis=1).mean()
print(f'L = {np.linalg.eigvalsh(H).max():.2f}, tr Sigma = {tr_Sigma:.2f}')
```

为了把实测超额损失与这一预测对照，`sgd_runs` 模拟了 `num_runs=400` 条向量化的小批量 SGD 轨迹（有放回采样），而 `excess_loss` 评估 $\frac{1}{2}(\mathbf{w} - \mathbf{w}^\star)^\top \mathbf{H} (\mathbf{w} - \mathbf{w}^\star)$：

```{.python .input #sgd-where-the-model-stops-2}
%%tab pytorch, jax
def sgd_runs(X, y, w, eta, b, num_steps, rng, num_runs=400):
    """Run minibatch SGD on the squared loss num_runs times from w, drawing
    examples with replacement; return every iterate, (steps, runs, d)."""
    W, trace = np.tile(w, (num_runs, 1)), []
    for idx in rng.integers(0, len(X), (num_steps, num_runs, b)):
        r = np.einsum('rbd,rd->rb', X[idx], W) - y[idx]  # Residuals
        W = W - eta / b * np.einsum('rbd,rb->rd', X[idx], r)
        trace.append(W)
    return np.array(trace)

def excess_loss(W, w_star, H):
    """f(w) - f(w_star) of the quadratic loss, for every w in the last axis."""
    D = W - w_star
    return 0.5 * np.einsum('...d,de,...e->...', D, H, D)
```

从 $\mathbf{w}^\star$ 出发、批量大小 $b = 10$，我们在 $\eta \in \{0.05, 0.025\}$ 下对第三个 epoch（$150$ 步）上的 `excess_loss` 取平均，并与 $\eta\operatorname{tr}\boldsymbol{\Sigma}/(4b)$ 对比：

```{.python .input #sgd-where-the-model-stops-3}
%%tab pytorch, jax
rng = np.random.default_rng()
for eta in (0.05, 0.025):  # b = 10, three epochs of 150 steps from w_star
    trace = sgd_runs(X, y, w_star, eta, 10, 450, rng)
    measured = excess_loss(trace[-150:], w_star, H).mean()  # The last epoch
    print(f'eta={eta}: excess loss {measured:.4f}, '
          f'predicted {eta * tr_Sigma / (4 * 10):.4f}')
```

在 $b = 10$ 下，实测超额损失（$\eta = 0.05$ 时约 $0.004$，$\eta = 0.025$ 时约 $0.002$）与预测 $\eta\operatorname{tr}\boldsymbol{\Sigma}/(4b)$ 高度吻合。请注意在**插值区间**（模型容量足以精确拟合每个训练样本，使对所有 $i$ 都有 $\nabla f_i(\mathbf{x}^\star) = \mathbf{0}$）中会发生什么：在该极限下，$\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star) = 0$，噪声球随迭代点逼近 $\mathbf{x}^\star$ 而消失，恒定步长的 SGD 呈几何收敛到精确最小值点。训练了很多 epoch 的过参数化分类器会接近这一插值区间，而只在大规模语料上单遍训练的大型语言模型则仍处于 $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star) > 0$ 的噪声受限区间。

### 无放回采样

在实际中，数据加载器并不是独立有放回地采样小批量；它们在每个 epoch 开始时随机打乱数据集，再划分成大小为 $b$ 的互不相交的小批量。从大小为 $n$ 的有限总体中无放回抽取 $b$ 个互不相同的样本，会在每样本的梯度误差之间引入负相关（因为 $\sum_{i=1}^n (\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x})) = \mathbf{0}$），从而将小批量梯度方差 :eqref:`eq_sgd-variance` 乘以有限总体修正因子（练习 :exref:`ex_sgd-finite-population`）：

$$\mathbb{E} \big\|\mathbf{g}_t - \nabla f(\mathbf{x}_t)\big\|^2 = \frac{\operatorname{tr} \boldsymbol{\Sigma}}{b} \cdot \frac{n - b}{n - 1}.$$
:eqlabel:`eq_sgd-finite-population`

当 $b \ll n$（$1{,}500$ 中取 $10$）时，该因子接近 $1$（$0.994$）；而当 $b = n$ 时，正如全批量梯度下降所要求的，方差降为零。在整个 epoch 内，随机重洗牌还迫使一个 epoch 的 $n/b$ 步上的小批量梯度误差在一阶意义上相互抵消，从而在小学习率下产生比有放回采样更小的稳定误差 :cite:`Mishchenko.Khaled.Richtarik.2020`。

### 批量大小与硬件吞吐量

当 $\eta\lambda \ll 1$ 且 $\eta / b$ 保持不变时，在批量大小 $b$、学习率 $\eta$ 下的一步使期望误差按 $(1 - \eta\lambda)$ 收缩，并落入了与 $b$ 个学习率为 $\eta / b$ 的单样本步骤相同的噪声球，因为 $(1 - \eta\lambda / b)^b \approx 1 - \eta\lambda$。仅按每样本梯度评估次数计数，在这一线性区间内增大 $b$ 既不会加快也不会减慢学习。

使小批量不可或缺的，是**硬件摊销**。每次参数更新都产生与 $b$ 无关的固定 Python 调度开销和内核启动开销，而向量处理器（CPU 和 GPU）能并行评估 $b$ 个样本，且只从内存中读取一次模型权重（:numref:`chap_performance`）。为同时度量翼型数据集上每 epoch 的墙上时钟时间和损失随已处理样本数的变化，`train_sgd` 从 $\mathbf{w} = \mathbf{0}$ 出发对线性回归运行小批量 SGD，并在每次更新后返回全数据集损失以及每 epoch 的秒数：

```{.python .input #sgd-the-training-function}
%%tab pytorch
def train_sgd(lr, batch_size, num_epochs=2):
    """Minibatch SGD on linear regression from w = 0; return the loss after
    every update and the seconds per epoch."""
    data_iter, num_features = get_airfoil(batch_size)
    X, y = (torch.cat(t) for t in zip(*data_iter))  # The whole dataset
    w = torch.zeros(num_features + 1, device=X.device, requires_grad=True)
    loss = lambda X, y: ((X @ w[:-1] + w[-1] - y) ** 2).mean() / 2
    loss(X, y).backward()  # Warm-up; the first update clears the gradient
    ws = []

    def epoch():
        for X_b, y_b in data_iter:
            w.grad = None
            loss(X_b, y_b).backward()
            with torch.no_grad():
                w.sub_(lr * w.grad)
            ws.append(w.detach().clone())

    seconds = d2l.Benchmark(epoch, warmup=0, repeats=num_epochs).time
    W = torch.stack(ws)  # The weights after every update, (updates, 6)
    losses = ((X @ W[:, :-1].T + W[:, -1] - y[:, None]) ** 2).mean(0) / 2
    return losses, seconds
```

```{.python .input #sgd-the-training-function}
%%tab jax
@jax.jit
def sgd_step(w, X, y, lr):
    """One minibatch SGD step on the squared loss of linear regression."""
    loss = lambda w: jnp.mean((X @ w[:-1] + w[-1] - y) ** 2) / 2
    return w - lr * jax.grad(loss)(w)

def train_sgd(lr, batch_size, num_epochs=2):
    """Minibatch SGD on linear regression from w = 0; return the loss after
    every update and the seconds per epoch."""
    data_iter, num_features = get_airfoil(batch_size)
    X, y = (jnp.concatenate(t) for t in zip(*data_iter))  # The whole dataset
    ws = [jnp.zeros(num_features + 1)]
    sgd_step(ws[0], X[:batch_size], y[:batch_size], lr)  # Compile first

    def epoch():
        for X_b, y_b in data_iter:
            ws.append(sgd_step(ws[-1], X_b, y_b, lr))
        return ws[-1]  # Benchmark waits for it

    seconds = d2l.Benchmark(epoch, warmup=0, repeats=num_epochs).time
    W = jnp.stack(ws[1:])  # The weights after every update, (updates, 6)
    losses = ((X @ W[:, :-1].T + W[:, -1] - y[:, None]) ** 2).mean(0) / 2
    return losses, seconds
```

我们现在在固定比值 $\eta / b = 0.005$ 下对 $b \in \{1, 10, 100\}$ 执行 `train_sgd`，并与全批量梯度下降（$b = 1{,}500$、$\eta = 0.9 < 2/L \approx 0.95$）对照：

```{.python .input #minibatch-sgd-implementation-from-scratch-3}
%%tab pytorch, jax
runs = {}
for b, lr, num_epochs in ((1500, 0.9, 10), (1, 0.005, 2), (10, 0.05, 2),
                          (100, 0.5, 2)):  # lr / b = 0.005 for SGD
    runs[b], seconds = train_sgd(lr, b, num_epochs)
    updates = 1500 // b
    print(f'b={b:4d}: {updates:4d} updates/epoch, {seconds:.3f} s/epoch '
          f'({1000 * seconds / updates:.1f} ms/update), '
          f'last-epoch loss {float(runs[b][-updates:].mean()):.3f}')
```

把训练损失对已处理样本总数（$b \times \text{updates}$）作图，可以叠加四种批量大小各自的样本效率：

```{.python .input #minibatch-sgd-implementation-from-scratch-7}
%%tab pytorch, jax
d2l.plot([b * np.arange(1, len(losses) + 1) for b, losses in runs.items()],
         [d2l.numpy(losses) for losses in runs.values()],
         'examples processed', 'loss', legend=[f'b = {b}' for b in runs],
         xscale='log')
```

在 $b = 100$ 个样本上的一次更新与在 $b = 1$ 个样本上的一次更新耗时几乎相同，使得 $b = 100$ 的 epoch 快了近 $50\text{--}100\times$，同时每处理一个样本都跟踪着完全相同的损失曲线。还请注意线性缩放 $\eta \propto b$ 在何处失效：保持 $\eta / b = 0.005$ 会把 $b = 100$ 时的学习率推到 $\eta = 0.5$，此时 $\eta L = 0.5 \times 2.10 = 1.05$ 已不再与 $2$ 相比为小数（这会膨胀 :eqref:`eq_sgd-noise-ball` 中的分母 $(2 - \eta\lambda)^{-1}$），而任何超过 $b \approx 190$ 的批量大小都会违反稳定性上界 $\eta < 2/L \approx 0.95$。我们在 :numref:`sec_batch_size` 中系统分析这一临界批量大小的转变。

## 小结

小批量 SGD 从 $b$ 个样本估计梯度，把采样方差降到 $\operatorname{tr}(\boldsymbol{\Sigma})/b$（无放回采样时再乘以 $(n-b)/(n-1)$），同时把每步的调度开销和内存带宽成本摊销到整个小批量上。在恒定学习率 $\eta$ 下，迭代点收敛到一个稳定的**噪声球**，其在曲率 $\lambda$ 方向上的坐标方差为 $\frac{\eta\sigma^2}{b\lambda(2 - \eta\lambda)} \approx \frac{\eta\sigma^2}{2\lambda b}$，在沿最平坦方向上最宽。把所有模式上的二次损失贡献求和后 $\lambda$ 被抵消，剩下的期望稳定**超额损失**为 $\mathbb{E}[f(\mathbf{x}_\infty)] - f(\mathbf{x}^\star) \approx \frac{\eta\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)}{4b}$，只有当模型在最优解处插值了每个训练样本时才消失。只要 $\eta L \ll 1$，每样本的瞬态进展和稳定的噪声下界都只通过比值 $\eta/b$ 依赖于 $\eta$ 和 $b$；但当以 $\eta \propto b$ 增大 $b$ 接近确定性曲率上界 $\eta < 2/L$ 时，这一关系不再成立。

## Exercises

1. **噪声即随机数据集。** 证明在 $f(\mathbf{x}) = 0.1 x_1^2 + 2x_2^2$ 上、带单位方差高斯梯度噪声的 `sgd_2d`，等价于在 $f(\mathbf{x}, \mathbf{w}) = 0.1 (x_1 - w_1)^2 + 2 (x_2 - w_2)^2$ 上、带 $\mathbf{w} \sim \mathcal{N}(\mathbf{0}, \mathbf{C})$ 的单样本 SGD，并求出协方差 $\mathbf{C}$。
   :exlabel:`ex_sgd-noise-dataset`

1. [code] **The constant of a $1/t$ schedule.** ● For a 1D quadratic of curvature $\lambda$ under gradient noise of variance $\sigma^2$ and learning rate $\eta_t = c / (t + t_0)$:
   :exlabel:`ex_sgd-one-over-t`
    1. 写出 $e_t = \mathbb{E}[x_t^2]$ 的精确递推式，并代入渐近假设 $e_t \approx A/t$，证明只要 $c > 1/(2\lambda)$，就有 $A = c^2 \sigma^2 / (2 c \lambda - 1)$。哪个 $c$ 使 $A$ 最小？
    1. 在 $\lambda = 0.2, \sigma = 1$、$e_0 = 25$、$t_0 = 20$ 且 $c \in \{1, 2.5, 5, 10\}$ 下，对 $e_t$ 的确定性递推迭代到 $t = 10^6$，在双对数坐标上绘制 $t\,e_t$ 对 $t$ 的曲线，并解释为什么没有一个 $c$ 能同时对 $\lambda_1 = 0.2$ 和 $\lambda_2 = 4$ 都最优。

1. [code] **The finite-population factor and reshuffling.**
    1. 设 $\mathbf{e}_i = \nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x})$。利用 $\sum_{i=1}^n \mathbf{e}_i = \mathbf{0}$，证明 $\mathbb{E}_{i \neq j}[\mathbf{e}_i^\top \mathbf{e}_j] = -\operatorname{tr}\boldsymbol{\Sigma}/(n - 1)$，并推导 :eqref:`eq_sgd-finite-population`。在翼型数据集的每样本梯度 `G` 上，对有放回与无放回抽取的 $b \in \{10, 100, 500, 1000\}$ 用经验方法验证该公式。
       :exlabel:`ex_sgd-finite-population`
    1. 从练习 :exref:`ex_sgd-noise-dataset` 的分布中抽取 $n = 100$ 个向量 $\mathbf{w}_i$，并在 $\eta \in \{0.1, 0.01\}$ 下比较 20 个 epoch 的 SGD 轨迹：有放回采样 vs. 每 epoch 重洗牌。
       :exlabel:`ex_sgd-reshuffling`

1. [code] **Gradient variance during training.** ●
   :exlabel:`ex_sgd-variance-training`
    1. 在翼型线性模型上，比较 $\mathbf{w} = \mathbf{0}$ 与 $\mathbf{w} = \mathbf{w}^\star$ 处的 $\operatorname{tr}\boldsymbol{\Sigma}$。
    1. 在翼型数据上训练一个两层 ReLU MLP（$64$ 个隐藏单元）共 $10$ 个 epoch（$b = 10, \eta = 0.05$），并比较训练前与训练后 $\operatorname{tr}\boldsymbol{\Sigma}$（按 `W1`、`b1`、`W2`、`b2` 细分）。

1. [code] **批量大小与学习率的缩放。** ● 在翼型线性回归模型上固定 $b = 10$、$\eta = 0.05$，并测试 $b \in \{1, 10, 100, 1500\}$ 在线性缩放（$\eta \propto b$）和平方根缩放（$\eta \propto \sqrt{b}$）两种方案下的表现。用 $L = 2.10$ 解释哪些配置会发散，并用 :eqref:`eq_sgd-noise-ball` 计算 `H` 全部 $6$ 个特征方向上的精确稳定超额损失，以解释为什么 $b = 100, \eta = 0.5$ 的下界比 $b = 10, \eta = 0.05$ 略高。
   :exlabel:`ex_sgd-batch-lr`

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/497)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/1067)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §9.2]{.kicker}

随机与 Minibatch 梯度下降<br>**采样梯度 · 稳定噪声球 · Robbins–Monro 衰减 · 小批量方差 · 超额损失 · 硬件吞吐量**
:::
:::

::: {.slide title="为什么全批量梯度下降代价高昂"}
[Motivation]{.kicker}

::: {.cols .vc}
::: {.col}
- **全批量代价爆炸：** 对 ImageNet（$n = 1.28\text{M}$）上的 $\nabla f(\mathbf{x}) = \frac{1}{n}\sum_{i=1}^n \nabla f_i(\mathbf{x})$ 做 $450{,}000$ 次更新，需要 $450{,}000$ 次完整遍历数据集（比 $b = 256$ 下 $90$ 个 epoch 的计算量大 $5{,}000\times$）。
- **小批量高效（$b = 256$）：** 每步以 $1/5{,}000$ 的代价估计出下坡方向。
- **根本的权衡：** 采样 $b \ll n$ 个样本会注入**梯度噪声**，把恒定速率的迭代点困在稳定的噪声球中。
:::

::: {.col .fig .big}
@fig:ch09-opt-sgd-cost-vs-noise
:::
:::
:::

::: {.slide title="无偏采样梯度与噪声分解"}
[Stochastic Gradients]{.kicker}

::: {.cols .vc}
::: {.col}
- **无偏估计：** 抽取 $i \sim \text{Uniform}\{1, \ldots, n\}$ 满足 $\mathbb{E}_i[\nabla f_i(\mathbf{x})] = \nabla f(\mathbf{x})$。
- **信号加噪声分解：**
  $$\nabla f_i(\mathbf{x}_t) = \nabla f(\mathbf{x}_t) + \boldsymbol{\xi}_t, \qquad \mathbb{E}[\boldsymbol{\xi}_t \mid \mathbf{x}_t] = \mathbf{0}$$
- **在 $\mathbf{x}^\star$ 处噪声不消失：** 即使 $\nabla f(\mathbf{x}^\star) = \mathbf{0}$，只要样本之间不一致，单个梯度 $\nabla f_i(\mathbf{x}^\star) \neq \mathbf{0}$，会不断把恒定速率的迭代点踢离 $\mathbf{x}^\star$。
:::

::: {.col .fig}
@fig:ch09-opt-sgd-signal-plus-noise
:::
:::
:::

::: {.slide title="山谷上的 SGD：瞬态下降进入噪声云"}
[Valley Simulation]{.kicker}

::: {.cols .vc}
::: {.col}
- 向山谷 $f(\mathbf{x}) = 0.1x_1^2 + 2x_2^2$（$\lambda_1 = 0.2, \lambda_2 = 4.0$）的梯度中加入独立单位方差高斯噪声 $\xi_1, \xi_2 \sim \mathcal{N}(0, 1)$，在 $\eta = 0.1$ 下运行 $300$ 步，揭示出两个阶段：
  1. **瞬态阶段（第 1–100 步）：** 确定性梯度 $\|\nabla f(\mathbf{x})\|$ 压过 $\boldsymbol{\xi}$，把迭代点从 $(-5, -2)$ 拉向 $(0, 0)$。
  2. **稳定阶段（第 100 步之后）：** 接近原点时，$\|\nabla f(\mathbf{x})\|$ 缩小到噪声水平，迭代点被困在沿平坦轴 $x_1$ 拉伸的狭长云团中。

@-sgd-stochastic-gradient-updates-2
:::

::: {.col .fig}
@!sgd-stochastic-gradient-updates-3
:::
:::
:::

::: {.slide title="推导噪声球的稳定方差"}
[Second-Moment Recursion]{.kicker}

::: {.cols .vc}
::: {.col}
- **一维含噪演化（$x_{t+1} = (1 - \eta\lambda)x_t - \eta\xi_t$）：** 平方并取期望（$\mathbb{E}[x_t\xi_t] = 0$）把确定性收缩与噪声注入分开：
  $$\mathbb{E}\big[x_{t+1}^2\big] = (1 - \eta\lambda)^2\,\mathbb{E}\big[x_t^2\big] + \eta^2 \sigma^2$$
- **稳定平衡（$0 < \eta < 2/\lambda$）：** 令 $\mathbb{E}[x_{t+1}^2] = \mathbb{E}[x_t^2] = \mathbb{E}[x_\infty^2]$，得到**噪声球**：
  $$\mathbb{E}\big[x_\infty^2\big] = \frac{\eta\,\sigma^2}{\lambda\,(2 - \eta\lambda)} \approx \frac{\eta\,\sigma^2}{2\lambda}$$
:::

::: {.col .fig}
@fig:ch09-opt-sgd-noise-equilibrium
:::
:::
:::

::: {.slide title="支配稳定噪声球的三条定律"}
[Geometric Interpretation]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 稳定性上界保持不变：** 当 $\eta \to 2/\lambda$ 时，$(2 - \eta\lambda) \to 0$；方差在确定性极限处爆炸（山谷上 $\eta < 0.5$）。
- **2. 与曲率成反比（$\propto 1/\lambda$）：** 平坦方向既瞬态衰减更慢（$\eta\lambda$），又稳定波动更宽（在 $\lambda_1 = 0.2$ 上的方差比 $\lambda_2 = 4.0$ 高 $16\times$）。
- **3. 线性 $\eta/b$ 缩放：** 对于 $\eta\lambda \ll 1$，稳定方差按 $\frac{\eta\sigma^2}{2\lambda b}$ 缩放；$\eta$ 减半或 $b$ 加倍，噪声球减半。
:::

::: {.col .fig .big}
@fig:ch09-opt-sgd-three-laws
:::
:::
:::

::: {.slide title="模拟 10,000 次运行证实噪声球公式"}
[Empirical Verification]{.kicker}

::: {.cols .vc}
::: {.col}
- 我们在山谷（$\lambda_1 = 0.2, \lambda_2 = 4.0, \sigma^2 = 1$）上模拟 $10{,}000$ 条独立 SGD 轨迹，共 $2{,}000$ 步，分别取 $\eta = 0.1$ 和 $\eta = 0.05$：
  - 在 $\eta = 0.1$：实测方差与 $\frac{\eta}{\lambda(2-\eta\lambda)} = (0.2525, 0.0156)$ 在 $1\%$ 内吻合。
  - 在 $\eta = 0.05$：平坦方差减半趋向 $0.1256$，而陡峭方差降幅略超一半（$0.0156 \to 0.0069$），因为 $2 - \eta\lambda_2$ 从 $1.6$ 增至 $1.8$。
:::

::: {.col .fig}
@!sgd-the-noise-ball
:::
:::
:::

::: {.slide title="消除噪声下界：Robbins–Monro 条件"}
[Decaying Step Sizes]{.kicker}

::: {.cols .vc}
::: {.col}
- **Robbins–Monro 条件（1951）**，保证在噪声下精确收敛 $\mathbf{x}_t \to \mathbf{x}^\star$：
  $$\sum_{t=1}^{\infty} \eta_t = \infty \qquad \text{且} \qquad \sum_{t=1}^{\infty} \eta_t^2 < \infty$$
- **无穷行程预算（$\sum \eta_t = \infty$）：** 从任意初始点到达 $\mathbf{x}^\star$（几何衰减 $\eta_0\gamma^t$ 违反它，会提前冻结）。
- **有限累计噪声（$\sum \eta_t^2 < \infty$）：** 把尾部方差收缩到零（由 $\eta_t = \frac{c}{t+t_0}$ 实现，MSE 按 $O(1/t)$ 衰减）。
:::

::: {.col .fig}
@fig:ch09-opt-sgd-robbins-monro
:::
:::
:::

::: {.slide title="小批量平均与 $1/b$ 方差缩减定律"}
[Minibatch SGD]{.kicker}

小批量 SGD 对第 $t$ 步抽取的 $b$ 个样本 $\mathcal{B}_t$ 上的梯度取平均：

$$\mathbf{g}_t = \frac{1}{b}\sum_{i \in \mathcal{B}_t} \nabla f_i(\mathbf{x}_t)$$

- **每样本的梯度协方差：** 设 $\boldsymbol{\Sigma}(\mathbf{x}) = \mathbb{E}_i\big[(\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x}))(\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x}))^\top\big]$，总方差 $\operatorname{tr}\boldsymbol{\Sigma} = \mathbb{E}_i\|\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x})\|^2$。
- **方差按 $1/b$ 缩放：** 对有放回独立抽取的 $b$ 个样本，协方差除以 $b$：
  $$\mathbb{E}\big\|\mathbf{g}_t - \nabla f(\mathbf{x}_t)\big\|^2 = \frac{\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}_t)}{b}$$
- **$\eta / b$ 噪声球不变性：** 把 $\sigma^2 \leftarrow \sigma^2 / b$ 代入噪声球，得到 $\eta\lambda \ll 1$ 时的 $\mathbb{E}[x_\infty^2] \approx \frac{\eta}{b}\cdot\frac{\sigma^2}{2\lambda}$：**$b$ 加倍与 $\eta$ 减半产生完全相同的稳定噪声球**。
:::

::: {.slide title="稳定超额损失：为什么曲率会相互抵消"}
[Where Training Stalls]{.kicker}

::: {.cols .vc}
::: {.col}
- **坐标方差 vs. 损失曲率：** 沿第 $k$ 个特征方向（曲率 $\lambda_k$、噪声方差 $\sigma_k^2$），稳定参数方差为 $v_k \approx \frac{\eta\sigma_k^2}{2\lambda_k b}$。
- **$\lambda_k$ 的精确抵消：** 在二次损失中乘以 $\frac{1}{2}\lambda_k$ 后，每个模式里的 $\lambda_k$ 被抵消：$\frac{1}{2}\lambda_k v_k = \frac{\eta\sigma_k^2}{4b}$。
- **与曲率无关的总超额损失：** 对所有 $d$ 个模式求和（$\sum_k \sigma_k^2 = \operatorname{tr}\boldsymbol{\Sigma}$）得到：
  $$\mathbb{E}\big[f(\mathbf{x}_\infty)\big] - f(\mathbf{x}^\star) \approx \frac{\eta\,\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)}{4b}$$
:::

::: {.col .fig}
@fig:ch09-opt-sgd-curvature-cancel
:::
:::
:::

::: {.slide title="在 NASA 翼型数据集上检验超额损失"}
[Exact Data Measurements]{.kicker}

::: {.cols .vc}
::: {.col}
- 在标准化后的 NASA 翼型自噪声数据集（$n = 1{,}500$ 条风洞样本，$5$ 个特征 $+ 1$ 个偏置 $= 6$ 个权重）上，带平方损失的线性回归具有精确的闭式 Hessian 与最小值点 $\mathbf{w}^\star$：
  $$\mathbf{H} = \frac{1}{n}\mathbf{X}^\top\mathbf{X}$$
- 最大特征值为 $L = \lambda_{\max}(\mathbf{H}) \approx 2.10$；在 $\mathbf{w}^\star$ 处计算全部 $1{,}500$ 个每样本梯度 $\mathbf{g}_i = (\mathbf{x}_i^\top\mathbf{w}^\star - y_i)\mathbf{x}_i$，得到 $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{w}^\star) \approx 3.24$。
:::

::: {.col .fig}
@!sgd-where-the-model-stops-1
:::
:::
:::

::: {.slide title="数据上实测超额损失与 η tr Σ / (4b) 吻合"}
[Theory vs. Experiment]{.kicker}

::: {.cols .vc}
::: {.col}
- 在批量大小 $b = 10$、$\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{w}^\star) = 3.24$ 下，我们的公式预测：
  - 在 $\eta = 0.05$：比 $f(\mathbf{w}^\star) \approx 0.242$ 高 $\frac{0.05 \times 3.24}{4 \times 10} \approx 0.0041$。
  - 在 $\eta = 0.025$：$\frac{0.025 \times 3.24}{4 \times 10} \approx 0.0020$。
- 对第三个 epoch 上 $400$ 次独立小批量 SGD 运行取平均，在 $2 \times 10^{-4}$ 内证实了吻合。
:::

::: {.col .fig}
@!sgd-where-the-model-stops-3
:::
:::
:::

::: {.slide title="插值区间 vs. 噪声受限区间"}
[When Does the Noise Ball Vanish?]{.kicker}

超额损失公式 $\mathbb{E}[f(\mathbf{x}_\infty)] - f(\mathbf{x}^\star) \approx \frac{\eta\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)}{4b}$ 揭示出两种根本不同的训练区间，取决于样本在 $\mathbf{x}^\star$ 处是否一致：

| 训练区间 | $\mathbf{x}^\star$ 处的每样本梯度 | 噪声迹 $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)$ | 恒定速率 SGD 的行为 | 深度学习实例 |
| :--- | :--- | :---: | :--- | :--- |
| **欠参数化 / 含噪标签区间** | 样本不一致（$\nabla f_i(\mathbf{x}^\star) \neq \mathbf{0}$，仅 $\frac{1}{n}\sum_i \nabla f_i(\mathbf{x}^\star) = \mathbf{0}$） | $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star) > 0$ | 停滞在超额损失 $\frac{\eta\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)}{4b}$；**需要学习率衰减 $\eta_t \to 0$** | 翼型回归；在大规模语料上单遍预训练 LLM |
| **插值区间** | 模型精确拟合每个训练样本（对所有 $i$ 都有 $\nabla f_i(\mathbf{x}^\star) = \mathbf{0}$） | $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star) = 0$ | 噪声球随 $\mathbf{x}_t \to \mathbf{x}^\star$ 自动收缩；**呈几何收敛** | 训练多个 epoch 至零损失的过参数化分类器 |
:::

::: {.slide title="无放回采样与随机重洗牌"}
[Practical Data Loaders]{.kicker}

真实数据加载器并不按有放回方式抽取小批量；它们每个 epoch 随机打乱 $n$ 个样本，再切分成大小为 $b$ 的互不相交的小批量：

- **Finite-population variance correction:** Because the $n$ per-example gradient errors sum to zero ($\sum_{i=1}^n (\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x})) = \mathbf{0}$), distinct examples in a minibatch are slightly negatively correlated ($\mathbb{E}_{i \neq j}[\mathbf{e}_i^\top \mathbf{e}_j] = -\frac{\operatorname{tr}\boldsymbol{\Sigma}}{n-1}$), scaling the variance by:
  $$\mathbb{E}\big\|\mathbf{g}_t - \nabla f(\mathbf{x}_t)\big\|^2 = \frac{\operatorname{tr}\boldsymbol{\Sigma}}{b}\cdot\frac{n - b}{n - 1}$$
- **Limiting checks:** At $b = 10, n = 1{,}500$, the factor is $0.994 \approx 1$; at $b = n$, the variance vanishes ($0$) as required for full-batch gradient descent.
- **Epoch-level cancellation:** Across one full pass of $n/b$ steps, random reshuffling forces the first-order gradient errors to sum to zero over the epoch, shrinking the stationary noise ball further at small $\eta$ (Mishchenko et al., 2020).
:::

::: {.slide title="Hardware Amortization: 100 Examples Cost the Same as 1"}
[Throughput Benchmark]{.kicker}

::: {.cols .vc}
::: {.col}
- Every optimizer update pays fixed Python dispatch, autograd graph, and kernel-launch overhead plus weight memory reads independent of $b$.
- On the $1{,}500$-example airfoil dataset at fixed $\eta / b = 0.005$:
  - $b = 1$ ($1{,}500$ updates/epoch) and $b = 100$ ($15$ updates/epoch) both take about a millisecond *per update*, making $b = 100$ **$50\text{--}100\times$ faster per epoch**.
:::

::: {.col .fig}
@!minibatch-sgd-implementation-from-scratch-3
:::
:::
:::

::: {.slide title="Sample Efficiency and Where Linear Scaling η ∝ b Breaks"}
[Progress per Example]{.kicker}

::: {.cols .vc}
::: {.col}
- **Why small-batch curves overlap:** At fixed $\eta / b = 0.005$ and $\eta\lambda \ll 1$, $b$ steps at rate $\eta/b$ contract by $(1 - \eta\lambda/b)^b \approx 1 - \eta\lambda$, matching one step of size $\eta$ per example processed.
- **Breakdown near the curvature ceiling $2/L$:**
  - At $b = 100$, $\eta = 0.5$ gives $\eta L = 0.5 \times 2.10 = 1.05$, inflating the noise-ball denominator $(2 - \eta L)^{-1}$ and raising the last-epoch loss slightly ($0.248$ vs. $0.246$).
  - Beyond $b_{\max} = \frac{2/L}{0.005} \approx 190$, linear scaling violates $\eta < 2/L \approx 0.95$ and diverges.
:::

::: {.col .fig}
@!minibatch-sgd-implementation-from-scratch-7
:::
:::
:::

::: {.slide title="Concept Check: Noise Ball, Excess Loss, and Batch Size"}
[Check Your Understanding]{.kicker}

算出每个小批量 SGD 场景下的结果：

1. **Quadrupling the batch size:** In the small-step regime ($\eta\lambda \ll 1$), if you increase the batch size from $b = 16$ to $b = 64$ while holding $\eta$ fixed, by what factor does the stationary excess loss change? What if you also scale $\eta$ by $4\times$?
2. **Anisotropic noise ball vs. isotropic excess loss:** On the valley ($\lambda_1 = 0.2, \lambda_2 = 4.0$) with equal gradient noise variance $\sigma_1^2 = \sigma_2^2 = 1$, what is the ratio of stationary coordinate variances $\mathbb{E}[x_{\infty,1}^2] / \mathbb{E}[x_{\infty,2}^2]$ for small $\eta$, and what is the ratio of their contributions to the excess loss?
3. **Linear scaling ceiling:** If a loss surface has maximum curvature $L = 5.0$ and you tune $\eta = 0.02$ at $b = 8$ ($\eta/b = 0.0025$), at what batch size $b$ does linear scaling $\eta = 0.0025\,b$ hit the deterministic stability limit $2/L$?
:::

::: {.slide title="Concept Check: Noise Ball, Excess Loss, and Batch Size (answers)"}
[Check Your Understanding]{.kicker}

::: {.d2l-note}
**Answers:**

1. Holding $\eta$ fixed reduces the excess loss $\frac{\eta\operatorname{tr}\boldsymbol{\Sigma}}{4b}$ by **$4\times$**; scaling $\eta$ by $4\times$ keeps $\eta / b$ constant, leaving the excess loss **unchanged** (while reaching the floor in $4\times$ fewer updates).
2. Coordinate variance scales as $1/\lambda$, so $\mathbb{E}[x_{\infty,1}^2]/\mathbb{E}[x_{\infty,2}^2] \approx 4.0 / 0.2 =$ **$20\times$ wider** along $x_1$; in the excess loss $\frac{1}{2}\lambda_k \mathbb{E}[x_{\infty,k}^2] \approx \frac{\eta\sigma_k^2}{4b}$, $\lambda_k$ cancels and both axes contribute **equally ($1:1$)**.
3. The stability limit is $2/L = 2/5.0 = 0.4$, which linear scaling reaches at **$b = 0.4 / 0.0025 = 160$ examples**.
:::
:::

::: {.slide title="Summary: Stochastic and Minibatch Gradient Descent"}
[Key Takeaways]{.kicker}

| Quantity / Law | Mathematical Formula | Scaling Dependence | Practical Implication |
| :--- | :--- | :--- | :--- |
| **Minibatch Gradient Variance** | $\mathbb{E}\|\mathbf{g}_t - \nabla f\|^2 = \frac{\operatorname{tr}\boldsymbol{\Sigma}}{b}\frac{n-b}{n-1}$ | Variance $\propto 1/b$; standard deviation $\propto 1/\sqrt{b}$ | $100\times$ larger batch cuts gradient error std by $10\times$ |
| **Stationary Noise Ball** | $\mathbb{E}[x_\infty^2] = \frac{\eta\sigma^2}{b\lambda(2 - \eta\lambda)} \approx \frac{\eta\sigma^2}{2\lambda b}$ | Scales with ratio $\eta/b$ and inversely with curvature $\lambda$ | Flat directions fluctuate over the widest parameter radius |
| **Stationary Excess Loss** | $\mathbb{E}[f(\mathbf{x}_\infty)] - f(\mathbf{x}^\star) \approx \frac{\eta\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)}{4b}$ | Curvature $\lambda_k$ cancels; proportional to $\eta/b$ and $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)$ | Vanishes in interpolating models ($\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)=0$); requires LR decay otherwise |
| **Robbins–Monro Conditions** | $\sum_t \eta_t = \infty,\; \sum_t \eta_t^2 < \infty$ | $\eta_t = c/(t+t_0)$ gives $\mathbb{E}\|\mathbf{x}_t - \mathbf{x}^\star\|^2 = O(1/t)$ | Infinite travel budget + finite cumulative noise variance |
| **Linear Scaling Regime** | $\eta(b) \propto b$ for $\eta L \ll 2$ | Same progress per example and same noise floor at fixed $\eta/b$ | Amortizes per-step overhead across parallel hardware up to $b_{\text{crit}}$ (§{sec_batch_size}) |
:::

