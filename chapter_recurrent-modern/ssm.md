# 状态空间模型
:label:`sec_ssm`

一段记忆应该持续多久？句子的主语只影响几个词，段落的主题影响几百个词，而小说中一个人物的身份则贯穿整本书。原则上，:numref:`sec_linear-recurrence` 中的 minGRU 可以学会这些时间尺度中的任何一种，但它的门初始值接近 $\sigma(0) = 1/2$（半衰期为一个时间步）。要让一个符号保持超过 1,000 步，需要接近 $0.999$ 的衰减（半衰期 693 步），而以 $1/2$ 的初始衰减向后传播 1,000 步的梯度会缩小 $2^{-1000}$ 倍，在单精度下下溢为零。而且，统一的门初始化也无法从一开始就为每个通道提供一组多样的时间尺度。

连续时间动力系统为多时间尺度衰减提供了一种自然的参数化方式。*状态空间模型*（state space model，SSM）将每个通道的记忆视为一组具有不同衰减率的连续时间线性微分方程，并以离散步长 $\Delta$ 对其采样。对系统进行离散化便得到一个线性递推，其每步衰减由状态速率与通道步长的乘积决定——这让我们可以在训练开始之前就初始化出宽广的半衰期谱、让每个通道一次拥有 $N$ 个时间尺度，并通过 FFT 将时不变动力学作为因果卷积并行求值。下文中，我们将推导精确的零阶保持离散化，实现 :citet:`Gu.Gupta.Goel.Re.2022` 提出的对角 S4D 层，并在 1,000 步延迟回忆任务上检验多时间尺度初始化是否是长程记忆的关键要素。

```{.python .input #ssm-linear-recurrence-and-state-space-models}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #ssm-linear-recurrence-and-state-space-models}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 从连续时间到递推

### 连续时间动力学
:label:`subsec_state-space`

从一个标量状态 $h(t)$ 出发，它以速率 $\lambda$ 衰减，同时由输入信号 $x(t)$ 驱动：

$$h'(t) = \lambda\, h(t) + x(t).$$
:eqlabel:`eq_ssm_scalar`

当 $x(t) = 0$ 时，解为 $h(t) = e^{\lambda t} h(0)$。稳定性要求 $\lambda < 0$，此时 $h(t)$ 指数衰减（当 $\lambda = -1$ 时，经过一个单位的连续时间后还剩 $e^{-1} \approx 0.37$），而 $\lambda > 0$ 则无界增长。值得注意的是，$\lambda$ 是*每单位时间*的衰减率，而不是每个词元步的衰减率。

*状态空间模型*（SSM）将 :eqref:`eq_ssm_scalar` 推广到 $N$ 维状态向量 $\mathbf{h}(t) \in \mathbb{R}^N$，由标量输入 $x(t)$ 驱动，并投影为标量输出 $y(t)$：

$$
\begin{aligned}
\mathbf{h}'(t) &= \mathbf{A}\, \mathbf{h}(t) + \mathbf{B}\, x(t), \\
y(t) &= \mathbf{C}\, \mathbf{h}(t) + D\, x(t),
\end{aligned}
$$
:eqlabel:`eq_ssm_cont`

其中 $\mathbf{B} \in \mathbb{R}^N$ 将输入投影到状态，*状态矩阵* $\mathbf{A} \in \mathbb{R}^{N \times N}$ 演化状态，$\mathbf{C} \in \mathbb{R}^{1 \times N}$ 读出状态，而 $D \in \mathbb{R}$ 是一条直接的跳跃连接。

我们限制 $\mathbf{A} = \textrm{diag}(\lambda_1, \ldots, \lambda_N)$ 为对角阵，从而把 :eqref:`eq_ssm_cont` 化简为 $N$ 份独立的 :eqref:`eq_ssm_scalar` 副本，它们分别以速率 $\lambda_1, \ldots, \lambda_N$ 演化，并由 $\mathbf{C}$ 线性组合。稠密的 $\mathbf{A}$ 每步需要 $O(N^2)$ 次运算、每次结合扫描合并需要 $O(N^3)$ 次，而对角的 $\mathbf{A}$ 只需 $O(N)$ 次标量运算。在复数域上，几乎所有矩阵都可对角化，且 $\mathbf{B}, \mathbf{C}$ 可以吸收特征向量的基变换，因此对角结构几乎没有牺牲表达能力 :cite:`Gu.Gupta.Goel.Re.2022`。使用*实*速率 $\lambda_n < 0$ 会舍弃振荡模式（$\lambda = -\alpha + i\omega$，在练习中探讨），以换取纯实数的算术运算。

SSM 层通过为 $d$ 维输入序列的每个坐标（*通道*）独立运行一个这样的 $N$ 状态系统来处理输入，总层状态为 $d \times N$ 个数——是宽度为 $d$ 的 minGRU 的 $N$ 倍。

### Discretization
:label:`subsec_zoh`

为了把 :eqref:`eq_ssm_cont` 应用到离散的词元序列，我们以步长 $\Delta$ 为间隔对系统采样，即第 $t$ 步对应连续时间 $t\Delta$。假设输入在区间 $((t-1)\Delta, t\Delta]$ 上保持为 $x_t$ 不变（即*零阶保持*，ZOH 假设），我们便能精确积分 :eqref:`eq_ssm_scalar`。由于 $\frac{\textrm{d}}{\textrm{d}t}(h + x_t/\lambda) = \lambda(h + x_t/\lambda)$，平移后的状态 $h + x_t/\lambda$ 在一步内按 $e^{\Delta\lambda}$ 衰减：$h_t + x_t/\lambda = e^{\Delta\lambda}(h_{t-1} + x_t/\lambda)$。整理后便得到精确的离散线性递推：

$$
\begin{aligned}
h_t &= \bar{a}\, h_{t-1} + \bar{b}\, x_t, \\
\bar{a} &= e^{\Delta \lambda}, \qquad
\bar{b} = \frac{e^{\Delta \lambda} - 1}{\lambda}.
\end{aligned}
$$
:eqlabel:`eq_zoh`

当 $\lambda = -1$ 时，$\bar{b} = 1 - \bar{a}$，于是 :eqref:`eq_zoh` 成为凸组合 $h_t = \bar{a}\, h_{t-1} + (1 - \bar{a})\, x_t$，与最小 GRU 更新（:numref:`subsec_mingru`）完全相同，其中 $\bar{a} = e^{-\Delta}$ 充当更新门。步长 $\Delta$ 直接控制记忆长度：在 $\lambda = -1$ 时，$\Delta = 0.01$ 给出 $\bar{a} = 0.990$（半衰期 69 步），$\Delta = 0.1$ 给出 $\bar{a} = 0.905$（半衰期 7 步），$\Delta = 1$ 给出 $\bar{a} = 0.37$。

将 $\lambda = -e^\theta < 0$ 与 $\Delta > 0$ 参数化，即保证 $\bar{a} = e^{\Delta\lambda} \in (0, 1)$，就像 sigmoid 门一样。新颖之处在于半衰期 $\ln 2 / (\Delta|\lambda|)$ 的因式分解结构（:numref:`fig_ssm_discretization`）：$N$ 个速率 $\lambda_1, \ldots, \lambda_N$ 把一个通道的各状态分布在不同的相对时间尺度上，而单一的通道步长 $\Delta$ 则把全部 $N$ 个时间尺度一起伸缩。

![零阶保持把实速率 $\lambda < 0$ 变成每步衰减 $\bar{a} = e^{-\Delta|\lambda|}$，它只取决于乘积 $\Delta|\lambda|$。标签给出以步数计的半衰期 $\ln 2 / (\Delta|\lambda|)$。阴影带是 S4D 初始化覆盖的范围，其中 $\Delta$ 介于 0.001 与 0.1 之间，$|\lambda|$ 介于 1 与 16 之间。](../img/mdl-modernrnn-discretization.svg)
:label:`fig_ssm_discretization`

对于对角的 $\mathbf{A}$，ZOH 逐元素适用：$\bar{a}_n = e^{\Delta \lambda_n}$ 与 $\bar{b}_n = (e^{\Delta \lambda_n} - 1) b_n / \lambda_n$（通过 `expm1` 计算以避免 $\Delta\lambda_n$ 较小时的灾难性消去；关于稠密矩阵指数 $\bar{\mathbf{A}} = e^{\Delta\mathbf{A}}$，见 :numref:`subsec_mdl-ode-driven-linear`）。

实值 S4D 将 $\lambda_n = -n$（$n = 1, \ldots, N$，即 HiPPO legendre 投影矩阵的对角 :cite:`Gu.Dao.Ermon.ea.2020`）初始化，并从 $[0.001, 0.1]$ 中对数均匀地抽取每个通道的步长 $\Delta$。取 $N = 16$ 时，初始半衰期从不足半步（$\Delta = 0.1, \lambda = -16$）一直跨到 693 步（$\Delta = 0.001, \lambda = -1$），在迈出第一个梯度步之前就覆盖了 :numref:`fig_ssm_discretization` 的阴影带。

### 卷积形式
:label:`subsec_ssm-conv`

当 $\bar{a}_n$、$\bar{b}_n$ 与 $\mathbf{C}$ 不随词元位置 $t$ 变化时，系统是*线性时不变*的（LTI）。从 $\mathbf{h}_0 = \mathbf{0}$ 展开 :eqref:`eq_zoh` 可以看到，状态 $n$ 累加 $\sum_{k \ge 0} \bar{a}_n^k \bar{b}_n x_{t-k}$，而读出 $\mathbf{C}$ 把这 $N$ 个状态求和成单个*因果卷积*：

$$
\begin{aligned}
y_t &= \sum_{k=0}^{t-1} K_k\, x_{t-k} + D x_t, \\
K_k &= \sum_{n=1}^{N} c_n \bar{a}_n^k \bar{b}_n.
\end{aligned}
$$
:eqlabel:`eq_ssm_kernel`

每个通道的脉冲响应 $\mathbf{K} = (K_0, K_1, \ldots)$ 是 $N$ 个衰减指数项的线性组合。因此，时不变的 SSM 有三种等价的视角（:numref:`fig_ssm_views`）：

1. **连续时间 ODE**，其中参数给出速率与步长；
2. **离散递推**，用于自回归生成，每个词元只需 $O(1)$ 的时间与状态；
3. **因果卷积**，通过快速傅里叶变换（FFT）以 $O(T \log T)$ 的工作量在全部 $T$ 个训练位置上并行求值。S4 :cite:`Gu.Goel.Re.2022` 正是利用卷积视角解决了 16,384 步的 Path-X 基准。值得注意的是，卷积视角要求时不变动力学，而 :numref:`sec_linear-recurrence` 的并行扫描即使在衰减逐词元变化时也能工作。

![同一个状态空间模型的三种形式。左：连续时间状态对输入脉冲的响应。中：离散化后的系统是一个线性递推，每个词元走一步。右：展开后，同一系统是一个因果卷积，其核是对单个脉冲的响应。](../img/mdl-modernrnn-ssm-views.svg)
:label:`fig_ssm_views`

### 时间尺度与学到的核

除了把 minGRU 的初始门偏置设成 S4D 的衰减之外，多状态对角 SSM 还带来了什么？首先，每个通道单一的步长 $\Delta$ 会一起缩放全部 $N$ 个时间尺度，:numref:`sec_mamba` 将使其依赖于输入。其次，通过读出 $\mathbf{C}$ 组合 $N$ 个状态，让每个通道能够塑造形如 $K_k = \sum_{n=1}^N c_n \bar{a}_n^k \bar{b}_n$ 的卷积核，即 $N$ 个指数项之和，而非单一的单调衰减。

$N$ 个实指数能在多大程度上逼近一个非单调的延迟核？假设一个通道需要读取 20 步之前的输入：要么是一个尖锐的脉冲（$K_{20} = 1$，其余为零），要么是滞后 20 附近一个平滑的高斯凸包。单个状态（$N = 1$）的峰值总在滞后 0 处。下文中，我们用最小二乘拟合 $N \in \{1, 4, 16\}$ 个状态的读出权重 $\mathbf{c}$（速率取 S4D 的 $\lambda_n = -n$，$\Delta$ 固定为 0.05），并考察相对残差误差 $\|\mathbf{K} - \textrm{target}\| / \|\textrm{target}\|$ 与所需读出权重的大小 $|\mathbf{c}|_\infty$。

```{.python .input #ssm-what-the-continuous-time-view-adds}
%%tab pytorch, jax
def fit_kernel(N, target, dt=0.05):
    """Fit the readout c of N states at S4D's rates to a target kernel."""
    rate = -np.arange(1., N + 1)
    a_bar, b_bar = np.exp(dt * rate), np.expm1(dt * rate) / rate
    basis = a_bar ** np.arange(len(target))[:, None] * b_bar  # K = basis @ c
    c = np.linalg.lstsq(basis, target, rcond=None)[0]
    K = basis @ c
    return K, c, np.linalg.norm(K - target) / np.linalg.norm(target)

k = np.arange(100)
spike = (k == 20).astype(float)      # Exactly the input 20 steps back
bump = np.exp(-(k - 20) ** 2 / 32)   # About 20 steps back, give or take 4
print(' N  peak  spike |c|  spike residual  bump |c|  bump residual')
for N in [1, 4, 16]:
    K, c, spike_error = fit_kernel(N, spike)
    _, c_bump, bump_error = fit_kernel(N, bump)
    print(f'{N:2d}  {K.argmax():4d}  {np.abs(c).max():9.0e}  '
          f'{spike_error:14.2f}  {np.abs(c_bump).max():8.0e}  '
          f'{bump_error:13.2f}')
```

$N = 1$ 时，核的峰值在滞后 0 处，两个目标都没有命中。$N = 16$ 时，峰值移到滞后 20，平滑凸包以 0.03 的相对误差被拟合，但尖锐脉冲的逼近仍然很差（误差 0.89）。然而请看 `|c|`：要用实指数达到这样的拟合，需要约 $10^{11}$ 量级、正负交替且几乎完全抵消的读出权重，因为实指数 $e^{-n\Delta k}$ 作为一组基是严重病态的。从一阶量级权重出发的梯度下降无法达到这样的抵消，因此实值 SSM 核仍是对时间窗口的宽泛平均（而复振荡速率 $\lambda = -\alpha + i\omega$ 则提供了一组类似傅里叶的正交基；见练习 3）。

## 对角状态空间层
:label:`subsec_s4d`

### S4D 层

`S4D` 层为其 $d$ 个通道中的每一个维护 $N$ 个实状态。它将速率参数化为 $\lambda_n = -e^{\theta_n} < 0$（`log_neg_rate`）、步长经 `log_dt` 参数化，固定 $\mathbf{B} = \mathbf{1}$（因为 :eqref:`eq_ssm_kernel` 中只出现乘积 $b_n c_n$，而 $\mathbf{C}$ 是可学习的），并在 `discretize` 中按 :eqref:`eq_zoh` 计算 $(\bar{\mathbf{a}}, \bar{\mathbf{b}})$。

```{.python .input #ssm-the-s4d-layer-1}
%%tab pytorch
class S4D(nn.Module):  #@save
    """A diagonal state space layer: N states per channel, fixed dynamics."""
    def __init__(self, num_hiddens, num_states=16, dt_min=1e-3, dt_max=1e-1):
        super().__init__()
        d, N = num_hiddens, num_states
        # lambda_n = -n for n = 1..N, stored as log(-lambda) to stay negative
        self.log_neg_rate = nn.Parameter(
            torch.log(torch.arange(1., N + 1)).repeat(d, 1))
        self.log_dt = nn.Parameter(  # Log-uniform in [dt_min, dt_max]
            torch.rand(d, 1) * math.log(dt_max / dt_min) + math.log(dt_min))
        self.C = nn.Parameter(torch.randn(d, N) / math.sqrt(N))
        self.D = nn.Parameter(torch.ones(d))

    def discretize(self):
        """Zero-order hold with B = 1: decays a_bar and input weights b_bar."""
        rate = -torch.exp(self.log_neg_rate)  # (d, N)
        dt_rate = torch.exp(self.log_dt) * rate
        return torch.exp(dt_rate), torch.expm1(dt_rate) / rate
```

```{.python .input #ssm-the-s4d-layer-1}
%%tab jax
class S4D(nnx.Module):  #@save
    """A diagonal state space layer: N states per channel, fixed dynamics."""
    def __init__(self, num_hiddens, num_states=16, dt_min=1e-3, dt_max=1e-1,
                 *, rngs):
        d, N = num_hiddens, num_states
        # lambda_n = -n for n = 1..N, stored as log(-lambda) to stay negative
        self.log_neg_rate = nnx.Param(
            jnp.tile(jnp.log(jnp.arange(1., N + 1)), (d, 1)))
        self.log_dt = nnx.Param(  # Log-uniform in [dt_min, dt_max]
            rngs.params.uniform((d, 1)) * math.log(dt_max / dt_min)
            + math.log(dt_min))
        self.C = nnx.Param(rngs.params.normal((d, N)) / math.sqrt(N))
        self.D = nnx.Param(jnp.ones(d))

    def discretize(self):
        """Zero-order hold with B = 1: decays a_bar and input weights b_bar."""
        rate = -jnp.exp(self.log_neg_rate[...])  # (d, N)
        dt_rate = jnp.exp(self.log_dt[...]) * rate
        return jnp.exp(dt_rate), jnp.expm1(dt_rate) / rate
```

训练期间，前向传播为每个通道构造长度为 $T$ 的核 :eqref:`eq_ssm_kernel`，并通过零填充到长度 $2T$ 的 FFT（防止循环回绕）执行因果卷积。

```{.python .input #ssm-the-s4d-layer-2}
%%tab pytorch
@d2l.add_to_class(S4D)  #@save
def forward(self, X):  # X: (batch_size, num_steps, d)
    T = X.shape[1]
    a_bar, b_bar = self.discretize()
    # All powers a_bar^k for k < T: d * N * T numbers held in memory
    powers = a_bar.unsqueeze(-1) ** torch.arange(T, device=X.device)
    K = ((self.C * b_bar).unsqueeze(-1) * powers).sum(1)  # Kernel, (d, T)
    Y = torch.fft.irfft(torch.fft.rfft(X, n=2 * T, dim=1) *
                        torch.fft.rfft(K.T, n=2 * T, dim=0), n=2 * T, dim=1)
    return Y[:, :T] + self.D * X
```

```{.python .input #ssm-the-s4d-layer-2}
%%tab jax
@d2l.add_to_class(S4D)  #@save
def __call__(self, X):  # X: (batch_size, num_steps, d)
    T = X.shape[1]
    a_bar, b_bar = self.discretize()
    # All powers a_bar^k for k < T: d * N * T numbers held in memory
    powers = a_bar[..., None] ** jnp.arange(T)
    K = ((self.C[...] * b_bar)[..., None] * powers).sum(1)  # Kernel, (d, T)
    Y = jnp.fft.irfft(jnp.fft.rfft(X, n=2 * T, axis=1) *
                      jnp.fft.rfft(K.T, n=2 * T, axis=0), n=2 * T, axis=1)
    return Y[:, :T] + self.D[...] * X
```

自回归生成期间，`step` 以 $O(dN)$ 的时间和常数内存将 $d \times N$ 的递推状态推进一个词元。

```{.python .input #ssm-the-s4d-layer-3}
%%tab pytorch
@d2l.add_to_class(S4D)  #@save
def step(self, x, h):
    """One step: x is (batch_size, d); the state h is (batch_size, d, N)."""
    a_bar, b_bar = self.discretize()
    h = a_bar * h + b_bar * x.unsqueeze(-1)
    return (h * self.C).sum(-1) + self.D * x, h
```

```{.python .input #ssm-the-s4d-layer-3}
%%tab jax
@d2l.add_to_class(S4D)  #@save
def step(self, x, h):
    """One step: x is (batch_size, d); the state h is (batch_size, d, N)."""
    a_bar, b_bar = self.discretize()
    h = a_bar * h + b_bar * x[..., None]
    return (h * self.C[...]).sum(-1) + self.D[...] * x, h
```

我们来验证 FFT 卷积、并行 `linear_scan` 与顺序 `step` 求值三者是否在单精度浮点容差内一致。

```{.python .input #ssm-the-s4d-layer-4}
%%tab pytorch
layer = S4D(8, num_states=4)
X = torch.randn(2, 50, 8)  # (batch_size, num_steps, d)
with torch.no_grad():
    a_bar, b_bar = layer.discretize()
    H = d2l.linear_scan(a_bar, b_bar * X.unsqueeze(-1))  # (batch, T, d, N)
    Y_scan = (H * layer.C).sum(-1) + layer.D * X
    h, Y_step = torch.zeros(2, 8, 4), []
    for x in X.unbind(1):
        y, h = layer.step(x, h)
        Y_step.append(y)
    Y_conv = layer(X)
Y_step = torch.stack(Y_step, 1)
print(f'convolution vs scan: {(Y_conv - Y_scan).abs().max():.1e}, '
      f'convolution vs steps: {(Y_conv - Y_step).abs().max():.1e}')
```

```{.python .input #ssm-the-s4d-layer-4}
%%tab jax
layer = S4D(8, num_states=4, rngs=nnx.Rngs(0))
X = jax.random.normal(jax.random.key(1), (2, 50, 8))  # (batch, T, d)
a_bar, b_bar = layer.discretize()
H = d2l.linear_scan(a_bar, b_bar * X[..., None])  # (batch, T, d, N)
Y_scan = (H * layer.C[...]).sum(-1) + layer.D[...] * X
h, Y_step = jnp.zeros((2, 8, 4)), []
for x in jnp.unstack(X, axis=1):
    y, h = layer.step(x, h)
    Y_step.append(y)
Y_conv = layer(X)
Y_step = jnp.stack(Y_step, 1)
print(f'convolution vs scan: {jnp.abs(Y_conv - Y_scan).max():.1e}, '
      f'convolution vs steps: {jnp.abs(Y_conv - Y_step).max():.1e}')
```

三种视图在 $\sim 10^{-7}$ 量级内一致。注意，对于 LTI 层，FFT 卷积避免了在整批上实例化四维 $(B, T, d, N)$ 中间状态张量，只需要 $(d, N, T)$ 的核幂。

### 长程回忆

为了检验初始时间尺度是否决定长程记忆，我们回到 :numref:`sec_lstm` 的延迟回忆基准，延迟取 $T = 100$ 与 $T = 1{,}000$ 步，并使用相同的空白填充符（`blank_fillers=True`），使任务只考验纯粹的保持时长而非基于内容的过滤（:numref:`sec_mamba`）。

我们比较四种配置，它们将层与其初始时间尺度做交叉（:numref:`fig_ssm-recall-design`）：

1. **默认 `minGRU`**，其门初始值接近 $1/2$；
2. **默认 `S4D`**（$d = 64, N = 16$，$\Delta \in [0.001, 0.1]$，半衰期最高 693 步）；
3. **`S4D, short timescales`**，以 $\Delta \in [0.1, 1.0]$ 初始化，使初始半衰期都不超过 7 步；
4. **`minGRU, S4D timescales`**，其更新门偏置经 `init_timescales` 初始化，使 $\sigma(b) = e^{-\Delta}$（$\Delta \in [0.001, 0.1]$，$b = -\log(e^\Delta - 1)$），与每个 S4D 通道最慢的状态相匹配。

![长程回忆实验的四种配置：两种层（minGRU 与 S4D），各自配有短与长的初始时间尺度。每个格子给出初始化时最慢的半衰期，以及经过 1,000 步延迟后这个最慢状态仍保持的存储值比例。如果时间尺度决定结果，列会不同；如果层决定结果，行会不同。](../img/mdl-modernrnn-recall-grid.svg)
:label:`fig_ssm-recall-design`

```{.python .input #ssm-long-range-recall-1}
%%tab pytorch
def init_timescales(layer, dt_min=1e-3, dt_max=1e-1):  #@save
    """Start a minGRU's gates at the decays exp(-dt) of S4D."""
    dt = dt_min * (dt_max / dt_min) ** torch.rand(layer.W_z.bias.shape)
    with torch.no_grad():  # sigmoid(b) = exp(-dt)
        layer.W_z.bias.copy_(-torch.log(torch.expm1(dt)))
    return layer
```

```{.python .input #ssm-long-range-recall-1}
%%tab jax
def init_timescales(layer, dt_min=1e-3, dt_max=1e-1, *, rngs):  #@save
    """Start a minGRU's gates at the decays exp(-dt) of S4D."""
    dt = dt_min * (dt_max / dt_min) ** rngs.params.uniform(
        layer.W_z.bias.shape)
    layer.W_z.bias[...] = -jnp.log(jnp.expm1(dt))  # sigmoid(b) = exp(-dt)
    return layer
```

我们用 `d2l.train_delayed_recall` 训练每个模型的两个随机种子（学习率 $3 \times 10^{-3}$ 的 Adam，1,500 步），并为两个 S4D 变体在训练后打印最慢半衰期 $\ln 2 / \min_{d,n}(\Delta|\lambda_n|)$。

```{.python .input #ssm-long-range-recall-2}
%%tab pytorch
# (layer, embedding width): S4D keeps its width; the minGRUs map 32 to 64
layers = {
    'minGRU': lambda: (d2l.MinGRU(32, 64), 32),
    'S4D': lambda: (S4D(64), 64),
    'S4D, short timescales': lambda: (S4D(64, dt_min=0.1, dt_max=1.0), 64),
    'minGRU, S4D timescales': lambda: (
        init_timescales(d2l.MinGRU(32, 64)), 32)}

def recall(make_layer, T):
    """Train a fresh model at delay T; return its test accuracy and layer."""
    layer, num_inputs = make_layer()
    model = d2l.RecallModel(layer, 64, num_inputs=num_inputs)
    return d2l.train_delayed_recall(model, T, blank_fillers=True), layer

def slowest_half_life(layer):  # ln 2 / min(dt |lambda|), in steps
    rates = torch.exp(layer.log_dt + layer.log_neg_rate).detach()
    return math.log(2) / rates.min().item()

runs = {name: {T: [recall(make_layer, T) for _ in range(2)]  # Two runs each
               for T in [100, 1000]} for name, make_layer in layers.items()}
print(f"{'accuracy':23s} {'T=100':^11s}  {'T=1000':^11s}")
for name, by_T in runs.items():
    print(f'{name:23s}', '  '.join(' '.join(f'{acc:5.2f}' for acc, _ in r)
                                   for r in by_T.values()))
print('slowest half-life after training, in steps')
for name in ['S4D', 'S4D, short timescales']:
    print(f'{name:23s}', '  '.join(' '.join(
        f'{slowest_half_life(layer):5.0f}' for _, layer in r)
        for r in runs[name].values()))
```

```{.python .input #ssm-long-range-recall-2}
%%tab jax
# (layer, embedding width): S4D keeps its width; the minGRUs map 32 to 64
layers = {
    'minGRU': lambda rngs: (d2l.MinGRU(32, 64, rngs=rngs), 32),
    'S4D': lambda rngs: (S4D(64, rngs=rngs), 64),
    'S4D, short timescales': lambda rngs: (
        S4D(64, dt_min=0.1, dt_max=1.0, rngs=rngs), 64),
    'minGRU, S4D timescales': lambda rngs: (init_timescales(
        d2l.MinGRU(32, 64, rngs=rngs), rngs=rngs), 32)}

def recall(make_layer, T):
    """Train a fresh model at delay T; return its test accuracy and layer."""
    rngs = nnx.Rngs(d2l.get_key())
    layer, num_inputs = make_layer(rngs)
    model = d2l.RecallModel(layer, 64, num_inputs=num_inputs, rngs=rngs)
    return d2l.train_delayed_recall(model, T, blank_fillers=True), layer

def slowest_half_life(layer):  # ln 2 / min(dt |lambda|), in steps
    rates = jnp.exp(layer.log_dt[...] + layer.log_neg_rate[...])
    return math.log(2) / rates.min().item()

runs = {name: {T: [recall(make_layer, T) for _ in range(2)]  # Two runs each
               for T in [100, 1000]} for name, make_layer in layers.items()}
print(f"{'accuracy':23s} {'T=100':^11s}  {'T=1000':^11s}")
for name, by_T in runs.items():
    print(f'{name:23s}', '  '.join(' '.join(f'{acc:5.2f}' for acc, _ in r)
                                   for r in by_T.values()))
print('slowest half-life after training, in steps')
for name in ['S4D', 'S4D, short timescales']:
    print(f'{name:23s}', '  '.join(' '.join(
        f'{slowest_half_life(layer):5.0f}' for _, layer in r)
        for r in runs[name].values()))
```

结果跟随的是初始时间尺度而非层的类别：在 $T = 1{,}000$ 时，`S4D` 与 `minGRU, S4D timescales` 在所有运行中都达到 100% 的准确率，而默认 `minGRU` 与 `S4D, short timescales` 则停留在随机水平（$0.12$）。注意 `S4D, short timescales` 为何在 $T = 100$ 时仍然成功：尽管其最慢的初始半衰期只有 7 步，但 99 步上的衰减为 $e^{-0.1 \times 99} \approx 5 \times 10^{-5}$，仍高于 float32 精度，足以提供梯度信号让 Adam 把最慢半衰期拉长到 100–200 步。然而在 999 步上，$e^{-100} \approx 10^{-44}$ 低于机器精度而消失，最慢半衰期便冻结在 7 步附近。

然而，时不变动力学有一个根本的盲点：滞后 $k$ 处的每个词元都得到完全相同的权重 $K_k$，无论该词元是关键符号还是无信息量的填充符。在 :numref:`sec_mamba` 中，我们将让每个词元选择自己的步长 $\Delta_t$，把 S4D 的多时间尺度状态库与依赖于输入的选择机制结合起来。

## 小结

对连续时间对角状态空间模型 $\mathbf{h}'(t) = \mathbf{A}\mathbf{h}(t) + \mathbf{B}x(t)$（速率 $\lambda_n < 0$）在步长 $\Delta$ 下做零阶保持离散化，得到衰减为 $\bar{a}_n = e^{\Delta\lambda_n}$、半衰期为 $\ln 2 / (\Delta|\lambda_n|)$ 的线性递推。取 $\lambda_n = -n$ 并从 $[0.001, 0.1]$ 中对数均匀地抽取 $\Delta$，使 `S4D` 的每个通道拥有 $N$ 个指数衰减的状态，半衰期从不足 1 步到近 700 步。由于其参数时不变，`S4D` 在推断时可等价地作为 $O(1)$ 状态的递推求值，训练时也可经 FFT 作为因果卷积求值。在 1,000 步延迟回忆上，以长时间尺度衰减起步（无论在 `S4D` 中还是迁移到 `minGRU` 门偏置）是能否学会的决定性因素，但固定动力学仍无法选择性地忽略无关输入。

## 练习

1. [code] **离散化法则。** 零阶保持只是把 :eqref:`eq_ssm_scalar` 变成递推的
   方法之一。前向欧拉法则取 $\bar{a} = 1 + \Delta\lambda$，后向欧拉法则
   取 $\bar{a} = 1/(1 - \Delta\lambda)$，双线性法则取 $\bar{a} = (1 +
   \Delta\lambda/2)/(1 - \Delta\lambda/2)$
   （:numref:`sec_mdl-stiffness-implicit` 把这两种欧拉法则作为微分方程的
   求解器进行了研究）。
    1. 对每种法则，找出使每个 $\lambda < 0$ 都给出 $|\bar{a}| < 1$ 的步长
       $\Delta$。哪种法则会让一个稳定的连续系统变得不稳定？
    1. 证明当 $\lambda = -1$ 时，后向欧拉给出更新 $h_t =
       z h_{t-1} + (1 - z) x_t$，其中 $z = \sigma(-\log\Delta)$，即
       一个 GRU 的混合，其更新门以步长的负对数作为
       预激活。
    1. 对 $\lambda = -1$ 与 $\Delta \in \{0.1, 1, 3\}$，模拟每种法则对
       单位阶跃输入的响应，并与
       精确解 $1 - e^{-t}$ 比较。

1. [code] **延迟与核。** 用 `fit_kernel` 研究 $N$ 个实指数
   能表示哪些记忆。
    1. 用 $N = 16$ 个状态与 $\Delta = 0.05$，在延迟 5、20、50 处
       拟合单位脉冲。误差如何随延迟变化？请把你的答案与
       最慢状态和最快状态的半衰期联系起来。
    1. 对介于 0.01 与 0.2 之间的步长 $\Delta$，拟合延迟 20 处的
       脉冲。哪个 $\Delta$ 拟合得最好？这对一个已训练的 S4D 应当如何
       为需要特定长度记忆的通道设置步长
       有何启示？
    1. 不用最小二乘，而是从零出发用梯度下降（Adam，几千步）
       拟合 $\mathbf{c}$。对凸包与脉冲，你能多接近最小二乘的
       误差？最小二乘拟合的权重
       预示了什么？

1. [code] **复速率。** 具有复速率 $\lambda =
   -\alpha + i\omega$（$\alpha > 0$）的状态在旋转的同时衰减。
    1. 证明零阶保持给出 $\bar{a} = e^{-\alpha\Delta}
       e^{i\omega\Delta}$，并证明一对具有共轭速率、输入
       权重与读出权重的状态贡献一个实核 $K_k = r\,
       e^{-\alpha\Delta k} \cos(\omega\Delta k + \varphi)$，其中 $r \ge 0
       与 $\varphi$ 为某常数。这样一对有多少个实参数，
       而一对实状态又有多少个？
    1. 这样的一对能表示哪些实速率无法表示的核？想一想
       以固定周期重复的输入。
    1. 修改 `fit_kernel`，使其使用复速率 $\lambda_m = -1/2 + i\pi
       m$（$m = 0, \ldots, N-1$，即
       :citet:`Gu.Gupta.Goel.Re.2022` 的 S4D-Lin 初始化），并拟合
       核的实部。对于延迟 20 处的脉冲，比较其误差与权重大小和
       实速率拟合的差异，并解释原因。

1. [code] **用 FFT 做卷积。** `S4D` 的前向传播在 FFT 之前把
   序列与核填充到长度 $2T$。
    1. 去掉填充，使 FFT 的长度为 $T$，并将输出与 `step` 的
       输出比较。哪些输出是错的，其中
       混入了什么？
    1. 能给出精确因果卷积的最短填充长度是多少？为什么实现
       中常常把它向上取整到
       2 的幂？

[Discussions](https://d2l.discourse.group/t/36781)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §12.4]{.kicker}

结构化状态空间模型（S4D）<br>**连续时间动力学 · 零阶保持离散化 · ODE–递推–卷积三位一体 · 多时间尺度初始化**
:::
:::

::: {.slide title="为什么多时间尺度记忆需要结构化衰减"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **三个数量级：** 语言横跨 10 词元的句法、200 词元的段落主题，以及 1,000 以上词元的实体延续。
- **零偏置下溢：** $\sigma(0) = 0.5$ 的门在 `float32` 中把 1,000 步的信号衰减成 $2^{-1000} = 0$。
- **结构化状态库：** 连续时间 SSM 给每个通道 $N$ 个衰减速率 $\lambda_n = -n$，并由对数均匀分布的步长 $\Delta$ 伸缩。
:::

::: {.col .fig .big}
@fig:ch12-mrnn-timescale-hierarchy
:::
:::
:::

::: {.slide title="连续时间线性状态空间模型（ODE 视角）"}
[连续时间动力学]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{h}'(t) = \mathbf{A}\,\mathbf{h}(t) + \mathbf{B}\,x(t), \qquad y(t) = \mathbf{C}\,\mathbf{h}(t) + D\,x(t)$$

- **指数稳定性：** 负实部 $\textrm{Re}(\lambda_n) < 0$ 保证齐次解 $e^{\lambda_n t}$ 平滑衰减而不爆炸。
- **四个算子：** 写入向量 $\mathbf{B}$、状态演化矩阵 $\mathbf{A} \in \mathbb{C}^{N \times N}$、读出 $\mathbf{C}$ 与跳跃 $D$。
:::

::: {.col .fig}
@fig:ch12-mrnn-continuous-ssm-block
:::
:::
:::

::: {.slide title="对角状态矩阵：每通道 N 个泄漏积分器"}
[对角结构]{.kicker}

::: {.cols .vc}
::: {.col}
$$h_n'(t) = \lambda_n\, h_n(t) + b_n\, x(t), \quad y(t) = \sum_{n=1}^{N} c_n\, h_n(t) + D\, x(t)$$

- **解耦的 $O(N)$ 状态库：** 对角的 $\mathbf{A} = \textrm{diag}(\lambda_1, \ldots, \lambda_N)$ 把 $O(N^2)$ 的矩阵 ODE 变成每通道 $N$ 个并行的标量泄漏积分器（总状态 $d \times N$）。
- **实与复对角：** 实速率 $\lambda_n = -e^{\theta_n}$ 给出平滑的衰减窗口；复速率则加入振荡。
:::

::: {.col .fig}
@fig:ch12-mrnn-diagonal-ode-bank
:::
:::
:::

::: {.slide title="经零阶保持（ZOH）的精确离散化"}
[从连续到离散]{.kicker}

::: {.cols .vc}
::: {.col}
$$h_t = \bar{a}\, h_{t-1} + \bar{b}\, x_t, \quad \bar{a} = e^{\Delta\lambda}, \quad \bar{b} = \frac{e^{\Delta\lambda} - 1}{\lambda}$$

- **零阶保持：** 在 $((t-1)\Delta, t\Delta]$ 上令 $x(\tau) \equiv x_t$ 保持不变，即可闭式积分该线性 ODE。
- **数值稳定性：** 通过 `expm1(dt * rate) / rate` 计算 $\bar{b}$，以避免 $\Delta|\lambda| \ll 1$ 时的消去。
:::

::: {.col .fig}
@fig:ch12-mrnn-zoh-step-hold
:::
:::
:::

::: {.slide title="步长 Δ 如同一个时间尺度伸缩门"}
[步长与更新门]{.kicker}

::: {.cols .vc}
::: {.col}
$$h_t = e^{-\Delta}\, h_{t-1} + (1 - e^{-\Delta})\, x_t, \qquad \tau_{1/2} = \frac{\ln 2}{\Delta|\lambda|}$$

- **精确凸混合（$\lambda = -1$）：** 离散化的 ZOH 与 GRU/`minGRU` 更新一致，保持门为 $\bar{a} = e^{-\Delta}$。
- **逆时间尺度定律：** 把 $\Delta$ 从 $1.0$ 缩到 $0.001$，将离散记忆半衰期从 $0.7$ 步拉伸到 $693$ 步。
:::

::: {.col .fig}
@fig:ch12-mrnn-delta-dilation-table
:::
:::
:::

::: {.slide title="因式分解的半衰期与 S4D 初始化带"}
[多时间尺度初始化]{.kicker}

::: {.cols .vc}
::: {.col}
- **因式分解的半衰期：** 当 $\lambda_n < 0$、通道步长 $\Delta_c > 0$ 时，状态 $(c, n)$ 的半衰期为：
  $$\tau_{1/2}(c, n) = \frac{\ln 2}{\Delta_c\, |\lambda_n|}$$
- **实值 S4D 初始化：** 令 $\lambda_n = -n$（$n = 1, \ldots, 16$，即 HiPPO Legendre 矩阵的对角，Gu 等人 2020），并在 $[0.001, 0.1]$ 上对数均匀地抽取 $\Delta_c$。
- **第 0 步的频谱：** 初始半衰期从 $\ln 2 / (0.1 \times 16) = \mathbf{0.43\text{ steps}}$ 一直跨到 $\ln 2 / (0.001 \times 1) = \mathbf{693\text{ steps}}$。
:::

::: {.col .fig}
![](../img/mdl-modernrnn-discretization.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="时不变 SSM 的卷积视角"}
[LTI 对偶性]{.kicker}

::: {.cols .vc}
::: {.col}
$$y_t = \sum_{k=0}^{t-1} K_k\, x_{t-k} + D\, x_t, \qquad K_k = \sum_{n=1}^{N} c_n\, \bar{a}_n^k\, \bar{b}_n$$

- **脉冲滤波器：** 当 $(\bar{a}_n, \bar{b}_n, c_n)$ 不随时间变化时，展开递推便得到长度为 $T$ 的因果滤波器 $\mathbf{K}$。
- **$O(T \log T)$ 的 FFT 训练：** 把 $\mathbf{X}$ 与 $\mathbf{K}$ 零填充到长度 $2T$，即可通过 `rfft` / `irfft` 并行求出全部 $T$ 个输出。
:::

::: {.col .fig}
@fig:ch12-mrnn-fft-conv-pipeline
:::
:::
:::

::: {.slide title="一个系统，三种视角：ODE、递推与卷积"}
[SSM 三位一体]{.kicker}

![](../img/mdl-modernrnn-ssm-views.svg){.nostretch width=82%}

| 表示 | 数学形式 | 在深度学习中的主要作用 |
| :--- | :--- | :--- |
| **1. 连续时间 ODE** | $\mathbf{h}'(t) = \mathbf{A}\mathbf{h}(t) + \mathbf{B}x(t)$ | 有原则的多时间尺度初始化（$\lambda_n, \Delta$）与分辨率不变性 |
| **2. 离散递推** | $\mathbf{h}_t = \bar{\mathbf{a}} \odot \mathbf{h}_{t-1} + \bar{\mathbf{b}} x_t$ | 快速的 $O(1)$ 状态、$O(dN)$ 工作量的自回归词元生成（`step`） |
| **3. 因果卷积** | $y = \mathbf{K} * x + D x$ | 经零填充到长度 $2T$ 的 FFT 实现 $O(Td\log T)$ 的并行 LTI 训练 |
:::

::: {.slide title="N 个实指数能逼近什么、不能逼近什么"}
[核的表达能力与病态程度]{.kicker}

$N$ 个单调实指数之和 $K_k = \sum_{n=1}^N c_n \bar{a}_n^k \bar{b}_n$（$\lambda_n = -n, \Delta = 0.05$）能在滞后 $k = 20$ 处出现峰值，从而读出一个过去的词元吗？我们用最小二乘把 $\mathbf{c} \in \mathbb{R}^N$ 拟合到滞后 20 处尖锐的**脉冲**与平滑的**高斯凸包**：

@!ssm-what-the-continuous-time-view-adds

::: {.d2l-note .warn}
**请看 `bump |c|`（$\mathbf{8 \times 10^{10}}$）：** 虽然 $N = 16$ 个实指数能在最小二乘意义下拟合滞后 20 的凸包（误差 $0.03$），但代价是读出权重的量级需达到 $\sim 10^{11}$，且正负交替、抵消到小数点后 $10$ 位。
:::
:::

::: {.slide title="陷阱：实指数基的病态性"}
[实值 SSM 为何只能平均时间窗]{.kicker}

::: {.cols .vc}
::: {.col}
- **Vandermonde 病态性：** 实模态 $e^{-n\Delta k}$ 单调衰减；要在 $k^*=20$ 处构造一个延迟凸包，需要用 $\|\mathbf{c}\|_\infty \sim 10^{11}$ 的权重去减去几乎共线的曲线。
- **共轭复速率（`S4D-Lin`）：** 加入虚部 $\lambda_m = -1/2 \pm i\pi m$ 后产生正交的阻尼余弦 $e^{-\Delta k/2}\cos(\omega_m \Delta k)$，它们只需 $O(1)$ 量级的权重就能拟合延迟脉冲。
:::

::: {.col .fig .big}
@fig:ch12-mrnn-real-vs-complex-basis
:::
:::
:::

::: {.slide title="实现 S4D：离散化、FFT 与逐步求值"}
[S4D 的代码结构]{.kicker}

`S4D` 用 `log_neg_rate`（$\lambda_n = -e^{\theta_n} < 0$）与 `log_dt`（$\Delta = e^\phi > 0$）来参数化，固定 $\mathbf{B} = \mathbf{1}$（因为 $K_k$ 中只出现 $b_n c_n$），并同时支持 FFT 训练与 $O(1)$ 状态的生成：

@-ssm-the-s4d-layer-2

- **LTI 训练中的内存优势：** FFT 路径对每批只构造一次 $(d, N, T)$ 的幂张量，而不必将四维的 $(B, T, d, N)$ 状态在整个序列上实例化。
:::

::: {.slide title="卷积、扫描与逐步求值的数值等价性"}
[S4D 层的验证]{.kicker}

我们的 `S4D` 模块保存 `log_neg_rate`（$\lambda_n = -e^{\theta_n} < 0$）、`log_dt`（$\Delta = e^{\phi} > 0$）、读出 `C` 与跳跃 `D`（固定 $\mathbf{B} = \mathbf{1}$，因为 $K_k$ 中只出现 $b_n c_n$）。在 $T = 50$ 上比较 FFT 的 `forward`、`linear_scan` 与逐词元的 `step`：

@!ssm-the-s4d-layer-4

::: {.d2l-note .rule}
三种求值算法所计算的数学函数完全相同，差别只在 `float32` 的舍入范围内（$\sim 10^{-7}$）。
:::
:::

::: {.slide title="在延迟回忆上分离时间尺度与架构"}
[受控消融实验设计]{.kicker}

::: {.cols .vc}
::: {.col}
- **2×2 实验矩阵：** 在延迟回忆（$T \in \{100, 1{,}000\}$）上，把架构（$N=1$ 的 `minGRU` 与 $N=16$ 的 `S4D`）与初始半衰期谱（$\le 7$ 步与 $693$ 步）交叉组合。
- **把 S4D 的时间尺度迁移到门：** 令 $b_c = -\log(e^{\Delta_c} - 1)$，即可使 `minGRU` 的初始门 $\sigma(b_c) = e^{-\Delta_c}$ 与 S4D 的对数均匀时间视野对齐。
:::

::: {.col .fig .big}
@fig:ch12-mrnn-recall-2x2-grid
:::
:::
:::

::: {.slide title="1,000 步延迟回忆：初始时间尺度决定成败"}
[长程回忆的结果]{.kicker}

在 $T = 100$ 与 $T = 1{,}000$ 时，两个随机种子上的测试准确率（随机水平 $= 0.125$）与训练后的最慢半衰期（$\ln 2 / \min(\Delta|\lambda_n|)$）：

@!ssm-long-range-recall-2

::: {.d2l-note .rule}
**对照组的地位发生了互换：** 在 $T = 1{,}000$ 时，以 S4D 时间尺度初始化的 `minGRU` 达到 **$1.00$ 的准确率**，而以短时间尺度（$\le 7$ 步）初始化的 `S4D` 则跌落到 **$0.12$（随机水平）**。
:::
:::

::: {.slide title="为何 7 步的初始半衰期在 100 步时成功、在 1000 步时失败"}
[浮点数决定的梯度视野]{.kicker}

请仔细看输出表的最后几行（`slowest half-life after training`）：

- **在 $T = 100$ 时（`S4D, short timescales` 成功）：** 最慢初始速率 $\Delta|\lambda_1| = 0.1$，信号经过 $99$ 个填充步后的初始衰减为 $e^{-0.1 \times 99} = e^{-9.9} \approx \mathbf{5 \times 10^{-5}}$。因为 $5 \times 10^{-5}$ 远高于 `float32` 的精度（$\sim 10^{-7}$），Adam 能收到非零梯度，把最慢半衰期从 **$7$ 步拉长到约 $100$–$200$ 步**。
- **在 $T = 1{,}000$ 时（`S4D, short timescales` 冻结）：** 经过 $999$ 步，初始衰减为 $e^{-0.1 \times 999} \approx \mathbf{4 \times 10^{-44}}$——`float32` 的梯度累加被完全下溢，因此最慢半衰期冻结在 **$7$ 步**。
:::

::: {.slide title="LTI 模型的盲点：对内容视而不见"}
[从 LTI 走向选择性]{.kicker}

为什么在 $1{,}000$ 步的 S4D 延迟回忆测试中，我们使用了*完全相同的空白填充符*（`blank_fillers=True`）？

- **固定的滞后权重：** 在时不变的卷积 $y_t = \sum_{k=0}^{t-1} K_k x_{t-k} + D x_t$ 中，权重 $K_k$ **只取决于距离 $k$**，而与词元 $x_{t-k}$ 本身无关。
- **无法忽略嘈杂的填充符或多变的滞后：** 如果关键词元出现在位置不可预测、且彼此不同的填充词元之间，那么任何固定的滤波器 $K_k$ 都会以固定权重把目标词元与填充噪声混在一起。

::: {.d2l-note}
**下一节（§{sec_mamba} 选择性状态空间模型）：** 让步长 $\boldsymbol{\Delta}_t$、写入向量 $\mathbf{B}_t$ 与读出向量 $\mathbf{C}_t$ 成为输入词元 $\mathbf{x}_t$ 的函数——把 S4D 的多时间尺度状态库与 `minGRU` 基于内容的门控结合起来。
:::
:::

::: {.slide title="概念检查：ZOH 离散化与 FFT 填充"}
[检查你的理解]{.kicker}

用下面三个问题检验你对连续时间状态空间模型的理解：

1. 对于速率为 $\lambda = -2$ 的连续时间状态，在零阶保持下，多大的步长 $\Delta$ 能给出 $500$ 个词元步的离散半衰期？
2. 为什么 `S4D.forward` 在调用 `rfft` 与 `irfft` 之前，要把输入序列 $\mathbf{X}$ 与核 $\mathbf{K}$ 都从长度 $T$ 填充到长度 $2T$？
3. 如何把 S4D 的初始衰减谱 $\bar{a} = e^{-\Delta}$（$\Delta \in [0.001, 0.1]$）迁移到标准 sigmoid 门 $\sigma(b)$ 的更新门偏置 $b$ 上？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. $\tau_{1/2} = \ln 2 / (\Delta|\lambda|) = 500 \implies \Delta = \ln 2 / (2 \times 500) \approx \mathbf{0.000693}$。
2. DFT 频域中的乘法计算的是周期为 $N_{\text{FFT}}$ 的**循环卷积**；若零填充不足 $2T - 1$（向上取整为 $2T$），$t \approx T$ 处的晚到词元就会回绕，并破坏 $t \approx 0$ 处的早期输出（破坏因果性）。
3. 解 $\sigma(b) = 1/(1 + e^{-b}) = e^{-\Delta} \implies e^{-b} = e^\Delta - 1 \implies \mathbf{b = -\log(e^\Delta - 1)}$——即用 `-log(expm1(dt))` 计算。
:::
:::

::: {.slide title="小结：结构化状态空间模型（S4D）"}
[要点回顾]{.kicker}

| 概念 / 组件 | 数学形式 | 实际与系统层面的作用 |
| :--- | :--- | :--- |
| **对角 ODE 状态库** | $h_n'(t) = \lambda_n h_n(t) + x(t)$，$\lambda_n = -e^{\theta_n} < 0$ | 每通道 $N$ 个独立速率；状态与每步计算量均为 $O(dN)$ |
| **零阶保持（ZOH）** | $\bar{a}_n = e^{\Delta \lambda_n}$，$\bar{b}_n = (e^{\Delta \lambda_n} - 1)/\lambda_n$ | 对步长 $\Delta$ 上分段常数输入的精确离散递推 |
| **因式分解的半衰期** | $\tau_{1/2} = \ln 2 / (\Delta|\lambda_n|)$ | 速率 $\lambda_n = -n$ 把各状态分开；$\Delta \in [10^{-3}, 10^{-1}]$ 把半衰期伸缩到 $693$ 步 |
| **卷积对偶性** | $K_k = \sum_{n=1}^N c_n \bar{a}_n^k \bar{b}_n$，$y = \mathbf{K} * x + D x$ | 零填充到长度 $2T$ 的 FFT 以 $O(Td\log T)$ 完成 LTI 训练的前向计算 |
| **实速率与复速率** | $\lambda_n \in \mathbb{R}_-$ 与 $\lambda_n = -\alpha + i\omega$ | 实速率形成平滑的时间窗平均；复速率能拟合尖锐的延迟脉冲 |
| **LTI 的局限** | 固定的滞后权重 $K_k$，与 $x_{t-k}$ 无关 | 能解决 $1{,}000$ 步的固定滞后回忆，但目标位置变化时失效（§{sec_mamba}） |
:::
