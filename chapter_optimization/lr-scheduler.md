# 调度
:label:`sec_scheduler`

在前面的章节中，我们在整个训练过程中将学习率 $\eta$ 保持为常数——并两次观察到固定步长为何次优。在小批量 SGD（:numref:`sec_sgd`）下，常数学习率会把迭代点困在一个方差为 $O(\eta\sigma^2 / \lambda)$ 的驻定噪声球中：减小 $\eta$ 会使噪声下界减半，但达到该下界所需的瞬态步数却翻倍。在 AdamW（:numref:`sec_adam`）和 Muon（:numref:`sec_muon`）这类归一化优化器中，即使梯度趋于零，更新幅度仍保持为 $O(\eta)$，使得迭代点在降低 $\eta$ 之前无法稳定在极小值处。

现代训练配方用一个随步数 $t = 0, \ldots, T-1$ 变化的**学习率调度** $\eta_t$ 来解决这一权衡。几乎所有当代调度都结合了两个阶段：先是从零到峰值学习率 $\eta_0$ 的初始 **warmup**（预热）爬升，随后是趋向零的 **decay**（衰减）阶段。在本节中，我们首先以两个量来分析噪声二次谷上的学习率衰减——**累积学习率预算** $B_T = \sum_{t=0}^{T-1}\eta_t$ 和**终端学习率** $\eta_T$。然后我们在 `TinyLM` 上比较常数、余弦以及 warmup–stable–decay（WSD）调度，说明线性预热为何能防止高峰值学习率下的早期步不稳定，并展示如何从常数速率高原上分支出短衰减阶段，从而在多个训练时域上产出有竞争力的检查点。

```{.python .input #lr-scheduler-a-testbed-1}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #lr-scheduler-a-testbed-1}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #lr-scheduler-schedules-1}
%%tab pytorch
import copy
import random
```

## 噪声谷上的学习率衰减
:label:`subsec_scheduler-valley`

考虑二次谷的某个坐标，其曲率 $\lambda > 0$，梯度噪声 $\xi_t$ 均值为零、方差 $\sigma^2$，在时变步长 $\eta_t$ 下：

$$x_{t+1} = (1 - \eta_t \lambda)\, x_t - \eta_t\, \xi_t.$$

经过 $t$ 步后，确定性均值收缩为 $\prod_{s < t}(1 - \eta_s\lambda) \approx e^{-\lambda B_t}$，其中

$$B_t = \sum_{s=0}^{t-1} \eta_s$$

是**累积学习率预算**（即到步 $t$ 为止学习率曲线下方的面积）。只要 $\eta_t$ 在局部弛豫窗口 $1/(\eta_t\lambda)$ 内变化缓慢，方差就会跟踪瞬时噪声球 $\eta_t\sigma^2 / (2\lambda)$，从而得到均方误差分解

$$\mathbb{E}\big[x_t^2\big] \approx e^{-2\lambda B_t}\, x_0^2 + \frac{\eta_t\, \sigma^2}{2\lambda}.$$
:eqlabel:`eq_scheduler-bias-noise`

等式 :eqref:`eq_scheduler-bias-noise` 突出了任何有限时域 $T$ 步调度都必须满足的两个要求：

1. **足够的累积预算 $B_T$：** 总预算 $B_T = \sum_{t=0}^{T-1}\eta_t$ 必须足够大，使初始偏差 $e^{-2\lambda_{\min} B_T} x_0^2$ 在最平坦的方向上消失。
2. **小的终端学习率 $\eta_T$ 且仍有足够的剩余预算：** 终端速率 $\eta_T$ 必须衰减得足够慢，使得中间步 $s$ 注入的噪声能被剩余预算 $R_s = \sum_{u=s}^{T-1}\eta_u \gtrsim 1/\lambda_{\min}$ 压缩。

三种经典的参数调度族是分段常数（阶梯）衰减、指数衰减和多项式衰减：

$$
\begin{aligned}
\eta_t &= \eta_i \quad \textrm{for } t_i \leq t < t_{i+1} && \textrm{(piecewise constant)}, \\
\eta_t &= \eta_0\, \gamma^t && \textrm{(exponential)}, \\
\eta_t &= \eta_0\, (1 + t/\tau)^{-\alpha} && \textrm{(polynomial)},
\end{aligned}
$$
:eqlabel:`eq_scheduler-classical`

衰减因子 $\gamma \in (0, 1)$，时间尺度 $\tau > 0$，指数 $\alpha > 0$。在谷 $f(\mathbf{x}) = 0.1 x_1^2 + 2 x_2^2$ 上模拟 $1{,}000$ 次独立 SGD 运行、共 $T = 3{,}000$ 步，展示了累积预算 $B_T$ 和终端速率 $\eta_T$ 如何支配收敛——以及过快的指数衰减为何会冻结噪声：

```{.python .input #lr-scheduler-four-schedules-on-the-valley}
%%tab pytorch, jax
def sgd_valley(schedule, num_steps=3000, num_runs=1000):
    """Mean squared distance to the minimum of SGD runs on the valley."""
    rng = np.random.default_rng()
    h = np.array(d2l.VALLEY_CURVATURES)  # Curvatures along x1 and x2
    x = np.tile([-5.0, -2.0], (num_runs, 1))
    dist = []
    for t in range(num_steps):
        x = x - schedule(t) * (h * x + rng.normal(size=x.shape))
        dist.append((x ** 2).sum(axis=1).mean())
    return dist

valley_schedules = {
    'constant': lambda t: 0.1,
    'exponential': lambda t: 0.4 * 0.98 ** t,
    'polynomial 1/2': lambda t: 0.4 / (1 + t / 25) ** 0.5,
    'polynomial 1': lambda t: 0.4 / (1 + t / 25)}
dists = {}
for name, schedule in valley_schedules.items():
    dists[name] = sgd_valley(schedule)
    budget = sum(schedule(t) for t in range(3000))
    print(f'{name:15s} budget {budget:6.1f}, final rate {schedule(2999):.2g}, '
          f'mean squared distance {dists[name][-1]:.3f}')
d2l.plot(np.arange(1, 3001), list(dists.values()), 'step',
         'mean squared distance', legend=list(dists), xscale='log',
         yscale='log')
```

常数速率（$\eta = 0.1$）停在它的驻定噪声球上（$0.25 + 0.016 \approx 0.27$）。多项式衰减 $\alpha = 1/2$（$\eta_T \approx 0.036$）和 $\alpha = 1$（$\eta_T \approx 0.0033$）分别按 :eqref:`eq_scheduler-bias-noise` 下降到 $0.09\text{--}0.10$ 和 $0.011\text{--}0.012$。相比之下，指数衰减（$\gamma = 0.98$）的终端速率为 $10^{-27}$，却冻结在均方误差 $0.12\text{--}0.13$：因为它在步 $s$ 之后的剩余预算只有 $R_s \approx \eta_s / (1-\gamma) = 50\eta_s$，一旦 $\eta_s \lesssim 0.1$（$R_s \lambda_1 \lesssim 1$），注入的噪声就再也无法被压缩掉，留下冻结的方差 $(1-\gamma)\sigma^2 / (4\lambda_1^2) = 0.125$（练习 :exref:`ex_scheduler-frozen-noise`）。

## 语言模型上的衰减形状
:label:`subsec_scheduler-decay-shapes`

在固定的步数预算 $T$ 上，两种衰减剖面主导了现代深度学习：

* **余弦衰减** :cite:`Loshchilov.Hutter.2016`，从 $t = 0$ 处的峰值速率 $\eta_0$ 走半余弦波到 $t = T$ 处的终端速率 $\eta_T$：
  $$
  \eta_t = \eta_T + \frac{\eta_0 - \eta_T}{2}\left(1 + \cos\frac{\pi t}{T}\right).
  $$
  :eqlabel:`eq_scheduler-cosine`
  当 $\eta_T = 0$ 时，余弦衰减的累积预算为 $B_T = \frac{1}{2}\eta_0 T$（只有常数速率 $\eta_0$ 的一半预算）。
* **稳定后衰减（后期线性衰减）**，在步 $t_{\text{decay}}$（此处为 $0.8\,T = 1{,}600$）之前保持峰值速率 $\eta_0$ 不变，然后在训练最后 $20\%$ 内线性衰减到 $0$，保留了常数速率预算的 $90\%$（$B_T = 0.9\,\eta_0 T$），同时仍以 $\eta_T = 0$ 结束。

为了用 `TinyLM`（AdamW，$\lambda = 0$）比较常数、余弦和稳定后衰减调度（$\eta_0 = 3 \times 10^{-3}$，$T = 2{,}000$），我们先加载 `WikiText103`，并定义模型构造器 `tiny_lm(seed)` 与带调度的优化器包装器 `adamw(model, schedule)`：

```{.python .input #lr-scheduler-language-model-1}
%%tab pytorch
data = d2l.WikiText103(batch_size=64, num_steps=64)
new_seed = lambda: random.getrandbits(31)

def tiny_lm(seed):
    torch.manual_seed(seed)  # The initialization and the minibatch order
    return d2l.TinyLM(len(data.vocab)).to(d2l.try_gpu())

class Scheduled:
    """An optimizer whose learning rate at step t is schedule(t)."""
    def __init__(self, optimizer, schedule, start=0):
        self.optimizer = optimizer  # Its rate is 1, which LambdaLR multiplies
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, schedule, last_epoch=start - 1)

    def step(self):
        self.optimizer.step()
        self.scheduler.step()

    def zero_grad(self):
        self.optimizer.zero_grad()

def adamw(model, schedule):
    """AdamW without weight decay at the learning rate schedule(t)."""
    return Scheduled(torch.optim.AdamW(model.parameters(), lr=1.0,
                                       weight_decay=0), schedule)
```

```{.python .input #lr-scheduler-language-model-1}
%%tab jax
data = d2l.WikiText103(batch_size=64, num_steps=64)
new_seed = d2l.get_seed

def tiny_lm(seed):
    return d2l.TinyLM(len(data.vocab), rngs=nnx.Rngs(seed))

def adamw(model, schedule):
    """AdamW without weight decay at the learning rate schedule(t)."""
    return nnx.Optimizer(model, optax.adamw(schedule, weight_decay=0),
                         wrt=nnx.Param)
```

接下来我们定义调度函数 `constant`、`cosine` 和 `stable_decay`（在 `decay_start=1600` 之前保持 $\eta_0$，然后在 $T = 2{,}000$ 处线性衰减到零），以及线性爬升包装器 `warmup`：

```{.python .input #lr-scheduler-language-model-2}
%%tab pytorch
def constant(t, eta=3e-3):
    return eta

def cosine(t, eta=3e-3, T=2000):
    return eta * (1 + math.cos(math.pi * t / T)) / 2

def stable_decay(t, eta=3e-3, decay_start=1600, T=2000):
    """eta until decay_start, then a linear decay to zero at step T."""
    return eta * min(1, (T - t) / (T - decay_start))

def warmup(schedule, num_steps):
    """schedule, ramped up linearly over its first num_steps steps."""
    return lambda t: min(1, (t + 1) / num_steps) * schedule(t)
```

```{.python .input #lr-scheduler-language-model-2}
%%tab jax
def constant(t, eta=3e-3):
    return eta

def cosine(t, eta=3e-3, T=2000):
    return eta * (1 + jnp.cos(jnp.pi * t / T)) / 2

def stable_decay(t, eta=3e-3, decay_start=1600, T=2000):
    """eta until decay_start, then a linear decay to zero at step T."""
    return eta * jnp.minimum(1, (T - t) / (T - decay_start))

def warmup(schedule, num_steps):
    """schedule, ramped up linearly over its first num_steps steps."""
    return lambda t: jnp.minimum(1, (t + 1) / num_steps) * schedule(t)
```

现在我们在两个种子下分别按三种衰减剖面训练 `TinyLM`，记录累积预算 $B_T$ 以及步 $1{,}500$（后期衰减开始前）和步 $2{,}000$ 的验证损失：

```{.python .input #lr-scheduler-decay-on-a-language-model-1}
%%tab pytorch, jax
schedules = {'constant': constant, 'cosine': cosine,
             'stable, then decay': stable_decay}
val_loss = lambda model: math.log(d2l.lm_perplexity(model,
                                                    data.val_dataloader()))
seeds, curves = [new_seed(), new_seed()], {}
print(f'{"schedule":<20}{"budget":>7}  validation loss at step 1500, 2000')
for name, schedule in schedules.items():
    at_1500, at_2000 = [], []
    for seed in seeds:
        model = tiny_lm(seed)
        optimizer = adamw(model, schedule)
        losses = d2l.train_steps(model, data, optimizer, 1500)
        at_1500.append(val_loss(model))
        losses += d2l.train_steps(model, data, optimizer, 500)
        at_2000.append(val_loss(model))
    curves[name] = d2l.smooth(losses)
    budget = sum(float(schedule(t)) for t in range(2000))
    print(f'{name:<20}{budget:7.2f}  ', ' '.join(f'{v:.3f}' for v in at_1500),
          '  ', ' '.join(f'{v:.3f}' for v in at_2000))
d2l.plot(list(range(25, 2001, 25)), list(curves.values()), 'step',
         'training loss', legend=list(curves), xlim=[500, 2000],
         ylim=[1.45, 1.95])
```

在步 $1{,}500$ 处，余弦衰减领先，因为其学习率已降到峰值的 $15\%$，从而抑制了高频振荡。然而在步 $1{,}600$ 到 $2{,}000$ 之间，当 `stable_decay` 将 $\eta_t$ 线性降到 $0$ 时，其损失骤降约 $\sim 0.10$ nats——比常数调度低 $0.05\text{--}0.06$ nats，比余弦衰减领先约 $\sim 0.05$ nats，而后者只有一半的累积行进预算（$B_T = 3.0$ vs. $5.4$）。请注意，在学习率衰减完成之前比较检查点，可能反转真实的训练末段排名 :cite:`Wen.Hall.Ma.ea.2025`。

## 学习率预热
:label:`subsec_scheduler-warmup`

当衰减在训练结束时把迭代点稳定在极小值处时，**学习率预热**通过在 $W$ 步（通常为 $T$ 的 $1\%\text{--}5\%$）内将 $\eta_t$ 从 $0$ 线性爬升到 $\eta_0$，来稳定开头的几步。

为什么需要预热？首先，在 Adam（:numref:`sec_adam`）下，第 $1$ 步基于单个小批量就把每个坐标移动 $\pm\eta_0$，此时动量平均 $\mathbf{m}_t$ 与二阶矩平均 $\mathbf{v}_t$ 尚未积累多批统计。在 `TinyLM` 上，初始线性权重矩阵有 $\text{RMS}(\mathbf{W}_0) \approx 0.045$，以 $\eta_0 = 0.03$ 冷启动会使每个权重在第 $1$ 步改变其初始幅度的约 $67\%$，破坏初始化并使训练停滞在 $2.8$ nats 附近。其次，如 :numref:`subsec_gd-edge-of-stability` 所示，逐步提高 $\eta_t$ 会渐进地降低锐度上限（梯度下降为 $2/\eta_t$，Adam 的预条件锐度上约为 $38/\eta_t$），引导网络进入能容忍峰值学习率的平坦区域 :cite:`Goyal.Dollar.Girshick.ea.2017,Kalra.Barkeshli.2024`。

加上 $20$ 步线性爬升（`warmup(peak, 20)`，仅占 $2{,}000$ 步运行的 $1\%$）把初始相对权重变化限制在约 $10\%$，拯救了 $\eta_0 = 0.03$ 下的训练，使最终验证损失降低约整整一个 nat。要测量逐步权重变化，`linear_weights` 抽取 `TinyLM` 的二维非嵌入权重矩阵：

```{.python .input #lr-scheduler-cold-and-ramped-1}
%%tab pytorch
def linear_weights(model):
    return [p.detach().clone() for name, p in model.named_parameters()
            if p.ndim == 2 and 'emb' not in name]
```

```{.python .input #lr-scheduler-cold-and-ramped-1}
%%tab jax
def linear_weights(model):
    params = nnx.to_flat_state(nnx.state(model, nnx.Param))
    return [p[...] for path, p in params
            if p.ndim == 2 and 'emb' not in str(path)]
```

使用 `relative_change` 计算步 $1, 5, 20,$ 和 $100$ 处的 $\|\Delta\mathbf{W}\|_{\text{RMS}} / \|\mathbf{W}\|_{\text{RMS}}$，我们在 $2{,}000$ 步内比较 $\eta_0 = 0.03$ 的冷启动与 $20$ 步线性预热：

```{.python .input #lr-scheduler-cold-and-ramped-2}
%%tab pytorch, jax
def relative_change(old, new):
    """RMS change of a list of weight matrices relative to their RMS."""
    return math.sqrt(float(sum(((n - o) ** 2).sum() for o, n in zip(old, new))
                           / sum((o ** 2).sum() for o in old)))

peak = lambda t: constant(t, eta=3e-2)
seed = new_seed()
print('step size / weight size at steps 1, 5, 20, 100; final loss')
for name, schedule in [('cold start', peak),
                       ('20-step ramp', warmup(peak, 20))]:
    model = tiny_lm(seed)
    optimizer = adamw(model, schedule)
    losses, sizes = [], []
    for step in range(1, 101):
        before = linear_weights(model)
        losses += d2l.train_steps(model, data, optimizer, 1)
        if step in (1, 5, 20, 100):
            sizes.append(relative_change(before, linear_weights(model)))
    losses += d2l.train_steps(model, data, optimizer, 1900)
    print(f'{name:<14}', ' '.join(f'{s:.2f}' for s in sizes),
          f'  training {d2l.final_loss(losses):.3f},',
          f'validation {val_loss(model):.3f}')
```

## 预热–稳定–衰减（WSD）与检查点分支

余弦衰减 :eqref:`eq_scheduler-cosine` 要求在步 $1$ 之前固定总步数时域 $T$：中间检查点仍处于偏高的学习率，而超过 $T$ 继续训练需要重新开始或拼接调度。将短预热与常数峰值速率高原及短的最终衰减相结合，就得到**预热–稳定–衰减（WSD）**调度 :cite:`Hu.Tu.Han.ea.2024,Hagele.Bakouch.Kosson.ea.2024`。

几何上，:citet:`Wen.Li.Wang.ea.2024` 通过**河谷**地形（:numref:`fig_opt_river_valley`）来刻画 WSD 的轨迹：在高速率高原上，迭代点在陡峭的横向谷壁间振荡，同时沿平坦的纵向河谷床快速下行；短的最终衰减抑制横向振荡（其曲率 $\lambda_{\text{steep}}$ 很大，因此只需很小的剩余预算 $R \gtrsim 1/\lambda_{\text{steep}}$），并把迭代点直接落在谷底。

![预热–稳定–衰减（WSD）的河谷几何：高常数高原使快速沿下游前进、在陡峭横向谷壁间振荡，短衰减分支迅速收敛到谷底。](../img/mdl-opt-river-valley.svg)
:label:`fig_opt_river_valley`

### 从高原上分支
:label:`subsec_scheduler-branching`

因为高原阶段不依赖目标时域 $T$，我们可以维护单个连续的高原运行，并从任意检查点**分支**出短线性冷却（$250$ 步）。首先，`branch(model, optimizer, schedule)` 同时克隆模型权重和 AdamW 的矩缓冲 $(\mathbf{m}_t, \mathbf{v}_t)$，以便在冷却调度 `schedule` 下继续：

```{.python .input #lr-scheduler-branching-1}
%%tab pytorch
def branch(model, optimizer, schedule):
    """Copies of model and optimizer that continue under schedule."""
    model, adam = copy.deepcopy((model, optimizer.optimizer))  # With moments
    return model, Scheduled(adam, schedule, optimizer.scheduler.last_epoch)
```

```{.python .input #lr-scheduler-branching-1}
%%tab jax
def branch(model, optimizer, schedule):
    """Copies of model and optimizer that continue under schedule."""
    model = nnx.clone(model)
    twin = adamw(model, schedule)
    nnx.update(twin, nnx.clone(nnx.state(optimizer)))  # Moments, step count
    return model, twin
```

现在我们在 `TinyLM` 上运行 $2{,}000$ 步常数速率高原，在步 $500, 1{,}000,$ 和 $1{,}500$ 分支出 $250$ 步线性衰减分支，并将步 $1{,}000 \to 1{,}250$ 的分支与从零规划的专用 $1{,}250$ 步运行比较：

```{.python .input #lr-scheduler-branching-2}
%%tab pytorch, jax
seed = new_seed()  # The planned run below starts from the same weights
model = tiny_lm(seed)
optimizer = adamw(model, constant)
plateau, branched = {}, {}
for step in range(250, 2001, 250):
    d2l.train_steps(model, data, optimizer, 250)
    plateau[step] = val_loss(model)
    if step in (500, 1000, 1500):  # A 250-step decay on a copy
        decay = lambda t, s=step: stable_decay(t, decay_start=s, T=s + 250)
        twin, twin_optimizer = branch(model, optimizer, decay)
        d2l.train_steps(twin, data, twin_optimizer, 250)
        branched[step + 250] = val_loss(twin)
planned = tiny_lm(seed)  # Decays from step 1000 to 1250 by design
d2l.train_steps(planned, data, adamw(planned, lambda t: stable_decay(
    t, decay_start=1000, T=1250)), 1250)
print('step  plateau  branch')
for step, v in branched.items():
    print(f'{step:>4} {plateau[step]:8.3f} {v:7.3f}')
planned_loss = val_loss(planned)
print(f'planned run of 1250 steps: {planned_loss:.3f}')
d2l.plot([list(plateau), [1250]] + [[s - 250, s] for s in branched],
         [list(plateau.values()), [planned_loss]] +
         [[plateau[s - 250], v] for s, v in branched.items()],
         'step', 'validation loss', legend=['plateau', 'planned', 'branches'],
         fmts=('-', 'ko', 'r--', 'r--', 'r--'))
```

每个分支冷却都使验证损失急剧低于继续运行的高原（步 $1{,}250$ 和 $1{,}750$ 处低 $0.05\text{--}0.06$ nats），且步 $1{,}000 \to 1{,}250$ 的分支与从零规划的专用 $1{,}250$ 步运行相当——在总共 $2{,}250$ 步内（而非 $3{,}750$ 步）给出三个训练时域上的完成模型。

## 总结

学习率调度 $\eta_t$ 由其**累积学习率预算** $B_T = \sum_{t=0}^{T-1}\eta_t$（决定迭代点沿平坦方向行进多远）和**终端学习率** $\eta_T$（在剩余预算 $R_s \gtrsim 1/\lambda$ 衰减得足够慢以抑制先前噪声的条件下，决定最终噪声下界）支配。在 `TinyLM` 上，在训练结束时把学习率衰减到零，消除了常数速率 AdamW 的 $O(\eta)$ 步抖动，并把验证损失降低 $0.05\text{--}0.06$ nats。**线性预热**在前 $1\%\text{--}5\%$ 步内防止 $(\mathbf{m}_t, \mathbf{v}_t)$ 稳定之前出现过大的初始 Adam 跳跃，并把轨迹引导到锐度上限之下。最后，**预热–稳定–衰减（WSD）**在预热后保持 $\eta_0$ 常数，仅在最后 $10\%\text{--}20\%$ 步衰减，保留约 $90\%$ 的行进预算，并允许从任意中间检查点分支出短冷却分支。

## 练习

1. [code] **指数衰减下的冻结噪声。** 在 $\eta_s = \eta_0\gamma^s$、剩余预算 $R_s \approx \eta_s/(1-\gamma)$ 下，对 $\sum_{s} \eta_s^2 \sigma^2 e^{-2\lambda R_s}$ 积分，说明当 $2\lambda\eta_0 \gg 1-\gamma$ 时沿曲率 $\lambda$ 的渐近冻结方差是 $(1-\gamma)\sigma^2 / (4\lambda^2)$。用 `sgd_valley` 对 $\gamma \in \{0.98, 0.99, 0.995\}$ 验证该预测。
   :exlabel:`ex_scheduler-frozen-noise`

1. [code] **分段常数阶梯衰减。** 用 :eqref:`eq_scheduler-bias-noise` 设计在 `sgd_valley` 上 $3{,}000$ 步的 $3$ 阶段分段常数调度，并将其最终均方距离与 $\alpha = 1$ 多项式衰减（约 $0.01$）比较。
   :exlabel:`ex_scheduler-step-decay`

1. [code] **累积预算 $B_T$ 与终端速率 $\eta_T$ 相同的调度。** ● 在 `sgd_valley`（$\eta_0 = 0.4, T = 3{,}000$）上比较全时域线性衰减 $\eta_t = \eta_0(1 - t/T)$ 与 $\eta_T = 0$ 的余弦衰减 :eqref:`eq_scheduler-cosine`（两者都有 $B_T = \eta_0 T / 2$ 和 $\eta_T = 0$），并说明为何余弦衰减结束时终端距离更低——比较它们在 $t \approx T$ 附近的剩余预算 $R_t$。
   :exlabel:`ex_scheduler-same-two-numbers`

1. [code] **预热时长与可容忍的最大峰值速率。** ● 在 `TinyLM` 上，$\eta_0 = 0.03$ 时把线性预热长度在 $W \in \{2, 5, 10, 20, 50\}$ 步间变化，把最小稳定预热与 Adam 的一阶矩窗口 $1/(1-\beta_1) = 10$ 比较，并求出 $20$ 步预热能把最大可训练峰值学习率 $\eta_0$ 提高多少。
   :exlabel:`ex_scheduler-warmup-length`

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/1080)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/1081)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §9.7]{.kicker}

学习率调度：预热、余弦衰减与 WSD<br>**累积预算 B_T & 终端速率 η_T · 冻结噪声 · 线性预热 · 余弦衰减 · 预热–稳定–衰减与分支**
:::
:::

::: {.slide title="为什么学习率要早升晚降"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **开头风险（$t = 1..W$）：** 在冷启动 AdamW 下，第 $1$ 步基于单个带噪小批量就把每个坐标移动 $\pm\eta_0$，此时 $(\mathbf{m}_t, \mathbf{v}_t)$ 尚未填满、也未进入平坦盆地（$\lambda_{\max} \le 2/\eta_0$）。
- **末端风险（$t \to T$）：** 常数 $\eta_0$ 把 SGD 困在噪声球 $\frac{\eta\sigma^2}{2\lambda b}$ 中，并迫使 AdamW/Muon 持续走 $O(\eta_0)$ 步。
- **调度对策：** 线性爬升 $0 \to \eta_0$，保持高行进高原 $B_T$，衰减 $\eta_T \to 0$。
:::

::: {.col .fig .big}
@fig:ch09-opt-sched-early-late
:::
:::
:::

::: {.slide title="调度 $\eta_t$ 下的偏差–方差分解"}
[噪声谷上的解析模型]{.kicker}

::: {.cols .vc}
::: {.col}
- **时变噪声二次递归：**
  $$\mathbb{E}\big[x_t^2\big] \approx \underbrace{e^{-2\lambda B_t}\,x_0^2}_{\text{行进项}} + \underbrace{\frac{\eta_t\,\sigma^2}{2\lambda}}_{\text{噪声球}}, \quad B_t = \sum_{s=0}^{t-1} \eta_s$$
- **累积预算 $B_T = \sum_{t<T} \eta_t$：** 学习率曲线下方的面积以 $e^{-2\lambda B_T}$ 指数级消除初始偏差。
- **终端速率 $\eta_T$：** 只要 $\eta_t$ 衰减得足够慢（$R_s \gtrsim 1/\lambda_{\min}$），就决定最终噪声下界 $\frac{\eta_T\sigma^2}{2\lambda}$。
:::

::: {.col .fig}
@fig:ch09-opt-sched-budget-vs-floor
:::
:::
:::

::: {.slide title="经典参数衰减族及其预算"}
[谷上的四种调度]{.kicker}

::: {.cols .vc}
::: {.col}
- 在 $T = 3{,}000$ 步噪声谷步数上比较四种调度（$\lambda_1 = 0.2, \lambda_2 = 4.0, \sigma^2 = 1$）：
  - **常数（$\eta_t = 0.1$）：** 巨大预算（$B = 300$），停在驻定噪声球（$\approx 0.27\text{--}0.29$）。
  - **多项式 $\alpha = 1/2$ 与 $\alpha = 1$：** 预算 $200.2$ 和 $48.2$；干净地跟踪瞬时噪声球降到 $\approx 0.09\text{--}0.10$ 和 $\approx 0.011\text{--}0.012$。
  - **指数（$0.4 \times 0.98^t$）：** 有限预算 $B_\infty = 20$ 消除了 $x_0$，尽管 $\eta_T \approx 10^{-27}$，却**冻结在方差 $0.125$**。
:::

::: {.col .fig .big}
@fig:ch09-opt-sched-classical-families
:::
:::
:::

::: {.slide title="1{,}000 次谷运行：为何指数衰减会冻结"}
[经验验证]{.kicker}

::: {.cols .vc}
::: {.col}
- 在 $T = 3{,}000$ 步上对 $1{,}000$ 条独立噪声谷轨迹取平均：
  - **常数（$\eta = 0.1$）：** 停在驻定噪声球（$\approx 0.27\text{--}0.29$）。
  - **多项式 $\alpha = 1/2$ 与 $\alpha = 1$：** 分别干净地跟踪瞬时噪声球降到 $0.09\text{--}0.10$ 和 $0.011\text{--}0.012$。
  - **指数（$\gamma = 0.98$）：** 尽管达到 $\eta_T \approx 10^{-27}$，迭代点从步 $250$ 起**冻结在与极小值均方距离 $0.12\text{--}0.13$ 处**。
:::

::: {.col .fig .narrow}
@!lr-scheduler-four-schedules-on-the-valley[out=2]
:::
:::

@!lr-scheduler-four-schedules-on-the-valley[out=1]
:::

::: {.slide title="噪声只能被尚未到来的预算（$R_s$）消除"}
[冻结噪声机制]{.kicker}

::: {.cols .vc}
::: {.col}
- **步 $s$ 之后的剩余预算（$R_s = \sum_{u > s} \eta_u$）：**
  $$\mathbb{E}\big[x_T^2\big] \approx e^{-2\lambda B_T}x_0^2 + \sigma^2 \sum_{s=0}^{T-1} \eta_s^2\,e^{-2\lambda R_s}$$
- **几何尾部饥饿：** 在 $\eta_s = \eta_0\gamma^s$ 下，$R_s \approx \frac{\eta_s}{1-\gamma}$。一旦 $\eta_s < \frac{1-\gamma}{2\lambda_1} = 0.05$，就有 $2\lambda_1 R_s < 1$，其后所有压缩停止。
- **精确冻结方差：** $\mathbb{E}[x_\infty^2]_{\text{exp}} \approx \frac{(1-\gamma)\sigma^2}{4\lambda^2} = 0.125$。
:::

::: {.col .fig}
@fig:ch09-opt-sched-remaining-budget
:::
:::
:::

::: {.slide title="现代有限时域调度形状"}
[常数、余弦与后期衰减]{.kicker}

::: {.cols .vc}
::: {.col}
在 $T = 2{,}000$ 步的固定预算、峰值学习率 $\eta_0 = 3 \times 10^{-3}$ 下，我们比较三种有限时域剖面：

- **1. 常数（$\eta_t = \eta_0$）：** 矩形面积 $B_T = \eta_0 T = 6.0$，终端速率 $\eta_T = 3 \times 10^{-3}$。
- **2. 余弦衰减（Loshchilov & Hutter, 2016）：**
  $$\eta_t = \frac{\eta_0}{2}\left(1 + \cos\frac{\pi t}{T}\right)$$
  对称半波，**预算减半**（$B_T = 0.5\,\eta_0 T = 3.0$）且 $\eta_T = 0$。
- **3. 稳定后衰减（后期线性衰减）：** 在 $t_{\text{decay}} = 0.8\,T = 1{,}600$ 之前保持 $\eta_0$，然后线性衰减到 $0$（**$90\%$ 预算 $B_T = 5.4$**，$\eta_T = 0$）。
:::

::: {.col .fig}
@-lr-scheduler-language-model-2
:::
:::
:::

::: {.slide title="在 TinyLM 上评估衰减形状"}
[步 $1{,}500$ vs. 步 $2{,}000$]{.kicker}

::: {.cols .vc}
::: {.col}
- 用 AdamW（$\lambda = 0$）训练 `TinyLM`（两个种子），并在步 $1{,}500$ 和步 $2{,}000$ 评估验证损失：
  - **在步 $1{,}500$（后期衰减开始前）：** 余弦衰减领先（$1.58\text{--}1.59$ vs. $1.61$），因为 $\eta_{1500}$ 已降到 $\eta_0$ 的 $15\%$，抑制了步噪声。
  - **在步 $2{,}000$（后期衰减完成后）：** 在步 $1{,}600$ 到 $2{,}000$ 之间，`stable_decay` 骤降 **$\sim 0.10$ nats** 到 **$1.51$ nats**，比常数运行低 $0.05\text{--}0.06$ nats，比余弦衰减低 $\sim 0.05$ nats。
:::

::: {.col .fig .narrow}
@!lr-scheduler-decay-on-a-language-model-1
:::
:::
:::

::: {.slide title="为何后期衰减胜出、途中比较会误导"}
[预算 vs. 噪声下界]{.kicker}

::: {.cols .vc}
::: {.col}
- **为何在算力受限运行中后期衰减胜过余弦：** 在 $80\%$ 的步数里保持 $\eta_0$，保留了 **$90\%$ 的行进预算**（$B_T = 5.4$ vs. 余弦的 $3.0$），同时仍以 $\eta_T = 0$ 结束（$1.51$ vs. $1.56$ nats）。
- **冷却前切勿按途中排名调度：** 在步 $1{,}500$ 处，未冷却的高原权重带有 $O(\eta_0)$ 的步抖动，一旦 $400$ 步线性冷却把 $\eta_t \to 0$ 就会消失（Wen et al., 2025）。
:::

::: {.col .fig .big}
@fig:ch09-opt-sched-late-decay-win
:::
:::
:::

::: {.slide title="为何高峰值速率冷启动会失败：Adam 的第一步"}
[学习率预热的机制]{.kicker}

::: {.cols .vc}
::: {.col}
- **未平均的第 1 步符号跳变：** 在 $t = 1$，Adam 基于单个批量把每个权重移动 $\pm\eta_0$。在 `TinyLM` 上（$\text{RMS}(\mathbf{W}_0) \approx 0.045$），冷启动 $\eta_0 = 0.03$ 使第 1 步跳变 **$67\%$ 初始权重幅度**。
- **20 步线性爬升（$\eta_t = \eta_0\min(1, \frac{t+1}{W})$）：** 从 $\eta_0/20 = 0.0015$（$3.3\%$ 步）起步，让 $\mathbf{m}_t, \mathbf{v}_t$ 在 $\tau_1 = 10$ 步内填满，同时引导到 $2/\eta_t$ 之下。
:::

::: {.col .fig .big}
@fig:ch09-opt-sched-warmup-mechanics
:::
:::
:::

::: {.slide title="20 步预热拯救 $\eta_0 = 0.03$ 下的训练"}
[冷启动 vs. 线性爬升]{.kicker}

::: {.cols .vc}
::: {.col}
- 在 $\eta_0 = 0.03$ 下，从相同的初始权重比较冷启动与 $20$ 步线性预热（$2{,}000$ 步的 $1\%$）：
  - **冷启动：** 相对权重变化 $\|\Delta\mathbf{W}\|_{\text{RMS}}/\|\mathbf{W}\|_{\text{RMS}}$ 在第 1 步为 **$0.67$（$67\%$）**；网络停滞在 $2.8\text{--}2.9$ nats 附近。
  - **20 步线性爬升：** 第 1 步把相对权重变化限制在 **$0.03$**，第 5–20 步 $\le 0.10$，使最终验证损失降低 **超过整整一个 nat**（$\approx 1.77$ nats）。
:::

::: {.col .fig}
@!lr-scheduler-cold-and-ramped-2
:::
:::
:::

::: {.slide title="预热长度与峰值速率调参的实用法则"}
[配置开头爬升]{.kicker}

预热救回了峰值学习率 $\eta_0 = 0.03$ 的冷启动失败，但请注意 $\eta_0 = 0.03$ 加预热（$\approx 1.77$ nats）仍高于 $\eta_0 = 0.003$（$1.56$ nats）：

| 设计参数 | 工程经验法则 | 定量依据 |
| :--- | :--- | :--- |
| **预热时长 $W$** | **总步数 $T$ 的 $1\%\text{--}5\%$**（且始终 $W \ge \frac{2}{1-\beta_1} = 20$ 步） | 给 Adam 的一阶矩缓冲 $\mathbf{m}_t$（$\tau_1 = 10$）与早期二阶矩尺度 $\mathbf{v}_t$ 时间积累多批统计 |
| **预热让掉的预算** | $\Delta B = \frac{W}{2}\,\eta_0$（**$<0.5\%\text{--}2.5\%$ 的 $B_T$**） | 对 $W = 20, T = 2{,}000, \eta_0 = 0.03$，三角形亏损为 $9.5\eta_0 = 0.285$，而 $B_T = 60$（$0.48\%$） |
| **峰值学习率 $\eta_0$** | 在预热生效下以 $2\text{--}3\times$ 因子扫描 $\eta_0$ | 预期最优 $\eta_0^\star$ 位于预热能稳定化的最高速率之下的 $3\text{--}10\times$ 处 |
:::

::: {.slide title="余弦衰减 vs. 预热–稳定–衰减（WSD）"}
[固定时域 vs. 随时停止]{.kicker}

::: {.cols .vc}
::: {.col}
- **余弦衰减要求在步 0 固定 $T$：** 花掉 $50\%$ 的峰值行进预算（$B_T = 0.5\eta_0 T$），且无法在不重新预热学习率的情况下延长。
- **预热–稳定–衰减（WSD，Hu et al., 2024）：**
  - 保持常数高原 $\eta_0$（**与时间域无关**，$85\text{--}90\%$ 行进预算）。
  - 从**任意**高原检查点分支出短 $10\text{--}20\%$ 冷却分支，在一次运行中产出多个 token 预算下的完成模型。
:::

::: {.col .fig .big}
@fig:ch09-opt-sched-cosine-vs-wsd
:::
:::
:::

::: {.slide title="预热–稳定–衰减的河谷几何"}
[地形解释]{.kicker}

::: {.cols .vc}
::: {.col}
- Wen et al.（2024）通过**河谷损失面**解释 WSD 的高效：
  - **高速率高原（$\eta_t = \eta_0$）：** 迭代点在陡峭的横向谷壁（$\lambda_{\text{steep}}$）间快速振荡，同时沿平坦的纵向河谷床（$\lambda_{\text{flat}} \ll \lambda_{\text{steep}}$）快速向下游前进。
  - **短冷却分支（$\eta_t \to 0$）：** 因为横向振荡位于高曲率方向（$\lambda_{\text{steep}} \gg 1$），只需很小的剩余预算 $R \gtrsim 1/\lambda_{\text{steep}}$（$T$ 的 $10\text{--}20\%$）就能抑制掉并落到谷底。
:::

::: {.col .fig}
![](../img/mdl-opt-river-valley.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="实现检查点分支：克隆 Adam 的状态"}
[保留优化器矩]{.kicker}

在步 $s$ 的高原检查点上分支出短冷却时，我们必须克隆**模型参数和优化器状态 $(\mathbf{m}_s, \mathbf{v}_s, s)$**：

@-lr-scheduler-branching-1

::: {.d2l-note .warn}
**常见检查点 bug：** 用新初始化的 `AdamW`（$\mathbf{m}_0 = \mathbf{v}_0 = \mathbf{0}$）启动冷却分支，会触发未平均的第 1 步符号跳变 $\pm\eta_s$，污染高原权重。
:::
:::

::: {.slide title="单次高原运行的多时域模型"}
[随时冷却验证]{.kicker}

::: {.cols .vc}
::: {.col}
- 我们在 `TinyLM` 上运行单次 $2{,}000$ 步常数速率高原（$\eta_0 = 3 \times 10^{-3}$），并在步 $500, 1{,}000,$ 和 $1{,}500$ 分支出 $250$ 步线性冷却：
  - 每个 $250$ 步冷却都使验证损失急剧低于继续运行的高原（步 $1{,}250$ 和 $1{,}750$ 处低 $0.05\text{--}0.06$ nats）。
  - $1{,}000 \to 1{,}250$ 的分支（$1.58\text{--}1.60$ nats）与从零规划的专用 $1{,}250$ 步运行相差 $<0.01$ nats，在 $2{,}250$ 步内（而非 $3{,}750$ 步）给出 $3$ 个完成模型。
:::

::: {.col .fig}
@!lr-scheduler-branching-2
:::
:::
:::

::: {.slide title="概念检查：冻结噪声、预热与 WSD 分支"}
[检验你的理解]{.kicker}

定量解决每个调度设计问题：

1. **指数衰减下的冻结噪声：** 在曲率 $\lambda = 0.2$、噪声方差 $\sigma^2 = 1$ 的一维二次函数上，指数衰减 $\eta_t = 0.4 \times \gamma^t$（$\gamma = 0.98$）冻结在方差 $\frac{(1-\gamma)\sigma^2}{4\lambda^2} = 0.125$。若把衰减放慢到 $\gamma = 0.995$，冻结方差会怎样？
2. **快速二次函数上的余弦 vs. 后期衰减：** 在 `TinyLM`（$2{,}000$ 步）上，后期线性衰减胜过余弦衰减，因为 `TinyLM` 需要额外行进预算（$B_T = 5.4$ vs. $3.0$）。在一条 20 步内就已到达噪声球的一维噪声二次函数上，哪种调度结束时更低？
3. **WSD 分支的算力节省：** 你要在时域 $T_1 = 1{,}000$、$T_2 = 2{,}000$、$T_3 = 3{,}000$ 步处得到已评估、已冷却的检查点，每个都以 $300$ 步线性冷却结束。三次独立余弦运行共需多少总训练步数，而一次带三个分支的 WSD 高原需要多少？
:::

::: {.slide title="概念检查：冻结噪声、预热与 WSD 分支（答案）"}
[检验你的理解]{.kicker}

::: {.d2l-note}
**答案：**

1. 在 $\gamma = 0.995$ 时，$1 - \gamma = 0.005$（比 $0.02$ 小 $4\times$），故渐近冻结方差下降 **$4\times$ 到 $\frac{0.005}{4 \times 0.04} = 0.03125$**。
2. **余弦衰减。** 一旦初始偏差 $e^{-2\lambda B_t}x_0^2$ 消失（20 步后），就只有末段噪声抑制重要，而余弦衰减在运行末尾附近的小学习率处花掉远更多的步数。
3. 三次独立余弦运行花费 $1{,}000 + 2{,}000 + 3{,}000 =$ **$6{,}000$ 步**；一次到步 $2{,}700$ 的 WSD 高原加上在步 $700, 1{,}700, 2{,}700$ 的三个 $300$ 步冷却分支，花费 $2{,}700 + 3 \times 300 =$ **$3{,}600$ 步（节省 $40\%$ 算力）**。
:::
:::

::: {.slide title="总结：学习率调度、预热与 WSD"}
[要点]{.kicker}

| 调度概念 | 数学形式 / 不变量 | 预算与终端行为 | 实用指南 |
| :--- | :--- | :--- | :--- |
| **偏差–噪声分解** | $\mathbb{E}[x_t^2] \approx e^{-2\lambda B_t}x_0^2 + \frac{\eta_t\sigma^2}{2\lambda}$ | 预算 $B_t = \sum_{s<t}\eta_s$ 消除起点；$\eta_T$ 设下界 | 需要大 $B_T$ 和慢衰减（$R_s \gtrsim 1/\lambda$） |
| **指数衰减风险** | $\eta_t = \eta_0\gamma^t,\quad R_s \approx \frac{\eta_s}{1-\gamma}$ | 在 $\eta_s \lesssim \frac{1-\gamma}{2\lambda}$ 后把噪声冻结在 $\frac{(1-\gamma)\sigma^2}{4\lambda^2}$ | 避免没有下界或多项式尾的快速几何衰减 |
| **线性预热** | $\eta_t = \eta_0\min\!\left(1, \frac{t+1}{W}\right)$ | 防止 AdamW 下 $67\%$ 的第 1 步权重跳变 | 在 $W \sim 1\%\text{--}5\%$ 步爬升（始终 $\ge \frac{2}{1-\beta_1} = 20$） |
| **余弦衰减** | $\eta_t = \eta_T + \frac{\eta_0-\eta_T}{2}\left(1 + \cos\frac{\pi t}{T}\right)$ | 预算 $B_T = 0.5\,\eta_0 T$（当 $\eta_T = 0$） | 适用于 $T$ 已知的固定时域运行 |
| **预热–稳定–衰减（WSD）** | 常数高原 $\eta_0$，随后线性/余弦冷却 | 预算 $B_T \approx 0.9\,\eta_0 T$；支持随时分支 | 分支出 $10\text{--}20\%$ 冷却分支（复制权重 + $\mathbf{m}, \mathbf{v}$） |
:::
