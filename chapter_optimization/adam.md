# Adam and AdamW
:label:`sec_adam`

在 :numref:`sec_test_models` 中，普通的小批量 SGD 在 `TinyLM` 上需要 $\eta = 0.5$ 的学习率才能达到约 $2.1$ nats/byte 的损失；而 $\eta = 3 \times 10^{-3}$（小了一百多倍的学习率）的 Adam 在同样 $2{,}000$ 步内就达到了 $1.59$ nats/byte，下面我们将实测这一点。为何一个名义学习率小一百倍的优化器反而训练更快？为什么它是 Transformers 的通用默认选择？

动量（:numref:`sec_momentum`）对梯度做时间平均，但仍对每个参数施加单一的标量步长。然而在深度网络中、尤其是 Transformers 中，嵌入、注意力投影、MLP 层与归一化参数的梯度幅度相差若干个数量级。**Adam**（*Adaptive Moment Estimation*，:citet:`Kingma.Ba.2014`）将动量与经由 **AdaGrad** :cite:`Duchi.Hazan.Singer.2011` 和 **RMSProp** :cite:`Tieleman.Hinton.2012` 发展出的逐坐标均方根（RMS）梯度预条件器相结合。把每个坐标的更新除以它自己的历史梯度尺度，使学习率 $\eta$ 成为参数空间中的直接步长，而不是原始梯度的乘子。

同样的逐坐标除法却破坏了标准的 $\ell_2$ 正则化：在损失中加入 $\frac{\lambda}{2}\|\mathbf{x}\|^2$ 会按各权重梯度尺度的倒数重新缩放其衰减率。:citet:`Loshchilov.Hutter.2019` 通过把权重衰减与自适应预条件器解耦解决了这一问题，由此诞生了 **AdamW**。本节中，我们将追溯从 AdaGrad 与 RMSProp 到 Adam 的演进，实测各坐标的梯度尺度，并在 `TinyLM` 上把 Adam 与带动量的 SGD 对比，推导 AdamW 及其权重衰减时间尺度 $\tau = 1/(\eta\lambda)$ 与平衡范数，并细述哪些参数组必须豁免于权重衰减。

```{.python .input #adam}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #adam}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #adam-adam-and-adamw-1}
%%tab pytorch
import copy
import random
```

## Per-Coordinate Adaptive Learning Rates

### AdaGrad and RMSProp

在特征稀疏或异质的模型（如词元嵌入中，常见词元出现在每个小批量里，而罕见词元只是偶尔出现）中，单一的全局学习率无法照顾所有坐标。**AdaGrad** :cite:`Duchi.Hazan.Singer.2011` 按元素累加平方梯度的运行和 $\mathbf{s}_t$，并把每个坐标的步长按 $\sqrt{\mathbf{s}_t + \epsilon}$ 的倒数缩放：

$$
\mathbf{s}_t = \mathbf{s}_{t-1} + \mathbf{g}_t^2,
\qquad
\mathbf{x}_{t+1} = \mathbf{x}_t - \frac{\eta}{\sqrt{\mathbf{s}_t + \epsilon}} \odot \mathbf{g}_t,
$$
:eqlabel:`eq_adagrad`

其中 $\mathbf{s}_0 = \mathbf{0}$ 且 $\epsilon > 0$ 防止除以零。在轴向对齐的谷地里，按各坐标的梯度幅度缩放会自动抵消方向曲率差异，充当一种仅基于梯度对 :numref:`subsec_gd-preconditioning`（:numref:`subsec_mdl-per-coordinate`）的对角预条件器的近似。

```{.python .input #adam-per-coordinate-learning-rates-1}
%%tab pytorch, jax
def adagrad_2d(x1, x2, s1, s2, f_grad, eta=2.0, eps=1e-6):
    g1, g2 = f_grad(x1, x2)
    s1, s2 = s1 + g1 ** 2, s2 + g2 ** 2
    x1 -= eta / math.sqrt(s1 + eps) * g1
    x2 -= eta / math.sqrt(s2 + eps) * g2
    return x1, x2, s1, s2

d2l.show_trace_2d(d2l.f_valley, d2l.train_2d(adagrad_2d, d2l.valley_grad))
```

由于 $\mathbf{s}_t$ 单调无界地累加平方梯度，AdaGrad 的有效步长在持续随机梯度下按 $O(t^{-1/2})$ 衰减，最终在非凸深度网络上停滞不前。**RMSProp** :cite:`Tieleman.Hinton.2012` 用平方梯度的指数加权移动平均（EMA）$\mathbf{v}_t$ 取代累积求和，其时间窗口约为 $1/(1-\beta_2)$ 步：

$$
\mathbf{v}_t = \beta_2\, \mathbf{v}_{t-1} + (1 - \beta_2)\, \mathbf{g}_t^2,
\qquad
\mathbf{x}_{t+1} = \mathbf{x}_t - \frac{\eta}{\sqrt{\mathbf{v}_t + \epsilon}} \odot \mathbf{g}_t.
$$
:eqlabel:`eq_rmsprop`

*(注：按标准优化记号，这里的 $\mathbf{v}_t$ 表示二阶矩平方梯度平均，而非 :numref:`sec_momentum` 中的速度向量。)* 通过遗忘远古梯度，RMSProp 即使在适中的学习率 $\eta = 0.4$ 下也维持非零的步长：

```{.python .input #adam-rmsprop-forgetting-on-purpose-1}
%%tab pytorch, jax
def rmsprop_2d(x1, x2, v1, v2, f_grad, eta=0.4, beta2=0.9, eps=1e-6):
    g1, g2 = f_grad(x1, x2)
    v1 = beta2 * v1 + (1 - beta2) * g1 ** 2
    v2 = beta2 * v2 + (1 - beta2) * g2 ** 2
    x1 -= eta / math.sqrt(v1 + eps) * g1
    x2 -= eta / math.sqrt(v2 + eps) * g2
    return x1, x2, v1, v2

d2l.show_trace_2d(d2l.f_valley, d2l.train_2d(rmsprop_2d, d2l.valley_grad))
```

注意 :eqref:`eq_rmsprop` 的两个性质：

1. **早期步长放大、无偏差校正：** 由于 $\mathbf{v}_0 = \mathbf{0}$，第一步有 $\mathbf{v}_1 = (1 - \beta_2)\mathbf{g}_1^2$，在 $\beta_2 = 0.9$ 时造成幅度 $\eta/\sqrt{1-\beta_2} \approx 3.16\,\eta$ 的过大初始跳变（$\beta_2 = 0.999$ 时则为 $31.6\,\eta$）。
2. **归一化步长：** 当某坐标的梯度幅度大致稳定时，$\sqrt{v_t} \approx |g_t|$，更新幅度 $\approx \eta$，与 $|g_t|$ 有多小无关。因此在最小值附近，恒定速率的自适应方法会在 $O(\eta)$ 的邻域内振荡，直到 $\eta$ 被调度（:numref:`sec_scheduler`）衰减。

### Adam and Bias Correction

**Adam** :cite:`Kingma.Ba.2014` 把一阶矩（动量，$\mathbf{m}_t$）的 EMA 与未中心化二阶矩（$\mathbf{v}_t$）的 EMA 相结合，并对两个估计量施加精确的**偏差校正**。从 $\mathbf{v}_0 = \mathbf{0}$ 展开 $\mathbf{v}_t = (1-\beta_2)\sum_{s=1}^t \beta_2^{t-s}\mathbf{g}_s^2$ 可知，其权重之和为 $1 - \beta_2^t$ 而非 $1$。除以 $1 - \beta_1^t$ 和 $1 - \beta_2^t$ 得到无偏矩估计量 $\hat{\mathbf{m}}_t$ 与 $\hat{\mathbf{v}}_t$：

$$
\begin{aligned}
\mathbf{m}_t &= \beta_1\, \mathbf{m}_{t-1} + (1 - \beta_1)\, \mathbf{g}_t,
\qquad &
\hat{\mathbf{m}}_t &= \frac{\mathbf{m}_t}{1 - \beta_1^t}, \\
\mathbf{v}_t &= \beta_2\, \mathbf{v}_{t-1} + (1 - \beta_2)\, \mathbf{g}_t^2,
\qquad &
\hat{\mathbf{v}}_t &= \frac{\mathbf{v}_t}{1 - \beta_2^t}.
\end{aligned}
$$
:eqlabel:`eq_adam-moments`

参数更新将偏差校正后的一阶矩除以坐标 RMS 尺度 $\sqrt{\hat{\mathbf{v}}_t}$：

$$
\mathbf{x}_{t+1} = \mathbf{x}_t - \eta\, \frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon}.
$$
:eqlabel:`eq_adam-update`

标准默认值为 $\beta_1 = 0.9$、$\beta_2 = 0.999$（在大语言模型训练中亦用 $\beta_2 = 0.95$ :cite:`brown2020language`）以及 $\epsilon = 10^{-8}$。在 $t = 1$ 时，$\hat{\mathbf{m}}_1 = \mathbf{g}_1$ 且 $\hat{\mathbf{v}}_1 = \mathbf{g}_1^2$，故初始步恰为 $-\eta\,\operatorname{sign}(\mathbf{g}_1)$。

更一般地，把目标函数的任一坐标按正常数 $c > 0$ 重新缩放，会同时把 $\hat{m}_{t,i}$ 与 $\sqrt{\hat{v}_{t,i}}$ 乘以 $c$，从而保持两者之比不变（当 $\epsilon \to 0$ 时）。因此，**在 Adam 下，$\eta$ 直接规定了参数空间中的坐标步长**：梯度符号一致的坐标每步移动 $\approx \eta$；而由零均值噪声主导的坐标每步移动 $\approx \eta\sqrt{(1-\beta_1)/(1+\beta_1)} \approx 0.23\,\eta$。

```{.python .input #adam-adam-on-the-valley-1}
%%tab pytorch, jax
def adam_2d(x1, x2, s1, s2, f_grad, eta=0.4, beta1=0.9, beta2=0.999,
            eps=1e-8):
    def update(x, g, state):  # state: (m, v, t), 0 before the first step
        m, v, t = state if state else (0, 0, 0)
        m, v = beta1 * m + (1 - beta1) * g, beta2 * v + (1 - beta2) * g ** 2
        m_hat, v_hat = m / (1 - beta1 ** (t + 1)), v / (1 - beta2 ** (t + 1))
        return x - eta * m_hat / (math.sqrt(v_hat) + eps), (m, v, t + 1)
    g1, g2 = f_grad(x1, x2)
    (x1, s1), (x2, s2) = update(x1, g1, s1), update(x2, g2, s2)
    return x1, x2, s1, s2

path = d2l.train_2d(adam_2d, d2l.valley_grad, steps=200, beta2=0.999)
d2l.show_trace_2d(d2l.f_valley, path)
```

从零实现 Adam 需要为每个参数张量维护步计数器 $t$ 与两个缓冲 $(\mathbf{m}, \mathbf{v})$：

```{.python .input #adam-adam-both-moments-debiased-1}
%%tab pytorch
class Adam(torch.optim.Optimizer):
    """Adam from scratch: steps scaled by two debiased moving averages."""
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            (beta1, beta2), lr, eps = group['betas'], group['lr'], group['eps']
            for p in group['params']:
                if p.grad is None:  # A parameter that received no gradient
                    continue
                state = self.state[p]
                if not state:  # First step: t = 0 and m = v = 0
                    state.update(t=0, m=torch.zeros_like(p),
                                 v=torch.zeros_like(p))
                state['t'] += 1
                t, m, v = state['t'], state['m'], state['v']
                m.mul_(beta1).add_(p.grad, alpha=1 - beta1)
                v.mul_(beta2).add_(p.grad ** 2, alpha=1 - beta2)
                m_hat, v_hat = m / (1 - beta1 ** t), v / (1 - beta2 ** t)
                p.sub_(lr * m_hat / (v_hat.sqrt() + eps))
```

```{.python .input #adam-adam-both-moments-debiased-1}
%%tab jax
def scale_by_adam(b1=0.9, b2=0.999, eps=1e-8):
    """Adam's direction m_hat / (sqrt(v_hat) + eps), from scratch."""
    def init(params):
        zeros = jax.tree.map(jnp.zeros_like, params)
        return dict(t=jnp.zeros((), jnp.int32), m=zeros, v=zeros)

    def update(grads, state, params=None):
        t = state['t'] + 1
        m = jax.tree.map(lambda m, g: b1 * m + (1 - b1) * g,
                         state['m'], grads)
        v = jax.tree.map(lambda v, g: b2 * v + (1 - b2) * g ** 2,
                         state['v'], grads)
        def direction(m, v):
            return m / (1 - b1 ** t) / (jnp.sqrt(v / (1 - b2 ** t)) + eps)
        return jax.tree.map(direction, m, v), dict(t=t, m=m, v=v)
    return optax.GradientTransformation(init, update)

def adam(learning_rate):
    return optax.chain(scale_by_adam(), optax.scale(-learning_rate))
```

## Adam 在语言模型上的表现

### `TinyLM` 上的梯度尺度与和 SGD 的对比
:label:`subsec_adam-where-wins`

逐坐标缩放为何对 Transformers 如此关键？要测量 `TinyLM`（:numref:`subsec_tinylm`）中的梯度尺度，我们先加载 `WikiText103` 数据集（$b = 64$，窗口长度 $64$）：

```{.python .input #adam-adam-from-scratch-1}
%%tab pytorch, jax
data = d2l.WikiText103(batch_size=64, num_steps=64)
```

接下来我们定义 `gradients(model, data)`，在 $10$ 个小批量上对每个参数张量计算均方根（RMS）梯度，`snapshot(model)` 克隆参数值，以及一个初始的、带 Adam（$\eta = 3 \times 10^{-3}$）的 `TinyLM` 实例：

```{.python .input #adam-gradient-scales-in-a-network-1}
%%tab pytorch
def gradients(model, data, num_batches=10):
    """RMS over num_batches minibatches of each parameter's gradient."""
    device = d2l.try_gpu()
    sq = {name: 0 for name, _ in model.named_parameters()}
    for _, (X, Y) in zip(range(num_batches), data.train_dataloader()):
        model.zero_grad()
        loss = F.cross_entropy(model(X.to(device)).flatten(0, 1),
                               Y.to(device).flatten())
        loss.backward()
        for name, p in model.named_parameters():
            sq[name] += p.grad ** 2 / num_batches
    return {name: v.sqrt() for name, v in sq.items()}

def snapshot(model):
    return {name: p.detach().clone() for name, p in model.named_parameters()}

model = d2l.TinyLM(len(data.vocab)).to(d2l.try_gpu())
optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
```

```{.python .input #adam-gradient-scales-in-a-network-1}
%%tab jax
def flat(state):  # {'blks.0.qkv.kernel': array, ...}
    return {'.'.join(map(str, path)): v[...]
            for path, v in nnx.to_flat_state(state)}

@nnx.jit
def gradient(model, X, Y):
    loss = lambda model: optax.softmax_cross_entropy_with_integer_labels(
        model(X), Y).mean()
    return nnx.grad(loss)(model)

def gradients(model, data, num_batches=10):
    """RMS over num_batches minibatches of each parameter's gradient."""
    sq = {}
    for _, (X, Y) in zip(range(num_batches), data.train_dataloader()):
        for name, g in flat(gradient(model, jnp.asarray(X),
                                     jnp.asarray(Y))).items():
            sq[name] = sq.get(name, 0) + g ** 2 / num_batches
    return {name: jnp.sqrt(v) for name, v in sq.items()}

def snapshot(model):
    return flat(nnx.state(model, nnx.Param))

model = d2l.TinyLM(len(data.vocab), rngs=nnx.Rngs(d2l.get_seed()))
optimizer = nnx.Optimizer(model, optax.adam(3e-3), wrt=nnx.Param)
```

通过 `rms_by_kind` 把各张量归入 $8$ 种功能参数类别，我们比较它们在 $0$ 步与 $500$ 步时的 RMS 梯度幅度，以及归一化的 Adam 步长 $\|\Delta\mathbf{x}\|_{\text{RMS}} / \eta$：

```{.python .input #adam-gradient-scales-in-a-network-2}
%%tab pytorch, jax
KINDS = ['token_emb', 'pos_emb', 'qkv', 'proj', 'mlp', 'head']

def rms_by_kind(tensors):
    """RMS of the entries of each kind of parameter, from {name: tensor}."""
    sums, counts = {}, {}
    for name, t in tensors.items():
        kind = (('LayerNorm' if 'norm' in name else 'biases')
                if len(t.shape) == 1 else
                next(k for k in KINDS if k in name))
        sums[kind] = sums.get(kind, 0) + float((t ** 2).sum())
        counts[kind] = counts.get(kind, 0) + math.prod(t.shape)
    return {kind: math.sqrt(sums[kind] / counts[kind]) for kind in sums}

grad_init = rms_by_kind(gradients(model, data))
d2l.train_steps(model, data, optimizer, num_steps=500)
grad_500 = rms_by_kind(gradients(model, data))
before = snapshot(model)
d2l.train_steps(model, data, optimizer, num_steps=1)
after = snapshot(model)
step = rms_by_kind({name: (before[name] - after[name]) / 3e-3
                    for name in before})
print(f'{"":<11}{"RMS gradient at step 0":>24}{"at step 500":>13}'
      f'{"Adam step / lr":>16}')
for kind in KINDS + ['LayerNorm', 'biases']:
    print(f'{kind:<11}{grad_init[kind]:>24.1e}{grad_500[kind]:>13.1e}'
          f'{step[kind]:>16.2f}')
ratio = lambda column: max(column.values()) / min(column.values())
print(f'{"max / min":<11}{ratio(grad_init):>24.0f}{ratio(grad_500):>13.0f}'
      f'{ratio(step):>16.1f}')
```

初始化时原始梯度幅度跨越 **$40\times$ 范围**（从词元嵌入上的 $\sim 2 \times 10^{-4}$ 到偏置上的 $\sim 7 \times 10^{-3}$），第 $500$ 步时跨越 **$15\times$ 范围**。在 SGD 下，单一标量学习率让梯度最大的组（偏置、LayerNorm、输出头）比嵌入快 $15\text{--}40\times$；而在 Adam 下，全部八个参数组归一化后的步长都落在很窄的 $2\times$ 带内（$0.1\eta\text{--}0.3\eta$，接近纯噪声比 $\sqrt{(1-\beta_1)/(1+\beta_1)} \approx 0.23$）。

由于 `TinyLM` 中的梯度尺度在 $10^{-4}\text{--}10^{-2}$ 量级，而 Adam 的 EMA 包含因子 $(1-\beta_1) = 0.1$，在 $\eta \sim 3 \times 10^{-3}$ 下的 Adam 产生的参数步长与动量 $0.9$、$\eta \sim 0.3$ 的 SGD 相当。要在 $3$ 个共同种子上比较两种优化器，我们先建立模型和优化器闭包 `make_lm`、`make_sgd` 与 `make_adam`：

```{.python .input #adam-comparison-on-the-language-model-1}
%%tab pytorch
make_lm = lambda: d2l.TinyLM(len(data.vocab))
make_sgd = lambda model, lr: torch.optim.SGD(model.parameters(), lr,
                                             momentum=0.9)
make_adam = lambda model, lr: torch.optim.Adam(model.parameters(), lr)
seeds = [random.getrandbits(31) for _ in range(3)]
```

```{.python .input #adam-comparison-on-the-language-model-1}
%%tab jax
make_lm = lambda rngs: d2l.TinyLM(len(data.vocab), rngs=rngs)
make_sgd = lambda lr: optax.sgd(lr, momentum=0.9)
make_adam = optax.adam
seeds = [d2l.get_seed() for _ in range(3)]
```

随后我们对每个种子，从完全相同的初始权重出发，扫描 SGD+动量在 $\eta \in \{0.1, 0.3, 0.5, 1.0\}$、Adam 在 $\eta \in \{3 \times 10^{-4}, 10^{-3}, 3 \times 10^{-3}, 10^{-2}, 3 \times 10^{-2}\}$ 上的表现：

```{.python .input #adam-the-race-on-the-language-model-2}
%%tab pytorch, jax
def sweep(make_optimizer, lrs):
    """Loss curves of one run per learning rate and seed, printing the final
    losses; the runs of one seed start from the same initialization."""
    runs = [d2l.lr_sweep(make_lm, make_optimizer, data, lrs, seed,
                         verbose=False)[0] for seed in seeds]
    for lr in lrs:
        print(f'  lr {lr:<7g}', *(f'{d2l.final_loss(run[lr]):6.3f}'
                                  for run in runs))
    return {lr: [run[lr] for run in runs] for lr in lrs}

print('final loss of three runs, SGD with momentum')
sgd_lm = sweep(make_sgd, [0.1, 0.3, 0.5, 1.0])
print('Adam')
adam_lm = sweep(make_adam, [3e-4, 1e-3, 3e-3, 1e-2, 3e-2])
```

在各自最佳学习率（`best_rate`）处总结每种优化器，我们比较可用的学习率范围（距最优不超过 $0.15$ nats）、达到 $1.8$ nats 所需步数、最大单步损失尖峰，以及平滑后的损失曲线：

```{.python .input #adam-the-race-on-the-language-model-3}
%%tab pytorch, jax
def best_rate(curves):
    """The lr with the lowest mean final loss, and each lr's mean."""
    mean = {lr: sum(map(d2l.final_loss, runs)) / len(runs)
            for lr, runs in curves.items()}
    return min(mean, key=mean.get), mean

print(f'{"":6}{"best lr":>8}{"final loss":>17}   {"within 0.15 nats":<18}'
      f'{"steps to 1.8":<16}largest one-step rise')
for name, curves in [('SGD', sgd_lm), ('Adam', adam_lm)]:
    best, mean = best_rate(curves)
    runs = curves[best]
    finals = [d2l.final_loss(run) for run in runs]
    usable = [f'{lr:g}' for lr in curves if mean[lr] <= mean[best] + 0.15]
    steps = ' '.join(str(d2l.steps_to_reach(run, 1.8)) for run in runs)
    rises = ' '.join(f'{max(b - a for a, b in zip(run, run[1:])):.2f}'
                     for run in runs)
    print(f'{name:<6}{best:>8g}{min(finals):>8.3f} to {max(finals):.3f}   '
          f'{" ".join(usable):<18}{steps:<16}{rises}')
best_sgd, best_adam = best_rate(sgd_lm)[0], best_rate(adam_lm)[0]
d2l.plot(list(range(0, 2000, 25)),
         [d2l.smooth(sgd_lm[best_sgd][0]),
          d2l.smooth(adam_lm[best_adam][0])],
         'step', 'training loss',
         legend=[f'SGD + momentum, lr {best_sgd:g}',
                 f'Adam, lr {best_adam:g}'])
```

在 `TinyLM` 上，Adam 几乎只用 SGD+动量一半步数就达到 $1.8$ nats 的目标损失（$650\text{--}800$ 对 $1{,}100\text{--}1{,}500$），最终损失更低，可用学习率窗口达 $10\times$（$10^{-3}$ 到 $10^{-2}$），并且即使在 $\eta = 3 \times 10^{-2}$ 下也保持有限，因为其更新长度被 $\eta$ 限定。SGD 的最佳率 $\eta = 0.3$ 恰好位于发散的网格一步之内：其最差单步损失尖峰是 Adam 的数倍，且在 $\eta = 0.5$ 时多数运行发散到 `inf`。在更大的、使用子词词表的 Transformer 上，由于分块级 Hessian 异质性 :cite:`Zhang.Chen.Ding.ea.2024` 与重尾词元频率 :cite:`Kunstner.Chen.Lavington.ea.2023,Kunstner.Yadav.Milligan.ea.2024`，这一差距进一步拉大。

:begin_tab:`pytorch`
在本次运行中，一次尖峰就把某个 SGD 种子推得如此靠后，以至于它再也没能到达 $1.8$。
:end_tab:

### $\epsilon$ 的作用与二阶矩估计的局限
:label:`subsec_adam-variance-estimate`

在 :eqref:`eq_adam-update` 中，$\epsilon$ 把每个坐标的最大有效学习率限定在 $\eta / \epsilon$；当 $\epsilon \gg \sqrt{\hat{v}_{t,i}}$ 时，Adam 退化为步长为 $(1-\beta_1)\eta/\epsilon$ 的带动量 SGD。反之，当 $\beta_2$ 太小时，短记忆的二阶矩估计会过度加权频繁的较小梯度、而低估偶发的大反向梯度——:citet:`Reddi.Kale.Kumar.2019` 正是利用这一现象构造了在其上不收敛的小型合成周期凸反例（$+4, -1, -1$）(:numref:`subsec_mdl-adam-counterexample`；练习 :exref:`ex_adam-two-repairs-variance-estimate`)。实践中，保持 $\beta_2 \in [0.95, 0.999]$ 即可避免这一病态，而无需单调运行最大值（AMSGrad）。

## 解耦权重衰减（AdamW）
:label:`sec_adamw`

### 耦合 $\ell_2$ 正则化与解耦权重衰减的对比

在普通 SGD（:numref:`sec_weight_decay`）下，向目标加入 $\ell_2$ 惩罚 $\frac{\lambda}{2}\|\mathbf{x}\|^2$ 会向梯度加入 $\lambda\mathbf{x}_t$，这在数学上等价于在每步之前按 $(1 - \eta\lambda)$ 收缩权重：

$$
\mathbf{x}_{t+1} = \mathbf{x}_t - \eta\,(\mathbf{g}_t + \lambda \mathbf{x}_t)
= (1 - \eta\lambda)\,\mathbf{x}_t - \eta\,\mathbf{g}_t.
$$
:eqlabel:`eq_l2-is-decay`

然而，当把带惩罚的梯度 $\mathbf{g}_t + \lambda\mathbf{x}_t$ 喂入 Adam 时，惩罚项会被除以坐标预条件器 $\sqrt{\hat{v}_{t,i}} + \epsilon$：

$$
\underbrace{\frac{\eta\,\lambda}{\sqrt{\hat{v}_{t,i}} + \epsilon}\; x_{t,i}}_{\textrm{coupled $\ell_2$ penalty in Adam}}
\qquad \textrm{versus} \qquad
\underbrace{\eta\,\lambda\; x_{t,i}\vphantom{\frac{\eta}{\sqrt{\hat{v}_{t,i}}}}}_{\textrm{decoupled weight decay}}.
$$
:eqlabel:`eq_coupled-decay`

在耦合 $\ell_2$ 正则化下，损失梯度小的权重的衰减比梯度大的权重激进多达 $10^3\times$——或者，当 $\lambda|x_{t,i}|$ 主导损失梯度时，Adam 按惩罚自身的大小归一化惩罚，并以每步 $\eta$ 的速度把权重推向零，直至 $\lambda|x| \sim |g_{\text{loss}}|$。

:citet:`Loshchilov.Hutter.2019` 提出了 **AdamW**，把权重衰减与自适应梯度步解耦：

$$
\mathbf{x}_{t+1} = (1 - \eta\lambda)\,\mathbf{x}_t
- \eta\, \frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon},
$$
:eqlabel:`eq_adamw`

其中 $\hat{\mathbf{m}}_t$ 与 $\hat{\mathbf{v}}_t$ 仅由数据损失梯度 $\mathbf{g}_t$ 计算。

```{.python .input #adamw-adamw-from-scratch-1}
%%tab pytorch
class AdamW(torch.optim.Adam):
    """Adam with decoupled weight decay: shrink the weights, then step."""
    def __init__(self, params, lr=1e-3, weight_decay=0.01):
        super().__init__(params, lr)  # Adam's own weight_decay stays 0
        self.weight_decay = weight_decay

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is not None:
                    p.mul_(1 - group['lr'] * self.weight_decay)
        super().step()
```

```{.python .input #adamw-adamw-from-scratch-1}
%%tab jax
def adamw(learning_rate, weight_decay):
    return optax.chain(optax.scale_by_adam(),
                       optax.add_decayed_weights(weight_decay),
                       optax.scale(-learning_rate))
```

要在 `TinyLM` 上对比无衰减、耦合的 `Adam + l2` 与解耦的 `AdamW`，我们先定义 `matrix_rms` 来测量二维非嵌入权重矩阵逐元素的 RMS，以及 `train_tracked` 来记录每 $250$ 步的损失与矩阵 RMS：

```{.python .input #adamw-coupled-and-decoupled-decay-compared-2}
%%tab pytorch
def matrix_rms(model):
    """RMS of the entries of the weight matrices, embeddings excluded."""
    W = torch.cat([p.detach().flatten() for name, p in model.named_parameters()
                   if p.ndim == 2 and 'emb' not in name])
    return float(W.square().mean().sqrt())

def train_tracked(make_optimizer, data, seed, num_steps, every=250):
    """Train TinyLM from seed with make_optimizer(params); return the losses,
    the matrix RMS at the start and every `every` steps, and the model."""
    torch.manual_seed(seed)
    model = d2l.TinyLM(len(data.vocab))
    optimizer = make_optimizer(model.parameters())
    losses, rms = [], [matrix_rms(model)]
    for _ in range(num_steps // every):
        losses += d2l.train_steps(model, data, optimizer, every)
        rms.append(matrix_rms(model))
    return losses, rms, model
```

```{.python .input #adamw-coupled-and-decoupled-decay-compared-2}
%%tab jax
def matrix_rms(model):
    """RMS of the entries of the weight matrices, embeddings excluded."""
    leaves = jax.tree_util.tree_leaves_with_path(nnx.state(model, nnx.Param))
    W = jnp.concatenate([p.ravel() for path, p in leaves
                         if p.ndim == 2 and 'emb' not in str(path)])
    return float(jnp.sqrt((W ** 2).mean()))

def train_tracked(tx, data, seed, num_steps, every=250):
    """Train TinyLM from seed with the optax transformation tx; return the
    losses, the matrix RMS at the start and every `every` steps, the model."""
    model = d2l.TinyLM(len(data.vocab), rngs=nnx.Rngs(seed))
    optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)
    losses, rms = [], [matrix_rms(model)]
    for _ in range(num_steps // every):
        losses += d2l.train_steps(model, data, optimizer, every)
        rms.append(matrix_rms(model))
    return losses, rms, model
```

从共同种子出发，在 $\eta = 3 \times 10^{-3}$ 与 $\lambda = 0.1$ 下运行全部三种配置 $1{,}000$ 步，展示了耦合 $\ell_2$ 惩罚与解耦权重衰减之间的显著差异：

```{.python .input #adamw-one-number-two-meanings}
%%tab pytorch
seed = random.getrandbits(31)
curves = {}
for name, make_optimizer in [
        ('no decay', lambda params: torch.optim.Adam(params, 3e-3)),
        ('Adam + ℓ2', lambda params: torch.optim.Adam(params, 3e-3,
                                                       weight_decay=0.1)),
        ('AdamW', lambda params: torch.optim.AdamW(params, 3e-3,
                                                    weight_decay=0.1))]:
    curves[name], rms, _ = train_tracked(make_optimizer, data, seed, 1000)
    print(f'{name:<10} final loss {d2l.final_loss(curves[name]):.3f}, RMS of '
          f'the weight matrices {rms[0]:.4f} -> {rms[-1]:.4f}')
d2l.plot(list(range(0, 1000, 25)), [d2l.smooth(c) for c in curves.values()],
         'step', 'training loss', legend=list(curves))
```

```{.python .input #adamw-one-number-two-meanings}
%%tab jax
def coupled(lr, wd):  # The penalty's gradient enters Adam's moments
    return optax.chain(optax.add_decayed_weights(wd), optax.adam(lr))

seed = d2l.get_seed()
curves = {}
for name, tx in [('no decay', optax.adam(3e-3)),
                 ('Adam + ℓ2', coupled(3e-3, 0.1)),
                 ('AdamW', optax.adamw(3e-3, weight_decay=0.1))]:
    curves[name], rms, _ = train_tracked(tx, data, seed, 1000)
    print(f'{name:<10} final loss {d2l.final_loss(curves[name]):.3f}, RMS of '
          f'the weight matrices {rms[0]:.4f} -> {rms[-1]:.4f}')
d2l.plot(list(range(0, 1000, 25)), [d2l.smooth(c) for c in curves.values()],
         'step', 'training loss', legend=list(curves))
```

$\lambda = 0.1$ 的耦合 `Adam + l2` 把隐藏权重矩阵的 RMS 从初始的 $0.045$ 压到 $< 0.003$，摧毁了网络的表示能力，使训练停滞在单字元字节频率的熵（$\sim 3.2$ nats/byte）附近。解耦的 `AdamW` 则与无正则化基线干净地并行训练，同时对权重增长加以约束。

### 衰减的时间尺度与平衡范数
:label:`subsec_wd-at-scale`

把 Adam 的归一化更新方向写作 $\mathbf{u}_t = \hat{\mathbf{m}}_t / (\sqrt{\hat{\mathbf{v}}_t} + \epsilon)$，对 :eqref:`eq_adamw` 展开 $t$ 步可得

$$
\mathbf{x}_t = (1 - \eta\lambda)^t\, \mathbf{x}_0
- \eta \sum_{s=0}^{t-1} (1 - \eta\lambda)^{t-1-s}\, \mathbf{u}_s.
$$
:eqlabel:`eq_adamw-unrolled`

于是，AdamW 把参数 $\mathbf{x}_t$ 表达为过去更新的指数加权移动平均，衰减因子为 $1 - \eta\lambda \approx e^{-\eta\lambda}$，特征**衰减时间尺度**为

$$\tau = \frac{1}{\eta\lambda}$$

步 :cite:`Wang.Aitchison.2025`。在 $\eta = 3 \times 10^{-3}$ 与 $\lambda = 0.1$ 时，衰减时间尺度为 $\tau = 1 / 0.0003 \approx 3{,}333$ 步。在 $T$ 步的运行中，权重衰减作用于 $T / \tau = T\eta\lambda$ 个时间尺度。

在超过 $\tau = 1/(\eta\lambda)$ 步的运行中，初始权重衰减殆尽，每个坐标 $x_{t,i}$ 达到一个随机**平衡范数**：每步收缩 $\eta\lambda x_{t,i}$ 与归一化更新 $-\eta n_{t,i}$ 的注入（其 $n_{t,i} = g_{t,i}/\sqrt{\hat{v}_{t,i}}$ 均方约为 $1$）相平衡。这与 SGD 噪声球（:numref:`sec_sgd`）完全相同的方差递推、以 $\lambda_{\text{decay}}$ 取代曲率可得：

$$
\begin{aligned}
\mathbb{E}\big[x_{t+1}^2\big] &= (1 - \eta\lambda)^2\, \mathbb{E}\big[x_t^2\big] + \eta^2 \sigma^2 \\
\Longrightarrow \quad \mathbb{E}\big[x_\infty^2\big] &\approx \frac{\eta\, \sigma^2}{2\lambda} \approx \frac{\eta}{2\lambda}.
\end{aligned}
$$
:eqlabel:`eq_adamw-equilibrium`

把均方根权重幅度稳定在 $\text{RMS}(\mathbf{x}_\infty) \propto \sqrt{\eta / (2\lambda)}$，也就把归一化权重矩阵的**相对角度更新率**稳定为 $\eta / \text{RMS}(\mathbf{x}_\infty) \propto \sqrt{2\eta\lambda}$（*旋转平衡*，:citet:`Kosson.Messmer.Jaggi.2024`），从而防止无正则化权重不受控的 $\sqrt{t}$ 随机游走增长——否则在长周期预训练中会使有效角度步长按 $1/\sqrt{t}$ 衰减 :cite:`DAngelo.Andriushchenko.Varre.ea.2024`。在扫描 $\eta$ 时，保持每步收缩 $s = \eta\lambda$（从而保持时间尺度 $\tau = 1/s$）不变，就把学习率搜索与衰减时间尺度解耦 :cite:`Loshchilov.Hutter.2019,Wang.Aitchison.2025,Bergsma.Dey.Gosal.ea.2025b`。

### 豁免于权重衰减的参数与优化器状态内存
:label:`subsec_adamw-what-not-to-decay`

标准 Transformer 配方对权重矩阵施加解耦权重衰减，而豁免偏置与归一化参数。OLMo 2 进一步豁免嵌入表，我们在这里也采纳这一选择。于是衰减**只施加于二维内部投影矩阵**（占 `TinyLM` 的 $90\%$），另有两组参数被豁免（$\lambda = 0$）：

1. **一维偏置与 LayerNorm/RMSNorm 的增益与平移向量：** 归一化尺度从接近 $1$ 开始，直接控制特征方差；把它们朝零衰减会扭曲层激活，而非调控角度更新速度。
2. **词元与位置嵌入表（OLMo 2 豁免）：** 词元嵌入行只有在其词元出现在小批量中时才收到梯度，而解耦衰减会在每步收缩每一行，摧毁罕见词元的表示并放大下游 LayerNorm 梯度 :cite:`OLMo.2025`。

```{.python .input #adamw-what-not-to-decay-1}
%%tab pytorch
model = d2l.TinyLM(len(data.vocab))
decay = [p for name, p in model.named_parameters()
         if p.ndim == 2 and 'emb' not in name]
no_decay = [p for name, p in model.named_parameters()
            if p.ndim != 2 or 'emb' in name]
optimizer = torch.optim.AdamW([
    {'params': decay, 'weight_decay': 0.1},
    {'params': no_decay, 'weight_decay': 0.0}], lr=3e-3)
n_decay = sum(p.numel() for p in decay)
n = n_decay + sum(p.numel() for p in no_decay)
print(f'decayed: {n_decay} of {n} parameters')
```

```{.python .input #adamw-what-not-to-decay-1}
%%tab jax
model = d2l.TinyLM(len(data.vocab), rngs=nnx.Rngs(0))

def decay_mask(params):  # True for the matrices, False for the rest
    return jax.tree_util.tree_map_with_path(
        lambda path, p: p.ndim == 2 and 'emb' not in str(path), params)

optimizer = nnx.Optimizer(
    model, optax.adamw(3e-3, weight_decay=0.1, mask=decay_mask),
    wrt=nnx.Param)
params = nnx.state(model, nnx.Param)
n_decay = sum(int(p.size) for p, m in zip(
    jax.tree.leaves(params), jax.tree.leaves(decay_mask(params))) if m)
n = sum(int(p.size) for p in jax.tree.leaves(params))
print(f'decayed: {n_decay} of {n} parameters')
```

### Optimizer State Memory
:label:`subsec_adamw-memory`

最后，维护两个逐参数缓冲区 $(\mathbf{m}_t, \mathbf{v}_t)$ 使静态参数内存占用翻倍。在 32 位浮点（每标量 $4$ 字节）下，每个可训练参数需要 **$16$ 字节**设备内存：参数 $\mathbf{x}$ 占 $4$ 字节、梯度 $\mathbf{g}$ 占 $4$ 字节、AdamW 状态 $(\mathbf{m}, \mathbf{v})$ 占 $8$ 字节（:numref:`sec_memory_precision`）。对 $10^9$ 参数的模型，仅优化器状态就在存储任何激活之前消耗 $8\text{ GB}$。冻结参数（不把它们纳入优化器）或量化/分解 $(\mathbf{m}, \mathbf{v})$ 可直接消除或压缩这每参数 $8$ 字节的开销。

AdamW 独立归一化每个权重条目，而二维权重矩阵对激活向量是线性算子。:numref:`sec_muon` 追问：能否把每个二维权重矩阵作为整体算子（而非逐条目）归一化其更新，做得比这更好？

## Summary

**AdaGrad** scales each coordinate inversely by the root of its cumulative squared gradients, **RMSProp** replaces that unbounded sum with a leaky exponential moving average $\mathbf{v}_t$, and **Adam** adds first-moment momentum $\mathbf{m}_t$ together with bias corrections $1 - \beta_1^t$ and $1 - \beta_2^t$. Dividing $\hat{\mathbf{m}}_t$ by $\sqrt{\hat{\mathbf{v}}_t}$ makes Adam invariant to diagonal rescaling of the gradient, turning $\eta$ into a direct coordinate step length in parameter space and equalizing update magnitudes across Transformer parameter groups whose raw gradients differ by $15\text{--}40\times$. **AdamW** decouples weight decay $\mathbf{x}_{t+1} = (1 - \eta\lambda)\mathbf{x}_t - \eta\hat{\mathbf{m}}_t/(\sqrt{\hat{\mathbf{v}}_t}+\epsilon)$ from the adaptive preconditioner, establishing a uniform decay timescale $\tau = 1/(\eta\lambda)$, an equilibrium weight RMS proportional to $\sqrt{\eta/(2\lambda)}$, and a steady relative angular step proportional to $\sqrt{2\eta\lambda}$. Standard recipes decay only 2D weight matrices while exempting 1D biases and normalization parameters (and, following OLMo 2, embedding tables), with $(\mathbf{m}_t, \mathbf{v}_t)$ accounting for $8$ of the $16$ bytes per trainable parameter in `float32`.

## Exercises

1. [code] **Coordinate rotation vs. diagonal scale invariance.**
    1. Verify with `adam_2d` on `d2l.f_valley` that Adam is invariant to rescaling the objective by $c > 0$ (for $c \gg \epsilon$) and to changing $\lambda_2$ from $4$ to $400$.
    1. Rotate the valley by $45^\circ$ via $f(\mathbf{x}) = 0.05(x_1 + x_2)^2 + (x_1 - x_2)^2$. Run `adagrad_2d`, `rmsprop_2d`, and `adam_2d` at $\eta = 0.4$ for $2{,}000$ steps on the unrotated and rotated valleys (and with $\lambda_2 = 400$), and explain why rotating the eigenbasis away from the coordinate axes restores ill-conditioning for diagonal preconditioners.
   :exlabel:`ex_adam-rotation`

1. [code] **Constant-rate limit cycles and AMSGrad.** ●
    1. Show that if a 1D coordinate alternates as $x_t = (-1)^t a$ on $f(x) = \frac{\lambda}{2}x^2$ under Adam, its amplitude is $a = \frac{1-\beta_1}{1+\beta_1}\frac{\eta}{2}$ independent of $\lambda$.
    1. Run `adam_2d` on `f_valley` for $20{,}000$ steps and explain why the iterate approaches within $10^{-40}$ of the origin while $\hat{v}_t$ remembers the initial gradients, then gets ejected once $\hat{v}_t$ decays below the momentum stability threshold. Verify that replacing $\hat{v}_t$ with $\max_{s \le t} \hat{v}_s$ (AMSGrad) prevents the ejection.
   :exlabel:`ex_adam-constant-rate`

1. [extended] **Frequent and rare tokens and per-group learning rates.**
    1. Following :citet:`Kunstner.Yadav.Milligan.ea.2024`, partition the $256$ byte values of `WikiText103` into frequent ($\ge 0.1\%$) and rare ($< 0.1\%$) tokens, and compare validation loss on each group under tuned SGD with momentum, Adam, and sign descent with momentum ($\eta\,\operatorname{sign}(\mathbf{m}_t)$).
       :exlabel:`ex_adam-frequent-and-rare-tokens`
    1. Assign separate learning rates to the three parameter groups of `TinyLM` (embeddings, 2D matrices, 1D vectors) under SGD with momentum, and measure how much of the SGD–Adam gap is closed by group-level versus coordinate-level scaling.
       :exlabel:`ex_adam-per-group-learning-rates`

1. [code] **Adversarial periodic gradients and second-moment repairs.** On the 3-periodic sequence $f_t(x) = 4x$ ($t \equiv 1 \pmod 3$) and $f_t(x) = -x$ otherwise on $x \in [-1, 1]$ :cite:`Reddi.Kale.Kumar.2019`, run Adam with $\beta_1 = 0, \beta_2 = 1/17, \eta_t = 0.5/\sqrt{t}$ and compare it against AMSGrad and Yogi :cite:`Zaheer.Reddi.Sachan.ea.2018`.
   :exlabel:`ex_adam-two-repairs-variance-estimate`

1. **Two limits of AdamW and rotational equilibrium.**
   :exlabel:`ex_adamw-two-limits`
    1. For $x_{t+1} = (1 - \eta\lambda)x_t - \eta n_t$, derive the deterministic equilibrium $|x_\infty| = 1/\lambda$ when $n_t = -1$ is constant, the zero-mean noise equilibrium $\mathbb{E}[x_\infty^2] \approx \eta/(2\lambda)$ when $n_t$ is i.i.d. with $\mathbb{E}[n_t]=0, \mathbb{E}[n_t^2]=1$, and the mixed equilibrium $\mathbb{E}[x_\infty^2] \approx \bar{n}^2/\lambda^2 + \eta/(2\lambda)$ when $n_t = \bar{n} + \xi_t$.
    1. Simulate $\mathbf{x}_{t+1} = (1 - \eta\lambda)\mathbf{x}_t - \eta\mathbf{u}_t$ in $\mathbb{R}^{1000}$ with $\mathbf{u}_t \perp \mathbf{x}_t$ :cite:`Kosson.Messmer.Jaggi.2024` to verify that the equilibrium RMS matches $\sqrt{\eta/(2\lambda)}$ and the per-step rotation angle matches $\sqrt{2\eta\lambda}$.

1. [code] **Joint $(\eta, \lambda)$ search and parameter-group exemptions.** ●
    1. Train `TinyLM` on $8{,}000$ overlapping windows of `d2l.TimeMachine` for $800$ steps across a grid of $\eta \in \{10^{-3}, 3 \times 10^{-3}, 10^{-2}\}$ and $\lambda$, comparing parametrization by $\lambda$ versus per-step shrinkage $s = \eta\lambda$.
       :exlabel:`ex_adamw-joint-search`
    1. Compare validation perplexity on `WikiText103` at $\lambda \in \{0.5, 1.0\}$ when decaying all parameters versus decaying only 2D weight matrices (:numref:`subsec_adamw-what-not-to-decay`), and identify whether exempting embeddings or 1D vectors accounts for most of the gain.
       :exlabel:`ex_adamw-exemptions`

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/1078)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/1079)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §9.5]{.kicker}

Adaptive Learning-Rate Methods: AdaGrad, RMSProp, Adam, and AdamW<br>**per-coordinate RMS scaling · bias correction · step-length invariance · decoupled weight decay · timescale & equilibrium norm**
:::
:::

::: {.slide title="Why Transformers Need Per-Coordinate Learning Rates"}
[Motivation]{.kicker}

::: {.cols .vc}
::: {.col}
- **40× cross-layer gradient disparity:** In a Transformer, raw gradient magnitudes differ by $15\text{--}40\times$ across token embeddings, attention projections, MLP layers, and LayerNorm parameters—starving embeddings under any scalar SGD step size.
- **Adaptive RMS preconditioning:** Dividing each coordinate's update by its historical RMS gradient scale turns $\eta$ into a **direct coordinate step length in parameter space** ($\eta^\star \approx 3 \times 10^{-3}$ vs. $0.5$ for SGD) and requires **decoupling weight decay** (AdamW).
:::

::: {.col .fig .big}
@fig:ch09-opt-adam-layer-scales
:::
:::
:::

::: {.slide title="AdaGrad: Cumulative Squared-Gradient Preconditioning"}
[Per-Coordinate Scaling]{.kicker}

::: {.cols .vc}
::: {.col}
**AdaGrad** (Duchi et al., 2011) accumulates the running elementwise sum of squared gradients $\mathbf{s}_t = \mathbf{s}_{t-1} + \mathbf{g}_t^2$ from $\mathbf{s}_0 = \mathbf{0}$ and scales each coordinate inversely by $\sqrt{\mathbf{s}_t + \epsilon}$:

$$\mathbf{x}_{t+1} = \mathbf{x}_t - \frac{\eta}{\sqrt{\mathbf{s}_t + \epsilon}} \odot \mathbf{g}_t$$

- **Rare vs. frequent features:** Infrequently updated coordinates (e.g., rare token embeddings) keep a small denominator $\sqrt{s_{t,i}}$ and take full steps whenever their feature appears.
- **Automatic axis-aligned preconditioning:** Because $|g_i| = \lambda_i |x_i|$ is proportional to curvature, dividing by $\sqrt{s_{t,i}}$ cancels the $\kappa = 20$ disparity between $x_1$ and $x_2$ on the valley.

@!adam-per-coordinate-learning-rates-1[out=1]
:::

::: {.col .fig}
@!adam-per-coordinate-learning-rates-1[out=2]
:::
:::
:::

::: {.slide title="RMSProp: Leaky Moving Averages of Squared Gradients"}
[Forgetting Ancient Gradients]{.kicker}

::: {.cols .vc}
::: {.col}
- **Why AdaGrad stalls on deep networks:** Because $\mathbf{s}_t = \sum_{s=1}^t \mathbf{g}_s^2$ grows monotonically without bound ($\mathbf{s}_t \propto t$), AdaGrad's effective step size decays as $O(t^{-1/2})$ and prematurely halts learning.
- **RMSProp** (Tieleman & Hinton, 2012) replaces the cumulative sum with an exponential moving average (EMA) over a memory window of $\tau_2 = \frac{1}{1-\beta_2}$ steps:
  $$\mathbf{v}_t = \beta_2\,\mathbf{v}_{t-1} + (1 - \beta_2)\,\mathbf{g}_t^2$$
- By forgetting ancient gradients ($\beta_2 = 0.9 \implies 10$-step window), RMSProp maintains a non-vanishing step size and converges rapidly on the valley at $\eta = 0.4$.

@!adam-rmsprop-forgetting-on-purpose-1[out=1]
:::

::: {.col .fig}
@!adam-rmsprop-forgetting-on-purpose-1[out=2]
:::
:::
:::

::: {.slide title="Two Consequences of Uncorrected RMS Normalization"}
[Early Jumps & Late Oscillation]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. Cold-start step amplification:** From $\mathbf{v}_0 = \mathbf{0}$, step 1 evaluates $\mathbf{v}_1 = (1-\beta_2)\mathbf{g}_1^2$, producing an oversized jump $|\Delta x_{1,i}| = \frac{\eta}{\sqrt{1-\beta_2}}$ ($3.16\,\eta$ at $\beta_2=0.9$; **$31.6\,\eta$** at $\beta_2=0.999$).
- **2. Non-vanishing late-stage steps:** Near a minimum where $|g_t|$ is locally steady, $\sqrt{v_t} \approx |g_t|$ and the update becomes $-\eta\,\operatorname{sign}(g_t)$ of fixed length $\eta$, hopping within $\pm\eta/2$ until $\eta_t \to 0$ (§{sec_scheduler}).
:::

::: {.col .fig .big}
@fig:ch09-opt-adam-cold-start-jump
:::
:::
:::

::: {.slide title="Adam: First and Second Moments with Bias Correction"}
[Adaptive Moment Estimation]{.kicker}

::: {.cols .vc}
::: {.col}
- **Dual moving averages ($\mathbf{m}_0 = \mathbf{v}_0 = \mathbf{0}$):**
  $$\mathbf{m}_t = \beta_1\mathbf{m}_{t-1} + (1-\beta_1)\mathbf{g}_t, \quad \mathbf{v}_t = \beta_2\mathbf{v}_{t-1} + (1-\beta_2)\mathbf{g}_t^2$$
- **Bias-corrected update:**
  $$\hat{\mathbf{m}}_t = \frac{\mathbf{m}_t}{1-\beta_1^t}, \quad \hat{\mathbf{v}}_t = \frac{\mathbf{v}_t}{1-\beta_2^t}, \quad \mathbf{x}_{t+1} = \mathbf{x}_t - \eta\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t}+\epsilon}$$
- Dividing by $1 - \beta^t$ normalizes the geometric weights at every step $t \ge 1$ (defaults: $\beta_1 = 0.9, \beta_2 \in \{0.95, 0.999\}, \epsilon = 10^{-8}$).
:::

::: {.col .fig}
@fig:ch09-opt-adam-dual-moments
:::
:::
:::

::: {.slide title="Scale Invariance: η Is a Direct Coordinate Step Length"}
[Geometry of Adam]{.kicker}

::: {.cols .vc}
::: {.col}
- **Exact step-1 magnitude:** At $t = 1$, $\hat{\mathbf{m}}_1 = \mathbf{g}_1$ and $\hat{\mathbf{v}}_1 = \mathbf{g}_1^2$, so for $\sqrt{\hat{v}_{1,i}} \gg \epsilon$:
  $$\Delta x_{1,i} = -\eta\,\frac{g_{1,i}}{|g_{1,i}|} = -\eta\,\operatorname{sign}(g_{1,i})$$
  Every coordinate moves by **$\pm\eta$** on step 1 ($45^\circ$ diagonal on the valley).
- **Diagonal scale invariance:** Multiplying the loss or rescaling coordinate $i$ by $c > 0$ scales $g_{t,i} \to c\,g_{t,i}$, $\hat{m}_{t,i} \to c\,\hat{m}_{t,i}$, and $\sqrt{\hat{v}_{t,i}} \to c\sqrt{\hat{v}_{t,i}}$, canceling $c$ from the ratio.
- **Step-length bounds:** Persistent gradients step by $\approx \eta$; zero-mean noise steps by $\approx \eta\sqrt{\frac{1-\beta_1}{1+\beta_1}} \approx 0.23\,\eta$.
:::

::: {.col .fig}
@!adam-adam-on-the-valley-1
:::
:::
:::

::: {.slide title="Implementing Adam from Scratch"}
[Code Implementation]{.kicker}

每个可训练参数张量保存一个步计数器 $t$ 和与其形状相同的两个缓冲区 $(\mathbf{m}, \mathbf{v})$：

@-adam-adam-both-moments-debiased-1
:::

::: {.slide title="40× Gradient Disparity vs. 2× Adam Step Disparity"}
[Gradient Scales in TinyLM]{.kicker}

- Measuring the RMS gradient magnitude across $10$ minibatches for all $8$ functional parameter groups of `TinyLM` reveals why scalar-LR SGD struggles:
  - **At step 0:** Raw gradient RMS spans a **$40\times$ range** (from $2 \times 10^{-4}$ on `token_emb` to $7 \times 10^{-3}$ on `biases`).
  - **At step 500:** Gradient RMS still spans a **$15\times$ range**.
- **Adam's equalization:** Dividing by $\sqrt{\hat{\mathbf{v}}_t}$ compresses the actual RMS parameter update $\|\Delta\mathbf{x}\|_{\text{RMS}}/\eta$ across all $8$ groups into a tight **$2\times$ band ($0.12\text{--}0.28\,\eta$)**.

@!adam-gradient-scales-in-a-network-2
:::

::: {.slide title="Learning-Rate Sweep: Adam vs. SGD with Momentum" layout="tall-output"}
[3-Seed Grid Comparison]{.kicker}

- We sweep SGD with momentum ($\beta = 0.9$) across $\eta \in \{0.1, 0.3, 0.5, 1.0\}$ and Adam across $\eta \in \{3{\times}10^{-4}, 10^{-3}, 3{\times}10^{-3}, 10^{-2}, 3{\times}10^{-2}\}$ over $3$ seeds ($2{,}000$ steps on `TinyLM`):
  - **100× nominal scale shift:** SGD's best rate is $\eta = 0.3$, whereas Adam's is $\eta = 3 \times 10^{-3}$ ($\approx 0.1 \times \frac{0.3}{\text{scale}}$).
  - **Graceful high-LR degradation:** SGD mostly diverges to `inf` at $\eta = 0.5$ (less than $2\times$ above its optimum), whereas Adam remains finite even at $\eta = 3 \times 10^{-2}$ ($10\times$ above its optimum) because its step length is bounded by $\eta$.

@!adam-the-race-on-the-language-model-2
:::

::: {.slide title="Adam Reaches Target Loss in Half the Steps of SGD"}
[Speed, Range, and Stability]{.kicker}

::: {.cols .vc}
::: {.col}
- Comparing the $3$ runs at each optimizer's best learning rate shows three decisive advantages for Adam on `TinyLM`:
  1. **Convergence speed:** Reaches $1.8$ nats in **$650\text{--}775$ steps** vs. $1{,}125\text{--}1{,}550+$ steps for SGD+momentum.
  2. **Usable LR window (within $+0.15$ nats):** **$10\times$ range** ($10^{-3}$ to $10^{-2}$) vs. one or two grid points ($0.1$--$0.3$) for SGD.
  3. **Spike resilience:** Worst single-step loss rise stays at about $0.2$ nats under Adam in every run vs. up to $1\text{--}1.7$ nats under SGD.
:::

::: {.col .fig}
@!adam-the-race-on-the-language-model-3[out=2]
:::
:::

@!adam-the-race-on-the-language-model-3[out=1]
:::

::: {.slide title="Sign Descent, Role of ε, and Small-β₂ Pathologies"}
[Mechanics & Edge Cases]{.kicker}

::: {.cols .vc}
::: {.col}
- **Adam as smoothed sign descent:** Setting $\beta_1 = \beta_2 = 0, \epsilon = 0$ gives $\mathbf{x}_{t+1} = \mathbf{x}_t - \eta\,\operatorname{sign}(\mathbf{g}_t)$; adding momentum matches Adam's lead over SGD on Transformers (Kunstner et al., 2023).
- **$\epsilon$ as a maximum-LR cap:** $\frac{\eta}{\sqrt{\hat{v}_{t,i}} + \epsilon} \le \frac{\eta}{\epsilon}$; for $\epsilon \gg \sqrt{\hat{v}_{t,i}}$, Adam reduces to SGD with momentum at rate $(1-\beta_1)\eta/\epsilon$.
- **Why $\beta_2$ must not be too small (Reddi et al., 2018):** A short-memory $\beta_2$ lets rare large gradients inflate $\sqrt{v_t}$ while small opposite gradients step further; keeping $\beta_2 \in [0.95, 0.999]$ prevents this.
:::

::: {.col .fig .big}
@fig:ch09-opt-adam-sign-and-eps
:::
:::
:::

::: {.slide title="Why Standard ℓ₂ Regularization Breaks Under Adam"}
[Coupled vs. Decoupled Decay]{.kicker}

::: {.cols .vc}
::: {.col}
- **Coupled $\ell_2$ penalty inside Adam ($\mathbf{g}_t \leftarrow \mathbf{g}_t + \lambda\mathbf{x}_t$):** Divides the decay penalty by each coordinate's preconditioner:
  $$\Delta x_{t,i}^{\text{decay}} = -\frac{\eta\,\lambda}{\sqrt{\hat{v}_{t,i}} + \epsilon}\; x_{t,i}$$
- **Pathology:** Weights with small loss gradients are decayed up to $10^3\times$ more harshly than active weights—or normalize the penalty by itself to collapse $x_{t,i} \to 0$ at speed $\eta$/step.
:::

::: {.col .fig}
@fig:ch09-opt-adam-coupled-vs-decoupled
:::
:::
:::

::: {.slide title="AdamW: Decoupling Weight Decay from the Preconditioner"}
[Loshchilov & Hutter (2019)]{.kicker}

**AdamW** computes $\hat{\mathbf{m}}_t$ and $\hat{\mathbf{v}}_t$ purely from the data loss gradient $\mathbf{g}_t$ and applies uniform multiplicative shrinkage $(1 - \eta\lambda)$ directly to the weights:

$$\mathbf{x}_{t+1} = (1 - \eta\lambda)\,\mathbf{x}_t - \eta\,\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon}$$

@-adamw-adamw-from-scratch-1
:::

::: {.slide title="Coupled ℓ₂ Collapses Weight Matrices; AdamW Trains"}
[1,000-Step Comparison at λ = 0.1]{.kicker}

::: {.cols .vc}
::: {.col}
- Training `TinyLM` for $1{,}000$ steps at $\eta = 3 \times 10^{-3}$ and $\lambda = 0.1$ from identical initial weights (initial matrix RMS $= 0.0447$):
  - **No decay ($\lambda = 0$):** Final loss **$\approx 1.74$ nats**; matrix RMS grows to $0.108\text{--}0.110$.
  - **Decoupled `AdamW` ($\lambda = 0.1$):** Final loss **$1.72\text{--}1.74$ nats**; matrix RMS bounded at $0.097\text{--}0.100$.
  - **Coupled `Adam + ℓ2` ($\lambda = 0.1$):** Collapses matrix RMS $16\times$ down to **$0.0027\text{--}0.0028$**, erasing internal representations so the model stalls at **$3.15\text{--}3.16$ nats** (unigram byte frequency entropy $3.18$).
:::

::: {.col .fig}
@!adamw-one-number-two-meanings[out=2]
:::
:::

@!adamw-one-number-two-meanings[out=1]
:::

::: {.slide title="Unrolling AdamW: The Decay Timescale τ = 1/(ηλ)"}
[Weights as an EMA of Updates]{.kicker}

::: {.cols .vc}
::: {.col}
- **Unrolled EMA of normalized updates $\mathbf{u}_s = \frac{\hat{\mathbf{m}}_s}{\sqrt{\hat{\mathbf{v}}_s}+\epsilon}$ (Wang & Aitchison, 2025):**
  $$\mathbf{x}_t = (1 - \eta\lambda)^t\,\mathbf{x}_0 - \eta\sum_{s=0}^{t-1} (1 - \eta\lambda)^{t-1-s}\,\mathbf{u}_s$$
- **Weight-decay timescale:** $\tau = \frac{1}{\eta\lambda}$ steps ($3{,}333$ steps at $\eta = 3 \times 10^{-3}, \lambda = 0.1$).
- **Hyperparameter decoupling:** When sweeping $\eta$, hold per-step shrinkage $s = \eta\lambda = 1/\tau$ fixed ($\lambda = s/\eta$).
:::

::: {.col .fig}
@fig:ch09-opt-adam-decay-timescale
:::
:::
:::

::: {.slide title="Equilibrium Weight Norm and Rotational Equilibrium"}
[Steady-State Weight Dynamics]{.kicker}

::: {.cols .vc}
::: {.col}
- **Stochastic norm equilibrium ($t \gtrsim 2\tau$):** Balancing decay $(1-\eta\lambda)x_t$ against unit-RMS steps $-\eta n_t$ gives:
  $$\text{RMS}(\mathbf{x}_\infty) \approx \sqrt{\frac{\eta}{2\lambda}}$$
- **Why $\lambda = 0$ slows angular learning:** Without decay, $\text{RMS}(\mathbf{x}_t) \propto \eta\sqrt{t}$ grows via random walk, shrinking the relative angular step across scale-invariant LayerNorm sublayers as $1/\sqrt{t}$.
- **Rotational equilibrium (Kosson et al., 2024):** Under AdamW, $\frac{\eta}{\text{RMS}(\mathbf{x}_\infty)} \approx \sqrt{2\eta\lambda}$ stays constant across layers.
:::

::: {.col .fig}
@fig:ch09-opt-adam-rotational-eq
:::
:::
:::

::: {.slide title="Parameters Exempt from Weight Decay and State Memory"}
[Parameter Groups & 16-Byte Footprint]{.kicker}

::: {.cols .vc}
::: {.col}
- **Decay only 2D internal projection matrices ($90\%$ of `TinyLM`):** the first exemption is standard, the second follows OLMo 2.
  - **Exempt 1D biases & LayerNorm scales/shifts ($\lambda = 0$):** LayerNorm gains control feature variance directly around $1.0$; decaying them distorts activations.
  - **Exempt token & positional embeddings ($\lambda = 0$):** Rare token rows receive gradients only when sampled, so every-step decay collapses rare embeddings and inflates downstream LayerNorm gradients (OLMo 2, 2025).
- **16 bytes per parameter in `float32`:** Weight ($4\text{ B}$) $+$ Gradient ($4\text{ B}$) $+$ AdamW state $\mathbf{m}, \mathbf{v}$ ($8\text{ B}$) $= 16\text{ B}$ ($8\text{ GB}$ of optimizer state alone for a $1\text{B}$-parameter model).
:::

::: {.col .fig}
@-adamw-what-not-to-decay-1
:::
:::
:::

::: {.slide title="Concept Check: Bias Correction, Timescales, and VRAM"}
[Check Your Understanding]{.kicker}

用三个具体计算检验你的理解：

1. **Missing bias correction:** If you run Adam with $\beta_1 = 0.9, \beta_2 = 0.999, \eta = 10^{-3}$ *without* bias correction, what is the magnitude of the parameter update $|\Delta x_{1,i}|$ on step $t = 1$ compared to corrected Adam?
2. **Timescale & relative step invariance:** A run uses AdamW at $\eta = 3 \times 10^{-3}$ and $\lambda = 0.5$. If you halve the learning rate to $\eta = 1.5 \times 10^{-3}$ and double weight decay to $\lambda = 1.0$, how do the decay timescale $\tau$, the equilibrium weight RMS, and the relative angular step $\eta / \text{RMS}$ change?
3. **VRAM accounting:** You train a $7$-billion-parameter Transformer with AdamW keeping master weights, gradients, and $(\mathbf{m}, \mathbf{v})$ in `float32`. How many gigabytes do these static buffers occupy before activations?

::: {.d2l-note .fragment .fade-up}
**Answers:**

1. Without bias correction, $|\Delta x_{1,i}| = \eta\frac{1 - \beta_1}{\sqrt{1 - \beta_2}} = \eta\frac{0.1}{\sqrt{0.001}} \approx$ **$3.16\,\eta = 3.16 \times 10^{-3}$** ($3.16\times$ larger than corrected Adam's exact step length $\eta = 10^{-3}$).
2. Because $\eta\lambda = 1.5 \times 10^{-3}$ is invariant, both the **timescale $\tau = \frac{1}{\eta\lambda} \approx 667$ steps** and the **relative angular step $\sqrt{2\eta\lambda} \approx 0.055$** stay **unchanged**, while the equilibrium norm $\sqrt{\eta/(2\lambda)}$ **halves** (which scale-invariant LayerNorm sublayers ignore).
3. At $16\text{ bytes/parameter}$, static memory is $7 \times 10^9 \times 16\text{ B} =$ **$112\text{ GB}$**, of which **$56\text{ GB}$ ($50\%$)** is the AdamW state $(\mathbf{m}, \mathbf{v})$.
:::
:::

::: {.slide title="Summary: Adaptive Coordinate Methods and AdamW"}
[Key Takeaways]{.kicker}

| Optimizer / Concept | Mathematical Update / Invariant | Memory & Timescale | Deep Learning Role |
| :--- | :--- | :--- | :--- |
| **AdaGrad** | $\mathbf{s}_t = \mathbf{s}_{t-1} + \mathbf{g}_t^2,\; \Delta\mathbf{x}_t = -\frac{\eta}{\sqrt{\mathbf{s}_t+\epsilon}}\odot\mathbf{g}_t$ | $1$ buffer ($4\text{ B}$/param); step decays as $O(t^{-1/2})$ | Sparse convex features; stalls on deep non-convex networks |
| **RMSProp** | $\mathbf{v}_t = \beta_2\mathbf{v}_{t-1} + (1-\beta_2)\mathbf{g}_t^2$ | $1$ buffer; scale window $\tau_2 = \frac{1}{1-\beta_2}$ | Non-vanishing adaptive steps; lacks momentum & bias correction |
| **Adam** | $\hat{\mathbf{m}}_t = \frac{\mathbf{m}_t}{1-\beta_1^t},\; \hat{\mathbf{v}}_t = \frac{\mathbf{v}_t}{1-\beta_2^t},\; \Delta\mathbf{x}_t = -\eta\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t}+\epsilon}$ | $2$ buffers ($8\text{ B}$/param); $\tau_1 = 10, \tau_2 = 1{,}000$ | Invariant to diagonal rescaling; equalizes $40\times$ layer gradient spread |
| **AdamW** | $\mathbf{x}_{t+1} = (1 - \eta\lambda)\mathbf{x}_t - \eta\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t}+\epsilon}$ | Decay timescale $\tau = \frac{1}{\eta\lambda}$ | Bypasses $\sqrt{\hat{v}_t}$ scaling; decay 2D weight matrices only |
| **Equilibrium Norm** | $\text{RMS}(\mathbf{x}_\infty) \approx \sqrt{\frac{\eta}{2\lambda}},\quad \frac{\eta}{\text{RMS}(\mathbf{x}_\infty)} \approx \sqrt{2\eta\lambda}$ | Settles after $\sim 2\tau = \frac{2}{\eta\lambda}$ steps | Prevents $\sqrt{t}$ weight growth and $1/\sqrt{t}$ effective LR decay |
:::

