# Adam 与 AdamW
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

## 逐坐标自适应学习率

### AdaGrad 与 RMSProp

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

### Adam 与偏差校正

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

### 优化器状态内存
:label:`subsec_adamw-memory`

最后，维护两个逐参数缓冲区 $(\mathbf{m}_t, \mathbf{v}_t)$ 使静态参数内存占用翻倍。在 32 位浮点（每标量 $4$ 字节）下，每个可训练参数需要 **$16$ 字节**设备内存：参数 $\mathbf{x}$ 占 $4$ 字节、梯度 $\mathbf{g}$ 占 $4$ 字节、AdamW 状态 $(\mathbf{m}, \mathbf{v})$ 占 $8$ 字节（:numref:`sec_memory_precision`）。对 $10^9$ 参数的模型，仅优化器状态就在存储任何激活之前消耗 $8\text{ GB}$。冻结参数（不把它们纳入优化器）或量化/分解 $(\mathbf{m}, \mathbf{v})$ 可直接消除或压缩这每参数 $8$ 字节的开销。

AdamW 独立归一化每个权重条目，而二维权重矩阵对激活向量是线性算子。:numref:`sec_muon` 追问：能否把每个二维权重矩阵作为整体算子（而非逐条目）归一化其更新，做得比这更好？

## 小结

**AdaGrad** 按累积平方梯度的根对每个坐标取倒数缩放，**RMSProp** 用带泄漏的指数加权移动平均 $\mathbf{v}_t$ 取代这个无界的和，而 **Adam** 在此之上加入一阶矩动量 $\mathbf{m}_t$ 以及偏差校正 $1 - \beta_1^t$ 与 $1 - \beta_2^t$。将 $\hat{\mathbf{m}}_t$ 除以 $\sqrt{\hat{\mathbf{v}}_t}$ 使 Adam 对梯度的对角重缩放不变，让 $\eta$ 成为参数空间中直接的坐标步长，并使原始梯度相差 $15\text{--}40\times$ 的各 Transformer 参数组获得相当的更新幅度。**AdamW** 把权重衰减 $\mathbf{x}_{t+1} = (1 - \eta\lambda)\mathbf{x}_t - \eta\hat{\mathbf{m}}_t/(\sqrt{\hat{\mathbf{v}}_t}+\epsilon)$ 与自适应预条件器解耦，确立了一致的衰减时间尺度 $\tau = 1/(\eta\lambda)$、正比于 $\sqrt{\eta/(2\lambda)}$ 的平衡权重 RMS，以及正比于 $\sqrt{2\eta\lambda}$ 的稳定相对角步长。标准配方只衰减二维权重矩阵，而豁免一维偏置与归一化参数（并且遵照 OLMo 2，也豁免嵌入表），其中 $(\mathbf{m}_t, \mathbf{v}_t)$ 占 `float32` 下每个可训练参数 $16$ 字节中的 $8$ 字节。

## 练习

1. [code] **坐标旋转与对角尺度不变性。**
    1. 用 `adam_2d` 在 `d2l.f_valley` 上验证：Adam 对目标函数乘以 $c > 0$（$c \gg \epsilon$ 时）以及把 $\lambda_2$ 从 $4$ 改为 $400$ 均保持不变。
    1. 通过 $f(\mathbf{x}) = 0.05(x_1 + x_2)^2 + (x_1 - x_2)^2$ 把谷地旋转 $45^\circ$。在未旋转与旋转后的谷地上（以及 $\lambda_2 = 400$ 时）以 $\eta = 0.4$ 运行 `adagrad_2d`、`rmsprop_2d` 与 `adam_2d` 各 $2{,}000$ 步，并解释为什么把特征基旋离坐标轴会让对角预条件器重新面对病态问题。
   :exlabel:`ex_adam-rotation`

1. [code] **恒定速率的极限环与 AMSGrad。** ●
    1. 证明：在 $f(x) = \frac{\lambda}{2}x^2$ 上，若一维坐标在 Adam 下按 $x_t = (-1)^t a$ 交替，则其幅度 $a = \frac{1-\beta_1}{1+\beta_1}\frac{\eta}{2}$ 与 $\lambda$ 无关。
    1. 在 `f_valley` 上运行 `adam_2d` $20{,}000$ 步，解释为什么迭代点会逼近到距原点 $10^{-40}$ 以内（此时 $\hat{v}_t$ 仍记得初始梯度），随后在 $\hat{v}_t$ 衰减到低于动量稳定性阈值时被弹射出去。验证把 $\hat{v}_t$ 换成 $\max_{s \le t} \hat{v}_s$（AMSGrad）可阻止这种弹射。
   :exlabel:`ex_adam-constant-rate`

1. [extended] **高频与低频词元及分组学习率。**
    1. 按 :citet:`Kunstner.Yadav.Milligan.ea.2024`，把 `WikiText103` 的 $256$ 个字节值划分为高频（$\ge 0.1\%$）与低频（$< 0.1\%$）词元，并在调优后的带动量 SGD、Adam 以及带动量的符号下降（$\eta\,\operatorname{sign}(\mathbf{m}_t)$）下比较各组上的验证损失。
       :exlabel:`ex_adam-frequent-and-rare-tokens`
    1. 在带动量的 SGD 下为 `TinyLM` 的三个参数组（嵌入、二维矩阵、一维向量）分配不同的学习率，并测量组级缩放与坐标级缩放各自能弥合 SGD–Adam 差距的多大一部分。
       :exlabel:`ex_adam-per-group-learning-rates`

1. [code] **对抗性周期梯度与二阶矩修补。** 在 $x \in [-1, 1]$ 上的 3-周期序列 $f_t(x) = 4x$（$t \equiv 1 \pmod 3$）与其他时刻的 $f_t(x) = -x$ 上 :cite:`Reddi.Kale.Kumar.2019`，以 $\beta_1 = 0, \beta_2 = 1/17, \eta_t = 0.5/\sqrt{t}$ 运行 Adam，并将其与 AMSGrad 及 Yogi :cite:`Zaheer.Reddi.Sachan.ea.2018` 对比。
   :exlabel:`ex_adam-two-repairs-variance-estimate`

1. **AdamW 的两个极限与旋转平衡。**
   :exlabel:`ex_adamw-two-limits`
    1. 对于 $x_{t+1} = (1 - \eta\lambda)x_t - \eta n_t$，推导：$n_t = -1$ 恒定时的确定性平衡 $|x_\infty| = 1/\lambda$；$n_t$ 为独立同分布且 $\mathbb{E}[n_t]=0, \mathbb{E}[n_t^2]=1$ 时的零均值噪声平衡 $\mathbb{E}[x_\infty^2] \approx \eta/(2\lambda)$；以及 $n_t = \bar{n} + \xi_t$ 时的混合平衡 $\mathbb{E}[x_\infty^2] \approx \bar{n}^2/\lambda^2 + \eta/(2\lambda)$。
    1. 在 $\mathbb{R}^{1000}$ 中以 $\mathbf{u}_t \perp \mathbf{x}_t$ 模拟 $\mathbf{x}_{t+1} = (1 - \eta\lambda)\mathbf{x}_t - \eta\mathbf{u}_t$ :cite:`Kosson.Messmer.Jaggi.2024`，验证平衡 RMS 与 $\sqrt{\eta/(2\lambda)}$ 相符，且每步旋转角与 $\sqrt{2\eta\lambda}$ 相符。

1. [code] **$(\eta, \lambda)$ 联合搜索与参数组豁免。** ●
    1. 在 `d2l.TimeMachine` 的 $8{,}000$ 个重叠窗口上以 $800$ 步训练 `TinyLM`，网格遍历 $\eta \in \{10^{-3}, 3 \times 10^{-3}, 10^{-2}\}$ 与 $\lambda$，比较以 $\lambda$ 参数化与以每步收缩量 $s = \eta\lambda$ 参数化两种方式。
       :exlabel:`ex_adamw-joint-search`
    1. 在 $\lambda \in \{0.5, 1.0\}$ 下比较 `WikiText103` 上的验证困惑度：衰减全部参数与只衰减二维权重矩阵（:numref:`subsec_adamw-what-not-to-decay`），并判断豁免嵌入与豁免一维向量哪个贡献了大部分收益。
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

自适应学习率方法：AdaGrad、RMSProp、Adam 与 AdamW<br>**逐坐标 RMS 缩放 · 偏差校正 · 步长不变性 · 解耦权重衰减 · 时间尺度与平衡范数**
:::
:::

::: {.slide title="为什么 Transformers 需要逐坐标学习率"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **40 倍的跨层梯度差异：** 在 Transformer 中，词元嵌入、注意力投影、MLP 层与 LayerNorm 参数的原始梯度幅度相差 $15\text{--}40\times$——在任何标量 SGD 步长下嵌入都会“饥饿”。
- **自适应 RMS 预条件：** 把每个坐标的更新除以其历史 RMS 梯度尺度，使 $\eta$ 成为**参数空间中直接的坐标步长**（$\eta^\star \approx 3 \times 10^{-3}$，而 SGD 为 $0.5$），并要求**解耦权重衰减**（AdamW）。
:::

::: {.col .fig .big}
@fig:ch09-opt-adam-layer-scales
:::
:::
:::

::: {.slide title="AdaGrad：累积平方梯度预条件"}
[逐坐标缩放]{.kicker}

::: {.cols .vc}
::: {.col}
**AdaGrad**（Duchi 等，2011）从 $\mathbf{s}_0 = \mathbf{0}$ 出发累加平方梯度的按元素运行和 $\mathbf{s}_t = \mathbf{s}_{t-1} + \mathbf{g}_t^2$，并按 $\sqrt{\mathbf{s}_t + \epsilon}$ 的倒数缩放每个坐标：

$$\mathbf{x}_{t+1} = \mathbf{x}_t - \frac{\eta}{\sqrt{\mathbf{s}_t + \epsilon}} \odot \mathbf{g}_t$$

- **稀有与常见特征：** 更新不频繁的坐标（如稀有词元嵌入）保持较小的分母 $\sqrt{s_{t,i}}$，只要其特征出现就走满步。
- **自动的轴向对齐预条件：** 由于 $|g_i| = \lambda_i |x_i|$ 与曲率成正比，除以 $\sqrt{s_{t,i}}$ 抵消了谷地上 $x_1$ 与 $x_2$ 之间 $\kappa = 20$ 的差异。

@!adam-per-coordinate-learning-rates-1[out=1]
:::

::: {.col .fig}
@!adam-per-coordinate-learning-rates-1[out=2]
:::
:::
:::

::: {.slide title="RMSProp：平方梯度的泄漏移动平均"}
[遗忘古老梯度]{.kicker}

::: {.cols .vc}
::: {.col}
- **AdaGrad 为何在深层网络上停滞：** 因为 $\mathbf{s}_t = \sum_{s=1}^t \mathbf{g}_s^2$ 单调无界增长（$\mathbf{s}_t \propto t$），AdaGrad 的有效步长按 $O(t^{-1/2})$ 衰减，过早地终止了学习。
- **RMSProp**（Tieleman 与 Hinton，2012）用 $\tau_2 = \frac{1}{1-\beta_2}$ 步记忆窗口上的指数加权移动平均（EMA）取代累积和：
  $$\mathbf{v}_t = \beta_2\,\mathbf{v}_{t-1} + (1 - \beta_2)\,\mathbf{g}_t^2$$
- 通过遗忘古老梯度（$\beta_2 = 0.9 \implies 10$ 步窗口），RMSProp 保持了不消失的步长，并在 $\eta = 0.4$ 的谷地上快速收敛。

@!adam-rmsprop-forgetting-on-purpose-1[out=1]
:::

::: {.col .fig}
@!adam-rmsprop-forgetting-on-purpose-1[out=2]
:::
:::
:::

::: {.slide title="未校正 RMS 归一化的两个后果"}
[早期跳变与后期振荡]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 冷启动的步长放大：** 由 $\mathbf{v}_0 = \mathbf{0}$ 出发，第 1 步算得 $\mathbf{v}_1 = (1-\beta_2)\mathbf{g}_1^2$，产生过大的跳变 $|\Delta x_{1,i}| = \frac{\eta}{\sqrt{1-\beta_2}}$（$\beta_2=0.9$ 时为 $3.16\,\eta$；$\beta_2=0.999$ 时为 **$31.6\,\eta$**）。
- **2. 后期不消失的步长：** 在 $|g_t|$ 局部稳定的最小值附近，$\sqrt{v_t} \approx |g_t|$，更新变为固定长度 $\eta$ 的 $-\eta\,\operatorname{sign}(g_t)$，在 $\pm\eta/2$ 内跳跃，直到 $\eta_t \to 0$（§{sec_scheduler}）。
:::

::: {.col .fig .big}
@fig:ch09-opt-adam-cold-start-jump
:::
:::
:::

::: {.slide title="Adam：带偏差校正的一阶矩与二阶矩"}
[自适应矩估计]{.kicker}

::: {.cols .vc}
::: {.col}
- **双移动平均（$\mathbf{m}_0 = \mathbf{v}_0 = \mathbf{0}$）：**
  $$\mathbf{m}_t = \beta_1\mathbf{m}_{t-1} + (1-\beta_1)\mathbf{g}_t, \quad \mathbf{v}_t = \beta_2\mathbf{v}_{t-1} + (1-\beta_2)\mathbf{g}_t^2$$
- **偏差校正后的更新：**
  $$\hat{\mathbf{m}}_t = \frac{\mathbf{m}_t}{1-\beta_1^t}, \quad \hat{\mathbf{v}}_t = \frac{\mathbf{v}_t}{1-\beta_2^t}, \quad \mathbf{x}_{t+1} = \mathbf{x}_t - \eta\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t}+\epsilon}$$
- 除以 $1 - \beta^t$ 在每一步 $t \ge 1$ 归一化几何权重（默认值：$\beta_1 = 0.9, \beta_2 \in \{0.95, 0.999\}, \epsilon = 10^{-8}$）。
:::

::: {.col .fig}
@fig:ch09-opt-adam-dual-moments
:::
:::
:::

::: {.slide title="尺度不变性：η 是直接的坐标步长"}
[Adam 的几何]{.kicker}

::: {.cols .vc}
::: {.col}
- **第 1 步的精确幅度：** 在 $t = 1$ 时，$\hat{\mathbf{m}}_1 = \mathbf{g}_1$ 且 $\hat{\mathbf{v}}_1 = \mathbf{g}_1^2$，故当 $\sqrt{\hat{v}_{1,i}} \gg \epsilon$ 时：
  $$\Delta x_{1,i} = -\eta\,\frac{g_{1,i}}{|g_{1,i}|} = -\eta\,\operatorname{sign}(g_{1,i})$$
  第 1 步每个坐标移动 **$\pm\eta$**（谷地上的 $45^\circ$ 对角线）。
- **对角尺度不变性：** 把损失乘以 $c > 0$，或把坐标 $i$ 按同一比例重缩放，会使 $g_{t,i} \to c\,g_{t,i}$、$\hat{m}_{t,i} \to c\,\hat{m}_{t,i}$、$\sqrt{\hat{v}_{t,i}} \to c\sqrt{\hat{v}_{t,i}}$，从而在比值中消去 $c$。
- **步长界限：** 持续梯度每步迈 $\approx \eta$；零均值噪声每步迈 $\approx \eta\sqrt{\frac{1-\beta_1}{1+\beta_1}} \approx 0.23\,\eta$。
:::

::: {.col .fig}
@!adam-adam-on-the-valley-1
:::
:::
:::

::: {.slide title="从零实现 Adam"}
[代码实现]{.kicker}

每个可训练参数张量保存一个步计数器 $t$ 和与其形状相同的两个缓冲区 $(\mathbf{m}, \mathbf{v})$：

@-adam-adam-both-moments-debiased-1
:::

::: {.slide title="40 倍梯度差异 vs. 2 倍 Adam 步长差异"}
[TinyLM 中的梯度尺度]{.kicker}

- 在 $10$ 个小批量上测量 `TinyLM` 全部 $8$ 个功能参数组的 RMS 梯度幅度，揭示了标量学习率 SGD 吃力的原因：
  - **第 0 步：** 原始梯度 RMS 跨越 **$40\times$ 的范围**（从 `token_emb` 的 $2 \times 10^{-4}$ 到 `biases` 的 $7 \times 10^{-3}$）。
  - **第 500 步：** 梯度 RMS 仍跨越 **$15\times$ 的范围**。
- **Adam 的均衡化：** 除以 $\sqrt{\hat{\mathbf{v}}_t}$ 把全部 $8$ 个组的实际 RMS 参数更新 $\|\Delta\mathbf{x}\|_{\text{RMS}}/\eta$ 压缩到一个紧凑的 **$2\times$ 区间（$0.12\text{--}0.28\,\eta$）**。

@!adam-gradient-scales-in-a-network-2
:::

::: {.slide title="学习率扫描：Adam 与带动量的 SGD 对比" layout="tall-output"}
[3 个种子的网格对比]{.kicker}

- 我们在 $3$ 个种子上（`TinyLM` 上 $2{,}000$ 步）对带动量的 SGD（$\beta = 0.9$）扫描 $\eta \in \{0.1, 0.3, 0.5, 1.0\}$，对 Adam 扫描 $\eta \in \{3{\times}10^{-4}, 10^{-3}, 3{\times}10^{-3}, 10^{-2}, 3{\times}10^{-2}\}$：
  - **100 倍的名义尺度偏移：** SGD 的最佳学习率是 $\eta = 0.3$，而 Adam 的是 $\eta = 3 \times 10^{-3}$（$\approx 0.1 \times \frac{0.3}{\text{scale}}$）。
  - **高学习率下的温和退化：** SGD 在 $\eta = 0.5$ 时大多发散到 `inf`（仅比其最优值高不到 $2\times$），而 Adam 即使在 $\eta = 3 \times 10^{-2}$（比其最优值高 $10\times$）时仍保持有限，因为其步长以 $\eta$ 为界。

@!adam-the-race-on-the-language-model-2
:::

::: {.slide title="Adam 用 SGD 一半的步数达到目标损失"}
[速度、范围与稳定性]{.kicker}

::: {.cols .vc}
::: {.col}
- 在每个优化器的最佳学习率下比较 $3$ 次运行，可以看出 Adam 在 `TinyLM` 上有三个决定性优势：
  1. **收敛速度：** **$650\text{--}775$ 步**内达到 $1.8$ nats，而 SGD+动量需要 $1{,}125\text{--}1{,}550+$ 步。
  2. **可用学习率窗口（$+0.15$ nats 以内）：** **$10\times$ 的范围**（$10^{-3}$ 到 $10^{-2}$），而 SGD 只有一两个网格点（$0.1$--$0.3$）。
  3. **抗尖峰能力：** Adam 下每次运行的最差单步损失上升约 $0.2$ nats，而 SGD 下高达 $1\text{--}1.7$ nats。
:::

::: {.col .fig}
@!adam-the-race-on-the-language-model-3[out=2]
:::
:::

@!adam-the-race-on-the-language-model-3[out=1]
:::

::: {.slide title="符号下降、ε 的作用与小 β₂ 病态"}
[机制与边界情形]{.kicker}

::: {.cols .vc}
::: {.col}
- **作为平滑符号下降的 Adam：** 取 $\beta_1 = \beta_2 = 0, \epsilon = 0$ 得 $\mathbf{x}_{t+1} = \mathbf{x}_t - \eta\,\operatorname{sign}(\mathbf{g}_t)$；再加入动量，即可复现 Adam 在 Transformer 上对 SGD 的领先（Kunstner 等，2023）。
- **$\epsilon$ 作为学习率上限：** $\frac{\eta}{\sqrt{\hat{v}_{t,i}} + \epsilon} \le \frac{\eta}{\epsilon}$；当 $\epsilon \gg \sqrt{\hat{v}_{t,i}}$ 时，Adam 退化为速率为 $(1-\beta_1)\eta/\epsilon$ 的带动量 SGD。
- **为何 $\beta_2$ 不能太小（Reddi 等，2018）：** 记忆过短的 $\beta_2$ 会让罕见的大梯度抬高 $\sqrt{v_t}$，而小且反向的梯度却走得更远；保持 $\beta_2 \in [0.95, 0.999]$ 即可避免这一点。
:::

::: {.col .fig .big}
@fig:ch09-opt-adam-sign-and-eps
:::
:::
:::

::: {.slide title="为何标准 ℓ₂ 正则化在 Adam 下失效"}
[耦合与解耦衰减]{.kicker}

::: {.cols .vc}
::: {.col}
- **Adam 内部的耦合 $\ell_2$ 惩罚（$\mathbf{g}_t \leftarrow \mathbf{g}_t + \lambda\mathbf{x}_t$）：** 衰减惩罚被每个坐标的预条件器相除：
  $$\Delta x_{t,i}^{\text{decay}} = -\frac{\eta\,\lambda}{\sqrt{\hat{v}_{t,i}} + \epsilon}\; x_{t,i}$$
- **病态：** 损失梯度小的权重所受的衰减比活跃权重严苛至多 $10^3\times$——或者惩罚项被自我归一化，使 $x_{t,i} \to 0$ 以每步 $\eta$ 的速度塌缩。
:::

::: {.col .fig}
@fig:ch09-opt-adam-coupled-vs-decoupled
:::
:::
:::

::: {.slide title="AdamW：把权重衰减与预条件器解耦"}
[Loshchilov 与 Hutter（2019）]{.kicker}

**AdamW** 仅从数据损失梯度 $\mathbf{g}_t$ 计算 $\hat{\mathbf{m}}_t$ 与 $\hat{\mathbf{v}}_t$，并把统一的乘性收缩 $(1 - \eta\lambda)$ 直接作用于权重：

$$\mathbf{x}_{t+1} = (1 - \eta\lambda)\,\mathbf{x}_t - \eta\,\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon}$$

@-adamw-adamw-from-scratch-1
:::

::: {.slide title="耦合 ℓ₂ 使权重矩阵塌缩；AdamW 正常训练"}
[λ = 0.1 时 1,000 步的对比]{.kicker}

::: {.cols .vc}
::: {.col}
- 在 $\eta = 3 \times 10^{-3}$、$\lambda = 0.1$ 下从相同初始权重（初始矩阵 RMS $= 0.0447$）训练 `TinyLM` $1{,}000$ 步：
  - **无衰减（$\lambda = 0$）：** 最终损失 **$\approx 1.74$ nats**；矩阵 RMS 增长到 $0.108\text{--}0.110$。
  - **解耦的 `AdamW`（$\lambda = 0.1$）：** 最终损失 **$1.72\text{--}1.74$ nats**；矩阵 RMS 有界于 $0.097\text{--}0.100$。
  - **耦合的 `Adam + ℓ2`（$\lambda = 0.1$）：** 矩阵 RMS 塌缩 $16\times$ 至 **$0.0027\text{--}0.0028$**，抹去内部表示，使模型停滞在 **$3.15\text{--}3.16$ nats**（一元字节频率熵为 $3.18$）。
:::

::: {.col .fig}
@!adamw-one-number-two-meanings[out=2]
:::
:::

@!adamw-one-number-two-meanings[out=1]
:::

::: {.slide title="展开 AdamW：衰减时间尺度 τ = 1/(ηλ)"}
[作为更新 EMA 的权重]{.kicker}

::: {.cols .vc}
::: {.col}
- **归一化更新 $\mathbf{u}_s = \frac{\hat{\mathbf{m}}_s}{\sqrt{\hat{\mathbf{v}}_s}+\epsilon}$ 的展开 EMA（Wang 与 Aitchison，2025）：**
  $$\mathbf{x}_t = (1 - \eta\lambda)^t\,\mathbf{x}_0 - \eta\sum_{s=0}^{t-1} (1 - \eta\lambda)^{t-1-s}\,\mathbf{u}_s$$
- **权重衰减时间尺度：** $\tau = \frac{1}{\eta\lambda}$ 步（$\eta = 3 \times 10^{-3}, \lambda = 0.1$ 时为 $3{,}333$ 步）。
- **超参数解耦：** 扫描 $\eta$ 时保持每步收缩量 $s = \eta\lambda = 1/\tau$ 固定（$\lambda = s/\eta$）。
:::

::: {.col .fig}
@fig:ch09-opt-adam-decay-timescale
:::
:::
:::

::: {.slide title="平衡权重范数与旋转平衡"}
[稳态权重动力学]{.kicker}

::: {.cols .vc}
::: {.col}
- **随机范数平衡（$t \gtrsim 2\tau$）：** 让衰减 $(1-\eta\lambda)x_t$ 与单位 RMS 的步长 $-\eta n_t$ 相抵：
  $$\text{RMS}(\mathbf{x}_\infty) \approx \sqrt{\frac{\eta}{2\lambda}}$$
- **为何 $\lambda = 0$ 减慢角向学习：** 没有衰减时，$\text{RMS}(\mathbf{x}_t) \propto \eta\sqrt{t}$ 经随机游走增长，把跨尺度不变 LayerNorm 子层的相对角步长按 $1/\sqrt{t}$ 缩小。
- **旋转平衡（Kosson 等，2024）：** 在 AdamW 下，$\frac{\eta}{\text{RMS}(\mathbf{x}_\infty)} \approx \sqrt{2\eta\lambda}$ 跨层保持恒定。
:::

::: {.col .fig}
@fig:ch09-opt-adam-rotational-eq
:::
:::
:::

::: {.slide title="豁免权重衰减的参数与状态内存"}
[参数组与 16 字节占用]{.kicker}

::: {.cols .vc}
::: {.col}
- **只衰减二维内部投影矩阵（`TinyLM` 的 $90\%$）：** 第一条豁免是标准做法，第二条遵照 OLMo 2。
  - **豁免一维偏置与 LayerNorm 缩放/平移（$\lambda = 0$）：** LayerNorm 增益直接在 $1.0$ 附近控制特征方差；衰减它们会扭曲激活。
  - **豁免词元与位置嵌入（$\lambda = 0$）：** 稀有词元行只在被采样时才收到梯度，因此每步衰减会使稀有嵌入塌缩并抬高下游 LayerNorm 的梯度（OLMo 2，2025）。
- **`float32` 下每参数 16 字节：** 权重（$4\text{ B}$）$+$ 梯度（$4\text{ B}$）$+$ AdamW 状态 $\mathbf{m}, \mathbf{v}$（$8\text{ B}$）$= 16\text{ B}$（对 $1\text{B}$ 参数的模型，仅优化器状态就占 $8\text{ GB}$）。
:::

::: {.col .fig}
@-adamw-what-not-to-decay-1
:::
:::
:::

::: {.slide title="概念检查：偏差校正、时间尺度与 VRAM"}
[检验你的理解]{.kicker}

用三个具体计算检验你的理解：

1. **缺失偏差校正：** 若以 $\beta_1 = 0.9, \beta_2 = 0.999, \eta = 10^{-3}$ 运行 Adam 而*不做*偏差校正，第 $t = 1$ 步的参数更新幅度 $|\Delta x_{1,i}|$ 相比校正后的 Adam 是多少？
2. **时间尺度与相对步长不变性：** 某次运行使用 $\eta = 3 \times 10^{-3}$、$\lambda = 0.5$ 的 AdamW。若把学习率减半到 $\eta = 1.5 \times 10^{-3}$、把权重衰减加倍到 $\lambda = 1.0$，衰减时间尺度 $\tau$、平衡权重 RMS 和相对角步长 $\eta / \text{RMS}$ 各如何变化？
3. **VRAM 计算：** 你用 AdamW 训练一个 $7$ 十亿参数的 Transformer，主权重、梯度与 $(\mathbf{m}, \mathbf{v})$ 都以 `float32` 保存。在激活之前，这些静态缓冲区占用多少 GB？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 无偏差校正时，$|\Delta x_{1,i}| = \eta\frac{1 - \beta_1}{\sqrt{1 - \beta_2}} = \eta\frac{0.1}{\sqrt{0.001}} \approx$ **$3.16\,\eta = 3.16 \times 10^{-3}$**（比校正后 Adam 精确的步长 $\eta = 10^{-3}$ 大 $3.16\times$）。
2. 由于 $\eta\lambda = 1.5 \times 10^{-3}$ 不变，**时间尺度 $\tau = \frac{1}{\eta\lambda} \approx 667$ 步**与**相对角步长 $\sqrt{2\eta\lambda} \approx 0.055$** 都**保持不变**，而平衡范数 $\sqrt{\eta/(2\lambda)}$ **减半**（尺度不变的 LayerNorm 子层对此不敏感）。
3. 在 $16\text{ bytes/parameter}$ 下，静态内存为 $7 \times 10^9 \times 16\text{ B} =$ **$112\text{ GB}$**，其中 **$56\text{ GB}$（$50\%$）**是 AdamW 状态 $(\mathbf{m}, \mathbf{v})$。
:::
:::

::: {.slide title="小结：自适应坐标方法与 AdamW"}
[要点回顾]{.kicker}

| 优化器/概念 | 数学更新/不变量 | 内存与时间尺度 | 深度学习中的角色 |
| :--- | :--- | :--- | :--- |
| **AdaGrad** | $\mathbf{s}_t = \mathbf{s}_{t-1} + \mathbf{g}_t^2,\; \Delta\mathbf{x}_t = -\frac{\eta}{\sqrt{\mathbf{s}_t+\epsilon}}\odot\mathbf{g}_t$ | $1$ 个缓冲区（每参数 $4\text{ B}$）；步长按 $O(t^{-1/2})$ 衰减 | 稀疏凸特征；在深层非凸网络上停滞 |
| **RMSProp** | $\mathbf{v}_t = \beta_2\mathbf{v}_{t-1} + (1-\beta_2)\mathbf{g}_t^2$ | $1$ 个缓冲区；尺度窗口 $\tau_2 = \frac{1}{1-\beta_2}$ | 不消失的自适应步长；缺乏动量与偏差校正 |
| **Adam** | $\hat{\mathbf{m}}_t = \frac{\mathbf{m}_t}{1-\beta_1^t},\; \hat{\mathbf{v}}_t = \frac{\mathbf{v}_t}{1-\beta_2^t},\; \Delta\mathbf{x}_t = -\eta\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t}+\epsilon}$ | $2$ 个缓冲区（每参数 $8\text{ B}$）；$\tau_1 = 10, \tau_2 = 1{,}000$ | 对对角重缩放不变；均衡 $40\times$ 的层间梯度差异 |
| **AdamW** | $\mathbf{x}_{t+1} = (1 - \eta\lambda)\mathbf{x}_t - \eta\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t}+\epsilon}$ | 衰减时间尺度 $\tau = \frac{1}{\eta\lambda}$ | 绕过 $\sqrt{\hat{v}_t}$ 缩放；只衰减二维权重矩阵 |
| **平衡范数** | $\text{RMS}(\mathbf{x}_\infty) \approx \sqrt{\frac{\eta}{2\lambda}},\quad \frac{\eta}{\text{RMS}(\mathbf{x}_\infty)} \approx \sqrt{2\eta\lambda}$ | 在 $\sim 2\tau = \frac{2}{\eta\lambda}$ 步后稳定 | 防止 $\sqrt{t}$ 的权重增长与 $1/\sqrt{t}$ 的有效学习率衰减 |
:::

