# Practice
:label:`sec_practice`

在我们迄今为止的小实验中，每次训练只需几秒钟，因此我们可以扫描学习率的网格，并在更新发散时随时重跑。生产环境的训练则不同：当单次训练需要数天甚至数周时，大多数设置必须事先固定，任何一次不受约束的梯度尖峰都可能毁掉数小时的进展，而最终检查点绝不能取决于最后一个 minibatch 的运气。

即使在极端规模下（例如在 $6{,}144$ 块 TPU 芯片上训练的 $540$ 亿参数 PaLM 模型，尽管采取了主动的梯度裁剪 :cite:`chowdhery2022palm`，仍经历了约 $20$ 次突发损失尖峰），可靠训练也建立在三个运维支柱之上：

1. **抵御瞬态不稳定性的护栏：** 全局范数 **梯度裁剪** (:numref:`sec_rnn-scratch`) 在 SGD 下限制异常步长，并保护 AdamW 的二阶矩累加器 $\mathbf{v}_t$ 免受瞬态梯度尖峰影响，配合检查点回退恢复。
2. **迭代平滑：** 维护模型权重的 **指数移动平均（EMA）**，无需将学习率完整衰减到零即可消除高频噪声球波动。
3. **基于短程代理运行的系统化校准：** 根据设备吞吐量和 $b_{\text{noise}}$ (:numref:`sec_batch_size`) 选择批量，采用久经考验的优化器默认值，并在执行完整的预热-衰减调度 (:numref:`sec_scheduler`) 之前，先在短程运行（占全程的 $10\%$）上校准峰值学习率。

本节将逐一考察这三个支柱，并将它们组装为一个完整的端到端配置，用于一个未经调优的 $3.3$ 百万参数、$4$ 块 `TinyLM`。

```{.python .input #practice}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #practice}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #practice-1}
%%tab pytorch
import random
```

## Gradient Clipping and Spike Recovery

如 :numref:`sec_rnn-scratch` 中为循环网络所介绍的，全局范数 **梯度裁剪** 将所有参数拼接后的梯度视为单一向量 $\mathbf{g}$，并在它的欧几里得范数 $\|\mathbf{g}\|_2$ 超过阈值 $\theta$ 时对其进行重缩放：

$$
\mathbf{g} \leftarrow \min\left(1,\; \frac{\theta}{\|\mathbf{g}\|_2}\right) \mathbf{g}.
$$
:eqlabel:`eq_practice_clip`

由于缩放因子 $\theta / \|\mathbf{g}\|_2$ 是全局的，裁剪在保持各层之间相对方向的同时，将进入优化器的梯度的欧几里得范数限制在 $\theta$。

```{.python .input #practice-gradient-clipping-1}
%%tab pytorch
class Clipped:
    """Clip the global gradient norm before every optimizer step."""
    def __init__(self, optimizer, params, max_norm=1.0):
        self.optimizer, self.params = optimizer, list(params)
        self.max_norm, self.norms = max_norm, []

    def step(self):
        self.norms.append(nn.utils.clip_grad_norm_(self.params, self.max_norm))
        self.optimizer.step()

    def zero_grad(self):
        self.optimizer.zero_grad()
```

```{.python .input #practice-gradient-clipping-1}
%%tab jax
def record_norms(num_steps):
    """Pass the gradients through unchanged, storing each step's norm."""
    def init(params):
        return dict(norms=jnp.zeros(num_steps), step=jnp.zeros((), jnp.int32))

    def update(grads, state, params=None):
        norm = optax.global_norm(grads)
        norms = state['norms'].at[state['step']].set(norm)
        return grads, dict(norms=norms, step=state['step'] + 1)

    return optax.GradientTransformation(init, update)

def clipped(tx, num_steps, max_norm=1.0):
    """Clip the global gradient norm before an optimizer's update, recording
    the norm before clipping on each of the first num_steps steps."""
    return optax.chain(record_norms(num_steps),
                       optax.clip_by_global_norm(max_norm), tx)
```

### Clipping as a Guard vs. a Constant Brake
:label:`subsec_practice-nan`

在 :numref:`sec_adam` 中，`TinyLM` 上动量为 $0.9$ 的 SGD 在前 $20$ 步内于 $\eta = 1.0$ 处发散到 `inf`。$\eta = 1.0$ 对整个损失面来说都太大，还是仅仅在新近初始化的权重产生大梯度的初始瞬态步骤中太大？我们首先加载 `WikiText103` 数据流（$b = 64$，窗口长度 $64$）：

```{.python .input #practice-a-nan-averted-1}
%%tab pytorch, jax
data = d2l.WikiText103(batch_size=64, num_steps=64)
```

接下来，`run(seed, lr, max_norm)` 用在 `max_norm` 处裁剪的动量 $0.9$ 的 SGD 训练 `TinyLM` 共 $2{,}000$ 步，同时返回逐步损失与裁剪前的梯度范数：

```{.python .input #practice-preventing-a-numerical-failure-1}
%%tab pytorch
new_seed = lambda: random.getrandbits(31)

def run(seed, lr, max_norm, num_steps=2000):
    """SGD with momentum 0.9 on TinyLM, clipped at max_norm (math.inf: not
    at all); return the losses and the gradient norms before clipping."""
    torch.manual_seed(seed)  # The initialization and the minibatch order
    model = d2l.TinyLM(len(data.vocab))
    optimizer = Clipped(torch.optim.SGD(model.parameters(), lr, momentum=0.9),
                        model.parameters(), max_norm)
    losses = d2l.train_steps(model, data, optimizer, num_steps)
    return losses, torch.stack(optimizer.norms).cpu().numpy()
```

```{.python .input #practice-preventing-a-numerical-failure-1}
%%tab jax
new_seed = d2l.get_seed

def run(seed, lr, max_norm, num_steps=2000):
    """SGD with momentum 0.9 on TinyLM, clipped at max_norm (math.inf: not
    at all); return the losses and the gradient norms before clipping."""
    model = d2l.TinyLM(len(data.vocab), rngs=nnx.Rngs(seed))
    tx = clipped(optax.sgd(lr, momentum=0.9), num_steps, max_norm)
    optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)
    losses = d2l.train_steps(model, data, optimizer, num_steps)
    return losses, np.asarray(optimizer.opt_state[0]['norms'][...])
```

我们现在在两个随机种子上测试 $(\eta, \theta) \in \{(1.0, \infty), (1.0, 1.0), (0.3, \infty), (3.0, 1.0)\}$，记录触发裁剪（$\|\mathbf{g}_t\|_2 > \theta$）的步数、最后一次触发裁剪的步数以及梯度范数的中位数：

```{.python .input #practice-a-nan-averted-2}
%%tab pytorch, jax
settings = [(1.0, math.inf), (1.0, 1.0), (0.3, math.inf), (3.0, 1.0)]
seeds, runs = [new_seed() for _ in range(2)], {}
print(f'{"lr":>4}{"clip at":>9}{"final loss":>12}{"steps clipped":>15}'
      f'{"last":>6}{"median norm":>13}{"largest / median":>18}')
for seed in seeds:
    for lr, max_norm in settings:
        losses, norms = runs[seed, lr, max_norm] = run(seed, lr, max_norm)
        line = f'{lr:4g}{max_norm:9g}{d2l.final_loss(losses):12.3f}'
        if max_norm < math.inf:
            fired = np.nonzero(norms > max_norm)[0]  # Steps clipping changed
            median = np.median(norms)
            line += (f'{len(fired):15d}{fired.max(initial=0):6d}{median:13.2f}'
                     f'{norms[100:].max() / median:18.1f}')  # After step 100
        print(line)
```

在 $\eta = 1.0$ 时，$\theta = 1.0$ 处的裁剪仅在前几十步触发（全部在步 $50$ 之前），且在剩下的 $1{,}950$ 步中再未触发（此时梯度范数中位数约为 $\sim 0.25$），把这次运行从 `inf` 挽救到约 $1.61\text{--}1.64$ nats。这里裁剪扮演的是 **护栏** 的角色：它只在 $<2\%$ 的步上介入，以防止早期瞬态爆炸（并处理重尾梯度噪声 :cite:`Zhang.Karimireddy.Veit.ea.2020`）。相比之下，在 $\eta = 3.0$ 时，只要梯度范数保持有限，裁剪就在每一步都触发，而运行仍然无法训练（其损失停滞在 $100\text{--}200$ nats 或溢出到 `inf`）：当裁剪持续作为 **刹车** 生效时，学习率 $\eta$ 就是太大了 :cite:`Godbole.Dahl.Gilmer.ea.2023`。实践中，将 $\theta$ 设在稳态梯度范数中位数的约 $3\text{--}5\times$ 之上（通常 $\theta = 1.0$），并监控裁剪比例。

### Clipping Under AdamW and Operational Spike Recovery
:label:`subsec_practice-spikes`

在 AdamW (:numref:`sec_adam`) 下，单个异常梯度 $g \gg \sqrt{v_{t-1}}$ 就已经产生一个有界的步长，最多不超过 $\eta(1-\beta_1)/\sqrt{1-\beta_2}$（在 $\beta_2 = 0.999$ 时约为 $3.2\,\eta$，在 $\beta_2 = 0.95$ 时为 $0.45\,\eta$）。**AdamW 下的裁剪保护的不是立即的步长，而是二阶矩状态 $\mathbf{v}_t$**：一次未经裁剪的 $100\times$ 梯度尖峰会把 $(1-\beta_2) \times 10^4$ 倍的正常平方梯度注入 $v_t$，膨胀分母 $\sqrt{\hat{v}_t}$，并在接下来的约 $1/(1-\beta_2)$ 步中使学习瘫痪（在 $\beta_2 = 0.999$ 时为 $1{,}000$ 步；在 $\beta_2 = 0.95$ 时为 $20$ 步）。

即使存在梯度裁剪（以及 PaLM 的 $z$-损失 $10^{-4}\log^2(\sum_j e^{o_j})$ 这类辅助 logit 正则项；练习 :exref:`ex_practice-logit-drift`），当发生突发损失尖峰时，标准运维对策 :cite:`chowdhery2022palm,zhang2022opt` 是 **回退到尖峰前约 $100$ 步保存的检查点，并跳过尖峰触发点周围 $200\text{--}500$ 个 minibatch**，这要求按固定间隔检查点化模型权重、优化器矩 $(\mathbf{m}_t, \mathbf{v}_t)$、调度器步数计数器和数据流游标。

## Weight Averaging (EMA)
:label:`subsec_practice-weight-averaging`

在恒定或非零学习率下，随机迭代在噪声球 (:numref:`sec_sgd`) 内围绕最优解持续波动，其中曲率为 $\lambda_{\text{curv}}$ 的模式的自相关时间约为 $1/(\eta\lambda_{\text{curv}})$ 步。以衰减系数 $\alpha \in [0.99, 0.9999]$ :cite:`Polyak.Juditsky.1992` 维护活跃参数 $\mathbf{x}_t$ 的 **指数移动平均（EMA）** $\bar{\mathbf{x}}_t$，

$$
\bar{\mathbf{x}}_t = \alpha\, \bar{\mathbf{x}}_{t-1} + (1 - \alpha)\, \mathbf{x}_t,
$$
:eqlabel:`eq_practice_ema`

它在一个长度为 $1/(1-\alpha)$ 步的滑动窗口上做平均，在评估时抵消噪声球波动，同时不改变活跃的训练轨迹。

我们在 `FashionCNN` 上比较恒定学习率 SGD（$\eta = 0.3$）有无权重 EMA（$\alpha = 0.999$，窗口 $1{,}000$ 步 $\approx 4.2$ 个 epoch，为避免初始滞后而在 epoch $5$ 之后启动）与 $15$ 个 epoch（$3{,}525$ 步）的余弦学习率衰减。首先加载 `FashionMNIST`（$b = 256$）并定义验证准确率助手 `test_acc`：

```{.python .input #practice-weight-averaging-1}
%%tab pytorch, jax
fashion = d2l.FashionMNIST(batch_size=256)
num_epochs, num_batches = 15, len(fashion.train_dataloader())
test_acc = lambda model: d2l.evaluate_accuracy(model, fashion.val_dataloader())
```

接下来我们定义 `warmup_cosine` 调度助手和权重 EMA：

:begin_tab:`pytorch`
PyTorch 的 `torch.optim.swa_utils.AveragedModel` 负责维护 EMA，因此这里只需定义调度。
:end_tab:

:begin_tab:`jax`
`ema_of_weights` 是一个 optax 变换，在优化器状态中维护 EMA，而 `averaged` 用这些权重克隆模型。
:end_tab:

```{.python .input #practice-weight-averaging-4}
%%tab pytorch
def warmup_cosine(peak, warmup, num_steps):
    """A linear warmup to peak over warmup steps, then a cosine to zero."""
    def schedule(t):
        if t < warmup:
            return peak * t / warmup
        return peak * (1 + math.cos(math.pi * (t - warmup)
                                    / (num_steps - warmup))) / 2
    return schedule
```

```{.python .input #practice-weight-averaging-4}
%%tab jax
warmup_cosine = lambda peak, warmup, num_steps: (
    optax.warmup_cosine_decay_schedule(0.0, peak, warmup, num_steps))

def ema_of_weights(alpha=0.999, start=0):
    """Pass the updates through unchanged, keeping an EMA of the updated
    weights that averages from step start on (copies them before)."""
    def init(params):
        return dict(ema=params, step=jnp.zeros((), jnp.int32))

    def update(updates, state, params):
        new = optax.apply_updates(params, updates)
        rate = jnp.where(state['step'] < start, 1.0, 1 - alpha)
        ema = optax.incremental_update(new, state['ema'], rate)
        return updates, dict(ema=ema, step=state['step'] + 1)

    return optax.GradientTransformation(init, update)

def averaged(model, optimizer):
    """A copy of model with the EMA kept by the last transformation."""
    ema = nnx.clone(model)
    nnx.update(ema, optimizer.opt_state[-1]['ema'])
    return ema
```

训练循环 `train_fashion` 在 `schedule(t)` 下运行普通 SGD 共 `num_epochs=15` 个 epoch，在每个 epoch 结束时同时记录活跃权重及其 EMA（自 epoch `start=5` 起启动）的留出测试准确率：

```{.python .input #practice-averaging-at-a-constant-learning-rate-1}
%%tab pytorch
def train_fashion(seed, schedule, alpha=0.999, start=5):
    """Plain SGD on FashionCNN at the rate schedule(t); the test accuracy
    after every epoch of the weights and of their EMA from epoch start on."""
    torch.manual_seed(seed)  # The initialization and the minibatch order
    model = d2l.FashionCNN().to(d2l.try_gpu())
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0)  # Times schedule
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    optimizer.register_step_post_hook(lambda *_: scheduler.step())
    ema = torch.optim.swa_utils.AveragedModel(
        model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(alpha))
    live, avg = [], []
    for epoch in range(num_epochs):
        if epoch == start:  # Its first update copies the current weights
            optimizer.register_step_post_hook(
                lambda *_: ema.update_parameters(model))
        d2l.train_steps(model, fashion, optimizer, num_batches)
        live.append(test_acc(model))
        avg.append(test_acc(ema) if epoch >= start else math.nan)
    return live, avg
```

```{.python .input #practice-averaging-at-a-constant-learning-rate-1}
%%tab jax
def train_fashion(seed, schedule, alpha=0.999, start=5):
    """Plain SGD on FashionCNN at the rate schedule(t); the test accuracy
    after every epoch of the weights and of their EMA from epoch start on."""
    model = d2l.FashionCNN(rngs=nnx.Rngs(seed))
    tx = optax.chain(optax.sgd(schedule),
                     ema_of_weights(alpha, start * num_batches))
    optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)
    live, avg = [], []
    for epoch in range(num_epochs):
        d2l.train_steps(model, fashion, optimizer, num_batches)
        live.append(test_acc(model))
        avg.append(test_acc(averaged(model, optimizer)) if epoch >= start
                   else math.nan)
    return live, avg
```

我们在两个种子上运行 `train_fashion`，分别使用恒定学习率（$\eta = 0.3$）和余弦衰减（$\eta: 0.3 \to 0$），比较最后五个 epoch 的活跃准确率范围与最终 EMA 准确率：

```{.python .input #practice-weight-averaging-2}
%%tab pytorch, jax
schedules = {'constant rate': lambda t: 0.3,
             'cosine decay': warmup_cosine(0.3, 0, num_epochs * num_batches)}
cnn_seeds, curves = [new_seed() for _ in range(2)], {}
print(f'{"test accuracy":<15}{"live, last five epochs":>24}{"live, final":>13}'
      f'{"EMA, final":>12}')
for seed in cnn_seeds:
    for name, schedule in schedules.items():
        live, avg = curves[seed, name] = train_fashion(seed, schedule)
        print(f'{name:<15}{min(live[-5:]):15.3f} to {max(live[-5:]):.3f}'
              f'{live[-1]:13.3f}{avg[-1]:12.3f}')
```

绘制第一个种子的逐 epoch 测试准确率轨迹，可以直观地看到恒定学习率下的 EMA 如何消除活跃权重的噪声球抖动：

```{.python .input #practice-weight-averaging-3}
%%tab pytorch, jax
(live, avg), (decayed, _) = (curves[cnn_seeds[0], name] for name in schedules)
d2l.plot(list(range(1, num_epochs + 1)), [live, avg, decayed], 'epoch',
         'test accuracy', ylim=[0.85, 0.925], figsize=(5, 2.5),
         legend=['constant rate, live weights', 'constant rate, EMA',
                 'cosine decay, live weights'], legend_loc='outside')
```

在恒定学习率下，活跃权重在最后五个 epoch 的测试准确率带上抖动几个百分点，单个 epoch 表现很差时甚至抖动得更厉害，而它们的 EMA 则沿带的上缘平滑上升到约 $91\%$——在不降低学习率的情况下就达到了余弦衰减运行的最终准确率。因此，在 WSD 调度的恒定平台期，权重 EMA 是冷却分支 (:numref:`subsec_scheduler-branching`) 的一种廉价近似：它不耗费额外步数。但它并非完全替代品。在语言模型上，沿平台期做平均只能恢复部分而非全部的冷却收益 :cite:`Hagele.Bakouch.Kosson.ea.2024`。

## A Worked End-to-End Configuration

我们现在综合本章内容，为一个未经调优的 $4$ 块、宽 $256$、$4$ 头 `TinyLM`（$3.3$ 百万参数）配置一次 $3{,}000$ 步的训练运行。:numref:`tab_practice_recipes` 汇总了四个前沿预训练运行的已发表优化器配置，而 :numref:`tab_practice_symptoms` 提供了一张诊断速查表，将训练日志中的症状映射到对应的对策。

:四种大型语言模型预训练运行的已发表优化器配置。
:label:`tab_practice_recipes`

| 模型 | 优化器 | $\beta_1, \beta_2$ | 峰值学习率与调度 | 预热 | 裁剪 $\theta$ | 权重衰减 $\lambda$ | 批量 |
|:--|:--|:--|:--|:--|:--|:--|:--|
| Llama 3 405B :cite:`Grattafiori.Dubey.Jauhri.ea.2024` | AdamW | — | $8{\times}10^{-5}$，余弦衰减至 $8{\times}10^{-7}$ | 8k 步 | — | — | 从 4M ramp 至 16M tokens |
| DeepSeek-V3 :cite:`Liu.Feng.Xue.ea.2024` | AdamW | 0.9, 0.95 | $2.2{\times}10^{-4}$，WSD 余弦衰减至 $2.2{\times}10^{-5}$ | 2k 步 | 1.0 | 0.1 | 从 3,072 ramp 至 15,360 seqs |
| OLMo 2 7B :cite:`OLMo.2025` | AdamW | 0.9, 0.95 | $3{\times}10^{-4}$，余弦衰减至 $3{\times}10^{-5}$ | 2k 步 | 1.0 | 0.1（不用于嵌入层） | 1,024 seqs |
| Kimi K2 :cite:`Kimi.Team.2025` | MuonClip | — | $2{\times}10^{-4}$，WSD 余弦衰减至 $2{\times}10^{-5}$ | 500 步 | — | 0.1 | 67M tokens |

:根据已记录的指标（损失、裁剪前梯度范数、裁剪比例以及相对步长 $\|\Delta\mathbf{W}\|_{\text{RMS}}/\|\mathbf{W}\|_{\text{RMS}}$）诊断优化失败。
:label:`tab_practice_symptoms`

| 已记录的症状 | 诊断 | 主要对策 |
|:--|:--|:--|
| 前几步损失发散且梯度范数爆炸 | 步长超过了初始局部锐度 $2/L$ | 增加线性预热或全局范数裁剪 |
| Adam 下损失居高不下；初始相对权重更新 $>10\%$ | 冷启动步长破坏了初始化 | 增加线性预热（占步数的 $1\%\text{--}5\%$） |
| 即使有预热，Adam 下损失仍居高不下 | 峰值学习率 $\eta_0$ 过大 | 将 $\eta_0$ 降低 $2\text{--}3\times$ |
| 训练全程裁剪在 $>20\%\text{--}50\%$ 的步上触发 | 裁剪充当恒定刹车 | 调整 $\theta$ 之前先降低 $\eta_0$ |
| 损失早早进入平台且步间方差高 | 当前 $\eta / b$ 下的稳态噪声球 | 将 $\eta_t \to 0$ 衰减、评估权重 EMA 或增大 $b$ |
| 损失以恒定斜率平滑下降直至最后一步 | 累计行程预算不足 $B_T$ | 提高峰值 $\eta_0$ 或总步数 $T$ |

参照 :numref:`tab_practice_recipes`，我们用以下设置配置 $3.3\text{M}$ 参数的 `TinyLM`：

1. **批量：** $b = 256$ 个序列（在硬件吞吐量饱和处，且与预热后的梯度噪声尺度 $b_{\text{noise}} \sim 100\text{--}200$ 相当）。
2. **优化器与护栏：** $(\beta_1, \beta_2) = (0.9, 0.95)$ 的 AdamW，解耦权重衰减 $\lambda = 0.1$ 仅施加于二维隐藏矩阵 (:numref:`subsec_adamw-what-not-to-decay`)，$\theta = 1.0$ 的全局范数梯度裁剪，以及短窗口权重 EMA（$\alpha = 0.995$）。
3. **峰值学习率校准：** 在 $\eta \in \{10^{-3}, 3 \times 10^{-3}, 10^{-2}\}$ 上进行三个 $300$ 步（$10\%$ 视野）的试运行，确定 $\eta_0 = 3 \times 10^{-3}$ 为最优（此时 $<5\%$ 的步被裁剪，证实 $\theta = 1.0$ 纯粹起护栏作用）。
4. **调度：** $T = 3{,}000$ 步中 $2\%$ 的 $60$ 步线性预热，随后余弦衰减到零，使验证损失比恒定学习率基线低 $0.05\text{--}0.06$ nats（种子间差异 $<0.01$ nat）。

我们先定义 `tiny_lm(seed)` 来实例化 $4$ 块、宽 $256$、$4$ 头的 `TinyLM`，并定义 `sample_lm(b)` 来抽取随机训练窗口以估计噪声尺度：

```{.python .input #practice-a-worked-configuration-1}
%%tab pytorch
def tiny_lm(seed):
    """A TinyLM of four blocks of width 256 on the GPU."""
    torch.manual_seed(seed)  # The initialization and the minibatch order
    return d2l.TinyLM(len(data.vocab), d_model=256, num_heads=4,
                      num_blks=4).to(d2l.try_gpu())

def sample_lm(b):  # b windows at random offsets in the training text
    starts = torch.randint(len(data.train) - data.num_steps, (b,))
    X, Y = data.windows(data.train, starts.numpy())
    return X.to(d2l.try_gpu()), Y.to(d2l.try_gpu())
```

```{.python .input #practice-a-worked-configuration-1}
%%tab jax
def tiny_lm(seed):
    """A TinyLM of four blocks of width 256."""
    return d2l.TinyLM(len(data.vocab), d_model=256, num_heads=4, num_blks=4,
                      rngs=nnx.Rngs(seed))

rng = np.random.default_rng(d2l.get_seed())

def sample_lm(b):  # b windows at random offsets in the training text, on the GPU
    X, Y = data.windows(data.train,
                        rng.integers(len(data.train) - data.num_steps, size=b))
    return jnp.asarray(X), jnp.asarray(Y)
```

测试工具 `train(seed, schedule, num_steps)` 配置 $(\beta_1, \beta_2) = (0.9, 0.95)$ 的 AdamW，权重衰减 $0.1$ 仅限于二维非嵌入矩阵，将其包裹在全局范数裁剪（`max_norm=1.0`）和权重 EMA（`alpha=0.995`）中，并返回损失、活跃模型、EMA 模型和裁剪比例：

```{.python .input #practice-a-worked-configuration-3}
%%tab pytorch
def train(seed, schedule, num_steps, max_norm=1.0, alpha=0.995):
    """AdamW with betas (0.9, 0.95) and weight decay 0.1 on the matrices at
    the rate schedule(t), clipped at max_norm, with an EMA of the weights;
    return the losses, the model, the EMA and the fraction of clipped steps."""
    model = tiny_lm(seed)
    matrices = [p for name, p in model.named_parameters()
                if p.ndim == 2 and 'emb' not in name]
    others = [p for name, p in model.named_parameters()
              if p.ndim != 2 or 'emb' in name]
    adamw = torch.optim.AdamW([{'params': matrices, 'weight_decay': 0.1},
                               {'params': others, 'weight_decay': 0.0}],
                              lr=1.0, betas=(0.9, 0.95))  # Times schedule
    scheduler = torch.optim.lr_scheduler.LambdaLR(adamw, schedule)
    ema = torch.optim.swa_utils.AveragedModel(
        model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(alpha))
    adamw.register_step_post_hook(lambda *_: scheduler.step())
    adamw.register_step_post_hook(lambda *_: ema.update_parameters(model))
    optimizer = Clipped(adamw, model.parameters(), max_norm)
    losses = d2l.train_steps(model, data, optimizer, num_steps)
    clip_rate = (torch.stack(optimizer.norms) > max_norm).float().mean()
    return losses, model, ema, float(clip_rate)
```

```{.python .input #practice-a-worked-configuration-3}
%%tab jax
def decay_mask(params):  # True for the matrices, False for the rest
    return jax.tree_util.tree_map_with_path(
        lambda path, p: p.ndim == 2 and 'emb' not in str(path), params)

def train(seed, schedule, num_steps, max_norm=1.0, alpha=0.995):
    """AdamW with betas (0.9, 0.95) and weight decay 0.1 on the matrices at
    the rate schedule(t), clipped at max_norm, with an EMA of the weights;
    return the losses, the model, the EMA and the fraction of clipped steps."""
    model = tiny_lm(seed)
    adamw = optax.adamw(schedule, b1=0.9, b2=0.95, weight_decay=0.1,
                        mask=decay_mask)
    tx = optax.chain(clipped(adamw, num_steps, max_norm), ema_of_weights(alpha))
    optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)
    losses = d2l.train_steps(model, data, optimizer, num_steps)
    norms = optimizer.opt_state[0][0]['norms'][...]  # Recorded by clipped
    clip_rate = (norms > max_norm).mean()
    return losses, model, averaged(model, optimizer), float(clip_rate)
```

在 $b = 256$ 下，我们在初始化时测量 `d2l.noise_scale`，在 $\eta \in \{10^{-3}, 3 \times 10^{-3}, 10^{-2}\}$ 上运行三个 $300$ 步（$10\%$ 视野）的代理试运行以选择峰值学习率 `peak`，并在 $300$ 步后重新估计 `noise_scale`：

```{.python .input #practice-a-worked-configuration-4}
%%tab pytorch, jax
data.batch_size = 256  # Where the throughput levels off
seed, short = new_seed(), {}
print('noise scale at initialization: '
      f'{d2l.noise_scale(tiny_lm(seed), sample_lm, b_small=8, b_big=256):.0f}')
for lr in [1e-3, 3e-3, 1e-2]:
    losses, model, _, clip_rate = train(seed, lambda t: lr, num_steps=300)
    short[lr] = (d2l.final_loss(losses), model)
    print(f'lr {lr:g}: loss {short[lr][0]:.3f} after 300 steps, '
          f'{clip_rate:.0%} of the steps clipped')
peak = min(short, key=lambda lr: short[lr][0])
print(f'peak rate {peak:g}; noise scale after its 300 steps: '
      f'{d2l.noise_scale(short[peak][1], sample_lm, b_small=8, b_big=256):.0f}')
```

最后，我们在两个种子上执行完整的 $3{,}000$ 步运行，比较我们配置的调度（`warmup_cosine(peak, 60, 3000)`）及其权重 EMA 与 `peak` 处的恒定学习率基线：

```{.python .input #practice-a-worked-configuration-5}
%%tab pytorch, jax
num_steps = 3000
val_loss = lambda model: math.log(d2l.lm_perplexity(model, data.val_dataloader()))
print(f'{"validation loss":<16}{"configured":>11}{"its EMA":>9}'
      f'{"clipped":>9}{"baseline":>10}{"gap":>7}')
results = []
for seed in [new_seed() for _ in range(2)]:
    _, model, ema, clip_rate = train(
        seed, warmup_cosine(peak, num_steps // 50, num_steps), num_steps)
    _, baseline, _, _ = train(seed, lambda t: peak, num_steps)
    results.append((val_loss(model), val_loss(baseline)))
    print(f'{"seed " + str(len(results)):<16}{results[-1][0]:11.3f}'
          f'{val_loss(ema):9.3f}{clip_rate:9.1%}{results[-1][1]:10.3f}'
          f'{results[-1][1] - results[-1][0]:7.3f}')
(c1, b1), (c2, b2) = results
print(f'spread between the seeds: configured {abs(c1 - c2):.3f}, '
      f'baseline {abs(b1 - b2):.3f}')
```

## Summary

**全局范数梯度裁剪**（$\mathbf{g} \leftarrow \min(1, \theta/\|\mathbf{g}\|_2)\mathbf{g}$）当它只在早期或异常步的小比例（$<5\%$）上触发时充当 **护栏**：防止 SGD 下的初始爆炸，并保护 AdamW 的二阶矩缓冲区 $\mathbf{v}_t$ 免受梯度尖峰影响；而持续触发则表明 $\eta$ 太大，裁剪已沦为 **刹车**。模型权重的 **指数移动平均（EMA）**（$\bar{\mathbf{x}}_t = \alpha\bar{\mathbf{x}}_{t-1} + (1-\alpha)\mathbf{x}_t$）在不改变活跃轨迹的情况下平滑稳态噪声球波动，在恒定学习率运行上达到与完整余弦衰减相同的准确率。可靠的大规模训练结合了：饱和硬件吞吐量的批量（接近 $b_{\text{noise}}$）、$(\beta_1, \beta_2) = (0.9, 0.95)$ 且解耦权重衰减 $\lambda = 0.1$ 仅限于二维权重矩阵的 AdamW、$\theta = 1.0$ 的全局范数裁剪、短视野峰值学习率校准，以及线性预热后接余弦或 WSD 冷却。

## Exercises

1. [code] **裁剪模式：护栏还是刹车。** 在 `TinyLM` 上以 `run` 在 $\eta = 1.0$ 处扫描 $\theta \in \{0.01, 0.1, 0.5, 1.0, 4.0, \infty\}$，记录最终损失与裁剪比例，并将裁剪与用 $20$ 步或 $100$ 步线性预热替代裁剪进行比较。
   :exlabel:`ex_practice-clipping-regimes`

1. **Softmax logit 漂移与 PaLM 的 $z$-损失。** 对于输出 logits $\mathbf{o} \in \mathbb{R}^V$ 和配分函数 $Z = \sum_{j=1}^V e^{o_j}$，证明交叉熵梯度的和为零（$\mathbf{1}^\top \nabla_{\mathbf{o}}\ell_{\text{CE}} = 0$），而加入辅助惩罚 $10^{-4}\log^2 Z$ :cite:`chowdhery2022palm` 会引入一个恢复梯度 $2 \times 10^{-4}(\log Z)\,\mathbf{p}$，把 $\log Z$ 拉向 $0$，同时不改变 $\mathbf{p} = \operatorname{softmax}(\mathbf{o})$ 的平移不变性。
   :exlabel:`ex_practice-logit-drift`

1. [code] **权重 EMA 窗口与起始时间。** 在恒定 $\eta = 0.3$ 下于 `train_fashion` 上扫描 EMA 衰减 $\alpha \in \{0.9, 0.99, 0.999, 0.9999\}$ 和起始 epoch `start` $\in \{0, 5, 10\}$，将准确率轨迹与以 epoch 计的有效窗口 $1/(1-\alpha)$ 联系起来。
   :exlabel:`ex_practice-averaging-window`

1. [code] **消融已配置方案。** ● 在 `train` 的 $4$ 块宽 $256$ `TinyLM` 上，运行双种子消融测试：(a) WSD 后期线性衰减与余弦衰减，(b) 去掉预热或去掉梯度裁剪，(c) 将峰值学习率移到 $10^{-3}$ 或 $10^{-2}$，以及 (d) 在 $\alpha \in \{0.995, 0.999\}$ 下评估恒定学习率基线的权重 EMA。
   :exlabel:`ex_practice-worked-configuration`

[Discussions](https://d2l.discourse.group/t/36767)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §9.10]{.kicker}

实践优化诊断与配方<br>**全局范数梯度裁剪 · 护栏还是刹车 · AdamW 尖峰恢复 · 权重 EMA · 端到端配置**
:::
:::

::: {.slide title="生产预训练运行的三大支柱"}
[Motivation]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 抵御瞬态不稳定的护栏：** 全局范数裁剪（$\theta = 1.0$）防止 SGD 下早期高曲率爆炸，并保护 AdamW 的二阶矩 $\mathbf{v}_t$ 免受尖峰影响，配合 $\beta_2 = 0.95$ 与检查点回退。
- **2. 迭代平滑（权重 EMA）：** 对活跃权重做指数平均，在不衰减 $\eta_t \to 0$ 的情况下消除后期噪声球抖动。
- **3. 短视野代理校准：** 在启动完整运行之前，先用 $10\%$ 的步数（$3{,}000$ 中的 $300$）校准峰值 $\eta_0$ 与 $b_{\text{noise}}$。
:::

::: {.col .fig .big}
@fig:ch09-opt-prac-three-pillars
:::
:::
:::

::: {.slide title="全局范数梯度裁剪：保方向的封顶"}
[Clipping Mechanics]{.kicker}

::: {.cols .vc}
::: {.col}
全局范数梯度裁剪将所有参数的拼接梯度视为单一向量 $\mathbf{g} \in \mathbb{R}^d$，并在它的欧几里得范数 $\|\mathbf{g}\|_2$ 超过阈值 $\theta > 0$ 时对其重缩放：

$$\mathbf{g} \leftarrow \min\!\left(1,\; \frac{\theta}{\|\mathbf{g}\|_2}\right)\mathbf{g}$$

- **保持跨层相对量级：** 与逐元素裁剪（它会把每层的方向扭曲成符号向量）不同，全局范数裁剪用同一个标量 $\theta / \|\mathbf{g}\|_2 < 1$ 乘以每个参数的梯度。
- **限制 SGD 步长：** 在普通 SGD 下，任何参数更新的欧几里得长度都不会超过 $\eta\theta$。
:::

::: {.col .fig}
@-practice-gradient-clipping-1
:::
:::
:::

::: {.slide title="检验 SGD 在 η = 1.0 处发散的两种假设"}
[Guard vs. Brake Experiment]{.kicker}

::: {.cols .vc}
::: {.col}
- 为什么 `TinyLM` 上的 SGD+动量（$\beta = 0.9$）在 $\eta = 0.3$ 时能训练，却在 $\eta = 1.0$ 时 $20$ 步内发散？
- **假设 A——瞬态初始锐度：** $\eta = 1.0$ 只在开头几步太大；在 $\theta = 1.0$ 处的裁剪仅在前 **几十步** 触发，随后归于寂静（**护栏**）。
- **假设 B——全局过大的学习率：** $\eta$ 处处超过 $2/L$；裁剪在 **几乎每一步** 都触发（$>50\text{--}100\%$，**恒定刹车**）。
:::

::: {.col .fig .big}
@fig:ch09-opt-prac-hypotheses
:::
:::
:::

::: {.slide title="裁剪在 <2% 的步上触发并挽救 η = 1.0"}
[Empirical Clipping Diagnostics on TinyLM]{.kicker}

- 在两个种子上运行 $(\eta, \theta) \in \{(1.0, \infty), (1.0, 1.0), (0.3, \infty), (3.0, 1.0)\}$ 的 $2{,}000$ 步，在 $\eta = 1.0$ 处证实了 **假设 A**：
  - **当 $\eta = 1.0, \theta = \infty$：** 在 $20$ 步内发散到 `inf`。
  - **当 $\eta = 1.0, \theta = 1.0$（护栏）：** 裁剪仅在 **$14\text{--}17$ 步（全部在步 $30$ 之前）** 触发，在剩下的 $1{,}970$ 步中再未触发（中位数 $\|\mathbf{g}_t\|_2 \approx 0.25$），并达到 **$1.61\text{--}1.63$ nats**（胜过未裁剪的 $\eta = 0.3$）。
  - **当 $\eta = 3.0, \theta = 1.0$（刹车）：** 在溢出或停滞于 $100$ nats 之上的每一步都触发。

@!practice-a-nan-averted-2
:::

::: {.slide title="从训练日志中区分护栏与刹车"}
[Setting the Clipping Threshold θ]{.kicker}

::: {.cols .vc}
::: {.col}
- **健康护栏（$\eta = 1.0, \theta = 1.0$）：**
  - 在 **$<2\%\text{--}5\%$ 的步** 上触发（开场瞬态或罕见尖峰）；稳态中位数 $\|\mathbf{g}_t\|_2 \approx 0.25 \approx \theta/4$。
- **恒定刹车（$\eta = 3.0, \theta = 1.0$）：**
  - 在 **$>50\%\text{--}100\%$ 的步** 上触发，把优化器变成定步长归一化下降。
- **工程准则：** 当裁剪在 $>20\%\text{--}50\%$ 的步上触发时，**先降低学习率 $\eta$**，再调 $\theta$。
:::

::: {.col .fig .big}
@fig:ch09-opt-prac-guard-vs-brake
:::
:::
:::

::: {.slide title="为什么 AdamW 下的裁剪保护二阶矩 v_t"}
[AdamW Spike Dynamics]{.kicker}

::: {.cols .vc}
::: {.col}
- **立即步长已受界：** 在 AdamW 中，尖峰 $g_t \gg \sqrt{v_{t-1}}$ 同时出现在 $\mathbf{m}_t$ 与 $\sqrt{\mathbf{v}_t}$ 中，将 $|\Delta x_t| \approx \eta\frac{1-\beta_1}{\sqrt{1-\beta_2}} \le 3.16\eta$ 限制在界内。
- **裁剪保护分母状态 $\mathbf{v}_t$：**
  - 未经裁剪的 $100\times$ 尖峰向 $v_t$ 注入 $(1-\beta_2)10^4$：在 $\beta_2 = 0.999$ 时，$v_t$ 跳升 $11\times$，使后续有效学习率在 **$2{,}300$ 步** 内缩到 $30\%$。
  - 在 $\theta = 4\times$ 中位数范数处裁剪可将注入限制在 $2\%$ 以下，且 **$\beta_2 = 0.95$** 将恢复时间缩短 $20\times$（约 $120$ 步）。
:::

::: {.col .fig .big}
@fig:ch09-opt-prac-adamw-v-spike
:::
:::
:::

::: {.slide title="运维尖峰恢复与 Softmax z-损失"}
[Surviving Mid-Run Instabilities]{.kicker}

::: {.cols .vc}
::: {.col}
- **运行中尖峰为何发生（PaLM，Chowdhery 等，2022）：** 由边际参数状态与特定异常数据批的重合触发。
- **运维恢复协议：**
  1. **回退**到尖峰前约 $100$ 步的检查点（恢复权重、$\mathbf{m}_t, \mathbf{v}_t$、步数 $t$）。
  2. **跳过**尖峰周围 $200\text{--}500$ 个 minibatch。
- **Softmax $z$-损失（$10^{-4}\log^2 Z$）：** 通过恢复梯度 $2{\times}10^{-4}(\log Z)\mathbf{p}$ 把 $\log Z$ 拉向 $0$，而不改变 $\mathbf{p}$。
:::

::: {.col .fig .big}
@fig:ch09-opt-prac-spike-rewind
:::
:::
:::

::: {.slide title="权重平均（EMA）：平滑噪声球"}
[Polyak–Ruppert Iterate Averaging]{.kicker}

::: {.cols .vc}
::: {.col}
- 在任意非零学习率 $\eta$ 下，活跃权重 $\mathbf{x}_t$ 都代表稳态噪声球中的一次随机抽样（§{sec_sgd}）。
- 以衰减 $\alpha \in [0.99, 0.9999]$（Polyak & Juditsky，1992）维护活跃参数的 **指数移动平均（EMA）** $\bar{\mathbf{x}}_t$：
  $$\bar{\mathbf{x}}_t = \alpha\,\bar{\mathbf{x}}_{t-1} + (1 - \alpha)\,\mathbf{x}_t$$
- 它在一个长度为 **$\tau_{\text{EMA}} = \frac{1}{1 - \alpha}$ 步** 的滑动窗口上做平均，而不改变活跃训练轨迹。
- **如何选择 $\alpha$ 与起始步：** $\tau_{\text{EMA}}$ 必须超过噪声球自相关时间 $\frac{1}{\eta\lambda_{\text{curv}}}$（例如 $\alpha = 0.999 \implies 1{,}000$ 步），且平均应在初始快速下降阶段之后启动，以免早期高损失权重拖后平均。
:::

::: {.col .fig}
@-practice-weight-averaging-4
:::
:::
:::

::: {.slide title="FashionCNN 上恒定学习率的权重 EMA 与活跃权重"}
[Eliminating Epoch-to-Epoch Jitter]{.kicker}

::: {.cols .vc}
::: {.col}
- 以恒定学习率 $\eta = 0.3$ 用普通 SGD 训练 `FashionCNN` 共 $15$ 个 epoch（每 epoch $235$ 步 $= 3{,}525$ 步）：
  - **活跃权重（蓝色）：** 在噪声球内弹跳，在最后五个 epoch 中于 $\approx 91\%$ 之下的 **几个百分点的测试准确率带** 内抖动，偶尔出现更深的单 epoch 下坠。
  - **权重 EMA（$\alpha = 0.999$，epoch 5 启动，橙色）：** 沿带的上缘平滑上升到 **约 $91\%$ 测试准确率**，与完整的余弦衰减轨迹（绿色）相当。
:::

::: {.col .fig}
@!practice-weight-averaging-3
:::
:::
:::

::: {.slide title="权重 EMA 在不降低 η 的情况下追平余弦衰减"}
[Two-Seed Quantitative Comparison]{.kicker}

::: {.cols .vc}
::: {.col}
- 在 `FashionCNN` 上跨两个种子比较恒定学习率 SGD（$\eta = 0.3$）与余弦衰减（$\eta: 0.3 \to 0$）：
  - **在恒定学习率下：** EMA 比噪声大的活跃检查点把最终测试准确率提高约 $0.5\text{--}2$ 个百分点，达到完整余弦衰减的 **$\approx 91\%$** 准确率。
  - **余弦衰减到零之后：** 活跃权重已定于噪声球中心（$\eta_T = 0$），因此在完全衰减的运行之上再做 EMA 毫无增益（或滞后零点几个百分点）。
- **何时使用权重 EMA：** 在恒定学习率 / WSD 平台期训练中，它能在任意步获得可用模型，而无需等待冷却分支（在语言模型上它只能恢复部分而非全部的冷却收益；Hägele 等，2024）。
:::

::: {.col .fig}
@!practice-weight-averaging-2
:::
:::
:::

::: {.slide title="已发表的前沿预训练配方：共识之处"}
[Industry Reference Configurations]{.kicker}

::: {.cols .vc}
::: {.col}
- **DeepSeek-V3 671B、OLMo 2 7B 和 Kimi K2 1T 在凡有数值发表之处一致（Llama 3 405B 未报告 $\beta$、$\theta$ 或 $\lambda$）：**
  - **矩：** $(\beta_1, \beta_2) = (0.9, 0.95)$，实现快速尖峰恢复。
  - **解耦权重衰减：** 仅在二维矩阵上 $\lambda = 0.1$（偏置与一维范数豁免；OLMo 2 还豁免嵌入层）。
  - **全局范数裁剪：** $\theta = 1.0$。
  - **调度与批量策略：** $500\text{--}8{,}000$ 步预热 + 余弦或 WSD 冷却至 $0.01\text{--}0.1\eta_0$，配合数百万 token 的批量 ramp。
:::

::: {.col .fig .big}
@fig:ch09-opt-prac-frontier-recipes
:::
:::
:::

::: {.slide title="诊断手册：从日志中读出失败签名"}
[From Telemetry to Action]{.kicker}

::: {.cols .vc}
::: {.col}
- **始终记录 4 条曲线：** 损失、裁剪前 $\|\mathbf{g}_t\|_2$、裁剪指示（$\|\mathbf{g}_t\|_2 > \theta$）以及相对步长 $\|\Delta\mathbf{W}\|_{\text{RMS}}/\|\mathbf{W}\|_{\text{RMS}}$：
  - **在第 1–20 步爆炸 / 第 1 步跳变 $>10\%$：** 增加线性预热（$1\text{--}5\%$）与裁剪（$\theta = 1.0$）。
  - **预热后仍居高不下或裁剪 $>20\%$：** 峰值 $\eta_0$ 太高 $\to$ **将 $\eta_0$ 降低 $2\text{--}3\times$**。
  - **高抖动平台期：** 将 $\eta_t \to 0$ 衰减、使用权重 EMA 或增大 $b$。
  - **到第 $T$ 步仍为恒定斜率：** 预算不足的 $B_T \to$ 提高 $\eta_0$ 或延长 $T$。
:::

::: {.col .fig .big}
@fig:ch09-opt-prac-diagnostic-tree
:::
:::
:::

::: {.slide title="案例研究：配置 3.3M 参数的 TinyLM"}
[Putting All 10 Sections Together]{.kicker}

::: {.cols .vc}
::: {.col}
我们为一个新的 $4$ 块、宽 $256$、$4$ 头 `TinyLM`（$3.3\text{M}$ 参数，比我们的 $2$ 块模型大 $7\times$）配置一次 $3{,}000$ 步的训练运行，而无需在整个网格上重复完整的 $3{,}000$ 步运行：

1. **批量（$b = 256$ 个序列）：** 选在 GPU 吞吐量饱和处，且与预热后的 $b_{\text{noise}} \sim 100$ 相当。
2. **优化器与护栏：** $(\beta_1, \beta_2) = (0.9, 0.95)$ 的 AdamW，仅对二维矩阵做解耦权重衰减 $\lambda = 0.1$，全局范数裁剪 $\theta = 1.0$，权重 EMA（$\alpha = 0.995$）。
3. **短视野峰值学习率校准（$10\%$ 预算）：** 在 $300$ 步内扫描 $\eta \in \{10^{-3}, 3{\times}10^{-3}, 10^{-2}\}$。
4. **调度：** $60$ 步线性预热（$2\%$）+ 余弦衰减到零。
:::

::: {.col .fig}
@-practice-a-worked-configuration-3
:::
:::
:::

::: {.slide title="峰值学习率与噪声尺度的 300 步代理校准"}
[10%-Horizon Calibration]{.kicker}

::: {.cols .vc}
::: {.col}
- 在启动 $3{,}000$ 步运行之前，我们在 $\eta \in \{10^{-3}, 3{\times}10^{-3}, 10^{-2}\}$ 上执行三个 $300$ 步的试运行（共 $900$ 步，相当于一次完整运行的 $30\%$）：
  - **$\eta = 10^{-3}$：** 太慢（约 $1.88$ nats，$2\text{--}3\%$ 被裁剪）。
  - **$\eta = 3 \times 10^{-3}$：** **最优（约 $1.75$ nats，$3\%$ 的步被裁剪，一个健康的护栏）**。
  - **$\eta = 10^{-2}$：** 停滞在约 $2.5$ nats（$6\%$ 被裁剪）。
- **噪声尺度检查：** $b_{\text{noise}}$ 从第 $0$ 步的约 $2$ 个序列增长到第 $300$ 步的约 $150$ 个序列，证实 $b = 256$ 处于临界批量拐点附近。
:::

::: {.col .fig}
@!practice-a-worked-configuration-4
:::
:::
:::

::: {.slide title="跨种子的完整 3,000 步验证"}
[Configured Recipe vs. Constant-Rate Baseline]{.kicker}

::: {.cols .vc}
::: {.col}
- 在校准的峰值率 $\eta_0 = 3 \times 10^{-3}$ 下跨两个独立种子运行完整的 $3{,}000$ 步预热 + 余弦调度：
  - **配置配方：** 达到 **约 $1.25$ 验证 nats**，比恒定学习率基线（约 $1.30$）低 **$0.05\text{--}0.06$ nats**（是种子间差异 $<0.01$ nat 的好几倍）。
  - **护栏验证：** 裁剪仅在 **$0.5\text{--}0.6\%$ 的步** 上触发（$3{,}000$ 步中的约 $15\text{--}18$ 步）。
  - **衰减后 EMA：** 与活跃权重相差在 $0.001$ nats 之内，因为余弦衰减已把 $\eta_T \to 0$。
:::

::: {.col .fig}
@!practice-a-worked-configuration-5
:::
:::
:::

::: {.slide title="概念检查：裁剪、尖峰恢复与权重 EMA"}
[Check Your Understanding]{.kicker}

诊断并求解每个实际训练场景：

1. **诊断停滞的 AdamW 运行：** 在 $3.3\text{M}$ 参数的 `TinyLM` 上、$\eta = 10^{-2}$ 且 $\theta = 1.0$ 裁剪时，损失停滞在约 $2.5$ nats，裁剪在 $6\%$ 的步上触发，是较小学习率下的两倍。一位同事建议把裁剪阈值降到 $\theta = 0.2$ 以缩短步长。这能修复停滞吗？
2. **AdamW 二阶矩恢复时间：** 假设一次未经裁剪、正常幅值 $100\times$ 的梯度尖峰击中 AdamW，使 $v_t$ 乘以 $1 + (1-\beta_2)10^4$。在 $\beta_2 = 0.999$ 与 $\beta_2 = 0.95$ 下，$v_t$ 中那份额外贡献衰减到 $e^{-3} \approx 5\%$ 各需多少步？
3. **权重 EMA 何时毫无增益？** 在我们最终的 $3{,}000$ 步验证表中，为什么配置运行的活跃权重与其权重 EMA 的验证损失能相差在 $0.001$ nats 之内？
:::

::: {.slide title="概念检查：裁剪、尖峰恢复与权重 EMA（答案）"}
[Check Your Understanding]{.kicker}

::: {.d2l-note}
**答案：**

1. **不能。** 由于 AdamW 把 $\hat{\mathbf{m}}_t$ 除以 $\sqrt{\hat{\mathbf{v}}_t}$，用更紧的全局裁剪阈值 $\theta = 0.2$ 重缩放 $\mathbf{g}_t$ 会同时重缩放分子和分母，使稳态坐标步长 $\approx \eta$ 保持不变。你必须 **降低学习率 $\eta$**（例如降到 $3 \times 10^{-3}$）。
2. 衰减到 $e^{-3}$ 需要 $3\,\tau_2 = \frac{3}{1 - \beta_2}$ 步：在 $\beta_2 = 0.999$ 时为 **$3{,}000$ 步**，而在 $\beta_2 = 0.95$ 时仅需 **$60$ 步**（恢复快 $50\times$）。
3. 因为配置运行以 **余弦衰减到 $\eta_T = 0$** 结束，噪声球在最后几步已收缩到零；权重 EMA 在评估 **未冷却的恒定学习率或 WSD 平台期检查点** 时才大放异彩。
:::
:::

::: {.slide title="总结：实践优化诊断与配方"}
[Key Takeaways]{.kicker}

| 运维支柱 | 数学规则 / 机制 | 健康遥测目标 | 生产角色 |
| :--- | :--- | :--- | :--- |
| **全局范数裁剪** | $\mathbf{g} \leftarrow \min\!\left(1, \frac{\theta}{\|\mathbf{g}\|_2}\right)\mathbf{g}$ ($\theta = 1.0$) | 在 $<2\%\text{--}5\%$ 的步上触发（护栏）；若 $>20\%$，降低 $\eta$ | 限制早期 SGD 步长；保护 AdamW 的 $\mathbf{v}_t$ 免受尖峰影响 |
| **$\beta_2 = 0.95$ 与回退** | $\tau_2 = \frac{1}{1-\beta_2} = 20$ 步（对比 $0.999$ 时的 $1{,}000$ 步） | 尖峰时回退约 $100$ 步并跳过 $200\text{--}500$ 个 batch | 防止单次尖峰使 $\sqrt{\hat{\mathbf{v}}_t}$ 瘫痪 $2{,}300$ 步 |
| **权重平均（EMA）** | $\bar{\mathbf{x}}_t = \alpha\bar{\mathbf{x}}_{t-1} + (1-\alpha)\mathbf{x}_t$ ($\alpha \in [0.995, 0.9999]$) | 窗口 $\frac{1}{1-\alpha} > \frac{1}{\eta\lambda_{\text{curv}}}$；在早期下降之后启动 | 在恒定学习率轨迹上追平余弦衰减的准确率 |
| **短程校准** | 在 $10\%$ 视野（$3{,}000$ 步中的 $300$ 步）上扫描 $\eta_0$ | 选在停滞阈值之下 $3\times$ 的 $\eta_0$；检查 $b_{\text{noise}}$ | 用单次完整训练运行的 $30\%$ 校准峰值学习率 |
| **现代默认配方** | AdamW $(0.9, 0.95)$，仅矩阵的 $\lambda = 0.1$，裁剪 $1.0$ | $1\text{--}5\%$ 线性预热 + 余弦或 WSD 衰减至 $\le 0.1\eta_0$ | 跨 Transformer 与现代深度网络的可靠基线 |
:::
