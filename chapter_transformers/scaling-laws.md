# 缩放律
:label:`sec_scaling-laws`

预训练 Transformer 语言模型（:numref:`sec_gpt`）时，有两个宏观量决定了算力开销：$L$ 个 Transformer 块中**非嵌入参数 $N$** 的数目，以及经优化器流过的**训练词元 $D$** 的数目。由于每个词元在每个参数上所需的浮点运算次数（FLOPs）是可预测的，固定的训练算力预算 $C$（以 FLOPs 计）就迫使我们在模型规模 $N$ 与数据预算 $D$ 之间直接权衡：是训练一个更大的模型、跑更少的步数，还是在更多词元上训练一个更小的模型？

经验性的**神经缩放律** :cite:`kaplan2020scaling` 揭示出，验证交叉熵损失在 $N$ 与 $D$ 跨越多个数量级的范围内，遵循一个平滑的幂律曲面 $\mathcal{L}(N, D)$。随后 :citet:`hoffmann2022training` 表明，在固定预训练算力 $C \approx 6 N D$ 下最小化损失，要求模型参数 $N^*(C)$ 与训练词元 $D^*(C)$ 按**相同比例**缩放（$N^* \propto C^{1/2}, D^* \propto C^{1/2}$，每个参数约 $D^* / N^* \approx 20$ 个词元，:numref:`fig_mdl-transformers-chinchilla`）。本节推导参数清点式 $N \approx 12 L d^2$ 与 FLOP 规则 $C \approx 6 N D$，用精确的算子计数器验证二者，在 WikiText-103 上运行一个覆盖 5 种规模与 3 种词元预算的 15 模型缩放网格，并解释为什么计入**推理成本**后，现代开源模型会转向把更小的模型训练到远超 Chinchilla 比例的程度。

```{.python .input #scaling-laws-scaling-laws-and-the-modern-recipe}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #scaling-laws-scaling-laws-and-the-modern-recipe}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #scaling-laws-1}
%%tab pytorch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode
```

## 计数参数（$N \approx 12 L d^2$）与 FLOPs（$C \approx 6 N D$）

### 块与嵌入

在一个隐藏宽度为 $d$、采用标准多头注意力（$H_{\textrm{kv}} = H$）与 `SwiGLU` 宽度 $d_{\textrm{ff}} = \operatorname{round}(\frac{8}{3}d)$（:numref:`sec_transformer-block`）的稠密 $L$ 块 `GPT` 中：

- 每个注意力子层含有四个 $d \times d$ 投影矩阵（$\mathbf{W}_q, \mathbf{W}_k, \mathbf{W}_v, \mathbf{W}_o$）：**$4 d^2$** 个参数。
- 每个 `SwiGLU` FFN 含有三个矩阵（$\mathbf{W}_g, \mathbf{W}_1 \in \mathbb{R}^{d \times \frac{8}{3}d}$ 与 $\mathbf{W}_2 \in \mathbb{R}^{\frac{8}{3}d \times d}$）：**$8 d^2$** 个参数。
- 因此每个块含有 **$12 d^2$** 个矩阵参数（外加 $2d$ 个 `RMSNorm` 增益），而 $L$ 个块含有

  $$N \;=\; 12 L d^2$$

  个非嵌入矩阵参数，同时共享的词元嵌入表额外贡献 $V d$ 个参数：

```{.python .input #scaling-laws-counting-parameters-1}
%%tab pytorch
gpt = d2l.GPT
```

```{.python .input #scaling-laws-counting-parameters-1}
%%tab jax
def gpt(*args, **kwargs):  # Fresh random weights for every model
    return d2l.GPT(*args, **kwargs, rngs=nnx.Rngs(d2l.get_key()))
```

我们在 6 块字节级 `GPT` 与 12 块 GPT-2 Small 上验证了非嵌入参数数目等于 $12 L d^2$（相差在可忽略的 $O(Ld)$ 归一化增益与偏置之内）：

```{.python .input #scaling-laws-a-parameter-census}
%%tab pytorch, jax
def census(model):
    L, d = len(model.blks), model.num_hiddens
    emb = d2l.num_params(model.token_emb) + (
        d2l.num_params(model.pos_emb) if model.pos == 'learned' else 0)
    total = d2l.num_params(model)
    print(f'embedding {emb / 1e6:6.2f}M ({emb / total:5.1%}),  '
          f'blocks {(total - emb) / 1e6:6.2f}M '
          f'= {(total - emb) / (L * d ** 2):.2f} L d^2,  '
          f'total {total / 1e6:.2f}M')

census(gpt(256))
census(gpt(50257, num_hiddens=768, num_heads=12, num_blks=12,
           pos='learned', norm='layer', act='gelu', bias=True))
```

### 每个参数与每个词元消耗六个 FLOP

为什么一个训练词元在 $N = 12 L d^2$ 个线性投影参数上大约消耗 $6 N$ FLOPs？

1. **前向传播（每词元 $2 N$ FLOPs）：** 把词元向量 $\mathbf{x} \in \mathbb{R}^{d_{\textrm{in}}}$ 乘以权重矩阵 $\mathbf{W} \in \mathbb{R}^{d_{\textrm{in}} \times d_{\textrm{out}}}$，会执行 $d_{\textrm{in}} d_{\textrm{out}}$ 次乘加 $= 2 P$ FLOPs（其中 $P = d_{\textrm{in}} d_{\textrm{out}}$ 是该矩阵的参数数目）。在 $D$ 个词元上对所有 $N$ 个矩阵参数求和，就得到 $2 N D$ 次前向 FLOPs。
2. **反向传播（每词元 $4 N$ FLOPs）：** 在 $\mathbf{Y} = \mathbf{X}\mathbf{W}$ 上做反向传播，每个词元需要*两*次规模为 $P$ 的矩阵乘法：$\nabla_{\mathbf{X}}\mathcal{L} = (\nabla_{\mathbf{Y}}\mathcal{L})\mathbf{W}^\top$（$2P$ FLOPs）与 $\nabla_{\mathbf{W}}\mathcal{L} = \mathbf{X}^\top(\nabla_{\mathbf{Y}}\mathcal{L})$（$2P$ FLOPs），合计 $4 N D$ 次反向 FLOPs。

把前向与反向传播相加，就得到基本的训练算力近似式 :cite:`kaplan2020scaling`：

$$
C \;\approx\; 6 N D.
$$
:eqlabel:`eq_six_nd`

（若进一步计入长度为 $T$ 的上下文窗口上 $Q K^\top$ 与 $A V$ 注意力分数点积，会再增加 $12 L T d D$ FLOPs，即把 $6 N D$ 乘以 $1 + \frac{T}{6d}$；只要 $T \ll 6d$，它就接近 $1$。跳过因果注意力矩阵被屏蔽那一半的实现，会把这一修正减半。）

### 用硬件计数器核对算术
:label:`subsec_scaling-laws-checking`

我们可以在 `gpt(256, act='gelu')` 的单个训练步上，把 :eqref:`eq_six_nd` 直接与框架给出的精确 FLOP 计数做核对：

:begin_tab:`pytorch`
PyTorch 的 `FlopCounterMode` 会统计每个算子的 FLOPs。
:end_tab:

:begin_tab:`jax`
XLA 的代价分析会在 CPU 上统计编译后程序的 FLOPs。
:end_tab:

```{.python .input #scaling-laws-checking-the-arithmetic}
%%tab pytorch
model = gpt(256, act='gelu')
X = torch.randint(0, 256, (64, 128))
Y = torch.randint(0, 256, (64, 128))
N = sum(p.numel() for p in model.parameters() if p.ndim == 2)
with sdpa_kernel(SDPBackend.MATH):  # Attention as visible matrix products
    with FlopCounterMode(display=False) as fwd:
        loss = F.cross_entropy(model(X).flatten(0, 1), Y.flatten())
    with FlopCounterMode(display=False) as bwd:
        loss.backward()
f, b = fwd.get_total_flops(), bwd.get_total_flops()
print(f'forward {f:.3e} FLOPs, {f / (2 * N * X.numel()):.3f} x 2ND')
print(f'step    {f + b:.3e} FLOPs, {(f + b) / (6 * N * X.numel()):.3f} x 6ND')
print(f'backward / forward = {b / f:.2f}')
```

```{.python .input #scaling-laws-checking-the-arithmetic}
%%tab jax
model = gpt(256, act='gelu')
key_x, key_y = jax.random.split(d2l.get_key())
X = jax.random.randint(key_x, (64, 128), 0, 256)
Y = jax.random.randint(key_y, (64, 128), 0, 256)
graphdef, params, rest = nnx.split(model, nnx.Param, ...)
N = sum(p.size for p in jax.tree.leaves(params) if p.ndim == 2)
# Count on the CPU: on a GPU the count depends on the kernels XLA picks
params, rest, X, Y = jax.device_put((params, rest, X, Y), d2l.cpu())

def loss_fn(params, X, Y):
    logits = nnx.merge(graphdef, params, rest)(X)
    return optax.softmax_cross_entropy_with_integer_labels(
        logits.reshape(-1, logits.shape[-1]), Y.reshape(-1)).mean()

f = jax.jit(loss_fn).lower(params, X, Y).compile().cost_analysis()['flops']
s = jax.jit(jax.value_and_grad(loss_fn)).lower(
    params, X, Y).compile().cost_analysis()['flops']
print(f'forward {f:.3e} FLOPs, {f / (2 * N * X.size):.3f} x 2ND')
print(f'step    {s:.3e} FLOPs, {s / (6 * N * X.size):.3f} x 6ND')
print(f'backward / forward = {(s - f) / f:.2f}')
```

实测的反向传播约为前向传播的两倍（$2.0\text{--}2.1\times$），而 $6 N D$（已计入共享的输出头与 $12 L T d D$ 注意力分数项）与精确算子计数的偏差在几个百分点以内。

## WikiText-103 上的小型缩放研究

### 五种模型规模与三种数据预算
:label:`subsec_scaling-laws-five-sizes`

为了亲手观察缩放行为，我们在 WikiText-103 上训练一个 **15 个模型**的网格：五种架构，非嵌入参数跨越 $N \in [0.3\textrm{M}, 14\textrm{M}]$（`(d, L, H)` 从 `(96, 3, 4)` 到 `(384, 8, 8)`），与三种步数预算 $s \in \{500, 1000, 2000\}$ 步（对应 $D \in \{4.10\textrm{M}, 8.19\textrm{M}, 16.38\textrm{M}\}$ 个训练字节）交叉组合：

```{.python .input #scaling-laws-a-corpus-bigger-than-a-novella}
%%tab pytorch, jax
data = d2l.WikiText103(batch_size=64, num_steps=128)
print(f'{len(data.train) / 1e6:.0f}M training bytes, '
      f'{len(data.val) / 1e6:.2f}M validation bytes, '
      f'vocabulary of {len(data.vocab)}')
```

语料加载完成后，我们用随宽度缩放的峰值学习率 $\eta = 2 \times 10^{-3} \cdot (256 / d)$ 训练全部 $5 \times 3 = 15$ 个 `(size, budget)` 配置，并记录每个模型非嵌入参数数目 `Ns` 与验证交叉熵 `val`：

```{.python .input #scaling-laws-five-sizes-one-diet-1}
%%tab pytorch, jax
sizes = ((96, 3, 4), (128, 3, 4), (192, 4, 6), (256, 6, 8), (384, 8, 8))
budgets = (500, 1000, 2000)  # Steps of 64 windows of 128 bytes
Ns, train, val = [], [], {num_steps: [] for num_steps in budgets}
for d, num_blks, num_heads in sizes:
    for num_steps in budgets:
        model = gpt(len(data.vocab), num_hiddens=d, num_heads=num_heads,
                    num_blks=num_blks)
        optimizer = d2l.LMOptimizer(model, lr=2e-3 * 256 / d,
                                    num_steps=num_steps,
                                    warmup=max(100, num_steps // 10))
        losses = d2l.train_steps(model, data, optimizer, num_steps)
        val[num_steps].append(
            math.log(d2l.lm_perplexity(model, data.val_dataloader())))
    # The size of the models just trained, and the training loss of the
    # longest of their runs
    Ns.append(d2l.num_params(model) - d2l.num_params(model.token_emb))
    train.append(sum(losses[-50:]) / 50)
    print(f'd = {d:3d}, {num_blks} blocks, N = {Ns[-1] / 1e6:5.2f}M: '
          'validation ' + ' / '.join(f'{val[s][-1]:.2f}' for s in budgets)
          + f', training {train[-1]:.2f}')
```

### 损失与模型规模、数据预算及算力的关系

对每个词元预算 $D$，把验证交叉熵对非嵌入参数 $N$ 画在对数坐标轴上；再把它对总训练算力 $C = 6 N D$ 作图：

```{.python .input #scaling-laws-five-sizes-one-diet-2}
%%tab pytorch, jax
tokens = {s: s * 64 * 128 for s in budgets}  # Tokens read in s steps
d2l.plot(Ns, [val[s] for s in budgets], 'non-embedding parameters N',
         'validation loss (nats)',
         legend=[f'D = {tokens[s] / 1e6:.1f}M' for s in budgets],
         xscale='log', yscale='log', fmts=('C0o-', 'C1s-', 'C2^-'),
         legend_loc='outside')
```

把同样的 15 个验证损失重新对总训练算力 $C = 6 N D$ 作图（并打印三个算力相近、$C \approx 2\text{--}3 \times 10^{14}\textrm{ FLOPs}$ 且彼此相差在 $2\times$ 以内的运行），可以看出算力最优的模型规模如何随 FLOP 预算增长而向上移动：

```{.python .input #scaling-laws-equal-compute}
%%tab pytorch, jax
d2l.plot([[6 * N * tokens[s] for s in budgets] for N in Ns],
         [[val[s][i] for s in budgets] for i in range(len(Ns))],
         'training compute C = 6ND (FLOPs)', 'validation loss (nats)',
         legend=[f'N = {N / 1e6:.2f}M' for N in Ns], xscale='log',
         fmts=('C0o-', 'C1s-', 'C2^-', 'C3v-', 'C4D-'), legend_loc='outside')
for i, s in ((2, 2000), (3, 1000), (4, 500)):  # Larger N, fewer tokens
    print(f'N = {Ns[i] / 1e6:5.2f}M, D = {tokens[s] / 1e6:4.1f}M tokens: '
          f'C = {6 * Ns[i] * tokens[s]:.1e} FLOPs, '
          f'validation {val[s][i]:.2f}')
```

有两个规律很突出：

1. 在最大的词元预算下（$2{,}000$ 步，$D = 16.4\textrm{M}$ 字节），验证损失在小模型与中等模型上随 $\log N$ 几乎线性下降，直到最大的模型（$N = 14.16\textrm{M}$）处才趋于平缓——在那里 $2{,}000$ 步（$D/N \approx 1.2$ 字节/参数）相对于 $14\textrm{M}$ 个参数而言，数据仍然严重不足。
2. 把全部 15 次运行都对总训练 FLOPs $C = 6 N D$ 作图时，它们的下包络描出了**帕累托最优算力前沿**：在低算力处小模型胜出；在更高算力处，大模型一旦获得足够的步数就会反超。

## 算力最优分配（Chinchilla 缩放）

### Chinchilla 参数化律

:citet:`hoffmann2022training`（以及 :citet:`Besiroglu.Erdil.Barnett.ea.2024` 的重新拟合）把验证损失曲面 $\mathcal{L}(N, D)$ 建模为不可约的文本熵下界 $L_\infty$ 与 $N$、$D$ 两项幂律惩罚之和：

$$
\mathcal{L}(N, D) \;=\; L_\infty \;+\; \frac{A}{N^\alpha} \;+\; \frac{B}{D^\beta}.
$$
:eqlabel:`eq_chinchilla_law`

### 算力最优划分（$N^*(C)$ 与 $D^*(C)$）

在约束 $C = 6 N D$ 下（代入 $D = C / (6N)$ 并令 $\partial \mathcal{L} / \partial N = 0$）关于 $N$ 与 $D$ 最小化 :eqref:`eq_chinchilla_law`，可得最优模型规模 $N^*(C)$ 与最优词元预算 $D^*(C)$ 都遵循幂律缩放：

$$
N^*(C) \;=\; G \left(\frac{C}{6}\right)^a, \qquad D^*(C) \;=\; G^{-1} \left(\frac{C}{6}\right)^b,
$$
:eqlabel:`eq_chinchilla_optimum`

其中

$$
\begin{aligned}
a &\;=\; \frac{\beta}{\alpha + \beta}, \qquad b \;=\; \frac{\alpha}{\alpha + \beta}, \\
G &\;=\; \left(\frac{\alpha A}{\beta B}\right)^{\frac{1}{\alpha + \beta}}.
\end{aligned}
$$
:eqlabel:`eq_chinchilla_allocation`

![Chinchilla 律的损失等高线，在参数与训练词元平面上采用下文介绍的 Besiroglu 等人（2024）重新拟合常数。虚线：等算力预算 $C = 6ND$；圆点：每个预算下的算力最优模型；橙色：算力最优路径。Chinchilla 的方块落在其预算的最优点上，遮住了对应的圆点；Llama 3 8B 的预算与 Chinchilla 相近，却远在路径之外，规模只有最优值的十分之一。](../img/mdl-transformers-chinchilla.svg)
:label:`fig_mdl-transformers-chinchilla`

由于 $\alpha \approx \beta \approx 0.34\text{--}0.37$，指数满足 $a \approx b \approx 0.5$：当训练算力 $C$ 增加 $100\times$ 时，模型规模 $N^*$ 与训练词元 $D^*$ 都增加约 $10\times$，从而使算力最优比例 $D^* / N^* \approx 20$ 个词元/参数大致保持不变。

这并非这个问题的第一个答案。两年前，:citet:`kaplan2020scaling` 拟合了同类的幂律，并得出结论：任何额外算力的大部分都应投入模型，即 $N^* \propto C^{0.73}$，留给数据的只有 $D^* \propto C^{0.27}$（:numref:`fig_mdl-transformers-kaplan-chinchilla`）。两项研究结论相左，主要源于学习率调度。Kaplan 等人对所有运行使用同一种调度，并从中间检查点读取较小词元预算对应的损失，而在这些检查点上学习率尚未衰减。这使得在较少词元上的训练显得比实际更差，于是数据看起来不如实际那么有用。他们的模型也很小，最多 $1.5\textrm{B}$ 个参数。Hoffmann 等人训练了最多 $16\textrm{B}$ 个参数的模型，并让余弦调度与每次运行的长度相匹配。我们上面的网格也是如此，这正是它 15 次运行各自拥有一个余弦时间视界的原因（练习 :exref:`ex_scaling-laws-frozen-learning-rate` 会测量反之会怎样）。

![两种已发表指数（$0.73$，Kaplan 等人；$0.5$，Hoffmann 等人）下，算力最优模型规模随训练算力的变化。两条直线都经过 $10^{18}$ FLOPs 处的同一个模型，只有斜率来自论文。预算扩大 $100\times$ 时，第一个指数要求模型扩大 $29\times$，第二个指数只需 $10\times$。方块标记 Chinchilla。](../img/mdl-transformers-kaplan-chinchilla.svg)
:label:`fig_mdl-transformers-kaplan-chinchilla`

下面的函数 `optimum` 在 Chinchilla 的训练预算 $C = 5.76 \times 10^{23}$ FLOPs 处对 :eqref:`eq_chinchilla_optimum` 求值，一次用 Hoffmann 等人发表的常数，一次用 Besiroglu 等人的重新拟合：

```{.python .input #scaling-laws-the-optimal-split}
%%tab pytorch, jax
fits = {'Hoffmann et al.': (1.69, 406.4, 410.7, 0.34, 0.28),
        'Besiroglu et al.': (1.82, 482.0, 2085.4, 0.348, 0.366)}

def optimum(C, L_inf, A, B, alpha, beta):
    G = (alpha * A / (beta * B)) ** (1 / (alpha + beta))
    N = G * (C / 6) ** (beta / (alpha + beta))
    return N, C / (6 * N)

for name, fit in fits.items():
    N, D = optimum(5.76e23, *fit)
    print(f'{name:17s} N* = {N / 1e9:3.0f}B, D* = {D / 1e12:.2f}T, '
          f'{D / N:3.0f} tokens per parameter')
```

### 为推理而训练到超越 Chinchilla 最优点

为什么 Llama 3 8B（:numref:`fig_mdl-transformers-chinchilla`）在同一预训练算力 $C \approx 7 \times 10^{23}$ FLOPs 下，要用 $15\textrm{T}$ 个词元训练一个 8B 参数的模型（$D / N \approx 1{,}875$ 个词元/参数，接近 Chinchilla 比例的 $100\times$），而不是用 $1.4\textrm{T}$ 个词元训练一个 Chinchilla 最优的 $70\textrm{B}$ 模型？

因为 Chinchilla 只最小化**预训练 FLOPs $6 N D$**，忽略了模型部署后服务时花掉的 $2 N D_{\textrm{inf}}$ 次推理 FLOPs 与 KV 缓存内存 :cite:`Sardana.Portes.Doubov.ea.2024`。沿等损失等高线 $\mathcal{L}(N, D) = \mathcal{L}_{\textrm{target}}$ 移动可以看出：一个在 $15\textrm{T}$ 个词元上过度训练的 8B 模型，损失接近按 Chinchilla 分配训练的 $30\textrm{B}\text{--}40\textrm{B}$ 模型，而此后每个推理词元的服务成本便宜 $4\text{--}5\times$：

```{.python .input #scaling-laws-training-past-the-optimum}
%%tab pytorch, jax
L_inf, A, B, alpha, beta = fits['Besiroglu et al.']
loss = lambda N, D: L_inf + A / N ** alpha + B / D ** beta
reported = {'Chinchilla': (70e9, 1.4e12), 'Llama 3 8B': (8e9, 15e12),
            'Llama 3 405B': (405e9, 15.6e12), 'OLMo 2 7B': (7e9, 4.05e12),
            'Gemma 3 27B': (27e9, 14e12)}
for name, (N, D) in reported.items():
    N_opt, D_opt = optimum(6 * N * D, L_inf, A, B, alpha, beta)
    print(f'{name:12s} {D / N:5.0f} tokens per parameter, '
          f'{N / N_opt:4.2f} x optimal size, '
          f'loss +{loss(N, D) - loss(N_opt, D_opt):.3f}')
```

## 小结

一个宽度为 $d$、使用 SwiGLU（$d_{\textrm{ff}} \approx \frac{8}{3}d$）的稠密 $L$ 层 Transformer 含有 **$N \approx 12 L d^2$** 个非嵌入矩阵参数（注意力中 $4 L d^2$，FFN 中 $8 L d^2$），并在 $D$ 个词元上消耗 **$C \approx 6 N D$** 次训练 FLOPs（前向 $2 N D$，反向 $4 N D$，:eqref:`eq_six_nd`）。在 **Chinchilla 缩放律** $\mathcal{L}(N, D) = L_\infty + A N^{-\alpha} + B D^{-\beta}$（:eqref:`eq_chinchilla_law`）下，在固定预训练算力 $C = 6 N D$ 处最小化验证损失，会使参数与词元分别按指数 $a = \beta/(\alpha+\beta) \approx 0.5$ 与 $b = \alpha/(\alpha+\beta) \approx 0.5$ 缩放（:eqref:`eq_chinchilla_optimum`--:eqref:`eq_chinchilla_allocation`），大致得到 $D^* / N^* \approx 20$ 个词元/参数。计入**生命周期推理算力**（$2 N D_{\textrm{inf}}$）与服务延迟后，总算力最优点会沿等损失等高线向更小的模型 $N$ 移动，即在每参数数百或数千个词元上过度训练。

## 练习

1. **注意力分数 FLOP 修正（$1 + T / (6d)$）。** 式 :eqref:`eq_six_nd` 忽略了注意力分数/值乘积 $\mathbf{Q}\mathbf{K}^\top$ 与 $\mathbf{A}\mathbf{V}$，以及输出头 $\mathbf{H}^{(L)}\mathbf{E}^\top$。
   1. 证明在宽度为 $d$、窗口长度为 $T$ 的 $L$ 块模型中，前向注意力点积每个窗口执行 $4 L T^2 d$ FLOPs（每词元 $4 L T d$ FLOPs），而前向 + 反向注意力点积每词元执行 $12 L T d$ FLOPs（当利用因果对称性并由 FlashAttention 处理时为 $6 L T d$）。
   2. 取 $6 L T d$ 与 $6 N = 72 L d^2$ 之比，证明因果注意力引入的相对 FLOP 比例为 $T / (12 d)$（不对因果块跳过时为 $T / (6 d)$）。在多大的上下文长度 $T^*$ 处，注意力与 Llama 3 8B（$d = 4096$）的线性投影 FLOPs 持平？

2. **缩放网格中的总参数与非嵌入参数。** 我们在 WikiText-103 上 5 种规模的扫描中，每个模型都使用字节词表（$V = 256$），此时 $V d$ 至多约为 $12 L d^2$ 的 $7\%$。如果同样的五个 `(d, L, H)` 骨干改用 $V = 128{,}256$ 个词元的 BPE 词表（Llama 3），请重新运行 `census`。在最小模型（`d=96, L=3`）与最大模型（`d=384, L=8`）中，嵌入表分别占总参数的多少比例？为什么 :citet:`kaplan2020scaling` 针对 $N_{\textrm{non-emb}} = 12 L d^2$ 而非 $N_{\textrm{total}}$ 拟合幂律？
   :exlabel:`ex_scaling-laws-embedding-count`

3. **余弦衰减视界与固定步数视界。** 在我们的 15 次运行缩放研究中，每个预算 $s \in \{500, 1000, 2000\}$ 都运行各自的余弦调度，在学习率到达第 $s$ 步时衰减到零（把调度与运行长度相匹配，是 :citet:`hoffmann2022training` 对 :citet:`kaplan2020scaling` 的关键修正）。对中等模型 `(192, 4, 6)` 重新运行三种预算，但在 `LMOptimizer` 内只使用一个固定余弦视界 `num_steps=2000`，仅在第 500、1000 与 2000 步读取验证损失。未能在 $s = 500$ 与 $s = 1000$ 处衰减学习率，会把短运行的损失高估多少？
   :exlabel:`ex_scaling-laws-frozen-learning-rate`

4. **把 Chinchilla 律拟合到我们的 15 点网格。** 使用 `scipy.optimize.minimize`（或网格搜索 + 非线性最小二乘），把 :eqref:`eq_chinchilla_law` 的参数 $(L_\infty, A, B, \alpha, \beta)$ 拟合到我们在 WikiText-103 扫描中测得的 15 个 `(N, D, val_loss)` 点上。这个字节级 15 点网格给出的缩放指数 $a = \beta/(\alpha+\beta)$ 与 $b = \alpha/(\alpha+\beta)$ 是多少？
   :exlabel:`ex_scaling-laws-fit-grid`

5. **考虑推理需求 $D_{\textrm{inf}}$ 的生命周期算力优化。** 一个规模为 $N$、在 $D$ 个词元上训练、并部署来服务 $D_{\textrm{inf}}$ 个推理词元的模型，消耗总生命周期 FLOPs $C_{\textrm{tot}}(N, D) = 6 N D + 2 N D_{\textrm{inf}}$。
   1. 对 $\mathcal{L}(N, D) = L_\infty + A N^{-\alpha} + B D^{-\beta} = \mathcal{L}_{\textrm{target}}$ 使用拉格朗日乘子，证明在生命周期算力最小点 $(N^*, D^*)$ 处，边际比例满足

      $$\frac{\beta B (D^*)^{-\beta}}{\alpha A (N^*)^{-\alpha}} \;=\; \frac{6 N^* D^*}{6 N^* D^* + 2 N^* D_{\textrm{inf}}} \;=\; \frac{1}{1 + \frac{D_{\textrm{inf}}}{3 D^*}}.$$

   2. 验证当 $D_{\textrm{inf}} = 0$ 时，此式退化为 Chinchilla 平衡 $\alpha A (N^*)^{-\alpha} = \beta B (D^*)^{-\beta}$，并在 $\mathcal{L}_{\textrm{target}} = \mathcal{L}(70\textrm{B}, 1.4\textrm{T})$、$D_{\textrm{inf}} \in \{10\textrm{T}, 100\textrm{T}, 500\textrm{T}\}$ 个词元时数值求解 $(N^*, D^*)$。
   :exlabel:`ex_scaling-laws-training-for-inference`

6. **激活检查点与 $8 N D$ 规则。** 完整的块级激活检查点在前向传播中只保存每个块的输入 $\mathbf{X}^{(\ell-1)}$（$2 N D$ FLOPs），并在反向传播中、计算反向矩阵乘积（$4 N D$ FLOPs）之前重新计算每个块的前向传播。证明激活检查点把预训练算力公式从 $C \approx 6 N D$ 变为 $C \approx 8 N D$，并求出在 :eqref:`eq_chinchilla_optimum` 中把 $6$ 换成 $8$ 时，$N^*(C)$ 与 $D^*(C)$ 在固定 FLOP 预算 $C$ 下如何缩放。

[Discussions](https://d2l.discourse.group/t/36780)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §11.6]{.kicker}

神经缩放律与算力最优训练（Chinchilla）<br>**N ≈ 12Ld² 与 C ≈ 6ND · 15 模型缩放网格 · IsoFLOP 等高线 · Chinchilla 最优点 · 为推理而过度训练**
:::
:::

::: {.slide title="为什么一次 10²⁵-FLOP 的训练必须在开始前就规划好"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- 预训练一个前沿语言模型是一笔不可重复的资本支出，要占用数千块 GPU 长达数月（Llama 3 405B 为 $3.8 \times 10^{25}\text{ FLOPs}$）。
- **根本的分配问题：** 给定固定的训练算力预算 $C \approx 6 N D$，应如何在模型参数 $N$ 与训练词元 $D$ 之间分配 $C$，才能最小化验证损失 $\mathcal{L}(N, D)$？
:::

::: {.col .fig .big}
@fig:ch11-tf-scale-budget-tradeoff
:::
:::
:::

::: {.slide title="参数清点：块（12Ld²）与嵌入（Vd）"}
[参数核算]{.kicker}

在隐藏宽度为 $d$、$H_{\text{kv}} = H$ 且使用 `SwiGLU`（$d_{\text{ff}} \approx \frac{8}{3}d$）的 $L$ 块稠密 Transformer 中，每个块含有 $4d^2$ 个注意力权重与 $8d^2$ 个 FFN 权重：

$$N_{\mathrm{blocks}} = 12 L d^2, \qquad N_{\mathrm{total}} = 12 L d^2 + V d + \text{norms/pos}$$

- **小词表（$V = 256$ 字节）：** 嵌入表仅占我们 $4.79\text{M}$ 参数模型的 $1.4\%$（$N_{\text{blocks}} = 12.01\,L d^2$）。
- **大 BPE 词表（GPT-2 Small 中 $V = 50{,}257$）：** 嵌入表与位置表共占 $124.4\text{M}$ 个参数中的 $39.4\text{M}$（$31.6\%$），而 12 个块占 $85.0\text{M}$（$12.02\,L d^2$）。
:::

::: {.slide title="实现参数清点"}
[参数核算]{.kicker}

@scaling-laws-a-parameter-census
:::

::: {.slide title="为什么训练对每个参数与词元都要花六个 FLOP"}
[C ≈ 6ND 定律]{.kicker}

::: {.cols .vc}
::: {.col}
- 对每个含 $P = d_{\text{in}} d_{\text{out}}$ 个参数、在 $D$ 个词元上的线性投影 $\mathbf{Y} = \mathbf{X}\mathbf{W}$：
  $$C \approx \underbrace{2 N D}_{\text{forward}} + \underbrace{4 N D}_{\text{backward}} = 6 N D$$
- **前向（每词元 $2P$ FLOPs）：** $\mathbf{Y} = \mathbf{X}\mathbf{W}$。
- **反向（每词元 $4P$ FLOPs）：** 激活梯度 $\nabla_{\mathbf{X}}\mathcal{L} = (\nabla_{\mathbf{Y}}\mathcal{L})\mathbf{W}^\top$（$2P$）+ 权重梯度 $\nabla_{\mathbf{W}}\mathcal{L} = \mathbf{X}^\top(\nabla_{\mathbf{Y}}\mathcal{L})$（$2P$）。
:::

::: {.col .fig}
@fig:ch11-tf-scale-six-nd
:::
:::
:::

::: {.slide title="计入注意力分数点积"}
[注意力 FLOP 项]{.kicker}

::: {.cols .vc}
::: {.col}
- 在每个块内部，注意力还计算 $\mathbf{Q}\mathbf{K}^\top$ 与 $\mathbf{A}\mathbf{V}$（每词元 $4Td$ 次前向 FLOPs，而线性投影为每词元 $24d^2$ 次 FLOPs），由此带来的相对修正为 $T / (6d)$（有因果块跳过时为 $T / (12d)$）。
- **短上下文（$T \ll 6d$）：** 在我们的字节级 GPT 中只有约 $+8\%$（$T = 128, d = 256$）。
- **长上下文交叉点（$T \ge 6d$）：** 在 Llama 3 8B（$d = 4{,}096$）中，当 $T = 6d = 24{,}576$ 个词元时与投影 FLOPs 持平。
:::

::: {.col .fig .big}
@fig:ch11-tf-scale-attn-crossover
:::
:::
:::

::: {.slide title="用精确的硬件计数器验证 C ≈ 6ND" only="pytorch"}
[FLOP 实证审计]{.kicker}

用 `FlopCounterMode` 测量 `gpt(256, act='gelu')` 在批 $(64, 128)$（$D_{\text{step}} = 8{,}192$ 个词元）上的完整前向 + 反向步，印证了解析推导：

@!scaling-laws-checking-the-arithmetic

::: {.d2l-note .rule}
精确的矩阵乘法 FLOP 计数落在 **$1.082 \times 6 N D$**，与 $1 + \frac{4 L T d}{2 N} = 1.082$ 在三位小数内吻合；反向与前向之比为 **$\mathbf{2.00}$**（$4 N D$ 对 $2 N D$）。
:::
:::

::: {.slide title="用精确的硬件计数器验证 C ≈ 6ND" only="jax"}
[FLOP 实证审计]{.kicker}

用编译后步骤的 HLO `cost_analysis()` 测量 `gpt(256, act='gelu')` 在批 $(64, 128)$（$D_{\text{step}} = 8{,}192$ 个词元）上的完整前向 + 反向步，印证了解析推导：

@!scaling-laws-checking-the-arithmetic

::: {.d2l-note .rule}
HLO 代价分析报告 **$1.116 \times 6 N D$**，反向与前向之比为 **$2.06$**，比矩阵乘法预测值 $1 + \frac{4 L T d}{2 N} = 1.082$ 与比例 $2$（$4 N D$ 对 $2 N D$）高出几个百分点。
:::
:::

::: {.slide title="WikiText-103 上的 15 模型实证缩放研究"}
[缩放网格设计]{.kicker}

为了亲手观察神经缩放律，我们训练一个 $5 \times 3$ 的 **15 个字节级 GPT** 网格，非嵌入参数 $N$ 跨越 $43\times$ 的范围，数据预算 $D$ 有三种：

| 实验维度 | 我们 15 次运行网格中的取值 | 范围与目的 |
| :--- | :--- | :--- |
| **5 种骨干规模 `(d, L, H)`** | `(96, 3, 4)`、`(128, 3, 4)`、`(192, 4, 6)`、`(256, 6, 8)`、`(384, 8, 8)` | $N \in [0.33\text{M},\; 14.16\text{M}]$ 个非嵌入参数（$43\times$ 跨度） |
| **3 种步数预算（$s$ 步）** | $500$、$1{,}000$、$2{,}000$ 步（每步 $8{,}192$ 字节） | $D \in \{4.1\text{M},\; 8.2\text{M},\; 16.4\text{M}\}$ 字节（$\le 6\%$ 的 $270\text{M}$ 语料） |
| **随宽度缩放的峰值学习率** | $\eta_{\max}(d) = 2 \times 10^{-3} \cdot (256 / d)$ | 最优 AdamW 学习率与宽度 $d$ 成反比 |
| **匹配的余弦视界** | 预热 $\max(100, s/10)$，余弦在第 $s$ 步衰减到 $0$ | 每次运行都在自身退火调度的终点处评估 |
:::

::: {.slide title="陷阱：固定视界会扭曲缩放指数"}
[实验方法陷阱]{.kicker}

::: {.cols .vc}
::: {.col}
- **Hoffmann 等人（2022）对 Kaplan 等人（2020）的修正：** 在单个 $2{,}000$ 步的余弦调度中，第 $500$ 步处的学习率仍在峰值附近（$\eta_{500} \approx 0.9\,\eta_{\max}$）。
- **系统性的小预算偏差：** 从未退火调度的中间检查点读取结果，会人为夸大短运行的损失，使额外的词元 $D$ 看起来不如额外的参数 $N$ 有价值。
:::

::: {.col .fig .big}
@fig:ch11-tf-scale-cosine-horizon
:::
:::
:::

::: {.slide title="网格结果：仅增加 N 的收益递减"}
[实证缩放曲面]{.kicker}

::: {.cols .vc}
::: {.col}
- **在固定词元 $D$ 下增大 $N$：** 模型规模扩大三倍，从 $0.59\text{M} \to 1.77\text{M}$ 使损失下降 $0.05\text{--}0.09\text{ nats}$；而从 $4.72\text{M} \to 14.16\text{M}$ 扩大三倍只换来 $0.02\text{--}0.04\text{ nats}$，因为 $500\text{--}2{,}000$ 步让 $14.16\text{M}$ 的模型缺乏数据。
- **在固定规模 $N$ 下增大 $D$：** 词元数翻两番（$4.1\text{M} \to 16.4\text{M}$）使每种模型规模的验证损失都下降 **$0.20\text{--}0.27\text{ nats}$**。
:::

::: {.col .fig}
@!scaling-laws-five-sizes-one-diet-2
:::
:::
:::

::: {.slide title="IsoFLOP 权衡：更小的模型训练更久胜出"}
[帕累托算力前沿]{.kicker}

::: {.cols .vc}
::: {.col}
- **把全部 15 次运行对总 FLOPs $C = 6 N D$ 作图：** 不同模型规模的曲线在算力 $C$ 上重叠处，**在更多词元上训练的较小模型**始终取得更低的验证损失。
- **具体的 IsoFLOP 对比：**
  - $N = 14.16\text{M}$、$D = 4.1\text{M}$（$C = 3.5 \times 10^{14}$）：**$1.42\text{ nats}$**
  - $N = 4.72\text{M}$、$D = 8.2\text{M}$（$C = 2.3 \times 10^{14}$）：**$1.34\text{ nats}$**
  - $N = 1.77\text{M}$、$D = 16.4\text{M}$（$C = 1.7 \times 10^{14}$）：**$1.29\text{ nats}$**（在*一半* FLOPs 下取得最低损失）。
:::

::: {.col .fig}
@!scaling-laws-equal-compute
:::
:::
:::

::: {.slide title="Chinchilla 参数化缩放律"}
[参数化损失曲面]{.kicker}

::: {.cols .vc}
::: {.col}
- Hoffmann 等人（2022）把验证损失 $\mathcal{L}(N, D)$ 分解为三个可加项：
  $$\mathcal{L}(N, D) = L_\infty + \frac{A}{N^\alpha} + \frac{B}{D^\beta}$$
- **熵下界（$L_\infty \approx 1.7\text{--}1.8$）：** 自然语言的不可约熵。
- **模型容量（$A / N^\alpha$）与数据样本（$B / D^\beta$）：** 幂律惩罚，$\alpha \approx 0.35, \beta \approx 0.37$。
:::

::: {.col .fig}
@fig:ch11-tf-scale-chinchilla-surface
:::
:::
:::

::: {.slide title="推导算力最优划分 N*(C) 与 D*(C)"}
[约束优化]{.kicker}

要在固定算力预算 $C = 6 N D$ 下最小化 $\mathcal{L}(N, D)$，把 $D = C / (6N)$ 代入 $\mathcal{L}(N, C/(6N))$，并令关于 $N$ 的导数为零：

$$\frac{d}{dN}\left(L_\infty + A N^{-\alpha} + B (C/6)^{-\beta} N^\beta\right) = -\alpha A N^{-\alpha-1} + \beta B (C/6)^{-\beta} N^{\beta-1} = 0$$

- **令边际收益相等（$\alpha A (N^*)^{-\alpha} = \beta B (D^*)^{-\beta}$）：** 在算力最优点，有限模型惩罚与有限数据惩罚以成比例的速度缩小：
  $$N^*(C) = G\left(\frac{C}{6}\right)^a, \qquad D^*(C) = G^{-1}\left(\frac{C}{6}\right)^b$$
  其中 $a = \frac{\beta}{\alpha + \beta}$、$b = \frac{\alpha}{\alpha + \beta}$、$G = \left(\frac{\alpha A}{\beta B}\right)^{\frac{1}{\alpha + \beta}}$。
- **等比缩放（$a \approx b \approx 0.5$）：** 因为 $\alpha \approx \beta$，算力 $C$ 缩放 $100\times$ 会使 **$N^*$ 与 $D^*$ 都缩放约 $10\times$**。
:::

::: {.slide title="IsoFLOP 等高线与算力最优路径"}
[几何直觉]{.kicker}

::: {.cols .vc}
::: {.col}
- **IsoFLOP 预算线（虚线，在对数–对数坐标下斜率为 $-1$）：** 等训练算力 $C = 6 N D$ 的直线。
- **算力最优脊线（橙线，斜率 $\approx +1$）：** 连接切点 $(N^*(C), D^*(C))$，即各预算线与尽可能低的损失等高线相切之处。
- **每参数 20 词元法则：** 沿橙色路径，$D^* / N^* \approx 20$ 个词元/参数（`Chinchilla` 70B 用 $1.4\text{T}$ 个词元）。
:::

::: {.col .fig}
@fig:mdl-transformers-chinchilla
:::
:::
:::

::: {.slide title="IsoFLOP 等高线与算力最优路径（续）"}
[几何直觉]{.kicker}

在 Chinchilla 的预算 $C = 5.76 \times 10^{23}$ FLOPs 处，对两种已发表的拟合求闭式最优解 $N^*(C), D^*(C)$：

@scaling-laws-the-optimal-split
:::

::: {.slide title="调和 Kaplan（2020）与 Chinchilla（2022）"}
[指数为何偏移]{.kicker}

::: {.cols .vc}
::: {.col}
- **Kaplan 等人（2020）：** 通过从未退火的学习率调度中读取中间损失、并省略嵌入参数 $V d$，得到 $N^* \propto C^{0.73}, D^* \propto C^{0.27}$。
- **Chinchilla（2022）与后续复现：** 让余弦衰减视界与每个预算 $s$ 匹配，并计入总参数/FLOPs，得到 $N^* \propto C^{0.50}, D^* \propto C^{0.50}$（$D^* / N^* \approx 20$）。
:::

::: {.col .fig .big}
@fig:ch11-tf-scale-kaplan-vs-chinchilla
:::
:::
:::

::: {.slide title="为什么部署中的模型训练到远超 Chinchilla 比例"}
[推理感知缩放]{.kicker}

看看近期开源权重模型相对于其 Chinchilla 预训练最优点处在什么位置：

@!scaling-laws-training-past-the-optimum

- **Chinchilla 只优化预训练成本（$6 N D$）：** 它对每个生成词元的推理 FLOPs（$2 N$）以及模型发布后服务所占的显存赋予**零成本**。
- **最优点附近的损失等高线很平缓：** 用 $15\text{T}$ 个词元训练 `Llama 3 8B`（$1{,}875\text{ 词元/参数}$，为该预算下 Chinchilla 最优规模的 $0.10\times$），相比 Chinchilla 最优的 $\sim 80\text{B}$ 模型只多付 $+0.054\text{ nats}$，却让**每个推理词元的生成成本降低 $\sim 10\times$**。
:::

::: {.slide title="生命周期算力：平衡预训练与服务"}
[总拥有成本]{.kicker}

::: {.cols .vc}
::: {.col}
- 在 $D$ 个训练词元与 $D_{\text{inf}}$ 个生成的推理词元上的总生命周期算力为：
  $$C_{\mathrm{lifetime}}(N, D) = 6 N D + 2 N D_{\mathrm{inf}}$$
- **Llama 3 8B（$D = 15\text{T}$）与同等损失的 34B Chinchilla 模型的回收阈值：** 多花的 $5.9 \times 10^{23}$ 次前期训练 FLOPs，为每个生成词元节省 $5.2 \times 10^{10}\text{ FLOPs}$，经过 **$D_{\text{inf}} \approx 11.3\text{T}$ 个推理词元**后即可回收。
:::

::: {.col .fig}
@fig:ch11-tf-scale-lifetime-tco
:::
:::
:::

::: {.slide title="概念检查：FLOP 核算与预算分配"}
[检验你的理解]{.kicker}

用三个计算检验你对缩放律的掌握：

1. **GPT-2 Small 的算力与注意力修正：** GPT-2 Small 共有 $N = 124\text{M}$ 个参数（$d = 768$），在上下文长度 $T = 1{,}024$ 下大约用 $D = 10\text{B}$ 个词元训练。估计其 $6ND$ 训练 FLOPs 以及注意力分数的相对修正 $T / (6d)$。
2. **算力预算扩大 100 倍：** 如果某个实验室把预训练算力预算 $C$ 扩大 $100\times$（从 $10^{23}$ 到 $10^{25}\text{ FLOPs}$），模型参数 $N^*$ 与训练词元 $D^*$ 应分别扩大多少倍，才能保持在 Chinchilla 算力最优路径上（$a \approx b \approx 0.5$）？
3. **激活检查点（$8ND$）：** 完整的块级激活检查点会在反向传播（$4ND$）期间重新计算一次前向传播（$2ND$）。这会如何改变每词元的训练成本公式？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **$C \approx 6 \times (1.24 \times 10^8) \times 10^{10} \approx \mathbf{7.4 \times 10^{18}\text{ FLOPs}}$**，且注意力项在线性投影之上再加 $T / (6d) = 1024 / (6 \times 768) \approx \mathbf{22.2\%}$。
2. $N^*$ 与 $D^*$ 都按 **$100^{0.5} = \mathbf{10\times}$** 缩放，使比例 $D^* / N^* \approx 20$ 个词元/参数保持不变。
3. 作为换取每层 $O(1)$ 激活内存的代价，总训练算力从 $C \approx 6 N D$ 增加 $33\%$，变为 **$C \approx (2 + 2 + 4) N D = \mathbf{8 N D}$**。
:::
:::

::: {.slide title="小结：参数、FLOP 与 Chinchilla 缩放律"}
[核心要点]{.kicker}

| 规律 / 量 | 公式 | 实际含义与经验法则 |
| :--- | :--- | :--- |
| **非嵌入参数** | $N \approx 12 L d^2$（$4 L d^2$ 注意力 $+ 8 L d^2$ FFN） | 对稠密模型精确到 $<1\%$；共享嵌入时再加 $V d$ |
| **训练 FLOPs** | $C \approx 6 N D \cdot \bigl(1 + \frac{T}{6d}\bigr)$ | $2ND$ 前向 $+ 4ND$ 反向；只有 $T \gtrsim 6d$ 时注意力才占主导 |
| **Chinchilla 损失曲面** | $\mathcal{L}(N, D) = L_\infty + A N^{-\alpha} + B D^{-\beta}$ | 可加分解为熵下界、容量误差与数据误差 |
| **算力最优划分** | $N^*(C) \propto C^{\frac{\beta}{\alpha+\beta}} \approx C^{0.5},\; D^*(C) \propto C^{0.5}$ | 让 $N$ 与 $D$ 随 $\sqrt{C}$ 等比例扩大；维持 $D^* / N^* \approx 20\text{ tokens/param}$ |
| **推理最优偏移** | 沿 $\mathcal{L}(N,D)=\mathcal{L}_0$ 最小化 $6 N D + 2 N D_{\text{inf}}$ | 把更小的模型训练到 $200\text{--}2{,}000\text{ tokens/param}$，以大幅削减服务成本 |
:::
