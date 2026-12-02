# Transformer 模块
:label:`sec_transformer-block`

自注意力（:numref:`chap_attention`）在序列位置之间混合信息：每个词元的输出是其所关注位置的值向量的加权平均。然而，注意力层本身只是在加权和周围施加线性投影（$W_Q, W_K, W_V, W_O$）。若没有逐位置的非线性、残差连接与归一化，仅仅堆叠注意力层无法构建分层的逐词元特征，也无法可靠地在数十层中传播信号。

**Transformer 模块** :cite:`Vaswani.Shazeer.Parmar.ea.2017` 将多头注意力与逐位置**前馈网络（FFN）**配对，用加性**残差连接** :cite:`He.Zhang.Ren.ea.2016` 包裹每个子层，并用**层归一化**稳定激活（:numref:`fig_transformer-block`）。三项设计升级将现代模块与 2017 年的原始 Transformer 区分开来：

1. **归一化位置：** 将归一化从残差流本身（**post-norm**）移到每个子层的输入（**pre-norm**），从而在深度上保留一条不衰减的恒等路径。
2. **归一化形式：** 用均方根归一化（**`RMSNorm`**）以及可选的逐头**查询--键归一化（`QK-Norm`）**取代均值居中的 `LayerNorm`，以更少的内存带宽开销约束激活与注意力 logits。
3. **门控前馈网络：** 用门控 **`SwiGLU`** 网络（$d_{\textrm{ff}} \approx \frac{8}{3}d$）取代双矩阵的 ReLU/GELU MLP（$d_{\textrm{ff}} = 4d$），在完全相同的 $8d^2$ 参数与 FLOP 预算下提升表示质量。

```{.python .input #transformer-block-the-transformer-block}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #transformer-block-the-transformer-block}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## Transformer 模块的组成

Transformer 模块在共享的**残差流** $\mathbf{X} \in \mathbb{R}^{B \times n \times d}$ 上运作（:numref:`sec_what-attention-computes`）。两个连续的子层并不覆盖 $\mathbf{X}$，而是从流中读取、计算一个更新，再把结果加回：

- **多头注意力（词元混合）** 是序列位置之间相互作用的唯一场所：每个词元查询整个序列（:numref:`sec_multihead-attention`），并把检索到的上下文向量加到自己的流上。
- **逐位置前馈网络（通道混合）** 对每个词元向量 $\mathbf{x}_i \in \mathbb{R}^d$ 独立地施加同一个 MLP，变换注意力所累积的特征。稠密模块中大约三分之二的参数位于 FFN 内。

在现代 Transformer 采用的 **pre-norm** 排布（:numref:`fig_transformer-block`）中，每个子层在计算更新之前先归一化自己的输入：

$$
\begin{aligned}
\mathbf{H} &= \mathbf{X} + \textrm{Attn}\!\bigl(\textrm{Norm}(\mathbf{X})\bigr), \\
\mathbf{Y} &= \mathbf{H} + \textrm{FFN}\!\bigl(\textrm{Norm}(\mathbf{H})\bigr).
\end{aligned}
$$
:eqlabel:`eq_preln-block`

![Transformer 模块：注意力与逐位置 FFN 从残差流读取并把结果加回。左侧为 2017 年的排布：归一化位于流本身之上，在每次加法之后。右侧为现代排布：归一化移到每个分支上，流从输入到输出不间断运行。](../img/mdl-transformers-block-anatomy.svg)
:label:`fig_transformer-block`

## 归一化

### Pre-Norm 与 Post-Norm

原始的 2017 Transformer :cite:`Vaswani.Shazeer.Parmar.ea.2017` 与 BERT :cite:`Devlin.Chang.Lee.ea.2018` 采用 **post-norm**，把归一化*放在残差流本身之上*，在每次加法之后：

$$
\begin{aligned}
\mathbf{H} &= \textrm{Norm}\!\bigl(\mathbf{X} + \textrm{Attn}(\mathbf{X})\bigr), \\
\mathbf{Y} &= \textrm{Norm}\!\bigl(\mathbf{H} + \textrm{FFN}(\mathbf{H})\bigr).
\end{aligned}
$$
:eqlabel:`eq_postln-block`

现代架构为何从 :eqref:`eq_postln-block` 切换到 :eqref:`eq_preln-block`？我们无需训练一步，即可在初始化时直接看到两者的差别——使用一个极简的模块 `MiniBlock`，其标志 `pre_norm` 在两种排布之间切换：

```{.python .input #transformer-block-two-arrangements}
%%tab pytorch
class MiniBlock(nn.Module):
    """Attention + MLP on a residual stream; norm placement as a flag."""
    def __init__(self, num_hiddens, pre_norm):
        super().__init__()
        self.pre_norm = pre_norm
        self.attention = d2l.MultiHeadAttention(num_hiddens, 4)
        self.W_1 = nn.Linear(num_hiddens, 4 * num_hiddens)
        self.W_2 = nn.Linear(4 * num_hiddens, num_hiddens)
        self.norm1 = nn.LayerNorm(num_hiddens, eps=1e-5)
        self.norm2 = nn.LayerNorm(num_hiddens, eps=1e-5)

    def ffn(self, X):  # exact GELU
        return self.W_2(F.gelu(self.W_1(X)))

    def forward(self, X):
        if self.pre_norm:
            Y = self.norm1(X)
            X = X + self.attention(Y, Y, Y)
            return X + self.ffn(self.norm2(X))
        X = self.norm1(X + self.attention(X, X, X))
        return self.norm2(X + self.ffn(X))
```

```{.python .input #transformer-block-two-arrangements}
%%tab jax
class MiniBlock(nnx.Module):
    """Attention + MLP on a residual stream; norm placement as a flag."""
    def __init__(self, num_hiddens, pre_norm, *, rngs):
        self.pre_norm = pre_norm
        self.attention = d2l.MultiHeadAttention(num_hiddens, 4, rngs=rngs)
        self.W_1 = d2l.Linear(num_hiddens, 4 * num_hiddens, rngs=rngs)
        self.W_2 = d2l.Linear(4 * num_hiddens, num_hiddens, rngs=rngs)
        self.norm1 = nnx.LayerNorm(num_hiddens, epsilon=1e-5, rngs=rngs)
        self.norm2 = nnx.LayerNorm(num_hiddens, epsilon=1e-5, rngs=rngs)

    def ffn(self, X):  # exact GELU
        return self.W_2(jax.nn.gelu(self.W_1(X), approximate=False))

    def __call__(self, X):
        if self.pre_norm:
            Y = self.norm1(X)
            X = X + self.attention(Y, Y, Y)
            return X + self.ffn(self.norm2(X))
        X = self.norm1(X + self.attention(X, X, X))
        return self.norm2(X + self.ffn(X))
```

### 初始化时的信号传播与词元坍缩
:label:`subsec_signal-propagation`

考虑把一批随机的单位方差词元向量 $\mathbf{X}^{(0)} \in \mathbb{R}^{B \times n \times d}$ 送入 $L = 32$ 个刚初始化的模块。下面的 `signal_stats` 函数重新抽取堆栈中每个权重矩阵，若未给出 `std` 则采用与 2017 Transformer 相同的 Xavier 初始化，否则采用 $\mathcal{N}(0, \textrm{std}^2)$ 元素。在每个模块 $\ell \in \{1, \dots, L\}$ 处，我们追踪三个量：

1. **流的**标准差——$\mathbf{X}^{(\ell)}$ 中所有元素；
2. **词元离散度**——定义为 $n$ 个序列位置上的标准差（若所有 $n$ 个词元坍缩到同一向量则为零）；以及
3. **查询梯度范数** $\|\partial \mathcal{L} / \partial W_q^{(\ell)}\|_F$——自堆栈顶部的单位标量损失反向传播而回：

```{.python .input #transformer-block-signal-propagation-at-initialization-1}
%%tab pytorch
def signal_stats(pre_norm, std=None, num_blks=32, num_hiddens=256):
    """Token spread, stream RMS, and gradient norms of a fresh stack whose
    weight matrices are Xavier, or N(0, std^2) if std is given."""
    blks = nn.ModuleList([MiniBlock(num_hiddens, pre_norm)
                          for _ in range(num_blks)])
    init = (nn.init.xavier_uniform_ if std is None  # the 2017 initialization
            else lambda W: nn.init.normal_(W, std=std))
    for p in blks.parameters():
        if p.ndim == 2:
            init(p)
    norm = torch.linalg.vector_norm
    H = torch.randn(2, 64, num_hiddens)
    spread, rms = [], []
    for blk in blks:
        H = blk(H)
        spread.append(norm(H - H.mean(1, keepdim=True)) / norm(H))
        rms.append(H.pow(2).mean().sqrt())
    (H * torch.randn_like(H)).mean().backward()  # generic readout loss
    grad_q = [norm(blk.attention.W_q.weight.grad) for blk in blks]
    proj = {n: norm(getattr(blks[-1].attention, n).weight.grad).item()
            for n in ('W_q', 'W_k', 'W_v', 'W_o')}
    return {'spread': torch.stack(spread).tolist(),
            'rms': torch.stack(rms).tolist(),
            'grad_q': torch.stack(grad_q).tolist(), 'proj': proj}
```

```{.python .input #transformer-block-signal-propagation-at-initialization-1}
%%tab jax
def signal_stats(pre_norm, std=None, num_blks=32, num_hiddens=256):
    """Token spread, stream RMS, and gradient norms of a fresh stack whose
    weight matrices are Xavier, or N(0, std^2) if std is given."""
    rngs = nnx.Rngs(d2l.get_key())
    stack = nnx.Sequential(*[MiniBlock(num_hiddens, pre_norm, rngs=rngs)
                             for _ in range(num_blks)])
    init = (nnx.initializers.xavier_uniform() if std is None  # as in 2017
            else nnx.initializers.normal(std))
    for _, m in nnx.iter_graph(stack):
        if isinstance(m, nnx.Linear):
            m.kernel[...] = init(d2l.get_key(), m.kernel.shape)
    X = jax.random.normal(d2l.get_key(), (2, 64, num_hiddens))
    R = jax.random.normal(d2l.get_key(), X.shape)
    # Full fp32 products: on a GPU, JAX's default TF32 rounding (about 1e-3)
    # would swamp token differences of 1e-4
    with jax.default_matmul_precision('highest'):
        H, spread, rms = X, [], []
        for blk in stack.layers:
            H = blk(H)
            spread.append(jnp.linalg.norm(H - H.mean(1, keepdims=True))
                          / jnp.linalg.norm(H))
            rms.append(jnp.sqrt((H ** 2).mean()))
        g = nnx.grad(lambda m: (m(X) * R).mean())(stack)  # generic readout
    gnorm = lambda k, n: jnp.linalg.norm(
        g['layers'][k]['attention'][n]['kernel'][...])
    grad_q = [gnorm(k, 'W_q') for k in range(num_blks)]
    proj = {n: float(gnorm(num_blks - 1, n))
            for n in ('W_q', 'W_k', 'W_v', 'W_o')}
    return {'spread': jnp.stack(spread).tolist(),
            'rms': jnp.stack(rms).tolist(),
            'grad_q': jnp.stack(grad_q).tolist(), 'proj': proj}
```

Post-norm 为何在深度上丢失词元多样性？把每个词元拆分为所有词元共享的部分与属于自己的部分，$\mathbf{x}_i = \boldsymbol{\mu} + \boldsymbol{\delta}_i$，其中 $\boldsymbol{\mu} = \frac{1}{n}\sum_j \mathbf{x}_j$ 是 $n$ 个位置上的均值（:numref:`fig_mdl-transformers-token-collapse`）。在初始化时，注意力权重接近均匀，因此每个词元接收到几乎相同的更新 $\mathbf{u} \approx \mathbf{W}_o\mathbf{W}_v\boldsymbol{\mu}$：偏差相互抵消，只有均值被传递下去。两个投影各自把其输入的平方长度乘以 $g^2 = d\sigma^2$（$\sigma^2$ 为权重元素的方差），而随机向量 $\mathbf{u}$ 几乎与 $\boldsymbol{\mu}$ 正交。因此共享部分的能量按因子 $1 + g^4$ 增长，而偏差保持不变。随后的归一化无法修复这一点。它以同一因子重新缩放每个词元，从而恢复了流的长度，却没有恢复均值与偏差之间的平衡。

![一个 post-norm 模块中的词元坍缩。每个词元拆分为共享均值 $\boldsymbol{\mu}$ 与其自身的偏差 $\boldsymbol{\delta}_i$。近乎均匀的注意力给每个词元加上相同的更新 $\mathbf{u} \approx \mathbf{W}_o\mathbf{W}_v\boldsymbol{\mu}$，于是只有均值增长。随后的归一化以同一因子重新缩放所有词元，从而缩小偏差。图中按 Xavier 初始化（$g = 1$）绘制，此时 $\mathbf{u}$ 与 $\boldsymbol{\mu}$ 等长，因子为 $1/\sqrt{2}$。](../img/mdl-transformers-token-collapse.svg)
:label:`fig_mdl-transformers-token-collapse`

令 $\rho = n\|\boldsymbol{\mu}\|^2 / \sum_i \|\boldsymbol{\delta}_i\|^2$ 为共享能量与词元专属能量之比。每个模块把 $\rho$ 乘以 $1 + g^4$。词元离散度（即流的范数中落在偏差内的比例）为 $s = (1 + \rho)^{-1/2}$，而 $n$ 个独立随机词元起始于 $\rho_0 = 1/(n-1)$。因此 $k$ 个模块之后，我们预期

$$
s_k \approx \Bigl(1 + \frac{(1 + g^4)^k}{n - 1}\Bigr)^{-1/2}.
$$
:eqlabel:`eq_collapse-rate`

一旦均值占主导，离散度便以每模块 $1/\sqrt{1 + g^4}$ 的因子收缩，在 Xavier 初始化（$g = 1$）下即 $1/\sqrt{2}$。值得注意的是，FFN 并不出现在 :eqref:`eq_collapse-rate` 中。它对每个词元分别作用，无法区分均值与偏差，因此对其比值的影响很小（练习 :exref:`ex_transformer-block-ffn-width-rounding`）。

在 pre-norm（:eqref:`eq_preln-block`）下，残差流从不被归一化分母除：展开 $L$ 个模块得到直接和 $\mathbf{X}^{(L)} = \mathbf{X}^{(0)} + \sum_{\ell=1}^{2L} \mathbf{U}^{(\ell)}$。由于 $2L$ 个独立的子层输出为流添加方差，未缩放的 pre-norm 流 RMS 随深度按 $\sqrt{1 + 2\ell\sigma^2}$ 增长（为使所有 $2L$ 个子层沉积的总方差在任意深度 $L$ 保持 $O(1)$，GPT-2 :cite:`Radford.Wu.Child.ea.2019` 把每个模块残差输出投影 `W_o` 与 `W_2` 的初始化标准差缩放 $1/\sqrt{2L}$，正如我们在 :numref:`sec_gpt` 中所实现、并在练习 :exref:`ex_transformer-block-stream-variance` 中所检验）。与此同时，在 post-norm 中，BERT :cite:`Devlin.Chang.Lee.ea.2018` 用更小的标准差 $\sigma = 0.02$ 初始化所有线性权重，从而放缓坍缩 :eqref:`eq_collapse-rate`（在 $d = 256$ 时 $g^2 \approx 0.10$、$g^4 \approx 0.01$）。让我们比较这三种配置（`post-norm`、`pre-norm` 和 `post-norm, std 0.02`）在 32 个模块上的表现：

```{.python .input #transformer-block-signal-propagation-at-initialization}
%%tab pytorch, jax
arms = {'post-norm': (False, None), 'pre-norm': (True, None),
        'post-norm, std 0.02': (False, 0.02)}
stats, predicted = {}, {}
at = lambda xs, ks=(8, 16, 32): ' '.join(f'{xs[k - 1]:.1e}' for k in ks)
for name, (pre_norm, std) in arms.items():
    stats[name] = s = signal_stats(pre_norm, std)
    print(f'{name}: stream RMS at k=32 {s["rms"][-1]:.2f}')
    print(f'  token spread at k=8,16,32: {at(s["spread"])}')
    if not pre_norm:  # rho_0 = 1/63 for 64 random tokens; Xavier: g = 1
        g2 = 1 if std is None else 256 * std ** 2
        predicted[name] = [(1 + (1 + g2 ** 2) ** k / 63) ** -0.5
                           for k in range(1, 33)]
        print(f'  predicted:                 {at(predicted[name])}')
    print(f'  W_q grad norm at k=1,8,16,32: {at(s["grad_q"], (1, 8, 16, 32))}')
    print('  grad norms at k=32: ' + '  '.join(
        f'{n} {g:.1e}' for n, g in s['proj'].items()))
```

我们把两个 post-norm 配置的实测词元离散度（虚线，$n = 64$）与模块 $k = 1, \ldots, 32$ 处的预测 :eqref:`eq_collapse-rate` 绘制在一起：

```{.python .input #transformer-block-signal-propagation-at-initialization-3}
%%tab pytorch, jax
d2l.plot(list(range(1, 33)), [s['spread'] for s in stats.values()]
         + list(predicted.values()), 'block index k', 'token spread',
         legend=list(arms) + ['predicted'], yscale='log', ylim=(1e-6, 2),
         fmts=('C0-', 'C1-', 'C2-', 'k:', 'k:'), figsize=(4.5, 3.3),
         legend_loc='lower left')
```

在标准 Xavier post-norm（`post-norm`）下，词元离散度到第 32 个模块时已坍缩到几乎为零（$\sim 10^{-4}$），紧密贴合预测 :eqref:`eq_collapse-rate`：序列中所有词元都被挤压成几乎相同的向量。实测曲线略低于虚线，这是 FFN 的微小贡献。缩小 post-norm 初始化（`post-norm, std 0.02`）使每个模块的收缩足够缓慢，从而在 32 个模块上保留词元离散度。Pre-norm（`pre-norm`）并非免疫，因为其注意力子层同样会加到共享均值上。但其流随深度增长，因此每次更新的权重都小于前一次，离散度缓慢衰减：即使在 Xavier 尺度下，32 个模块之后仍剩下三分之一以上（与此同时，流 RMS 按 $\sqrt{L}$ 增长，除非与 $1/\sqrt{2L}$ 的输出投影缩放配对；练习 :exref:`ex_transformer-block-stream-variance`）。

### 初始化时的梯度

词元坍缩是前向传播的性质，但它同时决定了哪些权重能够学习。我们绘制查询投影的梯度范数 $\|\partial \mathcal{L} / \partial W_q^{(\ell)}\|_F$ 随模块索引 $\ell \in \{1, \dots, 32\}$ 的变化：

```{.python .input #transformer-block-signal-propagation-at-initialization-2}
%%tab pytorch, jax
d2l.plot(list(range(1, 33)), [s['grad_q'] for s in stats.values()],
         'block index k', 'query projection gradient norm',
         legend=list(arms), yscale='log', ylim=(1e-12, 1),
         fmts=('C0-', 'C1-', 'C2-'), figsize=(4.5, 3.3),
         legend_loc='lower left')
```

在 `post-norm` 中，查询梯度在第 1 个模块处最大，约为 $10^{-2}$，到第 32 个模块降至约 $10^{-9}$。这与深层 MLP 的梯度消失恰好相反——在后者中，离损失最远的层得到的梯度最小。梯度并非在回传途中丢失。它丢失是因为深层模块在前向途中看到的情况：一旦进入某模块的词元几乎重合，每个键都得到相同的分数、每个值都相同，于是移动一个查询不会改变输出。相应地，查询梯度按词元离散度的平方收缩，一个因子来自分数仅通过偏差 $\boldsymbol{\delta}_i$ 而不同，另一个因子来自值也是如此，键梯度随之收缩。其他权重不受影响。在第 32 个模块处，`W_v` 与 `W_o` 的梯度在 `post-norm` 与 `pre-norm` 中量级相同（上文每种配置打印的最后一行）。

在 `pre-norm` 中，$\partial \mathbf{X}^{(L)} / \partial \mathbf{X}^{(\ell)} = I + \cdots$ 里的恒等项 $I$ 把梯度从损失带到每个模块。其查询梯度也并非均匀：随词元离散度缓慢衰减，它在整个堆栈上下降约 30 倍。但在 post-norm 损失超过六个数量级之处，它仍保持在 $10^{-3}$ 以上。:citet:`xiong2020layer` 分析了 post-norm Transformer 在初始化时的另一种失衡——靠近输出的参数梯度过大——并证明这正是 post-norm 训练依赖学习率预热、而 pre-norm 无需预热的原因。

### 均方根归一化（RMSNorm）
:label:`subsec_rmsnorm`

标准 LayerNorm（:numref:`sec_batch_norm`）按均值 $\mu = \frac{1}{d}\sum_j x_j$ 对每个词元向量 $\mathbf{x} \in \mathbb{R}^d$ 做中心化，除以其标准差，并施加可学习的增益 $\boldsymbol{\gamma}$ 与偏置 $\boldsymbol{\beta}$。:citet:`Zhang.Sennrich.2019` 表明，均值中心化与加性偏置对训练稳定性的贡献甚微：真正重要的是对均方根幅度做归一化。去掉 $\mu$ 与 $\boldsymbol{\beta}$ 便得到 **RMSNorm**：

$$
\begin{aligned}
\textrm{RMSNorm}(\mathbf{x}) &= \frac{\mathbf{x}}{\textrm{RMS}(\mathbf{x})} \odot \boldsymbol{\gamma}, \\
\textrm{RMS}(\mathbf{x}) &= \sqrt{\frac{1}{d}\sum_{j=1}^{d} x_j^2 + \epsilon},
\end{aligned}
$$
:eqlabel:`eq_rmsnorm`

其中 $\boldsymbol{\gamma} \in \mathbb{R}^d$ 初始化为全 1，$\epsilon = 10^{-5}$。由于 RMSNorm 对每个词元只计算一次均值平方归约 $\frac{1}{d}\sum_j x_j^2$，而非同时计算均值和方差，它以更少的内存归约次数达到与 LayerNorm 相当的效果：

```{.python .input #transformer-block-rmsnorm}
%%tab pytorch
def rms_norm(X, weight=1, eps=1e-5):
    return X / torch.sqrt((X * X).mean(-1, keepdim=True) + eps) * weight

x = torch.tensor([1.0, 2.0, 3.0, 6.0])
rmsnorm, layernorm = nn.RMSNorm(4, eps=1e-5), nn.LayerNorm(4, eps=1e-5)
show = lambda v: ' '.join(f'{a:5.2f}' for a in v.tolist())
print(f'ours vs. nn.RMSNorm: max deviation '
      f'{(rms_norm(x) - rmsnorm(x)).abs().max():.1e}')
for name, v in (('x', x), ('3x', 3 * x), ('x + 10', x + 10)):
    print(f'{name:>6}: RMSNorm {show(rms_norm(v))} | '
          f'LayerNorm {show(layernorm(v))}')
```

```{.python .input #transformer-block-rmsnorm}
%%tab jax
def rms_norm(X, weight=1, eps=1e-5):
    return X / jnp.sqrt((X * X).mean(-1, keepdims=True) + eps) * weight

x = jnp.array([1.0, 2.0, 3.0, 6.0])
rngs = nnx.Rngs(d2l.get_key())  # both start at unit gain and zero shift
rmsnorm = nnx.RMSNorm(4, epsilon=1e-5, rngs=rngs)
layernorm = nnx.LayerNorm(4, epsilon=1e-5, rngs=rngs)
show = lambda v: ' '.join(f'{a:5.2f}' for a in v.tolist())
print(f'ours vs. nnx.RMSNorm: max deviation '
      f'{jnp.abs(rms_norm(x) - rmsnorm(x)).max():.1e}')
for name, v in (('x', x), ('3x', 3 * x), ('x + 10', x + 10)):
    print(f'{name:>6}: RMSNorm {show(rms_norm(v))} | '
          f'LayerNorm {show(layernorm(v))}')
```

### 查询--键归一化（QK-Norm）
:label:`subsec_qk-norm`

Pre-norm 归一化进入注意力子层的输入 $\mathbf{X}$，但在注意力内部，查询 $\mathbf{Q} = \textrm{Norm}(\mathbf{X})\mathbf{W}_q$ 与键 $\mathbf{K} = \textrm{Norm}(\mathbf{X})\mathbf{W}_k$ 还要乘以可学习的投影矩阵 $\mathbf{W}_q, \mathbf{W}_k$。若 $\mathbf{W}_q$ 与 $\mathbf{W}_k$ 的奇异值在训练中增长，则缩放点积 logits $\mathbf{q}_i^\top \mathbf{k}_j / \sqrt{d_h}$ 随权重尺度二次增长，把 softmax 推入 one-hot 饱和、其梯度消失 :cite:`Henry.Dachapally.Pawar.ea.2020,Dehghani.Djolonga.Mustafa.ea.2023`。

**QK-Norm** 在计算注意力分数之前，对 $\mathbf{Q}$ 与 $\mathbf{K}$ 施加宽度为 $d_h$ 的逐头 `RMSNorm`。由 Cauchy--Schwarz，两个单位 RMS 的向量点积不超过 $d_h$，于是缩放 logit $\mathbf{q}_i^\top \mathbf{k}_j / \sqrt{d_h}$ 的幅度不超过 $\sqrt{d_h}$（对随机方向具有单位方差），无论 $\|\mathbf{W}_q\|$ 与 $\|\mathbf{W}_k\|$ 增长到多大：

```{.python .input #transformer-block-normalizing-queries-and-keys}
%%tab pytorch
def logit_stats(Q, K):
    """Std of the scaled logits; mean entropy of each query's weights."""
    S = Q @ K.T / math.sqrt(Q.shape[-1])
    entropy = -(F.softmax(S, -1) * F.log_softmax(S, -1)).sum(-1).mean()
    return S.std(), entropy

d, d_h = 256, 64
X = torch.randn(64, d)                                # 64 random tokens
W_q, W_k = torch.randn(2, d, d_h) / math.sqrt(d)      # one head
for lam in (1, 4, 16):
    Q, K = X @ (lam * W_q), X @ (lam * W_k)
    s, h = logit_stats(Q, K)
    s_n, h_n = logit_stats(rms_norm(Q), rms_norm(K))
    print(f'lambda {lam:2d}: logit std {s:5.1f}, entropy {h:.2f} | '
          f'QK-norm: logit std {s_n:.2f}, entropy {h_n:.2f}')
```

```{.python .input #transformer-block-normalizing-queries-and-keys}
%%tab jax
def logit_stats(Q, K):
    """Std of the scaled logits; mean entropy of each query's weights."""
    S = Q @ K.T / math.sqrt(Q.shape[-1])
    entropy = -(jax.nn.softmax(S) * jax.nn.log_softmax(S)).sum(-1).mean()
    return S.std(), entropy

d, d_h = 256, 64
X = jax.random.normal(d2l.get_key(), (64, d))         # 64 random tokens
W_q, W_k = jax.random.normal(d2l.get_key(), (2, d, d_h)) / math.sqrt(d)
for lam in (1, 4, 16):
    Q, K = X @ (lam * W_q), X @ (lam * W_k)
    s, h = logit_stats(Q, K)
    s_n, h_n = logit_stats(rms_norm(Q), rms_norm(K))
    print(f'lambda {lam:2d}: logit std {s:5.1f}, entropy {h:.2f} | '
          f'QK-norm: logit std {s_n:.2f}, entropy {h_n:.2f}')
```

当 $Q$ 与 $K$ 在不加 QK-Norm 的情况下按 $\lambda = 4\times$ 与 $\lambda = 16\times$ 缩放时，logit 标准差二次跃升（$\approx 16$ 与 $\approx 256$），softmax 熵坍缩到接近零；而对 $Q$ 与 $K$ 施加 `rms_norm`，logit 离散度（spread）与注意力熵对权重尺度完全不变。

## 前馈网络：从 GELU 到 SwiGLU

原始的 Transformer 前馈网络是一个两层 MLP，把通道宽度从 $d$ 扩展到 $d_{\textrm{ff}} = 4d$，施加逐元素激活（:citet:`Vaswani.Shazeer.Parmar.ea.2017` 中的 $\textrm{ReLU}$、GPT-2 与 BERT 中的 $\textrm{GELU}$），再投影回 $d$：

$$
\begin{aligned}
\textrm{FFN}_{\textrm{GELU}}(\mathbf{x}) &= \textrm{GELU}(\mathbf{x}\mathbf{W}_1 + \mathbf{b}_1)\mathbf{W}_2 + \mathbf{b}_2, \\
\mathbf{W}_1 &\in \mathbb{R}^{d \times 4d}, \qquad \mathbf{W}_2 \in \mathbb{R}^{4d \times d},
\end{aligned}
$$
:eqlabel:`eq_ffn`

使用 $2 \cdot d \cdot 4d = 8d^2$ 个权重参数。

循 :citet:`Dauphin.Fan.Auli.ea.2017` 与 :citet:`Shazeer.2020`，现代 Transformer 以一个无偏置的门控 **SwiGLU** 线性单元取代 :eqref:`eq_ffn`：它取一个经 $\textrm{SiLU}$ 激活的门控投影 $\mathbf{x}\mathbf{W}_g$（$\textrm{SiLU}(z) = z \sigma(z)$）与一个线性上投影 $\mathbf{x}\mathbf{W}_1$ 的逐元素乘积，再用 $\mathbf{W}_2$ 投影回 $\mathbb{R}^d$：

$$
\textrm{FFN}_{\textrm{SwiGLU}}(\mathbf{x}) = \bigl(\textrm{SiLU}(\mathbf{x}\mathbf{W}_g) \odot (\mathbf{x}\mathbf{W}_1)\bigr)\mathbf{W}_2.
$$
:eqlabel:`eq_swiglu`

由于 `SwiGLU` 使用*三个*矩阵——形状为 $d \times d_{\textrm{ff}}$（$\mathbf{W}_g, \mathbf{W}_1$）与 $d_{\textrm{ff}} \times d$（$\mathbf{W}_2$）——令 $d_{\textrm{ff}} = \operatorname{round}(\frac{8}{3}d)$ 便给出 $3 d d_{\textrm{ff}} \approx 8d^2$，同时匹配 $4d$ GELU MLP 的参数数与 FLOP 数：

```{.python .input #transformer-block-the-feed-forward-network-1}
%%tab pytorch
class FeedForward(nn.Module):  #@save
    """Position-wise FFN: GELU MLP or SwiGLU at matched parameter count."""
    def __init__(self, num_hiddens, act='swiglu', bias=False):
        super().__init__()
        assert act in ('swiglu', 'gelu'), f'unknown act: {act!r}'
        self.act = act
        if act == 'gelu':
            width = 4 * num_hiddens
        else:  # 'swiglu': three matrices; width 8d/3 matches the MLP budget
            width = round(8 * num_hiddens / 3)
            self.W_g = nn.Linear(num_hiddens, width, bias=bias)
        self.W_1 = nn.Linear(num_hiddens, width, bias=bias)
        self.W_2 = nn.Linear(width, num_hiddens, bias=bias)

    def forward(self, X):
        if self.act == 'gelu':  # The tanh approximation, as in GPT-2
            return self.W_2(F.gelu(self.W_1(X), approximate='tanh'))
        return self.W_2(F.silu(self.W_g(X)) * self.W_1(X))
```

```{.python .input #transformer-block-the-feed-forward-network-1}
%%tab jax
class FeedForward(nnx.Module):  #@save
    """Position-wise FFN: GELU MLP or SwiGLU at matched parameter count."""
    def __init__(self, num_hiddens, act='swiglu', bias=False, *, rngs):
        assert act in ('swiglu', 'gelu'), f'unknown act: {act!r}'
        self.act = act
        if act == 'gelu':
            width = 4 * num_hiddens
        else:  # 'swiglu': three matrices; width 8d/3 matches the MLP budget
            width = round(8 * num_hiddens / 3)
            self.W_g = d2l.Linear(num_hiddens, width, use_bias=bias,
                                  rngs=rngs)
        self.W_1 = d2l.Linear(num_hiddens, width, use_bias=bias, rngs=rngs)
        self.W_2 = d2l.Linear(width, num_hiddens, use_bias=bias, rngs=rngs)

    def __call__(self, X):
        if self.act == 'gelu':  # The tanh approximation, as in GPT-2
            return self.W_2(jax.nn.gelu(self.W_1(X), approximate=True))
        return self.W_2(jax.nn.silu(self.W_g(X)) * self.W_1(X))
```

## 一个可配置的 `TransformerBlock`

我们现在组装 `TransformerBlock`，它组合了 pre-norm 或 post-norm 位置（`pre_norm`）、`RMSNorm` 或 `LayerNorm`（`norm`）、`SwiGLU` 或 `GELU` FFN（`act`）、偏置开关（`bias`），以及可插拔的 `attn_factory` 与 `ffn_factory` 钩子（后者使后续各节能够接入 :numref:`sec_gpt` 的因果 RoPE 注意力或 :numref:`sec_moe` 的混合专家层，而无需重写模块）：

```{.python .input #transformer-block-a-configurable-block}
%%tab pytorch
class TransformerBlock(nn.Module):  #@save
    """Configurable transformer block: attention + FFN on a residual
    stream."""
    def __init__(self, num_hiddens, num_heads, *, dropout=0, norm='rms',
                 act='swiglu', pre_norm=True, bias=False, attn_factory=None,
                 ffn_factory=None):
        super().__init__()
        assert norm in ('rms', 'layer'), f'unknown norm: {norm!r}'
        assert num_hiddens % num_heads == 0
        self.pre_norm = pre_norm
        make_norm = nn.RMSNorm if norm == 'rms' else nn.LayerNorm
        self.norm1 = make_norm(num_hiddens, eps=1e-5)
        self.norm2 = make_norm(num_hiddens, eps=1e-5)
        self.attention = (d2l.MultiHeadAttention(num_hiddens, num_heads,
                                                 dropout, bias=bias)
                          if attn_factory is None else attn_factory())
        self.ffn = (FeedForward(num_hiddens, act, bias=bias)
                    if ffn_factory is None else ffn_factory())
        self.dropout = nn.Dropout(dropout)

    def forward(self, X, mask=None, **attn_args):
        # attn_args go on to the attention, e.g. the RoPE tables of d2l.GPT
        if self.pre_norm:
            Y = self.norm1(X)
            X = X + self.dropout(self.attention(Y, Y, Y, mask, **attn_args))
            return X + self.dropout(self.ffn(self.norm2(X)))
        X = self.norm1(X + self.dropout(self.attention(X, X, X, mask,
                                                       **attn_args)))
        return self.norm2(X + self.dropout(self.ffn(X)))
```

```{.python .input #transformer-block-a-configurable-block}
%%tab jax
class TransformerBlock(nnx.Module):  #@save
    """Configurable transformer block: attention + FFN on a residual
    stream."""
    def __init__(self, num_hiddens, num_heads, *, dropout=0, norm='rms',
                 act='swiglu', pre_norm=True, bias=False, attn_factory=None,
                 ffn_factory=None, rngs):
        assert norm in ('rms', 'layer'), f'unknown norm: {norm!r}'
        assert num_hiddens % num_heads == 0
        self.pre_norm = pre_norm
        make_norm = nnx.RMSNorm if norm == 'rms' else nnx.LayerNorm
        self.norm1 = make_norm(num_hiddens, epsilon=1e-5, rngs=rngs)
        self.norm2 = make_norm(num_hiddens, epsilon=1e-5, rngs=rngs)
        self.attention = (d2l.MultiHeadAttention(num_hiddens, num_heads,
                                                 dropout, bias=bias,
                                                 rngs=rngs)
                          if attn_factory is None else attn_factory(rngs))
        self.ffn = (FeedForward(num_hiddens, act, bias=bias, rngs=rngs)
                    if ffn_factory is None else ffn_factory(rngs))
        self.dropout = nnx.Dropout(dropout, rngs=rngs)

    def __call__(self, X, mask=None, **attn_args):
        # attn_args go on to the attention, e.g. the RoPE tables of d2l.GPT
        if self.pre_norm:
            Y = self.norm1(X)
            X = X + self.dropout(self.attention(Y, Y, Y, mask, **attn_args))
            return X + self.dropout(self.ffn(self.norm2(X)))
        X = self.norm1(X + self.dropout(self.attention(X, X, X, mask,
                                                       **attn_args)))
        return self.norm2(X + self.dropout(self.ffn(X)))
```

### 参数数量

在 $d = 256, H = 8$ 下，把默认的现代模块（`RMSNorm`、`SwiGLU`、`bias=False`）与 2017/GPT-2 变体（`GELU`、`LayerNorm`、`bias=True`）做比较，可以确认每种配置都保持约 $\approx 12 d^2 = 786{,}432$ 个参数（注意力中 $4d^2$、FFN 中 $8d^2$）：

```{.python .input #transformer-block-shapes-and-parameters-1}
%%tab pytorch
blocks = {'default': TransformerBlock(256, 8),
          'GELU': TransformerBlock(256, 8, act='gelu'),
          '2017': TransformerBlock(256, 8, norm='layer', act='gelu',
                                   pre_norm=False, bias=True)}
for name, blk in blocks.items():
    attn, ffn, total = (d2l.num_params(m)
                        for m in (blk.attention, blk.ffn, blk))
    print(f'{name:>7}: attention {attn:,}, FFN {ffn:,}, total {total:,} '
          f'= {total / 256 ** 2:.2f} d^2')
```

```{.python .input #transformer-block-shapes-and-parameters-1}
%%tab jax
rngs = nnx.Rngs(d2l.get_key())
blocks = {'default': TransformerBlock(256, 8, rngs=rngs),
          'GELU': TransformerBlock(256, 8, act='gelu', rngs=rngs),
          '2017': TransformerBlock(256, 8, norm='layer', act='gelu',
                                   pre_norm=False, bias=True, rngs=rngs)}
for name, blk in blocks.items():
    attn, ffn, total = (d2l.num_params(m)
                        for m in (blk.attention, blk.ffn, blk))
    print(f'{name:>7}: attention {attn:,}, FFN {ffn:,}, total {total:,} '
          f'= {total / 256 ** 2:.2f} d^2')
```

## 小结

**Transformer 模块**把**词元混合**（跨序列位置的多头注意力）与**通道混合**（跨 $d$ 个特征的逐位置前馈网络）分开，并把两者的更新都加到一条共享的残差流上。**Pre-norm**（:eqref:`eq_preln-block`）只归一化每个子层的输入，让残差流保留一条不间断的恒等路径；而 **post-norm**（:eqref:`eq_postln-block`）归一化流本身——在 Xavier 尺度下，深层 post-norm 堆栈以指数速度丢失词元间差异（:eqref:`eq_collapse-rate`），并使上部模块的查询与键梯度匮乏；而按 $1/\sqrt{2L}$ 缩放每个模块的残差输出投影（`W_o` 与 `W_2`）可让 pre-norm 的流方差在任意深度 $L$ 保持 $O(1)$。现代模块把 **RMSNorm**（:eqref:`eq_rmsnorm`，它去掉了 LayerNorm 的均值减法与加性偏置）与逐头 **QK-Norm** 配对，后者借助 Cauchy--Schwarz 在投影权重增长的情况下约束注意力 logits。最后，**SwiGLU**（:eqref:`eq_swiglu`）以宽度 $d_{\textrm{ff}} = \operatorname{round}(\frac{8}{3}d)$ 的三矩阵门控乘积取代双矩阵的 $4d$ 前馈网络，匹配标准 FFN 的 $8d^2$ 参数与 FLOP 预算。

## 练习

1. **RMSNorm 的尺度不变性及其 Jacobian。** 令 $\mathbf{y} = \textrm{RMSNorm}(\mathbf{x})$ 按 :eqref:`eq_rmsnorm` 作用，$\epsilon = 0$ 且 $\boldsymbol{\gamma} = \mathbf{1}$。
   1. 证明对每个标量 $c > 0$ 有 $\textrm{RMSNorm}(c\mathbf{x}) = \textrm{RMSNorm}(\mathbf{x})$。
   2. 对 $\mathbf{y} = \sqrt{d}\, \mathbf{x} / \|\mathbf{x}\|_2$ 求导，证明 Jacobian 为 $J(\mathbf{x}) = \frac{\sqrt{d}}{\|\mathbf{x}\|_2}\bigl(\mathbf{I} - \frac{\mathbf{x}\mathbf{x}^\top}{\|\mathbf{x}\|_2^2}\bigr)$，并验证 $J(\mathbf{x})\mathbf{x} = \mathbf{0}$。为何任何平行于 $\mathbf{x}$ 的径向扰动必落在 $J(\mathbf{x})$ 的零空间中？

2. **展开的残差流与梯度恒等路径。** 把一个 $L$ 模块 pre-norm 堆栈的 $2L$ 个子层编号为 $f_1, f_2, \dots, f_{2L}$，其中奇数下标为注意力子层、偶数下标为 FFN 子层。
   1. 展开 :eqref:`eq_preln-block`，把 $\mathbf{X}^{(L)}$ 显式表示为 $\mathbf{X}^{(0)} + \sum_{m=1}^{2L} f_m(\textrm{Norm}(\mathbf{X}^{(m-1)/2}))$。
   2. 应用链式法则，把 $\partial \mathbf{X}^{(L)} / \partial \mathbf{X}^{(0)}$ 写成 $2L$ 个 Jacobian 的乘积，展开前导项，并把由此得到的恒等项 $\mathbf{I}$ 与 post-norm 的乘积（每个因子都被 $J_{\textrm{Norm}}$ 左乘）作对照。

3. **`TransformerBlock` 内部的 QK-Norm。** 编写一个 `attn_factory`，它包装 `d2l.MultiHeadAttention`，并在计算注意力分数之前对每个头的查询与键施加宽度为 `d // h` 的 RMSNorm。在 16 模块堆栈上验证：把投影权重乘以 $4\times$（或 $16\times$）后，注意力熵仍保持远离零。

4. **跨深度的流方差预算。** 在 pre-norm 排布中，每个子层都向残差流添加一个更新。修改 `signal_stats`，使 `W_o` 与 `W_2` 以标准差 $0.02/\sqrt{2L}$ 抽取，其余矩阵以标准差 $0.02$ 抽取，并在 $L \in \{8, 16, 32, 64\}$ 下与所有矩阵均取标准差 $0.02$ 的情形对比。验证：不作缩放时最终流 RMS 随 $L$ 增长，而在 $1/\sqrt{2L}$ 规则下则保持接近常数。
   :exlabel:`ex_transformer-block-stream-variance`

5. **词元坍缩的速率。** 预测 :eqref:`eq_collapse-rate` 中没有 FFN 的因子，其依据是只有注意力子层跨词元混合，而 FFN 逐位置作用。
   1. 修改 `MiniBlock`，跳过注意力子层（$\mathbf{H} = \textrm{Norm}(\mathbf{X})$），只运行 post-norm 的 FFN，并重新运行 `signal_stats(pre_norm=False)`（删除其梯度行，因为不再使用任何注意力权重）。32 个模块之后还剩多少词元离散度？
   2. 现在跳过 FFN、保留注意力子层。在 $k = 8, 16, 32$ 处，实测离散度与 :eqref:`eq_collapse-rate` 有多接近？
   3. 仅含 FFN 的堆栈确实会收缩一点。GELU 的哪个性质让一个逐位置网络能够添加一个所有词元共享的小向量？
   :exlabel:`ex_transformer-block-ffn-width-rounding`

[Discussions](https://d2l.discourse.group/t/36774)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §11.1]{.kicker}

Transformer 模块：Pre-norm、SwiGLU 与信号传播<br>**残差流 · pre-norm 与 post-norm · 词元坍缩 · RMSNorm 与 QK-Norm · SwiGLU · 12d² 计数**
:::
:::

::: {.slide title="为何仅堆叠注意力会在深度上失效"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **没有逐词元非线性：** 若注意力层之间没有逐位置 FFN，线性投影会在每个词元的通道上坍缩成单一的低秩映射。
- **词元坍缩与梯度匮乏：** 用 Xavier 初始化堆叠 $L = 32$ 个 post-norm 模块，词元离散度坍缩到 $\sim 10^{-4}$，第 32 个模块的查询梯度 $\|\partial \mathcal{L} / \partial \mathbf{W}_q^{(32)}\|_F$ 降至 $\sim 10^{-9}$。
:::

::: {.col .fig .big}
@fig:ch11-tf-blk-failure-modes
:::
:::
:::

::: {.slide title="残差流上的词元混合与通道混合"}
[模块解剖]{.kicker}

::: {.cols .vc}
::: {.col}
- **共享残差流 $\mathbf{X} \in \mathbb{R}^{B \times n \times d}$：** 各子层不覆盖表示，而是从流中读取、在 $\mathbb{R}^{B \times n \times d}$ 中计算一个更新，再把它加回。
- **多头注意力（词元混合）：** 序列位置 $1, \dots, n$ 相互交流的*唯一*算子（$4d^2$ 个参数）。
- **逐位置 FFN（通道混合）：** 对每个词元向量 $\mathbf{x}_i \in \mathbb{R}^d$ 独立地施加同一个 MLP，变换注意力收集到的上下文（$8d^2$ 个参数，或模块的三分之二）。
:::

::: {.col .fig}
@fig:mdl-transformers-block-anatomy
:::
:::
:::

::: {.slide title="归一化位置：Post-norm 与 Pre-norm"}
[归一化位置]{.kicker}

::: {.cols .vc}
::: {.col}
- **Post-norm（2017 / BERT）：** 把归一化放在主残差流本身上：
  $$\mathbf{H} = \mathrm{Norm}_1(\mathbf{X} + \mathrm{Attn}(\mathbf{X})), \quad \mathbf{Y} = \mathrm{Norm}_2(\mathbf{H} + \mathrm{FFN}(\mathbf{H}))$$
- **Pre-norm（GPT-2 / Llama / Qwen）：** 把归一化移到每个子层的输入分支上，使主流不间断：
  $$\mathbf{H} = \mathbf{X} + \mathrm{Attn}(\mathrm{Norm}_1(\mathbf{X})), \quad \mathbf{Y} = \mathbf{H} + \mathrm{FFN}(\mathrm{Norm}_2(\mathbf{H}))$$
:::

::: {.col .fig}
@fig:ch11-tf-blk-post-vs-pre-eq
:::
:::
:::

::: {.slide title="Post-norm 与 Pre-norm 只差两行代码"}
[实现]{.kicker}

我们的诊断模块 `MiniBlock` 对两种排布使用相同的权重，只切换 `norm1` 与 `norm2` 是包裹残差和，还是包裹分支输入：

```{.python #transformer-block-exercises-1}
def forward(self, X):
    if self.pre_norm:                      # Pre-norm: normalize each branch input
        Y = self.norm1(X)
        X = X + self.attention(Y, Y, Y)
        return X + self.ffn(self.norm2(X))
    X = self.norm1(X + self.attention(X, X, X))  # Post-norm: normalize the stream
    return self.norm2(X + self.ffn(X))
```

::: {.d2l-note}
由于未训练的 $L$ 模块堆栈是一个确定的随机函数，我们可以在初始化（$t = 0$）时测量两种排布如何传播信号方差、词元间多样性与梯度。
:::
:::

::: {.slide title="post-norm 为何在深度上把词元挤到一起"}
[词元坍缩机制]{.kicker}

::: {.cols .vc}
::: {.col}
- 把每个词元向量 $\mathbf{x}_i = \boldsymbol{\mu} + \boldsymbol{\delta}_i$ 分解为序列均值 $\boldsymbol{\mu} = \frac{1}{n}\sum_j \mathbf{x}_j$ 与词元专属偏差 $\boldsymbol{\delta}_i$。
- **随机注意力强化 $\boldsymbol{\mu}$：** 均匀的初始权重把 $\mathbf{W}_o\mathbf{W}_v\boldsymbol{\mu}$ 加到每个词元上，而偏差 $\boldsymbol{\delta}_i$ 相互抵消。
- **Post-norm 向下重缩放：** 用同一因子除每个词元恢复了流的长度，却在每个层上相对 $\boldsymbol{\mu}$ 缩小了 $\boldsymbol{\delta}_i$（`LayerNorm` 中心化的是*通道*，而非词元）。
:::

::: {.col .fig .big}
@fig:ch11-tf-blk-token-collapse
:::
:::
:::

::: {.slide title="预测词元坍缩的指数速率"}
[数学推导]{.kicker}

::: {.cols .vc}
::: {.col}
- 令 $\rho = n\|\boldsymbol{\mu}\|^2 / \sum_{i=1}^n \|\boldsymbol{\delta}_i\|^2$ 为公共词元能量与专属词元能量之比，则相对词元离散度为 $s = (1 + \rho)^{-1/2}$。
- 对每个投影的方差增益 $g^2 = d\sigma^2$，每个 post-norm 模块把 $\rho$ 放大为 $(1 + g^4)\rho$：
  $$s_k \approx \left(1 + \frac{(1 + g^4)^k}{63}\right)^{-1/2}$$
:::

::: {.col .fig}
@fig:ch11-tf-blk-collapse-law
:::
:::
:::

::: {.slide title="实测词元离散度符合解析律"}
[实证验证]{.kicker}

::: {.cols .vc}
::: {.col}
- **Post-norm + Xavier（`C0`）：** 词元离散度随深度指数衰减，到第 32 个模块降至 $\sim 10^{-4}$（略低于仅注意力的虚线，因为 `GELU` 的正均值在 FFN 中也添加了一个小的共享向量）。
- **Post-norm + $\mathcal{N}(0, 0.02^2)$（`C2`）：** 小权重使 $g^4 \approx 0.01$，在宽度 $d = 256$ 下把词元离散度保持在 $0.97$ 直至第 32 层。
- **Pre-norm + Xavier（`C1`）：** 即使使用大的 Xavier 权重（$g = 1$），pre-norm 仍保留可观的词元多样性（$s_{32} \approx 0.37$），而无指数坍缩。
:::

::: {.col .fig}
@!transformer-block-signal-propagation-at-initialization-3
:::
:::
:::

::: {.slide title="陷阱：固定的权重尺度 0.02 随模型宽度增长"}
[宽度缩放陷阱]{.kicker}

::: {.cols .vc}
::: {.col}
- 对 $\mathbf{W} \in \mathbb{R}^{d \times d}$、固定的元素方差 $\sigma^2 = 0.02^2$，每个投影的方差增益随宽度 $d$ 线性增长：
  $$g^2 = d \sigma^2 = 0.0004\,d$$
- 固定的 $\sigma = 0.02$ 只对 $d \ll 2{,}500$ 是小的；在前沿宽度（$d = 4{,}096$）处，$g^2 = 1.64 > 1$，post-norm 堆栈比 Xavier 坍缩得更快。
:::

::: {.col .fig}
@fig:ch11-tf-blk-width-pitfall
:::
:::
:::

::: {.slide title="词元坍缩让查询与键的梯度匮乏"}
[反向信号传播]{.kicker}

::: {.cols .vc}
::: {.col}
- **顶部的 $\mathbf{W}_q, \mathbf{W}_k$ 梯度消失：** 当第 32 个模块处进入的词元 $\mathbf{x}_1, \dots, \mathbf{x}_n$ 几乎相同时，扰动 $\mathbf{W}_q$ 或 $\mathbf{W}_k$ 会让所有注意力分数等量偏移，softmax 的加权平均保持不变（$\|\nabla_{\mathbf{W}_q^{(32)}} \mathcal{L}\|_F \sim 10^{-9}$）。
- **不是反向衰减：** post-norm 的 $\mathbf{W}_q$ 梯度在第 1 个模块处最大（$\sim 10^{-2}$），并随词元离散度的平方收缩；第 32 个模块处 $\mathbf{W}_v$ 与 $\mathbf{W}_o$ 的梯度与 pre-norm 量级相同。**Pre-norm**（`C1`）在 32 个模块上损失约 30 倍，而非超过六个数量级。
:::

::: {.col .fig}
@!transformer-block-signal-propagation-at-initialization-2
:::
:::
:::

::: {.slide title="Pre-norm 展开流与 1/√(2L) 残差缩放"}
[Pre-norm 方差控制]{.kicker}

::: {.cols .vc}
::: {.col}
- 展开 $L$ 个 pre-norm 模块，显露出一条不间断的恒等高速路：
  $$\mathbf{X}^{(L)} = \mathbf{X}^{(0)} + \sum_{\ell=1}^{L} \bigl(\mathrm{Attn}_\ell(\mathrm{Norm}(\mathbf{X}^{(\ell-1)})) + \mathrm{FFN}_\ell(\mathrm{Norm}(\mathbf{H}^{(\ell)}))\bigr)$$
- **GPT-2 的 $1/\sqrt{2L}$ 缩放规则：** 把每个模块两个残差写矩阵（`W_o` 与 `W_2`）的初始标准差缩放 $1/\sqrt{2L}$，使累积流方差 $\sum_{m=1}^{2L} \frac{\sigma^2}{2L} = \sigma^2 = O(1)$ 在任意深度 $L$ 成立。
:::

::: {.col .fig}
@fig:ch11-tf-blk-unrolled-highway
:::
:::
:::

::: {.slide title="RMSNorm：去掉均值中心换取速度"}
[归一化形式]{.kicker}

Zhang & Sennrich（2019）表明，`LayerNorm` 的稳定性来自约束均方根幅度，而非对通道均值 $\mu = \frac{1}{d}\sum_j x_j$ 做中心化：

$$\mathrm{RMSNorm}(\mathbf{x}) = \frac{\mathbf{x}}{\mathrm{RMS}(\mathbf{x})} \odot \boldsymbol{\gamma}, \qquad \mathrm{RMS}(\mathbf{x}) = \sqrt{\frac{1}{d}\sum_{j=1}^{d} x_j^2 + \epsilon}$$

@!transformer-block-rmsnorm

::: {.d2l-note}
**尺度不变性 vs. 平移不变性：** 两种范数对正的重新缩放（$\mathbf{x} \mapsto 3\mathbf{x}$）都不变，而添加一个常数平移（$\mathbf{x} \mapsto \mathbf{x} + 10$）会改变 `RMSNorm`、却让 `LayerNorm` 保持不变。去掉 $\mu$ 与 $\boldsymbol{\beta}$ 使每个词元在 HBM 上少一次归约遍。
:::
:::

::: {.slide title="查询--键归一化（QK-Norm）约束 logits"}
[注意力稳定性]{.kicker}

::: {.cols .vc}
::: {.col}
- **logit 的二次膨胀：** 若 $\mathbf{W}_q$ 与 $\mathbf{W}_k$ 的谱范数在训练中增长 $\lambda$ 倍，则注意力 logits $\mathbf{q}_i^\top \mathbf{k}_j / \sqrt{d_h}$ 按 **$\lambda^2$** 增长，使 softmax 饱和。
- **逐头 `QK-Norm`：** 对查询与键施加宽度为 $d_h$ 的 `RMSNorm`，强制 $\|\hat{\mathbf{q}}_i\|_2 = \|\hat{\mathbf{k}}_j\|_2 = \sqrt{d_h}$，从而施加一个 Cauchy--Schwarz 硬界：
  $$\frac{|\hat{\mathbf{q}}_i^\top \hat{\mathbf{k}}_j|}{\sqrt{d_h}} \le \sqrt{d_h}$$
:::

::: {.col .fig}
@fig:ch11-tf-blk-qknorm-bound
:::
:::
:::

::: {.slide title="QK-Norm 下 logit 与熵的经验不变性"}
[QK-Norm 验证]{.kicker}

在 $n = 64$ 个随机词元（$d_h = 64$，均匀熵 $\ln 64 \approx 4.16$ nats）上把 $\mathbf{W}_q$ 与 $\mathbf{W}_k$ 缩放 $\lambda \in \{1, 4, 16\}$，演示了 softmax 坍缩与 `QK-Norm` 的恢复：

@-transformer-block-normalizing-queries-and-keys
:::

::: {.slide title="QK-Norm 让 logit 离散度与熵保持不变"}
[QK-Norm 验证]{.kicker}

@!transformer-block-normalizing-queries-and-keys

::: {.d2l-note}
没有 `QK-Norm` 时，$16\times$ 的权重增长把 logit 标准差放大 $16^2 = 256\times$，并把注意力熵坍缩到 $\approx 0.01\text{--}0.03$ nats（one-hot）；有 `QK-Norm` 时，logit 离散度（$\approx 1.0$）与熵（$\approx 3.7$）完全不变。
:::
:::

::: {.slide title="把前馈网络视作键--值记忆"}
[通道混合]{.kicker}

::: {.cols .vc}
::: {.col}
- 把两层 FFN 写成 $\mathbf{W}_1$ 的列 $\mathbf{w}_{1,j} \in \mathbb{R}^d$ 与 $\mathbf{W}_2$ 的行 $\mathbf{w}_{2,j} \in \mathbb{R}^d$，便揭示出一个内容寻址的记忆库（Geva et al., 2021）：
  $$\mathrm{FFN}_{\mathrm{GELU}}(\mathbf{x}) = \sum_{j=1}^{4d} \mathrm{GELU}(\mathbf{x}^\top \mathbf{w}_{1,j})\, \mathbf{w}_{2,j}$$
- **主导参数份额：** 两个 $d \times 4d$ 矩阵持有 $8d^2$ 个参数（GPT-2 Small 中每个模块 $3{,}072$ 个检测器槽位）。
:::

::: {.col .fig}
@fig:ch11-tf-blk-ffn-kv-memory
:::
:::
:::

::: {.slide title="从 GELU MLP 到门控 SwiGLU 网络"}
[门控前馈网络]{.kicker}

::: {.cols .vc}
::: {.col}
- 现代 Transformer 以一个无偏置的门控 **`SwiGLU`** 网络（Shazeer, 2020）取代双矩阵的 `GELU` MLP：
  $$\mathrm{FFN}_{\mathrm{SwiGLU}}(\mathbf{x}) = \bigl(\mathrm{SiLU}(\mathbf{x}\mathbf{W}_g) \odot (\mathbf{x}\mathbf{W}_1)\bigr)\mathbf{W}_2$$
- **匹配 $8d^2$ 预算：** 把隐藏宽度从 $4d$ 缩小到 $d_{\text{ff}} = \operatorname{round}(\frac{8}{3}d)$，使三矩阵的参数数保持在 $3 \times d \times \frac{8}{3}d = 8d^2$。
:::

::: {.col .fig}
@fig:ch11-tf-blk-gelu-vs-swiglu
:::
:::
:::

::: {.slide title="一个参数匹配类中的两种 FFN 变体"}
[FeedForward 实现]{.kicker}

我们的 `FeedForward` 模块在完全相同的 $8d^2$ 参数与 FLOP 预算下，在 $4d$ 的 `GELU` MLP 与 $\frac{8}{3}d$ 的 `SwiGLU` 网络之间干净地切换：

```{.python #transformer-block-exercises-2}
width = 4 * num_hiddens if act == 'gelu' else round(8 * num_hiddens / 3)

def forward(self, X):
    if self.act == 'gelu':                        # 2 matrices of width 4d -> 8d^2
        return self.W_2(F.gelu(self.W_1(X), approximate='tanh'))
    return self.W_2(F.silu(self.W_g(X)) * self.W_1(X))  # 3 matrices of width 8d/3 -> 8d^2
```

::: {.d2l-note}
在 $d = 256$ 下，`act='gelu'` 使用 $2 \times 256 \times 1024 = 524{,}288$ 个参数，而 `act='swiglu'` 使用 $3 \times 256 \times 683 = 524{,}544$ 个参数（因 $\frac{8}{3}\cdot 256 = 682.67$ 舍入为 683 而略超 $8d^2$）。
:::
:::

::: {.slide title="一个可配置的 TransformerBlock 与参数计数"}
[统一模块与计数]{.kicker}

`TransformerBlock` 统一了 `norm`（`'rms'` 或 `'layer'`）、`act`（`'swiglu'` 或 `'gelu'`）、`pre_norm`、`bias`，以及可插拔的 `attn_factory` / `ffn_factory` 钩子，并始终保持约 $\approx 12d^2$ 个参数：

@transformer-block-shapes-and-parameters-1

::: {.d2l-note .rule}
**$12d^2$ 经验法则：** 在每个稠密模块中（$H_{\text{kv}} = H$），多头注意力持有 **$4d^2$** 个参数（$\mathbf{W}_q, \mathbf{W}_k, \mathbf{W}_v, \mathbf{W}_o$），FFN 持有 **$8d^2$** 个参数，每层合计 **$12d^2$**（在 GPT-2 的 $d = 768$ 下每个模块 $7.08\text{M}$）。
:::
:::

::: {.slide title="概念检查：设计一个 Transformer 模块"}
[检验你的理解]{.kicker}

推演以下三个设计问题：

1. **不公平的消融陷阱：** 一位研究者在 $d = 768$ 处用一个 `SwiGLU` FFN 取代 $4d$ 的 `GELU` FFN，却忘记把隐藏宽度从 $4d = 3{,}072$ 改为 $\frac{8}{3}d = 2{,}048$。他们每个模块意外多添加了多少参数？
2. **`QK-Norm` 缩放：** 没有 `QK-Norm` 时，把 $\mathbf{W}_q$ 与 $\mathbf{W}_k$ 乘以 $\lambda = 8$ 会使注意力 logit 标准差放大多少倍？有 `QK-Norm` 时倍数是多少？
3. **深度缩放：** 在一个 32 模块的 pre-norm 模型中，GPT-2 把 $\mathbf{W}_o$ 与 $\mathbf{W}_2$ 的初始标准差缩放多少倍？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **每个模块额外 $+4d^2 \approx 2.36\text{M}$ 个参数**（$12d^2 = 7.08\text{M}$ 对 $8d^2 = 4.72\text{M}$，FFN 规模增大 $50\%$），把架构质量与模型容量混为一谈。
2. 没有 `QK-Norm` 时为 **$\lambda^2 = 64\times$**（把 softmax 推向 one-hot）；有 `QK-Norm` 时为 **$1\times$（不变）**。
3. **$1 / \sqrt{2L} = 1 / \sqrt{64} = 1/8 = 0.125$**，使所有 $2L = 64$ 个残差分支的方差和保持 $O(1)$。
:::
:::

::: {.slide title="小结：Transformer 模块的解剖与稳定性"}
[核心要点]{.kicker}

::: {.cols .vc}
::: {.col}
- **词元混合（$4d^2$）+ 通道混合（$8d^2$）：** 多头注意力与 `SwiGLU` FFN（$d_{\text{ff}} = \frac{8}{3}d$）每个模块合计 $12d^2$ 个参数。
- **Pre-norm + $1/\sqrt{2L}$ 输出缩放：** 在深度 $L$ 上保持累积流方差 $O(1)$ 的同时，保住恒等梯度高速路。
- **`RMSNorm` 与 `QK-Norm`：** 快速的尺度归一化与 Cauchy--Schwarz logit 界（$\le \sqrt{d_h}$）。
:::

::: {.col .fig .big}
@fig:ch11-tf-blk-summary
:::
:::
:::
