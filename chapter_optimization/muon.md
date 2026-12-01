# Muon
:label:`sec_muon`

到目前为止考察过的每个优化器（SGD、Momentum 和 AdamW）都把神经网络的参数视为一个无结构的扁平向量。即使是 AdamW，也为权重矩阵 $\mathbf{W}$ 的每个元素 $W_{ij}$ 各自维护两个标量平均 $(m_{t,ij}, v_{t,ij})$：如果 $\mathbf{W}$ 的元素被任意置换，AdamW 会走出完全相同的步子。

然而，Transformer 中超过 $80\%$ 的参数位于把层激活 $\mathbf{x} \in \mathbb{R}^n$ 映射为 $\mathbf{y} = \mathbf{W}\mathbf{x} \in \mathbb{R}^m$ 的二维隐藏投影矩阵 $\mathbf{W} \in \mathbb{R}^{m \times n}$ 中——它们是线性算子。当把一个权重矩阵*视为线性算子*时，最速下降的方向是什么？

正如 :citet:`Bernstein.Newhouse.2024` 所强调的，最速下降是相对于用来约束更新步长的范数来定义的。把步长用欧几里得（$\ell_2$）范数来衡量，得到的就是 SGD 的原始梯度方向；用逐坐标的 $\ell_\infty$ 盒范数来衡量，得到的就是符号下降，即 Adam 的无记忆极限。如果转而约束更新 $\Delta\mathbf{W}$ 能在层输出上引起的最大变化 $\|\Delta\mathbf{W}\mathbf{x}\|_2 / \|\mathbf{x}\|_2$，即**谱范数** $\|\Delta\mathbf{W}\|_2$，那么最速下降的方向会把梯度矩阵的每个非零奇异值替换为 $1$，从而得到**正交化梯度** $\mathbf{U}\mathbf{V}^\top$。

在每一步计算精确的奇异值分解（SVD）对 GPU 来说太慢，但五步的奇矩阵多项式（**Newton–Schulz 迭代**）只用矩阵乘法就能逼近 $\mathbf{U}\mathbf{V}^\top$。把它应用于隐藏二维权重矩阵上的 Nesterov 动量缓冲（同时把嵌入、一维参数和输出头留给 AdamW），就得到了 **Muon**（*Momentum Orthogonalized by Newton–Schulz*，即经 Newton–Schulz 正交化的动量，:citet:`Jordan.Jin.Boza.ea.2024`）。本节中，我们推导欧几里得、$\ell_\infty$ 与谱范数球下的最速下降，分析经过调参的五次 Newton–Schulz 迭代，从零实现混合的 Muon+AdamW 优化器，并在 `TinyLM` 上与 AdamW 做基准测试。

```{.python .input #muon}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #muon}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #muon-1}
%%tab pytorch
import random
```

## 范数与最速下降

### 范数球中的最速下降

给定一阶泰勒展开 $f(\mathbf{x} + \mathbf{d}) \approx f(\mathbf{x}) + \langle \mathbf{g}, \mathbf{d} \rangle$（梯度为 $\mathbf{g} = \nabla f(\mathbf{x})$），在范数 $\|\cdot\|$ 下、半径为 $\eta > 0$ 的最速下降步求解

$$
\mathbf{d}^\star = \operatorname*{argmin}_{\|\mathbf{d}\| \leq \eta} \; \langle \mathbf{g}, \mathbf{d} \rangle.
$$
:eqlabel:`eq_muon-ball`

不同的范数几何给出根本不同的更新方向 :cite:`Bernstein.Newhouse.2024`（见 :numref:`fig_opt_norm_balls` 和 :numref:`tab_muon_norms`）：

1. **欧几里得球（$\|\mathbf{d}\|_2 \le \eta$）：** 由 Cauchy–Schwarz 不等式，最小化方向与负梯度对齐，$\mathbf{d}^\star = -\eta\,\mathbf{g}/\|\mathbf{g}\|_2$，使线性化目标下降 $\eta\|\mathbf{g}\|_2$（即 SGD 的方向）。
2. **坐标盒（$\|\mathbf{d}\|_\infty = \max_i |d_i| \le \eta$）：** 在 $|d_i| \le \eta$ 的约束下最小化 $\sum_i g_i d_i$ 会把每个坐标推向边界，$\mathbf{d}^\star = -\eta\,\operatorname{sign}(\mathbf{g})$，使线性化目标下降对偶的 $\ell_1$ 范数 $\eta\|\mathbf{g}\|_1$。这就是符号下降，即 Adam 的零记忆（$\beta_1 = \beta_2 = 0$）极限（:numref:`sec_adam`）。

### 矩阵与谱范数

对于把 $\mathbf{x} \mapsto \mathbf{W}\mathbf{x}$ 的隐藏权重矩阵 $\mathbf{W} \in \mathbb{R}^{m \times n}$，扰动 $\Delta\mathbf{W}$ 会使输出偏移 $\|\Delta\mathbf{W}\mathbf{x}\|_2 \le \|\Delta\mathbf{W}\|_2 \|\mathbf{x}\|_2$，其中 $\|\Delta\mathbf{W}\|_2 = \sigma_1(\Delta\mathbf{W})$ 是**谱范数**（算子范数，:numref:`subsec_lin-alg-eigenvalues`）。设梯度矩阵 $\mathbf{G} \in \mathbb{R}^{m \times n}$ 的缩减奇异值分解（:numref:`sec_mdl-svd-low-rank`）为

$$
\mathbf{G} = \mathbf{U} \boldsymbol{\Sigma} \mathbf{V}^\top = \sum_{i=1}^r \sigma_i\, \mathbf{u}_i \mathbf{v}_i^\top,
$$

其中 $\mathbf{U} \in \mathbb{R}^{m \times r}$ 和 $\mathbf{V} \in \mathbb{R}^{n \times r}$ 的列正交归一，且 $\sigma_1 \ge \cdots \ge \sigma_r > 0$。注意：当奇异值彼此接近时，Frobenius 范数 $\|\mathbf{G}\|_F = \sqrt{\sum_i \sigma_i^2}$（即展平矩阵的欧几里得范数）最多可比谱范数 $\sigma_1$ 大 $\sqrt{\min(m, n)}$ 倍。

在谱范数约束 $\|\Delta\mathbf{W}\|_2 \le \eta$ 下求解 :eqref:`eq_muon-ball` 得到**正交化梯度**：

$$
\Delta \mathbf{W}^\star = \operatorname*{argmin}_{\|\Delta \mathbf{W}\|_2 \leq \eta} \; \langle \mathbf{G}, \Delta \mathbf{W} \rangle = -\eta\, \mathbf{U} \mathbf{V}^\top,
$$
:eqlabel:`eq_muon-spectral-step`

它把 $\mathbf{G}$ 的每个非零奇异值都设为 $1$。证明是直接的：对任何满足 $\|\mathbf{A}\|_2 \le 1$ 的 $\mathbf{A}$，由迹的循环不变性可得

$$
\langle \mathbf{G}, \mathbf{A} \rangle = \operatorname{tr}(\mathbf{G}^\top \mathbf{A}) = \operatorname{tr}(\boldsymbol{\Sigma}\, \mathbf{U}^\top \mathbf{A} \mathbf{V}) = \sum_{i=1}^r \sigma_i\, (\mathbf{U}^\top \mathbf{A} \mathbf{V})_{ii} \leq \sum_{i=1}^r \sigma_i,
$$

这是因为 $\|(\mathbf{U}^\top \mathbf{A} \mathbf{V})\|_2 \le \|\mathbf{A}\|_2 \le 1$ 蕴含 $|(\mathbf{U}^\top \mathbf{A} \mathbf{V})_{ii}| \le 1$（练习 :exref:`ex_muon-diagonal-entry`）。取 $\mathbf{A} = -\mathbf{U}\mathbf{V}^\top$ 使 $\mathbf{U}^\top\mathbf{A}\mathbf{V} = -\mathbf{I}_r$，达到最小值 $-\eta\sum_i \sigma_i = -\eta\|\mathbf{G}\|_*$（对偶的**核范数**）。

![三种范数球下的最速下降方向：欧几里得 $\ell_2$（梯度方向）、坐标 $\ell_\infty$ 盒（符号下降）和谱范数 $\|\cdot\|_2$（正交化梯度 $\mathbf{U}\mathbf{V}^{\top}$，其中每个激活的奇异值都等于 $1$）。](../img/mdl-opt-norm-balls.svg)
:label:`fig_opt_norm_balls`

Adam 是在*单个矩阵元素*之间均化更新幅度（这仍可能塌缩到秩 $1$ 方向，因为 $\operatorname{sign}\!\begin{bmatrix}3 & 1\\ 1 & 1\end{bmatrix} = \begin{bmatrix}1 & 1\\ 1 & 1\end{bmatrix}$ 的奇异值为 $2$ 和 $0$），而谱最速下降 $-\eta\mathbf{U}\mathbf{V}^\top$ 会以相同的步长 $\eta$ 沿梯度的每个激活奇异方向 $(\mathbf{u}_i, \mathbf{v}_i)$ 前进。:numref:`fig_opt_muon_spectrum` 展示了这会怎样改变谱：由少数方向主导的梯度变成了一个对所有方向同等加权的更新。

![梯度矩阵 $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ 的奇异值相对于最大值 $\sigma_i/\sigma_1$（左），以及其正交化 $\mathbf{U}\mathbf{V}^\top$（右）的奇异值。正交化保留了奇异向量，并把每个非零奇异值设为 $1$，使更新沿每个方向前进 $\eta$。](../img/mdl-opt-muon-spectrum.svg)
:label:`fig_opt_muon_spectrum`

:三种范数几何下的最速下降。
:label:`tab_muon_norms`

| 更新所在的范数球 | 最速方向 | 线性化下降（对偶范数） | 适合的参数组 |
|:--|:--|:--|:--|
| 欧几里得（$\|\mathbf{d}\|_2 \leq \eta$） | $-\eta\, \mathbf{g} / \|\mathbf{g}\|_2$ | $\eta\, \|\mathbf{g}\|_2$ | 无结构向量（SGD） |
| 坐标盒（$\|\mathbf{d}\|_\infty \leq \eta$） | $-\eta\, \mathrm{sign}(\mathbf{g})$ | $\eta\, \|\mathbf{g}\|_1$ | 异质坐标 / 嵌入（AdamW） |
| 谱（$\|\Delta \mathbf{W}\|_2 \leq \eta$） | $-\eta\, \mathbf{U}\mathbf{V}^\top$ | $\eta \|\mathbf{G}\|_* = \eta \sum_i \sigma_i$ | 稠密二维隐藏权重矩阵（Muon） |

### 与矩阵预条件子（Shampoo）的联系及参数划分

正交化梯度 $\mathbf{U}\mathbf{V}^\top$ 也可以作为 Kronecker 因子矩阵预条件在无记忆极限下的产物。**Shampoo** :cite:`Gupta.Koren.Singer.2018` 累积左右 Gram 矩阵 $\mathbf{L}_t = \sum_{s \le t} \mathbf{G}_s \mathbf{G}_s^\top$ 和 $\mathbf{R}_t = \sum_{s \le t} \mathbf{G}_s^\top \mathbf{G}_s$，并用 $\mathbf{L}_t^{-1/4}\mathbf{G}_t\mathbf{R}_t^{-1/4}$ 对梯度做预条件。在单个梯度 $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ 上、不做任何历史累积地求值时，奇异值会完全相消：

$$
(\mathbf{G}\mathbf{G}^\top)^{-1/4}\, \mathbf{G}\, (\mathbf{G}^\top\mathbf{G})^{-1/4} = \mathbf{U}\boldsymbol{\Sigma}^{-1/2}\mathbf{U}^\top \cdot \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top \cdot \mathbf{V}\boldsymbol{\Sigma}^{-1/2}\mathbf{V}^\top = \mathbf{U}\mathbf{V}^\top.
$$
:eqlabel:`eq_muon-shampoo`

Muon 不是存储并求逆 $\mathbf{L}_t$ 和 $\mathbf{R}_t$，而是把正交化应用于标准的一阶矩动量缓冲，从而只用每个矩阵一个动量缓冲就捕获了完整的矩阵预条件（:numref:`subsec_mdl-preconditioning-ladder`）。

由于谱范数几何专门适用于激活空间之间的稠密线性映射，Muon **只用于隐藏的二维权重矩阵**（注意力 `qkv`/`proj` 和 MLP 权重）。嵌入表（执行 one-hot 行查找）、一维偏置和 LayerNorm 缩放，以及最后的词表读取头，都用 AdamW 来优化 :cite:`Jordan.Jin.Boza.ea.2024`。

## 用 Newton–Schulz 做正交化
:label:`subsec_muon-newton-schulz`

在训练中通过显式 SVD 计算 $\mathbf{U}\mathbf{V}^\top$ 慢得不可接受。相反，注意任何**奇矩阵多项式**都会独立作用于 $\mathbf{X} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ 的奇异值，同时保持其奇异向量不变：

$$
p(\mathbf{X}) = a\mathbf{X} + b\,(\mathbf{X}\mathbf{X}^\top)\mathbf{X} + c\,(\mathbf{X}\mathbf{X}^\top)^2\mathbf{X} = \mathbf{U}\, p(\boldsymbol{\Sigma})\, \mathbf{V}^\top,
$$
:eqlabel:`eq_muon-odd-poly`

这是因为 $\mathbf{X}\mathbf{X}^\top = \mathbf{U}\boldsymbol{\Sigma}^2\mathbf{U}^\top$。先做归一化 $\mathbf{X} \leftarrow \mathbf{X} / \|\mathbf{X}\|_F$ 可保证所有奇异值落在 $[0, 1]$ 内。于是，迭代一个把 $(0, 1]$ 推向 $1$ 的奇标量多项式 $p(x)$（**Newton–Schulz 迭代**，:numref:`subsec_mdl-orthogonalized-updates`），就只用快速的矩阵乘法完成了 $\mathbf{X}$ 的正交化。

:citet:`Jordan.Jin.Boza.ea.2024` 没有使用经典的三次多项式 $p(x) = \frac{3}{2}x - \frac{1}{2}x^3$（其在 $0$ 处的斜率 $p'(0) = 1.5$ 太小，在 $5$ 步内抬升小奇异值的速度太慢），而是使用了一个初始斜率陡峭（$p'(0) = 3.4445$）的调参五次多项式：

$$
p(x) = 3.4445\,x - 4.7750\,x^3 + 2.0315\,x^5.
$$
:eqlabel:`eq_muon-quintic`

如 :numref:`fig_opt_ns_maps` 所示，:eqref:`eq_muon-quintic` 的五次复合会把 $[0.01, 1]$ 内的每个奇异值抬进狭窄的带 $[0.68, 1.13]$（把每个大于 $0.0015$ 的奇异值都抬到至少 $0.68$），用精确渐近收敛到 $1$ 换取小奇异方向在 $5$ 步内的快速抬升。

![Newton–Schulz 多项式对奇异值的作用。左：经典三次多项式与调参五次多项式 :eqref:`eq_muon-quintic` 的单次应用。右：对 $[10^{-3}, 1]$ 的五次复合迭代（以及多多项式 Polar Express 变体 :cite:`Amsel.Persson.Musco.ea.2026`）。](../img/mdl-opt-ns-maps.svg)
:label:`fig_opt_ns_maps`

```{.python .input #muon-orthogonalization-by-newton-schulz-1}
%%tab pytorch
def newton_schulz(M, num_iters=5, a=3.4445, b=-4.7750, c=2.0315, eps=1e-7):
    """Approximate the orthogonalization U V^T of M by num_iters steps of
    the odd polynomial a x + b x^3 + c x^5 (Jordan et al.'s tuned quintic)."""
    tall = M.shape[0] > M.shape[1]
    X = M.T if tall else M  # Keep the Gram factor X @ X.T small
    X = X / (X.norm() + eps)
    for _ in range(num_iters):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return X.T if tall else X
```

```{.python .input #muon-orthogonalization-by-newton-schulz-1}
%%tab jax
def newton_schulz(M, num_iters=5, a=3.4445, b=-4.7750, c=2.0315, eps=1e-7):
    """Approximate the orthogonalization U V^T of M by num_iters steps of
    the odd polynomial a x + b x^3 + c x^5 (Jordan et al.'s tuned quintic)."""
    tall = M.shape[0] > M.shape[1]
    X = M.T if tall else M  # Keep the Gram factor X @ X.T small
    X = X / (jnp.linalg.norm(X) + eps)
    for _ in range(num_iters):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return X.T if tall else X
```

对于 $m \times n$ 矩阵（$m \le n$）和词元批量大小 $B$，五次 Newton–Schulz 迭代的开销为 $5(4m^2n + 2m^3)$ FLOPs，而前向与反向传播为 $6mnB$ FLOPs——即约 $\sim 5m/B$ 的开销（在生产规模批量 $B \sim 5 \times 10^5$ 时小于 $1\%$，在 `TinyLM` 上 $B = 4{,}096$ 时约 $12\%$）。对一个 $96 \times 64$ 的高斯矩阵应用 `newton_schulz`，可以看清迭代如何压平奇异值谱：在 $k = 3$ 步后落入 $[0.68, 1.20]$，在 $k = 5$ 步后落入 $[0.68, 1.13]$：

```{.python .input #muon-orthogonalization-by-newton-schulz-2}
%%tab pytorch
G = torch.randn(96, 64)
sigmas = [torch.linalg.svdvals(newton_schulz(G, num_iters=k))
          for k in (0, 1, 3, 5)]
d2l.plot(torch.arange(1, 65), sigmas, 'index', 'singular value',
         legend=[f'k = {k}' for k in (0, 1, 3, 5)], yscale='log')
for k, sigma in zip((3, 5), sigmas[2:]):
    print(f'after {k} iterations: [{sigma.min():.2f}, {sigma.max():.2f}]')
```

```{.python .input #muon-orthogonalization-by-newton-schulz-2}
%%tab jax
G = jax.random.normal(d2l.get_key(), (96, 64))
sigmas = [jnp.linalg.svd(newton_schulz(G, num_iters=k), compute_uv=False)
          for k in (0, 1, 3, 5)]
d2l.plot(jnp.arange(1, 65), sigmas, 'index', 'singular value',
         legend=[f'k = {k}' for k in (0, 1, 3, 5)], yscale='log')
for k, sigma in zip((3, 5), sigmas[2:]):
    print(f'after {k} iterations: [{sigma.min():.2f}, {sigma.max():.2f}]')
```

在真实网络梯度上，有两个细节对 Muon 有利：第一，Muon 正交化的是 Nesterov 动量缓冲 $\mathbf{G}_t + \beta\mathbf{M}_t$（在 $\beta = 0.95$ 时约对 $\sim 1/(1-\beta) = 20$ 步取平均），而不是含噪的单批量梯度；第二，任何低于 Frobenius 范数 $0.15\%$ 的奇异值（此时 $3.4445^5 \approx 485$ 不足以把它抬到 $0.68$）会被线性放大，而不会被一路推到 $1$，从而自然地抑制了尾部谱中的纯噪声方向。

## 从零实现 Muon

### 更新与 RMS 对齐

对于梯度为 $\mathbf{G}_t$ 的 $m \times n$ 隐藏权重矩阵 $\mathbf{W}$，Muon 更新动量缓冲 $\mathbf{M}_t$（$\beta = 0.95$），并对 Nesterov 前视梯度 $\mathbf{G}_t + \beta\mathbf{M}_t$ 施加五次 Newton–Schulz 迭代 $\mathrm{NS}_5$，再结合解耦权重衰减 :cite:`Liu.Su.Yao.ea.2025`：

$$
\begin{aligned}
\mathbf{M}_t &= \beta\, \mathbf{M}_{t-1} + \mathbf{G}_t, \\
\mathbf{W}_{t+1} &= (1 - \eta\lambda)\, \mathbf{W}_t - \eta \cdot 0.2 \sqrt{\max(m, n)}\; \mathrm{NS}_5(\mathbf{G}_t + \beta\, \mathbf{M}_t).
\end{aligned}
$$
:eqlabel:`eq_muon-update`

为什么要乘以 $0.2\sqrt{\max(m, n)}$？一个正交的 $m \times n$ 矩阵 $\mathbf{U}\mathbf{V}^\top$ 有 $\min(m, n)$ 个单位奇异值、Frobenius 范数 $\sqrt{\min(m, n)}$、逐元素 RMS $\sqrt{\min(m, n)/(mn)} = 1/\sqrt{\max(m, n)}$。乘以 $0.2\sqrt{\max(m, n)}$ 使更新的逐元素 RMS 无论矩阵维度如何都为 $0.2\,\eta$——与 :numref:`sec_adam` 中测得的 AdamW 经验逐元素 RMS 步长 $\sim 0.2\,\eta$ 匹配，使两个优化器可以共享相同的学习率 $\eta$ 和权重衰减 $\lambda$ :cite:`Liu.Su.Yao.ea.2025`。

```{.python .input #muon-the-update}
%%tab pytorch
class Muon(torch.optim.Optimizer):
    """Steepest descent under the spectral norm: orthogonalized momentum."""
    def __init__(self, params, lr, momentum=0.95, weight_decay=0.0):
        super().__init__(params, dict(lr=lr, momentum=momentum,
                                      weight_decay=weight_decay))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:  # A parameter that received no gradient
                    continue
                state = self.state[p]
                if not state:  # First step: allocate the momentum buffer
                    state['buf'] = torch.zeros_like(p)
                buf = state['buf'].mul_(group['momentum']).add_(p.grad)
                G = p.grad + group['momentum'] * buf  # Nesterov momentum
                M = G.reshape(len(G), -1)             # Flattens conv kernels
                O = newton_schulz(M).reshape(p.shape)
                rms_scale = 0.2 * math.sqrt(max(M.shape))  # AdamW's RMS
                p.mul_(1 - group['lr'] * group['weight_decay'])  # Decoupled
                p.add_(O, alpha=-group['lr'] * rms_scale)
```

```{.python .input #muon-the-update}
%%tab jax
def scale_by_muon(momentum=0.95):
    """Orthogonalized Nesterov momentum, scaled to AdamW's update RMS."""
    def init(params):
        return jax.tree.map(jnp.zeros_like, params)
    def update(grads, bufs, params=None):
        bufs = jax.tree.map(lambda b, g: momentum * b + g, bufs, grads)
        def direction(g, b):
            G = g + momentum * b            # Nesterov momentum
            M = G.reshape(-1, G.shape[-1])  # Flattens conv kernels
            O = newton_schulz(M).reshape(G.shape)
            return 0.2 * math.sqrt(max(M.shape)) * O  # AdamW's RMS
        return jax.tree.map(direction, grads, bufs), bufs
    return optax.GradientTransformation(init, update)

def scratch_muon(learning_rate, momentum=0.95, weight_decay=0.0):
    return optax.chain(scale_by_muon(momentum),
                       optax.add_decayed_weights(weight_decay),  # Decoupled
                       optax.scale_by_learning_rate(learning_rate))
```

我们自己写 Muon 是为了看清它的每一步，但框架也自带了一个实现。它的设置与 :eqref:`eq_muon-update` 中的因子 $0.2\sqrt{\max(m, n)}$ 是什么关系？为查明这一点，我们在一个 $96 \times 64$ 的高斯梯度上从全零权重出发走一步，一次用我们的实现、一次用库里的实现，然后比较两次更新：

```{.python .input #muon-the-update-and-rms-alignment-1}
%%tab pytorch
grad, steps = torch.randn(96, 64), []
for make in (lambda p: Muon([p], lr=0.01),
             lambda p: torch.optim.Muon([p], lr=0.01,
                                        adjust_lr_fn='match_rms_adamw')):
    p = nn.Parameter(torch.zeros(96, 64))
    p.grad = grad.clone()
    make(p).step()
    steps.append(p.detach())  # The update, since p started at zero
for name, step in zip(('ours', 'torch.optim.Muon'), steps):
    rms = step.pow(2).mean().sqrt()
    print(f'{name:16s} update RMS / lr = {rms / 0.01:.3f}')
gap = (steps[0] - steps[1]).norm() / steps[0].norm()
print(f'relative difference: {gap:.1e}')
```

```{.python .input #muon-the-update-and-rms-alignment-1}
%%tab jax
params = {'w': jnp.zeros((96, 64))}
grads = {'w': jax.random.normal(d2l.get_key(), (96, 64))}
steps = []
for tx in (scratch_muon(0.01),
           optax.contrib.muon(0.01, consistent_rms=0.2)):
    updates, _ = tx.update(grads, tx.init(params), params)
    steps.append(updates['w'])
for name, step in zip(('ours', 'optax.contrib.muon'), steps):
    print(f'{name:18s} update RMS / lr = '
          f'{jnp.sqrt(jnp.mean(step ** 2)) / 0.01:.3f}')
gap = jnp.linalg.norm(steps[0] - steps[1]) / jnp.linalg.norm(steps[0])
print(f'relative difference: {gap:.1e}')
```

两次更新在约 $1\%$ 的范围内一致，且两者的逐元素 RMS 都约为 $0.18\,\eta$。这略低于名义上的 $0.2\,\eta$，因为五次 Newton–Schulz 迭代使奇异值散布在 $0.68$ 到 $1.13$ 之间，而不是恰好为 $1$。下面的实验继续使用我们自己的实现。

:begin_tab:`pytorch`
`torch.optim.Muon` 只接受二维参数，因此偏置、归一化参数和嵌入仍需要第二个优化器。它的设置 `adjust_lr_fn='match_rms_adamw'` 就是因子 $0.2\sqrt{\max(m, n)}$；默认的 `'original'` 改为乘以 $\sqrt{\max(1, m/n)}$，默认权重衰减为 $0.1$。该库在 bfloat16 下运行 Newton–Schulz，这解释了两次更新之间约 $1\%$ 的差异。
:end_tab:

:begin_tab:`jax`
`optax.contrib.muon` 把该因子的常数取作 `consistent_rms`：取 $0.2$ 就得到 $0.2\sqrt{\max(m, n)}$；不设置时，更新改为乘以 $\sqrt{\max(1, \text{fan-out}/\text{fan-in})}$。它对二维参数应用 Muon、对其余参数应用 Adam，因此整个模型都可以交给它。
:end_tab:

### 参数组与混合优化器
:label:`subsec_muon-parameter-groups`

在 `TinyLM` 上，把 $8$ 个内部块矩阵（跨 $2$ 个块的 `qkv`、`proj`、`mlp1`、`mlp2`）分给 Muon，其余 $22$ 个张量（嵌入、LayerNorm 向量、偏置和输出头）分给 AdamW，就把 $470{,}784$ 个参数中的 $393{,}216$ 个（$84\%$）分给了 Muon。由于 Muon 每个参数只存一个动量缓冲（而 AdamW 存两个矩），混合优化器使优化器状态总内存减少 $42\%$.

```{.python .input #muon-dividing-the-census-1}
%%tab pytorch
data = d2l.WikiText103(batch_size=64, num_steps=64)

def split_lm(model):
    hidden, rest = [], []
    for name, p in model.named_parameters():
        is_hidden = p.ndim == 2 and 'emb' not in name and 'head' not in name
        (hidden if is_hidden else rest).append(p)
    return hidden, rest

hidden, rest = split_lm(d2l.TinyLM(len(data.vocab)))
print(f'Muon:  {len(hidden):>2} tensors, '
      f'{sum(p.numel() for p in hidden):>7} parameters')
print(f'AdamW: {len(rest):>2} tensors, '
      f'{sum(p.numel() for p in rest):>7} parameters')
```

```{.python .input #muon-dividing-the-census-1}
%%tab jax
data = d2l.WikiText103(batch_size=64, num_steps=64)

def muon_labels(params):
    """'muon' for the hidden matrices, 'adamw' for every other parameter."""
    def label(path, p):
        name = jax.tree_util.keystr(path)
        is_hidden = p.ndim == 2 and 'emb' not in name and 'head' not in name
        return 'muon' if is_hidden else 'adamw'
    return jax.tree_util.tree_map_with_path(label, params)

model = d2l.TinyLM(len(data.vocab), rngs=nnx.Rngs(d2l.get_key()))
params = nnx.state(model, nnx.Param)
labels = jax.tree.leaves(muon_labels(params))
for group, name in (('muon', 'Muon'), ('adamw', 'AdamW')):
    sizes = [p.size for p, label in zip(jax.tree.leaves(params), labels)
             if label == group]
    print(f'{name + ":":<6} {len(sizes):>2} tensors, {sum(sizes):>7} '
          'parameters')
```

然后我们通过 `muon_adamw` 把 `Muon`（对隐藏二维矩阵施加解耦权重衰减）和 `AdamW`（对其余参数不施加权重衰减）组合成一个单一的混合优化器：

```{.python .input #muon-dividing-the-census-2}
%%tab pytorch
class MultiOptimizer:
    """Apply independent optimizers to disjoint parameter groups."""
    def __init__(self, *optimizers):
        self.optimizers = optimizers

    def step(self):
        for opt in self.optimizers:
            opt.step()

    def zero_grad(self):
        for opt in self.optimizers:
            opt.zero_grad()

def muon_adamw(hidden, rest, lr, weight_decay):
    """Muon with decoupled weight decay on hidden, AdamW without it on rest."""
    return MultiOptimizer(Muon(hidden, lr, weight_decay=weight_decay),
                          torch.optim.AdamW(rest, lr, weight_decay=0.0))
```

```{.python .input #muon-dividing-the-census-2}
%%tab jax
def muon_adamw(lr, weight_decay):
    """Muon with decoupled weight decay on the hidden matrices, AdamW without
    it on the rest."""
    return optax.multi_transform(
        {'muon': scratch_muon(lr, weight_decay=weight_decay),
         'adamw': optax.adamw(lr, weight_decay=0.0)}, muon_labels)
```

### 与 AdamW 的比较
:label:`subsec_muon-comparison`

我们在 $\eta \in \{10^{-3}, 3 \times 10^{-3}, 10^{-2}, 3 \times 10^{-2}, 10^{-1}\}$ 上、隐藏矩阵上取 $\lambda = 0.1$，从相同的初始权重出发训练 $2{,}000$ 步、每 $250$ 步评估一次验证损失，把 Muon+AdamW 混合优化器与标准 AdamW 做基准对比。首先通过 `run_lm` 运行 `adamw` 基线扫描：

```{.python .input #muon-the-race-on-the-language-model-1}
%%tab pytorch
def val_loss(model):
    """Mean cross-entropy per byte over the validation split."""
    return math.log(d2l.lm_perplexity(model, data.val_dataloader()))

def run_lm(make_optimizer, lrs, seed):
    """d2l.lr_sweep of TinyLM, validated every 250 steps."""
    return d2l.lr_sweep(lambda: d2l.TinyLM(len(data.vocab)), make_optimizer,
                        data, lrs, seed, evaluate=val_loss,
                        metric='validation loss', every=250)

lrs, wd = [1e-3, 3e-3, 1e-2, 3e-2, 1e-1], 0.1

def adamw(model, lr):  # Decay on the hidden matrices only, as for Muon
    hidden, rest = split_lm(model)
    return torch.optim.AdamW([{'params': hidden, 'weight_decay': wd},
                              {'params': rest, 'weight_decay': 0.0}], lr=lr)

seed = random.getrandbits(32)  # One draw, shared by every run below
adamw_lm, adamw_val = run_lm(adamw, lrs, seed)
```

```{.python .input #muon-the-race-on-the-language-model-1}
%%tab jax
def val_loss(model):
    """Mean cross-entropy per byte over the validation split."""
    return math.log(d2l.lm_perplexity(model, data.val_dataloader()))

def run_lm(make_tx, lrs, seed):
    """d2l.lr_sweep of TinyLM, validated every 250 steps."""
    return d2l.lr_sweep(lambda rngs: d2l.TinyLM(len(data.vocab), rngs=rngs),
                        make_tx, data, lrs, seed, evaluate=val_loss,
                        metric='validation loss', every=250)

def hidden_only(params):  # Decay on the hidden matrices only, as for Muon
    return jax.tree.map(lambda label: label == 'muon', muon_labels(params))

seed = d2l.get_seed()  # One draw, shared by every run below
lrs, wd = [1e-3, 3e-3, 1e-2, 3e-2, 1e-1], 0.1
adamw_lm, adamw_val = run_lm(
    lambda lr: optax.adamw(lr, weight_decay=wd, mask=hidden_only), lrs, seed)
```

接着我们在完全相同的学习率网格 `lrs` 和相同的初始 `seed` 上扫描 `muon_adamw` 混合优化器：

```{.python .input #muon-the-race-on-the-language-model-2}
%%tab pytorch
muon_lm, muon_val = run_lm(
    lambda model, lr: muon_adamw(*split_lm(model), lr, wd), lrs, seed)
```

```{.python .input #muon-the-race-on-the-language-model-2}
%%tab jax
muon_lm, muon_val = run_lm(lambda lr: muon_adamw(lr, wd), lrs, seed)
```

在各自最佳验证学习率（`best_adamw` 与 `best_muon`）下比较两个优化器，我们绘制平滑后的训练与验证曲线，并列出验证损失降到 $1.6$ nats 以下的步数与可用学习率区间：

```{.python .input #muon-the-race-on-the-language-model-3}
%%tab pytorch, jax
best_adamw = min(adamw_val, key=lambda lr: adamw_val[lr][-1])
best_muon = min(muon_val, key=lambda lr: muon_val[lr][-1])
d2l.plot([list(range(0, 2000, 25))] * 2 + [list(range(250, 2001, 250))] * 2,
         [d2l.smooth(adamw_lm[best_adamw]), d2l.smooth(muon_lm[best_muon]),
          adamw_val[best_adamw], muon_val[best_muon]], 'step', 'loss',
         legend=['AdamW, training', 'Muon + AdamW, training',
                 'AdamW, validation', 'Muon + AdamW, validation'],
         fmts=('C0-', 'C1-', 'C0o--', 'C1o--'), ylim=(1.4, 2.6),
         figsize=(5, 3.5))
print('validation loss  lr     step 500  step 2000  below 1.6  within 0.15')
for name, lr, vals in [('AdamW', best_adamw, adamw_val),
                       ('Muon+AdamW', best_muon, muon_val)]:
    below = d2l.steps_to_reach(vals[lr], 1.6, k=1)  # Checkpoint 1, 2, ...
    near = [r for r in lrs if vals[r][-1] < vals[lr][-1] + 0.15]
    print(f'{name:<16} {lr:<6g} {vals[lr][1]:<9.3f} {vals[lr][-1]:<10.3f} '
          f'{250 * below if below else "never":<10} '
          f'{near[0]:g} to {near[-1]:g}')
```

在 `TinyLM` 上，Muon+AdamW 在第 $500$ 步建立 $>0.1$ nat 的验证领先，比 AdamW 至少早一个检查点（$250$ 步）越过 $1.6$ nat 阈值，并把可用学习率区间扩到 $\eta = 3 \times 10^{-2}$（AdamW 在那里收尾远高于 $2$ nats，因为逐条目归一化下秩 $1$ 的早期梯度谱范数可比正交化更新大 $\sqrt{\min(m, n)}$ 倍）。

在更大规模上，优势更小、文献也更少。配合完整学习率衰减，:citet:`Wen.Hall.Ma.ea.2025` 测得相对重度调优 AdamW 的步数缩减随模型增长而缩小：从 $0.1\text{B}$ 参数的约 $1.4\times$ 降到 $1.2\text{B}$ 的约 $1.1\times$。:citet:`Liu.Su.Yao.ea.2025` 在自己的缩放实验中报告约两倍于 AdamW 的计算效率。万亿参数的 Kimi K2 用 Muon 与注意力 logit 裁剪训练 :cite:`Kimi.Team.2025`，但那个规模没有 AdamW 运行可作对比。优化器状态的节省（近一半）不依赖规模。

## 总结

最速下降是相对于约束更新的范数球定义的：欧几里得 $\ell_2$ 球给出 SGD，坐标 $\ell_\infty$ 盒给出符号下降（由 Adam 平滑），谱范数球 $\|\Delta\mathbf{W}\|_2 \le \eta$ 给出正交化梯度 $-\eta\mathbf{U}\mathbf{V}^\top$，沿矩阵算子的每个激活奇异方向以相同步长前进。**Muon** 在每个隐藏二维权重矩阵的 Nesterov 动量缓冲上用五次调参五次 Newton–Schulz 多项式迭代逼近 $\mathbf{U}\mathbf{V}^\top$ :eqref:`eq_muon-quintic`，把更新按 $0.2\sqrt{\max(m, n)}$ 缩放以匹配 AdamW 的逐元素 RMS 步长，并施加解耦权重衰减，同时把嵌入、一维向量和读取头留给 AdamW。在 `TinyLM` 上，这个 Muon+AdamW 混合优化器加速早期收敛、在比 AdamW 高 $3\times$ 的学习率下保持稳定，并使优化器状态内存减少 $42\%$.

## 习题

1. **对角元素界与谱步骤的唯一性。** 设 $\mathbf{U} \in \mathbb{R}^{m \times r}$ 和 $\mathbf{V} \in \mathbb{R}^{n \times r}$ 的列正交归一。证明 $\|\mathbf{U}^\top\mathbf{A}\mathbf{V}\|_2 \le \|\mathbf{A}\|_2$ 和 $|(\mathbf{U}^\top\mathbf{A}\mathbf{V})_{ii}| \le \|\mathbf{A}\|_2$，并确定 :eqref:`eq_muon-spectral-step` 中的最小化子 $\Delta\mathbf{W}^\star = -\eta\mathbf{U}\mathbf{V}^\top$ 何时唯一。
   :exlabel:`ex_muon-diagonal-entry`

1. [code] **经验更新 RMS 与奇异值谱。** 在 `TinyLM` 上为 `Muon` 添加插桩，追踪 $2{,}000$ 步中 $\Delta\mathbf{W} / \eta$ 的逐元素 RMS，并把单批梯度 $\mathbf{G}_t$ 的奇异值谱与第 $0$ 步和第 $500$ 步的动量缓冲 $\mathbf{M}_t$ 做比较。
   :exlabel:`ex_muon-step-size`

1. [code] **Newton–Schulz 迭代次数与多项式次数。** 在 `TinyLM` 上比较 `num_iters` $\in \{1, 3, 5, 10\}$ 与调参五次多项式 :eqref:`eq_muon-quintic`，以及经典三次多项式 $p(x) = 1.5x - 0.5x^3$ 的 $5$ 次迭代，报告验证损失和墙钟单步时间。
   :exlabel:`ex_muon-iterations`

1. [code] **为什么嵌入保留在 AdamW。**
   :exlabel:`ex_muon-embeddings`
    1. 如果 $m \times n$ 梯度矩阵 $\mathbf{M}$ 只有 $r \le n$ 个非零线性无关行（对应小批量中的 $r$ 个不同词元），证明 $\mathbf{U}\mathbf{V}^\top$ 的每个激活行都有单位 $\ell_2$ 范数，无论其词元出现了一次还是 $500$ 次。
    1. 把 `token_emb` 移入 `TinyLM` 的 Muon 参数组，并经验验证验证困惑度相比把 `token_emb` 留在 AdamW 组中会退化。

[Discussions](https://d2l.discourse.group/t/36764)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §9.6]{.kicker}

Matrix Preconditioning and Muon<br>**steepest descent under norm balls · spectral norm & UVᵀ · Newton–Schulz quintic · RMS alignment · Muon+AdamW hybrid**
:::
:::

::: {.slide title="权重矩阵是线性算子，而非扁平向量"}
[Motivation]{.kicker}

::: {.cols .vc}
::: {.col}
- **逐元素方法的置换盲区：** SGD、Momentum 和 AdamW 把 $\mathbf{W} \in \mathbb{R}^{m \times n}$ 视为 $mn$ 个独立坐标——置换 $\mathbf{W}$ 的元素不会改变 AdamW 的步子。
- **算子几何（`TinyLM` 的 $83.5\%$）：** 内部二维权重矩阵把层激活 $\mathbf{x} \in \mathbb{R}^n$ 映射为 $\mathbf{y} = \mathbf{W}\mathbf{x} \in \mathbb{R}^m$。
- **核心问题：** 当我们约束激活偏移 $\Delta\mathbf{y} = \Delta\mathbf{W}\,\mathbf{x}$ 时，最速下降的方向是什么？
:::

::: {.col .fig .big}
@fig:ch09-opt-muon-operator-view
:::
:::
:::

::: {.slide title="最速下降取决于范数球"}
[Geometry of Steepest Descent]{.kicker}

::: {.cols .vc}
::: {.col}
给定一阶泰勒展开 $f(\mathbf{x} + \mathbf{d}) \approx f(\mathbf{x}) + \langle\mathbf{g}, \mathbf{d}\rangle$，在范数 $\|\cdot\|$ 下、半径为 $\eta > 0$ 的最速下降步求解（Bernstein & Newhouse, 2024）：

$$\mathbf{d}^\star = \operatorname*{argmin}_{\|\mathbf{d}\| \le \eta}\; \langle\mathbf{g}, \mathbf{d}\rangle$$

- **1. 欧几里得球（$\|\mathbf{d}\|_2 \le \eta$）：** 沿负梯度最小化 $\mathbf{d}^\star = -\eta\,\frac{\mathbf{g}}{\|\mathbf{g}\|_2}$（即 **SGD** 的方向）。
- **2. 坐标盒（$\|\mathbf{d}\|_\infty = \max_i |d_i| \le \eta$）：** 把每个坐标推向角落 $\mathbf{d}^\star = -\eta\,\operatorname{sign}(\mathbf{g})$（**符号下降**，由 **Adam** 平滑）。
:::

::: {.col .fig}
![](../img/mdl-opt-norm-balls.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="用谱算子范数衡量矩阵步长"}
[Matrix Operator Geometry]{.kicker}

::: {.cols .vc}
::: {.col}
- **谱范数约束激活偏移：**
  $$\|\Delta\mathbf{W}\,\mathbf{x}\|_2 \le \|\Delta\mathbf{W}\|_2\,\|\mathbf{x}\|_2, \quad \|\Delta\mathbf{W}\|_2 = \sigma_1(\Delta\mathbf{W})$$
- **SVD 与 Frobenius 范数：** 对 $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top = \sum_{i=1}^r \sigma_i\mathbf{u}_i\mathbf{v}_i^\top$，$\|\mathbf{G}\|_2 = \sigma_1$ 衡量最大方向拉伸，而 $\|\mathbf{G}\|_F = \sqrt{\sum_i \sigma_i^2}$ 对正交的 $r=128$ 更新高估了 $\sqrt{128} \approx 11.3\times$。
:::

::: {.col .fig}
@fig:ch09-opt-muon-spectral-vs-frob
:::
:::
:::

::: {.slide title="在谱范数下，最速下降即 UVᵀ"}
[The Orthogonalized Gradient]{.kicker}

::: {.cols .vc}
::: {.col}
- **谱最速下降把每个激活奇异值替换为 $1$：**
  $$\Delta\mathbf{W}^\star = \operatorname*{argmin}_{\|\Delta\mathbf{W}\|_2 \le \eta}\; \langle\mathbf{G}, \Delta\mathbf{W}\rangle = -\eta\,\mathbf{U}\mathbf{V}^\top$$
- **用迹对偶证明：** 对 $\|\mathbf{A}\|_2 \le 1$，$\langle\mathbf{G}, \mathbf{A}\rangle = \sum_{i=1}^r \sigma_i (\mathbf{U}^\top\mathbf{A}\mathbf{V})_{ii} \ge -\sum_{i=1}^r \sigma_i = -\|\mathbf{G}\|_*$，在 $\mathbf{A} = -\mathbf{U}\mathbf{V}^\top$ 处取到。
:::

::: {.col .fig}
@fig:ch09-opt-muon-svd-equalize
:::
:::
:::

::: {.slide title="为什么逐元素符号下降会塌缩到秩 1"}
[Entrywise vs. Spectral Equalization]{.kicker}

::: {.cols .vc}
::: {.col}
- 考虑 $\mathbf{G} = \begin{bmatrix}3 & 1\\ 1 & 1\end{bmatrix}$（$\sigma_1 \approx 3.41, \sigma_2 \approx 0.59$）：
  - **欧几里得（$-\mathbf{G}/\|\mathbf{G}\|_F$）：** 奇异值 $(0.99, 0.17)$ 饿死了第二个方向。
  - **坐标盒（$-\operatorname{sign}(\mathbf{G}) = -\mathbf{1}\mathbf{1}^\top$）：** 奇异值 $(2.00, 0.00)$ **塌缩到秩 1**。
  - **谱（$-\mathbf{U}\mathbf{V}^\top = -\mathbf{I}_2$）：** 奇异值 **$(1.00, 1.00)$** 沿每个正交特征模态走满一步。
:::

::: {.col .fig}
@fig:ch09-opt-muon-rank1-collapse
:::
:::
:::

::: {.slide title="三种范数几何及与 Shampoo 的联系"}
[Unifying Preconditioners]{.kicker}

| 更新的范数约束 | 最速方向 | 线性化下降 | 适合的参数组 |
| :--- | :--- | :--- | :--- |
| **欧几里得（$\|\mathbf{d}\|_2 \le \eta$）** | $-\eta\,\mathbf{g}/\|\mathbf{g}\|_2$ | $\eta\,\|\mathbf{g}\|_2$ | 无结构向量（SGD） |
| **坐标盒（$\|\mathbf{d}\|_\infty \le \eta$）** | $-\eta\,\operatorname{sign}(\mathbf{g})$ | $\eta\,\|\mathbf{g}\|_1$ | 嵌入、一维范数/偏置、读取头（AdamW） |
| **谱（$\|\Delta\mathbf{W}\|_2 \le \eta$）** | $-\eta\,\mathbf{U}\mathbf{V}^\top$ | $\eta\,\|\mathbf{G}\|_* = \eta\sum_i \sigma_i$ | 稠密二维隐藏投影矩阵（Muon） |

- **Muon 是无记忆的 Shampoo：** **Shampoo**（Gupta et al., 2018）累积左右 Gram 矩阵 $\mathbf{L}_t = \sum_{s \le t}\mathbf{G}_s\mathbf{G}_s^\top$ 和 $\mathbf{R}_t = \sum_{s \le t}\mathbf{G}_s^\top\mathbf{G}_s$，并用 $\mathbf{L}_t^{-1/4}\mathbf{G}_t\mathbf{R}_t^{-1/4}$ 做预条件。在单个矩阵 $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ 上求值：
  $$(\mathbf{G}\mathbf{G}^\top)^{-1/4}\,\mathbf{G}\,(\mathbf{G}^\top\mathbf{G})^{-1/4} = \mathbf{U}\boldsymbol{\Sigma}^{-1/2}\mathbf{U}^\top \cdot \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top \cdot \mathbf{V}\boldsymbol{\Sigma}^{-1/2}\mathbf{V}^\top = \mathbf{U}\mathbf{V}^\top$$
:::

::: {.slide title="不用 SVD 的正交化：奇矩阵多项式"}
[Newton–Schulz Iteration]{.kicker}

::: {.cols .vc}
::: {.col}
- **奇矩阵多项式保持奇异向量：** 对 $\mathbf{X} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ 和 $\mathbf{A} = \mathbf{X}\mathbf{X}^\top = \mathbf{U}\boldsymbol{\Sigma}^2\mathbf{U}^\top$：
  $$p(\mathbf{X}) = (a\mathbf{I} + b\mathbf{A} + c\mathbf{A}^2)\mathbf{X} = \mathbf{U}\,p(\boldsymbol{\Sigma})\,\mathbf{V}^\top$$
- **两步 GPU 配方：**
  1. 归一化 $\mathbf{X}_0 = \mathbf{G} / (\|\mathbf{G}\|_F + \epsilon)$ 使 $\sigma_i \in [0, 1]$。
  2. 应用 $\mathbf{X}_{k+1} = p(\mathbf{X}_k)$ 五步快速 matmul 使 $p^{(5)}(\sigma_i) \approx 1$。
:::

::: {.col .fig}
@fig:ch09-opt-muon-ns-loop
:::
:::
:::

::: {.slide title="Jordan 等的调参五次 Newton–Schulz 多项式"}
[Trading Exact Asymptotics for 5-Step Speed]{.kicker}

::: {.cols .vc}
::: {.col}
- 经典三次多项式 $p(x) = 1.5x - 0.5x^3$ 渐近收敛到 $1$，但其在原点处的斜率较小（$p'(0) = 1.5$，故 $1.5^5 \approx 7.6$），在 $5$ 次迭代内抬升小奇异值的速度太慢。
- **Muon 的调参五次多项式**（Jordan et al., 2024）最大化初始斜率 $p'(0) = 3.4445$（$3.4445^5 \approx 485\times$ 放大）：
  $$p(x) = 3.4445\,x - 4.7750\,x^3 + 2.0315\,x^5$$
- $5$ 次迭代后，$[0.0015, 1]$ 内的每个奇异值都落在带 **$[0.68, 1.13]$** 内。
:::

::: {.col .fig}
![](../img/mdl-opt-ns-maps.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="实现 Newton–Schulz 及其 FLOP 开销"}
[Fast GPU Orthogonalization]{.kicker}

::: {.cols .vc}
::: {.col}
- **转置高瘦矩阵（$m > n$）：** 当 $m > n$ 时，我们转置 $\mathbf{X} \leftarrow \mathbf{M}^\top$，使 Gram 矩阵 $\mathbf{A} = \mathbf{X}\mathbf{X}^\top$ 的维度为较小的 $\min(m,n) \times \min(m,n)$。
- **规模化后 FLOP 开销可忽略：**
  - 对 $m \times n$ 矩阵（$m \le n$）和词元批量大小 $B$，$5$ 次 Newton–Schulz 步开销为 $5(4m^2 n + 2m^3)$ FLOPs，对比前向+反向的 $6mnB$ FLOPs。
  - 开销约为 $\sim \frac{5m}{B}$：生产批量（$B \sim 5 \times 10^5$ 词元）下 **$<1\%$**，`TinyLM` 上（$m = 128, B = 4{,}096$）约 $12\%$。
:::

::: {.col .fig}
@-muon-orthogonalization-by-newton-schulz-1
:::
:::
:::

::: {.slide title="Newton–Schulz 下的奇异值谱塌缩"}
[Spectrum Flattening]{.kicker}

::: {.cols .vc}
::: {.col}
- 对 $96 \times 64$ 高斯矩阵 $\mathbf{G}$（其归一化奇异值跨 $[0.02, 0.22]$）应用 `newton_schulz`，显示快速的谱塌缩：
  - **$k = 1$：** 抬升最多 $3.44\times$。
  - **$k = 3$：** 整个谱压缩进 $[0.68, 1.20]$。
  - **$k = 5$：** 压平进 $[0.68, 1.13]$。
- **内置噪声抑制：** 低于 $\|\mathbf{G}\|_F$ 的 $0.15\%$ 的任何尾部奇异值（$0.68 / 3.4445^5 \approx 0.0014$）保持较小，而不是被放大到 $1$。
:::

::: {.col .fig}
@!muon-orthogonalization-by-newton-schulz-2
:::
:::
:::

::: {.slide title="完整的 Muon 更新与逐元素 RMS 对齐"}
[Matching AdamW's Learning Rate]{.kicker}

::: {.cols .vc}
::: {.col}
- **Muon 更新（$\beta = 0.95$，Liu et al., 2025）：**
  $$\mathbf{W}_{t+1} = (1-\eta\lambda)\mathbf{W}_t - 0.2\eta\sqrt{\max(m,n)}\;\mathrm{NS}_5(\mathbf{G}_t + \beta\mathbf{M}_t)$$
- **为什么在 $\mathrm{NS}_5$ 前取平均？** 在施加非线性正交化之前，先跨 $20$ 步提取持续的奇异方向。
- **为什么是 $0.2\sqrt{\max(m, n)}$？** 由于 $\text{RMS}(\mathbf{U}\mathbf{V}^\top) = 1/\sqrt{\max(m,n)}$，该乘子把逐元素步长 RMS 设为 **$0.2\,\eta$**，匹配 AdamW 使两者共享单一 $\eta$ 和 $\lambda$。
:::

::: {.col .fig}
@fig:ch09-opt-muon-rms-alignment
:::
:::
:::

::: {.slide title="从零实现 Muon"}
[Code Implementation]{.kicker}

`Muon` 为**每个参数保留一个动量缓冲（`buf`）**，是 AdamW 优化器状态的一半：

@-muon-the-update
:::

::: {.slide title="划分参数：Muon + AdamW 混合"}
[Hybrid Architecture]{.kicker}

::: {.cols .vc}
::: {.col}
- 谱范数几何专门适用于连续激活向量之间的稠密线性变换：
  - **分给 Muon（$8$ 个张量，$393{,}216$ 个参数，$83.5\%$）：** 所有内部二维块矩阵（跨两个 Transformer 块的 `qkv`、`proj`、`mlp1`、`mlp2`），带解耦权重衰减 $\lambda = 0.1$。
  - **分给 AdamW（$22$ 个张量，$77{,}568$ 个参数，$16.5\%$）：** 词元/位置嵌入查找表、一维偏置和 LayerNorm 缩放，以及词表读取头 `head`（$\lambda = 0$）。
- **42% 优化器状态内存减少：** 在 $83.5\%$ 的参数上存 1 个缓冲、$16.5\%$ 上存 2 个缓冲，用 $0.835(1) + 0.165(2) = 1.165$ 个缓冲/参数而非 $2.0$（AdamW 状态内存的 $58\%$）。
:::

::: {.col .fig}
@!muon-dividing-the-census-1
:::
:::
:::

::: {.slide title="在 TinyLM 上基准测试 Muon + AdamW 与 AdamW"}
[Training & Validation Trajectories]{.kicker}

::: {.cols .vc}
::: {.col}
- 在 $\eta \in \{10^{-3}, 3{\times}10^{-3}, 10^{-2}, 3{\times}10^{-2}, 10^{-1}\}$ 上同时扫描 `AdamW` 与 `Muon + AdamW` 混合（隐藏矩阵上 $\lambda = 0.1$，从相同初始权重出发 $2{,}000$ 步）：
  - **早期快速进展：** 第 $500$ 步时，Muon+AdamW 的验证损失领先 **$>0.10$ nats**（约 $1.7$–$1.75$ vs. $1.88$ nats）。
  - **更早达到阈值：** 比 AdamW 至少早 **$250$ 步**越过 $1.60$ 验证 nats。
:::

::: {.col .fig}
@!muon-the-race-on-the-language-model-3[out=2]
:::
:::

@!muon-the-race-on-the-language-model-3[out=1]
:::

::: {.slide title="高学习率下的稳定性：Muon+AdamW 在 3× 更高的 LR 下训练"}
[Usable Learning-Rate Window]{.kicker}

::: {.cols}
::: {.col}
- **AdamW 学习率扫描：**
  - 在 $\eta = 0.03$（其可用区间上限 $\eta = 0.01$ 的 $3\times$）处，AdamW 停滞在 $2.4$ nats 以上，因为早期秩 $1$ 的符号更新谱范数为 $\sqrt{\min(m,n)} \approx 11\times$，大于同等逐元素 RMS 的正交化更新。

@!muon-the-race-on-the-language-model-1
:::

::: {.col}
- **Muon + AdamW 混合扫描：**
  - 通过约束每个隐藏矩阵更新的谱范数，混合优化器在 $\eta = 0.03$ 下仍可训练（验证损失约 $1.67$），把可用 LR 区间向上扩展 $3\times$。

@!muon-the-race-on-the-language-model-2
:::
:::
:::

::: {.slide title="把 Muon 扩展到长预训练与 QK-Clip"}
[Long-Horizon Pretraining Caveats]{.kicker}

::: {.cols .vc}
::: {.col}
- **步数缩减随规模缩小：** 从约 $0.1\text{B}$ 参数的 $1.4\times$ 降到约 $1.2\text{B}$ 的 $1.1\times$（Wen et al., 2025）。Kimi K2（$1\text{T}$，2025）用 Muon 训练，没有可比较的 AdamW 运行。长训练需要两项保障：
- **1. 解耦权重衰减（$\lambda > 0$）是必需的：** 因为 $\mathrm{NS}_5$ 在每步都把奇异值归一化为 $\sim 1$，若没有 $(1-\eta\lambda)$ 的收缩，权重范数 $\|\mathbf{W}\|_F$ 会无界增长。
- **2. 双线性 QK-Clip：** 注意力 logit $\mathbf{q}^\top\mathbf{k} = \mathbf{x}^\top\mathbf{W}_Q^\top\mathbf{W}_K\mathbf{x}$ 是两个矩阵的乘积；当最大 logit 超过 $100$ 时重缩放 $\mathbf{W}_Q, \mathbf{W}_K$ 可防止 softmax 饱和。
:::

::: {.col .fig .big}
@fig:ch09-opt-muon-qk-clip
:::
:::
:::

::: {.slide title="概念检查：谱范数、五次多项式与 RMS 缩放"}
[Check Your Understanding]{.kicker}

算出每个 Muon 设计问题的精确数值答案：

1. **逐元素 RMS 匹配：** 对 `TinyLM` 的第一个 MLP 矩阵 $\mathbf{W} \in \mathbb{R}^{512 \times 128}$，精确正交矩阵 $\mathbf{U}\mathbf{V}^\top \in \mathbb{R}^{512 \times 128}$ 的 Frobenius 范数与逐元素 RMS 是多少，乘子 $0.2\sqrt{\max(512, 128)}$ 把它们变成了什么？
2. **为什么嵌入留在 AdamW：** 设一个小批量中词元 $A$ 出现 $500$ 次、词元 $B$ 出现 $1$ 次，于是嵌入梯度矩阵 $\mathbf{G}$ 有两个非零行 $\mathbf{g}_A \perp \mathbf{g}_B$ 且 $\|\mathbf{g}_A\|_2 = 500\,\|\mathbf{g}_B\|_2$。精确正交化 $\mathbf{U}\mathbf{V}^\top$ 对这两行做了什么，AdamW 又如何处理？
3. **3 步与 5 步 Newton–Schulz 的触及范围：** 已知初始五次多项式斜率 $p'(0) = 3.4445$，归一化奇异值 $\sigma / \|\mathbf{G}\|_F$ 需要多大才能在 $3$ 次迭代中达到 $0.68$，在 $5$ 次迭代中又是多大？
:::

::: {.slide title="Concept Check: Spectral Norm, Quintic, and RMS Scale (answers)"}
[Check Your Understanding]{.kicker}

::: {.d2l-note}
**Answers:**

1. $\mathbf{U}\mathbf{V}^\top$ has $\min(512, 128) = 128$ unit singular values, so $\|\mathbf{U}\mathbf{V}^\top\|_F = \sqrt{128}$ across $512 \times 128 = 65{,}536$ entries, giving entry RMS $\sqrt{\frac{128}{512 \times 128}} = \frac{1}{\sqrt{512}} \approx 0.0442$. Multiplying by $0.2\sqrt{512} \approx 4.525$ yields an exact entrywise RMS of **$0.2$**.
2. Both active rows of $\mathbf{U}\mathbf{V}^\top$ get unit $\ell_2$ norm (coupling rare and frequent token directions across the vocabulary), whereas AdamW normalizes each row entry by its own historical EMA $\sqrt{\hat{v}_{t,ij}}$ independently.
3. Three steps amplify small values by at most $3.4445^3 \approx 40.9$, requiring $\sigma/\|\mathbf{G}\|_F \ge 0.68/40.9 \approx$ **$1.66\%$**; five steps amplify by $3.4445^5 \approx 485$, reaching down to **$0.14\%$**.
:::
:::

::: {.slide title="Summary: Norm Balls, Newton–Schulz, and Muon"}
[Key Takeaways]{.kicker}

| Concept / Component | Mathematical Formula | Computational / Memory Property | Deep Learning Role |
| :--- | :--- | :--- | :--- |
| **Spectral Steepest Descent** | $\operatorname*{argmin}_{\|\Delta\mathbf{W}\|_2 \le \eta}\langle\mathbf{G}, \Delta\mathbf{W}\rangle = -\eta\,\mathbf{U}\mathbf{V}^\top$ | Sets all active singular values of $\mathbf{G}$ to $1$; decrease $\eta\|\mathbf{G}\|_*$ | Bounds worst-case activation shift $\|\Delta\mathbf{W}\mathbf{x}\|_2 / \|\mathbf{x}\|_2 \le \eta$ |
| **Newton–Schulz Quintic** | $p(\mathbf{X}) = 3.4445\mathbf{X} - 4.7750\mathbf{A}\mathbf{X} + 2.0315\mathbf{A}^2\mathbf{X}$ | $5$ matmul iterations lift $\sigma/\|\mathbf{G}\|_F \ge 0.15\%$ into $[0.68, 1.13]$ | Approximates $\mathbf{U}\mathbf{V}^\top$ on GPUs with $\sim 5m/B < 1\%$ FLOP overhead |
| **Muon Update & Scale** | $\mathbf{W}_{t+1} = (1-\eta\lambda)\mathbf{W}_t - 0.2\eta\sqrt{\max(m,n)}\,\mathrm{NS}_5(\mathbf{G}_t+\beta\mathbf{M}_t)$ | $1$ momentum buffer per matrix ($\beta = 0.95$); entry RMS $\approx 0.2\eta$ | Shares $\eta$ and $\lambda$ directly with AdamW; cuts state memory by $42\%$ |
| **Muon + AdamW Hybrid** | Muon on hidden 2D matrices ($84\%$); AdamW on emb/head/1D ($16\%$) | $3\times$ higher upper stable LR on `TinyLM`; $\approx 1.4\times$ fewer steps at 0.1B, $\approx 1.1\times$ at 1.2B | Pair with decoupled weight decay $\lambda > 0$ (and QK-Clip at extreme scale) |
:::

