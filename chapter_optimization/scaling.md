# Scaling Up
:label:`sec_scaling`

神经网络往往在小规模下开发、在大规模下部署。由于数十亿参数规模的预训练无法负担对学习率的网格搜索，从业者会在同一架构家族的小型**代理模型（proxy model）**上调参，再把超参数迁移到目标规模。

在深度学习框架默认使用的**标准参数化（standard parametrization, SP）**下——各层权重以方差 $1/\text{fan-in}$ 初始化，所有层共享单一全局学习率 $\eta$——最优学习率*无法跨模型宽度迁移*。随着层宽 $n$ 增大，单个 Adam 步会使隐藏层预激活改变 $O(\eta n)$，因为矩阵–向量乘积 $\Delta\mathbf{W}\,\mathbf{h}$ 中的 $n$ 项与输入激活 $\mathbf{h}$ 同号。于是，最优学习率会随模型变宽而下移。

**最大更新参数化（Maximal Update Parametrization, $\mu\text{P}$）** :citet:`Yang.Hu.2021,Yang.Hu.Babuschkin.ea.2022` 根据各层 fan-in 与 fan-out 的增长来缩放其学习率与输出乘子，消除了这种漂移，保证当宽度 $n \to \infty$ 时每个隐藏层都经历 $\Theta(1)$ 的特征更新。本节中，我们在 $64\times$ 范围的 MLP 宽度（$n = 128$ 到 $8{,}192$）上测量 SP 之下的学习率漂移，导出首步缩放规则，实现 $\mu\text{P}$ 并用单步**坐标检查（coordinate check）** :cite:`Yang.Hu.Babuschkin.ea.2022,Dey.Anthony.Hestness.2024` 验证它，演示跨宽度的零样本学习率迁移，并把规则扩展到 Transformer、谱范数优化器与深度。

```{.python .input #scaling-scaling-up}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #scaling-scaling-up}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #scaling-scaling-up-1}
%%tab pytorch, jax
import random
```

## 标准参数化下的学习率与宽度

### 一族宽度与学习率漂移
:label:`subsec_scaling-sweep`

考虑一个在 Fashion-MNIST 上的三层隐藏层 ReLU MLP，其隐藏宽度 $n$ 取 $\{128, 512, 2048, 8192\}$（参数量从 $1.35 \times 10^5$ 到 $1.41 \times 10^8$）。注意每个权重矩阵如何随 $n$ 缩放：

* **输入层（`fc_in`, $784 \to n$）：** fan-in 固定（$784$），fan-out 随 $n$ 增长。
* **隐藏层（`fc_h1`, `fc_h2`, $n \to n$）：** fan-in 与 fan-out 都随 $n$ 增长。
* **输出读取层（`fc_out`, $n \to 10$）：** fan-in 随 $n$ 增长，fan-out 固定（$10$）。

在标准参数化（SP）下，每个权重矩阵都从 $\mathcal{N}(0, 1/\text{fan-in})$ 初始化，偏置初始化为零，所有参数共享单一 Adam 学习率 $\eta$。我们先把这 $60{,}000$ 张 Fashion-MNIST 训练图像展平并归一化到加速器上：

```{.python .input #scaling-a-family-of-widths-1}
%%tab pytorch
fashion = d2l.FashionMNIST()
device = d2l.try_gpu()
X = (fashion.train.data.float().reshape(-1, 784) / 255).to(device)
Y = fashion.train.targets.to(device)
```

```{.python .input #scaling-a-family-of-widths-1}
%%tab jax
fashion = d2l.FashionMNIST()
X = jnp.asarray(fashion.train[0], dtype=jnp.float32).reshape(-1, 784) / 255
Y = jnp.asarray(fashion.train[1], dtype=jnp.int32)
```

接着我们定义层为 $784 \to n \to n \to n \to 10$、标准差为 $\text{fan-in}^{-1/2}$、所有参数共享单一 Adam 学习率的 `MLP(width)`：

```{.python .input #scaling-a-family-of-widths-2}
%%tab pytorch
class MLP(nn.Module):
    """A three-hidden-layer ReLU network under standard parametrization."""
    def __init__(self, width):
        super().__init__()
        self.fc_in = nn.Linear(784, width)
        self.fc_h1 = nn.Linear(width, width)
        self.fc_h2 = nn.Linear(width, width)
        self.fc_out = nn.Linear(width, 10)
        for lin in (self.fc_in, self.fc_h1, self.fc_h2, self.fc_out):
            nn.init.normal_(lin.weight, std=lin.in_features ** -0.5)
            nn.init.zeros_(lin.bias)

    def features(self, X):
        h = F.relu(self.fc_h1(F.relu(self.fc_in(X))))
        return F.relu(self.fc_h2(h))

    def forward(self, X):
        return self.fc_out(self.features(X))

    def configure_adam(self, lr):
        return torch.optim.Adam(self.parameters(), lr)
```

```{.python .input #scaling-a-family-of-widths-2}
%%tab jax
class MLP(nnx.Module):
    """A three-hidden-layer ReLU network under standard parametrization."""
    def __init__(self, width, *, rngs):
        init = nnx.initializers.variance_scaling(1.0, 'fan_in', 'normal')
        self.fc_in = nnx.Linear(784, width, kernel_init=init, rngs=rngs)
        self.fc_h1 = nnx.Linear(width, width, kernel_init=init, rngs=rngs)
        self.fc_h2 = nnx.Linear(width, width, kernel_init=init, rngs=rngs)
        self.fc_out = nnx.Linear(width, 10, kernel_init=init, rngs=rngs)

    def features(self, X):
        h = nnx.relu(self.fc_h1(nnx.relu(self.fc_in(X))))
        return nnx.relu(self.fc_h2(h))

    def __call__(self, X):
        return self.fc_out(self.features(X))

    def configure_adam(self, lr):
        return nnx.Optimizer(self, optax.adam(lr), wrt=nnx.Param)
```

为了测量最优学习率如何随宽度 $n$ 变化，`train_mlp` 用 Adam（$b = 512$）训练 `arch(width)` 共 $400$ 步，并返回最后 $50$ 步的平均损失（发散的运行封顶为 $2.5$）：

```{.python .input #scaling-a-family-of-widths-3}
%%tab pytorch
def train_step(model, optimizer, Xb, Yb):
    loss = F.cross_entropy(model(Xb), Yb)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.detach()

def train_mlp(arch, width, lr, seed, num_steps=400, batch_size=512):
    torch.manual_seed(seed)
    model = arch(width).to(device)
    optimizer = model.configure_adam(lr)
    idx = torch.as_tensor(np.random.default_rng(seed).integers(
        0, X.shape[0], (num_steps, batch_size)), device=device)
    losses = torch.stack([train_step(model, optimizer, X[i], Y[i])
                          for i in idx])
    v = float(losses[-50:].mean())  # Mean minibatch loss of the last 50 steps
    return min(v, 2.5) if math.isfinite(v) else 2.5
```

```{.python .input #scaling-a-family-of-widths-3}
%%tab jax
@nnx.jit
def train_step(model, optimizer, Xb, Yb):
    def loss_fn(model):
        return optax.softmax_cross_entropy_with_integer_labels(
            model(Xb), Yb).mean()
    loss, grads = nnx.value_and_grad(loss_fn)(model)
    optimizer.update(model, grads)
    return loss

def train_mlp(arch, width, lr, seed, num_steps=400, batch_size=512):
    model = arch(width, rngs=nnx.Rngs(seed))
    step = nnx.cached_partial(train_step, model, model.configure_adam(lr))
    idx = jnp.asarray(np.random.default_rng(seed).integers(
        0, X.shape[0], (num_steps, batch_size)))
    losses = jnp.stack([step(X[i], Y[i]) for i in idx])
    v = float(losses[-50:].mean())  # Mean minibatch loss of the last 50 steps
    return min(v, 2.5) if math.isfinite(v) else 2.5
```

辅助函数 `sweep`、`print_optimum` 与 `plot_sweep` 在宽度、学习率与种子的网格上评估 `train_mlp`，拟合最优学习率 $\eta^\star(n)$ 相对于 $n$ 的对数–对数斜率，并绘制按种子平均的损失曲线：

```{.python .input #scaling-learning-rate-sweep-1}
%%tab pytorch, jax
def sweep(arch, widths, lrs, seeds):
    """Score of every width and learning rate, one column per seed."""
    return {w: np.array([[train_mlp(arch, w, lr, s) for s in seeds]
                         for lr in lrs]) for w in widths}

def print_optimum(loss, lrs):
    """Best rate of the seed-averaged loss per width; slope in log-log."""
    widths = list(loss)
    best = [lrs[loss[w].mean(1).argmin()] for w in widths]
    slope = np.polyfit(np.log(widths), np.log(best), 1)[0]
    print('best lr:', '  '.join(f'{lr:.1e}' for lr in best),
          f'   slope {slope:+.2f}')

def plot_sweep(loss, lrs):
    d2l.plot(lrs, [l.mean(1) for l in loss.values()], 'learning rate',
             'training loss', xscale='log', ylim=[0.2, 0.8],
             legend=[f'width {w}' for w in loss])
```

现在我们在 `MLP` 上执行 `sweep`：宽度取 $n \in \{128, 512, 2048, 8192\}$，学习率取 $10$ 个对数间隔的 $\eta \in \{2^{-14}, \ldots, 2^{-5}\}$，使用两个共享的种子：

```{.python .input #scaling-the-sweep}
%%tab pytorch, jax
widths = [128, 512, 2048, 8192]
lrs = [2.0 ** k for k in range(-14, -4)]
seeds = [random.getrandbits(32) for _ in range(2)]  # Shared by every sweep
sp_loss = sweep(MLP, widths, lrs, seeds)
print_optimum(sp_loss, lrs)
plot_sweep(sp_loss, lrs)
```

在标准参数化下，U 形损失曲线随宽度增大而稳步左移：最优学习率下降 $16$–$32\times$（从宽度 $128$ 时的 $\sim 3.9 \times 10^{-3}$ 降到宽度 $8{,}192$ 时的 $\sim 1$–$2 \times 10^{-4}$，对数–对数斜率为 $-0.7$ 到 $-0.8$）。把宽度 $128$ 的最优学习率直接用到宽度 $8{,}192$ 的模型上，会把它推到曲线不稳定右臂的高处，白白浪费掉 $1{,}000\times$ 更大的参数量带来的好处。

### 最优学习率在首个 Adam 步上的漂移

要弄清为什么 $\eta^\star$ 必须随宽度 $n$ 下降，考虑一个把激活向量 $\mathbf{h} \in \mathbb{R}^n$ 映射为 $\mathbf{z} = \mathbf{W}\mathbf{h}$ 的方形隐藏权重矩阵 $\mathbf{W} \in \mathbb{R}^{n \times n}$。由于初始化时 $W_{ij} \sim \mathcal{N}(0, 1/n)$ 与 $\mathbf{h}$ 独立，每个坐标 $z_i$ 的方差都是 $\Theta(1)$，与 $n$ 无关。

对单个样本，设反向传播的输出梯度为 $\boldsymbol{\delta} = \partial \ell / \partial \mathbf{z}$，则权重梯度为外积 $\mathbf{G} = \boldsymbol{\delta}\mathbf{h}^\top$。在第 $1$ 步上，Adam 经偏差校正后的更新为 $\Delta\mathbf{W} = -\eta\,\operatorname{sign}(\mathbf{G}) = -\eta\,\operatorname{sign}(\boldsymbol{\delta})\operatorname{sign}(\mathbf{h})^\top$。在同一个激活向量 $\mathbf{h}$ 上求值，得到的预激活 $z_i$ 的偏移为

$$
\begin{aligned}
(\Delta\mathbf{W}\, \mathbf{h})_i
&= -\eta \sum_{j=1}^{n} \operatorname{sign}(\delta_i h_j)\, h_j
= -\eta\, \operatorname{sign}(\delta_i) \sum_{j=1}^{n} |h_j| \\
&= -\eta\, \operatorname{sign}(\delta_i)\, n\, \overline{|h|},
\end{aligned}
$$
:eqlabel:`eq_scaling_first_step`

其中 $\overline{|h|} = \frac{1}{n}\sum_{j=1}^n |h_j| = \Theta(1)$。由于 $\Delta W_{ij}$ 与 $h_j$ 相关，求和中的全部 $n$ 项同号相干叠加（$O(n)$），而不是像随机符号初始化那样互相抵消（$O(\sqrt{n})$）。要让特征更新 $(\Delta\mathbf{W}\,\mathbf{h})_i = \Theta(1)$ 对宽度 $n$ 不变，fan-in 为 $n$ 的隐藏矩阵的学习率必须按 **$\eta \propto 1/n$** 缩放（对数–对数斜率 $-1$；完整 MLP 上 $-0.7$ 到 $-0.8$ 的经验斜率，反映了 $n \times n$ 隐藏矩阵与固定 fan-in 的输入层及偏置之间的折中）。

## 最大更新参数化（$\mu\text{P}$）

### $\mu\text{P}$ 的缩放规则

与其强制所有层共用同一个全局学习率而这些层的 fan-in 缩放又不同，**最大更新参数化（Maximal Update Parametrization, $\mu\text{P}$** :citet:`Yang.Hu.2021,Yang.Hu.Babuschkin.ea.2022`）根据**基础宽度（base width）** $n_{\text{base}}$ 与**宽度乘子（width multiplier）** $m = n / n_{\text{base}}$ 来缩放每一层（:numref:`tab_mup-rules`）：

1. **输入权重与一维偏置/范数（固定 fan-in）：** 保持初始方差 $1/\text{fan-in}$ 与学习率 $\eta$ 不变。
2. **隐藏矩阵（fan-in 与 fan-out $\propto n$）：** 保持初始方差 $1/\text{fan-in} = 1/n$，并把 Adam 学习率按 **$\eta / m$** 缩放，使得在任何宽度下都有 $(\eta / m)\,n\,\overline{|h|} = \eta\,n_{\text{base}}\,\overline{|h|} = \Theta(1)$。
3. **输出读取矩阵（fan-in $\propto n$，fan-out 固定）：** 由于 $\Delta\mathbf{W}_{\text{out}}\,\mathbf{h}$ 与 $\mathbf{W}_{\text{out}}\,\Delta\mathbf{h}$ 都要把 $n$ 个相关项求和到输出 logits 上，$\mathbf{W}_{\text{out}}$ 的元素量级必须是 $O(1/n)$ 而非 $O(1/\sqrt{n})$。把未缩放的权重初始化方差固定在 $1/n_{\text{base}}$，在前向传播中把输出 logits 乘以 **$1/m$**，并保持 Adam 学习率为 $\eta$，就能保证有效输出权重及其更新都按 $O(1/n)$ 缩放，从而在任何宽度下都产生 $\Theta(1)$ 的 logit 更新。

相对于基础宽度 $n_{\textrm{base}}$、宽度乘子 $m = n/n_{\textrm{base}}$ 的 Adam 的最大更新参数化（$\mu\text{P}$）规则。
:label:`tab_mup-rules`

| 参数组 | 初始方差 | Adam 学习率 | 前向乘子 |
|:--|:--|:--|:--|
| 输入权重与所有偏置 | $1/\textrm{fan-in}$（偏置为 $0$） | $\eta$ | $1$ |
| 隐藏矩阵（$n \times n$） | $1/\textrm{fan-in} = 1/n$ | $\eta / m$ | $1$ |
| 输出读取层（$n \times d_{\text{out}}$） | $1/n_{\textrm{base}}$ | $\eta$ | $1/m$ |

```{.python .input #scaling-the-rules}
%%tab pytorch
class MuMLP(MLP):
    """The same network under muP, relative to a width-8,192 base."""
    def __init__(self, width, base_width=8192):
        super().__init__(width)
        self.m = width / base_width
        # Rule 3: output init variance 1/base_width at every width
        with torch.no_grad():
            self.fc_out.weight.mul_(self.m ** 0.5)

    def forward(self, X):
        # Rule 3: scale the output matrix's logits; the bias is untouched
        return self.fc_out(self.features(X) / self.m)

    def configure_adam(self, lr):
        hidden = [self.fc_h1.weight, self.fc_h2.weight]
        rest = [p for p in self.parameters()
                if not any(p is q for q in hidden)]
        return torch.optim.Adam([
            {'params': rest, 'lr': lr},
            {'params': hidden, 'lr': lr / self.m}])  # Rule 2: hidden LR / m
```

```{.python .input #scaling-the-rules}
%%tab jax
class MuMLP(MLP):
    """The same network under muP, relative to a width-8,192 base."""
    def __init__(self, width, base_width=8192, *, rngs):
        super().__init__(width, rngs=rngs)
        self.m = width / base_width
        # Rule 3: output init variance 1/base_width at every width
        self.fc_out.kernel[...] *= self.m ** 0.5

    def __call__(self, X):
        # Rule 3: scale the output matrix's logits; the bias is untouched
        return self.fc_out(self.features(X) / self.m)

    def configure_adam(self, lr):
        def label(path, _):
            name = jax.tree_util.keystr(path)
            return 'hidden' if 'fc_h' in name and 'kernel' in name else 'rest'
        tx = optax.multi_transform(
            {'hidden': optax.adam(lr / self.m),  # Rule 2: hidden LR / m
             'rest': optax.adam(lr)},
            lambda params: jax.tree_util.tree_map_with_path(label, params))
        return nnx.Optimizer(self, tx, wrt=nnx.Param)
```

*（把 `base_width` 设为 $8192$ 时，`MuMLP` 在最大宽度 $n = 8{,}192$ 上与 `MLP` 完全相同，从而可以直接与上面的 SP 扫描比较；在生产中，`base_width` 设为小代理模型的宽度，$m > 1$ 用来放大到目标模型。）*

### 坐标检查与学习率迁移
:label:`subsec_scaling-coord-check`

在启动扫描之前验证 $\mu\text{P}$ 实现，**坐标检查** :cite:`Yang.Hu.Babuschkin.ea.2022,Dey.Anthony.Hestness.2024` 在宽度 $n \in \{128, 256, \ldots, 8192\}$ 上各取一个 Adam 步，并通过 `activations` 与 `coord_check` 测量每层的平均绝对激活 $\overline{|h_\ell|}$：

```{.python .input #scaling-the-coordinate-check-1}
%%tab pytorch
def activations(model, Xb):
    with torch.inference_mode():
        h1 = F.relu(model.fc_in(Xb))
        h2 = F.relu(model.fc_h1(h1))
        h3 = F.relu(model.fc_h2(h2))
        return [float(h.abs().mean()) for h in (h1, h2, h3, model(Xb))]

def coord_check(arch, widths, lr, seed, num_steps=1):
    Xb, Yb = X[:256], Y[:256]
    sizes = []
    for width in widths:
        torch.manual_seed(seed)
        model = arch(width).to(device)
        optimizer = model.configure_adam(lr)
        for _ in range(num_steps):
            train_step(model, optimizer, Xb, Yb)
        sizes.append(activations(model, Xb))
    return list(zip(*sizes))
```

```{.python .input #scaling-the-coordinate-check-1}
%%tab jax
def activations(model, Xb):
    h1 = nnx.relu(model.fc_in(Xb))
    h2 = nnx.relu(model.fc_h1(h1))
    h3 = nnx.relu(model.fc_h2(h2))
    return [float(jnp.abs(h).mean()) for h in (h1, h2, h3, model(Xb))]

def coord_check(arch, widths, lr, seed, num_steps=1):
    Xb, Yb = X[:256], Y[:256]
    sizes = []
    for width in widths:
        model = arch(width, rngs=nnx.Rngs(seed))
        optimizer = model.configure_adam(lr)
        for _ in range(num_steps):
            train_step(model, optimizer, Xb, Yb)
        sizes.append(activations(model, Xb))
    return list(zip(*sizes))
```

在标准参数化的 `MLP` 上运行 `coord_check`，在七个宽度 $n \in \{128, 256, \ldots, 8192\}$、宽度 $128$ 的最优学习率 `lr_128` 下，会看到激活随宽度严重膨胀：

```{.python .input #scaling-the-coordinate-check-2}
%%tab pytorch, jax
check_widths = [128 * 2 ** k for k in range(7)]  # 128 to 8,192
lr_128 = lrs[sp_loss[128].mean(1).argmin()]  # SP's best rate at width 128
sp_acts = coord_check(MLP, check_widths, lr_128, seeds[0])
d2l.plot(check_widths, list(sp_acts), 'width', 'mean |activation|',
         xscale='log', yscale='log', ylim=[0.05, 1000],
         legend=['layer 1', 'layer 2', 'layer 3', 'logits'])
```

在基础宽度学习率 `lr_base` 下对 `MuMLP` 运行完全相同的单步 `coord_check`，确认 $\mu\text{P}$ 使三个隐藏层与输出 logits 在所有宽度上保持不变：

```{.python .input #scaling-the-coordinate-check-3}
%%tab pytorch, jax
lr_base = lrs[sp_loss[8192].mean(1).argmin()]  # Best at the base width
mup_acts = coord_check(MuMLP, check_widths, lr_base, seeds[0])
d2l.plot(check_widths, list(mup_acts), 'width', 'mean |activation|',
         xscale='log', yscale='log', ylim=[0.05, 1000],
         legend=['layer 1', 'layer 2', 'layer 3', 'logits'])
```

在 SP（`MLP`）下，第 $2$ 层、第 $3$ 层与输出 logits 在最宽宽度处逼近 $O(n)$、$O(n^2)$ 与 $O(n^3)$ 的增长（单步之后 logits 从宽度 $128$ 到宽度 $8{,}192$ 上升约 $1{,}000\times$）。在 $\mu\text{P}$（`MuMLP`）下，每层的激活与 logit 尺度在全部七个宽度上都保持平坦。

在 $\mu\text{P}$ 下重做 $400$ 步的学习率扫描，确认最优学习率在整段 $64\times$ 宽度范围内对齐：

```{.python .input #scaling-learning-rate-transfer}
%%tab pytorch, jax
mup_loss = sweep(MuMLP, widths[:-1], lrs, seeds)
mup_loss[widths[-1]] = sp_loss[widths[-1]]  # At the base width muP is SP
print_optimum(mup_loss, lrs)
plot_sweep(mup_loss, lrs)
```

最后，我们比较在两种方案下于宽度 $8{,}192$ 达到的训练损失：把在狭窄的宽度-$128$ 代理上调好的学习率迁移过去，与直接在宽度 $8{,}192$ 下调参，在 SP 与 $\mu\text{P}$ 下各做一遍：

```{.python .input #scaling-learning-rate-transfer-1}
%%tab pytorch, jax
for name, loss in (('SP', sp_loss), ('muP', mup_loss)):
    mean = {w: l.mean(1) for w, l in loss.items()}
    print(f'{name:3s} best loss per width:',
          '  '.join(f'{m.min():.3f}' for m in mean.values()))
    small, wide = widths[0], widths[-1]
    tuned, own = mean[small].argmin(), mean[wide].argmin()
    for label, i in ((f'the width-{small} lr', tuned), ('its own lr', own)):
        runs = '  '.join(f'{v:.3f}' for v in loss[wide][i])
        print(f'    width {wide} at {label:16s} {mean[wide][i]:.3f}'
              f'  (seeds {runs})')
```

在 $\mu\text{P}$ 下，$\eta^\star(n)$ 的对数–对数斜率从 SP 下的 $-0.7$ 或更陡坍缩到接近零（在 $64\times$ 宽度范围内最优值至多移动一个网格点）：把在宽度 $128$ 调好的学习率直接迁到宽度 $8{,}192$，只带来 $\le 0.003$ nats 的次优性（远低于种子噪声），而 SP 下的惩罚是 $0.10\text{--}0.15$ nats。

## 向 Transformer 与谱优化器的扩展

### Transformer 的 $\mu\text{P}$ 规则

把 $\mu\text{P}$ 应用于 `TinyLM` 这样的 Transformer（:numref:`subsec_tinylm`），模型维度为 $d$、宽度乘子 $m = d / d_{\text{base}}$，遵循完全相同的 fan-in/fan-out 分类，只额外增加一条针对 attention logits 的规则（:numref:`tab_mup-transformer`）：由于训练中学到的 query 与 key 向量会相互对齐，它们在头维度 $d_k \propto d$ 上的点积 $\mathbf{q}^\top\mathbf{k}$ 按 $O(d_k)$ 增长，因此 attention 需要按 $1/d_k$ 缩放（相对于标准的 $1/\sqrt{d_k}$ 缩放，多出一个 $1/\sqrt{m}$ 的因子 :cite:`Yang.Hu.Babuschkin.ea.2022`）。

Transformer 在 Adam 下（$m = d/d_{\textrm{base}}$）的最大更新参数化（$\mu\text{P}$）规则。
:label:`tab_mup-transformer`

| 组件 | 缩放原因 | $\mu\text{P}$ 规则 |
|:--|:--|:--|
| 嵌入、一维偏置、LayerNorm 的缩放/平移 | 固定 fan-in（查表或逐元素） | 学习率 $\eta$ |
| 内部块矩阵（`qkv`, `proj`, `mlp1`, `mlp2`） | fan-in 与 fan-out 都 $\propto d$ | 学习率 $\eta/m$，初始方差 $1/\text{fan-in}$ |
| 输出读取层 `head` | fan-in $\propto d$，词表大小 $V$ 固定 | 初始方差 $1/d_{\text{base}}$，logits $\times 1/m$，学习率 $\eta$ |
| attention 点积分数 | 对齐的 $d_k$ 维向量内积 | 分数按 $1/d_k$ 缩放（多一个因子 $1/\sqrt{m}$） |
| 残差分支（当深度 $L$ 也增长时） | $L$ 个分支输出在残差流中相加 | 每个分支乘以 $L_{\text{base}}/L$ (:numref:`subsec_scaling-depth`) |

### 谱缩放条件与 Muon

正如 :citet:`Yang.Simon.Bernstein.2023` 所展示的，所有 $\mu\text{P}$ 规则都可以统一到单一的算子范数原理之下：对一个把 $\|\mathbf{h}\|_2 = \Theta(\sqrt{d_{\text{in}}})$ 的 $\mathbf{h} \in \mathbb{R}^{d_{\text{in}}}$ 映射为 $\|\mathbf{z}\|_2 = \Theta(\sqrt{d_{\text{out}}})$ 的 $\mathbf{z} \in \mathbb{R}^{d_{\text{out}}}$ 的层，要保持逐元素的激活与更新为 $\Theta(1)$，权重矩阵 $\mathbf{W}$ 及其更新 $\Delta\mathbf{W}$ 的谱范数都必须满足

$$
\|\Delta\mathbf{W}\|_2 = \Theta\!\left(\sqrt{\frac{d_{\textrm{out}}}{d_{\textrm{in}}}}\right).
$$
:eqlabel:`eq_spectral_condition`

对于一个 $n \times n$ 的隐藏矩阵，:eqref:`eq_spectral_condition` 要求 $\|\Delta\mathbf{W}\|_2 = \Theta(1)$。在 Adam 下，一个秩 $1$ 的符号更新有 $\|\Delta\mathbf{W}\|_2 = \Theta(\eta n)$，因此需要 $\eta \propto 1/n$。在 Muon（:numref:`sec_muon`）下，正交化的更新 $\mathrm{NS}_5(\cdot)$ 按构造就有单位谱范数；若按 $\sqrt{d_{\text{out}}/d_{\text{in}}}$ 缩放 :cite:`Bernstein.2025`，其学习率可以直接跨宽度迁移而无需 $1/m$ 修正（而 :numref:`sec_muon` 中与 AdamW 匹配的因子 $0.2\sqrt{\max(d_{\text{out}}, d_{\text{in}})}$ 的谱范数为 $\Theta(\eta\sqrt{n})$，因此按 $\eta \propto 1/\sqrt{n}$ 缩放；练习 :exref:`ex_scaling-spectral`）。

### 深度、权重衰减与有限尺寸
:label:`subsec_scaling-depth`

到目前为止我们只改变了宽度。真正的放大还会增加层数，而在 AdamW 下，权重衰减必须跟着学习率的调整走。这两者都需要各自的规则。

先看深度。在一个由 $L$ 个残差块组成的网络中，残差流是 $L$ 个分支输出之和。如果每个分支都贡献 $\Theta(1)$，那么求和就随 $L$ 增长，一次优化器步的效果也随之增长，因为每个块都会移动输出。补救办法与 logit 乘子形式相同：把每个残差分支乘以 $(L_{\text{base}}/L)^{\alpha}$。已提出过两个指数。取 $\alpha = 1/2$ 时，分支输出像独立随机项那样相加——在初始化时它们确实如此 :cite:`Bordelon.Noci.Li.ea.2024,Yang.Yu.Zhu.ea.2024`。取 $\alpha = 1$ 时，它们像对齐项那样相加——一旦训练把它们关联起来，它们就会如此。这正是读取层取 $1/n$ 而不是 $1/\sqrt{n}$ 的论证。:citet:`Dey.Zhang.Noci.ea.2025` 发现，在 Transformer 中只有 $\alpha = 1$ 能让每个块随 $L$ 增长始终学习特征，并且学习率随后可以像跨宽度一样跨深度迁移。

再看权重衰减。在 AdamW 下，衰减时间尺度 $\tau = 1/(\eta\lambda)$ 决定了权重趋近其平衡范数的速度（:numref:`sec_adam`）。一个把某层学习率除以 $m$ 却把 $\lambda$ 留在一边的规则，会使该层的 $\tau$ 增大 $m$ 倍，于是宽模型与它调参所用的小模型的正则化程度不同。一个自洽的选择是保持 $\tau$ 不变：在 $\eta$ 被除以 $m$ 的地方把 $\lambda$ 乘以 $m$ :cite:`Wang.Aitchison.2025`。

最后，所有这些规则只在无限尺寸的极限下才精确。在实际宽度下，最优值仍会漂移一点；在我们自己的扫描中它移动了一个网格点。因此，迁移过来的学习率最好用作目标尺寸处窄扫描的中心，而不是取代一次扫描。

## 小结

在标准参数化（SP）下，单个 Adam 步会把 fan-in 为 $n$ 的隐藏层的输出改变 $\Theta(\eta n)$，导致最优学习率 $\eta^\star(n)$ 随网络变宽而下移。**最大更新参数化（$\mu\text{P}$）**把隐藏矩阵的学习率按 $1/m$ 缩放（$m = n/n_{\text{base}}$），把输出层初始化方差固定在 $1/n_{\text{base}}$ 而 logits 按 $1/m$ 缩放，并把 Transformer 的 attention 分数按 $1/d_k$ 缩放，从而实现 $\Theta(1)$ 的特征更新与跨宽度的零样本学习率迁移。单步的**坐标检查**可以验证：在一系列等比宽度上，优化器一步之后各层激活的量级保持平坦。把超参数迁移扩展到完整的放大方案，还包括随深度把残差分支按 $L_{\text{base}}/L$ 缩放，并在各层学习率变化时保持 AdamW 衰减时间尺度 $\tau = 1/(\eta\lambda)$ 不变，从而为以目标规模为中心开展窄扫描提供一个渐近锚点。

## 练习

1. [code] **用坐标检查诊断坏掉的 $\mu\text{P}$ 规则。** 在 `MuMLP` 中设 `base_width=128`，并在 `lr_128` 下用 `coord_check` 逐一测试三个故意植入的 bug：(a) 省略 $1/m$ logit 乘子，(b) 省略 $\eta/m$ 隐藏学习率缩放，(c) 把隐藏学习率按 $\eta/m^2$ 缩放。指出哪些错误会被 `coord_check` 立即抓住，以及为什么过度缩小的更新（$\eta/m^2$）需要多步损失扫描才能发现。
   :exlabel:`ex_scaling-breaking-mup`

1. [code] **参考基础宽度的影响。** 在宽度 $\{128, 512, 2048, 8192\}$ 上以 `base_width=128` 重跑 $\mu\text{P}$ 扫描，验证 $\eta^\star(n)$ 的对数–对数斜率仍接近零，并指出哪个常数比例（输入层与隐藏层的学习率之比，还是初始 logit 尺度）解释了宽度 $8{,}192$ 处的损失差异。
   :exlabel:`ex_scaling-base`

1. **跨层与跨优化器的谱范数条件。** ● 利用 :eqref:`eq_spectral_condition`，验证 :numref:`tab_mup-rules` 的 $\mu\text{P}$ 规则在秩 $1$ 的 Adam 步下，为输入层、隐藏层与输出层给出谱范数为 $\Theta(\sqrt{d_{\text{out}}/d_{\text{in}}})$ 的更新，并推导 `TinyLM` 四个块矩阵上 Muon（:numref:`sec_muon`）所需的 $\eta$ 的宽度缩放。
   :exlabel:`ex_scaling-spectral`

1. [code] **在 `TinyLM` 上实现 $\mu\text{P}$ 与坐标检查。** ● 对 `d2l.TinyLM` 应用 :numref:`tab_mup-transformer`，覆盖 `d_model` $\in \{64, 128, 256, 512, 1024\}$（`num_heads=2`, `base_width=64`），并在 $\eta = 3 \times 10^{-3}$ 下用单步坐标检查验证：所有子层输出与 logit 量级随宽度保持平坦。
   :exlabel:`ex_scaling-tinylm`

[Discussions](https://d2l.discourse.group/t/36766)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §9.9]{.kicker}

宽度参数化与 μP 缩放<br>**标准参数化漂移 · 相干的首个 Adam 步 · 最大更新参数化（μP）· 坐标检查 · 谱缩放**
:::
:::

::: {.slide title="网络加宽时，为什么代理模型的学习率失效"}
[Motivation]{.kicker}

::: {.cols .vc}
::: {.col}
- **标准参数化（SP）漂移：** 在一个狭窄的代理模型（$n = 128$, $\eta^\star \approx 3.9 \times 10^{-3}$）上调 Adam，再迁到 $64\times$ 更宽的网络（$n = 8{,}192$），会抹掉全部 $1{,}000\times$ 的参数增长带来的收益（$\approx 0.34$ 对重新调参的 $\approx 0.23$ 的损失），因为 $\eta^\star$ 下移了 $16\times$。
- **最大更新参数化（$\mu\text{P}$, Yang et al., 2022）：** 按 $m = n/n_{\text{base}}$ 缩放各层学习率与读取乘子，使 $\eta^\star$ 可以零样本跨宽度迁移。
:::

::: {.col .fig .big}
@fig:ch09-opt-mup-proxy-transfer
:::
:::
:::

::: {.slide title="网络宽度中的 fan-in 与 fan-out 增长"}
[Layer Taxonomy]{.kicker}

::: {.cols .vc}
::: {.col}
在跨越 $n \in \{128, 512, 2048, 8192\}$ 的三层隐藏层 ReLU MLP $784 \to n \to n \to n \to 10$ 中，四个线性层分属三个不同的缩放类别：

- **1. 输入层（`fc_in`, $784 \to n$）：** fan-in 固定（$784$）；只有 fan-out 随 $n$ 增长。
- **2. 隐藏层（`fc_h1`, `fc_h2`, $n \to n$）：** **fan-in 与 fan-out 都随 $n$ 增长**。
- **3. 输出读取层（`fc_out`, $n \to 10$）：** **fan-in 随 $n$ 增长**；fan-out 固定（$10$）。
- **标准参数化（SP）：** 把每个权重矩阵从 $\mathcal{N}(0, 1/\text{fan-in})$ 初始化，偏置置 $0$，并给所有层分配单一的全局 Adam 学习率 $\eta$。
:::

::: {.col .fig}
@-scaling-a-family-of-widths-2
:::
:::
:::

::: {.slide title="SP 下：最优学习率下移 16–32×"}
[Measuring SP Drift]{.kicker}

::: {.cols .vc}
::: {.col}
- 对宽度 $n \in \{128, 512, 2048, 8192\}$，在 $10$ 个对数间隔的学习率 $\eta \in \{2^{-14}, \ldots, 2^{-5}\}$ 上扫描 Adam，共 $400$ 步（$b = 512$，2 个种子）：
  - 随宽度 $n$ 增大 $64\times$（$128 \to 8{,}192$），U 形损失曲线稳步左移。
  - 最优学习率下降 **$16\text{--}32\times$**，对数–对数斜率为 **$-0.7$ 到 $-0.8$**。
  - 在宽度 $8{,}192$ 处，宽度-$128$ 的最优值位于曲线不稳定右壁的高处。
:::

::: {.col .fig}
@!scaling-the-sweep
:::
:::
:::

::: {.slide title="为什么初始化是 Θ(1)，而第一个 Adam 步是 Θ(ηn)"}
[Coherent vs. Incoherent Sums]{.kicker}

::: {.cols .vc}
::: {.col}
- **初始化时（不相干的随机符号 $\to \Theta(1)$）：** $W_{ij} \sim \mathcal{N}(0, 1/n)$ 与 $h_j = \Theta(1)$ 独立，故 $z_i = \sum_{j=1}^n W_{ij}h_j$ 按平方相加，$\operatorname{Var}(z_i) = \Theta(1)$。
- **一步 Adam 之后（对齐的符号 $\to \Theta(\eta n)$）：** $\Delta\mathbf{W} = -\eta\operatorname{sign}(\boldsymbol{\delta})\operatorname{sign}(\mathbf{h})^\top$ 使每个符号都与 $\mathbf{h}$ 对齐：
  $$(\Delta\mathbf{W}\,\mathbf{h})_i = -\eta\,\operatorname{sign}(\delta_i)\sum_{j=1}^n |h_j| = -\eta\,\operatorname{sign}(\delta_i)\,n\,\overline{|h|}$$
:::

::: {.col .fig}
@fig:ch09-opt-mup-coherent-sum
:::
:::
:::

::: {.slide title="fan-in 法则：一个 Adam 步使输出偏移 Θ(ηn)"}
[Quantitative Scaling Breakdown]{.kicker}

由于全部 $n$ 项 $|h_j| > 0$ 同号相加，相对于初始的 $\Theta(1)$ 尺度，单个 Adam 步会把隐藏单元的预激活改变 $\Theta(\eta n)$：

| 隐藏宽度 $n$ | `fc_h1`、`fc_h2`、`fc_out` 的 fan-in | $\eta = 2^{-8} \approx 0.0039$ 时的首步特征偏移 $\eta n$ | 固定 $\eta = 0.0039$ 时的状态 |
| :--- | :---: | :---: | :--- |
| **$n = 128$** | $128$ | $0.50\times$ 激活尺度 | 稳定的特征细化 |
| **$n = 512$** | $512$ | $2.00\times$ 激活尺度 | 中等偏大的步长 |
| **$n = 2{,}048$** | $2{,}048$ | $8.00\times$ 激活尺度 | 越过初始表示 |
| **$n = 8{,}192$** | $8{,}192$ | **$32.0\times$ 激活尺度** | **灾难性的层膨胀** |

::: {.d2l-note .rule}
**为什么隐藏层学习率必须按 $1/n$ 缩放：** 要使 $(\Delta\mathbf{W}\,\mathbf{h})_i = \Theta(1)$ 在所有宽度上不变，必须把每个 fan-in 为 $n$ 的隐藏矩阵的 Adam 学习率按 **$\eta_{\text{hidden}} \propto 1/n$** 缩放（对数–对数斜率 $-1$）。
:::
:::

::: {.slide title="Adam 的最大更新参数化（μP）规则"}
[Three Per-Layer Rules]{.kicker}

::: {.cols .vc}
::: {.col}
- 相对于基础宽度 $n_{\text{base}}$、宽度乘子 $m = n / n_{\text{base}}$，$\mu\text{P}$（Yang et al., 2022）在 $m \to \infty$ 时保持每层的激活与更新为 $\Theta(1)$：
  - **1. 输入权重与一维偏置：** 初始方差 $1/\text{fan-in}$，Adam 学习率 $\eta$。
  - **2. 隐藏矩阵（$n \times n$）：** 初始方差 $1/n$，缩放后的 Adam 学习率 **$\eta / m$**。
  - **3. 输出读取层（$n \to d_{\text{out}}$）：** 初始方差 **$1/n_{\text{base}}$**，Adam 学习率 $\eta$，前向乘子 **$1/m$**。
:::

::: {.col .fig .big}
@fig:ch09-opt-mup-three-rules
:::
:::
:::

::: {.slide title="为什么输出层必须按 1/n 平均，以及基础宽度"}
[Output Scaling & Reference Anchor]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 读取层权重更新 $\frac{1}{m}\Delta\mathbf{W}_{\text{out}}\,\mathbf{h}$：** 对 $n$ 个同号项求和；把 logits 除以 $m = n/n_{\text{base}}$，即可在学习率 $\eta$ 下保持 logit 更新为 $\Theta(1)$。
- **2. 输入特征更新 $\frac{1}{m}\mathbf{W}_{\text{out}}\,\Delta\mathbf{h}$：** 对齐后的 $\Delta\mathbf{h}$ 对 $|\frac{1}{m}W_{\text{out},ij}|$ 大小的 $n$ 项求和；把未缩放的初始化方差保持在 $1/n_{\text{base}}$，使有效权重为 $O(1/n)$，从而和保持 $\Theta(1)$。
- **基础宽度 $n_{\text{base}}$：** 在 $n = n_{\text{base}}$（$m = 1$）处，$\mu\text{P}$ 与 SP 完全一致。
:::

::: {.col .fig .big}
@fig:ch09-opt-mup-output-layer
:::
:::
:::

::: {.slide title="用 15 行代码实现 μP"}
[Subclassing Standard Parametrization]{.kicker}

::: {.cols .vc}
::: {.col}
- 设 `base_width=8192`（在 $n = 8{,}192$ 处 $m = 1$），使 `MuMLP` 在最宽网络上与 `MLP` 完全相同，于是两次扫描共享 $n = 8{,}192$ 处完全相同的锚点：
  - **规则 3（`__init__`）：** 把 `fc_out` 的权重（按 std $1/\sqrt{n}$ 初始化）乘以 $\sqrt{m} = \sqrt{n / n_{\text{base}}}$，使方差变为 $\frac{1}{n} \cdot \frac{n}{n_{\text{base}}} = \frac{1}{n_{\text{base}}}$。
  - **规则 3（`forward`）：** 把进入 `fc_out` 的特征除以 $m$。
  - **规则 2（`configure_adam`）：** 把隐藏矩阵学习率设为 `lr / self.m`。
:::

::: {.col .fig}
@-scaling-the-rules
:::
:::
:::

::: {.slide title="单步坐标检查：SP 膨胀为 O(n³)"}
[Verifying Scaling Before Training]{.kicker}

::: {.cols .vc}
::: {.col}
- **坐标检查**（Yang et al., 2022）在宽度 $n \in \{128, 256, \ldots, 8192\}$ 上对单个小批量取 **1 个 Adam 步**，并绘制每层的平均绝对激活 $\overline{|h_\ell|}$。
- **在标准参数化（`MLP`）下：**
  - **第 1 层（`fc_in`, fan-in $784$）：** 在所有宽度上平坦（$\Theta(1)$）。
  - **第 2 层（`fc_h1`, fan-in $n$）：** 随宽度线性增长，为 **$O(n)$**（斜率 $+1$）。
  - **第 3 层（`fc_h2`）：** 把第 2 层的输入膨胀与其自身的 $O(n)$ 更新叠加，增长为 **$O(n^2)$**（斜率 $+2$）。
  - **输出 logits（`fc_out`）：** 在宽度范围内上升约 $1{,}000\times$，在最宽宽度处逼近 **$O(n^3)$**（斜率 $+3$）。
:::

::: {.col .fig}
@!scaling-the-coordinate-check-2
:::
:::
:::

::: {.slide title="μP 下，每层的坐标检查都平坦"}
[Width-Invariant Feature Updates]{.kicker}

::: {.cols .vc}
::: {.col}
- 在 $n \in \{128, 256, \ldots, 8192\}$ 上对 `MuMLP` 运行完全相同的单步坐标检查，产生 **四条完全平坦的曲线**（每个层、每个宽度都是 $\Theta(1)$）。
- **要记住的诊断不对称：**
  - 坐标检查上曲线上升，会立即**定罪**一个坏掉的 $\mu\text{P}$ 实现（例如忘记 $1/m$ logit 尺度或 $\eta/m$ 隐藏学习率）。
  - 曲线平坦排除了*爆炸*的更新（$\gg \Theta(1)$），但过度缩小的学习率（如 $\eta/m^2$）在一步之后同样看起来平坦，因为权重几乎没有离开初始化。
:::

::: {.col .fig}
@!scaling-the-coordinate-check-3
:::
:::
:::

::: {.slide title="μP 下跨宽度的零样本学习率迁移"}
[Aligned Optima Across a 64× Width Range]{.kicker}

::: {.cols .vc}
::: {.col}
- 在 $\mu\text{P}$ 下，对 $n \in \{128, 512, 2048, 8192\}$ 重做 $400$ 步的学习率扫描：
  - U 形曲线在整段 $64\times$ 宽度范围（135K 到 141M 参数）上**竖直对齐**。
  - $\eta^\star(n)$ 的对数–对数斜率从 SP 下的约 $-0.7$ 坍缩为**接近零**，至多约 $0.2$（最优值在每个宽度上保持在 $2.4 \times 10^{-4}$ 或一个网格点之内）。
  - 更宽的网络在完全相同的共享学习率下取得严格更低的训练损失。
:::

::: {.col .fig}
@!scaling-learning-rate-transfer
:::
:::
:::

::: {.slide title="迁移代价的量化：SP 对 μP"}
[Cost of Proxy-to-Target Transfer]{.kicker}

- 当我们用在小 $1{,}000\times$ 的宽度-$128$ 代理上调好的学习率，而不是在宽度 $8{,}192$ 处重新调参时，在宽度 $8{,}192$ 处要付出多少损失？
  - **在 SP 下：** 损失 **$0.09\text{--}0.15$ nats**（$\approx 0.34$ 对 $\approx 0.23$），不比狭窄的宽度-$128$ 代理本身更好。
  - **在 $\mu\text{P}$ 下：** 损失 **$\le 0.003$ nats**（两种方式都是 $\approx 0.23$），与种子噪声完全无法区分。
- 还要注意：在 $\mu\text{P}$ 下，较窄的代理网络会在 $\eta^\star$ 的右侧更早上升（当 $\eta = \sqrt{n}/n_{\text{base}}$ 时，步长 $\eta/m$ 达到初始权重大小 $1/\sqrt{n}$），因此在狭窄代理上稳定的速率，保证在宽目标上也是稳定的。

@!scaling-learning-rate-transfer-1
:::

::: {.slide title="把 μP 扩展到 Transformer：1/d_k 的 attention 规则"}
[Transformer Parameterization]{.kicker}

::: {.cols .vc}
::: {.col}
- **嵌入与一维范数/偏置（fan-in $= 1$）：** 标准初始化，完整的 AdamW 学习率 $\eta$。
- **内部二维矩阵（`qkv`, `proj`, `mlp`）：** 初始方差 $1/\text{fan-in}$，缩放后的 AdamW 学习率 **$\eta / m$**（$m = d/d_{\text{base}}$）。
- **读取层 `head`（$d \to V$）：** 初始方差 $1/d_{\text{base}}$，前向 logits **$\times 1/m$**，学习率 $\eta$。
- **attention 分数（对 $d_k \propto d$ 的 $\mathbf{q}^\top\mathbf{k}$）：** 按 **$1/d_k$** 而非 $1/\sqrt{d_k}$ 缩放，因为对齐的更新 $\Delta\mathbf{q}, \Delta\mathbf{k}$ 把 $d_k$ 个相干乘积求和（$\Theta(d_k)$）。
:::

::: {.col .fig .big}
@fig:ch09-opt-mup-transformer-rules
:::
:::
:::

::: {.slide title="谱条件：||ΔW||₂ = Θ(√(d_out/d_in))"}
[Operator-Norm Unification]{.kicker}

::: {.cols .vc}
::: {.col}
- **普适的谱条件（Yang, Simon & Bernstein, 2023）：** 保持激活 $\mathbf{h} \in \mathbb{R}^{d_{\text{in}}}$ 与 $\mathbf{z} = \mathbf{W}\mathbf{h} \in \mathbb{R}^{d_{\text{out}}}$ 逐元素为 $\Theta(1)$，要求：
  $$\|\mathbf{W}\|_2 = \Theta\!\left(\sqrt{\frac{d_{\text{out}}}{d_{\text{in}}}}\right), \quad \|\Delta\mathbf{W}\|_2 = \Theta\!\left(\sqrt{\frac{d_{\text{out}}}{d_{\text{in}}}}\right)$$
- **Adam 的第 1 步是秩 1 的符号外积：** $\|\Delta\mathbf{W}\|_2 = \eta\|\mathbf{s}\|_2\|\mathbf{t}\|_2 = \Theta(\eta\sqrt{d_{\text{out}}d_{\text{in}}})$，当且仅当 **$\eta \propto 1/d_{\text{in}}$** 时匹配 $\Theta(\sqrt{d_{\text{out}}/d_{\text{in}}})$。
:::

::: {.col .fig}
@fig:ch09-opt-mup-spectral-condition
:::
:::
:::

::: {.slide title="谱优化器的宽度缩放（Muon 对 AdamW）"}
[Comparing Update Spectral Norms]{.kicker}

::: {.cols .vc}
::: {.col}
- 对一个 $n \times n$ 隐藏矩阵，要求 $\|\Delta\mathbf{W}\|_2 = \Theta(\sqrt{n/n}) = \Theta(1)$ 决定了 $\eta$ 如何随宽度 $n$ 缩放：
  - **AdamW：** $\|\Delta\mathbf{W}\|_2 = \Theta(\eta n) \implies$ **$\eta \propto 1/n$**（$\eta/m$）。
  - **Muon（$0.2\sqrt{n}\,\mathrm{NS}_5$）：** $\|\Delta\mathbf{W}\|_2 = \Theta(\eta\sqrt{n}) \implies$ **$\eta \propto 1/\sqrt{n}$**（$\eta/\sqrt{m}$）。
  - **谱缩放的 Muon（$\sqrt{d_{\text{out}}/d_{\text{in}}}\,\mathrm{NS}_5$）：** $\|\Delta\mathbf{W}\|_2 = \Theta(\eta) \implies$ **$\eta = \Theta(1)$**（无任何 $1/m$ 因子即可迁移）。
:::

::: {.col .fig .big}
@fig:ch09-opt-mup-muon-vs-adam
:::
:::
:::

::: {.slide title="概念检查：相干求和、坐标检查与 μP"}
[Check Your Understanding]{.kicker}

用三道具体问题检验你对宽度参数化的掌握：

1. **SP 下加倍宽度：** 如果在固定 Adam 学习率 $\eta$ 下把 MLP 的隐藏宽度 $n$ 加倍，第一个 Adam 步改变 (a) 输入矩阵 `fc_in`（$784 \to n$）、(b) 隐藏矩阵 `fc_h1`（$n \to n$）和 (c) 读取矩阵 `fc_out`（$n \to 10$）的输出的倍数各是多少？
2. **读懂一个坏掉的坐标检查：** 你按 $m = n/n_{\text{base}} \ge 1$ 实现了 $\mu\text{P}$，记得把隐藏矩阵学习率设为 $\eta/m$，却忘了把输出 logits 除以 $m$。单步坐标检查的 4 条曲线会是什么样子？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 第 1 步使某层输出偏移 $\Theta(\eta \cdot \text{fan-in})$：(a) `fc_in` 的 fan-in 固定为 $784 \to$ **$1\times$（不变）**；(b) `fc_h1` 与 (c) `fc_out` 的 fan-in 都是 $n \to$ **偏移大 $2\times$**。
2. 第 $1$、$2$、$3$ 层（`h1`, `h2`, `h3`）将**完全平坦（$\Theta(1)$）**，而**输出 logit 曲线将随宽度线性增长为 $O(n)$（斜率 $+1$）**，因为 $\Delta\mathbf{W}_{\text{out}}\,\mathbf{h}$ 把 $n$ 个对齐项求和却缺少 $1/m$ 的除数。
:::
:::

::: {.slide title="概念检查：随宽度缩放隐藏层学习率"}
[Check Your Understanding]{.kicker}

3. **从 $n = 128$ 把学习率缩到 $n = 2{,}048$（$m = 16$）：** 在 (a) 带 $\mu\text{P}$ 的 Adam、(b) 带 $0.2\sqrt{\max(m,n)}$ 因子的 Muon、(c) 带 $\sqrt{d_{\text{out}}/d_{\text{in}}}$ 因子的 Muon 之下，把宽度加宽 $16\times$ 时，隐藏矩阵的学习率必须除以多少倍？

::: {.d2l-note .fragment .fade-up}
**答案：**

3. 对 $16\times$ 加宽（$m = 16$）：(a) Adam $\mu\text{P}$ 除以 **$m = 16\times$**；(b) AdamW 缩放的 Muon 除以 **$\sqrt{m} = 4\times$**；(c) 算子缩放的 Muon 除以 **$1\times$（不变）**。
:::
:::

::: {.slide title="小结：宽度参数化与 μP 缩放"}
[Key Takeaways]{.kicker}

| 概念 / 规则 | 数学机制 | 随宽度 $n$ 的缩放行为（$m = n/n_{\text{base}}$） | 实际工程作用 |
| :--- | :--- | :--- | :--- |
| **SP 的首步漂移** | $(\Delta\mathbf{W}\,\mathbf{h})_i = -\eta\operatorname{sign}(\delta_i)\,n\,\overline{|h|}$ | $n$ 个对齐符号的相干和增长为 $\Theta(\eta n)$ | 使 $\eta^\star(n)$ 从 $n=128 \to 8{,}192$ 下移 $16\text{--}32\times$ |
| **$\mu\text{P}$ 的隐藏层规则** | 初始方差 $1/n$，Adam 学习率 $\eta / m$ | $(\eta/m)\,n\,\overline{|h|} = \eta\,n_{\text{base}}\,\overline{|h|} = \Theta(1)$ | 抵消内部 $n \times n$ 矩阵上的 $O(n)$ fan-in 求和 |
| **$\mu\text{P}$ 的输出层规则** | 初始方差 $1/n_{\text{base}}$，前向 logits $\times 1/m$，学习率 $\eta$ | 有效权重与更新按 $O(1/n)$ 缩放 | 使 $\Delta\mathbf{W}_{\text{out}}\mathbf{h}$ 与 $\mathbf{W}_{\text{out}}\Delta\mathbf{h}$ 都保持 $\Theta(1)$ |
| **单步坐标检查** | 一步后绘制 $\overline{|h_\ell|}$ 对 $n \in \{128, \ldots, 8192\}$ | SP 膨胀为 $O(n), O(n^2), O(n^3)$；$\mu\text{P}$ 平坦 | 在训练前数秒抓住缺失的 $\mu\text{P}$ 乘子 |
| **谱条件** | $\|\Delta\mathbf{W}\|_2 = \Theta(\sqrt{d_{\text{out}}/d_{\text{in}}})$ | 统一 Adam（$\eta \propto 1/n$）与 Muon（$\eta \propto 1/\sqrt{n}$ 或 $1$） | 实现从小代理模型的零样本超参数迁移 |
:::

