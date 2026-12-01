# 选择性状态空间模型
:label:`sec_mamba`

:numref:`sec_ssm` 的 S4D 层对滞后 $k$ 处的每个词元一视同仁：$k$ 步之前的输入以固定的卷积权重 $K_k$ 贡献给当前输出，无论该输入是一段话的关键名词还是一个逗号。自然语言需要*基于内容的选择*：大多数词元可以迅速丢弃，而少数关键词元必须被强力写入，并在随句子而变的、跨越数百步的位置上保持。一个状态空间模型能否逐词元地决定保留什么、保留多久？

先前各节的两种模型各自握有一半答案：

- `MinGRU`（:numref:`sec_linear-recurrence`）由当前输入词元计算其衰减门，因此它可以保留一个词元而覆盖下一个，但它的门初始半衰期只有一步，且每个通道只持有一个标量状态。
- `S4D`（:numref:`sec_ssm`）在每个通道的 $N$ 个状态上，初始半衰期从 $1$ 步跨越到 $\sim 700$ 步，但它的动力学是时不变的。

*选择性*状态空间模型由 :citet:`Gu.Dao.2023` 随 Mamba 架构一同提出，它把两者统一起来：离散化 SSM 的步长 $\Delta_t$，连同写入向量 $\mathbf{B}_t$ 与读出向量 $\mathbf{C}_t$，都成为当前输入 $\mathbf{x}_t$ 的函数。令 $\Delta_t \to 0$ 会冻结状态，忽略无信息量的填充词元；令 $\Delta_t$ 取大值则写入显著词元，并衰减状态此前保存的内容。由于动力学现在逐步变化，FFT 卷积不再适用，但 :numref:`sec_linear-recurrence` 的并行结合扫描仍能以 $O(\log_2 T)$ 轮训练该层。下文我们在选择性复制上基准测试 `S4D` 与 `MinGRU`，说明单状态选择性 SSM 在数学上等价于一个 `MinGRU` 门，用内存高效的自定义反向扫描（`adjoint_scan`）构建 `SelectiveSSM` 与 `Mamba`，考察训练好的 Mamba 层如何填充其状态，并在字节级 WikiText-103 上评估它。

```{.python .input #mamba-selective-state-space-models}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #mamba-selective-state-space-models}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 选择性复制

:citet:`Gu.Dao.2023` 的人工*选择性复制*基准隔离了依赖内容的保持能力（:numref:`fig_selective_copy`）。在我们的设定中，一个序列由 $1{,}024$ 个填充词元（`0`）组成，其中在*随机*位置插入 $4$ 个标记符号（从词元 `2..9` 中均匀抽取），序列末尾再加 $4$ 个查询词元（`1`）。在第 $j$ 个查询词元处，模型必须按顺序输出第 $j$ 个标记符号（随机猜测的准确率为 $1/8 = 0.125$）。由于符号位置随序列随机变化，任何只按滞后 $T - s$ 给输入加权的时不变滤波器都必然失败。

![选择性复制任务。几个标记符号（彩色）散布在填充词元（灰色）之间，其位置随序列而变；在查询词元处，模型必须按顺序输出这些符号。](../img/mdl-modernrnn-selective-copy.svg)
:label:`fig_selective_copy`

```{.python .input #mamba-selective-copying-1}
%%tab pytorch
def copy_batch(batch_size, num_fillers=1024, num_marked=4, num_symbols=8,
               device=None):
    """Symbols at random positions among fillers, then query tokens."""
    X = torch.zeros(batch_size, num_fillers + num_marked, dtype=torch.long,
                    device=device)
    X[:, num_fillers:] = 1  # Query tokens
    Y = torch.randint(2, 2 + num_symbols, (batch_size, num_marked),
                      device=device)
    positions = torch.rand(batch_size, num_fillers, device=device).argsort(1)
    X.scatter_(1, positions[:, :num_marked].sort(1).values, Y)
    return X, Y

X, Y = copy_batch(2, num_fillers=12)
print(X, Y, sep='\n')
```

```{.python .input #mamba-selective-copying-1}
%%tab jax
def copy_batch(key, batch_size, num_fillers=1024, num_marked=4,
               num_symbols=8):
    """Symbols at random positions among fillers, then query tokens."""
    key_y, key_p = jax.random.split(key)
    Y = jax.random.randint(key_y, (batch_size, num_marked), 2, 2 + num_symbols)
    positions = jnp.argsort(
        jax.random.uniform(key_p, (batch_size, num_fillers)), 1)
    X = jnp.zeros((batch_size, num_fillers + num_marked), dtype=jnp.int32)
    X = X.at[:, num_fillers:].set(1)  # Query tokens
    rows = jnp.arange(batch_size)[:, None]
    X = X.at[rows, jnp.sort(positions[:, :num_marked], 1)].set(Y)
    return X, Y

X, Y = copy_batch(d2l.get_key(), 2, num_fillers=12)
print(X, Y, sep='\n')
```

为在选择性复制上评估模型，`train_copy` 用 `d2l.train_queries` 训练一个网络 1,500 步 Adam（`lr=3e-3`，批大小 64），并在 1,024 条全新的测试序列上评估查询准确率：

```{.python .input #mamba-selective-copying-2}
%%tab pytorch
torch.set_float32_matmul_precision('high')  # fp32 matmuls may use tf32

def train_copy(model):
    """Train for 1,500 steps on fresh batches of selective copying; return
    the test accuracy."""
    num_steps = 1500
    device = d2l.try_gpu()
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    d2l.train_queries(model, lambda step: copy_batch(64, device=device),
                      num_steps, optimizer)
    X, Y = copy_batch(1024, device=device)
    return float(torch.stack([d2l.query_accuracy(model, X_i, Y_i)  # In parts
                              for X_i, Y_i in zip(X.split(128), Y.split(128))
                              ]).mean())
```

```{.python .input #mamba-selective-copying-2}
%%tab jax
def train_copy(model):
    """Train for 1,500 steps on fresh batches of selective copying; return
    the test accuracy."""
    num_steps = 1500
    optimizer = nnx.Optimizer(model, optax.chain(
        optax.clip_by_global_norm(1.0), optax.adam(3e-3)), wrt=nnx.Param)
    key = d2l.get_key()  # New data every run
    d2l.train_queries(model, lambda step: copy_batch(
        jax.random.fold_in(key, step), 64), num_steps, optimizer)
    X, Y = copy_batch(jax.random.fold_in(key, num_steps), 1024)
    return float(jnp.stack([d2l.query_accuracy(model, X[i:i + 128],  # In parts
                                               Y[i:i + 128])
                            for i in range(0, 1024, 128)]).mean())
```

包装函数 `copy_runs` 训练一个架构的 `num_runs=2` 个独立种子，打印其参数量与测试准确率，并返回训练好的模型：

```{.python .input #mamba-selective-copying-4}
%%tab pytorch, jax
def copy_runs(name, make_model, num_runs=2):
    """Train num_runs fresh models; print their accuracies; return them."""
    models = [make_model() for _ in range(num_runs)]
    accuracies = [train_copy(model) for model in models]
    print(f'{name:20s} {d2l.num_params(models[0]):6,} parameters, accuracy '
          + ', '.join(f'{acc:.2f}' for acc in accuracies))
    return models
```

我们首先在宽度 $d = 48$ 上，以时不变的 `d2l.S4D` 对输入选择性的 `d2l.MinGRU` 作为序列混合器，基准测试两个两块的 `d2l.SeqLM` 模型：

```{.python .input #mamba-selective-copying-3}
%%tab pytorch
models = {}
for name, mixer in (('S4D', lambda: d2l.S4D(48)),
                    ('minGRU', lambda: d2l.MinGRU(48, 48))):
    models[name] = copy_runs(name, lambda: d2l.SeqLM(
        10, 48, [mixer() for _ in range(2)]))
```

```{.python .input #mamba-selective-copying-3}
%%tab jax
rngs = nnx.Rngs(d2l.get_key())
models = {}
for name, mixer in (('S4D', lambda: d2l.S4D(48, rngs=rngs)),
                    ('minGRU', lambda: d2l.MinGRU(48, 48, rngs=rngs))):
    models[name] = copy_runs(name, lambda: d2l.SeqLM(
        10, 48, [mixer() for _ in range(2)], rngs=rngs))
```

正如预期，时不变的 `S4D` 停留在随机水平附近（$\le 0.20$），而输入选择性的 `minGRU` 达到约 $0.75$ 到 $0.95$ 之间，具体取决于运行。注意 `minGRU` 在这里为何能成功，尽管它以一步的门半衰期起步（在 :numref:`sec_ssm` 的 1,000 步固定延迟回忆中它失败了）：在选择性复制中，标记符号偶尔会落在查询附近，提供短程梯度，逐步教会门在更长的填充跨度上保持符号（练习 :exref:`ex_mamba-short-memories`）。

## 选择性动力学

### 依赖输入的步长
:label:`subsec_selective-dynamics`

我们分两步构建选择性 SSM。首先考虑在零阶保持（:numref:`subsec_zoh`）下、速率 $\lambda = -1$ 的单个通道与单个状态（$N = 1$）：$h_t = e^{-\Delta} h_{t-1} + (1 - e^{-\Delta}) x_t$。与其把 $\Delta$ 视为固定参数，不如从当前词元的线性投影 $s_t = \mathbf{w}^\top \mathbf{x}_t + b$ 计算 $\Delta_t = \textrm{softplus}(s_t) = \log(1 + e^{s_t}) > 0$。对 $-\Delta_t$ 取指数得到一个精确的代数恒等式：

$$
e^{-\Delta_t} = e^{-\log(1 + e^{s_t})} = \frac{1}{1 + e^{s_t}} = \sigma(-s_t).
$$
:eqlabel:`eq_step-gate`

令 $z_t = \sigma(-s_t)$ 就把 ZOH 更新变成 $h_t = z_t h_{t-1} + (1 - z_t) x_t$，即 `MinGRU` 的精确凸组合（:numref:`subsec_mingru`，:citet:`Gu.Dao.2023` 的定理 1）。当一个填充词元产生 $s_t = -4.6$ 时，$\Delta_t \approx 0.01$、$z_t = 0.99$（保留状态的 $99\%$，半衰期 69 步）；当一个标记符号产生 $s_t = 2$ 时，$\Delta_t \approx 2.1$、$z_t \approx 0.12$（用新符号覆盖状态）。通过 $\Delta_t = \textrm{softplus}(s_t)$ 来参数化门还让 S4D 的多时间尺度初始化变得直接：选取偏置 $b$ 使 $\textrm{softplus}(b) \in [0.001, 0.1]$，门便以 $7$ 到 $693$ 步的半衰期起步；并且关键在于，单一通道步长 $\Delta_{t,c}$ 可以同时驱动 $N$ 个具有不同速率 $\lambda_1, \ldots, \lambda_N$ 的状态。

### 写入与读出向量

现在给该层的 $H$ 个通道（Mamba 中 $H = 2d$）各配一个 $N$ 维状态向量 $\mathbf{h}_t^{(c)} \in \mathbb{R}^N$，其速率 $\boldsymbol{\lambda} = (\lambda_1, \ldots, \lambda_N)^\top$ 初始化为 $(-1, \ldots, -N)^\top$。从当前的 $H$ 维输入 $\mathbf{x}_t$ 出发，该层计算逐通道的步长 $\boldsymbol{\Delta}_t \in \mathbb{R}_+^H$，以及共享的写入方向 $\mathbf{B}_t \in \mathbb{R}^N$ 与读出方向 $\mathbf{C}_t \in \mathbb{R}^N$：

$$
\begin{aligned}
\boldsymbol{\Delta}_t &= \textrm{softplus}(\mathbf{W}_\Delta \mathbf{x}_t + \mathbf{b}_\Delta), \\
\mathbf{B}_t &= \mathbf{W}_B \mathbf{x}_t, \qquad
\mathbf{C}_t = \mathbf{W}_C \mathbf{x}_t.
\end{aligned}
$$

随后每个通道 $c \in \{1, \ldots, H\}$ 更新其 $N$ 个状态，并读出其输出：

$$
\begin{aligned}
\mathbf{h}_t^{(c)} &= e^{\Delta_{t,c} \boldsymbol{\lambda}} \odot
\mathbf{h}_{t-1}^{(c)} + \Delta_{t,c}\, x_{t,c}\, \mathbf{B}_t, \\
y_{t,c} &= \mathbf{C}_t^\top \mathbf{h}_t^{(c)} + D_c\, x_{t,c}.
\end{aligned}
$$
:eqlabel:`eq_selective_ssm`

![选择性 SSM 的一步。由 $H$ 个通道的输入 $\mathbf{x}_t$，三个投影计算步长 $\boldsymbol{\Delta}_t$（每通道一个）、写入向量 $\mathbf{B}_t$ 与读出向量 $\mathbf{C}_t$（各长 $N$）。$H \times N$ 状态的第 $c$ 行按 $e^{\Delta_{t,c}\boldsymbol{\lambda}}$ 衰减，并接收 $\Delta_{t,c}\, x_{t,c}\, \mathbf{B}_t$；输出 $y_{t,c}$ 用 $\mathbf{C}_t$ 读出该行，并加上跳跃项 $D_c\, x_{t,c}$。](../img/mdl-modernrnn-selective-ssm.svg)
:label:`fig_selective_ssm`

:numref:`fig_selective_ssm` 显示了三个投影作用于何处：$\boldsymbol{\Delta}_t$ 逐通道地缩放状态的行，而 $\mathbf{B}_t$ 与 $\mathbf{C}_t$ 沿其列作用，并为所有通道共享。遵循 :citet:`Gu.Dao.2023`，:eqref:`eq_selective_ssm` 保留精确的 ZOH 衰减 $e^{\Delta_{t,c}\boldsymbol{\lambda}}$，同时用一阶欧拉权重 $\Delta_{t,c}$ 近似 ZOH 输入权重 $(e^{\Delta\lambda} - 1)/\lambda$（当 $\Delta|\lambda| \ll 1$ 时二者一致，并允许大步长 $\Delta_{t,c}$ 以超过 $1/|\lambda|$ 的权重写入；见练习 :exref:`ex_mamba-approximate-write`）。:eqref:`eq_selective_ssm` 中所有量的形状总结如下：

| 量 | 形状 | 由什么计算 |
|---|---|---|
| 输入 $\mathbf{x}_t$ | $H$ | 该层在第 $t$ 步的输入 |
| 步长 $\boldsymbol{\Delta}_t$ | $H$，每通道一个 | $\mathbf{x}_t$，经秩 $R$ 分解的 $\mathbf{W}_\Delta \in \mathbb{R}^{H \times H}$ |
| 写入与读出向量 $\mathbf{B}_t$、$\mathbf{C}_t$ | 各 $N$，所有通道共享 | $\mathbf{x}_t$，经 $\mathbf{W}_B, \mathbf{W}_C \in \mathbb{R}^{N \times H}$ |
| 速率 $\boldsymbol{\lambda}$ | 每通道 $N$ 个 | 初始化为 $-1, \ldots, -N$ 的可学习参数 |
| 状态 $\mathbf{h}_t^{(1)}, \ldots, \mathbf{h}_t^{(H)}$ | $H \times N$ | 递推式 :eqref:`eq_selective_ssm` |
| 输出 $\mathbf{y}_t$ | $H$ | 用 $\mathbf{C}_t$ 读出并加上跳跃 $D_c x_{t,c}$ |

## Mamba 层

### 投影、卷积与门

`Mamba` 块 :cite:`Gu.Dao.2023` 把选择性 SSM 包在通道混合投影、宽度 4 的深度因果卷积，以及 SwiGLU 风格的乘性输出门之间（:numref:`fig_mamba_block`）：

1. 输入投影 $\mathbf{W}_\textrm{in}$ 把 $d$ 维输入扩展为两个宽度 $H = 2d$ 的分支。
2. 第一个分支在经过宽度 4 的深度因果卷积与 SiLU 激活后进入选择性 SSM——使 $\boldsymbol{\Delta}_t, \mathbf{B}_t, \mathbf{C}_t$ 能以 4 个词元的局部窗口为条件，而非单个孤立的词元。
3. SSM 的输出与第二个分支的 SiLU 逐元素相乘，并经 $\mathbf{W}_\textrm{out}$ 投影回宽度 $d$。
4. 为节省参数，$\mathbf{W}_\Delta \in \mathbb{R}^{H \times H}$ 经瓶颈秩 $R = \lceil d / 16 \rceil$ 分解。

![Mamba 层。输入被投影到两个宽度 $H = 2d$ 的分支；一个分支经过短因果卷积、SiLU 与选择性 SSM，其步长与写入、读出向量由该分支的输入计算；另一个分支经 SiLU 后对结果门控。最后的投影返回宽度 $d$。](../img/mdl-modernrnn-mamba-block.svg)
:label:`fig_mamba_block`

### 用扫描训练

由于 :eqref:`eq_selective_ssm` 在每一步仍是 $H \times N$ 状态上的仿射递推 $\mathbf{h}_t = \mathbf{a}_t \odot \mathbf{h}_{t-1} + \mathbf{b}_t$，`d2l.linear_scan` 可以并行求出全部 $T$ 个状态。然而，把状态展开为每个词元的 $H \times N$ 个数值会使激活内存乘以 $2N$：若朴素地对 $\lceil \log_2 T \rceil$ 轮倍增扫描求导，就要保留 $\sim 2\lceil \log_2 T \rceil$ 个形状为 $(B, T, H, N)$ 的张量（在我们的小型复制模型中每层已有 $\sim 2\textrm{ GB}$，在 LLM 规模下则是数百 GB）。

我们可以注意到，反向传播的状态梯度 $\mathbf{g}_t = \partial \ell / \partial \mathbf{h}_t$ 满足逆时间的仿射递推，从而避免保存中间的各轮扫描：

$$\mathbf{g}_t = \frac{\partial \ell}{\partial \mathbf{h}_t}\Big|_\textrm{direct}
+ \mathbf{a}_{t+1} \odot \mathbf{g}_{t+1},$$

其中参数梯度为 $\partial \ell / \partial \mathbf{b}_t = \mathbf{g}_t$ 与 $\partial \ell / \partial \mathbf{a}_t = \mathbf{g}_t \odot \mathbf{h}_{t-1}$。因此反向传播不过是按逆时间再调用一次 `linear_scan`，只需前向的衰减 $\mathbf{a}$ 与状态 $\mathbf{h}$（两个张量而非 $\sim 20$ 个；Mamba 的融合 CUDA 核更进一步，把 $\mathbf{h}$ 留在片上 SRAM 中并在反向时重算，如 :numref:`sec_memory_precision` 所述）。下面我们实现带自定义反向传播的 `adjoint_scan`，并用标准自动微分验证它。

```{.python .input #mamba-training-with-a-scan-1}
%%tab pytorch
class AdjointScan(torch.autograd.Function):  #@save
    """linear_scan whose backward pass is a second scan, run backward."""
    @staticmethod
    def forward(ctx, a, b):
        h = d2l.linear_scan(a, b)
        ctx.save_for_backward(a, h)
        return h

    @staticmethod
    def backward(ctx, grad_h):
        a, h = ctx.saved_tensors
        # g_t = grad_h_t + a_{t+1} g_{t+1}: a linear recurrence from the end
        a_next = torch.cat([a[:, 1:], torch.ones_like(a[:, :1])], 1)
        g = d2l.linear_scan(a_next.flip(1), grad_h.flip(1)).flip(1)
        h_prev = torch.cat([torch.zeros_like(h[:, :1]), h[:, :-1]], 1)
        return g * h_prev, g

def adjoint_scan(a, b):  #@save
    """All states of h_t = a_t * h_{t-1} + b_t, differentiated by a scan."""
    return AdjointScan.apply(a.expand_as(b), b)
```

```{.python .input #mamba-training-with-a-scan-1}
%%tab jax
@jax.custom_vjp  #@save
def _adjoint_scan(a, b):
    return d2l.linear_scan(a, b)

def _adjoint_scan_forward(a, b):  #@save
    """Forward pass: the states, and what the backward pass needs."""
    h = d2l.linear_scan(a, b)
    return h, (a, h)

def _adjoint_scan_backward(saved, grad_h):  #@save
    """Backward pass: gradients of a and b by a scan in reverse time."""
    a, h = saved
    # g_t = grad_h_t + a_{t+1} g_{t+1}: a linear recurrence from the end
    a_next = jnp.concatenate([a[:, 1:], jnp.ones_like(a[:, :1])], 1)
    g = d2l.linear_scan(a_next[:, ::-1], grad_h[:, ::-1])[:, ::-1]
    h_prev = jnp.concatenate([jnp.zeros_like(h[:, :1]), h[:, :-1]], 1)
    return g * h_prev, g

_adjoint_scan.defvjp(_adjoint_scan_forward, _adjoint_scan_backward)  #@save

def adjoint_scan(a, b):  #@save
    """All states of h_t = a_t * h_{t-1} + b_t, differentiated by a scan."""
    return _adjoint_scan(jnp.broadcast_to(a, b.shape), b)
```

我们在长度为 $T = 100$ 的随机序列上验证：对 `adjoint_scan` 求导与经由 `d2l.linear_scan` 的标准自动微分在 float32 精度下一致：

```{.python .input #mamba-training-with-a-scan-2}
%%tab pytorch
a = torch.rand(2, 100, 8, requires_grad=True)
b = torch.randn(2, 100, 8, requires_grad=True)
w = torch.randn(2, 100, 8)  # A loss that weights every state
grads_scan = torch.autograd.grad((d2l.linear_scan(a, b) * w).sum(), (a, b))
grads_adjoint = torch.autograd.grad((adjoint_scan(a, b) * w).sum(), (a, b))
deviation = max(float((g1 - g2).abs().max())
                for g1, g2 in zip(grads_scan, grads_adjoint))
print(f'max deviation: {deviation:.1e}')
```

```{.python .input #mamba-training-with-a-scan-2}
%%tab jax
key_a, key_b, key_w = jax.random.split(d2l.get_key(), 3)
a = jax.random.uniform(key_a, (2, 100, 8))
b = jax.random.normal(key_b, (2, 100, 8))
w = jax.random.normal(key_w, (2, 100, 8))  # A loss that weights every state
grad = lambda scan: jax.grad(lambda a, b: (scan(a, b) * w).sum(), (0, 1))
deviation = max(float(jnp.abs(g1 - g2).max()) for g1, g2 in
                zip(grad(d2l.linear_scan)(a, b), grad(adjoint_scan)(a, b)))
print(f'max deviation: {deviation:.1e}')
```

自定义逆时间扫描的梯度与自动微分吻合到 $\sim 10^{-6}$。

### 实现

`SelectiveSSM` 实现 :eqref:`eq_selective_ssm`，其 `dt_bias` 的初始化使 $\textrm{softplus}(\textrm{dt\_bias})$ 在 $[\textrm{dt\_min}, \textrm{dt\_max}] = [0.001, 0.1]$ 上对数均匀分布。传入 `selective=False` 会把 $\boldsymbol{\Delta}_t, \mathbf{B}_t, \mathbf{C}_t$ 替换为逐通道的可学习常数（在同一 Mamba 块内部的一个 LTI 控制）。

```{.python .input #mamba-the-layer-1}
%%tab pytorch
class SelectiveSSM(nn.Module):  #@save
    """A diagonal SSM with N states for each of num_channels channels. Its
    step sizes and write and read vectors depend on the input, or, with
    selective=False, are learned constants of each channel."""
    def __init__(self, num_channels, dt_rank, num_states=16, dt_min=1e-3,
                 dt_max=1e-1, selective=True):
        super().__init__()
        H, N, R = num_channels, num_states, dt_rank
        self.selective = selective
        self.log_neg_rate = nn.Parameter(  # Rates -1, ..., -N in every channel
            torch.log(torch.arange(1., N + 1)).repeat(H, 1))
        dt = dt_min * (dt_max / dt_min) ** torch.rand(H)
        dt_bias = dt + torch.log(-torch.expm1(-dt))  # softplus(dt_bias) = dt
        if selective:
            self.W_dt = nn.Sequential(  # Step size per channel, rank R
                nn.Linear(H, R, bias=False), nn.Linear(R, H))
            self.W_B = nn.Linear(H, N, bias=False)  # Write vector
            self.W_C = nn.Linear(H, N, bias=False)  # Read vector
            d2l.init_lecun(self)
            with torch.no_grad():  # Small up-projection, step sizes dt
                nn.init.uniform_(self.W_dt[1].weight, -R ** -0.5, R ** -0.5)
                self.W_dt[1].bias.copy_(dt_bias)
        else:  # Fixed dynamics: S4D with a learned write vector
            self.dt_bias = nn.Parameter(dt_bias)
            self.B = nn.Parameter(torch.ones(H, N))
            self.C = nn.Parameter(torch.randn(H, N) / math.sqrt(N))
        self.D = nn.Parameter(torch.ones(H))
```

```{.python .input #mamba-the-layer-1}
%%tab jax
class SelectiveSSM(nnx.Module):  #@save
    """A diagonal SSM with N states for each of num_channels channels. Its
    step sizes and write and read vectors depend on the input, or, with
    selective=False, are learned constants of each channel."""
    def __init__(self, num_channels, dt_rank, num_states=16, dt_min=1e-3,
                 dt_max=1e-1, selective=True, *, rngs):
        H, N, R = num_channels, num_states, dt_rank
        self.selective = selective
        self.log_neg_rate = nnx.Param(  # Rates -1, ..., -N in every channel
            jnp.tile(jnp.log(jnp.arange(1., N + 1)), (H, 1)))
        def dt_bias(key, shape, dtype=jnp.float32):  # softplus(bias) = dt
            dt = dt_min * (dt_max / dt_min) ** jax.random.uniform(key, shape)
            return (dt + jnp.log(-jnp.expm1(-dt))).astype(dtype)
        if selective:
            def small(key, shape, dtype=jnp.float32):  # U(-R^-1/2, R^-1/2)
                return jax.random.uniform(key, shape, dtype, -R ** -0.5,
                                          R ** -0.5)
            self.W_dt = nnx.Sequential(  # Step size per channel, rank R
                nnx.Linear(H, R, use_bias=False, rngs=rngs),
                nnx.Linear(R, H, kernel_init=small, bias_init=dt_bias,
                           rngs=rngs))
            self.W_B = nnx.Linear(H, N, use_bias=False, rngs=rngs)  # Write
            self.W_C = nnx.Linear(H, N, use_bias=False, rngs=rngs)  # Read
        else:  # Fixed dynamics: S4D with a learned write vector
            self.dt_bias = nnx.Param(dt_bias(rngs.params(), (H,)))
            self.B = nnx.Param(jnp.ones((H, N)))
            self.C = nnx.Param(rngs.params.normal((H, N)) / math.sqrt(N))
        self.D = nnx.Param(jnp.ones(H))
```

接下来我们添加 `log_coefficients`，用于计算每步的对数衰减 $\Delta_{t,c}\boldsymbol{\lambda}$ 与写入 $\Delta_{t,c} u_{t,c}\mathbf{B}_t$（形状为 `(batch_size, T, H, N)`），以及该层的前向传播，用于运行 `adjoint_scan` 并用 $\mathbf{C}_t$ 收缩状态：

```{.python .input #mamba-the-layer-2}
%%tab pytorch
@d2l.add_to_class(SelectiveSSM)  #@save
def log_coefficients(self, U):
    """Log-decays and writes, each of shape (batch_size, T, H, N)."""
    if self.selective:  # Step sizes (batch_size, T, H), write vectors
        dt, B = F.softplus(self.W_dt(U)), self.W_B(U).unsqueeze(-2)
    else:  # One step size and one write vector per channel
        dt, B = F.softplus(self.dt_bias), self.B
    b = (dt * U).unsqueeze(-1) * B
    log_a = dt.unsqueeze(-1) * -torch.exp(self.log_neg_rate)
    return log_a.expand_as(b), b

@d2l.add_to_class(SelectiveSSM)  #@save
def forward(self, U):  # U: (batch_size, num_steps, num_channels)
    log_a, b = self.log_coefficients(U)
    H = adjoint_scan(torch.exp(log_a), b)  # States, (batch_size, T, H, N)
    C = self.W_C(U).unsqueeze(-2) if self.selective else self.C  # Read
    return torch.einsum('...n,...n->...', H, C) + self.D * U  # Sum over n
```

```{.python .input #mamba-the-layer-2}
%%tab jax
@d2l.add_to_class(SelectiveSSM)  #@save
def log_coefficients(self, U):
    """Log-decays and writes, each of shape (batch_size, T, H, N)."""
    if self.selective:  # Step sizes (batch_size, T, H), write vectors
        dt, B = jax.nn.softplus(self.W_dt(U)), self.W_B(U)[..., None, :]
    else:  # One step size and one write vector per channel
        dt, B = jax.nn.softplus(self.dt_bias[...]), self.B[...]
    b = (dt * U)[..., None] * B
    log_a = dt[..., None] * -jnp.exp(self.log_neg_rate[...])
    return jnp.broadcast_to(log_a, b.shape), b

@d2l.add_to_class(SelectiveSSM)  #@save
def __call__(self, U):  # U: (batch_size, num_steps, num_channels)
    log_a, b = self.log_coefficients(U)
    H = adjoint_scan(jnp.exp(log_a), b)  # States, (batch_size, T, H, N)
    C = self.W_C(U)[..., None, :] if self.selective else self.C[...]  # Read
    return jnp.einsum('...n,...n->...', H, C) + self.D[...] * U  # Sum over n
```

`Mamba` 模块按 :numref:`fig_mamba_block` 的两分支结构包装 `SelectiveSSM`：经 `W_in` 把宽度 $d$ 扩展到 $2H = 4d$，在 SSM 分支上应用因果深度卷积 `conv` 与 SiLU，用 `silu(Z)` 门控，并经 `W_out` 投影回去：

```{.python .input #mamba-the-layer-3}
%%tab pytorch
class Mamba(nn.Module):  #@save
    """The Mamba layer: a gated selective SSM between two projections."""
    def __init__(self, num_hiddens, num_states=16, expand=2, conv_width=4,
                 **ssm_args):
        super().__init__()
        H = expand * num_hiddens
        self.W_in = nn.Linear(num_hiddens, 2 * H, bias=False)
        self.conv = nn.Conv1d(H, H, conv_width, groups=H,  # One per channel
                              padding=conv_width - 1)
        self.W_out = nn.Linear(H, num_hiddens, bias=False)
        d2l.init_lecun(self)  # The SSM, built next, has its own init
        self.ssm = SelectiveSSM(H, math.ceil(num_hiddens / 16), num_states,
                                **ssm_args)

    def ssm_input(self, X):
        """The input of the SSM and the gate branch."""
        U, Z = self.W_in(X).chunk(2, -1)
        U = self.conv(U.transpose(1, 2))[..., :X.shape[1]]  # Keep it causal
        return F.silu(U.transpose(1, 2)), Z

    def forward(self, X):  # X: (batch_size, num_steps, num_hiddens)
        U, Z = self.ssm_input(X)
        return self.W_out(self.ssm(U) * F.silu(Z))
```

```{.python .input #mamba-the-layer-3}
%%tab jax
class Mamba(nnx.Module):  #@save
    """The Mamba layer: a gated selective SSM between two projections."""
    def __init__(self, num_hiddens, num_states=16, expand=2, conv_width=4,
                 *, rngs, **ssm_args):
        H = expand * num_hiddens
        self.W_in = nnx.Linear(num_hiddens, 2 * H, use_bias=False, rngs=rngs)
        self.conv = nnx.Conv(H, H, (conv_width,), feature_group_count=H,
                             padding=((conv_width - 1, 0),),  # Causal
                             rngs=rngs)
        self.ssm = SelectiveSSM(H, math.ceil(num_hiddens / 16), num_states,
                                rngs=rngs, **ssm_args)
        self.W_out = nnx.Linear(H, num_hiddens, use_bias=False, rngs=rngs)

    def ssm_input(self, X):
        """The input of the SSM and the gate branch."""
        U, Z = jnp.split(self.W_in(X), 2, -1)
        return jax.nn.silu(self.conv(U)), Z

    def __call__(self, X):  # X: (batch_size, num_steps, num_hiddens)
        U, Z = self.ssm_input(X)
        return self.W_out(self.ssm(U) * jax.nn.silu(Z))
```

## 训练好的 Mamba 模型

### 用 Mamba 做选择性复制

现在我们让 `Mamba`（每个通道 $N = 4$ 个状态）与其非选择性消融 `Mamba, not selective`（`selective=False`，保留完全相同的投影、宽度 4 卷积与 SiLU 门）在选择性复制上一起训练：

```{.python .input #mamba-selective-copying-with-mamba}
%%tab pytorch
for name, selective in (('Mamba', True), ('Mamba, not selective', False)):
    # Compiled, since eagerly each round of the scan would be its own kernel
    models[name] = copy_runs(name, lambda: d2l.SeqLM(10, 48, [
        torch.compile(Mamba(48, num_states=4, selective=selective))
        for _ in range(2)]))
```

```{.python .input #mamba-selective-copying-with-mamba}
%%tab jax
for name, selective in (('Mamba', True), ('Mamba, not selective', False)):
    models[name] = copy_runs(name, lambda: d2l.SeqLM(10, 48, [
        Mamba(48, num_states=4, selective=selective, rngs=rngs)
        for _ in range(2)], rngs=rngs))
```

`Mamba` 几乎复制了每一个符号：其准确率为 $95\%$ 或更高，通常接近 $100\%$，领先于 `minGRU`。非选择性对照组损失了 $30$ 个百分点以上，且在不同运行之间大幅散乱，这与 :citet:`Gu.Dao.2023` 报告的消融一致。两个模型的投影、卷积与门完全相同，因此差异完全来自选择。练习 :exref:`ex_mamba-longer-sequences` 测试到 $4{,}096$ 个填充符的零样本长度外推。

### 对状态的贡献

为了看清 `Mamba` *如何*在忽略填充符的同时保留四个标记符号，我们把第一个查询词元处的最终状态分解为每个更早位置 $s \le T$ 的贡献。在展开的递推 $\mathbf{h}_T = \sum_{s=1}^T (\prod_{r=s+1}^T \mathbf{a}_r) \odot \mathbf{b}_s$ 中，位置 $s$ 的衰减项 $\|\exp(\sum_{r=s+1}^T \log \mathbf{a}_r) \odot \mathbf{b}_s\|_2$ 的欧几里得范数衡量了位置 $s$ 的写入在第 $T$ 步的状态中还存活多少。

```{.python .input #mamba-where-the-state-comes-from-1}
%%tab pytorch
def state_contributions(log_a, b):
    """Size of each position's term in the final state of h = a h + b."""
    cum = log_a.cumsum(1)
    terms = torch.exp(cum[:, -1:] - cum) * b  # Decayed to the last step
    return torch.linalg.vector_norm(terms.flatten(2), dim=-1)  # (batch, T)
```

```{.python .input #mamba-where-the-state-comes-from-1}
%%tab jax
def state_contributions(log_a, b):
    """Size of each position's term in the final state of h = a h + b."""
    cum = log_a.cumsum(1)
    terms = jnp.exp(cum[:, -1:] - cum) * b  # Decayed to the last step
    return jnp.linalg.norm(terms.reshape(*terms.shape[:2], -1), axis=-1)
```

给 `d2l.S4D` 添加 `log_coefficients`，就能以与 `SelectiveSSM` 相同的 `(batch_size, T, d, N)` 格式暴露其每步的对数衰减与写入：

```{.python .input #mamba-contributions-to-the-state-1}
%%tab pytorch
@d2l.add_to_class(d2l.S4D)
def log_coefficients(self, X):
    """Log-decays and writes of the recurrence, each (batch_size, T, d, N)."""
    rate = -torch.exp(self.log_neg_rate)
    log_a = torch.exp(self.log_dt) * rate  # log a_bar = dt * lambda
    b_bar = torch.expm1(log_a) / rate
    return log_a.expand(*X.shape, -1), b_bar * X.unsqueeze(-1)
```

```{.python .input #mamba-contributions-to-the-state-1}
%%tab jax
@d2l.add_to_class(d2l.S4D)
def log_coefficients(self, X):
    """Log-decays and writes of the recurrence, each (batch_size, T, d, N)."""
    rate = -jnp.exp(self.log_neg_rate[...])
    log_a = jnp.exp(self.log_dt[...]) * rate  # log a_bar = dt * lambda
    b_bar = jnp.expm1(log_a) / rate
    return (jnp.broadcast_to(log_a, (*X.shape, log_a.shape[-1])),
            b_bar * X[..., None])
```

我们应该看两层中的哪一层？训练并没有告诉模型在哪里进行选择，因此我们对两层都做探查。`layer_contributions` 运行给定层之下的各块，在截断到第一个查询词元的测试序列 `X`（`X[:, :-3]`）上提取该层的对数衰减与写入，并计算 `state_contributions`。我们对 `S4D` 的两层以及两个训练好的 `Mamba` 运行都应用它：

```{.python .input #mamba-contributions-to-the-state-2}
%%tab pytorch
def layer_contributions(model, X, layer):
    """Contributions to the state of a layer at the last step of X."""
    H = model.embedding(X)
    for i in range(layer):  # The blocks below it, as in the forward pass
        H = H + model.mixers[i](model.norms[i](H))
        H = H + model.mlps[i](H)
    mixer, X = model.mixers[layer], model.norms[layer](H)
    if isinstance(mixer, d2l.S4D):
        return state_contributions(*mixer.log_coefficients(X))
    U, _ = mixer.ssm_input(X)  # Mamba: what its selective SSM reads
    return state_contributions(*mixer.ssm.log_coefficients(U))

X, _ = copy_batch(1, device=d2l.try_gpu())
X = X[:, :-3]  # Up to the first query token
probed = {'S4D': models['S4D'][0], 'Mamba, run 1': models['Mamba'][0],
          'Mamba, run 2': models['Mamba'][1]}  # Both trained Mamba runs
with torch.inference_mode():  # Both layers of each model
    contributions = {(name, layer): layer_contributions(model, X, layer)[0]
                     for name, model in probed.items() for layer in (0, 1)}
```

```{.python .input #mamba-contributions-to-the-state-2}
%%tab jax
def layer_contributions(model, X, layer):
    """Contributions to the state of a layer at the last step of X."""
    H = model.embedding(X)
    for i in range(layer):  # The blocks below it, as in the forward pass
        H = H + model.mixers[i](model.norms[i](H))
        H = H + model.mlps[i](H)
    mixer, X = model.mixers[layer], model.norms[layer](H)
    if isinstance(mixer, d2l.S4D):
        return state_contributions(*mixer.log_coefficients(X))
    U, _ = mixer.ssm_input(X)  # Mamba: what its selective SSM reads
    return state_contributions(*mixer.ssm.log_coefficients(U))

X, _ = copy_batch(d2l.get_key(), 1)
X = X[:, :-3]  # Up to the first query token
probed = {'S4D': models['S4D'][0], 'Mamba, run 1': models['Mamba'][0],
          'Mamba, run 2': models['Mamba'][1]}  # Both trained Mamba runs
contributions = {(name, layer): layer_contributions(model, X, layer)[0]
                 for name, model in probed.items() for layer in (0, 1)}
```

由于宽度 4 的因果卷积会把每个标记符号散布到最多 4 个连续位置上，`symbol_windows` 收集从每个符号开始的 4 位置窗口（占序列的 $\le 1.6\%$）。对每一层，我们打印源自这些窗口的最终状态份额。然后对每个模型，我们在份额较大的那一层上画出全部 $1{,}025$ 个位置的贡献：

```{.python .input #mamba-where-the-state-comes-from-2}
%%tab pytorch
def symbol_windows(X, width=4):
    """Positions of each symbol and the width - 1 after it, without repeats."""
    starts = (X[0] > 1).nonzero().flatten()  # The four symbols
    offsets = torch.arange(width, device=X.device)
    windows = (starts[:, None] + offsets).flatten()
    windows = windows.unique()  # Windows of nearby symbols may overlap
    return windows[windows < X.shape[1]]  # A window may reach past the end

windows = symbol_windows(X)
print(f'symbol windows: {len(windows) / X.shape[1]:.1%} of the positions')
share = {key: float(c[windows].sum() / c.sum())
         for key, c in contributions.items()}
print('share of the state from them  layer 1  layer 2')
for name in probed:
    print(f'{name:28s}  {share[name, 0]:7.2f}  {share[name, 1]:7.2f}')
best = {name: max((0, 1), key=lambda layer: share[name, layer])
        for name in probed}  # The layer that selects more
curves = {f'{name}, layer {layer + 1}': contributions[name, layer]
          for name, layer in best.items()}
d2l.plot(torch.arange(X.shape[1]), [(c / c.max()).cpu() for c in
                                    curves.values()],
         'position', 'contribution to the state',
         legend=list(curves), yscale='log', figsize=(6, 3),
         legend_loc='outside')  # The curves fill the axes
```

```{.python .input #mamba-where-the-state-comes-from-2}
%%tab jax
def symbol_windows(X, width=4):
    """Positions of each symbol and the width - 1 after it, without repeats."""
    starts = jnp.nonzero(X[0] > 1)[0]  # The four symbols
    windows = (starts[:, None] + jnp.arange(width)).flatten()
    windows = jnp.unique(windows)  # Windows of nearby symbols may overlap
    return windows[windows < X.shape[1]]  # A window may reach past the end

windows = symbol_windows(X)
print(f'symbol windows: {len(windows) / X.shape[1]:.1%} of the positions')
share = {key: float(c[windows].sum() / c.sum())
         for key, c in contributions.items()}
print('share of the state from them  layer 1  layer 2')
for name in probed:
    print(f'{name:28s}  {share[name, 0]:7.2f}  {share[name, 1]:7.2f}')
best = {name: max((0, 1), key=lambda layer: share[name, layer])
        for name in probed}  # The layer that selects more
curves = {f'{name}, layer {layer + 1}': contributions[name, layer]
          for name, layer in best.items()}
d2l.plot(jnp.arange(X.shape[1]), [c / c.max() for c in curves.values()],
         'position', 'contribution to the state',
         legend=list(curves), yscale='log', figsize=(6, 3),
         legend_loc='outside')  # The curves fill the axes
```

份额取决于符号在某一序列中恰好落在何处。一个局部度量是*尖峰比*：符号 4 步窗口内的最大贡献，除以紧挨其前的填充词元的贡献。我们在 64 条全新测试序列的符号上计算它的中位数，同样对两层都计算：

```{.python .input #mamba-contributions-to-the-state-3}
%%tab pytorch
X_test = copy_batch(64, device=X.device)[0][:, :-3]  # 64 new sequences
rows, starts = (X_test[:, 1:] > 1).nonzero(as_tuple=True)  # The symbols,
starts = starts + 1                                       # not at position 0
window = (starts[:, None] + torch.arange(4, device=X.device)).clamp(
    max=X_test.shape[1] - 1)  # A window may reach past the end
def spike_ratio(c):  # Median over the symbols
    return float((c[rows[:, None], window].amax(1) / c[rows, starts - 1])
                 .median())

print(f'spike ratio, median over {len(rows)} symbols   layer 1   layer 2')
with torch.inference_mode():
    for name, model in probed.items():
        spikes = [spike_ratio(layer_contributions(model, X_test, layer))
                  for layer in (0, 1)]
        print(f'{name:36s} {spikes[0]:9,.1f} {spikes[1]:9,.1f}')
```

```{.python .input #mamba-contributions-to-the-state-3}
%%tab jax
X_test = copy_batch(d2l.get_key(), 64)[0][:, :-3]  # 64 new sequences
rows, starts = jnp.nonzero(X_test[:, 1:] > 1)  # The symbols,
starts = starts + 1                            # not at position 0
window = jnp.minimum(starts[:, None] + jnp.arange(4),
                     X_test.shape[1] - 1)  # A window may reach past the end
def spike_ratio(c):  # Median over the symbols
    return float(jnp.median(c[rows[:, None], window].max(1)
                            / c[rows, starts - 1]))

print(f'spike ratio, median over {len(rows)} symbols   layer 1   layer 2')
for name, model in probed.items():
    spikes = [spike_ratio(layer_contributions(model, X_test, layer))
              for layer in (0, 1)]
    print(f'{name:36s} {spikes[0]:9,.1f} {spikes[1]:9,.1f}')
```

`S4D` 的分布服从近因性：它平滑地朝序列末尾上升，符号窗口只提供百分之几的状态，并不比它们所占的位置份量多多少。一个符号确实比它之前的填充符突出，但至多相差几十倍，因为固定滤波器对一个词元的响应可以比对另一个更强，却无法把它保持更久。在 `Mamba` 中，做选择的层把符号提升到比邻近填充符高出几百倍到几万倍，四个窗口提供了其状态的很大一部分，往往是大部分。训练不会事先决定哪一层如此。在有些运行中两层都做选择；在另一些运行中只有一层，而且可能是任意一层，此时另一层的尖峰比不超过 `S4D`。这就是为什么表格中列出两层，而图中展示选择性更强的那一层。

一层如何产生这样的尖峰？自然的猜测是它会在每个符号上迈出大步长，从而写入符号并冲掉它之前的填充符。但训练好的模型的步长却说明并非如此。对 $H = 96$ 个通道取平均，符号上的步长通常并不比填充符上的步长更大。选择是极少数通道的工作：每个符号由其中两三个通道承载。在填充符上，这些通道的步长 $\Delta_{t,c}$ 约为 $10^{-5}$，因而既不衰减也不写入，其状态被冻结。在符号上，同样的通道迈出约 $0.1$ 到 $1.5$ 的步长，而由于写入 $\Delta_{t,c}\, x_{t,c}\, \mathbf{B}_t$ 与步长成正比，符号便以全部强度进入状态。这样的步长也会衰减该通道此前保存的内容，但只是一个小因子，擦除之前的填充符对尖峰的贡献很小。这里的选择是向少数冻结通道的强力写入，而不是对状态的冲洗。

### 语言建模
:label:`subsec_mamba-lm`

最后，我们在字节级 WikiText-103 基准（`d2l.SeqLM`，4 个宽度 $d = 256$ 的块，128 字节窗口，1,000 步）上比较 `Mamba`、`minGRU` 与 `attention`。我们先加载 128 字节的 `WikiText103` 流：

```{.python .input #mamba-language-modeling-4}
%%tab pytorch, jax
data = d2l.WikiText103(batch_size=64, num_steps=128)
```

接下来我们定义 `text_model(mixer, d)`，并配置四组实验 `arms`，其中包括与 `Mamba` 扩展通道参数量匹配的 `minGRU, d=309`（$3.99\textrm{M}$ 个参数）：

```{.python .input #mamba-language-modeling-3}
%%tab pytorch
def text_model(mixer, d):  # 256 byte values; four blocks of width d
    return d2l.SeqLM(256, d, [mixer(d) for _ in range(4)]).to(d2l.try_gpu())

mamba = lambda d: torch.compile(Mamba(d))  # Compiled, as in the copying
min_gru = lambda d: d2l.MinGRU(d, d)
attention = lambda d: d2l.AttentionMixer(d, num_heads=8)
arms = {'Mamba': (mamba, 256), 'minGRU': (min_gru, 256),
        'attention': (attention, 256),
        'minGRU, d=309': (min_gru, 309)}  # As many parameters as Mamba
```

```{.python .input #mamba-language-modeling-3}
%%tab jax
def text_model(mixer, d):  # 256 byte values; four blocks of width d
    rngs = nnx.Rngs(d2l.get_key())
    return d2l.SeqLM(256, d, [mixer(d, rngs) for _ in range(4)], rngs=rngs)

mamba = lambda d, rngs: Mamba(d, rngs=rngs)
min_gru = lambda d, rngs: d2l.MinGRU(d, d, rngs=rngs)
attention = lambda d, rngs: d2l.AttentionMixer(d, num_heads=8, rngs=rngs)
arms = {'Mamba': (mamba, 256), 'minGRU': (min_gru, 256),
        'attention': (attention, 256),
        'minGRU, d=309': (min_gru, 309)}  # As many parameters as Mamba
```

调用 `d2l.text_table` 会把每种架构的两个种子训练 $1{,}000$ 步，并按窗口位置区间与步延迟一起列出验证损失：

```{.python .input #mamba-language-modeling-2}
%%tab pytorch, jax
trained = d2l.text_table(text_model, arms, data)
```

`Mamba` 达到 $1.30$ nats/byte——与 :numref:`subsec_deep-rnn` 的完整 `LSTM` 和 `GRU` 相当，同时通过并行扫描训练，并且比等宽的 `minGRU` 好 $0.05$ nats/byte，比参数量匹配的 `minGRU, d=309` 好 $0.03$ nats/byte。由于 `Mamba` 为每个词元扫描 $H \times N = 512 \times 16 = 8{,}192$ 个数值的状态（比 `minGRU` 的 256 个数值的状态大 $32\times$），其未融合的训练步比 `minGRU` 慢 $2\times$–$4\times$；不过在推断时，那个 $32d$ 个数值的状态（再加上宽度 4 卷积缓冲区的 $6d$ 个数值）只相当于多头注意力 19 个词元的 KV 缓存。此外，把 Mamba 的 $H \times N$ 状态视为由 $(\boldsymbol{\Delta}_t \odot \mathbf{x}_t)\mathbf{B}_t^\top$ 更新、由 $\mathbf{C}_t$ 查询的外积矩阵记忆 $\mathbf{S}_t$，便直接通向 :numref:`sec_matrix-state` 的矩阵状态递推与分块矩阵乘法训练。

## 小结

时不变状态空间模型纯粹按滞后给过去的输入加权，因而在选择性复制这类内容选择性任务上失败。选择性状态空间模型由每个输入词元计算逐通道的步长 $\boldsymbol{\Delta}_t = \textrm{softplus}(\mathbf{W}_\Delta \mathbf{x}_t + \mathbf{b}_\Delta)$ 以及共享的写入与读出向量 $\mathbf{B}_t, \mathbf{C}_t$。对单个状态（$N = 1$），$e^{-\textrm{softplus}(s_t)} = \sigma(-s_t)$ 恢复出 `MinGRU` 的更新门；而在 $N$ 个状态以速率 $-1, \ldots, -N$ 初始化、$\Delta$ 偏置对数均匀分布时，`Mamba` 把内容选择与多时间尺度记忆结合起来。用逆时间扫描（`adjoint_scan`）对并行扫描求导，可避免保存 $O(\log_2 T)$ 个中间倍增轮。在选择性复制上，`Mamba` 达到 $95\%$ 或更高的准确率（关闭选择性时下降 $>30$ 个点），这得益于少数在填充符上保持冻结、并以大步长写入每个符号的通道；在字节级 WikiText-103 上，它与完整 LSTM 和 GRU 相当，并比参数量匹配的 `MinGRU` 好 $0.03$ nats/byte。

## 练习

1. **近似写入。** Mamba 保留零阶保持的衰减 $e^{\Delta\lambda}$，
   但以权重 $\Delta$ 而不是
   $(e^{\Delta\lambda} - 1)/\lambda$ 写入。
   :exlabel:`ex_mamba-approximate-write`
    1. 对 $\lambda = -1$，找出使两个权重之差小于
       10% 的最大 $\Delta$。
    1. 对单个状态、$\lambda = -1$、写入向量为 1 且使用精确权重的情形，
       证明从零出发的状态始终停留在由零和它已见过的输入
       所张成的区间内。找出一列位于 $[-1,
       1]$ 内的输入，使权重为 $\Delta$ 的状态离开该区间。是什么
       让训练好的 Mamba 模型的数值保持在合理范围内？

1. **扫描的内存。** 对含 $H$ 个通道、每个通道 $N$ 个
   状态的 Mamba 层，批大小为 $B$、序列长度为 $T$、数值为 32 位，
   统计反向传播为扫描保存的字节数：(a) 经由倍增扫描的
   各轮，(b) 使用伴随扫描，(c) 使用只保存该层输入
   并在反向时重算状态的核。对 $H = 4096$、$N = 16$、$B = 8$、$T =
   8192$ 求这三种情形，并与 GPU 的
   内存作比较。

1. [code] **更长的序列。** 在不重新训练的情况下，评估在查询前
   用 1,024 个位置训练、但测试序列分别含 2,048 与 4,096
   个位置（`num_fillers`）的 Mamba 模型。
   :exlabel:`ex_mamba-longer-sequences`
    1. 它还能复制符号吗？与 minGRU 比较。
    1. 对选择性更强的层中的每个通道，计算其最慢状态
       在 1,000 个填充词元上的衰减。有多少通道能
       把一个符号带过 4,096 个填充符？

1. [code] **哪一部分必须是选择性的？** ●
    1. 本节的两种 Mamba 模型之间还有另外两种：
       步长依赖输入而写入与读出向量 $\mathbf{B}$ 与 $\mathbf{C}$ 固定，
       以及步长固定而 $\mathbf{B}_t$ 与 $\mathbf{C}_t$ 依赖输入。
       把这两种各训练两次。其中哪些能解决任务？
       把结果与上文测得的
       尖峰比联系起来。
    1. 在训练好的 Mamba 模型中，把两层的
       每个符号起始的四个位置（即上文测得的窗口）上的步长
       替换为它们在填充位置上的中位数，使任何一层
       都无法以大步长写入符号。准确率会下降
       多少？再把所有其他位置上的步长替换为
       它们在窗口上的中位数，使任何一层都无法跳过
       填充符。然后每次只干预一层。结果与
       上文测得的份额一致吗？

1. [code] **生成。** 给 `SelectiveSSM` 与
   `Mamba` 添加一个方法 `step`，它在给定 SSM 状态与卷积
   最近三个输入的条件下处理一个词元，并返回输出与
   新状态。验证逐词元推进一个序列能否复现
   前向传播的输出。该层从一个词元到下一个词元
   携带多少个数值？

1. [code] **短暂的初始记忆。** minGRU 尽管门初始的记忆只有
   约一步，却学会了复制。请检验“离查询最近的符号教会了
   门”这一解释。
   :exlabel:`ex_mamba-short-memories`
    1. 记录 minGRU 在训练前后于填充词元上的门，以及
        训练后模型在每个查询上分别的准确率，按符号与
        其查询之间的距离排序。它复制哪些符号
        最好？
    1. 用初始化在 0.5 与 1 之间的步长（`dt_min=0.5, dt_max=1.0`）
        训练 Mamba 模型，使每个状态初始的记忆
        至多为两步。它能在训练预算内学会复制
        符号吗？若能，画出训练前后第一层在
        填充词元上的步长。
    1. 把两项实验都在查询前有 4,096 个位置（此时靠近查询的
        符号更罕见）的情形下重复，并用 :numref:`sec_ssm` 长程回忆
        实验中的方式初始化 minGRU。

[Discussions](https://d2l.discourse.group/t/36782)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §12.5]{.kicker}

选择性状态空间模型（Mamba）<br>**选择性复制 · 依赖输入的步长 · softplus–sigmoid 对偶 · 逆扫描伴随 VJP · 状态贡献**
:::
:::

::: {.slide title="时不变 SSM 为何在内容选择上失败"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **固定滞后核的缺陷：** 在 §{sec_ssm} 中，`S4D` 对任何回退 $k$ 步的词元都以固定的卷积系数 $K_k$ 加权，无论该词元是关键实体还是无信息量的填充符。
- **自然语言是内容选择性的：** 读者必须把显著名词强力写入记忆，并在长度变化的从句间保持它们，同时忽略其间的填充词元。
- **为什么没有 LTI 卷积能解决选择性复制：** 当目标符号出现在随序列变化的随机位置时，任何固定的滞后权重 $K_k$ 都无法与目标对齐。
:::

::: {.col .fig}
![](../img/mdl-modernrnn-selective-copy.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="将 minGRU 的选择性与 S4D 的多时间尺度结合"}
[统一两种范式]{.kicker}

::: {.cols .vc}
::: {.col}
- **`MinGRU`（§{sec_linear-recurrence}）具备什么：** 依赖输入的门 $\mathbf{z}_t(\mathbf{x}_t)$，但每个通道只有 $N = 1$ 个标量，初始 $\tau_{1/2} = 1$。
- **`S4D`（§{sec_ssm}）具备什么：** 每个通道 $N = 16$ 个衰减速率 $-1, \ldots, -16$，通道步长对数均匀分布（各通道半衰期 $0.4$ 到 $693$），但步长是固定的 LTI $\Delta_c$。
- **`Mamba`（§{sec_mamba}）统一了什么：** 在 $H \times N$ 的多时间尺度状态上使用依赖词元的 $(\boldsymbol{\Delta}_t, \mathbf{B}_t, \mathbf{C}_t)$，经并行扫描与伴随扫描训练。
:::

::: {.col .fig .big}
@fig:ch12-mrnn-mamba-unification
:::
:::
:::

::: {.slide title="选择性复制基准：随机的符号滞后"}
[合成压力测试]{.kicker}

`copy_batch` 在 $1{,}028$ 个词元的范围上测试基于内容的选择：

- **序列布局：** $1{,}024$ 个填充词元（`0`），在**随机位置**散布 $4$ 个标记符号（从词元 `2..9` 中均匀抽取），随后是第 $1{,}025 \ldots 1{,}028$ 步的 $4$ 个查询词元（`1`）。
- **预测目标：** 在第 $j$ 个查询词元处，按顺序输出第 $j$ 个标记符号（随机猜测的准确率 $= 1/8 = 0.125$）。

@!mamba-selective-copying-1
:::

::: {.slide title="基线测试：时不变 S4D 对比选择性 minGRU"}
[基线结果]{.kicker}

训练一个 2 块的 `SeqLM`（$d = 48$）共 $1{,}500$ 步 Adam（$\text{lr} = 3 \times 10^{-3}$，批大小 $64$，各运行两次）：

@!mamba-selective-copying-3

- **`S4D` 停留在随机水平附近（$\le 0.20$）：** 固定滞后权重无法跟踪在序列间随机移动的符号位置。
- **`minGRU` 为何尽管初始门只有 1 步仍能成功（$\approx 0.75$–$0.95$）：** 与固定的 $1{,}000$ 步延迟回忆（§{sec_ssm}）不同，随机放置偶尔会把标记符号放在查询前几步——提供短程梯度，逐步教会门在填充词元 `0` 上保持关闭。
:::

::: {.slide title="精确对偶：softplus 步长即 sigmoid 门"}
[定理 1（Gu & Dao, 2023）]{.kicker}

::: {.cols .vc}
::: {.col}
$$e^{-\Delta_t} = e^{-\log(1 + e^{s_t})} = \frac{1}{1 + e^{s_t}} = \sigma(-s_t) = z_t$$

- **精确的一维等价（$N = 1, \lambda = -1$）：** 以步长 $\Delta_t = \textrm{softplus}(s_t)$ 离散化 $h'(t) = -h(t) + x(t)$，得到 $h_t = z_t h_{t-1} + (1 - z_t)x_t$（`MinGRU`）。
- **时钟调制：** 填充词元（$s_t = -4.6 \implies \Delta_t \approx 0.01, z_t \approx 0.99$）冻结状态；标记符号（$s_t = +2.0 \implies \Delta_t \approx 2.13, z_t \approx 0.12$）覆盖状态。
:::

::: {.col .fig}
@fig:ch12-mrnn-softplus-sigmoid-duality
:::
:::
:::

::: {.slide title="选择性 SSM 动力学：逐词元的 Δt、Bt 与 Ct"}
[选择性 SSM 方程]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{h}_t^{(c)} = e^{\Delta_{t,c}\boldsymbol{\lambda}} \odot \mathbf{h}_{t-1}^{(c)} + \Delta_{t,c}\, x_{t,c}\, \mathbf{B}_t, \quad y_{t,c} = \mathbf{C}_t^\top \mathbf{h}_t^{(c)} + D_c\, x_{t,c}$$

- **依赖输入的投影：** 由 $\mathbf{x}_t \in \mathbb{R}^H$ 计算秩 $R$ 的步长 $\boldsymbol{\Delta}_t \in \mathbb{R}_+^H$，以及共享的 $\mathbf{B}_t, \mathbf{C}_t \in \mathbb{R}^N$。
- **欧拉写入因子：** 保留精确的 ZOH 衰减 $e^{\Delta_{t,c}\boldsymbol{\lambda}}$，配以一阶写入 $\Delta_{t,c} x_{t,c}\mathbf{B}_t$。
:::

::: {.col .fig}
@fig:ch12-mrnn-selective-ssm-dataflow
:::
:::
:::

::: {.slide title="张量形状与低秩步长投影"}
[参数化细节]{.kicker}

`SelectiveSSM` 中的每个张量在 $H = 2d$ 个扩展通道与 $N$ 个状态维度上都有清晰的结构作用：

| 量 | 形状 | 如何参数化 / 计算 |
| :--- | :---: | :--- |
| **通道输入** $\mathbf{x}_t$ | $(H,)$ | 扩展分支上宽度 4 因果卷积 + SiLU 的输出 |
| **步长** $\boldsymbol{\Delta}_t$ | $(H,)$ | $\textrm{softplus}(\mathbf{W}_\Delta \mathbf{x}_t + \mathbf{b}_\Delta)$，其中秩 $R$ 瓶颈 $\mathbf{W}_\Delta \in \mathbb{R}^{H \times R} \times \mathbb{R}^{R \times H}$，$R = \lceil d/16 \rceil$ |
| **初始偏置** $\mathbf{b}_\Delta$ | $(H,)$ | 选取使 $\textrm{softplus}(\mathbf{b}_\Delta) \in [0.001, 0.1]$ 对数均匀分布（`dt + log(-expm1(-dt))`） |
| **写入与读出** $\mathbf{B}_t, \mathbf{C}_t$ | 各 $(N,)$ | 线性投影 $\mathbf{W}_B \mathbf{x}_t$ 与 $\mathbf{W}_C \mathbf{x}_t$，为全部 $H$ 个通道共享 |
| **衰减速率** $\boldsymbol{\lambda}$ | $(H, N)$ | $-\exp(\text{log\_neg\_rate})$，在每个通道中初始化为 $-1, -2, \ldots, -N$ |
| **递推状态** $\mathbf{h}_t$ | $(H, N)$ | 由逐元素衰减 $e^{\Delta_{t,c}\lambda_{c,n}}$ 与秩 1 外积写入 $(\boldsymbol{\Delta}_t \odot \mathbf{x}_t)\mathbf{B}_t^\top$ 更新 |
:::

::: {.slide title="完整 Mamba 块的解剖"}
[块架构]{.kicker}

::: {.cols .vc}
::: {.col}
1. **输入扩展（$\mathbf{W}_\textrm{in}$）：** 把宽度 $d$ 投影到两个分支 $(\mathbf{U}, \mathbf{Z})$，每个分支的扩展宽度为 $H = 2d$。
2. **短因果卷积：** 宽度 $4$ 的深度因果 `Conv1d` 接 $\textrm{SiLU}$，先混合 $4$ 个连续词元，再计算 $\boldsymbol{\Delta}_t, \mathbf{B}_t, \mathbf{C}_t$，使选择能够考察局部上下文。
3. **选择性 SSM 与 SwiGLU 风格门：** 把 $\textrm{SSM}(\mathbf{U}) \odot \textrm{SiLU}(\mathbf{Z})$ 相乘，并经 $\mathbf{W}_\textrm{out}$ 投影回宽度 $d$。
:::

::: {.col .fig}
![](../img/mdl-modernrnn-mamba-block.svg){.nostretch width=76%}
:::
:::
:::

::: {.slide title="陷阱：4D 扫描中的激活内存爆炸"}
[系统瓶颈]{.kicker}

::: {.cols .vc}
::: {.col}
- **没有 FFT 捷径：** 时变的 $\boldsymbol{\Delta}_t$ 破坏了 LTI 卷积，需要在 $(B, T, H, N)$ 上做 4D 并行扫描。
- **32 倍状态扩展（$H = 2d, N = 16$）：** 朴素的自动微分要保存 $\sim 20$ 个中间倍增轮张量——在小规模运行中每层消耗 $\sim 2\text{ GB}$，在 LLM 规模下每层 $\sim 190\text{ GB}$。
:::

::: {.col .fig .big}
@fig:ch12-mrnn-4d-scan-memory
:::
:::
:::

::: {.slide title="伴随扫描：经逆扫描求导"}
[内存高效的反向传播]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{g}_t = \frac{\partial \ell}{\partial \mathbf{h}_t}\Big|_\textrm{direct} + \mathbf{a}_{t+1} \odot \mathbf{g}_{t+1}, \quad \frac{\partial \ell}{\partial \mathbf{b}_t} = \mathbf{g}_t, \quad \frac{\partial \ell}{\partial \mathbf{a}_t} = \mathbf{g}_t \odot \mathbf{h}_{t-1}$$

- **逆时间线性递推：** 通过一次逆向调用 `linear_scan` 求出 $\mathbf{g}_{T:1}$。
- **10 倍内存缩减（`adjoint_scan`）：** 只保存 $2$ 个张量 $(\mathbf{a}, \mathbf{h})$，而不是 $\sim 20$ 个中间扫描轮。
:::

::: {.col .fig}
@fig:ch12-mrnn-adjoint-reverse-scan
:::
:::
:::

::: {.slide title="用自动微分验证自定义 VJP 伴随扫描"}
[梯度验证]{.kicker}

在一个 $T = 100$ 的批次上，把 `adjoint_scan` 给出的梯度 $\partial \ell / \partial \mathbf{a}$ 与 $\partial \ell / \partial \mathbf{b}$ 同经由 `linear_scan` 的标准自动微分作比较：

@!mamba-training-with-a-scan-2

::: {.d2l-note}
逆时间的伴随扫描以极小的激活内存代价，产生与 `float32` 精度（$\sim 10^{-6}$）完全相同的梯度。
:::
:::

::: {.slide title="选择性复制：Mamba 对比非选择性消融"}
[受控消融]{.kicker}

我们训练 2 块 `Mamba`（$N = 4$）与非选择性的 `Mamba, not selective`（`selective=False`，保留完全相同的输入/输出投影、宽度 4 因果卷积与 SiLU 输出门，但把 $\boldsymbol{\Delta}, \mathbf{B}, \mathbf{C}$ 固定为各通道的可学习常数）：

@!mamba-selective-copying-with-mamba

::: {.d2l-note .rule}
**选择性是决定性的机制：** `Mamba` 达到 **$0.95$ 的准确率或更高**，通常接近 $1.00$，而在完全相同的块中冻结 $\boldsymbol{\Delta}, \mathbf{B}, \mathbf{C}$ 会使准确率下降 **$>30$ 个百分点**（在不同种子间大幅散乱）。
:::
:::

::: {.slide title="按词元位置分解最终状态"}
[机制可解释性]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{h}_T = \sum_{s=1}^{T} \exp\!\Big(\sum_{r=s+1}^{T} \log \mathbf{a}_r\Big) \odot \mathbf{b}_s$$

- **逐位置存活范数：** `state_contributions` 衡量位置 $s$ 的衰减写入在 $\mathbf{h}_T$ 内部的欧几里得范数。
- **宽度 4 卷积窗口：** 每个标记符号散布到 $\{s, \ldots, s+3\}$（占 $1{,}025$ 个词元的 $\le 1.6\%$）。
:::

::: {.col .fig}
@fig:ch12-mrnn-state-contribution-formula
:::
:::
:::

::: {.slide title="Mamba 在标记符号处出现尖峰；S4D 则追踪近因性"}
[状态贡献分布]{.kicker}

对每一层，最终状态中源自符号窗口（占位置的 $1.6\%$）的份额，以及每个模型中选择性更强那一层上全部 $1{,}025$ 个位置的贡献：

@!mamba-where-the-state-comes-from-2
:::

::: {.slide title="量化选择：符号与填充符的尖峰比"}
[少数通道中的大步长]{.kicker}

**尖峰比**是符号 4 词元窗口内的峰值贡献，除以紧挨其前的填充词元的贡献。对 $64$ 条测试序列的符号取中位数，两层分别计算：

@!mamba-contributions-to-the-state-3

- **数量级的放大：** 在做选择的层中，`Mamba` 的符号比相邻填充符高出**几百倍到几万倍**。`S4D` 至多达到几十倍：固定滤波器对一个词元的响应可以比对另一个更强，却无法把它保持更久。两层都可能做选择，也可能只有一层，而哪一层因运行而异。
- **少数通道完成门控：** 每个符号由 **$H = 96$ 个通道中的两三个**承载。在填充符上它们取 $\Delta_{t,c} \approx 10^{-5}$，从而冻结状态、几乎不写入；在符号上它们取 $\Delta_{t,c} \approx 0.1$ 到 $1.5$，从而**强力写入**（$\Delta_{t,c} x_{t,c}\mathbf{B}_t$）。这一步只把先前状态衰减一个小因子：尖峰是向冻结通道的强写入，而不是冲洗。
:::

::: {.slide title="Mamba 在字节级 WikiText-103 上对比 minGRU 与注意力"}
[语言建模基准]{.kicker}

在 128 字节的 WikiText-103 窗口上，比较 4 块 `Mamba`、`minGRU`、因果 `attention`（$d = 256$）以及参数量匹配的 `minGRU, d=309`（$3.99\text{M}$ 个参数）：

@!mamba-language-modeling-2

::: {.d2l-note}
`Mamba` 达到 **$1.30$ nats/byte**——与 §{sec_lstm} 的完整顺序 LSTM 与 GRU 相当，同时通过并行扫描训练，并比参数量匹配的 `minGRU, d=309` 好 **$0.03$ nats/byte**。
:::
:::

::: {.slide title="概念检查：softplus 门、状态大小与伴随"}
[检验你的理解]{.kicker}

请回答以下三个问题：

1. 在单状态的选择性 SSM（$N = 1, \lambda = -1$）中，什么样的步长预激活 $s_t$ 会产生离散保留因子 $z_t = e^{-\textrm{softplus}(s_t)} = 0.999$（半衰期 $\approx 693$ 步）？
2. 对模型宽度 $d = 256$ 的 `Mamba` 层（$H = 2d = 512$，$N = 16$，宽度 4 因果卷积），自回归生成时该层每条序列携带多少个数值？这相当于注意力 KV 缓存（每词元 $2d$ 个数值）的多少个词元？
3. 为什么 `adjoint_scan` 能把扫描的激活内存从 $O(B T H N \log_2 T)$ 降到 $O(B T H N)$？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 由于 $e^{-\textrm{softplus}(s_t)} = \sigma(-s_t) = 0.999$，需要 $-s_t = \log(0.999 / 0.001) = \log 999 \approx 6.91 \implies \mathbf{s_t \approx -6.91}$（$\Delta_t \approx 0.001$）。
2. SSM 状态保存 $H \times N = 512 \times 16 = 8{,}192 = 32d$ 个数值（$16$ 个词元的 KV 缓存），再加上宽度 $H = 2d$ 的最近 $3$ 个卷积输入（$3 \times 2d = 6d$ 个数值，即 $3$ 个词元的 KV 缓存）：**总共 $38d = 9{,}728$ 个数值，在任何序列长度下都只相当于 $19$ 个词元的注意力 KV 缓存**。
3. 标准自动微分会保存每一轮倍增的输出（$\lceil \log_2 T \rceil$ 轮），而 `adjoint_scan` 只保存最终的前向状态 $\mathbf{h}$ 与衰减 $\mathbf{a}$，并通过一次逆扫描计算 $\mathbf{g}_t = \mathbf{g}_t^{\text{direct}} + \mathbf{a}_{t+1}\odot \mathbf{g}_{t+1}$。
:::
:::

::: {.slide title="小结：选择性状态空间模型（Mamba）"}
[要点归纳]{.kicker}

| 组件 / 模型 | 数学机制 | 关键能力与实证结果 |
| :--- | :--- | :--- |
| **Softplus–门恒等式** | $e^{-\textrm{softplus}(s_t)} = \sigma(-s_t)$ | 连接连续步长 $\Delta_t$ 与 `MinGRU` 更新门 $z_t$ |
| **选择性 SSM（`Mamba`）** | $\mathbf{h}_t^{(c)} = e^{\Delta_{t,c}\boldsymbol{\lambda}} \odot \mathbf{h}_{t-1}^{(c)} + \Delta_{t,c} x_{t,c}\mathbf{B}_t$ | 依赖词元的 $\boldsymbol{\Delta}_t, \mathbf{B}_t, \mathbf{C}_t$ + 多时间尺度速率 $\lambda_n = -n$ |
| **伴随扫描 VJP** | $\mathbf{g}_t = \nabla_{\mathbf{h}_t}\ell + \mathbf{a}_{t+1} \odot \mathbf{g}_{t+1}$ | 经逆时间扫描求导；只保存 $2$ 个张量而非 $\sim 20$ 个 |
| **选择性复制** | $1{,}024$ 个填充符中 $4$ 个随机位置的符号 | `Mamba` 得分 **$0.95$ 或更高**（`S4D` $\le 0.20$；非选择性 Mamba 下降 $>30$ 点） |
| **WikiText-103 字节** | 4 块 `SeqLM`（$d = 256$，$128$ 字节） | `Mamba` 达到 **$1.30$ nats/byte**（与 LSTM/GRU 相当；比 `minGRU, d=309` 好 $0.03$） |
:::

