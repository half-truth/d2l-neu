# 线性递推与并行扫描
:label:`sec_linear-recurrence`

:numref:`sec_lstm` 中的门控网络可以数百个时间步地保留信息，但它们仍然逐个词元地处理序列，因为每一步的门和候选状态都依赖于前一状态 $\mathbf{h}_{t-1}$。在 $4{,}096$ 个词元的序列上，GRU 要执行 $4{,}096$ 次顺序更新，训练期间 GPU 的大部分算力处于闲置，而 Transformer 则通过大型矩阵乘法并行处理所有位置。循环网络能否在保持 $O(1)$ 状态自回归生成的同时，跨所有位置并行训练？

能——只要门和候选只依赖于当前输入 $\mathbf{x}_t$，递推对 $\mathbf{h}_{t-1}$ 就是*线性*的（更确切地说，*仿射*的）。仿射更新可以像前缀和一样按结合律复合 :cite:`Hillis.Steele.1986`，在 $\lceil \log_2 T \rceil$ 轮并行中求出全部 $T$ 个状态。下面我们将从一个标量衰减出发，逐步过渡到 :citet:`Feng.Tung.Ahmed.ea.2024` 提出的最小 GRU（`MinGRU`），实现并行结合扫描，在字节级 WikiText-103 上评估 `MinGRU`，并与顺序 GRU 和因果注意力在至多 $16{,}384$ 个词元上的实际运行时间扩展性进行基准对比。

```{.python .input #linear-recurrence-linear-recurrences-and-parallel-scans}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #linear-recurrence-linear-recurrences-and-parallel-scans}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 线性递推
:label:`subsec_linear-recurrences`

### 单个衰减的数

从一个标量状态 $h_t$ 开始：它保留前一个值的固定比例 $a \in (0, 1)$，再加上输入 $x_t$：

$$h_t = a\, h_{t-1} + x_t, \qquad h_0 = 0.$$
:eqlabel:`eq_lr-scalar`

展开 :eqref:`eq_lr-scalar` 可将 $h_t$ 直接用过去的输入表示：

$$h_t = \sum_{s=1}^{t} a^{t-s} x_s.$$
:eqlabel:`eq_lr-unrolled`

每个 $h_t$ 都是过去输入的指数加权移动平均，其半衰期为 $\ln 2 / \ln(1/a)$ 个时间步（$a = 0.9$ 时约 $7$ 步；$a = 0.999$ 时约 $693$ 步），且梯度 $\partial h_t / \partial x_s = a^{t-s}$ 以完全相同的速率衰减。

### 依赖于输入的衰减

推广到向量状态 $\mathbf{h}_t \in \mathbb{R}^d$，采用依赖输入的逐元素衰减 $\mathbf{a}_t \in (0, 1)^d$ 和*写入*（write）向量 $\mathbf{b}_t \in \mathbb{R}^d$，得到仿射递推：

$$
\mathbf{h}_t = \mathbf{a}_t \odot \mathbf{h}_{t-1} + \mathbf{b}_t,
\qquad \mathbf{a}_t = \mathbf{a}(\mathbf{x}_t), \quad
\mathbf{b}_t = \mathbf{b}(\mathbf{x}_t).
$$
:eqlabel:`eq_affine_recurrence`

展开 :eqref:`eq_affine_recurrence` 会将幂 $a^{t-s}$ 替换为中间衰减的累积乘积：

$$
\mathbf{h}_t = \sum_{s=1}^{t} \Big( \prod_{r=s+1}^{t} \mathbf{a}_r \Big)
\odot \mathbf{b}_s.
$$
:eqlabel:`eq_lr-unrolled-gated`

由于 $\mathbf{a}_t$ 和 $\mathbf{b}_t$ 只依赖于 $\mathbf{x}_t$，全部 $T$ 个衰减向量和写入向量都可以在递推运行之前跨整个序列并行计算出来。又因为每个 $\mathbf{a}_r \in (0, 1)^d$，过去的写入可以有选择地保留（$\mathbf{a}_r \approx \mathbf{1}$）或清空（$\mathbf{a}_r \approx \mathbf{0}$），而绝不会爆炸。

### 最小 GRU
:label:`subsec_mingru`

观察前一状态 $\mathbf{h}_{t-1}$ 进入 :numref:`sec_gru` 中标准 GRU 的三处位置：

$$
\begin{aligned}
\mathbf{z}_t &= \sigma(\mathbf{W}_{\textrm{xz}} \mathbf{x}_t + \underbrace{\mathbf{W}_{\textrm{hz}} \mathbf{h}_{t-1}}_{\textrm{(1)}} + \mathbf{b}_\textrm{z}),\\
\mathbf{r}_t &= \sigma(\mathbf{W}_{\textrm{xr}} \mathbf{x}_t + \underbrace{\mathbf{W}_{\textrm{hr}} \mathbf{h}_{t-1}}_{\textrm{(2)}} + \mathbf{b}_\textrm{r}),\\
\tilde{\mathbf{h}}_t &= \tanh\big(\mathbf{W}_{\textrm{xh}} \mathbf{x}_t + \underbrace{\mathbf{W}_{\textrm{hh}} (\mathbf{r}_t \odot \mathbf{h}_{t-1})}_{\textrm{(3)}} + \mathbf{b}_\textrm{h}\big),
\end{aligned}
$$

随后计算 $\mathbf{h}_t = \mathbf{z}_t \odot \mathbf{h}_{t-1} + (1 - \mathbf{z}_t) \odot \tilde{\mathbf{h}}_t$。删去三处标出的循环依赖（这同时完全去除了重置门 $\mathbf{r}_t$）便得到 :citet:`Feng.Tung.Ahmed.ea.2024` 提出的*最小 GRU*（*minGRU*）：

$$
\begin{aligned}
\mathbf{z}_t &= \sigma(\mathbf{W}_\textrm{z} \mathbf{x}_t + \mathbf{b}_\textrm{z}), \qquad
\tilde{\mathbf{h}}_t = \tanh(\mathbf{W}_\textrm{h} \mathbf{x}_t + \mathbf{b}_\textrm{h}), \\
\mathbf{h}_t &= \mathbf{z}_t \odot \mathbf{h}_{t-1} + (1 - \mathbf{z}_t) \odot \tilde{\mathbf{h}}_t.
\end{aligned}
$$
:eqlabel:`eq_mingru`

这就是一个仿射递推 :eqref:`eq_affine_recurrence`，其衰减为 $\mathbf{a}_t = \mathbf{z}_t$，写入为 $\mathbf{b}_t = (1 - \mathbf{z}_t) \odot \tilde{\mathbf{h}}_t$，将这一层的参数量从 $6d^2$ 削减到 $2d^2$。虽然单个 minGRU 层无法让门参考 $\mathbf{h}_{t-1}$ 中已有的内容，但将多个 minGRU 块与逐位置 MLP 堆叠，可以在不牺牲跨时间并行评估的前提下部分找回这种能力：每一层的门能看到下一层传上来的状态。这样每层获得一轮依赖状态的门控，而 GRU 在每个时间步都有一轮。:numref:`subsec_dn-state-tracking` 度量了固定轮数所做不到的事情。

## 并行扫描
:label:`subsec_parallel-scans`

### 复合仿射步骤

对所有 $t = 1, \ldots, T$ 朴素地计算展开和 :eqref:`eq_lr-unrolled-gated` 需要 $O(T^2)$ 次运算。我们转而利用函数复合的结合性。用一对 $(\mathbf{a}_t, \mathbf{b}_t)$ 表示步骤 $t$ 的仿射映射 $\mathbf{h} \mapsto \mathbf{a}_t \odot \mathbf{h} + \mathbf{b}_t$。先应用步骤 1 再应用步骤 2 得到 $\mathbf{a}_2 \odot (\mathbf{a}_1 \odot \mathbf{h} + \mathbf{b}_1) + \mathbf{b}_2$，这仍是另一个仿射映射，其系数为：

$$
(\mathbf{a}_1, \mathbf{b}_1) \bullet (\mathbf{a}_2, \mathbf{b}_2) =
(\mathbf{a}_1 \odot \mathbf{a}_2,\ \mathbf{a}_2 \odot \mathbf{b}_1 +
\mathbf{b}_2).
$$
:eqlabel:`eq_scan_combine`

由于函数复合满足结合律，且任意一段步骤的复合仍是同样大小的单个 $(\mathbf{a}, \mathbf{b})$ 对，从 $\mathbf{h}_0 = \mathbf{0}$ 计算 $\mathbf{h}_1, \ldots, \mathbf{h}_T$ 就归结为在 $\bullet$ 下的一次结合前缀*扫描*（scan）（$\mathbf{h}_t$ 从第 $t$ 个前缀的第二个分量读出）。

### 倍增调度

:numref:`fig_scan_tree` 展示了 :citet:`Hillis.Steele.1986` 在 $T = 8$ 步上的并行倍增调度。在第 $r = 0, 1, \ldots, \lceil \log_2 T \rceil - 1$ 轮中，每个位置与其后方相距步幅 $2^r$ 的位置复合。$\lceil \log_2 T \rceil$ 轮之后，每个位置都持有它的完整前缀。

![八步之上的并行扫描。每个方框显示其值复合了哪些步骤，
$(1{:}4)$ 表示步骤 1 到 4。每一轮中每个位置
与后方固定步幅处的位置复合（蓝色箭头），且步幅
逐轮翻倍；虚线箭头原样复制一个值。青色
方框持有完整前缀。在 $\log_2 8 = 3$ 轮后每个位置
都持有完整前缀。](../img/mdl-modernrnn-scan-tree.svg)
:label:`fig_scan_tree`

Hillis–Steele 倍增调度在 $\lceil \log_2 T \rceil$ 轮并行中执行 $O(T \log_2 T)$ 次复合，而 :citet:`Blelloch.1990` 的*工作高效*（work-efficient）上扫/下扫树状调度在 $2\lceil \log_2 T \rceil$ 轮逐步收缩的轮次中执行约 $2T$ 次复合。

:begin_tab:`pytorch`
我们将简洁的倍增调度写作 `associative_scan`。
:end_tab:

:begin_tab:`jax`
我们调用 XLA 内置的工作高效的 `jax.lax.associative_scan`。
:end_tab:

### 实现

`linear_scan` 沿时间轴（轴 1）计算 :eqref:`eq_affine_recurrence` 的所有状态 $\mathbf{h}_1, \ldots, \mathbf{h}_T$，并将可选的初始状态 $\mathbf{h}_0$ 折入第一次写入 $\mathbf{b}_1 \leftarrow \mathbf{a}_1 \odot \mathbf{h}_0 + \mathbf{b}_1$。

```{.python .input #ssm-implementation-1}
%%tab pytorch
def associative_scan(combine, elems):  #@save
    """All prefixes of elems under an associative combine; time is axis 1."""
    s = 1
    # Autograd keeps the tensors of every round for the backward pass
    while s < elems[0].shape[1]:  # Combine every position with the one s back
        earlier = tuple(x[:, :-s] for x in elems)
        later = tuple(x[:, s:] for x in elems)
        elems = tuple(torch.cat([x[:, :s], y], 1)
                      for x, y in zip(elems, combine(earlier, later)))
        s *= 2
    return elems

def linear_scan(a, b, h0=None):  #@save
    """All states of h_t = a_t * h_{t-1} + b_t; time is the second axis."""
    a = a.expand_as(b)  # Decays may omit axes on which they do not vary
    if h0 is not None:  # Fold the initial state into the first step
        b = torch.cat([a[:, :1] * h0.unsqueeze(1) + b[:, :1], b[:, 1:]], 1)
    def combine(earlier, later):
        (a1, b1), (a2, b2) = earlier, later
        return a1 * a2, a2 * b1 + b2
    return associative_scan(combine, (a, b))[1]
```

```{.python .input #ssm-implementation-1}
%%tab jax
def linear_scan(a, b, h0=None):  #@save
    """All states of h_t = a_t * h_{t-1} + b_t; time is the second axis."""
    a = jnp.broadcast_to(a, b.shape)  # Decays may omit axes; broadcast them
    if h0 is not None:  # Fold the initial state into the first step
        b = b.at[:, 0].add(a[:, 0] * h0)
    def combine(earlier, later):
        (a1, b1), (a2, b2) = earlier, later
        return a1 * a2, a2 * b1 + b2
    # Autograd keeps the intermediate results of the scan for the backward pass
    return jax.lax.associative_scan(combine, (a, b), axis=1)[1]
```

我们在长度 $T = 100$（非 2 的幂）上，将 `linear_scan` 与顺序逐步循环进行核对。

```{.python .input #ssm-implementation-2}
%%tab pytorch
def sequential_scan(a, b):
    h, states = torch.zeros_like(b[:, 0]), []
    for a_t, b_t in zip(a.unbind(1), b.unbind(1)):
        h = a_t * h + b_t
        states.append(h)
    return torch.stack(states, 1)

a, b = torch.rand(4, 100, 8), torch.randn(4, 100, 8)
print(f'max deviation: '
      f'{(linear_scan(a, b) - sequential_scan(a, b)).abs().max():.1e}')
```

```{.python .input #ssm-implementation-2}
%%tab jax
def sequential_scan(a, b):
    def step(h, ab):
        h = ab[0] * h + ab[1]
        return h, h
    # lax.scan steps through the leading axis, so time goes first
    ab = (jnp.swapaxes(a, 0, 1), jnp.swapaxes(b, 0, 1))
    return jnp.swapaxes(jax.lax.scan(step, jnp.zeros_like(b[:, 0]), ab)[1], 0, 1)

key_a, key_b = jax.random.split(d2l.get_key())
a = jax.random.uniform(key_a, (4, 100, 8))
b = jax.random.normal(key_b, (4, 100, 8))
print(f'max deviation: '
      f'{jnp.abs(linear_scan(a, b) - sequential_scan(a, b)).max():.1e}')
```

并行扫描与顺序循环的结果在 float32 舍入容差（$< 10^{-6}$）内一致。

## 线性循环语言模型

### 文本上的 minGRU

将 `linear_scan` 包裹在两个线性投影（$\mathbf{W}_\textrm{z}$ 和 $\mathbf{W}_\textrm{h}$）之外，即可将 `MinGRU` :eqref:`eq_mingru` 实现为 `d2l.SeqLM` 的即插即用序列混合器。

```{.python .input #ssm-a-linear-recurrent-language-model-1}
%%tab pytorch
class MinGRU(nn.Module):  #@save
    """The minimal GRU: its gate and candidate read only the input."""
    def __init__(self, num_inputs, num_hiddens):
        super().__init__()
        self.W_z = nn.Linear(num_inputs, num_hiddens)  # Update gate (decay)
        self.W_h = nn.Linear(num_inputs, num_hiddens)  # Candidate state
        d2l.init_lecun(self)

    def coefficients(self, X):
        """Decays a_t and writes b_t of the linear recurrence."""
        Z = torch.sigmoid(self.W_z(X))
        return Z, (1 - Z) * torch.tanh(self.W_h(X))

    def forward(self, X):  # X: (batch_size, num_steps, num_inputs)
        return linear_scan(*self.coefficients(X))
```

```{.python .input #ssm-a-linear-recurrent-language-model-1}
%%tab jax
class MinGRU(nnx.Module):  #@save
    """The minimal GRU: its gate and candidate read only the input."""
    def __init__(self, num_inputs, num_hiddens, *, rngs):
        self.W_z = nnx.Linear(num_inputs, num_hiddens, rngs=rngs)  # Decay
        self.W_h = nnx.Linear(num_inputs, num_hiddens, rngs=rngs)

    def coefficients(self, X):
        """Decays a_t and writes b_t of the linear recurrence."""
        Z = jax.nn.sigmoid(self.W_z(X))
        return Z, (1 - Z) * jnp.tanh(self.W_h(X))

    def __call__(self, X):  # X: (batch_size, num_steps, num_inputs)
        return linear_scan(*self.coefficients(X))
```

在字节级 WikiText-103 上，从门中删去 $\mathbf{h}_{t-1}$ 会损失多少建模质量？使用与 :numref:`subsec_deep-rnn` 完全相同的设置（4 个 `d2l.SeqLM` 块、128 字节窗口、1,000 步），我们先定义 `text_model` 和三个对比 `arms`：`GRU`（$d = 256$，$3.81\textrm{M}$ 参数）、等宽的 `minGRU`（$d = 256$，$2.76\textrm{M}$ 参数），以及加宽到参数量相等的 `minGRU`（`minGRU, d=302`，$3.81\textrm{M}$ 参数）：

```{.python .input #linear-recurrence-a-linear-recurrent-language-model-1}
%%tab pytorch
torch.set_float32_matmul_precision('high')  # fp32 matmuls may use tf32

def text_model(mixer, d):  # 256 byte values; four blocks of width d
    return d2l.SeqLM(256, d, [mixer(d) for _ in range(4)]).to(d2l.try_gpu())

gru = lambda d: d2l.Recurrent(d2l.init_lecun(nn.GRU(d, d, batch_first=True)))
min_gru = lambda d: MinGRU(d, d)
arms = {'GRU': (gru, 256), 'minGRU': (min_gru, 256),
        'minGRU, d=302': (min_gru, 302)}  # As many parameters as the GRU
```

```{.python .input #linear-recurrence-a-linear-recurrent-language-model-1}
%%tab jax
def text_model(mixer, d):  # 256 byte values; four blocks of width d
    rngs = nnx.Rngs(d2l.get_key())
    return d2l.SeqLM(256, d, [mixer(d, rngs) for _ in range(4)], rngs=rngs)

lecun = nnx.initializers.lecun_normal()  # For the recurrent matrices
gru = lambda d, rngs: nnx.RNN(
    nnx.GRUCell(d, d, recurrent_kernel_init=lecun, rngs=rngs), unroll=8)
min_gru = lambda d, rngs: MinGRU(d, d, rngs=rngs)
arms = {'GRU': (gru, 256), 'minGRU': (min_gru, 256),
        'minGRU, d=302': (min_gru, 302)}  # As many parameters as the GRU
```

我们加载 128 字节的 `WikiText103` 数据集，在全部三个 arms 上运行 `d2l.text_table`，并保留第一个训练好的 `minGRU` 模型以供后续检查：

```{.python .input #linear-recurrence-a-linear-recurrent-language-model-2}
%%tab pytorch, jax
data = d2l.WikiText103(batch_size=64, num_steps=128)
trained = d2l.text_table(text_model, arms, data)
model = trained['minGRU'][0]  # The model we look inside below
```

在等宽（$d = 256$）时，`minGRU` 落后 `GRU` 约 $0.05$ nats/byte（$1.35$ 对 $1.30$）；在参数量相等时（`minGRU, d=302`），它追回大约五分之二的差距（约 $1.33$），与 :numref:`subsec_deep-rnn` 中的普通 $\tanh$ RNN 并驾齐驱，同时优于注意力基线（$1.38$），并且是通过并行扫描而非顺序循环来训练的。

### 训练好的模型内部

为检查 `minGRU` 对其循环状态的依赖程度，我们在每步之前将状态清零（`StateReset`，因此 $\mathbf{h}_t = \mathbf{b}_t$ 只依赖于当前字节），评估训练好的 $d = 256$ 模型。

```{.python .input #ssm-a-linear-recurrent-language-model-4}
%%tab pytorch
class StateReset(nn.Module):
    """A minGRU layer whose state is reset to zero before every step."""
    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, X):
        return self.layer.coefficients(X)[1]

layers = model.mixers
loss = np.mean(d2l.loss_by_position(model, data))
model.mixers = nn.ModuleList([StateReset(layer) for layer in layers])
reset = np.mean(d2l.loss_by_position(model, data))
model.mixers = layers
print(f'validation loss: {loss:.3f} nats per byte, '
      f'with the state reset at every step: {reset:.3f}')
```

```{.python .input #ssm-a-linear-recurrent-language-model-4}
%%tab jax
class StateReset(nnx.Module):
    """A minGRU layer whose state is reset to zero before every step."""
    def __init__(self, layer):
        self.layer = layer

    def __call__(self, X):
        return self.layer.coefficients(X)[1]

layers = model.mixers
loss = np.mean(d2l.loss_by_position(model, data))
model.mixers = nnx.List([StateReset(layer) for layer in layers])
reset = np.mean(d2l.loss_by_position(model, data))
model.mixers = layers
print(f'validation loss: {loss:.3f} nats per byte, '
      f'with the state reset at every step: {reset:.3f}')
```

将状态清零使验证损失从 $1.35$ nats/byte 升到 $2.48$ nats/byte（基本就是 :numref:`sec_gpt` 中 $2.45$ nats/byte 的经验字节二元组基线），证实有超过 $1.1$ nats/byte 来自状态中携带的上下文。

我们还可以检查训练前后第一个块中更新门衰减 $\mathbf{z}_t$ 的分布。向 `d2l.SeqLM` 添加 `first_mixer_input`，即可提取送入第一个混合器的归一化词元嵌入。

```{.python .input #ssm-a-linear-recurrent-language-model-5}
%%tab pytorch, jax
@d2l.add_to_class(d2l.SeqLM)  #@save
def first_mixer_input(self, X):
    """What the first mixer reads: the normalized token embeddings."""
    return self.norms[0](self.embedding(X))
```

将一个验证小批分别送入未训练的 `minGRU` 和训练好的 `model` 的 `first_gates`，统计更新门超过 $0.5$、$0.9$ 和 $0.99$ 的比例：

```{.python .input #ssm-a-linear-recurrent-language-model-6}
%%tab pytorch
def first_gates(model, X):  # Gates of the first layer
    return model.mixers[0].coefficients(model.first_mixer_input(X))[0]

X, _ = next(iter(data.val_dataloader()))  # Validation text
X = X.to(next(model.parameters()).device)
with torch.inference_mode():
    Z_init = first_gates(text_model(min_gru, 256), X)  # Untrained
    Z = first_gates(model, X)
print('gate above  half-life in steps  share at initialization  trained')
for g in (0.5, 0.9, 0.99):
    print(f'{g:10}  {math.log(2) / -math.log(g):17.0f}  '
          f'{(Z_init > g).float().mean():23.1%}  '
          f'{(Z > g).float().mean():7.1%}')
```

```{.python .input #ssm-a-linear-recurrent-language-model-6}
%%tab jax
def first_gates(model, X):  # Gates of the first layer
    return model.mixers[0].coefficients(model.first_mixer_input(X))[0]

X = jnp.asarray(next(iter(data.val_dataloader()))[0])  # Validation text
Z_init = first_gates(text_model(min_gru, 256), X)  # Untrained
Z = first_gates(model, X)
print('gate above  half-life in steps  share at initialization  trained')
for g in (0.5, 0.9, 0.99):
    print(f'{g:10}  {math.log(2) / -math.log(g):17.0f}  '
          f'{(Z_init > g).mean():23.1%}  {(Z > g).mean():7.1%}')
```

训练使半衰期 $\ge 7$ 字节（$g > 0.9$）的门的比例增长十倍以上（从约 $1\%$ 到约 $18\%$），与 128 字节窗口所需的词级时间尺度相匹配；而由于零偏置初始化，几乎没有门达到 $g > 0.99$（半衰期 69 字节）。

## 相对注意力的开销
:label:`subsec_linear-recurrence-cost`

### 工作量、深度与内存

:numref:`tab_linear-recurrence-cost` 比较了宽度 $d$ 的一层在 $T$ 个词元上的渐近训练工作量、顺序深度以及自回归生成状态。

:宽度 $d$ 的一层在 $T$ 个词元上的开销（忽略常数因子）。
:label:`tab_linear-recurrence-cost`

| 层 | 训练工作量 | 顺序步数 | 生成时内存 |
| :-- | :-- | :-- | :-- |
| GRU，一次一步 | $T d^2$ | $T$ | $d$ |
| minGRU，倍增扫描 | $T d^2 + T d \log_2 T$ | $\log_2 T$ | $d$ |
| minGRU，工作高效扫描 | $T d^2 + T d$ | $2 \log_2 T$ | $d$ |
| 因果注意力 | $T d^2 + T^2 d$ | 少数几次矩阵乘 | $2 T d$ |

`GRU` 和 `minGRU` 都执行 $O(Td^2)$ 的投影工作量，并在解码时携带 $O(d)$ 的状态向量，但 `minGRU` 将顺序训练深度从 $T$ 次矩阵-向量步骤降为 $O(\log_2 T)$ 轮逐元素扫描。因果注意力在训练时有 $O(1)$ 的顺序深度，但其注意力分数与混合工作随 $O(T^2 d)$ 二次增长（在 $T \approx 4d$ 附近超过其 $8Td^2$ 的投影 FLOPs），其推理 KV 缓存也随 $2Td$ 线性增长。

### 实测开销

为了看这些扩展规律在真实硬件上何处交叉，我们在宽度 $d = 256$、float16 下计时一次前向加反向传播，保持每批总词元数固定为 $B \times T = 65{,}536$，让序列长度 $T$ 从 $512$ 扫到 $16{,}384$。总词元数固定时，开销对 $T$ 严格线性的层曲线是平的，而由 $O(T)$ 顺序步骤或 $O(T^2)$ 两两工作量主导的层，每令 $T$ 翻倍其运行时间也会翻倍。

```{.python .input #linear-recurrence-cost-against-attention-1}
%%tab pytorch
d, tokens = 256, 65536  # Width; tokens per call, in sequences of length T
device, half = d2l.try_gpu(), torch.float16  # 16-bit floats throughout
timed = {'GRU': d2l.Recurrent(nn.GRU(d, d, batch_first=True)),
         'minGRU': torch.compile(MinGRU(d, d)),
         'attention': d2l.CausalAttention(d, num_heads=4)}
for layer in timed.values():
    layer.to(device, half)

def time_call(layer, T):
    """Milliseconds for a forward and backward pass over tokens / T
    sequences of length T."""
    X = torch.randn(tokens // T, T, d, device=device, dtype=half,
                    requires_grad=True)
    return 1000 * d2l.Benchmark(lambda: layer(X).float().sum().backward(),
                                warmup=1, repeats=3).time
```

```{.python .input #linear-recurrence-cost-against-attention-1}
%%tab jax
class FusedAttention(d2l.CausalAttention):
    """Causal attention through cuDNN's fused kernel."""
    @staticmethod
    def attend(q, k, v):
        return jax.nn.dot_product_attention(q, k, v, is_causal=True,
                                            implementation='cudnn')

d, tokens = 256, 65536  # Width; tokens per call, in sequences of length T
half, rngs = jnp.float16, nnx.Rngs(d2l.get_key())  # 16-bit floats
timed = {'GRU': nnx.RNN(nnx.GRUCell(d, d, recurrent_kernel_init=lecun,
                                    param_dtype=half, rngs=rngs), unroll=8),
         'minGRU': MinGRU(d, d, rngs=rngs),
         'attention': FusedAttention(d, num_heads=4, rngs=rngs)}
for layer in timed.values():  # Every weight in 16 bits
    params = nnx.state(layer, nnx.Param)
    nnx.update(layer, jax.tree.map(lambda p: p.astype(half), params))

@nnx.jit
def forward_backward(layer, X):
    loss = lambda layer, X: layer(X).astype(jnp.float32).sum()
    return nnx.grad(loss, argnums=(0, 1))(layer, X)

def time_call(layer, T):
    """Milliseconds for a forward and backward pass over tokens / T
    sequences of length T."""
    X = jax.random.normal(d2l.get_key(), (tokens // T, T, d), half)
    return 1000 * d2l.Benchmark(lambda: forward_backward(layer, X),
                                warmup=1, repeats=3).time
```

让 `time_call` 扫过序列长度 $T \in \{512, 1024, 2048, 4096, 8192, 16384\}$，在对数-对数坐标下比较 `GRU`、`minGRU` 和 `attention` 的实际运行时间：

```{.python .input #linear-recurrence-cost-against-attention-2}
%%tab pytorch, jax
lengths = [512, 1024, 2048, 4096, 8192, 16384]
times = {name: [time_call(layer, T) for T in lengths]
         for name, layer in timed.items()}
print('T        ', *(f'{T:>7d}' for T in lengths))
for name, ms in times.items():
    print(f'{name:9s}', *(f'{t:7.1f}' for t in ms))
d2l.plot(lengths, list(times.values()), 'sequence length',
         'milliseconds per call', legend=list(times), xscale='log',
         yscale='log', figsize=(4.5, 3))
```

实测的扩展曲线与 :numref:`tab_linear-recurrence-cost` 相符：

- **`GRU`：** 在每个长度上都是最慢的，从 $T = 512$ 到 $16{,}384$ 增长超过 $15\times$，因为它的 $T$ 个顺序步骤无法跨时间并行。
- **`minGRU`：** 在整个 32 倍的序列长度增长范围上几乎持平。
- **`attention`：** 在 $T \approx 2{,}048$ 之前（此时 $O(Td^2)$ 投影和内存流量占主导）几乎持平，一旦 $O(T^2 d)$ 注意力项接管，便向上弯曲，趋于每次翻倍 $2\times$。

:begin_tab:`pytorch`
`minGRU` 的倍增扫描增长不到 $50\%$；起初更快的 `attention` 在 $T = 4{,}096$ 附近被它反超，到 $T = 16{,}384$ 时落后约 $2.5\times$。
:end_tab:

:begin_tab:`jax`
`minGRU` 的工作高效扫描保持平稳，在每个长度上都比 `attention` 快，在 $T = 16{,}384$ 时约快 $14\times$。
:end_tab:

`minGRU` 仍然缺少的，是一种结构化的方式来初始化并控制多时间尺度的记忆——这正是 :numref:`sec_ssm` 通过连续时间状态空间模型要解决的问题。

## 小结

从循环层的门中去掉前一状态 $\mathbf{h}_{t-1}$，得到仿射递推 $\mathbf{h}_t = \mathbf{a}_t \odot \mathbf{h}_{t-1} + \mathbf{b}_t$，其步骤可通过 $(\mathbf{a}_1, \mathbf{b}_1) \bullet (\mathbf{a}_2, \mathbf{b}_2) = (\mathbf{a}_1 \odot \mathbf{a}_2, \mathbf{a}_2 \odot \mathbf{b}_1 + \mathbf{b}_2)$ 按结合律复合。结合扫描在训练时以 $O(\log_2 T)$ 轮并行求出全部 $T$ 个状态，同时在解码时保留 $O(1)$ 状态的顺序更新。将这一简化应用于 GRU 得到 `MinGRU`，它在字节级 WikiText-103 上与参数量匹配的普通 RNN 相当（落后完整 GRU 约 $0.03$ nats/byte），同时在至多 $16{,}384$ 个词元上以近乎恒定的每词元时间训练——比顺序 GRU 快一个数量级以上，在长上下文时比二次复杂度的注意力快数倍。

## 练习

1. **复合下的封闭性。** 并行扫描需要的不只是
   结合律：任意一段步骤的复合必须能用与单个步骤一样多的数字来描述，
   这样每次复合的开销才相同。
    1. 将 :eqref:`eq_scan_combine` 推广到递推
       $\mathbf{h}_t = \mathbf{A}_t \mathbf{h}_{t-1} + \mathbf{b}_t$，其中
       $\mathbf{A}_t \in \mathbb{R}^{d \times d}$ 为稠密矩阵，并保持每个
       乘积的因子顺序正确。数一数一次复合和一次顺序步骤的乘加次数。
       在 $T = 4096$、$d = 64$ 下，将倍增扫描的总工作量（约
       $T \log_2 T$ 次复合）与循环的总工作量相比较。这一比较对稠密
       转移矩阵有何启示？
    1. 对于标量步骤 $h \mapsto \tanh(w_t h + c_t)$，证明当
       $w_1, w_2 \neq 0$ 时，两个步骤的复合不具有
       $h \mapsto \tanh(w h + c)$ 的形式（对任何 $w$ 和 $c$）。扫描需要
       存储什么才能表示 $k$ 个步骤的复合？

1. [code] **直接路径。** 对于标量衰减，展开和
   :eqref:`eq_lr-unrolled-gated` 无需扫描即可求值，只需累积乘积
   $P_t = a_1 a_2 \cdots a_t$ 和一次累积求和。
    1. 证明 $h_t = P_t \sum_{s=1}^{t} b_s / P_s$。用库函数
       `cumprod` 和 `cumsum` 实现它，并在 0.9 附近采样的衰减上于
       32 位浮点下与 `linear_scan` 比较。它在什么长度上失效，
       而扫描为何在那里不失效？
    1. :citet:`Feng.Tung.Ahmed.ea.2024` 通过对衰减和写入取对数、
       将求和替换为累积 log-sum-exp 来修补该公式。实现这一修补。
       它对写入的符号有什么要求，作者又是如何安排的？

1. [code] **候选的非线性。** `MinGRU` 在候选
   $\tilde{\mathbf{h}}_t$ 上保留了 $\tanh$，而
   :citet:`Feng.Tung.Ahmed.ea.2024` 使用线性候选。
    1. 从 $\mathbf{h}_0 = \mathbf{0}$ 出发，把 $\mathbf{h}_t$ 的每个坐标写成候选
       $\tilde{\mathbf{h}}_1, \ldots, \tilde{\mathbf{h}}_t$ 的加权和。证明
       权重非负且总和至多为一，并推导一个对所有长度都成立的
       $|\mathbf{h}_t|$ 的界（有 $\tanh$ 和没有 $\tanh$ 两种情形）。
    1. 去掉 $\tanh$，用 `d2l.train_text` 将本节的语言模型训练两次，
       并将其验证损失与 `MinGRU` 的两次运行比较。这一差异是否大于
       各次运行之间的波动？将你的观察与该界联系起来。

1. [code] **状态传递。** `linear_scan` 接受一个初始状态，因此
   长序列可以分段处理。
    1. 将长度 $T$ 的序列切成长度 $\tau$ 的块，从上一块的最终状态出发
       对每块运行扫描，并验证拼接后的状态与对整个序列的
       一次调用相匹配。
    1. 现在在每个块边界处停止经由所携带状态的梯度。
       状态本身不变。损失在第 $t$ 步的梯度中哪些贡献消失了，训练好的模型在生成文本时
       还能利用哪些依赖？将其与截断的沿时间反向传播
       （:numref:`sec_bptt`）进行比较。

1. [code] **工作高效的扫描。** ● 递归调度比倍增调度
   做的工作更少：先复合相邻的对，使序列减半；再递归扫描
   半长的序列，得到每隔一个的前缀；然后对每个剩余前缀再做一次复合得到。
    1. 对 $T = 2^k$，数出每种调度的复合次数与复合轮数，并在
       $T = 16384$ 时将两者与循环的 $T - 1$ 步相比较。
    1. 用切片实现两种调度，都与 `sequential_scan` 核对，并在
       :numref:`subsec_linear-recurrence-cost` 的测量所用长度上计时。
       时间之比是否遵循复合次数之比？解释为什么在短长度上可能不遵循。

[Discussions](https://d2l.discourse.group/t/36885)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §12.3]{.kicker}

线性递推与并行结合扫描<br>**仿射状态转移 · 最小 GRU（minGRU）· 结合前缀扫描 · 与注意力的复杂度对比**
:::
:::

::: {.slide title="非线性递推的 GPU 并行性瓶颈"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **顺序瓶颈：** 在 $T = 4{,}096$ 个词元上，非线性 GRU 要启动 $4{,}096$ 个串行步骤，因为步骤 $t$ 要在 $\tanh(\cdot)$ 内等待 $\mathbf{h}_{t-1}$。
- **线性化突破：** 从门中去掉 $\mathbf{h}_{t-1}$ 使转移成为仿射的（$\mathbf{h}_t = \mathbf{a}_t \odot \mathbf{h}_{t-1} + \mathbf{b}_t$）。
- **对数深度：** 仿射转移按结合律复合，只需 $\log_2 4{,}096 = 12$ 轮并行。
:::

::: {.col .fig .big}
@fig:ch12-mrnn-seq-vs-parallel-gpu
:::
:::
:::

::: {.slide title="作为指数移动和的标量线性递推"}
[线性递推基础]{.kicker}

::: {.cols .vc}
::: {.col}
$$h_t = a\, h_{t-1} + x_t = \sum_{s=1}^{t} a^{t-s} x_s$$

- **脉冲响应：** $s=1$ 处的单位脉冲以 $a^{t-1}$ 几何衰减，半衰期 $\tau_{1/2} = \ln 2 / \ln(1/a)$。
- **前向-后向对称：** 后向敏感度 $\partial h_t / \partial x_s = a^{t-s}$ 与前向保留权重完全相同。
:::

::: {.col .fig}
@fig:ch12-mrnn-scalar-ema-impulse
:::
:::
:::

::: {.slide title="依赖输入的仿射向量递推"}
[时变衰减]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{h}_t = \mathbf{a}(\mathbf{x}_t) \odot \mathbf{h}_{t-1} + \mathbf{b}(\mathbf{x}_t)$$

- **并行预计算：** 由于 $\mathbf{a}_t, \mathbf{b}_t$ 只依赖于 $\mathbf{x}_t$，全部 $T$ 个门和写入可由一次批量 GEMM 算出。
- **选择性时钟门控：** 显著词元取 $a_{t,i} \approx 0$ 以写入新事实；填充词元取 $a_{t,i} \approx 1$ 使记忆冻结而不衰减。
:::

::: {.col .fig}
@fig:ch12-mrnn-affine-precompute
:::
:::
:::

::: {.slide title="从标准 GRU 推导最小 GRU（minGRU）"}
[minGRU 架构]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{z}_t = \sigma(\mathbf{W}_\textrm{z}\mathbf{x}_t + \mathbf{b}_\textrm{z}), \quad \mathbf{h}_t = \mathbf{z}_t \odot \mathbf{h}_{t-1} + (1 - \mathbf{z}_t) \odot \tilde{\mathbf{h}}_t$$

- **删去循环门输入：** 从标准 GRU 中去掉 $\mathbf{W}_{\textrm{hz}}\mathbf{h}_{t-1}$、$\mathbf{W}_{\textrm{hr}}\mathbf{h}_{t-1}$ 和 $\mathbf{W}_{\textrm{hh}}(\mathbf{r}_t \odot \mathbf{h}_{t-1})$（Feng et al., 2024）。
- **紧凑且可直接扫描：** 参数量削减 $3\times$（$6d^2 \to 2d^2$），并直接符合 $\mathbf{h}_t = \mathbf{a}_t \odot \mathbf{h}_{t-1} + \mathbf{b}_t$。
:::

::: {.col .fig}
@fig:ch12-mrnn-gru-to-mingru
:::
:::
:::

::: {.slide title="单个线性层失去了什么——深度又找回了什么"}
[表达力权衡]{.kicker}

::: {.cols .vc}
::: {.col}
- **单层盲区：** 由于 $\mathbf{z}_t = \sigma(\mathbf{W}_\textrm{z}\mathbf{x}_t + \mathbf{b}_\textrm{z})$ 无法查看 $\mathbf{h}_{t-1}$，单层 `minGRU` 无法判断某个记忆槽是否已满，会在后续数位上覆写。
- **深度为每层增加一轮状态调节：** 在 2 块堆叠中，第 1 层的状态 $\mathbf{h}_t^{(1)}$ 概括了历史，使第 2 层的门 $\mathbf{z}_t^{(2)}$ 能锁定记忆槽，同时保持并行扫描训练。
:::

::: {.col .fig .big}
@fig:ch12-mrnn-depth-restores-gating
:::
:::
:::

::: {.slide title="仿射状态转移的结合复合"}
[并行扫描的代数]{.kicker}

::: {.cols .vc}
::: {.col}
$$(\mathbf{a}_1, \mathbf{b}_1) \bullet (\mathbf{a}_2, \mathbf{b}_2) = (\mathbf{a}_1 \odot \mathbf{a}_2,\; \mathbf{a}_2 \odot \mathbf{b}_1 + \mathbf{b}_2)$$

- **复合下的封闭性：** 复合两个仿射步骤 $f_2(f_1(\mathbf{h}))$ 得到宽度 $d$ 的单个仿射对 $(\mathbf{A}, \mathbf{B})$，工作量是 $O(d)$ 的逐元素运算。
- **满足结合律（不满足交换律）：** 分组顺序无关紧要，从而可以跨时间做并行树形归约。
:::

::: {.col .fig}
@fig:ch12-mrnn-affine-combine-op
:::
:::
:::

::: {.slide title="Hillis–Steele 并行倍增扫描调度"}
[并行前缀扫描]{.kicker}

::: {.cols .vc}
::: {.col}
- **倍增步幅调度（Hillis & Steele, 1986）：** 在第 $r = 0, 1, \ldots, \lceil \log_2 T \rceil - 1$ 轮中，每个满足 $t > 2^r$ 的位置与位置 $t - 2^r$ 并行复合：
  $$\text{stride } s = 1 \to 2 \to 4 \to \cdots \to 2^{\lceil\log_2 T\rceil - 1}$$
- **倍增与工作高效树的对比：** Hillis–Steele 在 $\lceil \log_2 T \rceil$ 轮中执行 $O(T \log_2 T)$ 次复合，而 Blelloch 的上扫/下扫树（Blelloch, 1990）在 $2\lceil \log_2 T \rceil$ 轮中执行约 $2T$ 次复合。
:::

::: {.col .fig}
![](../img/mdl-modernrnn-scan-tree.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="实现 associative_scan 与 linear_scan" only="pytorch"}
[扫描代码架构]{.kicker}

`associative_scan` 以倍增步幅 $s = 1, 2, 4, \ldots$ 切出 `earlier = x[:, :-s]` 与 `later = x[:, s:]`：

```{.python #linear-recurrence-exercises-1}
s = 1
while s < elems[0].shape[1]:  # Combine every position with the one s steps back
    earlier, later = tuple(x[:, :-s] for x in elems), tuple(x[:, s:] for x in elems)
    elems = tuple(torch.cat([x[:, :s], y], 1) for x, y in zip(elems, combine(earlier, later)))
    s *= 2
```

- **处理初始状态（`h0`）：** `linear_scan(a, b, h0)` 在启动前缀扫描前，将非零初始状态 $\mathbf{h}_0$ 折入第一步的写入（$\mathbf{b}_1 \leftarrow \mathbf{a}_1 \odot \mathbf{h}_0 + \mathbf{b}_1$），从而支持逐块的状态传递。
:::

::: {.slide title="用 jax.lax.associative_scan 实现 linear_scan" only="jax"}
[扫描代码架构]{.kicker}

`linear_scan` 将仿射的 `combine` 交给 XLA 工作高效的 `jax.lax.associative_scan`：

@-ssm-implementation-1

- **处理初始状态（`h0`）：** `linear_scan(a, b, h0)` 在启动前缀扫描前，将非零初始状态 $\mathbf{h}_0$ 折入第一步的写入（$\mathbf{b}_1 \leftarrow \mathbf{a}_1 \odot \mathbf{h}_0 + \mathbf{b}_1$），从而支持逐块的状态传递。
:::

::: {.slide title="用顺序逐步执行验证并行扫描"}
[扫描实现]{.kicker}

`linear_scan(a, b, h0)` 将可选的初始状态 $\mathbf{h}_0$ 折入第一次写入（$\mathbf{b}_1 \leftarrow \mathbf{a}_1 \odot \mathbf{h}_0 + \mathbf{b}_1$），并沿时间轴运行结合前缀扫描：

```{.python #linear-recurrence-exercises-2}
def combine(earlier, later):
    (a1, b1), (a2, b2) = earlier, later
    return a1 * a2, a2 * b1 + b2
```

@!ssm-implementation-2

::: {.d2l-note}
即使在非 2 的幂的长度（$T = 100$）上，并行扫描与顺序循环也只在 `float32` 舍入误差（约 $10^{-7}$）内不同。
:::
:::

::: {.slide title="在字节级 WikiText-103 上评估 minGRU"}
[语言建模基准]{.kicker}

使用我们的 4 块 `SeqLM` 基准（$128$ 字节窗口、$1{,}000$ 步 AdamW），我们比较 `GRU`（$d = 256$）、`minGRU`（$d = 256$）与参数量匹配的 `minGRU, d=302`（$3.81\text{M}$ 参数）：

@!linear-recurrence-a-linear-recurrent-language-model-2

::: {.d2l-note}
等宽时（$2.76\text{M}$ 对 $3.81\text{M}$ 参数），`minGRU` 落后 `GRU` 约 $0.05$ nats/byte（$1.35$ 对 $1.30$）；参数量匹配（`minGRU, d=302`）时差距缩小到约 $0.03$ nats/byte，同时优于注意力基线（$1.38$）。
:::
:::

::: {.slide title="探查状态效用：状态清零消融"}
[训练好的模型内部]{.kicker}

`minGRU` 的预测质量有多少来自 $\mathbf{h}_{t-1}$ 携带的上下文，又有多少来自残差流中当前词元的特征？我们在每一步强制 $\mathbf{h}_{t-1} = \mathbf{0}$ 的条件下评估训练好的模型（`StateReset`，因此 $\mathbf{h}_t = \mathbf{b}_t$）：

@!ssm-a-linear-recurrent-language-model-4

- **超过 1.1 nats/byte 来自循环记忆：** 将状态清零使验证损失从 **$1.35$** 升到 **$2.48$ nats/byte**——完全回落到经验字节二元组基线（$2.45$ nats/byte）。
:::

::: {.slide title="训练如何改变门半衰期的分布"}
[门的时间尺度分析]{.kicker}

在 $1{,}000$ 个训练步之前和之后，于一个验证小批上检查第一个 `minGRU` 块的更新门 $\mathbf{z}_t \in (0, 1)^d$：

@!ssm-a-linear-recurrent-language-model-6

- **词级记忆的出现：** 初始化时（$\mathbf{b}_\textrm{z} = \mathbf{0}$），只有 $1\%$–$2\%$ 的门超过 $0.9$（半衰期 $\ge 7$ 字节）；训练使这一比例扩大十倍以上，达到约 $18\%$。
- **为何几乎没有门超过 $0.99$（半衰期 $69$ 字节）：** 在 128 字节窗口上，局部词与短语上下文主导了损失，而零偏置初始化离 $0.99$–$0.999$ 区间很远——这一局限由 §{sec_ssm} 直接处理。
:::

::: {.slide title="渐近复杂度：GRU、扫描与注意力对比"}
[工作量、深度与内存]{.kicker}

::: {.cols .vc}
::: {.col}
- **顺序 `GRU`：** $\Theta(T d^2)$ FLOPs，跨 $\Theta(T)$ 个串行步骤，生成状态为 $\Theta(d)$。
- **并行 `minGRU` 扫描：** 在 $\Theta(\log_2 T)$ 深度内完成 $\Theta(T d^2)$ 的投影 FLOPs，同时保持 $\Theta(d)$ 的推理状态。
- **因果注意力的交叉点：** 一旦 $\mathbf{T > 4d}$，两两注意力分数（$2T^2 d$）就超过投影（$8Td^2$）。
:::

::: {.col .fig .big}
@fig:ch12-mrnn-complexity-crossover
:::
:::
:::

::: {.slide title="序列长度扩展到 16,384 的实测运行时间"}
[硬件基准]{.kicker}

在 `float16`、宽度 $d = 256$ 下，保持每批总词元数为 $B \times T = 65{,}536$、让 $T$ 从 $512$ 扫到 $16{,}384$ 时，一次前向加反向传播的运行时间（ms）：

@!linear-recurrence-cost-against-attention-2
:::

::: {.slide title="倍增扫描的内存流量与二次注意力" only="pytorch"}
[PyTorch 扩展性分析]{.kicker}

在每批总词元数固定为 $B \times T = 65{,}536$ 时，理想的线性时间层曲线完全水平：

- **顺序 `GRU`（$O(T)$ 深度）：** 在每个长度上都是最慢的，从 $T = 512$ 到 $16{,}384$ 增长超过 $15\times$，因为 $T$ 翻倍会使有依赖的核步骤数翻倍，同时批并行度 $B$ 减半。
- **编译后的 `minGRU`（倍增扫描）：** 执行 $\lceil \log_2 T \rceil$ 次内存遍历（$T = 512$ 时 $9$ 轮，$T = 16{,}384$ 时 $14$ 轮），在序列长度增长 $32\times$ 的范围内上升不到 $50\%$。
- **因果 `attention`（$O(T^2 d)$ 工作量）：** 在投影与固定开销占主导时直到 $T = 2{,}048$ 都保持平坦，在 $T = 4{,}096$ 附近与倍增扫描交叉，随后每次翻倍爬升约 $2\times$——到 **$T = 16{,}384$ 时落后 `minGRU` $2.5\times$**。
:::

::: {.slide title="工作高效的 XLA 扫描与融合 cuDNN 注意力" only="jax"}
[JAX 扩展性分析]{.kicker}

在每批总词元数固定为 $B \times T = 65{,}536$ 时，理想的线性时间层曲线完全水平：

- **顺序 `GRU`（$O(T)$ 深度）：** 在每个长度上都是最慢的，从 $T = 512$ 到 $16{,}384$ 增长超过 $15\times$，因为 $T$ 翻倍会使顺序扫描步数翻倍，同时批大小 $B$ 减半。
- **工作高效的 `minGRU`（`jax.lax.associative_scan`）：** 无论 $T$ 多大都执行约 $2T$ 次逐元素复合，在**序列长度增长 $32\times$ 的范围内保持完全平坦（约 $1.2\text{ ms}$）**，并在每个长度上都快于注意力。
- **cuDNN `FusedAttention`（$O(T^2 d)$ 工作量）：** 直到 $T = 2{,}048$ 都平坦，此后一旦二次的两两混合占主导便向上弯曲，趋于每次翻倍 $2\times$——到 **$T = 16{,}384$ 时落后 `minGRU` 约 $14\times$**。
:::

::: {.slide title="概念检查：扫描深度、封闭性与交叉点"}
[检验你的理解]{.kicker}

回答以下关于线性递推与并行扫描的三个问题：

1. 对长度为 $T = 16{,}384$ 的序列，Hillis–Steele 倍增扫描需要多少轮并行（相比之下顺序循环要多少步）？$(0.5, 1) \bullet (0.5, 2)$ 的二元复合结果是什么？
2. 稠密矩阵转移 $\mathbf{h}_t = \mathbf{A}_t \mathbf{h}_{t-1} + \mathbf{b}_t$（$\mathbf{A}_t \in \mathbb{R}^{d \times d}$）在 $d = 256$ 时为何昂贵到无法扫描，尽管矩阵复合也满足结合律？
3. 在我们的固定词元基准（$B \times T = 65{,}536$，$d = 256$）中，`GRU` 的总 FLOPs $B T d^2$ 明明不变，为何 $T$ 每翻倍其运行时间也翻倍？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. $\log_2 16{,}384 = \mathbf{14\text{ rounds}}$（对比 $16{,}383$ 个顺序步骤）；$(0.5, 1) \bullet (0.5, 2) = (0.5 \times 0.5,\; 0.5 \times 1 + 2) = \mathbf{(0.25, 2.5)}$。
2. 复合两个稠密转移需要一次矩阵-矩阵乘积 $\mathbf{A}_2 \mathbf{A}_1$，其代价是 $O(d^3)$ FLOPs，而非 $O(d)$ 次逐元素乘法（每次复合的工作量多出 $d^2 = 65{,}536\times$）。
3. `GRU` 的每一步都要等待 $\mathbf{h}_{t-1}$，并支付固定的核启动/同步延迟，因此 $T$ 翻倍会使顺序关键路径延迟翻倍。
:::
:::

::: {.slide title="小结：线性递推与结合扫描"}
[关键要点]{.kicker}

| 机制 / 模型 | 数学定义 | 关键的扩展性与建模性质 |
| :--- | :--- | :--- |
| **仿射向量递推** | $\mathbf{h}_t = \mathbf{a}_t \odot \mathbf{h}_{t-1} + \mathbf{b}_t$ | 展开为 $\sum_{s \le t} (\prod_{r=s+1}^t \mathbf{a}_r) \odot \mathbf{b}_s$；前向与梯度以相同速率衰减 |
| **最小 GRU（`MinGRU`）** | $\mathbf{z}_t = \sigma(\mathbf{W}_\textrm{z}\mathbf{x}_t + \mathbf{b}_\textrm{z})$, $\mathbf{b}_t = (1-\mathbf{z}_t)\odot\tilde{\mathbf{h}}_t$ | 从门中去掉 $\mathbf{h}_{t-1}$（$2d^2$ 参数）；等宽时落后 GRU $0.03$ nats/byte |
| **结合复合（$\bullet$）** | $(\mathbf{a}_1, \mathbf{b}_1) \bullet (\mathbf{a}_2, \mathbf{b}_2) = (\mathbf{a}_1 \odot \mathbf{a}_2, \mathbf{a}_2 \odot \mathbf{b}_1 + \mathbf{b}_2)$ | 以 $O(d)$ 的工作量把任意一段步骤压缩为宽度 $d$ 的单个对 |
| **倍增扫描与树状扫描** | $\lceil \log_2 T \rceil$ 对 $2\lceil \log_2 T \rceil$ 轮并行 | $O(T \log T)$ 对 $O(T)$ 次复合；直到 $T = 16{,}384$ 运行时间都平坦 |
| **注意力交叉点** | $8Td^2$ 投影对 $2T^2 d$ 注意力分数 | 一旦 $T \gtrsim 4d$，二次注意力代价便占主导，且每词元随 $T$ 线性增长 |
:::

