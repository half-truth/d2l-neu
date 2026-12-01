# 门控循环网络
:label:`sec_lstm`

:numref:`sec_rnn-scratch` 中的朴素循环网络能生成可辨识的单词与标点，但其语法一旦超过寥寥几个词便会瓦解。考虑预测 *“the keys to the cabinet in the hall”* 之后的动词：要选 *“are”* 而非 *“is”*，就必须记住 30 个字符之前的 *“keys”* 是复数。由于朴素 RNN 在每一步都用同一个循环矩阵与 $\tanh$ 非线性覆写整个状态，前向信号与反向梯度都会在数十步内迅速衰减。循环网络怎样才能记住它读到过的、跨越数百步之远的内容？

20 世纪 90 年代末提出的解决方案是：让网络通过一个*门*（gate），逐单元、逐步地决定保留自身状态的哪个比例——门是由当前输入与前一状态算出的取值在 $(0, 1)$ 中的向量。若某个单元的门始终接近 $1$，它就能在跨越该步时几乎原封不动地传递所存内容与反向梯度。下面我们构建两种经典的门控架构——长短期记忆网络（LSTM）与门控循环单元（GRU），并在合成延迟回忆任务以及 :numref:`chap_transformers` 的字节级 WikiText-103 基准上评估它们。门虽然解决了长程保持问题，但其对前一状态的依赖仍然迫使训练逐步顺序进行；:numref:`sec_linear-recurrence` 将消除这一瓶颈。

本章中我们用列向量书写单条序列的公式，而代码则用行向量处理成批的序列。

```{.python .input #lstm-gated-recurrent-networks}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #lstm-gated-recurrent-networks}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 门

### 梯度消失

回顾 :numref:`subsec_bptt_analysis` 中梯度如何在隐藏状态为 $\mathbf{h}_t \in \mathbb{R}^d$ 的朴素 RNN 中传播：

$$\mathbf{h}_t = \tanh(\mathbf{W}_\textrm{hh} \mathbf{h}_{t-1} +
\mathbf{W}_\textrm{xh} \mathbf{x}_t + \mathbf{b}_\textrm{h}).$$

对 $\mathbf{h}_{t-k}$ 的扰动传到 $\mathbf{h}_t$ 时，要乘上一串 $k$ 个逐步 Jacobian $\mathbf{J}_s = \textrm{diag}(1 - \mathbf{h}_s^2)\,\mathbf{W}_\textrm{hh}$：

$$
\frac{\partial \mathbf{h}_t}{\partial \mathbf{h}_{t-k}} = \mathbf{J}_t
\mathbf{J}_{t-1} \cdots \mathbf{J}_{t-k+1}.
$$
:eqlabel:`eq_lstm-jacobian-product`

对单个标量单元，每个因子是 $w(1 - h_s^2)$，其幅值不超过 $|w|$。当 $|w| < 1$ 时，连乘至少以 $|w|^k$ 的速度收缩（在 $w = 0.9$ 时，30 步后约为 $4\%$，100 步后 $\le 0.003\%$）。

对矩阵 $\mathbf{W}_\textrm{hh}$，若其最大奇异值小于 $1$，则每个因子都收缩任何向量，连乘必然消失。跨越多步时，矩阵的幂按 $\rho^k$ 缩放，其中*谱半径* $\rho$（最大特征值的幅值）满足 $\rho \le \|\mathbf{W}_\textrm{hh}\|_2$。若 $\rho \approx 1$ 且状态保持很小、使 $\tanh$ 近似线性，那么沿主特征向量的分量可以存活很多步——这正是我们将在下面实验中观察到的临界情形。一旦偏离 $\rho \approx 1$，梯度要么爆炸（梯度裁剪可以封顶），要么消失（事后任何重缩放都无法挽回）。

### 加法记忆

Jacobian 为恒等的最简单循环是纯粹的累加，$c_t = c_{t-1} + x_t$，它对任意滞后 $k$ 都有 $\partial c_t / \partial c_{t-k} = 1$。然而，不加权重的求和永不遗忘：每个过去的输入都以相同权重叠加在状态上，状态方差随序列长度增长。

### 门作为可学习的衰减

为了保留相关输入而丢弃无关输入，我们让网络在每一步选取保留比例 $f_t \in (0, 1)$ 和输入比例 $i_t \in (0, 1)$，后者乘在新的候选内容 $\tilde{c}_t$ 上：

$$c_t = f_t\, c_{t-1} + i_t\, \tilde{c}_t.$$
:eqlabel:`eq_lstm-gated-sum`

沿直接记忆通路，$k$ 步导数是各保留比例的连乘，$\partial c_t / \partial c_{t-k} = \prod_{s=t-k+1}^t f_s$。在恒定的保留比例 $f$ 下，所存的值按 $f^k$ 衰减，*半衰期*为 $\ln 2 / \ln(1/f)$ 步：$f = 0.9$ 时约 7 步，$f = 0.99$ 时 69 步，$f = 0.999$ 时 693 步。令 $f_t \to 1$ 可无限期保留某个值及其梯度；令 $f_t \to 0$ 则在一步之内清空细胞。

在宽度为 $d$ 的层中，记忆成为一个向量 $\mathbf{c}_t \in \mathbb{R}^d$，并伴随一个对外暴露的隐藏状态 $\mathbf{h}_t \in \mathbb{R}^d$。每个*门*通过一个读取当前输入 $\mathbf{x}_t$ 与前一输出 $\mathbf{h}_{t-1}$ 的 sigmoid 层，算出 $(0, 1)^d$ 中的一个向量：

$$
\mathbf{f}_t = \sigma(\mathbf{W}_\textrm{xf} \mathbf{x}_t +
\mathbf{W}_\textrm{hf} \mathbf{h}_{t-1} + \mathbf{b}_\textrm{f}).
$$
:eqlabel:`eq_gate`

朴素 RNN 在每一步都用稠密矩阵 $\mathbf{W}_\textrm{hh}$ 乘整个状态并施加 $\tanh$；门控记忆则不同，它以逐元素乘法把每个坐标乘上自己学到的因子 $f_{t,j} \in (0, 1)$ 来更新。由于 $f_{t,j} \le 1$，沿直接记忆通路的梯度不会爆炸，而把 $f_{t,j}$ 保持在 $1$ 附近又能防止它们消失。

还剩下两个实践细节。第一，当 $f_t \approx 1$ 时，反复写入仍可能使所存的值 $c_t$ 增长，因此 LSTM 在把 $\mathbf{c}_t$ 读出到 $\mathbf{h}_t$ 时会施加一个 $\tanh$。第二，在零偏置初始化下，sigmoid 门从 $\sigma(0) = 1/2$ 附近开始（半衰期仅一步），因此门控网络可以表示长程记忆，但默认并不以长程记忆起步。

## 长短期记忆网络

### 记忆细胞

:citet:`Hochreiter.Schmidhuber.1997` 的*长短期记忆网络*（LSTM）在加入 :citet:`Gers.Schmidhuber.Cummins.2000` 的遗忘门之后得到增强，它围绕 :eqref:`eq_lstm-gated-sum` 构建一个循环层。它维护两个宽度为 $d$ 的向量：一个是内部的*记忆细胞* $\mathbf{c}_t$，仅通过逐元素门控与加法演化；另一个是对外暴露的*隐藏状态* $\mathbf{h}_t$，它把经过门控与压缩的 $\mathbf{c}_t$ 视图提供给后续层以及下一步的门。

三个 sigmoid 门——*输入门* $\mathbf{i}_t$、*遗忘门* $\mathbf{f}_t$ 和*输出门* $\mathbf{o}_t$——控制对细胞的访问：

$$
\begin{aligned}
\mathbf{i}_t &= \sigma(\mathbf{W}_\textrm{xi} \mathbf{x}_t + \mathbf{W}_\textrm{hi} \mathbf{h}_{t-1} + \mathbf{b}_\textrm{i}),\\
\mathbf{f}_t &= \sigma(\mathbf{W}_\textrm{xf} \mathbf{x}_t + \mathbf{W}_\textrm{hf} \mathbf{h}_{t-1} + \mathbf{b}_\textrm{f}),\\
\mathbf{o}_t &= \sigma(\mathbf{W}_\textrm{xo} \mathbf{x}_t + \mathbf{W}_\textrm{ho} \mathbf{h}_{t-1} + \mathbf{b}_\textrm{o}).
\end{aligned}
$$
:eqlabel:`lstm_gates`

第四个带 $\tanh$ 激活的投影给出候选*输入节点* $\tilde{\mathbf{c}}_t = \tanh(\mathbf{W}_\textrm{xc} \mathbf{x}_t + \mathbf{W}_\textrm{hc} \mathbf{h}_{t-1} + \mathbf{b}_\textrm{c})$。随后细胞与隐藏状态通过逐元素乘法（$\odot$）更新：

$$
\mathbf{c}_t = \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot
\tilde{\mathbf{c}}_t, \qquad \mathbf{h}_t = \mathbf{o}_t \odot
\tanh(\mathbf{c}_t).
$$
:eqlabel:`lstm_update`

把 $\mathbf{c}_t$ 与 $\mathbf{h}_t$ 分开，单元就能在需要之前默默地保存信息：例如，若 $c_{t-1} = 0.8$、$f_t = 0.95$、$i_t = 0.1$、$\tilde{c}_t = -0.5$、$o_t = 0.2$，则细胞保持在 $c_t = 0.71$，而只对外暴露 $h_t = 0.2\tanh(0.71) = 0.12$（:numref:`fig_lstm_cell`）。

![LSTM 记忆细胞。前一输出 $\mathbf{h}_{t-1}$ 与输入 $\mathbf{x}_t$ 送入四个层：三个 sigmoid 门和一个 $\tanh$ 输入节点。细胞 $\mathbf{c}_t$ 以加法方式更新，并由遗忘门缩放；输出门控制网络的其余部分看到什么。](../img/mdl-modernrnn-lstm-cell.svg)
:label:`fig_lstm_cell`

把门视为固定时，细胞到细胞的直接 Jacobian $\partial \mathbf{c}_t / \partial \mathbf{c}_{t-1}$ 就是 $\textrm{diag}(\mathbf{f}_t)$（:numref:`fig_lstm_cell` 中的上方轨道）。完整导数还包含经由 $\mathbf{h}_{t-1}$ 与各门的间接项，但只要 $\mathbf{f}_t$ 保持在 $1$ 附近，细胞轨道就提供一条不受衰减的高速通路。

### 实现

由于 $\mathbf{i}_t$、$\mathbf{f}_t$、$\tilde{\mathbf{c}}_t$ 和 $\mathbf{o}_t$ 都读取 $(\mathbf{x}_t, \mathbf{h}_{t-1})$，我们把它们的权重堆叠成两个矩阵 $\mathbf{W}_\textrm{x} \in \mathbb{R}^{d_\textrm{in} \times 4d}$ 与 $\mathbf{W}_\textrm{h} \in \mathbb{R}^{d \times 4d}$，对每个输入只做一次矩阵乘法，再把结果切成四块。

```{.python .input #lstm-implementation-1}
%%tab pytorch
class LSTMScratch(nn.Module):
    """An LSTM layer computed one time step at a time."""
    def __init__(self, num_inputs, num_hiddens):
        super().__init__()
        self.num_hiddens = num_hiddens
        # Weights of i, f, c_tilde, and o, stacked along the last axis, with
        # variance 1 / fan-in
        self.W_x = nn.Parameter(torch.randn(num_inputs, 4 * num_hiddens)
                                / math.sqrt(num_inputs))
        self.W_h = nn.Parameter(torch.randn(num_hiddens, 4 * num_hiddens)
                                / math.sqrt(num_hiddens))
        self.b = nn.Parameter(torch.zeros(4 * num_hiddens))

    def forward(self, X):  # X: (batch_size, num_steps, num_inputs)
        h = c = torch.zeros(X.shape[0], self.num_hiddens, device=X.device)
        outputs = []
        for x in X.unbind(1):  # One time step at a time
            i, f, c_tilde, o = (x @ self.W_x + h @ self.W_h + self.b).chunk(4, -1)
            c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(c_tilde)
            h = torch.sigmoid(o) * torch.tanh(c)
            outputs.append(h)
        return torch.stack(outputs, 1)  # (batch_size, num_steps, num_hiddens)
```

```{.python .input #lstm-implementation-1}
%%tab jax
class LSTMScratch(nnx.Module):
    """An LSTM layer computed one time step at a time."""
    def __init__(self, num_inputs, num_hiddens, *, rngs):
        self.num_hiddens = num_hiddens
        # Weights of i, f, c_tilde, and o, stacked along the last axis, with
        # variance 1 / fan-in
        self.W_x = nnx.Param(rngs.params.normal((num_inputs, 4 * num_hiddens))
                             / math.sqrt(num_inputs))
        self.W_h = nnx.Param(rngs.params.normal((num_hiddens, 4 * num_hiddens))
                             / math.sqrt(num_hiddens))
        self.b = nnx.Param(jnp.zeros(4 * num_hiddens))

    def __call__(self, X):  # X: (batch_size, num_steps, num_inputs)
        def step(state, x):
            h, c = state
            i, f, c_tilde, o = jnp.split(
                x @ self.W_x[...] + h @ self.W_h[...] + self.b[...], 4, -1)
            c = jax.nn.sigmoid(f) * c + jax.nn.sigmoid(i) * jnp.tanh(c_tilde)
            h = jax.nn.sigmoid(o) * jnp.tanh(c)
            return (h, c), h
        h = c = jnp.zeros((X.shape[0], self.num_hiddens))
        # lax.scan steps through the leading axis, so time goes first
        _, outputs = jax.lax.scan(step, (h, c), jnp.swapaxes(X, 0, 1))
        return jnp.swapaxes(outputs, 0, 1)  # (batch_size, num_steps, ...)
```

为了验证 `LSTMScratch` 计算的是与框架 LSTM 层完全相同的循环，我们把库里的权重复制进自己的类，并在一个随机批次上比较输出。

:begin_tab:`pytorch`
库中的层是融合的 `nn.LSTM`。
:end_tab:

:begin_tab:`jax`
库中的层是 `nnx.LSTMCell`。
:end_tab:

```{.python .input #lstm-implementation-2}
%%tab pytorch
lstm = nn.LSTM(16, 32, batch_first=True)  # Stacks its weights as i, f, c~, o
cell = LSTMScratch(16, 32)
with torch.no_grad():
    cell.W_x.copy_(lstm.weight_ih_l0.T)
    cell.W_h.copy_(lstm.weight_hh_l0.T)
    cell.b.copy_(lstm.bias_ih_l0 + lstm.bias_hh_l0)
X = torch.randn(4, 9, 16)  # (batch_size, num_steps, num_inputs)
print(f'max difference: {(cell(X) - lstm(X)[0]).abs().max():.1e}')
```

```{.python .input #lstm-implementation-2}
%%tab jax
lstm_cell = nnx.LSTMCell(16, 32, rngs=nnx.Rngs(0))  # A layer per gate
lstm = nnx.RNN(lstm_cell)
cell = LSTMScratch(16, 32, rngs=nnx.Rngs(1))
gates = [(lstm_cell.ii, lstm_cell.hi), (lstm_cell.if_, lstm_cell.hf),
         (lstm_cell.ig, lstm_cell.hg), (lstm_cell.io, lstm_cell.ho)]
cell.W_x[...] = jnp.concatenate([x.kernel[...] for x, _ in gates], 1)
cell.W_h[...] = jnp.concatenate([h.kernel[...] for _, h in gates], 1)
cell.b[...] = jnp.concatenate([h.bias[...] for _, h in gates])
X = jax.random.normal(jax.random.key(0), (4, 9, 16))
print(f'max difference: {jnp.abs(cell(X) - lstm(X)).max():.1e}')
```

两者的输出在 float32 舍入误差（$\sim 10^{-7}$）内一致，因此此后我们使用更快的融合库层。

## 门控循环单元
:label:`sec_gru`

门控层真的需要两个状态向量和三个门吗？:citet:`Cho.Van-Merrienboer.Gulcehre.ea.2014` 的*门控循环单元*（GRU）把细胞状态与隐藏状态合并为单个向量 $\mathbf{h}_t$，只用两个门（*重置门* $\mathbf{r}_t$ 与*更新门* $\mathbf{z}_t$）控制，同时在许多序列任务上与 LSTM 不相上下 :cite:`Chung.Gulcehre.Cho.ea.2014`：

$$
\mathbf{r}_t = \sigma(\mathbf{W}_\textrm{xr} \mathbf{x}_t +
\mathbf{W}_\textrm{hr} \mathbf{h}_{t-1} + \mathbf{b}_\textrm{r}), \qquad
\mathbf{z}_t = \sigma(\mathbf{W}_\textrm{xz} \mathbf{x}_t +
\mathbf{W}_\textrm{hz} \mathbf{h}_{t-1} + \mathbf{b}_\textrm{z}).
$$
:eqlabel:`gru_gates`

重置门筛选有多少 $\mathbf{h}_{t-1}$ 进入所提出的*候选状态*：

$$
\tilde{\mathbf{h}}_t = \tanh\big(\mathbf{W}_\textrm{xh} \mathbf{x}_t +
\mathbf{W}_\textrm{hh} (\mathbf{r}_t \odot \mathbf{h}_{t-1}) +
\mathbf{b}_\textrm{h}\big).
$$
:eqlabel:`gru_tilde_H`

随后更新门 $\mathbf{z}_t$ 在旧状态与候选状态之间做凸插值：

$$
\mathbf{h}_t = \mathbf{z}_t \odot \mathbf{h}_{t-1} + (1 - \mathbf{z}_t)
\odot \tilde{\mathbf{h}}_t.
$$
:eqlabel:`gru_H`

式 :eqref:`gru_H` 就是把遗忘门与输入门耦合起来的门控求和 :eqref:`eq_lstm-gated-sum`（$f_t = z_t, i_t = 1 - z_t$）。由于每个坐标都在 $[-1, 1]$ 内对两个值做凸混合，$\mathbf{h}_t$ 无需额外的输出 $\tanh$ 就保持在 $[-1, 1]$ 之内（:numref:`fig_gru_cell`）；一个 GRU 层需要 $6d^2$ 个循环/输入权重，而 LSTM 需要 $8d^2$ 个。（库中融合的 GRU 在乘过 $\mathbf{W}_\textrm{hh}$ *之后*才施加 $\mathbf{r}_t$，这样所有循环矩阵乘法都能合并为一次调用；见练习。）

![GRU 细胞。重置门在候选 $\tilde{\mathbf{h}}_t$ 内部筛选前一状态；更新门混合旧状态与候选状态。](../img/mdl-modernrnn-gru-cell.svg)
:label:`fig_gru_cell`

## 训练门控网络
:label:`sec_gated-training`

### 延迟回忆
:label:`subsec_delayed-recall`

门控方程*允许*持续数百步的记忆，但梯度下降真能找到它们吗？我们直接在一个合成的*延迟回忆*任务上检验保持能力：序列以一个取自 8 个目标符号（0–7）的符号开始，随后是 $T - 1$ 个从另外 8 个符号（8–15）中抽出的随机填充词元，模型须在第 $T$ 步对初始符号分类（随机猜测准确率为 $1/8 = 0.125$）。

```{.python .input #lstm-delayed-recall-1}
%%tab pytorch, jax
def delayed_recall(rng, batch_size, num_steps, num_symbols=8,  #@save
                   blank_fillers=False):
    """A symbol, then num_steps - 1 fillers; the target is the symbol."""
    Y = rng.integers(0, num_symbols, (batch_size, 1))  # One query, at the end
    X = rng.integers(num_symbols, 2 * num_symbols, (batch_size, num_steps))
    if blank_fillers:  # The same filler token at every step
        X[:] = num_symbols
    X[:, :1] = Y
    return X, Y

X, Y = delayed_recall(np.random.default_rng(0), 2, 6)
print(X, Y)
```

我们的评估模型（`RecallModel`）把词元嵌入到 32 维，运行单个宽度为 64 的循环层，并在最后一步施加一个线性分类器。本章中，我们用 LeCun 正态初始化（方差 $1 / n_\textrm{in}$）与零偏置来初始化所有线性、卷积和循环权重矩阵（:numref:`sec_numerical_stability`）。

:begin_tab:`pytorch`
`init_lecun` 对线性、卷积与循环模块统一施加 LeCun 正态权重与零偏置，`Recurrent` 则包装 PyTorch 的循环模块，使其只返回输出序列张量。
:end_tab:

:begin_tab:`jax`
Flax 的线性层与循环输入投影本来就默认使用 LeCun 正态分布，而循环核默认使用正交矩阵；我们传入 `recurrent_kernel_init`，让那里也改用 LeCun 正态分布。
:end_tab:

```{.python .input #lstm-delayed-recall-6}
%%tab pytorch
def init_lecun(module):  #@save
    """LeCun normal weights and zero biases for all linear, convolutional,
    and recurrent layers."""
    for layer in module.modules():
        if isinstance(layer, (nn.Linear, nn.Conv1d)):
            fan_in = layer.weight[0].numel()  # Inputs of one output unit
            nn.init.normal_(layer.weight, std=fan_in ** -0.5)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
        elif isinstance(layer, nn.RNNBase):  # Input and recurrent matrices
            for name, param in layer.named_parameters():
                if name.startswith('weight'):
                    nn.init.normal_(param, std=param.shape[1] ** -0.5)
                else:
                    nn.init.zeros_(param)
    return module

class Recurrent(nn.Module):  #@save
    """A batch-first recurrent layer that returns only its outputs."""
    def __init__(self, rnn):
        super().__init__()
        self.rnn = rnn

    def forward(self, X):
        return self.rnn(X)[0]
```

我们以三对的方式比较六种循环配置：

1. **朴素 RNN：** 一个使用 LeCun 正态循环权重（$\sigma = 1/\sqrt{64} = 1/8$），另一个作为对照，权重在 $[-1/8, 1/8]$ 上均匀分布（方差为 LeCun 正态的 $1/3$）。
2. **默认的 LSTM 与 GRU：** 门偏置为零，因此所有门都从 $\sigma(0) = 1/2$ 附近开始（半衰期 1 步）。
3. **保留门 LSTM 与 GRU（`init_keep_gate`）：** 把 LSTM 的遗忘门偏置与 GRU 的更新门偏置初始化为 $+5$（$\sigma(5) = 0.993$，半衰期 $\approx 100$ 步），并把 LSTM 的输入门偏置设为 $-5$（$\sigma(-5) = 1 - \sigma(5) = 0.007$）。令 $b_\textrm{i} = -b_\textrm{f}$ 成对出现，可在长段填充中把 LSTM 细胞的幅值限制在 $\sigma(-5)/(1 - \sigma(5)) = 1$ 以内，使输出 $\tanh$ 永不饱和，从而与 GRU 内建的 $1 - \mathbf{z}_t$ 耦合相匹配（见 :citet:`Jozefowicz.Zaremba.Sutskever.2015` 以及 :citet:`Tallec.Ollivier.2018` 的*时序初始化*）。

:begin_tab:`pytorch`
均匀分布的对照组与 PyTorch 默认的 `nn.RNN` 初始化一致。
:end_tab:

```{.python .input #lstm-delayed-recall-2}
%%tab pytorch
class RecallModel(nn.Module):  #@save
    """Embedding, a sequence layer, and a classifier at every position."""
    def __init__(self, layer, num_hiddens, vocab_size=16, num_inputs=32,
                 num_outputs=8):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, num_inputs)
        nn.init.normal_(self.embedding.weight, std=num_inputs ** -0.5)
        self.layer = layer
        self.head = init_lecun(nn.Linear(num_hiddens, num_outputs))

    def forward(self, X):  # Logits, (batch_size, num_steps, num_outputs)
        return self.head(self.layer(self.embedding(X)))

def init_keep_gate(rnn, bias=5.0):
    """Start an LSTM's forget gate, or a GRU's update gate, near one."""
    h = rnn.hidden_size
    with torch.no_grad():
        rnn.bias_ih_l0.zero_()  # Independent of the earlier initialization
        rnn.bias_hh_l0.zero_()
        rnn.bias_ih_l0[h:2 * h] = bias  # LSTM: i, f, c~, o; GRU: r, z, n
        if isinstance(rnn, nn.LSTM):
            rnn.bias_ih_l0[:h] = -bias  # Input gate near zero
    return rnn
```

```{.python .input #lstm-delayed-recall-2}
%%tab jax
class RecallModel(nnx.Module):  #@save
    """Embedding, a sequence layer, and a classifier at every position."""
    def __init__(self, layer, num_hiddens, vocab_size=16, num_inputs=32,
                 num_outputs=8, *, rngs):
        # d2l.Embed computes its gradient by a matrix product: no atomic adds
        # that wait on one another when a few filler tokens fill every row
        self.embedding = d2l.Embed(vocab_size, num_inputs, rngs=rngs,
            embedding_init=nnx.initializers.normal(num_inputs ** -0.5))
        self.layer = layer
        self.head = nnx.Linear(num_hiddens, num_outputs, rngs=rngs)

    def __call__(self, X):  # Logits, (batch_size, num_steps, num_outputs)
        return self.head(self.layer(self.embedding(X)))

def init_keep_gate(cell, bias=5.0):
    """Start an LSTM's forget gate, or a GRU's update gate, near one."""
    if isinstance(cell, nnx.LSTMCell):
        cell.hf.bias[...] = jnp.full_like(cell.hf.bias[...], bias)
        cell.hi.bias[...] = jnp.full_like(cell.hi.bias[...], -bias)  # Input
    else:  # GRUCell: input biases ordered r, z, n
        h = cell.dense_i.bias.shape[0] // 3
        cell.dense_i.bias[...] = cell.dense_i.bias[...].at[h:2 * h].set(bias)
    return cell
```

注意简单的算术对默认零偏置门控网络给出的预测：当每个门都从 $1/2$ 起步时，第 $1$ 步与第 $T$ 步之间的直接通路在两个方向上都按 $2^{-(T-1)}$ 衰减——在 $T = 20$ 时约为 $10^{-6}$（在 float32 中仍可分辨），但 $T = 50$ 时只有 $10^{-15}$。第 $T$ 步的状态把该符号的贡献加到最近若干步 $O(1)$ 量级的贡献上，因此任何低于 float32 约 $10^{-7}$ 相对精度的量都会在被读出之前被舍入掉，回到符号嵌入的梯度也一样小。因此我们预期默认的 LSTM/GRU 在 $T = 20$ 时成功、到 $T = 50$ 时失败，而保留门变体应在直到 $T = 200$ 的所有延迟上都成功。

我们保存训练辅助函数 `train_queries`、`query_accuracy` 和 `train_delayed_recall`，供本章所有合成回忆任务复用。

```{.python .input #lstm-delayed-recall-4}
%%tab pytorch
def train_queries(model, batch, num_steps, optimizer,  #@save
                  scheduler=None):
    """Train on fresh batches; the queries are the last Y.shape[1] steps."""
    device = next(model.parameters()).device
    for step in range(num_steps):
        X, Y = (torch.as_tensor(A, device=device) for A in batch(step))
        logits = model(X)[:, -Y.shape[1]:]  # Predictions at the queries
        loss = F.cross_entropy(logits.flatten(0, 1), Y.flatten())
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

def query_accuracy(model, X, Y):  #@save
    """Fraction of queries answered correctly."""
    device = next(model.parameters()).device
    X, Y = (torch.as_tensor(A, device=device) for A in (X, Y))
    with torch.inference_mode():
        return (model(X)[:, -Y.shape[1]:].argmax(-1) == Y).float().mean()

def train_delayed_recall(model, num_steps, blank_fillers=False):  #@save
    """Train with Adam at rate 0.003 on 1,500 fresh batches of 128 sequences
    of delayed recall; return the accuracy on 2,048 new sequences."""
    task = lambda rng, n: delayed_recall(rng, n, num_steps,
                                         blank_fillers=blank_fillers)
    rng = np.random.default_rng(0)
    model.to(d2l.try_gpu())
    train_queries(model, lambda step: task(rng, 128), 1500,
                  torch.optim.Adam(model.parameters(), lr=3e-3))
    return float(query_accuracy(model, *task(np.random.default_rng(1), 2048)))
```

```{.python .input #lstm-delayed-recall-4}
%%tab jax
@nnx.jit  #@save
def query_step(model, optimizer, X, Y):
    """One optimizer step on the cross-entropy at the last Y.shape[1] steps."""
    def loss_fn(model):
        logits = model(X)[:, -Y.shape[1]:]  # Predictions at the queries
        return optax.softmax_cross_entropy_with_integer_labels(
            logits, Y).mean()
    loss, grads = nnx.value_and_grad(loss_fn)(model)
    optimizer.update(model, grads)
    return loss

def train_queries(model, batch, num_steps, optimizer):  #@save
    """Train on fresh batches; the queries are the last Y.shape[1] steps."""
    step = nnx.cached_partial(query_step, model, optimizer)  # Compile once
    for i in range(num_steps):
        step(*batch(i))

@nnx.jit  #@save
def query_accuracy(model, X, Y):
    """Fraction of queries answered correctly."""
    return (model(X)[:, -Y.shape[1]:].argmax(-1) == Y).mean()

def train_delayed_recall(model, num_steps, blank_fillers=False):  #@save
    """Train with Adam at rate 0.003 on 1,500 fresh batches of 128 sequences
    of delayed recall; return the accuracy on 2,048 new sequences."""
    task = lambda rng, n: delayed_recall(rng, n, num_steps,
                                         blank_fillers=blank_fillers)
    rng = np.random.default_rng(0)
    optimizer = nnx.Optimizer(model, optax.chain(
        optax.clip_by_global_norm(1.0), optax.adam(3e-3)), wrt=nnx.Param)
    train_queries(model, lambda step: task(rng, 128), 1500, optimizer)
    return float(query_accuracy(model, *task(np.random.default_rng(1), 2048)))
```

训练之前，我们还要检查两种 $64 \times 64$ 朴素 RNN 初始化的谱半径与最大奇异值：

```{.python .input #lstm-delayed-recall-8}
%%tab pytorch, jax
rng, n = np.random.default_rng(0), 64  # n hidden units
for name, W in (('LeCun normal', rng.normal(0, n ** -0.5, (n, n))),
                ('default scale', rng.uniform(-n ** -0.5, n ** -0.5, (n, n)))):
    print(f'{name:>13}: spectral radius {np.abs(np.linalg.eigvals(W)).max():.2f},'
          f' largest singular value {np.linalg.norm(W, 2):.2f}')
```

LeCun 正态矩阵的谱半径为 $1.02$（恰好落在 $\rho \approx 1$ 的临界线上：状态很小时主特征模式既不消失也不爆炸），而均匀的默认尺度矩阵谱半径为 $0.62$（状态每步收缩 $\sim 0.6$）。现在我们用两个随机种子，在所有延迟 $T \in \{20, 50, 100, 200\}$ 上训练全部六个模型。

```{.python .input #lstm-delayed-recall-5}
%%tab pytorch
def recurrent(layer, keep_gate=False):
    """A batch-first layer, 32 inputs to 64 hidden units, LeCun-initialized."""
    layer = init_lecun(layer(32, 64, batch_first=True))
    return init_keep_gate(layer) if keep_gate else layer

def rnn_default_scale():  # The recurrent matrix as nn.RNN draws it
    rnn = recurrent(nn.RNN)
    nn.init.uniform_(rnn.weight_hh_l0, -64 ** -0.5, 64 ** -0.5)
    return rnn

layers = {'RNN': lambda: recurrent(nn.RNN),
          'RNN, default scale': rnn_default_scale,
          'LSTM': lambda: recurrent(nn.LSTM), 'GRU': lambda: recurrent(nn.GRU),
          'LSTM, keep gate': lambda: recurrent(nn.LSTM, keep_gate=True),
          'GRU, keep gate': lambda: recurrent(nn.GRU, keep_gate=True)}
delays = [20, 50, 100, 200]
print(' ' * 18, ' '.join(f'{T:>9d}' for T in delays))
for name, layer in layers.items():
    runs = [[train_delayed_recall(RecallModel(Recurrent(layer()), 64), T)
             for _ in range(2)] for T in delays]
    print(f'{name:18s}', ' '.join(f'{a:.2f}/{b:.2f}' for a, b in runs))
```

```{.python .input #lstm-delayed-recall-5}
%%tab jax
lecun = {'recurrent_kernel_init': nnx.initializers.lecun_normal()}
default = {'recurrent_kernel_init': nnx.initializers.variance_scaling(
    1 / 3, 'fan_in', 'uniform')}  # Uniform on [-1/8, 1/8]
cells = {'RNN': lambda rngs: nnx.SimpleCell(32, 64, rngs=rngs, **lecun),
         'RNN, default scale':
             lambda rngs: nnx.SimpleCell(32, 64, rngs=rngs, **default),
         'LSTM': lambda rngs: nnx.LSTMCell(32, 64, rngs=rngs, **lecun),
         'GRU': lambda rngs: nnx.GRUCell(32, 64, rngs=rngs, **lecun),
         'LSTM, keep gate': lambda rngs: init_keep_gate(
             nnx.LSTMCell(32, 64, rngs=rngs, **lecun)),
         'GRU, keep gate': lambda rngs: init_keep_gate(
             nnx.GRUCell(32, 64, rngs=rngs, **lecun))}

def recall_model(cell):  # Fresh random weights for every model
    rngs = nnx.Rngs(d2l.get_key())
    return RecallModel(nnx.RNN(cell(rngs), unroll=8), 64, rngs=rngs)

delays = [20, 50, 100, 200]
print(' ' * 18, ' '.join(f'{T:>9d}' for T in delays))
for name, cell in cells.items():
    runs = [[train_delayed_recall(recall_model(cell), T) for _ in range(2)]
            for T in delays]
    print(f'{name:18s}', ' '.join(f'{a:.2f}/{b:.2f}' for a, b in runs))
```

结果证实了分析对 GRU 以及所有 $T \ge 50$ 的延迟都成立，但对 LSTM 需要修正：

- **默认 vs. 保留门 LSTM 与 GRU：** 门偏置为零时，GRU 在 $T = 20$ 成功，而两类单元在 $T \ge 50$ 都退化为随机猜测（$0.12$）。然而默认的 LSTM 在算术预测会成功的 $T = 20$ 就已经不可靠。那个估计只计入了遗忘门。我们没有分离出确切原因，但很可能是：LSTM 的符号还必须经过半开的输入门进入细胞，再经过半开的输出门与一个 $\tanh$ 离开细胞，这使得 $T = 20$ 已处在训练所能恢复的边缘。使用 `init_keep_gate` 后，两者在直到 $T = 200$ 的每个延迟、每次运行上都达到 $1.00$ 的准确率。
- **临界 vs. 收缩的朴素 RNN：** 由于 LeCun 正态 RNN 以谱半径 $\rho \approx 1$ 起步，某些种子会把符号带到惊人的远处（甚至 $T = 100$），但在不同种子间并不稳定；而 $\rho \approx 0.62$ 的默认尺度 RNN 在 $T = 50$ 之前时灵时不灵，从 $T = 100$ 起则在每个种子上都失败。偏置初始化得当的门，把时灵时不灵的谱保持变成了可靠的、逐单元的记忆控制。

### 文本上的门控网络
:label:`subsec_deep-rnn`

在 :numref:`subsec_gpt-rnn-baseline` 中，单个宽大的朴素 RNN 在上下文的最初几个字节之后便落后于多块 GPT，且再未追上。为了在同等条件下比较各种序列混合器，避免把循环与残差深度、逐位置 MLP 混在一起，我们把本章的每个混合器都放进同一个前置归一化残差骨干（`SeqLM`）中，与 :numref:`sec_transformer-block` 一致：词元嵌入、一叠块（每块先施加 `H = H + mixer(norm(H))`，再施加两层 GELU MLP `H = H + mlp(H)`），以及最后的层归一化与线性输出头（:numref:`fig_seqlm_backbone`）。

![共享骨干 `SeqLM`。每个块先把混合器的输出、再把 MLP 的输出加进残差流，两者各自先经过自己的层归一化。本章中不同模型之间只有混合器会变；语言模型堆叠 $L = 4$ 个块。](../img/mdl-modernrnn-seqlm-backbone.svg)
:label:`fig_seqlm_backbone`

```{.python .input #lstm-deep-recurrent-networks-1}
%%tab pytorch
class SeqLM(nn.Module):  #@save
    """A language model of residual blocks: a sequence mixer, then an MLP."""
    def __init__(self, vocab_size, num_hiddens, mixers):
        super().__init__()
        d = num_hiddens
        self.embedding = nn.Embedding(vocab_size, d)
        nn.init.normal_(self.embedding.weight, std=d ** -0.5)  # Unit length
        self.mixers = nn.ModuleList(mixers)
        self.norms = nn.ModuleList([nn.LayerNorm(d) for _ in mixers])
        self.mlps = nn.ModuleList([nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.GELU(),
            nn.Linear(4 * d, d)) for _ in mixers])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab_size)
        for module in (self.mlps, self.head):  # Mixers initialize themselves
            init_lecun(module)

    def forward(self, X):
        H = self.embedding(X)  # (batch_size, num_steps, num_hiddens)
        for norm, mixer, mlp in zip(self.norms, self.mixers, self.mlps):
            H = H + mixer(norm(H))
            H = H + mlp(H)
        return self.head(self.norm(H))  # (batch_size, num_steps, vocab_size)
```

```{.python .input #lstm-deep-recurrent-networks-1}
%%tab jax
class SeqLM(nnx.Module):  #@save
    """A language model of residual blocks: a sequence mixer, then an MLP."""
    def __init__(self, vocab_size, num_hiddens, mixers, *, rngs):
        d = num_hiddens
        self.embedding = d2l.Embed(vocab_size, d, rngs=rngs,  # Unit length
            embedding_init=nnx.initializers.normal(d ** -0.5))
        self.mixers = nnx.List(mixers)
        norm = lambda: nnx.LayerNorm(d, epsilon=1e-5, rngs=rngs)
        self.norms = nnx.List([norm() for _ in mixers])
        self.mlps = nnx.List([nnx.Sequential(
            norm(), nnx.Linear(d, 4 * d, rngs=rngs),
            lambda x: nnx.gelu(x, approximate=False),  # Exact GELU
            nnx.Linear(4 * d, d, rngs=rngs)) for _ in mixers])
        self.norm = norm()
        self.head = nnx.Linear(d, vocab_size, rngs=rngs)

    def __call__(self, X):
        H = self.embedding(X)  # (batch_size, num_steps, num_hiddens)
        for norm, mixer, mlp in zip(self.norms, self.mixers, self.mlps):
            H = H + mixer(norm(H))
            H = H + mlp(H)
        return self.head(self.norm(H))  # (batch_size, num_steps, vocab_size)
```

`SeqLM` 中我们的注意力基线是 `AttentionMixer`，它包装了带 RoPE 的因果多头注意力（:numref:`sec_gpt`、:numref:`sec_positional-information`）、LeCun 正态初始化，以及对 $(\mathbf{Q}, \mathbf{K}, \mathbf{V})$ 的可选逐通道因果卷积（稍后在 :numref:`sec_hybrids` 中使用）。

```{.python .input #lstm-gated-networks-on-text-1}
%%tab pytorch
class AttentionMixer(d2l.CausalAttention):  #@save
    """Causal multi-head attention, with rotary positions unless rope is
    False, as a sequence mixer; with conv_width, a causal convolution per
    channel first mixes each query, key, and value with those of the
    previous steps."""
    def __init__(self, num_hiddens, num_heads, conv_width=None, rope=True):
        super().__init__(num_hiddens, num_heads, rope=rope)
        d = 3 * num_hiddens  # Channels of q, k, and v; one filter each
        self.conv = None if conv_width is None else nn.Conv1d(
            d, d, conv_width, groups=d, padding=conv_width - 1)
        init_lecun(self)  # Like every mixer of the chapter

    def qkv(self, X, offset=0, tables=None):
        B, T, _ = X.shape
        QKV = self.W_qkv(X)
        if self.conv is not None:  # Causal: drop the last conv_width - 1 steps
            QKV = self.conv(QKV.mT)[..., :T].mT
        q, k, v = (u.reshape(B, T, self.num_heads, -1).transpose(1, 2)
                   for u in QKV.chunk(3, -1))
        if self.rope:
            q, k = (d2l.rope(u, offset, tables=tables) for u in (q, k))
        return q, k, v  # Each (batch_size, num_heads, num_steps, head width)
```

```{.python .input #lstm-gated-networks-on-text-1}
%%tab jax
class AttentionMixer(d2l.CausalAttention):  #@save
    """Causal multi-head attention, with rotary positions unless rope is
    False, as a sequence mixer; with conv_width, a causal convolution per
    channel first mixes each query, key, and value with those of the
    previous steps."""
    def __init__(self, num_hiddens, num_heads, conv_width=None, rope=True,
                 *, rngs):
        super().__init__(num_hiddens, num_heads, rope=rope, rngs=rngs)
        lecun = nnx.initializers.lecun_normal()
        for layer in (self.W_qkv, self.W_o):  # Like every mixer of the chapter
            layer.kernel[...] = lecun(rngs.params(), layer.kernel.shape)
        d = 3 * num_hiddens  # Channels of q, k, and v; one filter each
        self.conv = None if conv_width is None else nnx.Conv(
            d, d, (conv_width,), feature_group_count=d,
            padding=((conv_width - 1, 0),), rngs=rngs)

    def qkv(self, X, offset=0, tables=None):
        B, T, _ = X.shape
        QKV = self.W_qkv(X)
        if self.conv is not None:  # Causal: padded on the left only
            QKV = self.conv(QKV)
        q, k, v = (u.reshape(B, T, self.num_heads, -1).swapaxes(1, 2)
                   for u in jnp.split(QKV, 3, -1))
        if self.rope:
            q, k = (d2l.rope(u, offset, tables=tables) for u in (q, k))
        return q, k, v  # Each (batch_size, num_heads, num_steps, head width)
```

我们还保存了三个本章通用的评估辅助函数。首先是 `loss_by_position`，它计算上下文窗口每个位置上的平均验证交叉熵（单位为 nat）：

```{.python .input #lstm-gated-networks-on-text-2}
%%tab pytorch
@torch.inference_mode()  #@save
def loss_by_position(model, data):
    """Mean validation loss in nats at each position of the window."""
    device = next(model.parameters()).device
    total, count = 0, 0
    for X, Y in data.val_dataloader():
        logits = model(X.to(device))  # (batch, T, V)
        total += F.cross_entropy(logits.transpose(1, 2), Y.to(device),
                                 reduction='none').sum(0)
        count += len(X)
    return (total / count).tolist()
```

```{.python .input #lstm-gated-networks-on-text-2}
%%tab jax
@nnx.jit  #@save
def position_loss_sum(model, X, Y):
    """Loss in nats at each position, summed over the batch."""
    return optax.softmax_cross_entropy_with_integer_labels(model(X), Y).sum(0)

def loss_by_position(model, data):  #@save
    """Mean validation loss in nats at each position of the window."""
    total, count = 0, 0
    for X, Y in data.val_dataloader():
        total += position_loss_sum(model, jnp.asarray(X), jnp.asarray(Y))
        count += len(X)
    return (total / count).tolist()
```

接着，`train_text` 用 AdamW 把模型训练 1,000 步（100 步预热到 $2 \times 10^{-3}$，随后余弦衰减），`text_table` 则为每种配置跑两个种子，报告参数数量、整体以及按位置分段（`0-15`、`16-63`、`64-127`）的验证损失，以及每步毫秒数：

```{.python .input #lstm-gated-networks-on-text-3}
%%tab pytorch, jax
def train_text(model, data, lr=2e-3, num_steps=1000):  #@save
    """Train a language model with LMOptimizer; return its validation loss
    in nats at each position and its milliseconds per training step."""
    optimizer = d2l.LMOptimizer(model, lr=lr, num_steps=num_steps, warmup=100)
    # One untimed call of 50 steps warms up (JAX compiles), the rest is timed
    bench = d2l.Benchmark(lambda: d2l.train_steps(model, data, optimizer, 50),
                          warmup=1, repeats=num_steps // 50 - 1)
    return loss_by_position(model, data), 1000 * bench.time / 50

def text_table(make_model, arms, data, num_runs=2, num_steps=1000):  #@save
    """Train num_runs fresh models make_model(*args) for each arm (a name
    and its args) for num_steps steps; print the parameters, the validation loss of every run,
    its losses at early, middle, and late positions of the window, and the
    milliseconds per step. Return the trained models of each arm."""
    T = data.num_steps
    bands = [(0, T // 8), (T // 8, T // 2), (T // 2, T)]
    width = max(len(name) for name in arms)
    header = ['validation'] + [f'{a}-{b - 1}' for a, b in bands]
    print(' ' * (width + 12), *(f'{h:>11}' for h in header), '  ms/step')
    trained = {}
    for name, args in arms.items():
        models = [make_model(*args) for _ in range(num_runs)]
        runs = [train_text(model, data, num_steps=num_steps)  # (losses, ms)
                for model in models]
        columns = [[np.mean(loss) for loss, _ in runs]] + [
            [np.mean(loss[a:b]) for loss, _ in runs] for a, b in bands]
        print(f'{name:{width}s} {d2l.num_params(models[0]):11,d}',
              *('/'.join(f'{v:.3f}' for v in column) for column in columns),
              '/'.join(f'{ms:.0f}' for _, ms in runs))
        trained[name] = models
    return trained
```

现在我们在字节级 WikiText-103 上对循环与注意力混合器做基准测试（`d2l.WikiText103`，窗口 128 字节，批量大小 64）：

```{.python .input #lstm-gated-networks-on-text-4}
%%tab pytorch, jax
data = d2l.WikiText103(batch_size=64, num_steps=128)
```

每个 `text_model` 在宽度 $d = 256$ 上堆叠 4 个残差块，比较朴素 `RNN`、`LSTM`、`GRU` 与 8 头因果 `attention`，另外还加入一个参数对齐、加宽到 $d = 302$ 的朴素 RNN（$3.81\textrm{M}$ 个参数，与 GRU 堆叠相当）：

```{.python .input #lstm-gated-networks-on-text-5}
%%tab pytorch
torch.set_float32_matmul_precision('high')  # fp32 matmuls may use tf32

def text_model(mixer, d):  # 256 byte values; four blocks of width d
    return SeqLM(256, d, [mixer(d) for _ in range(4)]).to(d2l.try_gpu())

rnn = lambda d: Recurrent(init_lecun(nn.RNN(d, d, batch_first=True)))
lstm = lambda d: Recurrent(init_lecun(nn.LSTM(d, d, batch_first=True)))
gru = lambda d: Recurrent(init_lecun(nn.GRU(d, d, batch_first=True)))
attention = lambda d: AttentionMixer(d, num_heads=8)
arms = {'RNN': (rnn, 256), 'LSTM': (lstm, 256), 'GRU': (gru, 256),
        'attention': (attention, 256),
        'RNN, d=302': (rnn, 302)}  # As many parameters as the GRU
```

```{.python .input #lstm-gated-networks-on-text-5}
%%tab jax
def text_model(mixer, d):  # 256 byte values; four blocks of width d
    rngs = nnx.Rngs(d2l.get_key())
    return SeqLM(256, d, [mixer(d, rngs) for _ in range(4)], rngs=rngs)

rnn = lambda d, rngs: nnx.RNN(nnx.SimpleCell(d, d, rngs=rngs, **lecun),
                              unroll=8)
lstm = lambda d, rngs: nnx.RNN(nnx.LSTMCell(d, d, rngs=rngs, **lecun),
                               unroll=8)
gru = lambda d, rngs: nnx.RNN(nnx.GRUCell(d, d, rngs=rngs, **lecun),
                              unroll=8)
attention = lambda d, rngs: AttentionMixer(d, num_heads=8, rngs=rngs)
arms = {'RNN': (rnn, 256), 'LSTM': (lstm, 256), 'GRU': (gru, 256),
        'attention': (attention, 256),
        'RNN, d=302': (rnn, 302)}  # As many parameters as the GRU
```

调用 `text_table` 会为每个方案训练两次运行，并打印并列比较：

```{.python .input #lstm-gated-networks-on-text-6}
%%tab pytorch, jax
trained = text_table(text_model, arms, data)
```

表中凸显三点发现：

1. **残差堆叠 + 门控：** 只需把 4 个窄 $\tanh$ RNN 层放进前置归一化的残差 + MLP 骨干，就能达到 $\sim 1.35$ nat/字节——已与 :numref:`sec_gpt` 的 6 块 SwiGLU GPT 相当。用 LSTM 或 GRU 替换朴素 RNN 混合器，可把验证损失再降低 $0.05$ nat/字节（至 $\sim 1.30$），而把朴素 RNN 加宽到与 GRU 参数数量相当（`RNN, d=302`）也只补上该差距不到三分之一（约 $1.33$）。
2. **短上下文利用：** 在这个 1,000 步、128 字节的设定下，所有模型的损失都从分段 `0-15` 到 `16-63` 急剧下降，而在 16 字节之后变化不到 $0.005$。这里门之所以领先，是因为它们更有效地管理短程字节上下文，而不是因为携带了 100 步的记忆；在这个较小的训练预算下，注意力堆叠（约 $1.38$）在最初 16 个字节就已经落后于循环混合器。
3. **步代价：** 尽管库里用的是融合循环，LSTM 与 GRU 的每训练步耗时仍比朴素 RNN 长 $1.4\times$–$3\times$。原因在于每步内部的工作量：要做三次或四次门乘积，而朴素 RNN 只做一次。这并非顺序求值所致，因为朴素 RNN 同样要等待上一步的隐藏状态 $\mathbf{h}_{t-1}$。在 128 步时这种依赖还不是主要代价，因此这张表看不出来。:numref:`subsec_linear-recurrence-cost` 的长度扫描把它单独分离出来：在那里，GRU 的步耗时在 512 到 16,384 个词元之间增长超过十五倍。

## 小结

在朴素循环网络中，信号与梯度要穿过由单一共享矩阵 $\mathbf{W}_\textrm{hh}$ 支配的逐步 Jacobian 连乘，只有当其谱半径落在 $1$ 附近时才能在长程上存活。门控循环网络引入一条逐元素加法的记忆通路 $c_t = f_t c_{t-1} + i_t \tilde{c}_t$，由学习得到的 sigmoid 门控制。LSTM 把内部的记忆细胞 $\mathbf{c}_t$（由输入门、遗忘门和输出门守护）与对外暴露的状态 $\mathbf{h}_t$ 分开，而 GRU 在单个状态向量上耦合遗忘门与输入门（$1 - \mathbf{z}_t$），并通过重置门 $\mathbf{r}_t$ 过滤循环状态。在合成延迟回忆任务上，把遗忘门/更新门初始化到 $1$ 附近（`init_keep_gate`）是决定性的，能把 $T \ge 50$ 时的随机猜测准确率变成 $T = 200$ 时 $100\%$ 的回忆率。在残差骨干（`SeqLM`）内的字节级 WikiText-103 上，LSTM 与 GRU 混合器比等宽以及与参数对齐的朴素 RNN 都好 $0.03$–$0.05$ nat/字节，但门内部对 $\mathbf{h}_{t-1}$ 的依赖仍然迫使训练顺序进行 $T$ 步。

## 练习

1. **保持一个值。** 假设第 $s$ 步的字符决定了远在其后的第 $t$ 步
   的预测，并且要让某个 LSTM 单元把
   它从 $s$ 携带到 $t$。
    1. 写出 :eqref:`lstm_gates` 中该单元每个门在第 $s$ 步、在 $s$ 与 $t$ 之间
       （不含两端）的步以及在第 $t$ 步应取的数值。
       然后对 :eqref:`gru_H` 中 GRU 单元的
       更新门做同样的分析。
    1. sigmoid 门永远达不到 1。假设遗忘门的预激活恒为常数 $b$，
       于是它在每一步的取值都是 $\sigma(b)$。所存的值沿直接通路
       经过 $k$ 步后还剩多少比例？要让 90% 的值在
       1,000 步后仍然存活，
       $b$ 必须多大？
    1. 证明：权重为零时，遗忘门偏置 $\log(T - 1)$ 给出的初始
       遗忘门为 $1 - 1/T$，因此对很大的 $T$，
       所存的值在 $T$ 步内大约衰减为原来的 $1/e$。
       :citet:`Tallec.Ollivier.2018` 的*时序初始化*把
       每个单元的遗忘门偏置取为 $\log u$，其中 $u$ 在
       $[1, T_\textrm{max} - 1]$ 上均匀分布，并置 $\mathbf{b}_\textrm{i} =
       -\mathbf{b}_\textrm{f}$。证明在零权重下这使
       $\mathbf{f}_t + \mathbf{i}_t = 1$，并把由此得到的细胞
       更新与 :eqref:`gru_H` 相比较。

1. **输出压缩。** 输入节点 $\tilde{\mathbf{c}}_t$ 已经被一个 $\tanh$
   压缩过，但 :eqref:`lstm_update` 在输出门之前又对
   $\mathbf{c}_t$ 施加了一次 $\tanh$。
    1. 从 $\mathbf{c}_0 = \mathbf{0}$ 出发，证明 $\mathbf{c}_t$ 的每一项的幅值
       都小于 $t$。进一步证明：若每个遗忘门的取值都不超过
       $f_\textrm{max} < 1$、每个输入门的取值都不超过 $i_\textrm{max}$，
       则无论 $t$ 为何，每一项的幅值都保持在
       $i_\textrm{max} / (1 - f_\textrm{max})$
       以下。
    1. 假设输出改为 $\mathbf{h}_t = \mathbf{o}_t \odot
       \mathbf{c}_t$。在经历多步累积之后，下一步的门预激活
       会发生什么，
       这又会对流经各门的梯度产生什么影响？

1. **重置在前还是在后。** 深度学习框架中融合的 GRU 层
   在循环矩阵乘积之后才施加重置门。除了
   偏置项的位置之外，它们计算的候选为
   $$\tilde{\mathbf{h}}_t = \tanh(\mathbf{W}_\textrm{xh} \mathbf{x}_t + \mathbf{r}_t \odot (\mathbf{W}_\textrm{hh} \mathbf{h}_{t-1}) + \mathbf{b}_\textrm{h})$$
   以替代 :eqref:`gru_tilde_H`。
    1. 证明：两个候选对每个 $\mathbf{r}_t$ 与 $\mathbf{h}_{t-1}$ 都一致，
       当且仅当 $\mathbf{W}_\textrm{hh}$ 为对角矩阵。对一般的
       $\mathbf{W}_\textrm{hh}$，哪些重置门取值仍能使这两个候选
       一致？
    1. 所有步的输入乘积
       $\mathbf{W}_{\textrm{x}\cdot} \mathbf{x}_t$ 可以在循环开始之前作为一个大乘积一次算完。
       在两种候选形式下，每一步必须依次完成多少个涉及前一状态的矩阵乘积？
       为什么融合的 GRU 核采用上面的形式，
       而不是前一种写法？

:begin_tab:`pytorch`
4. [code] **从零实现 GRU。** 通过修改 `LSTMScratch` 写出一个
   `GRUScratch` 类：按 :eqref:`gru_gates` 与
   :eqref:`gru_tilde_H` 设计三个头，按 :eqref:`gru_H` 更新，并令状态
   仅由 $\mathbf{h}_t$ 构成。
    1. 像我们对 LSTM 所做的那样，把库中 GRU 层的权重复制进你的层，
       并比较输出。二者不会一致。利用上一道练习
       改动你层中的一行代码，使它们一致。
       （另外，把 `bias_hh_l0` 的最后三分之一——即候选的循环
       偏置——作为重置门内部的一个独立向量保留，
       或者在复制前把它置零。）
    1. 固定 $\mathbf{r}_t = \mathbf{1}$ 以去掉重置门，并在
       第二层中固定 $\mathbf{z}_t =
       \mathbf{0}$ 以去掉更新门。训练之前，根据 :eqref:`gru_H` 预测去掉哪一个
       对延迟回忆的伤害更大。然后运行
       :numref:`subsec_delayed-recall` 的实验并检验你的预测。
:end_tab:

:begin_tab:`jax`
4. [code] **从零实现 GRU。** 通过修改 `LSTMScratch` 写出一个
   `GRUScratch` 类：按 :eqref:`gru_gates` 与
   :eqref:`gru_tilde_H` 设计三个头，按 :eqref:`gru_H` 更新，并令状态
   仅由 $\mathbf{h}_t$ 构成。
    1. 像我们对 LSTM 所做的那样，把库中 GRU 层的权重复制进你的层，
       并比较输出。二者不会一致。利用上一道练习
       改动你层中的一行代码，使它们一致。
    1. 固定 $\mathbf{r}_t = \mathbf{1}$ 以去掉重置门，并在
       第二层中固定 $\mathbf{z}_t =
       \mathbf{0}$ 以去掉更新门。训练之前，根据 :eqref:`gru_H` 预测去掉哪一个
       对延迟回忆的伤害更大。然后运行
       :numref:`subsec_delayed-recall` 的实验并检验你的预测。
:end_tab:

5. [code] **细胞的其余通路。** ● 考虑一个只有单个输入与
   单个隐藏单元的 LSTM，使 :eqref:`lstm_gates` 与
   :eqref:`lstm_update` 中的每个量都是标量；并记 $w_\textrm{hf}$、
   $w_\textrm{hi}$、$w_\textrm{hc}$ 分别为遗忘门、输入门
   和输入节点的循环权重。
    1. 输出门 $o_{t-1}$ 依赖于 $h_{t-2}$，但不依赖于 $c_{t-1}$。
       利用 $h_{t-1} = o_{t-1} \tanh(c_{t-1})$ 推导全导数
       $\textrm{d}c_t / \textrm{d}c_{t-1}$。把它写成直接通路的值
       $f_t$ 加上一个修正项，并把该修正项分解为来自第 $t$ 步的一项
       与导数 $\textrm{d}h_{t-1} / \textrm{d}c_{t-1}$ 的乘积。
    1. 当门、$\tilde{c}_t$ 和 $c_{t-1}$ 取哪些值时，
       修正项会消失？在细胞正存储某个值时，
       网络能通过它的门满足其中哪些条件？
    1. 在某个能成功的延迟上训练一个 LSTM。对一条
       测试序列，用自动微分计算损失对细胞 $\mathbf{c}_{T-k}$ 的
       梯度范数（对每个 $k$），
       并把它与仅由直接通路携带的梯度相比较：后者把
       $\mathbf{c}_T$ 处的梯度逐元素乘以前 $k$ 步遗忘门取值的
       连乘。两条曲线在哪里分开，
       哪一条更大？

1. [code] **双向泄漏。** ● 循环层也可以反向读取序列。
   *双向*网络
   :cite:`Schuster.Paliwal.1997` 从最后一步到第一步运行第二个层，
   并把二者的输出拼接起来，于是每个位置的表示都依赖于整条序列。
   当整个输入都已给出时——例如给句子中的词打标签，
   或为翻译编码一个句子——这很有帮助。
   语言模型则
   是另一回事。
    1. 通过在逆序序列上运行第二个 LSTM、把它的输出再逆序、
       并与前向 LSTM 的输出拼接，最后把结果投影回宽度
       $d$，从而构建一个双向混合器。
       用这种混合器替换 :numref:`subsec_deep-rnn` 中的 LSTM，
       用 `train_text` 训练 `SeqLM`，
       并把它的验证损失与前向模型的验证损失相比较。
       请解释这个数字：反向层在位置 $t$ 读到的是哪个输入？
       当后续字节尚不存在时，
       模型在生成阶段又能怎么办？
    1. 字节 $x_t$ 的无泄漏双向预测器把第 $t-1$ 步之后的前向状态
       与第 $t+1$ 步之后的后向状态结合起来，
       因此它建模的是给定窗口内所有其他字节时 $x_t$ 的概率。
       用一条含两个二值词元的序列说明：
       这些条件概率在 $t$ 上的连乘，对所有序列求和时
       未必等于一。这对用该乘积给整条序列打分、
       或报告困惑度意味着什么？

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/1057)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/18016)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §12.1]{.kicker}

门控循环网络：LSTM 与 GRU<br>**梯度消失 · sigmoid 衰减门 · 记忆细胞 · 门偏置初始化 · 残差序列混合器**
:::
:::

::: {.slide title="为什么朴素 RNN 会丢失长程语法上下文"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{h}_t = \tanh(\mathbf{W}_\textrm{hh}\mathbf{h}_{t-1} + \mathbf{W}_\textrm{xh}\mathbf{x}_t + \mathbf{b}_\textrm{h})$$

- **整体状态覆写：** 每一步都用 $\mathbf{W}_\textrm{hh}$ 乘 $\mathbf{h}_{t-1}$，并让它穿过 $\tanh$ 压缩。
- **几何式信号衰减：** 在 $w = 0.9$ 时，扰动经过 $30$ 步缩小到 $0.9^{30} \approx 4\%$，经过 $100$ 步缩小到 $0.9^{100} \approx 0.003\%$。
:::

::: {.col .fig}
@fig:ch12-mrnn-grammar-decay
:::
:::
:::

::: {.slide title="Jacobian 连乘与谱半径临界线"}
[梯度消失与爆炸]{.kicker}

::: {.cols .vc}
::: {.col}
$$\frac{\partial \mathbf{h}_t}{\partial \mathbf{h}_{t-k}} = \prod_{s=t-k+1}^{t} \textrm{diag}(1 - \mathbf{h}_s^2)\,\mathbf{W}_\textrm{hh}$$

- **收缩区制与膨胀区制：** 由于 $|1 - h_s^2| \le 1$，幂次按 $\rho^k$ 缩放（$\rho = \max_i |\lambda_i(\mathbf{W}_\textrm{hh})|$）——$\rho < 1$ 时消失，$\rho > 1$ 时爆炸。
- **失败的不对称性：** 裁剪能给爆炸封顶，却无法挽回已下溢的长滞后梯度。
:::

::: {.col .fig}
@fig:ch12-mrnn-jacobian-chain
:::
:::
:::

::: {.slide title="从无界累加到可学习的衰减门"}
[门控原理]{.kicker}

::: {.cols .vc}
::: {.col}
$$c_t = f_t\, c_{t-1} + i_t\, \tilde{c}_t, \qquad \tau_{1/2} = \frac{\ln 2}{\ln(1/f)}$$

- **逐元素梯度高速路：** 沿直接记忆轨道，$\partial c_t / \partial c_{t-k} = \prod_{s=t-k+1}^t f_s \le 1$，完全不含 $\mathbf{W}_\textrm{hh}$ 矩阵乘积。
- **可调的时间跨度：** 把 $f_t$ 保持在 $0.99$–$0.999$，可把记忆半衰期从 $1$ 步拉长到 $69$–$693$ 步。
:::

::: {.col .fig}
@fig:ch12-mrnn-gate-halflife
:::
:::
:::

::: {.slide title="长短期记忆网络（LSTM）架构"}
[LSTM 机制]{.kicker}

LSTM（Hochreiter & Schmidhuber, 1997；Gers et al., 2000）维护一个内部的**记忆细胞** $\mathbf{c}_t \in \mathbb{R}^d$ 和一个对外暴露的**隐藏状态** $\mathbf{h}_t \in \mathbb{R}^d$：

::: {.cols .vc}
::: {.col}
- **$(0, 1)^d$ 中的三个 sigmoid 门：** 输入门 $\mathbf{i}_t$、遗忘门 $\mathbf{f}_t$ 与输出门 $\mathbf{o}_t$ 各自施加 $\sigma(\mathbf{W}_{\textrm{x}\cdot}\mathbf{x}_t + \mathbf{W}_{\textrm{h}\cdot}\mathbf{h}_{t-1} + \mathbf{b}_\cdot)$。
- **候选输入节点：** $\tilde{\mathbf{c}}_t = \tanh(\mathbf{W}_\textrm{xc}\mathbf{x}_t + \mathbf{W}_\textrm{hc}\mathbf{h}_{t-1} + \mathbf{b}_\textrm{c}) \in (-1, 1)^d$。
- **加法的细胞更新与门控读出：**
  $$\mathbf{c}_t = \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \tilde{\mathbf{c}}_t$$
  对外暴露的状态为 $\mathbf{h}_t = \mathbf{o}_t \odot \tanh(\mathbf{c}_t)$。
:::

::: {.col .fig}
![](../img/mdl-modernrnn-lstm-cell.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="把内部存储与对外输出解耦"}
[静默保持与梯度高速路]{.kicker}

::: {.cols .vc}
::: {.col}
- **在需要之前静默存储：** 令 $f_t = 0.95, i_t = 0.1$ 可保住 $c_t = 0.71$，而近乎关闭的输出门（$o_t = 0.2$）把下游层屏蔽在外（$h_t = 0.12$）。
- **给细胞幅值封顶：** 读出时压缩 $\tanh(\mathbf{c}_t)$，即使反复写入把 $|c_t|$ 推到 $1$ 以上，也能保持 $\mathbf{h}_t \in (-1, 1)^d$。
- **直接的细胞 Jacobian：** 沿上方细胞轨道，$\partial \mathbf{c}_t / \partial \mathbf{c}_{t-1} = \textrm{diag}(\mathbf{f}_t)$。
:::

::: {.col .fig .big}
@fig:ch12-mrnn-silent-storage
:::
:::
:::

::: {.slide title="融合的四门矩阵投影与验证" only="pytorch"}
[LSTM 实现]{.kicker}

由于 $\mathbf{i}_t$、$\mathbf{f}_t$、$\tilde{\mathbf{c}}_t$ 和 $\mathbf{o}_t$ 都读取 $(\mathbf{x}_t, \mathbf{h}_{t-1})$，把它们的权重堆叠进 $\mathbf{W}_\textrm{x} \in \mathbb{R}^{d_\textrm{in} \times 4d}$ 与 $\mathbf{W}_\textrm{h} \in \mathbb{R}^{d \times 4d}$，就能每步用一次批量矩阵乘法算出全部四个预激活：

```{.python #lstm-exercises-1}
i, f, c_tilde, o = (x @ self.W_x + h @ self.W_h + self.b).chunk(4, -1)
c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(c_tilde)
h = torch.sigmoid(o) * torch.tanh(c)
```

@!lstm-implementation-2

::: {.d2l-note}
我们的从零循环与融合的 `nn.LSTM` 在 `float32` 舍入误差（$\sim 10^{-7}$）内一致，因此训练时使用库中融合的核。
:::
:::

::: {.slide title="融合的四门矩阵投影与验证" only="jax"}
[LSTM 实现]{.kicker}

由于 $\mathbf{i}_t$、$\mathbf{f}_t$、$\tilde{\mathbf{c}}_t$ 和 $\mathbf{o}_t$ 都读取 $(\mathbf{x}_t, \mathbf{h}_{t-1})$，把它们的权重堆叠进 $\mathbf{W}_\textrm{x} \in \mathbb{R}^{d_\textrm{in} \times 4d}$ 与 $\mathbf{W}_\textrm{h} \in \mathbb{R}^{d \times 4d}$，就能每步用一次批量矩阵乘法算出全部四个预激活：

```{.python #lstm-exercises-2}
i, f, c_tilde, o = jnp.split(
    x @ self.W_x[...] + h @ self.W_h[...] + self.b[...], 4, -1)
c = jax.nn.sigmoid(f) * c + jax.nn.sigmoid(i) * jnp.tanh(c_tilde)
h = jax.nn.sigmoid(o) * jnp.tanh(c)
```

@!lstm-implementation-2

::: {.d2l-note}
我们的从零循环与 `nnx.LSTMCell` 在 `float32` 舍入误差（$\sim 10^{-7}$）内一致，因此训练时使用库中融合的核。
:::
:::

::: {.slide title="门控循环单元（GRU）：耦合的重置与更新"}
[GRU 架构]{.kicker}

GRU（Cho et al., 2014）把细胞状态与隐藏状态合并为单个向量 $\mathbf{h}_t \in \mathbb{R}^d$，由两个门支配：

::: {.cols .vc}
::: {.col}
- **重置门 $\mathbf{r}_t$ 与更新门 $\mathbf{z}_t$：** 二者都通过 $\sigma(\mathbf{W}_{\textrm{x}\cdot}\mathbf{x}_t + \mathbf{W}_{\textrm{h}\cdot}\mathbf{h}_{t-1} + \mathbf{b}_\cdot)$ 计算。
- **经重置门筛选的候选：** $\mathbf{r}_t$ 控制有多少过去状态进入非线性提议：
  $$\tilde{\mathbf{h}}_t = \tanh\big(\mathbf{W}_\textrm{xh}\mathbf{x}_t + \mathbf{W}_\textrm{hh}(\mathbf{r}_t \odot \mathbf{h}_{t-1}) + \mathbf{b}_\textrm{h}\big)$$
- **凸插值（$i_t = 1 - f_t$）：**
  $$\mathbf{h}_t = \mathbf{z}_t \odot \mathbf{h}_{t-1} + (1 - \mathbf{z}_t) \odot \tilde{\mathbf{h}}_t$$
:::

::: {.col .fig}
![](../img/mdl-modernrnn-gru-cell.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="LSTM vs. GRU：结构与系统层面的权衡"}
[架构比较]{.kicker}

::: {.cols .vc}
::: {.col}
- **状态与门数量：** LSTM 携带两个向量 $(\mathbf{c}_t, \mathbf{h}_t)$，由 3 个独立的门控制（$8d^2$ 个参数）；GRU 只携带一个向量 $\mathbf{h}_t$，用 2 个门（$6d^2$ 个参数，小 $25\%$）。
- **限幅机制：** LSTM 通过读出 $\tanh(\mathbf{c}_t)$ 给 $\mathbf{h}_t$ 限幅，而 GRU 的凸混合 $\mathbf{z}_t \odot \mathbf{h}_{t-1} + (1 - \mathbf{z}_t) \odot \tilde{\mathbf{h}}_t$ 自动把 $\mathbf{h}_t$ 保持在 $[-1, 1]^d$ 内。
:::

::: {.col .fig .big}
@fig:ch12-mrnn-lstm-vs-gru
:::
:::
:::

::: {.slide title="合成压力测试：延迟回忆基准"}
[实验设置]{.kicker}

门控方程能够*表示*长程记忆，但梯度下降真能发现它们吗？我们在合成的**延迟回忆**任务上检验保持能力：

- **任务结构：** 第 $1$ 步给出一个从 $\{0, \ldots, 7\}$ 中抽出的目标符号，随后是 $T - 1$ 个从 $\{8, \ldots, 15\}$ 中抽出的随机填充词元。在第 $T$ 步，网络必须对初始符号分类（随机猜测准确率 $= 1/8 = 0.125$）。
- **架构（`RecallModel`）：** 词元嵌入（$d_\textrm{in} = 32$）$\to$ 单个循环层（$d = 64$，LeCun 正态权重）$\to$ 第 $T$ 步的线性分类器，用 Adam 训练 $1{,}500$ 步（$\text{lr} = 3 \times 10^{-3}$，批量大小 $128$）。

@!lstm-delayed-recall-1
:::

::: {.slide title="陷阱：零偏置门从 1 步的记忆起步"}
[初始化隐患]{.kicker}

::: {.cols .vc}
::: {.col}
- **初始半衰期只有一步：** 当 $\mathbf{b}_\textrm{f} = \mathbf{0}$ 时，门从 $\sigma(0) = 1/2$ 起步，把从第 $T$ 步到第 $1$ 步的直接梯度衰减 $2^{-(T-1)}$。
- **$T \ge 50$ 时的下溢墙：** $T=20$ 时的 $2^{-19} \approx 1.9 \times 10^{-6}$ 在 `float32` 中尚能存活，而 $T=50$ 时的 $2^{-49} \approx 1.8 \times 10^{-15}$ 在状态把它加到最近若干步 $O(1)$ 量级的贡献上时会被舍入掉。
:::

::: {.col .fig .big}
@fig:ch12-mrnn-zero-bias-underflow
:::
:::
:::

::: {.slide title="保留门初始化与细胞幅值限界"}
[时序初始化与保留门偏置]{.kicker}

::: {.cols .vc}
::: {.col}
- **初始时间跨度 100 步：** 令 $b_\textrm{f} = +5$ 使门从 $\sigma(5) \approx 0.9933$ 起步（$\tau_{1/2} \approx 103$ 步），跨 $50$ 步仍保留 $0.9933^{50} \approx 71\%$ 的梯度。
- **成对的输入偏置（$b_\textrm{i} = -5$）：** 若保持 $b_\textrm{i} = 0$，LSTM 细胞可增长到 $|c_t| \le 0.5 / 0.0067 \approx 75$；令 $b_\textrm{i} = -b_\textrm{f} = -5$ 则耦合 $i_t = 1 - f_t$，使 $|c_t| \le 1$。
:::

::: {.col .fig .big}
@fig:ch12-mrnn-keep-gate-init
:::
:::
:::

::: {.slide title="朴素 RNN 初始化：临界与收缩"}
[谱半径分析]{.kicker}

训练之前，我们还比较 $64 \times 64$ 朴素 RNN 循环矩阵 $\mathbf{W}_\textrm{hh}$ 的两种初始化：

@!lstm-delayed-recall-8

- **LeCun 正态（$\mathcal{N}(0, 1/64)$）：** 由随机矩阵理论的圆律，特征值填满单位圆盘（$\rho \approx 1.02$），尽管最大奇异值约为 $2.0$。沿主特征模式的小状态既不消失也不爆炸。
- **默认均匀分布（$\mathcal{U}[-1/8, 1/8]$）：** 方差为 LeCun 正态的 $1/3$，谱半径 $\rho \approx 0.62$，把每个信号收缩约 $0.6^k$。
:::

::: {.slide title="延迟回忆在 20 到 200 个时间步上的结果"}
[实验结果]{.kicker}

两个随机种子在延迟 $T \in \{20, 50, 100, 200\}$ 上的准确率（随机猜测 $= 0.125$）：

@!lstm-delayed-recall-5

::: {.d2l-note}
把遗忘门/更新门偏置初始化为 $+5$（`keep gate`）后，$T \ge 50$ 时的彻底失败（$0.12$）变为每个种子、直到 $T = 200$ 的每个延迟上 $1.00$ 的准确率。
:::
:::

::: {.slide title="为什么门初始化决定长程回忆"}
[解读回忆扫描实验]{.kicker}

对比延迟回忆表中的三对模型，可以把架构的影响与初始化的影响分开：

- **零偏置 LSTM 与 GRU：** GRU 能解出 $T = 20$（$1.00$），LSTM 在该处不可靠（$0.2$–$1.00$）；在 $T \in \{50, 100, 200\}$ 时两者都退化为随机猜测（$0.12$–$0.14$），因为 $2^{-49}$ 的贡献在 `float32` 中被舍入掉。
- **保留门 LSTM 与 GRU：** 架构与参数数量完全相同，但从 $\sigma(5) = 0.993$ 起步后，从 $T = 20$ 到 $T = 200$ 的**每次运行都得到 $1.00$ 的准确率**。
- **临界与收缩的朴素 RNN：** $\rho \approx 1.02$ 的 LeCun RNN 偶尔能把符号带到 $T = 100$（种子间方差很大），而 $\rho \approx 0.62$ 的均匀 RNN 在 $T = 50$ 之前时灵时不灵，从 $T = 100$ 起则失败。

::: {.d2l-note .rule}
门把脆弱的整矩阵特征值调参换成了**逐单元的可学习衰减**，前提是初始偏置让梯度的时间跨度保持敞开。
:::
:::

::: {.slide title="用共享残差堆叠实现公平的语言基准"}
[SeqLM 骨干]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{H} \leftarrow \mathbf{H} + \textrm{mixer}(\textrm{LN}(\mathbf{H})), \quad \mathbf{H} \leftarrow \mathbf{H} + \textrm{MLP}(\textrm{LN}(\mathbf{H}))$$

- **受控架构：** 字节嵌入 $\to$ $4$ 个前置归一化残差块（$d = 256$，$4d$ 的 GELU MLP）$\to$ 在 128 字节的 WikiText-103 窗口上接 LayerNorm + 输出头。
- **隔离混合器：** 在 §§{sec_lstm}–§{num:sec_hybrids} 之间只有 `mixer(·)` 会变。
:::

::: {.col .fig}
@fig:ch12-mrnn-seqlm-backbone
:::
:::
:::

::: {.slide title="字节级 WikiText-103：混合器正面比较"}
[语言建模基准]{.kicker}

每种配置两次运行，报告参数数量、整体验证损失（nat/字节）、按窗口位置分段（`0-15`、`16-63`、`64-127`）的损失以及训练步时间：

@!lstm-gated-networks-on-text-6
:::

::: {.slide title="剖析 WikiText-103 结果与步延迟"}
[质量与步代价]{.kicker}

WikiText-103 基准给出三点系统与建模方面的启示：

1. **残差堆叠弥补了朴素 RNN 的差距：** 只需把 $4$ 个窄 $\tanh$ RNN 层放进 `SeqLM`，就能达到 $\sim 1.35$ nat/字节——与 §{num:chap_transformers} 章的 6 块 SwiGLU GPT 相当，并在这个 $1{,}000$ 步的预算下优于 4 块 GELU `attention` 堆叠（$1.38$）。
2. **门控胜过单纯的参数扩张：** 用 `LSTM` 或 `GRU` 替换朴素 RNN，可把损失降低 $0.05$ nat/字节至 $\sim 1.30$；而把朴素 RNN 加宽到与 GRU 的 $3.81\text{M}$ 参数相当（`RNN, d=302`）只补上该差距不到三分之一（$\sim 1.33$）。
3. **步代价：** `LSTM` 与 `GRU` 每步耗时比朴素 RNN **长 $1.4\times$–$3\times$**，因为每步要算三个或四个门乘积而非一个。三者都要等待 $\mathbf{h}_{t-1}$；§{sec_linear-recurrence} 的长度扫描把这项代价单独分离出来。
:::

::: {.slide title="概念检查：门半衰期与饱和界"}
[自测理解]{.kicker}

请解答下面三个设计问题：

1. 若把 LSTM 的遗忘门保持在 $f_t = 0.99$，其记忆半衰期是多少步？经过 $k = 100$ 步后，直接的细胞梯度还剩多少比例？
2. 为什么 `init_keep_gate` 在 $b_\textrm{f} = +5$ 之外还要把 LSTM 的输入门偏置设为 $b_\textrm{i} = -5$，而 GRU 只需要 $b_\textrm{z} = +5$？
3. 为什么梯度裁剪能让谱半径 $\rho = 1.3$ 的 RNN 稳定下来，却无法拯救 $100$ 步延迟回忆上的零偏置 LSTM？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 半衰期 $\tau_{1/2} = \ln 2 / \ln(1/0.99) \approx \mathbf{69\text{ steps}}$；经过 $100$ 步后，直接梯度还剩 $0.99^{100} \approx \mathbf{36.6\%}$。
2. GRU 会自动把输入权重耦合到 $1 - z_t = 1 - \sigma(5) = \sigma(-5)$；而在 LSTM 中，保持 $b_\textrm{i} = 0$（$i_t = 0.5$）会让细胞状态增长到 $0.5 / (1 - 0.9933) \approx 75$，使 $\tanh(c_t)$ 饱和。
3. 裁剪把过大的梯度按比例缩小，而 $2^{-99} \approx 1.6 \times 10^{-30}$ 与近期梯度相加时在 `float32` 中下溢为零——方向信息因此被摧毁。
:::
:::

::: {.slide title="小结：朴素与门控循环架构"}
[要点]{.kicker}

| 架构 / 设置 | 直接记忆通路 | 循环参数（$d_\textrm{in}=d$） | $T=200$ 回忆准确率 | WikiText-103（nat/字节） | 训练深度 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **朴素 RNN（均匀尺度）** | $\tanh(\mathbf{W}_\textrm{hh}\mathbf{h}_{t-1} + \cdots)$, $\rho \approx 0.62$ | $2d^2$ | $0.12$（随机猜测） | — | $T$ 个顺序步 |
| **朴素 RNN（LeCun 正态）** | $\tanh(\mathbf{W}_\textrm{hh}\mathbf{h}_{t-1} + \cdots)$, $\rho \approx 1.02$ | $2d^2$ | $0.12$–$0.24$（$T=100$ 时可达 $1.00$） | $1.346$–$1.349$（$d=302$ 时为 $1.332$–$1.337$） | $T$ 个顺序步 |
| **LSTM（零门偏置）** | $\mathbf{c}_t = \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \tilde{\mathbf{c}}_t$, $f_0 = 0.5$ | $8d^2$ | $0.12$（$T \ge 50$ 时为随机猜测） | **$1.292$–$1.296$** | $T$ 个顺序步 |
| **GRU（零门偏置）** | $\mathbf{h}_t = \mathbf{z}_t \odot \mathbf{h}_{t-1} + (1-\mathbf{z}_t)\odot \tilde{\mathbf{h}}_t$ | $6d^2$ | $0.12$–$0.13$（$T \ge 50$ 时为随机猜测） | **$1.297$–$1.300$** | $T$ 个顺序步 |
| **LSTM / GRU（保留门 $+5$）** | 初始门 $\sigma(5) = 0.993$（$\tau_{1/2} \approx 103$） | $8d^2$ / $6d^2$ | **$1.00$**（所有种子） | — | $T$ 个顺序步 |
:::

