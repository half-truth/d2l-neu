# 循环神经网络
:label:`sec_rnn`

:numref:`sec_language-model` 中基于计数的语言模型由紧邻前驱的短窗口预测每个
token。三元模型只以它前面的两个 token 为条件；文档中更早的任何内容对它的预测都没
有影响。单纯加宽窗口很快会撞墙：横跨 20 个 BPE token 的计数表要跟踪
$1024^{20} \approx 10^{60}$ 个上下文；即便是读取 $m$ 个拼接 token 嵌入的固定窗口
的神经网络 :cite:`Bengio.Ducharme.Vincent.ea.2003`，对 $m + 1$ 步之前的任何 token
依旧一无所知，而参数量却随 $m$ 线性增长。

在 :numref:`sec_sequence` 中，我们引入了一种根本不同的方法：*潜*自回归模型把整个
历史压缩成固定大小的*隐状态*向量 $\mathbf{h}_{t-1}$，并由该摘要预测下一个 token，

$$P(x_t \mid x_{<t}) \approx P(x_t \mid \mathbf{h}_{t-1}), \qquad \mathbf{h}_t = g(\mathbf{h}_{t-1}, x_t).$$
:eqlabel:`eq_ht_xt`

在这个递归下，无论前缀多长，每步的计算代价都保持恒定。*循环神经网络*（RNN）用一
个在所有时间步共享权重的神经网络层来参数化转移函数 $g$
:cite:`elman1990finding`。（注意：跨时间步携带的*隐状态*不同于单步内位于输入与
输出之间的前馈*隐藏层*。）在本节中，我们建立 RNN 语言模型的形式、核算其参数量与
计算量，并在《时间机器》上分别从零和使用框架高层层实现它。

```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

```{.python .input #rnn-implementation-implementing-rnn-language-models}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #rnn-implementation-implementing-rnn-language-models}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #rnn-implementation-implementing-rnn-language-models}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #rnn-implementation-implementing-rnn-language-models}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #rnn-implementation-implementing-rnns-1}
%%tab jax
import random
```

## 带隐状态的循环神经网络
:label:`subsec_rnn_w_hidden_states`

理解 RNN 最容易的方式，是从一个单隐层 MLP（:numref:`sec_mlp`）出发，加一条循环连
接。给定 $b$ 个样本、每个 $d$ 个特征的小批量 $\mathbf{X} \in \mathbb{R}^{b \times d}$
（本章用 $b$ 表示批量大小，因为 $n$ 已被 $n$-gram 阶数占用），激活函数为 $\phi$ 的
普通隐藏层计算

$$\mathbf{H} = \phi(\mathbf{X} \mathbf{W}_{\textrm{xh}} + \mathbf{b}_\textrm{h}),$$
:eqlabel:`rnn_h_without_state`

其中 $\mathbf{W}_{\textrm{xh}} \in \mathbb{R}^{d \times h}$、
$\mathbf{b}_\textrm{h} \in \mathbb{R}^{1 \times h}$，随后经输出投影
$\mathbf{O} = \mathbf{H} \mathbf{W}_{\textrm{hq}} + \mathbf{b}_\textrm{q}$ 得到 $q$
个 logit。

现在假设我们收到一串按时间步 $t$ 索引的小批量输入
$\mathbf{X}_t \in \mathbb{R}^{b \times d}$。为了让隐藏表示记住更早的步骤，我们通过
循环权重矩阵 $\mathbf{W}_{\textrm{hh}} \in \mathbb{R}^{h \times h}$ 把前一个隐状态
$\mathbf{H}_{t-1} \in \mathbb{R}^{b \times h}$ 喂回该层：

$$
\begin{aligned}
\mathbf{H}_t &= \phi(\mathbf{X}_t \mathbf{W}_{\textrm{xh}} + \mathbf{H}_{t-1} \mathbf{W}_{\textrm{hh}} + \mathbf{b}_\textrm{h}), \\
\mathbf{O}_t &= \mathbf{H}_t \mathbf{W}_{\textrm{hq}} + \mathbf{b}_\textrm{q}.
\end{aligned}
$$
:eqlabel:`rnn_h_with_state`

由于同样的五个参数张量（循环层中的 $\mathbf{W}_{\textrm{xh}}$、
$\mathbf{W}_{\textrm{hh}}$、$\mathbf{b}_\textrm{h}$，以及输出层中的
$\mathbf{W}_{\textrm{hq}}$、$\mathbf{b}_\textrm{q}$）在每一步都被复用（从
$\mathbf{H}_0 = \mathbf{0}$ 开始），参数量与序列长度完全无关
（:numref:`fig_rnn`）。从展开形式看，运行 $T$ 步的 RNN 就是一个各层共享同一组权
重的 $T$ 层前馈网络。

![带隐状态的 RNN，沿三个相邻时间步展开。每一步都复用同一组权重。](../img/mdl-rnn-unfolded.svg)
:label:`fig_rnn`

注意 :eqref:`rnn_h_with_state` 中的两个矩阵乘积等于把水平拼接的输入与垂直堆叠的权重做一次乘积：

$$[\mathbf{X}_t, \mathbf{H}_{t-1}] \begin{bmatrix} \mathbf{W}_{\textrm{xh}} \\ \mathbf{W}_{\textrm{hh}} \end{bmatrix} = \mathbf{X}_t \mathbf{W}_{\textrm{xh}} + \mathbf{H}_{t-1} \mathbf{W}_{\textrm{hh}}.$$

然而各库仍把两个乘积分开保留，因为训练时所有输入 $\mathbf{X}_1, \ldots, \mathbf{X}_T$ 都是事先已知的，可以把全部 $T$ 步的 $\mathbf{X}_t \mathbf{W}_{\textrm{xh}}$ 批量计算在顺序时间循环之外（习题 :exref:`ex_rnn-input-product`）。

此外，循环状态还能解决*任何*固定窗口模型都不可能完成的任务，例如在每一步报告比特流中 1 的累计个数是偶数还是奇数（奇偶性）：翻转一个比任何固定窗口 $m$ 都更早的比特会反转真实奇偶性，却让最后 $m$ 个比特保持不变；而一个两单元的循环状态就能在任意长度上跟踪奇偶性。

### 每步常量内存
:label:`subsec_rnn-constant-memory`

由于计算 $\mathbf{H}_t$ 只需要 $\mathbf{H}_{t-1}$ 和 $\mathbf{X}_t$，无论序列多长，每步的内存与计算都保持恒定：以 $h = 128$ 个 `float32` 隐藏单元为例，无论模型已读过十个 token 还是一百万个，一条序列的状态只占 512 字节。这个恒定占用也是一种固有的*有损*瓶颈——从前缀中记住的每个细节都必须穿过这 512 字节；不像*注意力*（:numref:`chap_attention`），后者保留每个过去 token 的表示，代价随序列长度增长。

### RNN 语言模型与教师强迫
:label:`subsec_teacher-forcing`

一个 RNN 语言模型每步消费一个 token id，并在全部 $q = |\mathcal{V}|$ 个词表条目上预测下一个 token 的分布（:numref:`fig_rnn_train`）。在第 $t$ 步，小批量中的 $b$ 个 token id 在学到的嵌入表 $\mathbf{E} \in \mathbb{R}^{|\mathcal{V}| \times d}$ 中查找对应行，形成 $\mathbf{X}_t \in \mathbb{R}^{b \times d}$（数学上等同于把 $b \times |\mathcal{V}|$ 的 one-hot 矩阵乘上 $\mathbf{E}$，但不实际生成也不做零乘）。循环层更新 $\mathbf{H}_t$，而 $\textrm{softmax}(\mathbf{O}_t)$ 在链式法则分解 $P(x_1, \ldots, x_T) = \prod_{t=1}^T P(x_t \mid x_{<t})$ 中定义 $P(x_{t+1} \mid x_{\leq t})$（:numref:`sec_language-model`）。

![用教师强迫在《时间机器》的 BPE token 上训练的 RNN 语言模型。目标序列是输入前移一个 token，因此每一步都被训练预测下一个 token。](../img/mdl-rnn-lm-shift.svg)
:label:`fig_rnn_train`

参数量和 FLOPs 都花在哪里？对我们的 $|\mathcal{V}| = 1{,}027$ 个 id 的 BPE 词表（1,024 个 BPE token 加三个特殊 token）、嵌入宽度 $d = 64$、隐藏大小 $h = 128$：

| 部分 | 形状 | 参数 |
|---|---|--:|
| 嵌入表 $\mathbf{E}$ | $1{,}027 \times 64$ | 65,728 |
| 输入权重 $\mathbf{W}_\textrm{xh}$ | $64 \times 128$ | 8,192 |
| 循环权重 $\mathbf{W}_\textrm{hh}$ | $128 \times 128$ | 16,384 |
| 隐层偏置 $\mathbf{b}_\textrm{h}$ | $128$ | 128 |
| 输出权重 $\mathbf{W}_\textrm{hq}$ | $128 \times 1{,}027$ | 131,456 |
| 输出偏置 $\mathbf{b}_\textrm{q}$ | $1{,}027$ | 1,027 |
| 合计 | | 222,915 |

循环层只占 24,704 个参数（模型的 11%）和每个 token $24{,}576$ 次乘加，而词表大小的嵌入层与输出层占 89% 的参数，仅输出投影一项就耗费 $128 \cdot 1{,}027 = 131{,}456$ 次乘加。

训练时，每一步的输入都是语料中的*真值* token，与模型上一步预测了什么无关——这种机制称为*教师强迫*。由于一个窗口内所有真值输入都事先已知，整个窗口的交叉熵损失（困惑度的对数）可在一次前向传播中评估。然而在生成时，每个采样或贪心选出的 token 都被喂回作为下一个输入，使推演暴露于自身的错误之下，正如我们在 :numref:`sec_sequence` 中对含噪正弦波的多步预报。

## 从零实现 RNN 语言模型
:label:`sec_rnn-scratch`

现在我们从头实现这个语言模型的三个组件（循环单元、嵌入查找和输出层）。

### 循环单元

`RNNScratch` 类存储 :eqref:`rnn_h_with_state` 的参数，取 $\phi = \tanh$。我们以 $\sigma = 0.01$ 从 $\mathcal{N}(0, \sigma^2)$ 抽取 $\mathbf{W}_{\textrm{xh}}$ 与 $\mathbf{W}_{\textrm{hh}}$，并把 $\mathbf{b}_\textrm{h}$ 初始化为零。在这个尺度下，$\mathbf{W}_{\textrm{hh}}$ 的谱半径约为 $\sigma\sqrt{h} \approx 0.11$，因此未训练的单元会迅速衰减其过去状态，把是否需要长出循环权重的决定留给训练。

:begin_tab:`tensorflow`
每个权重获得自己的初始化器对象。不带种子的 Keras 初始化器每次被调用都返回相同的值，所以共享一个初始化器会使 $\mathbf{W}_{\textrm{hh}}$ 的前几行成为 $\mathbf{W}_{\textrm{xh}}$ 的副本。
:end_tab:

```{.python .input #rnn-implementation-the-recurrent-cell-1}
%%tab mxnet
class RNNScratch(d2l.Module):  #@save
    """The RNN model implemented from scratch."""
    def __init__(self, num_inputs, num_hiddens, sigma=0.01):
        super().__init__()
        self.save_hyperparameters()
        self.W_xh = gluon.Parameter('W_xh', shape=(num_inputs, num_hiddens),
                                    init=init.Normal(sigma))
        self.W_hh = gluon.Parameter('W_hh', shape=(num_hiddens, num_hiddens),
                                    init=init.Normal(sigma))
        self.b_h = gluon.Parameter('b_h', shape=(num_hiddens,),
                                   init=init.Zero())
        self.initialize()
```

```{.python .input #rnn-implementation-the-recurrent-cell-1}
%%tab pytorch
class RNNScratch(d2l.Module):  #@save
    """The RNN model implemented from scratch."""
    def __init__(self, num_inputs, num_hiddens, sigma=0.01):
        super().__init__()
        self.save_hyperparameters()
        self.W_xh = nn.Parameter(
            d2l.randn(num_inputs, num_hiddens) * sigma)
        self.W_hh = nn.Parameter(
            d2l.randn(num_hiddens, num_hiddens) * sigma)
        self.b_h = nn.Parameter(d2l.zeros(num_hiddens))
```

```{.python .input #rnn-implementation-the-recurrent-cell-1}
%%tab tensorflow
class RNNScratch(d2l.Module):  #@save
    """The RNN model implemented from scratch."""
    def __init__(self, num_inputs, num_hiddens, sigma=0.01):
        super().__init__()
        self.save_hyperparameters()
        self.W_xh = self.add_weight(  # One initializer per weight
            name='W_xh', shape=(num_inputs, num_hiddens),
            initializer=tf.keras.initializers.RandomNormal(stddev=sigma))
        self.W_hh = self.add_weight(
            name='W_hh', shape=(num_hiddens, num_hiddens),
            initializer=tf.keras.initializers.RandomNormal(stddev=sigma))
        self.b_h = self.add_weight(name='b_h', shape=(num_hiddens,),
                                   initializer='zeros')
```

```{.python .input #rnn-implementation-the-recurrent-cell-1}
%%tab jax
class RNNScratch(nnx.Module):  #@save
    """The RNN model implemented from scratch."""
    def __init__(self, num_inputs, num_hiddens, sigma=0.01, rngs=None):
        rngs = nnx.Rngs(random.getrandbits(32)) if rngs is None else rngs
        self.num_inputs, self.num_hiddens = num_inputs, num_hiddens
        self.sigma = sigma
        self.W_xh = nnx.Param(
            rngs.params.normal((num_inputs, num_hiddens)) * sigma)
        self.W_hh = nnx.Param(
            rngs.params.normal((num_hiddens, num_hiddens)) * sigma)
        self.b_h = nnx.Param(jnp.zeros(num_hiddens))
```

前向传播在形状为（`num_steps`、`batch_size`、`num_inputs`）的 `inputs` 的首轴（时间轴）上循环，未提供隐状态时把它初始化为零，并返回全部逐步隐状态列表以及最终状态。

:begin_tab:`mxnet`
MXNet 版本此处以及下文语言模型中都通过 `data()` 读取参数的值。
:end_tab:

:begin_tab:`jax`
编译训练步时，Python 循环会被展开成每个时间步一份单元副本，因此编译时间随步数增长。本节末尾的简洁实现改用 `nnx.RNN`，它在 `jax.lax.scan` 下运行该单元并且只编译一次。
:end_tab:

```{.python .input #rnn-implementation-the-recurrent-cell-2}
%%tab mxnet
@d2l.add_to_class(RNNScratch)  #@save
def forward(self, inputs, state=None):
    if state is None:
        # Initial state with shape: (batch_size, num_hiddens)
        state = d2l.zeros((inputs.shape[1], self.num_hiddens),
                          ctx=inputs.ctx)
    outputs = []
    for X in inputs:  # Shape of inputs: (num_steps, batch_size, num_inputs)
        state = d2l.tanh(d2l.matmul(X, self.W_xh.data()) +
                         d2l.matmul(state, self.W_hh.data()) +
                         self.b_h.data())
        outputs.append(state)
    return outputs, state
```

```{.python .input #rnn-implementation-the-recurrent-cell-2}
%%tab pytorch
@d2l.add_to_class(RNNScratch)  #@save
def forward(self, inputs, state=None):
    if state is None:
        # Initial state with shape: (batch_size, num_hiddens)
        state = d2l.zeros((inputs.shape[1], self.num_hiddens),
                          device=inputs.device)
    outputs = []
    for X in inputs:  # Shape of inputs: (num_steps, batch_size, num_inputs)
        state = d2l.tanh(d2l.matmul(X, self.W_xh) +
                         d2l.matmul(state, self.W_hh) + self.b_h)
        outputs.append(state)
    return outputs, state
```

```{.python .input #rnn-implementation-the-recurrent-cell-2}
%%tab tensorflow
@d2l.add_to_class(RNNScratch)  #@save
def forward(self, inputs, state=None):
    if state is None:
        # Initial state with shape: (batch_size, num_hiddens)
        state = tf.zeros((tf.shape(inputs)[1], self.num_hiddens))
    outputs = []
    for X in tf.unstack(inputs):  # Shape: (num_steps, batch_size, num_inputs)
        state = d2l.tanh(d2l.matmul(X, self.W_xh) +
                         d2l.matmul(state, self.W_hh) + self.b_h)
        outputs.append(state)
    return outputs, state
```

```{.python .input #rnn-implementation-the-recurrent-cell-2}
%%tab jax
@d2l.add_to_class(RNNScratch)  #@save
def __call__(self, inputs, state=None):
    if state is None:
        # Initial state with shape: (batch_size, num_hiddens)
        state = jnp.zeros((inputs.shape[1], self.num_hiddens))
    outputs = []
    for X in inputs:  # Shape of inputs: (num_steps, batch_size, num_inputs)
        state = d2l.tanh(d2l.matmul(X, self.W_xh) +
                         d2l.matmul(state, self.W_hh) + self.b_h)
        outputs.append(state)
    return outputs, state
```

为了验证循环单元的维度，我们先在一个形状为 `(num_steps, batch_size, num_inputs)` 的哑小批量 `X` 上运行 `RNNScratch` 前向。

```{.python .input #rnn-implementation-the-recurrent-cell-3}
batch_size, num_inputs, num_hiddens, num_steps = 2, 16, 32, 100
rnn = RNNScratch(num_inputs, num_hiddens)
X = d2l.ones((num_steps, batch_size, num_inputs))
outputs, state = rnn(X)
```

现在定义一个 `check_shape` 辅助函数（后续章节也会复用），确认堆叠 `outputs` 得到 `(num_steps, batch_size, num_hiddens)`，而 `state` 的形状为 `(batch_size, num_hiddens)`。

```{.python .input #rnn-implementation-the-recurrent-cell-4}
def check_shape(a, shape):  #@save
    """Check the shape of a tensor."""
    assert a.shape == shape, \
            f'tensor\'s shape {a.shape} != expected shape {shape}'

check_shape(d2l.stack(outputs, 0), (num_steps, batch_size, num_hiddens))
check_shape(state, (batch_size, num_hiddens))
```

### 嵌入层与输出层

`RNNLMScratch` 用一个嵌入表 `E` 和一个输出投影（`W_hq`、`b_q`）包住循环单元
`rnn`，并可选地对嵌入和隐状态施加 dropout。嵌入行从 $\mathcal{N}(0, 1)$ 初始化
（与单位尺度的 one-hot 输入相匹配），而输出权重取尺度 $\sigma = 0.01$、偏置为零，
使未训练的模型产生接近零的 logit、初始困惑度接近 $|\mathcal{V}|$。子类化
`d2l.Classifier` 即获得平均交叉熵损失，并覆写 `validation_step` 直接记录该损失，
使其指数给出验证困惑度。

```{.python .input #rnn-implementation-from-token-ids-to-embeddings-1}
%%tab mxnet
class RNNLMScratch(d2l.Classifier):  #@save
    """The RNN-based language model implemented from scratch."""
    def __init__(self, rnn, vocab_size, lr=0.01, dropout=0, emb_dropout=0):
        super().__init__()
        self.save_hyperparameters()
        self.sigma = getattr(rnn, 'sigma', 0.01)  # Scale of the output weights
        self.init_params()

    def init_params(self):
        self.E = gluon.Parameter(
            'E', shape=(self.vocab_size, self.rnn.num_inputs),
            init=init.Normal(1))
        self.W_hq = gluon.Parameter(
            'W_hq', shape=(self.rnn.num_hiddens, self.vocab_size),
            init=init.Normal(self.sigma))
        self.b_q = gluon.Parameter('b_q', shape=(self.vocab_size,),
                                   init=init.Zero())
        for param in (self.E, self.W_hq, self.b_q):  # The cell has its own
            param.initialize()

    def validation_step(self, batch):
        return self.loss(self(*batch[:-1]), batch[-1])
```

```{.python .input #rnn-implementation-from-token-ids-to-embeddings-1}
%%tab pytorch
class RNNLMScratch(d2l.Classifier):  #@save
    """The RNN-based language model implemented from scratch."""
    def __init__(self, rnn, vocab_size, lr=0.01, dropout=0, emb_dropout=0):
        super().__init__()
        self.save_hyperparameters()
        self.sigma = getattr(rnn, 'sigma', 0.01)  # Scale of the output weights
        self.init_params()

    def init_params(self):
        self.E = nn.Parameter(
            d2l.randn(self.vocab_size, self.rnn.num_inputs))
        self.W_hq = nn.Parameter(
            d2l.randn(self.rnn.num_hiddens, self.vocab_size) * self.sigma)
        self.b_q = nn.Parameter(d2l.zeros(self.vocab_size))

    def validation_step(self, batch):
        return self.loss(self(*batch[:-1]), batch[-1])
```

```{.python .input #rnn-implementation-from-token-ids-to-embeddings-1}
%%tab tensorflow
class RNNLMScratch(d2l.Classifier):  #@save
    """The RNN-based language model implemented from scratch."""
    def __init__(self, rnn, vocab_size, lr=0.01, dropout=0, emb_dropout=0):
        super().__init__()
        self.save_hyperparameters()
        self.sigma = getattr(rnn, 'sigma', 0.01)  # Scale of the output weights
        self.init_params()

    def init_params(self):
        self.E = self.add_weight(
            name='E', shape=(self.vocab_size, self.rnn.num_inputs),
            initializer=tf.keras.initializers.RandomNormal(stddev=1))
        self.W_hq = self.add_weight(
            name='W_hq', shape=(self.rnn.num_hiddens, self.vocab_size),
            initializer=tf.keras.initializers.RandomNormal(stddev=self.sigma))
        self.b_q = self.add_weight(name='b_q', shape=(self.vocab_size,),
                                   initializer='zeros')

    def validation_step(self, batch):
        return self.loss(self(*batch[:-1], training=False), batch[-1])
```

```{.python .input #rnn-implementation-from-token-ids-to-embeddings-1}
%%tab jax
class RNNLMScratch(d2l.Classifier):  #@save
    """The RNN-based language model implemented from scratch."""
    def __init__(self, rnn, vocab_size, lr=0.01, dropout=0, emb_dropout=0,
                 rngs=None):
        super().__init__()
        self.save_hyperparameters(ignore=['rnn', 'rngs'])
        self.rnn = rnn
        rngs = nnx.Rngs(random.getrandbits(32)) if rngs is None else rngs
        sigma = getattr(rnn, 'sigma', 0.01)  # Scale of the output weights
        self.E = nnx.Param(rngs.params.normal((vocab_size, rnn.num_inputs)))
        self.W_hq = nnx.Param(rngs.params.normal(
            (rnn.num_hiddens, vocab_size)) * sigma)
        self.b_q = nnx.Param(jnp.zeros(vocab_size))
        self.drop = nnx.Dropout(dropout, rngs=rngs)
        self.emb_drop = nnx.Dropout(emb_dropout, rngs=rngs)

    def validation_step(self, batch):
        return self.loss(self(*batch[:-1]), batch[-1])
```

由于数据加载器产出形状为（`batch_size`、`num_steps`）的小批量，`embedding` 在索引 `E` 之前先转置 token id，返回一个首轴为时间的（`num_steps`、`batch_size`、`num_inputs`）张量。

```{.python .input #rnn-implementation-from-token-ids-to-embeddings-2}
%%tab mxnet
@d2l.add_to_class(RNNLMScratch)  #@save
def embedding(self, X):
    # Output shape: (num_steps, batch_size, num_inputs)
    return self.E.data()[X.T]
```

```{.python .input #rnn-implementation-from-token-ids-to-embeddings-2}
%%tab pytorch
@d2l.add_to_class(RNNLMScratch)  #@save
def embedding(self, X):
    # Output shape: (num_steps, batch_size, num_inputs)
    return self.E[X.T]
```

```{.python .input #rnn-implementation-from-token-ids-to-embeddings-2}
%%tab tensorflow
@d2l.add_to_class(RNNLMScratch)  #@save
def embedding(self, X):
    # Output shape: (num_steps, batch_size, num_inputs)
    return tf.gather(self.E, tf.transpose(X))
```

```{.python .input #rnn-implementation-from-token-ids-to-embeddings-2}
%%tab jax
@d2l.add_to_class(RNNLMScratch)  #@save
def embedding(self, X):
    # Output shape: (num_steps, batch_size, num_inputs)
    return self.E[X.T]
```

`output_layer` 把各步状态堆叠成形状（`batch_size`、`num_steps`、`num_hiddens`），并在一次批量矩阵乘积中施加共享的输出投影；而 `forward` 把嵌入查找、dropout、循环单元和输出投影串联起来。

```{.python .input #rnn-implementation-the-output-layer-1}
%%tab mxnet
@d2l.add_to_class(RNNLMScratch)  #@save
def output_layer(self, rnn_outputs):
    # A list of per-step states, or a tensor whose first axis is time
    H = d2l.stack(list(rnn_outputs), 1)  # (batch_size, num_steps, num_hiddens)
    return d2l.matmul(H, self.W_hq.data()) + self.b_q.data()

@d2l.add_to_class(RNNLMScratch)  #@save
def forward(self, X, state=None):
    # npx.dropout is active only inside autograd.record, that is, in training
    embs = npx.dropout(self.embedding(X), p=self.emb_dropout)
    rnn_outputs, _ = self.rnn(embs, state)
    H = d2l.stack(list(rnn_outputs), 0)  # (num_steps, batch_size, num_hiddens)
    return self.output_layer(npx.dropout(H, p=self.dropout))
```

```{.python .input #rnn-implementation-the-output-layer-1}
%%tab pytorch
@d2l.add_to_class(RNNLMScratch)  #@save
def output_layer(self, rnn_outputs):
    # A list of per-step states, or a tensor whose first axis is time
    H = d2l.stack(list(rnn_outputs), 1)  # (batch_size, num_steps, num_hiddens)
    return d2l.matmul(H, self.W_hq) + self.b_q

@d2l.add_to_class(RNNLMScratch)  #@save
def forward(self, X, state=None):
    embs = F.dropout(self.embedding(X), self.emb_dropout, self.training)
    rnn_outputs, _ = self.rnn(embs, state)
    H = d2l.stack(list(rnn_outputs), 0)  # (num_steps, batch_size, num_hiddens)
    return self.output_layer(F.dropout(H, self.dropout, self.training))
```

```{.python .input #rnn-implementation-the-output-layer-1}
%%tab tensorflow
@d2l.add_to_class(RNNLMScratch)  #@save
def output_layer(self, rnn_outputs):
    # A list of per-step states, or a tensor whose first axis is time
    H = d2l.stack(list(rnn_outputs), 1)  # (batch_size, num_steps, num_hiddens)
    return d2l.matmul(H, self.W_hq) + self.b_q

@d2l.add_to_class(RNNLMScratch)  #@save
def forward(self, X, state=None):
    embs = self.embedding(X)
    if self.training:  # tf.nn.dropout is always active; apply it in training
        embs = tf.nn.dropout(embs, self.emb_dropout)
    rnn_outputs, _ = self.rnn(embs, state)
    if self.training:  # A list of per-step states (scratch) or one tensor
        rnn_outputs = tf.nest.map_structure(
            lambda H: tf.nn.dropout(H, self.dropout), rnn_outputs)
    return self.output_layer(rnn_outputs)
```

```{.python .input #rnn-implementation-the-output-layer-1}
%%tab jax
@d2l.add_to_class(RNNLMScratch)  #@save
def output_layer(self, rnn_outputs):
    # A list of per-step states, or a tensor whose first axis is time
    H = d2l.stack(list(rnn_outputs), 1)  # (batch_size, num_steps, num_hiddens)
    return d2l.matmul(H, self.W_hq) + self.b_q

@d2l.add_to_class(RNNLMScratch)  #@save
def forward(self, X, state=None):
    embs = self.emb_drop(self.embedding(X))
    rnn_outputs, _ = self.rnn(embs, state)
    H = d2l.stack(list(rnn_outputs), 0)  # (num_steps, batch_size, num_hiddens)
    return self.output_layer(self.drop(H))
```

把一个形状为（`batch_size`、`num_steps`）的 token 下标哑小批量传入 `RNNLMScratch`，可以确认返回的 logit 张量 `outputs` 形状为（`batch_size`、`num_steps`、`vocab_size`）。

```{.python .input #rnn-implementation-the-output-layer-2}
%%tab pytorch, mxnet, tensorflow
model = RNNLMScratch(rnn, vocab_size=1024)
outputs = model(d2l.ones((batch_size, num_steps), dtype=d2l.int64))
check_shape(outputs, (batch_size, num_steps, 1024))
```

```{.python .input #rnn-implementation-the-output-layer-2}
%%tab jax
model = RNNLMScratch(rnn, vocab_size=1024)
outputs = model(d2l.ones((batch_size, num_steps), dtype=d2l.int32))
check_shape(outputs, (batch_size, num_steps, 1024))
```

## 梯度裁剪

由于展开的 RNN 在 $T$ 步上施加同一个转移雅可比矩阵，梯度可能随 $T$ 指数式地缩小或
膨胀（:numref:`sec_bptt`）。一次突发的梯度尖峰会让参数移动欧几里得距离
$\eta\|\mathbf{g}\|$，越过一阶泰勒近似成立的局部区域，在单独一步中抵消掉几十次更
新。与其整体缩小 $\eta$，*梯度裁剪*把全局梯度范数（在所有模型参数上联合计算）的上
限设为阈值 $\theta$：把 $\mathbf{g}$ 投影到半径为 $\theta$ 的球上：

$$\mathbf{g} \leftarrow \min\left(1, \frac{\theta}{\|\mathbf{g}\|}\right) \mathbf{g}.$$
:eqlabel:`eq_grad_clipping`

比 $\theta$ 更长的梯度被缩回到长度 $\theta$ 而不改变方向，更短的梯度则保持不变
（:numref:`fig_grad-clipping`）。

![梯度裁剪即投影到半径为 $\theta$ 的球上。长梯度 $\mathbf{g}$ 沿自身方向被缩放到长度 $\theta$，而球内的梯度 $\mathbf{g}'$ 保持不变。](../img/mdl-rnn-grad-clipping.svg)
:label:`fig_grad-clipping`

只要 `gradient_clip_val` 为正，`d2l.Trainer`（:numref:`sec_oo-design`）就会在反向传播之后、优化器步之前施加 :eqref:`eq_grad_clipping`。

:begin_tab:`mxnet, pytorch`
下面的方法原地重新缩放每个参数的梯度。
:end_tab:

:begin_tab:`tensorflow`
下面的方法返回（可能被重新缩放的）梯度，由编译后的训练步交给优化器。
:end_tab:

:begin_tab:`jax`
JAX 的 Trainer 在其编译后的训练步里用 optax 变换更新参数，所以裁剪也放在那里：
`prepare_optimizer` 把 `clip_gradients` 变成 optax 变换，并串在模型的优化器前面。
:end_tab:

```{.python .input #rnn-implementation-gradient-clipping}
%%tab mxnet
@d2l.add_to_class(d2l.Trainer)  #@save
def clip_gradients(self, grad_clip_val, model):
    params = [p.data() for p in model.collect_params().values()
              if p.grad_req != 'null']
    norm = mnp.sqrt(sum((p.grad ** 2).sum() for p in params))
    scale = mnp.minimum(grad_clip_val / norm, 1.0)  # no `if` on the host
    for param in params:
        param.grad[:] *= scale
```

```{.python .input #rnn-implementation-gradient-clipping}
%%tab pytorch
@d2l.add_to_class(d2l.Trainer)  #@save
def clip_gradients(self, grad_clip_val, model):
    params = [p for p in model.parameters() if p.requires_grad]
    norm = torch.sqrt(sum(torch.sum(p.grad ** 2) for p in params))
    scale = torch.clamp(grad_clip_val / norm, max=1.0)  # no `if` on the host
    for param in params:
        param.grad.mul_(scale)
```

```{.python .input #rnn-implementation-gradient-clipping}
%%tab tensorflow
@d2l.add_to_class(d2l.Trainer)  #@save
def clip_gradients(self, grad_clip_val, grads):
    grad_clip_val = tf.constant(grad_clip_val, dtype=tf.float32)
    new_grads = [tf.convert_to_tensor(grad) if isinstance(
        grad, tf.IndexedSlices) else grad for grad in grads]
    norm = tf.math.sqrt(sum((tf.reduce_sum(grad ** 2)) for grad in new_grads))
    scale = tf.minimum(1.0, grad_clip_val / norm)
    return [grad * scale for grad in new_grads]
```

```{.python .input #rnn-implementation-gradient-clipping}
%%tab jax
def clip_gradients(grad_clip_val, grads):  #@save
    """Rescale the gradients to global norm at most grad_clip_val."""
    grad_leaves, _ = jax.tree_util.tree_flatten(grads)
    norm = jnp.sqrt(sum(jnp.vdot(x, x) for x in grad_leaves))
    clip = lambda grad: jnp.where(norm < grad_clip_val,
                                  grad, grad * (grad_clip_val / norm))
    return jax.tree_util.tree_map(clip, grads)

@d2l.add_to_class(d2l.Trainer)  #@save
def prepare_optimizer(self, model):
    val = self.gradient_clip_val
    key = (jax.tree.structure(model), type(model).configure_optimizers, val)
    if key not in d2l.optimizer_cache:
        tx = model.configure_optimizers()
        if val > 0:  # The closure holds only val, not the trainer
            clip = lambda grads, params: clip_gradients(val, grads)
            tx = optax.chain(optax.stateless(clip), tx)
        d2l.optimizer_cache.clear()
        d2l.optimizer_cache[key] = tx
    self.optim = nnx.Optimizer(model, d2l.optimizer_cache[key],
                               wrt=nnx.Param)
```

## 训练与评估

`d2l.TimeMachine`（:numref:`sec_language-model`）编码这部小说的 65,741 个 BPE token，产出 $T = 32$ 个重叠窗口的小批量——50,000 个用于训练、5,000 个用于验证，中间隔开 32 个窗口，使任何验证 token 都不会作为训练目标出现。由于每个窗口都从 $\mathbf{H}_0 = \mathbf{0}$ 开始，反向传播被*截断*在 32 步（:numref:`sec_bptt`）。

```{.python .input #rnn-implementation-training-1}
data = d2l.TimeMachine(batch_size=1024, num_steps=32)
```

### 一个朴素模型与裁剪的作用

我们先实例化 222,915 参数的基线模型（$d = 64$、$h = 128$、无 dropout），SGD 学习率 $\eta = 4$。

```{.python .input #rnn-implementation-training-2}
%%tab pytorch, mxnet, jax
rnn = RNNScratch(num_inputs=64, num_hiddens=128)
model = RNNLMScratch(rnn, vocab_size=len(data.vocab), lr=4)
```

```{.python .input #rnn-implementation-training-2}
%%tab tensorflow
with d2l.try_gpu():
    rnn = RNNScratch(num_inputs=64, num_hiddens=128)
    model = RNNLMScratch(rnn, vocab_size=len(data.vocab), lr=4)
```

在训练开始前，我们把随机初始化的嵌入矩阵 `model.E` 的一份 NumPy 副本存入 `E_init`，以便度量 SGD 把它移动了多远。

```{.python .input #rnn-implementation-a-plain-model-1}
%%tab mxnet
E_init = d2l.numpy(model.E.data()).copy()
```

```{.python .input #rnn-implementation-a-plain-model-1}
%%tab pytorch, tensorflow
E_init = d2l.numpy(model.E).copy()
```

```{.python .input #rnn-implementation-a-plain-model-1}
%%tab jax
E_init = d2l.numpy(model.E[...]).copy()
```

接下来我们评估未训练模型的初始验证困惑度 `ppl_init`，然后以 `gradient_clip_val=1` 的梯度裁剪把 `model` 训练 10 个 epoch。

```{.python .input #rnn-implementation-training-3}
trainer = d2l.Trainer(max_epochs=10, gradient_clip_val=1, num_gpus=1)
ppl_init = math.exp(trainer.evaluate(model, data)['loss'])
print(f'initial validation perplexity {ppl_init:.0f}')
trainer.fit(model, data)
```

对最终验证交叉熵损失 `trainer.history['val_loss'][-1]` 取指数，即得训练好的基线模型的验证困惑度 `ppl_plain`。

```{.python .input #rnn-implementation-training-4}
ppl_plain = math.exp(trainer.history['val_loss'][-1])
print(f'validation perplexity {ppl_plain:.1f}')
```

初始验证困惑度接近 $|\mathcal{V}| = 1{,}027$；十个 epoch 后，裁剪过的模型验证困惑度降到约 85 到 100，尽管它的损失在第一个 epoch 中常常远高于起始值（与此同时训练困惑度降到该值的一半以下，因为 222,915 个参数开始过拟合 50,000 个训练 token）。

为了看清为什么在 $\eta = 4$ 时梯度裁剪必不可少，我们定义一个辅助函数 `unclipped_model()`，用它构造一个架构与学习率完全相同的全新基线实例。

```{.python .input #rnn-implementation-a-plain-model-2}
%%tab pytorch, mxnet, jax
def unclipped_model():
    return RNNLMScratch(RNNScratch(num_inputs=64, num_hiddens=128),
                        vocab_size=len(data.vocab), lr=4)
```

```{.python .input #rnn-implementation-a-plain-model-2}
%%tab tensorflow
def unclipped_model():
    with d2l.try_gpu():
        return RNNLMScratch(RNNScratch(num_inputs=64, num_hiddens=128),
                            vocab_size=len(data.vocab), lr=4)
```

现在我们不用梯度裁剪训练三个独立的未设种子实例，把每次运行逐 epoch 的验证困惑度记入 `ppl_runs`，并报告其峰值与终值。

```{.python .input #rnn-implementation-a-plain-model-3}
ppl_runs = []
for run in range(3):  # Three unseeded runs, no clipping
    trainer_unclipped = d2l.Trainer(max_epochs=10, num_gpus=1)
    trainer_unclipped.board.display = False  # One plot for all runs below
    trainer_unclipped.fit(unclipped_model(), data)
    ppls = [math.exp(loss) for loss in trainer_unclipped.history['val_loss']]
    ppl_runs.append(ppls)
    print(f'run {run + 1}: highest {max(ppls):.3g}, final {ppls[-1]:.3g}')
finals = [ppls[-1] for ppls in ppl_runs]
print(f'{sum(f > 2 * ppl_plain for f in finals)} of 3 runs end above twice '
      f'the clipped {ppl_plain:.3g}; finals from {min(finals):.3g} to '
      f'{max(finals):.3g}')
```

把 `ppl_runs` 中三条未裁剪轨迹与裁剪基线 `ppl_clipped` 画在对数轴上，不稳定性一目了然。

```{.python .input #rnn-implementation-a-plain-model-4}
ppl_clipped = [math.exp(loss) for loss in trainer.history['val_loss']]
d2l.plot(list(range(1, 11)), [ppl_clipped] + ppl_runs, 'epoch',
         'validation perplexity', yscale='log',
         legend=['clipped', 'run 1', 'run 2', 'run 3'],
         legend_loc='outside', figsize=(5, 2.5))
```

没有裁剪时，梯度尖峰让验证困惑度剧烈跳动，有时远高于未训练基线的 1,027，多数运行结束时困惑度超过裁剪模型的两倍。把裁剪后的验证困惑度换算为每字节比特数（:numref:`subsec_bits-per-byte`），即用 $\log_2 \textrm{ppl}$ 除以每个 BPE token 的平均 UTF-8 字节数（$\approx 2.8$）：

```{.python .input #rnn-implementation-training-5}
ids = d2l.numpy(data.X[data.num_train:data.num_train+data.num_val, 0]).tolist()
bytes_per_token = len(data.tokenizer.decode(ids).encode('utf-8')) / len(ids)
print(f'{bytes_per_token:.2f} bytes/token, '
      f'{math.log2(ppl_plain) / bytes_per_token:.2f} bits per byte')
```

### SGD 下的嵌入与带 Dropout 的更宽模型

检视 $\mathbf{E}$ 的每一行在这十个 epoch 的 SGD 中移动了多远，会暴露出第二个瓶颈。我们先把训练好的嵌入表取出为 NumPy 数组 `E_final`。

```{.python .input #rnn-implementation-embeddings-under-sgd-1}
%%tab mxnet
E_final = d2l.numpy(model.E.data())
```

```{.python .input #rnn-implementation-embeddings-under-sgd-1}
%%tab pytorch, tensorflow
E_final = d2l.numpy(model.E)
```

```{.python .input #rnn-implementation-embeddings-under-sgd-1}
%%tab jax
E_final = d2l.numpy(model.E[...])
```

在全部词表行上计算 `E_final` 与 `E_init` 之间的相对欧几里得位移 `change`，可以看出每个 token 向量移动了多少。

```{.python .input #rnn-implementation-embeddings-under-sgd-2}
change = (((E_final - E_init) ** 2).sum(1) / (E_init ** 2).sum(1)) ** 0.5
print(f'mean change of an embedding row: {change.mean():.1%} of its length')
```

由于第 $i$ 行只从 token $i$ 出现的位置获得梯度，而损失对整个小批量中 $1{,}024 \times 32 = 32{,}768$ 个 token 取平均，在统一的学习率下，稀有或中频 token 只得到极小的梯度，使 $\mathbf{E}$ 几乎冻结。像 Adam（:numref:`sec_adam`）这样的自适应优化器会按坐标重新缩放步长，使嵌入移动得多得多（在习题中探讨）；但我们也能在 SGD 内直接处理：把嵌入从 $d = 64$ 加宽到 $d = 512$，使被稠密更新的输入矩阵 $\mathbf{W}_{\textrm{xh}}$ 获得远更丰富的随机特征基；同时加入 dropout（嵌入 0.1、隐状态 0.5）以抑制过拟合。

```{.python .input #rnn-implementation-a-wider-embedding-with-dropout-1}
%%tab pytorch, mxnet, jax
rnn = RNNScratch(num_inputs=512, num_hiddens=128)
model = RNNLMScratch(rnn, vocab_size=len(data.vocab), lr=4, dropout=0.5,
                     emb_dropout=0.1)
```

```{.python .input #rnn-implementation-a-wider-embedding-with-dropout-1}
%%tab tensorflow
with d2l.try_gpu():
    rnn = RNNScratch(num_inputs=512, num_hiddens=128)
    model = RNNLMScratch(rnn, vocab_size=len(data.vocab), lr=4, dropout=0.5,
                         emb_dropout=0.1)
```

我们用同样的学习率 `lr=4` 和裁剪阈值 `gradient_clip_val=1`，把这个更宽的正则化模型训练 10 个 epoch。

```{.python .input #rnn-implementation-a-wider-embedding-with-dropout-2}
trainer = d2l.Trainer(max_epochs=10, gradient_clip_val=1, num_gpus=1)
trainer.fit(model, data)
```

由最终验证损失，我们既算出验证困惑度 `ppl_scratch`，也算出对应的以每字节比特数表示的压缩率。

```{.python .input #rnn-implementation-a-wider-embedding-with-dropout-3}
ppl_scratch = math.exp(trainer.history['val_loss'][-1])
print(f'validation perplexity {ppl_scratch:.1f}, '
      f'{math.log2(ppl_scratch) / bytes_per_token:.2f} bits per byte')
```

验证困惑度从 85–100 降到约 60，每字节比特数从 2.3–2.4 降到约 2.1。

### 与 Kneser–Ney 的比较及有效上下文地平线

2.1 比特/字节与插值式 Kneser--Ney 平滑（:numref:`subsec_kneser-ney`）相比如何？Kneser--Ney 三元模型在 :numref:`sec_language-model` 中达到的 $1.9$ 比特/字节不能当作标尺：那个数字是在剥离为字母和空格的小写文本上测得的，而本节建模的是保留大写、标点与换行的原始小说。因此我们在完全相同的 50,000 个 BPE 训练 token 上拟合 Kneser--Ney $n$-gram（$n = 2, 3, 4$），并在 `val[32:]` 上评估它们——每个 token 作为其 32 token 验证窗口的最终目标被打分。

```{.python .input #rnn-implementation-training-6}
first_tokens = d2l.numpy(data.X[:, 0]).tolist()  # First token of each window
train = first_tokens[:data.num_train]
val = first_tokens[data.num_train:data.num_train + data.num_val]
lp_kns = {n: d2l.kneser_ney(train, val, len(data.vocab), n)[32:]
          for n in (2, 3, 4)}
for n, lp in lp_kns.items():
    bits = -sum(lp) / len(lp) / math.log(2)
    print(f'KN {n}-gram: {bits / bytes_per_token:.2f} bits per byte')
lp_kn = lp_kns[3]
```

为了在完全相同的留出 token `val[32:]` 上给训练好的 RNN 打分，我们选取最终目标覆盖 `val[32:]` 的那段验证窗口切片 `[start:stop]`。

```{.python .input #rnn-implementation-comparison-with-kneser-ney-1}
start, stop = data.num_train, data.num_train + data.num_val - 32  # val[32:]
```

在评估模式下以 1,024 个窗口为一批，对 `data.X[start:stop]` 运行 `model`，收集到形状为全部 32 个窗口步的逐位置目标对数概率矩阵 `logp`。

```{.python .input #rnn-implementation-comparison-with-kneser-ney-2}
%%tab mxnet
X_val = data.X[start:stop].as_in_ctx(d2l.try_gpu())
Y_val = data.Y[start:stop].as_in_ctx(d2l.try_gpu())
logp = d2l.numpy(mnp.concatenate([  # Log-probability of every target
    npx.pick(npx.log_softmax(model(X_val[i:i + 1024])), Y_val[i:i + 1024])
    for i in range(0, len(X_val), 1024)]))
```

```{.python .input #rnn-implementation-comparison-with-kneser-ney-2}
%%tab pytorch
model.eval()
with torch.inference_mode():  # Log-probability of every target
    logp = d2l.numpy(torch.cat([
        F.log_softmax(model(X.to(d2l.try_gpu())), -1).gather(
            -1, Y.to(d2l.try_gpu())[..., None])[..., 0]
        for X, Y in zip(data.X[start:stop].split(1024),
                        data.Y[start:stop].split(1024))]))
```

```{.python .input #rnn-implementation-comparison-with-kneser-ney-2}
%%tab tensorflow
X_val, Y_val = data.X[start:stop], data.Y[start:stop]
logp = d2l.numpy(tf.concat([  # Log-probability of every target
    tf.gather(tf.nn.log_softmax(model(X_val[i:i + 1024], training=False)),
              Y_val[i:i + 1024], batch_dims=2)
    for i in range(0, len(X_val), 1024)], 0))
```

```{.python .input #rnn-implementation-comparison-with-kneser-ney-2}
%%tab jax
model_eval = nnx.view(model, deterministic=True, raise_if_not_found=False)
X_val, Y_val = data.X[start:stop], data.Y[start:stop]
logp = d2l.numpy(jnp.concatenate([  # Log-probability of every target
    jnp.take_along_axis(jax.nn.log_softmax(model_eval(X_val[i:i + 1024])),
                        Y_val[i:i + 1024, :, None], -1)[..., 0]
    for i in range(0, len(X_val), 1024)]))
```

RNN 与三元模型得到几乎相同的平均值。它们的预测也一样吗？`logp` 的最后一列给同样
的 `val[32:]` token 打分，与 `lp_kn` 相同，因此我们可以逐 token 比较这两个模型。我
们还给它们的等权混合 $0.5\, P_\textrm{RNN} + 0.5\, P_\textrm{KN}$ 打分——这是把神
经语言模型与基于计数的模型结合的常用做法
:cite:`Mikolov.Kombrink.Burget.ea.2011`。

```{.python .input #rnn-comparison-with-kneser-ney-and-effective-context-horizon-1}
lp_rnn, lp_tri = logp[:, -1], np.array(lp_kn)
lp_mix = np.logaddexp(lp_rnn, lp_tri) + math.log(0.5)  # 0.5 P_RNN + 0.5 P_KN
for name, lp in [('RNN', lp_rnn), ('KN trigram', lp_tri), ('mixture', lp_mix)]:
    print(f'{name}: {-lp.mean() / math.log(2) / bytes_per_token:.2f} '
          'bits per byte')
print(f'RNN more confident on {np.mean(lp_rnn > lp_tri):.0%} of the tokens')
```

两个模型平均打平，但逐 token 并不同。RNN 在大约一半 token 上给出更高概率，三元模
型在另一半上更高，而混合模型比三元模型低约 0.06 比特/字节，胜过两个成员。

混合只能在成员分歧处获益，说明这两个模型学到的东西有部分不同。这让"打平"更令人困
惑，而非更少。为什么一个读了 32 个 token 历史的循环网络，会落到与一个只回看两个
token 的 Kneser--Ney 三元模型相近的 $\approx 2.1$ 比特/字节？为了看清训练好的 RNN
实际用了多少上下文，我们把它在每个窗口位置 $1, \ldots, 32$ 上的平均验证每字节比特
数，与 Kneser--Ney 三元基线画在一起。

```{.python .input #rnn-implementation-comparison-with-kneser-ney-4}
bits = -logp.mean(0) / math.log(2) / bytes_per_token  # One per position
kn_bits = -sum(lp_kn) / len(lp_kn) / math.log(2) / bytes_per_token
positions = np.arange(1, data.num_steps + 1)
d2l.plot(positions, [bits, [kn_bits] * data.num_steps],
         'tokens of context', 'bits per byte', legend=['RNN', 'KN trigram'],
         figsize=(4.5, 3))
print('bits per byte with 1, 2, 3, 4, 8, 32 tokens of context:',
      [round(float(bits[k - 1]), 2) for k in (1, 2, 3, 4, 8, 32)])
```

这条诊断曲线解释了这个平局。几乎全部收益都在第二个上下文 token 处到来，它把损失降低约 0.15，从约 2.3 降到约 2.14 比特/字节。第三个 token 只添一两个百分之一，而从第 4 位到第 32 位曲线是平的。尽管隐状态在前向传播中*可以*依赖全部 32 个 token，训练好的模型只利用了最后两三个。

为什么这么少？一种解释是优化：本应教会单元使用远处 token 的梯度，在回传途中每步都在缩小，我们将在 :numref:`sec_bptt` 中度量。另一种解释是数据：50,000 个训练 token 可能几乎没有包含"从两三个位置之前能学到什么"的信息。上面打印的 Kneser--Ney 模型支持第二种解释。它们靠计数拟合，没有可能消失的梯度，却在同一处饱和：三元比二元改善 0.15 比特/字节，而 4-gram 比三元只改善 0.01。我们的实验无法区分两种解释。干净的检验需要一个梯度能在长滞后上存活的模型，并在同样的 token 上训练——:numref:`chap_modern_rnn` 构建了这样的模型。

## 文本生成

训练完成后，我们的语言模型通过 `predict` 自回归地生成文本：它先在用户的前缀 token 上预热隐状态，然后通过把每个被选中的 token 喂回作为下一个输入来生成 `num_tokens` 个延续 token（当 `temperature=0.0` 时用贪心 argmax，否则从温度缩放的 softmax 中采样；见 :numref:`sec_decoding`）。

```{.python .input #rnn-implementation-generating-text-1}
%%tab mxnet
@d2l.add_to_class(RNNLMScratch)  #@save
def predict(self, prefix, num_tokens, tok, device=None, temperature=0.0):
    outputs, state = tok.encode(prefix), None
    for i in range(len(outputs) - 1):  # Warm up on the prefix
        X = d2l.tensor([[outputs[i]]], ctx=device)
        _, state = self.rnn(self.embedding(X), state)
    for _ in range(num_tokens):  # Generate num_tokens continuation tokens
        X = d2l.tensor([[outputs[-1]]], ctx=device)
        rnn_outputs, state = self.rnn(self.embedding(X), state)
        logits = self.output_layer(rnn_outputs)[0, 0]
        if temperature == 0:  # Greedy: the highest-scoring token
            token = logits.argmax()
        else:  # Sample from the softmax of logits / temperature
            token = npx.random.categorical(npx.softmax(logits / temperature))
        outputs.append(int(token))
    return tok.decode(outputs)
```

```{.python .input #rnn-implementation-generating-text-1}
%%tab pytorch
@d2l.add_to_class(RNNLMScratch)  #@save
@torch.inference_mode()  # Generation needs no autograd graph
def predict(self, prefix, num_tokens, tok, device=None, temperature=0.0):
    outputs, state = tok.encode(prefix), None
    for i in range(len(outputs) - 1):  # Warm up on the prefix
        X = d2l.tensor([[outputs[i]]], device=device)
        _, state = self.rnn(self.embedding(X), state)
    for _ in range(num_tokens):  # Generate num_tokens continuation tokens
        X = d2l.tensor([[outputs[-1]]], device=device)
        rnn_outputs, state = self.rnn(self.embedding(X), state)
        logits = self.output_layer(rnn_outputs)[0, 0]
        if temperature == 0:  # Greedy: the highest-scoring token
            token = logits.argmax()
        else:  # Sample from the softmax of logits / temperature
            token = torch.distributions.Categorical(
                logits=logits / temperature).sample()
        outputs.append(int(token))
    return tok.decode(outputs)
```

```{.python .input #rnn-implementation-generating-text-1}
%%tab tensorflow
@d2l.add_to_class(RNNLMScratch)  #@save
def predict(self, prefix, num_tokens, tok, device=None, temperature=0.0):
    outputs, state = tok.encode(prefix), None
    for i in range(len(outputs) - 1):  # Warm up on the prefix
        X = d2l.tensor([[outputs[i]]])
        _, state = self.rnn(self.embedding(X), state)
    for _ in range(num_tokens):  # Generate num_tokens continuation tokens
        X = d2l.tensor([[outputs[-1]]])
        rnn_outputs, state = self.rnn(self.embedding(X), state)
        logits = self.output_layer(rnn_outputs)[0]  # Shape: (1, vocab_size)
        if temperature == 0:  # Greedy: the highest-scoring token
            token = tf.argmax(logits[0])
        else:  # Sample from the softmax of logits / temperature
            token = tf.random.categorical(logits / temperature, 1)[0, 0]
        outputs.append(int(token))
    return tok.decode(outputs)
```

```{.python .input #rnn-implementation-generating-text-1}
%%tab jax
@d2l.add_to_class(RNNLMScratch)  #@save
def predict(self, prefix, num_tokens, tok, device=None, temperature=0.0):
    model = nnx.view(self, deterministic=True, use_running_average=True,
                     raise_if_not_found=False)
    outputs, state = tok.encode(prefix), None
    for i in range(len(outputs) - 1):  # Warm up on the prefix
        X = d2l.tensor([[outputs[i]]])
        _, state = model.rnn(model.embedding(X), state)
    for _ in range(num_tokens):  # Generate num_tokens continuation tokens
        X = d2l.tensor([[outputs[-1]]])
        rnn_outputs, state = model.rnn(model.embedding(X), state)
        logits = model.output_layer(rnn_outputs)[0, 0]
        if temperature == 0:  # Greedy: the highest-scoring token
            token = logits.argmax()
        else:  # Sample from the softmax of logits / temperature
            token = jax.random.categorical(d2l.get_key(), logits / temperature)
        outputs.append(int(token))
    return tok.decode(outputs)
```

让我们用贪心解码（`temperature=0.0`）测试 `model.predict`，从提示 `'The Time Traveller'` 生成 50 个 token 的续写。

```{.python .input #rnn-implementation-generating-text-2}
%%tab mxnet, pytorch
d2l.print_wrapped(repr(model.predict('The Time Traveller', 50,
                                     data.tokenizer, d2l.try_gpu())))
```

```{.python .input #rnn-implementation-generating-text-2}
%%tab tensorflow, jax
d2l.print_wrapped(repr(model.predict('The Time Traveller', 50,
                                     data.tokenizer)))
```

由于贪心解码是确定性的，一旦隐状态重访某个近期短语，它就会无限循环下去——这一失效模式我们将在 :numref:`sec_decoding` 中研究并修复。

## 简洁实现
:label:`sec_rnn-concise`

框架提供的循环层把循环步与时间循环融合为优化的底层核。下面的 `RNN` 模块在接口和初始化上与 `RNNScratch` 一致，而 `RNNLM` 通过换用内置的嵌入层与线性层来子类化 `RNNLMScratch`。

:begin_tab:`mxnet`
Gluon 的循环层保留两个偏置向量，一个给输入项、一个给循环项。两者之和充当 $\mathbf{b}_\textrm{h}$，且都从零开始。Gluon 的默认激活是 ReLU，因此我们要求 tanh。
:end_tab:

:begin_tab:`pytorch`
`nn.RNN` 保留两个偏置向量，一个给输入项、一个给循环项。两者之和充当 $\mathbf{b}_\textrm{h}$，且都从零开始。
:end_tab:

:begin_tab:`tensorflow`
`SimpleRNN` 接受 batch-major 输入，因此 `forward` 在进出时各转置一次。与 `RNNScratch` 一样，每个权重获得自己的初始化器对象。
:end_tab:

:begin_tab:`jax`
Flax NNX 为普通循环单元提供 `SimpleCell`。它消费一个时间步和一个显式隐状态，由 `nnx.RNN` 在输入序列上扫描。该单元的输入投影带偏置、循环投影不带，因此单元只有一个偏置向量，与 `RNNScratch` 相同。
:end_tab:

```{.python .input #rnn-implementation-concise-implementation-1}
%%tab mxnet
class RNN(d2l.Module):  #@save
    """The RNN model implemented with high-level APIs."""
    def __init__(self, num_inputs, num_hiddens, sigma=0.01):
        super().__init__()
        self.save_hyperparameters()
        # Gluon's default activation is ReLU; use the tanh of RNNScratch
        self.rnn = gluon.rnn.RNN(num_hiddens, activation='tanh')
        self.rnn.initialize(init.Normal(sigma))  # The biases start at zero

    def forward(self, inputs, H=None):
        if H is None:
            H, = self.rnn.begin_state(inputs.shape[1], ctx=inputs.ctx)
        outputs, (H, ) = self.rnn(inputs, (H, ))
        return outputs, H
```

```{.python .input #rnn-implementation-concise-implementation-1}
%%tab pytorch
class RNN(d2l.Module):  #@save
    """The RNN model implemented with high-level APIs."""
    def __init__(self, num_inputs, num_hiddens, sigma=0.01):
        super().__init__()
        self.save_hyperparameters()
        self.rnn = nn.RNN(num_inputs, num_hiddens)
        for name, param in self.rnn.named_parameters():
            if name.startswith('weight'):
                nn.init.normal_(param, std=sigma)
            else:  # Both bias vectors start at zero
                nn.init.zeros_(param)

    def forward(self, inputs, H=None):
        return self.rnn(inputs, H)
```

```{.python .input #rnn-implementation-concise-implementation-1}
%%tab tensorflow
class RNN(d2l.Module):  #@save
    """The RNN model implemented with high-level APIs."""
    def __init__(self, num_inputs, num_hiddens, sigma=0.01):
        super().__init__()
        self.save_hyperparameters()
        normal = tf.keras.initializers.RandomNormal
        self.rnn = tf.keras.layers.SimpleRNN(
            num_hiddens, kernel_initializer=normal(stddev=sigma),
            recurrent_initializer=normal(stddev=sigma),
            return_sequences=True, return_state=True)

    # Keras builds the layer by calling `call` with named arguments, which
    # `Module.call(X, *args)` cannot pass on, so we name the state here
    def call(self, inputs, H=None, training=None):
        return self.forward(inputs, H)

    def forward(self, inputs, H=None):
        # The keras layer is batch-major: transpose in and out
        outputs, H = self.rnn(tf.transpose(inputs, perm=[1, 0, 2]), H)
        return tf.transpose(outputs, perm=[1, 0, 2]), H
```

```{.python .input #rnn-implementation-concise-implementation-1}
%%tab jax
class RNN(nnx.Module):  #@save
    """The RNN model implemented with high-level APIs."""
    def __init__(self, num_inputs, num_hiddens, sigma=0.01, rngs=None):
        rngs = nnx.Rngs(random.getrandbits(32)) if rngs is None else rngs
        self.num_inputs, self.num_hiddens = num_inputs, num_hiddens
        self.sigma = sigma
        normal = nnx.initializers.normal(sigma)
        cell = nnx.SimpleCell(num_inputs, num_hiddens, kernel_init=normal,
                              recurrent_kernel_init=normal, rngs=rngs)
        self.rnn = nnx.RNN(cell, time_major=True, return_carry=True,
                           rngs=rngs)

    def __call__(self, inputs, H=None):
        H, outputs = self.rnn(inputs, initial_carry=H)
        return outputs, H
```

:begin_tab:`pytorch`
`nn.Embedding` 默认从 $\mathcal{N}(0, 1)$ 抽取其行；`nn.Linear` 的权重则显式设定。
:end_tab:

```{.python .input #rnn-implementation-concise-implementation-2}
%%tab mxnet
class RNNLM(d2l.RNNLMScratch):  #@save
    """The RNN-based language model implemented with high-level APIs."""
    def init_params(self):
        self.emb = nn.Embedding(self.vocab_size, self.rnn.num_inputs,
                                weight_initializer=init.Normal(1))
        self.linear = nn.Dense(self.vocab_size, flatten=False,
                               weight_initializer=init.Normal(self.sigma))
        # The recurrent layer initializes itself (d2l.RNN) or is initialized
        # by its owner; here we initialize only the layers defined here
        self.emb.initialize()
        self.linear.initialize()

    def embedding(self, X):
        return self.emb(X.T)

    def output_layer(self, hiddens):
        return d2l.swapaxes(self.linear(hiddens), 0, 1)
```

```{.python .input #rnn-implementation-concise-implementation-2}
%%tab pytorch
class RNNLM(d2l.RNNLMScratch):  #@save
    """The RNN-based language model implemented with high-level APIs."""
    def init_params(self):
        self.emb = nn.Embedding(self.vocab_size, self.rnn.num_inputs)
        self.linear = nn.Linear(self.rnn.num_hiddens, self.vocab_size)
        nn.init.normal_(self.linear.weight, std=self.sigma)
        nn.init.zeros_(self.linear.bias)

    def embedding(self, X):
        return self.emb(X.T)

    def output_layer(self, hiddens):
        return d2l.swapaxes(self.linear(hiddens), 0, 1)
```

```{.python .input #rnn-implementation-concise-implementation-2}
%%tab tensorflow
class RNNLM(d2l.RNNLMScratch):  #@save
    """The RNN-based language model implemented with high-level APIs."""
    def init_params(self):
        normal = tf.keras.initializers.RandomNormal
        self.emb = tf.keras.layers.Embedding(
            self.vocab_size, self.rnn.num_inputs,
            embeddings_initializer=normal(stddev=1))
        self.linear = tf.keras.layers.Dense(
            self.vocab_size, kernel_initializer=normal(stddev=self.sigma))

    def embedding(self, X):
        return self.emb(tf.transpose(X))

    def output_layer(self, hiddens):
        return d2l.transpose(self.linear(hiddens), (1, 0, 2))
```

```{.python .input #rnn-implementation-concise-implementation-2}
%%tab jax
class RNNLM(d2l.RNNLMScratch):  #@save
    """The RNN-based language model implemented with high-level APIs."""
    def __init__(self, rnn, vocab_size, lr=0.01, dropout=0, emb_dropout=0,
                 rngs=None):
        d2l.Classifier.__init__(self)
        self.save_hyperparameters(ignore=['rnn', 'rngs'])
        self.rnn = rnn
        rngs = nnx.Rngs(random.getrandbits(32)) if rngs is None else rngs
        sigma = getattr(rnn, 'sigma', 0.01)  # Scale of the output weights
        self.emb = nnx.Embed(vocab_size, rnn.num_inputs,
                             embedding_init=nnx.initializers.normal(1.0),
                             rngs=rngs)
        self.linear = nnx.Linear(
            rnn.num_hiddens, vocab_size,
            kernel_init=nnx.initializers.normal(sigma), rngs=rngs)
        self.drop = nnx.Dropout(dropout, rngs=rngs)
        self.emb_drop = nnx.Dropout(emb_dropout, rngs=rngs)

    def embedding(self, X):
        return self.emb(X.T)

    def output_layer(self, hiddens):
        return d2l.swapaxes(self.linear(hiddens), 0, 1)
```

为了验证我们的高层实现，我们用同样的超参数（$d = 512$、$h = 128$ 以及 dropout）实例化 `RNN` 与 `RNNLM`。

```{.python .input #rnn-implementation-concise-implementation-3}
%%tab pytorch, mxnet, jax
rnn = RNN(num_inputs=512, num_hiddens=128)
model = RNNLM(rnn, vocab_size=len(data.vocab), lr=4, dropout=0.5,
              emb_dropout=0.1)
```

```{.python .input #rnn-implementation-concise-implementation-3}
%%tab tensorflow
with d2l.try_gpu():
    rnn = RNN(num_inputs=512, num_hiddens=128)
    model = RNNLM(rnn, vocab_size=len(data.vocab), lr=4, dropout=0.5,
                  emb_dropout=0.1)
```

现在我们以 `gradient_clip_val=1` 训练 `RNNLM` 10 个 epoch，融合的循环核只耗用从零实现的一小部分实际时间。

```{.python .input #rnn-implementation-concise-implementation-5}
trainer = d2l.Trainer(max_epochs=10, gradient_clip_val=1, num_gpus=1)
trainer.fit(model, data)
```

最后我们报告简洁模型的验证困惑度 `ppl_concise`，并附上从 `'The Time Traveller'` 出发的 30 token 贪心续写。

```{.python .input #rnn-implementation-concise-implementation-6}
%%tab pytorch, mxnet
ppl_concise = math.exp(trainer.history['val_loss'][-1])
pred = model.predict('The Time Traveller', 30, data.tokenizer, d2l.try_gpu())
d2l.print_wrapped(f'perplexity {ppl_concise:.1f}, {pred!r}')
```

```{.python .input #rnn-implementation-concise-implementation-6}
%%tab tensorflow, jax
ppl_concise = math.exp(trainer.history['val_loss'][-1])
pred = model.predict('The Time Traveller', 30, data.tokenizer)
d2l.print_wrapped(f'perplexity {ppl_concise:.1f}, {pred!r}')
```

## 小结

循环神经网络用跨所有时间步共享的权重，由当前输入与前一状态更新一个固定大小的隐状态，从而以把历史压缩成有损状态向量为代价，实现每步恒定的内存与计算。RNN 语言模型把一个嵌入表、一个 $\tanh$ 循环单元和一个词表大小的输出投影（我们基线中 89% 的参数都在这里）组合起来，用教师强迫训练以最小化每 token 交叉熵。全局梯度裁剪（:eqref:`eq_grad_clipping`）防止梯度尖峰在高学习率下把训练带偏。在《时间机器》上，带 dropout 的更宽嵌入把 SGD 训练的 RNN 带到 $\approx 2.1$ 比特/字节，与插值式 Kneser--Ney 三元模型打平：训练好的朴素 RNN 实际上只利用了最后两三个 token 的上下文。:numref:`sec_bptt` 度量它的梯度能触及多远。

## 习题

1. **分离输入乘积。** 设 $\mathbf{X}_t \in \mathbb{R}^{b \times d}$、$\mathbf{H}_{t-1} \in \mathbb{R}^{b \times h}$ 为 :eqref:`rnn_h_with_state` 中的输入与状态。
    1. 训练时，一个窗口的输入 $\mathbf{X}_1, \ldots, \mathbf{X}_T$ 在计算第一步之前全部已知。$\mathbf{X}_t \mathbf{W}_{\textrm{xh}}$ 与 $\mathbf{H}_{t-1} \mathbf{W}_{\textrm{hh}}$ 这两个乘积中，哪一个可以在一次矩阵乘法中为全部 $T$ 步计算？其因子的形状是什么？哪一个乘积必须留在按时间步的顺序循环内？为什么？
    1. 把循环内每步剩下的工作与拼接形式 $[\mathbf{X}_t, \mathbf{H}_{t-1}]$ 的每步工作量作比较。在生成时，第 $t$ 步的输入是第 $t-1$ 步生成的 token。分离形式的优势在那里还成立吗？
   :exlabel:`ex_rnn-input-product`

1. **暴露偏差。** 教师强迫（:numref:`subsec_teacher-forcing`）让每个训练步都以真实前缀为条件，而生成让每步以模型自己更早的输出为条件。由此产生的错配称为*暴露偏差* :cite:`Ranzato.Chopra.Auli.ea.2016`。
    1. 设生成时每个 token 都从模型的下一 token 分布中采样，且当前缀正确时模型给正确的下一 token 赋概率 $1 - \epsilon$。$T$ 个生成 token 中不含错误的概率是多少？对 $\epsilon = 0.01$、$T = 100$ 求值。
    1. *计划采样*（scheduled sampling）:cite:`Bengio.Vinyals.Jaitly.ea.2015` 在训练时让模型接触自己的输出：每一步以某个概率把上一步模型预测采样的 token 而非真实 token 作为输入。这放弃了 :numref:`subsec_teacher-forcing` 所依赖的教师强迫的哪个性质？这对一个训练窗口的计算有什么改变？

1. **循环中的窗口。** 神经 $n$-gram 读取最近 $m$ 个输入嵌入的固定窗口。在 :eqref:`rnn_h_with_state` 中取 $\phi$ 为恒等映射、$\mathbf{b}_\textrm{h} = \mathbf{0}$，并令状态有 $h = md$ 个单元。
    1. 选择 $\mathbf{W}_{\textrm{xh}}$ 与 $\mathbf{W}_{\textrm{hh}}$，使得从 $\mathbf{H}_0 = \mathbf{0}$ 出发，对每个 $t \geq m$，状态都是拼接 $\mathbf{H}_t = [\mathbf{X}_t, \mathbf{X}_{t-1}, \ldots, \mathbf{X}_{t-m+1}]$。
    1. 证明 $\mathbf{W}_{\textrm{hh}}^m = \mathbf{0}$，并解释为什么这意味着没有任何早于 $m$ 步的输入会影响 $\mathbf{H}_t$。
    1. 对 $d = 256$、$m = 20$，这个构造需要多少个状态单元？解释状态只有 256 个单元的 RNN 必须如何替代存储窗口。

1. [code] **把嵌入查找写成乘积。** 设 $\mathbf{E} \in \mathbb{R}^{|\mathcal{V}| \times d}$ 为嵌入表，$\mathbf{x}$ 保存一个 $b$ 个 token 的小批量的 token id。
    1. 分别用"选取 $\mathbf{x}$ 所索引的 $\mathbf{E}$ 行"与"把 $\mathbf{x}$ 的 $b \times |\mathcal{V}|$ one-hot 矩阵与 $\mathbf{E}$ 相乘"计算一次输入，确认两者一致。对 $|\mathcal{V}| \in \{10^3, 10^4, 10^5\}$、$d = b = 256$ 给两者计时，并说明各自的运行时间如何随 $|\mathcal{V}|$ 增长。
    1. 用自动微分对被选中各行的全部元素之和关于 $\mathbf{E}$ 求导。梯度的哪些行非零？当某个 token 在小批量中出现多次时，对应行包含什么？对 $|\mathcal{V}| = 10^4$、$b = 256$ 个均匀随机抽取的 id，估计获得非零梯度的行所占比例。

1. **任何窗口之外的奇偶性。** ● 设 $x_1, x_2, \ldots$ 为比特序列，第 $t$ 步的期望输出为 $x_1 + \cdots + x_t$ 的奇偶性。
    1. 证明：任何只读最后 $m$ 个输入的模型，无论 $m$ 多大，都无法在长度超过 $m$ 的序列的每一步都给出正确输出。
    1. 设 $\phi$ 为阈值激活。构造一个形如 :eqref:`rnn_h_with_state` 的两隐单元 RNN，使它对任意序列长度都在每一步输出等于奇偶性。给出权重，并证明一个隐单元不够。
    1. 为了让之后所有步的输出都正确，隐状态必须保留关于 $x_1, \ldots, x_t$ 的多少比特信息？把它与 :numref:`subsec_rnn-constant-memory` 中把状态描述为有损定长摘要联系起来。

1. [code] **梯度裁剪消融。** 只要 `gradient_clip_val` 为正，`d2l.Trainer` 就施加投影 :eqref:`eq_grad_clipping`。
    1. 在第一个 epoch 的每次更新中记录裁剪前的梯度范数并作图。裁剪多久生效一次？在什么时候生效？
    1. 本节多数未裁剪的运行在 `lr=4` 时跳变。把学习率减半，直到连续三次未裁剪运行在验证困惑度上都没有跳变。它们十个 epoch 后的验证困惑度与 `lr=4` 的裁剪运行相比如何？那么裁剪使什么成为可能？
    1. 把 `RNNScratch` 中的 $\tanh$ 换成 ReLU 再训练，分别在有、无裁剪下进行。还需要裁剪吗？用隐状态取值范围解释与 $\tanh$ 单元的差异。

1. [code] **可用的历史。** 每个训练窗口都从零状态开始，因此模型从未被训练使用超过 `num_steps` 个 token 的上下文，而按位置的损失显示它实际用得更少。相比之下，`predict` 在整个前缀和每个生成 token 上携带状态。用两种方式在 512 个连续验证 token 上评估训练好的模型：像训练时那样每 32 个 token 把状态重置为零；以及在全部 512 个 token 上携带状态。比较两者的平均交叉熵。携带状态是有益、有害还是无差别？这个答案说明模型在超出训练地平线后到达了什么状态？

1. [code] **Adam。** 用 :numref:`sec_adam` 的 Adam 优化器取代 SGD，训练带更宽嵌入的模型：子类化 `RNNLMScratch`，覆写 `configure_optimizers` 返回学习率 0.003 的 Adam，并保持裁剪为 1。
    1. 在 `emb_dropout=0.2` 下，像上面的比较那样给 `val[32:]` 的 token 打分，并把它的每字节比特数与 SGD 模型、Kneser–Ney 三元与 4-gram、以及 $\lambda = 0.5$ 时 RNN 与三元的混合作比较。
    1. 分别在 `emb_dropout=0.1` 与 0.2 下记录每个 epoch 后的验证损失。它在哪个 epoch 最低？之后发生了什么？
    1. 再次度量训练中嵌入行移动了多远。为什么 Adam 让它移动得比 SGD 更远？

1. [code] **词汇表大小与每字节比特数。** ● 用更宽的嵌入在 `d2l.TimeMachine` 中以 `vocab_size` 512、1,024、2,048 和 4,096 重新训练模型。窗口数量取决于词表大小，因此按比例划分：先构建一次数据集读出 `n = len(data.X)`，再用 `num_train=int(0.8 * n)` 和 `num_val=n - int(0.8 * n)` 重新构建。（事后设置 `data.num_train` 会跳过"把验证 token 排除在训练目标之外"的那一步。）这样每个模型都在大致相同的文本段落上训练与验证。它们的每 token 困惑度不可比，因此请用每字节比特数比较。
    1. 哪个词表大小给出最低的每字节比特数？
    1. 嵌入表与输出层的参数量、以及语料的 token 长度如何随词表大小变化？这些效应中哪一个最能解释你测到的趋势？

1. [code] **跨书泛化。** ● 子类化 `d2l.TimeMachine` 并覆写 `_download`，让它返回另一部 H. G. Wells 小说（例如《世界大战》，Project Gutenberg 电子书 36）的文本。在新小说上训练分词器与模型。
    1. 用它自己小说的留出文本与《时间机器》分别评估模型，两者都用新小说的分词器编码。报告两者的困惑度与每字节比特数。
    1. 记 $s = \log_2(\textrm{ppl})$ 为每 token 惊奇度、$b$ 为被评估文本的每 token 字节数，则每字节比特数为 $s / b$。《时间机器》（TM）的每字节比特数与新小说留出文本（own）的每字节比特数之比可分解为
       $$\frac{s_\textrm{TM}}{s_\textrm{own}} \cdot \frac{b_\textrm{own}}{b_\textrm{TM}}.$$
       第一个因子反映模型的预测，第二个反映分词器的压缩。度量这两个因子。哪一个离 1 更远？

:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/336)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/486)
:end_tab:

:begin_tab:`tensorflow`
[Discussions](https://d2l.discourse.group/t/1052)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/18014)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §8.4]{.kicker}

Recurrent Neural Networks<br>**隐状态循环 · 权重共享 · 常量内存 · 教师强迫 · 梯度裁剪 · 与 Kneser–Ney 的比较 · 框架 API**
:::
:::

::: {.slide title="为什么固定窗口神经模型会撞上地平线之墙"}
[动机与潜自回归状态]{.kicker}

::: {.cols .vc}
::: {.col}
$$P(x_t \mid x_{<t}) \approx P(x_t \mid \mathbf{h}_{t-1}), \qquad \mathbf{h}_t = g(\mathbf{h}_{t-1}, x_t)$$

- **参数线性增长与硬性截断：** 拼接 $m$ 个宽度为 $d$ 的嵌入，每个滞后增加 $d \times h$ 个权重（$d=64, h=128$ 时为 $+8{,}192$），却依然对 token $t - m - 1$ 一无所知。
- **共享权重的循环状态：** **RNN** 把前缀压缩成固定大小的向量 $\mathbf{h}_t \in \mathbb{R}^h$，每步用共享权重更新——在任意长度 $T$ 下都保持参数量与每步计算 $O(1)$。
:::

::: {.col .fig}
@fig:ch08-rnn-window-vs-recurrent-params
:::
:::
:::

::: {.slide title="从 MLP 隐藏层到循环状态"}
[循环层的表述]{.kicker}

::: {.cols .vc}
::: {.col}
$$\begin{aligned}
\mathbf{H}_t &= \phi(\mathbf{X}_t\mathbf{W}_{\textrm{xh}} + \mathbf{H}_{t-1}\mathbf{W}_{\textrm{hh}} + \mathbf{b}_{\textrm{h}}) \\
\mathbf{O}_t &= \mathbf{H}_t\mathbf{W}_{\textrm{hq}} + \mathbf{b}_{\textrm{q}}
\end{aligned}$$

- **小批量约定：** 批量大小 $b$、嵌入宽度 $d$、隐状态大小 $h$、词表大小 $q = |\mathcal{V}|$，非线性 $\phi = \tanh$。
- **五个共享参数张量：** $(\mathbf{W}_{\textrm{xh}}, \mathbf{W}_{\textrm{hh}}, \mathbf{b}_{\textrm{h}}, \mathbf{W}_{\textrm{hq}}, \mathbf{b}_{\textrm{q}})$ 从 $\mathbf{H}_0 = \mathbf{0}$ 起在每个时间步被复用。
:::

::: {.col .fig}
@fig:ch08-rnn-cell-dimensions
:::
:::
:::

::: {.slide title="跨时间展开 RNN 与共享权重"}
[时间展开与状态持久性]{.kicker}

沿 $T$ 个时间步展开后，RNN 是一个 $T$ 层深的前馈网络，其中每一层共享相同的权重 $(\mathbf{W}_{\textrm{xh}}, \mathbf{W}_{\textrm{hh}}, \mathbf{b}_{\textrm{h}})$：

::: {.cols .vc}
::: {.col}
- **一维标量脉冲轨迹：** 考虑 $h_t = \tanh(x_t + 0.5\,h_{t-1})$，$h_0 = 0$，脉冲 $(x_1, x_2, x_3) = (1, 0, 0)$：
  - $t = 1$：$h_1 = \tanh(1 + 0) = 0.76$
  - $t = 2$：$h_2 = \tanh(0 + 0.5 \times 0.76) = 0.36$
  - $t = 3$：$h_3 = \tanh(0 + 0.5 \times 0.36) = 0.18$
- **循环记忆的持久性：** 即便输入回到 $0$ 之后，最初的脉冲仍随时间延续，其衰减速率由 $\mathbf{W}_{\textrm{hh}}$ 决定。
:::

::: {.col .fig}
![](../img/mdl-rnn-unfolded.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="拼接输入对比批量输入投影"}
[线性代数与系统优化]{.kicker}

::: {.cols .vc}
::: {.col}
$$[\mathbf{X}_t, \mathbf{H}_{t-1}] \begin{bmatrix} \mathbf{W}_{\textrm{xh}} \\ \mathbf{W}_{\textrm{hh}} \end{bmatrix} = \mathbf{X}_t \mathbf{W}_{\textrm{xh}} + \mathbf{H}_{t-1} \mathbf{W}_{\textrm{hh}}$$

- **为什么把两个乘积分开：** 教师强迫训练时，全部 $T$ 个窗口输入 $\mathbf{X}_1, \ldots, \mathbf{X}_T$ 都事先已知。
- **把 $\mathbf{X}_{1:T}\mathbf{W}_{\textrm{xh}}$ 提出循环：** 框架把全部 $T$ 个输入投影批量成一个 $(Tb \times d) \times (d \times h)$ 的 GPU GEMM，只把 $\mathbf{H}_{t-1}\mathbf{W}_{\textrm{hh}}$ 留在对 $t$ 的顺序循环里。
:::

::: {.col .fig}
@fig:ch08-rnn-batched-input-gemm
:::
:::
:::

::: {.slide title="表达力与 512 字节状态瓶颈"}
[理论能力对比系统瓶颈]{.kicker}

用递归隐状态取代有限窗口，在**无界的地平线触及**与**有限的状态带宽**之间制造了根本权衡：

- **任何有限窗口 $m$ 都不可能完成的任务（奇偶性）：** 设模型必须在每一步 $t$ 输出比特累计和 $x_1 + \cdots + x_t$ 是偶数还是奇数。翻转比特 $x_{t-m}$ 会翻转第 $t$ 步的真实奇偶性，却不改变最后 $m$ 个比特 $(x_{t-m+1}, \ldots, x_t)$，因此*每一个* $m$ 窗口模型都会在长度 $T > m$ 的序列上失败。一个 2 单元的阈值 RNN 就能对任意 $T$ 解出奇偶性。
- **恒定的 512 字节内存占用：** 由于 $\mathbf{H}_t$ 只依赖 $(\mathbf{H}_{t-1}, \mathbf{X}_t)$，推断时可以丢弃更早的激活。以 $h = 128$ 个 `float32` 单元计，无论前缀是 10 个 token 还是 $10^6$ 个，一条序列的整个状态都是 **$128 \times 4 = 512$ 字节**。
- **有损压缩瓶颈：** 从整个过去中记住的每个细节都必须挤过这 512 字节——记录新信息不可避免地覆盖旧的状态维度（不像注意力，其 KV 缓存按 $O(T)$ 增长）。
:::

::: {.slide title="RNN 语言模型架构与教师强迫"}
[端到端语言模型流水线]{.kicker}

RNN 语言模型把循环单元夹在输入嵌入表 $\mathbf{E} \in \mathbb{R}^{|\mathcal{V}| \times d}$ 与词表大小的输出层 $(\mathbf{W}_{\textrm{hq}}, \mathbf{b}_{\textrm{q}})$ 之间：

::: {.cols .vc}
::: {.col}
- **逐步前向流水线：**
  1. **嵌入查找：** token ID $\mathbf{x}_t \in \{0, \ldots, |\mathcal{V}|-1\}^b$ 选出 $\mathbf{X}_t = \mathbf{E}[\mathbf{x}_t] \in \mathbb{R}^{b \times d}$（等价于 one-hot 相乘 $\textrm{one\_hot}(\mathbf{x}_t)\mathbf{E}$，以 $O(1)$ 完成且不做零乘）。
  2. **循环状态更新：** $\mathbf{H}_t = \tanh(\mathbf{X}_t\mathbf{W}_{\textrm{xh}} + \mathbf{H}_{t-1}\mathbf{W}_{\textrm{hh}} + \mathbf{b}_{\textrm{h}}) \in \mathbb{R}^{b \times h}$。
  3. **下一 token 分布：** $\hat{\mathbf{P}}_{t+1} = \textrm{softmax}(\mathbf{H}_t\mathbf{W}_{\textrm{hq}} + \mathbf{b}_{\textrm{q}}) \in \mathbb{R}^{b \times |\mathcal{V}|}$。
- **教师强迫：** 训练时第 $t$ 步总是接收语料中的**真值 token** $x_t$，使一个窗口内全部 $T$ 个交叉熵损失能在一次前向中评估。
:::

::: {.col .fig}
![](../img/mdl-rnn-lm-shift.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="参数与 FLOPs 究竟花在哪里？"}
[参数与计算核算]{.kicker}

::: {.cols .vc}
::: {.col}
- **基线模型（$|\mathcal{V}| = 1{,}027, d = 64, h = 128$）：** 共 $222{,}915$ 个参数、每 token $156{,}032$ 次乘加（MACs）。
- **循环单元极小（$11.1\%$ 参数）：** $\mathbf{W}_{\textrm{xh}}$（$8{,}192$）与 $\mathbf{W}_{\textrm{hh}} + \mathbf{b}_{\textrm{h}}$（$16{,}512$）合计只占 $24{,}704$ 个参数和 $15.8\%$ 的计算。
- **词表层主导（$88.9\%$ 参数）：** 嵌入 $\mathbf{E}$（$65{,}728$ 参数、$O(1)$ 收集）与输出投影 $\mathbf{W}_{\textrm{hq}} + \mathbf{b}_{\textrm{q}}$（$132{,}483$ 参数、$84.2\%$ 的 FLOPs）占据预算的大头。
:::

::: {.col .fig .big}
@fig:ch08-rnn-param-flop-breakdown
:::
:::
:::

::: {.slide title="从零实现循环单元"}
[从零实现]{.kicker}

`RNNScratch` 以 $\sigma = 0.01$ 把 $\mathbf{W}_{\textrm{xh}}, \mathbf{W}_{\textrm{hh}}$ 初始化为 $\mathcal{N}(0, \sigma^2)$（初始谱半径 $\rho(\mathbf{W}_{\textrm{hh}}) \approx \sigma\sqrt{h} \approx 0.11$，保证初始衰减稳定），并在形状为 `(num_steps, batch_size, num_inputs)` 的 `inputs` 的首轴（时间轴）上循环：

@-rnn-implementation-the-recurrent-cell-1
:::

::: {.slide title="从零实现循环单元（续）"}
[从零实现]{.kicker}

@-rnn-implementation-the-recurrent-cell-2
:::

::: {.slide title="嵌入查找与批量输出投影"}
[从零语言模型封装]{.kicker}

`RNNLMScratch` 在索引 `self.E`（$\mathcal{N}(0, 1)$）之前，把 batch-major 的形状 `(b, T)` token ID `X` 转置为 time-major `(T, b)`，运行 `self.rnn`，并在一次批量矩阵乘积中把全部堆叠的隐状态 `(b, T, h)` 投影为 logit `(b, T, |V|)`：

@-rnn-implementation-from-token-ids-to-embeddings-2
:::

::: {.slide title="嵌入查找与批量输出投影（续）"}
[从零语言模型封装]{.kicker}

@-rnn-implementation-the-output-layer-1

::: {.d2l-note}
**健全性检查初始困惑度：** 由于 $\mathbf{W}_{\textrm{hq}} \sim \mathcal{N}(0, 0.01^2)$、$\mathbf{b}_{\textrm{q}} = \mathbf{0}$，未训练模型输出接近零的 logit，产生均匀概率 $1/|\mathcal{V}|$、交叉熵 $\approx \log(1{,}027) = 6.93$ nats、初始困惑度 $\approx 1{,}027$。
:::
:::

::: {.slide title="全局梯度范数裁剪稳定更新"}
[优化防护]{.kicker}

::: {.cols .vc}
::: {.col}
@-rnn-implementation-gradient-clipping
:::

::: {.col .fig}
$$\mathbf{g} \leftarrow \min\left(1, \frac{\theta}{\|\mathbf{g}\|}\right)\mathbf{g}$$

@fig:ch08-rnn-grad-clipping-ball

- **径向球投影：** 把全局欧几里得梯度范数 $\|\mathbf{g}\|$ 的上限设为 $\theta$，而不扭曲更新方向，防止罕见的雅可比尖峰把权重甩出盆地。
:::
:::
:::

::: {.slide title="训练朴素 RNN 基线（带裁剪）"}
[基线训练与每字节比特数评估]{.kicker}

::: {.cols .vc}
::: {.col}
我们在 $50{,}000$ 个重叠的 32 token 窗口（`batch_size = 1024`）上，以 $\eta = 4$ 的 SGD、全局梯度裁剪 $\theta = 1$ 训练这个 222,915 参数的基线（$d = 64, h = 128$、无 dropout）10 个 epoch：

@!rnn-implementation-training-4

@!rnn-implementation-training-5

- **截断的窗口状态：** 每个 32 token 窗口都把 $\mathbf{H}_0 = \mathbf{0}$ 初始化，把反向传播限制在 32 步。
- **收敛：** 验证困惑度在颠簸的第一个 epoch 之后从 $1{,}027$ 降到约 $85$–$100$；困惑度 $95$ 对应 $\log_2(95) / 2.78 \approx 2.36$ 比特/字节（与此同时训练损失降得更快，因为 22.3 万参数开始过拟合 5 万 token）。
:::

::: {.col .fig}
@!rnn-implementation-training-3
:::
:::
:::

::: {.slide title="消融：没有裁剪时的灾难性不稳定"}
[为什么梯度裁剪必不可少]{.kicker}

为了隔离梯度裁剪的作用，我们在 $\eta = 4$ 下训练三个全新的未裁剪实例（架构完全相同），并把它们的验证困惑度轨迹与裁剪基线画在一起：

::: {.cols .vc}
::: {.col}
@!rnn-implementation-a-plain-model-3

- **剧烈尖峰：** 没有 $\theta = 1$ 的裁剪，爆炸的梯度步把参数甩出盆地，某些运行中验证困惑度远超未训练的 $1{,}027$。
- **最终收敛不可靠：** $\eta = 4$ 下多数未裁剪运行的最终困惑度超过裁剪模型的两倍。
:::

::: {.col .fig}
@!rnn-implementation-a-plain-model-4
:::
:::
:::

::: {.slide title="为什么稀疏嵌入行在 SGD 下几乎不动"}
[诊断 SGD 的嵌入瓶颈]{.kicker}

在 10 个 epoch 的 SGD 之后，度量 $\mathbf{E}$ 全部 1,027 行的相对欧几里得距离 $\|\mathbf{E}_{i,\textrm{final}} - \mathbf{E}_{i,\textrm{init}}\| / \|\mathbf{E}_{i,\textrm{init}}\|$，会暴露一个显著的优化瓶颈：

@!rnn-implementation-embeddings-under-sgd-2

- **稀疏与稠密的梯度累积：** 稠密权重 $(\mathbf{W}_{\textrm{xh}}, \mathbf{W}_{\textrm{hh}}, \mathbf{W}_{\textrm{hq}})$ 累积一个小批量中全部 $b \times T = 1{,}024 \times 32 = 32{,}768$ 个 token 位置的梯度贡献，而嵌入行 $\mathbf{E}_i$ *只*从 token $i$ 出现的那几个位置获得梯度。
- **为什么统一步长的 SGD 在 $\mathbf{E}$ 上停滞：** 除以 $32{,}768$ 后，稀有与中频 token 的行只得到极小的更新（10 个 epoch 中平均每行移动约其长度的 $4\%$），因此 $\mathbf{E}$ 大体上相当于一个冻结的随机投影（像 Adam 这样的自适应优化器会按坐标方差重新缩放，使 $\mathbf{E}$ 迅速移动）。
- **SGD 的补救：** 把随机嵌入基从 $d = 64 \to 512$ 加宽，使 $\mathbf{W}_{\textrm{xh}}$ 有 $8\times$ 更丰富的特征可读，并加入 dropout（`emb_dropout = 0.1`、`dropout = 0.5`）以抑制过拟合。
:::

::: {.slide title="更宽嵌入 + Dropout 达到约 2.1 比特/字节"}
[正则化的更宽模型]{.kicker}

以 $d = 512$、$h = 128$、`emb_dropout = 0.1`、`dropout = 0.5`（$740{,}355$ 参数）在完全相同的 SGD 调度（$\eta = 4, \theta = 1$，10 个 epoch）下训练 `RNNLMScratch`，把验证困惑度削减了三分之一：

::: {.cols .vc}
::: {.col}
@!rnn-implementation-a-wider-embedding-with-dropout-3

- **过拟合被抑制：** 与未正则化的 $d = 64$ 基线不同，dropout 使训练与验证曲线保持接近：10 个 epoch 后两者损失相差约 $0.3$ nats 而非约 $1$。
- **验证改进：** 验证困惑度从 $85\text{--}100$ 降到 $\sim 60$，每字节比特数从 $2.3\text{--}2.4$ 降到 $\mathbf{\approx 2.1\text{ bpb}}$。
:::

::: {.col .fig}
@!rnn-implementation-a-wider-embedding-with-dropout-2
:::
:::
:::

::: {.slide title="把 RNN 与 Kneser–Ney n-gram 作基准比较"}
[神经模型对比经典计数基线]{.kicker}

我们训练好的 RNN（$\approx 2.1$ bpb）与在完全相同的 50,000 个 BPE token 上训练、在 `val[32:]` 上评估的插值式 Kneser–Ney $n$-gram（$n = 2, 3, 4$）相比如何？

@!rnn-implementation-training-6

- **$\approx 2.1$ bpb 上的虚拟平局：** 32 token 窗口的 RNN 恰好与只回看 2 或 3 个 token 的 Kneser–Ney 三元（$2.09$ bpb）和 4-gram（$2.08$ bpb）并列。
- **互补的误差（Mikolov 等，2011）：** 即便总体 bpb 几乎相同，RNN（连续语义表示）与 Kneser–Ney（精确的词汇特指）各在约 $50\%$ 的验证 token 上打败对方；$50/50$ 混合 $0.5\,P_{\textrm{RNN}} + 0.5\,P_{\textrm{KN}}$ 比单独的三元改善约 $0.06$ bpb。
:::

::: {.slide title="诊断 RNN 的有效上下文地平线"}
[为什么 RNN 与三元打平]{.kicker}

::: {.cols .vc}
::: {.col}
为了揭示一个读了 32 个 token 历史的循环网络为何没能领先 3-gram，我们按每个窗口位置 $k \in \{1, \ldots, 32\}$ 分别绘制验证每字节比特数（位置 $k$ 以 $k$ 个上下文 token 为条件）：

- **从 $k = 1 \to 2$ 陡降，随后走平：** 验证损失从 1 个上下文 token 时的 $\approx 2.3$ bpb 降到 2 个 token 时的 $\approx 2.14$ bpb，在 3 个 token 时再降 $0.01$–$0.02$，然后**从第 4 位到第 32 位一直平在 $\approx 2.12$ bpb**。
- **两种候选成因，此处未能区分：** *优化*：梯度每回退一步就衰减（§{sec_bptt}）；*数据*：不使用梯度的 Kneser–Ney 计数在同一处饱和（$n = 2, 3, 4$ 时分别为 $2.24 \to 2.09 \to 2.08$ bpb），因此 50,000 个 token 可能只承载很少的长程信号。
:::

::: {.col .fig}
@!rnn-implementation-comparison-with-kneser-ney-4
:::
:::
:::

::: {.slide title="自回归文本生成与贪心循环"}
[推断与推演行为]{.kicker}

`predict` 方法先运行一个**前缀预热循环**，把用户提示的 token 逐个喂入以构建 $\mathbf{H}_t$；然后运行一个**自回归生成循环**，把每个新选出的 token 喂回作为下一步的输入：

@-rnn-implementation-generating-text-1
:::

::: {.slide title="自回归文本生成与贪心循环（续）"}
[推断与推演行为]{.kicker}

@!rnn-implementation-generating-text-2

::: {.d2l-note .warn}
**为什么贪心解码（`temperature=0.0`）会循环：** 由于循环更新与 $\operatorname*{argmax}_i o_i$ 都是确定性函数，一旦隐状态 $\mathbf{H}_t$ 重访某个早期短语附近的状态，轨迹就锁进一个无限周期循环（§{sec_decoding}）。
:::
:::

::: {.slide title="用框架 RNN 核的简洁实现"}
[高层框架 API]{.kicker}

框架内置的 RNN 层用一个融合核取代我们的 Python `for X in inputs:` 循环：

@-rnn-implementation-concise-implementation-1
:::

::: {.slide title="用框架 RNN 核的简洁实现（续）"}
[高层框架 API]{.kicker}

`RNNLM` 换用内置的嵌入层与稠密层：

@-rnn-implementation-concise-implementation-2
:::

::: {.slide title="验证简洁 RNNLM 的训练与困惑度"}
[等价性与加速]{.kicker}

匹配权重初始化（单元与输出权重 $\mathcal{N}(0, 0.01^2)$、嵌入 $\mathcal{N}(0, 1)$）后，它复现了验证困惑度（$\sim 60$）与循环的贪心推演，而运行时间只是 Python 循环的一小部分：

::: {.cols .vc}
::: {.col}
@-rnn-implementation-concise-implementation-3

@!rnn-implementation-concise-implementation-6
:::

::: {.col .fig}
@!rnn-implementation-concise-implementation-5
:::
:::
:::

::: {.slide title="概念检验：形状、缩放与上下文地平线"}
[检验你的理解]{.kicker}

检验你对 RNN 参数缩放、批量投影与模型集成的掌握：

1. **隐状态维度翻倍（$h: 128 \to 256$）：** 若把 $h$ 从 $128$ 加倍到 $256$，保持 $d = 64$、$|\mathcal{V}| = 1{,}027$，(a) $\mathbf{E}$、(b) $\mathbf{W}_{\textrm{xh}}$ 与 $\mathbf{W}_{\textrm{hq}}$、(c) $\mathbf{W}_{\textrm{hh}}$ 的参数量各按什么精确倍数（$1\times, 2\times, 4\times$）缩放？
2. **训练对比推断中的批量输入投影：** 在 $T = 32$ 步窗口的教师强迫训练中，我们可以在时间循环之前用一次矩阵乘积为全部 32 步计算 $\mathbf{X}_{1:T}\mathbf{W}_{\textrm{xh}}$。为什么这个优化在 32 步自回归文本生成时*不*适用？
3. **为什么 50/50 概率混合能降低惊奇度：** 设 token $A$ 上 $P_{\textrm{RNN}}(A) = 0.50$、$P_{\textrm{KN}}(A) = 0.02$，而 token $B$ 上 $P_{\textrm{RNN}}(B) = 0.02$、$P_{\textrm{KN}}(B) = 0.50$。比较每个单独模型的惊奇度总比特数 $-\log_2 P(A) - \log_2 P(B)$ 与它们的线性混合 $P_{\textrm{mix}} = \frac{1}{2}P_{\textrm{RNN}} + \frac{1}{2}P_{\textrm{KN}}$。

:::

::: {.slide title="概念检验：形状、缩放与上下文地平线（答案）"}
[检验你的理解]{.kicker}

::: {.d2l-note}
**答案：**

1. **(a) $1\times$**（$\mathbf{E} \in \mathbb{R}^{|\mathcal{V}| \times d}$ 与 $h$ 无关）；**(b) $2\times$**（$\mathbf{W}_{\textrm{xh}} \in \mathbb{R}^{d \times h}$ 与 $\mathbf{W}_{\textrm{hq}} \in \mathbb{R}^{h \times |\mathcal{V}|}$ 随 $h$ 线性缩放）；**(c) $4\times$**（$\mathbf{W}_{\textrm{hh}} \in \mathbb{R}^{h \times h}$ 按 $h^2$ 二次缩放：$16{,}384 \to 65{,}536$）。
2. **串行因果依赖：** 生成时，输入 token $x_{t+1}$ 要等第 $t$ 步算完 $\mathbf{H}_t$、投影出 $\mathbf{O}_t$ 并采样出 $x_{t+1}$ 之后才可知。
3. **单独模型：** 每个模型 $-\log_2(0.50) - \log_2(0.02) \approx 1.00 + 5.64 = 6.64\text{ 比特}$。**混合：** $P_{\textrm{mix}}(A) = P_{\textrm{mix}}(B) = 0.26$，耗费 $2 \times (-\log_2 0.26) \approx 3.89\text{ 比特}$（省下 $2.75$ 比特，因为 $\frac{1}{2}(p+q) \ge \frac{1}{2}\max(p,q)$ 至多比更好的专家多付 $1$ 比特）。
:::
:::

::: {.slide title="小结：RNN 语言模型一览"}
[本节要点]{.kicker}

| 组件/机制 | 数学形式 | 形状（$b, T, d, h, \lvert\mathcal{V}\rvert$） | 关键系统与统计洞察 |
|---|---|---|---|
| **嵌入查找** | $\mathbf{X}_t = \mathbf{E}[\mathbf{x}_t] = \textrm{one\_hot}(\mathbf{x}_t)\mathbf{E}$ | $\mathbf{E}: (\lvert\mathcal{V}\rvert, d)$, $\mathbf{X}: (T, b, d)$ | $O(1)$ 行收集；SGD 下稀疏梯度使稀有行移动缓慢 |
| **循环状态更新** | $\mathbf{H}_t = \tanh(\mathbf{X}_t\mathbf{W}_{\textrm{xh}} + \mathbf{H}_{t-1}\mathbf{W}_{\textrm{hh}} + \mathbf{b}_{\textrm{h}})$ | $\mathbf{W}_{\textrm{xh}}: (d, h)$, $\mathbf{W}_{\textrm{hh}}: (h, h)$, $\mathbf{H}_t: (b, h)$ | 基线参数的 $11\%$；任意长度 $T$ 下每条序列 $512$ 字节状态 |
| **输出投影** | $\mathbf{O}_t = \mathbf{H}_t\mathbf{W}_{\textrm{hq}} + \mathbf{b}_{\textrm{q}}$, $\hat{\mathbf{P}}_{t+1} = \textrm{softmax}(\mathbf{O}_t)$ | $\mathbf{W}_{\textrm{hq}}: (h, \lvert\mathcal{V}\rvert)$, $\mathbf{O}: (b, T, \lvert\mathcal{V}\rvert)$ | 基线参数的 $59\%$、每 token 乘加的 $84\%$ 随 $\lvert\mathcal{V}\rvert$ 缩放 |
| **全局梯度裁剪** | $\mathbf{g} \leftarrow \min(1, \theta / \|\mathbf{g}\|)\mathbf{g}$ | 全部 $\Theta$ 上的全局范数 $\|\mathbf{g}\|$ | 防止爆炸的雅可比尖峰在 $\eta = 4$ 时毁掉权重 |
| **有效上下文地平线** | 窗口位置 $k \in \{1, \ldots, 32\}$ 处的损失 | $k \ge 4$ 时平在 $\approx 2.12$ bpb | 朴素 $\tanh$ RNN 与 Kneser–Ney 3-gram 打平：它只利用最后 2–3 个 token（梯度衰减、数据有限，或两者兼有） |
:::
