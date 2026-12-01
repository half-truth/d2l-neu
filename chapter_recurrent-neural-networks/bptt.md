# 时间反向传播
:label:`sec_bptt`

我们在 :numref:`sec_rnn-scratch` 中用 RNN 语言模型做的实验留下两个引人注目的经验
发现：没有梯度裁剪时，多数训练运行都不稳定；有了裁剪，训练可靠地收敛，但学到的网
络只利用了其 32 token 上下文窗口中的最后几个 token。这两个现象共享同一个数学根
源。由于循环网络在每个时间步都施加同一个权重矩阵，任何沿序列反向传播的梯度每一步
都要乘以一个状态雅可比矩阵。经过许多步，这些因子像复利一样复合，使梯度呈几何式地
增长或缩小。

即便一个标量递推 $h_t = w_\textrm{h} h_{t-1} + x_t$ 也能说明原因：展开得到
$h_t = \sum_{s \leq t} w_\textrm{h}^{t-s} x_s$，因此
$\partial h_t / \partial h_{t-k} = w_\textrm{h}^k$。经过四十步，$w_\textrm{h} = 0.9$
把梯度缩到 $0.9^{40} \approx 0.015$，而 $w_\textrm{h} = 1.1$ 把它放大到
$1.1^{40} \approx 45$。爆炸的梯度会立刻破坏优化的稳定性，迫使我们裁剪更新；消失的
梯度更安静却更阴险，它把来自远处 token 的误差信号衰减掉，直到模型无法学到长程依
赖。

在 RNN 中计算梯度不需要新的求导算法：我们把递推沿时间展开成一个共享权重的深层前向
网络，并施加标准的反向传播（:numref:`sec_backprop`），这一过程称为*时间反向传播*
（BPTT）:cite:`Werbos.1990`。下面我们在矩阵形式上直接推导反向递推，度量梯度在
:numref:`sec_rnn-scratch` 训练好的 RNN 中实际能走多远，并考察截断的时间反向传播。

```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

```{.python .input #bptt-backpropagation-through-time}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #bptt-backpropagation-through-time}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #bptt-backpropagation-through-time}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #bptt-backpropagation-through-time}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## Vanishing and Exploding Gradients
:label:`subsec_bptt_analysis`

考虑一个沿 $T$ 步展开、共享循环参数、平均序列损失为 $L = \frac{1}{T}\sum_{t=1}^T l(\mathbf{y}_t, \mathbf{o}_t)$ 的 RNN。反向传播通过把权重矩阵出现的每个时间步的局部梯度贡献求和来处理权重共享。为了透明地看清反向传播的结构，取 :numref:`sec_rnn` 的 RNN，并暂时去掉偏置和 $\tanh$ 非线性（我们随后立即恢复 $\tanh$）。对一个 $b$ 条序列、步输入为 $\mathbf{X}_t \in \mathbb{R}^{b\times d}$ 的小批量，线性 RNN 计算

$$
\begin{aligned}
\mathbf{H}_t &= \mathbf{X}_t \mathbf{W}_\textrm{xh} + \mathbf{H}_{t-1}\mathbf{W}_\textrm{hh}, \\
\mathbf{O}_t &= \mathbf{H}_t \mathbf{W}_\textrm{hq},
\end{aligned}
$$
:eqlabel:`eq_bptt_linear_rnn`

其中 $\mathbf{W}_\textrm{xh}\in\mathbb{R}^{d\times h}$、
$\mathbf{W}_\textrm{hh}\in\mathbb{R}^{h\times h}$、
$\mathbf{W}_\textrm{hq}\in\mathbb{R}^{h\times q}$。:numref:`fig_rnn_bptt` 描绘了
该网络展开的三个时间步，前向传播为灰色、反向传播为红色。

![一个线性 RNN 沿三个时间步展开的前向传播（灰）与反向传播（红）。除最后一个之外，到达每个隐状态的梯度是两条红箭头之和：一条来自它自己的输出，经 $\mathbf{W}_\textrm{hq}^\top$；一条来自下一个状态，经 $\mathbf{W}_\textrm{hh}^\top$。](../img/mdl-rnn-bptt.svg)
:label:`fig_rnn_bptt`

记 $\mathbf{G}_t = \partial L/\partial \mathbf{H}_t$ 为总损失关于 $\mathbf{H}_t$ 的
梯度。由于 $\mathbf{H}_t$ 同时流入其即时输出 $\mathbf{O}_t$ 与下一个隐状态
$\mathbf{H}_{t+1}$，且对右乘的反向传播要乘以转置后的权重矩阵
（:numref:`sec_backprop`），$\mathbf{G}_t$ 服从反向递推

$$
\begin{aligned}
\mathbf{G}_t &= \frac{\partial L}{\partial \mathbf{O}_t}\mathbf{W}_\textrm{hq}^\top + \mathbf{G}_{t+1}\mathbf{W}_\textrm{hh}^\top, \\
\mathbf{G}_{T+1} &= \mathbf{0},
\end{aligned}
$$
:eqlabel:`eq_bptt_partial_L_ht_recur`

与 :numref:`fig_rnn_bptt` 中每个隐状态处两条入边红箭头相对应。把
:eqref:`eq_bptt_partial_L_ht_recur` 从 $\mathbf{G}_T$ 反向展开到 $\mathbf{G}_t$
得到

$$
\mathbf{G}_t = \sum_{j=t}^{T} \frac{\partial L}{\partial \mathbf{O}_j}\,
\mathbf{W}_\textrm{hq}^\top\big(\mathbf{W}_\textrm{hh}^\top\big)^{j-t}.
$$
:eqlabel:`eq_bptt_partial_L_ht`

于是，未来第 $j$ 步的损失通过 $\mathbf{W}_\textrm{hh}^\top$ 的
$k^\textrm{th}$ 次幂回传到 $k = j - t$ 步之前的状态（对一般的非线性转移
$\mathbf{H}_t = g(\mathbf{H}_{t-1}, \mathbf{X}_t, \mathbf{W}_\textrm{hh})$，这个矩阵
幂被替换为 $j - t$ 个中间状态雅可比矩阵的乘积
$\prod_{i=t+1}^j \partial \mathbf{H}_i / \partial \mathbf{H}_{i-1}$）。一旦在一次
反向扫描中算出 $\mathbf{G}_1, \ldots, \mathbf{G}_T$，参数梯度就只是把每步一个外积
求和：

$$
\begin{aligned}
\frac{\partial L}{\partial \mathbf{W}_\textrm{hh}} &= \sum_{t=1}^{T} \mathbf{H}_{t-1}^\top \mathbf{G}_t, \\
\frac{\partial L}{\partial \mathbf{W}_\textrm{xh}} &= \sum_{t=1}^{T} \mathbf{X}_t^\top \mathbf{G}_t.
\end{aligned}
$$
:eqlabel:`eq_bptt_param_grads`

正如我们在 :numref:`subsec_lin-alg-eigenvalues` 与
:numref:`sec_numerical_stability` 中所见，把矩阵升到 $k^\textrm{th}$ 次幂会把每个
特征向量按 $\lambda^k$ 缩放。记 $\rho$ 为 $\mathbf{W}_\textrm{hh}$ 的*谱半径*
（最大的 $|\lambda|$），则 $(\mathbf{W}_\textrm{hh}^\top)^k$ 的范数渐近按 $\rho^k$
缩放：当 $\rho < 1$ 时，远处步的贡献指数式消失；当 $\rho > 1$ 时，它们指数式爆炸。
重新引入 $\tanh$ 激活，会在乘以 $\mathbf{W}_\textrm{hh}^\top$ 之前，把每一步的反向
梯度逐元素乘上其局部导数 $1 - \mathbf{H}_t^2 \in (0, 1]$。由于 $1 - h^2 \leq 1$，
$\tanh$ 从不放大梯度；每当隐藏单元在 $\pm 1$ 附近饱和时都强烈地趋向消失，但若
$\mathbf{W}_\textrm{hh}$ 很大且激活值保持在零附近，仍可能爆炸。

让我们在实际训练好的语言模型里度量究竟发生了什么（来自
:numref:`sec_rnn-scratch`）。我们先加载 32 token 窗口的 `TimeMachine` 数据集。

```{.python .input #bptt-vanishing-and-exploding-gradients-1}
data = d2l.TimeMachine(batch_size=1024, num_steps=32)
```

接下来，我们以嵌入维度 $d = 512$、隐藏大小 $h = 128$ 和 dropout 实例化从零实现的循环语言模型 `RNNLMScratch`。

```{.python .input #bptt-vanishing-and-exploding-gradients-2}
%%tab pytorch, mxnet, jax
rnn = d2l.RNNScratch(num_inputs=512, num_hiddens=128)
model = d2l.RNNLMScratch(rnn, vocab_size=len(data.vocab), lr=4, dropout=0.5,
                         emb_dropout=0.1)
```

```{.python .input #bptt-vanishing-and-exploding-gradients-2}
%%tab tensorflow
with d2l.try_gpu():
    rnn = d2l.RNNScratch(num_inputs=512, num_hiddens=128)
    model = d2l.RNNLMScratch(rnn, vocab_size=len(data.vocab), lr=4,
                             dropout=0.5, emb_dropout=0.1)
```

我们以学习率 `lr=4`、全局梯度裁剪 `gradient_clip_val=1` 训练 `model` 10 个 epoch。

```{.python .input #bptt-vanishing-and-exploding-gradients-3}
trainer = d2l.Trainer(max_epochs=10, gradient_clip_val=1, num_gpus=1)
trainer.fit(model, data)
```

为了探测更长地平线上的梯度流动，我们沿验证集采样 256 个长度 $L = 64$（训练窗口的两倍）的随机片段 `seqs`，以及它们紧随其后的 token `targets`。

```{.python .input #bptt-vanishing-and-exploding-gradients-4}
L = 64
val = d2l.numpy(data.X[data.num_train:data.num_train + data.num_val, 0])
starts = np.random.default_rng().choice(len(val) - L, 256, replace=False)
seqs = np.stack([val[s:s + L] for s in starts])  # (256, L) token ids
targets = val[starts + L]                        # The token after each stretch
```

我们现在在 `seqs` 上运行 `model.rnn` 前向，收集全部 64 个逐步隐状态到 `H`、最后一步的 `logits`，以及权重矩阵 `W_hh` 与 `W_hq`。

```{.python .input #bptt-vanishing-and-exploding-gradients-5}
%%tab mxnet
states, _ = model.rnn(model.embedding(
    d2l.tensor(seqs, dtype=d2l.int32, ctx=d2l.try_gpu())))
logits = model.output_layer(states[-1:])[:, 0]  # The last step only
H, logits = d2l.numpy(d2l.stack(states, 0)), d2l.numpy(logits)
W_hh, W_hq = d2l.numpy(model.rnn.W_hh.data()), d2l.numpy(model.W_hq.data())
```

```{.python .input #bptt-vanishing-and-exploding-gradients-5}
%%tab pytorch
with torch.inference_mode():
    states, _ = model.rnn(model.embedding(
        d2l.tensor(seqs, device=d2l.try_gpu())))
    logits = model.output_layer(states[-1:])[:, 0]  # The last step only
H, logits = d2l.numpy(d2l.stack(states, 0)), d2l.numpy(logits)
W_hh, W_hq = d2l.numpy(model.rnn.W_hh), d2l.numpy(model.W_hq)
```

```{.python .input #bptt-vanishing-and-exploding-gradients-5}
%%tab tensorflow
states, _ = model.rnn(model.embedding(tf.constant(seqs)))
logits = model.output_layer(states[-1:])[:, 0]  # The last step only
H, logits = d2l.numpy(tf.stack(states, 0)), d2l.numpy(logits)
W_hh, W_hq = d2l.numpy(model.rnn.W_hh), d2l.numpy(model.W_hq)
```

```{.python .input #bptt-vanishing-and-exploding-gradients-5}
%%tab jax
states, _ = model.rnn(model.embedding(jnp.array(seqs)))
logits = model.output_layer(states[-1:])[:, 0]  # The last step only
H, logits = d2l.numpy(jnp.stack(states, 0)), d2l.numpy(logits)
W_hh, W_hq = d2l.numpy(model.rnn.W_hh[...]), d2l.numpy(model.W_hq[...])
```

从最后一步的损失梯度 $\partial L_L / \partial \mathbf{O}_L = \textrm{softmax}(\mathbf{O}_L) - \mathbf{Y}_L$ 出发，我们通过 $\mathbf{G}_{t-1} = (\mathbf{G}_t \odot (1 - \mathbf{H}_t^2))\mathbf{W}_\textrm{hh}^\top$ 沿时间回退，并把相对梯度范数 $\|\mathbf{G}_{L-k}\| / \|\mathbf{G}_L\|$ 的几何平均作为滞后 $k$ 的函数作图。

```{.python .input #bptt-vanishing-and-exploding-gradients-6}
P = np.exp(logits - logits.max(1, keepdims=True))
P /= P.sum(1, keepdims=True)
P[np.arange(len(targets)), targets] -= 1  # dL/dO: softmax minus one-hot
G = (P @ W_hq.T).astype(np.float64)       # dL/dH at the last step
norms = []
for t in range(L - 1, -1, -1):            # Backward through time
    norms.append(np.linalg.norm(G, axis=1))
    G = (G * (1 - H[t] ** 2)) @ W_hh.T    # Through the tanh, then W_hh
rel = np.exp(np.log(np.array(norms) / norms[0]).mean(1))
print(f'spectral radius of W_hh: {np.abs(np.linalg.eigvals(W_hh)).max():.2f}; '
      f'mean tanh derivative: {(1 - H ** 2).mean():.2f}')
print('relative gradient norm at lags 1, 2, 4, 8, 16, 32:',
      [float(f'{rel[k]:.2g}') for k in (1, 2, 4, 8, 16, 32)])
d2l.plot(np.arange(L), rel, 'lag $k$', 'relative gradient norm',
         yscale='log', figsize=(4.5, 3))
```

尽管训练好的 $\mathbf{W}_\textrm{hh}$ 谱半径接近 $1.8$（在纯线性递推中会爆炸），实际梯度却迅速消失：在约八步内降到初始范数的 1% 以下，跨 32 个 token 缩到几十亿分之一。每次回退大约保留梯度范数的一半略多（滞后 8 处的打印值给出 $0.008^{1/8} \approx 0.55$），接近把谱半径乘以平均 $\tanh$ 导数的粗略估计 $1.8 \times 0.27 \approx 0.5$。这一衰减与我们在 :numref:`sec_rnn-scratch` 中的发现一致：按位置的验证损失在两三个上下文 token 之后就走平；但它并不能证明梯度消失就是成因。在滞后 2 和 4 处，梯度仍保留约三分之一和十分之一的大小——这种衰减 SGD 通常能学得动——而 :numref:`sec_rnn-scratch` 的 Kneser--Ney 计数在完全不用梯度的情况下也在同一上下文长度处饱和。这一衰减能够排除的，是从远得多的 token 那里学习，无论数据中有什么。

### 梯度爆炸与消失的补救
:label:`subsec_bptt-gradient-pathologies`

梯度爆炸与消失需要根本不同的补救。由于爆炸的梯度可能在一次过大的更新中毁掉参数，
全局梯度裁剪（:numref:`sec_rnn`）提供了一个简单的防护——然而把整个梯度和
:eqref:`eq_bptt_partial_L_ht` 乘以一个标量，从不改变远处与近期滞后的*相对*权重。
因此克服梯度消失需要改变递推本身，使状态雅可比沿记忆方向保持在单位值附近：要么通
过*门控*循环单元（LSTM、GRU 等）创建由学到的门控制的加法记忆通路，要么通过*结构化
线性递推*与状态空间模型去掉状态非线性并把特征值约束在单位圆附近。这两个家族都在
:numref:`chap_modern_rnn` 中展开。

## 截断的时间反向传播

在整个 $T$ 个 token 的语料上评估 :eqref:`eq_bptt_partial_L_ht_recur`，需要在内存中
保留全部 $T$ 个前向隐状态、并为一次参数更新遍历全部 $T$ 步。*截断的时间反向传播*
把长流切成长度 $T_0$ 的定长片段，并在每个片段边界处停止反向传播，从而限制每次更新
的内存与计算（:numref:`fig_truncated_bptt`）。

![在 token 序列上的完整与截断时间反向传播。两者运行相同的前向传播（灰）。完整反向传播把梯度（红）沿整条序列送回。截断把序列切成四个 token 的片段，并在每个边界处断开状态：其值跨越到下一片段，但没有梯度反向跨过。](../img/mdl-rnn-truncated-bptt.svg)
:label:`fig_truncated_bptt`

无论每个窗口是把 $\mathbf{H}_0 = \mathbf{0}$ 重置（如 :numref:`sec_rnn-scratch`），
还是把上一片段的最终状态向前携带同时将其从计算图中*断开*（如
:numref:`fig_truncated_bptt`），梯度都从不跨越片段边界，从而强加至多 $T_0$ 步的硬
性学习地平线 :cite:`Jaeger.2002`。不过在朴素 RNN 中，梯度消失已在约八步之后掐断反
向信号——远在我们的 32 token 窗口之内——所以仅加长窗口并不能延长模型的有效记忆。

## 小结

时间反向传播把普通反向传播施于展开的 RNN，通过
:eqref:`eq_bptt_partial_L_ht_recur` 反向传播损失的敏感度，并跨时间步累加参数梯度
（:eqref:`eq_bptt_param_grads`）。由于回退 $k$ 步的梯度要乘以 $k$ 个状态雅可比，
在线性 RNN 中归结为 $(\mathbf{W}_\textrm{hh}^\top)^k \sim \rho^k$，因此 $\rho > 1$
时梯度爆炸、$\rho < 1$ 时梯度消失。加入 $\tanh$ 使每一步再乘上
$1 - \mathbf{H}_t^2 \in (0, 1]$，使我们的训练 RNN 即便 $\rho \approx 1.8$，梯度也
在约八步内降到 1% 以下。梯度裁剪抑制爆炸尖峰，截断 BPTT 限制每次更新的内存与计
算，而要在长地平线上保住梯度则需要架构创新（:numref:`chap_modern_rnn`）。

## 习题

1. **手工反向传播。** `RNNScratch`（:numref:`sec_rnn-scratch`）的一步计算
   $$\mathbf{H}_t = \tanh(\mathbf{X}_t \mathbf{W}_{\textrm{xh}} + \mathbf{H}_{t-1} \mathbf{W}_{\textrm{hh}} + \mathbf{b}_\textrm{h}).$$
   设 $\mathbf{G}_t = \partial L / \partial \mathbf{H}_t$ 为从后续步与第 $t$ 步输出到达的梯度。
    1. 推导本步对 $\partial L / \partial \mathbf{W}_{\textrm{xh}}$、$\partial L / \partial \mathbf{W}_{\textrm{hh}}$、$\partial L / \partial \mathbf{b}_\textrm{h}}$ 与 $\partial L / \partial \mathbf{H}_{t-1}$ 的贡献，表示为 $\mathbf{G}_t$、$\mathbf{X}_t$、$\mathbf{H}_t$、$\mathbf{H}_{t-1}$、$\mathbf{W}_{\textrm{hh}}$ 的函数。
    1. 把第 $t-1$ 步的输出贡献加到对 $\partial L / \partial \mathbf{H}_{t-1}$ 的贡献上，即得 $\mathbf{G}_{t-1}$ 的递推。证明当去掉 $\tanh$ 与偏置时它退化为 :eqref:`eq_bptt_partial_L_ht_recur`，并指出 $\tanh$ 在每一步额外引入的因子。还要说明参数梯度如何在一个窗口的 $T$ 步上累积，并与 :eqref:`eq_bptt_param_grads` 比较。

    *改编自 CMU 11-785，
    [Homework 3 Part 1](https://deeplearning.cs.cmu.edu/F22/document/homework/HW3/HW3P1_F22.pdf)。*
   :exlabel:`ex_bptt-backward-pass-hand`

1. **幂迭代与对齐。** 设 $\mathbf{M} \in \mathbb{R}^{h \times h}$ 对称，特征值为 $\lambda_i$、特征向量为 $\mathbf{v}_i$（$i = 1, \ldots, h$），按 $|\lambda_i| \geq |\lambda_{i+1}|$ 排序。
    1. 证明 $\mathbf{M}^k$ 的特征值为 $\lambda_i^k$，特征向量不变。
    1. 证明对元素独立标准正态的随机向量 $\mathbf{x} \in \mathbb{R}^h$，随着 $k$ 增大 $\mathbf{M}^k \mathbf{x}$ 会与 $\mathbf{v}_1$ 对齐。给出这所需的特征值条件，以及对齐在何种意义上成立。
    1. 这对 RNN 的梯度 :eqref:`eq_bptt_partial_L_ht` 意味着什么——除了其范数变化之外？

1. [code] **代码中的反向传播。** ● 像 :numref:`sec_rnn-scratch` 那样在 `d2l.TimeMachine` 上训练 `d2l.RNNLMScratch`。利用单步梯度与习题 :exref:`ex_bptt-backward-pass-hand` 的递推，仅用张量运算实现其 `RNNScratch` 单元在整个窗口上的反向传播，起点取损失对 logit 的梯度（:numref:`subsec_softmax_and_derivatives`）。在一个训练小批量上运行，把你的 `W_xh`、`W_hh`、`b_h` 梯度与自动微分算出的梯度比较。

    *改编自 CMU 11-785，
    [Homework 3 Part 1](https://deeplearning.cs.cmu.edu/F22/document/homework/HW3/HW3P1_F22.pdf)。*

1. [code] **非线性雅可比。** ● 随机抽取一个对称的 $100 \times 100$ 矩阵，把它缩放到谱半径 $\rho \in \{0.9, 1.0, 1.1\}$，并在对数轴上把其 $k^\textrm{th}$ 次幂的范数 $\|\mathbf{J}^k\|$ 对 $k$ 作图：正如特征值所预测的，三条直线。然后离开对称线性情形。
    1. 把对称矩阵换成一般的非对称 $\mathbf{W}_\textrm{hh}$，各自缩放到上述半径，作 $\|\mathbf{J}^k\|$ 对 $k$ 的图。报告 $\rho = 0.9$ 时 $\|\mathbf{J}^k\|$ 的最大值及其出现的滞后。解释为什么比值 $\|\mathbf{J}^k\| / \rho^k$ 可以超过 1，以及为什么它随 $k$ 增大仍保持有界（随机矩阵以概率 1 可对角化）。
    1. 回到对称 $\mathbf{W}_\textrm{hh}$ 并运行 $\tanh$ RNN
       $$\mathbf{H}_t = \tanh(\mathbf{H}_{t-1}\mathbf{W}_\textrm{hh} + \mathbf{X}_t), \qquad \mathbf{H}_0 = \mathbf{0},$$
       处理单条序列（$\mathbf{H}_t \in \mathbb{R}^{1 \times h}$），输入 $\mathbf{X}_t$ 的元素独立取自 $\mathcal{N}(0, s^2)$。对 $s = 0.1$ 与 $s = 1$，沿轨迹作雅可比乘积 $\partial \mathbf{H}_j / \partial \mathbf{H}_{j-1}$ 的范数图。非线性与输入尺度如何改变范数的增长？为什么？
    1. 解释为什么 $\mathbf{W}_\textrm{hh}$ 的最大奇异值小于 1 就足以让乘积收缩，而最大奇异值大于 1 只是乘积增长的**必要**条件 :cite:`bengio1994learning,Pascanu.Mikolov.Bengio.2013`。把你的论证与 $\rho = 0.9$ 和 $\rho = 1.1$ 的 $\tanh$ 曲线联系起来。

1. [code] **窗口长度与记忆地平线。** ● 在 :numref:`subsec_bptt_analysis` 的模型中，最后一个损失的梯度在约八步内就降到其大小的 1% 以下，远在 32 token 的训练窗口之内。
    1. 在运行任何东西之前：若用 `num_steps=128` 重新训练，你认为这个地平线会移动吗？由 :eqref:`eq_bptt_partial_L_ht` 中的状态雅可比乘积论证。
    1. 用 `num_steps` 设为 128 重新训练，在 256 个验证 token 的片段上度量梯度对滞后，并与你的预测比较。
    1. 对重新训练的模型重复 :numref:`sec_rnn-scratch` 的按位置损失测量。损失现在是否在第三个上下文 token 之后继续改进？

[Discussions](https://d2l.discourse.group/t/334)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §8.5]{.kicker}

Backpropagation Through Time<br>**展开的计算图 · 雅可比乘积 · 矩阵幂与谱半径 · 梯度消失对比爆炸 · 截断 BPTT**
:::
:::

::: {.slide title="两个经验之谜，同一个数学根源"}
[动机与标量直觉]{.kicker}

::: {.cols .vc}
::: {.col}
$$\frac{\partial h_t}{\partial h_{t-k}} = w_{\textrm{h}}^k$$

- **跨时间的复合相乘：** 在一维线性递推 $h_t = w_{\textrm{h}} h_{t-1} + x_t$ 中，滞后 $k$ 上的敏感度按 $w_{\textrm{h}}^k$ 几何式缩放。
- **40 步的刀刃边缘：** 在 $w_{\textrm{h}} = 0.9$ 时，回退 40 步的梯度缩到 $0.9^{40} \approx 0.015$（**消失**）；在 $w_{\textrm{h}} = 1.1$ 时，它膨胀到 $1.1^{40} \approx 45.3$（**爆炸**）。
- **时间反向传播（BPTT）：** 把递推沿 $T$ 步展开并施加反向模式自动微分，即可在矩阵形式上解释这两个现象。
:::

::: {.col .fig}
@fig:ch08-rnn-scalar-bptt-powers
:::
:::
:::

::: {.slide title="把递推展开成共享权重的计算图"}
[计算图结构]{.kicker}

::: {.cols .vc}
::: {.col}
$$\frac{\partial L}{\partial w_{\textrm{h}}} = \frac{1}{T}\sum_{t=1}^T \frac{\partial l(y_t, o_t)}{\partial o_t}\,\frac{\partial o_t}{\partial h_t}\,\frac{\partial h_t}{\partial w_{\textrm{h}}}$$

- **跨深度的权重绑定：** 沿 $T$ 步展开得到一个深度为 $T$ 的网络，其中 $w_{\textrm{h}}$ 在每一步 $t \in \{1, \ldots, T\}$ 被共享。
- **权重共享下的全导数：** 由多变量链式法则，$w_{\textrm{h}}$ 累积其在全部 $T$ 步上各局部梯度路径的**和**。
- **递归敏感度：** 改变 $w_{\textrm{h}}$ 既在第 $t$ 步直接影响 $h_t = g(h_{t-1}, x_t, w_{\textrm{h}})$，也通过 $h_{t-1}$ 间接影响。
:::

::: {.col .fig}
@fig:ch08-rnn-shared-weight-accumulation
:::
:::
:::

::: {.slide title="跨时间的链式法则：前向敏感度递推"}
[Jacobian 乘积展开]{.kicker}

::: {.cols .vc}
::: {.col}
$$\frac{\partial h_t}{\partial w_{\textrm{h}}} = \frac{\partial g_t}{\partial w_{\textrm{h}}} + \sum_{i=1}^{t-1}\left(\prod_{j=i+1}^t \frac{\partial g_j}{\partial h_{j-1}}\right)\frac{\partial g_i}{\partial w_{\textrm{h}}}$$

- **一阶敏感度递推：** 施加链式法则得到 $\frac{\partial h_t}{\partial w_{\textrm{h}}} = u_t + c_t \frac{\partial h_{t-1}}{\partial w_{\textrm{h}}}$，其中即时效应 $u_t = \partial g_t / \partial w_{\textrm{h}}$、步雅可比 $c_t = \partial g_t / \partial h_{t-1}$。
- **为什么反向模式 BPTT 更优：** 对每一对 $(i, t)$ 单独计算 $\prod_{j=i+1}^t c_j$ 需要 $O(T^2)$ 次雅可比乘积；反向模式自动微分在一次 $O(T)$ 扫描中反向分解该求和。
:::

::: {.col .fig}
@fig:ch08-rnn-forward-vs-reverse-bptt
:::
:::
:::

::: {.slide title="展开的线性 RNN 中的前向与反向流"}
[矩阵 BPTT 设置]{.kicker}

为了看清反向扫描的确切矩阵结构，考虑一个小批量线性 RNN（$\phi = \textrm{id}$、零偏置），输入 $\mathbf{X}_t \in \mathbb{R}^{b \times d}$、状态 $\mathbf{H}_t \in \mathbb{R}^{b \times h}$、输出 $\mathbf{O}_t \in \mathbb{R}^{b \times q}$：

::: {.cols .vc}
::: {.col}
- **前向方程（灰箭头）：**
  $$\mathbf{H}_t = \mathbf{X}_t\mathbf{W}_{\textrm{xh}} + \mathbf{H}_{t-1}\mathbf{W}_{\textrm{hh}}$$
  $$\mathbf{O}_t = \mathbf{H}_t\mathbf{W}_{\textrm{hq}}$$
- **每个隐状态有两个出边子节点：** 在展开图中，每个状态 $\mathbf{H}_t$（$t < T$）流入两个下游节点：其即时输出 $\mathbf{O}_t$（经 $\mathbf{W}_{\textrm{hq}}$）与下一个状态 $\mathbf{H}_{t+1}$（经 $\mathbf{W}_{\textrm{hh}}$）。
- **反向流（红箭头）：** 由反向模式微分，伴随量 $\mathbf{G}_t = \partial L / \partial \mathbf{H}_t$ 是节点 $\mathbf{H}_t$ 处两条入边红箭头之和。
:::

::: {.col .fig}
![](../img/mdl-rnn-bptt.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="隐状态梯度的反向递推"}
[反向模式动态规划]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{G}_t = \frac{\partial L}{\partial \mathbf{O}_t}\mathbf{W}_{\textrm{hq}}^\top + \mathbf{G}_{t+1}\mathbf{W}_{\textrm{hh}}^\top$$

- **$\mathbf{H}_t$ 处的两条入边路径：** 由于 $\mathbf{H}_t$ 同时流入 $\mathbf{O}_t$ 与 $\mathbf{H}_{t+1}$，其伴随量 $\mathbf{G}_t = \partial L / \partial \mathbf{H}_t \in \mathbb{R}^{b \times h}$ 是局部输出敏感度与回传的未来伴随量之和（$\mathbf{G}_{T+1} = \mathbf{0}$）。
- **单次 $O(T)$ 反向扫描：** 从 $t = T$ 到 $1$ 的每一步只需一次 $(b \times h) \times (h \times h)$ 的 $\mathbf{W}_{\textrm{hh}}^\top$ GEMM。
:::

::: {.col .fig}
@fig:ch08-rnn-adjoint-node-recursion
:::
:::
:::

::: {.slide title="展开 G_t：跨时间滞后的矩阵幂"}
[显式矩阵幂展开]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{G}_t = \sum_{j=t}^T \frac{\partial L}{\partial \mathbf{O}_j}\,\mathbf{W}_{\textrm{hq}}^\top \big(\mathbf{W}_{\textrm{hh}}^\top\big)^{j-t}$$

$$\frac{\partial L}{\partial \mathbf{W}_{\textrm{hh}}} = \sum_{t=1}^T \mathbf{H}_{t-1}^\top \mathbf{G}_t, \quad \frac{\partial L}{\partial \mathbf{W}_{\textrm{xh}}} = \sum_{t=1}^T \mathbf{X}_t^\top \mathbf{G}_t$$

- **滞后 $k$ 的算子：** 第 $j$ 步的损失信号要经过 $k^\textrm{th}$ 次矩阵幂 $(\mathbf{W}_{\textrm{hh}}^\top)^k$（$k = j - t$）才能到达 $\mathbf{H}_t$。
- **外积累加：** 一旦算出 $\mathbf{G}_{1:T}$，权重梯度就是每步一个外积的和。
:::

::: {.col .fig}
@fig:ch08-rnn-lag-matrix-powers
:::
:::
:::

::: {.slide title="谱半径支配矩阵幂的增长"}
[特征值与奇异值分析]{.kicker}

::: {.cols .vc}
::: {.col}
- **渐近指数缩放（$\|(\mathbf{W}_{\textrm{hh}}^\top)^k\| \sim \rho^k$）：** 记 $\rho = \max_i |\lambda_i(\mathbf{W}_{\textrm{hh}})|$ 为**谱半径**，把 $\mathbf{W}_{\textrm{hh}}^\top$ 升到 $k^\textrm{th}$ 次幂会把每个特征向量按 $\lambda_i^k$ 缩放：
  - **消失（$\rho < 1$）：** $\|(\mathbf{W}_{\textrm{hh}}^\top)^k\| \to 0$ 指数式。
  - **爆炸（$\rho > 1$）：** 主导特征空间按 $\rho^k \to \infty$ 增长。
  - **临界边界（$\rho = 1$）：** 只有 $|\lambda_i| = 1$ 才能在长地平线上保持范数。
- **瞬态非正规增长：** 若 $\mathbf{W}_{\textrm{hh}}$ 非对称且 $\sigma_{\max}(\mathbf{W}_{\textrm{hh}}) > 1 > \rho$，范数可能在小滞后处先隆起，然后才按 $\rho^k$ 衰减。
:::

::: {.col .fig}
@fig:ch08-rnn-spectral-radius-regimes
:::
:::
:::

::: {.slide title="tanh 非线性与线性 BPTT 的差别"}
[非线性的状态雅可比]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{G}_{t-1} = \frac{\partial L}{\partial \mathbf{O}_{t-1}}\mathbf{W}_{\textrm{hq}}^\top + \Big(\mathbf{G}_t \odot \big(1 - \mathbf{H}_t^2\big)\Big)\mathbf{W}_{\textrm{hh}}^\top$$

- **严格的局部收缩：** 由于 $H_{t,i} \in (-1, 1)$，$\tanh'(z) = 1 - \mathbf{H}_t^2$ 的每个元素都在 $(0, 1]$ 内，从不放大梯度。
- **饱和加速消失：** 只要某个隐藏单元在 $\pm 1$ 附近饱和，$1 - H_{t,i}^2 \approx 0$ 就会掐断反向梯度流。
- **有效步乘子：** 即便 $\rho(\mathbf{W}_{\textrm{hh}}) > 1$，净每步因子 $\overline{(1 - H^2)} \cdot \rho(\mathbf{W}_{\textrm{hh}})$ 也可能远低于 $1$。
:::

::: {.col .fig}
@fig:ch08-rnn-tanh-contraction
:::
:::
:::

::: {.slide title="搭建梯度地平线实验（L = 64）"}
[对训练好的 RNN 做经验探测]{.kicker}

为了度量梯度在 §{sec_rnn} 训练好的语言模型（$d = 512, h = 128$、dropout $0.5$、在 $\theta = 1$ 处裁剪）中实际能走多远，我们让训练好的网络在 256 个长度为 $L = 64$ token 的验证片段上前向运行：

@-bptt-vanishing-and-exploding-gradients-4

@-bptt-vanishing-and-exploding-gradients-5

- **隔离滞后 $k$ 的敏感度：** 我们取最后位置 $t = L$ 的交叉熵损失，并通过 $\mathbf{G}_{t-1} = (\mathbf{G}_t \odot (1 - \mathbf{H}_t^2))\mathbf{W}_{\textrm{hh}}^\top$ 把 $\mathbf{G}_t$ 反向传播 64 步，途中不加上中间输出的损失。
:::

::: {.slide title="训练好的 RNN 内测得的梯度衰减"}
[经验探测结果]{.kicker}

::: {.cols .vc}
::: {.col}
把几何平均相对梯度范数 $\|\mathbf{G}_{L-k}\| / \|\mathbf{G}_L\|$ 对滞后 $k \in \{0, \ldots, 63\}$ 作图，解释了 §{sec_rnn} 中观察到的短地平线：

- **权重很大，消失很快：** 尽管 $\rho(\mathbf{W}_{\textrm{hh}}) \approx 1.80$，$\tanh$ 饱和把平均导数降到 $\overline{1 - H^2} \approx 0.27$。
- **每步 $\approx 0.55\times$：** 梯度每步缩减近半（$1.80 \times 0.27 \approx 0.49$），**到滞后 $k = 8$ 时已低于 $1\%$**，到滞后 32 时约 $10^{-9}$。
- **有效记忆很短：** 滞后 2–4 保留信号的 $10\text{--}35\%$（Kneser–Ney 也在此处饱和）；滞后 8 之后，几乎没有梯度到达 $\mathbf{W}_{\textrm{hh}}$。
:::

::: {.col .fig}
@!bptt-vanishing-and-exploding-gradients-6
:::
:::
:::

::: {.slide title="为什么梯度裁剪只治爆炸、不治消失"}
[两种梯度病理的不对称性]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{G}_t = \sum_{j=t}^T \frac{\partial L}{\partial \mathbf{O}_j}\mathbf{W}_{\textrm{hq}}^\top \prod_{i=t+1}^j \mathbf{J}_i$$

- **裁剪治的是什么（爆炸尖峰）：** 当某条未饱和的轨迹使 $\|\mathbf{g}\| \gg \theta$ 时，按 $\theta/\|\mathbf{g}\|$ 缩放把步长限制在 $\eta\theta$，使参数不会发散。
- **裁剪治不了什么（消失的比值）：** 把整个梯度和 $\mathbf{g}$ 乘以同一个标量，会同等缩放滞后 0 与滞后 20 的项——短程与长程信号之间 $1 : 10^{-6}$ 的比值原封不动。
:::

::: {.col .fig}
@fig:ch08-rnn-clipping-lag-ratios
:::
:::
:::

::: {.slide title="架构层面的补救：门控与线性递推"}
[状态空间模型章节预览]{.kicker}

要克服梯度消失，需要重新设计循环状态转移 $g$，使逐步雅可比 $\mathbf{J}_t = \partial \mathbf{H}_t / \partial \mathbf{H}_{t-1}$ 沿记忆方向的特征值接近 $1$：

| 架构家族 | 核心状态转移机制 | 为什么状态雅可比保持接近单位阵（$\mathbf{J}_t \approx \mathbf{I}$） |
|---|---|---|
| **朴素 $\tanh$ RNN（§{sec_rnn}）** | $\mathbf{H}_t = \tanh(\mathbf{X}_t\mathbf{W}_{\textrm{xh}} + \mathbf{H}_{t-1}\mathbf{W}_{\textrm{hh}} + \mathbf{b}_{\textrm{h}})$ | $\mathbf{J}_t = \textrm{diag}(1 - \mathbf{H}_t^2)\mathbf{W}_{\textrm{hh}}^\top$ 在单元饱和时每步收缩约 $0.5\times$ |
| **门控 RNN（LSTM、GRU——门控循环网络一节）** | 加性单元状态 $\mathbf{C}_t = \mathbf{F}_t \odot \mathbf{C}_{t-1} + \mathbf{I}_t \odot \tilde{\mathbf{C}}_t$，配学到的 sigmoid 门 $\mathbf{F}_t \in (0, 1)^h$ | 当遗忘门 $\mathbf{F}_t \approx \mathbf{1}$ 时，$\partial \mathbf{C}_t / \partial \mathbf{C}_{t-1} = \textrm{diag}(\mathbf{F}_t) \approx \mathbf{I}$，形成不衰减的梯度高速路 |
| **结构化状态空间模型（SSM/线性 RNN——线性递推与状态空间模型各节）** | 线性状态递推 $\mathbf{h}_t = \mathbf{A}\mathbf{h}_{t-1} + \mathbf{B}\mathbf{x}_t$，配非线性读出层 | 完全去掉循环 $\tanh$ 饱和，并把 $\mathbf{A}$ 的特征值约束在单位圆盘附近（$|\lambda_i| \le 1$） |
:::

::: {.slide title="全序列 BPTT 的内存与计算代价"}
[长流上的系统瓶颈]{.kicker}

::: {.cols .vc}
::: {.col}
- **激活内存随 $T$ 线性增长（$O(Tbh)$）：** 在第 $t$ 步做反向传播既要 $\mathbf{H}_t$（用于 $1 - \mathbf{H}_t^2$）也要 $\mathbf{H}_{t-1}$（用于 $\mathbf{H}_{t-1}^\top \mathbf{G}_t$）。反向模式自动微分必须把全部 $T$ 个状态留在显存中，直到反向扫描结束。
- **更新延迟按 $O(T)$ 缩放：** 对《时间机器》全文（$T = 65{,}741$ token）做完整 BPTT，**一次权重更新**就要跑 $65{,}741$ 个前向步与 $65{,}741$ 个反向步。
:::

::: {.col .fig .big}
@fig:ch08-rnn-full-bptt-memory-wall
:::
:::
:::

::: {.slide title="截断 BPTT：在片段之间断开状态"}
[为每次更新限定内存与计算]{.kicker}

**截断的时间反向传播（TBPTT）** 把长序列切成长度为 $T_0$ 的固定片段（例如 $T_0 = 32$ 个 token），并在每个片段边界处停止反向传播：

::: {.cols .vc}
::: {.col}
- **前向状态继续传递，反向梯度就此停止：** 在连续片段上流式处理时，最终状态 $\mathbf{H}_{T_0}$ 在**断开**与自动微分图的连接（停止其梯度）之后，作为下一片段的初始状态传入。
- **$O(T_0 bh)$ 内存与更频繁的更新：** 自动微分在每次更新后立即释放该片段的计算图，使内存限于 $T_0$ 个状态。
:::

::: {.col .fig .big}
![](../img/mdl-rnn-truncated-bptt.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="截断地平线的统计权衡"}
[截断牺牲了什么]{.kicker}

把反向传播截断到长度 $T_0$ 的窗口，是以长程梯度信用分配换取有界内存与可并行的小批量打乱：

- **$T_0$ 步的硬性信用分配地平线：** 在长度 $T_0 = 32$ 的片段内，位置 $j \in \{1, \ldots, 32\}$ 的损失在该片段内回传 $j - 1$ 步（至多 $31$ 步，平均 $15.5$ 步），**从不把梯度送过断开的边界**进入前一片段。
- **零状态窗口对比断开式流式：** 在 §{sec_rnn} 中，`d2l.TimeMachine` 采样从 $\mathbf{H}_0 = \mathbf{0}$ 开始的打乱 32 token 窗口，使小批量对 SGD 而言是 i.i.d. 的；有状态流式处理把 $\mathbf{H}_{T_0}$ 跨片段携带以提供推断上下文，但仍会在 $T_0$ 处阻断梯度。
- **哪个地平线先起作用？** 在我们的朴素 $\tanh$ RNN 中，梯度到滞后 $k = 8 \ll T_0 = 32$ 时已低于 $1\%$——所以真正起作用的瓶颈是单元的雅可比衰减，而不是 32 token 的窗口。
:::

::: {.slide title="概念检验：BPTT 雅可比、裁剪与 detach"}
[检验你的理解]{.kicker}

检验你对矩阵幂、计算图断开与梯度地平线的理解：

1. **跨 32 token 窗口的敏感度：** 在线性 RNN 的 $T_0 = 32$ 个 token 窗口上，最终损失（$t = 32$）与初始状态 $\mathbf{H}_1$ 之间隔着多少个步雅可比？若 $\rho(\mathbf{W}_{\textrm{hh}}) = 0.9$ 与 $\rho(\mathbf{W}_{\textrm{hh}}) = 1.1$，该敏感度各按什么因子缩放？
2. **缺少 detach 的 bug：** 设在 GPU 上跨 1,000 个连续的 32 token 片段训练 RNN，把 `state` 从片段 $s$ 带入片段 $s+1$，但忘记在每个片段结束时 `detach` 该 `state`（停止其梯度）。在片段 $s = 1, 2, 3, \ldots$ 上，GPU 内存与反向运行时间会怎样？
3. **在朴素 RNN 上加宽窗口：** 若把 §{sec_rnn} 的朴素 $\tanh$ RNN 用 `num_steps = 128` 而非 `num_steps = 32` 重新训练，它的验证损失按位置曲线会在第 3 个 token 之后继续改进吗？为什么？

:::

::: {.slide title="概念检验：BPTT 雅可比、裁剪与 detach（答案）"}
[检验你的理解]{.kicker}

::: {.d2l-note}
**答案：**

1. **$31$ 个雅可比：** 在 $\rho = 0.9$ 时，$0.9^{31} \approx 0.038$（损失 $96\%$）；在 $\rho = 1.1$ 时，$1.1^{31} \approx 19.2$。在 $1.0$ 附近把 $\rho$ 移动 $\pm 10\%$，会使 32 步梯度范数变化 **$500\times$**。
2. **计算图无界增长（OOM）：** 不 detach 时，片段 $s$ 与之前所有片段 $1, \ldots, s-1$ 的计算图保持连接。每一步的反向运行时间与 GPU 内存都按 $O(s \cdot T_0)$ 线性增长，直到反向传播耗尽内存。
3. **不会：** 因为实测的每步约 $0.55$ 衰减使梯度在 8 步内低于 $1\%$，与窗口长度无关，把 $T_0$ 从 $32 \to 128$ 不增添任何可用的长程梯度信号。
:::
:::

::: {.slide title="小结：时间反向传播（BPTT）"}
[本节要点]{.kicker}

| 概念/机制 | 数学表达 | 缩放/渐近性 | 实践后果 |
|---|---|---|---|
| **线性反向递推** | $\mathbf{G}_t = \nabla_{\mathbf{O}_t} L\,\mathbf{W}_{\textrm{hq}}^\top + \mathbf{G}_{t+1}\mathbf{W}_{\textrm{hh}}^\top$ | $O(T)$ 反向扫描（每步 $1$ 次 GEMM） | 展开图上的精确反向模式自动微分 |
| **展开的滞后 $k$ 表达式** | $\mathbf{G}_t = \sum_{j=t}^T \nabla_{\mathbf{O}_j} L\,\mathbf{W}_{\textrm{hq}}^\top (\mathbf{W}_{\textrm{hh}}^\top)^{j-t}$ | $\|(\mathbf{W}_{\textrm{hh}}^\top)^k\| \sim \rho(\mathbf{W}_{\textrm{hh}})^k$ | $\rho < 1 \implies$ 消失；$\rho > 1 \implies$ 爆炸 |
| **非线性 $\tanh$ BPTT** | $\mathbf{G}_{t-1} = \nabla_{\mathbf{O}_{t-1}} L\,\mathbf{W}_{\textrm{hq}}^\top + (\mathbf{G}_t \odot (1 - \mathbf{H}_t^2))\mathbf{W}_{\textrm{hh}}^\top$ | 实测每步衰减 $\approx 0.55$（粗略估计 $\overline{(1 - H^2)}\,\rho \approx 0.49$） | 即便 $\rho \approx 1.8$，梯度范数在约 $8$ 步内低于 $1\%$ |
| **共享参数梯度** | $\nabla_{\mathbf{W}_{\textrm{hh}}} L = \sum_{t=1}^T \mathbf{H}_{t-1}^\top \mathbf{G}_t$，$\nabla_{\mathbf{W}_{\textrm{xh}}} L = \sum_{t=1}^T \mathbf{X}_t^\top \mathbf{G}_t$ | $T$ 个外积之和；需存储 $\mathbf{H}_{1:T}$ | 梯度消失时被小滞后项（$j - t \le 3$）主导 |
| **全局梯度裁剪** | $\mathbf{g} \leftarrow \min(1, \theta / \|\mathbf{g}\|)\mathbf{g}$ | 对整个和 $\mathbf{g}$ 的统一标量因子 | 治爆炸更新尖峰；无法改变近/远滞后之比 |
| **截断 BPTT（`detach`）** | 在长度 $T_0$ 的片段边界处停止梯度 | 每次更新的内存限制在 $O(T_0 bh)$ | 信用分配地平线封顶为 $k < T_0$；长流场景必备 |
:::

