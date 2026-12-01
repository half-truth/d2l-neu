# 注意力电路
:label:`sec_what-attention-computes`

如 :numref:`sec_queries-keys-values` 所述，注意力热力图是关于层计算什么的*假设*，而非证明。热力图显示头看向哪里，而这只是其计算的一半；头实际写入输出的内容取决于它的值与输出投影。一个对某 token 注意力锐利的头，可能复制该 token 的身份、提取单个子空间特征，或贡献一个可忽略的向量。

要理解训练好的注意力头计算什么，我们在 `TinyCharLM`（:numref:`sec_positional-information`）上采用 :citet:`Elhage.Nanda.Olsson.ea.2021` 的机制电路表述。每个头可分解为残差流上两个秩-$d_h$ 的双线性/线性算子：决定关注哪些位置的 *QK 电路*，以及决定被关注向量如何改变输出 logit 的 *OV 电路*。借助这一分解，我们说明为什么单层模型能表达二元组与跳三元组（含单 token 复制），却无法做上下文模式补全（$[\mathrm{A}][\mathrm{B}] \ldots [\mathrm{A}] \to [\mathrm{B}]$），而双层模型能把*前驱 token 头*与*匹配--复制头*组合成*归纳头* :cite:`Olsson.Elhage.Nanda.ea.2022`。最后，我们通过权重检视与因果头消融检验这一电路假设。

```{.python .input #what-attention-computes}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #what-attention-computes}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #what-attention-computes-attention-circuits-1}
%%tab pytorch
import copy
```

## 电路与残差流

### QK 与 OV 电路

在 `TinyCharLM`（:numref:`subsec_tinycharlm`）中，token 嵌入
$\mathbf{e}_{x_i} \in \mathbb{R}^d$（$d = 128$）经过 $N$ 个残差块，每个块含 $H = 4$ 个宽度 $d_h = d/H = 32$ 的因果注意力头，无 MLP、归一化或偏置项，最后接一个绑定的反嵌入投影 $\mathbf{E} \in \mathbb{R}^{|\mathcal{V}| \times d}$。

把 token 向量写成列向量 $\mathbf{h}_j \in \mathbb{R}^d$，每个头经 $\mathbf{W}_v \in \mathbb{R}^{d_h \times d}$ 投影 $\mathbf{h}_j$ 并形成加权和 $\sum_{j \le i} \alpha_{ij} \mathbf{W}_v \mathbf{h}_j$。把块的输出矩阵划分为 $H$ 个列切片 $\mathbf{W}_o \in \mathbb{R}^{d \times d_h}$（每头一个），即可把拼接--投影步骤表达为各头独立贡献之和：

$$
\mathbf{W}_o \sum_{j \leq i} \alpha_{ij}\, \mathbf{W}_v \mathbf{h}_j = \sum_{j \leq i} \alpha_{ij}\, \mathbf{W}_o \mathbf{W}_v\, \mathbf{h}_j.
$$

类似地，查询位置 $i$ 与键位置 $j$ 之间的 pre-softmax 分数为 $(\mathbf{W}_q \mathbf{h}_i)^\top (\mathbf{W}_k \mathbf{h}_j) / \sqrt{d_h}$，其中 $\mathbf{W}_q, \mathbf{W}_k \in \mathbb{R}^{d_h \times d}$。因此每个头完全由两个秩至多 $d_h$ 的 $d \times d$ 矩阵刻画 :cite:`Elhage.Nanda.Olsson.ea.2021`：

$$
s_{ij} = \frac{\mathbf{h}_i^\top \mathbf{W}_{\mathrm{QK}}\, \mathbf{h}_j}{\sqrt{d_h}}, \qquad \mathbf{W}_{\mathrm{QK}} = \mathbf{W}_q^\top \mathbf{W}_k, \qquad \mathbf{W}_{\mathrm{OV}} = \mathbf{W}_o \mathbf{W}_v.
$$
:eqlabel:`eq_qkov`

* **QK 电路** $\mathbf{W}_{\mathrm{QK}}$（RoPE 下为 $\mathbf{W}_q^\top \mathbf{R}_{j-i} \mathbf{W}_k$，见 :numref:`subsec_pos-rope`）支配头*关注哪里*。
* **OV 电路** $\mathbf{W}_{\mathrm{OV}}$ 支配头在被关注位置被关注时*写入*目标位置的什么向量。

研究乘积 $\mathbf{W}_{\mathrm{QK}}$ 与 $\mathbf{W}_{\mathrm{OV}}$ 而非各自因子，消除了规范自由度（$\mathbf{W}_o \mathbf{G}^{-1}$ 与 $\mathbf{G}\mathbf{W}_v$ 对任何可逆 $\mathbf{G} \in \mathbb{R}^{d_h \times d_h}$ 给出完全相同的 $\mathbf{W}_{\mathrm{OV}}$），并使秩-$d_h$ 子空间瓶颈显式化。

### 跨层的残差表示

设 $\mathbf{h}_i^{(0)} = \mathbf{e}_{x_i}$，块 $\ell \in \{1, \ldots, N\}$ 以加法更新位置 $i$ 的表示：

$$
\mathbf{h}_i^{(\ell)} = \mathbf{h}_i^{(\ell-1)} + \sum_{m=1}^{H} \sum_{j \leq i} \alpha_{ij}^{\ell m}\, \mathbf{W}_{\mathrm{OV}}^{\ell m}\, \mathbf{h}_j^{(\ell-1)},
$$
:eqlabel:`eq_stream-update`

绑定的输出头产生 logit $\mathbf{z}_i = \mathbf{E}\, \mathbf{h}_i^{(N)}$。序列 $\mathbf{h}_i^{(0)}, \ldots, \mathbf{h}_i^{(N)}$ 是位置 $i$ 的*残差流*（:numref:`fig_residual-stream`）：一条每个头都以加法方式读写的共享通信信道。

![残差流。每个位置携带一个从嵌入到输出 logit 的向量。QK 电路决定注意力权重 $\alpha_{3j}$，OV 电路决定每个被关注向量对目标流的贡献。](../img/mdl-attention-residual-stream.svg)
:label:`fig_residual-stream`

### 二元组、跳三元组与单层的极限

Expanding :eqref:`eq_stream-update` by depth reveals what functions $N$
attention layers can express:

* **Zero blocks ($N = 0$):** $\mathbf{z}_i = \mathbf{E}\,\mathbf{e}_{x_i}$,
  modeling only constrained token-bigram logits via the symmetric, positive
  semidefinite Gram matrix $\mathbf{E}\mathbf{E}^\top$ (Exercise :exref:`ex_what-attention-computes-tied-bigrams`).
* **One block ($N = 1$):**

  $$
  \mathbf{z}_i = \mathbf{E}\,\mathbf{e}_{x_i} + \sum_{m=1}^{H} \sum_{j \leq i} \alpha_{ij}^{m}\; \mathbf{E}\,\mathbf{W}_{\mathrm{OV}}^{m}\,\mathbf{e}_{x_j}.
  $$
  :eqlabel:`eq_one-layer-paths`

  Each head term implements a *skip-trigram* rule of the form $x_j \ldots
  x_i \to x_{\textrm{next}}$ (e.g., attending from *"in"* to an earlier
  *"keep"* and boosting *"mind"*, or *copying* by boosting $x_j$ itself).
* **Two blocks ($N = 2$) and the induction head:** Suppose a context contains
  $[\mathrm{A}][\mathrm{B}] \ldots [\mathrm{A}]$ and the model must predict
  $[\mathrm{B}]$ by in-context lookup. A one-block model cannot do this by
  content matching: to copy $[\mathrm{B}]$ from position $j$, a head must
  attend to position $j$, but in :eqref:`eq_one-layer-paths` the key at
  position $j$ depends only on $\mathbf{e}_{x_j} = \mathbf{e}_{[\mathrm{B}]}$
  and knows nothing about its predecessor $x_{j-1} = [\mathrm{A}]$.

  Two blocks solve this via *K-composition* (:numref:`fig_induction-circuit`,
  Exercise :exref:`ex_what-attention-computes-paths`): in block 1, a
  *previous-token head* attends to offset $-1$ and writes $x_{j-1} =
  [\mathrm{A}]$ into the residual stream $\mathbf{h}_j^{(1)}$ at position $j$;
  in block 2, an *induction head* matches its query $[\mathrm{A}]$ against
  that key feature in $\mathbf{h}_j^{(1)}$ and uses its OV circuit to copy
  $x_j = [\mathrm{B}]$ into the prediction logits.

![The induction circuit spans two layers. In layer 1 a previous-token head writes each token's predecessor into its stream, so the key at B's position can announce "follows A". In layer 2 the induction head's QK circuit matches the current A against that announcement, and its OV circuit copies B into the prediction.](../img/mdl-attention-induction-circuit.svg)
:label:`fig_induction-circuit`

## Copying and Induction

### 重复序列任务

为检验梯度下降是否发现这一双层电路，我们在*重复随机 token* 的合成序列上训练：每条序列从大小 $64$ 的词表中均匀抽取长度 $L \in [L_{\min}, L_{\max}]$ 的随机模式，并平铺到长度 $64$。由于每个模式都是新抽取的，第一份拷贝（$t < L$）不可预测（机会交叉熵 $\log 64 \approx 4.16$ nats）。$t = L$ 处的 token 也是如此：它的上下文中还没有任何东西重复，模型也不知道 $L$。因此我们把 $t \le L$ 的目标计为第一份拷贝。之后的拷贝（$t > L$）可由上下文经上下文查找预测。

```{.python .input #what-attention-computes-repetition-as-a-task-1}
%%tab pytorch
def repeated_batch(batch_size, num_steps, vocab, Lmin, Lmax, device=None):
    """Random patterns of length Lmin..Lmax, tiled to num_steps tokens."""
    L = torch.randint(Lmin, Lmax + 1, (batch_size,), device=device)
    s = torch.randint(0, vocab, (batch_size, num_steps), device=device)
    pos = torch.arange(num_steps, device=device)
    return torch.gather(s, 1, pos[None, :] % L[:, None]), L

x, L = repeated_batch(batch_size=2, num_steps=16, vocab=10, Lmin=5, Lmax=8)
print(f'pattern lengths: {L.tolist()}')
print(x)
```

```{.python .input #what-attention-computes-repetition-as-a-task-1}
%%tab jax
def repeated_batch(key, batch_size, num_steps, vocab, Lmin, Lmax):
    """Random patterns of length Lmin..Lmax, tiled to num_steps tokens."""
    key_L, key_s = jax.random.split(key)
    L = jax.random.randint(key_L, (batch_size,), Lmin, Lmax + 1)
    s = jax.random.randint(key_s, (batch_size, num_steps), 0, vocab)
    pos = jnp.arange(num_steps)
    return jnp.take_along_axis(s, pos[None, :] % L[:, None], axis=1), L

x, L = repeated_batch(d2l.get_key(), batch_size=2, num_steps=16,
                      vocab=10, Lmin=5, Lmax=8)
print(f'pattern lengths: {L.tolist()}')
print(x)
```

`eval_copy` 度量第一份拷贝（$t \le L$）上的交叉熵、之后拷贝（$t > L$）上的交叉熵，以及之后拷贝的 top-1 精度：

```{.python .input #what-attention-computes-repetition-as-a-task-2}
%%tab pytorch
@torch.inference_mode()
def eval_copy(model, x, L):
    """First-copy loss, later-copy loss, and later-copy accuracy."""
    logits, Y = model(x[:, :-1]), x[:, 1:]
    ce = F.cross_entropy(logits.transpose(1, 2), Y, reduction='none')
    later = torch.arange(1, Y.shape[1] + 1, device=Y.device) > L[:, None]
    acc = (logits.argmax(-1) == Y)[later].float().mean()
    return torch.stack((ce[~later].mean(), ce[later].mean(), acc)).tolist()

class RepeatedTokens(d2l.DataModule):
    """An endless stream of fresh repeated-token minibatches."""
    def __init__(self, Lmin, Lmax, batch_size=128, num_steps=64, vocab=64):
        super().__init__()
        self.save_hyperparameters()

    def train_dataloader(self):
        while True:
            x, _ = repeated_batch(self.batch_size, self.num_steps,
                                  self.vocab, self.Lmin, self.Lmax)
            yield x[:, :-1], x[:, 1:]

def train_repeat(model, num_steps, Lmin, Lmax, eval_every=50):
    """Train with Adam; return (first, later) copy losses per round."""
    data, device = RepeatedTokens(Lmin, Lmax), d2l.try_gpu()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    history = []
    for _ in range(num_steps // eval_every):
        d2l.train_steps(model, data, optimizer, eval_every)
        x, L = repeated_batch(256, 64, 64, Lmin, Lmax, device)
        history.append(eval_copy(model, x, L)[:2])
    return history

def drop_step(hist, eval_every=50):
    """First step at which the later-copy loss is below 1 nat, or None."""
    return next((eval_every * (k + 1) for k, (_, rep) in enumerate(hist)
                 if rep < 1), None)
```

```{.python .input #what-attention-computes-repetition-as-a-task-2}
%%tab jax
def eval_copy(model, x, L):
    """First-copy loss, later-copy loss, and later-copy accuracy."""
    logits, Y = model(x[:, :-1]), x[:, 1:]
    ce = optax.softmax_cross_entropy_with_integer_labels(logits, Y)
    later = jnp.arange(1, Y.shape[1] + 1)[None, :] > L[:, None]
    acc = ((logits.argmax(-1) == Y) * later).sum() / later.sum()
    first = (ce * ~later).sum() / (~later).sum()
    rep = (ce * later).sum() / later.sum()
    return [float(v) for v in jax.device_get((first, rep, acc))]

class RepeatedTokens(d2l.DataModule):
    """An endless stream of fresh repeated-token minibatches."""
    def __init__(self, Lmin, Lmax, batch_size=128, num_steps=64, vocab=64):
        super().__init__()
        self.save_hyperparameters()

    def train_dataloader(self):
        while True:
            x, _ = repeated_batch(d2l.get_key(), self.batch_size,
                                  self.num_steps, self.vocab, self.Lmin,
                                  self.Lmax)
            yield x[:, :-1], x[:, 1:]

def train_repeat(model, num_steps, Lmin, Lmax, eval_every=50):
    """Train with Adam; return (first, later) copy losses per round."""
    data = RepeatedTokens(Lmin, Lmax)
    optimizer = nnx.Optimizer(model, optax.adam(1e-3), wrt=nnx.Param)
    history = []
    for _ in range(num_steps // eval_every):
        d2l.train_steps(model, data, optimizer, eval_every)
        x, L = repeated_batch(d2l.get_key(), 256, 64, 64, Lmin, Lmax)
        history.append(eval_copy(model, x, L)[:2])
    return history

def drop_step(hist, eval_every=50):
    """First step at which the later-copy loss is below 1 nat, or None."""
    return next((eval_every * (k + 1) for k, (_, rep) in enumerate(hist)
                 if rep < 1), None)
```

### A Fixed-Offset Solution
:label:`subsec_fixed-offset-shortcut`

在测试变周期之前，先设模式周期固定为 $L = 32$。*单块*模型（`num_blks=1, bias=True`）轻松达到 $100\%$ 的第二份拷贝精度：

```{.python .input #what-attention-computes-the-positional-shortcut-1}
%%tab pytorch
model_shortcut = d2l.TinyCharLM(vocab_size=64, num_blks=1, pos='rope',
                                bias=True)
train_repeat(model_shortcut, 800, Lmin=32, Lmax=32)
first, rep, acc = eval_copy(model_shortcut, *repeated_batch(
    256, 64, 64, 32, 32, d2l.try_gpu()))
print(f'first copy {first:.2f} nats, second copy {rep:.2f} nats, '
      f'second-copy accuracy {acc:.2f}')
```

```{.python .input #what-attention-computes-the-positional-shortcut-1}
%%tab jax
model_shortcut = d2l.TinyCharLM(vocab_size=64, num_blks=1, pos='rope',
                                bias=True, rngs=nnx.Rngs(d2l.get_key()))
train_repeat(model_shortcut, 800, Lmin=32, Lmax=32)
first, rep, acc = eval_copy(model_shortcut, *repeated_batch(
    d2l.get_key(), 256, 64, 64, 32, 32))
print(f'first copy {first:.2f} nats, second copy {rep:.2f} nats, '
      f'second-copy accuracy {acc:.2f}')
```

当电路分析论证基于内容的归纳需要两层时，单层怎么能复制后继？当 $L = 32$ 为常数时，位置 $i + 1$ 的目标 token 恒等于固定偏移 $j = i - 31$ 处的 token。单个带常偏置的 RoPE 头可纯按相对偏移 $-31$ 关注，而完全不匹配内容（习题 :exref:`ex_what-attention-computes-shortcut-bias`）。在周期 $L = 24$ 的模式上评估 `model_shortcut`（目标位于偏移 $-23$）立刻暴露这一捷径：注意力锁死在偏移 $-31$ 处，精度跌回机会水平（$1/64 \approx 0.02$）：

```{.python .input #what-attention-computes-the-positional-shortcut-2}
%%tab pytorch
x, L = repeated_batch(256, 64, 64, 24, 24, d2l.try_gpu())
first, rep, acc = eval_copy(model_shortcut, x, L)
with torch.inference_mode():
    m = model_shortcut.attention_weights(x[:, :-1])[0]
print(f'patterns of length 24: second-copy accuracy {acc:.2f}')
for offset in (31, 23):
    mass = m.diagonal(-offset, dim1=2, dim2=3).mean((0, 2))
    print(f'mass at offset {offset}, per head: '
          + ' '.join(f'{v:.2f}' for v in mass.tolist()))
```

```{.python .input #what-attention-computes-the-positional-shortcut-2}
%%tab jax
x, L = repeated_batch(d2l.get_key(), 256, 64, 64, 24, 24)
first, rep, acc = eval_copy(model_shortcut, x, L)
m = model_shortcut.attention_weights(x[:, :-1])[0]
print(f'patterns of length 24: second-copy accuracy {acc:.2f}')
for offset in (31, 23):
    mass = jnp.diagonal(m, -offset, axis1=2, axis2=3).mean((0, 2))
    print(f'mass at offset {offset}, per head: '
          + ' '.join(f'{v:.2f}' for v in mass.tolist()))
```

### 双层归纳电路
:label:`subsec_two-block-induction`

把模式周期从 $L \in \{16, \ldots, 32\}$ 均匀采样，可消除任何固定偏移捷径。我们训练三个独立的双层模型与一个单块对照（均 `bias=False`）共 $5{,}000$ 步：

```{.python .input #what-attention-computes-two-blocks-learn-to-look-things-up-1}
%%tab pytorch
runs = []  # (blocks, model, history): three two-block runs, one control
for num_blks in (2, 2, 2, 1):
    model = d2l.TinyCharLM(vocab_size=64, num_blks=num_blks, pos='rope')
    runs.append((num_blks, model, train_repeat(model, 5000, 16, 32)))
models_two = [model for _, model, _ in runs[:3]]
_, model_two, hist_two = runs[0]   # Run 1: maps and curves shown for it
_, model_one, hist_one = runs[3]
x, L = repeated_batch(256, 64, 64, 16, 32, d2l.try_gpu())
print('blocks  first copy  later copies  accuracy  below 1 nat at step')
for num_blks, model, hist in runs:
    first, rep, acc = eval_copy(model, x, L)
    print(f'{num_blks:6d}{first:12.2f}{rep:14.2f}{acc:10.2f}'
          f'{drop_step(hist) or "never":>21}')
```

```{.python .input #what-attention-computes-two-blocks-learn-to-look-things-up-1}
%%tab jax
runs = []  # (blocks, model, history): three two-block runs, one control
for num_blks in (2, 2, 2, 1):
    model = d2l.TinyCharLM(vocab_size=64, num_blks=num_blks, pos='rope',
                           rngs=nnx.Rngs(d2l.get_key()))
    runs.append((num_blks, model, train_repeat(model, 5000, 16, 32)))
models_two = [model for _, model, _ in runs[:3]]
_, model_two, hist_two = runs[0]   # Run 1: maps and curves shown for it
_, model_one, hist_one = runs[3]
x, L = repeated_batch(d2l.get_key(), 256, 64, 64, 16, 32)
print('blocks  first copy  later copies  accuracy  below 1 nat at step')
for num_blks, model, hist in runs:
    first, rep, acc = eval_copy(model, x, L)
    print(f'{num_blks:6d}{first:12.2f}{rep:14.2f}{acc:10.2f}'
          f'{drop_step(hist) or "never":>21}')
```

三个双层运行都达到超过 $90\%$ 的之后拷贝精度（损失为
roughly $0.2$--$0.4$ nats), whereas the one-block model stalls above $3$ nats
($\sim 10\%$ accuracy, only boosting the unigram set of tokens present in the
context). The first-copy loss ends slightly *above* the chance value $\log 64$
每一次运行都是如此。全部四个模型都已学会偏爱上下文中已经出现过的 token，而在第一个周期这种偏爱是错的：当某个 token 碰巧在那里重复时，双层模型预测它的更早后继。此外，训练曲线呈现一个陡然的相变
after an initial plateau:

```{.python .input #what-attention-computes-two-blocks-learn-to-look-things-up-2}
%%tab pytorch, jax
steps = list(range(50, 5001, 50))
d2l.plot(steps, [[h[1] for h in hist_two], [h[1] for h in hist_one],
                 [h[0] for h in hist_two], [math.log(64)] * len(steps)],
         'step', 'loss (nats)',
         legend=['later copies, 2 blocks', 'later copies, 1 block',
                 'first copy, 2 blocks', 'log 64'], figsize=(5, 3))
```

## Evidence for the Circuit

To verify whether `model_two` actually implements the two-step induction
circuit of :numref:`fig_induction-circuit`, we inspect (1) its attention maps,
(2) its OV copy matrices, and (3) head ablations.

### Attention Patterns of the Learned Heads

On a test sequence of period $L = 24$, our circuit predicts that at least one
block-1 head should attend one position back ($j = i - 1$), and block-2 heads
should attend to the induction target $j = i + 1 - L = i - 23$ once $i \ge
24$:

```{.python .input #what-attention-computes-the-heads-caught-in-the-act-1}
%%tab pytorch
x, L = repeated_batch(1, 64, 64, 24, 24, d2l.try_gpu())
with torch.inference_mode():
    maps = torch.stack(model_two.attention_weights(x[:, :-1]))
d2l.show_heatmaps(maps[:, 0], xlabel='key position',
                  ylabel='query position',
                  titles=[f'head {h}' for h in range(4)],
                  figsize=(9, 4.5), cmap='Blues')
```

```{.python .input #what-attention-computes-the-heads-caught-in-the-act-1}
%%tab jax
x, L = repeated_batch(d2l.get_key(), 1, 64, 64, 24, 24)
maps = jnp.stack(model_two.attention_weights(x[:, :-1]))
d2l.show_heatmaps(maps[:, 0], xlabel='key position',
                  ylabel='query position',
                  titles=[f'head {h}' for h in range(4)],
                  figsize=(9, 4.5), cmap='Blues')
```

为跨变周期 $L \in \{16, \ldots, 32\}$ 与全部三次运行量化这两个角色，`head_scores` 计算每个头在上一 token（$j = i - 1$）与归纳目标（$i \ge L$ 时 $j = i + 1 - L$）上的平均注意力权重：

```{.python .input #what-attention-computes-the-heads-caught-in-the-act-2}
%%tab pytorch
@torch.inference_mode()
def head_scores(model, x, L):
    """Mean attention on the previous token and on the induction target:
    shape (blocks, 2, heads)."""
    maps = torch.stack(model.attention_weights(x[:, :-1]))
    i = torch.arange(maps.shape[-1], device=x.device)
    tgt = i + 1 - L[:, None]               # Induction target of query i
    is_tgt = i == tgt[..., None]           # (batch, query, key)
    valid = tgt >= 1                       # Query token occurred before
    prev = maps.diagonal(-1, dim1=3, dim2=4).mean((1, 3))
    ind = (maps * is_tgt[:, None]).sum(-1)  # (blocks, batch, heads, query)
    ind = (ind * valid[:, None]).sum((1, 3)) / valid.sum()
    return torch.stack((prev, ind), 1)

x, L = repeated_batch(256, 64, 64, 16, 32, d2l.try_gpu())
all_scores = [head_scores(model, x, L) for model in models_two]
scores = all_scores[0]  # Run 1, whose maps are shown above
for r, run_scores in enumerate(all_scores):
    for b, rows in enumerate(run_scores.tolist()):
        for name, row in zip(('previous', 'induction'), rows):
            print(f'run {r + 1}, block {b + 1}, {name:<9}: '
                  + ' '.join(f'{v:.2f}' for v in row))
```

```{.python .input #what-attention-computes-the-heads-caught-in-the-act-2}
%%tab jax
def head_scores(model, x, L):
    """Mean attention on the previous token and on the induction target:
    shape (blocks, 2, heads)."""
    maps = jnp.stack(model.attention_weights(x[:, :-1]))
    i = jnp.arange(maps.shape[-1])
    tgt = i + 1 - L[:, None]               # Induction target of query i
    is_tgt = i == tgt[..., None]           # (batch, query, key)
    valid = tgt >= 1                       # Query token occurred before
    prev = jnp.diagonal(maps, -1, axis1=3, axis2=4).mean((1, 3))
    ind = (maps * is_tgt[:, None]).sum(-1)  # (blocks, batch, heads, query)
    ind = (ind * valid[:, None]).sum((1, 3)) / valid.sum()
    return jnp.stack((prev, ind), 1)

x, L = repeated_batch(d2l.get_key(), 256, 64, 64, 16, 32)
all_scores = [head_scores(model, x, L) for model in models_two]
scores = all_scores[0]  # Run 1, whose maps are shown above
for r, run_scores in enumerate(all_scores):
    for b, rows in enumerate(run_scores.tolist()):
        for name, row in zip(('previous', 'induction'), rows):
            print(f'run {r + 1}, block {b + 1}, {name:<9}: '
                  + ' '.join(f'{v:.2f}' for v in row))
```

每一次运行中，都有一到三个块 1 的头特化成前驱 token 头，而块 2 的头把注意力集中在归纳目标 $j = i + 1 - L$ 上。

### 复制矩阵

只有当块 2 的 OV 电路提升 token $x_j$ 的 logit 时，关注位置 $j$ 才能预测 $x_j$。记

$$
C_{ab} = \mathbf{e}_b^\top \mathbf{W}_{\mathrm{OV}}\, \bar{\mathbf{h}}_a
$$
:eqlabel:`eq_copy-matrix`

为当某块的合计 OV 电路读取持有 token $a$ 的位置（或原始嵌入 $\mathbf{e}_a$）的平均残差流向量 $\bar{\mathbf{h}}_a$ 时，赋予 token $b$ 的 logit 提升。一个复制型 OV 电路的行最大值落在对角线上（$b = a$），在几乎全部 $64$ 行上都如此（机会水平为 $1/64 \approx 0.02$）：

```{.python .input #what-attention-computes-copy-matrix-definitions}
%%tab pytorch
def circuits(model, blk):
    """W_QK and W_OV of every head of block blk, each (heads, D, D)."""
    # nn.Linear stores its weight as (output, input), the orientation of the
    # column-vector equations, so no transpose is needed
    W_qkv = model.blks[blk]['qkv'].weight           # (3D, D): W_q; W_k; W_v
    W_o = model.blks[blk]['proj'].weight            # (D, D): heads in columns
    H, D = model.num_heads, W_o.shape[0]
    W_q, W_k, W_v = W_qkv.reshape(3, H, D // H, D)  # Each (H, d_h, D)
    W_QK = W_q.mT @ W_k
    W_OV = W_o.reshape(D, H, D // H).transpose(0, 1) @ W_v
    return W_QK, W_OV

@torch.inference_mode()
def copy_matrix(model, blk, X=None):
    """C[a, b] = e_b^T W_OV h_a: W_OV summed over the heads of blk, h_a the
    mean stream vector entering blk at the positions of token a in X, or the
    embedding e_a if X is None."""
    E = h = model.token_emb.weight
    if X is not None:
        S = model.stream(X, blk)[0]            # The stream entering blk
        h = torch.zeros_like(E).index_add_(0, X.flatten(), S.flatten(0, 1))
        h = h / torch.bincount(X.flatten(), minlength=len(E))[:, None]
    W_OV = circuits(model, blk)[1].sum(0)
    return h @ W_OV.T @ E.T

def diagonal_share(C):
    """Fraction of the rows of C whose largest entry is on the diagonal."""
    rows = torch.arange(len(C), device=C.device)
    return float((C.argmax(-1) == rows).float().mean())
```

```{.python .input #what-attention-computes-copy-matrix-definitions}
%%tab jax
def circuits(model, blk):
    """W_QK and W_OV of every head of block blk, each (heads, D, D)."""
    # nnx.Linear stores its kernel as (input, output), the transpose of the
    # column-vector equations, so both kernels are transposed first
    W_qkv = model.blks[blk]['qkv'].kernel[...].T    # (3D, D): W_q; W_k; W_v
    W_o = model.blks[blk]['proj'].kernel[...].T     # (D, D): heads in columns
    H, D = model.num_heads, W_o.shape[0]
    W_q, W_k, W_v = W_qkv.reshape(3, H, D // H, D)  # Each (H, d_h, D)
    W_QK = W_q.mT @ W_k
    W_OV = W_o.reshape(D, H, D // H).swapaxes(0, 1) @ W_v
    return W_QK, W_OV

def copy_matrix(model, blk, X=None):
    """C[a, b] = e_b^T W_OV h_a: W_OV summed over the heads of blk, h_a the
    mean stream vector entering blk at the positions of token a in X, or the
    embedding e_a if X is None."""
    E = h = model.token_emb.embedding[...]
    if X is not None:
        S = model.stream(X, blk)[0]            # The stream entering blk
        h = jnp.zeros_like(E).at[X.flatten()].add(S.reshape(-1, E.shape[1]))
        h = h / jnp.bincount(X.flatten(), length=len(E))[:, None]
    W_OV = circuits(model, blk)[1].sum(0)
    return h @ W_OV.T @ E.T

def diagonal_share(C):
    """Fraction of the rows of C whose largest entry is on the diagonal."""
    return float((C.argmax(-1) == jnp.arange(len(C))).mean())
```

Evaluating `diagonal_share(copy_matrix(...))` across all three two-block training runs (both on the mean block-1 residual stream $\bar{\mathbf{h}}_a$ and on raw token embeddings $\mathbf{e}_a$) as well as on the one-block control model shows that the OV circuit forms a near-diagonal copying matrix:

```{.python .input #what-attention-computes-the-circuit-is-in-the-weights}
%%tab pytorch
x, L = repeated_batch(256, 64, 64, 16, 32, d2l.try_gpu())
print('rows whose largest entry is the diagonal (chance 1/64)')
print(f'{"":<32}   run 1   run 2   run 3')
for name, X in (('2 blocks, block 2, mean stream', x),
                ('2 blocks, block 2, embeddings', None)):
    shares = [diagonal_share(copy_matrix(m, 1, X)) for m in models_two]
    print(f'{name:<32}' + ''.join(f'{v:8.2f}' for v in shares))
print(f'{"1 block, mean stream":<32}'
      f'{diagonal_share(copy_matrix(model_one, 0, x)):8.2f}')
d2l.show_heatmaps(copy_matrix(model_two, 1, x)[None, None].cpu(),
                  xlabel='logit boosted', ylabel='token attended to',
                  figsize=(3.6, 3.6), cmap='Blues')
```

```{.python .input #what-attention-computes-the-circuit-is-in-the-weights}
%%tab jax
x, L = repeated_batch(d2l.get_key(), 256, 64, 64, 16, 32)
print('rows whose largest entry is the diagonal (chance 1/64)')
print(f'{"":<32}   run 1   run 2   run 3')
for name, X in (('2 blocks, block 2, mean stream', x),
                ('2 blocks, block 2, embeddings', None)):
    shares = [diagonal_share(copy_matrix(m, 1, X)) for m in models_two]
    print(f'{name:<32}' + ''.join(f'{v:8.2f}' for v in shares))
print(f'{"1 block, mean stream":<32}'
      f'{diagonal_share(copy_matrix(model_one, 0, x)):8.2f}')
d2l.show_heatmaps(copy_matrix(model_two, 1, x)[None, None],
                  xlabel='logit boosted', ylabel='token attended to',
                  figsize=(3.6, 3.6), cmap='Blues')
```

注意两个有教益的微妙之处：(1) 单块对照*也*学到了对角 OV 复制矩阵，说明没有 QK K-组合的 OV 复制无法检索上下文后继（见习题 :exref:`ex_what-attention-computes-k-composition`）；(2) 块 2 从块 1 的流 $\bar{\mathbf{h}}_a$ 复制比单从原始嵌入 $\mathbf{e}_a$ 更可靠，对角占比在不同运行间变化很大。

### 头消融
:label:`subsec_head-ablation`

为检验因果必要性，`ablate` 把块中选定头的输出投影切片 $\mathbf{W}_o^m$ 清零。我们比较移除块 1 的前驱 token 头（得分 $> 0.2$）、移除块 1 的其余头，以及从强到弱累积移除块 2 的归纳头：

```{.python .input #what-attention-computes-head-ablation-1}
%%tab pytorch
def ablate(model, blk, heads):
    """Copy of model with the given heads of block blk removed."""
    model = copy.deepcopy(model)
    W_o = model.blks[blk]['proj'].weight   # (D, D): heads side by side
    with torch.no_grad():
        W_o.view(W_o.shape[0], model.num_heads, -1)[:, heads] = 0
    return model
```

```{.python .input #what-attention-computes-head-ablation-1}
%%tab jax
def ablate(model, blk, heads):
    """Copy of model with the given heads of block blk removed."""
    model = nnx.clone(model)
    W_o = model.blks[blk]['proj'].kernel   # (D, D): heads stacked in rows
    W = W_o[...].reshape(model.num_heads, -1, W_o.shape[1])
    W_o[...] = W.at[jnp.array(heads, dtype=int)].set(0).reshape(W_o.shape)
    return model
```

对全部三个训练好的双层模型施加 `ablate`，量化移除块 1 的前驱 token 头对比块 2 的顶级归纳头时，之后拷贝的交叉熵与拷贝精度退化多少：

```{.python .input #what-attention-computes-head-ablation-2}
%%tab pytorch
x, L = repeated_batch(256, 64, 64, 16, 32, d2l.try_gpu())
H, table = model_two.num_heads, {}  # Variant: (loss, accuracy) per run
for r, (model, s) in enumerate(zip(models_two, all_scores)):
    prev = [h for h in range(H) if s[0, 0, h] > 0.2]  # Previous-token heads
    rest = [h for h in range(H) if h not in prev]
    order = s[1, 1].argsort(descending=True).tolist()  # Strongest first
    print(f'run {r + 1}: block 1 previous-token heads {prev}, others {rest}')
    variants = {'none': model,
                'block 1, previous-token heads': ablate(model, 0, prev),
                'block 1, all other heads': ablate(model, 0, rest)}
    for k in range(1, H + 1):
        variants[f'block 2, top {k} induction'] = ablate(model, 1, order[:k])
    for name, variant in variants.items():
        table.setdefault(name, []).append(eval_copy(variant, x, L)[1:])
table['one-block model'] = [eval_copy(model_one, x, L)[1:]]
print(f'{"heads removed":<31}later-copy loss / accuracy: run 1, 2, 3')
for name, cols in table.items():
    print(f'{name:<31}'
          + ''.join(f'{rep:7.2f} /{acc:5.2f}' for rep, acc in cols))
```

```{.python .input #what-attention-computes-head-ablation-2}
%%tab jax
x, L = repeated_batch(d2l.get_key(), 256, 64, 64, 16, 32)
H, table = model_two.num_heads, {}  # Variant: (loss, accuracy) per run
for r, (model, s) in enumerate(zip(models_two, all_scores)):
    prev = [h for h in range(H) if s[0, 0, h] > 0.2]  # Previous-token heads
    rest = [h for h in range(H) if h not in prev]
    order = jnp.argsort(-s[1, 1]).tolist()  # Strongest first
    print(f'run {r + 1}: block 1 previous-token heads {prev}, others {rest}')
    variants = {'none': model,
                'block 1, previous-token heads': ablate(model, 0, prev),
                'block 1, all other heads': ablate(model, 0, rest)}
    for k in range(1, H + 1):
        variants[f'block 2, top {k} induction'] = ablate(model, 1, order[:k])
    for name, variant in variants.items():
        table.setdefault(name, []).append(eval_copy(variant, x, L)[1:])
table['one-block model'] = [eval_copy(model_one, x, L)[1:]]
print(f'{"heads removed":<31}later-copy loss / accuracy: run 1, 2, 3')
for name, cols in table.items():
    print(f'{name:<31}'
          + ''.join(f'{rep:7.2f} /{acc:5.2f}' for rep, acc in cols))
```

消融块 1 的前驱 token 头把之后拷贝精度压到 $0.2$ 以下，即单块模型的水平，确认其必要性。有趣的是，消融块 1 的*其余*头也破坏了检索：`copy_matrix` 依赖块 1 的变换流（而无归一化的网络中零消融会移动流的范数；见习题 :exref:`ex_what-attention-computes-circuit-ablation` 中的均值消融），因此块 2 同样依赖这些头。在块 2 中，四个头冗余分担归纳负荷，需要消融多个头精度才跌回机会水平。

## 上下文学习

### 对未见模式的泛化
:label:`subsec_unseen-patterns`

由于存在 $64^{16} \approx 8 \times 10^{28}$ 种可能模式，每个测试序列都是新的，全部 token 对在训练分布上机会均等。归纳电路在上下文窗口中从单次曝光即时把每个 token 绑定到其后继——*上下文学习*的一个最小实例：

```{.python .input #what-attention-computes-completing-patterns-it-has-never-seen}
%%tab pytorch
x, L = repeated_batch(512, 64, 64, 24, 24, d2l.try_gpu())
with torch.inference_mode():
    acc = (model_two(x[:, :-1]).argmax(-1) == x[:, 1:]).float().mean(0)
d2l.plot([torch.arange(1, 64), [24, 24]], [acc.cpu(), [0, 1]],
         'target position', 'accuracy', fmts=('-', 'k:'))
```

```{.python .input #what-attention-computes-completing-patterns-it-has-never-seen}
%%tab jax
x, L = repeated_batch(d2l.get_key(), 512, 64, 64, 24, 24)
acc = (model_two(x[:, :-1]).argmax(-1) == x[:, 1:]).mean(0)
d2l.plot([jnp.arange(1, 64), [24, 24]], [acc, [0, 1]],
         'target position', 'accuracy', fmts=('-', 'k:'))
```

Accuracy jumps from $1/64$ on the first copy (and at the restart boundary
$t = 24$, where content matching has not yet seen a repeated token) to
about $0.8$ at position $25$ and above $0.9$ a few positions later.

重启之后剩余的误差由什么解释？当某个 token 在 $L$-token 模式内出现 $K > 1$ 次且后继不同时，只按当前 token 匹配就有歧义：在 $K$ 个出现处均匀选择的成功概率为 $1/K$。对 $L = 24$、$p = 1/64$，token 在模式中重复的概率为 $1 - (63/64)^{23} \approx 0.30$，均匀单 token 匹配预测的整体精度为

$$
\mathbb{E}\left[\frac{1}{K}\right] = \frac{1 - (1 - p)^L}{L p} \approx 0.84, \qquad p = \frac{1}{64},
$$

以及仅重复 token 上约 $0.47$。按 $K = 1$（唯一）与 $K > 1$（重复）拆分测试位置可见，三个运行在唯一 token 上达到 $0.97$ 或更高，在重复 token 上约 $0.7$--$0.9$，远高于 $0.47$ 的单 token 基线。一个我们在此不检验的合理解释是：模型还匹配更长的 $n$-gram 上下文并偏好某些 RoPE 偏移（习题 :exref:`ex_what-attention-computes-paths`）：

```{.python .input #what-attention-computes-generalization-to-unseen-patterns-1}
%%tab pytorch
period, num_steps = 24, 64
x, _ = repeated_batch(512, num_steps, 64, period, period, d2l.try_gpu())
pattern = x[:, :period]
K = (pattern[:, :, None] == pattern[:, None, :]).sum(-1)  # Count in pattern
K = K[:, torch.arange(period, num_steps - 1) % period]  # Current token
parts = (K == 1, K > 1, K > 0)           # Unique, repeated, all
rows = {'share of targets': [p.float().mean() for p in parts],
        'single-token match': [(1 / K[p]).mean() for p in parts]}
for r, model in enumerate(models_two):
    with torch.inference_mode():
        hit = (model(x[:, :-1]).argmax(-1) == x[:, 1:])[:, period:]
    rows[f'run {r + 1} accuracy'] = [hit[p].float().mean() for p in parts]
print(f'{"current token":<18}   unique repeated      all')
for name, row in rows.items():
    print(f'{name:<18}' + ''.join(f'{v:9.2f}' for v in row))
```

```{.python .input #what-attention-computes-generalization-to-unseen-patterns-1}
%%tab jax
period, num_steps = 24, 64
x, _ = repeated_batch(d2l.get_key(), 512, num_steps, 64, period, period)
pattern = x[:, :period]
K = (pattern[:, :, None] == pattern[:, None, :]).sum(-1)  # Count in pattern
K = K[:, jnp.arange(period, num_steps - 1) % period]  # Current token
parts = (K == 1, K > 1, K > 0)           # Unique, repeated, all
rows = {'share of targets': [p.mean() for p in parts],
        'single-token match': [(1 / K[p]).mean() for p in parts]}
for r, model in enumerate(models_two):
    hit = (model(x[:, :-1]).argmax(-1) == x[:, 1:])[:, period:]
    rows[f'run {r + 1} accuracy'] = [hit[p].mean() for p in parts]
print(f'{"current token":<18}   unique repeated      all')
for name, row in rows.items():
    print(f'{name:<18}' + ''.join(f'{v:9.2f}' for v in row))
```

### 更大模型中的归纳头
:label:`subsec_induction-larger-models`

:citet:`Olsson.Elhage.Nanda.ea.2022` 证明归纳头在语言模型跨规模的陡相变中形成，与通用上下文学习的涌现重合（习题 :exref:`ex_what-attention-computes-text`）。除了复制与模糊模式补全，注意力层还能在回归任务上实现上下文梯度步（习题 :exref:`ex_what-attention-computes-in-context-regression`，:cite:`Oswald.Niklasson.Randazzo.ea.2023`），尽管预训练语言模型是否以此方式做上下文学习仍有争议 :cite:`Shen.Mishra.Khashabi.2024`。

我们的分析依赖一个无归一化、无 MLP 的模型，而真实 transformer 块（:numref:`chap_transformers`）两者都有。各自改变方法而不改变思想。层归一化按自身范数重缩放流，因此从流到 logit 的映射只有在该尺度固定时才是线性的；电路分析把它冻结在观测值，其余照旧处理。MLP 增加不经过任何注意力模式的路径，某头的输出可能在被后来的头读取之前被 MLP 重写。最后，训练好的语言模型中的归纳头模糊匹配：它们为与早先所见*相似*而非相同的 token 补全 $[\mathrm{A}^*][\mathrm{B}^*] \ldots [\mathrm{A}] \to [\mathrm{B}]$。

## 注意力权重作为解释

我们的调查说明为什么仅凭注意力热力图不足以充当机制解释：

* **重要的头可以有不起眼的热力图：** 块 1 的非前驱 token 头在热力图上看似惰性，消融它们却破坏了块 2 的检索。
* **锐利的热力图可以有可忽略的效果：** 在预训练语言模型中，空闲的头常把大部分权重放在第一个 token（一个*注意力沉*）上，其 OV 向量范数近乎零 :cite:`Xiao.Tian.Chen.ea.2024,Gu.Pang.Du.ea.2025`。

:numref:`tab_induction-evidence` 汇总了用于验证归纳电路的证据层级。

:Evidence for the induction-head interpretation, by level.
:label:`tab_induction-evidence`

| check in this section | evidence level | supported conclusion | remaining limitation |
|:--|:--|:--|:--|
| later-copy loss | behavioral | two blocks solve the repeated-token task, one does not | identifies no component |
| period change | input intervention | the fixed-period model uses position, not content | changes the task as well as the input |
| head scores | activation | heads attend with the predicted offsets | omits the value transformation |
| copy matrix | weights and mean activations | block 2's OV circuits copy tokens | also present in a model that does not retrieve |
| head ablation | component intervention | later-copy prediction needs all of block 1, not only its previous-token heads, and block 2's induction heads | zeroing moves the stream off its training distribution |

## 小结

每个注意力头通过两个秩至多 $d_h$ 的矩阵作用于残差流：**QK 电路** $\mathbf{W}_q^\top \mathbf{W}_k$ 支配它关注哪里，**OV 电路** $\mathbf{W}_o \mathbf{W}_v$ 支配它写入目标位置的什么向量。单层注意力可表示二元组与跳三元组（含单 token 复制），而补全新颖的上下文模式 $[\mathrm{A}][\mathrm{B}] \ldots [\mathrm{A}] \to [\mathrm{B}]$ 至少需要两层，使**前驱 token 头**与匹配--复制的**归纳头**能经残差流组合。在变周期重复随机模式上训练的双层模型经历一个陡相变达到超过 $90\%$ 的上下文精度，而固定周期使单块模型得以利用脆弱的定位捷径。因此，确定一个头实际计算什么，需要把注意力模式探测、OV 权重检视与因果头消融结合起来。

## Exercises

1. **绑定的二元组。** 零块时，token $a$ 之后 token $b$ 的 logit 为 $\mathbf{e}_b^\top \mathbf{e}_a$，因此仅嵌入的几何就固定了模型偏好哪个后继。当 $\mathbf{e}_b^\top \mathbf{e}_a$ 是该行的最大 logit 时，称 $b$ 为 $a$ 的*最优先继*（假设无并列）。
    1. 证明：若所有嵌入范数相同，每个 token 的最优先继都是它自身。
    1. 去掉等范数假设。证明 $b \neq a$ 是 $a$ 的最优先继仅当 $\|\mathbf{e}_b\| > \|\mathbf{e}_a\|$，并得出结论：最优先继不能构成 $k \ge 2$ 的环 $a_1 \to a_2 \to \cdots \to a_k \to a_1$。
    1. 设语料中字符 `t` 的最频繁后继是 `h`，`h` 的是 `e`，`e` 的是空格，空格的是 `t`。证明无论训练多久，零块模型都无法把全部四个都复现为最优先继。
    1. 在单块模型中，每个头在第一个位置只关注该位置。把那里的 logit 写成 $\mathbf{E}\mathbf{M} \mathbf{e}_{x_0}$，其中 $\mathbf{M}$ 由 OV 电路构成，并说明前两部分的哪两个约束对 $\mathbf{E}\mathbf{M}\mathbf{E}^\top$ 不适用。
   :exlabel:`ex_what-attention-computes-tied-bigrams`

1. **穿过两块的路径。** 固定一个 $N$ 块 $H$ 头模型在 $T$ 个 token 序列上的注意力模式，把 $\mathbf{A}^{\ell m}$ 记作 entries 为 $\alpha_{ij}^{\ell m}$ 的 $T \times T$ 矩阵。
    1. 把 :eqref:`eq_stream-update` 的 logit 对 $N = 2$ 展开成路径项之和。证明穿过块 1 的头 $m$ 与块 2 的头 $m'$ 的路径如同单个模式为 $\mathbf{A}^{2m'}\mathbf{A}^{1m}$、OV 电路为 $\mathbf{W}_{\mathrm{OV}}^{2m'}\mathbf{W}_{\mathrm{OV}}^{1m}$ 的头，并界定该电路的秩。
    1. 数出 $N$ 块的路径项数，并对 `model_two` 求值。
    1. 在训练好的模型中，块 2 的模式不是固定的：它们经块 2 的 QK 电路依赖 $\mathbf{h}^{(1)}$。把 $\mathbf{h}_i^{(1)}$ 与 $\mathbf{h}_j^{(1)}$ 代入 :eqref:`eq_qkov` 的得分，按查询侧、键侧还是两侧都含块 1 头的输出对各项排序。这些项称为 *Q-组合*与 *K-组合*，第一部分的路径称为 *V-组合* :cite:`Elhage.Nanda.Olsson.ea.2021`。:numref:`fig_induction-circuit` 的归纳电路依赖哪类项？
    1. 证明当块 1 含关注偏移 $-1$ 与 $-2$ 的头时，两块可以匹配两 token 前缀 $(x_{i-1}, x_i)$，并说明承载匹配两半的组合项各是什么。
   :exlabel:`ex_what-attention-computes-paths`

1. [code] **无偏差的捷径。** :numref:`subsec_fixed-offset-shortcut` 的固定偏移模型带投影偏差。
    1. 设某头的旋转前查询与键在每个位置都是同一常向量 $\mathbf{q}$ 与 $\mathbf{k}$。用 $\mathbf{R}_i^\top \mathbf{R}_j = \mathbf{R}_{j-i}$ 证明得分只依赖偏移 $j - i$，并说明如何选 $\mathbf{q}$ 与 $\mathbf{k}$ 使得分在偏移 $-31$ 处最大。
    1. 无偏差时，每个查询与键都是流的线性函数。嵌入须含什么，头才能产生近乎常的查询与键？
    1. 把正文中的单块模型以 `bias=False` 训练三次，报告第二份拷贝精度与每个头在偏移 31 处的注意力。没有偏差时捷径形成得多可靠？它在周期 24 探测下存活吗？
   :exlabel:`ex_what-attention-computes-shortcut-bias`

1. **不改变预测的权重。** 头在查询 $i$ 处的输出为 $\mathbf{W}_{\mathrm{OV}} \sum_j \alpha_{ij}\, \mathbf{h}_j$（由 :eqref:`eq_stream-update`），而 softmax 使未掩码键上每个权重 $\alpha_{ij}$ 为正。:citet:`Jain.Wallace.2019` 发现训练好的文本分类器中，相当不同的注意力分布常使预测不变，并得出注意力权重不解释预测的结论。
    1. 证明：与 $\boldsymbol{\alpha}_i$ 给出相同头输出的 $n$ 个键上的注意力分布，在 $\boldsymbol{\alpha}_i$ 周围包含至少 $n - 1 - d_h$ 维的仿射子空间的一部分。对 `model_two` 的 63-token 输入的最后一个查询求值该界。
    1. 第一部分的替代项是逐输入构造的，:citet:`Jain.Wallace.2019` 的也是如此。:citet:`Wiegreffe.Pinter.2019` 论证：只有当单个训练好的模型对每个输入都产生这样的替代、同时预测几乎不变时，替代才反驳解释。说明第一部分的维数计数对此说明不了什么，并描述一个能就 `model_two` 决定它的实验。

1. [code] **零消融与均值消融。** :numref:`subsec_head-ablation` 的消融把头的输出置零。
    1. 说明清零 `proj` 的头的列为何恰好移除该头对残差流的贡献。当移除块 1 的头时，哪些注意力模式不变、哪些可变？
    1. 头的输出在训练中从不为零，因此置零把流移到模型未见过的状态。*均值消融*用头 $m$ 的输出 $\mathbf{o}_m$ 在位置与序列上的平均 $\bar{\mathbf{o}}_m$ 取代之。实现它：构建 `bias=True` 的 `TinyCharLM`，把 `model_two` 的权重拷入（`qkv` 偏差为零），清零头 $m$ 的 `proj` 列，再把 `proj` 的偏差设为清零前这些列与 $\bar{\mathbf{o}}_m$ 的乘积，然后重复正文中的消融。移除块 1 中非前驱 token 头的头是否仍破坏检索？答案支持 :numref:`subsec_head-ablation` 的哪种解读？
    1. 单独移除块 2 的第二强归纳头。把两个单头增加的之后拷贝损失之和与同时移除两头的增加比较。这一比较说明头如何分担工作？
    1. 均值消融消除了 :numref:`tab_induction-evidence` 的哪些局限，哪些仍保留？
   :exlabel:`ex_what-attention-computes-circuit-ablation`

1. [code] **K-composition in the weights.** ● The match of the induction
   head works because the QK circuit of block 2 reads what the OV circuit
   of block 1 wrote into the stream.
    1. For every pair of head $m$ of block 1 and head $m'$ of block 2 of
       `model_two`, compute the $64 \times 64$ matrix
       $$\mathbf{E}\, \mathbf{W}_{\mathrm{QK}}^{2m'}\, \mathbf{W}_{\mathrm{OV}}^{1m}\, \mathbf{E}^\top,$$
       whose entry $(a, b)$ scores a query token $a$ against a key whose
       predecessor was $b$. Measure the fraction of rows whose largest
       entry lies on the diagonal, as the copy test of
       :eqref:`eq_copy-matrix` does for copying.
    1. Compare with the direct path $\mathbf{E}\,
       \mathbf{W}_{\mathrm{QK}}^{2m'}\, \mathbf{E}^\top$ of the same block-2
       heads. Which pairs of heads carry the match, and do they agree with
       the attention-based scores of `head_scores`?
    1. The computation ignores the rotation that RoPE applies inside the QK
       circuit. Include the relative rotation $\mathbf{R}_{j-i}$ for a
       fixed offset, and check whether doing so at offset $-23$ changes
       the ranking of the pairs.
   :exlabel:`ex_what-attention-computes-k-composition`

1. [code] **A head that takes a gradient step.** ● Induction heads learn
   from the context by copying. A model can also infer a rule from labeled
   examples in its context. Let a sequence hold pairs $(\mathbf{x}_i,
   y_i)$, $i = 1, \ldots, n$, with standard normal $\mathbf{x}_i \in
   \mathbb{R}^p$ and $y_i = \mathbf{w}^\top \mathbf{x}_i$ for a vector
   $\mathbf{w}$ drawn afresh for every sequence, followed by a query
   $\mathbf{x}_q$ whose label is to be predicted.
    1. Show that one step of gradient descent on $\frac{1}{2}\sum_i (y_i -
       \mathbf{w}^\top \mathbf{x}_i)^2$, started at $\mathbf{w} =
       \mathbf{0}$ with learning rate $\eta$, predicts $\hat{y}_q = \eta
       \sum_i y_i\, \mathbf{x}_i^\top \mathbf{x}_q$. Read this as
       attention without a softmax: what plays the query, the keys, and the
       values? Compare it with the linear attention of
       :numref:`sec_windowed-linear-attention` with feature map
       $\phi(\mathbf{x}) = \mathbf{x}$.
    1. Give each example the token $\mathbf{z}_i = [\mathbf{x}_i; y_i] \in
       \mathbb{R}^{p+1}$ and the query the token $\mathbf{z}_q =
       [\mathbf{x}_q; 0]$. Choose the query, key, and value maps of one
       head without a softmax so that its output at the query token is
       $\hat{y}_q$. Why does it not matter that the query token also
       attends to itself? Implement the head and check it against the
       gradient step. Do the head's weights depend on $\mathbf{w}$?
    1. With $\eta = 1/n$, show that the step gives $\mathbf{w}_1 =
       \big(\frac{1}{n}\sum_i \mathbf{x}_i \mathbf{x}_i^\top\big)
       \mathbf{w}$ and that $\mathbb{E}\,\|\mathbf{w}_1 - \mathbf{w}\|^2 =
       \frac{p+1}{n}\|\mathbf{w}\|^2$. Hint: for a standard normal
       $\mathbf{x}$, $\mathbb{E}[(\mathbf{x}^\top \mathbf{w})^2
       \|\mathbf{x}\|^2] = (p+2)\|\mathbf{w}\|^2$. Conclude that the
       expected squared error of $\hat{y}_q$, relative to the variance of
       $y_q$, is $(p+1)/n$.
    1. For $p = 8$, measure the relative error over 500 sequences at $n =
       10$, 100, and 1000 and compare it with the prediction $9/n$. At $n =
       10$, how does the head compare with always predicting zero?
   :exlabel:`ex_what-attention-computes-in-context-regression`

1. [extended] **Induction heads in text.** ●●
   :citet:`Olsson.Elhage.Nanda.ea.2022` tie the formation of induction
   heads in language models to an abrupt gain in in-context learning,
   measured as the drop in loss from early to late positions of the
   context. Test this on the byte-level model
   of :numref:`subsec_pos-experiment`.
    1. Train `d2l.TinyCharLM` with `pos='rope'` on the WikiText-103 bytes
       of :numref:`subsec_pos-experiment` in 30 rounds of 100 steps of
       `d2l.train_steps`. After each round, record two quantities. The
       first is the largest induction-target score of a block-2 head on
       repeated random sequences over the text vocabulary with pattern
       lengths 16 to 32, computed with `head_scores`. The second is the
       in-context gain, the validation loss at target positions 0 to 15
       minus that at positions 96 to 127.
    1. Plot both quantities against the training step. Do the induction
       score and the in-context gain rise in the same window?
    1. After training, remove the block-2 heads with the highest induction
       scores with `ablate`, and measure the in-context gain and the
       validation loss again. How much of the gain do these heads carry?
    1. The repeated random sequences contain no structure besides
       repetition, while text repeats words and phrases at irregular
       distances. Which of your results would change if the text contained
       no repeated words, and why?
   :exlabel:`ex_what-attention-computes-text`

[Discussions](https://d2l.discourse.group/t/36773)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §10.7]{.kicker}

Attention Circuits: The Residual Stream, QK/OV Decomposition, and Induction Heads<br>**residual stream · QK & OV circuits · skip-trigrams · two-layer induction heads · causal head ablation · in-context learning**
:::
:::

::: {.slide title="为什么仅凭注意力热力图无法解释一个头"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **定位捷径可模仿检索：** 在重复 32-token 随机模式的 64-token 序列上训练的 1 块模型，靠看向 31 个位置之前，在第二份拷贝上达到 **$100\%$ 精度**。
- **周期 24 测试暴露幻象：** 在 24-token 模式上评估时，其精度坍缩到 **$1.6\%$（机会水平）**，因为它的头仍盲目盯着偏移 $-31$。
:::

::: {.col .fig .big}
@fig:ch10-attn-circ-shortcut-illusion
:::
:::
:::

::: {.slide title="把多头输出分解为各头之和"}
[加法式头分解]{.kicker}

::: {.cols .vc}
::: {.col}
- 把 $\mathbf{W}_o \in \mathbb{R}^{d \times H d_h}$ 划分为 $H$ 个列切片 $\mathbf{W}_o^m \in \mathbb{R}^{d \times d_h}$，即可把多头注意力改写为 $H$ 个独立更新之和：
  $$\sum_{m=1}^H \mathbf{W}_o^m \mathbf{u}_m = \sum_{m=1}^H \sum_{j \le i} \alpha_{ij}^m\,\big(\mathbf{W}_o^m \mathbf{W}_v^m\big)\,\mathbf{h}_j$$
- **只有乘积 $\mathbf{W}_o^m \mathbf{W}_v^m$ 起作用：** 值投影 $\mathbf{W}_v^m$ 与输出切片 $\mathbf{W}_o^m$ 只通过其秩-$d_h$ 乘积起作用。
:::

::: {.col .fig}
@fig:ch10-attn-circ-additive-heads
:::
:::
:::

::: {.slide title="每个头都是两个秩-$d_h$ 矩阵：QK 与 OV"}
[QK 与 OV 电路]{.kicker}

::: {.cols .vc}
::: {.col}
- 每个宽度 $d_h$ 的注意力头完全由两个秩 $\le d_h$ 的 $d \times d$ 矩阵刻画（Elhage 等，2021）：
  $$\mathbf{W}_{\mathrm{QK}} = \mathbf{W}_q^\top \mathbf{W}_k, \qquad \mathbf{W}_{\mathrm{OV}} = \mathbf{W}_o \mathbf{W}_v$$
- **QK 电路（$\mathbf{W}_{\mathrm{QK}}$）：** 支配头*关注哪里*（$\alpha_{ij}$）的双线性型。
- **OV 电路（$\mathbf{W}_{\mathrm{OV}}$）：** 支配加入目标 $i$ 的什么向量 $\mathbf{W}_{\mathrm{OV}}\mathbf{h}_j$ 的线性算子。
:::

::: {.col .fig}
@fig:ch10-attn-circ-qkov-factorization
:::
:::
:::

::: {.slide title="残差流：共享的通信总线"}
[残差流]{.kicker}

::: {.cols .vc}
::: {.col}
- 从 token 嵌入 $\mathbf{h}_i^{(0)} = \mathbf{e}_{x_i}$ 出发，每个块 $\ell = 1, \ldots, N$ 把它各头的输出直接加到位置 $i$ 的运行向量上：
  $$\mathbf{h}_i^{(\ell)} = \mathbf{h}_i^{(\ell-1)} + \sum_{m=1}^H \sum_{j \le i} \alpha_{ij}^{\ell m}\,\mathbf{W}_{\mathrm{OV}}^{\ell m}\,\mathbf{h}_j^{(\ell-1)}$$
- **共享的读写信道：** 每个头经其 QK 与 OV 电路读取 $\mathbf{h}^{(\ell-1)}$ 的子空间，并把结果加回 $\mathbf{h}^{(\ell)}$，最终到达绑定的输出 logit $\mathbf{z}_i = \mathbf{E}\,\mathbf{h}_i^{(N)}$。
:::

::: {.col .fig}
![Each head reads earlier residual streams via its QK circuit and writes additively via its OV circuit.](../img/mdl-attention-residual-stream.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="0 层与 1 层注意力能表达什么"}
[按深度的表达力]{.kicker}

::: {.cols .vc}
::: {.col}
- 把 $N = 1$ 的残差流展开，揭示 0 层二元组与 1 层跳三元组项：
  $$\mathbf{z}_i = \mathbf{E}\,\mathbf{e}_{x_i} + \sum_{m=1}^H \sum_{j \le i} \alpha_{ij}^m\,\mathbf{E}\,\mathbf{W}_{\mathrm{OV}}^m\,\mathbf{e}_{x_j}$$
- **零块（$N = 0$）：** 对称表 $\mathbf{E}\mathbf{E}^\top$（无法表达非对称环）。
- **一块（$N = 1$）：** 跳三元组 $x_j \ldots x_i \to x_{\textrm{next}}$，但**无法**补全新颖的 $[\mathrm{A}][\mathrm{B}] \ldots [\mathrm{A}] \to [\mathrm{B}]$，因为 $[\mathrm{B}]$ 的键对它的前驱 $[\mathrm{A}]$ 一无所知。
:::

::: {.col .fig}
@fig:ch10-attn-circ-depth-hierarchy
:::
:::
:::

::: {.slide title="两层经 K-组合构成归纳头"}
[双层归纳电路]{.kicker}

::: {.cols .vc}
::: {.col}
- 补全 $[\mathrm{A}][\mathrm{B}] \ldots [\mathrm{A}]$ $\to$ $[\mathrm{B}]$ 需要**两层经键通路（K-组合）组合**：
- **层 1（前驱 token 头）：** 用 RoPE 偏移偏好关注 1 步之前（$j - 1$），把 $\mathbf{W}_{\mathrm{OV}}^{1}\,\mathbf{e}_{[\mathrm{A}]}$ 写入 $[\mathrm{B}]$ 的位置 $j$ 的残差流 $\mathbf{h}_j^{(1)}$。
- **层 2（归纳头）：** 其 QK 电路把当前查询 $\mathbf{e}_{[\mathrm{A}]}$ 与 $\mathbf{h}_j^{(1)}$ 中所写的键特征匹配（$\mathbf{e}_{[\mathrm{A}]}^\top \mathbf{W}_{\mathrm{QK}}^{2}\mathbf{W}_{\mathrm{OV}}^{1}\mathbf{e}_{[\mathrm{A}]}$），其 OV 电路把 $x_j = [\mathrm{B}]$ 复制进输出 logit。
:::

::: {.col .fig}
![A two-layer induction circuit composes a layer-1 previous-token head with a layer-2 match-and-copy head.](../img/mdl-attention-induction-circuit.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="合成基准：重复随机 token 模式"}
[隔离上下文检索]{.kicker}

梯度下降能找到这一电路吗？每条序列把长度 $L \in [L_{\min}, L_{\max}]$ 的随机模式平铺到 $64$ 个 token：

@-what-attention-computes-repetition-as-a-task-1

- **不可预测的第一份拷贝（$t \le L$）：** 每个模式都是新的，因此第一个周期停在机会水平（交叉熵 $\log 64 \approx 4.16\text{ nats}$，精度 $1/64 \approx 1.6\%$）。$t = L$ 处的重启 token 也一样：还没有任何东西重复。
- **可预测的之后拷贝（$t > L$）：** 模式一旦重复，每个 token 都可经查找更早的出现而被上下文预测。
:::

::: {.slide title="陷阱：固定偏移的定位捷径"}
[为什么固定周期会误导]{.kicker}

若在*固定*模式周期 $L = 32$ 的序列上训练一个**单块**模型（`num_blks=1, bias=True`）会怎样？

@!what-attention-computes-the-positional-shortcut-1

@!what-attention-computes-the-positional-shortcut-2

::: {.d2l-note .warn}
**机制陷阱：** 在 $L = 32$ 上，单块模型用 RoPE 下常偏置的查询与键纯关注固定偏移 $j - i = -31$，达到 $1.00$ 精度（约 $0.1\text{ nats}$）。在周期 $L = 24$（目标在偏移 $-23$）上测试时，它的头仍把超过 $0.9$ 的质量放在偏移 $-31$ 处，精度坍缩到 $0.02$，即机会水平。
:::
:::

::: {.slide title="变周期强制基于内容的归纳"}
[1 块对比 2 块实验]{.kicker}

每条序列上把周期从 $L \in \{16, \ldots, 32\}$ 均匀采样，可摧毁任何固定偏移捷径。我们训练三个 2 块运行与一个 1 块对照（`bias=False`）共 $5{,}000$ 步 Adam：

@!what-attention-computes-two-blocks-learn-to-look-things-up-1

- **两块解决检索：** 三个 2 块种子都在第 $1{,}000$ 与 $3{,}000$ 步之间降到 $1\text{ nat}$ 以下，达到约 $0.2$–$0.4\text{ nats}$ 与超过 $90\%$ 的之后拷贝精度。
- **一块失败：** 1 块对照停在 $3.5\text{ nats}$ 以上（约 $10\%$ 精度）——它能做的只是提升前缀中任意出现过的 token 的 unigram 集合。
:::

::: {.slide title="归纳头形成期间的相变"}
[训练动态]{.kicker}

::: {.cols .vc}
::: {.col}
- **陡然的损失下降：** 超过一千步，2 块模型停在约 $4\text{ nats}$ 的平台、略低于机会水平；一旦块 1 的 OV 输出与块 2 的 QK 电路对齐，之后拷贝损失骤降超过 $3\text{ nats}$。
- **第一份拷贝的副作用：** 恰在相变处，第一份拷贝损失*上升*到 $\log 64 \approx 4.16$ 之上：一旦归纳激活，第一个周期内碰巧重复的 token 会使模型预测它的前驱后继。
:::

::: {.col .fig}
@!what-attention-computes-two-blocks-learn-to-look-things-up-2
:::
:::
:::

::: {.slide title="证据层级 1：检视注意力热力图"}
[激活模式]{.kicker}

::: {.cols .vc}
::: {.col}
- 在周期 $L = 24$ 的测试序列上评估 `model_two`，在块间揭示两种不同的几何特征：
- **块 1（顶行）：** 若干头形成 $j = i - 1$ 处的次对角条纹（**前驱 token 头**）。
- **块 2（底行）：** 一旦第二份拷贝在 $i \ge 24$ 开始，全部四个头形成 $j = i + 1 - L = i - 23$ 处的平行对角条纹（**归纳头**）。
:::

::: {.col .fig}
@!what-attention-computes-the-heads-caught-in-the-act-1
:::
:::
:::

::: {.slide title="量化前驱 token 头与归纳头得分" layout="tall-output"}
[聚合注意力指标]{.kicker}

`head_scores` 在 $256$ 条周期 $L \in \{16, \ldots, 32\}$ 的序列上，每个头在上一 token（$j = i - 1$）与变周期归纳目标（$i \ge L$ 时 $j = i + 1 - L$）上的平均注意力权重：

@!what-attention-computes-the-heads-caught-in-the-act-2

- **分工的干净分离：** 每次运行中，块 1 都有 $1$–$3$ 个前驱 token 头（得分约 $0.3$ 到 $0.99$），归纳得分至多 $0.02$；而块 2 的头把多达 $\approx 0.6$ 的质量集中在移动目标 $i + 1 - L$ 上（对比 $\approx 0.025$ 的均匀机会）。
:::

::: {.slide title="证据层级 2：读取 OV 复制矩阵"}
[权重空间电路分析]{.kicker}

::: {.cols .vc}
::: {.col}
- 只有当块 2 的 OV 电路提升 $x_j$ 的 logit 时，关注位置 $j$ 才能预测 token $x_j$：
  $$C_{ab} \stackrel{\textrm{def}}{=} \mathbf{e}_b^\top \mathbf{W}_{\mathrm{OV}}\,\bar{\mathbf{h}}_a$$
- **复制的特征：** 若 OV 电路复制 token 身份，行 $a$ 的最大项落在对角线上（$b = a$），在几乎全部 $64$ 个 token 上都如此（随机初始化处为 $1/64 \approx 0.02$）。
:::

::: {.col .fig}
@fig:ch10-attn-circ-copy-matrix-probe
:::
:::
:::

::: {.slide title="OV 复制矩阵结果与两个关键微妙之处" layout="tight"}
[权重检视结果]{.kicker}

::: {.cols .vc}
::: {.col}
- **微妙之处 1（流对比嵌入）：** 块 2 的 OV 矩阵在块 1 的流 $\bar{\mathbf{h}}_a$ 上几乎完美复制（对角占比 $0.9$–$1.0$），而在原始嵌入 $\mathbf{e}_a$ 上可靠性较低（从 $0.3$ 到近 $1.0$ 不等）——块 2 还读取块 1 的 OV 电路变换过的特征（**V-组合**）。
- **微妙之处 2（复制 ≠ 检索）：** 1 块模型*也*有近乎完美的对角 OV 复制矩阵（占比 $\approx 1.00$），却只有 $10\%$ 精度，因为它的 QK 电路无法定位目标。

@!what-attention-computes-the-circuit-is-in-the-weights[out=1]
:::

::: {.col .fig .narrow}
@!what-attention-computes-the-circuit-is-in-the-weights[out=2]
:::
:::
:::

::: {.slide title="证据层级 3：因果头消融"}
[组件干预]{.kicker}

注意力图或权重中的相关不等于因果。要检验哪些头是因果必需的，`ablate` 把选定头的输出投影切片 $\mathbf{W}_o^m$ 清零：

@what-attention-computes-head-ablation-1

- **精确的加法移除：** 由于块 $\ell$ 把 $\sum_{m=1}^H \mathbf{W}_o^m \mathbf{u}_m$ 加到残差流上，清零 $\mathbf{W}_o^m$ 恰好删除头 $m$ 的贡献，其余头保持完整。
- **实验设计：** 在块 1 中，比较移除前驱 token 头（得分 $> 0.2$）与移除块 1 的*其余*全部头；在块 2 中，累积移除顶部 $k \in \{1, 2, 3, 4\}$ 个归纳头。
:::

::: {.slide title="消融结果：必要性、冗余与意外" layout="tall-output"}
[解读干预]{.kicker}

@!what-attention-computes-head-ablation-2

- **1. 块 1 的前驱 token 头是必需的：** 移除它们把精度从 $0.9$ 以上压到 $0.2$ 以下。
- **2. 意外——块 1 的"惰性"头也是必需的：** 移除它们把精度压到 $0.15$ 以下：块 2 的 OV 复制电路依赖它们的流变换（零消融还把流范数移出训练分布）。
- **3. 块 2 的冗余：** 单独移除最强的归纳头，精度停在 $0.7$–$0.9$；块 2 的全部四个头分担归纳负荷，必须一起移除才跌回机会水平。
:::

::: {.slide title="上下文学习：对未见模式的泛化"}
[单样本模式补全]{.kicker}

::: {.cols .vc}
::: {.col}
- 长度 $24$ 的模式有 $64^{24} \approx 2.2 \times 10^{43}$ 种可能，模型在训练中从未见过任何测试模式，全部 token 转移先验机会均等。
- **第一份拷贝（$t < 24$）：** 精度停在机会基线 $1/64 \approx 0.016$。
- **第二份拷贝（$t \ge 25$）：** 一次跳到约 $0.8$，几位置内超过 $0.90$——来自*单次*上下文曝光。（恰在重启 $t = 24$ 处，内容匹配尚未见过重复 token。）
:::

::: {.col .fig}
@!what-attention-computes-completing-patterns-it-has-never-seen
:::
:::
:::

::: {.slide title="剖析剩余误差：重复 token"}
[超越单 token 匹配]{.kicker}

为什么重启之后精度停在略低于 $100\%$ 的几处？当 token 在 $L$-token 模式内出现 $K > 1$ 次且后继不同时，只按当前 token 匹配就有歧义：

$$\mathbb{E}\!\left[\frac{1}{K}\right] = \frac{1 - (1 - p)^L}{L p} \approx 0.84 \quad\textrm{整体}\quad (\approx 0.47 \textrm{ 于重复 token } K > 1), \qquad p = \frac{1}{64},\; L = 24$$

@!what-attention-computes-generalization-to-unseen-patterns-1

::: {.d2l-note}
在唯一模式 token（$K = 1$，占 $70\%$ 位置）上，`model_two` 达到 **$0.97$–$1.00$ 精度**；在重复 token（$K > 1$，占 $30\%$ 位置）上达到约 **$0.7$–$0.9$**，胜过 $0.47$ 的均匀单 token 匹配——它结合了多 token 前缀上下文与 RoPE 距离偏好。
:::
:::

::: {.slide title="经线性注意力做上下文梯度下降"}
[超越复制]{.kicker}

::: {.cols .vc}
::: {.col}
- 单个线性注意力头还能在上下文回归任务 $\mathcal{D} = \{(\mathbf{x}_i, y_i)\}_{i=1}^n$ 上执行**一步梯度下降**（Oswald 等，2023）：
  $$\mathbf{w}_1 = \eta \sum_{i=1}^n y_i\,\mathbf{x}_i \;\Longrightarrow\; \hat{y}_q = \sum_{i=1}^n (\mathbf{x}_q^\top \mathbf{x}_i)\,(\eta y_i)$$
- 把样本打包为 $\mathbf{z}_i = [\mathbf{x}_i; y_i]$、查询为 $\mathbf{z}_q = [\mathbf{x}_q; 0]$，单次前向即算出 $\hat{y}_q$，无需更新模型权重。
:::

::: {.col .fig}
@fig:ch10-attn-circ-icl-gd
:::
:::
:::

::: {.slide title="机制证据的层级"}
[可解释性方法论]{.kicker}

我们对归纳头的调查说明，为确定电路计算什么，需要多层级的证据：

| 诊断探针 | 证据层级 | 它确立什么 | 它留下什么未决/局限 |
| :--- | :--- | :--- | :--- |
| **1. 之后拷贝损失** | 行为 | 两块解决变周期重复；一块不能 | 不指认任何内部组件或算法 |
| **2. 周期平移（$32 \to 24$）** | 输入干预 | 暴露 1 块模型的固定偏移 $-31$ 捷径 | 与探针一同改变输入分布 |
| **3. 注意力头得分** | 激活探针 | 块 1 关注 $i-1$；块 2 关注 $i+1-L$ | 显示头*看向哪里*，而非其值*传输什么* |
| **4. OV 复制矩阵（$\mathbf{C}$）** | 权重 + 流 | 块 2 的 OV 电路提升被关注 token 的 logit | 在失败的 1 块对照中同样是对角的（$\approx 1.00$） |
| **5. 零/均值消融** | 因果干预 | 块 1 的两组头与块 2 的头都因果必需 | 零消融移动流范数（用均值消融验证） |
:::

::: {.slide title="概念检验：电路、组合与沉点"}
[检验你的理解]{.kicker}

检验你对 QK/OV 电路与机制干预的掌握：

1. **Q-、K-与 V-组合：** 当块 2 的头给 $\mathbf{h}_i^{(1)\top}\mathbf{W}_{\mathrm{QK}}^{2}\mathbf{h}_j^{(1)}$ 打分时，为什么归纳电路依赖 **K-组合**（$\mathbf{e}_{x_i}^\top \mathbf{W}_{\mathrm{QK}}^{2} \mathbf{W}_{\mathrm{OV}}^{1} \mathbf{e}_{x_{j-1}}$）而非 Q-组合？
2. **注意力沉：** 在预训练 LLM 中，许多头在几乎所有查询上都把超过 $80\%$ 的注意力权重放在第一个 token（`<bos>`）上。在声称 `<bos>` 承载关键语义信息之前，应先度量哪两个量？
3. **零块二元组环：** 为什么绑定嵌入/反嵌入 logit 的零块模型 $\mathbf{z}_i = \mathbf{E}\,\mathbf{e}_{x_i}$ 永远不能让 `t` $\to$ `h` $\to$ `e` $\to$ `␣` $\to$ `t` 中每个 token 的最优先继？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 因为目标 $i$ 处的查询就是当前 token $x_i = [\mathrm{A}]$ 本身（$\mathbf{e}_{x_i}$），而源位置 $j$（$x_j = [\mathrm{B}]$）处的*键*必须包含编码"其前驱为 $x_{j-1} = [\mathrm{A}]$"的块 1 OV 输出。
2. (1) OV 输出向量的范数 $\|\mathbf{W}_{\mathrm{OV}}\mathbf{h}_{\langle\mathrm{bos}\rangle}\|$（对吸收未用 softmax 质量的**注意力沉**而言近乎为零），(2) 头消融下损失的变化。
3. 要使 $b \neq a$ 胜过 $a$ 的自 logit $\mathbf{e}_a^\top\mathbf{e}_a$，Cauchy–Schwarz 要求 $\|\mathbf{e}_b\| > \|\mathbf{e}_a\|$，而闭环比 $\|\mathbf{e}_{\texttt{t}}\| < \|\mathbf{e}_{\texttt{h}}\| < \|\mathbf{e}_{\texttt{e}}\| < \|\mathbf{e}_{\texttt{␣}}\| < \|\mathbf{e}_{\texttt{t}}\|$ 不可能成立。
:::
:::

::: {.slide title="小结：注意力电路与归纳头"}
[要点]{.kicker}

| 概念/电路 | 数学表达 | 秩/深度要求 | 在序列模型中的机制角色 |
| :--- | :--- | :---: | :--- |
| **QK 电路** | $\mathbf{W}_{\mathrm{QK}} = \mathbf{W}_q^\top \mathbf{W}_k$（或 $\mathbf{W}_q^\top \mathbf{R}_{j-i}\mathbf{W}_k$） | 秩 $\le d_h$（$d \times d$） | 决定头*关注哪里*（$\alpha_{ij}$） |
| **OV 电路** | $\mathbf{W}_{\mathrm{OV}} = \mathbf{W}_o \mathbf{W}_v$ | 秩 $\le d_h$（$d \times d$） | 决定*什么*向量 $\mathbf{W}_{\mathrm{OV}}\mathbf{h}_j$ 写入目标 $i$ |
| **残差流** | $\mathbf{h}_i^{(\ell)} = \mathbf{h}_i^{(\ell-1)} + \sum_{m, j \le i} \alpha_{ij}^{\ell m}\mathbf{W}_{\mathrm{OV}}^{\ell m}\mathbf{h}_j^{(\ell-1)}$ | 共享宽度-$d$ 向量总线 | 使后续层能读取并组合更早头的输出 |
| **跳三元组** | $\mathbf{E}\,\mathbf{W}_{\mathrm{OV}}^m\,\mathbf{e}_{x_j}$，以 $\alpha_{ij}^m$ 加权 | $N = 1$ 注意力层 | 实现 $x_j \ldots x_i \to x_{\textrm{next}}$ 与单 token 复制 |
| **归纳电路** | K-组合 $\mathbf{e}_{x_i}^\top \mathbf{W}_{\mathrm{QK}}^{2m'} \mathbf{W}_{\mathrm{OV}}^{1m} \mathbf{e}_{x_{j-1}}$ | **至少 $N \ge 2$ 注意力层** | 补全新颖的上下文模式 $[\mathrm{A}][\mathrm{B}] \ldots [\mathrm{A}]$ $\to$ $[\mathrm{B}]$ |
| **复制矩阵与消融** | $C_{ab} = \mathbf{e}_b^\top \mathbf{W}_{\mathrm{OV}}\bar{\mathbf{h}}_a$；零/均值 $\mathbf{W}_o^m$ | 权重 + 干预 | 区分真正的因果电路与注意力沉、捷径 |
:::
