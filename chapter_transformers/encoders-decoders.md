# 编码器、解码器与交叉注意力
:label:`sec_transformer`

迄今为止我们构建的每一个 Transformer 堆栈都是**因果解码器**（:numref:`sec_gpt`）：一个三角掩码将词元 $i$ 的注意力限制在前缀位置 $j \le i$ 上，把一次前向传播变成 $T$ 个并行的下一词元预测。逐词元生成时因果掩码必不可少，因为推断时未来的词元尚不存在。而当*整条*输入序列已经可用时——例如为检索而嵌入文档、对词元做分类、为翻译编码源句、或编码图像块网格（:numref:`sec_vision-transformer`）——禁止位置 $i$ 读取位置 $j > i$ 就丢弃了一半的周围上下文。

根据计算开始时哪些词元可用、输入与输出是否属于同一序列，同一个 `TransformerBlock`（:numref:`sec_transformer-block`）支持三种经典接线（:numref:`fig_three-wirings`）：

1. **仅编码器（双向自注意力）：** 每个词元都关注所有词元（`is_causal=False`），在一次前向传播中计算完整输入序列的上下文感知表示（BERT :cite:`Devlin.Chang.Lee.ea.2018`、RoBERTa :cite:`Liu.Ott.Goyal.ea.2019`、ViT :cite:`Dosovitskiy.Beyer.Kolesnikov.ea.2021`）。
2. **仅解码器（因果自注意力）：** 每个词元只关注自身及其之前的词元（`is_causal=True`），在单一同构堆栈中同时支持提示读取与自回归生成（GPT、Llama 3、Qwen3）。
3. **编码器--解码器（双向编码器 + 带交叉注意力的因果解码器）：** 双向编码器把源序列 $\mathbf{X}_{\textrm{src}}$ 映射为上下文表示 $\mathbf{H}_{\textrm{enc}}$，因果解码器则通过**交叉注意力**查询 $\mathbf{H}_{\textrm{enc}}$，逐词元生成目标序列 $\mathbf{Y}_{\textrm{tgt}}$（最初的 2017 年 Transformer :cite:`Vaswani.Shazeer.Parmar.ea.2017`、T5 :cite:`raffel2020exploring`、Whisper :cite:`radford2023whisper`）。

```{.python .input #encoders-decoders-encoders-decoders-and-cross-attention}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #encoders-decoders-encoders-decoders-and-cross-attention}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 编码器、解码器与编码器--解码器架构

![三种接线及其注意力模式（查询位置自下而上，键位置自左向右；实心格表示该查询可关注该键）。仅编码器：每个词元关注所有词元。仅解码器：每个词元只关注自身与其过去。编码器--解码器：源序列双向关注自身，而每个目标词元经交叉注意力（浅色格）关注整条源、并因果地关注自身过去。第三个面板隐藏了一个结构事实：其源行与目标行分属两个独立的堆栈，且每个解码器块读取最后一个编码器块的输出。](../img/mdl-transformers-three-wirings.svg)
:label:`fig_three-wirings`

## 双向上下文与掩码词元预测

### 双向编码器

把因果掩码从 `d2l.TransformerBlock` 中移除，就把因果堆栈变成了**双向 Transformer 编码器**（`TransformerEncoder`），把一批词元 ID（以及可选的填充掩码）映射为形状为 $(B, n, d)$ 的上下文表示：

```{.python .input #encoders-decoders-a-bidirectional-encoder-in-a-dozen-lines}
%%tab pytorch
class TransformerEncoder(nn.Module):
    """Bidirectional encoder: embeddings plus unmasked pre-norm blocks."""
    def __init__(self, vocab_size, num_hiddens=128, num_heads=4, num_blks=4,
                 max_len=64):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, num_hiddens)
        self.pos_emb = nn.Embedding(max_len, num_hiddens)
        for emb in (self.token_emb, self.pos_emb):
            nn.init.normal_(emb.weight, std=0.02)
        self.blks = nn.ModuleList([
            d2l.TransformerBlock(num_hiddens, num_heads)
            for _ in range(num_blks)])
        self.norm = nn.RMSNorm(num_hiddens, eps=1e-5)

    def forward(self, X, mask=None):
        H = self.token_emb(X) + self.pos_emb(
            torch.arange(X.shape[1], device=X.device))
        for blk in self.blks:
            H = blk(H, mask)  # by default no mask: all tokens see all
        return self.norm(H)
```

```{.python .input #encoders-decoders-a-bidirectional-encoder-in-a-dozen-lines}
%%tab jax
class TransformerEncoder(nnx.Module):
    """Bidirectional encoder: embeddings plus unmasked pre-norm blocks."""
    def __init__(self, vocab_size, num_hiddens=128, num_heads=4, num_blks=4,
                 max_len=64, *, rngs):
        init = nnx.initializers.normal(0.02)
        self.token_emb = nnx.Embed(vocab_size, num_hiddens,
                                   embedding_init=init, rngs=rngs)
        self.pos_emb = nnx.Embed(max_len, num_hiddens, embedding_init=init,
                                 rngs=rngs)
        self.blks = nnx.List([
            d2l.TransformerBlock(num_hiddens, num_heads, rngs=rngs)
            for _ in range(num_blks)])
        self.norm = nnx.RMSNorm(num_hiddens, epsilon=1e-5, rngs=rngs)

    def __call__(self, X, mask=None):
        H = self.token_emb(X) + self.pos_emb(jnp.arange(X.shape[1]))
        for blk in self.blks:
            H = blk(H, mask)  # by default no mask: all tokens see all
        return self.norm(H)
```

### 掩码语言建模（MLM）目标

为什么双向堆栈不能用 :numref:`sec_gpt` 的下一词元预测目标来训练？位置 $t$ 的目标是词元 $x_{t+1}$，而该词元正是位置 $t+1$ 处的输入。没有掩码时，单个块就已经让位置 $t$ 关注位置 $t+1$ 并读到自己的目标（:numref:`fig_mdl-transformers-leakage`），于是下一词元预测退化为平凡的复制。

![单个块中的下一词元预测。没有掩码时，位置 3 关注所有输入，包括它自己的目标 $x_4$。加上因果掩码后，它只读位置 1 至 3。](../img/mdl-transformers-leakage.svg)
:label:`fig_mdl-transformers-leakage`

**掩码语言建模（MLM）**，由 **BERT** :cite:`Devlin.Chang.Lee.ea.2018` 引入，用完形填空任务取代下一词元预测：随机选出一组位置子集 $M \subset \{1, \dots, n\}$（通常取 $p = 15\%$ 的词元），在损坏的输入 $\tilde{\mathbf{x}}$ 中把每个 $x_i$（$i \in M$）替换为专用的 `<mask>` 词元 ID，并*仅在掩码位置* $i \in M$ 上最小化重建原始词元的交叉熵：

$$
\mathcal{L}_{\textrm{MLM}}(\boldsymbol{\theta}) \;=\; -\frac{1}{|M|} \sum_{i \in M} \log P_{\boldsymbol{\theta}}(x_i \mid \tilde{\mathbf{x}}).
$$
:eqlabel:`eq_mlm`

我们在与 :numref:`sec_gpt` 完全相同的 WikiText-103 字节流上训练一个 4 块的字节级 `MaskedLM`（$d = 128, H = 4, L = 4$），并为 `<mask>` 预留词元 ID `MASK = len(data.vocab)`（$256$）：

```{.python .input #encoders-decoders-the-masked-token-objective}
%%tab pytorch
data = d2l.WikiText103(batch_size=64, num_steps=64)
MASK = len(data.vocab)  # id of the extra <mask> embedding row

def mask_tokens(X, p=0.15):
    mask = torch.rand(X.shape, device=X.device) < p
    return torch.where(mask, MASK, X), mask

class MaskedBytes:
    """The windows of data with masked bytes; labels -100 add no loss."""
    def __init__(self, data):
        self.data = data

    def train_dataloader(self):
        return self.masked(self.data.train_dataloader())

    def val_dataloader(self):
        return self.masked(self.data.val_dataloader())

    def masked(self, batches):
        for X, _ in batches:
            Xm, mask = mask_tokens(X)
            yield Xm, torch.where(mask, X, -100)

class MaskedLM(nn.Module):
    """An encoder with an output head tied to its token embedding."""
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, X):
        return F.linear(self.encoder(X), self.encoder.token_emb.weight)

device = d2l.try_gpu()
model = MaskedLM(TransformerEncoder(len(data.vocab) + 1)).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3,
                              weight_decay=0.0)
losses = d2l.train_steps(model, MaskedBytes(data), optimizer, 2000)
print('masked loss at step 500/1000/2000: ' + '/'.join(
    f'{sum(losses[k-50:k]) / 50:.2f}' for k in (500, 1000, 2000)))
```

```{.python .input #encoders-decoders-the-masked-token-objective}
%%tab jax
data = d2l.WikiText103(batch_size=64, num_steps=64)
MASK = len(data.vocab)  # id of the extra <mask> embedding row

def mask_tokens(X, key, p=0.15):
    mask = jax.random.uniform(key, X.shape) < p
    return jnp.where(mask, MASK, X), mask

class MaskedBytes:
    """The windows of data with masked bytes; labels -100 add no loss."""
    def __init__(self, data):
        self.data = data

    def train_dataloader(self):
        return self.masked(self.data.train_dataloader())

    def val_dataloader(self):
        return self.masked(self.data.val_dataloader())

    def masked(self, batches):
        key = d2l.get_key()
        for X, _ in batches:
            key, sub = jax.random.split(key)
            Xm, mask = mask_tokens(jnp.asarray(X), sub)
            yield Xm, jnp.where(mask, X, -100)

class MaskedLM(nnx.Module):
    """An encoder with an output head tied to its token embedding."""
    def __init__(self, encoder):
        self.encoder = encoder

    def __call__(self, X):
        return self.encoder.token_emb.attend(self.encoder(X))

model = MaskedLM(TransformerEncoder(len(data.vocab) + 1,
                                    rngs=nnx.Rngs(d2l.get_key())))
optimizer = nnx.Optimizer(model, optax.adamw(1e-3, weight_decay=0.0),
                          wrt=nnx.Param)
losses = d2l.train_steps(model, MaskedBytes(data), optimizer, 2000)
print('masked loss at step 500/1000/2000: ' + '/'.join(
    f'{sum(losses[k-50:k]) / 50:.2f}' for k in (500, 1000, 2000)))
```

### 按可用上下文统计损失
:label:`subsec_mlm-loss-by-position`

在 :numref:`subsec_gpt-rnn-baseline` 中，因果语言模型的逐位置验证损失从左（$t = 0$，一个字节上下文）到右（$t = T - 1$，完整前缀上下文）单调下降。对双向 `MaskedLM`，当我们评估每个窗口位置 $t \in \{0, \dots, n-1\}$ 上的重建损失时，`loss_by_position` 会是什么样子？

```{.python .input #encoders-decoders-what-the-second-side-is-worth-1}
%%tab pytorch
def loss_by_position(model, batches):
    """Mean loss at each window position over the labels that are not -100,
    and the fraction of those labels predicted exactly."""
    device = next(model.parameters()).device
    model.eval()
    total = count = correct = 0
    with torch.no_grad():
        for X, Y in batches:
            X, Y = X.to(device), Y.to(device)
            logits, scored = model(X), Y != -100
            total += F.cross_entropy(logits.transpose(1, 2), Y,
                                     reduction='none').sum(0)  # 0 at -100
            count += scored.sum(0)
            correct += ((logits.argmax(-1) == Y) & scored).sum()
    return (total / count).cpu(), float(correct / count.sum())

def show(losses):
    return ' '.join(f'{float(v):.2f}' for v in losses)

masked = MaskedBytes(data)
pos_loss, accuracy = loss_by_position(model, masked.val_dataloader())
interior = slice(16, 48)  # positions 16 to 47 of the 64
print(f'masked accuracy {accuracy:.2f}')
print(f'loss at positions 0-3: {show(pos_loss[:4])}; 60-63: '
      f'{show(pos_loss[-4:])}; interior mean {pos_loss[interior].mean():.2f}')
```

```{.python .input #encoders-decoders-what-the-second-side-is-worth-1}
%%tab jax
@nnx.jit
def scored_losses(model, X, Y):
    logits = model(X)
    losses = optax.softmax_cross_entropy_with_integer_labels(
        logits, jnp.maximum(Y, 0))
    return losses, logits.argmax(-1) == Y

def loss_by_position(model, batches):
    """Mean loss at each window position over the labels that are not -100,
    and the fraction of those labels predicted exactly."""
    model.eval()
    total = count = correct = 0
    for X, Y in batches:
        Y = jnp.asarray(Y)
        losses, hit = scored_losses(model, jnp.asarray(X), Y)
        scored = Y != -100
        total += (losses * scored).sum(0)
        count += scored.sum(0)
        correct += (hit & scored).sum()
    return total / count, float(correct / count.sum())

def show(losses):
    return ' '.join(f'{float(v):.2f}' for v in losses)

masked = MaskedBytes(data)
pos_loss, accuracy = loss_by_position(model, masked.val_dataloader())
interior = slice(16, 48)  # positions 16 to 47 of the 64
print(f'masked accuracy {accuracy:.2f}')
print(f'loss at positions 0-3: {show(pos_loss[:4])}; 60-63: '
      f'{show(pos_loss[-4:])}; interior mean {pos_loss[interior].mean():.2f}')
```

双向编码器描绘出一条对称的**浴缸（U 形）曲线**：每个内部位置都享有左右两侧上下文（约 1.5–1.6 nats/字节），损失只在两个窗口边缘（$t \approx 0$ 与 $t \approx n-1$，约 2.4 nats/字节）上升，那里上下文的一侧被窗口边界截断。在掩码句子上对 `model` 求值，展示了右侧上下文如何消歧缺失的内部字节：

```{.python .input #encoders-decoders-what-the-second-side-is-worth-2}
%%tab pytorch
snippet = 'Homarus gammarus , known as the European lobster or common '
ids = torch.tensor(data.vocab.encode(snippet), device=device)[None]
for pos in (11, 22, 28):
    Xm = ids.clone()
    Xm[0, pos] = MASK
    with torch.no_grad():
        logits = model(Xm)
    probs = F.softmax(logits[0, pos], -1)
    top = probs.topk(3)
    shown = snippet[:pos] + '_' + snippet[pos + 1:]
    print(f'{shown[:40]!r}... -> '
          + ', '.join(f'{data.vocab.decode([int(i)])!r} {p:.2f}'
                      for p, i in zip(top.values, top.indices)))
```

```{.python .input #encoders-decoders-what-the-second-side-is-worth-2}
%%tab jax
snippet = 'Homarus gammarus , known as the European lobster or common '
ids = jnp.asarray(data.vocab.encode(snippet))[None]
for pos in (11, 22, 28):
    Xm = ids.at[0, pos].set(MASK)
    probs = jax.nn.softmax(model(Xm)[0, pos])
    top = jnp.argsort(probs)[::-1][:3]
    shown = snippet[:pos] + '_' + snippet[pos + 1:]
    print(f'{shown[:40]!r}... -> '
          + ', '.join(f'{data.vocab.decode([int(i)])!r} {probs[i]:.2f}'
                      for i in top))
```

## 编码器--解码器中的交叉注意力

### 一个对齐关系已知的序列到序列任务
:label:`subsec_reversal-task`

为了在一个干净的序列到序列对齐问题上研究**编码器--解码器**（:numref:`fig_three-wirings`，右侧），我们在一个字母表大小为 $V = 16$ 个字母（`a`--`p`）、长度为 $T = 12$ 的字符串上训练字符串反转：给定源字符串 $\mathbf{x} = (x_1, \dots, x_T)$，解码器接收 $\textrm{dec\_in} = (\texttt{<bos>}, x_T, x_{T-1}, \dots, x_2)$，并预测反转后的字符串 $\mathbf{y} = (x_T, x_{T-1}, \dots, x_1)$：

```{.python .input #encoders-decoders-a-task-whose-alignment-we-know}
%%tab pytorch
V, T = 16, 12   # 16 letters, strings of length 12
BOS = V         # decoder start token

def sample_batch(batch_size, device):
    src = torch.randint(0, V, (batch_size, T), device=device)
    tgt = src.flip(1)
    dec_in = torch.cat([torch.full((batch_size, 1), BOS, device=device),
                        tgt[:, :-1]], 1)
    return src, dec_in, tgt

def to_str(ids):
    return ''.join(chr(ord('a') + int(i)) for i in ids)

src, dec_in, tgt = sample_batch(1, device)
print(f'source {to_str(src[0])!r} -> target {to_str(tgt[0])!r}')
```

```{.python .input #encoders-decoders-a-task-whose-alignment-we-know}
%%tab jax
V, T = 16, 12   # 16 letters, strings of length 12
BOS = V         # decoder start token

def sample_batch(batch_size, key):
    src = jax.random.randint(key, (batch_size, T), 0, V)
    tgt = src[:, ::-1]
    dec_in = jnp.concatenate(
        [jnp.full((batch_size, 1), BOS), tgt[:, :-1]], 1)
    return src, dec_in, tgt

def to_str(ids):
    return ''.join(chr(ord('a') + int(i)) for i in ids)

src, dec_in, tgt = sample_batch(1, d2l.get_key())
print(f'source {to_str(src[0])!r} -> target {to_str(tgt[0])!r}')
```

### 解码器块与 `EncoderDecoder`

`DecoderBlock` 在因果自注意力和 SwiGLU FFN 之间插入一个**交叉注意力**子层（`d2l.MultiHeadAttention`）。在交叉注意力中，**查询来自解码器**（$\mathbf{Q} = \textrm{Norm}(\mathbf{Y})\mathbf{W}_q \in \mathbb{R}^{B \times T_{\textrm{dec}} \times d}$），而**键和值来自编码器顶层**（$\mathbf{K} = \mathbf{H}_{\textrm{enc}}\mathbf{W}_k \in \mathbb{R}^{B \times T_{\textrm{src}} \times d}$，$\mathbf{V} = \mathbf{H}_{\textrm{enc}}\mathbf{W}_v \in \mathbb{R}^{B \times T_{\textrm{src}} \times d}$）。因为整个已编码的源 $\mathbf{H}_{\textrm{enc}}$ 在解码开始之前就已存在，交叉注意力**不使用因果掩码**：

```{.python .input #encoders-decoders-the-decoder-block-one-more-sublayer-1}
%%tab pytorch
class DecoderBlock(nn.Module):
    """Pre-norm decoder block: causal self-attention, cross-attention,
    FFN."""
    def __init__(self, num_hiddens, num_heads):
        super().__init__()
        self.norm1 = nn.RMSNorm(num_hiddens, eps=1e-5)
        self.norm2 = nn.RMSNorm(num_hiddens, eps=1e-5)
        self.norm3 = nn.RMSNorm(num_hiddens, eps=1e-5)
        self.self_attention = d2l.MultiHeadAttention(num_hiddens, num_heads)
        self.cross_attention = d2l.MultiHeadAttention(num_hiddens, num_heads)
        self.ffn = d2l.FeedForward(num_hiddens)

    def forward(self, X, enc, mask=None, cross_mask=None):
        if mask is None:  # causal self-attention
            mask = d2l.causal_mask(X.shape[1], device=X.device)
        Y = self.norm1(X)
        X = X + self.self_attention(Y, Y, Y, mask)
        X = X + self.cross_attention(self.norm2(X), enc, enc, cross_mask)
        return X + self.ffn(self.norm3(X))
```

```{.python .input #encoders-decoders-the-decoder-block-one-more-sublayer-1}
%%tab jax
class DecoderBlock(nnx.Module):
    """Pre-norm decoder block: causal self-attention, cross-attention,
    FFN."""
    def __init__(self, num_hiddens, num_heads, *, rngs):
        self.norm1 = nnx.RMSNorm(num_hiddens, epsilon=1e-5, rngs=rngs)
        self.norm2 = nnx.RMSNorm(num_hiddens, epsilon=1e-5, rngs=rngs)
        self.norm3 = nnx.RMSNorm(num_hiddens, epsilon=1e-5, rngs=rngs)
        self.self_attention = d2l.MultiHeadAttention(num_hiddens, num_heads,
                                                     rngs=rngs)
        self.cross_attention = d2l.MultiHeadAttention(num_hiddens, num_heads,
                                                      rngs=rngs)
        self.ffn = d2l.FeedForward(num_hiddens, rngs=rngs)

    def __call__(self, X, enc, mask=None, cross_mask=None):
        if mask is None:  # causal self-attention
            mask = d2l.causal_mask(X.shape[1])
        Y = self.norm1(X)
        X = X + self.self_attention(Y, Y, Y, mask)
        X = X + self.cross_attention(self.norm2(X), enc, enc, cross_mask)
        return X + self.ffn(self.norm3(X))
```

`EncoderDecoder` 把 `TransformerEncoder` 与一叠 `DecoderBlock` 层和线性输出头配对。注意 `decode(dec_in, enc)` 接收的是预计算的编码器输出 `enc`，因此自回归生成期间，编码器在源序列上**只运行一次**，而 `decode` 逐步遍历目标词元：

```{.python .input #encoders-decoders-the-decoder-block-one-more-sublayer-2}
%%tab pytorch
class EncoderDecoder(nn.Module):
    """A causal decoder cross-attending into a bidirectional encoder."""
    def __init__(self, vocab_size, num_hiddens=128, num_heads=4,
                 num_blks=1, max_len=64):
        super().__init__()
        self.encoder = TransformerEncoder(vocab_size, num_hiddens,
                                          num_heads, num_blks, max_len)
        self.tgt_emb = nn.Embedding(vocab_size, num_hiddens)
        self.pos_emb = nn.Embedding(max_len, num_hiddens)
        for emb in (self.tgt_emb, self.pos_emb):
            nn.init.normal_(emb.weight, std=0.02)
        self.blks = nn.ModuleList([DecoderBlock(num_hiddens, num_heads)
                                   for _ in range(num_blks)])
        self.norm = nn.RMSNorm(num_hiddens, eps=1e-5)
        self.head = nn.Linear(num_hiddens, vocab_size, bias=False)

    def decode(self, dec_in, enc):
        H = self.tgt_emb(dec_in) + self.pos_emb(
            torch.arange(dec_in.shape[1], device=dec_in.device))
        for blk in self.blks:
            H = blk(H, enc)
        return self.head(self.norm(H))

    def forward(self, src, dec_in):
        return self.decode(dec_in, self.encoder(src))
```

```{.python .input #encoders-decoders-the-decoder-block-one-more-sublayer-2}
%%tab jax
class EncoderDecoder(nnx.Module):
    """A causal decoder cross-attending into a bidirectional encoder."""
    def __init__(self, vocab_size, num_hiddens=128, num_heads=4,
                 num_blks=1, max_len=64, *, rngs):
        init = nnx.initializers.normal(0.02)
        self.encoder = TransformerEncoder(vocab_size, num_hiddens,
                                          num_heads, num_blks, max_len,
                                          rngs=rngs)
        self.tgt_emb = nnx.Embed(vocab_size, num_hiddens,
                                 embedding_init=init, rngs=rngs)
        self.pos_emb = nnx.Embed(max_len, num_hiddens, embedding_init=init,
                                 rngs=rngs)
        self.blks = nnx.List([DecoderBlock(num_hiddens, num_heads,
                                           rngs=rngs)
                              for _ in range(num_blks)])
        self.norm = nnx.RMSNorm(num_hiddens, epsilon=1e-5, rngs=rngs)
        self.head = d2l.Linear(num_hiddens, vocab_size, use_bias=False,
                               rngs=rngs)

    def decode(self, dec_in, enc):
        H = self.tgt_emb(dec_in) + self.pos_emb(jnp.arange(dec_in.shape[1]))
        for blk in self.blks:
            H = blk(H, enc)
        return self.head(self.norm(H))

    def __call__(self, src, dec_in):
        return self.decode(dec_in, self.encoder(src))
```

### 训练与自回归解码

在 128 条字符串的随机批次上训练 `EncoderDecoder` 300 步，并运行贪心自回归解码（`reverse`），即可实现近乎完美的精确字符串反转：

```{.python .input #encoders-decoders-training-and-decoding-1}
%%tab pytorch
def train_reversal(model, num_steps=300):
    """Train on fresh batches of 128 strings; return the loss of each step."""
    optimizer = d2l.LMOptimizer(model, lr=1e-3, num_steps=num_steps,
                                warmup=0, weight_decay=0.0)
    losses = []
    for step in range(num_steps):
        src, dec_in, tgt = sample_batch(128, device)
        logits = model(src, dec_in)
        loss = F.cross_entropy(logits.flatten(0, 1), tgt.flatten())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.detach())  # Stays on the device
    return torch.stack(losses).tolist()  # One transfer at the end

seq2seq = EncoderDecoder(V + 1).to(device)
losses = train_reversal(seq2seq)
print('loss at step 25/50/100/200/300: ' + '/'.join(
    f'{sum(losses[k-10:k]) / 10:.3f}' for k in (25, 50, 100, 200, 300)))
```

```{.python .input #encoders-decoders-training-and-decoding-1}
%%tab jax
@nnx.jit
def s2s_step(model, optimizer, src, dec_in, tgt):
    def loss_fn(model):
        logits = model(src, dec_in)
        return optax.softmax_cross_entropy_with_integer_labels(
            logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1)).mean()
    loss, grads = nnx.value_and_grad(loss_fn)(model)
    optimizer.update(model, grads)
    return loss

def train_reversal(model, num_steps=300):
    """Train on fresh batches of 128 strings; return the loss of each step."""
    optimizer = d2l.LMOptimizer(model, lr=1e-3, num_steps=num_steps,
                                warmup=0, weight_decay=0.0)
    key, losses = d2l.get_key(), []
    for step in range(num_steps):
        key, sub = jax.random.split(key)
        src, dec_in, tgt = sample_batch(128, sub)
        losses.append(s2s_step(model, optimizer, src, dec_in, tgt))
    return jax.device_get(losses)  # One transfer at the end

seq2seq = EncoderDecoder(V + 1, rngs=nnx.Rngs(d2l.get_key()))
losses = train_reversal(seq2seq)
print('loss at step 25/50/100/200/300: ' + '/'.join(
    f'{sum(losses[k-10:k]) / 10:.3f}' for k in (25, 50, 100, 200, 300)))
```

推断时，`reverse(model, src)` 对源序列编码一次，再从 `<bos>` 出发每步贪心地解码一个目标词元，在 $1{,}000$ 条留出的随机字符串上取得近乎完美的精确匹配：

```{.python .input #encoders-decoders-training-and-decoding-2}
%%tab pytorch
def reverse(model, src):
    """Greedy decoding: the encoder runs once, the decoder once per token."""
    model.eval()
    with torch.no_grad():
        enc = model.encoder(src)
        out = torch.full((len(src), T + 1), BOS, device=src.device)
        for t in range(T):
            logits = model.decode(out[:, :t + 1], enc)
            out[:, t + 1] = logits[:, -1].argmax(-1)
    return out[:, 1:]

src, _, tgt = sample_batch(1000, device)
pred = reverse(seq2seq, src)
print(f'exact match on 1000 fresh strings: '
      f'{(pred == tgt).all(-1).float().mean():.3f}')
print(f'source {to_str(src[0])!r} -> predicted {to_str(pred[0])!r}')
```

```{.python .input #encoders-decoders-training-and-decoding-2}
%%tab jax
@nnx.jit
def next_token(model, enc, buf, t):
    return model.decode(buf, enc)[:, t].argmax(-1)

def reverse(model, src):
    """Greedy decoding: the encoder runs once, the decoder once per token."""
    model.eval()
    enc = model.encoder(src)
    buf = jnp.full((len(src), T + 1), BOS)
    for t in range(T):
        buf = buf.at[:, t + 1].set(next_token(model, enc, buf, t))
    return buf[:, 1:]

src, _, tgt = sample_batch(1000, d2l.get_key())
pred = reverse(seq2seq, src)
print(f'exact match on 1000 fresh strings: '
      f'{(pred == tgt).all(-1).mean():.3f}')
print(f'source {to_str(src[0])!r} -> predicted {to_str(pred[0])!r}')
```

### 解读交叉注意力对齐
:label:`subsec_reading-alignment`

在字符串反转中，目标第 $t$ 步输出源词元 $T - 1 - t$。那么交叉注意力权重矩阵是否因此必须集中在反对角线 $(t, T - 1 - t)$ 上？让我们把训练好的 `EncoderDecoder`（一个编码器块、一个解码器块，`with` 即带编码器自注意力）与一个其余完全相同、但编码器不含任何块而只有其嵌入的模型（`without`，因此编码器位置 $j$ 只能携带源词元 $j$ 的信息）作比较：

```{.python .input #encoders-decoders-reading-the-alignment-1}
%%tab pytorch
def reversal_model(self_attention=True):
    model = EncoderDecoder(V + 1).to(device)
    if not self_attention:  # the encoder keeps embeddings and positions
        model.encoder = TransformerEncoder(V + 1, num_blks=0).to(device)
    train_reversal(model)
    return model

def alignment(model):
    """Exact match on 1000 fresh strings; the head-averaged cross-attention
    of 256 strings, and how often its largest weight in a row falls on the
    true source position."""
    src, _, tgt = sample_batch(1000, device)
    match = (reverse(model, src) == tgt).all(-1).float().mean()
    with torch.no_grad():
        src, dec_in, _ = sample_batch(256, device)
        model(src, dec_in)
    maps = model.blks[0].cross_attention.attention_weights.mean(1)
    want = torch.arange(T - 1, -1, -1, device=device)  # row t: column T-1-t
    return match, (maps.argmax(-1) == want).float().mean(), maps[0].cpu()
```

```{.python .input #encoders-decoders-reading-the-alignment-1}
%%tab jax
def reversal_model(self_attention=True):
    model = EncoderDecoder(V + 1, rngs=nnx.Rngs(d2l.get_key()))
    if not self_attention:  # the encoder keeps embeddings and positions
        model.encoder = TransformerEncoder(V + 1, num_blks=0,
                                           rngs=nnx.Rngs(d2l.get_key()))
    train_reversal(model)
    return model

def alignment(model):
    """Exact match on 1000 fresh strings; the head-averaged cross-attention
    of 256 strings, and how often its largest weight in a row falls on the
    true source position."""
    src, _, tgt = sample_batch(1000, d2l.get_key())
    match = (reverse(model, src) == tgt).all(-1).mean()
    src, dec_in, _ = sample_batch(256, d2l.get_key())
    model(src, dec_in)
    maps = model.blks[0].cross_attention.attention_weights.mean(1)
    want = jnp.arange(T - 1, -1, -1)  # row t: column T-1-t
    return match, (maps.argmax(-1) == want).mean(), maps[0]
```

对 `with`（带编码器自注意力）与 `without`（不带编码器自注意力）各运行六个独立随机种子，并画出每组中反对角线对齐程度最低的那张交叉注意力热图，从而把直接的位置查找与多层路由对比起来：

```{.python .input #encoders-decoders-reading-the-alignment}
%%tab pytorch, jax
encoders = {'with': [seq2seq] + [reversal_model() for _ in range(5)],
            'without': [reversal_model(False) for _ in range(6)]}
maps, titles = [], []
for name, models in encoders.items():
    runs = [alignment(m) for m in models]
    print(f'encoder {name} self-attention, six runs')
    print('  exact match:', ' '.join(f'{m:.3f}' for m, _, _ in runs))
    print('  rows on the true source position:',
          ' '.join(f'{100 * h:.0f}%' for _, h, _ in runs))
    _, hit, least = min(runs, key=lambda run: run[1])  # the least aligned
    maps.append(least)
    titles.append(f'{name}: {100 * hit:.0f}% of rows')
d2l.show_heatmaps(d2l.stack(maps)[None], xlabel='source position',
                  ylabel='target position', titles=titles, figsize=(6, 3),
                  cmap='Blues')
```

当编码器不含自注意力时（`without`），交叉注意力*必须*直接看向反对角线 $(t, T - 1 - t)$ 才能取回源词元 $T - 1 - t$。当编码器包含双向自注意力时（`with`），编码器各层可以在交叉注意力读取 $\mathbf{H}_{\textrm{enc}}$ 之前就已跨位置路由或重组源信息——这正是一个经典的提醒 :cite:`Jain.Wallace.2019`：多层网络中的原始注意力权重反映的是层间路由，而非直接的词元到词元归因图。

## 作为接口的交叉注意力：固定大小的隐瓶颈

因为交叉注意力只要求查询 $\mathbf{Q} \in \mathbb{R}^{B \times M \times d}$ 与键--值 $\mathbf{K}, \mathbf{V} \in \mathbb{R}^{B \times N \times d}$ 共享特征宽度 $d$，它就能把内部处理长度 $M$ 与原始输入长度 $N$ 解耦（:numref:`fig_latent-bottleneck`）。

![一个隐瓶颈，输入长度为 $N$、$M$ 个学习得到的隐变量、宽度为 $d$、$L$ 个隐块。每个隐变量读取每个输入（阴影带）；其中一个隐变量的读取被完整画出。一次交叉注意力读取的混合代价为 $O(MNd)$；随后每个隐自注意力层的混合代价为 $O(M^2d)$，整个堆栈为 $O(LM^2d)$。这些项固定批大小、头数与宽度，并省略了投影与前馈网络。](../img/mdl-transformers-latent-bottleneck.svg)
:label:`fig_latent-bottleneck`

在 **Perceiver** :cite:`Jaegle.Gimeno.Brock.ea.2021`（以及多模态视觉--语言重采样器 :cite:`alayrac2022flamingo`）中，一个包含 $M \ll N$ 个隐查询向量 $\mathbf{Z}_0 \in \mathbb{R}^{M \times d}$ 的学习阵列，以 $O(M N d)$ 次运算对一个 $N$ 词元输入 $\mathbf{X} \in \mathbb{R}^{B \times N \times d}$ 做交叉注意力，随后 $L$ 个自注意力块以 $O(L M^2 d)$ 次运算处理长度为 $M$ 的紧凑隐阵列，而非 $O(L N^2 d)$：

```{.python .input #encoders-decoders-queries-need-not-come-from-a-sequence}
%%tab pytorch
class PerceiverEncoder(nn.Module):
    """M learned latents cross-attend into the input, then process among
    themselves."""
    def __init__(self, num_latents, num_hiddens, num_heads=4, num_blks=2):
        super().__init__()
        self.latents = nn.Parameter(
            0.02 * torch.randn(num_latents, num_hiddens))
        self.norm_q = nn.RMSNorm(num_hiddens, eps=1e-5)
        self.cross_attention = d2l.MultiHeadAttention(num_hiddens, num_heads)
        self.blks = nn.ModuleList([
            d2l.TransformerBlock(num_hiddens, num_heads)
            for _ in range(num_blks)])
        self.norm = nn.RMSNorm(num_hiddens, eps=1e-5)

    def forward(self, X):
        Z = self.latents.expand(X.shape[0], -1, -1)
        Z = Z + self.cross_attention(self.norm_q(Z), X, X)  # O(MN)
        for blk in self.blks:
            Z = blk(Z)                                       # O(M^2)
        return self.norm(Z)
```

```{.python .input #encoders-decoders-queries-need-not-come-from-a-sequence}
%%tab jax
class PerceiverEncoder(nnx.Module):
    """M learned latents cross-attend into the input, then process among
    themselves."""
    def __init__(self, num_latents, num_hiddens, num_heads=4, num_blks=2,
                 *, rngs):
        self.latents = nnx.Param(
            0.02 * jax.random.normal(rngs.params(),
                                     (num_latents, num_hiddens)))
        self.norm_q = nnx.RMSNorm(num_hiddens, epsilon=1e-5, rngs=rngs)
        self.cross_attention = d2l.MultiHeadAttention(num_hiddens, num_heads,
                                                      rngs=rngs)
        self.blks = nnx.List([
            d2l.TransformerBlock(num_hiddens, num_heads, rngs=rngs)
            for _ in range(num_blks)])
        self.norm = nnx.RMSNorm(num_hiddens, epsilon=1e-5, rngs=rngs)

    def __call__(self, X):
        Z = jnp.broadcast_to(self.latents[...],
                             (X.shape[0],) + self.latents.shape)
        Z = Z + self.cross_attention(self.norm_q(Z), X, X)  # O(MN)
        for blk in self.blks:
            Z = blk(Z)                                       # O(M^2)
        return self.norm(Z)
```

## 在三种接线之间做选择
:label:`subsec_encdec-choosing`

* **仅编码器（`is_causal=False`）** 在单次前向中赋予每个词元完整的双向上下文，使其成为稠密文本嵌入、重排序、词元分类以及非自回归视觉骨干的标准主干（:numref:`sec_vision-transformer`）。
* **仅解码器（`is_causal=True`）** 通过下一词元预测在 $100\%$ 的序列词元上训练（相比之下 MLM 只有 $15\%$），并在单一的参数堆栈与 KV 缓存中统一处理提示与生成的续写（:numref:`sec_kv-cache`），使其成为通用语言模型的主导架构。
* **编码器--解码器（带交叉注意力）** 在输入与输出具有不同模态或长度时大放异彩——例如 Whisper :cite:`radford2023whisper` 中从语音频谱图到文本，或把高分辨率的视觉/传感阵列经固定大小的隐交叉注意力接口压缩（:numref:`fig_latent-bottleneck`）。

## 小结

同一个 `TransformerBlock` 可以接成**双向编码器**（`is_causal=False`）、**因果解码器**（`is_causal=True`），或**交叉注意力的编码器--解码器**（:numref:`fig_three-wirings`）。因为无掩码的自注意力会让每个位置在下一词元预测下读到自己的目标，双向编码器改用**掩码语言建模（MLM）**训练（:eqref:`eq_mlm`），从而在窗口上产生一条对称的 U 形 `loss_by_position` 曲线。在**编码器--解码器**中，每个 `DecoderBlock` 把因果的目标自注意力与**交叉注意力**（解码器查询关注编码器键和值）以及逐位置 FFN 交错起来，于是编码器在源上运行一次，而解码器逐步自回归推进。更一般地，用 $M \ll N$ 个学习查询向量做交叉注意力（`PerceiverEncoder`）能在 $O(M N d + L M^2 d)$ 时间内把 $N$ 词元输入压缩为一个 $M$ 词元的隐瓶颈（:numref:`fig_latent-bottleneck`）。

## Exercises

1. **BERT 的 80 / 10 / 10 掩码策略。** `mask_tokens` 把每个被选中的位置（$15\%$ 的字节）替换为 `<mask>`。因为 `<mask>` 在微调或推断时从不出现，:citet:`Devlin.Chang.Lee.ea.2018` 以 $80\%$ 的概率把选中的词元替换为 `<mask>`、以 $10\%$ 的概率替换为词表中均匀随机抽取的词元、并以 $10\%$ 的概率保持原词元不变。在 `mask_tokens` 中实现这个 80 / 10 / 10 规则，并解释为什么保留 $10\%$ 不掩码、$10\%$ 随机，会迫使编码器在*未掩码*词元上——而不仅在 `<mask>` 词元上——也维持准确的表示。
   :exlabel:`ex_encdec-masking-recipe`

2. **对不齐的序列到序列批次上的填充掩码。** 当一个批次包含长度为 $(s_1, \dots, s_B) \le S$ 的变长源字符串和长度为 $(t_1, \dots, t_B) \le T_{\textrm{dec}}$ 的目标字符串时，需要三个布尔掩码：(a) 一个 $(B, 1, S, S)$ 的编码器填充掩码，(b) 一个 $(B, 1, T_{\textrm{dec}}, T_{\textrm{dec}})$ 的解码器因果加填充掩码，以及 (c) 一个 $(B, 1, T_{\textrm{dec}}, S)$ 的矩形交叉注意力源填充掩码。编写一个辅助函数 `make_seq2seq_masks(src_len, tgt_len, S, T_dec)` 构造这三个掩码，并验证在 `EncoderDecoder` 中向 `src` 追加填充词元不会改变未填充位置的解码器 logits。
   :exlabel:`ex_encdec-padding`

3. **改变 MLM 的掩码比例 $p$。** 在掩码比例 $p \in \{0.05, 0.15, 0.30, 0.50\}$ 下把 `MaskedLM` 训练 2,000 步，并在同一个 $p = 0.15$ 的验证集 `masked.val_dataloader()` 上评估全部四个模型。$p$ 如何在每批的监督梯度信号数量与每个掩码周围可用的未损坏上下文量之间做权衡？

4. **因果模型与双向模型中的时间正向与反向。** 因果语言模型从左到右处理文本（$x_1 \to x_n$）。把 `WikiText103` 中的每个字节窗口反转，使因果模型从右到左预测（$x_n \to x_1$），训练 1,000 步，并把它的平均逐字节验证损失与 `loss_by_position` 曲线，同从左到右的因果模型以及双向 `MaskedLM` 作比较。为什么总联合对数似然 $\sum_{t=1}^n \log P(x_t \mid \textrm{past})$ 在理论上对时间反转不变？双向模型又在何处相对两个单向方向都获得了优势？
   :exlabel:`ex_encdec-times-arrow`

5. **内容寻址与位置寻址的交叉注意力对齐。** 在我们的字符串反转实验中，随机字符串中的每个字母都可能重复，因此需要位置来区分重复字母。修改 `sample_batch`，使每个长度为 12 的字符串是 12 个*互不相同*字母的随机排列，并在编码器前向中移除位置项后训练 `EncoderDecoder`。为什么即使 12 个字母全不相同，一个不含位置嵌入的 1 层编码器在字符串反转上仍然失败，而一个排序任务（按字母顺序 `a..p` 输出输入字母）却能在编码器完全没有位置嵌入的情况下成功？
   :exlabel:`ex_encdec-depth-heads`

6. **用于序列到序列反转的 Perceiver IO。** Perceiver IO :cite:`Jaegle.Borgeaud.Alayrac.ea.2022` 把一个 `PerceiverEncoder`（$M$ 个学习隐查询关注 $N$ 词元输入）与一个交叉注意力**解码器**配对，其中 $N_{\textrm{out}}$ 个目标位置嵌入 $\mathbf{Q}_{\textrm{out}} \in \mathbb{R}^{N_{\textrm{out}} \times d}$ 对 $M$ 个隐向量 $\mathbf{Z}^{(L)} \in \mathbb{R}^{B \times M \times d}$ 做交叉注意力。构建一个 `PerceiverAutoencoder`，把一个 12 字母的字符串编码为 $M \in \{2, 4, 8, 12\}$ 个隐变量（$d = 128$），并在一次并行的交叉注意力读取中解码出反转后的字符串。反转准确率如何随瓶颈大小 $M$ 变化？
   :exlabel:`ex_encdec-perceiver-reversal`

[Discussions](https://d2l.discourse.group/t/36777)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §11.4]{.kicker}

双向编码器、编码器--解码器与交叉注意力<br>**三种块接线 · 掩码语言建模 · 序列到序列交叉注意力 · Perceiver 隐瓶颈**
:::
:::

::: {.slide title="当输入完整已知时，因果掩码为何有害"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **完形消歧：** 在 `Homarus gammarus, known as _he European lobster` 中，左前缀 `known as ` 允许数百种补全，而右侧上下文 `he European` 则唯一地把缺失字节锁定为 `t`（$96\text{--}97\%$ 概率）。
- **双侧上下文增益：** 在 WikiText-103 字节窗口上，重建被掩码字节从单侧窗口边界的 **$\sim 2.4\text{ nats}$** 降至双侧内部的 **$\approx 1.55\text{ nats}$**。
:::

::: {.col .fig .big}
@fig:ch11-tf-enc-bidirectional-cloze
:::
:::
:::

::: {.slide title="一个 Transformer 块，三种经典接线"}
[架构分类]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 仅编码器（`is_causal=False`）：** 在单次双向传播中，每个词元关注所有词元，贯穿全部 $L$ 层（BERT、RoBERTa、ViT）。
- **2. 仅解码器（`is_causal=True`）：** 每个词元只关注位置 $j \le i$，在单一同构堆栈中处理提示读取与生成（GPT、Llama 3、Qwen3）。
- **3. 编码器--解码器：** 双向编码器把源 $\mathbf{X}_{\text{src}} \to \mathbf{H}_{\text{enc}}$，因果解码器则经**交叉注意力**读取 $\mathbf{H}_{\text{enc}}$ 生成 $\mathbf{Y}_{\text{tgt}}$（2017 Transformer、T5、Whisper）。
:::

::: {.col .fig}
@fig:mdl-transformers-three-wirings
:::
:::
:::

::: {.slide title="双向编码器去掉因果掩码" only="pytorch"}
[编码器实现]{.kicker}

把 `d2l.TransformerBlock` 中的三角掩码移除，就把因果堆栈变成了 `TransformerEncoder`，把一个 $(B, n)$ 的词元 ID 批次映射为 $\mathbb{R}^{B \times n \times d}$ 中的双向上下文表示：

```{.python #encoders-decoders-exercises-1}
def forward(self, X, mask=None):          # X: (batch, n) token ids
    H = self.token_emb(X) + self.pos_emb(
        torch.arange(X.shape[1], device=X.device))
    for blk in self.blks:                 # Pre-norm d2l.TransformerBlock stack
        H = blk(H, mask)                  # mask=None -> all tokens attend to all
    return self.norm(H)                   # (batch, n, d) bidirectional embeddings
```

::: {.d2l-note}
每个输出向量 $\mathbf{h}_i^{(L)} \in \mathbb{R}^d$ 都从位置 $i$ 的视角概括整个序列；对位置做池化（均值池化或读取索引 0）就能为每篇文档产出一个固定宽度的嵌入。
:::
:::

::: {.slide title="双向编码器去掉因果掩码" only="jax"}
[编码器实现]{.kicker}

把 `d2l.TransformerBlock` 中的三角掩码移除，就把因果堆栈变成了 `TransformerEncoder`，把一个 $(B, n)$ 的词元 ID 批次映射为 $\mathbb{R}^{B \times n \times d}$ 中的双向上下文表示：

```{.python #encoders-decoders-exercises-2}
def __call__(self, X, mask=None):         # X: (batch, n) token ids
    H = self.token_emb(X) + self.pos_emb(jnp.arange(X.shape[1]))
    for blk in self.blks:                 # Pre-norm d2l.TransformerBlock stack
        H = blk(H, mask)                  # mask=None -> all tokens attend to all
    return self.norm(H)                   # (batch, n, d) bidirectional embeddings
```

::: {.d2l-note}
每个输出向量 $\mathbf{h}_i^{(L)} \in \mathbb{R}^d$ 都从位置 $i$ 的视角概括整个序列；对位置做池化（均值池化或读取索引 0）就能为每篇文档产出一个固定宽度的嵌入。
:::
:::

::: {.slide title="陷阱：为什么编码器不能用下一词元损失训练"}
[信息泄漏风险]{.kicker}

::: {.cols .vc}
::: {.col}
- **第 1 层直接泄漏：** 查询 $t$ 直接关注键 $t+1$，把目标嵌入 $\mathbf{e}_{x_{t+1}}$ 复制进 $\mathbf{h}_t^{(1)}$。
- **第 2 层多跳泄漏：** 即使 $(t, t+1)$ 被掩码，第 2 层的查询 $t$ 仍会关注位置 $t+2$（或 $t-1$），而该位置在第 1 层已经读过 $x_{t+1}$。
- **规则：** 任何目标词元 $x_i$（$i \in \mathcal{M}$）都必须在第 1 层之前于输入中被 `<mask>` 替换。
:::

::: {.col .fig .big}
@fig:ch11-tf-enc-multihop-leakage
:::
:::
:::

::: {.slide title="掩码语言建模（MLM）"}
[双向预训练]{.kicker}

由 BERT**（Devlin 等人（2018）引入，**掩码语言建模** 采样一组随机位置子集 $\mathcal{M} \subset \{1, \dots, n\}$（概率为 $p = 0.15$），在 $\tilde{\mathbf{x}}$ 中把每个 $x_i$（$i \in \mathcal{M}$）替换为专用的 `<mask>` 词元 ID，并*仅*在掩码子集 $\mathcal{M}$ 上计算交叉熵：

$$\mathcal{L}_{\mathrm{MLM}}(\boldsymbol{\theta}) = -\frac{1}{|\mathcal{M}|} \sum_{i \in \mathcal{M}} \log P_{\boldsymbol{\theta}}(x_i \mid \tilde{\mathbf{x}})$$

@!encoders-decoders-the-masked-token-objective

- **标签屏蔽（`-100`）：** 未掩码位置（$i \notin \mathcal{M}$，$85\%$ 的词元）接收目标标签 `-100`，使其只贡献上下文，而不给损失添加平凡的复制项。
- **样本效率的权衡：** 每个训练窗口只监督其 $15\%$ 的词元（在 $64$ 个字节中约 $10$ 个），相比之下因果 GPT 监督 $100\%$ 的词元。
:::

::: {.slide title="窗口位置上的 U 形损失曲线"}
[双侧上下文的价值]{.kicker}

在窗口位置 $t \in \{0, \dots, 63\}$ 上评估我们训练好的 4 块字节级 `MaskedLM`，与因果模型单调下降的曲线形成鲜明对比：

@!encoders-decoders-what-the-second-side-is-worth-1

- **对称的浴缸（U 形）轮廓：** 内部位置（$t \in [16, 47]$）同时享有左右上下文，取得一条平坦的均值损失 **$\approx 1.55\text{ nats/byte}$**（约 $53\%$ 的精确字节准确率）。
- **$t = 0$ 与 $t = 63$ 处的边缘惩罚：** 在上下文一侧被截断的两个窗口边界处，损失跃升至 **$2.36\text{--}2.44\text{ nats/byte}$**——量化了拥有上下文另一侧带来的 $\sim 0.85\text{-nat}$ 优势。
:::

::: {.slide title="右侧上下文如何消解有歧义的缺口"}
[定性探测]{.kicker}

::: {.cols .vc}
::: {.col}
- 在 `'Homarus gammarus , known as the European lobster'` 中掩码单个字节，展示了双向注意力如何融合左右两侧的拼写约束：
- 在位置 28（`known as _he European`），编码器把 $96\text{--}97\%$ 的概率赋予 `'t'`；在位置 22（`kno_n as`），它把 $47\text{--}66\%$ 的概率赋予 `'w'`。
:::

::: {.col .fig}
@fig:ch11-tf-enc-bathtub-curve
:::
:::
:::

::: {.slide title="右侧上下文如何消解有歧义的缺口（续）"}
[定性探测]{.kicker}

该探针逐个掩码字节，并打印编码器对它的前三个猜测：

@encoders-decoders-what-the-second-side-is-worth-2
:::

::: {.slide title="序列到序列对齐：字符串反转"}
[编码器–解码器基准]{.kicker}

::: {.cols .vc}
::: {.col}
- **教师强制的解码器输入（`dec_in`）：** 前置 `<bos>`（`id = 16`），并把反转后的目标右移一格：`dec_in` $= (\texttt{<bos>}, x_T, \dots, x_2)$ 预测 `tgt` $= (x_T, \dots, x_1)$。
- **精确的真值对齐：** 要发出目标位置 $t$，解码器必须沿**反对角线** $(t, T - 1 - t)$ 取回位置 $T - 1 - t$ 处的源词元（即 $x_{T - t}$）。
:::

::: {.col .fig}
@fig:ch11-tf-enc-string-reversal
:::
:::
:::

::: {.slide title="序列到序列对齐：字符串反转（续）"}
[编码器–解码器基准]{.kicker}

采样一个批次会构造出源、作为目标反转串，以及移位后的解码器输入：

@encoders-decoders-a-task-whose-alignment-we-know
:::

::: {.slide title="解码器块：增加一个交叉注意力子层"}
[解码器模块解剖]{.kicker}

::: {.cols .vc}
::: {.col}
- 每个 `DecoderBlock` 对目标流 $\mathbf{X} \in \mathbb{R}^{B \times T_{\text{dec}} \times d}$（给定编码源 $\mathbf{H}_{\text{enc}} \in \mathbb{R}^{B \times T_{\text{src}} \times d}$）包含**三个**预范数残差子层：
  $$\mathbf{U} = \mathbf{X} + \mathrm{SelfAttn}_{\mathrm{causal}}(\mathrm{Norm}_1(\mathbf{X}))$$
  $$\mathbf{V} = \mathbf{U} + \mathrm{CrossAttn}(\mathrm{Norm}_2(\mathbf{U}), \mathbf{H}_{\mathrm{enc}}, \mathbf{H}_{\mathrm{enc}})$$
  $$\mathbf{Y} = \mathbf{V} + \mathrm{FFN}(\mathrm{Norm}_3(\mathbf{V}))$$
:::

::: {.col .fig}
@fig:ch11-tf-enc-decoder-block
:::
:::
:::

::: {.slide title="在代码中实现 DecoderBlock" only="pytorch"}
[实现]{.kicker}

注意 `self_attention` 对目标前缀施加因果掩码，而 `cross_attention` 则关注整个编码源 `enc`（仅使用可选的源填充 `cross_mask`）：

```{.python #encoders-decoders-exercises-3}
def forward(self, X, enc, mask=None, cross_mask=None):
    if mask is None:                      # Causal mask for target self-attention
        mask = d2l.causal_mask(X.shape[1], device=X.device)
    Y = self.norm1(X)
    X = X + self.self_attention(Y, Y, Y, mask)
    X = X + self.cross_attention(self.norm2(X), enc, enc, cross_mask)
    return X + self.ffn(self.norm3(X))
```

::: {.d2l-note}
自回归推断期间，`enc = self.encoder(src)` 及其交叉注意力的键--值投影只依赖源序列，因此可以**每个提示计算一次**并缓存（我们的 `reverse` 为了简便每步都重算；只有编码器只运行一次）。
:::
:::

::: {.slide title="在代码中实现 DecoderBlock" only="jax"}
[实现]{.kicker}

注意 `self_attention` 对目标前缀施加因果掩码，而 `cross_attention` 则关注整个编码源 `enc`（仅使用可选的源填充 `cross_mask`）：

```{.python #encoders-decoders-exercises-4}
def __call__(self, X, enc, mask=None, cross_mask=None):
    if mask is None:                      # Causal mask for target self-attention
        mask = d2l.causal_mask(X.shape[1])
    Y = self.norm1(X)
    X = X + self.self_attention(Y, Y, Y, mask)
    X = X + self.cross_attention(self.norm2(X), enc, enc, cross_mask)
    return X + self.ffn(self.norm3(X))
```

::: {.d2l-note}
自回归推断期间，`enc = self.encoder(src)` 及其交叉注意力的键--值投影只依赖源序列，因此可以**每个提示计算一次**并缓存（我们的 `reverse` 为了简便每步都重算；只有编码器只运行一次）。
:::
:::

::: {.slide title="字符串反转上的训练与贪心解码"}
[端到端 Seq2Seq]{.kicker}

在新鲜的 $128$ 条随机字符串批次上训练一个单块 `EncoderDecoder`，把交叉熵在 $300$ 步内从 $\ln 16 \approx 2.77\text{ nats}$ 降到 $0.002\text{ nats}$，在 $1{,}000$ 条未见过的测试字符串上取得 $100\%$ 的精确字符串匹配：

@!encoders-decoders-training-and-decoding-1

@!encoders-decoders-training-and-decoding-2
:::

::: {.slide title="三个注意力层中掩码的叠加"}
[掩码规则]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 编码器自注意力（$(S \times S)$）：** 源填充掩码（$j < s_b$）。
- **2. 解码器自注意力（$(T_{\text{dec}} \times T_{\text{dec}})$）：** 因果下三角 $\land$ 目标填充掩码。
- **3. 交叉注意力（$(T_{\text{dec}} \times S)$）：** 仅源填充掩码——切勿对交叉注意力施加因果掩码，因为目标词元 $t = 0$ 必须立即读取源词元 $S - 1$。
:::

::: {.col .fig .big}
@fig:ch11-tf-enc-three-masks
:::
:::
:::

::: {.slide title="陷阱：交叉注意力权重能展示归因吗？"}
[可解释性陷阱]{.kicker}

::: {.cols .vc}
::: {.col}
- **不含编码器自注意力（`without`，右侧热图）：** 编码器槽 $j$ 只持有词元 $x_j$，因此交叉注意力被迫落在精确的反对角线 $(t, T-1-t)$ 上（$100\%$ 的行）。
- **带编码器自注意力（`with`，左侧热图）：** 两个模型都达到 $99.9\text{--}100\%$ 的反转准确率，但交叉注意力只在 $15\%\text{--}17\%$ 的行上落在反对角线上，因为编码器的自注意力层已经可以跨位置置换或折叠词元。
:::

::: {.col .fig}
@!encoders-decoders-reading-the-alignment
:::
:::
:::

::: {.slide title="交叉注意力作为固定大小的隐瓶颈"}
[Perceiver 架构]{.kicker}

::: {.cols .vc}
::: {.col}
- **把计算与输入长度 $N$ 解耦：** 在 `CrossAttn` 中，输出序列长度等于**查询 $M$** 的个数，而非**键/值 $N$** 的个数。
- **Perceiver（Jaegle 等人，2021）：** 用 $M \ll N$ 个学习的隐查询向量 $\mathbf{Z}_0 \in \mathbb{R}^{M \times d}$ 以 **$O(M N d)$** 时间对一个 $N$ 词元输入做交叉注意力，再在缩短的隐阵列上运行 $L$ 个自注意力块，耗时 **$O(L M^2 d)$**——消除了 $O(L N^2 d)$ 的瓶颈。
:::

::: {.col .fig}
@fig:mdl-transformers-latent-bottleneck
:::
:::
:::

::: {.slide title="用十行代码实现 PerceiverEncoder" only="pytorch"}
[隐瓶颈代码]{.kicker}

::: {.cols .vc}
::: {.col}
```{.python #encoders-decoders-exercises-5}
def forward(self, X):
    Z = self.latents.expand(X.shape[0], -1, -1)
    Z = Z + self.cross_attention(
        self.norm_q(Z), X, X)   # O(M * N) read
    for blk in self.blks:
        Z = blk(Z)              # O(M^2) blocks
    return self.norm(Z)
```
:::

::: {.col .fig}
@fig:ch11-tf-enc-perceiver-flow
:::
:::
:::

::: {.slide title="用十行代码实现 PerceiverEncoder" only="jax"}
[隐瓶颈代码]{.kicker}

::: {.cols .vc}
::: {.col}
```{.python #encoders-decoders-exercises-6}
def __call__(self, X):
    Z = jnp.broadcast_to(self.latents[...],
        (X.shape[0],) + self.latents.shape)
    Z = Z + self.cross_attention(
        self.norm_q(Z), X, X)   # O(M * N) read
    for blk in self.blks:
        Z = blk(Z)              # O(M^2) blocks
    return self.norm(Z)
```
:::

::: {.col .fig}
@fig:ch11-tf-enc-perceiver-flow
:::
:::
:::

::: {.slide title="在现代系统中于三种接线之间做选择"}
[架构决策指南]{.kicker}

::: {.cols .vc}
::: {.col}
- **仅编码器：** 单次并行前向即给出完整的双侧上下文（嵌入、重排序器、ViT）。
- **仅解码器：** 以单一统一堆栈和 KV 缓存，每次前向给 $100\%$ 的词元打分（通用 LLM、代码、对话）。
- **编码器--解码器：** 把长源信号编码一次，再经交叉注意力解码出紧凑目标（Whisper 语音转文本、Perceiver 重采样器）。
:::

::: {.col .fig .big}
@fig:ch11-tf-enc-wiring-decision
:::
:::
:::

::: {.slide title="概念检查：掩码、复杂度与接线选择"}
[检验你的理解]{.kicker}

逐一推演这三个架构问题：

1. **Perceiver 的分数计数：** 设一个音频或图像阵列有 $N = 8{,}192$ 个词元，且一个 `PerceiverEncoder` 使用 $M = 64$ 个学习隐变量和 $L = 6$ 个隐自注意力块。把 Perceiver 与一个 6 层全自注意力编码器相比，每头的注意力分数对数各是多少？
2. **交叉注意力缓存：** 在从长度为 $T_{\text{src}} = 1{,}000$ 的编码源自回归解码 $T_{\text{dec}} = 100$ 个目标词元期间，交叉注意力的键和值投影 $\mathbf{H}_{\text{enc}}\mathbf{W}_k, \mathbf{H}_{\text{enc}}\mathbf{W}_v$ 被计算多少次？
3. **架构选择：** 你需要把 $50\text{ million}$ 条产品描述嵌入为 $768$ 维向量以做最近邻搜索。你会选哪种接线，为什么？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **全编码器：** $6 \times 8192^2 \approx \mathbf{4.03 \times 10^8}$ 个分数对/头。**Perceiver：** $64 \times 8192 + 6 \times 64^2 = 524{,}288 + 24{,}576 \approx \mathbf{5.49 \times 10^5}$ 个分数对/头（**少 $734\times$**）。
2. **一次**，如果在编码器完成后立即缓存，因为随着目标词元的生成 $\mathbf{H}_{\text{enc}}$ 从不改变（像我们的 `reverse` 那样的朴素循环则每步都重算）。
3. **仅编码器：** 每个词元都受益于完整的双向上下文，且每条描述都在单次并行前向中被嵌入，无需自回归解码循环。
:::
:::

::: {.slide title="小结：编码器、解码器与交叉注意力"}
[核心要点]{.kicker}

::: {.cols .vc}
::: {.col}
- **双向编码器 + MLM：** 无掩码的自注意力读取完整的左右上下文；把 $15\%$ 的词元替换为 `<mask>` 可防止目标泄漏。
- **交叉注意力：** 桥接分离的源与目标堆栈（$\mathbf{Q}$ 来自目标，$\mathbf{K}, \mathbf{V}$ 来自 $\mathbf{H}_{\text{enc}}$）。
- **Perceiver 隐瓶颈：** $M \ll N$ 个学习查询把注意力代价从 $O(L N^2 d)$ 降到 $O(M N d + L M^2 d)$。
:::

::: {.col .fig .big}
@fig:ch11-tf-enc-summary
:::
:::
:::
