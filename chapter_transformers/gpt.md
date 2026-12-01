# 仅解码器语言模型（GPT）
:label:`sec_gpt`

单个 `TransformerBlock`（:numref:`sec_transformer-block`）将一组 $d$ 维词元表示映射为同形状 $(B, T, d)$ 的序列。要将一层因果 Transformer 块堆叠成自回归的**生成式预训练 Transformer（GPT）** :cite:`Radford.Narasimhan.Salimans.ea.2018,Radford.Wu.Child.ea.2019,brown2020language`，我们在两个边界层之间包裹 $L$ 个块（:numref:`fig_gpt-stack`）：

1. **输入嵌入：** 词元嵌入表 $\mathbf{E} \in \mathbb{R}^{V \times d}$ 将离散词元 ID $x_1, \dots, x_T \in \{0, \dots, V-1\}$ 映射为 $\mathbb{R}^d$ 中的向量（当注意力内部不使用旋转位置嵌入时，可选择性地加上学习到的绝对位置嵌入 $\mathbf{P} \in \mathbb{R}^{T_{\max} \times d}$）。
2. **最终归一化与语言建模头：** 在 $L$ 层因果 `TransformerBlock` 之后，一个最终归一化层稳定残差流 $\mathbf{H}^{(L)}$，一个线性头将每个位置 $t$ 映射为下一词元对数几率 $\mathbf{Z} = \textrm{Norm}(\mathbf{H}^{(L)})\mathbf{E}^\top \in \mathbb{R}^{B \times T \times V}$，**绑定**输出投影权重到输入嵌入表 $\mathbf{E}$ :cite:`Press.Wolf.2017,Inan.Khosravi.Socher.2017`。

```{.python .input #gpt-a-gpt-from-scratch}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #gpt-a-gpt-from-scratch}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 从块到语言模型
:label:`subsec_gpt-blocks-to-lm`

![从底到顶的 GPT。表 $\mathbf{E}$ 将词元 ID 嵌入残差流；$L$ 层因果 `TransformerBlock` 从流中读取并写入；最终归一化与转置表 $\mathbf{E}^\top$ 将每个位置的向量转换为词表上的对数几率。此处展示的现代配置在每个注意力层内部通过 RoPE 旋转查询与键；GPT-2 则在底部一次性加上学习到的位置向量。](../img/mdl-transformers-gpt-stack.svg)
:label:`fig_gpt-stack`

在每个块内部，`CausalAttention` 融合查询、键、值投影，支持**分组查询注意力**（`num_kv_heads` $\le$ `num_heads`，:numref:`sec_multihead-attention`），可选择通过 **RoPE** 旋转查询与键（`rope=True`，:numref:`sec_positional-information`），并施加因果掩码，使位置 $t$ 只关注位置 $s \le t$：

```{.python .input #gpt-from-blocks-to-a-language-model-4}
%%tab pytorch
class CausalAttention(nn.Module):  #@save
    """Fused causal self-attention, optionally rotary; num_kv_heads <
    num_heads shares each key-value head across a group of queries."""
    def __init__(self, num_hiddens, num_heads, *, bias=False, rope=False,
                 num_kv_heads=None):
        super().__init__()
        self.num_heads, self.rope = num_heads, rope
        self.num_kv_heads = num_kv_heads or num_heads
        self.kv_hiddens = self.num_kv_heads * (num_hiddens // num_heads)
        self.W_qkv = nn.Linear(num_hiddens, num_hiddens + 2 * self.kv_hiddens,
                               bias=bias)
        self.W_o = nn.Linear(num_hiddens, num_hiddens, bias=bias)

    def qkv(self, X, offset=0, tables=None):
        """Queries, keys, and values of X, each (batch, heads, length, head
        width), at positions offset, offset + 1, ...; tables, if given, are
        the d2l.rope_tables of these positions."""
        B, T, D = X.shape
        q, k, v = self.W_qkv(X).split([D, self.kv_hiddens, self.kv_hiddens],
                                      -1)
        q = q.reshape(B, T, self.num_heads, -1).transpose(1, 2)
        k, v = (u.reshape(B, T, self.num_kv_heads, -1).transpose(1, 2)
                for u in (k, v))
        if self.rope:
            q, k = (d2l.rope(u, offset, tables=tables) for u in (q, k))
        return q, k, v

    def forward(self, X, keys=None, values=None, mask=None, tables=None):
        # Self-attention: X also serves as the keys and the values, and the
        # mask is causal, so a block's mask argument must stay None
        if mask is not None:
            raise ValueError('CausalAttention applies its own mask')
        q, k, v = self.qkv(X, tables=tables)
        Y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True,
            enable_gqa=self.num_kv_heads < self.num_heads)
        return self.W_o(Y.transpose(1, 2).flatten(2))  # (batch, length, d)
```

```{.python .input #gpt-from-blocks-to-a-language-model-4}
%%tab jax
class CausalAttention(nnx.Module):  #@save
    """Causal self-attention, optionally rotary; num_kv_heads < num_heads
    shares each key-value head across a group of queries."""
    def __init__(self, num_hiddens, num_heads, *, bias=False, rope=False,
                 num_kv_heads=None, rngs):
        self.num_heads, self.rope = num_heads, rope
        self.num_kv_heads = num_kv_heads or num_heads
        self.kv_hiddens = self.num_kv_heads * (num_hiddens // num_heads)
        self.W_qkv = d2l.Linear(num_hiddens,
                                num_hiddens + 2 * self.kv_hiddens,
                                use_bias=bias, rngs=rngs)
        self.W_o = d2l.Linear(num_hiddens, num_hiddens, use_bias=bias,
                              rngs=rngs)

    def qkv(self, X, offset=0, tables=None):
        """Queries, keys, and values of X, each (batch, heads, length, head
        width), at positions offset, offset + 1, ...; tables, if given, are
        the d2l.rope_tables of these positions."""
        B, T, D = X.shape
        q, k, v = jnp.split(self.W_qkv(X), [D, D + self.kv_hiddens], axis=-1)
        q = q.reshape(B, T, self.num_heads, -1).swapaxes(1, 2)
        k, v = (u.reshape(B, T, self.num_kv_heads, -1).swapaxes(1, 2)
                for u in (k, v))
        if self.rope:
            q, k = (d2l.rope(u, offset, tables=tables) for u in (q, k))
        return q, k, v

    @staticmethod
    @jax.checkpoint  # The backward pass recomputes the T x T weights
    def attend(q, k, v):
        """Causal attention of (batch, length, heads, head width) queries,
        keys, and values."""
        return jax.nn.dot_product_attention(q, k, v, is_causal=True)

    def __call__(self, X, keys=None, values=None, mask=None, tables=None):
        # Self-attention: X also serves as the keys and the values, and the
        # mask is causal, so a block's mask argument must stay None
        if mask is not None:
            raise ValueError('CausalAttention applies its own mask')
        q, k, v = self.qkv(X, tables=tables)
        Y = self.attend(*(u.swapaxes(1, 2) for u in (q, k, v)))
        return self.W_o(Y.reshape(*X.shape[:2], -1))  # (batch, length, d)
```

我们的 `GPT` 类堆叠 `num_blks` 个可配置的 `TransformerBlock` 模块（默认 `norm='rms'`、`act='swiglu'`、`pos='rope'`、`pre_norm=True`，同时支持 GPT-2 的 `norm='layer'`、`act='gelu'`、`pos='learned'`、`bias=True`），并将输出投影绑定到词元嵌入表 `token_emb`：

```{.python .input #gpt-from-blocks-to-a-language-model-1}
%%tab pytorch
class GPT(nn.Module):  #@save
    """Decoder-only transformer language model built from configurable
    blocks."""
    CausalAttention = CausalAttention  # A subclass may replace it

    def __init__(self, vocab_size, *, num_hiddens=256, num_heads=8,
                 num_blks=6, max_len=1024, pos='rope', norm='rms',
                 act='swiglu', pre_norm=True, bias=False, dropout=0,
                 num_kv_heads=None, ffn_factory=None):
        super().__init__()
        assert pos in ('rope', 'learned'), f'unknown pos: {pos!r}'
        self.pos, self.max_len, self.num_hiddens = pos, max_len, num_hiddens
        self.head_width = num_hiddens // num_heads
        self.token_emb = nn.Embedding(vocab_size, num_hiddens)
        nn.init.normal_(self.token_emb.weight, std=0.02)
        if pos == 'learned':
            self.pos_emb = nn.Embedding(max_len, num_hiddens)
            nn.init.normal_(self.pos_emb.weight, std=0.02)
        attn = lambda: self.CausalAttention(
            num_hiddens, num_heads, bias=bias, rope=pos == 'rope',
            num_kv_heads=num_kv_heads)
        self.blks = nn.ModuleList([
            d2l.TransformerBlock(num_hiddens, num_heads, dropout=dropout,
                                 norm=norm, act=act, pre_norm=pre_norm,
                                 bias=bias, attn_factory=attn,
                                 ffn_factory=ffn_factory)
            for _ in range(num_blks)])
        self.norm = (nn.RMSNorm if norm == 'rms'
                     else nn.LayerNorm)(num_hiddens, eps=1e-5)
        self.init_weights()

    def forward(self, X):                     # X: (batch, T) token ids
        H, tables = self.token_emb(X), None   # (batch, T, d)
        if self.pos == 'learned':
            H = H + self.pos_emb(torch.arange(X.shape[1], device=X.device))
        else:  # RoPE angles of positions 0, ..., T - 1, for every block
            tables = d2l.rope_tables(X.shape[1], self.head_width,
                                     device=X.device)
        for blk in self.blks:                 # L blocks, causal attention
            H = blk(H, tables=tables)
        return F.linear(self.norm(H), self.token_emb.weight)  # (batch, T, V)
```

```{.python .input #gpt-from-blocks-to-a-language-model-1}
%%tab jax
class GPT(nnx.Module):  #@save
    """Decoder-only transformer language model built from configurable
    blocks."""
    CausalAttention = CausalAttention  # A subclass may replace it

    def __init__(self, vocab_size, *, num_hiddens=256, num_heads=8,
                 num_blks=6, max_len=1024, pos='rope', norm='rms',
                 act='swiglu', pre_norm=True, bias=False, dropout=0,
                 num_kv_heads=None, ffn_factory=None, rngs):
        assert pos in ('rope', 'learned'), f'unknown pos: {pos!r}'
        self.pos, self.max_len, self.num_hiddens = pos, max_len, num_hiddens
        self.head_width = num_hiddens // num_heads
        init = nnx.initializers.normal(0.02)
        self.token_emb = d2l.Embed(vocab_size, num_hiddens,
                                   embedding_init=init, rngs=rngs)
        if pos == 'learned':
            self.pos_emb = nnx.Embed(max_len, num_hiddens,
                                     embedding_init=init, rngs=rngs)
        attn = lambda rngs: self.CausalAttention(
            num_hiddens, num_heads, bias=bias, rope=pos == 'rope',
            num_kv_heads=num_kv_heads, rngs=rngs)
        self.blks = nnx.List([
            d2l.TransformerBlock(num_hiddens, num_heads, dropout=dropout,
                                 norm=norm, act=act, pre_norm=pre_norm,
                                 bias=bias, attn_factory=attn,
                                 ffn_factory=ffn_factory, rngs=rngs)
            for _ in range(num_blks)])
        self.norm = (nnx.RMSNorm if norm == 'rms'
                     else nnx.LayerNorm)(num_hiddens, epsilon=1e-5, rngs=rngs)
        self.init_weights(rngs)

    def __call__(self, X):                    # X: (batch, T) token ids
        H, tables = self.token_emb(X), None   # (batch, T, d)
        if self.pos == 'learned':
            H = H + self.pos_emb(jnp.arange(X.shape[1]))
        else:  # RoPE angles of positions 0, ..., T - 1, for every block
            tables = d2l.rope_tables(X.shape[1], self.head_width)
        for blk in self.blks:                 # L blocks, causal attention
            H = blk(H, tables=tables)
        return self.token_emb.attend(self.norm(H))  # (batch, T, V), tied
```

遵循 GPT-2 :cite:`Radford.Wu.Child.ea.2019` 与 :numref:`subsec_signal-propagation`，`init_weights` 从 $\mathcal{N}(0, 0.02^2)$ 抽取线性层与嵌入权重，同时将每个块的两个残差输出投影（`attention.W_o` 与 `ffn.W_2`）按 $1 / \sqrt{2L}$ 缩放：

```{.python .input #gpt-from-blocks-to-a-language-model-5}
%%tab pytorch
@d2l.add_to_class(GPT)  #@save
def init_weights(self):
    """GPT-2's initialization of the linear layers: N(0, 0.02^2) weights and
    zero biases; W_o and W_2, which write to the stream, get std
    0.02 / sqrt(2L)."""
    L = len(self.blks)
    for name, m in self.named_modules():
        if isinstance(m, nn.Linear):
            std = 0.02 / (2 * L) ** 0.5 if name.endswith(
                ('W_o', 'W_2')) else 0.02
            nn.init.normal_(m.weight, std=std)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
```

```{.python .input #gpt-from-blocks-to-a-language-model-5}
%%tab jax
@d2l.add_to_class(GPT)  #@save
def init_weights(self, rngs):
    """GPT-2's initialization of the linear layers: N(0, 0.02^2) weights and
    zero biases; W_o and W_2, which write to the stream, get std
    0.02 / sqrt(2L)."""
    L = len(self.blks)
    for path, m in nnx.iter_graph(self):
        if isinstance(m, nnx.Linear):
            std = 0.02 / (2 * L) ** 0.5 if path[-1] in ('W_o', 'W_2') else 0.02
            m.kernel[...] = std * jax.random.normal(rngs.params(),
                                                    m.kernel.shape)
            if m.bias is not None:
                m.bias[...] = jnp.zeros(m.bias.shape)
```

## 在 WikiText-103 上训练字节级 GPT
:label:`subsec_gpt-training`

为使从零开始的实验自包含且不受分词器影响，我们直接在 **WikiText-103** :cite:`Merity.Xiong.Bradbury.ea.2016` 的原始 UTF-8 字节（$V = 256$）上训练，使用 $B = 64$ 个长度为 $T = 128$ 字节的窗口构成的迷你批（每步 $8{,}192$ 个词元）：

```{.python .input #gpt-training-the-model-1}
%%tab pytorch, jax
data = d2l.WikiText103(batch_size=64, num_steps=128)
print(f'{len(data.train) / 1e6:.0f}M training bytes, '
      f'{len(data.val) / 1e6:.2f}M validation bytes, '
      f'vocabulary of {len(data.vocab)}')
```

我们还定义了一个便捷构造函数 `gpt(...)`，构建一个全新初始化、准备训练的 `GPT`：

:begin_tab:`pytorch`
`gpt` 将模型移至 GPU，用 `torch.compile` 编译，并允许 fp32 矩阵乘法使用 tf32 张量核心。
:end_tab:

:begin_tab:`jax`
`gpt` 为每个模型从 `d2l.get_key()` 抽取全新的随机权重。
:end_tab:

```{.python .input #gpt-training-the-model-3}
%%tab pytorch
torch.set_float32_matmul_precision('high')  # fp32 matmuls may use tf32

def gpt(*args, **kwargs):  # A fresh model, on the GPU, compiled
    return torch.compile(GPT(*args, **kwargs).to(d2l.try_gpu()))
```

```{.python .input #gpt-training-the-model-3}
%%tab jax
def gpt(*args, **kwargs):  # Fresh random weights for every model
    return GPT(*args, **kwargs, rngs=nnx.Rngs(d2l.get_key()))
```

### 自回归目标
:label:`subsec_gpt-objective`

给定输入窗口 $\mathbf{x} = (x_1, \dots, x_T)$ 与平移后的目标窗口 $\mathbf{y} = (x_2, \dots, x_{T+1})$，因果掩码确保输出对数几率 $\mathbf{z}_t \in \mathbb{R}^V$ 的第 $t$ 行只依赖于 $(x_1, \dots, x_t)$。训练在所有 $T$ 个位置上并行地最小化平均交叉熵损失：

$$
\mathcal{L}(\boldsymbol{\theta}) = -\frac{1}{T}\sum_{t=1}^{T} \log \textrm{softmax}(\mathbf{z}_t)_{x_{t+1}}.
$$
:eqlabel:`eq_gpt-loss`

在初始化时，尚未学习任何内容，模型对每个字节赋予大致均匀的概率 $1/V$，因此初始交叉熵损失接近 $\ln V = \ln 256 \approx 5.55$ nats/byte。首先，我们查看一个平移后的输入--目标窗口对 `(X[0], Y[0])` 以及一个 $5 \times 5$ 的下三角因果掩码：

```{.python .input #gpt-the-objective}
%%tab pytorch, jax
start = data.train.tobytes().find(b'the European lobster')
X, Y = data.windows(data.train, [start])  # One window and its targets
print('X[0]:', repr(data.vocab.decode(X[0, :24].tolist())))
print('Y[0]:', repr(data.vocab.decode(Y[0, :24].tolist())))
print(np.asarray(d2l.causal_mask(5)).astype(int))
```

在验证迷你批上评估我们全新初始化的 6 块 `GPT`（$\approx 4.79\textrm{M}$ 参数），确认其未训练的交叉熵接近 $\ln 256 \approx 5.55$ nats/byte：

```{.python .input #gpt-from-blocks-to-a-language-model-2}
%%tab pytorch, jax
model = gpt(len(data.vocab), max_len=128)
loss = math.log(d2l.lm_perplexity(model, [next(data.val_dataloader())]))
print(f'{d2l.num_params(model) / 1e6:.2f}M parameters; loss before '
      f'training {loss:.2f} nats per byte, log 256 = {math.log(256):.2f}')
```

### 训练配方（`LMOptimizer`）

现代 LLM 预训练将 **AdamW**（:numref:`sec_adam`，默认使用标准动量参数 $\beta_1 = 0.9, \beta_2 = 0.999$，大 batch 训练时用 $\beta_2 = 0.95$）与**选择性权重衰减**（仅对 2D 线性投影矩阵施加权重衰减 $\lambda = 0.1$，豁免嵌入、偏置和 1D 归一化尺度）、**线性预热后接余弦学习率衰减**（:numref:`sec_scheduler`）以及**全局梯度范数裁剪**（$\|\nabla \mathcal{L}\|_2 \le 1.0$）配合使用：

```{.python .input #gpt-training-the-model-2}
%%tab pytorch
class LMOptimizer:  #@save
    """AdamW with weight decay on the weight matrices only, a linear warmup
    and a cosine decay of the learning rate, and gradient-norm clipping."""
    def __init__(self, model, lr, num_steps, warmup, weight_decay=0.1,
                 max_norm=1.0):
        named = list(model.named_parameters())
        # Embedding tables are named *emb* (token_emb, pos_emb) by convention
        decay = [p for n, p in named if p.ndim == 2 and 'emb' not in n]
        rest = [p for n, p in named if p.ndim != 2 or 'emb' in n]
        self.optimizer = torch.optim.AdamW(
            [{'params': decay, 'weight_decay': weight_decay},
             {'params': rest, 'weight_decay': 0.0}], lr=lr)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda t: d2l.cosine_warmup(t, num_steps, warmup))
        self.params, self.max_norm = decay + rest, max_norm

    def zero_grad(self):
        self.optimizer.zero_grad()

    def step(self):
        nn.utils.clip_grad_norm_(self.params, self.max_norm)
        self.optimizer.step()
        self.scheduler.step()
```

```{.python .input #gpt-training-the-model-2}
%%tab jax
def lm_decay_mask(params):  #@save
    """Decay the weight matrices; exempt embeddings, gains, and biases."""
    # Embedding tables are named *emb* (token_emb, pos_emb) by convention
    return jax.tree_util.tree_map_with_path(
        lambda path, p: p.ndim == 2 and 'emb' not in str(path), params)

@optax.inject_hyperparams  #@save
def lm_adamw(lr=0.0, num_steps=1, warmup=0, weight_decay=0.0, max_norm=1.0):
    """The transformation of LMOptimizer, with its hyperparameters as state."""
    schedule = lambda t: lr * d2l.cosine_warmup(t, num_steps, warmup)
    return optax.chain(
        optax.clip_by_global_norm(max_norm),
        optax.adamw(schedule, weight_decay=weight_decay, mask=lm_decay_mask))

class LMOptimizer(nnx.Optimizer):  #@save
    """AdamW with weight decay on the weight matrices only, a linear warmup
    and a cosine decay of the learning rate, and gradient-norm clipping."""
    tx = lm_adamw()  # Shared by all instances: the step compiles once
    def __init__(self, model, lr, num_steps, warmup, weight_decay=0.1,
                 max_norm=1.0):
        super().__init__(model, LMOptimizer.tx, wrt=nnx.Param)
        hyperparams = dict(lr=lr, num_steps=num_steps, warmup=warmup,
                           weight_decay=weight_decay, max_norm=max_norm)
        for name, value in hyperparams.items():
            self.opt_state.hyperparams[name][...] = value
```

训练我们的 6 块字节级 `GPT`（$d = 256, H = 8, L = 6$，$\approx 4.8\textrm{M}$ 参数）1,000 步（$\approx 8.2\textrm{M}$ 字节），使验证交叉熵远低于英文维基文本的经验一元熵（$3.17$ nats/byte）和经验二元熵（$2.45$ nats/byte）：

```{.python .input #gpt-training-the-modern-configuration}
%%tab pytorch, jax
model = gpt(len(data.vocab), max_len=128)
num_steps, every = 1000, 50
optimizer = LMOptimizer(model, lr=2e-3, num_steps=num_steps, warmup=100)
steps, train_curve, val_curve, timer = [], [], [], d2l.Timer()
for step in range(every, num_steps + 1, every):
    timer.start()
    losses = d2l.train_steps(model, data, optimizer, every)
    timer.stop()  # Training time only, without the validation passes
    steps.append(step)
    train_curve.append(sum(losses) / every)
    val_curve.append(math.log(d2l.lm_perplexity(model, data.val_dataloader())))
d2l.plot(steps, [train_curve, val_curve], 'step', 'loss (nats)',
         legend=['train', 'validation'], fmts=('-', '--'))
print(f'step {num_steps}: train {train_curve[-1]:.2f}, '
      f'validation {val_curve[-1]:.2f} nats per byte; '
      f'{timer.sum():.0f} s of training')
```

作为参考，我们直接由训练语料的前 $10\textrm{M}$ 字节计算经验一元和二元字节熵，以验证 6 块 Transformer 远远超出了局部字符统计：

```{.python .input #gpt-training-the-model-4}
%%tab pytorch, jax
text = data.train[:10**7].astype(np.int64)  # The first 10M training bytes
V = len(data.vocab)
unigram = np.bincount(text, minlength=V) / len(text)
pairs = np.bincount(text[:-1] * V + text[1:], minlength=V * V).reshape(V, V)
bigram = pairs / np.maximum(pairs.sum(1, keepdims=True), 1)
p = unigram[unigram > 0]
print(f'unigram {-(p * np.log(p)).sum():.2f}, '
      f'bigram {-np.log(bigram[text[:-1], text[1:]]).mean():.2f} '
      f'nats per byte')
```

## 控制性对比
:label:`subsec_gpt-comparisons`

### 运行间离散度与 FFN 激活（`SwiGLU` vs. `GELU`）
:label:`subsec_gpt-run-to-run`

为将真正的架构改进与随机种子噪声区分开，我们训练默认 `SwiGLU` 模型的三个独立种子，以及参数匹配的 `GELU` 模型（`act='gelu'`）的三个种子：

```{.python .input #gpt-run-to-run-spread}
%%tab pytorch, jax
def train_lm(model, data, lr=2e-3, num_steps=1000, warmup=100):
    """Train with the recipe of the main run; return milliseconds per step."""
    optimizer = LMOptimizer(model, lr=lr, num_steps=num_steps, warmup=warmup)
    # One untimed call of 50 steps warms up (JAX compiles), the rest is timed
    bench = d2l.Benchmark(lambda: d2l.train_steps(model, data, optimizer, 50),
                          warmup=1, repeats=num_steps // 50 - 1)
    return 1000 * bench.time / 50

runs = {'swiglu': [val_curve[-1]], 'gelu': []}  # The main run comes first
times = {'swiglu': [], 'gelu': []}  # Milliseconds per step
for act, repeats in (('swiglu', 2), ('gelu', 3)):
    for _ in range(repeats):
        net = gpt(len(data.vocab), act=act, max_len=128)
        times[act].append(train_lm(net, data))
        runs[act].append(math.log(d2l.lm_perplexity(net,
                                                    data.val_dataloader())))
    print(f'{act:>6} ({d2l.num_params(net):,} parameters): validation '
          + ', '.join(f'{v:.3f}' for v in runs[act])
          + f'; mean {np.mean(runs[act]):.3f}, range {np.ptp(runs[act]):.3f}')
```

不同随机种子之间的运行间变化仅为 $\sim 0.01$ nats/byte，而在相同的参数与 FLOP 预算下，`SwiGLU` 始终比 `GELU` 好约 $\sim 0.06$ nats/byte。

借助 `train_lm`，我们还可以测试 :numref:`sec_transformer-block` 中的另一个设计选择，即归一化的位置。在初始化时，:numref:`subsec_signal-propagation` 并未在 `init_weights` 所使用的权重尺度 $0.02$ 下发现后置归一化有任何问题：词元彼此保持分离，查询梯度得以存活。后置归一化是否也能同样好地*训练*则是另一个问题。我们用后置归一化块（`pre_norm=False`）训练同一模型三次：分别使用 500 步预热、主运行的 100 步预热以及不预热。三次的峰值学习率都与主运行相同：

```{.python .input #gpt-run-to-run-spread-and-ffn-activation-swiglu-vs-gelu-1}
%%tab pytorch, jax
for warmup in (500, 100, 0):  # Post-norm: long, pre-norm's, and no warmup
    net = gpt(len(data.vocab), pre_norm=False, max_len=128)
    train_lm(net, data, warmup=warmup)
    loss = math.log(d2l.lm_perplexity(net, data.val_dataloader()))
    print(f'post-norm, warmup {warmup:>3}: validation {loss:.3f}')
```

答案取决于预热。在将前置归一化模型训练到约 $1.34$ nats/byte 的 100 步预热下，后置归一化模型最终停在 $3.17$，不预热的运行也是如此。我们之前见过这个数字：它就是上面计算的一元熵，因此这两个模型只学会了每个字节出现的频率，对之前出现的字节一无所知。早期的更新幅度过大。当学习率在几步之内升至峰值时，注意力与 FFN 子层的输出增长得远大于它们所加到的归一化残差流。经过归一化后，每个词元最终都得到几乎相同的向量，而从每个位置上相同的向量出发只能预测出字节频率。本可将词元重新拉开的梯度会随词元离散度一同缩小（:numref:`subsec_signal-propagation`），因此训练无法恢复。

使用 500 步预热时，子层输出小于残差流，后置归一化模型训练到约 $1.38$ nats/byte，略落后于前置归一化模型。因此，对前置归一化足够的预热对后置归一化是不够的。分界线究竟在哪里我们无法断言：它并不清晰，在中等预热长度下，有些运行能够训练，有些则崩溃。这正是 :citet:`xiong2020layer` 报告的原始 Transformer 的行为：后置归一化需要长预热，而前置归一化无需预热即可训练，并且收敛更快。

### 与参数匹配的循环基线比较
:label:`subsec_gpt-rnn-baseline`

在**相同参数数量**（$d_{\textrm{rnn}} = 1920$，$\approx 4.7\textrm{M}$ 参数）和相同的训练步数下，我们的 6 块 `GPT` 与循环语言模型（`d2l.RNNLM`，:numref:`sec_rnn-scratch`）相比如何？我们在 $\{10^{-3}, 2\times 10^{-3}, 4\times 10^{-3}\}$ 上扫描 RNN 的学习率，并比较验证损失随窗口位置 $t \in \{0, \dots, 127\}$ 的变化（`loss_by_position`）：

```{.python .input #gpt-against-a-recurrent-network-1}
%%tab pytorch
def rnnlm(vocab_size, num_hiddens):  # The tanh RNN LM of the Basics
    return d2l.RNNLM(d2l.RNN(256, num_hiddens), vocab_size).to(d2l.try_gpu())

@torch.inference_mode()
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

```{.python .input #gpt-against-a-recurrent-network-1}
%%tab jax
def rnnlm(vocab_size, num_hiddens):  # The tanh RNN LM of the Basics
    rngs = nnx.Rngs(d2l.get_key())
    return d2l.RNNLM(d2l.RNN(256, num_hiddens, rngs=rngs), vocab_size,
                     rngs=rngs)

@nnx.jit
def position_loss_sum(model, X, Y):
    """Loss in nats at each position, summed over the batch."""
    return optax.softmax_cross_entropy_with_integer_labels(model(X), Y).sum(0)

def loss_by_position(model, data):
    """Mean validation loss in nats at each position of the window."""
    total, count = 0, 0
    for X, Y in data.val_dataloader():
        total += position_loss_sum(model, jnp.asarray(X), jnp.asarray(Y))
        count += len(X)
    return (total / count).tolist()
```

现在我们在每个候选峰值学习率 $\{10^{-3}, 2\times 10^{-3}, 4\times 10^{-3}\}$ 下训练两个 `RNNLM` 种子，并在窗口位置 $t \in \{0, 1, 4, 16, 64, 127\}$ 上比较最佳循环模型与 `GPT`：

```{.python .input #gpt-against-a-recurrent-network}
%%tab pytorch, jax
rnn_runs = []  # (validation loss, model, ms per step) of every run
for lr in (1e-3, 2e-3, 4e-3):
    for _ in range(2):
        rnn = rnnlm(len(data.vocab), 1920)
        ms = train_lm(rnn, data, lr=lr)
        rnn_runs.append((np.mean(loss_by_position(rnn, data)), rnn, ms))
    print(f'RNN ({d2l.num_params(rnn):,} parameters), peak rate {lr:g}: '
          'validation ' + ', '.join(f'{r[0]:.3f}' for r in rnn_runs[-2:]))
best = min(rnn_runs, key=lambda run: run[0])
positions = (0, 1, 4, 16, 64, 127)
print('validation loss at positions', ', '.join(map(str, positions)))
for name, net, ms in (('GPT', model, np.mean(times['swiglu'])),
                      ('best RNN', *best[1:])):
    loss = loss_by_position(net, data)
    print(f'{name:>8}: ' + ' '.join(f'{loss[t]:.2f}' for t in positions)
          + f'; {ms:.1f} ms per training step')
```

在位置 $t = 0$（此时仅有单个字节的上下文可用），`GPT` 与 `RNNLM` 的起始损失几乎相同。随着前缀上下文增多（$t \to 127$），Transformer 的验证损失比 RNN 下降得更陡，因为自注意力以 $O(1)$ 跳即可读取任意在先字节，而无需通过 $t$ 个顺序的循环步压缩历史。

## 从模型采样
:label:`subsec_gpt-sampling`

自回归生成（`GPT.generate`）每次追加一个词元：在每一步，它将当前前缀送入模型，把最后位置的对数几率 $\mathbf{z}_t$ 除以**温度** $\tau > 0$，可选择将所有除**前 $k$ 个**最高对数几率之外的值屏蔽为 $-\infty$ :cite:`Fan.Lewis.Dauphin.2018`，并从 $\textrm{softmax}(\mathbf{z}_t / \tau)$ 中采样下一个词元（贪心解码是 $\tau \to 0$ 的极限，对应 `top_k=1` 的情形）：

```{.python .input #gpt-sampling-from-the-model-1}
%%tab pytorch
@d2l.add_to_class(GPT)  #@save
@torch.inference_mode()
def generate(self, prefix, num_tokens, temperature=1.0, top_k=None):
    """Sample a continuation of the token-id list prefix."""
    ids = torch.tensor(prefix, device=next(self.parameters()).device)
    for _ in range(num_tokens):  # The tokens stay on the device
        logits = self(ids[None, -self.max_len:])[0, -1] / temperature
        if top_k is not None:
            cutoff = torch.topk(logits, top_k).values[-1]
            logits[logits < cutoff] = -torch.inf
        ids = torch.cat((ids, torch.multinomial(F.softmax(logits, -1), 1)))
    return ids.tolist()
```

```{.python .input #gpt-sampling-from-the-model-1}
%%tab jax
@nnx.jit(static_argnames='top_k')  #@save
def _gpt_sample_next(model, buf, t, key, temperature, top_k):
    """Sample the token after the first t tokens of buf and append it.

    A full buffer (t equal to its length) drops its oldest token first."""
    logits = model(buf)[0, t - 1] / temperature
    if top_k is not None:
        cutoff = jax.lax.top_k(logits, top_k)[0][-1]
        logits = jnp.where(logits < cutoff, -jnp.inf, logits)
    token = jax.random.categorical(key, logits)
    n = buf.shape[1]
    buf = jnp.where(t == n, jnp.roll(buf, -1, axis=1), buf)
    return buf.at[0, jnp.minimum(t, n - 1)].set(token), token

@d2l.add_to_class(GPT)  #@save
def generate(self, prefix, num_tokens, temperature=1.0, top_k=None):
    """Sample a continuation of the token-id list prefix."""
    n, ctx = self.max_len, list(prefix)[-self.max_len:]
    # One buffer of fixed shape (1, max_len): the step compiles once
    buf, t = jnp.asarray([ctx + [0] * (n - len(ctx))]), len(ctx)
    tokens = []
    for key in jax.random.split(d2l.get_key(), num_tokens):
        buf, token = _gpt_sample_next(self, buf, t, key, temperature, top_k)
        tokens.append(token)
        t = min(t + 1, n)
    return list(prefix) + [int(i) for i in jax.device_get(tokens)]
```

在三种 `(temperature, top_k)` 设置下对 `'The history of the '` 采样 120 字节的续写，展示了更低温度与 top-$k$ 过滤如何以多样性换取局部连贯性：

```{.python .input #gpt-sampling-from-the-model-2}
%%tab pytorch, jax
prefix = data.vocab.encode('The history of the ')
for temperature, top_k in ((1.0, None), (0.7, 8), (2.0, None)):
    out = model.generate(prefix, 120, temperature=temperature, top_k=top_k)
    d2l.print_wrapped(f'T={temperature}, top_k={top_k}: '
                      + repr(data.vocab.decode(out)))
```

## 加载预训练的 GPT-2（`124M`）
:label:`subsec_gpt-loading`

由于我们的 `GPT` 类支持 `norm='layer'`、`act='gelu'`、`pos='learned'` 和 `bias=True`，它可以直接实例化 OpenAI 的 124M 参数 **GPT-2 Small** 架构（$V = 50{,}257, d = 768, H = 12, L = 12, T_{\max} = 1024$），并加载官方的 `model.safetensors` 权重与字节级 BPE 分词器（`gpt2_tokenizer`）：

```{.python .input #gpt-loading-gpt-2-1}
%%tab pytorch, jax
#@save
GPT2_URL = 'https://huggingface.co/openai-community/gpt2/resolve/main/'
d2l.DATA_HUB['gpt2-weights'] = (
    GPT2_URL + 'model.safetensors',
    '89a76996d7c6ee89b86618a265483aab73e61d50')
d2l.DATA_HUB['gpt2-merges'] = (
    GPT2_URL + 'merges.txt', '396d4d8ec90cb02f4d56e049e0e4add868bcd943')
d2l.DATA_HUB['gpt2-encoder'] = (
    GPT2_URL + 'vocab.json', 'f0223209235343bc067d7da838328bced8085ae1')

def gpt2_tokenizer():  #@save
    """GPT-2's byte-level BPE tokenizer, assembled by tiktoken."""
    import tiktoken  # lazy: d2l itself does not require tiktoken
    from tiktoken.load import data_gym_to_mergeable_bpe_ranks
    return tiktoken.Encoding(
        'gpt2', explicit_n_vocab=50257,
        pat_str=d2l.BPETokenizer.GPT2_PATTERN,
        mergeable_ranks=data_gym_to_mergeable_bpe_ranks(
            d2l.download('gpt2-merges', '../data/gpt2'),
            d2l.download('gpt2-encoder', '../data/gpt2')),
        special_tokens={'<|endoftext|>': 50256})

enc = gpt2_tokenizer()
ids = enc.encode('Attention is all you need.')
print(ids, [enc.decode([i]) for i in ids])
```

:OpenAI 的 GPT-2 `safetensors` 检查点键与我们 `GPT` 模块属性之间的映射（`Conv1D` 权重的形状为 `(in, out)`）。
:label:`tab_gpt2-weight-map`

| 检查点张量 | `GPT` 属性 | 说明 |
|:--|:--|:--|
| `wte.weight` | `token_emb` | 与输出头共享（`V x d`） |
| `wpe.weight` | `pos_emb` | 1,024 个学习到的位置向量 |
| `h.i.ln_1`, `h.i.ln_2` | `blks[i].norm1`, `blks[i].norm2` | 注意力前与 FFN 前的 LayerNorm |
| `h.i.attn.c_attn` | `blks[i].attention.W_qkv` | 融合的 QKV（`Conv1D`） |
| `h.i.attn.c_proj` | `blks[i].attention.W_o` | 输出投影（`Conv1D`） |
| `h.i.mlp.c_fc`, `h.i.mlp.c_proj` | `blks[i].ffn.W_1`, `blks[i].ffn.W_2` | 两层 GELU MLP（`Conv1D`） |
| `ln_f` | `norm` | 输出头之前的最终 LayerNorm |

:begin_tab:`pytorch`
`nn.Linear` 存储 `(out, in)`，因此 `load_gpt2` 会转置每个 `Conv1D` 权重。
:end_tab:

:begin_tab:`jax`
`nnx.Linear` 的核为 `(in, out)`，即 `Conv1D` 的布局，因此 `load_gpt2` 原样复制权重。
:end_tab:

```{.python .input #gpt-loading-gpt-2-2}
%%tab pytorch
def load_gpt2():  #@save
    """GPT-2 small (124M) as a GPT with the released weights, in eval
    mode."""
    from safetensors.torch import load_file  # lazy, like tiktoken above
    gpt2 = GPT(vocab_size=50257, num_hiddens=768, num_heads=12, num_blks=12,
               max_len=1024, pos='learned', norm='layer', act='gelu',
               pre_norm=True, bias=True)
    weights = load_file(d2l.download('gpt2-weights', '../data/gpt2'))
    with torch.no_grad():
        gpt2.token_emb.weight.copy_(weights['wte.weight'])
        gpt2.pos_emb.weight.copy_(weights['wpe.weight'])
        gpt2.norm.weight.copy_(weights['ln_f.weight'])
        gpt2.norm.bias.copy_(weights['ln_f.bias'])
        for i, blk in enumerate(gpt2.blks):
            modules = {f'h.{i}.ln_1': blk.norm1, f'h.{i}.ln_2': blk.norm2,
                       f'h.{i}.attn.c_attn': blk.attention.W_qkv,
                       f'h.{i}.attn.c_proj': blk.attention.W_o,
                       f'h.{i}.mlp.c_fc': blk.ffn.W_1,
                       f'h.{i}.mlp.c_proj': blk.ffn.W_2}
            for key, module in modules.items():
                W = weights[key + '.weight']  # Conv1D: (in, out)
                module.weight.copy_(W.T if W.ndim == 2 else W)
                module.bias.copy_(weights[key + '.bias'])
    return gpt2.eval()

gpt2 = load_gpt2().to(d2l.try_gpu())
print(f'{d2l.num_params(gpt2) / 1e6:.1f}M parameters')
```

```{.python .input #gpt-loading-gpt-2-2}
%%tab jax
def load_gpt2():  #@save
    """GPT-2 small (124M) as a GPT with the released weights, in eval
    mode."""
    from safetensors.numpy import load_file  # lazy, like tiktoken above
    gpt2 = GPT(vocab_size=50257, num_hiddens=768, num_heads=12, num_blks=12,
               max_len=1024, pos='learned', norm='layer', act='gelu',
               pre_norm=True, bias=True, rngs=nnx.Rngs(d2l.get_key()))
    weights = {k: jnp.asarray(v) for k, v in load_file(
        d2l.download('gpt2-weights', '../data/gpt2')).items()}
    gpt2.token_emb.embedding[...] = weights['wte.weight']
    gpt2.pos_emb.embedding[...] = weights['wpe.weight']
    gpt2.norm.scale[...] = weights['ln_f.weight']
    gpt2.norm.bias[...] = weights['ln_f.bias']
    for i, blk in enumerate(gpt2.blks):
        for norm, key in ((blk.norm1, f'h.{i}.ln_1'),
                          (blk.norm2, f'h.{i}.ln_2')):
            norm.scale[...] = weights[key + '.weight']
            norm.bias[...] = weights[key + '.bias']
        for linear, key in ((blk.attention.W_qkv, f'h.{i}.attn.c_attn'),
                            (blk.attention.W_o, f'h.{i}.attn.c_proj'),
                            (blk.ffn.W_1, f'h.{i}.mlp.c_fc'),
                            (blk.ffn.W_2, f'h.{i}.mlp.c_proj')):
            # Conv1D stores (in, out), exactly nnx.Linear's kernel layout
            linear.kernel[...] = weights[key + '.weight']
            linear.bias[...] = weights[key + '.bias']
    gpt2.eval()
    return gpt2

gpt2 = load_gpt2()
print(f'{d2l.num_params(gpt2) / 1e6:.1f}M parameters')
```

我们通过计算加载的检查点在*《时间机器》*开头段落上的交叉熵（$\approx 3.9$ nats/token，即困惑度 $\approx 49$）并进行续写来验证它：

```{.python .input #gpt-loading-gpt-2-3}
%%tab pytorch
text = ("The Time Machine, by H. G. Wells. The Time Traveller was "
        "expounding a recondite matter to us.")
x = torch.tensor(enc.encode(text), device=d2l.try_gpu())[None]
with torch.inference_mode():
    logits = gpt2(x)
loss = F.cross_entropy(logits[0, :-1], x[0, 1:])
print(f'per-token loss {loss.item():.2f}, '
      f'perplexity {loss.exp().item():.0f}')
```

```{.python .input #gpt-loading-gpt-2-3}
%%tab jax
text = ("The Time Machine, by H. G. Wells. The Time Traveller was "
        "expounding a recondite matter to us.")
x = jnp.asarray(enc.encode(text))[None]
loss = optax.softmax_cross_entropy_with_integer_labels(
    gpt2(x)[0, :-1], x[0, 1:]).mean()
print(f'per-token loss {loss:.2f}, perplexity {jnp.exp(loss):.0f}')
```

在验证加载的权重后，我们可以用贪心解码（`top_k=1`）提示 `gpt2.generate` 以获得确定性的续写：

```{.python .input #gpt-loading-gpt-2-4}
%%tab pytorch, jax
out = gpt2.generate(enc.encode('Alan Turing theorized that computers '
                               'would one day become'), 16, top_k=1)
d2l.print_wrapped(enc.decode(out))
```

切换到随机 top-$k$ 采样（`temperature=0.8, top_k=50`）生成 40 个子词词元，产生了一段流畅而多样的补全：

```{.python .input #gpt-loading-gpt-2-5}
%%tab pytorch, jax
out = gpt2.generate(enc.encode('The secret of a good deep learning '
                               'textbook is'), 40, temperature=0.8,
                    top_k=50)
d2l.print_wrapped(enc.decode(out))
```

## 现代配方
:label:`sec_modern-recipe`

将 2019 年的 `load_gpt2()` 配置与我们的默认 `GPT` 对比，凸显了定义现代开放权重仅解码器语言模型的四项核心升级（:numref:`tab_modern-recipe`）：

1. **归一化：** 无偏置的预归一化 `RMSNorm`（:numref:`subsec_rmsnorm`）取代 `LayerNorm`，常与逐头的 **QK-Norm**（:numref:`subsec_qk-norm`）或子层输出归一化（OLMo 2、Gemma 3）配合使用。
2. **位置：** 在每个注意力层内部使用 **旋转位置嵌入（RoPE）**（:numref:`sec_positional-information`），而非固定的学习位置表 `wpe`。
3. **前馈网络：** 无偏置的门控 **`SwiGLU`**（或 `GeGLU`）取代两层 `GELU` MLP。
4. **推理缓存与容量扩展：** **分组查询注意力（GQA）**、**滑动窗口注意力**或**低秩潜压缩（MLA）**以缩减 KV 缓存（:numref:`sec_kv-cache`），以及 **专家混合（MoE）**层（:numref:`sec_moe`）以在不增加每词元 FLOPs 的情况下扩展总参数量。

:2023 至 2025 年间七个开放权重模型族的架构，如各自技术报告所述。注意力与缓存：:numref:`sec_kv-cache-reduction`。归一化：:numref:`sec_transformer-block`。位置：:numref:`sec_positional-information`。专家混合：:numref:`sec_moe`。
:label:`tab_modern-recipe`

| 模型 | 注意力与缓存 | 归一化 | 位置 | FFN | 稠密或 MoE |
|:--|:--|:--|:--|:--|:--|
| Mistral 7B（2023）:cite:`Jiang.Sablayrolles.Mensch.ea.2023` | GQA $32{:}8$；滑动窗口 4096 | RMSNorm，前置 | RoPE，base $10^4$ | SwiGLU | 稠密 |
| Llama 3（2024） | GQA $32{:}8$（8B）、$64{:}8$（70B）、$128{:}8$（405B） | RMSNorm，前置 | RoPE，base $5 \times 10^5$ | SwiGLU | 稠密 |
| Qwen3（2025）:cite:`Yang.Li.Yang.ea.2025` | GQA：$64{:}8$ 稠密（32B）、$64{:}4$ MoE（235B-A22B） | RMSNorm，前置；QK-norm | RoPE，base $10^6$；YaRN | SwiGLU | 稠密，及 MoE：128 专家，8 激活 |
| OLMo 2/3（2024/25）:cite:`OLMo.2025,OLMo3.2025` | MHA（7B）、GQA（32B）；OLMo 3：4 层中 3 层窗口 4096 | 子层输出上的 RMSNorm；QK-norm | RoPE | SwiGLU | 稠密 |
| DeepSeek-V3（2024）:cite:`Liu.Feng.Xue.ea.2024` | MLA：KV 压缩至 512 维潜变量 | RMSNorm，前置 | 解耦 RoPE（64 维共享键） | SwiGLU | MoE：256 专家 + 1 共享，8 激活 |
| Gemma 3（2025）:cite:`Gemma.Team.2025` | GQA；局部:全局 $5{:}1$，窗口 1024 | RMSNorm，前置与后置；QK-norm | RoPE，base $10^6$ 全局、$10^4$ 局部 | GeGLU | 稠密 |
| gpt-oss（2025）:cite:`OpenAI.2025` | GQA $64{:}8$；交替层窗口 128；学习到的 sink | RMSNorm，前置 | RoPE；YaRN | SwiGLU，带截断 | MoE：128 或 32 专家，4 激活 |

## 小结

**仅解码器 GPT** 在词元嵌入表 $\mathbf{E} \in \mathbb{R}^{V \times d}$ 与最终归一化加权重绑定输出投影 $\mathbf{E}^\top$ 之间放置 $L$ 层因果 `TransformerBlock`，在单次并行前向中预测全部 $T$ 个序列位置上的下一词元对数几率（:eqref:`eq_gpt-loss`）。使用 **AdamW**（选择性地对 2D 矩阵施加权重衰减）、线性预热、余弦衰减与梯度裁剪（`LMOptimizer`）训练，我们的 4.8M 参数字节级 `GPT` 在 1,000 步内远低于英文文本的二元熵。在参数数量与计算量匹配的控制性对比中，`SwiGLU` 比 `GELU` 好约 $0.06$ nats/byte，而种子离散度为 $0.01$ nat，且在更深的上下文位置 $t$ 上 `GPT` 相对匹配的 `RNNLM` 优势稳步扩大。当代开放权重 LLM（:numref:`tab_modern-recipe`）共享这一前置归一化 `RMSNorm` + `RoPE` + `SwiGLU`/`GeGLU` 配方，主要区别在于如何压缩 KV 缓存（:numref:`sec_kv-cache`）以及是否用专家混合替代稠密 FFN（:numref:`sec_moe`）。

## 练习

1. **消融训练配方（`LMOptimizer`）。** `LMOptimizer` 结合了四种要素：选择性权重衰减（仅对 2D 权重矩阵施加 $\lambda = 0.1$）、线性预热（100 步）、余弦衰减以及全局梯度裁剪（$\|\nabla \mathcal{L}\|_2 \le 1.0$）。将我们的 6 块字节级 `GPT` 训练 1,000 步，每次去掉一种要素：(a) 对*所有*参数（包括嵌入与 RMSNorm 增益）施加权重衰减，(b) 不预热（`warmup=0`），(c) 恒定学习率（全程 `lr=2e-3`），以及 (d) 不做梯度裁剪。哪一种单一改动对验证损失的影响最大？
   :exlabel:`ex_gpt-recipe`

2. **审计 GPT-2 检查点张量映射。** GPT-2 的 `model.safetensors` 文件包含 148 个权重/偏置张量（外加 12 个遗留的因果掩码缓冲区 `h.i.attn.bias`）。编写一个简短的检查，验证 `d2l.num_params(gpt2)` 等于文件中 148 个参数张量的元素总数（$124{,}439{,}808$），并依据你所使用框架的线性层权重布局说明加载时 `c_attn.weight` 是否必须转置。
   :exlabel:`ex_gpt-checkpoint-mismatches`

3. **零层权重绑定基线（$L = 0$）。** 考虑 `num_blks=0` 的 `GPT`：输入词元 $x_t$ 被嵌入为 $\mathbf{e}_{x_t}$，经 `RMSNorm` 归一化，再与 $\mathbf{E}^\top$ 点积得到对数几率 $\mathbf{z}_t \propto \mathbf{e}_{x_t} \mathbf{E}^\top$。
   1. 一个 0 块模型能表示哪类统计语言模型（$n$ 元阶数）？
   2. 为什么当 $\mathbf{E}$ 的所有行具有相同范数时，绑定输入与输出嵌入（$\mathbf{W}_{\textrm{LM}} = \mathbf{E}^\top$）会迫使对称矩阵 $\mathbf{E}\mathbf{E}^\top$ 将最大对角元素分配给 $x_{t+1} = x_t$，而未绑定或 1 块模型如何打破这种对称性？
   :exlabel:`ex_gpt-tied-head`

4. **跨分词器比较每字节比特数（字节级 GPT vs. BPE GPT-2）。** 字节级模型以 nats/byte 报告交叉熵，而 GPT-2 以 nats/子词词元报告交叉熵。
   1. 证明对于任意由 `enc.encode` 分词为 $N_T$ 个子词词元的 $N_B$ 个 UTF-8 字节段落，平均每词元负对数似然为 $\mathcal{L}_{\textrm{tok}}$（单位 nats/token）的子词模型，其精确的**每字节比特数（bpb）**为 $\textrm{bpb} = \frac{N_T \, \mathcal{L}_{\textrm{tok}}}{N_B \ln 2}$。
   2. 在 WikiText-103 验证集的前 10,000 字节上，以每字节比特数评估我们 4.8M 参数的字节级 `model` 与预训练的 124M 参数 `gpt2`。
   :exlabel:`ex_gpt-bits-per-byte`

5. **Top-$p$（核）采样。** 为 `GPT.generate` 添加一个可选的 `top_p` 参数（$0 < p < 1$）:cite:`Holtzman.Buys.Du.ea.2020`，将温度缩放后的概率降序排列，并屏蔽超出累积概率首次超过 $p$ 的最小前缀之外的词元。在提示词 `"Alan Turing theorized that computers would"` 上，比较 `gpt2` 使用 `top_p=0.9, temperature=0.8` 与未过滤的 `temperature=1.2` 的补全结果。

6. **QK-Norm 下的学习率稳定性。** 在峰值学习率 $\eta \in \{2\times 10^{-3}, 6\times 10^{-3}, 1.5\times 10^{-2}\}$ 下，用标准 `CausalAttention` 与一个在 `CausalAttention.qkv` 内部对 `q` 和 `k` 施加 `RMSNorm(d_h)` 的变体，分别训练我们的 6 块字节级 `GPT`（:numref:`subsec_qk-norm`）。QK-Norm 如何改变最大稳定学习率？
   :exlabel:`ex_gpt-qk-norm-sensitivity`

[Discussions](https://d2l.discourse.group/t/36775)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §11.2]{.kicker}

仅解码器语言模型（GPT）<br>**因果堆叠与绑定嵌入 · 字节级预训练 · SwiGLU 与循环基线 · 采样 · 加载 GPT-2 · 现代配方**
:::
:::

::: {.slide title="一个长度为 T 的窗口训练 T 个预测问题"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- 自回归语言模型通过链式法则分解序列概率：$P(x_{1:T+1}) = \prod_{t=1}^T P(x_{t+1} \mid x_{1:t})$。
- **并行教师强制：** 与其为长度 $1, \dots, T$ 的前缀各跑一次前向，**仅解码器 GPT** 在因果掩码下于**一次并行前向**中为全部 $T$ 个前缀预测打分。
:::

::: {.col .fig}
@fig:ch11-tf-gpt-parallel-prefixes
:::
:::
:::

::: {.slide title="GPT 架构：嵌入、因果堆叠、绑定头"}
[架构概览]{.kicker}

::: {.cols .vc}
::: {.col}
- **输入嵌入（$\mathbf{E} \in \mathbb{R}^{V \times d}$）：** 将离散词元 ID $x_1, \dots, x_T$ 映射为 $\mathbb{R}^{B \times T \times d}$ 中的初始残差流向量。
- **因果 Transformer 堆叠（$L$ 个块）：** 每个 `TransformerBlock` 对流施加因果自注意力和逐位置 FFN。
- **最终归一化与权重绑定输出头（$\mathbf{E}^\top$）：** 将归一化后的流向量投影为词表对数几率 $\mathbf{Z} = \mathrm{Norm}(\mathbf{H}^{(L)})\mathbf{E}^\top \in \mathbb{R}^{B \times T \times V}$，复用 $\mathbf{E}$ 以节省 $V d$ 个参数（GPT-2 Small 中为 $38.6\text{M}$）。
:::

::: {.col .fig}
@fig:mdl-transformers-gpt-stack
:::
:::
:::

::: {.slide title="融合 RoPE 与 GQA 的因果自注意力"}
[因果注意力]{.kicker}

::: {.cols .vc}
::: {.col}
- **融合的 QKV 投影：** 用一个矩阵 $\mathbf{W}_{qkv} \in \mathbb{R}^{d \times (d + 2 H_{\text{kv}} d_h)}$ 乘以 $\mathbf{X}$，并拆分为 $H$ 个查询头与 $H_{\text{kv}} \le H$ 个键值头。
- **RoPE + 因果掩码（`is_causal=True`）：** 按位置角度旋转查询与键，并将 $s > t$ 屏蔽为 $-\infty$，使 $\partial \mathbf{z}_t / \partial \mathbf{x}_s = \mathbf{0}$。
:::

::: {.col .fig}
@fig:ch11-tf-gpt-fused-qkv-gqa
:::
:::
:::

::: {.slide title="位置信息：学习表 vs. RoPE"}
[位置编码]{.kicker}

::: {.cols .vc}
::: {.col}
- **`pos='learned'`（GPT-2，2019）：** 在堆叠底部一次性加上来自 `pos_emb`（$T_{\max} \times d$）的查找行 $\mathbf{p}_t \in \mathbb{R}^d$；硬上限为 $T_{\max} = 1{,}024$。
- **`pos='rope'`（默认 / Llama / Qwen）：** 用预计算的 `d2l.rope_tables(T, head_width)` 在*每个*注意力层内部旋转 $(\mathbf{q}_t, \mathbf{k}_s)$，给出可扩展到 $32\text{K}$–$1\text{M}$ 词元的相对分数。
:::

::: {.col .fig .big}
@fig:ch11-tf-gpt-learned-vs-rope
:::
:::
:::

::: {.slide title="十行代码的 GPT 完整前向传播" only="pytorch"}
[前向实现]{.kicker}

给定形状为 `(batch, T)` 的词元 ID `X`，`GPT.forward` 同时返回每个位置上形状为 `(batch, T, V)` 的下一词元对数几率：

```{.python #gpt-exercises-1}
def forward(self, X):                     # X: (batch, T) token ids
    H, tables = self.token_emb(X), None   # (batch, T, d)
    if self.pos == 'learned':
        H = H + self.pos_emb(torch.arange(X.shape[1], device=X.device))
    else:  # RoPE cosine/sine tables for positions 0, ..., T - 1
        tables = d2l.rope_tables(X.shape[1], self.head_width, device=X.device)
    for blk in self.blks:                 # L pre-norm causal Transformer blocks
        H = blk(H, tables=tables)
    return F.linear(self.norm(H), self.token_emb.weight)  # Weight-tied (batch, T, V)
```

::: {.d2l-note}
将输出投影绑定到 `self.token_emb.weight` 意味着稀有词元在出现在输入前缀中时、以及在 softmax 分母中被对比时，都会收到梯度更新。
:::
:::

::: {.slide title="十行代码的 GPT 完整前向传播" only="jax"}
[前向实现]{.kicker}

给定形状为 `(batch, T)` 的词元 ID `X`，`GPT.__call__` 同时返回每个位置上形状为 `(batch, T, V)` 的下一词元对数几率：

```{.python #gpt-exercises-2}
def __call__(self, X):                    # X: (batch, T) token ids
    H, tables = self.token_emb(X), None   # (batch, T, d)
    if self.pos == 'learned':
        H = H + self.pos_emb(jnp.arange(X.shape[1]))
    else:  # RoPE cosine/sine tables for positions 0, ..., T - 1
        tables = d2l.rope_tables(X.shape[1], self.head_width)
    for blk in self.blks:                 # L pre-norm causal Transformer blocks
        H = blk(H, tables=tables)
    return self.token_emb.attend(self.norm(H))  # Weight-tied (batch, T, V)
```

::: {.d2l-note}
通过 `self.token_emb.attend` 绑定输出投影意味着稀有词元在出现在输入前缀中时、以及在 softmax 分母中被对比时，都会收到梯度更新。
:::
:::

::: {.slide title="按深度缩放的权重初始化（1/√(2L)）"}
[初始化]{.kicker}

::: {.cols .vc}
::: {.col}
- `init_weights` 从 $\mathcal{N}(0, 0.02^2)$ 抽取嵌入与投影，并将两个残差写入矩阵（`W_o`、`W_2`）按 $1/\sqrt{2L}$ 缩放。
- 当有 $2L$ 个子层写入前置归一化流时，这使初始流方差从第 1 块起保持在嵌入方差附近。
:::

::: {.col .fig .narrow}
@fig:ch11-tf-gpt-depth-init
:::
:::

@gpt-from-blocks-to-a-language-model-5
:::

::: {.slide title="自回归交叉熵目标"}
[训练目标]{.kicker}

给定输入窗口 $\mathbf{x} = (x_1, \dots, x_T)$ 与平移后的目标 $\mathbf{y} = (x_2, \dots, x_{T+1})$，训练在所有 $B \times T$ 个位置上最小化平均负对数似然：

$$\mathcal{L}(\boldsymbol{\theta}) = -\frac{1}{BT} \sum_{b=1}^{B} \sum_{t=1}^{T} \log \mathrm{softmax}\bigl(\mathbf{z}_{b,t}(\boldsymbol{\theta})\bigr)_{x_{b, t+1}}$$

@!gpt-the-objective
:::

::: {.slide title="WikiText-103 上的字节级语言建模"}
[语料与初始化检查]{.kicker}

我们在 **WikiText-103** 的 $270\text{M}$ 原始 UTF-8 字节上训练一个 6 块字节级 `GPT`（$V = 256, d = 256, H = 8, L = 6, T = 128$，$4.79\text{M}$ 参数）：

@gpt-training-the-model-1

@gpt-from-blocks-to-a-language-model-2

::: {.d2l-note}
**训练前的合理性检查：** 在第 $0$ 步，随机对数几率对每个字节赋予大致均匀的概率 $1/256$，因此初始损失（$5.5\text{--}5.7\text{ nats/byte}$）接近 $\ln 256 \approx 5.55\text{ nats/byte}$。
:::
:::

::: {.slide title="现代预训练优化器（LMOptimizer）"}
[优化配方]{.kicker}

::: {.cols .vc}
::: {.col}
- `LMOptimizer` 结合了 AdamW（$\eta_{\max} = 2 \times 10^{-3}$）、线性预热 + 余弦衰减以及全局梯度裁剪（$\le 1.0$）：
  $$\eta_t = \eta_{\max} \cdot \frac{1}{2}\Bigl(1 + \cos\bigl(\pi \tfrac{t - t_w}{S - t_w}\bigr)\Bigr)$$
- **选择性权重衰减（仅对 2D 矩阵施加 $\lambda = 0.1$）：** 豁免嵌入（`*emb*`）、1D `RMSNorm` 增益和偏置。
:::

::: {.col .fig}
@fig:ch11-tf-gpt-lm-optimizer
:::
:::
:::

::: {.slide title="训练曲线与经验熵标尺"}
[训练结果]{.kicker}

::: {.cols .vc}
::: {.col}
- **快速收敛：** 在 $1{,}000$ 步（$8.2\text{M}$ 字节，约语料的 $3\%$）内，验证交叉熵从 $\approx 5.6$ 降至 **$1.34\text{ nats/byte}$**（$\approx 1.93\text{ bits/byte}$）。
- **在同一批字节上的计数型基准：**
  - 均匀猜测（$\ln 256$）：**$5.55\text{ nats/byte}$**
  - 经验一元频率：**$3.17\text{ nats/byte}$**
  - 经验二元转移：**$2.45\text{ nats/byte}$**
:::

::: {.col .fig}
@!gpt-training-the-modern-configuration
:::
:::
:::

::: {.slide title="训练曲线与经验熵标尺（续）"}
[训练结果]{.kicker}

一元与二元标尺是对前 $10\text{M}$ 个训练字节的简单计数：

@gpt-training-the-model-4
:::

::: {.slide title="控制性消融：种子离散度 vs. SwiGLU 增益"}
[实验严谨性]{.kicker}

为区分真正的架构改进与随机初始化噪声，我们训练 `act='swiglu'` 的三个独立种子，以及参数匹配的 `act='gelu'` 的三个种子：

@!gpt-run-to-run-spread

- **紧密的运行间可重复性：** 跨三个随机种子，验证损失变化**小于 $0.01\text{ nats/byte}$**。
- **统计上明确的 `SwiGLU` 胜出：** 在相同参数量（$4.79\text{M}$）与步耗时下，`SwiGLU` 比 `GELU` 好 **$\sim 0.06\text{ nats/byte}$**（大于种子离散度的 $5\times$）。
- **后置归一化分支：** 使用相同的 100 步预热或不预热的 `pre_norm=False` 块，最终停留在二元熵 **$3.17\text{ nats/byte}$**：子层输出超出归一化流，所有词元以相同向量结束，训练无法恢复。使用 500 步预热时后置归一化训练到约 $1.38$，略落后于前置归一化（$1.34$）。
:::

::: {.slide title="与参数匹配的循环模型比较"}
[Transformer 与 RNNLM 对比]{.kicker}

我们在三个学习率上训练一个匹配的 `d2l.RNNLM`（$d_{\text{rnn}} = 1{,}920$，$4.74\text{M}$ 参数），并按窗口位置 $t \in \{0, 1, 4, 16, 64, 127\}$ 检查验证损失：

@!gpt-against-a-recurrent-network

::: {.d2l-note}
**为什么差距随上下文位置 $t$ 扩大：** 在 $t = 0$（1 字节上下文）时，两个模型都得分约 $2.5\text{ nats}$（二元极限为 $2.45$）。到 $t = 16 \dots 127$，RNN 稳定在约 $1.4\text{ nats}$，因为历史必须通过 $t$ 个顺序的 $\tanh$ 步压缩，而 `GPT` 以 $O(1)$ 跳直接关注任意在先字节（约 $1.3\text{ nats}$）。
:::
:::

::: {.slide title="自回归解码：温度与 top-k"}
[采样机制]{.kicker}

::: {.cols .vc}
::: {.col}
- 在每个解码步，`GPT.generate` 将对数几率 $\mathbf{z}_t \in \mathbb{R}^V$ 缩放**温度 $\tau > 0$** 并截断为**前 $k$ 个**候选：
  $$p_v = \frac{\exp(z_{t,v} / \tau)}{\sum_{u \in \mathcal{V}_k} \exp(z_{t,u} / \tau)}$$
:::

::: {.col .fig}
@fig:ch11-tf-gpt-sampling-pipeline
:::
:::
:::

::: {.slide title="自回归解码：温度与 top-k（续）"}
[采样机制]{.kicker}

$\tau = 0.7, k = 8$ 将概率质量集中在干净的英文词上，而 $\tau = 2.0$ 则趋于乱码：

@!gpt-sampling-from-the-model-2
:::

::: {.slide title="加载预训练的 OpenAI GPT-2 Small（124M）"}
[检查点加载]{.kicker}

::: {.cols .vc}
::: {.col}
- 将 GPT-2 的 2019 年设置（`norm='layer'`、`act='gelu'`、`pos='learned'`、`bias=True`）传入 `d2l.GPT`，可实例化精确的 **GPT-2 Small** 架构：
```{.python #gpt-exercises-3}
gpt2 = GPT(vocab_size=50257, num_hiddens=768,
           num_heads=12, num_blks=12, max_len=1024,
           pos='learned', norm='layer', act='gelu',
           pre_norm=True, bias=True)
```
:::

::: {.col .fig}
@fig:ch11-tf-gpt-checkpoint-map
:::
:::
:::

::: {.slide title="陷阱：在 PyTorch 中转置 Conv1D 权重" only="pytorch"}
[权重布局陷阱]{.kicker}

OpenAI 最初的 TensorFlow GPT-2 代码使用 `Conv1D` 层，其权重矩阵存储为 `(in_features, out_features)`，而 PyTorch 的 `nn.Linear` 存储为 `(out_features, in_features)`：

```{.python #gpt-exercises-4}
for i, blk in enumerate(gpt2.blks):
    modules = {f'h.{i}.ln_1': blk.norm1, f'h.{i}.ln_2': blk.norm2,
               f'h.{i}.attn.c_attn': blk.attention.W_qkv,
               f'h.{i}.attn.c_proj': blk.attention.W_o,
               f'h.{i}.mlp.c_fc': blk.ffn.W_1, f'h.{i}.mlp.c_proj': blk.ffn.W_2}
    for key, module in modules.items():
        W = weights[key + '.weight']                # Conv1D layout: (in, out)
        module.weight.copy_(W.T if W.ndim == 2 else W)  # Transpose 2D matrices
        module.bias.copy_(weights[key + '.bias'])
```

::: {.d2l-note .warn}
**静默 bug 隐患：** 由于 `c_proj` 的形状是方阵 `(768, 768)`，忘记 `.T` 可通过每个形状断言而不报错——只有在真实文本上做困惑度检查才能发现被转置的矩阵。
:::
:::

::: {.slide title="在 JAX 中匹配 Conv1D 与 nnx.Linear 布局" only="jax"}
[权重布局陷阱]{.kicker}

OpenAI 最初的 TensorFlow GPT-2 代码使用 `Conv1D` 层，其权重矩阵存储为 `(in_features, out_features)`——正是 Flax 的 `nnx.Linear` 的核布局：

```{.python #gpt-exercises-5}
for i, blk in enumerate(gpt2.blks):
    for linear, key in ((blk.attention.W_qkv, f'h.{i}.attn.c_attn'),
                        (blk.attention.W_o, f'h.{i}.attn.c_proj'),
                        (blk.ffn.W_1, f'h.{i}.mlp.c_fc'),
                        (blk.ffn.W_2, f'h.{i}.mlp.c_proj')):
        linear.kernel[...] = weights[key + '.weight']  # Both use (in, out)
        linear.bias[...] = weights[key + '.bias']
```

::: {.d2l-note .warn}
**静默 bug 隐患：** 忘记某个框架将线性权重存储为 `(in, out)` 还是 `(out, in)`，会静默地打乱像 `c_proj` `(768, 768)` 这样的方阵投影而不引发形状错误——始终通过留出集上的困惑度验证加载的检查点。
:::
:::

::: {.slide title="通过困惑度与文本验证加载的 GPT-2 Small"}
[检查点验证]{.kicker}

在*《时间机器》*上评估加载的 `124.4M` 参数 `gpt2` 模型，得到每词元交叉熵 $3.89\text{ nats}$（困惑度 $e^{3.89} \approx 49$，而均匀猜测为 $50{,}257$），以及连贯的贪心/采样续写：

@gpt-loading-gpt-2-3
:::

::: {.slide title="GPT-2 Small 的贪心与采样续写"}
[检查点验证]{.kicker}

@!gpt-loading-gpt-2-4

@!gpt-loading-gpt-2-5
:::

::: {.slide title="现代开放权重 LLM 的架构配方"}
[前沿对比]{.kicker}

::: {.cols .vc}
::: {.col}
- 每个主要的开放权重仅解码器模型族（2023–2025）都共享我们默认的 `GPT` 骨干（`RMSNorm`、`RoPE`、`SwiGLU`）。
- **两条前沿差异化轴线：**
  1. **KV 缓存压缩（§{sec_kv-cache}）：** GQA（$32{:}8$ 或 $64{:}8$）、$5{:}1$ 局部/全局窗口（Gemma 3），或低秩 MLA（DeepSeek-V3）。
  2. **FFN 稀疏性（§{sec_moe}）：** 稠密 `SwiGLU` vs. 细粒度 MoE（$128$–$256$ 专家）。
:::

::: {.col .fig .big}
@fig:ch11-tf-gpt-frontier-evolution
:::
:::
:::

::: {.slide title="概念检查：参数、困惑度与对称性"}
[检验你的理解]{.kicker}

通过三个具体计算来检验你的理解：

1. **GPT-2 Medium 的规模估算：** GPT-2 Medium 有 $L = 24$ 个块、宽度 $d = 1024$、词表 $V = 50{,}257$、$T_{\max} = 1024$ 个学习位置，以及权重绑定头。估计其总参数量。
2. **困惑度作为有效分支因子：** 我们的字节级 GPT 达到 $1.35\text{ nats/byte}$，而 GPT-2 Small 在*《时间机器》*上得分为 $3.89\text{ nats/token}$。每个损失对应多少个等可能的选择？
3. **零层权重绑定陷阱：** 若 `num_blks=0` 且 $\mathbf{E}$ 的所有行具有单位范数，则下一个词元 $x_{t+1}$ 中哪个总是在 $\mathbf{z}_t = \mathbf{e}_{x_t}\mathbf{E}^\top$ 中收到最高对数几率？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **$\approx 355\text{M}$ 参数：** 块中 $24 \times 12(1024)^2 \approx 302.0\text{M}$ + `token_emb` 中 $50{,}257 \times 1024 \approx 51.5\text{M}$ + `pos_emb` 中 $1.0\text{M}$。
2. 我们的字节模型为 $256$ 个中的 **$e^{1.35} \approx 3.9$ 字节**；GPT-2 为 $50{,}257$ 个中的 **$e^{3.89} \approx 49$ 子词词元**。
3. **$x_{t+1} = x_t$（重复当前词元）：** 对称 Gram 矩阵 $\mathbf{E}\mathbf{E}^\top$ 在对角线 $j = i$ 上最大化 $\mathbf{e}_i^\top \mathbf{e}_j$。注意力与 FFN 打破这种对称性。
:::
:::

::: {.slide title="小结：构建并训练仅解码器 GPT"}
[核心要点]{.kicker}

::: {.cols .vc}
::: {.col}
- **因果堆叠与绑定头：** 融合的 $\mathbf{W}_{qkv}$、RoPE、下三角掩码以及共享的 $\mathbf{E} \in \mathbb{R}^{V \times d}$ 在一次前向中训练全部 $T$ 个前缀预测。
- **`1/√(2L)` 初始化与 `LMOptimizer`：** 带仅 2D 权重衰减的 AdamW 加预热 + 余弦衰减，在 $1{,}000$ 步内达到 $1.34\text{ nats/byte}$。
- **控制性基线与 GPT-2 加载：** `SwiGLU` 比 `GELU` 好 $0.06\text{ nats}$；直接加载官方 `124M` GPT-2。
:::

::: {.col .fig .big}
@fig:ch11-tf-gpt-summary
:::
:::
:::
