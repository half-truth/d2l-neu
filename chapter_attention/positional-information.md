# 位置信息
:label:`sec_positional-information`

句子 *"dog bites man"* 与 *"man bites dog"* 包含同样的三个词。经过
:numref:`sec_multihead-attention` 中未掩码的自注意力层后，它们以置换
后的顺序产生完全相同的输出向量，因为注意力权重只取决于词元内容。
要区分词序，必须把位置信息注入到表示或打分规则中。

位置编码方案大体分为三类：把位置向量 $\mathbf{p}_i$ 加到每个词元嵌入上；
按位置相关角度旋转查询和键（*旋转位置编码*，RoPE）；或从注意力分数中减去距离
惩罚（*ALiBi*）。这三者都能在训练上下文长度内区分位置，但在外推到更长序列时
行为差异很大。我们先形式化了自注意力的置换对称性，然后在一个两层、纯注意力
的字节语言模型（`TinyCharLM`）上构造并比较五种位置方案：该模型在长度 $128$ 上
训练，在长度 $512$ 上评估。

```{.python .input #positional-information}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #positional-information}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 置换等变性
:label:`subsec_pos-ignores-order`

设 $\mathbf{X} \in \mathbb{R}^{n \times d}$ 存放 $n$ 个词元向量，
$f(\mathbf{X}) = \mathrm{softmax}(\mathbf{S})\,\mathbf{X}\mathbf{W}_v$，
其中 $\mathbf{S} = \mathbf{X}\mathbf{W}_q(\mathbf{X}\mathbf{W}_k)^\top/\sqrt{d_h}$
表示关闭 dropout 的未掩码自注意力
(:numref:`sec_multihead-attention`)。重新排列 $n$ 个词元对应于用 $n \times n$
置换矩阵 $\boldsymbol{\Pi}$ 左乘 $\mathbf{X}$。

**命题（置换等变性）。** 对每个置换矩阵
$\boldsymbol{\Pi}$，都有 $f(\boldsymbol{\Pi} \mathbf{X}) = \boldsymbol{\Pi}
f(\mathbf{X})$。

**证明。** 由于线性投影按行作用，
$(\boldsymbol{\Pi}\mathbf{X})\mathbf{W} = \boldsymbol{\Pi}(\mathbf{X}\mathbf{W})$
对 $\mathbf{W}_q, \mathbf{W}_k, \mathbf{W}_v$ 成立。分数矩阵变为
$\boldsymbol{\Pi} \mathbf{S} \boldsymbol{\Pi}^\top$。由于按行的 softmax 与行、
列置换可交换，
$\mathrm{softmax}(\boldsymbol{\Pi} \mathbf{S} \boldsymbol{\Pi}^\top) =
\boldsymbol{\Pi}\, \mathrm{softmax}(\mathbf{S})\, \boldsymbol{\Pi}^\top$。
再乘以置换后的值 $\boldsymbol{\Pi}\mathbf{X}\mathbf{W}_v$，并利用
$\boldsymbol{\Pi}^\top \boldsymbol{\Pi} = \mathbf{I}$，即得
$\boldsymbol{\Pi} f(\mathbf{X})$。按行拼接各头并施加
$\mathbf{W}_o$ 保持等变性。$\blacksquare$

我们在一个四头 `MultiHeadAttention` 层上数值验证置换等变性：

```{.python .input #positional-information-attention-ignores-order}
%%tab pytorch
attention = d2l.MultiHeadAttention(num_hiddens=64, num_heads=4)
X = torch.randn(1, 8, 64)
perm = torch.randperm(8)
Y = attention(X, X, X)
Y_perm = attention(X[:, perm], X[:, perm], X[:, perm])
print(f'max |Y[perm] - Y_perm|: {(Y[:, perm] - Y_perm).abs().max():.2e}')
```

```{.python .input #positional-information-attention-ignores-order}
%%tab jax
attention = d2l.MultiHeadAttention(num_hiddens=64, num_heads=4,
                                   rngs=nnx.Rngs(d2l.get_key()))
key_X, key_perm = jax.random.split(d2l.get_key())
X = jax.random.normal(key_X, (1, 8, 64))
perm = jax.random.permutation(key_perm, 8)
Y = attention(X, X, X)
Y_perm = attention(X[:, perm], X[:, perm], X[:, perm])
print(f'max |Y[perm] - Y_perm|: {jnp.abs(Y[:, perm] - Y_perm).max():.2e}')
```

堆叠等变层或按词元的 MLP 保持等变性。但值得注意的是，*因果掩码*会破坏置换对称性，因为位置 $i$ 会关注 $i+1$ 个前驱词元——下文 *NoPE* 正是利用了这种不对称性。

## 绝对位置嵌入

原始的 Transformer :cite:`Vaswani.Shazeer.Parmar.ea.2017` 在输入处打破置换对称性：把位置向量 $\mathbf{p}_i
\in \mathbb{R}^d$（$\mathbf{P}$ 的第 $i$ 行）加到每个词元嵌入
$\mathbf{x}_i$ 上。置换词元会把 $\mathbf{X} + \mathbf{P}$ 映射为
$\boldsymbol{\Pi}\mathbf{X} + \mathbf{P} \neq
\boldsymbol{\Pi}(\mathbf{X} + \mathbf{P})$。

### 可学习位置

像 BERT :cite:`Devlin.Chang.Lee.ea.2018` 和 GPT-2
:cite:`Radford.Wu.Child.ea.2019` 这样的模型把 $\mathbf{P} \in \mathbb{R}^{L_{\max}
\times d}$ 视为可训练嵌入表，直到固定的最大长度 $L_{\max}$ 的每个位置
对应一个参数行。由于超出训练上下文长度的那些行永远收不到梯度，可学习的位置
表无法外推到未见过的位置。

### 正弦编码
:label:`subsec_pos-sinusoidal`

为了在不引入可学习参数的情况下为任意长度定义位置向量，:citet:`Vaswani.Shazeer.Parmar.ea.2017` 用 $d/2$ 个几何间隔的频率
$\omega_m =
10000^{-2m/d}$ 的正弦和余弦填充 $\mathbf{P}$ 的第 $i$ 行：

$$
p_{i, 2m} = \sin\left(\frac{i}{10000^{2m/d}}\right), \qquad p_{i, 2m+1} = \cos\left(\frac{i}{10000^{2m/d}}\right).
$$
:eqlabel:`eq_sinusoidal-def`

当 $\omega_m$ 从每个词元 $1$ 弧度（$m = 0$）向 $10^{-4}$
（$m = d/2 - 1$）递减时，列的每一对相当于二进制计数器的连续类比：低索引列快速振荡以区分相邻位置，
而高索引列在广阔的范围内缓慢变化。

```{.python .input #positional-information-sinusoidal-encodings-1}
%%tab pytorch
def sinusoidal_encoding(max_len, num_hiddens):  #@save
    """The (max_len, num_hiddens) table of sinusoidal position codes."""
    theta = torch.arange(max_len)[:, None] / 10000 ** (
        torch.arange(0, num_hiddens, 2) / num_hiddens)
    return torch.stack([torch.sin(theta), torch.cos(theta)],
                       -1).reshape(max_len, num_hiddens)

P = sinusoidal_encoding(60, 32)
d2l.plot(torch.arange(60), P[:, 6:10].T, xlabel='position',
         figsize=(6, 2.5), legend=[f'column {d}' for d in range(6, 10)])
```

```{.python .input #positional-information-sinusoidal-encodings-1}
%%tab jax
def sinusoidal_encoding(max_len, num_hiddens):  #@save
    """The (max_len, num_hiddens) table of sinusoidal position codes."""
    theta = jnp.arange(max_len)[:, None] / 10000 ** (
        jnp.arange(0, num_hiddens, 2) / num_hiddens)
    return jnp.stack([jnp.sin(theta), jnp.cos(theta)],
                     -1).reshape(max_len, num_hiddens)

P = sinusoidal_encoding(60, 32)
d2l.plot(jnp.arange(60), P[:, 6:10].T, xlabel='position',
         figsize=(6, 2.5), legend=[f'column {d}' for d in range(6, 10)])
```

把完整的 $60 \times 32$ 编码矩阵 `P` 以热力图展示，可以看到左侧快速振荡的高频对如何过渡到右侧缓慢变化的低频对，就像整数的二进制位一样：

```{.python .input #positional-information-sinusoidal-encodings-3}
%%tab pytorch, jax
d2l.show_heatmaps(P[None, None], xlabel='column (encoding dimension)',
                  ylabel='row (position)', figsize=(3.5, 4), cmap='Blues')
```

### 正弦编码作为旋转

由三角函数的角加法恒等式可知，把位置 $i$ 平移偏移量 $\delta$ 会对每一对频率 $(2m, 2m+1)$ 施加一个只取决于 $\delta$ 的 $2 \times 2$ 旋转：

$$
\begin{bmatrix} \cos(\delta \omega_m) & \sin(\delta \omega_m) \\ -\sin(\delta \omega_m) & \cos(\delta \omega_m) \end{bmatrix}
\begin{bmatrix} p_{i, 2m} \\ p_{i, 2m+1} \end{bmatrix}
= \begin{bmatrix} \sin\left((i+\delta) \omega_m\right) \\ \cos\left((i+\delta) \omega_m\right) \end{bmatrix}
= \begin{bmatrix} p_{i+\delta, 2m} \\ p_{i+\delta, 2m+1} \end{bmatrix}.
$$
:eqlabel:`eq_sinusoidal-rotation`

然而，由于 $\mathbf{p}_i$ 是*加*到 $\mathbf{x}_i$ 上的，带 $\mathbf{A} = \mathbf{W}_q \mathbf{W}_k^\top /
\sqrt{d_h}$ 的双线性注意力分数会展开为四项：

$$
\begin{aligned}
(\mathbf{x}_i + \mathbf{p}_i)^\top \mathbf{A}\, (\mathbf{x}_j + \mathbf{p}_j)
&= \underbrace{\mathbf{x}_i^\top \mathbf{A}\, \mathbf{x}_j}_{\textrm{content--content}}
+ \underbrace{\mathbf{x}_i^\top \mathbf{A}\, \mathbf{p}_j}_{\textrm{content--position}} \\
&\quad + \underbrace{\mathbf{p}_i^\top \mathbf{A}\, \mathbf{x}_j}_{\textrm{position--content}}
+ \underbrace{\mathbf{p}_i^\top \mathbf{A}\, \mathbf{p}_j}_{\textrm{position--position}}.
\end{aligned}
$$
:eqlabel:`eq_pos-four-terms`

两个交叉项把内容与*绝对*位置耦合（随 $i$ 与 $j$ 一起平移而变化），而且即使 $\mathbf{p}_i^\top \mathbf{A}\,
\mathbf{p}_j$ 也要 $\mathbf{A}$ 由 $2 \times 2$ 缩放旋转块组成的块对角矩阵时才纯粹取决于 $j - i$（习题
:exref:`ex_positional-information-additive-codes`）。

## 旋转位置编码
:label:`subsec_pos-rope`

*旋转位置编码*（RoPE）:cite:`Su.Lu.Pan.ea.2021` *乘性*地对查询和键施加位置变换，
使每个分数只取决于相对偏移 $j - i$：

$$
(\mathbf{R}_i \mathbf{q})^\top (\mathbf{R}_j \mathbf{k}) = \mathbf{q}^\top \mathbf{R}_i^\top \mathbf{R}_j \mathbf{k} = \mathbf{q}^\top \mathbf{R}_{j-i} \mathbf{k} \quad \textrm{for all } i, j.
$$
:eqlabel:`eq_rope-goal`

要求 $\mathbf{R}_i^\top \mathbf{R}_j = \mathbf{R}_{j-i}$ 且 $\mathbf{R}_0$ 满秩蕴含：
(1) $\mathbf{R}_0 = \mathbf{I}$（由 $\mathbf{R}_0^\top
\mathbf{R}_0 = \mathbf{R}_0$）；(2) $\mathbf{R}_i^\top \mathbf{R}_i =
\mathbf{I}$，故每个 $\mathbf{R}_i$ 都是正交且保范的；(3) $\mathbf{R}_{i+j} = \mathbf{R}_i \mathbf{R}_j$，故 $\mathbf{R}_i =
\mathbf{R}_1^i$。在合适的正交基中（可吸收进
$\mathbf{W}_q, \mathbf{W}_k$），任何正交矩阵 $\mathbf{R}_1$ 都分解为
$2 \times 2$ 平面旋转。RoPE 把每个查询和键的 $d_h$ 个坐标划分为
$d_h/2$ 对，并把位置 $i$ 处的第 $m$ 对旋转 $i\omega_m$，其中
$\omega_m = 10000^{-2m/d_h}$ (:numref:`fig_rope-rotation`)：

$$
\begin{aligned}
\mathbf{R}_i &= \begin{bmatrix} R(i\omega_0) & & \\ & \ddots & \\ & & R(i\omega_{d_h/2-1}) \end{bmatrix}, \\
R(\alpha) &= \begin{bmatrix} \cos\alpha & -\sin\alpha \\ \sin\alpha & \cos\alpha \end{bmatrix}.
\end{aligned}
$$
:eqlabel:`eq_rope-def`

值不被旋转，从而保证该层的输出对整体位置平移不变。RoPE 是现代开放权重
语言模型的标准位置编码。

![旋转编码按与位置成比例的角度旋转查询和键的每一对二维特征。两个位置平移相同的量（此处平移 3）时，两个向量一起旋转，它们之间的夹角（两幅图中都是 $2\theta + \varphi$）因此注意力分数保持不变。这里 $\theta = \omega_m$ 是第 $m$ 对每前进一个位置转过的角度，$\varphi$ 是未旋转查询与键之间的夹角。](../img/mdl-attention-rope-rotation.svg)
:label:`fig_rope-rotation`

```{.python .input #positional-information-rotary-position-embeddings-1}
%%tab pytorch
def rope_tables(n, d, offset=0, base=10000.0, scale=None,  #@save
                device=None):
    """Cosines and sines, each (n, d/2), of the angles of the positions
    offset, ..., offset + n - 1."""
    pos = torch.arange(n, dtype=torch.float32, device=device) + offset
    omega = base ** (-torch.arange(0, d, 2, device=device) / d)
    if scale is not None:  # One angle factor per pair, shape (d/2,)
        omega = omega * scale
    theta = pos[:, None] * omega[None, :]
    return torch.cos(theta), torch.sin(theta)

def rope(x, offset=0, base=10000.0, scale=None, tables=None):  #@save
    """Rotate feature pairs of x (..., num_steps, d) by position angles;
    tables from rope_tables take the place of offset, base, and scale."""
    if tables is None:
        tables = rope_tables(*x.shape[-2:], offset, base, scale, x.device)
    # Angles in fp32, tables in the dtype of x: bf16 queries stay bf16
    cos, sin = (u.to(x.dtype) for u in tables)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin,
                        x1 * sin + x2 * cos], -1).flatten(-2)
```

```{.python .input #positional-information-rotary-position-embeddings-1}
%%tab jax
def rope_tables(n, d, offset=0, base=10000.0, scale=None):  #@save
    """Cosines and sines, each (n, d/2), of the angles of the positions
    offset, ..., offset + n - 1."""
    pos = jnp.arange(n, dtype=jnp.float32) + offset
    omega = base ** (-jnp.arange(0, d, 2) / d)
    if scale is not None:  # One angle factor per pair, shape (d/2,)
        omega = omega * scale
    theta = pos[:, None] * omega[None, :]
    return jnp.cos(theta), jnp.sin(theta)

def rope(x, offset=0, base=10000.0, scale=None, tables=None):  #@save
    """Rotate feature pairs of x (..., num_steps, d) by position angles;
    tables from rope_tables take the place of offset, base, and scale."""
    if tables is None:
        tables = rope_tables(*x.shape[-2:], offset, base, scale)
    # Angles in fp32, tables in the dtype of x: bf16 queries stay bf16
    cos, sin = (u.astype(x.dtype) for u in tables)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return jnp.stack([x1 * cos - x2 * sin,
                      x1 * sin + x2 * cos], -1).reshape(x.shape)
```

把所有位置平移任意偏移量后，RoPE 分数至多因 float32 舍入而保持不变，而可加正弦分数因 :eqref:`eq_pos-four-terms` 中的内容-位置交叉项而改变 $O(1)$：

```{.python .input #positional-information-rotary-position-embeddings-2}
%%tab pytorch
T, d = 32, 64
q, k = torch.randn(T, d), torch.randn(T, d)

scores = lambda off: rope(q, off) @ rope(k, off).T / math.sqrt(d)
for off in (1, 17, 480):
    print(f'RoPE, all positions shifted by {off:>3}: max score change '
          f'{(scores(off) - scores(0)).abs().max():.1e}')

P = sinusoidal_encoding(600, d)
added = lambda off: (q + P[off:off+T]) @ (k + P[off:off+T]).T / math.sqrt(d)
print(f'additive sinusoidal, shifted by  17: max score change '
      f'{(added(17) - added(0)).abs().max():.1e}')
```

```{.python .input #positional-information-rotary-position-embeddings-2}
%%tab jax
T, d = 32, 64
key_q, key_k = jax.random.split(d2l.get_key())
q, k = jax.random.normal(key_q, (T, d)), jax.random.normal(key_k, (T, d))
# Full float32 matmuls: GPU default (TF32) round-off would hide the check
dot = lambda a, b: jnp.matmul(a, b.T, precision='highest') / math.sqrt(d)

scores = lambda off: dot(rope(q, off), rope(k, off))
for off in (1, 17, 480):
    print(f'RoPE, all positions shifted by {off:>3}: max score change '
          f'{jnp.abs(scores(off) - scores(0)).max():.1e}')

P = sinusoidal_encoding(600, d)
added = lambda off: dot(q + P[off:off+T], k + P[off:off+T])
print(f'additive sinusoidal, shifted by  17: max score change '
      f'{jnp.abs(added(17) - added(0)).max():.1e}')
```

## 距离惩罚与无编码

另有两种方案保持词元、查询和键向量不变：

* **ALiBi**（*带线性偏置的注意力*，:cite:`Press.Smith.Lewis.2022`）
  直接从头 $h \in \{1, \ldots, H\}$ 的因果注意力分数中减去线性距离惩罚：

  $$
  \mathrm{score}_{ij} = \frac{\mathbf{q}_i^\top \mathbf{k}_j}{\sqrt{d_h}} - m_h\,(i - j), \qquad m_h = 2^{-8h/H}.
  $$
  :eqlabel:`eq_alibi-def`

  几何间隔的斜率 $m_h$（例如 $H = 4$ 时为 $1/4, 1/16, 1/64, 1/256$）让不同头拥有不同的
  近期视野，且不需要固定表大小。
* **NoPE**（*无位置编码*，
  :cite:`Kazemnejad.Padhi.Ramamurthy.ea.2023`）完全不添加位置信号，
  仅依靠因果掩码（在位置 $i$ 暴露 $i + 1$ 个键）来打破置换对称性。

## 超出训练长度的外推

为比较这五种方案在分布内与外推到更长上下文时的表现，我们在长度 $L = 128$ 上训练，
并在长度 $128$、$256$、$512$ 上评估困惑度。

### 语言模型 TinyCharLM
:label:`subsec_tinycharlm`

`TinyCharLM` 把 256 个字节值嵌入到宽度 $d = 128$，施加两个因果自注意力块
（$H = 4$ 个宽度为 $d_h = 32$ 的头，没有 MLP 或归一化层，使位置只通过
`pos` 进入），再通过共享的嵌入权重（tied embedding weights）
:cite:`Press.Wolf.2017` 投影回字节 logits。

```{.python .input #positional-information-an-attention-only-language-model}
%%tab pytorch
class TinyCharLM(nn.Module):  #@save
    """Attention-only language model."""
    def __init__(self, vocab_size, num_hiddens=128, num_heads=4, num_blks=2,
                 pos='rope', max_len=512, bias=False):
        super().__init__()
        assert pos in ('learned', 'sinusoidal', 'rope', 'alibi', 'none')
        self.num_heads, self.pos = num_heads, pos
        self.token_emb = nn.Embedding(vocab_size, num_hiddens)
        nn.init.normal_(self.token_emb.weight, std=0.02)
        if pos == 'learned':
            self.pos_emb = nn.Embedding(max_len, num_hiddens)
            nn.init.normal_(self.pos_emb.weight, std=0.02)
        if pos == 'sinusoidal':
            self.register_buffer('P', sinusoidal_encoding(max_len,
                                                          num_hiddens))
        if pos == 'rope':  # Base and per-pair angle factors of the rotation
            self.rope_base = 10000.0
            self.register_buffer('rope_scale',
                                 torch.ones(num_hiddens // num_heads // 2))
        self.blks = nn.ModuleList([nn.ModuleDict(dict(
            qkv=nn.Linear(num_hiddens, 3 * num_hiddens, bias=bias),
            proj=nn.Linear(num_hiddens, num_hiddens, bias=bias)))
            for _ in range(num_blks)])

    def stream(self, X, num_blks=None):
        """Residual stream after the first num_blks blocks (default: all),
        and the attention weights of those blocks."""
        H, maps = self.embed(X), []
        for blk in self.blks[:num_blks]:
            out, weights = self.attend(blk, H)
            H, maps = H + out, maps + [weights]
        return H, maps

    def forward(self, X):
        return F.linear(self.stream(X)[0], self.token_emb.weight)  # Tied

    def attention_weights(self, X):
        """Per-block attention maps, each (batch, num_heads, T, T)."""
        return self.stream(X)[1]
```

```{.python .input #positional-information-an-attention-only-language-model}
%%tab jax
class TinyCharLM(nnx.Module):  #@save
    """Attention-only language model."""
    def __init__(self, vocab_size, num_hiddens=128, num_heads=4, num_blks=2,
                 pos='rope', max_len=512, bias=False, *, rngs):
        assert pos in ('learned', 'sinusoidal', 'rope', 'alibi', 'none')
        self.num_heads, self.pos = num_heads, pos
        init = nnx.initializers.normal(0.02)
        self.token_emb = d2l.Embed(vocab_size, num_hiddens,
                                   embedding_init=init, rngs=rngs)
        if pos == 'learned':
            self.pos_emb = nnx.Embed(max_len, num_hiddens,
                                     embedding_init=init, rngs=rngs)
        if pos == 'sinusoidal':
            self.P = nnx.Cache(sinusoidal_encoding(max_len, num_hiddens))
        if pos == 'rope':  # Base and per-pair angle factors of the rotation
            self.rope_base = 10000.0
            self.rope_scale = nnx.Cache(
                jnp.ones(num_hiddens // num_heads // 2))
        self.blks = nnx.List([nnx.Dict(
            qkv=d2l.Linear(num_hiddens, 3 * num_hiddens, use_bias=bias,
                           rngs=rngs),
            proj=d2l.Linear(num_hiddens, num_hiddens, use_bias=bias,
                            rngs=rngs))
            for _ in range(num_blks)])

    def stream(self, X, num_blks=None):
        """Residual stream after the first num_blks blocks (default: all),
        and the attention weights of those blocks."""
        H, maps = self.embed(X), []
        for blk in self.blks[:num_blks]:
            out, weights = self.attend(blk, H)
            H, maps = H + out, maps + [weights]
        return H, maps

    def __call__(self, X):
        return self.token_emb.attend(self.stream(X)[0])  # Tied output head

    def attention_weights(self, X):
        """Per-block attention maps, each (batch, num_heads, T, T)."""
        return self.stream(X)[1]
```

在 `embed` 中，正弦表按 $1/\sqrt{d}$ 缩放，使它的条目与
$\mathcal{N}(0, 0.02^2)$ 词元嵌入的尺度一致，同时不改变共享的输出 logits：

```{.python .input #positional-information-an-attention-only-language-model-1}
%%tab pytorch
@d2l.add_to_class(TinyCharLM)  #@save
def embed(self, X):
    """Token embeddings plus the absolute position code, if any."""
    H = self.token_emb(X)
    if self.pos == 'learned':
        H = H + self.pos_emb(torch.arange(X.shape[1], device=X.device))
    if self.pos == 'sinusoidal':  # Table scaled to the token embeddings
        H = H + self.P[:X.shape[1]] / math.sqrt(H.shape[-1])
    return H
```

```{.python .input #positional-information-an-attention-only-language-model-1}
%%tab jax
@d2l.add_to_class(TinyCharLM)  #@save
def embed(self, X):
    """Token embeddings plus the absolute position code, if any."""
    H = self.token_emb(X)
    if self.pos == 'learned':
        H = H + self.pos_emb(jnp.arange(X.shape[1]))
    if self.pos == 'sinusoidal':  # Table scaled to the token embeddings
        H = H + self.P[:X.shape[1]] / math.sqrt(H.shape[-1])
    return H
```

在 `attend` 中，RoPE 旋转查询和键，而 ALiBi 把距离偏置
$-m_h(i - j)$ 加到 softmax 前分数上：

```{.python .input #positional-information-an-attention-only-language-model-2}
%%tab pytorch
@d2l.add_to_class(TinyCharLM)  #@save
def alibi(self, T, device):
    """ALiBi bias -m_h (i - j) of every head, (num_heads, T, T)."""
    h = torch.arange(1, self.num_heads + 1, device=device)
    slopes = 2.0 ** (-8.0 * h / self.num_heads)
    pos = torch.arange(T, device=device, dtype=torch.float32)
    return slopes[:, None, None] * (pos[None, :] - pos[:, None])

@d2l.add_to_class(TinyCharLM)  #@save
def attend(self, blk, H):
    """Output of attention block blk on the stream H, and its weights."""
    B, T, D = H.shape
    q, k, v = blk['qkv'](H).chunk(3, -1)
    q, k, v = (u.reshape(B, T, self.num_heads, -1).transpose(1, 2)
               for u in (q, k, v))
    if self.pos == 'rope':
        q = rope(q, base=self.rope_base, scale=self.rope_scale)
        k = rope(k, base=self.rope_base, scale=self.rope_scale)
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    if self.pos == 'alibi':
        scores = scores + self.alibi(T, H.device)
    weights = d2l.masked_softmax(scores, d2l.causal_mask(T, device=H.device))
    out = (weights @ v).transpose(1, 2).reshape(B, T, D)
    return blk['proj'](out), weights
```

```{.python .input #positional-information-an-attention-only-language-model-2}
%%tab jax
@d2l.add_to_class(TinyCharLM)  #@save
def alibi(self, T):
    """ALiBi bias -m_h (i - j) of every head, (num_heads, T, T)."""
    h = jnp.arange(1, self.num_heads + 1)
    slopes = 2.0 ** (-8.0 * h / self.num_heads)
    pos = jnp.arange(T, dtype=jnp.float32)
    return slopes[:, None, None] * (pos[None, :] - pos[:, None])

@d2l.add_to_class(TinyCharLM)  #@save
def attend(self, blk, H):
    """Output of attention block blk on the stream H, and its weights."""
    B, T, D = H.shape
    q, k, v = jnp.split(blk['qkv'](H), 3, axis=-1)
    q, k, v = (u.reshape(B, T, self.num_heads, -1).swapaxes(1, 2)
               for u in (q, k, v))
    if self.pos == 'rope':
        q = rope(q, base=self.rope_base, scale=self.rope_scale[...])
        k = rope(k, base=self.rope_base, scale=self.rope_scale[...])
    scores = q @ k.swapaxes(-2, -1) / math.sqrt(q.shape[-1])
    if self.pos == 'alibi':
        scores = scores + self.alibi(T)
    weights = d2l.masked_softmax(scores, d2l.causal_mask(T))
    out = (weights @ v).swapaxes(1, 2).reshape(B, T, D)
    return blk['proj'](out), weights
```

### 实验
:label:`subsec_pos-experiment`

我们对每种方案训练三个随机种子，在 `d2l.WikiText103` 的 128 字节窗口上各做
$3{,}000$ 步 AdamW（:numref:`subsec_tinylm`）。

```{.python .input #positional-information-the-experiment-1}
%%tab pytorch
data = d2l.WikiText103(batch_size=64, num_steps=128)
schemes = ('learned', 'sinusoidal', 'rope', 'alibi', 'none')

def train_tiny(**kwargs):
    """A TinyCharLM after 3000 steps, and its final training loss."""
    model = TinyCharLM(len(data.vocab), **kwargs)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3,
                                  weight_decay=0.0)
    return model, d2l.final_loss(d2l.train_steps(model, data, optimizer,
                                                 3000))

runs = {}  # Three independently initialized models per scheme
for pos in schemes:
    trained = [train_tiny(pos=pos) for _ in range(3)]
    runs[pos] = [model for model, _ in trained]
    print(f'{pos:>10}: final training loss '
          + ', '.join(f'{loss:.2f}' for _, loss in trained))
models = {pos: ms[0] for pos, ms in runs.items()}  # The first run of each
```

```{.python .input #positional-information-the-experiment-1}
%%tab jax
data = d2l.WikiText103(batch_size=64, num_steps=128)
schemes = ('learned', 'sinusoidal', 'rope', 'alibi', 'none')

def train_tiny(**kwargs):
    """A TinyCharLM after 3000 steps, and its final training loss."""
    model = TinyCharLM(len(data.vocab), **kwargs,
                       rngs=nnx.Rngs(d2l.get_key()))
    optimizer = nnx.Optimizer(model, optax.adamw(1e-3, weight_decay=0.0),
                              wrt=nnx.Param)
    return model, d2l.final_loss(d2l.train_steps(model, data, optimizer,
                                                 3000))

runs = {}  # Three independently initialized models per scheme
for pos in schemes:
    trained = [train_tiny(pos=pos) for _ in range(3)]
    runs[pos] = [model for model, _ in trained]
    print(f'{pos:>10}: final training loss '
          + ', '.join(f'{loss:.2f}' for _, loss in trained))
models = {pos: ms[0] for pos, ms in runs.items()}  # The first run of each
```

我们在相同的验证字节上评估验证困惑度，这些字节被重新组合成 $n \in \{128, 256, 512\}$ 的窗口，
同时给出一个闭式的字节双元基线。

```{.python .input #positional-information-the-experiment-3}
%%tab pytorch, jax
train_len, batch = data.num_steps, 16
contexts = (train_len, 2 * train_len, 4 * train_len)
block = batch * max(contexts)  # Whole minibatches at every context
num_bytes = (len(data.val) - 1) // block * block
X, Y = data.windows(data.val, range(0, num_bytes, train_len))
eval_sets = {}
for n in contexts:  # The same bytes, regrouped into windows of n
    Xn, Yn = X.reshape(-1, n), Y.reshape(-1, n)
    eval_sets[n] = [(Xn[i:i + batch], Yn[i:i + batch])
                    for i in range(0, len(Xn), batch)]

def perplexities(model):
    return [d2l.lm_perplexity(model, eval_sets[n]) for n in contexts]

def mean_range(values):
    """Mean and (min-max) of the runs, one column of the table."""
    return f'{np.mean(values):5.1f} ({min(values):.1f}-{max(values):.1f})'

ppls = {pos: [perplexities(model) for model in ms] for pos, ms in runs.items()}
print(f'{num_bytes:,} validation bytes, mean (min-max) of three runs')
print(f'{"context":>10}: ' + ''.join(f'{n:>18}' for n in contexts))
for pos in schemes:  # zip(*...) turns runs x contexts into contexts x runs
    print(f'{pos:>10}: '
          + ''.join(f'{mean_range(col):>18}' for col in zip(*ppls[pos])))
```

为给这些数值一个参照，我们在相同的验证窗口上计算精确的字节级双元困惑度，
方法是基于训练语料上 Laplace 平滑的经验转移计数：

```{.python .input #positional-information-byte-bigram-baseline}
%%tab pytorch, jax
V = len(data.vocab)
counts = np.ones((V, V))  # Byte pair counts, plus one for unseen pairs
for s in range(0, len(data.train) - 1, 10**7):  # Chunks of 10^7 bytes
    a = data.train[s:s + 10**7 + 1].astype(np.int64)
    counts += np.bincount(a[:-1] * V + a[1:], minlength=V * V).reshape(V, V)
bigram = counts / counts.sum(1, keepdims=True)  # P(next byte | this byte)
x, y = np.asarray(X).reshape(-1), np.asarray(Y).reshape(-1)
print(f'byte bigram: perplexity {np.exp(-np.log(bigram[x, y]).mean()):.1f}')
```

在训练长度（$n = 128$）上，RoPE 取得最低的困惑度
（$7.3$），领先于 learned（$9.6$）、sinusoidal（$9.7$--$9.8$）和 ALiBi（$9.9$--$10.0$），
它们都优于字节双元基线（$11.6$）；NoPE 在这个只有两个块的小模型中仍停留在双元水平。

在 $n = 512$ 上，三种表示会遇到越界值的方案性能急剧下降：learned 嵌入碰到未经训练的行（$128$--$511$），
sinusoidal 的慢速列取到未见过的值，RoPE 的低频对旋转到训练期间从未见过的角度。ALiBi 的困惑度
保持在 $9.9$ 不变。为弄清原因，我们测量 ALiBi 的四个头把多少注意力权重放在距离
$\ge 128$ 的键上，并与屏蔽掉所有距离 $\ge 128$ 的键作比较：

```{.python .input #positional-information-alibi-weight-beyond-the-window}
%%tab pytorch
alibi_model, T = models['alibi'], max(contexts)
device = next(alibi_model.parameters()).device
X_eval = eval_sets[T][0][0].to(device)  # 16 windows of 512 bytes
i = torch.arange(T, device=device)
far = i[:, None] - i[None, :] >= train_len  # Offsets never trained on

def far_weight(weights):
    """Per head: mean weight on far keys, over queries from train_len on."""
    return (weights * far).sum(-1)[..., train_len:].mean((0, -1)).tolist()

with torch.inference_mode():
    maps = alibi_model.attention_weights(X_eval)
    bias_only = d2l.masked_softmax(alibi_model.alibi(T, device)[None],
                                   d2l.causal_mask(T, device=device))
print(f'{"head":>10}: ' + ''.join(f'{h:>9}' for h in range(1, 5)))
for name, weights in [('bias alone', bias_only)] + [
        (f'block {b}', w) for b, w in enumerate(maps, 1)]:
    print(f'{name:>10}: ' + ''.join(f'{w:9.3f}' for w in far_weight(weights)))
```

```{.python .input #positional-information-alibi-weight-beyond-the-window}
%%tab jax
alibi_model, T = models['alibi'], max(contexts)
X_eval = eval_sets[T][0][0]  # 16 windows of 512 bytes
i = jnp.arange(T)
far = i[:, None] - i[None, :] >= train_len  # Offsets never trained on

def far_weight(weights):
    """Per head: mean weight on far keys, over queries from train_len on."""
    return (weights * far).sum(-1)[..., train_len:].mean((0, -1)).tolist()

maps = alibi_model.attention_weights(X_eval)
bias_only = d2l.masked_softmax(alibi_model.alibi(T)[None], d2l.causal_mask(T))
print(f'{"head":>10}: ' + ''.join(f'{h:>9}' for h in range(1, 5)))
for name, weights in [('bias alone', bias_only)] + [
        (f'block {b}', w) for b, w in enumerate(maps, 1)]:
    print(f'{name:>10}: ' + ''.join(f'{w:9.3f}' for w in far_weight(weights)))
```

我们用 `WindowedALiBi` 直接验证这一点：它复制训练好的 ALiBi 权重，并在长度
$T = 512$ 评估时硬屏蔽掉所有距离 $\ge 128$ 的键（`window=train_len`）：

```{.python .input #positional-information-alibi-without-far-keys}
%%tab pytorch
class WindowedALiBi(TinyCharLM):
    """ALiBi whose queries see only the window most recent keys."""
    def __init__(self, *args, window, **kwargs):
        super().__init__(*args, **kwargs)
        self.window = window

    def alibi(self, T, device):
        i = torch.arange(T, device=device)
        return super().alibi(T, device).masked_fill(
            i[:, None] - i[None, :] >= self.window, -math.inf)

full, windowed = [], []
for model in runs['alibi']:
    model_w = WindowedALiBi(len(data.vocab), pos='alibi',
                            window=train_len).to(device)
    model_w.load_state_dict(model.state_dict())  # Same trained weights
    full.append(d2l.lm_perplexity(model, eval_sets[T]))
    windowed.append(d2l.lm_perplexity(model_w, eval_sets[T]))
for name, ppl in ('all keys', full), (f'keys < {train_len} back', windowed):
    print(f'{name:>16}: perplexity at {T} {mean_range(ppl)}')
```

```{.python .input #positional-information-alibi-without-far-keys}
%%tab jax
class WindowedALiBi(TinyCharLM):
    """ALiBi whose queries see only the window most recent keys."""
    def __init__(self, *args, window, **kwargs):
        super().__init__(*args, **kwargs)
        self.window = window

    def alibi(self, T):
        i = jnp.arange(T)
        return jnp.where(i[:, None] - i[None, :] >= self.window, -jnp.inf,
                         super().alibi(T))

full, windowed = [], []
for model in runs['alibi']:
    model_w = WindowedALiBi(len(data.vocab), pos='alibi', window=train_len,
                            rngs=nnx.Rngs(d2l.get_key()))
    nnx.update(model_w, nnx.state(model))  # Same trained weights
    full.append(d2l.lm_perplexity(model, eval_sets[T]))
    windowed.append(d2l.lm_perplexity(model_w, eval_sets[T]))
for name, ppl in ('all keys', full), (f'keys < {train_len} back', windowed):
    print(f'{name:>16}: perplexity at {T} {mean_range(ppl)}')
```

屏蔽掉所有距离 $\ge 128$ 的键后，ALiBi 的困惑度不变：陡峭的头本来就已经忽略远处的键，
温和的头算的是一个宽泛的近期加权平均，从 128 之外的字节得不到任何增益。因此，一条平缓的外推曲线
只能说明某种方案在远处键上不会失灵，并不必然说明它能从远处键中提取长程信息。

### 扩展已训练模型的上下文
:label:`subsec_pos-context-extension`

为什么 RoPE 在超过训练长度 $L = 128$ 后会失灵，我们又该如何修复？对头宽度
$d_h = 32$，16 个坐标对的周期为 $2\pi / \omega_m = 2\pi \cdot 10000^{m/16}$。前 6 个*快速*对的周期
$\le 112 < 128$，在训练窗口内已经转过一整圈；其余 10 个*慢速*对周期从 $199$ 到
$35{,}000$，在 $n = 512$ 时旋转到未见过的角度区域。

*位置插值* :cite:`Chen.Wong.Chen.ea.2023` 把所有角度按
$128 / 512 = 1/4$ 缩放，把新的上下文范围映射回训练区间
$[0, 128)$。然而，在不做微调的情况下缩放快速对会破坏区分相邻字节所需的
局部相位差。保持快速对不动、只缩放*慢速*对——*YaRN* :cite:`Peng.Quesnelle.Fan.ea.2024` 与
*NTK 感知缩放*（把基 $b \mapsto b\, s^{d_h/(d_h - 2)}$ 增大）的核心思想——
以零训练成本恢复大部分外推困惑度：

```{.python .input #positional-information-extending-a-trained-model-s-context}
%%tab pytorch
rope_model = models['rope']
d_head = 2 * rope_model.rope_scale.numel()
periods = (2 * math.pi
           * rope_model.rope_base ** (torch.arange(0, d_head, 2) / d_head))
slow = periods > train_len
print(f'{int(slow.sum())} of {d_head // 2} pairs have periods above '
      f'{train_len}')
ones = torch.ones(d_head // 2)
shrink = train_len / max(contexts)  # Longest context into the trained one
factors = {'unscaled': ones, 'all pairs': ones * shrink,
           'slow pairs': torch.where(slow, ones * shrink, ones)}
print(f'{"context":>10}: ' + ''.join(f'{n:>18}' for n in contexts))
for name, factor in factors.items():  # Each of the three trained RoPE runs
    ppl = []
    for rope_model in runs['rope']:
        rope_model.rope_scale.copy_(factor)
        ppl.append(perplexities(rope_model))
        rope_model.rope_scale.copy_(ones)
    print(f'{name:>10}: ' + ''.join(f'{mean_range(col):>18}'
                                    for col in zip(*ppl)))
```

```{.python .input #positional-information-extending-a-trained-model-s-context}
%%tab jax
rope_model = models['rope']
d_head = 2 * rope_model.rope_scale.shape[0]
periods = (2 * math.pi
           * rope_model.rope_base ** (jnp.arange(0, d_head, 2) / d_head))
slow = periods > train_len
print(f'{int(slow.sum())} of {d_head // 2} pairs have periods above '
      f'{train_len}')
ones = jnp.ones(d_head // 2)
shrink = train_len / max(contexts)  # Longest context into the trained one
factors = {'unscaled': ones, 'all pairs': ones * shrink,
           'slow pairs': jnp.where(slow, ones * shrink, ones)}
print(f'{"context":>10}: ' + ''.join(f'{n:>18}' for n in contexts))
for name, factor in factors.items():  # Each of the three trained RoPE runs
    ppl = []
    for rope_model in runs['rope']:
        rope_model.rope_scale[...] = factor
        ppl.append(perplexities(rope_model))
        rope_model.rope_scale[...] = ones
    print(f'{name:>10}: ' + ''.join(f'{mean_range(col):>18}'
                                    for col in zip(*ppl)))
```

只对慢速对重新缩放，不更新任何权重便把长度 512 的困惑度从约 $27$ 降到约
$9$，而在目标长度上的简短微调可以消除剩余的差距（习题
:exref:`ex_positional-information-position-interpolation`）。

## 总结

未掩码的自注意力是置换等变的，对每个词元置换 $\boldsymbol{\Pi}$ 都满足
$f(\boldsymbol{\Pi} \mathbf{X}) = \boldsymbol{\Pi} f(\mathbf{X})$。可加位置嵌入（learned 或
sinusoidal）在输入处打破这一对称性，但引入了与绝对索引绑定的内容-位置交叉项，
并在超出训练长度后性能下降。要求注意力分数只取决于相对偏移 $j - i$，会对查询和键
施加正交平面旋转（*RoPE*），而 *ALiBi* 减去逐头的线性距离惩罚 $-m_h(i - j)$。
在训练窗口之外，RoPE 的退化集中在波长超过训练长度的低频坐标对上，而只对慢速对做插值、
保持高频对不变，即可恢复长上下文性能。

## 练习

1. **不同位置，不同编码。** 设 $\mathbf{p}_i$ 是宽度为 $d$ 的正弦表
   :eqref:`eq_sinusoidal-def` 的第 $i$ 行，频率为
   $\omega_m = 1/10000^{2m/d}$。
    1. 证明
       $$\mathbf{p}_i^\top \mathbf{p}_{i+\delta} = \sum_{m=0}^{d/2-1} \cos(\delta\,\omega_m),$$
       并由此推导 $\|\mathbf{p}_i - \mathbf{p}_{i+\delta}\|^2$，
       得出这两个量都只取决于偏移量 $\delta$。
    1. 得出结论：$\mathbf{p}_i = \mathbf{p}_{i'}$ 仅当
       $(i - i')\,\omega_m$ 对每个 $m$ 都是 $2\pi$ 的整数倍，而且
       无论 `max_len` 取何值，两个不同的整数位置都不会共享同一行。
    1. 最快的对周期为 $2\pi$，因此在接近 $2\pi$ 整数倍的整数偏移处它会近似重复。
       找出偏移 $\delta < 512$ 中其角度最接近 $2\pi$ 整数倍的那一个，并给出
       残差角度。对 $d = 32$，比较该偏移处与 $\delta = 1$ 处的
       $\|\mathbf{p}_i - \mathbf{p}_{i+\delta}\|$，说明是哪些对把近似重复的
       两个位置拉开，并把答案与 :numref:`subsec_pos-sinusoidal` 的二进制计数联系起来。
   :exlabel:`ex_positional-information-distinct-positions-distinct-codes`

1. **打分中的可加编码。** 在 :numref:`subsec_pos-sinusoidal` 的可加编码下，
   首层的一个头按 :eqref:`eq_pos-four-terms` 的四项对位置 $i$ 与 $j$ 处的
   输入打分，其中 $\mathbf{A} = \mathbf{W}_q \mathbf{W}_k^\top / \sqrt{d_h}$。
    1. 设 $\mathbf{J}$ 为平面绕 $\pi/2$ 的旋转。利用
       :eqref:`eq_sinusoidal-rotation`，证明当 $\mathbf{A}$ 块对角、每个频率对对应一个
       $2 \times 2$ 块 $a_m \mathbf{I} + b_m \mathbf{J}$ 时，位置-位置项
       $\mathbf{p}_i^\top \mathbf{A}\, \mathbf{p}_j$ 只取决于
       $j - i$。习题 :exref:`ex_positional-information-distinct-positions-distinct-codes`
       处理 $\mathbf{A} = \mathbf{I}$ 的情形。再证明 $\mathbf{A}$ 中任何耦合两个不同频率对的
       单个非零元都会破坏这一性质。
    1. 判定内容-位置项
       $\mathbf{x}_i^\top \mathbf{A}\, \mathbf{p}_j$ 在 $j$ 每次平移时何时不变。
       利用该答案解释 :numref:`subsec_pos-rope` 平移测试中可加编码的分数变化，
       以及 RoPE 为什么没有内容-位置项。
   :exlabel:`ex_positional-information-additive-codes`

1. [code] **外推在哪里失效。** :numref:`subsec_pos-experiment` 在上下文 512 处的困惑度
   对每条序列的所有位置上的损失取平均。
    1. 数值检查：五个模型中，长度 512 序列的 0 到 127 位置的 logits 与仅用其前 128 个
       词元计算出的结果一致（至多浮点舍入误差）。`TinyCharLM` 的哪两个性质保证这对每种方案都成立？
    1. 对五个模型计算长度 512 序列每个位置的验证损失，按 16 个位置一组取平均，
       并对位置作图。对每种方案，曲线在何处离开 128 位置以下所维持的水平？
       损失在 128 位置处跃升还是逐渐增长？
    1. 通过在覆盖 `attend` 的子类中给因果掩码加带约束，把 `models['rope']` 的每个查询
       限制到最近的 128 个键（含自身），把训练好的权重复制进去，并重复测量。比较
       128 位置之外的加窗曲线在它之下的未加窗曲线。超过 127 的偏移能解释 RoPE 在
       上下文 512 的退化吗？
   :exlabel:`ex_positional-information-where-extrapolation-fails`

1. **保持对称性的偏置。** ● 设固定矩阵
   $\mathbf{B} \in \mathbb{R}^{n \times n}$ 在 softmax 之前加到证明的分数矩阵
   $\mathbf{S}$ 上，于是自注意力层 (:numref:`sec_multihead-attention`) 计算
   $\mathrm{softmax}(\mathbf{S} + \mathbf{B})\, \mathbf{X}\mathbf{W}_v$。
    1. 证明命题对满足 $\boldsymbol{\Pi}^\top \mathbf{B}
       \boldsymbol{\Pi} = \mathbf{B}$ 的每个置换矩阵
       $\boldsymbol{\Pi}$ 仍成立。
    1. 找出对所有置换都满足该条件的全部矩阵 $\mathbf{B}$，并描述各自如何改变注意力权重。
    1. 没有因果掩码时，:eqref:`eq_alibi-def` 的 ALiBi 偏置对称地扩展为
       $B_{ij} = -m_h\,|i - j|$。确定保持该矩阵的置换，并说明这对收到该偏置、
       没有其他位置信号的未掩码层意味着什么。解释为什么 :eqref:`eq_alibi-def`
       的因果 ALiBi 不具备这种对称性。

1. **RoPE 中的偏移偏好。** ● 把查询 $\mathbf{q}$ 和键
   $\mathbf{k}$ 拆成 :eqref:`eq_rope-def` 作用的 $d_h/2$ 个二维对
   $\mathbf{q}^{(m)}, \mathbf{k}^{(m)} \in \mathbb{R}^2$，并令
   $\delta = j - i$ 为键位置 $j$ 相对查询位置 $i$ 的偏移。
    1. 证明 RoPE 分数 :eqref:`eq_rope-goal` 等于
       $$\sum_{m=0}^{d_h/2-1} \|\mathbf{q}^{(m)}\|\, \|\mathbf{k}^{(m)}\| \cos(\delta\,\omega_m - \psi_m),$$
       其中 $\psi_m$ 是从 $\mathbf{k}^{(m)}$ 到 $\mathbf{q}^{(m)}$ 的角度
       （:numref:`fig_rope-rotation` 中 $\varphi$ 的相反符号）。
    1. 选择角度 $\psi_m$，使每对都在偏移 $\delta = -1$（上一个词元）处贡献最大值。
       在所有乘积 $\|\mathbf{q}^{(m)}\|\, \|\mathbf{k}^{(m)}\|$ 都等于 $c$ 的条件下，
       证明作为 $\delta$ 函数的分数是习题
       :exref:`ex_positional-information-distinct-positions-distinct-codes` 中宽度为
       $d_h$ 的正弦表的内积 $\mathbf{p}_i^\top
       \mathbf{p}_{i+\delta}$ 的平移副本的 $c$ 倍。
    1. 取 $d_h = 32$、查询位于位置 127，它关注的偏移为
       $\delta = -127, \ldots, 0$。设注意力 logits 等于这些分数（把因子
       $1/\sqrt{d_h}$ 吸收进 $c$）。找出 $-1$ 拿到一半 softmax 权重时的
       $c$，并确定与它竞争最激烈的偏移。哪些对决定了 $-1$ 处分数与其邻居处分数之间的差距？
   :exlabel:`ex_positional-information-offset-preference-rope`

1. [extended] **位置插值。** ● :numref:`subsec_pos-context-extension` 最后那个单元格
   在不做任何训练的情况下对训练好的 RoPE 模型重新缩放角度。本题解释其结果，
   加入 NTK 感知缩放的基变换，并用微调补全配方。
    1. 证明在训练偏移 0 到 127 内转过一整圈的对，已经在模 $2\pi$ 意义下以
       $\omega_m/2$ 的精度见过更长的偏移所产生的每个角度。计算习题
       :exref:`ex_positional-information-offset-preference-rope` 中 $-1$ 处分数与其邻居处分数之间的差距，
       对 $d_h = 32$，分别考察重新缩放前、按 $128/512$ 统一重新缩放后、以及只重新缩放
       周期超过 128 个位置的那些对之后。把结果与单元格中上下文 128 处的困惑度联系起来。
    1. 证明基 $b' = b\, s^{d_h/(d_h-2)}$ 使 $\omega_0$ 不变，并把 $\omega_{d_h/2-1}$ 除以 $s$。
       把 `models['rope']` 的 `rope_base` 设为 $s = 4$ 时的这个基，
       不训练地在 128、256、512 评估，并与单元格中的两种重新缩放比较。
    1. 在上下文 512 上微调几百步，用
       `d2l.WikiText103(batch_size=16, num_steps=512)`，
       分别对单元格的两种重新缩放、各自从训练好的 `models['rope']` 的副本出发。
       在 128、256、512 重新评估，并与未缩放模型以及 :numref:`subsec_pos-experiment`
       实验中相同长度的 ALiBi 模型比较。
   :exlabel:`ex_positional-information-position-interpolation`

[Discussions](https://d2l.discourse.group/t/36771)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §10.4]{.kicker}

位置信息：正弦、可学习、RoPE 与 ALiBi<br>**置换等变性 · 绝对嵌入 · 旋转嵌入（RoPE） · ALiBi 与 NoPE · 长度外推**
:::
:::

::: {.slide title="为什么单靠自注意力对词序是盲的"}
[Motivation]{.kicker}

::: {.cols .vc}
::: {.col}
- **词序盲视：** 句子 *"dog bites man"* 与 *"man bites dog"* 包含同样的三个词；经过未掩码自注意力后，它们在置换位置产生完全相同的输出向量。
- **长度外推挑战：** GPT-2 small 之类的模型学习一张固定的 $1{,}024$ 个位置向量的查找表——词元 $1{,}025$ 没有训练过的表示。
- **我们的目标：** 注入能保持相对距离、并能外推到训练上下文长度之外的位置信息。
:::

::: {.col .fig .big}
@fig:ch10-attn-pos-order-blindness
:::
:::
:::

::: {.slide title="定理：未掩码自注意力是等变的"}
[Permutation Symmetry]{.kicker}

::: {.cols .vc}
::: {.col}
- **置换等变性：** 对任意 $n \times n$ 置换矩阵 $\boldsymbol{\Pi}$（$\boldsymbol{\Pi}^\top \boldsymbol{\Pi} = \mathbf{I}$）：
  $$f(\boldsymbol{\Pi}\mathbf{X}) = \boldsymbol{\Pi} f(\mathbf{X})$$
- **四步机制：** 按行的投影与 $\boldsymbol{\Pi}$ 可交换，分数变换为 $\boldsymbol{\Pi}\mathbf{S}\boldsymbol{\Pi}^\top$，按行的 softmax 保持 $\boldsymbol{\Pi}\mathbf{A}\boldsymbol{\Pi}^\top$，乘以 $\boldsymbol{\Pi}\mathbf{V}$ 消掉 $\boldsymbol{\Pi}^\top\boldsymbol{\Pi} = \mathbf{I}$。
- **深度不变性：** 堆叠任意数量的未掩码注意力和 MLP 层都保持置换等变性。
:::

::: {.col .fig}
@fig:ch10-attn-pos-equivariance
:::
:::
:::

::: {.slide title="在代码中验证置换等变性"}
[Empirical Check]{.kicker}

把 $8$ 个随机词元向量先经过随机置换、再通过一个 $4$ 头的 `MultiHeadAttention` 层，输出与置换前一致（至多 `float32` 舍入误差）：

@positional-information-attention-ignores-order

::: {.d2l-note}
注意，**因果掩码**即使没有位置向量（**NoPE**）也会破坏置换对称性，因为查询 $i$ 平均其 $i + 1$ 个前驱词元。
:::
:::

::: {.slide title="绝对位置嵌入：可学习表"}
[Absolute Encodings]{.kicker}

::: {.cols .vc}
::: {.col}
- **在输入处打破对称性：** 把位置向量 $\mathbf{p}_i \in \mathbb{R}^d$（$\mathbf{P}$ 的第 $i$ 行）加到每个词元 $\mathbf{x}_i$ 上即破坏等变性：
  $$\boldsymbol{\Pi}\mathbf{X} + \mathbf{P} \neq \boldsymbol{\Pi}(\mathbf{X} + \mathbf{P})$$
- **可学习位置表（BERT、GPT-2）：** 把 $\mathbf{P} \in \mathbb{R}^{L_{\max} \times d}$ 视为自由参数矩阵。
- **零梯度外推失效：** 在长度 $L = 128$ 上训练时，行 $128, \ldots, L_{\max}-1$ 收不到梯度，仍是随机噪声。
:::

::: {.col .fig}
@fig:ch10-attn-pos-learned-table
:::
:::
:::

::: {.slide title="跨频率的正弦位置编码"}
[Deterministic Absolute Codes]{.kicker}

::: {.cols .vc}
::: {.col}
- Vaswani 等人（2017）用 $d/2$ 个几何间隔频率 $\omega_m = 10000^{-2m/d}$ 的正弦和余弦填充 $\mathbf{P} \in \mathbb{R}^{n \times d}$ 的第 $i$ 行：
  $$p_{i, 2m} = \sin(i\,\omega_m)$$
  $$p_{i, 2m+1} = \cos(i\,\omega_m)$$
- **几何波长：** 周期 $2\pi / \omega_m$ 从 $2\pi \approx 6.28$ 个词元（$m = 0$）推进到 $2\pi \times 10^4$ 个词元（$d = 32$ 时 $m = d/2 - 1$ 约 $35{,}000$）。
:::

::: {.col .fig}
@!positional-information-sinusoidal-encodings-1
:::
:::
:::

::: {.slide title="正弦波：连续的二进制计数器"}
[Multi-Scale Geometry]{.kicker}

::: {.cols .vc}
::: {.col}
- **连续二进制计数器：** 二进制中最低位每步翻转，下一位每 2 步，再下一位每 4 步。正弦列对在单位圆上以同样的方式平滑实现。
- **只取决于偏移的内积：** 两行正弦位置向量的点积只取决于它们的相对偏移 $\delta$：
  $$\mathbf{p}_i^\top \mathbf{p}_{i+\delta} = \sum_{m=0}^{d/2-1} \cos(\delta\,\omega_m)$$
:::

::: {.col .fig}
@!positional-information-sinusoidal-encodings-3
:::
:::
:::

::: {.slide title="位置平移即 2×2 平面旋转"}
[Trigonometric Shift Identity]{.kicker}

::: {.cols .vc}
::: {.col}
- **线性偏移算子：** 由角加法恒等式，平移 $i \mapsto i + \delta$ 施加一个*只*取决于 $\delta$ 的 $2 \times 2$ 旋转：
  $$\begin{bmatrix} \cos(\delta \omega_m) & \sin(\delta \omega_m) \\ -\sin(\delta \omega_m) & \cos(\delta \omega_m) \end{bmatrix} \begin{bmatrix} \sin(i \omega_m) \\ \cos(i \omega_m) \end{bmatrix} = \begin{bmatrix} p_{i+\delta, 2m} \\ p_{i+\delta, 2m+1} \end{bmatrix}$$
- **相对偏移存在于 $\mathbf{P}$ 之内：** 对每个频率对 $m$，$i + \delta$ 处的编码是 $i$ 处编码的固定线性旋转。
:::

::: {.col .fig}
@fig:ch10-attn-pos-planar-rotation
:::
:::
:::

::: {.slide title="为什么加位置向量会污染分数"}
[The Four-Term Expansion]{.kicker}

::: {.cols .vc}
::: {.col}
- **展开 $(\mathbf{x}_i + \mathbf{p}_i)^\top \mathbf{A}\,(\mathbf{x}_j + \mathbf{p}_j)$**，其中 $\mathbf{A} = \mathbf{W}_q \mathbf{W}_k^\top / \sqrt{d_h}$，得到四个双线性项。
- **绝对交叉项耦合：** 交叉项 $\mathbf{x}_i^\top \mathbf{A}\,\mathbf{p}_j$ 与 $\mathbf{p}_i^\top \mathbf{A}\,\mathbf{x}_j$ 直接把词元内容与*绝对*位置向量耦合，随 $i$ 与 $j$ 一起平移而变化。
- **跨频率混合：** 当 $\mathbf{A}$ 混合不同的频率对时，连 $\mathbf{p}_i^\top \mathbf{A}\,\mathbf{p}_j$ 都会失去平移不变性。
:::

::: {.col .fig .big}
@fig:ch10-attn-pos-four-terms
:::
:::
:::

::: {.slide title="由相对偏移不变性推导 RoPE"}
[Rotary Position Embeddings (RoPE)]{.kicker}

不再把 $\mathbf{p}_i$ 加到 $\mathbf{x}_i$ 上，**旋转位置编码**（Su 等人，2021）通过矩阵 $\mathbf{R}_i$ *乘性*地变换查询和键，使每个内积只取决于 $j - i$：

$$(\mathbf{R}_i \mathbf{q})^\top (\mathbf{R}_j \mathbf{k}) = \mathbf{q}^\top (\mathbf{R}_i^\top \mathbf{R}_j)\,\mathbf{k} = \mathbf{q}^\top \mathbf{R}_{j-i}\,\mathbf{k} \qquad \forall\, i, j$$

- **1. 零处为恒等（$i = j = 0$）：** $\mathbf{R}_0^\top \mathbf{R}_0 = \mathbf{R}_0$；要求满秩迫使 $\mathbf{R}_0 = \mathbf{I}$。
- **2. 正交性（$i = j$）：** $\mathbf{R}_i^\top \mathbf{R}_i = \mathbf{R}_0 = \mathbf{I}$，故每个 $\mathbf{R}_i$ 都正交且保持查询/键的范数。
- **3. 群同态：** $\mathbf{R}_{-i} = \mathbf{R}_i^\top$ 与 $\mathbf{R}_{i+j} = \mathbf{R}_i \mathbf{R}_j$ 迫使 $\mathbf{R}_i = \mathbf{R}_1^i$（一个正交生成元 $\mathbf{R}_1$ 的幂，分解为 $2 \times 2$ 平面旋转）。
:::

::: {.slide title="RoPE：块对角 2×2 平面旋转"}
[Geometry of RoPE]{.kicker}

::: {.cols .vc}
::: {.col}
- 把 $\mathbf{q}, \mathbf{k} \in \mathbb{R}^{d_h}$ 划分成 $d_h/2$ 个坐标对 $(2m, 2m+1)$，并在位置 $i$ 把第 $m$ 对旋转角度 $i\,\omega_m$，其中 $\omega_m = 10000^{-2m/d_h}$：
  $$R(i\omega_m) = \begin{bmatrix} \cos(i\omega_m) & -\sin(i\omega_m) \\ \sin(i\omega_m) & \cos(i\omega_m) \end{bmatrix}$$
- **平移不变性：** 两个位置都平移 $+3$ 时，$\mathbf{q}$ 与 $\mathbf{k}$ 旋转相同角度 $3\omega_m$，它们之间的夹角（及其点积）保持不变。
- **值保持不旋转：** 只有查询和键被旋转，保持值向量对平移不变。
:::

::: {.col .fig}
![RoPE 按与位置成比例的角度旋转每一对二维特征，在平移下保持相对夹角。](../img/mdl-attention-rope-rotation.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="实现 RoPE 并检验平移不变性"}
[Code & Verification]{.kicker}

::: {.cols .vc}
::: {.col}
- `rope` 把偶数（`0::2`）与奇数（`1::2`）坐标分开，用换算为 `x.dtype` 的 `float32` 角度施加 $2 \times 2$ 旋转，再把各对交错回去。
- 把全部 32 个位置平移 $1$、$17$ 或 $480$，RoPE 分数只因 `float32` 舍入而改变（$\sim 10^{-6}$ 到 $10^{-5}$），而可加正弦分数改变 $2.7$。
:::

::: {.col .fig}
@!positional-information-rotary-position-embeddings-2
:::
:::
:::

::: {.slide title="距离惩罚（ALiBi）与仅掩码（NoPE）"}
[Alternative Schemes]{.kicker}

::: {.cols .vc}
::: {.col}
- **ALiBi（Press 等人，2022）：** 从头 $h$ 的 softmax 前因果分数中减去线性距离惩罚：
  $$\mathrm{score}_{ij}^{(h)} = \frac{\mathbf{q}_i^\top \mathbf{k}_j}{\sqrt{d_h}} - m_h\,(i - j), \quad m_h = 2^{-8h/H}$$
- **多视野斜率：** 陡峭的头（$m_1 = 1/4$）聚焦局部，温和的头（$m_4 = 1/256$）做宽泛整合。
- **NoPE（Kazemnejad 等人，2023）：** 完全依靠因果掩码（在位置 $i$ 暴露 $i + 1$ 个键）来打破对称性。
:::

::: {.col .fig}
@fig:ch10-attn-pos-alibi-slopes
:::
:::
:::

::: {.slide title="TinyCharLM 中的五种位置方案"}
[Experimental Architecture]{.kicker}

::: {.cols .vc}
::: {.col}
- **基准模型（`TinyCharLM`）：** 两层纯注意力字节语言模型（$d = 128, H = 4, d_h = 32$，共享输出头），在 WikiText-103 上以 $n = 128$ 训练。
- **输入方案（`learned`、`sinusoidal`）：** 在 `embed(X)` 内部一次性加入位置向量。
- **注意力层方案（`rope`、`alibi`、`none`）：** 保持嵌入不动，在每个块的 `attend` 调用内部起作用。
:::

::: {.col .fig .big}
@fig:ch10-attn-pos-five-schemes
:::
:::
:::

::: {.slide title="实现 embed、alibi 与 attend"}
[TinyCharLM Implementation]{.kicker}

RoPE 在每个块中旋转 `q` 与 `k`；ALiBi 把偏置 `-m_h * (i - j)` 加到分数上：

@positional-information-an-attention-only-language-model-2
:::

::: {.slide title="短训练（128），长测试（128、256、512）"}
[Extrapolation Benchmark]{.kicker}

对每种方案训练 $3$ 个随机种子、上下文 $n = 128$ 下各 $3{,}000$ 步 AdamW 后，我们在相同的 WikiText-103 字节上评估验证字节困惑度，这些字节被重新组合成 $n \in \{128, 256, 512\}$ 的窗口：

@!positional-information-the-experiment-3

@!positional-information-byte-bigram-baseline
:::

::: {.slide title="分析范围内与范围外的困惑度"}
[Why Extrapolation Fails]{.kicker}

由于因果掩码保证位置 $0 \ldots 127$ 无论总窗口长度都计算相同的 logits，$n \in \{256, 512\}$ 的每次困惑度上升都来自位置 $\ge 128$：

- **RoPE 范围内领先（$n = 128$ 时 $7.3$）但在 512 退化（$\approx 27$）：** 纯偏移旋转在训练窗口内给出最强的归纳偏置，但偏移 $> 127$ 时低频对旋转到训练期间未见过的角度扇区。
- **Learned（$9.6 \to 20$–$25$）与 Sinusoidal（$\approx 9.7 \to \approx 15.5$）：** learned 嵌入碰到随机的未训练行 $128 \ldots 511$；sinusoidal 的慢速列取到与内容-位置交叉项冲突的新组合。
- **NoPE 停在字节双元基线（$11.6$）：** 没有显式位置码，两层纯注意力模型几乎完全从残差流中的当前字节预测。
:::

::: {.slide title="陷阱：平坦困惑度意味着用到长程信息吗？"}
[Probing ALiBi Beyond the Window]{.kicker}

ALiBi 的困惑度从 $n = 128$ 到 $n = 512$ 完全平坦地保持在 $\approx 9.9$。ALiBi 真的从 $\ge 128$ 个位置之前的字节中提取有用的信息，还是干脆忽略它们？

@!positional-information-alibi-weight-beyond-the-window

@!positional-information-alibi-without-far-keys

::: {.d2l-note .warn}
**诊断说明：** 硬屏蔽掉所有距离 $\ge 128$ 的键（`WindowedALiBi`）后，ALiBi 在 512 处的困惑度不变（$9.9$）。陡峭的头（$1$、$2$）在 128 之外分配 $0.000$ 权重，而温和的头（$3$、$4$）算的是宽泛的近期平均。平缓的外推曲线说明某种方案*避免在远处键上出错*，并不说明它*从远处键检索*信息。
:::
:::

::: {.slide title="RoPE 为何失灵：快速对与慢速对"}
[Frequency Decomposition]{.kicker}

::: {.cols .vc}
::: {.col}
- **6 个快速对（$m = 0 \ldots 5$，周期 $\le 112 < 128$）：** 在 128 字节训练窗口内完成整圈 $2\pi$ 旋转；偏移 $400$ 处的每个角度在模 $2\pi$ 意义下早已见过。
- **10 个慢速对（$m = 6 \ldots 15$，周期 $199$ 到 $35{,}000 > 128$）：** 在 $n = 512$ 时旋转到未见过的角度区域，污染 QK 点积。
- **选择性慢速对缩放：** 保持快速对缩放为 $1.0$（保住局部字节相位），只把慢速对按 $128/512 = 0.25$ 缩放。
:::

::: {.col .fig .big}
@fig:ch10-attn-pos-fast-slow-yarn
:::
:::
:::

::: {.slide title="通过对慢速对缩放做零样本上下文扩展"}
[Selective Interpolation]{.kicker}

保持 $6$ 个快速对不动（`scale = 1.0`），并只把 $10$ 个慢速对乘以 $128/512 = 0.25$，
即可把长度 512 的困惑度从 $\approx 27$ 修复到 $\approx 9$，**而不更新任何模型权重**：

@!positional-information-extending-a-trained-model-s-context

::: {.d2l-note}
在不微调的情况下统一缩放所有对（`all pairs`）会毁掉每个上下文长度的局部字节分辨率（$\sim 40\text{--}41$ 困惑度，比双元还差），而选择性慢速对缩放保住局部相位，只压缩分布外的慢速角度。
:::
:::

::: {.slide title="生产配方：YaRN 与 NTK 感知缩放"}
[Long-Context LLM Engineering]{.kicker}

现代开放权重语言模型用两种密切相关的频率缩放技术把 RoPE 上下文从 $4\text{K}$/$8\text{K}$ 扩展到 $128\text{K}+$：

- **NTK 感知基缩放：** 对上下文扩展因子 $s = L_{\textrm{new}} / L_{\textrm{train}}$，把 RoPE 基 $b = 10000$ 替换为 $b' = b \cdot s^{d_h / (d_h - 2)}$。
  - 对 $m = 0$ 的对保持频率 $\omega_0 = (b')^0 = 1$ 弧度/词元（保住局部分辨率）。
  - 最慢的对 $m = (d_h - 2)/2$ 的频率被 $(b'/b)^{(d_h-2)/d_h} = s$ 整除，把 $s$ 倍长的上下文塞进其训练过的角度弧内。
- **YaRN（Yet another RoPE extensioN，Peng 等人，2024）：** 保持快速频率不变（$\text{scale} = 1$），线性插值慢速频率（$\text{scale} = 1/s$），用平滑斜坡混合中间频率，再施加 softmax 温度缩放，最后做一次简短微调。
:::

::: {.slide title="概念检查：对称性、RoPE 与外推"}
[Check Your Understanding]{.kicker}

用三道具体问题检验你对位置编码与上下文扩展的掌握：

1. **RoPE 中的相对角：** 对 $m = 0$ 以 $\omega_0 = 1\text{ rad/词元}$ 旋转。若查询与键共享相同的未旋转 pair-0 向量，当查询位于 $i = 3$、键位于 $j = 5$ 时，它们的 pair-0 向量之间相隔多少角？若 $i = 1{,}003$、$j = 1{,}005$ 呢？
2. **可加交叉项：** 在 $(\mathbf{x}_i + \mathbf{p}_i)^\top \mathbf{A}\,(\mathbf{x}_j + \mathbf{p}_j)$ 中，把两个词元都平移 $+17$ 个位置（$i \mapsto i+17$，$j \mapsto j+17$）时，哪些项会改变？
3. **NTK 感知基计算：** 把宽度 $d_h = 64$ 的头从 $4\text{K}$ 扩展到 $16\text{K}$ 词元（$s = 4$），从基 $b = 10{,}000$ 做 NTK 感知缩放，新基 $b'$ 是多少？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **两种情况都是 $2\text{ 弧度}$**（$(5 - 3)\omega_0 = (1005 - 1003)\omega_0 = 2$）。只影响角度与点积的是相对偏移 $j - i$。
2. **内容-位置交叉项** $\mathbf{x}_i^\top\mathbf{A}\mathbf{p}_j$ 与 $\mathbf{p}_i^\top\mathbf{A}\mathbf{x}_j$（以及 $\mathbf{p}_i^\top\mathbf{A}\mathbf{p}_j$，除非 $\mathbf{A}$ 由 $2 \times 2$ 缩放旋转组成的块对角矩阵）。
3. **$b' = 10{,}000 \times 4^{64/62} \approx 41{,}826$**，它使 $\omega_0 = 1$ 不变，同时把最慢的频率 $\omega_{31}$ 除以 $4$。
:::
:::

::: {.slide title="小结：注意力中的位置信息"}
[Key Takeaways]{.kicker}

| 方案 | 注入规则 | 相对偏移不变？ | 范围内困惑度（$128$） | 外推困惑度（$512$） | 主要优势与局限 |
| :----- | :---------------- | :-------: | :-------: | :--------: | :--------------------- |
| **NoPE** | 仅因果掩码 $j \le i$ | N/A | $\approx 11.7$ | $\approx 11.8$ | 零开销，但浅模型中位置分辨率弱 |
| **Learned** | $\mathbf{x}_i + \mathbf{p}_i$（可训练表） | No | $9.6$ | $20$–$25$ | 简单，范围内灵活；行 $\ge L_{\textrm{train}}$ 收不到梯度 |
| **Sinusoidal** | $\mathbf{x}_i + \mathbf{p}_i/\sqrt{d}$（固定正弦） | No（交叉项） | $\approx 9.7$ | $\approx 15.5$ | 无参数计数器；可加交叉项在平移下失效 |
| **ALiBi** | $s_{ij} - m_h(i - j)$ | Yes | $\approx 10$ | **$9.9$** | 通过近期偏置实现平坦外推；衰减远处键 |
| **RoPE** | $(\mathbf{R}_i\mathbf{q}_i)^\top(\mathbf{R}_j\mathbf{k}_j) = \mathbf{q}_i^\top\mathbf{R}_{j-i}\mathbf{k}_j$ | **Yes（精确）** | **$7.3$** | $\approx 27 \to \mathbf{\approx 9}^*$ | 范围内质量最佳；$*$慢速对 / YaRN 缩放修复长上下文 |
:::
