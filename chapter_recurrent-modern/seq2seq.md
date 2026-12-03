# 序列到序列学习
:label:`sec_seq2seq`

前几章的语言模型延续的是单一序列：读取文本并预测下一个词元。许多任务要把一个序列映射为另一个不同长度的序列，且位置并不一一对应：译者读完一个英语句子后写出一个法语句子，或者语音识别器把一段音频转写成词语。翻译曾是神经网络在 2014 年首次比肩基于短语的统计系统的基准任务 :cite:`Sutskever.Vinyals.Le.2014,Cho.Van-Merrienboer.Gulcehre.ea.2014`。其架构很简单：一个循环网络读取源序列，另一个写出目标序列，两者之间只传递一个固定宽度的状态向量。

你已经见过这一设计的后继者——为绕开其单向量瓶颈而发明的交叉注意力（:numref:`chap_attention`）与 Transformer 编码器--解码器（:numref:`sec_transformer`）。为什么还要在这里重提 2014 年的设计？因为这一瓶颈正是本章的核心主题：后续各节中的每个循环模型都把自己的历史压缩到一个固定大小的状态里。本节将建立编码器--解码器抽象以及标准的词汇级翻译指标（`chrF` 与 `BLEU`），然后直接在字符串反转基准上测量：随着输入增长，单个固定状态向量能携带多少信息。

```{.python .input #seq2seq-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #seq2seq-imports}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #seq2seq-encoder-decoder-models-for-sequence-transduction-1}
%%tab pytorch, jax
import collections
```

## 编码器--解码器抽象
:label:`sec_encoder-decoder`

把一个序列映射为另一个可变长度的序列（*序列到序列学习*或*序列转导*）自然地拆分为两个模块（:numref:`fig_encoder_decoder`）：*编码器*读入源序列并将其概括为一个状态，*解码器*读入该状态并逐词元生成目标序列。解码器从源序列学到的一切都必须经过这个状态。

![编码器--解码器架构：编码器将源序列读入一个状态，解码器从该状态生成目标序列。](../img/mdl-modernrnn-encoder-decoder.svg)
:label:`fig_encoder_decoder`

给定源序列 $x_1, \ldots, x_T$ 和目标序列 $y_1, \ldots, y_{T'}$（$T'$ 不必等于 $T$），解码器像语言模型一样（:numref:`sec_language-model`）自回归地分解条件概率，只是每个因子都以编码器状态 $\mathbf{c}$ 为条件：

$$P(y_1, \ldots, y_{T'} \mid x_1, \ldots, x_T) = \prod_{t'=1}^{T'} P(y_{t'} \mid y_1, \ldots, y_{t'-1}, \mathbf{c}).$$
:eqlabel:`eq_seq2seq_conditional`

注意，源序列在等式右边消失了，只剩下 $\mathbf{c}$：只有当 $\mathbf{c}$ 保留了解码器所需的源序列全部信息时，该等式才成立。训练时，我们在教师强制（:numref:`subsec_teacher-forcing`）下最小化下一词元交叉熵，喂入真值的前续目标词元；推断时，解码器反馈自己生成的词元，直到产生一个序列结束词元。

两个团队在 2014 年提出了这一循环设计。:citet:`Cho.Van-Merrienboer.Gulcehre.ea.2014` 用 GRU 编码器--解码器（:numref:`sec_gru`）在统计翻译系统内部为短语对打分，而 :citet:`Sutskever.Vinyals.Le.2014` 则用通过单个向量相连的深层 LSTM 端到端地把英语翻译成法语。值得注意的是，Sutskever 等人*倒序*地将源句喂给编码器，使得译文开头的几个词距对应的源词只差几个循环步——这缩短了梯度路径，却不改变状态需要保存的信息总量。

尽管循环编码器和解码器后来被 Transformer 取代（如语音领域的 Whisper :cite:`radford2023whisper` 或视觉--语言描述生成器），编码器--解码器抽象却延续了下来。:numref:`sec_transformer` 中的变化在于，传给解码器的状态变成了每个源词元一个向量的序列，而不是整个源序列的单个向量。本节仍保留 2014 年的单向量状态，因为它的容量上限正是我们要测量的量。

## 翻译打分
:label:`sec_translation-scoring`

Because human evaluation is too slow to run inside a training loop, machine translation models are scored by lexical $n$-gram overlap against a reference translation. The 2014 papers reported BLEU; modern evaluation benchmarks recommend character-level chrF in its place :cite:`Popovic.2015,Kocmi.Federmann.Grundkiewicz.ea.2021`. We implement both here[\ and reuse them in :numref:`sec_lm_scoring`]{.content-visible when-profile="staging"}.

**chrF** 比较字符 $n$ 元（去掉空格），阶数取 $n = 1, \ldots, 6$，避免了分词敏感性，并对共享词干或近似屈折变化给予部分得分。对每个阶 $n$，精确率是候选 $n$ 元出现在参考中的比例，召回率是参考 $n$ 元出现在候选中的比例（用多重集交集 `p & r`，使重复的 $n$ 元按参考中的次数截断）。对六个阶的精确率与召回率取平均得到 $P$ 和 $R$ 后，chrF 计算 $F_\beta$ 分数：

$$F_\beta = \frac{(1 + \beta^2)\, P R}{\beta^2 P + R}.$$

取 $\beta = 2$ 时，召回率的权重高于精确率。

```{.python .input #seq2seq-chrf}
%%tab pytorch, jax
def chrf(pred, label, n=6, beta=2):  #@save
    """chrF (Popovic, 2015): character n-gram F-score."""
    def ngrams(s, k):
        s = s.replace(' ', '')
        return collections.Counter(s[i:i + k] for i in range(len(s) - k + 1))
    prec = rec = 0.0
    for k in range(1, n + 1):
        p, r = ngrams(pred, k), ngrams(label, k)
        overlap = sum((p & r).values())
        if sum(p.values()) and sum(r.values()):
            prec += overlap / sum(p.values())
            rec += overlap / sum(r.values())
    prec, rec = prec / n, rec / n
    if prec + rec == 0:
        return 0.0
    return (1 + beta**2) * prec * rec / (beta**2 * prec + rec)
```

**BLEU** :cite:`Papineni.Roukos.Ward.ea.2002` 度量截断后的词 $n$ 元精确率 $p_n$（$n = 1, \ldots, k$），并将其加权几何平均乘上一个*简短惩罚*，使短而高精度的片段无法骗取高分：

$$\text{BLEU} = \exp\!\left(\min\!\left(0, 1 - \frac{\text{len}_{\text{label}}}{\text{len}_{\text{pred}}}\right)\right) \prod_{n=1}^{k} p_n^{1/2^n}.$$
:eqlabel:`eq_bleu`

由于它是一个乘积，任一阶 $n \le k$ 上出现零精确率 $p_n = 0$ 都会把句子级 BLEU 拉到 $0$。（标准语料级 BLEU 对 $n \le 4$ 各阶等权 $1/4$，并把计数在整个测试集上合并，此时零计数很少见。）

```{.python .input #seq2seq-bleu}
%%tab pytorch, jax
def bleu(pred_seq, label_seq, k):  #@save
    """Compute the BLEU."""
    pred_tokens, label_tokens = pred_seq.split(' '), label_seq.split(' ')
    len_pred, len_label = len(pred_tokens), len(label_tokens)
    score = math.exp(min(0, 1 - len_label / len_pred))
    for n in range(1, min(k, len_pred) + 1):
        num_matches, label_subs = 0, collections.defaultdict(int)
        for i in range(len_label - n + 1):
            label_subs[' '.join(label_tokens[i: i + n])] += 1
        for i in range(len_pred - n + 1):
            if label_subs[' '.join(pred_tokens[i: i + n])] > 0:
                num_matches += 1
                label_subs[' '.join(pred_tokens[i: i + n])] -= 1
        score *= math.pow(num_matches / (len_pred - n + 1), math.pow(0.5, n))
    return score
```

为了看看这两种指标在单个句子上的分歧，我们给完全一致的拷贝、六个词中第三个词屈折变化出错的近似正确句，以及一个保义的改写句打分。因为六词句中每个 4 元组都触及第三个词，近似正确句的 $p_4 = 0$，使 $k = 4$ 的 BLEU 归零，而 chrF 只损失与多余的 *s* 重叠的字符 $n$ 元。

```{.python .input #seq2seq-scoring-translations-1}
%%tab pytorch, jax
reference = 'we will visit our grandparents tomorrow'
candidates = {'copy': reference,
              'near miss': 'we will visits our grandparents tomorrow',
              'paraphrase': 'we are going to see our grandparents tomorrow'}
for name, candidate in candidates.items():
    print(f'{name:10s}  chrF {chrf(candidate, reference):.2f}  '
          f'BLEU {bleu(candidate, reference, k=4):.2f}')
```

近似正确句的 chrF 得 0.91、BLEU 得 0.00，而保义的改写句 chrF 得 0.67、BLEU 得 0.00。由于这两种指标衡量的都是表层重叠而非语义，现代评测将 chrF（或用于历史对比的语料级 sacreBLEU :cite:`Post.2018`）与 COMET :cite:`Rei.Stewart.Farinha.ea.2020` 这类学习型神经评估器或 LLM 裁判配对使用。

## 固定状态的瓶颈

一条输入序列能有多少穿过单个状态向量？自然语言把长度与句法稀有度混在一起，所以我们用 :numref:`subsec_reversal-task` 的人工字符串反转基准来隔离状态容量：反转一个由 16 个符号的字母表中均匀抽取的 $T$ 个独立字母组成的随机字符串。由于字母相互独立，已解码的字母对下一个字母没有提供任何信息——每个字母都必须经过编码器的最终状态 $\mathbf{c}$。反转还自然地让编码器最后一个词元最先交给解码器，与 Sutskever 等人的倒序输入排列一致。

每个小批量都抽取新的随机字符串。`Reversal` 将源字符串和右移后的反转目标（前面加起始词元 `V`）打包进单个张量 `X`，交给 `d2l.train_steps`。

```{.python .input #seq2seq-the-fixed-state-bottleneck-1}
%%tab pytorch
class Reversal:
    """Fresh batches of random strings and their reversals."""
    def __init__(self, length, batch_size=128, num_letters=16):
        self.length, self.batch_size = length, batch_size
        self.num_letters = num_letters

    def batch(self, batch_size):
        V = self.num_letters  # Letters 0 to V - 1; V is the start token
        src = torch.randint(0, V, (batch_size, self.length),
                            device=d2l.try_gpu())
        tgt = src.flip(1)
        dec_in = torch.cat([torch.full_like(tgt[:, :1], V), tgt[:, :-1]], 1)
        return torch.cat([src, dec_in], 1), tgt

    def train_dataloader(self):
        while True:
            yield self.batch(self.batch_size)
```

```{.python .input #seq2seq-the-fixed-state-bottleneck-1}
%%tab jax
class Reversal:
    """Fresh batches of random strings and their reversals."""
    def __init__(self, length, batch_size=128, num_letters=16):
        self.length, self.batch_size = length, batch_size
        self.num_letters = num_letters

    def batch(self, batch_size, key):
        V = self.num_letters  # Letters 0 to V - 1; V is the start token
        src = jax.random.randint(key, (batch_size, self.length), 0, V)
        tgt = src[:, ::-1]
        dec_in = jnp.concatenate([jnp.full_like(tgt[:, :1], V),
                                  tgt[:, :-1]], 1)
        return jnp.concatenate([src, dec_in], 1), tgt

    def train_dataloader(self):
        key = d2l.get_key()
        while True:
            key, subkey = jax.random.split(key)
            yield self.batch(self.batch_size, subkey)
```

按原始比特数计，16 个等概率字母每个携带 $\log_2 16 = 4$ 比特，因此长度为 $T$ 的字符串携带 $4T$ 比特（$T = 8$ 时为 32 比特；$T = 64$ 时为 256 比特）。理论上，64 个单精度浮点数占 2,048 比特——足以容纳 512 个字母。训练好的 GRU 实际能通过 64 或 256 个浮点数打包并解出多少个字母？

遵循 :numref:`fig_seq2seq_details` 与 :citet:`Cho.Van-Merrienboer.Gulcehre.ea.2014`，GRU 编码器的最终状态 $\mathbf{c}$ 既初始化 GRU 解码器（$\mathbf{s}_0 = \mathbf{c}$），又在每个解码步拼接到输入嵌入上：

$$\mathbf{s}_{t'} = g(y_{t'-1}, \mathbf{c}, \mathbf{s}_{t'-1}).$$
:eqlabel:`eq_seq2seq_s_t`

![字符串反转上展开的 GRU 编码器--解码器。编码器读取源序列；其最终状态 $\mathbf{c}$ 启动解码器并进入每个解码步。解码器读取在起始词元之后右移的反转字符串，并预测反转后的字符串。](../img/mdl-modernrnn-seq2seq.svg)
:label:`fig_seq2seq_details`

```{.python .input #seq2seq-the-fixed-state-bottleneck-2}
%%tab pytorch
class Reverser(nn.Module):
    """A GRU encoder whose final state starts and conditions a GRU decoder."""
    def __init__(self, num_letters, num_hiddens, num_inputs=32):
        super().__init__()  # One more embedding: the start token
        self.embedding = nn.Embedding(num_letters + 1, num_inputs)
        self.encoder = nn.GRU(num_inputs, num_hiddens, batch_first=True)
        self.decoder = nn.GRU(num_inputs + num_hiddens, num_hiddens,
                              batch_first=True)
        self.head = nn.Linear(num_hiddens, num_letters)
        d2l.init_lecun(self)
        nn.init.normal_(self.embedding.weight, std=num_inputs ** -0.5)

    def forward(self, X):  # X: the source, then the decoder input
        src, dec_in = X.chunk(2, dim=1)
        _, c = self.encoder(self.embedding(src))  # (1, batch, num_hiddens)
        context = c[0, :, None].expand(-1, dec_in.shape[1], -1)
        dec_X = torch.cat([self.embedding(dec_in), context], -1)
        return self.head(self.decoder(dec_X, c)[0])
```

```{.python .input #seq2seq-the-fixed-state-bottleneck-2}
%%tab jax
class Reverser(nnx.Module):
    """A GRU encoder whose final state starts and conditions a GRU decoder."""
    def __init__(self, num_letters, num_hiddens, num_inputs=32, *, rngs):
        lecun = {'recurrent_kernel_init': nnx.initializers.lecun_normal()}
        self.embedding = nnx.Embed(num_letters + 1, num_inputs, rngs=rngs,
            embedding_init=nnx.initializers.normal(num_inputs ** -0.5))
        self.encoder = nnx.RNN(nnx.GRUCell(
            num_inputs, num_hiddens, rngs=rngs, **lecun), return_carry=True)
        self.decoder = nnx.RNN(nnx.GRUCell(
            num_inputs + num_hiddens, num_hiddens, rngs=rngs, **lecun))
        self.head = nnx.Linear(num_hiddens, num_letters, rngs=rngs)

    def __call__(self, X):  # X: the source, then the decoder input
        src, dec_in = jnp.split(X, 2, axis=1)
        c, _ = self.encoder(self.embedding(src))  # (batch, num_hiddens)
        context = jnp.broadcast_to(c[:, None], (*dec_in.shape, c.shape[-1]))
        dec_X = jnp.concatenate([self.embedding(dec_in), context], -1)
        return self.head(self.decoder(dec_X, initial_carry=c))
```

我们用 AdamW（学习率从 $3 \times 10^{-3}$ 余弦衰减到零，`d2l.LMOptimizer` 与 `d2l.train_steps`），在 128 条新字符串的小批量上把每个模型训练 1,000 步，设置与 :numref:`sec_transformer` 一致。我们在 1,000 条新字符串上、在教师强制下评估逐字母准确率：由于字母相互独立，喂入真值前续词元既不会泄露下一个目标字母的任何信息，又避免了早期解码错误干扰状态容量的测量。

```{.python .input #seq2seq-the-fixed-state-bottleneck-3}
%%tab pytorch
def reversal_accuracy(num_hiddens, length):
    """Train a fresh model for 1,000 steps; return its per-letter accuracy."""
    data = Reversal(length)
    model = Reverser(data.num_letters, num_hiddens).to(d2l.try_gpu())
    optimizer = d2l.LMOptimizer(model, lr=3e-3, num_steps=1000, warmup=0,
                                weight_decay=0.0)
    d2l.train_steps(model, data, optimizer, 1000)
    X, Y = data.batch(1000)
    with torch.inference_mode():
        return (model(X).argmax(-1) == Y).float().mean().item()
```

```{.python .input #seq2seq-the-fixed-state-bottleneck-3}
%%tab jax
def reversal_accuracy(num_hiddens, length):
    """Train a fresh model for 1,000 steps; return its per-letter accuracy."""
    data = Reversal(length)
    model = Reverser(data.num_letters, num_hiddens,
                     rngs=nnx.Rngs(d2l.get_key()))
    optimizer = d2l.LMOptimizer(model, lr=3e-3, num_steps=1000, warmup=0,
                                weight_decay=0.0)
    d2l.train_steps(model, data, optimizer, 1000)
    X, Y = data.batch(1000, d2l.get_key())
    return float((model(X).argmax(-1) == Y).mean())
```

我们对状态宽度 64 和 256、长度 $T \in \{8, 16, 32, 64\}$ 各跑两个种子（随机猜测的准确率为 $1/16 \approx 0.06$）。

```{.python .input #seq2seq-the-fixed-state-bottleneck-4}
%%tab pytorch, jax
lengths, widths = (8, 16, 32, 64), (64, 256)
print('width' + ''.join(f'{f"T = {T}":>12}' for T in lengths))
for num_hiddens in widths:
    row = [[reversal_accuracy(num_hiddens, T) for _ in range(2)]
           for T in lengths]
    print(f'{num_hiddens:5d}' + ''.join(f'   {a:.2f}/{b:.2f}' for a, b in row))
```

宽度 64 时，准确率从 $T = 8$ 的 0.99 降到 $T = 16$ 的约 0.73 和 $T = 64$ 的 0.26–0.27。把状态宽度翻两番到 256，能在 $T = 16$ 前把准确率保持在 0.99，并在 $T = 64$ 时挽回约一半的字母。即便如此，有效容量也只是原始浮点比特数的一小部分：$T = 16$ 时字符串只携带 64 比特（宽度 64 下每个状态浮点数 1 比特），却仍有四分之一的字母丢失。此外，让状态宽度随序列长度成比例扩大仍落于下风（宽度 64 的 $T = 8$ 达到 0.99，而宽度 256 的 $T = 32$ 只达到约 0.80），因为网络还要把早期字母传播过更长的一串非线性循环更新。

神经机器翻译在 2014 年撞上的正是同一个瓶颈 :cite:`Cho.Van-Merrienboer.Bahdanau.ea.2014`，促使 :citet:`Bahdanau.Cho.Bengio.2014` 引入交叉注意力，让解码器能回看每个编码器状态（:numref:`sec_attention-scoring-functions`、:numref:`sec_transformer`）——以一个随输入长度线性增长的缓存为代价，在 300 步内完美解决长度 12 的反转。本章余下部分探索互补的路径：保留固定大小的状态，使其可并行化训练，把它从向量扩展成键--值矩阵记忆，最后将其与一小部分注意力层结合。

## 小结

编码器--解码器架构将源序列概括为一个编码器状态 $\mathbf{c}$，并让自回归解码器以 $\mathbf{c}$ 为条件，从而把可变长度的源序列映射到可变长度的目标序列。翻译质量通常用字符 $n$ 元重叠（chrF）或带简短惩罚的词 $n$ 元精确率（BLEU）度量，并辅以学习型语义指标。在人工字符串反转上，单个固定宽度的 GRU 状态向量随序列长度增长迅速退化，每个状态坐标存储的有效比特远低于 1，这既催生了注意力机制，也催生了本章余下部分发展的结构化高容量循环状态。

## 习题

1. **BLEU 对比 chrF。** 用 `bleu` 对近似正确句和改写句在
   $k = 1, 2, 3, 4$ 下打分，并根据 $n$ 元计数解释每个
   值。然后
   构造一个候选句，使 chrF 与 BLEU 尽可能大地分歧（任一方向），
   并解释该候选句利用了每种指标的
   哪个性质。
1. **穿过状态的比特。** 本节的计数论证说，
   一个由 $N$ 个数组成、每个 $b$ 比特的状态至多能取 $2^{Nb}$
   个值。
    1. 证明：要在 16 个字母的字母表上无误地反转每个长度为 $T$
       个字母的字符串，需要 $Nb \ge 4T$。
    1. 设 $p$ 为解码器的逐字母准确率，按本节那样
       以正确的前续字母为输入来度量。用 Fano 不等式
       （:numref:`subsec_mdl-fano`）和互信息的链式法则
       证明：关于该字符串的至少
       $T\,(4 - H_\textrm{b}(1 - p) - (1 - p)\log_2 15)$ 比特
       信息穿过了 $\mathbf{c}$，其中 $H_\textrm{b}$ 是
       以比特为单位的二元熵。
    1. 对表中每个条目求这个界并与 $32N$ 比较。
       训练出的编码器每个数使用多少比特，
       这个数是否依赖于 $T$？
    1. 在每个长度上把宽度 64 的模型多训练四倍长的时间。
       哪些长度获益最多，随长度的下降会消失吗？
       你的答案对“是状态还是训练设定了上限”这个问题
       说明了什么？
1. **撤销 Sutskever 的技巧。** 我们的字符串反转任务已经具备了
   反转源序列给 Sutskever 等人带来的布局：要写的第一个字母
   是最后读入的。把源序列倒着喂给编码器来撤销它，
   使解码器必须按编码器读取的顺序
   抄写字符串。
    1. 对每个字母，数一数在反转和抄写两种任务中读入它与写出它
       之间相隔的步数。平均而言哪个任务的依赖更短，哪个任务的
       单条依赖最短？
    1. 在宽度 64、$T = 16$ 下训练这两个任务，并测量总体准确率
       和每个输出位置上的准确率。哪个任务更容易学？
       这个答案与 :citet:`Sutskever.Vinyals.Le.2014`
       反转源序列的论证一致吗？
1. **每一步都传入上下文。** 像 Sutskever 等人那样，只把上下文
   $\mathbf{c}$ 作为解码器的初始状态传入，而不是在每个
   步都作为输入。这会如何改变各长度上的准确率？
   重复传入上下文为什么可能帮到小模型？

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/1062)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/18022)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §12.2]{.kicker}

Sequence-to-Sequence Learning and the Fixed-State Bottleneck<br>**编码器--解码器抽象 · chrF 与 BLEU 打分 · 字符串反转 · 有效比特容量**
:::
:::

::: {.slide title="从单流预测到序列转导"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **非对齐的转导：** 翻译、语音识别和摘要把源 $x_{1:T}$ 映射到目标 $y_{1:T'}$，其中 $T' \neq T$ 且重排不单调。
- **2014 年的瓶颈设计：** 编码器 RNN 把 $x_{1:T}$ 压缩成一个固定向量 $\mathbf{c} \in \mathbb{R}^d$，解码器 RNN 再从中生成 $y_{1:T'}$。
- **为什么要测量它：** 量化单个循环向量的确切比特容量。
:::

::: {.col .fig .big}
@fig:ch12-mrnn-transduction-bottleneck
:::
:::
:::

::: {.slide title="编码器--解码器架构"}
[架构抽象]{.kicker}

![](../img/mdl-modernrnn-encoder-decoder.svg){.nostretch width=86%}

- **编码器模块：** 读入任意长度 $T$ 的源词元 $x_1, \ldots, x_T$，产出一个固定维度的概括状态 $\mathbf{c}$。
- **解码器模块：** 读入 $\mathbf{c}$，逐步生成目标词元 $y_1, \ldots, y_{T'}$，直到产生一个序列结束词元。

::: {.d2l-note .rule}
**信息瓶颈不变量：** 解码器对源序列所知的一切都必须经过状态 $\mathbf{c}$。
:::
:::

::: {.slide title="解码器：以状态为条件的自回归模型"}
[概率表述]{.kicker}

::: {.cols .vc}
::: {.col}
$$P(y_{1:T'} \mid x_{1:T}) = \prod_{t'=1}^{T'} P(y_{t'} \mid y_{<t'}, \mathbf{c})$$

- **充分统计量假设：** 只有当 $\mathbf{c}$ 保留了 $y_{1:T'}$ 所需的源序列全部细节时才成立。
- **训练与推断：** 通过对真值前缀施加**教师强制**并行训练；自回归解码直到 `<eos>`。
:::

::: {.col .fig}
@fig:ch12-mrnn-conditioned-decoder
:::
:::
:::

::: {.slide title="2014 年神经机器翻译的突破"}
[历史背景]{.kicker}

::: {.cols .vc}
::: {.col}
- **Cho 等人与 Sutskever 等人（2014）：** 分别提出用 GRU 为短语对打分，以及用 4 层 LSTM 经单个向量 $\mathbf{c}$ 做英$\to$法翻译。
- **源序列反转技巧：** 喂入 $x_T, \ldots, x_1$ 使 $x_1$ 紧邻 $y_1$，把早期滞后从 $T+1$ 步缩短到 $2$ 步。
- **20 词之墙：** 句子一旦超过 $20$–$30$ 词，质量仍然崩塌。
:::

::: {.col .fig .big}
@fig:ch12-mrnn-sutskever-reversal
:::
:::
:::

::: {.slide title="词汇级评估：字符 N 元 F 分数（chrF）"}
[翻译指标]{.kicker}

::: {.cols .vc}
::: {.col}
$$F_\beta = \frac{(1 + \beta^2)\, P R}{\beta^2 P + R}, \qquad \beta = 2$$

- **字符 $1\ldots 6$ 元：** 去除空格并统计字符子串，奖励共享词干且对分词器不敏感。
- **召回率加权（$\beta = 2$）：** 将候选计数按参考计数截断（`p & r`），召回率的权重是精确率的 $4\times$。
:::

::: {.col .fig}
@fig:ch12-mrnn-chrf-pipeline
:::
:::
:::

::: {.slide title="词 N 元精确率与简短惩罚（BLEU）"}
[翻译指标]{.kicker}

::: {.cols .vc}
::: {.col}
$$\text{BLEU} = \exp\!\left(\min\!\left(0, 1 - \frac{\text{len}_{\text{label}}}{\text{len}_{\text{pred}}}\right)\right) \prod_{n=1}^{k} p_n^{w_n}$$

- **简短惩罚（BP）：** 对骗取 1 元精确率的过短候选施加指数惩罚。
- **零匹配的脆弱性：** 任意一个 $p_n = 0$ 都会把整个句子级 BLEU 乘积压到 $0$。
:::

::: {.col .fig}
@fig:ch12-mrnn-bleu-formula
:::
:::
:::

::: {.slide title="陷阱：句子级 BLEU 归零与改写句"}
[指标的失效模式]{.kicker}

在 6 词参考句 `'we will visit our grandparents tomorrow'` 上比较 `chrF` 与句子级 `BLEU`（$k = 4$）：

@!seq2seq-scoring-translations-1

- **近似正确（第 3 个词为 `'visits'`）：** 在 6 词句中只有三个词 4 元组（`1..4`、`2..5`、`3..6`），而*每一个*都包含第 3 个词——于是 $p_4 = 0$ 把 BLEU 压到 **$0.00$**，而 `chrF` 仍从容地得 **$0.91$**。
- **语义改写（`'are going to see'`）：** BLEU 得 **$0.00$**、`chrF` 得 **$0.67$**——低于不合语法的近似正确句。

::: {.d2l-note}
将字符级 `chrF`（或语料级 `sacreBLEU`）与 COMET 或 LLM 裁判等学习型语义评估器配对使用。
:::
:::

::: {.slide title="用随机字符串反转隔离状态容量"}
[瓶颈实验]{.kicker}

::: {.cols .vc}
::: {.col}
- **均匀独立同分布字符串（$V = 16$）：** 反转 $T$ 个随机字母（$4\text{ bits/letter}$）迫使全部 $4T$ 比特穿过 $\mathbf{c} \in \mathbb{R}^d$。
- **语言模型捷径为零：** 已解码的前续字母 $y_{<t'}$ 与 $y_{t'}$ 的互信息为零。
- **最优初始排列：** 最后一个输入 $x_T$ 最先输出（$y_1 = x_T$），而 $x_1$ 必须存活 $2T$ 步。
:::

::: {.col .fig .big}
@fig:ch12-mrnn-reversal-task
:::
:::
:::

::: {.slide title="字符串反转上展开的 GRU 编码器--解码器"}
[模型架构]{.kicker}

![](../img/mdl-modernrnn-seq2seq.svg){.nostretch width=85%}

$$\mathbf{s}_{t'} = g(y_{t'-1}, \mathbf{c}, \mathbf{s}_{t'-1}), \qquad \mathbf{s}_0 = \mathbf{c}$$

- 遵循 Cho 等人（2014），编码器的最终状态 $\mathbf{c} \in \mathbb{R}^d$ 既初始化 GRU 解码器（$\mathbf{s}_0 = \mathbf{c}$），又在每个解码步 $t'$ 拼接到词元嵌入上，使解码器不必把状态容量花在单纯记住 $\mathbf{c}$ 上。
:::

::: {.slide title="信息论容量与学到的打包"}
[比特计数分析]{.kicker}

::: {.cols .vc}
::: {.col}
- **原始硬件比特与字符串熵：** $d = 64$ 的 `float32` 向量持有 $2{,}048$ 个原始比特，而 $T \in \{8, 16, 64\}$ 个字母只需 $32, 64, 256$ 比特（每个浮点数 $0.5$ 到 $4.0$ 比特）。
- **教师强制探针：** 测量梯度下降实际打包进 $\mathbf{c}$ 的比特数，而不累积展开误差。
:::

::: {.col .fig .big}
@fig:ch12-mrnn-bit-budget-bars
:::
:::
:::

::: {.slide title="各长度与宽度下的实测状态容量"}
[反转基准结果]{.kicker}

在 $1{,}000$ 步 AdamW 之后，对 $1{,}000$ 条新字符串的逐字母教师强制准确率（批大小 $128$，每个条目两个种子；随机猜测 $= 1/16 \approx 0.06$）：

@!seq2seq-the-fixed-state-bottleneck-4
:::

::: {.slide title="为什么训练出的循环状态每个浮点数打包不足 1 比特"}
[解读瓶颈]{.kicker}

从反转容量表中可以看到三个定量发现：

- **超过 0.5 比特/浮点数后急剧衰减：** 宽度 $d = 64$ 时，准确率从 $T = 8$（$0.5\text{ bits/float}$）的 **$0.99$** 降到 $T = 16$（$1\text{ bit/float}$）的 **$0.72\text{--}0.74$** 和 $T = 64$（$4\text{ bits/float}$）的 **$0.26\text{--}0.27$**。
- **更宽的状态把曲线右移：** 把状态宽度翻两番到 $d = 256$，可在 $T = 16$ 时保持 **$0.99$** 的准确率，并在 $T = 64$ 时挽回约一半的字母（$0.50$–$0.51$）。
- **成比例的宽度扩展仍落于下风：** 保持每个状态浮点数对应的字母数不变（$T/d = 1/8$），$d = 64$ 的 $T = 8$ 达到 $0.99$，而 $d = 256$ 的 $T = 32$ 降至 $\sim 0.80$，因为早期字符必须穿过 $4\times$ 之多的非线性 GRU 转换。
:::

::: {.slide title="逃离单向量瓶颈的两条路径"}
[架构的十字路口]{.kicker}

::: {.cols .vc}
::: {.col}
- **路径 1——交叉注意力（Ch. §{num:chap_transformers}）：** 保留全部 $T$ 个编码器状态 $[\mathbf{h}_1, \ldots, \mathbf{h}_T]$ 以实现精确的动态查找，内存代价 $O(T)$。
- **路径 2——结构化与矩阵状态（§§{sec_linear-recurrence}–§{num:sec_hybrids}）：** 升级为并行线性扫描、$d_v \times d_k$ 外积键--值矩阵、delta 规则擦除和稀疏 3:1 注意力混合，保持 $O(1)$ 的推断状态。
:::

::: {.col .fig .big}
@fig:ch12-mrnn-two-escape-routes
:::
:::
:::

::: {.slide title="概念检查：N 元指标与状态比特预算"}
[检验你的理解]{.kicker}

用这三个问题检验你的理解：

1. 句子级 BLEU 在 $k = 4$ 时为什么给六词近似正确句 *we will visits our grandparents tomorrow* 恰好 $0.0$，尽管它六个词里有五个是对的？
2. 在测量编码器状态 $\mathbf{c}$ 的容量时，为什么要在教师强制下评估字符串反转的准确率？
3. 如果宽度 $64$ 的编码器在 16 字母字母表、长度 $T = 8$ 的随机字符串上达到 $100\%$ 的反转准确率，它每个状态坐标在传输多少有效比特？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 六词句的每个词 4 元组都包含第 3 个词，所以错误的 *visits* 使任何 4 元组都无法匹配，$p_4 = 0$，乘积随之归零。
2. 自由运行解码时，$t'=1$ 处的一个错误词元就会偏移解码器的循环轨迹并破坏后续各步；由于随机字母相互独立，教师强制既不泄露关于 $y_{t'}$ 的任何信息，又隔离出了 $\mathbf{c}$ 所含的内容。
3. 每个字母携带 $\log_2 16 = 4$ 比特，因此 $8$ 个字母共 $32$ 比特分散在 $64$ 个浮点数上：**$0.5\text{ effective bits per float}$**（$32$ 个原始比特中）。
:::
:::

::: {.slide title="小结：序列到序列学习与容量"}
[要点]{.kicker}

| 组件 / 概念 | 数学形式 | 关键性质 / 局限 |
| :--- | :--- | :--- |
| **编码器** | $\mathbf{c} = f_{\text{enc}}(x_1, \ldots, x_T) \in \mathbb{R}^d$ | 将可变长度的源序列压缩为固定大小的向量 $\mathbf{c}$ |
| **自回归解码器** | $\prod_{t'=1}^{T'} P(y_{t'} \mid y_{<t'}, \mathbf{c})$ | 假设 $\mathbf{c}$ 保留了目标所需的全部源信息 |
| **chrF 指标** | $F_2 = \frac{5PR}{4P + R}$（作用于字符 $1\ldots 6$ 元） | 对屈折变化与分词稳健；奖励部分词干重叠 |
| **BLEU 指标** | $\exp(\min(0, 1 - \ell_{\text{ref}}/\ell_{\text{cand}})) \prod_{n=1}^k p_n^{w_n}$ | 若任一 $p_n = 0$，句子级几何乘积即归 $0$ |
| **固定向量瓶颈** | $4T$ 比特随机字符串装入 $d$ 个浮点数 | 训练出的 GRU 每个浮点数打包不足 $1\text{ bit/float}$（$d=64$ 时 $T=8 \to 64$ 对应 $0.99 \to 0.26$） |
| **架构补救** | 交叉注意力（$O(T)$ 缓存）对比矩阵状态（$O(1)$） | 注意力存储全部词元；§{sec_linear-recurrence}–§{num:sec_hybrids} 构建快速、高容量的状态 |
:::

