# 混合架构
:label:`sec_hybrids`

<!-- execution: locked; requires: gpu-2h -->

本章的每个模型都改进了*如何*更新一个固定大小的状态——从门控到选择性动力学，再到纠错的 delta 规则——但它们之中没有任何一个能存储超出状态容量所允许的信息。当用户把一张包含 64 个产品编码和价格的表格粘贴进提示词并要求取出其中 20 个时，Transformer 会回看它的完整 KV 缓存并检索出确切的词元，而纯循环模型只知道在弄清要查询哪些条目之前压缩进固定状态的内容。上下文内检索（在少样本提示、检索增强生成和代码编辑中）正是固定状态序列模型撞上硬天花板的地方。

生产环境中使用的循环语言模型采取的补救是务实的：在循环块之间交错插入少量完整的注意力层。下文我们建立固定状态召回的两条基本极限（信息论的比特计数界与键重叠的 Welch 几何下界），在多查询联想召回和字节级 WikiText-103 上比较纯 `GatedDeltaNet`、纯注意力与 `GA` 混合模型，消融配对相邻键词元与值词元的短深度卷积，量化 256K 上下文长度下推理 KV 缓存的节省，并总结本章涵盖的所有序列记忆。

```{.python .input #hybrids-hybrid-architectures}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #hybrids-hybrid-architectures}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 固定状态的极限

### 数比特

根据抽屉原理，一个由 $M$ 个数、每个以 $b$ 比特存储的状态至多有 $2^{Mb}$ 种不同的配置。为了区分并复现从大小为 $V$ 的词表中取出的 $k$ 个词元构成的全部 $V^k$ 种可能序列，状态必须满足 :cite:`Jelassi.Brandfonbrener.Kakade.ea.2024`：

$$M b \ge k \log_2 V.$$
:eqlabel:`eq_hy-counting`

因此，固定状态能召回的词元数上限随状态大小 $M$ 线性增长，且与上下文长度 $T$ 完全无关；而 Transformer 的 KV 缓存随 $T$ 线性增长，永不饱和。

实践中，线性矩阵记忆远在原始比特数饱和之前就撞上几何极限。在下文的联想召回基准中，一条序列最多存储 64 对，键取自 128 个符号、值取自 4 个符号（表格信息至多 $128 \times 2 = 256$ 比特，64 个值共 $64 \times 2 = 128$ 比特），而两个各有 8 个 $4 \times 4$ float32 状态头的 `GatedDeltaNet` 层持有 $256 \times 32 = 8{,}192$ 比特——是所需比特数的 $30\times$ 以上。为什么矩阵记忆在远低于其原始比特数的情况下就会丢失数对？

### 重叠的键

无论矩阵头 $\mathbf{S} \in \mathbb{R}^{d_v \times d_k}$ 是以加法更新（:numref:`sec_matrix-state`），还是通过朝最小二乘拟合的 delta 规则更新（:numref:`sec_deltanet`），要对任意值实现精确线性读出 $\mathbf{S}\mathbf{k}_j = \mathbf{v}_j$，都要求存储的键线性无关——而 $\mathbb{R}^{d_k}$ 中至多容纳 $d_k$ 个线性无关向量。一旦存储键的数目 $m$ 超过头的维度 $d_k$，无论训练如何挑选这些键，它们都*必然*重叠。

**命题（Welch 界）。**设 $\mathbf{k}_1, \ldots, \mathbf{k}_m$ 为 $\mathbb{R}^{d_k}$ 中的单位向量，$m > d_k$。则所有不同对 $i \neq j$ 上的平均平方内积至少为 :cite:`Welch.1974`：

$$\frac{m - d_k}{d_k\,(m - 1)}.$$
:eqlabel:`eq_hy-welch`

**证明。**令 $\mathbf{G} = \sum_{i=1}^m \mathbf{k}_i \mathbf{k}_i^\top \in \mathbb{R}^{d_k \times d_k}$。它的迹为 $\sum_{i=1}^m \|\mathbf{k}_i\|^2 = m$，故其 $d_k$ 个特征值之和为 $m$。由 Cauchy–Schwarz 不等式，其平方特征值之和——等于 $\|\mathbf{G}\|_F^2 = \sum_{i,j} (\mathbf{k}_i^\top \mathbf{k}_j)^2$——至少为 $m^2 / d_k$。减去 $m$ 个对角项 $(\mathbf{k}_i^\top \mathbf{k}_i)^2 = 1$，剩下的 $m(m - 1)$ 个非对角对上至少保有 $m^2 / d_k - m = m(m - d_k)/d_k$。$\blacksquare$

在维度 $d_k = 4$ 的头中，$m = 64$ 个单位键的平均平方重叠至少为 $60 / (4 \times 63) \approx 0.24$——与随机单位向量（$1/d_k = 0.25$）几乎无法区分。把头加宽到 $d_k = 16$ 会把 Welch 下界降到 $48 / (16 \times 63) \approx 0.05$。

这预言了多查询联想召回上两个清晰的实验特征：

1. 纯 `GatedDeltaNet` 堆叠在存储对数 $n$ 超出其状态容量后会退化，而把每层状态条目翻两番（在固定宽度 $d = 32$ 下从 $8 \times 4^2 = 128$ 到 $2 \times 16^2 = 512$）会把退化点移到约 $4\times$ 更高的对数负载处。
2. 只把两个循环块之一替换为完整的因果注意力（`GA`）就会彻底消除这一容量下降，因为注意力层把每个词元都保留在缓存中。

## 用一层注意力召回

### 四个模型

我们在多查询联想召回上测试四个双块 `d2l.SeqLM` 模型（$d = 32$）（`num_keys=128`、`num_values=4`，负载 $n \in \{4, 8, 16, 32, 64\}$）：

- **`Gated DeltaNet`（`GG`）：**8 个大小为 4 的头（$128$ 个状态条目/层）；
- **`Gated DeltaNet, 4x state`（`GG, num_heads=2`）：**2 个大小为 16 的头（$512$ 个状态条目/层，参数量相同）；
- **`attention`（`AA`）：**2 头因果注意力（`d2l.AttentionMixer`），在 $(\mathbf{Q}, \mathbf{K}, \mathbf{V})$ 上带同样的宽度 4 深度因果卷积，且无位置编码（`rope=False`）；
- **`hybrid`（`GA`）：**块 1 为 `GatedDeltaNet`，块 2 为 `AttentionMixer`。

```{.python .input #hybrids-four-models-2}
%%tab pytorch
def recall_model(layout, num_heads=8, conv_width=4, num_hiddens=32):
    """SeqLM whose mixers are given by letters: G(ated DeltaNet) with
    num_heads heads, A(ttention) with two; tokens: 4 values, 128 keys, and
    the filler."""
    make = {'G': lambda: d2l.GatedDeltaNet(
                num_hiddens, num_heads, conv_width=conv_width,
                timescales=(256, 2048)),
            'A': lambda: d2l.AttentionMixer(num_hiddens, num_heads=2,
                                            conv_width=4, rope=False)}
    return d2l.SeqLM(4 + 128 + 1, num_hiddens, [make[c]() for c in layout])
```

```{.python .input #hybrids-four-models-2}
%%tab jax
jax.config.update('jax_default_matmul_precision', 'float32')  # Not TF32

def recall_model(layout, num_heads=8, conv_width=4, num_hiddens=32):
    """SeqLM whose mixers are given by letters: G(ated DeltaNet) with
    num_heads heads, A(ttention) with two; tokens: 4 values, 128 keys, and
    the filler."""
    rngs = nnx.Rngs(d2l.get_key())  # A new initialization each call
    make = {'G': lambda: d2l.GatedDeltaNet(
                num_hiddens, num_heads, conv_width=conv_width,
                timescales=(256, 2048), rngs=rngs),
            'A': lambda: d2l.AttentionMixer(num_hiddens, num_heads=2,
                                            conv_width=4, rope=False,
                                            rngs=rngs)}
    return d2l.SeqLM(4 + 128 + 1, num_hiddens, [make[c]() for c in layout],
                     rngs=rngs)
```

### 召回扫描

我们用 `d2l.train_recall` 以 2,000 次更新训练每种架构的两个种子，并评估各对数负载下的准确率。

```{.python .input #hybrids-the-recall-sweep-2}
%%tab pytorch, jax
arms = {'Gated DeltaNet': dict(layout='GG'), 'attention': dict(layout='AA'),
        'hybrid': dict(layout='GA'),
        'Gated DeltaNet, 4x state': dict(layout='GG', num_heads=2)}
recall = {}
for name, arm in arms.items():
    models = [recall_model(**arm) for _ in range(2)]
    recall[name] = [d2l.train_recall(model, num_keys=128) for model in models]
    print(f'{name:25s} {d2l.num_params(models[0]):,} parameters')
```

现在我们把每条臂的两次运行的记忆曲线取平均，并绘出准确率随存储对数 $n \in \{4, 8, 16, 32, 64\}$ 变化的曲线：

```{.python .input #hybrids-the-recall-sweep-3}
%%tab pytorch, jax
pairs = list(recall['hybrid'][0])
runs = {name: np.array([[run[n] for n in pairs] for run in two])
        for name, two in recall.items()}  # Two rows, one per run
d2l.plot(pairs, [r.mean(0) for r in runs.values()], 'pairs in the sequence',
         'recall, mean of two runs', legend=list(runs), xscale='log',
         ylim=(0, 1.05), fmts=('-o', '-s', '--x', '-^'), figsize=(4.5, 3),
         legend_loc='lower left')
d2l.plt.xticks(pairs, pairs)  # Ticks at the numbers of pairs
print(f'{"pairs":25s}', ''.join(f'{n:>11d}' for n in pairs))
for name, r in runs.items():
    print(f'{name:25s}', ''.join(f'{a:6.2f}/{b:.2f}' for a, b in r.T))
```

两个预言都成立：

1. **`GatedDeltaNet` 的状态容量缩放：**每层 128 个状态条目时（`GG`），召回从 4 对时的约 $1.00$ 降到 32 对时的 $0.6$ 到 $0.7$ 之间、64 对时的约 $0.5$。把状态翻两番到每层 512 个条目（`Gated DeltaNet, 4x state`）后，直到 32 对召回都保持在 $1.00$ 附近。64 对时它能召回大多数对，随运行不同约在 $0.8$ 到 $1.0$ 之间。
2. **一层注意力恢复精确召回：**`attention`（`AA`）与 `hybrid`（`GA`）在每次运行中、直到 64 对的每个负载上都达到 $1.00$ 召回——与 :citet:`Waleffe.Byeon.Riach.ea.2024` 的大规模发现一致。

### 短卷积

为什么我们要在循环混合器与注意力混合器之前放一个宽度 4 的深度因果卷积？在联想召回中，每个值在其键（位于词元 $t - 1$）之后紧接着到达词元 $t$。没有局部词元混合时（`conv_width=1`），单个矩阵状态层在第 $t$ 步只看到值词元，无法把它与前面的键词元绑定。让我们在 `GG` 中设 `conv_width=1` 来消融这个卷积：

```{.python .input #hybrids-the-recall-sweep-4}
%%tab pytorch, jax
no_conv = [d2l.train_recall(recall_model('GG', conv_width=1), num_keys=128)
           for _ in range(2)]  # Width 1: only scales and shifts each channel
print(f'{"pairs":25s}', ''.join(f'{n:>11d}' for n in pairs))
for name, (a, b) in [('Gated DeltaNet', recall['Gated DeltaNet']),
                     ('without the convolution', no_conv)]:
    print(f'{name:25s}', ''.join(f'{a[n]:6.2f}/{b[n]:.2f}' for n in pairs))
```

移除宽度 4 的因果卷积让每一个负载的召回都退化（约 $10$ 到 $35$ 个百分点，连 4 对的召回都降到 $0.8$ 到 $0.9$ 之间）。

## 等尺寸下的语言建模

纯 `GatedDeltaNet`（`GGGG`）、3 比 1 混合（`GGGA`）与纯因果 `attention`（`AAAA`）在我们的字节级 WikiText-103 基准（`d2l.SeqLM`，4 个块、宽度 $d = 256$）上表现如何？我们问两次：先在本章通篇使用的 128 字节窗口上，再在 1,024 字节窗口上，看更长的上下文是否会把固定状态与不断增长的缓存区分开来。两次都训练 8,000 步，而非前几节的 1,000 步，因为模型学会使用远距离上下文是在训练后期。因此下面的损失低于前文各表，且不可与它们比较。

### 短窗口

我们首先加载 128 字节的 `WikiText103` 数据集：

```{.python .input #hybrids-language-modeling-3}
%%tab pytorch, jax
data = d2l.WikiText103(batch_size=64, num_steps=128)
```

为了公平，这次比较还需要一条臂。Mamba、门控线性注意力与 Gated DeltaNet 在循环之前都用一个宽度 4 的因果卷积混合相邻词元，而我们文本基准中的注意力混合器却一直没有。因此 `GatedDeltaNet` 领先 `attention` 的部分可能属于卷积而非记忆。我们像召回实验中那样，在第四条臂中给注意力同样的卷积。

为此，`text_model(layout, d)` 构造一个 4 块的 `d2l.SeqLM`，其混合器遵循四字母 `layout` 字符串：`'G'`（`GatedDeltaNet`，4 个头）、`'A'`（`AttentionMixer`，8 个头）、`'C'`（同一注意力加宽度 4 因果卷积）以及 `'R'`（一个 `GRU`，用于下文更长的窗口）：

```{.python .input #hybrids-language-modeling-4}
%%tab pytorch
torch.set_float32_matmul_precision('high')  # fp32 matmuls may use tf32
text_mixers = {'R': lambda d: d2l.Recurrent(d2l.init_lecun(
                   nn.GRU(d, d, batch_first=True))),
               'G': lambda d: d2l.GatedDeltaNet(d, num_heads=4),
               'A': lambda d: d2l.AttentionMixer(d, num_heads=8),
               'C': lambda d: d2l.AttentionMixer(d, num_heads=8,
                                                 conv_width=4)}

def text_model(layout, d):  # 256 byte values; one block per letter
    return d2l.SeqLM(256, d, [text_mixers[c](d) for c in layout]).to(
        d2l.try_gpu())
```

```{.python .input #hybrids-language-modeling-4}
%%tab jax
jax.config.update('jax_default_matmul_precision',
                  'tensorfloat32')  # fp32 matmuls may use tf32
text_mixers = {
    'R': lambda d, rngs: nnx.RNN(nnx.GRUCell(
        d, d, recurrent_kernel_init=nnx.initializers.lecun_normal(),
        rngs=rngs), unroll=8),
    'G': lambda d, rngs: d2l.GatedDeltaNet(d, num_heads=4, rngs=rngs),
    'A': lambda d, rngs: d2l.AttentionMixer(d, num_heads=8, rngs=rngs),
    'C': lambda d, rngs: d2l.AttentionMixer(d, num_heads=8, conv_width=4,
                                            rngs=rngs)}

def text_model(layout, d):  # 256 byte values; one block per letter
    rngs = nnx.Rngs(d2l.get_key())
    return d2l.SeqLM(256, d, [text_mixers[c](d, rngs) for c in layout],
                     rngs=rngs)
```

我们通过 `d2l.text_table` 在宽度 $d = 256$ 下以 8,000 步训练 `'GGGG'`、`'GGGA'`、`'AAAA'` 与 `'CCCC'` 各两次：

```{.python .input #hybrids-language-modeling-5}
%%tab pytorch, jax
arms = {'Gated DeltaNet': ('GGGG', 256), 'hybrid': ('GGGA', 256),
        'attention': ('AAAA', 256),
        'attention, conv': ('CCCC', 256)}  # Width 256, four blocks each
trained = d2l.text_table(text_model, arms, data, num_steps=8000)
```

在 128 字节窗口上，四条臂中有三条一同收尾：`Gated DeltaNet` 约 $1.16$ nats/字节，`GGGA` 混合与带卷积的注意力约 $1.15$。只有不带卷积的 `attention` 单独落伍，在 $1.18$ 处落后约 $0.03$。在这个长度上，损失由局部语法主导：窗口开头 16 字节之后它几乎不再变化（:numref:`subsec_deep-rnn`），所以该表度量的主要是混合器组合相邻字节的能力。

可见，卷积解释了普通注意力的全部差距。有了它，注意力便与混合持平。两者最多领先 `Gated DeltaNet` $0.01$，这大约就是同一条臂两次运行之间的差距，因此我们不从中读出任何排名。在短窗口上，无论矩阵记忆还是缓存，都不具备局部混合解释不了的优势，而混合模型的单层注意力也没有带来任何我们能测量到的增益。只有在需要精确远距离查找的地方，那一层才重要（习题 :exref:`ex_hybrids-recall-in-text`）。一旦窗口足够长，它在真实文本上是否也重要？

### 长窗口

128 字节的窗口无法显示固定状态相对不断增长的缓存损失了什么，也无法显示向量状态相对矩阵记忆损失了什么。因此我们在 1,024 字节窗口上训练四个混合器：`GRU` 堆叠（`'RRRR'`）、`Gated DeltaNet`、`GGGA` 混合，以及带卷积的注意力。批大小从 64 降到 8，使每一步仍看到相同数目的字节，8,000 步看到相同数量的文本。

```{.python .input #hybrids-language-modeling-at-equal-size-1}
%%tab pytorch, jax
long_data = d2l.WikiText103(batch_size=8, num_steps=1024)  # Same bytes/step
long_arms = {'GRU': ('RRRR', 256), 'Gated DeltaNet': ('GGGG', 256),
             'hybrid': ('GGGA', 256), 'attention, conv': ('CCCC', 256)}
long_trained = d2l.text_table(text_model, long_arms, long_data,
                              num_steps=8000)  # Long context needs training
```

对窗口取平均掩盖了每个模型在窗口内何处获益。使用全部上下文的模型会随位置增长持续改进，而只总结近期字节的模型早早停止改进。为了区分两者，我们把两次运行的验证损失在长度加倍的区间 $[a, 2a)$ 上取平均，从字节 16–31 到字节 512–1,023：

```{.python .input #hybrids-language-modeling-at-equal-size-2}
%%tab pytorch, jax
losses = {name: np.mean([d2l.loss_by_position(model, long_data)
                         for model in models], 0)  # Mean of the two runs
          for name, models in long_trained.items()}
starts = [16, 32, 64, 128, 256, 512]  # Bands [a, 2a) of positions
bands = {name: [loss[a:2 * a].mean() for a in starts]
         for name, loss in losses.items()}
d2l.plot(starts, list(bands.values()), 'positions [a, 2a) in the window',
         'validation loss (nats/byte)', legend=list(bands), xscale='log',
         fmts=('-o', '-s', '--x', '-^'), figsize=(4.5, 3))
d2l.plt.xticks(starts, starts)  # Ticks at the first position of each band
print(f'{"positions":16s}', ''.join(f'{f"{a}-{2 * a - 1}":>10s}'
                                   for a in starts))
for name, band in bands.items():
    print(f'{name:16s}', ''.join(f'{v:10.3f}' for v in band))
```

更长的窗口帮助我们在这两种长度上都训练过的每一个模型。`Gated DeltaNet` 收在 $1.11$ 到 $1.12$ 之间，混合模型收在 $1.07$ 到 $1.08$ 之间，相比之下 128 字节窗口上分别是 $1.16$ 和 $1.15$。带卷积的注意力在大多数运行中收于约 $1.07$。约五分之一的运行反而收在 $1.12$ 附近，原因见下文。`GRU` 达到 $1.09$。它以明显差距成为最慢的一条臂，每步耗时约为次慢者的两倍或更多，因为只有它一步一步地处理窗口。

短窗口上持平的三条臂不再持平，表的各列显示了它们在哪里分道扬镳。从窗口开头 128 字节到最后 512 字节，`GRU` 的损失下降约 $0.07$，`Gated DeltaNet` 下降约 $0.08$。混合模型获益约 $0.13$，注意力在大多数运行中约 $0.16$。图把获益定位得更精确。到字节 127 为止，固定状态不落下风：`GRU` 在每个区间都最低，注意力在最初的几个区间最高，而混合模型与纯 `Gated DeltaNet` 难以区分。越过字节 128 后，`GRU` 与 `Gated DeltaNet` 所获无几，到最后一个区间约 $0.03$。混合模型持续下降。它在字节 128 处甩开 `Gated DeltaNet`，从字节 256 起也低于 `GRU`。在字节 512–1,023 处，它领先 `Gated DeltaNet` 约 $0.05$，领先 `GRU` 约 $0.02$。所有这些领先都来自其第四块中的那一个注意力层。

注意力下降得最多，但并非在每次运行中都如此。大多数运行中，它在字节 512–1,023 上收于 $1.03$ 到 $1.04$，领先混合模型约 $0.02$，是四个模型中最好的。约五分之一的运行落后。它整体收在 $1.12$ 左右，最后一个区间约 $1.10$，并不比 `Gated DeltaNet` 好。图与表显示的都是两次运行的均值，因此当其中一次是这样的运行时，注意力曲线收在混合曲线之上而非之下。

两类运行只相差一个事件。在大约前一千步里，所有运行的训练损失都相同。随后大多数运行的损失会在 1,000 到 5,000 之间的某一步突然下降约 $0.05$。落后的运行平滑下降，从不出现这样的骤降。这个骤降正是注意力学会复制的时刻。文本会自我重复：一个名字、一个日期或一个短语常常在一千字节内再次出现。找到刚读过的字节早先出现的位置、并预测其后所跟字节的模型，在每次这样的重复中都有收益。:citet:`Olsson.Elhage.Nanda.ea.2022` 把这一回路称为*归纳头*（induction head），我们在 :numref:`sec_what-attention-computes` 中见过它。我们可以直接检验它。在把同一段 512 字节出现两次的窗口上，出现过骤降的运行预测第二份副本的损失是第一份的 $0.6$ 到 $0.8$。落后的运行对两份副本的预测损失几乎相同，贯穿全部 8,000 步。在窗口的开头 128 字节上，几乎没有可复制的内容，两类运行无法区分。

落后的运行并不不稳定。它的损失不发散，梯度也与其他运行一样大。它只是来得晚。回路形成的步数随种子而变，而余弦调度在约 6,000 步之后所剩的学习率很少，因此到那时还未形成回路的运行就再也形不成了。短卷积在这里也像在召回任务中一样有帮助：没有它，大多数运行到 5,000 步都没有出现骤降。我们还尝试了其他学习率、去掉权重衰减以及不同的注意力头数。遗漏在其中一种情况下变得少见，但在任何情况下都未消失。当网络必须从各自单独用处不大的部件中拼装出一个回路时，这类骤降是典型的，也是在给两种架构排名之前多训练几个种子的好理由。

于是，在长上下文与足够训练下，文本以较弱的形式重现了召回任务所展示的东西。不断增长的缓存从远处字节获益最多，三个循环层中的一个注意力层能恢复其中相当一部分收益，而单靠固定状态获益最少。在 128 字节窗口上没有可用的远处字节，这正是短窗口的表无法展示这一点的原因。

## 推理内存

在自回归生成期间，每条序列的内存决定了最大服务批大小以及受内存带宽限制的解码速度：

- **分组查询注意力层**（$n_\textrm{kv} = 8$ 个维度 $d_\textrm{head} = 128$ 的键–值头，16 位浮点数）：*每个词元*存储 $2 \times n_\textrm{kv} \times d_\textrm{head} \times 2 = 4\textrm{ KB}$——$T = 128\textrm{K}$ 词元时每层达到 $512\textrm{ MB}$。
- **循环/矩阵状态层**（例如宽度 $4{,}096$、$8{,}192$ 个通道、状态维度 $128$ 的 Mamba-2，16 位浮点数）：*无论上下文长度如何*都存储固定的 $8{,}192 \times 128 \times 2 = 2\textrm{ MB}$（仅 $512$ 个词元之后就被注意力层的 KV 缓存超过）。

在混合架构中，只有注意力层积累不断增长的 KV 缓存（:numref:`fig_hy-cache`）。带 4 个注意力层的 32 层模型（八分之一，如 Jamba :cite:`Lieber.Lenz.Bata.ea.2024`）把 256K 词元的缓存从 $32\textrm{ GB}$ 削减到 $4\textrm{ GB}$，而 Qwen3-Next :cite:`Qwen.Team.2025` 与 Kimi Linear :cite:`Kimi.Team.2025b` 这类 3 比 1 Gated DeltaNet 混合把 KV 缓存减少 $4\times$。

![生成期间每条序列持有的内存随上下文长度的变化：一个带分组查询注意力（8 个维度 128 的键–值头）与 Mamba-2 尺寸循环状态的 32 层模型，16 位数。Transformer 的缓存在 256K 词元时达到 32 GB；纯循环模型在每个长度都停留在 64 MB；带 4 个注意力层的混合模型持有 Transformer 缓存的八分之一。](../img/mdl-modernrnn-hybrid-cache.svg)
:label:`fig_hy-cache`

## 本章各记忆的比较
:label:`subsec_hy-memories`

:numref:`tab_hy-memories` 将本章构建的每个序列混合器与因果注意力及混合模型放在一起比较（其中 $d$ 为模型宽度，$N$ 为状态维度，$H = 2d$ 为 Mamba 中的扩展通道数，$h$ 为头数，$T$ 为序列长度）。

:本章的记忆。文本：字节级 WikiText-103 上以 nats/字节计的验证损失，窗口 128 字节，每个模型两次运行；括号内为参数量。本节的模型训练了 8,000 步，其余训练了 1,000 步，因此只有相同步数的损失才能比较。在 1,024 字节窗口训练 8,000 步后，带卷积的注意力在大多数运行中领先，居于混合模型、GRU 与 Gated DeltaNet 之前。
:label:`tab_hy-memories`

| 记忆 | 生成时每层的状态 | 训练 | 合成任务 | 文本 |
| :-- | :-- | :-- | :-- | :-- |
| LSTM、GRU | $2d$、$d$ | 一步一步 | 门控初始接近 1 时能把一个符号保持 200 步；初始为二分之一则 50 步内丢失 | 1.29 到 1.30（4.3 M、3.8 M） |
| minGRU | $d$ | 扫描 | 100 步后处于随机水平；配合 S4D 的时间尺度可在 1,000 步后召回 | 1.34 到 1.35（2.8 M） |
| S4D | $dN$ | 卷积或扫描 | 1,000 步后可召回；选择性复制至多五分之一 | 未训练 |
| Mamba | $HN$ | 扫描 | 选择性复制达 0.98 或更高 | 1.30（4.0 M） |
| 门控线性注意力 | $d^2/h$ | 分块 | 128 个条目约召回 64 对中的一半，512 个更多 | 未训练 |
| Gated DeltaNet | $d^2/h$ | 带三角求解的分块 | 改写键达 0.95 或更高，门控线性注意力约 0.9 | 8,000 步后 1.16（3.6 M） |
| 注意力 | $2dT$ | 对所有位置融合注意力 | 每个负载的每一对 | 1.38 到 1.39；8,000 步后 1.18，带宽度 4 卷积 1.15（3.3 M） |
| 混合 | 循环状态加上每个注意力层 $2dT$ | 两者兼有 | 每一对，注意力位于两个块之一 | 8,000 步后 1.15（3.5 M） |

横向阅读各列即可概括设计上的权衡：

- 对于**低功耗流式或连续的传感器/音频处理**，即不需要精确查找任意过去词元的场景，经典的门控循环或选择性 SSM 提供紧凑的 $O(1)$ 状态处理。
- 对于**长上下文基础模型**，把分块并行的 delta 规则矩阵循环（`GatedDeltaNet`）或选择性 SSM（`Mamba-2`）与小比例完整注意力层（$1{:}3$ 到 $1{:}7$）交错，可同时获得并行的线性时间训练、小 $4\times$–$8\times$ 的推理 KV 缓存，以及精确的按内容寻址召回。

## 小结

由 $M$ 个数、每个 $b$ 比特组成的固定状态至多能区分 $2^{Mb}$ 种历史（要从词表 $V$ 召回 $k$ 个词元需 $Mb \ge k \log_2 V$）。在矩阵状态层中，容量更早地受到几何约束：由 Welch 界，$\mathbb{R}^{d_k}$ 中 $m > d_k$ 个单位键的平均平方重叠至少为 $(m - d_k)/(d_k(m - 1))$，在加法与 delta 规则两种更新下都造成键间干扰。在多查询联想召回上，纯 `GatedDeltaNet` 模型一旦对数超出其状态条目便退化，而条目翻两番可使容量按比例扩展，把单个循环块替换为完整注意力（`GA`）则在所有负载下恢复 $100\%$ 召回。混合器前的宽度 4 因果卷积必不可少，相邻的键词元与值词元才能在单层内绑定。在字节级文本上差异更小，且取决于窗口长度。128 字节窗口上，`Gated DeltaNet`、混合模型与带卷积的注意力在 8,000 步后相差约 $0.01$ nats/字节之内，普通注意力约 $0.03$ 的差距在获得同样的卷积后消失。1,024 字节窗口上各模型在字节 128 之后分化：大多数运行中注意力从远处上下文获益最多，混合模型次之，纯 `Gated DeltaNet` 获益最少。生成期间，混合模型中只有注意力层需要不断增长的 KV 缓存，推理缓存内存按注意力层占比相应削减。

## 习题

1. **计数界。**一个模型读入一个由 $k$ 个词元组成的串，词表大小为
   $V$，然后必须复现它。
    1. 证明 :eqref:`eq_hy-counting` 对如下模型成立：其状态在读取与
       写出之间有 $M$ 个数、每个 $b$ 比特，且其输出是该状态的
       确定性函数。
    1. 假设改为当串均匀抽取时，模型可以以至多 $\epsilon$ 的概率输出
       错误的串。证明 $Mb \ge k \log_2 V + \log_2(1 - \epsilon)$。（提示：数一数
       每个状态能正确解码的串。）
    1. 一个带 48 层 Mamba-2 状态（每个 16 位数下 2 MB）的模型，至多能复制
       50,000 词表中的多少个词元？为什么实际中这个规模的模型
       都远达不到？

1. **多用户的内存。**一块 80 GB 的 GPU 服务一个 32
   层模型，缓存大小如 :numref:`fig_hy-cache`，且 GPU 内存中
   16 GB 已被权重占用。
    1. 用 Transformer、带 4 个注意力层的混合模型与循环模型，
       该 GPU 一次各能服务多少条 128K 词元的
       序列？
    1. 键–值头更少的分组查询注意力，以及缓存用 8 位
       数，各自把缓存减半。把两者都应用到
       Transformer 与混合模型上，再算一遍。这两项改动中哪一项
       也能缩小混合模型的循环状态，两项改动之后这些状态
       占混合模型内存的多大份额？

1. **重叠与训练。**
    1. 训练能把一个头的键做得比随机键好多少？把界
       :eqref:`eq_hy-welch` 除以 $1/d_k$——随机单位键的平均
       平方重叠——并对 64 个键在维度 4、8、16、32 下求这一比值。
       在哪些头中训练出的键能明显优于随机键？
    1. [code] 用 4,000 和 8,000 次更新（`d2l.train_recall` 的
       `num_updates`）训练扫描中的小 Gated DeltaNet 模型。它对 32 对和
       64 对的召回会接近混合模型吗？这一答案说明小模型缺的是训练还是
       容量？
    1. [code] 把键改为从 64 个和 512 个可能的键中抽取（`num_keys`，
       并把 `recall_model` 的词表相应修改）。一条序列
       仍至多存储 64 对。为什么可能键的数量
       竟能改变召回？

1. [code] **注意力放在哪里、有多少收益？**
    1. 训练注意力在第一个块的混合模型 `AG`，并把它的
       召回与 `GA` 比较。注意力层的位置重要吗？想想哪一层能把每个键
       与紧随其后的值聚在一起。
    1. 训练同宽度的四块模型 `GGGG`、`GGGA` 与 `GAGA`。多出的两个循环
       层能否像每层状态翻两番那样推动召回曲线，而四个块中的
       一个注意力层还能召回每一对吗？

1. [code] **文本中的召回。**在字节级
   WikiText-103 的验证窗口中，标记这样的位置：其字节补全了一个至少
   八字节、且已在同一窗口中较早出现过的串。
   :exlabel:`ex_hybrids-recall-in-text`
    1. 比较训练好的 Gated DeltaNet、混合与注意力模型（`trained`）在
       标记位置与所有其他位置上的损失。注意力在召回上的优势是否出现在
       文本自我重复的地方？
    1. 用 512 字节的窗口（`num_steps=512`，每步窗口更少）重复。标记位置
       的占比如何变化，模型之间的差距随之如何变化？

1. [code] **观察复制回路的形成。**构造后半重复前半的 1,024 字节
   验证窗口。在普通 1,024 字节窗口上训练带卷积的注意力
   （`'CCCC'`），并每 250 步记录训练损失以及重复窗口
   后半的损失与前半损失之比。
    1. 该比值在哪一步降到 1 以下，训练损失是否也在同一步
       下降？
    1. 用多个种子重复。骤降出现的步数变化有多大？在 8,000 步内没有
       骤降的运行又是什么样？

[Discussions](https://d2l.discourse.group/t/36785)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §12.8]{.kicker}

混合架构：循环与全局注意力的结合<br>**信息与 Welch 容量界 · Gated DeltaNet + 注意力混合 · 局部卷积绑定 · KV 缓存扩展**
:::
:::

::: {.slide title="为什么每个固定状态都会撞上上下文内天花板"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **查询前压缩极限：**固定的循环状态 $\mathbf{S}_t$ 必须在知道将要查询哪 $20$ 个键*之前*压缩全部 $64$ 个提示对。
- **查询后注意力查找：**完整注意力保留原始 KV 表，以 $O(T)$ 内存代价实现精确随机访问。
- **混合原则：**每 3–7 个循环层交错插入 1 个稀疏注意力层。
:::

::: {.col .fig .big}
@fig:ch12-mrnn-table-lookup-ceiling
:::
:::
:::

::: {.slide title="极限 1：信息论的比特计数界"}
[抽屉原理容量极限]{.kicker}

::: {.cols .vc}
::: {.col}
$$M b \ge k \log_2 V \implies k_{\max} \le \frac{M b}{\log_2 V}$$

- **原始比特充裕：**我们的 2 层 `GG` 模型（$8$ 个 $4 \times 4$ 头）持有 **$8{,}192$ 个 `float32` 比特**，而 $64$ 个四选一的答案只携带 **$128$ 比特**（小 $>30\times$）。
- **线性代数瓶颈：**矩阵记忆远在用尽原始浮点比特之前就饱和在秩 $d_k$。
:::

::: {.col .fig}
@fig:ch12-mrnn-pigeonhole-vs-algebra
:::
:::
:::

::: {.slide title="极限 2：线性无关与 Welch 重叠界"}
[几何容量极限]{.kicker}

::: {.cols .vc}
::: {.col}
$$\operatorname{mean}_{i \neq j}\,(\mathbf{k}_i^\top \mathbf{k}_j)^2 \ge \frac{m - d_k}{d_k\,(m - 1)} \quad (m > d_k)$$

- **秩-$d_k$ Gram 缺陷：**$\mathbf{G} = \sum_{i=1}^m \mathbf{k}_i \mathbf{k}_i^\top \in \mathbb{R}^{d_k \times d_k}$ 的迹为 $m$、秩 $\le d_k$，因此 Cauchy–Schwarz 迫使 $\|\mathbf{G}\|_F^2 \ge m^2 / d_k$。
- **普适的线性下界：**适用于*每一个*线性矩阵读出 $\mathbf{y} = \mathbf{S}\mathbf{q}$（`GLA`、`DeltaNet`、`Longhorn`）。
:::

::: {.col .fig}
@fig:ch12-mrnn-welch-bound-geometry
:::
:::
:::

::: {.slide title="Welch 界对训练出的键嵌入的预言"}
[从理论到实验]{.kicker}

::: {.cols .vc}
::: {.col}
- **在 $d_k = 4, m = 64$ 时：**Welch 下界（$0.2381$）是随机重叠（$1/4 = 0.2500$）的 **$95.2\%$**，留给梯度下降减少串扰的余地几乎为零。
- **在 $d_k = 16, m = 64$ 时：**Welch 界降到 $1/5$，即 **$0.0476$**，预言头宽度在固定模型宽度 $d = 32$ 下翻两番时容量跃升 $4\times$。
:::

::: {.col .fig .big}
@fig:ch12-mrnn-welch-dk4-vs-dk16
:::
:::
:::

::: {.slide title="联想召回上的四种双块架构"}
[受控实验设计]{.kicker}

::: {.cols .vc}
::: {.col}
- **四个匹配的双块堆叠（$d = 32$）：**
  1. `GG`（$8$ 个 $4 \times 4 = 128$ 浮点数/层的头）。
  2. `GG, 4x state`（$2$ 个 $16 \times 16 = 512$ 浮点数/层的头，参数量相同）。
  3. `AA`（$2$ 个完整因果注意力层）。
  4. `GA` 混合（`GatedDeltaNet` $\to$ `Attention`，$50\%$ KV 缓存）。
:::

::: {.col .fig .big}
@fig:ch12-mrnn-four-recall-layouts
:::
:::
:::

::: {.slide title="多查询联想召回：4 到 64 个键–值对"}
[召回扫描结果]{.kicker}

两次训练运行的平均召回（$2{,}000$ 次 AdamW 更新，在对数负载 $n \in \{4, 8, 16, 32, 64\}$ 之间轮转；随机水平 $= 0.25$）：

@!hybrids-the-recall-sweep-3
:::

::: {.slide title="一层注意力抬高天花板，四倍状态把它推得更高"}
[解读召回扫描]{.kicker}

::: {.cols .vc}
::: {.col}
- **$4\times$ 状态缩放（`GG` 对 `GG, 4x state`）：**把每层的头条目从 $128$ 个浮点数翻两番到 $512$ 个，在参数量相同时把 64 对召回从 **$\approx 0.5$ 提升到 $0.8$ 至 $1.0$ 之间**。
- **短卷积为何重要：**相邻词元 $(k_i, v_i)$ 需要宽度 4 的因果卷积，第 $t$ 步的外积 $\mathbf{v}_t \mathbf{k}_t^\top$ 才能把两个词元绑定在一起。
:::

::: {.col .fig .big}
@fig:ch12-mrnn-conv4-key-value-binding
:::
:::
:::

::: {.slide title="宽度 4 因果卷积为何不可或缺"}
[局部词元绑定消融]{.kicker}

如果把 `GatedDeltaNet` 之前的宽度 $4$ 深度因果卷积去掉（设 `conv_width=1`），会发生什么？

@!hybrids-the-recall-sweep-4

- **为什么 `conv_width=1` 连 $4$ 对都失败：**在我们的序列格式中，键词元 $k_i$ 在第 $t - 1$ 步到达，值词元 $v_i$ 在第 $t$ 步到达。没有局部感受野混合（`conv_width=1`）时，第 $t$ 步的线性投影 $(\mathbf{k}_t, \mathbf{v}_t)$ 只看得到值词元 $v_i$，无法在单层内把它与前面的键词元 $k_i$ 绑定。
- **宽度 4 因果卷积桥接相邻词元：**把连续 $4$ 步混合进 $(\mathbf{Q}, \mathbf{K}, \mathbf{V})$，第 $t$ 步便能在同一次外积写入中从位置 $t-1$ 取出 $\mathbf{k}_t$、从位置 $t$ 取出 $\mathbf{v}_t$。
:::

::: {.slide title="WikiText-103 字节级：GGGG、GGGA 混合与注意力"}
[语言建模基准]{.kicker}

在 128 字节的 WikiText-103 窗口上比较 4 块、宽度 256 的 `Gated DeltaNet`（`GGGG`）、3 比 1 的 `hybrid`（`GGGA`，注意力在第 4 块）、纯因果 `attention`（`AAAA`）以及同样带宽度 4 因果卷积的注意力（`CCCC`），均训练 $8{,}000$ 步：

@!hybrids-language-modeling-5
:::

::: {.slide title="1,024 字节窗口上按位置的损失"}
[更长上下文区分各记忆]{.kicker}

::: {.cols .vc}
::: {.col}
- **设置：**批大小 $8 \times 1{,}024$ 字节的窗口，训练 $8{,}000$ 步（每步字节数相同），按位置区间 $[a, 2a)$ 对两次运行取平均。
- **固定状态趋于平缓：**到字节 $127$ 为止 `GRU` 领先，而越过字节 $128$ 后 `GRU` 与 `GGGG` 都只获益约 $0.03$。
- **混合模型持续下降：**早期与 `GGGG` 相当，到字节 $512$–$1{,}023$ 处领先 `GGGG` 约 $0.05$、领先 `GRU` 约 $0.02$。
- **注意力：**一旦归纳头形成，在最后一个区间达到 $1.03$–$1.04$（约五分之一的运行停滞在 $1.10$ 附近，抬高了均值）。
:::

::: {.col .fig .big}
@!hybrids-language-modeling-at-equal-size-2[out=2]
:::
:::
:::

::: {.slide title="陷阱：短窗口损失掩盖召回缺陷"}
[基准测试洞见]{.kicker}

::: {.cols .vc}
::: {.col}
- **短窗口损失（`T = 128`，$8{,}000$ 步）：**`GGGG`（约 $1.16$ nats/字节）、`GGGA` 与带卷积的注意力（均约 $1.15$）一同收尾；普通 `AAAA` 在 $1.18$ 处落后，仅仅因为缺少局部混合。16 字节之后损失几乎不再变化，完全说明不了召回。
- **远距离召回（`m = 64` 对，2 块）：**`GG`（$d_k = 4$）饱和在约 $50\%$，而混合模型 `GA` 达到 **$100\%$ 召回**。在 $1{,}024$ 字节窗口上，3 比 1 的 `GGGA`（**$1.07$–$1.08$ nats/字节**）以 $25\%$ 的 KV 缓存领先 `GGGG`（$1.11$–$1.12$）。
:::

::: {.col .fig .big}
@fig:ch12-mrnn-perplexity-vs-retrieval
:::
:::
:::

::: {.slide title="推理内存缩放：GQA 缓存与固定状态"}
[服务与生成占用]{.kicker}

在大规模自回归解码期间（$16$ 位 `float16` / `bfloat16`），每条序列的内存决定了最大批大小以及受内存带宽限制的解码速度：

| 层类型（宽度 $d = 4{,}096$，$16$ 位浮点数） | 每层内存公式 | $T = 512$ 时 | $T = 128\text{K}$ 时 | $T = 256\text{K}$ 时 |
| :--- | :--- | :---: | :---: | :---: |
| **分组查询注意力（$8$ 个 KV 头 $\times 128$）** | $2 \times 8 \times 128 \times 2\text{ B} \times T = 4\text{ KB} \times T$ | $2\text{ MB}$ | **$512\text{ MB}$** | **$1{,}024\text{ MB}$** |
| **Mamba-2 / Gated DeltaNet（$8{,}192 \times 128$ 状态）** | $8{,}192 \times 128 \times 2\text{ B} = \mathbf{2\text{ MB}}$ | $2\text{ MB}$ | **$2\text{ MB}$** | **$2\text{ MB}$** |

- **512 词元处的交叉点：**到 $T = 128\text{K}$ 词元时，单个 GQA 层的 KV 缓存比一个循环矩阵状态大 **$256\times$**（$512\text{ MB}$ 对 $2\text{ MB}$）。
:::

::: {.slide title="前沿混合架构中的 KV 缓存节省"}
[32 层内存缩放]{.kicker}

::: {.cols .vc}
::: {.col}
- **$256\text{K}$ 词元下的 32 层 Transformer：**每条序列 $32 \times 1\text{ GB} = \mathbf{32\text{ GB}}$ 的 KV 缓存。
- **八分之一混合（Jamba，$4$ 个注意力层 + $28$ 个 Mamba 层）：**$4 \times 1\text{ GB} + 28 \times 2\text{ MB} \approx \mathbf{4.06\text{ GB}}$（**减少 $8\times$**）。
- **四分之一混合（Qwen3-Next 与 Kimi Linear，3 比 1 的 Gated DeltaNet + 注意力）：**把 KV 缓存削减 **$4\times$**，同时保留完整的上下文内检索。
:::

::: {.col .fig .big}
![](../img/mdl-modernrnn-hybrid-cache.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="第 §{num:chap_modern_rnn} 章序列混合器总比较（1/2）"}
[架构综合]{.kicker}

| 序列混合器 | 生成时每层状态 | 并行训练方法 | 关键合成基准结果 | WikiText-103（$d=256$） |
| :--- | :---: | :--- | :--- | :---: |
| **LSTM / GRU（§{sec_lstm}）** | $2d$ / $d$ | 一步一步（$T$ 步） | $T=200$ 召回时 $1.00$，保持门偏置 $+5$ | **$1.29$–$1.30$**（$4.3\text{M}$ / $3.8\text{M}$） |
| **minGRU（§{sec_linear-recurrence}）** | $d$ | 结合扫描 | $T=1000$ 召回时 $1.00$，配合 S4D 的时间尺度 | $1.34$–$1.35$（$2.8\text{M}$） |
| **S4D（§{sec_ssm}）** | $dN$ | FFT 卷积或扫描 | $T=1000$ 固定延迟下 $1.00$；选择性复制 $\le 0.20$ | — |
| **Mamba（§{sec_mamba}）** | $HN$（$H=2d$） | 扫描 + 伴随扫描 | $1{,}024$ 步选择性复制 **$0.98+$** | **$1.30$**（$4.0\text{M}$） |
:::

::: {.slide title="第 §{num:chap_modern_rnn} 章序列混合器总比较（2/2）"}
[架构综合]{.kicker}

| 序列混合器 | 生成时每层状态 | 并行训练方法 | 关键合成基准结果 | WikiText-103（$d=256$） |
| :--- | :---: | :--- | :--- | :---: |
| **门控线性注意力（§{sec_matrix-state}）** | $d^2 / h$ | 分块 GEMM + 扫描 | 召回随 $\propto d^2/h$ 缩放；叠加改写后的键 | — |
| **Gated DeltaNet（§{sec_deltanet}）** | $d^2 / h$ | 分块三角求解 + 扫描 | 短间隔改写键 **$0.96+$**；在 $n \gg d_k$ 时饱和 | $8{,}000$ 步后 $1.16$（$3.6\text{M}$） |
| **因果注意力** | $2dT$ | Flash / 融合 GEMM | 所有对数负载下 **$1.00$**；$O(T^2)$ 计算与 $O(T)$ 缓存 | $1.38$–$1.39$；$8{,}000$ 步后 $1.18$，带卷积 $1.15$（$3.3\text{M}$） |
| **混合（`GA` / `GGGA`，§{sec_hybrids}）** | 固定状态 + 稀疏 $2dT$ | 分块 + 注意力 | 所有对数负载下 **$1.00$**，缓存小 $4\times$–$8\times$ | $8{,}000$ 步后 $1.15$（$3.5\text{M}$） |
:::

::: {.slide title="何时选用哪种序列架构"}
[设计准则]{.kicker}

::: {.cols .vc}
::: {.col}
- **无界流式与边缘（`Mamba` / `S4D` / `GRU`）：**最适合音频、机器人与传感器流，这类场景要求每步严格恒定的 $O(1)$ 内存与延迟。
- **长上下文基础模型（3 比 1 或 7 比 1 混合）：**把分块的 `GatedDeltaNet` / `Mamba-2` 与稀疏 GQA 层交错，可获得快速预填充、小 $4\times$–$8\times$ 的 KV 缓存以及 $100\%$ 的精确召回。
:::

::: {.col .fig .big}
@fig:ch12-mrnn-architecture-decision-tree
:::
:::
:::

::: {.slide title="概念自测：Welch 界与混合内存"}
[检验你的理解]{.kicker}

请完成以下三个综合计算：

1. 根据 Welch 界，维度 $d_k = 8$ 的头中 $m = 33$ 个单位键，其平均平方内积的最小可能值是多少？与随机单位键相比又如何？
2. 一块 $80\text{ GB}$ 的 GPU 中，$16\text{ GB}$ 被模型权重占用，剩下 $64\text{ GB}$ 用于推理缓存。在 $T = 128\text{K}$ 词元时（每个 GQA 层 $512\text{ MB}$、每个循环层 $2\text{ MB}$），32 层 Transformer 与带 $4$ 个注意力层的 32 层混合模型各能并发服务多少条 $128\text{K}$ 词元的序列？
3. 当键与值在相邻词元 $(t-1, t)$ 上到达时，带 `conv_width=1` 的单层矩阵记忆为什么会失败？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. Welch 下界：$\frac{33 - 8}{8 \times (33 - 1)} = \frac{25}{256} \approx \mathbf{0.0977}$（随机单位键为 $1/8 = \mathbf{0.1250}$）。
2. **32 层 Transformer：**$32 \times 0.5\text{ GB} = 16\text{ GB/序列} \implies 64 / 16 = \mathbf{4\text{ 条序列}}$。**32 层混合模型（$4$ 个注意力层 + $28$ 个循环层）：**$4 \times 512\text{ MB} + 28 \times 2\text{ MB} \approx 2.10\text{ GB/序列} \implies \lfloor 64 / 2.10 \rfloor = \mathbf{30\text{ 条序列}}$（服务并发度提高 $7.5\times$）。
3. 使用 `conv_width=1` 时，第 $t$ 步的 $\mathbf{k}_t$ 与 $\mathbf{v}_t$ 只是 $x_t$（值词元）的函数，因此 $\mathbf{v}_t \mathbf{k}_t^\top$ 永远看不到键词元 $x_{t-1}$；宽度 4 的因果卷积把 $(x_{t-1}, x_t)$ 混入同一步。
:::
:::

::: {.slide title="小结：混合架构与固定状态的极限"}
[核心要点]{.kicker}

| 原理 / 组件 | 数学 / 架构结果 | 实际含义 |
| :--- | :--- | :--- |
| **比特计数界** | $M b \ge k \log_2 V \implies k_{\max} = O(M)$ | 固定状态的召回容量与上下文长度 $T$ 无关 |
| **Welch 重叠界** | 当 $m > d_k$ 时 $\operatorname{mean}_{i \neq j}(\mathbf{k}_i^\top \mathbf{k}_j)^2 \ge \frac{m - d_k}{d_k(m - 1)}$ | 一旦存储的键数超过头宽度 $d_k$，线性矩阵读出便退化 |
| **状态宽度缩放** | $h$ 个 $d_h \times d_h$ 的头持有 $d \cdot d_h$ 个条目 | 在固定宽度 $d$ 下把头维度 $d_h$ 翻两番，对数召回容量也随之翻两番 |
| **短因果卷积** | QKV 之前的宽度 4 深度因果 `Conv1d` | 把相邻的键词元与值词元绑定进单次矩阵写入所必需 |
| **循环–注意力混合** | 3 比 1 或 7 比 1 的 `GatedDeltaNet` / `Mamba-2` + GQA | 恢复 $100\%$ 的联想召回，同时把 $128\text{K}$–$256\text{K}$ 的 KV 缓存削减 $4\times$–$8\times$ |
:::

