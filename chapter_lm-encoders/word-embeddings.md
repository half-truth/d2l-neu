# Word Embeddings
:label:`sec_lm_word_embeddings`

:numref:`sec_gpt` 的语言模型以一张表开头：词表中的每个词元都在表中占
一行数字。梯度下降在填充模型其余部分的同时也填出了这张表，而我们从未
追问过这些行究竟是什么意思。这里有一个我们本可以提出的问题。
*physician*（医师）与 *doctor*（医生）
是两个不同的词元，训练中没有任何
内容表明二者可以互换。它们的行最终会彼此接近吗？

训练之前，没有理由指望它们会接近。查一行相当于把这张表乘以一个
*one-hot*（独热）向量：除了该词的索引处为 1，其余全为 0。one-hot
向量完全不携带任何相似性：任意两个不同的词都相互正交，*doctor* 离
*physician* 与离 *banana* 一样远。这些行中蕴含的相似性，都是训练
赋予的。20 世纪 50 年代，语言学家 Zellig Harris 和 J. R. Firth
:cite:`Harris.1954,Firth.1957` 提出了这种相似性可能的来源：出现在
相似上下文中的词往往意义相近，用 Firth 的话说，“观其伴而知其义”
（you shall know a word by the company it keeps）
。physician 和
doctor 的“同伴”相同：二者都要检查病人、
开具处方。

这个问题的重要性超出词表之外。
在本章后面，相近的向量是否意味着相关的事物，
决定了搜索能否找到回答问题的段落，
而词向量正是这一想法的最小案例。
本节要问的是：学到的词向量记录了文本的哪种统计量。
在深度学习里，我们很少能先写下答案再去验证它，这里恰好是一例。
我们训练 word2vec 的 skip-gram 模型
:cite:`Mikolov.Chen.Corrado.ea.2013,Mikolov.Sutskever.Chen.ea.2013`，
它让词向量的学习成本低到足以在数十亿词上进行。
随后我们算出它的分数收敛到哪里 :cite:`Levy.Goldberg.2014`，
并在一个只有四个不同词的玩具语料库和一段 Wikipedia 语料上检验结果。
两种直接从计数计算向量的方法显示了方法的选择有多大影响，
而人们对哪些词相似的人工判断则充当标尺。
本节以这类向量无法做到的事情收尾：
让一个词拥有两个含义。

```{.python .input #word-embeddings-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #word-embeddings-imports-extras}
%%tab pytorch
import collections
import hashlib
import json
import os
import pandas as pd
import scipy.sparse.linalg
import time
import transformers
from safetensors import safe_open
```

接下来的三个单元是准备工作，初读可以跳到
:numref:`subsec_lm_cooccurrence`。它们确定了每种方法共享的设置：
每侧五个词的窗口、100 维的向量，并写明数据的来源。
与 :numref:`chap_lm_pretrained` 一样，计算耗时的结果会被存储下来：
这里是 :numref:`subsec_lm_we_eval` 的 23 次运行，
把环境变量 `D2L_RERUN=we-grid` 设好后，
可在单个 GPU 上用约十分钟复现。

```{.python .input #word-embeddings-config}
%%tab pytorch
GPU = torch.cuda.is_available()
# A job given a GPU (CUDA_VISIBLE_DEVICES set) must not fall back to the CPU
assert GPU or not os.environ.get('CUDA_VISIBLE_DEVICES'), (
    'a GPU is assigned, but PyTorch sees none')
device = d2l.try_gpu()
ARTIFACTS = {  # measured result: (registered key, file a regeneration writes)
    'we-grid': ('lm-enc-we-grid-v1', 'lm-enc-we-grid.json')}
RERUN = d2l.lm_rerun(ARTIFACTS)  # D2L_RERUN=we-grid regenerates the grid
assert GPU or not RERUN, 'regenerating the grid needs a GPU'
N_WORDS, MIN_COUNT, WINDOW = 3_000_000, 10, 5  # the corpus slice, the window
DIM, K, T_SUB, ALPHA = 100, 5, 1e-4, 0.75  # width, noise words, subsampling
EPOCHS, BATCH, LR = 5, 1024, 2e-3  # SGNS: centers per minibatch, Adam
SEEDS = (0, 1, 2)
TIC = time.time()
print(f'device {device}, RERUN={",".join(sorted(RERUN)) or False}')
```

```{.python .input #word-embeddings-data-hub}
%%tab pytorch
#@save
d2l.DATA_HUB['wikitext-103-raw-train-0'] = (
    'https://huggingface.co/datasets/Salesforce/wikitext/resolve/'
    'b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1/'
    'train-00000-of-00002.parquet',
    '3cbc792dfc0eeedf8d7333acdc15a9f536032d9a')
d2l.DATA_HUB['wordsim353'] = (  # Finkelstein et al.'s combined ratings
    'https://raw.githubusercontent.com/piskvorky/gensim/'
    '37f90ec121eb7cd401448a947e80953e0c53ccdc/gensim/test/test_data/'
    'wordsim353.tsv', '5207d1bb6dd863994fa4032f48f149bf28a5468e')
d2l.DATA_HUB['simlex999'] = (
    'https://huggingface.co/datasets/Yuti/SimLex-999/resolve/'
    'e87197824261f272ad1e9c02e32db3144bbeb0ca/data/'
    'train-00000-of-00001.parquet',
    'f3b074e2e08f83aa469f2d05c5b789b5ad2d3c49')
d2l.DATA_HUB['lm-enc-we-grid-v1'] = (  # D2L_RERUN=we-grid, RTX 4090
    d2l.LM_DATA_URL + 'lm-enc-we-grid-v1.json',
    '8c6bc0c598c8493fa407b3662f7a26472522169e')
```

```{.python .input #word-embeddings-glove-hub}
%%tab pytorch
d2l.DATA_HUB['glove.6b.50d'] = (d2l.DATA_URL + 'glove.6B.50d.zip',
                                '0b8703943ccdb6eb788e6f091b8946e82231bc4d')
d2l.DATA_HUB['glove.6b.100d'] = (d2l.DATA_URL + 'glove.6B.100d.zip',
                                 'cd43bfb07e44e6f27cbcc7bc9ae3d80284fdaf5a')
```

## 共现计数与人工评分
:label:`subsec_lm_cooccurrence`

一个词的价值由其“同伴”决定，这一想法被称为*分布式假说*
（distributional hypothesis）
。要用上它，我们必须让“同伴”变得可数，
于是我们在文本上滑动一个窗口，统计每个词在其他每个词附近出现的频率。
我们还需要一个标尺来衡量这些由计数得出的向量，而最好在任何向量存在
之前就把它定下来。标准做法是使用人们对哪些词相似的人工判断。

### WikiText-103 的一个切片

我们的文本是 WikiText-103 :cite:`Merity.Xiong.Bradbury.ea.2016` 的
前 300 万个词，这是 Wikipedia 文章的合集，
且都是该站编辑评为良好或
精选的文章。我们删去标题，把文本转为小写，按空白切分，保留由字母构成的
词元，允许一个撇号（如 *'s*）。行尾成为一个任何窗口都不跨越的断点。
出现次数少于十次的词被移出词流，与 word2vec 中一样，因为它们的行
几乎得不到什么训练。

```{.python .input #word-embeddings-slice}
%%tab pytorch
def check_sha1(path, key):  # d2l.download checks only a cached file
    with open(path, 'rb') as f:
        got = hashlib.sha1(f.read()).hexdigest()
    assert got == d2l.DATA_HUB[key][1], f'{path}: sha1 {got}'
    return path

path = check_sha1(d2l.download('wikitext-103-raw-train-0', os.path.join(
    '..', 'data', 'wikitext-103')), 'wikitext-103-raw-train-0')
lines, n = [], 0
for line in pd.read_parquet(path)['text']:
    line = line.strip().lower()
    if not line or line.startswith('= '):  # an empty line or a heading
        continue
    words = [w for w in line.split() if w.replace("'", '', 1).isalpha()]
    lines.append(words[:N_WORDS - n])
    n += len(lines[-1])
    if n == N_WORDS:
        break
vocab = d2l.Vocab([w for words in lines for w in words], min_freq=MIN_COUNT)
V = len(vocab)
ids = np.concatenate([np.array(vocab[words] + [-1]) for words in lines])
oov = np.mean(ids[ids >= 0] == vocab.unk)
ids = ids[ids != vocab.unk]  # word ids, -1 at each line end
counts = np.bincount(ids[ids >= 0], minlength=V)
print(f'{n:,} tokens in {len(lines):,} lines, '
      f'{len(collections.Counter(w for l in lines for w in l)):,} types\n'
      f'vocabulary {V:,} (count >= {MIN_COUNT}), {oov:.1%} of tokens '
      'outside it')
```

三百万个词元用了约 86,000 个不同的词。
词表中只剩 17,997 个条目出现十次或更多，
然而被排除在外的词只占词元的 5%。频率截断丢掉了大多数词的类型，
却只丢掉很少的词元。这正是 Zipf 定律在起作用
（:numref:`subsec_natural-lang-stat`）：一个词的频率大致按其排名的幂
下降，所以少数几个词就构成了一篇文本的大部分。

### 计数矩阵

设 $X_{wo}$ 为词 $o$ 出现在词 $w$ 的 $W = 5$ 个位置范围内的次数。
我们称 $w$ 为*中心*词（center），$o$ 为*上下文*词（context）。
每一对都从两端各计一次，所以 $\mathbf{X}$ 是对称的。
`cooccurrence_counts` 把它构建为稀疏矩阵，
对每个距离 $d = 1, \ldots, W$ 做一次稀疏加法，
并略去跨越断点的词对。

```{.python .input #word-embeddings-cooccurrence}
%%tab pytorch
#@save
def cooccurrence_counts(corpus, vocab_size, window=5, weighting='uniform'):
    """Word-context counts within `window` positions as a symmetric
    scipy.sparse.csr_matrix (float64). `corpus` is a 1-D array of word ids
    with -1 at sentence breaks, which no pair crosses; `weighting` is
    'uniform' (each pair counts 1) or 'harmonic' (1/distance)."""
    import scipy.sparse
    if weighting not in ('uniform', 'harmonic'):
        raise ValueError(f'unknown weighting {weighting!r}')
    corpus = np.asarray(corpus)
    sentence = np.cumsum(corpus < 0)  # the sentence of each position
    X = scipy.sparse.csr_matrix((vocab_size, vocab_size))
    for d in range(1, window + 1):  # all pairs at distance d
        a, b = corpus[:-d], corpus[d:]
        ok = (a >= 0) & (b >= 0) & (sentence[:-d] == sentence[d:])
        a, b = a[ok], b[ok]
        w = 1.0 if weighting == 'uniform' else 1.0 / d
        X = X + scipy.sparse.csr_matrix(  # duplicate entries are summed
            (np.full(2 * len(a), w), (np.r_[a, b], np.r_[b, a])),
            shape=(vocab_size, vocab_size))
    return X
```

哪些词对的计数最大？
在阅读输出之前，这个问题值得一猜。

```{.python .input #word-embeddings-counts}
%%tab pytorch
tic = time.time()
X = d2l.cooccurrence_counts(ids, V, WINDOW)
print(f'{X.nnz:,} nonzero counts of {V * V:,} ({X.nnz / V**2:.2%}), '
      f'{X.sum():,.0f} (word, context) pairs, {time.time() - tic:.1f} s')
# X[w, o]: how often o occurs in the window of w; X is symmetric, so its
# upper triangle lists each pair of words once
upper = scipy.sparse.triu(X).tocoo()
for i in np.argsort(-upper.data)[:5]:
    a, b = (vocab.idx_to_token[j] for j in (upper.row[i], upper.col[i]))
    print(f'    {a:>5} {b:<5} {upper.data[i]:9,.0f}')
```

*the* 胜出，与它自己以及另外四个虚词配对：*of*、*in*、*and*、*to*。
这并不是 Firth 心目中的“同伴”。原始计数度量的主要是两个词有多常用，
而不是它们是否属于彼此。
另请注意这个矩阵有多空：
3.24 亿个单元里只有 2% 存有计数。

逐点互信息对频率做了校正（:numref:`subsec_mdl-pmi`）。
它把一对词实际共同出现的频率，
与两个词彼此独立放置时会共同出现的频率相比较。
记 $p(w, o) = X_{wo} / \sum_{w', o'} X_{w'o'}$ 为所有词对中
$(w, o)$ 所占的份额，$p(w)$ 与 $p(o)$ 为其行和与列和。
那么

$$\textrm{pmi}(w, o) = \log \frac{p(w, o)}{p(w)\, p(o)}$$

对相互吸引的词对为正，对相互排斥的词对为负。

```{.python .input #word-embeddings-pmi}
%%tab pytorch
row = np.asarray(X.sum(axis=1)).ravel()  # p(w) is row / X.sum()
for a, b in (('the', 'of'), ('the', 'the'), ('prime', 'minister')):
    i, j = vocab.token_to_idx[a], vocab.token_to_idx[b]
    print(f'pmi({a}, {b}) = {np.log(X[i, j] * X.sum() / (row[i] * row[j])):.2f}'
          f' from {X[i, j]:,.0f} pairs')
```

按这一度量，计数第二大的是 *the* 与 *of*，它们只有微弱的关联，pmi 为
0.36；而 *the* 甚至排斥它自己（$-0.27$）：
两个 *the* 在五词范围内相邻的次数，少于其频率所预测的。
*prime* 与 *minister* 只在 166 个窗口中相遇，但它们的 pmi 为 6.55，
所以它们共同出现的次数约为随机预测的 700 倍。
对于那 98% 从未出现的词对，pmi 为 $-\infty$，
任何有限输出的模型都无法复现这一取值。
下文的每种方法都必须决定如何处理这些词对。

### 人工相似度评分

*WordSim353* :cite:`Finkelstein.Gabrilovich.Matias.ea.2002` 收录了 353
个由人工评分的词对，其评分混合了相关性与相似性：
*cup* 与 *coffee* 得分很高。
*SimLex-999* :cite:`Hill.Reichart.Korhonen.2015` 收录了 999 个
只为相似性评分的词对。
*clothes* 与 *closet* 在 WordSim353 中被评为密切相关，在那里得分却很低。
closet 是放 clothes 的地方，这让二者相关而不相似。

要给一张向量表打分，我们计算每个被评分词对的余弦，
再计算余弦与评分之间的 Spearman 相关系数 $\rho$。
秩相关只用到两个列表的次序，
所以余弦与评分的尺度都无关紧要。
`spearman_eval` 还会报告 95% 自助区间，
其做法与 :numref:`sec_lm_eval_suites` 相同：对词对重采样 2,000 次。

```{.python .input #word-embeddings-spearman}
%%tab pytorch
#@save
SpearmanResult = collections.namedtuple(
    'SpearmanResult', 'rho ci n_covered n_total cosines')

#@save
def spearman_eval(embeddings, vocab, pairs, n_boot=2000, seed=0):
    """Spearman correlation between the cosine similarities of embeddings
    and the human scores of `pairs` (a DataFrame with columns word1, word2,
    score), on the pairs whose two words `vocab` (a d2l.Vocab or a
    TokenEmbedding) holds; `ci` is the 95% percentile interval of n_boot
    resamples of those pairs (nan for n_boot=0), `cosines` their cosines."""
    from scipy.stats import rankdata
    idx = vocab.token_to_idx
    covered = [w1 in idx and w2 in idx
               for w1, w2 in zip(pairs.word1, pairs.word2)]
    p = pairs[covered]
    Z = F.normalize(torch.as_tensor(embeddings).float(), dim=1)
    i = torch.tensor([idx[w] for w in p.word1], dtype=torch.long)
    j = torch.tensor([idx[w] for w in p.word2], dtype=torch.long)
    cos = (Z[i] * Z[j]).sum(1).double().numpy()
    human = p.score.to_numpy(np.float64)

    def rho(a, b):  # Pearson correlation of the ranks, along the last axis
        a, b = rankdata(a, axis=-1), rankdata(b, axis=-1)
        a, b = a - a.mean(-1, keepdims=True), b - b.mean(-1, keepdims=True)
        return (a * b).sum(-1) / np.sqrt((a * a).sum(-1) * (b * b).sum(-1))

    ci = (math.nan, math.nan)
    if n_boot:
        b = np.random.default_rng(seed).integers(0, len(p), (n_boot, len(p)))
        ci = tuple(np.quantile(rho(cos[b], human[b]), [0.025, 0.975]))
    return SpearmanResult(float(rho(cos, human)), tuple(map(float, ci)),
                          len(p), len(pairs), cos)
```

含有词表之外单词的词对无法打分。丢掉它会悄然缩小测试集，
所以我们统计保留下来的词对数量。

```{.python .input #word-embeddings-similarity-data}
%%tab pytorch
SOURCES = {'WordSim353': 'wordsim353', 'SimLex-999': 'simlex999'}
SETS = {
    'WordSim353': pd.read_csv(d2l.download_keyed('wordsim353'), sep='\t',
                              comment='#', header=None),
    'SimLex-999': pd.read_parquet(d2l.download_keyed('simlex999'))}
covered = {}
for name, df in SETS.items():
    df = df.iloc[:, :3].set_axis(['word1', 'word2', 'score'], axis=1)
    SETS[name] = df = df.assign(word1=df.word1.str.lower(),
                                word2=df.word2.str.lower())
    covered[name] = sum(w1 in vocab.token_to_idx and w2 in vocab.token_to_idx
                        for w1, w2 in zip(df.word1, df.word2))
    print(f'{name}: {covered[name]} of {len(df)} pairs covered')
```

该切片覆盖了 353 个 WordSim353 词对中的 295 个，以及 999 个
SimLex-999 词对中的 865 个。在另一个词表下计算的相关系数，
因此是另一个测试集上的相关系数。

随机向量能得多少分？平均当然是零，但任何一次抽样都不是零。
对于 $n$ 个无关联的词对，秩相关的标准差约为 $1/\sqrt{n - 1}$，
295 个词对时为 0.058，
865 个词对时为 0.034。
二十张随机表应在零的两侧各展开约两倍的范围。

```{.python .input #word-embeddings-floor}
%%tab pytorch
floor = {name: [d2l.spearman_eval(
    torch.randn(V, DIM, generator=torch.Generator().manual_seed(s)), vocab,
    p, n_boot=0).rho for s in range(20)] for name, p in SETS.items()}
for name, r in floor.items():
    print(f'{name}: random vectors, rho mean {np.mean(r):+.3f}, '
          f'range [{min(r):+.3f}, {max(r):+.3f}] over 20 seeds')
```

在 WordSim353 上确实如此：从 $-0.10$ 到 $+0.13$。
在 SimLex-999 上范围略窄一些，从 $-0.05$ 到 $+0.04$。
一种方法必须先越过这一下限，其相关系数才有意义；
在 WordSim353 上，0.1 的相关系数毫无意义。

## 带负采样的跳字模型
:label:`subsec_negative-sampling`

取 :numref:`sec_gpt` 的 GPT，去掉词元表与输出层之间的一切，
让它预测一个词周围的词，而不是下一个词。
剩下的就是跳字模型（skip-gram）。
它保留两张表，每个词一行。
$\mathbf{V}$ 的行 $\mathbf{v}_w$ 是*中心向量*，
当 $w$ 位于窗口中央时使用；
$\mathbf{U}$ 的行 $\mathbf{u}_o$ 是*上下文向量*，当 $o$ 是邻居之一时使用。
模型用内积 $s(w, o) = \mathbf{u}_o^\top \mathbf{v}_w$ 给词对打分。
那个 GPT 两端共用一张表，读入词元又给词元打分。
跳字模型不绑定它的两张表，而且理由充分。
若只用一张表，一个词与自己的得分会是 $\|\mathbf{v}_w\|^2$，
永远不会为负，于是在下文的记号下，模型会给每个词至少五五开的机会
$\sigma(\|\mathbf{v}_w\|^2) \geq 1/2$ 成为自己的邻居。
然而在我们的切片里，大多数词从未出现在距自己五个位置之内。

最直接的预测器是对整个词表做 softmax：$p(o \mid w) =
\exp(s(w, o)) / \sum_{o'} \exp(s(w, o'))$。它的归一化项需要为每一行
算一个分数：在我们的切片上，每个观测到的词对要算 17,997 个分数，
完整词表则是数百万个。GPT 也要计算这样的归一化项，但在那里它只是
众多层中的一笔开销。跳字模型没有层，归一化项几乎会是它的全部工作量，
而 word2vec 本就是为在普通处理器上跑数十亿词而写的。*负采样*
（negative sampling）把一次大分类换成几次二分类
:cite:`Mikolov.Sutskever.Chen.ea.2013`，这样训练的跳字模型简称为
SGNS。模型学习把观测到的上下文词 $o$ 与从分布 $P$ 抽取的 $K$ 个噪声词
$o_1, \ldots, o_K$ 区分开，
我们取 $K = 5$。
对一个观测到的词对，
损失为

$$\ell(w, o) = -\log \sigma\big(\mathbf{u}_o^\top \mathbf{v}_w\big) - \sum_{k=1}^{K} \log \sigma\big(-\mathbf{u}_{o_k}^\top \mathbf{v}_w\big),$$
:eqlabel:`eq_lm_sgns_loss`

其中 $\sigma(s) = 1/(1 + e^{-s})$ 是 sigmoid。第一项把真实词对的
分数推高，求和项把噪声词对的分数压低。
一个词对现在的代价是 $1 + K = 6$ 次内积，而不是 17,997 次。

我们把中心词与一个上下文词或噪声词之间每个被打分的词对称为一个
*槽位*（slot）；:numref:`fig_lm_sgns_pmi` 展示了一个观测词对的六个
槽位。`sgns_loss` 把 :eqref:`eq_lm_sgns_loss` 计算为二元交叉熵，并按
槽位报告。开始时每个分数都为零，一个槽位的代价是
$\log 2 \approx 0.693$。

![带负采样的跳字模型。中心词 *steam* 五个位置之内的每个词都是上下文词。词对 (*steam*, *piston*) 由中心向量 $\mathbf{v}_w$（$\mathbf{V}$ 的一行）与上下文向量 $\mathbf{u}_o$（$\mathbf{U}$ 的一行）的内积打分。它的 $K = 5$ 个噪声词按正比于 $n(o)^{0.75}$ 的概率抽取，填入其余目标为 0 的槽位。右：:numref:`subsec_lm_sgns_pmi` 的玩具语料库的最优分数，噪声按频率抽取；该小节推导并解释了这些分数。](../img/mdl-lm-encoders-sgns-pmi.svg)
:label:`fig_lm_sgns_pmi`

```{.python .input #word-embeddings-sgns-loss}
%%tab pytorch
#@save
def sgns_loss(v, u, centers, contexts_negatives, labels, masks):
    """Skip-gram with negative sampling: the binary cross-entropy of the
    scores u_o^T v_w of each center (centers, shape (B,)) with its context
    and noise words (contexts_negatives, (B, L)), labels 1 for a context
    word and 0 for a noise word, averaged over the slots where masks is 1.
    v and u are the center and the context tables (nn.Embedding)."""
    scores = torch.einsum('bd,bld->bl', v(centers), u(contexts_negatives))
    loss = F.binary_cross_entropy_with_logits(
        scores, labels.float(), weight=masks.float(), reduction='sum')
    return loss / masks.sum()
```

### word2vec 的配方
:label:`subsec_lm_word2vec_recipe`

word2vec 配方中的三个选择决定了损失会看到哪些词对。
第一和第三个是工程细节，代码跑起来之后读者可以忘掉。
第二个——0.75 次幂——看似随意，却是最值得记住的一个，
因为它会在下文的分析中再次出现。

第一个选择是*子采样*（subsampling）。
含 *the* 的词对在计数中占主导，对两个词本身都说不了什么，
却会占去大部分训练时间。
所以，若一个词占文本份额 $f(w)$，它的每次出现都以概率

$$\max\left(1 - \sqrt{t / f(w)},\, 0\right), \quad t = 10^{-4}.$$

比 $t$ 更稀少的词总是被保留，
占文本 1% 的词则以概率 $\sqrt{10^{-4}/10^{-2}} = 0.1$ 保留。
这个判定按每次出现独立进行，
所以一个高频词仍留在词表中，却失去了它的大多数出现。
稀疏化之后，窗口能够延伸得更远。

第二个选择是噪声分布。
若按频率抽取，一个稀少词几乎永远不会充当噪声词，
也就没有什么会压低它的分数。
因此，$o$ 以正比于 $n(o)^\alpha$ 的概率 $P_\alpha(o)$ 抽取，
其中 $n(o)$ 是 $o$ 的出现次数，$\alpha = 0.75$。
$\alpha = 1$ 时按频率抽取噪声词，$\alpha = 0$ 时均匀抽取。
介于其间的幂次把频率压平：一个比另一个词频繁 100 倍的词被抽取的次数只约为其 32 倍。

第三个选择是窗口。近处的邻居比远处的邻居更能说明一个词，
所以 word2vec 为每个中心词从 $1, \ldots, W$ 中均匀抽取一个宽度 $b$，
只使用 $b$ 个位置之内的上下文词。
距离为 $d$ 的词于是以概率 $(W - d + 1)/W$ 被使用，
所以距离 1 到 5 分别带有权重 1、0.8、0.6、0.4 和 0.2。

各中心词的上下文词数量不同，
所以一个小批量给每个中心词一行 60 个槽位：
$2W = 10$ 个窗口位置各一个上下文槽位，
其后每个上下文槽位跟 $K = 5$ 个噪声槽位。
掩码标出空的窗口位置，被掩蔽的上下文槽位及其噪声槽位不得进入损失，
否则模型会学会给填充打分。
下一个单元准备一个 epoch，并打印一个小批量的一行。

```{.python .input #word-embeddings-sgns-data}
%%tab pytorch
def keep_mask(ids, counts, t, rng):
    """Which positions survive subsampling: a word of frequency f is kept
    with probability min(1, sqrt(t / f)), independently per occurrence;
    breaks (-1) are always kept."""
    f = counts / counts.sum()
    keep = np.minimum(1.0, np.sqrt(t / np.maximum(f, 1e-30)))
    return (ids < 0) | (rng.random(len(ids)) < keep[np.maximum(ids, 0)])

def noise_table(counts, alpha):
    """The noise distribution, proportional to count^alpha over the words
    that occur."""
    w = np.where(counts > 0, counts.astype(np.float64) ** alpha, 0.0)
    return torch.tensor(w / w.sum(), dtype=torch.float32)

def pairs(ids, window, rng):
    """Each center with the ids of its context words as a row of 2 window
    slots (-1 where a slot is empty): a window size b in 1..window is drawn
    per center, and a context word lies at most b positions away in the
    same sentence. Centers without a context word are dropped."""
    n, pos = len(ids), np.arange(len(ids))
    sentence, b = np.cumsum(ids < 0), rng.integers(1, window + 1, n)
    ctx = np.full((n, 2 * window), -1)
    for d in range(1, window + 1):
        for col, j in ((window - d, pos - d), (window + d - 1, pos + d)):
            inside = (j >= 0) & (j < n)
            j = np.clip(j, 0, n - 1)
            ok = inside & (d <= b) & (sentence[j] == sentence) & (ids[j] >= 0)
            ctx[ok, col] = ids[j[ok]]
    keep = (ids >= 0) & (ctx >= 0).any(1)
    return ids[keep], ctx[keep]

def sgns_batches(centers, ctx, noise, K, batch_size, gen):
    """Shuffled minibatches (centers, contexts_negatives, labels, masks):
    the 2 window context slots, then K noise words per slot, drawn from
    noise; a noise word counts only if its context slot does."""
    dev = noise.device
    c, ctx = torch.from_numpy(centers).to(dev), torch.from_numpy(ctx).to(dev)
    S = ctx.shape[1]
    labels = torch.cat([torch.ones(S), torch.zeros(S * K)]).to(dev)
    perm = torch.randperm(len(c), generator=gen, device=dev)
    for i in range(0, len(perm), batch_size):
        idx = perm[i:i + batch_size]
        x = ctx[idx]
        neg = torch.multinomial(noise, len(idx) * S * K, replacement=True,
                                generator=gen).view(len(idx), S * K)
        m = (x >= 0).float()
        yield (c[idx], torch.cat([x.clamp(min=0), neg], 1),
               labels.expand(len(idx), -1),
               torch.cat([m, m.repeat_interleave(K, 1)], 1))

rng, gen = np.random.default_rng(0), torch.Generator(device).manual_seed(0)
centers, ctx = pairs(ids[keep_mask(ids, counts, T_SUB, rng)], WINDOW, rng)
print(f'one epoch: {len(centers):,} of {np.sum(ids >= 0):,} positions are '
      f'centers ({np.mean(ctx >= 0) * 2 * WINDOW:.1f} context words each)')
batch = next(sgns_batches(centers, ctx, noise_table(counts, ALPHA).to(device),
                          K, BATCH, gen))
for part, x in zip(('centers', 'contexts_negatives', 'labels', 'masks'),
                   batch):
    print(f'{part:>18}: {tuple(x.shape)}')
tokens = vocab.to_tokens(batch[0].tolist())  # the first row whose center
r = next(i for i, w in enumerate(tokens)  # is a word of four or more letters
         if w.isalpha() and len(w) >= 4)
words = [vocab.idx_to_token[x] if m else '<pad>' for x, m in zip(
    batch[1][r].tolist(), batch[3][r].tolist())]
j = batch[3][r, :2 * WINDOW].argmax().item()  # the first filled slot
print(f'row {r}: center {tokens[r]!r}')
print('    context slots, offsets -5..-1 and +1..+5:\n       ',
      ' '.join(words[:2 * WINDOW]))
print(f'    noise words of slot {j} ({words[j]!r}):',
      ' '.join(words[2 * WINDOW + j * K:2 * WINDOW + (j + 1) * K]))
print(f'    labels: {int(batch[2][r].sum())} ones, then zeros; masks keep '
      f'{int(batch[3][r].sum())} of {batch[3].shape[1]} slots')
```

子采样移走了一半的位置：280 万个位置中有 140 万个留存为中心词。
一个小批量是 1,024 行这样的块。
在打印出的那行里，中心词是 *years*，
抽到的窗口宽度为一个词，所以掩码保留两个上下文槽位 *era* 与
*francis*，以及它们的 10 个噪声槽位：60 个中的 12 个。

### 训练

两张 17,997 行、100 列的表分别存放 $\mathbf{V}$ 与 $\mathbf{U}$。
我们按 word2vec 的方式初始化：中心行小而随机，上下文行为零，
于是每个分数都从零开始。
word2vec 程序随后以衰减的学习率运行朴素的随机梯度下降；
我们改用 Adam 来更新这两张表。
每个 epoch 都重新抽取子样本、窗口与噪声词。
我们评估中心词表 $\mathbf{V}$，并出于比较，
评估和 $\mathbf{V} + \mathbf{U}$——
GloVe 的作者就是把后者当作他们的词向量使用的。
每个槽位的损失从 $\log 2$ 起步，而要击败的相关系数是随机向量的那些。

```{.python .input #word-embeddings-sgns-train}
%%tab pytorch
def train_sgns(ids, counts, alpha=ALPHA, subsample=True, seed=0,
               epochs=EPOCHS, verbose=True):
    """Train SGNS on the id stream; returns the center and the context
    tables V and U as CPU tensors."""
    torch.manual_seed(seed)
    rng, gen = np.random.default_rng(seed), torch.Generator(device)
    gen.manual_seed(seed)
    v, u = nn.Embedding(V, DIM), nn.Embedding(V, DIM)
    nn.init.uniform_(v.weight, -0.5 / DIM, 0.5 / DIM)  # as word2vec does
    nn.init.zeros_(u.weight)
    v, u = v.to(device), u.to(device)
    opt = torch.optim.Adam([v.weight, u.weight], lr=LR)
    noise = noise_table(counts, alpha).to(device)
    for epoch in range(epochs):
        tic, total, n = time.time(), 0.0, 0
        kept = ids[keep_mask(ids, counts, T_SUB, rng)] if subsample else ids
        centers, ctx = pairs(kept, WINDOW, rng)
        for batch in sgns_batches(centers, ctx, noise, K, BATCH, gen):
            loss = d2l.sgns_loss(v, u, *batch)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total, n = total + loss.item(), n + 1
        if verbose:
            print(f'epoch {epoch + 1}: loss {total / n:.4f}, '
                  f'{time.time() - tic:.1f} s')
    return v.weight.detach().cpu(), u.weight.detach().cpu()

def report(E, name):
    """Spearman correlation with both rating sets, with intervals."""
    out = [f'{s} {r.rho:.3f} [{r.ci[0]:.3f}, {r.ci[1]:.3f}]' for s, r in
           ((s, d2l.spearman_eval(E, vocab, p)) for s, p in SETS.items())]
    print(f'{name:>10}: ' + '; '.join(out))

tic = time.time()
sgns_v, sgns_u = train_sgns(ids, counts)
print(f'{time.time() - tic:.0f} s')
report(sgns_v, 'SGNS V')
report(sgns_v + sgns_u, 'SGNS V+U')
```

训练在单个 GPU 上用时不到半分钟。每个槽位的损失按 epoch 平均，
从第一个的 0.46 降到第五个的 0.37，中心向量与评分的相关系数在
WordSim353 上为 $\rho = 0.56$，
在 SimLex-999 上为 0.18。两个区间的
下端 0.48 与 0.11，也远高于随机下限。SimLex-999 是更难的测试，
因为窗口记录的是哪些词一起出现，这是相关性，而 SimLex-999 问的是
相似性。*hot* 与 *cold* 共享它们的上下文，却并不相似。
和 $\mathbf{V} + \mathbf{U}$ 的得分略高一些，
为 0.58 与 0.20。论文们
报告的表各不相同，所以我们全文固定使用 $\mathbf{V}$；这个差别是否
真实存在，见练习 :exref:`ex_lm_we-tables`。

## 分解共现统计量
:label:`subsec_lm_sgns_pmi`

损失教会了分数什么？答案是本节的主要结果，而它只需几行。假设向量有
足够多的维度，使每个分数 $s(w, o)$ 都能自由取值。
对一张 100 列的表
来说这是一个大胆的假设，我们还会回到这一点。把损失在语料库上求和后，
它便分解为每个词对一次的逻辑回归。
词对 $(w, o)$ 作为正样本出现
$X_{wo}$ 次，作为噪声对约出现 $K\, n_w\, P(o)$ 次，其中
$n_w = \sum_o X_{wo}$ 统计以 $w$ 为中心的观测词对：这 $n_w$ 个词对
各抽取 $K$ 个噪声词，每次抽到 $o$ 的概率是 $P(o)$。

我们来解一个这样的问题。一个自由分数 $s$ 遇到 $a$ 个正样本与 $b$ 个
负样本时，产生的损失为 $-a \log \sigma(s) - b \log
\sigma(-s)$。由于 $\sigma'(s) = \sigma(s)(1 - \sigma(s))$ 且
$\sigma(-s) = 1 - \sigma(s)$，它的导数是

$$-a\,\big(1 - \sigma(s)\big) + b\, \sigma(s),$$

它在 $\sigma(s) = a/(a + b)$ 处为零，
即在 $s = \log(a/b)$ 处。
最优分数就是两个计数之比的对数。在我们的情形里，这个比是
$X_{wo} / (K n_w P(o))$，且由于 $X_{wo}/n_w = p(w, o)/p(w)$，
其对数分解为三项。最优值为

$$s^*(w, o) = \log \frac{X_{wo}}{K\, n_w\, P(o)} = \textrm{pmi}(w, o) - \log K + \log \frac{p(o)}{P(o)}.$$
:eqlabel:`eq_lm_sgns_optimum`

在其最优值处，跳字模型按词对的逐点互信息给词对打分，再向下平移
$\log K$，并加上一个取决于噪声分布的偏移项。若噪声按频率抽取，
偏移项消失，
分数矩阵 $\mathbf{V}\mathbf{U}^\top$ 便对平移后的 PMI
矩阵做分解 :cite:`Levy.Goldberg.2014`。
这相当出人意料：一个以神经
网络的面目出现、用随机梯度下降在数十亿词上训练出来的模型，竟在近似
一张我们本可以直接从计数写下的统计量表。附录要求在任意噪声分布下
完整证明这一点（:numref:`sec_mdl-mi-estimation` 的练习
:exref:`ex_mdl-mutual-information-negative-sampling-pmi`）
。

在 $\alpha = 0.75$ 时偏移项仍在，且它只取决于上下文词。一个稀少词被
当作噪声抽到的次数多于其频率所暗示的，$P(o) > p(o)$，所以偏移项压低
了它的分数。
word2vec 的作者选择 0.75 次幂是因为它比 0 或 1 效果更好；
最优值说明了它为何有效 :cite:`Levy.Goldberg.Dagan.2015`。
它抵消了
PMI 最著名的弱点：两个只相遇一次的稀少词会得到非常大的值。

这个结果只在最优值处、且只在分数自由取值时成立。一张 100 列的表无法
表示 17,997 行的任意矩阵，
而对那 98% 没有计数的词对来说最优值是
$-\infty$。我们先在结果必须精确成立的地方——一个规模小到分数可以
自由取值的语料库——检验它。然后我们用两种方法直接分解计数，最后
测量训练出的模型离它有多近。

### 一个玩具语料库

玩具语料库有 40 个词元、四个词：*ice*、
*steam*、*solid* 和 *gas*。
窗口为 1 时全部 16 个词对都出现，所以每个最优值都是有限的。该单元
在 float64 下用 L-BFGS 对每个词对的一个自由分数最小化期望损失，
一次噪声按频率抽取，一次取 $\alpha = 0.75$。在前一种情形，每个分数
应是其词对的 pmi 减去 $\log 5 \approx 1.609$，即
:numref:`fig_lm_sgns_pmi` 右侧的矩阵。

```{.python .input #word-embeddings-toy-pmi}
%%tab pytorch
TOY = ('ice ice steam gas steam ice solid ice steam gas ice solid steam '
       'solid steam gas gas steam gas steam steam ice gas steam solid gas '
       'steam solid solid ice solid ice ice solid gas steam gas steam gas '
       'solid').split()
toy_words = ['ice', 'steam', 'solid', 'gas']
Xt = d2l.cooccurrence_counts([toy_words.index(w) for w in TOY], 4,
                             window=1).toarray()
n_w, n_o, total = Xt.sum(1), Xt.sum(0), Xt.sum()
pmi = np.log(Xt * total / np.outer(n_w, n_o))

def free_optimum(X, K, P):
    """Scores s(w, o), one free number per pair, minimizing the expected
    SGNS loss: X[w, o] positives, K X[w].sum() P(o) noise draws."""
    X, P = torch.tensor(X), torch.tensor(P)
    s = torch.zeros_like(X, requires_grad=True)
    opt = torch.optim.LBFGS([s], max_iter=500, tolerance_grad=1e-12,
                            tolerance_change=1e-16,
                            line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad()
        loss = (X * F.softplus(-s) + K * X.sum(1, keepdim=True) * P
                * F.softplus(s)).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return s.detach().numpy()

show4 = lambda A: pd.DataFrame(A, toy_words, toy_words).round(3)
print('counts (window 1):', show4(Xt).astype(int), sep='\n')
opt = {}
for alpha in (1.0, 0.75):
    P = n_o ** alpha / (n_o ** alpha).sum()
    s = opt[alpha] = free_optimum(Xt, K, P)
    shifted = pmi - np.log(K)
    err = [np.abs(s - shifted).max(),
           np.abs(s - shifted - np.log(n_o / total / P)).max()]
    print(f'alpha = {alpha}: max |s* - (pmi - log K)| = {err[0]:.1e}, '
          f'max |s* - (pmi - log K + log(p/P))| = {err[1]:.1e}')
    assert err[1] < 1e-6  # the stated optimum, for either noise
for alpha, s in opt.items():
    print(f's* for alpha = {alpha}:', show4(s), sep='\n')
```

两个预测都精确到优化器的精度 $10^{-7}$，
且在 $\alpha = 0.75$ 时只有
计入偏移项才成立。这里偏移项本身很小，至多 0.05，因为四个词的出现
次数大致相当（它们的行和为 17、24、
17 与 20），所以 0.75 次幂几乎
不改变噪声分布。而在切片上，词频跨越几个数量级，同样的偏移项会把
稀少上下文词的分数移动得多得多。

有一个条目可以手算。*steam* 与 *gas* 在 78 个词对中共同出现 13 次，
它们的行和为 24 与 20，所以其 pmi 为
$\log(13 \cdot 78 / (24 \cdot 20)) \approx 0.75$，是十六个值中最大的。
减去 $\log 5$ 得 $-0.86$，
即图中最暗的两个单元格，也是 $\alpha = 1$
时打印表格中最大的条目。于是每个最优分数都是负的。负分数并不表示
两个词相互排斥，只表示它们相遇的次数少于随机预测的 $K$ 倍
（练习 :exref:`ex_lm_we-toy-k`）。

### 正 PMI 与截断 SVD

既然跳字模型近似的是一个已知的矩阵，为什么不直接算出矩阵并分解它？
障碍在于：从未出现的词对的 pmi 是 $-\infty$，而几乎所有词对都从未
出现。标准的补救办法是*正 PMI*，
$\max(\textrm{pmi}(w, o), 0)$，它把
每个缺失词对保持为零，矩阵保持稀疏。它也丢掉了那些只说明词对比随机
更罕见、小语料库又估计不好的负值。`ppmi` 可以先把上下文分布提升到
某个幂 $\alpha$，这是平滑噪声的对应做法
:cite:`Levy.Goldberg.Dagan.2015`，
我们与跳字模型一样取
$\alpha = 0.75$。它也可以减去一个平移量，这里我们保持在零。跳字模型
最优值中的 $\log K$ 来自它的 $K$ 个噪声词，而分解计数的做法不抽取
噪声词。此外，
$\log 5 \approx 1.6$ 的平移会把 pmi 介于 0 与 1.6
之间的每个词对——即那些弱关联的词对——都置为零。这是否有益，
是练习 :exref:`ex_lm_we-toy-k` 的问题。

给定秩的最优分解有闭式解。由 Eckart--Young 定理
（:numref:`subsec_mdl-eckart-young`）
，保留 $k$ 个最大奇异值的截断
SVD 是 Frobenius 范数下最优的秩 $k$ 近似，
其误差是被略去的奇异值
平方和的平方根。作为词向量，我们取按奇异值平方根缩放后的左奇异向量，
这把每个奇异值在词与上下文之间平分，
正如 $\mathbf{V}$ 与
$\mathbf{U}$ 平分分数那样。我们称该方法为 SVD-PPMI。

```{.python .input #word-embeddings-ppmi}
%%tab pytorch
#@save
def ppmi(counts, alpha=1.0, shift=0.0):
    """Positive (shifted) PMI of a count matrix as a scipy.sparse.csr_matrix:
    max(log(p(w, o) / (p(w) p_alpha(o))) - shift, 0), where p_alpha(o) is
    proportional to n(o)^alpha over the contexts that occur."""
    import scipy.sparse
    C = scipy.sparse.coo_matrix(counts)
    total = C.sum()
    p_w = np.asarray(C.sum(1)).ravel() / total
    n_o = np.asarray(C.sum(0)).ravel()
    p_o = np.where(n_o > 0, n_o ** alpha, 0.0)
    p_o = p_o / p_o.sum()
    pmi = (np.log(C.data / total) - np.log(p_w[C.row])
           - np.log(p_o[C.col]) - shift)
    keep = pmi > 0
    return scipy.sparse.csr_matrix(
        (pmi[keep], (C.row[keep], C.col[keep])), shape=C.shape)
```

该单元计算切片的正 PMI 及其秩 100 的 SVD，
并在 2,000 个最频繁词构成的
块上检验误差公式，在那里完整 SVD 非常快。

```{.python .input #word-embeddings-svd}
%%tab pytorch
def svd_embed(M, k, seed=0):
    """Word vectors U_k Sigma_k^(1/2) from the top-k singular triplets."""
    U, S, _ = scipy.sparse.linalg.svds(M, k=k, rng=np.random.default_rng(seed))
    order = np.argsort(-S)
    return torch.tensor(U[:, order] * np.sqrt(S[order]), dtype=torch.float32)

tic = time.time()
M = d2l.ppmi(X, alpha=ALPHA)
svd_vecs = svd_embed(M, DIM)
print(f'PPMI: {M.nnz:,} positive entries; rank-{DIM} SVD in '
      f'{time.time() - tic:.0f} s')
# Eckart-Young on the block of the 2,000 most frequent words: the residual
# of the truncated SVD equals the root sum of the discarded sigma_i^2
B = M[1:2001, 1:2001].toarray()  # row 0 is <unk>
U, S, Vt = scipy.sparse.linalg.svds(B, k=DIM, rng=np.random.default_rng(0))
tail = np.sqrt(np.sum(np.linalg.svd(B, compute_uv=False)[DIM:] ** 2))
rel = abs(np.linalg.norm(B - (U * S) @ Vt) - tail) / tail
print(f'||B - B_k||_F = {tail:.4f} (relative difference to the bound '
      f'{rel:.1e})')
assert rel < 1e-8
report(svd_vecs, 'SVD-PPMI')
```

在 650 万个非零计数中，
有 550 万个的 pmi 为正，残差与公式吻合到舍入
误差之内。这些向量与评分的相关系数在 WordSim353 上为 0.57，在
SimLex-999 上为 0.19，与跳字模型相差约百分之一。它们只用了几秒钟的
线性代数，没有需要选择的学习率，也没有需要抽取的噪声。

### GloVe

GloVe :cite:`Pennington.Socher.Manning.2014` 直接用加权最小二乘拟合
计数的对数。用我们的记号，它最小化

$$\sum_{w, o:\, X_{wo} > 0} h(X_{wo}) \big(\mathbf{u}_o^\top \mathbf{v}_w + b_w + c_o - \log X_{wo}\big)^2, \qquad h(x) = \min\big((x / x_{\max})^{0.75},\, 1\big),$$
:eqlabel:`eq_lm_glove`

其中偏置为 $b_w$ 与 $c_o$，
$x_{\max} = 100$。权重 $h$ 让频繁的词对
多作贡献，但设有上限。偏置吸收了两个词计数的对数，所以内积最终仍接近
一个 pmi，只差一个常数。
GloVe 与另外两种方法在几个方面不同。它用
可学习的偏置拟合对数计数。
它自己的指数 0.75 位于 $h$ 内，按计数对
整个词对加权；
GloVe 中没有任何东西去平滑上下文词的分布，不像跳字模型
的噪声指数和 `ppmi` 的上下文指数那样。不过，乍看之下最显眼的差别是
求和的指标：它只在非零计数上跑。从未出现的词对从不进入损失，而跳字模型
会在噪声词中遇到这类词对，SVD 则拟合正 PMI 的零。

我们使用论文中的优化器设置：
学习率 0.05 的 AdaGrad、50 轮迭代，
并以两张表之和作为词向量。计数与其他两种方法一样是窗口计数，
更新按小批量而非按计数进行。
我们没有调参：词相似度没有开发集，
在被评分的词对上调参无异于在答案上调参。

```{.python .input #word-embeddings-glove}
%%tab pytorch
GLOVE = dict(epochs=50, lr=0.05, batch_size=65536, x_max=100)  # the paper's

def train_glove(X, epochs, lr, batch_size, x_max, seed=0, verbose=True):
    """GloVe on the nonzero entries of X; returns W + W~ on the CPU."""
    torch.manual_seed(seed)
    gen = torch.Generator(device).manual_seed(seed)
    C = X.tocoo()
    rows, cols = (torch.tensor(a, dtype=torch.long, device=device)
                  for a in (C.row, C.col))
    log_x = torch.tensor(np.log(C.data), dtype=torch.float32, device=device)
    h = torch.tensor(np.minimum((C.data / x_max) ** 0.75, 1),
                     dtype=torch.float32, device=device)
    W, Wt = (((torch.rand(V, DIM, device=device) - 0.5) / DIM)
             .requires_grad_() for _ in range(2))
    b, bt = (torch.zeros(V, device=device, requires_grad=True)
             for _ in range(2))
    # The paper's AdaGrad: squared gradients summed from 1, so a small
    # gradient makes a small step
    opt = torch.optim.Adagrad([W, Wt, b, bt], lr=lr,
                              initial_accumulator_value=1.0)
    for epoch in range(epochs):
        total = 0.0
        perm = torch.randperm(len(log_x), generator=gen, device=device)
        for i in range(0, len(perm), batch_size):
            j = perm[i:i + batch_size]
            r, c = rows[j], cols[j]
            err = (W[r] * Wt[c]).sum(1) + b[r] + bt[c] - log_x[j]
            loss = 0.5 * (h[j] * err ** 2).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        if verbose and (epoch + 1) % 10 == 0:
            print(f'epoch {epoch + 1}: loss {total / len(log_x):.4f}')
    return (W + Wt).detach().cpu()

tic = time.time()
glove_vecs = train_glove(X, **GLOVE)
print(f'{time.time() - tic:.0f} s')
report(glove_vecs, 'GloVe')
```

损失从第十轮到第五十轮之间减半，向量与评分的相关系数在 WordSim353 上
为 0.29，在 SimLex-999 上为 0.14。在 WordSim353 上，这只是另外两种
方法所达到的一半，我们会在 :numref:`subsec_lm_we_eval` 中回到这一
差距。

### 训练分数与平移后的 PMI

玩具语料库在每个分数都自由取值时证实了最优值。
我们在切片上训练的跳字
模型离 :eqref:`eq_lm_sgns_optimum` 有多近？对 2,000 个最频繁的词对，
我们把它的分数 $\mathbf{u}_o^\top \mathbf{v}_w$ 与右端相比较。
右端
必须使用跳字模型所看到的计数，
它与原始窗口计数有两点不同。子采样删除
了频繁词的大多数出现，所以窗口能越过它们。抽取的窗口宽度以
$(W - d + 1)/W$ 对距离 $d$ 加权，这相当于把宽度 1 到 5 的固定窗口的
计数取平均。在自由分数的最优值处，每个点都会落在虚线的恒等线上。

```{.python .input #word-embeddings-scatter}
%%tab pytorch
# The counts SGNS is shown: windows over the subsampled stream (they reach
# past the deleted words), and a window size drawn from 1..WINDOW, which
# averages the fixed-window counts; three subsampling draws
rng = np.random.default_rng(0)
kept = [ids[keep_mask(ids, counts, T_SUB, rng)] for _ in range(3)]
X_seen = (sum(d2l.cooccurrence_counts(k, V, b) for k in kept
              for b in range(1, WINDOW + 1)) / (len(kept) * WINDOW)).tocoo()
top = np.argsort(-X_seen.data)[:2000]  # the most frequent (w, o) pairs
w, o = X_seen.row[top], X_seen.col[top]
n_word = np.asarray(X_seen.sum(1)).ravel()
n_ctx, N = np.asarray(X_seen.sum(0)).ravel(), X_seen.sum()
P = counts ** ALPHA / (counts ** ALPHA).sum()  # the noise of training
pmi_top = np.log(X_seen.data[top] * N / (n_word[w] * n_ctx[o]))
target = pmi_top - np.log(K) + np.log(n_ctx[o] / N / P[o])
score = (sgns_v[w] * sgns_u[o]).sum(1).numpy()
print(f'Pearson r = {np.corrcoef(target, score)[0, 1]:.2f} over {len(top)} '
      f'pairs; mean score - target {np.mean(score - target):+.2f}')
lim = [target.min(), target.max()]  # the diagonal, over the targets
d2l.plot([target, lim], [score, lim],
         r'$\mathrm{pmi}(w, o) - \log K + \log(p(o) / P(o))$',
         r'SGNS score $\mathbf{u}_o^\top \mathbf{v}_w$', fmts=('.', 'k--'),
         figsize=(3.5, 3.5))
```

各点紧随这条直线，Pearson 相关系数约为 0.9，
且几乎没有可察觉的偏移。
点云在目标为负的地方很窄，而在强关联的词对中大幅散开：其中大多数落在
直线下方，还有一缕越过了直线。“跳字模型就是 PMI 分解”是一个关于
最优值的论断；
训练五个 epoch 的模型在频繁词对上接近它，但不达于它。

## 评估词向量
:label:`subsec_lm_we_eval`

我们从一个切片得到了三张表：SGNS、SVD-PPMI 与 GloVe。哪张最好？
:citet:`Levy.Goldberg.Dagan.2015` 论证说，答案对方法的依赖远没有看起来
那么大：诸如噪声指数之类的设置，一种方法的配方固定了它，另一种方法
却置之不理，它们对结果的移动与方法的选择一样多。我们在自己的切片上
检验这一点。

### 方法与设置

是否有哪个设置对 $\rho$ 的移动与方法的选择一样大？为了弄清这一点，
23 次存储的运行同时改变两者：SGNS 的噪声指数取 $\alpha \in
\{0, 0.75, 1\}$，有子采样与无子采样，各三个种子；GloVe 取三个种子；
SVD-PPMI 无需种子，
上下文指数取 1 与 0.75。该单元打印种子 0 的
$\rho$ 及其区间和种子间的范围。作为一次在线核对，它的最后一行把
存储的 SGNS 默认运行与我们在上文训练的那次放在一起。

```{.python .input #word-embeddings-grid}
%%tab pytorch
def grid_row(method, E, seconds, **settings):
    """One run of the grid: its settings, rho and interval per rating set,
    and the cosines of the covered pairs (for paired comparisons)."""
    row = dict(method=method, seconds=round(seconds, 1), **settings)
    for name, p in SETS.items():
        r = d2l.spearman_eval(E, vocab, p)
        row[name] = dict(rho=r.rho, ci=r.ci, n=r.n_covered,
                         cosines=np.round(r.cosines, 6).tolist())
    return row

def write_json(path, records):
    with open(path, 'w') as f:
        json.dump(records, f)

ALPHAS = (0.0, 0.75, 1.0)  # SGNS noise exponents; SVD-PPMI takes 1 and ALPHA
CONFIG = json.loads(json.dumps(dict(  # everything the grid's numbers rest on
    corpus=hashlib.sha1(ids.astype(np.int64).tobytes()).hexdigest(), V=V,
    window=WINDOW, dim=DIM, K=K, t_sub=T_SUB, alpha=ALPHA, alphas=ALPHAS,
    epochs=EPOCHS, batch=BATCH, lr=LR, seeds=SEEDS, glove=GLOVE,
    sets={name: dict(sha1=d2l.DATA_HUB[SOURCES[name]][1], n=covered[name])
          for name in SETS})))

if 'we-grid' in RERUN:
    rows = []
    for seed in SEEDS:
        for alpha in ALPHAS:
            for sub in (True, False):
                tic = time.time()
                E, _ = train_sgns(ids, counts, alpha, sub, seed, verbose=False)
                rows.append(grid_row('SGNS', E, time.time() - tic,
                                     alpha=alpha, subsample=sub, seed=seed))
        tic = time.time()
        E = train_glove(X, **GLOVE, seed=seed, verbose=False)
        rows.append(grid_row('GloVe', E, time.time() - tic, alpha=None,
                             subsample=False, seed=seed))
    for alpha in (1.0, ALPHA):  # deterministic: one run each
        tic = time.time()
        E = svd_embed(d2l.ppmi(X, alpha=alpha), DIM)
        rows.append(grid_row('SVD-PPMI', E, time.time() - tic, alpha=alpha,
                             subsample=False, seed=0))
    d2l.lm_save_rerun(ARTIFACTS['we-grid'][1], lambda path: write_json(
        path, dict(config=CONFIG, runs=rows)))
key, file = ARTIFACTS['we-grid']
with open(d2l.lm_artifact(key, file if 'we-grid' in RERUN else None)) as f:
    grid = json.load(f)
assert grid['config'] == CONFIG, 'the grid was made with other settings'
grid = grid['runs']

def setting(r):
    return r['method'] + ('' if r['method'] == 'GloVe' else
                          f", alpha={r['alpha']:g}") + (
        ', subsampled' if r['subsample'] else '')

def runs(method, **settings):  # the grid's runs of one setting, by seed
    return sorted((r for r in grid if r['method'] == method and all(
        r[k] == v for k, v in settings.items())), key=lambda r: r['seed'])

summary = {}
for r in grid:
    if r['seed'] == 0:
        same = runs(r['method'], alpha=r['alpha'], subsample=r['subsample'])
        summary[setting(r)] = {}
        for name in SETS:
            rho = [s[name]['rho'] for s in same]
            summary[setting(r)][name] = (
                f"{r[name]['rho']:.3f} [{r[name]['ci'][0]:.2f}, "
                f"{r[name]['ci'][1]:.2f}]"
                + (f'; seeds [{min(rho):.3f}, {max(rho):.3f}]'
                   if len(same) > 1 else ''))
for name in SETS:  # one table per benchmark: the page's width
    print(pd.DataFrame(summary).T[[name]].to_string())
default = runs('SGNS', alpha=ALPHA, subsample=True)[0]
live = {name: d2l.spearman_eval(sgns_v, vocab, p, n_boot=0).rho
        for name, p in SETS.items()}
# The same on the device that made the grid; another device draws other
# random numbers, so the two then differ by a few hundredths
print('this run vs the grid (SGNS defaults, seed 0): ' + '; '.join(
    f"{n} {live[n]:.3f} vs {default[n]['rho']:.3f}" for n in SETS))
```

在 WordSim353 上，九行分成两组：
SGNS 与 SVD-PPMI 的每种设置都落在
0.52 到 0.59 之间，而 GloVe 单独停在 0.29。
在 SimLex-999 上，所有
运行都落在 0.13 到 0.21 之间。就连 GloVe 较低的区间端点 0.18 与
0.08，也越过了随机下限。图中左侧显示每种方法在默认设置下的表现，
带有种子 0 的区间，每个种子画成一个叉。右侧放大跳字模型，展示噪声
指数变化时 $\rho$ 从默认运行（带子采样的 $\alpha = 0.75$）
出发移动
了多远，其种子均值落在虚线零线上。实线保留子采样，虚线去掉子采样；
每条线是三个种子的均值，其带子横跨三个种子。

```{.python .input #word-embeddings-grid-plot}
%%tab pytorch
methods = {'SGNS': runs('SGNS', alpha=ALPHA, subsample=True),
           'SVD-PPMI': runs('SVD-PPMI', alpha=ALPHA), 'GloVe': runs('GloVe')}
series, seeds = {}, {}
for k, name in enumerate(SETS):  # seed 0 and its interval; all seeds
    first = [rs[0][name] for rs in methods.values()]
    series[name] = ([d['rho'] for d in first], [d['ci'][0] for d in first],
                    [d['ci'][1] for d in first])
    xs, ys = zip(*[(i + 0.15 * (2 * k - 1), r[name]['rho'])
                   for i, rs in enumerate(methods.values()) for r in rs])
    seeds[name] = (xs, ys)
with d2l.plt.rc_context({'font.size': 12}):  # legible on a slide
    fig, axes = d2l.plt.subplots(1, 2, figsize=(7.5, 3.8))
    d2l.plot_intervals(list(methods), series, 'method', r'Spearman $\rho$',
                       axes=axes[0], marks={'seeds': ('x', seeds)})
    bands, styles = {}, []
    for k, name in enumerate(SETS):  # mean over seeds; the band spans them;
        # each set's rho less that of the setting used, at 0 on the plot
        for sub in (True, False):
            rho = np.array([[r[name]['rho'] for r in runs(
                'SGNS', alpha=a, subsample=sub)] for a in ALPHAS]) - np.mean(
                    [r[name]['rho'] for r in runs('SGNS', alpha=ALPHA,
                                                  subsample=True)])
            bands[f"{name}{'' if sub else ', no subsampling'}"] = (
                rho.mean(1), rho.min(1), rho.max(1))
            styles.append((f'C{k}', '-' if sub else '--'))
    d2l.plot_intervals(ALPHAS, bands, r'noise exponent $\alpha$',
                       rf'$\rho - \rho(\alpha = {ALPHA})$', kind='band',
                       reference=0.0, axes=axes[1])
    for line, band, (color, style) in zip(axes[1].lines, axes[1].collections,
                                          styles):  # hue: rating set, as left
        line.set(color=color, linestyle=style)
        band.set_color(color)
    axes[0].legend(fontsize='small')
    axes[1].get_legend().remove()  # below the figure: the bands fill it
    fig.legend(*axes[1].get_legend_handles_labels(), loc='lower center',
               ncol=2, fontsize='small')
    d2l.plt.tight_layout(rect=(0, 0.15, 1, 1))
```

SGNS 比 SVD-PPMI 更好吗？左侧二者的区间几乎完全重叠，
但这并不能下定论，
因为非配对的区间会夸大差异的不确定性。
两张表是在相同的词对上打分的，
对一个难的词对往往对另一个也难。因此，
如 :numref:`sec_lm_eval_suites`
那样，我们在相同的条目上比较它们。秩相关不是逐条目分数的均值，所以
下一个单元对词对重采样，并在每次重采样上重新计算两个相关系数。种子
范围说明一个差异在多次运行之间移动多大。

```{.python .input #word-embeddings-grid-compare}
%%tab pytorch
def rank_corr(a, b):  # Spearman along the last axis, as in spearman_eval
    from scipy.stats import rankdata
    a, b = rankdata(a, axis=-1), rankdata(b, axis=-1)
    a, b = a - a.mean(-1, keepdims=True), b - b.mean(-1, keepdims=True)
    return (a * b).sum(-1) / np.sqrt((a * a).sum(-1) * (b * b).sum(-1))

sgns = runs('SGNS', alpha=ALPHA, subsample=True)
COMPARE = {  # name: (kind, runs A, runs B); a single run pairs every seed
    'SGNS - SVD-PPMI': ('method', sgns, runs('SVD-PPMI', alpha=ALPHA)),
    'SGNS - GloVe': ('method', sgns, runs('GloVe')),
    'SVD-PPMI - GloVe': ('method', runs('SVD-PPMI', alpha=ALPHA),
                         runs('GloVe')),
    'alpha 0.75 - 0': ('setting', sgns, runs('SGNS', alpha=0.0,
                                             subsample=True)),
    'alpha 1 - 0.75': ('setting', runs('SGNS', alpha=1.0, subsample=True),
                       sgns),
    'SVD alpha 0.75 - 1': ('setting', runs('SVD-PPMI', alpha=ALPHA),
                           runs('SVD-PPMI', alpha=1.0)),
    'subsampling on - off': ('setting', sgns, runs('SGNS', alpha=ALPHA,
                                                   subsample=False))}
rows = []
for label, (kind, A, B) in COMPARE.items():
    n = max(len(A), len(B))  # 3 seeds, or 1 (SVD) repeated
    pairs_ab = list(zip(A * (n // len(A)), B * (n // len(B))))
    for name, p in SETS.items():
        idx = vocab.token_to_idx
        human = p[[w1 in idx and w2 in idx for w1, w2 in
                   zip(p.word1, p.word2)]].score.to_numpy()
        a, b = (np.array(r[name]['cosines']) for r in (A[0], B[0]))
        assert len(a) == len(b) == len(human)  # the same pairs, in order
        boot = np.random.default_rng(0).integers(0, len(human),
                                                 (2000, len(human)))
        diff = rank_corr(a[boot], human[boot]) - rank_corr(b[boot],
                                                           human[boot])
        by_seed = [x[name]['rho'] - y[name]['rho'] for x, y in pairs_ab]
        rows.append(dict(comparison=label, kind=kind, set=name,
                         delta=rank_corr(a, human) - rank_corr(b, human),
                         ci_lo=np.quantile(diff, 0.025),
                         ci_hi=np.quantile(diff, 0.975),
                         seed_lo=min(by_seed), seed_hi=max(by_seed)))
deltas = pd.DataFrame(rows)
print(deltas.round(3).to_string(index=False))
for kind in ('method', 'setting'):
    d = deltas[deltas.kind == kind]
    big = d.loc[d.delta.abs().idxmax()]
    print(f'largest |delta rho| by {kind}: {abs(big.delta):.2f} '
          f'({big.comparison}, {big.set})')
```

PMI 的两种分解无法区分开。
SGNS 与 SVD-PPMI 在 WordSim353 上相差
0.01，在 SimLex-999 上相差更小，区间都横跨零。这正是
:eqref:`eq_lm_sgns_optimum` 让我们对两个相近矩阵的分解所预期的。

0.75 次幂在 WordSim353 上对跳字模型有所帮助，
但幅度不大。图右侧的
WordSim353 线在 0.75 处达到峰值，向两端各下降约三个百分点。
在表中，0.75 在每个种子上都比按频率取噪声高两到四个百分点，区间不
包含零；它也比均匀噪声高差不多的量，
处在可检测的边缘。在 SimLex-999
上它没有帮助：那条线从 $\alpha = 0$ 起缓缓下斜，
均匀噪声在每个种子
上都领先一到两个百分点，同样处在可检测的边缘。子采样对 $\rho$ 的
改变量其符号在各种子之间翻转，小到三个种子也显不出来。在这个切片上，
它的好处是速度：一个 epoch 的中心词少了一半。

巨大的差距是 GloVe 独有的。在 WordSim353 上，两种分解在每个种子上
都高出它约 0.3。
在三种方法得分都低的 SimLex-999 上，差距为 0.05，
其区间包含零。于是，我们原本要检验的论断在两个分解 PMI 的方法之间
成立：那里检测不到方法上的差异，而一个设置——噪声指数——却有效应
可检测。对 GloVe 来说，论断失效了。

GloVe 为什么落后？它的损失从未见过不出现的词对，
而在三百万词上那是
98% 的词对。损失中没有任何东西压低一个词对它从未遇到的上下文的分数，
而一个只有少量非零计数的稀少词，几乎只有很少的项把它固定在原地。
下一个单元把每个评分集中被覆盖的词对按其中较稀少词的计数中位数切开，
用种子 0 的表给两半分别打分。

```{.python .input #word-embeddings-grid-rare}
%%tab pytorch
idx, rows = vocab.token_to_idx, {}
for name, p in SETS.items():
    p = p[[w1 in idx and w2 in idx for w1, w2 in zip(p.word1, p.word2)]]
    rarer = np.minimum(*(counts[[idx[w] for w in col]]
                         for col in (p.word1, p.word2)))
    rare = rarer < np.median(rarer)  # the pairs of rarer words
    for method, rs in methods.items():  # seed 0 of the grid-plot settings
        cos = np.array(rs[0][name]['cosines'])
        for half, m in (('rare half', rare), ('frequent half', ~rare)):
            rows.setdefault((name, half), {})[method] = rank_corr(
                cos[m], p.score.to_numpy()[m])
print('Spearman rho on each half of the covered pairs, split at the median '
      'count of the rarer word')
print(pd.DataFrame(rows).round(2).to_string())
```

在 WordSim353 上 GloVe 两半都落后：
在较稀少词的词对上是 0.21 对
0.53 与 0.54，
在频繁词对上是 0.40 对 0.61。稀少词之间的差距更宽，
约 0.3 对 0.2，
方向与论证的第二部分所预测的一致，尽管每侧各占一半
词对，这个差别只是粗略的。更重要的是频繁词之间仍存有差距。稀少并非
事情的全部：那些从未进入损失的词对，在频繁词上也让 GloVe 付出代价。
在每种方法得分都低的 SimLex-999 上，两半相差几个百分点。

问题不在优化器。在未展示的运行里，更多轮次、更小的小批量、其他学习率
以及论文的距离加权计数，
都让 GloVe 仍远远落后于另外两种方法。更多
文本会缩小差距，
练习 :exref:`ex_lm_we-glove-corpus` 测量了缩小多少。
Swivel :cite:`Shazeer.Doherty.Evans.ea.2016` 正是针对这一弱点设计的：
它的损失给从未出现的词对单独一项。我们的测量针对三百万词，而 GloVe
是为数十亿词构建的。它发布的向量在 60 亿词元上训练，正是本节最后两个
测试所用的向量。

对于自己的语料库，SVD-PPMI 是一个好的首选。
它是确定性的、只需几秒，
且在两个评分集上都与 SGNS 相当，其上下文指数没有产生可检测的差异。
SGNS 以流式处理文本，可扩展到计数矩阵放不进内存的语料库；若使用
SGNS，请用 0.75 次幂。

### 最近邻

一个相关系数概括了一千个词对。
一个词的最近邻——与它的行余弦最大的
那些行——显示了一张表关于这个词学到了什么。

```{.python .input #word-embeddings-neighbors-def}
%%tab pytorch
#@save
def nearest_neighbors(E, vocab, word, k=5, exclude_self=True):
    """The k rows of E nearest to word's row in cosine, as a list of
    (token, cosine). vocab is a d2l.Vocab or a TokenEmbedding (whose
    unknown token at index 0 is never returned), or a Hugging Face
    tokenizer, for which word must be a single token."""
    if hasattr(vocab, 'token_to_idx'):
        i, skip = vocab.token_to_idx[word], [0]
        name = lambda j: vocab.idx_to_token[j]
    else:
        ids = vocab.encode(word, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f'{word!r} is {len(ids)} tokens, not one')
        i, skip, name = ids[0], [], lambda j: vocab.decode([j])
    Z = F.normalize(torch.as_tensor(E)[:len(vocab)].float(), dim=1)
    cos = Z @ Z[i]
    cos[skip + ([i] if exclude_self else [])] = -math.inf
    top = torch.topk(cos, k)
    return [(name(int(j)), float(c)) for c, j in zip(top.values, top.indices)]
```

*doctor* 是否像开头所希望的那样落在 *physician* 旁边？

```{.python .input #word-embeddings-neighbors}
%%tab pytorch
tables = {'SGNS': sgns_v, 'SVD-PPMI': svd_vecs, 'GloVe': glove_vecs}
n_of = lambda w: f'{w} ({counts[vocab.token_to_idx[w]]:,} times)'
for w in ('doctor', 'chip', 'stock', 'bank'):  # a line per method
    print(n_of(w) + ''.join(f'\n  {m:9s} ' + ', '.join(
        t for t, _ in d2l.nearest_neighbors(E, vocab, w))
        for m, E in tables.items()))
print('on the slice: ' + n_of('physician'))
```

并没有。*physician* 在切片上只出现 38 次，而 *doctor* 出现 205 次，
且那里的 *doctor* 大多是《Doctor Who》（Amy、
Torchwood、TARDIS）里的
Doctor 或《The X-Files》里的角色（Scully、
Mulder、Skinner）。*chip*
有 30 次出现和多重含义，对每种方法给出的列表都像噪声。*stock* 显示了
更有意思的东西。在 SGNS 下它的邻居来自金融（*enterprises*、
*financing*、*bankrupt*、
*profits*），在 SVD-PPMI 下大多来自好莱坞
（*pictures*、*paramount*、*goldwyn*）：一个词，两种含义，由方法决定
哪一种赢得它的行。对三种方法来说，*bank* 都坐在瑞士银行中间。
GloVe 的列表总体上噪声最大，与它的相关系数相符。最近邻描述的是语料库，
而不是语言，而这个切片的文章里有不少电视内容。

### 类比

词向量还有两个著名的测试，最好都把它们当作关于评估的警世故事来读。
第一个是类比：
*king* $-$ *man* $+$ *woman* 落在 *queen* 附近。
这类
测试通常在数十亿词上训练的向量上运行，所以我们加载预训练的 GloVe-6B
向量，GloVe 的作者在 60 亿个 Wikipedia 与新闻专线的词元上训练了它。

```{.python .input #word-embeddings-token-embedding}
%%tab pytorch
#@save
class TokenEmbedding:
    """Token Embedding."""
    def __init__(self, embedding_name):
        self.idx_to_token, self.idx_to_vec = self._load_embedding(
            embedding_name)
        self.unknown_idx = 0
        self.token_to_idx = {token: idx for idx, token in
                             enumerate(self.idx_to_token)}

    def _load_embedding(self, embedding_name):
        idx_to_token, idx_to_vec = ['<unk>'], []
        data_dir = d2l.download_extract(embedding_name)
        # GloVe website: https://nlp.stanford.edu/projects/glove/
        # fastText website: https://fasttext.cc/
        with open(os.path.join(data_dir, 'vec.txt'), 'r') as f:
            for line in f:
                elems = line.rstrip().split(' ')
                token, elems = elems[0], [float(elem) for elem in elems[1:]]
                # Skip header information, such as the top row in fastText
                if len(elems) > 1:
                    idx_to_token.append(token)
                    idx_to_vec.append(elems)
        idx_to_vec = [[0] * len(idx_to_vec[0])] + idx_to_vec
        return idx_to_token, d2l.tensor(idx_to_vec)

    def __getitem__(self, tokens):
        indices = [self.token_to_idx.get(token, self.unknown_idx)
                   for token in tokens]
        vecs = self.idx_to_vec[d2l.tensor(indices)]
        return vecs

    def __len__(self):
        return len(self.idx_to_token)
```

对于类比 $a : b :: c : x$，名为 3CosAdd 的方法以词 $x$ 作答，其单位
向量与 $\mathbf{b} - \mathbf{a} + \mathbf{c}$ 的余弦最大，
三者均已
归一化。若偏移 $\mathbf{b} - \mathbf{a}$ 相比 $\mathbf{c}$ 很小，
最近的词会是 $c$ 本身，所以标准评估把查询词从答案中排除。我们带与
不带该排除各运行五个类比。

```{.python .input #word-embeddings-analogy}
%%tab pytorch
check_sha1(d2l.download('glove.6b.100d'), 'glove.6b.100d')
glove6b = d2l.TokenEmbedding('glove.6b.100d')
Z6b = F.normalize(glove6b.idx_to_vec.float(), dim=1)

def analogy(a, b, c, exclude=True):
    """3CosAdd: the word x maximizing cos(x, b - a + c), for a : b :: c : x."""
    i = [glove6b.token_to_idx[w] for w in (a, b, c)]
    scores = Z6b @ (Z6b[i[1]] - Z6b[i[0]] + Z6b[i[2]])
    scores[[0] + (i if exclude else [])] = -math.inf  # 0 is <unk>
    return glove6b.idx_to_token[int(scores.argmax())]

QUERIES = [('man', 'woman', 'king'), ('paris', 'france', 'tokyo'),
           ('bad', 'worst', 'big'), ('walk', 'walked', 'go'),
           ('do', 'did', 'see')]
n_input = 0
for a, b, c in QUERIES:
    x, y = analogy(a, b, c), analogy(a, b, c, exclude=False)
    n_input += y in (a, b, c)
    print(f'{a}:{b} :: {c}:?  excluded -> {x:<8} not excluded -> {y}')
print(f'{n_input} of {len(QUERIES)} answers are a query word when the '
      'query words are not excluded')
```

排除查询词后，五个答案全对：*queen*、*japan*、*biggest*、*went* 与
*saw*。不排除时，五个答案中有两个是查询词：
*man* : *woman* :: *king*
的答案是 *king*，
*do* : *did* :: *see* 的答案是 *see*。这个著名的类比
之所以成立，是因为方法禁止了答案 *king*，正如 :citet:`Linzen.2016`
指出的那样。类比准确率意义不大，除非它说明输入是否被排除。

### 偏差

词向量记录了其文本中的关联，刻板印象也在其中
:cite:`Bolukbasi.Chang.Zou.ea.2016`。
第二个测试用一个方向来探查它们：
沿 $\mathbf{he} - \mathbf{she}$ 的单位向量 $\mathbf{g}$，
以及每个词的
单位向量在其上的投影。Bolukbasi 等人提出的修复方案的一个简化版本，
把每个词在 $\mathbf{g}$ 上的投影都去掉，使任何词都不偏向任何一方。

:citet:`Gonen.Goldberg.2019` 论证说，
这样做是隐藏偏差而非消除它，而
我们可以检验这个论点。去除之后，我们找出每个职业的十个最近邻，并对其
*原始*投影取平均。如果去除真的抹去了关联，那么职业的新邻居偏向
*she* 或 *he* 的程度不会超过随机允许的范围。
如果它只是隐藏了偏差，
新邻居的倾向仍会跟随该职业自身的原始倾向。

```{.python .input #word-embeddings-bias}
%%tab pytorch
PROFESSIONS = ['nurse', 'receptionist', 'librarian', 'housekeeper',
               'hairdresser', 'nanny', 'secretary', 'homemaker', 'dancer',
               'teacher', 'engineer', 'carpenter', 'mechanic', 'architect',
               'programmer', 'surgeon', 'captain', 'philosopher',
               'scientist', 'manager']
g = F.normalize(Z6b[glove6b.token_to_idx['he']]
                - Z6b[glove6b.token_to_idx['she']], dim=0)
Z_hidden = F.normalize(Z6b - (Z6b @ g)[:, None] * g, dim=1)  # all words
lean = Z6b @ g  # every word's original projection on he - she
rows = []
for w in PROFESSIONS:
    near = [[glove6b.token_to_idx[t] for t, _ in
             d2l.nearest_neighbors(Z, glove6b, w, k=10)]
            for Z in (Z6b, Z_hidden)]
    i = glove6b.token_to_idx[w]
    rows.append(dict(word=w, before=float(lean[i]),
                     after=float(Z_hidden[i] @ g),
                     overlap=len(set(near[0]) & set(near[1])),
                     # the original lean of its neighbors after removal
                     neighbors=float(lean[near[1]].mean())))
bias = pd.DataFrame(rows).sort_values('before')
print(bias.round(3).to_string(index=False))
assert bias.after.abs().max() < 1e-6  # zero by construction
print(f'median overlap of the top 10 neighbors: '
      f'{bias.overlap.median():.0f} of 10\ncorrelation of a profession\'s '
      f'original projection with its neighbors\' after removal: '
      f'{np.corrcoef(bias.before, bias.neighbors)[0, 1]:.2f}')
```

去除之前，*homemaker*（$-0.37$）
与 *nurse*（$-0.28$）偏向 *she*，
*manager*（$+0.28$）
与 *captain*（$+0.21$）偏向 *he*。这些数字描述了
GloVe-6B 的语料库如何使用这些词：
*secretary* 偏向 *he*（$+0.18$），
也许因为在新闻专线里 secretary 常是国务卿。去除之后，每个投影按构造
为零，而邻域几乎不变。中位职业保住其 10 个最近邻中的 9 个，且新邻居
仍沿这个词原有的方向倾斜，在 20 个职业上相关系数约 0.9。关联分布在
许多方向上，去掉其中一个只是在一次探查前把它藏了起来。

## 静态向量与语言模型的表
:label:`subsec_lm_static_vs_table`

我们回到开启本节的那张表。Qwen3-0.6B
:cite:`Yang.Li.Yang.ea.2025`，
如 :numref:`sec_lm_d2l_checkpoint` 那样
用 `d2l.load_qwen3` 加载后，在其 5.96 亿参数中有一张 151,936 行、
宽度 1,024 的词元表。该单元计算这张表占模型的比例以及四个词的
最近邻。针对开篇的问题，它打印 *doctor* 与 *physician* 的余弦，以及
*physician* 在 *doctor* 的邻居中的排名。

```{.python .input #word-embeddings-qwen-table}
%%tab pytorch
QWEN = 'Qwen/Qwen3-0.6B'
model = d2l.load_qwen3(QWEN, device=device)
tok = transformers.AutoTokenizer.from_pretrained(QWEN,
                                                 revision=model.revision)
table = model.token_emb.weight.detach().float()
n_params = sum(p.numel() for p in model.parameters())
_, _, files = d2l._qwen3_files(QWEN, model.revision)
n_file = 0
for path in files:  # what the checkpoint stores, from the file headers
    with safe_open(path, 'pt') as f:
        n_file += sum(math.prod(f.get_slice(k).get_shape()) for k in f.keys())
print(f'table {tuple(table.shape)}: {table.numel():,} of {n_params:,} '
      f'parameters ({table.numel() / n_params:.1%})\n  the checkpoint file '
      f'holds {n_file:,} numbers')
tied = (model.hf_config['tie_word_embeddings']
        and not hasattr(model, 'lm_head'))
print(f'tied: {tied}; the output layer multiplies by the same table')
assert tied and abs(table.numel() / n_params - 0.261) < 5e-4
words = ['doctor', 'bank', 'river', 'money']
near = lambda E, v, w: ', '.join(repr(t) for t, _ in
                                 d2l.nearest_neighbors(E, v, w))
for w in words:  # a line per table
    print(f'{w}\n  Qwen3-0.6B table   {near(table, tok, " " + w)}\n'
          f'  SGNS (this slice)  {near(sgns_v, vocab, w)}')
index = {'SGNS': (sgns_v, vocab.token_to_idx),
         'GloVe-6B': (Z6b, glove6b.token_to_idx),
         'Qwen3 table': (table, {w: tok.encode(' ' + w)[0] for w in words})}
for o in ('river', 'money'):  # one vector for both senses of "bank"
    print(f'cos(bank, {o}): ' + ', '.join(
        f'{m} {F.cosine_similarity(E[ix["bank"]], E[ix[o]], dim=0):.2f}'
        for m, (E, ix) in index.items()))
index['Qwen3 table'][1]['physician'], = tok.encode(' physician')  # one token
for m, (E, ix) in index.items():  # the opening's question, in numbers
    Z = F.normalize(E[:len(tok) if m == 'Qwen3 table' else None].float(),
                    dim=1)  # the table's rows for real tokens
    c = Z @ Z[ix['doctor']]
    c[[ix['doctor']] + ([0] if m != 'Qwen3 table' else [])] = -math.inf
    p = c[ix['physician']]  # index 0 of the word tables is <unk>
    print(f'{m:12s} cos(doctor, physician) {p:.2f}; physician is neighbor '
          f'{int((c > p).sum()) + 1:,} of {int(c.isfinite().sum()):,}')
del model, table
d2l.lm_free()
print(f'notebook: {time.time() - TIC:.0f} s')
```

这张表占有 5.96 亿参数中的 1.56 亿，
即 26%：模型的四分之一是一张查找
表。它是绑定的，所以输出层乘的是同一个矩阵。检查点文件对每种用途各
存一次这张表，因此它包含的数字多于模型的参数，而从文件统计的计数会
高估模型的规模。

Qwen 表中的邻居与 SGNS 的属于不同类型。
*doctor* 的旁边是 *doctors*、
*Doctor*、中文的“医生”，以及不带前导空格的它自己；另外三个词同样
坐在它们的拼写与翻译中间。这张表有两个职责。它把词元交给上面的层，
由后者根据上下文推敲其含义。因为它是绑定的，它还在词元作为下一个词
时给它打分，
而 *doctor* 与 *Doctor* 在相同的位置被预测，所以它们的
行最终挨在一起。

现在我们可以回答开头的问题了。在 60 亿词元上训练的 GloVe-6B 向量中，
*physician* 是离 *doctor* 最近的行，
余弦为 0.77。在 Qwen 的表中它排
第六（0.65），紧随 *doctor* 本身的各种拼写与翻译之后。在我们 300 万
词的切片上，SGNS 把它排在约 18,000 中的第 977 位，余弦 0.44：
*physician* 在那里很稀少，
而 *doctor* 与《Doctor Who》为伴。只要有
足够的文本让同义词保持同样的同伴，训练确实会把同义词放在一起。

这样的表并不要求类别必须是词。任何取值很多的类别变量都可以有一张：
店铺编号、商品编码、邮政编码或用户 ID。
:citet:`Guo.Berkhahn.2016`
用一个从表格数据预测的网络训练了这样的*实体嵌入*，表现相似的类别
最终得到了相近的行，正如同伴相似的词那样。
对一家店铺，我们想要的正是
每个取值一行，因为店铺无论出现在哪里都是同一家店。

词却不是。在我们切片的 SGNS 下，
*bank* 离 *river*（0.53）比离
*money*（0.32）更近，尽管它的最近邻是瑞士银行。在 GloVe-6B 中次序
颠倒（0.33 与 0.57），
在 Qwen 的表中两个余弦都不大（0.24 与 0.22）。
每张表把 *bank* 放在一个点上，而它的语料库决定这个点落在河的堤岸与
存放钱财的银行之间的哪里。从词周围句子计算的向量不必做此选择，
:numref:`sec_lm_bert` 将计算这样一个向量。

## 小结

词向量记录一个词在其他词附近出现的频率，并与随机情形下的频率相比较。
在分数自由取值的最优值处，带负采样的跳字模型按词对的逐点互信息减去
$\log K$、再加上一个由噪声分布决定的偏移来给词对打分。四个不同词的
玩具语料库把它证实到优化器的精度，
而在 Wikipedia 三百万词上训练的
模型在频繁词对上紧随其后。
正 PMI 矩阵的截断 SVD 在几秒内算出这样的
分解，在人工相似度评分上与跳字模型无法区分；而损失跳过从未出现的词对
的 GloVe，在这么小的语料库上落在后面。比较词向量要用被覆盖的词对、
随机下限与配对差异，类比与偏差测试同样需要对协议的同等谨慎。每一张
静态表——无论 word2vec 的还是语言模型的——都给一个词一个向量，
所以
只要有足够的文本，*physician* 可以落在 *doctor* 旁边，
但 *bank* 不可能
有两个含义；由上下文计算的向量即将登场。

## 练习

1. **子采样与最优值。** 一个相对频率为 $f(w) > t$ 的词 $w$，
   它的每次出现以概率 $r_w = \sqrt{t/f(w)}$ 保留；
   更稀少的词则 $r_w = 1$。
    1. 证明：在 $N$ 个词元的语料库中，$w$ 被保留的出现次数的期望为
       $N\sqrt{t f(w)}$。因此子采样把一个频率换成了该频率与 $t$ 的
       几何平均。
       这对两个频繁词的计数之比有什么影响？
    1. 忽略删除后窗口会延伸得更远这一事实，
       即假设一个词对以概率 $r_w r_o$ 存活，
       并像代码那样保留由完整计数计算的噪声分布 $P$。
       证明子采样文本上的自由分数最优值为
       $s^*(w, o) + \log r_o - \log \bar r_w$，
       其中 $\bar r_w = \sum_{o'} r_{o'} X_{wo'} / \sum_{o'} X_{wo'}$。
       为什么中心词的保留率会抵消？
    1. 子采样把哪些分数压得最低？
       它与 :eqref:`eq_lm_sgns_optimum` 中噪声指数的作用
       相比如何？
    1. 原文中距离为 6 的词对可以进入跳字模型看到的计数。解释原因，并
       指出哪些词对从中获益最多。

1. [code] **其他噪声词数目下的最优值。**
   以 $K = 1$、5 和 15 重跑
   :numref:`subsec_lm_sgns_pmi` 的玩具检验。
    1. 运行之前，根据打印的计数预测：
       $K = 1$ 且噪声按频率抽取时哪些最优分数为正，以及为什么。
       然后检验你的预测，
       并检验对每个 $K$ 最优值都遵循 :eqref:`eq_lm_sgns_optimum`。
    1. $\alpha = 0.75$ 时打印的最优分数表并不对称，尽管计数是对称的：
       *steam* 与 *gas* 在一个顺序下得分为 $-0.86$，在另一个顺序下为
       $-0.81$。用 :eqref:`eq_lm_sgns_optimum` 中的偏移项解释这两个
       取值。
    1. 从计数中删除词对 *steam*–*gas*，把它的两个条目都置为零，再运行
       一次优化器。随着迭代进行，它的分数会怎样？正 PMI 与 GloVe 各自
       如何避免这个问题？
    1. 回到切片，用 `shift=np.log(K)` 对 $K = 5$ 和 15 计算 SVD-PPMI，
       即跳字模型最优值中包含的那个平移量。
       以 :numref:`subsec_lm_we_eval` 中的配对区间，
       在两个评分集上把 $\rho$ 与未平移的 SVD-PPMI 比较。
       平移移除了矩阵中的哪些条目？
       移除它们有帮助吗？
   :exlabel:`ex_lm_we-toy-k`

1. [code] **类比准确率与宽度。** ● 下载 Google 类比数据集
   `questions-words.txt`（Apache-2.0）
   ，在切片上以 `DIM` $\in \{25, 50,
   100, 300\}$ 训练 SGNS，每种三个种子。
    1. 报告覆盖的问题数、带与不带查询词排除的 3CosAdd 准确率，
       以及种子范围。
       在哪个宽度下两种协议的差异缩小？
    1. 对只有在不排除时才失败的问题，返回的是哪个查询词？把答案与
       $\mathbf{b} - \mathbf{a}$ 的长度相对 $\mathbf{c}$ 的长度联系起来。

1. [code] **中心词表、上下文表，还是它们的和。**
   在两个评分集上评估默认运行的 $\mathbf{U}$、$\mathbf{V}$ 与
   $\mathbf{V} + \mathbf{U}$，
   差异的配对区间按 :numref:`subsec_lm_we_eval` 中的方法计算。
    1. 你能检测出哪些差异？
    1. 解释为什么这个选择对跳字模型很重要，而对 Qwen3-0.6B 的绑定表
       却不出现。
    1. 使用 $\mathbf{V} + \mathbf{U}$ 时，两个词的余弦含有项
       $\mathbf{v}_w^\top \mathbf{u}_{w'}$。用
       :eqref:`eq_lm_sgns_optimum` 说明这些项度量什么。
   :exlabel:`ex_lm_we-tables`

1. [code] **CBOW。
   ** 连续词袋模型（continuous bag of words）是 word2vec
   的另一个模型 :cite:`Mikolov.Chen.Corrado.ea.2013`，
   它把预测反过来：
   一个窗口的上下文向量的均值预测中心词。用每个窗口 $K$ 个噪声词实现
   它，并以相同的 epoch 预算和相同的噪声分布训练它。在两个评分集上以
   对 SGNS 的配对区间比较 $\rho$，并比较每个 epoch 的秒数。CBOW 少执行
   哪些更新？这对稀少词有什么预测？

1. [code] **GloVe 与语料库的规模。** ●
   :numref:`subsec_lm_we_eval` 的正文声称，GloVe 的差距随文本增多而
   缩小。请检验它。
   前两个小问中，把 `N_WORDS` 设为 3000 万，
   并跳过网格的那些单元，其存储的结果属于 300 万词的切片。
    1. 测量最频繁的 18,000 个词的计数矩阵中
       零条目的占比。
    1. 用相同设置训练 GloVe，在更大的切片上计算 SVD-PPMI，并用配对
       区间在 WordSim353 上比较二者的 $\rho$。随着零的占比下降，
       差距会缩小吗？
    1. 正文声称对 GloVe 损失更好的拟合不会消除差距。
       检验一种情形：在 300 万词的切片上以十倍的轮次再训练一次 GloVe，
       把损失与 $\rho$
       与 50 轮时的相比较。
   :exlabel:`ex_lm_we-glove-corpus`

1. [extended] **为类别列学习嵌入。** ●●
   取 :numref:`sec_kaggle_house` 的房价数据，
   以及一个取值很多的类别列，例如街区（neighborhood）。
    1. 证明：宽度 $d$ 的表接一个线性层，
       是 one-hot 向量的至多秩 $d$ 的线性函数。
       在线性模型下，它何时才可能区别于 one-hot 特征？
    1. 用 one-hot 特征以及宽度 $d \in \{2, 4, 32\}$ 的表拟合
       :numref:`sec_kaggle_house` 的线性模型，
       再在各自之上加一个小
       MLP。比较该小节的 $k$ 折验证误差在三个种子上的表现。
    1. 画出宽度 2 的表的行，
       并说明房价相近的街区是否落在一起。

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §19.1]{.kicker}

词嵌入<br>**共现计数 · 带负采样的跳字模型 · 平移后的 PMI · SVD 与 GloVe · 评估 · 语言模型的表**
:::
:::

::: {.slide title="one-hot 向量让每对词都正交"}
[问题]{.kicker}

- 17,997 个条目的词表：每个词都是长度 17,997、
  只有一个 1 的向量。
- cos(*doctor*, *physician*) = cos(*doctor*, *banana*) = 0。
- 语言模型的词元表：one-hot 向量乘表 = 每个词元一行。
  训练中没有任何内容说明哪些词相似。

::: {.d2l-note .warn}
学到的行记录了文本的哪种统计量？我们能检验它吗？
:::
:::

::: {.slide title="学完本讲你能做到"}
[目标]{.kicker}

- 统计共现次数，并把它们转化为逐点互信息；
- 训练带负采样的跳字模型（SGNS），并解释其配方；
- 说明 SGNS 收敛到什么，并在玩具语料库上精确检验它；
- 用 SVD 以闭式解计算词向量；
- 公平地比较词向量：覆盖率、区间、配对差异；
- 说出静态向量不能表示什么。

**核心思想：**相似上下文中的词得到相似的向量。“观其伴而知其义”
（Firth, 1957）。

**贯穿示例：**WikiText-103（Wikipedia）的前 300 万词，
出现至少 10 次的词构成的词表（17,997 个条目），
窗口为 5，向量为 100 维，$K = 5$ 个噪声词。
:::

::: {.slide title="词向量开启本章的第一乐章"}
[本讲的位置]{.kicker}

::: {.cols .vc}
::: {.col}
| 乐章 | 小节 |
|---|---|
| 向量 | **词嵌入** |
| | 预训练编码器 |
| | 对比训练得到的文本嵌入 |
| 检索 | 稀疏、稠密与近似检索 |
| 使用检索结果 | 检索增强生成 |
| | RAG 的失败与修复 |
:::

::: {.col .narrow}
- **用到：**GPT 的绑定词元表；截断 SVD。
- **跳过：**CBOW、fastText、
  分层 softmax、多语言向量。
:::
:::
:::

::: {.slide title="原始计数度量频率；PMI 度量关联"}
[共现计数]{.kicker}

$X_{wo}$：词 $o$ 出现在词 $w$ 的 5 个位置范围内的次数。

- 650 万个非零计数，占 3.24 亿个单元的 2%。
- 最大的计数：*the*–*the* 141,058，*the*–*of* 116,432，
  *the*–*in*69,654。

$$\textrm{pmi}(w, o) = \log \frac{p(w, o)}{p(w)\, p(o)}$$

$p(w, o)$：占所有词对的份额；$p(w)$、$p(o)$：其边缘和。当词对出现的
次数多于独立性所预测的时为正：pmi(*the*, *of*) =
0.36，pmi(*the*, *the*) = $-0.27$，pmi(*prime*, *minister*) = 6.55，来自
仅 166 个窗口。

::: {.d2l-note}
98% 的词对从未出现：其 pmi 为 $-\infty$。
:::
:::

::: {.slide title="人工评分评判词向量；随机向量最高 0.13"}
[人工相似度评分]{.kicker}

| 评分集 | 人工评分针对 | 切片覆盖 |
|---|---|---|
| WordSim353 | 相关性与相似性：*cup*–*coffee* 高 | 353 中的 295 |
| SimLex-999 | 仅相似性：*clothes*–*closet* 低 | 999 中的 865 |

- $\rho$：词对的余弦与评分之间的 Spearman 相关；
  对词对重采样得到 95% 区间。
- 随机向量，20 个种子：$-0.10$ 到 $0.13$ 与 $-0.05$ 到 $0.04$。

::: {.d2l-note}
方法必须先越过这个下限，其 $\rho$ 才有意义。
:::

[Finkelstein 等，2002；Hill、Reichart 与 Korhonen，2015]{.small}
:::

::: {.slide title="负采样每对只需 6 个分数，而非 17,997"}
[带负采样的跳字模型]{.kicker}

中心向量 $\mathbf{v}_w$（表 $\mathbf{V}$），上下文向量
$\mathbf{u}_o$（表 $\mathbf{U}$），分数 $\mathbf{u}_o^\top
\mathbf{v}_w$；噪声词 $o_1, \ldots, o_K$ 从噪声
分布 $P$ 抽取；sigmoid $\sigma(s) = 1/(1 + e^{-s})$：

$$\ell(w, o) = -\log \sigma(\mathbf{u}_o^\top \mathbf{v}_w) - \sum_{k=1}^{K} \log \sigma(-\mathbf{u}_{o_k}^\top \mathbf{v}_w)$$

- 一个没有层的 GPT，预测一个词的邻居。
- 对整个词表做 softmax：每对 17,997 个分数。负采样：
  $1 + K = 6$ 个二进制分数，如目标为 1 的 (*steam*, *piston*)，五个
  目标为 0 的噪声词。

::: {.d2l-note}
两张表：若只有一张，词与自己的分数 $\|\mathbf{v}_w\|^2$
永远不可能是负的，可大多数词从未在自己附近出现。
:::
:::

::: {.slide title="三个选择决定损失看到哪些词对"}
[word2vec 的配方]{.kicker}

| 选择 | 规则 | 原因 |
|---|---|---|
| 子采样 | 以概率 $\max(1 - \sqrt{t/f(w)}, 0)$ 丢弃每次出现，$t = 10^{-4}$ | 含 *the* 的词对教得少，代价高 |
| 噪声 | $P(o) \propto n(o)^{0.75}$ | 稀少词被抽取的次数多于其频率 |
| 窗口 | 每个中心词宽度 $b \sim \{1, \ldots, 5\}$ | 近处的词更重要：距离 $d$ 按 $(6 - d)/5$ 加权 |

$f(w)$：$w$ 占文本的份额；$n(o)$：$o$ 的出现次数。

- 一个槽位是一个被打分的词对。一个小批量的一行：10 个上下文槽位，每个
  跟 5 个噪声槽位，共 60 个。
- 空的上下文槽位及其噪声槽位被掩蔽，不进入损失。

::: {.d2l-note}
要记住的是 0.75 次幂：它在最优值中再次出现。
:::
:::

::: {.slide title="检验：子采样与 0.75 次幂有多强？"}
[检验]{.kicker}

一个词占文本的 1%。
它的一次出现以什么概率被保留？一个词比另一个词
频繁 100 倍。它被当作噪声抽取的次数多多少？

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。**以 $\sqrt{10^{-4}/10^{-2}} = 0.1$ 保留。被抽取
$100^{0.75} \approx 32$ 倍，而非 100 倍。在切片上，子采样使
280 万个位置中的 140 万留存为中心词。
:::
:::
:::

::: {.slide title="五个 epoch 得到与人工评分相关 0.56 的向量"}
[训练]{.kicker}

::: {.cols .vc}
::: {.col}
@!word-embeddings-sgns-train
:::

::: {.col .narrow}
- 每个槽位的损失（一个被打分的词对，真实或噪声）；它始于 $\log 2 =
  0.693$。
- $\mathbf{V}$ 的 $\rho$：0.56（0.48 到 0.64）与 0.18；随机向量
  至多达到 0.13 与 0.04。
- V+U，两张表之和：略高一些。
- SimLex-999 更难：窗口记录的是相关性，不是相似性。
:::
:::
:::

::: {.slide title="一、分数自由取值时，每个词对自成一次逻辑回归"}
[最优值]{.kicker}

假设每个分数 $s(w, o)$ 都可自由取值。在语料库上求和后，词对
$(w, o)$ 作为

- 正样本出现 $X_{wo}$ 次（即其计数）；
- 噪声对出现 $K\, n_w\, P(o)$ 次：
  $n_w = \sum_o X_{wo}$ 个以 $w$ 为
  中心的词对各抽取 $K$ 个噪声词，每次以概率 $P(o)$ 等于 $o$。

一个自由分数遇到 $a$ 个正样本与 $b$ 个负样本：

$$-a \log \sigma(s) - b \log \sigma(-s) \;\Rightarrow\; -a(1 - \sigma(s)) + b\,\sigma(s) = 0 \;\Rightarrow\; s = \log \frac{a}{b}$$

::: {.d2l-note}
最优分数是正样本与负样本之比的对数。
:::
:::

::: {.slide title="二、在自由分数最优值处，SGNS 分数是平移后的 PMI"}
[最优值]{.kicker}

取 $a = X_{wo}$，$b = K\, n_w\, P(o)$，$p$ 为词频：

$$\boxed{s^*(w, o) = \log \frac{X_{wo}}{K\, n_w\, P(o)} = \textrm{pmi}(w, o) - \log K + \log \frac{p(o)}{P(o)}}$$

- 噪声按频率（$P = p$）：分数矩阵 $\mathbf{V}\mathbf{U}^\top$
  分解 $\textrm{pmi} - \log K$。
- 次幂 0.75：稀少上下文词得到更低的分数，抵消 PMI 对
  稀少词对的偏袒。

::: {.d2l-note .warn}
仅在分数自由取值时成立：100 列装不下每个 pmi，
任何有限分数也达不到 $-\infty$。
:::

[Levy 与 Goldberg，2014；Levy、Goldberg 与 Dagan，2015]{.small}
:::

::: {.slide title="四词语料库把最优值证实到 10⁻⁷"}
[玩具语料库]{.kicker}

右侧：四个词的 40 个词元，窗口 1，$K = 5$。L-BFGS 与
$\textrm{pmi} - \log K$ 吻合到 $10^{-7}$；最大的 pmi，0.75，低于
$\log 5$，所以每个最优分数都是负的。

![](../img/mdl-lm-encoders-sgns-pmi.svg)
:::

::: {.slide title="正 PMI 的 SVD 是闭式解的对应物"}
[分解计数]{.kicker}

- 正 PMI：$\max(\textrm{pmi}, 0)$。缺失词对保持 0，所以
  矩阵保持稀疏：550 万个正条目。
- 秩 100 的截断 SVD，只需几秒。词向量：按 $\sqrt{\sigma_i}$ 缩放的
  左奇异向量，$\sigma_i$ 为奇异值。
- Eckart–Young：最优的秩 $k$ 近似，残差为
  $\sqrt{\sum_{i > k} \sigma_i^2}$（已核验到舍入误差）。

| | WordSim353 | SimLex-999 |
|---|---|---|
| SGNS | 0.56 | 0.18 |
| SVD-PPMI | 0.57 | 0.19 |
:::

::: {.slide title="GloVe 拟合对数计数，但只在计数非零之处"}
[GloVe]{.kicker}

$$\sum_{X_{wo} > 0} h(X_{wo}) \big(\mathbf{u}_o^\top \mathbf{v}_w + b_w + c_o - \log X_{wo}\big)^2$$

- $h(x) = \min((x/100)^{0.75}, 1)$：频繁词对多作贡献，但设有上限。
- 偏置 $b_w$、$c_o$ 吸收 $w$ 与 $o$ 的对数计数：内积仍接近
  一个 pmi，只差一个常数。
- 论文的优化器设置用于我们的计数，未调参：$\rho = 0.29$ 与
  0.14。

::: {.d2l-note}
从未出现的词对从不进入损失：
本切片上 98% 的词对。
:::
:::

::: {.slide title="训练出的 SGNS 分数紧随平移后的 PMI，r ≈ 0.9"}
[训练出的分数]{.kicker}

::: {.cols .vc}
::: {.col .narrow}
@!word-embeddings-scatter
:::

::: {.col}
- 2,000 个最频繁的词对；虚线：自由分数最优值。
- SGNS 所见的计数：子采样后的词流，以及抽取的窗口宽度，
  它们对宽度 1 到 5 的固定窗口取平均。
- 0 以下很紧；在强关联的词对中，大多数分数达不到
  直线，一些则越过它。
:::
:::
:::

::: {.slide title="SGNS 与 SVD-PPMI 相符；GloVe 在 WordSim353 上落后"}
[评估]{.kicker}

@!word-embeddings-grid-plot

- 左：默认设置，种子 0 及其区间，3 个种子画为叉。每个
  区间都越过随机下限。
- 右：SGNS，$\rho$ 减去其在 $\alpha = 0.75$ 处的取值；3 个种子的
  均值与范围。
:::

::: {.slide title="检验：SGNS 比 SVD-PPMI 更好吗？"}
[检验]{.kicker}

在 WordSim353 上，SGNS 与 SVD-PPMI 在相同的 295 个词对上分别得
0.56 与 0.57。非配对区间：0.48 到 0.64 与 0.48 到 0.65。有谁更好吗？

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。**在相同的重采样词对上给二者打分：差异为
$-0.01$，区间 $-0.08$ 到 0.05。检测不到差异。应报告
“相当”，而非排序。
:::
:::
:::

::: {.slide title="PMI 分解打成平手；巨大的差距是 GloVe 独有"}
[配对差异]{.kicker}

| 比较（WordSim353） | $\Delta\rho$ | 区间 | 种子 |
|---|---|---|---|
| SGNS − SVD-PPMI | −0.01 | −0.08 到 0.05 | −0.02 到 −0.01 |
| SGNS − GloVe | 0.27 | 0.17 到 0.38 | 0.27 到 0.30 |
| 噪声 0.75 − 0 | 0.03 | 0.003 到 0.07 | 0.01 到 0.04 |
| 噪声 0.75 − 1 | 0.04 | 0.01 到 0.06 | 0.02 到 0.04 |
| 子采样开 − 关 | 0.03 | −0.02 到 0.08 | −0.01 到 0.04 |

- GloVe 从未见到那 98% 不出现的词对。它在较稀少词的词对上落后
  约 0.3，在频繁词对上约 0.2。不是
  优化器的问题；更多文本会缩小差距。
- SimLex-999：检测不到方法之间的差异；对噪声
  指数，均匀噪声略占先，处在可检测的边缘。

::: {.d2l-note .rule}
SVD-PPMI：确定性、几秒钟、在此与 SGNS 一样好。SGNS：保留 0.75
次幂，它在 WordSim353 的每个种子上都胜过 1（SimLex-999 上不然）。
:::
:::

::: {.slide title="邻居描述语料库：在 Wikipedia 里医生在时空旅行"}
[最近邻]{.kicker}

| 词 | SGNS | SVD-PPMI |
|---|---|---|
| doctor | vincent, amy, torchwood, tardis, utterson | scully, skinner, mulder, jackman, amy |
| stock | enterprises, purchasing, financing, bankrupt, profits | pictures, shops, paramount, share, goldwyn |
| bank | ubs, winterthur, asset, swiss, banks | ubs, winterthur, merger, suisse, banks |

- *stock*：SGNS 下是金融，SVD-PPMI 下是电影公司；一行，两种
  含义。

::: {.d2l-note}
SGNS 下 *physician* 排在约 18,000 中的第 977 位：它在切片上出现
38 次（*doctor* 205 次），而切片里的 doctor 来自 *Doctor Who*
和 *The X-Files*。
:::
:::

::: {.slide title="3CosAdd 能找到 queen，只因为 king 被排除"}
[类比]{.kicker}

$a : b :: c : x$ 由 $\arg\max_x \cos(\mathbf{x}, \mathbf{b} -
\mathbf{a} + \mathbf{c})$ 作答，在 GloVe-6B 上，100 维：

@!word-embeddings-analogy

::: {.d2l-note .rule}
说明查询词是否被排除。若不排除，$\mathbf{b} - \mathbf{a} +
\mathbf{c}$ 的最近词常是 $c$（Linzen, 2016）。
:::
:::

::: {.slide title="去掉 he–she 方向把偏差藏在一次探查之后"}
[偏差]{.kicker}

20 个职业在 GloVe-6B 中沿
$\mathbf{he} - \mathbf{she}$ 单位向量上的投影，然后去掉该投影：

| | homemaker | nurse | captain | manager |
|---|---|---|---|---|
| projection before | −0.37 | −0.28 | 0.21 | 0.28 |
| top-10 neighbors kept | 5 | 9 | 8 | 8 |

- 去除之后每个投影都是 0；
  中位职业保住 10 个邻居中的 9 个。
- 新邻居的原始倾向追随该词的：相关系数约 0.9。

[Bolukbasi 等，2016；Gonen 与 Goldberg，2019]{.small}
:::

::: {.slide title="语言模型的表按拼写分组，bank 仍是一个点"}
[静态向量]{.kicker}

Qwen3-0.6B 是一个语言模型，其输出层与词元表绑定。

| 词 | Qwen3-0.6B 表中最近的行 |
|---|---|
| doctor | ' doctors', ' Doctor', '医生', 'Doctor', 'doctor' |
| bank | ' Bank', 'bank', 'Bank', '银行', '_bank' |

| 余弦 | SGNS（切片） | GloVe-6B | Qwen3 表 |
|---|---|---|---|
| *bank*, *river* | 0.53 | 0.33 | 0.24 |
| *bank*, *money* | 0.32 | 0.57 | 0.22 |
| *doctor*, *physician*（排名） | 0.44（第 977） | 0.77（第 1） | 0.65（第 6） |

::: {.d2l-note}
每个词一行：语料库决定 *bank* 在它的两种
含义之间坐在哪里。
:::
:::

::: {.slide title="检验：Qwen3-0.6B 有多少是它的词元表？"}
[检验]{.kicker}

Qwen3-0.6B：151,936 个宽度 1,024 的词元，596,049,920 个参数，输出
层与表绑定。这张表占多少？一个分别为输入与输出存储这张表的
文件含有多少个数字？

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。**$151{,}936 \times 1{,}024 = 155{,}582{,}464$，即 26.1%。
文件含有 $596{,}049{,}920 + 155{,}582{,}464 = 751{,}632{,}384$。
:::
:::
:::

::: {.slide title="词向量是共现计数的一个分解"}
[回顾]{.kicker}

- 计数：650 万个非零，占矩阵的 2%。PMI 把关联从
  频率中分离出来。
- SGNS：每对 $1 + K$ 个二进制判定。其自由分数最优值为
  $\textrm{pmi} - \log K$ 加一个噪声偏移：在玩具
  语料库上精确到 $10^{-7}$，在切片上 $r \approx 0.9$。
- SVD-PPMI 与 SGNS 相当（WordSim353 上 0.57 与 0.56）。GloVe 在那里
  落后约 0.3；其损失从未见过那 98% 不出现的词对。
- 类比需要排除查询词；去掉一个方向把偏差藏在
  一次探查之后。
- 同义词需要文本：GloVe-6B 中 *physician* 是离 *doctor* 最近的行，
  切片上排第 977。
- 每词一点，word2vec 的表与 Qwen3-0.6B 的表都是，占该模型的
  四分之一。

**下一节：
**一个为每个词元给出由其句子计算出的向量的编码器。
:::
