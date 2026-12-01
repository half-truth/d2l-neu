# 语言模型
:label:`sec_language-model`

智能手机键盘提示下一个词，与语音识别器判断说话人说的是 "to recognize speech" 还是
"to wreck a nice beach"，依赖的是同一种能力：为一段文本赋予反映其合理程度的数值得
分。因为这两个短语读音几乎相同，仅凭声学无法区分；化解歧义的是知道前者是地道的英
语而后者荒诞。*语言模型*提供的正是这种判断：给定从词表 $\mathcal{V}$（例如
:numref:`sec_text-sequence` 中构建的 BPE token）中取出的一段 token 序列
$x_1, \ldots, x_T$，它估计联合概率 $P(x_1, \ldots, x_T)$。

乍看之下，为每一种可能的序列赋予概率似乎毫无希望：即便用我们 1,024 token 的适中词
表，长度十的序列也已有 $1024^{10} \approx 10^{30}$ 个。幸运的是，概率的链式法则
（:numref:`sec_sequence`）无需任何近似就把这个棘手的联合分布转换成下一 token 条件
分布的乘积，每个条件分布都以之前的前缀 $x_{<t} = x_1, \ldots, x_{t-1}$ 为条件：

$$P(x_1, \ldots, x_T) = \prod_{t=1}^T P(x_t \mid x_{<t}).$$
:eqlabel:`eq_lm_factorization`

因此，语言模型根本上是一个下一 token 预测器。同一组条件分布既能让我们为一个已有序
列*打分*（把它们相乘，或把它们的对数相加），也能让我们*生成*新文本（先采样
$x_1$，再在给定 $x_1$ 下采样 $x_2$，如此逐步继续）。值得注意的是，大量任务都可以
直接表述为文本续写：补全提示 "The novella The Time Machine was written by" 就是回
答一个事实问题——这正是现代大语言模型背后的范式（:numref:`sec_gpt`）。

我们先从这些条件概率最简单的估计方法出发——数语料中的出现次数——并考察它为何失效。
为了客观评估改进，我们引入困惑度，比较两种经典的平滑方法，然后定义每字节比特数，
使使用不同分词器的模型可以被公平比较。最后，我们构建把小批量 token 化序列喂给后
续小节神经语言模型的数据加载器。

```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

```{.python .input #language-model-language-models}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #language-model-language-models}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #language-model-language-models}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #language-model-language-models}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #language-model-language-models-1}
import collections
import random
import re
```

## $n$-gram 语言模型
:label:`subsec_markov-models-and-n-grams`

### 马尔可夫模型与计数

由于 :eqref:`eq_lm_factorization` 中每个因子都以整个前缀 $x_{<t}$ 为条件，不同上下
文的数量会随 $t$ 增大而无界增长。援引马尔可夫条件
（:numref:`subsec_markov-models`）可把上下文截断为最近 $n-1$ 个 token：

$$P(x_t \mid x_{<t}) \approx P(x_t \mid x_{t-n+1}, \ldots, x_{t-1}).$$

尽管这个假设无疑很粗糙（一句话不会在说完两个词后就忘了主语），它把可能的上下文
集合缩减为有限个数。没有上下文的模型（$n=1$）称为*一元*（unigram）模型，只以一个
前驱 token 为条件的（$n=2$）称为*二元*（bigram）模型，以两个前驱 token 为条件的
（$n=3$）称为*三元*（trigram）模型。在最大似然估计下，每个条件概率就是语料计数的
比值。记 $N(\cdot)$ 为某 token 元组在训练语料中出现的次数，我们得到

$$\hat{P}(x_t \mid x_{t-n+1}, \ldots, x_{t-1}) = \frac{N(x_{t-n+1}, \ldots, x_{t})}{N(x_{t-n+1}, \ldots, x_{t-1})},$$
:eqlabel:`eq_ngram_mle`

即上下文 $(x_{t-n+1}, \ldots, x_{t-1})$ 之后跟着 $x_t$ 的经验比例。$n$-gram 语言
模型不过是一张由这些条件相对频率构成的查找表。

让我们在《时间机器》上估计一元、二元和三元表。本章后面的神经语言模型处理 BPE token，而这里我们把小说切成词，使生成的段落便于用肉眼检视。复用 :numref:`sec_text-sequence` 中简单的小写字母归一化，我们按空白切分并把最后 10% 的文本留作评估。词表由训练划分中出现的全部词构成；任何留出词若未在训练中出现，就映射到未知 token `<unk>`。

```{.python .input #language-model-markov-models-and-counting-1}
fname = d2l.download(d2l.DATA_URL + 'timemachine.txt',
                     sha1_hash='090b5e7e70c295757f55df93cb0a180b9691891a')
raw_text = open(fname).read()
text = re.sub('[^A-Za-z]+', ' ', raw_text).lower()
split = text.rindex(' ', 0, int(0.9 * len(text)))
words_train = text[:split].split()
known = set(words_train)  # A held-out word never seen in training is <unk>
words_val = [w if w in known else '<unk>' for w in text[split:].split()]
len(words_train), len(words_val)
```

下面的 `NGramLM` 类为每个观测到的 $(n-1)$ token 上下文保存一个计数器，记录训练中
跟在它后面的 token——这正是评估 :eqref:`eq_ngram_mle` 所需的全部内容（`alpha` 属
性在我们引入平滑时马上就会用到）。它的 `sample` 方法通过反复按给定最近 $n-1$ 个
token 时下一个 token 的计数比例来抽取 token，从而延长给定前缀。

```{.python .input #language-model-markov-models-and-counting-2}
class NGramLM:
    """An n-gram language model estimated from counts."""
    def __init__(self, tokens, n, vocab_size, alpha=0.01):
        self.n, self.vocab_size, self.alpha = n, vocab_size, alpha
        cont = collections.defaultdict(collections.Counter)
        for gram in zip(*(tokens[i:] for i in range(n))):
            cont[gram[:-1]][gram[-1]] += 1
        self.cont = dict(cont)
        self.total = {ctx: sum(c.values()) for ctx, c in self.cont.items()}

    def sample(self, prefix, num_tokens, rng):
        """Extend prefix by sampling from the unsmoothed count model."""
        out = list(prefix)
        for _ in range(num_tokens):
            ctx = tuple(out[len(out) - self.n + 1:])
            counts = self.cont[ctx]
            out.append(rng.choices(list(counts), counts.values())[0])
        return out

vocab_size = len(known) + 1  # The training words and <unk>
models = {n: NGramLM(words_train, n, vocab_size) for n in (1, 2, 3)}
```

为了看清这些表到底捕捉到了什么，让我们在上下文 `"the time"` 上查询三元模型——这个
上下文在一部关于时间旅行的小说里频繁出现。

```{.python .input #language-model-markov-models-and-counting-3}
trigram = models[3]
total = trigram.total[('the', 'time')]
for word, count in trigram.cont[('the', 'time')].most_common(3):
    print(f'P({word} | the time) = {count}/{total} = {count / total:.2f}')
single = sum(len(c) == 1 for c in trigram.cont.values()) / len(trigram.cont)
print(f'word pairs followed by a single word in training: {single:.0%}')
```

在训练划分中，`"the time"` 出现 87 次，其后约一半是 `"traveller"`、约三分之一是 `"machine"`——说明这张表很容易捕捉到小说的核心短语。然而像这样的高频上下文只是罕见的例外：对超过五分之四的已观测词对，训练表只记录了一次后续。

### 从 $n$-gram 模型采样

生成文本直接应用 :eqref:`eq_lm_factorization`：给定迄今的前缀从条件分布中抽取下一个 token，追加它，重复。由于看起来流畅的输出很容易掩盖逐字背诵，我们给样本配一个诊断函数 `longest_copy`，度量生成词中逐字出现在训练集里的最长连续片段。

```{.python .input #language-model-sampling-from-n-gram-models-1}
def longest_copy(words, train_words):
    """Length of the longest run of words that also occurs in train_words."""
    corpus, best = ' ' + ' '.join(train_words) + ' ', 0
    for i in range(len(words)):
        while (i + best < len(words) and
               ' ' + ' '.join(words[i:i + best + 1]) + ' ' in corpus):
            best += 1
    return best
```

我们以前缀 `"the time"` 为每个模型播种，生成 25 个词，并不设置随机数生成器的种子，使每次执行都产生新样本。

```{.python .input #language-model-sampling-from-n-gram-models}
rng = random.Random()
for n, model in models.items():
    sample = model.sample(['the', 'time'], 25, rng)
    copied = longest_copy(sample, words_train)
    d2l.print_wrapped(f'{n}-gram (longest copied run: {copied} words): '
                      + ' '.join(sample))
```

一元模型按语料频率吐词，毫无语法连贯性；二元模型把局部看似合理的词对串起来，却漫无目的地游走，因为每个词只依赖其紧邻前驱；而三元样本听起来已经非常像 H. G. Wells。

然而在 30,000 词的语料上，三元模型听起来像 Wells，很大程度上是因为其中许多*就是* Wells 的原文。最长复制片段立刻暴露了这一行为：它从一元的两三个词，升到二元的寥寥几个词，而三元通常为七到十几个连续词。每当采样器落在一个训练中只有一个后继的词对上时，它就被迫走上一条确定性的轨道，逐字重放小说中的整个从句。模型不是在泛化，而是在拼接背下来的片段。（当在数十亿词上估计时，$n$-gram 表确实能捕捉丰富的局部英语句法，这正是它们支撑语音识别和统计机器翻译数十年的原因。）

### 计数稀疏

这种背诵是更深层统计瓶颈的可见症状。*可能的* $n$-gram 数量为 $|\mathcal{V}|^n$，随 $n$ 指数增长，而语料中实际出现的 $n$-gram 数量只随语料长度线性增长。我们可以直接度量由此产生的稀疏性：检查留出 $n$-gram 中从未在训练里出现过的比例。

```{.python .input #language-model-the-sparsity-wall}
for n in (1, 2, 3):
    seen = set(zip(*(words_train[i:] for i in range(n))))
    grams = list(zip(*(words_val[i:] for i in range(n))))
    rate = sum(gram not in seen for gram in grams) / len(grams)
    print(f'unseen held-out {n}-grams: {rate:.1%} '
          f'({len(seen)} distinct in training)')
```

大约每十二个留出词就有一个从未在训练中出现，留出词对中有一半是未见的，而将近十
分之九的词三元组计数为零。在最大似然估计 :eqref:`eq_ngram_mle` 下，每个未见的
$n$-gram 都获得概率零——而 :eqref:`eq_lm_factorization` 中一个零因子就把整段合法
的英文篇章的概率判为零。

### 词频与 Zipf 定律
:label:`subsec_natural-lang-stat`

为什么计数表会这么快变稀疏？根本原因是自然语言中词频分布的高度偏斜。借助
:numref:`sec_text-sequence` 中按频次降序排列 token 的 `Vocab` 类，让我们检视《时间机器》中最常见的十个词。

```{.python .input #language-model-word-frequency-and-zipf-s-law-1}
words = text.split()
vocab = d2l.Vocab(words)
vocab.token_freqs[:10]
```

这十个最高频词对时间旅行毫无提示：它们是冠词、代词和介词（常称为*停用词*），几乎任何维多利亚时代的小说都会产生几乎相同的列表。引人注目的是频次下降之陡：第十高频词已不到最高频词的五分之一。在对数--对数坐标上作图，除最靠前的几个名次外，频次对名次几乎是一条直线——这正是幂律的标志。具体而言，第 $i^\textrm{th}$ 高频词的频次 $n_i$ 服从*Zipf 定律*：

$$n_i \propto \frac{1}{i^s}, \quad \textrm{equivalently} \quad \log n_i = -s \log i + c,$$
:eqlabel:`eq_zipf_law`

其中 $s$ 是指数、$c$ 是常数。下面的辅助函数 `zipf_fit` 通过在名次 10 到 1,000 的对数--对数空间中拟合一条直线来估计 $s$ 与 $c$。

```{.python .input #language-model-word-frequency-and-zipf-s-law-4}
def zipf_fit(freqs, lo=10, hi=1000):
    """Fit log n_i = -s log i + c over ranks lo..hi; return (s, c)."""
    ranks = np.arange(lo, hi + 1)
    slope, c = np.polyfit(np.log(ranks), np.log(freqs[lo - 1:hi]), 1)
    return -slope, c
```

对 `vocab.token_freqs` 中的词频 `freqs` 应用 `zipf_fit`，我们打印拟合出的指数 $s$，并在经验计数上叠加幂律直线。

```{.python .input #language-model-word-frequency-and-zipf-s-law-2}
freqs = [freq for token, freq in vocab.token_freqs]
s, c = zipf_fit(freqs)
print(f'Zipf exponent s = {s:.2f}')
ranks = np.arange(1, len(freqs) + 1)
d2l.plot(ranks, [freqs, np.exp(c) * ranks ** -s], xlabel='rank $i$',
         ylabel='frequency $n_i$', xscale='log', yscale='log',
         legend=['words', 'Zipf fit'])
```

拟合出的指数接近 1，与 Zipf 在自然语言上跨语种的经典观察一致。幂律分布是重尾的：虽然任何单个稀有词都出现得很少，但不同稀有词数量太多，合起来占了任何文本的相当大份额。为了看看二元组和三元组是否也如此，我们计算它们的频次曲线、拟合各自的 Zipf 指数、度量只出现一次的不同 $n$-gram 比例，并把三条曲线画在一起。

```{.python .input #language-model-word-frequency-and-zipf-s-law-3}
counts = [sorted(collections.Counter(zip(*(words[i:] for i in range(n))))
                 .values(), reverse=True) for n in (1, 2, 3)]
for n, f in zip((1, 2, 3), counts):
    print(f'{n}-grams: s = {zipf_fit(f)[0]:.2f}, '
          f'{np.mean(np.array(f) == 1):.0%} of distinct {n}-grams occur once')
d2l.plot([np.arange(1, len(f) + 1) for f in counts], counts,
         xlabel='rank $i$', ylabel='frequency $n_i$', xscale='log',
         yscale='log', legend=['unigram', 'bigram', 'trigram'])
```

词对和三元组也服从幂律，只是指数更小（约 0.7 和 0.5）。对基于计数的模型而言，关键在于：随着 $n$ 增大，尾部急剧加重——虽然所有不同词中有一半只出现一次，但超过十分之九的不同三元组都是只被观测过一次的孤例。正是这条重尾在留出文本上引发未见过三元组的洪水：任何独立估计每个上下文的模型，都会随上下文变长而需要指数级更多的数据。

## 困惑度与平滑
:label:`subsec_perplexity`

### 困惑度

对计数表的检视揭示了严重稀疏性，而我们此前的生成样本把它掩盖了。在着手修补这些表之前，我们需要一个有原则的定量指标，才能判断某种修改是否真正改善了泛化。评估留出文本的联合概率是显而易见的起点，但原始序列概率会随文档长度指数式缩小：无论模型质量如何，每个模型给托尔斯泰的《战争与和平》赋予的概率都远小于给圣-埃克苏佩里的《小王子》的概率。我们需要的是每 token 的平均值。

信息论正好提供了它。在 :numref:`subsec_info_theory_basics` 中我们看到，概率分类器的交叉熵损失等于真实标签的*惊奇度*——即赋予它的概率的负对数。既然语言模型在每个位置都是一个下一 token 分类器，我们就用它在序列全部 $T$ 个 token 上的平均惊奇度来评估：

$$\frac{1}{T} \sum_{t=1}^T -\log P(x_t \mid x_{<t}),$$
:eqlabel:`eq_avg_ce_for_lm`

其中 $P$ 是模型的预测分布，$x_t$ 是第 $t$ 步的实际 token。由于这个平均值按长度归一化，不同长度的文档变得可比。在自然语言处理中，习惯报告 :eqref:`eq_avg_ce_for_lm` 的指数，即*困惑度*（perplexity）:cite:`Jelinek.Mercer.Bahl.ea.1977`：

$$\textrm{PPL} = \exp\left(-\frac{1}{T} \sum_{t=1}^T \log P(x_t \mid x_{<t})\right).$$

等价地，困惑度是赋予每个已观测 token 的逆概率的几何平均。一个给每个目标 token 都赋予概率 $1/4$ 的模型困惑度为 4，与在四个等概率候选间均匀选择的不确定性相当。因此困惑度自然被解释为模型每个 token 的*有效分支因子*。三个极限情形锚定了这个尺度：

* 总以概率 1 预测真实 token 的模型达到最小可能困惑度 1。
* 对哪怕单个已观测 token 赋予概率 0 的模型，困惑度为无穷大。
* 预测词表上均匀分布的基线模型困惑度为 $|\mathcal{V}|$，为任何有用模型设置了必须击败的上界。

我们未平滑的最大似然 $n$-gram 立刻撞上第二种情形：由于它们给每个未见的 $n$-gram 赋予概率零，留出文本中单独一个新颖三元组就把困惑度推到无穷大。为了有意义地评估和比较计数模型，我们必须先*平滑*计数以消除零。

### 拉普拉斯平滑

经典补救是*拉普拉斯平滑*（也称 add-$\alpha$ 平滑）：给每个计数加一个正常数 $\alpha > 0$，给分母加 $\alpha |\mathcal{V}|$，使所得分布保持归一化：

$$\hat{P}(x_t \mid x_{t-n+1}, \ldots, x_{t-1}) = \frac{N(x_{t-n+1}, \ldots, x_{t}) + \alpha}{N(x_{t-n+1}, \ldots, x_{t-1}) + \alpha |\mathcal{V}|}.$$
:eqlabel:`eq_laplace_smoothing`

每个未见的 $n$-gram 现在都得到一个小小的正概率，而任何完全未见的上下文默认取均匀分布 $1/|\mathcal{V}|$。这个想法比语言建模早了整整两个世纪：拉普拉斯用 $\alpha = 1$ 来估计"太阳每天照常升起，那么明天升起的概率是多少"。

我们先给 `NGramLM` 加一个拉普拉斯平滑的 `prob` 方法，用模型存储的平滑常数 `alpha` 实现 :eqref:`eq_laplace_smoothing`。

```{.python .input #language-model-laplace-smoothing-1}
@d2l.add_to_class(NGramLM)
def prob(self, context, token):
    """Laplace-smoothed P(token | last n-1 tokens of context)."""
    ctx = tuple(context[len(context) - self.n + 1:])
    num = self.cont.get(ctx, {}).get(token, 0) + self.alpha
    return num / (self.total.get(ctx, 0) + self.alpha * self.vocab_size)
```

有了 `prob`，`eval_nll` 就能沿着一段 token 序列累加负对数似然，从而对每个 $n$-gram 阶计算 `words_val` 上的留出困惑度。

```{.python .input #language-model-perplexity}
def eval_nll(model, tokens):
    """Total negative log-likelihood of tokens, in nats."""
    return -sum(math.log(model.prob(tokens[max(0, t - model.n + 1):t],
                                    tokens[t]))
                for t in range(len(tokens)))

for n, model in models.items():
    ppl = math.exp(eval_nll(model, words_val) / len(words_val))
    print(f'{n}-gram held-out perplexity, Laplace smoothing: {ppl:7.1f}')
```

在拉普拉斯平滑下，生成样本看起来最有说服力的三元模型，留出困惑度反而*最差*，且差距悬殊，而二元模型仅略胜一元。计数稀疏解释了这两个结果：当 87% 的留出三元组未见过时，绝大多数三元预测坍缩成近乎均匀的平滑猜测。调 $\alpha$ 也救不了它：即便用习题 :exref:`ex_language-model-smoothing-constant` 中的最优 $\alpha$，三元困惑度仍高于 2,400。流畅的样本最终被证明是泛化的误导性向导。

这些数字暴露了拉普拉斯平滑的两个核心缺陷。第一，它把概率质量平均分配给所有未见的后继，忽略每个词在一般意义上有多合理。第二，它不会回退到更短的上下文：一个未见三元组获得的平坦估计，与它最后两个词构成高频二元组还是不合理词对无关。

### Kneser--Ney Smoothing
:label:`subsec_kneser-ney`

Kneser--Ney 平滑 :cite:`Kneser.Ney.1995`（采用 :citet:`Chen.Goodman.1999` 的插值形式）同时解决了两个缺陷，并称霸基于计数的语言模型二十年。记 $u$ 为 $n-1$ 个 token 的上下文，$w$ 为下一个 token，$u'$ 为丢弃 $u$ 中最旧 token 所得到的更短上下文。该方法结合三个环环相扣的思想。

第一个是*绝对折扣*。经验计数会系统性地高估稀有事件的真实频率：由于在庞大的稀有 $n$-gram 池中存在选择偏差，训练中只观测到一次的 $n$-gram，在同样大小的新样本中平均会出现不到一次。从每个非零计数中减去一个固定的折扣 $0 < D < 1$，就能纠正这种向上偏差——对小计数的纠正最强，因为那里的扭曲最大——并在上下文 $u$ 中释放出总量为 $D\,S(u)/N(u)$ 的概率质量，其中 $S(u)$ 是训练中紧跟在 $u$ 之后观测到的不同 token 类型数。

第二个思想是*插值*：我们不让折扣出的质量均匀铺开，而是把它分配给低一阶的估计 $P_\textrm{KN}(w \mid u')$，后者以完全相同的方式递归定义，直到均匀地板 $1/|\mathcal{V}|$：

$$P_\textrm{KN}(w \mid u) = \frac{\max(N(u, w) - D, 0)}{N(u)} + \frac{D\,S(u)}{N(u)}\, P_\textrm{KN}(w \mid u').$$
:eqlabel:`eq_kneser_ney`

在这个递归下，频繁出现的上下文主要依赖自己的经验计数，而带有许多不同后继的上下文会把更多权重移向更短的上下文——这体现了这样一种直觉：有众多过往延续的上下文，也更可能接纳新颖的延续。如果某个上下文 $u$ 在训练中从未被观测到，全部概率质量就直接下传：$P_\textrm{KN}(w \mid u) = P_\textrm{KN}(w \mid u')$。

第三个思想改变了低阶所计数的*内容*。由于低阶分布主要是为了给那些没在更长上下文中出现过的词打分，它应当度量一个词进入*新*上下文的容易程度，而不是其原始语料频次。在我们的训练文本里，`"traveller"` 出现 49 次，却只跟在两个不同的词后面（`"time"` 48 次、`"real"` 一次），而 `"said"` 在 48 个不同前驱之后出现 76 次。原始一元频次会在陌生上下文中几乎同样热切地预测 `"traveller"` 和 `"said"`，而统计不同前驱则能认识到 `"traveller"` 很少脱离 `"time"` 出现。（经典的 NLP 例子是 `"Francisco"`，它在新闻文本中很常见，却几乎总是跟在 `"San"` 之后。）因此 Kneser--Ney 在最高阶以下的每一阶都用*延续计数*取代 $N(u, w)$——即在训练中位于 $(u, w)$ 之前的不同 token 数——并用这些延续计数类似地计算 $N(u)$ 与 $S(u)$。

更好的是，折扣参数 $D$ 有一个由 :citet:`Ney.Essen.Kneser.1994` 导出的干净闭式估计：每一阶取 $D = c_1 / (c_1 + 2 c_2)$，其中 $c_1$、$c_2$ 分别是该阶中恰好出现一次和两次的不同 $n$-gram 数目（最高阶以下用延续计数）。

下面的函数 `kneser_ney` 完整实现 :eqref:`eq_kneser_ney`：它统计最高阶 $n$-gram，从高它一阶的不同元组推导出每一低阶的延续计数，计算 $N(u)$、$S(u)$ 和 $D$，然后在一段 token 序列上展开该递归，返回每个 token 在给定可用前缀下的对数概率（单位 nats）。

```{.python .input #language-model-kneser-ney-smoothing}
def kneser_ney(train, tokens, vocab_size, n=3):  #@save
    """Interpolated Kneser-Ney log-probabilities (nats) of each of tokens."""
    counts = {n: collections.Counter(zip(*(train[i:] for i in range(n))))}
    for k in range(n - 1, 0, -1):  # Lower orders: continuation counts
        counts[k] = collections.Counter(g[1:] for g in counts[k + 1])
    stats = {}
    for k, c in counts.items():
        c1, c2 = (sum(x == r for x in c.values()) for r in (1, 2))
        N, S = collections.Counter(), collections.Counter()
        for g, x in c.items():
            N[g[:-1]] += x
            S[g[:-1]] += 1
        stats[k] = c, N, S, c1 / max(c1 + 2 * c2, 1)
    logp = []
    for i in range(len(tokens)):
        p = 1 / vocab_size  # Below the unigram: uniform
        for k in range(1, min(n, i + 1) + 1):
            c, N, S, D = stats[k]
            g = tuple(tokens[i - k + 1:i + 1])
            if N[g[:-1]]:  # An unseen context passes p down unchanged
                p = (max(c[g] - D, 0) + D * S[g[:-1]] * p) / N[g[:-1]]
        logp.append(math.log(p))
    return logp
```

在给整个验证划分打分之前，先看看 Kneser--Ney 在我们熟悉的上下文 `"the time"` 上如何工作。下面我们打印三元折扣 $D$，并比较 Kneser--Ney 与拉普拉斯平滑赋予三个候选延续的概率：`"traveller"`（在 87 次训练出现中有 47 次跟在 `"the time"` 之后），以及两个从未在训练中跟在它后面的词 `"was"` 与 `"filby"`。

```{.python .input #language-model-kneser-ney-smoothing-1}
c3 = collections.Counter(zip(words_train, words_train[1:], words_train[2:]))
c1, c2 = (sum(x == r for x in c3.values()) for r in (1, 2))
print(f'trigram discount D = {c1 / (c1 + 2 * c2):.2f}')
for w in ('traveller', 'was', 'filby'):
    lp = kneser_ney(words_train, ['the', 'time', w], vocab_size)[-1]
    print(f'P({w} | the time): Kneser-Ney {math.exp(lp):.2g}, '
          f'Laplace {models[3].prob(["the", "time"], w):.2g}')
```

三元折扣约为 $0.9$，几乎从每个已观测三元组中减去整整一个计数——生动地反映了一次计数的观测有多嘈杂。对一个计数为 47 的常见三元组，减去 $0.9$ 几乎不改动结果，使 `"traveller"` 接近其经验频率 $47/87$，而拉普拉斯平滑却把近三分之一的概率质量在整个词表上挥霍掉。对未见的延续，对比更加鲜明：拉普拉斯平滑把 `"was"` 和 `"filby"` 同等对待，而 Kneser--Ney 认识到 `"was"` 跟在各种各样的上下文之后、`"filby"` 却只在极少数上下文中出现，从而把两者的概率拉开一个数量级以上。让我们度量这在留出文本上带来多少收益。

```{.python .input #language-model-kneser-ney-smoothing-2}
for n in (1, 2, 3):
    kn = kneser_ney(words_train, words_val, vocab_size, n)
    print(f'{n}-gram held-out perplexity, Kneser-Ney: '
          f'{math.exp(-sum(kn) / len(kn)):7.1f}')
```

Kneser--Ney 彻底逆转了排序。连它的一元模型都胜过拉普拉斯的，其二元模型把困惑度大约减半，而它的三元模型胜过所有其他计数模型，因为未见的三元组会平滑地回退到校准良好的二元与一元延续估计，而不是坍缩成均匀猜测。不过要注意，三元模型相对二元只略有改进：由于多数留出三元组仍然未见，三元模型在大多数位置上都会回退到二元。在*未见*文本上取得低困惑度是语言模型的决定性检验，困惑度也将充当随后神经模型的主要基准。

不过，Kneser--Ney 与所有基于计数的方法共享一个根本局限：平滑虽然把概率质量从零处重新分配，却无法推断哪些未见的组合在语义上合理。因为计数表把每个 token 当作原子化的、互不相关的符号，它无从知道 `"cat"` 与 `"feline"` 共享句法与语义角色，也无从知道 `"I want to eat, grandma"` 无害而 `"I want to eat grandma"` 令人惊悚。在相关词与相关上下文之间共享统计强度，需要有学到的连续表示——这正是 :numref:`sec_rnn` 转向神经网络的动机。

### 每字节比特数
:label:`subsec_bits-per-byte`

困惑度有一个关键局限：它与分词方式绑定。因为字符模型每一步在 27 个符号中选择，而词模型在数千个中选择，它们的原始困惑度处在完全不同的尺度上，无法直接比较。然而分词是内部设计选择（:numref:`sec_text-sequence`），公平的评估指标必须对它保持不变。幸运的是，补救很简单：换掉分母。我们不把总惊奇度除以 token 数，而是除以被评估文本的*字节*数——一个仅由文本本身决定的量。以比特（base-2 对数）度量惊奇度，即得*每字节比特数*（bpb）：

$$\textrm{bpb} = \frac{1}{B} \sum_{t=1}^T -\log_2 P(x_t \mid x_{<t}),$$
:eqlabel:`eq_bpb`

其中 $B$ 是被评估文本的 UTF-8 字节长度。每字节比特数有一个直接的操作性含义，即无损压缩率：配合算术编码器，达到 $\textrm{bpb}$ 比特/字节的模型可把文本压缩到原字节大小的 $\textrm{bpb}/8$。

为了直接比较困惑度与每字节比特数，我们在同一份归一化训练文本上、在三种分词方式下（字符、词，以及用该分词器在归一化训练划分上训练出的 1,024 token BPE 词表）分别拟合拉普拉斯平滑与 Kneser--Ney 的三元模型。为了让比较保持诚实，有一个微妙之处必须处理：每当词模型预测 `<unk>` 时，它并未指明*哪一个*词表外词出现了。为了无损编码留出文本，词模型仍须把每个未知词逐字母拼出来，因此我们为每个字母加上 $\log_2 27$ 比特、再加一个尾随空格——即以 27 个归一化符号均匀编码每个字符的代价。

```{.python .input #language-model-bits-per-byte}
bpe = d2l.BPETokenizer(vocab_size=1024, pattern=d2l.BPETokenizer.GPT2_PATTERN)
bpe.train(text[:split])
streams = {'character': (list(text[:split]), list(text[split:]),
                         len(set(text))),
           'BPE (1,024)': (bpe.encode(text[:split]), bpe.encode(text[split:]),
                           bpe.vocab_size),
           'word': (words_train, words_val, vocab_size)}
n_bytes = len(text[split:].encode('utf-8'))
spell = sum((len(w) + 1) * math.log(27)  # Nats to spell out the <unk> words
            for w in text[split:].split() if w not in known)
print(f'{"tokenization":>12} {"|V|":>5} {"tokens":>7} {"ppl":>7} '
      f'{"bpb":>5} {"KN bpb":>6}')
for name, (train, val, m) in streams.items():
    nll = eval_nll(NGramLM(train, 3, m), val)
    nll_kn = -sum(kneser_ney(train, val, m))
    extra = spell if name == 'word' else 0
    print(f'{name:>12} {m:>5} {len(val):>7} {math.exp(nll / len(val)):>7.1f} '
          f'{(nll + extra) / math.log(2) / n_bytes:>5.2f} '
          f'{(nll_kn + extra) / math.log(2) / n_bytes:>6.2f}')
```

按原始困惑度衡量，三个拉普拉斯平滑模型看起来相差两个数量级以上；按每字节比特数衡量，它们彼此相差不到三分之一比特，而困惑度看似遥遥领先的字符模型不再胜出。对固定的马尔可夫阶 $n$，越粗的 token 覆盖越长的一段文本：两个词的上下文回溯约十个字符，而两个字符还不足一个音节。词模型本该领先，却被词表外的词拖累——这些词的拼写代价约增加 $0.6$ 比特/字节，使它在拉普拉斯平滑下落到最后一名。字节级 BPE 完全不受 OOV 惩罚，取得最强压缩，这又为现代语言模型采用子词分词提供了一个理由。

在最后一列，Kneser--Ney 把 BPE 与词三元组的每字节比特数削减了半比特以上，而字符三元组几乎不变——因为只有 27 个符号时，未见的字符三元组极少，平滑几乎没有工作可做。大约 $1.9$ 比特/字节的 Kneser--Ney BPE 三元模型是我们最强的基于计数的基线。

因此，在比较基于不同词表构建的现代语言模型（例如 50,000 token 的模型对比 200,000 token 的模型）时，每字节比特数是标准指标。三个基准有助于校准这一尺度：Shannon 经典的人类预测实验估计印刷英语的熵约为每字符 1 比特 :cite:`Shannon.1951`；现代神经语言模型把多样的网页文本压缩到远低于每字节 1 比特；而本节基于计数的模型位于约 $1.9$ 到 $2.8$ 比特/字节之间。

## 划分序列
:label:`subsec_partitioning-seqs`

后续小节的神经语言模型会消费由 :numref:`sec_text-sequence` 的分词器产出的定长 BPE token 子序列小批量。让我们现在就把这条数据流水线组装起来。

把 token 化后的语料想象成一条连续的 token id 流 $x_1, x_2, x_3, \ldots$。从下标 $t$ 开始、长度为 $T$ 的输入窗口包含 $x_t, \ldots, x_{t+T-1}$，与之配对的目标是同一窗口右移一个 token 的 $x_{t+1}, \ldots, x_{t+T}$。模型在输入窗口上逐位前进时预测每个位置的下一个 token，因此每个窗口提供 $T$ 个有监督的下一 token 目标。除最后 $T$ 个 token 外，语料中的每个起始偏移都定义一个有效窗口，相邻窗口除一个 token 外全部重叠（:numref:`fig_lang_model_data`）。训练时我们随机采样这些窗口的小批量，以提供随机梯度下降所需的打乱。

![《时间机器》开头 BPE token 上长度为 $T = 5$ 的前两个输入窗口（␣ 表示前导空格）。每个目标是其输入前移一个 token，相邻窗口除一个 token 外全部重叠；一个小批量收集随机抽取的窗口。](../img/mdl-rnn-partitioning.svg)
:label:`fig_lang_model_data`

下面的 `TimeMachine` 构造器把流水线组装起来：下载小说、用 :numref:`sec_text-sequence` 的 BPE 分词器训练、把文本编码为整数 id，并把所有长度为 `num_steps` 的重叠窗口堆叠成对齐的输入（`X`）与目标（`Y`）数组。训练好的分词器同时存放在 `data.tokenizer` 与 `data.vocab` 上，以便我们把 id 解码回文本，并在各种分词模式下统一查询 `len(data.vocab)`。

```{.python .input #language-model-partitioning-sequences-1}
%%tab mxnet
@d2l.add_to_class(d2l.TimeMachine)  #@save
def __init__(self, batch_size, num_steps, num_train=50000, num_val=5000,
             tokenization='bpe', vocab_size=1024):
    super(d2l.TimeMachine, self).__init__()
    self.save_hyperparameters()
    raw_text = self._download()
    if tokenization == 'bpe':
        self.tokenizer = d2l.BPETokenizer(
            vocab_size, pattern=d2l.BPETokenizer.GPT2_PATTERN)
        self.tokenizer.train(raw_text)
        corpus, self.vocab = self.tokenizer.encode(raw_text), self.tokenizer
    else:  # tokenization='char': characters, via TimeMachine.build
        corpus, self.vocab = self.build(raw_text)
    windows = [corpus[i:i+num_steps+1] for i in range(len(corpus)-num_steps)]
    # Drop the windows that straddle the split, so that no validation token
    # is a training target
    windows = windows[:num_train] + windows[num_train+num_steps:]
    array = d2l.tensor(windows, dtype=d2l.int32)  # Integer ids, not float32
    self.X, self.Y = array[:,:-1], array[:,1:]
```

```{.python .input #language-model-partitioning-sequences-1}
%%tab pytorch, tensorflow, jax
@d2l.add_to_class(d2l.TimeMachine)  #@save
def __init__(self, batch_size, num_steps, num_train=50000, num_val=5000,
             tokenization='bpe', vocab_size=1024):
    super(d2l.TimeMachine, self).__init__()
    self.save_hyperparameters()
    raw_text = self._download()
    if tokenization == 'bpe':
        self.tokenizer = d2l.BPETokenizer(
            vocab_size, pattern=d2l.BPETokenizer.GPT2_PATTERN)
        self.tokenizer.train(raw_text)
        corpus, self.vocab = self.tokenizer.encode(raw_text), self.tokenizer
    else:  # tokenization='char': characters, via TimeMachine.build
        corpus, self.vocab = self.build(raw_text)
    windows = [corpus[i:i+num_steps+1] for i in range(len(corpus)-num_steps)]
    # Drop the windows that straddle the split, so that no validation token
    # is a training target
    windows = windows[:num_train] + windows[num_train+num_steps:]
    array = d2l.tensor(windows)
    self.X, self.Y = array[:,:-1], array[:,1:]
```

:begin_tab:`mxnet`
MXNet 数组除非另有说明否则保存 float32 数值，因此 MXNet 构造器显式要求整数 token id。
:end_tab:

我们把前 `num_train` 个窗口留给训练，其后的 `num_val` 个窗口用于验证。由于相邻窗口高度重叠，紧跟训练划分之后的窗口会包含已经作为训练目标出现过的 token；丢弃 `num_steps` 个边界窗口的缓冲区可防止训练与验证之间任何数据泄漏。验证时，小批量按顺序迭代、不打乱。

```{.python .input #language-model-partitioning-sequences-2}
@d2l.add_to_class(d2l.TimeMachine)  #@save
def get_dataloader(self, train):
    idx = slice(0, self.num_train) if train else slice(
        self.num_train, self.num_train + self.num_val)
    return self.get_tensorloader([self.X, self.Y], train, idx)
```

每个小批量由两个形状为（`batch_size`、`num_steps`）的整数张量组成。解码一行样本可以确认 `X` 装着 Wells 的散文，而 `Y` 恰好前移一个 token。

```{.python .input #language-model-partitioning-sequences-3}
data = d2l.TimeMachine(batch_size=2, num_steps=10)
for X, Y in data.train_dataloader():
    print('X:', X, '\nY:', Y)
    break
print('X[0]:', repr(data.tokenizer.decode([int(i) for i in X[0]])))
print('Y[0]:', repr(data.tokenizer.decode([int(i) for i in Y[0]])))
```

一个 BPE token 窗口提供的上下文远超任何计数表能利用的程度——我们的词表在仅仅两个词的历史上就已耗尽数据。在下一节中，我们用神经网络取代查找表，把任意长的前缀压缩成学到的隐状态。

## 小结

语言模型为 token 序列赋予概率，而概率的链式法则把这一任务归结为下一 token 预测，
使同一个模型既能打分也能生成文本。在马尔可夫假设下，$n$-gram 模型直接从语料计数估
计下一 token 概率；它们构造简单、能产生局部流畅的样本，却受制于指数增长的上下文空
间与 Zipf 重尾——大多数被观测的 $n$-gram 都只是孤例，使模型倾向于背诵而非泛化。困
惑度——平均每 token 交叉熵的指数——度量模型的有效分支因子，并揭示了为什么拉普拉斯
平滑的三元模型在留出文本上表现很差。插值式 Kneser--Ney 平滑对已观测计数打折，并把
释放出的质量重新分配给低阶延续计数，产生最强的基于计数的模型，却仍无法在语义相关
的 token 之间泛化。由于困惑度依赖词表粒度，每字节比特数提供了一个分词器无关的压缩
率，用于公平的跨模型比较。最后，为了给后续各节的神经语言模型提供输入，我们把 BPE
token 化的语料转换为重叠的定长输入--目标窗口，并留出一段干净的间隔，防止泄漏进验
证划分。

## 习题

1. **稠密存储对比稀疏存储。** 考虑一个词表为 $|\mathcal{V}| = 50{,}000$ 个词 token 的 5-gram 模型。
    1. 条件概率 :eqref:`eq_ngram_mle` 的稠密表包含多少条目？
    1. 若只存储在一万亿 token 语料中观测到的 5-gram、每条目 16 字节，最多需要多少内存？这覆盖了所有可能 5-gram 的几分之几？
    1. :numref:`subsec_markov-models-and-n-grams` 中的词表有 $|\mathcal{V}| = 4{,}316$ 个条目，那里的代码打印了训练文本中不同词三元组的数量。所有可能三元组中有多大比例出现在训练中？留出三元组中又有多大比例出现？(b) 中计算的覆盖率因此是不是"在新文本上查询 5-gram 是否命中表"的良好估计？

1. [code] **平滑常数。** 对一元、二元、三元词模型，在 $\alpha = 10^{k/4}$（$k = -16, -15, \ldots, 2$）这 19 个取值上扫描 :eqref:`eq_laplace_smoothing` 中的 $\alpha$，并把留出困惑度对 $\alpha$ 作对数轴图。
    1. 最优 $\alpha$ 如何随 $n$ 变化？为什么？
    1. 把三个模型各自取最优 $\alpha$ 后按留出困惑度排序。这个排序与 :numref:`subsec_perplexity` 中用 `NGramLM` 默认 $\alpha = 0.01$ 打印的排序有何不同？
   :exlabel:`ex_language-model-smoothing-constant`

1. **偏斜分布下的困惑度。** 一个十符号的训练语料中，某一个符号占 91%，其余九个各占 1%。
    1. 计算从该语料估计的一元模型在同一分布抽出的长测试文本上的困惑度。它与词表大小十相比如何？
    1. :numref:`subsec_perplexity` 的词级一元模型在数千个词类型中做选择。把它的留出困惑度读作等效的等概率选项数，并用 Zipf 定律 :eqref:`eq_zipf_law` 解释为什么这个数远低于 $|\mathcal{V}|$。

    *改编自 Daniel Jurafsky 与 James H. Martin 的
    [Speech and Language Processing](https://web.stanford.edu/~jurafsky/slp3/)，
    第 3 版草稿，习题 3.12。*

1. **重叠窗口。** `d2l.TimeMachine` 为语料中每个可能的起始位置构建一行 `num_steps + 1` 个连续 token。一行的前 `num_steps` 个 token 构成 `X` 的一行，后 `num_steps` 个 token 构成 `Y` 的对应行。前 `num_train` 行用于训练，接下来的 `num_steps` 行被丢弃，其后的 `num_val` 行用于验证（:numref:`subsec_partitioning-seqs`）。取 `num_steps=32`、`num_train=10000`、`num_val=5000`。
    1. 把输入与目标 token 合起来算，训练行触及语料的哪些位置？验证行触及哪些位置？若不丢弃任何行，两者会共同触及多少位置？为什么那会抬高验证分数？
    1. 训练区内部的每个 token 每 epoch 会作为目标出现多少次？
    1. 把约 66,000 token 的整个语料划分成不重叠的 32 token 窗口会得到多少个窗口？在窗口数和覆盖的不同语料位置数上，把这个划分与 10,000 个重叠训练行比较。

1. [code] **跨长度的归一化。** ● `NGramLM` 没有序列结束 token。在一个三符号词表上的短字符串上训练一个 $\alpha = 1$、`vocab_size=3` 的二元 `NGramLM`。用 `prob` 和链式法则 :eqref:`eq_lm_factorization` 分别对所有长度为 2 的序列、以及所有长度为 3 的序列的概率求和。
    1. 两个和各自等于多少？这两个和对"该模型作为一个长度不预先固定的序列分布"意味着什么？
    1. 给词表加一个序列结束 token（使 `vocab_size=4`），并把它追加到训练字符串末尾。一旦序列发出该 token 就视为完整。证明此时所有完整序列的概率之和恰为一。模型的哪个性质排除了永不结束的序列上的概率质量？

    *改编自 Daniel Jurafsky 与 James H. Martin 的
    [Speech and Language Processing](https://web.stanford.edu/~jurafsky/slp3/)，
    第 3 版草稿，习题 3.5。*

1. [code] **见过与未见过三元组。** ● 把从第三个词起的留出位置按"以该位置结尾的词三元组是否在训练中出现过"分成两组。取二元与三元词模型（各用习题 :exref:`ex_language-model-smoothing-constant` 扫描出的最优 $\alpha$），计算每个模型在每组上的平均负对数似然。三元模型在哪一组上更好？Kneser--Ney :eqref:`eq_kneser_ney` 如何利用这一点？

:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/117)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/118)
:end_tab:

:begin_tab:`tensorflow`
[Discussions](https://d2l.discourse.group/t/1049)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/18012)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §8.3]{.kicker}

Language Models, Perplexity, and Bits per Byte<br>**链式法则分解 · n-gram 最大似然 · Zipf 定律 · 困惑度 · 拉普拉斯对比 Kneser–Ney 平滑 · 每字节比特数 · 滑动窗口**
:::
:::

::: {.slide title="统计语言建模的核心问题"}
[动机与链式法则表述]{.kicker}

::: {.cols .vc}
::: {.col}
$$P(x_1, \ldots, x_T) = \prod_{t=1}^T P(x_t \mid x_{<t})$$

- **克服 $10^{30}$ 的序列爆炸：** 在 1,024 token 词表上，长度 10 的序列有 $1024^{10} \approx 10^{30}$ 个，而链式法则把联合密度估计归结为每一步 $t$ 的下一 token 分类。
- **一个分布，两种操作：** 条件分布 $P(x_t \mid x_{<t})$ 既能**给**候选篇章**打分**（例如在 ASR 中区分声学同音短语），也能通过从左到右的祖先采样**生成**新文本。
:::

::: {.col .fig}
@fig:ch08-rnn-lm-scoring-generation
:::
:::
:::

::: {.slide title="马尔可夫截断与 n-gram 最大似然"}
[基于计数的语言模型]{.kicker}

由于完整前缀 $x_{<t}$ 无界增长，**$n$-gram 语言模型**施加 $(n - 1)^\textrm{th}$ 阶马尔可夫近似，并用训练语料计数 $N(\cdot)$ 的经验比值估计每个条件概率：

$$\hat{P}(x_t \mid x_{<t}) \approx \hat{P}(x_t \mid x_{t-n+1}, \ldots, x_{t-1}) = \frac{N(x_{t-n+1}, \ldots, x_t)}{N(x_{t-n+1}, \ldots, x_{t-1})}$$

@!language-model-markov-models-and-counting-3

- **阶数 $n = 1, 2, 3$：** 一元（$n = 1$，零上下文）、二元（$n = 2$，1 个前驱 token）与三元（$n = 3$，2 个前驱 token）。
- **局部短语捕获对比刚性的确定性：** 在 `"the time"` 之后（$N = 87$），词三元模型给 `"traveller"` 赋 $0.54$、给 `"machine"` 赋 $0.31$，然而训练中**全部已观测词对的 $84\%$ 之后只有一个唯一延续**。
:::

::: {.slide title="构建并采样基于计数的 n-gram 模型"}
[从零实现]{.kicker}

`NGramLM` 把每个已观测的 $(n - 1)$ token 上下文映射到其后继的 `Counter`：

@-language-model-markov-models-and-counting-2
:::

::: {.slide title="高阶 n-gram 中的记忆幻觉"}
[定性采样对比真正的泛化]{.kicker}

为了检验看似流畅的样本反映的是泛化还是逐字抄写，`longest_copy` 度量生成词中直接从训练文本抄来的最长连续片段：

@!language-model-sampling-from-n-gram-models

::: {.d2l-note .warn}
**为什么样本观感会误导：** 一元模型吐出不连贯的词堆；二元模型串起局部成立的词对；而三元模型听起来非常像 H. G. Wells——**因为它逐字抄写 7 到 12 个连续词**，每当采样器落到那 $84\%$ 只在训练中有一个延续的词对上时就会如此。
:::
:::

::: {.slide title="稀疏之墙：上下文的指数式增长"}
[计数表的统计瓶颈]{.kicker}

为什么高阶 $n$-gram 在训练文本上坍缩成记忆、在留出文本上失效？*可能的* $n$-gram 数量按 $|\mathcal{V}|^n$ 指数增长，而语料大小只线性增长：

@!language-model-the-sparsity-wall

- **留出文本上灾难性的零计数：** 在《时间机器》最后 $10\%$ 上，$8.4\%$ 的一元（映射为 `<unk>`）、$51.5\%$ 的词二元、以及 **$87.0\%$ 的词三元**从未在训练划分中出现。
- **存储复杂度：** 不分配稠密的 $|\mathcal{V}|^n$ 数组（$4316^3 \approx 8 \times 10^{10}$ 个单元），而是用嵌套哈希表 `self.cont[ctx][token]` 只存训练中真正以非零计数出现的 $n$-gram。
- **零概率坍缩：** 在最大似然估计（$\hat{P} = N(\text{trigram}) / N(\text{bigram})$）下，任何未见的 $n$-gram 都获得概率 $0$，使单独一个新颖词三元组就给整段验证篇章赋予 $\prod_{t=1}^T \hat{P}(x_t \mid x_{<t}) = 0$。
:::

::: {.slide title="自然语言词频中的 Zipf 幂律"}
[自然语言统计]{.kicker}

计数表之所以如此迅速变稀疏，是因为自然语言中的词频极度偏斜，在名次 $i = 1, 2, \ldots, |\mathcal{V}|$ 上服从 **Zipf 幂律**：

::: {.cols .vc}
::: {.col}
@!language-model-word-frequency-and-zipf-s-law-1

- **停用词主导：** 前 10 个词（*the, I, and, of, a, to, was, in, that, my*）都是功能词；第 10 名（`'my'`，$440$）已比第 1 名（`'the'`，$2{,}261$）稀有 $5\times$。
- **对数--对数斜率线性：** 在名次 $10\text{--}1000$ 上拟合得到 Zipf 指数 $s = 1.04 \approx 1$。
:::

::: {.col .fig .narrow}
$$n_i \propto \frac{1}{i^s} \iff \log n_i = -s \log i + c$$

@!language-model-word-frequency-and-zipf-s-law-2
:::
:::
:::

::: {.slide title="从一元到三元的重孤例尾部"}
[Zipf 稀疏性的缩放]{.kicker}

::: {.cols .vc}
::: {.col}
把词一元、二元、三元的“名次—频次”曲线画在同一对数--对数坐标上，就能看出幂律尾部如何随 $n$ 增大而变平、并被孤例（$N = 1$）主导：

- **Zipf 指数变平：** 幂律斜率从 $s = 1.04$（一元）降到 $s = 0.69$（二元）和 $s = 0.47$（三元）。
- **孤例爆炸：** 《时间机器》中**$52\%$ 的不同词**、**$82\%$ 的不同二元组**和**$95\%$ 的不同三元组**在整个语料中只出现*一次*。
- **含义：** 独立估计每个上下文元组，每增加一个 token 的上下文就需要指数级更大的语料。
:::

::: {.col .fig .narrow}
@!language-model-word-frequency-and-zipf-s-law-3
:::
:::
:::

::: {.slide title="困惑度：每 token 的有效分支因子"}
[定量评估指标]{.kicker}

::: {.cols .vc}
::: {.col}
$$\textrm{PPL} = \exp\left(-\frac{1}{T}\sum_{t=1}^T \log P(x_t \mid x_{<t})\right)$$

- **有效分支因子：** 给每个目标 token 赋概率 $1/k$ 得到 $\textrm{PPL} = k$——与每步掷一颗公平 $k$ 面骰子的不确定性相当。
- **校准尺度：** 从 $\textrm{PPL} = 1$（确定性神谕）到 $|\mathcal{V}|$（均匀乱猜），而只要有任何测试 token 获得概率 $0$ 就是 $\infty$。
:::

::: {.col .fig}
@fig:ch08-rnn-perplexity-scale
:::
:::
:::

::: {.slide title="拉普拉斯（add-α）平滑及其失效模式"}
[经典计数平滑]{.kicker}

**Laplace (add-$\alpha$) smoothing** eliminates zero probabilities by adding a pseudocount $\alpha > 0$ to every $n$-gram numerator and $\alpha|\mathcal{V}|$ to the context denominator:

$$\hat{P}_\alpha(x_t \mid x_{t-n+1}, \ldots, x_{t-1}) = \frac{N(x_{t-n+1}, \ldots, x_t) + \alpha}{N(x_{t-n+1}, \ldots, x_{t-1}) + \alpha |\mathcal{V}|}$$

@!language-model-perplexity

- **The fluency-versus-perplexity paradox:** Under Laplace smoothing ($\alpha = 0.01$), the trigram, whose generated samples looked most like Wells, suffers the **worst held-out perplexity ($2{,}481.4$ vs. $753.6$ for the bigram)**.
- **Why Laplace smoothing fails at $n = 3$:** Because $87\%$ of validation trigrams are unseen, Laplace smoothing gives most test positions a near-uniform guess (exactly $1/|\mathcal{V}|$ wherever the two-word context itself is unseen, about half of them), ignoring both general word frequency and the observed bigram context $(x_{t-1})$.
:::

::: {.slide title="插值式 Kneser–Ney：折扣与回退"}
[业界最强的计数平滑]{.kicker}

::: {.cols .vc}
::: {.col}
$$P_{\textrm{KN}}(w \mid u) = \frac{\max(N(u, w) - D,\, 0)}{N(u)} + \frac{D\,S(u)}{N(u)}\,P_{\textrm{KN}}(w \mid u')$$

- **绝对折扣（$D \approx 0.93$）：** 从每个非零计数中减去 $D = c_1 / (c_1 + 2c_2)$ 以纠正孤例的选择偏差，释放出质量 $D\,S(u)/N(u)$。
- **递归插值：** 把释放出的质量分配给回退后缀上下文 $u' = u_{2:}$，直到均匀地板 $1/|\mathcal{V}|$。
- **低阶用延续计数：** 低阶统计有多少*不同前驱*出现在 $w$ 之前（奖励百搭的 `"said"`、压低与上下文绑定的 `"traveller"`）。
:::

::: {.col .fig}
@fig:ch08-rnn-kneser-ney-flow
:::
:::
:::

::: {.slide title="用 Python 实现插值式 Kneser–Ney"}
[从零实现]{.kicker}

`kneser_ney` 推导延续计数、估计 $D_k = c_1 / (c_1 + 2c_2)$ 并展开递归：

@-language-model-kneser-ney-smoothing
:::

::: {.slide title="Kneser–Ney 对比拉普拉斯：已见与未见词"}
[平滑的经验比较]{.kicker}

在上下文 `"the time"` 之后（$N = 87$）以及整个验证划分上，把 Kneser–Ney 与拉普拉斯（$\alpha = 0.01$）作比较，说明了为什么 Kneser–Ney 称霸统计 NLP 二十年：

@!language-model-kneser-ney-smoothing-1

@!language-model-kneser-ney-smoothing-2

- **保住高频 $n$-gram：** 对已见到的 `"traveller"`（$N = 47$），减去 $D \approx 0.93$ 后 $P_{\textrm{KN}} = 0.53 \approx 47/87$，而拉普拉斯把三分之一的概率质量浪费在 $4{,}316 \times 0.01 = 43.16$ 个幽灵计数上（$\hat{P}_\alpha = 0.36$）。
- **区分未见的延续：** 拉普拉斯给未见的 `"was"` 与 `"filby"` 完全相同的概率（$7.7 \times 10^{-5}$），而 Kneser–Ney 给百搭的 `"was"` 的分数比与上下文绑定的 `"filby"` **高 $16\times$**，把留出三元困惑度削减 $8\times$（$2{,}481.4 \to 300.1$）。
:::

::: {.slide title="为什么困惑度无法比较不同的分词器"}
[分词器无关的评估]{.kicker}

::: {.cols .vc}
::: {.col}
$$\textrm{bpb} = \frac{1}{B}\sum_{t=1}^T -\log_2 P(x_t \mid x_{<t}) = \frac{T}{B}\log_2 \textrm{PPL}$$

- **尺度错配：** 困惑度按 token 数 $T$ 归一化，因此字符模型（$\textrm{PPL} \approx 6.4$）、BPE-1024 模型（$\textrm{PPL} \approx 63$）和词模型（$\textrm{PPL} \approx 300$）处在互不兼容的尺度上。
- **每字节比特数（$\textrm{bpb}$）：** 用不变的 UTF-8 字节长度 $B$ 归一化总的以 2 为底惊奇度，量出精确的无损压缩率（$\textrm{bpb}/8$）。
:::

::: {.col .fig}
@fig:ch08-rnn-ppl-vs-bpb
:::
:::
:::

::: {.slide title="以每字节比特数比较字符、BPE 与词"}
[跨粒度基准]{.kicker}

在完全相同的留出文本上评估字符、BPE-1024 与词三种分词下的三元模型（为词模型中的每个 `<unk>` token 加上 $\log_2 27$ 比特/字母来拼出它），三者便落在同一尺度上：

@!language-model-bits-per-byte

- **从 $400\times$ 的困惑度差距到 $0.2$ bpb：** 拉普拉斯困惑度从 $6.4$ 跨到 $2{,}481.4$，而拉普拉斯每字节比特数都在 $2.58\text{--}2.81$ bpb 之内。
- **为何 BPE-1024 胜出（Kneser–Ney $1.90$ bpb）：** 两个 BPE token 覆盖约 $6$ 个字符（字符三元组只覆盖 2 个），却**没有 `<unk>` 拼写惩罚**（后者要花掉词三元组约 $0.6$ bpb）。
:::

::: {.slide title="用于神经训练的滑动输入--目标窗口"}
[序列数据划分]{.kicker}

为了用小批量 SGD 训练 §{sec_rnn}–§{sec_decoding} 的神经语言模型，我们把 BPE 编码的语料 $x_1, x_2, \ldots$ 切成长度为 $T = \texttt{num\_steps}$ 的重叠窗口：

::: {.cols .vc}
::: {.col}
- **对齐的输入与右移一步的目标：** 从下标 $i$ 开始的窗口构成输入行 $\mathbf{X}_{i,:} = (x_i, \ldots, x_{i+T-1})$ 与目标行 $\mathbf{Y}_{i,:} = (x_{i+1}, \ldots, x_{i+T})$。
- **稠密监督（每行 $T$ 个目标）：** 窗口内每一步 $t \in \{1, \ldots, T\}$ 都由前缀 $(x_i, \ldots, x_{i+t-1})$ 预测下一个 token $x_{i+t}$。
- **随机小批量采样：** 把窗口起始下标打乱成形状 `(batch_size, num_steps)` 的小批量，使各次 SGD 更新的梯度去相关。
:::

::: {.col .fig .big}
![](../img/mdl-rnn-partitioning.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="防止窗口之间训练--验证泄漏"}
[数据流水线实现与泄漏防护]{.kicker}

@-language-model-partitioning-sequences-1
:::

::: {.slide title="防止窗口之间训练--验证泄漏（续）"}
[数据流水线实现与泄漏防护]{.kicker}

::: {.cols .vc}
::: {.col}
- **为什么要丢弃 `num_steps` 个边界窗口：** 相邻的长度 $T$ 窗口在 $T - 1$ 个 token 上重叠；跳过 `windows[num_train : num_train + num_steps]` 确保任何验证 token 都不会作为训练目标出现过。
:::

::: {.col .fig}
@fig:ch08-rnn-window-leakage-guard
:::
:::
:::

::: {.slide title="检视 TimeMachine 加载器的小批量"}
[验证张量形状与对齐]{.kicker}

来自 `data.train_dataloader()` 的每个小批量产出两个形状为 `(batch_size, num_steps)` 的整数 ID 张量 `(X, Y)`，其中 `Y` 的每一项都是 `X` 左移一列的结果：

@language-model-partitioning-sequences-3
:::

::: {.slide title="概念检验：平滑、困惑度与泄漏"}
[检验你的理解]{.kicker}

完成这三道关于平滑、每字节比特数与窗口划分的定量问题：

1. **拉普拉斯伪计数的稀释：** 在《时间机器》中，`"the time"` 出现 $N(u) = 87$ 次，其后跟 `"traveller"` 有 $N(u, w) = 47$ 次（$|\mathcal{V}| = 4{,}316$）。计算 $\alpha = 0.01$ 与 $\alpha = 1.0$ 时的拉普拉斯平滑概率 $\hat{P}_\alpha(\textrm{traveller} \mid \textrm{the time})$。为什么 $\alpha = 1.0$ 会坍缩？
2. **从困惑度到每字节比特数：** 一个神经 BPE 语言模型在每 BPE token 平均 $2.80$ 个 UTF-8 字节的文本上取得验证困惑度 $\textrm{PPL} = 64.0$。它的每字节比特数（$\textrm{bpb}$）是多少？算术编码器能把文本压缩到原 UTF-8 字节大小的百分之几？
3. **Kneser–Ney 中的延续计数：** `"Francisco"` 一词在新闻语料中原始频次很高，却几乎只出现在 `"San"` 之后。比较它在 `"ate ___"` 这样未见的二元上下文之后的一元最大似然概率与 Kneser–Ney 一元延续概率。

:::

::: {.slide title="概念检验：平滑、困惑度与泄漏（答案）"}
[检验你的理解]{.kicker}

::: {.d2l-note}
**答案：**

1. **$\alpha = 0.01$：** $(47 + 0.01) / (87 + 43.16) = 47.01 / 130.16 \approx 0.361$。**$\alpha = 1.0$：** $(47 + 1) / (87 + 4316) = 48 / 4403 \approx 0.0109$——$4{,}316$ 个均匀伪计数以 $50\times$ 淹没 $87$ 个真实观测。
2. **$\textrm{bpb} = \log_2(64.0) / 2.80 = 6.00 / 2.80 \approx 2.14\text{ 比特/字节}$**，对应约 $2.14 / 8 \approx 26.8\%$ 的无损压缩率（相对原始字节大小）。
3. **一元最大似然对比延续：** 原始一元最大似然按总出现次数给 `"Francisco"` 高分，而 Kneser–Ney 计数有多少*不同前驱*出现在它之前（$\approx 1$，即 `"San"`），因而在 `"ate"` 之后给它近乎零的概率。
:::
:::

::: {.slide title="小结：语言建模与评估指标"}
[本节要点]{.kicker}

| 模型/指标 | 数学定义 | 核心优势 | 根本局限 |
|---|---|---|---|
| **$n$-gram 最大似然** | $\hat{P}(x_t \mid u) = \frac{N(u, x_t)}{N(u)}$，$\|u\| = n - 1$ | 快速单遍计数；捕捉高频局部短语 | $87\%$ 的留出词三元组 $N = 0 \implies \textrm{PPL} = \infty$ |
| **拉普拉斯（add-$\alpha$）平滑** | $\hat{P}_\alpha(x_t \mid u) = \frac{N(u, x_t) + \alpha}{N(u) + \alpha \lvert\mathcal{V}\rvert}$ | 保证各处 $\hat{P}_\alpha > 0$ | 稀释已见计数；在未见上下文上回退到平坦均匀的 $1/\lvert\mathcal{V}\rvert$ |
| **插值式 Kneser–Ney** | $\frac{\max(N(u,w)-D, 0)}{N(u)} + \frac{D\,S(u)}{N(u)} P_{\textrm{KN}}(w \mid u')$ | 对孤例打折（$D \approx 0.9$）；回退到延续计数 | 把 token 当作离散正交符号（`"cat"` $\perp$ `"feline"`） |
| **困惑度（$\textrm{PPL}$）** | $\exp\bigl(-\frac{1}{T}\sum_{t=1}^T \log P(x_t \mid x_{<t})\bigr)$ | 按长度归一化的每 token 有效分支因子 | 尺度依赖分词器词表大小 $\lvert\mathcal{V}\rvert$ 与粒度 |
| **每字节比特数（$\textrm{bpb}$）** | $\frac{1}{B}\sum_{t=1}^T -\log_2 P(x_t \mid x_{<t}) = \frac{T}{B}\log_2 \textrm{PPL}$ | 分词器无关的无损压缩率（$\textrm{bpb}/8$） | 若分词器含 `<unk>`，需显式的 OOV 拼写惩罚 |
:::
