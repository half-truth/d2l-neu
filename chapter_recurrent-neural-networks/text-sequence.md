# 从文本到 Token
:label:`sec_text-sequence`

本章建模的大多数序列都是文本，这带来 :numref:`sec_sequence` 中合成数值序列所没有
的挑战：神经网络处理的是数字向量，而文本以原始字符串的形式到达。在训练任何语言
模型之前，我们必须决定如何把字符串切分成 *token*（被当作观测 $x_t$ 的原子单
位），以及如何把每个 token 映射到一个数字下标。这个看似平凡的前处理选择影响深
远：它决定了模型嵌入层和输出层的大小、模型读到的每份文档的序列长度，甚至决定了
算术这类任务有多难。把《时间机器》切成单个字符，会迫使模型走过约 170,000 个时间
步；切成整词则需要为约 4,600 个不同词各准备一个输出类别，而且遇到训练中没见过的
任何词仍会失败。正因如此，每个现代语言模型都配有专门的分词器，最好把分词器视为
模型本身不可分割的一部分。

我们先比较字符级与词级分词，它们处在词表大小与序列长度权衡的两端。然后我们下降到
原始字节这一通用基础字母表，并使用*字节对编码*（BPE）直接从数据中学出一个子词词
表——这正是 GPT 系列模型所依赖的方案
:cite:`Sennrich.Haddow.Birch.2015,Radford.Wu.Child.ea.2019`。我们的从零实现只有
几十行 Python，却能逐 token 复现 GPT-2 的生产级分词器。

## 读取数据集

贯穿本章，我们的语料是 H. G. Wells 的
[The Time Machine](http://www.gutenberg.org/ebooks/35)，一部略超 30,000 词的中篇
小说。尽管真实世界的预训练语料动辄上万亿 token，这个数据集足够丰富，能展现自然语
言的统计性质，同时小到可以在数秒内完成分词。下面的 `_download` 方法取回该书并把
原始文本读入单个字符串。

```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

```{.python .input #text-sequence-converting-raw-text-into-sequence-data}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #text-sequence-converting-raw-text-into-sequence-data}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #text-sequence-converting-raw-text-into-sequence-data}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #text-sequence-converting-raw-text-into-sequence-data}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #text-sequence-reading-the-dataset-3}
import collections
import re
import tiktoken
```

```{.python .input #text-sequence-reading-the-dataset-1}
class TimeMachine(d2l.DataModule): #@save
    """The Time Machine dataset."""
    def _download(self):
        fname = d2l.download(d2l.DATA_URL + 'timemachine.txt', self.root,
                             '090b5e7e70c295757f55df93cb0a180b9691891a')
        with open(fname) as f:
            return f.read()

data = TimeMachine()
raw_text = data._download()
raw_text[:60]
```

经典 NLP 流水线对原始文本做激进的归一化——去掉标点、把所有字母转成小写，然后才把
清洗后的字符串切分成 token。这里我们保留一个简单的归一化步骤，供下文字符级与词级
的比较使用，也供后续仍使用那类流水线的小节使用。尽管如此，这种预处理无疑很粗糙：
它丢弃了有信息量的信号（大小写区分 "Bill" 与 "bill"），并把哪些字符重要的脆弱假
设固化下来。相比之下，我们在本节后面构造的字节级分词器完全不需要任何归一化。

```{.python .input #text-sequence-reading-the-dataset-2}
@d2l.add_to_class(TimeMachine)  #@save
def _preprocess(self, text):
    return re.sub('[^A-Za-z]+', ' ', text).lower()

text = data._preprocess(raw_text)
text[:60]
```

## Characters, Words, and Bytes

### Characters and Words

Because a sequence model processes one token per time step, the two most
token 的两种自然选择是单个字符和整词。让我们先考察字符。

```{.python .input #text-sequence-tokenization}
@d2l.add_to_class(TimeMachine)  #@save
def _tokenize(self, text):
    return list(text)

tokens = data._tokenize(text)
','.join(tokens[:30])
```

按空白切分则得到词 token。对每种方案，我们都既统计*不同* token 类型的数量（这决定词表大小），也统计语料中 token 的总数（这决定序列长度）。

```{.python .input #text-sequence-two-ends-of-a-spectrum-1}
words = text.split()
print(f'characters: {len(set(tokens)):>6} distinct, '
      f'{len(tokens):>7} tokens in the corpus')
print(f'words:      {len(set(words)):>6} distinct, '
      f'{len(words):>7} tokens in the corpus')
```

对归一化后的文本做字符级分词只需 27 个符号，永远不会遇到未知字母，却把这部中篇小
说拉长到 170,000 多个时间步，迫使任何长程依赖（例如主语与谓词的一致关系）跨越几十
步。词级分词把同样的文本压缩到约五分之一的 token 数，每个 token 承载的语义内容多
得多。然而即便在这部短篇上，切成词也已经产生数千个不同类型，且词表随语料不断增
长：每个专有名词、每个排印错误和每种屈折变化（"traveller"、"travellers"、
"travelled"）都各占一项，其中多数只出现一两次（:numref:`sec_language-model`）。
更糟的是，任何训练集中不存在的词在测试时都*词表外*（OOV）。:numref:`fig_granularity_spectrum` 图示了这一根本权衡：扩大词表会缩短所得序列，核心设计问题就是在这一谱系上选择在哪里工作。子词分词器让我们能灵活选择这个工作点，本节余下的大部分篇幅都用于构建一个。

![同一权衡曲线上的各种分词粒度：更大的词表用更少的 token 编码同样的文本。字节永远不会落在词表之外；固定的词表则会。字节对编码在两端之间插值。](../img/mdl-rnn-granularity-spectrum.svg)
:label:`fig_granularity_spectrum`

### 从 Token 到下标

在转向子词之前，让我们先补完经典流水线——书中后续若干小节仍在使用它。由于神经网络处理的是整数下标而非字符串，字符与词流水线依赖一个*词表*对象：它按从高到低的频次为每个不同 token 分配下标，并把未见的 token 映射到保留项 `<unk>`。出现次数少于 `min_freq` 的稀有 token 也可以剪掉，以保持词表紧凑，同样回退到 `<unk>`。

```{.python .input #text-sequence-vocabulary-1}
class Vocab:  #@save
    """Vocabulary for text."""
    def __init__(self, tokens=(), min_freq=0, reserved_tokens=()):
        # Flatten a 2D list if needed
        if tokens and isinstance(tokens[0], list):
            tokens = [token for line in tokens for token in line]
        # Count token frequencies
        counter = collections.Counter(tokens)
        self.token_freqs = sorted(counter.items(), key=lambda x: x[1],
                                  reverse=True)
        # The list of unique tokens, ordered by descending frequency.
        # Reserve <unk> at index 0 so vocab[0] is the unknown token.
        self.idx_to_token = ['<unk>'] + list(reserved_tokens) + [
            token for token, freq in self.token_freqs
            if freq >= min_freq and token not in reserved_tokens]
        self.token_to_idx = {token: idx
                             for idx, token in enumerate(self.idx_to_token)}

    def __len__(self):
        return len(self.idx_to_token)

    def __getitem__(self, tokens):
        if not isinstance(tokens, (list, tuple)):
            return self.token_to_idx.get(tokens, self.unk)
        return [self.__getitem__(token) for token in tokens]

    def to_tokens(self, indices):
        if isinstance(indices, (list, tuple)) or getattr(indices, 'ndim', 0):
            return [self.idx_to_token[int(index)] for index in indices]
        return self.idx_to_token[int(indices)]

    @property
    def unk(self):  # Index for the unknown token
        return self.token_to_idx['<unk>']
```

To test `Vocab`, we build a vocabulary over our character `tokens`, map the
first ten characters to integer `indices`, and invert them with
`vocab.to_tokens`.

```{.python .input #text-sequence-vocabulary-2}
vocab = Vocab(tokens)
indices = vocab[tokens[:10]]
print('indices:', indices)
print('tokens:', vocab.to_tokens(indices))
```

The `build` convenience method packages this entire classical
pipeline (preprocessing, tokenizing, and indexing) into a single call that
returns the corpus of integer indices alongside its vocabulary.

```{.python .input #text-sequence-putting-it-all-together}
@d2l.add_to_class(TimeMachine)  #@save
def build(self, raw_text, vocab=None):
    tokens = self._tokenize(self._preprocess(raw_text))
    if vocab is None: vocab = Vocab(tokens)
    corpus = [vocab[token] for token in tokens]
    return corpus, vocab

corpus, vocab = data.build(raw_text)
len(corpus), len(vocab)
```

### Text as Bytes

To interpolate smoothly between characters and words, we first need a base
alphabet capable of representing every possible string. Characters themselves
are surprisingly ill-suited for this role: Unicode defines roughly 150,000
characters across scripts, diacritics, mathematical symbols, and emoji, so a
character-level vocabulary ceases to be small as soon as we step beyond plain
English. Modern tokenizers drop one level lower. Every string stored on a
computer is ultimately represented as a sequence of *bytes* under a character
encoding, almost universally UTF-8. Because a single byte takes one of only
$2^8 = 256$ values, a byte-level base vocabulary contains just 256 symbols and
can *never* encounter an out-of-vocabulary input: any string, in any language,
complete with punctuation, code, or typos, decomposes cleanly into bytes.

UTF-8 achieves this universality through a variable-length encoding that uses
one byte for standard ASCII characters and up to four bytes for less common
scripts and symbols.

```{.python .input #text-sequence-text-as-bytes}
s = 'Hello, naïve café: 你好 🚀'
print(len(s), 'characters,', len(s.encode('utf-8')), 'bytes')
for ch in 'a é 你 🚀'.split():
    print(repr(ch), '->', list(ch.encode('utf-8')))
n_bytes = len(raw_text.encode('utf-8'))
print(f'The novella: {n_bytes} bytes, {n_bytes / len(words):.1f} per word')
```

这一通用字母表的代价是序列长度。我们的中篇小说膨胀到接近 180,000 字节（每词五个
多 token），而且由于像 "é" 这样的带重音字母需要两个字节、汉字三个字节、emoji 四
个字节，原始字节序列会把非英语文本拉得更长。接下来的一切都保留字节的通用性，同时
把序列长度压回可管理的范围。

## 字节对编码

### 合并规则

字节对编码（BPE）最初是一种压缩方案：把最频繁的相邻字节对替换为新符号，然后重复
:cite:`Gage.1994`。:citet:`Sennrich.Haddow.Birch.2015` 把同一规则应用到词内字符
上，为机器翻译获得子词单元；GPT-2 又把它带回原始字节
:cite:`Radford.Wu.Child.ea.2019`。我们构建的正是这个字节级变体。它从 256 个单字
节符号开始，贪婪地扩充词表：每次迭代统计训练语料中所有相邻的 token *对*，把最频
繁的对合并成一个新 token，重复直到词表达到目标大小。由于每次合并恰好把语料缩短它
所替换的出现次数，BPE 充当一种贪婪压缩算法，其学到的词表构成一份语料中最常见、
反复出现的片段的字典。

手工追踪一遍这个算法，它的行为就变得透明。考虑一个仅含五个不同词、共八次出现的
玩具语料：

```
hug pug pun bun hugs hug hug pug
```

原始语料共 32 字节。最频繁的相邻对是 (`u`, `g`)，出现六次（在 "hug"、"pug" 和 "hugs" 中），因此第一次合并引入新 token `ug`。在所有位置替换 `ug` 之后，最频繁的相邻对变成 (`h`, `ug`)，过程继续：

| 步骤 | 最频繁的对 | 次数 | 新 token | 语料长度 |
|:----:|:------------------:|:-----:|:---------:|:-------------:|
| 0    | （从字节开始） |       |           | 32            |
| 1    | `u`, `g`           | 6     | `ug`      | 26            |
| 2    | `h`, `ug`          | 4（并列） | `hug`   | 22            |
| 3    | `hug`, `' '`       | 3（并列） | `'hug '` | 19           |

注意第 2、3 步出现并列：第 2 步中 (`ug`, `' '`) 也出现四次，而第 3 步中 (`' '`, `p`) 与 (`' '`, `hug`) 也各出现三次。按标准约定，我们偏向语料中出现更早的那个对来打破并列。

从这次追踪中直接浮现出两个重要性质。第一，合并是分层组合的：由于 `hug` 由 `h` 与 `ug` 构成，学到的词表在字节字母表上定义了一棵*合并树*（:numref:`fig_merge_tree`），任何未见文本都可以通过重放学到的合并来切分。例如 "hugs" 干净地切成 `hug` 与 `s`，而稀有的 "bun" 仍保留为三个原始字节——任何未被学到的合并触及的子串就直接回退到单个字节。第二，注意第 3 步把词与它的*尾随空格*融合在一起。尾随空格本身无害，但没有什么能阻止后续合并把下一个词的开头也粘上去。在真实语料上，不受约束的 BPE 很容易造出跨多个词的 token——这个缺陷我们很快就会修补。

![玩具语料上前三次合并学到的规则在字节字母表上形成一棵树。新文本复用这棵树："hugs" 变成两个 token，而未见片段回退到字节。](../img/mdl-rnn-merge-tree.svg)
:label:`fig_merge_tree`

### 实现

我们用三段简洁的代码实现 BPE 算法。首先，`BPETokenizer` 类保存分词器的状态：token id 0 到 255 表示原始字节，每个学到的合并获得下一个可用的整数 id，因此 id 同时充当合并的*秩*（id 越小表示合并越早）。字典 `merges` 把每一对被合并的 id 映射到它的新 id，而 `vocab` 把每个 id 映射到对应的字节串。`pattern` 与 `specials` 参数以及 `byte_ids` 在本节后面才会用到，此刻可以忽略。我们还导入 `regex` 包——它是 Python 标准 `re` 模块的扩展，支持预分词所需的 Unicode 字符类（例如表示任意字母的 `\p{L}`）。

```{.python .input #text-sequence-implementation-1}
#@save
import regex

class BPETokenizer:  #@save
    """Byte-level BPE tokenizer trained by iterated most-frequent-pair
    merges.

    Token ids 0..255 are raw bytes; learned merges get ids
    256..vocab_size-1; special tokens sit above those and are never
    produced by BPE itself. `pattern` is an optional pre-tokenization
    regex: text is split into chunks and merges never cross chunk
    boundaries.
    """

    GPT2_PATTERN = (r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+"
                    r"| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+")

    def __init__(self, vocab_size=1024, pattern=None,
                 specials=('<pad>', '<bos>', '<eos>')):
        self.vocab_size, self.pattern = vocab_size, pattern
        self.merges = {}                                  # (id, id) -> new id
        self.vocab = {i: bytes([i]) for i in range(256)}  # id -> bytes
        self.byte_ids = list(range(256))                  # byte value -> id
        self.specials = {s: vocab_size + i for i, s in enumerate(specials)}

    def __len__(self):
        return self.vocab_size + len(self.specials)

    @property
    def pad(self):
        return self.specials['<pad>']

    @property
    def bos(self):
        return self.specials['<bos>']

    @property
    def eos(self):
        return self.specials['<eos>']

    def _chunks(self, text):
        return [text] if self.pattern is None else regex.findall(
            self.pattern, text)
```

Both training and encoding depend on a single core operation: replacing every
occurrence of a target pair of adjacent ids with the id of their merged token.
The helper `_merge` scans left to right, writing `new_id` and advancing by two
whenever `pair` matches, and copying one id otherwise. Consequently, on the
string `aaa`, the pair (`a`, `a`) is replaced once on the left rather than
overlappingly.

```{.python .input #text-sequence-implementation-3}
@d2l.add_to_class(BPETokenizer)  #@save
def _merge(self, ids, pair, new_id):
    """Replace every occurrence of pair in ids by new_id."""
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)  # Merge the pair and skip past it
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out
```

Training repeats the same loop we traced by hand: count all adjacent pairs,
merge the most frequent pair everywhere, and record the resulting rule. Just
as in the trace, ties are broken in favor of whichever pair was seen first—the
exact behavior of Python's `max`. One practical optimization is that identical
text chunks are stored only once, with their pair counts weighted by the
chunk's frequency in the corpus. Before pre-tokenization, the entire corpus is
a single chunk with weight 1; once pre-tokenization breaks text into words, a
common word is processed once instead of thousands of times. Production BPE
trainers go further by updating pair counts incrementally around each merge;
here we simply recount after each step, trading speed for clarity.

```{.python .input #text-sequence-implementation-4}
@d2l.add_to_class(BPETokenizer)  #@save
def train(self, text):
    """Learn vocab_size - 256 merges, most frequent pair first."""
    chunk_freq = collections.Counter(self._chunks(text))
    seqs = [list(chunk.encode('utf-8')) for chunk in chunk_freq]
    for new_id in range(256, self.vocab_size):
        pairs = collections.Counter()
        for seq, w in zip(seqs, chunk_freq.values()):
            for pair in zip(seq, seq[1:]):
                pairs[pair] += w  # A chunk that occurs w times counts w times
        if not pairs:
            break  # nothing left to merge
        pair = max(pairs, key=pairs.get)
        self.merges[pair] = new_id
        self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]
        seqs = [self._merge(seq, pair, new_id) for seq in seqs]
```

Training `BPETokenizer` for three merges (`vocab_size=256 + 3`) on our toy
corpus and inspecting `toy_tok.merges` reproduces the three merge steps from
our hand trace above:

```{.python .input #text-sequence-implementation-2}
toy_tok = BPETokenizer(vocab_size=256 + 3)
toy_tok.train('hug pug pun bun hugs hug hug pug')
for (a, b), new_id in toy_tok.merges.items():
    print(f'{toy_tok.vocab[a]} + {toy_tok.vocab[b]} -> '
          f'{toy_tok.vocab[new_id]}')
```

### Encoding and Decoding

Training produces a merge table. To *encode* new text, we start from its raw
UTF-8 bytes and repeatedly merge the adjacent pair with the lowest merge rank
until no adjacent pair appears in the table. Notice that encoding consults
only the merge ranks—never corpus counts—so it is a pure function of the
learned table: **the tokenizer is completely defined by its merge ranks**.
Applying the lowest-ranked merge first faithfully retraces training, because
each training merge was learned on text where all earlier merges had already
been applied (a property formalized in the exercises). Decoding is simpler
still: every token id maps directly to a byte sequence, so we concatenate the
bytes and decode them as UTF-8, using `errors='replace'` so that any partial
or malformed byte sequence emitted by a generative model degrades gracefully
instead of raising an exception.

```{.python .input #text-sequence-encoding-and-decoding-1}
@d2l.add_to_class(BPETokenizer)  #@save
def _encode_chunk(self, text_bytes):
    ids = [self.byte_ids[b] for b in text_bytes]
    while len(ids) > 1:
        # The lowest-rank merge applicable anywhere in this chunk
        pair = min(zip(ids, ids[1:]),
                   key=lambda p: self.merges.get(p, float('inf')))
        if pair not in self.merges:
            break
        ids = self._merge(ids, pair, self.merges[pair])
    return ids

@d2l.add_to_class(BPETokenizer)  #@save
def encode(self, text, allow_special=False):
    if allow_special and self.specials:
        pat = '(' + '|'.join(regex.escape(s) for s in self.specials) + ')'
        ids = []
        for part in regex.split(pat, text):
            if part in self.specials:
                ids.append(self.specials[part])
            elif part:
                ids.extend(self.encode(part))
        return ids
    return [i for chunk in self._chunks(text)
            for i in self._encode_chunk(chunk.encode('utf-8'))]

@d2l.add_to_class(BPETokenizer)  #@save
def decode(self, ids):
    specials = {i: s.encode('utf-8') for s, i in self.specials.items()}
    data = b''.join(self.vocab[i] if i in self.vocab else specials[i]
                    for i in ids)
    return data.decode('utf-8', errors='replace')
```

在玩具分词器上，编码结果与我们手工追踪一致，解码也能干净地还原原始字符串。

```{.python .input #text-sequence-encoding-and-decoding-2}
print([toy_tok.vocab[i] for i in toy_tok.encode('hugs')])
print([toy_tok.vocab[i] for i in toy_tok.encode('bun')])
toy_tok.decode(toy_tok.encode('hug pug hugs'))
```

### 在《时间机器》上训练

为了看看 BPE 从真实散文中能学到什么，我们在《时间机器》上训练它。由于 token 列表和生成的段落常常超过一页纸的宽度，我们先定义一个小巧的打印辅助函数，把长行整齐折行，供这里以及全书后续使用。

```{.python .input #text-sequence-training-on-the-time-machine-3}
#@save
import textwrap

def print_wrapped(*args, width=76):  #@save
    """Print like `print`, folding each line to the width of a page."""
    for line in ' '.join(str(a) for a in args).split('\n'):
        print(textwrap.fill(line, width, subsequent_indent='    '))
```

我们现在直接在小说未经归一化的原始文本上训练一个 1,024 token 的词表。最早的合并捕获常见的字母对，而最后的合并从 Wells 的散文中组装出整词。不过注意，下面编码样例中有一个 token 是双词复合体 `"Time Traveller "`（连空格一起）——这个产物我们下面再考察。

```{.python .input #text-sequence-training-on-the-time-machine-1}
tok = BPETokenizer(vocab_size=1024)
tok.train(raw_text)
merged_ids = list(tok.merges.values())
print('first:', [tok.vocab[i] for i in merged_ids[:8]])
print('last: ', [tok.vocab[i] for i in merged_ids[-8:]])
ids = tok.encode('The Time Traveller smiled. Are you sure?')
print_wrapped(len(ids), 'tokens:', [tok.vocab[i] for i in ids])
```

扩大词表后序列能缩短多少？由于合并按其学到的确切顺序编号，任何较小的 BPE 词表都是在同一语料上训练的更大词表的*前缀*：只保留 id 严格小于 $|\mathcal{V}|$ 的合并，就精确复现了我们在大小 $|\mathcal{V}|$ 处停止训练所得到的分词器。因此一次训练运行就能让我们扫描从 256 到 4,096 的各种词表大小。下面我们以每 token 字节数度量小说前 10,000 个字符上的压缩率（习题 :exref:`ex_text-sequence-pretok-ablation` 评估留出文本）。

```{.python .input #text-sequence-training-on-the-time-machine-2}
big = BPETokenizer(vocab_size=4096)
big.train(raw_text)
excerpt = raw_text[:10000]
sizes = [256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096]
ratios = []
for v in sizes:
    sub = BPETokenizer(vocab_size=v)  # the first v - 256 merges of big
    sub.merges = {p: i for p, i in big.merges.items() if i < v}
    sub.vocab = {i: b for i, b in big.vocab.items() if i < v}
    ratios.append(len(excerpt.encode('utf-8')) / len(sub.encode(excerpt)))
d2l.plot(sizes, [ratios], 'vocabulary size', 'bytes per token',
         xscale='log')
```

词表每翻一倍，压缩率大约获得恒定的增益，因此每 token 字节数随词表大小近似对数增长。这一缩放直接来自贪婪合并规则：像 `"e "`、`"th"` 和 `"d "` 这样的早期合并各自吞掉数千次出现，而第 4,000 次合并只吞掉寥寥几次。不过我们要小心，不要把这条曲线盲目外推到 50,000 到 200,000 token 的生产级词表。图中上端之所以好看，是因为我们评估的文本正是训练分词器所用的同一段文本，其中 4,096 token 的词表已经记住了《时间机器》特有的词与短语。在通用英语散文上，生产级词表通常达到每 token 四到五字节——大约每词一个 token——我们下面会验证这一点，它们把额外容量用于更稀有的词、源代码，以及（在 `o200k_base` 这样的多语言词表中）其他语言。

### 预分词

复合体 `"Time Traveller "` 绝非孤例。除了真正的词片段，我们不受约束的分词器还累积了几十个横跨词边界的 token：

```{.python .input #text-sequence-pre-tokenization-telling-bpe-where-words-end-1}
crossers = [v.decode('utf-8', 'replace') for i, v in tok.vocab.items()
            if i >= 256 and b' ' in v.strip(b' ')]
print_wrapped(len(crossers), 'tokens cross a word boundary, e.g.',
              crossers[:8])
```

尽管 `"of the "` 这类多词合并有助于压缩训练文本，它们却是脆弱的复合体：它们占用词表槽位去记固定短语，同时又把其组成词的统计证据打散（因为 `"of"` 如今散落在许多不同的 token 中）。因此每个生产级 BPE 分词器都在合并之前插入一个*预分词*阶段。正则表达式先把输入字符串切成块，BPE 严格*在*每个块*之内*训练和应用，使合并永不跨越块边界。GPT-2 的模式 :cite:`Radford.Wu.Child.ea.2019` 存放在 `BPETokenizer.GPT2_PATTERN`，由五个分支组成：

```
's|'t|'re|'ve|'m|'ll|'d        常见英语缩写，单独切出
| ?\p{L}+                      一串字母，连同其前导空格
| ?\p{N}+                      一串数字，连同其前导空格
| ?[^\s\p{L}\p{N}]+            一串标点或其他符号
|\s+(?!\S)|\s+                 其余空白
```

这一模式体现了三条刻意的约定：每个词保留其*前导空格*（`" the"` 而非 `"the "`），使空格随词本身一起移动；字母、数字与标点被切成不同的块，使数字和符号永不粘到词上；常见英语缩写被单独切出成块。

```{.python .input #text-sequence-pre-tokenization-telling-bpe-where-words-end-2}
regex.findall(BPETokenizer.GPT2_PATTERN,
              "The traveller's clock struck 12,345 times.")
```

启用预分词只需把 `pattern` 传给 `BPETokenizer`；:numref:`fig_pretok_pipeline` 展示了从原始文本到 token id 的完整流水线。与不受约束的运行相比，所有横跨边界的复合体都消失了，从而把这些词表槽位让给带前导空格的完整词。最早的合并如今把常见字母接到前导空格上（`" t"`、`" a"`），或把常见字母对连接起来（`"he"`、`"in"`）。

```{.python .input #text-sequence-pre-tokenization-telling-bpe-where-words-end-3}
bpe = BPETokenizer(vocab_size=1024, pattern=BPETokenizer.GPT2_PATTERN)
bpe.train(raw_text)
crossers = [v for i, v in bpe.vocab.items()
            if i >= 256 and b' ' in v.strip(b' ')]
print('boundary-crossing tokens now:', len(crossers))
gained = sorted(set(bpe.vocab.values()) - set(tok.vocab.values()),
                key=lambda v: (-len(v), v))
print_wrapped('longest tokens gained instead:',
              [v.decode('utf-8', 'replace') for v in gained[:6]])
print('first merges:', [bpe.vocab[i] for i in list(bpe.merges.values())[:6]])
```

![预分词在真实句子上的效果。正则先把文本切成块：带前导空格的词、数字串和标点。随后 BPE 在每个块内应用合并，永不跨越块边界。](../img/mdl-rnn-pretokenization-pipeline.svg)
:label:`fig_pretok_pipeline`

## 特殊 Token
:label:`subsec_special-tokens`

训练与服务流水线还需要一小组控制 token，它们承载的是*基础设施*层面的含义而非文本本身：`<pad>` 把较短的序列补齐到共同的批量长度，`<bos>` 标记序列起始，`<eos>` 让模型发出生成结束的信号（:numref:`sec_decoding` 的解码器把它当作停止线索来监听）。我们的 `BPETokenizer` 把这些特殊 id 放在 BPE 范围*之上*——一条刻意的安全不变式，确保普通文本永远不会意外编码成特殊 token。否则，任何包含字面字符 `"<eos>"` 的文档或用户消息都可能把控制信号直接注入模型的输入流，这是*提示注入*的一种经典途径：不可信的用户文本被当成系统指令来解释。因此，除非调用方显式传入 `allow_special=True`，我们的 `encode` 方法会把特殊 token 字符串当作普通字节处理，这与 `tiktoken` 的 `allowed_special` 防护（默认报错）一致。

```{.python .input #text-sequence-special-tokens}
print('as plain text:  ', bpe.encode('<bos>the time machine'))
print('as control code:', bpe.encode('<bos>the time machine',
                                     allow_special=True))
print('pad/bos/eos ids:', bpe.pad, bpe.bos, bpe.eos, '| len:', len(bpe))
```

## 真实世界中的分词器

### 生产级分词器的秩表

包括 GPT 家族以及第 3 版起的 Llama 在内，大多数广泛部署的语言模型都依赖按这些完全相同思路构建的字节级 BPE 分词器，只是训练语料大得多。GPT-2 的分词器 :cite:`Radford.Wu.Child.ea.2019` 被紧凑地存成一张查表：把每个 token 的字节序列映射到其合并秩，再配上预分词正则和特殊 token 登记表；其中没有任何神经网络。（WordPiece 或 Unigram 等其他子词家族还会额外存放文本归一化规则或用于在竞争切分中做选择的 token 概率。）OpenAI 的 `tiktoken` 库直接附带 GPT-2 的秩表。下面我们检视正好横跨单字节与学到的合并之间边界的那些条目——注意 `_mergeable_ranks` 前面的下划线表明它是一个内部属性，其名称可能随库版本变化。

```{.python .input #text-sequence-what-a-production-tokenizer-stores}
enc = tiktoken.get_encoding('gpt2')
print(list(enc._mergeable_ranks.items())[254:260])
print(enc._special_tokens)
```

秩 0 到 255 按某种置换顺序对应各个字节（GPT-2 把可打印 ASCII 字符排在前面），此后从秩 256 起按训练顺序排列学到的合并——与我们 `BPETokenizer` 的布局完全相同。引人注目的是，GPT-2 从 40 GB 网页文本中学到的前四次合并（`" t"`、`" a"`、`"he"` 和 `"in"`）与 `bpe` 从一部十九世纪中篇小说中学到的前四次合并完全一致，反映出最常见英语字符组合的稳定性。

### 验证我们的实现

由于 BPE 分词器完全由其秩表确定，我们可以把 GPT-2 公布的秩表直接载入我们自己的 `BPETokenizer` 编码器。每个秩成为一个 token id，256 个单字节条目定义了字节置换。由于公布的表格只记录每个 token 的最终字节，而不是构成它的父对，我们通过在 token 的字节上重放所有秩更低的合并、直到只剩恰好两部分，来重建每个合并对。下面的重建细节可以略读；关键在于随后的验证单元。

```{.python .input #text-sequence-verifying-our-implementation-1}
@d2l.add_to_class(BPETokenizer)  #@save
@classmethod
def from_tiktoken(cls, name):
    """Load a published bytes->rank table (e.g. 'gpt2') into our encoder."""
    import tiktoken  # lazy: d2l itself does not require tiktoken
    enc = tiktoken.get_encoding(name)
    ranks = enc._mergeable_ranks
    tok = cls(vocab_size=len(ranks), pattern=enc._pat_str, specials=())
    tok.specials = dict(enc._special_tokens)
    tok.vocab = {rank: b for b, rank in ranks.items()}
    tok.byte_ids = [ranks[bytes([b])] for b in range(256)]
    for token, rank in ranks.items():
        if len(token) > 1:  # recover which pair merged into this token
            parts = [bytes([b]) for b in token]
            while len(parts) > 2:
                a, b = min(zip(parts, parts[1:]),
                           key=lambda p: ranks.get(p[0] + p[1],
                                                   float('inf')))
                i = list(zip(parts, parts[1:])).index((a, b))
                parts[i:i + 2] = [a + b]
            tok.merges[ranks[parts[0]], ranks[parts[1]]] = rank
    return tok
```

在一段混合了散文、数字、带重音字符、货币符号和一个 emoji 的测试段落上，我们的编码器与 `tiktoken` 逐 token 一致——本书每次构建时都会自动跑这个断言。

```{.python .input #text-sequence-verifying-our-implementation-2}
ours = BPETokenizer.from_tiktoken('gpt2')
para = ('The Time Traveller (for so it will be convenient to speak of '
        'him) was expounding a recondite matter to us; his pale grey '
        'eyes shone and twinkled. Prices rose 3.5% in 1895, and naïve '
        'café patrons paid £12,345 more! 🚀')
assert ours.encode(para) == enc.encode(para)
print(len(ours.encode(para)), 'tokens, identical to tiktoken')
print([ours.vocab[i].decode('utf-8', 'replace')
       for i in ours.encode(para)[:8]])
```

大型生产级词表能多好地压缩《时间机器》？下面我们把自己的 1,024 token 分词器与 GPT-2 的 50,257 token 词表、以及 GPT-4o 所用约 200,000 token 的 `o200k_base` 词表作比较。

```{.python .input #text-sequence-verifying-our-implementation-3}
rows = [('ours (1k, in-domain)', len(bpe.encode(raw_text)))]
for name in ('gpt2', 'o200k_base'):
    e = tiktoken.get_encoding(name)
    rows.append((f'{name} ({len(e._mergeable_ranks) // 1000}k)',
                 len(e.encode(raw_text))))
for name, n in rows:
    print(f'{name:>22}: {n:>6} tokens, {n_bytes / n:.2f} bytes/token')
```

尽管我们的词表小了 50 到 200 倍，却达到它们压缩率的大约三分之二，因为它专门在这部中篇小说上训练过。与任何统计模型一样，分词器是其训练分布的压缩模型，在与构建语料相似的文本上表现最好。

### 生育率、数字与故障 Token
:label:`subsec_fertility-digits-glitch`

分词器在给定语言中平均每个词花费的 token 数，称为它的*生育率*（fertility）。由于 GPT-2 的分词器主要在英语网页文本上训练，把同一句话译成三种语言会得到截然不同的 token 数：

```{.python .input #text-sequence-fertility-digits-and-glitch-tokens-1}
sentences = {
    'English': 'The time traveller returned after many years.',
    'German': 'Der Zeitreisende kehrte nach vielen Jahren zurück.',
    'Greek': 'Ο ταξιδιώτης του χρόνου επέστρεψε μετά από πολλά χρόνια.'}
for lang, s in sentences.items():
    gpt2, o200k = [len(tiktoken.get_encoding(e).encode(s)) / len(s.split())
                   for e in ('gpt2', 'o200k_base')]
    print(f'{lang:>8}: {gpt2:.2f} (gpt2), {o200k:.2f} (o200k_base) '
          'tokens per word')
```

在 GPT-2 的分词器下，一个希腊语词消耗约七个 token（每个希腊字母占两个 UTF-8 字节，而学到的希腊语合并极少），相比之下英语每词约一个 token。因此，一个 1,024 token 的上下文窗口能装约 900 个英语词，却只能装约 140 个希腊语词，使非英语用户的推断更慢也更贵。相比之下，多语言的 `o200k_base` 词表把希腊语生育率降到每词约两个 token。

数字揭示了细微的分词细节如何重塑模型必须学的东西。GPT-2 在 BPE 恰好发现频繁片段的地方切分数字序列，而较新的分词器在预分词时把数字块限制为三个字符，使切分更统一：

```{.python .input #text-sequence-fertility-digits-and-glitch-tokens-2}
for name in ('gpt2', 'o200k_base'):
    e = tiktoken.get_encoding(name)
    print(f'{name}: 12345678 ->',
          [e.decode([t]) for t in e.encode('12345678')])
```

即便如此，两种切分都不与竖式算术的列对齐——后者从右到左把数字分成个、十、百。在从左到右的三位上限下，`"12345678"` 被切成 `"123"`、`"456"` 和 `"78"`，迫使语言模型在错位的边界之间做进位。这种错配是语言模型算术错误的著名成因之一，也有助于解释为什么插入标准的千位分隔符（`"12,345,678"`）能让数值任务变容易。

最后，一个词表条目只有在模型于训练中见过它时才可靠。早期 GPT-2 与 GPT-3 的词表包含 `" SolidGoldMagikarp"` 这样的 token——一个 Reddit 用户名，它在*分词器*的训练语料中足够频繁而赢得一次专属合并，却在*语言模型*的预训练数据中几乎缺席。这样的*故障 token*（glitch token）依然可以由用户提示触发，尽管其嵌入向量几乎没收到梯度更新；被要求重复它时，早期模型往往给出回避或不相关的词。

```{.python .input #text-sequence-fertility-digits-and-glitch-tokens-3}
enc.encode(' SolidGoldMagikarp')  # one token for an 18-character string
```

## 小结

分词器在原始文本与神经网络消费的整数序列之间架起桥梁。它的词表大小支配着序列长度与
输出层规模这一核心权衡，而固定的词表还会在遇到未见词时失效。字节级 BPE 从 256 个
单字节符号出发，彻底消除了词表外输入，并贪婪地合并最频繁的相邻 token 对，直到达到
目标词表大小。由于编码严格按秩顺序重放学到的合并，仅凭合并表就确定了分词器。实践
中，预分词正则可防止合并跨越词边界，而特殊控制 token 被赋予 BPE 范围之上的 id，使
普通文本无法合成它们。GPT-2 的生产级分词器在更大规模上遵循这套完全相同的构造，我
们的实现逐 token 复现了它；它在不同语言间变化的生育率、切分数字的怪癖以及故障
token，都是其训练数据与合并规则的直接后果。下一节我们将转向对分词器产出的 token
序列建模。

## 习题

1. **按秩编码。** 设一个 `vocab_size=258` 的 `BPETokenizer` 恰好学到两次合并：(`b`, `c`) 得到 id 256，然后是 (`a`, `b`) 得到 id 257。`_encode_chunk` 的*秩规则*总是应用秩最低的可用合并；*最左规则*总是合并最左的、出现在合并表中的相邻对。
    1. 分别按两条规则切分字符串 "abc"。
    1. 给出训练语料中每次 "abc" 在训练结束时的切分结果，并说明哪条规则与它一致。

1. [code] **特殊 token 往返。** :numref:`subsec_special-tokens` 把特殊 token 放在 BPE id 范围之上，使普通文本永远无法产生它们。构造一个 `BPETokenizer`，其 `specials` 在三个默认项之外再加一个文档分隔符 `<sep>`，并在 `raw_text` 上训练它。设 `x` 是两份由 `<sep>` 连接的短文档。
    1. 分别在有、无 `allow_special=True` 的情况下编码 `x` 各一次，检查两个 id 序列都能解码回 `x`。
    1. 把解码后的文本分别在有、无 `allow_special=True` 下重新编码一次。每次重编码复现的是上一小问中的哪一个 id 序列？说明这对"先解码模型输出、再把文本作为输入喂回"的流水线意味着什么。
    1. 当文本中出现了不允许包含的特殊字符串时，`tiktoken` 会报错，而 `encode` 把它当作普通字节。各给出一种两种策略分别更可取的情形。

    *改编自 Andrej Karpathy 的
    [minbpe](https://github.com/karpathy/minbpe/blob/master/exercise.md)，
    第 4 步。*

1. [code] **数字分块。** 用 `tiktoken` 的 `gpt2` 与 `o200k_base` 编码，对加法提示 "1234+5678="、"1234+567=" 和 "567+678=" 及其和 "6912"、"1801" 和 "1245" 分词，写出每个数字的 token 边界。
    1. 在 `o200k_base` 的三位上限下，标注每个数字 token 覆盖的位值（个、十、百、千）。对每个提示，说明两个加数与和的对应位置上的 token 是否覆盖相同的位值。解释当它们不一致时，逐个 token 相加的模型会出什么错。
    1. 提出一条使 token 与位值对齐的预分词规则，并说明它的一项缺点。

1. **故障 token。** :numref:`subsec_fertility-digits-glitch` 把故障 token 归因于一个在分词器训练语料中频繁、但在语言模型语料中稀有的字符串。
    1. 为什么 `BPETokenizer.train` 的合并规则会把这样的字符串变成一个 token 而非若干片段？预分词在确定 token 的范围上起什么作用？
    1. 给定训练好的嵌入表和模型的训练语料，提出一个能标记出故障 token 的检验，并说明两个输入各自贡献了什么。

1. [code] **预分词消融。** ● 把 `raw_text` 切成前 90% 与后 10%。在前一部分上训练两个 4,096 token 的分词器，二者仅模式不同：一个不设模式（如 `big` 的训练方式），另一个使用 `BPETokenizer.GPT2_PATTERN`。
    1. 列出每个分词器学到的最长 20 个 token，并标出跨越多个词的那些。
    1. 度量两者中哪一个对前一部分压缩得更好，并用合并规则解释结果。
    1. 在后 10% 上度量两者的每 token 字节数。哪个分词器在这段留出文本上损失了更大比例的压缩率？哪个压缩得更好？把两个答案与你列出的 token 联系起来。
   :exlabel:`ex_text-sequence-pretok-ablation`

:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/115)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/3857)
:end_tab:

:begin_tab:`tensorflow`
[Discussions](https://d2l.discourse.group/t/3858)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/18011)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §8.2]{.kicker}

From Text to Tokens<br>**字符对比词 · UTF-8 字节 · 字节对编码（BPE） · 合并树 · 正则预分词 · 特殊 token · 生产级分词器**
:::
:::

::: {.slide title="为什么分词是模型不可分割的一部分"}
[动机与核心心智模型]{.kicker}

::: {.cols .vc}
::: {.col}
- **嵌入与输出的参数占用：** $\mathcal{V}$ 中每个 token 都要占用 $\mathbf{E} \in \mathbb{R}^{|\mathcal{V}| \times d}$ 的一行和 $\mathbf{W}_{\textrm{hq}} \in \mathbb{R}^{h \times |\mathcal{V}|}$ 的一列（占我们 §{sec_rnn} RNN 参数的 $89\%$）。
- **有效上下文地平线（$T$）：** 把《时间机器》切成字符会得到 $173{,}428$ 个时间步，迫使主谓一致跨越几十次循环更新。
- **开放词表的鲁棒性：** 切成 $32{,}775$ 个整词（$4{,}579$ 种类型）后，测试时遇到任何未见词（*词表外*，OOV）都会失效；子词 BPE 以零 OOV 插值其间。
:::

::: {.col .fig .big}
@fig:ch08-rnn-tokenizer-impact
:::
:::
:::

::: {.slide title="读入并归一化《时间机器》"}
[语料流水线]{.kicker}

我们的语料是 H. G. Wells 的《时间机器》（约 30,000 词，178,979 个 UTF-8 字节）。经典字符/词流水线会激进地归一化文本，而我们的字节级 BPE 分词器无损地处理 `raw_text`：

@text-sequence-reading-the-dataset-1
:::

::: {.slide title="读入并归一化《时间机器》（续）"}
[语料流水线]{.kicker}

@text-sequence-reading-the-dataset-2

::: {.d2l-note .warn}
**为什么激进的归一化很脆弱：** 去掉非 ASCII 字符并折叠大小写（`re.sub('[^A-Za-z]+', ' ', text).lower()`）会抹掉标点、数字、代码语法以及专有名词的区分（*"Bill"* 对比 *"bill"*）。
:::
:::

::: {.slide title="粒度权衡：字符对比词"}
[谱系的两端]{.kicker}

字符级与词级分词占据词表大小 $|\mathcal{V}|$ 与语料序列长度 $T$ 之间权衡曲线的两个极端：

::: {.cols .vc}
::: {.col}
@!text-sequence-two-ends-of-a-spectrum-1

- **字符（$|\mathcal{V}| = 27$，$T = 173{,}428$）：** 输出层极小且不会遇到未知 ASCII 字母，但序列长了 $5.3\times$，单个 token 几乎不承载语义。
- **词（$|\mathcal{V}| = 4{,}579$，$T = 32{,}775$）：** 序列紧凑、token 语义丰富，但屈折变化（*"traveller"*、*"travellers"*、*"travelled"*）把计数打散，测试中未见的词会落在词表之外（OOV）。
:::

::: {.col .fig}
![](../img/mdl-rnn-granularity-spectrum.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="经典索引：词表与 `<unk>` 回退"}
[经典词与字符词表]{.kicker}

::: {.cols .vc}
::: {.col}
@text-sequence-vocabulary-2

@text-sequence-putting-it-all-together
:::

::: {.col .fig}
@fig:ch08-rnn-vocab-unk

- **`<unk>` 坍缩：** 把每个稀有（`< min_freq`）或未见的词映射到下标 `0 (<unk>)`，会抹掉形态词干，并在评估时引入显式的拼写惩罚（§{sec_language-model}）。
:::
:::
:::

::: {.slide title="UTF-8 字节：通用的 256 符号基础字母表"}
[文本即字节]{.kicker}

::: {.cols .vc}
::: {.col}
@text-sequence-text-as-bytes

- **零 OOV 保证：** 由于一个字节取 $2^8 = 256$ 个值，任何文字、代码或 emoji 的字符串都能无损分解为 ID `0..255`。
- **可变的字节宽度：** UTF-8 对 ASCII 用 1 字节，对拉丁变音/希腊文用 2 字节，对中日韩用 3 字节，对 emoji 用 4 字节（整部小说共 $178{,}979$ 字节）。
:::

::: {.col .fig .narrow}
@fig:ch08-rnn-utf8-bytes
:::
:::
:::

::: {.slide title="字节对编码（BPE）：贪婪合并对"}
[BPE 算法]{.kicker}

::: {.cols .vc}
::: {.col}
- **迭代式贪婪压缩（Sennrich 等，2016）：** 从 256 个单字节 token（`0..255`）开始。每一步统计所有相邻 token 对，把最频繁的对合并成新 token ID（`256, 257, ...`），重复直到达到 $|\mathcal{V}|$。
- **语料长度缩减：** 在所有位置替换出现次数为 $c$ 的对，使训练序列缩短 $c$ 个 token（扣除 `'aaa'` 这类连续片段上的自重叠）。
- **Token ID 即合并秩：** 由于 ID 按顺序分配（`256, 257, ...`），一个 token 的整数 ID 记录了它的合并被学到的确切秩次。
:::

::: {.col .fig .big}
@fig:ch08-rnn-bpe-greedy-loop
:::
:::
:::

::: {.slide title="Hierarchical Merge Trees and Byte Fallback"}
[Subword Generalization]{.kicker}

Because later merges combine tokens created by earlier merges (`'h'` + `'ug'` $\to$ `'hug'`), a trained BPE vocabulary defines a collection of binary **merge trees** rooted at the 256 raw bytes:

::: {.cols .vc}
::: {.col}
@text-sequence-implementation-2

- **Morphological composition:** On unseen or inflected text, `"hugs"` replays merge 1 (`u`+`g` $\to$ `ug`) and merge 2 (`h`+`ug` $\to$ `hug`), segmenting cleanly into stem + suffix `[b'hug', b's']`.
- **Graceful byte fallback:** The rare word `"bun"` shares no learned merges, so it remains three individual byte tokens `[b'b', b'u', b'n']` rather than collapsing to `<unk>`.
:::

::: {.col .fig}
![](../img/mdl-rnn-merge-tree.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="Implementing the Left-to-Right Pair Merge Step"}
[From-Scratch Implementation]{.kicker}

BPE training and encoding share one primitive, `_merge(ids, pair, new_id)`:

@text-sequence-implementation-3

- **Left-to-right non-overlapping semantics:** Whenever `(ids[i], ids[i + 1]) == pair`, we append `new_id` and advance by `i += 2`; thus on `[a, a, a]`, merging `(a, a)` yields `[aa, a]` rather than overlapping pairs.
- **State layout in `BPETokenizer`:** `self.vocab` maps each ID `0..vocab_size-1` to its raw `bytes` sequence (`vocab[new_id] = vocab[pair[0]] + vocab[pair[1]]`), while `self.merges` maps `(id_a, id_b) -> new_id`.
:::

::: {.slide title="Training BPE with Frequency-Weighted Chunks"}
[From-Scratch Implementation]{.kicker}

To train `vocab_size - 256` merges, we tally unique pre-tokenized chunks once via `collections.Counter` and weight each adjacent pair inside a chunk by that chunk's corpus frequency `w`:

@text-sequence-implementation-4

::: {.d2l-note}
**Why Deduplicate Chunks?** Once regex pre-tokenization splits a corpus into word chunks, a frequent word like `" the"` appears thousands of times; weighting pair counts by chunk frequency `w` processes `" the"` once per iteration instead of thousands of times.
:::
:::

::: {.slide title="Encoding New Text Strictly by Merge Rank Order"}
[Encoding & Decoding Mechanics]{.kicker}

@-text-sequence-encoding-and-decoding-1
:::

::: {.slide title="严格按合并秩顺序编码新文本（续）"}
[编码与解码机制]{.kicker}

为了编码任意字节块，`_encode_chunk` 反复合并相邻对中**合并秩最低**（`new_id` 最小）的一对，直到 `self.merges` 中不再存在任何相邻对：

@!text-sequence-encoding-and-decoding-2

- **合并表就是分词器：** 编码从不查阅语料计数——只查阅合并秩。
- **为什么秩顺序是必须的：** 训练时，合并 $r$ 是在所有秩 $< r$ 的合并都*已经*被耗尽后的序列上学到的；先应用最低秩的对，才能忠实重走训练过程。
:::

::: {.slide title="不受约束的 BPE 在 Wells 中篇小说上学到什么"}
[散文上的经验行为]{.kicker}

直接在《时间机器》的原始文本上训练 1,024 token 的 BPE 词表（$1024 - 256 = 768$ 次合并），可以清楚看到从高频双字母组到领域专有词的演进：

@!text-sequence-training-on-the-time-machine-1

- **最早的合并（`256..263`）：** 常见英语字母对与尾随空格结尾（`b'e '`、`b'th'`、`b't '`、`b'in'`、`b'd '`、`b'er'`）。
- **最后的合并（`1016..1023`）：** 词干与带尾随空格的整词（`b'ering '`、`b'door'`、`b'after '`）。
- **注意这个缺陷：** token `[b'Time Traveller ']` 把两个独立的词和一个尾随空格融合进单个词表条目。
:::

::: {.slide title="压缩率随词表大小的对数式缩放"}
[压缩率对比词表容量]{.kicker}

由于 BPE 按训练顺序依次分配 ID，从一次 4,096 token 的训练中只保留 ID $< |\mathcal{V}|$ 的合并，就得到大小为 $|\mathcal{V}|$ 的精确分词器：

::: {.cols .vc}
::: {.col}
- **每翻倍获得对数增益：** 把每 token 的 UTF-8 字节数对 $\log |\mathcal{V}|$ 作图（从 $256 \to 4{,}096$）几乎是一条直线：$|\mathcal{V}|$ 每翻一倍，每 token 约增加 $0.7$–$1$ 字节。
- **边际计数递减：** 第 256 次合并吞掉数千次 `b'e '` 的出现，而第 4,095 次合并只吞掉寥寥几次。
- **域内过拟合的告诫：** 在训练文本上评估会美化大的 $|\mathcal{V}|$，因为 4,096 次合并记住了小说特有的短语。
:::

::: {.col .fig}
@!text-sequence-training-on-the-time-machine-2
:::
:::
:::

::: {.slide title="为什么不受约束的 BPE 会泄漏到词边界之外"}
[预分词的动机]{.kicker}

没有边界约束时，我们 1,024 token 词表的 768 次合并中有 78 次横跨多个词的内部空格：

@!text-sequence-pre-tokenization-telling-bpe-where-words-end-1

- **为什么多词 token 损害泛化：** 花在 `'of the '`、`'in the '`、`'to the '` 上的槽位无法表示内容词，而且 `"of"` 一词会依其后内容不同而散落在几十个互不兼容的 token ID 上。
:::

::: {.slide title="为什么不受约束的 BPE 会泄漏到词边界之外（续）"}
[预分词的动机]{.kicker}

@text-sequence-pre-tokenization-telling-bpe-where-words-end-2

- **GPT-2 的五分支正则（`GPT2_PATTERN`）：** 切出缩写（`'s`、`'ve`、`'ll`），把每个**前导空格**粘到其后的字母串（` ?\p{L}+`）或数字串（` ?\p{N}+`），隔离标点（` ?[^\s\p{L}\p{N}]+`），并把 BPE 合并严格限制在*每个块之内*。
:::

::: {.slide title="生产级 BPE 中的正则预分词流水线"}
[预分词 BPE 的结果]{.kicker}

传入 `pattern=BPETokenizer.GPT2_PATTERN` 会消除所有横跨边界的复合体，并把这些词表槽位重新分给带前导空格的完整词：

::: {.cols .vc}
::: {.col}
@!text-sequence-pre-tokenization-telling-bpe-where-words-end-3

- **零跨界 token：** `len(crossers)` 从 $78 \to 0$，取而代之的是 `' Traveller'`、`' Machine'`、`' Morlocks'` 这样干净的整词 token。
- **前导空格约定：** 最早的合并变成 `b' t'`、`b' a'`、`b'he'`、`b'in'`——把前置空格粘在词首，使解码永远不必用启发式补空格。
:::

::: {.col .fig}
![](../img/mdl-rnn-pretokenization-pipeline.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="特殊控制 token 与提示注入安全"}
[基础设施与安全不变式]{.kicker}

::: {.cols .vc}
::: {.col}
@text-sequence-special-tokens

- **ID 隔离在 BPE 合并之上：** 特殊 token（`<pad>`、`<bos>`、`<eos>`）位于 ID `1024..1026`，因此普通字节合并永远无法合成控制 ID。
- **显式的 `allow_special` 防护：** 默认（`allow_special=False`）下，`"<bos>"` 被编码为 5 个字面 ASCII 字节 `[60, 98, 111, 115, 62]`，阻断对控制 token 的提示注入。
:::

::: {.col .fig}
@fig:ch08-rnn-special-token-safety
:::
:::
:::

::: {.slide title="窥视 GPT-2 的生产级秩表（tiktoken）"}
[生产级验证]{.kicker}

生产级字节级 BPE 分词器（GPT-2/3/4、Llama 3）不存任何神经权重——只有一张字节串 $\to$ 秩的字典、预分词正则和特殊 token 映射：

@!text-sequence-what-a-production-tokenizer-stores

@!text-sequence-verifying-our-implementation-2

- **普适的英语统计：** GPT-2 在 40 GB WebText 上训练出的前四次合并（秩 `256..259` 处的 `b' t'`、`b' a'`、`b'he'`、`b'in'`）与我们在一部 1895 年中篇小说上学到的前四次合并**完全相同**。
- **严格一致：** 把 GPT-2 的 50,257 个秩载入 `BPETokenizer.from_tiktoken('gpt2')`，在散文、小数、变音符号、货币符号和 emoji 上都与 `tiktoken` 逐 token 相符。
:::

::: {.slide title="域内对比通用生产级压缩率"}
[跨分词器与跨语言生育率]{.kicker}

把我们 1,024 token 的小说分词器与 OpenAI 的 50k `gpt2`、200k `o200k_base`（GPT-4o）词表比较，可以凸显域内压缩与跨语言**生育率**（每词 token 数）：

@!text-sequence-verifying-our-implementation-3

@!text-sequence-fertility-digits-and-glitch-tokens-1

- **域内适配：** 我们的 1k 域内 BPE 达到 $2.72$ 字节/token——大约是大 50 倍与 200 倍词表（$4.06$ 与 $4.20$ 字节/token）压缩率的三分之二。
- **多语言生育率税：** 在以英语为中心的 `gpt2` 下，希腊语需要 **$7.33$ token/词**，而英语只需 $1.14$（固定上下文窗口里装的文本少 $6.4\times$，推断成本高 $6.4\times$）；多语言 `o200k_base` 把希腊语生育率压到 $1.89$。
:::

::: {.slide title="陷阱：位值错位与故障 token"}
[实践中的系统陷阱]{.kicker}

子词分词的选择直接解释了两个著名的现代大语言模型行为怪癖：

@text-sequence-fertility-digits-and-glitch-tokens-2

@text-sequence-fertility-digits-and-glitch-tokens-3

- **算术与从左到右的数字分块：** `o200k_base` 把数字串从左到右限制为 3 个字符，把 `"12345678"` 切成 `['123', '456', '78']`——与从右到左的位值（`12,345,678`）错位，迫使进位操作在不一致的 token 边界之间移动。
- **故障 token（`' SolidGoldMagikarp'`）：** 当一个字符串（例如某个高频 Reddit 用户名）在*分词器*的训练抓取中很频繁，却被过滤出*语言模型*的预训练语料时，它会占用单个 token ID（`43453`），而该 ID 的嵌入行 $\mathbf{E}_{43453}$ 在测试时仍是随机初始化。
:::

::: {.slide title="概念检验：BPE 秩顺序、正则与生育率"}
[检验你的理解]{.kicker}

检验你对 BPE 编码机制与生产级预分词的理解：

1. **秩顺序对比最左对：** 设一个 BPE 分词器按顺序学到两次合并：`('b', 'c') -> 256`（秩 256），然后是 `('a', 'b') -> 257`（秩 257）。字符串 `"abc"` 在 (a) 正确的最低秩规则与 (b) 朴素的最左可用对规则下分别如何切分？哪一个与训练结束时的状态一致？
2. **GPT-2 预分词追踪：** 在 BPE 合并运行之前，`BPETokenizer.GPT2_PATTERN` 把句子 `"I've got 1234 cats!"` 切成哪些确切的块？
3. **上下文窗口容量：** 若一个 LLM 有 1,024 token 的上下文窗口并使用 `gpt2` 分词器（英语生育率 $1.14$ token/词，希腊语 $7.33$ token/词），一个上下文窗口大约能装多少英语词、多少希腊语词？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **(a) 最低秩规则：** 先合并 `('b', 'c')`（秩 256 < 257），得到 `['a', 'bc']`（`[97, 256]`），与训练一致（训练中每个 `'bc'` 在统计 `('a', 'b')` 之前就已被合并）。**(b) 最左规则：** 错误地先合并 `('a', 'b')`，得到 `['ab', 'c']`。
2. **六个块：** `['I', "'ve", ' got', ' 1234', ' cats', '!']`（缩写切出，前导空格粘到每个词与数字串，尾随标点隔离）。
3. **约 898 个英语词 对比 约 140 个希腊语词：** 英语 $1024 / 1.14 \approx 898$ 词，希腊语 $1024 / 7.33 \approx 140$ 词——有效上下文长度缩减 $6.4\times$。
:::
:::

::: {.slide title="小结：各分词方案对比"}
[本节要点]{.kicker}

| 分词方案 | 基础字母表 | 词表大小 $|\mathcal{V}|$（《时间机器》） | 序列长度 $T$ | 词表外（OOV）行为 | 主要的架构权衡 |
|---|---|---|---|---|---|
| **字符级** | 归一化 ASCII / Unicode 字符 | $27$（归一化）至 $\sim 150\textrm{k}$（Unicode） | $173{,}428$ | ASCII 上无 OOV；遇到未见 Unicode 文字会失效 | softmax 层极小，但序列长 $5\times$ 且语义弱 |
| **词级** | 空白切分的词类型 | $4{,}579 + \texttt{<unk>}$（随语料无界增长） | $32{,}775$ | 未见词坍缩为 `<unk>` | 序列短，但 softmax 层巨大，OOV 与屈折稀疏严重 |
| **原始 UTF-8 字节** | 单字节 `0..255` | $256$（固定通用） | $178{,}979$ | 任何语言的任何字符串都**零 OOV** | 通用覆盖，但序列长 $5.5\times$（非 ASCII 再添 $2\text{--}4\times$） |
:::

::: {.slide title="小结：各分词方案对比（续）"}
[本节要点]{.kicker}

| 分词方案 | 基础字母表 | 词表大小 $|\mathcal{V}|$（《时间机器》） | 序列长度 $T$ | 词表外（OOV）行为 | 主要的架构权衡 |
|---|---|---|---|---|---|
| **不受约束的 BPE** | UTF-8 字节 + 贪婪对合并 | 选定的超参数（例如 $1{,}024$） | $\sim 62{,}000$ | **零 OOV**（未见的词干回退到字节） | 跨空格过度合并（`'of the '`），打散单词统计 |
| **预分词 BPE（GPT-2 / Llama 3）** | 正则块 + 字节级 BPE + 高位 ID 特殊 token | $1{,}024 + 3$（我们）或 $50\textrm{k}\text{--}200\textrm{k}$（生产级） | $65{,}741$（$2.72$ 字节/token） | **零 OOV** + 防提示注入的特殊 token | 工业标准，兼顾序列压缩、softmax 成本与开放词表 |
:::

