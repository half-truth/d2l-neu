# 去重与去污染
:label:`sec_lm_dedup`

<!-- Rights rule P1 (for maintainers): no cell prints text of our own crawl
extraction (c0, c1, c2). Displayed text is FineWeb's (ODC-By) from the audit
stream and its same-host documents, or benchmark items under their licences;
everything else about the crawl is counts, hashes and ids. -->

:numref:`sec_lm_quality_filtering` 的过滤器一次只判断一页。
它们能分辨一份说明书与一条爱情咒语广告，
却看不出自己刚刚第三次保留了同一份。网页上满是这样的重复。
镜像站整页复制页面，博客转载帖子时多插一段，
购物软件在数千个商品下打印同样的刷卡通知。
在带重复的语料上训练的模型会把那些文本一遍又一遍地读，
而模型经常读到的东西，它就会学着逐字复现。
重复还占用了本可以用新文本更好的算力。
而新文本本可以用得更好。

精确副本容易找：对每篇文档取哈希，再找相等的哈希。
真正要紧的重复却很少是精确的。下面这个单元格打印 FineWeb 输出中
同一音乐博客的两篇帖子，第二篇是第一篇多插了一段，
它们的 SHA-256 哈希毫无共同之处。要抓住这样一对，
我们需要一个相似度度量，而比较所有文档对是做不到的：
这个单元格每对耗时约 8 微秒，
对我们流中的 20,000 篇文档是半小时，对十亿篇则是约 $10^5$
年。

出路要回溯到 Andrei Broder：1997 年，他在 AltaVista 搜索引擎的索引里
寻找近似重复的网页。给每篇文档一个短的*签名*（signature），
使得两个签名在任何一个位置上相同的概率
等于两篇文档的相似度。把签名切成若干段，
用这些段作哈希表的键，相似的文档就会在同一桶里相遇，
而不必与其余文档比较。切的段数设定了一个阈值，
我们可以像调任何分类器那样，在带标签的对上把它调好。
本节构造这个签名，对照其推导检验它并调好它，
然后补上两种文档签名看不到的方法：
否则互不相同的文档之间长跨度共享的部分，
以及换了措辞却说同样事情的文档。
最后落在最要紧的重复上——漏进训练数据的测试题，
以及 :numref:`sec_lm_crawl` 开头那份清单的最后三个阶段。

```{.python .input #dedup-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #dedup-extras}
%%tab pytorch
import collections
import difflib
import gzip
import hashlib
import io
import itertools
import json
import os
import pathlib
import re
import resource
import sys
import textwrap
import time
import unicodedata
import pandas as pd
from datasketch import MinHash, MinHashLSH
from scipy import stats
```

本 notebook 的一切都在 CPU 上以四个工作进程运行，几分钟、约 7 GiB 内存。
两个输入曾在 GPU 上制作一次，从已注册的文件读取：
改写过的测试题由 Qwen3.5-4B 写出，
测试题与 FineWeb 文档窗口的向量由 Qwen3-Embedding-0.6B 制作。
带标签的对、我们爬取的决定、清单与本节数字也都注册在案，
以便读者运行的结果与我们的可比。
把 `D2L_RERUN` 设为 `ARTIFACTS` 里的名字会以新名字重新生成那些文件。
`dedup-plants` 与 `dedup-emb` 需要 GPU，且 `dedup-plants` 单独运行，
或与 `dedup-pairs` 一起运行，
因为检测器在生成它们的单元格之前就读取 plants。
最后一个单元格把本次运行算出的结果与注册的结果对比。

```{.python .input #dedup-config}
%%tab pytorch
K = 128            # MinHash rows per signature
TAU = 0.8          # a pair is a near-duplicate when its Jaccard is >= TAU
R_GRID = (4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16)  # rows; b = K // r
SEEDS = (0, 1, 2)  # hash seeds 0xD2 + s (seed 0 is the specification's)
N_GRAM = 13        # word n-grams of the decontamination index (GPT-3)
N_WORKERS = min(4, os.cpu_count())  # each spawned worker imports d2l
PARAPHRASER = 'Qwen/Qwen3.5-4B'      # writes the paraphrased plants (GPU)
EMBEDDER = 'Qwen/Qwen3-Embedding-0.6B'
GPU = torch.cuda.is_available()
ARTIFACTS = {  # name: (registered key, file a regeneration writes)
    'dedup-plants': ('lm-contam-plant-v1', 'lm-contam-plant-v1.jsonl'),
    'dedup-pairs': ('lm-dedup-pairs-v1', 'lm-dedup-pairs-v1.jsonl.gz'),
    'dedup-emb': ('lm-data-dedup-emb-v1', 'lm-data-dedup-emb-v1.npz'),
    'dedup-results': ('lm-data-dedup-results-v1',
                      'lm-data-dedup-results-v1.json'),
    'dedup-c2': ('lm-c2-docs-v1', 'lm-c2-docs-v1.jsonl.gz'),
    'dedup-manifest': ('lm-corpus-manifest-v1', 'lm-corpus-manifest-v1.json')}
RERUN = d2l.lm_rerun(ARTIFACTS)
assert GPU or not ({'dedup-plants', 'dedup-emb'} & RERUN), (
    'these regenerations need a GPU')
# The plants are written by a run of their own, with the pairs at most (the
# detectors read them before the cell that makes them); register, then the
# rest. A regeneration run compares only with what is registered already.
assert 'dedup-plants' not in RERUN or RERUN <= {'dedup-plants',
                                                'dedup-pairs'}, (
    'regenerate dedup-plants (and dedup-pairs) first, then register them')
PLANTS_PENDING = 'dedup-plants' in RERUN
R, TIMES, MEM = {}, {}, {}  # results (compared at the end); wall clocks
# and memory sizes (depend on the machine and Python: never compared)
ATTRIBUTION = ('Text: FineWeb, HuggingFaceFW/fineweb, CC-MAIN-2025-05 '
               '(ODC-By 1.0)')


def say(*args, sep=' '):
    """print, each line wrapped to the page's 100 columns."""
    print('\n'.join(l if len(l) <= 100 else textwrap.fill(
        l, 100, subsequent_indent='    ', break_long_words=False,
        break_on_hyphens=False) for l in sep.join(map(str, args)).split('\n')))


say(f'K={K}, TAU={TAU}, seeds {[hex(0xD2 + s) for s in SEEDS]}, '
    f'workers {N_WORKERS}, GPU={GPU}, regenerating: '
    f'{", ".join(sorted(RERUN)) or "none"}')
```

没有一个注册文件存放我们爬取的文本。带标签的对以文档 id 与编辑参数存储，
读取它们的单元格从 FineWeb 的流重建每对的两个文本。
植入的测试集按其许可证存放基准题、FineWeb id 与字符偏移，
每个改写都存其提示的哈希与模型的版本。
向量只针对 FineWeb 文本与基准题。
我们爬取的决定与清单则是 id、原因码、
计数与哈希。

<!-- Registered (run step, 2026-11-21): the six keys of the `#@save` block below. The section also reads `lm-data-audit-stream-v1` (with the host_pair rows), `lm-data-emb-qwen3emb-v1`, `lm-c1-docs-v1` and `lm-data-quality-results-v1` (20.2), `lm-c0-docs-v1` and `lm-data-crawl-results-v1` (20.1), and the reference tokenizer `lm-r2-tokenizer-v1` (20.6); GSM8K and ARC-Challenge through chapter 18's keys, MMLU through chapter 18's loader. -->

```{.python .input #dedup-data-hub}
%%tab pytorch
#@save
d2l.DATA_HUB['lm-contam-plant-v1'] = (  # 100 GSM8K, ARC-Challenge and
    # MMLU test items each, verbatim, reformatted and paraphrased by
    # Qwen3.5-4B, with FineWeb ids and offsets (20.3); MIT, CC BY-SA 4.0
    d2l.LM_DATA_URL + 'lm-contam-plant-v1.jsonl',
    '54e171c603a7133729715881267efb4e2f35a503')
d2l.DATA_HUB['lm-dedup-pairs-v1'] = (  # 12,000 labelled pairs as ids and
    # edit parameters, no text (20.3)
    d2l.LM_DATA_URL + 'lm-dedup-pairs-v1.jsonl.gz',
    '366ff9d4242d86faffa6796c1af130cb022c8860')
d2l.DATA_HUB['lm-data-dedup-emb-v1'] = (  # Qwen3-Embedding vectors of the
    # benchmark items and of 128-word windows of FineWeb documents (20.3)
    d2l.LM_DATA_URL + 'lm-data-dedup-emb-v1.npz',
    'a1d73933ad4fa3a34b53427802c003962d2c0532')
d2l.DATA_HUB['lm-c2-docs-v1'] = (  # keep or drop, stage and reason for
    # every c0 document, no text (20.3)
    d2l.LM_DATA_URL + 'lm-c2-docs-v1.jsonl.gz',
    '9bb87a9e2572038a42f64fcd921ab8661f26b0d4')
d2l.DATA_HUB['lm-corpus-manifest-v1'] = (  # the nine-stage manifest of
    # lm-corpus-v1 (20.3)
    d2l.LM_DATA_URL + 'lm-corpus-manifest-v1.json',
    '4c2ff314b12af6863aadf776801939e2853637e2')
d2l.DATA_HUB['lm-data-dedup-results-v1'] = (  # 20.3's numbers
    d2l.LM_DATA_URL + 'lm-data-dedup-results-v1.json',
    '90e8d6b236630aad59762b8d13824acf35492f5d')

DEDUP_KEYS = tuple(key for key, _ in ARTIFACTS.values())
UPSTREAM = ('lm-data-audit-stream-v1', 'lm-data-emb-qwen3emb-v1',
            'lm-c1-docs-v1', 'lm-data-quality-results-v1', 'lm-c0-docs-v1',
            'lm-data-crawl-results-v1', 'lm-r2-tokenizer-v1', 'gsm8k-test',
            'arc-challenge-test')
for name, keys in (('this section', DEDUP_KEYS), ('upstream', UPSTREAM)):
    say(f'{name}: registered', ', '.join(
        k for k in keys if k in d2l.DATA_HUB) or 'none', '| pending:',
        ', '.join(k for k in keys if k not in d2l.DATA_HUB) or 'none')
say('MMLU test:', d2l.EVAL_TASKS['mmlu'].dataset,
    d2l.EVAL_TASKS['mmlu'].revision[:8], '(chapter 18 loader)')
```

开头的单元格读取 :numref:`sec_lm_quality_filtering` 审计流的 20,000 篇文档，
另有 6,000 篇，来自 1,500 个主机各四页，
以便同一站点的页面可以相互比较。
它找出最相似但并不相同的一对同主机页面，打印它们不同的行，
然后对 1,000 篇文档计时两两的精确比较。
计时两两的精确比较。

```{.python .input #dedup-opening}
%%tab pytorch
STREAM = pd.read_parquet(d2l.lm_artifact('lm-data-audit-stream-v1'))
SLICE = STREAM[STREAM.role.isin(['stream', 'host_pair'])].reset_index(
    drop=True)
SLICE['host'] = [d2l._url_host(u) for u in SLICE.url]
STREAM_S = SLICE[SLICE.role == 'stream'].reset_index(drop=True)
TEXT = dict(zip(SLICE.id, SLICE.text))
HOSTS = SLICE[SLICE.role == 'host_pair'].groupby('host').id.apply(list)
HOST_PAIRS = [p for ids in HOSTS for p in itertools.combinations(ids, 2)]
say(f'slice: {len(STREAM_S):,} stream documents and '
    f'{(SLICE.role == "host_pair").sum():,} same-host documents '
    f'({len(HOSTS):,} hosts, {len(HOST_PAIRS):,} same-host pairs)')

host_sets = {i: set(d2l.shingles(TEXT[i]))
             for i in SLICE.id[SLICE.role == 'host_pair']}
J_host = np.array([d2l.jaccard_exact(host_sets[a], host_sets[b])
                   for a, b in HOST_PAIRS])
top = int(np.argmax(np.where(J_host < 1.0, J_host, -1.0)))
a, b = HOST_PAIRS[top]  # the most similar same-host pair that is not equal
same_hash = (hashlib.sha256(TEXT[a].encode()).digest()
             == hashlib.sha256(TEXT[b].encode()).digest())
host_of = dict(zip(SLICE.id, SLICE.host))
small, large = sorted((host_sets[a], host_sets[b]), key=len)
say(f'\nmost similar same-host pair below J = 1: {host_of[a]}, '
    f'J = {J_host[top]:.3f}, containment of the smaller '
    f'{d2l.containment(small, large):.3f}, '
    f'{len(TEXT[a].split()):,} and {len(TEXT[b].split()):,} words, '
    f'SHA-256 equal: {same_hash}')
diff = [line for line in difflib.unified_diff(
    TEXT[a].split('\n'), TEXT[b].split('\n'), lineterm='', n=0)
        if line[:1] in '+-' and line[:3] not in ('---', '+++')]
for line in diff[:6]:  # the lines in which the two pages differ
    say('  ' + (line if len(line) <= 96 else line[:95] + '…'))
say(ATTRIBUTION)

sets = [set(d2l.shingles(t)) for t in STREAM_S.text[:1000]]
t0 = time.perf_counter()
for i in range(len(sets)):
    for j in range(i + 1, len(sets)):
        d2l.jaccard_exact(sets[i], sets[j])
TIMES['all_pairs_1000'] = time.perf_counter() - t0
per_pair = TIMES['all_pairs_1000'] / (1000 * 999 / 2)
say(f'\nexact Jaccard of all pairs of 1,000 documents: measured '
    f'{TIMES["all_pairs_1000"]:.1f} s ({1e6 * per_pair:.1f} µs per pair);'
    ' extrapolated (quadratic):')
for n in (20_000, 10**9):
    sec = n * (n - 1) / 2 * per_pair
    say(f'  {n:>13,} documents: {sec:.3g} s = {sec / 3600:.3g} hours = '
        f'{sec / 3.156e7:.3g} years')
R['opening'] = dict(pair=[a, b], J=J_host[top], n_hosts=len(HOSTS),
                    n_host_pairs=len(HOST_PAIRS), same_sha256=same_hash)
del host_sets, sets
```

两页分别长 193 与 268 个词，唯一的差别是较长那一页
多出的关于 Bandcamp 上两张 EP 的一段。哈希不同，
精确方法就把它们当两篇文档。
:numref:`subsec_lm_dedup_jaccard` 的相似度 $J$ 把它们放在 0.70，
低于我们将用的 0.8 的阈值，而较短那一页被较长一页包含的比例是 1.00。
哪个数描述“重复”是本节的第一个决定。
计时间是第二个事实。在流里 20,000 篇文档上半小时的二次方法，
放到 $10^9$ 篇文档上约需 $10^5$ 年，
再多的硬件也补不上这么大的差距。
这个方法必须避开比较，而不是比较得更快。

## 精确重复
:label:`subsec_lm_dedup_exact`

文档哈希能找出副本。我们用 SHA-256 对每篇文档的 NFC 文本取哈希，
保留每个哈希的第一篇文档。NFC 在这里和在 :numref:`sec_lm_crawl` 中一样要紧：
同一个“é”写成一个码点还是两个，产生的字节就不同，
字节不同哈希就不同。两篇不同文本在 SHA-256 下碰撞不是实际顾虑，
因此哈希相同即文本相同。
哈希相同即文本相同。

同样的思想用于行，就能找出共享部分。对至少五个词以上的每一行取哈希，
统计包含它的文档数。一行出现在许多文档里，几乎总是样板文字：
cookie 提示、导航条，博客或购物软件在每个帖子下打印的文字。
这样的行是跨度问题而非文档问题。
携带它的文档彼此不同，为除掉一句话而删掉它们会连内容一起扔掉。
C4 在跨度层面处理了这个问题，
丢弃语料库中出现不止一次的三句跨度中的其余两份
:cite:`raffel2020exploring`。

有一个陷阱值得放在这里，因为它容易犯而且难以察觉。
去重必须先于训练与验证数据的切分。
切分之后，同一页的副本会落进两侧，
验证损失就部分变成了对模型记忆训练集程度的度量。

```{.python .input #dedup-exact}
%%tab pytorch
def nfc_sha256(text):
    return hashlib.sha256(unicodedata.normalize('NFC', text).encode(
        'utf-8')).hexdigest()

def paragraphs(text, min_words=5):
    """The distinct lines of a document with at least min_words words."""
    return {p.strip() for p in text.split('\n')
            if len(p.split()) >= min_words}

C0 = d2l.c0_documents()
with gzip.open(d2l.lm_artifact('lm-c1-docs-v1'), 'rt') as f:
    FLAGS = {r['id']: r for r in map(json.loads, f)}
C1 = [d for d in C0 if not FLAGS[d.id]['codes']]
for name, texts in (('slice', SLICE.text.tolist()),
                    ('c1', [d.text for d in C1])):
    h = collections.Counter(map(nfc_sha256, texts))
    para = collections.Counter(p for t in texts for p in paragraphs(t))
    shared = {p for p, c in para.items() if c > 1}
    docs = sum(bool(paragraphs(t) & shared) for t in texts)
    R.setdefault('exact', {})[name] = dict(
        docs=len(texts), distinct=len(h), copies=len(texts) - len(h),
        paragraphs=len(para), shared_paragraphs=len(shared),
        docs_with_shared=docs)
    say(f'{name}: {len(texts):,} documents, {len(h):,} distinct NFC '
        f'hashes ({len(texts) - len(h):,} exact copies); {len(shared):,} '
        f'of {len(para):,} distinct paragraphs occur in more than one '
        f'document, and {docs:,} documents contain one')

# five paragraphs shared by different slice documents (by count, ties by
# the paragraph's hash), each with the two documents of lowest id
by_para = collections.defaultdict(list)
for i, t in sorted(TEXT.items()):
    for p in paragraphs(t):
        by_para[p].append(i)
common = sorted((p for p, ids in by_para.items() if len(ids) > 1),
                key=lambda p: (-len(by_para[p]), nfc_sha256(p)))[:5]
say()
for p in common:
    ids = by_para[p]
    say(f'{len(ids):>4} documents, e.g. {ids[0][10:18]}… and '
        f'{ids[1][10:18]}…: {p[:100]!r}')
say(ATTRIBUTION)
R['exact']['common'] = [len(by_para[p]) for p in common]
```

FineWeb 的输出里一个精确副本也没有：26,000 篇文档，26,000 个互不相同的哈希。
然而有 1,482 行出现在不止一篇文档里，
1,742 篇文档（约十五分之一）至少含其中一行。
最高频的是 36 篇文档里的安全刷卡通知，
其次是购物软件在商品下打印的提示，以及 WordPress 的
“Your email address will not be published”。我们爬取后经规则筛选的 c1，
在 1,032 篇文档里有 12 个精确副本。它尚未被去重，
而 FineWeb 在我们抽取流之前就已在自己的转储里去除了副本。

## MinHash 与分带
:label:`subsec_lm_dedup_minhash_banding`

精确哈希只回答一个问题：相等与否。它不能“有点相等”：
改一个字符，两个摘要就毫无共同之处。近似重复需要一个相似度，
以及一种无需开头单元格计时那种两两比较、就能找到相似对的办法。
下面三个小节构造它。
我们把相似度定义为两组词序列的重叠，
证明每篇文档 128 个数的签名可估计它，
再把签名切成若干带，作为哈希键，
使相似文档在桶里相遇、不相似的几乎从不。

### 相似度作为集合重叠
:label:`subsec_lm_dedup_jaccard`

文档经*shingling*变成集合：它的 *shingles* 是它的
连续 $n$ 个词的片段。FineWeb 用 $n = 5$
:cite:`Penedo.Kydlicek.BenAllal.ea.2024`，我们也一样。
对两篇文档的 shingle 集合 $A$ 与 $B$，Broder 定义了两个重叠度量，

$$
J(A, B) = \frac{|A \cap B|}{|A \cup B|}, \qquad
C(A, B) = \frac{|A \cap B|}{|A|}.
$$

*resemblance*（相似度）或 Jaccard 相似度 $J$ 是对称的，
只有集合相等时才等于 1。$A$ 在 $B$ 中的 *containment*（包含度）$C$
问的是 $A$ 有多少能在 $B$ 里找到。开头的对是两者分歧的情形。
当 $A$ 包含于 $B$ 时，包含度为 1，相似度为 $|A|/|B|$，
于是被截成一半长度的页面按 $C$ 是完美匹配、按 $J$ 却是糟糕的匹配。
FineWeb 与本节都用 $J$。因此截断副本只有当大部分页面幸存时才算重复——
这是个选择，
应当把它认作一个选择。在 :numref:`sec_anchor` 里见过框的交并比的读者
已认得 $J$，只是把 shingle 计数换成了像素面积。
只是把 shingle 计数换成了像素面积。

代码遵循一份固定规范，使两个实现可以逐位比较。
文本规范化为 NFC 并转小写，一个词是正则表达式 `\w+` 的一个匹配。
少于五个词的文档没有 shingle，
也就没有签名，永远匹配不上任何东西。
Shingle 用 blake2b 取哈希，绝不用 Python 内置的 `hash`——
它每个进程重新加盐：建立在其上的签名会从一次运行变到下一次，
所有由它们算出的清单哈希也是。

```{.python .input #dedup-shingle-def}
%%tab pytorch
#@save
def shingles(text, n=5):
    """The word n-grams of text as strings (the MinHash specification):
    NFC, lowercase, the regex \\w+ tokens, n consecutive tokens joined by
    one space. Empty if text has fewer than n words."""
    import unicodedata
    import regex
    words = regex.findall(r'\w+', unicodedata.normalize('NFC', text).lower())
    return [' '.join(words[i:i + n]) for i in range(len(words) - n + 1)]

#@save
def jaccard_exact(a, b):
    """The resemblance |A & B| / |A | B| of two shingle collections taken
    as sets; 0 if both are empty."""
    a = a if isinstance(a, (set, frozenset)) else set(a)
    b = b if isinstance(b, (set, frozenset)) else set(b)
    inter = len(a & b)
    union = len(a) + len(b) - inter
    return inter / union if union else 0.0

#@save
def containment(a, b):
    """The containment |A & B| / |A| of A in B (Broder); 0 if A is empty."""
    a = a if isinstance(a, (set, frozenset)) else set(a)
    b = b if isinstance(b, (set, frozenset)) else set(b)
    return len(a & b) / len(a) if a else 0.0
```

网页彼此有多相似？这个单元格对全部 26,000 篇文档做 shingle，
并计算 5,000 个随机对与 5,000 个同主机页对的精确 $J$。
与 5,000 个同主机页对的精确 $J$。

```{.python .input #dedup-jaccard-hist}
%%tab pytorch
t0 = time.perf_counter()
SH = {i: set(d2l.shingles(t)) for i, t in TEXT.items()}
TIMES['shingle_slice'] = time.perf_counter() - t0
sizes = np.array([len(s) for s in SH.values()])
mem = sum(sys.getsizeof(s) + sum(map(sys.getsizeof, s)) for s in SH.values())
say(f'{len(SH):,} documents: shingles per document median '
    f'{np.median(sizes):,.0f}, 90th percentile '
    f'{np.percentile(sizes, 90):,.0f}; all shingle sets take '
    f'{mem / 2**30:.2f} GiB as Python sets, signatures of {K} rows '
    f'{len(SH) * K * 8 / 2**20:.0f} MiB')
rng = np.random.default_rng(0)
ids = STREAM_S.id.to_numpy()
rand = [tuple(ids[rng.choice(len(ids), 2, replace=False)])
        for _ in range(5000)]
host = [HOST_PAIRS[i] for i in rng.choice(len(HOST_PAIRS), 5000,
                                          replace=False)]
J_rand, J_same = (np.array([d2l.jaccard_exact(SH[x], SH[y]) for x, y in ps])
                  for ps in (rand, host))
edges = np.linspace(0, 1, 51)
counts = [np.histogram(j, edges)[0].astype(float) for j in (J_rand, J_same)]
for c in counts:
    c[c == 0] = np.nan  # empty bins are left out on the log scale
d2l.plot((edges[:-1] + edges[1:]) / 2, counts, 'exact Jaccard of the pair',
         'pairs', legend=['random pairs', 'same-host pairs'], yscale='log',
         xlim=[0, 1], fmts=('o-', 's--'), figsize=(4.5, 3))
for name, j in (('random', J_rand), ('same-host', J_same)):
    say(f'{name:>9} pairs: median J {np.median(j):.3f}, 99th percentile '
        f'{np.percentile(j, 99):.3f}, J >= {TAU}: {np.sum(j >= TAU)}')
MEM['shingle_sets'] = mem
R['jaccard'] = dict(median_shingles=np.median(sizes),
                    random=np.percentile(J_rand, [50, 90, 99]).tolist(),
                    same_host=np.percentile(J_same, [50, 90, 99]).tolist(),
                    random_dup=int(np.sum(J_rand >= TAU)),
                    same_host_dup=int(np.sum(J_same >= TAU)))
del SH  # 1.8 GiB: the signatures below replace the sets
```

一篇文档的中位数是 360 个 shingle，所有 shingle 集合合计作为 Python 集合占 1.76 GiB；
128 个数的签名只要 25 MiB，约小七十倍。
两个随机页面在直到 99 分位的地方都不共享任何五词序列。
同一站点的页面因模板共享更多，图在对数尺度上显示其尾部，
但即使它们的 99 分位也只有 0.32，
两个样本里都没有对达到 0.8。这正是这个方法要利用的形状。
几乎每一对都远低于阈值，
值得省下的工作就是别去看这些对。

### MinHash
:label:`subsec_lm_dedup_minhash`

从一个跑不起来的思想实验开始。把所有可能的 shingle 排成一个随机序 $\pi$，
令 $h_\pi(A)$ 是 $A$ 在这个序里排在最前的 shingle，
即 $A$ 在 $\pi$ 下的*最小值*。
我们可以算出。

**命题.** *对均匀随机的序 $\pi$ 与非空集合 $A$、$B$，
$\Pr[h_\pi(A) = h_\pi(B)] = J(A, B)$。*

**证明.** 令 $x^*$ 为 $A \cup B$ 中在 $\pi$ 下排在最前的元素。
序是均匀的，并集的每个元素同样可能成为 $x^*$，
子集落中 $x^*$ 的概率即子集大小除以并集大小，
这正如 :numref:`sec_prob` 中任何均匀选择。
若 $x^*$ 落在 $A \cap B$，它就是两个集合的最小值，
两个值一致。若 $x^*$ 落在 $A$ 而不落在 $B$，它是 $A$ 的最小值，
而 $B$ 的最小值更靠后，于是值不同，
角色对调时同样如此。因此两个值一致当且仅当
$x^* \in A \cap B$，其概率为 $|A \cap B| / |A \cup B|$。
$\blacksquare$

一个序给出一次成功概率为 $J$ 的抛硬币。*MinHash 签名*
用 $k$ 个独立序重复这个实验，存下 $k$ 个最小值。
两个签名一致的位置占比估计 $J$，
而一致位置数是 $k$ 次试验的二项计数（:numref:`sec_prob`），
估计无偏，方差可以写下来：
方差可以写下来：

$$
\hat J = \frac{1}{k}\sum_{i=1}^{k}
\mathbf{1}\bigl[h_{\pi_i}(A) = h_{\pi_i}(B)\bigr],
\qquad
\mathbb{E}[\hat J] = J,
\qquad
\operatorname{Var}[\hat J] = \frac{J(1 - J)}{k}.
$$
:eqlabel:`eq_lm_dedup_minhash`

签名不依赖什么，这才是惊人之处。
它无论文档有 50 还是 50,000 个 shingle 都是 $k$ 个数，
两个签名甚至不必看文档就能估计相似度。估计有噪声：在 $J =
0.8$、$k = 128$ 处标准差是 $\sqrt{0.16/128} \approx 0.035$，
0.75 与 0.85 处的对无法可靠区分。

所有可能 shingle 的随机序存不下来，因此实现改用哈希函数。
每个 shingle 哈希成素数 $p = 2^{61} - 1$ 之下的数 $x$，
签名第 $i$ 位是文档各 shingle 的
$(a_i x + c_i) \bmod p$ 的最小值。当 $a_i \neq 0$ 时这个映射是
$\{0, \ldots, p - 1\}$ 的双射，它的确给 shingle 排序，
但它只是约 $p^2$ 个这样的映射之一，而不是在所有序里均匀选取，
命题只近似成立。这要紧与否是测量要回答的问题。
规范固定了其余每一项选择：

1. NFC、小写、`\w+` 词、五词 shingle 以一个空格连接；
2. 每个 shingle 用 blake2b 取哈希，摘要 8 字节，
   按小端整数读出并对 $p$ 取模；
3. $i = 1, \ldots, 128$ 的 $(a_i, c_i)$ 从
   `numpy.random.default_rng(0xD2)` 取 $[1, p)$ 内的整数；
4. 乘积 $a_i x$ 精确计算。

最后一点藏着一个陷阱。两个因子都小于 $2^{61}$，
乘积最多需要 122 位，而 NumPy 的 `uint64` 运算会静默丢弃 64 位以上的部分。
库把乘法拆成 32 位的两半。

<!-- Figure pending (write step CODE REQUEST): ![…](../img/mdl-lm-data-minhash.svg) :label:`fig_lm_minhash`, generated by tools/gen_mdl_lm_data_figures.py; the prose does not reference it yet. -->

```{.python .input #dedup-minhash-def}
%%tab pytorch
#@save
MINHASH_PRIME = (1 << 61) - 1  # the Mersenne prime 2^61 - 1

#@save
def minhash_signature(shingle_list, k=128, seed=0xD2):
    """The MinHash signature, a (k,) uint64 array, of a shingle collection:
    row i is the minimum over shingles of (a_i x + c_i) mod p, where x is
    the shingle's blake2b hash (8 bytes, little-endian) mod p, p = 2^61 - 1
    and (a, c) are drawn from numpy.random.default_rng(seed). None for an
    empty collection (fewer words than the shingle size): such a document
    never matches."""
    if not shingle_list:
        return None
    x = np.unique(d2l._shingle_hashes(shingle_list)) % np.uint64(
        d2l.MINHASH_PRIME)
    a, c = d2l._minhash_params(k, seed)
    return d2l._minhash_rows(x, a, c)  # exact mulmod: 32-bit halves

#@save
MINHASH_FIXTURE = (  # five strings whose signatures the library pins
    'The quick brown fox jumps over the lazy dog.',
    'Deduplication keeps one copy of every document in the corpus.',
    'Café crème: une boisson chaude, servie le matin avec du pain.',
    'ONE two Three four FIVE six seven, eight; nine: ten!',
    'Near-duplicate pages differ only by a date or a sidebar.')
MINHASH_FIXTURE_SHA256 = (  # of their k = 128, seed 0xD2 signatures' bytes
    'b9b07bf416ce76f2b5cf1ae3d12fc617bdfa5bc7e464230c6bca1ada3bda0195')
```

我们在一组相似度由我们选定的集合上检验这个估计器：对每个从 0.1 到 0.9 的 $J$，
构造 200 个并集为 200 个随机词的对。
若哈希族表现得像随机序，$\hat J$ 的均值落在 $J$ 的三个标准误之内，
且各对之间的方差接近 $J(1 - J)/k$。
同一组对还要过一遍 datasketch 的 `MinHash`，一个独立实现。
最后，五个固定字符串（其哈希由库固定）的签名与一份纯 Python 整数规范——
永不溢出——逐位比较。
永不溢出的版本逐位比较。

```{.python .input #dedup-minhash-check}
%%tab pytorch
rng = np.random.default_rng(0)
rows, n_pairs, U = [], 200, 200  # 200 pairs per J, unions of 200 shingles
for J in np.round(np.arange(0.1, 1.0, 0.1), 1):
    ours, oracle = [], []
    for _ in range(n_pairs):
        words = [f'w{x}' for x in rng.integers(0, 2**62, U)]
        inter = round(J * U)
        a_only = (U - inter) // 2
        A, B = words[:inter + a_only], words[:inter] + words[inter + a_only:]
        assert d2l.jaccard_exact(A, B) == J  # (distinct draws: 2^62 range)
        ours.append(np.mean(d2l.minhash_signature(A, K)
                            == d2l.minhash_signature(B, K)))
        ma, mb = MinHash(num_perm=K), MinHash(num_perm=K)
        ma.update_batch([w.encode() for w in A])
        mb.update_batch([w.encode() for w in B])
        oracle.append(ma.jaccard(mb))
    se = math.sqrt(J * (1 - J) / K / n_pairs)  # of the mean of n_pairs
    rows.append(dict(J=J, bias=np.mean(ours) - J,
                     z=(np.mean(ours) - J) / se,
                     var_ratio=np.var(ours, ddof=1) / (J * (1 - J) / K),
                     z_datasketch=(np.mean(oracle) - J) / se))
D1 = pd.DataFrame(rows)
say(D1.round(4).to_string(index=False))
assert (D1.z.abs() <= 3).all() and (D1.z_datasketch.abs() <= 3).all()
assert D1.var_ratio.between(0.7, 1.3).all()
say(f'95% half-width at J = 0.8, k = {K}: '
    f'{1.96 * math.sqrt(0.8 * 0.2 / K):.4f}')

def reference(shingle_list, k=K, seed=0xD2):
    """The specification in Python integers: no NumPy arithmetic."""
    p = d2l.MINHASH_PRIME
    a, c = np.random.default_rng(seed).integers(1, p, size=(2, k),
                                                dtype=np.uint64)
    xs = {int.from_bytes(hashlib.blake2b(s.encode('utf-8'), digest_size=8)
                         .digest(), 'little') % p for s in shingle_list}
    return [min((int(ai) * x + int(ci)) % p for x in xs)
            for ai, ci in zip(a, c)]

sigs = [d2l.minhash_signature(d2l.shingles(t), K)
        for t in d2l.MINHASH_FIXTURE]
same = [s.tolist() == reference(d2l.shingles(t))
        for s, t in zip(sigs, d2l.MINHASH_FIXTURE)]
say(f'fixture: signatures equal to the Python-integer specification: '
    f'{sum(same)} of {len(same)}')
assert all(same), 'not bit-exact to the specification'
fix = hashlib.sha256(b''.join(s.astype('<u8').tobytes() for s in sigs))
say(f'fixture signatures: SHA-256 {fix.hexdigest()[:16]}…, pinned '
    f'{d2l.MINHASH_FIXTURE_SHA256[:16]}…')
assert fix.hexdigest() == d2l.MINHASH_FIXTURE_SHA256, 'fixture changed'
R['minhash'] = dict(table=D1.to_dict('list'), fixture=fix.hexdigest(),
                    reference_equal=sum(same))
```

每个 bin 里偏差都在两个标准误之内（最大的 $|z|$ 是 1.85），
方差在公式值的 0.88 到 1.16 倍之间。datasketch 表现相同。
五个字符串的 fixture 签名与整数参考完全相等，
其哈希与固定的那个一致，因此规范的任一实现都能用这五个自检。
于是，对这个规模的集合，
$(a x + c) \bmod p$ 族与随机序一样好，
而在 $J = 0.8$ 处 95% 半宽为 $1.96 \sqrt{0.8 \cdot 0.2 / 128}$，
即 $= 0.069$，与公式所说一致。

### 分带与 S 曲线
:label:`subsec_lm_dedup_lsh`

对一对估出 $J$ 仍要我们比较对。*分带*把签名变成一次查找：
把每个签名的 $k = br$ 个位置切成 $b$ 个各 $r$ 位的带，
把每段哈希后用作一个桶的键。
若两篇文档在至少一个带里共享一个桶，
它们就成为一对*候选对*。对相似度为 $s$ 的一对，一个位置一致的概率是 $s$，
而各位置来自不同的哈希函数，于是
整带一致的概率是 $s^r$。$b$ 个带全不一致的概率是 $(1 - s^r)^b$，
这对成为候选的概率是

$$
P(s) = 1 - (1 - s^r)^b.
$$
:eqlabel:`eq_lm_dedup_scurve`

对小的 $s$，曲线接近 $b s^r$，很小；对接近 1 的 $s$ 它接近 1；
中间陡升，这就是它名字的来源——*S 曲线*。
其导数 $P'(s) = b r s^{r-1} (1 - s^r)^{b-1}$ 在
$(r - 1)(1 - s^r) = (b - 1) r s^r$ 处最大，即 $s^* = ((r - 1)/(br -
1))^{1/r}$，接近 $(1/b)^{1/r}$。每带更多行把台阶右移，
更多带把它左移。最小情形需要四个数。
取 $b = r = 2$，$P(s) = 1 - (1 - s^2)^2$，在 $s = 0.5$ 处为 0.4375，
在 $s = 0.9$ 处为 0.964，所以四个值的签名已能在大部分时候
区分这两种相似度。

预算 $k$ 由内存与哈希代价固定，设计问题就成了如何切分它。
一个自然的答案是把 S 曲线与阈值 $\tau$ 处的理想台阶比较：
曲线之下、$\tau$ 左的面积计的是低于阈值却成为候选的对，
曲线之上、$\tau$ 右的面积计的是漏掉的重复，
两个权重说明每种错误的代价：
两个权重说明每种错误的代价：

$$
E(b, r) = w_{\textrm{fp}} \int_0^{\tau} P(s)\, ds
+ w_{\textrm{fn}} \int_{\tau}^{1} \bigl(1 - P(s)\bigr)\, ds.
$$
:eqlabel:`eq_lm_dedup_br`

`best_br` 在 $b = \lfloor k/r \rfloor$ 下对 $r$ 最小化 $E$，
datasketch 的 `MinHashLSH` 内部也是这么做的。该积分对 $[0, 1]$ 里的
每个相似度同等加权，这个假设后面会要紧。

```{.python .input #dedup-lsh-def}
%%tab pytorch
#@save
def scurve(s, b, r):
    """The probability that a pair of Jaccard s becomes a candidate under b
    bands of r rows: 1 - (1 - s^r)^b."""
    return 1 - (1 - np.asarray(s, dtype=float) ** r) ** b

#@save
def _br_error(b, r, tau, w_fp=1.0, w_fn=1.0, n_grid=20_001):
    """The weighted error areas of an S-curve against the step at tau:
    w_fp times the area under P on [0, tau] (pairs below the threshold that
    become candidates) plus w_fn times the area above P on [tau, 1]
    (trapezoid rule on n_grid points)."""
    s = np.linspace(0, 1, n_grid)
    P = d2l.scurve(s, b, r)
    lo, hi = s <= tau, s >= tau
    return (w_fp * np.trapezoid(P[lo], s[lo])
            + w_fn * np.trapezoid(1 - P[hi], s[hi]))

#@save
def best_br(k, tau, w_fp=1.0, w_fn=1.0):
    """The (b, r) with b = k // r that minimizes the weighted error areas
    of its S-curve against the step at tau (the smallest r on a tie)."""
    errors = {(k // r, r): d2l._br_error(k // r, r, tau, w_fp, w_fn)
              for r in range(1, k + 1)}
    return min(errors, key=errors.get)

#@save
def lsh_candidates(sigs, b, r, *, max_bucket=1000, seed=0):
    """Candidate pairs (i, j), i < j, of signatures (a sequence of arrays,
    None for an empty document) that agree in all r rows of at least one of
    b bands; the bucket key of band j is blake2b (8 bytes) of its rows'
    bytes. A bucket with more than max_bucket members (templated pages) is
    cut to max_bucket members drawn with default_rng((seed, j)). Returns
    (set of pairs, report of bucket sizes and the cut buckets)."""
    import itertools
    pairs, sizes, cut = set(), collections.Counter(), []
    rows = [i for i, s in enumerate(sigs) if s is not None]
    for j in range(b):
        buckets = collections.defaultdict(list)
        for i in rows:
            band = sigs[i][j * r:(j + 1) * r].astype('<u8')
            buckets[hashlib.blake2b(band.tobytes(), digest_size=8)
                    .digest()].append(i)
        for members in buckets.values():
            if len(members) < 2:
                continue
            sizes[len(members)] += 1
            if max_bucket and len(members) > max_bucket:
                cut.append((j, len(members)))
                members = sorted(np.random.default_rng((seed, j)).choice(
                    members, max_bucket, replace=False).tolist())
            pairs.update(itertools.combinations(members, 2))
    return pairs, dict(n_pairs=len(pairs), bucket_sizes=dict(sizes),
                       largest=max(sizes, default=0), cut=cut)

#@save
def union_find_clusters(n, pairs):
    """Connected components of n items under pairs, by union-find (path
    compression, union by size); each item's label is the smallest index
    of its component, so the result does not depend on the pair order."""
    parent, size = list(range(n)), [1] * n
    def find(i):
        root = i
        while parent[root] != root:
            root = parent[root]
        while parent[i] != root:
            parent[i], i = root, parent[i]
        return root
    for i, j in pairs:
        ri, rj = find(i), find(j)
        if ri != rj:
            if size[ri] < size[rj]:
                ri, rj = rj, ri
            parent[rj] = ri
            size[ri] += size[rj]
    roots = np.array([find(i) for i in range(n)], dtype=np.int64)
    low = np.full(n, n, dtype=np.int64)
    np.minimum.at(low, roots, np.arange(n))
    return low[roots]

#@save
def near_dedup(texts, threshold=0.8, ngram=5, num_perm=128, seed=0, *,
               workers=1):
    """The indices of texts to keep after near-duplicate removal: MinHash
    signatures (hash seed 0xD2 + seed), banding at best_br(num_perm,
    threshold), union-find clusters; each cluster keeps its lowest index.
    workers > 1 computes the signatures in separate processes."""
    sigs = d2l._minhash_texts(texts, num_perm, (0xD2 + seed,), ngram,
                              workers)[0xD2 + seed]
    pairs, _ = d2l.lsh_candidates(sigs, *d2l.best_br(num_perm, threshold))
    labels = d2l.union_find_clusters(len(sigs), pairs)
    return [i for i in range(len(sigs)) if labels[i] == i]
```

```{.python .input #dedup-scurve-check}
%%tab pytorch
paper = (0.56, 0.77, 0.92, 0.988)  # FineWeb's matched probabilities
ours = [round(float(d2l.scurve(s, 14, 8)), 2 if p < 0.98 else 3)
        for s, p in zip((0.7, 0.75, 0.8, 0.85), paper)]
say('(14, 8) at s = 0.7, 0.75, 0.8, 0.85:', ours, '| paper:', paper)
assert tuple(ours) == paper
say(f'b = r = 2: P(0.5) = {d2l.scurve(0.5, 2, 2):.4f}, '
    f'P(0.9) = {d2l.scurve(0.9, 2, 2):.4f}')
s = np.linspace(0, 1, 200_001)
for b, r in ((14, 8), (9, 13), (20, 5)):
    slope = np.gradient(d2l.scurve(s, b, r), s)
    steep = ((r - 1) / (b * r - 1)) ** (1 / r)
    say(f'({b}, {r}): steepest at {s[np.argmax(slope)]:.4f}; '
        f'((r - 1)/(br - 1))^(1/r) = {steep:.4f}; '
        f'(1/b)^(1/r) = {(1 / b) ** (1 / r):.4f}')
    assert abs(s[np.argmax(slope)] - steep) < 1e-4

BR = d2l.best_br(K, TAU)
brute = {(b, r): d2l._br_error(b, r, TAU) for r in range(1, K + 1)
         for b in range(1, K // r + 1)}  # every b r <= K
best = min(brute, key=brute.get)
say(f'best_br({K}, {TAU}) = {BR}, error {d2l._br_error(*BR, TAU):.4f}; '
    f'brute force over b r <= {K}: {best}, error {brute[best]:.4f}')
assert BR == (9, 13) and abs(brute[best] - d2l._br_error(*BR, TAU)) < 1e-9
for r in (12, 13, 14):
    say(f'  ({K // r}, {r}): error {d2l._br_error(K // r, r, TAU):.4f}, '
        f'P({TAU}) = {d2l.scurve(TAU, K // r, r):.3f}')
lsh = MinHashLSH(threshold=TAU, num_perm=K)
DS_BR = (lsh.b, lsh.r)
BR5 = d2l.best_br(K, TAU, w_fn=5.0)
say(f'datasketch MinHashLSH(threshold={TAU}, num_perm={K}): (b, r) = '
    f'{DS_BR}; best_br with w_fn = 5: {BR5}')
R['scurve'] = dict(paper=list(ours), best_br=list(BR), brute=list(best),
                   datasketch=list(DS_BR), best_br_w5=list(BR5))
```

FineWeb 的设置——112 个位置作 14 个带、每带 8 行——在相似度
0.7、0.75、0.8、0.85 处给出候选概率 0.56、0.77、0.92、0.988，
即它论文报告的四个数。其最陡处在 0.71，
因为 FineWeb 瞄准的是约 75% 相似的页面。最陡处与公式吻合到四位小数。
在等权下，128 个位置对 $\tau = 0.8$ 的最佳切分是 (9, 13)，
`best_br`、穷举所有 $br \leq 128$、datasketch 都得出了同一个结果。
阈值处的对成为候选的概率是 0.40，最陡处在 0.84，
所以这个最优解放过的边界重复比放进的边界非重复多。
把漏报权重加五倍，选择就移到 (12, 10)。
把漏报权重加五倍，选择就移到 (12, 10)。
选择就移到 (12, 10)。

要在数据上调 $(b, r)$，我们需要相似度已知的对。流给不出近似重复，
因为 FineWeb 在我们抽取之前已用 MinHash 去重了它的转储，
所以这些对靠编辑流文档生成。
从 2,000 篇至少 50 词的文档出发，生成器各造三份副本，
每份副本做一处随机编辑：以 1% 到 30% 之间的比率
替换或删除词、插入 20 到 200 词的样板块、
洗乱段落顺序，或把文本截到其词数的 30% 到 90%。
然后是 3,000 对来自同一主机的不同页面（共享模板），以及 3,000 个随机对。
标签是最终文本的精确 $J \geq 0.8$。
这使任务成为对 sketch 的检验：把已知的 $J$ 估计得足以对它设阈值。
$J \geq 0.8$ 是否为重复的正确定义是另一个问题，
任何带标签的对都定不了它。这些对按基础文档的 SHA-256
切成训练与测试两半，
使同一文档的副本待在一起。

```{.python .input #dedup-pairs-def}
%%tab pytorch
#@save
DUP_PAIRS_SPEC = dict(  # the labelled pair set lm-dedup-pairs-v1
    n_base=2000, variants=3, min_words=50,
    ops=('sub', 'del', 'boiler', 'shuffle', 'trunc'),
    rates=(0.01, 0.02, 0.05, 0.1, 0.2, 0.3),  # of the words, sub and del
    boiler_words=(20, 200), trunc=(0.3, 0.9),
    n_neg_host=3000, n_neg_random=3000, ngram=5, tau=0.8)

#@save
def pair_texts(row, texts, vocab=None):
    """The two texts of a labelled pair: texts[a] and texts[b], or texts[a]
    and its perturbed copy by row['op'] and row['params'] (vocab: the
    substitution words, needed for 'sub')."""
    a = texts[row['a']]
    if row['b'] is not None:
        return a, texts[row['b']]
    return a, d2l._dup_perturb(a, row['op'], row['params'], vocab)

#@save
def make_dup_pairs(docs, spec, seed=0):
    """The labelled pairs of spec from docs (a DataFrame with id, url, text
    and role 'stream' or 'host_pair'): spec['variants'] perturbed copies of
    each of spec['n_base'] stream documents (the first of a seeded
    permutation with at least spec['min_words'] words), pairs of different
    documents of one host (neg_host) and random stream pairs (neg_random).
    Each row: pair_id, a, b (None for a copy), op, params (with the copy's
    seed), J, C (containment of the smaller shingle set in the larger),
    label (J >= tau) and split (train or test by the SHA-256 of a)."""
    import itertools
    import regex
    rng = np.random.default_rng(seed)
    texts = dict(zip(docs.id, docs.text))
    stream = docs.id[docs.role == 'stream'].tolist()
    vocab = d2l._dup_vocab(texts[i] for i in stream)
    long_enough = (stream[i] for i in rng.permutation(len(stream))
                   if len(regex.findall(r'\w+', texts[stream[i]]))
                   >= spec['min_words'])
    todo = []
    for a in itertools.islice(long_enough, spec['n_base']):
        for _ in range(spec['variants']):
            op = str(rng.choice(spec['ops']))
            params = dict(seed=int(rng.integers(2**31)))
            if op in ('sub', 'del'):
                params['rate'] = float(rng.choice(spec['rates']))
            elif op == 'boiler':
                lo, hi = spec['boiler_words']
                params['words'] = int(rng.integers(lo, hi + 1))
            elif op == 'trunc':
                params['frac'] = round(float(rng.uniform(*spec['trunc'])), 4)
            todo.append((a, None, op, params))
    hosts = docs[docs.role == 'host_pair'].assign(
        host=[d2l._url_host(u) for u in docs.url[docs.role == 'host_pair']])
    same = [p for ids in hosts.groupby('host').id.apply(list)
            for p in itertools.combinations(ids, 2)]
    for k in sorted(rng.choice(len(same), spec['n_neg_host'],
                               replace=False).tolist()):
        todo.append((*same[k], 'neg_host', {}))
    seen = set()
    while len(seen) < spec['n_neg_random']:
        i, j = sorted(rng.choice(len(stream), 2, replace=False).tolist())
        if (i, j) not in seen:
            seen.add((i, j))
            todo.append((stream[i], stream[j], 'neg_random', {}))
    rows = []
    for n, (a, b, op, params) in enumerate(todo):
        row = dict(pair_id=f'p{n:05d}', a=a, b=b, op=op, params=params)
        sa, sb = (set(d2l.shingles(t, spec['ngram']))
                  for t in d2l.pair_texts(row, texts, vocab))
        small, large = (sa, sb) if len(sa) <= len(sb) else (sb, sa)
        J = d2l.jaccard_exact(sa, sb)
        half = int(hashlib.sha256(a.encode('utf-8')).hexdigest(), 16) % 2
        rows.append(dict(row, J=J, C=d2l.containment(small, large),
                         label=bool(J >= spec['tau']),
                         split=('train', 'test')[half]))
    return rows
```

```{.python .input #dedup-pairs}
%%tab pytorch
PAIRS_KEY, PAIRS_FILE = ARTIFACTS['dedup-pairs']
VOCAB = d2l._dup_vocab(STREAM_S.text)
if 'dedup-pairs' in RERUN:
    t0 = time.perf_counter()
    rows = d2l.make_dup_pairs(SLICE, d2l.DUP_PAIRS_SPEC, seed=0)
    say(f'made {len(rows):,} pairs in {time.perf_counter() - t0:.0f} s')
    d2l.lm_save_rerun(PAIRS_FILE, lambda f: d2l.write_docs(f, rows))
with gzip.open(d2l.lm_artifact(
        PAIRS_KEY, PAIRS_FILE if 'dedup-pairs' in RERUN else None),
        'rt') as f:
    PAIR_ROWS = [json.loads(line) for line in f]  # b is None for copies
PAIRS = pd.DataFrame(PAIR_ROWS)
t0 = time.perf_counter()
PAIR_TEXT = [d2l.pair_texts(row, TEXT, VOCAB) for row in PAIR_ROWS]
J_live = np.array([d2l.jaccard_exact(d2l.shingles(x), d2l.shingles(y))
                   for x, y in PAIR_TEXT])
TIMES['pairs_regen'] = time.perf_counter() - t0
gap = np.abs(J_live - PAIRS.J.to_numpy()).max()
say(f'{len(PAIRS):,} pairs regenerated from the stream in '
    f'{TIMES["pairs_regen"]:.0f} s; largest |J - stored J| {gap:.1e}')
assert gap <= 1e-12, 'the regenerated texts differ from the registered ones'
counts = PAIRS.groupby(['op', 'split']).size().unstack()
counts['label rate'] = PAIRS.groupby('op').label.mean().round(3)
counts['median J'] = PAIRS.groupby('op').J.median().round(3)
say(counts.to_string())
R['pairs'] = dict(n=len(PAIRS), by_op=PAIRS.op.value_counts().to_dict(),
                  labels=int(PAIRS.label.sum()))
```

重建的文本逐位复现了每个存储的 $J$。表显示了编辑如何
不均匀地把页面推过阈值。洗乱的段落最容易仍是重复，
因为只有跨段边界的 shingle 变了。
替换造成的损伤出人意料。每个被改的词最多带走五个 shingle，
所以替换率 $q$ 留下约 $x =
(1 - q)^5$ 的 shingle，于是 $J = x/(2 - x)$。
五十个词里改一个给出 $J \approx 0.82$，是重复；二十个词里改一个给出 0.63，
不是。截断是包含度的情形：截到词数比例 $f$ 的副本
有 $J \approx f$，所以只有保留至少 80% 页面的副本
才标为重复。

推导预言：相似度精确为 $J_i$ 的一对以概率 $P(J_i)$ 成为候选，
这些对让我们检验这一点。
我们测 13 个设置——128 个位置、$r$ 从 4 到 16 的 12 种切分，
以及在前 112 个位置上的 FineWeb 的 (14, 8)——各用三个哈希种子。
在每个宽 0.05 的 $J$ bin 里，候选数是不同概率的独立试验之和，
一个*泊松二项*计数，
其精确分布给出期望计数 $\sum_i P(J_i)$ 周围的 95% 区间。
用 bin 中心的曲线做不到：在 (9, 13) 处
它从 0.80 到 0.85 之间从 0.40 升到 0.69。一个按推导行事的哈希会把约 5% 的
（设置， bin， 种子）单元落在区间之外或更少；
有缺陷的哈希会多得多。

```{.python .input #dedup-scurve-measure}
%%tab pytorch
t0 = time.perf_counter()
key_a = PAIRS.a.tolist()
key_b = [r['b'] if r['b'] is not None else r['pair_id'] + '/b'
         for r in PAIR_ROWS]
doc_text = dict(zip(key_a, (x for x, _ in PAIR_TEXT)))
doc_text.update(zip(key_b, (y for _, y in PAIR_TEXT)))
uniq = list(doc_text)
pos = {k: i for i, k in enumerate(uniq)}
ia, ib = (np.array([pos[k] for k in keys]) for keys in (key_a, key_b))
PSIGS = d2l._minhash_texts([doc_text[k] for k in uniq], K,
                           [0xD2 + s for s in SEEDS], 5, N_WORKERS)
CONFIGS = [(K // r, r) for r in R_GRID] + [(14, 8)]  # (14, 8): rows 0-111
DECIDE = {}
for s in SEEDS:
    Sg, ok = d2l._sig_matrix(PSIGS[0xD2 + s], K)
    both = ok[ia] & ok[ib]
    for b, r in CONFIGS:
        DECIDE[b, r, s] = d2l._band_match(Sg[ia], Sg[ib], b, r) & both
cand, rep = d2l.lsh_candidates(PSIGS[0xD2], 9, 13)  # the bucket pipeline
via = np.array([(min(i, j), max(i, j)) in cand for i, j in zip(ia, ib)])
assert (via == DECIDE[9, 13, 0]).all() and not rep['cut']
TIMES['scurve_measure'] = time.perf_counter() - t0
say(f'{len(uniq):,} distinct pair documents, {len(SEEDS)} seeds, '
    f'{len(CONFIGS)} settings: {TIMES["scurve_measure"]:.0f} s; bucket '
    f'pipeline at (9, 13) = per-pair band test on all {len(PAIRS):,} pairs')

J = PAIRS.J.to_numpy()
BINS = np.minimum((J / 0.05).astype(int), 19)
table = []
for b, r in CONFIGS:
    p = d2l.scurve(J, b, r)
    for g in np.unique(BINS):
        m = BINS == g
        lo, hi = d2l._pb_interval(p[m])
        for s in SEEDS:
            obs = int(DECIDE[b, r, s][m].sum())
            table.append(dict(b=b, r=r, seed=s, bin=g * 0.05, n=int(m.sum()),
                              J_mean=J[m].mean(), expected=p[m].sum(), lo=lo,
                              hi=hi, observed=obs, inside=lo <= obs <= hi))
SC = pd.DataFrame(table)
inf = SC[SC.n >= 30]
per = inf.groupby(['b', 'r']).inside.mean()
n_out, n_cells = int((~inf.inside).sum()), len(inf)
bound = stats.binom.ppf(0.999, n_cells, 0.05)
say(f'{n_cells} (setting, bin, seed) cells with n >= 30: {n_out} outside '
    f'their 95% interval (a correct hash: about 5% or fewer, at most '
    f'{bound:.0f} at the 0.999 level); share inside per (b, r): '
    + ', '.join(f'{b}x{r} {v:.2f}' for (b, r), v in per.items()))
assert n_out <= bound, 'the candidate rates depart from the S-curve'
show = SC[(SC.b == 9) & (SC.r == 13) & (SC.n >= 30)].pivot_table(
    index=['bin', 'n', 'J_mean', 'expected', 'lo', 'hi'], columns='seed',
    values='observed').reset_index()
say('\n(9, 13): observed candidates per seed against the expected count '
    'and its interval')
say(show.round(3).to_string(index=False))

s_grid = np.linspace(0, 1, 501)
theory = [(14, 8), (9, 13), (20, 5), (8, 16), (450, 20)]
d2l.set_figsize((5, 3.5))
ax = d2l.plt.gca()
d2l.plot_intervals(s_grid, {f'{b} x {r}': (d2l.scurve(s_grid, b, r),) * 3
                            for b, r in theory}, 'exact Jaccard of the pair',
                   'P(candidate)', kind='band', axes=ax)
ax.axvline(TAU, linestyle='--', color='black', linewidth=0.8,
           label=f'threshold {TAU}')
pooled = SC[SC.n >= 30].groupby(['b', 'r', 'bin']).agg(
    J_mean=('J_mean', 'first'), n=('n', 'first'), obs=('observed', 'sum'),
    exp=('expected', 'first')).reset_index()
xs = pooled[(pooled.b == 14) & (pooled.r == 8)].J_mean.to_numpy()
series, exp_marks = {}, {}
for b, r in ((14, 8), (9, 13)):
    q = pooled[(pooled.b == b) & (pooled.r == r)]
    ci = np.array([d2l.wilson_ci(o, 3 * n) for o, n in zip(q.obs, q.n)])
    series[f'{b} x {r} measured'] = (q.obs / (3 * q.n), ci[:, 0], ci[:, 1])
    exp_marks[f'{b} x {r} measured'] = (xs, q.exp / q.n)
d2l.plot_intervals(xs, series, 'exact Jaccard of the pair', 'P(candidate)',
                   axes=ax, marks={'expected (bin mean of the curve)': (
                       'x', exp_marks)})
ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5))  # beside the axes
R['scurve_measure'] = dict(n_cells=n_cells, n_outside=n_out,
                           inside=per.round(4).to_dict(),
                           table=SC.round(6).to_dict('list'))
```

780 个至少含 30 对的单元中，19 个落在区间之外，即 2.4%，
对 0.999 水平的上限 59。每个设置至少保住了
93% 的单元。在 (9, 13) 的表里，0.80 到 0.85 的 bin 装 813 对，
期望 445 个候选，区间从 418 到 473，
三个种子给出 431、438、429；0.5 以下没有一对成为候选。
图显示了同样的吻合，对照五条理论曲线，
其中包括 RefinedWeb 的 450 个带、每带 20 行
:cite:`penedo2023refinedweb`，
桶流水线与逐对检验做出相同决定。区间把 bin 里的各对当作独立的，
尽管同一文档的三个副本共享 shingle，
但与上限的余量很宽。sketch 做了推导所说的事。

现在我们像调超参数那样选 $(b, r)$。在训练对上，
我们统计每个设置的假阳与假阴，三个种子取平均，
并在漏报权重为 $w_{\textrm{fn}} = 1$ 与为 5 时取错误最少者。
在测试对上报告精确率、召回率与 F1，
并把所选设置与网格上的近邻及
:eqref:`eq_lm_dedup_br` 的最优做一次 bootstrap——
按基础文档重采样，因为一个文档与其副本是移动的。
因为一个文档与其副本是一起移动的。

```{.python .input #dedup-choose}
%%tab pytorch
y = PAIRS.label.to_numpy()
cluster = PAIRS.a.to_numpy()  # a base document and its copies, together
split = {name: (PAIRS.split == name).to_numpy() for name in ('train', 'test')}

def prf(pred, m):
    tp, fp, fn = (np.sum(v[m]) for v in (pred & y, pred & ~y, ~pred & y))
    return dict(P=tp / max(tp + fp, 1), R=tp / max(tp + fn, 1),
                F1=2 * tp / max(2 * tp + fp + fn, 1), FP=fp, FN=fn)

rows = []
for (b, r) in CONFIGS + ([DS_BR] if DS_BR not in CONFIGS else []):
    if (b, r, 0) not in DECIDE:  # datasketch's setting, if not on the grid
        for s in SEEDS:
            Sg, ok = d2l._sig_matrix(PSIGS[0xD2 + s], K)
            DECIDE[b, r, s] = (d2l._band_match(Sg[ia], Sg[ib], b, r)
                               & ok[ia] & ok[ib])
    for name, m in split.items():
        per_seed = pd.DataFrame([prf(DECIDE[b, r, s], m) for s in SEEDS])
        rows.append(dict(b=b, r=r, split=name, **per_seed.mean().to_dict(),
                         F1_min=per_seed.F1.min(), F1_max=per_seed.F1.max()))
GRID = pd.DataFrame(rows)
train = GRID[(GRID.split == 'train') & GRID.r.isin(R_GRID)
             & (GRID.b * GRID.r <= K) & (GRID.b == K // GRID.r)]
CHOSEN = {}
for w in (1, 5):
    err = train.FP + w * train.FN
    best_row = train.loc[err.idxmin()]
    CHOSEN[w] = (int(best_row.b), int(best_row.r))
say('the grid, means over three seeds (FP, FN: counts on the split):')
say(GRID.round(3).to_string(index=False))
steps = abs(R_GRID.index(CHOSEN[1][1]) - R_GRID.index(BR[1]))
say(f'\nchosen on train: w_fn = 1 -> {CHOSEN[1]}, w_fn = 5 -> '
    f'{CHOSEN[5]}; the D3 optimum {BR} is {steps} grid step(s) from the '
    f'w_fn = 1 choice; FineWeb (14, 8) on 112 rows and datasketch '
    f'{DS_BR} are rows of the table')

def f1_diff_ci(pa, pb, m, n_boot=2000, seed=0):
    """F1(pa) - F1(pb) on the pairs m with a cluster-bootstrap 95% interval
    (base documents resampled; per-pair decisions averaged over seeds)."""
    g = np.unique(cluster[m], return_inverse=True)[1]
    C = np.random.default_rng(seed).multinomial(
        g.max() + 1, np.full(g.max() + 1, 1 / (g.max() + 1)), size=n_boot)
    def f1(pred):
        yy = y[m].astype(float)
        tp, fp, fn = (np.bincount(g, v) for v in (
            pred * yy, pred * (1 - yy), (1 - pred) * yy))
        point = 2 * tp.sum() / (2 * tp.sum() + fp.sum() + fn.sum())
        return point, 2 * (C @ tp) / (2 * (C @ tp) + C @ fp + C @ fn)
    (fa, ra), (fb, rb) = f1(pa[m]), f1(pb[m])
    return fa - fb, np.quantile(ra - rb, [0.025, 0.975])

def mean_decision(b, r):
    return np.mean([DECIDE[b, r, s] for s in SEEDS], axis=0)

def compare(br, br2, w):
    """F1(br) - F1(br2) and the weighted errors per pair that br saves
    against br2, on the test pairs, with cluster-bootstrap intervals."""
    pa, pb = mean_decision(*br), mean_decision(*br2)
    d, (lo, hi) = f1_diff_ci(pa, pb, split['test'])
    cost = lambda p: p * ~y + w * (1 - p) * y  # weighted errors per pair
    eb = d2l.paired_bootstrap(cost(pb)[split['test']],
                              cost(pa)[split['test']], n_boot=2000,
                              cluster=cluster[split['test']])
    say(f'test, w_fn = {w}: F1 of {br[0]} x {br[1]} minus {br2[0]} x '
        f'{br2[1]}: {d:+.4f} [{lo:+.4f}, {hi:+.4f}]; weighted errors per '
        f'pair saved: {eb.mean:+.4f} [{eb.ci[0]:+.4f}, {eb.ci[1]:+.4f}]')
    return [d, lo, hi, eb.mean, *eb.ci]

R['choose'] = dict(grid=GRID.round(6).to_dict('list'),
                   chosen={str(w): list(v) for w, v in CHOSEN.items()},
                   d3=list(BR), steps=steps, boot={}, expected={})
for w, (b, r) in CHOSEN.items():
    i = R_GRID.index(r)
    for r2 in R_GRID[max(i - 1, 0):i + 2]:
        if r2 != r:
            R['choose']['boot'][f'{w}:{r}-{r2}'] = compare(
                (b, r), (K // r2, r2), w)
R['choose']['boot']['1:chosen-d3'] = compare(CHOSEN[1], BR, 1)

# D3 weighs similarities uniformly on [0, 1]; the expected weighted error
# under the training pairs' own similarities is a sum over those pairs
J_tr, y_tr = PAIRS.J.to_numpy()[split['train']], y[split['train']]
for w in (1, 5):
    exp_err = {}
    for r in R_GRID:
        p = d2l.scurve(J_tr, K // r, r)
        exp_err[K // r, r] = float(np.sum(p * ~y_tr + w * (1 - p) * y_tr))
    arg = min(exp_err, key=exp_err.get)
    say(f'w_fn = {w}: expected weighted error on train under the pairs\' '
        f'J: least at {arg} ({exp_err[arg]:.1f}); at the D3 optimum '
        f'{BR}: {exp_err[BR]:.1f}; measured choice {CHOSEN[w]}')
    assert arg == CHOSEN[w], 'the hashed choice departs from its expectation'
    R['choose']['expected'][str(w)] = dict(argmin=list(arg),
                                           at_argmin=exp_err[arg],
                                           at_d3=exp_err[BR])

tr, te = (GRID[(GRID.split == n) & (GRID.b == K // GRID.r)
               & GRID.r.isin(R_GRID)] for n in ('train', 'test'))
ax = d2l.plot_intervals(
    np.array(R_GRID), {
        'train': (tr.F1, tr.F1_min, tr.F1_max),
        'test': (te.F1, te.F1_min, te.F1_max)},
    'rows per band r (b = 128 // r)', 'F1 against J >= 0.8',
    marks={f'chosen, w_fn = {w}': (m, {'train': (
        [CHOSEN[w][1]], tr.F1[tr.r == CHOSEN[w][1]].to_numpy() + 0.015)})
        for w, m in ((1, 'v'), (5, 'D'))})  # a marker above the point
_ = ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5))  # beside
```

$w_{\textrm{fn}} = 1$ 时训练对选 (11, 11)，
$w_{\textrm{fn}} = 5$ 时选 (14, 9)：对漏报更重的权重
把选择移向每带更少的行，与推导相符。测试对上，
(11, 11) 达到精确率 0.86、召回率 0.89、F1 0.87，
在 F1 上领先等权最优 (9, 13) 达 $+0.04$ $[+0.03, +0.05]$。
它在网格近邻上的领先很小：对 (12, 10) 的 F1 差异没有分辨出来，
尽管它被选中的错误计数以小的、可分辨的余量更低。
FineWeb 的 (14, 8) 在我们的标签上以精确率 0.72 达到召回率 0.99，
因为为 0.75 造的曲线把 0.7 与 0.8 之间的许多对算作重复。
算作重复。

为什么这些对与 :eqref:`eq_lm_dedup_br` 相左？哈希没有责任，上面已测过。
积分对 0 与 1 之间的每个相似度同等加权，
而这些对不是：多数负样本坐在 $J = 0$，
那里每个设置都是对的，而副本挤在阈值附近。
把均匀权重换成各对自己的相似度，
使期望加权错误成为 $\sum_i [P(J_i)(1 - y_i) + w_{\textrm{fn}}(1 -
P(J_i))\, y_i]$，其最小值落在 (11, 11) 与 (14, 9)，
即哈希决策选中的两个设置；单元格断言了这一点。
推导对曲线是对的、对数据是错的。
部署应当按它实际要判定的那些对的相似度来调 $(b, r)$，
而带标签的对——哪怕是合成的——是看见它们的最低成本途径。

在带标签对上看起来对的阈值仍可能在规模上失败。由期望的线性性，
$N$ 篇文档中候选的期望数是 $\sum_{i < j} P(s_{ij})$，
即对数乘以 $P$ 在其相似度上的均值。
几乎所有对都不相似，所以总和由远低于阈值的地方决定——
由 $P(0.3)$ 与 $P(0.5)$ 决定，
而那片 bulk 里的每个候选与真的一样要一次查找和一次合并。计数还会经由模板爆炸。
模板化页面共享整带，于是单个桶可收数千篇文档，
而 $m$ 篇文档的桶产生 $m(m - 1)/2$ 对。
因此 `lsh_candidates` 把超过 `max_bucket` 成员的桶
切到一个种子抽样，并报告每一次切割。

```{.python .input #dedup-cost}
%%tab pytorch
N = 10**6
for br in (CHOSEN[1], (14, 8)):
    p3, p5 = d2l.scurve(0.3, *br), d2l.scurve(0.5, *br)
    exp = N * (N - 1) / 2 * 1e-3 * p5
    say(f'{br}: P(0.3) = {p3:.2e}, P(0.5) = {p5:.4f}; N = 10^6 with 0.1% '
        f'of pairs at s = 0.5: {exp:.2e} expected candidate pairs')
t0 = time.perf_counter()
SLICE_SIGS = d2l._minhash_texts(SLICE.text, K, (0xD2,), 5,
                                N_WORKERS)[0xD2]
TIMES['slice_signatures'] = time.perf_counter() - t0
n = len(SLICE)
say(f'slice: {n:,} signatures in {TIMES["slice_signatures"]:.0f} s '
    f'({N_WORKERS} workers); candidate pairs, per 1,000 documents, and '
    'scaled by (N/n)^2 to N = 10^6 (a measured count, not a corpus '
    'estimate: FineWeb is already deduplicated within its dump):')
R['cost'] = dict(n=n)
for br in (CHOSEN[1], (14, 8), (32, 4)):
    cand, rep = d2l.lsh_candidates(SLICE_SIGS, *br)
    say(f'  {br}: {len(cand):,} pairs, {len(cand) / (n / 1000):.2f} per '
        f'1,000, {len(cand) * (N / n) ** 2:.2e} scaled; largest bucket '
        f'{rep["largest"]} members, {len(rep["cut"])} cut to max_bucket')
    R['cost'][f'{br[0]}x{br[1]}'] = dict(candidates=len(cand),
                                         largest_bucket=rep['largest'],
                                         cut=len(rep['cut']))
```

在 (11, 11) 处相似度 0.3 的一对以概率 $2 \times 10^{-5}$ 成为候选，
在 FineWeb 的 (14, 8) 处约为 $10^{-3}$，多五十倍。
对百万文档、0.1% 的对在相似度 0.5 处，
这两个设置分别期望约 $3 \times 10^6$ 与 $3 \times 10^7$ 个候选。
我们的切片上，两个设置一个候选也不产生，
连宽松的 (32, 4) 也只找到 104 对，约每千篇文档四对，
没有超过六个成员的桶。这是对一个已去重语料的测量，
而不是对原始爬取的估计——巨型桶就在那里。
巨型桶就在那里。

## 从对到去重语料库
:label:`subsec_lm_dedup_cluster`

候选对还不是语料库。把它们当作图的边；
*簇*是它的连通分量，`union_find_clusters` 以近乎线性的时间算出。
簇是传递的：若 A 与 B 相似、B 与 C 相似，三者就落进同一个簇，
哪怕 A 与 C 低于阈值，如同一页的一串修订版。
每个簇保留一篇文档，保留哪一篇是个选择。
我们保留下标最小的那个，
使结果既不依赖对的顺序，也不依赖任何抽签。
保留质量分最高或最长的文档同样合理，
而无论用哪条规则，都应写进清单。
函数 `near_dedup` 把 shingling、签名、分带与簇包在一个调用里，
:numref:`sec_lm_instruction_data` 用它处理指令数据。

去重还需要一个范围。FineWeb 对每个 Common Crawl 转储各自去重
:cite:`Penedo.Kydlicek.BenAllal.ea.2024`。它的作者尝试
把所有转储放在一起去重，发现这并未改善在其结果上训练的模型：
在较老的转储里，全局去重幸存下来的文档
成了比被删掉的更差的训练数据。
全局去重听起来更严格、因此更好，按他们的证据并非如此。
我们的语料库是一个转储中的一段归档范围，
这个问题只在最后一个练习里回来。

```{.python .input #dedup-dedup-run}
%%tab pytorch
cand, rep = d2l.lsh_candidates(SLICE_SIGS, *BR)
LABELS = d2l.union_find_clusters(len(SLICE), cand)
keep = [i for i in range(len(SLICE)) if LABELS[i] == i]
t0 = time.perf_counter()
assert d2l.near_dedup(SLICE.text.tolist(), TAU, workers=N_WORKERS) == keep
TIMES['near_dedup'] = time.perf_counter() - t0
size = collections.Counter(LABELS.tolist())
FLAGGED = np.array([size[c] > 1 for c in LABELS])  # in a cluster of two+
say(f'slice, near_dedup(threshold={TAU}) at {BR}: {len(keep):,} of '
    f'{len(SLICE):,} kept; by role: ' + ', '.join(
        f'{role} {FLAGGED[(SLICE.role == role).to_numpy()].mean():.2%} in '
        'clusters' for role in ('stream', 'host_pair')))
R['dedup_run'] = dict(slice_kept=len(keep), slice_largest_bucket=rep[
    'largest'])

# our own crawl after quality filtering (c1) has not been deduplicated:
# clusters by size, with host counts and Jaccard ranges (no text, rule P1),
# at the setting chosen on the training pairs, which the manifest uses
c1_text = [d.text for d in C1]
c1_sigs = [d2l.minhash_signature(d2l.shingles(t), K) for t in c1_text]
c1_cand, c1_rep = d2l.lsh_candidates(c1_sigs, *CHOSEN[1])
c1_lab = d2l.union_find_clusters(len(C1), c1_cand)
c1_keep = [i for i in range(len(C1)) if c1_lab[i] == i]
c1_keep_d3 = d2l.near_dedup(c1_text, TAU)  # its default (b, r): D3's
c1_size = collections.Counter(c1_lab.tolist())
multi = {c: k for c, k in c1_size.items() if k > 1}
say(f'c1 at {CHOSEN[1]} (chosen on train; the manifest below): '
    f'{len(c1_keep):,} of {len(C1):,} kept; {len(multi)} clusters of two '
    f'or more ({sum(multi.values())} documents); largest bucket '
    f'{c1_rep["largest"]}, cut buckets: {c1_rep["cut"] or "none"}')
say(f'c1 by near_dedup(threshold={TAU}) at its default {BR}: '
    f'{len(c1_keep_d3):,} kept')
largest = sorted(multi, key=lambda c: (-multi[c], C1[c].id))[:5]
c1_sets = {}
for c in largest:
    members = np.flatnonzero(c1_lab == c)
    for i in members:
        c1_sets.setdefault(i, set(d2l.shingles(C1[i].text)))
    Js = [d2l.jaccard_exact(c1_sets[c], c1_sets[i]) for i in members[1:]]
    hosts = {d2l._url_host(C1[i].url) for i in members}
    say(f'  {len(members):>3} documents on {len(hosts)} host(s), J to the '
        f'representative {min(Js):.2f}-{max(Js):.2f}')
R['dedup_run'].update(c1_kept=len(c1_keep), c1_kept_d3=len(c1_keep_d3),
                      c1_clusters=len(multi),
                      c1_in_clusters=sum(multi.values()),
                      c1_largest=[multi[c] for c in largest])
```

切片保留了全部 26,000 篇文档，这在意料之中——
FineWeb 用更宽松的设置自己去过重之后。我们的爬取不同。在 (11, 11)——
训练对上选出、清单所用的设置——
c1 保留了它的 1,032 篇中的 1,014 篇。它的 13 个簇容纳 31 篇文档；
最大者是一个页面在三个主机上的四份副本，
其次是同站内的副本。`near_dedup` 的默认值是等权最优 (9, 13)，
因为库不可能知道读者的对，它多保留了一篇文档。
它多保留了一篇文档。

### 子串重复
:label:`subsec_lm_dedup_substring`

MinHash 比较整篇文档，而有些重复活在它们的一部分里。
两个各几百词的互不相同页面共享一个 60 词的页脚，
约加 56 个共享 shingle，使 $J$ 停在 0.1 附近。
没有哪个 $(b, r)$ 设置会标记这样的对，也不该标记，因为页面是不同的；
然而模型会在数千页上把一个页脚读数千遍。
例如 Lee 等人（2022）在 C4 里发现了一句 61 词的话
出现了六万多次。他们的*精确子串*去重
找出至少 50 个词元、出现不止一次的任何跨度，
并除每处保留一份。

工具是*后缀数组*：词元序列所有后缀的起始位置，
按字典序排序。一个跨度的两处出现起两个以此开头的后缀，
于是它们排在一起，重复表现为相邻后缀的长公共前缀。
数组 `lcp` 存排序序中每个后缀与前一个共享的前缀长度，
任何至少 50 的条目都标记一个出现两次的 50 词元跨度。
*前缀倍增*先按第一个词元排序，
再按前两个作为一对秩，再按前四个，
每轮一次整数对的排序，于是 $\log n$ 轮 $O(n \log n)$ 完成任务。
Kasai 的算法以 $O(n)$ 算出 `lcp`，
因为从后缀 $i$ 到 $i + 1$ 公共前缀至多缩一位。
Lee 等人的生产工具用 Rust 写成，
在整个语料库上构建数组，内存随之增长。
我们的版本在 NumPy 里跑，
用 :numref:`sec_lm_tokenizers` 的参考词元器切分 2 MiB 的切片，
每篇文档后放一个唯一分隔符，使重复不跨文档边界。
使重复不跨文档边界。

```{.python .input #dedup-sa-def}
%%tab pytorch
#@save
def suffix_array(ids):
    """The suffix array of an integer sequence by prefix doubling: sa[i] is
    the start of the i-th smallest suffix (a suffix that is a prefix of
    another sorts first). Ranks by the first 2^k tokens, sorted with
    np.lexsort, until all ranks differ: O(n log^2 n)."""
    ids = np.asarray(ids, dtype=np.int64)
    n = len(ids)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    rank = np.unique(ids, return_inverse=True)[1].astype(np.int64)
    k = 1
    while True:
        second = np.full(n, -1, dtype=np.int64)
        second[:n - k] = rank[k:] if k < n else second[:0]
        sa = np.lexsort((second, rank))
        r1, r2 = rank[sa], second[sa]
        new = np.empty(n, dtype=np.int64)
        new[sa] = np.concatenate([[0], np.cumsum(
            (r1[1:] != r1[:-1]) | (r2[1:] != r2[:-1]))])
        rank = new
        if rank[sa[-1]] == n - 1 or k >= n:
            return sa
        k *= 2

#@save
def lcp_array(ids, sa):
    """lcp[i] = the length of the longest common prefix of the suffixes
    sa[i - 1] and sa[i] (lcp[0] = 0), by Kasai's algorithm in O(n)."""
    s, sa = [int(v) for v in ids], [int(v) for v in sa]
    n = len(s)
    rank = [0] * n
    for i, p in enumerate(sa):
        rank[p] = i
    lcp, h = [0] * n, 0
    for i in range(n):
        if rank[i] > 0:
            j = sa[rank[i] - 1]
            while i + h < n and j + h < n and s[i + h] == s[j + h]:
                h += 1
            lcp[rank[i]] = h
            h = max(h - 1, 0)
        else:
            h = 0
    return np.array(lcp, dtype=np.int64)

#@save
def repeated_spans(ids, sa, lcp, min_len):
    """The maximal repeats of at least min_len tokens, as (start, length,
    count): every interval of the suffix array whose suffixes share a
    prefix of that length (found with a stack over lcp), kept if extending
    it one token to the left would not keep all its occurrences equal.
    start is the first position of an occurrence; longest first."""
    n, out, stack = len(sa), [], [(0, 0)]  # (lcp value, left bound)
    for i in range(1, n + 1):
        cur, lb = (int(lcp[i]) if i < n else 0), i - 1
        while cur < stack[-1][0]:
            length, lb = stack.pop()
            if length >= min_len:
                occ = sa[lb:i]
                left = {int(ids[p - 1]) if p > 0 else None for p in occ}
                if len(left) > 1 or None in left:
                    out.append((int(occ.min()), length, len(occ)))
        if cur > stack[-1][0]:
            stack.append((cur, lb))
    return sorted(out, key=lambda t: (-t[1], -t[2], t[0]))
```

```{.python .input #dedup-substring}
%%tab pytorch
rng = np.random.default_rng(0)
for _ in range(20):  # against the definition on short random strings
    x = rng.integers(0, 3, int(rng.integers(1, 400)))
    sa = d2l.suffix_array(x)
    assert sa.tolist() == sorted(range(len(x)), key=lambda i: x[i:].tolist())
    naive = [0] + [next((h for h in range(len(x)) if h >= len(x) - max(
        sa[i], sa[i - 1]) or x[sa[i] + h] != x[sa[i - 1] + h]))
                   for i in range(1, len(x))]
    assert d2l.lcp_array(x, sa).tolist() == naive

TOK = d2l.r2_tokenizer()  # the reference tokenizer (sec_lm_tokenizers)
order = SLICE.sort_values('id')
nbytes = np.cumsum([len(t.encode('utf-8')) for t in order.text])
sample = order.iloc[:int(np.searchsorted(nbytes, 2 * 2**20)) + 1]
doc_ids = d2l._doc_token_ids(TOK, sample.text.tolist())
seq = np.concatenate([np.append(np.asarray(t, dtype=np.int64), -1 - d)
                      for d, t in enumerate(doc_ids)])  # unique separators
starts = np.cumsum([0] + [len(t) + 1 for t in doc_ids])[:-1]
t0 = time.perf_counter()
sa = d2l.suffix_array(seq)
lcp = d2l.lcp_array(seq, sa)
spans = d2l.repeated_spans(seq, sa, lcp, 50)
TIMES['suffix_array'] = time.perf_counter() - t0
longest = np.maximum(lcp, np.append(lcp[1:], 0))  # per SA rank
cover = np.zeros(len(seq) + 1, dtype=np.int64)
for p, m in zip(sa[longest >= 50], longest[longest >= 50]):
    cover[p] += 1
    cover[p + m] -= 1
covered = np.cumsum(cover[:-1]) > 0
doc_of = np.searchsorted(starts, np.arange(len(seq)), side='right') - 1
n_cov = np.bincount(doc_of[covered], minlength=len(doc_ids))
touched = n_cov >= 50
flag = dict(zip(SLICE.id, FLAGGED))
in_mh = np.array([flag[i] for i in sample.id])
say(f'{len(sample):,} documents, {nbytes[len(sample) - 1] / 2**20:.2f} '
    f'MiB, {len(seq) - len(doc_ids):,} tokens: suffix array and LCP in '
    f'{TIMES["suffix_array"]:.1f} s; {len(spans):,} maximal repeats of 50+ '
    f'tokens covering {covered.mean():.2%} of the tokens')
for start, length, count in spans[:3]:
    d = doc_of[start]
    text = TOK.decode(seq[start:start + length].tolist()).replace('\n', ' ')
    say(f'  {length} tokens x {count} (from {sample.id.iloc[d][10:18]}…): '
        f'{text[:100]!r}')
say(f'documents with 50+ repeated tokens: {touched.sum()}; of these in a '
    f'MinHash cluster: {in_mh[touched].sum()}; MinHash-clustered '
    f'documents in the sample: {in_mh.sum()}')
say(ATTRIBUTION)
R['substring'] = dict(docs=len(sample), tokens=len(seq) - len(doc_ids),
                      spans=len(spans), covered=covered.mean(),
                      longest=[list(t[1:]) for t in spans[:3]],
                      touched=int(touched.sum()),
                      touched_minhash=int(in_mh[touched].sum()))
```

样本有 627 篇文档、约 450,000 个词元，数组一两秒就好。
它含三个至少 50 词元的极大重复，
覆盖其词元的 0.08%：一个博客的页脚邀请读者看更新的帖子，
一份软件手册的函数签名，
以及美国宪法第四修正案。涉及的四个文档没有一个落在 MinHash 簇里。
这么小的样本装不下六万倍的话，
但它显示出这一类的样子，也显示出陷阱。
精确子串去重会从引用了修正案的两页之一删掉它，
无论那页讲的是什么。同样的陷阱在去污染那里回来。

### 语义重复
:label:`subsec_lm_dedup_semantic`

第三种亲属工作在另一个空间。
*SemDeDup*（Abbas 等人，2023）给每篇文档嵌入，用 k-means 聚类向量，
并在每个簇内移除与另一成员
余弦相似度超过 $1 - \varepsilon$ 的文档。簇承担了 MinHash 中带所承担的事：
把比较限制在已经接近的文档之间，
于是 $k$ 个簇下一次扫描是 $O(n^2/k)$ 而非 $O(n^2)$。
与 MinHash 唯一的差别是相似度。嵌入空间里接近的两个文本
可以几乎不共享词，这正是该方法的意义。我们用
:numref:`sec_lm_quality_filtering` 为整条流注册的 Qwen3-Embedding 向量
（:numref:`sec_lm_text_embeddings` 说明这样的向量编码什么），
:numref:`sec_lm_retrieval` 的 k-means 取 64 个簇，
当簇内更早的成员比阈值更近时移除一篇文档。

```{.python .input #dedup-semantic}
%%tab pytorch
emb = np.load(d2l.lm_artifact('lm-data-emb-qwen3emb-v1'))
assert (emb['stream_ids'] == STREAM_S.id.to_numpy().astype(str)).all()
sub = np.arange(len(STREAM_S))  # the whole stream (vectors registered)
X = emb['stream'][sub].astype(np.float64)  # k-means casts to float32
X /= np.linalg.norm(X, axis=1, keepdims=True)
_, assign = d2l.kmeans(X, 64, seed=0)
assign = assign.numpy()
best_sim, partner = np.full(len(sub), -1.0), np.full(len(sub), -1)
for c in range(64):  # within a cluster: the most similar earlier document
    m = np.flatnonzero(assign == c)
    if len(m) < 2:
        continue
    sim = X[m] @ X[m].T
    sim[np.triu_indices(len(m))] = -np.inf
    best_sim[m[1:]] = sim[1:].max(axis=1)
    partner[m[1:]] = m[sim[1:].argmax(axis=1)]
mh = np.array([flag[i] for i in STREAM_S.id.iloc[sub]])
q = np.quantile(best_sim[best_sim > -1], [0.5, 0.99, 1.0])
say(f'{len(sub):,} stream documents in 64 clusters; cosine to the most '
    f'similar earlier member: median {q[0]:.3f}, 99th percentile '
    f'{q[1]:.3f}, largest {q[2]:.3f}')
rows, before = [], np.zeros(len(sub), dtype=bool)
for eps in (0.05, 0.1, 0.15, 0.2, 0.3):
    gone = best_sim > 1 - eps
    rows.append(dict(eps=eps, removed=int(gone.sum()), fraction=gone.mean(),
                     also_minhash=int((gone & mh).sum())))
    new = np.flatnonzero(gone & ~before)  # removed first at this eps
    before = gone
    for j in new[np.argsort(best_sim[new])][:2]:  # nearest the threshold
        x, z = STREAM_S.id.iloc[sub[j]], STREAM_S.id.iloc[sub[partner[j]]]
        J_xz = d2l.jaccard_exact(d2l.shingles(TEXT[x]), d2l.shingles(TEXT[z]))
        say(f'eps {eps}: cosine {best_sim[j]:.3f}, J {J_xz:.2f}\n    '
            f'{TEXT[x][:90]!r}\n    {TEXT[z][:90]!r}')
SEM = pd.DataFrame(rows)
say(SEM.round(5).to_string(index=False))
say(f'documents in MinHash clusters among them: {mh.sum()}')
say(ATTRIBUTION)
R['semantic'] = dict(SEM.round(6).to_dict('list'), n=len(sub),
                     cos_quantiles=q.round(6).tolist())
```

文档与其最相似的较早邻居的中位余弦是 0.46，
99 分位 0.70，最大 0.94。这些数属于这个嵌入器，
$\varepsilon$ 也必须如此：一个在这里什么也去不掉的阈值，
在一个无关文本间余弦停在 0.8 的模型下可能去掉很多，
SemDeDup 的值不可迁移到我们的。
在 $\varepsilon = 0.1$ 处该方法移除一篇文档，一个 MinHash 漏掉的真正的近似重复：
一个 MinHash 漏掉的真正的近似重复：
来自同一模板、谈签名文件的两页，余弦 0.94、$J = 0.17$，措辞逐句变化。
从 $\varepsilon = 0.15$ 起它移除别的东西，同一主题的不同页面：
在线赌博、论文代写服务、冻管建议、埃里塞拉的冲浪，
全都 $J$ 接近 0。在 $\varepsilon = 0.3$ 处它移除 181 篇文档，即流的 0.9%。
第二篇冻管的文章该不该去，
是关于语料库应容纳多少每个主题的问题。D4（Tirumala 等人，
2023）在 SemDeDup 之上按多样性选文档，
:numref:`sec_lm_data_mixtures` 用训练运行接着讨论比例问题。
接着讨论比例问题。

## 去污染
:label:`subsec_lm_dedup_decontam`

最要紧的重复不是彼此抄的页面，
而是抄进训练数据的测试题。
:numref:`subsec_lm_eval_contamination` 从模型一侧看过这件事，
把 GSM8K 题上的准确率与变体上的准确率比较。这里我们从数据的一侧看：
*去污染*在任何模型看到之前，
移除与评估题重叠的训练文本。
GPT-3 的作者 :cite:`brown2020language` 在训练数据与测试集之间
寻找 13 词的重叠序列（忽略大小写与标点），
并从训练中移除重叠的文档。过滤器里的一个 bug 留下了部分重叠，
他们的论文测了它的影响而非重训。
我们构造同样的检验作为一个索引：
每个测试题的每个 13 词序列，按与 shingle 相同的方式规范化并哈希，
连同题目 id 存下，一篇文档由它自己的 13 词序列去查找。

索引按构造就会漏掉一些东西。改写与原文不共享长序列，
翻译一样一点也不共享，
一个数字改了的问题会打破含该数的每个 13-gram，
而不足 13 词的题目没有 13-gram 可找。
要测它找到什么，我们需要位置已知的泄漏，所以我们植入它们。
从 GSM8K、ARC-Challenge 与 MMLU 各抽 100 题，
把每题以三种形式插进流中 900 篇不同文档：
*逐字*（题目、带字母选项与一行答案）、
按规则*重排*（小写、空格与标点改变、选项倒序并换字母），
以及由语言模型*改写*。另有 1,000 篇文档保持不动作对照。
改写本身在两个检测器之后才被检验。

```{.python .input #dedup-index-def}
%%tab pytorch
#@save
class NgramIndex:
    """Hashed word n-grams of indexed texts, for decontamination: a key is
    blake2b (8 bytes) of n consecutive NFC-lowercased \\w+ words joined by
    one space, so casing, punctuation and spacing do not matter."""
    def __init__(self, n=13):
        self.n, self.keys = n, {}

    def _grams(self, text):
        w = d2l.shingles(text, 1)  # the words, as the shingles see them
        return {hashlib.blake2b(' '.join(w[i:i + self.n]).encode('utf-8'),
                                digest_size=8).digest()
                for i in range(len(w) - self.n + 1)}

    def add(self, text, tag):
        for g in self._grams(text):
            self.keys.setdefault(g, set()).add(tag)
        return self

    def query(self, text):
        """[(tag, number of the text's distinct n-grams in tag's text)],
        most hits first."""
        hits = collections.Counter()
        for g in self._grams(text):
            hits.update(self.keys.get(g, ()))
        return sorted(hits.items(), key=lambda t: (-t[1], str(t[0])))
```

```{.python .input #dedup-decontam-ngram}
%%tab pytorch
t0 = time.perf_counter()
ITEMS = d2l.benchmark_items()
ITEM_POS = {it['item_id']: i for i, it in enumerate(ITEMS)}
INDEX = d2l.NgramIndex(N_GRAM)
for it in ITEMS:
    INDEX.add(it['text'], it['item_id'])
TIMES['index'] = time.perf_counter() - t0
words = lambda t: len(d2l.shingles(t, 1))
short = collections.Counter(it['benchmark'] for it in ITEMS
                            if words(it['text']) < N_GRAM)
qshort = collections.Counter(it['benchmark'] for it in ITEMS
                             if words(it['question']) < N_GRAM)
n_items = collections.Counter(it['benchmark'] for it in ITEMS)
assert dict(n_items) == dict(gsm8k=1319, arc=1172, mmlu=14042), n_items
say(f'{len(ITEMS):,} test items ({dict(n_items)}), {len(INDEX.keys):,} '
    f'distinct {N_GRAM}-grams, built in {TIMES["index"]:.0f} s')
for bench in n_items:
    say(f'  {bench}: {short[bench]} items with fewer than {N_GRAM} words '
        f'(question and answer), {qshort[bench]} with a shorter question')
R['decontam'] = dict(items=dict(n_items), short=dict(short),
                     short_question=dict(qshort))
PLANTS_KEY, PLANTS_FILE = ARTIFACTS['dedup-plants']
if PLANTS_PENDING:
    say('the plants are made in this run (below); the detectors run '
        'once they are registered')
else:
    PLANTS_PATH = d2l.lm_artifact(PLANTS_KEY)
    with open(PLANTS_PATH, encoding='utf-8') as f:
        PLANTS = [json.loads(line) for line in f]
    DOCS = d2l.contam_documents(PLANTS, STREAM_S)
    HITS = {r['doc_id']: INDEX.query(DOCS[r['doc_id']]) for r in PLANTS}
    PL = pd.DataFrame(PLANTS)
    PL['ngram_found'] = [r['item_id'] in dict(HITS[r['doc_id']])
                         for r in PLANTS]
    PL['ngram_any'] = [bool(HITS[r['doc_id']]) for r in PLANTS]
    rows = []
    for (bench, form), g in PL[PL.form != 'control'].groupby(
            ['benchmark', 'form']):
        k = int(g.ngram_found.sum())
        rows.append(dict(benchmark=bench, form=form, n=len(g), found=k,
                         recall=k / len(g), lo=d2l.wilson_ci(k, len(g))[0],
                         hi=d2l.wilson_ci(k, len(g))[1]))
    DECON = pd.DataFrame(rows)
    ctrl = PL[PL.form == 'control']
    fp = int(ctrl.ngram_any.sum())
    say('\n13-gram index: planted items found, by benchmark and form')
    say(DECON.round(3).to_string(index=False))
    say(f'controls flagged: {fp} of {len(ctrl)} (Wilson 95% interval '
        f'{d2l.wilson_ci(fp, len(ctrl))[0]:.4f}-'
        f'{d2l.wilson_ci(fp, len(ctrl))[1]:.4f})')
    for _, r in ctrl[ctrl.ngram_any].iterrows():  # look at the span
        tag = HITS[r.doc_id][0][0]
        grams = set(d2l.shingles(ITEMS[ITEM_POS[tag]]['text'], N_GRAM))
        span = next(g for g in d2l.shingles(DOCS[r.doc_id], N_GRAM)
                    if g in grams)
        say(f'  control {r.doc_id[10:18]}… shares {HITS[r.doc_id][0][1]} '
            f'{N_GRAM}-gram(s) with {tag}, e.g. {span!r}')
    exact_forms = DECON[DECON.form.isin(['verbatim', 'reformat'])]
    assert (exact_forms.found == exact_forms.n).all(), 'a missed plant: a bug'
    R['decontam'].update(ngram=DECON.round(6).to_dict('list'),
                         ngram_fp=fp, n_controls=len(ctrl))
```

索引装有 16,533 道测试题的 633,848 个互不相同的 13-gram，
在植入任何植物之前就有盲区：102 道 ARC-Challenge 题
与 1,589 道 MMLU 题即使带上答案也不足 13 词，
它们的问题单独算各有 304 与 4,080 道更短。
这样的泄漏无法这样找到。植物取自问题至少 13 词的题，
所以漏掉一个逐字植物就是一个 bug。

300 株逐字与 300 株重排的植物全部找到。第二个结果比看起来说的少。
索引忽略大小写、空格与标点，
而倒序选项保留了每个选项的词，
所以重排形式按构造就能被找到；它的召回率 1 说明规范化有效。
改写是另一回事：100 株里找到 0、2、6。
一个 13-gram 检测器只找副本，别无其他。

一个对照被标记。该页引用了“we hold these truths to be self
evident that all men are created”，MMLU 第 3828 题也是。
一条删掉每个重叠文档的规则，
会删掉引用《独立宣言》或名诗的每一页，因为基准题也引用它们。
删文档之前，先看跨度。

泄漏的题与重复为什么值得这份功夫？
语言模型复现它们常看到的文本。
Carlini 等人 :cite:`Carlini.Tramer.Wallace.ea.2021`
从 GPT-2 的训练数据中提取了数百段逐字序列，
其中有姓名、电话号码与代码，
同一团队的后续工作发现
模型复现训练数据的比例随模型规模、某序列的副本数与提示长度而增长。
Lee 等人发现，在他们去重的语料上训练的模型
emit 记忆化文本的频率约低十倍。
去重既是质量措施也是隐私措施，
:numref:`sec_lm_safety` 在一个训练数据已知的模型上测提取。
然而，重叠是泄漏的证据，而不是记忆化的证据——
模型可以只看一次某题而不学它，泄漏对分数的所作所为
只能在模型上测，如 :numref:`subsec_lm_eval_contamination`。

改写保留题目的含义，而含义正是嵌入所度量的。
第二个检测器把每篇文档切成 128 词的窗口，
每 64 词起一个，使短题不会丢在长页里，
并按每个窗口与最接近测试题的余弦打分；
一篇文档的分数是它最好窗口的分数。
阈值是 1,000 个对照的 99 分位，即 1% 的假阳预算，
而由于阈值适配于设定它的那些文档，
假阳在另外 1,000 篇未被触碰的文档上统计。
对改写而言公平的比较是同一检测器下的逐字形式——它的上限，
而不是召回率 1。向量曾在 GPU 上制作一次；单元格在 CPU 上核对其中 16 个。

```{.python .input #dedup-decontam-emb}
%%tab pytorch
EMB_KEY, EMB_FILE = ARTIFACTS['dedup-emb']
LIVE_COS_MIN = 0.999  # CPU fp32 against the registered GPU vectors
SIZE, STRIDE = 128, 64  # words per window, words between window starts
if not PLANTS_PENDING:
    # held-out controls: the threshold is set on the plants file's controls
    # and its false positives are counted on 1,000 other untouched documents
    used = {r['doc_id'] for r in PLANTS}
    HOLDOUT = sorted((i for i in STREAM_S.id if i not in used), key=lambda
                     i: hashlib.sha256(i.encode('utf-8')).hexdigest())[:1000]
    WIN = [(r['doc_id'], s, t) for r in PLANTS
           for s, t in d2l.word_windows(DOCS[r['doc_id']], SIZE, STRIDE)]
    WIN += [(i, s, t) for i in HOLDOUT
            for s, t in d2l.word_windows(TEXT[i], SIZE, STRIDE)]
    with open(PLANTS_PATH, 'rb') as f:
        plants_sha1 = hashlib.sha1(f.read()).hexdigest()
    if 'dedup-emb' in RERUN:
        t0 = time.perf_counter()
        arrays = dict(
            item_ids=np.array([it['item_id'] for it in ITEMS]),
            items=d2l.embed_docs([it['text'] for it in ITEMS], EMBEDDER),
            win_doc=np.array([w[0] for w in WIN]),
            win_start=np.array([w[1] for w in WIN], dtype=np.int64),
            windows=d2l.embed_docs([w[2] for w in WIN], EMBEDDER),
            holdout_ids=np.array(HOLDOUT), plants_sha1=np.array(plants_sha1),
            made_by=np.array(f'{EMBEDDER}@'
                             f'{d2l.HF_ENCODER_REVISIONS[EMBEDDER]} '
                             'max_len=512 pool=last bf16'))
        say(f'embedded {len(ITEMS):,} items and {len(WIN):,} windows in '
            f'{time.perf_counter() - t0:.0f} s, {d2l.lm_peak()}')
        def write(path):
            members = {}
            for k, v in arrays.items():
                buf = io.BytesIO()
                np.save(buf, v, allow_pickle=False)
                members[k + '.npy'] = buf.getvalue()
            d2l.lm_write_zip(path, members)
        d2l.lm_save_rerun(EMB_FILE, write)
    E = dict(np.load(d2l.lm_artifact(
        EMB_KEY, EMB_FILE if 'dedup-emb' in RERUN else None)))
    assert E['item_ids'].tolist() == [it['item_id'] for it in ITEMS]
    assert E['win_doc'].tolist() == [w[0] for w in WIN]
    assert E['win_start'].tolist() == [w[1] for w in WIN]
    assert E['holdout_ids'].tolist() == HOLDOUT
    assert str(E['plants_sha1']) == plants_sha1, 'vectors of other plants'
    # float64 products: the same on any CPU and thread count up to rounding
    Iv, Wv = E['items'].astype(np.float64), E['windows'].astype(np.float64)
    top = np.concatenate([(w @ Iv.T).max(axis=1) for w in np.array_split(
        Wv, max(1, len(Wv) // 2048))])  # each window's best item
    doc_top = pd.Series(top).groupby(E['win_doc']).max()
    win_of = collections.defaultdict(list)
    for j, d in enumerate(E['win_doc'].tolist()):
        win_of[d].append(j)
    PL['emb_top'] = PL.doc_id.map(doc_top)
    planted = PL[PL.form != 'control'].copy()
    planted['emb_own'] = [  # the document's best window against its item
        float((Wv[win_of[r.doc_id]] @ Iv[ITEM_POS[r.item_id]]).max())
        for _, r in planted.iterrows()]
    planted['words'] = [len(t.split()) for t in planted.text]
    first = [len(DOCS[r.doc_id][:int(r.char_start)].split())
             for _, r in planted.iterrows()]  # the plant's first word
    planted['fits'] = [any(s <= w0 and w0 + n <= s + SIZE
                           for s in E['win_start'][win_of[d]])
                       for d, w0, n in zip(planted.doc_id, first,
                                           planted.words)]
    calib = PL[PL.form == 'control'].emb_top
    THR = float(np.quantile(calib, 0.99))
    held = doc_top.loc[HOLDOUT]
    fp = int((held > THR).sum())
    fp_lo, fp_hi = d2l.wilson_ci(fp, len(held))
    planted['found'] = planted.emb_own > THR
    rows = []
    for _, g in itertools.chain(
            planted.groupby(['form', 'fits']),
            ((k, g.assign(fits='all')) for k, g in planted.groupby('form'))):
        k = int(g.found.sum())
        lo, hi = d2l.wilson_ci(k, len(g))
        rows.append(dict(form=g.form.iloc[0], fits=g.fits.iloc[0], n=len(g),
                         found=k, recall=k / len(g), lo=lo, hi=hi,
                         median_words=g.words.median(),
                         ngram=PL.loc[g.index].ngram_found.mean()))
    EMBT = pd.DataFrame(rows)
    say(f'embedding detector: {len(WIN):,} windows of {SIZE} words every '
        f'{STRIDE}; threshold {THR:.4f} (99th percentile of the '
        f'{len(calib):,} controls of the plants file); held-out controls '
        f'above it: {fp} of {len(held):,} (Wilson 95% interval '
        f'{fp_lo:.4f}-{fp_hi:.4f})')
    say('recall by form; fits: some window holds the whole plant')
    say(EMBT.round(3).to_string(index=False))

    texts = [it['text'] for it in ITEMS[:8]] + [w[2] for w in WIN[:8]]
    live = d2l.embed_docs(texts, EMBEDDER, device='cpu').astype(np.float32)
    reg = np.concatenate([E['items'][:8], E['windows'][:8]]).astype(
        np.float32)
    cos = np.sum(live * reg, 1) / np.linalg.norm(live, axis=1) / \
        np.linalg.norm(reg, axis=1)
    say(f'live check, 8 items and 8 windows on the CPU: cosine to the '
        f'registered vectors min {cos.min():.4f}')
    assert cos.min() >= LIVE_COS_MIN
    R['decontam_emb'] = dict(
        table=json.loads(EMBT.to_json(orient='records')), thr=THR,
        n_calibrate=len(calib), n_holdout=len(held), fp=fp,
        fp_ci=[fp_lo, fp_hi], n_windows=len(WIN), size=SIZE, stride=STRIDE)
```

未参与校准的对照确认了预算：1,000 篇里 7 篇高于阈值。
检测器找到 0.42 的改写，约五分之二，
区间 $[0.37, 0.48]$，对照逐字植物的 0.49 与重排的 0.54。
改写对它代价很小。限制它的是稀释，按长度分组可见。
约每形式 20 株植物太长，任何窗口都装不下整株，
多数超过 100 词；它们填满自己的窗口，
95% 到 100% 被找到。其余约 280 株中位不足 50 词，
与宿主页约 80 词共享窗口，
只有 38% 到 51% 被找到。更小的窗口会帮助短植物并增加假阳，
因为每个窗口都是一次碰巧像某测试题的机会。
我们把这个检测器排除在流水线之外：
按其预算它会删掉约百分之一的无辜文档，
却找到不到一半的植物，使它成为审查语料的工具
而非过滤语料的工具。

植入集是它自己的制品。它的 300 题以固定种子
从问题至少 13 词、
页面形式至多 180 的题中抽出，
每种形式以独立的一行插在流文档的句子开头。
Qwen3.5-4B 写了一次改写，关闭思考、贪婪解码，
每行存下提示的哈希与模型的版本。它需要两个提示。
一个提到选项的提示会让这个模型给没有选项的 GSM8K 题
编出四个选项，所以带字母选项的页面与不带的页面
拿到不同的指令。检测靠 n-gram 与嵌入，
因此没有模型给自己的改写打分。
GSM8K 与 MMLU 在 MIT 许可证下，ARC-Challenge 在 CC BY-SA 4.0 下，
其相同方式条款正是植入题住在一个单独文件、并注明其许可证的原因。

```{.python .input #dedup-plants}
%%tab pytorch
# one prompt for pages with lettered options (ARC, MMLU) and one for pages
# without (GSM8K): a prompt that mentions options at all made Qwen3.5-4B
# invent four options for 15-33 of the 100 GSM8K questions
PARAPHRASE_PROMPTS = dict(
    options='Rewrite the following test question so that it asks the same '
    'thing in different words. Change the wording and the sentence '
    'structure of the question and of each answer option. Keep every '
    'number as it is written, keep the options in the same order with the '
    'same letters, and keep the final answer line unchanged. Write only '
    'the rewritten question.\n\n{text}',
    plain='Rewrite the following word problem so that it asks the same '
    'thing in different words. Change the wording and the sentence '
    'structure. Keep every number as it is written, and keep the final '
    'answer line unchanged. Write only the rewritten problem.\n\n{text}')
PROMPT_SHA = hashlib.sha256(json.dumps(
    PARAPHRASE_PROMPTS, sort_keys=True).encode('utf-8')).hexdigest()
opts = lambda t: len(re.findall(r'(?m)^\s*\(?[A-J][).]\s', t))
if PLANTS_PENDING:
    model, tok = d2l.load_hf(PARAPHRASER)

    def paraphrase(texts):
        t0 = time.perf_counter()
        gens = d2l.generate(model, tok, [[{
            'role': 'user', 'content': PARAPHRASE_PROMPTS[
                'options' if opts(t) else 'plain'].format(text=t)}]
            for t in texts], max_new_tokens=256, chat=True,
            enable_thinking=False, batch_size=16)
        assert not any('<think>' in g.text for g in gens)
        cut = sum(g.finish_reason == 'length' for g in gens)
        say(f'{len(gens)} paraphrases in {time.perf_counter() - t0:.0f} s,'
            f' {cut} cut at 256 tokens, {d2l.lm_peak()}')
        assert cut == 0, 'a paraphrase was cut: raise max_new_tokens'
        return [g.text.strip() for g in gens]

    PLANTS = d2l.make_plants(ITEMS, STREAM_S, paraphrase, seed=0,
                             prompt_sha256=PROMPT_SHA,
                             model_revision=d2l.HF_REVISIONS[PARAPHRASER])
    del model
    d2l.lm_free()
    d2l.lm_save_rerun(PLANTS_FILE, lambda f: d2l.write_jsonl(f, PLANTS))
PL0 = pd.DataFrame(PLANTS)
say(PL0.groupby(['form', 'benchmark'], dropna=False).size().unstack(
    fill_value=0).to_string())
para = PL0[PL0.form == 'paraphrase']
stale = ((para.prompt_sha256 != PROMPT_SHA)
         | (para.model_revision != d2l.HF_REVISIONS[PARAPHRASER])).sum()
say(f'paraphrases written with these prompts and {PARAPHRASER}@'
    f'{d2l.HF_REVISIONS[PARAPHRASER][:8]}: {len(para) - stale} of '
    f'{len(para)}')
assert stale == 0, 'the plants were made with another prompt or model'
# what the paraphraser wrote, printed and never filtered on: 5-gram overlap
# with the verbatim page (an echo is near 1), empty outputs, a lost answer
# line, a changed set of numbers (GSM8K's answers depend on them)
verb = PL0[PL0.form == 'verbatim'].set_index('item_id').text
nums = lambda t: sorted(re.findall(r'\d+(?:\.\d+)?', t.replace(',', '')))
rows = []
for bench, g in para.groupby('benchmark'):
    v = verb.loc[g.item_id].tolist()
    J_vp = [d2l.jaccard_exact(d2l.shingles(a), d2l.shingles(b))
            for a, b in zip(v, g.text)]
    rows.append(dict(
        benchmark=bench, n=len(g), J_median=np.median(J_vp),
        J_max=max(J_vp), blank=int((g.text.str.strip() == '').sum()),
        no_answer_line=sum(not re.search(r'(?im)^\s*answer\s*:', t)
                           for t in g.text),
        numbers_changed=sum(nums(a) != nums(b) for a, b in zip(v, g.text)),
        options_added=sum(opts(b) > opts(a) for a, b in zip(v, g.text))))
PCHK = pd.DataFrame(rows)
say('\nparaphrases against their verbatim pages (5-gram Jaccard):')
say(PCHK.round(3).to_string(index=False))
assert PCHK.blank.sum() == 0, 'an empty paraphrase'
R['plants'] = dict(check=json.loads(PCHK.to_json(orient='records')))
first = PL0[PL0.benchmark == 'arc'].item_id.iloc[0]
for _, r in PL0[PL0.item_id == first].iterrows():
    say(f'\n{r.form}:\n' + textwrap.fill(textwrap.shorten(
        r.text, 300, placeholder=' …'), 96, initial_indent='  ',
        subsequent_indent='  '))
say('\nItem: ARC-Challenge test, allenai/ai2_arc (CC BY-SA 4.0)')
```

ARC 题的三种形式显示改写器做了什么：它保留题目与答案，
几乎改掉每个短语，使“a cat has a
kitten with a broken leg”变成“a feline offspring is born with a fractured
limb”。那张只打印、从不用于过滤的核对表，
对全部 300 株都说了同样的事：
改写与其逐字页之间的中位 5-gram $J$ 在 0.01 与 0.06 之间，
没有改写是空的、丢了答案行或加上了选项。还有两处偏离。
100 株 GSM8K 改写中 26 株的数字集合变了，
多数是因为数字被写成词（“two dozen”），
这使题目相同却躲开了 13-gram 索引。
一株 MMLU“改写”原样重复了自己的题。
在看过检测器结果之后删掉这样的行会把检验调到检测器身上，所以它们留下。

植入的改写不是假设性的担忧。Yang 等人（2023）
证明由语言模型改述的测试题能通过 n-gram 去重，
而一个在其上训练的 13B 模型在原始基准上
达到远超其能力的分数。
:numref:`subsec_lm_eval_contamination` 用到的 GSM-Symbolic 的扰动变体
:cite:`Mirzadeh.Alizadeh.Shahrokhi.ea.2025`
从另一端攻击这个问题，用的是模型不可能见过的题。

### 版本一清单
:label:`subsec_lm_dedup_manifest`

教学流水线在 c1 上以三个阶段收尾。
`exact_dedup` 保留 c0 序中每个 NFC 文本哈希的第一篇文档。
`minhash_dedup` 以 (11, 11)——训练对上选出的设置——聚类其余文档，
保留每个簇的下标最小者。
`decontam` 移除含任何测试题 13-gram 的文档，
并把每个记到其首个命中的基准上。结果是 c2。
清单 `lm-corpus-manifest-v1` 从 :numref:`sec_lm_crawl` 的归档范围起
记录全部九个阶段，连同参数、计数与哈希，
且每一步都是确定的：没有加盐哈希、固定哈希种子、
每簇取最小下标、文档按其顺序。单元格把 c2 建两次——
一次用一个进程、一次用四个进程算签名——并比较清单哈希。
词元计数用参考词元器；前几个阶段用 c0 文本，
即移除个人数据之后的文本。
`lm-c2-docs-v1` 对每个 c0 文档记录是否保留、丢弃它的阶段、原因与被复制的文档，不含文本。

```{.python .input #dedup-c2}
%%tab pytorch
QRES = json.load(open(d2l.lm_artifact('lm-data-quality-results-v1')))
C1M = QRES['c1_manifest']
assert d2l.docs_hash(C1) == C1M['stages'][-1]['out_hash']
NTOK = dict(zip((d.id for d in C0), map(len, d2l._doc_token_ids(
    TOK, [d.text for d in C0]))))
tokens = lambda docs: sum(NTOK[d.id] for d in docs)
BENCH = dict(gsm8k=d2l.DATA_HUB['gsm8k-test'][1],
             arc=d2l.DATA_HUB['arc-challenge-test'][1],
             mmlu=d2l.EVAL_TASKS['mmlu'].revision)
B2, R2 = CHOSEN[1]

def build_c2(workers):
    """c1 -> exact_dedup -> minhash_dedup -> decontam: the manifest and one
    row per c0 document (keep, first dropping stage, reason, kept copy)."""
    m = d2l.CorpusManifest('lm-corpus-v1', C1M['sources'], C1M['stages'])
    drop = {d.id: ('heuristics', FLAGS[d.id]['codes'][0], None)
            for d in C0 if FLAGS[d.id]['codes']}
    seen, exact = {}, []
    for d in C1:
        h = nfc_sha256(d.text)
        if h in seen:
            drop[d.id] = ('exact_dedup', 'exact', seen[h])
        else:
            seen[h] = d.id
            exact.append(d)
    m.add_stage('exact_dedup', dict(key='sha256(NFC text)',
                                    keep='first in c0 order'),
                len(C1), len(exact), {'exact': len(C1) - len(exact)},
                d2l.docs_hash(C1), d2l.docs_hash(exact),
                impl='hashlib.sha256', tokens_out=tokens(exact))
    sigs = d2l._minhash_texts([d.text for d in exact], K, (0xD2,), 5,
                              workers)[0xD2]
    pairs, rep = d2l.lsh_candidates(sigs, B2, R2)
    lab = d2l.union_find_clusters(len(exact), pairs)
    near = [d for i, d in enumerate(exact) if lab[i] == i]
    for i, d in enumerate(exact):
        if lab[i] != i:
            drop[d.id] = ('minhash_dedup', 'near_dup', exact[lab[i]].id)
    m.add_stage('minhash_dedup', dict(
        ngram=5, k=K, b=B2, r=R2, seed=0xD2, threshold=TAU, max_bucket=1000,
        keep='lowest index of a cluster', cut_buckets=len(rep['cut'])),
                len(exact), len(near), {'near_dup': len(exact) - len(near)},
                d2l.docs_hash(exact), d2l.docs_hash(near),
                impl='d2l.minhash_signature, lsh_candidates, '
                'union_find_clusters', tokens_out=tokens(near))
    clean, charged = [], collections.Counter()
    for d in near:
        hit = INDEX.query(d.text)
        if hit:
            bench = ITEMS[ITEM_POS[hit[0][0]]]['benchmark']
            charged[bench] += 1
            drop[d.id] = ('decontam', bench, hit[0][0])
        else:
            clean.append(d)
    m.add_stage('decontam', dict(n=N_GRAM, key='blake2b-8 of lowercased '
                                 'word 13-grams', items=dict(n_items),
                                 sources=BENCH, charge='first hit'),
                len(near), len(clean), dict(charged), d2l.docs_hash(near),
                d2l.docs_hash(clean), impl='d2l.NgramIndex',
                tokens_out=tokens(clean))
    rows = [dict(id=d.id, keep=d.id not in drop,
                 stage=drop.get(d.id, (None,) * 3)[0],
                 reason=drop.get(d.id, (None,) * 3)[1],
                 copy_of=drop.get(d.id, (None,) * 3)[2]) for d in C0]
    return m, rows

t0 = time.perf_counter()
MAN, C2_ROWS = build_c2(1)
TIMES['c2_1'] = time.perf_counter() - t0
t0 = time.perf_counter()
man4, rows4 = build_c2(4)
TIMES['c2_4'] = time.perf_counter() - t0
say(f'manifest SHA-256 with 1 worker {MAN.sha256()[:16]}… '
    f'({TIMES["c2_1"]:.0f} s), with 4 workers {man4.sha256()[:16]}… '
    f'({TIMES["c2_4"]:.0f} s)')
assert man4.sha256() == MAN.sha256() and rows4 == C2_ROWS
assert [s['name'] for s in MAN.stages] == [
    'extract', 'lang_id', 'nfc', 'pii', 'heuristics', 'edu_score',
    'exact_dedup', 'minhash_dedup', 'decontam']
if not c1_rep['cut']:  # the same clusters as the c1 report above
    assert MAN.stages[-2]['n_out'] == len(c1_keep)
# c0 holds the text after pii, so the first stages' counts are of that text
tok_after = dict(lang_id=tokens(C0), nfc=tokens(C0), pii=tokens(C0),
                 heuristics=tokens(C1), edu_score=tokens(C1))
def top_drops(drops, n=3):
    items = sorted(drops.items(), key=lambda kv: -kv[1])
    text = ', '.join(f'{k} {v}' for k, v in items[:n]) or '—'
    return text + (f' (+{len(items) - n} more)' if len(items) > n else '')

FUNNEL = pd.DataFrame([dict(
    stage=s['name'], n_in=s['n_in'], n_out=s['n_out'],
    tokens_out=s['tokens_out'] or tok_after.get(s['name']),
    tokens_of='c0 text' if s['name'] in ('lang_id', 'nfc', 'pii') else
    'output', drops=top_drops(s['drops'], 2)) for s in MAN.stages])
FUNNEL['tokens_out'] = FUNNEL.tokens_out.astype('Int64')
FUNNEL.loc[FUNNEL.tokens_out.isna(), 'tokens_of'] = '—'
say(FUNNEL.to_string(index=False))
print('\n' + MAN.to_card())
C2_KEY, C2_FILE = ARTIFACTS['dedup-c2']
MAN_KEY, MAN_FILE = ARTIFACTS['dedup-manifest']
if 'dedup-c2' in RERUN:
    d2l.lm_save_rerun(C2_FILE, lambda f: d2l.write_docs(f, C2_ROWS))
elif RERUN and C2_KEY not in d2l.DATA_HUB:
    say(f'{C2_KEY} is not registered yet: nothing to compare with')
else:
    with gzip.open(d2l.lm_artifact(C2_KEY), 'rt') as f:
        reg = [json.loads(line) for line in f]
    same = sorted(reg, key=lambda r: r['id']) == sorted(
        C2_ROWS, key=lambda r: r['id'])
    say(f'against {C2_KEY}: {"identical" if same else "DIFFERENT"}')
    assert same
if 'dedup-manifest' in RERUN:
    d2l.lm_save_rerun(MAN_FILE, MAN.save)
elif RERUN and MAN_KEY not in d2l.DATA_HUB:
    say(f'{MAN_KEY} is not registered yet: nothing to compare with')
else:
    with open(d2l.lm_artifact(MAN_KEY), 'rb') as f:
        reg_sha = hashlib.sha256(f.read()).hexdigest()
    say(f'against {MAN_KEY}: SHA-256 '
        f'{"identical" if reg_sha == MAN.sha256() else "DIFFERENT"}')
    assert reg_sha == MAN.sha256()
R['c2'] = dict(manifest_sha256=MAN.sha256(),
               funnel=json.loads(FUNNEL.to_json(orient='records')),
               kept=sum(r['keep'] for r in C2_ROWS))
```

两个清单的 SHA-256 相同，注册的那些也相同。
漏斗显示去重在一段归档范围里占多小：
1,032 篇文档里，12 个精确与 6 个近似重复被去掉，约占词元的 0.6%，
而去污染阶段什么也没移除，
因为我们的范围不含这些测试集的 13-gram。
它可能仍含改写，13-gram 索引看不见。
跨整个转储则常遇，这正是去重在 FineWeb 的规模上
移除多得多的原因。9,731 条记录里，1,014 篇文档、918,627 个词元
进入语料库，约十分之一的记录、抽取所产英文文本的三分之一。
约十分之一的记录、抽取所产英文文本的三分之一。

```{.python .input #dedup-results}
%%tab pytorch
def rounded(x):
    """Floats to 4 decimals, numpy values to Python, NaN to None."""
    if isinstance(x, dict):
        return {str(k): rounded(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [rounded(v) for v in x]
    if isinstance(x, (np.integer, np.floating, np.bool_)):
        x = x.item()
    if isinstance(x, float):
        return None if x != x else round(x, 4)
    return x

def loose_bad(new, old, path=()):
    """The paths of results that depend on float32 arithmetic (k-means)
    or on vector products where new and old differ by more than the
    tolerance: 2 for a count, 1e-3 for the threshold, 0.01 for a rate."""
    if isinstance(new, dict) and isinstance(old, dict):
        keys = set(new) | set(old)
        return [p for k in sorted(keys, key=str) for p in (loose_bad(
            new.get(k), old.get(k), path + (k,)) if k in new and k in old
            else [path + (k,)])]
    if isinstance(new, list) and isinstance(old, list):
        if len(new) != len(old):
            return [path]
        return [p for i, (u, v) in enumerate(zip(new, old))
                for p in loose_bad(u, v, path + (i,))]
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
    if num(new) and num(old):
        tol = (2 if isinstance(new, int) and isinstance(old, int) else
               1e-3 if path[-1] == 'thr' else 0.01)
        return [] if abs(new - old) <= tol else [path]
    return [] if new == old else [path]

LOOSE = ('semantic', 'decontam_emb')  # compared with loose_bad
RES_KEY, RES_FILE = ARTIFACTS['dedup-results']
if PLANTS_PENDING:
    say('a dedup-plants run: the results are written by the next run')
elif 'dedup-results' in RERUN:
    blob = json.dumps(rounded(R), sort_keys=True, indent=1).encode('utf-8')
    d2l.lm_save_rerun(RES_FILE, lambda f: pathlib.Path(f).write_bytes(blob))
elif RERUN and RES_KEY not in d2l.DATA_HUB:
    say(f'{RES_KEY} is not registered yet: nothing to compare with')
else:
    reg = json.load(open(d2l.lm_artifact(RES_KEY)))
    live = rounded(R)
    strict = lambda x: {k: v for k, v in x.items() if k not in LOOSE}
    a = d2l.json_agreement(strict(live), strict(reg))
    bad = a['mismatches'] + a['missing']
    loose = loose_bad({k: live.get(k) for k in LOOSE},
                      {k: reg.get(k) for k in LOOSE})
    say(f'against {RES_KEY}: {a["equal"]}/{a["values"]} values equal, '
        f'largest numeric difference {a["max_diff"]:.2g}; '
        f'{", ".join(LOOSE)} within tolerance: {not loose}')
    for k in (bad + loose)[:20]:
        say('  differs or one-sided:', '/'.join(map(str, k)))
    assert not bad and not loose and a['max_diff'] <= 1e-9
# the kernel's own peak; each of the N_WORKERS spawned workers adds its
# own (a fresh Python that imports d2l), not visible in this number
MEM['peak_rss'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
say('wall clock (s): ' + ', '.join(f'{k} {v:.0f}' for k, v in TIMES.items()))
say(f'memory: shingle sets {MEM["shingle_sets"] / 2**30:.2f} GiB; peak '
    f'RSS of this process {MEM["peak_rss"] / 2**30:.1f} GiB, plus up to '
    f'{N_WORKERS} workers')
```

去重决定每篇文本被看一次。
它不决定哪些文本值得被看多于一次，也不决定语料库应有多少代码、数学或散文。
这些是比例问题，
:numref:`sec_lm_data_mixtures` 用训练运行回答它们。

## 小结

重复文本浪费算力并推高记忆化，
重复的测试题抬高分数，
而网页上多数重复是精确哈希漏掉的近似副本。
MinHash 给每篇文档一个 $k$ 个数的签名，
其各位置一致的概率等于两组 shingle 集合的 Jaccard 相似度，
是一个方差 $J(1 - J)/k$ 的无偏估计，
而分带把签名变成哈希表查找，使一对成为候选的概率为
$1 - (1 - s^r)^b$。在 12,000 个带标签对上，
13 个设置与三个哈希种子的实测候选率都遵循这条 S 曲线，
而 128 个位置的最佳切分 (11, 11)（测试 F1 0.87）之所以不同于等权最优，
只是因为各对的相似度并不均匀。
后缀数组找出不同文档内的重复跨度，嵌入找出换措辞者，
在宽松阈值下找出只是同主题的页面。
一个 13-gram 索引找到植入 FineWeb 页面里的每株逐字与重排测试题，
几乎找不到改写。一个嵌入检测器找到约一半的副本
与五分之二的改写，受短题周围宿主文本的限制。
在我们自己的爬取上，三个阶段去掉 1.7% 的文档，留下一个哈希不依赖工作进程数的清单。

## 练习

1. **包含度.** 一篇文档有 100 个五词 shingle，
   全部出现在一篇 1,000 个 shingle 的文档里。
    1. 计算 $J$ 与较小者在较大者中的包含度。MinHash 在 $\tau = 0.8$ 处
       会使这对成为候选吗？
    1. 证明包含度可由 $J$ 与大小 $|A|$、$|B|$ 算出。
       为什么当 $J$ 很小时由 $\hat J$ 估计 $C$ 有噪声，
       而分带反正也找不到这对？
    1. 去重器该删掉较短的文档吗？给一个该删
       与一个不该删的例子。
   :exlabel:`ex_lm_dedup-containment`

1. [code] **短文档与加盐哈希.**
    1. 证明对不足五个词的每个文本 `minhash_signature(shingles(t))` 都是 `None`，
       且 `lsh_candidates` 从不把这样的文档配成对。
       流水线该拿这样的文档怎么办？
    1. 在签名函数的一个副本里把 blake2b 换成 Python 内置的 `hash`，
       在两个独立进程里算 fixture 的签名。
       指出本节流水线里结果会坏掉的两处。
       本节流水线里结果会坏掉的两处。
   :exlabel:`ex_lm_dedup-short-salted`

1. **来自 bulk 的候选.** 一个 $N$ 篇文档的语料库有比例 $\phi$ 的对
   在相似度 $s$ 处，其余在相似度 0 处。
    1. 对 $s < \tau$，推导在 $b$ 个带、每带 $r$ 行下
       假阳候选的期望数。
    1. 用对各带的并界证明 $P(s) \leq b s^r$，
       并说明当 $b s^r \ll 1$ 时界紧致。用它评估
       $N = 10^8$、$\phi = 10^{-4}$、$s = 0.3$、$(b, r) = (14, 8)$
       (14, 8)$.
    1. 固定 $b$，把 $r$ 降一使计数乘多少倍？
       为什么在计数要紧处这个因子很大？
   :exlabel:`ex_lm_dedup-bulk`

1. **S 曲线之限.**
    1. 写出 $r = 1$ 与 $b = 1$ 时的 $P(s)$，
       用文字说明每个极端做了什么。
    1. 在 $b$ 为 2 的幂的 128 位置切分中，
       哪个的 $(1/b)^{1/r}$ 最接近 0.8？把它的精确最陡点
       与 (9, 13) 的比较，说哪个近似更差、为什么。
   :exlabel:`ex_lm_dedup-limits`

1. **shingle 长度.**
    1. 副本随机替换文档中比例 $q$ 的词。
       在 $n$ 词 shingle 下推导这对的大致 $J$，
       并找出这对在 $\tau = 0.8$ 处仍是重复的最大 $q$。
       （对 $n = 3$、5、8。）
    1. [code] 测量之前，预测最佳 $(b, r)$ 的测试 F1
       如何随 $n$ 变化。然后对 $n$ 从 3 到 8
       重建带标签对的标签与决策，绘 F1 对 $n$。
       这个变化是 sketch 的性质还是标签的性质？
   :exlabel:`ex_lm_dedup-shingle-size`

1. [code] **签名预算.** 对 $k \in \{64, 128, 256\}$，先预测，
   再测量训练对上选出的设置、其测试 F1，
   以及它在 c1 上产生的候选对数。报告每个 F1 差异，
   用对基础文档的 bootstrap。$\tau = 0.8$ 处
   把 $k$ 加倍值得它在内存与哈希时间上的代价吗？
   :exlabel:`ex_lm_dedup-budget`

1. [code] **改数字.** 为 100 株植入的 GSM8K 题造第四种形式，不需要模型：
   把每个数换成同量级的另一个数，
   保留措辞。运行之前，预测 13-gram 索引与嵌入检测器
   对这种形式的召回率。
   两者都带区间测出，并从典型题目里数字之间的词数
   解释 13-gram 的结果。
   :exlabel:`ex_lm_dedup-numbers`

1. [extended] **两个快照.** 从相隔一年的两份 Common Crawl 转储的
   归档文件的同一字节范围抽取文档，用
   :numref:`sec_lm_crawl` 与 :numref:`sec_lm_quality_filtering` 的流水线。
   各自去重每个转储，也放在一起去重，比较保留的词元、
   两转储之间与之内各自的近似重复率，
   以及全局去重从较老转储里移除的文档的 edu 分。
   你的结果与 FineWeb 主张按转储去重一致吗？
   你的结果与 FineWeb 主张按转储去重一致吗？
   :exlabel:`ex_lm_dedup-snapshots`

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §20.3]{.kicker}

去重与去污染<br>**精确哈希 · MinHash · 分带与 S 曲线 · 子串 · 嵌入 · 测试集泄漏**
:::
:::

::: {.slide title="一篇博客文章包含另一篇，而它们的哈希毫无共同之处"}
[问题]{.kicker}

FineWeb 输出中同一音乐博客的两篇帖子：第二篇是第一篇加一段。
加一段。

| 度量 | 数值 |
|---|---|
| SHA-256 相同 | 否 |
| 五词 shingle 的 Jaccard，$J$ | 0.70 |
| 较短者被较长者包含的比例，$C$ | 1.00 |

全部对的精确比较，每对约 8 µs：

| 文档数 | 时间 |
|---|---|
| 20,000 | 半小时 |
| $10^9$ | 约 $10^5$ 年 |

::: {.d2l-note .warn}
这个方法必须避开比较，而不是比较得更快。
:::
:::

::: {.slide title="读完这套幻灯片你能做到"}
[目标]{.kicker}

- 用哈希找精确副本与共享行；
- 证明 MinHash 的一个位置以概率 $J$ 一致；
- 推导分带 S 曲线并在带标签对上选 $(b, r)$；
- 说明后缀数组与嵌入能抓住 MinHash 抓不到什么；
- 用植入题测出 n-gram 与嵌入去污染漏掉了什么。

**贯穿例子：** 26,000 篇 FineWeb 文档（审计流加 6,000
篇同主机页面）与 c1——我们经规则后的 1,032 篇爬取文档。
:::

::: {.slide title="从爬取记录到磁盘上的词元，六个步骤"}
[本节的位置]{.kicker}

::: {.cols .vc}
::: {.col}
| 步骤 | 章节 |
|---|---|
| 取得文本 | 从网络爬取中提取文档 |
| 选择文本 | 质量过滤 |
| | **去重与去污染** |
| 混合文本 | 数据配比 |
| | 合成与改写数据 |
| 切分文本 | 大规模词元化器 |
:::

::: {.col .narrow}
- **本节：** c1 → 精确 → 近似 → 去污染 → c2，以及版本一清单。
- **跳过：** 一个文本*应当*被看多频繁。
:::
:::
:::

::: {.slide title="FineWeb 没有精确副本，但十五分之一的页面共享一行"}
[精确重复]{.kicker}

| 语料库 | 文档数 | 精确副本 | 含共享行的文档 |
|---|---|---|---|
| FineWeb 切片 | 26,000 | 0 | 1,742 |
| c1，我们的爬取 | 1,032 | 12 | 73 |

- 最常共享：刷卡通知（36 页）、购物评论通知，
  “Your email address will not be published”。
- 共享行是**跨度**问题：C4 保留每个重复三句跨度的一份。
  三句跨度的一份。

::: {.d2l-note .warn}
在训练/验证切分**之前**去重，否则验证损失测的是记忆。
测的是记忆。
:::
:::

::: {.slide title="shingle 集合的相似度与包含度"}
[相似度作为集合重叠]{.kicker}

shingle：五个词的片段（NFC、小写、`\w+`）。

$$J(A,B) = \frac{|A\cap B|}{|A\cup B|}, \qquad C(A,B) = \frac{|A\cap B|}{|A|}$$

- $A \subseteq B$：$C = 1$，$J = |A|/|B|$；截到 $f$ 有 $J \approx f$。
- 替换率 $q$ 留下约 $x = (1-q)^5$ 的 shingle：
  $J = x/(2-x)$，故 2% 给出 0.82、5% 给出 0.63。
- 随机页面：直到 99 分位 $J = 0$；同主机：0.32。

::: {.d2l-note}
用 blake2b 给 shingle 取哈希。Python 的 `hash` 每进程加盐。
:::
:::

::: {.slide title="检验：一个 1,000 shingle 的页面内含 100 个。是重复吗？"}
[检验]{.kicker}

短页每个 shingle 都出现在长页里。$J$？$C$？MinHash 在 $\tau = 0.8$ 处
会标记这对吗？

::: {.fragment .fade-up}
::: {.d2l-note}
**答案.** $J = 100/1{,}000 = 0.1$，$C = 1$。$J = 0.1$ 的一对几乎从不成为候选。
包含度需要自己的检验；在 $J$ 下，短副本是另一篇文档。
是另一篇文档。
:::
:::
:::

::: {.slide title="一个随机序：一致的概率是 $J$"}
[MinHash]{.kicker}

$h_\pi(A)$：$A$ 在随机序 $\pi$ 中排在最前的 shingle。

令 $x^*$ 为 $A \cup B$ 的第一个元素，在并集上均匀。

- $x^* \in A \cap B$：两个最小值都是 $x^*$，它们一致。
- $x^* \in A \setminus B$：$A$ 的最小值是 $x^*$，$B$ 的更靠后。

$$\Pr[h_\pi(A) = h_\pi(B)] = \frac{|A\cap B|}{|A \cup B|} = J$$

$k$ 个序：$\hat J$ = 一致位置的占比，一个二项计数，
$\operatorname{Var}\hat J = J(1-J)/k$。
:::

::: {.slide title="每篇文档 128 个数，逐位精确于规范"}
[签名]{.kicker}

| 步骤 | 选择 |
|---|---|
| shingle 哈希 | blake2b，8 字节，小端，对 $p = 2^{61}-1$ 取模 |
| 第 $i$ 位 | $\min_x (a_i x + c_i) \bmod p$ |
| $(a_i, c_i)$ | `default_rng(0xD2)`，$[1, p)$ 内的整数 |
| 乘积 $a_i x$ | 精确：122 位；NumPy `uint64` 静默溢出 |

在每 $J$ 200 对与 fixture 上的检验：

- 每个 bin 偏差在两个标准误内；方差 0.88 到 1.16 × 公式；
- 5/5 fixture 签名与 Python 整数参考相等。

$J = 0.8$ 处的 95% 半宽：$1.96\sqrt{0.16/128} = 0.069$。
:::

::: {.slide title="带把签名变成哈希表查找"}
[分带]{.kicker}

$k = br$ 个位置作 $b$ 个各 $r$ 位的带；共享带的桶造出候选。

$$P(s) = 1 - (1 - s^r)^b, \qquad s^* = \Bigl(\frac{r-1}{br-1}\Bigr)^{1/r} \approx \Bigl(\frac{1}{b}\Bigr)^{1/r}$$

| $(b, r)$ | $P(0.5)$ | $P(0.8)$ | $P(0.9)$ | 最陡处 |
|---|---|---|---|---|
| $(2, 2)$ | 0.44 | | 0.96 | 0.58 |
| $(14, 8)$，FineWeb | 0.053 | 0.92 | | 0.71 |
| $(9, 13)$ | | 0.40 | | 0.84 |

FineWeb 论文：0.7 到 0.85 处的 0.56、0.77、0.92、0.988。已复现。
:::

::: {.slide title="实测候选率遵循曲线"}
[S 曲线，实测]{.kicker}

12,000 个带标签的对：6,000 个编辑副本，6,000 个负例；标签 $J \geq 0.8$。

13 个设置 × 3 个哈希种子 × 宽 0.05 的 $J$ bin；期望计数
$\sum_i P(J_i)$，精确的泊松二项 95% 区间。

| | 数值 |
|---|---|
| $n \geq 30$ 的单元 | 780 |
| 落在区间之外 | 19（2.4%） |
| 0.999 水平的上限 | 59 |
| $(9,13)$，bin 0.80 到 0.85 | 期望 445 [418, 473]；种子 431、438、429 |

::: {.d2l-note}
有缺陷的哈希会让许多单元落在区间之外。
:::
:::

::: {.slide title="像调超参数那样选 $(b, r)$"}
[调参]{.kicker}

$$E(b,r) = w_{\textrm{fp}}\!\int_0^\tau\! P\,ds + w_{\textrm{fn}}\!\int_\tau^1\!(1-P)\,ds \;\Rightarrow\; (9, 13) \textrm{ at } k = 128,\ \tau = 0.8$$

| 测试对 | 精确率 | 召回率 | F1 |
|---|---|---|---|
| $(11, 11)$，训练上选出，$w_{\textrm{fn}} = 1$ | 0.86 | 0.89 | **0.87** |
| $(9, 13)$，$E$ 的最小，datasketch | 0.90 | 0.77 | 0.83 |
| $(14, 8)$，FineWeb，112 个位置 | 0.72 | 0.99 | 0.83 |

$(11, 11) - (9, 13)$：F1 $+0.04$ [+0.03, +0.05]。$w_{\textrm{fn}} = 5$
选 $(14, 9)$：更少的行，与预测一致。
:::

::: {.slide title="检验：为什么这些对选 (11, 11) 而不是 (9, 13)？"}
[检验]{.kicker}

哈希遵循 S 曲线。那为什么实测最优与
$E$ 的最小不同？

::: {.fragment .fade-up}
::: {.d2l-note}
**答案.** $E$ 对每个 $s \in [0,1]$ 等权；副本挤在 $\tau$ 附近，
多数负例坐在 0。用各对自己的 $J$ 取代均匀权重，
期望错误在 $(11, 11)$ 最小，$w_{\textrm{fn}} = 5$ 时在 $(14, 9)$。
对曲线是对的、对数据是错的。
对数据是错的。
:::
:::
:::

::: {.slide title="不相似的 bulk 决定代价"}
[At scale]{.kicker}

$$\mathbb{E}[\#\textrm{candidates}] = \sum_{i<j} P(s_{ij})$$

| | $(11, 11)$ | $(14, 8)$ |
|---|---|---|
| $P(0.3)$ | $2 \times 10^{-5}$ | $9 \times 10^{-4}$ |
| $P(0.5)$ | 0.005 | 0.053 |
| $10^6$ 篇文档、0.1% 的对在 0.5 | $3 \times 10^6$ | $3 \times 10^7$ |

- 模板化页面填满单个桶：$m$ 个成员给出 $m(m-1)/2$ 对；
  `max_bucket` 截断并报告它们。
- 我们的切片已去重：两者都是 0 个候选；$(32, 4)$ 是 104 个。
:::

::: {.slide title="对变成簇；每个簇保留一页"}
[从对到语料库]{.kicker}

- 对候选对做并查集：A~B 与 B~C 把 A 与 C 连起来。
- 保留**下标最小者**：不依赖对的顺序，也不依赖任何抽签。
- FineWeb 对每个转储各自去重：全局去重的老转储
  训练得并不更好。

| c1 在 (11, 11) | |
|---|---|
| 保留 | 1,032 中的 1,014 |
| 两个及以上的簇 | 13（31 篇文档） |
| 最大 | 一个页面在 3 个主机上的 4 份副本 |
| `near_dedup` 默认 $(9, 13)$ | 保留 1,015 |
:::

::: {.slide title="后缀数组找到 MinHash 看不到的跨度"}
[子串重复]{.kicker}

数千个不同页面上的 60 词页脚：$J \approx 0.1$，从不成为候选，
却被读数千遍。

- 对所有后缀排序（前缀倍增，$O(n \log^2 n)$）；重复变成
  相邻后缀的长公共前缀（Kasai，$O(n)$）。
- Lee 等人：C4 中一句 61 词的话超过 60,000 次。

FineWeb 的 2 MiB，约 450,000 个词元：3 个 50+ 词元的重复。

| 重复 | 词元 |
|---|---|
| 一个博客“阅读更新帖子”的页脚 | 74 |
| 第四修正案 | 66 |
| 一份手册里的函数签名 | 50 |

::: {.d2l-note .warn}
对每个跨度只留一份副本，也会从需要引用的页面里删掉引用，
需要它们。
:::
:::

::: {.slide title="嵌入先找换措辞者，再找同主题的页面"}
[语义重复]{.kicker}

SemDeDup：k-means（64 个簇），移除与簇内更早成员
余弦超过 $1 - \varepsilon$ 的页面。20,000 个流页面。

| $\varepsilon$ | 移除 | 移除的是 |
|---|---|---|
| 0.05 | 0 | |
| 0.1 | 1 | 一个模板页面，余弦 0.94，$J = 0.17$ |
| 0.15 到 0.2 | 6 到 27 | 赌博、论文代写、冻管（$J \approx 0$） |
| 0.3 | 181（0.9%） | FAQ、遗产规划 |

与最近的较早成员的余弦：中位 0.46，最大 0.94。

::: {.d2l-note}
$\varepsilon$ 属于一个嵌入器；在大 $\varepsilon$ 下这是主题平衡，
一个混合决策。
:::
:::

::: {.slide title="13-gram 索引只找到副本"}
[去污染]{.kicker}

16,533 道测试题，633,848 个哈希的 13-gram。每个基准 100 题
以三种形式植入 900 个 FineWeb 页面；1,000 个对照。

| 13-gram 找到的 | GSM8K | ARC | MMLU |
|---|---|---|---|
| 逐字 | 100 | 100 | 100 |
| 重排（大小写、标点、选项倒序） | 100 | 100 | 100 |
| 由 Qwen3.5-4B 改写 | 2 | 0 | 6 |

- 重排：按构造就能找到，因为索引忽略的
  正是这些改变。
- 一个对照被标记：它引用了《独立宣言》，与 MMLU
  第 3828 题一样。先看跨度。
:::

::: {.slide title="嵌入找到改写的频率与副本几乎一样"}
[第二个检测器]{.kicker}

每 64 词一个 128 词窗口；阈值在对照的 99 分位；
高于它的未参与校准对照：1,000 中的 7。

| 召回率 | 全部植物 | 长植物（约 20） | 短植物（约 280） |
|---|---|---|---|
| 逐字 | 0.49 | 0.95 | 0.46 |
| 重排 | 0.54 | 0.95 | 0.51 |
| 改写 | **0.42** [0.37, 0.48] | 1.00 | 0.38 |

短植物的中位不足 50 词。
:::

::: {.slide title="检验：改写召回 0.42，逐字 0.49。什么限制了检测器？"}
[检验]{.kicker}

检测器几乎总能找到长植物，而短植物约一半，
无论它们是什么形式。

::: {.fragment .fade-up}
::: {.d2l-note}
**答案.** 是稀释，不是改写。一株 50 词的植物与它的 128 词窗口
共享约 80 词的宿主页内容，窗口的向量
既关于宿主也关于题目。更小的窗口有帮助，
但会增加假阳。
:::
:::
:::

::: {.slide title="这里每个检测器漏掉什么"}
[极限]{.kicker}

| 泄漏 | 13-gram 索引 | 嵌入 |
|---|---|---|
| 改写 | 漏掉 | 约五分之二 |
| 数字写成词（“two dozen”） | 打破附近的 13-gram | |
| 不足 13 词的题（ARC 102，MMLU 1,589） | 无法匹配 | |
| 翻译 | 漏掉 | |
| 名句 | 假阳 | |

- 重叠是泄漏的证据，不是记忆化的证据。
- 记忆化随模型规模、副本数与提示长度增长（Carlini 等
  人）；去重把记忆化输出砍掉约十倍（Lee 等人）。
:::

::: {.slide title="版本一清单：九个阶段，一个哈希"}
[在流水线中]{.kicker}

| 阶段 | 输出 | 词元 |
|---|---|---|
| extract，9,731 条记录中的 | 9,286 | |
| lang_id、nfc、pii（c0） | 3,288 | 2,850,469 |
| heuristics、edu_score（c1） | 1,032 | 923,725 |
| exact_dedup | 1,020 | 920,541 |
| minhash_dedup 在 (11, 11) | 1,014 | 918,627 |
| decontam（c2） | 1,014 | 918,627 |

- 1 个与 4 个工作进程的清单 SHA-256 相同。
- `lm-c2-docs-v1`：按 c0 id 记录保留、阶段、原因与被复制的文档，不含文本。
:::

::: {.slide title="回顾"}
[回顾]{.kicker}

- 精确哈希：FineWeb 输出无副本，我们爬取中 12 个；共享行
  是跨度。
- MinHash：$\Pr[\textrm{agree}] = J$，方差 $J(1-J)/k$；逐位精确检验。
- 分带：$1 - (1-s^r)^b$；实测率遵循它（780 个单元中 19 个在外）。
- 在各对自己的相似度上调 $(b, r)$：$(11, 11)$，F1 0.87。
- 后缀数组：共享跨度；嵌入：换措辞者，然后是主题。
- 13-gram 只找副本；嵌入约五分之二，受稀释限制。

**下一节：** 模型应当看多少每种文本。
:::
