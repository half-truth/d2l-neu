# 稀疏、稠密与近似检索
:label:`sec_lm_retrieval`

在 :numref:`sec_lm_text_embeddings` 结尾，我们已经有一个嵌入器：它能把几乎回答本书中任何问题的段落放进与问题向量最近的十个之内。我们用最简单的办法找到这些段落——把问题的向量与每个段落的向量逐一比较：对一本书而言，只是一次矩阵乘法。还有两个疑问没有解决。同一个乘积能否胜任一个图书馆——那里每个问题都要读取所有存储的向量？再说，一个点名某个函数（如 `load_array`）的问题又当如何？向量记录的是一个段落关于什么，它可能偏爱一个只是讨论该主题的段落。

搜索引擎在神经网络出现之前很久就遇到了这两个问题。对于精确的词，它们构建了词索引：为每个词列出包含它的段落，并用 BM25 给这些段落排序——这是 1990 年代中期的一条规则，至今仍是 Lucene 搜索库的默认值。对于规模问题，它们放弃了精确性：一个*近似最近邻*索引只看一小部分向量，并接受它有时会漏掉最近的那一个。我们在 :numref:`sec_lm_text_embeddings` 里已经见过 BM25——它是找到 96% 问题的下限；本节把它展开。

两个老答案依然成立。词索引与向量索引在不同的问题上失败，所以一个好的检索器两者都保留：合并它们的排名，再由一个较慢的模型对最靠前的少数重排。对大型集合，一个近似索引以少量召回率换取大量速度与内存。我们逐一构建这些部件，最后得到本部分其余章节所调用的那个检索器。

先来四个设置单元格，初读时可以跳过。它们固定了本章的嵌入器 Qwen3-Embedding-0.6B 与 Qwen3-Reranker-0.6B——后者把问题与段落放在一起阅读。耗时数分钟才算出来的结果连同其设置一起存储；设置 `D2L_RERUN` 可重新生成它们。

```{.python .input #retrieval-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #retrieval-extras}
%%tab pytorch
import bm25s
import collections
import faiss
import hashlib
import json
import os
import pandas as pd
import platform
import pytrec_eval
import re
import time
import transformers
import warnings
```

```{.python .input #retrieval-config}
%%tab pytorch
EMB, RERANKER = d2l.DEFAULT_EMBEDDER, 'Qwen/Qwen3-Reranker-0.6B'
GPU = torch.cuda.is_available()
SMALL = not GPU  # the CPU path: fewer questions embedded and reranked live
DTYPE, DEVICE = (torch.bfloat16, 'cuda') if GPU else (torch.float32, 'cpu')
ARTIFACTS = {  # name: (stored key, the file a regeneration writes)
    'ret-stress-emb': ('lm-enc-r3-stress-emb-v1', 'lm-enc-r3-stress-emb.npz'),
    'ret-rerank': ('lm-enc-ret-rerank-v2', 'lm-enc-ret-rerank.json'),
    'ret-ann': ('lm-enc-ann-v1', 'lm-enc-ann.json')}
RERUN = d2l.lm_rerun(ARTIFACTS)
assert GPU or not RERUN & {'ret-stress-emb', 'ret-rerank'}, \
    'encoding and reranking for a regeneration need a GPU'
K_RRF, DEPTH = 60, 100  # fusion constant; candidates kept per retriever
RR_DEPTHS, RR_MAX_LEN, RR_BATCH = (20, 100), 1024, 32  # reranked prefixes
RR_LIVE = None if GPU else 8  # dev questions reranked live (None: all)
N_TUNE_DENSE = None if GPU else 1_000  # train questions embedded for fusion
BM25_GRID = dict(k1=(0.9, 1.2, 1.5, 2.0), b=(0.4, 0.75, 0.9),
                 split_identifiers=(True, False))
LAMBDAS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)  # dense weight
STRESS_N = None  # all; 20_000 is the reduced path for small machines
N_NQ_QUERIES, N_WARM, BUILD_THREADS = 1_000, 100, 8
NLIST = 1024 if STRESS_N is None else 128  # IVF cells: about sqrt(16 N)
NPROBES = (1, 2, 4, 8, 16, 32, 64)
PQ_MS, PQ_SEEDS = (64, 32), (0, 1, 2)  # sub-vectors; k-means seeds
HNSW_M, EF_CONSTRUCTION, EF_SEARCHES = 32, 200, (16, 32, 64, 128, 256)
QUERY = d2l._EMBEDDERS[EMB]  # pooling, padding side, query format
NQ_TASK = ('Given a web search query, retrieve relevant passages that '
           'answer the query')  # the model card's task for web questions
REV = {m: d2l.HF_ENCODER_REVISIONS[m] for m in (EMB, RERANKER)}
faiss.omp_set_num_threads(BUILD_THREADS)  # builds; timed searches use one
CONFIG = {  # what each result is made with; reading it checks this
    'ret-stress-emb': dict(model=EMB, revision=REV[EMB],
                           corpus=d2l.R3_VERSION, nq_skip=20_000,
                           n_queries=N_NQ_QUERIES, task=NQ_TASK, max_len=512),
    'ret-rerank': dict(model=RERANKER, revision=REV[RERANKER], embedder=EMB,
                       embedder_revision=REV[EMB], corpus=d2l.R3_VERSION,
                       bm25=d2l.BookRetriever.BM25_PARAMS, k_rrf=K_RRF,
                       depths=RR_DEPTHS, max_len=RR_MAX_LEN, batch=RR_BATCH,
                       instruction=d2l.BOOK_TASK, view='dense'),
    'ret-ann': dict(stress=ARTIFACTS['ret-stress-emb'][0], n=STRESS_N,
                    nlist=NLIST, nprobes=NPROBES, pq_ms=PQ_MS, seeds=PQ_SEEDS,
                    hnsw=(HNSW_M, EF_CONSTRUCTION), ef=EF_SEARCHES,
                    queries=N_NQ_QUERIES, threads=BUILD_THREADS)}
# The chunk vectors (ret-stress-emb, ret-rerank) and the dev questions
# (ret-rerank) these results depend on are added as sha1s once loaded.

def result_path(name):
    """The file this run regenerates for name, else the stored one."""
    key, file = ARTIFACTS[name]
    return d2l.lm_artifact(key, file if name in RERUN else None)

def read_result(name, strict=True):
    """The results of name, checked against this notebook's settings; with
    strict=False, None when they were made with other settings."""
    with open(result_path(name)) as f:
        result = json.load(f)
    if result['config'] == json.loads(json.dumps(CONFIG[name])):
        return result
    assert not strict, f'{name} was made with other settings: D2L_RERUN={name}'
    return None

def write_result(name, **fields):
    """Write a regenerated result with its settings and machine."""
    def write(path):
        with open(path, 'w') as f:
            json.dump(dict(config=CONFIG[name], machine=machine(), **fields),
                      f)
    d2l.lm_save_rerun(ARTIFACTS[name][1], write)

def machine():
    """CPU, cores, load, threads and GPU: the timings depend on them."""
    try:
        with open('/proc/cpuinfo') as f:
            cpu = next(l.split(':', 1)[1].strip() for l in f
                       if l.startswith('model name'))
    except (OSError, StopIteration):
        cpu = platform.processor() or platform.machine()
    gpu = 'none'
    if GPU:
        free, total = torch.cuda.mem_get_info()
        gpu = (f'{torch.cuda.get_device_name()}, {(total - free) / 2**30:.1f}'
               f' of {total / 2**30:.0f} GiB in use')
    return dict(cpu=cpu, cores=os.cpu_count(), load=os.getloadavg()[0],
                torch_threads=torch.get_num_threads(),
                faiss_threads=faiss.omp_get_max_threads(), gpu=gpu)

print(pd.DataFrame({'model': [EMB, RERANKER], 'revision': [
    REV[m][:12] for m in (EMB, RERANKER)]}, index=['embedder', 'reranker']))
print(f'GPU: {GPU}; regenerating: {", ".join(sorted(RERUN)) or "none"}')

def show_machine(m, threads=True):
    """Print machine() in two lines; threads: the counts set now."""
    print(f'{m["cpu"]}, {m["cores"]} cores, load {m["load"]:.1f}' + (
        f'; threads: torch {m["torch_threads"]}, Faiss {m["faiss_threads"]}'
        if threads else '') + f'\nGPU: {m["gpu"]}')

show_machine(machine(), threads=False)  # the counts are set where they run
print(f'threads: {BUILD_THREADS} for each Faiss build, one for each timed '
      'search')

def signflip_p(d, cluster, n=10_000):
    """Two-sided sign-flip p-value of the mean of the per-document mean
    differences: each document's mean keeps or flips its sign at random."""
    m = np.array([d[cluster == c].mean() for c in np.unique(cluster)])
    flips = np.random.default_rng(0).choice([-1.0, 1.0], (n, len(m)))
    return np.mean(np.abs(flips @ m) >= abs(m.sum()) - 1e-12)

def boot(a, b=None, cluster=None):
    """Mean of per-question scores a (or of a - b, paired) with its 95%
    interval, documents resampled. Marked *: fewer than 100 questions or
    30 documents; with fewer than 30 documents, questions are resampled (an
    interval that ignores the documents' correlation: likely too narrow),
    and a paired difference gets a document-level sign-flip p. cluster:
    each question's document, by default that of the dev questions."""
    cluster = CLUSTER if cluster is None else cluster
    by_doc = len(set(cluster)) >= 30
    with warnings.catch_warnings():  # few items: the * and the note say so
        warnings.simplefilter('ignore')
        r = (d2l.bootstrap_ci(a, cluster=cluster if by_doc else None)
             if b is None else d2l.paired_bootstrap(
                 a, b, cluster=cluster if by_doc else None))
    f = '.3f' if b is None else '+.3f'
    out = f'{r.mean:{f}} [{r.ci[0]:{f}}, {r.ci[1]:{f}}]'
    if by_doc and len(a) >= 100:
        return out
    if by_doc or b is None:
        return out + '*'
    p = signflip_p(np.asarray(a, float) - np.asarray(b, float), cluster)
    return out + f'* (sign-flip p {p:.3f}, {len(set(cluster))} documents)'
```

```{.python .input #retrieval-data-hub}
%%tab pytorch
#@save
d2l.DATA_HUB['lm-book-r3-v1'] = (  # book commit 098bf463, corpus r3.1
    d2l.LM_DATA_URL + 'lm-book-r3-v1.zip',
    '0b7f11e044a4838139ac02dffb6e2d7eb32b48b8')
d2l.DATA_HUB['lm-enc-r3-emb-qwen3emb06b-sec512-v1'] = (  # float16, dense view
    d2l.LM_DATA_URL + 'lm-enc-r3-emb-qwen3emb06b-sec512-v1.npy',
    '5bf63b97609399841b4fcd925734b98327634b91')
d2l.DATA_HUB['lm-enc-r3-stress-emb-v1'] = (  # D2L_RERUN=ret-stress-emb
    d2l.LM_DATA_URL + 'lm-enc-r3-stress-emb-v1.npz',
    'f9fbf41eba47b50a034ee5d7f0a6fa33f28c26a1')
d2l.DATA_HUB['lm-enc-ret-rerank-v1'] = (  # D2L_RERUN=ret-rerank
    d2l.LM_DATA_URL + 'lm-enc-ret-rerank-v1.json',
    '93299ee93a052d3e21f4ed49d8b259400382dc81')
d2l.DATA_HUB['lm-enc-ret-rerank-v2'] = (  # v1 with the model card's task
    d2l.LM_DATA_URL + 'lm-enc-ret-rerank-v2.json',
    '4ff13c3c0493e15313feda407b0dc20680539014')
d2l.DATA_HUB['lm-enc-ann-v1'] = (  # D2L_RERUN=ret-ann, AMD EPYC 7502
    d2l.LM_DATA_URL + 'lm-enc-ann-v1.json',
    'aadf07c143fa936ca556c105644c35052c30bf18')
```

在构建任何东西之前，我们先让 BM25 单独运行、再让嵌入器单独运行，都在本书问题集的 220 个可回答的开发问题上，看回答问题的段落是否在前十个之内。`d2l.BookRetriever`——本节结尾的检索器——已经在库里，它两者都提供；`d2l.book_qa` 加载问题，`d2l.gold_chunk_ids` 标出回答每个问题的分块（:numref:`sec_lm_rag` 展示两者）。在全部问题上计数，两个检索器结果接近。它们在同样的问题上成功吗？

```{.python .input #retrieval-opening}
%%tab pytorch
RET = d2l.BookRetriever()  # BM25 and the embedder over the book corpus
FULL = RET.corpus
DEV = d2l.book_qa('dev', answerable=True)
QUESTIONS = [q['question'] for q in DEV]
GOLD = [d2l.gold_chunk_ids(q, FULL) for q in DEV]
CLUSTER = np.array([q['gold_spans'][0]['doc_id'] for q in DEV])
IDENT = np.array(['identifier' in q['flags'] for q in DEV])

HITS = {m: RET.search_batch(QUESTIONS, k=10, mode=m)
        for m in ('bm25', 'dense')}
FOUND = {m: d2l.retrieval_metrics([[h.chunk_id for h in hits] for hits in H],
                                  GOLD, ks=(10,))['recall@10']
         for m, H in HITS.items()}
RET.release()  # the query encoder leaves the GPU; the chunk vectors stay
print(f'{len(DEV)} dev questions; Recall@10: BM25 {boot(FOUND["bm25"])}, '
      f'dense {boot(FOUND["dense"])}')
print(f'found by exactly one: '
      f'{boot((FOUND["bm25"] != FOUND["dense"]).astype(float))}; BM25 alone '
      f'{(FOUND["bm25"] > FOUND["dense"]).sum():.0f}, dense alone '
      f'{(FOUND["dense"] > FOUND["bm25"]).sum():.0f}')
for win, lose in (('bm25', 'dense'), ('dense', 'bm25')):
    i = next(i for i in range(len(DEV))
             if FOUND[win][i] > FOUND[lose][i])  # the first one
    d2l.print_wrapped(f'\nfound by {win} alone ({DEV[i]["qid"]}'
                      f'{", identifier" if IDENT[i] else ""}): '
                      f'{QUESTIONS[i]}', width=96)
    for m in ('bm25', 'dense'):
        rank = next((h.rank for h in HITS[m][i] if h.chunk_id in GOLD[i]),
                    None)
        print(f'  {m}: first relevant chunk at rank {rank or "> 10"}')
```

并非如此。嵌入器在 0.99 的问题上成功，BM25 在 0.96 上，相差约 3 个点；然而在 220 个问题中的 11 个（5%）上，两者之中恰好只有一个成功：BM25 单独成功 2 个，嵌入器单独成功 9 个。该单元格打印了每种问题的第一个问题。

第一个正是我们上面担心的情形：一个点名函数的问题。它问注意力一章的 `softmax_weights` 在把分数乘以 `scale` 之后返回什么；BM25 匹配稀有名称，把持有该函数的段落排到第一。嵌入器把问题读作关于注意力分数及其 scale——事实也确实如此——于是用关于该主题的段落填满前十个位置，其中两个来自持有该函数的那个小节本身；含有代码本身的分块不在其中。第二个问题问 accuracy 是如何被“computed”的，而它的段落里写的是“calculated based on correctness ... for all the pixels”——一个嵌入器看得穿、词数看不穿的改写，嵌入器把它排第一。一个检索器匹配词语，另一个匹配主题，各自在对方受骗之处不受骗。

## 书语料库
:label:`subsec_lm_book_corpus`

本章的每个检索数字都测在同一集合上。其构建的大部分细节可以忘掉；有两个不行——它排除本书的哪一部分，以及它如何切分文档。

### 内容与清洗

语料库是本书在某一提交处的源文件。语言模型部分被排除在外：它的 notebook 里保存着关于本语料库实验的问题、答案与结果，一个能读到它们的检索器会通过检索问题来回答问题。阁楼（Attic，即被本部分取代的两个更老的自然语言章节）与前言也被排除在外。每个源文件按下列清洗规则成为一个文档：

- 只保留每个多框架单元格的 PyTorch 代码，让代码不重复出现；
- 幻灯片、练习以及除了导入别无他物的单元格被裁掉；
- 交叉引用变成它们所指向的标题，引用被移除，让分块读起来像正文；
- 数学保留在正文中，但从词索引所读取的副本中移除。

库函数（不在此展示）应用这些规则，并把每个文档切成检索器所排序的*分块*。训练、开发与测试问题的划分按文档、按每章内名字的哈希进行，因此没有任何训练问题出自开发或测试文档。

```{.python .input #retrieval-book-corpus-def}
%%tab pytorch
#@save
def book_corpus(chunking='sections', *, size=256, overlap=0, source='hub',
                root=os.path.join('..', 'data', 'lm')):
    """The book corpus (artifact lm-book-r3-v1) under one chunking:
    'sections' (structure-aware, up to 512 tokens) or 'fixed' (windows of
    size tokens sharing overlap tokens: 256 and 0 or 64 are shipped). With
    source='local' it is rebuilt in memory from the git checkout named by
    the environment variable D2L_BOOK_ROOT."""
    tag = 'sec512' if chunking == 'sections' else f'fix{size}o{overlap}'
    if tag not in ('sec512', 'fix256o0', 'fix256o64'):
        raise ValueError(f'no shipped chunking {chunking!r} with size '
                         f'{size} and overlap {overlap}')
    if source == 'local':
        import transformers
        rev = d2l.HF_REVISIONS[d2l.R3_TOKENIZER]
        tok = transformers.AutoTokenizer.from_pretrained(d2l.R3_TOKENIZER,
                                                         revision=rev)
        manifest, docs, chunks = d2l._r3_local(os.environ['D2L_BOOK_ROOT'],
                                                tok, rev)
        if 'lm-book-r3-v1' in d2l.DATA_HUB:  # what changed since the release
            shipped = d2l._r3_read_zip(d2l.download_keyed(
                'lm-book-r3-v1', root), ())[0]['files']
            drift = sorted(set(shipped.items()) ^ set(
                manifest['files'].items()))
            if drift:
                print(f'warning: {len({d for d, _ in drift})} files differ '
                      f'from the registered corpus')
        chunks = chunks[tag]
    else:
        path = d2l.download_keyed('lm-book-r3-v1', root)
        manifest, docs, chunks = d2l._r3_read_zip(path, (tag,))
        chunks = chunks[tag]
    if manifest['corpus_version'] != d2l.R3_VERSION:
        raise ValueError(
            f'{manifest["corpus_version"]} is not corpus version '
            f'{d2l.R3_VERSION}: delete {root}/lm-book-r3-v1 and download again')
    return d2l.BookCorpus(manifest, docs, chunks, tag)
```

下一个单元格打印语料库 manifest 所记录的内容，以及一个分块。

```{.python .input #retrieval-corpus}
%%tab pytorch
FIXED = d2l.book_corpus('fixed', size=256, overlap=64)
m = FULL.manifest
print(f'book commit {m["book_commit"][:8]}, corpus {FULL.version}: '
      f'{m["counts"]["docs"]} documents, ' + ', '.join(
          f'{m["counts"]["docs_" + s]} {s}' for s in ('train', 'dev', 'test')))
print('chunks: ' + ', '.join(f'{m["counts"]["chunks_" + t]:,} {t}'
                             for t in m['chunking']))
print('sec512 tokens per chunk, quantiles:\n   ',
      m['token_quantiles']['sec512'])
print(f'{m["unresolved_refs"]["count"]} references to labels outside the '
      f'corpus')
print(pd.DataFrame(m['excluded']).groupby('reason').agg(
    directories=('directory', 'size'), files=('files', 'sum')))
c = FULL['sec512:chapter_transformers/kv-cache#001']
print(f'\n{c["id"]}\n{" > ".join(c["heading_path"])}\ncharacters '
      f'{c["char_start"]}-{c["char_end"]}, {c["n_tokens"]} tokens, '
      f'{c["kind"]}\n{c["text"][:300]} ...')
assert all(c['text'] == FIXED.docs[c['doc_id']]['text'][
    c['char_start']:c['char_end']] for c in FIXED.chunks)
```

语料库有 232 个文档：168 个用于训练，开发与测试各 32 个。默认分块方式产生 5,324 个至多 512 词元的分块，中位数 364 词元——正是 :numref:`sec_lm_text_embeddings` 所检索的那些段落。manifest 还按原因统计了被排除的目录，以及 19 个目标落在语料库之外的交叉引用。一个像 `sec512:chapter_transformers/kv-cache#001` 这样的 id 指明了分块方式、文档与位置，因此存储的结果可以不带文本地指明分块。每个分块有三种*视图*：为回答问题的语言模型准备的 `display`、为嵌入器准备的 `dense`（代码单元格在 30 行之后被裁掉），以及为 BM25 准备的 `sparse`——去掉数学，因为其 LaTeX 会给词索引塞满 `mathbf` 之类的记号。

文档应当如何切分？*小节分块*在小节标题下打包整个段落、列表、方程与代码单元格，至多 512 词元。*定长窗口*每次取 256 词元，这里与下一个窗口共享 64 词元，无论边界落在何处。本节检索小节分块；窗口为 :numref:`sec_lm_rag` 保留——那一节比较语言模型从各自之中回答的效果。我们把一个章节导言两种方式各切一遍。

```{.python .input #retrieval-chunking-demo}
%%tab pytorch
tok = transformers.AutoTokenizer.from_pretrained(
    d2l.R3_TOKENIZER, revision=d2l.HF_REVISIONS[d2l.R3_TOKENIZER])
doc = FULL.docs['chapter_generative-adversarial-networks/index']
for name, chunks in (
        ('sections', d2l.chunk_sections(doc, tok)),
        ('fixed, 256 tokens, 64 shared', d2l.chunk_fixed(
            doc, tok, size=256, overlap=64, tag='fix256o64'))):
    print(f'{name}: {len(chunks)} chunks of {doc["n_tokens"]} tokens')
    for c in chunks:
        print(f'  {c["id"]}\n      chars {c["char_start"]:4d}-'
              f'{c["char_end"]:4d}  {c["n_tokens"]:3d} tokens  '
              f'{c["text"][:28]!r}')
assert [(c['char_start'], c['char_end']) for c in d2l.chunk_sections(
    doc, tok)] == [(c['char_start'], c['char_end']) for c in FULL.chunks
                   if c['doc_id'] == doc['doc_id']]
```

小节分块器把导言的文本与其资源清单作为两个分块返回。四个窗口中有三个从句子中间开始。

### 测量检索

问题与度量沿用 :numref:`sec_lm_text_embeddings`，决定相关性的是同一条规则，只是把段落换成分块：一个分块若覆盖至少一半的回答跨度，或至少一半落在某个跨度之内，即为相关。由于规则双向成立，它对长跨度里的短分块与短跨度周围的分块一视同仁。:numref:`tab_lm_ret_metrics` 汇总了各度量以备查阅。

:一个问题排序列表的度量；报告的值是对所有问题的平均。$r$ 为第一个相关分块的排名，$\mathrm{rel}_i$ 在排名 $i$ 处的分块相关时为 1，否则为 0。
:label:`tab_lm_ret_metrics`

| 度量 | 单问题取值 | 奖励 |
|:--|:--|:--|
| 召回率@$k$ | $r \le k$ 时为 1，否则为 0 | 前 $k$ 个分块中有答案 |
| MRR@10 | $r \le 10$ 时为 $1/r$，否则为 0 | 首个相关分块靠近顶部 |
| nDCG@10 | $\sum_{i \le 10} \mathrm{rel}_i / \log_2(i + 1)$，除以最优排序时的取值 | 每个相关分块都靠近顶部 |

对把前 $k$ 个分块交给语言模型的系统而言，召回率@$k$（`trec_eval` 工具称之为 success@$k$）最为要紧；对提前停止的读者而言，nDCG@10 要紧。召回率@10 还随分块大小增长，因此它无法比较不同的分块方式。

三个小问题手工核对定义，并核对我们的 `d2l.retrieval_metrics` 与 `pytrec_eval`——`trec_eval` 的 Python 绑定。问题 0 有一个相关分块，在第 3 名：召回率@1 为 0，召回率@5 为 1，MRR 为 $1/3$，nDCG@10 为 $1/\log_2 4 = 0.5$。问题 1 有两个，在第 1 与第 4 名；其 nDCG@10 值得在读下去之前算一算。问题 2 的分块未被检索到，所有度量均为 0。

```{.python .input #retrieval-metrics-demo}
%%tab pytorch
ranked = [list('abcde'), list('fghij'), list('klmno')]
gold = [{'c'}, {'f', 'i'}, {'z'}]  # the third query's chunk is missed
ours = d2l.retrieval_metrics(ranked, gold, ks=(1, 5))
qrel = {f'q{i}': {d: 1 for d in g} for i, g in enumerate(gold)}
run = {f'q{i}': {d: float(5 - j) for j, d in enumerate(r)}
       for i, r in enumerate(ranked)}
ref = pytrec_eval.RelevanceEvaluator(
    qrel, {'success.1,5', 'recip_rank', 'ndcg_cut.10'}).evaluate(run)
table = pd.DataFrame({
    'Recall@1': ours['recall@1'], 'Recall@5': ours['recall@5'],
    'MRR@10': ours['mrr@10'], 'nDCG@10': ours['ndcg@10'],
    'trec_eval': [', '.join(f'{ref[q][k]:.3f}' for k in (
        'success_1', 'success_5', 'recip_rank', 'ndcg_cut_10'))
                  for q in qrel]}, index=list(qrel))
print(table.round(3))
for i, q in enumerate(qrel):
    assert np.allclose([ours[k][i] for k in ('recall@1', 'recall@5', 'mrr@10',
                                             'ndcg@10')], [ref[q][k] for k in (
        'success_1', 'success_5', 'recip_rank', 'ndcg_cut_10')])
```

问题 1 的 nDCG@10 为 $(1 + 1/\log_2 5)/(1 + 1/\log_2 3) = 0.877$，小于 1 是因为它的第二个分块落在第 4 名而非第 2 名。两列一致，单元格也断言了这一点。

## 词索引与 BM25
:label:`subsec_lm_bm25`

找到一个段落的最老办法印在每本教科书的最后：一份为每个词列出其出现页码的索引。搜索引擎的词索引做的相同的事，并附加一条决定先读哪些页的规则。

### 倒排索引

把索引写成矩阵 $\mathbf{W}$：每行对应词表中的一个词，每列对应一个分块，仅当词 $t$ 出现在分块 $d$ 中时 $W_{td} > 0$。按行存储为稀疏矩阵时，第 $t$ 行列出包含 $t$ 的分块。一个分块是词的列表；索引把它反过来，变成每个词的分块列表——这就是*倒排索引*之名的由来。若 $\mathbf{n}$ 统计每个词在问题中出现的次数，所有分块的分数就是一次稀疏乘积 $\mathbf{n}^\top \mathbf{W}$，只触及问题所涉词的那几行：一个十个词的问题读十张列表，而无论语料库多大，索引其余部分原封不动。

什么算作一个词，在技术书中需要小心。`bm25_tokenize` 保留小写化的词与数字，不作词干还原。一个标识符被整词保留，也按点、下划线与大写字母切分：`d2l.book_corpus` 还会给出 `d2l`、`book` 与 `corpus`，`BookRetriever` 给出 `book` 与 `retriever`。一个点名标识符一部分的问题仍然能匹配。

```{.python .input #retrieval-bm25-tokenize}
%%tab pytorch
#@save
def bm25_tokenize(text, split_identifiers=True):
    """Lower-cased words and numbers of text; an identifier such as
    d2l.book_corpus or BookRetriever also gives its parts (d2l, book,
    corpus; book, retriever) when split_identifiers is set."""
    out = []
    for tok in re.findall(r'\w+(?:\.\w+)*', text):
        out.append(tok.lower())
        if not split_identifiers or re.fullmatch(r'[\d.]+', tok):
            continue
        parts = []
        for p in re.split(r'[._]+', tok):
            if re.search(r'[a-z][A-Z]|[A-Z][A-Z][a-z]', p):  # camelCase
                parts += re.findall(r'[A-Z]+(?![a-z])|[A-Z]?[a-z0-9]+|\d+', p)
            elif p:
                parts.append(p)
        if len(parts) > 1:
            out += [p.lower() for p in parts]
    return out
```

### BM25 分数

哪些数字进入 $\mathbf{W}$？一个只出现在少数分块中的词比出现在所有分块中的词更有信息量。一个用某个词五次的分块比只用一次的更关于这个词，但并非五倍之多。而长分块凭巧合包含许多词。BM25 把每条直觉变成一个因子：

$$
W_{td} = \mathrm{idf}(t)\, \frac{\mathrm{tf}_{td}}{\mathrm{tf}_{td} + k_1 \left(1 - b + b\, |d| / \overline{|d|}\right)}, \qquad \mathrm{idf}(t) = \log\left(1 + \frac{N - \mathrm{df}_t + 0.5}{\mathrm{df}_t + 0.5}\right).
$$
:eqlabel:`eq_lm_bm25`

这里 $\mathrm{tf}_{td}$ 统计词 $t$ 在分块 $d$ 中的出现次数，$|d|$ 是分块长度，$\overline{|d|}$ 是平均长度，$N$ 是分块总数，$\mathrm{df}_t$ 是包含 $t$ 的分块数。一个分块的分数是它对问题中各词 $W_{td}$ 之和。

几个数字展示每个因子的作用。对平均长度的分块，该分数为 $\mathrm{tf}/(\mathrm{tf} + k_1)$：$k_1 = 1.2$ 时一次出现贡献 idf 的 0.45，两次 0.63，五次 0.81，而无论重复多少次都不超过整个 idf。参数 $b$ 让 $k_1$ 随长度变化：$b = 0.75$ 时一个两倍于平均长度的分块面对 $1.2 \times 1.75 = 2.1$，一次出现只贡献 0.32。在本书 5,324 个分块中，一个只出现在一个分块中的词有 idf $\log(1 + 5323.5/1.5) \approx 8.2$，出现在一半分块中的词有 $\log 2 \approx 0.69$。对数里的 1 是 Lucene 的选择，它让极常见词的权重不至于变负。

公式看起来比实际更繁琐：它的常数是惯例，要记住的是三条直觉。分数本身是一条简单曲线，代替一个粗略模型——其中词的出现次数取决于文档是否关于该词而服从两个泊松分布之一 :cite:`Robertson.Zaragoza.2009`。如此简单的公式至今难以被击败，说明在像本书这样的文本上，回答问题的段落通常共享问题中最稀有的词。

```{.python .input #retrieval-bm25-def}
%%tab pytorch
#@save
class BM25Index:
    """BM25 over tokenized documents: W[t, d] = idf(t) tf / (tf + k1 (1 - b
    + b |d| / avgdl)) with Lucene's idf log(1 + (N - df + 0.5) / (df +
    0.5)), stored as a sparse matrix; a query's scores are the sum of the
    rows of its tokens."""
    def __init__(self, docs_tokens, k1=1.2, b=0.75, idf='lucene'):
        from scipy import sparse
        if idf != 'lucene':
            raise ValueError("only idf='lucene' is implemented")
        self.k1, self.b, self.vocab = k1, b, {}
        rows, cols = [], []
        for d, toks in enumerate(docs_tokens):
            for t in toks:
                rows.append(self.vocab.setdefault(t, len(self.vocab)))
                cols.append(d)
        N, V = len(docs_tokens), len(self.vocab)
        tf = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)),
                               shape=(V, N))  # duplicates are summed
        tf.sum_duplicates()
        self.doc_len = np.array([len(t) for t in docs_tokens], dtype=float)
        df = np.diff(tf.indptr)
        self.idf = np.log1p((N - df + 0.5) / (df + 0.5))
        norm = k1 * (1 - b + b * self.doc_len / self.doc_len.mean())
        tf.data = (np.repeat(self.idf, df) * tf.data
                   / (tf.data + norm[tf.indices]))
        self.W = tf  # (vocabulary, documents)

    def scores(self, query_tokens):
        """BM25 score of every document (a repeated token counts twice)."""
        ids = [self.vocab[t] for t in query_tokens if t in self.vocab]
        if not ids:
            return np.zeros(self.W.shape[1])
        return np.asarray(self.W[ids].sum(axis=0)).ravel()

    def search(self, query_tokens, k):
        """Indices and scores of the k best documents, best first."""
        s = self.scores(query_tokens)
        ids = np.argsort(-s, kind='stable')[:k]
        return ids, s[ids]
```

我们用 `bm25s`——一个快速 BM25 库，其 `lucene` 变体计算 :eqref:`eq_lm_bm25`——来核对 `BM25Index`。我们给它我们的词元，因此只比较打分；两种方式对 200 个训练问题打分。

```{.python .input #retrieval-bm25-oracle}
%%tab pytorch
TOKENS = {s: [d2l.bm25_tokenize(t, s) for t in FULL.texts('sparse')]
          for s in (True, False)}  # the chunks, with and without splitting
TRAIN = d2l.book_qa('train', answerable=True)
index = d2l.BM25Index(TOKENS[True], k1=1.2, b=0.75)
oracle = bm25s.BM25(method='lucene', k1=1.2, b=0.75)
oracle.index(bm25s.tokenization.Tokenized(
    ids=[[index.vocab[t] for t in toks] for toks in TOKENS[True]],
    vocab=index.vocab), show_progress=False)
agree, worst = [], 0.0
for q in TRAIN.subset(200, seed=0):
    toks = d2l.bm25_tokenize(q['question'])
    ids = [index.vocab[t] for t in toks if t in index.vocab]
    if not ids:  # no word of the question occurs in the book
        continue
    s, r = index.scores(toks), oracle.get_scores(ids)
    agree.append(np.argmax(s) == np.argmax(r))
    worst = max(worst, np.max(np.abs(s - r) / np.maximum(np.abs(r), 1e-6)))
print(f'rank-1 agreement {np.mean(agree):.3f} on {len(agree)} questions; '
      f'largest relative score difference {worst:.1e}')
assert np.mean(agree) >= 0.99 and worst <= 1e-4
```

两者在全部 200 个问题上把同样的分块排第一，它们的分数在相对误差 $4 \times 10^{-7}$ 之内一致。

### 在训练问题上调参

$k_1 = 1.2$ 与 $b = 0.75$ 是惯用的默认值，Lucene 的默认值也在其中。它们适合一本技术书吗？我们在 5,614 个训练问题上搜索 $k_1$、$b$ 与标识符切分的网格，绝不用开发问题：在被评分的问题上选定的设置会把自己的运气报告为增益。规则取最高的召回率@10，其次 nDCG@10，然后取最接近默认值者。`BookRetriever` 存储这一选择，单元格断言两者一致。

```{.python .input #retrieval-bm25-tune}
%%tab pytorch
def bm25_scores(index, token_lists):
    """BM25 scores (queries, documents): the queries' term counts times W."""
    from scipy import sparse
    pairs = [(i, index.vocab[t]) for i, toks in enumerate(token_lists)
             for t in toks if t in index.vocab]
    rows, cols = zip(*pairs) if pairs else ((), ())
    counts = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)),
                               shape=(len(token_lists), len(index.vocab)))
    return (counts @ index.W).toarray()

def top_ids(S, k, corpus=FULL):
    """Chunk ids of the k best scores of each row of S, best first."""
    order = np.argsort(-S, axis=1, kind='stable')[:, :k]
    return [[corpus.ids[i] for i in row] for row in order]

TRAIN_GOLD = [d2l.gold_chunk_ids(q, FULL) for q in TRAIN]
TRAIN_TOKENS = {s: [d2l.bm25_tokenize(q['question'], s) for q in TRAIN]
                for s in (True, False)}
rows = []
for s in BM25_GRID['split_identifiers']:
    for k1 in BM25_GRID['k1']:
        for b in BM25_GRID['b']:
            index = d2l.BM25Index(TOKENS[s], k1=k1, b=b)
            ranked = [r for j in range(0, len(TRAIN), 1024) for r in top_ids(
                bm25_scores(index, TRAIN_TOKENS[s][j:j + 1024]), 10)]
            m = d2l.retrieval_metrics(ranked, TRAIN_GOLD, ks=(10,))
            rows.append(dict(split_identifiers=s, k1=k1, b=b,
                             recall=m['recall@10'].mean(),
                             ndcg=m['ndcg@10'].mean(),
                             dist=math.hypot(k1 - 1.2, b - 0.75)))
GRID = pd.DataFrame(rows)
best = GRID.sort_values(['recall', 'ndcg', 'dist', 'split_identifiers'],
                        ascending=[False, False, True, False]).iloc[0]
BM25_BEST = dict(k1=float(best.k1), b=float(best.b),
                 split_identifiers=bool(best.split_identifiers))
print(f'Recall@10 of {len(TRAIN):,} training questions:')
print(GRID.pivot_table('recall', ['split_identifiers', 'k1'], 'b').round(3))
print('chosen:', BM25_BEST, f'(nDCG@10 {best.ndcg:.3f})')
assert BM25_BEST == d2l.BookRetriever.BM25_PARAMS, \
    'the stored BM25 parameters of BookRetriever differ from this choice'
```

网格几乎不动：全部 24 个设置下召回率@10 介于 0.915 与 0.934 之间。长度归一化影响最大，从 $b = 0.4$ 到 0.9 差一到两个点；标识符切分在任何设置上都不使任何一项移动 0.004 以上。规则选出 $k_1 = 1.2$、$b = 0.9$ 并切分标识符——比默认更强的长度归一化，对从 14 词元到 512 词元的分块。这样一个平坦的网格没有多少余地，我们不应指望这一选择在开发问题上显效。下一个单元格用选定参数与默认参数对开发问题排序，为融合保留每个问题 100 个分块，并计时 BM25。

```{.python .input #retrieval-bm25-dev}
%%tab pytorch
RANKED, MS = {}, {}  # top-100 chunk ids per dev question; ms per question
for name, p in (('BM25 (k1 1.2, b 0.75)', dict(
        k1=1.2, b=0.75, split_identifiers=BM25_BEST['split_identifiers'])),
                ('BM25', BM25_BEST)):
    index = d2l.BM25Index(TOKENS[p['split_identifiers']], k1=p['k1'],
                          b=p['b'])
    run = lambda: bm25_scores(index, [d2l.bm25_tokenize(
        q, p['split_identifiers']) for q in QUESTIONS])
    S_BM25 = run()  # also the warm-up pass
    RANKED[name] = top_ids(S_BM25, DEPTH)
    seconds = []
    for _ in range(5):  # the median of five timed passes
        t0 = time.perf_counter()
        run()
        seconds.append(time.perf_counter() - t0)
    MS[name] = np.median(seconds) / len(DEV) * 1e3
BM25 = index  # the chosen parameters; S_BM25 holds their dev scores
assert np.allclose(S_BM25, [RET.bm25.scores(d2l.bm25_tokenize(
    q, BM25_BEST['split_identifiers'])) for q in QUESTIONS])
for name in RANKED:
    r10 = d2l.retrieval_metrics(RANKED[name], GOLD, ks=(10,))['recall@10']
    print(f'{name}: dev Recall@10 {boot(r10)}, {MS[name]:.2f} ms per '
          f'question with tokenization')
```

调参对开发问题看不出任何变化：两种设置下都有 0.96 的问题在前十个之内找到相关分块。无论哪种设置，BM25 在一个 CPU 核上含分词约 0.2 ms 回答一个开发问题。

本小节的两个选择——哪些字符串算作词、如何让计数变成权重——都是手工做出的。学习的稀疏检索保留倒排索引，但让编码器选择词及其权重，包括分块从未使用过的词（:numref:`sec_lm_encoders_fr`）。

## 稠密检索、融合与重排
:label:`subsec_lm_dense_hybrid`

词索引漏掉改写，嵌入器漏掉稀有的精确词。稠密检索的代价几何？两份列表如何合并？一个把问题与段落放在一起阅读的较慢模型又能增加什么？

### 平铺扫描

设 $\mathbf{X} \in \mathbb{R}^{N \times m}$ 存放 $N$ 个分块的单位向量，每个 $m = 1{,}024$ 个坐标，$\mathbf{Q} \in \mathbb{R}^{B \times m}$ 存放 $B$ 个问题的单位向量。全部余弦就是一次乘积 $\mathbf{S} = \mathbf{Q}\mathbf{X}^\top$，随后取每行的十个最大项。它耗费 $2NmB$ 次浮点运算并读取一次 $\mathbf{X}$——float16 下每项两字节——于是每个问题每读一字节只做一次运算。这对 GPU 而言算术太少：一张 RTX 4090 在算术（而非内存）决定节奏之前需要每读一字节约 160 次运算（:numref:`sec_perf_model` 的屋顶线模型）。因此对一个问题的扫描受内存限制，而一批问题共享它们读到的每个向量。该单元格先用 64 个重新编码的分块核对存储的分块向量。

```{.python .input #retrieval-dense}
%%tab pytorch
X = RET.chunk_vectors()  # (N, m) unit vectors, float16, on DEVICE
X_SHA1 = hashlib.sha1(X.cpu().numpy().tobytes()).hexdigest()
for name in ('ret-stress-emb', 'ret-rerank'):  # results made from them
    CONFIG[name]['chunk_vectors'] = X_SHA1
CONFIG['ret-rerank']['dev_questions'] = hashlib.sha1(json.dumps(
    [[q['qid'], q['question']] for q in DEV]).encode()).hexdigest()
TEXTS = FULL.texts('dense')  # what the embedder (and the reranker) reads
encoder = d2l.load_encoder(EMB, padding_side=QUERY['padding_side'],
                           dtype=DTYPE)

def embed_queries(encoder, questions, task=d2l.BOOK_TASK):
    """Unit vectors of questions with the model card's instruction."""
    return d2l.embed_texts(*encoder, [QUERY['query_format'].format(
        task=task, query=q) for q in questions], pooling=QUERY['pooling'],
                           max_len=512)

check = np.random.default_rng(0).choice(len(FULL), 64 if GPU else 16,
                                        replace=False)
again = d2l.embed_texts(*encoder, [TEXTS[i] for i in check],
                        pooling=QUERY['pooling'], max_len=1024, batch_size=16)
cos = (again * X[torch.as_tensor(check)].float().cpu()).sum(1)
print(f'chunk vectors sha1 {X_SHA1[:12]}; {len(check)} chunks encoded '
      f'again: min cosine {cos.min():.4f}')
assert cos.min() >= (0.999 if GPU else 0.99)

def dense_scores(Q):
    """Cosines (questions, chunks) as the retriever computes them."""
    return (Q.to(X.device, X.dtype) @ X.T).float().cpu().numpy()

t0 = time.perf_counter()
Q_DEV = embed_queries(encoder, QUESTIONS)
S_DENSE = dense_scores(Q_DEV)
RANKED['dense'] = [[FULL.ids[i] for i in row] for row in torch.from_numpy(
    S_DENSE).topk(DEPTH, dim=1).indices.tolist()]  # as the retriever ranks
MS['dense'] = (time.perf_counter() - t0) / len(DEV) * 1e3
assert all(r[:10] == [h.chunk_id for h in hits]
           for r, hits in zip(RANKED['dense'], HITS['dense']))
TUNE = TRAIN if N_TUNE_DENSE is None else TRAIN.subset(N_TUNE_DENSE, seed=0)
Q_TUNE = embed_queries(encoder, [q['question'] for q in TUNE])
del encoder
d2l.lm_free()
for name in ('BM25', 'dense'):
    r10 = d2l.retrieval_metrics(RANKED[name], GOLD, ks=(10,))['recall@10']
    print(f'{name}: dev Recall@10 {boot(r10)}, {MS[name]:.2f} ms per question')
```

重新编码的分块与存储向量的一致性达到余弦 0.9998。220 个开发问题一次性编码后，稠密检索每问约 1 ms，两个检索器都复现了开篇单元格的召回率@10。其中有多少是扫描本身？我们对扫描单独计时——单问一次、220 问一次——在两个矩阵上。本书的 11 MB 装得进 GPU 的 72 MB 二级缓存；一个 $2^{17}$ 个随机单位向量的合成矩阵（256 MiB）每次扫描都要从内存取回。

```{.python .input #retrieval-dense-timing}
%%tab pytorch
def scan_seconds(Q, X, reps=50):
    """Median seconds of the scores Q X^T and their top 10."""
    times = []
    for r in range(reps + 5):  # the first five warm up
        if GPU:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        (Q @ X.T).topk(10, dim=1)
        if GPU:
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    return np.median(times[5:])

m = X.shape[1]
P_PEAK, BANDWIDTH = 165.2e12, 1.008e12  # RTX 4090: bf16 FLOP/s, bytes/s
MATRICES = {'book': X}  # 11 MB: it stays in a GPU's L2 cache (72 MB here)
if GPU:  # 2^17 random unit vectors, 256 MiB: read from memory every time
    g = torch.Generator(device='cuda').manual_seed(0)
    R = torch.randn(2**17, m, generator=g, device='cuda')
    MATRICES['synthetic'] = (R / R.norm(dim=1, keepdim=True)).to(X.dtype)
    del R
for name, Xm in MATRICES.items():
    for B in (1, len(DEV)):
        t = scan_seconds(Q_DEV[:B].to(Xm.device, Xm.dtype), Xm)
        flops, nbytes = 2 * len(Xm) * m * B, 2 * (len(Xm) + B) * m  # 16 bit
        line = (f'{name:9s} N {len(Xm):7,}, batch {B:3d}: {t * 1e3:.3f} ms, '
                f'{t / B * 1e3:.4f} ms per question\n    {flops / 1e9:5.2f} '
                f'GFLOP, {nbytes / 2**20:5.1f} MiB; achieved '
                f'{nbytes / t / 1e9:4.0f} GB/s, {flops / t / 1e12:5.2f} '
                f'TFLOP/s')
        if GPU and '4090' in torch.cuda.get_device_name():
            roof = max(flops / P_PEAK, nbytes / BANDWIDTH)
            line += f'; roofline {roof * 1e3:.4f} ms'
        print(line)
del MATRICES
```

对本书而言扫描可以忽略。单问约 0.05 ms，主要是启动核与等待的固定开销；220 问合计约 0.1 ms。上面的毫秒几乎全是编码器对问题的前向传播，任何索引都无法让本书的稠密检索明显更快。

一个装不进缓存的矩阵的表现与屋顶线预测一致。单问以约 800 GB/s 读取合成矩阵——约为该卡带宽的五分之四——耗时 0.33 ms。220 问一批每字节约 220 次运算，越过拐点，于是算术设定了界限。这批耗时约 0.7 ms，约为该卡峰值速率的一半：每问 0.003 ms，因为每个读到的向量服务于全部 220 个问题。

### 融合

两份列表互不包含，于是我们合并它们。*倒数排名融合*（reciprocal-rank fusion, RRF） :cite:`Cormack.Clarke.Buettcher.2009` 忽略分数，给分块 $d$ 的分数为

$$
s(d) = \sum_{r} \frac{1}{k + \mathrm{rank}_r(d)},
$$
:eqlabel:`eq_lm_rrf`

对包含 $d$ 的各排名 $r$ 求和。原论文在试点实验中固定 $k = 60$，发现接近最优但非关键，此后从未再调；我们沿用之。在一份列表第一、另一份第三的分块得 $1/61 + 1/63 \approx 0.0323$，只在一份列表第一的得 $1/61 \approx 0.0164$：一致胜过单独第一。第 10 名只比第 1 名低 13%，因此 RRF 接近于各列表之间的投票，只是略微偏好靠前的排名。它只需要排名，因此能把 BM25 的 9 分与余弦 0.6 融合，而不必问两者各是什么意思。

```{.python .input #retrieval-rrf-def}
%%tab pytorch
#@save
def rrf_fuse(rankings, k=60, weights=None):
    """Reciprocal-rank fusion: each id scores sum_r w_r / (k + rank_r) over
    the rankings (lists of ids, best first) that contain it. Returns
    [(id, score)], best first, ties in order of first appearance."""
    weights = [1.0] * len(rankings) if weights is None else weights
    score, first = {}, {}
    for w, ranking in zip(weights, rankings):
        for r, i in enumerate(ranking, start=1):
            score[i] = score.get(i, 0.0) + w / (k + r)
            first.setdefault(i, len(first))
    return sorted(score.items(), key=lambda x: (-x[1], first[x[0]]))
```

分数本身不能简单相加：在其原始量纲上求和就是带一点噪声的 BM25 排名。加权替代方案先对每份列表做 *z 分数化*——减去其对各分块的均值，除以其标准差——再加 $\lambda$ 倍稠密分数与 $1 - \lambda$ 倍 BM25 分数，$\lambda$ 在训练问题上选定。该单元格还计算一个 oracle 的召回率：对每个问题取找到相关分块的那个检索器。

```{.python .input #retrieval-fusion}
%%tab pytorch
def zscore(S):
    """Each row of S shifted and scaled to mean 0 and variance 1."""
    sd = S.std(1, keepdims=True)
    return np.where(sd > 0, (S - S.mean(1, keepdims=True)) / np.where(
        sd > 0, sd, 1), 0)

def best_lambda(S_bm25, S_dense, gold):
    """The dense weight of the z-scored sum with the best Recall@10 (then
    nDCG@10, then the weight nearest 0.5) on the questions given."""
    Zb, Zd, rows = zscore(S_bm25), zscore(S_dense), []
    for lam in LAMBDAS:
        m = d2l.retrieval_metrics(top_ids(lam * Zd + (1 - lam) * Zb, 10),
                                  gold, ks=(10,))
        rows.append((-m['recall@10'].mean(), -m['ndcg@10'].mean(),
                     abs(lam - 0.5), lam))
    return min(rows)[-1]

LAMBDA = best_lambda(bm25_scores(BM25, [d2l.bm25_tokenize(
    q['question'], BM25_BEST['split_identifiers']) for q in TUNE]),
                     dense_scores(Q_TUNE),
                     [d2l.gold_chunk_ids(q, FULL) for q in TUNE])
t0 = time.perf_counter()
RANKED['RRF'] = [[i for i, _ in d2l.rrf_fuse([b, d], k=K_RRF)][:DEPTH]
                 for b, d in zip(RANKED['BM25'], RANKED['dense'])]
MS['RRF'] = (MS['BM25'] + MS['dense']
             + (time.perf_counter() - t0) / len(DEV) * 1e3)
t0 = time.perf_counter()
RANKED['weighted'] = top_ids(LAMBDA * zscore(S_DENSE)
                             + (1 - LAMBDA) * zscore(S_BM25), DEPTH)
MS['weighted'] = (MS['BM25'] + MS['dense']
                  + (time.perf_counter() - t0) / len(DEV) * 1e3)
M = {n: d2l.retrieval_metrics(r, GOLD) for n, r in RANKED.items()}
print(f'dense weight lambda = {LAMBDA} (chosen on {len(TUNE):,} training '
      f'questions)')
print(pd.DataFrame({n: {'Recall@10': boot(M[n]['recall@10']),
                        'nDCG@10': boot(M[n]['ndcg@10']),
                        'Recall@100': f'{M[n]["recall@100"].mean():.3f}'}
                    for n in ('BM25', 'dense', 'RRF', 'weighted')}).T)
b10, d10 = M['BM25']['recall@10'], M['dense']['recall@10']
print(f'found by exactly one of BM25 and dense: '
      f'{boot((b10 != d10).astype(float))}; by either: '
      f'{boot(np.maximum(b10, d10))}')
```

选定的权重为 $\lambda = 0.7$，以稠密为主。两种融合都保住嵌入器的召回率@10（0.99），且排名不劣于两份列表中较好的一份：nDCG@10 为 RRF 0.86、加权和 0.88，而 BM25 0.82、嵌入器 0.81。加权和略胜 RRF，但只在用训练问题调过权重时；RRF 无需任何调参——这正是本节末尾的检索器采用它的原因。oracle 显示两份列表合起来能握住多少：它在前十个之内为每个问题找到相关分块。融合也为每个问题找到一个，但只在它的前 100 个之内。

### 重排

至此两个检索器都分别编码问题与分块。这种*双编码器*在任何问题到来之前就把每个分块向量算好，但一个分块的向量必须预料任何人可能问到的问题。交叉编码器，如 :numref:`sec_lm_bert` 的 MNLI 分类器，把问题与分块作为一个输入一起读取，并对这对打分。它的注意力可以把问题中的一个词与回答它的句子连接起来，代价是每对一次前向传播，因此它只能重排双编码器找到的短列表 :cite:`Nogueira.Cho.2019`。

Qwen3-Reranker-0.6B 是一个被当作交叉编码器使用的解码器。它的提示给出指令、问题与分块，并要求回答“yes”或“no”。分数是 :numref:`subsec_lm_label_reader` 的标签打分，取两个标签，

$$
P(\text{yes}) = \frac{e^{z_{\text{yes}}}}{e^{z_{\text{yes}}} + e^{z_{\text{no}}}},
$$

其中 $z_{\text{yes}}$ 与 $z_{\text{no}}$ 是两个 token 的 logits：在排除其他一切答案后“yes”的概率。`rerank_yes_no` 构造模型卡上的提示，并把分块裁到 1,024 词元以内。

```{.python .input #retrieval-rerank-def}
%%tab pytorch
#@save
def rerank_yes_no(model, tokenizer, query, docs, instruction=None,
                  batch_size=16, max_len=1024):
    """P(yes) of a yes/no reranker (Qwen3-Reranker) that each document
    meets the query: the model card's prompt with the document cut to fit
    max_len tokens, scored by the normalized probability of 'yes' against
    'no' as the next token."""
    instruction = instruction or ('Given a web search query, retrieve '
                                  'relevant passages that answer the query')
    head = ('<|im_start|>system\nJudge whether the Document meets the '
            'requirements based on the Query and the Instruct provided. '
            'Note that the answer can only be "yes" or "no".<|im_end|>\n'
            f'<|im_start|>user\n<Instruct>: {instruction}\n'
            f'<Query>: {query}\n<Document>: ')
    tail = '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
    enc = lambda s: tokenizer(s, add_special_tokens=False)['input_ids']
    room = max_len - len(enc(head)) - len(enc(tail))
    prompts = [head + tokenizer.decode(enc(d)[:room]) + tail for d in docs]
    lp = d2l.label_logprobs(model, tokenizer, prompts, ['yes', 'no'],
                            sep='', batch_size=batch_size)
    return torch.exp(lp[:, 0]).numpy()
```

重排器以稠密视图读取每个分块，并以嵌入器的任务——`d2l.BOOK_TASK`，两个模型卡都作为默认给出的、关于网络搜索问题的句子——读取每个问题。我们没有为它写自己的任务：我们最初为书写的那条指令让嵌入器排名变差（:numref:`subsec_lm_emb_llm`），而重排器的措辞同样要在训练问题上选定。我们重排前 20 与前 100 个融合分块；100 个的分数——耗时数分钟——来自存储。重排器只重新排列它得到的分块，因此重排前 20 让召回率@20 与召回率@100 原封不动。一张“重排前 20 提升召回率@100”的表测量的是别的东西。

```{.python .input #retrieval-rerank}
%%tab pytorch
reranker = d2l.load_hf(RERANKER, revision=REV[RERANKER], dtype=DTYPE)
TEXT_OF = dict(zip(FULL.ids, TEXTS))  # the dense view: headings, then text
D0, D1 = RR_DEPTHS

def rerank(rows, depth):
    """P(yes) of the first depth fused chunks of the dev questions rows, as
    {question id: {chunk id: P(yes)}} in fused order, and the seconds per
    question. The first D0 chunks are one call, as the live run scores
    them, so the two runs share their batches."""
    P, t0 = {}, time.perf_counter()
    for i in rows:
        ids = RANKED['RRF'][i][:depth]
        p = np.concatenate([d2l.rerank_yes_no(
            *reranker, QUESTIONS[i], [TEXT_OF[c] for c in part],
            instruction=d2l.BOOK_TASK, batch_size=RR_BATCH,
            max_len=RR_MAX_LEN) for part in (ids[:D0], ids[D0:]) if part])
        P[DEV[i]['qid']] = dict(zip(ids, p.tolist()))
    return P, (time.perf_counter() - t0) / len(rows)

def reorder(fused, p_yes, depth):
    """The fused list with its first depth ids sorted by P(yes) (by chunk
    id; ties and ids without a score keep the fused order)."""
    head = fused[:depth]
    return (sorted([c for c in head if c in p_yes], key=lambda c: -p_yes[c])
            + [c for c in head if c not in p_yes] + fused[depth:])

if 'ret-rerank' in RERUN:
    P, sec = rerank(range(len(DEV)), D1)
    write_result('ret-rerank', p_yes=P, seconds_per_question=sec)
REG = read_result('ret-rerank')
live = range(len(DEV)) if RR_LIVE is None else range(RR_LIVE)
P0, sec0 = rerank(live, D0)  # the shorter depth, live
same = np.mean([list(REG['p_yes'][q['qid']]) == RANKED['RRF'][i][:D1]
                for i, q in enumerate(DEV)])
cover = np.mean([c in REG['p_yes'][q['qid']] for i, q in enumerate(DEV)
                 for c in RANKED['RRF'][i][:D1]])
diff = np.array([abs(p - REG['p_yes'][qid][c]) for qid, ps in P0.items()
                 for c, p in ps.items() if c in REG['p_yes'][qid]])
print(f'live against stored: same fused top {D1} for {same:.3f} of the '
      f'questions; P(yes) of {len(diff):,} pairs\n  differ by at most '
      f'{diff.max():.4f}')
assert cover >= (0.99 if GPU else 0.9), 'stored for other fused lists'
assert not GPU or np.quantile(diff, 0.99) <= 0.02, 'P(yes) disagree'
for depth in RR_DEPTHS:  # every row reorders the live fused lists
    scores = P0 if depth == D0 and RR_LIVE is None else REG['p_yes']
    RANKED[f'RRF + rerank@{depth}'] = [
        reorder(RANKED['RRF'][i], scores[q['qid']], depth)
        for i, q in enumerate(DEV)]
    MS[f'RRF + rerank@{depth}'] = MS['RRF'] + 1e3 * (
        sec0 if depth == D0 else REG['seconds_per_question'])
print(f'reranking {D0} chunks: {sec0 * 1e3:.0f} ms per question on '
      f'{DEVICE} (live' + ('' if RR_LIVE is None else '; scores stored') + ')')
print(f'reranking {D1} chunks: {REG["seconds_per_question"] * 1e3:.0f} ms '
      f'per question (stored, {REG["machine"]["gpu"].split(",")[0]})')
del reranker
d2l.lm_free()
```

在 GPU 上重排 20 个分块每问约四分之一秒，100 个约 1.2 s。这使重排器成为迄今最昂贵的阶段：BM25、嵌入器与融合合计每问约一毫秒（问题一次性编码）。存储的分数与实时运行在打印出的位数上一致。

晚期交互介于两种设计之间：它为每个分块的每个 token 存一个向量，在检索时与问题的 token 向量匹配（:numref:`sec_lm_encoders_fr`）。

### 比较检索器

下一个单元格打印每个检索器的各度量（含按文档的区间）、每问耗时，以及在同一问题上的配对差值。它还把问题分成两类。*标识符问题*是问题或参考答案中含有代码的问题，如带点的名字或一次调用；220 个中有 80 个。它们只来自 28 个文档，太少而无法重采样，因此用符号翻转检验决定：随机翻转每个文档的均值差符号，问总和与观测的一样远离零的频率有多高。

```{.python .input #retrieval-stack}
%%tab pytorch
R0, R1 = (f'RRF + rerank@{n}' for n in RR_DEPTHS)
ORDER = ['BM25 (k1 1.2, b 0.75)', 'BM25', 'dense', 'RRF', 'weighted', R0, R1]
M = {n: d2l.retrieval_metrics(RANKED[n], GOLD) for n in ORDER}
KS = ('recall@1', 'recall@5', 'recall@10', 'mrr@10', 'ndcg@10')
TAB = pd.DataFrame({n: {k: boot(M[n][k]) for k in KS} | {
    'recall@100': f'{M[n]["recall@100"].mean():.3f}',
    'ms': f'{MS[n]:.1f}'} for n in ORDER}).T
print(TAB[list(KS[:3])].to_string())  # two tables: the page's width
print(TAB[list(KS[3:]) + ['recall@100', 'ms']].to_string())
better = max(('BM25', 'dense'), key=lambda n: M[n]['recall@10'].mean())
DELTAS = [  # (row, against, metric, questions)
    ('BM25', 'BM25 (k1 1.2, b 0.75)', 'recall@10', 'all'),
    *[('dense', 'BM25', k, sub) for k in ('recall@10', 'ndcg@10')
      for sub in ('all', 'identifier', 'other')],
    *[('RRF', n, k, 'all') for n in ('BM25', 'dense')
      for k in ('recall@10', 'ndcg@10')],
    ('weighted', 'RRF', 'recall@10', 'all'),
    ('weighted', 'RRF', 'ndcg@10', 'all'),
    (R0, 'RRF', 'ndcg@10', 'all'), (R0, 'RRF', 'recall@10', 'all'),
    (R1, R0, 'ndcg@10', 'all'), (R1, R0, 'recall@10', 'all')]
rows = []
for a, b, k, sub in DELTAS:
    keep = {'all': IDENT | ~IDENT, 'identifier': IDENT, 'other': ~IDENT}[sub]
    rows.append({'difference': f'{a} - {b}', 'metric': k,
                 'questions': f'{sub} ({keep.sum()})', 'mean [95% CI]': boot(
                     M[a][k][keep], M[b][k][keep], CLUSTER[keep])})
D = pd.DataFrame(rows)
col = D['mean [95% CI]']  # the sign-flip note goes below the table
D['mean [95% CI]'] = col.str.replace(r' \(.*\)$', '', regex=True)
print(D.to_string(index=False))
for line in [f'  {d}, {m}, {q}: {n}' for d, m, q, n in zip(
        D.difference, D.metric, D.questions,
        col.str.extract(r' \((.*)\)$')[0]) if isinstance(n, str)]:
    print(line)
print(f'the better single retriever on dev is {better}')
print('* fewer than 100 questions or 30 documents: the interval is '
      'unreliable; with fewer\n  than 30 documents it resamples questions, '
      'ignores their correlation within a\n  document and is likely too '
      "narrow; the sign-flip p over the documents' mean\n  differences "
      'decides')
d2l.use_svg_display()
_, axes = d2l.plt.subplots(1, 2, figsize=(8.5, 3.6), layout='constrained')
for ax, k in zip(axes, ('recall@10', 'ndcg@10')):
    cis = [d2l.bootstrap_ci(M[n][k], cluster=CLUSTER) for n in ORDER]
    d2l.plot_intervals(ORDER, {k: ([r.mean for r in cis], [
        r.ci[0] for r in cis], [r.ci[1] for r in cis])}, 'retriever',
                       f'dev {k}', axes=ax)
```

在全部问题上，嵌入器比 BM25 多约 3 个点在前十个之内找到相关分块，区间 0.5 到 6 个点，而两者排名同样好：nDCG@10 相差 0.01，在噪声之内。分组显示各自强在何处。在另一类问题上嵌入器多 6 个点，区间不含零。在标识符问题上两者几乎同样频繁地找到相关分块（BM25 多两个问题），但 BM25 把它排得更高——nDCG@10 约高 0.09——这个差异被符号翻转检验拒绝为偶然（p 0.007）。开篇单元格在一个问题上显示了原因：嵌入器把关于某个函数的段落与同主题的其他段落排在一起，而该函数的确切名字为 BM25 把它抬到顶部。

融合保住嵌入器的召回率，排名优于两份列表。它比嵌入器 nDCG@10 高约 0.05，比 BM25 高 0.04，两个区间都不含零；它为 80% 的问题把相关分块排第一，而 BM25 为 76%、嵌入器为 70%。重排前 20 再次改善排名。它给融合的 nDCG@10 增加约 0.03，区间 0.005 到 0.05，为距完美排名剩余距离的五分之一，并把那 80% 抬到 84%。图显示同样的事：检索器在召回率@10（左）上差别不大，而在 nDCG@10（右）上差别更大。

两个改动没有增益，两者都没有增益的余地。在 BM25 上调参没有改变任何一个开发问题的召回率@10，正如平坦的网格所料。把重排从 20 个分块改为 100 个没有移动 nDCG@10，却多花五倍时间，因为除了一个问题之外，前 20 个融合分块已经持有相关分块。

“稠密检索胜过 BM25”是关于一个语料库、一个问题集与一个模型的断言。我们的问题从本书的段落起草并复用其中的稀有词（:numref:`sec_lm_text_embeddings`），这让数词成为一个极高的下限。BEIR 基准测试 :cite:`Thakur.Reimers.Ruckle.ea.2021` 发现，在一个集合上训练的稠密检索器在另一个集合上常常低于 BM25。两个断言都幸存下来的建议是保留词索引并融合而非二选一：两者都跑再融合，每问约一毫秒，覆盖两种失败。

## 近似最近邻
:label:`subsec_lm_ann`

对本书而言平铺扫描无需帮手，但其代价随集合增长。131,072 个向量的合成矩阵在 GPU 上已每问 0.33 ms。一亿个网络段落、每 1,024 个坐标各两字节，共约 200 GB 向量；若装得进卡，扫描每问约需四分之一秒。我们从零构建两个近似索引，通过 Faiss——一个带 Python 接口的 C++ 向量索引库——使用第三个，并在更大的集合上测量三者。

### 倒排文件

第一个索引又是词索引，只是用聚类代替词。k-means 把空间切成 $n_{\text{list}}$ 个单元，每个单元持有最接近一个质心的向量，向量按单元分组存储。一个问题找到其 $n_{\text{probe}}$ 个最近质心，只扫描它们的单元。单元等大时，它比较

$$
n_{\text{list}} + n_{\text{probe}}\, \frac{N}{n_{\text{list}}}
$$

个向量而非 $N$ 个：先是质心，再是被探测的单元。索引放弃的是精确性：一个恰好落在未被探测单元边界之外的近邻永远看不到（:numref:`fig_lm_ivf_pq` 右侧）。`kmeans` 交替地把每个向量指派给最近质心、把每个质心移向其向量均值（Lloyd 算法），从 k-means++ 种子出发——它把最初的质心彼此分开。`IVFIndex` 逐单元存储向量并精确扫描被探测的单元。

```{.python .input #retrieval-kmeans-ivf-def}
%%tab pytorch
#@save
def kmeans(X, n_clusters, n_iter=20, seed=0):
    """Lloyd's k-means of the rows of X from a seeded k-means++ start:
    (centroids (n_clusters, d), assign (N,)) as tensors on X's device,
    assign naming each row's nearest centroid. A cluster that loses all
    its rows keeps its centroid."""
    X = torch.as_tensor(X, dtype=torch.float32)
    x2, gen = (X ** 2).sum(1), torch.Generator().manual_seed(seed)

    def nearest(C):  # ||x||^2 is the same for every centroid: left out
        c2 = (C ** 2).sum(1)
        return torch.cat([(c2 - 2 * Xb @ C.T).argmin(1)
                          for Xb in X.split(8192)])

    def pick(d2):  # a row drawn with probability proportional to d2
        w = d2.double().cpu().clamp(min=0)
        if w.sum() == 0:
            return torch.randint(len(X), (1,), generator=gen).item()
        return torch.multinomial(w, 1, generator=gen).item()

    C = [X[pick(torch.ones(len(X)))]]
    d2 = x2 - 2 * X @ C[0] + C[0] @ C[0]
    for _ in range(1, n_clusters):  # k-means++: far rows are likelier
        C.append(X[pick(d2)])
        d2 = torch.minimum(d2, x2 - 2 * X @ C[-1] + C[-1] @ C[-1])
    C = torch.stack(C)
    for _ in range(n_iter):
        assign = nearest(C)
        counts = torch.bincount(assign, minlength=n_clusters)
        sums = torch.zeros_like(C).index_add_(0, assign, X)
        keep = counts > 0
        C[keep] = sums[keep] / counts[keep, None]
    return C, nearest(C)

#@save
class IVFIndex:
    """Inverted file index: the k-means cells of the training vectors; a
    query scans the vectors of its nprobe nearest cells exactly, by
    squared Euclidean distance (for unit vectors, the cosine order)."""
    def __init__(self, nlist, nprobe=1):
        self.nlist, self.nprobe = nlist, nprobe

    def train(self, X, n_iter=20, seed=0):
        self.centroids = d2l.kmeans(X, self.nlist, n_iter, seed)[0]

    def _cells(self, X, n):
        """The n nearest cells of each row of X."""
        d = (self.centroids ** 2).sum(1) - 2 * X @ self.centroids.T
        return d.topk(n, dim=1, largest=False).indices

    def add(self, X):
        """Store the rows of X (ids 0, 1, ...) grouped by cell."""
        X = torch.as_tensor(X, dtype=torch.float32)
        cell = self._cells(X, 1)[:, 0]
        self.ids = torch.argsort(cell, stable=True)
        self.X = X[self.ids]
        sizes = torch.bincount(cell, minlength=self.nlist)
        self.start = torch.cat([torch.zeros(1, dtype=torch.long),
                                sizes.cumsum(0)])  # cell c: start[c:c + 2]

    def search(self, Q, k):
        """(distances, ids) of the k nearest stored rows per query, nearest
        first, among the probed cells; id -1 where they hold fewer."""
        Q = torch.as_tensor(Q, dtype=torch.float32)
        D = torch.full((len(Q), k), torch.inf)
        I = torch.full((len(Q), k), -1, dtype=torch.long)
        for j, cells in enumerate(self._cells(Q, self.nprobe).tolist()):
            rows = torch.cat([torch.arange(self.start[c], self.start[c + 1])
                              for c in cells])
            top = ((self.X[rows] - Q[j]) ** 2).sum(1).topk(
                min(k, len(rows)), largest=False)
            n = len(top.values)
            D[j, :n], I[j, :n] = top.values, self.ids[rows[top.indices]]
        return D, I
```

### 乘积量化

倒排文件仍以完整形式存储每个向量。Faiss 的 CPU 索引持有 float32，是我们存储的 float16 向量的两倍字节，因此一个向量占 4 KB；此后的字节数均按 float32 计。:citet:`Jegou.Douze.Schmid.2011` 存储一个短码并从码中计算距离而不解码。本节最巧妙的主意正在于此，值得理解的步骤是如何从码中读出距离。

把 $\mathbf{x} \in \mathbb{R}^m$ 切成 $M$ 个各含 $m/M$ 个坐标的块 $\mathbf{x}^{(1)}, \ldots, \mathbf{x}^{(M)}$。对每个位置 $j$，在该位置的块上用 k-means 学习 $K$ 个质心 $\mathbf{c}_{j,0}, \ldots, \mathbf{c}_{j,K-1}$ 的码本，并用最近质心的下标 $i_j$ 替换 $\mathbf{x}^{(j)}$。码 $(i_1, \ldots, i_M)$ 占 $M \log_2 K$ 位，$K = 256$ 时每块一字节，而重构 $\hat{\mathbf{x}}$ 拼接所选质心。$M$ 个各有 $K$ 项的码本命名 $K^M$ 个重构；小码本之积给了这方法它的名字。

最小的情形可以手算（:numref:`fig_lm_ivf_pq` 左侧）。取 $m = 4$、$M = 2$、$K = 2$，前两个坐标的码本为 $\{(1, 0), (0, 1)\}$，后两个为 $\{(1, 1), (-1, 0)\}$。对 $\mathbf{x} = (0.9, 0.2, -0.8, 0.1)$，第一块最接近 $(1, 0)$（平方距离 0.05 对 1.45），第二块最接近 $(-1, 0)$（0.05 对 4.05），因此码为 $(0, 1)$，$\hat{\mathbf{x}} = (1, 0, -1, 0)$。现在取问题 $\mathbf{y} = (1, 1, 0, 0)$。它的第一块 $(1, 1)$ 与第一码本两个质心的平方距离都是 1；第二块 $(0, 0)$ 与第二码本质心的距离是 2 和 1。把这四个数放进表 $T$，从 $\mathbf{y}$ 到码的距离就是 $T_1[0] + T_2[1] = 1 + 1 = 2$，两次查表即得，无需解码任何东西。$\mathbf{x}$ 的精确平方距离是 1.30。

![乘积量化与倒排文件。左：手算情形，$m = 4$、$M = 2$、$K = 2$。$\mathbf{x}$ 的每个块被替换为最近质心的下标（质心旁的平方距离），因此码为 $(0, 1)$。对问题 $\mathbf{y}$，表 $T_j[i]$ 存放 $\mathbf{y}$ 的每个块到每个质心的平方距离，到码的距离即码所选中的两个条目之和。右：k-means 把平面切成 $n_{\textrm{list}} = 8$ 个单元（质心为菱形）；问题扫描其 $n_{\textrm{probe}} = 2$ 个最近单元（阴影）中的点，并漏掉恰好在边界另一侧的最近点。](../img/mdl-lm-encoders-ivf-pq.svg)
:label:`fig_lm_ivf_pq`

查表在一般情形也成立，因为平方距离是坐标之和、因而也是块之和。对保持精确的问题 $\mathbf{y}$，

$$
\|\mathbf{y} - \hat{\mathbf{x}}\|^2 = \sum_{j=1}^{M} \big\|\mathbf{y}^{(j)} - \mathbf{c}_{j,i_j}\big\|^2 = \sum_{j=1}^{M} T_j[i_j].
$$
:eqlabel:`eq_lm_adc`

表 $T_j[i] = \|\mathbf{y}^{(j)} - \mathbf{c}_{j,i}\|^2$ 有 $MK$ 项，只依赖问题，因此每个问题构建一次，代价 $Km$ 次乘加——$K = 256$ 时相当于 256 次精确距离；此后每个码 $M$ 次查表，与 $m$ 无关。只有存储的向量被量化，因此名为*非对称距离计算*（asymmetric distance computation）。$m = 1{,}024$、$M = 64$、$K = 256$ 时一个码占 64 字节，而 float32 下为 4,096，再加上整个集合的 1 MiB 码本。

距离错得多远？记 $\mathbf{e} = \mathbf{x} - \hat{\mathbf{x}}$ 为量化误差。三角不等式同时对所有问题的误差设界，

$$
\big|\, \|\mathbf{y} - \mathbf{x}\| - \|\mathbf{y} - \hat{\mathbf{x}}\| \,\big| \le \|\mathbf{e}\|,
$$

因此量化得好的向量排名也好。在手算情形中，距离的误差 $|\sqrt{1.30} - \sqrt{2}| = 0.27$ 保持在 $\|\mathbf{e}\| = \sqrt{0.10} = 0.32$ 之下。与距离一样，$\|\mathbf{e}\|^2$ 是块之和，因此量化器的均方误差是其 $M$ 个码本畸变之和，每个由其自身的 k-means 最小化。

平均而言我们还能说更多。把 $\mathbf{y} - \mathbf{x} = (\mathbf{y} - \hat{\mathbf{x}}) - \mathbf{e}$ 代入得

$$
\|\mathbf{y} - \mathbf{x}\|^2 = \|\mathbf{y} - \hat{\mathbf{x}}\|^2 - 2\,(\mathbf{y} - \hat{\mathbf{x}})^\top \mathbf{e} + \|\mathbf{e}\|^2.
$$

收敛时每个质心是其单元均值，因此 $\mathbf{e}$ 的每个块在其码本的每个单元中均值为零。由此推出两点。$\hat{\mathbf{x}}$ 的每个块在单元内恒定，因此 $\hat{\mathbf{x}}^\top \mathbf{e}$ 平均为零；而对与 $\mathbf{x}$ 独立的 $\mathbf{y}$，$\mathbf{y}^\top \mathbf{e}$ 亦然。因此中间项在平均意义上消失。对存储向量取平均，非对称距离比真实平方距离小平均畸变，且对每个问题小同样的量。单对可以偏向任何一方：手算情形高估。一个对所有向量相同的平移不会改变排名。真正重排近邻的是逐向量变化的部分：交叉项——平均为零但不是对每个向量——以及 $\|\mathbf{e}\|^2$。界限把两者合起来限制：两个彼此比其量化误差更近的近邻可以换位。

乘积量化器像低秩近似一样压缩每个向量（:numref:`sec_mdl-svd-low-rank`）：但低秩近似把每个向量投到同一个共享子空间，量化器为每个块在有限个点中选一个——它的重构构成网格而非子空间。`ProductQuantizer` 为每个块拟合一个码本并把每个下标存为一字节。它的参数沿用 Faiss：`m` 是块数，即我们的 $M$，`nbits` 是 $\log_2 K$。

```{.python .input #retrieval-pq-def}
%%tab pytorch
#@save
class ProductQuantizer:
    """Product quantization: a vector of d coordinates is cut into m
    sub-vectors, each replaced by the index of the nearest of 2^nbits
    centroids of its own k-means codebook (one byte per sub-vector here).
    A query's squared distances to all codes are sums of m entries of a
    table computed once per query: the asymmetric distance."""
    def __init__(self, m, nbits=8):
        if not 1 <= nbits <= 8:
            raise ValueError('codes are stored as one byte per sub-vector')
        self.m, self.nbits = m, nbits

    def _split(self, X):  # (..., d) -> (..., m, d / m)
        X = torch.as_tensor(X, dtype=torch.float32)
        if X.shape[-1] % self.m:
            raise ValueError(f'{X.shape[-1]} coordinates in {self.m} parts')
        return X.reshape(*X.shape[:-1], self.m, X.shape[-1] // self.m)

    def fit(self, X, n_iter=20, seed=0):
        S = self._split(X)
        self.codebooks = torch.stack([d2l.kmeans(  # (m, 2^nbits, d / m)
            S[:, j], 2 ** self.nbits, n_iter, seed)[0] for j in range(self.m)])
        return self

    def encode(self, X):
        """Codes (N, m), uint8: the nearest centroid of each sub-vector."""
        S, c2 = self._split(X), (self.codebooks ** 2).sum(-1)
        return torch.cat([(c2 - 2 * torch.einsum(
            'nmd,mkd->nmk', block, self.codebooks)).argmin(-1)
                          for block in S.split(1024)]).to(torch.uint8)

    def decode(self, codes):
        """The reconstructions x-hat (N, d) of codes."""
        codes = torch.as_tensor(codes).long()
        return self.codebooks[torch.arange(self.m), codes].flatten(1)

    def adc_table(self, q):
        """(m, 2^nbits) squared distances of q's sub-vectors to the
        centroids."""
        return ((self._split(q)[:, None, :] - self.codebooks) ** 2).sum(-1)

    def adc_search(self, q, codes, k):
        """(distances, ids) of the k codes nearest to the query q, or to
        each row of q, by m table look-ups per code."""
        q = torch.as_tensor(q, dtype=torch.float32)
        codes = torch.as_tensor(codes).long()  # a no-op if already int64
        if q.ndim == 2:
            out = [self.adc_search(row, codes, k) for row in q]
            return tuple(torch.stack(t) for t in zip(*out))
        d = self.adc_table(q)[torch.arange(self.m), codes].sum(1)
        top = d.topk(min(k, len(d)), largest=False)
        return top.values, top.indices
```

该单元格核对手算情形，再在 20,000 个点的混合分布上核对五条断言——64 维中 16 个高斯分布的混合，是我们已知其结构、且小到可以逐对核对的合成数据，$M = 8$、$K = 256$：(1) 表给出到重构的距离；(2) 界限成立；(3) $\mathbf{y}^\top \mathbf{e}$ 与 $\hat{\mathbf{x}}^\top \mathbf{e}$ 平均为零；(4) Faiss 给定我们的码本，指派我们的码；(5) 畸变是各块畸变之和。

```{.python .input #retrieval-pq-check}
%%tab pytorch
pq = d2l.ProductQuantizer(2, nbits=1)  # m = 4, M = 2, K = 2, set by hand
pq.codebooks = torch.tensor([[[1., 0.], [0., 1.]], [[1., 1.], [-1., 0.]]])
x, y = torch.tensor([[0.9, 0.2, -0.8, 0.1]]), torch.tensor([1., 1., 0., 0.])
code = pq.encode(x)
x_hat, table = pq.decode(code), pq.adc_table(y)
adc_hand = table[torch.arange(2), code[0].long()].sum()  # two look-ups
print(f'code {code[0].tolist()}, x_hat {x_hat[0].tolist()}')
print(pd.DataFrame(table.numpy(), index=['j = 1', 'j = 2'],
                   columns=['i = 0', 'i = 1']))
print(f'ADC {adc_hand:.2f}; |y - x_hat|^2 {((y - x_hat) ** 2).sum():.2f}; '
      f'|y - x|^2 {((y - x) ** 2).sum():.2f}; |d - d_A| '
      f'{abs((y - x).norm() - (y - x_hat).norm()):.3f} <= |x - x_hat| '
      f'{(x - x_hat).norm():.3f}')
rng = np.random.default_rng(0)  # 16 Gaussians in R^64
mu = 2 * rng.standard_normal((16, 64))
draw = lambda n: torch.tensor(mu[rng.integers(16, size=n)]
                              + rng.standard_normal((n, 64)))
Xg, Yg = draw(20_000).float(), draw(1_000).float()
pq = d2l.ProductQuantizer(8, nbits=8).fit(Xg)
codes = pq.encode(Xg)
Xh = pq.decode(codes)
adc = torch.stack([pq.adc_table(y)[torch.arange(8), codes.long()].sum(1)
                   for y in Yg[:20]]).double()  # (20 queries, all codes)
exact = ((Yg[:20, None].double() - Xh.double()) ** 2).sum(-1)
print(f'(1) table against reconstruction distances: largest relative '
      f'difference {((adc - exact).abs() / exact).max():.1e}')
qi, xi = rng.integers(1_000, size=10**5), rng.integers(20_000, size=10**5)
Y, X0, X1 = Yg.double()[qi], Xg.double()[xi], Xh.double()[xi]
gap = ((Y - X0).norm(dim=1) - (Y - X1).norm(dim=1)).abs()
print(f'(2) |d - d_A| <= |x - x_hat| on {len(qi):,} pairs: '
      f'{(gap <= (X0 - X1).norm(dim=1) + 1e-9).float().mean():.4f}')
se = lambda v: v.std() / len(v) ** 0.5  # standard error of a mean
cross, own = (Y * (X0 - X1)).sum(1), (X1 * (X0 - X1)).sum(1)
print(f'(3) mean (standard error) of y^T e {cross.mean():.4f} '
      f'({se(cross):.4f}), of x_hat^T e {own.mean():.4f} ({se(own):.4f})')
fpq = faiss.IndexPQ(64, 8, 8)
faiss.copy_array_to_vector(pq.codebooks.numpy().ravel(), fpq.pq.centroids)
fpq.is_trained = True
same = (fpq.sa_encode(Xg.numpy()) == codes.numpy()).all(1).mean()
print(f'(4) Faiss codes with our codebooks equal ours for {same:.4f} of '
      f'the vectors')
err2 = ((Xg - Xh) ** 2).double()  # (N, 64): squared error per coordinate
blocks = err2.reshape(-1, 8, 8).sum(-1).mean(0)  # each block's distortion
print(f'(5) mean |e|^2 {err2.sum(1).mean():.3f} = sum of the 8 blocks\' '
      f'distortions {blocks.sum():.3f}\n    ('
      + ', '.join(f'{b:.2f}' for b in blocks) + ')')
assert abs(adc_hand - 2.0) < 1e-6
assert ((adc - exact).abs() / exact).max() < 1e-5
assert bool((gap <= (X0 - X1).norm(dim=1) + 1e-9).all())
assert abs(cross.mean()) < 3 * se(cross) and abs(own.mean()) < 3 * se(own)
assert same >= 0.999
assert abs(err2.sum(1).mean() - blocks.sum()) < 1e-9 * blocks.sum()
```

五条全部成立。表与重构距离在相对误差 $2 \times 10^{-7}$ 内一致，界限在每对上成立，$\mathbf{y}^\top \mathbf{e}$ 与 $\hat{\mathbf{x}}^\top \mathbf{e}$ 的均值在约一个标准差之内为零——这正是不含信号时的位置。Faiss 为每个向量指派我们的码。均方误差约 36，是八个约 4.5 的块畸变之和；对照 64——一个点距其自身高斯中心的均方距离——它说明码保住了聚类，而在其中损失了大部分位置。

两种索引可以组合。*IVF-PQ* 在倒排文件的每个单元中，存储其向量相对该单元质心的偏移的码。一个问题照常探测 $n_{\text{probe}}$ 个单元，并用为自身相对该单元质心的偏移构建的表给每个单元的码打分。于是每个向量只要它的码加一个 8 字节 id；粗质心与码本由整个集合共享。偏移比向量短，所以同样的码本以更小误差量化它们。但有一个代价，容易被忽略。两个接近的向量常常共享一个块的码，于是共享其重构：在那个块中，它们之间的比较误差不超过它们自身的小差。普通码无论向量落在何处都给接近的向量这种共享。偏移只给同一单元内的近邻这种共享；跨边界两侧的两个近邻从不同质心编码，它们的误差独立。哪个效应占优取决于一个问题的近邻散布在多少单元中，我们将两者都测。

### 可导航小世界图

第三个索引不需要单元。把每个向量连向少数近邻并走图搜索：从某处出发，移到最接近问题者，当没有更近者时停下。在建设良好的图上，几十步穿过百万向量，正如一条熟人短链连接两个陌生人。走也可能过早停下，停在一个比它所有邻居都更接近问题、却不是总体最近的点。

从远离问题处出发的走需要许多短步。*分层可导航小世界图*（HNSW） :cite:`Malkov.Yashunin.2020` 因此加入层。每个向量在底层，一个按几何级数递减的随机子集也在其上的各层，那里的边是长的。搜索在顶层穿过集合，在底层精炼答案。

三个旋钮设定图。这里每个向量每层保留至多 32 条边（Faiss 的参数 `M`），底层至多两倍。构建者在选边时保留 $\mathit{efConstruction}$ 个候选。搜索在底层保留的不是一个当前向量，而是 $\mathit{efSearch}$ 个候选的列表，因此它能从死胡同退回；更长的列表找到更多真近邻，也更慢。前两个旋钮需要时可以查；$\mathit{efSearch}$ 是用户在检索时转动的那个，无需重建。边是 4 字节 id，因此 64 条边在底层每向量加 256 字节，加上其上的层略多一点，而向量本身 4,096 字节。图需要的内存与平铺索引差不多。

### 测量索引

要看见索引在工作，我们需要比本书更多的向量。压力集合在书的分块向量之外加入约 62,500 条维基百科段落——来自 Natural Questions 的搜索问题与段落对，正是 :numref:`sec_lm_text_embeddings` 在其上训练的；它们来自其对比训练未使用的那些对。同一模型嵌入它们，其中 1,000 个问题作为计时的查询。跑题的段落扩大了草堆，却没让本书的问题更难：这个集合检验索引能否找到精确近邻，而不是检索有多难。

```{.python .input #retrieval-stress}
%%tab pytorch
if 'ret-stress-emb' in RERUN:
    nq = pd.read_parquet(d2l.download_keyed('nq-pairs'))
    rows = np.random.default_rng(0).permutation(len(nq))[20_000:]
    passages = list(dict.fromkeys(nq.answer.iloc[rows]))  # distinct, in order
    at = {p: j for j, p in enumerate(passages)}
    pick = rows[np.random.default_rng(0).choice(len(rows), N_NQ_QUERIES,
                                                replace=False)]
    encoder = d2l.load_encoder(EMB, padding_side=QUERY['padding_side'],
                               dtype=DTYPE)
    P = d2l.embed_texts(*encoder, passages, pooling=QUERY['pooling'],
                        max_len=512)
    Q = embed_queries(encoder, nq['query'].iloc[pick].tolist(), NQ_TASK)
    del encoder
    d2l.lm_free()
    d2l.lm_save_rerun(ARTIFACTS['ret-stress-emb'][1], lambda path: np.savez(
        path, X=np.concatenate([X.cpu().numpy(), P.half().numpy()]),
        ids=np.array(FULL.ids + [f'nq:{j}' for j in range(len(passages))]),
        Q=Q.half().numpy(), q_gold=np.array([len(FULL) + at[p] for p in
                                             nq.answer.iloc[pick]]),
        config=json.dumps(CONFIG['ret-stress-emb'])))
with np.load(result_path('ret-stress-emb')) as Z:
    assert json.loads(str(Z['config'])) == json.loads(json.dumps(
        CONFIG['ret-stress-emb'])), 'D2L_RERUN=ret-stress-emb'
    XS, STRESS_IDS = Z['X'][:STRESS_N].astype(np.float32), Z['ids'][:STRESS_N]
    QS = Z['Q'].astype(np.float32)
    book_diff = np.abs(Z['X'][:len(FULL)].astype(np.float32)
                       - X.float().cpu().numpy()).max()
assert book_diff == 0, 'the stress file holds other book chunk vectors'
QD = Q_DEV.numpy()
print(f'{len(XS):,} vectors of {XS.shape[1]} coordinates '
      f'({XS.nbytes / 2**20:,.0f} MiB in float32), '
      f'{np.mean(np.char.startswith(STRESS_IDS, "sec512:")):.3f} of them '
      f'book chunks;\n  {len(QS):,} timed questions; book vectors differ from '
      f'the chunk vectors by at most {book_diff:.1e}')
```

该集合有 67,853 个向量，float32 下 265 MiB。沿其旋钮的每个索引，下一个单元格测量两种召回率。*对精确搜索的召回率*是索引对 1,000 个定时问题返回的精确十个近邻所占份额；它测索引。*任务召回率*是在全部 67,853 个向量中检索 220 个开发问题的召回率@10；它测结果读者所见。该单元格还记录单 CPU 线程上单问搜索的中位数（p50）与 95 分位延迟，以及每向量的字节数。

倒排文件有 1,024 个单元，接近 $\sqrt{16 N}$——在 16 次探测下比较向量数最少的计数（一道习题推导之）。IVF-PQ 存储 64 字节码，用三个 k-means 种子构建，另加 32 字节的。标 "ours" 的行给出 `IVFIndex` 与扫描全部码的 `ProductQuantizer` 的召回率；它们的延迟是纯 PyTorch 代码的延迟，量化器是对每个码的扫描的延迟，而非方法的延迟。

```{.python .input #retrieval-ann}
%%tab pytorch
d = XS.shape[1]
exact = faiss.IndexFlatL2(d)
exact.add(XS)
TRUE = exact.search(QS, 10)[1]  # the exact ten nearest of each question
ROWS = []

def threads(n):
    faiss.omp_set_num_threads(n)
    torch.set_num_threads(n)

def build(key, data, seed=0):
    """A Faiss index from its factory string, trained and filled with data
    (k-means seeded), and its build seconds."""
    threads(BUILD_THREADS)
    t0 = time.perf_counter()
    index = faiss.index_factory(data.shape[1], key)
    if key.startswith('IVF'):
        faiss.extract_index_ivf(index).cp.seed = seed
        if 'PQ' in key:
            index.pq.cp.seed = seed
    if key.startswith('HNSW'):
        index.hnsw.efConstruction = EF_CONSTRUCTION
    index.train(data)
    index.add(data)
    return index, time.perf_counter() - t0

def latency(search, Q):
    """p50 and p95 (ms) of one-question searches on one thread, after
    warm-up searches with the dev questions."""
    threads(1)
    for q in QD[:N_WARM]:
        search(q[None])
    t = []
    for q in Q:
        t0 = time.perf_counter()
        search(q[None])
        t.append(time.perf_counter() - t0)
    threads(BUILD_THREADS)
    return np.median(t) * 1e3, np.percentile(t, 95) * 1e3

def overlap(found, true):
    """Recall@10 against exact search: the share of the true ten found."""
    return np.mean([len(set(a) & set(b)) / 10 for a, b in zip(found, true)])

def record(family, knob, search, code_bytes, index_bytes, build_s, seed=0):
    """Recall against exact search, dev Recall@10, and one-thread latency."""
    threads(BUILD_THREADS)
    task = d2l.retrieval_metrics([[STRESS_IDS[i] for i in r if i >= 0]
                                  for r in search(QD)[1]], GOLD, ks=(10,))
    p50, p95 = latency(search, QS)
    ROWS.append(dict(family=family, knob=knob, seed=seed,
                     recall=overlap(search(QS)[1], TRUE),
                     task_recall=task['recall@10'].mean(), p50=p50, p95=p95,
                     code_bytes=code_bytes, index_bytes=index_bytes,
                     build_s=build_s))

def size(index):
    return len(faiss.serialize_index(index)) / index.ntotal

index, t = build('Flat', XS)
record('flat', '', lambda Q: index.search(Q, 10), 4 * d, size(index), t)
for fam, key, code in [('IVF-Flat', f'IVF{NLIST},Flat', 4 * d)] + [
        (f'IVF-PQ{M_}', f'IVF{NLIST},PQ{M_}', M_) for M_ in PQ_MS]:
    for seed in (PQ_SEEDS if fam == f'IVF-PQ{PQ_MS[0]}' else PQ_SEEDS[:1]):
        index, t = build(key, XS, seed)
        for p in (NPROBES if seed == PQ_SEEDS[0] else (16,)):
            faiss.extract_index_ivf(index).nprobe = p
            record(fam, f'nprobe {p}', lambda Q: index.search(Q, 10), code,
                   size(index), t, seed)
if STRESS_N is None:  # the reduced path builds no graph
    index, t = build(f'HNSW{HNSW_M}', XS)
    for ef in EF_SEARCHES:
        index.hnsw.efSearch = ef
        record(f'HNSW{HNSW_M}', f'efSearch {ef}',
               lambda Q: index.search(Q, 10), 4 * d, size(index), t)
threads(BUILD_THREADS)
t0 = time.perf_counter()
ivf = d2l.IVFIndex(NLIST, nprobe=16)
ivf.train(XS)
ivf.add(XS)
record('IVF-Flat (ours)', 'nprobe 16', lambda Q: [
    a.numpy() for a in ivf.search(Q, 10)], 4 * d, (ivf.X.numel() * 4 + len(
        ivf.ids) * 8 + ivf.centroids.numel() * 4) / len(XS),
       time.perf_counter() - t0)
t0 = time.perf_counter()
pq = d2l.ProductQuantizer(PQ_MS[0]).fit(XS)
codes = pq.encode(XS)  # one byte per sub-vector
idx = codes.long()  # the table look-ups take int64: converted once
record(f'PQ{PQ_MS[0]} (ours)', 'all codes', lambda Q: [
    a.numpy() for a in pq.adc_search(Q, idx, 10)], PQ_MS[0], (
        codes.numel() + pq.codebooks.numel() * 4) / len(XS),
       time.perf_counter() - t0)
if GPU:  # every question at once: a batched point, not a batch-1 latency
    XG = torch.from_numpy(XS).cuda()
    QG = torch.from_numpy(QS).cuda()
    secs = scan_seconds(QG, XG, reps=20)
    found = (QG @ XG.T).topk(10, dim=1).indices.cpu().numpy()
    ROWS.append(dict(family='flat, GPU, batched', knob=f'{len(QS)} at once',
                     seed=0, recall=overlap(found, TRUE),
                     p50=secs / len(QS) * 1e3, code_bytes=4 * d))
    del XG, QG
TABLE = pd.DataFrame(ROWS)
show_machine(machine())
print(TABLE.round({'recall': 4, 'task_recall': 4, 'p50': 4, 'p95': 4,
                   'index_bytes': 1, 'build_s': 1}).rename(columns={
    'task_recall': 'task rec.', 'code_bytes': 'code B',
    'index_bytes': 'index B', 'build_s': 'build s'}).to_string(index=False))
seeds = TABLE[(TABLE.family == f'IVF-PQ{PQ_MS[0]}') & (TABLE.knob ==
                                                        'nprobe 16')]
print(f'IVF-PQ{PQ_MS[0]}, nprobe 16, k-means seeds {list(seeds.seed)}: '
      f'recall {seeds.recall.min():.3f} to {seeds.recall.max():.3f}')
if 'ret-ann' in RERUN:
    write_result('ret-ann', rows=json.loads(TABLE.to_json(orient='records')))
reg = read_result('ret-ann', strict=False)
if reg is None:  # e.g. the reduced path, STRESS_N set
    print(f'the stored table was made with other settings than these '
          f'(N = {len(XS):,}, {NLIST} cells): no comparison')
else:
    reg = pd.DataFrame(reg['rows'])
    both = TABLE.merge(reg, on=['family', 'knob', 'seed'],
                       suffixes=('', '_reg'))
    both['recall_diff'] = (both.recall - both.recall_reg).abs()
    both['p50_ratio'] = both.p50 / both.p50_reg
    print(both.groupby('family', sort=False).agg(
        largest_recall_difference=('recall_diff', 'max'),
        median_p50_live_over_stored=('p50_ratio', 'median')).round(3))
```

倒排文件做到了计数所预测的事。16 次探测下它比较约 $1{,}024 + 16 \times 66 \approx 2{,}100$ 个向量而非 67,853 个——少 33 倍——比平铺扫描快约 35 倍，约 0.4 ms 对 16 ms。它损失召回率：16 次探测下返回精确近邻的 0.85，我们的 `IVFIndex` 不亚于 Faiss 的，64 次探测下 0.94。存储的表与此运行一致，召回率与延迟在约 10% 之内。

乘积量化以召回率换内存。IVF-PQ 每向量存 149 字节：64 字节码、8 字节 id，加上摊在此集合上的 62 字节粗质心与 15 字节码本。这比平铺索引少 27 倍，但对精确搜索的召回率停在约 0.6：三个 k-means 种子下 16 次探测为 0.59 到 0.60，64 次探测只有 0.62。32 字节的码明显损失更多（0.52 对约 0.6，远在种子散布之外）。这些正是界限允许的交换：彼此比其量化误差更近的近邻。有一行例外。我们的 `ProductQuantizer`——编码向量本身并扫描每个码——达到 0.69，超过任何探测次数下的 IVF-PQ，尽管 IVF-PQ 编码更短的偏移、本应造成更小误差。

该怪探测，还是编码？64 次探测仍停在 0.62，已指向编码。下一个单元格定论。它构建 IVF-PQ，64 字节码，1 到 1,024 个单元，并探测每个单元，于是没有近邻因落在未被探测的单元而被漏掉；一个单元就是普通乘积量化。对每个它打印对精确搜索的召回率、码的均方误差 $\|\mathbf{e}\|^2$，以及每个问题的十个精确近邻中落在最近者单元中的份额。

```{.python .input #retrieval-ivfpq-cells}
%%tab pytorch
cells_rows = []
for nlist in [1] + [n for n in (16, 64, 256) if n < NLIST] + [NLIST]:
    key = f'PQ{PQ_MS[0]}' if nlist == 1 else f'IVF{nlist},PQ{PQ_MS[0]}'
    index, t = build(key, XS)
    if nlist > 1:  # every cell probed: the coding is all that differs
        faiss.extract_index_ivf(index).nprobe = nlist
        cell = faiss.extract_index_ivf(index).quantizer.search(XS, 1)[1][:, 0]
    else:
        cell = np.zeros(len(XS), dtype=int)
    err = ((XS - index.sa_decode(index.sa_encode(XS))) ** 2).sum(1).mean()
    cells_rows.append({'cells': nlist, 'vectors per cell': len(XS) // nlist,
                       'recall': overlap(index.search(QS, 10)[1], TRUE),
                       'mean |e|^2': err, 'top 10 in the cell of the 1st':
                       (cell[TRUE] == cell[TRUE[:, :1]]).mean()})
print(f'PQ{PQ_MS[0]} codes; residual codes in every cell, all cells probed')
print(pd.DataFrame(cells_rows).round(3).to_string(index=False))
```

偏移兑现了承诺：随单元缩小，码的均方误差从 0.41 降到 0.30。召回率反向移动，从一个单元的 0.70 到 1,024 个的 0.63，尽管探测了每个单元。最后一列解释之。一个单元时，每对近邻编码方式相同，两个共享某块码的接近向量共享其重构：在那个块中它们的比较误差不超过自身的小差。1,024 个单元时，一个问题的十个精确近邻只有约一半落在最近者的单元中。其余对别的质心编码，其误差变得独立。一旦误差不再共享，更小的误差帮助甚微。探测全部 1,024 个单元只把召回率抬到 0.63——从 64 次探测的 0.62：IVF-PQ 在此集合上相对普通码的损失在编码中，不在探测中。

码丢掉的，通常用磁盘上保留的精确向量对最好的一百个候选重新打分来修复（:numref:`subsec_lm_emb_compress` 中二进制向量的重打分是更便宜的表亲：它用了精确问题，却把段落保留为一位）。

在此规模上图胜出。HNSW 在 $\mathit{efSearch} = 32$ 时约 0.3 ms 返回精确近邻的 0.97，在 256 时 2 ms 之内返回 0.998，每向量除向量本身外加 272 字节——几乎全是边——构建约 15 s，八线程。

任务召回率下降少得多，因为它需要十个之中有一个相关分块，而对精确搜索的召回率计全部十个近邻。16 次探测的 IVF-Flat 漏掉 15% 的精确近邻，任务召回率只丢约 0.02。IVF-PQ64 漏掉 40%，丢 0.05 到 0.09，取决于 k-means 种子。对精确搜索的召回率测索引，任务召回率测用户注意到的。

```{.python .input #retrieval-tradeoff}
%%tab pytorch
PLOT = TABLE[(TABLE.seed == 0) & ~TABLE.family.str.contains('batched')]
families = list(PLOT.family.unique())
_, axes = d2l.plt.subplots(1, 2, figsize=(8.5, 3.6), layout='constrained')
for ax, col, label in zip(axes, ('recall', 'task_recall'), (
        'Recall@10 against exact search', 'dev Recall@10 (task)')):
    lines = [PLOT[PLOT.family == f] for f in families]
    d2l.plot([t.p50.tolist() for t in lines], [t[col].tolist() for t in lines],
             'p50 latency (ms), one question', label, xscale='log',
             legend=families if col == 'task_recall' else None, axes=ax,
             fmts=[f'C{i}-' for i in range(len(lines))],
             legend_loc='lower right')
    for i, t in enumerate(lines):
        ax.scatter(t.p50, t[col], s=10 + 150 * t.code_bytes / (4 * d),
                   color=f'C{i}', alpha=0.6)
```

左面板中，HNSW 在它达到的每个延迟上都高于其他每条曲线，IVF-PQ（标记最小）在低召回率处趋平。右面板中多数曲线在几分之一延迟内爬到距平铺扫描 0.99 几个点之内。最后一个单元格在单线程搜索中挑出返回至少 0.95 精确近邻的最快者，并与平铺扫描对照。

```{.python .input #retrieval-crossover}
%%tab pytorch
cpu = TABLE[~TABLE.family.str.contains('batched') & (TABLE.seed == 0)]
good = cpu[cpu.recall >= 0.95].sort_values('p50')
flat = cpu[cpu.family == 'flat'].iloc[0]
hnsw = good[good.family == f'HNSW{HNSW_M}'].head(1)
for _, r in hnsw.iterrows():  # the fastest HNSW search with recall >= 0.95
    print(f'{r.family}, {r.knob}: recall {r.recall:.3f} at p50 {r.p50:.3f} ms;'
          f' flat scan {flat.p50:.2f} ms, {flat.p50 / r.p50:.2g} times longer')
if hnsw.empty:
    print(f'no HNSW{HNSW_M} search reaches recall 0.95' if STRESS_N is None
          else 'no HNSW graph on the reduced path')
print(f'fastest configuration with recall >= 0.95 at N = {len(XS):,}: '
      f'{good.iloc[0].family}' + (f', {good.iloc[0].knob}'
                                 if good.iloc[0].knob else ''))
```

该单元格选 $\mathit{efSearch} = 32$ 的 HNSW，在同一线程上比平铺扫描快约 50 倍。哪个索引正确取决于机器与问题到达方式。对一次一个问题、内存放得下向量的 CPU，图是对的索引。当问题成批到达、向量装进 GPU（float16 下 24 GB 约一千万个），精确扫描是对的索引。GPU 以每问 0.005 ms 扫完 1,000 个定时问题，返回精确近邻的 0.9994；差额是 float16 舍入——它使向量不再恰好单位长度，于是内积与距离对少数近乎打平的次序给出不同答案。而当内存是限制时，IVF-PQ 用 64 GB 码而非 4 TB float32 装十亿向量。

## 书检索器
:label:`subsec_lm_book_retriever`

以上的一切现在成为本部分其余章节调用的检索器。BM25 在稀疏视图上以训练问题上选定的参数运行。嵌入器精确扫描存储的分块向量，因为 5,324 个分块下没有更快的索引，而 $k = 60$、无需调权重的 RRF 融合两份列表。重排器默认关闭，除非给检索器一个重排器且搜索设置 `rerank_k`——它给每次搜索加约四分之一秒。`index='hnsw'` 或 `'ivfpq'` 在首次使用时构建 Faiss 索引。嵌入器是一个由检索器与后续章节共享的常量。

```{.python .input #retrieval-default-embedder}
%%tab pytorch
#@save
# The embedder that the retriever, this chapter and later chapters use
DEFAULT_EMBEDDER = 'Qwen/Qwen3-Embedding-0.6B'
```

一次搜索返回 `Hit` 记录：分块 id、最终分数与排名、文本与标题路径，以及每个阶段的分数，让调用者看得见一个分块为何被找到。

```{.python .input #retrieval-retriever-def}
%%tab pytorch
#@save
Hit = collections.namedtuple('Hit',
                             'chunk_id score rank text heading_path scores')

#@save
class BookRetriever:
    """Hybrid retrieval over the book corpus: BM25 over the 'sparse' view
    and a dense embedder over the 'dense' view, fused by reciprocal rank,
    optionally reranked by a yes/no reranker (which reads the 'dense' view
    with the embedder's instruction, BOOK_TASK). dense=None gives a
    BM25-only retriever; index 'flat' scans all chunk vectors, 'hnsw' and
    'ivfpq' build Faiss indexes on first use."""
    # BM25 parameters chosen on the book's training questions
    BM25_PARAMS = dict(k1=1.2, b=0.9, split_identifiers=True)

    def __init__(self, corpus=None, dense=DEFAULT_EMBEDDER, index='flat',
                 reranker=None, fusion='rrf', rrf_k=60, device=None,
                 cache=True, bm25_params=None):
        if fusion != 'rrf' or index not in ('flat', 'hnsw', 'ivfpq'):
            raise ValueError(f'fusion {fusion!r} or index {index!r}')
        self.corpus = d2l.book_corpus() if corpus is None else corpus
        self.bm25_params = dict(self.BM25_PARAMS if bm25_params is None
                                else bm25_params)
        p = self.bm25_params
        self.bm25 = d2l.BM25Index(
            [d2l.bm25_tokenize(t, p['split_identifiers'])
             for t in self.corpus.texts('sparse')], k1=p['k1'], b=p['b'])
        self.dense, self.index, self.reranker = dense, index, reranker
        self.rrf_k, self.cache = rrf_k, cache
        self.device = device or ('cuda' if torch.cuda.is_available()
                                 else 'cpu')
        self._X = self._ann = self._enc = self._rr = self._texts = None

    def _encoder(self):
        if self._enc is None:
            dtype = torch.bfloat16 if self.device != 'cpu' else torch.float32
            self._enc = d2l.load_encoder(
                self.dense, padding_side=d2l._EMBEDDERS[self.dense][
                    'padding_side'], dtype=dtype, device=self.device)
        return self._enc

    def chunk_vectors(self):
        """Unit vectors of the chunks (N, m), float16: the registered set
        for this embedder if there is one, else the local cache, else
        encoded now (and cached)."""
        if self._X is None:
            spec, c = d2l._EMBEDDERS[self.dense], self.corpus
            rev = d2l.HF_ENCODER_REVISIONS[self.dense]
            key = d2l._emb_cache_key(c.version, c.tag, 'dense', self.dense,
                                     rev, 1024, spec['pooling'], '')
            reg = d2l._R3_EMB_KEYS.get(self.dense)
            X = (np.load(d2l.download_keyed(reg)) if c.tag == 'sec512'
                 and reg in d2l.DATA_HUB else
                 d2l._emb_cache_load(key) if self.cache else None)
            if X is None:
                model, tok = self._encoder()
                X = d2l.embed_texts(model, tok, c.texts('dense'),
                                    pooling=spec['pooling'], max_len=1024,
                                    batch_size=16).half().numpy()
                if self.cache:
                    d2l._emb_cache_save(key, X)
            assert X.shape[0] == len(c), 'chunk vectors do not match corpus'
            self._X = torch.tensor(X, device=self.device)
        return self._X

    def _dense_search(self, queries, depth):
        spec = d2l._EMBEDDERS[self.dense]
        model, tok = self._encoder()
        Q = d2l.embed_texts(model, tok, [spec['query_format'].format(
            task=d2l.BOOK_TASK, query=q) for q in queries],
            pooling=spec['pooling'], max_len=512)
        X = self.chunk_vectors()
        if self.index == 'flat':
            S = (Q.to(X.device, X.dtype) @ X.T).float().cpu()
            s, i = S.topk(min(depth, len(X)), dim=1)
            return i.numpy(), s.numpy(), S.numpy()
        if self._ann is None:
            import faiss
            Xf = np.ascontiguousarray(X.float().cpu().numpy())
            m = Xf.shape[1]
            if self.index == 'hnsw':
                self._ann = faiss.IndexHNSWFlat(m, 32,
                                                faiss.METRIC_INNER_PRODUCT)
                self._ann.hnsw.efConstruction, self._ann.hnsw.efSearch = (
                    200, 128)
            else:
                nlist = max(1, len(Xf) // 64)
                self._ann = faiss.index_factory(
                    m, f'IVF{nlist},PQ64', faiss.METRIC_INNER_PRODUCT)
                if len(Xf) < 256 * 39:  # below what Faiss asks per codebook
                    print(f'IVF-PQ: codebooks of 256 centroids trained on '
                          f'{len(Xf):,} vectors')
                    self._ann.pq.cp.min_points_per_centroid = 1
                self._ann.train(Xf)
                self._ann.nprobe = 16
            self._ann.add(Xf)
        s, i = self._ann.search(np.ascontiguousarray(Q.numpy()), depth)
        keep = i >= 0  # Faiss pads with id -1 when it finds fewer
        return [r[k] for r, k in zip(i, keep)], [
            r[k] for r, k in zip(s, keep)], None

    def search_batch(self, queries, k=10, mode='hybrid', rerank_k=None):
        """search for each of several queries."""
        if mode not in ('bm25', 'dense', 'hybrid'):
            raise ValueError(f'mode {mode!r}')
        if self.dense is None:
            if mode == 'dense':
                raise ValueError('a BM25-only retriever has no dense mode')
            mode = 'bm25'
        if rerank_k and not self.reranker:
            raise ValueError('rerank_k needs a retriever with a reranker')
        depth = max(100, k, rerank_k or 0)
        p, ids = self.bm25_params, self.corpus.ids
        bm25 = [self.bm25.scores(d2l.bm25_tokenize(q, p['split_identifiers']))
                for q in queries]
        if mode != 'bm25':
            di, ds, dense_all = self._dense_search(queries, depth)
        out = []
        for j, q in enumerate(queries):
            stages = {'bm25': bm25[j]}
            bm_rank = np.argsort(-bm25[j], kind='stable')[:depth]
            if mode == 'bm25':
                ranked = [(int(i), float(bm25[j][i])) for i in bm_rank]
            else:
                dense_s = (dense_all[j] if dense_all is not None else
                           dict(zip(di[j].tolist(), ds[j].tolist())))
                stages['dense'] = dense_s
                if mode == 'dense':
                    ranked = list(zip(di[j].tolist(), ds[j].tolist()))
                else:
                    ranked = d2l.rrf_fuse([bm_rank.tolist(), di[j].tolist()],
                                          k=self.rrf_k)[:depth]
                    stages['rrf'] = dict(ranked)
            if rerank_k:
                if self._texts is None:
                    self._texts = self.corpus.texts('dense')
                top = [i for i, _ in ranked[:rerank_k]]
                pr = d2l.rerank_yes_no(*self._reranker(), q,
                                       [self._texts[i] for i in top],
                                       instruction=d2l.BOOK_TASK)
                stages['rerank'] = dict(zip(top, pr.tolist()))
                order = np.argsort(-pr, kind='stable')
                ranked = ([(top[o], float(pr[o])) for o in order]
                          + ranked[rerank_k:])  # the rest as fused
            hits = []
            for r, (i, s) in enumerate(ranked[:k], start=1):
                c = self.corpus.chunks[i]
                hits.append(d2l.Hit(c['id'], s, r, c['text'],
                                    c['heading_path'], {
                    name: float(v[i]) if not isinstance(v, dict)
                    else v.get(i) for name, v in stages.items()}))
            out.append(hits)
        return out

    def search(self, query, k=10, mode='hybrid', rerank_k=None):
        """The k best chunks for query as a list of Hit, best first; with
        rerank_k, the reranker reorders the first rerank_k of the fused
        ranking."""
        return self.search_batch([query], k, mode, rerank_k)[0]

    def _reranker(self):
        if self._rr is None:
            self._rr = d2l.load_hf(
                self.reranker,
                revision=d2l.HF_ENCODER_REVISIONS[self.reranker],
                device_map={'': self.device})
        return self._rr

    def release(self):
        """Free the GPU models (query encoder, reranker); a later search
        loads them again."""
        self._enc = self._rr = None
        d2l.lm_free()
```

我们用检索器（用其默认值）问本章导言的问题：书的旧 `load_array` 助手如何决定要不要洗牌？:numref:`sec_lm_text_embeddings` 的原始编码器漏掉了它的段落。除五个命中外，单元格打印单独 BM25、单独嵌入器与融合之下首个相关分块的排名。

```{.python .input #retrieval-retriever}
%%tab pytorch
retriever = BookRetriever()
item = next(q for q in DEV if q['qid'] == 'dev-0001')  # the introduction's
for h in retriever.search(item['question'], k=5):      # load_array question
    d2l.print_wrapped(f'{h.rank}. {h.chunk_id}\n   '
                      f'{" > ".join(h.heading_path)}\n   ' + ', '.join(
                          f'{k} {v:.3f}' for k, v in h.scores.items()
                          if v is not None), width=96)
gold = d2l.gold_chunk_ids(item, retriever.corpus)
first = {name: next((h.rank for h in retriever.search(
    item['question'], k=100, mode=mode) if h.chunk_id in gold), 'beyond 100')
         for name, mode in (('BM25', 'bm25'), ('embedder', 'dense'),
                            ('fusion', 'hybrid'))}
print(f'{len(gold)} relevant chunks; rank of the first: ' + ', '.join(
    f'{name} {r}' for name, r in first.items()))
retriever.release()
```

融合把相关分块排第一：书中实用函数一节的训练工具。三份排名都把它排第一，但差距悬殊，而这一差别正是开篇比较中标识符差距的缩影。BM25 以大比分把它排第一——分数 25，对任何其他分块至多 15——因为问题点名 `load_array` 与 `DataLoader`。嵌入器以余弦 0.001 的微弱优势把它排第一，仅次于“每轮一个 Loader”——一个关于数据加载器的一般性分块：这正是本节开篇所担心的险胜。单独一份列表至多给出 $1/61 \approx 0.016$ 的融合分。这个分块的 0.033 是两份列表两个第一名的 $2/61$。其余四个命中关于加载——数据或保存的权重——散布在书的其他地方：主题相合，对此问题无用。

前十个之内有一个相关分块还不等于答案。语言模型应当读哪些分块、以什么顺序、读其中多少 token，而当它的答案回来错时，是检索失败还是阅读失败？:numref:`sec_lm_rag` 把这些分块交给生成器，并分别测量系统每一阶段。

## 小结

一个检索器必须在任意大小的集合中快速找到回答问题的少数段落。由 BM25 排序的词索引——按词的稀有度加权——与向量索引在不同的问题上失败：在本书上，两者之中恰好一个成功的问题占 5%。涉及代码的问题上，BM25 把相关分块排得更高。倒数排名融合仅凭排名合并两份列表，而把问题与分块放在一起阅读的交叉编码器把合并列表的顶端重排为我们测得最好的排名，每问约四分之一秒。当集合超出精确扫描的规模，近似索引放弃精确性。倒排文件扫描少数单元，乘积量化每向量存几字节并从表读距离，分层图走向近邻——我们的测量中比单线程扫描快约 50 倍。编码每个向量相对其单元质心的偏移使误差更小，却仍找到更少近邻，因为不同单元中的接近向量不再共享误差。对精确搜索的召回率夸大了读者损失的程度。

## 习题

1. **字节与查表。** 一个含 $10^6$ 个段落的集合以 $m = 1{,}024$ 个坐标嵌入。
    1. 比较 float16 存储的每向量内存与乘积量化器的每向量内存：码本为 $M = 64$ 块、每码本 $K = 256$ 质心者，以及 $M = 128$、$K = 16$ 者。把码本摊到整个集合上计入。
    1. 计一次问题在非对称距离计算下的运算：构建表与扫描每个码。低于哪个 $N$ 时构建表比扫描更贵？
    1. 与同一集合的精确 float16 扫描的乘加比较。两者中哪个在 CPU 上受内存带宽限制？16,384 项的表中的查表为何快？
   :exlabel:`ex_lm_ret-pq-bytes`

1. **倒数排名融合手算。**
    1. 在两份长列表中，一个排 $(1, 4)$ 的分块与一个排 $(2, 2)$ 的分块竞争。$k = 0$ 时哪个胜出，$k = 60$ 时呢？大的 $k$ 奖励什么？
    1. BM25 把三个分块 $(a, b, c)$ 排为 $(a, b, c)$ 而嵌入器排为 $(c, a, b)$。计算 $k = 0$ 与 $k = 60$ 下 $a$、$b$、$c$ 的融合顺序，并用 `d2l.rrf_fuse` 核对。
    1. 证明当任一检索器的分数被其任意严格递增函数替换时，RRF 的顺序不变。构造三个分块，使一个离群的 BM25 分数改变 $\lambda = 0.5$ 时 z 分数加权和的顺序。
   :exlabel:`ex_lm_ret-rrf`

1. **单元数。** 在 $n_{\text{list}}$ 个等大单元中的 $N$ 个向量，一个问题比较 $n_{\text{list}} + n_{\text{probe}} N / n_{\text{list}}$ 个向量。
    1. 证明它在 $n_{\text{list}} = \sqrt{n_{\text{probe}} N}$ 处最小，并求最小代价。
    1. 在 $N = 10^6$、$n_{\text{probe}} = 16$ 时，把最小代价与平铺扫描比较。我们的压力索引的 1,024 个单元对 16 次探测接近最优吗？
    1. k-means 的单元并非等大。一个问题倾向探测哪些单元？这使期望代价升高还是降低？测量压力索引的单元大小与一个问题实际比较的向量数。
    1. 正文把 IVF-PQ 的低召回率归咎于对不同质心编码的近邻。检验这一解释：Faiss 可以在单元内直接编码向量（训练前在 `faiss.extract_index_ivf` 返回的索引上设 `by_residual = False`）。在 1,024 个单元、16 次探测与探测每个单元下，测量两种编码对精确搜索的召回率。先预测结果。哪种编码胜出、胜多少，是否符合该解释？
   :exlabel:`ex_lm_ret-ivf-cells`

1. **非对称距离的偏差。** 正文表明，对与数据独立的问题，非对称距离平均低估平方距离平均畸变。
    1. 现在让问题就是存储向量之一，$\mathbf{y} = \mathbf{x}$。精确距离与非对称距离各给出什么？误差偏向哪边？在检索存储段落的近似重复时为何要紧？
    1. 连问题也量化，比较这一对称距离的期望误差与非对称距离者。
    1. 在核对单元的高斯混合上检验两个答案。
   :exlabel:`ex_lm_ret-adc-bias`

1. [code] **图的旋钮。** ● 先从走的停止方式预测，固定 $\mathit{efSearch}$ 时每层更多边应否提高召回率，以及代价几何。然后在压力集合上，对每层 8、16、32 与 64 条边（Faiss 的 `M`）测 HNSW 对精确搜索的召回率与 p50 延迟，$\mathit{efSearch} \in \{16, 32, 64, 128, 256, 512\}$，并记录每种边数的构建时间与每向量字节数。哪个以最低延迟达到召回率 0.95？内存与构建时间代价几何？你的预测哪里错了？
   :exlabel:`ex_lm_ret-hnsw`

1. [code] **BM25 的开关。** 在训练问题上，切分标识符在网格每个单元中使召回率@10 变化小于 0.004。找出在 $k_1 = 1.2$、$b = 0.9$ 下关闭切分时首个命中改变的训练问题。其中有多少是标识符问题，向哪边移动？从它们的词元解释为何平均值掩盖了它们。
   :exlabel:`ex_lm_ret-bm25-switches`

1. [code] **分块大小与召回率。** 召回率@10 随分块大小增长。加载无重叠的 256 token 窗口 `d2l.book_corpus('fixed', size=256, overlap=0)`，在这些窗口与小节分块之下测量 BM25 在开发问题上的召回率@10，连同前十个分块的读者要读的 token 数。哪种分块“胜出”，按哪个度量？提出对两者都公平的比较。
   :exlabel:`ex_lm_ret-chunk-size`

1. [extended] **你自己的行。** ●● 做下面之一。
    1. 加入学习的稀疏检索器 SPLADE :cite:`Formal.Piwowarski.Clinchant.2021`（发布的 checkpoint `naver/splade-v3`）或晚期交互检索器 ColBERT :cite:`Khattab.Zaharia.2020`（`lightonai/GTE-ModernColBERT-v1`，构建于 ModernBERT 之上），作为开发问题比较表中的一行与权衡图上的一个点，带其每分块的索引大小。
    1. 为一个比压力集合大 $10^4$ 倍的集合设计索引，预算每问 100 ms、16 GB 内存。从本节测量估计其召回率，并说出你首先会做哪个测量。
   :exlabel:`ex_lm_ret-open`

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §19.4]{.kicker}

稀疏、稠密与近似检索<br>**书语料库 · BM25 · 平铺扫描 · 融合 · 重排 · 倒排文件 · 乘积量化 · HNSW**
:::
:::

::: {.slide title="BM25 与嵌入器各找到对方漏掉的问题"}
[问题]{.kicker}

220 个关于本书的开发问题。回答问题的段落在前十个之内吗？

| 检索器 | 召回率@10 |
|---|---|
| BM25：加权的词计数 | 0.96 |
| Qwen3-Embedding-0.6B：每个文本一个向量 | 0.99 |
| 两者之一 | 1.00 |

220 个问题中的 11 个（5%）上两者恰有一个成功：BM25 单独 2 个，嵌入器单独 9 个。

- BM25 单独：问题点名函数 `softmax_weights`；嵌入器把它之下的十个同主题段落排在它之前。
- 嵌入器单独：问题说“computed”，段落说“calculated”。

::: {.d2l-note .warn}
对 $10^8$ 个段落的平铺扫描每问读 200 GB float16 向量。
:::
:::

::: {.slide title="本套幻灯片结束时你能"}
[目标]{.kicker}

- 用 BM25 对倒排索引给问题打分；
- 估计平铺稠密扫描何时受内存限制；
- 按排名融合两份列表并用交叉编码器重排顶端；
- 推导乘积量化的非对称距离；
- 读召回率、延迟与内存的权衡并选定索引。

**运行示例**：书为 5,324 个分块；220 个开发问题由语言模型而非人撰写并核对；其中之一：“`load_array` 如何决定是否洗牌？”
:::

::: {.slide title="两种索引找到段落；近似索引让搜索变快"}
[定位]{.kicker}

::: {.cols .vc}
::: {.col}
| 环节 | 小节 |
|---|---|
| 向量 | 词嵌入 |
| | 预训练编码器 |
| | 对比训练中的文本嵌入 |
| 查找 | **稀疏、稠密与近似检索** |
| 使用 | 检索增强生成 |
| | RAG 中的失败与修复 |
:::

::: {.col .narrow}
- **检索什么**：词索引与向量索引，合并，再重排。
- **多快**：精确扫描，或近似索引。
- **跳过**：训练检索器、学习的稀疏检索、晚期交互。
:::
:::
:::

::: {.slide title="语料库是某一提交处的本书，不含提出问题的部分"}
[书语料库]{.kicker}

| 保留 | 排除 |
|---|---|
| 其余章节，232 个文档 | 语言模型部分：其 notebook 保存着问题 |
| PyTorch 标签 | 阁楼、退役的 NLP 章节、前言 |
| 引用变成标题，数学在正文 | 幻灯片、练习、引用、仅导入单元格 |

- 按**文档**划分，每章之内：168 训练、32 开发、32 测试。
- 视图：生成器用 `display`，嵌入器用 `dense`（长代码裁掉），BM25 用 `sparse`（去数学）。
:::

::: {.slide title="小节分块跟随正文；窗口截穿句子"}
[分块]{.kicker}

GAN 章节导言，789 词元：

| 分块方式 | 分块（词元） | 分块起点 |
|---|---|---|
| 小节，至多 512 词元 | 2（459、316）| 正文处，资源清单处 |
| 256 词元窗口，共享 64 | 4（256、256、256、213）| 四个中三个在句中 |

全书：5,324 个小节分块，中位数 364 词元；9,447 个窗口。

`sec512:chapter_transformers/kv-cache#001` 之类的 id 在语料库版本内固定。
:::

::: {.slide title="核对：第 1 与第 4 名有相关分块。nDCG@10 是什么？"}
[度量]{.kicker}

$r$：首个相关分块的排名；$\mathrm{rel}_i \in \{0, 1\}$。召回率@$k$ 问是否命中，MRR 与 nDCG 问多早。

| 度量 | 单问题 |
|---|---|
| 召回率@$k$ | $r \le k$ 时为 1 |
| MRR@10 | $r \le 10$ 时为 $1/r$ |
| nDCG@10 | $\sum_{i \le 10} \mathrm{rel}_i / \log_2(i+1)$ 相对其最优值 |

| 相关分块在排名 | 召回率@1 | 召回率@5 | MRR@10 | nDCG@10 |
|---|---|---|---|---|
| 3 | 0 | 1 | 0.333 | 0.500 |
| 1 与 4 | 1 | 1 | 1 | ? |

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** $\dfrac{1 + 1/\log_2 5}{1 + 1/\log_2 3} = \dfrac{1.431}{1.631} = 0.877$。
第二个分块在 4 而非 2。`pytrec_eval` 一致。
:::
:::
:::

::: {.slide title="倒排索引是稀疏的词×分块矩阵"}
[词索引]{.kicker}

- $\mathbf{W}$：每行一个词、每列一个分块；$W_{td} > 0$ 仅当词 $t$ 出现在分块 $d$ 中。
- 第 $t$ 行是包含 $t$ 的分块列表。
- 问题词计数 $\mathbf{n}$：全部分数 $= \mathbf{n}^\top\mathbf{W}$，只触及问题的行。
- 词：小写化的词与数字；`BookRetriever` 之类的标识符还切成 `book`、`retriever`。

::: {.d2l-note}
十个词的问题读十张列表，无论语料库多大。
:::
:::

::: {.slide title="BM25 让重复词饱和、扣减长分块"}
[BM25]{.kicker}

$$W_{td} = \mathrm{idf}(t)\,\frac{\mathrm{tf}_{td}}{\mathrm{tf}_{td} + k_1\big(1 - b + b\,|d|/\overline{|d|}\big)}, \quad \mathrm{idf}(t) = \log\Big(1 + \frac{N - \mathrm{df}_t + 0.5}{\mathrm{df}_t + 0.5}\Big)$$

$\mathrm{tf}_{td}$：$t$ 在分块 $d$ 中的计数；$|d|$：其长度；$\mathrm{df}_t$：含 $t$ 的分块；$N$：全部分块。

| 出现次数，$k_1 = 1.2$，$b = 0.75$ | 1 | 2 | 5 | $\infty$ |
|---|---|---|---|---|
| idf 占比，平均长度 | 0.45 | 0.63 | 0.81 | 1 |
| idf 占比，两倍平均长度 | 0.32 | 0.49 | 0.70 | 1 |

::: {.d2l-note}
稀有词权重最高：5,324 个分块中，一个只出现在一个分块的词 idf 为 8.2，出现在一半中的为 0.69。
:::
:::

::: {.slide title="在训练问题上调 BM25 对开发无增益"}
[核对与调参]{.kicker}

- 与 `bm25s` 库在 200/200 个训练问题上给同一个分块第一；分数一致到 $4 \times 10^{-7}$。
- 24 个设置的网格，5,614 个训练问题：召回率@10 从 0.915 到 0.934。
- 选定：$k_1 = 1.2$、$b = 0.9$、切分标识符。
- 开发召回率@10：两种设置下均为 0.96，每个问题相同。

::: {.d2l-note .rule}
在训练问题上调参，绝不在你汇报的问题上调。平坦的网格没有留给调参显效的余地。
:::
:::

::: {.slide title="平铺扫描是一次矩阵乘积，批 1 时受内存限制"}
[平铺扫描]{.kicker}

$\mathbf{S} = \mathbf{Q}\mathbf{X}^\top$，$N$ 分块，$B$ 问题，$m = 1{,}024$：$2NmB$ 次运算，float16 读 $2Nm$ 字节。单问：每字节一次运算。RTX 4090 拐点——算与内存耗时相等处：约每字节 160 次运算。

| 矩阵 | 批 | 实测 | 屋顶线 |
|---|---|---|---|
| 书，$N = 5{,}324$，11 MB | 1 | 0.05 ms | 0.011 ms |
| 合成，$N = 131{,}072$，256 MiB | 1 | 0.33 ms | 0.27 ms |
| 合成，$N = 131{,}072$，256 MiB | 220 | 0.7 ms | 0.36 ms |

批 220：每字节约 220 次运算，越过拐点，算术设定界限；每问 0.003 ms。

::: {.d2l-note}
对书而言，编码问题（220 一批中每问约 1 ms）比扫描更贵。
:::
:::

::: {.slide title="倒数排名融合需要的是排名，不是分数"}
[融合]{.kicker}

$$s(d) = \sum_r \frac{1}{k + \mathrm{rank}_r(d)}, \qquad k = 60$$

- 一份第一、另一份第三：$1/61 + 1/63 = 0.0323$。
- 只在一份第一：$1/61 = 0.0164$。
- 第 10 名比第 1 名低 13%：近乎投票。
- 分数融合须先对每份列表 z 分数化（减均值、除标准差）；稠密权重 $\lambda = 0.7$ 在训练问题上选定。

*来源：Cormack、Clarke 与 Büttcher (2009)，他们发现 $k = 60$ 接近最优但非关键。*
:::

::: {.slide title="交叉编码器读取配对，因此只能重排短列表"}
[重排]{.kicker}

| | 双编码器 | 交叉编码器 |
|---|---|---|
| 读取 | 问题与分块分开 | 配对一起 |
| 分块工作 | 一次，问题到来前 | 每问一次 |
| 每问代价 | 一次编码、一次扫描 | 每候选一次前向 |
| 每问毫秒，书 | 约 1（成批） | 20 约 230，100 约 1,200 |

Qwen3-Reranker-0.6B：对“该分块是否满足查询？”，$P(\text{yes}) = e^{z_\text{yes}} / (e^{z_\text{yes}} + e^{z_\text{no}})$

::: {.d2l-note}
20 个分块每问约四分之一秒：短列表可负担，集合不可。
:::
:::

::: {.slide title="核对：重排前 20。召回率@100 如何？"}
[核对]{.kicker}

重排器给前 20 个融合分块打分并按 $P(\text{yes})$ 排序。

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** 什么也不发生，召回率@20 同样不动。重排只置换它得到的分块；它只改变低于其深度的召回率@$k$。
:::
:::
:::

::: {.slide title="融合改善排名，重排 20 再改善，100 再加无"}
[比较检索器]{.kicker}

| 开发，220 问 | 召回率@1 | 召回率@10 | nDCG@10 | ms |
|---|---|---|---|---|
| BM25 | 0.76 | 0.96 | 0.82 | 约 0.2 |
| 嵌入器 | 0.70 | 0.99 | 0.81 | 约 1 |
| RRF | 0.80 | 0.99 | 0.86 | 约 1 |
| RRF + 重排@20 | 0.84 | 0.99 | 0.89 | 约 230 |
| RRF + 重排@100 | 0.84 | 0.99 | 0.89 | 约 1,200 |

同一问题上配对：融合排名优于嵌入器（nDCG@10 +0.05）与 BM25（+0.04），两区间均不含 0；重排 20 再加 0.03；重排 100 无所获。

::: {.d2l-note}
20 之外没有余地：除一个问题外，前 20 个融合分块已持有相关分块。
:::
:::

::: {.slide title="标识符问题上 BM25 把相关分块排得更高"}
[BM25 对嵌入器]{.kicker}

标识符问题：问题或其参考答案含代码，如带点的名字或一次调用。

| 嵌入器 − BM25 | 召回率@10 | nDCG@10 |
|---|---|---|
| 全部，220 | +0.03，区间不含 0 | 噪声之内 |
| 标识符，80 | 噪声之内（BM25 多个 2） | **BM25 领先 0.09**（p 0.007） |
| 其他，140 | +0.06，区间不含 0 | 噪声之内 |

标识符问题来自 28 个文档。符号翻转检验：随机翻转每个文档的均值差；p 为总和不小于观测值的频率。

::: {.d2l-note .warn}
“稠密胜过 BM25”是关于一个语料库、一个问题集与一个模型的断言。
:::
:::

::: {.slide title="倒排文件扫描 1,024 个单元中的 16 个：向量少 33 倍，快约 35 倍"}
[倒排文件]{.kicker}

k-means 把空间切成 $n_\text{list}$ 个单元；问题扫描其 $n_\text{probe}$ 个最近单元：

$$\text{比较向量数} = n_\text{list} + n_\text{probe}\,N / n_\text{list}$$

$N = 67{,}853$：$1{,}024 + 16 \times 66 \approx 2{,}100$ 而非 67,853。单 CPU 线程实测：约 0.4 ms 对 16 ms。

::: {.d2l-note .warn}
未被探测单元边界之外的近邻永远看不到：对精确搜索的召回率 0.85。
:::
:::

::: {.slide title="乘积量化每向量存 64 字节并从表读距离"}
[推导]{.kicker}

I. 把 $\mathbf{x} \in \mathbb{R}^m$ 切成 $M$ 块；用其 $K$ 个质心 $\mathbf{c}_{j,i}$ 中最近者的下标 $i_j$ 替换块 $j$。

II. 平方距离是坐标之和，因此对精确问题 $\mathbf{y}$

$$\|\mathbf{y} - \hat{\mathbf{x}}\|^2 = \sum_{j=1}^M T_j[i_j], \qquad T_j[i] = \|\mathbf{y}^{(j)} - \mathbf{c}_{j,i}\|^2$$

III. 表：每问一次 $Km$ 次乘加；此后每码 $M$ 次查表。

$m = 1{,}024$，$M = 64$，$K = 256$：64 字节，而非 float32 的 4,096；码本 1 MiB。IVF-PQ 在倒排文件单元内编码相对质心的偏移：误差更小，但跨边界的近邻不再共享码。
:::

::: {.slide title="核对：手算两次查表。问题离码多远？"}
[最小情形]{.kicker}

$m = 4$，$M = 2$，$K = 2$；码本 $\{(1,0), (0,1)\}$ 与 $\{(1,1), (-1,0)\}$；$\mathbf{x} = (0.9, 0.2, -0.8, 0.1)$，$\mathbf{y} = (1, 1, 0, 0)$。

| | 质心 0 | 质心 1 |
|---|---|---|
| $(1, 1)$ 的 $T_1$ | 1 | 1 |
| $(0, 0)$ 的 $T_2$ | 2 | 1 |

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** 码 $(0, 1)$，$\hat{\mathbf{x}} = (1, 0, -1, 0)$：$T_1[0] + T_2[1] = 2$，而真实平方距离为 1.30。距离误差 $|\sqrt{1.30} - \sqrt{2}| = 0.27 \le \|\mathbf{x} - \hat{\mathbf{x}}\| = 0.32$。
:::
:::
:::

::: {.slide title="单元内编码偏移降低误差却仍丢近邻"}
[IVF-PQ，探测每个单元]{.kicker}

@!retrieval-ivfpq-cells

- 更多单元：更短偏移，均方误差 0.41 → 0.30。
- 然而对精确搜索的召回率从 0.70 降到 0.63：1,024 个单元时十个最近近邻只有约一半与第一个同单元。

::: {.d2l-note}
码相同的接近向量共享误差；跨边界则误差独立。损失在编码，不在探测。
:::
:::

::: {.slide title="HNSW 走分层图；其内存主要是向量"}
[图]{.kicker}

- 每个向量连向近邻；搜索朝问题走，无更近邻居时停下，可能停在死胡同。
- 上层持有按比例缩小的随机子集，边更长；走在那里穿过，在底层精炼。
- 每层至多 32 条边（Faiss 的 `M`），底层 64；构建时保留 $\mathit{efConstruction} = 200$ 个候选。
- 搜索时保留 $\mathit{efSearch}$ 个候选，让走能从死胡同退回：以召回率换时间的旋钮。
- 内存：每向量 4,096 字节向量加 272 字节图。

*来源：Malkov 与 Yashunin (2020)；此处用 Faiss 构建。*
:::

::: {.slide title="HNSW 达到精确近邻的 0.97，比扫描快约 50 倍"}
[权衡，67,853 个向量]{.kicker}

@!retrieval-tradeoff

标记面积：每向量字节。左：对精确搜索的召回率。右：本书问题的开发召回率@10。
:::

::: {.slide title="任务召回率比对精确搜索的召回率下降少得多"}
[哪个召回率]{.kicker}

| 索引，单 CPU 线程 | 对精确搜索 | 开发召回率@10 |
|---|---|---|
| 平铺扫描 | 1.00 | 0.99 |
| IVF-Flat，16 探测 | 0.85 | 0.97 |
| IVF-PQ，64 字节，16 探测 | 0.59–0.60 | 0.90–0.94 |

IVF-PQ：三个 k-means 种子的区间。

对精确搜索计全部十个近邻；读者需要十个中有一个相关分块。

::: {.d2l-note}
对精确搜索的召回率测索引；任务召回率测用户注意到的。
:::
:::

::: {.slide title="BookRetriever 按排名融合 BM25 与嵌入器；重排器可选"}
[书检索器]{.kicker}

- BM25（$k_1 = 1.2$，$b = 0.9$）与存储的 Qwen3-Embedding-0.6B 向量的精确扫描，以 $k = 60$ 的 RRF 融合。
- `rerank_k` 加入 Qwen3-Reranker-0.6B；`index='hnsw'` 或 `'ivfpq'` 为更大集合构建 Faiss 索引。
- 每个 `Hit` 携带每个阶段的分数：

| "`load_array` 如何决定是否洗牌？" | 段落排名 |
|---|---|
| BM25：名字匹配，分数 25 对至多 15 | 1 |
| 嵌入器：领先“A Loader for Every Epoch” 0.001 | 1 |
| 融合，$1/61 + 1/61 = 0.033$ | 1 |
:::

::: {.slide title="核对：十亿向量与 128 GB 内存。哪个索引？"}
[核对]{.kicker}

每向量字节：float32 4,096；HNSW 约 4,370；IVF-PQ64 码 64。

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** float32 需 4 TB，图更多，故 IVF-PQ：64 GB 码加 id。用磁盘上的精确向量对最好候选重打分，因为 64 字节码在此只找到约 0.6 的精确近邻。
:::
:::
:::

::: {.slide title="回顾"}
[回顾]{.kicker}

- BM25 0.96、嵌入器 0.99 召回率@10；5% 只由一个找到；两者合计找到全部 220 个。
- BM25 把标识符问题排得更高：nDCG@10 高 0.09。`load_array` 问题：BM25 大比分第一，嵌入器以 0.001 第一。
- RRF：比嵌入器 nDCG@10 +0.05，比 BM25 +0.04；重排@20 再 +0.03，每问约四分之一秒。
- 67,853 向量：HNSW 达精确近邻的 0.97，比单线程扫描快约 50 倍；IVF-PQ 每向量 64 字节，对精确搜索召回率约 0.6，跨 k-means 种子的任务召回率 0.90 到 0.94。
- 更多单元编码偏移：误差更小（0.41 → 0.30），找到的近邻更少（0.70 → 0.63）。

**下一步**：语言模型应读哪些分块，其答案出错时哪个阶段失败。
:::
