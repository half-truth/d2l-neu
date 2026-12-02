# 对比训练带来的文本嵌入
:label:`sec_lm_text_embeddings`

在 :numref:`sec_lm_bert` 中，我们一次针对一个任务微调编码器：在它的
词元向量之上加一个小小的输出头，用数千个带标注的样本训练，判断一个
句子是否蕴含另一个句子。而搜索需要的是别的东西。假设本书的一位读者
想知道书中那个老朋友 `load_array` 帮助函数是如何决定是否打乱数据的。
在这本书成千上万段文字中的某处，有一段话正好说明了这一点，但没有任何
标注集能描述这个问题，或下一个问题。我们想要的是每个文本对应一个
向量：为每段文字、每个问题各算一次向量，使得回答某个问题的那段文字
在向量空间中离这个问题最近。

ModernBERT——:numref:`sec_lm_bert` 的那个编码器——为每个词元返回
一个 768 维的向量。它的预训练目标是补全被遮住的词元，这一目标并没有
要求产生表示整个文本的向量。想得到整篇文本的向量，最直接的办法是
对词元向量取平均。在继续阅读之前先猜一猜：如果我们对书中每段文字的
向量和一个关于它的问题的向量分别取平均，那么在最近的十段文字中，
有多大比例的情况下会包含一段能回答问题的文字？

答案会令人沮丧，而这个问题的补救办法有一段历史。
:citet:`Reimers.Gurevych.2019` 发现，平均后的 BERT 向量判断两个句子
相似度的能力还不如平均后的 GloVe 词向量（:numref:`sec_lm_word_embeddings`），
而在相关句对上训练编码器可以解决这个问题。后续研究者确定了一种对比
损失：给编码器看一个问题、它的答案和一批其他段落，要求它挑出答案。
我们先弄清平均向量为什么失败，再推导对比损失要求的是什么样的向量
排布，最后用 20,000 个与本书毫无关系的句对训练一个嵌入器，并与一个
在多得多的数据上训练的已发布嵌入器一较高下。

```{.python .input #text-embeddings-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #text-embeddings-extras}
%%tab pytorch
import collections
import json
import pandas as pd
import time
import zipfile
from safetensors.torch import load as load_safetensors
from safetensors.torch import save as save_safetensors
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.losses import (
    MultipleNegativesRankingLoss)
```

除了原始编码器之外，还会出现两个模型，各自固定在一个版本（revision）
上：Qwen3-Embedding-0.6B，一个已发布的嵌入器；以及
Qwen3-Reranker-0.6B，它把问题和段落放在一起阅读。训练本节的模型在
一块 RTX 4090 上大约需要 13 分钟；正常构建则改为下载检查点和它们的
训练记录。没有 GPU 时，notebook 只在问题所涉文档的段落中搜索，那是
一个更容易的问题；正文引用的是 GPU 运行的结果。本单元及其后两个单元
都是准备工作，可以略读：Matryoshka 前缀、审计桶（audit bucket）这类
名称会在用到它们的地方解释。

```{.python .input #text-embeddings-config}
%%tab pytorch
ENC = 'answerdotai/ModernBERT-base'  # the raw encoder of the last section
EMB_QWEN, RERANKER = 'Qwen/Qwen3-Embedding-0.6B', 'Qwen/Qwen3-Reranker-0.6B'
GPU = torch.cuda.is_available()
SMALL = not GPU  # the CPU path: the chunks of the dev documents only
DTYPE = torch.bfloat16 if GPU else torch.float32
ARTIFACTS = {  # name: (stored key, the file a regeneration writes)
    'emb-train': ('lm-enc-emb-results-v1', 'lm-enc-emb-results.json'),
    'emb-ckpt': ('lm-enc-modernbert-embed-v1', 'lm-enc-modernbert-embed.zip'),
    'emb-ckpt-mrl': ('lm-enc-modernbert-embed-mrl-v1',
                     'lm-enc-modernbert-embed-mrl.zip')}
RERUN = d2l.lm_rerun(ARTIFACTS)  # D2L_RERUN: one run writes all three
RERUN = set(ARTIFACTS) if RERUN else RERUN
assert GPU or not RERUN, 'regenerating the results needs a GPU'
N_PAIRS, N_HELD, B, TAU = 20_000, 300, 64, 0.05
LRS, SEEDS = (1e-5, 3e-5, 1e-4), (0, 1, 2)
N_CAND, LR_SEED = 5_000, 3  # held-out candidates; the lr check's own seed
MRL_DIMS = (768, 512, 256, 128, 64)  # the Matryoshka prefixes
HARD_RANKS, AUDIT_N = (11, 50), 500  # mined negatives; audited per bucket
BUCKETS = ((1, 5), (6, 10), (11, 30), (31, 50))
MAX_LEN = {'chunk': 1024, 'query': 128, 'nq_query': 48, 'nq_passage': 160}
PREFIX = {'query': 'query: ', 'passage': 'passage: '}  # E5's convention
QWEN = d2l._EMBEDDERS[EMB_QWEN]  # pooling, padding side, query format
INSTRUCT = QWEN['query_format']  # from the model card
CARD_TASK = ('Given a web search query, retrieve relevant passages that '
             'answer the query')  # the model card's default task
OUR_TASK = 'Given a question about the book, retrieve passages that answer it'
assert d2l.BOOK_TASK == CARD_TASK  # the task the chapter's retriever uses
CONFIG = dict(  # what the results are made with; reading them checks it
    model=ENC, revision=d2l.HF_ENCODER_REVISIONS[ENC], corpus=d2l.R3_VERSION,
    pairs=N_PAIRS, held=N_HELD, cands=N_CAND, batch=B, tau=TAU, lrs=LRS,
    lr_seed=LR_SEED, seeds=SEEDS,
    mrl_dims=MRL_DIMS, hard_ranks=HARD_RANKS, audit_n=AUDIT_N,
    buckets=BUCKETS, max_len=MAX_LEN, prefix=PREFIX, pooling='mean',
    reranker=RERANKER, reranker_revision=d2l.HF_ENCODER_REVISIONS[RERANKER])

def result_path(name):
    """The file this run regenerates for name, else the stored one."""
    key, file = ARTIFACTS[name]
    return d2l.lm_artifact(key, file if name in RERUN else None)

def read_result(name):
    """The results of name, checked against this notebook's settings."""
    with open(result_path(name)) as f:
        result = json.load(f)
    assert result['config'] == json.loads(json.dumps(CONFIG)), \
        f'{name} was made with other settings: D2L_RERUN={name}'
    return result

print(pd.DataFrame({'model': [ENC, EMB_QWEN, RERANKER], 'revision': [
    d2l.HF_ENCODER_REVISIONS[m][:12] for m in (ENC, EMB_QWEN, RERANKER)]},
                   index=['encoder', 'embedder', 'reranker']))
print(f'query instruction: {INSTRUCT!r}')
print(f'GPU: {GPU}; regenerating: {", ".join(sorted(RERUN)) or "none"}')
```

```{.python .input #text-embeddings-revisions}
%%tab pytorch
#@save
d2l.HF_ENCODER_REVISIONS['Qwen/Qwen3-Embedding-0.6B'] = (
    '97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3')
d2l.HF_ENCODER_REVISIONS['Qwen/Qwen3-Reranker-0.6B'] = (
    'e61197ed45024b0ed8a2d74b80b4d909f1255473')
```

```{.python .input #text-embeddings-data-hub}
%%tab pytorch
#@save
d2l.DATA_HUB['nq-pairs'] = (
    'https://huggingface.co/datasets/sentence-transformers/'
    'natural-questions/resolve/f9e894e1081e206e577b4eaa9ee6de2b06ae6f17/'
    'pair/train-00000-of-00001.parquet',
    '545c1495f10231652b59e67f7ab02e6d21252fd0')
d2l.DATA_HUB['lm-enc-emb-results-v1'] = (  # D2L_RERUN=emb-train, RTX 4090
    d2l.LM_DATA_URL + 'lm-enc-emb-results-v1.json',
    'd0bd19be14746bdb7216a190a20a8abaca4145d5')
d2l.DATA_HUB['lm-enc-modernbert-embed-v1'] = (  # contrastive, seed 0, bf16
    d2l.LM_DATA_URL + 'lm-enc-modernbert-embed-v1.zip',
    'f0de3203bde6008307a9782b45733085b02f89e2')
d2l.DATA_HUB['lm-enc-modernbert-embed-mrl-v1'] = (  # Matryoshka, bf16
    d2l.LM_DATA_URL + 'lm-enc-modernbert-embed-mrl-v1.zip',
    '17b1215b6d2e2ba5d8e7ef78621afe0894718095')
```

## 汇聚后的编码器状态作为文本向量
:label:`subsec_lm_emb_pooling`

在任何训练之前，我们需要一条规则把一个文本的词元向量变成一个向量，
以及一种衡量这样的向量检索能力的办法。

### 池化与归一化

把词元向量变成一个向量有三种常见方式。*CLS 池化*取第一个位置上的
向量——BERT 式分词器会在那里放一个特殊词元 `[CLS]`；BERT 用一个
句对任务训练那个位置。*平均池化*对所有真实词元的向量取平均。
*末词元池化*取最后一个词元的向量，这是解码器的自然选择：它的因果
注意力只允许最后一个位置看到整个文本。`pool_hidden` 通过注意力掩码
找出真实词元，因此无论批数据是在右边还是在左边填充都同样可用。

```{.python .input #text-embeddings-pool-def}
%%tab pytorch
#@save
def pool_hidden(hidden, attention_mask, mode):
    """One vector per sequence from hidden states (B, T, m): the first
    ('cls'), the mean ('mean') or the last ('last') of the positions the
    mask keeps; left and right padding both work."""
    mask = attention_mask.to(hidden.dtype)
    if mode == 'mean':
        return (hidden * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
    rows = torch.arange(hidden.shape[0], device=hidden.device)
    if mode == 'cls':
        return hidden[rows, attention_mask.argmax(1)]
    if mode == 'last':
        T = attention_mask.shape[1]
        return hidden[rows, T - 1 - attention_mask.flip(1).argmax(1)]
    raise ValueError(f'unknown pooling {mode!r}')
```

随后每个池化得到的向量都被缩放为单位长度，这样两个向量的点积就是
它们夹角的余弦。否则，某个碰巧向量很长的段落会对每个问题都排在
前面。`embed_texts` 以相近长度分批编码文本，并按输入顺序返回向量。
超过 `max_len` 个词元的文本会被截断，函数会打印有多少条被截断：
答案落在截断点之后的段落再也无法被找到，而且之后没有任何环节会
察觉这一点。

```{.python .input #text-embeddings-embed-def}
%%tab pytorch
#@save
def embed_texts(model, tokenizer, texts, pooling='mean', batch_size=64,
                max_len=512, normalize=True, prefix='', padding_side=None,
                device=None):
    """Vectors (N, m), float32 on the CPU, of prefix + text for each text:
    pooled last hidden states of an encoder, unit length if normalize.
    Batches hold texts of similar length; the output is in input order."""
    device = device or next(model.parameters()).device
    side = padding_side or tokenizer.padding_side
    pad = tokenizer.pad_token_id
    ids = tokenizer([prefix + t for t in texts], truncation=True,
                    max_length=max_len)['input_ids']
    full = tokenizer([prefix + t for t in texts])['input_ids']
    n_cut = sum(len(a) < len(b) for a, b in zip(ids, full))
    if n_cut:
        print(f'{n_cut} of {len(texts)} texts truncated to {max_len} tokens')
    order = sorted(range(len(ids)), key=lambda i: -len(ids[i]))
    out = torch.empty(len(ids), model.config.hidden_size)
    for j in range(0, len(order), batch_size):
        rows = [ids[i] for i in order[j:j + batch_size]]
        T = max(len(r) for r in rows)
        fill = lambda r, v: ([v] * (T - len(r)) + r if side == 'left'
                             else r + [v] * (T - len(r)))
        X = torch.tensor([fill(r, pad) for r in rows], device=device)
        mask = torch.tensor([fill([1] * len(r), 0) for r in rows],
                            device=device)
        with torch.inference_mode():
            h = model(input_ids=X, attention_mask=mask).last_hidden_state
            z = d2l.pool_hidden(h.float(), mask, pooling)
            if normalize:
                z = F.normalize(z, dim=-1)
        out[order[j:j + batch_size]] = z.cpu()
    return out
```

### 书本上的原始向量

我们的语料就是本书本身（不含 Language Models 部分），沿小节边界切成
每段至多 512 个 Qwen3 分词器词元的段落。:numref:`sec_lm_retrieval`
描述了这种切法，它还构造了基于词计数的排序器 BM25，作为我们的地板
（floor）。问题来自本书的习题集，像任何基准测试一样按文档切分为
训练、开发和测试集，其中还包含一些本书无法回答的问题。我们使用可回答
的开发集问题。这些问题由语言模型起草并核查过，没有经人手
（:numref:`sec_lm_rag` 说明了做法），且每一条都是从一段文本——它的
*黄金区间*（gold span）——起草的。若黄金区间至少有一半落在某个段落
内，或该段落至少有一半落在黄金区间内，这个段落就算作与该问题
*相关*；被判定为能回答问题的另一个区间也照此计算。关于同一文档的
问题并不独立，所以我们的区间按文档重采样，与
:numref:`sec_lm_eval_suites` 中一样。

我们的主要度量是 *Recall@k*。若在前 $k$ 个检索结果中至少有一个相关
段落，该问题得 1 分，否则得 0 分，因此对问题的平均值就是答案能到达
前 $k$ 名读者的那部分问题的比例。另外两个度量考察排序。*MRR@10*
按问题第一个相关段落的排名的倒数打分，若前十名中没有则为 0。
*nDCG@10* 让排名第 $r$ 的相关段落计 $1/\log_2(r + 1)$。它把前十名的
贡献之和除以最好排序下该和的值，所以当相关段落都排在最前时它为 1。
取一个只有唯一相关段落且排在第三的问题：它得 Recall@1 $= 0$、
Recall@10 $= 1$、MRR@10 $= 1/3$、nDCG@10 $= 1/\log_2 4 = 0.5$。
Recall@10 问的是答案是否到达，后两个问的是它到得多早。只要读结果的
人看完前几条就停下来，这一点就至关重要。

```{.python .input #text-embeddings-metrics-def}
%%tab pytorch
#@save
def retrieval_metrics(ranked_ids, gold_ids, ks=(1, 5, 10, 100)):
    """Per-query metrics of ranked lists against gold sets (binary
    relevance): recall@k is 1 if a relevant id is among the first k (the
    question is answerable from what was retrieved), mrr@10 the reciprocal
    rank of the first relevant id within 10, ndcg@10 the discounted gain
    over the ideal ordering. NaN for a query with an empty gold set."""
    out = {f'recall@{k}': [] for k in ks} | {'mrr@10': [], 'ndcg@10': []}
    for ranked, gold in zip(ranked_ids, gold_ids):
        gold = set(gold)
        if not gold:
            for v in out.values():
                v.append(np.nan)
            continue
        rel = np.array([i in gold for i in ranked], dtype=float)
        for k in ks:
            out[f'recall@{k}'].append(float(rel[:k].any()))
        hits = np.flatnonzero(rel[:10])
        out['mrr@10'].append(1 / (hits[0] + 1) if len(hits) else 0.0)
        disc = 1 / np.log2(np.arange(2, 12))
        idcg = disc[:min(len(gold), 10)].sum()
        out['ndcg@10'].append((rel[:10] * disc[:len(rel[:10])]).sum() / idcg)
    return {k: np.array(v) for k, v in out.items()}
```

下一个单元加载语料和问题，并用 BM25 给段落排序：BM25 统计问题中的
词在每个段落中出现的次数，给稀有词更高权重，不涉及任何训练。

```{.python .input #text-embeddings-book}
%%tab pytorch
FULL = d2l.book_corpus('sections')
CORPUS = d2l.BookCorpus(FULL.manifest, FULL.docs.values(), [
    c for c in FULL.chunks if FULL.split_of(c['doc_id']) == 'dev'],
                        FULL.tag) if SMALL else FULL
CHUNKS = CORPUS.texts('dense')
ITEMS = d2l.book_qa('dev', answerable=True)
QUESTIONS = [q['question'] for q in ITEMS]
GOLD = [d2l.gold_chunk_ids(q, CORPUS) for q in ITEMS]
CLUSTER = [q['gold_spans'][0]['doc_id'] for q in ITEMS]  # one per document
RANKED = {'BM25': [[h.chunk_id for h in hits] for hits in d2l.BookRetriever(
    CORPUS, dense=None).search_batch(QUESTIONS, k=10)]}
METRICS = {'BM25': d2l.retrieval_metrics(RANKED['BM25'], GOLD, ks=(1, 5, 10))}

def ci(x):
    """Mean of per-question scores with its document-clustered interval."""
    b = d2l.bootstrap_ci(x, cluster=CLUSTER)
    return f'{b.mean:.3f} [{b.ci[0]:.3f}, {b.ci[1]:.3f}]'

print(f'{len(CORPUS):,} chunks of {len({c["doc_id"] for c in CORPUS.chunks})}'
      f' documents; {len(ITEMS)} questions from {len(set(CLUSTER))} '
      f'documents, {np.mean([len(g) for g in GOLD]):.2f} relevant chunks each')
print(f'BM25: Recall@10 {ci(METRICS["BM25"]["recall@10"])}, '
      f'nDCG@10 {ci(METRICS["BM25"]["ndcg@10"])}')
if SMALL:
    print('CPU path: the chunks of the dev documents only, an easier problem; '
          'the numbers in the text come from the GPU run over all chunks')
```

本书有 5,324 个段落，220 个问题涉及其中 32 个文档。BM25 能在它的
前十名中为 96% 的问题找到相关段落。这个地板之所以高，原因更多出在
我们的问题上，而不在 BM25。每个问题都是语言模型一边读着回答它的
那段文字一边起草的，于是它借用了该段落的稀有词：`load_array`、
“统一内存”。而 BM25 恰恰奖励这样的词。从未见过该段落的用户往往会
换一种问法，能带给 BM25 的抓手就少了。这为本章余下部分设定了标尺：
在这批问题上，任何方法在词计数之上都没有多少提升空间，一项在这里
毫无收益的技术可能只是无处可去。

现在轮到原始编码器，分别用 CLS 和平均池化。每个问题与余弦相似度
最高的十个段落相匹配。对前三个问题，我们打印最佳段落与相关段落的
标题；第二个问题就是我们的 `load_array` 问题。

```{.python .input #text-embeddings-opening}
%%tab pytorch
encoder, enc_tok = d2l.load_encoder(ENC, dtype=DTYPE)

def top10(S, keep=None):
    """Ids of the ten best chunks per row of the scores S (queries, chunks),
    among the chunks keep marks if given."""
    S = S if keep is None else S.masked_fill(~keep, -torch.inf)
    return [[CORPUS.ids[i] for i in row]
            for row in S.topk(10).indices.tolist()]

RAW = {}  # pooling: unit vectors of the questions and of the chunks
for pooling in ('cls', 'mean'):
    RAW[pooling] = (
        d2l.embed_texts(encoder, enc_tok, QUESTIONS, pooling,
                        max_len=MAX_LEN['query']),
        d2l.embed_texts(encoder, enc_tok, CHUNKS, pooling, batch_size=16,
                        max_len=MAX_LEN['chunk']))
mu = RAW['mean'][1].mean(0)  # the mean chunk vector, removed from both sides
RAW['centered'] = tuple(F.normalize(Z - mu, dim=-1) for Z in RAW['mean'])
ROWS = dict(zip(('raw CLS', 'raw mean', 'raw centered mean'), RAW.values()))
for name, (Q, X) in ROWS.items():
    RANKED[name] = top10(Q @ X.T)
    METRICS[name] = d2l.retrieval_metrics(RANKED[name], GOLD, ks=(1, 5, 10))
print(f'Recall@10: raw mean {ci(METRICS["raw mean"]["recall@10"])}, '
      f'BM25 {ci(METRICS["BM25"]["recall@10"])}')
top1 = lambda name: len({r[0] for r in RANKED[name]})  # distinct passages
print(f'distinct passages at rank 1 for the {len(QUESTIONS)} questions: '
      f'raw mean {top1("raw mean")}, BM25 {top1("BM25")}')
for i in range(3):  # the first three questions, top 1 against gold
    d2l.print_wrapped(f'\n{QUESTIONS[i]}\n  top 1: '
          f'{CORPUS.header(CORPUS[RANKED["raw mean"][i][0]])}\n  gold:  '
          f'{CORPUS.header(CORPUS[min(GOLD[i])])}', width=96)
del encoder
d2l.lm_free()
```

于是开头那个猜测的答案是 6%：平均池化只为 6% 的问题把一个相关段落
送进了前十名，而 BM25 是 96%。作为参照，随机抽取十个段落，只有大约
$10 \times 1.35 / 5{,}324 \approx 0.25\%$ 的问题能碰上一个相关段落。
平均值比随机好约 25 倍，却依然没什么用处。我们的 `load_array` 问题
落在了全书的工具函数页上，比回答它的训练工具段落高了一个标题。
关于饱和注意力的问题落在了注意力章节的引言上，而不是关于分数方差
和 $1/\sqrt{d}$ 因子的小节上。关于统一内存机器的问题由工具章节回答，
却落在关于注意力的一节的开头。这三个最靠前的段落全都停在一页或一节
的开头，而且这三者并非例外。BM25 把 220 个问题送到了 210 个不同的
第一名段落；平均向量只送到 73 个，于是少数几个宽泛的段落收集了大量
毫无共同之处的问题的第一名。往好里说，这些向量大致知道一个文本住在
书里的哪个位置；往坏里说——如统一内存问题——连这一点也不知道。
它们对文本说了什么知之甚少。没有任何段落在编码时触及 1,024 个
ModernBERT 词元的上限（模型可容纳 8,192 个），所以截断不是原因。

### 各向异性

第一个线索是原始向量彼此之间有多相似。把不同文本的向量之间的平均
余弦称为一组向量的*各向异性*（anisotropy）：当它们的方向没有偏好时
接近 0，当它们全部指向同一方向时为 1。对单位向量
$\mathbf{z}_1, \ldots, \mathbf{z}_n$，把它们的和的平方长度展开：

$$
\Big\|\sum_{i=1}^n \mathbf{z}_i\Big\|^2 = \sum_{i=1}^n \|\mathbf{z}_i\|^2 + \sum_{i \neq j} \mathbf{z}_i^\top \mathbf{z}_j = n + n(n-1)\,\bar c,
$$

其中 $\bar c$ 是 $n(n-1)$ 个有序对上的平均余弦。解出 $\bar c$，并记
$\bar{\mathbf{z}}$ 为平均向量，

$$
\bar c = \frac{n \|\bar{\mathbf{z}}\|^2 - 1}{n - 1} \approx \|\bar{\mathbf{z}}\|^2.
$$
:eqlabel:`eq_lm_anisotropy`

因此平均余弦就是平均向量长度的平方，只差一个 $1/n$ 量级的项。指向
许多方向的向量会在均值中相互抵消；共享一个方向的向量，其均值几乎和
它们每个一样长。如果向量确实共享一个方向，那么有一个显而易见的补救
办法：在归一化之前，从问题和段落的向量中都减去平均段落向量。开头的
单元已经算好了这个*中心化*（centered）的变体，这样我们就能把它和
其他变体放在一起度量。下一个单元还定义了 `align_uniform`，用于我们在
:numref:`subsec_lm_emb_align_uniform` 中遇到的两个量。

```{.python .input #text-embeddings-geometry-def}
%%tab pytorch
#@save
def anisotropy(Z, n_pairs=200_000, seed=0):
    """Mean cosine similarity between distinct rows of Z, over n_pairs
    random pairs, or over all pairs if n_pairs is None or covers them."""
    Z = F.normalize(torch.as_tensor(Z, dtype=torch.float64), dim=-1)
    n = len(Z)
    if n_pairs is None or n_pairs >= n * (n - 1) // 2:
        G = Z @ Z.T
        return float((G.sum() - G.diagonal().sum()) / (n * (n - 1)))
    rng = np.random.default_rng(seed)
    i, j = rng.integers(n, size=n_pairs), rng.integers(n - 1, size=n_pairs)
    j = j + (j >= i)  # a partner other than i, uniformly
    return float((Z[i] * Z[j]).sum(-1).mean())

#@save
def align_uniform(Zx, Zy, t=2.0, Zu=None):
    """Wang and Isola's alignment, the mean squared distance between the
    unit vectors of positive pairs (rows of Zx and Zy), and uniformity,
    the log of the mean of exp(-t ||z - z'||^2) over the distinct pairs
    of the rows of Zu, or of all rows of Zx and Zy if Zu is None."""
    Zx, Zy = (F.normalize(torch.as_tensor(Z, dtype=torch.float64), dim=-1)
              for Z in (Zx, Zy))
    Zu = (torch.cat([Zx, Zy]) if Zu is None else F.normalize(
        torch.as_tensor(Zu, dtype=torch.float64), dim=-1))
    sq = torch.pdist(Zu) ** 2
    uniformity = torch.logsumexp(-t * sq, 0) - math.log(len(sq))
    return float(((Zx - Zy) ** 2).sum(-1).mean()), float(uniformity)
```

我们在 2,000 个随机段落上度量 CLS 池化、平均池化和中心化平均池化的
各向异性，并用 float64 验证 :eqref:`eq_lm_anisotropy`。

```{.python .input #text-embeddings-anisotropy}
%%tab pytorch
SAMPLE = np.random.default_rng(0).choice(len(CORPUS), min(2000, len(CORPUS)),
                                         replace=False)
print(pd.DataFrame([dict(pooling=name, anisotropy=d2l.anisotropy(X[SAMPLE]),
                         recall_10=METRICS[name]['recall@10'].mean(),
                         ndcg_10=METRICS[name]['ndcg@10'].mean())
                    for name, (Q, X) in ROWS.items()]).round(3).to_string(
                        index=False))
Z = F.normalize(ROWS['raw mean'][1][SAMPLE].double(), dim=-1)  # in float64
n = len(Z)
exact = d2l.anisotropy(Z, n_pairs=None)  # every pair
identity = ((Z.sum(0) ** 2).sum() - n) / (n * (n - 1))
print(f'mean cosine over all {n * (n - 1) // 2:,} pairs {exact:.6f}, from '
      f'the sum of the vectors {identity:.6f}\n  squared length of the mean '
      f'vector {(Z.mean(0) ** 2).sum():.6f}')
assert abs(exact - identity) < 1e-9
```

表格先给 CLS 池化下了结论：220 个问题没有一个找到相关段落，不比
随机好。掩码词元损失只给它藏起来的位置打分，而
:numref:`sec_lm_bert` 的损坏规则从不遮蔽 `[CLS]` 这样的特殊词元。
ModernBERT 也没有句对任务。它的预训练从未要求第一个位置上的最终
向量去描述整个文本。

平均池化失败的原因则不那么明显。原始段落向量共享一个方向：两个不相干
段落之间的平均余弦，CLS 池化下是 0.95，平均池化下是 0.94（公式以
六位精度复现了它）。于是平均向量的长度约为
$\sqrt{0.94} \approx 0.97$，每个段落向量都落在它周围的一个狭窄圆锥里。
:citet:`Ethayarajh.2019` 在 BERT 和 GPT-2 上层的词元向量中发现了类似
的圆锥，:citet:`Li.Zhou.He.ea.2020` 则把它的成因追溯到词频：在原始
空间里，一个文本的用词有多常见，比文本说了什么更能移动它的向量。
这样一个狭窄的圆锥看似足以解释失败。中心化让它接受检验。

中心化消除了圆锥：各向异性降到 0.001，而 Recall@10 停留在 0.05。
所以这个共享方向并不是伤害检索的东西，无论它看上去多么显眼。中心化
之后剩下的，仍然是一群被训练来预测被遮词元的词元状态的平均值，而
开头已经展示了这样的平均值知道什么：大致知道一个文本住在书里的哪个
位置。预训练从未要求一个问题靠近回答它的段落。这种关系必须教出来，
用彼此相属的文本对。共享方向还会回来——作为训练必须压缩的对象。

## 对比训练
:label:`subsec_lm_emb_contrastive`

假设我们有一些彼此相属的文本对：一个问题，和回答它的段落。那么一个
问题的向量应该离它自己的段落最近，离任何其他段落都远。取一批 $B$ 个
文本对，把问题编码为单位向量 $\mathbf{q}_1, \ldots, \mathbf{q}_B$，
把段落编码为单位向量 $\mathbf{d}_1, \ldots, \mathbf{d}_B$，其中
$\mathbf{d}_i$ 是问题 $i$ 的段落，然后用余弦
$c_{ij} = \mathbf{q}_i^\top \mathbf{d}_j$ 给每个问题对每个段落打分。
对这 $B$ 个段落做一次 softmax，要求它指向正确的那个：

$$
\ell = -\frac{1}{B} \sum_{i=1}^{B} \log \frac{\exp(c_{ii}/\tau)}{\sum_{j=1}^{B} \exp(c_{ij}/\tau)}.
$$
:eqlabel:`eq_lm_infonce`

这个损失里没有任何新东西：它是一个以批内段落为类别的交叉熵。其余
$B - 1$ 个段落是问题 $i$ 的*负例*，而且它们不花任何代价：它们的向量
反正是要为各自的问题计算的。*温度*（temperature）$\tau$ 用来除这些
余弦；在 $\tau = 0.05$ 时，0.1 的余弦差变成 2 的 logit 差。

这个损失就是 InfoNCE :cite:`Oord.Li.Vinyals.2018`。数学附录证明了它
给出问题与段落之间互信息 $I$ 的下界：$I \geq \log B - \ell$，这个界
永远不会超过 $\log B$（:numref:`sec_mdl-infonce`）。在 64 个候选下，
无论模型多好，损失至多能认证 $\log 64 \approx 4.16$ nat；更大的批
会抬高这个天花板。

```{.python .input #text-embeddings-infonce-def}
%%tab pytorch
#@save
def info_nce_loss(q, d, tau=0.05, hard_neg=None, symmetric=False):
    """InfoNCE with in-batch negatives for unit vectors q, d (B, m), row i
    of d the positive passage of query i: the cross-entropy of the scores
    q_i . d_j / tau over all d_j, and over all hard_neg_j too if given.
    symmetric averages in the passage-to-query direction (each d_i
    against all q_j). Returns the loss and the share of queries whose
    positive scores highest."""
    S = q @ (d if hard_neg is None else torch.cat([d, hard_neg])).T / tau
    labels = torch.arange(len(q), device=q.device)
    loss = F.cross_entropy(S, labels)
    if symmetric:
        loss = (loss + F.cross_entropy(S[:, :len(q)].T, labels)) / 2
    return loss, (S.argmax(1) == labels).float().mean()
```

这个损失在哪些负例上做功？记 $p_{ij}$ 为段落 $j$ 对问题 $i$ 的
softmax 权重，$\delta_{ij}$ 在 $i = j$ 时为 1，否则为 0。对其中一个
余弦求 :eqref:`eq_lm_infonce` 的偏导，得

$$
\frac{\partial \ell}{\partial c_{ij}} = \frac{p_{ij} - \delta_{ij}}{\tau B}, \qquad p_{ij} = \frac{\exp(c_{ij}/\tau)}{\sum_{k=1}^{B} \exp(c_{ik}/\tau)},
$$
:eqlabel:`eq_lm_infonce_grad`

这就是每个交叉熵的 softmax 减目标，再乘上 $1/(\tau B)$。一步更新以
权重 $1 - p_{ii}$ 抬高 $c_{ii}$，以权重 $p_{ij}$ 压低每个 $c_{ij}$；
每行的权重之和为一，所以压负例的推力加起来正好等于拉正例的拉力。
推力远非均匀：余弦相差 $\Delta$ 的两个负例得到的权重之比是
$e^{\Delta/\tau}$。该单元把梯度与自动微分对照，并打印出这个比值。

```{.python .input #text-embeddings-infonce-grad}
%%tab pytorch
gen = torch.Generator().manual_seed(0)
q, d = (F.normalize(torch.randn(32, 16, generator=gen, dtype=torch.float64),
                    dim=-1).requires_grad_() for _ in range(2))
loss, _ = d2l.info_nce_loss(q, d, TAU)
loss.backward()
P = torch.softmax(q @ d.T / TAU, dim=1).detach()
G = (P - torch.eye(len(q), dtype=P.dtype)) / (TAU * len(q))  # dL/dc_ij
err = max((q.grad - G @ d.detach()).abs().max().item(),
          (d.grad - G.T @ q.detach()).abs().max().item())
pull_push = (G.sum(1)).abs().max().item()  # 1 - p_ii = sum_{j != i} p_ij
print(f'largest gradient error {err:.1e}; largest |pull - push| per query '
      f'{pull_push:.1e}')
assert err < 1e-10 and pull_push < 1e-12
print(pd.DataFrame({'score gap': [0.1, 0.3], f'weight ratio at tau={TAU}':
                    np.exp(np.array([0.1, 0.3]) / TAU)}).round(1))
```

自动微分与公式的吻合达到 $10^{-16}$。在 $\tau = 0.05$ 时，一个比另一个
负例更靠近问题 0.1 的负例，得到后者 7.4 倍的推力；近 0.3 的则得到
403 倍。低温把几乎全部梯度集中到少数看起来最像答案的负例——*困难
负例*（hard negatives）上。当它们是真正的负例时这有帮助，当它们不是
时就有害。同样的权重也说明一批数据何时停止教学：一旦正确的段落几乎
独占整个 softmax，$1 - p_{ii}$ 和每个 $p_{ij}$ 都趋近于零，随机负例
几乎不再贡献任何东西。

### 对齐与均匀性
:label:`subsec_lm_emb_align_uniform`

这个损失想要什么样的向量排布？梯度一次只回答一个批的问题，太局部，
难以想象。:citet:`Wang.Isola.2020` 让批无限增大，从而对整个数据回答了
这个问题。这是本节最难的一步，我们之后度量训练好的嵌入器几何性质的
一切都回溯到它。从某个问题的损失中减去 $\log B$，并把 $B$ 移进
对数内：

$$
\ell_i - \log B = -\frac{c_{ii}}{\tau} + \log \frac{1}{B} \sum_{j=1}^{B} e^{c_{ij}/\tau}.
$$

随着 $B$ 增大、段落取自数据，那个平均趋于
$\mathbb{E}_{\mathbf{d}}\, e^{\mathbf{q}_i^\top \mathbf{d}/\tau}$；
正例只是 $B$ 项中的一项，其份额消失。对单位向量，
$\mathbf{q}^\top \mathbf{d} = 1 - \tfrac{1}{2}\|\mathbf{q} - \mathbf{d}\|^2$。
把它代入两项，常数 $-1/\tau$ 与 $+1/\tau$ 相消，再对问题取平均，得

$$
\lim_{B \to \infty} \big(\ell - \log B\big) = \frac{1}{2\tau}\, \mathbb{E}\big[\|\mathbf{q} - \mathbf{d}^+\|^2\big] + \mathbb{E}_{\mathbf{q}} \Big[\log \mathbb{E}_{\mathbf{d}}\, e^{-\|\mathbf{q} - \mathbf{d}\|^2/(2\tau)}\Big],
$$
:eqlabel:`eq_lm_align_uniform`

其中 $\mathbf{d}^+$ 是问题 $\mathbf{q}$ 的段落。第一项，即*对齐*
（alignment），是正例对内部的平均平方距离。第二项，即*均匀性*
（uniformity），是一个对所有段落平均的高斯核的对数，当段落与每个
问题都保持距离时它就小。在大批极限下，损失只剩这两项：一项把文本对
拉到一起，另一项把所有向量推开。

损失的均匀性项把问题与段落相比较。要仅凭段落比较不同的嵌入器，
Wang 与 Isola 在两个相互独立的段落 $\mathbf{z}$ 与 $\mathbf{z}'$ 上
度量同一个核，

$$
\mathcal{U}_t = \log \mathbb{E}\, e^{-t\|\mathbf{z} - \mathbf{z}'\|^2},
$$

它同样随着向量散开而变小。损失自身的核取 $t = 1/(2\tau) = 10$；我们
用他们的 $t = 2$，好让我们的数值能与他们的比较。`align_uniform` 在
互异的段落对上计算对齐与 $\mathcal{U}_2$。

让我们从能展现这两项之间张力的最小情形开始。把四个单位向量放在圆上，
点 1 与点 2 构成一个正例对，点 3 与点 4 构成另一个。每个点都充当一个
问题，它的段落就是它的搭档，所以这一批有四行，而每个问题还会在段落
中遇到它自己——作为它搭档的段落。一个正方形，四个点在 0°、90°、
180° 和 270°，把它们散得尽可能开，却让每个点离自己的搭档有四分之一
圈。把四个点全部坍缩到一个点上，对齐就是完美的。第三种配置把每一对
放在一个点上，两个点分居两侧。InfoNCE 偏好哪种？四个点就是全部数据，
所以这个批无近似地算出 :eqref:`eq_lm_align_uniform` 的右端。

```{.python .input #text-embeddings-uniformity}
%%tab pytorch
rows = []
for name, deg in {'square': (0, 90, 180, 270),
                  'two coincident pairs': (0, 0, 180, 180),
                  'all coincident': (0, 0, 0, 0)}.items():
    rad = np.radians(deg)
    Z = torch.tensor(np.stack([np.cos(rad), np.sin(rad)], 1))
    align, unif = d2l.align_uniform(Z[[0, 2]], Z[[1, 3]])
    row = dict(configuration=name, alignment=align, uniformity=unif)
    for tau in (0.05, 0.5):  # every point a query; its partner the positive
        loss, _ = d2l.info_nce_loss(Z, Z[[1, 0, 3, 2]], tau)
        row[f'tau {tau}'] = loss.item() - math.log(4)
    rows.append(row)
print('InfoNCE - log 4 in the last two columns, at two temperatures')
print(pd.DataFrame(rows).round(3).to_string(index=False))
```

正方形的均匀性最好，$\mathcal{U}_2 = -4.4$，对齐最差，为 2.0，而
InfoNCE 狠狠地惩罚了它。每个问题在余弦 1 处发现它自己混在负例之中，
而它的搭档在余弦 0 处。在 $\tau = 0.05$ 下这是 20 的 logit 差，损失比
$\log 4$ 高出 18.6 nat。坍缩给出完美的对齐和瞎猜的损失，即
$\log 4$。分居两侧的两对重合点在两个温度下都胜出。此时每个问题在它
自己的位置上发现两个段落——它的搭档和它自己——所以 softmax 至多
在两者之间平分：损失约为 $\log 2$，比 $\log 4$ 低 $\log 2$。温度设定
一种坏排布要付出多少 nat：在 $\tau = 0.5$ 时，正方形只花 0.87 nat，
而不是 18.6。

坍缩是各向异性的极端，损失拒绝它。更一般地，一个共享方向为均匀性
所能达到的下限设了顶，而证明只需一行。

**命题。** *对取自同一分布的单位向量，设各向异性为 $a$（两次独立
采样之间的平均余弦），则对每个 $t > 0$，均匀性 $\mathcal{U}_t$ 至少为
$-2t(1 - a)$。*

**证明。** 对数是凹函数，故由 Jensen 不等式
$\log \mathbb{E}\, e^{X} \geq \mathbb{E}\, X$。取
$X = -t\|\mathbf{z} - \mathbf{z}'\|^2 = -t(2 - 2\mathbf{z}^\top \mathbf{z}')$，
其期望为 $-2t(1 - a)$。$\blacksquare$

均匀性 $\mathcal{U}_t$ 永远不超过 0——那是它的最坏值——而当 $a$
接近 1 时，它也低不到哪里去。同样的论证适用于
:eqref:`eq_lm_align_uniform` 的那一项，只是把 $a$ 换成问题与段落之间
的平均余弦。降低这一项的训练必须降低那个平均余弦，又因为对齐项把每个
问题保持在它的段落附近，这就意味着缩短平均向量：对比训练之所以降低
各向异性，是因为它不这样做就无法完成自己的工作。逆命题不成立，正如
中心化所展示的；这正是对齐项的用武之地。

### 在问答对上训练
:label:`subsec_lm_emb_train`

本书的问题是我们测试用的，所以我们用别处的文本对训练，度量迁移。
`train_embedder` 在问答对的批上以平均池化的向量最小化
:eqref:`eq_lm_infonce`。问题加前缀 `query: `，段落加前缀
`passage: `，这是 E5 嵌入器 :cite:`Wang.Yang.Huang.ea.2022` 的约定，
它让同一个编码器区别对待两侧。AdamW 加预热与线性衰减、按范数 1
裁剪梯度，以及 bf16，补全了整个配方。这些没有一样是嵌入器特有的，
细节可以从代码里读出。

重复是例外，需要小心对待。如果一批里有两个文本对共享同一段落，那段落
既是一个问题的正例，又是另一个问题的负例，损失就会把第二个问题推开，
远离它自己的答案。这样的段落是一个*假负例*（false negative）。
`no_duplicate_batches` 在训练对之内防止这种情况：会把批内已有问题或
段落重复一遍的文本对，要等到之后的一批。

```{.python .input #text-embeddings-train-def}
%%tab pytorch
#@save
def no_duplicate_batches(queries, passages, batch_size, seed=0,
                         negatives=None):
    """Batches of indices into the pairs (queries[i], passages[i]), in a
    seeded random order, none holding a query text twice or a passage text
    twice (with negatives[i], an extra passage per pair, counted among the
    passages): a duplicate would be a negative of its own query. A pair
    that would repeat a text waits for a later batch."""
    pending = collections.deque(
        np.random.default_rng(seed).permutation(len(queries)).tolist())
    batches = []
    while pending:
        batch, seen, waiting = [], set(), []
        while pending and len(batch) < batch_size:
            i = pending.popleft()
            texts = {('q', queries[i]), ('p', passages[i])}
            if negatives is not None:
                texts.add(('p', negatives[i]))
            if texts & seen:
                waiting.append(i)
            else:
                batch.append(i)
                seen |= texts
        pending.extendleft(reversed(waiting))
        batches.append(batch)
    return batches

#@save
def train_embedder(model, tokenizer, pairs, *, pooling='mean', tau=0.05,
                   batch_size=64, lr=3e-5, steps=None, epochs=1,
                   hard_negs=None, mrl_dims=None, q_prefix='query: ',
                   d_prefix='passage: ', max_len_q=48, max_len_d=160,
                   seed=0):
    """Train an encoder in place on (query, passage) pairs: InfoNCE with
    in-batch negatives at temperature tau, plus hard_negs[i] as one more
    candidate per pair if given; with mrl_dims, the mean of the losses on
    the leading mrl_dims coordinates (Matryoshka). Batches from
    no_duplicate_batches; AdamW (weight decay 0.01 on matrices), linear
    warmup over the first 10% of the steps then linear decay, gradients
    clipped to norm 1, bf16 autocast on a GPU. Returns the loss per step,
    the steps, the training seconds and the peak GPU memory in GiB."""
    device = next(model.parameters()).device
    cuda = device.type == 'cuda'
    qs, ds = [q for q, _ in pairs], [d for _, d in pairs]
    plan = [b for e in range(epochs) for b in d2l.no_duplicate_batches(
        qs, ds, batch_size, seed + e, hard_negs)]
    steps = steps or len(plan)

    def embed(texts, prefix, max_len):  # pooled, not yet unit length
        ids = tokenizer([prefix + t for t in texts], truncation=True,
                        max_length=max_len)['input_ids']
        T = max(map(len, ids))
        X = torch.tensor([r + [tokenizer.pad_token_id] * (T - len(r))
                          for r in ids], device=device)
        M = torch.tensor([[1] * len(r) + [0] * (T - len(r)) for r in ids],
                         device=device)
        with torch.autocast(device.type, torch.bfloat16, enabled=cuda):
            h = model(input_ids=X, attention_mask=M).last_hidden_state
        return d2l.pool_hidden(h.float(), M, pooling)

    def loss_fn(b):
        q, d = embed([qs[i] for i in b], q_prefix, max_len_q), embed(
            [ds[i] for i in b], d_prefix, max_len_d)
        h = (None if hard_negs is None else
             embed([hard_negs[i] for i in b], d_prefix, max_len_d))
        cut = lambda Z, k: None if Z is None else F.normalize(Z[:, :k], dim=-1)
        dims = mrl_dims or (q.shape[1],)
        return sum(d2l.info_nce_loss(cut(q, k), cut(d, k), tau, cut(h, k))[0]
                   for k in dims) / len(dims)

    model.train()
    torch.manual_seed(seed)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([
        {'params': [p for p in params if p.ndim >= 2], 'weight_decay': 0.01},
        {'params': [p for p in params if p.ndim < 2], 'weight_decay': 0.0}],
        lr=lr)
    n_warm = max(1, round(0.1 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (
        (s + 1) / n_warm if s < n_warm else
        max(0.0, (steps - s) / max(1, steps - n_warm))))
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    t0, losses = time.perf_counter(), []
    for s in range(steps):
        loss = loss_fn(plan[s % len(plan)])
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        losses.append(loss.detach())
    if cuda:
        torch.cuda.synchronize(device)
    model.eval()
    return dict(loss=torch.stack(losses).tolist(), steps=steps,
                seconds=time.perf_counter() - t0,
                peak_gib=(torch.cuda.max_memory_allocated(device) / 2**30
                          if cuda else float('nan')))
```

这些文本对来自 Natural Questions :cite:`Kwiatkowski.Palomaki.Redfield.ea.2019`：人们
在搜索引擎里输入的问题，每个问题配上一段回答它的维基百科文字。我们
用一次固定种子的置换选出的 20,000 个文本对训练。为了选学习率，我们
留出（hold out）300 个靠后的文本对，其问题和段落在训练集中从未出现，
这样最能记住训练段落的学习率占不到便宜。对每个留出的问题，我们在
5,000 个未见过的段落中排序，按 MRR@10 打分——这里它是问题自己的
段落排名的倒数。

```{.python .input #text-embeddings-nq}
%%tab pytorch
nq = pd.read_parquet(d2l.download_keyed('nq-pairs'))
perm = np.random.default_rng(0).permutation(len(nq))
TRAIN_IDX = perm[:N_PAIRS]
PAIRS = list(nq.iloc[TRAIN_IDX][['query', 'answer']].itertuples(
    index=False, name=None))
qtext, ptext = nq['query'].to_numpy(), nq['answer'].to_numpy()
seen_q, seen_p = {q for q, _ in PAIRS}, {d for _, d in PAIRS}
unseen = [i for i in perm[N_PAIRS:]  # rows sharing no text with training
          if qtext[i] not in seen_q and ptext[i] not in seen_p]
HELD = [(qtext[i], ptext[i]) for i in unseen[:N_HELD]]
CANDS = list(dict.fromkeys([d for _, d in HELD] + [  # distinct passages
    ptext[i] for i in unseen[N_HELD:]]))[:N_CAND]
shared = collections.Counter(d for _, d in PAIRS)
print(f'{len(nq):,} pairs, {nq.answer.nunique():,} distinct passages\n'
      f'training on {len(PAIRS):,} pairs with {len(shared):,} distinct '
      f'passages ({sum(n for n in shared.values() if n > 1):,} pairs share '
      f'theirs)\n{len(HELD)} unseen pairs held out for the learning rate, '
      f'ranked among {len(CANDS):,} unseen passages')
```

20,000 个训练对中，有 3,236 个与其他对共享段落——正是采样器分开
保存的那些重复。下一个单元存放编码、排序、打分、挖掘和检查点的
辅助函数。

```{.python .input #text-embeddings-run-defs}
%%tab pytorch
DEV = torch.tensor([CORPUS.split_of(c['doc_id']) == 'dev'
                    for c in CORPUS.chunks])
FULL_INDEX = {c: i for i, c in enumerate(FULL.ids)}

def fresh():
    """The raw encoder in fp32, to train (with bf16 autocast)."""
    return d2l.load_encoder(ENC, dtype=torch.float32)[0]

def encode(model, texts, kind, prefix=''):
    return d2l.embed_texts(model, enc_tok, texts, 'mean', max_len=MAX_LEN[
        kind], prefix=prefix, batch_size=16 if kind == 'chunk' else 64)

def book_rankings(model):
    """The top 10 per dev question over the corpus and over the dev
    documents only, as indices into the full corpus."""
    S = encode(model, QUESTIONS, 'query', PREFIX['query']) @ encode(
        model, CHUNKS, 'chunk', PREFIX['passage']).T
    return {name: [[FULL_INDEX[c] for c in row] for row in top10(S, keep)]
            for name, keep in (('top10', None), ('top10_dev', DEV))}

def stored(run):
    """A stored run's top 10 over this build's corpus, as chunk ids."""
    return [[FULL.ids[i] for i in row]
            for row in run['top10_dev' if SMALL else 'top10']]

def nq_rr(model):
    """Reciprocal rank (0 beyond 10) of each held-out question's passage
    among the unseen candidate passages."""
    S = encode(model, [q for q, _ in HELD], 'nq_query', PREFIX['query']) @ \
        encode(model, CANDS, 'nq_passage', PREFIX['passage']).T
    gold = [[CANDS.index(d)] for _, d in HELD]
    return d2l.retrieval_metrics(S.topk(10).indices.tolist(), gold, ks=(
        10,))['mrr@10']

def mine(model, depth=50):
    """The distinct training passages and, per training question, the
    depth passages the model ranks highest, its own text left out."""
    texts = sorted({d for _, d in PAIRS})
    where = {t: i for i, t in enumerate(texts)}
    own = torch.tensor([where[d] for _, d in PAIRS])
    Q = encode(model, [q for q, _ in PAIRS], 'nq_query', PREFIX['query'])
    D = encode(model, texts, 'nq_passage', PREFIX['passage'])
    ranks = []
    for i in range(0, len(Q), 1024):
        S = Q[i:i + 1024] @ D.T
        S[torch.arange(len(S)), own[i:i + 1024]] = -torch.inf
        ranks.append(S.topk(depth).indices)
    return texts, torch.cat(ranks).numpy()

def write_json(obj):
    def write(path):
        with open(path, 'w') as f:
            json.dump(obj, f)
    return write

BASE = dict(model=ENC, revision=d2l.HF_ENCODER_REVISIONS[ENC],
            pooling='mean', prefix=PREFIX)  # how a checkpoint is used

def save_ckpt(model):
    """A writer for the encoder's weights as a zip of bf16 safetensors."""
    members = {'model.safetensors': save_safetensors({
        k: v.to(torch.bfloat16).contiguous().cpu()
        for k, v in model.state_dict().items()}),
               'base.json': json.dumps(BASE).encode()}
    return lambda path: d2l.lm_write_zip(path, members)

def load_ckpt(path):
    """The raw encoder with the trained weights of a checkpoint zip."""
    model, _ = d2l.load_encoder(ENC, dtype=DTYPE)
    with zipfile.ZipFile(path) as z:
        assert json.loads(z.read('base.json')) == BASE, f'{path}: other base'
        model.load_state_dict(load_safetensors(z.read('model.safetensors')))
    return model.eval()
```

训练运行先尝试三个学习率，全部使用种子 3——没有哪个被报告的模型
用它，因此被报告的模型不是某次选择的赢家——并在留出对上打分。然后
它用种子 0、1、2 训练选中的学习率，以展示仅训练噪声就能让 Recall@10
移动多少，并保存种子 0 的模型。

```{.python .input #text-embeddings-train}
%%tab pytorch
if 'emb-train' in RERUN:
    TIC = time.perf_counter()
    OUT = dict(config=CONFIG, qids=[q['qid'] for q in ITEMS], lr_check={},
               runs={})

    def train(lr, seed=0, **kw):
        """A fresh encoder trained on PAIRS, cast to DTYPE (bf16 on a GPU:
        evaluated as the saved weights are), and its training record."""
        model = fresh()
        r = d2l.train_embedder(
            model, enc_tok, PAIRS, tau=TAU, batch_size=B, lr=lr, seed=seed,
            q_prefix=PREFIX['query'], d_prefix=PREFIX['passage'],
            max_len_q=MAX_LEN['nq_query'], max_len_d=MAX_LEN['nq_passage'],
            **kw)
        return model.to(DTYPE), dict(
            lr=lr, seed=seed, seconds=r['seconds'], peak_gib=r['peak_gib'],
            steps=r['steps'], loss=[round(v, 4) for v in r['loss']])

    for lr in LRS:  # (a) the learning rate, on held-out NQ pairs
        model, _ = train(lr, LR_SEED)  # a seed no reported model uses
        OUT['lr_check'][str(lr)] = nq_rr(model).round(4).tolist()
        del model
        d2l.lm_free()
    OUT['lr'] = max(LRS, key=lambda lr: np.mean(OUT['lr_check'][str(lr)]))
    for seed in SEEDS:  # (b) the chosen rate, three seeds: training noise
        model, info = train(OUT['lr'], seed)
        OUT['runs'][f'contrastive seed {seed}'] = info | book_rankings(model)
        if seed == SEEDS[0]:  # kept for mining, and saved
            R2 = model
            d2l.lm_save_rerun(ARTIFACTS['emb-ckpt'][1], save_ckpt(R2))
        del model
        d2l.lm_free()
```

### 困难负例与假负例
:label:`subsec_lm_emb_hardneg`

从维基百科随机抽一段文字，很少恰好与某个给定问题的主题相关，而按
:eqref:`eq_lm_infonce_grad`，这样的简单负例几乎得不到任何梯度。
困难负例——当前模型为某个问题排出高名次、却并非其答案的段落——才是
梯度真正做功的对象。为什么不故意供给它们？用模型自己去搜索、把它们
找出来的做法称为*挖掘*（mining）。我们用种子 0 的模型来挖掘：对每个
训练问题，它对互异的训练段落排序，剔除自己的答案，然后从第 11 到
第 50 名中均匀抽取一个困难负例。

为什么不从最前面取？排名第一的段落往往是一个正确的答案，只是碰巧
不是被标注的那个，而在它上面训练会把问题推开、远离一个答案。我们来
度量这种事发生的频率。对 500 个训练问题，我们从四个排名桶中各取一个
挖出的段落，让 Qwen3-Reranker-0.6B 判断该段落是否回答了问题。这个
重排器（reranker）是 :numref:`sec_lm_bert` 意义上的交叉编码器：它把
问题和段落放在一起阅读，回答是或否。“是”的概率高于 0.5 就把该段落
标记为可能相关。这些标注来自一个模型，而不是人。

```{.python .input #text-embeddings-mine}
%%tab pytorch
if 'emb-train' in RERUN:
    texts, ranks = mine(R2)  # with the seed-0 model
    R2 = None
    d2l.lm_free()
    rng = np.random.default_rng(0)
    lo, hi = HARD_RANKS
    HARD = [texts[ranks[i, rng.integers(lo - 1, hi)]]
            for i in range(len(PAIRS))]
    reranker = d2l.load_hf(RERANKER, d2l.HF_ENCODER_REVISIONS[RERANKER],
                           dtype=DTYPE)
    OUT['audit'] = [  # P(yes) of one mined passage per bucket
        d2l.rerank_yes_no(*reranker, PAIRS[i][0], [
            texts[ranks[i, rng.integers(a - 1, b)]] for a, b in BUCKETS])
        .round(4).tolist()
        for i in rng.choice(len(PAIRS), AUDIT_N, replace=False)]
    del reranker
    d2l.lm_free()
```

接下来在选定的学习率、种子 0 下训练两个变体。一个把挖出的负例作为
每个问题的又一个候选加入，让每个问题看到 128 个段落。另一个，
*Matryoshka* 模型，训练出可以缩短的向量，其损失定义在
:numref:`subsec_lm_emb_compress` 中，并被保存下来。

```{.python .input #text-embeddings-train-variants}
%%tab pytorch
if 'emb-train' in RERUN:
    for name, kw in (('contrastive + hard negatives', dict(hard_negs=HARD)),
                     ('Matryoshka', dict(mrl_dims=MRL_DIMS))):  # (d), (e)
        model, info = train(OUT['lr'], **kw)
        OUT['runs'][name] = info | book_rankings(model)
        if name == 'Matryoshka':
            d2l.lm_save_rerun(ARTIFACTS['emb-ckpt-mrl'][1], save_ckpt(model))
        del model
        d2l.lm_free()
    OUT['minutes'] = (time.perf_counter() - TIC) / 60
    d2l.lm_save_rerun(ARTIFACTS['emb-train'][1], write_json(OUT))
    print(f'regenerated in {OUT["minutes"]:.1f} min; {d2l.lm_peak()}')
```

下一个单元读取训练运行记录下的内容：先是学习率检查和每次运行的
摘要，然后是审计结果，附上对留出问题和被审计问题的区间。

```{.python .input #text-embeddings-train-read}
%%tab pytorch
EMB = read_result('emb-train')
assert EMB['qids'] == [q['qid'] for q in ITEMS], 'other dev questions'
best = np.array(EMB['lr_check'][str(EMB['lr'])])
lr_rows = []
for lr, rr in EMB['lr_check'].items():  # intervals over the 300 questions
    rr = np.array(rr)
    b, r = d2l.bootstrap_ci(rr), d2l.paired_bootstrap(best, rr)
    lr_rows.append({'lr': lr, 'MRR@10': b.mean, 'low': b.ci[0],
                    'high': b.ci[1], 'chosen minus this': r.mean,
                    'delta low': r.ci[0], 'delta high': r.ci[1]})
print(pd.DataFrame(lr_rows).round(3).to_string(index=False))
print('chosen lr:', EMB['lr'])
print(pd.DataFrame({name: dict(
    seconds=r['seconds'], peak_gib=r['peak_gib'], steps=r['steps'],
    loss_first_10=np.mean(r['loss'][:10]), loss_last_10=np.mean(r['loss'][
        -10:])) for name, r in EMB['runs'].items()}).T.round(2))
relevant = np.array(EMB['audit']) > 0.5  # (questions, buckets)
rates = [d2l.bootstrap_ci(col.astype(float)) for col in relevant.T]
print(pd.DataFrame({'mined ranks': [f'{a}-{b}' for a, b in BUCKETS],
                    'probably relevant': [b.mean for b in rates],
                    'low': [b.ci[0] for b in rates],
                    'high': [b.ci[1] for b in rates]}).round(3).to_string(
                        index=False))
print('falls from bucket to bucket:', bool(np.all(np.diff(
    relevant.mean(0)) <= 0)))
```

学习率 $10^{-4}$——我们尝试的最大的一个——以留出对上 0.87 的
MRR@10 胜出。$3 \times 10^{-5}$ 与它的差距在噪声之内，$10^{-5}$ 则
不然，所以最优值在网格顶部的平台期。一轮共 313 步，在一块 RTX 4090
上约一分钟。损失从最初十步的约 3.2 nat 降到最后十步的 0.05。模型是
在死记硬背吗？背不下来解释不了这个结果：每个文本对只被见到一次，而
文本从未在训练中出现的留出对得分为 0.87。模型几乎每次都能在 64 个
候选中挑对段落，所以按上面的梯度权重，到这一轮结束时随机负例已经
没什么可教的了。

审计说明了为什么最靠前的排名被留着不动。在第 1 到第 5 名的挖出段落
中，重排器判定 30% 可能相关：按它的判断，那里近三分之一的“负例”
其实是答案。这个比例随每个桶递减，依次为 10%、2% 和低于 1%，所以
从第 11 到第 50 名挖掘，按重排器的标注，假负例只占一到两个百分点。

到这里为止，还没有任何模型见过关于本书的问题。训练出的编码器在那里
能否检索到什么、挖出的负例是否有帮助，是下一部分的主题：在那里，
两者将同一个已发布的嵌入器一起接受本书问题的检验。

## 训练出的与已发布的嵌入器在本书上的表现
:label:`subsec_lm_emb_llm`

我们的编码器见过 20,000 个关于维基百科的文本对，而且只见过一次。在
它面对本书的问题之前，先看看它将在那里遭遇的对手。

### 已发布的嵌入器

已发布的嵌入器用多得多的数据、分阶段训练。E5
:cite:`Wang.Yang.Huang.ea.2022` 先在从网络收集的弱文本对上训练——
比如标题与其文章——再在更小的、带人工标注并配合挖掘的困难负例的
数据集上训练。Qwen3-Embedding
:cite:`Zhang.Li.Long.ea.2025` 让一个更大的 Qwen3 模型撰写弱文本对，
然后在带困难负例的已标注且过滤过的合成文本对上训练，最后合并了多个
检查点。RocketQA :cite:`Qu.Ding.Liu.ea.2021` 引入了我们审计所模仿的
那一步：用一个交叉编码器过滤挖出的负例，让假负例被丢弃而不是被推开。

Qwen3-Embedding-0.6B 从 Qwen3 家族一个预训练好的解码器出发，并保留
它的因果注意力。由此产生三条约定，任何模型若与其中的约定不符，加载
运行时都会静默出错而不会报错。用错池化或填充方式，读到的是另一个
词元的状态。指令的措辞会改变查询向量编码的内容，而且改变的方向必须
靠测量才能知道。

- **末词元池化。** 在因果注意力下只有最后一个位置见过整个文本。
- **左侧填充。** 短文本在左边填充，这样每行的最后一个位置放的是真实
  词元。
- **查询侧带指令。** 一个问题以
  `Instruct: {task}\nQuery:{query}` 的形式进入。段落编码时不带它，所以
  一个段落索引可以服务许多任务。任务是自由文本。模型卡的默认值——
  `Given a web search query, retrieve relevant passages that
  answer the query`——正是本章使用的那个。我们最初为本书写的措辞，
  `Given a question about the book, retrieve passages
  that answer it`，将在下文与之对照测量。

末词元池化并不是走出因果注意力的唯一办法。另一些配方改为去掉因果
掩码，并以双向注意力微调解码器，让每个位置都看到整个文本
:cite:`BehnamGhader.Adlakha.Mosbach.ea.2024,Lee.Roy.Xu.ea.2025`；
:numref:`sec_lm_encoders_fr` 说明了每种配方各改变了什么。

### 在本书上的对比

现在所有模型回答同样的 220 个问题。20,000 个关于维基百科的文本对，
能把一个深度学习书籍的问题带多远？该单元还检查两个已保存的检查点
能否复现训练时记录的排序。

```{.python .input #text-embeddings-ladder}
%%tab pytorch
for name, key in (('contrastive seed 0', 'emb-ckpt'),
                  ('Matryoshka', 'emb-ckpt-mrl')):
    model = load_ckpt(result_path(key))
    ROWS[name] = (encode(model, QUESTIONS, 'query', PREFIX['query']),
                  encode(model, CHUNKS, 'chunk', PREFIX['passage']))
    del model
    d2l.lm_free()
emb, emb_tok = d2l.load_encoder(EMB_QWEN, dtype=DTYPE,
                                padding_side=QWEN['padding_side'])
X5 = d2l.BookRetriever(FULL, dense=EMB_QWEN).chunk_vectors().float().cpu()[
    [FULL_INDEX[c] for c in CORPUS.ids]]
for name, fmt, task in (
        ('Qwen3-Embedding', '{query}', None),
        ('Qwen3-Embedding + our task', INSTRUCT, OUR_TASK),
        ('Qwen3-Embedding + card task', INSTRUCT, CARD_TASK)):
    ROWS[name] = (d2l.embed_texts(emb, emb_tok, [fmt.format(
        task=task, query=q) for q in QUESTIONS], QWEN['pooling'],
                                  max_len=MAX_LEN['query']), X5)
RANKED |= {name: top10(Q @ X.T) for name, (Q, X) in ROWS.items()}
RANKED |= {name: stored(EMB['runs'][name]) for name in (
    'contrastive seed 1', 'contrastive seed 2',
    'contrastive + hard negatives')}
METRICS |= {name: d2l.retrieval_metrics(r, GOLD, ks=(1, 5, 10))
            for name, r in RANKED.items()}
aniso = {name: f'{d2l.anisotropy(ROWS[name][1][SAMPLE]):.3f}'
         for name in ROWS}  # three decimals: the page's width
print(pd.DataFrame({name: {k: f'{m[k].mean():.3f}' for k in m
                          if k != 'ndcg@10'} | {
    'ndcg@10 [CI]': ci(m['ndcg@10']), 'anisotropy': aniso.get(name, 'n/a')}
                    for name, m in METRICS.items()}).T.to_string())
print('distinct passages at rank 1: ' + ', '.join(f'{n} {top1(n)}' for n in (
    'BM25', 'raw mean', 'contrastive seed 0', 'Qwen3-Embedding')))
for name in ('contrastive seed 0', 'Matryoshka'):  # live against stored
    reg = stored(EMB['runs'][name])
    same = np.mean([a == b for a, b in zip(RANKED[name], reg)])
    agree = np.mean(METRICS[name]['recall@10'] == d2l.retrieval_metrics(
        reg, GOLD, ks=(10,))['recall@10'])
    print(f'live {name} model against its stored ranking:\n  same top 10 '
          f'for {same:.3f} of the questions, same Recall@10 for {agree:.3f}')
    assert SMALL or agree >= 0.98, f'{name}: checkpoint and results differ'
```

大部分路程走完了。对比训练把编码器变成了一个检索器：种子 0 的
Recall@10 从 0.06 升到 0.76，三个种子分布在 0.73 到 0.78 之间，
各向异性从 0.94 降到 0.52，正如命题所要求的那样。第一名的分布也
散开了：220 个问题现在落在 188 个不同的第一名段落上，训练前只有
73 个。模型仍然落后于 BM25，而且在结果排序上落后得比在找到什么上
更多：它的 nDCG@10 约为 0.52，BM25 为 0.82，区间相距甚远。已保存的
检查点对至少 99.5% 的问题复现了记录在案的 Recall@10，尽管 bf16 舍入
会让几乎并列的段落互换位置。

Qwen3-Embedding 在我们提出查询的三种方式下，都能为 98% 以上的问题
在前十名中找到相关段落。在第一名上它不比 BM25 好：Recall@1 方面，
BM25 是 0.76，而 Qwen3-Embedding 不带指令或带模型卡任务约为 0.70，
带我们的措辞为 0.67。

下一个单元在同样的问题上计算配对差值，区间按文档重采样，并标记每个
差值是否超出三个种子的波动范围。第二张表把 Qwen3-Embedding 与 BM25、
以及三种查询形式彼此之间，在一个发现度量和两个排序度量上做了比较。

```{.python .input #text-embeddings-ladder-compare}
%%tab pytorch
def delta(a, b, metric='recall@10'):
    """Paired difference b - a of a per-question metric, with its interval."""
    r = d2l.paired_bootstrap(METRICS[b][metric], METRICS[a][metric],
                             cluster=CLUSTER)
    return {'from': a, 'to': b, 'delta': r.mean, 'low': r.ci[0],
            'high': r.ci[1]}

seed_r10 = [METRICS[f'contrastive seed {s}']['recall@10'].mean()
            for s in SEEDS]
seed_range = max(seed_r10) - min(seed_r10)
best_raw = max(('raw CLS', 'raw mean', 'raw centered mean'),
               key=lambda n: METRICS[n]['recall@10'].mean())
D = pd.DataFrame([delta(a, b) for a, b in dict.fromkeys((  # no repeats
    ('raw mean', 'BM25'), ('raw mean', 'contrastive seed 0'),
    ('raw centered mean', 'contrastive seed 0'),
    (best_raw, 'contrastive seed 0'),
    ('contrastive seed 0', 'contrastive + hard negatives'),
    ('contrastive seed 0', 'Qwen3-Embedding + card task'),
    ('Qwen3-Embedding', 'Qwen3-Embedding + card task')))])
D['CI excludes 0'] = (D.low > 0) | (D.high < 0)
D['beyond seed range'] = D.delta.abs() > seed_range
print(D.round(3).rename(columns={'CI excludes 0': 'excl. 0',
                                  'beyond seed range': 'beyond seeds'})
      .to_string(index=False))
print(f'Recall@10 of the three seeds: {np.round(seed_r10, 3)}, range '
      f'{seed_range:.3f}; best raw pooling: {best_raw}')
fmt = lambda d: f'{d["delta"]:+.3f} [{d["low"]:+.3f}, {d["high"]:+.3f}]'
print('\npaired differences, to - from, on three measures:')
short = lambda n: (n.replace('Qwen3-Embedding', 'Qwen3')  # the page's width
                   .replace(' + card task', '+card').replace(' + our task',
                                                             '+ours'))
print(pd.DataFrame({f'{short(t)} - {short(f)}': {
    m: fmt(delta(f, t, m)) for m in ('recall@1', 'mrr@10', 'recall@10')}
    for f, t in (('BM25', 'Qwen3-Embedding'),
                 ('BM25', 'Qwen3-Embedding + card task'),
                 ('BM25', 'Qwen3-Embedding + our task'),
                 ('Qwen3-Embedding', 'Qwen3-Embedding + our task'),
                 ('Qwen3-Embedding', 'Qwen3-Embedding + card task'),
                 ('Qwen3-Embedding + our task',
                  'Qwen3-Embedding + card task'))}).T
      .to_string())
gain = D[(D['from'] == best_raw) & (D['to'] == 'contrastive seed 0')].iloc[0]
assert SMALL or gain.low > 0, 'no gain from contrastive training: a bug'
```

在 20,000 个从未提到本书的文本对上做对比训练，把 Recall@10 在原始
平均池化之上抬高了 70 个百分点，是种子波动范围 4.5 个点的十五倍
以上。这就是本节的结论。预训练编码器里没有任何东西说明一个问题应当
靠近哪个段落，而在别人的问题上做一分钟的对比训练就把它放到了那里。

已发布的嵌入器又多加了约 20 个点，这个差距捆着几个原因。
Qwen3-Embedding 的骨干更大，预训练文本多得多。它见过的训练对多得多，
其中许多是由语言模型写的。而且它可能读过这本书——本书已经在网上
存在多年。这次运行无法把这些原因分开，最后一个原因让我们无法度量
0.99 里有几分乐观。ModernBERT 的预训练文本
:cite:`Warner.Chaffin.Clavie.ea.2024` 或许也包含本书，但原始编码器
0.06 的成绩说明，单凭这种接触检索不到任何东西；0.76 度量的是通用
文本对的迁移。

挖出的困难负例在它仅有的一次运行中抬高了每一项度量：Recall@10 约
3 个点，区间触及零；其余度量 3 到 5 个点。这是梯度权重预测的方向，
但单次运行、面对 4.5 个点的种子波动，还不足以下结论。这项比较还有
第二个弱点。该变体给每个问题 128 个候选而非 64 个，所以即使一个明显
的增益，也可能来自更多负例而非更难的负例。要解决问题需要该变体的
多个种子，以及一个每问题加一个随机额外负例的对照；我们还没有运行
它们。

最后，我们最初为本书写的指令让 Qwen3-Embedding 变差了。每一项排序
度量都因此更低：MRR@10 约低 0.03，区间不含零；Recall@1 低 3 个点，
nDCG@10 低 2 个点。Recall@10 变动了 $-0.014$，区间触及零。这与模型卡
相抵触——模型卡报告指令带来 1% 到 5% 的提升，并建议针对手头任务
撰写指令。当测量与一项如此成熟的技术相矛盾时，第一个怀疑对象就是
我们自己的设置。

问题出在指令本身，还是出在我们的指令？格式是模型卡的，下面的库检查
可以证实，而第二张表的最后两行回答了这个问题。模型卡自己的任务——
同一格式下关于网页搜索查询的一句话——在全部三项度量上都与不带指令
打平，每个区间都包含零，并在 MRR@10 上领先我们的措辞 0.033，区间为
0.012 到 0.053。问题出在我们的措辞。一句对人类读者描述得很好的任务
说明，把相关段落压到了模型排名的下面，而且只有与不带指令的测量
对照才暴露了这一点。模型卡的任务在这里也没有带来增益；在这些问题
抄袭了其段落稀有词的场景下，指令可能本就没什么可添加的。

因此本章其余部分使用模型卡的任务，库以 `d2l.BOOK_TASK` 保存它。我们
采用它是因为它是模型卡的默认值，而不是因为它在这里胜出：在这批问题
上挑出的措辞，会把它们的噪声带进之后对这批问题的每一次测量。自己的
措辞是一个和其他任何参数一样的参数，必须在不是评估对象的问题上
选择；习题 :exref:`ex_lm_emb-instruction` 用训练问题做了这件事。

第二张表还了结了与 BM25 的比较。不带指令时，Qwen3-Embedding 找到
前十名内相关段落的问题比例比 BM25 多约 4 个点，区间为 1 到 6 个点，
而两者在第一名上或按 MRR@10 无法区分。带模型卡任务时情形相同：
前十名内多约 3 个点，区间为 0.5 到 6 个点，第一名上的差异也不足以让
区间分辨。用我们最初的措辞时，BM25 更常把相关段落放在第一位：
Recall@1 高 9 个点，MRR@10 高 0.065，两个区间都不含零。在重复其段落
稀有词的问题上，数这些词仍然是挑出第一名段落的强有力的办法。

### 训练后的几何

训练是否像 :eqref:`eq_lm_align_uniform` 预言的那样改变了几何？我们对
每个开发问题与其一个相关段落组成的所有文本对度量对齐，在 2,000 个
抽样段落上度量 $\mathcal{U}_2$。图把段落向量投影到它们延伸最远的
两个方向上——由不减去均值的 SVD 找到，这样共享方向仍以一个较长的
平均向量（星号）可见。

```{.python .input #text-embeddings-alignment}
%%tab pytorch
CIDX = {c: j for j, c in enumerate(CORPUS.ids)}
qi, cj = map(list, zip(*[(i, CIDX[c]) for i, g in enumerate(GOLD)
                         for c in sorted(g)]))
print(f'alignment over {len(qi)} (question, relevant chunk) pairs, '
      f'uniformity over {len(SAMPLE):,} chunks')
print(pd.DataFrame({name: dict(zip(('alignment', 'uniformity'), (
    d2l.align_uniform(Q[qi], X[cj], Zu=X[SAMPLE])))) for name, (Q, X) in (
        (n, ROWS[n]) for n in ('raw mean', 'contrastive seed 0',
                               'Qwen3-Embedding + card task'))}).T.round(3))
_, axes = d2l.plt.subplots(1, 2, figsize=(7, 3.6))
circle = np.linspace(0, 2 * np.pi, 200)
for ax, name in zip(axes, ('raw mean', 'contrastive seed 0')):
    Z = ROWS[name][1][SAMPLE].double()
    V = torch.linalg.svd(Z, full_matrices=False).Vh[:2]  # uncentered
    V = V * torch.sign(V @ Z.mean(0))[:, None]  # the mean on the + side
    P, m = (Z @ V.T).numpy(), (Z.mean(0) @ V.T).numpy()
    d2l.plot([P[:, 0], np.cos(circle), [m[0]]],
             [P[:, 1], np.sin(circle), [m[1]]], xlabel=name,
             legend=(['chunks', 'unit circle', 'mean vector']
                     if name == 'raw mean' else None),  # one legend
             fmts=('C0.', 'k-', 'C3*'), axes=ax)
    ax.set_aspect('equal')
```

训练把文本对拉开了：对齐——文本对内部的平均平方距离——从原始平均
池化的 0.19 增长到 0.60。这似乎与对齐项的拉力相矛盾，直到我们把它和
段落之间一般的距离相比。对单位向量，
$\|\mathbf{z} - \mathbf{z}'\|^2 = 2 - 2\,\mathbf{z}^\top \mathbf{z}'$，
所以两个随机段落之间的平均平方距离是 $2 - 2a$，$a$ 为各向异性。表格
把这两个距离并排放在一起（:numref:`tab_lm_emb_distances`）。

:问题与其相关段落之间（对齐）以及两个随机段落之间（$2 - 2a$）的平均平方距离，及二者的比值。
:label:`tab_lm_emb_distances`

| 模型 | 问题到它的段落 | 两个随机段落 | 比值 |
|---|---|---|---|
| 原始平均池化 | 0.19 | $2 - 2 \times 0.940 = 0.12$ | 0.6 |
| 对比训练，种子 0 | 0.60 | $2 - 2 \times 0.522 \approx 0.96$ | 1.6 |
| Qwen3-Embedding，模型卡任务 | 0.61 | $2 - 2 \times 0.283 \approx 1.43$ | 2.4 |

训练之前，一个问题离它自己的段落，比两个随机段落彼此之间更远。训练
把一切都拉开了，不相干的段落远甚于文本对：训练之后，两个随机段落
之间的距离是问题与其段落之间距离的 1.6 倍，对 Qwen3-Embedding 则是
2.4 倍。检索依赖于这个比值。$\mathcal{U}_2$ 的值——$-0.23$、$-1.82$
和 $-2.78$——恰好落在命题给出的界 $-4(1 - a)$ 之上：$-0.24$、$-1.91$
和 $-2.87$：在所有三个空间里，共享方向都限制了散布。在图中，原始
向量在一个长度 0.97 的平均向量周围形成一道细弧，训练后的向量则在
一个长约 $\sqrt{0.52} \approx 0.72$ 的平均向量周围形成宽得多的冠层。
训练缩短了平均向量，却没有把它消除。

## 更小的向量
:label:`subsec_lm_emb_compress`

到目前为止，Qwen3-Embedding 的每个段落向量都是 1,024 个数。按
float32算是每个段落 4 KB（我们存储的副本用 float16，减半），对本书
约 22 MB，没有机器会介意。一个 $10^8$ 规模的网页段落索引大约需要
400 GB，而且精确搜索要对每个问题把整个索引读一遍。字节更少时，
0.99 还能保住多少？我们可以保留更少的坐标，或者每个坐标更少的位。

### 截断与量化

*截断*（truncation）保留前 $k$ 个坐标并重新缩放为单位长度。在用普通
损失训练的模型里，前几个坐标并不比其他的更重要。*Matryoshka 表示
学习* :cite:`Kusupati.Bhatt.Rege.ea.2022` 通过对前缀取损失平均做到
这一点，

$$
\ell_{\textrm{MRL}} = \frac{1}{|\mathcal{K}|} \sum_{k \in \mathcal{K}} \ell^{(k)},
$$

其中 $\ell^{(k)}$ 是前 $k$ 个坐标上、重新归一化后的损失
:eqref:`eq_lm_infonce`，$\mathcal{K}$ 是一组宽度。这样每个前缀都必须
自身是一个嵌入，正如俄罗斯套娃的每一层都是一个完整的娃娃。我们的
Matryoshka 模型用 $\mathcal{K} = \{768, 512, 256, 128, 64\}$ 训练。
Qwen3-Embedding 支持这样的前缀：它的模型卡允许 32 到 1,024 个坐标之间的任意宽度。

*量化*以更低的精度保留全部坐标。最简单的形式 int8 把每个坐标存进
一个字节，每个坐标一个缩放因子，取自语料中该坐标的最大值，是
float32 字节数的四分之一。

二值向量更进一步，只保留每个坐标的符号，一个比特。两个二值向量用
*汉明距离*比较，即不同比特的个数：每个机器字一次 XOR 加一次
population count。凭什么符号能保持相似度？对一个随机方向
$\mathbf{r}$，$\mathbf{r}^\top \mathbf{a}$ 与
$\mathbf{r}^\top \mathbf{b}$ 符号不同的概率是 $\theta/\pi$，$\theta$
是 $\mathbf{a}$ 与 $\mathbf{b}$ 之间的夹角
:cite:`Charikar.2002`。嵌入器的坐标不是随机方向，所以公式并不精确，
但符号一致率仍随夹角增大而下降。

汉明距离丢弃了幅度：查询接近 0 的坐标与其最大的坐标计同样的权重。
*重打分*（rescoring）在查询侧修复这一点。它取汉明距离的前 100 个
段落，再用 float 查询与段落符号的点积重排，段落因此保持每坐标
一个比特。

```{.python .input #text-embeddings-compress-def}
%%tab pytorch
#@save
def truncate_embeddings(Z, dim):
    """The first dim coordinates of each row of Z, rescaled to unit length."""
    return F.normalize(Z[:, :dim], dim=-1)

#@save
def binarize(Z):
    """The signs of Z (N, m) as bits, eight per byte: uint8 (N, m / 8)."""
    return np.packbits(np.asarray(Z) > 0, axis=1)

#@save
def hamming_scores(Qbits, Dbits):
    """The number of equal bits of each packed query and each packed
    document (m minus their Hamming distance): int32 (nq, nd)."""
    pop = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(
        1, dtype=np.uint8)  # set bits per byte value
    out = np.empty((len(Qbits), len(Dbits)), np.int32)
    for i in range(0, len(Qbits), 16):
        out[i:i + 16] = 8 * Qbits.shape[1] - pop[
            Qbits[i:i + 16, None] ^ Dbits[None]].sum(-1, dtype=np.int32)
    return out
```

该单元对普通对比模型、Matryoshka 模型和 Qwen3-Embedding 度量
Recall@10 随每向量字节数的变化。二值分数常常并列；并列者按固定种子的
随机顺序排列，而不是按语料顺序——后者会偏袒书中靠前的段落。

```{.python .input #text-embeddings-compress}
%%tab pytorch
def recall10(S):
    return d2l.retrieval_metrics(top10(S), GOLD, ks=(10,))['recall@10']

MODELS = {'contrastive': 'contrastive seed 0', 'Matryoshka': 'Matryoshka',
          'Qwen3-Embedding': 'Qwen3-Embedding + card task'}
R10, rows = {}, []
gen = torch.Generator().manual_seed(0)  # breaks ties of equal bit counts
for label, name in MODELS.items():
    Q, X = ROWS[name]
    m = X.shape[1]
    for dim in (m, 512, 256, 128, 64, 32, 16):
        R10[label, dim] = recall10(d2l.truncate_embeddings(Q, dim) @
                                   d2l.truncate_embeddings(X, dim).T)
        rows.append((label, f'float32, {dim}', 4 * dim, R10[label, dim]))
    scale = X.abs().max(0).values / 127  # int8: one scale per coordinate
    rows.append((label, f'int8, {m}', m, recall10(
        Q @ (torch.round(X / scale).to(torch.int8).float() * scale).T)))
    Xb = d2l.binarize(X)
    H = torch.from_numpy(d2l.hamming_scores(d2l.binarize(Q), Xb)).float()
    H += 0.5 * torch.rand(H.shape, generator=gen)  # ties in random order
    rows.append((label, f'binary, {m}', m // 8, recall10(H)))
    top = H.topk(100).indices  # rescored: float query, document signs
    signs = torch.from_numpy(np.unpackbits(Xb, axis=1)).float() * 2 - 1
    S = torch.full_like(H, -torch.inf).scatter_(1, top, torch.einsum(
        'qm,qkm->qk', Q, signs[top]))
    R10[label, 'binary + rescoring'] = recall10(S)
    rows.append((label, f'binary + rescoring, {m}', m // 8,
                 R10[label, 'binary + rescoring']))
MEM = pd.DataFrame(rows, columns=['model', 'format', 'bytes', 'recall@10'])
MEM['recall@10'] = MEM['recall@10'].map(np.mean)
MEM['GB per 10^8 vectors'] = MEM['bytes'] * 1e8 / 1e9
print(MEM.round(3).to_string(index=False))
lines = [MEM[(MEM.model == l) & MEM.format.str.startswith('float')]
         for l in MODELS]
points = [MEM[(MEM.model == l) & MEM.format.str.startswith('binary +')]
          for l in MODELS]
labels = list(MODELS) + [f'{l}, binary, rescored' for l in MODELS]
d2l.plot([t.bytes.tolist() for t in lines + points],
         [t['recall@10'].tolist() for t in lines + points],
         'bytes per vector', 'Recall@10', xscale='log', figsize=(5, 3.5),
         legend=labels, fmts=('C0-o', 'C1-s', 'C2-^', 'C0*', 'C1*', 'C2*'))
d2l.plt.gca().legend(labels, loc='upper left', bbox_to_anchor=(1, 1));
```

对 Qwen3-Embedding，int8 没有可察觉的损失：字节减到四分之一，
Recall@10 仍停在 0.99。二值向量保住 0.96，加重打分后 0.98，而字节只
剩 1/32。截断的代价更大：1,024 个坐标中取 128 时为 0.92，取 64 时
0.88，再往下召回就崩了——取 32 个坐标（模型卡允许的最小宽度）时
0.68，取 16 时 0.36。比较两种同样大小的格式。全部 1,024 个坐标的
符号占 128 字节，float32 下的 32 个坐标同样占 128 字节；前者保住
0.96，后者只有 0.68。字节数相同时，许多粗糙的坐标远胜于少数精确的
坐标。这是本小节要记住的事实；这些格式本身不过是要用时装起来查的
细节。

我们的两个模型在截断下损失更多。从全宽到 128 个坐标，普通模型从
0.76 跌到 0.69，Matryoshka 模型从 0.74 跌到 0.66；到 32 个坐标时
两者都在 0.4 附近，16 时接近 0.15。两者之间的差异哪些是真的？它们
都是单个种子，所以读一个差异时既要对照其区间，也要对照全宽模型的
种子波动范围。

```{.python .input #text-embeddings-compress-compare}
%%tab pytorch
pairs = [(f'Matryoshka - contrastive, {k}', R10['Matryoshka', k],
           R10['contrastive', k]) for k in (128, 64, 32, 16)]
pairs += [(f'{l}: binary + rescoring - float', R10[l, 'binary + rescoring'],
           R10[l, ROWS[n][1].shape[1]]) for l, n in MODELS.items()]
C = pd.DataFrame([dict(comparison=c, delta=r.mean, low=r.ci[0], high=r.ci[1])
                  for c, r in ((c, d2l.paired_bootstrap(a, b, cluster=CLUSTER))
                               for c, a, b in pairs)])
C['CI excludes 0'] = (C.low > 0) | (C.high < 0)
C['beyond seed range'] = [  # a tie is not; one model's two formats: no
    '' if 'binary' in c else d > seed_range + 1e-9  # training noise
    for c, d in zip(C.comparison, C.delta.abs())]
print(C.round(3).to_string(index=False))
print(f'seed range of Recall@10 at full width (a proxy for the training '
      f'noise\n  at smaller widths): {seed_range:.3f}')
```

加重打分的二值向量使 Qwen3-Embedding 和 Matryoshka 模型损失 1 到
2 个点，区间触及零；普通模型约 4 个点，区间不含零。这是同一组训练
好的权重的两种格式、在同样问题上的比较，所以训练噪声不起作用，单独
的配对区间就能决定。种子波动范围只有在比较两个分别训练的模型时才
重要，如下一例。即使每段落 128 字节，Qwen3-Embedding 仍远超全精度的
我们的模型。

然而 Matryoshka 模型在任何宽度上都不领先。差异从 128 个坐标时的
$-0.03$ 到 16 时的 $+0.02$，每个区间都包含零，每个差异也都落在种子
波动范围之内。这应当引起我们的警觉。:citet:`Kusupati.Bhatt.Rege.ea.2022`
发现优势随前缀缩短而增大，而当一个公认的方法没有表现出它的效果时，
代码是第一个怀疑对象。检验的办法是问两个模型它们训练时见过的那类
问题：Natural Questions 的 300 个留出文本对，每个问题在没有被任何
训练批包含的 5,000 个段落中搜索，用同样的宽度。

```{.python .input #text-embeddings-compress-nq}
%%tab pytorch
# In domain: Recall@10 of the 300 held-out NQ questions among the 5,000
# unseen NQ passages, both checkpoints truncated to the same widths
NQ_GOLD = [[CANDS.index(d)] for _, d in HELD]
NQ_R10 = {}
for label, key in (('contrastive', 'emb-ckpt'),
                   ('Matryoshka', 'emb-ckpt-mrl')):
    model = load_ckpt(result_path(key))
    Q = encode(model, [q for q, _ in HELD], 'nq_query', PREFIX['query'])
    X = encode(model, CANDS, 'nq_passage', PREFIX['passage'])
    del model
    d2l.lm_free()
    for k in (Q.shape[1], 128, 64, 32, 16):
        S = d2l.truncate_embeddings(Q, k) @ d2l.truncate_embeddings(X, k).T
        NQ_R10[label, k] = d2l.retrieval_metrics(
            S.topk(10).indices.tolist(), NQ_GOLD, ks=(10,))['recall@10']
rows = []
for k in (Q.shape[1], 128, 64, 32, 16):  # questions resampled: one each
    r = d2l.paired_bootstrap(NQ_R10['Matryoshka', k],
                             NQ_R10['contrastive', k])
    rows.append({'width': k, 'contrastive': NQ_R10['contrastive', k].mean(),
                 'Matryoshka': NQ_R10['Matryoshka', k].mean(),
                 'delta': r.mean, 'low': r.ci[0], 'high': r.ci[1]})
NQ_C = pd.DataFrame(rows)
NQ_C['CI excludes 0'] = (NQ_C.low > 0) | (NQ_C.high < 0)
print(f'NQ, {len(HELD)} held-out questions among {len(CANDS):,} passages: '
      'Recall@10')
print(NQ_C.round(3).to_string(index=False))
```

在那里，损失做到了它论文报告的效果。到 64 个坐标为止两个模型持平。
在 32 个坐标，Matryoshka 模型保住 0.83 对 0.76 的 Recall@10；在 16，
保住 0.62 对 0.51：约 8 和 11 个点的增益，区间不含零，而且是在它训练
所用最短前缀之下。代码没有问题。在本书上，同样的比较给出 $-0.01$ 和
$+0.02$，区间排除了这个量级的增益。损失在它训练所用的分布上有效，
而在这本书上，它的优势没有迁移过来。

为什么？两个设定有好几点不同，最容易检验的是长度。训练把每个
Natural Questions 段落截到 160 个词元，而本书的段落截在 512 个
Qwen3 词元，是整段编码的。也许短前缀从没学会概括一篇长文本。下一个
单元把本书的段落截到前 160 个词元，再次比较两个检查点。

```{.python .input #text-embeddings-compress-160}
%%tab pytorch
R160 = {}  # the book's questions; its passages cut to 160 tokens
for label, key in (('contrastive', 'emb-ckpt'),
                   ('Matryoshka', 'emb-ckpt-mrl')):
    model = load_ckpt(result_path(key))
    Q = encode(model, QUESTIONS, 'query', PREFIX['query'])
    X = encode(model, CHUNKS, 'nq_passage', PREFIX['passage'])
    del model
    d2l.lm_free()
    for k in (Q.shape[1], 128, 64, 32, 16):
        R160[label, k] = recall10(d2l.truncate_embeddings(Q, k) @
                                  d2l.truncate_embeddings(X, k).T)
rows = []
for k in (Q.shape[1], 128, 64, 32, 16):
    r = d2l.paired_bootstrap(R160['Matryoshka', k], R160['contrastive', k],
                             cluster=CLUSTER)
    rows.append({'width': k, 'contrastive': R160['contrastive', k].mean(),
                 'Matryoshka': R160['Matryoshka', k].mean(), 'delta': r.mean,
                 'low': r.ci[0], 'high': r.ci[1]})
C160 = pd.DataFrame(rows)
C160['CI excludes 0'] = (C160.low > 0) | (C160.high < 0)
print(f'the book, passages cut to {MAX_LEN["nq_passage"]} tokens: Recall@10')
print(C160.round(3).to_string(index=False))
```

截断触及了 5,324 个段落中的 4,824 个，并让两个模型在全部宽度上都
损失了召回，因为有些答案落在前 160 个词元之后。我们要找的差距没有
出现。在 32 和 16 个坐标，Matryoshka 模型领先约 2 个点，区间包含
零，也远够不到它在 Natural Questions 上 8 和 11 个点的增益。长度被
排除了。剩下的是材料本身：与段落共享稀有词的深度学习问题，对阵
Natural Questions 的一般知识问题。这个差异中哪一部分在起作用，我们
并不知道；习题 :exref:`ex_lm_emb-matryoshka` 提出了下一个检验。

实践上的结论是：到 768 个坐标中的 64 个为止，普通的对比模型在两种
设定下都和 Matryoshka 模型截得一样好。低于此，Matryoshka 训练正是
在与训练数据相似的数据上保住召回的东西，而它在其他数据上是否有帮助，
必须在自己的问题上测量。

## 使用一个已发布的嵌入器
:label:`subsec_lm_emb_practice`

### 库检查

实践中，已发布的嵌入器通过诸如 sentence-transformers 这样的库加载，
库从其仓库中的文件读取它的池化方式、归一化和提示；填充侧由我们自己
传入，如模型卡所要求。它做的事与我们推导的一致吗？该单元检查仓库的
查询提示与池化，用两种方式各编码 16 个段落和 4 个问题，并把库的对比
损失——尺度 $1/\tau$ 的 `MultipleNegativesRankingLoss`——与
`info_nce_loss` 相比较。

```{.python .input #text-embeddings-production}
%%tab pytorch
st = SentenceTransformer(
    EMB_QWEN, revision=d2l.HF_ENCODER_REVISIONS[EMB_QWEN],
    device='cuda' if GPU else 'cpu', model_kwargs={'dtype': DTYPE},
    processor_kwargs={'padding_side': QWEN['padding_side']})
assert st.prompts['query'] == INSTRUCT.format(task=CARD_TASK, query='')
assert st[1].pooling_mode == 'lasttoken' and QWEN['pooling'] == 'last'
prompt = INSTRUCT.format(task=d2l.BOOK_TASK, query='')
ours = torch.cat([d2l.embed_texts(emb, emb_tok, CHUNKS[:16], QWEN['pooling'],
                                  max_len=MAX_LEN['chunk']),
                  d2l.embed_texts(emb, emb_tok, [prompt + q for q in
                                                 QUESTIONS[:4]],
                                  QWEN['pooling'])])
theirs = torch.cat([st.encode(texts, prompt=p, normalize_embeddings=True,
                              convert_to_tensor=True).float().cpu()
                    for texts, p in ((CHUNKS[:16], ''),
                                     (QUESTIONS[:4], prompt))])
cos = (ours * theirs).sum(-1).min().item()
q16, d16 = ROWS['Qwen3-Embedding + card task'][0][:16], X5[[
    CIDX[min(g)] for g in GOLD[:16]]]
gap = abs(MultipleNegativesRankingLoss(st, scale=1 / TAU)
          .compute_loss_from_embeddings([q16, d16], None).item()
          - d2l.info_nce_loss(q16, d16, TAU)[0].item())
print(f'smallest cosine, sentence-transformers against embed_texts: '
      f'{cos:.4f}; |MNRL - InfoNCE| = {gap:.1e}')
assert cos >= (0.99 if GPU else 0.999) and gap < 1e-5
del st, emb
d2l.lm_free()
```

两种编码的余弦一致到至少 0.998——这是 bf16 运算剩下的差异——库的
损失与 :eqref:`eq_lm_infonce` 一致到 $7 \times 10^{-6}$。库从仓库读取
这些约定，而底下的方法正是上文推导的那个。库无法检查的，是写进指令的
任务是否适合这个模型；正如我们看到的，这必须靠测量。

### 如何选择嵌入器

已发布的嵌入器在 MTEB（Massive Text Embedding Benchmark）
:cite:`Muennighoff.Tazi.Magne.ea.2023` 上排名，它对许多任务和语言的分数
取平均。对任务取平均说明不了任何一个领域：一个模型可以靠把新闻
聚得好而上升，而某些模型的训练数据与基准本身重叠。可靠的选法正是本节
走过的路：几百个关于你自己文档的问题、一个词计数地板，以及按文档
重采样区间的配对差值。如果可以，让刚刚读完答案之外的人来写问题；
否则，就像这里一样，地板会显得很高。在本书上，这套流程没有加冕出
唯一的赢家。已发布的嵌入器找到的答案略多，而 BM25 把答案放在第一位的
次数至少一样多。嵌入器的论据建立在换一种措辞发问的问题上，而这批
问题几乎不含这种问题。所以我们两个都留：一个已发布的嵌入器——内存
紧张时用 int8 或加重打分的二值向量——旁边配上 BM25。只有在这样一组
问题显示出差距时，才值得进入下一步——在领域内的文本对上训练，而且
训练问题必须来自评估问题之外的其他文档。

对比训练造出的是扫描（scan）可以比较的向量。它没有让扫描变得便宜，
一个取决于精确标识符的问题仍可能被本节的每一个向量漏掉。
:numref:`sec_lm_retrieval` 构建了为这些向量服务的索引，以及接住它们
漏掉之处的词索引。

## 小结

搜索需要每个文本一个向量，而对预训练编码器的词元向量取平均给不出一个
有用的向量。在本书的问题上，平均值只为 6% 的问题在前十名中找到相关
段落，而数词能找到 96%。平均后的向量共享一个方向，但去掉它并无
帮助，因为预训练从未要求一个问题靠近它的答案。对比训练恰恰要求
这一点：让每个问题从一批段落中挑出自己的段落；在大批极限下，损失
把文本对拉到一起、把所有向量推开，从而迫使共享方向收缩。在通用文本
对上做一分钟的这种训练，把 Recall@10 抬高了 70 个百分点；一个已发布
的嵌入器走得更远，并在每坐标一个比特下保住了几乎全部召回。挖出的
负例必须来自最靠前的排名之下——重排器判定那里近三分之一的负例其实是
答案。其余每个选择，从指令的措辞到向量的宽度，都必须在我们自己的
问题上测量。我们最初写的指令压低了第一名，而模型卡自己的措辞毫无
代价，本章采用的就是它。Matryoshka 训练在它自己的数据上保住了优势，
在本书上却没有。

## 习题

1. **被认证的信息。** 用 256 个文本对的批训练出的模型报告 InfoNCE
   损失为 0.1 nat。
    1. 这个损失认证了问题与段落之间多大的互信息？在这个批大小下，
       任何损失至多能认证多少？
    1. 我们用 64 的批训练到约 0.05 nat。这两个证书对哪个模型更好
       说明了什么？为什么接近 0 的损失无法为用不同批大小训练的模型
       排名？
   :exlabel:`ex_lm_emb-certified`

1. **由分母而来的均匀性。** 仔细推导 :eqref:`eq_lm_align_uniform`。
    1. 对一个负例独立取自段落的有限批，证明批上的期望
       $\log \frac{1}{B - 1}\sum_{j \neq i} e^{c_{ij}/\tau}$ 至多为
       $\log \mathbb{E}_{\mathbf{d}}\, e^{\mathbf{q}_i^\top \mathbf{d}/\tau}$。
       正例自己的项把有限批的值往哪个方向推？小批是高估还是低估了
       均匀性项？
    1. 证明 :eqref:`eq_lm_align_uniform` 的均匀性——对数在问题期望
       之内——在同样的核宽度下，当两个期望都跑在独立采样上时（同一个
       点可以被抽到两次），至多为对数在期望之外的版本。
    1. 在 $t = 1/(2\tau)$ 处对 :numref:`subsec_lm_emb_align_uniform` 的
       三种四点配置求两个版本的值，并核对表中 InfoNCE 的两列。解释
       为什么只在互异文本对上取平均的 `align_uniform` 对这些配置给出
       不高于任一版本的值——在这些配置里每个点看到的距离都相同。
       构造一组点，使它高于对数在期望之内的版本。
   :exlabel:`ex_lm_emb-uniformity`

1. [code] **温度。** ● 以 $\tau \in \{0.02, 0.05, 0.1, 0.2\}$、$B = 64$
   和选定的学习率训练对比模型，各用种子 0、1、2，并报告开发问题上的
   Recall@10，采用对 $\tau = 0.05$ 的配对、按文档聚类的区间。
    1. 描述 Recall@10 随 $\tau$ 变化的形状，并用负例的权重比
       $e^{\Delta/\tau}$（:eqref:`eq_lm_infonce_grad`）解释它。很低的
       温度对一个假负例的梯度做了什么？
    1. 哪些差异超出了种子波动范围？
   :exlabel:`ex_lm_emb-temperature`

1. [code] **末词元池化与填充。** 用 Qwen3-Embedding 编码三个长度不同的
   问题，右侧填充。
    1. 按忽略掩码的代码会做的那样，取每行最后一个位置上的隐藏状态，
       证明对两个较短的问题，它是某个填充词元的状态。与
       `d2l.pool_hidden(..., 'last')` 比较。
    1. 用这种方式编码全部开发问题，报告相对正确池化的 Recall@10 变化
       及其区间。
    1. Qwen3 的填充词元与分词器附加在每个文本末尾的 `</s>` 相同。为什么
       填充位置上的状态仍不同于文本真正结尾处的状态？为什么损害可能
       比你预期的小？
   :exlabel:`ex_lm_emb-padding`

1. [code] **选择一条指令。** ● 我们最初写的指令压低了 Qwen3-Embedding
   在开发问题上的排序度量，而模型卡的默认任务让它与不带指令打平。
    1. 从 `d2l.book_qa('train')` 取 200 个可回答的问题，并对每个问题
       检索整本书。比较四种情况下的 MRR@10：不带指令；用我们最初的
       任务（准备单元的 `OUR_TASK`）；用模型卡的默认任务（`CARD_TASK`，
       即本章的 `d2l.BOOK_TASK`）；以及你自己拟的两个措辞，采用配对、
       按文档聚类的区间。
    1. 只在这些训练问题中选出最好的措辞，然后在开发问题上评估一次。
       它的优势还在吗？为什么在开发问题上挑措辞会高估它？
   :exlabel:`ex_lm_emb-instruction`

1. **对称损失。** :eqref:`eq_lm_infonce` 的对称变体对“问题在段落中
   挑选”和“段落即在问题中挑选”两个方向的损失取平均。
    1. 推导对称损失的 $\partial \ell / \partial c_{ij}$。
    1. 设段落 $j$ 回答问题 $i$ 的程度与 $\mathbf{d}_i$ 相同，即
       $c_{ij} = c_{ii}$。在每个方向上，$c_{ij}$ 以什么权重被压低？
       这个权重随 $\tau$ 变小如何变化？
   :exlabel:`ex_lm_emb-symmetric`

1. [code] **为什么 Matryoshka 训练没有迁移过来。** 在留出的 Natural
   Questions 文本对上，Matryoshka 模型在 32 和 16 个坐标处比截断后的
   普通模型多保住约 8 和 11 个点的 Recall@10；在本书上它一无所保，
   即使把本书段落截到训练时的 160 个词元也一样。
    1. 问题不同：本书的问题与其段落共享稀有词。提出一个在已存检查点上
       的测量来检验这是否解释了缺失的增益，并运行它。习题
       :exref:`ex_lm_emb-other-words` 的改写问题是一个起点。
    1. 把段落截到 160 个词元让两个模型在全部宽度上都损失了召回。找出
       因截断而失去相关段落的开发问题，并核查每个问题的黄金区间是否
       落在该段落前 160 个词元之后。
    1. 把 32 和 16 加进训练前缀 $\mathcal{K}$，重新训练。在这些宽度下
       Natural Questions 和本书上各有什么变化？
   :exlabel:`ex_lm_emb-matryoshka`

1. [extended] **适配到本书。** ●● 用 `d2l.book_qa('train')` 中的问题与其
   一个相关段落组成的文本对微调种子 0 的对比模型，困难负例只从
   `train` 文档的段落中挖掘。
    1. 报告开发问题上 Recall@10 的增益，采用配对、按文档聚类的区间，
       对照三次微调运行的种子波动范围。
    1. 解释如果负例从全书段落中挖掘，会有什么泄漏进开发分数，并测量
       是否真的泄漏。
    1. 适配后的模型能缩小与 Qwen3-Embedding 的差距吗？
   :exlabel:`ex_lm_emb-adapt`

1. [code] **换一种说法的问题。** 我们的问题借用了其段落的稀有词。把
   40 个开发问题改写，让它们用别的话问同样的事——把同时也出现在相关
   段落中的每个标识符和技术术语替换成一个描述，可以手工完成，也可以
   用 :numref:`sec_lm_rag` 的本地生成器。
    1. 以 Recall@10 和 Recall@1 比较 BM25 与 Qwen3-Embedding 在原始问题
       和改写问题上的表现，采用配对、按文档聚类的区间。BM25 的 0.96
       还能保住多少？它的第一名地位呢？
    1. 哪几类问题损失最大？哪种方法受害更重？
   :exlabel:`ex_lm_emb-other-words`

1. [code] **核查重排器的标注。** 审计的标注来自 Qwen3-Reranker-0.6B，
   不是人。用已存的种子 0 检查点重新挖掘，抽取 30 个训练问题，每个
   从第 1 到第 5 名中取一个段落。
    1. 在看重排器的“是”概率之前，手工把每个段落标注为相关或不相关。
       报告你与它（概率高于 0.5）的标注的一致率，附区间。
    1. 重排器把哪些段落判为答案而你不会这样判，或反过来？你的标注会
       如何改变第 11 到第 50 名这个区间？
   :exlabel:`ex_lm_emb-audit-labels`

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §19.3]{.kicker}

对比训练带来的文本嵌入<br>**池化 · 各向异性 · InfoNCE · 对齐与均匀性 · 困难负例 · 解码器嵌入器 · 更小的向量**
:::
:::

::: {.slide title="平均后的编码器向量为 6% 的书内问题找到答案"}
[问题]{.kicker}

用 220 个问题检索本书的 5,324 个段落。相关段落会在最近的十段中吗？

| 排序方法 | 检索训练 | Recall@10 |
|---|---|---|
| BM25：数问题的词 | 无 | 0.96 |
| ModernBERT，词元向量的平均 | 无 | 0.06 |

“本书的 `load_array` 帮助函数如何决定是否打乱数据？”
平均后的向量落在工具函数页上，比答案高一个标题。220 个问题只共享
73 个不同的第一名段落；BM25 下是 210 个。

::: {.d2l-note .warn}
编码器给每个词元一个向量。没有任何东西训练它给每个文本一个向量。
:::
:::

::: {.slide title="学完这套幻灯片你能做到"}
[目标]{.kicker}

- 把词元向量池化成每文本一个单位向量；
- 度量一组向量在多大程度上共享一个方向；
- 推导对比损失的梯度及其大批极限；
- 在问答对上训练嵌入器，并审计挖出的负例；
- 用测量来选择已发布的嵌入器与存储格式。

**贯穿示例：** 本书作为 5,324 个段落；涉及其中 32 个文档的 220 个
问题，由语言模型从段落起草；BM25（词计数）作为地板；`load_array`
问题。
:::

::: {.slide title="搜索需要的正是每文本一个向量"}
[本节的位置]{.kicker}

::: {.cols .vc}
::: {.col}
| 进展 | 小节 |
|---|---|
| 向量 | 词嵌入 |
| | 预训练编码器 |
| | **对比训练带来的文本嵌入** |
| 检索 | 稀疏、稠密与近似检索 |
| 使用 | 检索增强生成 |
| | RAG 的失败与修复 |
:::

::: {.col .narrow}
- **用到：** ModernBERT（每词元一个向量）、交叉熵、互信息。
- **跳过：** 大语料的索引、编码器预训练。
:::
:::
:::

::: {.slide title="三种池化方式，以及永远要归一化"}
[池化]{.kicker}

| 池化 | 读取 | 适合 |
|---|---|---|
| CLS | 第一个位置 | 带句子级任务的编码器 |
| 平均 | 真实词元的平均 | 编码器 |
| 末词元 | 最后一个真实词元 | 解码器：只有它见过整个文本 |

- 注意力掩码标记填充，所以左侧与右侧填充都可用。
- 缩放到单位长度：点积变成余弦。不归一化时，长向量对每个查询都排
  得高。
- 原始 ModernBERT 用 CLS 池化：Recall@10 = 0。它的掩码词元损失从不
  给第一个位置打分。
:::

::: {.slide title="原始向量共享一个方向：平均余弦 0.94"}
[各向异性]{.kicker}

各向异性：不同文本对间的平均余弦 $\bar c$。对均值为
$\bar{\mathbf{z}}$ 的单位向量 $\mathbf{z}_1, \ldots, \mathbf{z}_n$，
$\|\sum_i \mathbf{z}_i\|^2 = n + n(n-1)\,\bar c$，因此

$$\bar c = \frac{n\|\bar{\mathbf{z}}\|^2 - 1}{n - 1} \approx \|\bar{\mathbf{z}}\|^2.$$

| 池化，2,000 个书中段落 | 各向异性 | Recall@10 |
|---|---|---|
| CLS | 0.95 | 0.00 |
| 平均 | 0.94 | 0.06 |
| 平均，中心化 | 0.00 | 0.05 |

::: {.d2l-note}
中心化——减去平均向量——消除了共享方向，而 Recall@10 停在 0.05：
共享方向不是原因。
:::
:::

::: {.slide title="检查：平均余弦 0.94。一个段落离平均方向多远？"}
[检查]{.kicker}

2,000 个原始段落的单位向量，不同对间的平均余弦为 0.94。一个典型的
向量与平均方向之间的夹角是多少？

::: {.fragment .fade-up}
::: {.d2l-note}
**答。** $\mathbf{z}_i^\top \bar{\mathbf{z}}/\|\bar{\mathbf{z}}\|$ 的
均值是 $\|\bar{\mathbf{z}}\| \approx \sqrt{0.94} \approx 0.97$，对应
约 14 度的余弦：一个典型角度。这些段落填满一道狭窄的圆锥。
:::
:::
:::

::: {.slide title="批内其余段落就是负例"}
[InfoNCE]{.kicker}

$B$ 个文本对，单位向量 $\mathbf{q}_i$（问题）与 $\mathbf{d}_i$（其
段落），余弦 $c_{ij} = \mathbf{q}_i^\top \mathbf{d}_j$，温度 $\tau$：

$$\ell = -\frac{1}{B} \sum_{i=1}^{B} \log \frac{e^{c_{ii}/\tau}}{\sum_{j=1}^{B} e^{c_{ij}/\tau}}$$

- 一个 $B$ 类交叉熵：每个问题 $B - 1$ 个负例，反正是现成编码好的。
- 问题与段落的互信息 $I$：$I \geq \log B - \ell$，这个界从不超过
  $\log B$。在 $B = 64$ 时，4.16 nat。

::: {.d2l-note}
候选数 $B$ 为损失可认证的东西封顶：$\log B$。
:::
:::

::: {.slide title="近 0.3 的负例得到 403 倍的推力"}
[梯度]{.kicker}

$$\frac{\partial \ell}{\partial c_{ij}} = \frac{p_{ij} - \delta_{ij}}{\tau B}, \qquad p_{ij} = \mathrm{softmax}_j(c_{ij}/\tau), \qquad \delta_{ij} = [i = j]$$

- 拉正例的力：$1 - p_{ii}$。压负例的力合计：同样多。
- 余弦相差 $\Delta$ 的两个负例：权重比 $e^{\Delta/\tau}$。
- $p_{ii} \to 1$：每个权重都消失，简单的批停止教学。

@!text-embeddings-infonce-grad

::: {.d2l-note .warn}
低温把梯度集中到最难的负例上，无论真假。
:::
:::

::: {.slide title="批增大时，InfoNCE 变成对齐加均匀性"}
[推导]{.kicker}

I. $\ell_i - \log B = -c_{ii}/\tau + \log \frac{1}{B}\sum_j e^{c_{ij}/\tau}$

II. $B \to \infty$：平均变成 $\mathbb{E}_{\mathbf{d}}\, e^{\mathbf{q}_i^\top \mathbf{d}/\tau}$

III. 单位向量：$\mathbf{q}^\top \mathbf{d} = 1 - \tfrac12 \|\mathbf{q} - \mathbf{d}\|^2$；$1/\tau$ 相消：

$$\ell - \log B \to \underbrace{\frac{1}{2\tau}\mathbb{E}\|\mathbf{q} - \mathbf{d}^+\|^2}_{\text{alignment}} + \underbrace{\mathbb{E}_{\mathbf{q}} \log \mathbb{E}_{\mathbf{d}}\, e^{-\|\mathbf{q} - \mathbf{d}\|^2/(2\tau)}}_{\text{uniformity}}$$

::: {.d2l-note}
只剩两项：一项把文本对拉到一起，一项把所有向量推开。
:::

*来源：Wang and Isola (2020)。*
:::

::: {.slide title="四个点：分居两侧的两对重合点胜出"}
[最小情形]{.kicker}

文本对 (1, 2) 与 (3, 4) 放在单位圆上；每个点是一个问题，其段落即
搭档，所以它也会在段落中遇到自己。

| 排布 | 对齐 | $\mathcal{U}_2$ | InfoNCE $- \log 4$，$\tau = 0.05$ | $\tau = 0.5$ |
|---|---|---|---|---|
| 正方形：0°、90°、180°、270° | 2.0 | $-4.4$ | 18.6 | 0.87 |
| 对重合：0°、0°、180°、180° | 0.0 | $-1.1$ | $-0.69$ | $-0.68$ |
| 全在 0° | 0.0 | 0.0 | 0.0 | 0.0 |

::: {.d2l-note}
正方形：自己在余弦 1 处，搭档在 0 处，logit 差 20。重合对：搭档与
自己并列，损失为 $\log 2$。
:::
:::

::: {.slide title="向量共享方向时，均匀性无法改善"}
[命题]{.kicker}

仅在段落上度量（Wang 与 Isola），对独立段落
$\mathbf{z}, \mathbf{z}'$：$\mathcal{U}_t = \log \mathbb{E}\, e^{-t\|\mathbf{z} - \mathbf{z}'\|^2}$。
损失自己的项取 $t = 1/(2\tau)$；我们在 $t = 2$ 处度量。

Jensen 不等式 $\log \mathbb{E} e^X \geq \mathbb{E} X$，各向异性为 $a$：

$$\mathcal{U}_t \;\geq\; -2t\,(1 - a)$$

原始平均池化：$a = 0.94$，故 $\mathcal{U}_2 \geq -0.24$；实测
$-0.23$。

::: {.d2l-note}
要把向量散开，训练必须缩短平均向量。
:::
:::

::: {.slide title="20,000 个维基百科文本对，一轮，一分钟"}
[训练]{.kicker}

- Natural Questions：搜索问题配维基百科段落；本书用来度量迁移。
- `query: ` / `passage: ` 前缀，平均池化，$B = 64$，$\tau = 0.05$。
- 学习率 $10^{-4}$，在 300 个留出文本对上选定。
- 没有哪个批重复一个文本：那会成为它自己问题的负例。
- 313 步，一块 RTX 4090 上约 60 秒；种子 0、1、2。

损失：3.2 nat（最初十步）降到 0.05（最后十步）。
:::

::: {.slide title="检查：B = 64 时最终损失 0.05 nat 认证了什么？"}
[检查]{.kicker}

这个界：$I \geq \log B - \ell$。

::: {.fragment .fade-up}
::: {.d2l-note}
**答。** $\log 64 - 0.05 \approx 4.11$ nat，上界 4.16。模型几乎每次都
在 64 个候选中挑中自己的段落，所以 $p_{ii} \approx 1$，梯度权重消失。
更难的负例或更大的批会给它更多可学的东西；是否有帮助必须测量。
:::
:::
:::

::: {.slide title="前 5 名挖出的负例有三分之一是答案"}
[困难负例]{.kicker}

困难负例：模型排出高名次、却不是被标注答案的段落。由种子 0 模型挖掘；
500 个问题、每桶一个段落，由 Qwen3-Reranker-0.6B 判定——它把问题和
段落放在一起阅读（一个模型，不是人）：

| 挖出名次 | 可能相关 |
|---|---|
| 1 到 5 | 30% |
| 6 到 10 | 10% |
| 11 到 30 | 2% |
| 31 到 50 | 低于 1% |

加入一个来自第 11 到第 50 名的负例：一次运行 +0.03 Recall@10，区间
触及 0，且候选从 64 变成 128。尚未证明有帮助。

::: {.d2l-note .rule}
在靠前的名次之下挖掘，用把问题和段落放在一起阅读的模型审计，并把
增益与种子波动范围比较。
:::
:::

::: {.slide title="解码器嵌入器在最后一个词元处读取它的向量"}
[Qwen3-Embedding-0.6B]{.kicker}

- 一个带因果注意力的 Qwen3 解码器，在多得多的文本对上训练：更大的
  Qwen3 模型写的弱文本对，然后是带困难负例的已标注文本对，最后合并
  检查点。
- **末词元池化**、**左侧填充**：每行的结尾都是真实词元。
- **查询指令**：`Instruct: {task}\nQuery:{query}`；段落不带。任务是
  自由文本。

::: {.d2l-note .warn}
用错约定不会报错。池化与填充错误读到的是另一个词元；指令的效果必须
测量。
:::
:::

::: {.slide title="检查：右侧填充、最后一个位置。向量读到什么？"}
[检查]{.kicker}

三个问题的批，右侧填充；代码取每行位置 $T - 1$ 处的隐藏状态。

::: {.fragment .fade-up}
::: {.d2l-note}
**答。** 对每个短于最长问题的问题，是某个填充词元的状态。要通过注意力
掩码索引最后一个真实词元，或者在左侧填充。
:::
:::
:::

::: {.slide title="对比训练加 70 个百分点；已发布的嵌入器再加约 20"}
[书上的结果]{.kicker}

| 模型 | Recall@1 | Recall@10 | nDCG@10 | 各向异性 |
|---|---|---|---|---|
| BM25 | 0.76 | 0.96 | 0.82 | |
| 原始平均池化 | 0.04 | 0.06 | 0.04 | 0.94 |
| 对比训练，3 个种子 | 0.36 到 0.41 | 0.73 到 0.78 | 0.50 到 0.53 | 0.52（种子 0） |
| 对比训练 + 1 个困难负例 | 0.42 | 0.80 | 0.56 | |
| Qwen3-Embedding，模型卡任务 | 0.70 | 0.99 | 0.81 | 0.28 |

配对：原始 $\to$ 对比训练 +0.70 Recall@10，是种子波动的 15 倍；
对比训练 $\to$ Qwen3-Embedding +0.23。

::: {.d2l-note .warn}
这些问题借用了其段落的稀有词：这里没有嵌入器在第一名上胜过 BM25。
Qwen3-Embedding 也可能在网上读过这本书。
:::
:::

::: {.slide title="我们的指令压低第一名；模型卡的毫无代价"}
[指令]{.kicker}

Qwen3-Embedding，220 个书内问题。相对不带指令的配对变化，区间按
文档重采样。我们的任务：关于本书的问题；模型卡的：网页搜索查询。

| 指令中的任务 | Recall@1 | MRR@10 | Recall@10 |
|---|---|---|---|
| 我们的任务 | $-0.032$ [$-0.068$, 0.000] | $-0.026$ [$-0.048$, $-0.004$] | $-0.014$ [$-0.028$, 0.000] |
| 模型卡的任务 | +0.005 [$-0.025$, +0.034] | +0.007 [$-0.012$, +0.027] | $-0.005$ [$-0.015$, 0.000] |

模型卡报告指令带来 +1 到 5%。这里两种措辞都没有增益：我们的压低
第一名，模型卡的以 0.033 MRR@10 领先我们的 [0.012, 0.053]。本章此后
使用模型卡的任务（`d2l.BOOK_TASK`）。

::: {.d2l-note .rule}
从模型卡的措辞出发，其他措辞都与不带指令对照测试。措辞是一个参数：
在训练问题上选，绝不在你报告的问题上选。
:::
:::

::: {.slide title="训练把随机段落拉开得比文本对更快"}
[几何]{.kicker}

对各项异性为 $a$ 的单位向量，两个随机段落的平均平方距离为 $2 - 2a$。
对齐：问题到其段落的平均平方距离。

| 模型 | 问题到它的段落 | 两个随机段落 | 比值 |
|---|---|---|---|
| 原始平均池化 | 0.19 | 0.12 | 0.6 |
| 对比训练，种子 0 | 0.60 | 0.96 | 1.6 |
| Qwen3-Embedding | 0.61 | 1.43 | 2.4 |

::: {.d2l-note}
训练也把文本对拉开了，但不相干的段落远甚。检索依赖于这个比值。
:::
:::

::: {.slide title="int8 没有可测的损失；1,024 个符号胜过 32 个浮点数"}
[更小的向量]{.kicker}

| Qwen3-Embedding 存为 | 字节 | Recall@10 | 每 $10^8$ 向量的 GB |
|---|---|---|---|
| float32，1,024 个坐标 | 4,096 | 0.99 | 410 |
| int8，1,024 | 1,024 | 0.99 | 102 |
| float32，前 128 | 512 | 0.92 | 51 |
| float32，前 32 | 128 | 0.68 | 12.8 |
| 二值 + 重打分，1,024 | 128 | 0.98 | 12.8 |

::: {.d2l-note}
字节数相同时，许多粗糙的坐标远胜于少数精确的坐标。
:::
:::

::: {.slide title="符号估计夹角；重打分恢复查询的幅度"}
[二值向量]{.kicker}

- 随机方向 $\mathbf{r}$：$P(\mathrm{sign}\,\mathbf{r}^\top\mathbf{a} \neq \mathrm{sign}\,\mathbf{r}^\top\mathbf{b}) = \theta/\pi$。
- 汉明距离：XOR 加 population count。它忽略幅度。
- 重打分：按汉明距离取前 100，再按 float 查询 $\cdot$ 段落符号重排。
  段落保持每坐标一个比特。

| 模型 | float | 二值 + 重打分 |
|---|---|---|
| 对比训练，普通 | 0.76 | 0.72 |
| 对比训练，Matryoshka | 0.74 | 0.72 |
| Qwen3-Embedding | 0.99 | 0.98 |

::: {.d2l-note}
字节只剩 1/32，损失约 1 到 4 个点。
:::
:::

::: {.slide title="Matryoshka 训练在它训练的地方有帮助，在本书上没有"}
[截断]{.kicker}

$\ell_{\textrm{MRL}}$：前 $k$ 个坐标上重新归一化的 InfoNCE 的平均，
$k \in \{768, 512, 256, 128, 64\}$。

| 768 中的前 $k$ | NQ，普通 | NQ，Matryoshka | 书，普通 | 书，Matryoshka |
|---|---|---|---|---|
| 64 | 0.91 | 0.92 | 0.60 | 0.58 |
| 32 | 0.76 | 0.83 | 0.41 | 0.40 |
| 16 | 0.51 | 0.62 | 0.14 | 0.16 |

::: {.d2l-note}
在留出的 Natural Questions 上：32 和 16 处 +8 与 +11 个点，区间不含
0。在本书上：在噪声之内，即使把段落截到训练时的 160 个词元。长度
不是原因。
:::
:::

::: {.slide title="排行榜的平均选不出你的嵌入器"}
[选择]{.kicker}

- MTEB 对许多任务和语言取平均；一个领域只占一小部分。
- 自己动手：几百个关于你文档的问题——最好由刚刚读完答案之外的人
  撰写——外加一个 BM25 地板。
- 用配对差值比较，区间按文档重采样，并看种子波动范围。
- 在本书上，嵌入器在前十名中多找到一些（不带指令 +0.04
  Recall@10，带模型卡任务 +0.03；区间不含 0）。第一名上两者打平，
  而加入我们最初的措辞后 BM25 领先。两个都留，嵌入器用 int8 或
  二值 + 重打分。

::: {.d2l-note .rule}
库会加载模型的池化与提示。用模型卡核对它们。
:::
:::

::: {.slide title="检查：一亿个段落存成 1,024 比特的向量。多少 GB？"}
[检查]{.kicker}

Qwen3-Embedding，二值：每坐标一个比特，$10^8$ 个段落。

::: {.fragment .fade-up}
::: {.d2l-note}
**答。** 1,024 比特是 128 字节，$128 \times 10^8$ 字节是 12.8 GB，
对照 float32 的 410 GB。加重打分后，Recall@10 保住 0.99 中的 0.98。
:::
:::
:::

::: {.slide title="回顾"}
[回顾]{.kicker}

- 原始平均池化：Recall@10 为 0.06；BM25 为 0.96。平均余弦 0.94 =
  平均向量长度的平方；去掉它没有帮助。
- InfoNCE：$B - 1$ 个免费负例，$\log B$ 的天花板，梯度权重
  $e^{\Delta/\tau}$；大批极限 = 对齐 + 均匀性。
- 20,000 个文本对，一分钟：+0.70 Recall@10。重排器判定前 5 名挖出的
  段落里 30% 是答案：在它们之下挖掘。
- Qwen3-Embedding：0.99，可能读过本书；128 字节下 0.98。我们最初的
  指令措辞让 MRR@10 损失 0.03；模型卡的毫无代价，本章采用它。

**下一步：** 平坦的扫描对 5,324 个段落就是一次矩阵乘。数以百万计的
段落、以及关于精确标识符的问题，需要一个索引和一个词索引陪在旁边。
:::
