# 检索增强生成的失败与修复
:label:`sec_lm_rag_fixes`

假设你已经搭好了 :numref:`sec_lm_rag` 的流水线，正在查看它答错的
21 个 `dev` 问题。人的第一冲动是开始修补。构建这类系统的人大多
各有一套偏爱的修复：更小的块、改写后的查询、提示里更多的段落、
给生成器更严厉的指令。每一种都说得通，每一种都有论文报告过收益。
然而这个基线已经把相关的块放进了 220 个可回答问题中 213 个的
上下文，而且 :numref:`sec_lm_rag` 开头那个错误答案的相关段落
本来就排在第一位。哪些偏爱的修复能帮到这样的系统？我们又如何得知？

本节让测量来做选择。我们一次只改一个环节，并在同一批问题上与基线
比较。我们按丢掉答案的第一个环节给错误答案归类。然后检验最大类别
的修复——它在任何失败被统计之前就已写下——而 240 个 `test` 问题
只被读取一次。这些都不是新做法：医学界几十年来就是这样进行临床试验
的，对照组在同一批病人上测量，分析方案在数据到来之前就已固定。
在这里，流程本身比任何一项修复都更重要。随后的一段简短推导要问：
仅凭答案本身，能否教会检索器分辨哪些段落是生成器用得上的。本节
最后回到那个更长上下文窗口不断提出的问题：当整章内容都能放进提示
时，还需要检索吗？

开头几个单元加载 :numref:`sec_lm_rag` 构建的东西：它的配置、
带两个检索器的语料库、连同评审器判定一起记录下来的答案，以及库中
用于配对区间的辅助函数。它们不含新想法，第一遍阅读可以直接跳到
:numref:`subsec_lm_rag_stages`。与那里一样，正常运行会重放已记录
的答案与判定，`D2L_RERUN` 则会重新生成它们。

```{.python .input #rag-failures-failures-and-fixes-in-retrieval-augmented-generation-1}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #rag-failures-failures-and-fixes-in-retrieval-augmented-generation-2}
%%tab pytorch
import json
import os
import pandas as pd
import random
import re
import textwrap
import time
import transformers
import warnings
```

```{.python .input #rag-failures-failures-and-fixes-in-retrieval-augmented-generation-3}
%%tab pytorch
# The settings of the previous section: reading its records checks them
d2l.HF_REVISIONS['Qwen/Qwen3.5-9B'] = (  # pinned in the notebook, as there
    'c202236235762e1c871ad0ccb60c8ee5ba337b9a')
GEN, RERANKER = d2l.RAG_GENERATOR, d2l.RAG_RERANKER
EMB = d2l.DEFAULT_EMBEDDER
REV = {GEN: d2l.HF_REVISIONS[GEN],
       **{m: d2l.HF_ENCODER_REVISIONS[m] for m in (EMB, RERANKER)}}
GPU = torch.cuda.is_available()
ARTIFACTS, CONFIGS = d2l.RAG_ARTIFACTS, d2l.RAG_CONFIGS
BASE, STAGES, CONTROLS = d2l.RAG_BASE, d2l.RAG_STAGES, d2l.RAG_CONTROLS
RERUN = d2l._rag_rerun()  # here: rag-cards, -gen-stages, -gen-fix
assert GPU or not RERUN - {'rag-cards'}, 'answers need a GPU'
K, BUDGET, DEPTH = BASE['k'], BASE['budget'], 50  # passages; tokens; ranking
BATCH = BASE['batch']  # prompts per batch
QUICK = False  # True: 80 stratified dev and test items (development only)
assert not (QUICK and RERUN), 'QUICK results are never saved'
CONCURRENCY, N_CARDS = 8, 50  # requests in flight when judged; cards
CARD_GIB = 21.5  # estimates; measured peaks add 0.4-1.5 (23.6 GiB usable)
```

```{.python .input #rag-failures-failures-and-fixes-in-retrieval-augmented-generation-4}
%%tab pytorch
QA = {s: d2l.book_qa(s) for s in ('train', 'dev', 'test')}  # test: once
DEV, TEST = (QA[s].subset(80) if QUICK else QA[s] for s in ('dev', 'test'))
ITEMS = {q['qid']: q for qa in QA.values() for q in qa}
CORPUS = d2l.book_corpus()  # structure-aware chunks of at most 512 tokens
FIXED = d2l.book_corpus('fixed', size=256, overlap=64)
RET = {'sections': d2l.BookRetriever(CORPUS, reranker=RERANKER),
       'fixed': d2l.BookRetriever(FIXED, reranker=RERANKER)}
CHUNKS = {c['id']: c for R in RET.values() for c in R.corpus.chunks}
CLUSTER = d2l._rag_clusters(ITEMS.values(), CORPUS)  # qid: its document
mem = lambda m, n, b: d2l.config_memory(transformers.AutoConfig
                                        .from_pretrained(m, revision=REV[m]),
                                        n, b)
g, e, r = mem(GEN, 3300, BATCH), mem(EMB, 512, 16), mem(RERANKER, 1024, 16)
KEEP_GEN = (g['weights'] + e['weights'] + r['weights'] + max(
    e['activations'], r['activations'])) / 2**30 < CARD_GIB
print(f'{len(DEV)} dev and {len(TEST)} test questions; {len(CORPUS):,} '
      f'section chunks and {len(FIXED):,} windows')
```

```{.python .input #rag-failures-failures-and-fixes-in-retrieval-augmented-generation-6}
%%tab pytorch
GENS = d2l._rag_load_gens(RERUN)  # the answers and their verdicts
JUD = d2l._rag_load_judgments(d2l._rag_run_path('rag-judge', RERUN))
boot, ci, paired = d2l._rag_boot, d2l._rag_ci, d2l._rag_paired
scores = lambda c, split='dev': d2l._rag_scores(  # per-question scores
    c, split, GENS, JUD, RET, ITEMS, CLUSTER, CONCURRENCY)
ready = lambda *c, split='dev': d2l._rag_ready(  # are all of c's verdicts in?
    c, split, GENS, JUD, RERUN, CONCURRENCY)
S = {'base': scores('base')} if ready('base') else {}
print(f'{len(GENS):,} recorded answers in {GENS.config.nunique()} '
      f'configurations, {len(JUD):,} judgments')
if S:
    print(f'baseline accuracy on dev: '
          f'{boot(S["base"].accuracy, cluster=S["base"].cluster)}')
```

## 一次只改一个环节
:label:`subsec_lm_rag_stages`

在生成任何一个答案之前，我们已经大致知道检索一侧的改动能带来多少
收益。可回答问题上的准确率，是命中——上下文含有一个相关块的问题
——上的准确率与未命中上的准确率的混合（:numref:`sec_lm_rag`）。
基线在 220 个可回答问题中有 213 个命中，因此一个完美的检索器最多
只能增加约 0.02，远在 240 个问题给出的约 $\pm 0.03$ 配对区间之内。
在这本书上检索几乎没有提升空间，因为这些问题就是从书中的段落起草
的，并复用了它们的用词（:numref:`sec_lm_text_embeddings`）；在更难
的语料集上，这个比例可能反过来。改动上下文的顺序或长度作用于
生成器的阅读方式，而混合公式约束不了它们。

分块排在第一位，因为它可以在生成任何答案之前就被测量。节块跟随
本书的标题与段落；256 个词元、重叠 64 的固定窗口则不加区分地切分
文本。二者谁覆盖得更多？Recall@$k$ 无法公平地比较它们，因为五个
节块容纳的文本比五个窗口多。$T$ 个词元预算下的覆盖率，即
:numref:`subsec_lm_rag_pipeline` 中的 `cov@T`，改为固定文本量：
它衡量的是，按排名顺序取块直到 $T$ 个词元为止，其前若干块至少
包含半个金标准片段的可回答问题所占的比例。

```{.python .input #rag-coverage}
%%tab pytorch
ANS = [q for q in DEV if q['answerable']]
mode = 'hybrid' if GPU else 'bm25'  # the CPU path: no dense vectors of
COV = {}                            # the 9,447 fixed windows
for name, tag in (('sections', 'sec512'), ('fixed', 'fix256o64')):
    R = RET[name]
    hits = R.search_batch([q['question'] for q in ANS], k=DEPTH, mode=mode)
    R.release()
    for T in (1000, 2000, 3000):
        COV[tag, T] = np.array([d2l.cov_at_budget(
            [h.chunk_id for h in hs], q, R.corpus, T)
            for hs, q in zip(hits, ANS)], float)
cl = np.array([CLUSTER[q['qid']] for q in ANS])
print(f'{len(ANS)} answerable dev questions, {mode} retrieval')
print(pd.DataFrame({T: {'sections': boot(COV['sec512', T], cluster=cl),
                        'fixed 256/64': boot(COV['fix256o64', T], cluster=cl),
                        'fixed - sections': boot(COV['fix256o64', T],
                                                 COV['sec512', T], cl)}
                    for T in (1000, 2000, 3000)}).T.rename_axis('cov@T')
      .to_string())
```

预算紧张时节块覆盖得更多：1,000 词元时覆盖 0.91 的问题，窗口为
0.86，差距 0.05，其区间不含零。节把片段完整地容纳下来，而窗口可能
把它切断；重叠的窗口还要把一部分预算花在重复的文本上。到 3,000
词元时两者都装得下了，差距缩到 0.01，完全在噪声之内。

覆盖率只说明金标准文本在上下文里，不说明生成器用没用它。要回答
后者就必须生成。每个回答这些问题的配置都是实验的一个臂，就像
:numref:`sec_lm_rag` 那样。基线按倒数排名融合 BM25 与稠密两种
排名，按从优到劣传入前五个节块，不用重排器。下一个单元用五个
改变基线的臂来回答 240 个 `dev` 问题：

- 用固定窗口代替节块，每个问题至多拿到其基线上下文的词元数；
- 由生成器把问题改写成搜索查询，重排器对融合后的前 50 重新排序；
- 基线上下文逆序排列，最优的块紧挨着问题；
- 预算 1,500 个词元，按排名顺序填充，不受五块上限约束；
- 同上，但预算 6,000 个词元。

第二个臂刻意违背了一次只改一个环节的规则。改写后的查询可能偏离
原问题，因此它与一道保险一起测试：重排器读原始问题，并对改写找到
的结果重新排序。所以这个臂在基线之上加了两个环节，其结果归属于
这一对改动。

第六个臂是对照，而不是候选。装箱在将超过基线词元数的那一个窗口
之前停止，于是固定窗口拿到的上下文词元比基线略少，损失可能来自
缺失的词元而非切分本身。对照 `fixed-over` 则装箱到刚超过基线的
词元数但不足一个窗口为止，因此拿到的上下文比基线略多。

```{.python .input #rag-stages}
%%tab pytorch
def context_tokens(recs):
    """Tokens of the context of each answer record: the budget that
    'fixed' gets for the same question."""
    return {r['qid']: sum(CHUNKS[i]['n_tokens'] for i in r['context_ids'])
            for r in recs}

if 'rag-gen-stages' in RERUN:
    names = os.environ.get('D2L_RAG_STAGES', ','.join(STAGES + CONTROLS))
    names = names.split(',')
    assert set(names) <= set(STAGES + CONTROLS), names
    path = d2l._rag_run_path('rag-gen-stages', RERUN)  # the others are kept
    if not os.path.exists(path):  # from an earlier run, else registered
        path = d2l.lm_registered(ARTIFACTS['rag-gen-stages'][0])
    recs = [r for r in d2l._rag_records([path]).to_dict('records')
            if r['config'] not in names]
    tokens = context_tokens(GENS[(GENS.config == 'base') &
                                 (GENS.split == 'dev')].to_dict('records'))
    for name in names:
        c = CONFIGS[name]
        budgets = ({q: t + c.get('over', 0) for q, t in tokens.items()}
                   if c['budget'] == 'base' else None)
        recs += d2l._rag_run_configs([name], DEV, RET, KEEP_GEN, DEPTH,
                                     budgets=budgets)
    d2l._rag_save_gens('rag-gen-stages', recs)
    GENS = d2l._rag_load_gens(RERUN)
rows, BEST = [], None
for c in STAGES + CONTROLS:
    if not (ready('base', c) and 'base' in S):
        continue
    s = scores(c)
    d = s.merge(S['base'], on='qid', suffixes=('', '_b'))
    r = ci(d.accuracy, d.accuracy_b, d.cluster)[0]
    tokens = context_tokens(GENS[(GENS.config == c) & (GENS.split == 'dev')]
                            .to_dict('records'))
    rows.append({'configuration': c,
                 'accuracy': boot(s.accuracy, cluster=s.cluster),
                 'faithful': boot(s.faithful, cluster=s.cluster),
                 'cite precision': boot(s.cite_precision, cluster=s.cluster),
                 'accuracy - base': boot(d.accuracy, d.accuracy_b, d.cluster),
                 'context tokens': f'{np.mean(list(tokens.values())):,.0f}',
                 's per answer': f'{s.latency_s.mean():.2f}',
                 'delta': r.mean, 'excludes 0': r.ci[0] > 0 or r.ci[1] < 0})
if rows:
    T = pd.DataFrame(rows)
    for cols in (['accuracy', 'faithful', 'cite precision'],  # two tables:
                 ['accuracy - base', 'context tokens', 's per answer']):
        print(T[['configuration'] + cols].to_string(index=False))  # width
    print(f'intervals excluding 0: {list(T.configuration[T["excludes 0"]])}')
if sum(r['configuration'] in STAGES for r in rows) == len(STAGES):
    stages = T[T.configuration.isin(STAGES)]  # the rule of the fix step
    BEST = stages.configuration[stages.delta.idxmax()]
    print(f'the largest dev gain: {BEST}')
```

没有任何改动带来可测量的准确率提升。唯一的收益来自 6,000 词元的
预算，约 +0.01，区间从 $-0.03$ 到 +0.05；逆序与带重排的改写与基线
大致持平。在检索一侧，这正是混合公式所预测的。在生成器一侧，这
本身就是一个发现：换一种顺序，或者文本多三倍，生成器的阅读都没有
可测量的改善。

两处损失教给我们更多。固定窗口损失了 0.09。它们的上下文比基线
略少，约 1,600 词元对 1,700，但对照排除了词元数的嫌疑：在约
1,800 词元时，窗口仍损失 0.05。覆盖率只能解释不到一半的损失。在与
窗口自身预算相近的预算下，它们的覆盖率落后 0.02 到 0.05。一个跌出
覆盖的问题，最坏也不过从命中上的准确率掉到未命中上的准确率，约低
0.6，因此这样的差距最多造成约 0.01 到 0.03 的损失。其余的部分是
切分本身，而覆盖率对此视而不见：它把半个金标准片段算作已找到，
而一个窗口可能正好装下那一半、却在另一半里切掉了关键事实
（练习 :exref:`ex_lm_rag-whole-span`）。跟随文档结构的块能保住
完整的段落，它们给出了更好的答案。

上下文更少，在覆盖率跌落之处便损失准确率。1,500 词元的预算——
约 1,300 个上下文词元——损失 0.06，而覆盖率从 2,000 词元时的
0.97 跌到 1,000 词元时的 0.91。相比之下，更多的上下文对准确率
毫无帮助：6,000 词元的预算——约 5,800 个上下文词元——没有带来
可测量的收益，却把每个答案的时间翻了一倍。

一条事先定好的规则把 `dev` 收益最大的环节改动带到只读一次的
`test` 上，看这样小的收益能否在新鲜问题上存活。该单元的最后一行
选中了 6,000 词元的预算，在 240 个判定中领先其他改动两个。但
`test` 已经被读过了。在评审器早先 8 位版本的判定下，同一规则选中
逆序时，它被读过一次。评审判定每变一次就重读一遍的测试集会沦为
开发数据，所以我们不再读它：逆序就是 `test` 被读取时带着的那个
环节改动，见下一小节末尾。

## 按环节归类的失败
:label:`subsec_lm_rag_failures`

平均来看没有任何改动有帮助。也许这 21 个错误答案以不同的方式
失败，各自需要不同的修复，而对它们取平均掩盖了这一点。为了查明，
`classify_failure` 按流水线顺序向每个错误答案提出六个问题，并把
责任归于第一个丢掉答案的环节：

1. 不可回答的问题被作答了：*错误作答*。
2. 第一环节前 50 中没有相关的块：*未检索到*。
3. 相关的块在前 50 中，但不在上下文里：*排名靠后*。
4. 相关的块在上下文里，答案却弃答了：*错误弃答*。
5. 相关的块在上下文里，答案忠于段落却不正确：*被忽略*。答案没有
   超出段落，却漏掉了其中某段持有的关键事实。
6. 相关的块在上下文里，而答案不忠于段落：*无依据*。

顺序比名称更重要：第一个成立的问题决定类别，所以每个错误答案恰好
得到一个类别。名称反过来描述的是答案做了什么，而非为什么；
*被忽略* 意思是事实就在那里，却没有进入答案——这条规则能看到的
只有这么多。:numref:`fig_lm_rag_stages` 把每个类别放在它的环节
旁边。

```{.python .input #rag-failures-failures-by-stage-1}
%%tab pytorch
#@save
def classify_failure(result, item, judge_out, corpus, depth=50):
    """The stage at which an answer failed: 'correct'; an unanswerable item
    answered: 'false_answer'; an answerable one: 'not_retrieved' (no
    relevant chunk in the first-stage top depth), 'ranked_low' (one there,
    none in the context), 'false_abstain' (one in the context, yet the
    answer abstains), 'ignored' (faithful to the context, not correct) or
    'unsupported' (not faithful). 'unjudged' when the judge gave no
    verdict that the class depends on: such an answer has no class."""
    r = result._asdict() if hasattr(result, '_asdict') else result
    true = lambda v: isinstance(v, (bool, np.bool_)) and bool(v)
    given = lambda v: isinstance(v, (bool, np.bool_))
    if not given(judge_out['correct']):
        return 'unjudged'
    if true(judge_out['correct']):
        return 'correct'
    if not item['answerable']:
        return 'false_answer'
    rel = d2l.gold_chunk_ids(item, corpus)
    if not rel & set(r['context_ids']):
        return ('ranked_low' if rel & set(list(r['ranked_ids'])[:depth])
                else 'not_retrieved')
    if d2l._rag_abstained(r['answer']):
        return 'false_abstain'
    if not given(judge_out.get('faithful')):
        return 'unjudged'
    return 'ignored' if true(judge_out['faithful']) else 'unsupported'
```

每个类别都有它自己的修复（:numref:`tab_lm_rag_fixes`），它与
:numref:`sec_lm_rag` 的配置一起写入 `d2l.RAG_FIXES`，早于任何
类别被统计。

:失败类别、各自归责的环节，以及在失败被统计之前预先写下的修复。
:label:`tab_lm_rag_fixes`

| 类别 | 环节 | 事先写下的修复 |
|---|---|---|
| 未检索到 | 第一环节检索 | 为改写后的问题融合第三种排名，与 BM25 和稠密排名并列 |
| 排名靠后 | 重排、组装 | 重排前 100 并传入八个块 |
| 被忽略 | 生成 | 先引用支撑句再作答；最优段落置于两端；留出 500 个新词元 |
| 无依据 | 生成 | 按生成器的判断，丢弃所引段落不支撑的每一句话 |
| 错误作答 | 生成 | 低于在 `train` 上调好的重排器分数即弃答 |
| 错误弃答 | 生成 | 把弃答规则写在段落之后 |

为什么先把修复写下来？读完失败再选出的修复是拟合这些失败的，它
在同一批问题上的收益是乐观的，就像任何在测试数据上做出的选择。
补救办法事先固定之后，数据只决定哪个类别最大，而 notebook 按规则
执行这个决定。实验科学称之为*预注册*（pre-registration）：分析在
数据被看到之前就已写下。这是本节最难的纪律，因为它禁止了读完一个
失败后我们最想做的事——为它发明一个修复。

下一个单元统计各类别及其区间，并打印五张*失败卡片*——一个失败的
记录，连同它的问题、答案、排名与判定。评审器的三个判定沿用
:numref:`sec_lm_rag`：答案陈述了每个关键事实即为正确；段落支撑
其中的每条陈述即为忠实；它所引用的段落本身足以支撑即为有依据。
Claude Opus 5.5 也阅读了每张卡片并标注了类别，该单元把这些标注——
同样来自一个模型——与规则的类别作比较。

```{.python .input #rag-failures}
%%tab pytorch
CLASSES = ['not_retrieved', 'ranked_low', 'ignored', 'unsupported',
           'false_answer', 'false_abstain']

def classes(config, split='dev'):
    """The failure class (or 'correct') of each judged answer."""
    s = scores(config, split)
    corpus = RET[CONFIGS[config]['chunking']].corpus
    return s.assign(cls=[d2l.classify_failure(r, ITEMS[q], v, corpus, DEPTH)
                         for q, r, v in zip(s.qid, s.record, s.verdicts)])

def class_shares(cls):
    """Count, share and 95% interval of each class among cls (items
    resampled: a multinomial bootstrap)."""
    out = {}
    for c in CLASSES:
        x = (cls == c).to_numpy(float)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            r = d2l.bootstrap_ci(x) if len(x) > 1 else None
        out[c] = (int(x.sum()), x.mean() if len(x) else np.nan,
                  *(r.ci if r else (np.nan, np.nan)))
    return pd.DataFrame(out, index=['count', 'share', 'lo', 'hi']).T

def cites_relevant(row):
    """Whether an answer cites a passage that holds a gold span."""
    ctx, gold = row.record['context_ids'], d2l.gold_chunk_ids(ITEMS[row.qid],
                                                              CORPUS)
    return any(ctx[int(n) - 1] in gold for n in row.record['cited_ids']
               if 0 < int(n) <= len(ctx))  # citations count from 1

LARGEST = FIX = None
if ready('base'):
    BC = classes('base')
    fails = BC[~BC.cls.isin(['correct', 'unjudged'])]
    SH = class_shares(fails.cls)
    SH['cites a relevant passage'] = [
        sum(cites_relevant(r) for r in fails[fails.cls == c].itertuples())
        for c in CLASSES]
    n_un = (BC.cls == 'unjudged').sum()
    print(f'{len(fails)} of {len(BC) - n_un} judged base answers on dev are '
          f'not correct ({n_un} unjudged, left out)')
    print(SH.assign(count=SH['count'].astype(int), share=lambda d: d.apply(
        lambda r: f'{r.share:.2f} [{r.lo:.2f}, {r.hi:.2f}]', axis=1))
          [['count', 'share', 'cites a relevant passage']].to_string())
    LARGEST = max(CLASSES, key=lambda c: SH.loc[c, 'count'])  # ties: order
    nxt = max((c for c in CLASSES if c != LARGEST),
              key=lambda c: SH.loc[c, 'count'])
    most = SH.loc[LARGEST, 'lo'] > SH.loc[nxt, 'hi']
    FIX = f'fix-{LARGEST}'
    print(f'the largest class: {LARGEST} ({"most failures: its interval "
          "lies above the next" if most else "the intervals overlap"}, '
          f'next {nxt})\nits fix, written down before counting: '
          f'{ {k: v for k, v in CONFIGS[FIX].items() if BASE[k] != v} }')
    rng = random.Random(0)
    sample = sorted(rng.sample(list(fails.qid), min(N_CARDS, len(fails))))
    F_ = fails.set_index('qid')
    cards = [dict(
        qid=q, type=ITEMS[q]['type'], question=ITEMS[q]['question'],
        reference=ITEMS[q]['reference'], key_facts=ITEMS[q]['key_facts'],
        answer=F_.loc[q, 'answer'], ranked_ids=F_.loc[q, 'record'][
            'ranked_ids'][:10], context_ids=F_.loc[q, 'record']['context_ids'],
        relevant=sorted(d2l.gold_chunk_ids(ITEMS[q], CORPUS)),
        cited_ids=F_.loc[q, 'record']['cited_ids'],
        verdicts=F_.loc[q, 'verdicts'], rule=F_.loc[q, 'cls'], labeller=None)
        for q in sample]
    for card in cards[:5]:
        hit = bool(set(card['relevant']) & set(card['context_ids']))
        print('\n' + textwrap.fill(
            f'[{card["rule"]}] {card["qid"]} ({card["type"]}): '
            f'{card["question"]}', 96, subsequent_indent='    '))
        print(textwrap.fill(f'answer: {card["answer"][:300]}', 96,
                            initial_indent='  ', subsequent_indent='    '))
        print(f'  relevant chunk in the context: {hit}\n  verdicts: '
              f'{card["verdicts"]}')
    if 'rag-cards' in RERUN:  # the agent's labels are added before upload
        d2l.lm_save_table(ARTIFACTS['rag-cards'][1], pd.DataFrame(cards),
                          on=['qid'], key=ARTIFACTS['rag-cards'][0])
    path = d2l._rag_run_path('rag-cards', RERUN)
    labelled = [c for c in (d2l.read_jsonl(path).to_dict('records')
                            if path else []) if c.get('labeller')]
    if labelled:
        rule = dict(zip(BC.qid, BC.cls))  # by the current verdicts
        agent = pd.Series({c['qid']: c['labeller']['label']
                           for c in labelled})
        now = agent.index.map(rule)
        print(f'\nthe agent ({labelled[0]["labeller"]["model"]}) against the '
              f'rule on {len(agent)} cards: agreement '
              f'{np.mean(agent.values == now.values):.2f}')
        print(pd.crosstab(pd.Series(now, name='rule'),
                          pd.Series(agent.values, name='agent')))
        f = now != 'correct'  # the cards of failures
        a, r = agent.values[f], now.values[f]
        print(f'on the {f.sum()} failures: the agent agrees with the rule on '
              f'{(a == r).sum()},\n  calls {(a == "correct").sum()} correct '
              f'and blames another stage on '
              f'{((a != r) & (a != "correct")).sum()}')
    else:
        print('\nthe cards carry no labels of a second labeler yet')
```

21 个失败没有一个发生在第一环节检索，这正是命中率让我们预期的。
被忽略是最大的类别，8 个失败，占 0.38，但它的区间 [0.19, 0.57]
与无依据的区间——7 个失败、[0.14, 0.52]——重叠。21 个失败要分成
六类，样本太小，无法断言这两个类别谁更大。

最后一列显示了两个最大类别的共同点。8 个被忽略的答案中有 5 个
引用了含有答案的段落，7 个无依据的答案则全部如此。在这些答案里，
生成器找到了正确的段落，甚至指明了它。然后它漏掉了段落陈述的某个
关键事实，或者加上了段落不支撑的断言。

这些类别能信到什么程度？21 个失败各有一张卡片，标注器在其中的
12 张上与规则一致，占 0.57。它判定 4 个正确，把 5 个归咎于另一个
环节。这四个是标注器接受而我们的评分不接受的答案。其中三个是
评审器坚持某个关键事实，而标注器认为它已被陈述——尽管说得笨拙。
另一个里，一个不可回答的问题用 :numref:`sec_lm_rag` 的弃答语
"I cannot answer this from the provided passages" 之外的话婉拒了，
而那是我们的评分唯一算作拒答的回复。在其余五个归因中，有三个把
无依据的答案追溯到排名在上下文之外的相关块：答案之所以超出段落，
是因为它需要的段落缺失了。

规则与标注器在"答案是否错了"上的分歧，与在"错在哪里"上的分歧
一样多。两个最大的类别命运不同，这对接下来要做的事很重要。规则
即将选中的类别是被忽略，也是标注器最常确认的一类：8 个答案中
确认了 6 个。7 个无依据的答案中它只确认 2 个，把 3 个归咎于排名。

让我们回到打开 :numref:`sec_lm_rag` 的那个答案。它由一条固定的
规则选出：按问题 id 排序的第一个 `dev` 答案，其上下文含相关块、
被评审器判为不正确、且其卡片上标注器给出的类别与规则相同。既然
要求两位评分者都同意，这个例子不太可能是评审器的错误——尽管并非
绝无可能。

```{.python .input #rag-opening-item}
%%tab pytorch
# The rule: the first base dev answer (in qid order) with a relevant chunk
# in its context that the judge called incorrect, and whose failure card
# carries the same class from the second labeler as from the rule: a
# failure of the pipeline that two graders agree on, not a judge error
path = d2l._rag_run_path('rag-cards', RERUN)
LABEL = {c['qid']: c['labeller']['label'] for c in (
    d2l.read_jsonl(path).to_dict('records') if path else [])
    if c.get('labeller')}
if 'base' in S and LABEL:
    B = S['base']
    cls = [d2l.classify_failure(r, ITEMS[q], v, CORPUS, DEPTH)
           for q, r, v in zip(B.qid, B.record, B.verdicts)]
    pick = [(q, c) for q, c, h in zip(B.qid, cls, B.hit) if h == 1 and c in (
        'ignored', 'unsupported', 'false_abstain') and LABEL.get(q) == c]
    d2l.print_wrapped(f'{len(pick)} base answers qualify: ' + ', '.join(
        f'{q} ({c})' for q, c in pick), width=96)
    row = B.set_index('qid').loc[pick[0][0]]
    q, rec = ITEMS[pick[0][0]], row.record
    rel = d2l.gold_chunk_ids(q, CORPUS)
    rank = next(i for i, c in enumerate(rec['ranked_ids'], 1) if c in rel)
    wrap = lambda t: textwrap.fill(t, 96, subsequent_indent='    ')
    print('\n' + wrap(f'{q["qid"]} ({q["type"]}): {q["question"]}'))
    print(wrap(f'reference: {q["reference"]}'))
    print(wrap(f'key facts: {q["key_facts"]}'))
    print(f'first relevant chunk at rank {rank}; context:')
    for n, c in enumerate(rec['context_ids'], 1):
        print(f'  [{n}] {c.split(":")[1]}' + (' (relevant)' if c in rel
                                               else ''))
    n, c = next((n, c) for n, c in enumerate(rec['context_ids'], 1)
                if c in rel)
    last = re.split(r'(?<=[.!?])\s+', CHUNKS[c]['text'].strip())[-1]
    print(wrap(f'last sentence of [{n}]: {last}'))
    print(wrap(f'answer: {rec["answer"]}'))
    print(f'verdicts: {row.verdicts}\nclass: {pick[0][1]}, by the rule and '
          'by the second labeler')
```

作答的段落排名第一，它的最后一句——已在上文打印，并在
:numref:`sec_lm_rag` 开头被引用——正含着缺失的关键事实。答案引用
了第二、第三段，却没有提到没有任何警告给出。这段段落既不缺失，
也没有被反驳。它被忽略了。而缺失的事实正是用户最需要的那个：
没有任何东西告诉你，你的模型有一部分没有在训练。

规则选中失败最多的类别——被忽略——尽管 21 个失败不足以把它排在
无依据之上；事先定好的规则反正要做出决定，这正是它的意义。它的
修复要求生成器先引用再作答：把段落中回答问题的句子连同段落编号
抄写出来，然后才写答案。已经抄出来的事实应该更难被漏掉。修复还
把最优段落放在上下文的两端——模型读得最可靠的位置——并把新词元
的额度从 300 提到 500，因为引用在前。

这不是 `test` 被读取时所用的修复。在评审器早先的 8 位版本下，
无依据类更大，11 个失败对 10 个，所以规则选中的是无依据答案的
修复，而 `test` 被读过一次，带着那个修复和逆序。那个修复在答案
写完之后进行检查。答案被拆成句子，生成器被逐句询问它所引用的
段落是否支撑其中的每个事实，是或否读自两个标签的概率，就像重排器
读它的分数一样。被检查否决的句子被丢弃，没有引用任何东西的句子
也被丢弃，因为没有任何东西能支撑它；一个句子不剩的答案即弃答。
换用 4 位评审器后，两个类别互换了位置，只差一个失败，在 21 个
失败的噪声之内。我们不为新的选择重读 `test`。该单元只在 `dev` 上
运行被忽略答案的修复，并在 `dev` 上报告两个修复，在 `test` 上——
凡它们被读过的地方——报告早先的修复与逆序。

```{.python .input #rag-fix}
%%tab pytorch
def tune_threshold():
    """The reranker score below which the false-answer fix abstains: the
    cut that best separates train unanswerable items from as many train
    answerable ones (balanced accuracy), by the best reranker score of
    each base context."""
    un = [q for q in QA['train'] if not q['answerable']]
    an = d2l.BookQA([q for q in QA['train'] if q['answerable']],
                    'train').subset(len(un), seed=0)
    pipe = d2l.RAGPipeline(RET['sections'], None, None, k=K,  # retrieval
                           budget_tokens=BUDGET, depth=DEPTH,
                           abstain_below=0.0)
    s = np.array([p['top_score'] for p in pipe.prepare(un + list(an))])
    y = np.r_[np.ones(len(un)), np.zeros(len(an))]
    cuts = np.unique(s)
    bal = [((s[y == 1] < t).mean() + (s[y == 0] >= t).mean()) / 2
           for t in cuts]
    print(f'abstain below {cuts[np.argmax(bal)]:.3f} (train balanced '
          f'accuracy {max(bal):.2f})')
    return float(cuts[np.argmax(bal)])

def read_rule(recs):
    """The rule that test was read with (a dict), from the records of
    rag-gen-fix: the only records that carry one. None before test."""
    rules = {r for r in recs if isinstance(r, str)}
    assert len(rules) <= 1, 'test is read once'
    return json.loads(rules.pop()) if rules else None

if 'rag-gen-fix' in RERUN:
    assert FIX, 'the fix needs the judged base run (rag-judge)'
    assert BEST, 'test is read once, with the best stage: judge every stage'
    t = time.time()
    thr = tune_threshold() if LARGEST == 'false_answer' else None
    run = lambda name, items, **kw: d2l._rag_run_config(
        name, items, RET, KEEP_GEN, DEPTH, **kw)
    path = d2l.lm_registered(ARTIFACTS['rag-gen-fix'][0])
    old = d2l._rag_records([path]).to_dict('records') if path else []
    if read_rule([r.get('rule') for r in old]) is None:  # test, once
        recs = run(FIX, DEV, threshold=thr)
        base = run('base', TEST)  # the only reads of test in the chapter
        recs += base
        for name in [FIX] + ([BEST] if CONFIGS[BEST] != CONFIGS[FIX]
                             else []):
            recs += run(name, TEST, budgets=context_tokens(base) if
                        CONFIGS[name]['budget'] == 'base' else None,
                        threshold=thr if name == FIX else None)
        rule = json.dumps(dict(largest=LARGEST, fix=FIX, best=BEST,
                               threshold=thr))  # what test was read with
        recs = [dict(r, rule=rule) for r in recs]
    else:  # test was read with an earlier rule: the new fix on dev only
        old = [r for r in old if r['config'] != FIX or r['split'] != 'dev']
        recs = old + [dict(r, rule=None) for r in run(FIX, DEV,
                                                      threshold=thr)]
    d2l._rag_save_gens('rag-gen-fix', recs)
    GENS = d2l._rag_load_gens(RERUN)
    print(f'rag-gen-fix regenerated in {(time.time() - t) / 60:.1f} min, '
          f'{d2l.lm_peak()}')
RULE = read_rule(GENS.rule) if 'rule' in GENS else None
READ = []  # the configurations read on test, besides the baseline
if RULE:
    READ = [RULE['fix']] + ([RULE['best']] if RULE['best'] != RULE['fix']
                            else [])
    print(f'test was read once, with the fix {RULE["fix"]} and the stage '
          f'{RULE["best"]}' + ('' if RULE['threshold'] is None else
                              f', abstaining below a reranker score of '
                              f'{RULE["threshold"]:.3f} (tuned on train)'))
    if FIX != RULE['fix']:  # the verdicts changed after test was read
        print(f'with the verdicts as they stand now the rule picks {FIX}; '
              'it is run on dev only,\n  and test is not read again')
    if BEST != RULE['best']:  # stage deltas within noise: a tie can move
        print(f'with the verdicts as they stand now the largest dev gain is '
              f'{BEST};\n  test was read once, with {RULE["best"]}, and is '
              'not read again')
    BEST = RULE['best']  # the stage that test was read with

FIXES = [FIX] + [c for c in READ if c != FIX and CONFIGS[c] != CONFIGS[
    BEST]]  # the fix of the rule now, then the one test was read with
if FIX and ready('base', FIX):
    rows = []
    for split, arms in (('dev', FIXES + [BEST] * bool(BEST)),
                        ('test', READ)):
        for c in arms:
            if not ready('base', c, split=split):
                continue
            a, b = scores(c, split), scores('base', split)
            rows.append({'split': split, 'configuration': c,
                         'accuracy - base': paired(a, b, 'accuracy'),
                         'cite precision - base': paired(
                             a, b, 'cite_precision')})
    print(pd.DataFrame(rows).to_string(index=False))
    arms = ['base'] + [BEST] * bool(BEST) + FIXES
    print('accuracy:\n' + pd.DataFrame({split: {c: boot(
        scores(c, split).accuracy, cluster=scores(c, split).cluster)
        for c in arms if (split == 'dev' or c in ['base'] + READ)
        and ready(c, split=split)} for split in ('dev', 'test')}
                                       ).to_string())
    b = scores('base').set_index('qid')
    AFTER = {}
    for fx in FIXES:
        if not ready(fx):
            continue
        f, AFTER[fx] = scores(fx).set_index('qid'), classes(fx)
        lost = b.index[b.answerable & (b.accuracy == 1)
                       & (f.accuracy[b.index] == 0)]
        print(f'\n{fx}: {len(lost)} answerable dev questions right in base, '
              'wrong with the fix\n(by class: ' + ', '.join(
                  f'{c} {n}' for c, n in AFTER[fx].set_index('qid').cls[
                      lost].value_counts().items()) + '); the first:')
        if not len(lost):
            continue
        q = min(lost)  # the first answerable dev question the fix lost
        d2l.print_wrapped(f'{q}: {ITEMS[q]["question"]}', width=96)
        for name, sc in (('base', b), (fx, f)):
            print(textwrap.fill(f'{name}: {sc.answer[q][:300].rstrip()} ...',
                                96, initial_indent='  ',
                                subsequent_indent='    '))
    print(pd.DataFrame({'base': BC.cls.value_counts(), **{
        fx: d.cls.value_counts() for fx, d in AFTER.items()}})
          .reindex(CLASSES + ['correct', 'unjudged']).fillna(0).astype(int)
          .to_string())
```

两个修复都没有奏效。被忽略答案的修复把 `dev` 准确率从 0.91 降到
0.83，降了 0.08，区间从 $-0.14$ 到 $-0.04$，而它瞄准的类别不降
反升，从 8 个被忽略的答案涨到 17 个。抄写句子并没有让生成器说出
它需要的事实。更大的损害来自意想不到的一侧：基线对 20 个不可
回答的问题弃答 19 个，修复只弃答 7 个，错误作答从 1 个涨到 13 个。
被要求给出引用时，生成器在问题附近的段落里找到可以引用的句子并
据之作答，或者用自己的话解释段落不足，却没有使用我们的评分算作
拒答的那句弃答语。修复弄丢了 16 个基线答对的可回答问题，其中
11 个落入了被忽略类别本身。

无依据答案的修复更糟。它把 `dev` 准确率从 0.91 降到 0.77，`test`
从 0.86 降到 0.78，分别降 0.15 和 0.09，两个配对区间都不含零。
但它做到了为它设计的任务：引用精确率上升了，`dev` 上 0.02，
`test` 上 0.04，区间都在零以上。它保留的答案更好地引用了段落，
但答对的更少。它弄丢了 36 个基线答对的可回答 `dev` 问题，而它
瞄准的类别几乎没有移动，从 7 个无依据答案到 6 个。

这 36 个去了哪里？14 个变成了错误弃答：答案什么都不剩，而空答案
即弃答。21 个变成了被忽略：剩下的部分忠于段落，却缺一个关键
事实。检查只是修复的一半。另一半不加阅读地丢弃每句没有引用的
句子，因为没有段落能支撑它。那一半假设生成器会为它陈述的内容给出
引用，而我们的生成器并不总是如此。被要求引用段落时，它可能用
一句话陈述答案，在下一句引用段落。

它弄丢的第一个问题——该单元会打印——是本章引言中的 `load_array`
问题。基线的答案用三句话（一句都没有引用）说明 `is_train` 作为
`shuffle` 传入 `DataLoader`；第四句为这三句引用了段落。修复只
留下第四句："This behavior is defined in the function signature and
implementation within the provided code [1]." 它有依据，却什么也
没回答。练习 :exref:`ex_lm_rag-tolerant` 问这 36 个里有多少个是
仅仅因未引用的句子而丢失的。

两个修复都选自 `dev` 上的失败，所以 `dev` 本可能偏爱它们；它们
在 `dev` 上照样失败，而在 `test` 上被读过的那个，`test` 也同意。
我们也不去搜寻更好的修复，比如保留未引用句子的那种：靠看这些结果
找到的修复，需要一个全新的测试集才能被相信。本节的结果中，值得
记住的就是这一条。两个都说得通的修复，各自在任何失败被统计之前
写下、按规则施加，却让系统变得更糟，而它们瞄准的失败里没有任何
东西预先警告过我们。一个修复是否奏效，取决于它的机制，也取决于
它作用的那个模型的习性，只有一次运行才能把两者一起检验。

环节改动并不比噪声好。在 `test` 上，逆序把准确率改变了 +0.004，
区间从 $-0.03$ 到 +0.04；在 `dev` 上，按 4 位评审器的判定，是
$-0.008$。早先的判定把它排在环节改动第一，新的判定则把 6,000
词元预算排第一；无论哪种，`test` 都没发现任何东西。挑选近乎相等
的数字中最大者的规则，挑中的是噪声。我们不因任何其他改动重读
`test`：在 `dev` 上每改一次就重读一遍的测试集，会沦为开发数据。

图把这些结果一览无余。左边，两个修复都把失败挪进了别的类别：引用
修复挪进被忽略与错误作答，句子检查挪进被忽略与错误弃答。右边是
闭卷（不含段落的臂）、基线、逆序与两个修复在 `dev` 上的准确率与
引用精确率。叉号是只读一次的 `test`，针对基线、逆序与无依据答案
的修复：0.86、0.87 与 0.78。后两者落在各自 `dev` 区间之内，基线的
则恰好低于其自身区间，后者从 0.87 到 0.95。两批独立的 240 个问题，
其准确率仅凭噪声就能相差这么多；而与基线的差值——每个问题与自身
配对——在两个切分上一致。每个臂都与基线比较，不与其他臂比较。

```{.python .input #rag-failure-plot}
%%tab pytorch
if FIX and ready('closed', 'base', FIX):
    d2l.use_svg_display()
    steps = ['closed', 'base'] + [BEST] * bool(BEST) + FIXES
    dev = {c: scores(c) for c in steps}
    test = {c: scores(c, 'test') for c in steps[1:]  # read once, if at all
            if c in ['base'] + READ and ready(c, split='test')}
    series, waterfall, marks = {}, {}, {'test': ('x', {})}
    for name, df in [('base', BC)] + list(AFTER.items()):
        sh = class_shares(df.cls[df.cls != 'unjudged'])  # judged only
        series[name] = (sh.share, sh.lo, sh.hi)
    for m, label in (('accuracy', 'accuracy'),
                     ('cite_precision', 'citation precision')):
        est = [ci(dev[c][m], cluster=dev[c].cluster)[0] for c in steps]
        waterfall[label] = tuple(  # closed book cites nothing: no point
            [np.nan if r is None else f(r) for r in est]
            for f in (lambda r: r.mean, lambda r: r.ci[0],
                      lambda r: r.ci[1]))
        xs = [i for i, c in enumerate(steps) if c in test]
        marks['test'][1][label] = (xs, [test[steps[i]][m].mean()
                                        for i in xs])
    with d2l.plt.rc_context({'font.size': 14}):  # legible on a slide
        _, axes = d2l.plt.subplots(1, 2, figsize=(10, 4.4),
                                   layout='constrained')
        d2l.plot_intervals([c.replace('_', ' ') for c in CLASSES], series,
                           'failure class', 'share of dev questions',
                           axes=axes[0])
        axes[0].set_ylim(top=1.7 * axes[0].get_ylim()[1])  # room for
        axes[0].legend(loc='upper right')  # the legend above the bars
        d2l.plot_intervals(steps, waterfall, 'configuration', 'dev score',
                           axes=axes[1], marks=marks)
```

这些修复之外还有一大片本节没有测量的文献：从改写查询并在生成过程
中再次检索，到用强化学习学出的检索、压缩的上下文与结构化索引
（:numref:`sec_lm_encoders_fr`）。这些方法中的每一个都可以用本节
的流程来评判。

## 对检索到的文档做边缘化
:label:`subsec_lm_rag_marginal`

稠密检索器在问题与相关段落的配对上用对比损失训练
（:numref:`sec_lm_text_embeddings`）。没有人告诉它生成器能否用上
它找到的段落。仅凭答案能教会它这一点吗？我们的流水线连问都无法
问，因为它把检索当作预处理：段落被选出、拼接、阅读。让 RAG 得名
的模型 :cite:`Lewis.Perez.Piktus.ea.2020` 却把检索到的文档当作
隐藏变量，这使整个系统成为一个概率模型，其查询编码器与生成器可以
一起训练。这是我们在 RAG 两节中唯一的证明。它很短，最后一行就
回答了刚提出的问题。

设 $x$ 为问题，$y = (y_1, \ldots, y_n)$ 为答案，$z$ 为一个文档。
检索器给每个文档一个分数 $s_z$ 与概率
$p(z \mid x) = \mathrm{softmax}(\mathbf{s})_z$，生成器一次读一个
文档。*RAG-Sequence* 为整个答案抽取一个文档：

$$p_S(y \mid x) = \sum_z p(z \mid x) \prod_{t=1}^{n} p(y_t \mid x, z, y_{<t}).$$
:eqlabel:`eq_lm_rag_seq`

*RAG-Token* 可以为每个词元抽取一个新文档：

$$p_T(y \mid x) = \prod_{t=1}^{n} \sum_z p(z \mid x)\, p(y_t \mid x, z, y_{<t}).$$
:eqlabel:`eq_lm_rag_token`

RAG-Sequence 问哪个单一文档解释了答案；RAG-Token 让每个词元由
支持它的那个文档来解释。只有一个文档时两者重合。它们产生差异的
最小情形有两个文档、两个词元。设 $p(z \mid x) = (0.6, 0.4)$，
文档 1 给两个词元 0.9 与 0.2 的概率，文档 2 给 0.1 与 0.8。则

$$
\begin{aligned}
p_S &= 0.6 \cdot 0.9 \cdot 0.2 + 0.4 \cdot 0.1 \cdot 0.8 = 0.140,\\
p_T &= (0.6 \cdot 0.9 + 0.4 \cdot 0.1)(0.6 \cdot 0.2 + 0.4 \cdot 0.8) = 0.2552.
\end{aligned}
$$

每个文档支撑答案的一半，只有 RAG-Token 把两半结合起来：这就是
多段落问题的最小形式。我们的流水线同样结合段落，通过对拼接结果的
注意力，用一个长提示代替每个文档一次简短的阅读。

对整个语料库求和太大，所以求和在 $p(z \mid x)$ 最大的 $k$ 个文档
——检索集合 $\mathcal{K}$——上进行。这样会丢掉什么？记
$L_z = p(y \mid x, z)$，$p_S^{(k)}$ 为限制在 $\mathcal{K}$ 上的
和，$m_k = \sum_{z \in \mathcal{K}} p(z \mid x)$ 为检索器落在
$\mathcal{K}$ 上的概率质量。（实现通常会在 $\mathcal{K}$ 上重新
归一化 $p(z \mid x)$；练习 :exref:`ex_lm_rag-topk` 表明下面的界
仍然成立。）被丢弃的项非负，且每个 $L_z$ 至多为 $\max_z L_z$，故

$$0 \le p_S - p_S^{(k)} = \sum_{z \notin \mathcal{K}} p(z \mid x)\, L_z \le (1 - m_k) \max_z L_z.$$
:eqlabel:`eq_lm_rag_topk`

截断误差至多是检索器放在检索集合之外的概率质量，因为没有 $L_z$
超过 1。概率分布尖锐的检索器损失很小；把质量摊开的检索器可能损失
很大，无论它的排名多好。

生成器如何教检索器？我们对 :eqref:`eq_lm_rag_seq` 的对数关于一个
分数求导。

**命题。** 设 $p(z \mid x, y) = p(z \mid x) L_z / p_S(y \mid x)$
为答案已知后文档上的后验。则

$$\frac{\partial \log p_S(y \mid x)}{\partial s_z} = p(z \mid x, y) - p(z \mid x).$$
:eqlabel:`eq_lm_rag_grad`

**证明。** 写 $\log p_S = \log \sum_{z'} e^{s_{z'}} L_{z'} - \log
\sum_{z'} e^{s_{z'}}$。第一项对 $s_z$ 的导数是
$e^{s_z} L_z / \sum_{z'} e^{s_{z'}} L_{z'}$，即后验；第二项的导数
是 $e^{s_z} / \sum_{z'} e^{s_{z'}}$，即先验。$\blacksquare$

让我们读一读这个结果。既然后验是 $p(z \mid x)\, L_z / p_S$，梯度
就是 $p(z \mid x)(L_z / p_S - 1)$：当文档比各文档的平均水平——按
检索器的概率加权——更好地解释答案时，它的分数上升；解释得更差
时，分数下降。没有任何标签指明哪个文档是相关的。仅凭答案能学到
这么多，已经相当可观。但它是通过生成器的眼睛学到的。如果生成器
忽略每个文档，$L_z$ 对所有文档都相同，后验等于先验，检索器什么都
学不到。如果它忽略一个相关段落，而其他段落能很好地解释答案，被
忽略的段落就会落到平均之下，它的分数下降。所以对我们问题的回答
是有条件的"是"：检索器学到的是生成器用哪些段落，而那些并不总是
相关的段落。

这个形式是普遍的。取任何一个对潜在选择 $z$ 的边缘似然，对其对数
关于 $p(z \mid x)$ 的参数求导。结果是一个后验下的期望：
$\nabla \log p(y \mid x) = \mathbb{E}_{p(z \mid x, y)}[\nabla \log p(z \mid x)]$，
与 :numref:`sec_mdl-latent-em-elbo` 的 E 步所计算的正是同一个
后验。对 softmax 先验，它是后验减先验。该单元用 autograd 检查
梯度，检查每个 $k$ 的界，检查一个与三个文档时的两种边缘化，并
按手算检查那个例子。

```{.python .input #rag-marginal}
%%tab pytorch
g = torch.Generator().manual_seed(0)
s = torch.randn(8, dtype=torch.float64, generator=g, requires_grad=True)
L = torch.rand(8, dtype=torch.float64, generator=g)  # p(y | x, z)
prior = s.softmax(0)  # the retriever's p(z | x)
torch.log((prior * L).sum()).backward()
post = (prior * L / (prior * L).sum()).detach()
err = (s.grad - (post - prior.detach())).abs().max().item()
print(f'gradient of log p(y | x) - (posterior - prior): {err:.1e}')
assert err < 1e-12
p, gaps = (prior * L).sum().item(), []
order = prior.argsort(descending=True)
for k in range(1, 9):  # p_S^(k): the k documents of largest prior
    top = order[:k]
    gap = p - (prior[top] * L[top]).sum().item()
    bound = (1 - prior[top].sum().item()) * L.max().item()
    assert -1e-15 <= gap <= bound + 1e-15
    gaps.append((k, gap, bound))
print(pd.DataFrame(gaps, columns=['k', 'p - p_k', 'bound']).round(4)
      .to_string(index=False))
s2 = s.detach().clone().requires_grad_()
torch.log((s2.softmax(0) * 0.3).sum()).backward()  # a constant likelihood
assert s2.grad.abs().max() < 1e-15

def p_seq_tok(pz, P):
    """RAG-Sequence and RAG-Token probabilities of an answer: pz the
    retriever's probabilities (D,), P the token probabilities (D, T)."""
    return (pz * P.prod(1)).sum().item(), (pz @ P).prod().item()

P3 = torch.rand(3, 3, dtype=torch.float64, generator=g)
pz3 = torch.rand(3, dtype=torch.float64, generator=g).softmax(0)
seq, tok_ = p_seq_tok(pz3, P3)
one = p_seq_tok(torch.ones(1, dtype=torch.float64), P3[:1])
assert abs(seq - tok_) > 1e-6 and abs(one[0] - one[1]) < 1e-15
print(f'three documents, three tokens: p_S {seq:.4f}, p_T {tok_:.4f}; '
      f'one document: both {one[0]:.4f}')
pz = torch.tensor([0.6, 0.4], dtype=torch.float64)  # the case by hand
P = torch.tensor([[0.9, 0.2], [0.1, 0.8]], dtype=torch.float64)
print('two documents, two tokens:\n  p_S = 0.6 * 0.9 * 0.2 + 0.4 * 0.1 * '
      '0.8 = {:.3f}\n  p_T = (0.6 * 0.9 + 0.4 * 0.1)(0.6 * 0.2 + 0.4 * 0.8) '
      '= {:.4f}'.format(*p_seq_tok(pz, P)))
```

梯度与后验减先验相符到舍入误差，低于 $10^{-16}$；每个截断误差都
落在其界上或界内（在 $k = 5$ 处，0.028 对 0.037）；手算的情形给出
0.140 与 0.2552。

## 代价与长上下文

我们的流水线拼接而非边缘化，每个段落都添加生成器必须阅读的提示
词元。每个环节在时间上花费多少？最后一个单元报告每个配置的词元数
与每个答案的秒数，然后逐个问题给检索与重排计时。

```{.python .input #rag-cost}
%%tab pytorch
print(GENS[GENS.split == 'dev'].groupby('config', sort=False).agg(
    prompt_tokens=('n_prompt_tokens', 'mean'),
    new_tokens=('n_new_tokens', 'mean'),
    s_per_answer=('latency_s', 'mean')).round(2).to_string())
R = RET['sections']
qs = [q['question'] for q in DEV.subset(50 if GPU else 3, seed=1)]
depth = DEPTH if GPU else 5  # the CPU path reranks five chunks of one
R.search_batch(qs[:1], k=DEPTH)  # load the query encoder
t = time.time()
hits = [R.search(q, k=DEPTH) for q in qs]
t_ret = (time.time() - t) / len(qs)
pipe = d2l.RAGPipeline(R, None, None, rerank_k=depth)  # no generation
pipe._rerank(qs[:1], [[h.chunk_id for h in hits[0][:2]]])  # load it
rr = qs if GPU else qs[:1]
t = time.time()
pipe._rerank(rr, [[h.chunk_id for h in hs[:depth]] for hs in hits])
t_rr = (time.time() - t) / len(rr)
R.release()
print(f'one question at a time: retrieval {1000 * t_ret:.0f} ms '
      f'({len(qs)} questions), reranking {depth} chunks {1000 * t_rr:.0f} '
      f'ms ({len(rr)} questions)')
```

第一环节检索很便宜，每个问题约 30 毫秒。重排 50 个块则不然：
约半秒，接近生成器在基线答案上花费时间的一半。很容易忘记重排器
——一个 6 亿参数的模型——要为每个问题读 50 对问题与块。基线没有
用它，而环节实验也没有给出添加它的理由。

提示是上下文加上指令与问题，约多 240 个词元。提示词元从 1,500 到
2,100，生成时间几乎不动，每个答案约 1.1 到 1.3 秒。到 6,300 词元
时翻倍到 2.6 秒，部分原因是这样长的提示以四条而不是八条为一批
运行。带重排的改写每个答案约 1.9 秒，因为生成器先写查询，重排器
随后要读 50 个块。

剩下的是更长上下文窗口不断提出的问题。如果生成器能读 6,000 个
词元，为什么不放整章、干脆不检索？在这套问题上，三倍于基线的
上下文没有带来可测量的收益，而 :numref:`sec_lm_rag` 的 oracle
表明，只给正确的段落，生成器仍会答错约十四分之一的问题。更多的
文本治不了一个忽略自己已有的东西的生成器。:numref:`chap_lm_agents`
的智能体走第三条路，只在它们判断需要时才检索。在需要多个段落的
问题上，等代价的整章能否胜过检索，仍然悬而未决。练习
:exref:`ex_lm_rag-long-context` 搭建了这个实验。

## 小结

单一的准确率数字说不出检索增强生成器该修什么，而偏爱的修复只是
猜测；本节让测量来选择。一次只改一个环节，在同一批问题上配上
配对区间，没有任何地方带来可测量的准确率提升：正如命中占比所
预测，检索没有空间，生成器也没有因为换一种顺序或更多文本而读得
更好。固定窗口与更小的预算降低了它。按丢掉答案的第一个环节给
错误答案归类，把它们大多分在超出自己段落的答案与漏掉自己上下文
所含事实的答案之间，而 21 个失败说不出哪个类别更大。两个事先
写下的修复都降低了准确率。先引用再作答——针对被忽略类别——在
`dev` 上损失 0.08，并破坏了对不可回答问题的弃答。逐句对照它的
引用检查——针对无依据类别，也是唯一在 `test` 上被读过的修复——
在 `dev` 上损失 0.15，`test` 上损失 0.09，因为它删掉了承载答案的
句子，其中有检查从未读过的未引用句子：针对一个类别的改动可以
制造出别的类别。原始的 RAG 模型对检索到的文档做边缘化，其检索器
学到的是后验减先验：生成器使用的段落，而那些并不总是相关的段落。
长上下文中的整章能否取代检索，仍然悬而未决。

## 练习

1. **截断误差与召回率。** 从 :eqref:`eq_lm_rag_topk` 出发。
    1. 证明这个界是紧的：给出使 $p_S - p_S^{(k)} = (1 - m_k) \max_z L_z$
       成立的分数与似然。
    1. 假设每个问题恰有一个文档 $z^*$ 能回答，且检索器是校准的：
       $p(z \mid x)$ 就是 $z$ 为 $z^*$ 的概率。证明 $1 - m_k$ 在
       问题上的期望等于 $z^*$ 不在前 $k$ 中的概率，即一减
       Recall@$k$。
    1. 基线的五个块在 220 个可回答问题中的 213 个里含有相关的块，
       故 Recall@5 $\approx 0.97$。若检索器是校准的，这个界对五个
       文档上的 RAG-Sequence 许诺什么？为什么对 BM25 或稠密分数取
       softmax 很少在这个意义上校准？你会在 `train` 上如何校准它？
    1. 实现通常在 $\mathcal{K}$ 上重新归一化检索器的概率并使用
       $p_S^{(k)} / m_k$。证明误差 $p_S - p_S^{(k)} / m_k$ 可以取
       两种符号，且其绝对值满足同一个界。
   :exlabel:`ex_lm_rag-topk`

1. [extended] **长上下文对抗检索。** ●● 把整章放进提示，代替五个
   检索到的块。
    1. 先预算内存。从 Qwen3.5-9B 的配置（8 个 32 头的
       全注意力层、4 个宽度 256 的键值头、bf16）计算每个词元的
       缓存字节数与 32,000 词元时的缓存，并用 `d2l.config_memory`
       检查这样的提示能否与权重一起放进一块 24 GB 卡。与 36 层
       全都做注意力的 Qwen3-4B 比较。
    1. 对 20 个 `multihop` 的 `dev` 问题，从其金标准片段所在文档
       构建约 32,000 词元的上下文，用本书其他文档填满。与基线比较
       准确率与每个答案的秒数，配以配对区间。
    1. 谁胜出？代价多大？这么多个文档里的 20 个问题能否决出胜负？
   :exlabel:`ex_lm_rag-long-context`

1. **两种边缘化。** 使用 :eqref:`eq_lm_rag_seq`
   与 :eqref:`eq_lm_rag_token`。
    1. 证明无论文档数多少，RAG-Sequence 与 RAG-Token 对一个词元的
       答案给出相同的概率。
    1. $p_T \ge p_S$ 总成立吗？证明它，或给出一个两个文档、两个
       词元的反例。
    1. 每种边缘化偏爱哪种答案？贪心解码器能逐词元求值的是哪一种？
   :exlabel:`ex_lm_rag-marginals`

1. [code] **检查删掉了什么。** 无依据类别的修复丢弃每句没有引用的
   句子，以及被它的检查否决的每句已引用的句子。使用 `GENS` 中
   记录的答案；不需要生成，也不需要评审器。
    1. 对修复弄丢的 36 个可回答 `dev` 问题中的每一个，逐句比较
       基线的答案与修复后的答案。有多少个只丢了没有引用的句子？
    1. 哪些问题类型在基线答案中的未引用句子最多？生成器为什么会
       让陈述答案的那句话保持未引用，而引用解释它的那句？
    1. 在运行任何东西之前，先写下保留未引用句子的修复变体，并
       预测它的效果。为什么它的结果不能在 `test` 上读取？要相信
       它需要什么？
   :exlabel:`ex_lm_rag-tolerant`

1. [code] **拆开这个修复。** 为被忽略类别写下的修复——4 位评审器
   下规则选中的那个——一次改了三个设置：
   `RAG_FIXES['ignored']`。
    1. 定义三个各改其中之一的臂：只用引用提示
       （`dict(d2l.RAG_BASE, prompt='quote')`）、只用最优段落置
       两端的顺序、只留出 500 个新词元。运行之前，预测哪个带来
       损失。
    1. 在 `dev` 上生成这三个臂，用本地评审器判定，报告各自与基线
       的配对差值以及各自的失败类别。没有给评审器用的 24 GB GPU
       时，比较不可回答问题上的弃答，这不需要评审器。
    1. 与记录在 `GENS` 中的打包 `fix-ignored` 比较。三个效果加上
       等于打包的效果吗？这个答案对"把修复作为打包事先写下"
       说明了什么？为什么这些结果不能在 `test` 上读取？
   :exlabel:`ex_lm_rag-split-fix`

1. **两位评分者的失败计数。** 标注器把 21 个失败中的 4 个判为
   正确。
    1. 用 :numref:`subsec_lm_rag_failures` 中打印的规则对标注器的
       表格，把这四个答案算作正确后重新统计各类别。最大的类别会
       变吗？
    1. 用失败单元的 bootstrap，或用二项占比的正态近似，为剩余
       失败中最大类别的占比计算一个区间。现在能把类别排序了吗？
    1. 要判定这四个上哪个评分者正确需要什么？为什么再问第三个
       模型也定夺不了？
   :exlabel:`ex_lm_rag-two-graders`

1. [code] **整个片段的覆盖。** 覆盖率把块含半个金标准片段的问题
   算作已覆盖。
    1. 写一个要求整个金标准片段的 `d2l.cov_at_budget` 变体，重算
       1,000、2,000 与 3,000 词元时节块与固定窗口的覆盖率。（没有
       GPU 时，两者都用 BM25 排名。）
    1. 窗口与节块的差距会变大吗？它现在是否更接近窗口在准确率上
       的损失？
    1. 金标准片段也可能跨过节的边界。它们有多频繁？你会在分块器
       里改什么？
   :exlabel:`ex_lm_rag-whole-span`

1. [code] **更小的生成器。** 把 Qwen3.5-9B 换成同家族的
   Qwen3.5-4B，其余一切保持不变。
    1. 运行之前，预测哪个失败类别增长最多，oracle 上下文相对基线
       的收益是否变得可测量。
    1. 重新生成 `base`、`closed` 与 `oracle` 三个臂，判定它们，
       报告各类别占比及其区间，以及与更大生成器的配对差值。没有
       给评审器用的 24 GB GPU 时，比较不需要评审器的量：弃答率、
       错误弃答与引用精确率。
   :exlabel:`ex_lm_rag-smaller`

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §19.6]{.kicker}

检索增强生成的失败与修复<br>**一次只改一个环节 · 按环节归类的失败 · 事先选定的修复 · 对文档做边缘化 · 代价**
:::
:::

::: {.slide title="21 个答案错了，尽管检索为 220 中的 213 个找到了段落"}
[问题]{.kicker}

- 基线：240 个关于本书的 `dev` 问题对 0.91。
- 它在可回答问题上的 20 个错误里，15 个当时段落就在上下文中。
- 偏爱的修复：更小的块、查询改写、更多上下文。
- `dev`（240 个问题）来选择；`test`（再多 240 个）只读一次。

::: {.d2l-note .warn}
哪个修复能帮到这样的系统？我们如何得知？
:::
:::

::: {.slide title="学完本套幻灯片你将能够"}
[目标]{.kicker}

- 从命中占比预测完美检索器的收益；
- 一次只改一个环节，读懂配对区间；
- 把每个错误答案归咎于第一个丢掉它的环节；
- 检验一个事先写下的修复，仅一次；
- 推导 RAG-Sequence、RAG-Token 与检索器的梯度。

**运行示例：** 240 个 `dev` 问题；Qwen3.5-9B 作答，
Qwen3.8-27B 评审。
:::

::: {.slide title="定位失败先于修复失败"}
[本章位置]{.kicker}

::: {.cols .vc}
::: {.col}
| 乐章 | 节 |
|---|---|
| 向量 | 词嵌入 |
| | 预训练编码器 |
| | 文本嵌入 |
| 寻找 | 稀疏、稠密与近似检索 |
| 用其所寻 | 检索增强生成 |
| | **RAG 的失败与修复** |
:::

::: {.col .narrow}
- **用到：** 上一节的问题集、评审器、基线与配对区间。
- **略去：** 检索器与生成器的联合训练（有推导，未运行）；智能体
  循环内的检索。
:::
:::
:::

::: {.slide title="220 中命中 213，完美检索器也只能增加约 0.02"}
[运行前的预测]{.kicker}

$$\text{accuracy} = h\, a_1 + (1 - h)\, a_0$$

- *命中*：上下文含一个相关的块。$h$：命中占比，213/220。
- 命中上 $a_1 = 0.93$，未命中上 $a_0 = 0.29$。
- 完美检索器，$a_1$ 不变：
  $(1 - h)(a_1 - a_0) \approx 0.032 \times 0.64 \approx 0.02$。

::: {.d2l-note}
在 240 个问题能分辨的 $\pm 0.03$ 之内：检索在这里没有空间。
:::
:::

::: {.slide title="预算小时，节块比固定窗口覆盖得更多"}
[等词元下的分块]{.kicker}

| 预算 $T$，220 个问题 | 节块 | 固定 256/64 | 固定 − 节块 |
|---|---|---|---|
| 1,000 词元 | 0.91 | 0.86 | $-0.05$ [$-0.09$, $-0.01$] |
| 2,000 词元 | 0.97 | 0.95 | $-0.02$ [$-0.05$, +0.01] |
| 3,000 词元 | 0.99 | 0.97 | $-0.01$ [$-0.04$, +0.01] |

`cov@T`：取到 $T$ 个词元为止的前若干块，含半个金标准片段。

::: {.d2l-note}
在等词元而非等 $k$ 下比较分块：五个节块容纳的文本比五个窗口多。
:::
:::

::: {.slide title="没有环节改动提升准确率，两个还降低了它"}
[一次只改一个环节]{.kicker}

| 改动，240 个 `dev` 问题 | 上下文词元 | 准确率 − 基线 | 区间不含 0 |
|---|---|---|---|
| 基线：5 个节块，无重排器 | 1,700 | | |
| 固定窗口 | 1,600 | $-0.09$ | 是 |
| 改写 + 重排前 50（两处改动） | 1,700 | $-0.01$ | 否 |
| 逆序 | 1,700 | $-0.01$ | 否 |
| 预算 1,500，无五块上限 | 1,300 | $-0.06$ | 是 |
| 预算 6,000，无五块上限 | 5,800 | +0.01 | 否 |

基线排名：BM25 与稠密，按倒数排名融合。

::: {.d2l-note}
正如对检索的预测；三倍的文本也没有帮到生成器。
:::
:::

::: {.slide title="让固定窗口损失准确率的是切分，不是词元数"}
[一个对照]{.kicker}

| 臂 | 上下文词元 | 准确率 − 基线 |
|---|---|---|
| 固定窗口，取到基线的词元数为止 | 1,600 | $-0.09$ |
| 对照：窗口刚过基线的词元数 | 1,800 | $-0.05$ |

- 这些预算附近的覆盖率落后 0.02 到 0.05：至多值 0.01 到 0.03 的
  准确率。
- 覆盖率只数半个片段；窗口可能切掉关键事实。

::: {.d2l-note}
跟随文本结构的块给出更好的答案。
:::
:::

::: {.slide title="每个错误答案都归咎于第一个丢掉它的环节"}
[按环节归类的失败]{.kicker}

| 类别 | 条件，按此顺序检查 | 21 个中 | 答案引用了相关块 |
|---|---|---|---|
| 错误作答 | 不可回答，却作答了 | 1 | 0 |
| 未检索到 | 前 50 中没有相关块 | 0 | 0 |
| 排名靠后 | 在前 50 中，不在上下文中 | 5 | 0 |
| 错误弃答 | 在上下文中，答案弃答 | 0 | 0 |
| 被忽略 | 在上下文中，忠实，漏掉关键事实 | 8 | 5 |
| 无依据 | 在上下文中，不忠实 | 7 | 7 |

::: {.d2l-note}
被忽略 0.38 [0.19, 0.57]，无依据 0.33 [0.14, 0.52]：21 个失败
无法给两者排序。
:::
:::

::: {.slide title="修复在任何失败被统计之前就已写下"}
[预注册]{.kicker}

| 类别 | 它的修复 |
|---|---|
| 未检索到 | 改写的查询作为第三种排名 |
| 排名靠后 | 重排前 100，传入 8 个块 |
| 被忽略 | 先引用再作答；最优段落置两端；500 个新词元 |
| 无依据 | 丢弃其引用不支撑的句子 |
| 错误作答 | 低于在 `train` 上调好的重排器分数即弃答 |
| 错误弃答 | 弃答规则置于段落之后 |

::: {.d2l-note}
一条规则挑出最大的类别，并把最大的环节收益带到只读一次的 `test`：
在早先的 8 位评审器下，是无依据与逆序。
:::
:::

::: {.slide title="检验：dev 上最大的环节收益只有两个判定。test 会显示什么？"}
[检验]{.kicker}

在 8 位评审器的判定下，逆序在 `dev` 上以 240 个判定中的两个领先。
规则把它带到了 `test`。在 4 位评审器的判定下它是 $-0.008$，领先
的换成了 6,000 词元预算。

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** +0.004，区间 $-0.03$ 到 +0.04：又是噪声。挑近乎相等的
数字中的最大者，挑中的是噪声。
:::
:::
:::

::: {.slide title="第二标注器确认大多数被忽略的答案，很少确认无依据的"}
[第二标注器]{.kicker}

Claude Opus 5.5 为 21 个失败的卡片做了标注。

| 标注器 | 失败数 |
|---|---|
| 与规则一致 | 12 |
| 判答案正确 | 4 |
| 归咎另一个环节 | 5 |

那 4 个中：3 个是评审器坚持标注器认为已陈述的关键事实；1 个不可
回答的问题用别的话婉拒。标注器确认 8 个被忽略答案中的 6 个，
7 个无依据答案中只确认 2 个。
:::

::: {.slide title="作答段落排名第一，答案却忽略了它"}
[一个失败]{.kicker}

**问.** 保存在普通 Python 列表中的 PyTorch 模块会怎样？

- 段落 [1] 结尾："Modules in a plain list stay unregistered, without
  any warning."（普通列表中的模块不会被注册，且没有任何警告。）
- 答案引用 [2] 与 [3]，却从未说没有任何警告。

::: {.d2l-note}
既不缺失，也未被反驳。规则与标注器都说是被忽略；而缺失的事实
正是用户需要的那个。
:::
:::

::: {.slide title="两个事先选定的修复都降低了准确率"}
[先引用；逐句检查所引之句]{.kicker}

| 准确率 − 基线 | 先引用再作答（被忽略） | 句子检查（无依据） |
|---|---|---|
| `dev` | $-0.08$ [$-0.14$, $-0.04$] | $-0.15$ [$-0.19$, $-0.10$] |
| `test`，只读一次 | 未读 | $-0.09$ [$-0.14$, $-0.04$] |

- 基线：`dev` 上 0.91，`test` 上 0.86。
- 句子检查提高了引用精确率（`dev` +0.02，`test` +0.04）：它做到了
  为它设计的任务。
- `test` 只读过一次，带着早先评审器的选择；规则的新选择只在
  `dev` 上运行。
:::

::: {.slide title="每个修复都填满了它目标之外的类别"}
[失败去了哪里]{.kicker}

| `dev` 答案 | 基线 | 先引用 | 句子检查 |
|---|---|---|---|
| 正确 | 219 | 199 | 184 |
| 排名靠后 | 5 | 6 | 5 |
| 被忽略 | 8 | 17 | 31 |
| 无依据 | 7 | 5 | 6 |
| 错误作答 | 1 | 13 | 0 |
| 错误弃答 | 0 | 0 | 14 |

- 先引用：目标类别翻倍，20 个不可回答问题中有 13 个被作答了。
- 句子检查：未引用的句子未经阅读就被丢弃；空答案即弃答。

::: {.d2l-note .rule}
用模型自己的习性来检验修复的机制。绝不在同一批数据上搜寻更好的
修复。
:::
:::

::: {.slide title="在 test 上，与基线的每个差值都与 dev 一致"}
[结果一览]{.kicker}

@!rag-failure-plot

左：每个类别的 `dev` 答案占比。右：`dev` 分数与 95% 区间；叉号是
只读一次的 `test`。闭卷：没有段落。
:::

::: {.slide title="原始 RAG 把检索到的文档当作隐藏变量"}
[从流水线到模型]{.kicker}

- 我们的流水线：检索、拼接、阅读。生成器能否用上某个段落，检索器
  从未被告知。
- RAG：生成器一次读一个文档 $z$；答案的概率对各文档求和，按检索器
  的 $p(z \mid x)$ 加权。

::: {.d2l-note}
于是仅凭答案就能给检索器一个梯度。
:::
:::

::: {.slide title="检验：哪个更大，RAG-Sequence 还是 RAG-Token？"}
[两种边缘化]{.kicker}

问题 $x$，答案 $y_1 \ldots y_n$，文档 $z$，检索器概率
$p(z \mid x)$：

$$p_S = \sum_z p(z \mid x) \prod_t p(y_t \mid x, z, y_{<t})$$

$$p_T = \prod_t \sum_z p(z \mid x)\, p(y_t \mid x, z, y_{<t})$$

两个文档，$p(z \mid x) = (0.6, 0.4)$；词元概率
$(0.9, 0.2)$ 与 $(0.1, 0.8)$。

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** $p_S = 0.140$，$p_T = 0.2552$：每个文档支撑答案的一半，
只有 RAG-Token 把两半结合起来。
:::
:::
:::

::: {.slide title="只保留前 k 个文档，至多损失它们之外的质量"}
[截断]{.kicker}

$L_z = p(y \mid x, z)$；$\mathcal{K}$：$p(z \mid x)$ 最大的 $k$ 个
文档；$m_k$：它们的总概率。

$$0 \le p_S - p_S^{(k)} \le (1 - m_k) \max_z L_z$$

- 八个随机文档，$k = 5$：损失 0.028，界为 0.037。

::: {.d2l-note}
分布尖锐的检索器损失很小；把质量摊开的检索器可能损失很大，无论
排名多好。
:::
:::

::: {.slide title="检索器学到的是生成器用什么，而不是什么相关"}
[训练信号]{.kicker}

在 $p(z \mid x) = \mathrm{softmax}(\mathbf{s})_z$ 下：

$$\frac{\partial \log p_S}{\partial s_z} = \underbrace{\frac{p(z \mid x) L_z}{p_S}}_{\text{posterior}} - \underbrace{p(z \mid x)}_{\text{prior}}$$

- 若 $L_z > p_S$（平均值），分数上升；否则下降。不需要相关性
  标签。与 autograd 核对到 $10^{-16}$ 以内。

::: {.d2l-note}
生成器忽略每个文档：没有信号。忽略一个被其他段落胜过的相关
段落：那个段落被压下去。
:::
:::

::: {.slide title="第一环节检索花毫秒；重排与长提示花秒"}
[代价]{.kicker}

| 每个问题 | 提示词元 | 秒 |
|---|---|---|
| 检索 | | 0.03 |
| 重排 50 个块（基线不含） | | 0.5 |
| 闭卷 | 90 | 0.8 |
| 基线 | 1,900 | 1.2 |
| 预算 6,000 | 6,300 | 2.6 |
| 修复：逐句检查（仅作答） | 1,900 | 1.2 |

Qwen3.5-9B 在一块 RTX 4090 上，批大小 8（6,000 词元时为
4）；检索与重排逐个问题进行。
:::

::: {.slide title="检验：命中 70% 时，完美检索器能增加什么？"}
[检验]{.kicker}

另一个语料集：70% 的问题有相关块进入上下文；命中上准确率 0.9，
未命中上 0.2。

$$\text{accuracy} = h\, a_1 + (1 - h)\, a_0$$

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** $0.3 \times 0.7 = 0.21$，是我们 0.02 的十倍。在那里，
先修检索。
:::
:::
:::

::: {.slide title="回顾"}
[回顾]{.kicker}

- 220 中命中 213：约 0.02 可得；没有环节改动带来可测量的帮助。
- 固定窗口 $-0.09$，词元多于基线时仍 $-0.05$：切分损失准确率。
  预算 1,500：$-0.06$。
- 最大类别：被忽略，21 中 8，紧挨无依据 7：太少，无法排序。
- 两个事先选定的修复都失败了：先引用在 `dev` 上 $-0.08$；句子
  检查在 `dev` 上 $-0.15$、`test` 上 $-0.09$。
- 梯度 = 后验 − 先验：检索器学到的是生成器用什么。
:::

::: {.slide title="下一节：整章放进上下文，还是按需检索"}
[下一节]{.kicker}

三倍的上下文以两倍的时间一无所获。32,000 词元上下文中的整章，
能在需要多个段落的问题上胜过检索吗？智能体走第三条路：它们在
判断需要时才检索。
:::
