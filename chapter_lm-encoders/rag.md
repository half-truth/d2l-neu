# 检索增强生成
:label:`sec_lm_rag`

<!-- Judge calibration (resolved 2026-11-24, per Alex): the 4-bit judge is reported on
both sets. labels-v2 (100 Qwen3.5-9B answers, about $1.83 of OpenRouter calls) fails
the acceptance rule only through κ (3 consensus-wrong answers, all passed), and the
text reports it as measured; on the earlier set (labels-v1, its calibration half)
the judge passes the rule. Details: ch19/AUTHOR_DECISIONS.md. -->

在 :numref:`sec_lm_retrieval` 中，我们构建了一个检索器：对于关于本书的
几乎所有问题，它都能找到回答该问题的段落。然而没有人提问是为了得到一份
排序列表。显而易见的下一步，是把找到的段落交给一个语言模型并读出它的
回答。那么就让我们把检索器接到生成器 Qwen3.5-9B 上，问它：放在普通
Python 列表而不是 `nn.Sequential` 里的 PyTorch 模块会遭遇什么。回答该问题的
段落排在第一位，它的最后一句写道："Modules in a plain list stay
unregistered, without any warning."（放在普通列表里的模块不会被注册，而且
没有任何警告。）模型写了四句流畅的、关于注册的话，引用了第二和第三个
段落，却漏掉了第一个段落补充的那个事实：不会发出任何警告。段落明明就在
最前面。是模型跳过了它，还是它引用的那些段落把它引向了别处？假如该段落的
排名是第十、根本没进提示，回答可能读起来一模一样。我们如何区分这几种
情形？

这类系统称为*检索增强生成*（retrieval-augmented generation，RAG），得名于
2020 年的一篇论文，该论文将检索器的查询编码器与生成器放在一起训练
:cite:`Lewis.Perez.Piktus.ea.2020`。如今这个名字涵盖了任何检索段落并将其
放入提示的管线。这样的管线是一条环节链：先形成查询，然后检索段落、重新
排序、装入上下文，再由生成器读取。当答案出错时，任何一个环节都可能是
罪魁祸首，而每个环节需要不同的修复方法。单一的准确率数字无法说明是哪个
环节出了问题。本节与下一节的思路是：通过单独测量每个环节来定位失败。

管线本身很快就能搭起来。大部分工作——也是本节的大部分篇幅——花在了
测量工具上：答案与来源段落已知的问题，以及一个我们有理由信任的评分器。
有了这两样东西，我们便可以在两个界限之间测量一条基线：没有段落的下限，
以及只给出回答段落的上限。随后 :numref:`sec_lm_rag_fixes` 每次只改动一个
环节，并按导致失败的环节对失败归类。

```{.python .input #rag-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #rag-extras}
%%tab pytorch
import collections
import concurrent.futures
import json
import os
import pandas as pd
import random
import re
import shutil
import textwrap
import time
import transformers
import zipfile
```

接下来两个单元是准备工作，读者可以跳过。它们固定了所用的模型：
Qwen3.5-9B 负责生成，:numref:`sec_lm_retrieval` 的嵌入器与重排器负责
检索，而一个更大的 Qwen 模型——随下面的评审一同介绍——负责评分。生成并
评审每个答案需要数小时的 GPU 时间，因此答案与判定结果只记录了一次。正常
运行会回放这些记录，并现场重新生成其中少数几个作为抽查；环境变量
`D2L_RERUN` 可以重新生成全部。

```{.python .input #rag-revisions}
%%tab pytorch
# Pinned in this notebook, not in the library: adding it to the saved
# HF_REVISIONS would change the fingerprint of every chapter-18 notebook
d2l.HF_REVISIONS['Qwen/Qwen3.5-9B'] = (
    'c202236235762e1c871ad0ccb60c8ee5ba337b9a')
```

```{.python .input #rag-config}
%%tab pytorch
GEN, RERANKER = d2l.RAG_GENERATOR, d2l.RAG_RERANKER
EMB, JUDGE = d2l.DEFAULT_EMBEDDER, d2l.RAG_JUDGE_LOCAL
REV = {GEN: d2l.HF_REVISIONS[GEN],
       **{m: d2l.HF_ENCODER_REVISIONS[m] for m in (EMB, RERANKER)}}
GPU = torch.cuda.is_available()
T0 = time.time()  # a judging run stops JUDGE_MINUTES after this
ARTIFACTS, CONFIGS = d2l.RAG_ARTIFACTS, d2l.RAG_CONFIGS
QA_KEY = 'lm-book-qa-v2'  # the question set
RERUN = d2l._rag_rerun()  # D2L_RERUN, checked against the run order
assert GPU or not RERUN - {'rag-cards'}, 'answers and judgments need GPUs'
MAX_NEW = d2l.RAG_BASE['max_new_tokens']  # new tokens per answer
BATCH, DEPTH = d2l.RAG_BASE['batch'], 50  # prompts per batch; ranking kept
QUICK = False  # True: 80 stratified dev and test items (development only)
assert not (QUICK and RERUN), 'QUICK results are never saved'
N_LIVE = 8 if GPU else 2  # base answers generated again in a normal run
JUDGE_MINUTES, CHUNK = 50, 512  # a judging run's minutes; answers per save
CONCURRENCY = 8  # judge requests in flight per server (one server per GPU)
N_REPEAT = 60  # base answers judged twice
CARD_GIB = 21.5  # estimates; measured peaks add 0.4-1.5 (23.6 GiB usable)
print(pd.DataFrame({'model': [GEN, EMB, RERANKER, JUDGE['model']],
                    'revision': [REV[GEN][:12], REV[EMB][:12],
                                 REV[RERANKER][:12], JUDGE['revision'][:12]]},
                   index=['generator', 'embedder', 'reranker', 'judge']))
print(f'judge: thinking {"on" if JUDGE["thinking"] else "off"}, greedy, at '
      f'most {JUDGE["max_new_tokens"]:,} new tokens (no separate budget for '
      f'the reasoning),\n  4-bit weights (W4A16), one copy per GPU, served by '
      f'vLLM {JUDGE["vllm"]}')
print(f'GPU: {GPU}; regenerating: {", ".join(sorted(RERUN)) or "none"}')
```

## 围绕本书的问题集
:label:`subsec_lm_book_qa`

要测量一个 RAG 系统，我们需要答案已知的问题，还需要知道每个答案写在
语料库的哪个位置。对我们的语料库而言，公开基准能给出前者，却给不出
后者；而且其中任何一个基准都可能出现在我们所用的每个模型的训练数据里。
所以我们围绕本书构建一个问题集：我们了解书的内容，每个可回答的问题都有
一个黄金区间（gold span），即书中回答该问题的那段文本，且划分方式由我们
决定。构建该问题集所用的模型回复记录随数据集一并发布
（`lm-book-qa-api-cache-v1`），因此无需任何 API 调用即可核查其构建过程。
下一个单元注册这个问题集，以及本节和下一节的全部已记录产物；眼下只需
关心问题集本身。

```{.python .input #rag-data-hub}
%%tab pytorch
#@save
d2l.DATA_HUB['lm-book-qa-v1'] = (  # corpus r3.1; 5,865 train, 240 dev, 240 test
    d2l.LM_DATA_URL + 'lm-book-qa-v1.zip',
    '3b8dba5ceae43c88274e52ce6ae7525884ea4168')
d2l.DATA_HUB['lm-book-qa-api-cache-v1'] = (  # its drafts, checks, verdicts
    d2l.LM_DATA_URL + 'lm-book-qa-api-cache-v1.zip',
    '962322fd53b3573daeaa50a92d3f53f25a25572d')
d2l.DATA_HUB['lm-book-qa-v2'] = (  # v1, closed-book flag by the 27B judge
    d2l.LM_DATA_URL + 'lm-book-qa-v2.zip',
    '65a524857b50dfdffa4e75f217b5af66256bd025')
d2l.DATA_HUB['lm-rag-judge-labels-v1'] = (  # 200 pairs, frontier labels
    d2l.LM_DATA_URL + 'lm-rag-judge-labels-v1.zip',
    '2f10e6f4314644e7ebdf7ac7a8c1b3e7182f98d8')
d2l.DATA_HUB['lm-rag-gen-base-v1'] = (  # closed, base, oracle, base-repeat
    d2l.LM_DATA_URL + 'lm-rag-gen-base-v1.jsonl',
    '78065bff472577631de5d7cac287323e77427e7f')
d2l.DATA_HUB['lm-rag-gen-base-v2'] = (  # v1 with the model card's task
    d2l.LM_DATA_URL + 'lm-rag-gen-base-v2.jsonl',
    '9701221a6ec07e4c524b1ebd063af3dbdf5101f4')
d2l.DATA_HUB['lm-rag-gen-stages-v1'] = (  # the five stage changes, dev
    d2l.LM_DATA_URL + 'lm-rag-gen-stages-v1.jsonl',
    '7c08b175e12fe3138742f46e14720df1ab45e277')
d2l.DATA_HUB['lm-rag-gen-stages-v2'] = (  # v1 and the control fixed-over
    d2l.LM_DATA_URL + 'lm-rag-gen-stages-v2.jsonl',
    'bfd5ba324efcc683b06ded6d96c04b56ca806cb0')
d2l.DATA_HUB['lm-rag-gen-stages-v3'] = (  # v2 with the model card's task
    d2l.LM_DATA_URL + 'lm-rag-gen-stages-v3.jsonl',
    '350230216f0f4a43c34b55bf6af720e537392b61')
d2l.DATA_HUB['lm-rag-gen-fix-v1'] = (  # dev: fix; test: base, fix, stage
    d2l.LM_DATA_URL + 'lm-rag-gen-fix-v1.jsonl',
    'd94ed6b1f942ea5ca0df0292c5e7cc81bd834d50')
d2l.DATA_HUB['lm-rag-gen-fix-v2'] = (  # card's task: fix-unsupported
    d2l.LM_DATA_URL + 'lm-rag-gen-fix-v2.jsonl',
    '2a980b4961883ecdd3eac2a4a31b8de2d621f004')
d2l.DATA_HUB['lm-rag-gen-fix-v3'] = (  # v2 and the fix the rule picks with
    d2l.LM_DATA_URL + 'lm-rag-gen-fix-v3.jsonl',  # the 4-bit judge, dev only
    '7ffa13c3cf4b5d28a7f420c6b247dda1d176b379')
d2l.DATA_HUB['lm-rag-cards-v1'] = (  # 31 base failures, labelled by a model
    d2l.LM_DATA_URL + 'lm-rag-cards-v1.jsonl',
    'dd66f91cc44070f7e2256c63d5e5caf912c4054e')
d2l.DATA_HUB['lm-rag-cards-v2'] = (  # 26 base failures with the card's task
    d2l.LM_DATA_URL + 'lm-rag-cards-v2.jsonl',
    'ed510addb6e39fe5c54cab40a6283be4d908a80d')
d2l.DATA_HUB['lm-rag-cards-v3'] = (  # 21 base failures by the 4-bit judge
    d2l.LM_DATA_URL + 'lm-rag-cards-v3.jsonl',
    '75b61c6e9ddf0563d9f4bda766dbee22f7b9f2ab')
d2l.DATA_HUB['lm-rag-judge-v1'] = (  # verdicts on the base and stage answers
    d2l.LM_DATA_URL + 'lm-rag-judge-v1.jsonl',
    '8e128dbe149cf3f22b3d0979368c679c5d43c371')
d2l.DATA_HUB['lm-rag-judge-cache-v1'] = (  # the judge's recorded replies
    d2l.LM_DATA_URL + 'lm-rag-judge-cache-v1.zip',
    '12402e3f6d7675bcd3f2667743607677129abd4e')
d2l.DATA_HUB['lm-rag-judge-v2'] = (  # v1 and the verdicts on the fix run
    d2l.LM_DATA_URL + 'lm-rag-judge-v2.jsonl',
    '8e8ad8b9f63e000005e40f060c4e926e66c3312f')
d2l.DATA_HUB['lm-rag-judge-cache-v2'] = (  # every recorded reply
    d2l.LM_DATA_URL + 'lm-rag-judge-cache-v2.zip',
    '9b68fb8b52733e7909000165121512892f4b022c')
d2l.DATA_HUB['lm-rag-judge-v3'] = (  # v2, missing verdicts judged again
    d2l.LM_DATA_URL + 'lm-rag-judge-v3.jsonl',  # with 6,000 new tokens
    '28d257ee9b9545e7035917e6612d978faf8d259d')
d2l.DATA_HUB['lm-rag-judge-cache-v3'] = (  # v2 and those longer replies
    d2l.LM_DATA_URL + 'lm-rag-judge-cache-v3.zip',
    '8711571c3c94646d17215c522aec15d7a3cd269c')
d2l.DATA_HUB['lm-rag-judge-v4'] = (  # v3 and the verdicts on fixed-over
    d2l.LM_DATA_URL + 'lm-rag-judge-v4.jsonl',
    '0169be597e978728e6559cd191c91cb8e30281c5')
d2l.DATA_HUB['lm-rag-judge-cache-v4'] = (  # v3 and those replies
    d2l.LM_DATA_URL + 'lm-rag-judge-cache-v4.zip',
    'cf57712b285710ee87c0a7c56aab0600d13dac7a')
d2l.DATA_HUB['lm-rag-judge-v5'] = (  # card's task: base and stages
    d2l.LM_DATA_URL + 'lm-rag-judge-v5.jsonl',
    '664337072badcb67b147684cd7935c77b4169ab0')
d2l.DATA_HUB['lm-rag-judge-v6'] = (  # v5 and the verdicts on the fix run
    d2l.LM_DATA_URL + 'lm-rag-judge-v6.jsonl',
    '16fe5b4040697906e84fc99476e42c151fc93dd7')
d2l.DATA_HUB['lm-rag-judge-cache-v6'] = (  # every reply with the card's task
    d2l.LM_DATA_URL + 'lm-rag-judge-cache-v6.zip',
    '3f6a32485e092cb233ab4fc5dec761843c8ba68a')
d2l.DATA_HUB['lm-rag-judge-labels-v2'] = (  # 100 pairs of Qwen3.5-9B,
    d2l.LM_DATA_URL + 'lm-rag-judge-labels-v2.zip',  # frontier labels
    'c798cfd7faa27664a77c0ec895ec6d3ab7608166')
d2l.DATA_HUB['lm-rag-judge-v7'] = (  # the 4-bit judge, 12,000 new tokens:
    d2l.LM_DATA_URL + 'lm-rag-judge-v7.jsonl',  # every arm judged again
    '3305609e58fbce4dea8a302cb038f653d6edd503')
d2l.DATA_HUB['lm-rag-judge-cache-v7'] = (  # its replies, one file per GPU
    d2l.LM_DATA_URL + 'lm-rag-judge-cache-v7.zip',
    '09cd4f7b0e363d60528ddb0ff1bb33416fd9fb66')
d2l.DATA_HUB['lm-rag-judge-v8'] = (  # v7 and the verdicts on fix-ignored
    d2l.LM_DATA_URL + 'lm-rag-judge-v8.jsonl',
    '41b154d29b97ebc8394108fc71812f2998aa8965')
d2l.DATA_HUB['lm-rag-judge-cache-v8'] = (  # v7 and those replies
    d2l.LM_DATA_URL + 'lm-rag-judge-cache-v8.zip',
    '1894f3cced3bacc29bfe38cf45b92a3dce9eca8f')
d2l.DATA_HUB['lm-rag-judge-v1cal-v1'] = (  # the 4-bit judge on the 198
    d2l.LM_DATA_URL + 'lm-rag-judge-v1cal-v1.zip',  # labeled Qwen3-4B answers
    'dd6f34de4b95b45e43bea58a03b769a30badd6d3')
```

每个条目包含

- 一个问题与一个参考答案；
- 它的*关键事实*（key facts），即一个正确的答案必须包含的简短陈述；
- 黄金区间（gold spans），以字符范围的形式存于 :numref:`sec_lm_retrieval`
  清洗后的文档中；
- *备选区间*（alternative spans），书中同样能回答该问题的其他段落；
- 若干标志位，例如 `identifier`（问题或参考答案提到了本书代码中的某个
  函数或变量）或 `general_knowledge`（不依赖本书也能回答）。

哪些分块相关取决于语料库如何切分，因此条目存储的是区间，而
`gold_chunk_ids` 可以针对任意切分方式计算出相应的分块。

```{.python .input #rag-qa-def}
%%tab pytorch
#@save
def book_qa(split='dev', answerable=None, types=None, n=None, seed=0,
            root=os.path.join('..', 'data', 'lm')):
    """The book's question set (artifact lm-book-qa-v2), one split: a
    BookQA (a list of item dicts), optionally only answerable (or only
    unanswerable) items, only some question types, and a stratified
    sample of n items."""
    items = d2l._book_qa_read(split, root)
    if answerable is not None:
        items = [q for q in items if q['answerable'] == answerable]
    if types is not None:
        items = [q for q in items if q['type'] in types]
    qa = d2l.BookQA(items, split)
    return qa if n is None else qa.subset(n, seed)

def gold_chunk_ids(item, corpus, min_overlap=0.5, include_alt=True):
    """Ids of the chunks of corpus relevant to a question: those that
    overlap one of its gold spans (and, with include_alt, the passages
    judged to answer it as well) by at least min_overlap of the span's or
    of the chunk's characters."""
    spans = item['gold_spans'] + (item.get('alt_spans', []) if include_alt
                                  else [])
    return {i for s in spans for i in corpus.span_to_chunk_ids(
        s['doc_id'], s['char_start'], s['char_end'], min_overlap)}
```

该问题集由模型编写并核查，分四步：

1. 起草者 DeepSeek-V4.1-Flash 为每个*锚定分块*（anchor chunk，取自书中的
   一段文本）写出两个候选问题，每个候选都附有参考答案、关键事实与逐字
   证据。它来自我们的生成器与评审所在的 Qwen 家族之外。
2. 规则剔除这样的候选：其证据不是书的子串；其措辞假设了读者并不具备的
   上下文（如"在上面的段落中"）；照抄了锚定分块的一串词（否则仅凭词的
   重叠就能找到答案，使检索显得过于容易）；或者几乎重复另一个候选。
3. 核查者 Qwen3.8-27B 检验每个问题是否独立成立、其参考答案是否有据、完整
   且唯一。对相邻段落的搜索则收集了同样能回答该问题的其他段落。
4. 前沿模型 Claude Opus 5.5 在全新的上下文中验证每一个 `dev` 与 `test`
   条目。

这些条目由模型而非人工核查，这是有意的选择。模型核查快速、便宜且留有
记录，任何人都可以回放。验证器的 620 次调用花费约 \$7，包括草稿与核查在
内的整个问题集约 \$15；若由人工对照其段落核查 480 个条目，则需要很多个
小时。这些核查可能漏掉的，是模型们共有的东西。若参考答案被起草者、核查
者与验证者以同样的方式误读，它就能通过所有检查；而验证者可能读过这本
公开的书，从而接受一个凭记忆就能回答的问题。核查者还是下文所用的评审，
因此一个被它放行的错误参考答案，之后会被用来给答案评分。防范共同盲点的
手段，是与来自其他家族的模型取得一致；练习 :exref:`ex_lm_rag-hand-labels`
将人工标注与验证器的标注进行比较。

```{.python .input #rag-qa-stats}
%%tab pytorch
QA = {s: d2l.book_qa(s) for s in ('train', 'dev', 'test')}  # test: once
DEV, TEST = (QA[s].subset(80) if QUICK else QA[s] for s in ('dev', 'test'))
ITEMS = {q['qid']: q for qa in QA.values() for q in qa}
with zipfile.ZipFile(d2l.download_keyed(QA_KEY)) as z:
    MANIFEST = json.loads(z.read('manifest.json'))
VERIFIER = MANIFEST['snapshots'][MANIFEST['models']['verifier']['requested']]
assert all(q['verified_by'] == VERIFIER for s in ('dev', 'test')
           for q in QA[s]) and all(q['verified_by'] is None
                                   for q in QA['train'])
print(pd.DataFrame({s: qa.stats()['items'] for s, qa in QA.items()})
      .to_string())
served = lambda role: sorted({f'{q[role]["served"]} ({q[role]["provider"]})'
                              for qa in QA.values() for q in qa})
print(f'drafter: {served("drafter")}\nchecker: {served("checker")}\n'
      f'every dev and test item verified by {VERIFIER}')
print(pd.DataFrame({s: {
    'answerable': sum(q['answerable'] for q in qa),
    'book-specific': sum('general_knowledge' not in q['flags'] for q in qa),
    'closed-book correct (Qwen3-4B)': sum(bool(q['closed_book_correct'])
                                          for q in qa),
    'with alternative spans': sum(bool(q['alt_spans']) for q in qa),
    'identifier': sum('identifier' in q['flags'] for q in qa)}
    for s, qa in QA.items()}))
STAGE_ROWS = {'s3_reject_evidence': 'evidence not verbatim',
              's3_reject_context_phrase': 'context phrase',
              's3_reject_lexical': 'lexical copy', 's3_reject_near_duplicate':
              'near duplicate', 's4_reject': 'checker (Qwen3.8-27B)',
              's5_reject_answers_better': 'a neighbour answers better',
              's5_reject_contradicts': 'a neighbour contradicts',
              's5_reject_answered': 'unanswerable, but answered',
              's5_cross_split_alt': 'alternative in another split',
              's8_reject': 'verifier (frontier)'}
stats = MANIFEST['stats']
print(pd.DataFrame({v: stats.get(k, {}) for k, v in STAGE_ROWS.items()}).T
      .fillna(0).astype(int).loc[:, list(MANIFEST['quota'])].to_string())
print(f'alternative spans: {sum(stats["s5_alt_spans"].values())} in '
      f'{sum(stats["s5_alt_items"].values())} candidates')
print('frontier verifier against the checker, per check (dev and test pool):')
print(pd.DataFrame(MANIFEST['verifier_vs_checker']).T[['n', 'agree', 'kappa']]
      .astype(float).round(2))
spend = MANIFEST['spend_usd']  # recorded by the build, per call
print('API spend in US$ per model:\n' + pd.Series(spend['per_model']).round(2)
      .to_string() + f'\n  total {sum(spend["per_model"].values()):.2f}; '
      f'the verifier\'s check of dev and test: '
      f'{spend["per_stage"]["s8-verify"]["calls"]} calls, '
      f'{spend["per_stage"]["s8-verify"]["usd"]:.2f}')
```

在 `dev` 和 `test` 中，配额为：由单个段落即可回答的问题 120 个、要求解释
的问题 40 个，数值、代码、跨多段落（`multihop`）与不可回答的问题各
20 个。`train` 只经过了规则与核查者，并且不含备选区间——备选区间只保留
在要给答案评分的地方。`closed-book correct` 一列记录的是 Qwen3-4B（一个比
我们的生成器更小的模型）在没有段落时是否答对，评分者是下文介绍的评审；
对我们自己的生成器，这一项留待后面测量。

照抄锚定分块的词是最常见的被拒原因，比其他所有原因加起来还要常见。核查
者拒绝了 165 个不可回答候选和 133 个代码候选，却只拒绝了 146 个单段落
候选，尽管 `dev` 和 `test` 中单段落问题的数量是前两类中任何一类的六倍：
一个书里没有答案的问题，或一个关于书代码的问题，是最难写好的。
另有 42 个本意是不可回答的候选，被相邻的段落回答了。

在条目是否通过这一点上，验证者与核查者在双方都检查过的 536 个 `dev` 和
`test` 候选中的 84% 上一致。这听起来像一致，但双方都放行大多数条目，所以
它们默认就是一致的。*Cohen's κ κ* 纠正了这一点。它把观察到的一致率
$p_o$ 与两个具有相同通过率的评分者凭机会所能达到的一致率 $p_e$ 相比较：

$$\kappa = \frac{p_o - p_e}{1 - p_e}.$$

完全一致时它为 1，一致率处于机会水平时它为 0。两位各自放行约十分之九
条目、且彼此独立的评分者，会在其中 $p_e = 0.9^2 + 0.1^2 = 0.82$ 的条目上
一致。两枚各以十分之九的概率正面朝上的硬币也能做得一样好。与之相比，
84% 只是略好一点，κ 为 $(0.84 - 0.82)/0.18 \approx 0.1$；实测值为 0.12。
逐项核查表显示了极端的例子。在答案是否唯一这一点上，两者在 96% 的条目上
一致，而 κ 为 0.00：双方几乎都判定每个答案唯一，而其中一方存疑的少数条目
并不是另一方存疑的那些。因此两个模型各自拒绝的条目大多并不相同，这个
问题集很可能仍含有会被第三道检查拒绝的条目：仅验证者一人就在此前每一步
都放行之后拒绝了 67 个条目。无论在这里还是其他地方，一致率在未与纯凭机会
所能达到的比率对照之前都说明不了多少问题；我们也将以同样的标准来检验
评审我们答案的评审。

下面给出每种类型在 `dev` 中的第一个条目及其黄金区间。

```{.python .input #rag-qa-examples}
%%tab pytorch
CORPUS = d2l.book_corpus()  # structure-aware chunks of at most 512 tokens

def span_text(s, width=240):
    """The text of a span, shortened for printing."""
    text = CORPUS.docs[s['doc_id']]['text'][s['char_start']:s['char_end']]
    text = ' '.join(text.split())
    return text if len(text) <= width else text[:width] + ' ...'

for t in MANIFEST['quota']:
    q = next(q for q in QA['dev'] if q['type'] == t)
    for line in (f'[{t}] {q["qid"]}: {q["question"]}',
                 f'  reference: {q["reference"]}',
                 f'  key facts: {q["key_facts"]}',
                 *(f'  gold span in {s["doc_id"]}: {span_text(s)}'
                   for s in q['gold_spans'])):
        print(textwrap.fill(line, 96, subsequent_indent='    '))
```

这些问题会点名它们所问的对象（如"本书的 `training_memory_gib` 辅助
函数"），而且大多数离不开这本书：NVIDIA 为 RTX 5090 系统规格标称的
1000 W 并不是常识。那个不可回答的问题是一个关于注意力的、看似合理但书里
没有回答的问题。反照抄的规则比听起来要窄。它拒绝的，是重复了其段落中
连续五个词的问题，或者词汇大多与段落重合的问题；第一个条目以另一种顺序
复用了段落的词，因此通过了。我们会在测量检索时遇到这条规则的后果。

划分按文档进行，而不是按问题：如果从同一段落起草的两个问题分别落入
`train` 和 `dev`，那么在 `train` 上调优的系统就已经见过某个 `dev` 答案所在
的段落。该单元对每个条目检查：其锚定分块与区间都位于自己所属划分的文档
中，且每个锚定分块至多服务一个可回答的评估条目。

```{.python .input #rag-qa-leakage}
%%tab pytorch
split_of = CORPUS.split_of
anchor_doc = lambda cid: CORPUS[cid]['doc_id']
for s, qa in QA.items():
    for q in qa:
        docs = ({anchor_doc(a) for a in q['anchor_ids']} |
                {x['doc_id'] for x in q['gold_spans'] + q['alt_spans']})
        assert {split_of(d) for d in docs} == {s}, q['qid']
train_docs = {anchor_doc(a) for q in QA['train'] for a in q['anchor_ids']}
eval_docs = {x['doc_id'] for s in ('dev', 'test') for q in QA[s]
             for x in q['gold_spans']}
assert not train_docs & eval_docs  # no dev or test span meets a train anchor
uses = collections.Counter(a for s in ('dev', 'test') for q in QA[s]
                           if q['answerable'] for a in q['anchor_ids'])
assert max(uses.values()) == 1  # one answerable item per anchor chunk
for s in ('dev', 'test'):
    counts = collections.Counter(q['type'] for q in QA[s])
    fills = sum('type_shortfall_fill' in q['flags'] for q in QA[s])
    assert all(counts[t] == n for t, n in MANIFEST['quota'].items()) or fills
print(pd.DataFrame({s: {
    'documents': len({x['doc_id'] for q in qa for x in q['gold_spans']}),
    'anchor chunks': len({a for q in qa for a in q['anchor_ids']}),
    'shortfall fills': sum('type_shortfall_fill' in q['flags'] for q in qa)}
    for s, qa in QA.items()}))
print('every anchor and span lies in a document of its split; quotas met')
```

一个问题是否含有相关分块，取决于书是如何切分的。`gold_chunk_ids` 把一个
分块视为相关，当它与某个黄金区间或备选区间的重叠达到该区间字符数的一半
或该分块字符数的一半时——这正是 :numref:`sec_lm_retrieval` 的规则。我们需要
对两种切分方式分别计算，因为下一节会比较它们，即 :numref:`sec_lm_retrieval`
的节内分块（`sec512`：至多 512 个词元，在标题处切分），以及按 256 个词元
切出、不考虑文本内容的固定窗口——既包括不重叠的（`fix256o0`），也包括
重叠 64 个词元的（`fix256o64`），使得在某一边界被切断的句子在下一个窗口
中完整出现。

下一个单元检查每个可回答条目在各种切分方式下都有相关分块，并展示两种
切分方式切分同一黄金区间时有多么不同。

```{.python .input #rag-qa-gold}
%%tab pytorch
CHUNKINGS = {'sec512': CORPUS,
             'fix256o0': d2l.book_corpus('fixed', size=256, overlap=0),
             'fix256o64': d2l.book_corpus('fixed', size=256, overlap=64)}
FIXED = CHUNKINGS['fix256o64']
answerable = {s: [q for q in QA[s] if q['answerable']]
              for s in ('dev', 'test')}
print(pd.DataFrame({s: {tag: np.mean([bool(d2l.gold_chunk_ids(q, c))
                                      for q in qs])
                        for tag, c in CHUNKINGS.items()}
                    for s, qs in answerable.items()}).round(3))
q = next(q for q in answerable['dev'] if len(d2l.gold_chunk_ids(
    q, CORPUS, include_alt=False)) != len(d2l.gold_chunk_ids(
        q, FIXED, include_alt=False)))
print(f'\n{q["qid"]} ({q["type"]}): gold span(s) ' + ', '.join(
    f'{s["doc_id"]} [{s["char_start"]}, {s["char_end"]})'
    for s in q['gold_spans']))
for tag in ('sec512', 'fix256o64'):
    c = CHUNKINGS[tag]
    d2l.print_wrapped(f'  {tag}: ' + ', '.join(
        f'{i.split("#")[-1]} [{c[i]["char_start"]}, {c[i]["char_end"]})'
        for i in sorted(d2l.gold_chunk_ids(q, c, include_alt=False))),
        width=96)
```

正如规则所要求的，每个可回答条目在全部三种切分方式下都有相关分块。
`dev-0001`——本章引言中的 `load_array` 问题——的黄金区间落在两个节内
分块中，却落在五个重叠窗口中，因此"前五个之中含有一个相关分块"在两种
切分方式下对应的文本量相差很大。

## 管线及其测量
:label:`subsec_lm_rag_pipeline`

基于该问题集的管线有五个环节（:numref:`fig_lm_rag_stages`）。查询就是
问题本身，或它的一个改写。第一阶段检索与可选的重排来自
:numref:`sec_lm_retrieval`：BM25 与稠密排序按倒数秩融合，然后或许再由一个
交叉编码器重排。上下文组装决定哪些分块进入提示、以什么顺序、在多大的
词元预算之内；生成器则写出带编号引用的答案，或者声明无法回答。除第一个
环节外，每个环节都可以在不依赖其后环节的情况下测量；查询只有通过检索对
它的处理才能显现自己。正是这一性质让我们能够定位失败。

![检索增强生成器的五个环节，自上而下，以及对每个环节单独进行测量的量。环节下方的评审不是一个环节，而是给答案评分的工具，给出准确率与忠实度。右侧的失败类别把一个错误答案归咎于丢失它的第一个环节；它们在下一节中定义并计数。](../img/mdl-lm-encoders-rag-stages.svg)
:label:`fig_lm_rag_stages`

### 上下文组装与提示

Recall@$k$——前 $k$ 个结果中含有相关分块的问题占比——无法用来比较切分
方式，因为五个节内分块所含的文本多于五个窗口。*预算内覆盖率*（coverage
at a budget）$T$ 个词元，记作 `cov@T`，转而固定文本量：按排名顺序取分块，
直到再取一个就会超过 $T$ 个词元为止，然后问这些分块是否含有某个黄金区间
的至少一半。

`assemble_context` 以同样的方式构建真实的上下文。它会跳过一个与已选分块
的嵌入余弦相似度超过 0.95 的分块，因为近乎重复的分块只增加词元而不增加
信息。然后它按排名给分块排序：正向排列、反向排列（最好的紧挨着问题），
或者把最好的放在两端（`edges`）。最后一种排序的依据是：语言模型对长
上下文开头和结尾的利用优于其中间部分 :cite:`Liu.Lin.Hewitt.ea.2024`。

```{.python .input #rag-stage-defs}
%%tab pytorch
#@save
def cov_at_budget(ranked_chunk_ids, item, corpus, budget_tokens):
    """Whether the chunks of corpus taken in rank order until the next one
    would pass budget_tokens tokens cover at least half the characters of
    one of the item's gold spans (or alternative spans)."""
    taken, used = collections.defaultdict(list), 0
    for cid in ranked_chunk_ids:
        c = corpus[cid]
        if used + c['n_tokens'] > budget_tokens:
            break
        used += c['n_tokens']
        taken[c['doc_id']].append((c['char_start'], c['char_end']))
    for s in item['gold_spans'] + item.get('alt_spans', []):
        a, b = s['char_start'], s['char_end']
        covered = np.zeros(b - a, dtype=bool)
        for lo, hi in taken.get(s['doc_id'], ()):
            covered[max(lo, a) - a:max(min(hi, b) - a, 0)] = True
        if b > a and covered.mean() >= 0.5:
            return True
    return False

def assemble_context(hits, budget_tokens=3000, order='rank', dedup_cos=0.95,
                     embed=None, k=None):
    """The passages for the prompt: hits (chunk dicts with n_tokens, best
    first) taken in rank order, skipping a near duplicate of one already
    taken (cosine above dedup_cos between the unit vectors that embed(hits)
    returns; no check without embed), until k are taken or the next would
    pass budget_tokens; then ordered 'rank' (best first), 'reverse' (best
    last, next to the question) or 'edges' (the best at both ends, the
    weakest in the middle). Returns (passages, tokens used)."""
    if order not in ('rank', 'reverse', 'edges'):
        raise ValueError(f'unknown order {order!r}')
    hits = list(hits)
    V = (torch.as_tensor(embed(hits)).float()
         if embed is not None and hits else None)
    keep, used = [], 0
    for i, h in enumerate(hits):
        if (k is not None and len(keep) == k
                or used + h['n_tokens'] > budget_tokens):
            break
        if V is not None and keep and (V[keep] @ V[i]).max() > dedup_cos:
            continue  # a near duplicate of a passage already taken
        keep.append(i)
        used += h['n_tokens']
    out = [hits[i] for i in keep]
    if order == 'reverse':
        out = out[::-1]
    elif order == 'edges':  # ranks 1, 3, 5, ..., then ..., 4, 2
        out = out[0::2] + out[1::2][::-1]
    return out, used
```

提示是固定的。它要求从带编号的段落中给出答案——每个段落都显示在其标题
路径之下，每条陈述之后附上引用；如果段落中没有答案，则恰好回复
"I cannot answer this from the provided passages."（我无法根据所提供的段落
回答这个问题。）没有段落时，它就成了闭卷提示。下一节的环节改动只改变
上下文或查询，不动这个提示。在本小节的所有细节中，拒答句对分数的影响
最大：仅凭它就能判定每一个不可回答的问题。

```{.python .input #rag-prompt-defs}
%%tab pytorch
#@save
ABSTAIN = 'I cannot answer this from the provided passages.'

#@save
def rag_prompt(question, hits, abstain=ABSTAIN):
    """Chat messages asking for an answer from numbered passages (hits: Hit
    records or dicts with heading_path and text), each statement citing
    them as [n], or the abstention string; hits=None gives the closed-book
    prompt (no passages, no citations)."""
    if hits is None:
        system = ('You answer questions about the textbook Dive into Deep '
                  'Learning. If you do not know the answer, reply exactly: '
                  + abstain)
        user = f'Question: {question}\nAnswer in at most four sentences.'
    else:
        system = ('You answer questions about the textbook Dive into Deep '
                  'Learning using only the numbered passages. After each '
                  'statement, cite the passage numbers that support it, for '
                  'example [2]. If the passages do not contain the answer, '
                  'reply exactly: ' + abstain)
        get = lambda h, k: h[k] if isinstance(h, dict) else getattr(h, k)
        passages = '\n\n'.join(
            f'[{n}] {" > ".join(get(h, "heading_path"))}\n{get(h, "text")}'
            for n, h in enumerate(hits, start=1))
        user = (f'Passages:\n{passages}\n\nQuestion: {question}\n'
                f'Answer in at most four sentences.')
    return [{'role': 'system', 'content': system},
            {'role': 'user', 'content': user}]

def parse_citations(answer, n_chunks):
    """The passage numbers an answer cites ([1], [1][3], [1, 3]), in order
    of first mention, without numbers outside 1..n_chunks."""
    out = []
    for group in re.findall(r'\[(\d+(?:\s*,\s*\d+)*)\]', answer):
        for n in map(int, group.split(',')):
            if 1 <= n <= n_chunks and n not in out:
                out.append(n)
    return out
```

`RAGPipeline` 把各个部件拼装在一起。它之所以长，是因为它携带了下一节会
启用的每一个选项；初读只需要 `prepare` 和 `answer`。二者分三个阶段运行，
使得在嵌入器与重排器共用生成器 GPU 的同时，生成器绝不会进行生成。如果
要求改写查询，生成器会先写出改写后的查询。生成器等待时，检索器完成
搜索、重排与组装。随后检索器的模型退出 GPU，生成器以贪心方式、在左侧
填充的批大小为 8 的批次中给出答案。两个查询选项 `hyde` 与 `decompose` 在
本章从不启用，可以跳过；:numref:`sec_lm_encoders_fr` 对二者都有描述。

```{.python .input #rag-pipeline-def}
%%tab pytorch
#@save
RAGResult = collections.namedtuple('RAGResult', [
    'qid', 'question', 'query_used', 'ranked_ids', 'context_ids', 'answer',
    'cited_ids', 'abstained', 'n_prompt_tokens', 'n_new_tokens',
    'latency_s'])

#@save
class RAGPipeline:
    """Retrieval-augmented generation over the book corpus. The question,
    or a query the generator writes (rewrite='generator'), goes to the
    retriever; rewrite='fuse' adds the query's ranking to the question's
    in RRF, hyde embeds a passage the generator writes on the dense side,
    decompose fuses the rankings of up to two sub-questions. The reranker
    may reorder the first rerank_k chunks; assemble_context packs at most
    k of them (k=None: as many as fit) into budget_tokens; the generator
    answers with the fixed grounded prompt (or a variant of a
    pre-registered fix), greedily, in batches. verify drops sentences
    whose citations the generator finds unsupportive; abstain_below
    abstains when the reranker's best score for the context is lower."""
    def __init__(self, retriever, model, tokenizer, k=5, budget_tokens=3000,
                 order='rank', rewrite=None, hyde=False, decompose=False,
                 rerank_k=None, max_new_tokens=300, *, depth=50,
                 dedup_cos=0.95, prompt='fixed', verify=False,
                 abstain_below=None):
        if rewrite not in (None, 'generator', 'fuse'):
            raise ValueError(f'unknown rewrite {rewrite!r}')
        if (rerank_k or abstain_below is not None) and not retriever.reranker:
            raise ValueError('reranking needs a retriever with a reranker')
        self.retriever, self.model, self.tokenizer = (retriever, model,
                                                      tokenizer)
        self.k, self.budget_tokens, self.order = k, budget_tokens, order
        self.rewrite, self.hyde, self.decompose = rewrite, hyde, decompose
        self.rerank_k, self.max_new_tokens = rerank_k, max_new_tokens
        self.depth, self.dedup_cos, self.prompt = depth, dedup_cos, prompt
        self.verify, self.abstain_below = verify, abstain_below
        self._dense = self._pos = None

    def prepare(self, questions, budgets=None):
        """Phases 1 and 2. Per question (a string or an item dict): the
        query used, the first-stage ranking (depth chunk ids), the context
        (chunk dicts in prompt order) and its tokens, the reranker's best
        score (None without one) and whether to abstain unasked."""
        R, t0 = self.retriever, time.time()
        qs = [self._question(q) for q in questions]
        query = qs  # phase 1: the generator writes queries
        if self.rewrite:
            query = self._write([d2l._rag_rewrite_prompt(q) for q in qs], 20)
        dense = (self._write([d2l._rag_hyde_prompt(q) for q in qs], 120)
                 if self.hyde else qs)
        extra = [[r] if self.rewrite == 'fuse' else [] for r in query]
        if self.decompose:
            subs = self._write([d2l._rag_decompose_prompt(q) for q in qs], 60)
            extra = [e + [l.strip() for l in s.splitlines() if l.strip()][:2]
                     for e, s in zip(extra, subs)]
        main = query if self.rewrite == 'generator' else qs
        ids = lambda H: [[h.chunk_id for h in hs] for hs in H]
        pool = max(100, self.depth, self.rerank_k or 0)  # phase 2
        if not (self.hyde or any(extra)):  # the retriever's own fusion
            ranked = ids(R.search_batch(main, k=pool))
        else:  # BM25 of the question, dense of `dense`, more rankings: RRF
            bm = ids(R.search_batch(main, k=pool, mode='bm25'))
            de = (ids(R.search_batch(dense, k=pool, mode='dense'))
                  if R.dense else [[] for _ in qs])
            flat = [e for es in extra for e in es]
            more = iter(ids(R.search_batch(flat, k=pool)) if flat else [])
            ranked = [[i for i, _ in d2l.rrf_fuse(
                [b, d] + [next(more) for _ in es], k=R.rrf_k)][:pool]
                for b, d, es in zip(bm, de, extra)]
        cand, top = ranked, [None] * len(qs)
        if self.rerank_k:
            rr = self._rerank(qs, [r[:self.rerank_k] for r in ranked])
            cand = [[c for c, _ in r] for r in rr]
            top = [r[0][1] if r else None for r in rr]
        budgets = budgets or [self.budget_tokens] * len(qs)
        embed = self._embed if self.dedup_cos and R.dense else None
        out = []
        for j in range(len(qs)):
            ctx, used = d2l.assemble_context(
                [R.corpus[c] for c in cand[j]], budgets[j], self.order,
                self.dedup_cos, embed, self.k)
            out.append(dict(query_used=query[j], context=ctx,
                            ranked_ids=ranked[j][:self.depth],
                            n_context_tokens=used, top_score=top[j],
                            abstain=False))
        if self.abstain_below is not None:
            need = [j for j, o in enumerate(out)
                    if o['top_score'] is None and o['context']]
            rr = self._rerank([qs[j] for j in need], [
                [c['id'] for c in out[j]['context']] for j in need])
            for j, r in zip(need, rr):
                out[j]['top_score'] = r[0][1]
            for o in out:
                o['abstain'] = (o['top_score'] is not None and
                                o['top_score'] < self.abstain_below)
        for o in out:
            o['seconds'] = (time.time() - t0) / max(len(qs), 1)
        return out

    def answer(self, questions, batch_size=8, contexts=None):
        """Phase 3 after prepare (or with the contexts given; a context of
        None is the closed-book prompt): the retriever's models leave the
        GPU, then batched greedy generation. One RAGResult per question."""
        prep = self.prepare(questions) if contexts is None else contexts
        self.retriever.release()
        go = [j for j, p in enumerate(prep) if not p.get('abstain')]
        gen = dict(zip(go, self._generate(
            [d2l._rag_fix_prompt(self._question(questions[j]),
                                 prep[j]['context'], self.prompt)
             for j in go], self.max_new_tokens, batch_size) if go else []))
        answers = {j: (d2l._rag_quoted_answer(g[0]) if self.prompt == 'quote'
                       else g[0]) for j, g in gen.items()}
        if self.verify:
            answers = self._verified(answers, prep, batch_size)
        out = []
        for j, q in enumerate(questions):
            ctx = prep[j]['context'] or []
            text = answers.get(j, d2l.ABSTAIN)
            _, n_prompt, n_new, secs = gen.get(j, ('', 0, 0, 0.0))
            out.append(d2l.RAGResult(
                q.get('qid') if isinstance(q, dict) else None,
                self._question(q), prep[j].get('query_used'),
                list(prep[j].get('ranked_ids') or []),
                [c['id'] for c in ctx], text,
                d2l.parse_citations(text, len(ctx)), d2l._rag_abstained(text),
                n_prompt, n_new, round(prep[j].get('seconds', 0) + secs, 4)))
        return out

    @staticmethod
    def _question(q):
        return q['question'] if isinstance(q, dict) else q

    def _generate(self, messages, max_new_tokens, batch_size):
        """(text, prompt tokens, new tokens, seconds) per chat: greedy,
        thinking off, left padding; Transformers' generate keeps only the
        last position's logits at the prefill (logits_to_keep=1)."""
        tok, model = self.tokenizer, self.model
        texts = [tok.apply_chat_template(m, tokenize=False,
                                         add_generation_prompt=True,
                                         enable_thinking=False)
                 for m in messages]
        eos = model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
        out = []
        for b in range(0, len(texts), batch_size):
            enc = tok(texts[b:b + batch_size], return_tensors='pt',
                      padding=True, padding_side='left',
                      add_special_tokens=False).to(model.device)
            t = time.time()
            with torch.no_grad():
                ids = model.generate(
                    **enc, max_new_tokens=max_new_tokens, do_sample=False,
                    temperature=None, top_p=None, top_k=None,
                    pad_token_id=tok.pad_token_id)
            secs = (time.time() - t) / len(enc['input_ids'])
            new = ids[:, enc['input_ids'].shape[1]:].tolist()
            for row, n_prompt in zip(new, enc['attention_mask'].sum(1)):
                n = next((i + 1 for i, x in enumerate(row) if x in eos),
                         len(row))
                out.append((tok.decode(row[:n], skip_special_tokens=True)
                            .strip(), int(n_prompt), n, secs))
        return out

    def _write(self, messages, max_new_tokens):
        """The generator's short replies (queries, passages)."""
        return [t for t, *_ in self._generate(messages, max_new_tokens, 8)]

    def _rerank(self, queries, id_lists):
        """Per query, (chunk id, P(yes)) pairs of its chunks, best first."""
        R = self.retriever
        if self._dense is None:
            self._dense = dict(zip(R.corpus.ids, R.corpus.texts('dense')))
        model, tok = R._reranker()
        out = []
        for q, ids in zip(queries, id_lists):
            p = (d2l.rerank_yes_no(model, tok, q, [self._dense[i] for i in
                                                   ids],
                                   instruction=d2l.BOOK_TASK)
                 if ids else np.zeros(0))
            out.append([(ids[i], float(p[i]))
                        for i in np.argsort(-p, kind='stable')])
        return out

    def _embed(self, hits):
        """Unit vectors of chunk dicts, from the retriever's chunk vectors."""
        R = self.retriever
        if self._pos is None:
            self._pos = {c: i for i, c in enumerate(R.corpus.ids)}
        return R.chunk_vectors()[[self._pos[h['id']] for h in hits]].float(
            ).cpu()

    def _verified(self, answers, prep, batch_size):
        """answers without the sentences whose cited passages the generator
        says do not support them (P(yes) below P(no)); a sentence without
        a citation goes too, and an answer left empty abstains."""
        jobs, sents = [], {}
        for j, a in answers.items():
            ctx = prep[j]['context'] or []
            sents[j] = re.split(r'(?<=[.!?])\s+', a.strip())
            for i, s in enumerate(sents[j]):
                cited = d2l.parse_citations(s, len(ctx))
                if cited and not d2l._rag_abstained(a):
                    jobs.append((j, i, d2l._rag_verify_prompt(
                        s, [ctx[c - 1] for c in cited])))
        keep = set()
        if jobs:
            lp = d2l.label_logprobs(self.model, self.tokenizer,
                                    [m for *_, m in jobs], ['yes', 'no'],
                                    chat=True, enable_thinking=False,
                                    batch_size=batch_size)
            keep = {(j, i) for (j, i, _), l in zip(jobs, lp) if l[0] > l[1]}
        return {j: a if d2l._rag_abstained(a) else ' '.join(
            s for i, s in enumerate(sents[j]) if (j, i) in keep) or d2l.ABSTAIN
                for j, a in answers.items()}
```

### 自由文本答案的评审

自由文本形式的答案无法用字符串匹配来评分："`is_train` 被当作 `shuffle`
传入"与"只有当 `is_train` 为真时数据才被打乱"说的是同一件事，只是措辞
不同。它们需要一个会阅读的评分者。`rag_judge` 把问题、参考答案、关键
事实、各个段落以及答案引用了其中哪些段落展示给第二个模型——开启思考
模式的 Qwen3.8-27B——并要求给出判定。第一个判定是准确率所依赖的：如果一个
答案陈述了每一条关键事实、且没有任何与参考答案矛盾的内容，它就是
*正确的*（correct）。

另外两个判定追问答案从何而来，而这正是想要核查答案的用户所依赖的。
如果一个答案中的每一条事实性陈述都得到其上下文中段落的支持——无论参考
答案怎么说——它就是*忠实的*（faithful）；如果它所引用的段落本身就足以
支撑它，它就是*有依据的*（supported）。三者可以在任何方向上不一致。凭
记忆给出的答案可以正确而不忠实；忠实复述一个不完整段落的答案，可以忠实
而错误。微妙的是第三种情形：一个答案取材于段落 [1] 却只引用了 [2]，它
忠实而*无依据*（unsupported），因为依据就在上下文里，而引用却指向别处。

有些分数不需要评审。对不可回答问题的答案由字符串匹配决定：包含拒答句
的回复是正确的，无论它单独出现还是跟在一段解释之后；而不含拒答句的任何
回复，无论多么礼貌地婉拒，都算作一个答案，因而是错误的。对可回答问题
给出含拒答句的回复同样是错误的。*引用精度*（citation precision）是被引用
段落中相关段落所占的比例，*引用召回率*（citation recall）则是上下文中相关
段落被答案引用的比例。

```{.python .input #rag-judge-defs}
%%tab pytorch
#@save
def rag_judge(judge, tokenizer, item, result, context_texts, batch_size=8,
              thinking=None, max_new_tokens=None):
    """The judge's verdicts on an answer: 'correct' (every key fact stated,
    nothing contradicting the reference), 'faithful' (every statement
    supported by the passages given) and 'supported' (the cited passages
    alone support it). result is a RAGResult or a dict with answer and
    cited_ids (1-based passage numbers). An abstention (the abstention
    sentence in the answer, d2l._rag_abstained) is decided without the
    judge: it is correct exactly for an unanswerable item.
    Without passages only 'correct' is judged. item, result and
    context_texts may also be lists (a list of verdicts comes back, judged
    in batches). judge is a d2l.ChatAPI (tokenizer None; batch_size
    requests in flight; its client sets the thinking switch, records and
    replays) or a Transformers model with its tokenizer. With thinking
    (default: on for a d2l.ChatAPI, off for a model) the judge reasons
    first and its verdict is read after the reasoning; a reply cut off at
    max_new_tokens (default 3,000 with thinking, 64 without) counts as
    malformed. A verdict missing from the judge's JSON after one retry is
    None. A request that fails in transport twice (the server is down, an
    error status) is not a verdict: rag_judge raises, and a recording
    client keeps the replies that did arrive."""
    single = isinstance(item, dict)
    items, results, contexts = (([item], [result], [context_texts])
                                if single else (item, result, context_texts))
    api = hasattr(judge, 'achat')
    thinking = api if thinking is None else thinking
    max_new_tokens = max_new_tokens or (3000 if thinking else 64)
    verdicts, jobs = [], []
    for i, (q, r, ctx) in enumerate(zip(items, results, contexts)):
        r = r._asdict() if hasattr(r, '_asdict') else r
        answer, ctx = r['answer'].strip(), list(ctx or [])
        abstained = d2l._rag_abstained(answer)
        v = {'correct': None, 'faithful': None, 'supported': None}
        if abstained or not q['answerable']:
            v['correct'] = abstained and not q['answerable']
        if abstained:
            v['faithful'] = True  # an abstention states nothing
        verdicts.append(v)
        keys = [] if abstained else [
            k for k in ('correct', 'faithful', 'supported')
            if v[k] is None and (k == 'correct' or ctx)]
        if keys:
            cited = r.get('cited_ids') or []
            jobs.append((i, keys, d2l._rag_judge_messages(
                q, answer, ctx, cited)))
    failed = []
    for attempt in range(2):  # one retry, with the malformed reply shown
        if not jobs:
            break
        replies = d2l._rag_judge_replies(
            judge, tokenizer, [m for _, _, m in jobs], thinking,
            max_new_tokens, batch_size)
        retry = []
        for (i, keys, messages), reply in zip(jobs, replies):
            if isinstance(reply, BaseException):  # no reply: ask again
                if attempt == 0:
                    retry.append((i, keys, messages))
                else:
                    failed.append(reply)
                continue
            parsed = (None if reply is None else
                      d2l._rag_parse_json(reply, keys))
            if parsed is None and attempt == 0:
                retry.append((i, keys, messages + [
                    {'role': 'assistant', 'content': reply or ''},
                    {'role': 'user', 'content': d2l.RAG_JUDGE_V1['retry']}]))
            for k in keys:
                verdicts[i][k] = None if parsed is None else parsed[k]
        jobs = retry
    if failed:
        raise RuntimeError(f'{len(failed)} judge requests failed twice, '
                           f'first: {failed[0]!r}') from failed[0]
    return verdicts[0] if single else verdicts

def citation_metrics(results, items, corpus):
    """Per item, from gold ids: precision (the share of the cited passages
    that are relevant), recall (the share of the relevant passages in the
    context that are cited) and n_cited; NaN where a share has nothing to
    divide by. results are RAGResults or mappings with context_ids and
    cited_ids (1-based passage numbers)."""
    rows = []
    for r, q in zip(results, items):
        r = r._asdict() if hasattr(r, '_asdict') else r
        rel, ctx = d2l.gold_chunk_ids(q, corpus), list(r['context_ids'])
        cited = [ctx[n - 1] for n in r['cited_ids'] if 1 <= n <= len(ctx)]
        found = [c for c in ctx if c in rel]
        rows.append(dict(
            qid=q['qid'], n_cited=len(cited),
            precision=np.mean([c in rel for c in cited]) if cited else np.nan,
            recall=np.mean([c in cited for c in found]) if found else np.nan))
    return pd.DataFrame(rows)
```

## 基线答案

基线使用节内分块、混合检索、按排名取前五个分块（3000 词元之内），以及
固定的提示。我们用它以及另外三种配置回答这 240 个 `dev` 问题。我们把每
一种这样的运行称为一个*臂*（arm），这个词借自临床试验的分组。*闭卷*
（closed-book）臂不给任何段落：这是下限。*预言*（oracle）臂只给出黄金区间的
分块，如同一个完美的检索器：这是检索的上限。（不可回答的问题没有黄金
区间，因此在那里预言臂保留检索到的段落。）`base-repeat` 则在另一些批次中
以相同设置回答相同的问题，这将告诉我们单凭噪声会产生多大的差异。

生成器与评审各自需要整块的 GPU。在加载任何东西之前，我们先用
:numref:`subsec_lm_hf_memory` 的 `d2l.config_memory` 估算什么东西装得下：
生成时是 8 条 3,300 词元的提示，以及 4 条 6,300 词元的提示（约等于下一节
最大上下文的长度）；检索阶段，此时生成器在其 GPU 上空闲；以及评审。

```{.python .input #rag-memory}
%%tab pytorch
CFG = {m: transformers.AutoConfig.from_pretrained(m, revision=r)
       for m, r in [(GEN, REV[GEN]), (EMB, REV[EMB]),
                    (RERANKER, REV[RERANKER]),
                    (JUDGE['model'], JUDGE['revision'])]}
mem = lambda m, n, b, **kw: {k: v / 2**30 for k, v in d2l.config_memory(
    CFG[m], n, b, **kw).items()}
B6 = CONFIGS['budget-6000']['batch']
g8, g4 = mem(GEN, 3300, BATCH), mem(GEN, 6300, B6)
e, r = mem(EMB, 512, 16), mem(RERANKER, 1024, 16)
j = mem(JUDGE['model'], 5000, CONCURRENCY,  # judgments in flight per card,
        dtype_bytes=1, conv_bytes=2)  # keys and values in FP8
jt = getattr(CFG[JUDGE['model']], 'text_config', CFG[JUDGE['model']])
emb = 2 * jt.vocab_size * jt.hidden_size / 2**30  # input and output (Gi)
w4 = (j['params'] - emb) * (4 + 16 / 128) / 8  # GiB: 4 bits, and a bf16
# scale per 128 weights; the embeddings stay in bf16, two bytes per weight
table = pd.DataFrame({  # GiB
    f'generation, 3,300 x {BATCH}': (g8['weights'], g8['kv_cache'] +
                                     g8['recurrent_state'],
                                     g8['activations']),
    f'generation, 6,300 x {B6}': (g4['weights'], g4['kv_cache'] +
                                  g4['recurrent_state'], g4['activations']),
    'retrieval phase': (g8['weights'] + e['weights'] + r['weights'], 0.0,
                        max(e['activations'], r['activations'])),
    'judge, 4-bit weights': (w4 + 2 * emb, j['kv_cache'] +
                             j['recurrent_state'], 0.0)},
    index=['weights', 'KV and state', 'activations']).T
table['total'] = table.sum(axis=1)
table['limit'] = ['one 24 GB GPU'] * 4
print(table.to_string(float_format='{:.1f}'.format))
print(f'GiB; the judge stores four bits per weight, with a bf16 scale per '
      f'128 weights (W4A16),\nexcept its input and output embeddings, which '
      f'stay in bf16 ({2 * emb:.1f} GiB of the '
      f'{table.weights.iloc[-1]:.1f});\none copy runs on each card, and vLLM '
      f'reserves 95% of the card for weights, cache and activations')
assert table.total.iloc[:2].max() < CARD_GIB  # generation fits one card
KEEP_GEN = table.total.iloc[2] < CARD_GIB  # the generator idles on the card
print('retrieval phase: the generator stays on the card' if KEEP_GEN else
      'retrieval phase: the generator leaves the card and comes back')
```

生成器的权重占 16.7 GiB，因此它独占一块 24 GB GPU。它的缓存很小。
Qwen3.5-9B 是 :numref:`subsec_lm_hf_config` 所描述的那类混合架构：
其 32 层中只有 8 层存储键和值，其余各层携带一个固定大小的状态，因此 8 条
3,300 词元的提示合计只需 1.2 GiB 的缓存与状态。21.3 GiB 的估算没有计入
分配器的余量。完整运行中实测的峰值——这些批次为 21.7 GiB、四条长提示为
22.4 GiB——仍然装得下，所以批大小保持为 8。评审是一个 27B 模型，它能装进
一块卡，是因为其检查点中每个权重只存 4 比特，每 128 个权重配一个 bf16
缩放因子（W4A16：4 比特权重、16 比特激活），只有输入嵌入与输出矩阵仍
保留在 bf16。这两个矩阵各有一个词表那么宽，占评审 16.4 GiB 权重中的
4.7 GiB，超过四分之一。算上 8 个并发请求的缓存，估算达到 18.8 GiB。因此
每块 24 GB GPU 各持有一份副本，答案则在这些副本之间分摊。

下一个单元加载已记录的答案，并列出本节的四个臂。正常运行还会把第一条
记录批次重新生成一遍，并将管线的批量生成与 :numref:`sec_lm_d2l_checkpoint`
中朴素的解码循环 `d2l.generate` 相比较；若有差异就意味着存在填充 bug。

```{.python .input #rag-baseline}
%%tab pytorch
RET = {'sections': d2l.BookRetriever(CORPUS, reranker=RERANKER),
       'fixed': d2l.BookRetriever(FIXED, reranker=RERANKER)}
CHUNKS = {c['id']: c for R in RET.values() for c in R.corpus.chunks}
if 'rag-gen-base' in RERUN:
    d2l._rag_save_gens('rag-gen-base', d2l._rag_run_configs(
        ['closed', 'base', 'oracle', 'base-repeat'], DEV, RET, KEEP_GEN,
        DEPTH))
GENS = d2l._rag_load_gens(RERUN)  # every arm of this section and the next
ARMS = ['closed', 'base', 'oracle', 'base-repeat']  # this section's arms
G = GENS[(GENS.split == 'dev') & GENS.config.isin(ARMS)]
print(G.assign(context_tokens=[sum(CHUNKS[i]['n_tokens'] for i in c)
                               for c in G.context_ids])
      .groupby('config').agg(
          answers=('qid', 'size'), context_tokens=('context_tokens', 'mean'),
          prompt_tokens=('n_prompt_tokens', 'mean'),
          new_tokens=('n_new_tokens', 'mean')).reindex(ARMS).round(0)
      .astype(int))

LIVE = d2l.BookQA(list(DEV)[:N_LIVE], 'dev')  # the recorded run's first
live = d2l._rag_run_config('base', LIVE, RET, KEEP_GEN, DEPTH)  # batch, rerun
print(f'live generation: {d2l.lm_peak()}')
ref = GENS[GENS.config == 'base'].set_index('qid')
tok = d2l._rag_generator()[1]  # only the tokenizer: freeing frees the model

def prefix_share(a, b):
    """The share of tokens before the first difference of two texts."""
    x, y = (tok(s, add_special_tokens=False)['input_ids'] for s in (a, b))
    n = next((i for i, (u, v) in enumerate(zip(x, y)) if u != v),
             min(len(x), len(y)))
    return n / max(len(x), len(y), 1)

same = [prefix_share(r['answer'], ref.answer[r['qid']]) for r in live]
ctx = sum(r['context_ids'] == list(ref.context_ids[r['qid']]) for r in live)
print(f'{N_LIVE} base answers generated again: {ctx} with the recorded '
      f'context, {sum(s == 1 for s in same)} identical answers\n  tokens '
      f'agreeing before the first difference: {np.mean(same):.3f}')
oracle = d2l.generate(*d2l._rag_generator(), [d2l.rag_prompt(
    q['question'], [CHUNKS[i] for i in r['context_ids']])
    for q, r in zip(LIVE, live)], chat=True, enable_thinking=False,
    max_new_tokens=MAX_NEW, batch_size=BATCH)
same = [prefix_share(r['answer'], g.text.strip())
        for r, g in zip(live, oracle)]
agree = sum(s == 1 for s in same) >= N_LIVE - 1 and np.mean(same) >= 0.95
print(f'the same prompts through d2l.generate: {sum(s == 1 for s in same)} '
      f'of {N_LIVE} identical\n  tokens agreeing before the first '
      f'difference: {np.mean(same):.3f}: ' + (
          'the two loops agree' if agree else
          'a padding or logits_to_keep bug'))
assert agree, 'batched generation differs from the plain decoding loop'
d2l._rag_free_generator()  # the card goes to the retriever and the judge
```

五个节内分块约含 1,700 个词元，永远达不到预算上限，因为五个至多 512 词元
的分块至多含 2,560 个词元。约束基线上下文的是五个分块的数量限制，而不是
预算。（预算计的是语料库分词器的词元，与生成器的提示词元不同。）答案的
长度约 110 个词元。现场批次复现了已记录的答案，两个解码循环逐词元一致。

### 检查评审

从这里开始的每一个准确率都建立在模型的判定之上。我们凭什么相信它们？
我们分两步回答：先看这些判定本身，再把它们与不经评审做出的标注进行
对照。

下一个单元加载本节和下一节每个答案的已记录判定，并从评审已记录的回复中
重新评审其中十二个，这既不需要 GPU 也不需要密钥。思考模式在这里有一个
缺点：一个长篇推理的评审可能在给出判定之前就用完了词元。因此我们允许
至多 12,000 个新词元（含推理），并且在判定返回格式不合规时，把回复展示
出来再问一次。仍然没有得到判定的答案称为*未判定*（unjudged）。它被排除
在准确率与失败计数之外，而不是归咎于生成器。

```{.python .input #rag-judge}
%%tab pytorch
LABELS = d2l.api_unpack('lm-rag-judge-labels-v1')  # the judge's selection
REC_DIR = os.path.join('..', 'data', 'lm-api', 'record',
                       ARTIFACTS['rag-judge-cache'][0])
VERDICTS = ['correct', 'faithful', 'supported']
ANSWERS = {(r['config'], r['qid']): r for r in GENS.to_dict('records')}
JUDGE_ID = f'{JUDGE["model"]}@{JUDGE["revision"]}'

def passage(cid):
    c = CHUNKS[cid]
    return ' > '.join(c['heading_path']) + '\n' + c['text']

def judge_client(backend, cache, mode='replay', url='http://127.0.0.1/v1'):
    """The judge through a local vLLM server or OpenRouter (same weights,
    BF16), recording to or replaying from cache."""
    if backend == 'local':
        return d2l.rag_judge_client(url, cache=cache, mode=mode)
    with open(os.path.join(LABELS, 'listing.json')) as f:
        listing = json.load(f)
    client = d2l.openrouter_api(
        'qwen/qwen3.8-27b', 'deepinfra/bf16', listing=listing, cache=cache,
        mode=mode, cost_cap_usd=15.0, reasoning={'enabled': True})
    client.timeout = 3600.0  # a request may take minutes
    return client

def judge_records(clients, recs, concurrency, backend, first=0):
    """Judgment records of answer records (dicts). clients: one judge
    client per server; an answer goes to the server its key picks, so a
    request that repeats meets the same server and cache; concurrency:
    requests in flight per server. first: the index of clients[0]."""
    part = [int(d2l._rag_answer_key(r), 16) % len(clients) for r in recs]
    out = [None] * len(recs)

    def work(k):
        idx = [i for i, p in enumerate(part) if p == k]
        v = d2l.rag_judge(clients[k], None, [ITEMS[recs[i]['qid']]
                                             for i in idx],
                          [recs[i] for i in idx],
                          [[passage(c) for c in recs[i]['context_ids']]
                           for i in idx], batch_size=concurrency,
                          max_new_tokens=JUDGE['max_new_tokens'])
        for i, x in zip(idx, v):
            out[i] = dict(x, server=first + k)

    with concurrent.futures.ThreadPoolExecutor(len(clients)) as ex:
        list(ex.map(work, range(len(clients))))  # raises what work raised
    return [dict(config=r['config'], qid=r['qid'], concurrency=concurrency,
                 backend=backend, judge=JUDGE_ID,
                 answer_sha=d2l._rag_answer_key(r),
                 max_new_tokens=JUDGE['max_new_tokens'], **x)
            for r, x in zip(recs, out)]

def no_verdict(v, rec):
    """Whether the judge left out a verdict it was asked for on answer
    record rec (its reply cut off or malformed, twice)."""
    if d2l._rag_abstained(rec['answer']):
        return False  # decided by rule
    keys = VERDICTS if len(rec['context_ids']) else ['correct']
    return any(v[k] is None for k in keys)

JUD_FILE = d2l._rag_run_path('rag-judge', RERUN)
if 'rag-judge' in RERUN:
    d2l._rag_free_generator()
    for R in RET.values():
        R.release()
    big = sum(torch.cuda.get_device_properties(i).total_memory > 22 * 2**30
              for i in range(torch.cuda.device_count()))
    vllm = os.environ.get('D2L_VLLM') or shutil.which('vllm')
    backend = ('local' if vllm and big else 'openrouter'
               if os.environ.get('OPENROUTER_API_KEY') else None)
    assert backend, ('judging needs vLLM (D2L_VLLM) and a 24 GB GPU, or '
                     'OPENROUTER_API_KEY for the same model on OpenRouter')
    old = d2l._rag_load_judgments(JUD_FILE if os.path.exists(JUD_FILE) else
                                  d2l.lm_registered(ARTIFACTS['rag-judge'][0]))
    key = dict(zip(zip(GENS.config, GENS.qid), GENS.answer_sha))
    rule = set(zip(GENS.config[GENS.abstained], GENS.qid[GENS.abstained]))
    rows = [r for r in old.to_dict('records')  # this judge, these answers
            if r['judge'] == JUDGE_ID and
            key.get((r['config'], r['qid'])) == r.get('answer_sha')]
    print(f'{len(old) - len(rows)} verdicts of another judge or on answers '
          'no longer present')
    rows = [r for r in rows  # abstentions: decided again, by rule (no call)
            if (r['config'], r['qid']) not in rule]
    done = {(r['config'], r['qid']) for r in rows
            if r['concurrency'] == CONCURRENCY}
    todo = [r for r in GENS.to_dict('records')
            if (r['config'], r['qid']) not in done]
    os.makedirs(REC_DIR, exist_ok=True)
    servers = d2l.rag_judge_servers() if backend == 'local' else []
    try:
        with concurrent.futures.ThreadPoolExecutor(max(1, len(servers))) as ex:
            urls = (list(ex.map(lambda s: s.start(), servers)) if servers
                    else ['http://127.0.0.1/v1'])
        print(f'judge backend: {backend}, {len(urls)} server(s), ready '
              f'{(time.time() - T0) / 60:.1f} min after the start')
        clients = [judge_client(backend, os.path.join(
            REC_DIR, f'judge-{k}.jsonl'), 'record', u)
            for k, u in enumerate(urls)]
        last = 0.0  # a chunk starts only if it should end within budget
        # a request that fails twice raises: the chunks saved so far stay,
        # the recorded replies too, and the next run resumes
        while todo and time.time() - T0 + last < 60 * JUDGE_MINUTES:
            t = time.time()
            rows += judge_records(clients, todo[:CHUNK], CONCURRENCY, backend)
            todo, last = todo[CHUNK:], time.time() - t
            d2l.write_jsonl(JUD_FILE, rows)  # a stopped run resumes here
            print(f'{len(rows)} judged, {len(todo)} to go, '
                  f'{(time.time() - T0) / 60:.1f} min')
        base = sorted(r['qid'] for r in rows if r['config'] == 'base' and
                      r['concurrency'] == CONCURRENCY and
                      r['qid'].startswith('dev'))
        if (not todo and not any(r['concurrency'] != CONCURRENCY
                                 for r in rows)
                and len(base) >= N_REPEAT
                and time.time() - T0 + last < 60 * JUDGE_MINUTES):
            pick = set(random.Random('repeat|0').sample(base, N_REPEAT))
            rows += judge_records(  # one server, twice the requests in flight
                [judge_client(backend, os.path.join(
                    REC_DIR, 'judge-rep16.jsonl'), 'record', urls[0])],
                [r for r in GENS.to_dict('records') if r['config'] == 'base'
                 and r['qid'] in pick and not r['abstained']],  # by rule
                2 * CONCURRENCY, backend)
    finally:
        for server in servers:
            server.stop()
    print(f'{len(todo)} answers still to judge: run D2L_RERUN=rag-judge '
          'again' if todo else 'every answer is judged')
    d2l.lm_save_table(ARTIFACTS['rag-judge'][1], pd.DataFrame(rows),
                      on=['config', 'qid', 'concurrency'],
                      key=ARTIFACTS['rag-judge'][0])
    members = {f: open(os.path.join(REC_DIR, f), 'rb').read()
               for f in sorted(os.listdir(REC_DIR))}
    members['manifest.json'] = json.dumps(dict(
        judge=JUDGE, prompt='RAG_JUDGE_V1', backends=sorted(
            {r['backend'] for r in rows}), concurrency=CONCURRENCY,
        repeat_concurrency=2 * CONCURRENCY, n=len(rows)), indent=1).encode()
    d2l.lm_save_rerun(ARTIFACTS['rag-judge-cache'][1],
                      lambda p: d2l.lm_write_zip(p, members))
    print(f'rag-judge: {(time.time() - T0) / 60:.1f} min since the start')
JUD = d2l._rag_load_judgments(JUD_FILE)
assert (JUD.judge == JUDGE_ID).all(), 'verdicts of another judge'
judged = JUD[JUD.concurrency == CONCURRENCY].merge(  # on these answers
    GENS[['config', 'qid', 'answer_sha']], on=['config', 'qid',
                                               'answer_sha'])
cache = (REC_DIR if 'rag-judge' in RERUN else
         d2l.lm_registered(ARTIFACTS['rag-judge-cache'][0]) and
         d2l.api_unpack(ARTIFACTS['rag-judge-cache'][0]))
first = (judged[(judged.config == 'base') & ~judged.qid.map(  # judged by
    lambda q: ANSWERS['base', q]['abstained'])]  # the model, not by rule
    .sort_values('qid').head(12))
if cache and len(first):  # replayed from the cache: no server, no GPU
    again = pd.concat([pd.DataFrame(judge_records(
        [judge_client(g.backend.iloc[0], os.path.join(
            cache, f'judge-{int(k)}.jsonl'))],
        [ANSWERS[c] for c in zip(g.config, g.qid)], CONCURRENCY,
        g.backend.iloc[0], first=int(k)))
        for k, g in first.groupby('server')]).sort_values('qid')
    assert (again[VERDICTS].astype(str).values ==
            first[VERDICTS].astype(str).values).all()
    print(f'{len(first)} base judgments replayed from the judge cache: '
          'identical')
here = judged.merge(G[['config', 'qid']])  # this section's dev arms
print(pd.DataFrame({
    'answers': G.groupby('config').size(),
    'judged': here.groupby('config').size(),
    'unjudged': here.assign(none=here.correct.isna()).groupby(
        'config').none.sum()}).reindex(ARMS).fillna(0).astype(int).to_string())
print('unjudged: no verdict on correctness after the one retry (left out '
      'of accuracy)')
```

回放的判定与已记录的判定一致，且四个臂的每个答案都有判定。

评审本身是靠测量选出来的。来自其他家族的两个前沿模型——Claude Opus 5.5
与 Gemini 4 Argon——为一个更早、更小的生成器 Qwen3-4B 的 200 个答案做了
标注；九个三种规模的 Qwen 候选在开启与关闭思考两种模式下评审了同样的
答案。关闭思考时，每个候选都很宽松，放行了许多两位标注者都判错的答案。
开启思考后，评审会在判定之前逐条过一遍关键事实，这正是抓住遗漏事实的
机制；但较小的候选常常推理到回复被截断为止，与标注者的一致性也更低。200
个答案中的一半用于这次选择，另外 100 个用于检验。选出的评审当时以 8 比特
权重运行；换成 4 比特权重后，它必须再次通过这项检验。那个数据集还有
第二个缺陷：我们的生成器比 Qwen3-4B 更强，它的错误可能更隐蔽。因此，同
两位标注者还为 Qwen3.5-9B 在 `dev` 上的 100 个 base 答案做了标注，
即*校准集*（calibration set）。下一个单元在两个数据集上，把评审与每位标注
者以及二者的*共识*（consensus，即二者一致的那些答案）进行比较。就
`correct` 而言，校准集的一百个判定中有十个来自规则而非评审，因为这些答案
拒答了。

```{.python .input #rag-judge-validation}
%%tab pytorch
CAL_LABELS = d2l.api_unpack('lm-rag-judge-labels-v2')  # this generator's
V1_VERDICTS = d2l.api_unpack('lm-rag-judge-v1cal-v1')  # this judge on v1
read = lambda d, f: [json.loads(l) for l in open(os.path.join(d, f))]

def by_rule(p, v):
    """Verdicts v (dict) with correct decided by rule as rag_judge does:
    an abstention is correct exactly for an unanswerable question, and an
    answer to an unanswerable question is wrong."""
    v = dict(v)
    if d2l._rag_abstained(p['answer']):
        v.update(correct=not ITEMS[p['qid']]['answerable'], faithful=True)
    elif not ITEMS[p['qid']]['answerable']:
        v['correct'] = False
    return v

def kappa(a, b):
    """Cohen's kappa of two 0/1 arrays."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return ((a == b).mean() - pe) / (1 - pe) if pe < 1 else 1.0

def agreement(a, b, n_boot=2000, seed=0):
    """Agreement and kappa with 95% intervals, pairs resampled."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    boot = [(a[i] == b[i]).mean() for i in rng.integers(0, len(a), (
        n_boot, len(a)))]
    rng = np.random.default_rng(seed)
    kb = [kappa(a[i], b[i]) for i in rng.integers(0, len(a), (
        n_boot, len(a)))]
    q = lambda x: np.quantile(x, [0.025, 0.975])
    return ((a == b).mean(), *q(boot)), (kappa(a, b), *q(kb))

def calibrate(cal, v, lab, name):
    """Print the judge's agreement with each labeler and their consensus,
    the labelers' with each other and the rule's decision on acceptance;
    cal: the labeled answers, v: the judge's verdicts on them (dicts),
    lab: qid -> labels."""
    rows = []
    for k in ('correct', 'faithful'):
        for who, field in (('frontier', f'{k}_frontier'),
                           ('second', f'{k}_second'), ('consensus', k)):
            keep = [(x[k], lab[p['qid']][field]) for p, x in zip(cal, v)
                    if None not in (x[k], lab[p['qid']][field])]
            (acc, alo, ahi), (kap, klo, khi) = agreement(*zip(*keep))
            rows.append({'verdict': k, 'against': who, 'pairs': len(keep),
                         'agreement': f'{acc:.2f} [{alo:.2f}, {ahi:.2f}]',
                         'kappa': f'{kap:.2f} [{klo:.2f}, {khi:.2f}]'})
    print(f'{name}:\n' + pd.DataFrame(rows).to_string(index=False))
    for k in ('correct', 'faithful'):
        pairs = [(lab[p['qid']][f'{k}_frontier'],
                  lab[p['qid']][f'{k}_second']) for p in cal]
        print(f'the two labelers on {k}: kappa '
              f'{kappa(*zip(*[t for t in pairs if None not in t])):.2f}')
    wrong = [x['correct'] for p, x in zip(cal, v)
             if lab[p['qid']]['correct'] is False]  # both labelers: wrong
    print(f'the judge passes {sum(w is True for w in wrong)} of the '
          f'{len(wrong)} answers both labelers call wrong')
    for k in ('correct', 'faithful'):  # the rule, written down beforehand
        (acc, _, _), (_, klo, _) = agreement(*zip(*[
            (x[k], lab[p['qid']][k]) for p, x in zip(cal, v)
            if None not in (x[k], lab[p['qid']][k])]))
        print(f'judge against the consensus on {k}: agreement {acc:.2f}, '
              f'kappa interval from {klo:.2f}:\n  ' + (
                  'accepted (agreement >= 0.8, kappa interval above 0.4)'
                  if acc >= 0.8 and klo > 0.4 else 'not accepted: claims '
                  'that rest on it carry the agreement'))

cal = read(CAL_LABELS, 'pairs.jsonl')  # base answers on dev, as recorded
lab = {r['qid']: r for r in read(CAL_LABELS, 'dev_judge_labels.jsonl')}
jb = judged[judged.config == 'base'].set_index('qid')
assert all(jb.answer_sha[p['qid']] == d2l._rag_answer_key(p)
           for p in cal), 'labels on other answers than the judged ones'
v = [{k: None if (x := jb.loc[p['qid'], k]) is None else bool(x)
      for k in VERDICTS} for p in cal]  # Python bools
graded = [not d2l._rag_abstained(p['answer']) for p in cal]
unans = [not ITEMS[p['qid']]['answerable'] for p in cal]
print(f'{len(cal)} calibration answers of {GEN}, base on dev; '
      f'{sum(not g or u for g, u in zip(graded, unans))} are decided by '
      f'rule on correct\n  ({len(cal) - sum(graded)} abstain, '
      f'{sum(g and u for g, u in zip(graded, unans))} answer an '
      'unanswerable question); unjudged (left out): '
      f'{sum(x["correct"] is None for x in v)}')
calibrate(cal, v, lab, 'this generator\'s answers (labels-v2)')

# The earlier set: 100 answers of Qwen3-4B, the half of labels-v1 that
# did not serve the judge's selection, judged by this judge
old_cal = [p for p in read(LABELS, 'pairs.jsonl') if p['set'] ==
           'calibration']
v1 = {r['qid']: r for r in read(V1_VERDICTS, 'verdicts.jsonl')}
assert {r['judge'] for r in v1.values()} == {JUDGE_ID}
old_cal = [p for p in old_cal if p['qid'] in v1]  # those it was asked
lab1 = {r['qid']: r for r in read(LABELS, 'dev_judge_labels.jsonl')}
print()
calibrate(old_cal, [by_rule(p, {k: v1[p['qid']][k] for k in VERDICTS})
                    for p in old_cal], lab1,
          f'the earlier set: {len(old_cal)} answers of Qwen3-4B (labels-v1)')
old = next(c for c in json.load(open(os.path.join(
    LABELS, 'candidates', 'table.json'))) if c['name'] == 'qwen35-4b-off')
oc = old['calibration']['correct']
print(f'the old judge (Qwen3.5-4B, thinking off) there on correct: '
      f'agreement {oc["acc"]:.2f}, kappa {oc["kappa"]:.2f} '
      f'[{oc["k_lo"]:.2f}, {oc["k_hi"]:.2f}];\n  it passes '
      f'{old["calibration"]["false_correct"][0]} of the '
      f'{old["calibration"]["false_correct"][1]} answers the labelers call '
      'wrong')
if len(JUD) and 2 * CONCURRENCY in JUD.concurrency.values:
    J = JUD[JUD.config == 'base']
    n16 = (J.concurrency == 2 * CONCURRENCY).sum()
    both = J.groupby('qid').filter(lambda g: g.concurrency.nunique() == 2)
    changed = both.groupby('qid').apply(lambda g: (g[VERDICTS].astype(
        str).nunique() > 1).any(), include_groups=False)
    print(f'judged again on one server at concurrency {2 * CONCURRENCY} '
          f'(first run {CONCURRENCY} per server):\n  {changed.sum()} of '
          f'{len(changed)} answers changed a verdict (of {N_REPEAT} drawn, '
          f'{N_REPEAT - n16} abstentions are decided by rule)')
```

我们接受这样的评审：它与共识的一致率至少为 0.8，且其 κ 区间始终高于
0.4——远高于机会水平。在较早的那个数据集上，评审轻松通过。它与共识在
97% 的 `correct` 判定和 94% 的 `faithful` 判定上一致，κ 分别为 0.91 和
0.80，并且两位标注者都判错的 21 个答案它一个也没有放行。这些数字有些
讨巧，因为共识排除了标注者意见相左的那些难题。公平的比较是与每位标注者
单独比。在那里，评审在 `correct` 上达到 κ 0.89 和 0.77，而两位标注者彼此
之间达到 0.81：评审的可靠程度与第三位标注者相当。被它替换掉的评审——一
个关闭思考的 4B 模型——放行了那 21 个错误答案中的 14 个，这正是这次选择
要剔除的宽松。

在我们自己生成器的答案上，同一条规则却拒绝了评审，而 κ 几乎无法解释
原因。评审与共识在 97% 的 `correct` 判定和 98% 的 `faithful` 判定上一致，
但 `correct` 上的 κ 为 0.00，区间从 0.00 到 1.00。这就是我们在核查者与
验证者那里遇到过的效应：Qwen3.5-9B 答得很好，在标注者达成一致的 93 个
答案中，他们只判错 3 个。错误答案如此之少，以至于几乎全部一致率都是仅凭
比例就能预测的那部分，而区间则表明 κ 可以是任何值。不过这 3 个答案确实
告诉我们一些事情。每个都遗漏了一条关键事实，而评审放行了全部三个：它对
遗漏事实很宽松，而这正是生成器最常见的错误。两位标注者彼此的一致性低于
较早的数据集，`correct` 上 κ 为 0.47，`faithful` 上为 0.64。正如规则所
规定的，依赖评审得出的结论携带的是它的一致率而不是 κ。这种宽松还定下了
一个方向：在这些答案上，评审偏向于放行，因此它报告的准确率如果说有偏差，
只会偏高。最后一个任何基于这些标注的校准都无法消除的局限：标注来自
模型，而不是人。

给想重新生成这些判定的读者一个实操说明。这需要 vLLM——一个在 GPU 上对
大量请求做批处理的推理服务器——在这里，即每块 24 GB GPU 上放一份评审的
4 比特权重副本。vLLM 锁定自己的 PyTorch，因此它住在一个独立的环境里
（`uv venv`，然后 `uv pip install vllm==0.33.0`），变量 `D2L_VLLM` 指向其中
的 `vllm` 可执行文件。没有这样的 GPU 时，可以在 OpenRouter 上调用 bf16 的
同一个模型，每 1,000 次评审约 \$3。但其他权重会对某些答案给出不同的
判定：在 Qwen3-4B 的 198 个已标注答案上，评审的 8 比特与 4 比特构建在
`correct` 上对约十五分之一的答案意见不一。

### 基线报告

在平均值之前，先看一个答案。本章开头曾问：本书的旧辅助函数 `load_array`
如何决定是否打乱它的数据，而 :numref:`sec_lm_retrieval` 的检索器把回答这个
问题的段落排在第一位。下一个单元打印生成器对这个问题在没有段落时、以及
在基线的五个段落下的回答，并附上评审的判定。

```{.python .input #rag-load-array}
%%tab pytorch
# The question of the chapter's introduction, about load_array (dev-0001),
# answered without passages and by the baseline, with the judge's verdicts
item = ITEMS['dev-0001']
wrap = lambda t, first='': textwrap.fill(t, 96, initial_indent=first,
                                         subsequent_indent='    ')
print(wrap(f'question: {item["question"]}'))
print(wrap(f'reference: {item["reference"]}'))
for c in ('closed', 'base'):
    rec = ANSWERS[c, item['qid']]
    jv = judged[(judged.config == c) & (judged.qid == item['qid'])]
    verdicts = ', '.join(f'{k} {jv[k].iloc[0]}' for k in VERDICTS
                         if len(jv) and pd.notna(jv[k].iloc[0]))
    print(f'\n{c}, {len(rec["context_ids"])} passages; judge: '
          f'{verdicts or "no verdict"}')
    print(wrap(rec['answer'], '    '))
```

没有段落时，生成器编造出一个看似合理的机制——一个由调用者设置的
`shuffle` 参数——并且从未提到 `is_train`；评审把该答案判为错误。有检索到
的五个分块时，它说 `is_train` 被作为 `shuffle` 传给 `DataLoader`，这正是书
中的答案，而且它引用了这个说法的出处段落。这就是系统在履行它的使命：
评审判定该答案正确、忠实且有依据。

在报告中，每个比率都带有对文档重抽样的 95% 区间，因为从同一文档起草的
问题共享其难度；而臂与臂之间的每个差异都在相同的问题上配对
（:numref:`sec_lm_eval_suites`，:numref:`subsec_mdl-paired-comparisons`）。

报告中有一行值得在读到之前先做预测。`base-repeat` 用贪心解码把同样的
240 条提示发给同一个模型，不同的只是每批 8 条中的相邻条目。它的答案会有
多少改变？

```{.python .input #rag-baseline-report}
%%tab pytorch
CLUSTER = d2l._rag_clusters(ITEMS.values(), CORPUS)  # qid: its document
boot, paired = d2l._rag_boot, d2l._rag_paired  # 'mean [95% interval]'
scores = lambda c, split='dev': d2l._rag_scores(  # per-question scores
    c, split, GENS, JUD, RET, ITEMS, CLUSTER, CONCURRENCY)
ready = lambda *c, split='dev': d2l._rag_ready(  # are all of c's verdicts in?
    c, split, GENS, JUD, RERUN, CONCURRENCY)
S = {c: scores(c) for c in ('closed', 'base', 'oracle', 'base-repeat')
     if ready(c)}
METRICS = ['recall@5', 'cov@3000', 'accuracy', 'faithful', 'cite_precision',
           'cite_recall', 'supported']
if len(S) == 4:
    rows = {c: {m: boot(S[c][m], cluster=S[c].cluster) for m in METRICS}
            for c in ('closed', 'base', 'oracle')}
    for m in ('recall@5', 'cov@3000'):  # the oracle bypasses retrieval
        rows['oracle'][m] = 'n/a'
    for c in rows:
        s = S[c]
        rows[c]['abstain, unanswerable'] = boot(
            s.abstained[~s.answerable], cluster=s.cluster[~s.answerable])
        rows[c]['abstain, answerable'] = boot(
            s.abstained[s.answerable], cluster=s.cluster[s.answerable])
    print(pd.DataFrame(rows).to_string())
    print('unjudged, left out of accuracy: ' + ', '.join(
        f'{c} {S[c].accuracy.isna().sum()}' for c in S))
    B = S['base']
    ans = lambda m: m.answerable_a
    spec = lambda m: m.answerable_a & m.book_specific_a
    print(pd.DataFrame([
        ('base - closed', 'all', paired(B, S['closed'], 'accuracy')),
        ('oracle - base', 'all', paired(S['oracle'], B, 'accuracy')),
        ('oracle - base', 'answerable', paired(S['oracle'], B, 'accuracy',
                                               ans)),
        ('base - closed', 'book-specific, answerable',
         paired(B, S['closed'], 'accuracy', spec)),
        ('base-repeat - base', 'all (other batches only)',
         paired(S['base-repeat'], B, 'accuracy'))],
        columns=['difference', 'questions', 'accuracy [95% CI]'])
          .to_string(index=False))
    print(f'oracle - base on faithful: {paired(S["oracle"], B, "faithful")}')
    C = S['closed'][S['closed'].answerable & S['closed'].book_specific]
    Bs = B[B.answerable & B.book_specific]
    print(f'book-specific answerable questions ({len(C)}): closed book '
          f'{boot(C.accuracy, cluster=C.cluster)},\n  '
          f'base {boot(Bs.accuracy, cluster=Bs.cluster)}')
    A = B[B.answerable].merge(S['closed'][['qid', 'accuracy']], on='qid',
                              suffixes=('', '_closed'))
    for name, m in (('a relevant chunk in the context', A.hit == 1),
                    ('no relevant chunk in the context', A.hit == 0),
                    ('closed-book arm correct', A.accuracy_closed == 1),
                    ('closed-book arm wrong', A.accuracy_closed == 0)):
        print(f'base accuracy, {name} ({m.sum()}): '
              f'{boot(A.accuracy[m], cluster=A.cluster[m])}')
if {'base', 'base-repeat'} <= set(GENS.config):  # answers, not verdicts
    b, r = (GENS[(GENS.config == c) & (GENS.split == 'dev')].set_index('qid')
            for c in ('base', 'base-repeat'))
    r = r.loc[b.index]
    same_ctx = b.context_ids.map(tuple) == r.context_ids.map(tuple)
    differ = b.answer != r.answer
    print(f'base and base-repeat (same questions, other batches): '
          f'{(~same_ctx).sum()} of {len(b)} contexts differ\n  (the query '
          f'embeddings were batched differently too);\n  with the same '
          f'context {differ[same_ctx].sum()} of {same_ctx.sum()} answers '
          f'differ')
print('* fewer than 100 questions (documents resampled)\n+ fewer than 30 '
      'documents: questions resampled, an interval that is likely too '
      'narrow')
```

240 个上下文一个都没有变，而 240 个答案中却有 95 个变了：40%。准确率的
变动小于其噪声：差异为 $-0.017$，区间从 $-0.04$ 到 +0.01，包含零。没有
任何东西坏掉。当一条提示所在批次的填充方式改变时，每个矩阵乘积的形状也
随之改变，GPU 可能以另一种顺序累加同样的 bf16 数值；logits 会移动几个
舍入步长。只要两个最可能的词元几乎并列，这就会翻转贪心选择，从那个词元
起，答案走上另一条路径。:numref:`subsec_lm_hf_kernels` 在把一个批次从一条
提示变成两条时遇到过同样的近平局。

因此，贪心解码只在固定的批、精度与核之下才是确定性的。一次评估必须以
相同的方式批处理它所比较的配置，或者把重新分批当作噪声
（:numref:`sec_lm_scoring`）。在这里，重新分批使准确率最多移动约 0.04，
对管线的任何改动必须超过这个幅度才值得相信。评审的服务器同样会对请求做
批处理，所以同样的效应也会传到判定上：以两倍的并发请求数重新评审时，54
个答案中有 5 个改变了判定。每个臂都在同样的并发度下评审，因此这种噪声
只会加宽配对区间，而不会偏袒任何一个臂。

知道了噪声的大小之后，报告的其余部分读起来很快。97% 的可回答问题的前
五个之中含有相关分块：检索在这里几乎已经被解决了。这本不该让我们吃惊。
这些问题是从书的段落起草的，而且像第一个例子那样常常复用段落的词；
:citet:`Lee.Chang.Toutanova.2019` 就观察到，当提问者本来就知道答案时，单靠
BM25 就能检索得很好。有了这些分块，生成器答对所有 `dev` 问题的比率为
0.91，没有它们则为 0.32，提升约 0.6。闭卷分数不是零，也不该是零：这本
书是公开的，而且有些问题问的是一般知识。在核查者标记为专属于本书的 145
个可回答问题上，闭卷准确率跌到 0.15，而有检索时为 0.91。这对数字正是
检索的价值所在。段落也不只是唤起生成器的记忆：基线对约十分之九的可回答
问题给出正确答案，无论闭卷臂当初答对还是答错。

答案大多来自它们的段落。评审判定其中 0.93 忠实，并认为被引用的段落对
其中 0.87 足够充分。引用精度为 0.72，召回率为 0.88；从黄金区间算出的精度
是严格的，因为引用一个有支撑作用但不是黄金区间的段落也会被扣分。基线在
20 个不可回答问题中的 19 个上拒答，在可回答问题上拒答的占 1%。

预言臂答对所有问题的 0.93。它的上下文对每个可回答问题都含有相关分块，
这正是其引用精度按构造即为 1.00 的原因；它的 Recall@5 与覆盖率为 `n/a`：
它绕过了检索器。它的答案也不更忠实：0.94 对基线的 0.93，差异区间从
$-0.03$ 到 +0.04。在可回答问题上，它相对基线的增益为 +0.02，区间从
$-0.03$ 到 +0.07，与零无法区分。为什么这么少？把上下文中含有相关分块的
问题称为一次*命中*（hit）。设 $h$ 为可回答问题中命中的占比，$a_1$ 与
$a_0$ 分别是命中与未命中上的准确率，那么可回答问题上的准确率为

$$\textrm{accuracy} = h\, a_1 + (1 - h)\, a_0.$$
:eqlabel:`eq_lm_rag_hit`

准确率是"检索多久成功一次"与"生成器在每种情形下表现多好"的混合。这里
220 个上下文中有 213 个含相关分块，$h = 213/220$，$a_1 = 0.93$，而在七次
未命中上 $a_0 = 0.29$。一个完美的检索器只能把那七次未命中变成命中。如果
命中上的准确率保持在 $a_1$，它只能增加
$(1 - h)(a_1 - a_0) \approx 0.032 \times 0.64 \approx 0.02$：检索已没有表现
增益的空间，而预言臂的 +0.02 正与这一估计吻合。大胆的一步是假设 $a_1$
保持不变。预言臂只传入黄金分块——上下文约 480 个词元，对基线的 1,700——
因此它同时也去掉了可能分散生成器注意力的段落。这是否会提高命中上的
准确率，240 个问题说不清楚。

在本节的一切内容中，分解式 :eqref:`eq_lm_rag_hit` 是值得记住的结果。在任何
改动尚未尝试之前，它就指出应当先改进哪个环节，而在这里它指向生成器：
可回答问题上的 20 个错误中，有 15 个是在上下文里已有相关段落的情况下
犯下的。

本节开头那个错误答案正是这十五个之一：它的段落就在上下文里，排名第一。
每个错误丢在哪个环节？换一种切分方式、查询或上下文能否挽救其中一些？
:numref:`sec_lm_rag_fixes` 每次改动一个环节，并按环节对失败归类。

## 小结

当一个检索增强生成器给出错误答案时，单一的准确率数字无法说明它的哪个
环节失败了，尽管每个环节需要不同的修复。定位失败需要工具：围绕语料库、
答案与黄金区间已知的问题——在这里由模型而非人工起草和核查；一个在任何
准确率被读取之前就对照独立标注检验过的评审；以及对每个环节的单独测量
——介于没有段落的下限与只给正确段落的上限之间。在这本书上，基线答对
`dev` 问题的比率为 0.91，没有段落时为 0.32。检索几乎已被解决，分解式
$h\,a_1 + (1-h)\,a_0$ 让完美的检索器几乎没有可增加的空间，而大多数错误
答案的上下文中本就有相关段落：限制准确率的是生成器。bf16 下的贪心解码
还依赖于批次，改换批次改变了 40% 的答案，却没有改变准确率。

## 习题

1. [code] **回答段落的位置。**取基线上下文中恰好含有一个相关分块的可回答
   `dev` 问题。构建五个分块的上下文：相关分块分别放在位置 1 到 5，其余
   四个按排名顺序放置。
    1. 先预测准确率如何随位置变化，然后测量它，并给出相对于位置 1 的
       配对区间。评审需要一台独占 24 GB GPU 的评审服务器。只有一块 GPU
       时，改为测量答案在每个位置引用相关段落的频率，这不需要评审。
    1. 结果是否显示了 :citet:`Liu.Lin.Hewitt.ea.2024` 在长上下文中发现的
       中部凹陷？用书中更多的分块构建更长的上下文，直到出现（或达到
       6,000 个词元）为止，并报告中部位置落后的长度（如果有的话）。只有
       一块 GPU 时，同样改为统计相关段落的引用而不做评审。
   :exlabel:`ex_lm_rag-position`

1. [code] **引用精度对有依据。**从黄金区间算出的引用精度，会把每个被引用
   但不是黄金区间的段落都计为一次失误。
    1. 收集至少引用了一个黄金分块之外段落的基线答案。带着它们的段落阅读
       其中 20 个，统计确实支撑其句子的引用有多少。
    1. 把引用精度与评审对每个答案的 `supported` 判定相比较。它们在多少个
       答案上不一致？在你读的那 20 个上，哪一方更常是对的？
   :exlabel:`ex_lm_rag-citations`

1. **先改进哪个环节。**一位同事的管线让 90% 的问题在上下文中有相关分块，
   其准确率在有分块时为 0.7，没有时为 0.2。
    1. 用 :eqref:`eq_lm_rag_hit` 计算它的准确率，以及在预言上下文下的
       准确率（假设命中时的准确率保持在 0.7）。哪种改进的收益更大：一个
       完美的检索器，还是把命中时的准确率提高到 0.8？
    1. 为什么"命中时的准确率保持在 0.7"是一个假设？举出一种完美检索器
       也会改变命中时准确率的方式，并说明为什么本节的预言臂无法判断它
       是否如此。
    1. 假设两个配置在 240 个问题中的 10% 上不一致。估计配对准确率差异的
       标准误，以及 95% 区间能与零区分开的最小增益。这两种改进中，哪一种
       能被 240 个问题检测出来？
   :exlabel:`ex_lm_rag-invest`

1. **不含信息的一致。**在"条目的答案是否唯一"上，验证者与核查者在 536
   个条目中的 96% 上一致，而 κ = 0.00。
    1. 写出这 536 个条目的一张计数表（双方放行、仅验证者放行、仅核查者
       放行、双方拒绝），使一致率为 0.96 且 κ = 0。两位评分者中必须有一
       位怎么做？
    1. 证明：当双方都拒绝的条目占比等于两位评分者拒绝率的乘积时，恰好
       κ = 0。
    1. 一个评审放行 95% 的答案，一位标注者放行 90%。无论答案如何，二者
       能达到的最大 κ 是多少？这对在不同正确率的数据集之间比较 κ 意味着
       什么？
   :exlabel:`ex_lm_rag-kappa`

1. [code] **人工标注对验证器。**以种子 0 抽取 20 个 `dev` 条目和 10 个被
   前沿验证者拒绝的候选（来自 `lm-book-qa-api-cache-v1` 的已记录回复），
   并隐藏哪个是哪个。
    1. 对每一个，阅读问题、参考答案与黄金区间，自己判断它是否独立成立、
       参考答案是否有据且完整、答案是否唯一。
    1. 计算你与验证者的一致率和 Cohen's κ κ，并给出自助法区间。30 个
       条目能说明什么，又不能说明什么？
    1. 阅读你们不一致的条目。它们是模型的错误，还是你的错误？
   :exlabel:`ex_lm_rag-hand-labels`

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §19.5]{.kicker}

检索增强生成<br>**书上的问题集 · 各环节及其测量 · 经检验的评审 · 下限、基线与上限**
:::
:::

::: {.slide title="回答的段落排在第一，答案仍然漏掉了它的事实"}
[问题]{.kicker}

**问题：**在 PyTorch 中，放在普通 Python 列表而不是 `nn.Sequential` 里的模块会怎样？

- 段落 [1]，排名第一："... Modules in a plain list stay unregistered, without any warning."（放在普通列表里的模块不会被注册，且没有任何警告。）
- 答案：四句关于注册的话，引用了 [2] 和 [3]。对警告只字未提。
- 评审：错误；忠实；有依据。

::: {.d2l-note .warn}
基线对 240 个问题的准确率为 0.91。段落被跳过了？被相邻段落误导了？还是对别的问题排名过低？单一的准确率数字无法分辨。
:::
:::

::: {.slide title="读完本讲你能做到"}
[目标]{.kicker}

- 构建一个问题集：含黄金段落，划分之间不泄露；
- 测量每个环节：召回、预算内覆盖、准确率、忠实度、引用；
- 在信任一个模型评审的准确率之前先检查它；
- 给更好的检索器所能增加的东西定界：下限是没有段落，上限是预言。

**贯穿示例：**本书的 5,324 个节内分块；关于 32 个文档的 240 个 `dev`
问题，其中包括本章的 `load_array` 问题；Qwen3.5-9B 作答，Qwen3.8-27B 评审。
:::

::: {.slide title="检索器负责找到段落；本讲测量拿它们做了什么"}
[本讲的位置]{.kicker}

::: {.cols .vc}
::: {.col}
| 乐章 | 小节 |
|---|---|
| 向量 | 词嵌入 |
| | 预训练编码器 |
| | 对比训练得到的文本嵌入 |
| 检索 | 稀疏、稠密与近似检索 |
| 使用检索结果 | **检索增强生成** |
| | RAG 的失败与修复 |
:::

::: {.col .narrow}
- **用到：**按倒数秩融合的 BM25 与稠密搜索、一个重排器、配对自助法
  区间。
- **跳过：**改动环节、按环节归类失败与检验修复（下一节）；智能体循环
  内的检索。
:::
:::
:::

::: {.slide title="围绕你自己语料库的问题集自带黄金段落"}
[问题集]{.kicker}

| 类型 | 单段落 | 解释 | 数值 | 代码 | 多跳 | 不可回答 |
|---|---|---|---|---|---|---|
| `dev`、`test` 各 | 120 | 40 | 20 | 20 | 20 | 20 |

- 条目：问题、参考答案、**关键事实**、**黄金区间**（字符范围）、备选区间、
  标志位。
- 按**文档**划分：166 个 `train`、32 个 `dev`、32 个 `test`，于是在
  `train` 上调优的系统从未见过某个 `dev` 答案所在的段落。
- 一个分块若与某个区间重叠一半，或自身被重叠一半，即为相关。

::: {.d2l-note}
存区间而不存分块 id：相关性会对任何切分方式重新计算。
:::
:::

::: {.slide title="每个问题都由模型起草、核查并验证，中间隔着规则"}
[问题集的来历]{.kicker}

| 步骤 | 由谁完成 |
|---|---|
| 每个段落起草两个问题 | DeepSeek-V4.1-Flash |
| 逐字证据、不写"上面的段落"、不照抄词句、不近乎重复 | 规则 |
| 独立成立？有据？完整？唯一？ | Qwen3.8-27B |
| 验证每个 `dev` 与 `test` 条目 | Claude Opus 5.5 |

验证器：620 次调用，约 \$7；整个问题集约 \$15。

::: {.d2l-note .warn}
模型共有的盲点能通过所有检查。验证器可能读过这本书。核查者同时也是
评审。
:::
:::

::: {.slide title="检查：验证者与核查者在 84% 的条目上一致。这算一致吗？"}
[检查]{.kicker}

双方各自放行约十分之九的条目。Cohen's κ κ 用机会一致率 $p_e$（按评分者
自身的通过率）来纠正观察到的一致率 $p_o$：

$$\kappa = \frac{p_o - p_e}{1 - p_e}$$

::: {.fragment .fade-up}
::: {.d2l-note}
**答。**$p_e \approx 0.9^2 + 0.1^2 = 0.82$，所以
$\kappa \approx (0.84 - 0.82)/0.18 \approx 0.1$（实测：0.12）。仅略高于
机会：双方各自拒绝的少数条目大多并不相同。
:::
:::

::: {.fragment .fade-up}
极端情形，"答案是否唯一？"：96% 一致，κ = 0.00。
:::
:::

::: {.slide title="五个环节，每个都有自己的测量"}
[管线]{.kicker}

| 环节 | 决定什么 | 用什么测量 |
|---|---|---|
| 查询 | 问题或其改写 | 其后的环节 |
| 检索 | BM25 + 稠密，融合 | Recall@$k$ |
| 重排 | 前列候选的顺序 | Recall@$k$ |
| 组装 | 分块、顺序、词元预算 | 覆盖率 `cov@T` |
| 生成 | 带引用的答案或拒答 | 准确率、忠实度、引用 |

::: {.d2l-note}
`cov@T`：按排名顺序填充上下文至 $T$ 个词元后，它是否含有某个黄金区间的一半？比较的是等量文本，而不是等量分块。
:::
:::

::: {.slide title="一个固定的提示；每个环节改动只碰上下文或查询"}
[依据生成]{.kicker}

> **系统：**只用带编号的段落回答关于 *Dive into Deep Learning* 的问题；每条陈述之后给出引用，如 [2]；否则恰好回复：*I cannot answer this from the provided passages.*
>
> **用户：**Passages: [1] heading path, text ... Question: ... Answer in at most four sentences.

- Qwen3.5-9B：关闭思考、贪心、bf16、批大小 8、左侧填充。
- 闭卷：同样设置，不给段落。
- 不可回答的问题：包含拒答句的回复即为正确；任何其他回复都是错误答案
  （字符串匹配，不经评审）。
:::

::: {.slide title="正确、忠实与有依据是三种不同的判定"}
[评审的判定]{.kicker}

| 答案 | 正确 | 忠实 | 有依据 |
|---|---|---|---|
| 对，但凭记忆，并非来自段落 | 是 | 否 | 否 |
| 复述一个不完整的段落，并引用它 | 否 | 是 | 是 |
| 取材于 [1]，只引用 [2] | 皆可 | 是 | 否 |

- **正确：**每条关键事实都在，且没有任何与参考答案矛盾的内容。
- **忠实：**每条陈述都得到上下文中段落的支持。
- **有依据：**被引用的段落本身就足够。

::: {.d2l-note}
准确率依赖*正确*；另外两个判定说明读者能否对照其来源核查答案。
:::
:::

::: {.slide title="对 Qwen3-4B 的答案，评审是第三位标注者；对我们的答案，κ 说明不了什么"}
[先检查评审]{.kicker}

Qwen3.8-27B，开启思考，4 比特权重，每块 24 GB GPU 一份副本；答案由两个
前沿模型标注。`correct` 上的 κ：

| | Qwen3-4B 的答案 | Qwen3.5-9B 的答案（我们的） |
|---|---|---|
| 评审 对 Claude Opus 5.5 | 0.89 | −0.04 |
| 评审 对 Gemini 4 Argon | 0.77 | 0.52 |
| 两位标注者 | 0.81 | 0.47 |
| 评审 对二者的共识 | 0.91 [0.80, 1.00] | 0.00 [0.00, 1.00] |
| 与共识的一致率 | 0.97 | 0.97 |
| 双方判错的答案中评审放行 | 0/21 | 3/3 |

::: {.fragment .fade-up}
我们的答案十次里有九次是对的：只有 3 个错误答案时，机会就能解释几乎全部一致，因此 κ 没有信息量。这三个各自遗漏了一条关键事实。
:::

::: {.d2l-note .warn}
在我们的答案上，评审偏宽松：准确率如果说有偏差，只会偏高。标注来自
模型，而非人。
:::
:::

::: {.slide title="没有段落时生成器在编造；有段落时它找到了 `is_train`"}
[一个答案]{.kicker}

**问题：**本书的旧函数 `load_array` 如何决定它的 `DataLoader` 是否打乱？
**参考答案：**它传入 `shuffle=is_train`。

| 上下文 | 答案（节选） | 评审 |
|---|---|---|
| 无 | "relies on the `shuffle` argument passed to the `DataLoader` constructor"（依赖传给 `DataLoader` 构造器的 `shuffle` 参数） | 错误 |
| 五个分块，正确的排第一 | "passes this `is_train` value directly to the `DataLoader` constructor as the `shuffle` parameter ... [1]"（把这个 `is_train` 值直接作为 `shuffle` 参数传给 `DataLoader` 构造器 ... [1]） | 正确、忠实、有依据 |

::: {.d2l-note}
检索把一个看似合理的编造变成了书中的答案，而且答案引用了它的出处段落。
:::
:::

::: {.slide title="检查：同样的 240 条提示换批重发。多少答案会变？"}
[检查]{.kicker}

`base-repeat`：同一个模型、同样的上下文、贪心解码；不同的只是每批 8 条
中的相邻条目。

::: {.fragment .fade-up}
- 240 个上下文无一不同；240 个答案中有 95 个不同。
- 准确率：$-0.017$，区间 [$-0.04$, +0.01]：在噪声之内。
- bf16：另一种填充改变了求和的顺序；logits 移动几个舍入步长，翻转近平局。
- 评审的服务器也做批处理：54 个答案中有 5 个改变了判定。
:::

::: {.d2l-note .rule}
贪心解码只在固定的批、精度与核之下才是确定性的。以相同方式分批，或者
把重新分批当作噪声。
:::
:::

::: {.slide title="检索把准确率从 0.32 提到 0.91；预言臂没有可测的增量"}
[下限、基线、上限]{.kicker}

| 240 个 `dev` 问题 | 闭卷 | 基线 | 预言 |
|---|---|---|---|
| 准确率 | 0.32 | 0.91 | 0.93 |
| 引用精度 | | 0.72 | 1.00（按构造） |
| 拒答，不可回答 | 20 中 10 | 20 中 19 | 20 中 18 |

- 基线 − 闭卷：+0.60 [+0.53, +0.66]；书专属问题：0.15 → 0.91。
- 预言 − 基线，全部问题：+0.01 [$-0.03$, +0.06]。检索已没有展示增益的
  空间。
:::

::: {.slide title="检查：220 中 213 次命中。完美的检索器还能增加什么？"}
[检查]{.kicker}

可回答问题上的准确率：
$$\textrm{accuracy} = h\, a_1 + (1 - h)\, a_0$$

$h = 213/220$：上下文含有相关分块（一次*命中*）的可回答问题占比；命中上
准确率 $a_1 = 0.93$，七次未命中上 $a_0 = 0.29$。

::: {.fragment .fade-up}
::: {.d2l-note}
**答。**如果 $a_1$ 保持不变，$(1 - h)(a_1 - a_0) \approx 0.032 \times
0.64 \approx 0.02$。预言臂实测 +0.02 [$-0.03$, +0.07]，与预测相符。20 个
错误中有 15 个在上下文里已有相关段落。
:::
:::
:::

::: {.slide title="回顾"}
[回顾]{.kicker}

- 240 个带黄金区间的 `dev` 问题，由模型制作并核查。
- 五个环节，每个都有自己的测量；`cov@T` 比较不同切分方式。
- `load_array`：没有段落时编造出 `shuffle` 参数，有段落时找到
  `is_train`。
- 评审对每位标注者（Qwen3-4B 的答案）：κ 0.89 与 0.77；标注者彼此：
  0.81。对我们的答案，3 个错误答案：κ 没有信息量。
- bf16 下重新分批改变了 40% 的答案；准确率在噪声之内移动。
- 闭卷 0.32，基线 0.91，预言 0.93：限制准确率的是生成器。
:::

::: {.slide title="下一步：每个错误答案丢在哪个环节？"}
[下一步]{.kicker}

基线留下 21 个错误的 `dev` 答案，其中可回答的 20 个里有 15 个在上下文中
已有相关段落。下一节每次改动一个环节、按环节归类失败，并检验一个事先
选定的修复。
:::
