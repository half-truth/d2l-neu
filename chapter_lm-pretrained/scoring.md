# 评分语言模型
:label:`sec_lm_scoring`

在 :numref:`sec_lm_prompting` 中，我们通过比较
四个标签词的对数概率来对新闻标题分类。除了与自由
生成的一次比较，那一节的每个准确率都来自这一种读出
答案的方式，而那一节结尾问到这个选择对评分有何影响。
现在假设我们想知道两个小模型在小学科学题上谁更好，
取一个问题：植物从空气中摄取什么气体
来制造食物？选项是氧气、二氧化碳、
氮气和水蒸气。我们如何找出模型的答案？

至少有三种方式（:numref:`fig_lm_scoring_conventions`）。我们可以
比较模型赋予每个答案文本的概率。
我们可以把选项列在字母 A 到 D 之后，比较
四个字母的概率。或者我们可以让模型写出文本，然后在
它写出的内容中寻找一个字母。三种程序都合理，
没有什么保证它们一致。

![一个多项选择题在三种评分约定下的样子。(a) Cloze：每个答案的文本的对数概率，在其词元上求和或求平均（高亮）。(b) Letter：列出选项的提示之后，每个选项字母的对数概率。(c) Generative：模型写出回复，解析器提取回复所承诺的字母。](../img/mdl-lm-pretrained-scoring-conventions.svg)
:label:`fig_lm_scoring_conventions`

*评分*因此是一种约定：一条在实验之前固定的规则，
把模型的输出变成一个数。这个领域必须学会
把规则写下来。2023 年，Open LLM Leaderboard 的维护者
[报告](https://huggingface.co/blog/open-llm-leaderboard-mmlu)说，同一个基准测试的三个
实现给同样的模型打出不同的评分，且
顺序也不同。三个程序的区别在于它们如何写提示
以及如何读出答案。*评估框架*是一个
在固定规则下对任意模型运行固定基准测试的程序，
而 lm-evaluation-harness :cite:`Biderman.Schoelkopf.Sutawika.ea.2024` 这样的评估框架
和 OLMES :cite:`Gu.Tafjord.Kuehl.ea.2025` 这样的
标准正是为了钉死这条规则而存在。

本部分后续各章通过我们在此构建的评分器
来报告它们的比较，因此我们精心构建它们。我们从
:numref:`sec_lm_prompting` 的读出出发，一次一步地扩展：从
一个词元到完整答案，从答案到运行文本，再从
概率到模型所写的文本，由解析器、有时还有
程序来决定什么算对。最后，五个检查点在八种约定下
迎上 500 道科学题，我们追问约定
能否决定两个模型谁在前。

```{.python .input #scoring-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #scoring-imports-extras}
%%tab pytorch
import collections
import functools
import json
import os
import re
import sys
import textwrap
import time
import unicodedata
import huggingface_hub
import pandas as pd
import transformers
```

## 数据集与检查点

本部分是准备工作。急着赶路的读者可以略读它的三个单元格，
需要名字时再回来。本节使用三个公开数据集，
每个都固定到其仓库的某个 commit，以免文件在
我们之下发生变化（:numref:`subsec_lm_hf_hub`）。ARC-Challenge
:cite:`Clark.Cowhey.Etzioni.ea.2018` 收录来自
学校科学考试的多项选择题，之所以选它，是因为两个简单的基线方法答错了
它们。GSM8K :cite:`Cobbe.Kosaraju.Bavarian.ea.2021` 收录
小学算术的文字题，而 wikitext-2 是一份维基百科
文章样本。

该单元格还注册两个固定输入文件，我们在用到它们时再描述，
以及*测量结果*文件，本节读取其中四个。
生成几千个答案在 GPU 上要花掉一小时的大半，因此一次
正常运行的这本 notebook 从注册文件读取这些结果，
并实时重复较便宜的测量，正如
:numref:`subsec_lm_grid` 对它的提示网格所做的那样。

```{.python .input #scoring-data-hub}
%%tab pytorch
#@save
# Several of these files share a name: fetch them with d2l.download_keyed
d2l.DATA_HUB['arc-challenge-test'] = (
    'https://huggingface.co/datasets/allenai/ai2_arc/resolve/'
    '210d026faf9955653af8916fad021475a3f00453/ARC-Challenge/'
    'test-00000-of-00001.parquet',
    '029435570dd5b680c95603f2f51a93218fa30cb2')
d2l.DATA_HUB['arc-challenge-train'] = (
    'https://huggingface.co/datasets/allenai/ai2_arc/resolve/'
    '210d026faf9955653af8916fad021475a3f00453/ARC-Challenge/'
    'train-00000-of-00001.parquet',
    '43a863338c7852a03fc5ab79f7c80b88e01a192d')
d2l.DATA_HUB['gsm8k-train'] = (
    'https://huggingface.co/datasets/openai/gsm8k/resolve/'
    '740312add88f781978c0658806c59bc2815b9866/main/'
    'train-00000-of-00001.parquet',
    '2328586d74d5426d030f29ac85a485f58514efbd')
d2l.DATA_HUB['gsm8k-test'] = (
    'https://huggingface.co/datasets/openai/gsm8k/resolve/'
    '740312add88f781978c0658806c59bc2815b9866/main/'
    'test-00000-of-00001.parquet',
    'b0c27c2f1cb845ba83b135c7e2575070b33ca967')
d2l.DATA_HUB['wikitext-2-raw-test'] = (
    'https://huggingface.co/datasets/Salesforce/wikitext/resolve/'
    'b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/'
    'test-00000-of-00001.parquet',
    'ab23bd60c20d2e169a8dc2d139ab6e7bf8b74e91')
# Fixed inputs: lm-evaluation-harness's scores on 200 ARC items
# (tools/oneshot/make_lm_eval_arc_fixture.py) and the held-out texts
# (tools/oneshot/make_lm_heldout_texts.py)
d2l.DATA_HUB['lm-eval-reference-arc-v1'] = (
    d2l.LM_DATA_URL + 'lm-eval-reference-arc-v1.json',
    'c0bdeb8593b0ba75406025d06e8cbea9016a2c71')
d2l.DATA_HUB['lm-heldout-texts-v1'] = (
    d2l.LM_DATA_URL + 'lm-heldout-texts-v1.json',
    '11b0ed4fead96910fba1078b2d9f5ee5b6a59b69')
# This section's measured results, written by a run with D2L_RERUN (the
# keys in use are in ARTIFACTS below). The next section reads
# lm-gsm8k-samples-v2 and lm-arc-scores-v3; the API section reads the
# problem ids of lm-gsm8k-samples-v1
d2l.DATA_HUB['lm-gsm8k-samples-v1'] = (
    d2l.LM_DATA_URL + 'lm-gsm8k-samples-v1.jsonl',
    '11b561b6fb07d19016f5a00b4a5dcf35d3dbbb07')
d2l.DATA_HUB['lm-gsm8k-samples-v2'] = (
    d2l.LM_DATA_URL + 'lm-gsm8k-samples-v2.jsonl',
    'e02bde69f9fca1f0af49d1170088d87a304ceb0f')
d2l.DATA_HUB['lm-bpb-v3'] = (
    d2l.LM_DATA_URL + 'lm-bpb-v3.csv',
    '1afa5c853c605511c3c5d8f41ee4607ee7bfd12b')
d2l.DATA_HUB['lm-arc-generations-v5'] = (
    d2l.LM_DATA_URL + 'lm-arc-generations-v5.jsonl',
    'c4f2733f91d489a0b89101531a037f12e77a03c8')
d2l.DATA_HUB['lm-arc-scores-v3'] = (
    d2l.LM_DATA_URL + 'lm-arc-scores-v3.parquet',
    '7f3e186697deceed231f826da256c2fce646eef1')
```

我们评分五个检查点。回顾 :numref:`sec_lm_hf_models`：一个
*base* 模型只被训练来续写文本，而一个 *post-trained*
模型被其作者进一步训练以遵循指令、
进行对话。Qwen3-0.6B 和 Qwen3.5-0.8B 是我们想要比较的两个 post-trained 模型，
我们在此、在任何评分存在之前，把它们命名为我们的对。
它们的 base 孪生模型加入运行文本的测量，以及
与独立实现的比较，而 Qwen3-1.7B 作为一个
更大的模型加入推理实验。

字典 `ARTIFACTS` 命名四个测量结果，而 `result`
返回每个的注册文件，除非环境变量
`D2L_RERUN` 要求这次运行重新生成它。下面若干检查以 fp32 作为
参照，因此两行 `allow_tf32` 关闭 tf32
（:numref:`sec_hardware`），否则会以 10 位
尾数计算矩阵乘积。

```{.python .input #scoring-setup}
%%tab pytorch
BASES = ['Qwen/Qwen3-0.6B-Base', 'Qwen/Qwen3.5-0.8B-Base']
PAIR = ['Qwen/Qwen3-0.6B', 'Qwen/Qwen3.5-0.8B']  # the pre-declared pair
MODELS = [BASES[0], PAIR[0], BASES[1], PAIR[1], 'Qwen/Qwen3-1.7B']
GPU = torch.cuda.is_available()
# A job given a GPU (CUDA_VISIBLE_DEVICES set) must not fall back to the CPU
assert GPU or not os.environ.get('CUDA_VISIBLE_DEVICES'), (
    'a GPU is assigned, but PyTorch sees none')
ARTIFACTS = {  # measured result: (registered key, file a regeneration writes)
    'bpb': ('lm-bpb-v3', 'lm-bpb.csv'),
    'gsm8k-samples': ('lm-gsm8k-samples-v2', 'lm-gsm8k-samples.jsonl'),
    'arc-generations': ('lm-arc-generations-v5', 'lm-arc-generations.jsonl'),
    'arc-scores': ('lm-arc-scores-v3', 'lm-arc-scores.parquet')}
RERUN = d2l.lm_rerun(ARTIFACTS)  # D2L_RERUN=1: all four; unset: none
assert GPU or not RERUN, 'regenerating the artifacts needs a GPU'

def result(name):
    """The file of a measured result: the one this run regenerated if
    D2L_RERUN names it, else the registered one."""
    key, file = ARTIFACTS[name]
    return d2l.lm_artifact(key, file if name in RERUN else None)

torch.backends.cuda.matmul.allow_tf32 = False  # fp32 means IEEE fp32
torch.backends.cudnn.allow_tf32 = False
ieee_fp32 = lambda: not (torch.backends.cuda.matmul.allow_tf32 or
                         torch.backends.cudnn.allow_tf32)
transformers.logging.set_verbosity_error()  # no notices or progress bars
transformers.logging.disable_progress_bar()
huggingface_hub.utils.disable_progress_bars()
print(f'GPU={GPU}, RERUN={",".join(sorted(RERUN)) or False}')
```

从 ARC-Challenge 的 1,172 个测试条目中，我们用一个带种子的
置换取 500 个，并以同样方式从 GSM8K 的 1,319 个测试题中取 100 个。
该规则是前缀稳定的：100 个条目的子集是我们 500 个中的前 100 个，
因此在更少条目上的较便宜实验仍可与完整实验比较。
该单元格还从训练划分中取五个已解条目作为
演示。它们的正确字母是 A、B、C、D 和 A，故意
铺开，以免演示教会模型偏爱某个字母。
是否奏效在本节末尾检验。

```{.python .input #scoring-data}
%%tab pytorch
def arc_items(df):
    """(id, question, options, gold index) per row; the index also reads
    the items labelled 1 to 4 instead of A to D."""
    return [(r.id, r.question, list(r.choices['text']),
             list(r.choices['label']).index(r.answerKey))
            for r in df.itertuples()]

def subset(n_total, n, seed=0):  # prefix-stable: subset(N, m) starts
    return np.random.default_rng(seed).permutation(n_total)[:n]  # (N, n)

arc_test, arc_train = (arc_items(pd.read_parquet(d2l.download_keyed(
    f'arc-challenge-{split}'))) for split in ('test', 'train'))
ARC = [arc_test[i] for i in subset(len(arc_test), 500)]
ARC_IDS, GOLD = [it[0] for it in ARC], np.array([it[3] for it in ARC])
SHOTS, shot_ids = [], []  # in train order, gold letters A, B, C, D, A
for letter in 'ABCDA':
    it = next(it for it in arc_train if len(it[2]) == 4 and
              'ABCD'[it[3]] == letter and it[0] not in shot_ids)
    shot_ids.append(it[0])
    SHOTS.append(it[1:])
gsm_train = pd.read_parquet(d2l.download_keyed('gsm8k-train'))
gsm_test = pd.read_parquet(d2l.download_keyed('gsm8k-test'))
GSM_IDS = subset(len(gsm_test), 100)  # row indices of the test file
print(f'ARC-Challenge: {len(ARC)} of {len(arc_test):,} test items; options '
      f'per item {dict(collections.Counter(len(it[2]) for it in ARC))}')
print('demonstrations (id, gold letter):')
for i, shot in zip(shot_ids, SHOTS):
    print(f'    {i} ({"ABCD"[shot[2]]})')
print(f'GSM8K: {len(GSM_IDS)} of {len(gsm_test):,} test problems')
```

几乎所有条目有四个选项，三个有五个、三个有三个，因此
猜测约四次对一次。本节的输出把
一个条目的正确选项称为它的 *gold* 选项，这是领域的惯用说法。

## 似然评分
:label:`subsec_lm_loglik`

语言模型为任何可能跟在
提示之后的文本赋予概率。要把它变成多项选择条目的答案，我们必须决定
提示是什么、比较哪些文本、以及如何比较它们。让我们
从前两个决定着手，它们关乎版式。

### Cloze 与字母格式

`d2l.format_mc` 把一个条目写成一个提示和一列*候选*，
即要比较其概率的文本。它有两种主要格式。在
*cloze* 格式中，提示是问题后跟 `Answer:`，
候选是选项的文本。该名字沿用 OLMES，取自
完形填空测试，其中读者在文本中填补空白。在 *letter*
格式中，OLMES 称之为多项选择表述，提示列出
选项置于字母 A、B、C 等之后，候选是
字母。（第三种格式 `mmlu` 是不带 `Question:` 一词的字母格式，
正如一个广泛使用的基准测试书写它的条目。）作为 `shots` 传入的已解条目
以同样格式书写，并放在前面作为
演示。

```{.python .input #scoring-format-mc}
%%tab pytorch
#@save
def format_mc(question, options, fmt='cloze', *, shots=()):
    """A multiple-choice item as (prompt, choices). 'cloze': the prompt
    'Question: {question}\\nAnswer:' and each option after a space;
    'letter': 'Question: {question}', a line 'A. {option}' per option and
    'Answer:', with the letters ' A', ' B', ... as choices (OLMES's
    multiple-choice formulation); 'mmlu': the same without 'Question: ',
    as the MMLU paper and lm-evaluation-harness's mmlu tasks write it. Each
    shot, a tuple (question, options, answer_index), is rendered the same
    way with its answer and put before the item, separated by a blank line.
    Callers that want a header (such as MMLU's subject line) prepend it
    themselves."""
    if fmt not in ('cloze', 'letter', 'mmlu'):
        raise ValueError(f'unknown fmt: {fmt!r}')

    def render(q, opts):
        opts = [str(o) for o in opts]  # also numpy arrays, pandas Series
        if not opts:
            raise ValueError(f'no options for {q!r}')
        if fmt == 'cloze':
            return f'Question: {q}\nAnswer:', [' ' + o for o in opts]
        if len(opts) > 26:
            raise ValueError(f'{len(opts)} options, but 26 letters')
        letters = [chr(ord('A') + i) for i in range(len(opts))]
        lines = [q if fmt == 'mmlu' else f'Question: {q}'] + [
            f'{a}. {o}' for a, o in zip(letters, opts)]
        return '\n'.join(lines + ['Answer:']), [' ' + a for a in letters]
    blocks = []
    for q, opts, a in shots:
        prompt, choices = render(q, opts)
        if not 0 <= a < len(choices):
            raise ValueError(f'answer index {a} for {len(choices)} options')
        blocks.append(prompt + choices[a])
    prompt, choices = render(question, options)
    return '\n\n'.join(blocks + [prompt]), choices
```

下面是关于植物的问题在两种格式下，
以 Qwen3-0.6B-Base 的分词器计，每个候选添加到其提示的词元。

```{.python .input #scoring-format-print}
%%tab pytorch
TOK = {m: transformers.AutoTokenizer.from_pretrained(
    m, revision=d2l.HF_REVISIONS[m]) for m in BASES}
tok = TOK[BASES[0]]
question = 'Which gas do plants take in from the air to make their food?'
options = ['oxygen', 'carbon dioxide', 'nitrogen', 'water vapor']
for fmt in ('cloze', 'letter'):
    prompt, choices = d2l.format_mc(question, options, fmt)
    n = len(tok(prompt, add_special_tokens=False).input_ids)
    print(prompt)
    for c in choices:  # the continuation: tokens beyond the prompt's
        cont = tok(prompt + c, add_special_tokens=False).input_ids[n:]
        print(f'    {c!r:17} ids {cont}, pieces '
              f'{[tok.decode(i) for i in cont]}')
```

在 cloze 格式中候选是单词或词对：`' oxygen'` 是
一个词元，`' carbon dioxide'` 是两个。在字母格式中每个候选是
单个词元，一个带前导空格的字母。两种格式还
要求不同的东西。cloze 格式问的是一个答案作为
问题的续文有多可能，模型永远看不到这个答案
与什么竞争。字母格式要求模型读四个选项、选一个、
说出它的字母，而点名字母是继知道答案之外
第二种能力。:citet:`Robinson.Rytting.Wingate.2023` 发现这种能力
在 2022 年的模型中分布极不均匀，其中一些
几乎无法把字母绑定到它的选项。今天的小模型能否做到，
是我们将要测量的。

模型对关于植物的问题答什么？我们还不能说。
首先我们构建评分器，并确保它可信。一旦
比较候选的规则就位，植物题就有了答案，
500 道考试题也在 :numref:`subsec_lm_flips` 中得到答案。

### 续文与词元边界

一个候选的评分是其词元在给定提示下的对数概率。
若候选 $c$ 向提示 $x$ 添加词元 $c_1, \ldots, c_m$，
链式法则给出

$$
\ell(c \mid x) = \log P(c \mid x) = \sum_{t=1}^{m} \log p(c_t \mid x, c_{<t}),
$$
:eqlabel:`eq_lm_loglik`

而所有 $m$ 项都来自对提示和候选
一起的一次前向传播，因为模型一次预测输入的每个下一个词元。
对 `' carbon dioxide'`，求和有两项：
提示之后 `' carbon'` 的对数概率，以及提示和
`' carbon'` 之后 `' dioxide'` 的。这是 :numref:`subsec_lm_label_reader` 的读出，
每个标签多于一个词元，且不对
标签重新归一化。

求和预设我们能分辨哪些词元属于候选。
分词器并不保证这一点。提示和候选合在一起的词元
未必以提示的词元开头：若我们以
空格结束提示，那个空格会被并入答案的
第一个词元，正如 :numref:`subsec_lm_label_reader` 对标签词所发现的。评分器
遵循 lm-evaluation-harness 的规则。提示末尾的
空白移到候选前面，提示和整个文本
分别分词，*续文*是整个文本超出
提示词元之外的部分。

该规则仍可能失效。*合并*发生在候选附加后
提示的最后一个词元改变时，此时被评分的词元不再
拼出我们想要的文本。下一个单元格在四种
将被评分的格式中写出 500 个条目，并统计两个分词器下的合并。（
第四种格式 `uncond` 把每个选项放在裸提示 `Answer:` 之后。下面的
一种归一化需要它。）

```{.python .input #scoring-format-merges}
%%tab pytorch
FORMATS = {  # (prompt, choices) of the 500 items in each scored format
    'cloze': [d2l.format_mc(q, o) for _, q, o, _ in ARC],
    'uncond': [('Answer:', d2l.format_mc(q, o)[1]) for _, q, o, _ in ARC],
    'letter0': [d2l.format_mc(q, o, 'letter') for _, q, o, _ in ARC],
    'letter5': [d2l.format_mc(q, o, 'letter', shots=SHOTS)
                for _, q, o, _ in ARC]}
merges = collections.defaultdict(dict)
for m, t in TOK.items():
    for fmt, items in FORMATS.items():
        heads = t([p for p, cs in items for _ in cs],
                  add_special_tokens=False).input_ids
        whole = t([p + c for p, cs in items for c in cs],
                  add_special_tokens=False).input_ids
        merges[fmt][m] = sum(w[:len(h)] != h for h, w in zip(heads, whole))
    assert all(len(t(' ' + a, add_special_tokens=False).input_ids) == 1
               for a in 'ABCDEFGHIJ')  # ' A' to ' J' are single tokens
print(f'prompt-choice pairs per format: '
      f'{sum(len(cs) for _, cs in FORMATS["cloze"]):,}; merges:')
print(pd.DataFrame(merges))
```

2,000 个提示与候选对中没有一个发生合并，
在任何格式下、在两个分词器下都不。因此下面每个评分都是
它所声称评分的文本的对数概率。单元格中的断言确认
从 `' A'` 到 `' J'` 的字母都是单个词元。边界规则是一条
一旦检验过就容易被遗忘的细节，并且必须为
每个新分词器和每种新提示格式重新检验。

一次前向传播产出不止一个评分。对数概率之和
偏好短答案，正如下一小节所示，而通常的补救
把它除以一个长度。因此对每个候选，`ScoreComponents` 保留
对数概率之和 `ll`，以及三个可用于相除的长度，
以词元、字符和字节计。本节每条比较候选的
规则都是这四个数的函数，而有一条规则还需要
额外一次传播。

```{.python .input #scoring-components}
%%tab pytorch
#@save
ScoreComponents = collections.namedtuple(  # each (N, C_max), padded with
    'ScoreComponents', 'll n_tokens n_chars n_bytes')  # -inf (ll) and 0
```

`d2l.score_choices` 计算它们。它的三个步骤承载了这一思想。它在
提示左侧填充，以使批中每一行都以其
续文结尾。它只保留在预测续文词元的
位置上的隐藏状态：这些模型的输出层有 150,000 到
250,000 行，而每个提示每个位置的 logits 会把
GPU 填满没人读的数。并且它对这少数几个状态
在 fp32 下应用输出层和 log-softmax，正如 `d2l.label_logprobs` 所做，因为
bf16 的 logits 落在粗网格上，在那里接近的候选会并列
（:numref:`subsec_lm_label_reader`）。其余是分批，
最长的输入在前。

```{.python .input #scoring-score-choices}
%%tab pytorch
#@save
def score_choices(model, tokenizer, prompts, choices, norm='token', *,
                  batch_size=8, return_components=False):
    """Log-likelihood scores (N, C_max) of each choice after its prompt,
    -inf in padded columns; the prediction is argmax(-1). choices holds N
    lists (ragged) or one list shared by all prompts. norm divides the
    summed log-probability ll: 'sum' by 1, 'token' by the continuation's
    tokens, 'char' and 'byte' by the length and UTF-8 length of the choice
    without one leading whitespace character (lm-evaluation-harness's
    acc_norm and acc_bytes). The continuation is the suffix of
    encode(prompt + choice) beyond encode(prompt), trailing prompt
    whitespace moved to the choice, no BOS (see _lm_continuations). With
    return_components=True, returns ScoreComponents, from which every norm
    follows. The scored positions are projected by the output layer in
    fp32 (as label_logprobs does) and log-softmaxed in fp32. In bf16 an
    item's score depends on which items share its batch, so a different
    call over the same items (another batch size or item set) agrees only
    up to that batch drift, not bit for bit."""
    if norm not in ('sum', 'token', 'char', 'byte'):
        raise ValueError(f'unknown norm: {norm!r}')
    rows, inputs, conts, texts, shape = d2l._lm_continuations(
        tokenizer, prompts, choices, d2l._lm_max_len(model))
    head = d2l._label_output_layer(model)  # a plain linear layer, or None
    if head is not None:  # its weights in fp32, once per call
        W = head.weight.float()
        bias = None if head.bias is None else head.bias.float()
    pad = getattr(tokenizer, 'pad_token_id', None) or 0
    device = next(model.parameters()).device
    order = sorted(range(len(rows)), key=lambda r: (-len(inputs[r]), r))
    ll = torch.empty(len(rows), dtype=torch.float64)
    for s in range(0, len(order), batch_size):  # longest inputs first
        b = order[s:s + batch_size]
        x, m = [inputs[r] for r in b], [len(conts[r]) for r in b]
        y = torch.tensor([t for r in b for t in conts[r]], device=device)
        with torch.inference_mode():
            if head is None:  # a d2l GPT, or a soft-capped output layer
                H = d2l._lm_cont_logits(model, x, m, pad)
            else:  # left padding: every row ends with its continuation
                T = max(map(len, x))
                X = torch.tensor([[pad] * (T - len(r)) + r for r in x],
                                 device=device)
                mask = torch.tensor([[0] * (T - len(r)) + [1] * len(r)
                                     for r in x], device=device)
                pos = (mask.cumsum(-1) - 1).masked_fill(mask == 0, 1)
                H = d2l._lm_unwrap(model).get_decoder()(
                    input_ids=X, attention_mask=mask, position_ids=pos,
                    use_cache=False).last_hidden_state
                H = torch.cat([H[k, T - mk:] for k, mk in enumerate(m)])
            lp = []  # fp32, at most 1,024 scored positions at a time
            for i in range(0, len(y), 1024):
                z = H[i:i + 1024].float()
                z = z if head is None else F.linear(z, W, bias)
                lp.append(z.log_softmax(-1).gather(
                    -1, y[i:i + 1024, None])[:, 0])
            lp = torch.cat(lp).double()
        ll[b] = torch.stack([v.sum() for v in lp.split(m)]).cpu()
    comps = d2l._lm_components(rows, ll, conts, texts, shape)
    if return_components:
        return comps
    return comps.ll / {'sum': 1, 'token': comps.n_tokens,
                       'char': comps.n_chars, 'byte': comps.n_bytes}[norm]
```

本部分后续各章导入这个函数，因此我们对照
三个独立参照来检验它。`hand_loop` 以最朴素的方式求值 :eqref:`eq_lm_loglik`，
从整个序列的 log-softmax，一次一个候选。
评分一批八个必须与一次一个条目评分
所得相同。而在字母格式下，我们对四个
字母重新归一化的评分必须用标签词 A 到 D 重现 `d2l.label_logprobs`。

```{.python .input #scoring-check-def}
%%tab pytorch
def hand_loop(model, tok, prompt, choice):
    """log P(choice | prompt) from the log-softmax of the whole sequence."""
    n = len(tok(prompt, add_special_tokens=False).input_ids)
    ids = tok(prompt + choice, add_special_tokens=False).input_ids
    with torch.inference_mode():
        z = model(torch.tensor([ids], device=model.device)).logits[0]
    lp = z.float().log_softmax(-1)
    return sum(lp[t - 1, ids[t]].item() for t in range(n, len(ids)))

def scorer_errors(model, tok, items, letter_prompts):
    """Largest differences between score_choices and three references."""
    prompts, choices = zip(*items)
    hand = torch.tensor([[hand_loop(model, tok, p, c) for c in cs]
                         for p, cs in items])
    total = d2l.score_choices(model, tok, prompts, choices, 'sum',
                              batch_size=1)  # as the loop: no batch drift
    one = d2l.score_choices(model, tok, prompts, choices, batch_size=1)
    eight = d2l.score_choices(model, tok, prompts, choices, batch_size=8)
    letters = d2l.score_choices(model, tok, letter_prompts,  # one prompt
                                [' A', ' B', ' C', ' D'], 'sum',  # at a
                                batch_size=1)  # time: no batch drift
    labels = d2l.label_logprobs(model, tok, letter_prompts, list('ABCD'),
                                batch_size=1)
    return [('sum vs hand loop', (total - hand).abs().max().item(), 1e-4),
            ('batch 8 vs 1', (eight - one).abs().max().item(), 1e-4),
            ('letters vs label_logprobs',
             (letters.log_softmax(-1) - labels).abs().max().item(), 1e-5)]
```

我们在 fp32 下对前八个四选项条目对两个 base
检查点运行检查，并在 bf16 下再跑一次字母检查。Qwen3.5 是
左填充的棘手情形。它是一个混合模型，其循环层携带一个
从词元到词元的状态（:numref:`sec_lm_hf_models`），而在
提示前面的填充不得泄漏进那个状态。

```{.python .input #scoring-check-scorer}
%%tab pytorch
assert ieee_fp32()  # the fp32 checks assume IEEE fp32 matrix products
first8 = [i for i, it in enumerate(ARC) if len(it[2]) == 4][:8]
items = [FORMATS['cloze'][i] for i in first8]
letter_prompts = [FORMATS['letter0'][i][0] for i in first8]
model, tok = d2l.load_hf(BASES[1], dtype=torch.float32)
rows = [(BASES[1], *r)
        for r in scorer_errors(model, tok, items, letter_prompts)]
del model
d2l.lm_free()
base32, tok32 = d2l.load_hf(BASES[0], dtype=torch.float32)  # kept below
rows += [(BASES[0], *r)
         for r in scorer_errors(base32, tok32, items, letter_prompts)]
if GPU:  # bf16: both read one hidden state through an fp32 output layer
    base16, _ = d2l.load_hf(BASES[0])  # kept below
    letters = d2l.score_choices(base16, tok32, letter_prompts,
                                [' A', ' B', ' C', ' D'], 'sum', batch_size=1)
    labels = d2l.label_logprobs(base16, tok32, letter_prompts, list('ABCD'),
                                batch_size=1)
    rows.append((BASES[0], 'letters vs label_logprobs, bf16',
                 (letters.log_softmax(-1) - labels).abs().max().item(), 1e-5))
print(pd.DataFrame(rows, columns=['model', 'check', 'max error', 'tolerance'])
      .to_string(index=False, float_format='%.1e'))
assert all(err < tol for *_, err, tol in rows)
```

在加载器的报告下，每个误差都在其容差之内：
相对手工循环 $10^{-4}$ nats，且各批次大小之间，相对
`label_logprobs` $10^{-5}$，bf16 与 fp32 皆然。评分器累加
正确的项，而字母格式是
:numref:`sec_lm_prompting` 换个名字的读出。左填充对
两种架构在 fp32 下无害。这个限制要紧。在 fp32 下 Qwen3.5 运行
其循环层的参照代码，而下面的实验在
bf16 下运行、用一个融合核代替它（:numref:`sec_lm_hf_models`）。那里
批次大小对两种架构都不再一致，
:numref:`subsec_lm_nondeterminism` 测量差多少。Qwen3.5-0.8B
移动的幅度小于没有循环层的 Qwen3-0.6B，
因此没有任何迹象指向泄漏。

### 长度归一化

求和 :eqref:`eq_lm_loglik` 是一个字符串的对数概率，而长
字符串不可能。每多一个词元都把概率乘以一个
小于一的因子，因此求和偏好短答案，无论问题是什么。这
是一种缺陷吗？若我们想知道模型最可能
写出哪个字符串，不是。若我们想知道模型认为哪个答案最
合适，答案的长度不应对它不利。通常的
补救把求和除以一个长度。让我们算出这在何时改变
预测。

取两个候选，$a$ 有 $l_a$ 个词元、$b$ 更少，$l_b < l_a$，
设 $m_a = \ell_a / l_a$ 和 $m_b = \ell_b / l_b$ 为它们每词元的平均
对数概率，都为负。均值规则在
$|m_a| < |m_b|$ 时选 $a$。求和规则在 $l_a |m_a| < l_b |m_b|$ 时选 $a$，这
要求更多，因为 $a$ 更长。两条规则在
第一个条件成立而第二个失败时不一致：

$$
1 < \frac{|m_b|}{|m_a|} < \frac{l_a}{l_b}.
$$
:eqlabel:`eq_lm_norm_flip`

用话说，更长的答案每词元更好，但不够
弥补其长度。那么均值选长答案、求和选短
答案。两者不一致别无他法：当均值偏好
较短答案时，求和偏好它更甚。

最小情形我们回到植物题，用我们编造的数。
（测量所得在本小节末尾。）假设一个
模型给 `' carbon dioxide'` 的两个词元各赋对数概率
$-1.0$ nats，求和为 $-2.0$，而 `' oxygen'` 的单个词元为 $-1.5$。比值
1.5 介于 1 和 2 之间，因此均值选二氧化碳、求和
选氧气。正确答案因两个词元长而落败。在
$|m_a|$ 与 $|m_b|$ 平面上，条件描述一条过原点的
两线间的楔形，且楔形随长度变得
越不等而张开。这给了我们一个可检验的预测：
选项长度差异越大的条目，规则应越
常不一致。当所有候选同样长时楔形为空，
这就是为什么字母格式每候选一个词元、不需要归一化。

词元属于分词器，因此评估框架偏好按答案的
字符数或字节数相除。`norm='char'` 和 `norm='byte'` 就这么做，
而两者只对 ASCII 之外的文本不同。三种比率都消除
对短答案的偏好。它们保留另一种：由常见
词构成的答案比由罕见词构成的更可能，无论问题是什么。
:citet:`brown2020language` 在 GPT-3 论文中遇到这一点。在多数任务上，他们
按每词元概率比较答案。在 ARC 和另外两个任务上，
他们减去同一答案在裸提示之后的对数概率
`Answer:`，因为那在开发数据上结果更好：

$$
\ell(c \mid x) - \ell(c \mid \texttt{Answer:}).
$$

该差估计问题与答案的逐点互信息（PMI）
（:numref:`subsec_mdl-pmi`）：问题把答案的
概率提高了多少。一个常见词不因常见而获益，
因为它在 `Answer:` 之后也常见。OLMES 为
ARC-Challenge 规定这条规则。每个候选需要第二次前向传播，
这正是 `uncond` 格式的用途。

我们现在对一个 cloze 提示有四条规则：求和、每词元
和每字符的比率、以及 PMI。哪一条是对的？每条都能
辩护，且它们是不同的规则。一份报告至少
要说用了哪一条。

评分器已检验、规则已列在桌面上，我们终于可以
把开头的问题交给模型。下一个单元格在 fp32 下用 Qwen3-0.6B-Base 对
植物题的四个选项评分。对每个选项
它打印两个长度、四条规则下的评分、以及
字母格式下该选项字母的对数概率，对
四个字母重新归一化。

```{.python .input #scoring-plants-rules}
%%tab pytorch
prompt, choices = d2l.format_mc(question, options)  # the plants, cloze
c = d2l.score_choices(base32, tok32, [prompt], [choices], batch_size=1,
                      return_components=True)
u = d2l.score_choices(base32, tok32, ['Answer:'], [choices], batch_size=1,
                      return_components=True)  # after the bare prompt
ll, n_tok, n_chr = (v[0].numpy() for v in (c.ll, c.n_tokens, c.n_chars))
rules = {'sum': ll, 'per token': ll / n_tok, 'per char': ll / n_chr,
         'PMI': ll - u.ll[0].numpy()}
letter_prompt, letters = d2l.format_mc(question, options, 'letter')
rules['letter'] = d2l.score_choices(base32, tok32, [letter_prompt],
                                    [letters], 'sum', batch_size=1)[0]
rules['letter'] = rules['letter'].log_softmax(-1).numpy()  # over 4 letters
print(f'{BASES[0]}, fp32, log-probabilities in nats')
print(pd.DataFrame({'tokens': n_tok, 'chars': n_chr, **rules},
                   index=options).round(3).to_string())
print(textwrap.fill('picked: ' + ', '.join(
    f'{r} {options[v.argmax()]!r}' for r, v in rules.items()), 79,
    subsequent_indent='    '))
```

二氧化碳在每条规则下都赢。模型是对的，这次
我们所有规则一致。各列显示一致是如何
产生的。在求和下 `' carbon dioxide'` 的两个词元合计为 $-7.8$ nats，
而 `' oxygen'` 的单个词元为 $-8.9$，因此更长的答案
尽管长度更长，却领先一 nat。用 :eqref:`eq_lm_norm_flip` 的
语言，每词元均值为 $-3.9$ 和 $-8.9$。它们的比值约为 2.3，楔形在
$l_a / l_b = 2$ 处结束。模型对二氧化碳的偏好足以
弥补第二个词元，虽然不多：若它认为氧气
可能性更高一点不到一 nat，求和就会选氧气，
正如我们编造的情形。

PMI 列说问题把每个
选项的概率提高 2.5 到 4.3 nats，其中二氧化碳最多。在
字母格式下模型给 B 的对数概率为 $-0.15$，即
概率约 0.86。所以开头的问题有答案，
而且这里它是同一个答案五次。不过一个条目
不能为约定定论。在 500 道考试题上规则常
分道扬镳，在 :numref:`subsec_lm_flips` 我们会遇到一个
问题从一个模型得到三个不同答案的农夫。

### 与参考评估框架的一致性

一种约定只有当它的两个实现返回
同样的数时才起作用。许多开放模型的已发表评分来自
lm-evaluation-harness，因此我们逐条目与它比较我们的评分器。我们
开始时注册的文件之一保存该框架在 Qwen3-0.6B-Base 下
对 ARC-Challenge 前 200 个测试条目的对数似然，在 fp32 下
一次一个条目计算，以及它在指标 `acc` 和
`acc_norm` 下的预测。它们对应我们的 `'sum'` 和 `'char'`。该文件
记录模型的修订版和数据集的 commit，单元格断言
两者都是我们所用的。

```{.python .input #scoring-harness-compare}
%%tab pytorch
with open(d2l.download_keyed('lm-eval-reference-arc-v1')) as f:
    ref = json.load(f)
assert ref['dataset_revision'] == re.search(  # the pinned ARC commit
    r'/resolve/([0-9a-f]{40})/', d2l.DATA_HUB['arc-challenge-test'][0])[1]
assert ref['model'] == BASES[0]
assert ref['model_revision'] == d2l.HF_REVISIONS[BASES[0]]
first200 = arc_test[:200]  # in dataset order, as the harness ran them
assert [it[0] for it in first200] == [r['id'] for r in ref['items_data']]
prompts, choices = zip(*[d2l.format_mc(q, o) for _, q, o, _ in first200])

def against_harness(c, setting):
    """Largest |ll| difference and the predictions that differ, per norm."""
    diff, n_differ = 0.0, {}
    for i, r in enumerate(ref['items_data']):
        diff = max([diff] + [abs(c.ll[i, j].item() - v)
                             for j, v in enumerate(r['ll'])])
    for norm, key in (('sum', 'pred_acc'), ('char', 'pred_acc_norm')):
        s = c.ll / (1 if norm == 'sum' else c.n_chars)
        pred = s.argmax(-1).tolist()
        bad = [(r['id'], p, r[key], (s[i, p] - s[i, r[key]]).item())
               for i, (r, p) in enumerate(zip(ref['items_data'], pred))
               if p != r[key]]
        n_differ[norm] = len(bad)
        for item, p, h, gap in bad:
            print(f'    {setting}, {norm}: {item} ours {"ABCDE"[p]}, '
                  f'harness {"ABCDE"[h]}, margin {gap:.2e}')
    print(f'{setting}: max |ll difference| {diff:.1e}; predictions that '
          f'differ: {n_differ}')
    return diff, n_differ
```

我们在 fp32 下以批次大小 1 评分同样的 200 个条目，如该框架所做，
然后在 bf16 下以批次大小 8，即下面实验的设置。为何用 bf16，
如果 fp32 是参照？这些检查点以 bf16 存储，通常
以它运行，内存为 fp32 的一半、带
:numref:`sec_lm_hf_models` 的融合核。模型应按其将被
使用的方式评分。

```{.python .input #scoring-harness-fixture}
%%tab pytorch
assert ieee_fp32()
diff, n_differ = against_harness(d2l.score_choices(
    base32, tok32, prompts, choices, batch_size=1, return_components=True),
    'fp32, batch 1')
assert diff < 2e-3 and max(n_differ.values()) <= 2
if GPU:
    against_harness(d2l.score_choices(base16, tok32, prompts, choices,
                                      return_components=True),
                    'bf16, batch 8')
    del base16
    d2l.lm_free()
```

在 fp32 下，200 个条目所有候选上的最大差
小于 $10^{-3}$ nats，且没有预测在任一规则下不同。匹配
取决于一个易错细节：`acc_norm` 除以
选项*不含*其前导空格的长度，而每个分母多一个字符
会重排几乎并列的候选。在 bf16 下结果
不同。单个对数似然移动至多 0.9 nats，每条规则下
有五个预测不同。对每个，输出打印
我们的候选相对该框架在我们评分中的领先，称之为
margin，而在全部十个条目上两个候选比
评分移动更靠近。参照仍是 fp32 文件。因此这十个条目
显示精度和批次对评分做了什么，它们
并不否定该框架。

## 运行文本的似然
:label:`subsec_lm_bpb`

一个多项选择条目用少数几个词元考察模型。语言模型
最古老的测试用文本的每个词元：
模型预测普通书写的能力如何？

### 跨分词器的每字节比特数

在 :numref:`subsec_bits-per-byte` 中，我们用每词元困惑度
测量这一点，看到它取决于词元是什么，并通过把
总惊奇度除以文本的字节数来修复。对一个 $B$
字节、被分词器切分为 $T$ 个词元的文本，

$$
\textrm{bpb} = \frac{1}{B} \sum_{t=1}^{T} -\log_2 P(x_t \mid x_{<t})
= \frac{T}{B} \log_2 \textrm{PPL},
$$
:eqlabel:`eq_lm_bpb`

其中 PPL 是每词元困惑度。困惑度为 16 的模型在一个词元上花
$\log_2 16 = 4$ 比特，若其分词器每四个字节制成一个词元，
即 $T/B = 0.25$，则每字节花 1 比特。在那个较早的
小节中分词器是我们自己的。这里问题是实际的。两个
模型家族有不同的分词器，输出层各有 151,936 和
248,320 行，它们的困惑度不能原样比较。

`d2l.bits_per_byte` 为一列文本计算 :eqref:`eq_lm_bpb`。它的
两个决定本身就是约定。第一个关乎文本的
第一个词元，它没有上下文。函数在每个文本前放一个
*文档边界词元*，`<|endoftext|>`，即那个
在这些模型的预训练数据中分隔文档的词元。它
充当上下文且不被评分，以使文本的每个字节都被评分。第二个
关乎比我们愿意处理的上下文更长的文本。它们
在重叠窗口中评分，我们在第一次
测量后回到这一点。

```{.python .input #scoring-bits-per-byte}
%%tab pytorch
#@save
def bits_per_byte(model, tokenizer, texts, ctx_len=2048, stride=None,
                  batch_size=4):
    """Bits per UTF-8 byte of texts: total negative log-likelihood in nats
    over ln 2 times the total bytes. Each text is put in Unicode NFC form
    (as Qwen's tokenizers do themselves, so the bytes counted are those
    scored), tokenized whole (no BOS) and preceded by one unscored
    document-boundary token (Qwen3: 151643, Qwen3.5: 248044); without one,
    its first tokens go unscored (see _lm_unscored_head). Windows of
    ctx_len input tokens (capped at the model's maximum input length, with
    a warning) advance by stride (default ctx_len // 2) and score every
    token once, the first window ctx_len tokens and each later one stride
    tokens, each with at least ctx_len - stride + 1 tokens of context;
    texts are scored independently. A model with a plain linear output
    layer runs its decoder on batch_size windows and projects the scored
    positions in fp32, 1,024 at a time; any other model runs one window at
    a time on its own logits."""
    import unicodedata
    texts = [texts] if isinstance(texts, str) else list(texts)
    texts = [unicodedata.normalize('NFC', str(t)) for t in texts]
    ctx_len = d2l._lm_ctx_len(model, ctx_len)
    stride = ctx_len // 2 if stride is None else stride
    if ctx_len < 1 or not 1 <= stride <= ctx_len:
        raise ValueError(f'need 1 <= stride <= ctx_len, got {stride}, '
                         f'{ctx_len}')
    b, windows, n_bytes = d2l._lm_boundary_id(tokenizer), [], 0
    for text, ids in zip(texts, d2l._lm_encode(tokenizer, texts)):
        if not ids:
            continue
        n_bytes += len(text.encode('utf-8'))
        if b is None:  # the text's first tokens have no context
            first, unscored = d2l._lm_unscored_head(tokenizer, text, ids)
            seq, n_bytes = ids, n_bytes - unscored
        else:  # the boundary token is the first one's context
            first, seq = 1, [b] + ids
        done = first - 1  # targets seq[first:done + 1] are scored
        while done < len(seq) - 1:  # inputs seq[start:end] predict
            end = min(max(ctx_len, done + 1) if done == first - 1
                      else done + stride, len(seq) - 1)
            start = max(end - ctx_len, 0)  # seq[start + 1:end + 1]
            windows.append((seq[start:end], seq[done + 1:end + 1]))
            done = end
    if not n_bytes:
        raise ValueError('no text to score')
    head = d2l._label_output_layer(model)  # a plain linear layer, or None
    if head is not None:
        W = head.weight.float()
        bias = None if head.bias is None else head.bias.float()
    size = 1 if head is None else batch_size
    device, nll = next(model.parameters()).device, 0.0
    for s in range(0, len(windows), size):
        w = windows[s:s + size]
        y = torch.tensor([t for _, ys in w for t in ys], device=device)
        with torch.inference_mode():
            if head is None:  # the model's own logits
                H = d2l._lm_cont_logits(model, [x for x, _ in w],
                                        [len(ys) for _, ys in w])
            else:  # right padding: decoder states of the scored positions
                T = max(len(x) for x, _ in w)
                X = torch.tensor([x + [0] * (T - len(x)) for x, _ in w],
                                 device=device)
                mask = (torch.arange(T, device=device) < torch.tensor(
                    [len(x) for x, _ in w], device=device)[:, None]).long()
                H = d2l._lm_unwrap(model).get_decoder()(
                    input_ids=X, attention_mask=mask,
                    use_cache=False).last_hidden_state
                H = torch.cat([H[k, len(x) - len(ys):len(x)]
                               for k, (x, ys) in enumerate(w)])
            for i in range(0, len(y), 1024):  # fp32, 1,024 at a time
                z = H[i:i + 1024].float()
                z = z if head is None else F.linear(z, W, bias)
                nll += F.cross_entropy(z, y[i:i + 1024],
                                       reduction='sum').item()
    return nll / (math.log(2) * n_bytes)
```

我们测量三个文本。第一个是 wikitext-2 的测试划分，
六十篇维基百科文章，是此类用途的标准文本。另外两个
来自第二个固定输入文件：本书两个小节的散文
以及一个画图的脚本，都写于两个模型
家族都发布之后。为何两种文本？2016 年的维基百科
对两个模型都可用，且几乎肯定是它们的预训练
数据的一部分。一个在模型训练时还不存在的文本不可能是。

```{.python .input #scoring-texts}
%%tab pytorch
with open(d2l.download_keyed('lm-heldout-texts-v1')) as f:
    HELD = {t['name']: unicodedata.normalize('NFC', t['text'])
            for t in json.load(f)['texts']}
title = re.compile(r' = [^=].* = ')  # a top-level heading starts an article;
WIKI, prev = [], ''  # it follows an empty row (text rows can match too)
for line in pd.read_parquet(d2l.download_keyed('wikitext-2-raw-test')).text:
    if prev == '' and title.fullmatch(line.rstrip('\n')):
        WIKI.append('')
    if WIKI:
        WIKI[-1] += line
    prev = line
WIKI = [unicodedata.normalize('NFC', a) for a in WIKI]
assert len(WIKI) == 60  # the articles of wikitext-2's test split
BPB_TEXTS = {'wikitext-2': WIKI, 'held-out prose': [HELD['prose']],
             'held-out code': [HELD['code']]}
for name, texts in BPB_TEXTS.items():
    print(f'{name}: {len(texts)} text(s), '
          f'{sum(len(t.encode("utf-8")) for t in texts):,} bytes')
```

维基百科文本有 1.3 百万字节，两个留出文本 68,000 和
56,000。在信任该函数之前，我们把它与一个慢参照比较，
该参照窗口接窗口计算完整 logits，并统计每个词元
被评分多少次。

```{.python .input #scoring-bpb-check}
%%tab pytorch
def naive_nll(model, tok, text, ctx_len, stride):
    """Total NLL in nats from full logits, window by window as
    bits_per_byte places them, and how often each position is scored."""
    seq = [d2l._lm_boundary_id(tok)] + tok(text, add_special_tokens=False
                                       ).input_ids
    nll, times, done = 0.0, np.zeros(len(seq), dtype=int), 0
    while done < len(seq) - 1:
        end = min(ctx_len if done == 0 else done + stride, len(seq) - 1)
        start = max(end - ctx_len, 0)  # seq[start:end] predicts the next
        with torch.inference_mode():
            z = model(torch.tensor([seq[start:end]], device=model.device))
        lp = z.logits[0].float().log_softmax(-1).cpu()
        t = torch.arange(done + 1, end + 1)  # the targets scored here
        nll -= lp[t - 1 - start, torch.tensor(seq)[t]].sum().item()
        times[t] += 1
        done = end
    return nll, times

assert ieee_fp32()
ids = tok32(HELD['prose'], add_special_tokens=False).input_ids
for n, ctx_len, stride in ((300, 512, 512), (3000, 512, 256)):
    text = tok32.decode(ids[:n])
    bpb = d2l.bits_per_byte(base32, tok32, text, ctx_len, stride)
    nll, times = naive_nll(base32, tok32, text, ctx_len, stride)
    full = nll / (math.log(2) * len(text.encode('utf-8')))
    assert times[0] == 0 and (times[1:] == 1).all()  # the reference scores
    # each token once, so matching it to 1e-6 tests bits_per_byte's windows
    print(f'{len(times) - 1:,} tokens, ctx {ctx_len}, stride {stride}:')
    print(f'    bpb {bpb:.6f}, full logits {full:.6f}, relative difference '
          f'{abs(bpb - full) / full:.1e}')
    assert abs(bpb - full) / full < 1e-6
del base32
d2l.lm_free()
```

两次运行都与参照一致到七位，单元格中的
断言确认参照每个词元评分一次、边界
词元从不。下一个单元格是管线：两个助手
组装一行结果，并把这次运行与注册表比较。

```{.python .input #scoring-bpb-def}
%%tab pytorch
def bpb_row(model_id, model, tok, text, ctx_len, stride):
    """Tokens, bytes, token perplexity and bits per byte of BPB_TEXTS[text]."""
    texts = BPB_TEXTS[text]
    T = sum(map(len, tok(texts, add_special_tokens=False).input_ids))
    B = sum(len(t.encode('utf-8')) for t in texts)
    bpb = d2l.bits_per_byte(model, tok, texts, ctx_len, stride)
    nll = bpb * math.log(2) * B  # nats
    vocab = d2l._lm_unwrap(model).config.get_text_config().vocab_size
    return dict(model=model_id, vocab=vocab,  # rows of the output layer
                boundary=d2l._lm_boundary_id(tok), text=text, ctx=ctx_len,
                stride=stride, T=T, B=B, nll=nll, bpb=bpb,
                ppl_tok=math.exp(nll / T))

def bpb_agreement(rows):
    """This run's rows against the registered table."""
    key = ARTIFACTS['bpb'][0]
    path = d2l.lm_registered(key)
    if path is None:
        return print(f'{key} is not registered yet')
    both = pd.DataFrame(rows).merge(pd.read_csv(path), suffixes=('', '_reg'),
                                    on=['model', 'text', 'ctx', 'stride'])
    print(f'{len(both)} of {len(rows)} rows in {key}; max |bpb '
          f'difference| {(both.bpb - both.bpb_reg).abs().max():.1e}')

def bpb_table(rows):
    """This run's rows if it regenerates the table, else the registered
    one."""
    return pd.DataFrame(rows) if 'bpb' in RERUN else pd.read_csv(
        result('bpb'))
```

现在是测量：两个 base 模型在三个文本上，窗口为 2,048
个词元。对每一对，表给出词元数 `T` 和字节数
`B`、每字节词元数 `tpb`、每词元困惑度和每
字节比特数。

```{.python .input #scoring-bpb-models}
%%tab pytorch
bpb_rows = []
if GPU:
    for m in BASES:
        model, tok = d2l.load_hf(m)
        bpb_rows += [bpb_row(m, model, tok, t, 2048, 1024) for t in BPB_TEXTS]
        del model
        d2l.lm_free()
    bpb_agreement(bpb_rows)
bpb = bpb_table(bpb_rows).assign(model=lambda d: d.model.str.removeprefix(
    'Qwen/'), tpb=lambda d: d['T'] / d['B'])  # tokens per byte
for m, d in bpb.groupby('model', sort=False):
    print(f'{m}: boundary token {d.boundary.iloc[0]}, output layer of '
          f'{d.vocab.iloc[0]:,} rows')
main = bpb[(bpb.ctx == 2048) & (bpb.stride == 1024)]
print(main.set_index(['text', 'model'])[['T', 'B', 'tpb', 'ppl_tok', 'bpb']]
      .round(3).to_string())
tpb = main.pivot(index='text', columns='model', values='tpb')
print('tokens per byte, Qwen3 over Qwen3.5:')
for text, r in (tpb[BASES[0][5:]] / tpb[BASES[1][5:]]).items():
    print(f'    {text}: {r:.3f}')
```

在加载器的报告下，第一行说这次运行把
六个注册行重现到约四位小数。现在是表。先考虑
Qwen3-0.6B-Base 在散文和代码上的两行。它在
代码上的困惑度为 3.4，是它在散文上 10.5 的三分之一，这似乎说
代码更容易三倍。但代码每字节 0.36 个词元、散文 0.26，因此在
代码上模型把它的比特花在更多更小的词元上：每字节 0.64 比特
对 0.88。代码容易约四分之一。即使对一个模型一个
分词器，两个文本上的困惑度也不可比。

两个模型之间，分词器比它们的词表大小
暗示的更接近。在维基百科和我们的散文上，它们每字节词元数
一致到约 1%，而困惑度和每字节比特数
说同一件事。在代码上 Qwen3 的分词器需要约 4% 更少的词元。那里
困惑度 3.41 和 3.63，每词元比特差 5%，而
每字节比特数 0.64 和 0.71 差 10%：每
词元的比较显示差距的一半。在这张表里两个指标
从不把模型排得不同，所以没有戏剧性的事发生。转换仍是
我们有权做的唯一比较。

另一个比较诱人要得出结论。在维基百科上两个模型得分都近
0.81，低于我们散文上的 0.88 和 0.87。把那个
差异称为记忆很诱人，而我们应当抵制。两个文本一次差在
两方面。一个可用于训练、另一个不可用，
一个是百科全书、另一个是关于 GPU 的教科书。单个
比较无法分离这两种效应。

### 滑动窗口

模型一次读有限数量的词元，而多数维基百科
文章更长。因此 `bits_per_byte` 在 `ctx_len` 词元的窗口中
评分长文本，窗口按 `stride` 个词元前进。第一个窗口
评分其所有词元。每个后续窗口只评分其最后 `stride` 个词元，
并把它们之前的词元用作上下文，以使每个词元评分一次。

一个小例子显示模式。设文本在边界词元 $t_0$ 之后
有十个词元 $t_1, \ldots, t_{10}$，`ctx_len` 4、
`stride` 2。第一个窗口读 $t_0, \ldots, t_3$ 并评分 $t_1$ 到
$t_4$。第二个读 $t_2, \ldots, t_5$ 并评分 $t_5$ 和 $t_6$，
第三个评分 $t_7$ 和 $t_8$，第四个 $t_9$ 和 $t_{10}$。十个词元
各评分一次，来自四个四位的窗口。

一般地，模型为 $T$ 个被评分词元处理约 $T \cdot \texttt{ctx\_len} /
\texttt{stride}$ 个位置。半窗步幅
使工作翻倍，而作为回报，第一个窗口之后没有词元
从不足半窗的上下文预测。这有多重要？我们用
Qwen3-0.6B-Base 在两个窗口长度上评分维基百科，每个
配一个等于整窗的步幅和半窗的步幅。

```{.python .input #scoring-bpb-windows}
%%tab pytorch
WINDOWS = [(512, 512), (512, 256), (2048, 2048)]  # (ctx, stride)
if GPU:
    model, tok = d2l.load_hf(BASES[0])
    rows = [bpb_row(BASES[0], model, tok, 'wikitext-2', c, s)
            for c, s in WINDOWS]
    del model
    d2l.lm_free()
    bpb_agreement(rows)
    bpb_rows += rows
    if 'bpb' in RERUN:
        d2l.lm_save_rerun(ARTIFACTS['bpb'][1], lambda path: pd.DataFrame(
            bpb_rows).to_csv(path, index=False, float_format='%.10g'))
bpb = bpb_table(bpb_rows)
w = bpb[(bpb.model == BASES[0]) & (bpb.text == 'wikitext-2')]
print(w.assign(step=np.where(w.stride == w.ctx, 'stride = ctx',
                             'stride = ctx/2'))
      .pivot(index='ctx', columns='step', values='bpb').round(4))
```

同一模型在同一文本上得分在每字节 0.81 和 0.93 比特之间。
用不重叠的 512 词元窗口，每个窗口的前几个词元
从几乎没有预测，评分比用同样长度的
重叠窗口高 0.06。更长的窗口和重叠
窗口都给一个词元更多上下文，且都降低评分。窗口
设置和边界词元一样，是约定的一部分，而一份
不带它们的每字节比特数就不能与另一份比较。

## 生成的回答
:label:`subsec_lm_generative`

到目前为止模型一个字也没写。我们比较了
我们提供的文本的概率。语言模型的多数用途不同：
模型写，而某人必须决定它写的是否对。对
自由文本，有重叠度量如 chrF 和 BLEU
（:numref:`sec_seq2seq`），它们数输出与参照
共享的字符或词序列，对两者别无所知。对一个有
明确答案的任务我们可以做得更好。我们在输出中找到答案
并与答案键比较。找到它才是棘手之处。

### 答案提取

GSM8K 的第一个训练题写道：Natalia 四月卖给 48 个朋友发夹，
五月卖出数量的一半；她一共卖了多少？
一个被问到这个的模型不回复 `72`。它回复一段话，
而段落某处是它所指的数。找到
这个数的函数称为*提取器*，或解析器。GSM8K
的参照解答以诸如 `#### 72` 的一行结尾，而 `d2l.extract_answer` 按此
顺序在三处找数：最后一个 `####` 之后，最后一个
“the answer is”之后，并且除非 `strict=True`，在文本末尾，
那里取所有数中的最后一个。用 `kind='boxed'` 时它返回
最后一个括号匹配的 `\boxed{...}` 的内容，即我们稍后要求字母时所用的形式。

```{.python .input #scoring-extract-answer}
%%tab pytorch
#@save
def extract_answer(text, kind='gsm8k', strict=False):
    """The answer a generated text commits to, as a string, or None.
    'gsm8k': the first number after the last '####', else after the last
    'the answer is' (any case), else, unless strict, the last number in the
    text; commas and '$' are removed and the number is normalized ('1,000'
    and '1000.00' give '1000', '-0.50' and '−0.50' give '-0.5'); a hyphen
    right after a letter, digit or point is not a sign ('10-15' gives
    '15'). 'boxed': the content
    of the last \\boxed{...} whose braces match, stripped."""
    if kind == 'boxed':
        found, i = None, text.find('\\boxed{')
        while i != -1:
            depth = 0
            for j in range(i + 6, len(text)):  # from the opening brace
                depth += {'{': 1, '}': -1}.get(text[j], 0)
                if depth == 0:
                    found = text[i + 7:j].strip()
                    break
            i = text.find('\\boxed{', i + 1)
        return found or None
    if kind != 'gsm8k':
        raise ValueError(f'unknown kind: {kind!r}')
    from decimal import Decimal
    number = re.compile(r'(?:(?<![\w.])[-\u2212])?\$?'  # sign, not hyphen
                        r'(?:\d[\d,]*(?:\.\d+)?|\.\d+)')

    def normalize(s):
        d = Decimal(s.translate({ord(','): None, ord('$'): None,
                                 0x2212: '-'}))
        if d == d.to_integral_value():
            return str(int(d))
        return format(d.normalize(), 'f')
    for marker in ('####', 'the answer is'):
        ends = [k.end() for k in re.finditer(re.escape(marker), text, re.I)]
        m = number.search(text, ends[-1]) if ends else None
        if m:
            return normalize(m.group())
    found = None if strict else number.findall(text)
    return normalize(found[-1]) if found else None
```

十二个字符串显示规则所做的事。

```{.python .input #scoring-extract-check}
%%tab pytorch
cases = [  # (text, kind, expected)
    ('so she has 18 left.\n#### 18', 'gsm8k', '18'),
    ('#### 1,234', 'gsm8k', '1234'),
    ('The total is $1,000.', 'gsm8k', '1000'),
    ('The temperature drops to -7 degrees.\n#### -7', 'gsm8k', '-7'),
    ('He pays 3.50 each, 2 times: 7.00.', 'gsm8k', '7'),
    ('The answer is 42.', 'gsm8k', '42'),
    ('the answer is 12, not 15 as first thought', 'gsm8k', '12'),
    ('First 5 apples, then 3 more, so 8 apples in all', 'gsm8k', '8'),
    ('I cannot tell from the question.', 'gsm8k', None),
    (r'So \boxed{B}, or perhaps \boxed{C}.', 'boxed', 'C'),
    (r'\boxed{ \frac{1}{2} }', 'boxed', r'\frac{1}{2}'),
    (r'The letter is B.', 'boxed', None)]
for text, kind, want in cases:
    got = d2l.extract_answer(text, kind)
    assert got == want, (text, got, want)
    print(f'{kind:5s} {got!s:12s} {text[:48]!r}')
```

一个标记胜过位置：第七个字符串给出 12，尽管 15
在后。没有标记时取最后一个数，这对
苹果是对的，而对一个以对别的东西的
评论结尾的解答是错的。

为在真实输出上看提取器工作，我们需要真实输出。我们让
我们的模型对解 100 个 GSM8K 题。每个提示是一个
`chat_multi` 版式（:numref:`subsec_lm_formats`）的对话，其中每个
演示是它自己的一个用户轮和一个助手轮：前
四个训练题及其参照解答，然后是问题。该
单元格打印第一个提示，Qwen3-0.6B 如何收到它。它还
定义我们将比较的三个提取器：一个只接受
`####` 行的，严格的那个，以及带最后数
回退的默认那个。

```{.python .input #scoring-gsm8k-prompts}
%%tab pytorch
GSM_DEMOS = [(q, re.sub(r'<<[^>]*>>', '', a))  # calculator notes removed
             for q, a in zip(gsm_train.question[:4], gsm_train.answer[:4])]
GSM_PROMPTS = [d2l.fewshot_prompt(GSM_DEMOS, q, template='chat_multi')
               for q in gsm_test.question.iloc[GSM_IDS]]
GSM_GOLD = [d2l.extract_answer(a) for a in gsm_test.answer.iloc[GSM_IDS]]
GSM_SAMPLER = dict(chat=True, enable_thinking=False, strategy='sample',
                   temperature=0.7, p=0.8, k=20, max_new_tokens=320)

def hash_only(text):
    """The number after the last '####', GSM8K's answer line, or None."""
    found = re.findall(r'####\s*(\$?-?[\d,]*\.?\d+)', text)
    return d2l.extract_answer('#### ' + found[-1]) if found else None

EXTRACTORS = {'#### only': hash_only,
              'strict': lambda text: d2l.extract_answer(text, strict=True),
              'last number': d2l.extract_answer}
tok = transformers.AutoTokenizer.from_pretrained(
    PAIR[0], revision=d2l.HF_REVISIONS[PAIR[0]])
text = tok.apply_chat_template(GSM_PROMPTS[0], tokenize=False,
                               add_generation_prompt=True,
                               enable_thinking=False)
first = text.index('<|im_end|>', text.index('<|im_start|>assistant')) + 11
last = text.rindex('<|im_start|>user')  # the question
for line in (text[:first] + '[three more demonstrations]\n' +
             text[last:]).split('\n'):
    print(textwrap.fill(line, 79))
```

以 `enable_thinking=False` 产生的空 think 块结尾
的提示（:numref:`subsec_lm_templates`）。演示的解答以
`#### 72` 及其类结尾，因此模仿它们的模型会写出这样的一行。

对每个问题，我们为每个模型采样抽取八个解答，用
$j$ 作为每题第 $j$ 个样本的种子，至多 320 个新词元。采样器
设置是 Qwen3 模型卡为无思考
回答所推荐的。两个模型都用它们，尽管 Qwen3.5-0.8B
的卡为该模型推荐其他。这 1,600 个文本是
下面各小节所读的*样本池*。

生成它们是昂贵的一步，因此该单元格加载注册的样本池，
除非 `D2L_RERUN` 要求一个新的。

```{.python .input #scoring-gsm8k-pool}
%%tab pytorch
def gsm_records(model_id, gens, j):
    return [dict(model=model_id, revision=d2l.HF_REVISIONS[model_id],
                 problem_id=int(i), sample_idx=j, seed=j,
                 settings=GSM_SAMPLER, text=g.text,
                 n_tokens=len(g.token_ids), finish_reason=g.finish_reason,
                 **{'answer_' + k: f(g.text) for k, f in
                    zip(['hash', 'strict', 'loose'], EXTRACTORS.values())},
                 gold=gold, correct=EXTRACTORS['strict'](g.text) == gold)
            for i, g, gold in zip(GSM_IDS, gens, GSM_GOLD)]

if 'gsm8k-samples' in RERUN:
    records, tic = [], time.time()
    for m in PAIR:
        model, tok = d2l.load_hf(m)
        for j in range(8):  # sample j of every problem, with seed j
            records += gsm_records(m, d2l.generate(
                model, tok, GSM_PROMPTS, seed=j, batch_size=50,
                **GSM_SAMPLER), j)
        del model
        d2l.lm_free()
    print(f'{len(records):,} samples in {(time.time() - tic) / 60:.1f} '
          f'min, {d2l.lm_peak()}')
    key, file = ARTIFACTS['gsm8k-samples']
    d2l.lm_save_rerun(file, lambda path: d2l.write_jsonl(path, records))
    path = d2l.lm_registered(key)
    if path is not None:
        both = pd.DataFrame(records).merge(
            d2l.read_jsonl(path), on=['model', 'problem_id', 'sample_idx'])
        print(f'texts as in {key}: {(both.text_x == both.text_y).sum()} '
              f'of {len(both)}')
pool = d2l.read_jsonl(result('gsm8k-samples'))
assert all(s == GSM_SAMPLER for s in pool.settings)  # as the pool records
print('sampler of the pool:')
for k, v in GSM_SAMPLER.items():
    print(f'    {k}={v}')
print(pd.DataFrame({
    'samples': pool.groupby('model').size(),
    'cut at the budget': (pool.finish_reason == 'length').groupby(
        pool.model).mean().round(3),
    'mean tokens': pool.groupby('model').n_tokens.mean().round(0)}))
```

Qwen3-0.6B 的解答平均约 150 个词元，其中
不到 5% 触及 320 的预算。Qwen3.5-0.8B 写更长的解答，
22.5% 的样本在结束前被截断。记住这个数。一个被
截断的解答没给出答案，因此我们为
Qwen3.5-0.8B 在这个池上测量的一切部分地是我们预算的测量。一个
为一个模型典型解答两倍的预算对另一个太紧。这
是这个池的缺陷，而对稍后的 ARC 问题我们设定预算，
使很少回复触及它们。

现在我们用三个提取器读同样的 1,600 个文本，并把每个
结果与参照答案比较。

```{.python .input #scoring-extractors}
%%tab pytorch
answers = pd.DataFrame({name: pool.text.map(f)
                        for name, f in EXTRACTORS.items()})
right = answers.apply(lambda col: col == pool.gold)
print(right.groupby(pool.model).mean().round(3))
differ = answers.nunique(axis=1, dropna=False) > 1
print(f'extractors disagree on {differ.sum()} of {len(pool):,} generations')

def strict_source(text):
    """Where the strict extractor reads its number: on a '####' line that
    starts with it, bold or not (GSM8K's answer line), on a '####' line
    with words first (a markdown heading, '#### Final Answer: **52**'),
    after 'the answer is', or nowhere (None)."""
    ends = [k.end() for k in re.finditer('####', text)]
    rest = text[ends[-1]:] if ends else ''
    if re.search(r'\d', rest):
        return ('#### N' if re.match(r'[\s*]*\$?-?\.?\d', rest)
                else '#### heading')
    return ('the answer is' if d2l.extract_answer(text, strict=True)
            else None)

def bold_or_boxed(text):
    """Whether the text's last number sits in a **bold** span or a box."""
    found = list(re.finditer(r'\d[\d,]*', text))
    line = text[:found[-1].start()].split('\n')[-1] if found else ''
    return line.count('**') % 2 == 1 or '\\boxed{' in line

source = pool.text.map(strict_source).rename('read at')
print('strict answers by where they are read (correct ones in brackets):')
where = right.strict.groupby([pool.model, source]).agg(['size', 'sum'])
print((where['size'].astype(str) + ' (' + where['sum'].astype(str) + ')')
      .unstack(fill_value='0 (0)'))
only = right['last number'] & ~right['strict']  # credited by the fallback
capped = pool.finish_reason == 'length'
print(pd.DataFrame({'fallback alone credits': only, 'number in bold or box':
                    only & pool.text.map(bold_or_boxed), 'reply cut at budget':
                    only & capped}).groupby(pool.model).sum().to_string())
```

Qwen3-0.6B 的准确率是 0%、6% 或 42%，Qwen3.5-0.8B 是 9%、
9% 或 45%，仅取决于提取器。提取器在
十个文本中超过九个上不一致。

发生了什么？第二张表说严格提取器在何处找到它的
数。Qwen3.5-0.8B 模仿演示，在其 800 个样本中
写 `#### N` 一行 131 次。Qwen3-0.6B 这样做一次。它偏好以
诸如 `#### Final Answer: **52**` 的 markdown 标题结尾，
其中恰好含四个井号，而严格
提取器据此偶然读出它的 121 个答案。

两个模型的多数解答以另一种方式结尾，结果在
粗体或框中。最后数回退比严格
提取器每个模型多计约 280 个解答，其中十个中九个
把它的数放在粗体或框中：模型已承诺一个答案，用
我们未要求的格式。相反的错误也存在。对 2 个
和 13 个被计数的解答，文本在预算处被截断，因此
模型未完成，而它写出的最后一个数
恰好等于答案。

因此严格解析器把知识和对格式的服从
一起测量，而宽松的能为从未给出的答案
给分。这里第一个错误远大于第二个。无论哪种
方式，解析器是指标的一部分，而一个 GSM8K 准确率
在我们知道哪个解析器产生它之前意义不大。

### 样本池
:label:`subsec_lm_passk`

采样每次返回不同的解答，因此每题一个样本
是噪声测量，而我们的池有八个。我们应从
若干样本报告什么？这取决于谁会用它们。*pass@k* 是
至少一个 $k$ 样本正确的概率，这对能
识别正确解答的用户算数。*多数投票*的
准确率对必须承诺一个答案的用户算数。我们按此
顺序取它们。

两者都需要区间，从此往后所有区间由
函数 `boot` 计算。它重抽样单位，这里的题目、稍后的
条目，10,000 次有放回，返回均值连同
重抽样均值中央 95%（:numref:`subsec_mdl-bootstrap`）。给定
两个数组，它逐单位重抽样它们的差，使
区间成为配对的，正如 :numref:`subsec_lm_grid`。该函数是
占位: :numref:`sec_lm_eval_suites` 构建正确的工具，并问
这样的区间假设了什么。

```{.python .input #scoring-boot}
%%tab pytorch
@functools.cache  # the same resamples for every statistic over n units
def boot_counts(n, n_boot=10_000, seed=0):
    """(n_boot, n) resampling counts: how often each unit is drawn."""
    return np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n),
                                                   size=n_boot)

def boot(a, b=None, n_boot=10_000, seed=0):
    """Mean of a, or of a - b paired by unit, and its 95% percentile
    interval over n_boot resamples of the units."""
    d = np.asarray(a, float) - (0 if b is None else np.asarray(b, float))
    means = boot_counts(len(d), n_boot, seed) @ d / len(d)
    return d.mean(), *np.percentile(means, [2.5, 97.5])

def show(e, digits=3):  # (mean, lo, hi) as text
    return f'{e[0]:.{digits}f} [{e[1]:.{digits}f}, {e[2]:.{digits}f}]'
```

#### 无偏 pass@k 估计量

pass@k 源自代码生成，那里一个程序可被测试，而用户只要
任一次尝试通过就满意。若样本
相互独立且每个以概率 $p$ 正确，pass@k 为 $1 -
(1-p)^k$。我们不知道 $p$。我们有 $n$ 个样本，其中 $c$ 个正确，
显然的估计把 $c/n$ 放在 $p$ 的位置。我们称 $1 - (1 -
c/n)^k$ 为 *plug-in* 估计。它是有偏的，而
:citet:`Chen.Tworek.Jun.ea.2021` 用一个更好的。考虑从
我们的 $n$ 个样本中选 $k$ 个的所有 $\binom{n}{k}$ 种方式，取
含一个正确样本的方式的比例：

$$
\hat U(n, c, k) = 1 - \binom{n-c}{k} \Big/ \binom{n}{k}.
$$
:eqlabel:`eq_lm_passk`

被减去的比例是仅由错误样本构成的子集的份额。
最小有趣情形下我们有 $n = 4$ 个样本，
$c = 1$ 个正确，$k = 2$。六对中三对避开正确
样本，因此 $\hat U = 1 - 3/6 = 0.5$，而 plug-in 估计为
$1 - (3/4)^2 = 0.4375$。

**命题.** 设 $n$ 个样本相互独立，每个以
概率 $p$ 正确。则 $\mathbb{E}[\hat U] = 1 - (1-p)^k$。

**证明.** 任何固定的 $k$ 个样本的子集由 $k$ 个独立
样本组成，因此它以概率 $1 - (1-p)^k$ 含一个正确的。估计量
$\hat U$ 是这些指示量在所有子集上的平均，而
平均有其各项的期望。$\blacksquare$

另一方面，plug-in 估计从不超过 $\hat U$，且它
更小，除非 $k = 1$、$c = 0$ 或 $c = n$
（练习 :exref:`ex_lm_scoring-plugin`）。有一个朴素的理由。
plug-in 估计描述从 $n$ 个样本中*有*
放回地抽 $k$ 个，一次抽取可能浪费在我们已有的样本上。
估计量 $\hat U$ 无放回地抽。为计算，该比例
更好写为 $\prod_{i=n-c+1}^{n} (1 - k/i)$，一个 $c$ 个
因子的乘积，从不形成大二项式系数，而 `d2l.pass_at_k`
这样求值 :eqref:`eq_lm_passk`。

#### 估计量的方差

$\hat U$ 对一个题目有多精确？正确样本数 $c$
是二项的，因此方差是有限和，

$$
\textrm{Var}[\hat U] = \sum_{c=0}^{n} \binom{n}{c} p^c (1-p)^{n-c}\,
\hat U(n, c, k)^2 - \bigl(1 - (1-p)^k\bigr)^2,
$$
:eqlabel:`eq_lm_passk_var`

即均方减去均值的平方。两种情形可手算
检验。$k = 1$ 时估计量为 $c/n$，方差 $p(1-p)/n$。$k = n$
时它是任一样本正确则为 1 否则为 0，一个
方差 $(1-p)^n \bigl(1 - (1-p)^n\bigr)$ 的抛硬币。`d2l.pass_at_k_variance`
对任意 $k$ 求值该和。

```{.python .input #scoring-pass-at-k}
%%tab pytorch
#@save
def pass_at_k(n, c, k):
    """Unbiased pass@k from n samples of which c are correct: the
    probability that k of them, drawn without replacement, include a
    correct one, 1 - C(n - c, k) / C(n, k), in the product form
    1 - prod_{i = n - c + 1}^{n} (1 - k / i). Integer arrays broadcast."""
    n, c, k = np.broadcast_arrays(*(np.asarray(v) for v in (n, c, k)))
    if not all(np.issubdtype(v.dtype, np.integer) for v in (n, c, k)):
        raise TypeError('n, c and k must be integers')
    for bad, msg in ((c < 0, 'c < 0'), (c > n, 'c > n'), (k < 1, 'k < 1'),
                     (k > n, 'k > n')):
        if np.any(bad):
            raise ValueError(f'pass_at_k needs 0 <= c <= n, 1 <= k <= n: '
                             f'{msg}')
    out = np.empty(n.shape)
    for idx in np.ndindex(n.shape):
        ni, ci, ki = int(n[idx]), int(c[idx]), int(k[idx])
        out[idx] = 1.0 if ni - ci < ki else 1.0 - np.prod(
            1.0 - ki / np.arange(ni - ci + 1, ni + 1))
    return float(out) if out.ndim == 0 else out

#@save
def pass_at_k_variance(n, p, k):
    """Variance of pass_at_k(n, c, k) when c ~ Binomial(n, p): the sum over
    c of Binomial(c; n, p) (U(n, c, k) - (1 - (1 - p)^k))^2."""
    if not 0 <= p <= 1 or not 1 <= k <= n:
        raise ValueError(f'need 0 <= p <= 1 and 1 <= k <= n: {n}, {p}, {k}')
    if p in (0, 1):
        return 0.0
    c = np.arange(n + 1)
    log_pmf = (math.lgamma(n + 1) - np.array([math.lgamma(i + 1) + math.lgamma(
        n - i + 1) for i in c]) + c * math.log(p) + (n - c) * math.log1p(-p))
    U = pass_at_k(np.full(n + 1, n), c, np.full(n + 1, k))
    return float(np.sum(np.exp(log_pmf) * (U - (1 - (1 - p) ** k)) ** 2))
```

我们检验最小情形，并为一个题目评估
均值、方差和 plug-in 估计的偏差，该题目有 $n = 20$ 个样本，$p = 0.3$、
$k = 5$。

```{.python .input #scoring-passk-check}
%%tab pytorch
print(f'pass@2 from n=4, c=1: {d2l.pass_at_k(4, 1, 2):.4f}; '
      f'plug-in: {1 - (1 - 1 / 4) ** 2:.4f}')
n, p, k = 20, 0.3, 5
mean = 1 - (1 - p) ** k
var = d2l.pass_at_k_variance(n, p, k)
c = np.arange(n + 1)
pmf = np.array([math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in c])
plug = np.sum(pmf * (1 - (1 - c / n) ** k))
print(f'n={n}, p={p}, k={k}: mean {mean:.5f}, variance {var:.6f} '
      f'(sd {var ** 0.5:.4f}), plug-in mean {plug:.5f} '
      f'(bias {plug - mean:+.4f})')
```

一个题目一样本解出概率 0.3，有 20 个样本时，
pass@5 为 0.83，plug-in 估计平均偏低 0.036。不过
看标准差：一个题目 0.13。无论我们
估计得多仔细，单个题目告诉我们不多，
这就是为什么基准测试有很多。

#### 多数投票

pass@k 描述一个能识别正确样本的用户，比如
运行测试。对一个算术题没人给我们这样的测试。若我们
必须承诺一个答案，自然的规则是取多数
样本一致的那个答案。这是*多数投票*，对采样的解答
以 self-consistency 之名 :cite:`wang2023self`。我们称 maj@8 为
在我们八个样本上投票的准确率。两个量在
构造上不同。若多数答案正确则某样本正确，
因此 pass@8 在每个题目上至少是 maj@8。它可以大得多：
七个一致答错的答案中有一个正确样本通过，而
输掉投票。

下一个单元格首先确定每个样本*承诺*哪个答案。
在其预算处被截断的样本不承诺任何。一个完成的样本承诺
`d2l.extract_answer` 读出的，包括回退，因为我们刚看到
回退大多读出粗体和框中的答案。一个没有
答案的样本对 pass@k 是错的，不投票。所有区间重抽样
100 个题目。

```{.python .input #scoring-passk-pool}
%%tab pytorch
K = [1, 2, 4, 8]
# The answer a sample commits to: as for ARC, a reply cut at its token
# budget commits to none, and a finished one to the number extract_answer
# reads (its last-number fallback reads the bold or boxed final numbers)
pool['answer'] = [None if f == 'length' else d2l.extract_answer(t)
                  for t, f in zip(pool.text, pool.finish_reason)]
pool['solved'] = pool.answer == pool.gold

def majority(answers):
    """The most frequent answer, ties to the first one sampled; samples
    that commit to no answer (None) do not vote."""
    voted = [a for a in answers if isinstance(a, str)]
    counts = collections.Counter(voted)
    return max(voted, key=counts.__getitem__) if voted else None

est, rows = {}, {}
for m in PAIR:
    g = pool[pool.model == m].sort_values('sample_idx').groupby('problem_id')
    solved = g.solved.sum().to_numpy()  # solving samples of 8, per problem
    maj = (g.answer.agg(majority) == g.gold.first()).to_numpy(float)
    assert (d2l.pass_at_k(8, solved, 8) >= maj).all()
    for k in K:
        est[m, k] = boot(d2l.pass_at_k(8, solved, k))
        est[m, k, 'plug-in'] = np.mean(1 - (1 - solved / 8) ** k)
    est[m, 'maj'] = boot(maj)
    rows[m[5:]] = {**{f'pass@{k}': show(est[m, k]) for k in K},
                   **{f'plug-in@{k}': f'{est[m, k, "plug-in"]:.3f}'
                      for k in K},
                   'maj@8': show(est[m, 'maj']),
                   'maj@8 - pass@1': show(boot(maj, d2l.pass_at_k(8, solved,
                                                                  1))),
                   'answers per problem': f'{g.answer.count().mean():.2f}'}
print(pd.DataFrame(rows).to_string())
```

让我们读 Qwen3-0.6B 的那一列。单个样本
41% 的时候对，而对 70% 的题目八个中至少一个对。（
$k = n = 8$ 时无偏估计就是有正确样本的题目的份额。）
plug-in 估计说 64%，低六个点。八个样本的投票
在 48% 的题目上对，比单个样本多约 7 个点
（区间从 2 到 11）。对 Qwen3.5-0.8B 投票
增益约 12 个点（7 到 18），尽管平均只有其八个样本中的 6.2 个
承诺一个答案，对 Qwen3-0.6B 是 7.6。投票有帮助，
而它只用样本本身。它还低于 pass@8 16 到 22 个点：
在那么多题目上一个正确解答在池中而
投票没找到它。如何在样本中更好地选择是
:numref:`chap_lm_reasoning` 的主题。至于两个模型，这个池
无法分辨它们，我们记得 Qwen3.5-0.8B 中超过
五分之一的样本被截断且算作错。

图显示同样的数对着 $k$。实线是
无偏估计及其跨题目的带。虚线是
plug-in 估计，随 $k$ 增长落得更远，而菱形
标出八个样本上的多数投票。

```{.python .input #scoring-passk-figure}
%%tab pytorch
ax = d2l.plot_intervals(
    K, {m[5:]: tuple(np.array([est[m, k] for k in K]).T) for m in PAIR},
    'k', 'pass@k', kind='band', xscale='log2', marks={
        'plug-in': ('--', {m[5:]: (K, [est[m, k, 'plug-in'] for k in K])
                           for m in PAIR}),
        'maj@8': ('D', {m[5:]: ([8], [est[m, 'maj'][0]]) for m in PAIR})})
ax.legend(loc='upper left', bbox_to_anchor=(1, 1), frameon=False);
```

#### 题内与题间方差

图中的带很宽，约八个点两侧。每题更多的
样本能收窄它们吗？$M$ 个题目上 $\hat U_i$ 的均值
有两个原因不确定。每个 $\hat U_i$ 只靠
题目 $i$ 的 $n$ 个样本，而题目难度不同、且我们只抽了 $M$ 个
它们。若 $p_i$ 是一个样本解出题目 $i$ 的概率，
方差全分解（:numref:`subsec_mdl-conditional-expectation`）把
两者分开：

$$
\textrm{Var}\Bigl[\frac{1}{M} \sum_{i=1}^{M} \hat U_i\Bigr]
= \frac{1}{M} \Bigl( \mathbb{E}\bigl[\textrm{Var}[\hat U_i \mid p_i]\bigr]
+ \textrm{Var}\bigl[1 - (1-p_i)^k\bigr] \Bigr).
$$

第一项是 :eqref:`eq_lm_passk_var` 在题目上的平均。它是
*题内*方差，随 $n$ 增长而缩小。第二项是
*题间*方差，与 $n$ 完全无关。该单元格
从 $\hat U_i$ 的散布估计总量，并从
公式估计题内部分。$k = 1$ 时题目 $i$ 的题内方差为 $p_i
(1-p_i)/n$。设 $\hat p_i = c_i/n$，则 $\hat p_i (1 - \hat
p_i)/(n-1)$ 无偏估计它，这就是为什么代码除以 7
而非 8。$k = 4$ 时该单元格把 $\hat p_i$ 放在 $p_i$ 的位置，
这只是近似对。

```{.python .input #scoring-passk-variance-split}
%%tab pytorch
shares = []
for m in PAIR:
    solved = pool[pool.model == m].groupby('problem_id').solved.sum()
    M, p = len(solved), solved.to_numpy() / 8
    for k in (1, 4):
        total = d2l.pass_at_k(8, solved.to_numpy(), k).var(ddof=1) / M
        within = (p * (1 - p) / 7 if k == 1 else  # unbiased at k = 1
                  np.array([d2l.pass_at_k_variance(8, q, k) for q in p])
                  ).mean() / M
        shares.append(dict(model=m[5:], k=k, total=f'{total:.2e}',
                           within=f'{within:.2e}',
                           between=f'{total - within:.2e}',
                           within_share=f'{within / total:.2f}',
                           within_estimate='exact' if k == 1 else 'plug-in'))
print(pd.DataFrame(shares).to_string(index=False))
```

采样约占方差的十分之一。其余来自
我们碰巧抽到的是哪 100 个题目。每题八个样本
已经多于这个问题所需：八十个会收窄带几个
百分点，而两倍题目收窄约三分之一。一个池
为其他理由值它的样本，因为 pass@k 至少需要 $k$ 个、而
投票需要若干。练习 :exref:`ex_lm_scoring-budget` 算出如何
在样本和题目之间分配预算。

### 执行检查

pass@k 是为程序做的，到目前为止我们把它应用于算术。
对一个程序，与答案键的比较让位于更强的东西：我们
对着测试运行程序。`d2l.run_python_tests` 把一个程序和
它的测试写入一个空临时目录，并在一个新鲜的 Python
进程中运行，带时间限制，并在操作系统提供时，
限制 CPU 时间和内存。它返回 `True`，如果测试
运行到结尾无误。

```{.python .input #scoring-run-tests}
%%tab pytorch
#@save
def run_python_tests(program, test_code, timeout=5.0):
    """True iff program followed by test_code runs to its end and the
    process exits with code 0, in a fresh `python -I` process, in an empty
    temporary directory, with stdin closed, within timeout seconds of
    wall-clock time and, on POSIX, within limits on CPU time and address
    space (1 GiB). Exiting early (sys.exit, os._exit, a unittest.main() of
    the program's own) fails, as in human-eval; on POSIX, any process the
    code started is killed when the call returns. This is not a sandbox:
    the code runs as the caller, can read and write the caller's files and
    reach the network. Run code you did not write in a container."""
    import secrets
    import subprocess
    import tempfile
    token = secrets.token_hex(16)  # written only once test_code has run
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, 'main.py'), 'w') as f:
            f.write(program + '\n' + test_code + '\n')
        done = os.path.join(tmp, 'done')  # absolute: the code may chdir
        proc = subprocess.Popen(
            [sys.executable, '-I', '-c', d2l._run_limits(timeout) +
             "import runpy\nrunpy.run_path('main.py', run_name='__main__')\n"
             f'open({done!r}, "w").write({token!r})'],
            cwd=tmp, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, start_new_session=os.name == 'posix')
        try:
            if proc.wait(timeout=timeout) != 0:
                return False
            with open(done) as f:
                return f.read() == token
        except (subprocess.TimeoutExpired, OSError):
            return False
        finally:
            d2l._kill_session(proc)
```

四个手写的函数 `add` 版本显示四种结果。

```{.python .input #scoring-run-tests-check}
%%tab pytorch
add = 'def add(a, b):\n    return a + b'
tests = 'assert add(2, 3) == 5\nassert add(-1, 1) == 0'
programs = {'correct': add,
            'wrong': 'def add(a, b):\n    return a - b',
            'infinite loop': 'def add(a, b):\n    while True:\n        pass',
            'syntax error': 'def add(a, b)\n    return a + b'}
timeout = 5.0
for name, program in programs.items():
    tic = time.time()
    ok = d2l.run_python_tests(program, tests, timeout=timeout)
    elapsed = time.time() - tic
    print(f'{name:14s} passed={ok!s:5s}' + (  # only the loop runs long
        f' stopped after {elapsed:.0f} s' if name == 'infinite loop' else ''))
    assert ok == (name == 'correct') and elapsed < timeout + 1
```

正确的程序通过，错误的一个未通过一个断言，
语法错误在任何测试运行之前失败，而无限循环在五
秒后停止。

注意该函数不做什么。程序以我们的权限运行：它能
读我们的文件、删除它们、打开网络连接，而时间限制
对这些都不保护。因此这本 notebook 只运行
我们自己写的程序。模型写的代码属于一个
容器或虚拟机
（练习 :exref:`ex_lm_scoring-humaneval`）。HumanEval 的作者，
使 pass@k 成为标准的那个基准测试，2021 年发布他们的框架，
其执行行被注释掉、原处放着警告
:cite:`Chen.Tworek.Jun.ea.2021`。

### 先推理再作答

一个字母的似然测量模型会一次说什么，没有
思考的余地。post-trained 检查点被训练做相反的事：
写出通向答案的路、并且在开启思考时，先
在一个 think 块内思考（:numref:`subsec_lm_templates`）。一个从不让
这样的模型写的评分可能误判它。因此我们也让模型以文本作答 ARC
条目，分两个 *arm*。两者中，模型在
字母版式中收到条目作为一个用户消息，以
请把正确选项的字母放在 `\boxed{}` 内结尾。

在*直接* arm 思考关闭、解码贪心，给每个
条目一个回复、无需种子。三个 post-trained 检查点
答全部 500 个条目。在*推理* arm 思考开启，回复
采样，用 Qwen3 模型卡为思考所推荐的设置。这些
卡建议该模式下不要贪心解码。因此 arm 在
解码和思考上都不同：我们比较两种使用模型的方式，
而非单独 think 块的效果。Qwen3-0.6B 和 Qwen3-1.7B 在此 arm
答前 100 个条目，更少因为推理昂贵。
Qwen3.5-0.8B 不参与：它的模型卡警告在思考开启时，
其家族中这个最小的模型倾向于从不
返回的思维循环。

每个 arm 有一个词元预算，直接回复 1,024 个新词元、
推理一个 4,096，且预算和其他一样属于约定。
它们设定使很少回复触及。一个触及
其预算的回复未完成，而 `boxed_letter` 把它当作
不承诺任何答案，无论它含哪些框。

```{.python .input #scoring-arc-arms}
%%tab pytorch
ASK = 'Put the letter of the correct option inside \\boxed{}.'
ARC_CHAT = [d2l.format_mc(q, o, 'letter')[0].removesuffix('Answer:') + ASK
            for _, q, o, _ in ARC]
# The budgets belong to the convention, and they are set so that few
# replies reach them: with thinking off the models still explain before the
# box, and with thinking on they deliberate for up to a few thousand tokens
ARMS = {  # arm: (models, subset items, batch size, settings of generate)
    'direct': ([PAIR[0], PAIR[1], 'Qwen/Qwen3-1.7B'], 500, 50, dict(
        strategy='greedy', enable_thinking=False, max_new_tokens=1024)),
    'reasoning': ([PAIR[0], 'Qwen/Qwen3-1.7B'], 100, 25, dict(
        strategy='sample', temperature=0.6, p=0.95, k=20, seed=0,
        enable_thinking=True, max_new_tokens=4096))}

def boxed_letter(text, n_options, finished=True):
    """The option a finished reply commits to in its last \\boxed{} after
    any thinking, or None; a reply cut at its token budget commits to none."""
    if not finished:
        return None
    s = d2l.extract_answer(text.split('</think>')[-1], 'boxed') or ''
    m = re.match(r'(?:\\text\{)?\(?([A-Z])(?![A-Za-z])', s)
    return m[1] if m and ord(m[1]) - ord('A') < n_options else None
```

下一个单元格读取注册的回复并总结它们。一个回复是
*invalid*，如果它完成却没有可读字母在框中，而*truncated*
如果它触及预算。两者在准确率中算作错，而
`among parsed` 列给出其余回复的准确率。

```{.python .input #scoring-arc-generate}
%%tab pytorch
if 'arc-generations' in RERUN:
    records, tic = [], time.time()
    for m in dict.fromkeys(ARMS['direct'][0] + ARMS['reasoning'][0]):
        model, tok = d2l.load_hf(m)
        for arm, (models, n, size, settings) in ARMS.items():
            if m in models:
                out = d2l.generate(model, tok, ARC_CHAT[:n], chat=True,
                                   batch_size=size, **settings)
                letters = [boxed_letter(g.text, len(it[2]),
                                        g.finish_reason != 'length')
                           for it, g in zip(ARC, out)]
                records += [dict(
                    model=m, revision=d2l.HF_REVISIONS[m], arm=arm,
                    item_id=it[0], settings=settings, batch_size=size,
                    seed=settings.get('seed'), text=g.text,
                    n_tokens=len(g.token_ids), finish_reason=g.finish_reason,
                    letter=a, correct=a == 'ABCDE'[it[3]])
                    for it, g, a in zip(ARC, out, letters)]
        del model
        d2l.lm_free()
    print(f'{len(records):,} replies in {(time.time() - tic) / 60:.1f} min, '
          f'{d2l.lm_peak()}')
    d2l.lm_save_rerun(ARTIFACTS['arc-generations'][1],
                      lambda path: d2l.write_jsonl(path, records))
arc_gen = d2l.read_jsonl(result('arc-generations'))
for arm, (models, n, size, settings) in ARMS.items():  # as the file records
    d = arc_gen[arc_gen.arm == arm]
    assert (d.groupby('model').size() == n).all() and set(d.model) == set(
        models) and (d.batch_size == size).all(), arm
    assert all(s == settings for s in d.settings), arm
    print(f'{arm}: {n} items per model, batch {size}, settings:')
    print(textwrap.fill(', '.join(f'{k}={v}' for k, v in settings.items()),
                        79, initial_indent='    ', subsequent_indent='    '))
at_cap = arc_gen.finish_reason == 'length'
replies = arc_gen.assign(model=arc_gen.model.str.removeprefix('Qwen/'),
                         invalid=arc_gen.letter.isna() & ~at_cap,
                         truncated=at_cap)
summary = replies.groupby(['model', 'arm'])
print(pd.DataFrame({
    'accuracy': summary.correct.mean().round(3),
    'among parsed': replies[replies.letter.notna()].groupby(
        ['model', 'arm']).correct.mean().round(3),
    'invalid': summary.invalid.mean().round(3),
    'truncated': summary.truncated.mean().round(3),
    'mean tokens': summary.n_tokens.mean().round(0)}).to_string())
```

invalid 和 truncated 回复与遵循指令和
我们的预算有关，与科学无关，且并不罕见。约 10% 的
Qwen3-0.6B 直接回复从不把字母放在框中，而 Qwen3.5-0.8B
其 1,024 个词元耗尽时 6% 仍在解释。它的
准确率 0.71 把它们算作错。也注意“直接”并不意味着
短。思考关闭时模型仍在框之前解释自己，
平均 100 到 400 个词元。

一个推理回复花超过一千个词元，而一个被评分的字母
一个，两个推理的模型在该 arm 上得分都高于
直接 arm。差异是真的吗？一个模型的两行覆盖不同的
条目，100 对 500，因此这张表不能说。我们在
:numref:`subsec_lm_reasoning_direct` 逐条目比较，一旦所有
判决都在一处。

## 不同约定下的排名
:label:`subsec_lm_flips`

我们现在握有每一块：cloze 评分的四条规则，
有无演示的字母格式，和两个生成 arm。让我们把
五个检查点放过同样 500 个条目的似然约定，
post-trained 的也放过生成 arm，并问开头的
问题：两个模型哪个更好？我们的对是 Qwen3-0.6B 对
Qwen3.5-0.8B。我们还现在、在看之前，固定一个进一步的比较，
针对没有约定反转它们顺序的情形。两个模型的
差距在无演示字母格式下与在
cloze 求和下，似然评分的两端，是否相同？有八种约定，总能事后找到
一对看起来有趣的列。先命名比较才让它的区间
有它所说的意思。

### 约定网格

`CONVENTIONS` 按名列出八个：求和、每词元、每字符和带 PMI 修正的
cloze 格式，无演示和带我们五个（`letter-0` 和 `letter-5`）的
字母格式，以及两个生成 arm。似然约定
以无 chat 模板的纯文本
显示每个检查点，包括 post-trained 的。这是
评估框架所做的，且它给 base 模型及其
post-trained 孪生模型相同的输入。第一个单元格又是管线：
两个助手在评分器输出和一张每
条目每候选一行、评分所存储形式的表之间转换。

```{.python .input #scoring-grid-def}
%%tab pytorch
def score_long(model, tok, model_id, fmt, batch_size=8):
    """Components of every choice of the 500 items in format fmt, one row
    per (item, choice), as the artifact lm-arc-scores stores them."""
    prompts, choices = zip(*FORMATS[fmt])
    c = d2l.score_choices(model, tok, prompts, choices,
                          batch_size=batch_size, return_components=True)
    i, j = np.nonzero(c.n_tokens.numpy())
    return pd.DataFrame({
        'model': model_id, 'revision': d2l.HF_REVISIONS[model_id],
        'fmt': fmt, 'item_id': np.array(ARC_IDS)[i], 'choice': j,
        'gold': GOLD[i],
        **{f: v.numpy()[i, j] for f, v in c._asdict().items()}})

def matrix(arc, model, fmt, col='ll'):
    """(items, 5) array of one column, in subset order; nan beyond an
    item's options."""
    d = arc[(arc.model == model) & (arc.fmt == fmt)]
    return d.pivot(index='item_id', columns='choice', values=col).reindex(
        index=ARC_IDS, columns=range(5)).to_numpy(float)
```

每个似然约定然后是对存储
列的一行算术。`predict` 取最大评分中的第一个，而 `margin` 是
一个条目的最佳评分与第二名之间的距离。

```{.python .input #scoring-conventions}
%%tab pytorch
CONVENTIONS = ['cloze-sum', 'cloze-token', 'cloze-char', 'cloze-PMI',
               'letter-0', 'letter-5', 'gen-direct', 'gen-reasoning']
CLOZE = {'cloze-sum': None, 'cloze-token': 'n_tokens',
         'cloze-char': 'n_chars', 'cloze-byte': 'n_bytes'}

def convention_scores(arc, model, conv, col='ll'):
    """Scores (items, 5) of a likelihood convention, nan beyond options."""
    if conv in CLOZE:
        s = matrix(arc, model, 'cloze', col)
        return s if CLOZE[conv] is None else s / matrix(arc, model, 'cloze',
                                                        CLOZE[conv])
    if conv == 'cloze-PMI':  # minus log P(choice | 'Answer:')
        return (matrix(arc, model, 'cloze', col) -
                matrix(arc, model, 'uncond', col))
    return matrix(arc, model, {'letter-0': 'letter0',
                               'letter-5': 'letter5'}[conv], col)

def predict(s):  # first index of the largest score, as score_choices
    return np.nan_to_num(s, nan=-np.inf).argmax(1)

def margin(s):  # best minus second-best score
    top = -np.sort(-np.nan_to_num(s, nan=-np.inf), axis=1)
    return top[:, 0] - top[:, 1]
```

网格的评分已注册。在 GPU 上下一个单元格在 bf16 下批次大小 8
重新计算全部，并统计等于
已注册者的预测数。

```{.python .input #scoring-grid}
%%tab pytorch
key = ARTIFACTS['arc-scores'][0]
path = d2l.lm_registered(key)
reg = None if path is None else pd.read_parquet(path)
if GPU:
    parts = []
    for m in MODELS:
        model, tok = d2l.load_hf(m)
        parts.append(pd.concat([score_long(model, tok, m, fmt)
                                for fmt in FORMATS]))
        del model
        d2l.lm_free()
        print(f'{m[5:]}: {d2l.lm_peak()}')
        if reg is None:
            continue
        same = {}  # predictions as registered, per format
        for fmt in FORMATS:
            new, old = matrix(parts[-1], m, fmt), matrix(reg, m, fmt)
            bad = np.flatnonzero(predict(new) != predict(old))
            same[fmt] = len(ARC) - len(bad)
            for i in bad:
                print(f'    {fmt}: {ARC_IDS[i]} differs from {key} '
                      f'(margin there {margin(old)[i]:.3f})')
        print('    predictions as registered: ' + ', '.join(
            f'{fmt} {n}/{len(ARC)}' for fmt, n in same.items()))
    scores = pd.concat(parts, ignore_index=True)
else:
    print(f'no GPU: the grid is read from {key}')
```

在加载器的报告下，每个检查点每种
格式的全部 500 个预测都等于已注册者。在固定批次大小下，
在同样的硬件和软件上，似然评分重复自己。现在我们改变批次
大小。

### 批次大小是约定的一部分
:label:`subsec_lm_nondeterminism`

浮点加法不可结合，因此和取决于
其各项顺序（:numref:`subsec_deterministic_arithmetic`），而 GPU 核
按其输入的形状
选择该顺序（:numref:`subsec_lm_port_end_to_end`）。批的形状就是这样的输入。
在 bf16 下，每个乘积被舍入到八位有效数字，因此一个条目的隐藏
状态略微取决于它与哪些条目同批，
而 :numref:`subsec_lm_label_reader` 看到对数概率
为此移动十分之一个 nat。这改变答案吗？我们在
批次大小 1 再评分一次这对，Qwen3-0.6B 在两个批次大小下也用 fp32。对每个
设置，表给出 500 个预测中改变的数量、
一次评分的最大变化、以及领先幅度小于
该变化的条目数。

```{.python .input #scoring-batch-size}
%%tab pytorch
BATCH_RUNS = [  # model, dtype, batch size, column of the re-scoring
    (PAIR[0], torch.bfloat16, 1, 'll_bs1'),
    (PAIR[1], torch.bfloat16, 1, 'll_bs1'),
    (PAIR[0], torch.float32, 1, 'll_fp32_bs1'),
    (PAIR[0], torch.float32, 8, 'll_fp32_bs8')]
if 'arc-scores' in RERUN:
    assert ieee_fp32()
    on, extra, tic = ['model', 'fmt', 'item_id', 'choice'], {}, time.time()
    for m, dtype, size, col in BATCH_RUNS:
        model, tok = d2l.load_hf(m, dtype=dtype)
        extra.setdefault(col, []).extend(
            score_long(model, tok, m, fmt, size)[on + ['ll']].rename(
                columns={'ll': col}) for fmt in ('cloze', 'letter0'))
        del model
        d2l.lm_free()
    print(f'{len(BATCH_RUNS)} re-scorings in {(time.time() - tic) / 60:.1f} '
          f'min, {d2l.lm_peak()}')
    for col, parts in extra.items():
        scores = scores.merge(pd.concat(parts), on=on, how='left')
    d2l.lm_save_rerun(ARTIFACTS['arc-scores'][1],
                      lambda path: scores.to_parquet(path, index=False))
arc = pd.read_parquet(result('arc-scores'))
drift_rows = []
for name, m, a, b in [('bf16, batch 8 vs 1', PAIR[0], 'll', 'll_bs1'),
                      ('bf16, batch 8 vs 1', PAIR[1], 'll', 'll_bs1'),
                      ('fp32, batch 1 vs 8', PAIR[0], 'll_fp32_bs1',
                       'll_fp32_bs8')]:
    for conv in ('cloze-sum', 'letter-0'):
        sa, sb = (convention_scores(arc, m, conv, c) for c in (a, b))
        change = np.nanmax(np.abs(sa - sb))
        changed = predict(sa) != predict(sb)  # count, and rate of 500
        drift_rows.append(dict(setting=name, model=m[5:], convention=conv,
                               changed=changed.sum(),
                               rate=round(float(changed.mean()), 3),
                               max_change=f'{change:.2g}',
                               below_change=(margin(sa) < change).sum()))
print(pd.DataFrame(drift_rows).to_string(index=False))
```

在 bf16 下，500 个预测中 1 到 12 个随批次大小
改变，至多约 2%。单个评分移动至多 1.1 nats（cloze 求和）、
单个字母 0.8，而 55 到 150 个条目的领先幅度
低于最大变化，因此它们任何一个都可能已改变。在 fp32 下
评分在第四位小数移动，没有预测改变。

因此批次大小属于约定，和精度并列。
若单个预测必须从一次分批重复到下一次，fp32 是
疗法，内存两倍、无融合核。在 bf16 下我们需要
余量：两个模型之间不大于
这个*批次漂移*的差异不得被读作差异。

因此似然评分绑定到它的调用。同样的条目在同样的
批中给我们同样的预测两次。在另一批次大小下，或在
其他条目中，预测只一致到漂移。生成文本
增加一个复杂：批改变的第一个词元之后，贪心解码
沿另一条路继续。我们没在两个批次大小下生成，
因此对生成约定，似然评分的漂移
顶替。

为我们这对的比较，我们需要一个准确率差异的
漂移。该单元格计算在四个我们评分两次的约定下，
这对在批次大小 8 和 1 之间移动多远，
并把最大值给我们没评分的约定。

```{.python .input #scoring-drift}
%%tab pytorch
def pair_difference(conv, col):
    acc = [(predict(convention_scores(arc, m, conv, col)) == GOLD).mean()
           for m in PAIR]
    return acc[1] - acc[0]

measured = {conv: abs(pair_difference(conv, 'll') -
                      pair_difference(conv, 'll_bs1'))
            for conv in ('cloze-sum', 'cloze-token', 'cloze-char',
                         'letter-0')}
DRIFT = {c: measured.get(c, max(measured.values())) for c in CONVENTIONS}
print('drift of the pair difference, batch 8 vs 1:')
print(pd.Series(measured).round(3).to_string())
print('not re-scored at batch 1, so given the largest:',
      ', '.join(c for c in CONVENTIONS if c not in measured))
```

这对移动 0.2 到 1.0 个点。从此往后，一个
模型只有当区间的较近端
离零比这更远时才算在前。

### 八种约定下的准确率

`CORRECT` 每个检查点每个约定
每个条目持一个判决，对或错。填充它的单元格不打印任何。

```{.python .input #scoring-verdicts}
%%tab pytorch
def gen_column(model, arm, col):
    """One column of a generative arm per subset item (nan if not run)."""
    d = arc_gen[(arc_gen.model == model) & (arc_gen.arm == arm)]
    return d.set_index('item_id')[col].reindex(ARC_IDS)

def correct(model, conv):
    """1 or 0 per subset item; nan where the convention did not run."""
    if conv.startswith('gen-'):
        return gen_column(model, conv[4:], 'correct').to_numpy(float)
    return (predict(convention_scores(arc, model, conv)) == GOLD
            ).astype(float)

CORRECT = {(m, c): correct(m, c) for m in MODELS for c in CONVENTIONS}
```

在任何平均之前，一个条目。该单元格找 500 个中第一个
Qwen3-0.6B 在 cloze 求和、字母格式和
直接 arm 下点出三个不同字母的。

```{.python .input #scoring-one-item}
%%tab pytorch
m = PAIR[0]
verdicts = pd.DataFrame({
    'cloze-sum': [chr(65 + i) for i in predict(convention_scores(
        arc, m, 'cloze-sum'))],
    'letter-0': [chr(65 + i) for i in predict(convention_scores(
        arc, m, 'letter-0'))],
    'gen-direct': gen_column(m, 'direct', 'letter').to_numpy()})
committed = verdicts['gen-direct'].notna().to_numpy()  # a parsed reply
n_verdicts = np.where(committed, verdicts.nunique(axis=1), 0)
rule = 3 if (n_verdicts == 3).any() else 2  # three letters, else two
assert (n_verdicts >= rule).any(), 'no item with two different letters'
i = int(np.argmax(n_verdicts >= rule))
_, q, opts, gold = ARC[i]
for line in [q] + [f'{a}. {o}' for a, o in zip('ABCDE', opts)]:
    print(textwrap.fill(line, 79, subsequent_indent='   '))
print(f'gold {"ABCDE"[gold]}; Qwen3-0.6B: ' + ', '.join(
    f'{k} {v}' for k, v in verdicts.iloc[i].items()))
print(f'the first item with {rule} different letters: {ARC_IDS[i]}')
print(f'items with at least two: {(n_verdicts > 1).sum()} of the '
      f'{committed.sum()} with a parsed direct reply')
```

一个农夫想知道是否用海水给蔬菜浇水。按
答案文本的概率评分，Qwen3-0.6B 说 D。按字母评分它
说 B。要求它写，它说 C，正确。这个条目不是
奇事。在直接回复说出字母的 451 个条目中，352 个
在三种约定下至少得到两个不同答案，
超过四分之三。“模型的答案是什么？”是一个关于
模型和约定一起的问题。

现在是平均。表给出每个检查点在每个
约定下的准确率，随后是它 95% 区间在条目上的半宽。它的
最后一行是另一种量，正确
选项的每字节比特数，我们稍后回到。

```{.python .input #scoring-convention-table}
%%tab pytorch
ACC = {key: boot(c[~np.isnan(c)]) for key, c in CORRECT.items()
       if not np.isnan(c).all()}

def option_bpb(model):
    """(items, 5) bits per byte of every option in the cloze format, nan
    beyond an item's options: the log-probability of the option's tokens,
    its leading space included, over the bytes of the option text without
    that space (the harness's acc_bytes length)."""
    return -matrix(arc, model, 'cloze') / (
        matrix(arc, model, 'cloze', 'n_bytes') * math.log(2))

BPB_OPT = {m: option_bpb(m) for m in MODELS}
BPB_GOLD = {m: b[np.arange(len(ARC)), GOLD] for m, b in BPB_OPT.items()}
SHORT = {m: m[5:].replace('Qwen', 'Q') for m in MODELS}  # Q3-0.6B-Base

def plus_minus(e):  # the estimate and half the width of its interval
    return f'{e[0]:.3f} ±{(e[2] - e[1]) / 2:.3f}'

table = pd.DataFrame({SHORT[m]: {
    c: plus_minus(ACC[m, c]) for c in CONVENTIONS if (m, c) in ACC}
    for m in MODELS}).reindex(CONVENTIONS).fillna('')
table.loc['gold bpb'] = [plus_minus(boot(BPB_GOLD[m])) for m in MODELS]
print('accuracy (gold bpb: mean bits per byte of the gold option), with')
print('half the width of the 95% bootstrap interval over items:')
print(table.to_string())
print("predictions where 'char' and 'byte' differ, five checkpoints:",
      sum((predict(convention_scores(arc, m, 'cloze-char')) != predict(
          convention_scores(arc, m, 'cloze-byte'))).sum() for m in MODELS))
```

从上到下读 Qwen3-1.7B 的那一列。在 cloze 求和下它
39% 的问题答对，不远高于 25% 的猜测。
在字母格式下它 72% 对，带五个演示 76%，
它写出答案时 79%，它先推理时，前
100 个条目 83%。这些数之间模型没有任何
变化。39 摄氏度是摄氏的发烧、华氏的冷早晨，
而没人不说明刻度就报告它。一个基准测试准确率
以同样方式需要它的约定。

其他列形状相同。在 cloze 家族内 PMI 是
每列最高分，比求和高 7 到 10 个点，这与
GPT-3 和 OLMES 在这个数据集上的用法一致。每词元
和每字符比率比求和高 0 到 5 个点，而整个家族保持在
0.46 或以下。哪些增益是真的？表的区间
属于单个准确率，不能说。同样条目上的两条规则
要求配对比较，我们在下面做。（每字符和每字节
比率在 2,500 个预测中的 2 个上不同，因此表
只列第一个。）字母格式比
cloze 求和对每个检查点高 21 到 34 个点，含 base 模型。

为何这么多？看两个提示含什么。cloze 提示从不
显示选项。模型必须在不知道它与什么
竞争的情况下，给正确答案的文本高概率，而一个
诸如农夫的“Is this a good idea?”的问题，没有
它的四个答案几乎不是问题。字母提示显示全部四个，
要求在它们中选择，这是考试
作者设定的任务。表不能说这占了差距多少。
它确实说这些小模型把字母绑定到选项，
以及 :citet:`Robinson.Rytting.Wingate.2023` 的发现描述其时代的模型。

在 cloze 求和下五个检查点介于 29% 和 39% 之间，
彼此接近、不远离猜测，而像那样的约定
无余地分离模型。对一个选项短、当前模型的多项选择基准测试，
字母格式因此是要用的。OLMES
经另一条路抵达同一处：它对两种格式评分并
报告更好的那个。

表中还有一个模式。在似然约定下每个
post-trained 检查点得分在或低于其 base 孪生。这些约定
呈现纯文本，base 模型训练时所用的输入。我们没有
计划这个比较，因此我们记录它，不在它上面建任何。

### 七种约定下的模型对

约定决定我们这对中哪个模型在前吗？答案
三步：每个约定下这对的差异、一瞥
比准确率更平滑的评分、以及我们
事前固定的比较。对每个两个模型都运行的约定，下一个单元格计算
准确率的配对差异，Qwen3.5-0.8B 减 Qwen3-0.6B，连同其
区间，且只有当区间越过零超过
漂移时才点名一个模型在前。

```{.python .input #scoring-pair-diff}
%%tab pytorch
def paired(a, b):  # mean of a - b on the items both cover, with interval
    ok = ~(np.isnan(a) | np.isnan(b))
    return boot(a[ok], b[ok])

PAIR_CONVS = CONVENTIONS[:7]  # the conventions both models ran
PAIR_DIFF = {c: paired(CORRECT[PAIR[1], c], CORRECT[PAIR[0], c])
             for c in PAIR_CONVS}  # Qwen3.5-0.8B minus Qwen3-0.6B
ahead = {c: PAIR[1][5:] if lo > DRIFT[c] else PAIR[0][5:] if hi < -DRIFT[c]
         else 'neither' for c, (_, lo, hi) in PAIR_DIFF.items()}
print(pd.DataFrame({
    'difference': {c: show(e) for c, e in PAIR_DIFF.items()},
    'drift': {c: f'{DRIFT[c]:.3f}' + ('' if c in measured else ' (max)')
              for c in PAIR_CONVS},
    'ahead': ahead}).to_string())
print('ranking flips:', len(set(ahead.values()) - {'neither'}) == 2)
both = np.ones(len(ARC), bool)  # both direct replies commit to a letter
for m in PAIR:
    both &= gen_column(m, 'direct', 'letter').notna().to_numpy()
sub = [CORRECT[m, 'gen-direct'][both] for m in PAIR]
print(f'gen-direct on the {both.sum()} items where both replies commit: '
      f'{sub[0].mean():.3f} and {sub[1].mean():.3f},\n    difference '
      f'{show(boot(sub[1], sub[0]))}')
wrong = {}  # mean bpb of an item's wrong options
for m in PAIR:
    b = BPB_OPT[m].copy()
    b[np.arange(len(ARC)), GOLD] = np.nan
    wrong[m] = np.nanmean(b, 1)
print('Qwen3.5-0.8B - Qwen3-0.6B:')
for name, (d, lo, hi) in [
        ('cloze-char accuracy', PAIR_DIFF['cloze-char']),
        ('gold bpb', boot(BPB_GOLD[PAIR[1]], BPB_GOLD[PAIR[0]])),
        ('wrong-option bpb', boot(wrong[PAIR[1]], wrong[PAIR[0]])),
        ('wrong - gold bpb', boot(wrong[PAIR[1]] - BPB_GOLD[PAIR[1]],
                                  wrong[PAIR[0]] - BPB_GOLD[PAIR[0]]))]:
    print(f'    {name}: {show((d, lo, hi))}, |difference| over half-width '
          f'{abs(d) / ((hi - lo) / 2):.2f}')
```

对这对，开头问题的答案是否：没有约定
把 Qwen3-0.6B 放在前。在四个 cloze 约定下两个模型
无法分辨，差异在 $-1$ 和 $+3$ 个点之间、区间
两侧四或五个点。在字母格式下 Qwen3.5-0.8B
领先约 11 个点、无演示时区间 6 到
16、带时约 8。在直接 arm 它领先约 20 个点
（15 到 25）。所以排名不翻转，而几乎同样
别扭的事发生。两个模型是否有差、差多少，
取决于约定。一个 cloze 排行榜读者会称它们
相等，而一个生成排行榜读者会看到二十点的差距。

直接 arm 中的差距带一个我们从
:numref:`subsec_lm_generative` 知道的限定：它把 Qwen3-0.6B
没有框的回复算作错。`ranking flips` 之后的那行因此
在两个回复都说出字母的 424 个条目上重复比较。那里两个
模型在 58% 和 76% 对，差异约 18 个点（13 到 23）。
差距大部分在答案而非格式。

第二步关乎表的最后一行和这个
输出的最后四行。准确率把每个条目变成一个比特，对或错，
而在这些模型的 cloze 准确率下许多这样的比特是噪声。一个
更平滑的评分是 *gold 选项的每字节比特数*：正确答案的
负 cloze 对数概率以比特计，除以其
文本的字节数。它是每条目一个实数，且在预测
改变之前就移动。关于小模型和基准噪声的研究推荐
这类连续评分
:cite:`Magnusson.Tai.Bogin.ea.2025,Heineman.Hofmann.Magnusson.ea.2025`。

它分离我们这对吗？输出把每个差异除以其
区间半宽，使比值大于 1 意味着区间
排除零。每字符准确率比值为 0.4。gold
每字节比特数比值为 3.9：Qwen3.5-0.8B 在
正确选项上少花约 0.16 每字节比特，远在噪声之外。

在我们庆祝之前，看下一行。它在
*错误*选项上也少花每字节 0.14。Qwen3.5-0.8B 只是
更好地预测 ARC 选项构成的那种文本，对错都。与
知道答案有关的是错误和正确选项之间的差距，
而那个差距分离这对不比准确率好，比值
0.5。一个平滑评分更敏感，且我们必须检验它
敏感于什么。

现在第三步，我们在看之前固定的比较。对每个
模型 `gain` 是其准确率在 letter-0 与
cloze 求和下的配对差异，问题是这对中两个模型
是否不同地增益。该单元格还打印每个检查点的增益，
并把每个 post-trained 检查点与其 base 孪生比较。它的最后一张表
做我们推迟的配对比较：每条归一化 cloze 规则
对 cloze 求和，对每个检查点，以准确率点计。

```{.python .input #scoring-contrasts}
%%tab pytorch
def gain(m, col='ll'):  # letter-0 minus cloze-sum, correct per item
    return np.subtract(*((predict(convention_scores(arc, m, c, col)) ==
                          GOLD).astype(float)
                         for c in ('letter-0', 'cloze-sum')))

def verdict(e, drift, names, n=len(ARC)):  # nearer end beyond drift wins
    return (names[0] if e[1] > drift else names[1] if e[2] < -drift else
            f'not resolved at {n} items')

# Drift of these contrasts between batch sizes 8 and 1 (bf16), measured on
# the two models re-scored at batch 1; the largest stands for all of them
drift = max([abs(gain(m).mean() - gain(m, 'll_bs1').mean()) for m in PAIR]
            + [abs((gain(PAIR[1]) - gain(PAIR[0])).mean() -
                   (gain(PAIR[1], 'll_bs1') -
                    gain(PAIR[0], 'll_bs1')).mean())])
print(f'drift of the contrasts, batch 8 vs 1: {drift:.3f}')
e = boot(gain(PAIR[1]), gain(PAIR[0]))
print('pair, difference of (letter-0 - cloze-sum):')
print(f'    {show(e)} ('
      + verdict(e, drift, [m[5:] + ' gains more' for m in PAIR[::-1]]) + ')')
print('letter-0 - cloze-sum:')
for m in MODELS:
    e = boot(gain(m))
    print(f'    {m[5:]}: {show(e)} '
          f'({verdict(e, drift, ("letter-0 ahead", "cloze-sum ahead"))})')
print('post-trained - base, difference of (letter-0 - cloze-sum):')
for base, post in zip(BASES, PAIR):
    e = boot(gain(post), gain(base))
    print(f'    {post[5:]} - {base[5:]}: {show(e)}')
    print('        (' + verdict(e, drift, ('post-trained gains more',
                                          'base gains more')) + ')')
points = lambda e: (f'{100 * e[0]:+.1f} '  # in accuracy points
                   f'[{100 * e[1]:+.1f}, {100 * e[2]:+.1f}]')
print('normalized cloze rule minus cloze-sum, accuracy points:')
print(pd.DataFrame({c: {SHORT[m]: points(boot(CORRECT[m, c],
                                              CORRECT[m, 'cloze-sum']))
                        for m in MODELS}
                    for c in ('cloze-token', 'cloze-char', 'cloze-PMI')}
                   ).to_string())
```

Qwen3.5-0.8B 从字母格式比
Qwen3-0.6B 多增益约 12 个点，区间 5 到 18 个点，远在
漂移 1.4 个点之外。这是本节的测量答案。两个
站得住脚的约定不同意我们这对，一个见无差异、
另一个见明显的，而分歧本身
在噪声之外成立。输出其余显示每个检查点
从字母格式增益，21 到 34 个点，且 500 个条目
不能解析一个 post-trained 模型比其 base 孪生增益更多还是更少。

最后一张表解决我们在 cloze 家族留下的。PMI 比
求和每个检查点增益 7 到 10 个点，且每一个
区间都超过零多于漂移。那个增益是真的。
每词元和每字符比率增益 0 到 5 个点，且
其十个区间没一个越过漂移。于是三种修复
求和的，只有 GPT-3 和 OLMES 为这个数据集选的那个
被证明在此有帮助。除以长度也可能有帮助，但 500 个条目
不能告诉。

### 推理与直接作答的比较
:label:`subsec_lm_reasoning_direct`

我们还欠两个生成 arm 的比较。回顾它们的
设置：直接回复贪心写、思考关闭，1,024
个词元内，而推理回复采样、思考开启，4,096 内。在
前 100 个条目上两个 arm 都有 Qwen3-0.6B 和 Qwen3-1.7B 的
回复，因此它们的判决可配对。

```{.python .input #scoring-reasoning-vs-direct}
%%tab pytorch
for m in ARMS['reasoning'][0]:
    n = ARMS['reasoning'][1]  # the first n subset items
    col = lambda arm, c: gen_column(m, arm, c).iloc[:n]
    cut = {arm: (col(arm, 'finish_reason') == 'length').mean()
           for arm in ARMS}
    binds = [arm for arm in ARMS if cut[arm] > 0.3]  # cuts over 30%: binds
    d = paired(CORRECT[m, 'gen-reasoning'], CORRECT[m, 'gen-direct'])
    r, g = (CORRECT[m, f'gen-{arm}'][:n] for arm in ('reasoning', 'direct'))
    both = (col('reasoning', 'letter').notna() &
            col('direct', 'letter').notna()).to_numpy()  # both committed
    differ = (col('reasoning', 'letter') != col('direct', 'letter'))[both]
    acc = [col(arm, 'correct')[both].astype(float).mean() for arm in ARMS]
    tokens = [col(arm, 'n_tokens').mean() for arm in ARMS]
    print(f'{m[5:]}, first {n} items: reasoning - direct {show(d)}')
    only = [int(((a == 1) & (b == 0)).sum()) for a, b in ((r, g), (g, r))]
    print(f'    accuracy {r.mean():.2f} and {g.mean():.2f}; right only with '
          f'reasoning {only[0]}, only directly {only[1]}')
    print('    (' + (f'{" and ".join(binds)} budget binds: no direction'
                     if binds else verdict(d, 0, ('reasoning ahead',
                                                  'direct ahead'), n))
          + '); cut at the budget: ' + ', '.join(
              f'{arm} {v:.2f}' for arm, v in cut.items()))
    print(f'    both replies commit to a letter on {both.sum()}: they differ '
          f'on {differ.sum()}')
    print(f'    accuracy there {acc[1]:.2f} (reasoning), {acc[0]:.2f} '
          f'(direct), descriptive')
    print(f'    mean tokens {tokens[1]:.0f} (reasoning), {tokens[0]:.0f} '
          f'(direct), 1 for a scored letter')
```

对 Qwen3-0.6B 推理领先约 18 个点（7 到 29）。它的直接
回复在这 100 个条目中 49 个对，因此一半是错或
不可读，这给推理留下很多可修复。推理回复
在直接回复漏掉的 25 个条目上对，在直接回复
对的 7 个上错。

对 Qwen3-1.7B 估计约 7 个点偏向推理，而
区间从 0 到 15，因此 100 个条目上这个增益未解析。更大的
模型已经在无推理的 100 个条目中 76 个对。那
给推理留 24 个可修复：它修 11 个、破坏 4 个。十一对四
像一个增益，而十五个条目太少证明一个。几乎没有
回复在任一 arm 触及其预算，因此这些是关于
模型的陈述、不是关于我们的词元限制。

关于成本没有疑问。一个推理回复从 Qwen3-0.6B 花约 1,000 个词元、
从 Qwen3-1.7B 1,300，约其直接回复的
十倍和五倍，约一个被评分字母的单个词元的
一千倍。

两个 arm 也逐条目不一致。两个回复都承诺一个
字母时，较小模型 88 个条目中 30 个点出不同字母、
较大的 95 个中 16 个。在那 88 和 95 个条目上推理
对 66% 对 56%、84% 对 80%。（输出称这些数
是描述性的、不给区间，因为回复本身
选择了条目。）字母似然和推理 arm 因此
测量一个模型的两种行为：它一次说什么、
以及它在一页深思之后得出什么。对一个将
在思考开启下使用的模型，第二种才要紧，而一个似然评分
看不见它。七个点是否值五倍词元，由
应用决定，而 100 个条目我们还不能确定那
七个。

### 长度差异与字母偏好

两个来自本节前面的预测现在可检验。第一个是
楔形。条件 :eqref:`eq_lm_norm_flip` 说求和和
归一化规则在一个条目的选项差异更
大时更常不一致。我们把 500 个条目按它们的*长度差异*分成三份，
即最长选项长度与最短选项长度之比（以字符计），
并统计 cloze 求和和每字符比率选不同
选项的频率，在五个检查点上汇总。

```{.python .input #scoring-length-spread}
%%tab pytorch
lengths = matrix(arc, MODELS[0], 'cloze', 'n_chars')  # same for all models
spread = np.nanmax(lengths, 1) / np.nanmin(lengths, 1)
tercile = pd.qcut(pd.Series(spread).rank(method='first'), 3,
                  labels=False).to_numpy()  # ties broken by item order
flips = np.stack([predict(convention_scores(arc, m, 'cloze-sum')) !=
                  predict(convention_scores(arc, m, 'cloze-char'))
                  for m in MODELS]).astype(float)  # (checkpoints, items)
pooled, C = flips.mean(0), boot_counts(len(ARC))

def ci(point, reps):  # a point estimate and its percentile interval
    return show((point, *np.percentile(reps, [2.5, 97.5])))

rates = []  # per resample; items are drawn with all checkpoints together
for t in range(3):
    inside = tercile == t
    rates.append(C[:, inside] @ pooled[inside] / C[:, inside].sum(1))
    print(f'tercile {t + 1}, spread {spread[inside].min():.2f} to '
          f'{spread[inside].max():.2f}: '
          f'{ci(pooled[inside].mean(), rates[t])}')
print('top - bottom:', ci(pooled[tercile == 2].mean() -
                          pooled[tercile == 0].mean(), rates[2] - rates[0]))
print(pd.DataFrame({f'tercile {t + 1}': flips[:, tercile == t].mean(1)
                    for t in range(3)},
                   index=[m.removeprefix('Qwen/') for m in MODELS]).round(3))
```

在选项最均匀的三分之一条目中两条规则
在 17% 的预测上不一致，中间三分之一 37%、
选项最不均匀的三分之一 57%。顶部三分之一比底部
三分之一高 40 个点（33 到 47），每个检查点显示同样的上升。楔形
是真的。在选项不均匀的条目中超过一半上，模型的
答案取决于我们是否除以长度。ARC 的选项短；
在它们是整句的地方效应有更多余地（练习
:exref:`ex_lm_scoring-hellaswag`）。

第二个关乎字母。一个字母评分可以被一个
对字母本身的偏好摇动，而演示可制造一个：五个
其答案大多是 C 的演示教模型说 C。我们的覆盖 A 到 D，
我们说这应当防止它。该单元格统计每个
检查点点出的字母，无演示和带演示，
在正确字母旁边。

```{.python .input #scoring-letter-bias}
%%tab pytorch
counts = {'gold': collections.Counter('ABCDE'[g] for g in GOLD)}
for m in MODELS:
    for conv in ('letter-0', 'letter-5'):
        counts[f'{m.removeprefix("Qwen/")} {conv}'] = collections.Counter(
            'ABCDE'[i] for i in predict(convention_scores(arc, m, conv)))
print(pd.DataFrame(counts).T.reindex(columns=list('ABCDE')).fillna(0)
      .astype(int))
```

不带演示 Qwen3.5-0.8B 在 500 个条目中 223 个答 D，那里
D 在 123 个条目上对，而 Qwen3-0.6B 说 C 的频率约为 C 对的一半。
带五个平衡演示两个分布都接近
正确的。（E 列只能数有五个选项的三个条目。）字母格式
带有对其标签的先验，像 :numref:`subsec_lm_calibration` 的提示那样，
且平衡演示
降低它（练习 :exref:`ex_lm_scoring-letters`）。

### 一图呈现网格

最后一张图汇总网格：左边是每个检查点
在所有 500 条目上运行的七种约定下的准确率，右边是
我们这对的配对差异。其七个区间中四个跨过零、
三个不跨。

```{.python .input #scoring-flip-figure}
%%tab pytorch
chance = np.mean([1 / len(it[2]) for it in ARC])
_, axes = d2l.plt.subplots(1, 2, figsize=(10, 3.5), gridspec_kw={
    'wspace': 0.3})
# The conventions run on all 500 items
d2l.plot_intervals(PAIR_CONVS, {m.removeprefix('Qwen/'): tuple(np.array(
    [ACC.get((m, c), (np.nan,) * 3) for c in PAIR_CONVS]).T)
    for m in MODELS}, 'convention', 'accuracy', reference=chance,
    axes=axes[0])
d2l.plot_intervals(PAIR_CONVS, {'Qwen3.5-0.8B - Qwen3-0.6B': tuple(np.array(
    [PAIR_DIFF[c] for c in PAIR_CONVS]).T)}, 'convention',
    'Qwen3.5-0.8B - Qwen3-0.6B', reference=0, axes=axes[1])
axes[0].legend(loc='lower left', bbox_to_anchor=(0, 1), ncol=3,  # above
               frameon=False);  # the panel, clear of every interval
```

本节每个区间都来自几行自助法，把
500 个条目当作独立抽取，而 GSM8K 池的带
重抽样题目、跳过其中的样本。我们按
区间是否排除零来判断差异，两次判决是
“not resolved”。要多少条目才能解析七个点？
一个配对检验增加什么？一个模型可能在
训练中见过的基准测试还能测量什么，当没有答案键
比较时我们做什么？:numref:`sec_lm_eval_suites` 构建
这些问题的工具。

## 小结

一个评分是把模型输出变成一个数的规则，且该
规则伸得比预期更远：进入提示的格式、
归一化和词元边界、长文本上的窗口、
生成答案的解析器和词元预算、精度和
批次大小。一个检查点在同样 500 个
ARC-Challenge 问题上依据规则对 39% 到 79% 对、在先推理的
100 个中 83%。一个解析器单独把 GSM8K 准确率从 6% 移到 42%。
规则的一部分可立足：楔形条件说
求和与均值何处不一致，每字节比特数可
跨分词器存活，pass@k 有一个无偏估计量，其不确定性
大多来自题目的选择。对我们在开始时固定的
模型对，没有约定反转排名，但它们之间的差距
在 cloze 评分下从无到 20 个点、当模型
写出答案时。因此一个
比较只在一种约定下、完整陈述时才有意义。

## 练习

1. [code] **HellaSwag 上的归一化。** HellaSwag 要求从
   一个短场景的四个结尾中选最
   合理的。它的结尾是不等长的整
   句。数据集 `Rowan/hellaswag` 是一组 `huggingface_hub.hf_hub_download` 取回、
   `pd.read_parquet` 读取的 parquet 文件。
    1. 按本节的子集规则选 2,000 个验证条目，
       以场景为提示、结尾为候选，
       在 `'sum'` 和 `'char'` 下，对两个 base 检查点评分。归一化对准确率的
       影响有多大，与
       ARC-Challenge 比较？
    1. 计算条目的长度差异，并按三分之一计算
       两条规则的不一致，如 :numref:`subsec_lm_flips`。是否
       :eqref:`eq_lm_norm_flip` 解释两个
       基准测试之间的差异？
   :exlabel:`ex_lm_scoring-hellaswag`

1. [code] **每种约定下的校准。** 已注册评分，
   `result('arc-scores')`，足以解这个题，无需 GPU。
    1. 对 cloze 求和、每字符比率、PMI 和 letter-0，把
       每个条目的评分用 softmax 变成概率，并计算
       期望校准误差和一个可靠性图，对
       Qwen3-1.7B（:numref:`sec_classification`）。校准和
       准确率对四种约定排序相同吗？
    1. 每字符评分的 softmax 是求和评分
       在一个温度处、该温度逐候选不同的 softmax。把温度
       写下。它对长选项条目的置信度做什么？
    1. 在一半条目上每个约定拟合一个温度，在
       另一半上计算校准误差。哪个约定增益
       最多？

1. **手算每字节比特数。**
    1. 一个模型在文本上达到每词元困惑度 16。第二个
       分词器把第一个的每个词元切成两个，第二个模型
       给每个文本赋与第一个相同的概率。第二个模型的
       每词元困惑度和每字节比特数，
       相对第一个是多少？
    1. `bits_per_byte` 用 $w$ 个词元的窗口和
       $w/4$ 的步幅评分长文本。模型每个
       被评分词元处理多少位置，第一个窗口
       之后的词元至少从多少词元上下文预测？
    1. 在 :numref:`subsec_lm_bpb` 中，把步幅减半降低评分
       0.06 每字节比特（512 词元窗口）、0.02（2,048
       窗口）。为何更长窗口增益更小？

1. **plug-in 估计与 pass@k 的方差。** 对一个题目，
   $p = 0.3$、$k = 5$，:numref:`subsec_lm_passk` 发现
   $n = 20$ 个样本的估计量 $\hat U$ 方差 0.018。
    1. 证明 plug-in 估计 $1 - (1 - c/n)^k$ 从不超过
       $\hat U$，仅在 $k = 1$、$c = 0$ 或 $c = n$ 时相等。提示：
       把 $\binom{n-c}{k} / \binom{n}{k}$ 写成 $k$ 个因子的乘积，
       并把每个因子与 $(n-c)/n$ 比较。
    1. 对大 $n$，$\hat U$ 接近 $1 - (1 - c/n)^k$。把这个
       $c/n$ 的函数在 $p$ 附近展开到一阶，并证明
       方差近似 $k^2 p (1-p)^{2k-1} / n$。在 $n = 20$
       处求值近似。
    1. $n = 20$ 时两个值哪个更大，它们的
       差为何随 $n$ 增长而缩小？
   :exlabel:`ex_lm_scoring-plugin`

1. **样本还是题目。** 对 pass@1，$M$
   个题目每个 $n$ 个样本的均值方差为 $(w/n + b)/M$，其中
   $w = \mathbb{E}[p_i (1 - p_i)]$ 是题内方差、
   $b = \textrm{Var}[p_i]$ 是题间方差。
    1. 固定 $nM$ 个样本的预算和任意多题目，
       哪个 $n$ 使方差最小？
    1. 假设写一个题目和检查它花费等于 $r$ 个
       样本，使预算为 $M(n + r)$。用
       $w$、$b$、$r$ 表示最优 $n$。
    1. 从 :numref:`subsec_lm_passk` 的方差
       单元格输出为两个模型估计 $w$ 和 $b$，并为
       $r = 10$ 和 $r = 1000$ 求最优 $n$。对一个池的哪些用途，那个 $n$
       太小，无论方差怎么说？
   :exlabel:`ex_lm_scoring-budget`

1. [code] **最小贝叶斯风险。** ●● 多数投票需要一个提取器。
   最小贝叶斯风险选择不需要：它返回平均
   与其他样本最相似的样本。已注册池足以，
   且题无需 GPU。
    1. 为 GSM8K 池实现它，以 `d2l.chrf`（:numref:`sec_seq2seq`）
       在整个解答间的相似度，并把它的
       准确率与 maj@8 比较，在题目上配对。
    1. 证明多数投票是相似度为“1 如果
       两个样本承诺同一答案，否则为 0”的同一规则。
    1. 哪些题目上两条规则选不同，那里
       哪一条更常对？

1. [code] **批次大小与领先幅度。** ● 一个预测随批次
   大小在评分移动超过领先幅度时改变。这题需要 GPU。
    1. 在 cloze 格式下用 Qwen3-0.6B 批次大小
       1 和 32，bf16 和 fp32，评分 500 个条目，并统计
       在 cloze 求和下改变的预测。
    1. 对 bf16，画评分变化的分布和
       领先幅度的分布。从两个分布，在一个条目的变化
       与其领先幅度独立的假设下预测改变的预测数，
       并与计数比较。
    1. 批次大小 8 和 32 之间的漂移是否比 1 和
       32 之间小？答案对其来源暗示什么？

1. [code] **字母偏好。** ● 不带演示 Qwen3.5-0.8B
   在 500 个条目中 223 个选 D。前两部分需要 GPU。
   第三部分可在已注册评分上做。
    1. 在其选项的四个循环轮转下评分每个四选项条目，
       使每个选项在每个字母后出现一次。预测跟随
       选项的频率，和跟随
       字母的频率，哪个？
    1. 在四个轮转上平均每个选项的对数概率
       并从平均预测。对 D 的偏好消失吗？
       把准确率与 letter-0 和 letter-5 比较，带配对
       区间。
    1. 轮转每条目四次前向传播。改为从 50 个条目
       估计字母先验，把其对数从
       其他的字母评分中减去，如
       :numref:`subsec_lm_calibration` 的上下文校准所做，并比较。
   :exlabel:`ex_lm_scoring-letters`

1. [code] **一次评分审计。** ●● Qwen3 报告
   :cite:`Yang.Li.Yang.ea.2025` 列出 Qwen3-0.6B-Base 在
   MMLU 基准测试上 5-shot 准确率 52.81。数据集 `cais/mmlu` 是一组每学科
   一个文件夹的 parquet 文件。
    1. 按本节的子集规则选 1,000 个测试题，
       用 `d2l.format_mc` 的 `mmlu` 格式。用每学科
       五个开发题作演示，并把
       “The following are multiple choice questions (with answers)
       about {subject}.”这一行放在前面。用一个自助法
       区间报告准确率。它含已发表数吗？
    1. 一次改变约定的一部分：无学科行，无
       演示，带 `'char'` 的 cloze 格式，批次大小 1，fp32。
       为每个变化列出与第一部分的配对差异。
    1. 哪些部分要让读者
       把其数重现到一点以内，一个报告必须说明？

1. [extended] **容器中的 HumanEval。** ●● 在一个无
   网络访问的容器中，从 Qwen3-1.7B 为 HumanEval（数据集
   `openai/openai_humaneval`）的 40 个题目各抽取 10 个样本，用
   `d2l.run_python_tests` 运行，并报告 pass@1、pass@5 和 pass@10，带
   题目上的区间。把无偏估计与 plug-in 的
   比较。容器保护什么、而 `run_python_tests`
   的限制不保护？
   :exlabel:`ex_lm_scoring-humaneval`

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §18.4]{.kicker}

评分语言模型<br>**似然评分 · 每字节比特数 · 解析器 · pass@k · 推理 · 约定**
:::
:::

::: {.slide title="一个模型在同一问题集上对 39% 或 79% 对"}
[问题]{.kicker}

Qwen3-1.7B 在 ARC-Challenge：四选一科学题，
猜测给 25%。

| 答案如何读出 | 准确率 |
|---|---|
| 每个答案的文本的概率，在其词元上求和 | 0.39 |
| 同上，减去答案在 `Answer:` 之后的对数概率 | 0.46 |
| 选项的字母的概率 | 0.72 |
| 字母，在五个已解示例之后 | 0.76 |
| 模型写出，解析器读出字母 | 0.79 |
| 模型先推理，再写出（500 个中的 100 个） | 0.83 |

::: {.d2l-note .warn}
模型没有任何变化。哪个数
是它的评分？
:::
:::

::: {.slide title="读完本讲你将能够"}
[目标]{.kicker}

- 按似然评分一个多项选择条目，两种格式、四种
  归一化；
- 按每字节比特数比较不同分词器的模型；
- 说出一个解析器、词元预算和批次大小对评分做什么；
- 无偏估计 pass@k 并把它与多数投票区分；
- 读出两个模型在若干约定下的配对差异。

**核心思想：**一个**评分**是一种约定，一条事前固定的规则，
把模型的输出变成一个数。

**贯穿示例：**500 个 ARC-Challenge 科学题和五个
检查点。一个 **base** 模型只被训练预测下一个词元，一个
**post-trained** 的在对话上进一步训练。Qwen3-0.6B 和 Qwen3.5-0.8B
是要比较的对，在任何评分之前固定。
:::

::: {.slide title="一次测量需要提示、评分规则和误差棒"}
[适用位置]{.kicker}

::: {.cols .vc}
::: {.col}
| 动作 | 小节 |
|---|---|
| 打开检查点 | 预训练模型与 Hugging Face |
| | 本书自带代码中的已发布检查点 |
| 测量它 | 提示与上下文学习 |
| | **评分语言模型** |
| | 评估套件、裁判与误差线 |
| 内部与外部 | 可解释性 |
| | API 后的模型 |
:::

::: {.col .narrow}
- **用到：**一个固定加载器、一个生成器，和标签读出（一个
  限制到标签词词元的 softmax）。
- **跳过：**配对检验和样本量、被污染的基准测试、
  无答案键的答案。
:::
:::
:::

::: {.slide title="一个问题有三种评分方式"}
[约定]{.kicker}

![](../img/mdl-lm-pretrained-scoring-conventions.svg){height=400px}

三者都合理，没有什么保证它们一致。这里 (a)
和 (b) 一致：Qwen3-0.6B-Base 偏好二氧化碳的文本，给
字母 B 概率 0.86。
:::

::: {.slide title="一个模型对一个问题给三个答案"}
一个农夫想用附近海洋的水给蔬菜浇水。
这是个好主意吗？

| | 选项 | Qwen3-0.6B 在我们读出……时选它 |
|---|---|---|
| A | 是的，因为有很多海水。 | |
| B | 是的，因为海水有很多天然肥料。 | 字母 |
| **C** | **不，因为海水对陆地种植的植物太咸。** | 它的书面回复 |
| D | 不，因为海水比雨水污染更多。 | 答案文本 |

::: {.d2l-note .warn}
它的书面回复在 500 个条目中 451 个点出字母。其中 352 个
三种读出至少给两个不同答案。
:::
:::

::: {.slide title="一个似然评分把对数概率对续文求和"}
[似然评分]{.kicker}

$$\ell(c \mid x) = \sum_{t=1}^{m} \log p(c_t \mid x, c_{<t})$$

- $x$：提示。$c$：一个候选。$c_1, \ldots, c_m$：它的**续文**，
  它添加到提示的词元。一次前向传播给出所有项。
- `' oxygen'` 加 1 个词元，`' carbon dioxide'` 2 个，字母 `' B'` 1 个。
- 对照 lm-evaluation-harness，一个评分基准测试的标准程序：200 个中 200 个预测
  在 32 位浮点下一致。

::: {.d2l-note .rule}
被评分的词元必须拼出候选。为每个
新分词器和格式统计边界合并。这里：2000 个中 0 个。
:::
:::

::: {.slide title="字母格式评分一个词元，考察第二种能力"}
| | cloze | letter |
|---|---|---|
| 提示 | `Question: …` `Answer:` | 问题，`A. …` 到 `D. …`，`Answer:` |
| 候选 | 选项的文本 | `' A'` 到 `' D'` |
| 每候选词元 | 一个或更多 | 一个 |
| 模型看到选项 | 否 | 是 |
| 问 | 这个答案有多可能？ | 读、选、点名字母 |

- 前面有 $k$ 个已解条目：letter-0、letter-5。
- 2022 年的模型常无法把字母绑定到它的选项（Robinson et
  al., 2023）。

::: {.d2l-note}
当前的小模型能否点名字母，在下面测量。
:::
:::

::: {.slide title="和与均值在由长度比决定的楔形区内不一致"}
[长度归一化]{.kicker}

候选 $a$：$l_a$ 个词元，每词元平均对数概率 $m_a$。候选 $b$：
$l_b < l_a$ 个词元，平均 $m_b$。两个均值都为负。

- 均值在 $|m_a| < |m_b|$ 时选 $a$。求和在
  $l_a |m_a| < l_b |m_b|$ 时选 $a$。

$$1 < \frac{|m_b|}{|m_a|} < \frac{l_a}{l_b}: \quad \text{the mean picks } a, \text{ the sum picks } b$$

| 每词元 $\log p$ | 二氧化碳，2 个词元 | 氧气，1 个词元 | 比值 | 求和选 |
|---|---|---|---|---|
| 编造 | 每个 $-1.0$ | $-1.5$ | 1.5，在 $(1, 2)$ 内 | 氧气 |
| Qwen3-0.6B-Base | 每个 $-3.9$ | $-8.9$ | 2.3，之外 | 二氧化碳 |

::: {.d2l-note}
一个词元一个候选：楔形为空。字母无需归一化。
:::
:::

::: {.slide title="随选项长度差异增大，不一致率从 17% 升至 57%"}
**长度差异**：一个条目最长选项的字符数
除以最短选项的。500 个条目分三份，五个检查点合并。

| 三分之一 | 长度差异 | 求和与每字符规则不一致 | 95% 区间 |
|---|---|---|---|
| 最均匀 | 1.00 到 1.29 | 0.17 | 0.14 到 0.21 |
| 中间 | 1.29 到 1.60 | 0.37 | 0.32 到 0.42 |
| 最不均匀 | 1.60 到 6.00 | 0.57 | 0.52 到 0.63 |

- 顶部三分之一减底部：0.40，区间 0.33 到 0.47。每个检查点
  显示上升。

::: {.d2l-note}
在超过一半的不均匀条目上，除以长度决定
答案。
:::
:::

::: {.slide title="检查：每条规则下哪个选项胜出？"}
[检查]{.kicker}

**PMI** 规则：$\log P(c \mid \text{question}) - \log P(c \mid \texttt{Answer:})$，
问题把答案的概率提高多少。

| 选项 | 词元 | 问题之后 $\log P$ | `Answer:` 之后 $\log P$ |
|---|---|---|---|
| $a$ | 1 | $-2.0$ | $-3.0$ |
| $b$ | 2 | $-3.0$ | $-7.0$ |

哪个选项在求和、每词元、和 PMI 下胜出？

::: {.fragment .fade-up}
::: {.d2l-note}
**答案.** 求和：$a$，因为 $-2.0 > -3.0$。每词元：$b$，因为
$-1.5 > -2.0$。PMI：$b$，因为 $-3.0 + 7.0 = 4.0$ 胜过 $-2.0 + 3.0 = 1.0$。
三条站得住脚的规则，两个答案。

在 ARC 上测量，与求和配对：每个
检查点 PMI 增益 7 到 10 个点。每词元和每字符增益 0 到 5，未解析。
:::
:::
:::

::: {.slide title="每字节比特数可跨分词器比较，困惑度不行"}
[运行文本]{.kicker}

$$\textrm{bpb} = \frac{1}{B} \sum_{t=1}^{T} -\log_2 P(x_t \mid x_{<t}) = \frac{T}{B} \log_2 \textrm{PPL}$$

$B$：文本的字节数。$T$：其词元数。PPL：每词元困惑度。PPL
16 在 $T/B = 0.25$ 时每字节 1 比特。

| 留出代码 | 每字节词元 | PPL | 每字节比特数 |
|---|---|---|---|
| Qwen3-0.6B-Base | 0.362 | 3.41 | 0.64 |
| Qwen3.5-0.8B-Base | 0.379 | 3.63 | 0.71 |

- 每词元差 5%，每字节差 10%。

::: {.d2l-note .rule}
按每字节比较，也跨文本：一个模型在散文上 PPL 10.5、
代码上 3.4，但每字节比特数 0.88 和 0.64。
:::
:::

::: {.slide title="窗口设置把一次评分从 0.93 移到 0.81"}
长文本在 `ctx` 词元的窗口中评分，按 `stride` 前进，
每个词元一次。一个未评分的边界词元 `<|endoftext|>` 是
第一个的上下文。

- 10 个词元，`ctx` 4，`stride` 2：窗口评分 4、2、2、2 个词元。

| Qwen3-0.6B-Base, wikitext-2 | stride = ctx | stride = ctx/2 |
|---|---|---|
| ctx 512 | 0.93 | 0.87 |
| ctx 2,048 | 0.83 | 0.81 |

::: {.d2l-note .rule}
每个被评分词元更多上下文降低评分。报告 `ctx`、`stride` 和
边界词元，附每个每字节比特数数字。
:::
:::

::: {.slide title="2016 年的维基百科不是留出文本"}
每字节比特数，2,048 词元窗口、步幅 1,024：

| 文本 | 字节 | Qwen3-0.6B-Base | Qwen3.5-0.8B-Base |
|---|---|---|---|
| wikitext-2 测试，2016 年的维基百科 | 1,290,000 | 0.81 | 0.82 |
| 两次发布之后写的散文 | 68,000 | 0.88 | 0.87 |
| 两次发布之后写的代码 | 56,000 | 0.64 | 0.71 |

- 第一个文本可用于预训练。另外两个尚不
  存在。
- 0.81 对 0.88 混合两个差异：见过或未见、百科全书或
  教科书。

::: {.d2l-note}
单个比较无法分离记忆与领域变化。
:::
:::

::: {.slide title="仅解析器就把 GSM8K 准确率从 6% 移到 42%"}
[生成的回答]{.kicker}

100 个算术文字题，每个 8 个采样解答，在四个以
诸如 `#### 72` 行结尾的已解示例之后。一个**提取器**找数。

| 提取器读数 | Qwen3-0.6B | Qwen3.5-0.8B |
|---|---|---|
| 仅 `#### N` 一行 | 0.00 | 0.09 |
| `####` 或“the answer is”（严格）之后 | 0.06 | 0.09 |
| 否则文本中最后一个数 | 0.42 | 0.45 |

- Qwen3-0.6B 在 800 个样本中写该行一次。多数答案在
  粗体或框中。
- 每个模型约 280 个额外计分中，2 个和 13 个是在
  词元预算处截断的回复。

::: {.d2l-note .rule}
严格解析器把知识和格式一起测量。宽松的能
给从未给出的答案计分。
:::
:::

::: {.slide title="无偏 pass@k 估计是子集的比例"}
**pass@k：**至少一个 $k$ 样本正确的概率 $1 - (1-p)^k$，
若每个以概率 $p$。从 $n$ 个样本 $c$ 个
正确（Chen et al., 2021）：

$$\hat U = 1 - \binom{n-c}{k} \Big/ \binom{n}{k}$$

- 持有一个正确样本的 size-$k$ 子集的份额。它无偏。
- $n = 4$，$c = 1$，$k = 2$：6 对中 3 对漏掉正确样本。

@!scoring-passk-check

::: {.d2l-note}
**plug-in** $1 - (1 - c/n)^k$ 有放回抽，偏低，
在第二行 0.036。
:::
:::

::: {.slide title="8 个样本的投票增益 7 至 12 个点，且低于 pass@8"}
::: {.cols .vc}
::: {.col .fig .big}
@!scoring-passk-figure
:::

::: {.col}
**maj@8：**8 个样本中最频繁答案的准确率。

| | Qwen3-0.6B | Qwen3.5-0.8B |
|---|---|---|
| pass@1 | 0.41 | 0.43 |
| maj@8 | 0.48 | 0.55 |
| pass@8 | 0.70 | 0.71 |
| plug-in（8 样本） | 0.64 | 0.66 |

- maj@8 减 pass@1，在题目上配对：0.07（0.02 到 0.11）和 0.12
  （0.07 到 0.18）。

::: {.d2l-note}
16 到 22% 的题目上一个正确样本在池中而投票
漏掉它。
:::
:::
:::
:::

::: {.slide title="检查：每题 80 个样本能收窄带吗？"}
[检查]{.kicker}

$M = 100$ 个题目 $n = 8$ 样本的平均 pass@1 有
$\pm 8$ 点的带。其方差是

$$\frac{1}{M}\Bigl(\underbrace{\mathbb{E}\bigl[p_i(1-p_i)\bigr]/n}_{\text{within problems}} + \underbrace{\textrm{Var}[p_i]}_{\text{between problems}}\Bigr),$$

$p_i$ 是一个样本解题目 $i$ 的概率。测量的
题内项份额：0.07 和 0.09。

::: {.fragment .fade-up}
::: {.d2l-note}
**答案.** 几乎没有。十倍样本至多去掉题内项，
不到十分之一方差：带收窄不到 5%。两倍
题目收窄 29%。
:::
:::
:::

::: {.slide title="时间限制不是沙箱"}
[执行检查]{.kicker}

对代码，判决来自运行测试，在一个新鲜的 Python 进程中
带时间和内存限制。一个函数的四个版本：

@!scoring-run-tests-check

- 进程以我们的权限运行。它能读、删我们的文件、
  触网。

::: {.d2l-note .warn}
只在容器中运行模型写的代码。HumanEval 自己的框架
发布时其执行行被注释掉。
:::
:::

::: {.slide title="推理在 Qwen3-0.6B 上增益 18 个点，在 Qwen3-1.7B 上未定的 7 个点"}
[先推理再作答]{.kicker}

**直接：**思考关闭、贪心、至多 1,024 个词元。**推理：**
思考开启、采样、至多 4,096。回复以框中字母结尾。

| 同样 100 个条目 | Qwen3-0.6B | Qwen3-1.7B |
|---|---|---|
| 准确率，推理 / 直接 | 0.67 / 0.49 | 0.83 / 0.76 |
| 差异，带配对 95% 区间 | 0.18（0.07 到 0.29） | 0.07（0.00 到 0.15） |
| 仅推理对 / 仅直接对的条目 | 25 / 7 | 11 / 4 |
| 每回复词元，推理 / 直接 | 1,019 / 91 | 1,321 / 242 |
| 两者都点名时不同字母 | 30 / 88 | 16 / 95 |

::: {.d2l-note}
一个被评分的字母是一个词元，显示模型一次说什么。它
在一千个词元的深思之后得出什么，是另一种测量。
:::
:::

::: {.slide title="批次大小改变 bf16 下至多 2% 的预测，fp32 下无"}
[批次漂移]{.kicker}

bf16：16 位浮点，模型以它存储和运行。fp32：32 位。

| 批 8 对批 1 | 模型 | 约定 | 500 个中改变的预测 | 最大评分变化 |
|---|---|---|---|---|
| bf16 | Qwen3-0.6B | cloze，求和 | 6 | 1.1 nats |
| bf16 | Qwen3-0.6B | 字母 | 12 | 0.78 nats |
| bf16 | Qwen3.5-0.8B | cloze，求和 | 1 | 0.35 nats |
| bf16 | Qwen3.5-0.8B | 字母 | 7 | 0.27 nats |
| fp32 | Qwen3-0.6B | 两者 | 0 | 0.0001 nats |

- 一个浮点和取决于其顺序，GPU 核按
  批的形状选取。

::: {.d2l-note .rule}
说明精度和批次大小。低于这个**批次漂移**（这里 0.2 到 1.0 个点）的
模型间差异不是差异。
:::
:::

::: {.slide title="没有约定反转这一对；差距从 0 到 20 个点"}
@!scoring-flip-figure

::: {.d2l-note}
右：Qwen3.5-0.8B 减 Qwen3-0.6B，在 500 个条目上配对。Cloze：$-1$ 到
$+3$ 个点，区间含 0。字母：11（6 到 16）。书面：20（15 到
25），两者都点名字母时 18。事前固定：差距
比 cloze 求和下多 12 个点（5 到 18）在字母下。
:::
:::

::: {.slide title="一个平滑评分更敏感，且不只对知识敏感"}
**正确选项的每字节比特数：**
$-\log_2 P(\text{correct option} \mid \text{question})$ 除以选项的
字节数。每条目一个实数，而准确率是一个比特。

| Qwen3.5-0.8B 减 Qwen3-0.6B | 差异 | 差异除以其区间半宽 |
|---|---|---|
| 准确率，cloze 每字符 | 0.01 | 0.4 |
| 正确选项的每字节比特数 | $-0.16$ | 3.9 |
| 错误选项的每字节比特数 | $-0.14$ | 3.3 |
| 错误减正确 | 0.02 | 0.5 |

- 比值大于 1：区间排除零。

::: {.d2l-note .warn}
Qwen3.5-0.8B 更好地预测 ARC 选项的文本，对错都。那个
追踪答案的部分分离这对不比准确率。
:::
:::

::: {.slide title="检查：一个被报告的评分必须说明什么？"}
[检查]{.kicker}

一个模型卡说“ARC-Challenge: 72%”。你需要在
比较它与你自己的数之前知道什么？

::: {.fragment .fade-up}
::: {.d2l-note}
**答案.** 格式（cloze、字母或书面）和演示；
归一化；对书面答案提示、采样器、思考
开或关、词元预算和解析器；精度和批次大小；
条目；和一个区间。对 Qwen3-1.7B，72% 是无演示的
字母格式。
:::
:::
:::

::: {.slide title="总结"}
- 一个评分是一条规则。一个检查点在同样 500 个
  问题上依据规则对 39% 到 79%、
  先推理时 83% / 100。
- 求和和归一化规则在由长度比设定的楔形内不一致：
  均匀条目 17%、不均匀 57%。
- 每字节比特数跨分词器比较模型，取决于窗口
  和文本是否见过。
- 解析器把 GSM8K 准确率从 6% 移到 42%。pass@k 有无偏
  估计量。投票比一个样本增益 7 到 12 个点。
- 推理：Qwen3-0.6B 18 个点、Qwen3-1.7B 未定的 7、在
  10 和 5 倍词元。
- 这对从不交换位置，但其差距从 0 到 20 个点。

**下一节：**差异何时为真，需要多少条目。
:::
