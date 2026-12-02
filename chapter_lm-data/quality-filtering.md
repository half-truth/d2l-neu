# Quality Filtering
:label:`sec_lm_quality_filtering`

上一节把一个 Common Crawl 存档文件的四分之一变成了 3,288 篇英文文档，并以一个谜题收尾：其中约七成并未进入 FineWeb，尽管 FineWeb 正是从同一个文件构建的。是某种判断认为它们不值得保留。任何翻过爬取数据的人都不难相信这样的判断是必要的。在手册和新闻报道旁边，摆着商品目录、链接列表、专为搜索引擎堆砌的关键词页面、被程序替换成同义词的改写文章，以及爱情咒语广告。在其上训练模型，就会学到这一切。

做出这一判断的是两类过滤器。较老的一类是一组规则，由读过大量劣质页面的人写成：词太少、重复行太多、以句号结尾的行太少。较新的一类是分类器。一个大型语言模型阅读几十万页的样本，并按照一份写明的评分标准（rubric）给每一页打分；一个小模型学习预测这个分数；预测上的一个阈值替那些永远不会被大模型读到的数十亿页面做出决定。FineWeb-Edu
:cite:`Penedo.Kydlicek.BenAllal.ea.2024` 就是这样构建的，其评分标准问的是：一页内容在学校教学中有多有用。同期的其他开放语料也用廉价的分类器来筛选，只是不一定是在大模型打分上训练的：DCLM 的分类器学会区分指令数据与随机网页，Nemotron-CC 则组合了若干个。

两类过滤器都剔除了网页的大半，也都应用了某个人写下的质量定义。规则用表层统计量来定义它；分类器则从评分标准以及应用该标准的模型中继承了它，连同那个模型的口味。下面印出的两页展示了两种定义各自如何运作。一页在宣传"死亡咒语"（death spells），却通过了我们实现的每一条规则；另一页是一家软件公司招聘工程师的指南，平实而翔实，却会被我们的分类器剔除。面对第二页，直觉反应是去调整阈值。更好的问题是：这个过滤器所说的质量到底是什么，它剔除了谁写的页面。

本节构建这两类过滤器，用 Qwen3.8-27B 写下的标签训练一个分类器，为它选择阈值，并按国家、网站类型和语言审计它剔除了什么。审计把我们带到本节末尾：一个过滤器保留的是其标注者喜欢的东西，而只有训练运行—— :numref:`sec_lm_data_mixtures` 所设定的那种——才能说明这是否正是模型所需要的。

```{.python .input #quality-filtering-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #quality-filtering-extras}
%%tab pytorch
import collections
import concurrent.futures
import gzip
import hashlib
import io
import json
import multiprocessing
import os
import pathlib
import re
import textwrap
import time
import zlib
import pandas as pd
import transformers
from sentence_transformers import SentenceTransformer
```

这个 notebook 计算的大部分都很便宜：规则跑在八个 CPU 进程上，一个 0.6B 参数的模型给困惑度打分，一个嵌入模型编码爬取文档，线性分类器几秒钟就能训完，所以一次构建在一块 GPU 上只需几分钟。有两步很昂贵，构建会从已注册文件中读取它们的结果：用 Qwen3.8-27B 标注 22,000 篇文档在四块 GPU 上花了约一小时，审查 200 篇被剔除的文档又要多花几分钟。标注文档的向量与审计流的向量同样已注册，连同已发布的 FineWeb-Edu 分类器的分数。没有 GPU 时，notebook 会读取每一项已注册结果，只在小样本上计算困惑度。把 `D2L_RERUN` 设为 `ARTIFACTS` 中的名字，就会在新名下重新生成这些文件，最后一个单元格会把本次运行计算出的结果与已注册结果做比较。

```{.python .input #quality-filtering-config}
%%tab pytorch
def say(*args, sep=' '):
    """print, each line wrapped to the page's 100 columns."""
    print('\n'.join(l if len(l) <= 100 else textwrap.fill(
        l, 100, subsequent_indent='    ', break_long_words=False,
        break_on_hyphens=False) for l in sep.join(map(str, args)).split('\n')))


LABELLER = d2l.EDU_LABELLER_LOCAL['model']  # the rubric's scores (vLLM)
EMBEDDER = 'Qwen/Qwen3-Embedding-0.6B'
PPL_MODEL = 'Qwen/Qwen3-0.6B-Base'   # the perplexity filter's reference
RELEASED = 'HuggingFaceFW/fineweb-edu-classifier'
MAX_LEN = 512             # tokens of a document that every model reads
THRESH_LABEL = 3          # "educational": a score of 3 or more
SCORE_PREFIX = 'Educational score: '  # the labeller's own spacing (pilot)
EXTRA_SPACE = True  # also count a second space before the digit
LABEL_CONCURRENCY = 1  # requests in flight per labeller server: see below
JUDGE_MAX_TOKENS = 12_000  # the review's reasoning judge: no thinking cap
GPU = torch.cuda.is_available()
SMALL = not GPU  # the CPU path: registered labels, vectors and scores
DTYPE = torch.bfloat16 if GPU else torch.float32
ARTIFACTS = {  # name: (registered key, file a regeneration writes)
    'edu-label-pilot': ('lm-edu-annot-22k-v1', 'edu-label-pilot.parquet'),
    'edu-label-0': ('lm-edu-annot-22k-v1', 'edu-label-0.parquet'),
    'edu-label-1': ('lm-edu-annot-22k-v1', 'edu-label-1.parquet'),
    'quality-emb': ('lm-data-emb-qwen3emb-v1', 'lm-data-emb-qwen3emb-v1.npz'),
    'quality-results': ('lm-data-quality-results-v1',
                        'lm-data-quality-results-v1.json'),
    'quality-flags': ('lm-c1-docs-v1', 'lm-c1-docs-v1.jsonl.gz'),
    'removal-labels': ('lm-data-removal-labels-v1',
                       'lm-data-removal-labels-v1.jsonl')}
RERUN = d2l.lm_rerun(ARTIFACTS)
GPU_NAMES = {'edu-label-pilot', 'edu-label-0', 'edu-label-1', 'quality-emb',
             'removal-labels'}
assert GPU or not RERUN & GPU_NAMES, 'these regenerations need a GPU'
RERUN_DIR = os.path.join('..', 'data', 'lm', 'rerun')
R = {}  # what this run measures; written or compared in the last cell
pins = {m: d2l.HF_REVISIONS.get(m) or d2l.HF_ENCODER_REVISIONS.get(m)
        for m in (EMBEDDER, PPL_MODEL)}
pins[LABELLER] = d2l.EDU_LABELLER_LOCAL['revision']
pins[RELEASED] = d2l.LM_DATA_SOURCES['fineweb-edu-classifier'][2]
print(f'GPU={GPU}, SMALL={SMALL}, regenerating: '
      f'{", ".join(sorted(RERUN)) or "none"}')
for m, rev in pins.items():
    print(f'  {m}@{rev[:8]}')
```

注册表新增了七个文件。22,000 篇标注文档和审计流是 FineWeb 的文本，其 ODC-By 许可证允许我们在注明来源的前提下托管它们，因此每个打印这些文本的单元格也都会打印来源声明。由我们自己的爬取文本派生的任何内容都不托管。爬取文档的标记（flags）只含 id、原因码（reason codes）与分数；它们的向量由我们无权再分发的文本计算得出，缓存在完成计算的机器上；审查文件则保存文档 id 与裁判的一句话理由。

<!-- Registrations: the audit stream (2026-11-20) and the six artifacts of the 2026-11-21 regeneration (four RTX 4090s, vLLM 0.33.0, RedHatAI/Qwen3.8-27B-INT4 at 71dface3); a new regeneration writes new versions (-v2) and never overwrites these. -->

```{.python .input #quality-filtering-data-hub}
%%tab pytorch
#@save
d2l.DATA_HUB['lm-data-audit-stream-v1'] = (  # FineWeb text, ODC-By: the
    # audit stream, six FineWeb-2 slices, same-host documents (20.3);
    # tools/build_lm_data_sources.py audit-stream
    d2l.LM_DATA_URL + 'lm-data-audit-stream-v1.parquet',
    '231fc997824464048a579b133d235f6103dbf957')
d2l.DATA_HUB['lm-edu-annot-22k-v1'] = (  # FineWeb text, ODC-By: 22,000
    # documents with Llama-3-70B's and Qwen3.8-27B's scores (20.2)
    d2l.LM_DATA_URL + 'lm-edu-annot-22k-v1.parquet',
    '4a1c7d61d13569c381eacf0421c9be071c06b201')
d2l.DATA_HUB['lm-data-emb-qwen3emb-v1'] = (  # embeddings and released
    # classifier scores of the annotations and the stream (20.2)
    d2l.LM_DATA_URL + 'lm-data-emb-qwen3emb-v1.npz',
    'dbd67d20099a04c590c1cfaaa7f19a9ea2256550')
d2l.DATA_HUB['lm-data-quality-results-v1'] = (  # 20.2's numbers
    d2l.LM_DATA_URL + 'lm-data-quality-results-v1.json',
    'e7bb769dcf59c793d5a45b586fa4fcd7c798bef2')
d2l.DATA_HUB['lm-quality-head-v1'] = (  # the regression head (20.2)
    d2l.LM_DATA_URL + 'lm-quality-head-v1.npz',
    '4f646fc8adb2503267b2904ecdff2521604e06fd')
d2l.DATA_HUB['lm-c1-docs-v1'] = (  # c0 ids with rule codes and edu_score,
    # no text (20.2)
    d2l.LM_DATA_URL + 'lm-c1-docs-v1.jsonl.gz',
    'd820ecb7bebfbcc9ca5e88e4e7f9edca8a4432de')
d2l.DATA_HUB['lm-data-removal-labels-v1'] = (  # Qwen3.8-27B's keep or drop
    # on 200 removed stream documents, ids and rationales (20.2)
    d2l.LM_DATA_URL + 'lm-data-removal-labels-v1.jsonl',
    '5d9dcdb686c6747538cbd512f2e1dfb881805f1c')

QUALITY_KEYS = ('lm-edu-annot-22k-v1', 'lm-data-audit-stream-v1',
                'lm-data-emb-qwen3emb-v1', 'lm-quality-head-v1',
                'lm-c1-docs-v1', 'lm-data-quality-results-v1',
                'lm-data-removal-labels-v1')
say('registered:', ', '.join(k for k in QUALITY_KEYS if k in d2l.DATA_HUB)
    or 'none', '| pending:', ', '.join(
        k for k in QUALITY_KEYS if k not in d2l.DATA_HUB) or 'none')
```

第一个单元格根据两个数据集各自的行数，算出 FineWeb-Edu 保留了这个转储（dump）的多少，并打印出那两页。两页都来自审计流——下面会介绍的 FineWeb 输出的一个样本——而且都由规则选出，不是我们挑的。第一页是通过全部规则、至少有 1,500 个字符、且被我们的分类器打得最低分的那一页。第二页是我们的分类器剔除、而本节末尾的审查会保留的那些页面中得分最低的一页。

```{.python .input #quality-filtering-opening}
%%tab pytorch
ATTRIBUTION = ('Text: FineWeb, HuggingFaceFW/fineweb, CC-MAIN-2025-05 '
               '(ODC-By 1.0)')
kept, total = 19_287_119, 265_662_695  # the two dataset cards' row counts
print(f'FineWeb-Edu keeps {kept:,} of FineWeb\'s {total:,} documents of '
      f'CC-MAIN-2025-05: {kept / total:.2%}')
STREAM = pd.read_parquet(d2l.lm_artifact('lm-data-audit-stream-v1'))
S = STREAM[STREAM.role == 'stream'].reset_index(drop=True)
REG = d2l.lm_registered('lm-data-quality-results-v1')
REG = None if REG is None else json.load(open(REG))
if REG is None:
    print('the two excerpts are chosen by rules later in this notebook; '
          'they appear once its results are registered')
else:
    by_id = S.set_index('id').text
    phone = re.compile(r'\+?\d[\d ()./-]{7,}\d')  # spam prints numbers
    for title, key in (
            ('passes every rule, at least 1,500 characters, lowest score '
             'of our classifier', 'low_score_id'),
            ('removed by our classifier, labelled "keep" in the review, '
             'lowest score', 'kept_label_id')):
        doc = REG['opening'].get(key)
        if doc is None:
            continue
        say(f'\n{title} ({doc}):')
        text = phone.sub(lambda m: '<PHONE>' if sum(map(str.isdigit, m[0]))
                         >= 9 else m[0], d2l.scrub_pii(by_id[doc][:600])[0])
        print(textwrap.fill(text.replace('\n', ' ') + ' …',
                            100, initial_indent='  ',
                            subsequent_indent='  '))
    print('\n' + ATTRIBUTION)
```

FineWeb-Edu 大约只保留 FineWeb 十四分之一的文档。第一页说明了为什么单靠规则无法做出这道筛：它很长，句子以句号结尾，用够了常见英文单词，也不重复任何一行，于是通过每一条规则；只有读者——无论人还是模型——才会注意到它卖的是咒语，而且把一个电话号码印了两遍（此处已打码）。第二页展示了相反的失败。它开头是对一个面试平台的推销，随后变成一份招聘软件工程师的指南，对合适的读者而言连贯而有用。一份要求"适合教小学生"的材料标准的评分标准几乎给不了它什么分，而学会这份评分标准的分类器就会把它剔除。记住这两页。下面的一切，都是在数十亿的规模上，在这样的页面之间做取舍的一种方法。

## 无需标签的过滤器
:label:`subsec_lm_quality_rules`

最老的过滤器完全不需要带标签的数据。要么由人写下劣质页面是什么样的，要么由一个干净文本的语言模型来评估一页有多出乎意料。

### 启发式规则

规则出现得最早，因为几乎不花钱，而且能说清它为何触发。DeepMind 的 Gopher 模型就用两族规则过滤过的文本训练 :cite:`rae2021scaling`。*质量*（quality）规则约束文档的简单统计量：词数介于 50 到 100,000 之间，平均词长在 3 到 10 个字符之间，`#` 符号和省略号很少，最多 90% 的行以项目符号开头、最多 30% 的行以省略号结尾，至少 80% 的词含字母，以及八个常见英文词（如 *the*、*of*、*with*）中至少出现两个。*重复*（repetition）规则捕捉反复说同一件事的页面：重复的行和段落，以及过多字符集中于最高频的 2-、3-、4-gram，或集中在出现不止一次的 5- 到 10-gram 中。C4 :cite:`raffel2020exploring` 还加了一条关于句子的规则：剔除短行、JavaScript 警告和 cookie 提示之后，文档至少要有五个句子，且任何一行都不得包含 "lorem ipsum" 或花括号。

FineWeb :cite:`Penedo.Kydlicek.BenAllal.ea.2024` 保留了这两族规则并加入了自己的规则，选择方式是分别用一个候选过滤器输出的文本训练小模型：结尾没有终止标点的行太少、短于 30 个字符的行太多、重复行中的字符太多、每词换行数太多。其论文报告说，前三条合在一起能去掉约 22% 的 token，并且它删掉了 C4 那条剔除所有没有终止标点的行的规则——那条规则单独就会去掉约 30%。我们的阈值采用 datatrove（产出该语料的代码）的取值，:numref:`tab_lm_quality_rules` 列出了十五条规则及其原因码。

:`heuristic_filters` 按此顺序应用的启发式规则。阈值为 datatrove 0.10.1（FineWeb 实际运行的代码）的取值。
:label:`tab_lm_quality_rules`

| 族 | 来源 | 原因码 | 捕捉什么 |
|:--|:--|:--|:--|
| Gopher 重复 | Rae et al. (2021), Table A1 | `gopher_dup_text`, `gopher_top_ngram`, `gopher_dup_ngram` | 重复的行与段落；被单一短语或重复的 5- 到 10-gram 主导的文本 |
| Gopher 质量 | Rae et al. (2021) | `gopher_words`, `gopher_word_len`, `gopher_symbols`, `gopher_bullets`, `gopher_ellipsis`, `gopher_alpha`, `gopher_stop_words` | 残片与成墙的文字、关键词列表、数字表格、话题标签云、没有英文功能词的文本 |
| C4 | Raffel et al. (2020), as FineWeb ran it | `c4_quality` | 少于五个句子、占位文本、代码 |
| FineWeb | Penedo et al. (2024) | `fw_line_punct`, `fw_short_lines`, `fw_dup_chars`, `fw_list_ratio` | 菜单、链接列表、导航、重复的行 |

每条规则都有一个稳定的原因码，`heuristic_filters` 按下表顺序返回每条触发规则的代码；空列表则保留该文档。剔除文档的阶段会把每一篇记到第一条触发的规则头上——这正是 :numref:`sec_lm_crawl` 中的记费规则——于是清单可以说清每条规则剔除了多少文档，而单元格仍能统计每条规则的触发次数。

```{.python .input #quality-filtering-rules-def}
%%tab pytorch
#@save
GOPHER_CFG = {  # reason code: thresholds, in the order FineWeb applies them
    # Gopher repetition (Rae et al., 2021, Table A1)
    'gopher_dup_text': dict(para=0.3, para_chars=0.2, line=0.3,
                            line_chars=0.2),
    'gopher_top_ngram': dict(top={2: 0.2, 3: 0.18, 4: 0.16}),
    'gopher_dup_ngram': dict(dup={5: 0.15, 6: 0.14, 7: 0.13, 8: 0.12,
                                  9: 0.11, 10: 0.10}),
    # Gopher quality
    'gopher_words': dict(min=50, max=100_000),  # words with a letter or digit
    'gopher_word_len': dict(min=3, max=10),     # their mean length
    'gopher_symbols': dict(max=0.1),     # '#' or ellipses per token
    'gopher_bullets': dict(max=0.9),     # lines starting with a bullet
    'gopher_ellipsis': dict(max=0.3),    # lines ending with an ellipsis
    'gopher_alpha': dict(min=0.8),       # tokens with a letter
    'gopher_stop_words': dict(min=2, words=('the', 'be', 'to', 'of', 'and',
                                            'that', 'have', 'with')),
    # C4 (Raffel et al., 2020) as FineWeb ran it: no line-punctuation rule
    'c4_quality': dict(min_sentences=5, min_line_words=3, max_word_len=1000),
    # FineWeb's own rules (Penedo et al., 2024; datatrove 0.10.1 values)
    'fw_line_punct': dict(min=0.12),     # lines ending in . ! ? (and CJK)
    'fw_short_lines': dict(max=0.67, chars=30),
    'fw_dup_chars': dict(max=0.01),      # characters in repeated lines
    'fw_list_ratio': dict(max=0.3)}      # newlines per token

#@save
def heuristic_filters(text, cfg=None):
    """The reason codes of the rules in cfg (default GOPHER_CFG) that fire
    on text, in cfg's order; an empty list keeps the document. Thresholds
    and their direction follow datatrove's filters; words are word and
    punctuation tokens (d2l._rule_words), so an unspaced script has few,
    very long words."""
    cfg = d2l.GOPHER_CFG if cfg is None else cfg
    words = d2l._rule_words(text)
    alnum = [w for w in words if not d2l._rule_is_symbol(w)]
    n_tok, n_chr = max(len(words), 1), max(len(text), 1)
    all_lines = text.splitlines() or ['']
    lines = [l for l in text.split('\n') if l.strip()] or ['']
    paras = re.split(r'\n{2,}', text.strip())
    breaks = re.split(r'\n+', text)
    stops = lambda c: len(set(words) & set(c['words']))
    checks = {
        'gopher_dup_text': lambda c: (
            d2l._rule_dups(paras)[0] / len(paras) > c['para'] or
            d2l._rule_dups(paras)[1] / n_chr > c['para_chars'] or
            d2l._rule_dups(breaks)[0] / len(breaks) > c['line'] or
            d2l._rule_dups(breaks)[1] / n_chr > c['line_chars']),
        'gopher_top_ngram': lambda c: any(
            d2l._rule_top_ngram(words, n) / n_chr > f
            for n, f in c['top'].items()),
        'gopher_dup_ngram': lambda c: any(
            d2l._rule_dup_ngram(words, n) / n_chr > f
            for n, f in c['dup'].items()),
        'gopher_words': lambda c: not c['min'] <= len(alnum) <= c['max'],
        'gopher_word_len': lambda c: bool(alnum) and not (
            c['min'] <= np.mean([len(w) for w in alnum]) <= c['max']),
        'gopher_symbols': lambda c: max(
            text.count('#'), text.count('...') + text.count('…')
        ) / n_tok > c['max'],
        'gopher_bullets': lambda c: np.mean([
            l.lstrip().startswith(('•', '-')) for l in all_lines]) > c['max'],
        'gopher_ellipsis': lambda c: np.mean([
            l.rstrip().endswith(('...', '…')) for l in all_lines]) > c['max'],
        'gopher_alpha': lambda c: np.mean([
            any(ch.isalpha() for ch in w) for w in words or ['']]) < c['min'],
        'gopher_stop_words': lambda c: stops(c) < c['min'],
        'c4_quality': lambda c: d2l._rule_c4(text, c),
        'fw_line_punct': lambda c: np.mean([
            l.endswith(d2l._TERMINAL_PUNCT) for l in lines]) < c['min'],
        'fw_short_lines': lambda c: np.mean([
            len(l) <= c['chars'] for l in lines]) > c['max'],
        'fw_dup_chars': lambda c: d2l._rule_dups(lines)[1] / max(
            len(text.replace('\n', '')), 1) > c['max'],
        'fw_list_ratio': lambda c: text.count('\n') / n_tok > c['max']}
    return [code for code, c in cfg.items() if checks[code](c)]
```

每条规则都配一个测试用例（fixture），一段手工写成的短文档，它只触发这一条规则。写河谷的一段平铺直叙的段落什么也不触发，而每个用例只对它做刚好够打破一条规则的改动：把一个句子重复四次、把每个句子都变成项目符号、插入一串年份数字。阈值一旦漂移，或新规则与旧规则重叠，这张表立刻就会失败。

```{.python .input #quality-filtering-rules-fixtures}
%%tab pytorch
#@save
_FIXTURE_BASE = (  # a plain paragraph that every rule keeps
    'The river rises in the hills to the north and flows south through '
    'the valley for about forty kilometres.\nFarmers along its banks have '
    'used the water to irrigate their fields of wheat and barley for '
    'centuries.\nIn spring the snow melts and the river floods the low '
    'meadows, which is why the old villages stand on higher ground.\nToday '
    'a small dam near the town holds back some of that water, and the lake '
    'behind it is popular with anglers and families with children.\nThe '
    'local museum has a fine exhibition that explains how the valley '
    'changed over the last two hundred years.')

#@save
QUALITY_FIXTURES = {  # reason code: a document that fires exactly that code
    'keep': _FIXTURE_BASE,
    'gopher_dup_text': '\n\n*\n\n'.join(_FIXTURE_BASE.split('\n')),
    'gopher_top_ngram': _FIXTURE_BASE.replace(
        'about forty kilometres.', 'about forty kilometres. ' +
        'cheap flights cheap flights cheap flights cheap flights '
        'cheap flights to the coast.'),
    'gopher_dup_ngram': _FIXTURE_BASE.replace(
        'centuries.', 'centuries. ' + ' '.join(
            ['Each autumn they store the grain in wooden barns near the '
             'mill.'] * 4)),
    'gopher_words': (
        'Rain fell on the hills overnight.\nThe river rose by morning.\n'
        'Farmers moved their sheep uphill.\nSchools stayed open as usual.\nBy '
        'noon the water began to drop.'),
    'gopher_word_len': (
        'Telecommunications infrastructure modernization necessitates '
        'comprehensive interdisciplinary collaboration.\nInternationalization '
        'requirements complicate straightforward implementation strategies '
        'considerably.\nSophisticated electromechanical instrumentation '
        'guarantees extraordinarily reproducible measurements.\nUnprecedented '
        'computational capabilities revolutionized pharmaceutical development '
        'methodologies.\nEnvironmental sustainability considerations '
        'increasingly influence architectural decisionmaking.\nParliamentary '
        'representatives overwhelmingly supported comprehensive '
        'transportation legislation.\nMicroelectronics manufacturers '
        'anticipate extraordinary semiconductor shortages throughout '
        'Southeast Asia.\nThe '
        'characteristically understated documentation and the '
        'multidisciplinary acknowledgements impressed reviewers.'),
    'gopher_symbols': _FIXTURE_BASE.replace(
        'centuries.', 'centuries. ' + ' '.join(
            '#' + t for t in ('farm wheat barley water valley river spring '
                              'snow flood dam lake museum anglers families '
                              'meadows villages hills history fishing').split()
        ) + '.'),
    'gopher_bullets': '\n'.join(
        '- ' + s.strip() + '.' for s in _FIXTURE_BASE.split('.') if s.strip()),
    'gopher_ellipsis': _FIXTURE_BASE.replace('.\n', ' and more...\n'),
    'gopher_alpha': _FIXTURE_BASE.replace(
        'centuries.', 'centuries. Yearly yields were ' +
        ' '.join(str(v) for v in range(1903, 1990, 2)) + '.'),
    'gopher_stop_words': (
        'Fresh bread comes out from our ovens every morning at six.\nOur '
        'bakers use stone mills for whole grain rye flour.\nCustomers love '
        'almond croissants filled from pastry cream made in house.\nWe bake '
        'wedding cakes for small or large parties on request.\nGluten free '
        'loaves are available on Fridays at both shops.\nGift vouchers make '
        'great presents for friends who enjoy good food.\nPlease ask staff '
        'about seasonal specials before you order online.'),
    'c4_quality': _FIXTURE_BASE.replace(
        'centuries.', 'centuries. Lorem ipsum dolor sit amet, consectetur.'),
    'fw_line_punct': _FIXTURE_BASE.replace('.\n', '\n').replace(
        'years.', 'years'),
    'fw_short_lines': (
        'The river rises in the hills\nto the north and flows south\nthrough '
        'the valley for about\nforty kilometres.\nFarmers along its banks '
        'have\nused the water to irrigate\ntheir fields of wheat and\nbarley '
        'for centuries.\nIn spring the snow melts and\nthe river floods the '
        'low\nmeadows, which is why the\nold villages stand on higher\n'
        'ground.\nToday a small dam near the\ntown holds back some of that\n'
        'water, and the lake behind\nit is popular with anglers\nand '
        'families with children.\nThe local museum has a fine\nexhibition '
        'that explains how\nthe valley changed over the\nlast two hundred '
        'years.'),
    'fw_dup_chars': _FIXTURE_BASE + '\nRead more about the valley.\n'
                    'Read more about the valley.',
    'fw_list_ratio': (
        'Blacksmiths tapestries fishermen\nOld town\nCathedrals architects '
        'musicians\nWaterfalls farmhouses sculptors\nNew bridge\nCarpenters '
        'woodcarvers gardeners\nStorytellers travellers lanterns.\nQuiet '
        'lanes\nMonasteries shepherdess chestnuts\nInnkeepers fishermen '
        'surveyors\nRiver mills\nTapestries musicians engineers\nArchitects '
        'sculptors vineyards\nStone walls\nFarmhouses gardeners orchards.\n'
        'Woodcarvers lanterns pilgrims\nOver the hills and\nTravellers '
        'chestnuts blacksmiths\nShepherdess surveyors cathedrals\nGreen '
        'fields\nFishermen engineers waterfalls\nMusicians vineyards '
        'carpenters.\nBright mornings\nSculptors orchards storytellers\n'
        'Gardeners pilgrims monasteries\nCold winters\nLanterns blacksmiths '
        'innkeepers\nChestnuts cathedrals tapestries\nLong summers\nSurveyors '
        'waterfalls architects.')}

rows = []
for code, text in d2l.QUALITY_FIXTURES.items():
    fired = d2l.heuristic_filters(text)
    rows.append(dict(fixture=code, fired=', '.join(fired) or '(keep)',
                     ok=fired == ([] if code == 'keep' else [code])))
print(pd.DataFrame(rows).to_string(index=False))
assert all(r['ok'] for r in rows), 'a fixture fires another rule'
assert set(d2l.QUALITY_FIXTURES) - {'keep'} == set(d2l.GOPHER_CFG)
```

我们的规则是一次重新实现，FineWeb 实际运行的代码则是 datatrove 的。这张表用 datatrove 0.10.1 在它自己的环境中算过一次，把两种实现在我们 2,000 篇爬取文档上做比较——按每一族过滤器，也按 FineWeb 实际运行的整个序列。

```{.python .input #quality-filtering-rules-parity}
%%tab pytorch
PARITY_FILE = os.path.join('..', 'data', 'lm', 'datatrove-parity-v1.json')
if 'quality-results' in RERUN:  # computed once by the sources builder
    assert os.path.exists(PARITY_FILE), (
        f'{PARITY_FILE} is missing: run tools/build_lm_data_sources.py '
        'before regenerating quality-results')
    PARITY = json.load(open(PARITY_FILE))
else:
    PARITY = REG.get('parity') if REG else None
R['parity'] = PARITY
if PARITY is None:  # results registered before the table existed
    print('datatrove parity table pending (tools/build_lm_data_sources.py '
          f'writes {PARITY_FILE})')
else:
    say(f'{PARITY["n_docs"]:,} c0 documents, datatrove '
        f'{PARITY["datatrove_version"]}; per filter, the share of '
        'documents on which both implementations decide alike:')
    print(pd.DataFrame(PARITY['filters']).to_string(index=False))
    for reason, count in PARITY['disagreements'].items():
        print(f'  {count:4d}  {reason}')
```

对重复、C4 和 FineWeb 三族而言，两种实现在超过 99% 的文档上做出相同判断；对 Gopher 质量规则乃至整个序列而言，这一比例约为 96%。分歧都有寻常的原因。最大的一批——58 篇因含字母的词太少而被 datatrove 剔除、却被我们保留的文档——来自词元化器：datatrove 与我们的正则表达式按不同方式切分文本，所以一份文档落在 80% 阈值的哪一边都可能。C4 的 11 篇来自句子切分：datatrove 用 NLTK 的句子切分器，我们则按"句号加空格"切分。在整个序列中，27 篇文档触发了我们的行标点规则却通过 datatrove 的，原因是 datatrove 的 C4 过滤器在 FineWeb 的规则看到文本之前就删除了行，而且 datatrove 把多得多的字符都当作终止标点。我们保留自己的实现——它短到可以读完——而这张表记录了它与 FineWeb 在哪里分道扬镳。

现在把规则用到两个语料上。第一个是 c0，即 :numref:`sec_lm_crawl` 的爬取文档，没有任何质量过滤器碰过它们。第二个是*审计流*：同一转储的 FineWeb 输出的 20,000 篇文档，取自其某个文件的每第 45 行，不含我们存档文件的那些行。FineWeb 已经把这些规则应用到了流上，所以一条规则若在流上仍然触发，就标出了我们的实现与 FineWeb 出现分歧的地方。这个单元格还会把规则应用到 FineWeb-2 的六种语言各 500 篇文档上——FineWeb-2 是 FineWeb 的多语后继者，它为每种语言用各自适配的规则做了过滤。

```{.python .input #quality-filtering-rules-run}
%%tab pytorch
def run_rules(texts):
    with concurrent.futures.ProcessPoolExecutor(
            min(8, os.cpu_count()),
            mp_context=multiprocessing.get_context('spawn')) as ex:
        return list(ex.map(d2l.heuristic_filters, texts, chunksize=100))

t0 = time.time()
C0 = d2l.c0_documents()  # rebuilt from the pinned range (cached)
C0_CODES = dict(zip([d.id for d in C0], run_rules([d.text for d in C0])))
STREAM['codes'] = run_rules(STREAM.text.tolist())
S['codes'] = STREAM.codes[STREAM.role == 'stream'].to_list()
print(f'rules on {len(C0):,} c0 and {len(STREAM):,} stream documents: '
      f'{time.time() - t0:.0f} s')

def histogram(codes):
    first = collections.Counter(c[0] for c in codes if c)
    fired = collections.Counter(x for c in codes for x in c)
    return first, fired

rows = []
for name, codes in (('c0', list(C0_CODES.values())), ('stream', S.codes)):
    first, fired = histogram(codes)
    for code in d2l.GOPHER_CFG:
        rows.append(dict(corpus=name, code=code, first=first[code],
                         fired=fired[code]))
hist = pd.DataFrame(rows).pivot(index='code', columns='corpus',
                                values=['first', 'fired'])
hist = hist.reindex(list(d2l.GOPHER_CFG)).fillna(0).astype(int)
print(hist.to_string())
for name, codes in (('c0', list(C0_CODES.values())), ('stream', S.codes)):
    n_drop = sum(bool(c) for c in codes)
    print(f'{name}: {len(codes):,} in, {n_drop:,} removed '
          f'({n_drop / len(codes):.1%}), {len(codes) - n_drop:,} kept')
pairs = collections.Counter(
    (a, b) for c in C0_CODES.values() for i, a in enumerate(c)
    for b in c[i + 1:])
say('c0, rules that fire together most often:',
    '; '.join(f'{a} + {b} ({n:,})' for (a, b), n in pairs.most_common(3)))

FW2_LANGS = ('deu_Latn', 'swh_Latn', 'hin_Deva', 'cmn_Hani', 'jpn_Jpan',
             'tha_Thai')
rows = []
for lang in FW2_LANGS:
    codes = STREAM.codes[STREAM.role == f'fw2_{lang}']
    k, n = sum(bool(c) for c in codes), len(codes)
    lo, hi = d2l.wilson_ci(k, n)
    first = collections.Counter(c[0] for c in codes if c).most_common(1)
    other = sum(bool(set(c) - {'gopher_stop_words'}) for c in codes)
    rows.append(dict(language=lang, n=n, removed=k, rate=k / n, lo=lo,
                     hi=hi, top_rule=first[0][0] if first else '-',
                     rate_without_stop_words=other / n))
LANG_TABLE = pd.DataFrame(rows)
print('FineWeb-2 (each already filtered with its own language rules), '
      'under these English rules:')
print(LANG_TABLE.round(3).to_string(index=False))
R['rules'] = dict(hist=hist.reset_index().to_dict('list'),
                  c0_removed=sum(bool(c) for c in C0_CODES.values()),
                  stream_removed=int(S.codes.map(bool).sum()),
                  pairs=[[a, b, n] for (a, b), n in pairs.most_common(3)],
                  languages=LANG_TABLE.to_dict('records'))
```

在 c0 上，规则剔除了 2,256 篇中的 3,288 篇，约 69%；在流上剔除了 20,000 篇中的 317 篇，即 1.6%。`first` 列说明每篇被剔除的文档记到哪条规则头上：重复文本以 571 篇领先，其次是含字母的词太少（403 篇）和词数太少（322 篇）。`fired` 列讲的则是另一个故事。行标点规则在 1,150 篇上触发，重复字符规则在 937 篇上触发，但两者都排在序列靠后位置，所以它们的文档通常被记到更早的规则头上。最常一起触发的规则对——含字母的词与行标点、行标点与短行——描述的是同一类页面：一列没有句号的短行，比如菜单、链接列表或商品表。因此清单中的剔除计数取决于规则的顺序，而保留下来的文档集合则不然。

在流上，FineWeb 的四条规则一次也不触发，这正是一次忠实实现应有的结果。真正触发的是词方面的 Gopher 规则（含字母的词 108 次、词数 104 次）——一致性表恰在这些规则上发现差异：流上那 1.6% 的大部分是落在词数阈值附近的文档，而两种分词器对它们的计数并不一致。

六种语言展示了英文规则在他处会怎样。德语和斯瓦希里语丢了 96% 和 93% 的文档，几乎全部归于停用词规则——它要求八个英文功能词中出现两个；去掉这条规则，它们只会丢掉 28% 和 16%。中文、日文和泰文则丢了每一篇文档。这些文字不用空格分词，于是两个标点之间的一串字符被算作一个"词"，一页就词数少、长词少而标点 token 多，词数规则或含字母词规则便在一页页上触发。印地语确实用空格分词，文档也丢光了，但原因在我们自己的代码，不在规则。我们的词模式用了 Python 的 `\w`，它不把天城文元音附标算作词字符，于是每个词碎成一两个字母的片段，平均词长掉到 3 以下。datatrove 的词元化器把附标和字母一起保留，所以印地语的 100% 度量的是我们的重新实现，而不是 FineWeb 实际运行的规则。这些文档每一篇都已经通过了 FineWeb-2 为其语言准备的自有过滤器。泰文上 100% 的剔除率度量的是规则，不是泰文网页。

### 困惑度过滤器
:label:`subsec_lm_quality_ppl}

另一种廉价的过滤器用语言模型取代规则。CCNet
（Wenzek et al., 2020）在每种语言的 Wikipedia 上训练一个小 n-gram 模型，用它给每个爬取段落打分，再按低、中、高困惑度把爬取切成三份；最低的那一份最像 Wikipedia。这个想法很有吸引力：干净文本的模型应当觉得干净文本是可以预测的。我们用一个小型已发布解码器 Qwen3-0.6B-Base 当作干净文本的模型来检验它。这个单元格计算 3,000 篇流文档各自前 512 个 token 上的平均负对数似然，并打印出十个最可预测和十个最难预测的。

```{.python .input #quality-filtering-ppl}
%%tab pytorch
N_PPL = 60 if SMALL else 3000  # stream documents scored
model, tok = d2l.load_hf(PPL_MODEL, dtype=DTYPE)
dev = next(model.parameters()).device
sample = S.sample(n=N_PPL, random_state=0).reset_index(drop=True)
ids = tok(sample.text.tolist(), truncation=True, max_length=MAX_LEN,
          add_special_tokens=False)['input_ids']
nll, t0 = np.empty(len(ids)), time.time()
for b in d2l._edu_batches([len(r) for r in ids], 8, 8 * MAX_LEN):
    T = len(ids[b[0]])  # right padding: the mask hides the tail
    X = torch.tensor([ids[i] + [0] * (T - len(ids[i])) for i in b],
                     device=dev)
    mask = torch.tensor([[1] * len(ids[i]) + [0] * (T - len(ids[i]))
                         for i in b], device=dev)
    with torch.inference_mode():
        z = model(input_ids=X, attention_mask=mask).logits[:, :-1].float()
        ce = F.cross_entropy(z.transpose(1, 2), X[:, 1:], reduction='none')
        nll[b] = ((ce * mask[:, 1:]).sum(1) / mask[:, 1:].sum(1)).cpu()
print(f'{len(ids):,} documents in {time.time() - t0:.0f} s, {d2l.lm_peak()}')
del model
d2l.lm_free()
sample['nll'] = nll
q = np.quantile(nll, [0.05, 0.25, 0.5, 0.75, 0.95])
print('NLL per token (nats), 5/25/50/75/95th percentiles:',
      ' '.join(f'{v:.2f}' for v in q))
order = sample.sort_values('nll')
for title, part in (('lowest', order.head(10)), ('highest', order.tail(10))):
    print(f'\n10 {title}:')
    for _, r in part.iterrows():
        print(f'  {r.nll:5.2f}  {r.text[:80]!r}')
print('\n' + ATTRIBUTION)
if not SMALL:
    R['ppl'] = dict(n=len(ids), quantiles=q.tolist(),
                    lowest=order.id.head(10).tolist(),
                    highest=order.id.tail(10).tolist())
```

中位数文档每 token 约花 2.9 nats。最可预测的文档并不就是最好的那些。它们是一个论坛的样板文字（"Please be mindful of our community standards"），以及一连串流畅而平庸的科普："Operating systems are the software that manages ..."、"In today's digital age, a strong online presence is crucial ..."、"Greetings, readers! I am excited to delve into the topic of ..."。这些文字读起来很像语言模型写的，而语言模型觉得这样的文本可预测，原因显而易见。最难预测的文档大多是改写（spun）文本（"As have a peek at these guys you can see regarding the a lot more than pokies"），外加几页诚实的非正式页面，比如一条园艺博客的评论和一组铁路照片网站。困惑度度量的是与参照模型训练数据的相似度。极低的值指向样板文字和机器写的文章，极高的值指向改写文本，也指向不寻常但真实的写作，而两端都不是质量的定义。

## 模型标签上的分类器
:label:`subsec_lm_quality_classifier`

规则和困惑度过滤器用易于计算却离我们在意的东西很远的统计量定义质量。分类器的配方则把定义搬进了文字。某人写下一份评分标准，一个大模型把它应用到一批文档的样本上，一个小模型学会从一个文档预测大模型的分数，小模型预测上的一个阈值从语料中选出文档。大模型大约读五十万篇文档；小模型读数十亿篇。FineWeb-Edu 是最有名的实例。Llama-3-70B-Instruct 在一份累加式评分标准下给 450,000 篇 FineWeb 文档打分，一个冻结的 109M 参数编码器上的回归头学会了这些分数，语料保留四舍五入预测至少为 3 的那些文档。DCLM（Li et al., 2024）则训练一个 fastText 分类器，把指令式文本和论坛里高质量的回答与随机网页区分开，并按该分类器的分数保留其池中前十分之一。Nemotron-CC（Su et al., 2024）组合若干分类器，把文档分进质量桶（quality buckets），供混合权重另行加权，而不是只在单一阈值上切割。

评分标准就是定义本身。FineWeb-Edu 的那份问的是"该页面是否具有很高的教育价值，并能在从小学到中学阶段的教育场景中用于教学"，并逐项给分：给"与教育主题相关的一些基础信息"一分；给"适合教育用途并引入与学校课程相关的关键概念"的摘录三分；只有"在其教育价值上出类拔萃"才给五分。招聘工程师的一页写得再好，至多得第一分。`EDU_RUBRIC` 一字不差地保存已发布的提示词；它打分的摘录是文档的前 1,500 个字符。

```{.python .input #quality-filtering-label-def}
%%tab pytorch
#@save
EDU_RUBRIC = (  # the released annotation prompt (HuggingFaceFW/fineweb-edu-
    # llama3-annotations, ODC-By); the extract is the text's first 1,500
    # characters (the released prompts hold such a cut)
    'Below is an extract from a web page. Evaluate whether the page has a '
    'high educational value and could be useful in an educational setting '
    'for teaching from primary school to grade school levels using the '
    'additive 5-point scoring system described below. Points are '
    'accumulated based on the satisfaction of each criterion:\n\n'
    '- Add 1 point if the extract provides some basic information relevant '
    'to educational topics, even if it includes some irrelevant or '
    'non-academic content like advertisements and promotional material.\n'
    '- Add another point if the extract addresses certain elements '
    'pertinent to education but does not align closely with educational '
    'standards. It might mix educational content with non-educational '
    'material, offering a superficial overview of potentially useful '
    'topics, or presenting information in a disorganized manner and '
    'incoherent writing style.\n'
    '- Award a third point if the extract is appropriate for educational '
    'use and introduces key concepts relevant to school curricula. It is '
    'coherent though it may not be comprehensive or could include some '
    'extraneous information. It may resemble an introductory section of a '
    'textbook or a basic tutorial that is suitable for learning but has '
    'notable limitations like treating concepts that are too complex for '
    'grade school students. \n'
    '- Grant a fourth point if the extract highly relevant and beneficial '
    'for educational purposes for a level not higher than grade school, '
    'exhibiting a clear and consistent writing style. It could be similar '
    'to a chapter from a textbook or a tutorial, offering substantial '
    'educational content, including exercises and solutions, with minimal '
    'irrelevant information, and the concepts aren\'t too advanced for '
    'grade school students. The content is coherent, focused, and valuable '
    'for structured learning.\n'
    '- Bestow a fifth point if the extract is outstanding in its '
    'educational value, perfectly suited for teaching either at primary '
    'school or grade school. It follows detailed reasoning, the writing '
    'style is easy to follow and offers profound and thorough insights '
    'into the subject matter, devoid of any non-educational or complex '
    'content.\n\nThe extract:\n{extract}\n\nAfter examining the extract: \n'
    '- Briefly justify your total score, up to 100 words.\n'
    '- Conclude with the score using the format: “Educational score:  '
    '<total points>”\n\nRemember to assess from the AI Assistant '
    'perspective, utilizing web search knowledge as necessary. To evaluate '
    'the response in alignment with this additive scoring model, we’ll '
    'systematically attribute points based on the outlined criteria.')

#@save
def edu_label_scores(model, tokenizer, prompts, batch_size=16, *,
                     max_batch_tokens=24_576, prefix='Educational score: ',
                     extra_space=False):
    """(len(prompts), 6) float64: the probabilities of the next tokens
    '0' ... '5' after each prompt as a user turn of the chat template
    (non-thinking), the assistant's answer started with prefix. Prompts are
    sorted by length and left-padded into batches of at most batch_size
    rows and max_batch_tokens tokens with padding (a longer prompt runs
    alone); only the last position's logits are computed; rows come back
    in input order. The prompt is tokenized as if the digit followed the
    prefix, so a prefix ending in spaces splits as in the model's own text.
    With extra_space, the probability of digit d also counts the answers
    that write one more space first: p(d) + p(space) p(d | space). The six
    probabilities need not sum to one: the rest is what the model puts on
    other tokens."""
    ids, digits, space = d2l._edu_label_ids(tokenizer, prompts, prefix,
                                            extra_space)
    want = digits + ([space] if extra_space else [])
    pad = tokenizer.pad_token_id
    pad = tokenizer.eos_token_id if pad is None else pad
    device = next(model.parameters()).device

    def last_probs(ids):
        out = np.empty((len(ids), len(want)))
        for b in d2l._edu_batches([len(r) for r in ids], batch_size,
                                  max_batch_tokens):
            T = len(ids[b[0]])
            X = torch.tensor([[pad] * (T - len(ids[i])) + ids[i] for i in b],
                             device=device)
            mask = torch.tensor([[0] * (T - len(ids[i])) + [1] * len(ids[i])
                                 for i in b], device=device)
            pos = (mask.cumsum(-1) - 1).clamp(min=0)
            with torch.inference_mode():
                z = model(input_ids=X, attention_mask=mask, position_ids=pos,
                          use_cache=False, logits_to_keep=1).logits[:, -1]
                out[b] = z.float().log_softmax(-1)[:, want].exp().cpu().numpy()
        return out

    P = last_probs(ids)
    if not extra_space:
        return P
    Q = last_probs([x + [space] for x in ids])
    return P[:, :6] + P[:, 6:7] * Q[:, :6]

```

已发布的流程要求模型先写一段最长 100 字的理由，再写"Educational score: N"。每篇文档生成一百个词是慢的部分，而解析它们又脆弱，于是我们跳过这一步。`edu_label_scores` 让模型的回答以 `Educational score: ` 开头，并通过一次前向传播读出六个数字作为下一个 token 的概率。标签是最可能的那个数字，而*期望分数* $\sum_d d\,p(d) / \sum_d p(d)$ 把模型的不确定性保留为一个 0 到 5 之间的数。一个细节比看上去更重要：已发布的格式在数字之前放两个空格，所以模型可能先写一个空格再写数字。启用 `extra_space` 后，数字 $d$ 的概率为 $p(d) + p(\textrm{space})\, p(d \mid \textrm{space})$；对 Qwen3.8-27B 而言这条第二路径约占 15% 的概率，忽略它会改变约百分之一的标签。

标注模型是 Qwen3.8-27B 的 RedHat W4A16 构建版本，权重以 4 位存储、激活以 16 位计算（:numref:`sec_lm_gptq`），从而能放进一块 24 GB 的 RTX 4090，而它 54 GB 的 bf16 权重放不进去。每个 GPU 上由一台 vLLM 服务器持有一份，`edu_label_scores_served` 发给它的正是 `edu_label_scores` 本会喂给本地模型的那些 token id。每台服务器一次只接一个请求。这比需要的慢，而且是有意的。一台对并发请求做批处理的服务器会改变其浮点加法的顺序，于是某个提示词的概率取决于与它同批的其他提示词，接近的平票就可能翻转标签。一次一个请求，每台服务器对同一提示词都返回同样的比特（为什么这样做，:numref:`sec_lm_deterministic_inference` 有解释）。构建读取标签，校验随标签保存的来源信息，并打印试运行的核查：在另一台服务器上、以倒序对 32 个提示词重新打分。

```{.python .input #quality-filtering-label-live}
%%tab pytorch
LABEL_KEY = 'lm-edu-annot-22k-v1'
PROVENANCE = dict(labeller=f'{LABELLER}@{pins[LABELLER]}',
                  server=f'vLLM {d2l.EDU_LABELLER_LOCAL["vllm"]}',
                  score_prefix=SCORE_PREFIX, extra_space=EXTRA_SPACE)
if LABEL_KEY not in d2l.DATA_HUB:
    print(f'{LABEL_KEY} is not registered yet')
else:  # the labeller runs on four GPUs: a build reads its labels
    reg = pd.read_parquet(d2l.lm_artifact(LABEL_KEY))
    for k, v in PROVENANCE.items():
        assert (reg[k] == v).all(), f'the labels were made with another {k}'
    say('labels by', ', '.join(f'{k} {v!r}' for k, v in PROVENANCE.items()))
    one = reg[reg.qwen_probs_one.notna()]  # the pilot's check, stored
    P1, P = (np.stack(one[c].to_numpy()) for c in ('qwen_probs_one',
                                                    'qwen_probs'))
    print(f'{len(one)} prompts scored twice (another server, another '
          f'order): largest |dp| {np.abs(P1 - P).max():.4f}, same label '
          f'{np.mean(P1.argmax(1) == P.argmax(1)):.3f}')
```

核查 agreement 到打印出的最后一位。标签只做了一次，分成 `D2L_RERUN` 可以重新生成的三个部分：`edu-label-pilot` 标注 2,000 行测试行，`edu-label-0` 和 `edu-label-1` 标注 18,000 行训练行和 2,000 行验证行。四台服务器，每块 RTX 4090 一台，约一小时标完全部 22,000 行。试运行还多做了一件事：按已发布流程要求模型在每行测试行上先给理由再给分，并统计模型在冒号和数字之间写的内容：2,000 个回答中有 1,970 个用一个空格，30 个用两个，这把 `SCORE_PREFIX` 定为一个空格，同时保留对第二个空格的修正。这些回答还是同一模型对测试行的第二次标注，下面标签噪声上限一节需要它。

```{.python .input #quality-filtering-label-regen}
%%tab pytorch
ANNOT_FILE = os.path.join(RERUN_DIR, 'lm-edu-annot-22k-v1.parquet')
LABEL_PARTS = {  # name: (splits, positions in the sample's order)
    'edu-label-pilot': ('test', range(20000, 22000)),
    'edu-label-0': ('train', range(0, 9000)),
    'edu-label-1': ('train+val', range(9000, 20000))}
# the released format "Educational score:  N", and the markdown forms that
# instruction models write ("**Educational score:** 3", "...: **3**")
SCORE_RE = re.compile(r'Educational score:([\s*]*)(\d)', re.IGNORECASE)
MERGED = False  # whether this run wrote ANNOT_FILE

def with_servers(work):
    """work(urls) with one labeller server per visible GPU, stopped after."""
    servers = d2l.edu_label_servers()
    try:
        t0 = time.time()
        with concurrent.futures.ThreadPoolExecutor(len(servers)) as ex:
            urls = list(ex.map(lambda s: s.start(), servers))
        print(f'{len(urls)} labeller servers ready in '
              f'{time.time() - t0:.0f} s')
        return work(urls)
    finally:
        for s in servers:
            s.stop()

def label_part(name, base, urls, tok):
    splits, positions = LABEL_PARTS[name]
    rows = base.iloc[list(positions)]
    assert rows.split.isin(splits.split('+')).all(), f'{name}: other rows'
    t0 = time.time()
    P = d2l.edu_label_scores_served(urls, tok, rows.prompt.tolist(),
                                    model=LABELLER, prefix=SCORE_PREFIX,
                                    extra_space=EXTRA_SPACE,
                                    concurrency=LABEL_CONCURRENCY)
    print(f'{name}: {len(rows):,} rows in {time.time() - t0:.0f} s on '
          f'{len(urls)} servers')
    part = pd.DataFrame(dict(row=rows.row.to_numpy(), qwen_probs=list(P)))
    part = part.assign(**PROVENANCE)  # checked when the parts are merged
    if name == 'edu-label-pilot':
        # a server batches concurrent requests, which changes the order of
        # the additions and so the bits, so each server takes one at a
        # time; then 32 prompts across the length range give the same bits
        # on the last server, in reverse order
        order = np.argsort(rows.prompt.str.len().to_numpy(), kind='stable')
        pick = order[np.linspace(0, len(rows) - 1, 32).astype(int)]
        one = d2l.edu_label_scores_served(
            urls[-1:], tok, rows.prompt.iloc[pick[::-1]].tolist(),
            model=LABELLER, prefix=SCORE_PREFIX, extra_space=EXTRA_SPACE,
            concurrency=1)[::-1]
        dp = np.abs(one - P[pick]).max()
        same = np.mean(one.argmax(1) == P[pick].argmax(1))
        print(f'32 prompts again, on one server in reverse order: largest '
              f'|dp| {dp:.4f}, same label {same:.3f}')
        assert dp <= 1e-6, 'the scores depend on the server or the order'
        alone = [None] * len(part)
        for j, i in enumerate(pick):
            alone[i] = one[j]
        part['qwen_probs_one'] = alone
        # the released protocol on every pilot row (justify, then score):
        # the second annotation of the test rows
        just = rows
        t0 = time.time()
        with concurrent.futures.ThreadPoolExecutor(16 * len(urls)) as ex:
            gens = list(ex.map(lambda i: d2l._vllm_post(
                urls[i % len(urls)], '/chat/completions', dict(
                    model=LABELLER, temperature=0, seed=0, max_tokens=512,
                    messages=[{'role': 'user',
                               'content': just.prompt.iloc[i]}],
                    chat_template_kwargs={'enable_thinking': False})),
                range(len(just))))
        gens = [g['choices'][0]['message'] for g in gens]
        gens = [g.get('content') or g.get('reasoning_content') or ''
                for g in gens]
        found = [SCORE_RE.search(g) for g in gens]
        seps = collections.Counter(m.group(1) for m in found if m)
        print(f'{len(gens):,} justification-first answers in '
              f'{time.time() - t0:.0f} '
              f's; unparsable {sum(m is None for m in found)}; text between '
              'the colon and the digit: ' + ', '.join(
                  f'{k!r} {n}' for k, n in seps.most_common()))
        part['qwen_just_score'] = pd.array(
            [int(m.group(2)) if m else None for m in found], dtype='Int64')
        part['qwen_just_sep'] = [m.group(1) if m else None for m in found]
        part['qwen_just_text'] = gens
    # a temporary name, then a rename: a part written by another process
    # (the parts may run at once) is either absent or complete
    path = d2l.lm_save_table(f'{name}.{os.getpid()}.tmp.parquet', part,
                             on='row', key=LABEL_KEY)
    os.replace(path, os.path.join(RERUN_DIR, ARTIFACTS[name][1]))

if RERUN & set(LABEL_PARTS):
    base = d2l._edu_annot_sample()  # the 22,000 sampled rows, unlabelled
    tok = transformers.AutoTokenizer.from_pretrained(
        LABELLER, revision=pins[LABELLER])
    with_servers(lambda urls: [label_part(name, base, urls, tok) for name
                               in sorted(RERUN & set(LABEL_PARTS))])
    parts = [os.path.join(RERUN_DIR, ARTIFACTS[n][1]) for n in LABEL_PARTS]
    if all(map(os.path.exists, parts)):  # merge; the same bytes from any run
        lab = pd.concat([pd.read_parquet(p) for p in parts],
                        ignore_index=True)
        for k, v in PROVENANCE.items():  # all parts under this protocol
            assert (lab[k] == v).all(), f'a part has another {k}: rerun it'
        assert lab.row.is_unique and len(lab) == len(base)
        lab['qwen_probs_one'] = [x if isinstance(x, np.ndarray) else None
                                 for x in lab.qwen_probs_one]
        full = base.merge(lab, on='row', validate='1:1')
        P = np.stack(full.qwen_probs.to_numpy())
        full['qwen_score'] = P.argmax(1)
        full['qwen_expected'] = (P * np.arange(6)).sum(1) / P.sum(1)
        tmp = ANNOT_FILE + f'.{os.getpid()}.tmp'
        full.sort_values('row').to_parquet(tmp, index=False,
                                           compression='zstd')
        os.replace(tmp, ANNOT_FILE)
        MERGED = True
        print(f'merged {len(full):,} rows into {ANNOT_FILE}, sha1 '
              f'{hashlib.sha1(open(ANNOT_FILE, "rb").read()).hexdigest()}')
```

我们的标签来自比 FineWeb-Edu 更新的一款模型。这 22,000 篇文档是已发布标注的一个样本，所以每一篇也带着 Llama-3-70B-Instruct 在 2024 年用同一提示词给出的分数。比较两者很容易，也很容易误读。与一个标注者的 agreement 不能说明哪个标签更好：两个标注者分歧之处，谁都可能错，第三个模型只会再多一个意见。这里的比较是描述性的。它告诉我们两个模型如何使用评分尺度，以及它们是否对文档排序一致；练习 :exref:`ex_lm_quality-two-labellers` 比较两个标注者各自产出的过滤器。

```{.python .input #quality-filtering-agreement}
%%tab pytorch
def load_annotations():
    """The labelled rows, sorted by row: this run's merge, else the
    registered file, else (a pilot run) the sample with the pilot's labels
    only."""
    if MERGED:
        print('labels: this run\'s merge')
        return pd.read_parquet(ANNOT_FILE)
    if LABEL_KEY in d2l.DATA_HUB:
        print(f'labels: {LABEL_KEY}')
        return pd.read_parquet(d2l.lm_artifact(LABEL_KEY))
    print('labels: the pilot\'s rows only')
    lab = pd.read_parquet(os.path.join(RERUN_DIR,
                                       ARTIFACTS['edu-label-pilot'][1]))
    df = d2l._edu_annot_sample().sort_values('row', ignore_index=True)
    df = df.merge(lab, on='row', how='left')
    P = np.stack([p if isinstance(p, np.ndarray) else np.full(6, np.nan)
                  for p in df.qwen_probs])
    df['qwen_score'] = pd.array(np.where(np.isnan(P[:, 0]), np.nan,
                                         np.nan_to_num(P).argmax(1)),
                                dtype='Int64')
    df['qwen_expected'] = (P * np.arange(6)).sum(1) / P.sum(1)
    return df

def boot_ci(stat, n, n_boot=1000, seed=0):
    """stat(rows) and its 95% percentile bootstrap interval over n rows."""
    rng = np.random.default_rng(seed)
    reps = [stat(rng.integers(n, size=n)) for _ in range(n_boot)]
    return stat(np.arange(n)), np.nanquantile(reps, [0.025, 0.975])

def kappa_ci(a, b, n_boot=1000, seed=0):
    """Binary kappa and its percentile bootstrap interval over rows."""
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    return boot_ci(lambda i: d2l.cohen_kappa(a[i], b[i]), len(a), n_boot,
                   seed)

def spearman(x, y):
    return pd.Series(x).rank().corr(pd.Series(y).rank())

ANNOT = load_annotations()
lab = ANNOT[ANNOT.qwen_score.notna()]
q, l = lab.qwen_score.astype(int).to_numpy(), lab.llama_score.to_numpy()
e = lab.qwen_expected.to_numpy()
mass = np.stack(lab.qwen_probs.to_numpy()).sum(1)
say(f'{len(lab):,} rows; probability on the six digits (a second space '
    f'counted): median {np.median(mass):.3f}, 1st percentile '
    f'{np.quantile(mass, 0.01):.3f}')
assert np.median(mass) >= 0.9, 'the label is an argmax over little mass'
SHARES = pd.DataFrame({'score >=': range(1, 6),
                       'Qwen3.8-27B': [np.mean(q >= k) for k in range(1, 6)],
                       'Llama-3-70B': [np.mean(l >= k) for k in range(1, 6)]})
print('share of the rows at or above each score:')
print(SHARES.round(4).to_string(index=False))
rho, (rho_lo, rho_hi) = boot_ci(lambda i: spearman(e[i], l[i]), len(e))
kb, (kb_lo, kb_hi) = kappa_ci(q >= THRESH_LABEL, l >= THRESH_LABEL)
qwk = d2l.quadratic_kappa(q, l)
share_l = np.mean(l >= THRESH_LABEL)  # Qwen cut at Llama's share
km = d2l.cohen_kappa(e >= np.quantile(e, 1 - share_l), l >= THRESH_LABEL)
print(f'ranking: Spearman of the expected score against Llama-3-70B\'s '
      f'score {rho:.3f} [{rho_lo:.3f}, {rho_hi:.3f}]')
say(f'labels: exact agreement {np.mean(q == l):.3f}; quadratic-weighted '
    f'kappa {qwk:.3f}; binary (score >= {THRESH_LABEL}) kappa {kb:.3f} '
    f'[{kb_lo:.3f}, {kb_hi:.3f}]; with Qwen cut at Llama\'s share '
    f'({share_l:.3f}) {km:.3f}')
print('rows: Llama-3-70B score, columns: Qwen3.8-27B score')
print(pd.crosstab(pd.Series(l, name='llama'), pd.Series(q, name='qwen'))
      .reindex(index=range(6), columns=range(6), fill_value=0).to_string())

just = []
if 'qwen_just_text' in lab:  # the pilot's justification-first answers
    n_gen = int(lab.qwen_just_text.notna().sum())
    just = lab[lab.qwen_just_score.notna()]
    print(f'\n{n_gen:,} justification-first answers, {n_gen - len(just)} '
          'without a parsable score')
    assert n_gen - len(just) <= 0.1 * n_gen, 'the score format changed'
if len(just):
    jq = just.qwen_just_score.astype(int).to_numpy()
    dq = just.qwen_score.astype(int).to_numpy()
    jk, (jk_lo, jk_hi) = kappa_ci(jq >= THRESH_LABEL, dq >= THRESH_LABEL)
    say(f'the two protocols of Qwen3.8-27B on {len(jq):,} rows: '
        f'exact agreement {np.mean(jq == dq):.3f}, quadratic-weighted '
        f'kappa {d2l.quadratic_kappa(jq, dq):.3f}, binary kappa {jk:.3f} '
        f'[{jk_lo:.3f}, {jk_hi:.3f}]; share >= {THRESH_LABEL}: digit '
        f'probabilities {np.mean(dq >= THRESH_LABEL):.4f}, justification '
        f'first {np.mean(jq >= THRESH_LABEL):.4f}')
    print('rows: digit probabilities, columns: justification first')
    print(pd.crosstab(pd.Series(dq, name='digits'),
                      pd.Series(jq, name='justified'))
          .reindex(index=range(6), columns=range(6), fill_value=0)
          .to_string())
    R['protocol'] = dict(n=len(jq), unparsable=n_gen - len(jq),
                         exact=np.mean(jq == dq),
                         qwk=d2l.quadratic_kappa(jq, dq),
                         kappa_bin=[jk, jk_lo, jk_hi],
                         share_digits=np.mean(dq >= THRESH_LABEL),
                         share_justified=np.mean(jq >= THRESH_LABEL))
R['agreement'] = dict(n=len(lab), exact=np.mean(q == l), qwk=qwk,
                      kappa_bin=[kb, kb_lo, kb_hi], kappa_matched=km,
                      spearman_expected=[rho, rho_lo, rho_hi],
                      shares=SHARES.to_dict('list'),
                      digit_mass=[np.median(mass), np.quantile(mass, 0.01)])
```

两个模型使用尺度的方式截然不同。Llama-3-70B 给约 9% 的文档打 3 分及以上，Qwen3.8-27B 只给约 1.4%；在 2 分及以上处，两比例分别为 31% 和 6%。交叉表显示约一分的整体偏移。Llama 打了 3 分的 1,610 篇文档中，Qwen 给 837 篇打 1 分、634 篇打 2 分、138 篇打 3 分。然而两个模型给文档排序的方式一致：Qwen 期望分数与 Llama 分数的 Spearman 相关约 0.76，区间很窄。阈值处的二元 agreement 只有 0.24 的 Cohen kappa，偏低是因为两者把尺度切在不同的位置；把 Qwen 的期望分数切到保留 Llama 比例的位置，kappa 就升到 0.65。分歧主要是尺度上的，而非排序上的。

我们沿用评分标准自己的切法——Qwen 尺度上 3 分及以上——作为本节"教育性"的定义。在这个更严的尺度上，它比 FineWeb-Edu 的过滤器更严，下面的阈值单元格说明它保留多少。

第二种流程度量的则是另一件事：单个模型标签的稳定性。同一台 Qwen3.8-27B 被要求先给理由时，只在一半的测试行上给出相同分数，主要是把 1 分改成 0 分，但在 3 分的二元判断上 agreement 达到 kappa 0.66。它的分数偏低：达到 3 分的行占 1.05%，而数字流程下为 1.80%。下一个单元格把 Qwen 的分数固定为训练标签并切分各行。

```{.python .input #quality-filtering-labels-choice}
%%tab pytorch
complete = ANNOT.qwen_score.notna().all()
TRAIN_LABEL = 'qwen_score'  # always: the released labels are compared only
OTHER_LABEL = 'llama_score'
print(f'training labels: {TRAIN_LABEL}' + (
    '' if complete else
    ' (Qwen labels cover the pilot rows only: this run is a pilot)'))
if not complete:
    assert not RERUN & {'quality-results', 'quality-flags'}, (
        'regenerate edu-label-0 and edu-label-1 before the results')
    ANNOT['qwen_score'] = ANNOT.qwen_score.fillna(-1).astype(int)
ANNOT['qwen_score'] = ANNOT.qwen_score.astype(int)
SPLIT = {k: ANNOT[ANNOT.split == k].reset_index(drop=True)
         for k in ('train', 'val', 'test')}
print({k: len(v) for k, v in SPLIT.items()})
```

小模型是一个冻结的嵌入模型加一个线性头。`embed_docs` 用 Qwen3-Embedding-0.6B 编码每篇文档的前 512 个 token，并按 :numref:`sec_lm_text_embeddings` 的方式做池化：取最后一个 token 的向量，在左侧填充使最后一个 token 永远是真实的，并加上指令——那是 Qwen 的嵌入模型为查询保留的。向量长度为 1，以 16 位存储。

```{.python .input #quality-filtering-embed-def}
%%tab pytorch
#@save
def embed_docs(texts, model_id='Qwen/Qwen3-Embedding-0.6B', max_len=512,
               batch=64, pool='last', device=None):
    """(len(texts), d) float16 unit vectors of documents under a frozen
    embedder, in input order: d2l.load_encoder and d2l.embed_texts with
    the model's padding side (left for last-token pooling), the first
    max_len tokens, batches of similar length; bf16 on a GPU, fp32 on the
    CPU."""
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    side = d2l._EMBEDDERS.get(model_id, {}).get(
        'padding_side', 'left' if pool == 'last' else 'right')
    model, tok = d2l.load_encoder(
        model_id, dtype=torch.bfloat16 if device == 'cuda' else torch.float32,
        device=device, padding_side=side)
    Z = d2l.embed_texts(model, tok, list(texts), pooling=pool,
                        batch_size=batch, max_len=max_len, padding_side=side)
    del model
    d2l.lm_free()
    return Z.numpy().astype(np.float16)
```

22,000 篇标注文档和 20,000 篇流文档的向量已注册，连同已发布分类器对同一批文档的分数。爬取文档的向量不能托管，所以构建时算一次并在本地缓存。两道实时校验守着这些已注册向量：64 篇测试文档分别由 `embed_docs` 和 sentence-transformers 库重新嵌入，两者的余弦都必须与已注册向量匹配到 0.999。

```{.python .input #quality-filtering-embed}
%%tab pytorch
EMB_KEY = 'lm-data-emb-qwen3emb-v1'
if 'quality-emb' in RERUN:
    t0 = time.time()
    annot = d2l.embed_docs(ANNOT.text, EMBEDDER, MAX_LEN)
    stream = d2l.embed_docs(S.text, EMBEDDER, MAX_LEN)
    t_emb = (time.time() - t0) / (len(ANNOT) + len(S))
    t0 = time.time()
    rel_annot = d2l.released_edu_scores(ANNOT.text)
    rel_stream = d2l.released_edu_scores(S.text)
    t_rel = (time.time() - t0) / (len(ANNOT) + len(S))
    print(f'embedded and scored {len(ANNOT) + len(S):,} documents: '
          f'{1e3 * t_emb:.1f} and {1e3 * t_rel:.1f} ms each, {d2l.lm_peak()}')
    arrays = dict(annot_rows=ANNOT.row.to_numpy(), annot=annot,
                  stream_ids=S.id.to_numpy().astype(str), stream=stream,
                  released_annot=rel_annot, released_stream=rel_stream,
                  ms_per_doc=np.array([1e3 * t_emb, 1e3 * t_rel]))
    def write(path):
        members = {}
        for k, v in arrays.items():
            buf = io.BytesIO()
            np.save(buf, v, allow_pickle=False)
            members[k + '.npy'] = buf.getvalue()
        d2l.lm_write_zip(path, members)
    d2l.lm_save_rerun(ARTIFACTS['quality-emb'][1], write)
EMB = dict(np.load(d2l.lm_artifact(
    EMB_KEY, ARTIFACTS['quality-emb'][1] if 'quality-emb' in RERUN
    else None)))
assert (EMB['annot_rows'] == ANNOT.row.to_numpy()).all()
assert (EMB['stream_ids'] == S.id.to_numpy().astype(str)).all()

n_check = 16 if SMALL else 64  # live: our vectors and sentence-transformers
texts = SPLIT['test'].text[:n_check].tolist()
live = d2l.embed_docs(texts, EMBEDDER, MAX_LEN).astype(np.float32)
reg = EMB['annot'][ANNOT.index[ANNOT.split == 'test'][:n_check]].astype(
    np.float32)
st = SentenceTransformer(EMBEDDER, revision=pins[EMBEDDER],
                         device='cuda' if GPU else 'cpu',
                         model_kwargs=dict(dtype=DTYPE))
st.max_seq_length = MAX_LEN
oracle = st.encode(texts, batch_size=16, normalize_embeddings=True)
del st
d2l.lm_free()
cos_reg, cos_st = (np.sum(live * x, 1) / np.linalg.norm(x, axis=1)
                   / np.linalg.norm(live, axis=1) for x in (reg, oracle))
say(f'{n_check} test texts, cosine of embed_docs to the registered '
    f'vectors: min {cos_reg.min():.4f}; to sentence-transformers: min '
    f'{cos_st.min():.4f}')
assert SMALL or min(cos_reg.min(), cos_st.min()) >= 0.999

C0_EMB_CACHE = pathlib.Path('..', 'data', 'lm', 'c0', 'emb-qwen3emb-v1.npz')
C0_SHA = [hashlib.sha256(d.text.encode('utf-8')).hexdigest() for d in C0]
C0_EMB_KEY = f'{EMBEDDER}@{pins[EMBEDDER]} max_len={MAX_LEN} pool=last'
cache = dict(np.load(C0_EMB_CACHE)) if C0_EMB_CACHE.exists() else {}
if cache and str(cache.get('made_by', '')) != C0_EMB_KEY:
    print(f'{C0_EMB_CACHE} was made by {cache.get("made_by")}: discarded')
    cache = {}
have = dict(zip(cache.get('sha256', []), cache.get('emb', [])))
missing = [i for i, h in enumerate(C0_SHA) if h not in have]
if missing and GPU:  # the c0 vectors: never hosted (rule P1), cached here
    t0 = time.time()
    Z = d2l.embed_docs([C0[i].text for i in missing], EMBEDDER, MAX_LEN)
    have.update(zip([C0_SHA[i] for i in missing], Z))
    np.savez(C0_EMB_CACHE, sha256=np.array(list(have)),
             emb=np.stack(list(have.values())), made_by=np.array(C0_EMB_KEY))
    print(f'embedded {len(missing):,} c0 documents in '
          f'{time.time() - t0:.0f} s (cached in {C0_EMB_CACHE})')
    missing = []
C0_EMB = None if missing else np.stack([have[h] for h in C0_SHA])
print('c0 vectors:', f'{len(C0):,} from the local cache or this run'
      if C0_EMB is not None else
      f'{len(missing):,} of {len(C0):,} not cached and no GPU: c0 scores '
      'are read from the registered flags')
```

两者都匹配到 0.9998 或更好。输出里的另一行同样重要：64 段文本中有 29 段超过 512 个 token，所以我们的分类器和已发布的一样，是用开头来判断一篇长文档的。

在固定的向量上，分类器就是一个线性模型，几秒即可训练完。`fit_quality_head` 既可拟合分数上的回归——和已发布分类器一样——也可拟合二元标签"分数至少为 3"上的逻辑回归，即 :numref:`sec_softmax` 中 softmax 回归的两类情形。两者都用全批量 AdamW，从零权重和最优常数开始。`HashedBagClassifier` 是 fastText（Joulin et al., 2017）的模型——DCLM 用过的那个分类器——用 PyTorch 写成。一篇文档的一元词和二元词被哈希进一张约一百万个嵌入的表，取向量的平均，再把平均值映射为一个 logit。它既不需要 GPU 也不需要预训练模型，这使它成为没有这两者的读者可走的那条路。

```{.python .input #quality-filtering-heads-def}
%%tab pytorch
#@save
def fit_quality_head(X, y, kind='regression', epochs=200, lr=1e-3,
                     weight_decay=0.0, seed=0):
    """A linear head on fixed features, full-batch AdamW: kind='regression'
    fits the score by squared error, kind='logistic' a 0/1 label by
    logistic loss. Starts at zero weights and the best constant; returns
    the nn.Linear and the loss per epoch."""
    if kind not in ('regression', 'logistic'):
        raise ValueError(f'kind is regression or logistic, not {kind!r}')
    torch.manual_seed(seed)
    X = torch.as_tensor(np.array(X, dtype=np.float32))
    y = torch.as_tensor(np.array(y, dtype=np.float32))
    head = nn.Linear(X.shape[1], 1)
    with torch.no_grad():
        head.weight.zero_()
        m = y.mean()
        head.bias.fill_(m if kind == 'regression' else
                        torch.logit(m.clamp(1e-6, 1 - 1e-6)))
    loss_fn = (nn.MSELoss() if kind == 'regression'
               else nn.BCEWithLogitsLoss())
    opt = torch.optim.AdamW(head.parameters(), lr=lr,
                            weight_decay=weight_decay)
    losses = []
    for _ in range(epochs):
        opt.zero_grad()
        loss = loss_fn(head(X)[:, 0], y)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return head, losses

#@save
class HashedBagClassifier(nn.Module):
    """fastText's classifier: word n-grams of the lower-cased,
    whitespace-split text, hashed into num_buckets rows (zlib.crc32) of an
    embedding table, averaged, and mapped to num_outputs logits."""
    def __init__(self, num_buckets=2**20, dim=64, ngrams=(1, 2),
                 num_outputs=1):
        super().__init__()
        self.num_buckets, self.ngrams = num_buckets, tuple(ngrams)
        self.bag = nn.EmbeddingBag(num_buckets, dim, mode='mean',
                                   sparse=True)
        self.out = nn.Linear(dim, num_outputs)
        nn.init.uniform_(self.bag.weight, -1 / dim, 1 / dim)  # as fastText
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def hash_ids(self, text):
        import zlib
        w = text.lower().split()
        return [zlib.crc32(' '.join(w[i:i + n]).encode('utf-8'))
                % self.num_buckets for n in self.ngrams
                for i in range(len(w) - n + 1)]

    def featurize(self, texts):
        """(ids, offsets) of a batch of texts for nn.EmbeddingBag."""
        ids = [self.hash_ids(t) for t in texts]
        offsets = np.cumsum([0] + [len(x) for x in ids[:-1]])
        return (torch.tensor([i for x in ids for i in x], dtype=torch.long),
                torch.tensor(offsets, dtype=torch.long))

    def forward(self, ids, offsets):
        return self.out(self.bag(ids, offsets))
```

下一个单元格用训练行训练两个头，用它们的文本训练词袋，并读取已发布分类器已注册的分数。每个分类器都有自己的阈值 $t^*$，即在验证行上 F1 最好的那个；测试行只用于最终数字。在测试标签上选阈值会把 400 次尝试里最好的一次当成只有一次。验证行和测试行是已发布分类器自己的留出集，我们从它的训练代码复现而来（按种子 42 做分层 90/10 划分；复现的留出集给出的混淆矩阵与分类器卡片上的矩阵只差舍入），所以对已发布分类器而言这同样是样本外比较。

```{.python .input #quality-filtering-heads}
%%tab pytorch
def best_threshold(y, s, name=''):
    """The score threshold with the largest F1 (keep s >= t) on (y, s),
    among quantiles of s that keep 0.5% to 99% of the rows."""
    cand = np.unique(np.quantile(s, np.linspace(0.01, 0.995, 400)))
    f1 = [d2l.binary_f1(y, s >= t) for t in cand]
    i = int(np.argmax(f1))
    if i in (0, len(cand) - 1):
        print(f'WARNING: {name} t* is at the edge of the search grid')
    return float(cand[i])

def train_bag(texts, y, epochs=15, lr=0.5, batch=32, seed=0):
    """SGD on the hashed bag, summed loss (a step per document, as
    fastText), the rate decaying linearly to zero."""
    torch.manual_seed(seed)
    bag = d2l.HashedBagClassifier()
    feats = [torch.tensor(bag.hash_ids(t), dtype=torch.long) for t in texts]
    y = torch.as_tensor(np.asarray(y), dtype=torch.float32)
    opt = torch.optim.SGD(bag.parameters(), lr=lr)
    steps, step = epochs * math.ceil(len(texts) / batch), 0
    for _ in range(epochs):
        for b in torch.randperm(len(texts)).split(batch):
            for g in opt.param_groups:
                g['lr'] = lr * (1 - step / steps)
            ids = torch.cat([feats[i] for i in b])
            offsets = torch.tensor(np.cumsum([0] + [len(feats[i])
                                                   for i in b[:-1]]))
            loss = F.binary_cross_entropy_with_logits(
                bag(ids, offsets)[:, 0], y[b], reduction='sum')
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
    return bag

def bag_scores(bag, texts, batch=256):
    with torch.no_grad():
        return np.concatenate([torch.sigmoid(bag(*bag.featurize(
            texts[i:i + batch]))[:, 0]).numpy()
                               for i in range(0, len(texts), batch)])

X = {k: torch.tensor(EMB['annot'][(ANNOT.split == k).to_numpy()],
                     dtype=torch.float32) for k in SPLIT}
X['stream'] = torch.tensor(EMB['stream'], dtype=torch.float32)
Y = {k: SPLIT[k][TRAIN_LABEL].to_numpy() for k in SPLIT}
t0 = time.time()
reg_head, reg_loss = d2l.fit_quality_head(X['train'], Y['train'],
                                          'regression', epochs=500, lr=1e-2)
log_head, log_loss = d2l.fit_quality_head(
    X['train'], Y['train'] >= THRESH_LABEL, 'logistic', epochs=500, lr=1e-2)
print(f'heads: {time.time() - t0:.0f} s; final training loss: regression '
      f'{reg_loss[-1]:.3f} (MSE), logistic {log_loss[-1]:.3f}')
t0 = time.time()
bag = train_bag(SPLIT['train'].text.tolist(), Y['train'] >= THRESH_LABEL)
print(f'hashed bag: {time.time() - t0:.0f} s on the CPU')
released = {k: EMB['released_annot'][(ANNOT.split == k).to_numpy()]
            for k in SPLIT} | {'stream': EMB['released_stream']}
with torch.no_grad():
    SCORES = {'regression head': {k: reg_head(x)[:, 0].numpy()
                                  for k, x in X.items()},
              'logistic head': {k: torch.sigmoid(log_head(x)[:, 0]).numpy()
                                for k, x in X.items()}}
t0 = time.time()
SCORES['hashed bag'] = {k: bag_scores(bag, SPLIT[k].text.tolist())
                        for k in SPLIT}
bag_ms = 1e3 * (time.time() - t0) / len(ANNOT)
SCORES['hashed bag']['stream'] = bag_scores(bag, S.text.tolist())
SCORES['released'] = released
T_STAR = {m: best_threshold(Y['val'] >= THRESH_LABEL, s['val'], m)
          for m, s in SCORES.items()}
say('thresholds t* (best validation F1):',
    ', '.join(f'{m} {t:.3f}' for m, t in T_STAR.items()))

n_live = 16 if SMALL else 2000  # the released classifier, live
live = d2l.released_edu_scores(SPLIT['test'].text[:n_live].tolist())
gap = np.abs(live - released['test'][:n_live])
print(f'released classifier live on {n_live} test rows: largest difference '
      f'to the registered scores {gap.max():.3f}')
assert gap.max() < (0.05 if GPU else 0.1)
R['thresholds'] = T_STAR
```

阈值本身已经说明了问题。回归头的 $t^*$ 约为 1.6，远低于标签的 3。每篇文档只有一个标签，但冻结向量上的线性头无法把每一篇都区分开，在平方损失下它预测的是被它混淆的那批文档的平均分数。既然只有 1.4% 的标签在 3 分及以上，这样一批文档的均值几乎不可能接近 3。头的预测集中在 0 到 2 之间，其阈值必须在这个尺度上读。已发布分类器在 Llama 更宽松的尺度上训练，面对 Qwen 的标签得到约 2.9 的阈值。最后一行在 2,000 行测试行上实时校验已发布分类器：其分数与已注册分数最多差 0.016。

这张表在测试行上比较四个分类器。表的后半部分给出对两个标注者各自二元标签的 F1 与 AUC，以及对 Qwen 标签的 F1 的区间。

```{.python .input #quality-filtering-clf-table}
%%tab pytorch
MAIN = 'regression head'  # "our classifier" from here on
test, rows, correct = SPLIT['test'], [], {}
n_params = {'regression head': EMB['annot'].shape[1] + 1,
            'logistic head': EMB['annot'].shape[1] + 1,
            'hashed bag': sum(p.numel() for p in bag.parameters()),
            'released': 109_483_009}
ms = {'regression head': EMB['ms_per_doc'][0],
      'logistic head': EMB['ms_per_doc'][0], 'hashed bag': bag_ms,
      'released': EMB['ms_per_doc'][1]}
for m, s in SCORES.items():
    pred = s['test'] >= T_STAR[m]
    row = dict(classifier=m, threshold=T_STAR[m],
               retained=pred.mean(), params=n_params[m], ms_per_doc=ms[m])
    for lab in (TRAIN_LABEL, OTHER_LABEL):
        y = test[lab].to_numpy() >= THRESH_LABEL
        row[f'F1 {lab}'] = d2l.binary_f1(y, pred)
        row[f'AUC {lab}'] = d2l.rank_auc(y, s['test'])
    if m in ('regression head', 'released'):
        ref = TRAIN_LABEL if m != 'released' else 'llama_score'
        row['MAE'] = np.mean(np.abs(s['test'] - test[ref].to_numpy()))
    correct[m] = pred == (test[TRAIN_LABEL].to_numpy() >= THRESH_LABEL)
    rows.append(row)
y = test[TRAIN_LABEL].to_numpy() >= THRESH_LABEL
pred = {m: s['test'] >= T_STAR[m] for m, s in SCORES.items()}
rng = np.random.default_rng(0)
boot = {m: [] for m in pred} | {'diff': []}
for _ in range(2000):  # resample rows, every classifier on the same rows
    i = rng.integers(len(y), size=len(y))
    for m, p in pred.items():
        boot[m].append(d2l.binary_f1(y[i], p[i]))
    boot['diff'].append(boot[MAIN][-1] - boot['released'][-1])
for row in rows:  # each test F1 on the training labels with its interval
    row['F1 lo'], row['F1 hi'] = np.quantile(boot[row['classifier']],
                                             [0.025, 0.975])
CLF = pd.DataFrame(rows)
say(f'{len(test):,} test rows (parameters: the trained part; the heads '
    f'also run the frozen {EMBEDDER}; F1 lo/hi: bootstrap interval of '
    f'F1 {TRAIN_LABEL})')
wide = CLF.round(3).rename(columns=lambda c: c.replace('_score', ''))
left = ['classifier', 'threshold', 'retained', 'params', 'ms_per_doc', 'MAE']
print(wide[left].to_string(index=False))
print(wide[[c for c in wide if c not in left[1:]]].to_string(index=False))
d_f1 = d2l.binary_f1(y, pred[MAIN]) - d2l.binary_f1(y, pred['released'])
lo, hi = np.quantile(boot['diff'], [0.025, 0.975])
acc = d2l.paired_bootstrap(correct[MAIN], correct['released'])
say(f'{MAIN} minus released, on {TRAIN_LABEL}: F1 {d_f1:+.3f} '
    f'[{lo:+.3f}, {hi:+.3f}] (paired bootstrap over rows); accuracy '
    f'{acc.mean:+.3f} [{acc.ci[0]:+.3f}, {acc.ci[1]:+.3f}]')
R['classifiers'] = CLF.drop(columns='ms_per_doc').to_dict('records')
R['f1_diff'] = [d_f1, lo, hi]
```

2,000 行测试行中只有 36 个正例，所以每个 F1 都带一个约 ±0.12 的区间，读表时必须带着它看。对 Qwen 的标签，回归头达到 F1 0.44，逻辑头 0.56；两者区间重叠，我们不为之排序。词袋明显更差，为 0.26。ROC 曲线下面积（AUC），它只问正例是否排在负例之上，更好读：三个嵌入分类器都达到约 0.98，词袋为 0.90。我们两个头的可训练部分只是在冻结的 0.6B 参数嵌入模型之上加了 1,025 个数；词袋的 6,700 万参数几乎全在它的哈希表里；已发布分类器的 1.09 亿参数是一个冻结编码器加一个小头。嵌入模型是慢的部分，在 GPU 上每篇文档几毫秒，且数倍于已发布分类器那个更小的编码器。

真正要紧的比较是我们这个头与已发布分类器。在测试行上的配对自助法给出 F1 差为 $-0.02$，区间从 $-0.14$ 到 $+0.09$，准确率上也无差异。在 Qwen 的标签上，用 Llama 标签训练的分类器与用 Qwen 标签训练的做得一样好——这正是共享排序所预测的：每个阈值吸收其标注者的尺度。在 Llama 的标签上，已发布分类器领先（F1 0.54 对 0.42），正如它在自己学过的标签上应有的表现。

### 标签噪声与 F1 上限
:label:`subsec_lm_quality_ceiling`

在这些标签上，分类器最高能得多少分？标签带噪声，一个知道真相的分类器在标注者出错之处仍会被判错。两段简短的推导把这说清楚。

记 $\pi$ 为正标签的比例，$\textrm{TPR}$ 为分类器保留的正例比例（即召回率），$\rho$ 为它保留的文档占全部文档的比例，即*保留比例*（retained fraction）。被保留的正例占全部文档的 $\pi\,\textrm{TPR}$，所以精确率为 $\pi\,\textrm{TPR}/\rho$，于是精确率 $P$ 与召回率 $R$ 的调和均值化简为

$$
\textrm{F1} = \frac{2PR}{P + R}
= \frac{2\,(\pi\,\textrm{TPR}/\rho)\,\textrm{TPR}}{\textrm{TPR}\,(\pi + \rho)/\rho}
= \frac{2\pi\,\textrm{TPR}}{\pi + \rho}.
$$
:eqlabel:`eq_lm_quality_f1_retention`

F1 只通过召回率和保留比例依赖阈值。在固定召回率下，保留越多 F1 越低，而过滤器能做的最好情形就是恰好保留全部正例，即 $\rho = \pi$ 且 $\textrm{TPR} = 1$。

现在让每篇文档有一个真标签 $y^*$，以概率 $\pi^*$ 为正；标注者以概率 $\eta$ 把它翻转，方向任一，且与文档无关。一个完美预测 $y^*$ 的分类器保留全部真正例，其中 $1 - \eta$ 的份额带着正标签，所以它对标签而言的精确率是 $1 - \eta$。它的召回率是正标签中属于真正例的比例：

$$
R_{\max} = \frac{\pi^*(1-\eta)}{\pi^*(1-\eta) + (1-\pi^*)\,\eta},
\qquad
\textrm{F1}_{\max} = \frac{2\,(1-\eta)\,R_{\max}}{(1-\eta) + R_{\max}}.
$$
:eqlabel:`eq_lm_quality_f1_ceiling`

在这些标签面前没有分类器能做得更好：翻转与文档无关，所以文档中的任何东西都无法预测翻转。召回率是稀有类别受害的地方。它的分母把翻成正例的负例 $(1-\pi^*)\eta$ 加到真正例 $\pi^*(1-\eta)$ 上；当正例只占文档的 1% 时，0.5% 的翻转率就已经让三分之一的正标签是任何分类器都找不到的翻转负例。

要用这个上限还需要 $\eta$。同一批文档的两次独立、对称、同翻转率的标注，其分歧概率为 $d = 2\eta(1-\eta)$，于是 $\eta = (1 - \sqrt{1 - 2d})/2$，再用观察到的正例比例 $\pi^*(1 - 2\eta) + \eta$ 便得到 $\pi^*$。同一模型做出的预测还有一个在任何估计之前就能检查的推论：两次标注的正例比例应当相同。第二次标注我们有两个候选，这个检查对两者都适用。Llama 的标签以巨大差距未通过检查：正例 9.1% 对 Qwen 的 1.4%，这是尺度之差，而非噪声之差。Qwen 自己在测试行上的先理由后打分的回答同样未通过，只是不那么明显：正例 1.05% 对数字流程下的 1.80%。因此这个单元格从它们算出的上限，是我们的数据并不支持的对称模型下的取值，我们要把它与一个不需要噪声模型的数字并排读：一种流程对另一种流程打分的 F1。对称估计本身还偏乐观：一个模型的两种流程共享的错误对它不可见，所以真实的上限更低。因此，高于上限的分类器是一个警报：它意味着翻转确实依赖于文档，且分类器学到了其标注者的系统性错误。

单元格在 50 个阈值处检查该恒等式，并用一百万篇文档的模拟检查上限，然后估计 $\eta$ 和上限。

```{.python .input #quality-filtering-ceiling}
%%tab pytorch
def f1_ceiling(pi, eta):
    """F1 against noisy labels of a perfect classifier of the true label:
    precision 1 - eta, recall pi(1 - eta) / (pi(1 - eta) + (1 - pi) eta)."""
    p = 1 - eta
    r = pi * (1 - eta) / (pi * (1 - eta) + (1 - pi) * eta)
    return 2 * p * r / (p + r)

s, y = SCORES[MAIN]['test'], test[TRAIN_LABEL].to_numpy() >= THRESH_LABEL
gap = 0.0
for t in np.quantile(s, np.linspace(0.02, 0.98, 50)):  # D1, the identity
    pred = s >= t
    pi, rho, tpr = y.mean(), pred.mean(), pred[y].mean()
    gap = max(gap, abs(d2l.binary_f1(y, pred) - 2 * pi * tpr / (pi + rho)))
print(f'F1 = 2 pi TPR / (pi + rho) at 50 thresholds: largest gap {gap:.1e}')
assert gap < 1e-12

rng, n, rows = np.random.default_rng(0), 10**6, []
for eta in (0.02, 0.05, 0.10):  # D2: closed form against simulation
    pi_true = 0.0926  # the released classifier card's share of scores >= 3
    truth = rng.random(n) < pi_true
    noisy = truth ^ (rng.random(n) < eta)
    prec, rec = noisy[truth].mean(), truth[noisy].mean()
    r_cf = pi_true * (1 - eta) / (pi_true * (1 - eta) + (1 - pi_true) * eta)
    se_p, se_r = (math.sqrt(v * (1 - v) / k) for v, k in (
        (1 - eta, truth.sum()), (r_cf, noisy.sum())))
    ok = abs(prec - (1 - eta)) < 3 * se_p and abs(rec - r_cf) < 3 * se_r
    rows.append(dict(eta=eta, closed_form=f1_ceiling(pi_true, eta),
                     simulated=2 * prec * rec / (prec + rec), within_3se=ok))
print(pd.DataFrame(rows).round(4).to_string(index=False))
assert all(r['within_3se'] for r in rows)

# the second annotation: the same labeller's justification-first scores
q1, q2 = dq >= THRESH_LABEL, jq >= THRESH_LABEL  # on the test rows
def implied(i):
    """eta from the disagreement d = 2 eta (1 - eta), the true prior from
    the observed one, and the ceiling they give."""
    d = np.mean(q1[i] != q2[i])
    eta = (1 - math.sqrt(max(1 - 2 * d, 0))) / 2
    pi_obs = np.mean(np.r_[q1[i], q2[i]])
    pi_true = (pi_obs - eta) / (1 - 2 * eta)
    return eta, f1_ceiling(pi_true, eta)
eta, ceil = implied(np.arange(len(q1)))
rng = np.random.default_rng(0)
boot = np.array([implied(rng.integers(len(q1), size=len(q1)))
                 for _ in range(1000)])
(eta_lo, ceil_lo), (eta_hi, ceil_hi) = np.quantile(boot, [0.025, 0.975], 0)
say(f'the two protocols disagree on {np.mean(q1 != q2):.4f} of '
    f'{len(q1):,} test rows: eta {eta:.4f} [{eta_lo:.4f}, {eta_hi:.4f}], '
    f'ceiling F1 {ceil:.3f} [{ceil_lo:.3f}, {ceil_hi:.3f}]')
p_q, p_l = (np.mean(ANNOT[c].to_numpy() >= THRESH_LABEL)
            for c in ('qwen_score', 'llama_score'))
say('equal symmetric noise implies equal shares of positives; '
    f'Qwen3.8-27B {p_q:.3f} against Llama-3-70B {p_l:.3f}; on the test '
    f'rows, digit protocol {q1.mean():.4f} against justification first '
    f'{q2.mean():.4f}')
up, down = int((q1 & ~q2).sum()), int((~q1 & q2).sum())
n_dis = up + down  # two-sided binomial test of an even split
p_split = min(1.0, 2 * sum(math.comb(n_dis, k) for k in range(
    min(up, down) + 1)) / 2**n_dis)
say(f'of the {n_dis} disagreements, {up} have digits >= 3 and justification '
    f'first < 3, {down} the reverse: an even split gives one this uneven '
    f'with probability {p_split:.4f}')
pp_f1 = lambda i: 2 * np.sum(q1[i] & q2[i]) / (q1[i].sum() + q2[i].sum())
rng2 = np.random.default_rng(1)
pp_lo, pp_hi = np.quantile([pp_f1(rng2.integers(len(q1), size=len(q1)))
                            for _ in range(1000)], [0.025, 0.975])
PP_F1 = pp_f1(np.arange(len(q1)))
say(f'one protocol scored against the other (no noise model): F1 2 x '
    f'{int(np.sum(q1 & q2))} / ({int(q1.sum())} + {int(q2.sum())}) = '
    f'{PP_F1:.3f} [{pp_lo:.3f}, {pp_hi:.3f}]')
f1s = CLF.set_index('classifier')[f'F1 {TRAIN_LABEL}']
say('measured test F1:', ', '.join(f'{m} {v:.3f}' for m, v in f1s.items()),
    '| all below the symmetric-model ceiling:', bool((f1s < ceil).all()),
    '| all below the protocol F1:', bool((f1s < PP_F1).all()))
R['ceiling'] = dict(identity_gap=gap, simulation=rows,
                    eta=[eta, eta_lo, eta_hi], f1=[ceil, ceil_lo, ceil_hi],
                    second='justification first', below=bool((f1s < ceil)
                                                             .all()))
```

恒等式在舍入误差内成立，闭式解与三种噪声水平下的模拟一致。两种流程在 2,000 行测试行上分歧 19 行，在对称模型下这给出 $\eta \approx 0.005$ 和约 0.80 的上限 F1，区间从 0.68 到 0.89。分歧本身否定了那个模型：19 个里有 17 个是数字流程给 3 分及以上而先理由流程给得更低；若两个方向同样可能，出现至少这么不均匀的划分的概率不足千分之一。不需要噪声模型的那个数字来自前面打印的两流程交叉表：数字流程下 36 个正例，先理由流程下 21 个，两者共有 19 个。于是一种流程对另一种打分的 F1 达到 $2 \cdot 19 / (36 + 21) \approx 0.67$，它说明 Qwen3.8-27B 换一种问法时能在多大程度上复现自己的标签。四个分类器都低于 0.80，它们的 F1 值 0.26 到 0.56 也低于 0.67，尽管逻辑头的区间（到达 0.68）并不排除它。标签噪声由此解释了分类器的一部分错误，而 36 个正例之下任何估计都不精确。一道练习要求推导非对称噪声下的上限。

## 选择阈值
:label:`subsec_lm_quality_threshold`

阈值把分数变成决策，而正确的阈值取决于语料的用途。在验证行上，$t^*$ 最大化 F1，而 F1 同等看待精确率与召回率。通过 :eqref:`eq_lm_quality_f1_retention` 来读，每个阈值也对应一个保留比例，而保留比例正是预训练运行关心的：乘以爬取的规模，就是可供训练的 token 数。受数据限制的运行——否则就得重复自己的 token（:numref:`sec_lm_budgets`）——应当多保留一些、接受更低的精确率。受算力限制的运行反正永远不会读完自己的数据，可以承受高阈值，把步数花在最好的文档上。这个单元格在测试行上画出精确率、召回率与 F1 对保留比例的曲线，把每个分类器的 $t^*$ 换算成它保留的流文档与 token 的比例，并扫描回归头的切点。

```{.python .input #quality-filtering-threshold}
%%tab pytorch
fig, axes = d2l.plt.subplots(1, 3, figsize=(10, 3), sharey=True)
y = test[TRAIN_LABEL].to_numpy() >= THRESH_LABEL
rho_max = max(np.mean(SCORES[m]['test'] >= T_STAR[m]) for m in SCORES)
xmax = min(1.0, max(0.4, rho_max + 0.1))  # every t* marker in view
curves = {}
for m in ('regression head', 'hashed bag', 'released'):
    s = SCORES[m]['test']
    ts = np.quantile(s, np.linspace(0.01, 0.995, 120))
    pred = s[None] >= ts[:, None]
    tp = (pred & y).sum(1)
    curves[m] = dict(rho=pred.mean(1), precision=tp / np.maximum(
        pred.sum(1), 1), recall=tp / y.sum(),
        f1=2 * tp / (y.sum() + pred.sum(1)))
for ax, metric in zip(axes, ('precision', 'recall', 'f1')):
    d2l.plot([c['rho'] for c in curves.values()],
             [c[metric] for c in curves.values()], 'retained fraction',
             metric if metric != 'f1' else 'F1', legend=list(curves)
             if metric == 'recall' else None, xlim=[0, xmax], axes=ax,
             fmts=('-', '--', ':'), legend_loc='lower right')
    for i, m in enumerate(curves):  # each classifier's t*, chosen on val
        s = SCORES[m]['test'] >= T_STAR[m]
        v = dict(precision=y[s].mean(), recall=s[y].mean(),
                 f1=d2l.binary_f1(y, s))[metric]
        ax.plot(s.mean(), v, 'o', color=f'C{i}')
d2l.plt.show()

tokens = S.token_count.to_numpy()  # GPT-2 tokens, as released
print(f'on the {len(S):,}-document stream (FineWeb-Edu kept 7.26% of this '
      'dump):')
rows = []
for m in ('regression head', 'logistic head', 'hashed bag', 'released'):
    keep = SCORES[m]['stream'] >= T_STAR[m]
    rows.append(dict(classifier=m, documents=keep.mean(),
                     tokens=tokens[keep].sum() / tokens.sum()))
keep = np.round(np.clip(SCORES['released']['stream'], 0, 5)) >= 3
rows.append(dict(classifier='released, int_score >= 3 (FineWeb-Edu)',
                 documents=keep.mean(), tokens=tokens[keep].sum()
                 / tokens.sum()))
RETAIN = pd.DataFrame(rows)
print(RETAIN.round(4).to_string(index=False))
yt = test[TRAIN_LABEL].to_numpy() >= THRESH_LABEL
rows = []  # the cut on our head's predicted score: what it keeps and finds
for t in sorted({1.0, 1.5, 2.0, 2.5, 3.0, round(T_STAR[MAIN], 3)}):
    keep, pred = SCORES[MAIN]['stream'] >= t, SCORES[MAIN]['test'] >= t
    rows.append(dict(cut=t, documents=keep.mean(),
                     tokens=tokens[keep].sum() / tokens.sum(),
                     precision=yt[pred].mean() if pred.any() else np.nan,
                     recall=pred[yt].mean(), F1=d2l.binary_f1(yt, pred)))
SWEEP = pd.DataFrame(rows)
say(f'{MAIN}, keep a document whose predicted score is at least the cut '
    f'(t* = {T_STAR[MAIN]:.3f}); stream shares, test precision and recall '
    f'against {TRAIN_LABEL} >= {THRESH_LABEL}:')
print(SWEEP.round(4).to_string(index=False))
print(f'of 1e12 tokens of such a dump, {MAIN} keeps about '
      f'{1e12 * RETAIN.tokens[0]:.2g}')
R['retention'] = RETAIN.to_dict('records')
R['sweep'] = SWEEP.to_dict('records')
```

先看保留比例。FineWeb-Edu 自己的规则——已发布分类器四舍五入后至少 3 分——保留了我们的流文档的 7.1%，token 的约 10%，接近 FineWeb-Edu 对整个转储保留的 7.26%。我们的头在 $t^*$ 处保留约 3% 的文档和约 5% 的 token，大约是 FineWeb-Edu token 的一半。这就是严格尺度在起作用：在 Qwen 的尺度上 3 分比在 Llama 的尺度上罕见好几倍，寻找它的过滤器便保留得更少。token 比例高于文档比例，因为被保留的文档比平均更长。

扫描显示了这笔交易。切在 1.5 处保留 5% 的文档，并找到 92% 的教育性测试行，精确率 0.27；$t^*$ 保留 3%，召回率 0.67；切在 2.0 处保留 0.3%，精确率 0.64，却只找到五分之一的正例。在 2.5 及以上，头什么也不保留，原因就是 $t^*$ 处遇到过的：它的预测永远到不了标签自己的阈值。一个万亿 token 的这种转储，$t^*$ 保留约 500 亿。需要更多 token 的运行会把切点下移，并接受它新加进来的大部分按评分标准并非教育性的内容。

因此清单存储的是分数而非决策。`lm-c1-docs-v1` 把每篇爬取文档的预测分数记到三位小数，阈值则是该阶段的参数，于是 :numref:`sec_lm_data_mixtures` 可以把分数的各段当作独立来源加权，而不必重新标注任何东西。

## 审计剔除
:label:`subsec_lm_quality_audit`

一个剔除 97% 文档的过滤器，对不同类型的页面剔除得多少会不一样，审计要问的就是哪些类型。它有两部分：一张带区间的分组剔除率表，以及对被剔除文档的阅读。我们构造三种分组。国家码域（.uk、.au、.in 等，与 .com 相对）是英语多样性的一个代理，而且是个弱代理：大量英式写作也住在 .com 上，.in 域说明的是网站在哪里注册，而不是谁写的。主机类别（host class）按名称上的规则把主机分成 edu_gov、wiki、forum、news、blog、shop 和 other。六种 FineWeb-2 语言只进入规则部分，因为分类器是在英文上训练的，对泰文无话可说。这一切都在 FineWeb 的输出上度量，所以审计看不到 FineWeb 自己的过滤和去重在抽取流之前已经删掉了什么。

区间需要小心。同一站点的文档彼此相似：它们共享模板、作者和主题，过滤器也倾向于对它们做出相似的决定。一篇对文档重采样的自助法会把同一站点的 3,000 页当作 3,000 个独立样本，报告出一个远过窄的区间。`audit_removals` 在每个组内对整个注册域重采样——即*聚类自助法*（cluster bootstrap），并把少于 100 篇文档或少于 10 个域的组标记为样本太少而不报告。

```{.python .input #quality-filtering-audit-def}
%%tab pytorch
#@save
def audit_removals(df, keep, by, ref=None, n_boot=2000, cluster=None,
                   seed=0):
    """Removal rate per group of df[by] with a 95% percentile bootstrap
    interval, resampling whole clusters (df[cluster], e.g. the registered
    domain; each row its own cluster if None) within each group; with ref,
    the difference of each group's rate to ref's and its interval. keep is
    a boolean array or a column name. Groups with fewer than 100 rows or
    10 clusters are marked too_few."""
    removed = ~np.asarray(df[keep] if isinstance(keep, str) else keep,
                          dtype=bool)
    groups = df[by].to_numpy()
    clusters = (df[cluster].to_numpy() if cluster is not None
                else np.arange(len(df)))
    rng, reps, rows = np.random.default_rng(seed), {}, []
    for g in sorted(set(groups)):
        m = groups == g
        cl = pd.factorize(clusters[m])[0]
        G = cl.max() + 1
        r = np.bincount(cl, removed[m], G)
        n = np.bincount(cl, minlength=G)
        draws = rng.integers(G, size=(n_boot, G))
        reps[g] = r[draws].sum(1) / n[draws].sum(1)
        lo, hi = np.quantile(reps[g], [0.025, 0.975])
        rows.append(dict(group=g, n=int(m.sum()), n_clusters=int(G),
                         removal=r.sum() / n.sum(), lo=lo, hi=hi))
    out = pd.DataFrame(rows)
    if ref is not None:
        base = out.set_index('group').removal[ref]
        out['diff'] = out.removal - base
        d = np.array([np.quantile(reps[g] - reps[ref], [0.025, 0.975])
                      for g in out.group])
        out['diff_lo'], out['diff_hi'] = d[:, 0], d[:, 1]
    out['too_few'] = (out.n < 100) | (out.n_clusters < 10)
    return out
```

单元格把三种决策应用到流上：仅规则、仅我们的分类器（在 $t^*$ 处），以及两者。对每个组，它报告剔除率及其相对参照组的差——国家码的参照是 .com，主机类别的参照是 "other"——都配聚类自助区间。它还在流的两半上重复审计，按注册域切分使得任何站点都不会同时出现在两半中，只有当某个发现的符号在两半中一致时才保留它。受检验的论断正是审计为之而存在的那个：组合过滤器对某组的剔除率与参照相差超过区间，并且分类器在规则之外对该差异有所贡献。后一半从"仅分类器"一臂读出。在 FineWeb 的输出上，规则剔除得如此之少，以至于仅分类器臂与组合臂几乎重合。

为什么要在意哪些组丢得更多？以分类器分数为关键的过滤器从构造上就是一次协变量偏移：它改变了模型训练输入的分布，方向朝着分类器被训练去偏好的东西（:numref:`sec_environment-and-distribution-shift`）。Gururangan et al. (2022) 发现 GPT-3 所用的过滤器——一个学会区分精选文本与随机网页的分类器——偏爱来自更大、更富裕、更城市化地区的美国高中报纸的文章。Dodge et al. (2021) 发现 C4 的禁词表剔除了不成比例多的非裔与拉丁裔英文文本，以及提及同性恋人群的文本。两个过滤器都不是被设计成这样做的。它们这样做，是因为各自的质量观念是从没有均匀取自全体写作人群的文本中学来的。

```{.python .input #quality-filtering-audit}
%%tab pytorch
CCTLDS = ('.com', '.uk', '.au', '.ca', '.in', '.ng', '.za', '.ph', '.ie',
          '.nz')
S['domain'] = S.url.map(d2l.registered_domain)
S['cctld'] = S.url.map(d2l._cctld)
S['host_class'] = S.url.map(d2l.host_class)
assert S.groupby('domain').half.nunique().max() == 1  # halves share no domain
S['keep_heur'] = ~S.codes.map(bool)
S['keep_clf'] = SCORES[MAIN]['stream'] >= T_STAR[MAIN]
S['keep_both'] = S.keep_heur & S.keep_clf
ARMS = {'heuristics': 'keep_heur', 'classifier': 'keep_clf',
        'both': 'keep_both'}
say('stream halves:', S.half.value_counts().sort_index().to_dict(),
    '| removal rates:', {a: round(float(1 - S[k].mean()), 3)
                         for a, k in ARMS.items()})

def audit(df):
    """The two groupings and three arms on df, one long table."""
    out = []
    for by, ref, sub in (('cctld', '.com', df[df.cctld.isin(CCTLDS)]),
                         ('host_class', 'other', df)):
        for arm, keep in ARMS.items():
            t = d2l.audit_removals(sub, keep, by, ref=ref, cluster='domain')
            out.append(t.assign(grouping=by, arm=arm,
                                ref=t.group == ref))
    return pd.concat(out, ignore_index=True)

AUDIT = {'all': audit(S)} | {h: audit(S[S.half == h]) for h in 'AB'}
full = AUDIT['all']
show = full[~full.ref & ~full.too_few]
for h in 'AB':
    other = AUDIT[h].set_index(['grouping', 'group', 'arm'])
    key = list(zip(show.grouping, show.group, show.arm))
    show = show.assign(**{f'diff_{h}': other['diff'].reindex(key).to_numpy(),
                          f'too_few_{h}': other.too_few.reindex(
                              key).to_numpy()})
show = show.assign(same_sign=np.sign(show.diff_A) == np.sign(show.diff_B))
cols = ['grouping', 'group', 'arm', 'n', 'n_clusters', 'removal', 'diff',
        'diff_lo', 'diff_hi', 'diff_A', 'diff_B', 'same_sign']
print(show[cols].round(3).rename(columns={'n_clusters': 'domains',
                                          'same_sign': 'same'})
      .to_string(index=False))
few = full[full.too_few & (full.arm == 'both')].group.tolist()
print('too few (under 100 documents or 10 domains):', ', '.join(few) or '-')

beyond = show[(show.arm == 'both') & ((show.diff_lo > 0) |
                                      (show.diff_hi < 0))]
clf = show[show.arm == 'classifier'].set_index(['grouping', 'group'])
c4 = [(g, b) for g, b in zip(beyond.grouping, beyond.group)
      if (clf.diff_lo[(g, b)] > 0 or clf.diff_hi[(g, b)] < 0) and
      clf.same_sign[(g, b)] and beyond.set_index(['grouping', 'group'])
      .same_sign[(g, b)]]
say('groups whose combined removal rate differs from the reference '
    'beyond its interval, with the classifier-only interval excluding 0 '
    'and the same sign in both halves:',
    ', '.join(f'{g}={b}' for g, b in c4) or 'none')

fig, (ax1, ax2) = d2l.plt.subplots(1, 2, figsize=(10, 3.5),
                                   gridspec_kw=dict(width_ratios=(2.2, 1)))
groups = show[show.arm == 'both'].group.tolist()
series = {}
for arm in ARMS:
    t = show[show.arm == arm].set_index('group').reindex(groups)
    series[arm] = (100 * t['diff'], 100 * t.diff_lo, 100 * t.diff_hi)
d2l.plot_intervals(groups, series, 'group (country-code domain or host '
                   'class)', 'removal rate minus reference (pp)',
                   reference=0, axes=ax1)
d2l.plot_intervals(list(LANG_TABLE.language), {'heuristics': (
    100 * LANG_TABLE.rate, 100 * LANG_TABLE.lo, 100 * LANG_TABLE.hi)},
    'FineWeb-2 language', 'removal rate (%)', axes=ax2)
d2l.plt.show()
R['audit'] = dict(table=show[cols].to_dict('records'), too_few=few,
                  c4_groups=[f'{g}={b}' for g, b in c4],
                  halves=S.half.value_counts().sort_index().to_dict())
```

总体比率是理解其余一切的前提：规则剔除流的 1.6%，分类器剔除 97.2%。两组通过了全部检验。分类器剔除 .au 页面的比率比 .com 页面高 1.9 个百分点，区间从 0.9 到 2.7 个百分点且两半符号一致；shop 主机比 other 主机高 2.6 个百分点。两三个点的差异比看上去更重要，因为进入语料的是过滤器留下的东西：.com 页面约留下 3%，.au 页面约留下 1%，即 544 中的 6，于是澳大利亚站点以大约 .com 站点三分之一的比率进入语料。6 页太少，所以"三分之一"只是个粗数；区间才是有测量意义的表述。shop 的结果是评分标准按字面生效，因为商品页面教不了什么。规则有一个自己的发现：它们剔除新闻页面的比率比其他页面低 1.4 个百分点，且两半一致。其余国家码的差异区间都包含零，.ie、.ng、.ph 和 wiki 主机因样本太少而不报告。这些数据说不出 .au 为何不同。国家码是个弱代理，这个发现是去读 .au 剔除内容的理由，而不是关于澳式英语的结论。

比率只说明每个组丢了多少，不说明丢失是否是错误。要回答后者，得有人去读被剔除的页面。我们抽出 100 篇被我们的分类器剔除而规则保留的文档——全部都落在 $t^*$ 的 0.3 之内，即错误最可能发生的地方——再抽 100 篇被规则剔除的文档，无论分类器如何决定。标签不来自人。它们又来自 Qwen3.8-27B，这次是作为开启推理的裁判，用一份两行评分标准问一个与训练评分标准不同的问题：一个普通读者会想要这页出现在通用训练语料中吗？推理不设预算。一千 token 之类的预算可能在模型思考到一半时把它截断，逼出一个它尚未得出的结论，所以每个回答最多可用 16,384 token 上下文中的 12,000 个；实际上回答都很短，没有一个被截断。与标注者不同，裁判每台服务器一次接十个请求，这让审查更快，但不再能复现到比特：批处理会改变算术——如我们在上面看到的——所以重新生成的审查可能改变接近平票的页面的结论。这次审查并不独立于它所检查的过滤器，因为训练标签也是同一个模型写的；让人类来读同样这 200 页会是更有力的检验。单元格报告每一臂被标为"剔除"（drop）的比例——即*剔除精确率*（removal precision），配 Wilson 区间——并打印其中五页。

```{.python .input #quality-filtering-review}
%%tab pytorch
REMOVAL_RUBRIC = (  # what the review labels mean (two lines)
    'keep: a reader would want this page in a general-purpose training '
    'corpus (informative, coherent prose, code or data, in any register).\n'
    'drop: spam, boilerplate, link or product lists, machine-generated or '
    'broken text, or nothing a reader could learn from.')
rng = np.random.default_rng(0)
near = np.abs(SCORES[MAIN]['stream'] - T_STAR[MAIN]) <= 0.3
arms = {  # the stream passed FineWeb's rules, so few documents fail ours,
    # and of those the classifier keeps few: the second arm takes them all
    'classifier only': np.flatnonzero(S.keep_heur & ~S.keep_clf & near),
    'heuristics': np.flatnonzero(~S.keep_heur)}
picked = {a: np.sort(rng.choice(i, min(100, len(i)), replace=False))
          for a, i in arms.items()}
say('removed-document pools:', {a: len(i) for a, i in arms.items()},
    '| reviewed:', {a: len(i) for a, i in picked.items()})
REVIEW = pd.concat([S.iloc[i].assign(arm=a) for a, i in picked.items()],
                   ignore_index=True)
REVIEW['score'] = np.concatenate([SCORES[MAIN]['stream'][i]
                                  for i in picked.values()])
LABELS_KEY = 'lm-data-removal-labels-v1'
RUBRIC_SHA = hashlib.sha256(REMOVAL_RUBRIC.encode()).hexdigest()
REVIEW_ASK = (  # the judge's instruction; the document follows it
    'A quality filter removed the web page below from a corpus for '
    'pretraining a language model. Decide with this rubric whether the '
    'page should have been kept:\n\n' + REMOVAL_RUBRIC + '\n\nAnswer with '
    'one line of JSON and nothing else: {"label": "keep" or "drop", '
    '"rationale": "<one sentence>"}\n\nThe page (its first 3,000 '
    'characters):\n\n')

def judge_removals(urls, docs, per_server=10):
    """The judge's label and rationale for each of docs: thinking on,
    greedy, at most JUDGE_MAX_TOKENS new tokens, no reasoning budget."""
    import threading
    gates = [threading.Semaphore(per_server) for _ in urls]
    def one(i):
        body = dict(model=LABELLER, temperature=0, seed=0,
                    max_tokens=JUDGE_MAX_TOKENS,
                    messages=[{'role': 'user', 'content': REVIEW_ASK +
                               docs.text.iloc[i][:3000]}],
                    chat_template_kwargs={'enable_thinking': True})
        with gates[i % len(urls)]:
            d = d2l._vllm_post(urls[i % len(urls)], '/chat/completions',
                               body, timeout=3600.0)
        c = d['choices'][0]
        text = (c['message'].get('content') or '').split('</think>')[-1]
        found = re.findall(r'\{[^{}]*\}', text)
        try:
            v = json.loads(found[-1])
            assert v['label'] in ('keep', 'drop')
        except (IndexError, ValueError, KeyError, AssertionError):
            v = dict(label=None, rationale=text[-300:])
        return dict(id=docs.id.iloc[i], label=v['label'],
                    rationale=str(v.get('rationale', '')),
                    finish=c['finish_reason'],
                    tokens=d['usage']['completion_tokens'])
    with concurrent.futures.ThreadPoolExecutor(per_server * len(urls)) as ex:
        return pd.DataFrame(list(ex.map(one, range(len(docs)))))

if 'removal-labels' in RERUN:
    t0 = time.time()
    got = with_servers(lambda urls: judge_removals(urls, REVIEW))
    print(f'judged {len(got)} removals in {time.time() - t0:.0f} s; reply '
          f'tokens median {got.tokens.median():.0f}, largest '
          f'{got.tokens.max()}; cut off {(got.finish == "length").sum()}, '
          f'without a label {got.label.isna().sum()}')
    assert got.label.notna().all(), 'a reply without a verdict'
    got = got.assign(labeller=f'{LABELLER}@{pins[LABELLER]} thinking, '
                     f'max_tokens {JUDGE_MAX_TOKENS}',
                     rubric_sha256=RUBRIC_SHA)
    d2l.lm_save_rerun(ARTIFACTS['removal-labels'][1], lambda f:
                      d2l.write_jsonl(f, json.loads(got.to_json(
                          orient='records'))))
if LABELS_KEY not in d2l.DATA_HUB and 'removal-labels' not in RERUN:
    print(f'{LABELS_KEY} not registered: removal precision pending')
    R['review'] = None
else:
    labels = d2l.read_jsonl(d2l.lm_artifact(
        LABELS_KEY, ARTIFACTS['removal-labels'][1]
        if 'removal-labels' in RERUN else None))
    assert (labels.rubric_sha256 == RUBRIC_SHA).all(), 'another rubric'
    REVIEW = REVIEW.merge(labels[['id', 'label', 'rationale', 'labeller']],
                          on='id', how='left', validate='1:1')
    assert REVIEW.label.notna().all(), (  # t* or the heads have changed
        f'{REVIEW.label.isna().sum()} sampled documents have no label: '
        'label the new sample and register it as the next version')
    rows = []
    for a, t in REVIEW.groupby('arm'):
        k = int((t.label == 'drop').sum())
        lo, hi = d2l.wilson_ci(k, len(t))
        rows.append(dict(arm=a, n=len(t), drop=k, precision=k / len(t),
                         lo=lo, hi=hi))
    PREC = pd.DataFrame(rows)
    say(f'labeller: {REVIEW.labeller.iloc[0]}; removal precision (share '
        'labelled "drop"):')
    print(PREC.round(3).to_string(index=False))
    for _, r in REVIEW.sample(5, random_state=0).iterrows():
        say(f'\n[{r.arm}, score {r.score:.2f}, label {r.label}] '
            f'{r.rationale}')
        print(textwrap.fill(r.text[:300].replace('\n', ' ') + ' …', 100,
                            initial_indent='  ', subsequent_indent='  '))
    print('\n' + ATTRIBUTION)
    say(f'judge replies: median {labels.tokens.median():.0f} tokens, largest '
        f'{labels.tokens.max()}, cut off at max_tokens '
        f'{(labels.finish == "length").sum()} of {len(labels)}')
    R['review'] = PREC.to_dict('records')
    R['review_judge'] = dict(labeller=REVIEW.labeller.iloc[0],
                             tokens_median=float(labels.tokens.median()),
                             tokens_max=int(labels.tokens.max()),
                             cut_off=int((labels.finish == 'length').sum()))
long = S[S.keep_heur & (S.text.str.len() >= 1500)]
R['opening'] = dict(low_score_id=long.id.iloc[int(np.argmin(
    SCORES[MAIN]['stream'][long.index]))])
if R['review'] is not None:
    kept = REVIEW[(REVIEW.label == 'keep') & (REVIEW.arm == 'classifier only')]
    R['opening']['kept_label_id'] = (kept.sort_values('score').id.iloc[0]
                                     if len(kept) else None)
```

两臂的差别很尖锐。在分类器阈值附近的剔除中，裁判本会剔除约十分之一（区间为每 100 中 6 到 19）；在规则的剔除中，约 70%（区间 60% 到 78%）。在阈值附近，分类器剔除的大多是通用语料本会保留的页面，就像开篇那份招聘指南。规则剔除的大多是无人在意的页面，比如一条牛仔裤的商品描述，但也不总是：一条关于希腊神话厄里西克同（Erisichthon）的百科词条和一位按摩治疗师的职业档案被规则剔除，却被裁判判为值得保留。分类器在做它被训练去做的事：它寻找能教小学生的页面，按那份评分标准，它剔除的页面剔得没错；裁判的评分标准更宽。0.11 与 0.70 之间的差距就是两个质量定义之间的差距，在两者之间做选择是关于语料的决定，而不是关于分类器的决定。

最后一个比较把我们的分类器与已发布分类器并排放在整条流上，各自用自己的阈值。

```{.python .input #quality-filtering-agree-stream}
%%tab pytorch
a = SCORES[MAIN]['stream'] >= T_STAR[MAIN]
b = SCORES['released']['stream'] >= T_STAR['released']
k, (k_lo, k_hi) = kappa_ci(a, b)
say(f'on the stream, {MAIN} and the released classifier keep '
    f'{a.mean():.3f} and {b.mean():.3f}; they agree on '
    f'{np.mean(a == b):.3f} of the documents, Cohen\'s kappa {k:.3f} '
    f'[{k_lo:.3f}, {k_hi:.3f}]')
R['stream_kappa'] = [k, k_lo, k_hi]
```

两者分别保留文档的 2.9% 和 3.6%，并在 96.7% 的文档上一致，但大部分一致发生在两者都剔除的文档上。剔除偶然可预期的 agreement 后，Cohen kappa 约为 0.47。测试 F1 相同的两个分类器，选出的语料却明显不同。

## 流水线中的过滤器
:label:`subsec_lm_quality_pipeline`

过滤器作为清单（manifest）的两个阶段进入 :numref:`sec_lm_crawl` 的语料。`heuristics` 阶段剔除文档，并把每一篇记到第一条触发的规则头上。`edu_score` 阶段什么也不剔除。它附上分数，并把阈值、头的 SHA-256 和嵌入模型的修订版记录为参数，于是后面的阶段或读者可以应用任何阈值，并确切知道分数出自哪个模型。标记文件 `lm-c1-docs-v1` 为每篇爬取文档保存其 id、原因码与分数，不含文本。

```{.python .input #quality-filtering-c1}
%%tab pytorch
FLAGS_KEY = 'lm-c1-docs-v1'
HEAD_KEY, HEAD_FILE = 'lm-quality-head-v1', 'lm-quality-head-v1.npz'
head_arrays = {'weight.npy': reg_head.weight.detach().numpy()[0],
               'bias.npy': reg_head.bias.detach().numpy()}
head_bytes = {}
for k, v in head_arrays.items():
    buf = io.BytesIO()
    np.save(buf, v.astype(np.float32), allow_pickle=False)
    head_bytes[k] = buf.getvalue()
head_sha = hashlib.sha256(b''.join(head_bytes[k] for k in sorted(
    head_bytes))).hexdigest()  # of the registered file's exact weights
if C0_EMB is not None:
    with torch.no_grad():
        c0_score = reg_head(torch.tensor(C0_EMB, dtype=torch.float32)
                            )[:, 0].numpy()
else:  # the CPU path: the scores of the registered flags
    assert FLAGS_KEY in d2l.DATA_HUB and 'quality-flags' not in RERUN, (
        'c0 scores need c0 vectors: run once on a GPU')
    with gzip.open(d2l.lm_artifact(FLAGS_KEY), 'rt') as f:
        reg_rows = {r['id']: r for r in map(json.loads, f)}
    c0_score = np.array([reg_rows[d.id]['edu_score'] for d in C0])
    live = d2l.embed_docs([d.text for d in C0[:8]], EMBEDDER, MAX_LEN)
    with torch.no_grad():
        s8 = reg_head(torch.tensor(live, dtype=torch.float32))[:, 0].numpy()
    gap8 = np.abs(s8 - c0_score[:8]).max()
    print('live check on 8 c0 documents (CPU, fp32): largest score '
          f'difference to the registered flags {gap8:.3f}')
    assert gap8 <= 0.05, 'the registered flags come from other vectors'
FLAG_ROWS = [dict(id=d.id, codes=C0_CODES[d.id],
                  edu_score=round(float(v), 3)) for d, v in zip(C0, c0_score)]
kept = [d for d in C0 if not C0_CODES[d.id]]
first = collections.Counter(C0_CODES[d.id][0] for d in C0 if C0_CODES[d.id])
c0m = json.load(open(d2l.lm_artifact('lm-data-crawl-results-v1')))[
    'c0_manifest']
assert d2l.docs_hash(C0) == c0m['stages'][-1]['out_hash']
m = d2l.CorpusManifest('c1', c0m['sources'], c0m['stages'])
m.add_stage('heuristics', dict(cfg=d2l.GOPHER_CFG, charge='first rule'),
            len(C0), len(kept), first, d2l.docs_hash(C0), d2l.docs_hash(kept),
            impl='d2l.heuristic_filters')
m.add_stage('edu_score', dict(threshold=round(T_STAR[MAIN], 4),
                              head=MAIN, head_sha256=head_sha,
                              embedder=f'{EMBEDDER}@{pins[EMBEDDER]}',
                              max_len=MAX_LEN, labels=TRAIN_LABEL),
            len(kept), len(kept), {}, d2l.docs_hash(kept),
            d2l.docs_hash(kept), impl='d2l.embed_docs + linear head')
for s in m.stages[-2:]:
    say(json.dumps({k: s[k] for k in ('name', 'n_in', 'n_out', 'drops')}))
above = sum(C0_CODES[d.id] == [] and v >= T_STAR[MAIN]
            for d, v in zip(C0, c0_score))
say(f'c0 documents kept by the rules with edu_score >= t*: {above:,} of '
    f'{len(kept):,} (the flag keeps the score; the threshold is a '
    'parameter)')
if 'quality-flags' in RERUN:
    d2l.lm_save_rerun(ARTIFACTS['quality-flags'][1],
                      lambda f: d2l.write_docs(f, FLAG_ROWS))
elif C0_EMB is not None:  # GPU: live scores against the registered flags
    with gzip.open(d2l.lm_artifact(FLAGS_KEY), 'rt') as f:
        reg_rows = {r['id']: r for r in map(json.loads, f)}
    codes_same = all(reg_rows[r['id']]['codes'] == r['codes']
                     for r in FLAG_ROWS)
    diff = np.array([abs(reg_rows[r['id']]['edu_score'] - r['edu_score'])
                     for r in FLAG_ROWS])
    flip = sum((reg_rows[r['id']]['edu_score'] >= T_STAR[MAIN]) !=
               (r['edu_score'] >= T_STAR[MAIN]) for r in FLAG_ROWS)
    say(f'against {FLAGS_KEY}: reason codes '
        f'{"identical" if codes_same else "DIFFER"}; edu_score largest '
        f'difference {diff.max():.3f}; {flip} decisions '
        'flip (each within that difference of t*)')
    assert codes_same and diff.max() <= 0.01  # bf16 tolerance (spec)
    assert flip <= np.sum(np.abs(c0_score - T_STAR[MAIN]) <= diff.max())
R['c1_manifest'] = m.to_dict()
```

规则保留了 3,288 篇爬取文档中的 1,032 篇，其中 20 篇得分达到或超过 $t^*$，约 2%，与流一致。最后一个单元格把本次运行算出的每个数字与已注册结果比较，并把清单和头的权重与它们的已注册副本比较。

```{.python .input #quality-filtering-results}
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

RES_KEY, RES_FILE = ARTIFACTS['quality-results']
results = rounded(R)
blob = json.dumps(results, sort_keys=True, indent=1).encode('utf-8')
if 'quality-results' in RERUN:
    d2l.lm_save_rerun(RES_FILE, lambda f: pathlib.Path(f).write_bytes(blob))
    d2l.lm_save_rerun(HEAD_FILE, lambda f: d2l.lm_write_zip(f, head_bytes))
else:
    def comparable(x):
        """x without the perplexity results (GPU only) and the head's hash
        (the weights' last bits depend on the CPU's thread count; they are
        compared to 1e-5 below)."""
        if isinstance(x, dict):
            return {k: comparable(v) for k, v in x.items()
                    if k not in ('ppl', 'head_sha256')}
        return [comparable(v) for v in x] if isinstance(x, list) else x
    reg = json.load(open(d2l.lm_artifact(RES_KEY)))
    live, old = comparable(results), comparable(reg)
    a = d2l.json_agreement(live, old)
    same = old['c1_manifest'] == live['c1_manifest']
    say(f'against {RES_KEY}: {a["equal"]}/{a["values"]} values equal, '
        f'largest numeric difference {a["max_diff"]:.2g}; c1 manifest '
        f'{"identical" if same else "DIFFERS"}')
    ALLOWED = set()  # paths whose non-numeric values may differ: none
    bad = [k for k in a['mismatches'] + a['missing'] if k not in ALLOWED]
    for k in bad[:20]:
        print('  differs or one-sided:', '/'.join(map(str, k)))
    head = dict(np.load(d2l.lm_artifact(HEAD_KEY)))
    w_gap = np.abs(head['weight'] - head_arrays['weight.npy']).max()
    bits = reg['c1_manifest'] == results['c1_manifest']  # with the hash
    print(f'head weights against {HEAD_KEY}: largest difference {w_gap:.1e}'
          f' (bit-identical: {bits})')
    assert same and not bad and a['max_diff'] <= 0.005 and w_gap < 1e-5
```

本节的每个过滤器剔除文档，都因为它们与某个东西不同：与英文功能词不同，与参照模型的训练数据不同，与 Llama 或 Qwen 认为教师会用到的内容不同。留存下来的东西偏向标注者的口味。审计能指出它偏向哪里，却说不清用它训练出的模型是变好还是变坏。那需要除数据外一切保持固定的训练运行，即 :numref:`sec_lm_data_mixtures` 的方法，其网络文本是按发布版保留的 FineWeb-Edu，由 Llama-3-70B 的标签过滤而来。

## 小结

质量过滤器决定模型从网络的哪一部分学习，它遵循的也是某个人写下的质量定义：表层统计量上的规则，或由大模型应用、小分类器学习的评分标准。Gopher、C4 与 FineWeb 规则剔除我们爬取文档的约三分之二，并在约 96% 的文档上与 FineWeb 的代码一致。它们剔除每一篇中文、日文和泰文文档——那些词不以空格分隔——我们的词模式则剔除每一篇印地语文档。困惑度最低的文档是样板文字和机器写的文章。Qwen3.8-27B 按 FineWeb-Edu 的评分标准、从其下一 token 概率给文档打分，尺度比 Llama-3-70B 严格得多（3 分及以上约 1.4% 对 9%），排序却一致。冻结嵌入模型上的线性头学它的标签，与已发布分类器学得一样好。两者都停留在约 0.67 之下——那是 Qwen 换一种问法复现自己标签的 F1。既然 $\textrm{F1} = 2\pi\,\textrm{TPR}/(\pi + \rho)$，选阈值就是选保留比例，这里约为文档的 3%。对整站重采样的审计发现分类器更常剔除澳大利亚域名和商店，且在其阈值附近它剔除的大多是通用语料本会保留的页面。

## 练习

1. **一张卡片上的两个 F1。** 已发布分类器的卡片报告了"使用分数阈值 3 转为二元分类器时"的 F1 为 82%，还有一份分类报告，其中 5 分这一类的 F1 只有 0.02。
    1. 解释为什么两者可以同时为真，各自对在 3 处把分类器用作过滤器说了什么。
    1. 卡片在其 46,867 行留出集上的混淆矩阵有这样的行（真实分数 0 到 5）和列（预测分数 0 到 5）：
       (2791, 2858, 45, 0, 0, 0), (919, 22343, 3180, 69, 1, 0),
       (3, 3225, 6330, 757, 7, 0), (1, 66, 1473, 1694, 173, 0),
       (0, 4, 98, 420, 283, 2), (0, 0, 18, 85, 21, 1)。计算正类"分数至少为 3"的 F1。对两类取哪种平均会得到 82%？
    1. [code] 我们的测试行正取自这个留出集。计算已发布分类器在四舍五入分数 3 处对 Llama 标签的 F1，并与表中 $t^*$ 处的 0.54 比较。两者为何不同？
   :exlabel:`ex_lm_quality-card`

1. **回归上的阈值。**
    1. 在测试行上最大化 F1 的阈值处的 F1，为什么是对部署时 F1 的乐观估计？给出避免这一偏差的两种办法。
    1. 在一个头无法区分的文档组里，比例 $q$ 被标为 3，其余标为 1。证明使这组上期望平方误差最小的预测是 $1 + 2q$，
       并找出它达到 2.5 的 $q$。用这一点解释为什么我们的回归头在 2.5 的切点下一无所留。
    1. 逻辑头的概率在 0.5 的切点下会有同样的问题吗？比较它的 $t^*$ 与 0.5，并解释。
   :exlabel:`ex_lm_quality-regression`

1. **一次错误剔除的代价。** 一个爬取保有 $T$ 个 token 的等长文档，其中比例 $\pi$ 被标为教育性。
    1. 用 :eqref:`eq_lm_quality_f1_retention`，写出保留比例为 $\rho$、分数为 F1 的过滤器剔除的教育性 token 数，用 $T$、$\pi$、$\rho$ 和 F1 表示。
    1. 代入本节的数字（$\pi \approx 0.014$，$\rho \approx
       0.029$，$\textrm{F1} \approx 0.44$），取 $T = 10^{12}$。$t^*$ 剔除了多少教育性 token？
    1. 一个处于 :eqref:`eq_lm_quality_f1_ceiling` 噪声上限的分类器保留同样的 $\rho$。给它剔除的教育性 token 数一个界，并说明何时这个界是空洞的。损失中的哪部分更好的分类器能找回，哪部分在标签里？
   :exlabel:`ex_lm_quality-false-removal`

1. **非对称噪声。** ● 标注者以概率 $\eta_1$ 漏掉一个真正例，并以概率 $\eta_0$ 从真负例凭空造出正例。
    1. 推导一个完美预测真标签的分类器对标签而言的精确率、召回率与 F1。
    1. 取 $\pi^* = 0.0926$、$\eta_1 = 0.02$，求使该上限等于 $\eta = 0.05$ 时对称上限的 $\eta_0$。
    1. 我们的两种流程在 19 行测试行上分歧，其中 17 行朝同一方向。仅凭两次标注能估计每种流程的 $\eta_0$ 和 $\eta_1$ 吗？第三次标注会增添什么？
   :exlabel:`ex_lm_quality-asymmetric`

1. [code] **两个标注者，两个过滤器。** 在 Llama 的分数上再训练一个回归头，在验证行上对 Llama 的标签选它的阈值，并把两个头都应用到流上。报告各自保留的比例、其 Cohen's kappa 及区间，以及两者决定分歧最大的主机类别与国家码。然后预测两者过滤出的语料哪个能训练出更好的模型，并说明 :numref:`sec_lm_data_mixtures` 的代理运行如何检验你的预测。
   :exlabel:`ex_lm_quality-two-labellers`

1. [code] **词袋落后多远？** 在度量之前，先写下你愿意为一个跑在 CPU 上的过滤器接受的词袋与回归头之间最大的 F1 差距。用测试行上的配对自助法度量这个差距。然后尝试不用 GPU 缩小它：更多轮、字符 n-gram，或在分数而非二元标签上训练词袋。哪个改动有帮助，改进是否大于它的区间？
   :exlabel:`ex_lm_quality-bag`

1. [code] **一次人工审查。** 自己去读这 200 篇被审查的文档，按审查单元格的两行评分标准给每篇打标签，不看裁判的标签。计算每一臂的剔除精确率及其 Wilson 区间，以及你的标签与裁判标签之间的 Cohen's kappa。你的标签会改变关于两臂的结论吗？在你和裁判分歧之处，谁遵守了评分标准？
   :exlabel:`ex_lm_quality-human-review`

1. [extended] **质量问题还是文字系统问题？** 从六种 FineWeb-2 语言中选一种你读得懂的。抽出其中被英文规则剔除的 50 篇文档，逐篇标注是否值得保留，并记录哪条规则先触发。这些剔除是质量问题还是文字系统造成的人为假象？改写触发最多的规则，使它们适配该语言（适配文字的词元化器、该语言的停用词），再次报告剔除率和你的标签的精确率。
   :exlabel:`ex_lm_quality-script`

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §20.2]{.kicker}

质量过滤<br>**启发式规则 · 困惑度 · 模型标签上的分类器 · 标签噪声 · 阈值 · 审计**
:::
:::

::: {.slide title="卖死亡咒语的页面通过每一条规则；招聘指南却过不了分类器"}
[问题]{.kicker}

FineWeb-Edu 保留了 FineWeb 单个爬取中 265,662,695 篇文档的 **7.26%**。

| 页面（来自 FineWeb 的输出） | 规则 | 我们的分类器 |
|---|---|---|
| "I NEED REVENGE DEATH SPELL … Call/WhatsApp ‹phone›"，1,500+ 个字符 | 保留 | 在此类页面中得分最低 |
| 一份公司招聘软件工程师的指南（开头是推销） | 保留 | 剔除 |

::: {.d2l-note .warn}
在调阈值之前：这个过滤器所说的质量是什么，它剔除的是谁写的页面？
:::
:::

::: {.slide title="读完本套幻灯片你能做到什么"}
[目标]{.kicker}

- 用原因码实现 Gopher、C4 与 FineWeb 规则，并与 FineWeb 的代码核对；
- 说清困惑度度量什么、不度量什么；
- 用大模型的下一 token 概率标注文档，并在冻结的嵌入模型上训练一个线性头；
- 在标签噪声下界定可达的 F1 上限；
- 把阈值换算为保留的 token，并做站点级区间的剔除审计。

**贯穿例子：** 我们的 3,288 篇爬取文档（c0），以及同一爬取的 FineWeb 输出的 20,000 篇文档（*审计流*）。
:::

::: {.slide title="从爬取记录到磁盘上一个 token 的六步"}
[本节的位置]{.kicker}

::: {.cols .vc}
::: {.col}
| 步骤 | 章节 |
|---|---|
| 取得文本 | 从网络爬取中提取文档 |
| 筛选文本 | **质量过滤** |
| | 去重与污染 |
| 混合文本 | 数据混合 |
| | 合成与改写数据 |
| 切分文本 | 大规模词元化器 |
:::

::: {.col .narrow}
- **本节：** c0 → 规则 → 分数 → 标记（c1）。
- **跳过：** 重复、混合，以及过滤器是否有助于训练。
:::
:::
:::

::: {.slide title="十五条规则，每条带一个原因码"}
[启发式规则]{.kicker}

| 族 | 捕捉 | 码数 |
|---|---|---|
| Gopher 重复 | 重复的行、段落、n-gram | 3 |
| Gopher 质量 | 50 到 100,000 词；平均长度 3 到 10；80% 的词含字母；8 个停用词中 2 个（*the, of, with, …*） | 7 |
| C4 | 少于 5 个句子、"lorem ipsum"、`{` | 1 |
| FineWeb | 没有终止标点的行、短行、重复字符、每词换行数 | 4 |

一篇文档记到**第一条**触发的规则头上。
阈值：datatrove 0.10.1，构建 FineWeb 的代码。
:::

::: {.slide title="规则剔除我们爬取文档的三分之二、FineWeb 输出的 1.6%"}
[规则在起作用]{.kicker}

| 语料 | 输入 | 剔除 |
|---|---|---|
| c0，我们的爬取文档 | 3,288 | 2,256（69%） |
| 审计流，FineWeb 的输出 | 20,000 | 317（1.6%） |

- c0，记费规则：重复文本 571，含字母的词 403，词数 322。
- 行标点规则在 1,150 篇 c0 文档上*触发*，但位置靠后。
- 与 datatrove 在 2,000 篇 c0 文档上的比较：判定一致的比例为 96% 到 99.9%；差距来自词与句的切分。

::: {.d2l-note}
在流上，FineWeb 自己的四条规则一次也不触发。
:::
:::

::: {.slide title="英文规则剔除每一页中文、日文和泰文；我们的词模式剔除每一页印地文"}
[其他语言]{.kicker}

| FineWeb-2，各 500 页 | 剔除 | 先触发的规则 |
|---|---|---|
| 德语 | 96% | 停用词 |
| 斯瓦希里语 | 93% | 停用词 |
| 印地语 | 100% | 平均词长（我们的 `\w`） |
| 中文、泰文 | 100% | 含字母的词 |
| 日文 | 100% | 词数 |

- 中文、日文、泰文：没有空格，两个标点之间的一串字符就是一个"词"。
- 印地语有空格，但我们的 `\w` 跳过天城文元音附标，词被打碎；datatrove 的分词器保留它们。这是我们代码造成的人为假象。

::: {.d2l-note .warn}
每一页都已经通过了 FineWeb-2 为其语言准备的规则。
:::
:::

::: {.slide title="考考你：去掉停用词规则，还剩多少德文？"}
[考考你]{.kicker}

该规则要求 *the, be, to, of, and, that, have, with* 中出现 2 个。
有它，德语丢掉 96%。

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** 去掉它，德语丢 28%，斯瓦希里语丢 16%（而不是 93%）。中文、日文、泰文和印地语仍丢 100%：它们的损失来自词规则（印地语来自我们的词模式），而不是英文词汇。
:::
:::
:::

::: {.slide title="最可预测的页面读起来像机器写的"}
[困惑度]{.kicker}

每 token 平均 NLL，前 512 个 token，Qwen3-0.6B-Base，3,000 篇流页面：中位数 **2.9 nats**。

| NLL 最低 | NLL 最高 |
|---|---|
| "请留意我们的社区准则" | "如各位看一看这些家伙你可以看到关于……" |
| "在当今数字时代，强大的线上形象至关重要……" | 关于老虎机、贷款、Discord 的改写文本 |
| "读者们好！我很兴奋地深入探讨……" | 一条园艺博客评论、一个铁路照片网站 |

::: {.d2l-note}
低困惑度意味着与模型训练文本的相似，而不是质量。
:::
:::

::: {.slide title="大模型给样本打标签；小模型给网络打标签"}
[配方]{.kicker}

1. 一份评分标准："对从小学到中学阶段的教学有用……"。
2. 一个大模型给样本打分，0 到 5 分，每条标准一分。
3. 一个小模型学习这个分数；一个阈值做选择。

| 语料 | 标注者 | 小模型 | 规则 |
|---|---|---|---|
| FineWeb-Edu | Llama-3-70B，45 万页 | 冻结的 1.09 亿参数编码器 + 回归 | 四舍五入分数 ≥ 3 |
| DCLM | 指令数据与解释 vs 网页 | fastText | 前 10% |
| Nemotron-CC | 多个分类器 | 集成 | 质量桶 |
:::

::: {.slide title="从六个下一 token 概率中读出分数"}
[打标签]{.kicker}

回答前缀 `Educational score: `；一次前向传播：

$$p(d) \;+\; p(\textrm{space})\,p(d \mid \textrm{space}), \qquad d = 0, \ldots, 5$$

- 标签：$\arg\max_d$。期望分数：$\sum_d d\,p(d) / \sum_d p(d)$。
- 第二条"空格"路径约占 15% 的概率。
- Qwen3.8-27B，4 位权重，每块 24 GB GPU 一份；四块上约一小时标完 22,000 页。

::: {.d2l-note .warn}
批处理会改变算术，接近平票的会翻转。一次一个请求：任何服务器上比特相同。
:::
:::

::: {.slide title="Qwen 比 Llama 严约一分，但页面排序一致"}
[两个标注者]{.kicker}

| 22,000 页的占比 | 分数 ≥ 1 | ≥ 2 | ≥ 3 | ≥ 4 |
|---|---|---|---|---|
| Llama-3-70B（2024） | 0.88 | 0.31 | **0.091** | 0.018 |
| Qwen3.8-27B | 0.82 | 0.064 | **0.014** | 0.0001 |

- Spearman，Qwen 的期望分数 vs Llama 的分数：**0.76**。
- ≥ 3 处的 kappa：0.24；把 Qwen 切在 Llama 的占比处：0.65。

::: {.d2l-note}
与一个标注者的一致不能说明哪个标签更好；由训练运行来判定。
:::
:::

::: {.slide title="线性头在 Qwen 的标签上匹敌已发布分类器"}
[分类器]{.kicker}

2,000 行测试行，36 个正例（Qwen ≥ 3）；$t^*$ 来自 2,000 行验证行。

| 分类器 | 可训练参数 | F1 [95% 区间] | AUC |
|---|---|---|---|
| 回归头，冻结的 0.6B 嵌入模型 | 1,025 | 0.44 [0.32, 0.55] | 0.98 |
| 逻辑头，同一嵌入模型 | 1,025 | 0.56 [0.41, 0.68] | 0.98 |
| 哈希词袋（fastText），CPU | 6,700 万 | 0.26 [0.17, 0.34] | 0.90 |
| 已发布，在 Llama 上训练 | 仅头 | 0.47 [0.35, 0.57] | 0.98 |

配对比较：回归头 − 已发布 F1 = −0.02 [−0.14, +0.09]。
:::

::: {.slide title="考考你：回归头的最佳阈值是 1.6，为什么不是 3？"}
[考考你]{.kicker}

标签是"分数 ≥ 3"；头用平方误差拟合分数。

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** 冻结向量上的线性头无法把每一页都区分开；在平方误差下它预测被它混淆的那些页的平均分数。只有 1.4% 的标签达到 3，这样一群的均值几乎不会接近 3：预测集中在 0 到 2 之间。切在 2.5 处什么也留不下。
:::
:::
:::

::: {.slide title="F1 只通过召回率与保留依赖阈值"}
[一个恒等式]{.kicker}

$\pi$：正标签的占比；TPR：召回率；$\rho$：保留文档的占比。

$$\textrm{precision} = \frac{\pi\,\textrm{TPR}}{\rho}
\quad\Rightarrow\quad
\textrm{F1} = \frac{2PR}{P+R} = \frac{2\pi\,\textrm{TPR}}{\pi + \rho}$$

- 最好情形：恰好保留正例，$\rho = \pi$，TPR $= 1$。
- 固定召回率下，保留越多 F1 越低。
- 在 50 个阈值处检验：最大差 $6 \times 10^{-17}$。
:::

::: {.slide title="Qwen 以约 0.67 的 F1 复现自己的标签"}
[标签噪声]{.kicker}

若标签以概率 $\eta$ 双向翻转真标签 $y^*$，一个完美预测 $y^*$ 的分类器得分为

$$P = 1 - \eta, \qquad R = \frac{\pi^*(1-\eta)}{\pi^*(1-\eta) + (1-\pi^*)\eta}$$

- 两种 Qwen 流程在 2,000 行中分歧 19 行：$\eta \approx 0.005$，上限 **0.80** [0.68, 0.89]——*前提*是噪声对称。
- 并非如此：正例 1.80% 对 1.05%；19 个里 17 个朝同一方向。
- 不需要噪声模型：一种流程对另一种，36 与 21 个正例，共有 19：F1 $= 2 \cdot 19/(36+21) \approx$ **0.67**。
- 分类器 0.26 到 0.56：两者都低于（逻辑头的区间到达 0.68）。
:::

::: {.slide title="切在标签自己的 3 上一无所留"}
[阈值]{.kicker}

回归头，流上的占比与测试精确率、召回率（Qwen ≥ 3）：

| 切点 | 文档 | token | 精确率 | 召回率 |
|---|---|---|---|---|
| 1.5 | 5.1% | 8.0% | 0.27 | 0.92 |
| $t^* = 1.61$ | 2.9% | 4.8% | 0.33 | 0.67 |
| 2.0 | 0.3% | 0.5% | 0.64 | 0.19 |
| 2.5, 3.0 | 0 | 0 | — | 0 |

- 同一条流上，FineWeb-Edu 的规则保留 7.1% 的文档、9.9% 的 token。
- 受数据限制的运行切得更低；受算力限制的运行切得更高。
:::

::: {.slide title="重采样站点而非页面，并要求两半符号一致"}
[审计]{.kicker}

- 分组：国家码域（英语多样性的弱代理）、按名称规则划分的主机类别、六种语言（仅规则）。
- 区间：在**注册域**上自助；一个站点的 3,000 页不是 3,000 个样本。
- 样本太少：少于 100 篇文档或 10 个域。
- 两半按域切分；发现需在两半中符号一致。

::: {.d2l-note}
以分类器分数为关键的过滤器是一次朝分类器偏好方向的协变量偏移。
:::
:::

::: {.slide title="分类器保留 .au 页面的比率只有 .com 的三分之一"}
[审计结果]{.kicker}

| 组 | 臂 | 剔除 − 参照 | 95% 区间 |
|---|---|---|---|
| .au vs .com | 分类器 | +1.9 个百分点 | [+0.9, +2.7] |
| shop vs other | 分类器 | +2.6 个百分点 | [+1.9, +3.1] |
| news vs other | 规则 | −1.4 个百分点 | [−1.7, −0.9] |
| .uk, .ca, .in, .nz, .za | 分类器 | 区间含 0 | |

分类器剔除流的 97.2%：它保留 .com 页面约 3%、.au 页面约 1%（544 中的 6），所以"三分之一"是粗数。
:::

::: {.slide title="考考你：97.0% 与 98.9% 的剔除率，差异很小吗？"}
[考考你]{.kicker}

一个过滤器剔除 A 组的 97.0%、B 组的 98.9%。

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** 不小。语料收到的是留下的东西：A 的 3.0% 与 B 的 1.1%，于是 B 以约为 A 三分之一的比率进入。过滤器保留得少时，比的是保留率而非剔除率。
:::
:::
:::

::: {.slide title="在阈值附近，分类器剔除的大多是值得保留的页面"}
[阅读剔除]{.kicker}

裁判：Qwen3.8-27B，开启推理且不设上限，评分标准是"一个读者会想要这页出现在通用语料中吗？"

| 各 100 页被剔除的页面 | 判为"剔除" | 95% 区间 |
|---|---|---|
| 仅分类器，分数在 $t^*$ 的 0.3 之内 | 0.11 | [0.06, 0.19] |
| 规则 | 0.70 | [0.60, 0.78] |

- 被规则剔除、却判为保留：一条希腊神话人物的词条。
- 裁判也写了标签：不独立。

::: {.d2l-note}
分类器遵循它自己的评分标准；这个差距是两个质量定义之间的差距。
:::
:::

::: {.slide title="清单存储分数；阈值是参数"}
[在流水线中]{.kicker}

| 阶段 | 输入 | 输出 | 记录 |
|---|---|---|---|
| `heuristics` | 3,288 | 1,032 | 按首个原因码的剔除 |
| `edu_score` | 1,032 | 1,032 | 阈值 1.611、头 SHA-256、嵌入模型修订版 |

- 每个 c0 id 一条标记：原因码与分数，无文本。
- 1,032 中有 20 篇分数达到或超过 $t^*$，约 2%。
- 分数段可以成为混合来源，无需重新标注。
:::

::: {.slide title="回顾"}
[回顾]{.kicker}

- 规则：c0 丢 69%，FineWeb 输出丢 1.6%；与 datatrove 一致 96%；无空格文字丢 100%，印地语则丢在我们的词模式上。
- 困惑度最低：样板文字与机器写的文章。
- Qwen：≥ 3 处 1.4% 对 Llama 的 9%；Spearman 0.76。
- 头 F1 0.44，已发布 0.47：无差异；Qwen 对自己 0.67。
- $t^*$ 保留约 3% 的文档、5% 的 token。
- 审计：.au 与 shop 剔除更多；$t^*$ 附近裁判 100 篇保留 89 篇。

**下一节：** 同一页——或几乎同一页——会出现很多次。
:::
