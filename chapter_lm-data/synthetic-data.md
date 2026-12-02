# Synthetic and Rephrased Data
:label:`sec_lm_synthetic_data`

<!-- For maintainers. Plan: docs/llm/language_models_part_plan.md, "3.5
Synthetic and Rephrased Data"; blueprint docs/llm/blueprints/ch03_data.md,
section 3.5. Rights: the rephrased corpus is FineWeb-Edu text (ODC-By)
rewritten by an Apache-2.0 model and ships as text with its attribution;
Nemotron-CC-v2 (NVIDIA Data Agreement for Model Training) is cited, never
shipped. Every prose sentence that quotes an arm result says "at T1 scale
(8.1M-parameter proxies, 2^24 tokens)" (author ruling: 20.5 runs its proxy
comparison at T1). The judge runs with thinking on and no thinking budget
(author ruling R3, 2026-11-20); open for the author: max_tokens 12,000
leaves 4 of 60 replies without a verdict. -->

前面各节把网页上现成的文本照单全收，并决定保留什么
、如何去除其副本、以及各类文本各读多少。在
:numref:`sec_lm_data_mixtures`
末尾，供给捉襟见肘：一个小来源被反复阅读的价
值，远低于同样大小的许多全新来源。语言模型提供了
一条几年前听来仍显古怪的出路。它能写出更多的文本。

这是该想法的最小版本，我们在本节稍后运行它。一个
二十亿参数的模型读取教育网页上的一段关于缓解
口腔疼痛的漱口水文字，并将其改写成百科全书
风格。改写比原文更干净，保留了每一个事实，
代价不过是模型几秒钟。如果一段文字可以被改写，
一百万段也可以，于是预训练只需把每个来源按原文
读一遍、再按改写读一遍，而不必把原文读两遍。
Maini 及其同事 (2024) 用 C4 网络爬取做了这件事，并报告
其模型以约三倍的速度达到同样的困惑度。此后整批
网络爬取也按同样方式被改写。

生成文本有代价，而这些代价在任何单个样本中都
难以察觉。改写可能改变一个数字、添加一条主张，
读起来却依然毫无破绽。来自同一提示的样本之间的
相似度，远高于不同人撰写的文档。而从一个模型学
文本的模型，会连同内容一起学到生成器的习惯。
本节测量这些代价：先搭建一条改写流水线并检查
产出，再用同等预算的真实文本、改写文本和两者的
混合训练小模型，并在两类文本上分别评估。以两个
问题收束本节：模型一代接一代地从模型生成物中
学习会发生什么；以及谁才有权在生成文本上训练。

```{.python .input #synthetic-data-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #synthetic-data-extras}
%%tab pytorch
import collections
import gzip
import hashlib
import io
import concurrent.futures
import itertools
import json
import os
import pathlib
import re
import shutil
import tarfile
import textwrap
import time
import pandas as pd
from scipy import sparse
```

文中展示的改写约有一百五十条，由 Qwen3.5-2B 在
GPU 上以 bf16 实时生成，耗时几分钟。更大的部分只
计算一次并登记在案：470 万词元来源分块及其改写的语料，评
审模型对其中六十条的裁定，以及对比实验的十五次训练。常规构建
读取这些文件，并把一次训练的开头重复一遍作为核验；将
`D2L_RERUN` 设为`ARTIFACTS` 中的某个名字
，则可重新生成该文件。这些训练使用
:numref:`sec_lm_data_mixtures` 中更宽的代理模型，在该
节更小的规模 T1 下运行，因此对比的每个结果都按 T1
规模表述（8.1M 参数代理模型，$2^{24}$ 词元）。

```{.python .input #synthetic-data-config}
%%tab pytorch
REPHRASER = 'Qwen/Qwen3.5-2B'  # writes the rephrasings (non-thinking)
JUDGE = d2l.EDU_LABELLER_LOCAL['model']  # checks them: Qwen3.8-27B (vLLM)
JUDGE_MAX_TOKENS = 12_000  # the judge reasons first: no thinking budget
JUDGE_PER_SERVER = 1  # requests in flight per judge server: repeatable
PROXY_SMALL = d2l.ProxyCfg(num_hiddens=192, num_heads=3, num_blks=4,
                           warmup_frac=0.1)  # 26 of 256 steps: see below
TOKENS, U, VAL_U = 2**24, 2**21, 2**19  # per run; S1 and S2; validation
SEEDS, EPOCHS = (0, 1, 2), 8  # data-order seeds; arm A's passes over S1
CHUNK_TOKENS = 400            # the bound of chunk_doc
LEN_RATIO = (0.5, 1.5)  # a rewrite outside is dropped (cut short, padded)
FLAGS = dict(copy_rate=0.8, num_fidelity=1.0)  # past these: flagged, kept
SAMPLING = dict(temperature=0.7, top_p=0.9, seed=0)  # every rephrasing
GPU = torch.cuda.is_available()
SMALL = not GPU  # the CPU path: fewer, shorter live generations
DTYPE = torch.bfloat16 if GPU else torch.float32
N_LIVE = 4 if SMALL else 60          # live chunks per style
LIVE_MAX_SRC = 100 if SMALL else CHUNK_TOKENS  # their longest source
N_SAMPLES = 3 if SMALL else 9        # samples of one prompt (opening)
OPEN_MAX_SRC = 200                   # the opening chunk's longest source
NEW_TOKENS = 192 if SMALL else 512   # max_new_tokens of a live rephrase
SEED_TOKENS = 96 if SMALL else 300   # max_new_tokens from a seed
MIN_WORDS = 50                       # the seed comparison's shortest output
LIVE_BATCH, REGEN_BATCH, N_JUDGE = 32, 96, 60  # 96: a part in < 30 min
REGEN_TOKENS = 512                   # max_new_tokens of the corpus
EVAL_AT, LOG_EVERY, LIVE_TOKENS = (0.25, 0.5, 0.75, 1.0), 4, 2**20
ARTIFACTS = {  # name: (registered key, file a regeneration writes)
    'reph-s1': ('lm-rephrase-fwedu-5m-v1', 'reph-s1.jsonl.gz'),
    'reph-s2': ('lm-rephrase-fwedu-5m-v1', 'reph-s2.jsonl.gz'),
    'reph-val': ('lm-rephrase-fwedu-5m-v1', 'reph-val.jsonl.gz'),
    'reph-judge': ('lm-data-synth-results-v1', 'reph-judge.json'),
    'synth-arms': ('lm-data-synth-results-v1', 'synth-arms.json')}
RERUN = d2l.lm_rerun(ARTIFACTS)
assert GPU or not RERUN, 'the regenerations generate text and train on a GPU'
assert GPU or not os.environ.get('CUDA_VISIBLE_DEVICES'), (
    'a GPU slot without CUDA: the small CPU path must not be captured')
RERUN_DIR = os.path.join('..', 'data', 'lm', 'rerun')
with torch.device('meta'):
    N_PARAMS = d2l.num_params(d2l._proxy_model(PROXY_SMALL))
TIER = (f'at T1 scale ({N_PARAMS / 1e6:.1f}M-parameter proxies, '
        f'2^{round(math.log2(TOKENS))} tokens per run)')
TAG = f'[{TIER}]'

def say(*args, sep=' '):
    """print, each line wrapped to the page's 100 columns."""
    print('\n'.join(l if len(l) <= 100 else textwrap.fill(
        l, 100, subsequent_indent='    ', break_long_words=False,
        break_on_hyphens=False) for l in sep.join(map(str, args)).split('\n')))

say(f'proxy comparison {TIER.replace(" scale", "")}; GPU={GPU}, '
    f'SMALL={SMALL}, regenerating: {", ".join(sorted(RERUN)) or "none"}')
PINS = {REPHRASER: d2l.HF_REVISIONS[REPHRASER],
        JUDGE: d2l.EDU_LABELLER_LOCAL['revision']}
for m, rev in PINS.items():
    say(f'  {m}@{rev[:8]}')
```

登记了两个文件。语料是 FineWeb-Edu 文本（ODC-By）经一个
Apache-2.0 模型改写而成，因此以文本形式随附 ODC-By
所要求的署名，每个打印出的示例都带有该署名。results
文件保存评审的裁定、十五次训练的日志和三条
Cosmopedia 记录。

```{.python .input #synthetic-data-data-hub}
%%tab pytorch
#@save
d2l.DATA_HUB['lm-rephrase-fwedu-5m-v1'] = (  # FineWeb-Edu chunks and their
    # wiki-style rewrites by Qwen3.5-2B, 4.7M tokens (20.5); ODC-By
    d2l.LM_DATA_URL + 'lm-rephrase-fwedu-5m-v1.tar',
    '1b8598668e0959eeef5f4b0045cc7ed6574880e1')
d2l.DATA_HUB['lm-data-synth-results-v1'] = (  # the judge's verdicts, the 15
    # proxy runs of the five arms and three Cosmopedia rows (20.5)
    d2l.LM_DATA_URL + 'lm-data-synth-results-v1.json',
    'd27e4094b3936e83efc89b6ccc69760f538c49fd')

TAR_KEY, TAR_FILE = 'lm-rephrase-fwedu-5m-v1', 'lm-rephrase-fwedu-5m-v1.tar'
RES_KEY = 'lm-data-synth-results-v1'
UPSTREAM = ('lm-mix-web-20m-v1', 'lm-mix-val-1m-v1', 'lm-mix-runs-t1-v1',
            'lm-r2-tokenizer-v1')
for name, keys in (('this section', (TAR_KEY, RES_KEY)),
                   ('upstream', UPSTREAM)):
    say(f'{name}: registered', ', '.join(
      k for k in keys if k in d2l.DATA_HUB) or 'none', '| pending:',
        ', '.join(k for k in keys if k not in d2l.DATA_HUB) or 'none')
RESULTS = None  # the registered results: judge verdicts, runs, Cosmopedia

def write_json(path, obj):
    with open(path, 'w') as f:  # strict JSON: a missing value is null
        json.dump(obj, f, sort_keys=True, default=float, allow_nan=False)

if RES_KEY in d2l.DATA_HUB:
    with open(d2l.lm_artifact(RES_KEY)) as f:
        RESULTS = json.load(f)
```

## 合成数据的类型
:label:`subsec_lm_synth_kinds`

模型撰写的文本以四种方式进入训练。模型可以从一个
种子——比如一个主题、一个大纲或一个网页——写出
新文档：一章教材、一个故事、一道带解答的练习。
它可以改写既有文档，如上文示例。它可以为
后训练撰写示范样本，即教一个预训练模型遵循
指令的请求与回答。它还可以为数据打标签：
:numref:`sec_lm_quality_filtering` 的教育等级由
Qwen3.8-27B 给出，因此该节的分类器学的是
合成标签。本节把前两类当作预训练数据。

两者的差别在于能添加什么。尽职的改写
只改变文本的形式，不改变其内容，因为
事实仍来自原文。种子生成可以添加内容
，这既是它的许诺也是它的风险，因为内
容来自生成器的记忆，其中也包括错误。

流利在此证明不了什么；流畅的段落也可能带着一个
错误的数字。生成数据必须以其效果评判：同等成本下，
用它训练的模型在留出数据上的提升，相比不用它
训练的模型有多大。生成文本能起作用的最佳例证是
phi-1 (Gunasekar 及其同事，2023)，一个 13 亿参数
的代码模型，在约 60 亿词元的过滤网络代码和
约 10 亿词元由 GPT-3.5 撰写的教材与练习上训练。
它在 HumanEval 上达到 50.6% pass@1，对其规模而言
是很强的分数。这个结果真实，也狭窄。它涉及的
是 HumanEval 所测试的那种短 Python 函数；论文
本身也考察其生成的练习是否与基准相似；它并未
证明生成的教材能比好的真实文本让通用语言模型
每词元学到更多。这个问题需要同等成本下的对照
实验，我们在下方小规模运行。

## 改写网络
:label:`subsec_lm_synth_rephrase`

Maini 及其同事 (2024) 称其配方
为 WRAP，即网络改写增强预训练。一个现成的
指令微调模型以几种风格改写网络文本分块，其中
包括"像维基百科"以及问答形式，语言模型则在
真实文本与改写文本各半的配比上训练。在噪声颇
多的 C4 爬取上，他们报告预训练约快三倍，且
在同等算力下困惑度在 Pile 各子集上平均
低 10% 以上。他们把增益归因于两点：改写比
网络更干净，且其风格更接近评估所用的文本。第二
点给出一个可检验的预测，我们在评估时回到它。

改写此后已达到整批爬取的规模。Nemotron-CC (Su 及其
同事，2024) 用质量分类器给 Common Crawl 排序，把
低质量文档改写成更干净的文本，把高质量的转为
问答对和其他形式。其当前版本 Nemotron-CC-v2 增加了
2024 与 2025 年的爬取，按其数据集卡片，约 2.5 万亿
词元由 Mistral-NeMo-12B-Instruct 与 Qwen3-30B-A3B 撰写；
卡片还列出 DeepSeek 和其他 Qwen 模型作为其生成器。
它以 NVIDIA 数据模型训练协议发布，因此本书引用它，
但不随书携带其中任何部分。FinePhrase (Niklaus 及其
同事，2026) 把本书所用的来源 FineWeb-Edu 改写成
4860 亿词元的常见问题、教程、表格和数学文字题，
由 SmolLM2-1.7B-Instruct 生成，以 ODC-By 发布。
其作者比较了超过一万亿生成词元上的提示、生成器
与来源。他们发现大于约十亿参数的生成器并无增益，
并报告生成成本比早期合成数据集低至三十倍。这一
发现说明，这里选一个二十亿参数的改写器是合理的，
而不只是因为它便宜。

我们的流水线是它的微缩版。
改写有四个步骤：把文档切成分块，用提示包裹每个
分块，生成，并过滤回复。两条提示沿用 Maini 及其
同事的两种风格：一段百科文字，以及一问一答的
对话。两者都以同一条指令收尾：保留每一个事实、
名称和数字，不添加任何内容。两者也都禁止
Markdown。小型的指令微调模型喜欢用加粗标题和
项目符号作答，而百科文章两者皆无。

分块至多容纳 400 个词元，并在句末收尾，因此模型改写的
是它能尽收眼底的段落，而永远不会是半句话。
`rephrase_docs`把长度相近的提示分批送入 Transformers
的 `generate`，并为每条回复记录模型是自然
收尾还是词元耗尽。词元耗尽的回复停在句中，被丢弃。还有一
个细节对 Qwen 模型很重要：决定模型是否先在 `think`块
中推理的是其聊天模板，而非其权重
(:numref:`sec_lm_hf_models`)。推理文本在预训练
语料中没有容身之地，因此模板以`enable_thinking=False`调
用，函数会断言任何回复都不含思考标签。

```{.python .input #synthetic-data-rephrase-defs}
%%tab pytorch
#@save
REPHRASE_PROMPTS = {  # style -> user prompt; {text} is the source chunk
    'wiki': (
        'Rewrite the following text as a clear, well-organized passage in '
        'the style of an encyclopedia article, in plain prose paragraphs '
        'without Markdown, headings or lists. Preserve every fact, name and '
        'number; add nothing that the text does not say. Reply with the '
        'passage only.\n\nText:\n{text}'),
    'qa': (
        'Rewrite the following text as a conversation of questions and '
        'answers in plain text without Markdown: each question on its own '
        'line starting with "Question:", each answer on its own line '
        'starting with "Answer:". Preserve every fact, name and number; add '
        'nothing that the text does not say. Reply with the conversation '
        'only.\n\nText:\n{text}')}

#@save
def _token_pieces(tokenizer):
    """The text of every token id decoded on its own, cached on the
    tokenizer (a byte of a multi-byte character decodes to U+FFFD)."""
    pieces = getattr(tokenizer, '_d2l_pieces', None)
    if pieces is None:
        pieces = tokenizer.batch_decode([[i] for i in range(len(tokenizer))])
        tokenizer._d2l_pieces = pieces
    return pieces

#@save
def chunk_doc(token_ids, tokenizer, max_tokens=400):
    """Split a document's token ids into chunks of at most max_tokens ids:
    sentences end at a line break or at ., ? or ! (closing quotes and
    brackets allowed) before white space; each chunk takes whole sentences
    while they fit, and a sentence longer than max_tokens is cut into
    pieces of max_tokens. The chunks concatenate to the document."""
    ids, pieces = [int(t) for t in token_ids], d2l._token_pieces(tokenizer)
    ends = []  # positions after which a sentence ends
    for k, t in enumerate(ids):
        p = pieces[t]
        after = pieces[ids[k + 1]] if k + 1 < len(ids) else ' '
        core = p.rstrip().rstrip('"\')]”’»')
        if k + 1 == len(ids) or '\n' in p or (core[-1:] in ('.', '?', '!')
                                              and (p[-1:].isspace() or
                                                   after[:1].isspace())):
            ends.append(k + 1)
    chunks, cur, start = [], [], 0
    for end in ends:
        sentence, start = ids[start:end], end
        if len(cur) + len(sentence) <= max_tokens:
            cur += sentence
            continue
        if cur:
            chunks.append(cur)
        while len(sentence) > max_tokens:  # an over-long sentence
            chunks.append(sentence[:max_tokens])
            sentence = sentence[max_tokens:]
        cur = sentence
    return chunks + [cur] if cur else chunks

#@save
def _synth_generate(model, tokenizer, prompts, max_new_tokens, batch,
                    temperature, top_p, seed, progress=None):
    """Generate a chat reply to every prompt (non-thinking template) in
    batches of similar length with left padding; batch k samples under the
    seed (seed, k). Returns (text, n_out, finish) per prompt in input
    order: finish is 'stop' when the model ended its turn and 'length'
    when max_new_tokens ran out first. progress: seconds between lines."""
    import transformers
    chat = [tokenizer.apply_chat_template(
        [{'role': 'user', 'content': p}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False) for p in prompts]
    ids = tokenizer(chat, add_special_tokens=False)['input_ids']
    stop = model.generation_config.eos_token_id
    stop = [stop] if isinstance(stop, int) else list(stop)
    pad = (tokenizer.pad_token_id if tokenizer.pad_token_id is not None
           else stop[0])
    sample = temperature > 0
    cfg = transformers.GenerationConfig(  # nothing from the model's config
        max_new_tokens=max_new_tokens, do_sample=sample,
        temperature=temperature if sample else None,
        top_p=top_p if sample else None, top_k=0 if sample else None,
        eos_token_id=stop, pad_token_id=pad)
    device = next(model.parameters()).device
    order = sorted(range(len(ids)), key=lambda i: -len(ids[i]))
    out, t0, shown, n_new = [None] * len(ids), time.time(), time.time(), 0
    for k, a in enumerate(range(0, len(order), batch)):
        rows = order[a:a + batch]
        T = max(len(ids[i]) for i in rows)
        X = torch.tensor([[pad] * (T - len(ids[i])) + ids[i] for i in rows],
                         device=device)
        mask = torch.tensor([[0] * (T - len(ids[i])) + [1] * len(ids[i])
                             for i in rows], device=device)
        torch.manual_seed(int(np.random.SeedSequence(
            [seed, k]).generate_state(1)[0]))
        with torch.inference_mode():
            G = model.generate(input_ids=X, attention_mask=mask,
                               generation_config=cfg)
        for i, new in zip(rows, G[:, T:].tolist()):
            n = next((j for j, t in enumerate(new) if t in stop), None)
            new = new if n is None else new[:n]
            out[i] = (tokenizer.decode(new).strip(), len(new),
                      'length' if n is None else 'stop')
            n_new += len(new)
        if progress and time.time() - shown > progress:
            shown = time.time()
            print(f'  {a + len(rows):,} of {len(ids):,} prompts, '
                  f'{n_new / (shown - t0):,.0f} new tokens/s')
    return out

#@save
class _SynthRows(list):
    """The rows rephrase_docs keeps; .dropped holds the rows it dropped."""
    dropped = ()

#@save
def rephrase_docs(chunks, style, model_id='Qwen/Qwen3.5-2B',
                  max_new_tokens=512, batch=32, temperature=0.7, top_p=0.9,
                  seed=0, backend='hf', *, model=None, progress=None):
    """Rewrite each text of chunks in a style: a key of REPHRASE_PROMPTS,
    a prompt template with {text}, or a list of either, one per chunk.
    Non-thinking chat generation by model_id, or by model=(model,
    tokenizer) loaded once by the caller; backend='vllm' generates with
    vLLM instead (model: a vllm.LLM; request i samples under seed + i).
    Returns dict(index, src, out, n_out, finish) rows in
    input order; rows that ran out of tokens (finish 'length') are dropped
    and kept in .dropped. A reply with thinking text fails an assertion."""
    styles = style if isinstance(style, (list, tuple)) else [style] * len(
        chunks)
    prompts = [d2l.REPHRASE_PROMPTS.get(s, s).format(text=c)
               for s, c in zip(styles, chunks)]
    if backend == 'hf':
        m, tok = model or d2l.load_hf(model_id)
        outs = d2l._synth_generate(m, tok, prompts, max_new_tokens, batch,
                                   temperature, top_p, seed, progress)
    elif backend == 'vllm':  # the serving path, if vLLM is installed
        from vllm import LLM, SamplingParams
        rev = d2l.HF_REVISIONS.get(model_id)
        llm = model or LLM(model_id, revision=rev, tokenizer_revision=rev,
                           dtype='bfloat16', seed=seed,
                           gpu_memory_utilization=0.5)  # a shared card
        replies = llm.chat(
            [[{'role': 'user', 'content': p}] for p in prompts],
            [SamplingParams(temperature=temperature, top_p=top_p,
                            max_tokens=max_new_tokens, seed=seed + i)
             for i in range(len(prompts))],
            chat_template_kwargs=dict(enable_thinking=False))
        outs = [(r.outputs[0].text.strip(), len(r.outputs[0].token_ids),
                 'length' if r.outputs[0].finish_reason == 'length'
                 else 'stop') for r in replies]
    else:
        raise ValueError(f'unknown backend {backend!r}')
    rows = d2l._SynthRows()
    rows.dropped = []
    for i, (c, (text, n, finish)) in enumerate(zip(chunks, outs)):
        assert '<think>' not in text and '</think>' not in text, (
            f'chunk {i}: thinking text in the reply')
        (rows.dropped if finish == 'length' else rows).append(dict(
            index=i, src=c, out=text, n_out=n, finish=finish))
    return rows
```

不读改写，如何分辨好坏？三个数字很便宜。*复
制率*是两篇文本的字符 5-gram 集合的
Jaccard 相似度：复制为 1，与来源毫
无措辞共享的文本接近 0。复制毫无增益，因此
高复制率是警讯。*数字保真度*是来源的数字字符
串在改写中重现的比例，一个检验事实是否幸存的
粗略测试。*长度比*用字符数把改写长度除以来源
长度，能抓住被截短或灌水的回复。对于一组文本
的多样性，我们统计其全部 4-gram 中不
同词 4-gram 的占比：没有四词短语重复时
为 1，各文本以同样的话说同样的事时则很小。

```{.python .input #synthetic-data-metric-defs}
%%tab pytorch
#@save
def synth_metrics(src, out):
    """Fidelity of a rewrite out of src: copy_rate, the Jaccard similarity
    of their sets of character 5-grams (1 for a copy); num_fidelity, the
    share of src's distinct digit strings (7, 1,300, 3.14) that are digit
    strings of out (1 if src has none); len_ratio, len(out) / len(src) in
    characters."""
    grams = lambda t: {t[i:i + 5] for i in range(len(t) - 4)}
    nums = lambda t: set(re.findall(r'\d+(?:[.,]\d+)*', t))
    a, b, s = grams(src), grams(out), nums(src)
    return dict(copy_rate=len(a & b) / len(a | b) if a | b else float(
        src == out), num_fidelity=len(s & nums(out)) / len(s) if s else 1.0,
                len_ratio=len(out) / max(len(src), 1))

#@save
def distinct_n(texts, n=4):
    """The share of distinct word n-grams among all word n-grams of texts
    (NFC, lowercase, \\w+ words, as d2l.shingles); 0.0 without n-grams."""
    grams = [g for t in texts for g in d2l.shingles(t, n)]
    return len(set(grams)) / len(grams) if grams else 0.0
```

现在看开篇示例。来源是训练集 S1 中至少含三个数
字、至多 200 个词元的第一个分块。各集
从:numref:`sec_lm_data_mixtures`的
FineWeb-Edu 网络池中切出：
S1 与 S2 各持 $2^{21}$ 个分块词元供
训练，第三个集持 $2^{19}$ 个词元，取自
池中独立的验证文档。一次改写之后，我们在温度 0.7
下把同一提示再采样九次，这是本节每次改写的设置。

```{.python .input #synthetic-data-opening}
%%tab pytorch
ATTRIBUTION = ('Source text: FineWeb-Edu (HuggingFaceFW/fineweb-edu, '
               f'sample-10BT, ODC-By 1.0); rewrites by {REPHRASER} '
               '(Apache-2.0)')
KEYS = d2l.MIX_CONFIGS['t1']['keys']
WEB = d2l.load_pool(KEYS['web-20m'])
VAL = d2l.load_pool(KEYS['web-val-1m'], 'web-val-1m')
TOK = d2l.r2_tokenizer()
EOS = WEB.meta['eos_id']
for P in (WEB, VAL):  # the reference tokenizer made both pools
    assert P.meta['tokenizer_sha256'] == d2l.R2_TOKENIZER_SHA256

def documents(pool):
    """(doc_id, token ids without the EOS) of every document of a pool."""
    root = pathlib.Path(pool.ids.filename).parent
    with gzip.open(root / pool.meta['docs'], 'rt') as f:
        ids = [json.loads(line)['doc_id'] for line in f]
    ends = np.flatnonzero(np.asarray(pool.ids) == EOS)
    assert len(ends) == len(ids) == pool.meta['n_docs']
    return [(i, pool.ids[a:b]) for i, a, b in zip(ids, np.r_[0, ends[:-1]
                                                               + 1], ends)]

def take_chunks(docs, budgets):
    """Consecutive runs of the documents' chunks, in order, one run per
    (split, budget): a run ends with the first chunk at which its chunks,
    each with its EOS, hold more than budget tokens, so a pool of them
    has budget // seq_len windows."""
    runs, cur, n = {}, [], 0
    for doc_id, ids in docs:
        for c in d2l.chunk_doc(ids, TOK, CHUNK_TOKENS):
            split, budget = budgets[len(runs)]
            cur.append(dict(chunk_id=f'{split}-{len(cur):05d}',
                            doc_id=doc_id, ids=c))
            n += len(c) + 1
            if n > budget:
                runs[split], cur, n = cur, [], 0
                if len(runs) == len(budgets):
                    return runs
    raise ValueError(f'fewer than {budgets} tokens in the pool')

DOCS = documents(WEB)
SPLITS = {**take_chunks(DOCS, [('S1', U), ('S2', U)]),
          **take_chunks(documents(VAL), [('val', VAL_U)])}
S1, S2, SV = SPLITS.values()
N_DOCS = {k: len({c['doc_id'] for c in v}) for k, v in SPLITS.items()}
print(pd.DataFrame([dict(split=k, pool='web val' if k == 'val' else 'web',
                         documents=N_DOCS[k], chunks=len(v),
                         tokens=sum(len(c['ids']) + 1 for c in v))
                    for k, v in SPLITS.items()]).to_string(index=False))

def side_by_side(a, b, width=46, head=('source', 'rewrite')):
    """Two texts in two columns, lines broken at width characters."""
    A, B = (textwrap.wrap(t.replace('\n', ' '), width) for t in (a, b))
    print(f'{head[0]:{width}} | {head[1]}')
    for x, y in itertools.zip_longest(A, B, fillvalue=''):
        print(f'{x:{width}} | {y}')

numbers = lambda t: set(re.findall(r'\d+(?:[.,]\d+)*', t))
OPEN = next(c for c in S1 if len(c['ids']) <= OPEN_MAX_SRC and len(
    numbers(TOK.decode(c['ids']))) >= 3)
OPEN_SRC = TOK.decode(OPEN['ids'])
GEN_MODEL = d2l.load_hf(REPHRASER, dtype=DTYPE)
one = d2l.rephrase_docs([OPEN_SRC], 'wiki', model=GEN_MODEL,
                        max_new_tokens=NEW_TOKENS, **SAMPLING)
OPEN_ROW = (list(one) + one.dropped)[0]
say(f'\n{OPEN["chunk_id"]} ({len(OPEN["ids"])} tokens), finish '
    f'{OPEN_ROW["finish"]}:')
side_by_side(OPEN_SRC, OPEN_ROW['out'])
say({k: round(v, 3) for k, v in d2l.synth_metrics(
  OPEN_SRC, OPEN_ROW['out']).items()})
many = d2l.rephrase_docs([OPEN_SRC] * N_SAMPLES, 'wiki', model=GEN_MODEL,
                         max_new_tokens=NEW_TOKENS, batch=N_SAMPLES,
                         **SAMPLING)
SAMPLES = [r['out'] for r in sorted(list(many) + many.dropped,
                                    key=lambda r: r['index'])]
say(f'\n{N_SAMPLES} samples of the same prompt at temperature '
    f'{SAMPLING["temperature"]}: distinct 4-grams '
    f'{d2l.distinct_n(SAMPLES, 4):.3f} (one sample alone: '
    f'{d2l.distinct_n(SAMPLES[:1], 4):.3f}); their first words:')
for s in SAMPLES[:3]:
    say('  ', textwrap.shorten(s, 100))
say(ATTRIBUTION)
```

改写正是人们期望的样子。它保留了四倍效力、
50 名患者中的 48 名，以及关于口味的十六条
抱怨，读起来也比来源更像百科全书。然而其
数字保真度为 0.67，因为模型把"约 30 分钟"写成
"约三十分钟"，而数字字符串的检查会把这算作
丢失了一个数字。廉价检查在这里出了错，方向
却无害。我们还会遇到它出错的另一个方向的改写。

九个样本展示了第二种代价。它们这里那里差一个词，
但三条开头用了同样的十个词，九个样本中不足
一半的 4-gram 各不相同。温度 0.7 给模型的自由度
足以变换一个词，却不足以变换一篇文本。指令
微调模型对一个提示只有一个偏爱的答案，采样
探索的正是这个答案的邻域。

在大规模生成之前，我们先在一批池中
二十篇文档上检查切分器。

```{.python .input #synthetic-data-chunk-check}
%%tab pytorch
rng = np.random.default_rng(0)
lengths, full = [], 0
for i in rng.choice(len(DOCS), 20, replace=False):
    ids = DOCS[i][1].tolist()
    chunks = d2l.chunk_doc(ids, TOK, CHUNK_TOKENS)
    assert sum(chunks, []) == ids  # the chunks are the document
    assert TOK.decode(sum(chunks, [])) == TOK.decode(ids)
    lengths += [len(c) for c in chunks]
    full += sum(len(c) == CHUNK_TOKENS for c in chunks)
assert max(lengths) <= CHUNK_TOKENS
assert all(len(c['ids']) <= CHUNK_TOKENS for v in SPLITS.values() for c in v)
say(f'20 pool documents (seed 0) -> {len(lengths)} chunks, each the '
    f'document\'s tokens in order; median {np.median(lengths):.0f} tokens, '
    f'longest {max(lengths)}; {full} of exactly {CHUNK_TOKENS} (a cut '
    'inside an over-long sentence, or a sentence that fit exactly)')
```

每篇文档都能从其分块完整恢复，因此切分没有
损失，中位分块占满 400 个词元中的 382 个。

如今 S1 的六十个分块按每种风格改写，每批 32 条，
至多 512 个新词元。两条规则决定保留哪些回复：
词元耗尽的回复被丢弃，长度比落在 $[0.5, 1.5]$
之外者同样被丢弃，这能抓住拒绝应答、被截短
或灌水的回复。复制率与数字保真度只标记回复，
不做挑选：它们被报告而不用来筛选，因为我们刚
见过数字保真度误判一篇好改写，而由误判指标
选出的语料会继承其错误。每个阈值都是流水线的
参数，记入其清单，而非关于好改写的断言。

```{.python .input #synthetic-data-live-120}
%%tab pytorch
pool = [c for c in S1 if len(c['ids']) <= LIVE_MAX_SRC]
LIVE = [pool[i] for i in sorted(np.random.default_rng(0).choice(
    len(pool), N_LIVE, replace=False))]
texts, rows = [TOK.decode(c['ids']) for c in LIVE], []
for style in d2l.REPHRASE_PROMPTS:
    t0 = time.time()
    got = d2l.rephrase_docs(texts, style, model=GEN_MODEL, batch=LIVE_BATCH,
                            max_new_tokens=NEW_TOKENS, **SAMPLING)
    say(f'{style}: {len(texts)} chunks in {time.time() - t0:.0f} s, '
        f'{len(got.dropped)} dropped (out of tokens)')
    rows += [dict(style=style, chunk_id=LIVE[r['index']]['chunk_id'],
                  finish=r['finish'], n_out=r['n_out'], src=r['src'],
                  out=r['out'], **d2l.synth_metrics(r['src'], r['out']))
             for r in list(got) + got.dropped]
say(d2l.lm_peak(), '| no thinking text in any of the', len(rows),
    'replies (asserted)')

def drop_reason(df):
    """Why a row is dropped: 'length' (out of tokens), 'len_ratio' (its
    length ratio is outside LEN_RATIO) or '' (kept)."""
    inside = df.len_ratio.between(*LEN_RATIO)
    return pd.Series(np.where(df.finish == 'length', 'length', np.where(
        inside, '', 'len_ratio')), index=df.index)

def flags(df):
    """The flags of FLAGS as boolean columns (flagged rows are kept)."""
    return pd.DataFrame(dict(
        copy=df.copy_rate > FLAGS['copy_rate'],
        numbers=df.num_fidelity < FLAGS['num_fidelity']), index=df.index)

LIVE_ROWS = pd.DataFrame(rows)
LIVE_ROWS['drop'] = drop_reason(LIVE_ROWS)
KEPT = LIVE_ROWS[LIVE_ROWS['drop'] == '']
assert (KEPT.out != '').all()
F_LIVE = flags(KEPT)
STYLE_TABLE = pd.DataFrame([dict(
    style=s, prompt_sha256=hashlib.sha256(
        d2l.REPHRASE_PROMPTS[s].encode()).hexdigest()[:12],
    kept=int((g['drop'] == '').sum()),
    out_of_tokens=int((g['drop'] == 'length').sum()),
    len_ratio_out=int((g['drop'] == 'len_ratio').sum()),
    len_ratio=KEPT.loc[g.index[g['drop'] == '']].len_ratio.mean(),
    copy_rate=KEPT.loc[g.index[g['drop'] == '']].copy_rate.mean(),
    all_numbers=(KEPT.loc[g.index[g['drop'] == '']].num_fidelity == 1
                 ).mean(),
    flagged=F_LIVE.loc[g.index[g['drop'] == '']].any(axis=1).mean())
    for s, g in LIVE_ROWS.groupby('style', sort=False)])
print(STYLE_TABLE.round(3).to_string(index=False))
fig, axes = d2l.plt.subplots(1, 2, figsize=(7, 2.6))
for ax, col, thr, lab in zip(axes, ('copy_rate', 'num_fidelity'),
                             (FLAGS['copy_rate'], FLAGS['num_fidelity']),
                             ('copy rate', 'number fidelity')):
    for style, g in KEPT.groupby('style', sort=False):
        ax.hist(g[col], bins=np.linspace(0, 1, 21), alpha=0.6, label=style)
    ax.axvline(thr, color='black', linestyle=':', linewidth=1)
    ax.set_xlabel(lab)
axes[0].set_ylabel('rewrites')
axes[0].legend()
fig.tight_layout()
pick = {'worst number fidelity': KEPT.num_fidelity.idxmin(),
        'highest copy rate': KEPT.copy_rate.idxmax(),
        'lowest copy rate': KEPT.copy_rate.idxmin()}
rest = [i for i in KEPT.index if i not in pick.values()]
for k, i in enumerate(np.random.default_rng(1).choice(
        rest, min(2, len(rest)), replace=False)):
    pick[f'random {k + 1}'] = i
for name, i in pick.items():
    r = KEPT.loc[i]
    say(f'\n{name}: {r.chunk_id}, {r["style"]}, copy {r.copy_rate:.2f}, '
        f'numbers {r.num_fidelity:.2f}, length ratio {r.len_ratio:.2f}')
    side_by_side(textwrap.shorten(r.src, 420), textwrap.shorten(r.out, 420))
say(ATTRIBUTION)
```

两种风格行为不同。百科风格表现良好：60 条
回复中除约一条外全部保留，改写与来源长度
相当。问答对话比来源更长。约四分之一在说完
之前耗尽 512 个新词元；连同落在长度范围之外
的在内，只有一半多一点存活。这些计数来自
一次采样运行，在其他硬件上会略有移动。扩写
来源的风格比复述来源的风格需要更大的预算，
任何提示都改变不了这一点。

直方图展示了标记所看到的内容。复制率从
约 0.2 散布到 1。0.8 以上的近似
复制包括几乎无从改写的分块，如上文打印
的一句医学免责声明。百科改写中约五分之三
的数字保真度为 1，问答对话中约一半。
复制率最低的那篇改写把一篇关于酥油的博
客文章变成百科条目，并删去了其联盟链接声
明——这正是我们对改写的期望。它在数字
保真度上得 0 分，只有读它才能判断是否
丢失了事实。廉价检查是警铃，不是判决。

### 种子生成
:label:`subsec_lm_synth_seeds`

改写受制于其来源。种子生成则是它更自由的亲戚：来源只提
供主题，模型围绕它写一篇新文本。Cosmopedia—
—超过 250 亿词元，由 Mixtral-8x7B-Instruct
撰写，以 Apache-2.0 发
布——是记录最充分的例子。它的提示转动三个旋钮：种子文
本（一个网页、一份课程大纲、一段教材）、格式（一节教材、
一篇博客、一则故事）和受众（幼儿、大学生、研究者）。
其数据集卡片说明了理由：对受众和提示风格做变动能提高输
出的多样性。我们打印它的三条记录，然后在小规模上检验这
一说法。以开篇的分块为种子，我们用一条普通提示生成九
篇文本，再用三种格式乘三种受众生成九篇，并与开篇的九条
改写比较。每个输出都截到最短者的长度，因为文本越长，不
同 n-gram 的占比越低。多样性用两种方式度量：不同
的 4-gram 占比，以及全部词对之间词 5-gram
集合的平均 Jaccard 相似度——这正
是:numref:`sec_lm_dedup` 中近重复的度量。

```{.python .input #synthetic-data-seeds}
%%tab pytorch
COSMO_FILES = {  # first file of each configuration, at the pinned revision
    'web_samples_v2': 'data/web_samples_v2/train-00000-of-00118.parquet',
    'stanford': 'data/stanford/train-00000-of-00013.parquet',
    'stories': 'data/stories/train-00000-of-00043.parquet'}
COSMO_ROWS = None if RESULTS is None else RESULTS['cosmopedia']
if 'synth-arms' in RERUN:  # registered with the results of the runs
    _, repo, rev, _ = d2l.LM_DATA_SOURCES['cosmopedia']
    COSMO_ROWS = [dict(config=c, row=0, **{
        col: d2l.lm_hub_rows(repo, path, rev, 0, 1, col)[0][0]
        for col in ('format', 'audience', 'seed_data', 'text_token_length')},
                       text=d2l.lm_hub_rows(repo, path, rev, 0, 1)[0][0][:200])
                  for c, path in COSMO_FILES.items()]
if COSMO_ROWS is None:
    say(f'Cosmopedia rows: registered with {RES_KEY} (pending)')
else:
    for r in COSMO_ROWS:
        say(f'cosmopedia/{r["config"]} row {r["row"]}: format '
            f'{r["format"]!r}, audience {r["audience"]!r}, seed data '
            f'{r["seed_data"]!r}, {r["text_token_length"]} tokens:')
        say('  ', repr(r['text'][:200]))
    say('Cosmopedia (HuggingFaceTB/cosmopedia, Apache-2.0)')
FORMATS = ('textbook section', 'blog post', 'short story')
AUDIENCES = ('young children', 'high-school students', 'professionals')
COSMO_STYLE = ('Write a {fmt} for {aud} about the topic of the extract '
               'below. Use your own words and examples; do not copy the '
               'extract.\n\nExtract:\n{{text}}')
PLAIN = ('Write a text about the topic of the extract below. Use your own '
         'words and examples; do not copy the extract.\n\nExtract:\n{text}')
styled = [COSMO_STYLE.format(fmt=f, aud=a) for f in FORMATS
          for a in AUDIENCES]
outs = {}
for name, style in (('one plain prompt', [PLAIN] * 9),
                    ('3 formats x 3 audiences', styled)):
    got = d2l.rephrase_docs([OPEN_SRC] * 9, style, model=GEN_MODEL, batch=9,
                            max_new_tokens=SEED_TOKENS, **SAMPLING)
    outs[name] = [r['out'] for r in sorted(list(got) + got.dropped,
                                           key=lambda r: r['index'])]
outs['rephrasings (opening)'] = SAMPLES
K = min(len(d2l.shingles(t, 1)) for v in outs.values() for t in v)
assert K >= MIN_WORDS, f'an output of {K} words: a refusal or an empty reply'
cut = {k: [' '.join(d2l.shingles(t, 1)[:K]) for t in v]
       for k, v in outs.items()}

def mean_jaccard(texts):
    """Mean Jaccard similarity of the word 5-gram sets of all pairs."""
    sets = [set(d2l.shingles(t, 5)) for t in texts]
    return np.mean([d2l.jaccard_exact(a, b)
                    for a, b in itertools.combinations(sets, 2)])

DIVERSITY = pd.DataFrame([dict(setting=k, outputs=len(v),
                               distinct_4=d2l.distinct_n(v, 4),
                               jaccard_5=mean_jaccard(v))
                          for k, v in cut.items()])
say(f'\none seed ({OPEN["chunk_id"]}), every output cut to its first {K} '
    f'words, temperature {SAMPLING["temperature"]}:')
print(DIVERSITY.round(3).to_string(index=False))
gain = DIVERSITY.distinct_4[1] - DIVERSITY.distinct_4[0]
say('conditioning on format and audience', 'raises distinct 4-grams by '
    f'{gain:.3f}' if gain >= 0.02 else 'lowers distinct 4-grams by '
    f'{-gain:.3f}' if gain <= -0.02 else
    f'leaves distinct 4-grams about equal ({gain:+.3f})')
for k in ('one plain prompt', '3 formats x 3 audiences'):
    say(f'{k}, first output:', textwrap.shorten(outs[k][0], 160))
```

提示旋钮有效。各自截到 70 词后，九篇受条件约束
的文本几乎不共享任何 4-gram（不同占比
0.995，而普通提示约 0.76），其词对之间的平均
Jaccard 相似度在小数点后三位上为零。三种设
置都在同一温度下采样，因此增益只来自提示。普通提示
已经比改写更多样（约 0.44），因为"就某主题写
一篇文本"的请求给模型留出的空间，是"改写这篇文本
"的请求所没有的。那个空间正是生成的意义所在，也是
它的风险。第一篇受条件约束的输出是写给幼儿的教材章
节，讲"口腔疼痛漱口水的魔法"；来源里的漱口水治的是
口腔疼痛。来自提示的多样性是形式上的多样性。内容是
否依然属实是另一个问题，由生成器凭自己的记忆作答。

### 检查生成文本
:label:`subsec_lm_synth_checks`

六十条实时改写过少，不足以训练。登记语料保存 S1、S2 与
验证集每个分块的百科风格改写，用同一条提示、同一个模型和同
一组采样设置各生成一次（下一个单元格展示做法）。我们加载
它，核验其文件确实是本 notebook 会写出的产物，并
提出在规模化时真正要紧的问题：有多少改写被丢弃，原因是什
么？数字保留的频率如何？改写之间互相比来源之间更重复吗？生成
器已知会退回到同样的措辞，:numref:`sec_lm_dedup`的
MinHash 能找出 shingle
集合 Jaccard 相似度高于 0.8 的分块对；对 128
个哈希值，我们采用适合该阈值的带与行，
$(b, r) = (9, 13)$。生成器是否复现了它在自身训练中见过的
基准条目？改写可能带来其来源从未有过的污染，因此我们在同
节构建的 GSM8K、ARC-Challenge 与 MMLU
索引里，同时搜索来源与改写中的 13-gram 命中。

```{.python .input #synthetic-data-corpus-checks}
%%tab pytorch
GEN_ID = dict(  # how the corpus is generated; every row records it
    model_id=REPHRASER, model_revision=d2l.HF_REVISIONS[REPHRASER],
    style='wiki', prompt_sha256=hashlib.sha256(
        d2l.REPHRASE_PROMPTS['wiki'].encode()).hexdigest(),
    max_new_tokens=REGEN_TOKENS, chunk_tokens=CHUNK_TOKENS,
    batch=REGEN_BATCH, **SAMPLING)
NAMES = {('S1', 'src'): 'train_src_S1', ('S1', 'reph'): 'train_reph_S1',
         ('S2', 'src'): 'train_src_S2', ('S2', 'reph'): 'train_reph_S2',
         ('val', 'src'): 'val_src', ('val', 'reph'): 'val_reph'}

def open_corpus(tar):
    """The extracted corpus: its folder, meta.json and rephrase.jsonl;
    extracted afresh whenever the archive's sha1 changed."""
    root, stamp = pathlib.Path(tar).with_suffix(''), None
    with open(tar, 'rb') as f:
        sha1 = hashlib.file_digest(f, 'sha1').hexdigest()
    if (root / '.extracted').exists():
        stamp = (root / '.extracted').read_text()
    if stamp != sha1:  # never extracted, or another archive at this path
        shutil.rmtree(root, ignore_errors=True)
        root.mkdir()
        d2l.extract(str(tar), str(root))
        (root / '.extracted').write_text(sha1)
    with open(root / 'meta.json') as f:
        meta = json.load(f)
    with open(root / 'rephrase.jsonl', encoding='utf-8') as f:
        rows = pd.DataFrame([json.loads(line) for line in f])
    return root, meta, rows

def chunk_tokens(texts):
    """The token file of chunks: each chunk's ids, then the EOS."""
    return np.array([t for ids in d2l._doc_token_ids(TOK, texts)
                     for t in ids + [EOS]], dtype=np.uint16)

def corpus_report(root, meta, rows):
    """Checks and summaries of a rephrased corpus (asserts its files)."""
    kept = rows[rows.kept]
    for k, v in GEN_ID.items():  # made by this notebook's generation
        assert (rows[k] == v).all(), f'the corpus has another {k}'
    assert not rows.out_text.str.contains('<think>|</think>').any()
    assert (rows['drop'] == drop_reason(rows)).all()  # the length rules
    assert (rows.kept == (rows['drop'] == '')).all()
    assert (kept.out_text != '').all()
    table = []
    for (split, kind), name in NAMES.items():
        P = d2l.load_pool(root, name)
        ids = np.asarray(P.ids)
        if kind == 'src':  # the chunks of this notebook's pools, exactly
            want = np.array([t for c in SPLITS[split] for t in c['ids']
                             + [EOS]], dtype=np.uint16)
        else:  # the kept rewrites, tokenized as text
            want = chunk_tokens(kept[kept.split == split].out_text.tolist())
        assert np.array_equal(ids, want), name
        assert int((ids < 32).sum()) == int((ids == EOS).sum()) == P.meta[
            'n_docs']  # no special id inside a chunk
        table.append(dict(file=name, chunks=P.meta['n_docs'],
                          tokens=P.meta['n_tokens'],
                          bytes=P.meta['n_bytes_nfc'],
                          bytes_per_token=round(P.meta['n_bytes_nfc']
                                                / P.meta['n_tokens'], 2)))
    print(pd.DataFrame(table).to_string(index=False))
    for split in SPLITS:
        src, reph = (meta[f'{NAMES[split, k]}.bin']['n_tokens']
                     for k in ('src', 'reph'))
        say(f'{split}: rewrites / sources = {reph / src:.3f} in tokens')
    say(f'kept and dropped of {len(rows):,} chunks (length: out of '
        f'tokens; len_ratio: outside {LEN_RATIO}):')
    print(pd.crosstab(rows['split'], rows['drop'].replace('', 'kept'))
          .reindex(list(SPLITS)).to_string())
    fl = flags(kept)
    print(pd.DataFrame([dict(
        split=s, kept=len(g), copy_rate=g.copy_rate.mean(),
        all_numbers=(g.num_fidelity == 1).mean(),
        len_ratio_median=g.len_ratio.median(), **{
            f'flag_{k}': fl.loc[g.index, k].mean() for k in fl})
        for s, g in kept.groupby('split', sort=False)]).round(3).to_string(
            index=False))
    br = d2l.best_br(128, 0.8)
    assert br == (9, 13)
    dup = {}
    for kind, texts in (('sources', kept.src_text), ('rewrites',
                                                     kept.out_text)):
        sh = [d2l.shingles(t, 5) for t in texts]
        sigs = [d2l.minhash_signature(s) for s in sh]
        pairs, _ = d2l.lsh_candidates(sigs, *br)
        near = [(i, j) for i, j in pairs
                if d2l.jaccard_exact(sh[i], sh[j]) >= 0.8]
        dup[kind] = (len({i for p in near for i in p}) / len(texts),
                     len(near))
    say('near-duplicates (MinHash at (b, r) = (9, 13), verified Jaccard '
        '>= 0.8): ' + '; '.join(f'{k} {r:.2%} of chunks ({n} pairs)'
                                for k, (r, n) in dup.items()))
    index = d2l.NgramIndex(13)
    for it in d2l.benchmark_items():
        index.add(it['text'], it['benchmark'])
    hits = {k: [index.query(t) for t in texts] for k, texts in (
        ('sources', kept.src_text), ('rewrites', kept.out_text))}
    new = [h for h, s in zip(hits['rewrites'], hits['sources'])
           if h and not s]
    say('13-gram hits on GSM8K, ARC-Challenge, MMLU: ' + ', '.join(
      f'{k} {sum(map(bool, v))} chunks' for k, v in hits.items())
        + f'; rewrites with a hit their source lacks: {len(new)} '
        f'{collections.Counter(b for h in new for b, _ in h)}')
    return dict(dup=dup, hits={k: sum(map(bool, v))
                               for k, v in hits.items()})

CORPUS = None  # (folder, meta, rows) of the rephrased corpus
if TAR_KEY in d2l.DATA_HUB:
    CORPUS = open_corpus(d2l.download_keyed(TAR_KEY))
    REPORT = corpus_report(*CORPUS)
    say(ATTRIBUTION)
else:
    say(f'{TAR_KEY} is not registered yet: the regeneration below writes '
        'it')
```

14,305 个分块中，13,809 条改写被保留：77 条
词元耗尽，419 条落在长度范围之外。按字符数计，
中位改写与来源等长，改写却少约 9% 的词元。改写
的一个词元约覆盖 4.8 字节，来源为 4.5，这是
更朴素、更常用之词的迹象，分词器把它们编成
更大的片。保留的改写中约 70% 保留全部数字，
三个集都一样；约四分之一复制率高于 0.8。

生成器并未跨分块重复自身。两对来源是近似重复，
改写之间却没有一对：在温度 0.7 且每次来源
不同之下，改写与来源一样彼此不同。开篇的重复来
自对同一条提示采样九次，而不是对许多提示各采样
一次。一个来源分块命中一条基准 13-gram
，改写则一条不命中，生成器没有给这个语料带来污
染。这一点必须为每个语料逐一检查，而非想当然。

语料通过把 `D2L_RERUN` 设为 `reph-s1`、`reph-s2`
与 `reph-val` 生成，在单张 RTX 4090 上以批 96 运行：
每个训练集约二十分钟，验证集六分钟。S1 持有池中
开头文档直到 $2^{21}$ 词元的分块，S2 持有随后的
$2^{21}$，验证分块来自池的验证文档。每部分
写入各自的记录，最后一部分把词元文件、记录与
数据集卡片组装成一个归档。

```{.python .input #synthetic-data-regen-rephrase}
%%tab pytorch
PARTS = {'reph-s1': 'S1', 'reph-s2': 'S2', 'reph-val': 'val'}
for name in (n for n in PARTS if n in RERUN):
    split = PARTS[name]
    texts, t0 = [TOK.decode(c['ids']) for c in SPLITS[split]], time.time()
    got = d2l.rephrase_docs(texts, 'wiki', model=GEN_MODEL,
                            batch=REGEN_BATCH, max_new_tokens=REGEN_TOKENS,
                            progress=60, **SAMPLING)
    secs = time.time() - t0
    part = sorted(list(got) + got.dropped, key=lambda r: r['index'])
    recs = [dict(chunk_id=SPLITS[split][r['index']]['chunk_id'], split=split,
                 src_doc_id=SPLITS[split][r['index']]['doc_id'],
                 n_src=len(SPLITS[split][r['index']]['ids']),
                 n_out=r['n_out'], finish=r['finish'], src_text=r['src'],
                 out_text=r['out'], **d2l.synth_metrics(r['src'], r['out']),
                 **GEN_ID) for r in part]
    for rec, why in zip(recs, drop_reason(pd.DataFrame(recs))):
        rec.update(drop=str(why), kept=str(why) == '')

    def write_part(path, recs=recs):
        with gzip.GzipFile(path, 'wb', mtime=0) as f:
            f.write(''.join(json.dumps(r, sort_keys=True, ensure_ascii=False)
                            + '\n' for r in recs).encode('utf-8'))

    d2l.lm_save_rerun(ARTIFACTS[name][1], write_part)
    say(f'{name}: {len(texts):,} chunks in {secs / 60:.1f} min, '
        f'{sum(r["n_out"] for r in part) / secs:,.0f} new tokens/s, '
        f'{len(got.dropped)} dropped; {d2l.lm_peak()}')
del GEN_MODEL
d2l.lm_free()

def read_part(name):
    with gzip.open(os.path.join(RERUN_DIR, ARTIFACTS[name][1]), 'rt',
                   encoding='utf-8') as f:
        return [json.loads(line) for line in f]

def write_tar(path):
    """The archive: six token files, meta.json, rephrase.jsonl, README.md;
    byte-identical for identical contents."""
    rows = [r for name in PARTS for r in read_part(name)]
    for r in rows:  # all three parts come from this generation
        assert all(r[k] == v for k, v in GEN_ID.items()), r['chunk_id']
    members, meta = {}, {}
    for (split, kind), name in NAMES.items():
        part = [r for r in rows if r['split'] == split]
        assert len(part) == len(SPLITS[split]), (split, len(part))
        if kind == 'src':
            for r, c in zip(part, SPLITS[split]):
                assert r['chunk_id'] == c['chunk_id']
            ids = np.array([t for c in SPLITS[split] for t in c['ids']
                            + [EOS]], dtype=np.uint16)
            texts = [r['src_text'] for r in part]
        else:
            texts = [r['out_text'] for r in part if r['kept']]
            ids = chunk_tokens(texts)
        data = ids.astype('<u2').tobytes()
        members[f'{name}.bin'] = data
        meta[f'{name}.bin'] = dict(
            split=split, kind=kind, n_tokens=len(ids), n_docs=len(texts),
            n_bytes_nfc=sum(len(t.encode('utf-8')) for t in texts),
            dtype='uint16', eos_id=EOS, vocab_size=len(TOK),
            tokenizer_sha256=d2l.R2_TOKENIZER_SHA256,
            sha256=hashlib.sha256(data).hexdigest(),
            source=WEB.meta['source'], revision=WEB.meta['revision'],
            license='odc-by', generator=None if kind == 'src' else
            f'{REPHRASER}@{d2l.HF_REVISIONS[REPHRASER]}')
    members['meta.json'] = json.dumps(meta, indent=1, sort_keys=True).encode()
    members['rephrase.jsonl'] = ''.join(
        json.dumps(r, sort_keys=True, ensure_ascii=False) + '\n'
        for r in rows).encode('utf-8')
    members['README.md'] = (
        f'# {TAR_KEY}\n\nFineWeb-Edu chunks (HuggingFaceFW/fineweb-edu, '
        f'sample-10BT @ {WEB.meta["revision"][:12]}, ODC-By 1.0) and their '
        f'wiki-style rewrites by {REPHRASER} @ '
        f'{d2l.HF_REVISIONS[REPHRASER][:12]} (Apache-2.0), generated for '
        'Dive into Deep Learning, sec_lm_synthetic_data. Rewrites are '
        'synthetic text; their rights follow the source and the '
        'generator. As the FineWeb-Edu card states, the use of the source '
        "is also subject to Common Crawl's Terms of Use "
        '(https://commoncrawl.org/terms-of-use). Rewrites that ran out of '
        f'tokens or whose length ratio is outside {LEN_RATIO} are kept in '
        'rephrase.jsonl (kept: false, drop: the reason) and left out of '
        'the token files.\n').encode()
    with tarfile.open(path, 'w', format=tarfile.USTAR_FORMAT) as t:
        for name, data in sorted(members.items()):
            info = tarfile.TarInfo(name)
            info.size, info.mtime, info.mode = len(data), 0, 0o644
            t.addfile(info, io.BytesIO(data))

TAR_BUILT = bool(RERUN & set(PARTS)) and all(os.path.exists(os.path.join(
    RERUN_DIR, ARTIFACTS[n][1])) for n in PARTS)
if TAR_BUILT:
    tar = d2l.lm_save_rerun(TAR_FILE, write_tar)
    CORPUS = open_corpus(tar)
    REPORT = corpus_report(*CORPUS)
elif RERUN & set(PARTS):
    say('the archive is assembled once all three parts are written')
```

数字保真度只抓丢失的数字，别无其他。改写可以保住每一个数
字，却仍改掉一个名称，或添加一条来源从未有过主张，而任何
字符串检查都看不到这一点。第二个模型能做到，但代价不菲。
我们的评审是 Qwen3.8-27B，即
:numref:`sec_lm_quality_filtering`中
给文档标注等级的模型，以 4-bit 构建由 vLLM
提供服务，每个 GPU 一台服务器。它比改写器大得多且彼
此不同，因此不会给自己的文字打分；不过两者同属一家族，值
得记住。对 S1 的六十对，它读取来源与改写并回答一个问
题：改写是否陈述了一条来源不支持的主张？答案是一行
JSON，同时引用第一条这样的主张，以便读者核验每一条裁定。

评审在作答前先推理，我们任其如此。它的回复是
贪心的，在 16,384 的上下文内至多 12,000 个新词元，
推理不另设预算。裁定已登记；把 `D2L_RERUN` 设为
`reph-judge` 可重新生成，每 GPU 一台评审服务器。

```{.python .input #synthetic-data-judge}
%%tab pytorch
SYNTH_JUDGE_V2 = (
    'Below are a source text and a rewrite of it.\n\nSource:\n{src}\n\n'
    'Rewrite:\n{out}\n\nDoes the rewrite state any claim (a fact, name, '
    'number, date or relation) that the source does not support? Answer '
    'with one line of JSON and nothing else: {{"answer": "Yes" or "No", '
    '"claim": "<the first unsupported claim, quoted from the rewrite, or '
    'empty>"}}')
JUDGE_SHA = hashlib.sha256(SYNTH_JUDGE_V2.encode()).hexdigest()
JUDGE_PROTOCOL = dict(thinking=True, temperature=0, seed=0,
                      max_tokens=JUDGE_MAX_TOKENS, thinking_budget=None,
                      per_server=JUDGE_PER_SERVER,
                      vllm=d2l.EDU_LABELLER_LOCAL['vllm'])

def judge_pairs(rows):
    """The N_JUDGE kept (source, rewrite) pairs of S1 the judge reads."""
    s1 = rows[(rows.split == 'S1') & rows.kept].reset_index(drop=True)
    return s1.iloc[np.sort(np.random.default_rng(0).choice(
        len(s1), min(N_JUDGE, len(s1)), replace=False))]

def judge_id(pairs):
    """What verdicts on these pairs record: judge, prompt, protocol, pairs."""
    return dict(model=JUDGE, revision=PINS[JUDGE], prompt_sha256=JUDGE_SHA,
                protocol=JUDGE_PROTOCOL, chunk_ids=pairs.chunk_id.tolist(),
                pairs_sha256=d2l.docs_hash(list(zip(
                    pairs.chunk_id, pairs.src_text + '\0' + pairs.out_text))))

def judged(part, pairs):
    """Whether a judge part holds verdicts on exactly these pairs."""
    return part is not None and all(part.get(k) == v
                                    for k, v in judge_id(pairs).items())

S1_PART = os.path.join(RERUN_DIR, ARTIFACTS['reph-s1'][1])
if CORPUS is not None and (TAR_BUILT or not RERUN & set(PARTS)):
    PAIRS = judge_pairs(CORPUS[2])  # the registered or just-built corpus
elif os.path.exists(S1_PART):  # S1 regenerated, the archive not yet built
    PAIRS = judge_pairs(pd.DataFrame(read_part('reph-s1')))
else:
    PAIRS = None
JUDGE_PART = None

def judge_claims(urls, pairs):
    """The judge's answer ('Yes', 'No', or None without a verdict) and the
    claim it names for each (source, rewrite) pair: chat completions with
    thinking on, greedy, at most JUDGE_MAX_TOKENS new tokens and no
    thinking budget. Server k judges pairs k, k + len(urls), ... one at a
    time, so a pair's reply does not depend on the others'."""
    def one(i, url):
        src, out = pairs[i]
        d = d2l._vllm_post(url, '/chat/completions', dict(
            model=JUDGE, temperature=0, seed=0, max_tokens=JUDGE_MAX_TOKENS,
            messages=[{'role': 'user', 'content': SYNTH_JUDGE_V2.format(
                src=src, out=out)}],
            chat_template_kwargs={'enable_thinking': True}), timeout=3600.0)
        c = d['choices'][0]
        text = (c['message'].get('content') or '').split('</think>')[-1]
        try:
            v = json.loads(re.findall(r'\{[^{}]*\}', text)[-1])
            assert v['answer'] in ('Yes', 'No')
        except (IndexError, ValueError, KeyError, TypeError, AssertionError):
            v = dict(answer=None, claim=text[-300:])
        return dict(answer=v['answer'], claim=str(v.get('claim') or ''),
                    finish=c['finish_reason'],
                    tokens=d['usage']['completion_tokens'])

    def serve(k):
        return [(i, one(i, urls[k])) for i in range(k, len(pairs),
                                                    len(urls))]

    with concurrent.futures.ThreadPoolExecutor(len(urls)) as ex:
        got = dict(r for rs in ex.map(serve, range(len(urls))) for r in rs)
    return pd.DataFrame([got[i] for i in range(len(pairs))])

if 'reph-judge' in RERUN:
    assert PAIRS is not None, 'the judge reads the S1 rewrites: reph-s1 first'
    servers, t0 = d2l.edu_label_servers(), time.time()
    try:  # one judge server per GPU of this run
        with concurrent.futures.ThreadPoolExecutor(len(servers)) as ex:
            urls = list(ex.map(lambda s: s.start(), servers))
        say(f'{len(urls)} judge servers ready in {time.time() - t0:.0f} s')
        t0 = time.time()
        got = judge_claims(urls, list(zip(PAIRS.src_text, PAIRS.out_text)))
    finally:
        for s in servers:
            s.stop()
    say(f'judged {len(PAIRS)} pairs in {time.time() - t0:.0f} s; reply '
        f'tokens median {got.tokens.median():.0f}, largest '
        f'{got.tokens.max()}; cut off {(got.finish == "length").sum()}, '
        f'without a verdict {got.answer.isna().sum()}')
    JUDGE_PART = dict(**judge_id(PAIRS), **{  # None for a missing answer
        k: json.loads(got[k].to_json(orient='values')) for k in (
            'answer', 'claim', 'finish', 'tokens')})
    d2l.lm_save_rerun(ARTIFACTS['reph-judge'][1],
                      lambda p: write_json(p, JUDGE_PART))
elif PAIRS is not None:  # a regeneration prefers its own newer file
    found = [('registered results', RESULTS and RESULTS['judge'])]
    path = os.path.join(RERUN_DIR, ARTIFACTS['reph-judge'][1])
    if os.path.exists(path):
        with open(path) as f:
            found.insert(len(found) if not RERUN else 0,
                         ('rerun file', json.load(f)))
    for where, part in found:
        if judged(part, PAIRS):
            JUDGE_PART = part
            break
        if part is not None:
            say(f'the verdicts of the {where} judged other pairs: ignored')
    assert RERUN or RESULTS is None or JUDGE_PART is RESULTS['judge'], (
        'the registered verdicts do not belong to the registered corpus')
if JUDGE_PART is None:
    say(f'judge verdicts: registered with {RES_KEY} (pending)')
else:
    V = PAIRS.assign(answer=JUDGE_PART['answer'], claim=JUDGE_PART['claim'],
                     tokens=JUDGE_PART['tokens']).reset_index(drop=True)
    ok = V.answer.notna().to_numpy()  # the judge gave a verdict
    assert ok.sum() >= len(V) // 2, 'most replies without a verdict'
    say(f'{JUDGE}, thinking, greedy, up to {JUDGE_MAX_TOKENS:,} new tokens '
        f'on {len(V)} S1 pairs: reply tokens median '
        f'{V.tokens.median():,.0f}, largest {V.tokens.max():,}; '
        f'{(~ok).sum()} replies reached the limit before a verdict and are '
        'left out')
    V = V[ok]
    says, lost = (V.answer == 'Yes').to_numpy(), (V.num_fidelity < 1
                                                  ).to_numpy()
    k, n = int(says.sum()), len(says)
    lo, hi = d2l.wilson_ci(k, n)
    say(f'the rewrite adds a claim in {k} of {n} ({k / n:.0%}, Wilson 95% '
        f'[{lo:.0%}, {hi:.0%}])')
    print(pd.crosstab(pd.Series(says, name='judge: adds a claim'),
                      pd.Series(lost, name='a number lost')).to_string())
    say(f'agreement with the number flags: {(says == lost).mean():.0%}')
    named = V[says & ~lost]
    say(f'claims the judge names where every number was kept '
        f'({len(named)} pairs; up to three):')
    for _, r in named.head(3).iterrows():
        say(f'  {r.chunk_id}:', textwrap.shorten(r.claim, 150))
```

评审需要那片空间。它的回复中位数约 2,800 个
词元，其中大多是推理，因此若推理预算只有一千，
多数会在论证中途被截断。即便给到 12,000 个词元，
60 条回复中仍有 4 条未出裁定便告终。它们被排除，
比率按其余 56 条计算。

按评审，56 对中 39 对的改写添加了主张：70%
，95% 区间从 57% 到 80%。许多被添加的
主张很小。一条改写称 CMS Web Guide 为
"一篇文章"，另一条说某事"多年来一直为人所知"。另
一些不小，例如一句关于美国支持叙利亚起义的话，以及
一句关于巴林的话。评审读得严格，且无人核验其裁定，因
此 70% 是"一位严格读者用一条提示所报告的比率"
，而非实测的错误率。按此读法，一个二十亿参数的改写
器被告知不得添加任何内容，大部分时候却添加了些什么。

评审与数字检查只在半数对上一致。25 对中每个
数字都保留，评审仍发现被添加的主张；3 对中一个
数字丢失，评审却找不出可反对之处。这并非矛盾。
数字检查问的是丢失了什么，评审问的是添加了
什么，而丢失的数字里包括"三十"这类无害的改写。
两种检查都不是真相。规模化的流水线会把廉价的
那一种跑在每一行，把昂贵的那一种跑在一个样本上，
并连同数据一起发布两种比率。

## 同等预算与如实记账
:label:`subsec_lm_synth_arms`

现在回答开篇的问题：改写文本对在其上训练的
模型做了什么？为此我们固定预算，只变动数据。
每次训练用相同的代理模型跑 $2^{24}$ 个词元，
五个臂以不同方式填满这些词元：

- **A**，重复的真实文本：S1 读八遍；
- **B**，S1 与其改写各读约四遍，即把 WRAP
  配方用于固定来源；
- **C**，仅 S1 的改写，读满整个预算（它们比
  S1 短，所以近九遍）；
- **D**，新鲜真实文本：池的 $2^{24}$ 词元读一遍，
  作为更多真实数据能带来什么的参照；
- **E**，S1 与另一切分 S2 的改写各读约四
  遍：新信息，但以改写形式。

每个池——包括 D 的——都由末尾带一个文本结束
词元的分块组成，因此所有臂看到的文本切法一致。

在任何训练之前，:numref:`subsec_lm_mix_temperature`
的重复数据定律限制了 B 相对 A 能增益多少。对读
$E$ 轮的 $U$ 个唯一词元，它计算

$$
D'(U, E) = U + U R^* \bigl(1 - e^{-(E - 1)/R^*}\bigr), \qquad R^* \approx 15.4,
$$

有效词元：前几轮重复几乎全额计入，此后的
计入越来越少。若改写除来源之外一无所教，B
就只值 A 的 $U$ 读八轮。若改写与新鲜文本
一样好，B 就值两个 $U$ 大小的来源各读四轮。于是

$$
D'(U, 8) \le D'_B \le D'(2U, 4).
$$
:eqlabel:`eq_lm_synth_bounds`

下界假设更多样的表面无害。上界说改写不会比
同尺寸的新文档更好，因为它不添加事实。两者
都用到 Muennighoff 及其同事在另一设定中
拟合的常数 :cite:`Muennighoff.Rush.Barak.ea.2023`，
因此它们是参考线，不是预测。

```{.python .input #synthetic-data-bounds}
%%tab pytorch
lo, hi = float(d2l.effective_tokens(1, 8)), 2 * float(
    d2l.effective_tokens(1, 4))
assert abs(lo - 6.62) < 0.01 and abs(hi - 7.45) < 0.01
say(f"D'(U, 8) = {lo:.3f} U <= D'_B <= D'(2U, 4) = {hi:.3f} U: B can gain "
    f'at most {hi / lo - 1:.1%} effective tokens over A')
if CORPUS is not None:
    m = CORPUS[1]
    u_s, u_r = (m[f'{NAMES["S1", k]}.bin']['n_tokens'] for k in ('src',
                                                                  'reph'))
    lo_m = float(d2l.effective_tokens(u_s, TOKENS / u_s))
    hi_m = float(d2l.effective_tokens(u_s, TOKENS / 2 / u_s)
                 + d2l.effective_tokens(u_r, TOKENS / 2 / u_r))
    say(f'measured: S1 {u_s:,} tokens, its rewrites {u_r:,}; in units of '
        f"S1: D'_A = {lo_m / u_s:.2f}, the upper bound for B "
        f'{hi_m / u_s:.2f} ({hi_m / lo_m - 1:.1%})')
```

$U$ 读八轮值 $6.62\,U$，上界为 $7.45\,U$，因此
B 相对 A 的有效词元至多增益 12.5%；按改写实测
尺寸——比 S1 短 8%——余量为 11.9%。这在损失上
是多大的差别？臂 D 提供一个刻度。它比 A 多约
五分之一的有效词元，B 的最好情形略过半。
每臂三个种子很可能分辨不了这么小的增益，我们
在训练前就说明，而非事后。同成本下让更小的来源
读得更频繁的设计，会给 B 留出大得多的余地，
练习 :exref:`ex_lm_synth-room` 给出计算。

### 五个臂
:label:`subsec_lm_synth_build`

各臂成为 `train_proxy_lm` 的输入：一个池及其
权重的字典。训练流按轮依次读取每个池的窗口，
每一轮都是全新排列 (:numref:`sec_lm_data_mixtures`)，
这正是定律所假定的读法。改写改变长度，因此
词元相等的臂在轮数上略有出入。表格为每个池
打印其唯一词元、每轮窗口数、实际读取的轮数
与有效词元。

```{.python .input #synthetic-data-arms-build}
%%tab pytorch
ARM_DESC = {'A': 'real S1, repeated', 'B': 'S1 + rewrites of S1',
            'C': 'rewrites of S1 only', 'D': 'fresh real text',
            'E': 'S1 + rewrites of S2'}
ROOT = CORPUS[0]
POOL = {n: d2l.load_pool(ROOT, n) for n in (
    'train_src_S1', 'train_reph_S1', 'train_reph_S2', 'val_reph')}
S1P, R1P, R2P = (POOL[n] for n in ('train_src_S1', 'train_reph_S1',
                                   'train_reph_S2'))

def chunked(docs, n):
    """The first n tokens of the documents' chunks, each chunk followed by
    its EOS, as in S1's pool and the rewrites' pools."""
    out, total = [], 0
    for _, ids in docs:
        for c in d2l.chunk_doc(ids, TOK, CHUNK_TOKENS):
            out.append(np.array(c + [EOS], dtype=np.uint16))
            total += len(c) + 1
            if total >= n:
                return np.concatenate(out)[:n]
    raise ValueError(f'fewer than {n} tokens in the pool')

FRESH_IDS = chunked(DOCS, TOKENS + 1)  # one epoch, EOS placed as in A-C, E
assert np.array_equal(FRESH_IDS[:len(S1P.ids)], S1P.ids)  # D starts with S1
FRESH = d2l.TokenPool(FRESH_IDS, dict(WEB.meta, n_tokens=TOKENS + 1))
ARM_POOLS = {'A': {'real': S1P}, 'B': {'real': S1P, 'reph': R1P},
             'C': {'reph': R1P}, 'D': {'real': FRESH},
             'E': {'real': S1P, 'reph': R2P}}
ARM_WEIGHTS = {a: {d: 1 / len(p) for d in p} for a, p in ARM_POOLS.items()}
cfg, rows, MAX_EPOCHS = PROXY_SMALL, [], {}
for a, pools in ARM_POOLS.items():
    s = d2l._ProxyStream(pools, ARM_WEIGHTS[a], TOKENS, cfg.seq_len,
                         cfg.batch, 0, None, max_epochs=10**6)
    assert s.steps * cfg.batch * cfg.seq_len == TOKENS  # equal budgets
    MAX_EPOCHS[a] = math.ceil(max(s.epochs.values()) - 1e-9)
    assert MAX_EPOCHS[a] <= 2 * EPOCHS, f'{a}: a pool is far too short'
    for d, P in pools.items():
        n = len(P.ids)
        rows.append(dict(arm=a, arm_is=ARM_DESC[a], pool=d,
                         unique_tokens=n, windows=s.windows[s.names.index(d)],
                         epochs=s.epochs[d],
                         effective=float(d2l.effective_tokens(n, s.epochs[
                             d]))))
ARM_BUILD = pd.DataFrame(rows)
steps = TOKENS // (cfg.batch * cfg.seq_len)
say(f'{TAG} {TOKENS:,} trained tokens per arm ({steps} steps of '
    f'{cfg.batch} x {cfg.seq_len}):')
print(ARM_BUILD.round(3).to_string(index=False))
assert abs(ARM_BUILD.epochs[0] - EPOCHS) < 0.01  # A reads S1 eight times
```

所有臂都在 16,777,216 个词元上训练。A 把 S1
恰好读八次，C 把较短的改写读 8.7 次，B 和 E
在四轮 S1 之余把改写读 4.4 次。按定律计，B 和 E
持有约 1550 万有效词元，而 A 为 1390 万。
这正是 :eqref:`eq_lm_synth_bounds` 的上界，因为
表格把改写当作新鲜文本来计。

每臂以三个数据顺序种子训练。配方取
自:numref:`sec_lm_data_mixtures` 的
峰值学习率与余弦调度，另有两处改动。模型是 810
万参数的更宽代理，其中 630 万在其嵌入表。预热
占步数的 10% 而非 2%，因为在该节选定的学习率
下，更宽的模型只预热五步时训练不够平稳。预热在任何
臂比较之前固定，五个臂共享它，练
习:exref:`ex_lm_synth-warmup` 测量它改
变了什么。每次训练在两组上以每字节比特评估：池的留
出真实文档，以及同样文档的改写，评测点设在训练的四
分之一、半、四分之三和末尾。常规构建读取已登记的各
次训练，并把臂 A 的头一百万词元重训一遍作为实时
核验；全部十五次训练（`D2L_RERUN=synth-arms`）
在单 GPU 上需十到十五分钟。

```{.python .input #synthetic-data-arms-run}
%%tab pytorch
with open(d2l.lm_artifact('lm-mix-runs-t1-v1')) as f:
    LR = json.load(f)['lr_choice']['chosen']
CFG = PROXY_SMALL._replace(lr=LR)
EVAL_SETS = {'real': VAL, 'reph': POOL['val_reph']}
BYTE_LEN = d2l.token_byte_lengths(TOK)
CONFIG = json.loads(json.dumps(dict(
    proxy=CFG._asdict(), tokens=TOKENS, U=U, val_U=VAL_U, seeds=SEEDS,
    eval_at=EVAL_AT, log_every=LOG_EVERY, weights=ARM_WEIGHTS,
    max_epochs=MAX_EPOCHS, lr_from='lm-mix-runs-t1-v1',
    fresh='chunks of the web pool, EOS per chunk')))
CORPUS_SHA = {k: v['sha256'] for k, v in CORPUS[1].items()}

def run_arm(arm, seed, **kw):
    return d2l.train_proxy_lm(
        ARM_POOLS[arm], ARM_WEIGHTS[arm], TOKENS, CFG, seed=seed,
        eval_sets=EVAL_SETS, log_every=LOG_EVERY,
        max_epochs=MAX_EPOCHS[arm], eval_at=EVAL_AT, byte_lengths=BYTE_LEN,
        **kw)

if 'synth-arms' in RERUN:
    assert judged(JUDGE_PART, judge_pairs(CORPUS[2])), (
        'the results hold the verdicts on this corpus: reph-judge first')
    assert COSMO_ROWS is not None
    runs, t0 = [], time.time()
    for arm in ARM_POOLS:
        for seed in SEEDS:
            out = run_arm(arm, seed)
            runs.append(dict(run_id=f'{arm}-s{seed}', arm=arm, seed=seed,
                             **out))
            say(f'{arm}-s{seed}: real {out["final"]["real"]["bpb"]:.4f}, '
                f'rephrased {out["final"]["reph"]["bpb"]:.4f} bits per '
                f'byte, {out["throughput"]:,.0f} tokens/s, '
                f'{(time.time() - t0) / 60:.1f} min in all')
    res = dict(schema='d2l-synth-results/1', tier=TIER, config=CONFIG,
               corpus=CORPUS_SHA, pools=dict(web=WEB.meta['sha256'],
                                             val=VAL.meta['sha256']),
               runs=runs, judge=JUDGE_PART, cosmopedia=COSMO_ROWS,
               environment=dict(torch=torch.__version__, device=(
                   torch.cuda.get_device_name() if torch.cuda.is_available()
                   else 'cpu')))
    d2l.lm_save_rerun(ARTIFACTS['synth-arms'][1],
                      lambda p: write_json(p, res))
RES_PATH = d2l.lm_artifact(RES_KEY, ARTIFACTS['synth-arms'][1]
                           if 'synth-arms' in RERUN else None)
with open(RES_PATH) as f:
    RESULTS = json.load(f)
assert RESULTS['config'] == CONFIG, 'the runs had another configuration'
assert RESULTS['corpus'] == CORPUS_SHA and RESULTS['pools'] == dict(
    web=WEB.meta['sha256'], val=VAL.meta['sha256'])
assert judged(RESULTS['judge'], judge_pairs(CORPUS[2]))
REC = {r['run_id']: r for r in RESULTS['runs']}
assert list(REC) == [f'{a}-s{s}' for a in ARM_POOLS for s in SEEDS]
if GPU and not RERUN:
    live = run_arm('A', 0, stop_tokens=LIVE_TOKENS)
    logged = {s: l for s, _, l, _ in REC['A-s0']['log']}
    diff = max(abs(l - logged[s]) for s, _, l, _ in live['log'])
    say(TAG, f'arm A, seed 0, steps {LOG_EVERY}-{live["log"][-1][0]}: '
        f'largest difference from the registered losses {diff:.4f} nats '
        '(bf16; tolerance 0.02)')
    assert diff <= 0.02
else:
    say('live check skipped:', 'no GPU' if not GPU else
        'this run regenerates')
```

### 真实与改写的验证
:label:`subsec_lm_synth_results`

实时核验与已登记的损失相差在
0.001nats 之内。两臂之间的差别，只有在三
个种子配对的差值同号、且其均值超过种子
合并标准差的两倍——由全部十五次训练以十
自由度估计——时才成立。否则我们写"在此
规模下未检测到差别"。下方图示为各臂的三
次运行及其均值，在两组验证集上，A 周
围画两倍标准差的带，第三面板给出 A、B、
D 的真实验证曲线与 A 各轮的边界。

```{.python .input #synthetic-data-arms-analysis}
%%tab pytorch
ARMS = list(ARM_POOLS)
BPB = {v: {a: np.array([REC[f'{a}-s{s}']['final'][v]['bpb'] for s in SEEDS])
           for a in ARMS} for v in EVAL_SETS}
SIGMA = {v: math.sqrt(np.mean([b[a].var(ddof=1) for a in ARMS]))
         for v, b in BPB.items()}  # pooled within-arm seed SD, 10 df

def verdict(x, y, v):
    """Seed-paired y - x on validation set v, and whether it is real."""
    d = BPB[v][y] - BPB[v][x]
    real = len(set(np.sign(d))) == 1 and abs(d.mean()) > 2 * SIGMA[v]
    return d, real

rows = []  # (x, y, validation set, claim, the sign of y - x it claims)
for x, y, v, claim, sign in (
        ('A', 'B', 'real', 'C3: B beats A', -1),
        ('C', 'B', 'real', 'C3b: B beats C', -1),
        ('B', 'E', 'real', 'C5: E beats B', -1),
        ('A', 'C', 'real', 'C4: C loses to A', 1),
        ('A', 'C', 'reph', 'C4: C wins on rewrites', -1)):
    d, real = verdict(x, y, v)
    rows.append(dict(claim=claim, difference=f'{y} - {x}', val=v,
                     diffs=np.round(d, 4).tolist(), mean=d.mean(),
                     real=real, holds=real and np.sign(d.mean()) == sign))
VERDICTS = pd.DataFrame(rows)
say(TAG, 'pooled seed SD of bits per byte: real '
    f'{SIGMA["real"]:.4f}, rephrased {SIGMA["reph"]:.4f} (10 df)')
print(VERDICTS.round(4).to_string(index=False))
for _, r in VERDICTS.iterrows():
    say(f'  {r.claim}: ' + ('holds' if r.holds else
                            'no difference detected at this scale'
                            if not r.real else 'the opposite holds'))
best = min(ARMS, key=lambda a: BPB['real'][a].mean())
say('lowest real-validation bits per byte: arm', best, '(D, fresh text, '
    'is the reference bound)' if best == 'D' else
    '(not D: a bug to look for, not a result)')
assert best == 'D' or RERUN, 'D is not best on real validation: a bug'
fig, axes = d2l.plt.subplots(1, 3, figsize=(11, 3))
for ax, v, name in zip(axes, EVAL_SETS, ('real validation',
                                         'rephrased validation')):
    m = [BPB[v][a].mean() for a in ARMS]
    d2l.plot_intervals(ARMS, {'mean': (m, m, m)}, 'arm',
                       f'{name}, bits per byte', axes=ax,
                       reference=BPB[v]['A'].mean(), marks={'seeds': (
                           '.', {'mean': (np.repeat(np.arange(len(ARMS)),
                                                    len(SEEDS)),
                                          np.concatenate([BPB[v][a] for a
                                                          in ARMS]))})})
    ax.axhspan(BPB[v]['A'].mean() - 2 * SIGMA[v],
               BPB[v]['A'].mean() + 2 * SIGMA[v], color='0.85', zorder=0)
curve = lambda a: np.mean([[e['domains']['real']['bpb'] for e in REC[
    f'{a}-s{s}']['evals']] for s in SEEDS], 0)
x = [e['tokens'] for e in REC['A-s0']['evals']]
d2l.plot(x, [curve(a) for a in 'ABD'], 'tokens',
         'real validation, bits per byte', legend=[
             f'{a}: {ARM_DESC[a]}' for a in 'ABD'], axes=axes[2])
per_step = CFG.batch * CFG.seq_len
for s in REC['A-s0']['epoch_starts']['real'][1:]:  # A's repeats begin
    axes[2].axvline(s * per_step, color='black', linestyle=':', linewidth=1)
fig.tight_layout()
ARM_TABLE = pd.DataFrame([dict(  # tokens in millions
    arm=a, unique_M=ARM_BUILD[ARM_BUILD.arm == a].unique_tokens.sum() / 1e6,
    effective_M=ARM_BUILD[ARM_BUILD.arm == a].effective.sum() / 1e6,
    real=BPB['real'][a].mean(), real_seeds=np.round(BPB['real'][a], 4)
    .tolist(), reph=BPB['reph'][a].mean(),
    reph_seeds=np.round(BPB['reph'][a], 4).tolist()) for a in ARMS])
say(TAG, 'bits per byte (mean and the three seeds; arms as above):')
print(ARM_TABLE.round(4).to_string(index=False))
```

种子彼此高度一致，两组上都约 0.007 每字节比特，
因此 0.014 以上的差别可以分辨。请先读第一面板。
在 T1 规模 (8.1M 参数代理，$2^{24}$ 词元) 下，
新鲜文本最好，这是必然的：臂 D 比 A 低约 0.03。
臂 B 并不比 A 低。均值差为 0.002，种子对其符号
看法不一：在此规模下未检测到差别。同一批分块
的改写没有可测量的增益。零结果正是上界所预示
的，但即便其最好情形——D 增益的一半出头——也
已接近三个种子所能分辨的边缘，我们并未看到它。

仅有改写则是另一回事。在 T1 规模 (8.1M 参数
代理，$2^{24}$ 词元) 下，臂 C 在真实验证上比 A
差约 0.07 每字节比特，在改写验证上却好约 0.06。
第二面板显示这一反转：在改写上每个臂都胜过 A，
读过改写的 (B、C 和 E) 胜过更多，C 首当其冲。
回想 :numref:`sec_environment-and-distribution-shift`：
在一个分布的样本上训练、在另一个分布上测试的
模型会遭遇分布偏移。在生成器的输出上训练，
会把训练分布推向生成器的分布：读过改写器
风格的模型觉得那种风格轻松，而没读过别者的
模型在网络上更差。若只在改写上评测，C 会是
表里最好的臂。这正是 WRAP 解释的后半生效：
与评测匹配的风格有助于评测，无论它对别的
文本如何。

混合修补了大部分损伤。在 T1 规模 (8.1M 参数代理，
$2^{24}$ 词元) 下，B 在真实验证上以约 0.06
胜过 C，每个种子都是。臂 E——以改写形式提供新信息——在
表中排在 B 之下，但差距小于阈值：在此规模下未检测到差别。

改写是否如 WRAP 所述？在 WRAP 测量的那种文本
上，是的。臂 B 在改写验证上获益——来源风格之外
的文本——以约 0.05 每字节比特胜过 A，多于新鲜
文本。WRAP 的困惑度结果同样报告在其 C4 来源之外
的文本上，即 Pile 的子集，而其自己的解释——
改写的风格更接近评测文本——正预言了这一模式。
在来源分布的留出文本上——WRAP 对此并无声称——
同一批分块的改写没有可测量的增益。在我们的规模
上本也所获甚微：上界允许多 12% 的有效词元，而
第三面板中 A 与 B 的曲线从第一次评测到最后
重合，D 则逐渐拉开。至于改写是否在比 FineWeb-Edu
更嘈杂的来源上帮助更大——WRAP 解释的前半——
这一比较并未检验。能推广到任何规模的是协议：
词元相等、两组验证集、预先固定的噪声阈值、以及
训练前算好的界。关于合成数据有助益的说法，
应当四者俱全。

## 递归训练与崩溃
:label:`subsec_lm_synth_collapse`

迄今，生成器在人类文本上训练，为同样读人类
文本的模型写数据。随着生成文本在网络上扩散
，未来的爬取会包含早期模型的输出，未来的
模型则从中学习。Shumailov 及其同
事 (2023) 追问这循环往复会发生什么
：每个模型都在前一个模型的输出上训练，并
把结果称为递归之咒。原始分布的稀有事件最先
消失，模型收敛到比其起点数据更狭窄的东西。

这一过程的最简模型是高斯。第 0 代是真实分布
$\mathcal{N}(\mu, \sigma^2)$。第 $t$ 代从第 $t-1$ 代
拟合的模型里抽 $n$ 个点，用最大似然估计其均值
$\hat\mu_t$ 与方差 $\hat\sigma_t^2$。*替换* 模式下
它只使用这 $n$ 个点；*累积* 模式下它使用至今
抽出的全部点。令 $q = (n - 1)/n$，两种模式给出

$$
\begin{aligned}
\textrm{replace:}\quad & \mathbb{E}[\hat\sigma_T^2] = q^T \sigma^2, \qquad \operatorname{Var}(\hat\mu_T) = \sigma^2 (1 - q^T),\\
\textrm{accumulate:}\quad & \operatorname{Var}(\hat\mu_T) \approx \frac{\sigma^2}{n} \sum_{t=1}^{T} \frac{1}{t^2} < \frac{\pi^2}{6}\,\frac{\sigma^2}{n}.
\end{aligned}
$$
:eqlabel:`eq_lm_synth_collapse`

推导分三步。第一步，$n$ 个点的最大似然方差偏低$q$ 倍，
$\mathbb{E}[\hat\sigma_t^2 \mid \hat\sigma_{t-1}^2] = q\, \hat\sigma_{t-1}^2$
，因子在
各代连乘。第二步，均值每代走一步随机步长，
$\hat\mu_t = \hat\mu_{t-1} + \hat\sigma_{t-1} z_t / \sqrt{n}$
，其中$z_t$ 为标准正态且与过去独立，因此其方差是各步长方
差之和，$\sum_{t=1}^{T} q^{t-1} \sigma^2 / n = \sigma^2 (1 - q^T)$
。第三步，累积模式下第
$t$ 代的 $n$ 个新点只占第 $t$代背后 $nt$ 个点的 $1/t$
，于是步长缩为$\hat\sigma_{t-1} z_t / (t \sqrt{n})$
；取 $\hat\sigma_{t-1} \approx \sigma$
，步长方差 $\sigma^2 / (n t^2)$ 之和有限。

两式描述两种命运。替换模式下，$n = 100$ 时拟合的
散布每代缩 1%，而均值游荡，因此多代之后模型是
围绕一个从原始分布随机取出的点的狭窄分布。
累积模式下，均值停留在首次拟合的误差之内，
散布则保持接近真实。下方模拟器按所述以最大
似然拟合。

```{.python .input #synthetic-data-collapse-def}
%%tab pytorch
#@save
def collapse_sim(n, generations, mode='replace', reps=1000, seed=0, mu=0.0,
                 sigma=1.0):
    """The Gaussian refit: generation 0 is N(mu, sigma^2); fit t (t >= 1)
    fits (mu, sigma^2) by maximum likelihood to the n points just sampled
    from fit t - 1 ('replace') or to all points sampled so far
    ('accumulate'). Returns, per generation 0..generations over reps
    repetitions, the mean of mu_t, its variance var_mu, the mean of
    sigma_t^2 and the Monte-Carlo standard errors se_var_mu, se_sigma2."""
    if mode not in ('replace', 'accumulate'):
        raise ValueError(f'unknown mode {mode!r}')
    rng = np.random.default_rng(seed)
    M, S = np.zeros((generations + 1, reps)), np.zeros((generations + 1,
                                                        reps))
    M[0], S[0] = mu, sigma**2
    total = np.zeros(reps), np.zeros(reps), 0  # sum, sum of squares, count
    for t in range(1, generations + 1):
        x = rng.normal(M[t - 1][:, None], np.sqrt(S[t - 1])[:, None],
                       (reps, n))
        s1, s2, k = x.sum(1), (x**2).sum(1), n
        if mode == 'accumulate':
            total = total[0] + s1, total[1] + s2, total[2] + n
            s1, s2, k = total
        M[t] = s1 / k
        S[t] = np.maximum(s2 / k - M[t]**2, 0)
    dev = M - M.mean(1, keepdims=True)
    var = (dev**2).mean(1) * reps / (reps - 1)
    m4 = (dev**4).mean(1)
    return dict(mean=M.mean(1), var_mu=var, mean_sigma2=S.mean(1),
                se_var_mu=np.sqrt(np.maximum(m4 - var**2, 0) / reps),
                se_sigma2=S.std(1, ddof=1) / math.sqrt(reps))
```

我们在 $n = 100$、20 代、1000 次重复上检验闭式，
然后转向文本。离散玩具取网络池的 200,000 个词，
在 20,000 个最常用词加上一个其余词的词元上拟合
二元模型。每一代从拟合模型采样一个同尺寸语料
并重新拟合：只在该语料上（替换），或至今全部
语料上（累积）。我们追踪拟合模型仍能发出的
词种，以及原始词种中最稀有十分之一的情况：
多少存活、占多少概率。

```{.python .input #synthetic-data-collapse}
%%tab pytorch
n, T, reps = 100, 20, 1000
SIM = {mode: d2l.collapse_sim(n, T, mode, reps, seed=0)
       for mode in ('replace', 'accumulate')}
q, t = (n - 1) / n, np.arange(T + 1)
r, acc = SIM['replace'], SIM['accumulate']
z_s = abs(r['mean_sigma2'][T] - q**T) / r['se_sigma2'][T]
z_m = abs(r['var_mu'][T] - (1 - q**T)) / r['se_var_mu'][T]
partial = np.r_[0, np.cumsum(1 / np.arange(1, T + 1)**2)] / n
bound = math.pi**2 / 6 / n
assert z_s < 3 and z_m < 3
assert acc['var_mu'][T] < bound + 3 * acc['se_var_mu'][T]
say(f'replace, T = {T}: E[sigma^2] {r["mean_sigma2"][T]:.4f} (closed form '
    f'q^T = {q**T:.4f}, {z_s:.1f} SE), Var(mu) {r["var_mu"][T]:.4f} '
    f'(1 - q^T = {1 - q**T:.4f}, {z_m:.1f} SE)')
say(f'accumulate, T = {T}: E[sigma^2] {acc["mean_sigma2"][T]:.4f}, '
    f'Var(mu) {acc["var_mu"][T]:.5f} (sum of 1/t^2 over n: '
    f'{partial[T]:.5f}; the bound pi^2 / (6n) = {bound:.5f})')

def corpus_words(n_words):
    words = []
    for _, ids in DOCS:
        words += d2l.shingles(TOK.decode(ids), 1)
        if len(words) >= n_words:
            return words[:n_words]

WORDS = corpus_words(200_000)
counts = collections.Counter(WORDS)
VOCAB = {w: i for i, (w, _) in enumerate(counts.most_common(20_000))}
V = len(VOCAB) + 1  # the last id is <unk>
seq0 = np.array([VOCAB.get(w, V - 1) for w in WORDS])
freq0 = np.bincount(seq0, minlength=V)[:V - 1]
TAIL = np.argsort(freq0, kind='stable')[:len(freq0) // 10]  # rarest 10%

def bigram_counts(seq):
    return sparse.csr_matrix((np.ones(len(seq) - 1), (seq[:-1], seq[1:])),
                             shape=(V, V))

def sample_bigram(C, uni, size, rng, length=200):
    """size words from the bigram counts C: chains of length words, each
    started from the unigram counts uni (also used after a dead end)."""
    C = C.tocsr()
    cum, start = np.cumsum(C.data), np.r_[0.0, np.cumsum(C.data)][C.indptr]
    rows = np.asarray(C.sum(1)).ravel()
    p_uni = uni / uni.sum()
    w = rng.choice(V, size // length, p=p_uni)
    out = [w]
    for _ in range(length - 1):
        dead = rows[w] == 0
        j = np.searchsorted(cum, start[w[~dead]] + rng.random(
            (~dead).sum()) * rows[w[~dead]], side='right')
        w = w.copy()
        w[~dead] = C.indices[j]
        w[dead] = rng.choice(V, dead.sum(), p=p_uni)
        out.append(w)
    return np.stack(out, 1).ravel()

TOY = {}
for mode in ('replace', 'accumulate'):
    rng, seq = np.random.default_rng(0), seq0
    C, uni = bigram_counts(seq0), np.bincount(seq0, minlength=V).astype(float)
    stats = []
    for g in range(11):  # the model fitted at generation g
        stats.append(dict(generation=g, types=int((uni[:-1] > 0).sum()),
                          tail_alive=(uni[TAIL] > 0).mean(),
                          tail_mass=uni[TAIL].sum() / uni.sum()))
        seq = sample_bigram(C, uni, len(seq0), rng)
        c, u = bigram_counts(seq), np.bincount(seq, minlength=V)
        C, uni = (c, u.astype(float)) if mode == 'replace' else (C + c,
                                                                 uni + u)
    TOY[mode] = pd.DataFrame(stats)
say(f'bigram toy: {len(WORDS):,} words, {V - 1:,} types plus <unk>; the '
    f'rarest 10% ({len(TAIL):,} types) hold '
    f'{np.isin(seq0, TAIL).mean():.2%} of the words. Per generation: types '
    'the model can still emit, the share of the rarest types still among '
    'them, and their probability mass:')
print(pd.concat({m: d.set_index('generation') for m, d in TOY.items()},
                axis=1).iloc[[0, 1, 2, 5, 10]].round(5).to_string())
fig, axes = d2l.plt.subplots(1, 2, figsize=(10, 3.6))
g = t[1:]  # the fitted generations (Var(mu) is 0 at generation 0)
d2l.plot(g, [r['mean_sigma2'][1:], q**g, acc['mean_sigma2'][1:],
             r['var_mu'][1:], 1 - q**g, acc['var_mu'][1:]], 'generation',
         'variance', fmts=('C0-', 'C0:', 'C1-', 'C2-', 'C2:', 'C3-'),
         yscale='log', axes=axes[0])
axes[0].axhline(bound, color='black', linestyle='--', linewidth=0.8)
axes[0].legend([r'$E[\hat\sigma^2]$, replace', '$q^t$',
                r'$E[\hat\sigma^2]$, accumulate', r'Var$(\hat\mu)$, replace',
                '$1 - q^t$', r'Var$(\hat\mu)$, accumulate',
                r'$\pi^2 / (6n)$'], loc='upper center', ncol=3, fontsize=8,
               bbox_to_anchor=(0.5, -0.22))
d2l.plot(TOY['replace'].generation, [TOY[m].types for m in TOY],
         'generation', 'word types the model emits', legend=list(TOY),
         axes=axes[1])
fig.tight_layout()
```

闭式成立。替换 20 代后，拟合方差的均值为 0.80，
对照 $q^{20} = 0.82$；均值的方差为 0.17，对照 0.18，
两者都在两个蒙特卡洛标准误之内。累积模式下
均值的方差为 0.0157，低于界
$\pi^2/(6n) \approx 0.0164$，拟合方差保持 0.99。

二元模型丢失词。替换模式下它能发出 20,000 个词种中
的 16,001 个，一代之后；十代之后为 10,238；二
十代之后为 7,655；累积模式下全部 20,000 个词
种都保留。最稀有的十分之一是恰好出现一次的 2,000 个词
，占 200,000 的 1%。只见过一面的词，在同尺寸重
采样的语料中平均出现约一次，以约$e^{-1}$ 的概率一次
也不出现。未被抽中的词种计数为零，重新拟合的模型再也无法发
出它。一代之后的存活率 62%，接近
$1 - e^{-1} \approx 0.63$；十代之后这些词只剩 17%
。奇特的是，它们的总概率并不缩减：保持在 1% 附近，因为存
活者继承了丢失者的计数。尾部是逐个词种丢失，而非份额渐落。

这个玩具在既定协议下展示了一种机制：每代只
学前一个模型的输出，既无新数据也无过滤。
真实流水线保留真实数据，如同累积，并过滤其
生成物。Gerstgrasser 及其同
事(2024) 为线性模型证明，累积数据使
测试误差有界，无论经过多少代，并在语言模
型实验中得到同样结果。因此崩溃不是对整个领
域的预言。它是对一种实践的预言——一遍一
遍用生成数据替换真实数据——无人应当追随。

## 许可与披露
:label:`subsec_lm_synth_rights`

谁有权在生成文本上训练？这个问题有两个半边。改写并不卸下
其来源的许可。我们对 FineWeb-Edu 的改写仍是
ODC-By 之下的 FineWeb-Edu 文本，并且，
如 FineWeb-Edu 卡片所述，还受
CommonCrawl 使用条款约束。生成器也有自己的条款。
Qwen3.5-2B 以 Apache-2.0 发布，对其输出不加
任何条件，因此我们的语料携带来源的署名与生成器的名称。其他
许可确实设定条件。Llama 3 许可即为例：它要求借助
Llama 输出训练的模型在其名称开头带"Llama"；
Nemotron-CC-v2 的卡片则警示，在其上训练的模
型可能受撰写其部分内容的 Qwen 与 DeepSeek
模型条款的约束。托管模型又添一份文件。正
如:numref:`sec_lm_api` 所发现的，权重许可可以允许在输
出上训练，而运行它们的服务条款却禁止，因此在 API 模
型写下第一个训练样例之前，两样都要读。这些陈述描述许可，不
构成法律意见；模型输出的法律地位在多个司法辖区尚无定论。

实践规则是把日后回答问题所需的一切记
录下来。清单阶段 `rephrase`保
存生成器及其版本、提示的哈希、采
样设置与种子、每个集的文档与分块、标记
与丢弃及其原因，以及输入与输出文本的
哈希。数据集卡片用一行写明合成占比。

```{.python .input #synthetic-data-manifest}
%%tab pytorch
_, meta, rows = CORPUS
MAN = d2l.CorpusManifest(TAR_KEY)
read = {c['doc_id'] for v in SPLITS.values() for c in v}  # source documents
MAN.add_source('fineweb-edu', 'hf://datasets/HuggingFaceFW/fineweb-edu/'
               'sample/10BT', revision=WEB.meta['revision'],
               license='odc-by', n_docs=len(read),
               bytes=sum(meta[f'{NAMES[s, "src"]}.bin']['n_bytes_nfc']
                         for s in SPLITS))
kept = rows[rows.kept]
fl = flags(kept)
gen = json.loads(rows[list(GEN_ID)].iloc[0].to_json())  # as recorded
assert all((rows[k] == v).all() for k, v in gen.items())  # one generation
MAN.add_stage(
    'rephrase', dict(generator=f'{gen["model_id"]}@{gen["model_revision"]}',
                     **{k: gen[k] for k in GEN_ID if k not in (
                         'model_id', 'model_revision')},
                     splits={s: dict(documents=N_DOCS[s],
                                     chunks=len(SPLITS[s])) for s in SPLITS},
                     flags={k: int(fl[k].sum()) for k in fl},
                     flag_thresholds=FLAGS, drop_len_ratio=LEN_RATIO,
                     order='length'),
    n_in=len(rows), n_out=len(kept),
    drops={k: int((rows['drop'] == k).sum()) for k in ('length',
                                                        'len_ratio')},
    in_hash=d2l.docs_hash(list(zip(rows.chunk_id, rows.src_text))),
    out_hash=d2l.docs_hash(list(zip(kept.chunk_id, kept.out_text))),
    impl='d2l.rephrase_docs', tokens_out=sum(
        meta[f'{NAMES[s, "reph"]}.bin']['n_tokens'] for s in SPLITS))
print(json.dumps(MAN.stages[-1], indent=1, sort_keys=True))
synth = sum(m['n_tokens'] for m in meta.values() if m['kind'] == 'reph')
share = synth / sum(m['n_tokens'] for m in meta.values())
print(MAN.to_card())  # a Markdown table: printed unwrapped
say(f'Contains synthetic text: {share:.0%} of its tokens were written by '
  f'{REPHRASER} from the FineWeb-Edu sources above.')
```

归档的词元中 48% 由模型撰写，即三个集与来源
并置的改写。卡片带上这个数字，让在数据上训练的人
人都知道。同样的检查将在
:numref:`sec_lm_instruction_data` 回归：
那里模型为后训练撰写指令与回答，生成文本成为主料
而非补充。对预训练而言，在我们的规模上有一个问题仍
然敞开：更强的改写器，或一种增添结构而非修饰的风
格，能否把臂 B 在真实文本上的零结果变成增益。

## 小结

语言模型可以改写既有文档，也可以从种子写新文档，
两种文本如今都以整批爬取的规模进入预训练。改写
必须受检。廉价的字符串度量能抓住丢失的数字与
近似复制。一个严格的评审模型能发现它们漏掉的
被添加的主张，按其读法，二十亿参数模型约 70%
的改写添加了主张。两种检查看到不同的失败：
丢失与添加。在同一温度下，把提示按格式与受众
做条件约束，把不同的 4-gram 从约 0.76 提到 0.995。
在 T1 规模 (8.1M 参数代理，$2^{24}$ 词元) 下，
改写与其自身来源混合，在真实文本上没有可测量
的改变——在重复数据定律允许的 12% 之内——并在
改写文本上有所助益。仅有改写让模型在改写上更好、
在真实文本上更差，因此关于合成数据的说法需要
两组验证集。每代只在前一模型的输出上训练会丢失
方差与稀有词，而累积真实数据可以防止它。生成
文本的权利同时跟随其来源与生成器。

## 练习

1. **两条被标记的改写。** 一条改写的复制率为 0.95、数字
   保真度为 1.0；另一条复制率为 0.05、数字保真度为 0.5。
    1. 它们中有哪条是好的训练数据？决定之前你会
       检查什么？
    1. 写一条改写：开篇分块复制率低于
       0.3、数字保真度为 1.0，却仍然出错。本节的
       哪种检查能抓住它？
   :exlabel:`ex_lm_synth-flags`

1. [code] **语料信守其承诺。** 仅用已登记的
   归档，检查：没有改写含有思考标签；每一行
   其 `finish` 为 `length` 或长度比落在
   $[0.5, 1.5]$ 之外的都被标记为丢弃、且不在
   词元文件中；词元文件解码为保留的文本。这些
   性质中哪一项会被聊天模板的改动最先破坏？
   :exlabel:`ex_lm_synth-corpus`

1. **改写的预算。** 一个 $N_g$ 参数的生成器把 $L$ 个
   词元的分块改写成约 $L$ 个词元，一个 $N_s$ 参数的
   学生在改写上训练。
    1. 计算生成的正向 FLOPs（提示的预填充与
       回复的解码，各约每词元 $2N_g$）以及改写
       一次训练的 FLOPs（约每词元 $6N_s$）。两种
       成本在 $N_g / N_s$ 为何值时相等？
    1. 对本节评估该比值（Qwen3.5-2B，其语言模型约
       19 亿参数，以及 810 万参数的代理），以及
       一个 17 亿参数的生成器为训练数轮、80 亿
       参数的学生写数据的情况。
    1. 解码受内存带宽而非算术限制
       (:numref:`sec_kv-cache`)。这让 FLOPs 成为
       生成在 GPU 时间上的成本低估还是高估？
   :exlabel:`ex_lm_synth-budget`

1. **替换崩溃有多快。** 在每代 $n$ 个点的
   替换模式下：
    1. 证明 $\log \hat\sigma_t^2$ 是一个步长均值
       为负的随机游走，并由此推出：对每个
       $\epsilon > 0$，当 $T \to \infty$ 时
       $P(\hat\sigma_T^2 < \epsilon \sigma^2) \to 1$。
    1. 求出 $n = 100$ 时使
       $\mathbb{E}[\hat\sigma_T^2] = \sigma^2/2$ 的代数，
       并与模拟中 $\hat\sigma_T^2$ 的中位数比较
       （扩展 `collapse_sim` 使其返回中位数），两者为何不同？
    1. 证明 $\operatorname{Var}(\hat\mu_T) \to \sigma^2$。
       极限模型是什么？它对原始分布
       了解多少？
   :exlabel:`ex_lm_synth-collapse-rate`

1. [code] **温度与多样性。** 在温度 0.3、0.7 与
   1.0 下以百科风格改写 60 条实时分块。运行前，
   预测改写之间不同的 4-gram、它们之间的近重复
   率与数字保真度会如何移动。三者都实测。是否
   一种温度能在不降低保真度的同时提高多样性？
   其增益与 :numref:`subsec_lm_synth_seeds` 的
   提示条件约束相比如何？
   :exlabel:`ex_lm_synth-temperature`

1. [code] **遗漏。** 评审只问改写是否添加主张。
   写第二条提示，问改写是否遗漏了来源的一个
   事实，在同样的 60 对上运行，并与数字检查
   以及第一次裁定列表对照。是遗漏还是添加
   能解释更多的丢失数字？
   :exlabel:`ex_lm_synth-omissions`

1. [code] **更强的改写器。** 用 `Qwen/Qwen3.5-4B` 而非
   Qwen3.5-2B 改写 S1，保持提示、采样与过滤器。
   运行前，预测复制率、数字保真度以及臂 B 与
   A 之间的差别是否会改变。然后实测保真度统计，
   并用三个种子在新改写上训练臂 B。按本节规则
   与原来的 B 比较，并说明这里的零结果意味着
   什么。
   :exlabel:`ex_lm_synth-stronger`

1. [code] **增益的余地。** 本节的臂 B 相对 A 有效
   词元至多增益 11.9%。保持 $2^{24}$ 词元的预算，
   但让 A 把 $U = 2^{19}$ 词元的来源读 32 次，
   B 把该来源及其改写各读 16 次。
    1. 对这一设计计算 :eqref:`eq_lm_synth_bounds`
       的两边。B 多出多少余地？
    1. 在此规模下各以三个种子运行 A、B、D，并在
       两组验证集上应用本节规则。运行前预测它会
       分辨出哪些差别。
    1. 更小的来源读得更频繁，也让 A 付出更多。两种
       设计中哪种更好地回答了开篇的问题，为什么？
   :exlabel:`ex_lm_synth-room`

1. [code] **预热与种子离散度。** 各臂预热占其步数的
   10%；:numref:`sec_lm_data_mixtures` 的代理预热
   占 2%。以同样的峰值学习率、两种预热各三个
   种子训练臂 A，比较最终真实验证每字节比特的
   标准差。画出前 40 步的训练损失。差别来自
   哪里？在两种预热下，两臂之间多小的差别是
   本节规则所能分辨的？
   :exlabel:`ex_lm_synth-warmup`

1. [code] **新数据对抗崩溃。** 扩展 `collapse_sim`，使每代
   $n$ 个点中 $\phi$ 比例从真实分布抽取、其余从
   前一代拟合抽取，替换模式。先由模拟、再由
   期望方差的递推，找出使 $\mathbb{E}[\hat\sigma_T^2]$ 对所有
   $T$ 都保持在 $0.9\,\sigma^2$ 之上的最小 $\phi$。对
   二元玩具做同样的事，找出最稀有十分之一词种
   停止消失的比例。两个比例是否相近，应当相近
   吗？
   :exlabel:`ex_lm_synth-fresh`

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning·§20.5]{.kicker}

合成与改写数据<br>**改写·检查·种子生成·同等预算·崩溃·许可**
:::
:::

::: {.slide title="一个 2B 模型几秒改写一页。训练用一百万段？"}
[问题]{.kicker}

| 来源 (FineWeb-Edu) | 改写 (Qwen3.5-2B) |
|---|---|
| ……饭前饭后约 30 分钟…… | ……每餐前后约三十分钟…… |
| 50 名患者中有 48 名报告口腔疼痛缓解。 | 口腔疼痛缓解的报告记录于 50 名患者中的 48 名。 |

- 每个事实都保住，数字保真度却为 0.67："30" 成了"三十"。
- 同一提示采样九次：不足一半的 4-gram 各不相同。

::: {.d2l-note .warn}
流利不等于忠实，许多样本不等于许多文档。
:::
:::

::: {.slide title="看完这份幻灯片你能"}
[目标]{.kicker}

- 搭建改写流水线：切分、提示、生成、过滤；
- 廉价地检查改写（复制率、数字、长度），并用评审模型；
- 在同等词元下比较训练数据，并预先界定增益上限；
- 用高斯重拟合推导模型崩溃；
- 说明谁有权在生成文本上训练。

**贯穿示例：** FineWeb-Edu 分块（S1、S2：各 $2^{21}$ 词元），
Qwen3.5-2B 作改写器，$2^{24}$ 词元上训练的 8.1M 参数代理。
:::

::: {.slide title="合成位于混合之后、切分之前"}
[位置]{.kicker}

::: {.cols .vc}
::: {.col}
| 步骤 | 章节 |
|---|---|
| 取文本 | 从网络爬取中提取文档 |
| 选文本 | 质量过滤 |
| | 去重与去污染 |
| 混文本 | 数据混合 |
| | **合成与改写数据** |
| 切文本 | 大规模分词器 |
:::

::: {.col .narrow}
- **本节：** 以生成与改写的文档作为预训练数据。
- **跳过：** 模型撰写的后训练数据。
:::
:::
:::

::: {.slide title="改写改变形式；生成可以改变内容"}
[四类]{.kicker}

| 类型 | 添加 | 示例 |
|---|---|---|
| 从种子生成 | 来自生成器记忆的新内容 | Cosmopedia, phi-1 |
| 改写文档 | 形式，而非事实 | WRAP, Nemotron-CC, FinePhrase |
| 示范样本 | 指令遵循 | 后训练集 |
| 标签 | 可供训练的信号 | 教育等级 |

::: {.d2l-note}
在同等成本下以生成数据对留出数据
的效果评判它，永远不以流利度评判。
:::
:::

::: {.slide title="改写已达整批爬取规模"}
[改写语料]{.kicker}

| 语料 | 生成器 | 生成词元 | 许可 |
|---|---|---|---|
| Nemotron-CC-v2 (改写, 问答) | Mistral-NeMo-12B, Qwen3-30B-A3B | 约 2.5T | NVIDIA Data Agreement |
| FinePhrase (改写 FineWeb-Edu) | SmolLM2-1.7B-Instruct | 486B | ODC-By |
| Cosmopedia (种子生成) | Mixtral-8x7B-Instruct | 25B | Apache-2.0 |

- WRAP：在 C4 上预训练约 3× 更快；同等算力下困惑度低 10% 以上。
- FinePhrase：约 1B 参数以上的生成器并无增益。
:::

::: {.slide title="四个步骤、两条丢弃规则、两个标记"}
[流水线]{.kicker}

切分（≤ 400 词元，句末）→ 提示 → 生成 → 过滤

| 规则 | 效果 |
|---|---|
| 回复词元耗尽 | 丢弃 |
| 长度比落在 $[0.5, 1.5]$ 之外 | 丢弃 |
| 复制率 > 0.8（5-gram Jaccard）| 标记，保留 |
| 一个数字字符串丢失 | 标记，保留 |

::: {.d2l-note}
提示："保留每一个事实、名称和数字；不添加任何内容。"关闭思考的聊天
模板；任何回复中的 `think` 都使断言失败。
:::
:::

::: {.slide title="风格决定长度：对话耗尽词元"}
[实时改写，每种风格 60 个分块，一次采样运行]{.kicker}

| | 百科 | 问答 |
|---|---|---|
| 保留 | 59 | 34 |
| 耗尽 512 词元 | 0 | 16 |
| 长度比越界 | 1 | 10 |
| 每个数字都保留 | 63% | 50% |
| 平均复制率 | 0.53 | 0.47 |

实时计数在其他硬件上会略有移动。已登记语料，
14,305 个分块：13,809 条保留，约
70% 保留全部数字，同样字符数下词元少 9%。
:::

::: {.slide title="检查：这些改写哪条是好数据？"}
[检查]{.kicker}

改写 1：复制率 0.95，数字保真度 1.0。<br>
改写 2：复制率 0.05，数字保真度 0.5。

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** 就数字而言两者皆非。第一
条几乎是复制，别无增益；第二条与来源毫无
措辞共享，丢失了一半数字——或只是把它们
改写成文字。标记提出问题，阅读给出答案。
:::
:::
:::

::: {.slide title="严格的 27B 评审在 70% 的改写中发现被添加的主张"}
[评审]{.kicker}

Qwen3.8-27B (4-bit)，开启思考，不设思考预算，12,000 个新词元；
回复中位数约 2,800 词元；60 条中给出 56 条裁定。

| | 数字丢失 | 每个数字都保留 |
|---|---|---|
| 评审：添加主张 | 14 | 25 |
| 评审：无添加主张 | 3 | 14 |

56 对中 39 对添加主张（95% 区间
57% 至 80%）；与数字检查的一致率：50%。

::: {.d2l-note}
数字检查看到丢失，评审看到添加。两者都跑。无人核验裁定：70% 是一位
严格读者的比率。
:::
:::

::: {.slide title="同一温度下，格式与受众提高多样性"}
[种子生成]{.kicker}

一个种子的九个输出，温度 0.7，各截到 70 词：

| 提示 | 不同的 4-gram | 平均 5-gram Jaccard |
|---|---|---|
| 改写，同一提示 | 0.44 | 0.19 |
| "就主题写一篇" | 0.76 | 0.05 |
| 3 种格式 × 3 种受众 | 0.995 | 0.00 |

::: {.d2l-note .warn}
多样性在于形式而非真实：儿童
版把疼痛从口腔移到了胃部。
:::
:::

::: {.slide title="五个臂以不同方式填满同样的 2²⁴ 词元"}
[同等预算]{.kicker}

| 臂 | 数据 | 轮数 |
|---|---|---|
| A | 真实 S1 | 8 |
| B | S1 + S1 的改写 | 4 + 4.4 |
| C | S1 的改写 | 8.7 |
| D | 新鲜真实文本 | 1 |
| E | S1 + S2 的改写 | 4 + 4.4 |

每臂三个数据顺序种子；在真实与改
写验证文本上以每字节比特评估。
:::

::: {.slide title="重复数据定律把 B 的增益封顶在 12.5%"}
[训练前的界]{.kicker}

$U$ 个唯一词元读 $E$ 次的有效词元：

$$D'(U, E) = U + U R^* \bigl(1 - e^{-(E-1)/R^*}\bigr), \quad R^* \approx 15.4$$

$$D'(U, 8) \le D'_B \le D'(2U, 4)$$

- 下界：改写无所教。上界：改写与新鲜文本一样好。
- $6.62\,U \le D'_B \le 7.45\,U$；按改写实测尺寸，11.9%。
:::

::: {.slide title="检查：臂 B 相对 A 应增益多少？"}
[检查]{.kicker}

新鲜文本 (D) 比 A 多约 21% 的有效词元，
低约 0.03 每字节比特。种子噪声：
$2\sigma \approx 0.014$。你对 B 作何预期？

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** 至多是 D 增益的一半出头，
接近三个种子所能分辨的边缘；零结果很可能。实
测：$+0.002$，种子对其符号看法不一。
:::
:::
:::

::: {.slide title="仅有改写：改写上胜，网络上败"}
[T1 规模结果：8.1M 参数，2²⁴ 词元]{.kicker}

每字节比特；臂 A，然后各臂相对 A 的差：

| 臂 | 真实验证 | 改写验证 |
|---|---|---|
| A 真实 S1，反复 | 1.92 | 1.80 |
| B + S1 的改写 | 0.00 | −0.05 |
| C 仅改写 | **+0.07** | **−0.06** |
| D 新鲜真实文本 | −0.03 | −0.03 |
| E + S2 的改写 | −0.01 | −0.05 |

已分辨：$2\sigma \approx 0.014$，三个种子同号。B − A 与
E − B：未检测到差别。B − C 在真实上：−0.06。
:::

::: {.slide title="在生成器的输出上训练会移动分布"}
[解读结果]{.kicker}

- 读过改写器风格的模型觉得那种风格轻松。
- 只在改写上评测会让 C 成为最好的臂。
- B 在改写文本上获益（−0.05），在真实文本上无所获；WRAP 亦然，
  其增益测于来源之外的文本。
- 这正是 WRAP 的"风格与评测匹配"所预言的模式。

::: {.d2l-note}
报告：词元相等、两组验证集、预先
固定的噪声阈值、训练前算好的界。
:::
:::

::: {.slide title="用样本替换数据使方差几何式缩减"}
[高斯重拟合]{.kicker}

第 $t$ 代从第 $t-1$ 代拟合中抽 $n$ 个点；最大似然；$q = (n-1)/n$。

| | 替换 | 累积 |
|---|---|---|
| $\mathbb{E}[\hat\sigma_T^2]$ | $q^T\sigma^2$ | $\approx \sigma^2$ |
| $\operatorname{Var}(\hat\mu_T)$ | $\sigma^2(1 - q^T)$ | $< \frac{\pi^2}{6}\frac{\sigma^2}{n}$ |
| $n = 100$, $T = 20$, 模拟 | 0.80 与 0.17 | 0.99 与 0.0157 |

::: {.d2l-note}
替换：围绕一个随机点的狭窄分布。累积
：均值的步长以 $1/t$ 缩减。
:::
:::

::: {.slide title="二元模型逐个词种丢失其稀有词"}
[离散玩具：200,000 词，20,000 词种]{.kicker}

| 代数 | 词种（替换）| 最稀有 10% 存活 | 其概率质量 | 词种（累积）|
|---|---|---|---|---|
| 0 | 20,000 | 100% | 1.0% | 20,000 |
| 1 | 16,001 | 62% | 1.0% | 20,000 |
| 5 | 10,238 | 27% | 1.0% | 20,000 |
| 10 | 7,655 | 17% | 1.1% | 20,000 |

::: {.d2l-note}
最稀有的词只出现一次；单例以约 $e^{-1}$ 的概率在重采样中落空，
计数为 0 的词种再不复返。
:::
:::

::: {.slide title="检查：多少代使方差减半？"}
[检查]{.kicker}

替换模式，$n = 100$。多少代之后
$\mathbb{E}[\hat\sigma_T^2] = \sigma^2/2$？

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** $q^T = 1/2$，故 $T = \ln 2 / \ln(100/99) \approx 69$。
每步缓慢，结局必然：$\hat\sigma_T^2 \to 0$ 几乎必然。
:::
:::
:::

::: {.slide title="权利同时跟随来源与生成器"}
[许可与披露]{.kicker}

- 来源：改写保留来源的许可（FineWeb-Edu：ODC-By，外加
  Common Crawl 的条款）。
- 生成器：Qwen3.5 为 Apache-2.0；Llama 3 的许可要求在
  借助其输出训练的模型名称中带 "Llama"。
- 托管模型：读权重许可与服务条款。
- 记录生成器、版本、提示哈希、种子、丢弃；写明合成
  占比（此处 48%）。

描述性陈述，不构成法律意见。
:::

::: {.slide title="回顾"}
[回顾]{.kicker}

- 廉价检查：70% 的改写保留全部数字；"thirty" 计为丢失。
- 严格的 27B 评审：70% 的改写添加主张；与数字一致率 50%。
- 同一温度下的提示条件约束：不同的 4-gram 0.76 → 0.995。
- 在 T1 规模：B = A 在噪声之内（界 12.5%）；C 在真实上差 0.07，
  在改写上好 0.06。
- 替换崩溃（$q^T$），累积保持有界；稀有词最先消失。

**下一讲：** 在大规模上把文本切成词元。
:::
