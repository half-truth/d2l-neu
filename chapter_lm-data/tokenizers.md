# 大规模分词器
:label:`sec_lm_tokenizers`

<!-- For maintainers. Plan: docs/llm/language_models_part_plan.md, "3.6
Tokenizers at Scale"; blueprint docs/llm/blueprints/ch03_data.md, section
3.6. The reference tokenizer and the shard format (tab_lm_tok_shard_format)
are one-way doors that the next chapter reads; chapter spec part 1.6 is
normative. Rights: Belebele (CC BY-SA 4.0) is downloaded from its pinned
commit and never re-hosted; the slice and the shards are FineWeb-2 and
FineWeb-Edu text (ODC-By). Every sentence that quotes a small-LM or
extension result says that it is at T1 scale. Extension recipe: author
ruling R4 (2026-11-20); open for the author: the body-rate rule (the
largest rate at which the control stays within 1% of its start) was chosen
after the probe's grid. fig_lm_unigram_viterbi waits for its generator. -->

本分中的每个模型都通过分词器读取文本，而迄今为止我们
一直把分词器当作给定之物。:numref:`sec_text-sequence` 构建了一个，
字节级 BPE，并顺带注意到它对语言的处理并不平等：
GPT-2 的分词器在一个希腊单词上花约七个词元，而一个英语
单词只需一个。这看起来像是老分词器的一个怪癖。其实不止于此，
因为语言模型以词元计算一切。一种需要三倍词元才能表示同样文本的语言，
训练和服务就要付出三倍算力，并只能塞进三分之一的
上下文窗口。下面，同样的段落以十种语言通过四个已发布的分词器，
在除最新者之外的所有分词器下，
段落的印地语版本所需的词元是英语版本的数倍。


回顾该分词器的工作方式。字节级 BPE 从 256 个字节值出发，
使任何字符串都能被编码，并不断把出现频率最高的相邻符号对
合并为新符号，直到词表填满 :cite:`Sennrich.Haddow.Birch.2015,Radford.Wu.Child.ea.2019`。
一个正则表达式先把文本切成单词、数字和标点，
使任何合并都不跨越这些边界，而 `<|endoftext|>` 等少数特殊词元
保留在合并之外。
而 `endoftext` 等少数特殊词元保留在合并之外。
:numref:`subsec_fertility-digits-glitch` 测量了这一切对
不同文字系统和数字的影响。

本节要回答模型构建者在首次训练前必须回答的四个问题。
「合并是构建词表的唯一方式吗？」并非如此：
单语模型给每个片段赋予概率，并以此最大化概率来切分文本。
「分词器所训练的文本对各语言有何影响？」
「词表应该多大？」答案是一个算力问题，有简短的推导。
「能否在训练后改变已训练模型的词表？」
在末尾，我们将冻结本分其余部分所使用的分词器，
并写下下一章训练所用的词元文件。
分词器是语言模型中唯一一个模型一旦在其上训练
就难以廉价更换的组件，
因此这些选择值得比通常更多的斟酌。

```{.python .input #tokenizers-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #tokenizers-extras}
%%tab pytorch
import collections
import copy
import gzip
import hashlib
import itertools
import json
import os
import shutil
import tempfile
import textwrap
import time
import unicodedata
import warnings
import pandas as pd
import regex
import sentencepiece as spm
import tiktoken
import transformers
from scipy.interpolate import PchipInterpolator
from torch.utils.checkpoint import checkpoint
```

本节的大部分在 CPU 上运行。两个实验需要 GPU：六个比较分词器的小语言模型，
以及八次扩展已发布模型词表的运行。
常规构建读取它们已注册的结果，
核对它们与本次构建的分词器、文本和
配置相符，并重做其中一部分。两者都很小，
属于本章所称的 T1 规模，下方的单元格会打印其含义。

```{.python .input #tokenizers-config}
%%tab pytorch
LANGS = ('eng_Latn', 'deu_Latn', 'rus_Cyrl', 'arb_Arab', 'hin_Deva',
         'cmn_Hani', 'jpn_Jpan', 'tha_Thai', 'swh_Latn', 'kor_Hang')
BELEBELE = {l: 'zho_Hans' if l == 'cmn_Hani' else l for l in LANGS}
V_SMALL = 16_384            # the small tokenizers' vocabulary
ALPHAS = (1.0, 0.3, 0.0)     # language weighting of tokenizer text
TOK_PROXY = d2l.ProxyCfg(num_hiddens=256, num_heads=4, num_blks=4,
                         seq_len=512, vocab_size=V_SMALL)
SEEDS, LOG_EVERY, LIVE_TOKENS = (0, 1), 4, 2**19
LM_EPOCHS = 1.0              # passes of each small LM over its 45 MB
EXT_MODEL, N_NEW = 'Qwen/Qwen3-0.6B-Base', 4_096
EXT_TRAIN = dict(embed_steps=50, embed_lr=3e-3, lr=1e-5, warmup=10,
                 steps=150, batch=8, micro_batch=4, seq_len=1024,
                 eval_at=(0, 25, 50, 100, 150), seeds=(0, 1),
                 loss_chunk=1024, final_lr_frac=0.1, curve_docs=100,
                 pool_tokens=2**22)
N_TOK_DOCS, R2_VOCAB = 80_000, 32_768  # the reference tokenizer
ARTIFACTS = {  # name: (registered key, file a regeneration writes)
    'tok-lm': ('lm-data-tok-results-v1', 'tok-lm.json'),
    'tok-extend': ('lm-data-tok-results-v1', 'tok-extend.json')}
RERUN = d2l.lm_rerun(ARTIFACTS)
GPU = torch.cuda.is_available()
assert GPU or not RERUN, 'the regenerations train on a GPU'
assert GPU or not os.environ.get('CUDA_VISIBLE_DEVICES'), (
    'a GPU slot without CUDA: the small CPU path must not be captured')
SMALL = not GPU  # the CPU path: step-0 diagnostics on fewer texts
DEVICE = d2l.try_gpu()
N_EXT = (dict(hindi=8, passages=24, english=8, contexts=4, ctx_len=256)
         if SMALL else dict(hindi=500, passages=488, english=200,
                            contexts=200, ctx_len=1024))
RERUN_DIR = os.path.join('..', 'data', 'lm', 'rerun')

def say(*args, sep=' '):
    """print, each line wrapped to the page's 100 columns."""
    print('\n'.join(l if len(l) <= 100 else textwrap.fill(
        l, 100, subsequent_indent='    ', break_long_words=False,
        break_on_hyphens=False) for l in sep.join(map(str, args)).split('\n')))

with torch.device('meta'):
    N_PARAMS = d2l.num_params(d2l._proxy_model(TOK_PROXY))
TIER_LM = f'{N_PARAMS / 1e6:.1f}M-parameter LMs, one epoch over 45 MB'
TIER_EXT = (f'{EXT_MODEL.split("/")[1]}, {EXT_TRAIN["steps"]} steps of '
            f'{EXT_TRAIN["batch"]} x {EXT_TRAIN["seq_len"]:,} tokens')
TIER = f'at T1 scale ({TIER_LM}; {TIER_EXT})'  # registered with the runs
TIER_LM, TIER_EXT = (f'at T1 scale ({t})' for t in (TIER_LM, TIER_EXT))
say(f'small-LM comparison and extension {TIER.replace(" scale", "")}')
say(f'GPU={GPU}, SMALL={SMALL}, regenerating:',
    ', '.join(sorted(RERUN)) or 'none')
```

这些平行段落来自 Belebele 阅读理解基准（CC BY-SA 4.0），
从固定的提交下载，从不重新托管。十种语言切片是九种语言的
FineWeb-2 文本与英语的 FineWeb-Edu 文本 :cite:`Penedo.Kydlicek.BenAllal.ea.2024`，
两者均为 ODC-By：每种语言约 4.5 MB 训练文本并留出十分之一，
外加扩展实验的 30,500 篇印地语文档。
参考分词器及其分片由 `tools/build_r2_shards.py` 一次性构建；
本 notebook 读取并核对它们。
两个 GPU 实验的结果都在一个已注册文件中，`lm-data-tok-results-v1`。


```{.python .input #tokenizers-data-hub}
%%tab pytorch
#@save
d2l.DATA_HUB['belebele-eng_Latn'] = (  # FLORES passages, CC BY-SA 4.0
    'https://huggingface.co/datasets/facebook/belebele/resolve/'
    '7899cdfa4e1e0d733fd77c848e2c273cb1d32be2/data/eng_Latn.jsonl',
    '39c6796587fef3057a50ff60ecfa3d99c65ada99')
d2l.DATA_HUB['belebele-deu_Latn'] = (
    'https://huggingface.co/datasets/facebook/belebele/resolve/'
    '7899cdfa4e1e0d733fd77c848e2c273cb1d32be2/data/deu_Latn.jsonl',
    '2492011aa4718237cfaf71256150acb453184401')
d2l.DATA_HUB['belebele-rus_Cyrl'] = (
    'https://huggingface.co/datasets/facebook/belebele/resolve/'
    '7899cdfa4e1e0d733fd77c848e2c273cb1d32be2/data/rus_Cyrl.jsonl',
    '9c17bbd2594ec9ea831ad887587a4a401f80c48d')
d2l.DATA_HUB['belebele-arb_Arab'] = (
    'https://huggingface.co/datasets/facebook/belebele/resolve/'
    '7899cdfa4e1e0d733fd77c848e2c273cb1d32be2/data/arb_Arab.jsonl',
    'd409a6fda63a97566583558886f0414c8edd152a')
d2l.DATA_HUB['belebele-hin_Deva'] = (
    'https://huggingface.co/datasets/facebook/belebele/resolve/'
    '7899cdfa4e1e0d733fd77c848e2c273cb1d32be2/data/hin_Deva.jsonl',
    'e7017e822412dd49ef24f24419bc3e2e45175285')
d2l.DATA_HUB['belebele-zho_Hans'] = (
    'https://huggingface.co/datasets/facebook/belebele/resolve/'
    '7899cdfa4e1e0d733fd77c848e2c273cb1d32be2/data/zho_Hans.jsonl',
    'f7da1fed3c0c6d7e43a324bf8739231f2b346b6e')
d2l.DATA_HUB['belebele-jpn_Jpan'] = (
    'https://huggingface.co/datasets/facebook/belebele/resolve/'
    '7899cdfa4e1e0d733fd77c848e2c273cb1d32be2/data/jpn_Jpan.jsonl',
    '2a3755b2eaea864e066f4414c3f64e0a53cca41a')
d2l.DATA_HUB['belebele-tha_Thai'] = (
    'https://huggingface.co/datasets/facebook/belebele/resolve/'
    '7899cdfa4e1e0d733fd77c848e2c273cb1d32be2/data/tha_Thai.jsonl',
    '4aae5d586fe29db59bf12bfcbc9b75e816ca4380')
d2l.DATA_HUB['belebele-swh_Latn'] = (
    'https://huggingface.co/datasets/facebook/belebele/resolve/'
    '7899cdfa4e1e0d733fd77c848e2c273cb1d32be2/data/swh_Latn.jsonl',
    '1c327092d52031a5d7dfffe5b7419e0f2f584bc8')
d2l.DATA_HUB['belebele-kor_Hang'] = (
    'https://huggingface.co/datasets/facebook/belebele/resolve/'
    '7899cdfa4e1e0d733fd77c848e2c273cb1d32be2/data/kor_Hang.jsonl',
    '17fa36b78cef39784d497a7cf40caf678e83c955')
d2l.DATA_HUB['lm-data-fw2-slice-v1'] = (  # FineWeb-2, FineWeb-Edu: ODC-By
    d2l.LM_DATA_URL + 'lm-data-fw2-slice-v1.tar',
    '80ddb29c077df2fa73fb85f45197e32459ba4f56')
d2l.DATA_HUB['lm-r2-tokenizer-v1'] = (  # the reference tokenizer
    d2l.LM_DATA_URL + 'lm-r2-tokenizer-v1.json',
    '4e8dbe43379e205000c68cbec6798278761a38cd')
d2l.DATA_HUB['lm-fwedu-val-v1'] = (  # FineWeb-Edu validation shard: ODC-By
    d2l.LM_DATA_URL + 'lm-fwedu-val-v1.tar',
    '2675d35e9e0fb6a8e5b287c3928f5c014a8a34ab')
d2l.DATA_HUB['lm-fwedu-shards-100m-v1'] = (  # train-00000: ODC-By
    d2l.LM_DATA_URL + 'lm-fwedu-shards-100m-v1.tar',
    '66992765074d705d749c304b54f06fe5586f0c0f')
d2l.DATA_HUB['lm-fwedu-manifest-4b-v1'] = (  # 40 shards under fwedu-r2-v1/
    d2l.LM_DATA_URL + 'lm-fwedu-manifest-4b-v1.json',
    '2d97947273a7df83f494ad20bbb561bfbd2b336c')
d2l.DATA_HUB['lm-data-tok-results-v1'] = (  # small LMs and extension runs
    d2l.LM_DATA_URL + 'lm-data-tok-results-v1.json',
    'b0eb51e54b42e5273dc9b17ba416f9f998531548')

SLICE_KEY, RES_KEY = 'lm-data-fw2-slice-v1', 'lm-data-tok-results-v1'
R2_KEYS = ('lm-r2-tokenizer-v1', 'lm-fwedu-val-v1',
           'lm-fwedu-shards-100m-v1', 'lm-fwedu-manifest-4b-v1')
for name, keys in (('this section', (SLICE_KEY, RES_KEY) + R2_KEYS),
                   ('upstream', ('lm-mix-runs-t1-v1',))):
    say(f'{name}: registered', ', '.join(
        k for k in keys if k in d2l.DATA_HUB) or 'none', '| pending:',
        ', '.join(k for k in keys if k not in d2l.DATA_HUB) or 'none')

def open_tar(key):
    """The folder of a registered tar, extracted afresh whenever the
    registered sha1 differs from the one stamped at the last extraction."""
    path = d2l.download_keyed(key)
    root = os.path.join(os.path.dirname(path), 'files')
    stamp, old = os.path.join(root, '.sha1'), None
    if os.path.exists(stamp):
        with open(stamp) as f:
            old = f.read()
    if old != d2l.DATA_HUB[key][1]:
        shutil.rmtree(root, ignore_errors=True)
        os.makedirs(root)
        d2l.extract(path, root)
        with open(stamp, 'w') as f:
            f.write(d2l.DATA_HUB[key][1])
    return root

def write_json(path, obj):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, sort_keys=True, ensure_ascii=False)

ROOT = open_tar(SLICE_KEY)
SLICE = pd.read_parquet(os.path.join(ROOT, 'slice.parquet'))
HINDI = pd.read_parquet(os.path.join(ROOT, 'hindi.parquet'))
with open(os.path.join(ROOT, 'meta.json')) as f:
    SLICE_META = json.load(f)
TRAIN, HELD = ({l: SLICE[(SLICE.lang == l) & (SLICE.part == p)].text.tolist()
                for l in LANGS} for p in ('train', 'heldout'))
assert all(t == unicodedata.normalize('NFC', t) for t in SLICE.text)
RESULTS = None  # the registered results of both regenerations
if RES_KEY in d2l.DATA_HUB:
    with open(d2l.lm_artifact(RES_KEY), encoding='utf-8') as f:
        RESULTS = json.load(f)
assert RESULTS is not None or RERUN in (set(), set(ARTIFACTS)), (
    'the first generation makes both parts in one run (D2L_RERUN=1); a '
    'single part reads the other one from the registered results')
print(pd.DataFrame({
    'train docs': {l: len(TRAIN[l]) for l in LANGS},
    'train MB': {l: sum(len(t.encode()) for t in TRAIN[l]) / 1e6
                 for l in LANGS},
    'held-out docs': {l: len(HELD[l]) for l in LANGS}}).round(2))
print('Hindi extension documents:', HINDI.part.value_counts().to_dict())
```

:numref:`subsec_fertility-digits-glitch` 把分词器的*丰度*
定义为每词词元数。跨语言而言，词是糟糕的单位：泰语和
中文在词之间不留空格，而德语复合词是一个
单词。平行文本让我们无需依赖它们。Petrov 等人（2023）
把一种语言的*分词溢价*定义为
其版本的若干段落所需词元数除以
英语版本所需词元数。段落说的是同一件事，
所以溢价为 2 意味着同样内容需要两倍的算力和两倍的上下文。
`fertility_table` 还报告每词元字节数和
多字节字符中单字节词元的占比。
这样的词元意味着分词器完全没有该字符的片段，只能逐字节拼写。

```{.python .input #tokenizers-fertility-def}
%%tab pytorch
#@save
def fertility_table(encoders, parallel, ref='eng_Latn'):
    """Per encoder and language: passages, UTF-8 bytes, tokens, bytes per
    token, tokens per passage, the share of byte-fallback tokens and the
    premium, the tokens a language needs over the tokens ref needs for
    translations of the same passages. encoders maps a name to encode(str)
    -> ids, or to (encode, fallback_ids); parallel maps a language to its
    passages, aligned across languages."""
    rows = []
    for name, enc in encoders.items():
        enc, fallback = enc if isinstance(enc, tuple) else (enc, ())
        fallback = set(fallback)
        for lang, passages in parallel.items():
            ids = [enc(p) for p in passages]
            n = sum(map(len, ids))
            n_bytes = sum(len(p.encode('utf-8')) for p in passages)
            rows.append(dict(
                encoder=name, lang=lang, passages=len(passages),
                bytes=n_bytes, tokens=n, bytes_per_token=n_bytes / n,
                tokens_per_passage=n / len(passages),
                fallback_share=sum(i in fallback for x in ids for i in x)
                / n))
    df = pd.DataFrame(rows)
    ref_tokens = df[df.lang == ref].set_index('encoder').tokens
    df['premium'] = df.tokens / df.encoder.map(ref_tokens)
    return df
```

我们比较四个已发布的分词器：GPT-2 的（2019）与 `o200k_base`
（OpenAI 2024 年的分词器），都通过 `tiktoken` 使用；
以及 Qwen3 与 Qwen3.5 分词器——本书本分所使用的模型族，
从固定版本加载。文本是 Belebele 在十种语言中各 488 个不同段落。
（Belebele 把简体中文称为 `zho_Hans`；
FineWeb-2 称之为 `cmn_Hani`。）

```{.python .input #tokenizers-opening}
%%tab pytorch
def belebele(lang):
    """The distinct passages of a Belebele language by link (a passage's
    link is the same in every language)."""
    with open(d2l.download_keyed('belebele-' + BELEBELE[lang]),
              encoding='utf-8') as f:
        return {r['link']: r['flores_passage'] for r in map(json.loads, f)}

def hf_tokenizer(model_id):
    return transformers.AutoTokenizer.from_pretrained(
        model_id, revision=d2l.HF_REVISIONS[model_id])

def encoder(tok):
    """(encode, fallback ids) of any tokenizer the section uses; special
    strings in a text stay text."""
    if hasattr(tok, 'encode_as_ids'):  # SentencePiece
        return tok.encode, d2l._fallback_ids(tok)
    return (lambda s: d2l._doc_token_ids(tok, [s])[0],
            d2l._fallback_ids(tok))

by_link = {lang: belebele(lang) for lang in LANGS}
LINKS = sorted(by_link['eng_Latn'])
assert all(sorted(p) == LINKS for p in by_link.values())
BELE = {lang: [p[k] for k in LINKS] for lang, p in by_link.items()}
RELEASED = {'GPT-2': tiktoken.get_encoding('gpt2'),
            'o200k_base': tiktoken.get_encoding('o200k_base'),
            'Qwen3': hf_tokenizer('Qwen/Qwen3-0.6B-Base'),
            'Qwen3.5': hf_tokenizer('Qwen/Qwen3.5-0.8B-Base')}
FERT = d2l.fertility_table({k: encoder(t) for k, t in RELEASED.items()},
                           BELE)
say(f'{len(LINKS)} passages per language')
say(FERT.pivot(index='lang', columns='encoder', values='premium')
    .loc[list(LANGS)].round(2))
say(FERT.pivot(index='lang', columns='encoder', values='bytes_per_token')
    .loc[list(LANGS)].round(2))
say(FERT.pivot(index='lang', columns='encoder', values='fallback_share')
    .loc[list(LANGS)].round(3))
PREM = FERT.set_index(['encoder', 'lang']).premium
# C1: English-centred tokenizers charge non-Latin scripts several times
assert min(PREM['GPT-2', l] for l in ('hin_Deva', 'tha_Thai')) > 3
assert PREM['Qwen3.5', 'hin_Deva'] < PREM['Qwen3', 'hin_Deva']
say(f"Hindi premium: Qwen3 {PREM['Qwen3', 'hin_Deva']:.1f}, "
    f"Qwen3.5 {PREM['Qwen3.5', 'hin_Deva']:.1f}")
```

GPT-2 的分词器对印地语需要超过英语七倍的词元，对泰语需要九倍，
其印地语词元中几乎有一半是孤立的字节。
Qwen3 的分词器大了三倍，把泰语降到 2.6，
但印地语仍是 4.5，且四分之一的印地语词元仍是
字符的片段。Qwen3.5 的分词器再次把印地语溢价减半至 2.0。
注意，Qwen3.5 每个印地语词元读取的*更多*字节（6.1）
甚至超过每个英语词元（4.8），却仍需要两倍的词元。
原因在于编码：
天城文一个字符在 UTF-8 中占三个字节而拉丁字母只占一个，
所以段落的印地语版本字节长度约为英语的 2.6 倍，每份溢价的一部分属于 UTF-8 本身，
没有分词器能在没有多字节片段的情况下消除它。

## 单语模型
:label:`subsec_lm_tok_unigram`

BPE 通过一系列决策构建词表：合并
最高频的符号对，然后次高频的，依此类推。编码时按决策产生的顺序
回放这些决策，所以一个词的切分
就是合并顺序的产物。从来没有比较过同一单词的两种切分，
问哪一种更好。Kudo（2018）的*单语模型*恰好问的就是这个。
它给词表中的每个片段 $x$ 一个概率 $p(x)$，
把切分中的片段视为
独立抽样，并偏好概率最大的切分。训练
选取词表和概率使语料可能出现。

让我们把它说精确。单词 $w$ 的一个切分 $\mathbf{s} = (x_1, \ldots, x_k)$
的概率为 $P(\mathbf{s}) = \prod_{m=1}^k p(x_m)$，
单词的概率为 $P(w) = \sum_{\mathbf{s}} P(\mathbf{s})$，
对所有切分求和。切分数可以是指数级的，
但它们有简单的结构。把单词的字符写在位置 $0$ 到 $n$，
每当子串 $w_{i:j}$ 是一个片段时
从 $i$ 到 $j$ 连一条边。这就是单词的*格*。从 $0$ 到 $n$
的每条路径都是一个切分，其概率是边上
概率的乘积。对单词 *sports*（写作 `▁sports`，带 SentencePiece
的词首标记），训练词表的格
包含路径 `▁s|port|s` 和 `▁sp|ort|s` 等。

格上对所有路径求和可由动态规划计算。前向和 $f_j$ 收集
从 $0$ 到 $j$ 的每条路径的概率，
后向和 $g_i$ 收集从 $i$ 到 $n$ 的每条路径的概率：

$$
f_0 = 1, \quad f_j = \sum_{i < j} f_i\, p(w_{i:j}), \qquad
g_n = 1, \quad g_i = \sum_{j > i} p(w_{i:j})\, g_j,
$$

其中 $w_{i:j}$ 不是片段时该项为 0。于是 $P(w) = f_n$，
且 $w$ 的一个切分使用边 $i \to j$ 的概率
是穿过它的所有路径的占比，$f_i\, p(w_{i:j})\, g_j / P(w)$。

训练最大化语料的对数似然，其中单词 $w$ 出现
$c_w$ 次，即 $\sum_w c_w \log P(w)$。切分是隐变量，
因此我们用期望最大化。E 步计算片段 $x$ 被使用的期望次数
$N_x$，
对每个单词中每条标记为 $x$ 的边求和边缘概率。M 步选取新概率，
在 $\sum_x p(x) = 1$ 约束下最大化 $\sum_x N_x \log p(x)$。
带拉格朗日乘子 $\lambda$，令
$\sum_x N_x \log p(x) - \lambda (\sum_x p(x) - 1)$ 的导数为零
得 $N_x / p(x) = \lambda$，所以概率就是期望计数，
归一化：

$$
N_x = \sum_w c_w \sum_{(i, j):\, w_{i:j} = x}
\frac{f_i\, p(w_{i:j})\, g_j}{P(w)},
\qquad
p_{\textrm{new}}(x) = \frac{N_x}{\sum_y N_y}.
$$
:eqlabel:`eq_lm_tok_em`

换言之，每个片段分到的是它被使用的概率，
对所有语料可能的切分方式的平均。每轮 EM 都不会降低似然；
练习要求你证明这一点。

另外三个操作补全该模型。*Viterbi 切分*把
前向递归中的求和换成最大值并记住哪条边胜出，
其耗时正比于单词长度乘最长片段；
这就是 `d2l.viterbi_segment`。*剪枝*
缩减词表，而单纯的 EM 从不这样做。训练从
所有字符和 100,000 个最高频子串出发，
运行两轮 EM，然后移除移除代价最小的片段：
一个片段的损失是 Viterbi 切分使用它的频率
乘以没有它时其最优切分概率下降的幅度。
每轮保留 80% 直到达到目标大小，
并保留每个单字使每个单词仍可切分，
这就是 `d2l.UnigramTokenizer` 的流程。最后，由于模型是概率性的，
它可以*采样*切分，按与 $P(\mathbf{s})^{\beta}$ 成正比的概率
抽取 $\mathbf{s}$
：在 $p(x)^{\beta}$ 上运行前向递归，然后从 $n$ 向后抽取边。
$\beta = 0$ 时所有切分等概率，而 $\beta \to \infty$ 时
抽样成为 Viterbi 路径。Kudo 在每次读取句子时
用一份新抽样训练翻译模型，
使模型看到每个单词的多种切分而
不依赖其中任何一种。他称之为*子词正则化*。
（代码把 $\beta$ 称作 `alpha`，即 Kudo 的叫法。）

<!-- Figure pending (write step CODE REQUEST): ![The segmentation lattice of one word: positions are nodes, pieces are edges labelled with their log-probabilities, and the Viterbi path is highlighted.](../img/mdl-lm-data-unigram-viterbi.svg) :label:`fig_lm_unigram_viterbi`, generated by tools/gen_mdl_lm_data_figures.py; the prose describes the lattice in words until it exists. -->

```{.python .input #tokenizers-viterbi-def}
%%tab pytorch
#@save
def _unigram_lattice(s, logp, max_len):
    """Edges (i, j, piece) of the segmentation lattice of s, by start i:
    s[i:j] is a piece of logp."""
    return [(i, j, s[i:j]) for i in range(len(s))
            for j in range(i + 1, min(len(s), i + max_len) + 1)
            if s[i:j] in logp]

#@save
def _unigram_fb(s, logp, max_len):
    """log P(s), summed over all segmentations of s, and each piece's
    posterior expected count in s (forward-backward on the lattice)."""
    n, edges = len(s), _unigram_lattice(s, logp, max_len)
    fwd, bwd = [-math.inf] * (n + 1), [-math.inf] * (n + 1)
    fwd[0] = bwd[n] = 0.0
    for i, j, x in edges:  # by start: fwd[i] is complete when read
        fwd[j] = d2l._logaddexp(fwd[j], fwd[i] + logp[x])
    for i, j, x in reversed(edges):  # by start, descending
        bwd[i] = d2l._logaddexp(bwd[i], logp[x] + bwd[j])
    counts = collections.Counter()
    for i, j, x in edges:
        counts[x] += math.exp(fwd[i] + logp[x] + bwd[j] - fwd[n])
    return fwd[n], counts

#@save
def viterbi_segment(text, logp, max_len, *, unk=None):
    """The most probable segmentation of text into pieces of logp (piece
    -> log-probability) of at most max_len characters; ties go to fewer
    pieces. With unk, a character that is no piece is a piece of
    log-probability unk (SentencePiece's rule for unknown characters)."""
    n = len(text)
    best, back = [(-math.inf, 0)] * (n + 1), [0] * (n + 1)
    best[0] = (0.0, 0)  # (log-probability, minus the number of pieces)
    for j in range(1, n + 1):
        for i in range(max(0, j - max_len), j):
            lp = logp.get(text[i:j], unk if j == i + 1 else None)
            if lp is not None and best[i][0] > -math.inf:
                cand = (best[i][0] + lp, best[i][1] - 1)
                if cand > best[j]:
                    best[j], back[j] = cand, i
    if best[n][0] == -math.inf:
        raise ValueError(f'no segmentation of {text!r}')
    out, j = [], n
    while j > 0:
        out.append(text[back[j]:j])
        j = back[j]
    return out[::-1]

#@save
def _unigram_sample(s, logp, max_len, alpha, rng):
    """A segmentation of s drawn with probability proportional to
    P(segmentation)^alpha: forward filtering, then backward sampling."""
    fwd, into = [-math.inf] * (len(s) + 1), collections.defaultdict(list)
    fwd[0] = 0.0
    for i, j, x in _unigram_lattice(s, logp, max_len):
        fwd[j] = d2l._logaddexp(fwd[j], fwd[i] + alpha * logp[x])
        into[j].append((i, x))
    out, j = [], len(s)
    while j > 0:
        w = np.array([fwd[i] + alpha * logp[x] for i, x in into[j]])
        p = np.exp(w - w.max())
        i, x = into[j][rng.choice(len(w), p=p / p.sum())]
        out.append(x)
        j = i
    return out[::-1]

#@save
class UnigramTokenizer:
    """A unigram language model over pieces (Kudo 2018), trained by EM
    with pruning: seed the vocabulary with every character and the
    seed_size most frequent substrings (scored by count times length),
    then alternate em_iters EM steps with keeping prune_frac of the pieces
    until vocab_size remain. Words are split at whitespace and marked by a
    leading U+2581, as SentencePiece marks them."""
    def __init__(self, vocab_size, seed_size=100_000, em_iters=2,
                 prune_frac=0.8, max_piece_len=12):
        self.vocab_size, self.seed_size = vocab_size, seed_size
        self.em_iters, self.prune_frac = em_iters, prune_frac
        self.max_len, self.pieces, self.history = max_piece_len, {}, []

    @staticmethod
    def _words(sentences):
        return collections.Counter('▁' + w for s in sentences
                                   for w in s.split())

    def _em_step(self, words, logp):
        """E: expected piece counts under logp; M: probabilities
        proportional to them. Returns the new log-probabilities and the
        corpus log-likelihood under the old ones."""
        counts, loglik = collections.Counter(), 0.0
        for w, c in words.items():
            logz, cw = d2l._unigram_fb(w, logp, self.max_len)
            loglik += c * logz
            for x, v in cw.items():
                counts[x] += c * v
        for x in logp:  # a character stays a piece, however rare
            if len(x) == 1 and counts[x] <= 0:
                counts[x] = 1e-6
        log_total = math.log(sum(counts.values()))
        return ({x: math.log(counts[x]) - log_total for x in logp
                 if counts[x] > 0}, loglik)

    def _prune(self, words, logp, keep):
        """The keep pieces whose removal costs the most likelihood: a
        piece's loss is its count in the Viterbi segmentations times what
        its log-probability gains over the best segmentation of its own
        string without it. Characters are always kept."""
        freq = collections.Counter()
        for w, c in words.items():
            for x in d2l.viterbi_segment(w, logp, self.max_len):
                freq[x] += c
        loss, others = {}, dict(logp)
        for x, lp in logp.items():
            if len(x) > 1:
                del others[x]
                alt = d2l.viterbi_segment(x, others, self.max_len)
                loss[x] = freq[x] * (lp - sum(others[a] for a in alt))
                others[x] = lp
        chars = [x for x in logp if len(x) == 1]
        ranked = sorted(loss, key=lambda x: (-loss[x], x))
        kept = set(chars) | set(ranked[:max(keep - len(chars), 0)])
        return {x: lp for x, lp in logp.items() if x in kept}

    def train(self, sentences):
        words = self._words(sentences)
        subs, chars = collections.Counter(), collections.Counter()
        for w, c in words.items():
            for i in range(len(w)):
                chars[w[i]] += c
                for j in range(i + 2, min(len(w), i + self.max_len) + 1):
                    subs[w[i:j]] += c
        seed = sorted(subs, key=lambda x: (-subs[x] * len(x), x))
        seed = {x: subs[x] * len(x) for x in seed[:self.seed_size]}
        seed.update(chars)
        total = sum(seed.values())
        logp = {x: math.log(v / total) for x, v in seed.items()}
        while True:
            for _ in range(self.em_iters):
                logp, loglik = self._em_step(words, logp)
                self.history.append((len(logp), loglik))
            if len(logp) <= self.vocab_size:
                break
            logp = self._prune(words, logp, max(
                self.vocab_size, int(len(logp) * self.prune_frac)))
        self.pieces = logp
        return self

    def encode(self, text):
        return [x for w in text.split() for x in d2l.viterbi_segment(
            '▁' + w, self.pieces, self.max_len)]

    def encode_sample(self, text, alpha=0.2, seed=0):
        """A segmentation drawn with probability proportional to
        P(segmentation)^alpha, word by word (subword regularization)."""
        rng = np.random.default_rng(seed)
        return [x for w in text.split() for x in d2l._unigram_sample(
            '▁' + w, self.pieces, self.max_len, alpha, rng)]
```

这个推导的每一步都可以在字母表 $\{a, b, c\}$ 的短串上用
暴力法验证，其中所有切分都可以
枚举。该单元格把前向和和期望计数
与枚举切分上的取值比较，
把 Viterbi 与最优枚举切分比较，
把 EM 每轮与上一轮比较，以及抽样切分的频率与其概率比较。

```{.python .input #tokenizers-em-checks}
%%tab pytorch
def segmentations(s, logp, max_len):
    """Every segmentation of s into pieces of logp (brute force)."""
    if not s:
        yield []
        return
    for j in range(1, min(max_len, len(s)) + 1):
        if s[:j] in logp:
            for rest in segmentations(s[j:], logp, max_len):
                yield [s[:j]] + rest

def random_pieces(rng, n=12, max_len=4):
    pieces = set('abc') | {''.join(rng.choice(list('abc'), k)) for k in
                           rng.integers(2, max_len + 1, n)}
    w = rng.random(len(pieces))
    return dict(zip(sorted(pieces), np.log(w / w.sum())))

rng, err, ties = np.random.default_rng(0), 0.0, 0
for _ in range(200):  # forward-backward and Viterbi against enumeration
    logp = random_pieces(rng)
    s = ''.join(rng.choice(list('abc'), rng.integers(1, 13)))
    segs = list(segmentations(s, logp, 4))
    lps = np.array([sum(logp[x] for x in g) for g in segs])
    logz, counts = d2l._unigram_fb(s, logp, 4)
    brute = collections.Counter()
    for g, lp in zip(segs, lps):
        for x in g:
            brute[x] += math.exp(lp - np.logaddexp.reduce(lps))
    err = max(err, abs(logz - np.logaddexp.reduce(lps)),
              *(abs(brute[x] - counts[x]) for x in set(brute) | set(counts)))
    v = d2l.viterbi_segment(s, logp, 4)
    top = [len(g) for g, lp in zip(segs, lps) if lp >= lps.max() - 1e-12]
    ties += len(top) > 1
    assert ''.join(v) == s and len(v) == min(top)
    assert sum(logp[x] for x in v) >= lps.max() - 1e-12
assert err < 1e-9
say(f'forward-backward vs enumeration: max difference {err:.1e}; '
    f'Viterbi = argmax on 200 strings ({ties} with tied maxima)')

toy = [''.join(rng.choice(list('abc'), rng.integers(3, 9)))
       for _ in range(5000)]
uni = d2l.UnigramTokenizer(vocab_size=0, max_piece_len=3)
words = collections.Counter(toy)
logp = random_pieces(np.random.default_rng(1), n=20, max_len=3)
lls = []
for _ in range(6):  # EM never lowers the corpus log-likelihood
    logp, ll = uni._em_step(words, logp)
    lls.append(ll)
assert all(b >= a - 1e-9 for a, b in zip(lls, lls[1:]))
say('EM log-likelihood:', ', '.join(f'{ll:,.1f}' for ll in lls))

s, alpha = 'abcabc', 0.2  # sampled segmentations against posteriors
logp = random_pieces(np.random.default_rng(2), n=40)
segs = [tuple(g) for g in segmentations(s, logp, 4)]
w = alpha * np.array([sum(logp[x] for x in g) for g in segs])
post = dict(zip(segs, np.exp(w - np.logaddexp.reduce(w))))
draws, rng = 10_000, np.random.default_rng(0)
freq = collections.Counter(tuple(d2l._unigram_sample(s, logp, 4, alpha, rng))
                           for _ in range(draws))
z = max(abs(freq[g] / draws - p) / math.sqrt(p * (1 - p) / draws)
        for g, p in post.items())
assert z < 3
say(f'{len(segs)} segmentations of {s!r}: sampled frequencies within '
    f'{z:.1f} standard errors of their posteriors')
```

前向-后向与枚举一致至舍入误差，
EM 每轮的对数似然都在上升，
`abcabc` 的七种切分的 10,000 次抽样
落在其概率的 2.4 个标准误之内。
200 个随机串中有四个有两个等概率的最优切分；此时 Viterbi 取词元较少的那个。

现在来一个真实的词表。我们在切片的 1 MB 英语文本上
训练 `UnigramTokenizer` 至 4,096 个片段，
并在同样文本上训练 SentencePiece 的单语训练器，
即生产实现（Kudo 与 Richardson，2018）。然后我们把 SentencePiece 的片段和分数
载入我们的 `viterbi_segment`，
看它能否复现 SentencePiece 对 1,000 行留出文本的切分。
SentencePiece 用 ▁（U+2581）
标记词首并附加到后续片段，
对没有片段的字符按 UTF-8 字节拼写（`byte_fallback`）；
`sp_viterbi` 模仿两者。该单元格还列出两种最优切分接近的单词，并在 $\beta = 0.2$ 时对一句话采样五种切分。

```{.python .input #tokenizers-unigram-train}
%%tab pytorch
def first_bytes(texts, n_bytes):
    """Documents in order until n_bytes UTF-8 bytes."""
    out, b = [], 0
    for t in texts:
        if b >= n_bytes:
            break
        out.append(t)
        b += len(t.encode('utf-8'))
    return out

def lines(texts):
    return [l for t in texts for l in t.split('\n') if l.strip()]

eng_1mb = first_bytes(TRAIN['eng_Latn'], 1_000_000)
held_lines = lines(HELD['eng_Latn'])[:1000]
tic = time.time()
uni = d2l.UnigramTokenizer(4096).train(lines(eng_1mb))
t_ours = time.time() - tic
tic = time.time()
sp_uni = d2l.sp_train(eng_1mb, 'unigram', 4096)
t_sp = time.time() - tic
say(f'from scratch: {len(uni.pieces):,} pieces in {t_ours:.0f} s '
    f'({len(uni.history) // uni.em_iters} rounds); SentencePiece: '
    f'{t_sp:.1f} s')

def sp_viterbi(sp, text):
    """SentencePiece's segmentation recomputed by viterbi_segment from its
    pieces and scores: spaces become U+2581 (with the dummy prefix), a
    character that is no piece is spelled by its byte pieces."""
    logp, unk = d2l._sp_pieces_scores(sp)
    s = '▁' + text.replace(' ', '▁')
    out = []
    for x in d2l.viterbi_segment(s, logp, 16, unk=unk):
        out += ([x] if x in logp else
                [f'<0x{b:02X}>' for b in x.encode('utf-8')])
    return out

same = [sp_viterbi(sp_uni, l) == sp_uni.encode(l, out_type=str)
        for l in held_lines]
say(f'viterbi_segment reproduces SentencePiece on {sum(same)} of '
    f'{len(same)} held-out lines')
for l, ok in list(zip(held_lines, same)):
    if not ok:  # the first disagreements and their cause
        a, b = sp_viterbi(sp_uni, l), sp_uni.encode(l, out_type=str)
        k = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
        say('  ours', a[k:k + 4], '| SentencePiece', b[k:k + 4])
assert sum(same) >= 0.99 * len(same)  # C2

logp_sp, _ = d2l._sp_pieces_scores(sp_uni)
shared = set(uni.pieces) & set(logp_sp)
say(f'vocabulary overlap: {len(shared):,} of {len(uni.pieces):,} pieces '
    f'({len(shared) / len(uni.pieces):.0%})')
two = []  # frequent words whose two best segmentations are close
for w, _ in d2l.UnigramTokenizer._words(held_lines).most_common():
    if not 7 <= len(w) <= 13:
        continue
    segs = sorted(((sum(uni.pieces[x] for x in g), g) for g in
                   segmentations(w, uni.pieces, 12)), reverse=True)[:2]
    if len(segs) == 2 and segs[0][0] - segs[1][0] < 1.0:
        two.append((w, segs))
    if len(two) == 5:
        break
for w, segs in two:
    say(w, ' | '.join(f'{" ".join(g)} ({lp:.1f})' for lp, g in segs))
sentence = held_lines[0][:80]
say('Viterbi:', ' '.join(uni.encode(sentence)))
for seed in range(5):
    say(f'sample {seed}:', ' '.join(uni.encode_sample(sentence, 0.2, seed)))
```

我们的纯 Python 训练器约需一分钟，而 SentencePiece 的 C++
只需一两秒，但模型是同一个：
在 SentencePiece 的片段和分数上做 Viterbi
复现其全部 1,000 种切分。两个训练器在四分之三的片段上一致
（3,067 of 4,096）。它们的播种和剪枝方式不同，
分歧的片段是命运相近的稀有片段。词表展示了
概率词表有而合并表所缺乏的东西。对 *sports*，
两条最优路径是 `▁s|port|s` 和 `▁sp|ort|s`，
对数概率分别为 $-18.5$ 和 $-19.3$ 奈特，
所以第一条比第二条概率高 $e^{0.8} \approx 2.2$ 倍。
$\beta = 0.2$ 时比例缩至 $e^{0.16} \approx 1.17$，几乎是掷硬币。
这就是这句话的抽样切分——一句留出的 FineWeb-Edu 行（ODC-By）——
看起来如此参差：*three* 在三个抽样中保持完整，在另两个中四分五裂，
甚至 *Since* 被逐字母拼写了一次。
在这样的样本上训练的模型必须能认出单词，无论它被如何切分。

SentencePiece 的两个默认设置会改变模型看到的文本，
却都不言明。
其默认归一化 `nmt_nfkc` 执行 Unicode 的
兼容折叠：连字变字母、上标变数字、全角变 ASCII。
这对机器翻译很方便，对预训练语料却是错的，
因为在那里 $x^2$ 与 x2 是不同的东西。
notebook 自己对每个文本做 NFC 归一化，
这仅把变音符与字母组合，
并让 SentencePiece 别动文本。第二个默认值
`character_coverage` 为 0.9995，把合计占训练文本 0.05% 的最稀有字符排除在词表之外；字节回退随后用字节拼写它们。

```{.python .input #tokenizers-sp-pitfalls}
%%tab pytorch
probe = ['ﬁnance', 'x² + y²', 'ＡＢＣ１２',
         'café', 'Ⅳ ①']
nfkc = spm.SentencePieceNormalizer(rule_name='nmt_nfkc')
say(pd.DataFrame({'text': probe,
                  'nmt_nfkc': [nfkc.normalize(s) for s in probe],
                  'changed': [nfkc.normalize(s) != s for s in probe]}))
jpn = first_bytes(TRAIN['jpn_Jpan'], 1_000_000)
rows = {}
for cov in (0.9995, 1.0):
    sp = d2l.sp_train(jpn, 'unigram', 4096, character_coverage=cov)
    fb = d2l._fallback_ids(sp)
    ids = [i for p in BELE['jpn_Jpan'] for i in sp.encode(p)]
    chars = {p for p in d2l._sp_pieces_scores(sp)[0] if len(p) == 1}
    rows[cov] = dict(single_characters=len(chars),
                     fallback_share=sum(i in fb for i in ids) / len(ids),
                     tokens=len(ids))
say(pd.DataFrame(rows).T.round(4).rename_axis('character_coverage'))
```

五个探测串中有四个在 `nmt_nfkc` 下改变；
只有 *café*，已预先组合，得以幸存。在日语上，
全覆盖保留 2,707 个单字片段，默认值保留 2,523 个。
默认值把更多 Belebele 文本拼成字节
（词元占比 1.35% 对 0.96%），
却总共少用 0.8% 的词元，
因为从稀有字符腾出的 184 个槽位流向了常见文本的更长短片。这正是低于 1 的覆盖率的作用，而它是一个需要刻意做出的选择。

单语模型与 BPE 产出同一类对象，一个片段列表，
两者都把单词编码为片段序列。
它们在选择序列的规则上不同。
BPE 按学习顺序回放其合并。
单语模型挑选概率最大的切分并可采样其他切分。
在本节其余部分，更重要的差异
不在两种算法之间，而在任何分词器对不同语言所做的行为之间。

## 分词溢价
:label:`subsec_lm_tok_premium`

分词器是拟合其训练文本的压缩器。高频串
成为单个片段，稀有串由更小的片段拼出。
因此在该文本中稀有的语言得到的片段少而词元多。
已发布的分词器通常在该模型预训练数据的一个样本上训练，
而其中英语占主导，所以开头所述的溢价
部分是训练文本的选择。我们可以直接检验这一点，
用 :numref:`subsec_lm_mix_temperature` 的温度加权，
它按 $n_i^\alpha$ 的比例抽取含 $n_i$ 篇文档的源：
$\alpha = 1$ 时按规模、$\alpha = 0$ 时均匀。我们在十语言切片上
训练三个 16,384 个片段的字节级 BPE，
各语言按 FineWeb-2 的文档数
在 $\alpha = 1$、$0.3$ 和 $0$ 下加权。
FineWeb-2 没有英语，所以英语分得德语的
数量，使 $\alpha = 1$ 时它作为众多大型欧洲语言之一计重
。（:numref:`sec_lm_data_mixtures` 使用 FineWeb 的英语计数，
约为德语的五十倍，在 $\alpha = 1$ 下将使英语
占据分词器文本的约九成。）加权最重的语言贡献其全部 4.5 MB 训练文本，
其余语言按比例贡献更少。

这三个分词器以及本节稍后的参考分词器，
都用 Hugging Face 的 `tokenizers` 库构建，
该库把分词器组装为四部分：
一个归一化器（此处为 NFC）、一个预分词器（切分规则，
然后是字节到可打印符号的映射）、一个模型（BPE）
和一个撤销字节映射的解码器。切分规则 `R2_SPLIT_REGEX` 是
Qwen3 的。它匹配缩写、至多一个前导非字母的字母串、单数字、标点串、换行与空白。
`train_hf_bpe` 为任何词表大小和特殊词元列表
构建这条流水线，特殊词元占据最前的 id。

```{.python .input #tokenizers-bpe-def}
%%tab pytorch
#@save
R2_SPLIT_REGEX = (r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+"""
                  r"""|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)"""
                  r"""|\s+""")

#@save
def train_hf_bpe(texts, vocab_size, specials, regex=R2_SPLIT_REGEX,
                 min_frequency=2):
    """A byte-level BPE (Hugging Face tokenizers) trained on texts: NFC,
    the split regex, bytes as 256 base symbols, the special tokens first
    (ids 0, 1, ...), no BOS or EOS added on encode. Special-token strings
    inside a text are encoded as text (encode_special_tokens is set; the
    flag is not saved in tokenizer.json, so loaders set it again)."""
    from tokenizers import (Regex, Tokenizer, decoders, models, normalizers,
                            pre_tokenizers, trainers)
    tok = Tokenizer(models.BPE(dropout=None, byte_fallback=False,
                               unk_token=None))
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(regex), behavior='isolated', invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=False,
                                 use_regex=False)])
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size, min_frequency=min_frequency,
        special_tokens=list(specials), show_progress=False,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(texts, trainer=trainer)
    if tok.get_vocab_size() != vocab_size:
        raise ValueError(f'trained {tok.get_vocab_size()} pieces, not '
                         f'{vocab_size}: too little text for this vocabulary')
    tok.encode_special_tokens = True
    return tok
```

```{.python .input #tokenizers-premium}
%%tab pytorch
SIZES = {l: SLICE_META['fw2_docs'][l] for l in LANGS if l != 'eng_Latn'}
SIZES = {'eng_Latn': SIZES['deu_Latn'], **SIZES}  # English: German's count
SCRIPTS = {'Latin': r'\p{Latin}', 'Cyrillic': r'\p{Cyrillic}',
           'Arabic': r'\p{Arabic}', 'Devanagari': r'\p{Devanagari}',
           'Han': r'\p{Han}', 'Kana': r'[\p{Hiragana}\p{Katakana}]',
           'Thai': r'\p{Thai}', 'Hangul': r'\p{Hangul}'}

def script_counts(tok):
    """Pieces per script: a piece counts for a script when every letter
    in it belongs to that script."""
    out = collections.Counter()
    for b in d2l._vocab_bytes(tok):
        try:
            letters = regex.findall(r'\p{L}', b.decode('utf-8'))
        except (AttributeError, UnicodeDecodeError):  # special, partial
            continue
        for name, rx in SCRIPTS.items():
            if letters and all(regex.fullmatch(rx, c) for c in letters):
                out[name] += 1
    return out

ALPHA_TOK, WEIGHTS, rows = {}, {}, {}
for a in ALPHAS:
    w = d2l.temperature_weights(SIZES, a)
    budget = {l: w[l] / max(w.values()) * sum(len(t.encode())
                                              for t in TRAIN[l])
              for l in LANGS}  # the most weighted language uses all of it
    texts = [t for l in LANGS for t in first_bytes(TRAIN[l], budget[l])]
    tic = time.time()
    ALPHA_TOK[a] = d2l.train_hf_bpe(texts, V_SMALL, ['<|endoftext|>'])
    WEIGHTS[a] = w
    rows[a] = dict(MB=sum(len(t.encode()) for t in texts) / 1e6,
                   seconds=time.time() - tic, **script_counts(ALPHA_TOK[a]))
say(pd.DataFrame(WEIGHTS).loc[list(LANGS)].round(4).rename(
    columns=lambda a: f'weight, alpha={a}'))
say(pd.DataFrame(rows).T.round(1).rename_axis('alpha'))
FERT_A = d2l.fertility_table(
    {f'alpha={a}': encoder(t) for a, t in ALPHA_TOK.items()}, BELE)
PREM_A = FERT_A.pivot(index='lang', columns='encoder',
                      values='premium').loc[list(LANGS)]
say(PREM_A.round(2))
for l in ('swh_Latn', 'hin_Deva', 'tha_Thai'):  # C3: the smallest corpora
    p = [PREM_A.loc[l, f'alpha={a}'] for a in ALPHAS]
    say(f'{l}: premium ' + ' -> '.join(f'{x:.2f}' for x in p) +
        (' (falls as alpha falls)' if p[0] > p[1] > p[2] else
         ' (not monotone in alpha)'))
```

降低 $\alpha$ 把片段移向小语言。$\alpha = 1$ 时
印地语获得 0.8% 的权重，分词器有 93 个天城文片段；
$\alpha = 0$ 时印地语获得十分之一的文本，
分词器有 574 个天城文片段，
印地语溢价从 2.42 降至 1.77。
十份语料中最小的斯瓦希里语从 1.88 降至 1.04，
接近英语的成本。片段来自某处。词表
大小固定，所以俄语从 1.30 升至 1.42，
西里尔字母片段从 2,597 降至 1,269，
中文从 0.95 升至 0.99。加权在语言之间分配固定的词表，而每一次分配都偏向某人。

即使 $\alpha = 0$，印地语仍保有 1.77 的溢价，
其部分原因在 BPE 之前。切分规则中 `\p{L}+` 匹配字母，
但 Unicode 把天城文的元音记号和
virama 归为组合记号而非字母。
所以该规则在 BPE 见到之前
就把 हिन्दी（*印地语*）切成 ह|िन|्द|ी，
任何合并都无法跨越这些切分。
参考分词器共享此规则，
对下一章的英语模型无害，对印地语模型则不然。
:numref:`sec_lm_quality_filtering` 中英语质量规则的实现也有同样的
缺陷：其词模式 Python 的 `\w` 也跳过元音记号，
把每个印地语词切成碎片并删除了每个印地语文档。保留记号与字母的词模式 `[\p{L}\p{M}]+` 可避免两种切分。

### 每字节比特数与算法的选择
:label:`subsec_lm_tok_bpb`

更少的词元只回答了一半的问题。把更多文本
装进每个词元使每次预测更难，
模型可能每词元损失的与它在词元上节省的一样多。
要比较分词器，我们需要一个衡量模型预测文本好坏的度量，
且不依赖于文本如何被切分。每词元困惑度不是这样的度量，
因为更长的词元每次携带更多惊讶。
:numref:`subsec_lm_bpb` 与 :numref:`sec_lm_data_mixtures` 的混合物
改用*每字节比特数*：文本以比特计的总惊讶度除以其 UTF-8 字节长度。若 $L$ 为每词元平均损失（奈特），
$\bar b$ 为每词元平均字节数，则

$$
\textrm{bpb} = \frac{L}{\bar b \ln 2},
$$
:eqlabel:`eq_lm_tok_bpb`

所以每词元字节数两倍的分词器被允许每词元两倍的损失。
这是编码附录中的每字符比特数
（:numref:`subsec_mdl-perplexity}`，以字节代替字符。
它带来两点注意。
每个分词器的字节数必须在同一份归一化文本上统计，
因为文本在 NFC 前后长度可以不同。
而且每字节比特数是在单一语言上比较模型：一个字节是一个完整的英语字母，
但只是天城文字符的三分之一，其前两个字节几乎总相同。

实验固定除分词器之外的一切。
三个 16,384 个片段的分词器在同一份 45 MB 十语言文本上训练：
SentencePiece 的单语模型、SentencePiece 的 BPE，
以及上面在 $\alpha = 0$ 训练的字节级 BPE。
每个分词器每个种子配一个小 `d2l.GPT`，
在其文本上训练一个 epoch 并按语言评分。
模型很小、文本很短，所以这里的一切只成立于 T1 规模，别无其他。

```{.python .input #tokenizers-small-lms-def}
%%tab pytorch
def fingerprint(tok):
    if hasattr(tok, 'id_to_piece'):
        return d2l._sp_fingerprint(tok)
    return hashlib.sha256(tok.to_str(pretty=False).encode()).hexdigest()

def token_ids(tok, texts):
    if hasattr(tok, 'id_to_piece'):
        return tok.encode(list(texts))
    return d2l._doc_token_ids(tok, texts)

def eos_id(tok):
    return (tok.eos_id() if hasattr(tok, 'eos_id')
            else tok.token_to_id('<|endoftext|>'))

def as_pool(tok, texts):
    """Every text's ids followed by EOS, in one uint16 array."""
    return np.array([i for ids in token_ids(tok, texts)
                     for i in ids + [eos_id(tok)]], dtype=np.uint16)

@torch.no_grad()
def doc_nll(model, docs, eos, cfg, batch=32):
    """Summed NLL (nats) of every document, scored on its own after one
    EOS of context, in windows of seq_len tokens that advance by half a
    window (each token scored once, the later ones with at least half a
    window of context)."""
    L, windows = cfg.seq_len, []
    for k, ids in enumerate(docs):
        seq, done = [eos] + list(ids), 0  # targets seq[1:done + 1] scored
        while done < len(seq) - 1:
            end = min(L if done == 0 else done + L // 2, len(seq) - 1)
            windows.append((k, seq[max(end - L, 0):end + 1], end - done))
            done = end
    windows.sort(key=lambda w: len(w[1]))
    nll, model = np.zeros(len(docs)), model.eval()
    device = next(model.parameters()).device
    for a in range(0, len(windows), batch):
        ws = windows[a:a + batch]
        T = max(len(x) for _, x, _ in ws)
        X = torch.tensor([x + [0] * (T - len(x)) for _, x, _ in ws],
                         device=device)
        lp = d2l._per_token_nll(model, X, cfg).double().cpu().numpy()
        for r, (k, x, m) in enumerate(ws):
            nll[k] += lp[r, len(x) - 1 - m:len(x) - 1].sum()
    return nll

def lm_config(lr):
    """The small-LM runs' configuration, as their results file stores it."""
    return json.loads(json.dumps(dict(
        proxy=TOK_PROXY._replace(lr=lr)._asdict(), lr_from='lm-mix-runs-t1-v1',
        seeds=SEEDS, epochs=LM_EPOCHS, log_every=LOG_EVERY,
        vocab_size=V_SMALL)))

def train_small_lm(pool, seed, lr, stop_tokens=None):
    """One small LM on a token pool: one epoch (or stop_tokens); returns
    train_proxy_lm's record, the model and its configuration."""
    cfg = TOK_PROXY._replace(lr=lr)
    per_step = cfg.batch * cfg.seq_len
    tokens = int(LM_EPOCHS * (len(pool) - 1)) // per_step * per_step
    with tempfile.TemporaryDirectory() as d:
        ckpt = os.path.join(d, 'last.pt')
        out = d2l.train_proxy_lm(
            {'slice': pool}, {'slice': 1.0}, tokens, cfg, seed=seed,
            log_every=LOG_EVERY, stop_tokens=stop_tokens, ckpt=ckpt,
            ckpt_every=10**9, device=DEVICE)
        model = d2l._proxy_model(cfg, seed).to(DEVICE)
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE,
                                         weights_only=False)['model'])
    return out, model, cfg
```

先看三个分词器。该单元格训练两个 SentencePiece 模型，
用全部三个分词器编码 45.7 MB 训练文本和评估文本，
并记录分词器的指纹，
常规构建据此核对它的分词器就是已注册运行所用的那些。

```{.python .input #tokenizers-small-lms-data}
%%tab pytorch
LM_TEXT = [t for l in LANGS for t in TRAIN[l]]
tic = time.time()
LM_TOKS = {'SP unigram': d2l.sp_train(LM_TEXT, 'unigram', V_SMALL),
           'SP BPE': d2l.sp_train(LM_TEXT, 'bpe', V_SMALL),
           'HF BPE': ALPHA_TOK[0.0]}
say(f'two SentencePiece models trained in {time.time() - tic:.0f} s')
POOLS = {k: as_pool(t, LM_TEXT) for k, t in LM_TOKS.items()}
EVAL_IDS = {k: {'heldout': {l: token_ids(t, HELD[l]) for l in LANGS},
                'belebele': {l: token_ids(t, BELE[l]) for l in LANGS}}
            for k, t in LM_TOKS.items()}
N_BYTES = {'heldout': {l: [len(x.encode()) for x in HELD[l]] for l in LANGS},
           'belebele': {l: [len(x.encode()) for x in BELE[l]]
                        for l in LANGS}}
TOK_INFO = {k: dict(fingerprint=fingerprint(t), train_tokens=len(POOLS[k]),
                    eos=eos_id(t), n_tokens={s: {l: [len(x) for x in v]
                                                 for l, v in d.items()}
                                             for s, d in EVAL_IDS[k].items()})
            for k, t in LM_TOKS.items()}
TEXT_HASH = d2l.docs_hash([(str(i), t) for i, t in enumerate(LM_TEXT)])
say(f'{sum(len(t.encode()) for t in LM_TEXT) / 1e6:.1f} MB of training '
    'text:', ', '.join(f'{k} {len(p):,} tokens' for k, p in POOLS.items()))
```

三个分词器把同样的字节切成几乎相同数量的
词元，彼此相差约 1% 以内。每个分词器每个种子
得到一个小模型，共两个种子，
在其自身对同一文本的词元上训练一个 epoch，
所以六个模型读同样的字节但步数不同
（32,768 词元的 368 到 373 步）。
配方和学习率取 :numref:`sec_lm_data_mixtures` 的 T1 运行。
每个模型在每种语言的留出十分之一和 Belebele
段落上评分。常规构建读取已注册运行，
核对它们使用了本次构建的分词器、文本和配置，并重做一次运行的前 $2^{19}$ 个词元以比较其损失与已注册日志。

```{.python .input #tokenizers-small-lms}
%%tab pytorch
if 'tok-lm' in RERUN:
    with open(d2l.lm_artifact('lm-mix-runs-t1-v1')) as f:
        LR = json.load(f)['lr_choice']['chosen']
    runs = []
    for name in LM_TOKS:
        for seed in SEEDS:
            out, model, cfg = train_small_lm(POOLS[name], seed, LR)
            nll = {s: {l: np.round(doc_nll(model, v, TOK_INFO[name]['eos'],
                                           cfg), 4).tolist()
                       for l, v in d.items()}
                   for s, d in EVAL_IDS[name].items()}
            runs.append(dict(
                tokenizer=name, seed=seed, nll=nll, log=out['log'],
                **{k: out[k] for k in ('steps', 'n_params', 'throughput',
                                       'peak_mem', 'seconds')}))
            say(f'{name}, seed {seed}: {out["steps"]} steps of '
                f'{cfg.batch * cfg.seq_len:,} tokens, {out["seconds"]:.0f}'
                f' s, final loss {out["log"][-1][2]:.3f}', d2l.lm_peak())
            del model
            d2l.lm_free()
    TOKLM = json.loads(json.dumps(dict(
        schema='d2l-tok-lm/1', tier=TIER, text_hash=TEXT_HASH,
        config=lm_config(LR), tokenizers=TOK_INFO, n_bytes=N_BYTES,
        runs=runs)))  # as the file will read back
    d2l.lm_save_rerun('tok-lm.json', lambda p: write_json(p, TOKLM))
elif RESULTS is None:
    raise KeyError(f'{RES_KEY} is not registered: regenerate it with '
                   'D2L_RERUN=1, upload and register it')
else:
    TOKLM = RESULTS['tok-lm']
LR = TOKLM['config']['proxy']['lr']
# The runs used this build's tokenizers, text, bytes and configuration
assert TOKLM['config'] == lm_config(LR) and TOKLM['tier'] == TIER
assert TOKLM['text_hash'] == TEXT_HASH
assert TOKLM['n_bytes'] == json.loads(json.dumps(N_BYTES))
for name, info in json.loads(json.dumps(TOK_INFO)).items():
    assert TOKLM['tokenizers'][name] == info, f'{name} differs from its run'
say(f'{len(TOKLM["runs"])} runs {TIER_LM}, learning rate {LR:g} (from '
    f'{TOKLM["config"]["lr_from"]})')
if GPU and 'tok-lm' not in RERUN:  # live check: the start of one run
    out, model, _ = train_small_lm(POOLS['HF BPE'], 0, LR,
                                   stop_tokens=LIVE_TOKENS)
    reg = {s: l for s, _, l, _ in next(
        r for r in TOKLM['runs'] if r['tokenizer'] == 'HF BPE'
        and r['seed'] == 0)['log']}
    diff = max(abs(l - reg[s]) for s, _, l, _ in out['log'] if s in reg)
    say(f'live check, HF BPE seed 0, first {LIVE_TOKENS:,} tokens: '
        f'largest loss difference {diff:.4f} nats', d2l.lm_peak())
    assert diff < 0.02
    del model
    d2l.lm_free()
```

重做的运行起点与已注册日志在 0.02 奈特的容差内
良好吻合。

比较语言之前，先检验度量本身。
该单元格在 100 篇留出文档上以三种方式计算每字节比特数：
按 :eqref:`eq_lm_tok_bpb` 从每词元平均损失和每词元字节数出发；
按总损失除以总字节数；
以及按每文档值的字节加权平均。

```{.python .input #tokenizers-bpb-identity}
%%tab pytorch
def run_of(name, seed):
    return next(r for r in TOKLM['runs']
                if r['tokenizer'] == name and r['seed'] == seed)

LN2, rows = math.log(2), {}
for name in LM_TOKS:  # 10 held-out documents per language: 100
    nll = np.concatenate([run_of(name, 0)['nll']['heldout'][l][:10]
                          for l in LANGS])
    N = np.concatenate([TOKLM['tokenizers'][name]['n_tokens']['heldout'][l]
                        [:10] for l in LANGS])
    B = np.concatenate([TOKLM['n_bytes']['heldout'][l][:10] for l in LANGS])
    L, bbar = nll.sum() / N.sum(), B.sum() / N.sum()
    ways = (L / (bbar * LN2), nll.sum() / (B.sum() * LN2),
            np.sum(B / B.sum() * nll / (B * LN2)))
    assert max(ways) - min(ways) < 1e-9
    rows[name] = dict(loss_per_token=L, perplexity=math.exp(L),
                      bytes_per_token=bbar, bpb=ways[0],
                      max_difference=max(ways) - min(ways))
say(f'100 held-out documents, seed 0 {TIER_LM}')
say(pd.DataFrame(rows).T.round(4))
```

三者完全一致，理当如此。该表还显示了陷阱。
困惑度把三个分词器置于 214、218 和 243，
相差超过 10%，
而每字节比特数把它们置于 1.94、1.94 和 1.98，
前两个甚至在两种度量之间互换名次。每词元困惑度比较的是共享分词器而别无他物的模型。

现在看语言。
图把每种语言放在它在各分词器下的溢价
和它的小模型在 Belebele 段落上的每字节比特数处，
同语言的三个分词器由一条灰线相连。
表格加上两个种子间的区间，
即解读差异时的噪声：小于两个种子区间中较大者的差异不予解读。
语言间的平均在分词器之间用 :numref:`sec_lm_eval_suites`
的配对自助法比较，该法对 488 个段落
重新抽样。

```{.python .input #tokenizers-bpb-premium}
%%tab pytorch
def lang_bpb(name, seed, split, lang):
    nll = np.sum(run_of(name, seed)['nll'][split][lang])
    return nll / (np.sum(TOKLM['n_bytes'][split][lang]) * LN2)

TOKS = list(LM_TOKS)
tab = {}
for name in TOKS:
    n = {l: sum(TOKLM['tokenizers'][name]['n_tokens']['belebele'][l])
         for l in LANGS}
    for l in LANGS:
        b = [lang_bpb(name, s, 'belebele', l) for s in SEEDS]
        h = [lang_bpb(name, s, 'heldout', l) for s in SEEDS]
        tab[name, l] = dict(premium=n[l] / n['eng_Latn'],
                            bpb_belebele=np.mean(b), seed_range=np.ptp(b),
                            bpb_heldout=np.mean(h), heldout_range=np.ptp(h))
TAB = pd.DataFrame(tab).T.rename_axis(['tokenizer', 'lang'])
say(f'Belebele and held-out bits per byte {TIER_LM}')
WIDE = TAB.unstack(0).loc[list(LANGS)].round(3)
for part in (['premium', 'bpb_belebele', 'seed_range'],
             ['bpb_heldout', 'heldout_range']):
    say(WIDE[part].to_string())

def passage_bpb(name):
    """Per-passage bits per byte, averaged over languages and seeds."""
    B = np.array([TOKLM['n_bytes']['belebele'][l] for l in LANGS], float)
    return np.mean([np.array([run_of(name, s)['nll']['belebele'][l]
                              for l in LANGS]) / (B * LN2) for s in SEEDS],
                   axis=(0, 1))

macro = {name: passage_bpb(name) for name in TOKS}
for a, b in itertools.combinations(TOKS, 2):
    r = d2l.paired_bootstrap(macro[a], macro[b])
    say(f'macro bits per byte, {a} - {b}: {r.mean:+.4f} '
        f'[{r.ci[0]:+.4f}, {r.ci[1]:+.4f}] over {r.n} passages')
bpb = TAB.bpb_belebele.unstack(0).loc[list(LANGS)]
prem = TAB.premium.unstack(0).loc[list(LANGS)]
rng_ = TAB.seed_range.unstack(0).loc[list(LANGS)]
for l in LANGS:  # C4, per language: unigram against BPE at equal V
    d = bpb.loc[l, 'SP unigram'] - bpb.loc[l, 'SP BPE']
    noise = rng_.loc[l, ['SP unigram', 'SP BPE']].max()
    say(f'{l}: unigram - BPE {d:+.3f} bits per byte (seed range '
        f'{noise:.3f}): ' + ('not distinguished' if abs(d) <= noise
                             else 'differs'))
effect = (bpb['SP unigram'] - bpb['SP BPE']).abs() / bpb['SP BPE']
spread = prem.max() / prem.min()  # per tokenizer, across languages
say(f'unigram against BPE moves a language by at most {effect.max():.1%} '
    f'of its bits per byte ({effect.idxmax()}); under one tokenizer the '
    f'premium spans a factor of {spread.min():.2f}-{spread.max():.2f} '
    'across languages')

d2l.plot([prem[t].to_numpy() for t in TOKS] +
         [prem.loc[l].to_numpy() for l in LANGS],
         [bpb[t].to_numpy() for t in TOKS] +
         [bpb.loc[l].to_numpy() for l in LANGS],
         xlabel='premium (tokens relative to English)',
         ylabel='bits per byte (Belebele)', legend=TOKS,
         fmts=('o', 's', '^') + ('C7-',) * len(LANGS), figsize=(5, 3.5))
for l in LANGS:
    d2l.plt.gca().annotate(l[:3], (prem.loc[l].max(), bpb.loc[l].iloc[-1]),
                           xytext=(4, 0), textcoords='offset points',
                           fontsize=8)
```

在 T1 规模下，算法并不重要。同词表大小下单语模型对 BPE
使一种语言的每字节比特数至多改变 3.6%
（泰语），而它们在语言间的平均相差 0.002 每字节比特数，
其区间勉强排除零。
两个 SentencePiece 模型都比字节级 BPE 好约 0.02 每字节比特数。
图中线很短。相比之下，
每种分词器下语言之间的溢价差异很大：
最昂贵的语言需要最廉价语言的 1.5 到 1.8 倍词元。
十个语言中有七个的单语-BPE 差异大于其种子区间，
但这些差异很小、方向不一，两个种子无法逐语言
给分词器排名。Bostrom 与 Durrett（2020）发现
单语模型对英语和日语中 BERT 级模型的预训练优于 BPE；
我们的模型在其规模上
既无法证实也无法证伪。

一个显著的大型分词器效应：字节级 BPE 给印地语 1.77 的溢价，
而 SentencePiece 的 BPE 为 1.32，并且它也是三个中印地语
每字节比特数最差的（1.30 对 1.21，超出种子区间）。
又是切分规则。SentencePiece 不在单一文字系统的单词内部切分，
而字节级 BPE 继承了每个元音记号处的切分。
所以在此规模上，分词器决定一种语言花多少词元
远多于决定模型预测它的好坏，其预分词规则可能比算法更重要。
最后，语言的纵向顺序说明不了什么：
中文约 3 每字节比特数而印地语约 1.2，
是因为它们的文字系统以不同方式花费字节，
而不是因为一种更难建模。

## 词表大小与预分词
:label:`subsec_lm_tok_vocab`

迄今每个分词器的词表大小都由习惯选定：
此处 16,384，GPT-2 为 50,257，Qwen3 为 151,669。
这个数字有更好的理由吗？词表进入模型两次。
它设定嵌入矩阵的大小，$V$ 行宽 $d$，
在权重绑定时它也是输出层，
在每个位置为每个片段计算一个 logit。
并通过分词器设定一段文本变成多少个词元。
更大的 $V$ 使每个词元更贵而文本更短。这一权衡可以写下来。

训练一个 $N$ 参数的 transformer 每个词元约花 $6N$ 次浮点运算，
前向传播每个参数两次、反向传播四次。
设 $A$ 为词表矩阵之外的参数。
权重绑定时词表增加 $Vd$ 个参数，
输出层在每个位置使用一次（输入查找不花钱）。
一个词元平均覆盖 $\bar b(V)$ 字节，
所以每字节文本的算力为

$$
C(V) = \frac{6\,(A + Vd)}{\bar b(V)}.
$$

为求最佳 $V$，取对数并对
$\log V$ 求导：

$$
\frac{d \log C}{d \log V} = \frac{Vd}{A + Vd}
- \frac{d \log \bar b}{d \log V}.
$$

第一项是*softmax 份额* $s(V)$，
词表矩阵中参数的占比。
第二项是*压缩弹性* $\varepsilon(V)$：
词表增长百分之一时每词元字节数增长百分之几。
导数在两式相等处为零，
若 $\varepsilon$ 在该点附近近似常数，则可解出 $V$：

$$
\varepsilon(V^*) = s(V^*) = \frac{V^* d}{A + V^* d},
\qquad
V^* = \frac{\varepsilon}{1 - \varepsilon} \cdot \frac{A}{d}.
$$
:eqlabel:`eq_lm_tok_vstar`

换句话说，只要词表节省的词元占比
超过其新增的算力占比，扩大词表就是值得的。
因为压缩收益随词表增大而缩小，
$\varepsilon$ 随 $V$ 下降而 $s$ 上升，交叉点即极小值。
对一个 24 块、宽度 $d = 1{,}024$ 的模型，
即 $A = 12 \cdot 24 \cdot 1024^2 \approx 302$ 百万，
$\varepsilon = 0.1$ 时公式给出 $V^* = 32{,}768$。
两个结论无需数字即可看出：更大的模型（更大的 $A$）值得更大的词表，
随片段增加仍持续压缩的文本（更大的 $\varepsilon$）也是如此，例如同时处理多种语言。

Tao 等人（2024）用同样让词表改变损失的模型得到相同方向，
而我们的模型固定损失。
例如他们估计 Llama 2 70B 用至少 216,000 个片段
会比用其 32,000 个片段更受益。
我们的模型是这一论证的算力一半，
已足以看出已发布词表的位置。

为测量 $\bar b(V)$，我们利用 BPE 的一个性质：合并按顺序学习，
所以一个已训练词表的前 $V$ 个 id，
连同形成它们的合并，正是训练若在 $V$ 处停止
会产出的分词器。因此一个 65,536 个片段的 BPE
给出每个更小尺寸下的 $\bar b$。
我们在英语 FineWeb-Edu 文档上训练一个，
并在十语言切片上训练另一个，
在留出文本上于七个尺寸测量每词元字节数，
并对 $\log \bar b$ 对 $\log V$ 拟合一条平滑递增曲线；其斜率即弹性。一条 $\bar b = cV^{0.1}$ 的合成曲线用公式检验代码。

```{.python .input #tokenizers-vocab}
%%tab pytorch
R2 = d2l.r2_tokenizer()
R2_RAW = d2l.r2_tokenizer(raw=True)
SHARDS = d2l.fwedu_shards('100m')

def shard_texts(shards, n_bytes, start=0):
    """Decoded documents of a shard set, in order, until n_bytes bytes."""
    out, b = [], 0
    for _, ids in shards.iter_docs(start):
        if b >= n_bytes:
            break
        out.append(R2_RAW.decode(ids[:-1].tolist()))
        b += len(out[-1].encode())
    return out

tic = time.time()
ENG = shard_texts(SHARDS, sum(len(t.encode()) for t in LM_TEXT))
BIG = {'English': d2l.train_hf_bpe(ENG, 65_536, ['<|endoftext|>']),
       'ten languages': d2l.train_hf_bpe(LM_TEXT, 65_536,
                                         ['<|endoftext|>'])}
say(f'two BPEs of 65,536 pieces, on {len(ENG):,} English documents and '
    f'on the slice ({sum(len(t.encode()) for t in ENG) / 1e6:.0f} and '
    f'{sum(len(t.encode()) for t in LM_TEXT) / 1e6:.0f} MB): '
    f'{time.time() - tic:.0f} s')
GRID = [2**k for k in range(10, 17)]
EVAL = {'English': HELD['eng_Latn'],
        'ten languages': [t for l in LANGS for t in HELD[l]]}

def bytes_per_token(tok, texts):
    return (sum(len(t.encode()) for t in texts)
            / sum(len(e.ids) for e in tok.encode_batch(texts)))

BBAR = pd.DataFrame({k: [bytes_per_token(d2l._bpe_prefix(BIG[k], V),
                                         EVAL[k]) for V in GRID]
                     for k in BIG}, index=GRID)
# log b-bar as a smooth monotone function of log V: its value and its
# slope (the elasticity) come from the same curve
LOG_BBAR = {k: PchipInterpolator(np.log(GRID), np.log(BBAR[k]))
            for k in BIG}
bbar = lambda k, V: np.exp(LOG_BBAR[k](np.log(V)))
elasticity = lambda k, V: LOG_BBAR[k].derivative()(np.log(V))
d, A = 1024, 12 * 24 * 1024**2   # the reference transformer of D3
share = lambda V: V * d / (A + V * d)
cost = lambda V, bb: 6 * (A + V * d) / bb  # FLOP per byte
say(pd.concat([BBAR.round(3).add_prefix('bytes/token, '),
               pd.DataFrame({k: elasticity(k, np.array(GRID, float))
                             for k in BIG}, index=GRID
                            ).round(3).add_prefix('elasticity, '),
               pd.Series({V: share(V) for V in GRID},
                         name='softmax share').round(3)], axis=1))

V = np.geomspace(1_000, 200_000, 20_001)  # D3 check on b-bar = c V^0.1
v_star = 0.1 * A / (d * 0.9)
v_grid = V[np.argmin(cost(V, V**0.1))]
assert abs(v_grid / v_star - 1) < 0.01
say(f'synthetic b-bar = c V^0.1: grid minimum {v_grid:,.0f}, formula '
    f'{v_star:,.0f}')
FINE = np.geomspace(GRID[0], GRID[-1], 2_001)
for k in BIG:  # the measured minimum and the elasticity crossing
    v_min = FINE[np.argmin(cost(FINE, bbar(k, FINE)))]
    gap = elasticity(k, FINE) - share(FINE)
    cross = FINE[np.argmax(gap < 0)] if (gap < 0).any() else None
    say(f'{k}: cost minimum at V = {v_min:,.0f}; elasticity falls to '
        'the softmax share at ' + (f'V = {cross:,.0f}' if cross else
                                   'no V in the grid'))
```

对英语，弹性从 1,024 个片段时的 0.24
降至 65,536 个片段时的 0.04，
而 $d = 1{,}024$ 下的 softmax 份额从 0.3% 升至 18%。
两者在约 27,000 个片段处交叉，
这也正是成本曲线的极小值点（两个数字一致是因为它们来自同一条拟合曲线）。
十语言文本压缩得更久，
在 32,768 个片段时弹性为 0.16 而英语为 0.07，
其最优值移至约 51,000 个片段。
合成检验复现了公式的 32,768。
图的右面板显示极小值有多平：
词表为最优大小一半或两倍时每字节只多几个百分点的算力。最优值附近的任何整数都行；成本模型不能把词表钉细到两倍以内。

已发布的分词器位于何处？对每一个，
我们在同一份英语留出文本上测量每词元字节数，
并从模型自身配置出发、不加载权重，
计算其在词表矩阵中的参数占比。
参考分词器按下一章参考模型的宽度 $d = 768$ 放置。

```{.python .input #tokenizers-vocab-released}
%%tab pytorch
def released_params(model_id):
    """(vocabulary rows, width, parameters) from the pinned configuration,
    on the meta device: no weights are loaded."""
    cfg = transformers.AutoConfig.from_pretrained(
        model_id, revision=d2l.HF_REVISIONS[model_id]).get_text_config()
    with torch.device('meta'), warnings.catch_warnings():
        warnings.simplefilter('ignore')  # kernels a CPU cannot run
        m = transformers.AutoModelForCausalLM.from_config(cfg)
    return cfg.vocab_size, cfg.hidden_size, d2l.num_params(m)

FIT = {'GPT-2': (50_257, 768, 124_439_808),  # OpenAI's released config
       'Qwen3': released_params('Qwen/Qwen3-0.6B-Base'),
       'Qwen3.5': released_params('Qwen/Qwen3.5-0.8B-Base'),
       'reference': (32_768, 768, 138_442_752),  # chap. 21's model
       'o200k_base': (200_019, None, None)}
TOKENIZERS = {**RELEASED, 'reference': R2}
rows = {}
for k, (Vk, dk, n) in FIT.items():
    bb = sum(len(t.encode()) for t in HELD['eng_Latn']) / sum(map(
        len, d2l._doc_token_ids(TOKENIZERS[k], HELD['eng_Latn'])))
    row = dict(V=Vk, bytes_per_token=bb)
    if dk:
        Ak = n - Vk * dk  # tied embeddings: one V x d matrix
        row.update(d=dk, non_embedding_M=Ak / 1e6,
                   softmax_share=Vk * dk / (Ak + Vk * dk),
                   GFLOP_per_kB=6 * (Ak + Vk * dk) / bb * 1e3 / 1e9)
    rows[k] = row
say('English held-out text; tied embeddings')
say(pd.DataFrame(rows).T.round(3))

fig, axes = d2l.plt.subplots(1, 2, figsize=(7, 2.8))
d2l.plot(GRID, [BBAR[k].to_numpy() for k in BIG], 'vocabulary size V',
         'bytes per token', legend=list(BIG), xscale='log', axes=axes[0],
         fmts=('-o', '--s'))
LABEL_AT = {'reference': ((-5, 5), 'right'), 'GPT-2': ((-5, 6), 'right'),
            'Qwen3': ((-4, -11), 'right'), 'Qwen3.5': ((0, -11), 'center'),
            'o200k_base': ((0, 6), 'center')}  # text clear of the curves
for k in TOKENIZERS:
    axes[0].plot(rows[k]['V'], rows[k]['bytes_per_token'], 'k^',
                 markersize=4)
    axes[0].annotate(k, (rows[k]['V'], rows[k]['bytes_per_token']),
                     xytext=LABEL_AT[k][0], textcoords='offset points',
                     ha=LABEL_AT[k][1], fontsize=7)
axes[0].set_xlim(700, 4e5)  # every released vocabulary on the panel
axes[0].set_ylim(1.85, 5.0)
axes[0].legend(list(BIG), loc='lower right')
c = cost(FINE, bbar('English', FINE)) / 1e9
d2l.plot(FINE, c, 'vocabulary size V', 'GFLOP per byte', xscale='log',
         axes=axes[1])
axes[1].plot(FINE[np.argmin(c)], c.min(), 'ko')
axes[1].text(0.95, 0.9, '$d = 1{,}024$', transform=axes[1].transAxes,
             ha='right')
for ax, n in zip(axes, (3, 2)):
    ax.set_xticks([1e3, 1e4, 1e5][:n], ['1K', '10K', '100K'][:n])
fig.tight_layout()
```

在英语上，五个分词器每词元覆盖 4.4 到 4.7 字节，
尽管它们的词表从 32,768 到 248,320 个片段不等。
在几万片段之外，
英语已被压缩到几乎极限。
小型已发布模型把四分之一到三分之一的参数
花在词表矩阵上
（GPT-2 small 31%、Qwen3-0.6B 26%、Qwen3.5-0.8B 34%），而参考模型为 18%。
按成本模型这些小型模型拥有的词表超出英语所需。
然而它们的词表并非只为自己选定：
一个分词器服务整个模型规模族（直至数千亿参数）和众多语言，
而 :eqref:`eq_lm_tok_vstar` 说两者都推高 $V$。
参考分词器在本节稍后于训练分片上测量，
在英语散文上只比 GPT-2 多用 1% 的词元，而矩阵小 35%。

几条实用规则来自模型忽略的成本。
把 $V$ 向上取整到 64 或 128 的倍数，
使输出层的矩阵乘法契合 GPU 的分块；
Qwen3 的分词器有 151,669 个 id 而其矩阵有 151,936 行。
为后期所需的特殊词元预留 id，
使添加一个聊天或工具词元不必重调模型。
并在小型模型中绑定输入与输出嵌入，这就把词表的参数减半。

### 数字、空白与代码
:label:`subsec_lm_tok_digits`

在任何合并被学习之前，
预分词规则已决定了分词器如何对待数字和代码的大部分。
:numref:`subsec_fertility-digits-glitch` 显示 GPT-2 把 12345678
在 BPE 发现高频片段处切开，而 `o200k_base` 把数字串
切成至多三位的组。Qwen3、Qwen3.5 和参考
分词器更进一步，使每个数字自成一个词元。对代码而言，
重要的是空白。缩进行以若干空格开头，
没有长空白片段的分词器每两个（或每个）空格花一个词元。
我们在一段满是数字的段落和本书自身库
`d2l/torch.py` 的前 2,000 行上测量两者。

```{.python .input #tokenizers-digits-code}
%%tab pytorch
VB = {k: d2l._vocab_bytes(t) for k, t in TOKENIZERS.items()}

def pieces(k, s):
    return '|'.join(VB[k][i].decode('utf-8', 'replace')
                    for i in d2l._doc_token_ids(TOKENIZERS[k], [s])[0])

say(pd.DataFrame({s: {k: pieces(k, s) for k in TOKENIZERS}
                  for s in ('12345678', '3.14159', '1,234,567')}))
NUMBERS = ('In 2019 the plant produced 1,234,567 tonnes, up 12.5% from '
           '1,097,393 in 2018; the price rose from $3,456.78 to $3,901.25 '
           'per unit, and 47 of its 365 days ran at 98.6% capacity.\n'
           '| year | output | share |\n| 2016 | 864,512 | 31.4% |\n'
           '| 2017 | 970,031 | 33.9% |\n| 2018 | 1,097,393 | 36.2% |\n')
with open(d2l.__file__, encoding='utf-8') as f:
    CODE = ''.join(itertools.islice(f, 2000))
rows = {}
for k, tok in TOKENIZERS.items():
    ids = d2l._doc_token_ids(tok, [NUMBERS])[0]
    digit_tokens = [i for i in ids if any(48 <= c <= 57 for c in VB[k][i])]
    code = d2l._doc_token_ids(tok, [CODE])[0]
    spaces = [len(b) for b in VB[k] if b and b.strip(b' ') == b'']
    rows[k] = dict(digits_per_token=sum(c.isdigit() for c in NUMBERS)
                   / len(digit_tokens),
                   code_tokens_per_line=len(code) / CODE.count('\n'),
                   code_bytes_per_token=len(CODE.encode()) / len(code),
                   longest_space_token=max(spaces, default=0))
say(pd.DataFrame(rows).T.round(2))
```

三种规则以三种方式切开 12345678。
单数字是唯一使每个数字都以相同方式逐位切开的规则，
使模型到处都以同样形式看到位值。
在数字段落上它们约花两倍的词元，
而 GPT-2 或 `o200k_base` 的分组则不然。
在代码上，`o200k_base` 和 Qwen 分词器有长达 128 字节的空白片段，
对库的每行约需 11 个词元。
GPT-2 的没有这样的片段，需要 19。
参考分词器最长空白片段为两个空格，需要 17.6，约比 Qwen3 多 65%。
它在教育性网络散文上训练，那里长空白串很罕见。
在其上训练的模型读代码会很昂贵，
只能靠更换词表来修复，这正是本节下一部分的主题。

## 扩展已训练模型的词表
:label:`subsec_lm_tok_extend`

设某已训练模型的分词器把你关心的语言切得支离破碎。
Qwen3-0.6B-Base 就是一个例子：
其分词器对印地语需要 4.5 倍英语的词元，
而其继任者 Qwen3.5 只需 2.0。
Qwen3.5 的改进部分来自更大的词表，
部分来自把组合记号与字母保留在一起的切分规则。
用更好的分词器训练新模型对我们大多数人遥不可及。能否改为往旧分词器添加片段？

给分词器加片段很容易。
难的问题是往嵌入矩阵的这些行里放什么，
在 Qwen3-0.6B 中它们输入与输出共享。
:numref:`sec_lm_word_embeddings` 表明训练
把一个词元的行放在相似上下文中使用的词元的行附近。
初始化决定新行从该空间何处开始。
我们比较三个简单选择。
*随机*行从模型自身的初始化器抽取。
*均值*行是所有旧行的均值加上其标准差 1% 的噪声，
使任意两行不等。
*分解*使用旧分词器：
把每个新片段切分为旧片段，新行为其行的均值。
WECHSEL（等人，2022）与 FOCUS（Dobler 与 de Melo，2023）
更谨慎地放置新行，
按辅助词嵌入中与其相似的旧片段行的加权平均；
我们描述它们而不实现它们。
`extend_vocab` 为 Transformers 模型和分词器实现三种选择。
它调整输入矩阵，若嵌入未绑定则同时调整输出矩阵，并更新 `config.vocab_size`。忘记后两者之一是一个常见 bug，直到第一个新 id 被使用才不报错。

```{.python .input #tokenizers-extend-def}
%%tab pytorch
#@save
def extend_vocab(model, tokenizer, new_pieces, init='random', seed=0):
    """Add new_pieces to a Transformers tokenizer (as added tokens, which
    are matched before the model's own segmentation) and rows for them to
    the model's input and, if untied, output matrices, initialized by
    init: 'random' (normal, the config's initializer_range), 'mean' (the
    mean of the old rows plus noise of 1% of their standard deviation, so
    that no two rows are equal) or 'decomp' (the mean of the old rows of
    the pieces the old tokenizer splits the new piece into). Returns
    (model, tokenizer) with config.vocab_size updated."""
    if init not in ('random', 'mean', 'decomp'):
        raise ValueError(f'unknown init {init!r}')
    pieces, n_old = list(new_pieces), len(tokenizer)
    parts = tokenizer(pieces, add_special_tokens=False)['input_ids']
    if tokenizer.add_tokens(pieces) != len(pieces):
        raise ValueError('a new piece is in the vocabulary already')
    out = model.get_output_embeddings()
    tied = out is None or out.weight is model.get_input_embeddings().weight
    old = [model.get_input_embeddings().weight] + ([] if tied
                                                   else [out.weight])
    old = [W.detach()[:n_old].float().cpu() for W in old]
    model.resize_token_embeddings(len(tokenizer), mean_resizing=False)
    mats = [model.get_input_embeddings().weight] + (
        [] if tied else [model.get_output_embeddings().weight])
    g = torch.Generator().manual_seed(seed)
    std = model.config.get_text_config().initializer_range
    k, d = len(pieces), old[0].shape[1]
    with torch.no_grad():
        for W, W0 in zip(mats, old):
            if init == 'random':
                new = torch.randn(k, d, generator=g) * std
            elif init == 'mean':
                new = W0.mean(0) + 0.01 * W0.std() * torch.randn(
                    k, d, generator=g)
            else:
                new = torch.stack([W0[ids].mean(0) for ids in parts])
            W[n_old:n_old + k] = new.to(W.device, W.dtype)
    model.config.get_text_config().vocab_size = len(tokenizer)
    return model, tokenizer
```

新片段来自在 30,000 篇印地语文档上训练的
8,192 个片段的字节级 BPE。
其切分规则把字母与其组合记号保留在一起，
且从不把空格放进片段内。这对英语很重要。
新片段以*附加词元*的形式添加，
分词器在其自身切分之前匹配它们，
所以含 ASCII 字符的新片段会改变某些英语文本的切分。
我们保留至少含两个天城文字符、不含 ASCII 字节
且不在 Qwen3 词表中的片段，
并按合并顺序添加前 4,096 个。该单元格随后核对 1,000 行英语获得与之前相同的 id。

```{.python .input #tokenizers-extend-build}
%%tab pytorch
HI_REGEX = r"""[\p{L}\p{M}]+|\p{N}|[^\s\p{L}\p{M}\p{N}]+|\s+"""
HI_TRAIN = HINDI[HINDI.part == 'ext_train'].text.tolist()
HI_HELD = HINDI[HINDI.part == 'ext_heldout'].text.tolist()
tic = time.time()
hi_bpe = d2l.train_hf_bpe(HI_TRAIN, 8192, ['<|endoftext|>'], regex=HI_REGEX)
QWEN = RELEASED['Qwen3']
in_qwen, cand, NEW = QWEN.get_vocab(), 0, []
for i, b in enumerate(d2l._vocab_bytes(hi_bpe)):  # ids in merge order
    try:
        s = b.decode('utf-8')
    except (AttributeError, UnicodeDecodeError):  # special, partial
        continue
    if (len(b) > 1 and not any(c < 128 for c in b)
            and len(regex.findall(r'\p{Devanagari}', s)) >= 2):
        cand += 1
        if hi_bpe.id_to_token(i) not in in_qwen:
            NEW.append(s)
say(f'Hindi BPE in {time.time() - tic:.0f} s: {cand:,} Devanagari '
    f'pieces, {len(NEW):,} new to Qwen3; the first {N_NEW:,} are added')
assert len(NEW) >= N_NEW
NEW = NEW[:N_NEW]
EXT_TOK = copy.deepcopy(QWEN)
EXT_TOK.add_tokens(NEW)
ascii_lines = [l for l in lines(HELD['eng_Latn']) if l.isascii()][:1000]
assert len(ascii_lines) == 1000
assert (QWEN(ascii_lines, add_special_tokens=False)['input_ids']
        == EXT_TOK(ascii_lines, add_special_tokens=False)['input_ids'])
say(f'1,000 ASCII lines: the same ids before and after extension')
hb = sum(len(t.encode()) for t in HI_HELD)
for name, tok in (('Qwen3', QWEN), ('Qwen3 + Hindi', EXT_TOK),
                  ('Qwen3.5', RELEASED['Qwen3.5'])):
    n = sum(map(len, d2l._doc_token_ids(tok, HI_HELD)))
    say(f'{name}: {hb / n:.2f} bytes per token on 500 held-out Hindi '
        'documents')
say('new pieces:', ' '.join(NEW[:12]), '...', ' '.join(NEW[-6:]))
```

在印地语 BPE 至少含两个天城文字符的 7,154 个片段中，
7,153 个对 Qwen3 是新的。
最早的是结尾词和虚词如 के、है 和 में；
最晚的是 हिमाचल（Himachal）这样的整词。
英语的切分与之前完全相同。
扩展后的分词器每印地语词元读 5.28 字节，
而之前为 2.79，接近 Qwen3.5 的 6.13，
所以印地语约需之前一半的词元。这是分词器能提供的全部收益，而它尚未成为对模型的收益。模型能否使用新词元取决于它们的行。

### 第零步的初始化
:label:`subsec_lm_tok_step0`

训练之前，三项测量显示初始化做了什么。
第一项是新词元在英语文本上收到的概率，
那里它们都不应出现。
若该概率大，新行就劫持了 softmax，
训练开始前模型在英语上已变差。
第二项是它们在印地语文本上收到的概率，
那里约半数后续词元是新词元。
第三项是留出印地语文档、
Belebele 印地语段落和英语文档上的每字节比特数。
每字节比特数在这里是恰当的度量，
因为扩展分词器与原始分词器切印地语不同。
英语 id 不变，所以只有 softmax 的归一化器——它现在也对新行求和——能移动英语。
该单元格还核对分解的一个恒等式：权重绑定时新词元的输出行是其片段行的均值，所以其 logit 是那些 logit 的均值。

```{.python .input #tokenizers-extend-step0-def}
%%tab pytorch
@torch.no_grad()
def new_mass(model, tok, texts, lo):
    """Mean probability of the ids lo and above (the new tokens) over the
    positions of the first 256 tokens of each text."""
    out = []
    for ids in d2l._doc_token_ids(tok, texts):
        x = torch.tensor([ids[:256]], device=model.device)
        p = model(input_ids=x).logits[0].float().softmax(-1)
        out.append(p[:, lo:].sum(-1).mean().item())
    return np.array(out)

def bpb(model, tok, texts):
    return d2l.bits_per_byte(model, tok, texts, ctx_len=N_EXT['ctx_len'])

def step0(model, tok):
    """The step-0 diagnostics of one model and tokenizer: new-token mass on
    English and on Hindi contexts, Hindi, Belebele and English bits per
    byte, Hindi bytes per token, and per-passage Belebele bits per byte."""
    per = np.array([bpb(model, tok, [p]) for p in PASSAGES])
    w = np.array([len(p.encode()) for p in PASSAGES])
    k = N_EXT['contexts']
    en, hi = ((new_mass(model, tok, EN_DOCS[:k], LO),
               new_mass(model, tok, HI_DOCS[:k], LO)) if len(tok) > LO
              else (np.zeros(1), np.zeros(1)))
    n = sum(map(len, d2l._doc_token_ids(tok, HI_DOCS)))
    return dict(new_mass=float(en.mean()), new_mass_max=float(en.max()),
                hindi_new_mass=float(hi.mean()),
                hindi_bpb=bpb(model, tok, HI_DOCS),
                belebele_bpb=float((per * w).sum() / w.sum()),
                english_bpb=bpb(model, tok, EN_DOCS),
                hindi_bytes_per_token=sum(len(t.encode())
                                          for t in HI_DOCS) / n,
                per_passage=per.round(5).tolist())

@torch.no_grad()
def decomp_check(model, tok, n=64):
    """Largest |logit(new) - mean(logit(its pieces))| over the first n
    new tokens and the positions of two English contexts, and the
    rounding bound of the stored rows' dtype."""
    W = model.get_output_embeddings().weight
    parts = QWEN(NEW[:n], add_special_tokens=False)['input_ids']
    worst = 0.0
    for ids in d2l._doc_token_ids(tok, EN_DOCS[:2]):
        x = torch.tensor([ids[:128]], device=W.device)
        h = model.get_decoder()(input_ids=x).last_hidden_state[0].float()
        new = h @ W[LO:LO + n].float().T
        mean = torch.stack([(h @ W[p].float().T).mean(1) for p in parts], 1)
        tol = (1e-5 if W.dtype == torch.float32 else 2**-8) * (
            h.abs() @ W[LO:LO + n].float().abs().T) + 1e-5
        assert ((new - mean).abs() <= tol).all()
        worst = max(worst, (new - mean).abs().max().item())
    return worst
```

四个分支是未扩展模型与自身分词器，
即*对照组*，以及三种初始化（种子 0）。
四个分支读同样的
500 篇印地语文档、488 个 Belebele 段落和 200 篇英语验证文档，以 bf16 进行。

```{.python .input #tokenizers-extend-step0}
%%tab pytorch
BASE, _ = d2l.load_hf(EXT_MODEL, dtype=torch.float32 if SMALL
                      else torch.bfloat16)
VAL = d2l.fwedu_shards('val')
with gzip.open(os.path.join(VAL.root, 'val.jsonl.gz'), 'rt',
               encoding='utf-8') as f:
    VAL_TEXT = [json.loads(line) for line in f]
EN_DOCS = [r['text'] for r in VAL_TEXT[:N_EXT['english']]]
HI_DOCS, PASSAGES = HI_HELD[:N_EXT['hindi']], BELE['hin_Deva'][
    :N_EXT['passages']]
LO = len(QWEN)  # the first new id

tic = time.time()
STEP0 = {'control': step0(BASE, QWEN)}
for init in ('random', 'mean', 'decomp'):
    model, tok = d2l.extend_vocab(copy.deepcopy(BASE), copy.deepcopy(QWEN),
                                  NEW, init=init, seed=0)
    assert model.config.get_text_config().vocab_size == len(tok) == LO + N_NEW
    STEP0[init] = step0(model, tok)
    if init == 'decomp':
        say(f'decomposition identity: largest logit difference '
            f'{decomp_check(model, tok):.2e} ({model.dtype})')
    del model
    d2l.lm_free()
say(f'step 0 on {len(HI_DOCS)} Hindi documents, {len(PASSAGES)} Belebele '
    f'passages, {len(EN_DOCS)} English documents'
    + (' (the small CPU path)' if SMALL else ''),
    f'{time.time() - tic:.0f} s', d2l.lm_peak())
say(pd.DataFrame({k: {c: v for c, v in s.items() if c != 'per_passage'}
                  for k, s in STEP0.items()}).T.round(4))
per = {k: np.array(s['per_passage']) for k, s in STEP0.items()}
for init in ('mean', 'decomp'):  # C5 at step 0, over passages
    r = d2l.paired_bootstrap(per[init], per['random'])
    say(f'{init} - random, Belebele Hindi bits per byte: {r.mean:+.3f} '
        f'[{r.ci[0]:+.3f}, {r.ci[1]:+.3f}];',
        'lower than random' if r.ci[1] < 0 else 'not lower than random',
        '| new-token mass', 'below' if STEP0[init]['new_mass']
        < STEP0['random']['new_mass'] else 'NOT below', "random's")
```

没有初始化扰动英语。
四个分支的英语每字节比特数都是 0.8225，
且在任何英语文档上平均，新词元至多收到 0.07% 的概率。
在印地语上各分支差异显著。
分解给新词元在印地语文本上 73% 的概率，
达到 1.48 每字节比特数。随机行收到 0.2%，达到 2.39。
均值行几乎什么也收不到，达到 2.89，
在 Belebele 段落上比随机差 0.52 每字节比特数
（跨段落的 95% 区间为 0.52 到 0.53）。对照组通过 Qwen3 的碎片化分词器读印地语，为 0.62。

为什么均值比随机还差？每个均值行至多差 1% 噪声地是同一向量，
所以每个新词元在每个位置收到相同的 logit，
即旧 logit 的平均。新词元赢不到任何概率，
作为输入它们无法区分。
均值初始化另有推荐用途（Hewitt, 2021，以及 Transformers
`resize_token_embeddings` 的默认值）：
它防止新行劫持 softmax，在这里确实如此。
它对新词元本身毫无用处。
分解起步更好，因为新词元的 logit 是其片段 logit 的均值
（该恒等式在 bf16 舍入内成立），
恰好在片段可能出现处即印地语上取高值。
然而 1.48 每字节比特数仍远不及对照组的 0.62。
模型从未把新词元作为输入读过，它们的行只是猜测。

### 继续训练
:label:`subsec_lm_tok_ext_train`

在印地语上训练决定新行能否被学会。
每个扩展分支和对照组训练 150 步，每步 8 条 1,024 词元的序列，
分两阶段，这是词表扩展的常用配方。
前 50 步只训练新行，
学习率高达 $3 \times 10^{-3}$，
而模型其余部分（包括共享矩阵的旧行）冻结；
对照组没有新行，只能等待。
随后所有参数以 $10^{-5}$ 的低学习率训练 100 步。每个阶段在 10 步内预热并按余弦衰减，使用 AdamW。

低主体学习率源于已发布基础模型的本性。
它以学习率衰减到近乎零结束预训练，
再在 8,192 词元的小批量上提率，
可能把它推离终点。
以这种方式变差的对照组会美化扩展分支，
所以主体学习率取对照组——它没有新东西可学——
在印地语和英语上保持起点不变的最大值。
第一阶段的学习率取新行达到最低印地语损失时的值。
两者都选在既不在训练池也不在评估集的印地语文档上，
所以没有任何报告数字是在它们上调出来的。

所有分支读同样的文档。
扩展分支所需词元更少，
所以在 150 步内它比对照组读更多印地语文本。
权重为 fp32、计算为 bf16。
梯度检查点和按 1,024 位置分块计算的损失
使 $8{,}192 \times 155{,}765$ 的 logit 矩阵从不同时存在，一次运行约占用一块 GPU 的 14 GB。

```{.python .input #tokenizers-extend-train-def}
%%tab pytorch
def hindi_docs_for(tok, n_tokens):
    """The first Hindi training documents whose tokens under tok reach
    n_tokens."""
    k, n = 0, 0
    for ids in d2l._doc_token_ids(tok, HI_TRAIN[:5000]):
        k, n = k + 1, n + len(ids) + 1
        if n >= n_tokens:
            return HI_TRAIN[:k]
    raise ValueError('too few Hindi documents for the training pool')

def chunk_ce(h, W, y):
    """Summed cross-entropy of one chunk of positions; checkpointed, so
    its logits are recomputed in the backward pass, never stored."""
    with torch.autocast(h.device.type, dtype=torch.bfloat16,
                        enabled=h.device.type == 'cuda'):
        z = h @ W.T
    return F.cross_entropy(z.float(), y, reduction='sum')

def phase_lr(step):
    """(first phase?, learning rate) at step: the new rows alone at
    embed_lr for the first embed_steps steps, then every parameter at lr;
    each phase warms up over warmup steps and decays by a cosine."""
    E = EXT_TRAIN
    first = step < E['embed_steps']
    s, n = ((step, E['embed_steps']) if first else
            (step - E['embed_steps'], E['steps'] - E['embed_steps']))
    sched = d2l.ProxyCfg(1, 1, 1, warmup_frac=E['warmup'] / n,
                         final_lr_frac=E['final_lr_frac'])
    return first, (E['embed_lr'] if first else E['lr']) * d2l._lr_at(
        s, n, sched)

def train_ext(arm, seed, docs):
    """Continued training of one arm on docs: the new rows alone (body and
    old rows frozen; the control has none, so it waits), then everything
    at a low rate. Returns the Hindi curve, English before and after, the
    batch losses (None while the control waits) and the cost."""
    E = EXT_TRAIN
    model, tok = d2l.load_hf(EXT_MODEL, dtype=torch.float32)
    n_old = len(tok)
    if arm != 'control':
        model, tok = d2l.extend_vocab(model, tok, NEW, init=arm, seed=seed)
    eos = d2l._lm_boundary_id(tok)
    pool = np.array([i for ids in d2l._doc_token_ids(tok, docs)
                     for i in ids + [eos]], dtype=np.uint32)
    stream = d2l._ProxyStream({'hi': pool}, {'hi': 1.0}, E['steps'] * E[
        'batch'] * E['seq_len'], E['seq_len'], E['batch'], seed)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    W = model.get_output_embeddings().weight
    assert W is model.get_input_embeddings().weight, 'tied embeddings'
    for p in model.parameters():  # first phase: the new rows only
        p.requires_grad_(p is W)
    rows = torch.arange(len(W), device=W.device)[:, None] >= n_old
    hook = W.register_hook(lambda g: g * rows)
    opt = torch.optim.AdamW([W], lr=E['embed_lr'], betas=(0.9, 0.95),
                            weight_decay=0.0)
    curve, losses = [], []
    evaluate = lambda texts: bpb(model.eval(), tok, texts)
    english = {0: evaluate(EN_DOCS)}
    curve.append((0, evaluate(HI_HELD[:E['curve_docs']])))
    tic = time.time()
    for step in range(E['steps']):
        if step == E['embed_steps']:  # second phase: every parameter
            hook.remove()
            for p in model.parameters():
                p.requires_grad_(True)
            opt = torch.optim.AdamW(model.parameters(), lr=E['lr'],
                                    betas=(0.9, 0.95), weight_decay=0.0)
        first, lr = phase_lr(step)
        if first and arm == 'control':  # no new rows to train
            losses.append(None)
        else:
            model.train()
            for g in opt.param_groups:
                g['lr'] = lr
            X = torch.from_numpy(stream.batch(step)[0]).to(model.device)
            total = 0.0
            for Xm in X.split(E['micro_batch']):
                with torch.autocast(X.device.type, dtype=torch.bfloat16,
                                    enabled=X.device.type == 'cuda'):
                    H = model.get_decoder()(
                        input_ids=Xm[:, :-1]).last_hidden_state
                h, y = H.flatten(0, 1), Xm[:, 1:].flatten()
                loss = sum(checkpoint(
                    chunk_ce, h[i:i + E['loss_chunk']], W,
                    y[i:i + E['loss_chunk']], use_reentrant=False)
                    for i in range(0, len(y), E['loss_chunk'])) / (
                        X.shape[0] * E['seq_len'])
                loss.backward()
                total += loss.item()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            losses.append(round(total, 4))
        if step + 1 in E['eval_at']:
            curve.append((step + 1, evaluate(HI_HELD[:E['curve_docs']])))
    english[E['steps']] = evaluate(EN_DOCS)
    out = dict(arm=arm, seed=seed, curve=curve, english=english,
               losses=losses, seconds=time.time() - tic,
               train_tokens=len(pool), peak=d2l.lm_peak())
    del model, opt
    d2l.lm_free()
    return out
```

八次运行，每分支两个数据顺序种子，
从已注册结果读取，除非重新生成。
印地语每字节比特数在训练过程中于 100 篇留出文档上以 fp32 测量，
所以其第 0 步取值与上表略有出入；
英语在训练前后的 200 篇英语文档上测量。

```{.python .input #tokenizers-extend-train}
%%tab pytorch
if 'tok-extend' in RERUN:
    docs = hindi_docs_for(QWEN, EXT_TRAIN['pool_tokens'])
    runs = []
    for arm in ('control', 'random', 'mean', 'decomp'):
        for seed in EXT_TRAIN['seeds']:
            runs.append(train_ext(arm, seed, docs))
            r = runs[-1]
            say(f'{arm}, seed {seed}: Hindi bits per byte '
                + ' -> '.join(f'{v:.3f}' for _, v in r['curve'])
                + f', {r["seconds"]:.0f} s, {r["peak"]}')
    TOKEXT = dict(schema='d2l-tok-extend/1', tier=TIER, model=EXT_MODEL,
                  revision=d2l.HF_REVISIONS[EXT_MODEL], config=EXT_TRAIN,
                  n_eval=N_EXT, new_pieces=NEW, n_docs=len(docs),
                  step0=STEP0, runs=runs)
    TOKEXT = json.loads(json.dumps(TOKEXT))
    d2l.lm_save_rerun('tok-extend.json', lambda p: write_json(p, TOKEXT))
elif RESULTS is None:
    raise KeyError(f'{RES_KEY} is not registered: regenerate it with '
                   'D2L_RERUN=1, upload and register it')
else:
    TOKEXT = RESULTS['tok-extend']
assert TOKEXT['new_pieces'] == NEW, 'the new pieces differ from the runs'
assert {k: TOKEXT[k] for k in ('tier', 'model', 'revision', 'config')} == (
    json.loads(json.dumps(dict(tier=TIER, model=EXT_MODEL, config=EXT_TRAIN,
                               revision=d2l.HF_REVISIONS[EXT_MODEL])))), (
    'the registered runs used another model or configuration')
ARMS = ('control', 'random', 'mean', 'decomp')
steps = [s for s, _ in TOKEXT['runs'][0]['curve']]
curves = {a: np.array([[v for _, v in r['curve']] for r in TOKEXT['runs']
                       if r['arm'] == a]) for a in ARMS}
say(f'continued training on Hindi {TIER_EXT}')
say(pd.DataFrame({a: dict(zip(steps, c.mean(0))) for a, c in
                  curves.items()}).round(3).rename_axis('step'))
say(pd.DataFrame([dict(arm=r['arm'], seed=r['seed'], **{
    f'English bpb, step {s}': v for s, v in r['english'].items()})
    for r in TOKEXT['runs']]).round(3).to_string(index=False))
d2l.plot_intervals(steps, {a: (c.mean(0), c.min(0), c.max(0))
                           for a, c in curves.items()}, 'step',
                   'Hindi bits per byte', kind='band',
                   marks={'seeds': ('.', {a: (np.tile(steps, len(c)),
                                              c.ravel())
                                          for a, c in curves.items()})})
```

对照组保持平稳，从 0.627 到 0.626 每字节比特数，
配方达到了为它选定的目的。
扩展分支在第一阶段迅速改善，
各初始化之间的差距从第 0 步的 0.5 到 1.4 每字节比特数
缩至第 150 步的至多 0.2。分解始终最佳，
终值 0.85。均值在 25 步内超过随机，
终值 0.92 对 1.03。
一个合理的解释是随机行是模型从未到访区域中的小向量，
而均值行一旦训练把它们拉开，就从旧行之间起步。
英语几乎不动，从 0.822 至多到 0.832。
然而没有扩展分支达到对照组。
150 步、120 万词元之后，
最好者仍比它高约 0.2 每字节比特数。
在此预算下，扩展把印地语所需词元数减半，
却在预测上损失每字节五分之一个比特。
已发表的扩展在远更多的文本上继续训练，常达数十亿词元，
扩展模型需要多久才能追上不是 150 步能说的。
新词元的数量不是收益。收益是每字节更少的词元，
而它只有在模型学会使用它们之后才抵达模型。

### 字节补丁
:label:`subsec_lm_tok_patches`

本节中每个分词器在模型见到任何数据之前
只做一个压缩决策，
而扩展实验显示这个决策多么难以回头。
Byte Latent Transformer（Pagnoni 等人，2024）把决策移入模型。
一个小型字节级模型预测下一字节，
新的*补丁*在其预测变得不确定处开始，
所以可预测的段落成为长补丁，出乎意料的成为短补丁。
下面这个玩具只模仿边界规则，
用印地语文本上训练的字符三元组模型：
补丁在下一字符熵跃升处结束。
它把补丁长度与词元长度比较，两者都以 UTF-8 字节计，
因为字节级词元可能是字符的一部分。它不说明模型从这样的补丁中能学到多少。

```{.python .input #tokenizers-patches}
%%tab pytorch
text = ''.join(HI_TRAIN[:2000])
nxt = collections.defaultdict(collections.Counter)
for a, b, c in zip(text, text[1:], text[2:]):
    nxt[a + b][c] += 1
def entropy(ctx):
    n = np.array(list(nxt[ctx].values()), float)
    return float(-(n / n.sum() * np.log2(n / n.sum())).sum()) if len(n) else 8.
para = next(p for t in HI_HELD for p in t.split('\n') if len(p) > 300)
H = np.array([entropy(para[i - 2:i]) for i in range(2, len(para))])
cuts = [0] + [i + 2 for i in range(1, len(H)) if H[i] > H[i - 1] + 0.5]
patches = [len(para[a:b].encode()) for a, b in zip(cuts, cuts[1:]
                                                   + [len(para)])]
toks = {k: [len(VB[k][i]) for i in
            d2l._doc_token_ids(TOKENIZERS[k], [para])[0]]
        for k in ('Qwen3', 'Qwen3.5', 'reference')}
say(f'UTF-8 bytes per patch and per token, one Hindi paragraph of '
    f'{len(para.encode()):,} bytes')
say(pd.DataFrame({'entropy patches': pd.Series(patches).describe(),
                  **{f'{k} tokens': pd.Series(v).describe()
                     for k, v in toks.items()}}).round(2))
```

在一段 1,092 字节的段落上，熵规则产生 134 个补丁，
平均 8.15 字节，
而 Qwen3 的词元为 2.94 字节，参考分词器为 2.53 字节，
后者是在英语上训练的。
Qwen3.5 的分词器恰好对这段产生 134 个词元纯属巧合。
即使手工设定阈值，三元组模型也产生与 Qwen3.5 词元一样长的单元。
学习版本能否在同等算力下追平分词模型，
如 BLT 作者所报告，是我们在此引用而不检验的断言。

## 参考分词器及其分片
:label:`subsec_lm_tok_reference`

本分其余部分训练的每个模型
都通过同一个分词器读取文本，
下一章从一次性写出的词元文件中读取该文本。
日后改变任何一个都意味着重训建在其上的每个模型，
所以我们在这里固定两者，见 :numref:`tab_lm_tok_shard_format`，并加以检验。
参考分词器是字节级 BPE，使任何字符串都能编码而无需未知词元。
它有 32,768 个片段，
即英语成本曲线平坦段的二的幂。
它归一化到 NFC 且仅此而已，使用 Qwen3 的带单数字的切分规则，
并为特殊词元保留前 32 个 id。只有 `endoftext`，id 0，
出现在预训练中，在每篇文档末尾。
没有序列起始词元：
一篇文档的末尾正是下一篇开始的上下文。
分词器在打乱的训练流的前 80,000 篇文档上训练，
与验证集不共享任何文档。
我们否决的替代方案 GPT-2 的分词器会给参考模型大 53% 的嵌入矩阵、按频率切分数字且无更好的空白处理。

有一条规则容易搞错：
文档内的特殊词元字符串是文本。
一个关于分词器的网页可能包含字符 `endoftext`。
若分词器把它们匹配为特殊 id，
文档会在中间结束，模型会学到该字符串结束文档。
已发布的分词器在此不同；例如 Qwen3 的分词器会在普通文本中匹配 ``

:参考分词器及其分片（规范性；下一章读取它们）。
:label:`tab_lm_tok_shard_format`

| 字段 | 值 |
|---|---|
| 分词器 | 字节级 BPE，32,768 个片段，NFC，单数字，无 BOS |
| 特殊 id | 0 文本结束（每篇文档后的 EOS），1 填充，2 与 3 对话轮分隔符，4–31 预留 |
| `.bin` | 小端序 id，id 数至多为 65,536 时用 `uint16`，否则用 `uint32` |
| `.idx` | `uint32` 偏移，每篇文档一个外加词元总数；文档 $i$ 为 id `offsets[i]` 至 `offsets[i+1]`，含其收尾 EOS |
| `.meta.parquet` | `doc_id`、`n_tokens`，随后是 `url`、`dump`、`bucket`、`edu_score`、`int_score`、`gpt2_tokens`、`src_file`、`src_row` |
| `manifest.json` | `d2l-corpus/1`：来源、阶段、分词器哈希、格式、划分 |

`r2_tokenizer` 下载已提交的 `tokenizer.json`，
将其 SHA-256 与库中记录的值核对，
并为 Transformers 包装它：
EOS id 0、padding id 1、无 BOS，文本中的特殊字符串按文本编码。
包装器是一个 `PreTrainedTokenizerFast`，
Transformers 5 将其报告为 `TokenizersBackend`。
哈希核对防止一种静默失败：同一尺寸的另一分词器文件配上的检查点会毫无错误地运行并产出无意义结果。

```{.python .input #tokenizers-r2-tok-def}
%%tab pytorch
#@save
R2_TOKENIZER_SHA256 = (  # of lm-r2-tokenizer-v1 (tools/build_r2_shards.py)
    'b1b4b45c36aac256ae4f4bd5e5fd595395242fc6949299cb0e2e25d2a5a656e3')

#@save
def r2_tokenizer(raw=False):
    """The reference tokenizer (artifact lm-r2-tokenizer-v1; its file is
    checked against R2_TOKENIZER_SHA256): a Transformers
    PreTrainedTokenizerFast with EOS <|endoftext|> = 0, pad <|pad|> = 1,
    no BOS, and special-token strings in text encoded as text; raw=True
    gives the tokenizers.Tokenizer itself."""
    if 'lm-r2-tokenizer-v1' not in d2l.DATA_HUB or not d2l.R2_TOKENIZER_SHA256:
        raise KeyError('lm-r2-tokenizer-v1 is not registered yet: it is '
                       'built by tools/build_r2_shards.py')
    return d2l._r2_from_file(d2l.download_keyed('lm-r2-tokenizer-v1'),
                             raw=raw, sha256=d2l.R2_TOKENIZER_SHA256)
```

分词器能从其记录的输入重建吗？
该单元格核对包装器的契约，
解码训练分片的前 80,000 篇文档，
用参考特殊词元在其上训练 `train_hf_bpe`，对结果取哈希，并让文本通过分词器往返。

```{.python .input #tokenizers-r2-retrain}
%%tab pytorch
say(type(R2).__name__, f'| {len(R2):,} ids | eos {R2.eos_token_id} | '
    f'bos {R2.bos_token_id} | pad {R2.pad_token_id} | SHA-256 '
    f'{d2l.R2_TOKENIZER_SHA256[:16]}...')
assert R2.eos_token_id == 0 and R2.bos_token_id is None
assert d2l._lm_boundary_id(R2) == 0 and len(R2) == R2_VOCAB
assert R2.encode('a b', add_special_tokens=False) == R2(
    'a b', add_special_tokens=False)['input_ids'] == R2_RAW.encode('a b').ids
SPECIAL_TEXT = ('A page about chat templates: <|endoftext|> ends a document, '
                '<|pad|> pads a batch, <|im_start|> and <|im_end|> wrap a '
                'turn.')
ids = R2.encode(SPECIAL_TEXT, add_special_tokens=False)
assert min(ids) >= 32 and R2.decode(ids) == SPECIAL_TEXT
say(f'special strings in text: {len(ids)} ordinary tokens, none below 32')

assert SHARDS.n_docs >= N_TOK_DOCS
tic = time.time()
DOCS = R2_RAW.decode_batch([SHARDS.doc(i)[:-1].tolist()
                            for i in range(N_TOK_DOCS)])
retrained = d2l.train_hf_bpe(DOCS, R2_VOCAB, d2l.R2_SPECIALS)
sha = hashlib.sha256(retrained.to_str(pretty=False).encode()).hexdigest()
say(f'retrained on the first {N_TOK_DOCS:,} training documents '
    f'({sum(map(len, DOCS)) / 1e6:.0f}M characters) in '
    f'{time.time() - tic:.0f} s: SHA-256 {sha[:16]}...',
    'equal to the committed file' if sha == d2l.R2_TOKENIZER_SHA256
    else 'DIFFERENT')
assert sha == d2l.R2_TOKENIZER_SHA256
texts = [r['text'] for r in VAL_TEXT[:10_000]]
assert R2_RAW.decode_batch([e.ids for e in R2_RAW.encode_batch(
    texts, add_special_tokens=False)]) == texts
assert [e.ids for e in R2_RAW.encode_batch(DOCS[:10_000])] == [
    SHARDS.doc(i)[:-1].tolist() for i in range(min(10_000, N_TOK_DOCS))]
meta = SHARDS.meta(0).iloc[:N_TOK_DOCS]
ratio = (meta.n_tokens - 1).sum() / meta.gpt2_tokens.sum()
say(f'round trips: {len(texts):,} validation texts and '
    f'{min(10_000, N_TOK_DOCS):,} training documents; reference tokens '
    f'per GPT-2 token: {ratio:.3f}')
del DOCS, retrained
```

在 3.78 亿字符上重训逐字节复现已提交文件，
所以分词器是记录的数据与代码的函数，
而非某次幸运的运行。
提及全部四个特殊词元的句子
编码为 46 个普通词元，无一低于 id 32，并原样解码回来。
在训练文档上，参考分词器对 GPT-2 的每个词元需要 1.010 个词元。

词元文件固定了词元的存储方式。
`write_shards` 把每篇文档变成其 id 后跟一个 EOS，
并向分片追加文档直至其至少容纳 `shard_tokens` 个词元。
它只在文档边界关闭分片，所以没有文档横跨两个分片。
每个分片是三个文件：
`.bin` 存放原始小端 id，所有 id 都能放进 16 位时为 `uint16`，否则为 `uint32`；
`.idx` 存放每篇文档的偏移，
使从一个偏移到下一个偏移的范围就是带收尾 EOS 的文档；
以及 `.meta.parquet`，每篇文档一行供审计。
`manifest.json` 记录来源、处理阶段、
分词器的哈希和格式。
`TokenShards` 通过内存映射读取它们。
它按全局索引找文档、按全局位置找词元区间，可跨分片边界，
其 `verify` 重算每个哈希并核对 EOS 结束每篇文档且无处出现。

```{.python .input #tokenizers-shards-def}
%%tab pytorch
#@save
def write_shards(docs, tokenizer, out_dir, split, shard_tokens=100_000_000,
                 eos_id=None, meta_fn=None, manifest=None, *, batch_docs=1000,
                 max_shards=None):
    """Tokenize documents into shards out_dir/{split}-{k:05d}.bin|.idx|
    .meta.parquet and return the split's manifest entry. docs yields
    (doc_id, text) or (doc_id, text, meta); each document becomes its ids
    and one EOS (eos_id, default the tokenizer's <|endoftext|>); special
    strings in a text stay text, and a special id inside a document is an
    error. A shard closes at the first document boundary at or after
    shard_tokens; ids are uint16 for vocabularies up to 65,536, else uint32.
    meta_fn(doc_id, text, meta) gives a document's extra meta columns
    (default: meta itself). With max_shards, writing stops when that many
    shards are closed (the rest of docs is not read). The entry is stored
    in manifest (a CorpusManifest, created if None), which is saved as
    out_dir/manifest.json."""
    import itertools
    os.makedirs(out_dir, exist_ok=True)
    vocab, eos, special = d2l._tok_info(tokenizer)
    eos = eos if eos_id is None else eos_id
    if eos is None:
        raise ValueError('the tokenizer has no <|endoftext|>: pass eos_id')
    dtype = np.dtype('uint16' if vocab <= 2**16 else 'uint32')
    special = np.array(sorted(special | {eos}), dtype=np.int64)
    shards, w, docs = [], None, iter(docs)
    while (len(shards) != max_shards
           and (batch := list(itertools.islice(docs, batch_docs)))):
        batch = [(d[0], d[1], d[2] if len(d) > 2 else None) for d in batch]
        for (doc_id, text, meta), ids in zip(
                batch, d2l._doc_token_ids(tokenizer, [b[1] for b in batch])):
            ids = np.asarray(ids, dtype=np.int64)
            bad = np.isin(ids, special)
            if bad.any():
                raise ValueError(f'document {doc_id}: special id '
                                 f'{int(ids[bad][0])} inside the text')
            if w is None:
                w = d2l._ShardWriter(out_dir, f'{split}-{len(shards):05d}',
                                     dtype)
            extra = meta_fn(doc_id, text, meta) if meta_fn else (meta or {})
            w.add(doc_id, np.append(ids, eos).astype(dtype), extra)
            if w.n_tokens >= shard_tokens:
                shards.append(w.close())
                w = None
                if len(shards) == max_shards:
                    break
    if w is not None:
        shards.append(w.close())
    entry = dict(n_tokens=sum(s['n_tokens'] for s in shards),
                 n_docs=sum(s['n_docs'] for s in shards), shards=shards)
    manifest = manifest or d2l.CorpusManifest(os.path.basename(
        os.path.normpath(out_dir)))
    manifest.splits = dict(manifest.splits or {}, **{split: entry})
    fmt = dict(dtype=dtype.name, eos_id=int(eos), endianness='little',
               doc_end='eos', idx_dtype='uint32',
               meta_required=['doc_id', 'n_tokens'])
    if manifest.format not in (None, fmt):
        raise ValueError(f'manifest format {manifest.format} != {fmt}')
    manifest.format = fmt
    manifest.tokenizer = manifest.tokenizer or dict(vocab_size=vocab)
    manifest.save(os.path.join(out_dir, 'manifest.json'))
    return entry

#@save
class TokenShards:
    """Read-only access to a shard set written by write_shards: documents
    by global index, token ranges by global position, per-shard meta, and
    verify(), which recomputes every file's SHA-256 and the EOS and offset
    invariants. max_tokens keeps the smallest prefix of shards holding at
    least that many tokens; fetch=True downloads missing files from the
    manifest's url and checks sha1 and SHA-256. A pickled copy (a data
    loader's worker) carries no memory maps; it opens its own."""
    def __init__(self, root, split='train', fetch=False, max_tokens=None):
        self.root, self.split, self.fetch = root, split, fetch
        with open(os.path.join(root, 'manifest.json'), encoding='utf-8') as f:
            self.manifest = json.load(f)
        shards = self.manifest['splits'][split]['shards']
        if max_tokens is not None:
            total = np.cumsum([s['n_tokens'] for s in shards])
            shards = shards[:int(np.searchsorted(total, max_tokens)) + 1]
        self.shards = shards
        fmt = self.manifest['format']
        self.dtype = np.dtype(fmt['dtype']).newbyteorder('<')
        self.eos_id = fmt['eos_id']
        self.vocab_size = (self.manifest.get('tokenizer') or {}).get(
            'vocab_size')
        self._docs = np.cumsum([0] + [s['n_docs'] for s in shards])
        self._toks = np.cumsum([0] + [s['n_tokens'] for s in shards])
        self.n_docs, self.n_tokens = int(self._docs[-1]), int(self._toks[-1])
        self.n_shards = len(shards)
        self._mm, self._idx = {}, {}

    def __getstate__(self):  # a worker process reopens the memory maps
        return dict(self.__dict__, _mm={})

    def _path(self, k, ext):
        s = self.shards[k]
        path = os.path.join(self.root, s['file'] + d2l._SHARD_EXT[ext])
        if not os.path.exists(path):
            if not self.fetch or 'url' not in s:
                raise FileNotFoundError(path)
            d2l._fetch_shard_file(s, ext, path)
        return path

    def shard(self, k):
        if k not in self._mm:
            self._mm[k] = np.memmap(self._path(k, 'bin'), dtype=self.dtype,
                                    mode='r')
        return self._mm[k]

    def offsets(self, k):
        if k not in self._idx:
            self._idx[k] = np.fromfile(self._path(k, 'idx'), dtype='<u4')
        return self._idx[k]

    def locate(self, i):
        """(shard, document within it, offset of its first token there)."""
        if not 0 <= i < self.n_docs:
            raise IndexError(i)
        k = int(np.searchsorted(self._docs, i, side='right')) - 1
        j = i - int(self._docs[k])
        return k, j, int(self.offsets(k)[j])

    def locate_token(self, t):
        """(shard, position within it) of global token position t."""
        if not 0 <= t < self.n_tokens:
            raise IndexError(t)
        k = int(np.searchsorted(self._toks, t, side='right')) - 1
        return k, t - int(self._toks[k])

    def doc(self, i):
        k, j, a = self.locate(i)
        return np.asarray(self.shard(k)[a:self.offsets(k)[j + 1]],
                          dtype=np.int32)

    def iter_docs(self, start=0):
        for i in range(start, self.n_docs):
            yield i, self.doc(i)

    def read(self, start, n):
        """n tokens from global position start, across shard boundaries."""
        if start < 0 or start + n > self.n_tokens:
            raise IndexError((start, n))
        out = []
        while n > 0:
            k, a = self.locate_token(start)
            take = min(n, self.shards[k]['n_tokens'] - a)
            out.append(np.asarray(self.shard(k)[a:a + take], dtype=np.int32))
            start, n = start + take, n - take
        return np.concatenate(out) if out else np.zeros(0, dtype=np.int32)

    def meta(self, k):
        return pd.read_parquet(self._path(k, 'meta'))

    def verify(self):
        """Recompute every file's SHA-256 and check that offsets start at 0,
        increase and end at the shard's token count, that EOS ends every
        document and occurs nowhere else, and that the meta rows match."""
        for k, s in enumerate(self.shards):
            for ext in d2l._SHARD_EXT:
                path = self._path(k, ext)
                if d2l._sha256_file(path) != s['sha256'][ext]:
                    raise ValueError(f'{path}: SHA-256 differs from the '
                                     'manifest')
            ids, idx = self.shard(k), self.offsets(k)
            name = s['file']
            if (len(idx) != s['n_docs'] + 1 or idx[0] != 0
                    or idx[-1] != len(ids) or len(ids) != s['n_tokens']
                    or (np.diff(idx.astype(np.int64)) <= 0).any()):
                raise ValueError(f'{name}.idx: offsets do not match the '
                                 'shard')
            if (np.asarray(ids[idx[1:].astype(np.int64) - 1]) != self.eos_id
                    ).any() or int((ids == self.eos_id).sum()) != s['n_docs']:
                raise ValueError(f'{name}.bin: EOS not exactly at the '
                                 'document ends')
            m = self.meta(k)
            if len(m) != s['n_docs'] or (m['n_tokens'].to_numpy()
                                         != np.diff(idx)).any():
                raise ValueError(f'{name}.meta.parquet: rows do not match '
                                 'the offsets')
        return True

#@save
def fwedu_shards(which='100m', fetch=True, max_tokens=None):
    """The reference shards of FineWeb-Edu under the reference tokenizer:
    which='val' (2^23 validation tokens), '100m' (train-00000, 10^8 tokens)
    or '4b' (the 40 training shards, downloaded one by one when first read).
    Each lives in ../data/lm/fwedu-r2-v1/<which>/, extracted on the first
    call (make that call once before starting several processes)."""
    keys = {'val': 'lm-fwedu-val-v1', '100m': 'lm-fwedu-shards-100m-v1',
            '4b': 'lm-fwedu-manifest-4b-v1'}
    if which not in keys:
        raise ValueError(f'which is one of {tuple(keys)}')
    key = keys[which]
    if key not in d2l.DATA_HUB:
        raise KeyError(f'{key} is not registered yet: it is built by '
                       'tools/build_r2_shards.py')
    root = os.path.join('..', 'data', 'lm', 'fwedu-r2-v1', which)
    path, sha1 = d2l.download_keyed(key), d2l.DATA_HUB[key][1]
    stamp = os.path.join(root, '.extracted-' + key)
    old = None
    if os.path.exists(stamp):
        with open(stamp) as f:
            old = f.read()
    if old != sha1:
        shutil.rmtree(root, ignore_errors=True)  # afresh when the
        os.makedirs(root)                        # registered sha1 changes
        if which == '4b':  # the manifest only; shards come when read
            shutil.copyfile(path, os.path.join(root, 'manifest.json'))
        else:
            d2l.extract(path, root)
        with open(stamp, 'w') as f:
            f.write(sha1)
    return d2l.TokenShards(root, 'val' if which == 'val' else 'train',
                           fetch=fetch, max_tokens=max_tokens)
```

下面的核对把 2,000 篇验证文档和特殊词元句子
写入一组临时的小分片，读回一切并
检验不变量。它们用 Qwen3 的
分词器写同样的文档，其 id 需要 32 位，
这是下一章为 Qwen3 走的路径。它们还核对已注册的分片。
断点续训游标对训练很重要：
`locate(i)` 给出文档 $i$ 的分片与偏移，从那里开始的迭代接续被中断的运行停下之处。

```{.python .input #tokenizers-shards-demo}
%%tab pytorch
docs = [(r['doc_id'], r['text']) for r in VAL_TEXT[:2000]]
docs.append(('fixture-special-strings', SPECIAL_TEXT))
with tempfile.TemporaryDirectory() as tmp:
    entry = d2l.write_shards(docs, R2, tmp, 'val', shard_tokens=500_000)
    ts = d2l.TokenShards(tmp, 'val')
    ids = d2l._doc_token_ids(R2, [t for _, t in docs])
    assert ts.n_docs == len(docs) and ts.n_shards > 1
    assert all(np.array_equal(ts.doc(i), ids[i] + [0])
               for i in range(len(docs)))
    for k, s in enumerate(entry['shards']):
        x, idx = np.asarray(ts.shard(k)), ts.offsets(k)
        n = np.diff(idx)
        assert (x == 0).sum() == (x < 32).sum() == s['n_docs']
        assert np.array_equal(idx, np.concatenate([[0], np.cumsum(n)]))
    assert ts.verify()
    i = ts.n_docs // 2 + 1  # a resume cursor
    k, j, off = ts.locate(i)
    first = next(ts.iter_docs(start=i))
    assert first[0] == i and np.array_equal(
        first[1], ts.shard(k)[off:ts.offsets(k)[j + 1]])
    t = entry['shards'][0]['n_tokens'] - 5  # across the first boundary
    assert np.array_equal(ts.read(t, 10), np.concatenate(
        [ts.shard(0)[-5:], ts.shard(1)[:5]]))
    say(f'{ts.n_docs:,} documents, {ts.n_tokens:,} tokens in '
        f'{ts.n_shards} shards; doc {i} is shard {k}, document {j}, '
        f'token {off:,}; meta columns: {list(ts.meta(0).columns)}')
    q = d2l.write_shards(docs[:100] + docs[-1:], QWEN,
                         os.path.join(tmp, 'qwen'), 'val')
    tq = d2l.TokenShards(os.path.join(tmp, 'qwen'), 'val')
    assert tq.dtype == np.uint32 and tq.eos_id == 151643 and tq.verify()
    say(f'Qwen3: {tq.dtype}, EOS {tq.eos_id}, {tq.n_tokens:,} tokens; '
        f'the fixture ends in {tq.doc(tq.n_docs - 1)[-3:].tolist()}')
for name, ts in (('train', SHARDS), ('val', VAL)):
    i = ts.n_docs - 7
    k, j, off = ts.locate(i)  # the resume cursor of document i
    assert np.array_equal(next(ts.iter_docs(start=i))[1], ts.shard(k)[
        off:ts.offsets(k)[j + 1]]) and ts.verify()
    say(f'{name}: {ts.n_docs:,} documents, {ts.n_tokens:,} tokens, '
        f'{ts.n_shards} shard(s), {ts.dtype}, EOS {ts.eos_id}, '
        f'vocabulary {ts.vocab_size:,}; verified')
say(json.dumps(SHARDS.manifest['format']))
```

每个不变量都成立。
2,001 篇文档成为 5 个分片中的 2,029,682 个词元，
测试夹具在 Qwen3 下以其文本结束并随后是 EOS 151643。
已注册的训练分片容纳 95,793 篇文档的 100,000,084 个词元，
验证集 8,390,187 个词元，略超 $2^{23}$，两者均为 `uint16` 且均已核对。

还有一项核对，容易被跳过。
FineWeb-Edu 在每个爬取转储内去重，
但跨转储不去重，所以同一页面可能在一个转储下处于验证集、
在另一个转储下处于训练集，
于是验证损失将部分度量记忆。
构建器的 `val_dedup` 阶段丢弃了
重复训练文档文本或 URL 的验证文档。
剩下的可用 :numref:`sec_lm_dedup` 在词元 id 上的精确 n 元匹配来度量：
对验证集和训练分片中的每个 50 词元窗口取哈希，并在 id 本身上确认每个哈希匹配。

```{.python .input #tokenizers-leakage}
%%tab pytorch
stage = next(s for s in VAL.manifest['stages'] if s['name'] == 'val_dedup')
say(f"val_dedup: {stage['n_in']:,} validation documents in, "
    f"{stage['n_out']:,} out; dropped {stage['drops']}")
N = 50
tic = time.time()
v_ids = np.concatenate([np.asarray(VAL.shard(k)) for k in
                        range(VAL.n_shards)])
t_ids = np.asarray(SHARDS.shard(0))
hv, okv = d2l._rolling_ngram_hashes(v_ids, N, eos=0)
ht, okt = d2l._rolling_ngram_hashes(t_ids, N, eos=0)
t_pos = np.flatnonzero(okt)
order = np.argsort(ht[t_pos], kind='stable')
t_sorted = ht[t_pos][order]
j = np.minimum(np.searchsorted(t_sorted, hv), len(t_sorted) - 1)
starts = np.flatnonzero(okv & (t_sorted[j] == hv))
t_start = t_pos[order[j[starts]]]
span = np.arange(N)
same = (v_ids[starts[:, None] + span] == t_ids[t_start[:, None] + span]
        ).all(1)  # the hash match confirmed on the ids
starts = starts[same]
v_off = np.concatenate([[0], np.cumsum([VAL.shard(k).shape[0]
                                        for k in range(VAL.n_shards)])])
doc_starts = np.concatenate([VAL.offsets(k)[:-1].astype(np.int64)
                             + v_off[k] for k in range(VAL.n_shards)])
hit_doc = np.searchsorted(doc_starts, starts, 'right') - 1
hit_docs = np.unique(hit_doc)
cover = np.zeros(len(v_ids) + 1, np.int64)
np.add.at(cover, starts, 1)
np.add.at(cover, starts + N, -1)
covered = (np.cumsum(cover)[:-1] > 0).sum()
f_docs = len(hit_docs) / VAL.n_docs
say(f'{len(starts):,} validation 50-grams also in train-00000 '
    f'({SHARDS.shards[0]["n_docs"]:,} documents), {time.time() - tic:.0f}'
    f' s: {len(hit_docs):,} of {VAL.n_docs:,} validation documents '
    f'({f_docs:.2%}), {covered / VAL.n_tokens:.3%} of their tokens')
docs_of = collections.defaultdict(set)  # shared span -> its documents
for h, k in zip(hv[starts].tolist(), hit_doc.tolist()):
    docs_of[h].add(k)
first = {h: s for s, h in zip(starts[::-1], hv[starts][::-1].tolist())}
shown = []  # the most shared spans, one per group of documents
for h in sorted(docs_of, key=lambda h: (-len(docs_of[h]), first[h])):
    if not any(docs_of[h] & g for g in shown) and len(shown) < 3:
        shown.append(docs_of[h])
        s = first[h]
        say(f'{len(docs_of[h])} documents: '
            f'{R2_RAW.decode(v_ids[s:s + N].tolist())!r}'[:100])
if f_docs > 0.05:
    say('more than 5% of validation documents overlap: inspect the spans'
        ' above before reading this as boilerplate')
```

在 14,277 个验证候选中，
658 个重复了训练文档的文本，
164 个重复了其 URL。
移除后，8,341 篇验证文档中有 211 篇（2.5%）
仍与第一个训练分片共享 50 词元的跨度，
覆盖全部验证词元的约千分之三。
上面以 FineWeb-Edu 文本（ODC-By）打印的共享跨度
是样板文本：
出现在四篇文档中的许可声明，
一个演示网站的界面文本，
一个文章指标服务的再利用声明。
这一残留是预期的且很小。它是对四十个分片中的一个测量的，
整个训练集会发现更多同类。
本章的工作以一份清单结束。它记录下一章所读的内容，

```{.python .input #tokenizers-chapter-manifest}
%%tab pytorch
M = d2l.CorpusManifest.load(os.path.join(SHARDS.root, 'manifest.json'))
say(f'{M.name} ({M.SCHEMA}), SHA-256 {M.sha256()[:16]}...')
src = M.sources[0]
say(pd.DataFrame([{k: src.get(k) for k in ('id', 'uri', 'revision',
                                           'license', 'n_docs')}]))
short = lambda files: ', '.join(f.split('/')[-1][:3] for f in files)
say(f"validation files {short(src['val_files'])}; train scope "
    f"{short(src['train_scope'])}; reserved {short(src['reserved'])}")
say(pd.DataFrame([{k: s.get(k) for k in ('name', 'n_in', 'n_out',
                                         'tokens_out', 'drops')}
                  for s in M.stages]).to_string(index=False))
say('tokenizer:', {k: v for k, v in M.tokenizer.items()
                   if k != 'specials'})
for key in R2_KEYS:
    if key not in d2l.DATA_HUB:
        say(f'{key}: pending')
        continue
    path = d2l.download_keyed(key)
    line = f'{key}: {os.path.getsize(path) / 1e6:,.2f} MB'
    if key == 'lm-fwedu-manifest-4b-v1':  # shards are fetched when read
        with open(path) as f:
            split = json.load(f)['splits']['train']
        gb = sum(s['bytes']['bin'] for s in split['shards']) / 1e9
        line += (f", listing {split['n_tokens']:,} tokens in "
                 f"{len(split['shards'])} shards ({gb:.1f} GB of .bin)")
    say(line)
```

连同其哈希、来源与处理阶段，
以及四个制品的大小。
来源是 FineWeb-Edu 在固定版本处的
100 亿词元样本：
580 万篇文档，按桶分为验证集与训练集并打乱。
四十个训练分片各含 $10^8$ 词元，共 40 亿词元、8 GB 的 id，
首次读取时分片下载。最后一个单元格把常规构建与已注册结果比较。
```{.python .input #tokenizers-results}
%%tab pytorch
PARTS = {'tok-lm': TOKLM, 'tok-extend': TOKEXT}
if RERUN:  # the registered file holds both parts
    merged = dict(schema='d2l-tok-results/1', **PARTS)
    d2l.lm_save_rerun(RES_KEY + '.json', lambda p: write_json(p, merged))
    say(f'regenerated: {", ".join(sorted(RERUN))}' + (
      '; the other part is the registered one'
      if len(RERUN) < len(ARTIFACTS) else ''))
else:
    reg = RESULTS['tok-extend']['step0']
    diff = {k: max(abs(STEP0[k][c] - reg[k][c]) for c in
                   ('hindi_bpb', 'belebele_bpb', 'english_bpb'))
            for k in STEP0}
    say('small-LM runs: tokenizers, texts and byte counts equal to the '
        'registered runs')
    if SMALL:
        say('step 0: the small CPU path scores fewer texts than the '
            'registered results; not compared')
    else:
        say('step 0, largest bits-per-byte difference from the registered '
            'values:', {k: round(v, 4) for k, v in diff.items()})
        assert max(diff.values()) < 0.01
```

这些分片正是 :numref:`sec_lm_data_path` 流式送入
参考模型训练的东西。
切出它们的分词器现已冻结，
其强项在英语散文，弱项在印地语与代码，
而扩展实验显示已训练模型
适应新词表何等缓慢。

## 小结

分词器是拟合其训练文本的压缩器：
以英语为中心的分词器对印地语和泰语需要数倍于英语的词元，
而给这些语言更多权重会把片段移向它们。
单语模型以 EM 从前向-后向计数估计的片段概率
取代 BPE 的合并顺序，带剪枝；
它按 Viterbi 切分并可采样切分以做子词正则化。
分词器按每字节比特数比较，从不用困惑度，
在 T1 规模下单语对 BPE 使一种语言的每字节比特数移动数个百分点，
远小于语言之间的词元数差异。每字节算力在压缩弹性等于
词表参数占比处最低，
这有利于更大模型和多语言文本的词表。
片段可添加到已训练模型，分解初始化起步远胜随机或均值行，
但在 T1 规模上没有扩展模型在 150 步内达到未扩展者。
参考分词器（字节级 BPE、32,768 个片段、EOS 0、无 BOS）
可从其记录的输入复现，
其已核对的分片正是下一章训练所用。


## Exercises

1. **同样的每字节比特数，不同的困惑度。** 两个模型在同一文本上达到
   同样的每字节比特数。模型 A 报告每词元困惑度 20，
   模型 B 报告 40。用 :eqref:`eq_lm_tok_bpb`，
   哪个分词器每词元覆盖更多字节，
   相差多少倍？
   与 :numref:`subsec_lm_tok_bpb` 小节中三个小模型的表核对这一关系。
   :exlabel:`ex_lm_tok-bpb`

1. **从游标续训。** 用 `d2l.fwedu_shards('val')` 随机选 100
   个文档索引 $i$。对每个，核对 `locate(i)` 返回的
   游标使 `iter_docs(start=i)` 先产出文档 $i$，
   其 id 与 `doc(i)` 相同。然后在不调用 `verify` 的情况下核对
   id 0 在验证分片中恰好出现在
   `offsets(k)[1:] - 1` 处。若 `write_shards` 的哪条性质被破坏，
   各次核对会捕捉到？
   :exlabel:`ex_lm_tok-cursor`

1. **更大模型的词表。** 一个模型有
   $A = 7 \times 10^9$ 个非嵌入参数，宽度 $d = 4{,}096$，
   权重绑定，
   其分词器在最优值附近的压缩弹性约为
    0.08。
    1. 用 :eqref:`eq_lm_tok_vstar` 求 $V^*$。若
       $\varepsilon$ 在两者之间保持 0.08，
       32,000 的词表相对 $V^*$ 每字节要多花多少算力？
    1. 假若重要的成本是内存即参数个数，
       且嵌入未绑定，所以词表贡献 $2Vd$。
       重做推导，$V^*$ 如何变化？
   :exlabel:`ex_lm_tok-vstar`

1. **EM 从不降低似然。** 证明 :eqref:`eq_lm_tok_em` 的一轮
   从不降低 $\sum_w c_w \log P(w)$。把
   $\log P(w)$ 写成
   q(\mathbf{s})$，其中 $q$ 是旧概率下对切分的后验，
   应用 Jensen 不等式，并证明 M 步
   最大化所得下界，
   该下界在旧概率处等于旧对数似然。
   该论证在哪里用到了每个切分都是片段概率之积这一事实？
   :exlabel:`ex_lm_tok-em`

1. [code] **切分规则与印地语。** 改 `R2_SPLIT_REGEX` 使字母串保留其组合记号
   （以 `[\p{L}\p{M}]+` 替换
   \p{L}+`），
   在 $\alpha = 0$ 重训字节级 BPE，
   并测量每种语言在 Belebele 上的溢价。
   切分规则解释了字节级 BPE 的印地语溢价（1.77）与 SentencePiece BPE（1.32）之间差距的多少？还有哪些语言会移动，为什么？
   :exlabel:`ex_lm_tok-split`

1. [code] **数字与算术。** 统计你自己的一个段落中的数字
   被 GPT-2 的分词器、`o200k_base`
   和参考分词器如何切分：
   同样长度的数字得到多少种不同切分？
   然后用 `d2l.score_choices` 在 Qwen3-0.6B-Base 上对 200 道
   两位数加法评分，
   在真实和与三个只差一位数字的和之间选择，
   一次数字按正常写法、一次数字间加空格。
   Qwen3 两种方式都逐位切数字：
   其输入有何变化，准确率是否变化？对一个把 12345678 切成 `123|45|678` 的分词器的模型，你会预测什么？
   :exlabel:`ex_lm_tok-digits`

1. [code] **多少个新片段？** 用分解初始化与两阶段配方
   分别以 1,024、4,096 和 8,192 个新印地语片段重复扩展。
   运行前预测每个的印地语每词元字节数、
   150 步后的印地语每字节比特数和英语每字节比特数。
   在此预算内更多片段总是有帮助吗？
   （约 16 GB 的 GPU，约 15 分钟。）
   :exlabel:`ex_lm_tok-npieces`

1. [code] **一阶段还是两阶段。** 以单阶段替换两阶段配方，
   所有参数以 $10^{-4}$——微调常用的学习率——
   训练 150 步，预热与余弦衰减相同。
   运行对照组和分解分支，
   每 10 步记录印地语和英语的每字节比特数。
   运行前预测对照组——它没有新东西可学——会发生什么。
   然后比较两种配方下分解分支与对照组在 150 步时的差距。
   哪种配方让扩展看起来更好，
   你会信任哪种比较？（约 16 GB 的 GPU，约 10
   分钟。）
   :exlabel:`ex_lm_tok-onephase`

1. **按合并扩展。**
   :numref:`subsec_lm_tok_extend` 的扩展以附加词元的形式
   追加整块片段，分词器在其自身切分之前匹配它们。
   改为把印地语 BPE 的合并加入 Qwen3 的合并表，
   使扩展后的分词器成为一个每个新片段都由合并构成的 BPE。
   要使这成立，新合并的顺序与切分规则必须满足什么？
   比较两种扩展分词器对混有印地语与英语的文本
   的切分，例如一句带英语产品名的印地语，
   并说明你想要哪种行为。
   :exlabel:`ex_lm_tok-merges`

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §20.6]{.kicker}

大规模分词器<br>**单语模型 · 溢价 · 每字节比特数 · 词表大小 · 扩展 · 分片**
:::
:::

::: {.slide title="同一段落在 GPT-2 下印地语花费英语 7.4× 的词元"}
[问题]{.kicker}

488 个 Belebele 段落的词元数，相对英语（即*溢价*）：

| 语言 | GPT-2 | Qwen3 | Qwen3.5 | o200k_base |
|---|---|---|---|---|
| 德语 | 2.14 | 1.56 | 1.31 | 1.31 |
| 印地语 | 7.43 | 4.45 | 2.01 | 1.56 |
| 泰语 | 9.00 | 2.57 | 1.21 | 1.95 |
| 中文 | 3.20 | 1.06 | 0.95 | 1.28 |

::: {.d2l-note .warn}
溢价为 2 意味着同样的内容需要两倍的算力和一半的
上下文。
:::
:::

::: {.slide title="学完本套幻灯片你能"}
[目标]{.kicker}

- 训练单语分词器：前向-后向、EM、剪枝、Viterbi；
- 测量溢价并按每字节比特数比较分词器；
- 推导使每字节算力最小的词表大小；
- 向已训练模型添加片段并检验第 0 步的初始化；
- 陈述参考分词器与分片格式。

**贯穿示例：** Belebele（488 个平行段落、10 种语言）、
每语言 4.5 MB 的 FineWeb-2 切片、Qwen3-0.6B-Base。
:::

::: {.slide title="切分文本是训练前的最后一步"}
[本节位置]{.kicker}

::: {.cols .vc}
::: {.col}
| 步骤 | 章节 |
|---|---|
| 获取文本 | 从网络爬取中抽取文档 |
| 选择文本 | 质量过滤 |
| | 去重与去污染 |
| 混合文本 | 数据混合 |
| 生成文本 | 合成与改写数据 |
| 切分文本 | **大规模分词器** |
:::

::: {.col .narrow}
- **本节：** 词表、其成本，以及下一章的
  词元文件。
- **跳过：** BPE 合并规则（已构建）、无分词器模型。
:::
:::
:::

::: {.slide title="单语模型给切分打分；BPE 回放合并"}
[单语模型]{.kicker}

片段 $x$ 带概率 $p(x)$；单词 $w$ 的切分
$\mathbf{s} = (x_1, \ldots, x_k)$：

$$P(\mathbf{s}) = \prod_{m} p(x_m), \qquad P(w) = \sum_{\mathbf{s}} P(\mathbf{s})$$

**格：**位置 $0..n$ 是节点，每个片段一条边 $i \to j$；
$w_{i:j}$；一条路径就是一个切分。

| `▁sports` 的路径 | 对数概率 |
|---|---|
| `▁s` · `port` · `s` | −18.5 |
| `▁sp` · `ort` · `s` | −19.3 |
:::

::: {.slide title="前向-后向给出期望计数；EM 对其重归一化"}
[训练]{.kicker}

$$f_j = \sum_{i<j} f_i\, p(w_{i:j}), \qquad g_i = \sum_{j>i} p(w_{i:j})\, g_j, \qquad P(w) = f_n$$

$$N_x = \sum_w c_w \sum_{w_{i:j} = x} \frac{f_i\, p(w_{i:j})\, g_j}{P(w)}, \qquad p_{\textrm{new}}(x) = \frac{N_x}{\sum_y N_y}$$

- E 步：每个片段的期望使用次数；M 步：拉格朗日给出计数 / 总数。
- 剪枝：移除代价最小的片段，每轮保留 80%。
- Viterbi：把 $\sum$ 换成 $\max$。
:::

::: {.slide title="每一步都对照暴力法检验"}
[检验]{.kicker}

| 检验 | 结果 |
|---|---|
| 前向-后向 vs 全部切分（200 个串） | 相等到 $10^{-14}$ |
| EM 对数似然，6 轮 | 每轮上升 |
| 我们的 Viterbi 用 SentencePiece 的片段，1,000 行 | 1,000 个全同 |
| 我们的训练器 vs SentencePiece，4,096 个片段 | 75% 共享 |

::: {.d2l-note .warn}
SentencePiece 的默认 `nmt_nfkc` 会改写文本：x² → x2、ﬁ → fi、
ＡＢＣ → ABC。请自己归一化到 NFC 并传入 `identity`。
:::
:::

::: {.slide title="采样切分让每个词每次都不同"}
[子词正则化]{.kicker}

按概率 $\propto P(\mathbf{s})^{\beta}$ 抽取 $\mathbf{s}$：
$\beta = 0$ 时均匀，$\beta \to \infty$ 时为 Viterbi。

| | 切分（FineWeb-Edu 的一行，ODC-By） |
|---|---|
| Viterbi | `▁computer ▁scientists ▁have ▁release d ▁over ▁three` |
| 抽样 | `▁ com p u ter ▁scientists ▁have ▁ r e l e a s ed ▁ over ▁three` |
| 抽样 | `▁computer ▁scientists ▁have ▁release d ▁over ▁t h r e e` |

::: {.d2l-note}
每次读取句子都用一份新抽样训练：模型必须
无论词被如何切分都能认出它。
:::
:::

::: {.slide title="检验：β = 0.2 时▁s·port·s 有多常被优先选中？"}
[检验]{.kicker}

`▁s|port|s` 的对数概率为 −18.5，`▁sp|ort|s` 为 −19.3。Viterbi 总是
选第一条。在 $\beta = 0.2$ 时，它比第二条
被抽样频繁多少倍？

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** 概率之比为 $e^{0.8} \approx 2.2$；取
$\beta = 0.2$ 次方后为 $e^{0.16} \approx 1.17$。近乎掷硬币，这就是
0.2 处的抽样看起来如此参差的原因。
:::
:::
:::

::: {.slide title="分词器的训练文本决定每种语言的溢价"}
[语言加权]{.kicker}

字节级 BPE，16,384 个片段，语言按 $\propto n_i^{\alpha}$
由 FineWeb-2 文档数 $n_i$ 加权（英语：德语的计数）：

| | $\alpha = 1$ | $\alpha = 0.3$ | $\alpha = 0$ |
|---|---|---|---|
| 天城文片段 | 93 | 399 | 574 |
| 印地语溢价 | 2.42 | 1.91 | 1.77 |
| 斯瓦希里语溢价 | 1.88 | 1.34 | 1.04 |
| 俄语溢价 | 1.30 | 1.38 | 1.42 |

::: {.d2l-note}
固定的词表在语言间分配。切分规则 `\p{L}+`
还在任何合并之前把 हिन्दी 切成 ह·िन·्द·ी。
:::
:::

::: {.slide title="按每字节比特数比较分词器，绝不按困惑度"}
[公平度量]{.kicker}

$L$：每词元损失（奈特），$\bar b$：每词元字节数。

$$\textrm{bpb} = \frac{L}{\bar b \ln 2}$$

同一 45 MB 上的小语言模型，100 篇留出文档：

| 分词器 | 困惑度 | 字节/词元 | bpb |
|---|---|---|---|
| SP unigram | 214 | 3.99 | 1.94 |
| SP BPE | 218 | 4.01 | 1.94 |
| HF 字节级 BPE | 243 | 4.00 | 1.98 |
:::

::: {.slide title="单语 vs BPE 至多让一种语言的每字节比特数移动 3.6%"}
[T1 规模的结果：7.3M 参数语言模型，在 45 MB 上训练一轮]{.kicker}

| | 结果 |
|---|---|
| 单语 − BPE，10 种语言平均 | +0.002 bpb [0.000, 0.004] |
| SentencePiece − 字节级 BPE | 约 −0.02 bpb |
| 最大的单语/BPE 效应，单一语言 | 其 bpb 的 3.6%（泰语） |
| 单一分词器的溢价跨语言跨度 | 1.5× 到 1.8× |
| 印地语溢价，字节级 vs SentencePiece BPE | 1.77 对 1.32 |

::: {.d2l-note}
在此规模上，分词器决定一种语言花多少词元，
远甚于决定它被预测得多好。
:::
:::

::: {.slide title="最优词表使压缩收益与 softmax 份额相等"}
[词表大小]{.kicker}

$A$：非嵌入参数，$d$：宽度，权重绑定。

$$C(V) = \frac{6\,(A + Vd)}{\bar b(V)} \ \text{FLOP per byte}$$

$$\frac{d \log C}{d \log V} = \underbrace{\frac{Vd}{A + Vd}}_{s(V)} - \underbrace{\frac{d \log \bar b}{d \log V}}_{\varepsilon(V)} = 0 \;\Rightarrow\; \boxed{V^* = \frac{\varepsilon}{1-\varepsilon}\cdot\frac{A}{d}}$$

更大的模型与多语言文本（更大的 $\varepsilon$）需要更大的
词表。
:::

::: {.slide title="实测：英语约需 27K 片段，十种语言约需 51K"}
[在留出文本上实测]{.kicker}

一个 65,536 片段的 BPE 截到其前 $V$ 个 id；$d = 1{,}024$ 下的 $s(V)$，
$A \approx 302$ 百万。

| $V$ | 字节/词元，英语 | $\varepsilon$，英语 | $\varepsilon$，10 种语言 | $s(V)$ |
|---|---|---|---|---|
| 4,096 | 3.30 | 0.19 | 0.22 | 0.014 |
| 16,384 | 4.09 | 0.11 | 0.18 | 0.053 |
| 32,768 | 4.36 | 0.07 | 0.16 | 0.100 |
| 65,536 | 4.53 | 0.04 | 0.14 | 0.182 |

已发布的小模型把 26% 到 34% 的参数放在
词表矩阵中；一个分词器服务整个模型族。
:::

::: {.slide title="检验：最优值在哪里？"}
[检验]{.kicker}

一个 24 块、$d = 1{,}024$ 的模型，故 $A = 12 \cdot 24 \cdot 1024^2$，
弹性恒为 $\varepsilon = 0.1$。$V^*$ 是多少？

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** $A/d = 294{,}912$，$V^* = \tfrac{0.1}{0.9} \cdot 294{,}912
= 32{,}768$。极小值很平：一半或两倍的大小只多花
几个百分点。
:::
:::
:::

::: {.slide title="数字与空白规则在任何合并之前就已决定"}
[数字与代码]{.kicker}

| 分词器 | `12345678` | 数字/词元 | 代码词元/行 |
|---|---|---|---|
| GPT-2 | 123·45·678 | 2.12 | 19.25 |
| o200k_base | 123·456·78 | 2.07 | 10.63 |
| Qwen3 | 1·2·3·4·5·6·7·8 | 1.00 | 10.67 |
| 参考 | 1·2·3·4·5·6·7·8 | 1.00 | 17.64 |

::: {.d2l-note}
参考分词器最长的空白片段是两个空格：它读 Python
比 Qwen3 的贵 65%。
:::
:::

::: {.slide title="4,096 个印地语片段使 Qwen3 的印地语词元减半"}
[扩展词表]{.kicker}

| 分词器 | 印地语字节/词元 |
|---|---|
| Qwen3 | 2.79 |
| Qwen3 + 4,096 个印地语片段 | 5.28 |
| Qwen3.5 | 6.13 |

共享嵌入矩阵的新行：

- **随机：** 模型自身的初始化器；
- **均值：** 旧行的均值 + 1% 噪声；
- **分解：** 其所分旧片段各行的均值。

新片段不含 ASCII：1,000 行英语保持其 id。
:::

::: {.slide title="分解起步遥遥领先；均值行起步落后于随机"}
[第 0 步，训练前]{.kicker}

| 分支 | 新词元质量，印地语 | 印地语 bpb | 英语 bpb |
|---|---|---|---|
| 对照组（无新片段） | | 0.62 | 0.8225 |
| 随机 | 0.2% | 2.39 | 0.8225 |
| 均值 | 0.01% | 2.89 | 0.8225 |
| 分解 | 73% | 1.48 | 0.8225 |

::: {.d2l-note}
相同的均值行共享一个 logit：softmax 未被劫持，但新词元
也得不到质量。分解的 logit 是其片段 logit 的均值。
:::
:::

::: {.slide title="150 步后各分支收敛，但无一达到对照组"}
[T1 规模：Qwen3-0.6B-Base，150 步 × 8 × 1,024 词元]{.kicker}

阶段 1（50 步）：仅新行，学习率 $3\times10^{-3}$。阶段 2（100 步）：
全部，学习率 $10^{-5}$。

| 印地语 bpb | 第 0 步 | 50 | 150 |
|---|---|---|---|
| 对照组 | 0.63 | 0.63 | 0.63 |
| 随机 | 2.38 | 1.25 | 1.03 |
| 均值 | 2.88 | 1.03 | 0.92 |
| 分解 | 1.49 | 0.96 | 0.85 |

::: {.d2l-note .warn}
在 120 万词元时扩展使印地语词元减半，但仍落后 0.2 bpb
。主体学习率这样设定，使没有新东西可学的对照组
保持平稳。
:::
:::

::: {.slide title="参考分词器及其分片在此冻结"}
[单向门]{.kicker}

| 字段 | 值 |
|---|---|
| 分词器 | 字节级 BPE，32,768 个片段，NFC，单数字 |
| 特殊 id | 0 文本结束（每篇文档后），1 填充，2-3 对话，4-31 预留；无 BOS |
| `.bin` / `.idx` | 小端 id（最多 65,536 用 `uint16`）/ `uint32` 偏移；文档的范围含其 EOS |
| 核对 | 在 80,000 篇文档上重训复现 SHA-256 |
| 数据 | 40 个分片中的 40 亿 FineWeb-Edu 词元；验证集 $2^{23}$ 词元 |

2.5% 的验证文档与一个训练分片共享 50 词元的跨度：
样板文本。
:::

::: {.slide title="检验：如果网页包含文本结束字符串会怎样？"}
[检验]{.kicker}

一个关于分词器的网页把文本结束字符串
&lt;|endoftext|&gt; 作为文本包含。若分词器把它编码为
id 0 会出什么问题？

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** 文档在中间结束，分片的 EOS 不变量
被破坏，模型学到该字符串结束文档。参考
分词器把它编码为普通词元，id 均 ≥ 32。
:::
:::
:::

::: {.slide title="回顾"}
[回顾]{.kicker}

- 印地语溢价：7.4（GPT-2）、4.5（Qwen3）、2.0（Qwen3.5）。
- 单语：基于前向-后向计数的 EM、Viterbi、抽样；1,000 行中的
  1,000 行与 SentencePiece 一致。
- 加权 $\alpha$：1 → 0 把印地语溢价从 2.42 降到 1.77。
- 每字节比特数，而非困惑度；T1 规模下单语 vs BPE ≤ 3.6%。
- $\varepsilon = s$ 处的 $V^*$：英语约 27K，十种语言约 51K。
- 扩展：词元减半，150 步后仍落后 0.2 bpb。

**下一步：** 把这些分片流式送入预训练。
:::
