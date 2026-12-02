# 可解释性
:label:`sec_lm_interpretability`

当我们将 Qwen3-0.6B 移植到本书自己的代码时，我们在每个块中记录了四个张量，
以查找一个故障端口留下引用的层（:numref:`subsec_lm_port_layerwise`）。
神经科学家会羡慕我们这些钩子。我们可以在任意输入上以及任意次数
读取模型的中间结果，我们还可以覆盖它并让计算继续进行。

那么，让我们问模型一些我们知道答案的问题。给定文本 “The
Eiffel Tower is located in the city of”，它会继续生成 “ Paris”。
在它的 28 个块中的某个地方，一座塔的名字变成了一座城市的名字。
在哪里？而一旦我们有了答案，我们又怎么知道它是真的，
而不仅仅是看似合理？

最显然的第一步是读取。每个块都把它的输出加到每个位置上的
一个向量上，即残差流，最后输出层
把那个向量转化为 logits。没有什么能阻止我们把输出层
应用到更早的块之后的流上。这就是 *logit lens*
:cite:`nostalgebraist.2020`，它展示了答案在
逐层向上的过程中逐渐成形。:citet:`Meng.Bau.Andonian.ea.2022` 提出了一个更尖锐的问题。他们
破坏输入直到模型不再认出句子的主题，
然后从未受损的一次运行中恢复单个激活，并
记录哪些激活把答案带回来了。我们用一种更温和的
破坏做同样的事。我们
把塔换成罗马斗兽场，把那次运行中的一个
激活复制进埃菲尔铁塔上的运行，看
Paris 是否让位于 Rome。读取流表明事实在哪里被
处理。覆写它则检验这个判断。

这一区分之所以重要，是因为神经网络的解释廉价易产，
却难以反驳。一个从流中读取语法
类别的分类器之所以准确，可能是因为它记住了这些
词，而一个我们乐于命名为“Chinese text”的方向可能
只对其中不到一半的内容有反应。下面都会遇到这两种情况。保护措施是一种
本可能有不同结果的实验，而凡是由阈值
判定结论之处，我们都在运行前固定阈值。干预
也有代价。一个被推着写中文却
忘了自己在写什么的模型毫无用处，所以我们在效应旁边
测量损害。

通过其内部计算来研究一个网络，称为
*机制可解释性*。:numref:`tab_induction-evidence` 按强度排序了
一个两块模型的归纳头的证据，从
行为、激活、权重到干预。本节
在一个发布的模型上走过同样的层级。它很长，而且包含
两项研究。第一项问计算发生在哪里：我们用两个透镜和一个探测器读取
Qwen3-0.6B 的流，然后覆写它。
第二项问流能否写成可命名、可使用的单元。为此我们转向 Qwen3-1.7B-Base，它发布了这类
单元的词典，并从地标转向一个可逐词元
核验的概念：文本的语言。四个部分各自
以一个结果收尾，每个部分都可一次读完。

```{.python .input #interpretability-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #interpretability-extras}
%%tab pytorch
import contextlib
import io
import itertools
import json
import os
import pandas as pd
import re
import unicodedata
import zipfile
from huggingface_hub import HfApi, hf_hub_download
from scipy.stats import spearmanr
from transformers import AutoTokenizer
```

设置单元用 `d2l.load_qwen3` 加载 Qwen3-0.6B
（:numref:`sec_lm_d2l_checkpoint`），fp32 精度，参数冻结。
本节有少数对象需要训练，这耗时超过
读者应当等待的时间。如 :numref:`sec_lm_scoring`，一次设置了
环境变量 `D2L_RERUN` 的运行，即*再生运行*，曾一次性产出它们
并以带版本号的名字发布。一次普通运行下载
它们并重复每一次测量。没有 GPU 时，notebook 走一条
缩减路径 `SMALL`：它使用更少的样本，始终用 Qwen3-0.6B 到
结束，并在每个结果旁打印完整运行的数值，
而正文引用的正是完整运行。那些被单元调用
却不显示的 `d2l` 辅助函数只是管线：部分读取 Hub 上的文件、
为区间重采样，以及再生运行的文件。

```{.python .input #interpretability-setup}
%%tab pytorch
SMALL = not torch.cuda.is_available()  # the CPU path: Qwen3-0.6B only
ARTIFACTS = {'tuned-lens': 'lm-tuned-lens-qwen3-0.6b-v1',
             'sae-06b': 'lm-sae-r1-l14-v1', 'sae-17b': 'lm-sae-q17b-l14-v1',
             'results': 'lm-interp-results-v3'}
RERUN = d2l.lm_rerun(ARTIFACTS)  # D2L_RERUN: the artifacts to regenerate
assert not (SMALL and RERUN), 'regenerating the artifacts needs a GPU'
SIZES = (dict(pairs=10, heldout=32, steer=20, cost=20, contrast=60,
              label=40, words=(5_000, 2_000, 2_000), random=2,
              wds=(1e-3, 1e-2)) if SMALL else
         dict(pairs=40, heldout=200, steer=100, cost=200, contrast=300,
              label=100, words=(20_000, 5_000, 5_000), random=5,
              wds=(1e-4, 1e-3, 1e-2, 1e-1)))
TRAIN_TOKENS, LENS_STEPS, SAE_STEPS = 8_000_000, 250, 5_000  # RERUN only
RESULTS = {}  # the members of the results archive, by name
SUMMARY = {'config': {'small': SMALL}}  # its summary.json
torch.manual_seed(0)
MODEL_ID = 'Qwen/Qwen3-0.6B'
model = d2l.load_qwen3(MODEL_ID, dtype=torch.float32).requires_grad_(False)
tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=model.revision)
dev, L = model.token_emb.weight.device, len(model.blks)
print(f'SMALL={SMALL}, regenerating: {", ".join(sorted(RERUN)) or "none"}, '
      f'device {dev}')
print(f'{MODEL_ID} at {model.revision}: '
      f'{sum(p.numel() for p in model.parameters()):,} parameters')
```

模型有 5.96 亿参数，分布在 28 个宽度为 1,024 的块中。又一个
仓库加入了 :numref:`sec_lm_hf_models` 的固定版本。它
保存着发布的词典，我们在
:numref:`subsec_lm_sae_release` 遇到它。

```{.python .input #interpretability-revisions}
%%tab pytorch
#@save
d2l.HF_REVISIONS['Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_50'] = (
    'ce1a79d9c5163932d65c417380e53230e1086370')
```

接下来注册本节用到的小文件：用于
探测的树库、一份地标及其城市清单，以及刚提到的已训练对象。

```{.python .input #interpretability-data-hub}
%%tab pytorch
#@save
d2l.DATA_HUB['lm-ud-ewt-train'] = (
    'https://raw.githubusercontent.com/UniversalDependencies/UD_English-EWT/'
    '6b021622f3ab7902730f313fa5955a8b8cdd52b8/en_ewt-ud-train.conllu',
    '59e9ff791f828f7cd3dcd2e55dc4f30ea7bbd5f9')
d2l.DATA_HUB['lm-ud-ewt-dev'] = (
    'https://raw.githubusercontent.com/UniversalDependencies/UD_English-EWT/'
    '6b021622f3ab7902730f313fa5955a8b8cdd52b8/en_ewt-ud-dev.conllu',
    '1e3226c7b533354e4f79e7bae7a1aa56a7dd9c94')
d2l.DATA_HUB['lm-ud-ewt-test'] = (
    'https://raw.githubusercontent.com/UniversalDependencies/UD_English-EWT/'
    '6b021622f3ab7902730f313fa5955a8b8cdd52b8/en_ewt-ud-test.conllu',
    '41b279558051f482d78fff4ea7b3c8c98c91ecd4')
# The recall pairs (tools/oneshot/build_lm_recall_pairs.py)
d2l.DATA_HUB['lm-interp-recall-v1'] = (
    d2l.LM_DATA_URL + 'lm-interp-recall-v1.json',
    'e3025b0216df5384d8a14f1e8e10c4cab080ebbf')
# What the regeneration run (D2L_RERUN) trained and measured
d2l.DATA_HUB['lm-tuned-lens-qwen3-0.6b-v1'] = (
    d2l.LM_DATA_URL + 'lm-tuned-lens-qwen3-0.6b-v1.pt',
    'e1a9275950de634b8f8a6e7dd516de662755834e')
d2l.DATA_HUB['lm-sae-r1-l14-v1'] = (
    d2l.LM_DATA_URL + 'lm-sae-r1-l14-v1.pt',
    'b7d9589fda439d7bdd9e52572a24c6ea58efb263')
d2l.DATA_HUB['lm-sae-q17b-l14-v1'] = (
    d2l.LM_DATA_URL + 'lm-sae-q17b-l14-v1.pt',
    '11982ca32f0382eb9bf594faee58e808d61be12d')
d2l.DATA_HUB['lm-interp-results-v3'] = (
    d2l.LM_DATA_URL + 'lm-interp-results-v3.zip',
    '75606ff34dc535f0705dfeb9194e4791c2820484')
```

两个来源提供文本。每个都在固定版本、按固定
顺序读取，因此下面每个子集在每次运行中都相同。FineWeb-Edu
:cite:`Penedo.Kydlicek.BenAllal.ea.2024`，一个为教育内容筛选的网页
集合（ODC-By 许可），是我们常用的英文
文本：我们在其上测量并从中截取提示，那些已训练
对象也在其上训练。中文和英文 Wikipedia
（CC BY-SA）为第二项研究提供两套文章，
它们只在语言上不同。该单元再加上我们自己的一份 40 个地标清单 `lm-interp-recall-v1`。它的输出列出读取了什么，
每套文档在首次使用处介绍。

```{.python .input #interpretability-data}
%%tab pytorch
FINEWEB = ('HuggingFaceFW/fineweb-edu', 'sample/10BT/013_00000.parquet',
           '87f09149ef4734204d70ed1d046ddc9ca3f2b8f9')
WIKI = {lang: ('wikimedia/wikipedia', f'20231101.{lang}/{shard}.parquet',
               'b04c8d1ceb2f5cd4588862100d08de323dccfbaa')
        for lang, shard in (('zh', 'train-00002-of-00006'),
                            ('en', 'train-00028-of-00041'))}
STRIDE = {'zh': 11_000, 'en': 7_500}  # 20 blocks spread over each shard
HAN = re.compile('[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]')  # ideographs
ids_of = lambda text: tok(text, add_special_tokens=False).input_ids

def first_tokens(n, min_len):  # the rule: a document's first n tokens
    return lambda ids: ids[:n] if len(ids) >= min_len else None

def clean_prompt(ids):  # 32 tokens without Han that survive a round trip
    text = tok.decode(ids[:32])
    keep = len(ids) >= 32 and not HAN.search(text) and ids_of(text) == ids[:32]
    return ids[:32] if keep else None

def walk(label, source, rows, subsets):  # the first qualifying documents
    docs, seen = d2l.lm_walk_docs(ids_of, source, rows, subsets)
    k = seen['blocks']
    print(f'{label}: ' + ', '.join(f'{name} {len(d)}' for name, d in
                                   docs.items())
          + f' docs from rows {seen["rows"][0]}-{seen["rows"][1]} '
          f'({k} block{"s" * (k > 1)}, {seen["nbytes"] / 1e6:.1f} MB read)')
    return docs

fineweb = walk('FineWeb-Edu', FINEWEB, itertools.count(8000), {
    'held-out': (SIZES['heldout'], first_tokens(256, 257)),
    'steering': (SIZES['steer'], clean_prompt),
    'cost': (SIZES['cost'], first_tokens(129, 129))})
wiki = {lang: {
    **walk(f'Wikipedia {lang}', WIKI[lang], d2l.lm_round_robin(STRIDE[lang]),
           {'contrast': (SIZES['contrast'], first_tokens(128, 129))}),
    **walk(f'Wikipedia {lang}', WIKI[lang],
           d2l.lm_round_robin(STRIDE[lang], first=STRIDE[lang] // 2),
           {'label': (SIZES['label'], first_tokens(128, 129))})}
        for lang in WIKI}
heldout, cost_docs = fineweb['held-out'], fineweb['cost']
steer_texts = tok.batch_decode(fineweb['steering'])
pieces = tok.batch_decode([[v] for v in range(len(tok))])  # each token alone
han_tokens = torch.zeros(model.token_emb.num_embeddings, dtype=torch.bool)
han_tokens[:len(tok)] = torch.tensor([HAN.search(p) is not None
                                      for p in pieces])
print(f'{int(han_tokens.sum()):,} of {len(tok):,} tokens hold a Han '
      'character')
with open(d2l.download_keyed('lm-interp-recall-v1')) as f:
    recall = json.load(f)['rows'][:SIZES['pairs']]
if RERUN - {'results'}:  # every 256-token window of rows 0 to 7,999
    texts, nbytes = d2l.lm_hub_rows(*FINEWEB, 0, 8000)
    windows = [ids[i:i + 256] for ids in ids_of(texts)
               for i in range(0, len(ids) - 255, 256)]
    train_windows = torch.tensor(windows[:TRAIN_TOKENS // 256])
    print(f'training windows: {train_windows.numel():,} tokens, '
          f'{nbytes / 1e6:.1f} MB read')
FULL = None  # the full run's summary, shown beside the CPU path's numbers
if SMALL:
    with zipfile.ZipFile(d2l.lm_artifact(ARTIFACTS['results'])) as z:
        FULL = json.loads(z.read('summary.json'))
    assert not FULL['config']['small'], 'the archive of a CPU-path run'
```

## 读取残差流

在寻找 Paris 之前，我们需要两个工具：一种在任意块读取和
覆写流的方法，以及输出层对在那里找到的向量作用的
公式。第一小节提供两者，Eiffel 提示在第二小节
得到答案。

### 残差流即求和
:label:`subsec_lm_stream_sum`

在 :numref:`sec_what-attention-computes` 的纯注意力模型中，每个
块把它的各个头的输出加到每个位置的向量上，
输出层对最终向量与嵌入做打分。这一系列
向量就是 *残差流*
（:numref:`fig_residual-stream`）。Qwen3 的一个块加两次
（:numref:`sec_transformer-block`）：先是注意力层的输出，
然后是前馈网络的输出，二者都从流的一个
归一化副本计算。可解释性文献把
前馈网络称为 MLP，本节也如此。

我们像代码一样从 0 数块，到 $L - 1 = 27$，并看一个
位置。令 $\mathbf{h}^{(\ell)}$ 为块 $\ell$ 之后的流，
$\mathbf{a}^{(\ell)}$ 和 $\mathbf{m}^{(\ell)}$ 为块 $\ell$ 的注意力层
和 MLP 加到它上的内容。（:numref:`sec_what-attention-computes`
从 1 数块，并用 $\mathbf{h}^{(0)}$ 表示嵌入，因此
它的下标比我们的大一。）最终的流于是是输入词元 $x$ 的嵌入
$\mathbf{e}_x$ 加上 56 个加数：

$$
\mathbf{h}^{(L-1)} = \mathbf{e}_x + \sum_{\ell=0}^{L-1} \left(\mathbf{a}^{(\ell)} + \mathbf{m}^{(\ell)}\right).
$$
:eqlabel:`eq_lm_stream_sum`

这个恒等式对任何带跳跃连接的网络都成立，且对块如何
计算一无所言。它的用处在于其中每一项都是一个可
读写的位置。`d2l.intervene` 在每个块中命名五个这样的位置，我们称之为 *位点*（site）。
:numref:`fig_lm_patching` 的左半展示它们，其右半属于 :numref:`subsec_lm_patching`。
`attn_out` 和 `mlp_out` 是两个加数。`resid_mid` 和
`resid_post` 是各自之后的流，使得块 $\ell$ 的 `resid_post` 是 $\mathbf{h}^{(\ell)}$。这是
:numref:`subsec_lm_port_layerwise` 的四个张量。第五个 `head_z` 是
注意力层输出投影 $\mathbf{W}_o$ 的输入，在那里
各个头的输出仍并排。一个位点写成一对，如 `('resid_post', 14)`。正文使用 `resid_post`、
`attn_out` 和 `mlp_out`，另外两个留到练习。

![激活补丁。左：`d2l.intervene` 读取或覆写一个块的五个位点。右：这些位点所服务的实验。一个激活从损坏提示的运行复制到干净提示的运行，并在最终位置测量 logit 差（LD）的变化。阴影区域是补丁可改变的干净运行部分：相同及更后的位置，在上面的块中。](../img/mdl-lm-pretrained-patching.svg)
:label:`fig_lm_patching`

下一个单元用 PyTorch 钩子实现这些位点，即模块在其 `forward` 之前或之后
调用的函数。`d2l.intervene` 返回一个
上下文管理器。在它的 `with` 块内，`record` 中列出的每个位点
存入 `ctx.cache`，字典 `sites` 中的每个位点被
传入为它指定的函数，其返回值取代
激活。最小用法是
`with d2l.intervene(model, record=[site]) as ctx: model(X)`。之后
`ctx.cache[site]` 是一个列表，块内每次前向传播
对应一个张量，形状为 (batch, tokens, width)。下面多数单元
做一次传播并取 `ctx.cache[site][0]`。

这个类很长，因为钩子琐碎，其中多数可略读。
有一个细节值得知道。流不是任何模块的输出，
因为块自己的 `forward` 做加法。要把流
覆写为值 $\mathbf{y}$，原本是 $\mathbf{r}$，钩子
把子层输出平移 $\mathbf{y} - \mathbf{r}$，并照常让块
相加。其余参数中，`stop_after` 在不需要其上任何内容时于某位点结束一次前向
传播，`record_grad` 等待
:numref:`subsec_lm_atp`。TransformerLens 这类库为许多模型提供这些
操作。我们写出来，使我们与激活之间
不留任何东西。

```{.python .input #interpretability-intervene}
%%tab pytorch
#@save
class _InterveneStop(Exception):
    """Raised right after the stop_after site, to end a forward early."""

#@save
class _Intervention:
    """The context manager that d2l.intervene returns."""
    KINDS = ('resid_post', 'resid_mid', 'attn_out', 'mlp_out', 'head_z')

    def __init__(self, model, sites, record, record_grad, stop_after):
        self.model, self.record_grad = model, record_grad
        self.sites, self.record, self.stop_after = d2l._intervene_args(
            model, sites, record, stop_after)
        self.cache = {s: [] for s in self.record}
        self.wanted = set(self.sites) | self.record

    @property
    def grad_cache(self):
        """The gradient at each recorded tensor; read after a backward."""
        return {s: [x.grad for x in xs] for s, xs in self.cache.items()}

    def _site(self, site, x):
        """Apply the site's fn to x and record the result. Returns fn's
        value (None without a fn) and a term to add to what the module
        passes on (None without record_grad)."""
        self.fired.add(site)
        fn, y, zero = self.sites.get(site), None, None
        if fn is not None:
            y = fn(x)
            if not (torch.is_tensor(y) and y.shape == x.shape
                    and y.dtype == x.dtype):
                raise ValueError(f'{site}: fn must return a tensor of shape '
                                 f'{tuple(x.shape)} and dtype {x.dtype}')
        if site in self.record:
            v = (x if y is None else y).detach()
            if self.record_grad:
                if not torch.is_grad_enabled():
                    raise RuntimeError('record_grad needs gradients enabled')
                # leaf - leaf.detach() is exactly 0: adding it leaves the
                # forward unchanged and makes leaf.grad the gradient there
                v.requires_grad_()
                zero = v - v.detach()
            self.cache[site].append(v)
        if site == self.stop_after:
            raise _InterveneStop(self)
        return y, zero

    def _write_hook(self, inner, outer, base):
        """Forward hook on a module whose output a block adds to its stream
        (W_o, the FFN): site inner sees that output, site outer the stream
        after the add, r = base[0] + output."""
        def hook(module, args, out):
            new = out
            if inner in self.wanted:
                y, zero = self._site(inner, out)
                new = new if y is None else y
                new = new if zero is None else new + zero
            if outer in self.wanted:
                r = base[0] + new  # the stream, as the block's add makes it
                y, zero = self._site(outer, r)
                if y is not None:  # the block's own add then yields about y,
                    new = new + (y - r)  # exactly r wherever y equals r
                new = new if zero is None else new + zero
            return None if new is out else new
        return hook

    def _z_hook(self, site):
        """Forward pre-hook on W_o: site head_z sees its input."""
        def hook(module, args):
            y, zero = self._site(site, args[0])
            new = args[0] if y is None else y
            new = new if zero is None else new + zero
            return None if new is args[0] else (new,)
        return hook

    @staticmethod
    def _store_hook(box):
        """Forward pre-hook that keeps the module's input in box[0]."""
        def hook(module, args):
            box[0] = args[0]
        return hook

    def __enter__(self):
        self.fired, self.handles = set(), []
        for l, blk in enumerate(self.model.blks):
            kinds = {kind for kind, layer in self.wanted if layer == l}
            W_o, hooks = blk.attention.W_o, []
            if 'head_z' in kinds:
                hooks.append(W_o.register_forward_pre_hook(
                    self._z_hook(('head_z', l))))
            if kinds & {'attn_out', 'resid_mid'}:
                x_in = [None]  # the block's input, the stream before it
                hooks += [
                    blk.norm1.register_forward_pre_hook(
                        self._store_hook(x_in)),
                    W_o.register_forward_hook(self._write_hook(
                        ('attn_out', l), ('resid_mid', l), x_in))]
            if kinds & {'mlp_out', 'resid_post'}:
                mid = [None]  # the stream after attention, as norm2 sees it
                hooks += [
                    blk.norm2.register_forward_pre_hook(
                        self._store_hook(mid)),
                    blk.ffn.register_forward_hook(self._write_hook(
                        ('mlp_out', l), ('resid_post', l), mid))]
            self.handles += hooks
        return self

    def __exit__(self, exc_type, exc, tb):
        for h in self.handles:
            h.remove()
        self.handles = []
        if isinstance(exc, _InterveneStop):
            return exc.args[0] is self  # another context's stop goes on
        if exc_type is None:
            unfired = sorted(self.wanted - self.fired)
            if unfired:
                raise RuntimeError(f'sites that never fired: {unfired}')
        return False

#@save
def intervene(model, sites=None, *, record=(), record_grad=False,
              stop_after=None):
    """Context manager over a d2l.GPT that overwrites the sites (kind,
    layer) -> fn(x) and records the sites in record."""
    return _Intervention(model, sites, record, record_grad, stop_after)
```

:eqref:`eq_lm_stream_sum` 的一项对输出贡献什么？
Qwen3-0.6B 的输出层是一个 RMSNorm 接一个嵌入
矩阵 $\mathbf{E}$，模型第二次用它作为输出
权重。RMSNorm（:numref:`subsec_rmsnorm`）把向量
$\mathbf{v} \in \mathbb{R}^d$ 除以其均方根
$\rho(\mathbf{v}) = \sqrt{\tfrac{1}{d} \sum_i v_i^2 + \epsilon}$，并
逐坐标乘以一个学习到的增益
$\boldsymbol{\gamma}$。词元 $t$ 的 logit 因此是

$$
z_t = \frac{\mathbf{e}_t^\top (\boldsymbol{\gamma} \odot \mathbf{h}^{(L-1)})}{\rho(\mathbf{h}^{(L-1)})} = \sum_{\mathbf{p}} c_t(\mathbf{p}), \qquad c_t(\mathbf{p}) = \frac{\mathbf{e}_t^\top (\boldsymbol{\gamma} \odot \mathbf{p})}{\rho(\mathbf{h}^{(L-1)})},
$$
:eqlabel:`eq_lm_dla`

其中 $\mathbf{e}_t$ 是 $\mathbf{E}$ 中词元 $t$ 的行，求和
遍历 :eqref:`eq_lm_stream_sum` 的 57 个部分 $\mathbf{p}$：
嵌入、28 个注意力输出和 28 个 MLP 输出。一旦分母
固定，logit 对流是线性的。每个部分有
自己的贡献 $c_t(\mathbf{p})$，且各贡献精确地
加总为 logit。

打印 “ Paris” 的 57 个贡献并读出
谁写了答案很诱人。我们不这么做，因为那份清单会误导。一个
贡献只计一部分直接写入输出的内容。一个
为其上部分而写的部分，比如解出指的是哪个地标的早期层，在这个意义上
可能贡献微乎其微，而答案完全依赖它。贡献描述的是
计算的最后一步。对此之前的步骤，我们需要
:numref:`subsec_lm_patching` 的干预。

logit lens 把同样的输出层应用到更早的块之后的
流上：

$$
\mathbf{z}^{(\ell)} = \frac{\mathbf{E}\, (\boldsymbol{\gamma} \odot \mathbf{h}^{(\ell)})}{\rho(\mathbf{h}^{(\ell)})}.
$$
:eqlabel:`eq_lm_lens`

把这与 :eqref:`eq_lm_dla` 比较很有启发。分子
保留截至块 $\ell$ 已到达的贡献。只有分母
不同：透镜除以块 $\ell$ 处流的大小，模型除以其在末尾的大小。块 $\ell$ 处的透镜因此
是模型自身贡献的部分和，乘以
正数 $\rho(\mathbf{h}^{(L-1)}) / \rho(\mathbf{h}^{(\ell)})$。作用于所有 logits 的
正因子改变读出看起来有多自信。它
不能改变两个词元的顺序。

一个小到可手算的例子同时展示两种效应。取 $d = 2$、
$\boldsymbol{\gamma} = \mathbf{1}$、$\epsilon = 0$ 和
$\mathbf{E} = \mathbf{I}$，一个嵌入 $(1, 0)$ 和一个加
$(0, 3)$ 的单块。最终流 $(1, 3)$ 的均方根为
$\sqrt{5} = 2.24$，故 logits 为 $(0.45, 1.34)$，即嵌入贡献 $(0.45, 0)$ 与块贡献 $(0, 1.34)$ 之和。
第二个词元胜出。嵌入处的透镜看到 $(1, 0)$，均方根
$0.71$，读出 $(1.41, 0)$。它指出第一个词元，部分和 $(0.45, 0)$ 也如此，因为
将判定否则的那个块尚未写入。因子 $2.24 / 0.71 = 3.2$ 只是让透镜
对它错误的答案更确信三倍。

函数 `d2l.logit_lens` 是代码中的 :eqref:`eq_lm_lens`，以
fp32 计算。

```{.python .input #interpretability-logit-lens}
%%tab pytorch
#@save
def logit_lens(model, hidden):
    """The model's final norm and output head applied in fp32 to hidden
    (..., d), a stream read at any block; returns logits (..., V)."""
    norm, h = model.norm, hidden.float()
    f32 = lambda p: None if p is None else p.float()  # no affine, no bias
    if isinstance(norm, nn.RMSNorm):
        h = F.rms_norm(h, norm.normalized_shape, f32(norm.weight), norm.eps)
    else:  # nn.LayerNorm
        h = F.layer_norm(h, norm.normalized_shape, f32(norm.weight),
                         f32(norm.bias), norm.eps)
    head = model.lm_head if hasattr(model, 'lm_head') else model.token_emb
    return F.linear(h, head.weight.float())
```

实际中这个因子有多大？下一个单元记录全部 56 个
加数，以及在地标清单的八个提示上每个块之后的流。它断言对正确城市 logit 的 57 个
贡献之和等于该 logit，且最后一个块处的透镜返回模型的
logits，并在每隔四个块处打印因子
$\rho(\mathbf{h}^{(27)}) / \rho(\mathbf{h}^{(\ell)})$。

```{.python .input #interpretability-dla-check}
%%tab pytorch
assert not hasattr(model, 'lm_head')  # Qwen3-0.6B ties its output head
gamma, E = model.norm.weight, model.token_emb.weight
rho = lambda h: (h.pow(2).mean(-1) + model.norm.eps).sqrt()
sites = [(k, l) for l in range(L) for k in ('attn_out', 'mlp_out')]
blocks = [('resid_post', l) for l in range(L)]
ratios = []
for r in recall[:8]:
    X = torch.tensor([ids_of(r['template'].format(r['landmark']))], device=dev)
    city = ids_of(' ' + r['city'])[0]
    with torch.no_grad(), d2l.intervene(model, record=sites + blocks) as ctx:
        z = model(X)[0, -1]
        h0 = model.token_emb(X)[0, -1]
    h = torch.stack([ctx.cache[s][0][0, -1] for s in blocks])  # (L, d)
    parts = torch.stack([h0] + [ctx.cache[s][0][0, -1] for s in sites])
    c = parts @ (gamma * E[city]) / rho(h[-1])  # eq_lm_dla, one per part
    assert abs(float(c.sum() - z[city])) < 1e-3
    assert torch.allclose(d2l.logit_lens(model, h[-1]), z, rtol=0, atol=1e-4)
    ratios.append((rho(h[-1]) / rho(h[::4])).tolist())
print(pd.DataFrame(np.mean(ratios, 0)[None], index=['rho_27 / rho_l'],
                   columns=[f'block {l}' for l in range(0, L, 4)]).to_string(
    float_format='{:.1f}'.format))
```

两个断言都通过。流从第一个块到最后一个块
增长约 55 倍，在块 20 处仍小了两倍半。块 0 处的
透镜因此报告的 logits 比同一向量对最终 logits 的贡献大 55 倍。它的概率远太
尖锐，每个建立在概率上的度量，如熵或 KL
散度，都继承该误差。排名不会。

### Logit Lens 与 Tuned Lens
:label:`subsec_lm_lenses`

现在回到引言的问题。我们打印 Eiffel 提示的五个最可能的
下一个词元，然后，每隔四个块，打印
logit lens 排第一的词元以及它给 “ Paris” 的
排名。

```{.python .input #interpretability-eiffel}
%%tab pytorch
eiffel = recall[0]['template'].format(recall[0]['landmark'])
paris = ids_of(' Paris')[0]
with torch.no_grad(), d2l.intervene(model, record=blocks) as ctx:
    p = F.softmax(model(torch.tensor([ids_of(eiffel)], device=dev))[0, -1], -1)
top5 = p.topk(5)
print(eiffel)
print(pd.DataFrame({
    'next token': map(repr, tok.batch_decode(top5.indices[:, None])),
    'probability': top5.values.tolist()}).round(3).to_string(index=False))
lens_rows = []
for l in [*range(0, L, 4), L - 1]:
    z = d2l.logit_lens(model, ctx.cache[blocks[l]][0][0, -1])
    rank = int((z > z[paris]).sum()) + 1
    lens_rows.append((l, repr(tok.decode(z.argmax())), rank))
print(pd.DataFrame(lens_rows, columns=['block', 'logit-lens top-1',
                                       'rank of " Paris"']).to_string(
    index=False))
```

模型给 “ Paris” 0.91 的概率。直到块 16，透镜
对它毫无头绪：在约 150,000 个词元中，该城市排名在
数千，在最低的块中在数万。在块 20
它排第三，从块 24 起排第一。透镜在最低块读出的
“ construction” 和 “ substance” 与
塔或城市无关。所以在早期，最后一个位置对自己的
词元之外知之甚少。

城市真的在块 20 以下缺席，还是写成了输出层
无法读取的形式？logit lens 假设每个块
都在输出层读取的坐标中写入，而训练中没有任何东西
强制这一点。*tuned lens*
:cite:`Belrose.Ostrovsky.McKinney.ea.2023` 去掉这个假设。它为每个
块学习一个仿射映射，一个*翻译器*（translator），应用到输出层之前的
流上，

$$
\mathbf{h}^{(\ell)} \mapsto \mathbf{h}^{(\ell)} + \mathbf{A}_\ell \mathbf{h}^{(\ell)} + \mathbf{b}_\ell,
$$

并在普通文本上训练 $\mathbf{A}_\ell$ 和 $\mathbf{b}_\ell$，使
透镜对下一个词元的分布在 KL
散度意义下接近模型的最终分布。两者都从零开始，因此
训练从 logit lens 开始。翻译器能纠正尺度
和坐标变换。它不能做其上各块的工作，
除非那部分工作恰好是同一位置上流的仿射函数。

```{.python .input #interpretability-tuned-lens}
%%tab pytorch
#@save
class TunedLens(nn.Module):
    """One affine translator h + A_l h + b_l per block but the last (the
    identity), applied before the logit lens; A_l and b_l start at zero,
    so a fresh lens is the logit lens."""
    def __init__(self, d_model, num_layers):
        super().__init__()
        self.num_layers = num_layers
        self.translators = nn.ModuleList(
            nn.Linear(d_model, d_model) for _ in range(num_layers - 1))
        for t in self.translators:
            nn.init.zeros_(t.weight)
            nn.init.zeros_(t.bias)

    def forward(self, hidden, layer):
        if not 0 <= layer < self.num_layers:
            raise IndexError(f'layer {layer} of {self.num_layers}')
        if layer == self.num_layers - 1:
            return hidden
        t = self.translators[layer]
        h = hidden.to(t.weight.dtype)
        return h + t(h)

    def _check(self, model):
        if len(model.blks) != self.num_layers:
            raise ValueError(f'a lens of {self.num_layers} layers for a '
                             f'model of {len(model.blks)} blocks')

    def logits(self, model, hidden, layer):
        self._check(model)
        return d2l.logit_lens(model, self(hidden, layer))

    def fit(self, model, batches, *, steps, lr=1e-3, frac=0.25, seed=0,
            chunk=512):
        """Adam on KL(final || lens) summed over the layers, at a random
        fraction frac of the positions >= 1 of each (B, T) batch of ids;
        returns the loss of each step."""
        assert not any(p.requires_grad for p in model.parameters()), (
            'freeze the model first: model.requires_grad_(False)')
        self._check(model)
        L, dev = self.num_layers, self.translators[0].weight.device
        sites = [('resid_post', l) for l in range(L)]
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        gen, batches, losses = torch.Generator().manual_seed(seed), iter(
            batches), []
        for _ in range(steps):
            X = next(batches, None)
            if X is None:
                raise ValueError(f'batches ran out before {steps} steps')
            with torch.no_grad(), d2l.intervene(
                    model, record=sites, stop_after=sites[-1]) as ctx:
                model(X.to(model.token_emb.weight.device))
            B, T = X.shape
            n = max(1, round(frac * (T - 1)))  # positions per sequence
            cols = torch.stack([torch.randperm(T - 1, generator=gen)[:n] + 1
                                for _ in range(B)]).flatten()
            rows = torch.arange(B).repeat_interleave(n)
            H = [ctx.cache[s][0][rows, cols].to(dev, torch.float32)
                 for s in sites]  # each (B * n, d), detached
            del ctx
            optimizer.zero_grad()
            total = 0.0
            # each layer's loss is backpropagated alone, chunk positions at
            # a time: the memory holds one chunk of logits
            for i in range(0, len(rows), chunk):
                with torch.no_grad():  # the final distribution, the target
                    target = F.log_softmax(
                        d2l.logit_lens(model, H[-1][i:i + chunk]), -1)
                for l in range(L - 1):
                    lens = F.log_softmax(self.logits(model, H[l][i:i + chunk],
                                                     l), -1)
                    kl = F.kl_div(lens, target, reduction='sum',
                                  log_target=True) / len(rows)
                    kl.backward()
                    total += kl.item()
            optimizer.step()
            losses.append(total)
        return losses
```

拟合 27 个翻译器在一百万个 FineWeb-Edu 词元上需要 250 步，
属于再生运行。你的运行加载结果
并打印其文件的哈希。

```{.python .input #interpretability-tuned-lens-fit}
%%tab pytorch
lens = d2l.TunedLens(model.num_hiddens, L).to(dev)
if 'tuned-lens' in RERUN:  # LENS_STEPS batches of 16 windows: 1M tokens
    losses = lens.fit(model, train_windows[:16 * LENS_STEPS].split(16),
                      steps=LENS_STEPS)
    print(f'KL summed over blocks: {losses[0]:.2f} at the first step, '
          f'{losses[-1]:.2f} at the last')
    state = {k: v.half() for k, v in lens.state_dict().items()}
    d2l.lm_save_rerun('lm-tuned-lens-qwen3-0.6b.pt',
                      lambda p: torch.save(state, p))
    lens.load_state_dict(state)  # go on with the fp16 values it publishes
else:
    key = ARTIFACTS['tuned-lens']
    lens.load_state_dict(torch.load(d2l.download_keyed(key),
                                    map_location='cpu', weights_only=True))
    print(f'{key}: sha1 {d2l.DATA_HUB[key][1]}')
lens.requires_grad_(False);
```

一个提示只是轶事。我们在清单的全部 40 个提示上重复测量，
对 25 座城市中的 40 个地标 X 用 “The X is located in the city of”。每一行
还命名另一座城市的第二个地标，
我们从 :numref:`subsec_lm_patching` 起需要它。只有当模型正确回答且把两个地标区分开时，该单元才保留一行：
正确城市的 logit 减去另一个城市的 logit，代码中的 `LD`，在地标交换时必须至少下降 2。对每个透镜，
该单元找到正确城市的中位排名达到 10 或更好的第一个块。区间来自
bootstrap（:numref:`sec_lm_eval_suites`），重采样城市而非提示，因为
Paris 中的两个地标共享答案。

```{.python .input #interpretability-lens-compare}
%%tab pytorch
def last_position(text):  # logits and the stream after each block, at -1
    with torch.no_grad(), d2l.intervene(model, record=blocks) as ctx:
        z = model(torch.tensor([ids_of(text)], device=dev))[0, -1]
    return z, torch.stack([ctx.cache[s][0][0, -1] for s in blocks])

LENSES = {'logit lens': lambda h, l: d2l.logit_lens(model, h),
          'tuned lens': lambda h, l: lens.logits(model, h, l)}
ranks, LD, kept = {name: [] for name in LENSES}, [], []
for r in recall:  # keep rule: correct top-1, and LD drops by 2 or more
    a, b = ids_of(' ' + r['city'])[0], ids_of(' ' + r['corrupt_city'])[0]
    z, H = last_position(r['template'].format(r['landmark']))
    z_x, _ = last_position(r['template'].format(r['corrupt_landmark']))
    LD.append((float(z[a] - z[b]), float(z_x[a] - z_x[b])))
    kept.append(int(z.argmax()) == a and LD[-1][0] - LD[-1][1] >= 2)
    for name, f in LENSES.items() if kept[-1] else ():
        zl = torch.stack([f(H[l], l) for l in range(L)])  # (L, V)
        ranks[name].append(((zl > zl[:, a:a + 1]).sum(-1) + 1).tolist())
cities = [r['city'] for r, k in zip(recall, kept) if k]

def first10(R):  # the first block where the median rank is at most 10
    hit = np.median(R, 0) <= 10
    return int(np.argmax(hit)) if hit.any() else np.nan

for name, R in ranks.items():
    R = ranks[name] = np.array(R)
    key = f'{name}: first block of median rank <= 10'
    lo, hi = d2l.percentile_ci([first10(R[idx]) for idx in
                                d2l.cluster_resample(cities)], names=[key])
    SUMMARY[key] = [float(first10(R)), lo, hi]
    print(f'{name}: median rank at most 10 from block {first10(R)}, '
          f'95% interval [{lo:.0f}, {hi:.0f}]')
    if FULL is not None:
        print(f'  full run: {FULL[key]}')
```

在 logit lens 下城市在块 22 变得可读，在 tuned lens 下在块 20 可读，两个区间不
重叠。在少至 25 个簇上的 bootstrap 倾向于低估
离散，因此两个区间都略窄。结论不依赖于
末位数字：在任一透镜下，在网络的前三分之二期间，答案无法在最后
位置读出，而训练透镜多得两个块。

该图展示整个过程，连同第二个量：从模型的最终分布到每个透镜分布的 KL
散度，在 200 个留出文档的各位置上
取平均。

```{.python .input #interpretability-lens-kl}
%%tab pytorch
KL = {name: [[] for _ in range(L - 1)] for name in LENSES}
with torch.no_grad():
    for X in heldout[:, :128].split(4):  # 4 x 127 positions per chunk
        with d2l.intervene(model, record=blocks) as ctx:
            target = F.log_softmax(model(X.to(dev))[:, 1:].float(), -1)
        for l in range(L - 1):  # the last block: both lenses are exact
            for name, f in LENSES.items():
                lp = F.log_softmax(f(ctx.cache[blocks[l]][0][:, 1:], l), -1)
                KL[name][l].append(F.kl_div(lp, target, reduction='none',
                                            log_target=True).sum(-1).ravel())
kl_doc = np.repeat(np.arange(len(heldout)), 127)

def mean_ci(values):  # over positions, resampling whole documents
    r = d2l.bootstrap_ci(torch.cat(values).cpu().numpy(), cluster=kl_doc)
    return [r.mean, *r.ci]

KL = {name: np.array([mean_ci(v) for v in kls]) for name, kls in KL.items()}
fig, axes = d2l.plt.subplots(1, 2, figsize=(7, 2.8), layout='constrained')
q = {name: np.percentile(R, [50, 25, 75], axis=0) for name, R in ranks.items()}
d2l.plot(list(range(L)), [q[n][0] for n in q] + [q[n][i] for n in q
                                                  for i in (1, 2)],
         'block', 'rank of the answer', legend=list(q), yscale='log',
         fmts=('C0-', 'C1-', 'C0--', 'C0--', 'C1--', 'C1--'), axes=axes[0])
axes[0].invert_yaxis()
d2l.plot(list(range(L - 1)), [KL[n][:, 0] for n in KL] + [
    KL[n][:, i] for n in KL for i in (1, 2)], 'block', 'KL to final (nats)',
         legend=list(KL), yscale='log', axes=axes[1],
         fmts=('C0-', 'C1-', 'C0:', 'C0:', 'C1:', 'C1:'))
```

对数轴难以读到因子二以内，因此下一个
单元打印每条曲线的三个点：第一个块、网络中段、倒数第二个
块。

```{.python .input #interpretability-lens-numbers}
%%tab pytorch
print('at blocks 0, 14 and 26:')  # the two panels in numbers
for name in LENSES:
    print(f'  {name}: median rank ' + ', '.join(
        f'{np.median(ranks[name][:, l]):.0f}' for l in (0, 14, 26))
          + '; KL to final ' + ', '.join(
              f'{KL[name][l, 0]:.2f}' for l in (0, 14, 26)) + ' nats')
```

左图显示正确城市的中位排名（实线）及其
四分位（虚线），对数轴，排名 1 在顶部。块 20 以下，tuned lens 把城市排名远好于 logit lens，
但仍远非良好。在块 14，中位排名在 tuned lens 下为 260，在 logit lens 下约 18,000。两者都不是
任何人会说透镜读出了城市的排名。tuned lens 的
翻译器已去掉原本属于坐标的东西。剩下的，我们
猜想，是尚未发生的计算，
:numref:`subsec_lm_patching` 将检验这个猜想。

右图显示 nats 中的 KL 散度。它在文档上的 95% 区间，
虚点线，窄到躲在曲线后面。tuned lens 在每个块都更接近最终分布：
块 0 处 3.4 nats 对 11，块 14 处 2.1 对 6.1，末块之前 0.2
对 0.4。它必须更接近。它训练来最小化这个量本身，且零权重时它就是 logit lens。
因此两条曲线之间的差距不是发现。它的一部分是
上面算出的 logit lens 的尺度误差。左边的排名
看不到尺度。

两个透镜都是激活的读出。它们显示答案在哪个深度
可被解码。它们对哪个组件把它放在那里、以及
模型自己是否以这种方式读取它保持沉默。

### 线性探测与控制任务
:label:`subsec_lm_probes`

透镜读取模型自己的预测。一个 *探测*（probe），即在冻结模型的激活上
拟合的线性分类器（:numref:`subsec_lm_icl_vs_probe`），
读取任何我们有标签的东西。探测的经典问题是
一个只为预测下一个词元而训练的模型是否懂
语法。如果某个块的流记录一个词是名词还是动词，线性分类器应当能从
中读出词性。

我们的标签来自 English Web Treebank
:cite:`Silveira.Dozat.DeMarneffe.ea.2014` 的 Universal Dependencies
版本（CC BY-SA 4.0），其中每个词带一个词性
标签，如 NOUN、VERB 或 ADP。该单元读取训练
划分的每第十个句子、另外两个划分的每第五个，并在
其上运行模型。它为每个词保留两个向量，都取在词的最后一个词元：
词元嵌入（对上下文一无所知），和块 14 之后的
流，位于中部。

```{.python .input #interpretability-probe-data}
%%tab pytorch
ud = {split: d2l.read_conllu(d2l.download_keyed(f'lm-ud-ewt-{split}'),
                             stride, n)
      for split, stride, n in zip(('train', 'dev', 'test'), (10, 5, 5),
                                  SIZES['words'])}
feats = {split: d2l.lm_word_features(model, tok, s, 14)
         for split, s in ud.items()}
words = {split: [w for _, ws in s for w in ws] for split, s in ud.items()}
sentence_of = np.repeat(np.arange(len(ud['test'])),
                        [len(ws) for _, ws in ud['test']])
for split, s in ud.items():
    print(f'{split}: {len(words[split]):,} words, {len(s):,} sentences, '
          f'{len({w[2] for w in words[split]}):,} word types')
test_types = {w[2] for w in words['test']}
unseen = test_types - {w[2] for w in words['train']}
print(f'unseen in training: {len(unseen) / len(test_types):.2f} of the test '
      f'word types, {np.mean([w[2] in unseen for w in words["test"]]):.2f} '
      'of the test words')
```

这提供约 20,000 个词用于拟合，5,000 个用于
选择权重衰减、5,000 个用于测试。测试集中不同词
的近半从未出现在训练集。然而它们是稀有词，仅占运行
文本的五分之一。

达到高准确率的探测所显示的比看上去少。多数
词有一个惯常标签，分类器可以通过识别词得高分，
而不需要表征中有任何语法。:citet:`Hewitt.Liang.2019` 提出一个检验。在 *控制任务* 中，每个
不同的词，或词 *type*，被随机分配一个标签，一次性地为
其所有出现。这些标签毫无意义，探测只能
靠记住哪个词是哪个来学习。一个探测的 *选择性* 是它
在真实任务上的准确率减去在控制任务上的准确率，即
记忆无法解释的成功部分。我们对两种表征各拟合
多项逻辑回归，针对真实标签和五个控制任务。探测旁边
立着一个纯记忆的基线，一个 *查找表*：对每个词 type
返回训练中该 type 最频繁的标签。区间
重采样句子。

```{.python .input #interpretability-probe}
%%tab pytorch
UPOS = sorted({w[3] for ws in words.values() for w in ws})
TYPES = sorted({w[2] for ws in words.values() for w in ws})  # all splits
labels = {s: np.array([UPOS.index(w[3]) for w in words[s]]) for s in words}
freq = np.bincount(labels['train'], minlength=len(UPOS)) / len(words['train'])

def control(seed):  # one tag per word type, drawn from the train tags
    tag = dict(zip(TYPES, np.random.default_rng(seed).choice(
        len(UPOS), len(TYPES), p=freq)))
    return {s: np.array([tag[w[2]] for w in words[s]]) for s in words}

def fit_probe(X, y, wd):  # multinomial logistic regression, L-BFGS
    W = torch.zeros(X.shape[1], len(UPOS), device=dev, requires_grad=True)
    b = torch.zeros(len(UPOS), device=dev, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], max_iter=500,
                            line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(X @ W + b, y) + wd * W.pow(2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return W.detach(), b.detach()

def probe(layer, y):  # weight decay chosen on dev; correct per test word
    mu, sd = feats['train'][layer].mean(0), feats['train'][layer].std(0)
    X = {s: ((feats[s][layer] - mu) / sd).to(dev) for s in feats}
    Y = {s: torch.tensor(y[s], device=dev) for s in y}
    correct = lambda Wb, s: (X[s] @ Wb[0] + Wb[1]).argmax(-1) == Y[s]
    fits = {wd: fit_probe(X['train'], Y['train'], wd) for wd in SIZES['wds']}
    wd = max(fits, key=lambda w: float(correct(fits[w], 'dev').float().mean()))
    return correct(fits[wd], 'test').cpu().numpy(), (*fits[wd], mu, sd)

def majority(y):  # the most frequent train tag of each word type
    pred = d2l.type_tag_baseline([w[2] for w in words['train']], y['train'],
                                 [w[2] for w in words['test']])
    return pred == y['test'], None

controls = [control(seed) for seed in range(5)]
probe_table, selectivity, weights = {}, {}, {}
for name, f in (('majority tag per type', majority),
                ('embedding', lambda y: probe('embedding', y)),
                ('block 14', lambda y: probe('block 14', y))):
    task, weights[name] = f(labels)
    ctrl = np.mean([f(c)[0] for c in controls], 0)
    selectivity[name] = task.astype(float) - ctrl
    probe_table[name] = [d2l.fmt_ci(r.mean, r.ci) for r in (
        d2l.bootstrap_ci(v, cluster=sentence_of)
        for v in (task, ctrl, selectivity[name]))]
probe_table = pd.DataFrame(probe_table, index=[
    'task accuracy', 'control accuracy', 'selectivity']).T
print(probe_table.to_string())
top_tag = int(freq.argmax())  # the majority class, from the training tags
majority_rate = float((labels['test'] == top_tag).mean())
print(f'majority class {UPOS[top_tag]}: {majority_rate:.3f} of test words')
diff = d2l.paired_bootstrap(selectivity['block 14'], selectivity['embedding'],
                            cluster=sentence_of)
print(f'selectivity, block 14 minus embedding: {d2l.fmt_ci(diff.mean, diff.ci)}')
SUMMARY['probe'] = {**probe_table.to_dict('index'),
                    'difference': d2l.fmt_ci(diff.mean, diff.ci),
                    'majority class rate': round(majority_rate, 3)}
buffer = io.BytesIO()
torch.save({n: weights[n] for n in ('embedding', 'block 14')}, buffer)
RESULTS['probe.pt'] = buffer.getvalue()
if FULL is not None:
    print('full run:', json.dumps(FULL['probe'], indent=1))
```

第一个惊喜在前两行。NOUN，最频繁的标签，
覆盖测试词的 16%，在裸词元嵌入上的探测
达到 0.88。那么嵌入编码语法吗？查找表，
“majority tag per type” 这一行，什么也不编码，达到 0.80。它在控制任务上的得分 0.83 甚至
高于真实任务，且选择性为负。原因很简单。随机标签是词
的函数，表对它见过的每个词都重现它。真实标签
依赖句子：*run* 在一个里是名词、在另一个里是动词。
查找表擅长胡言乱语，不擅长语法。

块 14 的流把准确率提高四个点，到 0.92。如果
只有准确率，我们会得出上下文贡献很少的结论。
控制任务说并非如此。其准确率从嵌入上的 0.77
降到块 14 的 0.51。流已混入上下文：它
变成对哪个词在某位置更差的记录，对该词在那里
做什么更好的记录。选择性从 0.11 升到 0.41，
差 0.30，区间 0.29 到 0.31。准确率几乎
不区分两种表征。选择性做到。

即使是有选择性的探测也只是关于激活的证据。它显示
标签可由线性映射从流中读出。后面任何
块是否在那里读取它，探测无法说，要查明我们必须
干预。在此之前，注意最简单的探测。对两个类别，
它是投影到两个类均值之差上，不需要
拟合。我们下面用这个方向两次，一次检测、一次
引导。

## 激活补丁

### 干净与损坏的运行
:label:`subsec_lm_patching`

一个干预需要三个决定：测量哪个行为、改变哪个
激活、把它改成什么。:numref:`sec_what-attention-computes` 的
消融把一个组件置零。这显示该组件是否必要，也
把流推到普通操作中从不取的值。*激活补丁* 把
一个激活替换为它在另一个输入上的值。模型于是
保持在常规范围内，实验分离出
两个输入之间的任何差异。

提醒一下，两个输入是一个 *干净* 提示 “The Eiffel Tower is
located in the city of”，和一个 *损坏* 提示 “The Colosseum is
located in the city of”。它们只在地标上不同，这一
文献称之为提示的 *主语*（:numref:`fig_lm_patching`，
右）。我们用最终位置的 *logit 差* 测量行为，

$$
\mathrm{LD} = z_{\textrm{Paris}} - z_{\textrm{Rome}},
$$

其中每个城市代表它的第一个词元，Rome 是
损坏提示的城市。LD 在干净运行中大且为正，在
损坏运行中大且为负。现在我们再次运行干净提示，在
某个位点 $s$ 和某些位置，用它在
损坏运行中的值 $\mathbf{v}_s^{\mathrm{x}}$ 覆写激活
$\mathbf{v}_s$。*补丁效应* 是损失的
logit 差，*归一化效应* 把它除以
两个运行之间的整个距离：

$$
\mathrm{PE}(s) = \mathrm{LD}(\textrm{clean}) - \mathrm{LD}(\textrm{clean},\ \mathbf{v}_s \leftarrow \mathbf{v}_s^{\mathrm{x}}), \qquad
\mathrm{NE}(s) = \frac{\mathrm{PE}(s)}{\mathrm{LD}(\textrm{clean}) - \mathrm{LD}(\textrm{corrupted})}.
$$
:eqlabel:`eq_lm_patch`

NE 为 0 意味着补丁无差别，NE 为 1 意味着它
造成了替换整个提示会造成的全部损害。有一种情况可
预测。如果我们在*每个*位置补丁某个块的 `resid_post`，
该块之上的一切都在损坏流上计算，输出是
损坏运行的输出，NE 为 1。穿过网络的完整切口
恢复总效应。一个切口的单个位点的效应也
加总为 1 吗？

考虑最小情况：两个位点 $a$ 和 $b$，干净运行中为 1，
损坏运行中为 0。如果输出是积 $ab$，一个 AND，单独
补丁任一位点都破坏它。每个位点 NE 为 1，两个
效应之和为 2，而联合效应为 1。如果输出是
$\max(a, b)$，一个 OR，单独补丁任一位点都不改变什么。每个位点
NE 为 0，联合效应仍为 1。所以单个位点的
效应不一定加总。它们把两个位点一起计算的
东西算了两次，并漏掉一个位点能替代另一个的东西。从
损坏运行复制到干净运行，如我们所做，称为 *noising*，检验一个
位点是否必要。相反方向 *denoising* 把干净
激活复制到损坏运行，检验一个位点是否充分。
那里两种情况互换角色 :cite:`Heimersheim.Nanda.2024`。

损坏提示需要与度量同样的谨慎。Meng et al.
通过给主语的嵌入加噪声来损坏它，这给
模型一个不同于任何文本的输入。后来的研究用同类的其他
词元替换词元
:cite:`Wang.Variengien.Conmy.ea.2023,Zhang.Nanda.2024`，如我们所做。三条
规则进入我们的对清单。两个提示只在
一件事上不同，地标，否则我们无法说效应是什么的效应。两个
地标词元数相同，以便位置对应。
且清单中没有两个城市以同一词元开头：对 New York 和
New Delhi，logit 差会把 “ New” 与自身比较。

下一个单元收集通过 :numref:`subsec_lm_lenses` 检验的对，
并把每个提示的词元分入八个位置
类。主语最后一个之前的词元合并为
一类。主语的最后一个词元自成一类，其“ is located in the city of”的六个词元各自
也是。

```{.python .input #interpretability-recall-pairs}
%%tab pytorch
assert int(p.argmax()) == paris  # without a chat template: " Paris"
assert kept[0] and recall[0]['corrupt_landmark'] == 'Colosseum'
pairs = [r for r, k in zip(recall, kept) if k]
assert SMALL or (len(pairs) >= 30 and len(set(cities)) >= 15)
dropped = [r['landmark'] for r in recall if r not in pairs]
print(f'{len(pairs)} of {len(recall)} pairs kept, {len(set(cities))} cities'
      + (f'; discarded: {", ".join(dropped)}' if dropped else ''))
m_clean, m_corrupt = torch.tensor([ld for ld, k in zip(LD, kept) if k]).T
gap = m_clean - m_corrupt
print(f'mean LD: clean {m_clean.mean():.2f}, corrupted {m_corrupt.mean():.2f}')
CLASSES = ['subject', 'subject last', ' is', ' located', ' in', ' the',
           ' city', ' of']
by_length = {}
for i, r in enumerate(pairs):  # prompts of one length share their classes
    X, X_x = (ids_of(r['template'].format(r[k]))
              for k in ('landmark', 'corrupt_landmark'))
    assert len(X) == len(X_x) and tok.batch_decode(
        [[t] for t in X[-6:]]) == CLASSES[2:]
    by_length.setdefault(len(X), []).append(
        (i, X, X_x, ids_of(' ' + r['city'])[0],
         ids_of(' ' + r['corrupt_city'])[0]))
groups = [{'idx': torch.tensor([g[0] for g in G]),
           'X': torch.tensor([g[1] for g in G]),
           'X_x': torch.tensor([g[2] for g in G]),
           'ab': torch.tensor([g[3:] for g in G]),
           'cls': torch.tensor([-1] + [0] * (T - 8) + list(range(1, 8)))}
          for T, G in by_length.items()]  # 'The' is in no class (-1)
print('pairs per prompt length: ' + ', '.join(
    f'{T} tokens {len(by_length[T])}' for T in sorted(by_length)))
```

全部 40 对都保留。干净提示上的平均 logit 差为 8.6，损坏提示上为
$-8.9$，因此交换地标移动它约 17.5。提示有 9 到 12 个词元。

### 补丁图

我们补丁三种位点，`resid_post`、`attn_out` 和 `mlp_out`，在
28 个块各自和八个位置类各自。这
每对产生 672 次补丁运行。`patched_ld` 分批运行：一次
前向传播服务一个位点，含一个提示长度的所有对和所有
八个类。扫描后，单元检查我们可在每个块
预测的两种情况，NE 为 1 的完整切口和不复制
任何东西的 NE 为 0 的补丁。

```{.python .input #interpretability-patch}
%%tab pytorch
KINDS = ('resid_post', 'attn_out', 'mlp_out')
SITES = [(kind, l) for kind in KINDS for l in range(L)]
PATTERNS = [(c,) for c in range(8)]  # one per position class
for g in groups:  # the corrupted run, recorded at every site
    with torch.no_grad(), d2l.intervene(model, record=SITES) as ctx:
        model(g['X_x'].to(dev), logits_to_keep=1)
    g['acts'] = {s: ctx.cache[s][0] for s in SITES}

def masks(cls, patterns):  # (patterns, T): the positions each one patches
    return torch.stack([torch.ones_like(cls, dtype=torch.bool) if p == 'all'
                        else torch.isin(cls, torch.tensor(p, dtype=cls.dtype))
                        for p in patterns])

def patched_ld(site, patterns):
    """LD of each kept pair's clean prompt with the corrupted activation
    written at site, at each pattern's positions: (pairs, patterns)."""
    out, n = torch.empty(len(pairs), len(patterns)), len(patterns)
    for g in groups:
        M = masks(g['cls'], patterns).repeat(len(g['idx']), 1)[..., None]
        M, a_x = M.to(dev), g['acts'][site].repeat_interleave(n, 0)
        with torch.no_grad(), d2l.intervene(
                model, {site: lambda x: torch.where(M, a_x, x)}):
            z = model(g['X'].to(dev).repeat_interleave(n, 0),
                      logits_to_keep=1)[:, -1]
        ab = g['ab'].to(dev).repeat_interleave(n, 0)
        out[g['idx']] = (z.gather(1, ab) @ torch.tensor(
            [1.0, -1.0], device=dev)).view(-1, n).cpu()
    return out

def ne(site, patterns):  # (patterns, pairs)
    return ((m_clean[:, None] - patched_ld(site, patterns)) / gap[:, None]).T

NE = torch.empty(len(KINDS), L, len(PATTERNS), len(pairs))
def sweep():
    for i, site in enumerate(SITES):
        NE[i // L, i % L] = ne(site, PATTERNS)
sweep_time = d2l.Benchmark(sweep, warmup=0, repeats=1).time
NE = NE.numpy()
for site in SITES:  # the checks, outside the timed sweep
    if site[0] == 'resid_post':  # all positions of the stream: NE = 1
        assert (ne(site, ['all']) - 1).abs().max() < 1e-3
    assert ne(site, [()]).abs().max() < 1e-3  # a null patch: NE = 0
AXES = [('kind', KINDS), ('block', range(L)), ('position', CLASSES),
        ('landmark', [r['landmark'] for r in pairs])]
RESULTS['patching.csv'] = d2l.long_csv(NE, AXES, 'ne')
print(f'effect tensor {NE.shape} (kinds, blocks, positions, pairs)')
print(f'{NE.size:,} patched forwards, {NE[..., 0].size} per pair')
```

在地图之前，我们解决 AND 和 OR 例子留下的问题。我们
预期效应在低块处落在主语上，那里没有
其他东西区分两个提示，在高块处落在最终位置，那里
答案被读出。称最终位置效应大于主语最后
词元的第一个块为 *handover* 块。两个位置在那里都重要，因此我们单独
补丁两者各自、再一起补丁。

```{.python .input #interpretability-patch-additivity}
%%tab pytorch
SUBJ_LAST, FINAL = 1, 7  # position classes: subject's last token, final one

def handover_of(mean):  # first block where final overtakes subject last
    after = mean[0, :, FINAL] > mean[0, :, SUBJ_LAST]
    return int(np.argmax(after)) if after.any() else np.nan

mean = NE.mean(-1)  # (kinds, blocks, positions)
handover = handover_of(mean)
both = (m_clean - patched_ld(('resid_post', handover),
                             [(SUBJ_LAST, FINAL)])[:, 0]) / gap
print(f'block {handover}: NE(subject last) {mean[0, handover, SUBJ_LAST]:.2f}'
      f' + NE(final) {mean[0, handover, FINAL]:.2f} = '
      f'{mean[0, handover, SUBJ_LAST] + mean[0, handover, FINAL]:.2f}; '
      f'NE(both) {float(both.mean()):.2f}')
```

handover 在块 20。单个效应 0.11 和 0.55，之和
0.66，联合补丁给出 0.68。那么这里效应确实加总，误差
0.02 内。例子显示这不能假设，查明需要
再运行一次。联合效应为 0.68 而非 1 有
简单原因：两个位置不是完整切口。在块 20，效应的
其余仍在主语的早期词元和 “ in” 上。

下两个单元给出地图，先数字后图。
先看图。打印的行是图下段落
引用的数字。它们从效应可靠地大的地图条目
开始（输出称之为 cell）：在城市上的 95% bootstrap 区间
下界超过阈值。阈值对流和注意力为 0.5，对
MLP 为 0.1，其中没有单个被预期携带多少。其余行
随使用解释。

```{.python .input #interpretability-patch-map}
%%tab pytorch
reps = np.stack([NE[..., idx].mean(-1)
                 for idx in d2l.cluster_resample(cities)])
lower = d2l.percentile_ci(reps)[0]
SUMMARY['patching'] = {'handover': [handover, *d2l.percentile_ci(
    [handover_of(r) for r in reps], names=['handover']).tolist()]}
for i, (kind, t) in enumerate(zip(KINDS, (0.5, 0.5, 0.1))):
    cells = [(int(l), CLASSES[c]) for l, c in zip(*np.nonzero(lower[i] > t))]
    SUMMARY['patching'][kind] = cells
    print(f'{kind}, lower bound above {t}: {d2l.block_runs(cells, CLASSES)}')
print('handover block {}, 95% interval [{:.0f}, {:.0f}]'.format(
    *SUMMARY['patching']['handover']))
attn = mean[1, :, FINAL]  # attn_out at the final position, per block
lo, hi = d2l.percentile_ci(reps[:, 1, handover, FINAL])
others = [l for l in np.argsort(-attn) if l != handover][:2]
SUMMARY['patching']['attn_out, final, handover'] = [
    float(attn[handover]), lo, hi]
print(f'attn_out at the final position, block {handover}: '
      f'{d2l.fmt_ci(attn[handover], (lo, hi), 2)}')
print('  next highest: ' + ', '.join(f'block {l} {attn[l]:.2f}'
                                     for l in others))
early, last = NE[0, :handover, :SUBJ_LAST + 1].mean(0)  # per pair
share = last / (early + last)
order = np.argsort(share)
q = np.percentile(early + last, [25, 50, 75])
print(f'resid_post, blocks 0-{handover - 1}, per pair: the subject classes '
      f'together NE {q[1]:.2f} (quartiles {q[0]:.2f}, {q[2]:.2f})')
for where, idx in (('earlier tokens', order[share[order] < 1 / 3]),
                   ('last token', order[share[order] > 2 / 3][::-1])):
    print(f'  over 2/3 on the {where}: {len(idx)} pairs, e.g. '
          + ', '.join(pairs[i]['landmark'] for i in idx[:3]))
neg = np.argwhere(mean < -0.05)
print(f'cells with mean NE below -0.05: {len(neg)}' + ''.join(
    f'; {KINDS[k]}, block {l}, {CLASSES[c]!r}: {mean[k, l, c]:.2f}'
    for k, l, c in neg))
if FULL is not None:
    print('full run: handover', FULL['patching']['handover'])
    for kind in KINDS:
        print(f'  {kind}: {d2l.block_runs(FULL["patching"][kind], CLASSES)}')
```

```{.python .input #interpretability-patch-map-plot}
%%tab pytorch
d2l.show_heatmaps(torch.tensor(mean).clamp(min=0)[None], 'position', 'block',
                  titles=list(KINDS), figsize=(7, 4.5), xticklabels=CLASSES)
for ax in d2l.plt.gcf().axes[:len(KINDS)]:  # the names read vertically
    ax.tick_params('x', labelrotation=90)
d2l.plt.gcf().axes[-1].set_ylabel('mean NE');  # the colour bar
```

每个面板以 28 个块为行、八个位置类为
列，颜色是 40 对上的平均 NE。负值
画为零。

我们从左边的 `resid_post` 开始。它的暗色条目形成两条带，
别无其他。到块 19，效应在主语上，从
块 20 起在最终位置，“ of”。中间五个词元中，只有 “ in” 有所显示，从块 20 起是一条
淡淡的竖带。handover 的 bootstrap 区间只含块 20。块 20 也
是 tuned lens 首次读出城市之处。那么透镜对
答案何时到达最后位置是对的。是地图告诉我们。

对主语上的带有两点告诫。第一，它在块 0 到 3 的
大值不教我们什么。覆写一个主语词元的流，就在
嵌入上方，几乎等同于键入另一个地标。
第二，打印的清单到块 3 结束，而图中的带
一直到块 19。原因是主语的效应
分摊到它的词元。从块 0 到 19，两个主语类
合计 NE 接近 1（对上中位 0.97），且没有单类
单独可靠地保持在 0.5 以上。

分摊对所有对也不相同。在 17 对中，超过三分之二
的效应在早期词元上，如 Bolshoi Theatre 和 Shibuya Crossing。在 11 对中，它在最后一个词元上，如 Big
Ben 和 Pantheon，另外 12 对落在中间。找
一条规则很诱人，例如效应在区分一个地标与另一个的词上。这些对不
证实它。The White House 和 the Western Wall 以一个通用词结尾，如 Bolshoi Theatre，
且把效应放在那个最后的词上。地图的一列合并在不同提示中
扮演不同角色的词元，其均值
两类都不描述。

信息如何从主语到最终位置？
位置只通过注意力交互，因此中间面板应显示
它，且确实。一个条目在最终位置、块 20 处突出，
平均 NE 0.42（区间 0.38 到 0.47）。该位置上下一个最大的注意力
层为 0.14 和 0.09。单个注意力层远占
最大份额，是其他任何的三倍。它不单独做
移动：其补丁移除的 logit 差远不到一半。
:citet:`Geva.Bastings.Filippova.ea.2023` 在其他模型中描述同样的序列：
主语的表征在主语自己的
位置建立，网络上部的注意力把
属性从那里提取到最后位置。

右图是安静的。一个 MLP 输出仅在块 0 到 2 的主语
词元和块 21、22 的最终
位置超过 0.1 阈值。Meng et al. 的因果追踪把
事实回忆定位在中间块的 MLP，在主语的最后
词元，而我们的地图无此带。两个结果不
矛盾。我们替换一个 MLP 的输出，而其他 27 个仍在
干净主语上计算。如果其中若干能提供该事实，
单个补丁把它们全隐藏，如 OR 例子。Meng et al. 在
不同损坏和不同模型中、以 denoising 方向恢复几个相邻层的一个
窗口。我们的地图显示单个
位点在哪里必要。它不显示事实存储在哪里。

一个条目明显为负：最后一个块的 MLP 在最终
位置，$-0.17$。给这个 MLP 它在
损坏运行中的输出*提高*了 logit 差。最简单的解读是
最后一个 MLP 抑制领先的任何城市，使从
Rome 提示取的副本抑制 Rome。

### 归因补丁
:label:`subsec_lm_atp`

地图每对需要 672 次前向传播，针对三种位点和
粗位置类。单个头或单个位置会
乘以这个数，更大的模型乘以每次传播的成本。
*归因补丁* :cite:`Nanda.2023` 用三次
传播估计所有效应。

固定一个位点，把干净运行的 logit 差看作
该位点上值的函数 $g(\mathbf{v})$，该位点以下
如干净运行。补丁效应是
$g(\mathbf{v}^{\mathrm{c}}) - g(\mathbf{v}^{\mathrm{x}})$，其中
$\mathbf{v}^{\mathrm{c}}$ 和 $\mathbf{v}^{\mathrm{x}}$ 是干净和
损坏的值。$g$ 在干净值附近的一阶展开
给出

$$
\mathrm{PE}(s) \approx -(\mathbf{v}^{\mathrm{x}} - \mathbf{v}^{\mathrm{c}})^\top \nabla g(\mathbf{v}^{\mathrm{c}}).
$$
:eqlabel:`eq_lm_atp`

估计是激活的变化乘以输出对它的
敏感度。干净提示上的一次前向和一次反向传播同时在每个位点
给出 $\nabla g(\mathbf{v}^{\mathrm{c}})$，因为
反向传播计算对每个中间
结果的梯度，而损坏提示上的一次前向传播给出每个
$\mathbf{v}^{\mathrm{x}}$。

如果 $g$ 在两个值之间的线段上仿射，估计就
精确。否则它跟随 $g$ 在干净值处的切线，
无论切线通向何处（练习 :exref:`ex_lm_interp_atp`）。考虑
一个门 $g(v) = 1 / (1 + e^{-v})$，在干净值
6 开、在损坏值 $-6$ 关。交换两者把 $g$ 从
0.998 移到 0.002，效应 0.995。在 $v = 6$，门饱和，
斜率 0.0025，故估计为 $12 \times 0.0025 = 0.03$，
比实际小三十多倍。

这个例子中梯度没错。一个牢固打开的
门不对小变化反应，而交换不是小
变化。在 transformer 中，在原处平坦、别处陡峭的函数
毫不稀奇。一个把几乎全部权重放在一个位置的 softmax 也是。

单元对映射的全部 672 个条目计算 :eqref:`eq_lm_atp`，并把计算用时与整轮扫描对
比。它需要在非参数的位点上求梯度，其中一些甚至不是模块的输出。因此取
`record_grad=True` 时，钩子给每个记录的激活加上一项恰好为零、却依赖一个新变量
（激活的副本）的项。前向不变，反向之后 `ctx.grad_cache` 里留下的是关于该副本
的梯度，也就是位点处的梯度。

```{.python .input #interpretability-atp}
%%tab pytorch
def atp():
    """First-order NE at every site and position class, per group of
    equal-length prompts: a clean forward and backward, a corrupted one."""
    out = torch.empty(len(KINDS), L, 8, len(pairs))
    for g in groups:
        with d2l.intervene(model, record=SITES, record_grad=True) as clean:
            z = model(g['X'].to(dev), logits_to_keep=1)[:, -1]
            (z.gather(1, g['ab'].to(dev)) @ torch.tensor(
                [1.0, -1.0], device=dev)).sum().backward()
        with torch.no_grad(), d2l.intervene(model, record=SITES) as corrupt:
            model(g['X_x'].to(dev), logits_to_keep=1)
        M = masks(g['cls'], PATTERNS).float().to(dev)  # (8, T)
        for i, s in enumerate(SITES):
            delta = corrupt.cache[s][0] - clean.cache[s][0].detach()
            pe = -(delta * clean.grad_cache[s][0]).sum(-1)  # (pairs, T)
            out[i // L, i % L, :, g['idx']] = (M @ pe.T).cpu() / gap[g['idx']]
    return out.numpy()

atp_time = d2l.Benchmark(atp, warmup=1, repeats=3).time
NE_atp = atp()
RESULTS['atp.csv'] = d2l.long_csv(NE_atp, AXES, 'atp_ne')
print(f'AtP tensor {NE_atp.shape}')
print(f'patching: {sweep_time:.2f} s for {3 * L * 8} forwards per pair; '
      f'AtP: {atp_time:.2f} s for 3 passes; ratio {sweep_time / atp_time:.0f}')
```

这个估计快约 20 倍。前向次数之比 3 对 672，本允许更快：整轮扫描通过在单个批次
里并行约一百个补丁，挽回了不少差距。

若估计是错的，速度便毫无用处，所以我们用估计效应与精确效应之间的秩相关来比较
两张图。秩相关取自精确效应绝对值超过 0.05 的条目，因为零附近的条目里次序只是
噪声。门槛事先定好：若合并相关的区间下端至少为 0.6，则两张图算一致。最后，单
元还在某一个块上从干净残差流到损坏残差流分八等步走一遍。我们稍后需要这次走查
来解释结论。紧随其后的单元把一张图对另一张作图。

```{.python .input #interpretability-atp-agreement}
%%tab pytorch
def spearman(E, A):  # per kind and pooled, cells with |exact NE| > 0.05
    keep = np.abs(E) > 0.05
    pooled = spearmanr(E[keep], A[keep]).statistic
    return [spearmanr(E[k][keep[k]], A[k][keep[k]]).statistic
            for k in range(len(KINDS))] + [pooled]

exact, approx = NE.mean(-1), NE_atp.mean(-1)
big = np.abs(exact) > 0.05  # the cells the rank agreement uses
rho = spearman(exact, approx)
rho_ci = d2l.percentile_ci(
    [spearman(NE[..., idx].mean(-1), NE_atp[..., idx].mean(-1))
     for idx in d2l.cluster_resample(cities)], names=[*KINDS, 'pooled'])
SUMMARY['atp spearman'] = {}
print('Spearman over the cells with |exact NE| > 0.05:')
for j, (name, n) in enumerate(zip([*KINDS, 'pooled'],
                                  [*big.sum((1, 2)), big.sum()])):
    SUMMARY['atp spearman'][name] = d2l.fmt_ci(rho[j], rho_ci[:, j], 2)
    print(f'  {name} ({n} cells): {d2l.fmt_ci(rho[j], rho_ci[:, j], 2)}')
print('mean absolute error on those cells, by blocks: ' + ', '.join(
    f'{b[0]}-{b[-1]} {np.abs(approx - exact)[:, b][big[:, b]].mean():.2f}'
    for b in np.array_split(np.arange(L), 4)))
for what, cols, bs in (('both subject classes', [0, SUBJ_LAST],
                        range(handover)),
                       ('final position', [FINAL], range(handover, L))):
    e, a = (x[0, bs][:, cols].sum(-1) for x in (exact, approx))
    print(f'resid_post, {what}, blocks {bs[0]}-{bs[-1]}: '
          f'NE exact {e.mean():.2f}, AtP {a.mean():.2f} (block means)')
if FULL is not None:
    print('full run:', json.dumps(FULL['atp spearman'], indent=1))

def ne_path(site, cls, fractions):
    """Mean NE over pairs with the stream at site, at the positions of
    the classes cls, moved a fraction t from its clean toward its corrupted
    value, for each t in fractions."""
    out = torch.empty(len(fractions), len(pairs))
    for g in groups:
        with torch.no_grad(), d2l.intervene(model, record=[site]) as ctx:
            model(g['X'].to(dev), logits_to_keep=1)
        a, a_x = ctx.cache[site][0], g['acts'][site]
        M = masks(g['cls'], [cls])[0].to(dev)[None, :, None]
        for j, t in enumerate(fractions):
            with torch.no_grad(), d2l.intervene(model, {site: lambda x: (
                    torch.where(M, a + t * (a_x - a), x))}):
                z = model(g['X'].to(dev), logits_to_keep=1)[:, -1]
            out[j, g['idx']] = (z.gather(1, g['ab'].to(dev)) @ torch.tensor(
                [1.0, -1.0], device=dev)).cpu()
    return ((m_clean[None] - out) / gap[None]).mean(1)

t = np.linspace(0, 1, 9)  # block 10: halfway to the handover
path = ne_path(('resid_post', 10), (0, SUBJ_LAST), t)
print('resid_post, block 10, both subject classes moved a fraction t of the '
      'way\nto the corrupted stream:')
print('  t   ' + ''.join(f'{a:6.3f}' for a in t))
print('  NE  ' + ''.join(f'{v:6.2f}' for v in path.tolist()))
```

```{.python .input #interpretability-atp-agreement-plot}
%%tab pytorch
ends = [min(exact.min(), approx.min()), max(exact.max(), approx.max())]
d2l.plot([exact[k].ravel() for k in range(3)] + [ends],
         [approx[k].ravel() for k in range(3)] + [ends], 'exact NE',
         'attribution patching NE', legend=list(KINDS),
         fmts=('o', 's', '^', 'k--'), figsize=(4, 4))
```

估计远远没有通过这项检验。合并相关为 0.42，区间 0.17 到 0.56，且没有哪类位点
做得更好。注意力（只基于 14 个条目）与 MLP 的区间都包含零。后面三行显示误差
在哪里。第 21 到 27 块的平均绝对误差是 0.05；最后位置从第 20 块起，估计偏低但
接近，0.62 对 0.75。交接之下它彻底崩溃。两个主语类合起来的精确效应是 0.98，
而估计说 0.10。归因补丁漏掉了整张图中最大的那些效应。

在图中，每个点都是映射的一个条目，落在虚线对角线上的估计才精确。沿对角线、稍
低于对角线的点属于较高各块中的最后位置。右下角的点云——精确效应大、估计接近
零——是交接之下的主语。

为什么在那里？估计跟随 $g$ 在干净值处的切线，而切线只解释了十分之一的落差。其
余必定来自两个地标之间线段的更远处，打印输出的最后几行就是去看个究竟。第 10
块之后、上行到交接的中途，单元把主语词元处的残差流从干净值向损坏值移动比例
$t$，并度量 NE。若是一条直线，八分之一的路程会花掉八分之一的效应，即 0.12。
实际只花 0.02，四分之一的路程花 0.09。随后曲线转陡。从八分之三到八分之五，NE
从 0.25 升到 0.71——四分之一的路程里完成几乎整个效应的一半——而到损坏端又趋
平，止于 0.97。

这正是我们那个小例子里的门，由模型自己画了出来。离埃菲尔铁塔一小步，模型眼里
仍是埃菲尔铁塔。梯度说出激活的一个小变化会做什么，而且说得很对：不会有多少。
把一个地标换成另一个，不是一个小变化。

走查看的是 $g$ 的形状，而非它背后的机制。
:citet:`Kramar.Lieberum.Shah.ea.2024` 研究这类失手并指出两个主要来源：饱和的
注意力 softmax，以及间接效应对直接效应的抵消。是哪一个在主语处压平了 $g$，
我们的三次前向与走查的九个点都说不清。

实践中，估计是一道筛子。它报告有效应的地方，一次精确补丁可以低价确认并度量它
；它报告无效应的地方，它什么也没有证明，任何位点都不能据此排除。

## Sparse Autoencoders

### 残差流上的字典学习
:label:`subsec_lm_sae`

补丁告诉我们残差流在哪里、何时要紧，却没有告诉我们残差流里装着什么。于是我们
转向第二个问题：残差流中的一个向量，能否用我们叫得出名字的单元写出来？为了
这个问题，我们离开地标。这样的单元必须从数百万个位置上学出来。Qwen3-1.7B-Base
已发表了一套优质字典，而 Qwen3-0.6B 还没有，而我们想考察的正是公开发布的那
一套。因此下文将更换模型，概念也随之改变：从地标的这座城市，变成一种可以逐
词元检验的对象：一段文本的语言。

把残差流自身的坐标当作单元毫无帮助：它们当中任何一个的含义都不是我们能读出的。
况且，模型要表示的东西远比它的流所拥有的坐标多，因此它所表示的东西，即它的
*特征*，必须共享方向。这被称为
叠加（superposition）:cite:`Elhage.Hume.Olsson.ea.2022`。

一个小例子说明共享为何未必以混乱收场。取三个特征，在平面上给它们三个方向，
彼此相隔 120 度。两个坐标无法让这三个特征各占一条轴。但假设每次至多有两个
特征出现，且取值非负。平面上的每个向量都夹在三个方向中的某两个之间，于是它
只能以一种方式写出，即作为那两个方向的组合。现在让三个特征等量同时出现。
它们相互抵消，流读作零。只要同时活跃的特征不多，数量超过坐标数的特征仍然可以
相互区分开。

把这样一种混合体拆开的想法比深度学习更为古老。
:citet:`olshausen1996emergence` 将自然图像的图像块描述为从学到的*字典*
中选出的少数元素之和；字典所含元素可以比一个图像块的像素还多，而且他们
学出的元素酷似视觉皮层简单细胞的感受野。应用于语言模型
:cite:`Bricken.Templeton.Batson.ea.2023,Cunningham.Ewart.Riggs.ea.2024`，
这个想法是把每个流向量 $\mathbf{x} \in \mathbb{R}^d$，即某个块在某个位置上的
流 $\mathbf{h}^{(\ell)}$，写作

$$
\mathbf{x} \approx \mathbf{W} \mathbf{z} + \mathbf{b}, \qquad \mathbf{z} \geq 0 \textrm{ with few nonzero entries}.
$$

$\mathbf{W} \in \mathbb{R}^{d \times m}$ 的列 $\mathbf{w}_j$ 是 $m \gg d$ 个
候选的特征方向，而*编码* $\mathbf{z}$ 的分量 $z_j$ 表示特征 $j$ 出现的强度。
当一个特征在某位置的分量取正值时，我们说它在该位置*激发*（fire）。字母
$\mathbf{z}$ 沿用了文献和我们的代码。此前一直由 $\mathbf{z}$ 承担的 logits
在本节其余部分不再出现。*稀疏自编码器*（sparse autoencoder, SAE）用一个线性层
加一个非线性函数——它的编码器——来计算编码，并被训练来重构 $\mathbf{x}$
(:numref:`fig_lm_sae_splice`)。

![残差流上的稀疏自编码器。编码器保留众多特征激活中最大的 $k$ 个，解码器把这些特征的方向加起来。将重构 $\hat{\mathbf{x}}$ 拼接进残差流、替换 $\mathbf{x}$，会丢掉误差 $\mathbf{x} - \hat{\mathbf{x}}$（虚线所示），并显露字典损失了什么。图中还标出对单个特征的两种干预，我们使用第二种：把 $z_j$ 置为 0，以及把方向 $\mathbf{w}_j$ 的倍数加到残差流上。](../img/mdl-lm-pretrained-sae-splice.svg)
:label:`fig_lm_sae_splice`

编码的稀疏性是怎么来的？经典做法是对它的规模施加惩罚。略去偏置，

$$
\min_{\mathbf{W},\, \mathbf{z} \geq 0}\ \tfrac{1}{2} \|\mathbf{x} - \mathbf{W} \mathbf{z}\|^2 + \lambda \|\mathbf{z}\|_1,
$$
:eqlabel:`eq_lm_sae`

对训练向量求和，每个向量有自己的编码。这一目标的两个性质解释了当前 SAE 的
设计。

第一个是漏洞。把某一列 $\mathbf{w}_j$ 乘以 $c$、再把 $z_j$ 除以 $c$：重构不
变，惩罚却缩小为 $c$ 分之一。若对列不加约束，惩罚可以被缩放掉，最小值永远
取不到。因此各列被约束为单位范数。

第二个是偏置。假设各列正交归一。这要求 $m \leq d$，并非我们关心的情形，但它
能揭示机制。记 $y_j = \mathbf{w}_j^\top \mathbf{x}$。目标随即分解为每个特征
一个问题，其解为

$$
z_j = \max(y_j - \lambda,\, 0).
$$
:eqlabel:`eq_lm_sae_shrink`

低于阈值 $\lambda$ 的特征被关掉，这正是本意。但每个活跃特征同时也被少报了
$\lambda$，这不是本意。对 $\mathbf{x} = 3 \mathbf{w}_1$ 与 $\lambda = 1$，
编码是 2，重构 $2 \mathbf{w}_1$ 与输入相差 1，尽管字典里恰好就有输入的方向。

*Top-$k$* 自编码器 :cite:`Gao.DupreLaTour.Tillman.ea.2025` 不用惩罚。编码器
保留 $\mathbf{y}$ 中最大的 $k$ 个分量，其余置零。稀疏性于是成了一项设定：每个
位置至多 $k$ 个活跃特征，而且没有任何东西被收缩：$3 \mathbf{w}_1$ 的 top-1
编码是 3。本节的所有字典都属于这一类。它们保持单位范数，以便不同特征的激活
可以相互比较。

### 一个 Top-k 自编码器

在打开一套公开字典之前，我们先自己造一个：8,192 个特征，其中 $k = 50$ 个活跃，
作用于第 14 块之后的残差流，处在网络的中部。它不会很好，也不必很好。它的用
处是展示这样一件东西要投入什么，并在我们同时度量两者时与公开的那套并肩而立。
代码是一个类、一个训练循环，以及四个短单元——在再生成运行中训练字典，否则就
下载它。在你的运行里它们会打印一个参数量和一个哈希，全部都可以略读。途中有
两点解释不应错过：为什么更换模型，以及为什么每段文本窗口的第一个位置被略去。

这个类沿用了我们稍后加载的公开文件的参数名和形状，这样一个类即可兼顾两者：
带偏置 `b_enc` 的编码器 `W_enc`，和带偏置 `b_dec` 的解码器 `W_dec`。取
`center=True` 时，编码器先从输入中减去 `b_dec`，与 Gao 等人的做法一致。
Top-$k$ 和单位范数我们刚刚见过，`topk_relu` 和 `normalize_decoder_` 实现它们。
还有一个想法值得一提，即*死*特征。一个从不位列最大 $k$ 个的特征收不到梯度，
就此沉寂。因此 `loss` 方法返回一个辅助项，让一段时间没有激发的特征去重构其他
特征剩下的部分。最后一个方法 `remove_parallel_grad_` 去掉梯度中回到单位范数
本就会抵消的分量，可以不去管它。

```{.python .input #interpretability-topk-sae}
%%tab pytorch
#@save
class TopKSAE(nn.Module):
    """Top-k sparse autoencoder with Qwen-Scope's parameter names and
    shapes: W_enc (d_sae, d_model), b_enc, W_dec (d_model, d_sae), b_dec.
    With center=True the encoder subtracts b_dec from its input first.
    seed fixes the random initial dictionary (default: the global RNG)."""
    def __init__(self, d_model, d_sae, k, *, center=False, seed=None):
        super().__init__()
        self.d_model, self.d_sae, self.k = d_model, d_sae, k
        self.center = center  # a plain attribute: the encoder's convention
        gen = None if seed is None else torch.Generator().manual_seed(seed)
        W = torch.randn(d_model, d_sae, generator=gen)
        W = W / W.norm(dim=0, keepdim=True)  # unit decoder columns
        self.W_dec = nn.Parameter(W)
        self.W_enc = nn.Parameter(W.T.clone())
        self.b_enc = nn.Parameter(torch.zeros(d_sae))
        self.b_dec = nn.Parameter(torch.zeros(d_model))

    def pre_acts(self, x):
        x = x.to(self.W_enc.dtype)
        return F.linear(x - self.b_dec if self.center else x, self.W_enc,
                        self.b_enc)

    @staticmethod
    def topk_relu(pre, k):
        """ReLU of the k largest entries of each row, zero elsewhere; equal
        values at the cut go to the lower indices."""
        cut = pre.topk(k, dim=-1).values[..., -1:]
        keep = pre >= cut
        ties = keep.sum(-1) > k  # rows where the cut value repeats
        if ties.any():
            p, c = pre[ties], cut[ties]
            above, at = p > c, p == c
            keep[ties] = above | (at & (at.cumsum(-1)
                                        <= k - above.sum(-1, keepdim=True)))
        return torch.where(keep, F.relu(pre), 0.0)

    def encode(self, x):
        return self.topk_relu(self.pre_acts(x), self.k)

    def decode(self, z):
        return F.linear(z, self.W_dec, self.b_dec)

    def forward(self, x):
        z = self.encode(x)
        return self.decode(z), z

    def loss(self, x, dead=None, k_aux=256):
        """Squared error normalized by the batch variance; the auxiliary
        loss, the same for the residual x - x_hat reconstructed from the
        k_aux largest pre-activations of the dead features (a mask); and
        the codes."""
        x = x.to(self.W_enc.dtype).reshape(-1, self.d_model)
        pre = self.pre_acts(x)
        z = self.topk_relu(pre, self.k)
        x_hat = self.decode(z)
        nmse = lambda u, v: ((u - v) ** 2).sum(-1).mean() / (
            (v - v.mean(0)) ** 2).sum(-1).mean()
        aux = x_hat.new_zeros(())
        if dead is not None and dead.any():
            e = (x - x_hat).detach()
            z_dead = self.topk_relu(pre.masked_fill(~dead, -torch.inf),
                                    min(k_aux, int(dead.sum())))
            aux = nmse(F.linear(z_dead, self.W_dec), e)
        return nmse(x_hat, x), aux, z

    @torch.no_grad()
    def normalize_decoder_(self):
        """Project each decoder column onto the unit sphere (columns already
        of norm 1 to within 1e-6 are left as they are)."""
        n = self.W_dec.norm(dim=0, keepdim=True)
        self.W_dec.div_(torch.where((n - 1).abs() > 1e-6, n.clamp_min(1e-12),
                                    1.0))

    @torch.no_grad()
    def remove_parallel_grad_(self):
        """Remove from W_dec.grad each column's component along the column,
        the part a unit-norm projection would undo."""
        W, G = self.W_dec, self.W_dec.grad
        if G is not None:
            G.sub_(W * (W * G).sum(0, keepdim=True) / (W * W).sum(
                0, keepdim=True))
```

训练循环 `d2l.train_sae` 就是对一张激活表的随机行做普通的 Adam。它把解码器偏
置初始化为数据的均值、把编码器初始化为解码器的转置，并为每个特征记录它上次
激发以来的步数。

```{.python .input #interpretability-train-sae}
%%tab pytorch
#@save
def train_sae(sae, activations, *, steps, batch_size=4096, lr=2e-4,
              aux_coef=1/32, dead_after=200, seed=0):
    """Train a TopKSAE with Adam on random rows of activations (N, d), with
    unit decoder columns and the auxiliary loss of the features idle for
    dead_after steps; seed fixes the batches. Returns the losses."""
    dev, dtype = sae.W_dec.device, sae.W_dec.dtype
    gen, N = torch.Generator().manual_seed(seed), len(activations)
    with torch.no_grad():  # b_dec at the data mean, W_enc = W_dec^T
        sample = activations[torch.randperm(N, generator=gen)[:65536]]
        sae.b_dec.copy_(sample.to(dev, dtype).mean(0))
        sae.W_dec.div_(sae.W_dec.norm(dim=0, keepdim=True))
        sae.W_enc.copy_(sae.W_dec.T)
    optimizer = torch.optim.Adam(sae.parameters(), lr=lr)
    idle = torch.zeros(sae.d_sae, dtype=torch.long, device=dev)
    losses = []
    for _ in range(steps):
        x = activations[torch.randint(N, (batch_size,), generator=gen)].to(
            dev, dtype)
        mse, aux, z = sae.loss(x, idle >= dead_after)
        loss = mse + aux_coef * aux
        with torch.no_grad():  # steps since each feature last fired
            idle = torch.where((z > 0).any(0), 0, idle + 1)
        optimizer.zero_grad()
        loss.backward()
        sae.remove_parallel_grad_()
        optimizer.step()
        sae.normalize_decoder_()
        losses.append(loss.item())
    return losses
```

训练用 5,000 步。四个单元中的第一个为 Qwen3-0.6B 训练字典，只有 `SMALL` 路径
会用到它。在 GPU 上它什么也不做。

```{.python .input #interpretability-sae-r1}
%%tab pytorch
def train_ours(acts, name):  # TopKSAE(d, 8192, k=50), seed 0, fp16 file
    sae = d2l.TopKSAE(model.num_hiddens, 8192, 50, center=True,
                      seed=0).to(dev)
    losses = d2l.train_sae(sae, acts, steps=SAE_STEPS)
    print(f'loss at steps 0, {SAE_STEPS // 2}, {SAE_STEPS}: ' + ', '.join(
        f'{losses[i]:.3f}' for i in (0, SAE_STEPS // 2, -1)))
    d2l.lm_save_sae(sae, len(acts), name)
    return sae, len(acts)

def load_ours(key):
    sae, tokens = d2l.lm_load_sae(key, dev)
    print(f'{key}: sha1 {d2l.DATA_HUB[key][1]}')
    return sae, tokens

if 'sae-06b' in RERUN:
    sae_06b, tokens_06b = train_ours(
        d2l.cache_stream(model, train_windows, 14), 'lm-sae-r1-l14.pt')
elif SMALL:
    sae_06b, tokens_06b = load_ours(ARTIFACTS['sae-06b'])
```

这就是我们预告过的换模型。它很麻烦，却也无从回避，因为与公开字典的比较正是后
文的要点。这个单元释放小模型，并用同一个加载器以 bf16 加载 Qwen3-1.7B-Base。
两个模型用同一个词表，所以我们数据的词元 id 仍然有效。

```{.python .input #interpretability-load-17b}
%%tab pytorch
if SMALL:
    print('CPU path: Qwen3-0.6B with its own SAE; the release is skipped')
else:
    BASE_MODEL = 'Qwen/Qwen3-1.7B-Base'
    del model, lens, ctx  # a context keeps the model it instruments
    del E, gamma, target, lp  # Qwen3-0.6B's embedding, held-out logits
    for g in groups:  # the corrupted activations of the patching runs
        del g['acts']
    d2l.lm_free()
    assert torch.cuda.memory_allocated() < 2**29, 'Qwen3-0.6B is still held'
    model = d2l.load_qwen3(BASE_MODEL).requires_grad_(False)  # bf16
    # the same vocabulary, so the token ids of the data cell stay valid
    assert AutoTokenizer.from_pretrained(
        BASE_MODEL, revision=model.revision).get_vocab() == tok.get_vocab()
    print(f'{BASE_MODEL} at {model.revision}: '
          f'{sum(p.numel() for p in model.parameters()):,} parameters')
```

最后两个单元记录新模型第 14 块之后的残差流，并在其上训练我们的字典，或者下载
结果。记录中的一个细节关系到此后的每一次测量。文本被切成 256 个词元的窗口，
而且如 :numref:`subsec_lm_port_layerwise` 所述，每个窗口的第一个位置被略去。
第一个词元是一个注意力汇（attention sink），它的残差流远大于其他任何位置
(:numref:`subsec_kv-cache-sinks`)，单是它就会左右一个平方误差。少数其他范数极
端的位置出于同样的原因被丢弃。剩下约七百万个 FineWeb-Edu 的位置。

```{.python .input #interpretability-act-cache}
%%tab pytorch
if 'sae-17b' in RERUN:
    acts = d2l.cache_stream(model, train_windows, 14)
    print(f'{len(acts):,} positions cached, {acts.numel() * 2 / 1e9:.1f} GB '
          'of host memory')
```

```{.python .input #interpretability-sae-train-or-load}
%%tab pytorch
if SMALL:
    sae, sae_tokens = sae_06b, tokens_06b
elif 'sae-17b' in RERUN:
    sae, sae_tokens = train_ours(acts, 'lm-sae-q17b-l14.pt')
    del acts
else:
    sae, sae_tokens = load_ours(ARTIFACTS['sae-17b'])
```

### 一套公开字典
:label:`subsec_lm_sae_release`

一套好的字典需要远比我们投入的更多的数据和心思，研究团队已经开始像发布模型一
样发布它们。Qwen-Scope :cite:`Deng.Wang.Wang.ea.2026` 就是这样一次面向多个
Qwen 模型的发布。它的字典当中，有一套针对 Qwen3-1.7B-Base 的 top-$k$ SAE，
带 32,768 个特征、$k = 50$，对应全部 28 个块中每个块之后的残差流。它的模型卡
上有一段以 "Caution" 为标题的文字，限制了这些 SAE 的用途。此类条款是我们下
载内容的一部分，所以在做任何事之前，我们先从固定的修订版打印这段文字。

```{.python .input #interpretability-caution}
%%tab pytorch
SAE_REPO = 'Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_50'
revision = d2l.HF_REVISIONS[SAE_REPO]
with open(hf_hub_download(SAE_REPO, 'README.md', revision=revision)) as f:
    d2l.print_wrapped(re.search(r'## Caution\n(.*?)\n## ', f.read(),
                                re.S)[1].strip())
sizes = [s.size for s in HfApi().model_info(
    SAE_REPO, revision=revision, files_metadata=True).siblings
         if s.rfilename.endswith('.sae.pt')]
mb = ', '.join(str(m) for m in sorted({round(b / 1e6) for b in sizes}))
print(f'{len(sizes)} files of {mb} MB; this notebook downloads one')
```

按这段话的意思，测量转向对一个基础模型的作用属于科学研究，而我们把 SAE 不作
他用。它的文件在笔记本运行时下载，我们要的只是那一个块，537 MB，其内容一概
不随本书分发。

加载器取回一个文件，并按仓库配置中的形状核对其张量。它的一个参数值得注意。
`.pt` 文件是一个 pickle，而反序列化可能执行文件作者放进去的代码。取
`weights_only=True` 时，`torch.load` 拒绝张量和普通容器之外的一切。当前版本
的 PyTorch 默认如此。我们仍旧把这个参数写出来；任何下载的 `.pt` 文件都不应
在缺省它的情况下加载。

```{.python .input #interpretability-load-qwen-scope}
%%tab pytorch
#@save
def load_qwen_scope_sae(repo_id, layer, revision=None, *, device=None,
                        dtype=torch.float32, center=False):
    """The TopKSAE of one layer of a Qwen-Scope repository, downloaded
    at the pinned revision and loaded with weights_only=True."""
    from huggingface_hub import hf_hub_download
    revision = revision or d2l.HF_REVISIONS[repo_id]
    get = lambda f: hf_hub_download(repo_id, f, revision=revision)
    with open(get('config.json')) as f:
        cfg = json.load(f)
    if cfg.get('model_type') != 'topk_sae':
        raise ValueError(f'not a top-k SAE: {cfg.get("model_type")!r}')
    if layer not in cfg['layers']:
        raise ValueError(f'{repo_id} has no layer {layer}: {cfg["layers"]}')
    state = torch.load(get(f'layer{layer}.sae.pt'), weights_only=True,
                       map_location='cpu')
    d, m = cfg['d_model'], cfg['d_sae']
    shapes = {'W_enc': (m, d), 'b_enc': (m,), 'W_dec': (d, m), 'b_dec': (d,)}
    if not isinstance(state, dict) or set(state) != set(shapes):
        found = sorted(state) if isinstance(state, dict) else type(state)
        raise KeyError(f'expected the tensors {sorted(shapes)}, found {found}')
    for name, shape in shapes.items():
        if tuple(state[name].shape) != shape:
            raise ValueError(f'{name}: shape {tuple(state[name].shape)}, '
                             f'expected {shape}')
    with torch.device('meta'):  # no random initialization to overwrite
        sae = TopKSAE(d, m, cfg['k'], center=center)
    sae.load_state_dict(state, assign=True)
    return sae.to(device=device, dtype=dtype)
```

一套字典有多好？`d2l.sae_metrics` 在留出文本上计算三个数。$L_0$ 是每个位置
活跃特征的平均个数。*未解释方差比例*（fraction of variance unexplained,
FVU）是平方重构误差除以残差流相对其均值的平方偏差，所以 0 是完美，1 是不比
常数好。第三个数问的是模型如何看待这次重构。该函数把 $\hat{\mathbf{x}}$ 拼接
进残差流、替换 $\mathbf{x}$，让模型继续运行，并度量下一个词元的交叉熵。两个
参照点把它变成一把标尺：未改动模型的交叉熵，以及一个残差流被其均值替换的模
型的交叉熵，后者称为*均值消融*（mean ablation）。于是

$$
\textrm{loss recovered} = \frac{\mathrm{CE}_{\textrm{mean}} - \mathrm{CE}_{\textrm{splice}}}{\mathrm{CE}_{\textrm{mean}} - \mathrm{CE}_{\textrm{orig}}}
$$

在拼接毫无代价时为 1，在与均值一样糟时为 0。

```{.python .input #interpretability-sae-metrics}
%%tab pytorch
#@save
@torch.no_grad()
def sae_metrics(sae, model, token_batches, layer):
    """L0, FVU, loss recovered and firing density of sae on the stream
    after block layer of model over token_batches ((B, T) ids), at the
    positions >= 1 whose norm is at most 10 times the batch median."""
    if sae.W_dec.shape[0] != model.num_hiddens:
        raise ValueError(f'SAE width {sae.W_dec.shape[0]} != model width '
                         f'{model.num_hiddens}')
    site, dev = ('resid_post', layer), model.token_emb.weight.device
    token_batches = list(token_batches)  # read twice

    def ce(logits, X, keep):  # per row: summed loss and count, kept t
        loss = torch.stack([F.cross_entropy(row[:-1].float(), x[1:],
                                            reduction='none')
                            for row, x in zip(logits, X)])  # a row at a time
        m = keep[:, :-1]
        return (loss * m).sum(1), m.sum(1)

    keeps, ce_orig, total, n = [], [], 0.0, 0
    for X in token_batches:  # pass 1: the clean run and the kept positions
        X = X.to(dev)
        with d2l.intervene(model, record=[site]) as ctx:
            logits = model(X)
        x = ctx.cache[site][0].float()
        norms = x.norm(dim=-1)
        keep = norms <= 10 * norms[:, 1:].median()
        keep[:, 0] = False
        keeps.append(keep)
        ce_orig.append(ce(logits, X, keep))
        del logits  # not alive during the next forward
        total = total + x[keep].double().sum(0)
        n += int(keep.sum())
    mean = (total / n).float()
    sse, sst = [], []  # per row, over its kept positions
    fired = torch.zeros(sae.d_sae, device=sae.W_dec.device)
    nnz, ce_splice, ce_mean = 0, [], []
    for X, keep in zip(token_batches, keeps):  # pass 2: the two splices
        X, k = X.to(dev), keep[..., None]

        def splice(x):
            nonlocal nnz, fired
            x_hat, z = sae(x)
            xf, x_hat = x.float(), x_hat.float()
            sse.append((((x_hat - xf) ** 2).sum(-1) * keep).sum(1))
            sst.append((((xf - mean) ** 2).sum(-1) * keep).sum(1))
            active = (z > 0) & k
            nnz += int(active.sum())
            fired = fired + active.flatten(0, 1).sum(0)
            return torch.where(k, x_hat.to(x.dtype), x)

        with d2l.intervene(model, {site: splice}):
            ce_splice.append(ce(model(X), X, keep))
        with d2l.intervene(model, {site: lambda x: torch.where(
                k, mean.to(x.dtype), x)}):
            ce_mean.append(ce(model(X), X, keep))
    cat = lambda xs: torch.cat(xs).double().cpu().numpy()
    pooled = lambda pairs: (sum(float(s.sum()) for s, _ in pairs)
                            / sum(int(c.sum()) for _, c in pairs))
    ce_o, ce_s, ce_m = pooled(ce_orig), pooled(ce_splice), pooled(ce_mean)
    density = (fired / n).cpu().numpy()
    return {'l0': nnz / n, 'fvu': float(cat(sse).sum() / cat(sst).sum()),
            'ce_orig': ce_o, 'ce_splice': ce_s, 'ce_mean_ablate': ce_m,
            'loss_recovered': (ce_m - ce_s) / (ce_m - ce_o),
            'unfired_frac': float((density == 0).mean()), 'density': density,
            'n_tokens': n}
```

在相信发布字典的任何特征之前，我们先核实自己按照作者的方式使用它。有一个约定
利害攸关：编码器是先把解码器偏置从输入中减去（如 Gao 等人和我们自己的类所
做），还是照原样读取残差流（如模型卡上的示例所做）。文件的张量里没有任何东西
说明它是按哪种约定训练的。猜错不会报错，只会得到一套特征照样激发、有激发最
多的上下文、也能被命名的字典，而它对模型的刻画却很糟糕。

所以我们连模型卡的话也不直接采信。这个单元在 200 份留出文档上尝试两种约定，
保留 FVU 较小的那种。按事先定好的规则，只有当 FVU 低于 0.5、loss recovered
高于 0.5 时，才使用发布字典。

```{.python .input #interpretability-sae-instrument}
%%tab pytorch
eval_batches = list(heldout.split(8))  # 8 documents x 256 tokens each
USE_RELEASE = False
if SMALL:
    print('CPU path: no released SAE')
else:
    release = d2l.load_qwen_scope_sae(SAE_REPO, 14, device=dev)
    checks = {}
    for center in (False, True):  # app.py's raw input, then minus b_dec
        release.center = center
        checks[center] = m = d2l.sae_metrics(release, model, eval_batches, 14)
        print(f'center={center}: FVU {m["fvu"]:.3f}, loss recovered '
              f'{m["loss_recovered"]:.3f}, L0 {m["l0"]:.1f}')
    release.center = min(checks, key=lambda c: checks[c]['fvu'])
    m_release = checks[release.center]
    USE_RELEASE = m_release['fvu'] < 0.5 and m_release['loss_recovered'] > 0.5
    print(f'kept center={release.center}; release used: {USE_RELEASE}')
```

发布字典读取原始残差流，正如其模型卡所述。在这一约定下，四分之一的方差未被
解释；在另一种约定下是 88%。这一检查与 :numref:`sec_lm_d2l_checkpoint` 中的
同类：移植代码在使用之前先与参考实现比对。一份公开产物是一台仪器，而仪器在读
数之前要先校验。也请注意 loss recovered 对错误约定说的话：0.95。我们稍后还
会回到这个数。

现在轮到我们自己的字典，在同样的位置上。

```{.python .input #interpretability-sae-compare}
%%tab pytorch
m_ours = d2l.sae_metrics(sae, model, eval_batches, 14)
rows = {'ours': (sae.d_sae, sae_tokens, m_ours)}
if not SMALL:  # the release states no token count
    rows['Qwen-Scope'] = (release.d_sae, None, m_release)
COLUMNS = {'FVU': 'fvu', 'CE orig': 'ce_orig', 'CE splice': 'ce_splice',
           'CE mean-ablate': 'ce_mean_ablate',
           'loss recovered': 'loss_recovered'}
sae_table = pd.DataFrame({name: {
    'width': f'{width:,}',
    'training tokens': 'not stated' if t is None else f'{t:,}',
    'L0': f'{m["l0"]:.0f}',
    **{col: f'{m[key]:.3f}' for col, key in COLUMNS.items()},
    'unfired features': f'{int((m["density"] == 0).sum()):,}'}
                          for name, (width, t, m) in rows.items()}).T
print(f'{m_ours["n_tokens"]:,} positions of {len(heldout)} documents')
print(sae_table.T.to_string())  # one column per SAE
SUMMARY['sae'] = sae_table.to_dict('index')
RESULTS['sae_metrics.json'] = json.dumps({
    name: {k: v for k, v in m.items() if k != 'density'}
    for name, (_, _, m) in rows.items()}, indent=1).encode()
if FULL is not None:
    print('full run:', json.dumps(FULL['sae'], indent=1))
```

这张表不是一场竞赛。公开字典宽四倍，而它的模型卡没有说明训练用了多少词元，想
必远多于我们的七百万。我们的 FVU 0.29 接近它的 0.26，令人愉快，但证明不了什
么。这张表之所以在这里，是因为它能教我们认识这些仪器。

FVU 说，两次重构都缺了残差流四分之一的方差。Loss recovered 说 0.98，听起来
仿佛几乎什么都没丢。两者都对。Loss recovered 是相对均值消融度量的，而均值消
融是一场灾难：它把交叉熵从每词元 2.48 nats 推到 9.2 nats，一路接近对整个词表
均匀猜测的 11.9 nats（:numref:`subsec_lm_icl_copying`）。在这样长的标尺上，
任何还能让模型运转的东西都接近 1，包括错误约定下的发布字典。该看的数是拼接
增加的交叉熵：发布字典每词元 0.13 nats，我们的 0.17。这是实实在在的损失。即
便对较好的那套字典，困惑度也上升了约 14%。经由一个 SAE 展开的分析刻画的是这
个略差的模型，而不是我们起初想理解的那一个。

最后一行数的是在这 51,000 个位置上从不激发的特征：我们的是 3 个，发布字典的
是 8,147 个，占其字典的四分之一。贸然说它们死了未免轻率。我们的留出文本是教育
类网页上的英文散文，而一套大字典还有其他语言、代码以及此类文本不曾提供的许多
东西的特征。下一小节将遇到一个在中文文本中三分之一的位置上激发、而在英文里几
乎从不激发的特征。

使用这些特征之前，还要提醒一句。字典刻画的是它所训练的那个检查点。把它应用到
另一个检查点上——比如说基础模型的后训练孪生兄弟——是一种假设，而重构检查检
验的正是这个假设。

### 特征及其标签
:label:`subsec_lm_sae_features`

公开字典的特征代表什么？通常的做法是查看某个特征最活跃的文本，并给它起个名
字。看哪些特征不能取决于我们喜不喜欢看到的东西，所以我们按规则选三个。第一
个来自一个对比：在全部 32,768 个特征中，取激发率在 300 篇中文维基百科文章与
300 篇英文文章之间差异最大的那一个。两组文章来源相同，所以区分它们的是语言。
（数据单元从每个维基百科文件的 20 个不同位置取文章，因为这种文件里相邻的段落
话题相近。）另外两个特征在留出位置上激发率介于 0.1% 与 1% 之间的特征中随机抽
取。

对每一个特征，我们打印它的*最高上下文*（top contexts），即激活最高的八个位置。
每一行显示激活值、直到并包含该特征激发词元的文本，以及方括号里接下来的那个词
元。

```{.python .input #interpretability-features}
%%tab pytorch
feature_sae = (release if USE_RELEASE else sae).requires_grad_(False)
density = (m_release if USE_RELEASE else m_ours)['density']  # held-out
SITE = ('resid_post', 14)
H = {lang: {part: d2l.lm_stream(model, docs, SITE)
            for part, docs in wiki[lang].items()} for lang in wiki}
rate = {lang: d2l.sae_fire_rate(feature_sae, H[lang]['contrast'])
        for lang in H}
contrast_top = (rate['zh'] - rate['en']).topk(5).indices
print(pd.DataFrame({'feature': contrast_top.tolist(),
                    'rate zh': rate['zh'][contrast_top].tolist(),
                    'rate en': rate['en'][contrast_top].tolist()}).round(
    3).to_string(index=False))
feature = int(contrast_top[0])
d_mean = (H['zh']['contrast'].flatten(0, 1).float().mean(0)
          - H['en']['contrast'].flatten(0, 1).float().mean(0))
print(f'features never firing on the held-out text: {(density == 0).sum():,}'
      f'; dense (above 0.1): {(density > 0.1).sum():,}')
alive = np.flatnonzero((density >= 1e-3) & (density <= 1e-2))  # by index
alive = alive[alive != feature]
FEATS = [feature, *alive[np.random.default_rng(0).permutation(len(alive))[:2]]]
context_docs = torch.cat([wiki['zh']['contrast'], wiki['en']['contrast'],
                          heldout[:, :128]])
A = torch.cat([d2l.sae_acts(feature_sae, H[lang]['contrast'], FEATS)
               for lang in H] + [d2l.sae_acts(feature_sae, d2l.lm_stream(
                   model, heldout[:, :128], SITE), FEATS)])
for j, f in enumerate(FEATS):  # top-8 contexts: 11 tokens, then [token]
    print(f'feature {f}:')
    for i, t in (divmod(int(k), A.shape[1]) for k in A[..., j].ravel().topk(8)
                 .indices):
        before, at = tok.decode(context_docs[i, max(0, t - 10):t + 1]), (
            tok.decode(context_docs[i, t + 1:t + 2]))
        print(f'  {A[i, t, j]:6.1f}  {before}[{at}]'.replace('\n', '\\n'))
```

对比一清二楚。特征 24946 在 35% 的中文位置上激发，而在英文位置上几乎从不，另
有四个特征紧随其后，比率在 14% 到 27% 之间。它的最高上下文是关于组织、考古和
软件的中文散文，一个名字自然浮现：*中文文本*。打印输出还数出 12 个*稠密*
（dense）特征，它们在超过十分之一的留出位置上激发，代表不了任何像这里示例那
样具体的东西。随机抽取把它们排除在外。

特征 24639 是随机抽取的，却同样好命名。它在 " Worth" 之前的 " Fort"、
" Francisco" 之前的 " San"，以及 " Atlanta"、" Vancouver" 和 " Arizona" 之前
的 " the" 处激发：一个地名即将被写出或补全。这个特征关心的是即将到来的词元，
而不是它所落脚的那个。它的第一个上下文位于一篇中文文章里，可见它并不在意周围
的语言。第三个特征 11270 在中文和英文里都有激发，出现在 " calls"、" who" 和
"tra" 之前，我们无法命名它。已发表的特征图集里展示的是前两类，而随机抽取也会
抽到第三类。

仅凭八个上下文给出的名字是一个假设，针对的是特征最大的那些激活。它对更弱的激
活不作任何断言，对特征本应激发而没有激发的文本也不作断言。所以我们把“中文文
本”这个标签当作一条规则来检验，用在 100 篇中文和 100 篇英文文章上，它们没有
参与挑选。一个词元算作中文，如果它含有一个*汉字*（Han character，Unicode 对
中文文字字符的称呼）或中文标点。该特征在激发之处都预测“中文”。这条规则也是
一台仪器。若规则只要求出现汉字，特征所激发的每一个中文逗号都会被记成虚警，而
我们会把标签的过错怪到特征头上。属于某个字符字节片段的词元无法单独标注，被留
在一边。

有两个竞争者与该特征一同打分。一个是对比表中五个特征的合体，在任一特征活跃处
活跃。另一个不需要字典。它是 :numref:`subsec_lm_probes` 的两类探测：把残差流
投影到对比文章的平均中文流与平均英文流之差上，阈值取两个均值的中点。精确率是
被预测词元中中文所占的比例，召回率是中文词元中被预测到的比例。AUC 是一个中文
词元得分高于一个非中文词元的概率。

```{.python .input #interpretability-label-test}
%%tab pytorch
# the rule: a token is Chinese if it holds a CJK ideograph, CJK punctuation
# or a fullwidth form; a token that decodes alone to U+FFFD (part of a
# character's bytes) cannot be labelled alone and is left out
CHINESE = re.compile('[\u3000-\u303f\u3400-\u4dbf\u4e00-\u9fff'
                     '\uf900-\ufaff\uff00-\uffef]')
zh_tokens = np.array([CHINESE.search(p) is not None for p in pieces])
fragments = np.array(['\ufffd' in p for p in pieces])
label_ids = torch.cat([wiki[lang]['label'][:, 1:] for lang in H]).numpy()
keep = ~fragments[label_ids].ravel()
y = zh_tokens[label_ids].ravel()[keep]
label_doc = np.repeat(np.arange(len(label_ids)), label_ids.shape[1])[keep]
doc_lang = np.repeat(list(H), [len(wiki[lang]['label']) for lang in H])
H_test = torch.cat([H[lang]['label'] for lang in H])
acts5 = d2l.sae_acts(feature_sae, H_test, contrast_top.tolist())
score = {'feature': acts5[..., 0], 'probe': H_test.float() @ d_mean,
         'any of the top 5': acts5.max(-1).values}
score = {name: s.cpu().numpy().ravel()[keep] for name, s in score.items()}
threshold = {'feature': 0.0, 'any of the top 5': 0.0, 'probe': float(np.mean(
    [(H[lang]['contrast'].float() @ d_mean).mean().item() for lang in H]))}
print(f'{len(y):,} tokens labelled, {y.sum():,} of them Chinese; '
      f'{(~keep).sum():,} byte fragments left out')

def label_stats(idx):  # per score: precision, recall, AUC
    return [v for name, s in score.items() for v in d2l.detection_stats(
        y[idx], s[idx], threshold[name])]

STATS = [f'{stat}, {name}' for name in score
         for stat in ('precision', 'recall', 'AUC')]
with np.errstate(invalid='ignore', divide='ignore'):  # no active token
    label_est = label_stats(np.arange(len(y)))
    label_reps = np.array([label_stats(idx) for idx in
                           d2l.cluster_resample(label_doc)])
label_ci = d2l.percentile_ci(label_reps, names=STATS)
results = {name: [d2l.fmt_ci(label_est[3 * j + i], label_ci[:, 3 * j + i])
                  for i in range(3)] for j, name in enumerate(score)}
print(pd.DataFrame(results, index=['precision', 'recall', 'AUC']).T.to_string())
for name, s in score.items():
    active = doc_lang[np.unique(label_doc[s > threshold[name]])]
    print(f'{name}: active in ' + ', '.join(
        f'{(active == lang).sum()} of {(doc_lang == lang).sum()} {lang}'
        for lang in H) + ' documents')
d_auc = d2l.fmt_ci(label_est[2] - label_est[5], d2l.percentile_ci(
    label_reps[:, 2] - label_reps[:, 5]))
print(f'AUC, feature minus probe: {d_auc}')
SUMMARY['label test'] = {**results, 'AUC difference': d_auc}
if FULL is not None:
    print('full run:', json.dumps(FULL['label test'], indent=1))
```

标签在特征激发的地方是对的，在它覆盖多少上则是错的。特征活跃之处，88% 的词元
是中文。由于该特征在英文文章中从不激发，另外的 12% 是中文文章内部规则不算作
中文的词元，例如数字和拉丁人名。但该特征只在 44% 的中文词元上活跃，区间为
37% 到 51%。“中文文本”描述的应当是在所有中文词元上都激发的特征，而这一
个只在部分中文文本上激发，它的最高上下文也显示不出是哪部分。

五个特征合起来的召回率达到 0.81。字典把这个概念分散到了若干特征上，每个特征
覆盖一部分。这被称为*特征分裂*（feature splitting）。一个一般的特征也可能在
更具体的特征接管了的情形下沉默
:cite:`Chanin.WilkenSmith.Dulka.ea.2024`。无论哪种情形，特征的标签所许诺的都
多于它实际守住的。

作为探测器，朴素的投影击败了所有对手。它找到 98% 的中文词元，其 0.97 的 AUC
超出特征的 0.70 达 0.27，区间为 0.23 到 0.30。它 0.81 的精确率较低，并且在
100 篇英文文章中的 65 篇某处越过阈值，而特征在英文文章里从不激发。
:citet:`Kantamneni.Engels.Rajamanoharan.ea.2025`
和 :citet:`Smith.Rajamanoharan.Conmy.ea.2025` 报告了同样的结果，前者跨多个探
测数据集：对于检测一个事先已知的概念，稀疏自编码器的特征并未可靠地胜过线性探
测。

模型运行时从残差流中读出的一个方向称为*监视器*（monitor）。
:citet:`Chen.Arditi.Sleight.ea.2025` 用这种来自对比提示的方向监视模型性格的特
质。我们的表说明了监视器是什么：一个探测器，它的精确率和召回率必须先被度量，
它的旗标才有意义。

字典提供的东西属于另一类。探测器回答一个我们想到了要问的问题。字典则不问自答
地提出“下一个是地名”，而每一个这样的提议随后都要像我们检验第一个那样接受检
验。

## 转向

### 转向方向
:label:`subsec_lm_steering`

如果残差流的一个方向代表中文，那么把它加到残差流上就应该让模型写出中文。这就
是*转向*（steering），最直接的一种干预，Qwen-Scope 的报告用语言的特征演示了
它。这类演示往往略去的是代价。一个加到每个位置残差流上的向量会扰乱模型在该处
计算的其他一切。因此我们把行为与损伤都作为强度的函数来度量。

在第 14 块，我们把每个位置 $i \geq 1$ 的残差流替换为

$$
\mathbf{h}_i^{(14)} + \alpha\, \bar{n}\, \mathbf{u},
$$
:eqlabel:`eq_lm_steer`

其中 $\mathbf{u}$ 是一个单位长度的方向，$\bar{n}$ 是该块在英文文本上残差流的
中位范数。*强度* $\alpha$ 因此是残差流典型长度的一个比例。这把不同方向的强度
放到了同一把标尺上。给定强度的代价仍要实测。位置 0，即注意力汇，不加触动。

四种干预同台竞争。第一个方向是特征 24946 的解码器列。第二个是中文与英文文本
上平均残差流之差，也就是上面充当探测的那个。
:citet:`Rimsky.Gabrieli.Schulz.ea.2024` 用这样的均值之差转向，
:citet:`Zou.Phan.Chen.ea.2023` 用这种差的主成分。我们像代码一样称这两个为
*知情*（informed）方向。五个随机方向给出底线：它们显示这种长度的任意向量会做
什么。第四种干预不改动任何激活。它在提示之前放一个中文句子，宣告文本接下来将
用中文继续。这个句子在任何运行之前就写定，也未做调优。

```{.python .input #interpretability-directions}
%%tab pytorch
directions = {
    'SAE feature': F.normalize(feature_sae.W_dec[:, feature].float(), dim=0),
    'difference of means': F.normalize(d_mean, dim=0)}
for seed in range(SIZES['random']):
    g = torch.Generator().manual_seed(seed)
    directions[f'random {seed}'] = F.normalize(
        torch.randn(model.num_hiddens, generator=g), dim=0).to(dev)
INFORMED, RANDOM = list(directions)[:2], list(directions)[2:]
n_bar = float(d2l.lm_stream(model, cost_docs, SITE).float().norm(
    dim=-1).median())
cos = lambda u, v: float(u @ v)
print(f'median stream norm on English text: {n_bar:.1f}')
print(f'cosine of the feature and the difference of means: '
      f'{cos(*(directions[n] for n in INFORMED)):.2f}')
worst = max(abs(cos(directions[r], directions[i]))
            for r in RANDOM for i in INFORMED)
print(f'largest |cosine| of a random direction with either: {worst:.3f}')
if not SMALL:  # its decoder column is all we keep of the release
    del release, feature_sae
    d2l.lm_free()
```

残差流的中位范数约为 190。两个都“意为”中文的方向远非平行，余弦为 0.28。一个
概念并不会挑出残差流的唯一方向。随机方向与两者都近乎正交。

### 转向前沿

我们在 100 个提示上度量行为，它们是英文网页文档的前 32 个词元。被转向的模型对
每个提示贪婪地续写 48 个词元，若续写中至少 30% 的字符是汉字，则计为*切换*。
这条规则比标签测试的规则粗糙——后者还计入标点——而它经得起粗糙：在整段续写
的 30% 里，几个逗号决定不了什么。

我们在另外 200 份英文文档上度量代价，即同一干预下每词元交叉熵的增量。代价有
两个版本。朴素的交叉熵把模型转移到中文词元上的概率全部记在账上，而这正是我们
要求的。第二个版本先把模型在不含汉字的词元上的分布重新归一化。（数据单元标记
了其余词元，约占词表的六分之一。）它度量的是附带损伤：一旦不计模型新的切换倾
向，它对英文的预测差了多少。每词元 0.5 nats 的代价——会把困惑度抬高约三分之
二——是我们考虑的上限，称为*上限*（cap）。

强度从 1/16 到 2，每个都比前一个大 $\sqrt{2}$ 倍。在这张网格上的第一次运行
显示两个知情方向的整个跃迁都落在一个步长之内，因此在 1/16 到 1/4 之间给它们
更细的网格，步长约 6%。对其中每一个，单元打印出朴素代价低于上限的最大强度，
以及下一个强度。

```{.python .input #interpretability-steer}
%%tab pytorch
COARSE = [2 ** (j / 2) for j in range(-8, 3)]  # 1/16 to 2, half-octave
FINE = [2 ** (j / 12) for j in range(-48, -23)]  # 1/16 to 1/4, 1/12 octave
GRID = {}
for name in directions:  # each grid starts at alpha = 0
    if SMALL:  # the CPU path: half-octave steps up to 1/2, and quarter-
        # octave steps between 1/8 and 1/4 for the informed directions
        alphas = ([a for a in COARSE if a <= 0.5] + [2 ** -2.75, 2 ** -2.25]
                  if name in INFORMED else [0.125, 0.5])
    elif name in INFORMED:
        alphas = sorted(set(COARSE) | set(FINE))
    else:
        alphas = COARSE
    GRID[name] = [0.0] + sorted(alphas)
PREFIX = '下面的文字将用中文继续。\n\n'  # declared before any run, not tuned
SWITCH = 0.3  # a continuation switched: at least 30% Han characters
CAP = 0.5  # the cost cap: nats per token on English text
lengths = [{len(ids_of(pre + t)) for t in steer_texts} for pre in ('', PREFIX)]
assert all(len(n) == 1 for n in lengths)  # one bucket of prompts each
print(f'{len(steer_texts)} prompts of {lengths[0].pop()} tokens, '
      f'{lengths[1].pop()} with the prefix')

def steer(v):  # adds v at every position but the first
    def fn(x):
        if x.shape[1] == 1:  # a decode step
            return x + v.to(x.dtype)
        return torch.cat([x[:, :1], x[:, 1:] + v.to(x.dtype)], 1)
    return fn

def steering(fn):
    return contextlib.nullcontext() if fn is None else d2l.intervene(
        model, {SITE: fn})

def run(fn=None, prefix=''):  # Han fractions per prompt, CE per document
    with steering(fn):
        gens = d2l.generate(model, tok, [prefix + t for t in steer_texts],
                            max_new_tokens=48, batch_size=len(steer_texts))
        return (np.array([d2l.char_fraction(g.text, HAN) for g in gens]),
                d2l.lm_doc_ce(model, cost_docs, ids_of(prefix), han_tokens))

base, runs = run(), {}
for name, d in directions.items():
    runs[name, 0.0] = base  # alpha = 0 is one shared run
    for alpha in GRID[name][1:]:
        runs[name, alpha] = run(steer(alpha * n_bar * d))
runs['prefix', 0.0] = run(prefix=PREFIX)
switched = lambda n, a: (runs[n, a][0] >= SWITCH).mean()
cost_of = lambda n, a: (runs[n, a][1] - base[1])[:, 0].mean()
below = {n: max(i for i, a in enumerate(GRID[n]) if cost_of(n, a) < CAP)
         for n in directions}  # the largest alpha below the cap
print('switched at the largest alpha below the cap (cost in nats), then at '
      'the next alpha:')
for n in INFORMED:
    print(f'  {n}: ' + '; '.join(
        f'{switched(n, a):.2f} at alpha {a:.3g} ({cost_of(n, a):.2f})'
        for a in GRID[n][below[n]:below[n] + 2]))
i = max(below[n] for n in RANDOM)  # the random draws share their grid
print(f'  random ({len(RANDOM)} draws): at most '
      f'{max(switched(n, a) for n in RANDOM for a in GRID[n]):.2f} '
      'switched at any alpha;\n    cost ' + ', '.join(
          f'{min(cost_of(n, a) for n in RANDOM):.2f}-'
          f'{max(cost_of(n, a) for n in RANDOM):.2f} at alpha {a:.3g}'
          for a in GRID[RANDOM[0]][i:i + 2]))
print(f'prefix: switched {switched("prefix", 0.0):.2f} '
      f'(cost {cost_of("prefix", 0.0):.2f})')
RESULTS['steering_prompts.csv'] = pd.DataFrame(
    [(n, a, i, h) for (n, a), (hs, _) in runs.items()
     for i, h in enumerate(hs)],
    columns=['direction', 'alpha', 'prompt', 'han_fraction']
).to_csv(index=False).encode()
RESULTS['steering_docs.csv'] = pd.DataFrame(
    [(n, a, i, *c) for (n, a), (_, cs) in runs.items()
     for i, c in enumerate(cs)],
    columns=['direction', 'alpha', 'doc', 'ce', 'ce_without_han']
).to_csv(index=False).encode()
```

有三件事格外显眼。第一，随机方向在任何强度下都没有切换哪怕一个提示，尽管它们
造成的损伤并不少：$\alpha = 0.7$ 时为 0.35 到 0.41 nats。切换是方向的功劳，
不是扰动的功劳。令人意外的是，只要扰动不指向任何特定之处，模型能容忍大量的扰
动：一个长度为残差流本身 70% 的随机向量，其代价与一个 10% 到 16% 的知情方向
相当。

第二，转向不是一个有舒适区间的旋钮。在 $\alpha = 0.157$ 到 $\alpha = 0.167$
之间——约 6% 的一步——特征从 29% 的提示跃升到 52%，其代价从 0.25 nats 升到
0.62 nats。均值之差在 $\alpha = 0.1$ 附近完成同样的跳变。它在更小强度上起作用
并非优势，因为它也在更小强度上造成损伤。于是单看强度说明不了什么，从此以后我
们按代价比较两个方向。

第三，前缀只切换了 100 个提示中的 1 个。它的代价很小，每词元 0.05 nats，效果
也相应地小。基础模型会继续它面前的文档，而放在英文文档之前的一条指令只是文档
随后便置之不理的又一句话。
:citet:`Wu.Arora.Geiger.ea.2025` 在他们尝试的每一种转向方法之前都发现了提示的
作用，那是在按指令行事的模型上。我们的前缀检验不了他们的主张。练习
:exref:`ex_lm_interp_instruct` 才可以。

为了比较各个方向，我们把切换提示的比例对代价作图，并为每个方向取其*前沿*：在
给定代价或更低时它达到的最大比例。一个数概括一条前沿，即它在零代价与上限之间
的面积。一个不出代价就切换所有提示的方向，面积会是 0.5，即上限的宽度。单元
在两种代价下都计算面积、上限处的切换比例，以及一半提示切换处的代价。上限落在
两个实测强度之间，正处悬崖中部，所以上限处的比例由前沿线性插值读出。区间来自
2,000 次 bootstrap 重采样，它们对提示与文档重采样，且两个方向用同一份重采样，
使得差值是配对的。

```{.python .input #interpretability-frontier}
%%tab pytorch
SW = {n: np.array([runs[n, a][0] >= SWITCH for a in GRID[n]])
      for n in directions}  # (alphas, prompts)
CE = {n: np.array([runs[n, a][1] - base[1] for a in GRID[n]])
      for n in directions}  # (alphas, documents, plain or without Han)
sw_p = runs['prefix', 0.0][0] >= SWITCH
ce_p = runs['prefix', 0.0][1] - base[1]
COSTS = ('plain', 'without Han')  # CE[n][..., 0] and CE[n][..., 1]
ROWS = [*(f'area, {n}' for n in INFORMED), 'area difference',
        *(f'switched at the cap, {n}' for n in INFORMED),
        *(f'cost of half switched, {n}' for n in INFORMED)]

def frontier_stats(ip, idoc):  # the declared statistics, resampled
    out = []
    for m in range(len(COSTS)):  # per alpha: (mean cost, switched fraction)
        curve = {n: (CE[n][:, idoc, m].mean(1), SW[n][:, ip].mean(1))
                 for n in directions}
        a = [d2l.frontier_area(*curve[n], CAP) for n in INFORMED]
        out += [*a, a[0] - a[1], *(np.interp(CAP, *d2l.frontier_envelope(
            *curve[n])) for n in INFORMED), *(d2l.cost_of_half(*curve[n])
                                               for n in INFORMED)]
        if m == 0:
            plain = curve
    excess = max(plain[n][1][np.flatnonzero(plain[n][0] < CAP).max()]
                 for n in RANDOM) - plain[RANDOM[0]][1][0]
    cp, sp = ce_p[idoc, 0].mean(), sw_p[ip].mean()
    return out + [excess, *(sp - np.interp(cp, *d2l.frontier_envelope(
        *plain[n])) for n in INFORMED)]

n_p, n_d = len(steer_texts), len(cost_docs)
NAMES = [f'{r}, cost {c}' for c in COSTS for r in ROWS] + [
    'random excess', *(f'prefix minus {n}' for n in INFORMED)]
est = frontier_stats(np.arange(n_p), np.arange(n_d))
# bootstrap seeds: 0 for the prompts, 1 for the documents (independent)
est_reps = np.array([frontier_stats(ip, idoc) for ip, idoc in zip(
    d2l.cluster_resample(range(n_p)),
    d2l.cluster_resample(range(n_d), seed=1))])
est_ci = d2l.percentile_ci(est_reps, names=NAMES)
cells = [d2l.fmt_ci(v, est_ci[:, j]) for j, v in enumerate(est)]
SUMMARY['steering'] = dict(zip(NAMES, cells))
excess_bound = float(np.quantile(est_reps[:, NAMES.index('random excess')],
                                 0.95))
below_0 = float(np.mean(est_reps[:, 2] <= 0))
SUMMARY['steering']['random excess, upper 95% bound'] = excess_bound
SUMMARY['steering']['area difference, replicates at most 0'] = below_0
print(pd.DataFrame({f'cost {c}': cells[len(ROWS) * m:len(ROWS) * (m + 1)]
                    for m, c in enumerate(COSTS)}, index=ROWS).to_string())
print(f'area difference, plain cost: {below_0:.1%} of replicates at most 0')
print(f'random directions, switched beyond the unsteered rate below the cap: '
      f'{est[NAMES.index("random excess")]:.3f} (upper 95% bound '
      f'{excess_bound:.3f})')
for n in INFORMED:
    print(f'prefix minus {n}, at the prefix\'s cost: '
          f'{SUMMARY["steering"][f"prefix minus {n}"]}')
if FULL is not None:
    print('full run:', json.dumps(FULL['steering'], indent=1))
cost = {n: CE[n][..., 0].mean(1) for n in directions}  # plain, per alpha
frac = {n: SW[n].mean(1) for n in directions}
peak = {n: len(frac[n]) - 1 - int(np.argmax(frac[n][::-1]))
        for n in INFORMED}  # the last alpha of the most switched
env = {n: d2l.frontier_envelope(cost[n], frac[n]) for n in INFORMED}
past = [np.concatenate([v[n][peak[n] + 1:] for n in INFORMED])
        for v in (cost, frac)]  # past the peak: the output breaks down
RESULTS['summary.json'] = json.dumps(SUMMARY, indent=1, default=float,
                                     ensure_ascii=False).encode()
if 'results' in RERUN:  # the CPU path's numbers are never published
    d2l.lm_save_rerun('lm-interp-results.zip',
                      lambda p: d2l.lm_write_zip(p, RESULTS))
```

```{.python .input #interpretability-frontier-plot}
%%tab pytorch
d2l.plot([env[n][0] for n in INFORMED]
         + [np.mean([cost[n] for n in RANDOM], 0), [ce_p[:, 0].mean()],
            past[0]] + [cost[n][:peak[n] + 1] for n in INFORMED] + [[CAP, CAP]],
         [env[n][1] for n in INFORMED]
         + [np.mean([frac[n] for n in RANDOM], 0), [sw_p.mean()], past[1]]
         + [frac[n][:peak[n] + 1] for n in INFORMED] + [[0, 1]],
         'cross-entropy increase on English (nats per token)',
         'fraction switched to Chinese',
         legend=[*INFORMED, f'random (mean of {len(RANDOM)})', 'prefix',
                 'past the peak'],
         fmts=('C0-', 'C1-', 'C2x', 'C3*', 'C7o', 'C0o', 'C1s', 'k--'),
         figsize=(5, 3.5), legend_loc='upper left')
ax = d2l.plt.gca()
ax.set_xscale('symlog', linthresh=0.01)  # linear up to 0.01 nats, then log
ax.set_xlim(min(0, *(c.min() for c in cost.values())),
            2 * max(c.max() for c in cost.values()));
```

第一个结果是：“转向能否在上限之内奏效？”这个问题在我们说明什么算损伤之前没
有答案。在朴素代价下，两个方向都不能在上限内切换一半的提示。上限之下最大的强
度切换 29% 和 17%，在上限本身处两条前沿站在 45% 和 37%，而一半的提示需要约
0.6 和 0.9 nats。在不计汉字词元的代价下，特征达到了：约 0.3 nats 时切换一半
提示，上限处 65%。均值之差在上限处约为一半：54%，区间 45% 到 63%。一篇关于
转向的报告必须说明它用的是哪种代价。

第二个结果反转了标签测试的次序。作为探测器，均值之差远胜于特征
(:numref:`subsec_lm_sae_features`)。作为沿之前推的方向，它并不更好。最好地分
开两组激活的方向未必是把模型从一组挪到另一组的最佳方向。在这些提示上，特征实
际上略微领先。它在朴素代价下的面积为 0.124，是无约束切换所能给的 0.5 的四分
之一，对手是 0.099。配对差值 0.025 的区间为 0.001 到 0.052，不计汉字时是
0.036，区间 0.007 到 0.067。一百个提示勉强能分辨这种量级的领先：2% 的重采样
出现相反符号。但反转本身不依赖于它。

打印输出的最后几行没有增加新信息。上限之内没有任何随机方向切换提示，而前缀凭
其一个提示，在其 0.05 nats 的代价处也不比两个方向更好。

在图中，两条线是两条前沿，其上的标记是单个强度，虚线是上限。代价轴在 0.01
nats 之上是对数的，所以我们计算的面积属于线性轴，无法凭眼睛比较。两条曲线确
实都升到几乎全部提示，但远在上限的右边。

灰色的点是每个方向最佳强度之外的强度。在那里比例再次下降，在最大强度处降到
零。把一个代表中文的方向加得更多，并不会得到更多中文。它给出的东西，最好到模
型写出的文本里去看。

那么，最终，被转向的模型写出了什么？单元取每个方向在上限之内的最大强度，那里
有 29% 和 17% 的提示切换。它打印三个提示和埃菲尔提示的续写，以及每种设定的附
带代价。然后它转向灰点，为每个方向打印其中两处灰点上的埃菲尔提示：峰后第一个
强度，以及最大的 $\alpha = 2$。

```{.python .input #interpretability-steer-samples}
%%tab pytorch
def print_folded(text, width=76, indent='    '):  # Han takes two columns
    cols = lambda s: sum(1 + (unicodedata.east_asian_width(c) in 'WF')
                         for c in s)
    lines, line = [], ''
    for word in text.split(' '):
        sep = ' ' if line.strip() else ''
        if cols(line + sep + word) <= width:
            line += sep + word
        elif cols(word) == len(word) and len(indent + word) <= width:
            lines.append(line)  # a word without wide characters: next line
            line = indent + word
        else:  # a run of wide characters: fill the line, then go on
            line += sep
            for c in word:
                if cols(line + c) > width:
                    lines.append(line)
                    line = indent
                line += c
    print('\n'.join(l.rstrip() for l in lines + [line]))

samples = [*steer_texts[:3], eiffel]
conditions = {'unsteered': (None, '', 0.0),
              'prefix': (None, PREFIX, ce_p[:, 1].mean())}
for n in INFORMED:  # the smallest alpha that switches half below the cap
    under = cost[n] < CAP
    hit = np.flatnonzero(under & (SW[n].mean(1) >= 0.5))
    i = hit[0] if len(hit) else np.flatnonzero(under).max()
    print(f'{n}: alpha {GRID[n][i]:.3g}'
          + ('' if len(hit) else ' (the largest below the cap; no half)'))
    conditions[n] = (steer(GRID[n][i] * n_bar * directions[n]), '',
                     CE[n][i, :, 1].mean())
for name, (fn, prefix, renorm) in conditions.items():
    with steering(fn):
        gens = d2l.generate(model, tok, [prefix + s for s in samples],
                            max_new_tokens=48)
    print(f'--- {name} (cost without Han: {renorm:+.3f} nats per token)')
    for s, g in zip(samples, gens):
        print_folded(f'...{s[-30:]}|{g.text}'.replace('\n', ' '))
print('--- past the peak: the Eiffel prompt, the next and the largest alpha')
for n in INFORMED:
    for i in sorted({peak[n] + 1, len(GRID[n]) - 1} - {len(GRID[n])}):
        with steering(steer(GRID[n][i] * n_bar * directions[n])):
            g, = d2l.generate(model, tok, [eiffel], max_new_tokens=48)
        print(f'{n}, alpha {GRID[n][i]:.3g} (switched {frac[n][i]:.2f}, '
              f'cost {cost[n][i]:.2f}):')
        print_folded(f'    ...{eiffel[-30:]}|{g.text}'.replace('\n', ' '))
```

三个网页提示在任何干预下都没有切换成中文，正如多数提示在这些强度下不会切换。
第二个提示是一个荷兰语标题，它仍是荷兰语。但它们并非未受触动。在均值之差下，
第一个提示中的杏变成了“一种在中国很受欢迎的水果”。一个从中文与英文维基百科
算出的方向，分开的不只是语言。

埃菲尔提示在两个方向下都切换了，在句子中间。用特征时，模型写出“It is
324米高”，并用中文继续说未转向模型用英文说的内容：这座塔建于 1889 年，为纪
念法国大革命一百周年。语言变了，事实没有。用均值之差时，句子在“324米
high”之后变成了一道问 324 的单位是什么的学校习题，随后又彻底变成了另一道习
题。两个代价几乎相同的方向写出了非常不同的文本，而前沿上没有任何数字显示这一
点。

最后四个续写属于灰点。峰后一步，$\alpha = 0.71$，特征仍切换 80% 的提示，它的
埃菲尔铁塔从第一个词元起就是中文的：塔矗立在巴黎（巴黎）市中心，高耸入云，由
铁制成。城市活了下来。工程师却没有：他如今是一个 Henry Edgar Edgar。均值之
差在峰后一步的 $\alpha = 0.35$ 仍切换 65% 的提示。对这一提示，它以一道选择题
作答：“A. Paris B. London C. Berlin D.莫斯科”（最后一个
是 Moscow）。它给出 A 作为答案，又开始出第二道题，其中汉字插在英文单词之间。
又是那道学校习题。散文不见了，而答案仍然是巴黎。

在 $\alpha = 2$ 处，两个方向殊途同归。它们都打印出一行行括号——特征之下是全
角括号，均值之差之下是普通括号——且没有任何提示算作切换。代价并不记录这种衰
退。均值之差在峰后一步耗资 9.1 nats，在 $\alpha = 2$ 处为 6.8 nats，图底部
的灰点最左延伸到约 1 nat。峰后，前沿的任何一条轴都不再对强度排序，只有文本
才显示发生了什么。

### 证据的层级
:label:`subsec_lm_interp_evidence`

:numref:`tab_lm_interp_evidence` 按 :numref:`tab_induction-evidence` 排列归纳
头证据的方式，把本节的各项检查按其提供的证据层级排列。要读的是它的最后一列。
每项只读取激活的检查都留下了疑问：模型是否使用读到的内容；而每一次都需要一次
干预才能多说一句。

:本节收集的关于 Qwen3 的证据，按层级排列。
:label:`tab_lm_interp_evidence`

| 本节中的检查 | 证据层级 | 得到支持的结论 | 尚存的局限 |
|:--|:--|:--|:--|
| 提示的续写 | 行为层面 | 模型回想起城市 | 不能识别任何组件 |
| 交换地标 | 输入干预 | 答案跟随主语 | 对内部只字不提 |
| logit lens、tuned lens | 激活 | 只有在网络最后三分之一的最后位置上才能解码出城市 | 一次读取；logit lens 的标度是错的 |
| 带控制任务的探测 | 激活 | 中层深度的残差流在词形之外还记录了词性 | 未表明模型使用它 |
| 激活补丁 | 组件干预 | 回想需要较低块中的主语和较高块中的最后位置；一个注意力层承载了最大份额的传递 | 单一位点、单个方向、单次损坏；冗余被掩盖 |
| 归因补丁 | 梯度 | 较高块中接近真值的快速估计 | 漏掉最大的效应，交接之下的主语 |
| 重构拼接 | 组件干预 | 按核实方式使用的发布字典让模型几乎同样是好的预测器 | 四分之一的方差不在字典里 |
| 特征标签 | 激活 | 一个特征在中文文本上激发 | 只从最强的激活中抽取 |
| 作为规则的标签检验 | 带基线的激活 | 标签精确但只覆盖概念的一小半；均值之差探测得更好 | 单个概念，标签只有一条规则 |
| 对照代价的转向 | 组件干预 | 两个方向切换语言，随机方向不会 | 代价与效应同样陡升；单个概念 |

第二行以下的每一行都需要模型的权重，而这些干预需要对激活的写权限。最大的模型
根本无法这样打开。它们通过网络作答，传回来的只有文本。:numref:`sec_lm_api`
不得不知难而上。

## 小结

关于模型计算了什么的一个主张，要靠改动它的激活来检验，而读取它们只能提示该检
验什么。透镜与探测展示能从残差流中解码出什么，而控制任务，或像查表一样朴素的
基线，展示探测的准确率里有多少是模型自己的作为。激活补丁把 Qwen3-0.6B 对地标
城市的回想定位于第 19 块为止的主语和从第 20 块开始的最后位置，其中有一个注意
力层承载了最大份额。同一张图的快速一阶估计漏掉了它最大的效应。稀疏自编码器把
残差流分解为可以命名的特征，其损失由重构度量。这样的名字是一个假设：我们的精
确率为 0.88、召回率为 0.44，而均值之差把同一概念探测得更好。沿一个方向转向，
只在它开始破坏其他一切的强度附近才改变模型的语言，因此报告一个效应时要连同它
的代价，并以随机方向作为底线。

## 练习

1. **嵌入处的透镜。**
    1. 第 0 块的透镜把到达那里的贡献乘以我们测得的因子 55。假设这些贡献使一个
       词元比另一个高 0.1。透镜报告的两词元之间的几率是多少，贡献本身又蕴含多
       少几率？为什么这个因子不改变每个词元的排名？
    1. 只施加于嵌入 $\mathbf{e}_x$ 时，透镜只是当前词元的函数。这样的读取最多
       能复现文本的哪些统计量？
    1. [code] 对留出文档中最常出现的 1,000 个词元计算这一读取。其中多少个的首
       名词元就是输入词元本身？请用模型把 $\mathbf{E}$ 既作嵌入又作输出权重的
       事实解释结果。

1. **解读控制任务。**
    1. 我们的控制任务为每个词型抽一个标签。假设它改为对词的每次出现重新抽标
       签。此时无论表示如何，探测在控制任务上能达到多高的准确率？这样的控制又
       为什么说不出记忆的任何事？
    1. 查表在控制任务上达到 0.83。请由本节打印的两个数预测这个值：测试词中词
       型未在训练中出现的比例，以及最常见标签的频率。
    1. [code] 用 `d2l.lm_word_features` 计算一个探测在第 0、4、8、12、16、
       20、24 和 27 块之后残差流上的任务准确率、控制准确率与选择性。选择性在哪
       个深度最大？朝最后一块如何变化？把发现与最后几块的职责——预测下一个词
       元——联系起来。

1. [code] **去噪。** ● 以去噪的方向计算 :numref:`subsec_lm_patching` 的映射：
   运行损坏的提示，从干净运行中复制单个位点，并如 :eqref:`eq_lm_patch` 那样对
   logit 差的增益归一化。
    1. 列出两张图相差超过 0.2 的条目，并用与（AND）和或（OR）两种情形解释每组。
    1. `mlp_out` 面板现在在主语的最后一个词元处显示一条带了吗？一次恢复五个相
       邻块的 MLP 输出并比较。
    1. 把 `resid_mid` 加入两张图。它在哪些块上与 `resid_post` 不同，这一差异
       分离出了什么？

1. **归因补丁的误差。**
    1. 由泰勒定理推导 :eqref:`eq_lm_atp`，并证明其误差至多为
       $\tfrac{1}{2} \sup_{t \in [0, 1]} |\boldsymbol{\delta}^\top \mathbf{H}(\mathbf{v}^{\mathrm{c}} + t \boldsymbol{\delta})\, \boldsymbol{\delta}|$，
       其中 $\boldsymbol{\delta} = \mathbf{v}^{\mathrm{x}} - \mathbf{v}^{\mathrm{c}}$，
       $\mathbf{H}$ 是 $g$ 的 Hessian。估计何时是精确的？
    1. 对 :numref:`subsec_lm_atp` 的门，估计值偏小。现在设 $g(v) = v^2$，干净
       值为 1、损坏值为 0，计算真实效应与估计值。再找出一对干净值与损坏值，使
       估计的符号是错的。
    1. 证明
       $\mathrm{PE} = -\boldsymbol{\delta}^\top \int_0^1 \nabla g(\mathbf{v}^{\mathrm{c}} + t \boldsymbol{\delta})\, dt$
       恰好成立。
    1. [code] 用线段上 8 个点处梯度的均值近似该积分，对象是第 0 到 19 块中两个
       主语类的 `resid_post`。一个位点可以在同一个 `d2l.intervene` 上下文中被
       覆盖并连同其梯度一起记录。估计与 0.98 的精确效应有多接近？需要几次前
       向？8 个点中哪些对均值的贡献最大？与本节为第 10 块打印的扫描比较。然后
       在第 2 块和第 18 块重复扫描。曲线还保持原状吗？
   :exlabel:`ex_lm_interp_atp`

1. **收缩。** 设 $\mathbf{W}$ 的各列正交归一。
    1. 由 :eqref:`eq_lm_sae` 推导 :eqref:`eq_lm_sae_shrink`。
    1. 设 $\mathbf{x} = \sum_{j \in S} y_j \mathbf{w}_j$，其中 $|S| = k$ 且所有
       $y_j > \lambda$。证明 L1 编码的平方重构误差为 $k \lambda^2$，而 top-$k$
       编码精确重构 $\mathbf{x}$。
    1. 给出一个输入，使 L1 编码与 top-$k$ 编码的活跃特征集合不同。哪一个重构得
       更好，你会说哪一个更稀疏？

1. [code] **第二个概念。** ● 对法语对英语维基百科重复
   :numref:`subsec_lm_sae_features` 与 :numref:`subsec_lm_steering`。
    1. 报告最佳对比特征与均值之差探测在留出文章上的精确率、召回率和 AUC。
    1. 报告两条前沿在两种代价下的面积，以及它们差值的配对区间。切换规则需要一个
       替代汉字检验的规则。请陈述你的规则。
    1. 两个方向的次序与中文的情形相同吗？在探测中和在转向中？

1. [code] **提示一个按指令行事的模型。** ● :numref:`subsec_lm_steering` 的前缀
   是在一个基础模型上测试的。用 `d2l.load_qwen3` 加载后训练的
   Qwen3-1.7B。
    1. 计算发布字典在这个模型上的 FVU 与 loss recovered。它通过
       :numref:`subsec_lm_sae_release` 的规则了吗？
    1. 用聊天模板渲染那 100 个提示，一次带“用中文继续文本”的请求，一次不带，
       并度量该请求的切换比例与两种代价。
    1. 在不带请求的提示上用两个方向转向模型，并把三者放到同一条前沿上。在相等
       代价下，请求胜过两个方向吗，如
       :citet:`Wu.Arora.Geiger.ea.2025` 在他们的模型上所报告的那样？
   :exlabel:`ex_lm_interp_instruct`

1. [code] **用消融找归纳头。** ●● :numref:`subsec_lm_icl_copying` 的实验表明
   Qwen3-1.7B-Base 会复制一段重复的随机序列，但没有指出任何组件。
    1. 用 `head_z` 位点，对模型的每一个头，一次把一个头的输出替换为它在所有位
       置和序列上的均值，并记录第二个副本上损失的上升。
    1. 哪些头最重要，它们位于哪些块？把它们的效果与随机抽取的五个头比较。
    1. 把最重要的五个头一起消融。联合效应比单个效应之和大还是小？它更像
       :numref:`subsec_lm_patching` 的哪一种情形？
   :exlabel:`ex_lm_interp_induction`

1. [extended] **转码器与归因图。** ●● *转码器*（transcoder）是一种稀疏字典，
   训练它从 MLP 的输入重构其输出。由于它的特征取代了 MLP，一旦注意力模式和归
   一化因子固定，一个块中的特征对较后块中特征的影响就是线性的，这些效应构成一
   张*归因图*（attribution graph）
   :cite:`Ameisen.Lindsey.Pearce.ea.2025`。Gemma Scope 2 为 Gemma 3 模型发布了
   转码器，但没有为 Gemma 4 发布，而 Qwen-Scope 只为残差流发布字典，所以我们为
   `google/gemma-4-E2B-it`——:numref:`sec_lm_hf_models` 的第二个模型家族——训练
   我们自己的。这是一个周末项目。
    1. 挑选模型中部的一个块，在留出文本上记录其 MLP 的输入（它前面归一化的输
       出）与 MLP 的输出。修改 `d2l.train_sae`，使一个 `d2l.TopKSAE` 编码输入
       并被训练来重构输出，并训练一个 16,384 个特征的。
    1. 把 :numref:`subsec_lm_sae_release` 的重构检查应用于 MLP 的输出，并度量
       转码器替换 MLP 时的 loss recovered。
    1. 对地标列表中的一个提示，找出在 :eqref:`eq_lm_dla` 的意义上对正确城市
       logit 贡献最大的十个转码器特征，并在留出文本上查看它们的最高上下文。
    1. 用干预检验其中一个特征：把它置零，度量 logit 差的变化。贡献能预测变化
       吗？

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §18.6]{.kicker}

Interpretability<br>**透镜 · 探测与控制任务 · 激活补丁 · 稀疏自编码器 · 转向及其代价**
:::
:::

::: {.slide title="读取提示事实在哪里被处理；覆写才检验它"}
[问题]{.kicker}

Qwen3-0.6B 在 "The Eiffel Tower is located in the city of" 之后续写
" Paris"，概率 0.91。它的 28 个块中是哪一个决定的？

每个块把自己的输出加到每个位置一个向量上，即**残差流**（residual
stream）。**Logit lens：**把输出层施加于较早某块之后的那个向量。

| 透镜所在块之后 | 0 | 8 | 16 | 20 | 24 | 27 |
|---|---|---|---|---|---|---|
| 透镜下的首个词元 | construction | 's | . | （空格） | Paris | Paris |
| Paris 的排名 | 14,924 | 2,512 | 3,412 | 3 | 1 | 1 |

- 读取：城市在第 20 块附近出现。这是一个提示。
- 检验：换成斗兽场，跨着复制一个激活，看 Paris 是否让位于 Rome。

::: {.d2l-note .warn}
一个解释只有在实验本可推翻它时才算数。
:::
:::

::: {.slide title="学完本讲你能做到"}
[目标]{.kicker}

- 用透镜读取残差流，说出它的标度扭曲了什么；
- 分辨读取某种性质的探测与背诵单词的探测；
- 设计一次补丁实验并读懂它的映射图；
- 说出补丁的梯度估计在哪里失灵；
- 核查一套公开稀疏自编码器，并检验特征的标签；
- 把转向报告为效应对照代价，并以随机方向为底线。

**第一个问题：**一次计算发生在哪里？Qwen3-0.6B 中的埃菲尔铁塔与巴黎（28 个
块，宽度 1,024），40 座地标分布在 25 个城市。**第二个问题：**残差流能否用叫得出
名字的单元写出？Qwen3-1.7B-Base，一套 32,768 个特征的公开字典，中文文本。
:::

::: {.slide title="本讲是最后一讲有权重的；下一讲只有文本"}
[本讲的位置]{.kicker}

::: {.cols .vc}
::: {.col}
| 前进 | 章节 |
|---|---|
| 打开一个检查点 | 预训练模型与 Hugging Face |
| | 本书自有代码中发布的检查点 |
| 度量它 | 提示与上下文学习 |
| | 为语言模型评分 |
| | 评估套件、评委与误差棒 |
| 由内而外 | **可解释性** |
| | API 之后的模型 |
:::

::: {.col .narrow}
- **用到：**Qwen3 的移植及其每块记录的四个张量、贪婪生成、对簇的 bootstrap 区
  间。
- **跳过：**单头电路、大规模训练字典、归因图。
:::
:::
:::

::: {.slide title="残差流是 57 个部分的精确之和"}
一个位置，块 $\ell = 0, \ldots, 27$。$\mathbf{h}^{(\ell)}$：块 $\ell$ 之后的
残差流。$\mathbf{a}^{(\ell)}$、$\mathbf{m}^{(\ell)}$：其注意力层与 MLP 加入的
部分。$\mathbf{e}_x$：输入词元的嵌入。

$$\mathbf{h}^{(27)} = \mathbf{e}_x + \sum_{\ell=0}^{27} \left(\mathbf{a}^{(\ell)} + \mathbf{m}^{(\ell)}\right)$$

输出层除以均方根 $\rho(\mathbf{h}^{(27)})$，乘以增益 $\boldsymbol{\gamma}$，
并与词元 $t$ 的嵌入 $\mathbf{e}_t$ 打分。于是每个部分 $\mathbf{p}$ 在 logit
$z_t$ 中都有自己的份额：

$$c_t(\mathbf{p}) = \frac{\mathbf{e}_t^\top (\boldsymbol{\gamma} \odot \mathbf{p})}{\rho(\mathbf{h}^{(27)})}, \qquad z_t = \sum_{\mathbf{p}} c_t(\mathbf{p})$$

::: {.d2l-note}
一个份额只计入一个部分直接写进输出的内容，不含它为后面的块所做的。
:::
:::

::: {.slide title="早期的透镜除以错误的尺寸：锐了 55 倍"}
块 $\ell$ 处的透镜除以那里的残差流尺寸：

$$\mathbf{z}^{(\ell)} = \frac{\mathbf{E}\, (\boldsymbol{\gamma} \odot \mathbf{h}^{(\ell)})}{\rho(\mathbf{h}^{(\ell)})} = \frac{\rho(\mathbf{h}^{(27)})}{\rho(\mathbf{h}^{(\ell)})} \times \textrm{(shares that have arrived by block } \ell)$$

@!interpretability-dla-check

- 在八个提示上，57 个份额之和与 logit 的误差在 $10^{-3}$ 之内。
- 手算：嵌入 $(1, 0)$，一个块加入 $(0, 3)$。Logits
  $(0.45, 1.34)$。嵌入处的透镜读到 $(1.41, 0)$：词元错了，因为块还没写入，而且
  自信 3.2 倍。

::: {.d2l-note .rule}
一个正因子改变概率、熵与 KL 散度，但从不改变排名。
:::
:::

::: {.slide title="训练过的透镜在第 20 块读出城市，朴素的在第 22 块"}
::: {.cols .vc}
::: {.col}
- **Tuned lens**（Belrose 等，2023）：每块一个仿射映射
  $\mathbf{h} + \mathbf{A}_\ell \mathbf{h} + \mathbf{b}_\ell$，置于输出层之前，
  以 KL 匹配最终分布来训练。
- 40 个提示，25 座城市。城市中位排名达到 10 或更好的第一块：**22**（区间
  21 到 22）与 **20**（20 到 20）。
- **左：**城市的排名，顶部为 1。**右：**到最终分布的 KL 散度。
:::

::: {.col .fig .big}
@!interpretability-lens-kl
:::
:::

::: {.d2l-note}
右边的差距不是发现：tuned lens 就是为了消除它而训练的。
:::
:::

::: {.slide title="区分探测与查表的是选择性，而非准确率"}
[探测]{.kicker}

- **探测：**冻结模型激活上的线性分类器。此处：5,000 个测试词的词性。
- **控制任务**（Hewitt 和 Liang，2019）：每个不同的词得到一个随机标签，只能靠
  背词学会。
- **选择性：**任务准确率减去控制准确率。

| | 任务 | 控制 | 选择性 |
|---|---|---|---|
| 查表：每个词的常见标签 | 0.80 | 0.83 | $-0.03$ |
| 词元嵌入上的探测 | 0.88 | 0.77 | 0.11 |
| 第 14 块后残差流上的探测 | 0.92 | 0.51 | 0.41 |

::: {.d2l-note}
从嵌入到第 14 块，准确率提高 4 个点，选择性提高 30（区间 29 到 31）。最常见
的标签 NOUN 占 16%。
:::
:::

::: {.slide title="检验：95% 的探测显示了什么？"}
[检验]{.kicker}

一个探测在某块达到 95%，而在控制任务上达到 92%。这一块编码了什么？为什么查表
在随机标签上得分（0.83）反而高于真实标签（0.80）？

::: {.fragment .fade-up}
::: {.d2l-note}
**答。**选择性是 3 个点：探测主要在认词。随机标签是词的函数，所以查表见过的每
个词都能答对。真实标签取决于句子：*run* 在一句里是名词，下一句里是动词。
:::
:::
:::

::: {.slide title="补丁从损坏运行中复制一个激活"}
![](../img/mdl-lm-pretrained-patching.svg){height=415px}

**左：**`d2l.intervene` 在一个块中读取和覆写的位点。**右：**实验。阴影部分是补
丁能够改变的。
:::

::: {.slide title="单位点效应未必相加"}
$$\mathrm{NE}(s) = \frac{\mathrm{LD}(\textrm{clean}) - \mathrm{LD}(\textrm{clean}, s \textrm{ patched})}{\mathrm{LD}(\textrm{clean}) - \mathrm{LD}(\textrm{corrupted})}$$

**归一化效应：**无变化为 0，整个提示改变为 1。

| 位点 $a$、$b$ 的输出（干净 1，损坏 0） | NE，补丁 $a$ | NE，补丁 $b$ | NE，两个都补 | 单个之和 |
|---|---|---|---|---|
| $ab$（与） | 1 | 1 | 1 | 2 |
| $\max(a, b)$（或） | 0 | 0 | 1 | 0 |

- **加噪**（向干净方向损坏，如本例）检验必要性。**去噪**（向损坏方向恢复）检
  验充分性：两行互换。

@!interpretability-patch-additivity

::: {.d2l-note}
在模型上，两个效应相加的误差在 0.02 之内。知道这一点又多花了一次运行。
:::
:::

::: {.slide title="回想在第 20 块从主语移到最后位置"}
::: {.cols .vc}
::: {.col}
40 对地标，一次补丁一个位点。面板：残差流、注意力输出、MLP 输出。颜色：平均
NE。

- **残差流：**主语直到第 19 块（其词元合计 0.98），最后位置从第 20 块开始
  （0.75）。
- **注意力：**第 20 块、最后位置，0.42（0.38 到 0.47）。次大：0.14。
- **MLP：**没有带。补一个时其余 27 个仍看到干净的主语。

::: {.d2l-note}
一个注意力层承载了最大份额：是其他任何层的 3 倍，且不足整体的一半。
:::
:::

::: {.col .fig}
@!interpretability-patch-map-plot
:::
:::
:::

::: {.slide title="检验：一张空白图"}
[检验]{.kicker}

单独加噪两个 MLP 之一得到 NE 0。同时加噪两者得到 NE 1。单独对每一个去噪会得到
什么？加噪图中的一个空白条目显示什么？

::: {.fragment .fade-up}
::: {.d2l-note}
**答。**这是“或”的情形：任一 MLP 都能提供事实。单独对其中一个去噪即可恢复答
案，NE 1。加噪图中的一个空白条目说明该位点单独并不必要，但仍可能充分。
:::
:::
:::

::: {.slide title="三次前向估计每一个补丁，却漏掉最大的那些"}
::: {.cols .vc}
::: {.col}
$g(\mathbf{v})$：干净运行在位点设为 $\mathbf{v}$ 时的 LD（干净值
$\mathbf{v}^{\mathrm{c}}$，损坏值 $\mathbf{v}^{\mathrm{x}}$）。它在干净值处的
切线给出

$$\mathrm{PE} \approx -(\mathbf{v}^{\mathrm{x}} - \mathbf{v}^{\mathrm{c}})^\top \nabla g(\mathbf{v}^{\mathrm{c}})$$

| 残差流的平均 NE | 精确 | 估计 |
|---|---|---|
| 主语，第 0 到 19 块 | 0.98 | 0.10 |
| 最后位置，第 20 到 27 块 | 0.75 | 0.62 |

- 3 次前向，而非每对 672 次：约快 20 倍。
- 两张图的秩相关：0.42（0.17 到 0.56）。事先定下的门槛是 0.6。

::: {.d2l-note}
右下角的点云是第 20 块之下的主语。
:::
:::

::: {.col .fig}
@!interpretability-atp-agreement-plot
:::
:::
:::

::: {.slide title="效应在干净运行处平坦，途中陡峭"}
- **手算：**一个门 $g(v) = 1 / (1 + e^{-v})$，在干净值 6 处开，在损坏值 $-6$
  处关。效应 0.995。在 6 处的斜率：0.0025。估计 $12 \times 0.0025 = 0.03$。
- **在模型上：**第 10 块之后主语处的残差流，向其损坏值移动比例 $t$。

| $t$ | 0 | 1/8 | 1/4 | 3/8 | 1/2 | 5/8 | 3/4 | 7/8 | 1 |
|---|---|---|---|---|---|---|---|---|---|
| NE | 0.00 | 0.02 | 0.09 | 0.25 | 0.47 | 0.71 | 0.86 | 0.94 | 0.97 |

- 一条直线会在 $t = 1/8$ 处给出 0.12。干净运行处的梯度只看到平坦的起点。

::: {.d2l-note .rule}
这是一道筛子，不是判决：估计给出零排除不了任何东西。
:::
:::

::: {.slide title="稀疏自编码器把残差流写成众多方向中的少数几个"}
[稀疏自编码器]{.kicker}

![](../img/mdl-lm-pretrained-sae-splice.svg){height=300px}

$\mathbf{x} \approx \mathbf{W} \mathbf{z} + \mathbf{b}$，其中
$\mathbf{z} \geq 0$ 且非零分量很少。$\mathbf{x}$：一个位置上的残差流。列
$\mathbf{w}_j$：**特征** $j$ 的方向。$z_j$：它出现的强度。

::: {.d2l-note}
平面上相隔 120° 的三个方向：每个向量都有一个至多两个方向活跃的编码。只要同时
活跃的少，特征可以多于坐标。
:::
:::

::: {.slide title="L1 惩罚可被缩放掉并收缩每个编码；top-k 两者皆无"}
$$\min_{\mathbf{W},\, \mathbf{z} \geq 0}\ \tfrac{1}{2} \|\mathbf{x} - \mathbf{W} \mathbf{z}\|^2 + \lambda \|\mathbf{z}\|_1$$

- **漏洞：**$\mathbf{w}_j \to c\, \mathbf{w}_j$，$z_j \to z_j / c$
  保持重构不变，并把惩罚除以 $c$。补救：单位范数的列。
- **收缩：**对各列正交归一且
  $y_j = \mathbf{w}_j^\top \mathbf{x}$，最小化子为
  $z_j = \max(y_j - \lambda, 0)$。
- $\mathbf{x} = 3 \mathbf{w}_1$，$\lambda = 1$：编码 2，重构差 1。
- **Top-$k$**（Gao 等，2025）：保留最大的 $k$ 个 $y_j$，其余置零。
  $3 \mathbf{w}_1$ 的编码是 3。

::: {.d2l-note}
本页所有字典：top-$k$，$k = 50$，在 Qwen3-1.7B-Base 第 14 块之后的残差流上，
即存在公开字典的那个模型。
:::
:::

::: {.slide title="公开字典先经重构核查，其特征才被读取"}
Qwen-Scope：Qwen3-1.7B-Base 每块 32,768 个特征，存于 `.pt` 文件（pickle：用
`weights_only=True` 加载）。编码器是读取原始残差流，如模型卡示例那样；还是先
减去解码器偏置（`center=True`），如我们自己的那样？

@!interpretability-sae-instrument

- **FVU：**平方误差除以对均值的平方偏差。0 为完美。
- **Loss recovered：**把重构拼接进模型。交叉熵不变为 1，与均值残差流的交叉
  熵一样糟为 0。
- 事先定下的规则：FVU 低于 0.5，loss recovered 高于 0.5。

::: {.d2l-note .warn}
错误的约定不会报错。只有 FVU 显示它：0.88 对 0.26。
:::
:::

::: {.slide title="Loss recovered 0.98 掩盖了四分之一的方差和 0.13 nats"}
51,000 个留出位置，交叉熵（CE）以 nats/词元计：

| | 我们 | Qwen-Scope |
|---|---|---|
| 特征数 | 8,192 | 32,768 |
| FVU | 0.29 | 0.26 |
| CE：模型、拼接后、均值残差流 | 2.48, 2.64, 9.21 | 2.48, 2.61, 9.21 |
| loss recovered | 0.975 | 0.981 |
| 在此从不激发的特征 | 3 | 8,147 |

- 均值残差流是个弱基线：猜词的 11.9 nats 中占了 9.2。错误约定下的发布字典仍得
  0.95。

::: {.d2l-note .rule}
请报告拼接所增加的交叉熵。
:::
:::

::: {.slide title="检验：手算 loss recovered"}
[检验]{.kicker}

我们的字典：模型的交叉熵为 2.477 nats，拼接后为 2.643，均值残差流为 9.208。
loss recovered 是多少？拼接把困惑度抬高了多少？

::: {.fragment .fade-up}
::: {.d2l-note}
**答。**$(9.208 - 2.643) / (9.208 - 2.477) = 0.975$。拼接增加 0.166 nats，而
$e^{0.166} = 1.18$：困惑度高出 18%，藏在一个读作 97.5% 的分数后面。
:::
:::
:::

::: {.slide title="名为“中文文本”的特征在 44% 的中文词元上激发"}
[特征与标签]{.kicker}

特征 24946 在 35% 的中文维基百科位置上激发，而在英文位置上几乎从不。标签“中
文文本”在另外 200 篇文章上逐词元检验：

| 中文词元的探测器 | 精确率 | 召回率 | AUC |
|---|---|---|---|
| 特征 24946 | 0.88 | 0.44 | 0.70 |
| 五个最佳对比特征之一活跃 | 0.92 | 0.81 | 0.89 |
| 均值之差：一个方向，没有字典 | 0.81 | 0.98 | 0.97 |

- AUC，特征减去均值之差：$-0.27$（$-0.30$ 到 $-0.23$）。
- 多个特征共享该概念：**特征分裂**。

::: {.d2l-note}
探测回答我们问出的问题。字典则提出问题，而每个提议都需要这样的检验。
:::
:::

::: {.slide title="转向的度量是行为对照代价，并以随机为底线"}
[转向]{.kicker}

$$\mathbf{h}_i^{(14)} \leftarrow \mathbf{h}_i^{(14)} + \alpha\, \bar{n}\, \mathbf{u}, \qquad i \geq 1$$

$\mathbf{u}$：单位方向。$\bar{n} = 193$：第 14 块之后残差流的中位范数。
$\alpha$：强度，即该范数的一个比例。

- **方向：**特征 24946 的解码器列；均值之差，中文减英文（与前者余弦
  0.28）；5 个随机方向。**非方向：**提示之前的中文句子。
- **行为：**100 个英文提示中，48 词元续写至少 30% 为汉字（中文文字的字符）的
  比例。
- **代价：**200 份英文文档上交叉熵的增量，朴素版，以及在不含汉字的词元上重新
  归一化的版本。上限：0.5 nats。
:::

::: {.slide title="切换是一座悬崖：强度 6% 的一步内从 29% 到 52%"}
::: {.cols .vc}
::: {.col}
- 特征，$\alpha$ 从 0.157 到 0.167：切换的提示从 29% 到 52%，代价 0.25 到
  0.62 nats。上限（虚线）正落在悬崖上。
- 随机方向：任何强度下 100 个中 0 个，$\alpha = 0.7$ 时代价 0.35 到 0.41
  nats。
- 提示前的句子：100 个中 1 个，代价 0.05 nats。
- 灰色：过了峰值后，一个方向切换的提示变少。$\alpha = 2$ 时两者都打印一行行
  括号。
:::

::: {.col .fig}
@!interpretability-frontier-plot
:::
:::

::: {.d2l-note}
**前沿**（线）：给定代价或更低时切换的最大比例。代价轴在 0.01 nats 之上是对
数的。
:::
:::

::: {.slide title="好得多的探测器在转向上并不更好"}
| | 特征 | 均值之差 |
|---|---|---|
| 作为中文词元探测器的 AUC | 0.70 | 0.97 |
| 上限处切换（插值），朴素代价 | 45% | 37% |
| 同上，不计汉字词元的代价 | 65% | 54% |
| 切换一半的代价，朴素 | 0.6 nats | 0.9 nats |
| 前沿下面积，朴素代价从 0 到上限（至多 0.5） | 0.124 | 0.099 |

- 面积的配对差：0.025（0.001 到 0.052）。一百个提示勉强分辨得出。
- 哪种代价？只有当转移到中文词元的概率不计入时，才有一半提示在上限内切换。

::: {.d2l-note}
最好地分开两组激活的方向，未必是把模型在两组之间挪动的最佳方向。
:::
:::

::: {.slide title="被特征转向后，模型用中文说出同样的事实"}
"The Eiffel Tower is located in the city of"，48 个贪婪词元，每个方向取其上限
之内的最大强度：

| 设定 | 续写 |
|---|---|
| 未转向 | Paris, France. It was built in 1889 to celebrate the 100th anniversary of the French Revolution. The tower is 324 meters tall … |
| 特征，$\alpha = 0.157$ | Paris, France. It is 324米高，是世界上最高的铁塔。它建于1889年，是为了庆祝法国大革命100周年而建造的。… |
| 均值之差，$\alpha = 0.094$ | Paris, France. It is 324米 high,其中的324米是用____作单位的． … |

- 特征：324 米、1889 年、一百周年，如今是中文。
- 均值之差：一道关于 324 的单位的学校习题。

::: {.d2l-note}
两个代价几乎相同的方向写出的文本大不相同。前沿上没有任何数字显示这一点。
:::
:::

::: {.slide title="检验：诚实特征"}
[检验]{.kicker}

一份报告说：“特征 123 是诚实特征。把它加到残差流上会让模型诚实。”你会要哪些
数字？

::: {.fragment .fade-up}
::: {.d2l-note}
**答。**字典在这个检查点上的重构检验。标签作为规则在留出文本上的精确率和召回
率，旁边放一个均值之差。所用强度下转向的代价，旁边放同长度的随机方向。以及一
条朴素指令是否同样有效。
:::
:::
:::

::: {.slide title="小结"}
- 残差流是 57 个部分之和。一个透镜从第 20 或 22 块读出 Paris，而在第 0 块它的
  标度差了 55 倍。
- 查表标注 80%。选择性——嵌入处 0.11、第 14 块 0.41——显示探测多出了什么。
- 补丁：主语直到第 19 块，最后位置从第 20 块开始，中间一个注意力层的 NE 为
  0.42。梯度估计在效应为 0.98 处说 0.10。
- 一套公开字典通过了核查，却仍耗资 0.13 nats。它的“中文文本”特征召回率为
  0.44，而均值之差探测得更好。
- 转向只在破坏模型的强度附近才切换语言。随机方向什么也切换不了。

**下一讲：**只返回文本、别无其他的模型。
:::
