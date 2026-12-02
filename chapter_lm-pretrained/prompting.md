# 提示与上下文学习
:label:`sec_lm_prompting`

任何使用过聊天助手的人都熟悉这样的流程：我们输入一个问题，然后
阅读回答。而我们在 :numref:`sec_lm_hf_models` 中加载、并在
:numref:`sec_lm_d2l_checkpoint` 中重建的那类模型，能做的还要少一些。
它接收词元，并返回下一个词元的概率。
假设我们想让它说出一条新闻标题的主题。当我们提问时，
模型看到了什么？它的回答又有多少是由我们放在问题周围的文本
决定的？

```{.python .input #prompting-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #prompting-imports-extra}
%%tab pytorch
import gc
import hashlib
import itertools
import json
import os
import re
import string
import textwrap
import time
import pandas as pd
import transformers
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from transformers import AutoTokenizer
```

我们使用两个相同架构的检查点。Qwen3-1.7B-Base 是一个 *base* 模型，仅用于预测下一个词元。Qwen3-1.7B 是其经过后训练的兄弟，进一步训练以便进行对话和指令跟随，我们称其为 *instruct* 模型。该任务来自 AG News
:cite:`Zhang.Zhao.LeCun.2015`，包含四个类别：World、Sports、Business 和 Sci/Tech。该数据集仅供非商业用途，所以本节中打印的每个头条都是编造的。设置单元格中仅有四个名称现在很重要：头条 `QUERY`、四个已解示例 `DEMOS`、其格式 `FMT` 以及一个纯问题 `ASK`。

```{.python .input #prompting-setup}
%%tab pytorch
SMALL = not torch.cuda.is_available()  # no GPU: the 0.6B pair in fp32
RERUN = os.environ.get('D2L_RERUN', '0') == '1' and not SMALL
BASE, INST = (('Qwen/Qwen3-0.6B-Base', 'Qwen/Qwen3-0.6B') if SMALL
              else ('Qwen/Qwen3-1.7B-Base', 'Qwen/Qwen3-1.7B'))
NATURAL = ['World', 'Sports', 'Business', 'Tech']  # AG News's 4 classes
ABSTRACT = ['foo', 'bar', 'baz', 'zip']
FMT = 'Headline: {x}\nTopic: {y}'
ASK = 'What is the topic of this news headline?\n{x}\n'
INSTRUCTION = 'Name the topic of each news headline: {}, {}, {} or {}.'
SYSTEM = INSTRUCTION.format(*NATURAL)  # World, Sports, Business or Tech
SYSTEMS = [None, SYSTEM, INSTRUCTION.format(*NATURAL[::-1])]  # by 'instr'
QUERY = 'Local team wins cup final'  # invented, as are all examples below
DEMOS = [('Leaders meet to settle a border dispute', 'World'),
         ('Striker signs a new three-year contract', 'Sports'),
         ('Chip maker shares climb after strong earnings', 'Business'),
         ('New phone battery lasts a whole week', 'Tech')]
HEADLINES = [QUERY, 'Parliament votes on a new trade treaty',
             'Oil prices fall as supply grows',
             'Researchers build a faster quantum chip']
transformers.logging.set_verbosity_error()  # no notices or progress bars
transformers.logging.disable_progress_bar()

def print_table(rows, digits=3):  # a list of dicts, or a DataFrame
    print(pd.DataFrame(rows).to_string(
        index=False, na_rep='', float_format=f'{{:.{digits}f}}'.format))
```

`d2l.load_hf`（:numref:`sec_lm_hf_models`）按固定修订版本加载每个
模型。

```{.python .input #prompting-load-models}
%%tab pytorch
dtype = torch.float32 if SMALL else torch.bfloat16
base, tok = d2l.load_hf(BASE, dtype=dtype)
inst, tok_i = d2l.load_hf(INST, dtype=dtype)
for name, model in ((BASE, base), (INST, inst)):
    print(f'{name}: {model.num_parameters():,} parameters in {model.dtype}')
if SMALL:
    print('No GPU: the 0.6B pair in fp32 stands in for the 1.7B models,\n'
          'so the outputs below differ from those quoted in the text.')
```

两个模型都有 17.2 亿个参数。我们用 :numref:`sec_lm_d2l_checkpoint` 中
贪心的 `d2l.generate` 向 base 模型提问两次：一次像平常那样直接输入问题，
另一次把四个已解出的标题放在我们的问题前面，
由 `d2l.fewshot_prompt`（:numref:`subsec_lm_formats`）排布。

```{.python .input #prompting-opening-generate}
%%tab pytorch
for prompt in (ASK.format(x=QUERY),
               d2l.fewshot_prompt(DEMOS, QUERY, fmt=FMT)):
    reply = d2l.generate(base, tok, [prompt], max_new_tokens=12)[0]
    print(f'{prompt}<continuation>{reply.text!r}\n')
```

直接提问时，base 模型并不会回答。它会续写文本，
用一句话复述这个标题。把四个已解出的示例放在前面后，它的
续写以单词 Sports 开头，然后，由于没有理由停下，
它又自己写了另一个标题和下一个 `Topic:`。模型两次做的
是同一件事：续写一个词元模式。已解示例
改变了这个模式。

这一观察成为使用语言模型的一种新方式。
:citet:`brown2020language` 表明，使用 GPT-3 的模型在足够多的文本上预训练后，只要少量已解示例在查询前给出，就可以执行从未接受过训练的任务。不改变权重。从上下文中获取任务被称为 *in-context learning* (ICL)。包含 $k$ 个示例的提示被称为 *$k$-shot* 提示，而无示例则是 *zero-shot*。

本节中所有分数都是通过提示测量的，因此模型卡上的 5-shot 准确率属于模型和提示的联合属性。如果一条指令将分数移动了几个点，比较两个模型时必须固定提示，否则比较的就是提示。本节测量提示决定了多少。这比人们愿意承认的要多。

本节很长，因为一次实验必须回答许多问题。其中六个问题值得记住。模型收到了什么，以及如何从中读取标签？示例首先教会模型什么？一条指令能将分数提高多少，或者提示末尾的四个词元？示例的顺序和标签重要吗？当示例的含义和标签词相冲突时，哪个胜出？而提示何时能击过为同标签例子拟合的分类器？构建实验的单元是参考材料，我们会注明可以略过哪些部分。

## 提示作为词元序列

### 对话模板
:label:`subsec_lm_templates`

base 模型会续写给它的任何文本。而助手必须知道
更多信息：谁说了什么，以及它自己的回复从哪里开始。因此，instruct 模型在
对话上训练，每条对话都是消息列表，每条消息都有文本和
一个 *role*（角色）：用于框定指令的 `system`、`user` 或 `assistant`。然而，
模型读到的仍然是一个词元序列。转换由 *chat template*（对话模板）完成，
这是一个随分词器文件一起提供的简短 Jinja 模板程序
（:numref:`sec_lm_hf_models`），它把消息列表转换成
一个字符串。我们渲染一个包含指令、一个已解标题
和我们查询的对话，并把字符串再逐词元打印一遍。方括号中的词元
是 *added tokens*（附加词元）：分词器整体保留的字符串，每个都有自己的 id，
用于标记结构。

```{.python .input #prompting-chat-template}
%%tab pytorch
conversation = [
    {'role': 'system', 'content': 'Name the topic of the headline.'},
    {'role': 'user', 'content': 'Headline: ' + DEMOS[1][0]},
    {'role': 'assistant', 'content': DEMOS[1][1]},
    {'role': 'user', 'content': 'Headline: ' + QUERY}]
chat_text = tok_i.apply_chat_template(
    conversation, tokenize=False, add_generation_prompt=True,
    enable_thinking=False)
print(chat_text)
start = tok_i.convert_tokens_to_ids('<|im_start|>')
special = set(tok_i.added_tokens_decoder)  # <|im_start|>, <think>, ...
line = []
for i in tok_i(chat_text, add_special_tokens=False)['input_ids']:
    if i == start and line:  # one paragraph per message
        print(textwrap.fill(' '.join(line), 79))
        line = []
    t = tok_i.decode([i]).replace('\n', '\\n')
    line.append(f'[{i}:{t}]' if i in special else f'{i}:{t}')
print(textwrap.fill(' '.join(line), 79))
```

每条消息都被 `<|im_start|>` 和 `<|im_end|>` 包裹，其角色用
普通词元拼写：`system` 是词元 8948，`user` 是 872，`assistant` 是
77091。这些 id 可以忘掉。需要记住的是，角色只是标记后面的一个普通
词，而字符串并不以最后一条消息结束。

参数 `add_generation_prompt=True` 会追加 `<|im_start|>assistant` 和一个
换行符，即 *generation prefix*（生成前缀）：回复的开头，预先写给
模型，使它的下一个词元开始回答。Qwen3 的后训练模型可能会在
回答前先给出包裹在 `<think>` 和 `</think>` 中的推理，称为
*thinking*（思考）。参数 `enable_thinking=False` 会在前缀后追加一个这样的
空块，再多四个词元，告诉模型它的思考
已经结束（:numref:`fig_lm_chat_template`）。在这里打印的附加词元中，
只有消息的两个标记在 `skip_special_tokens=True` 的意义上是 *special tokens*（特殊词元）。
think 词元会保留在解码后的回复中。

![模型看到的提示。附加词元为紫色：包裹每条消息的两个特殊词元，以及界定 think 块的两个词元。每个角色都用普通词元（黑色）拼写。生成前缀用三个词元打开回复，而 `enable_thinking=False` 添加一个四词元的空 think 块。答案从下一个位置开始，也就是我们将读取标签的位置。在渲染后的对话中，它紧跟在 think 块后的换行之后（上）；在纯文本中，它紧跟在冒号之后（下），同一个词是另一个词元。](../img/mdl-lm-pretrained-chat-template.svg)
:label:`fig_lm_chat_template`

当没有给出 `enable_thinking` 时，由模板决定。下一个单元格
用我们两个检查点以及 Qwen3.5 系列两个模型的模板渲染同一条用户消息，
并打印 `<|im_start|>assistant`
及其换行之后的内容。

```{.python .input #prompting-template-tails}
%%tab pytorch
PREFIX = '<|im_start|>assistant\n'  # every template's tail starts so
rows = []
for name in ('Qwen/Qwen3-1.7B', 'Qwen/Qwen3-1.7B-Base', 'Qwen/Qwen3.5-2B',
             'Qwen/Qwen3.5-4B'):
    t = AutoTokenizer.from_pretrained(name, revision=d2l.HF_REVISIONS[name])
    render = lambda **kw: t.apply_chat_template(
        [{'role': 'user', 'content': QUERY}], tokenize=False, **kw)
    body = render(add_generation_prompt=False)
    unset, off = (render(add_generation_prompt=True, **kw)[len(body):]
                  for kw in ({}, {'enable_thinking': False}))
    assert unset.startswith(PREFIX) and off.startswith(PREFIX)
    rows.append({'model': name, 'unset': repr(unset[len(PREFIX):]),
                 'enable_thinking=False': repr(off[len(PREFIX):]),
                 'thinks by default': 'no' if '</think>' in unset else 'yes'})
print(f'tail after the user turn: {PREFIX!r}, then')
print_table(rows)
```

当参数未设置时，Qwen3-1.7B 的模板在换行后停止，
把打开 think 块的事留给模型。Qwen3.5-4B 的模板会打开
这个块，而 Qwen3.5-2B 的模板会关闭它，因此该模型立即回答。
同一系列的两个模型默认行为不同，这就是
:numref:`sec_lm_hf_models` 把显式传入 `enable_thinking`
定为规则的原因。

注意第二行。Qwen3-1.7B-Base 附带了其后训练
兄弟模板的一个版本，带有相同的思考开关，因此为 base 模型渲染对话
不会报错，而且最后一列显示它默认会思考。
那一列描述的是文件，而不是模型。base 模型从未
被教过思考，我们将在 :numref:`subsec_lm_template_match` 中测量
一个 think 块对它有什么影响。

### 从下一个词元读取标签
:label:`subsec_lm_label_reader`

对于分类任务，我们不需要模型写出任何东西。它的
前向传播已经为每个可能的下一个词元分配了概率，我们
可以询问这个概率在标签词之间是如何分配的。这样一次前向传播
就能为每个标签给出一个数，而生成回复只能给出一个词，
而且未必是我们的标签之一。设 $x$ 为待分类的输入，即放在某个提示中的
一条标题，并设 $t_y$ 为标签 $y$ 对应词在该提示之后出现时的
第一个词元。记 $z_t$ 为提示之后位置上词元 $t$ 的 logit，我们定义

$$
p(y \mid x) = \frac{\exp(z_{t_y})}{\sum_{y'} \exp(z_{t_{y'}})},
$$
:eqlabel:`eq_lm_label_reader`

其中求和只遍历标签。这就是 :numref:`sec_softmax` 中的 softmax，
只是限制在与标签数量相同的那些词元上，
预测标签就是其中最大的项。我们把 $p(\cdot \mid x)$ 称为
提示的 *read-out*（读出）。语言模型变成了一个分类器，其
输出层由它自己的四行组成。

有一个读出我们不用计算就知道。对于开头的 4-shot 提示，
贪心解码写出了 Sports，因此 Sports 对应词元在整个词表中的 logit 最大，
在这四个标签中也最大。

`d2l.label_logprobs` 为一批提示计算 $\log p(y \mid x)$。其中
三行体现了核心思想：每个提示的最后隐藏状态 `h`、
输出层中属于标签词元的那些行 `W.weight[lab]`，以及
它们乘积的 `log_softmax`。其余部分是批处理，把提示
左填充，使每一行都在其提示结束的位置结束。哪个词元代表
标签由 `d2l.label_token_ids` 决定，我们稍后会讲到。注意
这个函数自己用 fp32 计算标签 logits，而本可以
直接向模型索取。单元格后的检查说明了原因。

```{.python .input #prompting-label-logprobs}
%%tab pytorch
#@save
def label_logprobs(model, tokenizer, prompts, label_words, *, batch_size=8,
                   chat=False, enable_thinking=False, sep=None):
    """Log-probabilities (len(prompts), len(label_words)), float32 on the
    CPU, of each label word's first token as the next token, normalized
    over the label tokens only. A word follows its prompt after sep, by
    default a space, but none after whitespace or next to Chinese text.
    With chat=True a prompt is a message list (a string is one user
    message), rendered with the generation prefix. The label logits are
    computed in float32 from the last hidden state and the label words'
    rows of the output layer (bf16 logits of size 20 to 40 are 1/8 to 1/4
    apart and tie)."""
    if chat:
        opts = {} if enable_thinking is None else {
            'enable_thinking': enable_thinking}
        prompts = [tokenizer.apply_chat_template(
            [{'role': 'user', 'content': m}] if isinstance(m, str) else m,
            tokenize=False, add_generation_prompt=True, **opts)
                   for m in prompts]
    ids, labels = d2l.label_token_ids(tokenizer, prompts, label_words, sep)
    if not chat:  # as d2l.generate: a plain prompt gets the BOS, if any
        ids = [d2l._lm_bos_ids(tokenizer) + r for r in ids]
    if not all(ids):
        raise ValueError('an empty prompt has no position to predict from')
    W = d2l._label_output_layer(model)
    if W is None:  # a d2l GPT, or a soft-capped output layer
        return d2l._label_logprobs_logits(model, tokenizer, ids, labels,
                                          batch_size)
    decoder = d2l._lm_unwrap(model).get_decoder()
    pad = getattr(tokenizer, 'pad_token_id', None) or 0
    device = next(model.parameters()).device
    out = torch.empty(len(ids), len(label_words))
    for j in range(0, len(ids), batch_size):  # left-padded, in input order
        rows, lab = ids[j:j + batch_size], labels[j:j + batch_size]
        T = max(len(r) for r in rows)
        X = torch.tensor([[pad] * (T - len(r)) + r for r in rows],
                         device=device)
        mask = torch.tensor([[0] * (T - len(r)) + [1] * len(r)
                             for r in rows], device=device)
        pos = (mask.cumsum(-1) - 1).masked_fill(mask == 0, 1)
        with torch.inference_mode():
            h = decoder(input_ids=X, attention_mask=mask, position_ids=pos,
                        use_cache=False).last_hidden_state[:, -1]
            lab = torch.tensor(lab, device=device)  # (batch, labels)
            z = torch.einsum('bd,bld->bl', h.float(), W.weight[lab].float())
            if W.bias is not None:
                z = z + W.bias[lab].float()
            lp = z.log_softmax(-1).cpu()
        out[j:j + batch_size] = lp  # out is an ordinary tensor
    return out
```

后面每一个数都经过这个函数，因此我们在四个 4-shot
提示上检查它。这个单元格把它与整个词表上的完整 softmax 比较，
后者由同一个隐藏状态以 fp32 计算，并在标签上重新归一化，
然后再与模型自己的 bf16 logits 算出的同一量比较。接着
它把一个填充批次与逐条评分提示进行比较，最后
打印我们刚刚预测的读出。

```{.python .input #prompting-reader-check}
%%tab pytorch
def renorm(z, ids):  # the full softmax, renormalized over the labels
    lp = z.float().log_softmax(-1)[ids]
    return (lp - lp.logsumexp(-1)).cpu()

prompts = [d2l.fewshot_prompt(DEMOS, h, fmt=FMT) for h in HEADLINES]
_, label_ids = d2l.label_token_ids(tok, prompts, NATURAL)
one = d2l.label_logprobs(base, tok, prompts, NATURAL, batch_size=1)
W = base.lm_head.weight.float()  # the whole output layer, in fp32
for prompt, ids, lp in zip(prompts, label_ids, one):
    x = tok(prompt, return_tensors='pt').input_ids.to(base.device)
    with torch.inference_mode():  # every logit at the last position
        h = base.model(input_ids=x, use_cache=False).last_hidden_state[0, -1]
        ref = renorm(h.float() @ W.T, ids)
        ref16 = renorm(base.lm_head(h), ids)  # the model's own logits
    err, err16 = ((lp - r).abs().max().item() for r in (ref, ref16))
    print(f'read-out vs full softmax: {err:.1e} nats (from its own logits: '
          f'{err16:.1e})')
    assert err <= 1e-4
del W
batched = d2l.label_logprobs(base, tok, prompts, NATURAL, batch_size=4)
tol = 1e-4 if SMALL else 0.25  # a mask or position bug costs whole nats
for e in (batched - one).abs().max(-1).values.tolist():
    print(f'batched vs one at a time: {e:.1e} nats (tolerance {tol:.1e})')
    assert e <= tol
assert torch.equal(batched.argmax(-1), one.argmax(-1))  # same predictions
print(f'4-shot read-out for {QUERY!r}:\n  ' + ', '.join(
    f'{w} {p:.3f}' for w, p in zip(NATURAL, one[0].exp().tolist())))
```

第一个比较在 $10^{-5}$ nat 以内一致。在纸面上这两者是同一个
计算，因此这只确认函数在正确的位置选出了正确的行。
第二个比较才有意思。模型自己的 logits 偏差约十分之一 nat。
它们是 bf16 数，只有八位有效数字，因此 16 到 64 之间的 logits 落在间距为
1/8 到 1/4 的网格上。在这样的网格上，两个相近的标签会打平，而平局会给到
我们碰巧排在前面的那个标签。用 fp32 做四个乘积就能消除这个网格。

批处理会把结果移动同样多的量，这里最多 0.14 nat，但不会改变任何
预测。这部分我们无法消除：隐藏状态本身是用 bf16 计算的，
而批次形状会改变矩阵乘积的舍入方式，正如
:numref:`sec_lm_d2l_checkpoint` 所发现的那样。这也是较小的恶，
因为这种噪声不偏向任何标签，而网格上的每次平局都会给到排在
前面的标签。十分之一 nat 是本节每个对数概率的噪声底。

最后一行没有意外，而这正是它的意义。在四个已解标题之后，
读出把几乎全部概率——只差千分之一——都给了 Sports。

定义 :eqref:`eq_lm_label_reader` 隐藏了一个量。完整 softmax
把四个标签词元合在一起占据某一份概率，我们把
这一份称为 *label mass*（标签质量）。读出会除以它，因此不再显示
它。如果标签质量是 0.9，读出就接近模型将要
写出的内容。如果是 0.001，模型将要写别的东西，而
读出只告诉我们这四个词里它更偏好哪一个。
这样的偏好也可能很有根据，我们会遇到一个三次里对两次的例子。
但它仍然不是回答。重新归一化的分布无论原本有多少概率，
总和都为一，因此只要读出的含义依赖于它，标签质量就应该与
读出一起报告。我们在这里为单个提示打印它，
而 :numref:`subsec_lm_label_mass` 会为准确率表汇总它。

```{.python .input #prompting-label-mass-fn}
%%tab pytorch
def label_mass(model, tokenizer, texts, ids):
    """Full-softmax probability of the label tokens ids[i] as the next
    token after texts[i], one text at a time."""
    mass = []
    for text, i in zip(texts, ids):
        x = tokenizer(text, return_tensors='pt').input_ids.to(model.device)
        with torch.inference_mode():
            z = model(input_ids=x, use_cache=False,
                      logits_to_keep=1).logits[0, -1]
        mass.append(z.float().softmax(-1)[i].sum().item())
    return np.array(mass)
```

$t_y$ 是哪个词元？这个词表中的词元带有前导空格：在
`Topic: Sports` 中，这个词是一个词元，空格是它的一部分。换行
本身是一个词元，它后面的词没有空格。因此答案
取决于标签前面是什么，这正是 :numref:`fig_lm_chat_template` 两半部分的
区别。`d2l.label_token_ids` 把每个
标签词追加到提示后面，前面加一个空格；如果提示已经
以空白结尾则直接追加，并返回第一个新词元。它在
静默评分会出错的地方抛出错误：当提示的最后一个词元与
标签合并时，当两个标签共享第一个词元时，以及当一个标签有多个
词元时。

```{.python .input #prompting-label-tokens}
%%tab pytorch
_, (after_colon,) = d2l.label_token_ids(tok, ['Topic:'], NATURAL)
_, (after_newline,) = d2l.label_token_ids(tok_i, [chat_text], NATURAL)
d2l.label_token_ids(tok, ['Topic:'], ABSTRACT)  # raises unless 1 token
print(pd.DataFrame({
    'word': NATURAL,
    'after "Topic:"': [f'{i} {tok.decode([i])!r}' for i in after_colon],
    'after a newline': [f'{i} {tok.decode([i])!r}' for i in after_newline]
    }).to_string(index=False))
assert not set(after_colon) & set(after_newline)
spaced = [p + ' ' for p in prompts]  # the space typed into the prompt
mass = [label_mass(base, tok, texts, [ids] * len(texts))
        for texts, ids in ((prompts, after_colon), (spaced, after_newline))]
print('label mass after "Topic:", per prompt: '
      + ', '.join(f'{m:.3f}' for m in mass[0])
      + f'; mean {mass[0].mean():.3f}')
print(f'after "Topic: ", read at the bare words: mean {mass[1].mean():.3f}')
for texts, words in ((spaced, NATURAL),
                     (prompts, ['World', 'Sports', 'Business', 'Sci/Tech'])):
    try:
        d2l.label_logprobs(base, tok, texts, words)
    except ValueError as e:
        print(textwrap.fill(f'ValueError: {e}', 79))
```

在冒号之后，标签是带空格的 Sports 词元（13180），而
在渲染对话末尾的换行之后，它是不带空格的词元
（40979）。没有 id 是共享的，因此为一种提示查到的标签词元
对另一种提示就是错的。如果我们自己输入空格，然后在裸词上读取会怎样？
标签的质量会变成 0.000，因为在普通
文本中那个空格是下一个词词元的一部分，模型并不期望
它后面跟一个裸词。提示末尾多出的一个空格在屏幕上看不见，
却会让标签完全没有概率，这就是
`d2l.label_logprobs` 拒绝这种提示的原因。它也拒绝数据集自己的
类别名 `Sci/Tech`，因为它是三个词元，这就是我们第四个标签
词用 `Tech` 的原因。

在这四个 4-shot 提示上平均来看，标签在 `Topic:` 之后占据了大约三分之一的
概率。但这个平均值描述不了其中任何一个。杯赛决赛那条标题的标签占据 0.89，
而贸易条约、油价和量子芯片那三条则在 0.11 到 0.16 之间。没有什么规定模型必须用我们的词
来表示主题：贸易条约既可以归入 Politics，也可以归入
World。练习 :exref:`ex_lm_prompting-mass` 会问剩下的概率由哪些词元占据。

读出什么时候才是模型的回答？我们刚刚看到了一个成立的例子。
在四个示范之后，杯赛决赛的读出是 Sports，标签
占据 0.89 的概率，而 Sports 正是模型在开头
写出的词。:numref:`subsec_lm_num_demos` 会在 200 条标题上测量这类提示。
现在我们故意选一个困难情况：一个 zero-shot 提示，把杯赛决赛标题
放在一行写明四个标签的句子后面。下一个单元格打印这个提示的读出
及其标签质量，涵盖模型和提示的四种配对。
instruct 模型分别通过其对话模板和纯
文本接收提示，base 模型分别通过带空 think 块的模板和
模板默认结尾接收提示。在代码中，`chat_multi` 是
:numref:`subsec_lm_formats` 中把提示变成聊天消息的布局。

```{.python .input #prompting-template-mismatch}
%%tab pytorch
chat = d2l.fewshot_prompt([], QUERY, 'chat_multi', system=SYSTEM)
plain = d2l.fewshot_prompt([], QUERY, fmt=FMT, system=SYSTEM)
render = lambda t, **kw: t.apply_chat_template(  # thinking off: empty block
    chat, tokenize=False, add_generation_prompt=True, **kw)
runs = {'instruct, chat template': (inst, tok_i, render(
            tok_i, enable_thinking=False)),
        'instruct, plain text': (inst, tok_i, plain),
        'base, chat template': (base, tok, render(tok, enable_thinking=False)),
        'base, chat template, no think block': (base, tok, render(tok))}
rows = {}
for name, (m, t, text) in runs.items():  # text: the rendered prompt
    _, ids = d2l.label_token_ids(t, [text], NATURAL)
    p = d2l.label_logprobs(m, t, [text], NATURAL)[0].exp()
    rows[name] = [*p.tolist(), label_mass(m, t, [text], ids)[0]]
table = pd.DataFrame(rows, index=NATURAL + ['label mass']).T
print(table.to_string(float_format='{:.3f}'.format))
```

四种配对给同一条标题给出了四种分布，没有一种偏向
Sports。它们失败的原因有两种不同。base 模型的两行建立在
0.000 和约 0.02 的标签质量上，因此它们最多只显示模型不会写出的词之间的
偏好。令人意外的是 instruct 模型。
它的标签质量在使用模板时约为 0.4，在纯文本中几乎为 1，
它已经被告知四个标签，却对一条关于杯赛决赛的标题给出了接近 1 的
World 概率。任何用过聊天模型的人都会
怀疑这个数字。它是模型的回答，还是我们读出方式的毛病？我们
让模型写出来，分别带有和不带指令行。

```{.python .input #prompting-instruct-replies}
%%tab pytorch
for system in (SYSTEM, None):
    chats = [d2l.fewshot_prompt([], h, 'chat_multi', system=system)
             for h in HEADLINES]
    replies = d2l.generate(inst, tok_i, chats, max_new_tokens=6, chat=True,
                           enable_thinking=False)
    print('SYSTEM line' if system else 'no instruction line')
    for h, r in zip(HEADLINES, replies):
        print(f'  {h:40} -> {r.text!r}')
```

读出忠实地报告了模型。带有指令行时，
四条标题里有三条的回复都写了 World，对杯赛决赛
和油价来说都是错的。对于量子芯片那条，回复给出了正确的主题，
但它以 markdown 开头，而标签词读出看不到这一点。
没有那一行时，模型用句子回复，不给出标签。因此，在
标签占据相当一部分概率的地方，读出给出的就是
模型写出的标签，无论它周围有没有修饰，而这里它是
错的。

我们会在 :numref:`subsec_lm_label_mass` 回到这个顽固的 World，届时会发现
它是我们自己那句话造成的。现在我们把两个问题
分开。读出是不是模型的回答，由标签质量告诉我们。
回答是否正确，只有真实标签才能告诉我们。

## 少样本提示

### 示范与布局
:label:`subsec_lm_formats`

少样本提示必须把示范和查询放在某个位置。
`d2l.fewshot_prompt` 接收示范（输入和标签的配对 $(x, y)$）
和一个查询，并把它们排成四种 *layouts*（布局）之一。两种布局返回
字符串，另外两种返回供对话模板渲染的消息。（布局的参数
名叫 `template`。在正文中，我们把这个词保留给模型的对话
模板。）

```{.python .input #prompting-fewshot-prompt}
%%tab pytorch
#@save
def fewshot_prompt(demos, query, template='plain', *, fmt=None,
                   label_map=None, system=None):
    """Demonstrations demos, a list of (x, y), and a query x as a prompt.
    'plain' (fmt, default 'Input: {x}\\nOutput: {y}') and 'qa'
    ('Q: {x}\\nA: {y}') give a string whose blocks are separated by a blank
    line and which ends after the query's label field, without a space;
    'chat_single' gives the same text as one user message, 'chat_multi'
    one user and one assistant message per demonstration. label_map maps
    each y to its label word."""
    if template not in ('plain', 'qa', 'chat_single', 'chat_multi'):
        raise ValueError(f'unknown template: {template!r}')
    if fmt is not None:
        import string
        if template not in ('plain', 'chat_single'):
            raise ValueError(f'template {template!r} takes no fmt')
        parts = list(string.Formatter().parse(fmt))
        fields = [f for _, f, _, _ in parts if f is not None]
        tail = parts[-1][0] if parts and parts[-1][1] is None else ''
        if (set(fields) != {'x', 'y'} or fields.count('y') > 1 or
                fields[-1] != 'y' or tail.strip()):
            raise ValueError('fmt needs the fields {x} and {y}, with {y} '
                             f'once and last: {fmt!r}')

    def word(y):
        if label_map is not None:
            if y not in label_map:
                raise KeyError(f'label {y!r} is not in label_map')
            y = label_map[y]
        if not isinstance(y, str):
            raise TypeError(f'label {y!r} is not a string: pass label_map')
        return y
    demos = [(x, word(y)) for x, y in demos]
    head = [] if system is None else [{'role': 'system', 'content': system}]
    if template == 'chat_multi':
        return head + [{'role': r, 'content': c} for x, y in demos
                       for r, c in (('user', x), ('assistant', y))] + [
                           {'role': 'user', 'content': query}]
    fmt = 'Q: {x}\nA: {y}' if template == 'qa' else (
        fmt or 'Input: {x}\nOutput: {y}')
    text = '\n\n'.join([fmt.format(x=x, y=y) for x, y in demos] +
                       [fmt.format(x=query, y='').rstrip()])
    if template == 'chat_single':
        return head + [{'role': 'user', 'content': text}]
    return text if system is None else system + '\n\n' + text
```

下面是两个示范和我们的查询在四种布局中的样子，其中聊天布局
按 instruct 模型的模板渲染。

```{.python .input #prompting-formats}
%%tab pytorch
layouts = {
    'plain': d2l.fewshot_prompt(DEMOS[:2], QUERY, fmt=FMT),
    'qa': d2l.fewshot_prompt(DEMOS[:2], QUERY, 'qa'),
    'chat_multi': d2l.fewshot_prompt(DEMOS[:2], QUERY, 'chat_multi',
                                     system=SYSTEM),
    'chat_single': d2l.fewshot_prompt(DEMOS[:2], QUERY, 'chat_single',
                                      fmt=FMT)}
for name, prompt in layouts.items():
    if not isinstance(prompt, str):  # a message list
        prompt = tok_i.apply_chat_template(
            prompt, tokenize=False, add_generation_prompt=True,
            enable_thinking=False)
    print(f'--- {name}\n{prompt}')
```

`plain` 布局重复一个 *format string*（格式字符串），这里是 `Headline: {x}\nTopic: {y}`，
并在查询的标签字段之后结束，没有尾随空格。
`qa` 布局用 `Q:` 和 `A:` 做同样的事。在两种聊天布局中，
`chat_multi` 把每个示范变成一轮用户消息后跟一轮助手
消息，而 `chat_single` 把纯文本放进一条用户消息里。可选的
`system` 行携带一条指令，如第三个提示所示。

这四个提示包含相同的示例，但它们周围的几乎每个词元都不同。
在这个单元格中，`chat_multi` 也没有字段名。它还有
一个容易忽略的区别：示范答案直接跟在
`assistant` 和换行之后，而查询的答案则会跟在
空 think 块之后。这类细节很重要。
:citet:`Sclar.Choi.Tsvetkov.ea.2024` 发现，分隔符、空格和
大小写这些没人会认为有意义的选择，会让少样本准确率
移动很多个百分点。从这里开始，*plain* 布局指上面的格式字符串，
*chat* 布局指关闭思考的 `chat_multi`。另外两种布局
是练习 :exref:`ex_lm_prompting-layout` 的素材。

### 成对条件网格
:label:`subsec_lm_grid`

要弄清提示中什么因素重要，我们需要许多一次只在一个方面不同的提示，
并且全部在相同的测试项上评分。我们一次性构建这样一个
集合，称为 *grid*（网格），之后的每个结果都从它读取。一个 *condition*（条件）
是 :numref:`tab_lm_prompt_grid` 中各因素的一种设置。对任一模型，
参考条件都是 plain 布局中的八个正确标注示范，且没有指令行。

:网格的各因素，每个都从参考条件出发对两个模型分别变化。除非该行本身是因素，否则 chat 布局都带有 `SYSTEM` 指令行。
:label:`tab_lm_prompt_grid`

| 因素 | 取值 | 变化位置 |
|:--|:--|:--|
| 示范数量 $k$ | 0、1、2、4、8、16；base 模型还包括 32 和 64 | plain 布局；instruct 模型的 chat 布局 |
| 布局 | plain、chat、无 think 块的 chat（base 模型） | $k = 8$ |
| 指令行 | 无；`SYSTEM`："Name the topic of each news headline: World, Sports, Business or Tech."；标签反转的同一句 | $k = 0$ 的 plain 布局；$k = 0, 1, 4, 8$ 的 instruct 模型 chat 布局 |
| 示范顺序 | 同八个示范的四种顺序 | $k = 8$ |
| 示范标签 | 其中比例 $\rho$ 为错；全部一致重标 | $k = 8$ |
| 标签词 | 自然词；抽象词（`foo`、`bar`、`baz`、`zip`） | 标签的每一种设置 |

有两个设计决策对后面每个表都很重要。第一个是
*draw*（抽取）。提示包含哪些示范是随机的，因此每个
带示范的条件都会构建五次，来自五次随机选择的
示范，我们称之为抽取。第二个是每个条件都在
相同的 200 个测试项上评分，每类 50 条标题。

为什么要用相同的测试项？200 个项目上，接近一半的准确率有大约 $\pm 7$ 个百分点的 95%
区间，因为 $1.96 \sqrt{0.25/200} \approx 0.07$，
这比我们要找的大多数效应都宽。共享测试项的两个条件
可以逐项比较，只有它们结果不同的项目才
贡献噪声（:numref:`subsec_mdl-paired-comparisons`）。当两个
条件在大多数项目上一致时，这是很大的收益：16 个示范与 8 个示范的比较
会得到约 $\pm 2$ 个百分点的区间。当很多项目发生变化时，
例如从无示范到四个示范，区间仍然约为
$\pm 5$ 个百分点。

那么，差异要多大我们才相信它？对于每次
比较，我们计算逐项平均差异及其 95% bootstrap
区间，通过重采样测试项得到（:numref:`subsec_mdl-bootstrap`），
并统计五次抽取中有多少次差异与
均值同号。只有当区间不包含零且
至少四次抽取一致时，我们才把差异读作效应。这条规则是必要但不充分的。它的
区间重采样测试项但固定五次抽取，所以它说明的是用这些示范时其他
测试项会给出什么结果。对于其他示范它
什么也说明不了，而五次抽取也很少。二十个百分点及以上的效应毫无
疑问。通过这条规则的五到十个百分点效应仍可能
属于我们这五次抽取，我们会遇到一个通过规则却不支持
结论的例子。

#### 构建网格

从这里到本小节末尾的单元格负责构建、评分和存储
网格。它们是参考材料，初读时可以略读。
结果从 :numref:`subsec_lm_num_demos` 开始。第一个单元格注册
数据集和存储的网格。

```{.python .input #prompting-data-hub}
%%tab pytorch
#@save
d2l.DATA_HUB['ag-news-train'] = (
    'https://huggingface.co/datasets/sh0416/ag_news/resolve/'
    '70e3fa1915be9a8daebec5e840f20df9a8e18793/train.jsonl',
    '4b8aa80c8d0e1bea19ec0924b720317a6a61b040')
d2l.DATA_HUB['ag-news-test'] = (
    'https://huggingface.co/datasets/sh0416/ag_news/resolve/'
    '70e3fa1915be9a8daebec5e840f20df9a8e18793/test.jsonl',
    '6c874e265fe5ff35861f27eaf3e681dda147ba12')
d2l.DATA_HUB['lm-fewshot-grid-v2'] = (
    d2l.LM_DATA_URL + 'lm-fewshot-grid-v2.csv',
    '0c2a1c87635bbfcdca9cedb479723901b3d5cbd5')
```

我们只使用每条新闻的标题。标题中带有残留的转义
码，由 `d2l.clean_ag_news` 处理。第二个缺陷更重要：有些
训练标题会重复测试标题，只是大小写、标点、空格或
末尾的来源标签（如 `(AP)`）不同。重复测试项的示范
相当于把答案直接交给模型，因此我们用一个忽略这四者的键来比较标题。

```{.python .input #prompting-data-clean}
%%tab pytorch
def read_jsonl(key):
    path = d2l.download(key, os.path.join('..', 'data', 'lm', key))
    with open(path, encoding='utf-8') as f:
        return pd.DataFrame([json.loads(line) for line in f])

def dedup_key(title):  # no source tag such as '(AP)', no punctuation
    title = re.sub(r'\s*\([^()]*\)\s*$', '', title).lower()
    title = title.translate(str.maketrans('', '', string.punctuation))
    return ' '.join(title.split())
```

测试项是每个类别的前 50 个测试标题。示范来自
键与任何测试标题都不匹配的训练标题。这个单元格还统计了
每条清理规则改变了多少标题。

```{.python .input #prompting-data}
%%tab pytorch
N_PER_CLASS = 50
train, test = read_jsonl('ag-news-train'), read_jsonl('ag-news-test')
TRAIN_TITLES, changed_train = d2l.clean_ag_news(list(train.title))
TEST_TITLES, changed_test = d2l.clean_ag_news(list(test.title))
TRAIN_Y, TEST_Y = train.label.to_numpy() - 1, test.label.to_numpy() - 1
ITEMS = np.sort(test.groupby('label').head(N_PER_CLASS).index.to_numpy())
GOLD = TEST_Y[ITEMS]
assert np.bincount(GOLD).tolist() == [N_PER_CLASS] * 4
test_keys = {dedup_key(t) for t in TEST_TITLES}
in_pool = np.array([dedup_key(t) not in test_keys for t in TRAIN_TITLES])
POOL = [np.flatnonzero(in_pool & (TRAIN_Y == c)) for c in range(4)]
print(f'{len(ITEMS)} test items, the first {N_PER_CLASS} of each class in '
      'file order')
print(f'demonstration pool per class: {[len(p) for p in POOL]}')
print(f'{(~in_pool).sum()} train titles removed as duplicates of test '
      'titles; titles changed by each cleanup rule:')
print(pd.DataFrame({'train': changed_train, 'test': changed_test}).T
      .to_string())
```

120,000 个训练标题中约有 1,900 个与测试标题重复，因此被移出
池。五次抽取中的每一次都是 64 个块的列表，每个块包含每个类别的一条标题，
顺序随机，$k$-shot 提示使用前 $k$ 个标题。因此
一次抽取的提示是嵌套的，当 $k$ 是 4 的倍数时
它们是平衡的：每个类别出现的次数相同。这个单元格还固定了
:numref:`subsec_lm_order` 和
:numref:`subsec_lm_label_correctness` 所用的重排和错误标签。每个随机选择都来自
单元格中写死的种子，没有任何种子是在看过结果之后挑选的。

```{.python .input #prompting-draws}
%%tab pytorch
DRAWS = range(5)
DRAW = {}  # train rows of each draw: blocks of one title per class
for s in DRAWS:
    rng = np.random.default_rng(s)
    picks = [rng.choice(POOL[c], 64, replace=False) for c in range(4)]
    DRAW[s] = np.array([picks[c][b] for b in range(64)
                        for c in rng.permutation(4)])
ORDERS = {s: [np.arange(8)] + [np.random.default_rng(100 + 10 * s + o)
                               .permutation(8) for o in (1, 2, 3)]
          for s in DRAWS}
NOISE = {}  # per draw: a wrong label per position, and the order of use
for s in DRAWS:
    rng = np.random.default_rng(1000 + s)
    wrong = (TRAIN_Y[DRAW[s][:8]] + rng.integers(1, 4, size=8)) % 4
    NOISE[s] = wrong, rng.permutation(8)
DERANGEMENTS = [p for p in itertools.permutations(range(4))
                if all(i != j for i, j in enumerate(p))]
SIGMA = {s: np.array(DERANGEMENTS[np.random.default_rng(2000 + s)
                                  .integers(len(DERANGEMENTS))])
         for s in DRAWS}
```

函数 `conditions` 把 :numref:`tab_lm_prompt_grid` 写成一个
字典列表，每个字典覆盖参考 `COND` 的一些字段。字段 `rho`
和 `derange` 是改变标签的两种方式，`chat_default` 是不带
think 块的 chat 布局，`instr` 给指令行编号。

```{.python .input #prompting-grid-def}
%%tab pytorch
MODELS, WORDS = ['base', 'instruct'], ['natural', 'abstract']
K_BASE, K_INST = [0, 1, 2, 4, 8, 16, 32, 64], [0, 1, 2, 4, 8, 16]
COND = dict(model='base', layout='plain', k=8, words='natural', rho=0.0,
            derange=False, order=0, instr=0)  # the reference condition
INSTR = {0: 'none', 1: 'SYSTEM', 2: 'SYSTEM, labels reversed'}  # SYSTEMS
CONTENT_FREE = ['N/A', '', '[MASK]']  # in place of a headline

def conditions():
    """Every (condition, draw) of the grid; without demonstrations a
    condition has the single draw -1."""
    out = []
    def add(**kw):
        for s in ([-1] if kw.get('k', 8) == 0 else DRAWS):
            out.append(dict(COND, **kw, seed=s))
    for model, ks in zip(MODELS, (K_BASE, K_INST)):
        for k in ks:
            add(model=model, k=k)
        for instr in (1, 2):  # an instruction names the labels
            add(model=model, k=0, instr=instr)
        for k in ks if model == 'instruct' else [8]:  # the chat layout
            add(model=model, layout='chat', k=k, instr=1)
        if model == 'instruct':  # no instruction, or its labels reversed
            for instr, k in itertools.product((0, 2), (0, 1, 4, 8)):
                add(model=model, layout='chat', k=k, instr=instr)
        if model == 'base':  # the template's default end: no think block
            add(model=model, layout='chat_default', instr=1)
        for order in (1, 2, 3):
            add(model=model, order=order)
        for words, rhos in (('natural', (0.25, 0.5, 0.75, 1.0)),
                            ('abstract', (0.0, 0.25, 0.5, 0.75, 1.0))):
            for rho in rhos:
                add(model=model, words=words, rho=rho)
            add(model=model, words=words, derange=True)
    return out
```

函数 `demos` 返回一个条件的示范，
`build_prompts` 返回它的提示。

```{.python .input #prompting-grid-prompts}
%%tab pytorch
def demos(cond):
    """The (title, label index) demonstrations of one condition."""
    s, k = cond['seed'], cond['k']
    if k == 0:
        return []
    rows = DRAW[s][:k][ORDERS[s][cond['order']]] if k == 8 else DRAW[s][:k]
    y = TRAIN_Y[rows].copy()
    wrong, positions = NOISE[s]
    hit = positions[:round(8 * cond['rho'])]  # nested in rho
    assert not len(hit) or (k == 8 and cond['order'] == 0)
    y[hit] = wrong[hit]
    return list(zip(TRAIN_TITLES[rows],
                    SIGMA[s][y] if cond['derange'] else y))

def build_prompts(cond, titles):
    """One condition's prompts for the titles: strings, or message lists
    in the chat layout."""
    words = dict(enumerate(NATURAL if cond['words'] == 'natural'
                           else ABSTRACT))
    if cond['layout'] == 'ask':
        return [ASK.format(x=x) for x in titles]
    ds, system = demos(cond), SYSTEMS[cond['instr']]
    if cond['layout'].startswith('chat'):
        chats = [d2l.fewshot_prompt(ds, x, 'chat_multi', label_map=words,
                                    system=system) for x in titles]
        if cond['layout'] == 'chat':  # rendered by the reader, no thinking
            return chats
        return [tok.apply_chat_template(  # base only: the default end
            m, tokenize=False, add_generation_prompt=True) for m in chats]
    return [d2l.fewshot_prompt(ds, x, fmt=FMT, label_map=words,
                               system=system) for x in titles]
```

除了 200 个测试标题，每个条件还会在三个没有
内容的输入上评分：`N/A`、空字符串和 `[MASK]`，
:numref:`subsec_lm_calibration` 将会用到它们。

```{.python .input #prompting-grid-size}
%%tab pytorch
def n_tokens(tokenizer, prompts):  # per prompt, as the reader sees it
    texts = [p if isinstance(p, str) else tokenizer.apply_chat_template(
        p, tokenize=False, add_generation_prompt=True, enable_thinking=False)
             for p in prompts]
    return [len(i) for i in
            tokenizer(texts, add_special_tokens=False)['input_ids']]

GRID, TITLES = conditions(), list(TEST_TITLES[ITEMS]) + CONTENT_FREE
TOKENS = {}
for model, tokenizer in zip(MODELS, (tok, tok_i)):
    conds = [c for c in GRID if c['model'] == model]
    TOKENS[model] = sum(sum(n_tokens(tokenizer, build_prompts(c, TITLES)))
                        for c in conds)
    print(f'{model}: {len(conds)} (condition, draw) pairs, '
          f'{len(conds) * len(TITLES):,} prompts, {TOKENS[model]:,} tokens')
assert [sum(c['model'] == m for c in GRID) for m in MODELS] == [118, 156]
```

网格共有 274 个条件与抽取的配对，以及大约一千万个提示
词元。对一个条件评分会为每个项目产生一行，包含四个标签
对数概率和预测结果。

```{.python .input #prompting-grid-score}
%%tab pytorch
COLS = ['model', 'exp', 'layout', 'k', 'words', 'rho', 'perm', 'order',
        'instr', 'seed', 'item', 'lp0', 'lp1', 'lp2', 'lp3', 'pred', 'valid']
IDS = list(ITEMS) + [-1, -2, -3]  # test rows, then the content-free inputs

def head(cond, exp='icl'):  # the condition columns of a grid row
    perm = ''.join(map(str, SIGMA[cond['seed']])) if cond['derange'] else ''
    return [cond['model'], exp, cond['layout'], cond['k'], cond['words'],
            cond['rho'], perm, cond['order'], cond['instr'], cond['seed']]

def score(cond):
    """Grid rows of one condition: its test items and content-free inputs,
    in fixed batches (bf16 results depend on the batch)."""
    model, tokenizer = (base, tok) if cond['model'] == 'base' else (
        inst, tok_i)
    words = NATURAL if cond['words'] == 'natural' else ABSTRACT
    lp = d2l.label_logprobs(
        model, tokenizer, build_prompts(cond, TITLES), words,
        batch_size=32 if cond['k'] <= 16 else 8, chat=cond['layout'] == 'chat')
    return [head(cond) + [i, *r.tolist(), int(r.argmax()), 1]
            for i, r in zip(IDS, lp)]

def read_grid(path):
    return pd.read_csv(path, dtype={'perm': str}).fillna({'perm': ''})

def matched(new, old, exp):  # rows of both files, keyed by condition, item
    return new[new.exp == exp].merge(old[old.exp == exp], on=COLS[:11],
                                     suffixes=('', '_old'))
```

对于 base 模型的三个条件，我们还让模型自由生成：开头的纯
问题，以及无示范和四示范的 plain 布局。如果贪心生成的八个词元回复中，
第一个非空行在去掉首尾空白和标点、且不区分
大小写比较后，是四个标签词之一，就算作一个标签。我们在
看到任何回复之前就定下了这条规则。

```{.python .input #prompting-grid-gen}
%%tab pytorch
GEN = [dict(COND, k=0, layout='ask', seed=-1), dict(COND, k=0, seed=-1)] + [
    dict(COND, k=4, seed=s) for s in DRAWS]  # free generation, base model

def answer(text):
    """A free generation's label index by the declared rule, else -1."""
    line = next((s for s in text.split('\n') if s.strip()), '')
    word = line.strip(string.whitespace + string.punctuation).lower()
    return next((j for j, w in enumerate(NATURAL) if w.lower() == word), -1)

def generations(cond):  # greedy, 8 tokens, the test items only
    out = d2l.generate(base, tok, build_prompts(cond, TITLES[:len(ITEMS)]),
                       max_new_tokens=8, batch_size=32)
    return [head(cond, 'gen') + [i, None, None, None, None, p, int(p >= 0)]
            for i, p in zip(ITEMS, (answer(g.text) for g in out))]
```

在一块 GPU 上为一千万个词元评分需要几分钟。因此，notebook 的正常运行
会下载存储好的网格，并通过重新对一个条件评分来与
实时模型核对。设置环境变量
`D2L_RERUN=1` 时，这个单元格会重新计算全部内容。

```{.python .input #prompting-grid-run}
%%tab pytorch
RERUN_PATH = os.path.join('..', 'data', 'lm', 'rerun', 'lm-fewshot-grid.csv')
GRID_KEY = 'lm-fewshot-grid-v2'
registered = read_grid(d2l.download(GRID_KEY,
                                    os.path.join('..', 'data', 'lm')))
if RERUN:  # regenerate the grid (probe rows: prompting-probe)
    torch.cuda.reset_peak_memory_stats()
    tic = time.time()
    rows = [r for c in GRID for r in score(c)]
    scored = time.time() - tic  # the label read-out alone
    rows += [r for c in GEN for r in generations(c)]
    wall = time.time() - tic
    os.makedirs(os.path.dirname(RERUN_PATH), exist_ok=True)
    pd.DataFrame(rows, columns=COLS).to_csv(RERUN_PATH, index=False,
                                            float_format='%.6g')
    grid = read_grid(RERUN_PATH)
    tokens = sum(TOKENS.values())
    print(f'{len(grid):,} rows in {wall / 60:.1f} min; {tokens:,} prompt '
          f'tokens scored in {scored / 60:.1f} min ({tokens / scored:,.0f} '
          f'tokens/s); peak {torch.cuda.max_memory_allocated() / 2**30:.1f}'
          ' GiB')
    for exp in ('icl', 'gen'):
        m = matched(grid, registered, exp)
        print(f'{exp}: {(m.pred == m.pred_old).sum():,} of {len(m):,} '
              'predictions as registered')
else:
    grid = registered
    print(f'{GRID_KEY}: {len(grid):,} rows')
    if not SMALL:  # one declared condition, re-scored live
        m = matched(pd.DataFrame(score(dict(COND, seed=0)), columns=COLS),
                    registered, 'icl')
        m = m[m.item >= 0]
        print(f'base, plain, k = 8, draw 0, re-scored: '
              f'{(m.pred == m.pred_old).sum()} of {len(m)} predictions as '
              'registered')
        margin = lambda cols: np.diff(np.sort(m[cols].to_numpy(float), 1)[
            :, -2:], axis=1)[:, 0]  # top label minus the runner-up
        lp = ['lp0', 'lp1', 'lp2', 'lp3']
        for i, a, b, same in zip(m.item, margin(lp),
                                 margin([c + '_old' for c in lp]),
                                 m.pred == m.pred_old):
            if not same:
                print(f'  item {i}: margin {a:.3f} live, {b:.3f} registered')
```

重新评分条件的全部 200 个预测都与存储结果相同，因此
评分是可复现的。三个辅助函数把一个条件读回为数组，
每次抽取一行，每个项目一列。

```{.python .input #prompting-grid-select}
%%tab pytorch
def grid_values(cols, items=ITEMS, **cond):
    """Columns cols of one condition, (draws, items, cols); a condition
    without demonstrations has one draw, repeated for every draw."""
    c = {**COND, 'exp': 'icl', **cond}
    keep = (grid.perm != '') == c.pop('derange')
    for key, v in c.items():
        keep &= grid[key] == v
    r = grid[keep].set_index(['seed', 'item'])
    seeds = sorted(r.index.unique('seed'))
    v = r.loc[pd.MultiIndex.from_product([seeds, list(items)]), cols]
    v = v.to_numpy(float).reshape(len(seeds), len(items), len(cols))
    return v.repeat(len(DRAWS), 0) if seeds == [-1] else v

def pred(**cond):  # predicted label indices, (draws, items)
    return grid_values(['pred'], **cond)[..., 0].astype(int)

def correct(**cond):  # 1.0 where the prediction is the gold label
    return (pred(**cond) == GOLD).astype(float)
```

最后一个单元格实现了读取差异的规则。函数
`paired_ci` 计算逐项平均差异及其 bootstrap 区间，
即 2,000 次重采样测试项均值的中间 95%。它是
`d2l.paired_bootstrap` 的临时替代，:numref:`sec_lm_eval_suites` 会
正式实现它。函数 `compare` 加上差异与均值同号的抽取次数，
而 `order_null` 属于关于顺序的
实验。

```{.python .input #prompting-paired-ci}
%%tab pytorch
def paired_ci(a, b=0, n_boot=2000, seed=0):
    """Mean of a - b over items, with its 95% bootstrap interval."""
    d = np.asarray(a, dtype=float) - b
    idx = np.random.default_rng(seed).integers(0, len(d), (n_boot, len(d)))
    lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
    return d.mean(), lo, hi

def order_null(correct, n_perm=2000, seed=0):
    """SD of accuracy over orders (correct: draws x orders x items), mean
    over draws, and its p-value when each item's order labels are
    permuted within a draw."""
    stat = lambda c: c.mean(-1).std(-1, ddof=1).mean()
    rng = np.random.default_rng(seed)
    null = np.array([stat(rng.permuted(correct, axis=1))
                     for _ in range(n_perm)])
    return stat(correct), (1 + (null >= stat(correct)).sum()) / (1 + n_perm)

def compare(a, b):
    """a - b for (draws, items) arrays: the difference with its paired
    interval over items, and in how many draws it has the same sign
    ('n/a' when neither array varies over draws: no demonstrations)."""
    diff, lo, hi = paired_ci(a.mean(0), b.mean(0))
    same = (np.sign(a.mean(1) - b.mean(1)) == np.sign(diff)).sum()
    fixed = all((v == v[0]).all() for v in (a, b))
    return {'diff': diff, 'lo': lo, 'hi': hi,
            'draws': 'n/a' if fixed else f'{same}/{len(a)}'}

def show(r):  # a difference with its interval, as one string
    s = f"{r['diff']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]"
    return s if r['draws'] == 'n/a' else f"{s} in {r['draws']} draws"
```

### 示范数量
:label:`subsec_lm_num_demos`

示范有多大帮助，需要多少个？第一个表
给出了三条曲线的准确率随 $k$ 的变化：plain 布局中的 base 模型、
带 `SYSTEM` 行的 chat 布局中的 instruct 模型，以及
plain 布局中的 instruct 模型。本节最后一张图会画出它们。
在这个表以及后面所有表中，`diff` 是相对于
该行参考点的准确率差，这里是同一条曲线的 $k = 0$。`lo` 和
`hi` 列是区间端点，`draws` 统计与
其符号一致的抽取次数。超过八个示范时，最后一列还会与
$k = 8$ 比较。表下方，单元格逐抽取打印了一行，
即 $k = 4$ 时 plain 布局中的 instruct 模型，原因稍后会
清楚。第二个表读取 base 模型的自由生成结果，其中
如果回复的第一行是四个标签词之一，就算作一个标签。

这些表很长，我们会在每个表之前说明先读哪些行：这里
先看每条曲线 $k = 4$ 和 $k = 8$ 的行。在正文中，我们按
表格打印的方式引用准确率，差异及其区间用百分点表示，即
准确率的百分之一，预测份额用百分比表示。

```{.python .input #prompting-k-table}
%%tab pytorch
curves = {'base, plain': dict(model='base'),
          'instruct, chat': dict(model='instruct', layout='chat', instr=1),
          'instruct, plain': dict(model='instruct')}
rows = []
for name, c in curves.items():
    zero, eight = correct(**dict(c, k=0)), correct(**dict(c, k=8))
    for k in K_BASE if name == 'base, plain' else K_INST:
        acc = correct(**dict(c, k=k))
        rows.append({'curve': name, 'k': k, 'accuracy': acc.mean(),
                     **(compare(acc, zero) if k else {}),
                     **({'vs k = 8': show(compare(acc, eight))} if k > 8
                        else {})})
print_table(rows)
p4 = pred(model='instruct', k=4)  # instruct, plain, k = 4: (draws, items)
acc4 = (p4 == GOLD).mean(1)
print('instruct, plain, k = 4, accuracy per draw: '
      + ', '.join(f'{a:.3f}' for a in acc4))
worst = int(acc4.argmin())
print(f'  predicted labels in draw {worst}: ' + ', '.join(
    f'{w} {c}' for w, c in zip(NATURAL, np.bincount(p4[worst], minlength=4))))
gain = lambda m: correct(model=m, k=4) - correct(model=m, k=0)
print('gain from k = 0 to 4, plain, instruct minus base:',
      show(compare(gain('instruct'), gain('base'))))
gen = {'question': pred(exp='gen', layout='ask', k=0),
       'plain, k = 0': pred(exp='gen', k=0),
       'plain, k = 4': pred(exp='gen', k=4)}
rows = []
for what, f in (('valid label', lambda p: (p >= 0) * 1.0),
                ('exact match', lambda p: (p == GOLD) * 1.0)):
    for name, p in gen.items():
        rows.append({'prompt': name, 'rate of': what, 'rate': f(p).mean(),
                     'vs question': '' if name == 'question' else show(
                         compare(f(p), f(gen['question'])))})
print_table(rows)
```

对于 base 模型，四个示范把准确率从 0.65 提高到 0.76。
大约十个百分点的增益区间为 6 到 15，并且出现在全部五次
抽取中。单个示范没有帮助。从四个到 32 个示范，
曲线的移动小于其区间宽度。在 64 个示范时，它比 8 个示范时高 4.5
个百分点，区间为 1 到 8，五次抽取中有四次同号，
因此我们不能说曲线已经饱和。

对于开头展示的变化来说，十个百分点是一个不大的增益，第二个表
解释了原因。在自由生成中，zero-shot 的 base 模型在 200 条回复里
最多只有 1 条写出标签词。有四个示范时，它 83% 的
回复是标签词，而精确匹配准确率，即回复是正确标签的比例，
从几乎为零升到 0.655，区间为 0.60
到 0.71。读出问的是模型更偏好四个词中的哪一个，而
zero-shot 模型在三分之二的情况下已经偏好正确的那个。这就是
我们之前说的有根据的偏好：后面的表会显示，
这四个词合在一起占 zero-shot 模型概率的
不到 2%。生成问的是模型是否会说出标签。示范
首先教会的是答案的形式。

instruct 模型就没那么整齐了。在 plain 布局中，它的起点与
base 模型差不多，而它在 $k = 4$ 的那一行值得再看一眼，因为
均值没有动。表下方的两行说明了原因。五次抽取中有四次
得分在 0.73 到 0.765 之间，比没有示范时的
0.68 高出五个百分点以上。抽取 0 得分 0.39。在它的四个示范下，
模型把 123 条标题判为 World、77 条判为 Tech，没有一条是 Sports 或
Business，而一个只预测四个标签中两个的提示不可能得分超过
一半。五次抽取的均值可能是其中一次造成的。同一次抽取
贡献了第二个表前最后一行中 instruct 模型增益落后于 base 模型的
11 个百分点中的大部分。在
另外四次抽取中，差距约为五个百分点。在八个示范时，
增益为 9 个百分点，区间为 3 到 15，五次抽取全部同号。
练习 :exref:`ex_lm_prompting-draws` 会跟踪这个不走运的抽取，从一个
示范到十六个示范。

在 chat 布局中，instruct 模型从 0.275 开始，这就是
:numref:`subsec_lm_label_reader` 中那个 World 回答在测试集规模上的表现。一个
示范把它抬到 0.67，之后曲线保持在 0.66 到 0.71 之间。
这条曲线与另外两条同时在两个方面不同：它的提示
经过对话模板，而且带有指令行。我们接下来把
这两者拆开。

### 模板与指令
:label:`subsec_lm_template_match`

下一个表把每一行与相同 $k$ 下、没有指令的 plain 布局进行比较。
对于 base 模型，它还包括模板默认结尾的 chat 布局，
也就是没有 think 块的那种。先读 base 模型的两行 chat 结果。

```{.python .input #prompting-format-table}
%%tab pytorch
rows = []
for model in MODELS:
    pairs = {'chat, k = 8': (dict(layout='chat', instr=1), {}),
             'plain + instruction, k = 0': (dict(k=0, instr=1), dict(k=0))}
    if model == 'base':  # the same template without the empty think block
        pairs['chat, no think block, k = 8'] = (
            dict(layout='chat_default', instr=1), {})
    if model == 'instruct':
        pairs['chat, k = 0'] = (dict(layout='chat', k=0, instr=1), dict(k=0))
    for name, (c, ref) in pairs.items():
        a, b = correct(model=model, **c), correct(model=model, **ref)
        rows.append({'model': model, 'prompt': name, 'accuracy': a.mean(),
                     'plain, same k': b.mean(), **compare(a, b)})
print_table(rows)
```

对话模板会伤害 base 模型吗？按照我们带空 think 块的渲染方式，确实会。
base 模型在八个示范下得分 0.26，也就是猜测的准确率。标签质量已经警告过我们：在
:numref:`subsec_lm_label_reader` 中，同样的结尾让标签只剩下 0.000 的
概率。没有 think 块时，base 模型得分 0.77。这与
纯文本持平，因为 3 个百分点的差异区间是
$-1$ 到 6。这一行同时改变了两件事：模板和
chat 提示携带的指令行，而它们合在一起没有造成伤害。

所以 base 模型能处理 chat 布局。它处理不了的是
`<think>\n\n</think>\n\n` 这四个词元。对它后训练的兄弟来说，这四个词元表示
思考已经结束。对一个从未被教过思考的模型来说，它们什么也不表示，
却直接站在答案前面。一个一百多个词元的提示末尾的四个词元，
就把 base 模型从 0.77 拉到了随机猜测。

注意这四个词元是怎么来的：我们遵循了
:numref:`sec_lm_hf_models` 的规则，总是传入 `enable_thinking`，而这条规则是为
后训练模型制定的。base 模型最好用纯文本提示，
模板不会因为渲染不报错就值得信任。

写明标签的那一行有帮助吗？plain 布局中 $k = 0$ 的两行给出了相反的答案。
对于 base 模型，这一行在没有任何
示范的情况下就值 10.5 个百分点，区间为 5 到 16。它把
模型带到大约 0.75，和八个示范一样多。对于 instruct
模型，同一行把准确率从 0.68 拉到 0.31，而在 chat 布局中
模型得分 0.275。

chat 布局会伤害 instruct 模型吗？它在 $k = 8$ 的那一行比纯文本低十个
百分点，五次抽取全部如此，且区间不包含
零，所以这个差异通过了我们的规则。这正是我们前面预告的情况：
这一行不支持关于布局的结论。它同时改变了两件事，
而第二件事正受到怀疑，因为 chat 提示带着那一行
刚刚误导了这个模型的指令。下一个表会显示，即使在八个示范之后，World 仍占
其预测的 42%。五次抽取也不能解决
剩下的问题。在四个示范时，差异符号相反，因为有一个
plain 提示崩溃了，而我们的区间和对五次抽取的重采样都无法知道
下一次抽取崩溃的频率有多高（练习
:exref:`ex_lm_prompting-draws`）。要得出结论，需要更多抽取，以及
一次只改变一件事的比较。

指令行中标签的顺序重要吗？zero-shot 的行只适用于
某一条特定的句子，所以我们改变它，先只做一点小改动：没有行、`SYSTEM`、
以及标签反转的 `SYSTEM`。第一个表跟踪 instruct
模型在 chat 布局中随 $k$ 的变化，并加上最常被预测的标签
及其预测份额，对于没有偏好的预测器，这个值是 0.25。第二个表把这三行
应用到两个模型在 $k = 0$ 的 plain 布局上。先读 $k = 0$ 的行，
暂时把没有指令行的那一块放一边。

```{.python .input #prompting-instruction-lines}
%%tab pytorch
def top(p):  # the most-predicted label and its share, over draws and items
    counts = np.bincount(p.ravel(), minlength=4)
    return NATURAL[counts.argmax()], counts.max() / counts.sum()

rows = []
for instr, line in INSTR.items():
    c = dict(model='instruct', layout='chat', instr=instr)
    for k in (0, 1, 4, 8):
        label, top_share = top(pred(**c, k=k))
        rows.append({'instruction': line, 'k': k,
                     'accuracy': correct(**c, k=k).mean(), 'top label': label,
                     'top share': top_share, **(compare(
                         correct(**c, k=k), correct(**c, k=0)) if k else {})})
print('instruct, chat layout; each k against k = 0 with the same line')
print_table(rows)
rows = []  # each line against none
for model, (instr, line) in itertools.product(MODELS, INSTR.items()):
    label, top_share = top(pred(model=model, k=0, instr=instr))
    acc = correct(model=model, k=0, instr=instr)
    rows.append({'model': model, 'plain, k = 0, instruction': line,
                 'accuracy': acc.mean(), 'top label': label,
                 'top share': top_share, **(compare(acc, correct(
                     model=model, k=0)) if instr else {})})
print('\nplain layout, k = 0; each line against none')
print_table(pd.DataFrame(rows).drop(columns='draws'))
```

把四个词的列表反过来，会改变 zero-shot instruct 模型的行为。
一条指令行下 World 占预测的 97.5%，另一条下占 73%，
后者中它被排在最后，准确率分别是 0.275 和 0.37。因此四个
示范带来的增益在一条指令行下是 44 个百分点，另一条下是 27 个百分点。像
“四个示范增加 40 个百分点”这样的说法，如果不说明
测量时用的是哪一行指令，就没有意义。示范会削弱指令行的拉力，但
不会消除它：即使有八个示范，World 仍然占预测的 42% 和 47%，
而实际上只有四分之一的项目是 World。

在 plain 布局中，base 模型在 `SYSTEM` 下获得 10.5 个百分点，而
反转列表时 5 个百分点的增益并不成立，因为区间
从 0 延伸到 10。instruct 模型则损失 37 和 19.5 个百分点。同一句话
帮助了一个检查点，却伤害了它的兄弟。

### 回答与偏好
:label:`subsec_lm_label_mass`

我们引用的这些准确率，哪些是模型的回答？Zero-shot
读出一直被当作基线，而上一个表中有一块
没有评论，即没有任何指令行的 chat 布局，它的准确率
看起来还不错。下一个表为我们用过的读出计算 200 个测试
项上的标签质量。对于带示范的提示，它只使用
抽取 0，并把准确率单独打印在一列
`accuracy (draw 0)` 中，因此这些条目与上面的五次抽取均值不同。
先读没有指令、也没有示范的三行。

```{.python .input #prompting-label-mass}
%%tab pytorch
MASS = [('base', 'plain', 0, 0), ('base', 'plain', 0, 1),
        ('base', 'plain', 4, 0), ('instruct', 'plain', 0, 0),
        ('instruct', 'plain', 0, 1), ('instruct', 'chat', 0, 0),
        ('instruct', 'chat', 0, 1), ('instruct', 'chat', 0, 2),
        ('instruct', 'chat', 4, 0), ('instruct', 'chat', 4, 1),
        ('instruct', 'chat', 8, 0)]
rows = []
for model, layout, k, instr in MASS:  # (model, layout, k, line)
    cond = dict(model=model, layout=layout, k=k, instr=instr,
                seed=0 if k else -1)  # k > 0: draw 0 only
    m, t = (base, tok) if model == 'base' else (inst, tok_i)
    texts = build_prompts(dict(COND, **cond), TEST_TITLES[ITEMS])
    if layout == 'chat':  # rendered as the reader renders it
        texts = [t.apply_chat_template(x, tokenize=False,
                                       add_generation_prompt=True,
                                       enable_thinking=False) for x in texts]
    _, ids = d2l.label_token_ids(t, texts, NATURAL)
    mass = label_mass(m, t, texts, ids)
    row = {'model': model, 'layout': layout, 'k': k,
           'instruction': INSTR[instr], 'mean mass': mass.mean(),
           'median mass': np.median(mass)}
    if not SMALL:  # the grid's accuracy for the same condition
        row['accuracy (draw 0)' if k else 'accuracy'] = correct(**cond).mean()
    rows.append(row)
print_table(rows)
```

没有指令行、也没有示范时，四个标签只占据
模型概率的 0 到 2%。因此，一直作为基线的 0.65
和 0.68 这两个 zero-shot 准确率，是模型本来不会写出的词之间的偏好。
它们是对偏好的可靠测量，相对它们的增益也是读出的增益。但它们不能
被当作会回答的模型的准确率。

没有指令行的 chat 布局中的 instruct 模型是极端情况。即使有八个示范，它的
标签质量仍低于 1%，所以那条曲线上的每一个点都是偏好。这样的曲线显示偏好如何随着
示范加入而移动。它说明不了模型会回答什么，
这就是我们没有读它的原因。

对于 base 模型，两种信息来源中的任一种都会把质量移到标签上：
只有指令行时是 0.84，只有四个示范时是 0.64。（:numref:`subsec_lm_label_reader` 中的第三个
是四条虚构标题上的平均值，
而这里是 200 个测试项上的平均值。）

最有启发的行是 $k = 0$ 且带有指令行的 instruct 模型。它们的质量在 0.55 到 0.7 之间，
所以这些读出多数情况下就是模型会写出的东西。它们的准确率在 0.275 到 0.37 之间，远低于
同一个模型在没有指令行的纯文本中表现出的 0.68 偏好。这里回答比偏好更差。标签质量
说明读出是不是模型的回答，但它不说明回答
好不好。两者都必须测量：每个读出旁边的质量，以及
一旦指令行或示范提高了质量后再次测量的准确率。

为什么是 World？我们可以说清原因不是什么。不是我们的读出，因为
模型生成时写的就是 World。不是这个词在
列表中的位置，因为把 World 排在最后时它仍占大多数预测。也不是
对话模板，因为 plain 布局表现出同样的偏好。剩下两件事，
而这两件事都是我们选的：句子本身，以及
让模型在回答前不能思考的那个开关。

下一个单元格在 chat 布局中的 instruct 模型上尝试这两者，不加
示范。它把指令行改写成另外三种方式：作为一个问题，作为
要求把标题分类到四个主题之一的请求，以及在该请求后面
加上“Answer with the topic only.”每个版本都以相同顺序写出四个标签，
标签仍像之前一样从下一个词元读取。
这三个新句子是我们试过的仅有的三个，表中都展示了。
然后单元格回到失败的那一行，打开思考，
让模型写最多 1,024 个词元。标签从
think 块之后的内容中提取，按照
:numref:`subsec_lm_grid` 中生成回复的规则：第一行必须是四个标签词之一。
每一行都与关闭思考的 `SYSTEM` 在相同的 200 个项目上比较。

```{.python .input #prompting-world-wordings}
%%tab pytorch
WORDINGS = {  # the instruction line in other words, all naming four labels
    'SYSTEM': SYSTEM,
    'which topic': 'Which topic does this news headline belong to: World, '
                   'Sports, Business or Tech?',
    'classify': 'Classify the news headline into one of four topics: '
                'World, Sports, Business or Tech.',
    'classify, topic only': 'Classify the news headline into one of four '
                            'topics: World, Sports, Business or Tech. '
                            'Answer with the topic only.'}
sel = np.arange(len(ITEMS)) if not SMALL else np.arange(0, len(ITEMS), 25)
titles, gold = list(TEST_TITLES[ITEMS][sel]), GOLD[sel]
chats = {name: [d2l.fewshot_prompt([], x, 'chat_multi', system=line)
                for x in titles] for name, line in WORDINGS.items()}
preds = {(name, 'off, read-out'): d2l.label_logprobs(
             inst, tok_i, c, NATURAL, batch_size=32, chat=True
         ).argmax(-1).numpy() for name, c in chats.items()}
replies = d2l.generate(inst, tok_i, chats['SYSTEM'], max_new_tokens=1024,
                       chat=True, enable_thinking=True, batch_size=50)
preds['SYSTEM', 'on, generated'] = np.array(  # the answer after </think>
    [answer(g.text.split('</think>')[-1]) for g in replies])
ref = (preds['SYSTEM', 'off, read-out'] == gold) * 1.0
rows = []
for (name, thinking), p in preds.items():
    acc = (p == gold) * 1.0
    label, top_share = top(p[p >= 0])
    rows.append({'instruction': name, 'thinking': thinking,
                 'accuracy': acc.mean(), 'top label': label,
                 'top share': top_share, **(compare(acc[None], ref[None])
                 if name != 'SYSTEM' or thinking[:2] == 'on' else {})})
print(f'instruct, chat layout, k = 0, {len(sel)} items; '
      'each row against SYSTEM with thinking off')
print_table(pd.DataFrame(rows).drop(columns='draws'))
p = preds['SYSTEM', 'on, generated']
cut = sum(g.finish_reason == 'length' for g in replies)
length = np.median([len(g.token_ids) for g in replies])
print(f'thinking on: {(p < 0).sum()} replies name no label by the rule, '
      f'{cut} reach 1,024 tokens,\n  median length {length:.0f} tokens')
del inst, replies  # not needed below
gc.collect()
torch.cuda.empty_cache()
```

这种崩溃需要两个条件同时成立：这句话，以及一个不被允许
思考的模型。改写成问题时，这一行并没有更好。它得分 0.31，
World 占预测的 85.5%，3.5 个百分点的差异区间
包含零。被要求分类时，同一个模型得分 0.605，而当它还被要求只给出主题时得分 0.635。
这比我们那一行高 33 和 36 个百分点，两个区间都没有低于 25。最大的变化根本不需要新
句子。打开思考后，失败的那一行得分 0.70，大约高出 42
个百分点，而且不再偏好任何标签：最常见的那个只占
给出标签的回复的略多于四分之一。0.70 是一个
下界，因为大约六分之一的回复按我们的规则没有给出标签，
因此算作错误。

所以，告诉聊天模型标签是什么这一做法仍然成立。当
指令行把任务表述为分类时它有效，当模型可以在
回答前推理时它也有效。失败的是一句话，被一个
必须用下一个词元做出承诺的模型读取。为什么“Name the topic”和“Which
topic”把这个检查点送向 World，而“Classify”不会，四个句子
无法告诉我们。

修复并不完整，也不是免费的。在两条写着
“Classify”的指令行下，World 仍然占预测的 44.5%，几乎是它在项目中所占份额的
两倍。而 0.6 到 0.64 的准确率落在这个模型没有任何指令行时表现出的
偏好范围内，在 chat 布局中是 0.575，
在纯文本中是 0.68。思考让每条标题的中位数代价接近 300 个生成词元，
而读出不生成任何词元。还要注意，这个单元格
没有打印新指令行的标签质量，所以按照我们自己的规则，我们还不知道
它们的读出是不是模型的回答（练习
:exref:`ex_lm_prompting-wording`）。

在我们任何人都可能写出的四句话里，有两句失败了。无论谁
写系统指令行，都应该测量它的效果。

## 对示范的敏感性

关于顺序和标签的实验回到两个模型的参考条件：
plain 布局中的八个示范，没有指令行，此时 base 模型得分 0.75，instruct 模型得分 0.77。

### 顺序
:label:`subsec_lm_order`

一个提示中的八个示范总要按某种顺序出现，而任务本身并没有规定哪种顺序。
对于每次抽取，我们把同样的八个示范按四种顺序评分。单元格报告每种顺序的准确率、
*flip rate*（翻转率），即两种顺序之间预测标签不同的测试项比例，
以及四种顺序上准确率的标准差。

这个标准差比偶然更大吗？同样的提示评分两次不会改变任何预测，所以这里说的偶然是另一种。
顺序可能改变单个预测，有的变好，有的变差，
但没有任何一种顺序整体更好，这时一次抽取的四个准确率
仍然会略有不同。函数 `order_null` 模拟了这个零
假设。它把每个项目的四个结果在各顺序之间打乱，这保留了
项目的难度，同时消除了顺序之间的系统性差异。
$p$ 值是 2,000 次打乱中标准差至少达到
观测值的比例。先读每个模型的 `pooled` 行。

```{.python .input #prompting-order}
%%tab pytorch
ORDER_ACC = {}
p_text = lambda p: '<0.001' if p < 0.001 else f'{p:.3f}'  # p >= 1/2001
for model in MODELS:
    C = np.stack([correct(model=model, order=o) for o in range(4)], 1)
    P = np.stack([pred(model=model, order=o) for o in range(4)], 1)
    acc = ORDER_ACC[model] = C.mean(-1)  # (draws, orders)
    table = pd.DataFrame(acc, columns=[f'order {o}' for o in range(4)])
    table['SD over orders'] = acc.std(1, ddof=1)
    table['flip rate'] = np.mean([(P[:, a] != P[:, b]).mean(-1) for a, b in
                                  itertools.combinations(range(4), 2)], 0)
    p_draws = [order_null(C[s:s + 1])[1] for s in range(len(C))]
    sd, p = order_null(C)  # pooled over draws
    table.loc['pooled'] = [*acc.mean(0), sd, table['flip rate'].mean()]
    table['p (null)'] = [p_text(v) for v in p_draws + [p]]
    print(f"{model}:\n{table.to_string(float_format='{:.3f}'.format)}")
    print(f'  SD over orders, mean over draws: {acc.std(1, ddof=1).mean():.3f}'
          f'; SD over draws, order 0: {acc[:, 0].std(ddof=1):.3f}')
```

顺序会改变大约八分之一的预测，base 模型为 13%，
instruct 模型为 12%。准确率移动较小，因为两个
方向的翻转会相互抵消：它在顺序上的标准差分别是 3.3 和 2.3 个百分点。
这比在抽取上汇总后打乱所产生的结果更大（$p < 0.001$
和 $p = 0.004$），因此在一次抽取内，某些顺序确实比另一些更好。
不过抽取之间差异很大。在抽取 3 中，base 模型在同样八个示例的四种顺序上从 0.655
变化到 0.78，而在抽取 2 中，它的各个顺序
无法区分。

每个块末尾给出了固定一个顺序时抽取之间的标准差，base 模型为 5.6
个百分点，instruct 模型为 2.2 个百分点。这是我们表格区间漏掉的
离散度。五次抽取太少，不足以判断
顺序和示范选择哪个更重要，练习
:exref:`ex_lm_prompting-order-draws` 会用各二十次来解决这个问题。

:citet:`Lu.Bartolo.Moore.ea.2022` 记录了这种敏感性，
:citet:`Zhao.Wallace.Feng.ea.2021` 将其中一部分追溯到 *recency*（近因性）：最后几个示范的标签会把预测拉向自己（练习
:exref:`ex_lm_prompting-recency`）。图中显示了全部四十个准确率。

```{.python .input #prompting-order-plot}
%%tab pytorch
x = [i + np.repeat(np.linspace(-0.3, 0.3, len(DRAWS)), 4) for i in (0, 1)]
d2l.plot(x, [ORDER_ACC[m].ravel() for m in MODELS], 'draws of each model',
         'accuracy at k = 8', legend=MODELS, fmts=('o', 'o'), figsize=(4, 3))
ax = d2l.plt.gca()
ax.set_xticks([0, 1], MODELS)
for i, m in enumerate(MODELS):  # draw means, then the model's mean
    ax.hlines(ORDER_ACC[m].mean(1), x[i][::4] - 0.05, x[i][::4] + 0.05,
              color=f'C{i}')
    ax.axhline(ORDER_ACC[m].mean(), color=f'C{i}', linestyle='--', lw=0.8)
```

每列点是一次抽取的四种顺序，横条标在它们的均值处，
虚线是两个模型的均值。列内的散布
只来自顺序。没有更多细节就引用的少样本准确率，
就是这些点中的一个。

### 标签正确性与标签词
:label:`subsec_lm_label_correctness`

示范会教会模型哪个标签对应哪个输入吗？如果会，
错误标签应该造成损害。:citet:`Min.Lyu.Holtzman.ea.2022` 报告说
随机标签几乎没有伤害，并得出结论：示范主要
传达格式、标签集合和输入类型。
:citet:`Wei.Wei.Tay.ea.2023` 发现这取决于模型大小：
大模型会跟随与标签词含义矛盾的标签，而
小模型不会。我们在 $k = 8$ 时运行这两项测试。

第一项测试中，八个标签里比例为 $\rho$ 的标签被替换为错误标签；
在 $\rho = 0.75$ 时，四个标签里只有一个是对的，与随机标签相同。第二项测试中，每个标签 $y$ 都被替换为 $\sigma(y)$，其中 $\sigma$ 是
四个类别的一个置换，不把任何类别留在原位。这样示范
就完全一致，但它们一致地与词义矛盾：
每条体育标题都被叫做，比如说，Business。我们把预测
分别对照真实标签 $y$ 和示范映射 $\sigma(y)$ 评分。

两项测试都分别用自然标签词和抽象词 `foo`、
`bar`、`baz`、`zip` 运行。使用抽象词时，模型只能从
输入和标签的配对中学习，而一致的重标只是给类别改名。
因此对照 $\sigma(y)$ 的准确率应该等于
$\rho = 0$ 时的准确率，这给了我们一个对照。

单元格打印准确率，并在下面打印差异及其
区间，我们只引用其中一部分。读输出时有两个注意点。
它把一致重标称为 `deranged`，取自不把任何元素留在原位的置换的名字，即错排。并且在下方表格中每个
模型的前两行里，`diff` 列保存的是准确率及其
区间。

```{.python .input #prompting-labels}
%%tab pytorch
RHOS = [0.0, 0.25, 0.5, 0.75, 1.0]
SIGMA_Y = np.stack([SIGMA[s][GOLD] for s in DRAWS])  # demonstrated labels
LABEL_ACC, rows, effects = {}, [], []
for model in MODELS:
    for words in WORDS:
        c = dict(model=model, words=words)
        sigma = (pred(**c, derange=True) == SIGMA_Y) * 1.0
        LABEL_ACC[model, words] = [correct(**c, rho=r).mean() for r in RHOS]
        LABEL_ACC[model, words, 'sigma'] = sigma.mean()
        rows.append({'model': model, 'words': words,
                     **dict(zip(map(str, RHOS), LABEL_ACC[model, words])),
                     'deranged vs y': correct(**c, derange=True).mean(),
                     'deranged vs sigma(y)': sigma.mean()})
        if words == 'natural':  # accuracies, each with its interval
            for name, v in (('y', correct(**c, derange=True)),
                            ('sigma(y)', sigma)):
                d, lo, hi = paired_ci(v.mean(0))
                effects.append({'model': model, 'effect': 'natural, '
                                f'deranged: accuracy against {name}',
                                'diff': d, 'lo': lo, 'hi': hi})
        else:  # the control: renaming abstract classes changes nothing
            effects.append({'model': model, 'effect': 'abstract: sigma(y) '
                            'deranged minus rho = 0', **compare(
                                sigma, correct(**c, rho=0.0))})
    drop = lambda w: (correct(model=model, words=w, rho=0.0) -
                      correct(model=model, words=w, rho=1.0))
    effects += [{'model': model, 'effect': f'drop rho 0 to 1, {w}',
                 **compare(drop(w), np.zeros_like(drop(w)))} for w in WORDS]
    effects += [
        {'model': model, 'effect': 'drop rho 0 to 1, abstract minus natural',
         **compare(drop('abstract'), drop('natural'))},
        {'model': model, 'effect': 'natural: rho = 0.75 minus k = 0',
         **compare(correct(model=model, rho=0.75),
                   correct(model=model, k=0))}]
print_table(rows)
print()
print_table(effects)
```

使用自然词时，随着标签被破坏，准确率下降。base 模型从
正确标签时的 0.75 降到 $\rho = 0.75$ 时的 0.63，再到每个
标签都错时的 0.45，总共下降 30 个百分点。instruct 模型下降 22 个百分点。所以
标签确实被读取了。

这与 Min 等人的结果如何一致？我们的数字支持他们说法的一半。
标签集合确实带来了大部分收益：一行写明
标签的指令，在没有任何示范的情况下，就给了 base 模型
八个正确示范所给的十个百分点
（:numref:`subsec_lm_template_match`）。但错误标签在这里并非无害。
当四个标签里有三个错时，就像随机标签一样，八个示范
并不比没有更好：相对 $k = 0$，base 模型的差异是 $-2$ 个百分点，
instruct 模型是 $-4.5$ 个百分点，区间都包含
零。这样的示范仍然展示了标签词和答案的形式。
如果这种展示值那一行指令带来的十个百分点，那么错误
标签的代价大致相同，两者抵消。

使用抽象词时，模型几乎学不到东西。八个正确
示范得到 0.31 和 0.335，只比猜测的 0.25 高几个百分点。
这是本节中关于这些模型从输入和标签配对本身能学到多少的最直接证据：从八个示例中，几乎
学不到什么。对照结果也一致，尽管它离猜测太近，几乎没有变化空间：把重标提示对照 $\sigma(y)$ 评分只改变
准确率 1 个百分点和 0 个百分点，区间分别为 $-3$ 到 5 和 $-5$ 到
5.5。

自然词的一致重标给出了本节最清晰的结果之一。
当八个示范一致地把体育叫做
Business 时，模型仍然对大约一半的项目给出真实标签
（0.51 和 0.52），而按示范映射回答的只有约 15%，比随机猜测还少。
在 17 亿参数规模下，标签词的含义大多压过了八个相反的一致示例，这与 Wei 等人
对小模型的发现一致。图中，空心标记表示按 $\sigma(y)$ 评分的重标提示。

```{.python .input #prompting-labels-plot}
%%tab pytorch
keys = [(m, w) for m in MODELS for w in WORDS]
names = [f'{m}, {w}' for m, w in keys]
d2l.plot(RHOS, [LABEL_ACC[key] for key in keys], 'fraction of wrong labels',
         'accuracy', legend=names, xlim=(-0.05, 1.12), ylim=(0, 1),
         fmts=('C0-o', 'C0--s', 'C1-o', 'C1--s'), figsize=(4.5, 3))
ax = d2l.plt.gca()
ax.legend(names, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2)
ax.axhline(0.25, color='gray', linestyle=':')  # chance
for i, (m, w) in enumerate(keys):  # derangement, scored against sigma(y)
    ax.plot([1.06], [LABEL_ACC[m, w, 'sigma']], 'os'[i % 2], mfc='none',
            color=f'C{i // 2}', markersize=8)
```

圆点是自然词，方块是抽象词，虚线
是猜测的准确率。空心圆点落在它下面。要说这些模型从示范中学会了任务，
有些勉强。
它们是被告知了这是什么任务。

### 上下文校准
:label:`subsec_lm_calibration`

提示可以在读取查询之前就偏向某个标签。单个示范
只展示一个标签而没有其他标签，靠后的示范比靠前的权重更大，
而且有些标签词本身就更常见。
:citet:`Zhao.Wallace.Feng.ea.2021` 提出测量这种偏好并
消除它。

这个想法只需三行。假设读出的行为像一个后验，它
把来自标题 $x$ 的证据与提示其余部分诱导出的先验 $\pi(y)$ 结合起来，

$$\log p(y \mid x) = \log q(x \mid y) + \log \pi(y) - \log Z(x),$$

其中 $q(x \mid y)$ 衡量标题与标签 $y$ 的匹配程度，而 $Z(x)$
负责归一化。现在把标题换成一个没有内容的输入 $x_0$，例如
`N/A`。如果这样的输入与每个标签都同样匹配，即 $q(x_0 \mid y) = c$，那么
读出就返回先验，
$\log p(y \mid x_0) = \log \pi(y) + \textrm{const}$。这是论证中大胆的一步，
我们会检验它。从第一个
等式中减去先验，得到

$$
\log p_\textrm{cal}(y \mid x) = \log p(y \mid x) - \log p(y \mid x_0) + \textrm{const},
$$
:eqlabel:`eq_lm_ctx_calibration`

这就是均匀先验下的后验。取两个标签，
$p(\cdot \mid x) = (0.6, 0.4)$，$p(\cdot \mid x_0) = (0.8, 0.2)$。比值
为 $(0.75, 2)$，归一化后得到 $(0.27, 0.73)$。提示强烈偏向
第一个标签，以至于它的 0.6 概率反而成了支持
第二个标签的证据，预测因此翻转。

除以先验就是 :numref:`subsec_label-shift-correction` 中标签偏移的校正，
这里应用于预测，把提示的先验作为源分布，均匀分布作为目标。这个名字不应
与 :numref:`sec_classification` 中的校准混淆，后者
问的是分类器的置信度是否与其准确率匹配。
`d2l.calibrate_labels` 实现了 :eqref:`eq_lm_ctx_calibration`。它对
几个无内容输入的对数概率取平均，我们把
得到的标签分布称为 *content-free prior*（无内容先验）。

```{.python .input #prompting-calibrate}
%%tab pytorch
#@save
def calibrate_labels(logprobs, content_free_logprobs):
    """Contextual calibration: subtract the mean log-probabilities (M, L)
    of content-free inputs from logprobs (N, L) and renormalize over the
    L labels; one content-free input may be given as an (L,) row. The
    mean is taken in log space; Zhao et al. (2021) average the
    probabilities instead."""
    logprobs = torch.as_tensor(logprobs)
    cf = torch.as_tensor(content_free_logprobs)
    if cf.ndim not in (1, 2) or cf.shape[-1] != logprobs.shape[-1]:
        raise ValueError(f'content-free log-probabilities {tuple(cf.shape)}'
                         f' are not (M, {logprobs.shape[-1]}) or '
                         f'({logprobs.shape[-1]},)')
    return torch.log_softmax(logprobs - cf.reshape(-1, cf.shape[-1]).mean(0),
                             dim=-1)
```

我们把它应用到 plain 布局中 $k = 0$、1 和 4 的两个模型上，用
`N/A`、空字符串和 `[MASK]` 代替标题。第一个表
给出校准前后的准确率，第二个表给出最常
预测标签的份额，平衡预测时应为 0.25。

```{.python .input #prompting-calibrate-grid}
%%tab pytorch
LP, n = ['lp0', 'lp1', 'lp2', 'lp3'], len(ITEMS)
item_boot = np.random.default_rng(0).integers(0, n, (2000, n))
draw_top_share = lambda p: (p[..., None] == np.arange(4)).mean(-2).max(-1)
CAL, acc_rows, share_rows = {}, [], []  # CAL: (before, after) predictions
for model, k in itertools.product(MODELS, (0, 1, 4)):
    v = torch.tensor(grid_values(LP, IDS, model=model, k=k))
    before = v[:, :n].argmax(-1).numpy()  # (draws, items)
    after = torch.stack([d2l.calibrate_labels(d[:n], d[n:])
                         for d in v]).argmax(-1).numpy()
    CAL[model, k] = before, after
    acc_rows.append({'model': model, 'k': k,
                     'before': (before == GOLD).mean(),
                     'after': (after == GOLD).mean(),
                     **compare((after == GOLD) * 1.0, (before == GOLD) * 1.0)})
    change = draw_top_share(after) - draw_top_share(before)  # per draw
    lo, hi = np.percentile((draw_top_share(after[:, item_boot]) -
                            draw_top_share(before[:, item_boot])).mean(0),
                           [2.5, 97.5])
    same = (np.sign(change) == np.sign(change.mean())).sum()
    share_rows.append({'model': model, 'k': k,
                       'before': draw_top_share(before).mean(),
                       'after': draw_top_share(after).mean(),
                       'change': show({'diff': change.mean(), 'lo': lo,
                                       'hi': hi, 'draws': 'n/a' if k == 0
                                       else f'{same}/{len(change)}'})})
print('accuracy, before and after calibration')
print_table(acc_rows)
print('\nshare of the most-predicted label, before and after calibration')
print_table(share_rows)
```

单个示范会让预测变得偏斜。一个标签占据了 base 模型 52% 的
预测和 instruct 模型 44% 的预测，而
校准在我们的五次抽取中都把两者拉回到大约三分之一。没有
示范时，本来就没有类似的不平衡需要消除。在 $k = 4$ 时，
校准对 instruct 模型起了相反作用：它最喜欢的标签的
份额从 36% 上升到 42%，变化区间为 2
到 9 个百分点，五次抽取中有四次同号。校正既可以消除偏好，也可以
增加偏好。

平衡不等于准确率。第一个表中只有一行通过我们的规则，即
$k = 1$ 时的 instruct 模型，增益为 3 个百分点，区间为 0.5 到 6，
五次抽取中有四次一致。base 模型更大的平均增益
只在两次抽取中同号。下一个表逐抽取查看 $k = 1$：单个示范的标签、
无内容先验给它的概率，以及校准前后
预测落到它上面的份额。

```{.python .input #prompting-calibrate-draws}
%%tab pytorch
rows = []
for model in MODELS:
    v = torch.tensor(grid_values(LP, IDS, model=model, k=1))
    before, after = CAL[model, 1]
    for s in DRAWS:
        y = TRAIN_Y[DRAW[s][0]]  # the one demonstrated label
        prior = v[s, n:].mean(0).softmax(-1)  # as calibrate_labels uses it
        rows.append({'model': model, 'draw': s, 'demo': NATURAL[y],
                     'prior of demo': prior[y].item(),
                     'acc. before': (before[s] == GOLD).mean(),
                     'acc. after': (after[s] == GOLD).mean(),
                     'share before': (before[s] == y).mean(),
                     'share after': (after[s] == y).mean()})
print('k = 1, by draw; share: of the predictions, the demonstrated label')
print_table(rows)
```

校准前，示范标签吸引了 41% 到 65% 的
预测。在十行中的九行里，无内容先验给那个标签的概率在 0.74
到 0.98 之间，减去它会过度校正。对于 base
模型，示范标签最终只占 7% 到 17% 的预测，低于
它应得的四分之一，每次抽取都是如此。这里大胆的那一步失败了：无内容
输入并不是中性的。一个没东西可读的模型，会比面前放着真实标题时
更容易照抄它见过的那个标签。因此
$q(x_0 \mid y)$ 偏向示范标签，我们减去的先验
太强了，练习 :exref:`ex_lm_prompting-calibration` 会推导其
后果。

因此，上下文校准是对明显偏斜提示的一种校正，需要通过校准前后预测标签的份额来检查。
平衡的示范能消除原因，这更好。

## 上下文学习与权重更新

### 在上下文中复制
:label:`subsec_lm_icl_copying`

模型使用上下文时到底在做什么？有一种机制我们很熟悉。在
:numref:`sec_what-attention-computes` 中，一个两层块模型补全了它从未见过的随机
模式。它的 *induction head*（归纳头）会关注当前词元上一次出现后面的那个词元，并把它复制过来
（:numref:`subsec_unseen-patterns`），这种头在大型语言
模型中也会形成（:numref:`subsec_induction-larger-models`）。我们用那里用过的测试在发布模型中寻找它们的
特征：一个重复一次的随机词元序列。

我们知道该期待什么。无论模型预测什么，它对从 $V$ 个词元中均匀抽取的目标的期望交叉熵至少是目标的熵 $\log V$。这个词表有 $V = 151{,}643$ 个普通词元，
任何模型在第一次出现时的平均损失都不可能低于 11.93 nat，而预期文本的模型会高于这个值。在第二次出现时，一个会复制的模型
应该接近零。

```{.python .input #prompting-induction}
%%tab pytorch
V = tok.vocab_size  # ordinary tokens; the ids above are special or padding
assert V == min(tok.added_tokens_decoder)
seq = torch.randint(0, V, (32, 64), generator=torch.Generator().manual_seed(0))
X = torch.cat([seq, seq], 1)[:8 if SMALL else 32]
losses = []
for chunk in X.split(8):  # the full logits of 8 sequences at a time
    chunk = chunk.to(base.device)
    with torch.inference_mode():
        logits = base(input_ids=chunk, use_cache=False).logits[:, :-1]
        losses.append(F.cross_entropy(logits.float().transpose(1, 2),
                                      chunk[:, 1:], reduction='none').cpu())
loss = torch.cat(losses)  # loss[:, j]: predicting token j + 1
first, second = loss[:, :63].mean(1), loss[:, 64:].mean(1)  # without 64
print(f'{len(X)} sequences of 2 x 64 tokens; bound ln {V:,} = '
      f'{math.log(V):.2f} nats')
for name, v in (('first copy', first), ('second copy', second)):
    print(f'{name}: {v.mean():.2f} nats per token (SD over sequences '
          f'{v.std():.2f})')
```

第一次出现的代价是每词元 14.25 nat，如预期高于下界，
第二次是 0.33 nat，相当于在 151,643 个词元中选对的
几何平均概率约为 0.7。除了上下文，没有任何东西能告诉模型接下来是什么。

在 :numref:`tab_induction-evidence` 的证据层级中，这是
最弱的行为证据：它表明模型在复制，但没有指出
执行复制的组件。:numref:`sec_lm_interpretability` 中的练习
:exref:`ex_lm_interp_induction` 会去寻找这些头。我们已经在任务内部看到过同样的行为，当时
单个示范的标签占据了 41% 到 65% 的预测。

对一条新标题分类需要的不只是复制，因为正确标签
必须从上下文中的标签里选出来。预训练语言模型是否通过类似于在示范上做一步梯度下降的方式来做到这一点——
单个线性注意力头就能计算这种更新（:numref:`sec_what-attention-computes` 的练习
:exref:`ex_what-attention-computes-in-context-regression`）——仍有争议
:cite:`Oswald.Niklasson.Randazzo.ea.2023,Shen.Mishra.Khashabi.2024`。我们不讨论机制，而是比较过程：把相同的带标注示例
分别交给上下文学习和显式权重更新，看哪种
预测更好。

### 冻结特征上的探针
:label:`subsec_lm_icl_vs_probe`

使用预训练模型的最简单权重更新，是让模型本身
保持不变。*probe*（探针）是拟合到冻结模型计算出的特征上的线性分类器。
我们的探针刻意保持简单。它的特征是 base 模型对一条没有任何提示包裹的标题产生的最后隐藏状态，
在词元上取平均并标准化。在这些特征上，它拟合一个带 L2
惩罚的逻辑回归。层和惩罚都没有调参。

```{.python .input #prompting-probe-def}
%%tab pytorch
def features(model, tokenizer, titles, batch_size=64):
    """Mean-pooled last hidden states of the titles alone, (n, d) fp32."""
    out = []
    for i in range(0, len(titles), batch_size):
        enc = tokenizer(list(titles[i:i + batch_size]), padding=True,
                        return_tensors='pt').to(model.device)
        pos = (enc.attention_mask.cumsum(-1) - 1).clamp(min=0)
        with torch.inference_mode():
            h = model.model(**enc, position_ids=pos,
                            use_cache=False).last_hidden_state.float()
        m = enc.attention_mask.unsqueeze(-1).float()
        out.append(((h * m).sum(1) / m.sum(1)).cpu())
    return torch.cat(out).numpy()

def probe_accuracy(X_train, y_train, X_test, y_test):
    """Accuracy and log-probabilities of a logistic-regression probe on
    standardized features (L2, C = 1) fit to the labeled examples."""
    scale = StandardScaler().fit(X_train)
    probe = LogisticRegression(C=1.0, max_iter=2000).fit(
        scale.transform(X_train), y_train)
    logp = probe.predict_log_proba(scale.transform(X_test))
    assert logp.shape[1] == 4, 'every class needs a labeled example'
    return (logp.argmax(1) == y_test).mean(), logp
```

存储的网格保存了探针在每次抽取下 4 到 64 个
示例时的预测，这些示例与示范使用的是相同标题，另外还有 256 个示例的情况。其中一次拟合会实时重复。

```{.python .input #prompting-probe}
%%tab pytorch
K_PROBE = [4, 8, 16, 32, 64, 256]
if RERUN:  # every draw and size; completes the regenerated grid
    test_x, rows = features(base, tok, TEST_TITLES[ITEMS]), []
    for s in DRAWS:
        train_x = features(base, tok, TRAIN_TITLES[DRAW[s]])
        for k in K_PROBE:
            _, logp = probe_accuracy(train_x[:k], TRAIN_Y[DRAW[s][:k]],
                                     test_x, GOLD)
            cond = dict(COND, layout='none', k=k, seed=s)
            rows += [head(cond, 'probe') + [i, *r, int(r.argmax()), 1]
                     for i, r in zip(ITEMS, logp)]
    pd.concat([grid, pd.DataFrame(rows, columns=COLS)]).to_csv(
        RERUN_PATH, index=False, float_format='%.6g')
    grid = read_grid(RERUN_PATH)
    with open(RERUN_PATH, 'rb') as f:
        sha1 = hashlib.sha1(f.read()).hexdigest()
    print(f'{RERUN_PATH}: {len(grid):,} rows, sha1 {sha1}')
    m = matched(grid, registered, 'probe')
    print(f'probe: {(m.pred == m.pred_old).sum():,} of {len(m):,} '
          'predictions as registered')
elif not SMALL:  # one fit, live: the 16 demonstrations of draw 0
    train_x = features(base, tok, TRAIN_TITLES[DRAW[0]])  # batched as above
    acc, logp = probe_accuracy(train_x[:16], TRAIN_Y[DRAW[0][:16]],
                               features(base, tok, TEST_TITLES[ITEMS]), GOLD)
    same = (logp.argmax(1) == pred(exp='probe', layout='none', k=16)[0]).sum()
    print(f'probe, draw 0, 16 examples: accuracy {acc:.3f}; {same} of '
          f'{len(ITEMS)} predictions as registered')
else:
    print('probe, draw 0, 16 examples: accuracy '
          f'{correct(exp="probe", layout="none", k=16)[0].mean():.3f}\n'
          '(the registered 1.7B run; without a GPU the probe is not fit)')
```

在抽取 0 的 16 个示范下，探针达到 0.565，并复现了
它存储的预测。图中把探针放在三条上下文学习
曲线旁边，后面的表在相同数量的带标注示例下比较 base
模型的上下文学习准确率与探针。

```{.python .input #prompting-icl-vs-probe-plot}
%%tab pytorch
series = {'base, ICL (plain)': (K_BASE, dict(model='base')),
          'instruct, ICL (chat)': (K_INST, dict(model='instruct',
                                                layout='chat', instr=1)),
          'instruct, ICL (plain)': (K_INST, dict(model='instruct')),
          'base, probe': (K_PROBE, dict(exp='probe', layout='none'))}
acc = [np.array([correct(**c, k=k).mean(1) for k in ks])  # (k, draws)
       for ks, c in series.values()]
at = lambda ks: np.log2(np.maximum(ks, 0.5))  # a log2 axis, 0 at the left
d2l.plot([at(ks) for ks, _ in series.values()], [a.mean(1) for a in acc],
         'labeled examples', 'accuracy', legend=list(series),
         ylim=(0.25, 0.85), fmts=[f'C{i}-o' for i in range(4)],
         figsize=(5, 3.2))
ticks = sorted(set(K_BASE + K_PROBE))
ax = d2l.plt.gca()
for i in (0, 3):  # the range over draws: base ICL and the probe
    ks = list(series.values())[i][0]
    ax.fill_between(at(ks), acc[i].min(1), acc[i].max(1), color=f'C{i}',
                    alpha=0.15, lw=0)
ax.set_xticks(at(ticks), [str(k) for k in ticks])
ax.legend(list(series), loc='lower center', bbox_to_anchor=(0.5, 1.0),
          ncol=2);  # above the axes, clear of the curves
```

```{.python .input #prompting-icl-vs-probe-table}
%%tab pytorch
rows = [{'examples': k, **compare(correct(k=k), correct(
    exp='probe', layout='none', k=k))} for k in K_PROBE[:-1]]
print('ICL (base, plain) minus probe, at equal labeled data')
print_table(rows)
print(f'probe at 256: '
      f'{correct(exp="probe", layout="none", k=256).mean():.3f}')
```

线条是五次抽取的均值，阴影带显示 base 模型上下文学习曲线和探针在
抽取上的范围。instruct 模型 chat 曲线最左边的点是依赖指令行的 zero-shot 读出。
在我们能比较的每个规模上，上下文学习都领先这个
探针，而且五次抽取全部如此。它在四个示例时领先 36.5 个百分点，在 16 个示例时领先 17 个百分点。在 32 和 64 个示例时仍然领先 7 个百分点，
区间大约为 2 到 11。差距缩小了，但没有闭合。在 256 个
示例时，探针达到 0.76，也就是提示在四到
八个示例时的准确率。在更好特征上调过参的探针想必会更接近，但我们
没有尝试。

差距的原因不难看出。提示从模型对 Sports 这个词的
了解出发。探针从零开始，必须从少量点中在大约两千维里找到
四个方向。另一端，长上下文模型在数百或数千个
示范上还能继续改进 :cite:`Agarwal.Singh.Zhang.ea.2024`，而我们的 64 只是刚刚
触及这个区间。

这个比较是在相同带标注数据量下进行的，但代价远不相等。
示范每次查询都会被重新处理，而探针的示例只在
拟合时处理一次。最后一个单元格统计每次查询的提示
词元数，以及它们在 :numref:`sec_kv-cache` 的键--值缓存中占用的内存，
该缓存为 28 层中每层 8 个
键--值头的每个词元存储一个键和一个值。

```{.python .input #prompting-cost}
%%tab pytorch
cfg = base.config  # K and V of every layer, per token, in bf16 as served
kv_bytes = (cfg.num_hidden_layers * 2 * cfg.num_key_value_heads *
            cfg.head_dim * torch.bfloat16.itemsize)
probe_tokens = np.mean(n_tokens(tok, list(TEST_TITLES[ITEMS])))  # headline
rows = []
for k in K_BASE:
    cond = dict(COND, k=k, seed=-1 if k == 0 else 0)
    t = np.mean(n_tokens(tok, build_prompts(cond, TEST_TITLES[ITEMS])))
    rows.append({'k': k, 'tokens per query': t, 'vs probe': t / probe_tokens,
                 'KV cache (MB)': t * kv_bytes / 1e6})
table = pd.DataFrame(rows)
table.insert(2, 'vs k = 0', table['tokens per query'] / table.iloc[0, 1])
print(f'probe: {probe_tokens:.1f} tokens per query; KV cache {kv_bytes:,} '
      'bytes per token in bf16')
print_table(table, digits=1)
```

一条标题有 10 个词元，这就是探针前向传播读取的全部内容。
一个 16-shot 提示大约有 290 个词元，是 30 倍，并占用 34 MB
缓存；在 64-shot 时，它有一千多个词元和 133 MB。这是在
从头计算每个提示的服务器上的代价。示范是
所有查询共享的前缀，因此服务器可以只计算一次它们的键和值，
之后一次查询的代价大约只是它自己的词元（练习
:exref:`ex_lm_prompting-prefix-cache`）。

以示范为条件不会改变任何权重，而且每次
查询都会重复。探针改变一个小分类器的权重，而让模型
保持原样。微调则改变模型本身。对于少量带标注
示例和少量查询，提示是正确的工具，而且优势明显。对于
有数百个带标注示例和大量查询的固定任务，拟合
分类器能达到 8-shot 提示的准确率，而且运行便宜得多。

### 少样本分数的范围

那么，少样本分数到底衡量什么？得出的数字属于
所有输入它的东西：检查点、模板及其思考
开关、指令行、示范、示范的数量和顺序、
标签词，以及读取答案的方式。报告应该说明所有这些，
在抽取和顺序上取平均，并且只在相同
提示下比较模型。除了最后一项，我们已经改变了所有这些。除了两次与生成回复的比较，
本节中的每个数字都来自一个下一个词元，
限制在我们事先知道的四个词上，而且模型的思考
是关闭的。大多数任务没有这种形式的答案：它们的选项是完整
句子，或者答案是生成的，或者模型本应在
回复前推理。我们唯一一次让模型推理时，它的准确率从
0.275 升到了 0.70。读取答案的方式如何改变分数，是
:numref:`sec_lm_scoring` 的问题。

## 小结

提示以词元 id 的形式到达模型，对于聊天模型，模板
选择这些 id，甚至包括关闭思考的那四个词元。可以通过将 softmax 限制在标签词上，从下一个词元读取标签，
而标签质量说明这个读出是模型的回答，还是只是它在不会写出的词之间的
偏好。在两个 17 亿参数的检查点上，一个空 think 块的四个词元把 base 模型
从 0.77 拉到了随机猜测，而一行指令对一个检查点抵得上八个示范，
却误导了它的兄弟。这个兄弟在指令行改成“Classify”后恢复了，
或者在被允许思考后恢复了。示范
首先教会的是答案的形式，仅靠顺序就改变了八分之一的预测，
而且大多无法压过标签词的含义。在
相同带标注数据量下，上下文学习在最多 64 个示例内击败了普通线性探针，
但每次查询的词元数是它的许多倍。

## 练习

1. **成对差异的样本量。** 两个条件在
   相同的 $n$ 个项目上评分。它们的预测在 15% 的
   项目上正确性不同，准确率相差 3 个百分点。
    1. 证明成对差异的标准误差接近
       $\sqrt{0.15/n}$，并求出 95% 半宽
       $1.96 \sqrt{0.15/n}$ 等于 3 个百分点差异时的 $n$。
    1. 如果两个条件在不同项目上评分，每个
       准确率都接近一半，那么同样的半宽
       每个条件需要多少个项目？
    1. 计算本节 200 个项目的成对半宽，并
       与表格中的区间比较。顺序或布局的效应要多大，
       200 个项目才能确定它？

1. **上下文校准，细看。** 假设
   $\log p(y \mid x) = \log q(x \mid y) + \log \pi(y) - \log Z(x)$。
    1. 把 :eqref:`eq_lm_ctx_calibration` 中的常数写成对
       标签的求和。它依赖于 $x$ 吗？它能改变预测吗？
    1. 假设无内容输入携带证据，
       $q(x_0 \mid y) = c(y)$。证明校准后的分布
       保留了偏置 $-\log c(y)$。:numref:`subsec_lm_calibration` 的逐抽取表中
       哪些行看起来像这样的偏置？
    1. 校准给 logits 加上每类一个常数。证明
       它无法修正这样一个项目：其证据项
       $q(x \mid y)$ 本身就把错误标签排在第一位。
    1. `d2l.calibrate_labels` 对无内容输入的
       对数概率取平均，而 :citet:`Zhao.Wallace.Feng.ea.2021`
       对概率取平均。构造两个标签上的两个无内容分布，
       使得两种平均对 $p(\cdot \mid x) = (0.6, 0.4)$ 给出不同的
       预测。哪一种平均会被
       一个自信的无内容输入主导？
   :exlabel:`ex_lm_prompting-calibration`

1. [code] **逐抽取查看。** 本节的表格对五次
   抽取取平均。所有部分都在存储的网格上运行，无需 GPU。
    1. 在 :numref:`subsec_lm_num_demos` 中，instruct 模型的抽取 0
       在 $k = 4$ 时只预测了四个标签中的两个。一次抽取的提示
       是嵌套的，因此在 plain 布局中跟踪这次抽取从 $k = 1$
       到 $k = 16$，并列出它的准确率和预测标签。
       第一个标签在哪个 $k$ 消失，提示在哪个 $k$
       恢复？base 模型读取相同的
       示范。它会在同一个 $k$ 处卡住吗？
    1. 对于 plain 布局中的两个模型，分别计算每次抽取从
       $k = 0$ 到 $k = 4$ 的增益。去掉
       抽取 0 后重新计算两种增益的
       差异及其成对区间。$-0.11$ 的平均差异中有多少是这一次抽取造成的？
    1. `compare` 的区间重采样项目并固定五次抽取。
       写一个 bootstrap，先有放回地重采样抽取，
       再重采样项目。把它应用到 $k = 8$ 时 instruct 模型 chat 布局与 plain 布局的比较（:numref:`subsec_lm_template_match`），以及
       $k = 4$ 时同样的比较，此时有一个 plain 提示崩溃了。在哪个
       $k$ 处区间现在跨过零？在 $k = 8$ 时它仍然不包含
       零。为什么这并不表明 plain 文本是该模型更好的布局？
   :exlabel:`ex_lm_prompting-draws`

1. [code] **质量去了哪里。** 标签质量说明标签占据了多少
   概率，但没说明剩下的由什么占据。
    1. 对于 :numref:`subsec_lm_label_reader` 中的四个 4-shot 提示，
       杯赛决赛后标签占据 0.89 的概率，
       另外三条标题后最多 0.16。打印 base 模型在每个提示的 `Topic:` 之后最可能的十个
       下一个词元。哪些词元占据了四个标签
       缺少的概率？换别的标签词会收集到更多吗？
    1. 对 chat 布局中的 instruct 模型打印同样的列表，
       针对四条没有示范的标题，分别带 `SYSTEM`
       行和不带它。不以标签开头的回复是如何
       开头的？
    1. 把四个示范作为助手轮次加入，但去掉指令行。
       在 :numref:`subsec_lm_label_mass` 中，这类
       提示的标签质量低于 1%。模型开始写什么？把
       提示末尾的空 think 块去掉，再比较。
   :exlabel:`ex_lm_prompting-mass`

1. [code] **指令行的措辞。** ● :numref:`subsec_lm_label_mass` 中改写
   指令行的单元格留下了三个
   问题。它在完成后删除了 instruct 模型，所以
   在那之前完成操作。
    1. 为四种措辞中的每一种计算 200 个测试项上的
       标签质量，就像标签质量表对 `SYSTEM` 所做的那样。
       哪些读出是模型的回答？
    1. 把写着
       “Classify”的那一行中的标签顺序反转。使用 `SYSTEM` 时，反转它们让 World 的份额从 97.5% 变为 73%。它 44.5% 的份额会怎样变化，
       准确率呢？给出成对区间。
    1. 打开思考时，大约六分之一的回复按规则没有给出标签。
       阅读这些回复。它们写了什么来代替
       标签词？如果规则更宽松，其中有多少会被算作
       正确？为什么这样的规则必须在读回复之前就定下来？
   :exlabel:`ex_lm_prompting-wording`

1. [code] **逐位置复制。** :numref:`subsec_lm_icl_copying` 中的实验对每次复制的损失取平均，
   并忽略了第二次复制的第一个词元。
    1. 为什么没有模型能预测那个词元？
    1. 绘制全部 127 个被预测词元的平均损失随位置的变化。
       第二次复制到第几个词元时损失降到 1 nat 以下，
       为什么不会立即下降？
    1. 追加第三次复制。它比第二次更便宜吗？用
       8 个和 256 个词元的序列重复实验，并描述第二次复制的代价
       如何依赖于模式长度。

1. [code] **前缀缓存。** ● 少样本提示的示范
   是所有查询共享的前缀。
    1. 对于抽取 0 的 16-shot plain 提示，检查每个提示的词元 id
       是否都以前缀的词元 id 开头。前缀必须在哪个
       字符处结束才能保证这一点？
    1. 用 `use_cache=True` 在前缀上运行一次 base 模型，
       保留返回的 `past_key_values`，把它们扩展到批次
       大小，然后从缓存的前缀计算 200 个测试
       项的标签对数概率。检查预测是否与
       `d2l.label_logprobs` 相同，以及对数概率
       差异是否不超过 :numref:`subsec_lm_label_reader` 检查中
       批处理带来的差异。
    1. 用 `d2l.Benchmark` 对两条路径计时，并把加速比
       与本节最后一个表中 $k = 16$ 和 $k = 0$ 的提示词元比
       较。是什么限制了加速比？
   :exlabel:`ex_lm_prompting-prefix-cache`

1. [code] **近因性。** ● 对于每次抽取和每个类别 $c$，把
   八个示范重排，使类别 $c$ 的两个示范排在最后，然后用 plain 布局的 base
   模型对 200 个测试项和三个无内容输入评分。
    1. 类别 $c$ 的预测份额比把类别 $c$ 的两个示范排在最前时
       高多少？给出成对区间。
    1. 应用 `d2l.calibrate_labels`。超出部分消失了吗，
       准确率变化了吗？近因性是
       :eqref:`eq_lm_ctx_calibration` 意义上的先验吗？
   :exlabel:`ex_lm_prompting-recency`

1. [code] **顺序对抗抽取。** ●● 一个报告的 8-shot 准确率是某一次
   抽取的某一种顺序。对于 plain 布局中的 base 模型，对 200 个
   测试项评分 20 次八示范抽取，每次 20 种随机顺序。
    1. 估计抽取之间准确率的方差和同一次抽取各顺序之间的方差，
       各自给出对抽取和顺序做 bootstrap 的区间，并减去仅由项目
       采样贡献的部分。
    1. 哪一个更大？报告应该在多少次抽取和顺序上取平均，
       才能使来自这两个来源的平均准确率标准误差低于一个百分点？
    1. 对 20 次抽取中的每一次重复 :numref:`subsec_lm_order` 的置换检验。
       有多少比例的抽取 $p$ 低于 0.05？
   :exlabel:`ex_lm_prompting-order-draws`

1. [extended] **为 base 模型设计更好的提示。** ●● base 模型
   在 plain 布局、八个示范下得分 0.75。设计一个提示，
   以新抽取确认的幅度超过它。你可以
   改变布局（:numref:`subsec_lm_formats` 中的 `qa` 和 `chat_single`
   是起点）、格式字符串、
   指令行、标签词和顺序，但不能改变
   示范。在抽取 0 到 4 上开发提示，并在
   之前没有看过的五次抽取上报告，并说明为什么需要这种
   分离。报告每个提示的准确率及成对区间、
   标签质量，以及每次查询的提示词元数。
   :exlabel:`ex_lm_prompting-layout`
<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §18.3]{.kicker}

提示与上下文学习<br>**对话模板 · 读取标签 · 示范 · 顺序与标签 · 校准 · 探针**
:::
:::

::: {.slide title="四个已解示例改变 base 模型写出的内容"}
[问题]{.kicker}

Qwen3-1.7B-Base 是一个 **base 模型**：只训练来预测下一个词元。

| 提示 | base 模型续写为 |
|---|---|
| `What is the topic of this news headline?` `Local team wins cup final` | `The topic of this news headline is a local team winning a` |
| 四个已解标题，然后 `Headline: Local team wins cup final` `Topic:` | `Sports`，然后它自己写的另一个标题 |

- 提示中的已解示例是 **demonstrations**（示范）。从中获得任务而不改变权重，就是 **in-context learning（上下文学习，ICL）**。
- 在 200 条测试标题上，没有示范时只有 1 条回复是标签词。
  有四个示范时，83% 是标签词，65.5% 是正确的。

::: {.d2l-note .warn}
模型续写的是词元模式。分数有多少是由这个模式决定的？
:::
:::

::: {.slide title="学完这组幻灯片，你将能够"}
[目标]{.kicker}

- 把对话模板读成模型收到的词元 id；
- 从一个下一个词元读取标签，并检查它背后的标签质量；
- 设计一个成对的少样本实验并读懂其区间；
- 说明示范的数量、顺序、标签以及一行指令如何影响准确率；
- 校正提示的标签先验，并在相同带标注数据下比较提示与探针。

**贯穿示例：** 标题“Local team wins cup final”、四个主题
（World、Sports、Business、Tech）、200 条 AG News 标题，以及两个
17.2 亿参数的检查点。Qwen3-1.7B-Base（**base**）只训练来
预测下一个词元。Qwen3-1.7B（**instruct**）在此基础上进一步接受
对话和指令训练。
:::

::: {.slide title="提示是分数首先依赖的东西"}
[它在全书中的位置]{.kicker}

::: {.cols .vc}
::: {.col}
| 动作 | 章节 |
|---|---|
| 打开检查点 | 使用 Hugging Face 的预训练模型 |
| | 用本书自己的代码加载发布检查点 |
| 测量它 | **提示与上下文学习** |
| | 语言模型评分 |
| | 评测套件、裁判与误差条 |
| 内部与外部 | 可解释性 |
| | API 背后的模型 |
:::

::: {.col .narrow}
- **使用：** 已发布检查点的固定加载器和贪心生成器。
- **略过：** 多词元答案、回答前推理、微调。
:::
:::
:::

::: {.slide title="聊天模型读取词元 id，而模板选择它们"}
[提示作为词元序列]{.kicker}

![](../img/mdl-lm-pretrained-chat-template.svg){width=100%}

**chat template**（对话模板）是随分词器一起提供的程序，它把带角色的消息转换成词元，并用 **generation prefix**（生成前缀）
`<|im_start|>assistant\n` 打开回复。**thinking**（思考）是在回答前放在 think 块中的推理；`enable_thinking=False` 会写入一个空块。
:::

::: {.slide title="默认思考状态属于每个模板文件"}
当 `enable_thinking` 未给出时，`<|im_start|>assistant\n` 后面跟什么，
以我们的两个检查点和 Qwen3.5 系列的两个模型为例：

| 模板所属 | 续写为 | 默认思考 |
|---|---|---|
| Qwen3-1.7B | 无 | 是 |
| Qwen3-1.7B-Base | 无 | 是 |
| Qwen3.5-2B | `<think>\n\n</think>\n\n` | 否 |
| Qwen3.5-4B | `<think>\n` | 是 |

设置 `enable_thinking=False` 时，四者都以空块结尾。

::: {.d2l-note .rule}
显式传入 `enable_thinking`。base 模型附带的是其
兄弟模板的一个版本：这一列描述的是文件，而不是一个从未被教过思考的模型。
:::
:::

::: {.slide title="通过读取一个下一个词元，语言模型变成分类器"}
[读取标签]{.kicker}

$$p(y \mid x) = \frac{\exp(z_{t_y})}{\sum_{y'} \exp(z_{t_{y'}})}$$

- $x$：提示中的标题。$t_y$：标签 $y$ 对应词的第一个词元。$z_t$：下一个位置上词元 $t$ 的 logit。求和只遍历
  标签。这就是 **read-out**（读出）。
- **Label mass**（标签质量）：完整 softmax 分给标签词元的总概率。公式把它除掉了。
- 四个已解标题后接杯赛决赛：Sports 0.999，标签质量
  为 0.89。

::: {.d2l-note}
重新归一化的分布无论原本有多少概率，总和都为一。
:::
:::

::: {.slide title="一个标签词是两个不同的词元"}
| 词 | `Topic:` 之后的 id | 换行之后的 id |
|---|---|---|
| World | 4337 | 10134 |
| Sports | 13180 | 40979 |
| Business | 8025 | 22727 |
| Tech | 17374 | 34097 |

- 词元带有前导空格：两种提示之间没有共享的 id。
- 提示以 `Topic:` 结尾：杯赛决赛的标签质量为 0.89，另外三条
  标题为 0.11 到 0.16。我们自己输入空格：0.000。
- 数据集的类别名 `Sci/Tech` 是三个词元，因此标签词
  是 `Tech`。
:::

::: {.slide title="检查：这些读出中哪些是模型的回答？"}
[检查]{.kicker}

一个没有示范的提示：一行写明四个标签，
然后是“Local team wins cup final”。

@!prompting-template-mismatch

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** 只有 instruct 的行。base 的行建立在
0.000 和 0.02 的标签质量上：这是模型不会写出的词之间的偏好。instruct 模型的贪心回复写的是 `World`：这个回答是它自己的，但它是错的。
:::
:::
:::

::: {.slide title="一组示范有四种布局"}
[少样本提示]{.kicker}

| 布局 | 一个示范 | 提示结尾 |
|---|---|---|
| `plain` | `Headline: …` `Topic: Sports` | `Topic:` |
| `qa` | `Q: …` `A: Sports` | `A:` |
| `chat_multi` | 一轮用户消息，然后一轮助手消息 `Sports` | 生成前缀和 think 块 |
| `chat_single` | 纯文本，放在一条用户消息里 | 生成前缀和 think 块 |

- $k$ 个示范构成 $k$-shot 提示。没有示范就是 zero-shot。
- 在 `chat_multi` 中，查询的答案跟在空 think 块之后，
  而示范答案不是。
- 分隔符、空格和大小写会让准确率移动很多个百分点（Sclar 等，
  2024）。
- 下文中，**plain** 指 `plain`，**chat** 指关闭思考的 `chat_multi`。
:::

::: {.slide title="每次比较都是成对的：相同 200 个项目，五次抽取"}
[实验设计]{.kicker}

::: {.cols .vc}
::: {.col}
| 因素 | 取值 |
|---|---|
| 模型 | base、instruct |
| 布局 | plain、chat、无 think 块的 chat |
| 示范数 $k$ | 0、1、2、4、8、16、32、64 |
| 指令行 | 无、写明标签、标签反转 |
| 顺序 | 同八个示范的 4 种顺序 |
| 标签 | 部分错误；重标；自然词或抽象词 |
:::

::: {.col .narrow}
- 200 条 AG News 测试标题，每类 50 条。
- **draw**（抽取）：一次随机选择示范。5 次抽取。
- 200 个项目上的非成对区间：$\pm 7$ 个百分点。成对时，只有两个提示结果不同的项目才增加噪声。
:::
:::

::: {.d2l-note .rule}
效应：成对差异的 95% bootstrap 区间不包含 0，
且 5 次抽取中有 4 次同号。区间重采样项目，而不是抽取。
:::
:::

::: {.slide title="示范首先教会的是答案的形式"}
[示范数量]{.kicker}

| base 模型，plain 布局 | $k = 0$ | $k = 4$ | $k = 8$ | $k = 64$ |
|---|---|---|---|---|
| 四个标签上的读出，准确率 | 0.65 | 0.76 | 0.75 | 0.79 |
| 生成，回复是标签词 | 0.005 | 0.83 | | |
| 生成，精确匹配 | 0.005 | 0.655 | | |

- 读出，0 到 4：+0.11，区间 0.06 到 0.15。64 相对 8：+0.045，
  区间 0.01 到 0.08。
- 读出问的是模型更偏好哪个标签。生成问的是它是否
  会说出标签。
- 在 $k = 0$ 时，四个标签的概率不到 2%。

::: {.d2l-note}
四个示范：读出约提高 10 个百分点，生成则从几乎没有
标签词变为约三分之二的正确回复。
:::
:::

::: {.slide title="空 think 块的四个词元把 base 模型拉到随机猜测"}
[模板]{.kicker}

base 模型，8 个示范：

| 提示 | 准确率 |
|---|---|
| 纯文本 | 0.75 |
| 对话模板，空 think 块 | 0.26 |
| 对话模板，默认结尾 | 0.77 |

- 0.26 就是在四个标签中猜测。
- 没有 think 块时，模板没有代价：相对纯文本 +0.03，
  区间 $-0.01$ 到 0.06。
- base 模型能读懂 chat 布局。但它从未被教过
  `<think>\n\n</think>\n\n` 是什么意思：用纯文本提示它。
:::

::: {.slide title="一行指令帮助 base 模型，却误导它的兄弟"}
[指令]{.kicker}

无示范，plain 布局，读出准确率：

| 指令行 | base | instruct |
|---|---|---|
| 无 | 0.65 | 0.68 |
| "Name the topic of each news headline: World, Sports, Business or Tech." | 0.755 | 0.31 |
| 同上，标签反转 | 0.70 | 0.485 |

- base：仅这一行就等于 8 个示范（0.747）。
- instruct，chat 布局：按标签顺序为 0.275 或 0.37。`World` 占
  其预测的 97.5% 或 73%。
- 为什么是 `World`？不是读出（模型确实写了它），不是它在
  列表中的位置，也不是模板。剩下的是句子本身，以及思考。
:::

::: {.slide title="改写措辞或允许思考后，instruct 模型又能分类了"}
instruct 模型，chat 布局，无示范；“…”代表“World,
Sports, Business or Tech”。

| 指令行 | 思考 | 准确率 | 最常预测 |
|-----------------------------------------------|-------|-------|------------|
| "Name the topic of each news headline: …" | 关 | 0.275 | World，97.5% |
| "Which topic does this news headline belong to: …?" | 关 | 0.31 | World，85.5% |
| "Classify the news headline into one of four topics: …" | 关 | 0.605 | World，44.5% |
| 同上，然后 "Answer with the topic only." | 关 | 0.635 | World，44.5% |
| "Name the topic of each news headline: …" | 开 | 0.70 | Business，27% |

- 关：标签就是下一个词元。开：think 块之后回复的第一行。
- “Classify”：+33 和 +36 个百分点。思考：+42，但中位数接近
  300 个生成词元。

::: {.d2l-note .rule}
告诉聊天模型它的标签有效。但一句话就能破坏它：测量
系统指令行的效果。
:::
:::

::: {.slide title="标签质量说明读出是谁的回答，而不是回答是否正确"}
无示范，plain 布局：200 条标题上的平均标签质量，以及
读出准确率。

| 指令行 | base：质量 | 准确率 | instruct：质量 | 准确率 |
|---|---|---|---|---|
| 无 | 0.016 | 0.65 | 0.008 | 0.68 |
| 写明标签 | 0.84 | 0.755 | 0.685 | 0.31 |

- 低质量：模型不会写出的词之间的偏好。它也可能
  很有根据。
- 高质量：模型的回答。对于 instruct 模型，这个回答反而是
  两者中更差的那个。
- instruct，chat 布局，无指令行：即使有 8 个
  示范，质量仍低于 0.01。有指令行和 4 个示范：0.99（一次抽取）。

::: {.d2l-note .rule}
把标签质量打印在读出旁边。提高它之后，再次测量准确率。
:::
:::

::: {.slide title="检查：3 个百分点半宽需要多少项目？"}
[检查]{.kicker}

两个提示在 15% 的项目上正确性不同，准确率相差 3 个百分点。
如果两个提示在相同项目上评分，需要多少项目才能得到 3 个百分点的 95% 半宽？如果在不同项目上呢？

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** 成对：$1.96\sqrt{0.15/n} = 0.03$ 得到 $n \approx 640$。
非成对，准确率接近一半：$1.96\sqrt{0.5/n} = 0.03$ 给出
每个提示 $n \approx 2{,}100$。200 个成对项目的半宽
是 5 个百分点。
:::
:::
:::

::: {.slide title="仅顺序就改变了八分之一的预测"}
[对示范的敏感性]{.kicker}

::: {.cols .vc}
::: {.col}
- 同样 8 个示范的 4 种顺序，共 5 次抽取（点列）。
- 两种顺序之间翻转的预测：13%（base），12%（instruct）。
  同样提示评分两次则没有翻转。
- 顺序上准确率的标准差：0.033 和 0.023，大于
  没有顺序更好时的情况（结果在顺序间打乱，$p \le 0.004$）。
- base 模型的一次抽取：0.655 到 0.78。
:::

::: {.col .fig}
@!prompting-order-plot
:::
:::
:::

::: {.slide title="错误标签损害准确率，但词义胜过八个示例"}
::: {.cols .vc}
::: {.col .fig .big}
@!prompting-labels-plot
:::

::: {.col}
- 自然词，所有标签都错：$-0.30$（base），$-0.22$（instruct）。
- 四个标签中三个错：8 个示范的增益消失了。Min 等
  （2022）发现随机标签几乎没有伤害。
- 抽象词如 `foo`：最好也只有 0.31 和 0.335。猜测：0.25。
- 每个标签换成固定的另一个（空心圆）：真实标签在
  一半项目中正确，示范标签只在 0.16（base）、0.14（instruct）中正确。
:::
:::
:::

::: {.slide title="上下文校准除掉提示的标签先验"}
[校准]{.kicker}

读出是来自标题 $x$ 的证据 $q$ 乘以提示其余部分诱导的先验 $\pi$，
再加归一化项 $Z$：

$$\log p(y \mid x) = \log q(x \mid y) + \log \pi(y) - \log Z(x)$$

假设一个无内容输入 $x_0$（如 `N/A`）返回先验（下一张幻灯片检验这一点）。减去它：

$$\log p_\textrm{cal}(y \mid x) = \log p(y \mid x) - \log p(y \mid x_0) + \textrm{const}$$

::: {.d2l-note}
$p(\cdot \mid x) = (0.6, 0.4)$ 和 $p(\cdot \mid x_0) = (0.8, 0.2)$ 给出
比值 $(0.75, 2)$ 和校准后 $(0.27, 0.73)$。预测翻转
（Zhao 等，2021）。
:::
:::

::: {.slide title="校准能平衡单示范提示；准确率未必随之提高"}
一个示范，plain 布局：

| | base | instruct |
|---|---|---|
| 最常预测标签的份额，校准前 | 0.52 | 0.44 |
| 校准后 | 0.35 | 0.33 |
| 准确率，校准前 | 0.64 | 0.70 |
| 校准后 | 0.71 | 0.73 |
| 准确率上升的抽取数 | 5 次中的 2 次 | 5 次中的 4 次 |

- 在 10 次抽取中的 9 次里，无内容先验给示范标签
  0.74 到 0.98：比它对真实标题的拉力更大。
- 校准过度校正：该标签在 base
  模型的预测中降到 7% 到 17%。

::: {.d2l-note .rule}
平衡的示范能消除原因。
:::
:::

::: {.slide title="发布模型会复制重复的随机序列"}
[上下文学习]{.kicker}

32 个 64 个均匀随机词元的序列，每个重复一次，通过
base 模型：

@!prompting-induction

- 第一次出现：对于 $V = 151{,}643$ 个等可能词元，没有模型的平均损失能低于 $\log V = 11.93$ nat。
- 第二次出现：0.33 nat，正确词元的几何平均概率约为 0.7。
- 任务中也有同样的行为：单个示范的标签占据 41% 到
  65% 的预测。

::: {.d2l-note}
行为证据：模型从上下文中复制。没有识别出具体组件。
:::
:::

::: {.slide title="提示在最多 64 个示例内都击败普通探针"}
[提示还是探针]{.kicker}

::: {.cols .vc}
::: {.col .fig}
@!prompting-icl-vs-probe-plot
:::

::: {.col}
- **Probe**（探针）：对冻结 base 模型仅处理标题时的平均隐藏状态拟合线性分类器。
- 线：5 次抽取的均值。带：它们的范围。
- 提示（蓝）减去探针（红）：4 个示例时 0.365，16 个时 0.17，64 个时 0.07
  （区间 0.03 到 0.11）。
- 在 256 个示例时，探针达到 0.76，与 8-shot 提示相当。
:::
:::

::: {.d2l-note}
提示从模型对 Sports 这个词的了解出发。探针从零开始。
:::
:::

::: {.slide title="16-shot 提示的词元代价是探针的 30 倍"}
探针只读取标题本身，10 个词元。提示每次查询都要重新读取它的 $k$
个示范。

| $k$ 个带标注标题 | 每次查询提示词元数 | 相对探针的 10 个词元 | KV 缓存 |
|---|---|---|---|
| 0 | 15 | 1.5 | 1.8 MB |
| 4 | 90 | 9 | 10 MB |
| 16 | 293 | 29 | 34 MB |
| 64 | 1,163 | 117 | 133 MB |

- 每个词元的缓存：28 层中 8 个宽度为 128 的头的键和值，
  $2 \cdot 28 \cdot 8 \cdot 128$ 个 2 字节数。
- 示范是所有查询共享的前缀。缓存一次后，一次
  查询的代价大约只是它自己的词元。
:::

::: {.slide title="检查：提示还是探针？"}
[检查]{.kicker}

情况 A：12 条带标注标题和 50 次查询。情况 B：2,000 条带标注
标题和每天一百万次查询。每种情况用哪种方法？

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** A：提示。在 16 个示例时探针落后 17 个百分点，
而 50 次查询让更长的提示代价很低。B：拟合分类器。256 个示例时探针已经匹配 8-shot 提示，而且它每次查询只读 10
个词元，而不是几百个。
:::
:::
:::

::: {.slide title="总结"}
- 提示就是词元 id。模板选择它们，而空 think 块的四个词元把 base 模型从 0.77 拉到 0.26。
- 从一个下一个词元读取的标签需要正确的标签词元和
  标签质量。质量低时，它是偏好，不是回答。
- 四个示范：读出 +10 个百分点，生成精确匹配从 0 到 0.655。
  一行指令：base 模型 +10 个百分点，instruct 模型 $-37$ 个百分点，直到指令行写成“Classify”或
  模型可以思考。
- 顺序翻转八分之一的预测。词义胜过八个
  一致示例。校准平衡单示范提示。
- 提示在最多 64 个带标注示例内击败普通探针，但 16-shot 时词元数是 30 倍。

**下一节：** 在不同的答案读取方式下看同样的模型。
:::
