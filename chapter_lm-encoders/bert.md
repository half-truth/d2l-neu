# Pretrained Encoders
:label:`sec_lm_bert`

上一章通过提示解码器来为新闻标题分类
（:numref:`sec_lm_prompting`）。凭提示中的几个已解出的示例，解码器
胜过了用相同样例拟合的分类器，但它每读一条标题都要
重读那些示例。现在假设任务不再止于两百条标题。一个客服团队每小时按
主题分拣上万条消息，几个月下来，积累起数千条带标注的消息。
我们要继续用提示，还是能让模型从这些标注中学一次，
然后低成本地为源源不断的消息分类？

:numref:`sec_transformer` 中的双向编码器指出了一个答案。
它学会了从两侧预测被遮住的字节，为此它在每个位置计算出一个
描述其周围文本的向量。BERT
:cite:`Devlin.Chang.Lee.ea.2018` 在子词词元和数十亿词上训练了
同类模型。随后它为每个任务加上一个小层，
即任务的 *头*，并在任务的带标注样例上短暂训练全部
权重，这一步称为 *微调*。每个任务一个头，它在
其当时的专用模型之上赢得了整整一套语言任务。这类
约有一亿参数的编码器，如今仍在过滤器、标注器和搜索引擎中承担着
大量例行的文本分类工作。本节
我们加载一个已发布的编码器，为三个任务分别微调，
并在同样的条目上测量它何时胜过提示式解码器，以及
代价是什么。

我们要测量哪些任务？我们选一个解码器实际上已经
见过的任务，和一个必须从示例中习得其规则的任务。
情感随处可见于解码器预训练的文本中：SST-2
:cite:`Socher.Perelygin.Wu.ea.2013` 收录了标注为正面或负面的影评
句子。*自然语言推理* 则不然。在 MNLI
:cite:`Williams.Nangia.Bowman.2018` 中，每个条目将一个 *前提* 与一个
*假设* 配对，若前提蕴含假设则标注为 *蕴含*，若排除假设则标注为
*矛盾*，否则为 *中立*。一个标签从哪里结束、下一个从哪里开始，是
数据集标注者的约定。按主题给消息分类则介于两者之间。
第三个任务
CoNLL-2003 :cite:`TjongKimSang.DeMeulder.2003` 为一组新闻句子中的每个名称标注其
类型。它需要每个词一个标签，而提示只有把标注后的句子重新写一遍才能
给出。

```{.python .input #bert-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #bert-extras}
%%tab pytorch
import copy
import json
import pandas as pd
import time
import transformers
import zipfile
from safetensors.torch import load as load_safetensors
from safetensors.torch import save as save_safetensors
from seqeval.metrics import f1_score as seqeval_f1
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
```

编码器是 ModernBERT-base :cite:`Warner.Chaffin.Clavie.ea.2024`，于
2024 年发布；解码器是 Qwen3-1.7B，即
:numref:`sec_lm_prompting` 的指令模型。接下来四个单元是设置，可以
略读。与上一章一样，昂贵的计算结果只算一次并存储，
这里是在一块 RTX 4090 上约一小时。运行本 notebook 会读取它们，并把其中的一小部分
重新计算作为检查。环境变量 `D2L_RERUN` 命名要完整重新计算的结果。

```{.python .input #bert-config}
%%tab pytorch
ENC, DEC = 'answerdotai/ModernBERT-base', 'Qwen/Qwen3-1.7B'
GPU = torch.cuda.is_available()
SMALL = not GPU  # the CPU path: stored results, shorter live checks
ARTIFACTS = {  # name: (registered key, the file a regeneration writes)
    'bert-sweep': ('lm-enc-bert-sweep-v2', 'lm-enc-bert-sweep.json'),
    'bert-ckpt': ('lm-enc-modernbert-mnli-v1', 'lm-enc-modernbert-mnli.zip'),
    'bert-tagging': ('lm-enc-bert-tagging-v2', 'lm-enc-bert-tagging.json'),
    'bert-decoder': ('lm-enc-bert-decoder-v1', 'lm-enc-bert-decoder.json')}
RERUN = d2l.lm_rerun(ARTIFACTS)  # D2L_RERUN: the results to regenerate
assert 'bert-ckpt' not in RERUN or 'bert-sweep' in RERUN, \
    'the sweep run writes the checkpoint: D2L_RERUN=bert-sweep'
RERUN |= {'bert-ckpt'} if 'bert-sweep' in RERUN else set()
assert GPU or not RERUN, 'regenerating the results needs a GPU'
N_MNLI, N_SST = (250, 1000, 4000, 16000), (100, 500, 2000, 8000)
SEEDS, SHOTS, LRS = (0, 1, 2), (0, 4, 8), (2e-5, 5e-5, 8e-5, 1.5e-4)
MAXLEN = {'mnli': 128, 'sst2': 64}
N_EVAL = {'mnli': 2000, 'sst2': 872}  # validation items every model scores
N_CARVE, N_HYP, EPOCHS, BATCH = 2000, 5000, 2, 32
MIN_STEPS = 300  # optimizer steps of the smallest runs (more epochs)
SIZES = {'mnli': N_MNLI, 'sst2': N_SST}
LABELS = {'mnli': ('entailment', 'neutral', 'contradiction'),
          'sst2': ('negative', 'positive')}
LIVE = (dict(n=250, items=200, dec_items=8, tag_train=1000, tag_items=500)
        if SMALL else dict(n=1000, items=2000, dec_items=2000,
                           tag_train=None, tag_items=None))  # None: all
CONTEXT = 256  # tokens of a tagging window: a sentence and its neighbours
VERBAL = {'mnli': ('yes', 'maybe', 'no'), 'sst2': ('negative', 'positive')}
FMT = {'mnli': '{x}\nAnswer: {y}', 'sst2': 'Review: {x}\nSentiment: {y}'}
DRAWS = {0: 1, 4: 1, 8: 3}  # demonstration sets per shot count
N_POOL, MIN_WORDS = 1000, {'mnli': 1, 'sst2': 8}  # demonstrations: the pool
CONFIG = {  # what each result is made with; reading one checks it
    'bert-sweep': dict(model=ENC, revision=d2l.HF_ENCODER_REVISIONS[ENC],
                       sizes=SIZES, seeds=SEEDS, lrs=LRS, maxlen=MAXLEN,
                       epochs=EPOCHS, min_steps=MIN_STEPS, batch=BATCH,
                       n_carve=N_CARVE,
                       n_hyp=N_HYP, head='pretrained dense and norm'),
    'bert-tagging': dict(model=ENC, revision=d2l.HF_ENCODER_REVISIONS[ENC],
                         context=CONTEXT, lrs=LRS, seeds=SEEDS,
                         n_carve=N_CARVE, epochs=EPOCHS, batch=BATCH,
                         lr='best mean span F1 of the seeds on the carve, '
                         'with neighbours; then trained on all'),
    'bert-decoder': dict(model=DEC, revision=d2l.HF_REVISIONS[DEC],
                         shots=SHOTS, draws=DRAWS, fmt=FMT, verbal=VERBAL,
                         norm='token', n_pool=N_POOL, min_words=MIN_WORDS,
                         demos='label round-robin, one slice per draw')}

def result_path(name):
    """The file this run regenerates for name, else the stored one."""
    key, file = ARTIFACTS[name]
    return d2l.lm_artifact(key, file if name in RERUN else None)

def read_result(name):
    """The results of name, checked against this notebook's settings."""
    with open(result_path(name)) as f:
        result = json.load(f)
    assert result['config'] == json.loads(json.dumps(CONFIG[name])), \
        f'{name} was made with other settings: D2L_RERUN={name}'
    return result

print(pd.DataFrame({'model': [ENC, DEC], 'revision': [
    d2l.HF_ENCODER_REVISIONS[ENC][:12], d2l.HF_REVISIONS[DEC][:12]]},
                   index=['encoder', 'decoder']))
print(f'GPU: {GPU}; regenerating: {", ".join(sorted(RERUN)) or "none"}')
```

`HF_ENCODER_REVISIONS` 将编码器固定到某个提交，就像
:numref:`sec_lm_hf_models` 固定解码器那样。

```{.python .input #bert-revisions}
%%tab pytorch
#@save
HF_ENCODER_REVISIONS = {
    'answerdotai/ModernBERT-base': '8949b909ec900327062f0ebf497f51aef5e6f0c8'}
```

这些数据集同样被固定，与四个已存储的结果放在一起。

```{.python .input #bert-data-hub}
%%tab pytorch
#@save
# Several of these files share a name: fetch them with d2l.download_keyed
d2l.DATA_HUB['glue-mnli-train'] = (
    'https://huggingface.co/datasets/nyu-mll/glue/resolve/'
    'bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/mnli/'
    'train-00000-of-00001.parquet',
    '29c714bf5419e6a351ba0fc979f000dcc1ccf671')
d2l.DATA_HUB['glue-mnli-validation-matched'] = (
    'https://huggingface.co/datasets/nyu-mll/glue/resolve/'
    'bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/mnli/'
    'validation_matched-00000-of-00001.parquet',
    '190b5f94bc4126d3747a817da7c0da9df619dfbc')
d2l.DATA_HUB['glue-sst2-train'] = (
    'https://huggingface.co/datasets/nyu-mll/glue/resolve/'
    'bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/sst2/'
    'train-00000-of-00001.parquet',
    '12cd5d3347611f133d19fd975afe391fa457553f')
d2l.DATA_HUB['glue-sst2-validation'] = (
    'https://huggingface.co/datasets/nyu-mll/glue/resolve/'
    'bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/sst2/'
    'validation-00000-of-00001.parquet',
    'bc4155c5b85fcdda2784ea3154a9cfd00bf2009a')
d2l.DATA_HUB['conll2003-train'] = (
    'https://huggingface.co/datasets/tner/conll2003/resolve/'
    'b18612dee0007b1f7129731dbf2f5f2ed4039ad3/dataset/train.json',
    '09a4703c703992a75087ece5b5eab2e0621b0590')
d2l.DATA_HUB['conll2003-valid'] = (
    'https://huggingface.co/datasets/tner/conll2003/resolve/'
    'b18612dee0007b1f7129731dbf2f5f2ed4039ad3/dataset/valid.json',
    '3f9256142388f6da88b2269541fab5b8dbfe49f0')
d2l.DATA_HUB['conll2003-labels'] = (
    'https://huggingface.co/datasets/tner/conll2003/resolve/'
    'b18612dee0007b1f7129731dbf2f5f2ed4039ad3/dataset/label.json',
    'd4fd1344c9af2613a3094dd2c84ff594e5215af0')
d2l.DATA_HUB['lm-enc-bert-sweep-v1'] = (  # D2L_RERUN=bert-sweep, RTX 4090
    d2l.LM_DATA_URL + 'lm-enc-bert-sweep-v1.json',
    '06440f0e5acbd7b91deb6b66f8402f8bea8d6155')
d2l.DATA_HUB['lm-enc-bert-sweep-v2'] = (  # at least 300 steps per run
    d2l.LM_DATA_URL + 'lm-enc-bert-sweep-v2.json',
    'e1ceabe56f1d40d2a71e3ef6a4ccb9dbc6d2d220')
d2l.DATA_HUB['lm-enc-modernbert-mnli-v1'] = (  # its MNLI checkpoint, bf16
    d2l.LM_DATA_URL + 'lm-enc-modernbert-mnli-v1.zip',
    '36365804df9df70b812f52595ee6d092639285c1')
d2l.DATA_HUB['lm-enc-bert-tagging-v1'] = (  # sentences alone, lr 5e-5
    d2l.LM_DATA_URL + 'lm-enc-bert-tagging-v1.json',
    'f0f0f41d18ed997462891d0c6dece556ad57b680')
d2l.DATA_HUB['lm-enc-bert-tagging-v2'] = (  # D2L_RERUN=bert-tagging
    d2l.LM_DATA_URL + 'lm-enc-bert-tagging-v2.json',
    'f527097b8650ace236226a4cda001fd99b5fce79')
d2l.DATA_HUB['lm-enc-bert-decoder-v1'] = (  # D2L_RERUN=bert-decoder
    d2l.LM_DATA_URL + 'lm-enc-bert-decoder-v1.json',
    '22b140629d3aa486a601068dce61b8a0f0301beb')
```

`load_encoder` 加载一个固定的编码器，可以不带头或带头，并报告
哪些权重未被使用、哪些从随机开始。

```{.python .input #bert-load-encoder}
%%tab pytorch
#@save
def load_encoder(model_id, revision=None, *, head=None, num_labels=None,
                 dtype=torch.bfloat16, device=None, attn_implementation='sdpa',
                 padding_side=None):
    """A pinned encoder from the Hugging Face Hub and its tokenizer, in eval
    mode: the bare model (head=None), or with a masked-token head ('mlm'), a
    sequence classifier ('seq_cls') or a token classifier ('token_cls');
    the pin comes from HF_ENCODER_REVISIONS, then HF_REVISIONS."""
    import logging
    import transformers
    revision = revision or d2l.HF_ENCODER_REVISIONS.get(
        model_id, d2l.HF_REVISIONS.get(model_id))
    if revision is None:
        raise KeyError(f'{model_id} is not pinned: pass revision=')
    auto = {None: transformers.AutoModel,
            'mlm': transformers.AutoModelForMaskedLM,
            'seq_cls': transformers.AutoModelForSequenceClassification,
            'token_cls': transformers.AutoModelForTokenClassification}[head]
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    extra = {} if num_labels is None else {'num_labels': num_labels}
    report = logging.getLogger('transformers.modeling_utils')
    quiet = lambda record: 'LOAD REPORT' not in record.getMessage()
    report.addFilter(quiet)  # its key table; the summary below replaces it
    try:
        model, info = auto.from_pretrained(
            model_id, revision=revision, dtype=dtype, use_safetensors=True,
            attn_implementation=attn_implementation, output_loading_info=True,
            **extra)
    finally:
        report.removeFilter(quiet)
    model = model.to(device)
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_id, revision=revision)
    if padding_side is not None:
        tokenizer.padding_side = padding_side
    model.revision = revision
    print(f'{model_id}@{revision[:12]}: {type(model).__name__}\n    '
          f'{dtype}, {device}, attention '
          f'{model.config._attn_implementation}')
    for what, keys in (('not used', info['unexpected_keys']),
                       ('new, at random', info['missing_keys'])):
        if keys:
            print(f'    {what}: {", ".join(sorted(keys))}')
    return model.eval(), tokenizer
```

我们先在 MNLI 上看看答案。在 16,000 个带标注的配对上微调的
编码器，与用 8 个已解示例提示的 Qwen3-1.7B，在同样的 2,000 个
验证配对上相遇。准确率是三个训练种子和三组已解示例上的
平均。

```{.python .input #bert-opening}
%%tab pytorch
if RERUN & {'bert-sweep', 'bert-decoder'}:
    print('regenerating: the table reads the stored results')
else:
    sweep, decoder = read_result('bert-sweep'), read_result('bert-decoder')
    y = np.array(sweep['eval']['mnli']['label'])
    mnli_runs = [r for r in sweep['runs'] if r['task'] == 'mnli']
    n = max(r['n'] for r in mnli_runs)
    enc = np.mean([np.mean(np.array(r['pred']) == y) for r in mnli_runs
                   if r['n'] == n])  # the mean over seeds
    dec = np.mean([np.mean(np.array(p) == y)  # over demonstration draws
                   for p in decoder['pred']['mnli']['8']])
    print(pd.DataFrame({
        'labeled examples': [n, 8], 'accuracy': [enc, dec],
        'ms per 1,000 examples': [sweep['timing']['mnli'],
                                  decoder['timing']['mnli']['8']]},
        index=[f'{ENC.split("/")[1]}, fine-tuned ({len(SEEDS)} seeds)',
               f'{DEC.split("/")[1]}, 8 shots ({DRAWS[8]} draws)']).round(
        {'accuracy': 3, 'ms per 1,000 examples': 0}).to_string())
```

编码器正确分类了 0.84 的配对，解码器为 0.63，而编码器
耗时约为后者的百分之一。看这些数字，选择似乎很容易。然而这一比较
并不公平：编码器从 16,000 个带标注的配对中学习，解码器从
8 个中学习。本节余下部分将构建编码器在这张表中的那一行，然后追问
这张表留下了什么开放问题。编码器需要多少标注才能
超过解码器？

## 已发布的掩码词元编码器
:label:`subsec_lm_bert_encoder`

### 词元向量

ModernBERT 是放大到规模的 :numref:`sec_transformer` 编码器：一叠
不带因果掩码的 transformer 块，用子词词元代替字节，22 个块
代替 4 个，以及两万亿词元的预训练文本。
我们从存在过的最小实验开始，把一个前提和一个假设传给它，
不戴任何头。

```{.python .input #bert-raw}
%%tab pytorch
encoder, tok = d2l.load_encoder(ENC, dtype=torch.float32)  # fp32: trained
dev = next(encoder.parameters()).device
pair = tok('A man plays a guitar on stage.', 'Someone is making music.',
           return_tensors='pt').to(dev)
d2l.print_wrapped(tok.convert_ids_to_tokens(pair['input_ids'][0].tolist()),
                  width=96)
print('fields:', list(pair))  # no token_type_ids
with torch.inference_mode():
    H = encoder(**pair).last_hidden_state
print('hidden states:', tuple(H.shape))  # (batch, tokens, width)
print('embedding modules:', [n for n, _ in encoder.embeddings.named_children()])
c = encoder.config
print(pd.Series({
    'layers': c.num_hidden_layers, 'width': c.hidden_size,
    'heads': c.num_attention_heads, 'positions': c.max_position_embeddings,
    'global attention every': c.global_attn_every_n_layers,
    'local window': c.local_attention, 'vocabulary': c.vocab_size,
    'classifier pooling': c.classifier_pooling,
    'parameters': f'{sum(p.numel() for p in encoder.parameters()):,}'}
                ).to_string())
BANK = {'river': 'The boat drifted to the bank of the river.',
        'shore': 'We sat on the grassy bank and watched the water.',
        'check': 'She paid the check in at the bank.',
        'rate': 'The bank raised its interest rate.'}
V = {}  # a word's vector after the embedding layer and after the last
for w, text in BANK.items():
    x = tok(text, return_tensors='pt').to(dev)
    ids = x['input_ids'][0].tolist()
    with torch.inference_mode():
        h = encoder(**x, output_hidden_states=True).hidden_states
    for word in ('bank', 'the') if w == 'river' else ('bank',):
        i = ids.index(tok.convert_tokens_to_ids('Ġ' + word))
        V[w, word] = (h[0][0, i], h[-1][0, i])
for a, b in ((('river', 'bank'), ('shore', 'bank')),  # same sense
             (('check', 'bank'), ('rate', 'bank')),
             (('river', 'bank'), ('check', 'bank')),  # other senses
             (('river', 'bank'), ('rate', 'bank')),
             (('shore', 'bank'), ('check', 'bank')),
             (('river', 'bank'), ('river', 'the'))):  # an unrelated word
    print(f'cos({a[1]}, {a[0]} / {b[1]}, {b[0]}): ' + ', '.join(
        f'{name} {F.cosine_similarity(V[a][j], V[b][j], dim=0):.2f}'
        for j, name in enumerate(('embedding layer', 'last layer'))))
```

分词器把这一对写成 `[CLS] premise [SEP] hypothesis [SEP]`，如同
BERT 所做的那样（`Ġ` 标记一个以空格开头的词元）。`[SEP]` 是
结束每段文本的分隔符，`[CLS]` 是
开头的特殊词元。BERT 还用可学习的 *段嵌入*（`token_type_ids`）把每个词元标记为属于第一段还是第二段
文本。ModernBERT 没有它：
其分词器只返回词元 id 和一个注意力掩码，所以仅凭分隔符就能标出假设
从哪里开始。

十六个词元进去，出来十六个各含 768 个数的向量。与
:numref:`sec_lm_word_embeddings` 的词向量不同，它们依赖于
整个输入。输出的最后几行就展示了这一点，对象是 *bank*，即上一节
结尾讨论的那个词，出现在四个句子中：两句把 bank 放在水边，
两句让它管钱。在嵌入层之后，它的向量在四个句子中都是
同一个（余弦 1.00），因为表中每个词元占一行。在最后一层之后，
四个向量彼此分开了，而且按词义分开。
水边的两个 bank 余弦为 0.81，管钱的两个为 0.85，而
跨词义的每一对都落在 0.65 到 0.72 之间。

在这个空间里余弦能低到什么程度？最后一行给出了下限：在河流句子里
*bank* 对 *the*——一个与它除同句之外毫无共同之处的词——是
0.32。所以在最后一层，尺度大约从 0.3
到 1。各词义在它上面相距并不远，但被干净地分开了：
每个同词义对都高于每个跨词义对。编码器不必在词的
各词义之间做选择。句子告诉了它指的是哪一个。

这一对还作为同一个输入进入。因此在每一层中，假设的每个词元都能
注意到前提的每个词元，两段文本在任何汇聚之前就已经逐词比较过了。
把一对文本的两段放在一起读的编码器称为
*交叉编码器*。另一种做法，是分别编码每段文本
再比较两个向量，当一段文本要和多段文本比较时
快得多，
后面几节将构建它。

### 掩码词元预测

检查点自带其预训练头，也就是上面的加载报告列为
未使用的那些权重：一个密集层、一个 GELU、一个范数，
以及到词表上的投影。借助它，
我们在三个句子中各遮住一个词元，打印概率最高的五种填法。

```{.python .input #bert-mlm-fill}
%%tab pytorch
mlm, _ = d2l.load_encoder(ENC, head='mlm', dtype=torch.float32)
texts = ['The capital of France is [MASK].',
         'He drank a cup of [MASK] before work.',
         'The encoder reads the words on [MASK] sides of the gap.']
X = tok(texts, padding=True, return_tensors='pt').to(dev)
with torch.inference_mode():  # one masked position per text, in order
    P = mlm(**X).logits[X['input_ids'] == tok.mask_token_id].softmax(-1)
for text, p, i in zip(texts, *P.topk(5)):
    print(text + '\n   ', ', '.join(
        f'{tok.decode(j, clean_up_tokenization_spaces=False).strip()} {q:.2f}'
        for q, j in zip(p.tolist(), i.tolist())))
MLM_HEAD = {k: v.detach().clone()  # dense and norm: the sentence head's start
            for k, v in mlm.head.state_dict().items()}
del mlm
d2l.lm_free()
```

模型给 "Paris" 0.92，把杯子分给 coffee（0.61）和 tea
（0.21），并以 0.94 用 "both" 填第三个空，这个词只有空隙
之后的词元才能确定。一个从左往右读的解码器只能靠猜。
这个头预测的是词。它对蕴含或情感一无所知，所以下面
每个任务都会得到一个新头，建在预训练的
密集层和范数之上。

### 80/10/10 的破坏

在 :numref:`sec_transformer` 中，每个被选中的字节都变成了掩码符号。
BERT 同样选出 15% 的词元用于预测，但它只把其中 80%
换成 `[MASK]`，10% 换成随机词元，10%
保持不变。损失在所有被选中的位置上计算。为什么不全部遮住？
BERT 给了两个理由。第一，`Mask` 从不出现在编码器随后
微调所用的文本中。第二，如果只有 `Mask` 位置被计分，
损失中就没有任何东西要求其他位置上的向量去描述它自己的词元，
而那些恰恰是微调要读取的
向量。当任何看起来普通的词元都可能被问及时，模型必须在每个位置都
保留对真实词元的良好猜测。`mlm_corrupt`
实现了这条规则，并且从不选中特殊词元。

```{.python .input #bert-mlm-corrupt}
%%tab pytorch
#@save
def mlm_corrupt(ids, mask_id, vocab_size, special_ids, p=0.15,
                probs=(0.8, 0.1, 0.1), generator=None):
    """BERT's masked-token corruption of ids: each token that is not in
    special_ids is selected with probability p; a selected token becomes
    mask_id with probability probs[0], a uniformly random token with
    probs[1], and stays with probs[2]. Returns the corrupted ids and the
    labels: the original id where selected, -100 (not scored) elsewhere."""
    special = torch.isin(ids, torch.as_tensor(special_ids, device=ids.device))
    u, v = (torch.rand(ids.shape, generator=generator, device=ids.device)
            for _ in range(2))
    selected = (u < p) & ~special
    noise = torch.randint(vocab_size, ids.shape, generator=generator,
                          device=ids.device)
    out = torch.where(selected & (v < probs[0]), mask_id, ids)
    out = torch.where(selected & (v >= probs[0]) & (v < probs[0] + probs[1]),
                      noise, out)
    return out, torch.where(selected, ids, -100)
```

我们把一百万个词元 id 送入这一破坏过程并计数。

```{.python .input #bert-mlm-stats}
%%tab pytorch
g = torch.Generator().manual_seed(0)
ids = torch.randint(50_000, (10_000, 100), generator=g)  # ordinary tokens
ids[:, 0], ids[:, -1] = tok.cls_token_id, tok.sep_token_id
X, labels = d2l.mlm_corrupt(ids, tok.mask_token_id, len(tok),
                            tok.all_special_ids, generator=g)
special = torch.isin(ids, torch.tensor(tok.all_special_ids))
sel = labels != -100
masked, kept = X[sel] == tok.mask_token_id, X[sel] == ids[sel]
shares = {'selected, of ordinary tokens': sel[~special].float().mean(),
          '[MASK], of selected': masked.float().mean(),
          'random, of selected': (~masked & ~kept).float().mean(),
          'kept, of selected': kept.float().mean()}
shares = {k: v.item() for k, v in shares.items()}
print(pd.Series(shares).round(4).to_string())
print('special tokens selected:', (sel & special).sum().item())
assert not (sel & special).any() and all(abs(shares[k] - v) < 2e-3 for k, v
                                         in zip(shares, (0.15, 0.8, 0.1, 0.1)))
```

计数与规则的偏差在百分之一以内。于是全部词元的 12% 显示 `Mask`，
只有 1.5% 是模型必须识别为错误的随机词元。这些比例是 BERT 的，并非
神圣不可改：ModernBERT 预训练时选中了 30% 的词元。那两条理由的分量
也不如听起来那么重。在 BERT 自己的
消融实验中，微调对这一配比
"出人意料地稳健"；把每个被选中的词元都遮住，主要是在
词元向量不经微调、作为固定特征用于标注名称时才造成伤害
:cite:`Devlin.Chang.Lee.ea.2018`。

### BERT 的后继者

BERT 还有第二个预训练目标，*下一句预测*，从 `[CLS]` 的最终向量读取：
第二段文本是否跟在第一段之后？它的后继者把它抛弃了。RoBERTa
:cite:`Liu.Ott.Goyal.ea.2019` 还在每次读入一个序列时重新抽取掩码（正如每批
调用一次 `mlm_corrupt` 所做的那样），并在多得多的文本上训练得更久。
RoBERTa 表明 BERT 是训练不足，而非设计失误。
另外两个模型改变了目标。在
ELECTRA
:cite:`clark2019electra` 中，编码器在每个词元上判断它是否被一个小
生成器替换过，于是每个位置都提供训练信号，
而不是 15%。T5
:cite:`raffel2020exploring` 让一个解码器写出被遮住的片段，
把每个任务都变成文本进、文本出，朝着上一章的解码器迈出了一步。

ModernBERT 站在 RoBERTa 的路线上。它保留 BERT 的双向注意力、
特殊词元和掩码词元目标，没有下一句预测，并按照近
期解码器的思路重建了块。那个块的细节（门控前馈层 GeGLU、
:numref:`subsec_pos-rope` 的旋转位置、没有偏置项）可以
在这里忘掉。随词元向量一起打印的配置中
有两行是重要的。分类头用均值汇聚，
我们自己的头必须尊重这一点。而一个输入可以有
8,192 个词元，是 BERT 的 512 的十六倍。ModernBERT 安排注意力的方式
使这样的长输入更便宜，便宜多少一算便知。

### 交替注意力

ModernBERT 从第一层起，每三层就有一层是 *全局* 的：每个词元
都注意到所有其他词元。其余的层是 *局部* 的：每个词元只注意到
窗口 $w = 128$ 个位置内的词元，两侧各 64 个，如同
:numref:`sec_attention-at-scale` 的滑动窗口。

这个窗口能省多少？这一问题在下一节变得实际，那一节要编码
几百个词元的段落。一个全局层要对 $T$ 个词元的输入计算所有
$T^2$ 对位置，一个局部层大约 $Tw$ 对。设
$n_g$ 个全局层和 $n_l$ 个局部层，被计算的位置对数占纯全局层
所算对数的份额为

$$
s(T) = \frac{n_g T^2 + n_l T w}{(n_g + n_l) T^2} = \frac{n_g T + n_l w}{(n_g + n_l) T}.
$$
:eqlabel:`eq_lm_bert_attention_share`

对长输入而言，局部项消失，$s(T)$ 趋于
$n_g / (n_g + n_l)$，于是全局层决定了开销。代入
ModernBERT 的 $n_g = 8$、$n_l = 14$ 和 $w = 128$，这个份额不会低于
8/22，略多于三分之一，且公式在 $T = 8{,}192$ 处给出 0.37。
该单元从布尔窗口掩码出发计数位置对。

```{.python .input #bert-attention-cost}
%%tab pytorch
glob = [i for i, t in enumerate(c.layer_types) if t == 'full_attention']
n_g, n_l = len(glob), c.num_hidden_layers - len(glob)
w, half = c.local_attention, c.local_attention // 2  # |i - j| <= 64
print('global layers:', glob)
rows = {}
for T in (512, 8192):
    band = torch.ones(T, T, dtype=torch.bool).triu(-half).tril(half)
    pairs = n_g * T * T + n_l * band.sum().item()  # summed over layers
    rows[T] = {'pairs, global layer': T * T, 'pairs, local layer':
               band.sum().item(), 'share of full, counted':
               pairs / (c.num_hidden_layers * T * T), 'share, formula':
               (n_g * T + n_l * w) / ((n_g + n_l) * T)}
print(pd.DataFrame.from_dict(rows, orient='index').round(3).to_string())
```

在 8,192 个词元处，计数与公式一致。在 512 个词元处，窗口
已经把位置对数减半。（那里的计数比公式略低，因为窗口
在输入两端被截断了。）在短输入上什么也省不下来。
当 $T$ 至多 65 时，两侧各 64 个词元的窗口就覆盖了
整个输入，而本节的句对大约 40 个词元。在本节
余下部分，交替注意力都处于
闲置状态。

## 句子与句对分类
:label:`subsec_lm_bert_heads`

### 池化头

分类器需要每个输入一个向量，而编码器每个词元返回一个。BERT 用
`[CLS]` 的最终向量，它曾被下一句目标训练过。ModernBERT 对最终向量
在词元上取平均，跳过填充。它的配置记录了这一选择
（`classifier_pooling: mean`），Transformers 的序列分类器也遵循这个字段，
所以要读它而
不要想当然地用 `[CLS]`。哪种汇聚更好无法靠争论
定夺。我们的头开头的密集层和范数来自掩码词元头，
它一次只在一个词元的向量上训练过。
对词元取平均，对这些层来说，和那个头从未计分过的 `[CLS]`
向量一样陌生，所以哪种汇聚都没有先发优势，
只有实验能决定（习题
:exref:`ex_lm_bert-pooling`）。

设 $\mathbf{h}_1, \ldots, \mathbf{h}_T$ 为 $T$ 个非填充
词元的最终向量。头把它们的均值映射为每个类别一个
logit：

$$
\bar{\mathbf{h}} = \frac{1}{T} \sum_{t=1}^{T} \mathbf{h}_t, \qquad
\mathbf{z} = \mathbf{W}_\textrm{c}\, \textrm{LN}\big(\textrm{GELU}(\mathbf{W}_\textrm{d} \bar{\mathbf{h}})\big) + \mathbf{b}_\textrm{c}.
$$

那是一个均值、一个大小为 $768 \times 768$ 的密集层
$\mathbf{W}_\textrm{d}$、一个 GELU、一个层范数，以及一个带偏置
$\mathbf{b}_\textrm{c}$、通向 logits 的线性映射。（最后一个映射之前的
dropout 层是闲置的：它在这里的率为零，ModernBERT 的所有
dropout 率都是如此。）`PooledClassifier` 计算这一过程，并把首词元
汇聚作为一种需要右侧填充的可选项。它的子模块沿用
Transformers 的 `ModernBertForSequenceClassification` 的名字，所以把那个模型的
权重加载进我们的模型只需重命名。

```{.python .input #bert-pooled-classifier}
%%tab pytorch
#@save
class PooledClassifier(nn.Module):
    """A sentence or sentence-pair classifier on an encoder: the final
    hidden states pooled (the mean over the attention mask, or the first
    token), then dense, GELU, layer norm, dropout and a linear map to
    num_labels logits. Biases and the norm follow the encoder's
    configuration, as in Transformers' ModernBERT head."""
    def __init__(self, encoder, num_labels, pooling='mean', dropout=0.0):
        super().__init__()
        if pooling not in ('mean', 'cls'):
            raise ValueError(f'unknown pooling: {pooling!r}')
        c = encoder.config
        bias, d = getattr(c, 'classifier_bias', True), c.hidden_size
        self.encoder, self.pooling = encoder, pooling
        self.head = nn.Module()
        self.head.dense = nn.Linear(d, d, bias=bias)
        self.head.norm = nn.LayerNorm(d, eps=getattr(c, 'norm_eps', 1e-5),
                                      bias=getattr(c, 'norm_bias', True))
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(d, num_labels)
        p = next(encoder.parameters())  # the head lives where the encoder is
        self.head.to(p.device, p.dtype)
        self.classifier.to(p.device, p.dtype)

    def forward(self, input_ids, attention_mask):
        H = self.encoder(input_ids=input_ids,
                         attention_mask=attention_mask).last_hidden_state
        if self.pooling == 'cls':
            if not attention_mask[:, 0].all():
                raise ValueError('cls pooling needs right padding')
            h = H[:, 0]
        else:  # padding positions do not count
            m = attention_mask.unsqueeze(-1).to(H.dtype)
            h = (H * m).sum(1) / m.sum(1)
        h = self.head.norm(F.gelu(self.head.dense(h)))
        return self.classifier(self.drop(h))
```

同一个编码器服务于本节的全部三个任务。只有输入和
头在变（:numref:`tab_lm_bert_heads` 与
:numref:`fig_lm_encoder_heads`）。

:一个编码器，三个头。每个头都以预训练掩码词元头的密集层、GELU 和范数开始。
:label:`tab_lm_bert_heads`

| 任务 | 输入 | 读取的向量 | 输出 |
|---|---|---|---|
| 句子（SST-2） | `[CLS] sentence [SEP]` | 词元上的均值 | 2 个 logits |
| 句对（MNLI） | `[CLS] premise [SEP] hypothesis [SEP]` | 词元上的均值 | 3 个 logits |
| 标注（CoNLL-2003） | `[CLS]` 句子及其邻居 `[SEP]` | 每个词的首词元 | 每词 9 个 logits |

![一个预训练编码器和三个头，每个头都在自己的任务上微调。一个句子（上）和一个句对（中）先对其词元取平均，再经过 dense、GELU、norm 和 linear 层得到两或三个 logits。句对被联合读取，仅凭分隔符标出其第二段文本从哪里开始。标注头（下）在每个词元上应用同样的层；每个词的标签落在它的首词元上，承载 $-100$ 的词元不计分。Ġ 标记一个以空格开头的词元。](../img/mdl-lm-encoders-encoder-heads.svg)
:label:`fig_lm_encoder_heads`

我们将微调自己的 `PooledClassifier`，所以先检查它计算的与库计算的
相同。我们把 Transformers 的序列分类器的权重，带着一个新的三分类头，
按重命名后的键复制进一个 `PooledClassifier`。加载是严格的，所以任何
名字映射不上都会失败。然后我们在八个做了填充的 MNLI
句对上比较两个模型的 logits，分别在 fp32 和 bf16
下。

```{.python .input #bert-head-check}
%%tab pytorch
mnli_val = pd.read_parquet(d2l.download_keyed('glue-mnli-validation-matched'))
torch.manual_seed(0)  # the head is new: any initialization serves
ref, _ = d2l.load_encoder(ENC, head='seq_cls', num_labels=3,
                          dtype=torch.float32)
clf = d2l.PooledClassifier(copy.deepcopy(encoder), 3,
                           pooling=ref.config.classifier_pooling)
clf.load_state_dict({k.replace('model.', 'encoder.', 1): v
                     for k, v in ref.state_dict().items()})
same = all(torch.equal(ref.head.state_dict()[k], v)
           for k, v in MLM_HEAD.items())
print('dense and norm as in the masked-token head:', same)
X = tok(list(mnli_val.premise[:8]), list(mnli_val.hypothesis[:8]),
        padding=True, truncation='only_first', max_length=MAXLEN['mnli'],
        return_tensors='pt').to(dev)
diff = {}
with torch.inference_mode():
    for dtype in (torch.float32, torch.bfloat16):
        ref, clf = ref.to(dtype), clf.to(dtype)
        diff[str(dtype)] = (ref(**X).logits - clf(**X)).abs().max().item()
print('max |logit difference|:', diff)
assert same and diff['torch.float32'] <= 1e-4 and diff['torch.bfloat16'] <= 2e-2
del ref, clf
d2l.lm_free()
```

两个差异都是 0.0，比我们要求的还多。两个模型对同一批数据
按同样的顺序运行同样的运算，所以
连 bf16 都逐位一致。第一行输出还告诉我们，库的分类器
同样从掩码词元头取它的密集层和范数，所以只有它的
最终映射是新的。

### 微调
:label:`subsec_lm_bert_finetune`

微调用交叉熵损失、在带标注样例上短暂而小步地
训练编码器和头的每一个权重。这个配方里没有深奥的东西，
而且全都值得照搬。`finetune_classifier`
使用权重衰减为 0.01 的 AdamW
:cite:`Loshchilov.Hutter.2019` 作用于权重矩阵，学习率在最初的 10% 步内
线性上升、随后线性下降到零，梯度按范数 1 裁剪。
预热和裁剪保护预训练权重
免受随机初始化的新层带来的大梯度。

我们以 32 的批训练两个 epoch，或者在小训练集上多训到
300 个优化器步为止。对 100 个句子来说，那就是对数据
75 遍。这个下限为什么重要，下文有测量。学习率在
$2 \times 10^{-5}$、$5 \times 10^{-5}$、
$8 \times 10^{-5}$ 和 $1.5 \times 10^{-4}$ 之间，在 2,000 个留出的训练
配对上挑选，从不在验证条目上。矩阵乘积
在 bf16 中运行，权重保持 fp32。每个批按它自己最长的样例填充，而不是按 128 个
词元的上限，后者会把大部分算术花在填充上。

fp32 的权重、它们的梯度和 AdamW 的两个矩估计每参数占 16
字节，1.49 亿参数约 2.4 GB。激活值在此
之上，随批大小和长度增长（习题
:exref:`ex_lm_bert-memory`）。

```{.python .input #bert-finetune}
%%tab pytorch
#@save
def finetune_classifier(model, train, eval, lr, epochs, batch_size, seed,
                        warmup=0.1, device=None):
    """Fine-tune model on train, a list of (input_ids, label) or, for token
    tagging, (input_ids, labels) with a label per token (-100: not scored),
    then predict eval. model(input_ids=, attention_mask=) returns logits or
    an output with .logits. AdamW (weight decay 0.01 on matrices), linear
    warmup over the share warmup of the steps then linear decay, gradients
    clipped to norm 1, bf16 autocast on a GPU; each batch is padded to its
    longest sequence (with id 0: the attention mask hides it, so any id
    serves); seed fixes the data order (and dropout, if the model has
    any). Returns the training losses, the eval accuracy and predictions
    (a label per example, or per scored token), the training seconds and
    the peak GPU memory in GiB."""
    device = torch.device(device or ('cuda' if torch.cuda.is_available()
                                     else 'cpu'))
    cuda = device.type == 'cuda'

    def batches(data, order):
        for i in range(0, len(order), batch_size):
            rows = [data[j] for j in order[i:i + batch_size]]
            T = max(len(x) for x, _ in rows)
            X = torch.tensor([x + [0] * (T - len(x)) for x, _ in rows])
            M = torch.tensor([[1] * len(x) + [0] * (T - len(x))
                              for x, _ in rows])
            y = torch.tensor([y if isinstance(y, int) else
                              y + [-100] * (T - len(y)) for _, y in rows])
            yield X.to(device), M.to(device), y.to(device)

    def logits(X, M):
        with torch.autocast(device.type, torch.bfloat16, enabled=cuda):
            out = model(input_ids=X, attention_mask=M)
        return getattr(out, 'logits', out).float()

    model.to(device).train()
    torch.manual_seed(seed)  # dropout, if the model has any
    order = torch.Generator().manual_seed(seed)
    steps = epochs * math.ceil(len(train) / batch_size)
    n_warm = max(1, round(warmup * steps))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([
        {'params': [p for p in params if p.ndim >= 2], 'weight_decay': 0.01},
        {'params': [p for p in params if p.ndim < 2], 'weight_decay': 0.0}],
        lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (
        (s + 1) / n_warm if s < n_warm else
        max(0.0, (steps - s) / max(1, steps - n_warm))))
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    t0, losses = time.perf_counter(), []
    for _ in range(epochs):
        perm = torch.randperm(len(train), generator=order).tolist()
        for X, M, y in batches(train, perm):
            loss = F.cross_entropy(logits(X, M).flatten(0, -2), y.flatten(),
                                   ignore_index=-100)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            losses.append(loss.detach())
    if cuda:
        torch.cuda.synchronize(device)
    seconds = time.perf_counter() - t0
    model.eval()
    with torch.inference_mode():
        out = [(logits(X, M).argmax(-1), y)
               for X, M, y in batches(eval, range(len(eval)))]
    hits = sum(((p == y) & (y != -100)).sum().item() for p, y in out)
    total = sum((y != -100).sum().item() for _, y in out)
    preds = [v for p, y in out for v in (p.tolist() if y.ndim == 1 else [
        r[y_r != -100].tolist() for r, y_r in zip(p, y)])]
    return dict(loss=torch.stack(losses).tolist(),
                eval_acc=hits / total if total else float('nan'),
                eval_pred=preds, seconds=seconds,
                peak_gib=(torch.cuda.max_memory_allocated(device) / 2**30
                          if cuda else float('nan')))
```

### 数据与句子对

MNLI 句对输入有两个细节要紧，而且都错了不报错。
分隔符是边界的唯一标记，所以丢掉它或调换两段
文本的流水线，给模型的是它没被微调过的
输入。而一个超过 128 词元的句对会从前提的末尾截断
（`truncation='only_first'`）。
若从句对末尾截断，
就可能丢掉决定标签的那个 "not"。

不同规模的训练集是同一个置换的嵌套前缀，每个模型都在相同的条目上计分：
2,000 个 MNLI 验证配对和全部 872 个 SST-2 验证句子。MNLI 的标注者为每个前提
为每个标签各写了一个假设，所以共享前提的配对
并不独立。因此我们的区间对
整个前提重采样
（:numref:`sec_lm_eval_suites`）。

```{.python .input #bert-data}
%%tab pytorch
def read(key):
    return pd.read_parquet(d2l.download_keyed(key))

def encode(task, df, hypothesis_only=False):
    """(input_ids, label) per row: a pair cut from the premise's end, a
    sentence (or a hypothesis alone) cut at MAXLEN."""
    if task == 'sst2' or hypothesis_only:
        text = df['hypothesis' if hypothesis_only else 'sentence'].str.strip()
        ids = tok(list(text), truncation=True, max_length=MAXLEN[task])
    else:
        ids = tok(list(df.premise.str.strip()), list(df.hypothesis.str.strip()),
                  truncation='only_first', max_length=MAXLEN[task])
    return list(zip(ids['input_ids'], df.label.tolist()))

def demonstrations(task, pool, draw, k=max(SHOTS)):
    """Demonstration set draw: k rows of pool, labels in round-robin order
    (rotated by draw), each label's rows from a slice no other draw uses;
    the first j rows are the j-shot set."""
    C = len(LABELS[task])
    per = -(-k // C)  # rows of each label a draw uses at most
    return pd.DataFrame([pool[pool.label == (draw + i) % C].iloc[
        draw * per + i // C] for i in range(k)])

train = {'mnli': read('glue-mnli-train'), 'sst2': read('glue-sst2-train')}
val = {'mnli': mnli_val.iloc[np.random.default_rng(0).permutation(
    len(mnli_val))], 'sst2': read('glue-sst2-validation')}
DATA = {}
for task, sizes in SIZES.items():
    perm = np.random.default_rng(0).permutation(len(train[task]))
    rows = train[task].iloc[perm[:max(sizes) + N_CARVE]]
    ev = val[task].iloc[:N_EVAL[task]]
    assert max(sizes) + N_CARVE + N_POOL <= len(perm)  # all disjoint
    pool = train[task].iloc[perm[-N_POOL:]]  # the permutation's end
    pool = pool[pool[{'mnli': 'premise', 'sst2': 'sentence'}[task]]
                .str.split().str.len() >= MIN_WORDS[task]]
    DATA[task] = {'perm': perm, 'train_df': rows.iloc[:max(sizes)],
                  'eval_df': ev, 'train': encode(task, rows.iloc[:max(sizes)]),
                  'carve': encode(task, rows.iloc[max(sizes):]),
                  'eval': encode(task, ev), 'eval_idx': ev.idx.tolist(),
                  'cluster': pd.factorize(ev.premise)[0] if task == 'mnli'
                  else None,  # MNLI: items that share a premise
                  'shots': [demonstrations(task, pool, d)
                            for d in range(max(DRAWS.values()))]}
assert all(x[0] == tok.cls_token_id and x[-1] == tok.sep_token_id and
           x.count(tok.sep_token_id) == 2 for part in ('train', 'carve', 'eval')
           for x, _ in DATA['mnli'][part])  # [CLS] a [SEP] b [SEP]
DATA['mnli']['hyp_train'] = encode('mnli', train['mnli'].iloc[
    DATA['mnli']['perm'][:N_HYP]], hypothesis_only=True)
DATA['mnli']['hyp_eval'] = encode('mnli', DATA['mnli']['eval_df'],
                                  hypothesis_only=True)
print(pd.DataFrame({task: {k: str(v) for k, v in {  # a column per task
    'largest subset': len(D['train']), 'carved (learning rate)':
    len(D['carve']), 'validation items': len(D['eval']),
    'cut at MAXLEN': sum(len(x) == MAXLEN[task] for x, _ in D['train']),
    'majority rate (validation)': D['eval_df'].label.value_counts(
        normalize=True).max().round(3), 'premises (validation)': 'n/a'
    if D['cluster'] is None else len(set(D['cluster']))}.items()}
    for task, D in DATA.items()}).to_string())
```

16,000 个训练配对中只有 51 个丢掉了前提的末尾，SST-2 句子则没有一个被截断。
一个无视输入的分类器的得分是 *多数率*，即最频繁标签的占比：
MNLI 上 0.36，SST-2 上 0.51。下面的每个准确率都应对照这两个下限来读。

在下一个单元的辅助函数中，只有 `finetune` 带着一个想法：每次运行都从
预训练的密集层和范数、以及一个由种子
初始化的新最终层出发。

```{.python .input #bert-run-defs}
%%tab pytorch
def pad(seqs):
    """Token-id lists padded to the longest, and the mask, on dev."""
    T = max(map(len, seqs))
    X = torch.tensor([s + [tok.pad_token_id] * (T - len(s)) for s in seqs])
    M = torch.tensor([[1] * len(s) + [0] * (T - len(s)) for s in seqs])
    return X.to(dev), M.to(dev)

def n_epochs(n):
    """EPOCHS passes over n examples, or more for at least MIN_STEPS
    optimizer steps."""
    return max(EPOCHS, math.ceil(MIN_STEPS / math.ceil(n / BATCH)))

def finetune(task, train, ev, lr, seed):
    """A fresh copy of the encoder under the pretrained dense and norm
    and a new final layer, initialized as in Transformers from seed, trained
    for n_epochs(len(train)) epochs."""
    c = encoder.config
    model = d2l.PooledClassifier(copy.deepcopy(encoder), len(LABELS[task]),
                                 pooling=c.classifier_pooling)
    model.head.load_state_dict(MLM_HEAD)
    torch.manual_seed(seed)  # the new final layer
    std, cut = c.hidden_size ** -0.5, c.initializer_cutoff_factor
    nn.init.trunc_normal_(model.classifier.weight, std=std, a=-cut * std,
                          b=cut * std)
    nn.init.zeros_(model.classifier.bias)
    return model, d2l.finetune_classifier(model, train, ev, lr,
                                          n_epochs(len(train)), BATCH, seed)

def predict(model, data, batch_size=64):
    with torch.inference_mode():
        return torch.cat([model(*pad([x for x, _ in data[i:i + batch_size]]))
                          .argmax(-1) for i in range(0, len(data),
                                                     batch_size)]).tolist()

def ms_per_1k(f, n, warmup=3, repeats=10):
    with torch.inference_mode():
        return 1e6 * d2l.Benchmark(f, warmup, repeats).time / n

def write_json(obj):
    def write(path):
        with open(path, 'w') as f:
            json.dump(obj, f)
    return write

def save_ckpt(model, task):
    """A writer for the classifier as a zip: bf16 weights (safetensors),
    the encoder's configuration and the head's settings."""
    head = dict(num_labels=len(LABELS[task]), pooling=model.pooling,
                labels=LABELS[task], base=ENC, revision=encoder.revision)
    members = {'model.safetensors': save_safetensors({
        k: v.to(torch.bfloat16).contiguous().cpu()
        for k, v in model.state_dict().items()}),
               'config.json': model.encoder.config.to_json_string().encode(),
               'head.json': json.dumps(head).encode()}
    return lambda path: d2l.lm_write_zip(path, members)

def load_ckpt(path, dtype):
    with zipfile.ZipFile(path) as z:
        config = transformers.AutoConfig.for_model(**json.loads(
            z.read('config.json')))
        head, state = (json.loads(z.read('head.json')),
                       load_safetensors(z.read('model.safetensors')))
    model = d2l.PooledClassifier(transformers.AutoModel.from_config(
        config, attn_implementation='sdpa'), head['num_labels'],
                                 head['pooling'])
    model.load_state_dict(state)
    return model.to(dev, dtype).eval()
```

### 种子与样本规模

编码器需要多少带标注的配对？这项扫描在每个任务的四个规模上各微调一个全新的
编码器，每个用三个种子。一个种子固定新层的初始权重和
批的顺序，别的都不固定，因为 ModernBERT 不用 dropout。在这个网格旁边，
该单元还打印了另一个网格，它读自同一代码更早的一次
已存储运行，那次在每个规模上都训练两个 epoch，
即固定 epoch 数这一常见默认。按批 32，250 个配对的
两个 epoch 是 16 个优化器步。一个带新随机层的模型在 16 步里
能学到什么？

```{.python .input #bert-sweep}
%%tab pytorch
if 'bert-sweep' in RERUN:
    t0 = time.perf_counter()
    out = {'config': CONFIG['bert-sweep'],
           'eval': {t: {'idx': D['eval_idx'], 'label': [y for _, y in D[
               'eval']]} for t, D in DATA.items()},
           'lr': {}, 'runs': [], 'hyp_only': [], 'timing': {}}
    for task, D in DATA.items():  # learning rate on the carved items
        nc, carved, best = len(D['carve']), {}, None
        y_carve = np.array([y for _, y in D['carve']])
        for lr in LRS:  # the validation items ride along (not used here)
            model, r = finetune(task, D['train'], D['carve'] + D['eval'],
                                lr, 0)
            carved[lr] = float(np.mean(np.array(r['eval_pred'][:nc]) ==
                                       y_carve))
            if best is None or carved[lr] > carved[best[0]]:
                best = (lr, model, r)
            del model
            d2l.lm_free()
        lr = best[0]
        out['lr'][task] = {'chosen': lr, 'carved_acc': list(carved.values())}
        for n in SIZES[task]:
            for seed in SEEDS:
                if (n, seed) == (max(SIZES[task]), 0):  # the chosen run
                    _, model, r = best
                    best, r['eval_pred'] = None, r['eval_pred'][nc:]
                    r['eval_acc'] = float(np.mean(np.array(r['eval_pred']) ==
                                                  out['eval'][task]['label']))
                else:
                    model, r = finetune(task, D['train'][:n], D['eval'], lr,
                                        seed)
                out['runs'].append(dict(
                    task=task, n=n, seed=seed, lr=lr, acc=r['eval_acc'],
                    pred=r['eval_pred'], seconds=r['seconds'],
                    peak_gib=r['peak_gib']))
                if (n, seed) == (max(SIZES[task]), 0):  # timed in bf16
                    model = model.to(torch.bfloat16)
                    X = pad([x for x, _ in D['eval'][:BATCH]])
                    out['timing'][task] = ms_per_1k(lambda: model(*X), BATCH)
                    if task == 'mnli':  # what the saved weights predict
                        out['ckpt_pred'] = predict(model, D['eval'])
                        d2l.lm_save_rerun(ARTIFACTS['bert-ckpt'][1],
                                          save_ckpt(model, task))
                del model
                d2l.lm_free()
    for seed in SEEDS:  # MNLI from the hypothesis alone
        model, r = finetune('mnli', DATA['mnli']['hyp_train'], DATA['mnli'][
            'hyp_eval'], out['lr']['mnli']['chosen'], seed)
        out['hyp_only'].append(dict(seed=seed, acc=r['eval_acc'],
                                    pred=r['eval_pred']))
        del model
        d2l.lm_free()
    out['minutes'] = (time.perf_counter() - t0) / 60
    d2l.lm_save_rerun(ARTIFACTS['bert-sweep'][1], write_json(out))
    print(f'regenerated in {out["minutes"]:.1f} min; {d2l.lm_peak()}')
SWEEP = read_result('bert-sweep')
assert all(SWEEP['eval'][t]['idx'] == D['eval_idx'] for t, D in DATA.items())
runs = pd.DataFrame(SWEEP['runs'])
grid = runs.groupby(['task', 'n']).acc.agg(['mean', 'min', 'max'])
grid['range'] = grid['max'] - grid['min']
print('learning rates:', {t: v['chosen'] for t, v in SWEEP['lr'].items()})
with open(d2l.lm_registered('lm-enc-bert-sweep-v1')) as f:  # the common
    old = pd.DataFrame(json.load(f)['runs'])  # default: 2 epochs at every size
old = old.groupby(['task', 'n']).acc.agg(['mean', 'min', 'max'])
grid['steps'] = [n_epochs(n) * math.ceil(n / BATCH) for _, n in grid.index]
grid['2 epochs: steps'] = [EPOCHS * math.ceil(n / BATCH) for _, n in grid.index]
grid['mean '], grid['range '] = old['mean'], old['max'] - old['min']
print(grid[['steps', 'mean', 'range', '2 epochs: steps', 'mean ', 'range ']]
      .to_string(float_format='{:.3f}'.format))
for task in SIZES:  # the seed range at the smallest size against size steps
    g, gain = grid.loc[task], np.diff(grid.loc[task, 'mean'])
    print(f'{task}: seed range at n = {g.index[0]}: {g["range"].iloc[0]:.3f}'
          '\n  gain from each size to the next: '
          + ', '.join(f'{x:.3f}' for x in gain)
          + f' (median {np.median(gain):.3f})')
```

两个任务都选了 $8 \times 10^{-5}$，这是网格内的一个值。在至少
300 步（左列）下，准确率随数据稳步上升。SST-2
从 100 个句子的 0.67 攀升到 8,000 个的 0.93，MNLI 从 250 个配对的
0.44 经由 0.63 和 0.76 到 16,000 个的 0.84。情感
从几百个样例中就能学会，推理则需要几千个。

右列展示了 16 步能做到什么：几乎什么也做不了。250 个配对的
两个 epoch 只到 0.38，勉强高于多数率。1,000 个配对、64 步时，
均值是 0.47，三个种子相距 0.16，
因为有些运行已经开始学会这个任务，有些还没有。给足 300 步，
同样的 1,000 个配对达到 0.63，种子间的差距缩小到 0.02 以内。
看上去像种子噪声的大部分，其实是一次太短、没能学完的运行。

这个错误很容易犯。数据很少时，固定的 epoch 数会变成屈指可数的几步，
而没有任何东西提醒我们。
:citet:`Mosbach.Andriushchenko.Klakow.2021` 把在小型数据集上微调 BERT 那出了名的
不稳定性大多归因于优化，并发现
训练更多步数消除了大部分失败的运行。

在标注最少的地方，种子仍然要紧。在 MNLI 上，种子相距从不超过
约 0.03，而从一个规模到下一个规模的中位增益是 0.13。但在 100 个
SST-2 句子上，它们相距 0.10。这比从 500 到 2,000 个句子的增益
还大，尽管只有从 100 到 500 的增益的一半。这一范围里多少
属于种子本身、多少来自对一百个句子的 75 遍遍历，
扫描无法区分。
:citet:`Dodge.Ilharco.Schwartz.ea.2020` 在四个标准任务上为 BERT 发现了
这样的散布：光种子就能让验证分数移动的幅度，与
更新的方法声称的增益相当。在几百个样例上、各用一个种子比较的
两种微调方法，
可能只在种子上有差别，或者只在训练时长上
有差别。

一个小的范围也安慰不了人。两个 epoch 下，250 个 MNLI 配对的种子
相差不超过 0.05，但那只是因为三者都坐在多数率附近。种子之间的一致
说明一个结果可复现。它不
说明这个结果好。

有一个选择仍然偏向大规模：学习率是每个任务在最大规模上选一次。
遗憾的是，为每个规模各选一次要消耗留出的标注，
而一个只有 250 个带标注配对的任务
没有多少可花（习题 :exref:`ex_lm_bert-schedule`）。

存储的结果是这段代码算出的吗？两个实时检查说是。第一个
重训网格的一项，1,000 个 MNLI 配对、种子 0。

```{.python .input #bert-sweep-live}
%%tab pytorch
n, k = LIVE['n'], LIVE['items']
y = np.array(SWEEP['eval']['mnli']['label'][:k])
model, r = finetune('mnli', DATA['mnli']['train'][:n], DATA['mnli']['eval'][
    :k], SWEEP['lr']['mnli']['chosen'], 0)
reg = np.array(runs.query('task == "mnli" and n == @n and seed == 0')
               .pred.iloc[0][:k])
live = np.array(r['eval_pred'])
gap, bound = abs(np.mean(live == y) - np.mean(reg == y)), max(
    0.02, grid.loc[('mnli', n), 'range'])  # the stored seeds' spread
print(f'n = {n}, seed 0, {k} items: accuracy {np.mean(live == y):.3f} live, '
      f'{np.mean(reg == y):.3f} stored\n  (bound on the difference '
      f'{bound:.3f}); same prediction on {np.mean(live == reg):.3f}; '
      f'{r["seconds"]:.0f} s')
assert SMALL or gap <= bound
del model
d2l.lm_free()
```

实时运行逐条目复现了存储的那次。第二个检查加载已存储的分类器，它以
bf16 保存，我们为下文的计时保留它。

```{.python .input #bert-ckpt-live}
%%tab pytorch
clf16 = load_ckpt(result_path('bert-ckpt'),
                  torch.bfloat16 if GPU else torch.float32)
k = LIVE['items']
y = np.array(SWEEP['eval']['mnli']['label'][:k])
trained = np.array(runs.query('task == "mnli" and seed == 0').sort_values(
    'n').pred.iloc[-1][:k])  # the fp32 weights at the end of training
pred = np.array(predict(clf16, DATA['mnli']['eval'][:k]))
agree = np.mean(pred == np.array(SWEEP['ckpt_pred'][:k]))
print(f'stored checkpoint, {k} items: accuracy {np.mean(pred == y):.3f}; '
      f'same prediction\n  as when it was saved on {agree:.3f}, as its fp32 '
      f'training run on {np.mean(pred == trained):.3f}\n  {d2l.lm_peak()}')
assert SMALL or agree >= 0.99
```

存储的分类器得分 0.84，并复现了它保存时所做
的预测。对照它训练结束时的 fp32 权重，bf16 舍入在
一千个配对中改变几个的答案。

### 仅假设探针
:label:`subsec_lm_bert_hypothesis_only`

MNLI 上的 0.84 是在阅读理解吗？一个简单的测试把前提去掉。一个
只看到假设的模型，无从知道它是否从某个它从未读过的前提得出，所以它应该得到多数率
0.36。:citet:`Gururangan.Swayamdipta.Levy.ea.2018` 对当时的
推理数据集运行了这一测试，
发现得分远高于随机。被要求写矛盾的标注者常常写出
"nobody" 或 "never" 这样的否定词，而被要求写中立假设的人
常常加上前提没有提到的细节。我们仅在 5,000 个假设上
微调我们的编码器，用三个种子。

```{.python .input #bert-hypothesis-only}
%%tab pytorch
y = np.array(SWEEP['eval']['mnli']['label'])
majority = np.bincount(y).max() / len(y)
rows = {}
for r in SWEEP['hyp_only']:
    b = d2l.bootstrap_ci(np.array(r['pred']) == y,
                         cluster=DATA['mnli']['cluster'])
    rows[f'seed {r["seed"]}'] = {'accuracy': b.mean, 'CI low': b.ci[0],
                                 'CI high': b.ci[1]}
print(f'majority-class rate: {majority:.3f}')
print(pd.DataFrame(rows).T.round(3).to_string())
```

我们得到的不是多数率。三个种子都达到约 0.53，比它高
0.17，而且每个区间都从 0.50 或更高开始。模型没有读过任何前提，
却把一半以上的配对做对了。因此完整模型的 0.84
可能混合了两种能力，比较两段文本，
和识别标注者为每个标签使用的措辞，仅凭准确率
无法把二者分开。在本节的结果里，这是读基准测试时最该记住的一个。
不带仅假设基线报告的推理得分，说不出其中有多少是阅读。

## 词元标注
:label:`subsec_lm_bert_tagging`

### 词与子词词元

池化头把词元向量平均掉了。词元头则对每个词元分类，这正是每词一个标签所需的。
CoNLL-2003 把新闻句子里的每个名称标为人名（PER）、地名（LOC）、机构名
（ORG）或杂项（MISC）。我们加载的这份采用
*IOB2* 方案：名称的
第一个词得到 `B-` 加类型，名称的其他词得到
`I-` 加类型，其余所有词得到 `O`，共九个标签。

这里有一个复杂之处。标签属于词，而分词器可能把一个词拆成几个词元。通常的规则，
也是我们的规则，把词的标签给它的首词元，其余给 $-100$，
于是损失跳过它们，
而一个词的预测在它的首词元上读取。

```{.python .input #bert-align}
%%tab pytorch
#@save
def align_token_labels(word_ids, word_labels, scheme='first'):
    """Token labels from word labels; word_ids gives each token's word
    (None for a special token). scheme='first' labels the first sub-token
    of each word and gives the others -100 (not scored); 'all' gives every
    sub-token its word's label."""
    if scheme not in ('first', 'all'):
        raise ValueError(f'unknown scheme: {scheme!r}')
    labels, prev = [], None
    for w in word_ids:
        first = w is not None and w != prev
        labels.append(word_labels[w] if first or (
            w is not None and scheme == 'all') else -100)
        prev = w
    return labels
```

CoNLL-2003 以带标签的词列表形式提供。我们用空格连接这些词，对文本分词，
再通过每个词元覆盖的字符把每个词元映射到它的词。分词器自己
关于"词"的概念派不上用场：它在标点处拆分，
"U.S." 会被算作四个词。

```{.python .input #bert-conll-data}
%%tab pytorch
conll = {s: d2l.read_jsonl(d2l.download_keyed(f'conll2003-{s}'))
         for s in ('train', 'valid')}
with open(d2l.download_keyed('conll2003-labels')) as f:
    id2label = {i: name for name, i in json.load(f).items()}

def encode_words(words, tags):
    """Token ids of the words joined by spaces, each token's word (through
    its character offsets), and the aligned token labels."""
    word_of_char = np.repeat(np.arange(len(words)), [len(w) + 1 for w in words])
    enc = tok(' '.join(words), return_offsets_mapping=True)
    word_ids = [None if s == e else int(word_of_char[e - 1])
                for s, e in enc['offset_mapping']]
    return enc['input_ids'], word_ids, d2l.align_token_labels(word_ids, tags)

TAGGED = {s: [encode_words(w, t) for w, t in zip(df.tokens, df.tags)]
          for s, df in conll.items()}
assert all(sum(l != -100 for l in labels) == len(t) for s, df in conll.items()
           for (_, _, labels), t in zip(TAGGED[s], df.tags))  # a label per word
print({s: len(v) for s, v in TAGGED.items()}, 'sentences')
i = next(i for i, (x, w, _) in enumerate(TAGGED['train'])  # a word split up
         if len(x) < 14 and len(set(w)) < len(w) - 1)
x, w, labels = TAGGED['train'][i]
print(pd.DataFrame({'token': tok.convert_ids_to_tokens(x),
                    'word': ['-' if v is None else v for v in w],
                    'label': [id2label.get(l, '-') for l in labels]}
                   ).T.to_string(header=False))
```

训练集有 14,041 个句子，验证集 3,250 个。在这个例子里，"Blackburn" 变成
携带 `I-PER` 的 `ĠBlack` 和不计分的
`burn`。

### Span F1

逐词准确率会是一个糟糕的度量。大多数词在任何名称之外，
一个处处回答 `O` 的标注器反而会显得很好。共享任务
改为对整个名称计分：一个预测出的名称只有当其类型和两端都与标注中的
一个 *gold* 名称匹配时才算正确。
*精确率* 是预测名称中正确的占比，*召回率* 是 gold 名称中被找到的
占比，*span F1* 是二者的调和平均。
有一个约定要小心。`O` 之后的 `I-` 标签，
或者别的类型之后的 `I-` 标签，会开始一个新名称，
官方计分器和库 `seqeval` 都是这么数的。

```{.python .input #bert-span-f1}
%%tab pytorch
#@save
def span_f1(pred_tags, gold_tags, id2label):
    """Entity-level precision, recall and F1 of IOB2 tag sequences (a list
    of label ids per sentence), counted as conlleval and seqeval count
    them: an entity starts at a B- tag, or at an I- tag after O or after
    another type, and a predicted entity is correct if its type and both
    ends match; per_type holds the three numbers per entity type."""
    def entities(seqs):
        found = set()
        for s, seq in enumerate(seqs):
            start, kind = None, None
            for i, t in enumerate([id2label[t] for t in seq] + ['O']):
                bio, _, typ = t.partition('-')
                if start is not None and (bio != 'I' or typ != kind):
                    found.add((kind, s, start, i))
                    start = None
                if bio == 'B' or (bio == 'I' and start is None):
                    start, kind = i, typ
        return found

    def prf(pred, gold):
        tp = len(pred & gold)
        p = tp / len(pred) if pred else 0.0
        r = tp / len(gold) if gold else 0.0
        return dict(precision=p, recall=r, f1=2 * p * r / (p + r) if tp
                    else 0.0)
    pred, gold = entities(pred_tags), entities(gold_tags)
    kinds = sorted({e[0] for e in pred | gold})
    return dict(**prf(pred, gold), per_type={k: prf(
        {e for e in pred if e[0] == k}, {e for e in gold if e[0] == k})
        for k in kinds})
```

### 词元头

Transformers 的词元分类器在每个位置上应用句子头的密集层、GELU
和范数，再经线性映射到九个标签。然而，BERT 的标注器读到的不只是一个句子。
它的作者把每个句子连同它在同一篇新闻文章中的周围文本一起输入，
即"最大文档上下文" :cite:`Devlin.Chang.Lee.ea.2018`，让一个名称
能借助文章此前对它的说法。我们的 CoNLL-2003 副本不标记文章在哪里结束，所以我们把每个句子
放在它在文件中的邻居之间，
轮流在前后各加一句，
直到窗口装下 256 个词元。只有中间的句子带有标签；它的邻居得到 $-100$，
被读取但不计分。

```{.python .input #bert-conll-context}
%%tab pytorch
def with_neighbours(df, budget=CONTEXT):
    """Each sentence of df among its neighbours, added alternately before
    and after while the window stays within budget tokens; only the
    sentence itself is labeled, its neighbours get -100."""
    sents, tags = df.tokens.tolist(), df.tags.tolist()
    n_tok = [len(tok(' '.join(w), add_special_tokens=False)['input_ids'])
             for w in sents]
    windows = []
    for i in range(len(sents)):
        lo, hi, total = i, i + 1, n_tok[i] + 2  # with [CLS] and [SEP]
        grown = True
        while grown:
            grown = False
            if lo > 0 and total + n_tok[lo - 1] <= budget:
                lo, total, grown = lo - 1, total + n_tok[lo - 1], True
            if hi < len(sents) and total + n_tok[hi] <= budget:
                hi, total, grown = hi + 1, total + n_tok[hi], True
        words = [w for k in range(lo, hi) for w in sents[k]]
        labels = [t if k == i else -100 for k in range(lo, hi)
                  for t in tags[k]]
        windows.append((*encode_words(words, labels), (lo, hi)))
    return windows

INPUTS = {'sentence': TAGGED, 'context': {
    s: with_neighbours(df) for s, df in conll.items()}}
assert all(sum(l != -100 for l in w[2]) == len(t) for s, df in conll.items()
           for w, t in zip(INPUTS['context'][s], df.tags))  # labels: middle
print('tokens per input, training set: ' + ', '.join(
    f'{k} {np.mean([len(w[0]) for w in v["train"]]):.0f}'
    for k, v in INPUTS.items()))
words = conll['valid'].tokens.tolist()
i = next(i for i, w in enumerate(words) if w[:5] == [
    'Texas', "'s", 'lead', 'over', 'Seattle'])
x, _, _, (lo, hi) = INPUTS['context']['valid'][i]
print(f'validation sentence {i}: a window of {len(x)} tokens, sentences '
      f'{lo} to {hi - 1}')
for k in range(i - 2, i + 2):
    d2l.print_wrapped(('>> ' if k == i else '   ') + ' '.join(words[k]),
                      width=96)
```

一个窗口装着约 250 个词元，而一个句子只有 22 个，所以每个 epoch 里
一个句子被读大约十一次：一次作为自己窗口里带标签的中间句，
其余作为邻居的上下文。打印出的窗口展示了邻居能提供什么。
单独读，
"Texas 's lead over Seattle in the West increased to six" 可能说的是两座城市。
往前一句，Cleveland 在美国联盟中区领先白袜队，
而 Seattle
是一支棒球队。

我们用同一个函数微调两个 epoch。学习率像句子任务那样选择，
在同样的四个速率之间，
在从训练集切出的 2,000 个句子上，从不在验证条目上。选出它的那些运行
在其余 12,041 个句子上训练。上面的扫描里
每个速率用一个种子决定；这里每个速率由三个种子的平均 span F1
计分。在选定的速率下，标注器随后在全部 14,041 个句子上训练。
该单元实时训练种子 0，并把它的 span F1 与三个存储的种子以及
`seqeval` 比较。

```{.python .input #bert-tagging}
%%tab pytorch
def train_tagger(seed, train, valid, lr):
    torch.manual_seed(seed)  # the new token head
    tagger, _ = d2l.load_encoder(ENC, head='token_cls', num_labels=len(
        id2label), dtype=torch.float32)
    r = d2l.finetune_classifier(tagger, [(w[0], w[2]) for w in train],
                                [(w[0], w[2]) for w in valid], lr, EPOCHS,
                                BATCH, seed)
    del tagger
    d2l.lm_free()
    return r

gold = conll['valid'].tags.tolist()
if 'bert-tagging' in RERUN:
    t0, out = time.perf_counter(), {'config': CONFIG['bert-tagging'],
                                    'carve': [], 'runs': []}
    carve = conll['train'].tags.tolist()[:N_CARVE]
    def run(inp, lr, seed, n_carve):  # the validation items ride along
        D = INPUTS[inp]
        r = train_tagger(seed, D['train'][n_carve:], D['train'][:n_carve] +
                         D['valid'], lr)
        p = r['eval_pred'][n_carve:]
        return dict(input=inp, lr=lr, seed=seed, seconds=r['seconds'],
                    peak_gib=r['peak_gib'], carve_f1=d2l.span_f1(
                        r['eval_pred'][:n_carve], carve, id2label)['f1']
                    if n_carve else None, **d2l.span_f1(p, gold, id2label),
                    pred=p)
    for lr in LRS:  # the rate, trained on all but the carve
        for seed in SEEDS:
            out['carve'].append(run('context', lr, seed, N_CARVE))
            del out['carve'][-1]['pred']
    out['lr'] = float(pd.DataFrame(out['carve']).groupby('lr').carve_f1
                      .mean().idxmax())  # the mean over the seeds
    for inp in ('context', 'sentence'):  # at that rate, all 14,041
        for seed in SEEDS:
            out['runs'].append(run(inp, out['lr'], seed, 0))
    out['minutes'] = (time.perf_counter() - t0) / 60
    d2l.lm_save_rerun(ARTIFACTS['bert-tagging'][1], write_json(out))
TAGGING = read_result('bert-tagging')
LR_TAG = TAGGING['lr']
if 'bert-tagging' in RERUN:  # seed 0 was just trained: its predictions
    r = {'eval_pred': next(x['pred'] for x in TAGGING['runs'] if (
        x['input'], x['seed']) == ('context', 0))}
else:
    r = train_tagger(0, INPUTS['context']['train'][:LIVE['tag_train']],
                     INPUTS['context']['valid'][:LIVE['tag_items']], LR_TAG)
gold = gold[:LIVE['tag_items']]
f1 = d2l.span_f1(r['eval_pred'], gold, id2label)
def names(seqs):
    return [[id2label[t] for t in s] for s in seqs]

oracle = seqeval_f1(names(gold), names(r['eval_pred']))
print(f'live, seed 0, {len(gold)} sentences: precision {f1["precision"]:.3f}, '
      f'recall {f1["recall"]:.3f}, F1 {f1["f1"]:.4f}; seqeval F1 {oracle:.4f}')
print(pd.DataFrame(f1['per_type']).round(3).to_string())

def names_of(tags):
    """(start, end, type) of each name in one sentence, as span_f1 counts."""
    out, start, kind = [], None, None
    for i, t in enumerate([id2label[t] for t in tags] + ['O']):
        bio, _, typ = t.partition('-')
        if start is not None and (bio != 'I' or typ != kind):
            out.append((start, i, kind))
            start = None
        if bio == 'B' or (bio == 'I' and start is None):
            start, kind = i, typ
    return out

words, found, other = conll['valid'].tokens.tolist(), [], []
for s, (g, p) in enumerate(zip(gold, r['eval_pred'])):
    pred = {(a, b): k for a, b, k in names_of(p)}
    for a, b, k in names_of(g):
        if k == 'ORG':  # each gold organization: what the tagger made of it
            found.append(pred.get((a, b), 'boundaries missed'))
            if found[-1] not in ('ORG', 'boundaries missed'):
                other.append((' '.join(words[s][a:b]), found[-1], s))
print(f'the {len(found)} gold ORG names, as tagged: ' + ', '.join(
    f'{k} {n}' for k, n in pd.Series(found).value_counts().items()))
for name, k, s in other[:3]:  # the first three tagged as another type
    d2l.print_wrapped(f'  {name} as {k}: {" ".join(words[s])}', width=96)
seeds_f1 = {x['seed']: x['f1'] for x in TAGGING['runs']
            if (x['input'], x['lr']) == ('context', LR_TAG)}
bound = max(0.01, np.ptp(list(seeds_f1.values())))  # the seeds' spread
print(f'stored, {len(seeds_f1)} seeds, with neighbours, learning rate '
      f'{LR_TAG:g}: F1 {min(seeds_f1.values()):.4f} '
      f'to {max(seeds_f1.values()):.4f},\n  seed 0 {seeds_f1[0]:.4f} (bound on '
      f'the live difference {bound:.3f})\n  {d2l.lm_peak()}')
assert abs(f1['f1'] - oracle) < 1e-9
assert SMALL or abs(f1['f1'] - seeds_f1[0]) <= bound
```

这条规则选出了 $8 \times 10^{-5}$ 的速率（我们稍后回到这个
选择）。标注器找到约 96% 的名称，
它预测的名称 95% 是对的，其约 0.96 的 span F1
等于 `seqeval` 的。三个存储的种子在第三位小数上一致。
人名和地名几乎解决，约 0.98。机构名
略低于 0.95，国籍、赛事和头衔的兜底类别 MISC 约在 0.9。
这一切都来自每词元一个向量上的小头，
与编码器一起微调。没有人写过一条关于大写字母的规则，也没有人列过一张城市清单。

机构名上出了什么问题？该单元跟踪验证集里 1,341 个 gold 机构名中的每一个。
标注器找到其中约 1,280 个。在它漏掉的六十来个里，
大约一半没有同两端的预测名称：名称被切得太短或太长，
或完全没有被标注。
其余的被给了另一个类型，打印出的例子说明了原因。
三者全部来自一篇关于一位美式橄榄球运动员退役的报道。
标注者把联盟标为机构名，而标注器称之为杂项名称；
"the wonderful fans of Philadelphia" 在标注者眼里
是球队的球迷，在标注器眼里是这座城市的球迷。
细心的读者
两种判断都说得通。

### 上下文与学习率

BERT 的论文报告其 base 模型在这个验证集上的 span F1 为 96.4
:cite:`Devlin.Chang.Lee.ea.2018`。邻居和学习率的选择为我们的结果贡献了什么？
存储的运行不用训练任何新东西就
回答了这两个问题。

```{.python .input #bert-tagging-ablation}
%%tab pytorch
tag_runs = pd.DataFrame(TAGGING['runs'])
by_lr = pd.DataFrame(TAGGING['carve']).groupby('lr')[['carve_f1', 'f1']]
print(f'with neighbours, trained on {len(conll["train"]) - N_CARVE:,} '
      f'sentences, {len(SEEDS)} seeds per rate:\n  span F1 on the {N_CARVE:,} '
      'carved sentences and on the validation set')
print(by_lr.agg(['mean', 'min', 'max']).to_string(
    float_format='{:.3f}'.format))
with open(d2l.lm_registered('lm-enc-bert-tagging-v1')) as f:  # first runs:
    v1 = json.load(f)  # sentences alone, a fixed rate
at = tag_runs[tag_runs.lr == LR_TAG].groupby('input').f1.agg(
    ['mean', 'min', 'max'])
at.index = [f'{k}, rate {LR_TAG:g}' for k in at.index]
at.loc[f'sentence, rate {v1["config"]["lr"]:g} (first runs)'] = \
    pd.Series([x['f1'] for x in v1['runs']]).agg(['mean', 'min', 'max'])
print(f'\ntrained on all {len(conll["train"]):,} sentences: validation '
      f'span F1 over {len(SEEDS)} seeds')
print(at.to_string(float_format='{:.3f}'.format))

def typed(pred):
    """Each gold name of the validation set as (its type, the type of a
    predicted name with the same two ends or None, sentence, start, end)."""
    return [(k, {(a, b): t for a, b, t in names_of(p)}.get((a, b)), s, a, b)
            for s, (g, p) in enumerate(zip(conll['valid'].tags, pred))
            for a, b, k in names_of(g)]

hit, typ = {}, {}
for inp, g in tag_runs[tag_runs.lr == LR_TAG].groupby('input'):
    typ[inp] = [typed(p) for p in g.pred]
    hit[inp] = np.array([[k == t for k, t, *_ in run] for run in typ[inp]])
    other = [sum(k == 'ORG' and t not in (None, 'ORG') for k, t, *_ in run)
             for run in typ[inp]]
    print(f'{inp}: gold ORG names given another type, {min(other)} to '
          f'{max(other)}')
fixed = hit['context'].all(0) & ~hit['sentence'].any(0)
lost = hit['sentence'].all(0) & ~hit['context'].any(0)
print(f'gold names right in every run with neighbours and in no run on '
      f'sentences alone: {fixed.sum()}; the reverse: {lost.sum()}')
for j in np.flatnonzero(fixed)[:5]:
    k, t, s, a, b = typ['sentence'][0][j]
    d2l.print_wrapped(f'  {" ".join(words[s][a:b])} is {k}, alone '
                      f'{t or "missed"}: '
                      f'{" ".join(words[s])}', width=96)
```

上面的表是速率的选择。在被切出的句子上，两个较高的速率持平，
0.941 与 0.940，在验证集上它们也持平。最低的速率 $2 \times 10^{-5}$ 落后
两个多点，BERT 常用的默认值 $5 \times 10^{-5}$ 在验证集上
落后约半个点。三个种子的均值挑了
$8 \times 10^{-5}$，即扫描为两个句子任务都选的速率。
既然两个较高的速率持平，
这段代码的另一次运行可能挑中另一个，
而验证集看不出任何损失。

下面的表把两处改动分开；三行都在全部 14,041 个句子上训练。仅更好的
速率就把 span F1 从 0.945 提到 0.951 至约 0.952。
把每个句子放进它的邻居中读
再带来约 0.6 个点，到 0.958，三个种子一致。
机构名获益最多：有邻居时约 35 个被给了别的类型，没有时约 50 个。
三十个名称在每次有邻居的运行里都对、在没有的运行里都不对，
七个反之。
打印出的名称是只看句子时悬而未决的那些。ATALANTA，
在一条关于转会的标题里，可能是一个地方；
再过两句，文章说它是一家 Serie A 俱乐部。
Jamaica，在一张短跑成绩的清单里，可能是一支队伍，也可能是一个国家。

于是，我们的头几次运行落后于 BERT 有两个原因。它们读每个句子时没有
它周围的文章，而 BERT 的标注器有；
它们以预先固定的速率训练，而不是选出来的。两者中缺少上下文代价更大。
这给 BERT 的 96.4 留下了约
0.6 个点，本节没有解释它。我们的窗口可能跨过一篇文章的末尾，因为这份副本
不标记文章边界；两者是不同的模型，在不同的文本上预训练；而且
一个单独报告的数字也带着它自己那几次运行
的运气。

## 编码器还是提示式解码器
:label:`subsec_lm_encoder_vs_decoder`

### 提示式解码器

现在可以回到开篇的问题，让解码器也上场。它从提示中的
$k$ = 0、4 或 8 个已解示例出发为验证条目标注。如同
:numref:`sec_lm_scoring`，每个标签词（MNLI 的
`yes`、`maybe` 或 `no`，SST-2 的 `negative` 或 `positive`）
轮流被追加到提示之后，
每词元对数概率最高的词获胜。示例的选择对少样本准确率的影响，类似种子对微调的影响，
所以 8 shot 的计分用了三组互不重叠的示例。

```{.python .input #bert-decoder}
%%tab pytorch
TIE = 0.5  # nats per token: margins bf16 moves when the batches differ

def query(task, row):
    if task == 'mnli':
        return (f'{row.premise.strip()}\nQuestion: {row.hypothesis.strip()} '
                'Yes, no, or maybe?')
    return row.sentence.strip()

def classify(task, k, rows, draw=0):
    """Scores (items, labels): each label word's log-probability per token
    after a prompt with k demonstrations of set draw."""
    demos = [(query(task, r), VERBAL[task][r.label])
             for r in DATA[task]['shots'][draw].iloc[:k].itertuples()]
    prompts = [d2l.fewshot_prompt(demos, query(task, r), fmt=FMT[task])
               for r in rows.itertuples()]
    return d2l.score_choices(dec, dtok, prompts, [' ' + v for v in VERBAL[
        task]], norm='token', batch_size=16).numpy()

dec, dtok = d2l.load_hf(DEC, dtype=torch.bfloat16 if GPU else torch.float32)
if 'bert-decoder' in RERUN:
    out = {'config': CONFIG['bert-decoder'],
           'eval': {t: D['eval_idx'] for t, D in DATA.items()},
           'pred': {}, 'timing': {}}
    for task, D in DATA.items():
        scores = {k: [classify(task, k, D['eval_df'], d)
                      for d in range(DRAWS[k])] for k in SHOTS}
        out['pred'][task] = {k: [s.argmax(-1).tolist() for s in v]
                             for k, v in scores.items()}
        if task == 'mnli':  # for the live check
            out['scores'] = np.round(scores[8][0], 4).tolist()
        out['timing'][task] = {k: ms_per_1k(lambda: classify(
            task, k, D['eval_df'].iloc[:BATCH]), BATCH, 1, 3) for k in SHOTS}
    d2l.lm_save_rerun(ARTIFACTS['bert-decoder'][1], write_json(out))
DECODER = read_result('bert-decoder')
assert all(DECODER['eval'][t] == D['eval_idx'] for t, D in DATA.items())
rows = {}
for task in DATA:
    for k in SHOTS:
        for d, pred in enumerate(DECODER['pred'][task][str(k)]):
            b = d2l.bootstrap_ci(np.array(pred) == np.array(SWEEP['eval'][
                task]['label']), cluster=DATA[task]['cluster'])
            rows[task, k, d] = {'accuracy': b.mean, 'CI low': b.ci[0],
                                'CI high': b.ci[1]}
print(pd.DataFrame(rows).T.rename_axis(['task', 'shots', 'draw']).round(3)
      .to_string())
print('MNLI, 8 shots, the three draws together: gold (rows) and predicted')
gold = np.tile(SWEEP['eval']['mnli']['label'], DRAWS[8])
print(pd.crosstab(pd.Categorical(gold, range(3)).rename_categories(
    LABELS['mnli']), pd.Categorical(np.concatenate(DECODER['pred']['mnli'][
        '8']), range(3)).rename_categories(LABELS['mnli']),
                  dropna=False).rename_axis(index=None, columns=None))
m = LIVE['dec_items']
live = classify('mnli', 8, DATA['mnli']['eval_df'].iloc[:m])
reg = np.array(DECODER['scores'][:m])
top2 = np.sort(reg, -1)[:, -2:]
clear = top2[:, 1] - top2[:, 0] > TIE  # not a near tie
agree = np.mean(live.argmax(-1)[clear] == reg.argmax(-1)[clear])
print(f'live, 8 shots, {m} MNLI items: largest score change '
      f'{np.abs(live - reg).max():.4f} nats per token\n  {np.sum(~clear)} '
      f'near ties (margin <= {TIE}); same prediction on {agree:.3f} of the '
      f'others\n  {d2l.lm_peak()}')
assert SMALL or agree == 1.0
```

在 SST-2 上，解码器不用示例从 0.71 起步，四个或八个示例时达到约
0.94。整个预训练期间它都在见这个任务，几个示例
就足以告诉它任务是哪一个。在 MNLI 上，它不用示例达到
0.40，略高于多数率，四个或八个示例时为 0.62 到 0.65，八个
并不比四个好。MNLI 把哪些配对叫作蕴含、中立或矛盾，
是它的标注者的约定，八个示例只能部分传达它。
混淆计数展示了差在哪部分。
在三组示例上，解码器把约 850 个被蕴含的配对和约 450 个矛盾
叫作中立，又把约 300 个中立的配对叫作蕴含、约 400 个
叫作矛盾。把蕴含当成矛盾、或反过来的情况，
不到 200 次：它的错误
几乎都在于 "maybe" 从哪里开始。

最后几行通过实时重新给 8-shot 的 MNLI 条目计分来检查存储的分数。
在 bf16 中，一个分数轻微依赖于批中的其他条目
（:numref:`sec_lm_scoring`），所以这个检查把
*近平局* 放在一边——两个最优标签相差不超过每词元
0.5 nats 的条目——并要求其他每个预测都复现。在 GPU 上，实时批就是存储的批，
没有哪个分数移动超过每词元 0.0001 nats，即存储值的舍入。
124 个近平局之外的每个预测都复现了。

### 词数基线

预训练到底需不需要？经典的下限是词数上的朴素贝叶斯
（:numref:`sec_mdl-naive_bayes`），它把文本中的词当作
在类别已知后相互独立，于是训练就是计数，预测就是连乘。
一个句对变成两个词袋，前提词与假设词用前缀
分开。

```{.python .input #bert-naive-bayes}
%%tab pytorch
words = CountVectorizer().build_analyzer()  # lowercase words

def bag(task, df):
    if task == 'sst2':
        return [words(s) for s in df.sentence]
    return [['p:' + w for w in words(p)] + ['h:' + w for w in words(h)]
            for p, h in zip(df.premise, df.hypothesis)]

NB = {}
for task, D in DATA.items():
    for n in SIZES[task]:
        vec = CountVectorizer(analyzer=lambda ws: ws)
        X = vec.fit_transform(bag(task, D['train_df'].iloc[:n]))
        nb = MultinomialNB().fit(X, D['train_df'].label.iloc[:n])
        NB[task, n] = nb.score(vec.transform(bag(task, D['eval_df'])),
                               D['eval_df'].label)
print(pd.Series(NB).unstack(0).round(3).to_string())
```

随着数据增长，朴素贝叶斯在 SST-2 上从 0.53 攀升到 0.78，但在 MNLI 上只从
0.38 到 0.42，勉强高于多数率。词数承载
情感。它们几乎不承载蕴含，蕴含取决于
假设的词与前提的词如何关联，
而两个词袋表示不了这一点。

### 每样例的开销

编码器读一个 MNLI 配对约 40 个词元。解码器每读一个条目都要重读它的八个
已解示例，而且读三遍，因为
`score_choices` 要为每个标签词各跑一遍提示。这是多少算术？
每个权重矩阵乘以每个词元的向量，每个权重贡献每词元一次乘法和一次加法。
一个有 $N$ 个参数、其中 $N_\textrm{emb}$ 个在嵌入表中的模型，对
$T$ 个词元的一个样例大约花费

$$
C = 2\, (N - N_\textrm{emb})\, T
$$
:eqlabel:`eq_lm_bert_flops`

个浮点运算。嵌入查找不是乘积。解码器与嵌入表共享的输出层，
只在被计分的少数位置上应用。
而注意力的 $T^2$ 项在几百个词元时很小。
开销因此随每个词元经过的权重数和读取的词元数增长。
`cost_per_example` 计算的是 :eqref:`eq_lm_bert_flops`。

```{.python .input #bert-cost}
%%tab pytorch
#@save
def cost_per_example(n_params, n_tokens, n_embed=0):
    """Forward FLOPs per example, 2 (n_params - n_embed) n_tokens: a
    multiply and an add per weight and token, embedding lookups excluded."""
    return 2 * (n_params - n_embed) * n_tokens
```

下一个单元在 bf16 下对 32 个 MNLI 条目给两个模型计时，并把实测比值与
估计值比较。

```{.python .input #bert-timing}
%%tab pytorch
B = BATCH if GPU else 4  # decoder items timed
warm, reps = (3, 10) if GPU else (0, 1)
X = pad([x for x, _ in DATA['mnli']['eval'][:BATCH]])
items = DATA['mnli']['eval_df'].iloc[:B]
ms = {'encoder': ms_per_1k(lambda: clf16(*X), BATCH, warm, reps),
      'decoder': ms_per_1k(lambda: classify('mnli', 8, items), B,
                           min(warm, 1), max(1, reps // 3))}
demos = [(query('mnli', r), VERBAL['mnli'][r.label])
         for r in DATA['mnli']['shots'][0].iloc[:8].itertuples()]
tokens = {'encoder': X[1].sum(1).float().mean().item(),  # without padding
          'decoder': np.mean([sum(len(dtok(
    d2l.fewshot_prompt(demos, query('mnli', r), fmt=FMT['mnli']) + ' ' + v)
    ['input_ids']) for v in VERBAL['mnli']) for r in items.itertuples()])}
flops = {'encoder': d2l.cost_per_example(
    sum(p.numel() for p in clf16.parameters()), tokens['encoder'],
    clf16.encoder.get_input_embeddings().weight.numel()),
         'decoder': d2l.cost_per_example(
    sum(p.numel() for p in dec.parameters()), tokens['decoder'],
    dec.get_input_embeddings().weight.numel())}
print(pd.DataFrame({'tokens per example': tokens, 'GFLOPs per example':
                    {m: f / 1e9 for m, f in flops.items()},
                    'ms per 1,000, live': ms, 'ms per 1,000, stored': {
                        'encoder': SWEEP['timing']['mnli'],
                        'decoder': DECODER['timing']['mnli']['8']}}
                   ).round(1).to_string())
print(f'decoder / encoder: measured {ms["decoder"] / ms["encoder"]:.0f}x, '
      f'FLOPs {flops["decoder"] / flops["encoder"]:.0f}x; '
      f'{torch.cuda.get_device_name() if GPU else "CPU"}, attention '
      f'{clf16.encoder.config._attn_implementation}')
n_pad = X[0].shape[1]  # the encoder computes every padded position
q_only = np.mean([len(dtok(d2l.fewshot_prompt([], query('mnli', r),
                                                fmt=FMT['mnli']) + ' '
                           + VERBAL['mnli'][r.label])['input_ids'])
                  for r in items.itertuples()])  # 0 shots, one label word
print(f'encoder: the batch is padded to {n_pad} tokens, '
      f'{n_pad / tokens["encoder"]:.1f}x the tokens counted per pair')
q_flops = d2l.cost_per_example(sum(p.numel() for p in dec.parameters()),
                               q_only,
                               dec.get_input_embeddings().weight.numel())
print(f'decoder, the query alone with one label word: {q_only:.0f} tokens, '
      f'FLOPs {q_flops / flops["encoder"]:.0f}x the encoder')
for task in DATA:  # the stored timings of both tasks, 8 shots
    e, d = SWEEP['timing'][task], DECODER['timing'][task]['8']
    print(f'stored, {task}: encoder {e:,.0f}, decoder {d:,.0f} ms per 1,000; '
          f'decoder / encoder {d / e:.0f}x')
del dec, clf16
d2l.lm_free()
```

这个估计是两个因子的乘积。解码器每条目读 1,543 个词元，
编码器读 40 个，约 38 倍，
每个词元经过的权重约 13 倍（每词元 2.8 对 0.22
 GFLOPs）。合起来接近编码器每样例运算量的
500 倍。时钟显示的只有约 100 倍，
每千个条目不足半秒对约 48
秒。解码器每秒计算的
是编码器的四到五倍。词元数没算进去的填充，占了约两倍。
编码器的批被填充到 87 个词元，即它最长的配对，
是每配对计数的 40 个词元的 2.2 倍，
而编码器对每个填充位置都计算。其余来自短配对的小矩阵
乘积，它们让 GPU 部分闲置，而解码器的长提示把它填满。

100 这个因子里，多少属于解码器，多少属于我们运行它的方式？
有两部分是我们造成的。三个标签词都是单词元，
所以一遍提示本可以给三个都计分。
而且，把共享的已解示例的键和值计算一次的服务器只读它们一次
（习题 :exref:`ex_lm_bert-prefix`）。
剩下的是查询：前提和假设加上
围绕它们的一个问题，再加一个标签词。
输出把它算在 49 个词元上，对编码器那 40 个配对词元，
每个经过 13 倍的权重，
合 16 倍于编码器的运算量。我们测得的因子约为 100；
缓存去不掉的因子是 16。在 SST-2 上，提示更短、两个标签词，
存储的计时把解码器放在编码器的约 30 倍。
一个微调过的解码器每词元同样要经过 13 倍的
权重，而且它会放弃让提示有吸引力的东西：
任务改变时
不需要训练。

### 学习曲线与交叉点

图展示了准确率对带标注样例数（左）和对每千样例秒数（右）的关系，
均为对数尺度，MNLI 在上。标注要花费标注者
八个已解示例不必花的时间，这就是左图用带标注样例数来度量两个模型的
原因。带的宽度覆盖编码器的种子和解码器的三组 8 个已解示例；
在 0 和 4 shot 时，它们是一组示例的区间。
虚线是多数率。左边，
请找编码器曲线穿过 8-shot 带的规模。右边，
每个解码器点都标着它的 shot 数，编码器的点是最大训练集上的
那次运行。

```{.python .input #bert-curve}
%%tab pytorch
def correct(pred, task):
    return np.array(pred) == np.array(SWEEP['eval'][task]['label'])

def decoder_band(task, k):
    """Accuracy at k shots: mean, low, high over the demonstration sets, or
    the bootstrap interval of a single set."""
    preds = DECODER['pred'][task][str(k)]
    if len(preds) > 1:
        accs = [correct(p, task).mean() for p in preds]
        return np.mean(accs), min(accs), max(accs)
    b = d2l.bootstrap_ci(correct(preds[0], task), cluster=DATA[task]['cluster'])
    return b.mean, *b.ci

fig, axes = d2l.plt.subplots(2, 2, figsize=(8, 7))
for ax, task in zip(axes, ('mnli', 'sst2')):
    ylabel = {'mnli': 'MNLI', 'sst2': 'SST-2'}[task] + ' accuracy'
    acc = runs.query('task == @task').groupby('n').acc
    sizes, big = acc.mean().index.to_numpy(), acc.get_group(acc.mean().index[-1])
    dec_acc = {k: decoder_band(task, k) for k in SHOTS}
    series = {'encoder (seed range)': (acc.mean(), acc.min(), acc.max())}
    series |= {f'decoder, {k} shots' + (f' ({DRAWS[k]} sets)' if DRAWS[k] > 1
                                        else ''): tuple([v] * len(sizes) for v
                                                        in b)
               for k, b in dec_acc.items()}
    series['naive Bayes'] = ([NB[task, n] for n in sizes],) * 3
    majority = np.bincount(SWEEP['eval'][task]['label']).max() / len(
        SWEEP['eval'][task]['label'])
    d2l.plot_intervals(sizes, series, 'labeled examples', ylabel,
                       kind='band', xscale='log', reference=majority,
                       axes=ax[0])
    sec = [SWEEP['timing'][task] / 1e3] + [DECODER['timing'][task][str(
        k)] / 1e3 for k in SHOTS]  # x: one cost per model
    none = [np.nan] * len(SHOTS)
    d2l.plot_intervals(sec, {
        'encoder, largest training set': ([big.mean(), *none],
                                       [big.min(), *none], [big.max(), *none]),
        'decoder, 0, 4, 8 shots': tuple([np.nan] + [b[i] for b in
                                                    dec_acc.values()]
                                        for i in range(3))},
        'seconds per 1,000 examples', ylabel, xscale='log',
        reference=majority, axes=ax[1])
    for x, k, (y, _, _) in zip(sec[1:], SHOTS, dec_acc.values()):
        left = k == SHOTS[1]  # the middle point's label clears the last
        ax[1].annotate(f'{k} shots', (x, y), xytext=(-7 if left else 7, -4),
                       textcoords='offset points', fontsize='small',
                       ha='right' if left else 'left')
    ax[1].set_xlim(right=3 * max(sec))  # room for the last label
    ax[1].set_xscale('log')  # standard log ticks, not one per cost
for top, bottom in zip(*axes):  # the top row's legends serve both rows
    top.legend(fontsize='small')
    bottom.get_legend().remove()
axes[0][0].get_legend().remove()  # the curves' legend goes below the plots
fig.legend(*axes[0][0].get_legend_handles_labels(), loc='lower center',
           ncol=3, fontsize='small')
fig.subplots_adjust(bottom=0.16)
```

在右边的图中，编码器远远坐在 8-shot 解码器的左边，在 MNLI 上差两个
数量级，在 SST-2 上差一个多，而准确率相等或更高。左边的图
需要更多小心。

编码器在哪里超过解码器？从图上读出的交叉点
很容易正是我们希望的那个交叉点，
所以我们不用眼睛，改用一条严格的规则。规则把三个种子中的每一个
与三组示例中的每一组配对。对每个配对，该单元计算准确率差的
配对 bootstrap 区间，它对两个模型在同一批重采样条目上计分
（在 MNLI 上按前提重采样），使它们共享的难度相互抵消。一个规模被
*超过*，当

- 九个区间在编码器一侧都不含零，
  并且
- 种子范围与各组示例上的范围都窄于平均差距。

*交叉点* 是使每个更大规模都被超过的
最小规模。

```{.python .input #bert-crossing}
%%tab pytorch
def crossing(task):
    """Per size: the encoder against 8 shots for every (seed, demonstration
    set) pair; the crossing is the smallest size from which on every size
    is 'encoder ahead'."""
    cl, rows = DATA[task]['cluster'], {}
    decs = [correct(p, task) for p in DECODER['pred'][task]['8']]
    dec_range = np.ptp([d.mean() for d in decs])
    for n, group in runs.query('task == @task').groupby('n'):
        diffs = [d2l.paired_bootstrap(correct(p, task), d8, cluster=cl)
                 for p in group.pred for d8 in decs]
        accs, gap = group.acc.to_numpy(), np.mean([d.mean for d in diffs])
        signs = {int(np.sign(d.ci[0])) if d.ci[0] * d.ci[1] > 0 else 0
                 for d in diffs}
        clear = len(signs) == 1 and max(np.ptp(accs), dec_range) < abs(gap)
        rows[n] = {'seeds': len(accs), 'encoder': accs.mean(),
                   'seed range': np.ptp(accs), 'gap to 8 shots': gap,
                   'CIs from': min(d.ci[0] for d in diffs),
                   'CIs to': max(d.ci[1] for d in diffs), 'verdict': (
                       {1: 'encoder ahead', -1: 'decoder ahead'}[signs.pop()]
                       if clear and 0 not in signs else 'within noise')}
    table = pd.DataFrame(rows).T.infer_objects()
    ahead = (table.verdict == 'encoder ahead').to_numpy()
    on = np.logical_and.accumulate(ahead[::-1])[::-1]  # and every larger n
    return table, dec_range, table.index[on][0] if on.any() else None

for task in ('mnli', 'sst2'):
    table, dec_range, n = crossing(task)
    print(f'{task}: the encoder passes 8 shots from n = '
          f'{n or "none measured"} on\n  range over the {DRAWS[8]} '
          f'demonstration sets {dec_range:.3f}')
    print(table.to_string(float_format=lambda v: f'{v:.3f}'))
```

在 MNLI 上，解码器在 250 个配对时明显领先。1,000 个时二者持平：
平均差距到小数点后两位是零，
九个区间在它两侧各延伸 0.05。从 4,000 个配对起，
编码器在每个配对下都领先，先 0.13，
再在 16,000 时 0.21，所以交叉点是
4,000。在 SST-2 上没有交叉点。
解码器领先到 2,000 个句子，8,000 时剩下的 0.01 差距在噪声之内。
编码器在情感上追平了，但没有超过。

这就是开头那个问题的答案，它有两个版本。在一个八个示例传达不了其约定的任务上，
编码器需要约一千个标注才能追平，
几千个才能领先。在一个解码器见到示例之前就大体知道的任务上，
八千个标注也只能让编码器追平。
界线画在哪里，取决于解码器已经知道多少任务。
开销不取决于此：在每个规模上，
编码器给一个 MNLI 配对标注所花的时间约为我们的解码器的百分之一，
运算量约为一个缓存了示例的解码器的
十六分之一。

### 按情境选择

:numref:`tab_lm_bert_when` 把这些测量变成建议。

:按情境选择微调编码器还是提示式解码器。
:label:`tab_lm_bert_when`

| 情境 | 偏好 | 原因 |
|---|---|---|
| 没有标注，或几百个 | 提示式解码器 | 在 250 个 MNLI 配对和 100 到 2,000 个 SST-2 句子上，解码器领先 |
| 固定任务的数千个标注 | 微调的编码器 | 在 MNLI 上它 1,000 个配对时与 8 shot 持平、4,000 起领先；在 SST-2 上 8,000 时追平 |
| 条目多、要求高吞吐 | 微调的编码器 | 每个 MNLI 配对时间约为我们解码器的百分之一；即使缓存示例，运算量也约为十六分之一 |
| 标签集经常变化 | 提示式解码器 | 新标签就是新提示，不是新的训练 |
| 每个词都要标签 | 微调的编码器 | 每词元一个向量，由一个小头读取 |
| 答案必须写出或解释 | 解码器 | 编码器头输出的是固定集合中的一个标签 |

开篇的客服团队，为一个固定的主题集合拥有数千条带标注的消息、每小时
涌进上万条新消息，属于第二行和第三行。如果它的主题每月都变，
它就属于第四行。


本节的每个任务都有一个自己的模型，在它自己的标注上训练。搜索
需要别的东西。一个问题必须与数百万个段落比较，
多到不可能在交叉编码器里逐一配对，
而且没有任何标签集能描述它将被问到的
问题。它需要每段文本一个向量，计算一次，服务于每个问题。
这个编码器能否提供这样一个向量，是
:numref:`sec_lm_text_embeddings` 的主题。

## 小结

从提示出发为文本标注的解码器，每读一个条目都要重读它的已解示例，
一旦任务固定、标注不断积累，这就很浪费。
掩码词元编码器从两侧的文本
为每个词元计算一个向量，一个小头带着编码器的全部权重微调后，
把这些向量变成每句、每对或每词一个标签。
对照带 8 个已解示例的
Qwen3-1.7B，ModernBERT-base 在约 1,000 个带标注配对时于推理上追平，
4,000 起领先。按我们的运行方式，
它每配对耗时百分之一，即使解码器缓存示例，
它的运算量也只有约十六分之一。
在解码器已大体知道的情感上，它只是追平。
这些数字带着两个告诫：少样例上的微调需要足够的优化器步，种子的数据才有意义；
而一个从不读前提的模型能把 MNLI 的一半以上标对。
词元头以约 0.96 的 span F1 标注名称，比它在固定速率下单独读句子时高出
近一个点；增益来自像 BERT 的作者那样把每个句子放进邻居中读，
以及选择学习率。
提示适合少标注和变化的任务，
微调的编码器适合有数千标注、许多条目的
固定任务。

## Exercises

1. [code] **峰值内存与批大小。** 在 4,000 个配对上以批大小 8、16、32 和 64 微调
   MNLI 分类器一个 epoch。把每个批都填充到 128 个词元，使长度不变化，并记录
   `finetune_classifier` 的 `peak_gib`。
    1. 把峰值拟合成批大小的线性函数。把截距与权重、梯度和
       AdamW 矩的每参数 16 字节比较，把斜率与
       每序列保留的激活值的估计比较：斜率对应于
       每词元和每层多少个宽度 768 或 1,152
       （ModernBERT 门控前馈层的宽度）的向量？
    1. 预测一张 24 GB 卡上能装下的最大批，并检查它。
    1. 在 autocast 下，多数被保存的激活是 bf16
       （层范数以 fp32 运行并保存）。如果全部以 fp32 保存，斜率会多大？
       那时多大的批能装下？
   :exlabel:`ex_lm_bert-memory`

1. **80/10/10 下的掩码词元损失。** 设 $p = 0.15$ 为被选中词元的占比，
   $V$ 为词表大小，$\mathcal{S}$ 为被选中的位置；损失是
   $-\sum_{t \in \mathcal{S}} \log q_t(x_t)$，其中
   $q_t$ 是模型在给定被破坏输入时位置 $t$ 处的分布。
    1. 证明损失对未选中位置的 logits 的梯度为零。那么，
       这样一个位置上的向量如何还能收到任何
       梯度？
    1. 某个位置显示一个在数据中频率为
       $f$ 的普通词元 $v$。作为 $f$、$p$ 和 $V$ 的函数，
       计算该位置被计分的概率，以及
       在它被计分的条件下其目标为 $v$
       的概率。对 $V = 50{,}368$ 求两者的值，一次用
       $f = 1/V$（词元均匀抽取，如统计占比的
       单元那样），一次用 $f = 10^{-3}$。
    1. 用这个结果解释，为什么这样训练的模型在大多数位置上以高概率预测
       它看到的那个词元，以及这对微调为什么有用。如果每个被选中的词元都被换成
       `Mask`，损失会在一个显示 $v$ 的
       位置上教给模型什么？

1. [code] **假设泄露了什么。** 仅在 MNLI 假设词的词袋上拟合朴素
   贝叶斯，使用朴素贝叶斯单元的向量化器和仅假设编码器的 5,000 个训练假设。
    1. 把它的逐类准确率与
       :numref:`subsec_lm_bert_hypothesis_only` 的仅假设
       编码器的比较。每个模型对哪个类别预测得
       最好？
    1. 对每个类别，列出比值
       $p(\textrm{word} \mid \textrm{class}) / p(\textrm{word})$ 最大的十个词。
       它们对假设的写法有什么提示？
    1. 在完整编码器做对的验证配对上，仅假设编码器也做对的
       频率是多少？这对 0.84 中需要前提的
       占比有什么提示？

1. [code] **首词元还是均值。** 以 `pooling='cls'` 在 4,000 个 MNLI 配对上、
   用三个种子微调 `PooledClassifier`，并在相同条目上用配对 bootstrap 与存储的均值
   汇聚运行比较。
   在运行之前，先写下哪个结果会改变你对从配置读取
   `classifier_pooling` 的看法，哪个不会。然后用全新初始化的
   密集层和范数再微调两种汇聚各一次。预训练的那对对哪种汇聚有
   帮助吗？
   :exlabel:`ex_lm_bert-pooling`

1. **前缀缓存与盈亏平衡。** 本节的 8-shot 解码器要读一个提示的
   三份副本，提示的前半部分——已解示例——对每个条目都是
   相同的。
    1. 把共享前缀缓存起来、三个单词元标签词从一遍中计分后，
       每个条目仍要花它的查询和一个
       标签词，49 个词元和 16 倍于编码器的运算量。
       测量前缀的长度，并检查前缀、查询
       和标签词的三份副本给出每条目计数的 1,543 个词元。
       然后把编码器的填充也算上，它的批
       32 中每配对 87 个词元：:eqref:`eq_lm_bert_flops` 的比值变成多少，
       怎样对编码器的配对分批才能把它拉回 16 附近？
    1. Qwen3-1.7B 的 28 层中每层为 8 个宽度 128 的头存储键和值，
       每词元 $2 \cdot 28 \cdot 8 \cdot 128$ 个两字节的数
       （:numref:`subsec_lm_icl_vs_probe`）。缓存的前缀占多少内存，
       与一批 32 个查询的缓存相比如何？
    1. 微调每个样例、每遍历数据一次约花三次前向，
       因为反向传播为前向的
       每个乘积计算两个乘积。用 :eqref:`eq_lm_bert_flops` 计算，
       在多少个查询之后，在 4,000 个配对上微调加编码器推断在运算量上
       比缓存的 8-shot 提示更便宜？如果把 4,000 个标签的标注者时间也算进去，
       答案会不同吗？
   :exlabel:`ex_lm_bert-prefix`

1. [code] **每个规模一个学习率。** 这个配方每个任务在最大规模上选一次
   学习率，并至少训练 300
   步。
    1. 在 250 和 1,000 个 MNLI 配对上，为该规模从网格中选学习率：一次在
       2,000 个留出配对上，一次在从训练集自身切出的 50 个配对上、
       在其余数据上训练。
    1. 对两种选择重新计算与 8-shot 解码器的交叉点。编码器在 1,000 个配对时
       超过解码器吗？
    1. 把 1,000 个配对训练 1,000 步而不是 320 步。准确率或种子范围
       变了吗？这对 300 步的下限说明了
       什么？
    1. 只有 250 个标注的团队能做两种学习率选择中的哪一种？另一种
       要他们付出多少标注？
   :exlabel:`ex_lm_bert-schedule`

1. [code] **抽取式问答。** 给句对
   `[CLS] question [SEP] context [SEP]` 的每个上下文词元
   放一个起始 logit 和一个结束
   logit，在 SQuAD v1.1 的 10,000 个问题上
   微调一个 epoch，其答案是上下文的片段。
   预测起始与结束 logit 之和最高、且结束不早于起始的片段，
   并在其验证集上报告精确匹配和
   词元级 F1。然后用 :numref:`subsec_lm_bert_tagging` 的标注器处理答案为名称的问题的
   上下文。失败的问题是否更多是标注器漏掉其答案的那些，
   这对两个头从同样的词元向量中读取了什么有什么提示？

1. [code] **词元头上的 CRF。** 词元头独立预测每个词的
   标签，所以它可能在 `B-PER` 之后输出 `I-ORG`。在首词元的
   logits 之上加一个
   线性链条件随机场，通过最大化 gold 标签序列的对数似然联合训练它，
   并用 Viterbi 算法解码。测量三个种子上 span F1 相对带邻居的
   存储种子的变化，并统计
   有无 CRF 时
   无效标签转移的数量。

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §19.2]{.kicker}

预训练编码器<br>**掩码词元 · ModernBERT · 三个头 · 种子 · 编码器还是提示**
:::
:::

::: {.slide title="微调的编码器给 MNLI 的标注比提示更好，也快得多"}
[问题]{.kicker}

MNLI：前提是蕴含、矛盾还是不排除一个假设？两个模型用同样的 2,000 个
验证配对，一块 RTX 4090。

| 模型 | 带标注样例 | 准确率 | 每千配对秒数 |
|---|---|---|---|
| ModernBERT-base，微调（3 个种子的均值） | 16,000 | 0.84 | 0.4 |
| Qwen3-1.7B，8 个已解示例（3 组的均值） | 8 | 0.63 | 48 |

::: {.d2l-note .warn}
这不是一次公平的比较：编码器从 16,000 个标注中学习，解码器从
8 个。编码器需要多少标注才能超过提示？
:::
:::

::: {.slide title="读完本讲你能做到"}
[目标]{.kicker}

- 说出掩码词元编码器计算什么，以及为什么 BERT 只遮住它计分词元的
  80%；
- 计算交替注意力在给定输入长度下节省多少；
- 微调一个句子头、一个句对头和一个词元头；
- 区分种子噪声与一次太短的运行，并索要一个仅假设
  基线；
- 依据标注与开销在微调的编码器和提示式解码器之间做
  选择。

**贯穿示例：** ModernBERT-base（1.49 亿参数）对
Qwen3-1.7B，在 MNLI（配对）、SST-2（情感）和 CoNLL-2003（名称）上。
:::

::: {.slide title="有了数千个标注和源源不断的条目，微调的编码器接管"}
[本讲位置]{.kicker}

::: {.cols .vc}
::: {.col}
| 脉络 | 小节 |
|---|---|
| 向量 | 词嵌入 |
| | **预训练编码器** |
| | 文本嵌入 |
| 发现之后 | 稀疏、稠密与近似检索 |
| 使用所发现的 | 检索增强生成 |
| | RAG 的失败与修复 |
:::

::: {.col .narrow}
- **用到：**在遮住的字节上训练的双向编码器；按标签对数概率读取的
  少样本提示。
- **跳过：**预训练编码器；只调一部分权重。
:::
:::
:::

::: {.slide title="一对输入，十六个向量输出，每个都来自整个输入"}
[已发布的编码器]{.kicker}

`[CLS] A Ġman Ġplays Ġa Ġguitar Ġon Ġstage . [SEP] Someone Ġis Ġmaking Ġmusic . [SEP]`

- `[CLS]` 开头，`[SEP]` 结束每段文本，没有段 id；Ġ：一个前导空格。
- 输出 (1, 16, 768)：两段文本一起读，一个 **交叉编码器**。

| 四个句子中两个向量的余弦 | 嵌入层 | 最后一层 |
|---|---|---|
| "bank"，同词义（两个在水边；两个管钱） | 1.00 | 0.81, 0.85 |
| "bank"，其他词义（三对） | 1.00 | 0.65 到 0.72 |
| 同一句中的 "bank" 与 "the"：下限 | 0.01 | 0.32 |

::: {.d2l-note}
一张词向量表给 "bank" 一个点。编码器给它每句
一个点，而且每个同词义对都高于每个跨词义对。
:::
:::

::: {.slide title="掩码词元编码器从两侧填一个空"}
没有因果掩码：每个词元都注意到每个词元。预训练遮住
词元并预测它们，$\max \sum_{t \in \mathcal{M}} \log p(x_t \mid \mathbf{x}_{\setminus \mathcal{M}})$，
其中 $\mathcal{M}$ 是被遮住的位置。

| 文本 | 五种最可能的填法 |
|---|---|
| The capital of France is `[MASK]`. | Paris 0.92, Lyon 0.04, Nancy 0.02, Nice 0.01, Orleans 0.00 |
| He drank a cup of `[MASK]` before work. | coffee 0.61, tea 0.21, water 0.08, milk 0.04, wine 0.01 |
| The encoder reads the words on `[MASK]` sides of the gap. | both 0.94, the 0.03, opposite 0.01, two 0.01, all 0.01 |

::: {.d2l-note}
"both" 需要空隙之后的那个词。这个头预测的是词，不是标签：
每个任务一个新头。
:::
:::

::: {.slide title="BERT 给 15% 的词元计分，其中只有 80% 显示 [MASK]"}
| 被选中的 15% 中 | 变成 | 原因 |
|---|---|---|
| 80% | `[MASK]` | 这个头为之而生的填空 |
| 10% | 一个随机词元 | 一个可见的词元可能是错的 |
| 10% | 保持不变 | 一个可见的词元也可能被计分 |

以一百万个词元 id 计数：15% 被选中；其中 80% `[MASK]`为随机，10%
保留；特殊词元从不。所以全部词元的 12% 显示 `[MASK]`.

::: {.d2l-note}
`Mask` 从不出现在微调文本中，而任何位置都可能被问到
它自己的词元。但在 BERT 的消融中，微调对这一配比
"出人意料地稳健"。
:::
:::

::: {.slide title="BERT 的后继者们训练得更久，或改变了目标"}
- **下一句预测：**BERT 的第二个目标，
  基于 `[CLS]` 向量：文本 B 是否跟在文本 A 之后？
  后继者们把它抛弃了。
- **RoBERTa：**每次读入文本都重新抽掩码；在多得多的文本上训练更久。
  BERT 是训练不足，而非设计失误。
- **ELECTRA：**一个小生成器替换词元；编码器对
  **每个**词元判断它是否被替换，每个位置都有训练信号，而不是 15%。
- **T5：**由解码器写出的被遮片段；每个任务都是文本对文本，朝着
  一切都靠写文本来完成的解码器迈出一步。
:::

::: {.slide title="ModernBERT 保留 BERT 的目标，重建了块"}
::: {.cols .vc}
::: {.col}
| 字段 | ModernBERT-base |
|---|---|
| 层数、宽度、头数 | 22, 768, 12 |
| 参数量 | 1.49 亿 |
| 目标 | 掩码词元；没有下一句预测 |
| 最长输入 | 8,192 个词元（BERT：512） |
| 注意力 | 每三层一层全局（所有词元），其余局部（窗口 128，两侧各 64） |
| 头中的汇聚 | 均值 |
:::

::: {.col .narrow}
- 后文要紧的两行：**均值汇聚**（头必须遵循它）和
  **交替注意力**（长输入的开销）。
- 门控前馈层、旋转位置、块中无偏置：
  块的细节。
:::
:::
:::

::: {.slide title="Alternating Attention Scores 37% of the Pairs at 8,192 Tokens"}
$$s(T) = \frac{n_g T^2 + n_l T w}{(n_g + n_l) T^2} = \frac{n_g T + n_l w}{(n_g + n_l) T}$$

$s$：被评分的位置对数，占全注意力的比例。$T$：输入词元数。$n_g = 8$ 个全局层、$n_l = 14$ 个局部层，窗口 $w = 128$。位置对按布尔掩码计数：

| $T$ | 每个全局层 | 每个局部层 | 计数占比 | 公式占比 |
|---|---|---|---|---|
| 512 | 262,144 | 61,888 | 0.51 | 0.52 |
| 8,192 | 67,108,864 | 1,052,608 | 0.37 | 0.37 |

::: {.d2l-note}
对长输入，$s \to n_g / (n_g + n_l) = 8/22$：成本由全局层决定。
:::
:::

::: {.slide title="检查：窗口何时毫无节省？"}
[检验你的理解]{.kicker}

局部层在 $|i - j| \le 64$ 时让词元 $i$ 注意到 $j$。一个 MNLI 样本约有 40 个词元。交替注意力在它上面节省了多少？

::: {.fragment .fade-up}
::: {.d2l-note}
**答案：**毫无节省。$T \le 65$ 时每个窗口都覆盖整个输入，每个局部层都等同于全局层。节省只出现在长文本上：512 词元时减半。
:::
:::
:::

::: {.slide title="一个编码器服务三个任务；只有输入和头在变"}
[句子与句对分类]{.kicker}

| 任务 | 输入 | 读取的向量 | 输出 |
|---|---|---|---|
| 句子（SST-2） | `[CLS] sentence [SEP]` | 词元上的均值 | 2 个 logits |
| 句对（MNLI） | `[CLS] premise [SEP] hypothesis [SEP]` | 词元上的均值 | 3 个 logits |
| 标注（CoNLL-2003） | `[CLS]` 句子及其邻居 `[SEP]` | 每个词的首词元 | 每词 9 个 logits |

::: {.d2l-note}
每个头：取自预训练掩码词元头的 dense、GELU 和 norm，再加一个新的线性映射。
微调训练全部权重。
:::
:::

::: {.slide title="Our Pooled Head Reproduces the Library's Logits"}
$$\bar{\mathbf{h}} = \frac{1}{T}\sum_{t=1}^{T} \mathbf{h}_t, \qquad \mathbf{z} = \mathbf{W}_\textrm{c}\, \textrm{LN}\big(\textrm{GELU}(\mathbf{W}_\textrm{d}\bar{\mathbf{h}})\big) + \mathbf{b}_\textrm{c}$$

$\mathbf{h}_t$：$T$ 个词元中第 $t$ 个的最终向量，不计填充。
$\mathbf{W}_\textrm{d}$：$768 \times 768$。$\mathbf{W}_\textrm{c}$、
$\mathbf{b}_\textrm{c}$：每类一行。LN：层范数。

- 库的权重靠重命名严格加载。
- 八个做了填充的 MNLI 配对：最大 logit 差在 fp32 和 bf16 中都是 0.0，
  同样的运算、同样的顺序。

::: {.d2l-note .rule}
从配置读取 `classifier_pooling`：这个检查点用均值
汇聚，不用 `[CLS]`。
:::
:::

::: {.slide title="微调训练每一个权重，小步进行，至少 300 步"}
- AdamW，权重矩阵的权重衰减 0.01，梯度按范数 1 裁剪。
- 学习率：前 10% 的步预热，然后线性衰减；在留出训练配对上从
  $\{2, 5, 8, 15\} \times 10^{-5}$ 中选出
  （$8 \times 10^{-5}$）。
- 批 32；两个 epoch，或更多以到 300 步。
- 一个种子固定新层的初始化和批顺序，别的都不
  固定。

::: {.d2l-note}
权重、梯度和两个矩每参数 16 字节：1.49 亿参数 2.4 GB，
外加激活值。
:::
:::

::: {.slide title="太少的优化器步看起来像种子噪声"}
[种子与样本规模]{.kicker}

MNLI 准确率，三个种子的均值，括号中为种子范围。多数率：0.36。

| 带标注配对 | 250 | 1,000 | 4,000 | 16,000 |
|---|---|---|---|---|
| 两个 epoch：步数 | 16 | 64 | 250 | 1,000 |
| 准确率 | 0.38 (0.05) | 0.47 (0.16) | 0.75 (0.10) | 0.84 (0.00) |
| 至少 300 步 | 304 | 320 | 375 | 1,000 |
| 准确率 | 0.44 (0.02) | 0.63 (0.02) | 0.76 (0.03) | 0.84 (0.00) |

- 1,000 个配对：同样的数据，五倍的步数，种子便一致了。
- 250 个配对、两个 epoch：范围小，只因每个种子都坐在
  多数率附近。

::: {.d2l-note}
种子之间的一致说明结果可复现，不说明它
好。
:::
:::

::: {.slide title="去掉前提，编码器在 MNLI 上仍得 0.53"}
仅在 5,000 个假设上训练；区间对前提重采样。

@!bert-hypothesis-only

- 标注者的措辞预测标签：矛盾配否定，
  中立配添加的细节。
- 一半以上的配对做对了，而每条只读了一半。

::: {.d2l-note .rule}
在推理得分旁边报告仅假设基线。
:::
:::

::: {.slide title="词元向量上的小头以 0.96 的 span F1 标注名称"}
[词元标注]{.kicker}

| 词元 | `[CLS]` | `Peter` | `ĠBlack` | `burn` | `[SEP]` |
|---|---|---|---|---|---|
| 标签 | 不计分 | `B-PER` | `I-PER` | 不计分 | 不计分 |

- IOB2：`B-` 名称的首词，`I-` 后续词，`O` 非名称；四个类型
  （PER、LOC、ORG、MISC），9 个标签。
- 一个词的标签落在它的首词元上。一个名称只有类型和
  两端都匹配才算对。
- 每个句子在它的邻居中读（256 个词元）；只有它被计分。
- �确率 0.95，召回率 0.96，span F1 约 0.96，等于 `seqeval` 的。
- 分类型：PER 和 LOC 约 0.98，ORG 略低于 0.95，MISC 约 0.9。
- 漏掉的机构名：约一半两端错误，其余被给了别的
  类型（NFL 被当 MISC）。

::: {.d2l-note}
没有人写过一条关于大写字母的规则，也没有人列过一张城市清单。
:::
:::

::: {.slide title="邻居句子与选出的速率，关掉到 BERT 差距的一半多"}
[词元标注]{.kicker}

| 在 14,041 个句子上训练，三个种子 | span F1 |
|---|---|
| 只用句子，速率 $5 \times 10^{-5}$ | 0.945 到 0.951 |
| 只用句子，速率 $8 \times 10^{-5}$ | 0.952 |
| 有邻居，速率 $8 \times 10^{-5}$ | 0.958 |
| BERT-base，如所报告 | 0.964 |

- 速率在 2,000 个留出训练句子上选出（三个种子的均值）。
- 有邻居时约 35 个机构名被给了别的类型，没有时约 50 个。
- 30 个名称在每次有邻居的运行里都对、在没有的运行里都不对；7 个
  反之。

::: {.d2l-note}
像 BERT 的作者那样让句子带着文章被标注，并且
选速率而不是固定它。
:::
:::

::: {.slide title="八个示例传达了情感，却只传达了部分推理"}
[编码器还是提示式解码器]{.kicker}

Qwen3-1.7B，按提示中已解示例数的准确率：

| 任务（多数率） | 0 | 4 | 8（三组） | 朴素贝叶斯，8,000 / 16,000 标注 |
|---|---|---|---|---|
| SST-2 (0.51) | 0.71 | 0.93 | 0.93 到 0.95 | 0.78 |
| MNLI (0.36) | 0.40 | 0.65 | 0.62 到 0.65 | 0.42 |

- 三组示例上的 MNLI 错误：被蕴含的被叫作中立约 850 次，
  矛盾被叫作中立约 450 次，中立被叫作蕴含约
  300 次、被叫作矛盾约 400 次；蕴含与矛盾相混
  少于 200 次。
- 词数承载情感，几乎不承载蕴含。

::: {.d2l-note}
解码器的 MNLI 错误几乎都在于 "maybe" 从哪里开始。
:::
:::

::: {.slide title="检查：8-shot 解码器每配对读多少词元？"}
[检查]{.kicker}

提示装着 8 个已解的 MNLI 配对和查询，约 500 个词元。答案的读取方式是
追加三个标签词 `yes`、`maybe`、
`no` 并为其计分。编码器每配对读约 40 个词元。

::: {.fragment .fade-up}
::: {.d2l-note}
**答。**提示的三份副本：实测 1,543 个词元，约为编码器 40 个的
38 倍。其中大部分是同样的已解示例，每读一个条目都要重读一遍。标签词是
单词元：示例被缓存、每条目一遍后，只剩查询及其标签词的
49 个词元。
:::
:::
:::

::: {.slide title="运算量预测 500 倍的开销；时钟显示 100"}
[每样例开销]{.kicker}

$C = 2\,(N - N_\textrm{emb})\,T$：每个非嵌入权重和词元
一次乘法与一次加法。

| 每 MNLI 配对 | 编码器 | 8-shot 解码器 | 比值 |
|---|---|---|---|
| 词元 | 40 | 1,543 | 38 |
| 每词元 GFLOPs | 0.22 | 2.8 | 13 |
| GFLOPs | 8.9 | 4,350 | 接近 500 |
| 每千样例秒数，实测 | 约 0.4 | 约 48 | 约 100 |

- 时钟差距：编码器的批被填充到 87 个词元，是所计 40 个的
  2.2 倍；批 32 中的短配对让 GPU 部分闲置。
- 示例被缓存后，只剩查询和一个标签词：49 个词元、
  每词元 13 倍的权重，16 倍于编码器的运算量。

::: {.d2l-note}
按此处运行是百分之一；16 倍的运算量是缓存去不掉的。SST-2：时钟上
约 30 倍。
:::
:::

::: {.slide title="编码器在 MNLI 上 1,000 个标注时与 8 shot 追平，4,000 起领先"}
::: {.cols .vc}
::: {.col .fig}
@!bert-curve
:::

::: {.col}
- 领先 = 每个种子 × 每组示例都一致，且差距超过两个
  散布。
- MNLI，与 8 shot 的差距：250 时 $-0.20$；1,000 时为零；4,000 时
  $+0.13$；16,000 时 $+0.21$。
- SST-2：仅在 8,000 时追平。

::: {.d2l-note}
界线画在哪里，取决于解码器已经知道多少任务。
:::
:::
:::
:::

::: {.slide title="检查：提示还是微调？"}
[检查]{.kicker}

情形 A：50 条带标注的客服消息，且每月都有新主题。情形 B：一个固定任务的
20,000 个带标注配对，每天一百万条新条目。

::: {.fragment .fade-up}
::: {.d2l-note}
**答。**A：提示一个解码器。有几百个或更少的标注时解码器领先，
而一个新主题就是一条新提示。B：微调一个
编码器。从 4,000 个 MNLI 配对起它领先 8-shot 提示，按此处运行每配对
耗时百分之一，即使提示被缓存，
运算量也约为十六分之一。
:::
:::
:::

::: {.slide title="小结"}
- 掩码词元编码器从两侧为每个词元给出一个向量；微调的头把它们变成
  每句、每对或每词一个标签。
- ModernBERT-base：MNLI 上 0.84（16,000 配对），SST-2 上 0.93（8,000），CoNLL-2003 上 span
  F1 约 0.96（句子在邻居中读取）。
- 太少的步看起来像种子噪声：1,000 个 MNLI 配对上，64 步时种子范围
  0.16，320 步时
  0.02。
- 仅假设：MNLI 上 0.53；多数率 0.36。
- 对 8-shot Qwen3-1.7B：MNLI 上 1,000 个标注追平，4,000 起领先；SST-2 上仅在
  8,000 时追平。
- 每个 MNLI 配对的开销：按此处运行是百分之一的时间；即使示例被缓存，
  运算量也约为十六分之一。

**下一讲：**每段文本一个向量，为了无标注的搜索。
:::
