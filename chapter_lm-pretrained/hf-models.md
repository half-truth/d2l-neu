# 预训练模型 与 Hugging Face
:label:`sec_lm_hf_models`

上次我们运行了别人训练好的权重，我们自己写了
加载器：我们 `GPT` 类的构造函数调用，以及手工编写的
从 GPT-2 发行版的张量名称到 ours 的映射
(:numref:`subsec_gpt-loading`). 问该模型一个问题它做什么
它做它被训练的事情：继续这一页。如今发布的模型
回答问题，没人再为每个模型写加载器了。A
Transformers 库的几行代码下载当前开放的模型并运行
它。

这种便利并未回答这本书教导我们去问的任何问题
教导我们去问的。那些行代码下载了什么？模型对于长提示或
许多提示需要多少内存？它的写入速度有多快？并且，同样的行代码
下个月是否仍能加载同一个模型？

自 2019 年起，Transformers 库 :cite:`Wolf.Debut.Sanh.ea.2020` 将许多架构
置于单一加载接口之下。其 companion，Hugging Face Hub，以 git 仓库的形式
存储每个模型，其中包含配置文件、分词器和张量。运行模型的代码是库的一部分，
配置告诉库运行哪段代码以及以何种形状运行。因此，配置是模型的蓝图：
每个形状均源自它。

本书其后各章加载此类*检查点*（即发布的权重集），反复进行，首先关心的
总是它是否适配 GPU 以及运行速度。配置在单张张量下载之前即给出权重的字节
数和缓存的精确字节，让我们估算剩余内存，并对每个 词元 的时间设定下界。

我们读取 Alibaba 的 Qwen3.5-2B 和 Google 的 Gemma 4 E2B 两个仓库。两者都足
以在单张消费级 GPU 上运行，且均非纯Transformer，这也是阅读两者的原因。我们逐
一核对其配置中的每个字段，确认指向本书前文构建的内容以及一系列字节数。随
后我们将模型放置在一张 RTX 4090（24 GB 显存）上，评估这些数值预测内存和
速度的效果。本书这一部分很长，前半部分是阅读，后半部分是测量。

PyTorch 内存分配器之前需要一行设置。

```{.python .input #hf-models-setup}
%%tab pytorch
import os
# The allocator reads this setting when CUDA starts, so it comes first:
# expandable segments grow in place instead of being fixed in size, so a
# large tensor need not find one free block that fits it
os.environ['PYTORCH_ALLOC_CONF'] = 'expandable_segments:True'
```

```{.python .input #hf-models-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #hf-models-imports-extra}
%%tab pytorch
import accelerate
import collections
import functools
import gc
import huggingface_hub
import itertools
import json
import pandas as pd
import re
import transformers
from huggingface_hub import HfApi, file_exists
from safetensors import safe_open
from transformers import (AutoConfig, AutoModelForCausalLM, AutoTokenizer,
                          GenerationConfig)
```

## 初次加载

下一个单元命名了两个模型、第三个我们将与之比较分词器的模型，
以及我们要问的问题。没有 GPU 时，它将 Qwen3.5-2B 替换为其 fp32 的
最小同系列模型，并跳过后半部分的测量。一行设置 `d2l.bind_hf_kernels()` 选择
运行模型的 GPU 代码，这是后半部分要讨论的问题。该单元
打印库的版本，这些版本属于任何结果记录的一部分：建模代码驻留在库中，
因此另一个版本可能沿不同路径运行相同的张量。

```{.python .input #hf-models-settings}
%%tab pytorch
QWEN, GEMMA = 'Qwen/Qwen3.5-2B', 'google/gemma-4-E2B-it'
QWEN3 = 'Qwen/Qwen3-0.6B'  # its tokenizer only
NAMES = {QWEN3: 'Qwen3-0.6B', QWEN: 'Qwen3.5-2B', GEMMA: 'Gemma 4 E2B'}
GPU = torch.cuda.is_available()
# On a GPU the studied model runs in bf16; without one, its smallest sibling
# runs in fp32 and the measurements of the last part are skipped
RUN_MODEL, RUN_REV, RUN_DTYPE = (
    (QWEN, '15852e8c16360a2fea060d615a32b45270f8a8fc', torch.bfloat16) if GPU
    else ('Qwen/Qwen3.5-0.8B', '2fc06364715b967f1860aea9cf38778875588b17',
          torch.float32))
QUESTION = ('Why does a language model keep a key-value cache when it '
            'generates text?')
d2l.bind_hf_kernels()  # fused kernels for CUDA bf16, reference code otherwise
transformers.logging.set_verbosity_error()  # no notices or progress bars
transformers.logging.disable_progress_bar()
huggingface_hub.utils.disable_progress_bars()
huggingface_hub.utils.logging.set_verbosity_error()
for module in (torch, transformers, huggingface_hub, accelerate):
    print(f'{module.__name__} {module.__version__}')
```

首先我们已经有的模型。GPT-2 用网页格式提问并贪婪地写入32个词元。

```{.python .input #hf-models-gpt2-question}
%%tab pytorch
gpt2, enc = d2l.load_gpt2().to(d2l.try_gpu()), d2l.gpt2_tokenizer()
out = gpt2.generate(enc.encode(f'Q: {QUESTION}\nA:'), 32, top_k=1)
d2l.print_wrapped(enc.decode(out))
del gpt2
```

GPT-2 关于最熟悉的主题（数据库）写出流畅的文本，以及
开始自我重复。再来看现在的模型。三个函数调用完成了主要工作，
其余都是格式化。`from_pretrained` 按仓库名称加载分词器和模型，
并以 `revision` 固定其文件版本。其参数 `dtype` 请求 bf16，即
:numref:`sec_memory_precision` 中的 16 位格式，字节数只有 fp32 的一半，
而 `device_map` 决定权重放在哪里。`apply_chat_template` 将问题包装成
模型训练时用于回答的格式，`add_generation_prompt` 则打开模型回复开始
的位置。随后 `generate` 贪婪地写入 64 个词元。

```{.python .input #hf-models-three-lines}
%%tab pytorch
tokenizer = AutoTokenizer.from_pretrained(RUN_MODEL, revision=RUN_REV)
model = AutoModelForCausalLM.from_pretrained(
    RUN_MODEL, revision=RUN_REV, dtype=RUN_DTYPE, device_map=d2l.try_gpu())
prompt = tokenizer.apply_chat_template(
    [{'role': 'user', 'content': QUESTION}], add_generation_prompt=True,
    enable_thinking=False, return_dict=True,
    return_tensors='pt').to(model.device)
reply = model.generate(**prompt, max_new_tokens=64, do_sample=False)
n_prompt = prompt['input_ids'].shape[1]
d2l.print_wrapped(tokenizer.decode(reply[0, n_prompt:],
                                   skip_special_tokens=True))
print(f'{type(model).__name__}: {model.num_parameters():,} parameters')
```

此回复具有答案形式。它针对问题并列出
64个词元前的原因。其内容是否正确是另一回事（key-value cache并非常称为"context
window"），以及后续章节中的内容评判需要工具。这里关注我们加载了什么，最后一行给出数字：自Qwen3.5-2B模型拥有1.88亿参数。
这一行列出模型的总参数数量，这是从配置中推导出来的精确计数，与手动计数完全一致，这验证了每个张量形状都被正确解释了。

这是一个关键验证点：配方中的每一项都对应文件中的具体张量，没有遗漏也没有多余计数。

## Hugging Face 检查点
:label:`subsec_lm_hf_hub`

为了说明我们加载了什么，我们必须打开标识为 `Qwen/Qwen3.5-2B` 的仓库。
同一名称下的文件可能发生变化，所以我们首先固定其内容。随后我们查看
其中包含了什么，以及加载过程从中获取了什么。

### 修订版本与许可证

模型标识命名的是一个仓库，而仓库中的文件会变化：作者可能更正聊天模板、
替换分词器文件，或在旧名称下上传新权重。最难注意的是模板的更正：
张量保持不变，模型读取的提示却不同，上个月的评分也无法复现。一个
*修订版本*（revision）由某次提交的 40 位哈希值命名，而提交一旦创建就不会改变
（:numref:`sec_software_ecosystem`）。上面的加载将同一个修订版本同时传给了模型和分词器，
因为其文件中包含聊天模板。
`HF_REVISIONS` 在 2026 年 11 月将每个模型固定到编写本节时的提交。后续章节会添加各自的条目。

```{.python .input #hf-models-revisions}
%%tab pytorch
#@save
HF_REVISIONS = {
    'Qwen/Qwen3-0.6B': 'c1899de289a04d12100db370d81485cdf75e47ca',
    'Qwen/Qwen3-0.6B-Base': 'da87bfb608c14b7cf20ba1ce41287e8de496c0cd',
    'Qwen/Qwen3-1.7B': '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e',
    'Qwen/Qwen3-1.7B-Base': 'ea980cb0a6c2ae4b936e82123acc929f1cec04c1',
    'Qwen/Qwen3-4B': '1cfa9a7208912126459214e8b04321603b3df60c',
    'Qwen/Qwen3-8B': 'b968826d9c46dd6066d109eabc6255188de91218',
    'Qwen/Qwen3.5-0.8B': '2fc06364715b967f1860aea9cf38778875588b17',
    'Qwen/Qwen3.5-0.8B-Base': 'dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68',
    'Qwen/Qwen3.5-2B': '15852e8c16360a2fea060d615a32b45270f8a8fc',
    'Qwen/Qwen3.5-4B': '851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a',
    'google/gemma-4-E2B-it': '4adf15748de9e1a0097b6274cee9c15836c41c37'}
```

对于每个pin，Hugging Face Hub报告该commit的许可证和权重文件的大小。

```{.python .input #hf-models-pins}
%%tab pytorch
for m, rev in HF_REVISIONS.items():  # licence and weights at each pin
    card = HfApi().model_info(m, revision=rev, files_metadata=True)
    size = sum(f.size for f in card.siblings
               if f.rfilename.endswith('.safetensors'))
    print(f'{m:24} {rev[:12]}  {card.card_data.license:12} '
          f'{size / 1e9:5.2f} GB')
```

这十一家仓库在所固定的提交处都带有 Apache 2.0 许可证，允许使用和再分发，包括商业用途。
仓库可以在不同修订版本之间更改许可证，因此许可证应与提交一并记录。
这十一家中没有任何一家是受访问限制的（gated）：受限仓库只向已接受其条款的账户提供文件。

名称以 `-Base` 结尾的是*基础*（base）模型，只用于续写文本。其他模型则由作者在事后训练为遵循指令并进行对话。

最后一列是一个谜题。我们加载的 Qwen3.5-2B 报告了 18.8 亿个参数，
按每两个字节一个数算是 3.76 GB，而权重文件大小为 4.55 GB。Gemma 4 E2B 的名称中也带着
“2B”，其文件大小却为 10.25 GB。我们会把每一个张量都算清楚。

本书自己的数据文件也以相同方式固定版本：它们发布在 `LM_DATA_URL` 下，
文件名带有版本号，`DATA_HUB` 记录每个文件的 SHA-1 哈希值。第一个条目保存了
本节最后一幅图的数据，以便没有 GPU 的读者仍然可以绘制它。

```{.python .input #hf-models-lm-data-url}
%%tab pytorch
#@save
LM_DATA_URL = 'https://d2l-data.smola.org/lm/'
```

```{.python .input #hf-models-data-hub}
%%tab pytorch
#@save
d2l.DATA_HUB['lm-hf-memory-speed-v2'] = (  # fused kernels (fla, flex_sdpa)
    d2l.LM_DATA_URL + 'lm-hf-memory-speed-v2.json',
    'e1a6407448d04a3aef8cc6fff5ed39cfea549f0b')
```

### 仓库结构

我们来看看 Qwen3.5-2B 固定提交的内部。

```{.python .input #hf-models-repo-files}
%%tab pytorch
info = HfApi().model_info(QWEN, revision=d2l.HF_REVISIONS[QWEN],
                          files_metadata=True)
for file in info.siblings:
    print(f'{file.size / 1e6:10,.2f} MB  {file.rfilename}')
print(f'safetensors: {info.safetensors.total:,} elements')
```

这十三个文件中，有一个占据了仓库 99% 以上的体积。`config.json`
保存形状。`README.md` 是**模型卡**（model card），即作者对模型的描述、预期用途和基准测试结果。
`tokenizer.json` 和 `tokenizer_config.json` 定义分词器（`vocab.json` 和 `merges.txt` 以旧格式重复它，适用于 GPT-2）。
`chat_template.jinja` 包装了我们的问题，两个预处理器文件描述图像和视频输入：这个模型也能读取图像。权重位于单个*分片*（shard）中，即一个 safetensors 文件，旁边还有一个将张量名称映射到分片的索引。较大的模型有多个分片。缺失的是：许多仓库带有一个 `generation_config.json`，其中包含默认采样设置，而这里没有。:numref:`fig_lm_hub_repo` 展示了库的哪个部分读取哪个文件。

![Qwen3.5-2B 在一次提交中仓库所包含的内容，以及哪个加载器读取哪个文件。虚线文件是可选的，此处不存在。建模代码是库的一部分，而不是仓库的一部分。读取分片的头部只需要两个小的范围请求，且不传输任何张量数据。](../img/mdl-lm-pretrained-hub-repo.svg)
:label:`fig_lm_hub_repo`

输出的最后一行统计出 2,274,069,824 个元素。按每个数两个字节算，就是 4,548 MB，
也就是分片的大小，因此文件中保存的是 16 位数值，没有别的。这些张量是什么？
答案不需要下载文件——对于要下载这个模型的读者来说，这是个好消息（:numref:`sec_read_write`）。safetensors 文件以
一个 8 字节整数开头，它给出 JSON 头的长度；该头列出每个张量的名称、dtype、形状和字节范围。对每个分片发出两个 HTTP *范围请求*（range request），就能得到每个张量的形状而无需获取张量数据。`safetensors_header` 正是通过范围请求完成这件事。在生产环境中，`huggingface_hub.get_safetensors_metadata` 完成同样的工作。格式全部体现在最后一个循环里：8 个字节给出头的长度，随后是那么多个字节的 JSON。循环之前的几行处理分片和受访问限制的仓库。

```{.python .input #hf-models-safetensors-header}
%%tab pytorch
#@save
def safetensors_header(model_id, revision=None, timeout=30):
    """Shape and dtype of every tensor of a Hub checkpoint, read by HTTP
    range requests without fetching tensor data (in production:
    `huggingface_hub.get_safetensors_metadata`)."""
    import urllib.error
    import urllib.request
    import huggingface_hub
    revision = revision or d2l.HF_REVISIONS.get(model_id)
    if revision is None:
        revision = huggingface_hub.HfApi().model_info(model_id).sha
        print(f'unpinned: {model_id}@{revision}')
    token = huggingface_hub.get_token()  # for gated repositories

    class HubRedirect(urllib.request.HTTPRedirectHandler):
        """Keep the token on redirects within the Hub, not to the CDN."""
        def redirect_request(self, request, *args):
            new = super().redirect_request(request, *args)
            auth = request.unredirected_hdrs.get('Authorization')
            if new and auth and new.host == request.host:
                new.add_unredirected_header('Authorization', auth)
            return new

    opener = urllib.request.build_opener(HubRedirect)

    def fetch(filename, start=None, stop=None):  # bytes start, ..., stop - 1
        request = urllib.request.Request(huggingface_hub.hf_hub_url(
            model_id, filename, revision=revision))
        if start is not None:
            request.add_header('Range', f'bytes={start}-{stop - 1}')
        if token:  # unredirected: dropped when a redirect leaves the Hub
            request.add_unredirected_header('Authorization', f'Bearer {token}')
        with opener.open(request, timeout=timeout) as response:
            if start is None or response.status == 206:
                return response.read()
            return response.read(stop)[start:]  # the server ignored the range

    try:  # a sharded checkpoint lists its shards in an index
        index = json.loads(fetch('model.safetensors.index.json'))
        shards = sorted(set(index['weight_map'].values()))
    except urllib.error.HTTPError as e:
        if e.code != 404:
            raise
        shards = ['model.safetensors']
    tensors = {}
    for shard in shards:
        n = int.from_bytes(fetch(shard, 0, 8), 'little')  # header length
        header = json.loads(fetch(shard, 8, 8 + n))
        header.pop('__metadata__', None)
        tensors.update({name: (tuple(t['shape']), t['dtype'])
                        for name, t in header.items()})
    return tensors
```

我们读取 Qwen3.5-2B 的 header，按张量名的第一部分对其进行分组，并统计每组的元素数量。

```{.python .input #hf-models-header-read}
%%tab pytorch
def top_prefix(name):  # model.language_model, model.visual or mtp
    return '.'.join(name.split('.')[:2 if name.startswith('model.') else 1])

header = safetensors_header(QWEN)
elements = collections.Counter()
for name, (shape, dtype) in header.items():
    elements[top_prefix(name)] += math.prod(shape)
dtypes = collections.Counter(dtype for _, dtype in header.values())
print(f'{len(header)} tensors {dict(dtypes)}, '
      f'{sum(elements.values()):,} elements')
for prefix, n in elements.items():
    print(f'{n:15,}  {prefix}')
assert sum(elements.values()) == info.safetensors.total
```

该文件包含三部分。语言模型有 1,881,825,088 个元素，也就是首次加载时报告的参数数量。一个*视觉塔*（vision tower），即附加到语言模型上的图像编码器，有 3.31 亿个参数。一个 6100 万参数的头（`mtp`）用于预测下一个词元之外的词元（:cite:`Gloeckle.Idrissi.Roziere.ea.2024`）。服务引擎——即为多个用户运行模型的程序——可以用它在一步中草拟多个词元，而 `generate` 会忽略它。除 36 个小张量外，其余张量都以 bf16 存储。因此，名称中的 “2B” 既不计算文件中保存的全部内容（22.7 亿个元素），也不计算文本模型实际加载的内容。模型卡会四舍五入，而头部不会。

### 固定版本加载与文本模型

我们只想要语言模型本身，而加载检查点的一部分可能会静默失败。加载器如果找不到某个模块对应的张量，
只会发出警告，并让该模块保持随机初始化状态，而参数总数看起来仍然正确。
一个*多模态*（multimodal）文件——也就是同时保存图像或声音模型的文件——很容易引发这种事故。我们来看看原因。

Transformers 中名称以 `Auto` 开头的类会根据配置中的 `model_type` 字段选择要
构建的类。要求加载因果语言模型时，它们会为 Qwen3.5 构建文本模型，这就是为什么
第一次加载打印出 `Qwen3_5ForCausalLM`。对于 Gemma 4，它们会构建整个
多模态模型，包括各个塔。要只得到它的文本模型，我们必须
把语言模型自身的配置交给它们
（`get_text_config`）。现在名称不再匹配了。在文件中，语言模型的张量
带有前缀 `model.language_model`，而文本模型并不期望这个前缀。对于 Qwen3.5，库会自行
转换名称。
对于 Gemma 4，它不会这样做，因此文本模型将找不到任何
张量。

函数 `load_hf` 封装了本节后续的加载调用，它的
第一项工作就是排除这种事故。它传入语言模型的配置，让各个塔留在磁盘上，
并在文件需要时提供名称转换（`key_mapping`）。然后，如果模型的任何张量仍然缺失，
它就会抛出错误。如果这个函数里有一行值得记住，
那就是这一行。

其他防护措施可以很快说清。`load_hf` 将 `HF_REVISIONS` 中的修订版本
传递给配置、模型和分词器。它拒绝带有自有 Python 代码的仓库
（`trust_remote_code=False`），以及可执行的 pickle 格式权重（`use_safetensors=True`，
:numref:`sec_software_ecosystem`）。在单 GPU 机器上，它把每个模块都放到那块 GPU 上，
因为把模型拆分到 GPU 和 CPU 之间不会报错，但运行会非常慢。它还会补全 `generate` 停止的
词元列表，原因见 :numref:`subsec_lm_hf_generate`。

该函数以一份*加载报告*（load report）结束，包含三项：所构建的类及其停止词元、
文件中被模型忽略的张量，
以及模型运行的 GPU 程序，即*内核*（kernel）。我们在这里定义这个函数，
紧挨着它所防止的事故，并将在加载 Gemma 4 E2B 时读取它的第一份报告，
那正是需要它的模型。

```{.python .input #hf-models-load-hf}
%%tab pytorch
#@save
def load_hf(model_id, revision=None, dtype=torch.bfloat16, device_map='auto',
            *, attn_implementation=None):
    """A pinned causal language model from the Hugging Face Hub, text part
    only, in eval mode, and its tokenizer; prints a load report and the
    kernels it runs. The tokenizer's end token joins the stop tokens of
    `generate`; the attention defaults to `d2l.hf_attention`'s choice."""
    import collections
    import warnings
    import transformers
    if revision is None:
        revision = d2l.HF_REVISIONS.get(model_id)
    if revision is None:
        import huggingface_hub
        revision = huggingface_hub.HfApi().model_info(model_id).sha
        print(f'unpinned: {model_id}@{revision}')
    if device_map == 'auto':  # one GPU: everything on it; none: the CPU
        n_gpus = torch.cuda.device_count()
        device_map = ('cpu' if n_gpus == 0 else {'': 0} if n_gpus == 1
                      else 'auto')
    pin = dict(revision=revision, trust_remote_code=False)
    config = transformers.AutoConfig.from_pretrained(model_id, **pin)
    text = config.get_text_config()  # the language model's configuration
    renames = {}
    if text is not config and text.model_type in d2l._TEXT_KEY_MAPPING:
        renames['key_mapping'] = d2l._TEXT_KEY_MAPPING[text.model_type]
    d2l.bind_hf_kernels()  # routes fused kernels, registers flex_sdpa
    if attn_implementation is None:  # the device of the first module
        device = (next(iter(device_map.values()))
                  if isinstance(device_map, dict) else device_map)
        attn_implementation = d2l.hf_attention(
            text, 0 if device == 'auto' else device)
    model, info = transformers.AutoModelForCausalLM.from_pretrained(
        model_id, config=text, dtype=dtype, device_map=device_map,
        attn_implementation=attn_implementation, use_safetensors=True,
        output_loading_info=True, **pin, **renames)
    if info['missing_keys']:  # these modules would stay randomly initialized
        del model  # a kept traceback would otherwise hold its memory
        raise RuntimeError(f'no weights for {sorted(info["missing_keys"])}')
    model.revision = revision
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_id, **pin)
    # Without generation_config.json, `generate` stops only at the
    # configuration's end token, which need not be the one ending a chat turn
    stop = model.generation_config.eos_token_id
    stop = ([] if stop is None else [stop] if isinstance(stop, int)
            else list(stop))
    if tokenizer.eos_token_id not in [*stop, None]:
        stop.append(tokenizer.eos_token_id)
        model.generation_config.eos_token_id = stop
    unexpected = collections.Counter(  # keys in the file the model ignores
        '.'.join(key.split('.')[:2]) for key in info['unexpected_keys'])
    print(f'{model_id}@{revision[:12]}: {type(model).__name__}, '
          f'stop tokens {stop}')
    print('0 missing keys; unexpected keys:',
          '(not loaded)' if unexpected else 'none')
    if unexpected:  # by count, then name
        d2l.print_wrapped('    ' + ', '.join(f'{k} {n:,}' for k, n in sorted(
            unexpected.items(), key=lambda kv: (-kv[1], kv[0]))), width=96)
    print('kernels:', ', '.join(f'{k} {v}'
                                for k, v in d2l.hf_kernels(model).items()))
    devices = set(getattr(model, 'hf_device_map', {}).values())
    if len(devices) > 1:
        warnings.warn(f'{model_id} is spread over {sorted(map(str, devices))}')
    return model.eval(), tokenizer
```

Qwen3.5-2B 已经驻留在内存中，由最初的加载完成，我们不再第二次加载它。
相反，我们对该加载进行检查，有两个问题：GPU上的模型是否持有 pinned文件的张量？
模型的每个张量是否都在该文件中有对应？第一个是一个 spot check。它比较了我们写入hash的两个位置之一，
以及GPU上张量与文件中张量的对应。第二个就是前面描述的意外情况。

```{.python .input #hf-models-pinned-check}
%%tab pytorch
assert RUN_REV == HF_REVISIONS[RUN_MODEL]
# A pinned load reads its files from a cache folder named after the commit;
# the loaded model holds the tensors of that folder's weights file
key = 'model.language_model.norm.weight'
index = huggingface_hub.hf_hub_download(
    RUN_MODEL, 'model.safetensors.index.json', revision=RUN_REV)
with open(index) as f:
    path = huggingface_hub.hf_hub_download(
        RUN_MODEL, json.load(f)['weight_map'][key], revision=RUN_REV)
with safe_open(path, 'pt') as f:
    pinned = f.get_tensor(key)
assert torch.equal(pinned.to(model.dtype), model.model.norm.weight.cpu())
run_header = safetensors_header(RUN_MODEL)
in_file = sum(math.prod(shape) for shape, _ in run_header.values())
loaded = model.num_parameters()
# Every tensor of the model has its counterpart in the file, where the text
# model's names start with model.language_model; the output layer shares
# the embedding's tensor
tied = {'lm_head.weight'} if model.config.tie_word_embeddings else set()
names = {re.sub(r'^model\.', 'model.language_model.', name)
         for name in model.state_dict().keys() - tied}
assert names <= run_header.keys()
print(os.path.relpath(os.path.dirname(path),
                      huggingface_hub.constants.HF_HUB_CACHE))
print(f'{key} from that file = the loaded tensor, on '
      f'{sorted({str(p.device) for p in model.parameters()})}')
print(f'{loaded:,} parameters loaded, {in_file:,} elements in the file, '
      f'{in_file - loaded:,} left on disk')
```

两个问题的答案都是肯定的。从固定提交的缓存文件夹读取的张量
与 GPU 上的张量相等，而且模型的每个张量都在文件中有对应项，
位于 `model.language_model` 前缀下，除了输出层——它与嵌入矩阵共享权重。
留在磁盘上的是视觉塔和多词元预测头，共 3.92 亿个元素。按每个两个
字节计算，它们正是把文件大小与模型大小拉开 0.8 GB 的那部分。

## 分词器与生成
:label:`subsec_lm_hf_generate`

在我们键入的文本与加载的张量之间，隔着仓库中的另外两个文件：分词器和聊天模板。
在 logits 与模型写出的文本之间，隔着 `generate` 的参数。

### 分词器与聊天模板

同一段文本在不同词表中花费的词元数不同。我们比较四种分词器：
GPT-2 的分词器、我们两个模型的分词器，以及后面章节会用到的 Qwen3.5 之前家族的 Qwen3-0.6B 分词器。
这四种分词器都像 :numref:`sec_text-sequence` 中的字节对编码那样把文本拆分成子词词元。
对于每一种，我们统计词表大小，以及它在《时间机器》开头、本书库前 20,000 个字符、
以及一段关于键值缓存的中文段落上每个字符花费的词元数。

```{.python .input #hf-models-tokenizers}
%%tab pytorch
CHINESE = ('语言模型每次只生成一个词元。为了预测下一个词元，它要用到前面所有词元的'
           '信息。键值缓存把每一层已经算好的键和值保存下来，生成新词元时只需计算这'
           '一个位置，而不必从头处理整段文本。上下文越长，缓存占用的显存就越多，所以'
           '长文本推理常常受限于内存，而不是算力。')
fname = d2l.download(d2l.DATA_URL + 'timemachine.txt', '../data',
                     '090b5e7e70c295757f55df93cb0a180b9691891a')
with open(fname, encoding='utf-8') as f:
    book = f.read()
with open(d2l.__file__, encoding='utf-8') as f:
    library = f.read()
texts = {'The Time Machine': book[:20000], 'd2l/torch.py': library[:20000],
         'Chinese': CHINESE}

def per_char(encode, texts):  # tokens per character of each text
    return {name: len(encode(text)) / len(text)
            for name, text in texts.items()}

table = {'GPT-2': {'vocabulary': enc.n_vocab, 'embedding rows': enc.n_vocab,
                   **per_char(enc.encode_ordinary, texts)}}
tokenizers = {}
for m in (QWEN3, QWEN, GEMMA):
    tokenizers[m] = AutoTokenizer.from_pretrained(m, revision=HF_REVISIONS[m])
    rows = AutoConfig.from_pretrained(
        m, revision=HF_REVISIONS[m]).get_text_config().vocab_size
    encode = functools.partial(tokenizers[m].encode, add_special_tokens=False)
    table[NAMES[m]] = {'vocabulary': len(tokenizers[m]),
                       'embedding rows': rows, **per_char(encode, texts)}
table = pd.DataFrame(table).T.astype({'vocabulary': int,
                                     'embedding rows': int})
print(table.round(2).to_string())
```

四种分词器在英文段落上一致：约每字符0.25个词元。在其他文本上它们的表现不同。
GPT-2每字符消耗1.5到2个词元，而较新的分词器每字符约需要0.66个词元。
词汇表列说理。GPT-2的50,257个词元源自英文网页文本。每缩进空格占一个词元，
三字节的UTF-8 Chinese字符会碎片化。较新的词汇量大3到5倍，包含空格运行和许多语言的字符。
之所以重要，是因为它将本书中每个词元的成本（缓存的字节、每一步的毫秒数）
转换为text的每字符成本。

表中有一个细节会影响下面的计数。Qwen 模型的嵌入矩阵比其分词器的
词元数多出几百行，这些是没有任何词元映射到的空闲行。参数计数需要的是行数，
即 `vocab_size`。

当我们提问时，Qwen3.5-2B读到的不只是问题：`apply_chat_template`
用聊天模板渲染了对话。我们打印了结果和其最后9个词元的ids。

```{.python .input #hf-models-chat-template}
%%tab pytorch
def chat(tok, content):  # one user turn, rendered for generation
    return tok.apply_chat_template(
        [{'role': 'user', 'content': content}], add_generation_prompt=True,
        enable_thinking=False, return_dict=True, return_tensors='pt')

chat_ids = chat(tokenizers[QWEN], QUESTION)['input_ids'][0]
print(tokenizers[QWEN].decode(chat_ids))
tail = chat_ids[-9:].tolist()
print(tail)
print(tokenizers[QWEN].convert_ids_to_tokens(tail))
```

标记 `<|im_start|>` 和 `<|im_end|>` 分别开启和关闭一轮对话，各自是一个
单独的词元（`Ċ` 表示换行）。提示在助手一轮的内部结束，
这就是模型回答问题而不是续写问题的原因。更准确地说，它结束于一个空的 `<think>` 块之后。
Qwen 模型可以在回答前写出推理过程，而用 `enable_thinking=False` 闭合这个块的是
模板，而不是权重。即使在同一家族内部，不同检查点的默认值也不同；
因此本节的每个辅助函数都会显式传递
`enable_thinking`。模板、角色，以及基础模型与训练后检查点之间的差异是
:numref:`sec_lm_prompting` 的主题。

### 生成参数与默认值

`generate` 就是 :numref:`sec_decoding` 中的循环：计算下一个词元的 logits，
选择一个词元，追加它，并在*停止词元*（stop 词元）处停止——停止词元是模型自带列表中的任意词元。
它的参数就是我们 `sample_next` 中那些设置的另一套名称
（:numref:`tab_lm_hf_sampling_map`）。

:Transformers 中 `generate` 的采样参数及其与 :numref:`sec_decoding` 中采样器的对应关系。
:label:`tab_lm_hf_sampling_map`

| `generate` | `sample_next` | effect |
|---|---|---|
| `do_sample=False` | `temperature=0` | 贪婪：选取概率最高的词元 |
| `temperature` | `temperature` | 在 softmax 前除以温度 |
| `top_k` | `k` | 保留概率最高的 $k$ 个词元 |
| `top_p` | `p` | 保留总概率达到 $p$ 的最小高概率词元集合 |
| `min_p` | `min_p` | 保留概率至少为最高概率该比例的词元 |

两个采样器在截断处的处理不同。Transformers 对每次截断都对重新归一化后的分布应用截断，
而 `sample_next` 在完整分布上计算每个阈值，因此 Transformers 可以保留更少的词元。

`generate` 真的是我们以为的循环吗？我们将 `generate` 产生的32个贪婪词元
与一个无四线参数的argmax循环对比（在循环中，`logits_to_keep=1` 请求正向传递
仅获取最后一个位置的logits）。然后我们在1,024和8,192个*The Time Machine*词元上计时，
一次使用该循环（每一步都再次读取整个前缀），一次使用 `generate` 及其缓存。

```{.python .input #hf-models-greedy-check}
%%tab pytorch
def argmax_loop(model, ids, steps):  # greedy decoding by hand, no cache
    for _ in range(steps):
        logits = model(ids, logits_to_keep=1, use_cache=False).logits
        ids = torch.cat([ids, logits[:, -1].argmax(-1, keepdim=True)], 1)
    return ids

with torch.inference_mode():
    ref = model.generate(**prompt, max_new_tokens=32, do_sample=False,
                         use_cache=False)
    ours = argmax_loop(model, prompt['input_ids'], ref.shape[1] - n_prompt)
    print('identical:', torch.equal(ours, ref))
    assert torch.equal(ours, ref)
    # Without a cache every step reads the whole prefix again, so what the
    # cache saves grows with the prompt
    book_ids = tokenizer(book, return_tensors='pt').input_ids.to(model.device)
    for n in (1024, 8192) if GPU else (64, 128):
        long = book_ids[:, :n]
        for name, f in (
                ('argmax loop without a cache',
                 lambda: argmax_loop(model, long, 32)),
                ('generate with a cache', lambda: model.generate(
                    long, attention_mask=torch.ones_like(long),
                    min_new_tokens=32, max_new_tokens=32, do_sample=False))):
            print(f'{name}: {d2l.Benchmark(f, 0, 1).time:.2f} s for 32 '
                  f'tokens after {n:,} prompt tokens')
```

词元完全相同。有了缓存之后，`generate` 在任一提示后生成 32 个词元都只需大约一秒。
没有缓存的循环在 1024 个词元之后大约慢 1.5 倍，在 8192 个词元之后大约慢 8 倍。
节省的时间随提示长度增长，这是必然的（:numref:`sec_kv-cache`）。但这里有两个
数字很可疑。没有缓存时，每一步都要处理 1024 个
词元，而有缓存的步骤只处理一个词元，但前者只慢了
一半多一点。而且有缓存的时间大约是每个词元 30 ms。
模型有 3.8 GB 的权重，而一块每秒能在内存与算术单元之间移动大约 1 TB 数据的 GPU，
读取这些权重只需要大约 4 ms。剩下的时间去哪了？我们将在
:numref:`subsec_lm_hf_decode` 中找到答案。

当我们不传任何参数时，`generate` 使用哪些设置？如果仓库有 `generation_config.json`，
它就从那里获取；否则就使用库的默认值。我们打印两个模型各自会得到什么。

```{.python .input #hf-models-generation-defaults}
%%tab pytorch
for m in (QWEN, GEMMA):
    rev = HF_REVISIONS[m]
    if file_exists(m, 'generation_config.json', revision=rev):
        source = 'generation_config.json'
        gen = GenerationConfig.from_pretrained(m, revision=rev)
    else:  # Transformers derives one from the model configuration
        source = 'config.json, library defaults'
        gen = GenerationConfig.from_model_config(
            AutoConfig.from_pretrained(m, revision=rev).get_text_config())
    mode = 'sampling' if gen.do_sample else 'greedy'  # unset (None): greedy
    print(f'{NAMES[m]} ({source}): {mode}')
    print(f'    do_sample={gen.do_sample}, temperature={gen.temperature}, '
          f'top_k={gen.top_k}, top_p={gen.top_p}, '
          f'stop tokens {gen.eos_token_id}')
```

Qwen3.5-2B 不附带这样的文件，因此它的默认值是贪婪的，而它唯一的停止词元是 248044，即配置中的*文本结束*（end-of-text）词元，用于结束
一篇文档。而一轮聊天以另一个词元 `<|im_end|>` 结束，也就是上面模板中的编号
248046，因此直接调用 `generate` 不会在
助手一轮结束时停止。我们第一次加载时就是这样调用的。它没有造成问题，
因为 64 个词元在这一轮结束前就用完了。如果任其继续运行，
Qwen3.5-2B 恰好会在它的回复后面接一个换行和文本结束
词元，因此会晚停两个词元。而不这样做的模型会一直写下去，
直到达到词元上限。这正是 `load_hf` 要补全的列表：它把分词器命名为结束词元的那个词元，
这里是 `<|im_end|>`，加入停止词元中。

Gemma 4 E2B 自带这个文件，并要求在温度为 1、top-$k$ 为 64、top-$p$ 为 0.95 的条件下采样，
因此对同一个提示调用两次，通常会得到两个不同的回复。这些默认值同时使用了两种
截断方式，也正是两种采样器行为不同的情形；一个练习会测量它们出现差异的频率。
如果比较时保留默认值不变，
就会把一个贪婪模型和一个采样模型拿来比较。在本书中，每一次
生成文本的调用都会显式传入采样参数，只有本节后面一个展示 Gemma 默认值的调用
例外。

## 读取配置
:label:`subsec_lm_hf_config`

现在我们并排读取两个模型的 `config.json` 本身。任何字段都不应该是谜：
每个字段都应该指向我们已经构建过的某一层，以及一个
参数数量。

### 字段与层模式

我们打印两个语言模型的字段、它们层类型的重复模式，
以及旋转位置嵌入的设置。

```{.python .input #hf-models-config-fields}
%%tab pytorch
configs = {m: AutoConfig.from_pretrained(m, revision=HF_REVISIONS[m])
           for m in (QWEN, GEMMA)}
text_configs = {m: c.get_text_config().to_dict() for m, c in configs.items()}
FIELDS = (
    'hidden_size', 'num_hidden_layers', 'sliding_window',
    'num_attention_heads', 'num_key_value_heads', 'head_dim',
    'attn_output_gate',
    'linear_num_key_heads', 'linear_num_value_heads', 'linear_key_head_dim',
    'linear_value_head_dim', 'linear_conv_kernel_dim', 'mamba_ssm_dtype',
    'num_kv_shared_layers', 'use_double_wide_mlp',
    'hidden_size_per_layer_input', 'intermediate_size', 'hidden_act',
    'hidden_activation', 'vocab_size', 'tie_word_embeddings',
    'final_logit_softcapping', 'mtp_num_hidden_layers',
    'max_position_embeddings')
print(pd.DataFrame({NAMES[m]: {f: t.get(f, '–') for f in FIELDS}
                    for m, t in text_configs.items()}).to_string())

def layer_pattern(types):  # the shortest run-length pattern that repeats
    runs = [(kind, len(list(group)))
            for kind, group in itertools.groupby(types)]
    k = next(k for k in range(1, len(runs) + 1)
             if runs == runs[:k] * (len(runs) // k))
    return runs[:k], len(runs) // k

for m, t in text_configs.items():
    pattern, repeats = layer_pattern(t['layer_types'])
    L = t['num_hidden_layers']
    own = L - (t.get('num_kv_shared_layers') or 0)
    print(f'{NAMES[m]}: {pattern} x {repeats}')
    print(f'    {own} of {L} layers keep a cache or state of their own')
    rope = t['rope_parameters']  # one dict, or one per layer kind
    per_kind = all(isinstance(p, dict) for p in rope.values())
    for kind, p in rope.items() if per_kind else [('all layers', rope)]:
        d2l.print_wrapped(f'    rope ({kind}): ' + ', '.join(
            f'{k} {v}' for k, v in p.items()))
```

这张表很长，有四样东西值得先读：宽度 `hidden_size`、层数、头部字段，
以及表下方各行中的层类型模式。:numref:`fig_lm_hf_layer_layout`
画出了这两种模式，下面两段会对照它来读。

![Qwen3.5-2B 和 Gemma 4 E2B 的层，以及每层为每条序列保留的内存。Qwen3.5-2B 在 24 层中的 6 层保留随上下文增长的缓存，在其余层保留固定大小的状态。Gemma 4 E2B 在 35 层中的 15 层保留缓存，滑动层的缓存受窗口限制，最后 20 层复用第 13 和 14 层的键和值。](../img/mdl-lm-pretrained-layer-layout.svg)
:label:`fig_lm_hf_layer_layout`

Qwen3.5-2B 有 24 个宽度为 2048 的层，模式为三个
`linear_attention` 层和一个 `full_attention` 层，重复六次。
线性注意力是配置中对运行 :numref:`sec_deltanet` 中 Gated DeltaNet 的层的称呼。
这样的层是循环的，从这里开始我们称它为*循环层*（recurrent layer）。它的每个头都保存一个固定大小的矩阵，
将键映射到值。对于每个词元，头会按一个衰减系数收缩该矩阵，
擦除该词元键下存储内容的一部分，
并在那里写入同样比例的该词元的值。这个更新就是
*delta 规则*，而这个比例就是它的写入强度。这个矩阵就是
头的*状态*（state）。还有一个部分对内存很重要：该层首先
将它的查询、键和值通过一个短因果卷积，因此
它也会保留最近的几个输入。这些都不会随文本增长。因此，该
模型是 :numref:`sec_hybrids` 意义上的*混合体*（hybrid），即
循环层和注意力层的混合，只有它的六个全注意力层
保留会增长的缓存。头部列为 fp32 的 36 个张量
属于 18 个循环层，每层两个小张量。

Gemma 4 E2B 有 35 个宽度为 1536 的层，模式为四个 `sliding_attention` 层
后接一个 `full_attention` 层，重复七次。滑动层
只关注最近的 512 个位置（:numref:`sec_windowed-linear-attention`）。
最后 20 层做了一件我们还没见过的事：它们不计算键和
值，而是关注更早某一层的键和值。这就留下了 15 个拥有自己缓存的层，
3 个全注意力层和 12 个滑动层，这两个数字会进入下面 Gemma 内存的每一次计数。

打印出的每个字段都有其含义，以及下面公式中使用的符号，
见 :numref:`tab_lm_hf_config`。这是一张供查阅的表，
我们尚未讨论的行可以等到公式需要它们时再看。

:上面打印出的配置字段、本节使用的符号，以及本书在何处构建了它们所描述的内容。
:label:`tab_lm_hf_config`

| field | symbol | meaning |
|---|---|---|
| `hidden_size` | $d$ | 残差流的宽度（:numref:`sec_transformer-block`） |
| `num_hidden_layers` | $L$ | 层数；`layer_types` 给出每一层的类型 |
| `num_attention_heads`, `num_key_value_heads`, `head_dim` | $H$, $H_\textrm{kv}$, $d_h$ | 分组查询注意力的查询头数、键值头数和头宽度（:numref:`sec_kv-cache-reduction`） |
| `attn_output_gate` | | 每个头输出上的 sigmoid 门，是 :numref:`subsec_kv-cache-sinks` 中注意力汇聚点的补救措施 |
| `sliding_window` | $w$ | 滑动层关注的位置数 |
| `linear_num_key_heads`, `linear_key_head_dim` | $H_k$, $d_k$ | 循环层的键头数及其宽度 |
| `linear_num_value_heads`, `linear_value_head_dim` | $H_v$, $d_v$ | 值头数及其宽度；每个头保存一个 $d_k \times d_v$ 的状态 |
| `linear_conv_kernel_dim` | $k_c$ | 循环层对查询、键和值做因果卷积的宽度 |
| `mamba_ssm_dtype` | | 循环状态的 dtype |
| `num_kv_shared_layers` | | 复用更早层键和值的最后几层 |
| `use_double_wide_mlp` | | 这些层使用双倍 MLP 宽度 |
| `hidden_size_per_layer_input` | | 第二个嵌入的宽度，每个词元、每层一个向量 |
| `intermediate_size` | $f$ | 门控 MLP 的宽度（:numref:`sec_transformer-block`）；`hidden_act` 指定其激活函数 |
| `vocab_size`, `tie_word_embeddings` | $V$ | 嵌入矩阵的行数，输出层与之共享 |
| `final_logit_softcapping` | | 将 logits $z$ 压缩为 $30 \tanh(z / 30)$ |
| `mtp_num_hidden_layers` | | 多词元预测头的块数 |
| `max_position_embeddings` | | 模型构建时支持的最长上下文 |

两个模型都使用分组查询注意力，带有 8 个查询头和 2 个或 1 个
键值头。关于旋转位置嵌入的那些行
（:numref:`sec_positional-information`）可以很快读懂。Qwen3.5 只旋转
每个头维度的四分之一，它的 `mrope` 条目涉及
图像内部的位置。Gemma 4 则按层类型选择基数和比例。
旋转没有权重，所以这些都不会进入下面的计数。

`HF_REVISIONS` 中固定的其他 Qwen3.5 模型带有相同的字段和
相同的“三个循环层配一个全注意力层”模式，只是
宽度、深度和头数不同，因此这里读到的内容对整个
家族都适用。

### Qwen3.5-2B 的参数

我们能从这些字段预测出 Qwen3.5-2B 的 1,881,825,088 个参数吗？
取 $V$ 行宽度为 $d$ 的嵌入（输出层与之共享权重）、$L_f$ 个
全注意力层和 $L_l$ 个循环层。每一层都有一个在位置之间移动信息的部分：
一种是注意力，另一种是 Gated DeltaNet，分别有 $A_f$ 或 $A_l$ 个参数。
它还有一个门控 MLP，由宽度 $d$ 和 $f$ 之间的三个矩阵组成，以及两个
各含 $d$ 个权重的归一化。加上最后的归一化，模型共有

$$
P = Vd + L_f\,(A_f + 3df + 2d) + L_l\,(A_l + 3df + 2d) + d
$$
:eqlabel:`eq_lm_hf_params`

个参数。:numref:`tab_lm_hf_mixer` 逐项统计 $A_f$ 和 $A_l$，
这样每一行都可以手工核对。其中有两个宽度是新的。
循环层将其输入投影到 $H_k$ 个宽度为 $d_k$ 的头的查询和键，
以及 $H_v$ 个宽度为 $d_v$ 的头的值，它们合起来
的宽度为 $C = 2 H_k d_k + H_v d_v = 6{,}144$。它还将输入投影到
一个与值一样宽的输出门，$U = H_v d_v = 2{,}048$。

:全注意力层的注意力部分和循环层的 Gated DeltaNet 部分的参数，使用 :numref:`tab_lm_hf_config` 中的符号，并给出 Qwen3.5-2B 的具体数值。
:label:`tab_lm_hf_mixer`

| 部分 | 参数 | Qwen3.5-2B |
|---|---|---|
| 查询投影，含输出门 | $2\,d H d_h$ | 8,388,608 |
| 键和值投影 | $2\,d H_\textrm{kv} d_h$ | 2,097,152 |
| 输出投影 | $H d_h d$ | 4,194,304 |
| 查询和键的归一化 | $2 d_h$ | 512 |
| **注意力，$A_f$** | | **14,680,576** |
| 到查询、键和值的投影 | $d C$ | 12,582,912 |
| 到输出门的投影 | $d U$ | 4,194,304 |
| 对查询、键和值的短卷积 | $C k_c$ | 24,576 |
| 每个值头的衰减和写入强度 | $2\,d H_v$ | 65,536 |
| 输出投影 | $U d$ | 4,194,304 |
| 每个头两个常数，一个归一化 | $2 H_v + d_v$ | 160 |
| **Gated DeltaNet，$A_l$** | | **21,061,792** |

其中一项需要说明。全注意力层的查询投影是
通常宽度的两倍，因为它还产生输出门。即便如此，这个模型的
循环层参数仍然比全注意力层多。
不过，这两部分都不是各自层中最大的。MLP 有
$3 \cdot 2048 \cdot 6144 = 37{,}748{,}736$ 个参数，占
全注意力层 52,433,408 个参数的 72%。Transformer 的大部分权重都在
它的 MLP 中。

`config_params` 是 :eqref:`eq_lm_hf_params` 的代码形式。这个等式就是
对 `_hf_layers` 的循环：内部函数 `attention` 返回 $A_f$，
`linear_attention` 分支则加上 $A_l$。其余部分将计数扩展到 Gemma 4 的字段、
多词元预测头以及
视觉塔，初读时可以跳过。该函数会拒绝它不认识布局的配置，
例如专家混合模型，因为一个看似合理却错误的计数比报错更糟糕。

```{.python .input #hf-models-config-params}
%%tab pytorch
#@save
def _hf_text_config(config):
    """A configuration and its text part, as plain dicts."""
    c = config.to_dict() if hasattr(config, 'to_dict') else dict(config)
    return c, c.get('text_config') or c

#@save
def _hf_layers(t):
    """Kind, head dimension, KV heads and KV sharing of every layer."""
    L, H = t['num_hidden_layers'], t['num_attention_heads']
    first_shared = L - (t.get('num_kv_shared_layers') or 0)
    overrides = {int(i): o
                 for i, o in (t.get('per_layer_config') or {}).items()}
    layers = []
    for i, kind in enumerate(t.get('layer_types') or ['full_attention'] * L):
        d_h = t.get('head_dim') or t['hidden_size'] // H
        H_kv = t.get('num_key_value_heads') or H
        if kind == 'full_attention':  # Gemma 4's global layers are wider
            d_h = t.get('global_head_dim') or d_h
            if t.get('attention_k_eq_v'):
                H_kv = t.get('num_global_key_value_heads') or H_kv
        o = overrides.get(i, {})
        layers.append((kind, o.get('head_dim', d_h),
                       o.get('num_key_value_heads', H_kv), i >= first_shared))
    return layers

#@save
def config_params(config, include_vision=False, include_mtp=False,
                  by_group=False):
    """Parameters of a dense or hybrid model (Qwen3, Qwen3.5, Gemma 4),
    counted from its configuration; other layouts raise."""
    c, t = _hf_text_config(config)
    if (t.get('num_experts') or t.get('n_routed_experts')
            or t.get('enable_moe_block')):
        raise NotImplementedError(
            'mixture-of-experts layouts are not counted here')
    known = ('qwen3', 'qwen3_5_text', 'gemma4_text')  # QK norms, no biases
    if (t['model_type'] not in known or t.get('attention_bias')
            or t.get('mlp_bias')):
        raise NotImplementedError(f'{t["model_type"]} layout, not one of '
                                  f'{known} without biases')
    d, f, H, V = (t['hidden_size'], t['intermediate_size'],
                  t['num_attention_heads'], t['vocab_size'])
    gemma = t['model_type'] == 'gemma4_text'
    gate = 2 if (t.get('attn_output_gate')  # gated attention output
                 or t['model_type'] == 'qwen3_5_text') else 1
    g = dict.fromkeys(['embed', 'per_layer_embed', 'attention',
                       'linear_attention', 'mlp', 'per_layer_proj', 'norm',
                       'lm_head', 'vision', 'mtp'], 0)
    g['embed'] = V * d
    g['lm_head'] = 0 if t.get('tie_word_embeddings', True) else V * d

    def attention(kind, d_h, H_kv, shared):  # Q (+ gate), K, V, O, QK norms
        n_kv = (0 if shared else
                1 if t.get('attention_k_eq_v') and kind == 'full_attention'
                else 2)
        norms = d_h * (1 if shared else 2)
        return gate * d * H * d_h + n_kv * d * H_kv * d_h + H * d_h * d + norms

    for kind, d_h, H_kv, shared in _hf_layers(t):
        if kind == 'linear_attention':  # Gated DeltaNet
            H_v, d_v = t['linear_num_value_heads'], t['linear_value_head_dim']
            K = t['linear_num_key_heads'] * t['linear_key_head_dim']
            U, C = H_v * d_v, 2 * K + H_v * d_v  # C: convolution channels
            g['linear_attention'] += (d * C + 2 * d * U + 2 * d * H_v + 2 * H_v
                                      + C * t['linear_conv_kernel_dim'] + d_v)
        else:
            g['attention'] += attention(kind, d_h, H_kv, shared)
        wide = 2 if shared and t.get('use_double_wide_mlp') else 1
        g['mlp'] += 3 * d * f * wide
        g['norm'] += (4 if gemma else 2) * d
    g['norm'] += d  # final norm
    p, L = t.get('hidden_size_per_layer_input') or 0, t['num_hidden_layers']
    if p:  # Gemma 4: per-layer embeddings, their projections and norms
        g['per_layer_embed'] = t['vocab_size_per_layer_input'] * L * p
        g['per_layer_proj'] = d * L * p + L * 2 * d * p
        g['norm'] += p + L * d
    if include_mtp and t.get('mtp_num_hidden_layers'):  # Qwen3.5
        block = attention('full_attention', t.get('head_dim') or d // H,
                          t['num_key_value_heads'], False) + 3 * d * f + 2 * d
        g['mtp'] = t['mtp_num_hidden_layers'] * block + 2 * d * d + 3 * d
    v = c.get('vision_config')
    if include_vision and v:
        if (v['model_type'] not in ('qwen3_5', 'qwen3_5_vision')
                or v.get('deepstack_visual_indexes')):
            raise NotImplementedError(f'vision tower of {v["model_type"]}')
        D, I, m = v['hidden_size'], v['intermediate_size'], (
            v['spatial_merge_size'] ** 2)
        patch = (v['in_channels'] * v['temporal_patch_size']
                 * v['patch_size'] ** 2)
        block = 4 * D * D + 2 * D * I + 9 * D + I  # with biases, LayerNorms
        g['vision'] = ((patch + 1 + v['num_position_embeddings']) * D
                       + v['depth'] * block + 2 * D
                       + (D * m + 1) * (D * m + v['out_hidden_size']))
    return g if by_group else sum(g.values())
```

现在来检验。我们将计数与头部的三组进行比较，并打印 :eqref:`eq_lm_hf_params` 的各项。

```{.python .input #hf-models-reconcile}
%%tab pytorch
groups = config_params(configs[QWEN], include_vision=True, include_mtp=True,
                       by_group=True)
derived = {'model.language_model': sum(n for g, n in groups.items()
                                       if g not in ('vision', 'mtp')),
           'model.visual': groups['vision'], 'mtp': groups['mtp']}
buckets = pd.DataFrame({'from config': derived, 'from header': elements})
buckets.loc['total'] = buckets.sum()
print(buckets.map('{:,}'.format).to_string())
assert derived == dict(elements)
print(f'{RUN_MODEL} as loaded: {model.num_parameters():,} parameters, from '
      f'its configuration {config_params(model.config):,}')
assert model.num_parameters() == config_params(model.config)

def one_layer(kind):  # a stack of one such layer minus an empty stack
    t = text_configs[QWEN] | {'num_hidden_layers': 1, 'layer_types': [kind]}
    return config_params(t) - config_params(
        t | {'num_hidden_layers': 0, 'layer_types': []})

print(f'embedding {groups["embed"]:,}; one layer: full attention '
      f'{one_layer("full_attention"):,}, linear attention '
      f'{one_layer("linear_attention"):,}')
```

结果表明，配置将文件逐元素地复现了，每一组都一致。打印出的各项让我们可以手工核对语言模型：
$508{,}559{,}360 + 6 \cdot 52{,}433{,}408 + 18 \cdot 58{,}814{,}624 + 2{,}048 = 1{,}881{,}825{,}088$。
精确匹配的意义比看上去更大。任何手工数过参数的人都预料会差一两个偏置向量。
但如果差了一个归一化向量，就意味着我们在某处读错了架构。
十位数字全部一致，意味着文件中的每个形状都已交代清楚。

### Gemma 4 E2B 的参数

同样的推导也适用于 Gemma 4 E2B，只是字段不同。我们按类型和头宽度统计它的层，打印参数分组，并将它们的总和与文件中的文本张量比较。

```{.python .input #hf-models-gemma-config}
%%tab pytorch
gemma_text = text_configs[GEMMA]
overrides = {int(i): o for i, o in gemma_text['per_layer_config'].items()}
head_dims = collections.Counter(  # global layers override the head width
    (kind, overrides.get(i, {}).get('head_dim', gemma_text['head_dim']))
    for i, kind in enumerate(gemma_text['layer_types']))
print('layers by kind and head width:', dict(head_dims))
print(f'per-layer embeddings: {gemma_text["vocab_size_per_layer_input"]:,} x '
      f'{gemma_text["num_hidden_layers"]} x '
      f'{gemma_text["hidden_size_per_layer_input"]}')
gemma_groups = config_params(configs[GEMMA], by_group=True)
for g, n in gemma_groups.items():
    if n:
        print(f'{n:15,}  {g}')
gemma_header, first_shared = safetensors_header(GEMMA), (
    gemma_text['num_hidden_layers'] - gemma_text['num_kv_shared_layers'])

def unused(name):  # K/V of the KV-sharing layers: stored, never built
    m = re.match(r'model\.language_model\.layers\.(\d+)\.self_attn\.'
                 r'(k_proj|v_proj|k_norm)\.', name)
    return m is not None and int(m.group(1)) >= first_shared

def numel(keep):  # elements of the header's tensors whose name passes keep
    return sum(math.prod(shape) for name, (shape, _) in gemma_header.items()
               if keep(name))

text_total = numel(lambda name: name.startswith('model.language_model.'))
residual = text_total - sum(gemma_groups.values())
scalars = numel(lambda name: name.endswith('.layer_scalar'))  # buffers
print(f'text tensors in the file {text_total:,}, from the configuration '
      f'{sum(gemma_groups.values()):,}')
print(f'difference {residual:,} = {numel(unused):,} unused K/V '
      f'+ {scalars} layer scalars')
assert residual == numel(unused) + scalars
print(f'parameters read per token: '
      f'{sum(gemma_groups.values()) - gemma_groups["per_layer_embed"]:,}')
```

这里有三件事是我们构建过的模型中没有对应物的。第一件是 `per_layer_embed` 组，
这是第二个嵌入表，为每个词元在 35 层中的每一层保存一个宽度为 256 的向量。
模型会把该词元普通嵌入的一个投影加到这个向量上。每一层用一个门对这个和做乘法，
这个门由第二个投影从残差流计算得到，第三个投影再把乘积加回到流中。
这三个投影的矩阵构成 `per_layer_proj` 组。这个表有
$262{,}144 \times 35 \times 256 = 2{,}348{,}810{,}240$ 个参数。
令人惊讶的是，这占了文本模型的一半。它只被查找，不被
相乘：一次前向传递每个词元只读取它的一行。模型卡给出了动机：
在手机上，一个只被查找的表可以增加容量
而不增加算术运算。

第二件是键和值的共享。在最后 20 层中，滑动层关注第 13 层（最后一个计算自己键值的滑动层）的键和值，
而全注意力层关注第 14 层的键和值。这 20 层中的每一层都有一个两倍宽的 MLP。
尽管如此，文件仍然为这些层存储了投影，
共 18,880,512 个元素，而库从不构建它们。
再加上 35 个标量（每层一个），库不把它们算作
参数，它们就解释了文件与我们计数之间的全部差异。跨层共享是一种缩减缓存的方式，
:numref:`sec_kv-cache-reduction` 没有列出这种方式。它减少了保留缓存的层数，
这里从 35 层减少到 15 层。

第三件是头宽度：七个全注意力层用宽度为 512 的头覆盖了
`head_dim`。由于只有一个键值头，Gemma 4 的一个全注意力层
因此每个词元存储 $2 \cdot 512$ 个键和值数字，
与 Qwen3.5-2B 中拥有两个宽度为 256 的头的全注意力层一样多。

因此，在 Gemma 的 4,628,569,344 个参数中，一次前向传递会相乘
2,279,759,104 个，也就是除逐层嵌入表之外的全部参数。这就是
模型名称中 E 所指的“有效”大小。按每个两个字节计算，
所有参数合计占文件 10.25 GB 中的 9.3 GB，
最后那 1 GB 会在我们加载模型时出现。这个模型占用的
内存像一个 46 亿参数的模型，而我们将看到它的计算量
像一个 23 亿参数的模型。

## 内存与速度
:label:`subsec_lm_hf_memory`

参数数量给出了权重的字节数。一个正在运行的模型还需要
三样东西的内存：它对每个序列记住的内容、一次前向传递的激活值，
以及 logits。所有这些都由同样的字段决定。我们推导它们，并在 Qwen3.5-2B 上检验推导。
然后我们把 GPU 上的模型换成 Gemma 4 E2B，让每个模型都
在独占 GPU 的情况下测量。两个模型的速度放在最后。

如果读者在第二个晚上从这里开始阅读，只需要记住前半部分的几个数字。
Qwen3.5-2B 有 18.8 亿个参数，包含 6 个全注意力层（保留随上下文增长的缓存）和
18 个循环层（保留固定大小的状态）。Gemma 4 E2B 有 46.3 亿个参数，
其中一次前向传递会相乘 22.8 亿个。在它的
35 层中，有 15 层保留缓存：3 个全注意力层和 12 个滑动层，后者关注
512 个位置的窗口。两个模型都以 bf16 运行，每个数两个字节。

### 权重、缓存与状态

每个注意力层为每个词元缓存一个键向量和一个值向量，共 $H_\textrm{kv} d_h$ 个数（:numref:`sec_kv-cache`）。最小的情况是 Qwen3.5-2B 的一个全注意力层：2 个宽度为 256 的键值头，在每个数 $b = 2$ 字节时缓存
$2 \cdot 2 \cdot 256 \cdot 2 = 2{,}048$ 字节/词元。滑动层按同样规则缓存，但只缓存窗口内的位置。循环层不为每个词元缓存任何东西。它保留一个 $H_v d_k d_v$ 个数的状态以及卷积的最近输入。对于 $B$ 条 $n$ 个词元的序列，模型因此需要

$$
\begin{aligned}
M(n, B) = bP &+ B \Big[ \sum_{\textrm{full}} 2 H_\textrm{kv} d_h\, b\, n
+ \sum_{\textrm{sliding}} 2 H_\textrm{kv} d_h\, b \min(n, w_c)
+ L_l\,(H_v d_k d_v\, s + C k_c\, b) \Big] \\
&+ \textrm{Act}(n, B) + B\, n_\textrm{out} V b
\end{aligned}
$$
:eqlabel:`eq_lm_hf_memory`

字节。这个公式很长，但每一项都很简单。第一项是权重，
即 $P$ 个参数，每个 $b$ 字节。方括号里是一条序列的内存，它有三部分。
前两部分是保留缓存的全注意力层和滑动层的缓存。第三部分是 $L_l$ 个循环层各自记住的内容：
它的状态，每个数 $s$ 字节，以及
它卷积的最近 $k_c$ 个输入，每个输入的宽度都是查询、键和值加在一起的 $C$。
$\textrm{Act}$ 表示一次前向传递的激活值，
最后一项是保留的 $n_\textrm{out}$ 个位置的 logits，
词表大小为 $V$。有两个常数沿用了库的约定，一旦写进公式就可以忘掉。
窗口 $w = 512$ 覆盖当前词元和前面 511 个词元，因此
缓存 $w_c = w - 1$ 个位置。虽然宽度为 4 的因果卷积只需要三个早先的输入，
但全部 $k_c = 4$ 个都会保留。

`config_memory` 逐项返回这些项，并把方括号拆分为缓存和状态。
它对 `_hf_layers` 的循环就是 :eqref:`eq_lm_hf_memory` 中的方括号：
第一个分支加上循环层的状态，
最后几行加上保留缓存的注意力层的缓存。
量 `mixer` 属于激活值项，它统计处理提示时
残差流和最宽层的张量。对于 Qwen3.5-2B，最宽的层是循环层，
计数大约是每个词元 38,000 个数。在所有项中，这一项最不值得信任。
它是根据内核分配的张量拼出来的估计，必须经过检验。

```{.python .input #hf-models-config-memory}
%%tab pytorch
#@save
def config_memory(config, seq_len, batch_size, dtype_bytes=2, *,
                  state_bytes=4, conv_bytes=None, conv_taps=None,
                  window_cached=None, include_vision=False, include_mtp=False,
                  logits_to_keep=1):
    """Bytes to run a model on `batch_size` sequences of `seq_len` tokens.

    The defaults store what Transformers 5.22.2 stores: a sliding layer keeps
    `sliding_window - 1` positions, a linear-attention layer all
    `linear_conv_kernel_dim` convolution inputs; a prefill holds every
    position until it ends: `window_cached=seq_len`. `activations` counts
    what a prefill holds at its peak with the kernels `load_hf` binds: the
    residual stream and the largest layer's tensors, rotary tables (under
    3%) aside. `logits_to_keep` of None or 0 keeps every position's logits."""
    import warnings
    c, t = _hf_text_config(config)
    n, B, b = seq_len, batch_size, dtype_bytes
    if n > t.get('max_position_embeddings', n):
        warnings.warn(f'seq_len {n} exceeds max_position_embeddings '
                      f'{t["max_position_embeddings"]}')
    if window_cached is None and t.get('sliding_window'):
        window_cached = t['sliding_window'] - 1
    conv_bytes = b if conv_bytes is None else conv_bytes
    if conv_taps is None:
        conv_taps = t.get('linear_conv_kernel_dim')
    d, H = t['hidden_size'], t['num_attention_heads']
    gate = 2 if (t.get('attn_output_gate')  # gated attention output
                 or t['model_type'] == 'qwen3_5_text') else 1
    kv = state = mixer = 0  # mixer: entries per token of the widest layer
    for kind, d_h, H_kv, shared in _hf_layers(t):
        if kind == 'linear_attention':  # fixed matrix state + conv inputs
            H_v, d_k = t['linear_num_value_heads'], t['linear_key_head_dim']
            d_v, K = t['linear_value_head_dim'], (
                t['linear_num_key_heads'] * d_k)
            V, C = H_v * d_v, 2 * K + H_v * d_v
            state += H_v * d_k * d_v * state_bytes + C * conv_taps * conv_bytes
            # Chunked kernel (64 tokens): the convolved q, k, v and their
            # copy, normalized q, k, w, u, new values, output, output gate,
            # one d_k x d_v state per chunk and a 64 x 64 block per chunk;
            # with more value heads than key heads, q and k are first
            # repeated to the value heads, two more tensors of H_v d_k
            repeat = 2 * H_v * d_k if H_v > t['linear_num_key_heads'] else 0
            mixer = max(mixer, 2 * C + 3 * K + 4 * V + repeat
                        + H_v * (d_k * d_v // 64 + 64))
            continue
        # Q (and gate), K, V, normalized and rotated Q and K, output (gated)
        mixer = max(mixer, (3 + 4 * (gate - 1)) * H * d_h + 4 * H_kv * d_h)
        if not shared:  # a KV-sharing layer reads an earlier layer's cache
            kept = min(n, window_cached) if kind == 'sliding_attention' else n
            kv += 2 * H_kv * d_h * b * kept
    f = t['intermediate_size'] * (2 if t.get('use_double_wide_mlp')
                                  and t.get('num_kv_shared_layers') else 1)
    # The embeddings, the layer input and its normalized copy live across a
    # layer; the MLP adds the attention's residual and its three f-wide
    # products. Gemma 4 keeps its per-layer inputs for the whole pass.
    per_layer = t['num_hidden_layers'] * (
        t.get('hidden_size_per_layer_input') or 0)
    params = config_params(config, include_vision, include_mtp)
    n_out = min(logits_to_keep, n) if logits_to_keep else n
    memory = {'params': params, 'weights': params * b,
              'kv_cache': B * kv, 'recurrent_state': B * state,
              'activations': B * n * b * (max(3 * d + mixer, 4 * d + 3 * f)
                                          + per_layer),
              'logits': B * n_out * t['vocab_size'] * b}
    memory['total'] = sum(memory.values()) - params
    return memory
```

这么长的公式最好用数字来说明。下一个单元将它的各项制成表格，针对一条序列，直到每个模型的最大上下文。先说一下单位。分配器分配的内存用 GiB 和 MiB（$2^{30}$ 和 $2^{20}$ 字节）计量，和 PyTorch 报告的一样。文件大小和每秒移动的字节用 GB 和 MB（$10^9$ 和 $10^6$ 字节）计量，和 Hub 与数据手册报告的一样。1 GiB 比 1 GB 多 7%，所以 Qwen 权重的 3.8 GB 在表中显示为 3.505 GiB。

表的最后一列是一个假想模型的缓存：它形状相同，但每一层都在每个位置保留自己的键和值。对于 Qwen3.5-2B，我们可以预测真实模型在何处低于它。六个全注意力层每个词元缓存 $6 \cdot 2{,}048 = 12{,}288$ 字节。18 个循环层中的每一个都保存 16 个 $128 \times 128$ 数的状态（$s = 4$ 字节，因为字段 `mamba_ssm_dtype` 要求 fp32 状态），以及四个 6144 数的 bf16 卷积输入。它们合计在任何上下文下都占
$18\,(16 \cdot 128 \cdot 128 \cdot 4 + 6{,}144 \cdot 4 \cdot 2) = 19{,}759{,}104$
字节。而 24 个全注意力层每个词元会缓存 49,152 字节。两者相等时
$12{,}288\,n + 19{,}759{,}104 = 49{,}152\,n$，即 $n = 536$。

```{.python .input #hf-models-memory-table}
%%tab pytorch
GiB = 2**30
TERMS = ('weights', 'kv_cache', 'recurrent_state', 'activations', 'logits',
         'total')

def all_attention(config):
    """The text configuration with every layer keeping its own keys and
    values; with window_cached=n, sliding layers keep every position too."""
    t = config.get_text_config().to_dict()
    t['layer_types'] = ['full_attention' if kind == 'linear_attention'
                        else kind for kind in t['layer_types']]
    t['num_kv_shared_layers'] = 0
    return t

def crossover(config):
    """The smallest context at which the cache and state take fewer bytes
    than the all-attention counterfactual's cache, by bisection."""
    def smaller(n):
        mem = config_memory(config, n, 1)
        return mem['kv_cache'] + mem['recurrent_state'] < config_memory(
            all_attention(config), n, 1, window_cached=n)['kv_cache']

    hi = 1
    while not smaller(hi):
        hi *= 2
    lo = hi // 2  # smaller(lo) fails, smaller(hi) holds
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if smaller(mid) else (mid, hi)
    return hi

rows = []
for m, c in configs.items():
    for n in (1024, 4096, 16384, 65536,
              c.get_text_config().max_position_embeddings):
        mem = config_memory(c, n, 1)
        kv_all = config_memory(all_attention(c), n, 1, window_cached=n)
        rows.append({'model': NAMES[m], 'n': n,
                     **{k: mem[k] / GiB for k in TERMS},
                     'all-attn kv': kv_all['kv_cache'] / GiB})
print(pd.DataFrame(rows).rename(columns={'recurrent_state': 'state'})
      .round(3).to_string(index=False))
for m, c in configs.items():
    mem, mem_next = config_memory(c, 4096, 1), config_memory(c, 4097, 1)
    slope = mem_next['kv_cache'] - mem['kv_cache']  # B/token beyond windows
    fixed = mem['kv_cache'] + mem['recurrent_state'] - 4096 * slope
    slope_all = config_memory(all_attention(c), 1, 1,
                              window_cached=1)['kv_cache']
    n_star = crossover(c)
    print(f'{NAMES[m]}: {slope:,} B/token + {fixed:,} B; all attention '
          f'{slope_all:,} B/token')
    print('    smaller ' + ('at every context' if n_star == 1 else
                            f'beyond {n_star - 1:,} tokens')
          + f', {(slope * 16384 + fixed) / (slope_all * 16384):.2f} of it '
          f'at 16,384')
logits = config_memory(configs[QWEN], 16384, 1, logits_to_keep=None)
print(f'logits of all 16,384 positions: {logits["logits"] / 1e9:.1f} GB')
```

先横着读一行，Qwen3.5-2B 在 4096 个词元处：权重占 3.5 GiB，其余一切占 0.36 GiB。对于一个短提示的用户来说，权重几乎就是全部。然后向下读 `kv_cache` 和 `activations` 列，它们与上下文成正比增长。

表下方的几行说明，混合模型每条序列的内存是斜率加常数（:numref:`fig_hy-cache`）。在 536 个词元以下，Qwen3.5-2B 每条序列占用的内存比同形状的 Transformer 还多。在 16,384 个词元处，它只占后者的 0.27，趋近于其全注意力层比例所预测的四分之一。Gemma 4 E2B 也有同样的形式：斜率来自保留缓存的三个全注意力层，常数来自十二个滑动层，两者都留作练习推导。在 16,384 个词元处，它只占全注意力对应模型的 0.15。

有两项比缓存更大，第一项可能会让习惯盯着缓存的读者吃惊。一次性处理提示时，Qwen3.5-2B 每个词元要保留大约 76,000 字节的激活值，也就是估计的 38,000 个数乘以每个两个字节。这是它每词元缓存的六倍，所以一个长提示即使缓存放得下，也可能无法一次性处理。在 262,144 个词元的最大上下文处，缓存占 3 GiB，激活值占 18.5 GiB。第二项是 logits。它那一列显示为零，只是因为表和 `generate` 一样只保留一个位置的 logits。一次前向传递默认返回每个位置的 logits，而 16,384 个位置、248,320 个词表项的 logits 占 8.1 GB，即 7.6 GiB，是权重的两倍多。生成只需要最后一个位置，这正是 `logits_to_keep=1` 计算的内容。

### 实测内存
:label:`subsec_lm_hf_measured`

现在我们在 GPU 上检验这个公式。就本节而言，两个数字描述这块 GPU。一个是它的显存，24 GB。另一个是它的内存带宽 $\beta$，即它在内存和算术单元之间移动字节的速率（:numref:`sec_hardware`）。我们现在测量后者，因为与内存一起计时的*解码步骤*（每一步从缓存生成一个词元）将以它为参照。为了测量它，我们把一个大约 1 GB 的数组翻倍——这会读取一次数组并写入一个同样大小的数组——然后用移动的字节数除以时间。

```{.python .input #hf-models-bandwidth}
%%tab pytorch
BETA_DATASHEET = 1.0e12  # bytes/s, RTX 4090
if GPU:
    x = torch.randn(256 * 1024 * 1024, device=d2l.try_gpu())  # 1 GiB fp32
    beta = 2 * x.nbytes / d2l.Benchmark(lambda: x * 2.0).time
    del x
    print(f'measured {beta / 1e12:.2f} TB/s '
          f'(datasheet {BETA_DATASHEET / 1e12:.1f} TB/s)')
```

这块 GPU 的移动速度大约是 0.9 TB/s，比数据手册中的 1.0 TB/s 略低（:numref:`tab_gpu_specs`）。

现在来看内存。我们一次性处理一个提示并测量三件事，每一件都能捕捉另外两件会漏掉的错误。

第一件是缓存本身。`cache_bytes` 遍历从缓存对象可达的每个张量，按 dtype 累加字节数，然后我们将总和与 :eqref:`eq_lm_hf_memory` 的方括号比较。只有这个计数能看到每个张量的 dtype。第二件是分配器从传递前到传递后的增长，与方括号加上保留的 logits 比较。只有分配器能看到传递留下但缓存对象没有引用的内存。第三件是传递期间分配器的峰值，与整个公式比较。只有峰值能检验激活值估计。

`cache_bytes` 返回两个计数。它的*逻辑*（logical）字节数把每个不同的
张量计一次，而*驻留*（resident）字节数把每一块底层内存
计一次。当一个小视图让一整块大内存保持存活时，两者就会不同。下面的表
在 `held` 列中报告它们的比值；一个只占用自身所需内存的缓存，
其 `held` 为 1。

```{.python .input #hf-models-cache-bytes}
%%tab pytorch
#@save
def cache_bytes(cache):
    """Bytes of the floating-point tensors reachable from a cache object,
    by dtype: logical (every distinct view) and resident (every underlying
    storage once). Integer tensors are bookkeeping, not cache."""
    import collections
    logical, resident = collections.Counter(), collections.Counter()
    views, storages, visited, todo = set(), set(), set(), [cache]
    while todo:
        obj = todo.pop()
        if isinstance(obj, torch.Tensor) and obj.is_floating_point():
            if (obj.data_ptr(), obj.shape) not in views:
                views.add((obj.data_ptr(), obj.shape))
                logical[obj.dtype] += obj.nbytes
            storage = obj.untyped_storage()
            if storage.data_ptr() not in storages:
                storages.add(storage.data_ptr())
                resident[obj.dtype] += storage.nbytes()
        elif id(obj) not in visited:
            visited.add(id(obj))
            if isinstance(obj, dict):
                todo.extend(obj.values())
            elif isinstance(obj, (list, tuple)):
                todo.extend(obj)
            elif type(obj).__module__.startswith('transformers.'):
                todo.extend(vars(obj).values())  # cache and layer objects
    return logical, resident
```

将提示一次性处理并保留其缓存的过程称为*预填充*（prefill）
（:numref:`sec_kv-cache`）。辅助函数 `d2l.hf_measure` 对 *The Time Machine* 的前
256、1,024、4,096 和 16,384 个词元执行预填充，完成上述三项测量，
为解码步骤计时，并断言 `cache_bytes` 找到的字节数等于公式给出的值。
它是本节调用但不展示代码的约十个测量辅助函数之一：计时器、
分析器以及批量大小搜索，它们的源码都在本书的库中。
`d2l.hf_memory_table` 打印的每一行包含以下列：

- `walker MiB`、`formula MiB`：`cache_bytes` 找到的缓存字节数，以及
  :eqref:`eq_lm_hf_memory` 中方括号给出的字节数；
- `growth`、`after step`：预填充期间分配器的增长，以及再经过一步解码后的增长，
  都除以各自推导得到的值；
- `peak`：预填充期间分配器的峰值，除以公式给出的值；
- `held`：驻留字节数除以逻辑字节数。

前两列之后的每一列都是一个比值，应当读作 1。在 256 个
词元处，我们预期缓存和状态占用 $12{,}288 \cdot 256 + 19{,}759{,}104$ 字节，
即 21.84 MiB。

```{.python .input #hf-models-run-qwen}
%%tab pytorch
MiB, BUDGET = 2**20, 15 * GiB  # a 15 GiB slot of a 24 GB card

def close(measured, derived, rel=0.05):  # allocator rounding: 2 MiB
    return abs(measured - derived) <= max(rel * derived, 2 * MiB)

if GPU:
    qwen_rows = d2l.hf_measure(model, configs[QWEN], book_ids, beta)
    print(d2l.hf_memory_table(qwen_rows).to_string(index=False))
    for row in qwen_rows:  # right after the prefill; the prefill's peak
        assert close(row['growth'], row['growth_derived'])
        assert close(row['peak'], row['peak_formula'], 0.1)
```

`cache_bytes` 在每个上下文长度上都逐字节地找到了公式给出的字节数。
输出的前两行证实了 `mamba_ssm_dtype` 字段所宣告的内容：
模型以 bf16 运行，并将其循环状态保持为 fp32，也就是公式中的
$s = 4$。预填充之后以及再经过一步解码之后，分配器的增长都等于公式推导出的值，
即缓存加上一个位置的 logits，
并且缓存没有让任何未使用的内存块保持存活（`held`
为 1）。峰值是估计值的 0.98。这种吻合在三者中最不
令人意外。我们是从这些内核分配的张量中拼出激活值项的，
所以它证实的是清单完整，而不是
我们本可以事先预测出来。

再做两项检查。保留全部 4,096 个位置 logits 的一次预填充，
其增长应当比缓存多出 $4{,}096 \cdot 248{,}320 \cdot 2 = 2{,}034{,}237{,}440$ 字节。
此外，公式还应当告诉我们 15 GiB 预算能装下多少内容——
15 GiB 是我们 24 GB 中的一块，大约相当于一张 16 GB GPU 能提供的容量。我们
搜索 4,096 个词元提示能容纳的最大批量，以及（按 2 的幂）
一次预填充能撑住的最长单条提示。各项表格对两者都给出了预测。
它在 4,096 个词元处的总计为 3.860 GiB，其中权重
占 3.505 GiB，因此每条序列增加 0.355 GiB。那么
$(15 - 3.505) / 0.355 = 32.4$，应当能放下 32 条序列。对于单条
提示，在 65,536 个词元处总计为 8.9 GiB。缓存和激活值
随长度翻倍，因此在 131,072 个词元处大约为 14.3 GiB，刚好
落在预算之内。

```{.python .input #hf-models-qwen-capacity}
%%tab pytorch
def capacity(model, config, ids):
    """The largest batch at 4,096 tokens and the longest context that fit
    BUDGET: measured against the formula."""
    (b, n), (b_formula, n_formula), overhead = d2l.hf_capacity(
        model, config, ids, BUDGET)
    print(f'within 15 GiB, measured: batch {b} at 4,096 tokens, {n:,} '
          f'tokens at batch 1')
    print(f'by the formula: batch {b_formula}, {n_formula:,} tokens; '
          f'allocator overhead {overhead / MiB:.0f} MiB')
    assert abs(b - b_formula) <= max(1, 0.1 * b_formula)
    assert n == n_formula

if GPU:
    out, _, growth, _ = d2l.hf_prefill(model, book_ids, 4096, keep=0)
    del out  # it kept every position's logits
    mem = config_memory(configs[QWEN], 4096, 1, logits_to_keep=0)
    extra = growth - mem['kv_cache'] - mem['recurrent_state']
    print(f'logits of all 4,096 positions: growth beyond the cache '
          f'{extra:,} B, derived {mem["logits"]:,} B')
    assert abs(extra - mem['logits']) <= 0.05 * mem['logits']
    capacity(model, configs[QWEN], book_ids)
```

logits 项是精确的，而搜索也如预测那样找到了批量 32 和上下文
131,072 个词元。一旦所用内核的激活值项已知，一份配置文件加上一页算术
就能告诉我们这个模型能服务多少负载。参数计数和缓存计数可以直接
套用到它的同系列模型上。激活值估计是否也能套用则是另一个
问题，一个练习会把它用到 Qwen3.5-4B 上——那个模型在构建这个估计时
完全没有参与。

这种吻合归功于本节第一个单元格里的分配器设置。
公式统计的是张量请求的字节数，而分配器可能会持有多得多的内存。
PyTorch 的分配器以大段的方式获取内存，并在段内复用已释放的块（:numref:`fig_bg_allocator`）。
不幸的是，一个比所有空闲块都大的张量就需要一个新段，于是即使还有若干 GiB 以碎片形式空着，
批量也可能耗尽内存。开启
`expandable_segments` 后，段可以就地增长，分配器只比张量请求多持有 167 MiB，
搜索结果也就落在了公式预测的位置上。

### 融合内核
:label:`subsec_lm_hf_kernels`

到目前为止，我们一直把运行模型的代码视为给定的。但同样的
张量可以由不同的 GPU 程序来运行，而这种选择会改变
一个提示需要多少内存、以及需要多长时间。

在 GPU 张量上的每一个 PyTorch 操作都会启动一个内核（kernel），也就是一段编译好的 GPU
程序，它从 GPU 内存中读取输入，并将结果
写回。每次启动都会让*主机*（host），也就是运行我们 Python 的 CPU，付出 5
到 15 µs 的代价（:numref:`subsec_comp-overhead`），而且两个内核之间的每个中间结果
都会占用内存，并被多写一次、多读一次。
*融合*（fused）内核在一次启动中完成一串操作，并把
中间值留在寄存器里（:numref:`subsec_comp-fusion`）。
Transformers 的建模代码是为了可读性而写的，表现为一连串
PyTorch 操作。我们称之为*参考*（reference）代码。对于我们这些模型中的两种操作，
存在融合内核。设置行 `d2l.bind_hf_kernels()` 和
`load_hf` 会在一切可运行的地方选用它们，因此上面的每一次
测量运行的都是它们。这两种操作中的第一种是 delta
规则。

Qwen3.5 的循环层在读取提示时，并不会逐个词元地应用 delta 规则。
它们一次处理 64 个词元，用一次三角
求解代替每个块的 64 次更新（:numref:`sec_deltanet`）。
参考代码在这里对内存很大方。它把输入复制为 fp32，
在 GPU 内存中一次性构建所有块的每一个中间矩阵，
然后在一个 Python 循环里逐块访问，每个块、每一层都要启动好几次。
`flash-linear-attention`（`fla`）包把这一切替换为
每层几个融合内核。它们读取 bf16 输入，并把
fp32 中间结果留在内核内部。它们向 GPU 内存
写出的东西几乎只有解，也就是每个块一个状态以及输出。
这些内核需要 GPU，而且 `load_hf` 只在 16 位输入上使用它们。

为了看清融合内核节省了什么，我们用两种方式预填充三种提示长度。
`d2l.reference_kernels` 在一个 `with` 块内把模型切换到参考代码。
各列给出超过权重的峰值（GiB），
分别是 :eqref:`eq_lm_hf_memory` 的估计值和实测值，以及
预填充和一步解码的时间。

```{.python .input #hf-models-kernel-compare}
%%tab pytorch
if GPU:  # the opening's model, routed by d2l.bind_hf_kernels
    print('kernels:', ', '.join(f'{k} {v}'
                                for k, v in d2l.hf_kernels(model).items()))
    qwen_compare = d2l.hf_compare_kernels(model, configs[QWEN], book_ids,
                                          (4096, 16384, 65536))
    print(qwen_compare.to_string(index=False, na_rep=''))
```

第一行给出了模型运行的内核：PyTorch 的融合注意力（`sdpa`，
即 :numref:`sec_attention-at-scale` 中的 FlashAttention）、delta 规则用 `fla`，
短卷积用普通 PyTorch。融合预填充在每个长度上
大约只需要参考代码三分之二的内存和一半的时间。
65,536 个词元的提示在权重之上占用 5.3 GiB，而
参考代码需要 8.2 GiB。一步解码的收益较小，大约 26 ms 对
30 ms。

`formula` 列显示的是 :eqref:`eq_lm_hf_memory` 给出的一个下限。它对同一长度的两行
给出同一个估计值，而参考代码还要再多出
一半。激活值项描述的是它所依据的那些内核，
而不是别的内核。

两者计算的是同一个函数吗？逐比特来看不是，因为它们以不同顺序
相加相同的 bf16 数。最后两列比较了每个提示
最后 64 个位置的 logits，最可能的下一个
词元在其中 97% 到 100% 的位置上一致。97% 是好是坏？`ref.,
batch 2` 行给出了参照。它把参考代码与自身在
批量 2 而非批量 1 时的结果比较，一致率是 98%。在 4,096 个词元处，
切换内核对 logits 的改变，大约和改变批量大小
一样大。在 bf16 中，接近相等的值会翻转，这一点值得记住——每当两次运行
对某个词元给出不同结果时。（`max |diff|` 列，即这些位置上两个 logits
之间的最大差值，在两行中的量级
相同。）

### Gemma 4 E2B 的加载与内存

自从读完配置以来，Gemma 4 E2B 就一直在等着，还有三件悬而未决的事
也跟着它一起等。我们还没见过 `load_hf` 的加载报告。我们
还没有运行 Gemma 仓库的采样默认值。而且内存
公式也只在一种架构上检验过。我们先释放 Qwen3.5-2B，
并检查它的内存已归还。随后 `load_hf` 加载文本模型，
这个单元格生成三次：两次使用仓库的默认值，
一次在我们的问题上贪婪生成。

```{.python .input #hf-models-load-gemma}
%%tab pytorch
if GPU:
    del model, prompt, reply, ref, ours
    gc.collect()
    torch.cuda.empty_cache()
    left = torch.cuda.memory_allocated()  # a stray reference keeps 3.5 GiB
    print(f'allocated after freeing Qwen: {left / MiB:.0f} MiB')
    assert left < GiB
    gemma, gemma_tok = load_hf(GEMMA)
    assert gemma.num_parameters() == config_params(configs[GEMMA])
    print(f'{gemma.num_parameters():,} parameters, as config_params says')
    sea = chat(gemma_tok, 'Write one sentence about the sea.').to(
        gemma.device)
    torch.manual_seed(0)
    n_sea = sea['input_ids'].shape[1]
    replies = [gemma_tok.decode(  # the repository's sampling defaults
        gemma.generate(**sea, max_new_tokens=32)[0, n_sea:],
        skip_special_tokens=True) for _ in range(2)]
    for r in replies:
        d2l.print_wrapped(r)
    print('the two replies differ:', replies[0] != replies[1])
    question = chat(gemma_tok, QUESTION).to(gemma.device)
    greedy = gemma.generate(**question, max_new_tokens=64, do_sample=False,
                            top_k=None, top_p=None)
    d2l.print_wrapped(gemma_tok.decode(
        greedy[0, question['input_ids'].shape[1]:], skip_special_tokens=True))
```

加载报告一切正常。类是文本模型
`Gemma4ForCausalLM`，没有任何张量缺失。这正是 :numref:`subsec_lm_hf_hub` 中
避免的那种事故：如果没有名称翻译，这个模型的每一个
张量都会缺失。停止词元是
仓库自带的，因此 `load_hf` 无需添加。对于 Qwen3.5-2B，它会
添加 248046。

被忽略的 1,400 个张量属于一个音频塔和一个视觉塔及其
嵌入层。它们正是文件 10.25 GB 中、除了文本模型的 9.3 GB 之外
仍然缺失的那 1 GB，
解开了两个大小之间的谜题。模型拥有 4,628,569,344 个
参数，与配置预测一致。报告的最后一行
给出了一个内核名 `flex_sdpa`，下一小节会解释它。

使用仓库的默认值，同一个提示给出了两句不同的
关于大海的句子，因为这些默认值会采样。对我们问题的贪婪回复
在 64 个词元用完之前就给出了正确的原因：文本是
一次生成一个词元的，而每个词元都是根据它之前的所有
词元预测出来的。

还剩第三件事：内存公式。我们重复这些测量，
这次在这个架构上。

```{.python .input #hf-models-run-gemma}
%%tab pytorch
if GPU:
    gemma_ids = gemma_tok(book, return_tensors='pt').input_ids.to(
        gemma.device)
    gemma_rows = d2l.hf_measure(gemma, configs[GEMMA], gemma_ids, beta)
    print(d2l.hf_memory_table(gemma_rows).to_string(index=False))
    for row in gemma_rows:  # after the first decode step; the prefill's peak
        assert close(row['growth_after_step'],
                     row['growth_after_step_derived'])
        assert close(row['peak'], row['peak_formula'], 0.1)
    capacity(gemma, configs[GEMMA], gemma_ids)
```

缓存再次与公式逐字节吻合，分配器的增长
和预填充峰值都在 3% 以内吻合。需要关注的列
是 `held`。Transformers 通过保留每个滑动层键和值最后
511 个位置的视图来实现窗口，因此在预填充之后，
这个视图会让整个提示的那些张量都保持存活。在 16,384 个词元处，缓存
占用的字节数是其实际使用的 2.8 倍。第一步解码会复制
窗口并释放其余部分。两个增长列也据此
分别计算。预填充刚结束时，分配器持有每个位置的键和值，
因此 `growth` 是相对于这个计数来衡量的。经过一步
解码后，它只持有窗口，因此 `after step` 是相对于
公式来衡量的。两者都读作 1。

容量规划也必须用同样的方式计算。根据各项表格，一条
4,096 个词元的序列会在 Gemma 的权重之上增加 $9.048 - 8.621 = 0.427$ GiB，
而 $(15 - 8.621) / 0.427 = 14.9$ 似乎意味着能放下 14 条序列。但
在预填充期间，十二个滑动层中的每一层都会持有全部 4,096 个
位置而不是 511 个，每个位置的键和值占 1,024 字节，
对应其一个宽度为 256 的头。这又增加了 0.04 GiB，使每条序列达到 0.467 GiB。
于是 $(15 - 8.621) / 0.467 = 13.7$，搜索结果是 13
条序列，或单条 32,768 个词元的序列。所以缓存更小的这个模型
能服务的序列反而比 Qwen3.5-2B 更少。原因有两个：它的
权重占用了预算中的 8.6 GiB，而 Qwen3.5-2B 只占 3.5 GiB；并且它的每条序列
在预填充期间需要 0.47 GiB，而 Qwen3.5-2B 只需要 0.36 GiB。

### 滑动窗口与 Flex Attention

第二种带有融合内核的操作是滑动窗口下的注意力，
Qwen3.5 没有它，而 Gemma 4 有。在滑动层中，一个
位置只关注自身以及它前面的 511 个位置。PyTorch 的
融合注意力为普通因果规则提供了开关，但像这样一种规则，
它只接受*掩码*（mask）形式——一个标记允许的位置对的张量。
参考代码会构建这个张量：每一对位置一个字节，
也就是 $n^2$ 字节，在 16,384 个词元处为 0.25 GiB，在
65,536 个词元处为 4 GiB。融合注意力曾经消除的二次内存
（:numref:`subsec_attn-counting-memory`）又通过掩码回来了。

*Flex attention* 是 PyTorch 较新的一个接口，它把掩码作为函数
编译进内核，并用一张小表把分数矩阵的每个 tile 标记为
空、满或混合。空 tile 会被跳过，因此
滑动层的工作量与 $n$ 乘以窗口大小成正比。对于单个解码
词元，没有任何东西可以跳过，普通内核反而更快。
加载报告中的 `flex_sdpa` 是我们对这种组合的称呼：提示上用 flex
attention，单个词元上用 `sdpa`。

如果掩码就是全部代价，那么参考代码会比融合内核多需要 $n^2$ 字节。
我们用两种方式预填充四种提示长度，
并在单元格末尾把两个峰值的差除以 $n^2$
字节。比值为 1 就意味着代价只有掩码本身。

```{.python .input #hf-models-gemma-compare}
%%tab pytorch
if GPU:
    gemma_compare = d2l.hf_compare_kernels(
        gemma, configs[GEMMA], gemma_ids, (4096, 16384, 32768, 65536))
    print(gemma_compare.to_string(index=False, na_rep=''))
    peaks = gemma_compare.pivot(index='n', columns='kernels', values='peak')
    fits = peaks.reference.map(lambda v: not isinstance(v, str))
    excess = (peaks.reference[fits] - peaks.fused[fits]) * GiB  # bytes
    print('reference peak minus fused peak, in units of n^2 bytes:\n  '
          + ', '.join(f'{v / n**2:.2f} at {n:,}' for n, v in excess.items()))
```

直到 16,384 个词元，这个预测都成立。比值在 4,096 个词元处为 0.96，
此时掩码只有 16 MiB，不足部分不到 1 MiB；
在 16,384 个词元处为 1.00，此时掩码为 0.25 GiB。在 32,768 个词元处为 1.15：
参考代码比掩码本身还多需要 15%。在 65,536 个词元处，融合预填充
在权重之上峰值为 7.7 GiB，而参考代码在这块 24 GB GPU 上
耗尽了内存。光凭掩码本身解释不了这次失败，
因为 4 GiB 的掩码加上 7.7 GiB 的预填充和 8.6 GiB 的权重，本来
还是放得下的。

剩下的代价来自内核使用掩码的方式。每次调用时，PyTorch 的融合
注意力都会把布尔掩码转换成与查询 dtype 相同的加性掩码，
在 bf16 下每一对位置又要多占 2 个字节。掩码会在
整个传递过程中一直持有，而这个副本只在滑动层做注意力时存在。传递的
峰值出现在别处，也就是双倍宽度的 MLP 中；在较短的
长度下，这个副本始终低于那个峰值，所以多出来的只有掩码本身。在
32,768 个词元处，每对位置 3 个字节合计 3 GiB，注意力已经
成为整次传递的峰值，多出的部分也超过了掩码本身。在 65,536
个词元处，它们合计 12 GiB，已经无法与权重和
层自身的张量同时放下了。

融合预填充也更快，而且提示越长优势越大：4,096 个词元处
1.3 倍，16,384 个词元处约 2 倍，32,768 个词元处 2.5 倍。
解码步骤两种方式耗时相同，相差在几个百分点以内，因为它们
运行的是同一个内核。最可能的下一个词元在最后 64 个位置中的
95% 到 100% 上一致。

在实践中，在信任某个数字之前，先弄清楚模型运行的是哪些内核。
加载报告会打印它们，`d2l.hf_kernels(model)` 也会返回
它们。在 CPU 上，两个模型都运行参考代码。fp32 的循环层也是如此，
早于 A100 和 RTX 30 系列的 GPU（例如 T4）上的滑动窗口也是如此。
在这些情况下，这里的比较数字就
不适用了。当模型卡片引用长提示的内存或速度时，
内核也是这项声明的一部分。

### 解码吞吐量
:label:`subsec_lm_hf_decode`

剩下的是写入速度。一步解码产生一个词元，而
:numref:`sec_hardware` 已经给出了它的时间下界。这一步会把每个
权重读一遍，而且对每个字节只做很少的算术运算，大约一个
浮点运算，因此算术单元在等待内存。这一步的完成时间
不可能快于带宽 $\beta$ 交付这些字节的速度。我们模型的一步
读取的字节数为

$$
R(n) = b\,(P - P_g) + \textrm{KV}_\textrm{read}(n) + 2S
$$
:eqlabel:`eq_lm_hf_decode_bytes`

字节，耗时至少为 $R(n) / \beta$。这里 $P_g$ 统计的是那些被*收集*（gather）的参数，
也就是被查找而不是被相乘的参数，即 Gemma 的
逐层嵌入表。（普通嵌入也会被查找，但它作为输出层时
会被完整读入。）$\textrm{KV}_\textrm{read}$ 是各层参与注意力时读取的缓存。
对于 Gemma，它包括 20 个共享层，
这些层会再次读取第 13 和 14 层的缓存。$S$ 是循环状态
的字节数，每一步读写一次。`bytes_read` 计算这个
公式。

```{.python .input #hf-models-bytes-read}
%%tab pytorch
#@save
def bytes_read(config, n, b=2):
    """Bytes a decode step reads at context n: the weights except the
    gathered per-layer table, every cache a layer attends to (a KV-sharing
    layer re-reads its source's), and the state, read and written."""
    t = config.get_text_config().to_dict()
    t['num_kv_shared_layers'] = 0
    mem = config_memory(t, n, 1, b)
    groups = config_params(config, by_group=True)
    return (b * (sum(groups.values()) - groups['per_layer_embed'])
            + mem['kv_cache'] + 2 * mem['recurrent_state'])
```

模型离这个下界有多近？`d2l.hf_measure` 已经
为解码步骤计过时：每个上下文 64 个贪婪步骤，重复十次。
`d2l.hf_profile_steps` 现在对两个模型的单步解码进行剖析，并记录
GPU 在每个内核上花费的时间。这个单元格为此重新加载 Qwen3.5-2B。
它为每个模型打印一张表，单位为毫秒/解码步，包含以下
列：

- `wall`、`q1`、`q3`：一步的墙钟时间中位数及其
  四分位数；
- `busy`：GPU 工作的时间（剖析器把 GPU 称为
  *设备*（device），打印的行也沿用这一叫法）；
- `matmul`：`busy` 中花在矩阵乘法上的部分；
- `launches`：一步中的内核启动次数；
- `R/beta`：下界 $R(n) / \beta$，分别使用数据手册带宽
  和实测带宽。

```{.python .input #hf-models-profile-compare}
%%tab pytorch
if GPU:  # profiling comes after every timed decode step
    gemma_kernels = d2l.hf_profile_steps(gemma, gemma_ids, gemma_rows)
    del gemma
    gc.collect()
    torch.cuda.empty_cache()
    model = AutoModelForCausalLM.from_pretrained(
        RUN_MODEL, revision=RUN_REV, dtype=RUN_DTYPE, device_map=d2l.try_gpu())
    qwen_kernels = d2l.hf_profile_steps(model, book_ids, qwen_rows)
    for m, rows, kernels in ((QWEN, qwen_rows, qwen_kernels),
                             (GEMMA, gemma_rows, gemma_kernels)):
        print(f'{NAMES[m]}, ms per decode step:')
        print(d2l.hf_time_table(rows, BETA_DATASHEET).to_string(index=False))
        for n in (1024, 16384):
            if n in kernels:
                print(f'kernels with the most device time at {n:,} tokens:')
                d2l.show_kernels(kernels[n])
```

先读两张表的最后一列。Qwen3.5-2B 的一步读取
3.8 GB，在实测带宽下略多于 4 ms，而 Gemma 4 E2B 的一步
读取 4.6 GB，即 5 ms。如果由下界决定，两个模型
将分别以大约每秒 240 和 200 个词元的速度写入。墙钟时间远不止
如此：Qwen3.5-2B 大约 26 ms，是其下界的六倍；Gemma 4 E2B 大约 44 到 49 ms，
大约是其下界的九倍。四分位数与中位数相差不到两
毫秒，因此这个差距不是计时偶然。`busy` 列
说明了时间没有花在哪里。Qwen 的 26 ms 中 GPU 只工作了大约 6 ms，
Gemma 的 44 到 49 ms 中只工作了 10 到 20 ms，其余时间都在等待。

表下方的列表给出了编译器为内核起的名字。这里只有两个
重要：`gemvx` 做矩阵乘向量，`fmha` 是
注意力。下一个单元格把这些列换算成三个发现背后的比值，
并逐一断言。

```{.python .input #hf-models-ratios}
%%tab pytorch
if GPU:
    at = {r['model']: r for r in qwen_rows + gemma_rows if r['n'] == 1024}
    for m, rows in ((QWEN, qwen_rows), (GEMMA, gemma_rows)):
        # The host launches one kernel after another and the device works
        # in between, so the wall time is the launches' time
        share = [r['busy_ms'] / r['wall_ms_median'] for r in rows]
        us_per_launch = [1e3 * r['wall_ms_median'] / r['launches']
                         for r in rows]
        print(f'{NAMES[m]}: device busy {min(share):.0%}-{max(share):.0%} '
              f'of the step, {min(us_per_launch):.1f}-'
              f'{max(us_per_launch):.1f} us of wall time per launch')
        assert max(share) < 0.5
        by_n = {r['n']: r for r in rows}
        if 256 in by_n and 16384 in by_n:  # within 25% is nearly flat
            grow = {k: by_n[16384][k] / by_n[256][k] for k in (
                'wall_ms_median', 'busy_ms', 'bytes_read')}
            print('    16,384 / 256 tokens: wall {:.2f}, busy {:.2f}, bytes '
                  'read {:.2f}'.format(*grow.values()))
            assert grow['wall_ms_median'] <= 1.25
    held = config_params(configs[GEMMA]) / config_params(configs[QWEN])
    read = (bytes_read(configs[GEMMA], 1024)
            / bytes_read(configs[QWEN], 1024))
    ratio = at[GEMMA]['matmul_ms'] / at[QWEN]['matmul_ms']
    print(f'matrix products Gemma/Qwen: {ratio:.2f} (bytes read {read:.2f}, '
          f'bytes held {held:.2f})')
    assert ratio < math.sqrt(read * held)  # closer to bytes read
    for m, c in configs.items():
        groups = config_params(c, by_group=True)
        weights_ms = 2e3 * (sum(groups.values()) - groups['per_layer_embed']
                            ) / beta
        print(f'{NAMES[m]}: matrix products {at[m]["matmul_ms"]:.2f} ms, '
              f'weights read at measured bandwidth {weights_ms:.2f} ms')
        assert at[m]['matmul_ms'] <= 2 * weights_ms
```

*主机设定节奏。* GPU 只在一步的五分之一到四分之一时间内忙碌，
一步中，而 Gemma 在 16,384 个词元处最多也只有约 40%。在这一步的其余时间里，
一块功耗可达 450 W 的 GPU 在等待一个 CPU 核心慢慢跑完
Python。Qwen3.5-2B 的一步启动大约 1,500 个内核，
Gemma 4 E2B 大约 3,200 个，墙钟时间除以启动次数
两者都在 15 µs 左右（14 到 18）。这就是从 Python 发出一次操作的代价
（:numref:`subsec_comp-overhead`），其中还包括库自身的 Python
开销。Gemma 的一步更长，是因为它启动的内核数量是两倍，
而这与模型大小关系不大。

这也解释了前面看起来可疑的、带缓存 `generate` 的每词元 30 ms。
缓存消除了 GPU 的大部分工作，而 GPU 的工作
本来就不是我们在等的东西。出于同样的原因，没有缓存的循环
在 1,024 个词元处损失才那么小。这些占比属于这台主机和
一个*即时执行*（eager）循环，也就是 Python 按顺序逐个发出每个操作：
更快的 CPU 会缩短墙钟时间，但 GPU 时间会保持不变。
因此，Transformers 是这些模型的参考实现，
而不是快速路径。每一步花在主机上的 20 ms 甚至更多，
正是编译后的解码循环和服务引擎要消除的东西，做法是把 Python 从循环中拿掉，
就像 :numref:`subsec_comp-overhead` 中的 CUDA 图那样。

*矩阵乘法以内存速度运行。* 在批量大小为 1 时，每个线性层
都把一个矩阵乘以一个向量，并把矩阵读一遍。这些
内核在 Qwen3.5-2B 上大约耗时 4.3 ms，而以实测带宽读完其
权重需要 4.1 ms；Gemma 4 E2B 上是 5.5 ms 对 5.0 ms：
都在下界的 10% 以内。Gemma 的矩阵乘法耗时大约是 Qwen 的 1.3 倍。
这接近两个模型读取字节数的比值 1.2，
而远离它们持有字节数的比值 2.5。Gemma 有一半的
参数只占内存、不花时间。Gemma 剖析中的一行
展示了这个下界在一组矩阵上的具体体现。第二个 `gemvx`
条目运行的是这样一些矩阵：它们把 20 个共享层的双倍宽度 MLP
映射回模型宽度，大小为 $20 \times 12{,}288 \times 1{,}536$，
bf16 下共 755 MB。它耗时 0.9 ms，而以实测带宽把这些矩阵读一遍
需要 0.8 ms。

*上下文几乎无关紧要，但有一个例外。* 从 256 到 16,384 个词元，
两个模型读取的字节数都只增长 5%，墙钟时间也几乎
持平，相差在几个百分点以内。Qwen 的 GPU 时间增长 10%，主要来自
`CatArrayBatchedCopy` 内核，它会在每一步复制每个全注意力层的整个
缓存，只为了追加一个词元。例外是 Gemma 4 E2B，
它的 GPU 时间翻了一倍。它的七个全注意力层在 16,384 个词元处读取大约 0.2 GB
缓存，在这个带宽下只要四分之一毫秒。
然而 PyTorch 用于这种情况的注意力内核——单个查询对上一个又长、头又宽的缓存——
却要 10 ms。这是内核的缺陷，而不是
模型的性质；墙钟时间把它掩盖了，因为主机
本身还更慢。

最后一张图汇总了两个模型的测量结果。它前面的单元格
保存了实测行；没有 GPU 时，这张图会读取已发布的
副本。

```{.python .input #hf-models-save-table}
%%tab pytorch
if GPU:  # the candidate file; a download never writes to this path
    measured = {'rows': qwen_rows + gemma_rows, 'beta_measured': beta,
                'transformers': transformers.__version__}
    path = os.path.join('..', 'data', 'lm', 'rerun',
                        'lm-hf-memory-speed.json')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(measured, f, indent=1)
```

```{.python .input #hf-models-plot}
%%tab pytorch
if not GPU:  # the rows of the run behind the published figure
    with open(d2l.download('lm-hf-memory-speed-v2',
                           os.path.join('..', 'data', 'lm'))) as f:
        measured = json.load(f)
curves = {'mem': {}, 'time': {}}  # (panel, model, style): (x, y)
for m, c in configs.items():
    rows = [r for r in measured['rows'] if r['model'] == m]
    n_run = [r['n'] for r in rows]
    ns = [2**k for k in range(
        8, c.get_text_config().max_position_embeddings.bit_length())]
    mem = [config_memory(c, n, 1) for n in ns]
    curves['mem'] |= {
        (m, '-'): (ns, [(f['kv_cache'] + f['recurrent_state']) / MiB
                        for f in mem]),
        (m, '--'): (ns, [config_memory(all_attention(c), n, 1,
                                       window_cached=n)['kv_cache'] / MiB
                         for n in ns]),
        (m, 'o'): (n_run, [r['walker_logical'] / MiB for r in rows])}
    curves['time'] |= {(m, style): (n_run, [r[k] for r in rows])
                       for k, style in (('wall_ms_median', '-'),
                                        ('busy_ms', '--'),
                                        ('r_over_beta_measured_ms', ':'))}
# The solid curves of both models, then the first model's other curves: a
# legend of four names the models by colour and the rest by line style
_, axes = d2l.plt.subplots(1, 2, figsize=(6.2, 3.2), layout='constrained')
color = {QWEN: 'C0', GEMMA: 'C1'}
for ax, panel, ylabel, xlim, ylim, solid, styles in (  # both axes log
        (axes[0], 'mem', 'cache + state (MiB)', None, (2, 2e5), 'formula',
         {'--': 'all attention', 'o': 'measured'}),
        (axes[1], 'time', 'ms per decode step', (128, 32768), (3, 800),
         'wall', {'--': 'device busy', ':': 'bytes read / β'})):
    keys = ([(QWEN, '-'), (GEMMA, '-')] + [(QWEN, s) for s in styles]
            + [(GEMMA, s) for s in styles])
    X, Y = zip(*(curves[panel][k] for k in keys))
    with d2l.plt.rc_context({'legend.fontsize': 'small'}):
        d2l.plot(list(X), list(Y), 'context (tokens)', ylabel,
                 [f'{NAMES[QWEN]} {solid}', f'{NAMES[GEMMA]} {solid}',
                  *styles.values()], xlim=xlim, ylim=ylim, xscale='log',
                 yscale='log', fmts=[color[m] + s for m, s in keys],
                 axes=ax, legend_loc='upper left')
```

两块面板都使用对数坐标，因此相等的距离表示相等的
比值。左图中，实测点落在由配置推导出的
曲线上。混合模型起初几乎水平，刚好在其 18.8 MiB 的
状态之上，并在 536 个词元处穿到虚线所示的全注意力线下方。右图中，
每个模型的三条曲线在所有上下文长度上都保持同一顺序：
点线的下界 $R(n) / \beta$ 位于虚线的 GPU 时间之下，而 GPU 时间
又位于实线的墙钟时间之下。对于 Qwen3.5-2B，三条线都近乎水平，大约分别为 4、6
和 26 ms，最宽的间隔在 GPU 与时钟之间。整个面板中只有
一条曲线发生弯折。Gemma 的 GPU 时间朝 16,384 个词元
翻了一倍，而它上方的墙钟时间却毫无察觉。

本节的所有内容都运行在我们没有编写、也没有阅读过的建模代码上。
Qwen3.5 之前的 Qwen3 家族，每一层都是注意力，
与本书的 Transformer 块只有少数几处不同。
这就引出了一个测试：它发布的张量能否在本书自己的代码中运行，
并与 Transformers 逐层一致
（:numref:`sec_lm_d2l_checkpoint`）？

## 小结

一个发布的模型就是仓库的一次提交：一个配置、一个带聊天模板的分词器，
以及由库中代码运行的张量。
因此，可重复的加载会固定提交、检查加载了哪些张量，
并显式传入采样参数。配置确定了每一个形状，从它的字段中，
我们在任何下载之前就能数出
参数、每个序列的内存（每个词元一个斜率加上一个
常数），以及一步解码必须读取的字节数。预填充的激活值
是长提示中最大的一项，我们只能估计，
而且只能针对所使用的内核估计。使用融合内核和不产生碎片的分配器时，
GPU 将内存确认在几个百分点以内。对于
写入速度，配置只能给出一个下界，这里是每个词元 4 到 5 ms。
Transformers 的即时执行循环在 Qwen3.5-2B 上需要 26 ms，在 Gemma 4 E2B 上需要 44 到
49 ms，因为主机在数千次内核启动的每一次上
都要花大约 15 µs。

## 练习

1. [code] **同一架构的两个文件。** 训练后的 Qwen3-0.6B
   与它的基础模型具有相同的架构，但权重文件
   在 :numref:`subsec_lm_hf_hub` 中列出的大小相差四分之一。
    1. 用 `d2l.safetensors_header` 读取两个头部，找出
       造成差异的那个张量。
    1. 预测在 `d2l.load_hf` 之后，两个模型各自的
       `model.num_parameters()` 和 `len(model.state_dict())` 会返回什么，然后验证。
       哪一个计数会把共享张量算两次？

1. [code] **一轮对话的结束。** 用 `d2l.load_hf` 加载 Qwen3.5-2B，并向它提一个
   答案很短的问题
   （:numref:`subsec_lm_hf_generate`）。
    1. 用 `add_generation_prompt=False` 渲染这个问题。根据
       这个提示的最后几个词元预测模型首先会写什么，然后
       生成并验证。
    1. 文中说，如果没有 `d2l.load_hf` 添加的停止词元，
       这个模型会在它的回复结束后晚停两个词元。从
       `model.generation_config.eos_token_id` 中移除词元 248046，以
       200 个新词元的上限贪婪生成，并用
       `skip_special_tokens=False` 解码回复。然后在
       温度 1 下采样二十个回复，在温度 1.5 下再采样二十个。在
       到达 `<|im_end|>` 的回复中，是否每一个都晚停两个词元？
       其他回复发生了什么？

1. [code] **组合截断的两种规则。** Transformers 先应用
   top-$k$，再对重新归一化后的分布应用 top-$p$。
   :numref:`sec_decoding` 中的 `sample_next` 函数在
   完整分布上计算两个截断点，并保留较小的计数。
    1. 对于概率 $(0.4, 0.3, 0.2, 0.1)$、top-$k$ 为 3、
       top-$p$ 为 0.75，每条规则保留多少个词元？证明
       顺序规则保留的词元数从不超过另一条规则。对于
       哪些分布，两者保留相同的集合？
    1. 收集 Qwen3.5-2B 在 *The Time Machine* 的 1,000 个
       位置上的下一个词元分布。使用 Gemma 的默认值，即 top-$k$ 为
       64、随后 top-$p$ 为 0.95，在多少个位置上两条规则
       保留不同的集合（Transformers 的 `TopKLogitsWarper` 和
       `TopPLogitsWarper` 实现顺序规则）？在这些位置上，
       顺序规则丢弃了多少概率？

1. **Gemma 4 E2B 的缓存。** 使用
   :numref:`subsec_lm_hf_config` 中打印出的配置字段。
    1. 推导 Gemma 4 E2B 在 bf16 下、超过窗口后的每词元缓存字节数，
       以及它的滑动层增加的常数。
       将两者与 :numref:`subsec_lm_hf_memory` 中内存表单元格为该模型打印的行
       进行核对。
    1. 在什么上下文长度下，一条序列的缓存会等于
       逐层嵌入表的字节数？将答案与模型的
       最大上下文比较。
    1. 在最大上下文下，需要多少条序列的缓存才能超过该表？
       当这个模型服务一个用户时，哪个项主导内存，
       当它服务很多用户时呢？

1. **交叉点上下文。** ● Qwen3.5-2B 的缓存和状态在
   536 个词元之后会低于全注意力模型的缓存。
    1. 对于每 $r$ 层中有一层是全注意力的混合模型，用
       :numref:`tab_lm_hf_config` 中的符号表示交叉点上下文 $n^*$。
       哪些字段会移动 $n^*$，方向如何？
    1. 用 `d2l.config_memory` 根据 Qwen3.5-4B 的配置计算 $n^*$。
    1. 循环状态在每一步解码时都会被读写，而
       缓存只需要被读取。对于一块 GPU 上的许多长请求，
       混合模型会先达到哪个限制：GPU 的内存，还是
       它每步能移动的字节数？（下面关于批量解码的练习会测量后者。）

1. [code] **下载前的预测。** Qwen3.5-4B 没有参与
   本节的任何公式。直到最后一部分再加载它。
    1. 根据它的配置，用
       :eqref:`eq_lm_hf_params` 和 :numref:`tab_lm_hf_mixer` 手工数出它的参数，并与
       `d2l.config_params` 比较。仔细阅读头部字段：它们不重复
       Qwen3.5-2B 的模式。
    1. 用 `d2l.config_memory` 预测 1 到
       4 条 32,768 词元序列的预填充内存。在 15 GiB 的预算内能放下多少条，
       在 24 GB 的 GPU 上能放下多少条？
    1. 用 `d2l.load_hf` 加载模型，并在 24 GB GPU 上预填充
       你的预测允许的最大序列数。
       将参数、缓存以及权重之上的峰值，
       按 :numref:`subsec_lm_hf_measured` 测量，与你的
       预测比较。如果最大批量虽然公式总量低于设备报告的内存却仍然耗尽内存，找出
       差异来自哪里：显卡上哪些内存不属于
       模型的任何张量，预测应该为它留出多少余量？

1. [code] **混合模型的批量解码。** $B$ 条序列的一步解码
   只读取一次权重，但要读取每条序列的缓存和状态
   （:numref:`subsec_kv-cache-batching`）。
    1. 根据 :eqref:`eq_lm_hf_decode_bytes`，推导批量大小 $B^*(n)$，
       使得该批量的缓存和状态读取字节数等于权重读取字节数，
       分别对 Qwen3.5-2B 和它的全注意力对应模型计算。
       分别在 $n = 1{,}024$ 和 $n = 16{,}384$ 处求值。
    1. 在上下文为 1,024 个词元时，测量 Qwen3.5-2B 在批量大小从
       1 到 32 时的一步解码时间。每步时间从哪里开始增长？
       用 GPU 忙碌的时间占比和
       :numref:`subsec_lm_hf_decode` 中的启动次数来解释结果，并与 $B^*$ 比较。

1. [code] **主机上的表。** ● Gemma 4 E2B 的逐层嵌入表
   只被查找，从不被相乘。
    1. 预测把该表保留在主机内存中可以节省多少 GPU 内存，
       以及每一步解码和一次 4,096 词元提示的预填充会从主机向 GPU 传输多少字节。
    1. 将模块 `gemma.get_per_layer_input_embeddings()` 移到 CPU。
       给它一个前向预钩子，把词元 id 移到 CPU，再给它一个
       前向钩子，把它返回的行移到 GPU。测量
       预填充和一步解码的内存与时间。时间损失出现在
       你预测的位置了吗？

1. [code] **掩码的代价。** 文中声称，一个 $n^2$ 字节的布尔掩码
   在 PyTorch 融合注意力使用它时要花费 $3n^2$ 字节。
    1. 在 $n = 4{,}096$、$8{,}192$ 和
       $16{,}384$ 个位置上，对 8 个头、头宽 256 的随机 bf16 查询、键和值
       调用 `F.scaled_dot_product_attention`，一次使用 `is_causal=True`，一次将
       因果规则作为形状为 $(n, n)$ 的布尔掩码传入。测量每次调用的峰值
       内存，并将差值拟合为 $c_2 n^2 + c_1 n$
       字节。$c_2$ 是文中说的每对两个字节吗？
    1. 对于 Gemma 4 E2B 的预填充，文中的比较打印出
       参考实现峰值减去融合实现峰值在 16,384 个词元处为 1.00 $n^2$ 字节，
       在 32,768 个词元处为 1.15 $n^2$ 字节。文中用峰值出现的位置解释了这个台阶：
       较短长度时是双宽 MLP，较长长度时是滑动层的注意力。在
       `d2l.reference_kernels` 内部用前向钩子记录
       每个注意力模块和每个 MLP 内的峰值内存，在 16,384、24,576
       和 32,768 个词元处检查。24,576 落在台阶的哪一边？
    1. 预测参考代码在 24 GB GPU 上能预填充的最长提示，
       然后以 4,096 词元为步长搜索找到它。

1. [extended] **模型护照。** ●● 编写一个函数，接受一个模型
   id，并且只从 `config.json` 和 safetensors 头部打印：
   按组划分的参数、你选择的工作负载下的权重/缓存/状态字节数、
   许可证以及仓库是否受访问限制，还有你的函数不理解的
   每个配置字段。在五个不同家族的近期模型上运行它。哪些
   字段会让它出错，哪些字段会改变内存？

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §18.1]{.kicker}

使用 Hugging Face 的预训练模型<br>
**仓库与固定版本 · 模板与采样默认值 · 配置 · 内存 · 融合内核 · 解码速度**
:::
:::

::: {.slide title="名字写着 2B，文件里有 2.27B，模型加载了 1.88B"}
[问题]{.kicker}

几次库调用就能下载 Qwen3.5-2B，并让它回答一个问题。

- 权重文件在 4.55 GB 中保存了 2,274,069,824 个数。加载后的模型
  有 1,881,825,088 个参数。
- 一个 16,384 个词元的提示能和它一起放进显存吗？一次能放多少个提示？
- 在一块每秒移动 1 TB 数据的 GPU 上，它写入的速度有多快？

::: {.d2l-note}
一个发布的模型就是**一个配置文件加上张量**。它的内存占用以及
解码时间的下界，都可以在任何下载之前从配置中得出。
:::
:::

::: {.slide title="本节结束时，你将能够"}
[目标]{.kicker}

- 在不下载权重的情况下，从仓库中读取每个张量的形状；
- 固定一次加载，使它下个月返回同一个模型；
- 从配置中把模型的参数数到最后一个；
- 推导每条序列的内存，以及预算内最大的批量；
- 给出一步解码时间的下界，并找出即时执行步骤把时间花在了哪里。

**贯穿示例：** 在一块 RTX 4090（24 GB 显存，读取速度 1.0 TB/s）上以 16 位浮点运行的 Qwen3.5-2B：
24 层，宽度 2048。第二个模型：Gemma 4 E2B。
:::

::: {.slide title="先打开检查点，再测量它"}
[本节定位]{.kicker}

::: {.cols .vc}
::: {.col}
| 动作 | 章节 |
|---|---|
| 打开检查点 | **使用 Hugging Face 的预训练模型** |
| | 用本书自己的代码加载发布的检查点 |
| 测量它 | 提示与上下文学习 |
| | 语言模型评分 |
| | 评测套件、评判器与误差条 |
| 内部与外部 | 可解释性 |
| | API 背后的模型 |
:::

::: {.col .narrow}
- **用到：** 带 GPT-2 权重的 `d2l.GPT`、KV 缓存、混合模型、解码的带宽下界。
- **跳过：** 微调、服务引擎、许可证细节（工具附录）。
:::
:::
:::

::: {.slide title="GPT-2 续写问题；现在的模型回答问题"}
GPT-2（2019），32 个贪婪词元：

@!hf-models-gpt2-question

Qwen3.5-2B，在 `apply_chat_template` 之后生成 64 个贪婪词元：

@!hf-models-three-lines

同一个问题，被包装成这个模型训练时用于回答的聊天格式。
:::

::: {.slide title="仓库是配置、分词器和张量的一次提交"}
::: {.cols .vc}
::: {.col}
- `config.json`：每一个形状。
- 分词器文件和 `chat_template.jinja`：文本到词元 id。
- 一个 safetensors *分片*：4571 MB 中的 4548 MB。
- `generation_config.json`：可选，这里不存在。
- 建模代码**在库中**，由 `model_type` 选择。
:::

::: {.col .fig .big}
![](../img/mdl-lm-pretrained-hub-repo.svg)
:::
:::
:::

::: {.slide title="两个范围请求读取每个张量的形状"}
| safetensors 文件的字节 | 内容 |
|---|---|
| 0 到 7 | 头部长度 $m$，一个整数 |
| 8 到 $7 + m$ | JSON：每个张量的名称、dtype、形状和字节范围 |
| 其余部分 | 张量数据，4.5 GB |

@!hf-models-header-read

该文件包含一个语言模型、一个视觉塔和一个多词元预测头（`mtp`）。文本模型只加载第一部分。
:::

::: {.slide title="检查：文件里存了什么？"}
[检查]{.kicker}

Qwen3.5-2B 的权重文件占 4548 MB，保存了 2,274,069,824 个数。这是哪种 dtype？文本模型加载其中 1,881,825,088 个：需要多少 GiB（$2^{30}$ 字节）的 GPU 显存？

::: {.fragment .fade-up}
- $4{,}548 \cdot 10^6 / 2{,}274{,}069{,}824 = 2$ 字节/数：
  **16 位浮点（bf16）。**
- $1{,}881{,}825{,}088 \cdot 2$ 字节 $= 3.76$ GB $=$ **3.5 GiB**
  权重。
- 另外 3.92 亿个数，即 0.8 GB，留在磁盘上。
:::
:::

::: {.slide title="固定版本锁定文件；缺失张量报错检查加载"}
| 风险 | `d2l.load_hf` 中的防护 |
|---|---|
| 仓库发生变化 | `revision=` 一个提交哈希，同时用于模型**和**分词器 |
| 仓库中带有代码 | `trust_remote_code=False`，`use_safetensors=True` |
| 模块找不到张量而保持随机初始化 | 任何缺失张量都报错 |
| 文件还包含图像和音频模型 | 只构建文本模型；列出留在磁盘上的张量 |

::: {.d2l-note .warn}
找不到模块张量的加载器**只会发出警告**：模型参数数量看起来正确，但权重是随机的。
:::
:::

::: {.slide title="GPT-2 在中文上花费三倍的词元"}
四种分词器在三段文本上每个字符的词元数：

@!hf-models-tokenizers

- 英文：四种分词器都大约是每 4 个字符一个词元。
- GPT-2（来自英文网页文本的 50,257 个词元）会为每个缩进空格花费一个词元，并把中文字符拆碎。

::: {.d2l-note}
这个比率把每个**每词元**成本（缓存字节数、每步毫秒数）
转换成文本的**每字符**成本。
:::
:::

::: {.slide title="模型读取的是渲染后的模板，而不是问题本身"}
@!hf-models-chat-template

- 开启和关闭一轮对话的标记各是一个词元（248045 和 248046）。
- 提示在助手一轮的内部结束，因此模型会回答。
- Qwen 可以先在 `<think>` 块中推理。`enable_thinking=False`：由**模板**关闭这个块。不同检查点的默认值不同：要显式传入。
:::

::: {.slide title="一步有缓存的解码大约 30 ms；读取权重只要 4 ms"}
`generate` 循环：计算下一个词元的 logits，选择，追加，在停止词元处停止。

@!hf-models-greedy-check

- 一个没有缓存的四行 argmax 循环写出同样的 32 个词元，在 1024 个词元后大约慢 1.5 倍，在 8192 个词元后大约慢 8 倍。
- 有缓存时：32 个词元大约 1 秒，每个大约 30 ms。以 1 TB/s 读取 3.8 GB 权重只需要 4 ms。**剩下的时间去哪了？**
:::

::: {.slide title="采样默认值藏在仓库里"}
@!hf-models-generation-defaults

- 没有 `generation_config.json`：贪婪，而且唯一的停止词元不是结束一轮聊天的那个。
- 有这个文件：Gemma 会采样，因此两次调用通常会给出两个不同的回复。

::: {.d2l-note .rule}
显式传入每个采样参数。否则比较就会把贪婪模型和采样模型放在一起。
:::
:::

::: {.slide title="检查：Top-k 与 Top-p 同时使用"}
[检查]{.kicker}

下一个词元的概率为 $(0.4, 0.3, 0.2, 0.1)$。Top-$k$ = 3 保留 3 个最可能的词元；top-$p$ = 0.75 保留达到概率 0.75 的最小集合。如果 (a) 每个截断点都在完整分布上计算并取较小计数，(b) top-$p$ 应用于重新归一化后的 top-$k$ 分布，那么可以采样多少个词元？

::: {.fragment .fade-up}
- 规则 (a)：top-$k$ 保留 3 个；top-$p$ 需要 3 个，因为两个词元只占 0.7。**三个词元。**
- 规则 (b)，如 Transformers 中那样：丢弃第四个，重新归一化为 $(0.44, 0.33, 0.22)$；两个词元就占 0.78。**两个词元。**
:::
:::

::: {.slide title="只有少数层保留增长的缓存：24 层中的 6 层，35 层中的 3 层"}
![](../img/mdl-lm-pretrained-layer-layout.svg){width=92%}

- Qwen3.5-2B，一个*混合体*（hybrid）：（3 个*循环*层，1 个全注意力层）× 6。循环层（`linear_attention`）：每个头保存一个固定大小的*状态*，*delta 规则*会对它衰减并按词元部分覆盖。
- Gemma 4 E2B：（4 个*滑动*层，窗口 512，1 个全注意力层）× 7。最后 20 层复用第 13 和 14 层的键和值，因此 15 层保留缓存：3 个全注意力层，12 个滑动层。
:::

::: {.slide title="配置把参数数到了最后一个"}
$$P = Vd + L_f\,(A_f + 3df + 2d) + L_l\,(A_l + 3df + 2d) + d$$

$V$ 行词表，$d$ 宽度，$f$ 为 MLP 宽度；$L_f$ 个全注意力层各有 $A_f$ 个注意力参数，$L_l$ 个循环层各有 $A_l$ 个参数。

@!hf-models-reconcile

$508{,}559{,}360 + 6 \cdot 52{,}433{,}408 + 18 \cdot 58{,}814{,}624 +
2{,}048 = 1{,}881{,}825{,}088$。MLP（$3df$）占一个全注意力层的 72%。
:::

::: {.slide title="Gemma 4 E2B 的一半是每个词元只读一行的表"}
| 组 | 参数 |
|---|---|
| 逐层嵌入，$262{,}144 \times 35 \times 256$ | 2,348,810,240 |
| 嵌入，与输出层共享 | 402,653,184 |
| 35 层的注意力、MLP、投影与归一化 | 1,877,105,920 |
| **加载的文本模型** | **4,628,569,344** |
| 一次前向传递中参与相乘的参数 | 2,279,759,104 |

- 该表只被查找：它占用内存，但不占用时间。
- 文件还多存了 18,880,512 个数：20 个共享层的键和值投影，库从不构建它们。
:::

::: {.slide title="混合模型每条序列的内存是斜率加常数"}
在 bf16 下、状态为 fp32 时，上下文 $n$ 处每条序列的字节数：

| | 每词元 | 常数 |
|---|---|---|
| Qwen3.5-2B：6 个全注意力层，18 个状态 | $6 \cdot 2{,}048 = 12{,}288$ | 19,759,104 |
| 相同形状，24 个全注意力层 | 49,152 | 0 |
| Gemma 4 E2B：3 个全注意力层，12 个滑动层 | 6,144 | 至多 6,279,168 |
| 相同形状，35 个缓存，无窗口 | 43,008 | 0 |

- 一个全注意力层：2（键、值）× 2 个头 × 256 × 2 字节 = 每个词元 2048 字节。

::: {.d2l-note}
$12{,}288\,n + 19{,}759{,}104 = 49{,}152\,n$ 在 $n = 536$ 时相等。超过这个点，混合模型占用更少：在 16,384 个词元时只有全注意力缓存的 **0.27**。
:::
:::

::: {.slide title="实际缓存与斜率和常数逐字节吻合"}
@!hf-models-run-qwen

- *预填充*（prefill）：对提示的一次遍历，并保留其缓存。`walker`：缓存中张量的字节数。后面的列：实测值除以推导值。
- 4096 个词元的预填充：权重 3.505 GiB，缓存 0.047，状态 0.018，**激活值 0.289**，也就是这次传递本身的张量。是缓存的六倍。
- 16,384 个位置的全部 logits 会再增加 8.1 GB，是权重的两倍：只保留一个位置。
:::

::: {.slide title="检查：15 GiB 能放下多少提示？"}
[检查]{.kicker}

Qwen3.5-2B：权重 3.505 GiB。4096 个词元的预填充每条序列需要 0.355 GiB（缓存、状态、激活值）。15 GiB 预算能放下多少条序列？Gemma 4 E2B 呢，它是 8.621 GiB 和 0.467 GiB？

::: {.fragment .fade-up}
- $(15 - 3.505) / 0.355 = 32.4$：**32 条序列。** 实测：32。
- Gemma：$(15 - 8.621) / 0.467 = 13.7$：**13 条。** 实测：13。预填充会保留滑动层的每一个位置，而不是窗口。
- 前提是使用不会产生碎片的分配器（`expandable_segments:True`）；此时其开销为 167 MiB。
:::
:::

::: {.slide title="融合内核只用三分之二内存和一半时间"}
@!hf-models-kernel-compare

- *内核*（kernel）：编译后的 GPU 程序。一次启动让 CPU（*主机*）花费 5 到 15 µs，内核之间的结果要经过内存。
- *参考*代码：每个操作一个内核，fp32 副本，一个 Python 循环。*融合*（`fla`，用于循环层）：每层几个内核。
- 在 97% 到 100% 的位置上最高概率词元相同；批量 2 对批量 1：98%。
:::

::: {.slide title="窗口掩码占用 n² 字节；Flex Attention 把它编译掉"}
Gemma 4 E2B，预填充峰值内存超出权重的部分，单位 GiB：

| 提示词元数 $n$ | 融合 | 参考 | 差值 / $n^2$ 字节 | 融合快多少 |
|---|---|---|---|---|
| 4,096 | 0.48 | 0.49 | 0.96 | 1.3× |
| 16,384 | 1.9 | 2.2 | 1.00 | 1.9× |
| 32,768 | 3.8 | 5.0 | 1.15 | 2.5× |
| 65,536 | 7.7 | 内存不足 | | |

- 参考实现：一个掩码张量，每对位置一个字节。到 16,384 个词元为止，差异只有掩码本身。
- 每次调用时，注意力内核都会再加一个副本，每对位置 2 字节：共 $3n^2$ 字节，在 65,536 个词元时为 12 GiB。在 24 GB 上会耗尽内存。
- Flex attention：掩码是内核内部的一个函数；空块会被跳过。
:::

::: {.slide title="一步解码读取一次权重：至少 4 ms"}
$$R(n) = b\,(P - P_g) + \textrm{KV}_\textrm{read}(n) + 2S, \qquad
t_\textrm{step} \ge R(n) / \beta$$

$b$ 为每个数的字节数，$P$ 个参数，其中 $P_g$ 个只查找不相乘；读取缓存；状态 $S$ 读写一次；$\beta$ 为带宽。

| | 持有字节数 | 每步读取字节数 | 0.92 TB/s 下的 $R / \beta$ |
|---|---|---|---|
| Qwen3.5-2B | 3.8 GB | 3.8 GB | 4.1 ms |
| Gemma 4 E2B | 9.3 GB | 4.6 GB | 5.0 ms |
| 比值 | 2.46 | 1.20 | |
:::

::: {.slide title="即时执行的解码步骤把四分之三的时间花在主机上"}
::: {.cols .vc}
::: {.col .fig .big}
@!hf-models-plot
:::

::: {.col}
- 左图：实测点落在推导出的线上。
- 右图，对数刻度：墙钟时间（实线）、GPU（*设备*）忙碌时间（虚线）、读取字节数 / $\beta$（点线）。Qwen3.5-2B：大约 26、6 和 4 ms。
- *即时执行*（eager）：主机上的 Python 发出每一个操作，每步大约 1500 次和 3200 次启动，每次约 15 µs。
:::
:::
:::

::: {.slide title="矩阵乘法跟随读取字节数：1.3 倍，而不是 2.5 倍"}
@!hf-models-ratios

- 矩阵乘法在带宽下界的 10% 以内运行。
- Gemma 4 E2B 占用 2.5 倍字节，但只读取 1.2 倍：它一半的参数占内存却不花时间。
- 超出下界的情况：Gemma 在 16,384 个词元处对单个查询的注意力内核需要 10 ms。
:::

::: {.slide title="检查：下界与时钟"}
[检查]{.kicker}

Qwen3.5-2B 在批量为 1 时，每一步解码以 0.92 TB/s 读取 3.8 GB，一步启动大约 1500 个内核，每次约 17 µs 墙钟时间。下界允许多少，时钟显示多少？

::: {.fragment .fade-up}
- 下界：$3.8 / 0.92 \approx 4.1$ ms，大约每秒 240 个词元。
- 时钟：$1{,}500 \times 17$ µs $\approx$ 26 ms，大约每秒 40 个词元。
- 编译后的解码循环能消除启动开销，但消除不了那 4 ms。
:::
:::

::: {.slide title="总结"}
[总结]{.kicker}

- 检查点是一次固定的提交：配置、分词器、模板、张量。代码在库中。
- Qwen3.5-2B 的配置精确给出它的 1,881,825,088 个参数，以及每条序列的内存：每个词元 12,288 字节加上 18.8 MiB。
- 在 15 GiB 内：32 条 4096 词元的提示，与推导一致。
- 融合内核：三分之二的内存，一半的预填充时间。
- 解码：下界 4 ms，矩阵乘法在其 10% 以内，墙钟时间 26 ms。

**下一步：** 用本书自己的代码运行同类张量，并逐层核对。
:::
