# API 背后的模型
:label:`sec_lm_api`

<!-- execution: locked; requires: openrouter -->

本章至今的每个模型都运行在我们自己的 GPU 上。我们读取了它的文件，
在本书的代码中运行它的张量，对它发出提示，为它打分，并打开它的内部。
这些模型都没有超过几十亿个参数。

大家最常用的开放模型要大得多。DeepSeek-V4.1-Flash，
其权重任何人都可以下载，拥有约四分之三万亿个参数，
超过一台配备八块 40 GB GPU 的服务器即使每个权重仅占四位也无法装下。
然而，只要有一个账户，任何人都可以向它发送一道小学水平的文字题，
一两秒后读到答案，花费不到千分之一美分。
模型此时成为他人的服务，通过*应用程序编程接口*（API）访问：
我们通过网络发送请求并接收文本。
对于一个我们无法持有的模型，我们还能测量些什么，
又如何让这些测量与先前的测量
一样可信？

托管模型向客户端展示三样东西：协议、价格和
限制。协议是 *chat-completions* 请求，它由 OpenAI
随其聊天模型在 2023 年推出，此后几乎所有托管
模型的公司以及每个本地服务器都已采用。价格
按词元收取，针对我们发送的内容和返回的内容。限制
分为两类：服务拒绝到达过快的请求，并且它无法
返回我们从自己模型读取的大部分内容。

服务对自己知之甚少，所以我们了解到的一切都必须
从外部计时和计数。客户端成为测量工具。
它的第一个问题——一次发送多少个请求——比
计算机还要古老：电话工程师发展了排队论来决定一个
交换机需要多少线路。而且，由于服务可能在不通知的情况下改变，
无法再次运行，它的每个数字都需要一个日期、
服务它的公司名称、一项成本，以及一份存储的响应副本。

我们阅读协议，构建客户端，并运行三个编号
实验。实验 1 询问一个服务器一次能有效保留多少个请求，
实验 2 询问该用哪个模型、以什么价格，实验 3
询问同一请求是否返回相同的回复。它们复用
:numref:`sec_lm_prompting` 的提示词构建器、答案提取器，以及 GSM8K
问题（:numref:`sec_lm_scoring`）和配对比较
（:numref:`sec_lm_eval_suites`）。最后我们询问本章的哪些测量
仍可通过 API 进行。

```{.python .input #api-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #api-imports-extra}
%%tab pytorch
import asyncio
import collections
import contextlib
import datetime
import gc
import hashlib
import heapq
import json
import os
import pandas as pd
import random
import re
import sys
import time
from scipy import stats
from transformers.cli.serving.chat_completion import (
    UNUSED_CHAT_COMPLETION_FIELDS)
```

## chat-completions 协议
:label:`subsec_lm_chat_protocol`

### 托管模型及其提供商

开放权重同时由许多家公司托管，每家都按词元
出售访问权。我们把这样的公司称为*提供商*。*路由器*是一个
把一个地址和一个账户置于许多提供商之前的
服务，并把每个请求转发给其中一家。我们使用路由器 OpenRouter。
提供商的价格各不相同，其服务相同权重的精度也各不相同，
因此对每个模型我们*固定*一个提供商：该模型的每个请求
都由同一家公司服务。

调用服务要花钱，而且服务不一定每次给出相同的答案。
因此本页的输出是一份录音。我们把每个
请求各发送一次，时间是 2026 年 11 月 13 日，并存储了响应，
下面的单元格在不触及网络的情况下回放它们
（:numref:`subsec_lm_api_client` 展示如何做到）。有了你自己的密钥，你可以
制作你自己的录音。下一个单元格的大部分用于配置这套机制，
现在只有其中四个模型名重要。DeepSeek-V4.1-Flash 是
代码和表格称为*旗舰*的模型。Qwen3.8-27B 是一个
小得多的开放权重模型。第三个 gpt-5-nano 是一个*闭源*模型：
它的权重不公开，并且它只出现在一个测试中。Qwen3-4B 是
那个将在我们自己的 GPU 上运行于服务器背后的模型。

```{.python .input #api-config}
%%tab pytorch
API_MODE = os.environ.get('D2L_API_MODE', 'replay')  # or record, live
assert API_MODE in ('replay', 'record', 'live'), API_MODE
if API_MODE != 'replay' and not os.environ.get('OPENROUTER_API_KEY'):
    print(f'D2L_API_MODE={API_MODE} needs OPENROUTER_API_KEY: replaying')
    API_MODE = 'replay'
COST_CAP_USD = 5.0  # for all paid calls of one recording
RECORD_DIR = os.path.join('..', 'data', 'lm-api', 'record')
D2L_API_LOG_DIR = os.environ.get(  # logs outside the repository
    'D2L_API_LOG_DIR', os.path.expanduser('~/.local/share/d2l/lm-api'))
FLAGSHIP = 'deepseek/deepseek-v4.1-flash-1017'  # a dated snapshot id
SECOND = 'qwen/qwen3.8-27b'
CLOSED = 'openai/gpt-5-nano'  # probe only; its outputs are never committed
PROVIDERS = {FLAGSHIP: 'novita', SECOND: 'parasail', CLOSED: 'openai'}
LISTED = [FLAGSHIP, SECOND, CLOSED]  # the router models of the listing
LOCAL = 'Qwen/Qwen3-4B'  # behind transformers serve on our GPU
LOCAL_MODEL = f'{LOCAL}@{d2l.HF_REVISIONS[LOCAL]}'  # requests name id@rev
LOCAL_LIVE = API_MODE != 'replay' and torch.cuda.is_available()
LOCAL_MODE = API_MODE if LOCAL_LIVE else 'replay'
API_SHA1 = {  # the committed caches (zips), recorded 2026-11-13
    'lm-api-listing-v1': '4916ce668be31ed37947dac80bc094a70ee75efc',
    'lm-api-fields-v2': '9a12dce5a344f3e746de0c915fa3d2f505ee0f71',
    'lm-api-probe-v2': 'e9aea3523b8ced2383500d3772bfb82893733354',
    'lm-api-sweep-v1': '63250dccbf90eae6143b5affe74ae25972f514b1',
    'lm-api-gsm8k-v1': '1fbb38c4cf5f65fb69da5ba3719cd850ba768dc6',
    'lm-api-determinism-v1': '448e39446d960dac298a5db3a4e6c0b95051683b',
    'lm-api-effort-v1': '7480d44c1bc2b6f8d2ac90aadf9f50689b569b9b'}
for key, sha1 in API_SHA1.items():
    if sha1 is not None:
        d2l.DATA_HUB[key] = (d2l.LM_DATA_URL + key + '.zip', sha1)
rec = d2l.APIRecording(API_MODE, RECORD_DIR, COST_CAP_USD, PROVIDERS)

def usd(api, r):  # cost of one response: the provider's, else the listing's
    cost = r.usage.get('cost')
    return d2l.api_cost(r.usage, api.price) if cost is None else cost

print(f'mode {API_MODE}, cost cap {COST_CAP_USD} USD, local server '
      f'{"live" if LOCAL_LIVE else "replayed"}')
```

该单元格报告它在回放。在第一个请求之前有两张表，
第一张回答一个问题：路由器对它的
提供商知道些什么？它发布一个*列表*，每个提供商
一行。一行给出上下文长度、价格，以及提供商声称
支持的请求字段，大多数行还给出所服务权重的精度。
下一个单元格从录音期间拍摄的一份快照中打印我们三个固定
提供商的行。

```{.python .input #api-listing}
%%tab pytorch
WEIGHTS = {  # the open weights behind each model, at a pinned commit
    FLAGSHIP: ('deepseek-ai/DeepSeek-V4.1-Flash-1017',
               '1bae0e1088993b9b82de08f59de5be5a34e42170'),
    SECOND: ('Qwen/Qwen3.8-27B', '37561816e66b5b9153b1b64c10968c18c1e6f4a0'),
    LOCAL: (LOCAL, d2l.HF_REVISIONS[LOCAL])}
LISTING = rec.snapshot_listing(LISTED, WEIGHTS)  # taken when recording
rows = []
for m in LISTED:
    e = d2l.listing_endpoint(LISTING, m, PROVIDERS[m])
    price = d2l.price_from_listing(LISTING, m, PROVIDERS[m])
    rows.append({'model': m.split('/')[1], 'provider': e['tag'],
                 'context': e['context_length'], 'in': price.input,
                 'out': price.output, 'cached': price.cached_input,
                 **{f: f in e['supported_parameters'] for f in (
                     'seed', 'logprobs', 'reasoning')},
                 'json': 'structured_outputs' in e['supported_parameters']})
print(f'listing retrieved {LISTING["retrieved"]}; prices in USD per million '
      f'tokens')
print(pd.DataFrame(rows).to_string(index=False))
```

价格以每百万词元的美元计，一个生成词元的成本是
一个提示词词元的四到九倍。这个比例有一个我们从解码
中知道的原因：整个提示词在一个并行
步骤中通过模型，而每个生成的词元都需要属于自己的一步。
`cached` 这一列是一个更低的价格，针对请求开头
与较早请求开头重复的提示词词元。提供商保留了
那个前缀的键和值，即再次提到的键值缓存，不必再计算一次。
最后四列是声明，我们将对它们进行测试。所有这些
数字都带有日期，因为列表可能在不通知的情况下改变。

提供商列中的后缀 `fp8` 表示两个固定的提供商
以 8 位权重服务。对 Qwen3.8-27B 而言，这是发布版
精度的一半，发布版是 bf16。该旗舰从一开始就以低精度
发布，它的部分权重是 8 位，较大的部分是
4 位。

为什么不像以前那样下载这些模型？下一个单元格把每个
参数数量乘以 2 字节（bf16）、1 字节（fp8）和半字节（4 位），
仿佛模型的所有权重都是同一精度。它报告在能放进一块 24 GB 卡
以及有八块 40 GB 或
80 GB GPU 的服务器上能放下的三者中最高的精度。

```{.python .input #api-weights-arith}
%%tab pytorch
PRECISIONS = (('bf16', 2), ('fp8', 1), ('4 bits', 0.5))  # bytes/weight

def best_fit(n, gb):  # the highest precision whose weights fit in gb
    return next((p for p, b in PRECISIONS if n * b <= gb * 1e9), 'none')

rows = []
for m in (FLAGSHIP, SECOND, LOCAL):
    n = LISTING['hf'][m]['params']
    rows.append({'weights': LISTING['hf'][m]['repo'].split('/')[1],
                 'params (B)': n / 1e9,
                 **{f'{p} (GB)': n * b / 1e9 for p, b in PRECISIONS},
                 '24GB card': best_fit(n, 24), '8x40GB': best_fit(n, 8 * 40),
                 '8x80GB': best_fit(n, 8 * 80)})
print(pd.DataFrame(rows).round(1).to_string(index=False))
```

在每个权重四位的情况下，该旗舰仍需要 382 GB，而它的发布版
把部分权重放在八位，需要更多。只有配备八块 80 GB 卡
的服务器能装下它，而且这还没算键值缓存要花的一个字节。
Qwen3.8-27B 则是另一回事。在四位精度下它能放进
我们的 24 GB 卡，我们本来确实可以自己运行它。我们仍然
通过一家提供商来调用它，因为实验 2 需要第二个托管
模型，在第二家公司，来比较价格。Qwen3-4B 能在
bf16 下放进这块卡，这使它成为我们的本地模型。

### 请求与响应

chat-completions 请求是一个通过 HTTP `POST` 发送的 JSON 对象。本节的第一个
请求读作如下，除去两个只有
路由器理解、我们稍后会谈到的字段。

```json
{"model": "deepseek/deepseek-v4.1-flash-1017",
 "messages": [{"role": "user",
               "content": "Carmen has $100, Samantha has $25 more ..."}],
 "temperature": 0,
 "seed": 0,
 "max_tokens": 512}
```

`messages` 字段以角色和内容的列表形式保存对话，
这正是我们在
:numref:`sec_lm_prompting` 中传给对话模板的结构。这里服务器应用模板，
客户端看不到模型读取的词元。大多数其他字段设置
:numref:`sec_decoding` 的采样器。`temperature` 和 `top_p` 字段
塑造一个词元被抽取出来的分布，`max_tokens` 限制
回复的长度，`stop` 列出回复结束的字符串，
`seed` 请求一个可重复的抽取。较新的服务器还接受
在名为 `max_completion_tokens` 下的长度上界。

有几个字段请求额外内容。`logprobs` 请求生成词元
的对数概率，`response_format` 请求遵循 JSON
模式的输出，`n` 请求对一个请求的多个备选回复，`stream` 请求
在生成过程中分块返回回复。

本请求中的问题是我们 GSM8K 测试题集的第一题，即
以数字为答案、我们在
:numref:`sec_lm_scoring` 中打分的小学文字题。下一个单元格创建的
客户端可以花费录音成本上限的 `share` 那一份，并且它关闭一个
称为推理的功能，我们马上会谈到。

```{.python .input #api-first-call}
%%tab pytorch
gsm_train = pd.read_parquet(d2l.download_keyed('gsm8k-train'))
gsm_test = pd.read_parquet(d2l.download_keyed('gsm8k-test'))
samples = pd.read_json(d2l.download_keyed('lm-gsm8k-samples-v1'),
                       lines=True)
# the 100 test problems of the scoring section, by its seeded rule
GSM_IDS = [int(i) for i in dict.fromkeys(samples.problem_id)]
assert GSM_IDS == list(np.random.default_rng(0).permutation(
    len(gsm_test))[:100])
flagship = rec.hosted(FLAGSHIP, rec.cache('lm-api-probe-v2', 'flagship'),
                      share=0.05, reasoning={'enabled': False})
question = [{'role': 'user', 'content': gsm_test.question[GSM_IDS[0]]}]
r = flagship.chat(question, temperature=0, seed=0, max_tokens=512)
print(r.text)
u = r.usage
print(f'finish {r.finish_reason}; {u["prompt_tokens"]} prompt and '
      f'{u["completion_tokens"]} completion tokens ({u["reasoning_tokens"]} '
      f'reasoning, {u["cached_tokens"]} cached)')
print(f'{r.t_total:.2f} s; served {r.model} by {r.provider}; '
      f'system_fingerprint {r.system_fingerprint}')
print(f'{u["cost"]:.6f} USD billed, {d2l.api_cost(u, flagship.price):.6f} '
      f'USD from the listing')
```

该单元格打印回复的文本和响应中的几个数字，
响应同样是一个 JSON 对象。删节到我们用到的字段，它读作

```json
{"model": "deepseek/deepseek-v4.1-flash-1017",
 "provider": "Novita",
 "choices": [{"finish_reason": "stop",
              "message": {"role": "assistant",
                          "content": "Let's break it down ..."}}],
 "usage": {"prompt_tokens": 36, "completion_tokens": 118,
           "cost": 0.000084}}
```

回复位于一个名为 `choices` 的列表中，除非
请求用 `n` 要求更多，它只有一个条目。最重要的部分是 `usage`
块：36 个提示词词元、118 个补全词元，以及这个
路由器的额外补充，美元成本。客户端无法自己核对这些计数。
它看不到渲染后的提示词，对于闭源模型它连词元化器
也没有。有了开放模型发布的词元化器，我们可以数自己的
词，但我们仍然不知道服务器在它们周围写了什么。
因此 `usage` 块是处理过什么的唯一记录，也是
账单的依据，这里不到千分之一美分。

其他字段很快说完。`finish_reason` 字段说明生成为何
结束：`stop` 表示到达序列结束词元，`length` 表示
到达 `max_tokens`。`model` 字段给出服务该请求的模型，
路由器加上提供商。`system_fingerprint` 字段意在
标识服务配置，而在我们录音的每个响应中它返回为空。
答案 400 是正确的。

在 :numref:`sec_lm_scoring` 中我们让 Qwen3 在回答之前思考，在一个
我们可以读取和计数的 think 块中。许多托管模型以
相同方式*推理*，而服务把那段文本当作输出：
它把它作为补全词元计费，并计入 `max_tokens`。这设下一个陷阱。
Qwen3.8-27B 推理，除非被告知不要。在我们的 100 道测试题中，我们
把解法最长的那道发给它，预算 64
个词元，然后再发一次，关闭推理，预算 1,024。

```{.python .input #api-reasoning-trap}
%%tab pytorch
second = rec.hosted(SECOND, rec.cache('lm-api-probe-v2', 'second'),
                    share=0.05)
LONGEST = sorted(GSM_IDS, key=lambda i: -len(gsm_test.answer[i]))
hard = [{'role': 'user', 'content': gsm_test.question[LONGEST[0]]}]
trap = second.chat(hard, temperature=0, seed=0, max_tokens=64)  # thinks
u = trap.usage
print(f'content {trap.text!r}, finish {trap.finish_reason}, '
      f'{len(trap.reasoning or "")} characters of reasoning')
print(f'usage: {u["prompt_tokens"]} prompt, {u["completion_tokens"]} '
      f'completion, {u["reasoning_tokens"]} reasoning tokens')
assert trap.text == '' and trap.finish_reason == 'length'
assert u['reasoning_tokens'] == u['completion_tokens'] == 64
answer = second.chat(hard, temperature=0, seed=0, max_tokens=1024,
                     extra_body={'reasoning': {'enabled': False}})
u, last = answer.usage, answer.text.strip().splitlines()[-1]
print(f'thinking off: last line {last!r} (reference '
      f'{d2l.extract_answer(gsm_test.answer[LONGEST[0]])}), '
      f'{u["completion_tokens"]} completion tokens, finish '
      f'{answer.finish_reason}')
assert not u['reasoning_tokens']
assert answer.finish_reason == 'stop', 'thinking off did not finish either'
```

第一个回复是空的。所有 64 个补全词元都是推理词元，
预算在答案开始之前就用完了。响应确实返回
推理，258 个字符，在它自己的一个字段中，但没有答案。
一个以 `length` 结束、推理词元数与
补全词元数相同的空回复是这种失败的特征。关闭推理后，
模型写出 871 个词元并以正确答案结束。

该单元格打印那个回复的最后一行，而不是提取出的答案，
原因值得了解。回复用 `####` 表示它的 Markdown
标题，而 :numref:`sec_lm_scoring` 的提取器取
最后一个 `####` 之后的第一个数字，本会返回 96,000，一个数字
位于最后这样一个标题之下。提取器期待一种格式，而这个
请求没有向模型展示它。

本节的三个编号实验都在关闭推理的情况下运行，
使得每个分支以相同模式作答，我们付费的每个词元
都是我们能读的。它们每个都断言没有响应包含
推理。

会推理的服务通常还提供一个旋钮，在 OpenRouter 上是字段
`reasoning`，带 `effort` 为 `low`、`medium` 或 `high`。我们在
旗舰上试它，用我们 100 道题中解法最长的五道。
这十五个请求一起通过 `d2l.chat_batch` 发出，一个
:numref:`subsec_lm_api_client` 展示的辅助函数，而 `await` 这个词
放在它前面，等待所有它们都返回。

```{.python .input #api-effort}
%%tab pytorch
effort_api = rec.hosted(FLAGSHIP, rec.cache('lm-api-effort-v1', 'flagship'),
                        share=0.2)
EFFORTS = ('low', 'medium', 'high')
batch = [{'messages': [{'role': 'user', 'content': gsm_test.question[i]}],
          'temperature': 0, 'seed': 0, 'max_tokens': 16384,
          'extra_body': {'reasoning': {'effort': e}}}
         for e in EFFORTS for i in LONGEST[:5]]
results = await d2l.chat_batch(effort_api, batch, concurrency=15)
assert not any(isinstance(r, Exception) for r in results), results
effort = pd.DataFrame({
    'effort': [e for e in EFFORTS for _ in range(5)],
    'reasoning tokens': [r.usage['reasoning_tokens'] for r in results],
    'completion tokens': [r.usage['completion_tokens'] for r in results],
    'seconds': [r.t_total for r in results],
    'USD': [usd(effort_api, r) for r in results]})
medians = effort.groupby('effort', sort=False).median()
print('an anecdote: n = 5 problems per effort; medians')
print(medians.round({'reasoning tokens': 0, 'completion tokens': 0,
                     'seconds': 2, 'USD': 6}))
paired = effort['reasoning tokens'].to_numpy().reshape(3, 5)  # by problem
for e, t in zip(EFFORTS, paired):
    print(f'{e:6s} reasoning tokens per problem: {t.tolist()}')
for i, j in ((0, 1), (1, 2), (0, 2)):  # paired, problem by problem
    print(f'{EFFORTS[j]} above {EFFORTS[i]} on '
          f'{(paired[j] > paired[i]).sum()} of 5 problems')
```

这个旋钮是一个请求，模型自行决定如何对待它。在 `high`
旗舰在每五道题上花的推理词元都比另外两个设置
都多：中位数上多出约一半，
成本比 `low` 高出近 40%。`low` 和 `medium` 设置
无法区分。它们的中位数相差几个词元，
`low` 在五道题中的三道上比 `medium` 花得多。响应
在每个设置上字段相同，只有 `usage` 中的词元计数
显示旋钮做了什么。五道题充其量只是一则轶事，
该单元格不谈准确率。

### 端点及其字段

提供商、路由器和本地服务器都接受该协议。
服务器接受它的地址称为*端点*。路由器的
是 `https://openrouter.ai/api/v1`，它的*基础 URL*，客户端在它后面
追加一个路径：`/chat/completions` 用于请求，`/models` 用于列出端点
提供的模型。因此一个客户端类就能触达本节的每个模型，
要从一个端点移到另一个，它改变两个
字符串，即基础 URL 和模型名。

我们的本地端点是 `transformers serve`，即随
Transformers 库附带的服务器。我们以*连续批处理*启动它：
服务器不等待一个批完成，而在两个解码步骤之间
把新请求接纳进正在运行的批。它服务 Qwen3-4B，而不是
较早各节用过的较新 Qwen3.5 家族中的模型。Transformers 的
连续批处理对 Qwen3.5 与其注意力层混合的循环层
没有缓存（:numref:`sec_lm_hf_models`），而
服务器会一次一个请求地运行这样的模型。服务模型的程序
称为服务引擎，:numref:`chap_lm_serving`
在它们自身中论述它们。这里服务器只是一个用来
测量的对象。

有一个标志现在值得注意：`--cb-max-memory-percent 0.2` 给
服务器的键值缓存最多卡的空闲内存的五分之一。
不加限制服务器会占用大部分那块内存。五分之一让卡
留有余地，并且它有一个我们还会再遇到的后果。
服务器一次只能解码缓存有空间的那么多序列，所以这个
预算限制了实验 1 将测量的容量。

```{.python .input #api-local-start}
%%tab pytorch
NO_THINK_LOCAL = {'extra_body': {'chat_template_kwargs': {
    'enable_thinking': False}}}
STORY_LOCAL = [{'role': 'user', 'content': 'Write a long story.'}]
LOCAL_HTTP = None  # the local endpoint's HTTP client (None: real HTTP)
if LOCAL_LIVE:
    server = d2l.LocalChatServer([
        os.path.join(os.path.dirname(sys.executable), 'transformers'),
        'serve', LOCAL_MODEL, '--continuous-batching', '--dtype', 'bfloat16',
        '--model-timeout', '-1', '--cb-max-memory-percent', '0.2',
        '--host', '127.0.0.1', '--port', '{port}'])
    LOCAL_URL = server.start()
    warm = d2l.ChatAPI(LOCAL_URL, LOCAL_MODEL, mode='live',
                       default_params=NO_THINK_LOCAL)
    tic = time.monotonic()
    warm.chat([{'role': 'user', 'content': 'Hello'}], max_tokens=8)
    print(f'{LOCAL_URL}: ready after {server.load_time:.0f} s, warm-up '
          f'request {time.monotonic() - tic:.1f} s')
    r = warm.chat(STORY_LOCAL, max_tokens=256)  # one request alone
    print(f'{r.usage["completion_tokens"]} tokens in {r.t_total:.1f} s: '
          f'{r.usage["completion_tokens"] / r.t_total:.1f} tokens/s')
else:  # the request hash keeps the host only, so any port replays
    server, LOCAL_URL = None, 'http://127.0.0.1/v1'
    print(f'{LOCAL_URL}: replayed from the committed caches')

def local(cache, mode=LOCAL_MODE):
    """A client of the local server, thinking switched off."""
    return rec.add(d2l.ChatAPI(LOCAL_URL, LOCAL_MODEL, cache=cache, mode=mode,
                               http_client=LOCAL_HTTP,
                               default_params=NO_THINK_LOCAL))
```

在本页服务器不启动：它的响应像
其他所有响应一样被记录。

每个端点都接受一个请求，并不意味着每个端点都以
相同的方式处理它。我们让路由器尽其所能地拒绝：我们禁止
回退到其他提供商，并设置 `require_parameters`，使得一个请求
除非固定的提供商列出其中每个字段，否则失败。这仍然留下
那个列出某字段却忽略它的提供商。唯一的防御是
按其效果测试每个字段。

下一个单元格写出两条这样的*检测规则*。`seed` 字段
*生效*，如果两个带 seed 7 的请求返回相同文本，而第三个带
seed 8 的返回不同的文本。三个请求在端点接受温度的
任何地方以温度 1 采样，因为在温度 0
什么都不抽取，seed 无可固定。`stop=['5']` 字段
*生效*，如果一个计数从 1 数到 10 的请求返回 4 且没有 5。库中的
规则遵循相同模式。

```{.python .input #api-probe}
%%tab pytorch
STORY = [{'role': 'user', 'content':
          'Write a short paragraph about a lighthouse keeper.'}]
COUNT = [{'role': 'user', 'content':
          'Count from 1 to 10, separated by commas.'}]

def seed_honoured(a, b, c):  # STORY with seed 7 twice (replicas), then 8
    return a.text == b.text != c.text

def stop_honoured(a):  # COUNT with stop=['5']
    return '4' in a.text and '5' not in a.text

FIELDS_FILE = os.path.join(rec.folder('lm-api-fields-v2'),
                           'lm-api-fields.csv')
LOCAL_NAME = 'Qwen3-4B (local server)'
if API_MODE != 'replay':  # replay reads the committed table
    off, on = ({'reasoning': {'enabled': s}} for s in (False, True))
    local_off, local_on = ({'chat_template_kwargs': {'enable_thinking': s}}
                           for s in (False, True))
    closed = rec.hosted(CLOSED, os.path.join(D2L_API_LOG_DIR, 'scratch',
                                             'closed-probe.jsonl'),
                        share=0.05)
    endpoints = {  # client, body of every test, thinking on and off,
        # output budget, the id /v1/models should list
        'DeepSeek-V4.1-Flash (Novita)': (flagship, off, on, off, 64,
                                         FLAGSHIP),
        'Qwen3.8-27B (Parasail)': (second, off, on, off, 64, SECOND),
        'gpt-5-nano (OpenAI)': (closed, None, on, off, 2048,
                                CLOSED)}  # a closed model thinks by default
    if LOCAL_LIVE:
        endpoints[LOCAL_NAME] = (local(rec.cache('lm-api-probe-v2', 'local')),
                                 local_off, local_on, local_off, 64, LOCAL)
    await d2l.record_field_probe(
        FIELDS_FILE, endpoints, local_name=LOCAL_NAME, listing=LISTING,
        providers=PROVIDERS, story=STORY, count=COUNT,
        rules={'seed': seed_honoured, 'stop': stop_honoured})
```

裁决表每个端点一列，以其模型命名：
`flagship` 是 Novita 上的 DeepSeek-V4.1-Flash，`Qwen3.8-27B` 由
Parasail 服务，`gpt-5-nano` 由 OpenAI 服务，`local` 是我们自己的服务器。
三种裁决填满大多数单元格。*被拒绝*意味着一个错误状态，
*被忽略*意味着请求成功但规则未通过，*生效*意味着规则
成立。还有两种标记半个答案：*部分生效*，即端点做了
字段要求的一部分，*不一致*，即响应自相
矛盾。大多数行以它们发送的字段命名，
其余的我们边讲边解释。

```{.python .input #api-probe-table}
%%tab pytorch
SHORT = {'DeepSeek-V4.1-Flash (Novita)': 'flagship',
         'Qwen3.8-27B (Parasail)': 'Qwen3.8-27B',
         'gpt-5-nano (OpenAI)': 'gpt-5-nano', LOCAL_NAME: 'local'}
SENT = {'seed': ['seed'], 'n=2': ['n'],  # the OpenAI fields each test sends
        'logprobs, top 5': ['logprobs', 'top_logprobs'], "stop=['5']":
        ['stop'], 'response_format': ['response_format'],
        'max_completion_tokens=16': ['max_completion_tokens'],
        'stream usage': ['stream_options']}
fields = pd.read_csv(FIELDS_FILE).replace({'endpoint': SHORT})
table = fields.pivot(index='field', columns='endpoint', values='status')
table = table.loc[fields.field.unique(), fields.endpoint.unique()]
table['serve declares unused'] = [
    ('yes' if set(SENT[f]) <= UNUSED_CHAT_COMPLETION_FIELDS else 'no')
    if f in SENT else '' for f in table.index]
print(table.to_string())
batching = fields[(fields.endpoint == 'local') &
                  (fields.field == '4 concurrent requests')].iloc[0]
LOCAL_BATCHES = batching.status != 'serialized'
print(f'local server: {batching.status} ({batching.evidence})')
```

先读 `seed` 这一行。三个托管端点都列出 `seed`，
但没有一个对相同的 seed 返回相同的文本。该规则无法
判断提供商是丢弃了 seed 还是把它应用到从一次请求
到下一次不同的 logits 上，实验 3 将显示确实如此。对于一个客户端
两者没有区别。

该旗舰的提供商列出对数概率，却只为回复的一部分返回了它们。
没有端点为 `n=2` 返回两个选择。
`prompt log-probabilities` 这一行发送两个不在协议中
但有些服务器添加的字段，没有端点用一个提示词的
对数概率来回答它们。

现在向下读 `local` 这一列。我们自己的服务器是四者中最不听话的：
它遵守 seed 和思考开关，并且忽略
`stop`、`logprobs`、`response_format`、`n=2` 和词元上限。把
权重放在我们自己的卡上没有帮助，只要我们通过一个
别人写的服务器与它们对话。一个字段做什么由
作答的程序决定。

其余各行需要少些注意。`thinking switch` 这一行开关
推理的开与关，`stream usage` 要求一个流式回复以
它的 `usage` 块结束。`/v1/models` 这一行要求端点列出它的
模型。对本地服务器它读作*被忽略*，它从
Hugging Face 缓存中的分支构建列表，其中一个在固定提交
下载的模型，像我们这个，没有分支。服务器服务一个它
不列出的模型。最后一行一次发送四个请求。如果
其中最慢的用时不到单个请求的两倍，它读作*已批处理*，
如果端点以状态 429“请求过多”作答，它读作
*受速率限制*。三个端点把四个请求批处理。
Qwen3.8-27B 的提供商以 429 作答，客户端重试直到每个请求
都成功。

两列保存初读可以跳过的细节。闭源模型那一列中的三个拒绝
都来自路由器。它拒绝
`logprobs` 和 `stop`，因为这个模型的列表缺少这两个字段，
而我们设置了 `require_parameters`，并且它拒绝关闭
推理的开关，因为它把推理标记为对这个模型是强制的。
同一列中的*不一致*更奇怪。在 16 个补全词元的上限下，
`usage` 块报告的推理词元比补全词元还多。
我们关于推理词元计入补全词元的陈述
因此局限于我们实验的那些端点。

最后一列把本地服务器与它自己的源代码相比较，后者
保存一个服务器接受但不作用的请求字段列表。
服务器在除两行外的所有行中都与该列表一致。它忽略 `stop`，
不在列表上，并且它遵守 `stream usage`，尽管
`stream_options` 在列表上，因为它在每个流的最后一个分块都发送 `usage`，
无论是否请求。源代码中的声明是一个声明，
像列表中的一行。

像这样的一张表是某一天的快照，而且它很便宜。
两个开放权重的列合起来不到一美分。在任何依赖
某个字段的实验之前做一张。

## 一个测量客户端
:label:`subsec_lm_api_client`

### 记录、重放与成本

至今每个调用都通过一个类 `d2l.ChatAPI`。它的管线在
库中，而承载思想的方法在此展示。第一个思想是
记录。来自服务的响应无法重新计算，所以客户端把每一个
追加到一个文件并在发送任何东西之前先在那里查找。
查找键是请求的一个哈希，设计在于什么进入它。

任何能改变响应的字段都必须在哈希中：主机、
模型、消息、采样和格式字段，以及路由字段，
因为不同的提供商是不同的服务。如果缺少一个，
缓存会悄悄地对一个改变了的问题返回一个过时的答案。任何秘密都
不能在哈希中，这排除了带 API 密钥的请求头。该密钥
还有第二个理由不放进来：有了它，一个持有另一个密钥、或
根本没有密钥的读者，会错过每个条目。哈希也不保存任何
不改变响应的东西，比如流式的选择。

```{.python .input #api-request-hash}
%%tab pytorch
#@save
def request_hash(base_url, model, messages, params, replica=0):
    """sha256 of the canonical JSON (sorted keys, no whitespace, UTF-8) of
    what can change a response: the endpoint's hostname, the model, the
    messages, the merged parameters (None values dropped) without the
    transport fields stream, stream_options, timeout and extra_headers, and
    the client-side replica number."""
    from urllib.parse import urlsplit  # not in the d2l library preamble
    transport = ('stream', 'stream_options', 'timeout', 'extra_headers')
    params = d2l._chat_merge(params, {})  # drops None values at every level
    params = {k: v for k, v in params.items() if k not in transport}
    key = {'host': urlsplit(base_url).hostname, 'model': model,
           'messages': messages, 'params': params, 'replica': replica}
    blob = json.dumps(key, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=False)
    return hashlib.sha256(blob.encode('utf-8')).hexdigest()
```

键的一部分只在客户端，数字 `replica`。没有
它两个相同的请求会共享一个缓存条目，而我们很快
要对一个问题要二十个答案。下一个单元格中的五个变化里，
哪些应该改变哈希？

```{.python .input #api-hash-demo}
%%tab pytorch
url = 'https://openrouter.ai/api/v1'
model = 'deepseek/deepseek-v4.1-flash-1017'
messages = [{'role': 'user', 'content': 'What is 17 * 23?'}]
pin = {'only': ['novita'], 'allow_fallbacks': False,
       'require_parameters': True}
params = {'temperature': 0, 'seed': 0, 'max_tokens': 64,
          'extra_body': {'provider': pin}}
variants = {
    'request': (url, params, 0),
    'stream=True': (url, {**params, 'stream': True}, 0),
    'another API key': (url, {**params, 'extra_headers': {
        'Authorization': 'Bearer another-key'}}, 0),
    'replica=1': (url, params, 1),
    'seed=1': (url, {**params, 'seed': 1}, 0),
    'provider parasail': (url, {**params, 'extra_body': {
        'provider': {**pin, 'only': ['parasail']}}}, 0)}
for name, (u, p, replica) in variants.items():
    print(f'{name:18s}', request_hash(u, model, messages, p, replica)[:12])
```

流式和不同的 API 密钥使哈希不变。一个副本
数字、一个 seed 和一个提供商各自改变它。

客户端在三种模式之一中使用缓存。在 `replay` 模式下，一次未命中
抛出一个错误，所以一个回放的页面永远不能触及网络。
`record` 模式只发送缺失的，`live` 模式总是发送。一次回放
从服务返回一次记录的抽取。它使本页可重复，
但它不使服务确定，我们将看到。

第二个思想是成本是 `usage` 上的算术。一个提供商按
词元收取最多三种费率，以每百万词元的美元计：
$r_\textrm{in}$ 针对提示词词元，$r_\textrm{out}$ 针对补全词元，
以及针对仍在其*提示词缓存*中的前缀的提示词词元的更低费率
$r_\textrm{cache}$，该前缀来自较早的请求。一个含
$n_\textrm{in}$ 个提示词词元、其中 $n_\textrm{cache}$ 个被缓存，以及
$n_\textrm{out}$ 个补全词元的响应成本为

$$
\frac{(n_\textrm{in} - n_\textrm{cache})\, r_\textrm{in}
+ n_\textrm{cache}\, r_\textrm{cache}
+ n_\textrm{out}\, r_\textrm{out}}{10^6}
$$
:eqlabel:`eq_lm_api_cost`

美元。推理词元不需要它们自己的项，因为它们是
$n_\textrm{out}$ 的一部分。对于本节的第一个响应，含 36 个提示词
词元、无一个被缓存，以及 118 个补全词元，Novita 的费率
0.165 和 0.66 美元每百万词元给出 0.000084 美元，即
路由器计费的数额。

```{.python .input #api-price}
%%tab pytorch
#@save
PricePoint = collections.namedtuple(  # USD per `per` tokens
    'PricePoint', ['input', 'output', 'cached_input', 'per'],
    defaults=(None, 1_000_000))

#@save
def api_cost(usage, price):
    """Cost in USD of one response, ((p - c) input + c cached_input +
    o output) / per, with p prompt, c cached and o completion tokens from
    usage (reasoning tokens are inside o). cached_input None means no
    discount; missing cached tokens count as 0; missing prompt or
    completion tokens raise ValueError."""
    p, o = usage.get('prompt_tokens'), usage.get('completion_tokens')
    if p is None or o is None:
        raise ValueError(f'usage lacks prompt or completion tokens: {usage}')
    c = usage.get('cached_tokens') or 0
    cached = price.input if price.cached_input is None else price.cached_input
    return ((p - c) * price.input + c * cached + o * price.output) / price.per
```

整数更容易手工核对。同样的费率下，一个含
1,000 个提示词词元和 300 个补全词元的响应应当成本
$0.000165 + 0.000198 = 0.000363$ 美元。下一个单元格核对这一点。然后它
问列表第二家提供商 DeepSeek 自己对
同一模型在某个星期四的 02:00 和 12:00 UTC 收取多少。

```{.python .input #api-cost-example}
%%tab pytorch
novita = d2l.price_from_listing(LISTING, FLAGSHIP, 'novita')
print(f'Novita, USD per million tokens: {novita.input} in, {novita.output} '
      f'out, {novita.cached_input} cached in')
usage = {'prompt_tokens': 1000, 'completion_tokens': 300}
cost = d2l.api_cost(usage, novita)
assert abs(cost - (1000 * novita.input + 300 * novita.output) / 1e6) < 1e-15
print(f'1,000 prompt and 300 completion tokens: {cost:.6f} USD')
assert f'{cost:.6f}' == '0.000363', 'the text quotes 0.000363 USD: update it'
for hour in (2, 12):  # a Thursday, inside and outside a peak window
    when = datetime.datetime(2026, 11, 12, hour, tzinfo=datetime.timezone.utc)
    price = d2l.price_from_listing(LISTING, FLAGSHIP, 'deepseek', when=when)
    print(f'DeepSeek at {when:%a %H:%M} UTC: {price.input:.3f} in, '
          f'{price.output:.3f} out')
```

凌晨两点 UTC，DeepSeek 自己的端点列出其中午
价格的两倍。那个小时在北京是早上十点，而列表
对一个中国工作日的工作时间把价格翻倍。一个成本因此需要
请求的小时以及日期。

由于一个请求的成本可以在发送之前被限定，客户端
也强制执行一个预算。在每个实时调用之前它预留最坏情况，
每字节请求一个提示词词元加上 `max_tokens` 个补全
词元，并且当预留会越过上限时它拒绝发送。

### 重试与全抖动退避

服务以本地模型不会的方式失败。连接断开，
请求超时，一个繁忙的提供商以状态 429 作答，
有时带一个 `Retry-After` 请求头说明要等多久。客户端
应该重试这些失败，但不重试畸形请求或坏密钥（
状态 400 和 401），那些会永远失败。它应该等多久？

标准答案是*指数退避*：在失败的第 $a$ 次尝试之后，
从 0 计数，等待时间 $d_a = \min(d_{\max}, b\,2^a)$，
基数为 $b$，上限为 $d_{\max}$。每次失败把等待翻倍。但考虑
许多在同一时刻失败的客户端。如果每个都等 $d_a$，
它们一起返回并再次一起失败。*全抖动*
:cite:`Brooker.2015` 打破平局：每个客户端休眠一个
从 $[0, d_a]$ 均匀抽取的时间。

```{.python .input #api-backoff}
%%tab pytorch
#@save
def backoff_delay(attempt, base=1.0, cap=60.0, rng=None, retry_after=None):
    """Full-jitter sleep after failed attempt `attempt` (0, 1, ...): uniform
    on [0, min(cap, base 2^attempt)], and at least the server's
    Retry-After."""
    rng = rng or random
    return max(retry_after or 0, rng.uniform(0, min(cap, base * 2**attempt)))
```

从 $[0, d_a]$ 的均匀抽取的均值为 $d_a/2$。假设每次尝试
独立地以概率 $p$ 失败。这是计算的
大胆假设，因为一个刚刚拒绝了请求的提供商大概率
也会拒绝下一个，而我们很快放弃它。客户端在第 $a$ 次尝试之后休眠，
仅当第 $0, \ldots, a$ 次尝试都失败，这有
概率 $p^{a+1}$。在最多 $K$ 次重试时，期望总休眠
因此为

$$
\mathbb{E}[S] = \sum_{a=0}^{K-1} p^{a+1}\, \frac{d_a}{2}.
$$
:eqlabel:`eq_lm_backoff_wait`

取 $b = 1$ s 和 $d_{\max} = 60$ s。一个连续失败六次的客户端
平均休眠 $(1 + 2 + 4 + 8 + 16 + 32)/2 = 31.5$ s，相对
无抖动的 63 s。在 $p = 0.3$ 和 $K = 6$ 时各项为
$0.15, 0.09, 0.054, \ldots$，每一项是前一项的 0.6 倍，它们之和为
0.3575 s。换句话说：即使十次尝试中有三次失败，重试平均
每个请求多花约三分之一秒。只要失败是
例外，退避就很便宜。

方法 `achat` 把各部分按顺序排好：先查缓存，再
预留成本，然后重试循环。它是一个 `async` 函数，
本书中的第一个。Python 在每个 `await` 处暂停这样的函数，这里是在它
休眠或等待网络时，同时运行其他待定的调用，
全在一个线程中。这就是单个 notebook 单元格如何让
数十个请求在飞。一个调用者在调用前写 `await`
以等待它的结果，而一个 notebook 单元格可以直接这样做。

```{.python .input #api-achat}
%%tab pytorch
@d2l.add_to_class(d2l.ChatAPI)  #@save
async def achat(self, messages, *, replica=0, stream=False, **params):
    """One chat completion as a d2l.ChatResult. The cache answers first when
    the mode allows; a live call reserves its worst-case cost, retries
    connection errors, timeouts, 408, 429 and 5xx responses and error
    events inside a stream with full-jitter backoff (Retry-After as a
    floor), and raises at once on any other status."""
    import asyncio  # not in the d2l library preamble
    params = d2l._chat_merge(self.default_params, params)
    h = d2l.request_hash(self.base_url, self.model, messages, params, replica)
    self._stats['calls'] += 1
    hit = self._lookup(h, messages)  # raises ReplayMiss in replay mode
    if hit is not None:
        return hit
    reserved = self._reserve(messages, params)  # raises CostCapExceeded
    t_send, n_retries, n_429 = time.monotonic(), 0, 0
    created = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    try:
        for attempt in range(self.max_retries + 1):
            try:
                out = await self._send(messages, params, stream, h, replica,
                                       attempt)
                break
            except Exception as e:
                retry, status, retry_after = self._retry_info(e)
                n_429 += status == 429
                if not retry or attempt == self.max_retries:
                    e.n_retries, e.n_429 = n_retries, n_429
                    raise
                n_retries += 1
                await asyncio.sleep(d2l.backoff_delay(
                    attempt, self.backoff_base, self.backoff_cap, self.rng,
                    retry_after))
    except BaseException:
        self._settle(reserved, 0.0)
        raise
    return self._record(h, messages, params, replica, out, t_send, created,
                        n_retries, n_429, reserved)
```

该循环把 `Retry-After` 请求头当作抖动休眠之下的一个下限，
并且它自己计数每个 429。这需要一个预防。客户端
通过 OpenAI Python 包发送它的请求，后者默认
自己重试两次，会对我们隐瞒那些失败，所以它的重试
被关闭。

函数 `chat_batch` 发送一个请求列表，限制有多少个
在飞，并按请求的顺序返回结果。它的
几行就是三个实验的全部机制。信号量持有
`concurrency` 个许可。一个请求在发送之前取一个，在它的响应
到达时归还，那一刻下一个请求
开始。对 `asyncio.gather` 的调用启动所有请求并等待直到
最后一个返回。

```{.python .input #api-chat-batch}
%%tab pytorch
#@save
async def chat_batch(api, requests, *, concurrency=8):
    """Send requests (dicts with 'messages', optionally 'replica' and request
    parameters) through api with at most `concurrency` in flight; results
    come in input order, a failed request as its exception. A replay miss
    or a capped call is not a result: once every request has finished (the
    paid ones are cached), the first d2l.ReplayMiss or d2l.CostCapExceeded
    is raised, with the whole list as its `results` attribute."""
    import asyncio  # not in the d2l library preamble
    semaphore = asyncio.Semaphore(concurrency)
    async def one(request):
        async with semaphore:
            try:
                request = dict(request)
                return await api.achat(request.pop('messages'), **request)
            except Exception as e:
                return e
    results = await asyncio.gather(*(one(r) for r in requests))
    for r in results:
        if isinstance(r, (d2l.ReplayMiss, d2l.CostCapExceeded)):
            r.results = results
            raise r
    return results
```

我们在 `d2l.FakeChatServer` 上测试重试循环，一个 notebook
进程内、在固定服务时间之后作答、一次给定数量请求
的替身。这里脚本安排它先以 429 作答两次然后
成功，然后以 401 作答。

```{.python .input #api-retry-mock}
%%tab pytorch
hello = [{'role': 'user', 'content': 'Hello'}]
fake = d2l.FakeChatServer(0.01, 1, script=[429, 429, 200])
api = d2l.ChatAPI('http://fake.local/v1', 'fake-model', mode='live',
                  http_client=fake.transport())
r = api.chat(hello, max_tokens=8)
print(f'attempts {fake.n_requests}, 429s {r.n_429}, retries {r.n_retries}')
assert (fake.n_requests, r.n_429, r.n_retries) == (3, 2, 2)
fake = d2l.FakeChatServer(0.01, 1, script=[401])
api = d2l.ChatAPI('http://fake.local/v1', 'fake-model', mode='live',
                  http_client=fake.transport())
try:
    api.chat(hello, max_tokens=8)
except Exception as e:
    error = e
else:
    raise AssertionError('the 401 was not raised')
print(f'{type(error).__name__} after {fake.n_requests} attempt')
assert getattr(error, 'status_code', None) == 401 and fake.n_requests == 1
```

第一个请求需要三次尝试，客户端数了两个 429。
第二个在一次尝试后抛出它的错误。接下来我们用 200,000 个模拟客户端
核对 :eqref:`eq_lm_backoff_wait`。

```{.python .input #api-backoff-check}
%%tab pytorch
p, K, rng = 0.3, 6, random.Random(0)
def total_sleep():
    sleep = 0.0
    for a in range(K):
        if rng.random() >= p:
            break
        sleep += d2l.backoff_delay(a, 1.0, 60.0, rng)
    return sleep
draws = np.array([total_sleep() for _ in range(200_000)])
formula = sum(p**(a + 1) * min(60, 2**a) / 2 for a in range(K))
print(f'E[S] = {formula:.4f} s; simulated {draws.mean():.4f} '
      f'+- {3 * draws.std() / np.sqrt(len(draws)):.4f} s (3 sigma)')
```

模拟与公式一致。抖动使平均休眠减半，这
受欢迎，但这不是它存在的原因。原因只在许多
客户端一起失败时才显现。它们的失败那时绝非
独立，所以我们放下公式来模拟。在最后的模拟中 64 个客户端在
同一时刻发送，发给一个在任何一秒的窗口中接纳十个请求
并拒绝其余的服务器，一次用固定等待 $d_a$，一次用
全抖动。

```{.python .input #api-retry-storm}
%%tab pytorch
def retry_storm(n=64, rate=10, jitter=True, seed=0):
    """Simulated time: n clients send at t = 0 to a server that admits at
    most `rate` requests in any one-second window and rejects the rest; a
    rejected client sleeps and retries. Returns attempts and finish time."""
    rng, admitted = random.Random(seed), collections.deque()
    events, attempts, t_done = [(0.0, i, 0) for i in range(n)], 0, 0.0
    while events:
        t, i, a = heapq.heappop(events)
        attempts += 1
        while admitted and admitted[0] <= t - 1:
            admitted.popleft()
        if len(admitted) < rate:
            admitted.append(t)
            t_done = max(t_done, t)
        else:
            d = d2l.backoff_delay(a, rng=rng) if jitter else min(60, 2**a)
            heapq.heappush(events, (t + d, i, a + 1))
    return attempts, t_done

storms = {jitter: np.array([retry_storm(jitter=jitter, seed=k)
                            for k in range(200)]) for jitter in (False, True)}
print('over 200 seeds: median (min to max)')
for jitter, name in ((False, 'no jitter:  '), (True, 'full jitter:')):
    (a_lo, t_lo), (a_mid, t_mid), (a_hi, t_hi) = np.percentile(
        storms[jitter], [0, 50, 100], axis=0)
    print(f'{name} all done at {t_mid:.1f} s ({t_lo:.1f} to {t_hi:.1f}), '
          f'{a_mid:.0f} attempts ({a_lo:.0f} to {a_hi:.0f})')
fewer = (storms[True][:, 0] < storms[False][:, 0]).sum()
print(f'full jitter makes fewer attempts on {fewer} of 200 seeds')
```

没有抖动，客户端锁步返回。每一波放过十个，
最后四个在 63 s 之后完成，即上面六个等待之和。
有全抖动所有客户端在中位数的运行中约 15 s 后完成，
在 200 个最慢的中约半分钟后。
尝试次数几乎没有差别：抖动在几乎每个
种子上省下 238 中的约十个。抖动改变的是重试何时到达：
分散在区间上，它们找到同步的客户端留空的窗口。

## 并发与吞吐量
:label:`subsec_lm_api_concurrency`

### 闭环的 Little 定律

一个客户端应该让多少个请求在飞？一次一个浪费了
一个批处理的服务器，一千个一起发出会被一串
429 作答。答案依据一个 1961 年的结果。*Little 定律*
:cite:`Little.1961` 关联任何稳态系统的三个平均量：
系统内的请求数 $L$，请求
通过的速率 $X$，以及一个请求在系统内花的时间 $W$。它说

$$L = X W.$$

一家商店每分钟服务两个顾客，每个停留
五分钟，平均持有十个顾客。该定律对请求
如何到达或每个请求需要多久不做任何假设。

我们的客户端运行一个*闭环*：它让 $c$ 个请求在飞，并在一个返回的
那一刻发送一个新的，这就是 `chat_batch` 用
`concurrency=c` 所做的。那么 $L = c$ 不是测量而是设定，而该定律把
我们确实测量的两个量联系起来，即吞吐量 $X$，
每秒请求数，以及延迟 $W$，秒：$XW = c$。一个服务器有
两种状态。轻载时，它以其空载延迟
$W_0$ 作答每个请求，使得 $X = c/W_0$ 与 $c$ 成正比增长。但服务器还有
容量 $X_{\max}$，一旦吞吐量达到它，该定律
不给延迟选择：$W = c/X_{\max}$。合起来，

$$
X(c) = \min\left(\frac{c}{W_0},\, X_{\max}\right), \qquad
W(c) = \max\left(W_0,\, \frac{c}{X_{\max}}\right).
$$
:eqlabel:`eq_lm_littles_law`

两种状态在*拐点* $c^* = X_{\max} W_0$ 相遇。在拐点之下，
更多并发带来更多吞吐量而延迟不变。越过它，
更多并发只带来更多延迟。在 $W_0 = 2$ s 和 $X_{\max} = 8$
每秒请求时拐点在 $c^* = 16$。一个让 32 个
请求在飞的客户端每秒收到相同的 8 个答案，每个
等待 4 s。

为测量 $X$ 和 $W$ 我们避开一次运行的两端，那里所有 $c$ 个
请求一起开始、循环排空。函数
`closed_loop_stats` 只用*稳态窗口*，从第 $c$ 个到
$N$ 个完成中的第 $(N - c)$ 个。对于流式回复它还报告
*首词元时间*，即从发送请求到收到
回复的第一个词元之间的延迟。

另外两个数字核对测量而非服务器。初读可以
信任它们，因为两者在我们所有运行中都接近 1。
第一个 `little` 是比值 $XW/c$。我们设 $L = c$ 而该定律总是
成立，所以只有我们测量的方式能让这个比值偏离 1。
窗口可能太短而不稳。或者延迟变化如此之大，
完全在窗口内的请求，即 $W$ 取平均的那些，是
短的那些，比值降到 1 以下。第二个数字 `sustained`
是在飞的平均请求数除以 $c$。它在循环的
空槽时降到 1 以下，因为一个请求失败或客户端
慢于发送下一个。核对两者都接近 1，然后读 $X$ 和
$W$。

```{.python .input #api-closed-loop}
%%tab pytorch
#@save
def closed_loop_stats(results, c):
    """Throughput and latency of a closed loop that kept c requests in
    flight; exceptions count as n_failed. The steady window runs from the
    c-th to the (N - c)-th of the N completions. X is the completions per
    second inside it (X_tokens their completion tokens), W the mean latency
    and ttft_mean the mean time to first token of the requests wholly inside
    it, and Lbar the mean number in flight; little = X W / c, sustained =
    Lbar / c. ttft_p50 and ttft_p90 are over all N."""
    d2l.check_closed_loop(results, c)  # one loop of c, from one run
    ok = [r for r in results if not isinstance(r, BaseException)]
    N = len(ok)
    if N <= 2 * c:
        raise ValueError(f'{N} results at c = {c}; need more than 2c')
    s = np.array([r.t_send for r in ok])
    f = s + np.array([r.t_total for r in ok])
    t_a, t_b = np.sort(f)[[c - 1, N - c - 1]]
    window = t_b - t_a
    if window <= 0:
        raise ValueError('the steady window is empty')
    done = (f > t_a) & (f <= t_b)  # completions inside the window
    inside = (s >= t_a) & (f <= t_b)  # requests wholly inside it
    tokens = [r.usage.get('completion_tokens') for r, d in zip(ok, done) if d]
    X = done.sum() / window
    W = (f - s)[inside].mean() if inside.any() else float('nan')
    Lbar = np.clip(np.minimum(f, t_b) - np.maximum(s, t_a), 0, None).sum()
    # the first token: the first content when the reasoning is only
    # whitespace (the empty think block of a server with thinking off)
    firsts = [r.t_first if (r.reasoning or '').strip() or (
        r.t_first_content is None) else r.t_first_content for r in ok]
    ttft = [None if t is None else t - r.t_send for r, t in zip(ok, firsts)]
    known = [t for t in ttft if t is not None]
    p50, p90 = (map(float, np.percentile(known, [50, 90])) if known
                else (None, None))
    steady = [t for t, i in zip(ttft, inside) if i and t is not None]
    X_tokens = None if None in tokens else float(sum(tokens) / window)
    return {'X': float(X), 'X_tokens': X_tokens,
            'W': float(W), 'Lbar': float(Lbar / window),
            'little': float(X * W / c), 'sustained': float(Lbar / window / c),
            'ttft_p50': p50, 'ttft_p90': p90,
            'ttft_mean': float(np.mean(steady)) if steady else None,
            'n_429': sum(getattr(r, 'n_429', 0) or 0 for r in results),
            'n_retries': sum(getattr(r, 'n_retries', 0) or 0 for r in results),
            'n_failed': len(results) - N, 'window': float(window),
            'n_window': int(done.sum())}
```

我们首先把仪器对准一个答案已知的服务器。假的
服务器每个请求用 0.1 s，一次服务 8 个，所以 $X_{\max} = 80$
每秒请求而 $c^* = 8$。在 8 个请求在飞之下吞吐量
应当约为每秒 $10c$。在 16 和 32 时它应当停在 80，而
延迟翻倍到 0.2 s，再到 0.4 s。

```{.python .input #api-littles-fake}
%%tab pytorch
service_time, capacity = 0.1, 8  # X_max = 80 requests per second
api = d2l.ChatAPI('http://fake.local/v1', 'fake-model', mode='live',
                  http_client=d2l.FakeChatServer(service_time,
                                                 capacity).transport())
rows = []
gc.collect()
gc.freeze()  # no collector pauses inside the timed requests
for c in (1, 2, 4, 8, 16, 32):
    batch = [{'messages': [{'role': 'user', 'content': f'question {i}'}],
              'max_tokens': 16} for i in range(8 * c)]
    stats_c = closed_loop_stats(await chat_batch(api, batch,
                                                 concurrency=c), c)
    rows.append({'c': c, 'X': stats_c['X'], 'W': stats_c['W'],
                 'little': stats_c['little'],
                 'sustained': stats_c['sustained']})
table = pd.DataFrame(rows)
W_0 = table['W'][0]  # as the client sees it: service time plus its own work
table['formula X'] = np.minimum(table['c'] / W_0, capacity / service_time)
gc.unfreeze()
assert (abs(table['X'] / table['formula X'] - 1) < 0.05).all(), table
assert (abs(table[['little', 'sustained']] - 1) < 0.02).all().all(), table
table.round(3)
```

测得的吞吐量在每个水平都遵循 :eqref:`eq_lm_littles_law`，
两个比值都在 1 的 2% 以内，单元格断言如此。
仪器有效。

### 本地服务器的拐点

实验 1 在我们自己的服务器上对 Qwen3-4B 运行闭环，那里
一定存在一个拐点，而请求不花钱。每个请求问一道 GSM8K
训练题，流式返回回复，并在 64 个词元后停止。我们扫描
$c$ 从 1 到 128 以二的幂，每水平 $8c$ 个请求，两次，
并打乱顺序，使得服务器的漂移不能伪装成
$c$ 的效果。一个辅助单元格定义循环的一个水平和打印的表。

```{.python .input #api-sweep-helpers}
%%tab pytorch
async def closed_loop(api, c, first, **params):
    """One level of a closed loop: 8c distinct GSM8K train questions from
    index `first` on, c in flight; closed_loop_stats of the results."""
    batch = [{'messages': [{'role': 'user', 'content': q}], **params}
             for q in gsm_train.question.iloc[first:first + 8 * c]]
    results = await chat_batch(api, batch, concurrency=c)
    failed = [r for r in results if isinstance(r, Exception)]
    assert not failed, (  # a failure is not cached: replay would miss it
        f'c = {c}: {len(failed)} failed, first {failed[0]!r:.100}; delete '
        f'{api.cache_path} and record the arm again')
    assert not any(d2l.chat_thinks(r) for r in results), f'c = {c}: thinking'
    return {'c': c, **closed_loop_stats(results, c)}

def check_little(table, little, sustained):
    for _, row in table.iterrows():
        assert abs(row.little - 1) < little and abs(row.sustained - 1) < (
            sustained), (f'c = {row.c}: little {row.little:.3f}, sustained '
                         f'{row.sustained:.3f}, {row.n_retries} retries, '
                         f'{row.n_window} completions in the window')

def show(table):
    """Print a sweep: X in requests/s, X_tokens in tokens/s, times in s, and
    'in decode' = X (W - ttft_mean), Little's law for the decode stage."""
    table = table.assign(decode=table.X * (table.W - table.ttft_mean))
    columns = [k for k in ('pass', 'c', 'X', 'X_tokens', 'W', 'ttft_p50',
                           'ttft_p90', 'decode', 'little', 'sustained')
               if k in table]
    counts = ['n_429', 'n_retries', 'n_failed']
    if table[counts].to_numpy().any():
        columns += counts
    print(table[columns].rename(columns={'decode': 'in decode'}).to_string(
        index=False, formatters={'X': '{:.2f}'.format,
                                 'X_tokens': '{:.0f}'.format,
                                 'in decode': '{:.1f}'.format},
        float_format='{:.3f}'.format))
    if not table[counts].to_numpy().any():
        print('no 429s, retries or failed requests at any level')
```

除 $X$ 和 $W$ 外，表还给出每秒补全词元的
吞吐量（`X_tokens`）以及首词元时间的中位数和 90 百分位。
`in decode` 这一列第二次应用 Little 定律，应用于
服务器的一部分。一个请求先等待它的第一个词元，然后
解码。请求以速率 $X$ 进入解码阶段，并停留
在其中 $W$ 减去首词元时间，所以两者之积是
同时正在解码的请求的平均数。表很大。一次读一遍：
沿水平追 `X_tokens`，然后 `W`，然后
`ttft_p50`、`ttft_p90` 和 `in decode` 三列。

```{.python .input #api-sweep-local}
%%tab pytorch
# 64 tokens keep the recording near its 30-minute target
SWEEP = {'max_tokens': 64, 'temperature': 0, 'stream': True}
LEVELS = [1, 2, 4, 8, 16, 32, 64, 128] if LOCAL_BATCHES else [1, 2, 4, 8]
sweep_api = local(rec.cache('lm-api-sweep-v1', 'local'))
rng, order = random.Random(0), []
for p in (1, 2):
    levels = list(LEVELS)
    rng.shuffle(levels)
    order += [(p, c) for c in levels]
first, rows = 4, []  # train items 4, 5, ... in execution order
for p, c in order:
    rows.append({'pass': p, **await closed_loop(sweep_api, c, first,
                                                 **SWEEP)})
    first += 8 * c
sweep = pd.DataFrame(rows).sort_values(['pass', 'c'], ignore_index=True)
check_little(sweep, 0.05, 0.03)
show(sweep)
```

单独一个请求用 2.7 s 取得它的 64 个词元，即每秒 24 个词元。
在 16 个请求在飞之下，每次翻倍 $c$ 吞吐量几乎翻倍，
而延迟缓慢上升到约 3.1 s。在 32 和
64 之间曲线弯曲。在 128 时服务器交付不超过在 64 时的，约 12 个
请求或每秒 750 到 800 个词元，延迟为两倍。两次
遍历结果非常接近，两个核对比值都在 1 的几个百分点以内。
`little` 这个比值在 $c = 128$ 时降到最低于 1，那里
完全在窗口内的请求是较快的那些。

`ttft_p50`、`ttft_p90` 和 `in decode` 三列显示在
服务器内部发生了什么。在 $c = 32$ 时约 28 个请求同时在解码，
十个里有九个在约半秒内收到第一个词元：服务器
接纳每个到达的请求。在 64 时约 46 个在解码，最慢的
十分之一请求为第一个词元等待超过 3.5 s。在 128 时没有更多
在解码的比在 64 时多，而现在中位数请求在
回复开始之前等待近 8 s。服务器把约 45 条序列接纳进它的批，
其余排队。

这是一个接纳的限制，属于我们启动它的服务器，
而非 GPU。按 Transformers 源代码中的尺寸规则，我们卡的
空闲内存的五分之一变成不足 50 个 256 词元的块的缓存，
而我们每个短请求占用一个块。GPU 自身
本可以容纳更多。把 `in decode` 除以 $X$ 给出一个
序列花在解码上的时间：64 个请求在飞时它在约
3.7 s 内收到它的 64 个词元，对比单独时的 2.6 s。46 的批
让每条序列慢不到一半，所以当缓存满时批处理
并未停止帮忙。

要拟合 :eqref:`eq_lm_littles_law` 的两个参数。对每次
遍历我们把 $W_0$ 取为在 $c = 1$ 时的延迟，把 $X_{\max}$ 取为观察到的最大
吞吐量。作为一个不依赖该模型的核对，我们还
计算*效率* $E(c) = X W_0 / c$，即水平 $c$ 达到的线性
加速的那一份。我们说一个水平在 $E$
从该水平起保持低于 0.7 时是拐点之外，只有当两次遍历
把它置于同一水平时我们才声称一个拐点。阈值是一种约定。在
:eqref:`eq_lm_littles_law` 的模型中效率是 $\min(1, c^*/c)$，所以一个值
低于 0.7 意味着一个超过拐点 1.4 倍的水平。

```{.python .input #api-sweep-fit}
%%tab pytorch
def fit(table):
    """W_0, X_max, c* and the knee: the smallest level from which on the
    efficiency X W_0 / c stays below 0.7."""
    table = table.sort_values('c')
    W_0, X_max = table.W[table.c == 1].median(), table.X.max()
    E = (table.X * W_0 / table.c).to_numpy()
    knee = next((c for i, c in enumerate(table.c) if (E[i:] < 0.7).all()),
                None)
    return W_0, X_max, X_max * W_0, knee

knees = []
for p, table in sweep.groupby('pass'):
    W_0, X_max, c_star, knee = fit(table)
    knees.append(knee)
    print(f'pass {p}: W_0 {W_0:.2f} s, X_max {X_max:.1f} requests/s, '
          f'c* {c_star:.1f}, efficiency below 0.7 from c = {knee}')
both = knees[0] is not None and knees[0] == knees[1]
print('knee in both passes:', 'yes' if both else 'no')
assert both, "no knee common to both passes: set the server's batch cap"
W_0, X_max, _, _ = fit(sweep)  # pooled, for the fitted curves
tokens = (sweep.X_tokens / sweep.X).mean()  # completion tokens per request
grid = np.geomspace(1, max(LEVELS), 100)
passes = [sweep[sweep['pass'] == p] for p in (1, 2)]
fig, axes = d2l.plt.subplots(1, 2, figsize=(7.4, 2.6),
                             gridspec_kw={'wspace': 0.4})
d2l.plot([t.c.to_numpy() for t in passes] + [grid],
         [t.X_tokens.to_numpy() for t in passes] +
         [np.minimum(grid / W_0, X_max) * tokens], 'requests in flight c',
         'completion tokens/s', legend=['pass 1', 'pass 2', 'fit'],
         xscale='log', fmts=('o', 's', '-'), axes=axes[0])
d2l.plot([t.c.to_numpy() for t in passes] + [grid],
         [t.W.to_numpy() for t in passes] + [np.maximum(W_0, grid / X_max)],
         'requests in flight c', 'mean latency W (s)',
         legend=['pass 1', 'pass 2', 'fit'], xscale='log',
         fmts=('o', 's', '-'), axes=axes[1])
```

两次遍历都给出 $W_0 \approx 2.7$ s 和 $X_{\max} \approx 12.4$ 每秒
请求，所以 :eqref:`eq_lm_littles_law` 的两条直线在
$c^* \approx 33$ 相遇。效率规则命名 $c = 64$，两次遍历都是。
两个陈述一致：角落就在 32 之上，64 是我们网格中
第一个明显在它之外的水平。

但服务器不是一次解码 45 条序列吗？确实如此，而 33 和 45
是一个容量，用两个不同的时间计算。该模型假设
一个满批中的请求与单独一个请求一样快。不是：
满批中的一条序列解码约 3.7 s，而每秒 12.4 个请求
乘以 3.7 s 给出表中的 46 条序列，而 12.4 乘以
空载的 2.7 s 给出 33。延迟在缓存
满之前就开始增长。

图显示两次遍历与拟合的曲线，左边每秒词元的
吞吐量，右边平均延迟。拟合在两端都好，
在中间太尖：在 $c = 32$ 时服务器
交付约 550 个词元每秒，而模型承诺超过 750。
真实服务器把角落磨圆。

这个服务器的客户应该做什么？把 $c$ 从 32 提到 64 仍
给吞吐量增加超过 40%，而平均延迟从约
3.6 s 增长到 5.2 s。超过 64 除了等待什么也得不到。一个想要
吞吐量的客户端让约 64 个请求在飞，而一个想要短等待的
停在 32 附近。

托管的提供商也有拐点吗？当然，但一个客户端不会
找到它。我们对该旗舰运行同一循环的三个水平。

```{.python .input #api-sweep-hosted}
%%tab pytorch
contrast = rec.hosted(FLAGSHIP, rec.cache('lm-api-sweep-v1', 'flagship'),
                      share=0.1, reasoning={'enabled': False})
first, rows = 4084, []  # train items after the local sweep's
for c in (1, 8, 32):
    rows.append(await closed_loop(contrast, c, first, **SWEEP))
    first += 8 * c
hosted_sweep = pd.DataFrame(rows)
check_little(hosted_sweep, 0.10, 0.05)
X_c = hosted_sweep.set_index('c').X
print(f'X(32) / X(1) = {X_c[32] / X_c[1]:.1f}')
show(hosted_sweep)
```

在 32 个请求在飞时吞吐量约是在 1 时的 30 倍，
延迟停在约 1.4 s，没有水平抽到 429。核对比值
`little` 在两个较高水平降到约 0.95。托管延迟变化
比本地的更大，所以完全在窗口内的请求是
较短的那些，我们描述的效果。我们远低于这家提供商的
拐点，所以每秒 21 个请求是它容量的一个下界，
没有更多。1.4 s 中的大部分是等待第一个词元，约 1 s，
这就是为什么首词元时间应当与整个响应的延迟
分开报告。对任何为流计时的人再提一个告诫：分块
不是词元。一个提供商可能把几个词元打包进一个分块，所以一个
词元率必须来自 `usage`。

## 准确率、成本与可复现性
:label:`subsec_lm_api_repro`

### GSM8K 上的托管与本地模型

实验 2 问一个这些服务的用户面临的问题：
哪个模型，什么价格？我们取 :numref:`sec_lm_scoring` 的 100 道 GSM8K 测试题
并向每个模型发送相同的请求。它以四个解题示例开头，
作为交替的用户和助手轮次，由
:numref:`sec_lm_prompting` 的 `d2l.fewshot_prompt` 构建，然后是
问题。我们以温度 0、seed 0、最多 512 个词元，
推理关闭来解码。

每个示例以 `#### answer` 形式的一行结束，即
`d2l.extract_answer` 首先寻找的格式。当一个回复没有这样的行时，
提取器退而取其中的最后一个数字。一个模型，发送 100 个
请求一次，是实验的一个*分支*。提示词、解码
设置和提取器对每个分支都相同。不同的是
模型，这包括它多好地遵循它示例的格式。

```{.python .input #api-gsm8k-setup}
%%tab pytorch
GSM_DEMOS = [(q, re.sub(r'<<[^>]*>>', '', a))  # calculator notes removed
             for q, a in zip(gsm_train.question[:4], gsm_train.answer[:4])]
GSM_MESSAGES = [d2l.fewshot_prompt(GSM_DEMOS, gsm_test.question[i],
                                   template='chat_multi') for i in GSM_IDS]
GSM_GOLD = [d2l.extract_answer(gsm_test.answer[i]) for i in GSM_IDS]
GSM_PARAMS = {'temperature': 0, 'seed': 0, 'max_tokens': 512}
for m in GSM_MESSAGES[0]:
    print(f'{m["role"]:9s} {m["content"][:64]!r}')
print('parameters:', GSM_PARAMS)
print('thinking off: reasoning.enabled=False (router), '
      'enable_thinking=False (local)')
```

有四个分支。该旗舰运行两次，作为相同请求的
副本 0 和 1。第二次运行花费不多，并给出任何单次运行
无法给出的：一个模型与自身的分歧，低于它
任何模型之间的差别都不意味着什么的底线。Qwen3.8-27B 和本地 Qwen3-4B
补齐这一组，每个分支八个请求在飞。

```{.python .input #api-gsm8k-run}
%%tab pytorch
gsm_flagship = rec.hosted(FLAGSHIP, rec.cache('lm-api-gsm8k-v1', 'flagship'),
                          share=0.2, reasoning={'enabled': False})
gsm_second = rec.hosted(SECOND, rec.cache('lm-api-gsm8k-v1', 'second'),
                        share=0.2, reasoning={'enabled': False})
gsm_local = local(rec.cache('lm-api-gsm8k-v1', 'local'))
ARMS = {'flagship r0': (gsm_flagship, 0, 8),
        'flagship r1': (gsm_flagship, 1, 8),
        'Qwen3.8-27B': (gsm_second, 0, 8),
        'Qwen3-4B local': (gsm_local, 0, 8 if LOCAL_BATCHES else 1)}
outs = await asyncio.gather(*(chat_batch(api, [
    {'messages': m, 'replica': k, **GSM_PARAMS} for m in GSM_MESSAGES],
    concurrency=c) for api, k, c in ARMS.values()))
RESULTS, CORRECT, rows = dict(zip(ARMS, outs)), {}, []
for arm, results in RESULTS.items():
    assert not any(isinstance(r, Exception) for r in results), arm
    assert not any(d2l.chat_thinks(r) for r in results), f'{arm}: thinking'
    correct = np.array([d2l.extract_answer(r.text) == g
                        for r, g in zip(results, GSM_GOLD)], dtype=float)
    CORRECT[arm], ci = correct, d2l.bootstrap_ci(correct)
    p50, p90 = np.percentile([r.t_total for r in results], [50, 90])
    rows.append({'arm': arm, 'concurrency': ARMS[arm][2],
                 'accuracy': ci.mean, 'lo': ci.ci[0], 'hi': ci.ci[1],
                 'prompt tokens': np.mean([r.usage['prompt_tokens']
                                           for r in results]),
                 'completion tokens': np.mean([r.usage['completion_tokens']
                                               for r in results]),
                 'p50 s': p50, 'p90 s': p90})
gsm = pd.DataFrame(rows).set_index('arm')
print(gsm.to_string(formatters={
    'prompt tokens': '{:.0f}'.format, 'completion tokens': '{:.0f}'.format,
    'p50 s': '{:.1f}'.format, 'p90 s': '{:.1f}'.format},
    float_format='{:.2f}'.format))
```

该旗舰在两个副本中都解出 100 道题中的 97 道，Qwen3.8-27B
解出 94 道，本地 Qwen3-4B 解出 83 道，每个都带一个数个
点宽的自助区间。该旗舰也最快，每道题中位数
约一秒半。

推理陷阱教会我们在把回复数为错误之前先问它是如何
结束的。表没有说，所以我们查看了记录的响应。三个
托管回复撞上 512 词元的限制并计为错误：该旗舰
第一次运行中的一个，在一道它第二次运行用约
100 个词元解出的题上，以及 Qwen3.8-27B 的两个，其中包括这个模型
在本节较早用预算 1,024 解出的那道题。这些回复
用尽预算，这与算术错误不同。三个
太少，不足以改变下面任何裁决。

不是每个回复都复制了它示例的格式。许多以带框或
加粗的数字结束，本地模型最常如此，对这些
提取器的退而取用找到答案。

注意词元列。相同的消息对一个模型是 462 个提示词词元，
对另一个是 566，因为每个有它自己的词元化器和模板，
而一个模型的回复几乎是另一个的两倍长。
词元不能跨模型比较，每词元价格也不能。
要比较的量是一个正确答案的价格：一个
分支的成本除以它解出的题数。对本地分支，
货币是 GPU 时间。

```{.python .input #api-gsm8k-cost}
%%tab pytorch
rows = []
for arm, (api, _, _) in ARMS.items():
    results, n_correct = RESULTS[arm], max(CORRECT[arm].sum(), 1)
    if api.price is not None:  # hosted: dollars, billed and at list price
        cost = sum(usd(api, r) for r in results)
        listed = sum(d2l.api_cost({**r.usage, 'cached_tokens': 0}, api.price)
                     for r in results)  # as if no prompt token were cached
        cached = sum(r.usage.get('cached_tokens') or 0 for r in results)
        rows.append({'arm': arm, 'cached share': cached / sum(
                         r.usage['prompt_tokens'] for r in results),
                     'USD per 100': 100 * cost / len(results),
                     'USD per 1,000 correct': 1000 * cost / n_correct,
                     'at list price': 1000 * listed / n_correct})
    else:  # local: the arm's wall-clock span on one GPU
        span = (max(r.t_send + r.t_total for r in results) -
                min(r.t_send for r in results))
        rows.append({'arm': arm, 'GPU-s per correct': span / n_correct})
cost = pd.DataFrame(rows).set_index('arm')
ratio = cost.loc['Qwen3.8-27B'] / cost.loc['flagship r0']
print(f'Qwen3.8-27B / flagship: accuracy x '
      f'{gsm.accuracy["Qwen3.8-27B"] / gsm.accuracy["flagship r0"]:.2f}; '
      f'USD per correct x {ratio["USD per 1,000 correct"]:.2f} billed, '
      f'x {ratio["at list price"]:.2f} at list price')
print(cost.to_string(na_rep='-', formatters={
    'cached share': '{:.2f}'.format, 'USD per 100': '{:.4f}'.format,
    'USD per 1,000 correct': '{:.3f}'.format,
    'at list price': '{:.3f}'.format, 'GPU-s per correct': '{:.2f}'.format}))
```

100 道题在该旗舰上成本不到一美分，在 Qwen3.8-27B 上约五
美分。每个正确答案较小的模型按计费约是
六倍贵，在列表价格下仍几乎是四倍，
而准确率相差三个点。差距的一部分是价格
表：Parasail 对输出词元的价格是 Novita 的三倍多。
一部分是模型，因为 Qwen3.8-27B 写更长的回复。其余是
折扣。Novita 把该旗舰提示词词元的四分之三，即开头每个请求的
四个示例，按它的缓存价计费。
Parasail 在列表中的一行也显示一个缓存价，但在我们的运行中它
什么也没缓存。

模型的大小不是它价格的好向导。这里参数
约 27 倍的模型每个正确答案更便宜。一个原因
是它的架构。该旗舰是一个稀疏的*专家混合*：
在每一层它持有数百个专家子网络，并把每个
词元送过其中少数几个，所以它大多数参数在
任何给定词元上都不工作。参数数量告诉提供商要持有多少内存，
而关于一个词元花多少计算，少得多。

本地模型的价格来自 GPU。它每个正确答案需要约 1.3 GPU 秒，
八个请求在飞时，即每 1,000 个正确答案 0.37 GPU 小时。
2026 年 11 月一块 RTX 4090，我们用过的 24 GB 卡，
租金每小时 0.30 到 0.50 美元
（:numref:`tab_cloud_prices`），所以 1,000 个答案成本在 10 到 20
美分之间。这比该旗舰的 9 美分多，而它是
三个模型中最不准确的。一块我们自己的卡上的小模型
并非自动就是便宜的选择。

它的价格取决于我们把卡用得多忙。八个请求
在飞时，实验 1 的服务器交付的每秒词元不到它在 64 时
达到的四分之一。如果这个实验能像那个一样填满
服务器，相同的 1,000 个答案将成本 2 到 4
美分，不到该旗舰价格的一半。这是一个估计，不是
测量：我们没有运行那个分支，而这个
实验更长的提示词每个请求占用更多缓存。无论如何，本地
答案成本由我们把服务器填得多满决定，而这里那
把价格从远低于该旗舰移到两倍。练习
:exref:`ex_lm_api_break_even` 推导比较
翻转的租金价格。

这些差别在 100 道题上是真实的吗？三个工具来自
:numref:`sec_lm_eval_suites`。所有分支答同一组题，所以我们
逐题比较两个分支，准确率的差别得到一个
配对自助区间。*不一致*的题是一个分支解出而
另一个没解出的。表把它们数在 `b` 列（仅
第一个分支解出）和 `c` 列（仅第二个；这个
`c` 不是并发）。最小可检测效应（`MDE`）是
这个样本量以 80%
功效能检测到的最小真实差别。

两个工具是新的，两者都因为样本小而需要。
在少数不一致的题上没有正态近似可以信任，所以我们
用精确的 *McNemar 检验*。如果两个分支同样准确，每个
不一致的题以概率二分之一落到任一边，
检验计算一个至少与观察到的一样不均的分裂的
二项式概率。此外，对相同的 100 道题的三次比较给
机会三次机会。*Holm 方法*调整它：它把三个 $p$ 值中
最小的乘以三，下一个乘以二。

一个差别只有其调整后 $p$ 值低于 0.05
且其区间排除零时才算已解决。我们要两者都满足，因为
检验和自助区间是两种不同的近似，在如此
少的不一致题上可能不一致，而我们只在两者都
不反对时才相信一个差别。第四行是噪声底，副本 0 对副本 1。
先读 `difference`、区间和计数 `b` 和 `c`，最后读
裁决。

```{.python .input #api-gsm8k-compare}
%%tab pytorch
def holm(p):  # Holm's step-down adjustment of p-values
    adjusted, running = np.empty(len(p)), 0.0
    for rank, i in enumerate(np.argsort(p)):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adjusted[i] = running
    return adjusted

PAIRS = {'flagship - 27B': ('flagship r0', 'Qwen3.8-27B'),
         'flagship - local': ('flagship r0', 'Qwen3-4B local'),
         '27B - local': ('Qwen3.8-27B', 'Qwen3-4B local'),
         'r0 - r1': ('flagship r0', 'flagship r1')}  # the noise floor
rows = []
for name, (a, b) in PAIRS.items():
    x, y = CORRECT[a], CORRECT[b]
    res = d2l.paired_bootstrap(x, y, n_boot=10000, seed=0)
    n_ab, n_ba = int((x > y).sum()), int((x < y).sum())  # discordant
    p = (stats.binomtest(min(n_ab, n_ba), n_ab + n_ba, 0.5).pvalue
         if n_ab + n_ba else 1.0)
    rows.append({'comparison': name, 'difference': res.mean,
                 'lo': res.ci[0], 'hi': res.ci[1], 'b': n_ab, 'c': n_ba,
                 'McNemar p': p, 'MDE': d2l.min_detectable_effect(
                     np.std(x - y, ddof=1), len(x))})
compare = pd.DataFrame(rows)
compare['Holm p'] = list(holm(compare['McNemar p'][:3].to_numpy())) + [None]
floor = compare.iloc[3]
if floor.lo > 0 or floor.hi < 0:
    print('replicas disagree systematically: no verdicts')
else:
    compare['verdict'] = [
        'resolved' if h < 0.05 and (lo > 0 or hi < 0)
        else 'unresolved at n = 100' for h, lo, hi in zip(
            compare['Holm p'][:3], compare.lo[:3], compare.hi[:3])] + [
        'noise floor']
print(compare.to_string(index=False, na_rep='', formatters={
    'difference': '{:.2f}'.format, 'lo': '{:.2f}'.format,
    'hi': '{:.2f}'.format, 'McNemar p': '{:.4f}'.format,
    'MDE': '{:.2f}'.format, 'Holm p': '{:.4f}'.format}))
```

该旗舰的两个副本在两道题上不同，每个方向一道：
温度 0 下相同的请求没有给出相同的
结果。两个中的一个是在第一次运行中被 512 词元限制截短的
回复。对照这个底线，一个差别 0.00，区间为
$[-0.03, 0.03]$，该旗舰和 Qwen3.8-27B 之间的三个点
未决。五个不一致的题分裂为四比一，区间
$[-0.01, 0.08]$ 包含零，最小可检测效应约为
六个点。事实上五道题的任何分裂都无法通过检验，
因为即使五比零也有 $2/32 \approx 0.06$ 的 $p$ 值。我们无法
从这个实验说两个模型中哪个更准确，而
比较依据一个正确答案的价格。

对本地模型的两个差别都已解决，14 个点 $[0.07, 0.22]$
和 11 个点 $[0.05, 0.18]$。一个告诫从
:numref:`subsec_lm_eval_contamination` 带过来。GSM8K 已公开多年，
可能在每个这些模型的训练数据中，所以分数
在这 100 道题上给模型排序，对它们的算术
没有说什么绝对的。

### 确定性与模型身份

两个副本提出一个实验 3 直接问的问题。我们发送
相同的请求多次，温度 0、固定 seed，并
数不同的回复。字段测试发现该旗舰的
提供商对一个 seed 不给出可重复的抽取。温度 0 时这
不应要紧，因为什么都不抽取：模型发出 logit 最大的
词元。实验问的是最大的 logit 本身
是否稳定。

请求是三道题的 4-shot 提示词，那些我们 100 道中
解法最长的。长解法使长回复，而回复的每个
词元是两个候选几乎打平的又一处。
该旗舰收到每个请求 20 次。本地服务器收到每个
其中五次，依次，什么也没在运行，再收到五次
而八个其他客户端让它忙。

```{.python .input #api-determinism}
%%tab pytorch
DET_IDS = LONGEST[:3]  # the longest reference solutions
DET_MESSAGES = [GSM_MESSAGES[GSM_IDS.index(i)] for i in DET_IDS]

def replicas(first, n):  # n replicas of each of the three requests
    return [{'messages': m, 'replica': k, **GSM_PARAMS}
            for m in DET_MESSAGES for k in range(first, first + n)]

N_LOCAL = 5  # 30 local replies of 13-18 s stay inside the 30-min target
det_flagship = rec.hosted(FLAGSHIP, rec.cache('lm-api-determinism-v1',
                                              'flagship'),
                          share=0.1, reasoning={'enabled': False})
det_local = local(rec.cache('lm-api-determinism-v1', 'local'))
on_flagship, alone = await asyncio.gather(
    chat_batch(det_flagship, replicas(0, 20), concurrency=4),
    chat_batch(det_local, replicas(0, N_LOCAL), concurrency=1))
BACKGROUND = [i for i in range(len(gsm_test)) if i not in GSM_IDS][:64]
LANES = 8 if LOCAL_BATCHES else 1  # more would queue at a serial server
print(f'under load: {LANES} background lane(s); the local server '
      f'{"batches" if LOCAL_BATCHES else "runs one request at a time"}')

def background(j):  # request j of the load: 64 other problems, cycled
    return {'messages': d2l.fewshot_prompt(GSM_DEMOS, gsm_test.question[
        BACKGROUND[j % 64]], template='chat_multi'), 'replica': j // 64,
            **GSM_PARAMS}

load = (d2l.BackgroundLoad(local(rec.cache('lm-api-determinism-v1',
                                           'background'), mode='live'),
                           background, LANES)
        if LOCAL_LIVE else contextlib.nullcontext())
async with load:  # the load's responses are logged, never replayed
    under_load = await chat_batch(det_local, replicas(100, N_LOCAL),
                                  concurrency=1)
if LOCAL_LIVE:
    print(f'background: {len(load.failures)} failed requests')
```

对每道题和每种条件，下一个单元格数不同的回复，
一个回复最先偏离最常见那个的字符，以及
不同的最终答案。

```{.python .input #api-determinism-table}
%%tab pytorch
rows = []
for condition, results in (('flagship', on_flagship), ('local alone', alone),
                           ('local under load', under_load)):
    assert not any(isinstance(r, Exception) or d2l.chat_thinks(r)
                   for r in results)
    n = len(results) // len(DET_IDS)  # replicas per problem
    for k, i in enumerate(DET_IDS):
        texts = [r.text for r in results[n * k:n * k + n]]
        modal = collections.Counter(texts).most_common(1)[0][0]
        firsts = [len(os.path.commonprefix([t, modal]))  # in characters
                  for t in texts if t != modal]
        rows.append({'condition': condition, 'problem': i, 'replicas': n,
                     'distinct': len(set(texts)),
                     'diverges at (min)': min(firsts, default=None),
                     '(median)': np.median(firsts) if firsts else None,
                     'answers': len({d2l.extract_answer(t) for t in texts})})
print(pd.DataFrame(rows).to_string(index=False, na_rep='-', formatters={
    'diverges at (min)': '{:.0f}'.format, '(median)': '{:g}'.format}))
```

对该旗舰的 20 个相同请求返回五到七个不同的
文本。它们在前一百个字符内分道扬镳，在一道题上
就在最前面，并且都达到相同的最终答案。

一个什么都不抽取的模型怎么会给出不同的回复？机制是
在 :numref:`subsec_lm_nondeterminism` 中移动我们自己分数的
那一个，随批量大小。浮点加法不
可结合，所以同一和以不同顺序求和在它的最后
位上不同。一个服务引擎把恰好在飞的任何请求批处理，
其核按批的形状选择它们归约的顺序。
我们请求的 logits 因此取决于还有谁在被服务
:cite:`He.2025`。最小的改变翻转两个词元之间的一个近平局，
从那个词元起文本分叉。seed 无关紧要。

意外是本地服务器，那里我们选了 seed 而什么也没在
运行：在三道题中的两道上五个回复也不全部相等。
这里没有其他客户端改变批。改变
和的顺序的是缓存。连续批处理在请求之间共享一个公共提示词
前缀的存储的键和值。第一个请求计算
提示词，后面的复用它缓存的块，这是另一个
其他最后位的操作序列。我们检查了这个原因。
Transformers 的 `ContinuousBatchingConfig` 的一个字段，`transformers serve`
不暴露它，关闭前缀共享，然后五个回复一致。

在负载下每个回复都不同，现在答案也不同：
一道题上两个不同答案，另一道上三个。一道题
是否算解出那时取决于服务器当时在做什么。
这回溯到实验 2，其本地分支以八个请求
在飞运行。它的 83 分是一次抽取。到托管模型的 11 和 14 点
差距远高于我们看到的任何底线，但我们
只为该旗舰测量了那个底线。

一个 seed 只为我们
控制的采样器和核承诺可复现性，而在 API 之后我们两者都不控制。
:numref:`sec_lm_deterministic_inference` 展示让
推断可重复需要什么。还要注意什么不算证据。即使所有
60 个托管回复相同，那也不会显示确定性，
只显示没有近平局恰好翻转。

第二种漂移更慢。我们作为 `model` 发送的字符串
命名列表的一个条目，而非一组权重。我们用一个带
日期的标识符，因为一个无日期的别名可能在任何
时间指向一个更新的发布。一组权重由许多提供商以 4 到
16 位精度服务，默认一个路由器按价格和
负载把请求分散到它们上。一个不固定其提供商的
实验因此可能比较一个模型与它自身的一个不同量化副本。

一个提供商是否服务它命名的权重是一个统计
问题，客户端可以问。:citet:`Gao.Liang.Guestrin.2025` 比较来自
31 个商业端点的样本与来自发布的权重的样本，
用一个双样本检验，其中 11 个两个分布不同。
:citet:`Cai.Shi.Zhao.ea.2025` 显示这样的检验难以对
一个想隐藏替换的提供商做成可靠。我们的客户端
做能做的最少，并
记录每个响应的服务模型和提供商。

实验到此结束，本地服务器已停止。

```{.python .input #api-local-stop}
%%tab pytorch
if server is not None:
    print('server exit code', server.stop())
else:
    print('no local server in replay')
```

最后一个单元格把所有客户端的日志加起来：实时调用、重试、429 和
每个缓存的美元、每个分支的服务模型和提供商，以及
账单的对账。

```{.python .input #api-manifest}
%%tab pytorch
rows, ids = [], set()
for api in {api.calls_path: api for api in rec.clients}.values():
    t = d2l.api_recorded(api)  # totals of every session of the recording
    key = next((k for k in API_SHA1 if k in api.cache_path), 'scratch')
    arm = os.path.splitext(os.path.basename(api.cache_path))[0]
    rows.append({'cache': key.replace('lm-api-', '') + '/' + arm,
                 **{k: t.get(k, 0) for k in (
                     'live calls', 'retries', '429s', 'failed', 'USD',
                     'usage cost', 'listing cost')}})
    if api.price is not None:  # one provider and one served id per arm
        assert len(t['served']) <= 1 and len(t['providers']) <= 1, t
    ids.update((re.sub(r'@([0-9a-f]{8})[0-9a-f]+', r'@\1', s),
                'local' if p == 'None' else p)
               for s, p in zip(t['served'], t['providers']))
manifest = pd.DataFrame(rows)
spent = sum(api.spent_usd for api in rec.clients)  # this run's live calls
total = manifest.USD.sum()  # every session of the recording
assert spent <= COST_CAP_USD and total <= COST_CAP_USD, (spent, total)
reported = manifest['usage cost'].sum()  # where the provider sent a cost
if reported:
    print('cost from the listing / cost the provider reported: '
          f'{manifest["listing cost"].sum() / reported:.4f}')
if API_MODE != 'replay':  # sessions accumulate in each artifact's manifest
    d2l.write_api_manifests(rec.clients, RECORD_DIR)
if os.environ.get('OPENROUTER_API_KEY'):  # in no cache, log or manifest
    n = d2l.assert_key_absent([RECORD_DIR, os.path.join(
        D2L_API_LOG_DIR, 'scratch')], os.environ['OPENROUTER_API_KEY'])
    print(f'key material: none in {n} files')
print(f'clients of this notebook: {manifest["live calls"].sum()} live '
      f'calls, {total:.4f} USD of {COST_CAP_USD}; this run {spent:.4f} USD')
committed = d2l.api_committed([rec.folder(k) for k in API_SHA1])
print(f'committed caches: {committed["live calls"]} live calls, '
      f'{committed["USD"]:.4f} USD, openai SDK {", ".join(committed["sdk"])}')
print('(the background lanes and the local probe included, the '
      'closed-model probe not)')
for s, p in sorted(ids):
    print(f'served id {s} by {p}')
print(manifest.drop(columns=['usage cost', 'listing cost']).to_string(
    index=False, formatters={'USD': '{:.6f}'.format}))
```

已提交的录音，约 740 个付费请求，成本约十美分。
从列表计算的成本等于路由器报告的成本，到
四位数字。路由器按它的列表计费，那么，`d2l.api_cost`
按路由器的方式计算 :eqref:`eq_lm_api_cost`。一个提供商自己的
发票不是这个核对的一部分。每个分支由一家提供商在
一个模型标识符下服务，正如固定所要求。

剩余数字是给审计录音的读者。本
页的客户端发起 4,950 个实时调用，大多数是发给我们自己的服务器。
已提交的录音持有 5,184，因为它还包含
实验 3 的后台负载和本地服务器的字段测试。它留出
闭源模型的测试。七个 429 都来自 Parasail。
`failed` 这一列数失败的尝试而非失败的请求：客户端重试
每个，没有请求丢失。

## 托管模型的限制
:label:`subsec_lm_api_lost`

三个实验测量的一切都通过协议而来。
剩下两类限制：我们可以对回复做什么，
以及任何回复都不包含什么。

### 许可证与服务条款

第一个限制不是技术的。一个发送给服务的提示词离开
我们的机器，回复在别人的条款下返回。两份文档
管辖每个调用：权重的许可证，以及运行它们的人的
服务条款。:numref:`tab_lm_api_terms` 记录这些文档
对我们随本书数据存储的响应说了什么。

:记录的响应背后的许可证与服务条款。我们在 2026 年 11 月 14 日读了许可证，在 2026 年 11 月 18 日读了服务条款。条款会变；表中的日期是文档上印的日期。
:label:`tab_lm_api_terms`

| 文档 | 它说了什么 | 这里的后果 |
|---|---|---|
| DeepSeek-V4.1-Flash 权重的 MIT 许可证 | 允许附带通知的使用、复制和再分发 | 随归属存储响应 |
| Qwen3.8-27B 和 Qwen3-4B 权重的 Apache-2.0 许可证 | 允许附带通知的使用和再分发 | 随归属存储响应 |
| OpenRouter 服务条款（更新于 2026 年 8 月 31 日） | 除非账户选择启用提示词日志，否则不存储输入；用户同意适用于每个模型的条款，输出的权利遵循这些条款 | 路由器不添加自己的权利，所以我们读每个模型的许可证和其提供商的条款 |
| Novita 服务条款（更新于 2026 年 8 月 5 日） | 默认客户内容不用于训练 Novita 的模型，且在输出交付后不保留；我们未发现关于用输出训练或发布测量的条款 | 存储响应以供重放 |
| Parasail 服务条款（日期 2025 年 11 月 10 日） | 客户内容不用于训练 Parasail 的模型；客户拥有输入和输出；通过平台提供的内容不得用于训练或开发机器学习模型；关于平台的性能信息不得公开披露 | 仅存储响应以供重放，从不作为训练数据 |

该表没有闭源模型的一行，其回复根本不在
本书数据中：我们只保留了字段测试的裁决。

两个提供商的行不同，这就是要读它们的原因。
Parasail 这一行显示为什么即使第一份文档宽松，
第二份也要紧。Apache-2.0 会让我们用 Qwen3.8-27B 的输出训练。
那个产生它们的服务是否允许同样的是一个单独的
问题，表中的条款暗示它不允许。

那一行的最后一条款容易被忽略，而它关乎
像我们这样的测量：客户不得“向任何第三
方公开披露任何与平台相关的性能信息或分析”。
一个具名提供商的延迟和速率限制是性能信息，
而本节为 Parasail 打印两者。我们只在
录音做出之后才读那条款，顺序错了。我们的请求经
路由器的账户而非我们自己的一个账户到达
Parasail，而那条款如何适用于这样的请求由提供商决定。
任何计划发布此类数字的人都应在
第一个请求之前寻找这样的条款，并询问。

后面的章节让托管模型写问题和训练示例。
在任何一个这样做之前，我们读两份文档并把答案与
数据一起记录。无论条款说什么，一个提示词在
发送的那一刻就向提供商披露，所以我们只发送公开数据，
这里是 GSM8K 的问题。

### 协议保留不给的量

其他限制是技术的。让我们回过头过一遍本章并问，
逐个方法，一个客户端仍能获得什么。:numref:`fig_lm_api_lost`
为四类端点这样做，从在本书自己的
代码中运行的权重到路由器之后的闭源模型。

![每类端点给客户端什么。各行是本章的方法所依赖的量和控制。实心圆标记可用的，半圆标记取决于提供商或服务器的，空心圆标记客户端得不到的。](../img/mdl-lm-pretrained-api-lost.svg)
:label:`fig_lm_api_lost`

从对数概率开始。chat-completions 协议没有
提示词对数概率的字段。我们测试的四个端点
没有一个返回它们，尽管有些服务器添加这样的字段。
为答案选项打分、cloze 打分和每字节位数
（:numref:`sec_lm_scoring`）都需要这些对数概率，所以在
API 之后一个评估退而靠生成文本和提取答案，
如实验 2。生成词元的对数概率只在
提供商返回它们时存在，我们的字段测试发现一个返回
它们的提供商，只为一个回复的一部分。

权重和激活都没了，连同
:numref:`sec_lm_interpretability` 的一切：一个无法
读取的激活无法被修补。提示词在服务器上渲染，采样器是
提供商遵守的字段的任何子集。关于 seed 和
批处理的那一行需要一个备注。协议确实有 `seed` 字段，而
图仍为托管模型显示一个空心圆，因为没有托管
端点为它返回可重复的抽取。对批处理根本没有
字段。这是提供商的事，这就是实验 3 为何
如此结果。

留下的是文本、`usage` 块、提供商强制模式的结构化输出，
以及任何人愿意付费的任意多样本，通过重复请求
抽取，因为没有端点遵守 `n=2`。这
足以做带误差棒的准确率、成本、延迟和吞吐量，本
节的测量。这不足以逐层检查一个端口，
为给定续写打分，或测试关于机制的声明。

为那些我们需要权重，所以本部分的其余
与我们持有的模型一起工作。我们将问它们的第一件事
是任何聊天端点都不返回的东西：每个文本一个向量，
一个检索文档的系统需要。这是
:numref:`chap_lm_encoders` 的主题。

## 总结

一个托管模型是一个客户端可以测量的服务。chat-completions
协议返回文本和 `usage` 块，而一个把每个
响应存储在能改变它的一切的哈希之下的客户端使它的
测量可重放。Little 定律，闭环中 $XW = c$，把每个请求的两个
时间戳变成吞吐量、延迟和拐点，越过它
更多并发只增加等待。从 `usage` 和一个带日期的价格得出
一个响应的成本和一个正确答案的价格，这把
准确率在 100 道题上无法分辨的两个托管模型分开了。服务
本身不是确定的：温度 0 下相同的请求从一个托管
端点和我们自己的服务器返回不同的文本。协议
没有提示词对数概率、激活或
权重的位置，所以按似然打分、逐层检查和干预
不能通过它完成。

## 练习

1. **你自己的检测规则。** 字段测试只在
   一条规则看到其效果之后才信任一个请求字段。
    1. 为 `max_tokens` 写一个检测规则，风格如
       `seed_honoured`。它发送什么请求，
       它比较响应的哪些部分？
    1. 描述两个粗心的规则会错误地称为
       生效的响应：一个来自自然就短的回复，一个
       像字段测试中闭源模型那个，其 `usage`
       在其上限下报告推理词元多于补全词元。
       改变你的规则使它排除两者。
    1. 为 `top_p` 写一个规则。为什么它需要一个控制请求，正如
       `seed` 的规则需要 seed 8 的那个请求？

1. [code] **请求哈希的内容。** 正文中的演示
   确定了对一个请求的五处改变。考虑再三处：参数中键的
   顺序、`max_tokens`，以及基础
   URL 的端口。
    1. 对每处改变，判断哈希是否必须改变，并用
       一句话给出理由。用 `d2l.request_hash` 验证你的答案。
    1. 哈希包含主机名而不包含端口。描述一个
       这个选择使之成为可能的实验，以及一个它
       会返回错误缓存条目的情形。

1. [code] **相等抖动。** 相等抖动休眠
   $d_a/2 + U$，$U$ 在 $[0, d_a/2]$ 上均匀。
    1. 推导这个休眠的均值和方差，并与
       全抖动的比较。哪种调度把一起失败的客户端
       分散得更宽？
    1. 给 `retry_storm` 加相等抖动，在 200 个种子上比较三种调度的
       完成时间和尝试次数。
       从第一个子问题解释完成时间的顺序。

1. **拐点之外的闭环。** 考虑闭
   环在 :eqref:`eq_lm_littles_law` 的模型。
    1. 证明效率 $E(c) = X W_0 / c$ 等于
       $\min(1, c^*/c)$。它在哪个 $c$ 上越过 0.7？在水平取
       二的幂且 $c^* = 33$ 时，哪个是第一个
       效率低于 0.7 的水平？
    1. 从打印的
       表为实验 1 的两次遍历计算 $E(32)$。模型预测一个接近 1 的值。它的两个
       假设中哪一个在拐点之下失败，哪一列显示它？
    1. 我们的客户端让在飞的请求数固定。在一个
       *开环*中，请求以不
       取决于服务器的速率 $\lambda$ 到达。Little 定律在 $\lambda < X_{\max}$ 时
       对服务器内的请求数说了什么？在
       $\lambda > X_{\max}$ 时发生什么，为什么闭环永远不能
       显示它？

1. [code] **分块与词元。** 实验 1 的缓存
   （`rec.cache('lm-api-sweep-v1', arm)` 用于分支 `'local'` 和
   `'flagship'`）每行持有一个 JSON 对象。它的字段 `n_chunks` 是
   流的分块数，它的字段 `result` 持有 `usage`、
   `t_send`、`t_first_content`、`t_total` 和 `itl`（连续
   分块之间的间隔）。
    1. 对每个分支，计算分块与补全词元的比值。
       一个分块在每个端点上持有什么？
    1. 比较每词元时间的两个估计：
       第一个内容词元之后的时间除以补全词元，以及分块之间的中位数
       间隔。从间隔的分布
       解释托管端点上的差别。

1. **本地正确答案的价格。** 实验 2 报告
   两个托管模型每 1,000 个正确答案的美元和本地模型
   每个正确答案的 GPU 秒。
    1. 对每个托管模型，推导低于
       多少的每 GPU 小时租金价格本地模型每个正确答案更便宜。正文的 0.30 到 0.50 美元
       落在这两个价格的哪一边？
    1. 本地数字是用八个请求在飞测量的，而
       正文为一个满载服务器估计每 1,000 个正确答案 2 到 4 美分。
       从实验 1 的表推导这个估计，并
       陈述它对提示词
       和回复长度所做的假设。两个盈亏平衡价格如何变化？
    1. 说出比较遗漏的两样东西，一样对
       托管模型有利，一样对本地模型有利。
   :exlabel:`ex_lm_api_break_even`

1. **手算精确 McNemar 检验。** 如果两个分支同样准确，
   每个不一致的题以概率二分之一落到任一边。
    1. 在五个不一致的题上，计算每个可能分裂的
       双侧 $p$ 值。哪些分裂达到 $p < 0.05$？
    1. 一个实验必须收集多少个不一致的题，
       其全部落在一边的分裂才达到 $p < 0.05$？在
       它存活 Holm 的三倍因子之前需要多少个？
    1. 该旗舰和 Qwen3.8-27B 在 100 道题中的 5 道上不一致。
       从前两部分解释为什么两个模型都
       几乎解出的基准在这个样本量上无法分开它们，并说你
       会改变什么：题数，还是题目。

1. [code] **看到非确定性所需的副本数。** 使用实验 3 中
   该旗舰每道题 20 个回复
   （`rec.cache('lm-api-determinism-v1', 'flagship')`）。
    1. 对每道题，对 $k = 2, 3, 5, 10$，估计
       不放回地从 20 中抽取的 $k$ 个回复全部
       相同的概率。
    1. 假设服务的每个回复独立地以概率 $q$ 等于它最常见的回复，
       而所有其他回复彼此
       不同。你必须连续观察多少个相同的回复
       才能在 5% 水平上拒绝 $q \leq 0.9$？这对
       依赖五次重复的确定性声明
       说了什么？

1. [code] **提示词缓存，实测。** 这个练习发起实时调用，
   成本约一美分。构建一个五个
   请求共享的约 2,000 词元的前缀，并给每个请求它自己的短问题。把
   五个请求发给一家列出缓存价的提供商。立即再发一次，带新的副本
   数字，五分钟后第三次。延迟
   测试提供商保留一个前缀多久。
    1. 从 `usage`，报告每一轮中被缓存的提示词词元的
       份额。
    1. 用 `d2l.api_cost` 计算节省，并与实验 2 中该旗舰的
       缓存份额比较。哪些请求按
       满费率计费，为什么？

1. [code] **一组权重，两种精度。** ● 这个练习发起
   成本约五美分的实时调用。列表命名服务
   该旗舰权重为 4 位格式的提供商，以及为 8 位格式服务的其他
   。发布版已把较大部分的
   权重存为 4 位，所以两个标签描述的差别比
   它们暗示的小。
    1. 为该旗舰通过每种的一个提供商运行实验 2，
       各两个副本，并用精确 McNemar 检验测试准确率
       的差别。与每家提供商的副本噪声底
       比较。
    1. 在 100 道题上的准确率对这个问题是个钝器。
       跟随 :citet:`Gao.Liang.Guestrin.2025`，描述一个
       对生成文本本身的检验，它能显示两个端点服务
       不同的分布，并说它需要什么作为参考。

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §18.7]{.kicker}

API 背后的模型<br>
**协议与用量 · 一个会重放的客户端 · 成本 · 重试 · Little 定律 · 正确答案的价格 · 服务保留的东西**
:::
:::

::: {.slide title="DeepSeek-V4.1-Flash 在四位精度下需要 382 GB；一块卡只有 24 GB"}
[问题]{.kicker}

| 权重 | 参数 | bf16 | fp8 | 4 位 | 能放下 |
|---|---|---|---|---|---|
| DeepSeek-V4.1-Flash | 763 B | 1,526 GB | 763 GB | 382 GB | 仅 8 × 80 GB |
| Qwen3.8-27B | 27.8 B | 56 GB | 28 GB | 14 GB | 一块 24 GB 卡在 4 位 |
| Qwen3-4B | 4.0 B | 8 GB | 4 GB | 2 GB | 一块 24 GB 卡在 bf16 |

::: {.d2l-note}
然而，对该旗舰的一个请求在约 1.5 s 内返回，不到 0.01 美分。
模型是一个服务。**一个客户端能测量什么，什么被保留不给？**
:::

[仅权重，全程一种精度：没有键值缓存，没有激活。该旗舰的发布混合 8 位和 4 位。]{.small}
:::

::: {.slide title="读完这组幻灯片你将能够"}
[目标]{.kicker}

- 读懂一个 chat-completions 请求和响应，从它的 usage 块计算一个
  响应的成本，并说出协议保留不给什么；
- 给重放缓存设键，使一次记录的测量可以重复；
- 选择一个重试调度并计算它的期望等待；
- 用 Little 定律找到一个服务器的容量和拐点；
- 判断一个准确率差距是否已解决，并给一个正确答案定价。

**思想：** 一个托管模型是一个带协议、价格和限制的服务，
而客户端是测量工具。**运行示例：**
DeepSeek-V4.1-Flash 和 Qwen3.8-27B 通过路由器，Qwen3-4B 在一块
RTX 4090 上，100 道 GSM8K 题。
:::

::: {.slide title="本章的最后一个工具从外部观察模型"}
[定位]{.kicker}

::: {.cols .vc}
::: {.col}
| 动向 | 章节 |
|---|---|
| 打开一个检查点 | 文件和配置；本书代码中相同的张量 |
| 测量它 | 提示词；打分约定；误差棒和评判者 |
| 内部与外部 | 对激活的干预；**API 背后的模型** |
:::

::: {.col .narrow}
- **使用：** 少样本提示词构建器、GSM8K 问题和提取器、
  配对检验。
- **跳过：** 工具调用、开环流量、服务引擎。
:::
:::
:::

::: {.slide title="一个模型，多家提供商：固定一家并使用带日期的标识符"}
- **提供商：** 托管权重并按词元出售访问的公司。
- **路由器：** 在许多提供商前面的一个地址和一个账户。它的
  **列表**每个提供商一行：价格、支持的字段、精度。
- **固定：** 指定一个提供商并禁止回退。

| 按带日期的 id 的模型 | 固定的提供商 | 输入 | 输出 | 缓存输入 |
|---|---|---|---|---|
| DeepSeek-V4.1-Flash-1017，**旗舰** | Novita，fp8 | 0.165 | 0.66 | 0.0033 |
| Qwen3.8-27B | Parasail，fp8 | 0.24 | 2.20 | 0.05 |
| gpt-5-nano，闭源 | OpenAI | 0.05 | 0.40 | 0.005 |

[每百万词元美元，2026 年 11 月 13 日的列表。相同的权重以 4 到 16 位服务，一个无日期的别名可以重新指向。]{.small}
:::

::: {.slide title="请求携带消息与采样器参数"}
| 字段 | 含义 |
|---|---|
| `messages` | 对话：角色和内容的列表 |
| `temperature`, `top_p` | 缩放 logits；保留最可能的词元 |
| `max_tokens`, `stop` | 限制回复；结束它的字符串 |
| `seed` | 请求可复现的抽取 |
| `logprobs`, `top_logprobs` | 生成词元的对数概率 |
| `response_format` | 遵循 JSON 模式的输出 |
| `stream` | 在生成时分块返回回复 |

::: {.d2l-note}
**一个字段就是一个请求。** 提供商可能遵守它、忽略它或拒绝
它，只有一个测试显示是哪种。
:::
:::

::: {.slide title="响应是文本加上服务的模型、提供商与 usage 块"}
对该旗舰的一个 GSM8K 文字题，仅问题：

| 响应中 | 值 |
|---|---|
| 文本 | 以正确答案结束的解题过程 |
| `finish_reason` | `stop`：模型结束。`length`：它达到 `max_tokens` |
| `usage` | 36 个提示词词元，118 个补全词元 |
| 服务的模型，提供商 | `deepseek/deepseek-v4.1-flash-1017`，Novita |
| 延迟，成本 | 约 1.5 s，0.000084 美元 |

::: {.d2l-note}
服务器应用对话模板，所以客户端看不到词元：
**`usage` 是处理过什么的唯一记录。**
:::
:::

::: {.slide title="隐藏的推理消耗输出预算"}
**推理：** 一个模型在
回复之前为自己生成的文本。Qwen3.8-27B 默认推理。一道难题，发送两次：

| | 内容 | 结束 | 补全词元 | 推理词元 |
|---|---|---|---|---|
| 推理开，`max_tokens=64` | 空 | `length` | 64 | 64 |
| 推理关，`max_tokens=1024` | 正确答案 | `stop` | 871 | 0 |

::: {.d2l-note .warn}
推理词元按补全词元计费，并计入
`max_tokens`。**空内容 + `length` + 推理 = 补全** 是
特征。
:::
:::

::: {.slide title="被列出的字段只是声明；检测规则对其进行测试"}
`seed` 的规则：三个采样请求，seeds 7、7、8。**生效**如果
前两个文本一致而第三个不同，**被忽略**如果不是，
**被拒绝**在错误状态，**部分生效**如果只做了一部分。

| 字段 | 旗舰 | Qwen3.8-27B | 闭源模型 | 本地服务器 |
|---|---|---|---|---|
| `seed` | 被忽略 | 被忽略 | 被忽略 | 生效 |
| `logprobs`, top 5 | 部分生效 | 生效 | 被拒绝 | 被忽略 |
| `stop` | 生效 | 生效 | 被拒绝 | 被忽略 |
| `n=2` | 被忽略 | 被忽略 | 被忽略 | 被忽略 |
| 提示词对数概率 | 被忽略 | 被忽略 | 被忽略 | 被拒绝 |

三个托管端点都列出 `seed`；没有一个返回可重复的抽取。
我们自己的服务器比任何提供商忽略更多字段。

[2026 年 11 月 13 日记录；每个测试一个请求字段。路由器为缺少这些字段的闭源模型拒绝 `logprobs` 和 `stop`。]{.small}
:::

::: {.slide title="检验：空回复"}
[检验]{.kicker}

一个带 `max_tokens=64` 的请求返回空内容和 `finish_reason`
`length`。它的用量：125 个提示词词元，64 个补全词元，64 个推理词元。价格：
输入 0.24，输出 2.20，每百万词元美元。发生了什么，
它成本多少？

::: {.fragment .fade-up}
整个输出预算花在推理上；答案从未开始。
成本：$(125 \times 0.24 + 64 \times 2.20)/10^6 \approx 0.00017$ 美元，
其中输出是 0.00014。
:::
:::

::: {.slide title="重放缓存以所有能改变响应的内容为键，不含任何秘密"}
@!api-hash-demo

第 1 到 3 行一致：`stream` 和 API 密钥在哈希之外。第 4
到 6 行各不相同。

- 在哈希中：主机、模型、消息、采样和路由字段，以及
  `replica`，一个告诉相同请求彼此区分的客户端数字。
- 模式：`replay`（未命中即错误）、`record`（发送缺失的）、
  `live`。
:::

::: {.slide title="成本是 usage 与带日期价格的算术"}
$$\textrm{cost} = \frac{(n_\textrm{in} - n_\textrm{cache})\, r_\textrm{in} + n_\textrm{cache}\, r_\textrm{cache} + n_\textrm{out}\, r_\textrm{out}}{10^6}$$

$n$：来自 `usage` 的提示词、缓存和补全词元。$r$：每
百万词元美元。推理词元在 $n_\textrm{out}$ 之内。

@!api-cost-example

相同的模型，相同的工作日：02:00 UTC 是列表价的两倍，
北京时间上午。**一个成本需要小时。**

[整个录音：5,184 次调用，约 0.10 美元；从列表算的成本 / 计费的成本 = 1.0000]{.small}
:::

::: {.slide title="全抖动在指数上界内均匀休眠"}
重试超时、429（请求过多）和 5xx（服务器错误）。从不
重试 400（畸形请求）或 401（坏密钥）：它们永远失败。

@-api-backoff

第 $a$ 次失败尝试之后的界限：$d_a = \min(\textrm{cap}, \textrm{base}
\cdot 2^a)$；平均休眠 $d_a/2$。在失败概率 $p$ 和最多
$K$ 次重试时，期望总休眠为
$\mathbb{E}[S] = \sum_{a=0}^{K-1} p^{a+1} d_a/2$。

::: {.d2l-note}
基数 1 s，$p = 0.3$，$K = 6$：每个请求 0.36 s。**只要失败是例外，
退避就很便宜。**
:::
:::

::: {.slide title="抖动将重试风暴在约 15 s 内结束，而非 63 s"}
64 个客户端一起失败；服务器每秒接纳 10 个请求。

@!api-retry-storm

- 固定等待：客户端锁步返回，每波放过十个。
- 抖动只省下约十个，238 中的十个。它改变的是重试何时
  到达。
:::

::: {.slide title="在闭环中，吞吐量随并发增长直到达到容量"}
- Little 定律：在 $L$ = 吞吐量 $X$ × 时间在 $W$ 内。
- 闭环，$c$ 个请求在飞：$L = c$，所以 $XW = c$。
- 轻载：$W = W_0$，所以 $X = c/W_0$。在容量：$X = X_{\max}$，所以
  $W = c/X_{\max}$。两者在**拐点** $c^*$ 相遇。

$$X(c) = \min\left(\frac{c}{W_0}, X_{\max}\right), \qquad c^* = X_{\max} W_0$$

::: {.d2l-note .rule}
$W_0 = 2$ s，$X_{\max} = 8$/s：拐点在 16。在 $c = 32$：仍 8/s，4 s
每个请求。
:::
:::

::: {.slide title="XW / c 检验客户端；X(c) 与 W(c) 反映服务器"}
假服务器：每个请求 0.1 s，一次 8 个，所以 $X_{\max} = 80$/s 且
$c^* = 8$。

@!api-littles-fake

稳态窗口：从 $N$ 个完成中的第 $c$ 个到第 $(N-c)$ 个。
`little` = $XW/c$ 在窗口不稳时离开 1；`sustained` =
在飞的平均 / $c$ 在循环的空槽时下降。
:::

::: {.slide title="检验：拐点在哪里？"}
[检验]{.kicker}

一个服务器在 2.7 s 内回答一个请求，每秒最多 12 个请求。
它的拐点在哪里？一个客户端在 128 个请求
在飞时应期待什么延迟？

::: {.fragment .fade-up}
- $c^* = X_{\max} W_0 = 12 \times 2.7 \approx 32$ 个请求在飞。
- $W(128) = 128/12 \approx 10.7$ s，相同的每秒 12 个请求。
:::
:::

::: {.slide title="两条线在在飞数刚过 32 时相交；吞吐量上升直到 64"}
@!api-sweep-fit

Qwen3-4B，一块 RTX 4090，每个回复 64 个词元，两次打乱的遍历。拐点
规则：从该水平起效率 $E(c) = X W_0 / c$ 低于 0.7。在
$c = 32$ 时拟合太尖：550 词元/s 对比承诺的 750。
:::

::: {.slide title="服务器一次解码约 45 条序列；其余等待"}
| 在飞的请求数 $c$ | 16 | 32 | 64 | 128 |
|---|---|---|---|---|
| 同时在解码，$X(W - \textrm{TTFT})$ | 15 | 28 | 46 | 42 |
| 中位首词元时间 (TTFT) | 0.15 s | 0.36 s | 0.45 s | 7.8 s |
| 平均延迟 $W$ | 3.1 s | 3.6 s | 5.2 s | 10.4 s |
| 每秒词元 | 330 | 550 | 800 | 750 |

::: {.d2l-note}
在飞 32 → 64：吞吐量增加超过 40%。64 → 128：无，只是等待。
一个服务器的接纳限制，我们启动它时的小缓存，**不是
GPU 的容量**。
:::

拟合的 $c^* \approx 33$ 假设空载 2.7 s。满批中的一条序列
解码 3.7 s：$12.4/\textrm{s} \times 3.7$ s $= 46$。

托管旗舰：在平坦的 1.4 s 下 $X(32)/X(1) \approx 30$。一个客户端
不会找到一个大提供商的拐点。
:::

::: {.slide title="在 100 道题上，三个点的准确率差异未决"}
100 道 GSM8K 测试题，提示词中四个解题示例，温度 0，
推理关闭，8 个请求在飞。

| 分支 | 准确率 | 95% 区间 |
|---|---|---|
| 旗舰，运行两次（副本 0 和 1） | 0.97 | 0.93 到 1.00 |
| Qwen3.8-27B | 0.94 | 0.89 到 0.98 |
| Qwen3-4B，本地 | 0.83 | 0.75 到 0.90 |

- **噪声底：** 两个旗舰副本在 2 道题上不同。
- 旗舰 − Qwen3.8-27B：0.03，配对区间 −0.01 到 0.08。
  **不一致**的题，只被一个分支解出，分裂为 4 比 1。
- 在 100 道题上，80% 功效的**最小可检测效应**：0.06。
- 两个托管模型 − 本地：已解决（14 和 11 个点）。

[三个托管回复在 512 词元限制处被截断并计为错。]{.small}
:::

::: {.slide title="正确答案的价格相差四到六倍"}
| 分支 | 每 1,000 个正确 | 列表价 | 每个正确 GPU 秒 |
|---|---|---|---|
| 旗舰（763 B 参数） | 0.09 | 0.15 | |
| Qwen3.8-27B | 0.55 | 0.55 | |
| Qwen3-4B，本地 | | | 1.3 |

- 为什么：输出 0.66 对比 2.20 每百万词元美元；
  更短的回复；该旗舰提示词词元的四分之三按**缓存
  价**，提供商保留的提示词前缀的折扣。
- 参数 27 倍的模型更便宜：稀疏
  专家混合，任何一个词元上大多数参数闲置。
- 本地：每 1,000 个正确 0.37 GPU 小时，每小时 0.30 到 0.50 美元在 10 到 20 美分。
  美元每小时。满载服务器约 2 到 4 美分（一个估计）。
:::

::: {.slide title="温度 0 和种子不能让服务确定化"}
三个提示词，每个以相同设置发送多次：

| 条件 | 每个提示词的回复数 | 不同文本数 | 不同答案数 |
|---|---|---|---|
| 旗舰，托管 | 20 | 5 到 7 | 1 |
| 本地服务器，什么也没在运行 | 5 | 1 到 2 | 1 |
| 本地服务器，8 个其他客户端 | 5 | 5 | 1 到 3 |

- 浮点加法不可结合，核按批的形状选择它们的求和顺序。
  两个词元之间的近平局翻转。
- 本地，单独：后面的请求复用第一个的缓存提示词。其他
  操作，其他最后位。

::: {.d2l-note}
批是还有谁在被服务。**一个 seed 固定采样器，不是
算术。**
:::
:::

::: {.slide title="API 不提供本章测量所需的内容"}
![](../img/mdl-lm-pretrained-api-lost.svg){height=390px}

提示词离开机器，两份文档管辖回复：权重
的许可证和提供商的服务条款。一家提供商的条款
禁止发布性能数字：测量之前读两者。
:::

::: {.slide title="检验：哪些测量在封闭 API 之后仍然成立？"}
[检验]{.kicker}

四个测量：留出文本的每字节位数（它在模型下的负
对数似然），带配对区间的准确率，激活
修补（覆写一个激活并观察输出），一个
正确答案的价格。

::: {.fragment .fade-up}
- 每字节位数：否。它需要给定文本的对数概率。
- 配对准确率：是。生成、提取、在配对结果上检验。
- 激活修补：否。它需要激活。
- 正确答案的价格：是。用量乘以带日期的价格，除以
  正确答案。
:::
:::

::: {.slide title="总结"}
[总结]{.kicker}

- 一个响应是文本加 `usage`；成本是用量乘以带日期的价格。
- 一个以能改变响应的一切为键的缓存重放一次录音；
  服务保持非确定（20 中 5 到 7 个不同的回复）。
- $XW = c$：本地服务器一次解码约 45 条序列，在 64 在飞时峰值
  每秒近 800 个词元。
- 0.97 对比 0.94 未决；一个正确答案的价格
  相差四到六倍。
- 协议对提示词对数概率、激活或
  权重没有位置。

**下一步：** 编码器，它为每个文本返回一个向量，这是任何聊天
端点都不返回的。
:::
