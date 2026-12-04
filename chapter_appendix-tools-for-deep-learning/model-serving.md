# 模型服务
:label:`sec_model_serving`

本书中的语言模型在笔记本里生成文本，一次处理一个提示词，服务于运行该单元的人。假设换一种情形：一百位同事随时向同一个语言模型发送请求。如果 GPU 以每个请求两秒的速度依次应答，最后一位同事要等上三分钟以上。从"调用模型"到"服务模型"，需要改变什么？

服务（serving）让一块加速器同时处理许多请求。生成一个词元要从内存读取权重和键值缓存（:numref:`sec_hardware_buyers`）。所有请求共享权重，因此只要内存装得下每个活跃请求的缓存，一个在同一时间步内推进多个请求的引擎就只为所有请求读取一次权重。我们从用户能感知的延迟数字讲起，梳理截至 2026 年 11 月的本地与服务器引擎，并解释让这些引擎变快的技术。

## 工作负载与延迟指标

聊天助手的用户能注意到两种延迟：第一个字出现前的等待，以及随后文字出现的速度。前者是**首词元时间**（TTFT），从请求到达算起。在空闲服务器上它由*预填充*（prefill）主导，预填充并行处理所有提示词词元，受计算限制。后者是**每输出词元时间**（TPOT），由*解码*（decode）主导，解码为每个序列每个时间步产生一个词元，受内存带宽限制。吞吐量（所有用户每秒产生的词元总数）与这两者互相制约。

![提示词预填充是并行的且常常是计算密集的；自回归解码让每个序列每次前进一步，给内存搬运带来压力。](../img/tools-prefill-decode.svg)
:label:`fig_tools_prefill_decode`

哪些数字重要取决于工作负载，而工作负载决定工具的选择：

:服务类工作负载与示例起点（截至 2026 年 11 月）
:label:`tab_serving_workloads`

| 工作负载 | 优化目标 | 建议起点 |
|---|---|---|
| 本机个人助手 | 简单、隐私 | Ollama / LM Studio (llama.cpp)、Mac 上的 MLX |
| 离线批量打分 | 每美元吞吐量 | vLLM 离线模式 |
| 单一应用的 API | 可运维性 | 认证代理之后的 vLLM |
| 多用户 / 智能体服务 | SLO 下的有效产出 | vLLM 或 SGLang，规模化后加 NVIDIA Dynamo |
| 固定 NVIDIA 集群上的最大吞吐量 | 每块 GPU 的吞吐量 | TensorRT-LLM |

服务级别目标（SLO）设定一个延迟目标，例如 TTFT 低于 1 秒。*有效产出*（goodput），即同时满足了自身目标的已完成请求的速率，才是生产环境的指标。过载时原始吞吐量可能上升而 goodput 崩溃，因为请求不断排队直到错过目标。

## 本地服务
:label:`subsec_model-serving-local`

在只有一名用户的笔记本或工作站上，问题是模型装不装得下、回答得有多快。许多本地推理工具使用 **llama.cpp** 及其 **GGUF** 文件格式，社区仓库通常发布开放权重模型的 GGUF 转换版。用户通常通过封装使用 llama.cpp：

* **Ollama** 构建在 llama.cpp 之上，在 Apple 芯片上也构建在 MLX 之上。`ollama run qwen3:8b` 会下载、缓存并服务一个模型，在 `http://localhost:11434/v1` 提供 OpenAI 兼容的 API。
* **LM Studio** 在图形界面之下提供同样的引擎，并可控制模型有多少部分被卸载到 GPU。
* **MLX** 是 Apple 的数组计算框架。它的 `mlx-lm` 包在 Apple 芯片上运行并微调模型，Hugging Face 上的 `mlx-community` 组织发布了数千个转换后的模型。

常见的 GGUF 量化包括 `Q4_K_M`（约每权重 4.9 比特）、`Q5_K_M`（约 5.7）和 `Q8_0`（约 8.5）。对 Qwen3-8B 的 82 亿参数，`Q4_K_M` 给出 $8.2 \times 10^9 \times 4.9 / 8
\approx 5.0$ GB，与 Ollama `qwen3:8b` 下载的 5.2 GB 接近。4.9 比特是在 Llama 3.1 8B 上测得的，`Q4_K_M` 会把随模型而定的部分张量保留在更高精度。bf16 下完整 32,768 词元上下文的缓存还要再加上差不多同样多的内存。更高比特的格式通常能更好地保持质量；请在自己的任务上度量其影响。解码速度至多是内存带宽除以每个词元读取的字节数，所以每多一个比特都同时消耗速度和内存。一个常用法则是：选择量化权重连同缓存空间一起装得进内存的最大模型，然后选择仍然装得下的最高比特格式。

## 服务器引擎

### 开源与 NVIDIA 引擎

共享服务器需要一个能把请求调度到一起的引擎。对于开源 GPU 服务器，**vLLM** 用一条命令提供连续批处理、分页 KV 缓存管理、前缀缓存、张量并行、量化模型支持和 OpenAI 兼容服务器：

```bash
vllm serve Qwen/Qwen3-8B --max-model-len 32768
```

**SGLang** 是它最接近的同类。它的 *RadixAttention*
:cite:`Zheng.Yin.Xie.ea.2024` 把缓存的键和值保存在一棵跨请求共享的基数树中，这在许多请求共享长前缀时很有用：带系统提示词的对话、对同一组文档的检索，或智能体调用树。这两个项目都演进得很快并支持多种加速器后端；在选定之前，请用你自己的提示词长度和并发分布对两者做基准测试。

NVIDIA 的工具以可移植性换取针对硬件的优化。**TensorRT-LLM** 在 PyTorch 上以 NVIDIA 调优的内核运行模型，能提升稳态吞吐量，代价是更多的设置工作。**Dynamo** 协调多块 GPU 和多个节点，后端可以是 vLLM、SGLang 或 TensorRT-LLM。它把预填充和解码运行在分开的 GPU 池上，并根据 worker 的负载以及它已缓存了多少前缀来路由每个请求。这些工具在数据中心规模才重要；在几块 GPU 上，单独使用 vLLM 或 SGLang 更简单。

### 通用的客户端 API
:label:`subsec_model-serving-contract`

应用程序从笔记本迁移到服务器时不应需要重写。这些工具中有许多实现了 OpenAI chat-completions API，于是同样的客户端代码在改一下 base URL 和模型名之后，就能面向本地 Ollama、你的 vLLM 服务器或商业服务提供商：

```text
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local")
response = client.chat.completions.create(
    model="Qwen/Qwen3-8B",
    messages=[{"role": "user", "content": "Explain KV caching briefly."}],
    temperature=0,
)
print(response.choices[0].message.content)
```

接受同样请求的服务器仍可能给出不同的回答：分词、采样默认值、结构化输出支持、流式行为和词元记账都各不相同。保留一个小型一致性测试，并在更换引擎之前重跑它。

## 引擎技术

四个可组合的技术解释了这些引擎速度的大部分来源。

**连续批处理。** 静态批次要等它最慢的成员。连续批处理在解码步之间接纳新请求、淘汰已完成的请求，让批次接近满载：

![两个批次槽位服务分别需要 5、2、7、3 个输出词元的请求，如下面的玩具调度器所示。静态批处理把每个批次填充到最长成员的长度；连续批处理在下一个时间步补充空出的槽位，用 9 步而不是 12 步完成。](../img/tools-continuous-batching.svg)
:label:`fig_tools_continuous_batching`

下面的玩具调度器用几行代码捕捉了这个思想。
练习 :exref:`ex_model-serving-arrivals` 为它扩展了到达时间和内存预算：

```{.python .input #model-serving-scheduler}
from collections import deque

requests = deque([5, 2, 7, 3])  # output tokens requested
capacity = 2
active, timeline = [], []
while requests or active:
    while requests and len(active) < capacity:
        active.append(requests.popleft())
    timeline.append(tuple(active))
    active = [remaining - 1 for remaining in active if remaining > 1]

timeline
```

**分页 KV 缓存。** 每个活跃序列的键值缓存随其长度增长。vLLM 的 PagedAttention :cite:`Kwon.Li.Zhuang.ea.2023` 像虚拟内存一样按固定大小的块分配缓存，几乎消除了曾一度限制批次大小的碎片。由此得到容量规划法则：GPU 内存必须装得下权重*加上*每个并发序列的缓存。因此，一个单请求装得下的模型在高并发下可能超出内存。

**前缀缓存。** 当两个请求共享一段分词后的前缀（同一个系统提示词、同一份文档）时，其缓存的键和值可以只计算一次并复用：

![前缀缓存仅当分词后的前缀匹配时复用 KV 状态，然后计算每个请求独有的后缀。](../img/tools-prefix-cache.svg)
:label:`fig_tools_prefix_cache`

一些商业 API 对被缓存的输入词元收费更低，规则因服务提供商而异。把共享且稳定的内容放在提示词可变部分之前，于是既省下预填充时间也省下钱。

**投机解码与量化。** 一个小的草稿模型提议若干词元，目标模型用一次并行前向验证它们。当大多数提议被接受时，这能加速解码，并保持目标分布。量化减少解码时读取的字节数：每个权重的字节越少，每秒词元数越多，直到在最低比特宽度处质量退化。近年的 NVIDIA 张量核心支持 FP8（从 Hopper 和 Ada 世代起）和 NVFP4（从 Blackwell 起），vLLM 和 SGLang 也能加载 4 比特 AWQ 权重。GGUF 格式在本地扮演同样的角色。

## 运维

监听在端口上的引擎仍然缺少共享服务所需的控制手段。把认证、TLS 和限流放在引擎前面的代理里，不要暴露引擎自身的端口。准入控制应当在内存耗尽*之前*拒绝或排队请求，而不是在内存不足错误发生之后。传播客户端取消，让被放弃的生成停止消耗算力。在真实的到达模式下以 p50 和 p95 度量 TTFT、TPOT 和端到端延迟，而不是在闭环客户端循环下取平均。默认避免记录原始提示词。把模型、分词器、量化和引擎版本绑定在一起固定：一个回答方式不同的更快服务器是另一个系统，因此发布要同时以任务质量和延迟为准。

你现在可以估计一个模型及其用户的缓存能否装进一张卡，以及先尝试哪个引擎。服务器在负载下应如何准入和排序请求仍是开放问题；练习中的模拟器对此进行探索。

## 小结

服务延迟分为受计算限制、决定首词元时间（TTFT）的预填充，和受带宽限制、决定每输出词元时间（TPOT）的解码；请按工作负载选择引擎：本地用 Ollama、LM Studio 或 MLX，共享服务用 vLLM 或 SGLang，大型 NVIDIA 集群用 TensorRT-LLM 配合 Dynamo。本地的 GGUF 格式与服务端的 AWQ、FP8 或 NVFP4 量化把省下的权重字节直接转化为更快的词元生成，直到在最低比特宽度处质量退化。现代引擎组合了连续批处理、分页 KV 缓存、前缀缓存和投机解码，而客户端的提示词排布决定了能复用多少前缀状态。虽然 OpenAI 兼容的 chat-completions API 让客户端代码在本地与云端服务器之间保持可移植，但行为上的细微差异仍值得在更换引擎之前做一个小型一致性测试。最后，内存容量必须同时装下模型权重和每个并发用户的 KV 缓存，而生产部署需要准入控制、客户端取消传播、尾延迟监控以及绑定在一起的模型与引擎版本。

## 练习

1. **批次大小限制。** 命令 `vllm serve Qwen/Qwen3-8B` 服务的模型有 $L = 36$ 层、$H_\textrm{kv} = 8$ 个维度为 $d_h = 128$ 的键值头，其 bf16 权重占 $B_w = 16.4$ GB。它的缓存同样以 bf16 存储。把它部署在内存带宽为 $\beta = 3.35$ TB/s、密集 bf16 速率为 989 TFLOP/s 的 H100 SXM 上（:numref:`tab_gpu_specs`）。
   一个解码步为整个批次读取一次权重，以及每个活跃序列的缓存。对 $b$ 个各持有 $n$ 个缓存词元的序列，该步——也就是每个序列的每输出词元时间——大约耗时

   $$t(b) = \frac{B_w + b\, n\, B_\textrm{kv}}{\beta},$$

   其中 $B_\textrm{kv}$ 是每词元的缓存大小。
    1. 每层为每个键值头和词元存储一个键向量和一个值向量，所以 $B_\textrm{kv} = 2 \cdot L \cdot H_\textrm{kv} \cdot
       d_h \cdot (\textrm{bytes per element})$（:numref:`sec_kv-cache`）。
       计算 $B_\textrm{kv}$。在 $n = 2048$ 下对
       $b \in \{1, 8, 64, 256\}$ 求出 TPOT 和吞吐量
       $b / t(b)$。当 $b$ 增大时吞吐量趋近于哪个值，是 $t(b)$ 的哪一项决定的？对 82 亿参数按每参数每词元 2 FLOPs 计，并用 bf16 速率验证 $b = 256$ 时该步仍受内存流量限制。
    1. 一个交互式服务承诺 TPOT 至多 20 ms。它能运行的最大批次是多少？:numref:`tab_serving_workloads` 中的离线打分任务反而会选哪个批次，为什么？
    1. 设引擎把卡的 72 GB 用于权重和缓存，并设各序列平均持有 2,048 个词元。在分页缓存出现之前，服务器为每个请求预留一段其最大长度的连续区域。当每个请求都预留 32,768 词元的 `--max-model-len` 时，能装下多少个序列？此时预留缓存中有多大比例装着词元状态？:citet:`Kwon.Li.Zhuang.ea.2023`
       在此类系统中测得 20.4% 到 38.2%。为什么你的比例更低？当缓存按 16 词元的块分配时，能装下多少个序列？给出部分填充的块所浪费内存的上界。
    1. 在这两种分配方案下，交互式服务的批次各由哪个限制决定：内存还是 TPOT 目标？
   :exlabel:`ex_model-serving-batch-limits`

1. [code] **一致性测试。** :numref:`subsec_model-serving-contract`
   建议在更换引擎前做一个小型一致性测试。
    1. 用 :numref:`subsec_model-serving-contract` 的 `openai`
       客户端编写函数 `conformance(base_url, model)`，运行四项检查并报告哪些通过。每项检查还要求 `content` 非空。第一，温度 0 下两个完全相同的请求返回同样的文本。第二，带 `max_tokens=8` 的请求以等于 `"length"` 的 `finish_reason` 结束，并在 `usage` 中报告至多 8 个补全词元。第三，让模型从 1 数到 20、带 `stop=["7"]` 的请求返回的文本不含数字 7。第四，温度 0、带
       `stream_options={"include_usage": True}` 的流式请求产生的分块，其拼接内容与最终 `usage` 等于同一请求非流式时的结果。用一个能在 CPU 上运行的小模型（如 `qwen3:0.6b`）对 Ollama 运行该测试，再对你选定的另一个 OpenAI 兼容服务器运行。哪些检查失败，为什么？
    1. 在一台 vLLM 服务器上，第一项检查在服务器空闲时通过，而在其他客户端向它发送请求时偶有失败。温度 0 下并没有任何采样发生。解释这一失败。
    1. 两台服务器加载了同一个带相同分词器的模型并收到相同的消息，却报告出相差几个词元的
       `usage.prompt_tokens`。说出两种可能的原因。除计费外，这种差异为什么对客户端还很重要？

1. [code] **面向智能体的前缀缓存。** 一个编码智能体调用模型 30
   次。第一个提示词包含 20,000 词元的系统提示词和仓库上下文。之后每个提示词重复上一个提示词并追加 1,000 个词元：模型上一次的回答和一个工具结果。
    1. 没有前缀缓存时，引擎在这 30 次调用中必须预填充多少提示词词元？用保留每个先前提示词的缓存时又是多少？某服务提供商对被缓存词元收取输入价格十分之一的费用。此时未缓存输入账单中还剩下多大比例？
    1. vLLM 只缓存完整的块，且它以"前一块的键与该块自身词元 id 的哈希"作为每块的键。
       请以 16 词元的块实现该方案，写成函数
       `prefill_tokens(cache, tokens)`，返回需要计算的词元数并把新的完整块加入集合 `cache`。用随机词元 id 模拟该智能体，并把结果与你从第一小题得到的计数比较。为什么一块的键要包含前一块的键？
    1. 智能体框架把精确到秒的当前时间写进系统提示词的第一行。重跑模拟。时间戳应当放到哪里？
    1. 一个检索应用把 50 篇文档中的 3 篇放在共享系统提示词之后，按相关性排序。两个请求以不同的顺序检索到同样的三篇文档。第二个请求会复用哪些块？提出一种能提高复用率的排序方式，并说明它放弃了什么。

1. [code] **到达过程与内存预算。** ● 把构建
   `timeline` 的那个单元扩展为一个时间按解码步推进的模拟器。
   请求 $i$ 在第 $a_i$ 步到达，提示词有 $P_i$ 个词元，并生成 $T_i$ 个词元，从它被准入的那一步起每步生成一个。
   服务器至多运行 64 个序列、至多持有 32,768 词元的缓存，一个序列持有它的提示词加上至今生成的词元。
   到达来自每步 $\lambda$ 个请求的泊松过程，$P_i$ 从 100 到 1,000 均匀抽取，$T_i$ 为 1 加上均值为 200 的指数变量，向下取整并以
   `max_tokens = 1024` 封顶。以步为单位度量从请求到达第一个生成词元的首词元时间。
    1. 当缓存能装下提示词加 `max_tokens`（一个请求最多可能需要的量）时，按先来先服务准入请求。当已有 50 个请求在等待时拒绝新到的请求。对
       $\lambda \in \{0.05, 0.1, 0.15, 0.2\}$，报告每步生成的词元数、p50 和 p95 TTFT，以及被拒绝的比例。
    1. 改为只要缓存能装下提示词加一个词元就准入请求。当活跃序列超出缓存时，抢占最近准入的那个，释放它的缓存并把它放回队首，使它重新被接纳时重算缓存。重复上述测量。模拟器不为预填充计费。重算在真实服务器上会消耗哪种资源，而把缓存换出到 CPU 内存又会消耗哪种？为预填充计费会如何改变你与第一小题的比较？
    1. 按剩余词元数对队列排序，最短者优先，并在 $\lambda = 0.2$ 下运行两种准入规则。在全体请求的 p95 TTFT 以及输出最长的 5% 请求的 p95 TTFT 上，把这种排序与先来先服务比较。
    1. 服务器知道 `max_tokens` 但不知道 $T_i$。它还可以按什么对队列排序？你预计它能保住第三小题收益中的多少？
   :exlabel:`ex_model-serving-arrivals`

1. **投机采样。** ● 在
   :citet:`Leviathan.Kalman.Matias.2023` 的投机解码中，下一个词元分布为 $q$ 的草稿模型提议词元 $x \sim q$，而下一个词元分布为 $p$ 的目标模型以概率
   $\min(1, p(x) / q(x))$ 接受它。一次拒绝之后，该词元改从残差分布中抽取

   $$p'(x) = \frac{\max(0, p(x) - q(x))}{\sum_{x'} \max(0, p(x') - q(x'))}.$$

    1. 证明发出的词元服从 $p$ 分布，且接受概率为
       $\beta = \sum_x \min(p(x), q(x))$。
    1. 每一轮中，草稿依次提议 $\gamma$ 个词元，目标的一次前向给它们全部打分。目标发出被接受的词元直到第一次拒绝，然后发出一个它自己的词元——拒绝后从 $p'$ 抽取，或当全部 $\gamma$ 个词元都被接受时从 $p$ 抽取。设 $\alpha$ 为第一小题的接受概率 $\beta$ 在序列各位置上的均值，并假设每个草稿词元独立地以概率 $\alpha$ 被接受。证明一轮期望发出 $(1 - \alpha^{\gamma + 1}) / (1 - \alpha)$ 个词元。一个草稿步耗时为目标步的 $c$ 倍，打分前向耗时一个目标步。推导相对普通解码的期望加速比，并为 $c = 0.05$ 和 $\alpha \in \{0.6, 0.8, 0.9\}$ 找出最优 $\gamma$。
    1. 只有当打分前向受内存流量限制时，它才耗时一个目标步。一个服务器同时解码 $b$ 个序列，每个序列每轮给 $\gamma + 1$ 个位置打分。忽略缓存，权重以 bf16 存储，按每参数每词元 2 FLOPs 计。对练习 :exref:`ex_model-serving-batch-limits` 的 H100，$\gamma = 4$ 时超过哪个 $b$ 该前向会变为受计算限制？对繁忙服务器上的投机解码与单用户相比，这意味着什么？

1. [extended] **负载下的有效产出。** ●● 把练习
   :exref:`ex_model-serving-arrivals` 的模拟器改为时钟以秒而非解码步推进，针对练习 :exref:`ex_model-serving-batch-limits` 的 H100 上的
   Qwen3-8B，其中 72 GB 用于权重和分页缓存。一步处理 $p$ 个提示词词元和 $b$ 个解码序列各一个词元，它们共持有 $K$ 个缓存词元。以 $N$ 个参数、密集 bf16 速率 $F$ 和练习 :exref:`ex_model-serving-batch-limits` 的记号，该步耗时

   $$t_\textrm{step} = \max\left(\frac{2N(p + b)}{F}, \frac{B_w + K B_\textrm{kv}}{\beta}\right),$$

   该式忽略了注意力分数的 FLOPs。请求按每秒 $\lambda$ 个的泊松过程到达，提示词在 500 到 4,000 词元之间均匀分布，输出长度为 1 加均值为 250 的指数变量，向下取整并以 2,048 封顶。当一个请求的 TTFT 至多 1 s 且它的 TPOT（输出词元之间的平均时间）至多 50 ms 时，它计入 goodput。
    1. 每个被准入的提示词在一步内全部预填充完毕。在模拟之前，先从 $t_\textrm{step}$ 估计饱和速率。然后把 $\lambda$ 从轻负载扫到远超饱和，并画出以每秒请求数计的吞吐量与 goodput。goodput 在哪个速率达到峰值，与你的估计相比如何？
    1. 对长提示词的完整预填充会推迟每个解码序列的下一个词元。实现分块预填充
       :cite:`Agrawal.Kedia.Panwar.ea.2024`：它把一步的词元数（含解码词元）限制在一个预算内，并把一个提示词摊到若干步上。对 512、2,048 和 8,192 词元的预算重复扫描。哪个预算最大化 goodput？答案如何依赖于两个 SLO？
    1. 加入一旦 TTFT 目标无法满足就拒绝请求的准入控制。它在超过饱和之后如何改变 goodput？解释为什么没有它时 goodput 崩溃而吞吐量仍然很高。
    1. 让每个客户端在 10 s 后放弃其请求并再发送一次。比较服务器继续生成被放弃的请求与取消它们时的 goodput。
    1. 给出至少 90% 的到达请求同时满足两个 SLO 的最大请求速率（被拒绝的请求计为未达），以及实现它的配置。

[讨论](https://d2l.discourse.group/t/36847)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §39.7]{.kicker}

模型服务：预填充 vs. 解码、连续批处理、PagedAttention 与 SLO<br>**TTFT & TPOT · goodput · GGUF & AWQ/FP8 · vLLM & SGLang · continuous batching · PagedAttention · prefix caching · speculative decoding**
:::
:::

::: {.slide title="从单用户笔记本到多用户服务"}
[Motivation]{.kicker}

::: {.cols .vc}
::: {.col}
- **为什么串行服务会崩溃：** 把 100 个两秒的请求逐个处理，第 100 位用户要等**超过 3 分钟**，而权重被完整流式读取了 100 次（$98\%$ 的 ALU 时间在空转）。
- **为什么动态批处理能改变解码：** 让 $b$ 个并发用户一起推进，模型权重 $16.4\text{ GB}$ 对全部 $b$ 个用户**每步只读一次**，吞吐量提高 $30\text{--}50\times$。
:::

::: {.col .fig .big}
@fig:ch39-tools-serial-vs-batched-serving
:::
:::
:::

::: {.slide title="生成的两个阶段：预填充 vs. 解码"}
[Workload Anatomy]{.kicker}

每个生成式请求都执行两种物理上截然不同的计算状态，它们恰好对应用户能感受到的两个延迟指标：

::: {.cols .vc}
::: {.col}
- **1. 提示词预填充 $\to$ 首词元时间（TTFT）：**
  - 并行处理全部 $p$ 个提示词词元，以填充初始 KV 缓存。
  - 算术强度高（**受计算限制**）；决定第一个字出现前的等待时间。
- **2. 自回归解码 $\to$ 每输出词元时间（TPOT）：**
  - 每步为每个活跃序列生成一个新词元。
  - 算术强度低（**受内存带宽限制**）；决定流式阅读的速度（$\text{tok/s} = 1/\text{TPOT}$）。
:::

::: {.col .fig}
![](../img/tools-prefill-decode.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="延迟 SLO、原始吞吐量与有效产出"}
[Production Metrics]{.kicker}

::: {.cols .vc}
::: {.col}
- **服务级别目标（SLO）：** 同时约束首词元时间（例如 $\text{TTFT} \le 1.0\text{ s}$）和每输出词元时间（$\text{TPOT} \le 50\text{ ms}$，即每用户 $\ge 20\text{ tok/s}$）。
- **有效产出 vs. 原始吞吐量：** 过载时队列深度爆炸，**goodput（满足 SLO 的 req/s）塌向零**，即使原始 token/s 仍钉在接近 $100\%$ 的峰值上。
:::

::: {.col .fig .big}
@fig:ch39-tools-throughput-vs-goodput
:::
:::
:::

::: {.slide title="把服务技术栈匹配到工作负载（2026 年 11 月）"}
[Engine Landscape]{.kicker}

::: {.cols .vc}
::: {.col}
- **本地与离线批量：** 本地单用户注重隐私时用 **Ollama / LM Studio**（`llama.cpp` GGUF）或 **MLX**；在数据集打分上最大化每美元词元数时用 **vLLM 离线模式**。
- **在线 API 与数据中心集群：** 低延迟多用户服务用 **vLLM** 或 **SGLang**（RadixAttention 前缀树）；分片部署的多节点集群用 **NVIDIA Dynamo + TensorRT-LLM**。
:::

::: {.col .fig .big}
@fig:ch39-tools-serving-stack-selector
:::
:::
:::

::: {.slide title="本地服务引擎与 GGUF 量化"}
[Single-User Inference]{.kicker}

::: {.cols .vc}
::: {.col}
- **Qwen3-8B（$8.2\text{B}$）的 GGUF 占用：** `Q4_K_M`（$\sim 4.9\text{ bits/w}$）约 $\sim 5.2\text{ GB}$，`Q5_K_M` 约 $\sim 5.8\text{ GB}$，`Q8_0` 约 $\sim 8.7\text{ GB}$。
- **容量 + 速度 + KV 缓存：** 4 比特权重的批次为 1 的解码速度几乎是 8 比特的两倍，并在 16 GB 卡上为 32K BF16 KV 缓存（$\sim 4.8\text{ GB}$）留出空间。
:::

::: {.col .fig .big}
@fig:ch39-tools-gguf-memory-budget
:::
:::
:::

::: {.slide title="批量解码算术与 TPOT 上限"}
[Multi-User Roofline]{.kicker}

::: {.cols .vc}
::: {.col}
$$\text{TPOT}(b) \approx \frac{B_w + b \, n \, B_{\text{kv}}}{\beta}, \qquad \text{Throughput}(b) = \frac{b}{\text{TPOT}(b)}$$

- **H100 上的 Qwen3-8B（BF16）（$\beta = 3.35\text{ TB/s}$，$n = 2{,}048$）：** 把 $b$ 从 $1 \to 64$ 只让 TPOT 增大 $2.1\times$（$5.0 \to 10.7\text{ ms}$），却让吞吐量提高 **$30\times$**（$201 \to 6{,}000\text{ tok/s}$）。
- **SLO 与 KV 上限：** $20\text{ ms}$ 的 TPOT SLO 把批次大小限制在 $b_{\max} = 167$（$8{,}350\text{ tok/s}$），已接近 KV 缓存上限 $\beta/(n B_{\text{kv}}) \approx 11{,}090\text{ tok/s}$。
:::

::: {.col .fig}
@fig:ch39-tools-batched-tpot-scaling
:::
:::
:::

::: {.slide title="服务器引擎：vLLM、SGLang、TensorRT-LLM、Dynamo"}
[Multi-User Architectures]{.kicker}

::: {.cols .vc}
::: {.col}
- **vLLM 与 SGLang：** vLLM 把 PagedAttention、连续批处理和 OpenAI 兼容服务标准化（`vllm serve`）；SGLang 的 **RadixAttention** 把 KV 缓存放进基数树，适合多轮智能体。
- **TensorRT-LLM 与 NVIDIA Dynamo：** TensorRT-LLM 编译针对硬件调优的 FP8/NVFP4 内核；Dynamo 把**预填充和解码拆分到不同的 GPU 池**并做前缀感知路由。
:::

::: {.col .fig .big}
@fig:ch39-tools-server-engine-arch
:::
:::
:::

::: {.slide title="OpenAI API 契约与一致性测试"}
[Portable Client Code]{.kicker}

因为本地与服务器引擎实现的是同一套 OpenAI Chat Completions 模式，客户端应用只需改 `base_url` 和 `model`，就能从笔记本上的 Ollama 切换到云端 vLLM 集群：

::: {.cols}
::: {.col}
```{.python #model-serving-exercises}
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8000/v1",
    api_key="local",
)
resp = client.chat.completions.create(
    model="Qwen/Qwen3-8B",
    messages=[{"role": "user", "content": "Hi"}],
    temperature=0,
)
```
:::

::: {.col}
- **为什么相同的 API 模式仍会有不同的行为：**
  - 不同的聊天模板 Jinja 空白 / BOS 词元会改变 `usage.prompt_tokens`，并以不同方式消耗上下文预算。
  - 流式 usage 分块（`stream_options`）、`stop` 字符串截断和结构化输出文法引擎都因服务器而异。
  - **批次大小非确定性：** 即使在 `temperature=0`，繁忙的 vLLM 服务器会把请求组合成不同的批次形状，改变浮点归约顺序，足以翻转相近的 argmax 平局。
:::
:::
:::

::: {.slide title="连续批处理：消除静态填充浪费"}
[Engine Technique 1]{.kicker}

静态批处理把 $b$ 个请求锁在一起，直到最长的生成完成；每当较短的回复提前完成时，GPU 槽位就被浪费：

::: {.cols .vc}
::: {.col}
- **迭代级调度（连续批处理）：**
  - 在*每一个*解码步结束时，引擎检查哪些序列发出了 `<eos>` 或达到了 `max_tokens`。
  - 已完成的序列立即退出，释放其 KV 缓存块，队列中等待的请求在下一个时间步就进入批次。
- **对需要 `[5, 2, 7, 3]` 个输出词元的请求、2 个槽位的结果：** 连续批处理用 **9 个解码步而非 12 步**完成全部四个请求（少 $25\%$ 的步数；槽位利用率从 $71\%$ 升到 $94\%$）。
:::

::: {.col .fig}
![](../img/tools-continuous-batching.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="用代码模拟连续批处理调度器"}
[Executable Scheduler]{.kicker}

十行 Python 就能捕捉迭代级连续批处理循环的核心状态机：

::: {.cols .vc}
::: {.col}
- **逐步补充槽位：**
  - 第 1 步启动 `(5, 2)`。2 步之后，2 词元请求完成（剩 `(3,)`），7 词元请求立即占住槽位 2（`(3, 7)`）。
  - 当第一个请求在第 5 步完成时，最后的 3 词元请求加入还剩 4 个词元的 7 词元请求（`(4, 3)`），只在最末尾留下 1 个单序列占据的收尾步。
:::

::: {.col .fig}
@model-serving-scheduler
:::
:::
:::

::: {.slide title="PagedAttention 与 KV 缓存容量规划"}
[Engine Technique 2]{.kicker}

::: {.cols .vc}
::: {.col}
- **连续预留的浪费（`max_len=32,768`）：** 在 55.6 GB 可用的 H100 显存中每序列预留 $4.83\text{ GB}$，只能装下 **$b = 11$ 个序列**，且在 $n = 2{,}048$ 时预留的 KV 内存有 $93.7\%$ 闲置。
- **PagedAttention（16 词元虚拟块）：** 按需分配 $2.36\text{ MB}$ 的块（内部浪费 $< 0.7\%$），把并发容量扩大 **$16.7\times$ 到 $b = 184$ 个序列**，于是 $20\text{ ms}$ 的 TPOT SLO（$b = 167$）先成为瓶颈。
:::

::: {.col .fig .big}
@fig:ch39-tools-paged-attention-blocks
:::
:::
:::

::: {.slide title="前缀缓存与面向缓存命中的提示词设计"}
[Engine Technique 3]{.kicker}

当请求共享完全相同的开头词元序列（系统指令、few-shot 示例或仓库上下文）时，**前缀缓存**复用已预计算的 KV 块，而不重跑预填充：

::: {.cols .vc}
::: {.col}
- **链式块哈希：** 每个 16 词元的块以 $\text{hash}(\text{parent\_block\_key}, \text{token\_ids})$ 为键，因为因果自注意力让词元表示依赖于它之前的每个词元。
- **30 轮编码智能体（$20\text{K}$ 基础上下文 + 每轮追加 $1\text{K}$）：**
  - 无缓存预填充计算 $\sum_{k=0}^{29} (20 + k)\text{K} = \mathbf{1{,}035{,}000\text{ tokens}}$。
  - 前缀缓存只计算 $20\text{K} + 29 \times 1\text{K} = \mathbf{49{,}000\text{ tokens}}$（**省 $21\times$ 的预填充工作量**）。
- **提示词设计法则：** 永远不要在系统提示词第 1 行放秒级时间戳——那会使从块 0 起的整个哈希链失效。把易变的元数据放在提示词*末尾*。
:::

::: {.col .narrow}
![](../img/tools-prefix-cache.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="投机解码与服务器端量化"}
[Engine Technique 4]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbb{E}[\text{tokens/round}] = \frac{1 - \alpha^{\gamma + 1}}{1 - \alpha}$$

- **草稿与并行验证：** 小的草稿模型 $q$（代价 $c \ll 1$）提议 $\gamma$ 个词元；目标模型一次前向 $p$ 并行验证全部 $\gamma+1$ 个词元，并保持精确的目标分布（$\alpha=0.8, \gamma=4, c=0.05$ 时加速 $2.80\times$）。
- **繁忙服务器的告诫：** 并行验证只在受内存限制时是"免费"的；在 H100（$I^* \approx 295$）上，任何批次 $b > 295/(\gamma+1) = 59$ 都会变为受计算限制。
:::

::: {.col .fig}
@fig:ch39-tools-speculative-decoding
:::
:::
:::

::: {.slide title="分块预填充、准入控制与运维"}
[Production Reliability]{.kicker}

::: {.cols .vc}
::: {.col}
- **分块预填充：** 把 16K 的长提示词拆成固定的每步预算（例如 $2{,}048$ 词元/步），并捎带上活跃的解码词元，使预填充突发永远不会推高 TPOT。
- **准入、取消与版本共固定：** 队列深度超过 TTFT SLO 时尽早拒绝新到的请求；中止已断开的 HTTP 流；前面加 TLS/认证/限流代理；把 `(model_sha, tokenizer, quant, engine)` 共同固定。
:::

::: {.col .fig .big}
@fig:ch39-tools-chunked-prefill-ops
:::
:::
:::

::: {.slide title="概念检验：KV 缓存、批处理与前缀复用"}
[Check Your Understanding]{.kicker}

用这三个场景检验你的服务系统算术：

1. 在一个检索增强生成（RAG）服务中，共享的 2,000 词元系统提示词之后是从 50 篇文档语料中检索出的 3 篇文档。请求 1 检索到 `[Doc A, Doc B, Doc C]`，请求 2 检索到 `[Doc B, Doc A, Doc C]`。在按块哈希的前缀缓存下，请求 2 复用哪些 KV 块？如何提高缓存命中率？
2. 在为 Qwen3-8B 服务、平均上下文 $n = 2{,}048$、显存预算 $72\text{ GB}$ 的 H100 上，服务强制 $\text{TPOT} \le 20\text{ ms}$ 的 SLO（$b_{\max,\text{SLO}} = 167$）。在 `max_model_len=32768` 的连续分配（$b_{\max,\text{mem}} = 11$）与 PagedAttention（$b_{\max,\text{mem}} = 184$）下，每种情况中约束批次大小的是哪个条件？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 请求 2 只复用**那 2,000 词元的系统提示词**。因为 `Doc B` 位于第 2001 个位置而不是 `Doc A`，从词元 2001 起每个块哈希都改变了。以**规范的 ID 顺序**（`[Doc A, Doc B, Doc C]`）排列被检索的文档，可以在子集共享开头文档时完全复用前缀，代价是放弃按相关性排序的位置偏好。
2. 在**连续预留**下，**内存容量先成为瓶颈**（$11 \ll 167$，GPU 饥饿）。在 **PagedAttention** 下，内存能装下 $184$ 个序列，于是 **$20\text{ ms}$ 的 TPOT 延迟 SLO 在 $b = 167$ 处先成为瓶颈**。
:::
:::

::: {.slide title="概念检验：KV 缓存、批处理与前缀复用（续）"}
[Check Your Understanding]{.kicker}

3. 对草稿代价 $c = 0.05$、接受率 $\alpha = 0.8$、$\gamma = 4$ 个草稿词元的投机解码，相对标准批次为 1 的解码，期望加速比是多少？

::: {.d2l-note .fragment .fade-up}
**答案：**

3. 每轮期望词元数 $= (1 - 0.8^5) / (1 - 0.8)$ $= 0.67232 / 0.2 = \mathbf{3.362\text{ tokens}}$，耗时 $1 + 4(0.05) = \mathbf{1.20\text{ target steps}}$，即 **$\mathbf{2.80\times}$ 的加速**。
:::
:::

::: {.slide title="小结：模型服务系统"}
[Key Takeaways]{.kicker}

| 服务组件 | 物理 / 算法原理 | 生产工程法则 |
| :--- | :--- | :--- |
| **预填充 vs. 解码** | 预填充并行且受计算限制（决定 TTFT）；解码串行且受带宽限制（决定 TPOT） | 用张量核心和前缀缓存优化预填充；用批处理和量化优化解码 |
| **批量解码扩展** | $t(b) = (B_w + b \, n \, B_{\text{kv}}) / \beta$ | 批处理摊薄权重读取 $B_w$，直到 KV 缓存带宽 $b \, n \, B_{\text{kv}}$ 或 TPOT SLO 限制 $b$ |
| **连续批处理** | 在每个解码步淘汰已完成的序列并补充槽位 | 消除静态填充空泡，提高 GPU 槽位占用率 |
| **PagedAttention** | 按需以 16 词元虚拟块分配 KV 缓存 | 消除 $\sim 90\%+$ 的连续预留浪费，把并发批次容量扩大 $> 10\times$ |
| **前缀缓存** | 在链式块哈希匹配时跨请求复用 KV 块 | 把静态系统提示词和规范上下文放在动态时间戳或用户查询*之前* |
| **有效产出与准入** | 过载使队列膨胀，goodput 崩溃而原始吞吐量依然很高 | 使用分块预填充、基于 TTFT 的早期准入控制和客户端取消传播 |
:::
