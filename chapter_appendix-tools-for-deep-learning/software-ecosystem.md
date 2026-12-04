# 生态系统
:label:`sec_software_ecosystem`

本书中的大多数模型都是从零开始训练的，数据是 Fashion-MNIST 或《时光机器》(*The Time Machine*)，因此每一步都保持可见。真实的项目很少这样起步。它从别人的工作起步：一个预训练的 checkpoint、一个公开数据集、一篇论文随文发布的代码。假设你想要一个能给一家小公司的客服工单分类的模型。在 Hugging Face Hub 上搜索文本分类器会返回超过十万个候选，每个都有下载量，许多还带有模型卡和基准分数。你应该先试哪一个？它报告的分数在你的工单上能成立吗？还有，你明年加载的模型会是你今天评估的那个吗？

这些问题关乎证据与身份，而非训练。回答它们意味着像软件工程师对待依赖项那样对待外部工件：在社区存放它们的地方找到它们，用你自己任务上的测量结果而不是仅凭排行榜来评判它们，并记录你使用的版本及其许可证。没有这份记录，结果就无法复现。一个善意下载的 checkpoint 也可能在你机器上执行代码——除非先检查它的文件格式。本节紧接硬件各节，因为模型的选择与机器的选择相互制约。我们先看模型、数据集和论文在哪里能找到，再看如何阅读基准测试和排行榜，然后看几个能让从业者保持信息灵通的信源，最后看如何对下载的内容做版本固定、检查与许可。

## 模型、数据与论文的来源

### 模型

截至 2026 年 11 月，[Hugging Face Hub](https://huggingface.co/models) 列出的公开模型超过三百万个。每个模型存放在一个 Git 仓库中，带有一张模型卡，并与本书使用的库集成。流行度并不等于适用性，所以要按任务搜索，查看更新时间与下载量，并阅读模型卡。还有几个来源可以补充这个 Hub：

* [ModelScope](https://modelscope.cn/)，阿里巴巴的模型中心，托管着中文开放模型生态的很大一部分，截至 2026 年 11 月已有超过 28 万个模型。
* [Kaggle Models](https://www.kaggle.com/models) 托管经过筛选的权重，并接入 Kaggle 的竞赛与 notebook 基础设施（:numref:`sec_hosted_notebooks`）。
* [Ollama 库](https://ollama.com/library)是一份简短的精选列表，其中的模型已打包为可在本地运行时使用（:numref:`sec_model_serving`）。
* [`timm`](https://huggingface.co/timm) 提供了广泛的视觉骨干网络集合，而 [Civitai](https://civitai.com/) 托管社区生成的图像生成 checkpoint 和 LoRA 适配器。

### 数据集

[Hugging Face Datasets](https://huggingface.co/datasets)（截至 2026 年 11 月有一百多万个公开数据集）和 [Kaggle](https://www.kaggle.com/datasets) 覆盖了大多数监督学习的需求。对于预训练规模的文本，其谱系从原始的 [Common Crawl](https://commoncrawl.org/) 出发，经过一层层过滤衍生。[FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) 在 2024 年发布时持有 15 万亿个 token，后续版本加入更新的爬取数据后超过 18.5 万亿；多语言的 FineWeb2 则把同一套流程应用到 1000 多种语言上。FineWeb 如今是预训练常用的开放基线，扮演着 C4 在 2019 年随 T5 发布后所扮演的角色。对于图文对，[DataComp](https://www.datacomp.ai/) 提供了 LAION 之外的另一种选择，强调受控的数据集构建与评估。较老和特别大的语料库有时只能通过 [Academic Torrents](https://academictorrents.com/) 获取。无论来源如何，数据集都有版本、许可证和已被记录的失效模式，正如模型一样。采用一个数据集之前，先阅读它的文档。

### 论文与代码

新工作首先出现在 [arXiv](https://arxiv.org/list/cs.LG/recent) 上。[Hugging Face Papers](https://huggingface.co/papers) 每天整理一份首页，并把论文与其代码关联起来。当多年充当“论文到代码与基准”索引的 Papers with Code 于 2025 年 7 月关闭时，它接过了这个角色；旧网址现在重定向到那里，其历史数据以一份冻结的[存档](https://github.com/paperswithcode/paperswithcode-data)存续。这段插曲提醒我们：不要让项目依赖单一的外部索引。[Semantic Scholar](https://www.semanticscholar.org/) 和 [alphaXiv](https://www.alphaxiv.org/) 有助于搜索与讨论。发布的代码通常在 GitHub 上，那里的 issue 历史、最近的提交和他人报告的复现结果都是论文之外的证据。

## 基准测试与排行榜

排行榜按一项测量给模型排序，而项目需要的是一个在另一项测量——它自己的任务——上表现良好的模型。静态基准还会老化：模型把它刷到饱和，或者它的题目泄漏进训练数据。两次退役同时展示了这两种情况。Open LLM Leaderboard 曾对一万多个开放模型运行固定的基准，在模型把这些基准刷到饱和后，它于 2024 年更换了基准，并于 2025 年退役。2026 年 2 月，OpenAI 停止报告 SWE-bench Verified——一组供编码智能体使用的真实 GitHub issue——理由是数据污染以及会拒绝正确修复的测试用例，并推荐改用更难的 [SWE-bench Pro](https://labs.scale.com/leaderboard/swe_bench_pro)。因此，模型选择要综合多种证据：

* [Arena](https://arena.ai/)，前身为 LMArena 和 Chatbot Arena，按盲测的两两人类偏好为模型排序。它测量的是该网站的用户平均偏好什么，这可能与目标任务所需要的不同。
* [LiveBench](https://livebench.ai/) 通过定期发布新题并扣留最新的一批来限制污染。
* 面向能力的基准（如面向编码智能体的 [SWE-bench](https://www.swebench.com/)）遵循“一种能力一个基准”的模式；数学、长上下文和安全各有自己的基准。
* [Artificial Analysis](https://artificialanalysis.ai/) 跨模型和提供商测量质量、价格与延迟。
* [OpenRouter 排行榜](https://openrouter.ai/rankings)按客户发送给模型的 token 数量为模型排序，这是一种显示性偏好，当它与质量排行榜不一致时最有启发意义。

列好候选名单后，从目标任务构建一个小型评估集，并在其上运行每个候选模型。在目标任务上，排行榜上相邻的模型之间的差距常常远大于它们的排行榜分数之差，而且次序也不尽相同。本书通篇使用的评估纪律（留出数据、有意义的基线、误差分析）同样适用于*选择*模型，正如它适用于训练模型。

## 信息来源

新模型、新论文和新工具每天涌现，没有人能读完每一条公告。一小份经过刻意挑选的信源集合比持续不断的信息流更容易判断。截至 2026 年 11 月，一套可行的组合是：

* [r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/)，一个报告开放权重发布、量化方案、硬件测量和复现尝试的社区。
* Hugging Face Papers 的每日精选，而不是 arXiv 每天收到的数百篇论文。
* 一份时事通讯，例如 Andrew Ng 的 [*The Batch*](https://www.deeplearning.ai/the-batch/)、Jack Clark 的 [*Import AI*](https://importai.substack.com/)，或 Sebastian Raschka 的 [*Ahead of AI*](https://magazine.sebastianraschka.com/)。
* 面向系统领域的 [GPU MODE](https://github.com/gpu-mode/lectures) 讲座与社区，以及面向开放研究的 [EleutherAI 社区](https://www.eleuther.ai/community)。

社交媒体是实验室发布结果的地方。用它来发现结果，引用时则请引用论文或模型卡。本章导言（:numref:`chap_appendix_tools`）列出了长篇参考文献。

## 管理外部工件

### 固定修订版本

一个模型不只是它的权重。分词器、预处理、配置、许可证和修订版本共同决定了一个结果能否复现（:numref:`fig_tools_model_artifact`）。

![一个可复用的模型工件由配置、权重、预处理、文档和一个不可变的修订版本组成。](../img/tools-ecosystem-artifact.svg)
:label:`fig_tools_model_artifact`

Hub 仓库是 Git 仓库，当所有者推送提交时，`main` 分支就会移动。要在明天加载同样的文件，请下载一个具体的提交：

```text
from huggingface_hub import snapshot_download

path = snapshot_download(
    repo_id="organization/model-name",
    revision="0123456789abcdef",          # an immutable commit, not main
    allow_patterns=["*.json", "*.safetensors"],
)
```

一份小小的清单（manifest）显式记录模型的身份。在生产环境中，再加上文件哈希、库版本和一条评估记录：

```{.python .input #software-ecosystem-manifest}
from dataclasses import asdict, dataclass
import json

@dataclass(frozen=True)
class Artifact:
    repository: str
    revision: str
    task: str
    license: str
    parent: str | None = None

artifact = Artifact(repository="organization/model-name",
                    revision="0123456789abcdef",
                    task="text-generation", license="apache-2.0")
print(json.dumps(asdict(artifact), indent=2))
```

同样的固定也适用于*衍生*工件。一个 LoRA 适配器若不记录其基模型的修订版本就是不完整的；一次量化转换（GGUF 或 AWQ，见 :numref:`sec_model_serving`）是一个新工件，它对源模型的数值保真度必须经过检查。`Artifact` 的 `parent` 字段记录的就是一个衍生工件由之而来的那个工件。

### 安全与许可证

一个下载来的模型是你软件供应链的一个输入，带着与任何第三方库相同的安全与许可问题：

* 优先使用 **safetensors**——一种只存放张量的容器格式。基于 pickle 的旧式 checkpoint 在加载时可以执行任意代码。Hub 会扫描这类文件中的已知恶意模式，这降低了风险，但并未消除它。
* `trust_remote_code=True` 会在你的机器上运行来自仓库的 Python 代码。请阅读并固定那段代码，且只在架构确实需要时才使用该标志。
* “开放”涵盖的许可证范围很广：宽松的 Apache 或 MIT 权重、带商业阈值的可接受使用许可证、仅限研究的发布，以及需要按账户接受其条款的门控模型。记录固定修订版本的许可证，因为一个仓库可能在修订版本之间更换许可证。
* Hub 客户端会缓存下载的每个文件，`~/.cache/huggingface` 里积累几十到几百 GB 很常见。`hf cache ls` 列出缓存，`hf cache rm` 删除一个仓库或修订版本，`hf cache prune` 删除不再被任何分支或标签指向的修订版本，以及未完成的下载。

养成这些习惯后，从一个 hub 上找到的模型就成了一个你可以为之辩护、复现和审计的依赖项。这些习惯不能回答的问题是：这个模型对你的任务是否足够好；只有在你自己的数据上做的评估才能回答，而下面的练习会展示这样一次评估必须有多大，才能区分两个模型。

## 小结

预训练模型、数据集和论文主要在 Hugging Face Hub 及其互补平台以及 arXiv 上找到。偏好排名、抗污染基准、面向能力的基准与价格—延迟数据各自测量的东西不同，而且基准会随着模型饱和或记住它们而退役，因此没有任何单一排行榜能一锤定音。模型的选择立足于一个从你自己的任务构建的小型评估，并带有误差棒。每个外部工件都是一条供应链依赖：固定它的修订版本，优先使用 safetensors，审查远程代码，并记录它的许可证与父工件。

## 练习

1. **Arena 上的评分差距。** Arena（前身 LMArena）将 :numref:`sec_regularized` 中的 Bradley–Terry 模型拟合到两两投票上
   :cite:`Chiang.Zheng.Sheng.ea.2024`，并以 Elo 分制报告分数。忽略平局，模型 A 以概率
   $$P(A \succ B) = \frac{1}{1 + 10^{-(R_A - R_B)/400}},$$
   击败模型 B，其中 $R_A$ 和 $R_B$ 是报告的分数。
    1. 对分差 $R_A - R_B$ 为 10、20、50、100 分的情形分别计算这一概率。
    1. 在 $R_A = R_B$ 处对 $P(A \succ B)$ 做线性化，证明：由两个实力相近的模型之间的 $v$ 次独立投票估计出的分差 $R_A - R_B$，其标准误约为 $347/\sqrt{v}$ 分。要使 20 分的分差落在距离零两个标准误之外，需要多少次投票？
    1. 在全部投票上模型 A 领先模型 B 20 分。而在与你的任务相似的提示词上投出的 10% 票中，B 赢了 60%。A 在其余投票中的胜率是多少？这个结果对在 A 与 B 之间做选择意味着什么？
   :exlabel:`ex_software-ecosystem-rating-gaps`

1. **修订版本固定了什么。** 一个 Hugging Face 仓库可以通过 `main` 分支、诸如 `v1.0` 的标签、诸如 `refs/pr/3` 的 pull-request ref，或 40 个字符的提交哈希来寻址。
    1. 这些标识符中哪些始终指向同样的文件，哪些明天可能指向不同的文件？每个标识符由谁可以移动？数据集仓库的寻址方式相同，且 `HuggingFaceFW/fineweb` 把每个更早的版本保存在以其命名的分支中，例如 `v1.3.0`。训练清单应当记录该数据集的哪个标识符？
    1. 一个仓库的固定提交中有一个 `config.json`，其 `auto_map` 条目为
       `"AutoModelForCausalLM": "other-org/shared-code--modeling.MyModel"`。
       在 `trust_remote_code=True` 下，`transformers` 会从仓库 `other-org/shared-code` 导入
       `modeling.py`。阅读
       `transformers/dynamic_module_utils.py` 中的
       `get_class_from_dynamic_module`。当你只随提交传入 `revision` 时，运行的是哪个修订版本的
       `modeling.py`？因此清单必须记录什么？
    1. 说出三个位于所有相关仓库之外、却在每个仓库都固定到提交时仍会改变已加载模型输出的输入。

1. [code] **加载即执行。** Python 的 `pickle` 通过调用对象的 `__reduce__` 方法返回的可调用对象及其参数来重建对象。
    1. 编写一个类，其 `__reduce__` 返回
       `(print, ("code ran during load",))`。用 `torch.save` 把一个实例连同
       一个张量一起存进字典，然后加载该文件两次：一次用默认参数，一次用
       `weights_only=False`。每种情况下会发生什么？仓库 `openai-community/gpt2`（它还包含
       `model.safetensors`、`tf_model.h5` 和 `flax_model.msgpack`）中的哪个文件由同样的反 pickle 机制读取？
    1. 在 `weights_only=True` 下，`torch.load` 仍会解释 pickle
       操作码流，但只允许白名单中的类和函数。在 PyTorch 2.5.1 及更早版本中，这一限制可以被绕过，从而加载一个精心构造的文件即可执行任意代码
       (CVE-2025-32434)。为什么 safetensors 加载器不需要这样的白名单？从你不信任的仓库加载一个 safetensors 模型时还剩哪些风险？

1. [extended] **面向任务的模型选择。** ● 选一个你熟悉的任务，例如回答你所在领域的客服问题，或从你经手的文档中抽取字段。
    1. 使用 Arena 或 LiveBench、一个覆盖你的任务所需能力的基准，以及 Artificial Analysis，列出三个候选模型。这些排名在哪里不一致？用各排行榜所测量的内容解释每一处不一致。
    1. 从你的任务构建一个评估集。用 :numref:`subsec_mdl-paired-comparisons` 的配对比较标准误分析，
       针对“会改变你的选择的最小准确率之差”来确定它的规模。加入一个随机基线和一个简单启发式基线，例如最频繁答案或关键词匹配。
    1. 在该集合上运行候选模型与基线。报告每个分数及其标准误，以及每两个模型之差及其配对标准误。哪些差异是可分辨的？你的排名与排行榜一致吗？

    *改编自 Chip Huyen,
    [Machine Learning Systems Design](https://huyenchip.com/machine-learning-systems-design/design-a-machine-learning-system.html),
    "Model selection"。*
   :exlabel:`ex_software-ecosystem-pick-task-you-care`

1. [code] **从零实现一个张量容器。** ● 一个 safetensors 文件由一个 8 字节无符号小端整数 $N$、一个 $N$ 字节的
   UTF-8 JSON 头部和一个字节缓冲区组成。头部把每个张量名映射到它的 `dtype`（如 `"F32"` 或 `"I64"`）、它的 `shape`，以及它的
   `data_offsets`——相对缓冲区起点的字节位置对 `[begin, end)`。一个可选键 `__metadata__` 把字符串映射到字符串。张量以小端字节序和行主序存储。
    1. 只用 `json`、`struct` 和 `numpy`，为 NumPy 数组字典编写 `save_tensors(path, tensors, metadata)` 和
       `load_tensors(path)`。检查一次往返能复现这些数组。如果安装了 `safetensors` 包，还要检查 `safetensors.numpy.load_file` 能读你的文件。
    1. 给 `load_tensors` 加一个参数，使其通过 `np.memmap` 加载单个指定张量而不读取缓冲区的其余部分。
    1. 使用两次 HTTP range 请求，只读取 `openai-community/gpt2` 在修订版本
       `607a30d783dfa663caf39e06633721c8d4cfcd7e` 下 `model.safetensors` 的头部，并根据形状统计存储值的数量。
       为什么该计数超过 GPT-2 small 的 1.24 亿个参数？
    1. 列出加载器在信任一个来自未知来源的头部之前必须执行的检查。为每项检查构造一个违反它的畸形文件，并确认你的加载器全部拒绝。

[Discussions](https://d2l.discourse.group/t/36845)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §39.5]{.kicker}

生态系统：预训练模型、数据集、排行榜与供应链安全<br>**model hubs · FineWeb & DataComp · 基准污染 · Arena Elo · 提交固定 · safetensors vs. pickle · 许可**
:::
:::

::: {.slide title="外部工件是供应链依赖"}
[Motivation]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 发现与领域选择：** 在 300 万+ 公开 checkpoint 中列出候选名单，并验证排行榜分数在你的领域数据上是否成立。
- **2. 位级一致与可复现性：** 锁定权重、配置和分词器确切的 40 字符 Git 提交 SHA，使六个月后的运行保持一致。
- **3. 安全与合规：** 使用 `safetensors` 防止 pickle RCE 攻击，并在部署前核实该提交的许可条款。
:::

::: {.col .fig .big}
@fig:ch39-tools-artifact-supply-chain
:::
:::
:::

::: {.slide title="社区在哪里托管模型与权重"}
[Model Repositories]{.kicker}

::: {.cols .vc}
::: {.col}
- **基础与全球模型中心：** Hugging Face Hub（300 万+ 个带 Git 的仓库，含 `safetensors` 与模型卡）和 ModelScope（28 万+ 个模型）。
- **托管与本地推理目录：** Kaggle Models 直接挂载在 `/kaggle/input` 下无需下载，而 Ollama 打包了量化 GGUF 权重 + 聊天模板。
- **领域集合：** `timm` 标准化了 PyTorch 视觉骨干网络，Civitai 托管扩散模型适配器。
:::

::: {.col .fig .big}
@fig:ch39-tools-model-hubs-map
:::
:::
:::

::: {.slide title="开放数据集与网络规模预训练谱系"}
[Data Repositories]{.kicker}

::: {.cols .vc}
::: {.col}
- **网络规模文本预训练谱系：** 原始 Common Crawl WARC �档 $\to$ 过滤后的 **C4**（T5，2019）$\to$ **FineWeb**（$15\text{T}\to 18.5\text{T+}$ 去重 token）与 **FineWeb2**（$1{,}000+$ 种语言）。
- **监督与多模态语料库：** HF/Kaggle Datasets 提供 Arrow 流式读取，**DataComp** 策展可审计的图文对，Academic Torrents 分发多 TB 存档。
:::

::: {.col .fig .big}
@fig:ch39-tools-pretraining-lineage
:::
:::
:::

::: {.slide title="追踪论文、代码与复现"}
[Research Discovery]{.kicker}

::: {.cols .vc}
::: {.col}
- **首要发现渠道：** **arXiv**（`cs.LG`、`cs.CL`、`cs.CV`）、**Hugging Face Papers**（把预印本直接链接到权重、数据集与 GitHub 代码），以及 **Semantic Scholar / alphaXiv**。
- **Papers with Code 的教训（2025 年 7 月关闭）：** 中心化基准索引可能关闭——绝不要让你的构建或评估流水线依赖单一外部站点的存续。
:::

::: {.col .fig .big}
@fig:ch39-tools-papers-to-code
:::
:::
:::

::: {.slide title="静态排行榜为何老化与饱和"}
[Benchmark Decay]{.kicker}

::: {.cols .vc}
::: {.col}
- **三种老化机制（古德哈特定律）：** 网络爬取数据中的测试集污染、跨越数千次 checkpoint 合并的选择性过拟合，以及在有缺陷的单元测试上的天花板饱和。
- **标志性退役：** 静态的 **Open LLM Leaderboard** 在任务饱和后于 2025 年退役，**SWE-bench Verified** 则被抗污染的 **SWE-bench Pro** 取代（2026 年 2 月）。
:::

::: {.col .fig .big}
@fig:ch39-tools-benchmark-decay
:::
:::
:::

::: {.slide title="五类互补的模型证据"}
[Evaluating Candidates]{.kicker}

::: {.cols .vc}
::: {.col}
- **人类偏好与动态测试：** **Arena**（`arena.ai`）测量盲测的两两人类偏好（Elo），而 **LiveBench** 轮换扣留的客观题以击败污染。
- **能力、经济性与流量：** 综合领域能力套件（SWE-bench Pro）、**Artificial Analysis**（质量 vs. tok/s 与 $\$/\text{M}$ token）以及 **OpenRouter** 生产 token 流量。
:::

::: {.col .fig .big}
@fig:ch39-tools-five-evidence-types
:::
:::
:::

::: {.slide title="两两 Arena 评分的统计可分辨性"}
[Bradley-Terry Elo Math]{.kicker}

::: {.cols .vc}
::: {.col}
$$P(A \succ B) = \frac{1}{1 + 10^{-\Delta R/400}}, \qquad \text{SE} \approx \frac{347}{\sqrt{v}}$$

- **样本量要求：** 一个 $+20$ Elo 分差（$52.9\%$ 胜率）仅要达到 $2\,\text{SE}$，就需要 **$v \ge (347/10)^2 \approx 1{,}204$ 次正面对决投票**。
- **领域混合反转：** 一个全局领先 $+20$ Elo 的模型，在与你的领域任务匹配的 $10\%$ 提示词上仍可能**$40\%\text{--}60\%$ 落败**。
:::

::: {.col .fig}
@fig:ch39-tools-arena-elo-resolution
:::
:::
:::

::: {.slide title="面向任务的评估纪律"}
[Selecting for Your Domain]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 列出 3–4 个候选：** 按许可证、参数量和 VRAM/延迟上限过滤公开排行榜。
- **2. 确定配对领域评估集的规模：** 采样真实工作流输入，用配对标准误 $\text{SE} = \sqrt{(p_{10} + p_{01})/n}$ 确定 $n$，并纳入平凡基线 + 快速启发式基线。
- **3. 检查不一致对：** 在交付之前审计模型 A $\neq$ 模型 B 的样本。
:::

::: {.col .fig .big}
@fig:ch39-tools-domain-eval-pipeline
:::
:::
:::

::: {.slide title="可复现模型工件的剖析"}
[Artifact Identity]{.kicker}

一个"模型"从来不只是权重张量文件——复现其预测需要把五个相互耦合的组件锁定在一个不可变的修订版本上：

::: {.cols .vc}
::: {.col}
- **1. 配置（`config.json`、`generation_config.json`）：** 架构超参数、RoPE 缩放，以及默认采样/停止 token。
- **2. 权重（`*.safetensors`）：** 处于精确数值 dtype 或量化格式的张量参数。
- **3. 预处理与分词器（`tokenizer.json`、聊天模板）：** 词表合并、特殊 token ID，以及 system/user 角色格式化。
- **4. 文档与许可证（`README.md`、`LICENSE`）：** 预期用途、评估结果，以及该修订版本上的法律条款。
- **5. 不可变修订版本（40 字符 Git SHA）：** 在同一时间点锁定前四个组件。
:::

::: {.col .narrow}
![](../img/tools-ecosystem-artifact.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="固定不可变修订版本并记录清单" layout="tight"}
[Dependency Locking]{.kicker}

Hub 仓库是 Git 仓库：`main` 分支、版本标签（`v1.0`）或 pull-request ref（`refs/pr/3`）都可能在明天被仓库所有者移动或强推。

::: {.cols .vc}
::: {.col}
- **固定 40 字符提交 SHA：**
  ```python
  path = snapshot_download(
      repo_id="organization/model-name",
      revision="0123456789abcdef...", # 40-char SHA
      allow_patterns=["*.json", "*.safetensors"],
  )
  ```
- **用 `parent` 记录谱系：** 一个 LoRA 适配器或量化 GGUF/AWQ 导出，若不记录其基模型的确切 `parent` 提交 SHA 就是不完整的。
:::

::: {.col .fig}
@!software-ecosystem-manifest
:::
:::
:::

::: {.slide title="固定不可变修订版本并记录清单（代码）" layout="tight"}
[Dependency Locking]{.kicker}

@-software-ecosystem-manifest

:::

::: {.slide title="Checkpoint 安全：pickle 攻击 vs. safetensors"}
[Safe Deserialization]{.kicker}

::: {.cols .vc}
::: {.col}
- **旧式 `pickle` checkpoint（`.bin` / `.pt`）为何危险：** `pickle` 是一台栈式虚拟机，其 `__reduce__` 操作码在加载时调用任意 Python 可调用对象，因此加载它（如 `torch.load(..., weights_only=False)`）即运行任意代码；甚至 `weights_only=True` 的白名单也曾被绕过（**CVE-2025-32434**）。
- **`safetensors` 为何构造上安全：** 它存储一个 8 字节头部大小、一个纯 UTF-8 JSON 头部（`dtype`、`shape`、`[begin, end)` 偏移）和平铺的张量字节——零可执行操作码，并支持即时零拷贝 `mmap`。
:::

::: {.col .fig .big}
@fig:ch39-tools-pickle-vs-safetensors
:::
:::
:::

::: {.slide title="审计远程代码、许可证与本地缓存膨胀"}
[Supply-Chain Operations]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. `trust_remote_code=True` 与 `auto_map`：** 会执行仓库的 `.py` 文件；若 `config.json` 引用一个外部代码仓库，请**同时**固定两个提交 SHA。
- **2. 固定 SHA 处的许可证：** 区分 Apache-2.0/MIT 与自定义可接受使用上限（MAU 限制）或非商业的 CC-BY-NC 权重。
- **3. 缓存磁盘卫生：** 用 `hf cache ls`、`hf cache rm` 和 `hf cache prune` 检查并清除 `~/.cache/huggingface` 中的陈旧 blob。
:::

::: {.col .fig .big}
@fig:ch39-tools-remote-code-audit
:::
:::
:::

::: {.slide title="经营一份高信噪比的信息食谱"}
[Staying Current]{.kicker}

在每天数百篇预印本和模型上传的洪流中，用一小组可验证的一手信源取代持续的社交媒体刷屏：

::: {.cols}
::: {.col}
- **每日与每周的科研策展：**
  - **Hugging Face Papers：** 每日由社区策展、直接链接到代码与权重的预印本。
  - **一份技术通讯：** 例如 Sebastian Raschka 的 *Ahead of AI*、Jack Clark 的 *Import AI*，或 Andrew Ng 的 *The Batch*。
:::

::: {.col}
- **系统、内核与实证检验：**
  - **`r/LocalLLaMA` 与 `llama.cpp` 讨论：** 真实世界的量化测试、吞吐数字与复现报告。
  - **GPU MODE 与 EleutherAI：** 深入的内核讲座、分布式训练复盘与开放预训练研究。
- **引用规则：** 用公告做发现，但引用时永远核实并引用原始论文、数据表或模型卡。
:::
:::
:::

::: {.slide title="概念检查：排行榜、固定与安全"}
[Check Your Understanding]{.kicker}

用这三个问题检验你的供应链与评估判断：

1. 两个模型在 Arena 排行榜上经 $v = 400$ 次正面对决投票后相差 $15$ Elo 分。这一差异在统计上显著吗？
2. 你的流水线中每个仓库都固定到 40 字符提交 SHA，并加载 `model.safetensors`。说出三个在 Hub 仓库*之外*、却仍会让模型输出跨机器改变的因素。
3. 你检查 `openai-community/gpt2`（GPT-2 small，$124\text{M}$ 参数）的 `safetensors` 头部，把文件中的张量形状求和，得到约 $\sim 137\text{M}$ 个值。为什么文件头部的总和超过 $124\text{M}$？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **不显著。** 在 $v = 400$ 次投票下，标准误为 $\text{SE} \approx 347 / \sqrt{400} = 17.35$ Elo 分。$15$ 分的分差距零不足 $1\,\text{SE}$（完全在抽样噪声之内）。
2. (i) **推理引擎/内核版本与硬件浮点结合顺序**（CUDA/cuBLAS/vLLM 版本、GPU 架构、改变归约顺序的 batch size）；(ii) **system prompt / 聊天模板包装或运行时时钟/工具输出**；(iii) **未设种子或依赖硬件的 PRNG 采样**（`temperature > 0`）。
3. 文件还存储非参数缓冲区：12 层中每层的形状为 $1 \times 1 \times 1024 \times 1024$ 的因果注意力掩码 `attn.bias`（$12 \times 1024^2 \approx 12.6\text{M}$ 个值）。把它们加到 124.4M 参数上，正好得到头部的总和。
:::
:::

::: {.slide title="小结：遨游开源生态系统"}
[Key Takeaways]{.kicker}

| 生态系统环节 | 常见失效模式 | 工程最佳实践 |
| :--- | :--- | :--- |
| **模型与数据集发现** | 按总下载量或社交媒体热度挑选 | 按任务、许可证、时效和架构匹配过滤；阅读模型卡与数据集卡 |
| **排行榜解读** | 把单一静态排行榜当作真值 | 用 Arena、LiveBench、能力套件、Artificial Analysis 与 OpenRouter 流量做三角验证 |
| **模型选择** | 不经领域测试就部署排行榜冠军 | 构建面向任务的评估集，用配对标准误确定规模，并与简单基线比较 |
| **版本可复现性** | 加载 `revision="main"` 或浮动的版本标签 | 固定不可变的 40 字符 Git 提交 SHA，并在冻结的清单中记录 `parent` 谱系 |
| **Checkpoint 安全** | 加载不受信任的 pickle `.bin` / `.pt` 文件或未经检查的远程代码 | 要求 `safetensors`，对所有被引用仓库中任何 `trust_remote_code=True` 模块进行审计并固定 |
| **许可证与磁盘卫生** | 以为"开放权重"就等于 Apache-2.0；用缓存 blob 塞满磁盘 | 记录确切固定提交的许可证，并用 `hf cache prune` 清理 `~/.cache/huggingface` |
:::

