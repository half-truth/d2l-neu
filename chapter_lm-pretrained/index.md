# 使用预训练语言模型
:label:`chap_lm_pretrained`

如今，你已经能从零构建一个语言模型。在 :numref:`sec_gpt` 中，我们
在几百兆字节的维基百科上训练了一个小型 GPT，还用我们
手工编写的名称映射，把 GPT-2 发布的权重加载进了同一个类
(:numref:`subsec_gpt-loading`)。这两者都不是任何人会去咨询的模型。
人们真正会去咨询的模型，训练所用的文本和机器
超过我们任何人所能掌握的。本书很少有读者会训练这样的模型。
但人人都可以下载一个。

这改变了工作的性质。自 2019 年以来，一个共享库和
公开的权重仓库使预训练模型成为通常的起点，
工作的重心从训练转向了检验和测量。我们下载了
什么？它在我们的机器上计算出的，是否与其作者在
其机器上计算出的相同？当一个模型比另一个模型高出
两个点，这是模型之间的差异吗？这些问题看似只是琐碎的家务，
可结果恰恰在这里出错。事实证明，一个分数属于
一个模型，连同一个提示、一条读取答案的规则和
一组问题样本。本部分之后的每一章都比较两个分数，
或是微调模型及其基座模型，或是压缩模型与原模型，
而本章为此构建测量工具。

本章有三个部分。第一部分打开一个检查点:
:numref:`sec_lm_hf_models` 读取其文件，直到仅凭配置
就能解释其权重字节数和缓存字节数、并给出其速度上界，
而 :numref:`sec_lm_d2l_checkpoint` 在本书自己的
代码中运行同样的张量，这迫使我们说明两个正确的程序能够多么
紧密地达成一致。第二部分按分数产生的顺序把分数拆开来看：提示
(:numref:`sec_lm_prompting`)、把输出变成数字的
规则 (:numref:`sec_lm_scoring`)，以及说明一个差异是否
能在另一组问题上存活的误差条，在没有
标准答案时让模型充当裁判 (:numref:`sec_lm_eval_suites`)。第三部分从
两侧审视一个模型。手握权重，我们可以覆写一个激活值并
观察发生了什么变化，这正是检验关于模型内部的
论断的方式 (:numref:`sec_lm_interpretability`)。最大的模型我们
根本无法完全装下，而 :numref:`sec_lm_api` 追问当只返回
文本时还能测量什么。

本章中的每个模型都保持其发布时的权重。
微调留待 :numref:`chap_lm_finetuning`，
配置文件所示之外的架构留待 :numref:`chap_lm_architectures`，
而服务引擎留待 :numref:`chap_lm_serving`。把文本
变为向量的模型与检索，紧随其后出现在 :numref:`chap_lm_encoders`。
关于许可证、版本固定和硬件选择，我们指向 Tools
附录 (:numref:`sec_software_ecosystem`, :numref:`sec_hardware_buyers`)。

我们假定已掌握 :numref:`chap_transformers` 中的 Transformer 及其键--值
缓存 (:numref:`sec_kv-cache`)，并对置信区间有初步了解。我们在一块配有 24 GB
内存的 GPU 上运行这些笔记本，但没有一本需要它。那些耗时的
计算已经做过一次，并随本书一同发布。每个笔记本下载
它们的结果，重复廉价的测量，在没有 GPU 时退回到更小的
模型或更少的样本，并说明这一点。有一本笔记本在任何机器
上都是一段录像。:numref:`sec_lm_api` 的请求要花钱，且无法
精确重复，所以它的单元格重放一个特定日期会话的
响应。

```toc
:maxdepth: 2

hf-models
d2l-checkpoint
prompting
scoring
eval-suites
interpretability
api
```

## 资源与延伸阅读 {.unnumbered}

以下资源配合本章各节，每一项都标明
它所配合的章节。所有资源均可在网上免费获取。
如果你只读三篇，请读 Miller 关于误差条的短文、
Heimersheim 和 Nanda 关于激活修补（patching）的指南，以及 He 关于
非确定性的文章。本章没有延伸阅读笔记本：微调、
架构、服务和检索这些被略去的主题，在本部分
各有自己的章节。

**课程**

- [Hugging Face LLM Course, chapter 2](https://huggingface.co/learn/llm-course/chapter2/1) 是 Transformers 接口的一次巡礼。如果 :numref:`sec_lm_hf_models` 中的加载调用和 `Auto` 类对你来说很陌生，请先读它。
- [Stanford CS336: Language Modeling from Scratch](https://cs336.stanford.edu/) 有关于评估的讲座，养成报告固定了什么的习惯，这正是 :numref:`sec_lm_scoring` 的约定表格和 :numref:`subsec_lm_reproduce_protocol` 的报告卡背后的习惯。
- [Stanford CS224N: Natural Language Processing with Deep Learning](https://web.stanford.edu/class/cs224n/) 布置了关于语言模型基准测试与评估的作业，是 :numref:`sec_lm_scoring` 和 :numref:`sec_lm_eval_suites` 的课程侧对应物，其关于可解释性的客座讲座与 :numref:`sec_lm_interpretability` 相呼应。
- [CMU 11-711: Advanced Natural Language Processing](https://cmu-l3.github.io/anlp-spring2026) 和 [Berkeley CS288](https://cal-cs288.github.io/sp26) 各有一讲关于实验设计和人工标注，两者都要求学生复现一个已发表的结果，这正是 :numref:`subsec_lm_reproduce_protocol` 在一个数字上走完的任务。
- [ARENA](https://github.com/ARENA-education/ARENA_materials) 是一套编程练习课程，其关于 Transformer 可解释性的章节更深入地讨论激活修补、稀疏自编码器和转向。:numref:`sec_lm_interpretability` 在精神上追随它，只用一个已发布模型和朴素的钩子。

**提示与评估**

- Lilian Weng 的 [Prompt Engineering](https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/) 综述了小样本提示、样例的选择与排序，以及 :numref:`subsec_lm_calibration` 的校准意在消除的标签偏差。:numref:`sec_lm_prompting` 在两个检查点上测量这些效应。
- [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) 是许多开放模型已发表分数背后的程序，其作者的 [Lessons from the Trenches on Reproducible Evaluation of Language Models](https://arxiv.org/abs/2405.14782) 解释了它的设计。:numref:`sec_lm_scoring` 逐项复现它的分数，而 :numref:`subsec_lm_protocol_example` 借用它的协议用于 GSM8K。
- [OLMES](https://aclanthology.org/2025.findings-naacl.282/) 是一项固定提示格式、示范选择和多项选择分数归一化的标准，即 :numref:`sec_lm_scoring` 一次只改变一个的那些决策。
- Evan Miller 的 [Adding Error Bars to Evals](https://arxiv.org/abs/2411.00640) 阐述了语言模型评估的标准误、配对差异、聚类问题和功效。它是 :numref:`sec_lm_eval_suites` 的统计学浓缩，在该节使用自助法的地方给出公式。
- [NeurIPS 2024](https://neurips.cc/virtual/2024/tutorial/99524) 和 [ICML 2024](https://icml.cc/virtual/2024/tutorial/35227) 上的语言模型评估教程综述了该领域的基准测试和方法，构成 :numref:`subsec_lm_benchmark_lifecycle` 的背景。
- Hamel Husain 的 [Your AI Product Needs Evals](https://hamel.dev/blog/posts/evals/) 从一个真实产品的失败中构建一小套测试，即实践者所保持的 :numref:`subsec_lm_dev_reporting` 的开发套件。

**移植与可解释性**

- Sebastian Raschka 的 [Qwen3 from scratch](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/11_qwen3) 用纯 PyTorch 写出 :numref:`sec_lm_d2l_checkpoint` 的模型并加载发布的权重，是可与我们的实现并列的第二个独立移植。
- [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens) 为许多模型提供激活值的记录和覆写。:numref:`sec_lm_interpretability` 的 `d2l.intervene` 把同样的操作为一个模型写出来。
- Stefan Heimersheim 和 Neel Nanda 的 [How to Use and Interpret Activation Patching](https://arxiv.org/abs/2404.15255) 讨论 :numref:`subsec_lm_patching` 必须做出的选择：被破坏的提示、指标，以及修补的方向。
- [Neuronpedia](https://www.neuronpedia.org/) 是一个已发布稀疏自编码器特征的画廊，附带它们触发时的上下文。在 :numref:`subsec_lm_sae_features` 之后浏览它，并对其中每个标签问那个小节对我们的标签所问的问题。

**托管模型与可复现性**

- Horace He 的 [Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) 把一个正在服务的模型运行之间的漂移追溯到其算术依赖于批的内核。它是 :numref:`subsec_lm_nondeterminism` 和 :numref:`sec_lm_api` 第三个实验背后的解释。
- [openai-python](https://github.com/openai/openai-python) 是 :numref:`subsec_lm_api_client` 的 `d2l.ChatAPI` 所包装的客户端包。
- Marc Brooker 的 [Exponential Backoff and Jitter](https://aws.amazon.com/blogs/architecture/exponential-backoff-and-jitter/) 为多个相互竞争的客户端模拟 :numref:`subsec_lm_api_client` 的重试计划，并是 full jitter 的来源。

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §18]{.kicker}

检验和测量已发布的模型<br>
**文件 · 移植 · 提示 · 评分 · 误差条 · 内部 · API 背后**
:::
:::

::: {.slide title="模型只差一次下载；工作是检验和测量它"}
[问题]{.kicker}

我们能手工构建一个小型 GPT 并加载 GPT-2。人们真正
咨询的模型我们只能下载，然后三个问题要我们来回答。

| 问题 | 为什么不显然 |
|---|---|
| **我们下载了什么？** | 一个模型的名字说 2B，而它 4.55 GB 的文件装着 2,274,069,824 个数 |
| **它在我们的代码中运行结果一样吗？** | 两个正确的程序不会逐比特一致，而一个错误的程序可能在小数点后第三位一致 |
| **两个分数之间的差异是真实的吗？** | 一个分数属于一个模型、一个提示、一条读取答案的规则和一组问题样本 |

::: {.d2l-note}
一旦我们能回答这三个问题，一个已发布的检查点就成为一件测量工具。
:::
:::

::: {.slide title="读完本章，你将能够"}
[目标]{.kicker}

- 把一个配置读成参数量、缓存字节数和解码时间；
- 在本书代码中运行一个已发布的检查点，并展示与
  其参照实现一致到舍入为止；
- 指出一个分数所依赖的提示和评分约定；
- 在一个差异上给出配对区间和最小可检测效应；
- 通过覆写一个激活值来检验关于模型内部的论断；
- 测量一个托管模型的成本、吞吐量和极限。

**贯穿示例：** 在一块 24 GB 的 GPU 上打开 0.6 十亿到数十亿个参数的开放检查点；
500 道科学题和 100 道算术题。

**核心思想：** 知道文件里装着什么，自己运行张量，
并给每个分数加上误差条。
:::

::: {.slide title="打开检查点，测量它，从内部和外部审视它"}
[章节地图]{.kicker}

| 环节 | 章节 | 问题 |
|---|---|---|
| 打开检查点 | 预训练模型与 Hugging Face | 检查点里有什么，运行它的代价是多少？ |
| | 本书代码中的已发布检查点 | 它的张量在我们的代码中运行结果一样吗？ |
| 测量它 | 提示与上下文学习 | 提示在多大程度上决定结果？ |
| | 语言模型评分 | 哪种约定给出哪种分数？ |
| | 评估套件、裁判与误差条 | 差异是真实的吗？ |
| 内部与外部 | 可解释性 | 关于模型内部的论断如何被检验？ |
| | API 背后的模型 | 一个托管模型隐瞒了什么？ |

- **使用：** `d2l.GPT` 配合 GPT-2 的权重、键--值缓存。
- **跳过：** 微调、新架构、服务引擎。
:::
