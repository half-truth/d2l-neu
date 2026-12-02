# 语言模型的数据
:label:`chap_lm_data`

<!-- For maintainers. Plan: docs/llm/language_models_part_plan.md, "Chapter 3
Data for Language Models"; blueprint docs/llm/blueprints/ch03_data.md. The
plan's Further Reading entry for this chapter is "none", so the chapter has
no further-reading notebook. Rights: Common Crawl text is never committed or
hosted, only pins, manifests and hashes. -->

如今，你已经能下载一个预训练模型并测量它的行为
（:numref:`chap_lm_pretrained`）。它学到的文本由别人准备，
而对许多已发布模型来说从未公开；然而准备这些文本
是训练语言模型工作的很大一部分。它始于数十亿个网页，
而第一批数据之前的每一个决定都会改变模型能学到的一切：
从页面上提取什么、丢弃什么、读两遍什么，
以及如何把其余文本切成词元。

长期以来，这类决定靠经验法则做出，而且很少发表。
近几年的开放语料库把流水线连同背后的实验一并公开，
好让别人能够检验一个关于数据的选择。本章构建一条
单台机器就能容纳的流水线，从一条网络爬取记录直到
磁盘文件中的一个词元。它测量每一步改变了什么，
并把每个决定写进一份清单，使语料库能从哈希重建、
可以审计，并在必须移除某个页面时得到
更正。

本章分三步推进。第一步决定哪些文档存在：
它从页面提取文本（:numref:`sec_lm_crawl`），过滤文本并
审计过滤器剔除了谁的页面（:numref:`sec_lm_quality_filtering`），
再剔除近似副本与泄漏的测试条目（:numref:`sec_lm_dedup`）。
这些步骤在一个 Common Crawl 归档文件的四分之一所含
文档上测量，每一步都与已发布语料库 FineWeb 从同一批
记录中保留的文本并置。第二步决定模型读取每种文本的
频率，那里的度量是一个模型：小规模代理运行选择领域
权重（:numref:`sec_lm_data_mixtures`），并检验模型改写的
文本能否补足已经短缺的来源（:numref:`sec_lm_synthetic_data`）。
第三步把文本切成词元，并写出 :numref:`chap_lm_pretraining`
训练本书参考模型所用的文件（:numref:`sec_lm_tokenizers`）。
第二步与第三步从已发布的 FineWeb-Edu 出发，它所含文本
要多得多。

把词元文件流式送入训练批属于下一章，而教模型
遵循指令与偏好的数据属于 :numref:`chap_lm_finetuning`
和 :numref:`chap_lm_rl`。我们假定你了解字节级 BPE
（:numref:`sec_text-sequence`）、为什么每字节比特数能
比较不同词元化器的模型（:numref:`subsec_lm_bpb`）、
配对比较如何给一个差异加上误差条
（:numref:`sec_lm_eval_suites`），以及文本嵌入是什么
（:numref:`sec_lm_text_embeddings`）。

那些耗时的计算——用一个 270 亿参数的模型给页面打标签、
训练几十个小型语言模型——在四块 24 GB GPU 上只跑过一次，
其结果随本书一同发布。每个笔记本下载这些结果、按其配置
核对，并重复其中一小部分；没有 GPU 时它跳过需要 GPU 的
部分并说明这一点。Common Crawl 不为其归档的页面授予
任何许可，所以本书只发布字节范围与哈希，笔记本据此
重建文档。没有任何笔记本调用付费服务。

```toc
:maxdepth: 2

crawl
quality-filtering
dedup
data-mixtures
synthetic-data
tokenizers
```

## 资源与延伸阅读 {.unnumbered}

下面的资源配合本章各节，每一项都标明它所配合的节。
所有资源都可在网上免费获取。如果你只读三篇，请读
FineWeb 博文、《Smol Training Playbook》的数据章节，
以及 `tokenizers` 库的流水线指南：三者合起来覆盖了
如何通过在其输出上训练来检验一个过滤器、如何规划
一个混合，以及如何组装一个词元化器。本章没有延伸
阅读笔记本。

**课程**

- [Stanford CS336: Language Modeling from Scratch](https://cs336.stanford.edu/) 有关于数据来源、过滤、去重、混合与词元化的讲座，还有一项作业把 Common Crawl 变成过滤、去重后的训练数据，即 :numref:`sec_lm_crawl`、:numref:`sec_lm_quality_filtering` 与 :numref:`sec_lm_dedup` 的流水线。
- [Stanford CS224N](https://web.stanford.edu/class/cs224n/) 与 [CMU 11-711: Advanced Natural Language Processing](https://cmu-l3.github.io/anlp-spring2026) 各有关于预训练及其数据的讲座，是通向本章问题的一条更短路径。
- [Hugging Face LLM Course](https://huggingface.co/learn/llm-course/en/chapter6/1) 的第 6 章用 `tokenizers` 库训练词元化器。如果这个库对你还很陌生，请在 :numref:`sec_lm_tokenizers` 之前读它。

**构建网络语料库**

- [FineWeb blog post](https://huggingface.co/spaces/HuggingFaceFW/blogpost-fineweb-v1) 描述了 FineWeb 如何通过在每个候选的输出上训练小模型来选择其提取器、过滤器与去重方案——这是 :numref:`sec_lm_crawl` 到 :numref:`sec_lm_dedup` 背后的方法，也是 :numref:`sec_lm_data_mixtures` 中代理运行的方法。取其方法即可；其中的数字属于它自己的规模。
- Common Crawl 的 [getting-started page](https://commoncrawl.org/get-started) 解释了其归档如何组织与获取，[trafilatura documentation](https://trafilatura.readthedocs.io/) 列出了 :numref:`sec_lm_crawl` 与 FineWeb 设置相比较的提取选项。
- [Datatrove](https://github.com/huggingface/datatrove) 是构建 FineWeb 的库：读取器、提取器、:numref:`sec_lm_quality_filtering` 用以对照自身规则的启发式过滤器，以及 :numref:`sec_lm_dedup` 的 MinHash 阶段。
- [FineWeb-Edu dataset card](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) 给出了评分标准、分类器与保留文档的比例，这正是 :numref:`sec_lm_quality_filtering` 用更新的标注者重建的配方。[FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) 是它的多语对应物，:numref:`sec_lm_quality_filtering` 与 :numref:`sec_lm_tokenizers` 使用它的切片。
- [datasketch](https://github.com/ekzhu/datasketch) 实现了 MinHash 与分桶，作为 :numref:`sec_lm_dedup` 的独立校验；[deduplicate-text-datasets](https://github.com/google-research/deduplicate-text-datasets) 是后缀数组去重器，该节在一个小样本上写出了它的方法。
- Hugging Face Hub 的 [dataset cards](https://huggingface.co/docs/hub/datasets-cards) 与 [Datasheets for Datasets](https://arxiv.org/abs/1803.09010) 确立了记录语料库的标准，:numref:`sec_lm_crawl` 的清单与数据卡遵循这一标准。

**混合与生成文本**

- [Smol Training Playbook](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook) 从头到尾规划一个小模型的数据，其中关于混合、退火与合成数据的章节配合 :numref:`sec_lm_data_mixtures` 与 :numref:`sec_lm_synthetic_data`。
- [RegMix](https://github.com/sail-sg/regmix) 与 [DoReMi](https://github.com/sangmichaelxie/doremi) 的参考实现是 :numref:`sec_lm_data_mixtures` 以微型规模构建的两种方法的全规模版本，[Dolma 3 pool card](https://huggingface.co/datasets/allenai/dolma3_pool) 列出了该节作为案例研读的已发布混合背后的来源。
- [Nemotron-CC-v2](https://huggingface.co/datasets/nvidia/Nemotron-CC-v2) 与 [Cosmopedia](https://huggingface.co/datasets/HuggingFaceTB/cosmopedia) 的数据卡描述了一次改写过的爬取和一个由种子生成的语料库，连同它们的生成器、提示词与许可，即 :numref:`sec_lm_synthetic_data` 的两类合成数据。

**词元化器**

- `tokenizers` 库的 [pipeline guide](https://huggingface.co/docs/tokenizers/pipeline) 解释了归一化器、预切分器、模型与解码器，:numref:`sec_lm_tokenizers` 用它们组装出参考词元化器。
- [SentencePiece](https://github.com/google/sentencepiece) 训练 :numref:`sec_lm_tokenizers` 所比较的 unigram 与 BPE 模型，其文档写明了该节所关闭的归一化默认值。
- [minbpe](https://github.com/karpathy/minbpe) 用几百行写出字节级 BPE，是可与 :numref:`sec_text-sequence` 的词元化器对照阅读的第二个实现。

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §20]{.kicker}

语言模型的数据<br>
**提取 · 质量过滤 · 去重 · 混合 · 合成数据 · 词元化器**
:::
:::

::: {.slide title="9,731 个爬取页面中，约十分之一进入语料库"}
[问题]{.kicker}

一个 Common Crawl 归档文件的四分之一，经过前三节：

| 阶段 | 剩余文档 | 小节 |
|---|---|---|
| 已提取文本的 HTML 响应 | 9,286 | 文档提取 |
| 英语，语言分数至少 0.65 | 3,288 | 文档提取 |
| 启发式规则之后 | 1,032 | 质量过滤 |
| 精确与近似重复移除之后 | 1,014 | 去重 |

::: {.d2l-note}
每一行都是第一批数据之前做出的一个决定。清单记录下
每一个决定，而做出它的那一节会测量它移除了什么。
:::
:::

::: {.slide title="读完本章，你将能够"}
[目标]{.kicker}

- 从网络归档中提取文本，并测量提取器丢失了什么；
- 用规则和基于模型标签的分类器过滤，并审计
  过滤器剔除了谁的页面；
- 不逐对比较就找出近似重复，并把测试条目
  挡在训练数据之外；
- 用小规模代理运行与噪声底选择领域权重；
- 检验模型写出的文本，并在同等成本下
  与真实文本比较；
- 选择词表，并为预训练写出经过核验的词元文件。

**贯穿示例：** 一个 Common Crawl 文件的 256 MiB，与 FineWeb 对相同记录的文本
并置；然后是已发布的 FineWeb-Edu。

**核心思想：** 把每个决定记进清单并测量其影响：对提取、
过滤与去重，看它对文档的影响；对混合与改写文本，
看它对小规模训练模型的影响。
:::

::: {.slide title="三步：选择文档、称量它们、把它们切成词元"}
[章节地图]{.kicker}

| 步骤 | 小节 | 问题 |
|---|---|---|
| 选择文档 | 从网络爬取中提取文档 | 提取丢失了什么，在哪些页面上？ |
| | 质量过滤 | 过滤器移除了什么，是谁的页面？ |
| | 去重与去污染 | 如何不逐对比较就找出近似副本？ |
| 称量它们 | 数据混合 | 小规模运行能否选择大规模运行的领域权重？ |
| | 合成与改写数据 | 模型写出的文本何时有帮助？ |
| 切成词元 | 大规模词元化器 | 一个词表对每种语言的代价是什么？ |

- **使用：** 字节级 BPE；每字节比特数；配对误差条；文本嵌入。
- **下一步：** 参考模型在本章的词元文件上训练。
:::
