# 深度学习工具
:label:`chap_appendix_tools`

大多数读者第一次运行本书代码时，是在笔记本电脑上或浏览器标签页里：打开一个 notebook，运行若干单元格，改一下学习率，再运行一遍。迟早会有东西不再适用：模型需要的内存超过了笔记本的容量，一次训练要跑一个星期，或者为周末项目下载的开源语言模型每秒只能写出三个词。这些看起来都是"该用哪个产品"的问题。但归根结底，反复出现的其实是同样几个问题：这个任务能否装进内存，是什么限制了它的速度，以及一个完成的成果要花多少钱？

产品几个月一变，但答案建立在少数几条更持久的规则之上。内存决定了一个任务能否运行，所以我们在提速之前先确认任务装得下。当语言模型生成文本时，每生成一个新 token，它都要把用到的每个权重从内存里读一遍，因此内存带宽决定了生成的速度。每小时最便宜的机器并不一定给出最便宜的实验——如果它跑得更慢，或者任务中途失败——所以我们比较的是"完成的成果"的成本。而一个无法从已记录内容复现的结果既无法检验也无法在此基础上继续构建，所以可复现性从第一个单元格起就属于工作流的一部分。在 :numref:`chap_performance` 中，程序或者受限于算术运算，或者受限于内存带宽，或者受限于发起操作的开销。这些规则把那个模型应用到"运行什么、租什么、买什么、部署什么"的决策上。

本章从单个交互式 notebook 一路讲到多机训练与生产级服务。我们从代码日常运行的地方开始：管理 Jupyter 内核状态与本地 `uv` 环境，使结果不依赖隐藏的执行历史（:numref:`sec_interactive_development`）；在 Colab 和 Kaggle 上零本地配置地运行 notebook（:numref:`sec_hosted_notebooks`）；按"完成成果的总成本"为租用的云端加速器定价（:numref:`sec_cloud_instances`）。接着，我们转向硬件与外部产物：根据内存容量、带宽和算力边界决定买什么（:numref:`sec_hardware_buyers`），以及从公共仓库中发现、评估、固定版本并正确许可预训练模型和数据集（:numref:`sec_software_ecosystem`）。最后，我们扩展到多机与多人协作：把训练划分到多个加速器上（:numref:`sec_training_systems`），在延迟目标下服务并发用户（:numref:`sec_model_serving`），并了解本书本身如何由单一来源的 Markdown 文件构建与维护（:numref:`sec_developers_guide`）。

价格、产品名称、配额和库版本变化很快。引用这些信息的章节都标注了引用日期；使用前请再次核对。

```toc
:maxdepth: 2

interactive-development
hosted-notebooks
cloud-instances
hardware
software-ecosystem
training-systems
model-serving
developers-guide
```

生成的工具函数和 `d2l` API 文档保持为可搜索的 HTML 参考页。它们不属于教学序列，也不收录进 PDF 版本。

## 资源与延伸阅读 {.unnumbered}

下面的资源配合本章各小节使用，涵盖从单机工作到大规模训练与服务。所有资源均可在线免费获取。

**系统与扩展**

- [How to Scale Your Model — Austin 等，Google DeepMind（2025）](https://jax-ml.github.io/scaling-book/)：一本在线书籍，讲述如何在实测之前预测性能，涵盖屋顶线、TPU 与 GPU 的内部结构、并行性，以及为 :numref:`sec_hardware_buyers`、:numref:`sec_training_systems` 和 :numref:`sec_model_serving` 用具体数字推演的推理算术。
- [The Ultra-Scale Playbook — Hugging Face（2025）](https://huggingface.co/spaces/nanotron/ultrascale-playbook)：GPU 集群训练指南，基于多达 512 块 GPU 上超过 4000 次实测运行；它以详细的内存预算和并行性权衡扩展了 :numref:`sec_training_systems`。
- [Stanford CS336: Language Modeling from Scratch](https://cs336.stanford.edu/)：YouTube 上的课程视频与 GitHub 上的作业，从分词到分布式训练和推理端到端地构建一个语言模型；是 :numref:`sec_training_systems` 和 :numref:`sec_model_serving` 的课程配套材料。
- [GPU MODE lectures](https://github.com/gpu-mode/lectures)：从 CUDA 基础到 FlashAttention 与量化的视频、幻灯片和 notebook，适合想亲手编写那些 :numref:`sec_hardware_buyers` 所估算之限度的内核的读者。

**性能思维**

- [Making Deep Learning Go Brrrr From First Principles — Horace He（2022）](https://horace.io/brrr_intro.html)：一篇短文，把程序的耗时划分为计算、内存带宽和开销三部分——这正是 :numref:`sec_hardware_buyers` 背后的划分。
- [Transformer Inference Arithmetic — kipply（2022）](https://kipp.ly/p/transformer-inference-arithmetic)：手工推演 KV 缓存大小与解码的带宽极限，即 :numref:`sec_hardware_buyers` 和 :numref:`sec_model_serving` 背后的估算。
- [Accelerating Generative AI with PyTorch II: GPT, Fast — PyTorch 团队（2023）](https://pytorch.org/blog/accelerating-generative-ai-2/)：配有 [gpt-fast](https://github.com/meta-pytorch/gpt-fast) 代码；在不到 1000 行 PyTorch 代码中逐步构建出近 10 倍的推理加速，用到了编译、量化、投机解码和张量并行。
- [Which GPU for Deep Learning? — Tim Dettmers（2023）](https://timdettmers.com/2023/01/30/which-gpu-for-deep-learning/)：最后更新于 2023 年 1 月，硬件示例已显过时，但其从工作负载出发选择 GPU 的方法是对 :numref:`sec_hardware_buyers` 的补充。

**综述**

- [A Survey on Efficient Inference for Large Language Models — Zhou 等（2024）](https://arxiv.org/abs/2404.14294)：对数据层、模型层和系统层推理优化的分类整理，并对代表性方法做了对比实验；是 :numref:`sec_model_serving` 的背景材料。
- [A Survey on Large Language Model Acceleration Based on KV Cache Management — Li 等（2024）](https://arxiv.org/abs/2412.19442)：存储、压缩和淘汰 KV 缓存的方法——正是 :numref:`sec_model_serving` 所介绍的内容，附有精选论文列表。

**保持跟进**

- [r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/) 与 [llama.cpp 讨论区](https://github.com/ggml-org/llama.cpp/discussions)：发布报告、量化结果、硬件实测和复现尝试；:numref:`sec_software_ecosystem` 介绍了如何权衡这类信息来源。
- [Pro Git — Chacon 和 Straub](https://git-scm.com/book/en/v2)：一本免费的书，其第 1–3 章和第 6 章覆盖了 :numref:`sec_developers_guide` 所默认的 Git 与拉取请求工作流。

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §39]{.kicker}

深度学习工具：从本地 Notebook 到分布式集群与服务<br>**可复现的内核 · 托管运行时 · 云经济学 · 硬件屋顶线 · 开放权重产物 · 分布式训练 · 推理引擎**
:::
:::

::: {.slide title="每个工具选择背后的四个系统问题"}
[Motivation]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 装得进内存吗？** 训练要把参数、梯度、优化器矩（$16N$）和激活值都放进显存；在 FLOP/s 起作用之前，OOM 就已经让一次运行中止。
- **2. 什么限制了吞吐量？** 训练和提示词预填充受计算限制，而 batch-1 自回归解码受内存带宽限制。
- **3. 成本与可复现性：** 优化每个完成成果的总成本（含环境搭建、数据迁出与抢占恢复），并从第一个单元格起就锁定环境与 SHA。
:::

::: {.col .fig .big}
@fig:ch39-tools-four-questions
:::
:::
:::

::: {.slide title="系统容量估算的三条第一性原理方程"}
[Quantitative Rules]{.kicker}

::: {.cols .vc}
::: {.col}
$$M_{\text{train}} \approx 16 N + M_{\text{act}}, \qquad \text{tok/s} \lesssim \frac{\beta}{B_w + b n B_{\text{kv}}}$$

- **训练状态与计算（§{sec_hosted_notebooks}、§{sec_hardware_buyers}、§{sec_training_systems}）：** 混合精度 Adam 在 $N$ 个参数、$D$ 个 token 上使用 $16\text{ B/param}$ 与 $C \approx 6ND\text{ FLOPs}$。
- **解码与检查点间隔（§{sec_hosted_notebooks}–§{num:sec_model_serving}）：** batch-1 解码以带宽 $\beta$ 流式读取 $B_w + B_{\text{kv}}$，且 Young 律每 $\tau^* = \sqrt{2\delta M}$ 做一次检查点。
:::

::: {.col .fig}
@fig:ch39-tools-sizing-equations
:::
:::
:::

::: {.slide title="§{num:chap_appendix_tools} 章路线图：从笔记本到生产环境"}
[Chapter Architecture]{.kicker}

::: {.cols .vc}
::: {.col}
- **§{sec_interactive_development}–§{num:sec_cloud_instances} Notebook、托管虚拟机与云：** 内核状态纪律、`uv` 锁文件、Colab/Kaggle 持久化，以及按完成成果计的云成本。
- **§{sec_hardware_buyers}–§{num:sec_software_ecosystem} 硬件与生态：** 容量与带宽屋顶线、MoE 的统一内存、Arena Elo 分辨率，以及 `safetensors`/SHA 版本固定。
- **§{sec_training_systems}–§{num:sec_utils} 扩展、服务与 D2L 内幕：** DDP/FSDP2、3D 并行、连续批处理、PagedAttention，以及 D2L 单一来源构建。
:::

::: {.col .fig .big}
@fig:ch39-tools-lifecycle-roadmap
:::
:::
:::

::: {.slide title="贯穿全章的具体实测基准"}
[Pedagogical Thread]{.kicker}

::: {.cols .vc}
::: {.col}
- **可复现的环境搭建与经济学（§{sec_interactive_development}–§{num:sec_cloud_instances}）：** `uv pip sync`、环境指纹，以及面向 4090 / A100 / H100、把工程师时间计入的云成本模型。
- **容量估算与验证（§{sec_hardware_buyers}–§{num:sec_software_ecosystem}）：** 7B 训练状态（完整 $78\text{ GiB}$ 对比 QLoRA 约 $4\text{ GiB}$）、解码边界、Bradley-Terry 标准误（$347/\sqrt{v}$），以及冻结的清单文件。
- **分布式训练、服务与构建（§{sec_training_systems}–§{num:sec_developers_guide}）：** 8 卡 FSDP2（$22\text{ GiB}$ 对比 DDP 的 $95\text{ GiB}$）、连续批处理模拟器，以及前缀输出哈希。
:::

::: {.col .fig .big}
@fig:ch39-tools-worked-benchmarks
:::
:::
:::

::: {.slide title="如何安排本章的学习并保持跟进"}
[Study Guide]{.kicker}

::: {.cols}
::: {.col}
- **立即上手（§{sec_interactive_development}–§{num:sec_hosted_notebooks}）：** 从这里开始，用 `uv` 在本地或到 Colab 与 Kaggle 上运行本书的 notebook，而不把工作丢给朝生暮死的会话。
- **基础设施决策（§{sec_cloud_instances}–§{num:sec_software_ecosystem}）：** 在租用云 GPU、组装工作站或从 Hugging Face 采用开放权重检查点之前，先阅读这些小节。
:::

::: {.col}
- **扩展与贡献（§{sec_training_systems}–§{num:sec_utils}）：** 结合 §{sec_training_systems}–§{num:sec_model_serving} 与 §{num:chap_performance} 章（*计算性能*）学习多 GPU 训练与 LLM 服务；参考 §{sec_developers_guide} 为 D2L 做贡献，参考 §{sec_utils} 了解 `d2l` 工具函数。
- **配套阅读：** 将本章与 DeepMind 的 *How to Scale Your Model*、Hugging Face 的 *Ultra-Scale Playbook* 以及 Stanford CS336 搭配阅读。
:::
:::

::: {.d2l-note}
**下一节（§{sec_interactive_development} Notebook）：** Jupyter 内核的执行模型如何工作，隐藏状态为何破坏可复现性，以及如何用 `uv` 搭建确定性的本地环境。
:::
:::
