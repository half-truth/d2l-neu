# 计算
:label:`chap_computation`

到目前为止，我们都依赖框架在幕后管理模型构建、参数、初始化与设备执行。从教科书原型迈向生产级系统，需要打开这个黑箱。用 Adam 在 32 位浮点下训练一个 80 亿参数的语言模型，在存储任何激活之前就要占用 128 GB 的参数、梯度与优化器状态，并且要在数千块 GPU 上运行——那里硬件故障每隔几小时就会中断训练。在这种规模上，理解框架如何表示、初始化、计算与持久化模型是必不可少的。

本章的一切都建立在一个中心数据结构之上：神经网络是一棵*模块树*（tree of modules），其叶子持有它的*状态*（state，包括可训练参数与固定缓冲），每个都由它从根出发的路径寻址。本章前半部分发展这一结构抽象，并展示框架操作如何遍历它。我们从模块层级、容器注册、残差跳连、惰性形状推断与配置驱动的构建器开始（:numref:`sec_model_construction`），然后打开状态树，把可训练参数与不可训练缓冲分开，推导 fp32 Adam 训练每参数 16 字节的内存下限，在不分配存储的情况下计数参数，并共享或冻结权重（:numref:`sec_parameters`）。接着，我们从逐层的方差规则走向整树与残差初始化，说明未缩放的残差分支为何把激活方差放大为 $(1 + g^2)^N$，以及 $1/\sqrt{N}$ 或零输出投影缩放如何稳定深层堆叠（:numref:`sec_init_param`）；随后扩展框架，加入无状态层、参数化层（`RMSNorm`）、固定缓冲层（`RandomFeatures`），以及经直通估计器（straight-through estimator）实现的自定义反向规则（:numref:`sec_custom_layer`）。

后半部分从模型结构转向数值表示、持久化、硬件执行与诊断。我们比较 fp32、fp16 与 bf16，解释为什么 16 位权重会悄悄舍掉小的更新，以及混合精度训练如何让 fp32 主权重搭配 16 位计算与 fp16 损失缩放（:numref:`sec_numerics`）。然后我们把不安全的 `pickle` 归档与无代码执行的 `safetensors` 文件对比，构造可逐位恢复的原子化五段式训练检查点，并在加载预训练骨干时审计缺失或多余的键（:numref:`sec_read_write`）。最后，我们把张量与模型放上 GPU，精确计时异步命令队列，结合 $O(\sqrt{K})$ 激活检查点剖析 GPU 内存（:numref:`sec_use_gpu`），并把伪随机种子控制与 GPU 确定性同非侵入式的前向、反向钩子结合起来（:numref:`sec_repro`）。

## 资源与延伸阅读 {.unnumbered}

下列资源配合本章各节使用；每条都注明所属章节。除非另有说明，全部可在线免费获取。

**图书**

- [Deep Learning with PyTorch (Stevens, Antiga & Viehmann)](https://web.archive.org/web/20211012030609/https://pytorch.org/assets/deep-learning/Deep-Learning-with-PyTorch.pdf)：PyTorch 团队的免费 PDF（存档副本）；第 1 部分以与 :numref:`sec_model_construction` 和 :numref:`sec_parameters` 相同的深度覆盖张量、存储、自动微分与 `nn.Module`。
- [Machine Learning Systems (Vijay Janapa Reddi)](https://mlsysbook.ai/)：免费在线；本章周围的系统视角，覆盖框架、数据流水线、训练基础设施与高效部署（:numref:`sec_use_gpu`、:numref:`sec_repro`）。

**课程与视频讲座**

- [CMU 10-414/714: Deep Learning Systems (Chen & Kolter)](https://dlsyscourse.org/)：免费讲座与作业，学生构建"needle"——一个带自动微分、模块、初始化与 GPU 支持的微型框架（:numref:`sec_model_construction`、:numref:`sec_init_param`、:numref:`sec_use_gpu`）。
- [Neural Networks: Zero to Hero (Andrej Karpathy)](https://karpathy.ai/zero-to-hero.html)：免费视频系列，用纯 Python 从零构建自动微分、模块与训练循环（:numref:`sec_model_construction`、:numref:`sec_custom_layer`）。
- [fast.ai Part 2: Deep Learning Foundations (Howard 等)](https://course.fast.ai/Lessons/part2.html)：免费课程，从张量运算向上重建一个训练框架，包括模块、初始化与混合精度（:numref:`sec_model_construction`、:numref:`sec_init_param`、:numref:`sec_numerics`）。

**教程、笔记与交互材料**

- [PyTorch internals (Edward Yang)](http://blog.ezyang.com/2019/05/pytorch-internals/)：PyTorch 内部张量、步长、分发与自动微分的导览，比 :numref:`sec_model_construction` 低一个层级。
- [JAX: The Sharp Bits](https://docs.jax.dev/en/latest/notebooks/Common_Gotchas_in_JAX.html)：纯函数、显式 PRNG 键与 JIT 约束，把 JAX 背后的函数式设计提炼为一份实用的坑点清单（:numref:`sec_parameters`、:numref:`sec_repro`）。
- [Train With Mixed Precision (NVIDIA)](https://docs.nvidia.com/deeplearning/performance/mixed-precision-training/index.html)：fp16/bf16 算术与损失缩放的厂商指南，:numref:`sec_numerics` 的提炼对象。
- [What Every Computer Scientist Should Know About Floating-Point Arithmetic (David Goldberg)](https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html)：:numref:`sec_numerics` 中每个舍入与溢出问题背后的标准参考。
- [Making Deep Learning Go Brrrr From First Principles (Horace He)](https://horace.io/brrr_intro.html)：从第一性原理看算力、内存带宽与框架开销（:numref:`sec_use_gpu`）。
- [safetensors (Hugging Face)](https://huggingface.co/docs/safetensors/index)：不执行加载代码即可共享权重的文件格式，以及它为何取代基于 pickle 的检查点（:numref:`sec_read_write`）。
- [Reproducibility (PyTorch notes)](https://pytorch.org/docs/stable/notes/randomness.html)：确定性标志、其性能代价与局限，配合 :numref:`sec_repro`。

**奠基论文**

- [Automatic Differentiation in Machine Learning: a Survey (Baydin, Pearlmutter, Radul & Siskind, 2018, *JMLR*)](https://jmlr.org/papers/v18/17-468.html)：前向与反向模式自动微分的权威综述，:numref:`sec_custom_layer` 中每个自定义梯度背后的算法。
- [Mixed Precision Training (Micikevicius 等, 2018)](https://arxiv.org/abs/1710.03740)：:numref:`sec_numerics` 中 fp16 + 主权重 + 损失缩放配方的出处。
- [PyTorch: An Imperative Style, High-Performance Deep Learning Library (Paszke 等, 2019)](https://arxiv.org/abs/1912.01703)：:numref:`sec_model_construction` 与 :numref:`sec_use_gpu` 的命令式风格（急切执行、自动微分、缓存分配器）的设计理据。

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §5]{.kicker}

深度学习计算：从原型代码到生产系统<br>**模块树 · 参数状态 · 初始化 · 自定义层 · 数值表示 · 检查点 · GPU · 可复现性**
:::
:::

::: {.slide title="从 4 数组的 MLP 到 80 亿参数的基础模型"}
[系统挑战]{.kicker}

::: {.cols .vc}
::: {.col}
- **内存容量（`128 GB` 下限）：** 存储 80 亿个权重在 `bfloat16` 下占 `16 GB`，而用 `float32` 配 Adam 训练，在计算任何激活之前就需要 `128 GB` 的参数、梯度与优化器动量。
- **数值稳定性与精度：** 未缩放的残差分支在 32 个块间把激活方差放大 $2^{32}$ 倍，而 16 位权重会悄悄舍掉小的更新。
- **容错、安全与异步 GPU：** 原子化检查点（`96 GB`）、`safetensors` vs. `pickle` 远程代码执行、同步的 GPU 计时器、非侵入式的层钩子。
:::

::: {.col .fig .big}
@fig:ch05-bg-four-bottlenecks
:::
:::
:::

::: {.slide title="统一抽象：模型是模块树"}
[核心心智模型]{.kicker}

::: {.cols .vc}
::: {.col}
- **结构化的路径寻址：** 每个参数与不可训练缓冲都由它从根模块出发的路径唯一寻址（如第 1 块、第 0 层、权重）。
- **统一的树遍历：** 优化器设置、初始化、`safetensors` 序列化、dtype 转换、GPU 放置与钩子，全部递归遍历已注册的子模块。
- **沉默的注册不变量：** 存放在模块注册表之外的普通 Python 属性或列表中的任何层或张量，对优化器、检查点与 GPU 都不可见。
:::

::: {.col .fig .big}
@fig:ch05-bg-module-tree-hub
:::
:::
:::

::: {.slide title="章 §{num:chap_computation} 路线图：架构、状态与执行"}
[架构与系统路线图]{.kicker}

::: {.cols .vc}
::: {.col}
- **模型结构与状态（§§{sec_model_construction}–§{num:sec_custom_layer}）：** 模块树与 `__setattr__` 注册、$16\text{ B/参数}$ 的 `fp32` Adam 下限、权重共享、$(1+g^2)^N$ 残差方差缩放（$g = 1/\sqrt{N}$）、`RMSNorm`、固定缓冲与直通估计器。
- **精度、I/O 与硬件（§§{sec_numerics}–§{num:sec_repro}）：** `fp32` 主权重搭配 `bf16`/`fp16` 计算、零拷贝的 `safetensors` 与 5 段式原子检查点、异步 GPU 队列、$O(\sqrt{K})$ 激活检查点、PRNG 播种与前向/反向钩子。
:::

::: {.col .fig .big}
@fig:ch05-bg-systems-roadmap
:::
:::
:::

::: {.slide title="贯穿全章的具体基准"}
[定量锚点]{.kicker}

::: {.cols .vc}
::: {.col}
- **参数与内存缩放（§§{sec_model_construction}–§{num:sec_parameters}、§{sec_numerics}）：** 玩具级 4 块残差 MLP（$729{,}866$ 参数）vs. Llama 3 8B（$291$ 个张量、`bf16` 推理 `16 GB`、`fp32` Adam 训练下限 `128 GB`）。
- **信号稳定性与 I/O（§{sec_init_param}、§{sec_read_write}）：** $g = 1/\sqrt{N}$ 把 32 块的标准差增长封在 $\sqrt{e} \approx 1.65\times$（未缩放则为 $65{,}536\times$）；5 段式 `96 GB` 检查点逐位恢复。
- **激活内存（§{sec_use_gpu}）：** 把 $K = 16$ 个块按 $s = \sqrt{K} = 4$ 分段，把每步峰值内存从 $1.1\text{ GiB}$ 降到 $0.45\text{ GiB}$。
:::

::: {.col .fig .big}
@fig:ch05-bg-8b-benchmarks
:::
:::
:::

::: {.slide title="如何使用本章"}
[学习与工程指南]{.kicker}

每一节都把可运行的多框架代码与防止静默训练失败的系统诊断结合起来：

- **所有读者的核心路径：** 读 **§{sec_model_construction}–§{sec_init_param}** 掌握模块注册、参数/缓冲核算与残差方差缩放，再读 **§{sec_numerics}–§{sec_use_gpu}** 学习混合精度、安全检查点与 GPU 内存管理。
- **框架特定的惯用法：** 密切关注你的框架如何处理列表容器、惰性形状、PRNG 状态与图编译。
- **即刻应养成的诊断习惯：** 启动任务前先数清参数与激活的字节数；用一次前向传播验证初始激活的标准差；加载外部权重时审计缺失/多余的键。
:::
