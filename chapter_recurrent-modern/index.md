# 状态空间模型
:label:`chap_modern_rnn`

:numref:`chap_rnn` 中的循环网络逐个词元地读取文本，并把已读内容保存在一个固定大小的*状态*中。因此，生成第一百万个词元的代价与生成第十个词元一样高。而 :numref:`chap_transformers` 中的 Transformer 则保留每一个词元：回答关于一份长报告的问题时，要为报告的每个词元持有一个键和一个值（:numref:`sec_kv-cache`），因此内存占用和逐词元计算量都随上下文长度增长。然而在 :numref:`sec_gpt` 中，一个与我们 GPT 规模相当的普通循环网络在读完头几个字节的上下文之后就落后了，并且再也没能追上。更好的循环网络能否弥合这一差距？而注意力不断增长的代价又会在多长的上下文上开始变得重要？

两大障碍横亘在前。经典的循环网络以非线性方式更新状态，迫使训练一步一步地进行，使 GPU 的绝大部分处于空闲。而固定大小的状态必须遗忘，因而不得不选择保留什么。答案来自三个方向：20 世纪 90 年代的门控 :cite:`Hochreiter.Schmidhuber.1997,Gers.Schmidhuber.Cummins.2000`、控制理论中的线性动力学系统 :cite:`Kalman.1960`（后来作为可训练层进入深度学习 :cite:`Gu.Dao.Ermon.ea.2020,Gu.Goel.Re.2022`），以及去掉 softmax 的注意力 :cite:`Katharopoulos.Vyas.Pappas.ea.2020`。它们汇聚于可并行训练、并计算某种线性注意力的循环层中。本章的每个循环层都有一个状态、一个把每个词元折入其中的*更新*，以及一个计算输出的*读出*。控制工程师把这样的系统称为*状态空间模型*（state space model）；本章标题是在这一宽泛意义上使用该名称，而 :numref:`sec_ssm` 则在连续时间线性系统的狭义意义上使用它。

我们从门控开始——它让网络学会保留什么；随后是 2014 年的编码器–解码器，其单一状态向量造成了一个我们可以度量的瓶颈。接下来三项改动使状态变得快速而具选择性：一种可在所有位置上并行求值、并能与注意力进行计时对比的线性更新（:numref:`subsec_linear-recurrence-cost`）；从连续时间离散化得到的多时间尺度衰减；以及依赖输入的步长，让每个词元自行决定写入和遗忘多少。把状态从向量扩展为矩阵，它便成为键–值对的联想记忆，其容量可以计算，其写入规则还可用 delta 规则加以锐化。最后，穿插若干完整的注意力层，恢复了任何固定状态都不具备的精确回忆——这一混合模式已被多个生产级语言模型采用 :cite:`Lieber.Lenz.Bata.ea.2024,Qwen.Team.2025`。

初次阅读时，:numref:`sec_seq2seq`、:numref:`sec_ssm` 中的连续时间推导，以及 :numref:`sec_matrix-state` 与 :numref:`sec_deltanet` 中的分块算法都可以留待以后阅读。一些小型合成任务各自被设计用于隔离一种记忆能力，用来检验这些机制；而 :numref:`sec_gpt` 的字节级文本基准测试则检验每种混合器（mixer）在语言上的表现。

```toc
:maxdepth: 2

lstm
seq2seq
linear-recurrence
ssm
mamba
matrix-state
deltanet
hybrids
further-reading
```

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §12]{.kicker}

状态空间模型与现代循环架构<br>**门控递推 · 并行联想扫描 · 结构化与选择性 SSM · 矩阵记忆 · delta 规则 · 混合架构**
:::
:::

::: {.slide title="长上下文困境：KV 缓存与固定状态"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **因果注意力（$O(T)$ KV 缓存）：**每个词元存储 4 KB（$8$ 个 KV 头 $\times 128$ fp16），在 $T = 128\text{K}$ 时增长到每层 **$512\text{ MB}$**，分数计算需 $O(T^2 d)$ FLOPs。
- **循环状态（$O(1)$ 内存）：**把历史压缩进固定的 **$2\text{ MB}$** 状态（Mamba-2 在 $d=4{,}096$ 时），在 $T = 512$ 个词元处与 KV 缓存相交。
- **核心问题：**$O(1)$ 状态能否在 GPU 上并行训练，并达到 Transformer 的回忆能力？
:::

::: {.col .fig .big}
@fig:ch12-mrnn-kv-vs-state
:::
:::
:::

::: {.slide title="现代化循环网络的两大障碍"}
[核心挑战]{.kicker}

::: {.cols .vc}
::: {.col}
- **障碍 1 —— $O(T)$ 串行深度：**非线性的 $\tanh(\mathbf{W}_{\textrm{hh}}\mathbf{h}_{t-1})$ 阻碍 GPU 并行；而仿射跃迁（§{sec_linear-recurrence}–§{num:sec_mamba}）能以 $O(\log_2 T)$ 轮并行扫描完成。
- **障碍 2 —— 固定向量的衰减：**一维状态 $\mathbf{h}_t \in \mathbb{R}^d$ 会模糊事实；多时间尺度的 $\Delta_t$、矩阵状态 $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$，以及 delta 规则（§{sec_ssm}–§{num:sec_deltanet}）增添了键–值寻址能力。
- **统一的状态空间视角：**每个混合器都有一个**状态**、一个**写入更新**和一个**读出**。
:::

::: {.col .fig .big}
@fig:ch12-mrnn-two-obstacles
:::
:::
:::

::: {.slide title="贯穿第 §{num:chap_modern_rnn} 章的架构演进"}
[章节路线图]{.kicker}

::: {.cols .vc}
::: {.col}
- **从门控到线性扫描（§{sec_lstm}–§{num:sec_mamba}）：**从串行的 LSTM/GRU 门与 Seq2Seq 瓶颈，推进到并行的 `minGRU` 扫描、多时间尺度的 `S4D`，以及选择性的 `Mamba`。
- **从向量到矩阵记忆（§{sec_matrix-state}–§{num:sec_deltanet}）：**把状态扩展为外积键–值矩阵（`GLA`），并用在线“先读后写”式的误差校正（`GatedDeltaNet`）加以锐化。
- **稀疏注意力混合架构（§{sec_hybrids}）：**每 3 个循环层穿插 1 个完整的注意力层，以突破 Welch 重叠上限。
:::

::: {.col .fig .big}
@fig:ch12-mrnn-roadmap
:::
:::
:::

::: {.slide title="合成压力测试与语言基准测试"}
[实验方法]{.kicker}

::: {.cols .vc}
::: {.col}
- **五项针对性的能力探针：**延迟回忆（半衰期视野）、字符串反转（比特/浮点容量）、选择性复制（依赖词元的 $\Delta_t$）、联想回忆（Welch 秩上限）以及键重绑定（delta 规则的擦除）。
- **统一的语言基准测试（`SeqLM`）：**每个序列混合器都在完全相同的 4 块 pre-norm 残差堆栈内、在字节级 WikiText-103 上进行评估。
:::

::: {.col .fig .big}
@fig:ch12-mrnn-stress-tests
:::
:::
:::

::: {.slide title="如何阅读第 §{num:chap_modern_rnn} 章"}
[学习指南]{.kicker}

::: {.cols}
::: {.col}
- **核心架构主线：**沿 **§{sec_lstm}（门控）** $\to$ **§{sec_linear-recurrence}（线性递推与并行扫描）** $\to$ **§{sec_mamba}（选择性 SSM / Mamba）** $\to$ **§{sec_matrix-state}–§{num:sec_deltanet}（矩阵记忆与 DeltaNet）** $\to$ **§{sec_hybrids}（混合架构）** 一路推进。
- **历史与信息论基础（§{sec_seq2seq}）：**回顾 2014 年的编码器–解码器与翻译指标（`chrF`、`BLEU`），以度量单一状态向量随输入长度增长的饱和速度。
:::

::: {.col}
- **初读时可暂缓的数学推导：****§{sec_ssm}** 中的连续时间零阶保持离散化，以及 **§{sec_matrix-state}–§{num:sec_deltanet}** 中的块半可分分块算法。
- **受控的代码对比：**每个混合器都接入完全相同的、采用 LeCun 初始化的 pre-norm 残差 `SeqLM` 骨干网络，使差异仅反映序列混合器本身。
:::
:::

::: {.d2l-note}
**下一节（§{sec_lstm} 门控循环网络）：**sigmoid 门如何构造一条可学习的逐元素衰减路径——以及门的偏置初始化为何决定着训练能否发现长程记忆。
:::
:::

