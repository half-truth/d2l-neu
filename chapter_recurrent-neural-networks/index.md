# 序列模型
:label:`chap_rnn`

在花了两个章节讨论图像之后，我们以序列数据收束本书的这一部分。我们迄今构建的每个模型都期望固定形状的输入，例如表格化的属性向量或 $28 \times 28$ 的像素网格，并且独立地处理每个样本。而一句话、一段录音、一段视频或一串传感器读数则完全不同：它的长度因样本而异，其条目之间以及它们到达的先后顺序之间都强烈相关。想想 H. G. Wells《时间机器》的开篇句——它贯穿本章作为我们的数据集：

"The Time Traveller (for so it will be convenient to speak of him) was expounding a recondite matter to us."

要猜出最后一个词，必须按顺序读完它前面的十九个词。当前文可能任意长时，单个模型如何做出这个预测？

Claude Shannon 把这个问题框成了一场猜词游戏 :cite:`Shannon.1951`：他请人类读者逐字符猜测一段文字，以此估计印刷英语的可预测性。*语言模型*玩的是同一场游戏：在给定前序 token 的条件下，它为下一个 *token*（字符、子词或整词）赋予概率，并且可以把每个选中的 token 再喂回去作为下一次输入，从而生成新文本。

由于已读的历史随每一步增长，把注意力限制在最近 token 的固定窗口上就会丢弃更早的一切。*循环神经网络*（RNN）则维护一个固定大小的*隐状态*，它概括到目前为止读过的序列，并在每个 token 之后用同一组参数更新该状态。即便现代大语言模型用注意力（:numref:`chap_attention`）或结构化状态空间模型（:numref:`chap_modern_rnn`）取代了循环，本章的核心机制——子词分词、困惑度与每字节比特数评估、自回归解码——依然原样沿用。

我们先建立自回归序列预测的形式，并观察为什么多步推演比单步预测退化得快得多（:numref:`sec_sequence`）。接着，我们通过字节级字节对编码把原始文本转换成子词序列（:numref:`sec_text-sequence`），并构建基于计数的 $n$-gram 语言模型以及困惑度和每字节比特数指标（:numref:`sec_language-model`）。然后我们从零并使用高层 API 建立并实现循环神经网络语言模型（:numref:`sec_rnn`），用梯度裁剪稳定训练，并把学到的表示与 Kneser--Ney $n$-gram 比较。最后，:numref:`sec_bptt` 推导时间反向传播，解释为什么朴素 RNN 的梯度会消失或爆炸，而 :numref:`sec_decoding` 研究用于生成文本的贪心搜索、束搜索和截断采样方法。

```toc
:maxdepth: 2

sequence
text-sequence
language-model
rnn
bptt
decoding
```

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §8]{.kicker}

Sequence Models and Recurrent Neural Networks<br>**自回归 · BPE 子词分词 · 语言模型 · 困惑度与每字节比特数 · RNN · BPTT · 解码**
:::
:::

::: {.slide title="为什么固定形状的前馈模型在序列上失效"}
[动机与核心问题]{.kicker}

::: {.cols .vc}
::: {.col}
- **无界因果上下文：** 补全 H. G. Wells《时间机器》那句 20 词的开篇，需要严格按时间顺序整合前面十九个词。
- **组合上下文爆炸：** 在 1,024 token 的词表上跟踪 20 个 token 就有 $1024^{20} \approx 10^{60}$ 种上下文；即便是 3 词三元组（$n = 3$），也有 $87\%$ 的留出三元组从未在训练中出现。
- **有界状态压缩：** 序列模型必须把任意长的前缀 $x_{<t} = (x_1, \ldots, x_{t-1})$ 压缩成参数数目固定、每步 $O(1)$ 计算的固定大小表示。
:::

::: {.col .fig .big}
@fig:ch08-rnn-fixed-vs-seq
:::
:::
:::

::: {.slide title="本章 §{num:chap_rnn} 路线图：从时间序列到解码"}
[架构演进]{.kicker}

::: {.cols .vc}
::: {.col}
- **数据与表示（§§{sec_sequence}–§{num:sec_text-sequence}）：** 建立链式法则下的自回归形式（$m$ 步窗口对比潜状态 $\mathbf{h}_t$），并通过预分词的字节对编码（BPE）把原始 UTF-8 字符串转换为子词 ID。
- **概率评分与 RNN（§§{sec_language-model}–§{num:sec_rnn}）：** 用分词器无关的每字节比特数（$\textrm{bpb}$）为 Kneser–Ney $n$-gram 建立基准，然后用共享权重的 $\tanh$ 循环单元取代计数表，并由全局梯度裁剪稳定训练。
- **信用分配与解码（§§{sec_bptt}–§{num:sec_decoding}）：** 推导时间反向传播（BPTT）以解释梯度为何消失或爆炸，并把束搜索与截断采样器（$\text{top-}k$、$\text{top-}p$、$\text{min-}p$）进行比较。
:::

::: {.col .fig}
@fig:ch08-rnn-roadmap
:::
:::
:::

::: {.slide title="在 Wells 中篇小说上的端到端定量基准"}
[经验锚点]{.kicker}

::: {.cols .vc}
::: {.col}
- **推演漂移与子词压缩（§§{sec_sequence}–§{num:sec_text-sequence}）：** 线性 AR($4$) 在含噪正弦波上单步 MSE 为 $0.05$，但在 64 步推演时退化 $5\times$ 到 $0.25$；BPE-1024 把《时间机器》压缩到每 token $2.72$ 字节，且零 OOV。
- **计数与神经语言模型（§§{sec_language-model}–§{num:sec_rnn}）：** Kneser–Ney 把词三元组 PPL 从 $2{,}481 \to 300$（在小写化 BPE-1024 文本上为 $1.90$ bpb）；在原始文本上，带裁剪的 `RNNLMScratch`（$512$ 字节状态，$89\%$ 参数在词表层）达到 $2.12$ bpb，与 Kneser–Ney 三元组（$2.09$）持平。
- **梯度视野与生成（§§{sec_bptt}–§{num:sec_decoding}）：** 尽管 $\rho(\mathbf{W}_{\textrm{hh}}) \approx 1.80$，$\tanh'$ 的收缩（$\approx 0.27$）仍使梯度在 $8$ 步内衰减到 $1\%$ 以下；截断采样器把 `distinct-3` 恢复到 $\approx 0.99$。
:::

::: {.col .fig}
@fig:ch08-rnn-wells-benchmarks
:::
:::
:::

::: {.slide title="概念检验：设计一个端到端语言模型"}
[检验你的理解]{.kicker}

在深入 §{sec_sequence} 之前，先检验序列建模流水线各部件如何相互影响：

1. **分词器对比困惑度：** 模型 A 使用 27 字符词表，测试困惑度 $\textrm{PPL} = 6.5$。模型 B 使用 1,024 token 的 BPE 词表（$2.78$ 字节/token），测试困惑度 $\textrm{PPL} = 60.0$。哪个模型在每字节比特数上更好地压缩了测试文本？
2. **状态内存对比序列长度：** 一个 $h = 128$ 单元的单层 `float32` RNN，处理 32 token 窗口与 1,000,000 token 的整本书时，各需要多少字节的隐状态内存？
3. **训练与推断的错配：** 为什么自回归模型在教师强迫训练时能达到很低的单步交叉熵损失，却在自由生成时退化成重复或跑题的文本？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **模型 B 胜出：** 字符模型 A（1 字节/字符）使用 $\log_2(6.5) / 1.0 \approx 2.70$ 比特/字节，而 BPE 模型 B 使用 $\log_2(60.0) / 2.78 \approx 5.91 / 2.78 \approx 2.13$ 比特/字节。原始困惑度在不同 token 粒度之间不可比。
2. **完全相同（$512$ 字节）：** 每条序列 $128 \times 4\text{ 字节} = 512\text{ 字节}$，与长度 $T$ 无关，因为每一步 $\mathbf{h}_t$ 都原地覆盖 $\mathbf{h}_{t-1}$。
3. **暴露偏差与推演累积：** 教师强迫始终喂入真实前缀 $x_{<t}$，而生成喂回的是自采样的 token $\hat{x}_t$；一个低概率的长尾 token 或确定性循环就会把状态 $\mathbf{h}_t$ 推出训练分布。
:::
:::

::: {.slide title="要点：序列建模流水线"}
[本章综合]{.kicker}

::: {.cols .vc}
::: {.col}
- **通用子词与不变评分（§§{sec_text-sequence}–§{num:sec_language-model}）：** 预分词的字节级 BPE 消除了 `<unk>` token，同时在 $|\mathcal{V}_{\textrm{BPE}}|$ 之上保留特殊 ID；每字节比特数（$\textrm{bpb}$）在共同的无损压缩尺度上比较任意分词方式。
- **常量内存的循环与 BPTT（§§{sec_rnn}–§{num:sec_bptt}）：** 共享权重以每步 $O(1)$ 更新固定大小的状态 $\mathbf{H}_t \in \mathbb{R}^{b \times h}$；截断 BPTT 把内存限制在 $O(T_0 bh)$，全局范数裁剪防止梯度步爆炸。
- **受控的自回归解码（§{sec_decoding}）：** 长度归一化的束搜索服务于受约束任务，而温度加 $\text{top-}p / \text{min-}p$ 长尾截断消除了开放式生成中的重复循环。
:::

::: {.col .fig .big}
@fig:ch08-rnn-pipeline-summary
:::
:::
:::

