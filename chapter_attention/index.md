# 注意力
:label:`chap_attention`

:numref:`chap_rnn` 中的循环模型一次读一个 token，把所见的一切压缩成固定大小的隐状态。如果长文档末尾的预测依赖于第一段的某个细节，循环网络就必须提前很久把那个细节写进隐状态。与其把历史压缩成单个向量，网络能否在每个位置保留一个表示、只检索当前预测所需的内容？

*注意力*（attention）正是如此做的。每次查找时，代表当前位置所寻求内容的 *查询*（query）向量与每个候选位置的 *键*（key）向量打分，softmax 把这些分数转成非负且和为 1 的权重，层返回这些位置存储的 *值*（value）向量的加权平均。由于加权平均是光滑的，梯度下降可以端到端地训练产生查询、键、值投影。并行运行若干次这样的查找即得*多头注意力*（multi-head attention）。它最初为神经机器翻译引入，使解码器能直接查阅每个源词 :cite:`Bahdanau.Cho.Bengio.2014`；后来注意力成为 Transformer 中唯一的位置混合操作 :cite:`Vaswani.Shazeer.Parmar.ea.2017`。

用全对查找取代循环引入了三个新挑战：

1. **顺序盲：** 加权和对输入的置换不变，因此位置信息必须显式注入。
2. **二次方缩放：** 给 $n$ 个 token 的所有配对打分需要 $O(n^2)$ 次操作与内存，这催生了 IO 感知的精确核与次二次方近似。
3. **机制可解释性：** 注意力权重显示一个头*在哪里*读取，而非它跨层计算*什么*函数。

前三节构建该层：可微分的键--值查找（:numref:`sec_queries-keys-values`）、缩放点积打分与布尔掩码（:numref:`sec_attention-scoring-functions`）、以及多头自注意力（:numref:`sec_multihead-attention`）。:numref:`sec_positional-information` 通过绝对、旋转（RoPE）与相对（ALiBi）位置编码解决序列顺序。接下来两节处理计算规模：:numref:`sec_attention-at-scale` 推导分块在线 softmax 核（FlashAttention），避免物化 $n \times n$ 分数矩阵；:numref:`sec_windowed-linear-attention` 考察滑窗与线性注意力变体。最后，:numref:`sec_what-attention-computes` 通过残差流、QK/OV 分解与两层归纳头分析训练好的注意力电路，:numref:`sec_attention-further-reading` 综述扩展与原始文献。

直接前往 :numref:`chap_transformers` 的读者只需前四节以及 :numref:`sec_what-attention-computes` 开头的残差流表述；计算代价各节可与 :numref:`sec_kv-cache` 和 :numref:`chap_modern_rnn` 并读。

```toc
:maxdepth: 2

queries-keys-values
attention-scoring
multihead-attention
positional-information
attention-at-scale
windowed-linear-attention
what-attention-computes
further-reading
```

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §10]{.kicker}

Attention Mechanisms: Differentiable Content-Based Retrieval<br>**查询、键与值 · 缩放点积 · 多头与 GQA · RoPE 与 ALiBi · FlashAttention · 线性注意力 · 电路**
:::
:::

::: {.slide title="从固定大小状态瓶颈到直接查找"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **循环瓶颈：** 宽 $d = 768$（GPT-2 small）的模型读 $n = 1{,}024$ 个 token，把约 $1{,}024 \times 768 \approx 786{,}000$ 个历史数字沿一条 $O(n)$ 步梯度链挤进 $768$ 个浮点数。
- **基于内容的检索：** 在每个位置保留一个表示，按需检索相关上下文。
- **可微分的软查找：** 用存储值的 softmax 加权平均取代不连续的数据库匹配，可由反向传播端到端训练。
:::

::: {.col .fig .big}
@fig:ch10-attn-rnn-vs-lookup
:::
:::
:::

::: {.slide title="核心原语：查询、键与值"}
[核心机制]{.kicker}

::: {.cols .vc}
::: {.col}
- **三个不同角色：** 每次查找把**查询** $\mathbf{q} \in \mathbb{R}^d$（当前位置寻求的内容）与 $m$ 个**键** $\mathbf{k}_i \in \mathbb{R}^d$（每个候选位置提供的内容）比较。
- **凸值混合：** 兼容性分数 $a(\mathbf{q}, \mathbf{k}_i)$ 经 softmax 形成和为 $1$ 的非负权重 $\alpha_i$：
  $$\textrm{Attention}(\mathbf{q}, \mathcal{D}) = \sum_{i=1}^m \alpha(\mathbf{q}, \mathbf{k}_i)\,\mathbf{v}_i$$
- **并行头：** 一次查找构成一个注意力**头**；并行运行 $H$ 个头使一个 token 能同时检索多个论元。
:::

::: {.col .fig}
![Soft lookup scores a query against keys and returns a convex combination of values.](../img/mdl-attention-soft-lookup.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="全对查找带来的三个挑战"}
[架构权衡]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 顺序盲：** 加权和 $\sum_i \alpha_i \mathbf{v}_i$ 置换不变、无视词序，需要绝对表、**RoPE** 或 **ALiBi**（**§{sec_positional-information}**）。
- **2. 二次方代价：** 给 $n$ 个 token 的全部配对打分耗费 $\Theta(n^2 d)$ FLOPs 与朴素 $O(n^2)$ 内存（$n=128\text{K}$ 时 $64\text{ GiB}$），这引出 **FlashAttention**（**§{sec_attention-at-scale}**）、滑窗与**线性注意力**（**§{sec_windowed-linear-attention}**）。
- **3. 机制不透明：** 注意力权重显示头*看向哪里*，而非它经 **QK/OV 电路**在残差流上计算*什么*函数（**§{sec_what-attention-computes}**）。
:::

::: {.col .fig .big}
@fig:ch10-attn-three-challenges
:::
:::
:::

::: {.slide title="本章 §{num:chap_attention} 的架构与路线图"}
[章节路线图]{.kicker}

::: {.cols .vc}
::: {.col}
- **第 1 部分：构建层（§§{sec_queries-keys-values}–§{num:sec_multihead-attention}）：** 软键--值查找、Nadaraya–Watson 核池化、$1/\sqrt{d}$ 缩放点积打分、布尔掩码代数，以及多头与分组查询注意力。
- **第 2 部分：序列顺序（§{sec_positional-information}）：** 置换等变性、正弦旋转、**RoPE**、**ALiBi** 与零样本上下文扩展。
- **第 3、4 部分：规模与电路（§§{sec_attention-at-scale}–§{num:sec_what-attention-computes}）：** 分块在线 softmax（**FlashAttention**）、滑窗、线性注意力递推与两层**归纳头**。
:::

::: {.col .fig .big}
@fig:ch10-attn-roadmap
:::
:::
:::

::: {.slide title="运行基准与学习指南"}
[教学线索]{.kicker}

每节都在可执行基准上检验其论断，并在参考 GPT-2 small 头（$d = 768, H = 12, d_h = 64$）上精确计数 FLOPs 与字节数：

| 节 | 可执行基准/模型 | 关键定量结论 |
| :--- | :--- | :--- |
| **§{sec_queries-keys-values}–§{num:sec_attention-scoring-functions}** | Nadaraya–Watson 一维回归；`ToyAligner` 置换任务 | 带宽 $\sigma$ 与 $1/\sqrt{d}$ 作为 softmax 温度防止梯度饱和 |
| **§{sec_multihead-attention}** | *"Alice gave Bob the book"*；高斯**copy-both** 任务 | 单头相对 MSE $\ge 1/2$；两头在相同 $4d^2$ 参数下达 $\sim 10^{-7}$ |
| **§{sec_positional-information}** | WikiText-103 字节上的 `TinyCharLM`（$n = 128 \to 512$） | RoPE 给出范围内最低困惑度（$7.3$）；慢对插值修复 $4\times$ 上下文 |
| **§{sec_attention-at-scale}–§{num:sec_windowed-linear-attention}** | 分块在线 softmax；融合 Flash/FlexAttention 至 $n = 32\text{K}$ | 在线 softmax 把内存从 $O(n^2)$ 降到 $O(n)$；窗口 $w = 128$ 给出 $> 30\times$ 加速 |
| **§{sec_what-attention-computes}** | 变周期重复随机模式上的 `TinyCharLM` | 两个模块学会上下文归纳（$\sim 90\%$ 精度）；单模块停在 $\sim 10\%$ |

::: {.d2l-note}
**通往第 §{num:chap_transformers} 章（Transformer）的快速通道：** 读 **§{sec_queries-keys-values}–§{num:sec_positional-information}** 与 **§{sec_what-attention-computes}** 的残差流开头；把 **§{sec_attention-at-scale}–§{num:sec_windowed-linear-attention}** 与 KV 缓存和现代 RNN 并读。
:::
:::
