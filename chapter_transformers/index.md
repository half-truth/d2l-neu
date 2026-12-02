# Transformer（转换器）
:label:`chap_transformers`

:numref:`chap_attention` 发展了多头注意力层、位置编码，以及可扩展到长上下文的各类注意力变体。然而，注意力本身只是一个词元混合算子：若没有逐词元的非线性变换、残差连接与归一化，单纯堆叠注意力层并不能得到一个可训练的深层网络。本章把注意力组装成完整的 **Transformer** 架构 :cite:`Vaswani.Shazeer.Parmar.ea.2017`，并研究它们如何被训练、服务与扩展。

我们首先从零构建并训练因果堆叠。:numref:`sec_transformer-block` 在 pre-norm 残差流（`RMSNorm` 与 `SwiGLU`）中把多头注意力与逐位置前馈网络配对，说明为何残差投影缩放（$1/\sqrt{2L}$）与查询--键归一化能让信号范数和注意力 logits 在深层堆叠中保持有界。:numref:`sec_gpt` 把这些因果块堆叠在词元嵌入与权重共享的语言建模头之间，在 WikiText-103 上训练一个字节级 GPT，并与参数匹配的循环基线比较；加载预训练的 GPT-2 权重（`124M`）考察温度采样与 top-$k$ 采样，并提炼出现代开放权重 LLM 共用的架构配方（:numref:`sec_modern-recipe`）。由于朴素的自回归生成在每一步都要重算整个前缀，:numref:`sec_kv-cache` 引入键--值缓存，在硬件屋顶线上对比受算力约束的 prefill 与受内存带宽约束的 decode，并从头数（分组查询与多查询注意力）、通道宽度（低秩键--值投影）和序列长度（带注意力汇聚点的滑动窗口）三个维度压缩缓存。

并非所有任务都是因果文本生成。:numref:`sec_transformer` 对比因果解码器、经掩码语言建模训练的双向编码器 :cite:`Devlin.Chang.Lee.ea.2018`，以及由交叉注意力耦合的序列到序列编码器--解码器，包括固定尺寸的隐变量瓶颈 :cite:`Jaegle.Gimeno.Brock.ea.2021`。:numref:`sec_vision-transformer` 随后把双向编码器直接用于图像：将互不重叠的像素块投影为词元嵌入 :cite:`Dosovitskiy.Beyer.Kolesnikov.ea.2021`，并在学得的二维位置结构与数据效率上同参数匹配的 ResNet 比较。

最后，我们转向扩展与条件计算。:numref:`sec_scaling-laws` 统计参数量（$N \approx 12 L d^2$）与训练 FLOPs（$C \approx 6 N D$），训练一个含 15 个模型的网格，用已发表的 Chinchilla 幂律拟合 :cite:`kaplan2020scaling,hoffmann2022training` 画出 IsoFLOP 曲线与算力最优分配，并解释为何全生命周期的推理成本会把现代预训练推向更小的模型、在远超 Chinchilla 每参数词元比的情况下训练。:numref:`sec_moe` 用一组路由专家替换稠密前馈网络 :cite:`Shazeer.Mirhoseini.Maziarz.ea.2017,fedus2022switch`，从而把存储的参数容量与每词元的 FLOPs 解耦，并比较辅助损失均衡与无损失的路由偏置控制 :cite:`Wang.Gao.Zeng.ea.2024`；:numref:`sec_transformers-further-reading` 则综述归一化位置、隐注意力与推测解码等方面的扩展。

```toc
:maxdepth: 2

transformer-block
gpt
kv-cache
encoders-decoders
vision-transformer
scaling-laws
moe
further-reading
```

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §11]{.kicker}

Transformer：从单个模块到前沿架构<br>**残差流 · pre-norm 与 SwiGLU · GPT · KV 缓存与屋顶线 · 编码器与 ViT · 缩放律 · 专家混合**
:::
:::

::: {.slide title="为什么仅有注意力还不够"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **缺少逐词元的非线性：** 没有逐位置 FFN，堆叠的注意力层无法在每个词元向量内部合成层次化的非线性特征。
- **深层不稳定与带宽墙：** 深层堆叠需要 pre-norm 残差流；生成时还要从 HBM 流式读取全部 $12 L d^2$ 个模块权重与 KV 缓存。
:::

::: {.col .fig .big}
@fig:ch11-tf-why-block
:::
:::
:::

::: {.slide title="第 §{num:chap_transformers} 章的四个架构支柱"}
[架构路线图]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 构建与训练（§§{sec_transformer-block}–§{num:sec_gpt}）：** pre-norm、`RMSNorm`、`QK-Norm`、$1/\sqrt{2L}$ 缩放、`SwiGLU`，以及仅解码器 GPT 预训练。
- **2. 服务与压缩（§{sec_kv-cache}）：** KV 缓存、屋顶线分析、GQA、低秩 MLA 与注意力汇聚点。
- **3. 改造与扩展（§§{sec_transformer}–§{num:sec_moe}）：** 编码器、交叉注意力、ViT 图像块、Chinchilla 缩放律与稀疏专家混合（MoE）。
:::

::: {.col .fig .big}
@fig:ch11-tf-four-pillars
:::
:::
:::

::: {.slide title="贯穿第 §{num:chap_transformers} 章的单 GPU 实测基准"}
[运行示例]{.kicker}

::: {.cols .vc}
::: {.col}
- 本章的每一项架构机制都在可复现的模型上得到验证，这些模型可在单块 GPU 上于数分钟内完成训练或性能剖析：
- **端到端验证：** 从 32 层初始化审计与字节级 WikiText-103 预训练，到 RTX 4090 屋顶线剖析、含 15 个模型的缩放网格，以及 8 专家 MoE 路由。
:::

::: {.col .fig .big}
@fig:ch11-tf-benchmarks
:::
:::
:::

::: {.slide title="从 2017 年的 Transformer 到现代配方"}
[现代配方]{.kicker}

::: {.cols .vc}
::: {.col}
- 本章的每个模型都是同一个参数化构造函数的实例，其默认设置与前沿开放权重 LLM 一致（`RMSNorm`、`RoPE`、`SwiGLU`、GQA/MLA、MoE）。
- **下一节（§{sec_transformer-block} Transformer 模块）：** pre-norm 的位置、`RMSNorm`、`QK-Norm` 与 `SwiGLU` 如何防止词元塌缩，并让梯度在深层堆叠中保持良好行为。
:::

::: {.col .fig .big}
@fig:ch11-tf-modern-recipe
:::
:::
:::
