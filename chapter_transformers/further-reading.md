# 延伸阅读
:label:`sec_transformers-further-reading`

本章构建的架构共享一套共同设计：一个 Pre-LN 的残差流（:numref:`sec_transformer-block`），因果或双向的多头注意力（:numref:`sec_gpt`、:numref:`sec_transformer`），一个跨头、跨词元或跨通道压缩的键--值缓存（:numref:`sec_kv-cache`），以及要么稠密缩放（:numref:`sec_scaling-laws`）、要么通过稀疏专家路由缩放的前馈层（:numref:`sec_moe`）。本节综述建立在这些基础之上的重要架构变体与研究方向。

## 归一化的放置与残差流变体

Pre-LN(`RMSNorm` 置于每个子层之前)是大多数现代 Transformer 的默认做法，因为它保留了从输出回到第一层的不衰减恒等路径（:numref:`sec_transformer-block`）。然而，在极深的模型或长时间的 FP16/BF16 训练中，未归一化的残差流会随深度累积出很大的激活范数，而注意力分数的幅值也可能不断上漂，直到 softmax 饱和。有两类改进可以应对这一问题（:numref:`fig_norm-taxonomy`）：

![围绕子层 $f$ 放置归一化的四种方式：post-LN 对残差流本身归一化；pre-LN 只对子层输入归一化；子层后归一化（OLMo 2）只对子层输出归一化，然后加回残差流；Peri-LN（Sandwich-LN、Gemma 3）同时对子层输入和子层输出归一化。](../img/mdl-transformers-norm-taxonomy.svg)
:label:`fig_norm-taxonomy`

- **子层输出归一化（Sandwich-LN / Peri-LN）与后归一化变体。** 同时归一化每个子层的输入和输出（$x + \operatorname{Norm}(f(\operatorname{Norm}(x)))$）可以界定每次残差更新的幅值，同时保持恒等跳跃连接完整，CogView :cite:`Ding.Yang.Hong.ea.2021` 与 Gemma 2/3 :cite:`Gemma.Team.2024,Gemma.Team.2025` 都采用了这种模式。OLMo 2 :cite:`OLMo.2025` 则把 RMSNorm 移到每个子层的输出处（$x + \operatorname{Norm}(f(x))$），并与 QK-Norm 结合，在不通过“相加后归一化”对恒等路径加门控的前提下界定残差流的增长。
- **查询--键归一化（QK-Norm）。** 在计算 $QK^\top / \sqrt{d_h}$ 之前对每个头的查询和键施加 RMSNorm（:numref:`subsec_qk-norm`），可以借助 Cauchy--Schwarz 不等式界定 softmax 之前的 logits，而不受残差流增长的影响 :cite:`Henry.Dachapally.Pawar.ea.2020,Dehghani.Djolonga.Mustafa.ea.2023`。这已成为 ViT-22B、Gemma 3、Qwen3 和 OLMo 2 的标准做法。
- **深度缩放的后归一化与软截断 logits。** DeepNorm :cite:`Wang.Ma.Dong.ea.2024` 保留 Post-LN 结构，但用一个显式的、依赖深度的常数增大其跳跃路径的权重，即 $\operatorname{Norm}(\alpha x + f(x))$，其中 $\alpha = (2L)^{1/4}$，同时按 $\beta = (8L)^{-1/4}$ 缩小分支权重的初始化。两者都使每次更新相对于残差流很小，从而把 Post-LN Transformer 稳定到 1,000 层。另一种做法是，Gemma 2 通过平滑的 tanh 软截断（$c \tanh(z / c)$）来界定注意力和最终 logits，不过在较新的模型中 QK-Norm 已基本取代了注意力 logit 的软截断。

## 前馈网络与激活函数

最初的 Transformer 使用双矩阵 ReLU 前馈网络，中间宽度为 $d_{\textrm{ff}} = 4d$ :cite:`Vaswani.Shazeer.Parmar.ea.2017`。GPT-2 和 BERT 用 GELU 取代了 ReLU :cite:`Hendrycks.Gimpel.2016`。紧随 :citet:`Shazeer.2020` 之后，几乎所有现代语言模型都使用门控线性单元 :cite:`Dauphin.Fan.Auli.ea.2017`，即 **SwiGLU**（SiLU 门）或 **GeGLU**（GELU 门），中间宽度取 $d_{\textrm{ff}} \approx \frac{8}{3}d$ 并取整为对硬件友好的 128 或 256 的倍数，使得三个投影矩阵（$W_{\textrm{gate}}, W_{\textrm{up}}, W_{\textrm{down}}$）的参数与 FLOPs 预算与无门控的 $4d$ 前馈网络相匹配（:numref:`sec_transformer-block`）。在极端宽度下，**并行 Transformer 块**（PaLM :cite:`chowdhery2022palm`、ViT-22B :cite:`Dehghani.Djolonga.Mustafa.ea.2023`）从同一个归一化输入出发并行计算注意力和前馈网络（$x + \operatorname{Attn}(\operatorname{Norm}(x)) + \operatorname{FFN}(\operatorname{Norm}(x))$），从而可以把注意力与 FFN 的输入投影融合为一次大的矩阵乘法。

## 长上下文推断与缓存压缩

由于解码受内存带宽限制（:numref:`subsec_kv-cache-prefill-decode`），减少键--值缓存的访存量对高效服务至关重要：

- **分组查询注意力与多头潜在注意力。** 多查询注意力（MQA）:cite:`Shazeer.2019` 和分组查询注意力（GQA）:cite:`Ainslie.Lee-Thorp.Jong.ea.2023` 在一组组查询头之间共享键头和值头（:numref:`sec_kv-cache-reduction`）。**多头潜在注意力（MLA）**由 DeepSeek-V2 :cite:`DeepSeek-AI.2024` 提出并在 DeepSeek-V3 :cite:`Liu.Feng.Xue.ea.2024` 中沿用，它把低秩 KV 压缩（:numref:`subsec_kv-cache-low-rank`）推广为：将键和值联合投影到一个缓存在内存中的单一低维潜在向量 $c_t^{\textrm{KV}} \in \mathbb{R}^{d_c}$（$d_c \ll H d_h$），同时搭配一个解耦的低维 RoPE 键向量，使旋转位置编码在解码期间与权重吸收保持兼容。
- **滑动窗口、注意力汇聚点与混合堆叠。** 在滚动窗口的近期词元之外额外保留初始提示词元（**StreamingLLM** :cite:`Xiao.Tian.Chen.ea.2024`，:numref:`subsec_kv-cache-sinks`），可以在流式推断中维持生成质量，因为 softmax 分母会吸收初始“汇聚”词元上溢出的概率质量。若干近期架构把局部滑动窗口注意力层与全局因果注意力层交错排列（Gemma 3 中每五层局部层配一层全局层，gpt-oss 中层间交替），或者把注意力层与线性时间状态空间层/循环层交错排列（:numref:`chap_modern_rnn`）。
- **推测解码。** 由于并行验证 $m$ 个候选词元与解码单个词元的内存带宽开销几乎相同（:numref:`subsec_kv-cache-prefill-decode`），**推测解码** :cite:`Leviathan.Kalman.Matias.2023,Chen.Borgeaud.Irving.ea.2023` 借助一个快速的草稿模型（或附着于目标模型上的额外多词元预测头）提出 $m$ 个词元，并通过一种保持目标分布精确不变的拒绝采样规则，在目标模型的一次前向传播中完成验证。

## 编码器、交叉注意力与视觉骨干

- **双向编码器与检索。** 尽管因果解码器主导了开放式生成，双向编码器（:numref:`sec_transformer`）仍是稠密文本嵌入、重排序和词元级分类的主力。RoBERTa :cite:`Liu.Ott.Goyal.ea.2019` 和 DeBERTa :cite:`He.Liu.Gao.ea.2021` 改进了 BERT 的掩码语言建模预训练方案，而 ModernBERT :cite:`Warner.Chaffin.Clavie.ea.2024` 则把现代 Pre-LN、RoPE、SwiGLU 和无填充 FlashAttention 技术栈引入双向编码器。
- **视觉 Transformer 与分层混合架构。** 在中等数据规模下有效训练 ViT，依赖强数据增广与正则化（DeiT :cite:`touvron2021training`）、自监督的掩码图像块预测（MAE :cite:`he2022masked`）或自蒸馏（DINOv2 :cite:`Oquab.Darcet.Moutakanni.ea.2024`），以及 2D 旋转位置编码。对于需要多尺度特征图的稠密预测任务（检测、分割），Swin Transformer :cite:`liu2021swin` 在分层金字塔上把自注意力限制在位移后的局部 2D 窗口内，而 ConvNeXt :cite:`liu2022convnet` 则把 Transformer 块的设计选择搬回纯粹的深度可分离卷积网络。

## 缩放律与专家混合设计

- **计算最优 vs. 推断感知的缩放。** :citet:`kaplan2020scaling` 首次确立了语言模型交叉熵损失随模型规模 $N$、数据集规模 $D$ 和计算量 $C$ 的幂律缩放。:citet:`hoffmann2022training`（Chinchilla）通过 IsoFLOP 曲线表明：在固定的预训练计算量下，当 $N$ 与 $D$ 按相同比例缩放时（$D \approx 20 N$）训练损失最小。现代开放权重模型（例如在 15T 词元上训练的 Llama 3 8B，或 Qwen3）则有意让较小的模型远超 Chinchilla 比例（:numref:`sec_scaling-laws`），用总生命周期推断成本来摊销训练计算量 :cite:`Sardana.Portes.Doubov.ea.2024`。
- **稀疏专家混合。** 在 Top-$K$ 噪声门控 :cite:`Shazeer.Mirhoseini.Maziarz.ea.2017`、GShard :cite:`Lepikhin.Lee.Xu.ea.2021` 和 Switch Transformer :cite:`fedus2022switch` 的基础上，现代 MoE 模型主要在粒度上有所不同（:numref:`sec_moe`）：Mixtral 8x7B :cite:`Jiang.Sablayrolles.Roux.ea.2024` 把每个词元路由到 8 个全宽专家中的 2 个，而 Qwen3 :cite:`Yang.Li.Yang.ea.2025` 和 DeepSeek-V3 :cite:`Liu.Feng.Xue.ea.2024` 则从一百多个窄专家中选取 8 个。DeepSeek-V3 还增加了一个始终激活的共享专家 :cite:`Dai.Deng.Zhao.ea.2024`，并主要通过动态的逐专家路由器偏置 :cite:`Wang.Gao.Zeng.ea.2024` 来平衡负载，只留下很小的辅助惩罚项。稠密检查点也可以通过**稀疏升级**（sparse upcycling）:cite:`Komatsuzaki.Puigcerver.Lee-Thorp.ea.2023` 转换为 MoE 模型，即先用已训练好的稠密 FFN 初始化每个专家，再继续预训练。

[Discussions](https://d2l.discourse.group/t/36853)
