# 延伸阅读
:label:`sec_ssm-further-reading`

在本章中，你构建了现代长上下文模型与注意力搭配使用的循环层，追溯了它们在 LSTM 中的根源，并衡量了固定大小状态在何处力不从心。这些文献大多不足五年，而且并非全部都会流传下去。本节梳理本章未涵盖的扩展与开放问题，并给出参考实现与教程。

## 循环与注意力并举

### 实践中的混合模型

:numref:`sec_hybrids` 的练习中提出过这样的问题：混合架构需要多少注意力，注意力应放在架构的哪个位置；第三个问题是滑窗注意力能否取代全局注意力。:citet:`Waleffe.Byeon.Riach.ea.2024` 的同规模 8B 参数对比将 24 层 Mamba-2 与 4 层注意力（约占含 MLP 在内全部层的 8%）混合，把一层 Mamba-2 放在最前从而无需位置嵌入，并使注意力层均匀分布。在这一比例下，该混合架构在全部十二项标准基准上持平或超过 Transformer，而纯 Mamba 模型在五样本 MMLU 与电话簿查找任务上落后。

生产级模型的精确配比各不相同：Qwen3-Next :cite:`Qwen.Team.2025` 与 Kimi Linear :cite:`Kimi.Team.2025b` 在 delta 规则循环之间（:numref:`sec_deltanet`）每四层放一层注意力，Jamba :cite:`Lieber.Lenz.Bata.ea.2024,Jamba.Team.2024` 是八层一放，Nemotron-H :cite:`NVIDIA.2025` 则保留 Mamba-2 层。Griffin :cite:`De.Smith.Fernando.ea.2024` 完全舍弃全局注意力，将两层门控对角循环与一层滑窗注意力交错（:numref:`sec_windowed-linear-attention`）；由于一个窗口只保存最近 $w$ 个 token，一旦上下文超过窗口宽度，精确查找就会退化。

### 从 Transformer 蒸馏

与其从零预训练一个循环或混合模型，不如转换一个预训练的 Transformer：用其注意力投影初始化矩阵状态层（:numref:`sec_matrix-state`），再做蒸馏。:citet:`Wang.Paliotta.May.ea.2024` 保留一部分注意力层构成混合架构，而 :citet:`Bick.Li.Xing.ea.2024` 逐步对齐注意力图、隐藏状态和最终输出，仅用 3B–5B token——不到原始预训练预算的 1%。

### 在固定状态与完整缓存之间

有两种设计介于固定大小状态与完整 KV 缓存之间。Based :cite:`Arora.Eyuboglu.Zhang.ea.2024` 将 $\exp(\mathbf{q}^\top\mathbf{k})$ 的二阶泰勒近似与精确滑窗注意力配对，直接以状态大小换取回忆能力。对数线性注意力 :cite:`Guo.Yang.Goel.ea.2025` 为每个二进制分块的历段（越久远长度越翻倍）维护一个矩阵状态，因此内存以 $O(\log T)$ 增长，并可直接应用于 Mamba-2 与 Gated DeltaNet。

## 写入矩阵记忆

### 固定状态模型的表达能力

有些序列任务对对角或时不变线性递归来说，无论状态多大都遥不可及。考虑在一系列交换动作之下追踪五只杯子下的小球——即在对称群 $S_5$ 中复合置换。:citet:`Merrill.Petty.Sabharwal.2024` 证明，采用对角或固定转移的状态空间模型（包括 S4 与 Mamba）与 Transformer 一样，只能计算常数深度阈值电路类 $\mathsf{TC}^0$ 中的函数。复合五个或更多元素的置换对 $\mathsf{NC}^1$（对数深度电路）是完全的，因此落在 $\mathsf{TC}^0$ 之外，除非 $\mathsf{TC}^0 = \mathsf{NC}^1$。（杯子只有三或四只时，对称群是可解群，仍落在 $\mathsf{TC}^0$ 之内。）

由于 delta 规则的转移 $\mathbf{I} - \beta_t \mathbf{k}_t\mathbf{k}_t^\top$ 依赖于输入且非对角，$\mathsf{TC}^0$ 这道屏障并不能将其排除。然而，:citet:`Grazzi.Siems.Franke.ea.2025` 证明，在有限精度下，任何转移特征值严格落在 $[0, 1]$ 内的线性递归都无法计算奇偶性，因而无法在任意长度上追踪交换。标准 `GatedDeltaNet` 使用的 $\beta_t \in (0, 1)$ 来自 sigmoid，正落在此限制之下。允许 $\beta_t \in (0, 2)$ 则让转移可以取到负特征值：在 $\beta_t = 2$ 且键为 $(\mathbf{e}_i - \mathbf{e}_j)/\sqrt{2}$ 时，$\mathbf{I} - 2\mathbf{k}_t\mathbf{k}_t^\top$ 是一个交换坐标 $i$ 与 $j$ 的反射。:numref:`subsec_dn-state-tracking` 用这个变体训练奇偶性任务。

### 广义 delta 规则、指数门与网络记忆

- **广义 delta 规则。** RWKV-7 :cite:`Peng.Zhang.Goldstein.ea.2025` 解开了 delta 规则的秩一投影：让每个坐标按各自的速率衰减，沿一个键向量擦除，沿另一个不同的键向量写入，得到一种非对称转移，可识别任何正则语言。DeltaProduct :cite:`Siems.Carstensen.Zela.ea.2025` 为每个 token 复合多个反射 $\prod_i (\mathbf{I} - \beta_i\mathbf{k}_i\mathbf{k}_i^\top)$，使单步即可表示更高秩的置换。
- **指数门。** sigmoid 输入门会把任何单个 token 的写入权重限制在 $1$ 以内。xLSTM 的 mLSTM :cite:`Beck.Poppel.Spanring.ea.2024,Beck.Poppel.Lippe.ea.2025` 使用指数输入门，配合一个运行归一化状态以及 :numref:`sec_attention-at-scale` 的在线 log-max 稳定化。
- **网络记忆。** TTT :cite:`Sun.Li.Dalal.ea.2024` 与 Titans :cite:`Behrouz.Zhong.Mirrokni.2025` 推广了 :numref:`sec_deltanet` 的在线梯度视角：把矩阵 $\mathbf{S}_t$ 换成一个由逐 token 梯度步更新的线性层或小型 MLP（Titans 还带动量与权重衰减）。非线性快权重能否在每字节状态上回忆起比同等参数量的矩阵更多的关联，仍是悬而未决的问题。

## 状态空间模型与长卷积

### 以多项式投影换取记忆

:numref:`sec_ssm` 将 S4D 的速率初始化为 $\lambda_n = -n$。这一选择源自 HiPPO :cite:`Gu.Dao.Ermon.ea.2020`，后者维护对输入历史 $x(s)$（$s \le t$）的最佳 $(N-1)$ 次正交多项式逼近的系数。这些系数满足一个带固定下三角 HiPPO 矩阵 $\mathbf{A}$ 的线性常微分方程。S4 :cite:`Gu.Goel.Re.2022` 使系统时不变（对应于在指数扭曲历史上的 Legendre 多项式 :cite:`Gu.Johnson.Timalsina.ea.2023`），并把 $\mathbf{A}$ 分解为一个正规矩阵加一个低秩修正，以便快速求核。S4D :cite:`Gu.Gupta.Goel.Re.2022` 表明，只保留对角项（复特征值，或实对角 $-1, \ldots, -N$）即可用一小部分的机制恢复几乎相同的性能。S5 :cite:`Smith.Warrington.Linderman.2023` 把逐通道的标量 SSM 换成单个经并行扫描求值的多输入、多输出对角 SSM（:numref:`subsec_parallel-scans`），Gu 的学位论文 :cite:`Gu.2023` 对这条工作线做了综述。

### Mamba 的后继者、直接线性递归与长卷积

- **Mamba-2 与 Mamba-3。** Mamba-2 :cite:`Dao.Gu.2024` 在每个头内共享一个标量衰减，从而把训练化为 :numref:`sec_matrix-state` 的矩阵乘分块形式。Mamba-3 :cite:`Lahoti.Li.Chen.ea.2026` 引入梯形离散化、用于旋转追踪的复状态，以及在自回归解码时提高算术强度的多输入更新。
- **线性递归单元（LRU）。** :citet:`Orvieto.Smith.Gu.ea.2023` 直接用单位圆盘内的复特征值和输入归一化 $\sqrt{1 - |\lambda|^2}$ 参数化一个离散对角递归，在 Long Range Arena 上媲美连续时间 SSM，并启发了 Griffin 中使用的实值 RG-LRU。
- **长卷积。** H3 :cite:`Fu.Dao.Saab.ea.2023` 将一个移位 SSM 与一个乘性关联 SSM 串联，Hyena :cite:`Poli.Massaroli.Nguyen.ea.2023` 则把 SSM 核整个换成一个隐式参数化的全长滤波器，经 FFT 在 $O(T \log T)$ 内求值。由于一般长卷积缺少支持 $O(1)$ 解码的紧凑循环状态，语言模型大多偏向循环 SSM，而长卷积在基因组学中仍然流行。

## 超越语言

在语言建模之外，对图像块的双向扫描支撑起 Vision Mamba :cite:`Zhu.Liao.Zhang.ea.2024` 与 VMamba :cite:`Liu.Tian.Zhao.ea.2024`；多尺度 S4 堆叠在 SaShiMi :cite:`Goel.Gu.Donahue.ea.2022` 中为原始音频波形建模；百万核苷酸尺度的基因组上下文则在 HyenaDNA :cite:`Nguyen.Poli.Faizi.ea.2023` 中用长卷积建模，或在 Caduceus :cite:`Schiff.Kao.Gokaslan.ea.2024` 中用反向互补等变的双向 Mamba 层建模。

## 参考实现与教程

- **实现：** [The Annotated S4](https://srush.github.io/annotated-s4/)（Rush & Karamcheti，2022）逐行构建完整的 S4；[state-spaces/mamba](https://github.com/state-spaces/mamba)（Gu & Dao）提供 Mamba 与 Mamba-2 `ssd_minimal` 的参考实现，[mamba-minimal](https://github.com/johnma2006/mamba-minimal) 则给出单文件 PyTorch 版 Mamba（:numref:`sec_mamba`）；[flash-linear-attention](https://github.com/fla-org/flash-linear-attention) 为 GLA、DeltaNet 与 Gated DeltaNet 提供 Triton 核（:numref:`sec_matrix-state` 与 :numref:`sec_deltanet`）；[Gated DeltaNet for Linear Attention](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch04/08_deltanet)（Raschka，2025）提供了一个从零开始讲解 Gated DeltaNet 混合架构的教程；[zoology](https://github.com/HazyResearch/zoology) 则提供 :numref:`sec_matrix-state` 与 :numref:`sec_hybrids` 所用的合成关联回忆基准套件。
- **阐释与综述：** [On the Tradeoffs of SSMs and Transformers](https://goombalab.github.io/blog/2025/tradeoffs/) 与 [State Space Duality (Mamba-2), parts I–IV](https://goombalab.github.io/blog/2024/mamba2-part1-model/)（Gu & Dao，2024–2025）；[A Visual Guide to Mamba and State Space Models](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-mamba-and-state)（Grootendorst，2024）；[DeltaNet Explained, parts I–III](https://sustcsonglin.github.io/blog/2024/deltanet-1/)（Yang，2024）；以及阐述 :numref:`sec_deltanet` 末尾记忆的统一回归视角的 [Test-Time Regression](https://arxiv.org/abs/2501.12352)（Wang, Shi & Fox，2025）。

[讨论区](https://d2l.discourse.group/t/36786)
