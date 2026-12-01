# Modern Convolutional Neural Networks
:label:`chap_modern_cnn`

掌握了卷积层的机制与 LeNet（:numref:`chap_cnn`）之后，我们现在追溯十年间的卷积架构设计——从 2012 年 AlexNet 在 ImageNet 上的突破，到 2020 年代初卷积网络与视觉 Transformer 的对话。我们不把每个里程碑式的模型当作孤立的产物，而是追问是什么瓶颈催生了每一次设计步骤，并在整章中携带一套不断累积的工具箱。

开头的几节从手工接线的层走向模块化构件。AlexNet（:numref:`sec_alexnet`）展示了当大型带标注数据集与 GPU 汇合时，端到端特征学习如何超越手工设计的视觉流水线——它引入了 ReLU 激活、dropout、数据增强，以及本章通篇复用的预热加余弦学习率调度，同时暴露出卷积计算量与稠密头部参数量之间的悬殊失衡。VGG、Network in Network（NiN）与 GoogLeNet（:numref:`sec_blocks`）针对这一失衡，把网络组织成可重复的 $3 \times 3$ 块，用 $1 \times 1$ 卷积在每个像素上混合通道，用全局平均池化取代庞大的稠密头部，并在"起始层–主体–头部"布局中组合并行的多尺度分支。

中间几节扩展深度与硬件效率。归一化层（:numref:`sec_batch_norm`）沿小批次或在单个样本内部标准化中间激活，使隐藏层对权重尺度不敏感，并把可用的学习率拓宽几个数量级。残差网络（:numref:`sec_resnet`）通过加性捷径 $\mathbf{x} + g(\mathbf{x})$——在 $g = 0` 时保持恒等映射——解决了深度朴素堆叠的优化退化问题，随后经由分组卷积（ResNeXt）与特征拼接（DenseNet）扩展了该块。高效卷积网络（:numref:`sec_efficient_cnns`）经由深度可分离分解、倒置瓶颈、复合缩放、压缩-激励门控与结构重参数化，把延迟、内存与能耗提升到与准确率同等的地位，并说明为何运算次数常常与 GPU 墙钟时间相背离。

结尾几节把训练方法与架构解耦。现代训练配方（:numref:`sec_training_recipes`）表明，当代的优化与正则化——AdamW、余弦预热、标签平滑、Mixup、CutMix、随机深度与权重平均——在不改变 ResNet 的情况下为 ImageNet 准确率贡献了几个百分点。固定这样的配方后，ConvNeXt（:numref:`sec_convnext`）逐步现代化一个 ResNet，使其在不使用注意力的情况下比肩层次化视觉 Transformer；卷积设计空间（:numref:`sec_cnn-design`）则比较跨采样总体的经验误差分布，提炼出 RegNet 家族的简单结构规则。

```toc
:maxdepth: 2

alexnet
blocks
batch-norm
resnet
efficient-convnets
training-recipes
convnext
cnn-design
```

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §7]{.kicker}

Modern Convolutional Neural Networks<br>**AlexNet · 块结构 · 归一化 · 残差捷径 · 高效卷积网络 · 训练配方 · ConvNeXt · RegNet**
:::
:::

::: {.slide title="Why Stacking More LeNet Layers Fails in Practice"}
[核心问题]{.kicker}

::: {.cols .vc}
::: {.col}
- **信号与退化漂移：** sigmoid 把梯度缩小 $\le 1/4^L$ 倍；即使加上 ReLU + BN，56 层的朴素网络也比 20 层的训练得更差（损失约 $0.28$ 对 $0.20$）。
- **92% 的稠密头部膨胀 & FLOPs vs. 延迟：** AlexNet/VGG 把超过 92% 的权重放进头部；深度卷积把乘加削减 $8\times$，却撞上 GPU 内存带宽的极限。
- **被混淆的配方：** 仅现代训练配方（LAMB、BCE 损失、RandAugment/Mixup/CutMix、600 个周期）就能为未改动的 ResNet-50 增加 $4.3$ 个点（$76.1\% \to 80.4\%$）。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-four-scaling-barriers
:::
:::
:::

::: {.slide title="Architectural Toolkit Across the Chapter"}
[本章路线图]{.kicker}

::: {.cols .vc}
::: {.col}
- **§§{sec_alexnet}–§{num:sec_blocks}（AlexNet、VGG、NiN、GoogLeNet）：** 在"起始层–主体–头部"模板内的 ReLU、dropout、$3 \times 3$ 块、$1 \times 1$ 瓶颈与全局平均池化。
- **§§{sec_batch_norm}–§{num:sec_resnet}（归一化与残差）：** BatchNorm、LayerNorm、GroupNorm、加性捷径 $\mathbf{x} + g(\mathbf{x})$、分组的 ResNeXt 块与 DenseNet 拼接。
- **§§{sec_efficient_cnns}–§{num:sec_cnn-design}（效率、配方、ConvNeXt、RegNet）：** 深度分解、RepVGG 融合、AdamW/Mixup/EMA、$7 \times 7$ ConvNeXt 块与总体误差 CDF。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-decade-evolution-arc
:::
:::
:::

::: {.slide title="Three Unifying Design Invariants"}
[核心思维模型]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 每 FLOP 的感受野 & GAP：** 堆叠的 $3 \times 3$ 卷积以更多非线性跨越 $5 \times 5$（$18c^2$ 对 $25c^2$）或 $7 \times 7$（$27c^2$ 对 $49c^2$）的范围；GAP 消除了 4300 万参数的头部。
- **2. 尺度不变性与嵌套类：** $\textrm{BN}(a\mathbf{w}^\top\mathbf{h}) = \textrm{BN}(\mathbf{w}^\top\mathbf{h})$，且 $\mathbf{x} + g(\mathbf{x})$ 在 $g=0` 处保持恒等（`$\mathcal{F} \subseteq \mathcal{F}'$）。
- **3. 因式分解 vs. 强度：** 深度可分离卷积把乘加削减到 $1/c_\textrm{o} + 1/k^2 \approx 1/9$，但每次内存读取只对应 $9$ 对 $9c_\textrm{o}$ 次乘加。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-three-unifying-invariants
:::
:::
:::

::: {.slide title="Controlled Fashion-MNIST Running Benchmark"}
[受控的 Fashion-MNIST 滚动基准]{.kicker}

::: {.cols .vc}
::: {.col}
- **AlexNet $\to$ 四分之一 VGG / ResNet-18：** 准确率从 $91\%$ 攀升到 $93\text{--}94\%`，同时参数从 `$46.8\textrm{M}$ 缩到 $11.2\textrm{M}$（使用 GAP 时为 $0.6\textrm{M}$）。
- **BNLeNet 与 ResNet-56：** BatchNorm 把可用学习率区间拓宽 $300\times$（$\eta_0 \in [0.03, 10]$）；残差跳连扭转 56 �网络的退化。
- **ConvNeXt 与 RegNetX32：** 分别以 $3.38\textrm{M}$ 与 $0.52\textrm{M}$ 参数（小 $21\times$）追平 ResNet-18（约 $94\%$）。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-pareto-scoreboard
:::
:::
:::

