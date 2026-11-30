# 多层感知机
:label:`chap_perceptrons`

本章我们介绍你的第一批*深度*神经网络。在 :numref:`chap_classification` 中，softmax 回归为 Fashion-MNIST 服装图像的 784 个像素各分配一个固定权重再求和证据，于是无论周围是什么，每个像素对每个类别都投出同样的一票。然而一个亮像素可能属于衣袖、手提包带或衣领，只有它的邻居才能分辨。哪怕只有四个二元点，也没有单个线性层能算出两个比特的异或（XOR）——这正是 Marvin Minsky 与 Seymour Papert 在 1969 年针对 Frank Rosenblatt 的单层*感知机*（perceptron）强调的局限。

*多层感知机*（multilayer perceptron，MLP）通过在输出层之前堆叠一个或多个全连接的*隐藏层*（hidden layer）——每一层把一个仿射变换与一个非线性激活函数配对——并在*反向传播*（backpropagation）下联合训练所有层来克服这一线性障碍 :cite:`Rumelhart.Hinton.Williams.ea.1988`。我们先说明为什么线性模型在 XOR 这类特征交互上必然失败，隐藏层如何随深度把输入空间折叠成指数多的线性区域，以及常见激活函数（ReLU、GELU、sigmoid 与 $\tanh$）在求导下的行为（:numref:`sec_mlp`）。在 Fashion-MNIST 上从零实现与简洁实现一个 256 单元的 ReLU MLP（:numref:`sec_mlp-implementation`），在几乎相同的 GPU 单轮耗时下消除约五分之一的 softmax 回归分类错误（准确率约 $87\%$ 对约 $84\%$），把模糊的整件服装模板换成局部的对比度检测器。

添加隐藏层还引出深度学习的三个基础问题，它们占据了本章的其余篇幅。第一，:numref:`sec_backprop` 推导穿过 MLP 的反向模式微分的三个矩阵微积分规则，用自动微分把它们核对到机器精度，并核算训练的激活内存与 FLOP 预算。第二，:numref:`sec_numerical_stability` 追踪信号与梯度方差穿过 $K$ 层的变化，推导防止 10 层 MLP 中梯度消失与爆炸的 *Xavier* 与 *He* 初始化，并说明为什么需要随机权重来打破隐藏单元的对称性。第三，:numref:`sec_generalization_deep` 与 :numref:`sec_dropout` 检视严重过参数化的网络为何能泛化——涵盖随机标签记忆、双下降、梯度下降的隐性偏置、早停以及经*丢弃法*实现的乘性噪声正则化——随后 :numref:`sec_kaggle_house` 把整套工具用在 Kaggle 的 Ames 住房回归基准上。

```toc
:maxdepth: 2

mlp
mlp-implementation
backprop
numerical-stability-and-init
generalization-deep
dropout
kaggle-house-price
```

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §4]{.kicker}

多层感知机：打破线性屏障<br>
**隐藏层 · 反向传播 · 保方差的初始化 · 泛化 · 丢弃法 · Kaggle**
:::
:::

::: {.slide title="为什么线性分类器在真实任务上撞上天花板"}
[核心问题]{.kicker}

::: {.cols .vc}
::: {.col}
- **没有特征交互（XOR）：** 在异或中翻转输入比特 $x_1$ 是否反转输出取决于 $x_2$；没有任何单个超平面能分开 $\{0, 1\}^2$ 的全部四个角点。
- **无上下文的像素权重：** 在 Fashion-MNIST 中，一个亮像素对其类别的投票完全相同，无论邻居构成的是衣领、衣袖还是手提包带，线性准确率因此封顶在约 $84\%$。
- **深度学习的解法：** 插入隐藏层 $\mathbf{H} = \phi(\mathbf{X}\mathbf{W}^{(1)} + \mathbf{b}^{(1)})$，与输出分类器联合学习非线性特征组合（准确率约 $87\%$）。
:::

::: {.col .fig .big}
@fig:ch04-mlp-xor-ceiling
:::
:::
:::

::: {.slide title="深度网络的三个根本挑战"}
[深度带来什么]{.kicker}

::: {.cols .vc}
::: {.col}
1. **高效的梯度计算：** 有限差分每步需要 $203{,}530$ 次前向传播；*反向传播*把前向激活缓存在 GPU 内存里，一次反向扫描算出全部梯度。
2. **跨深度的数值稳定性：** 穿过 $K$ 层，信号与梯度要经过 $K$ 个权重与斜率矩阵的乘积，需要保方差的 *Xavier* 与 *He* 初始化。
3. **插值之外的泛化：** 过参数化的 MLP 能记忆随机噪声，却经 SGD 的隐性偏置、早停与*丢弃法*在真实数据上泛化。
:::

::: {.col .fig .big}
@fig:ch04-mlp-three-challenges
:::
:::
:::

::: {.slide title="贯穿全章的运行基准：Fashion-MNIST"}
[运行示例]{.kicker}

::: {.cols .vc}
::: {.col}
- **Softmax 基线（$784 \to 10$）：** $7{,}850$ 个参数（$n = 256$ 时 $0.8\textrm{ MB}$ 激活），验证准确率停在约 $84\%$。
- **1 与 2 个隐藏层的 ReLU MLP：** 扩展到 $203{,}530$–$269{,}322$ 个参数，在几乎完全相同的每轮 GPU 墙钟时间下达到约 $87\%$ 的准确率。
- **10 层深度测试（$795{,}658$ 个参数）：** 在 $\mathcal{N}(0, 0.01^2)$ 初始化下冻死在 $10\%$ 的随机水平，但在 He 初始化（$\tau = \sqrt{2/n_{\textrm{in}}}$）下干净地训练到 $85\text{--}87\%$。
:::

::: {.col .fig .big}
@fig:ch04-mlp-benchmark-ladder
:::
:::
:::

::: {.slide title="本章的架构与数学路线图"}
[章路线图]{.kicker}

::: {.cols .vc}
::: {.col}
- **表征与特征：** 非线性激活阻止线性坍缩，随深度把空间折叠成 $2^m$ 块，并学习对比度模式以取代整件服装的模板。
- **优化与稳定性：** 三条局部 VJP 规则（$\mathbf{X}^\top\mathbf{G}$、$\mathbf{G}\mathbf{W}^\top$、$\odot\,\phi'$）以约 $2\times$ 前向 FLOPs 运行；令 $h\tau^2\mathbb{E}[\phi'(z)^2] = 1$ 防止消失/爆炸的乘积。
- **泛化与表格机器学习：** 双下降、最小范数隐性偏置、反转丢弃法 $h' = \xi h / (1 - p)$，以及无泄漏的 Kaggle 5 折交叉验证。
:::

::: {.col .fig .big}
@fig:ch04-mlp-chapter-roadmap
:::
:::
:::

::: {.slide title="本章的概念自查与学习指南"}
[检查与综合]{.kicker}

在进入第一节之前，用两个贯穿后续各节的基础问题检验你的直觉：

1. **线性坍缩：** 若堆叠 10 个宽度 $256$ 的全连接层而不加激活函数（$\phi(z) = z$），这个网络的表达能力是否强于单个 $784 \times 10$ 的线性层？
2. **内存 vs. 参数：** 在大小 $n = 256$ 的小批量上训练深度网络时，为什么即便每个隐藏层都比输入窄，激活内存也很容易超过参数内存？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **不：** $(\mathbf{X}\mathbf{W}^{(1)})\mathbf{W}^{(2)}\cdots\mathbf{W}^{(10)}$ 乘出来只是一个秩至多 $256$ 的单一矩阵 $\mathbf{X}\mathbf{W}$（在输出处至多 $10$）。非线性激活对阻止代数坍缩必不可少。
2. **批量缩放：** 权重矩阵 $\mathbf{W}^{(k)} \in \mathbb{R}^{h \times h}$ 存 $h^2$ 个浮点数、与批量大小无关；而它缓存的前向激活 $\mathbf{H}^{(k)} \in \mathbb{R}^{n \times h}$ 每层存 $nh$ 个浮点数，随批量大小 $n$ 与深度 $K$ 线性增长。
:::
:::

