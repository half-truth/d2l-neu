# Convolutional Neural Networks
:label:`chap_cnn`

到目前为止，我们构建的每个图像分类器都忽略了图像的空间几何，把二维像素网格展平成一维向量。:numref:`chap_perceptrons` 中的 MLP 把一张 $28 \times 28$ 的 Fashion-MNIST 照片当作 784 个数的无序列表：如果我们对每张图像的像素施加同一个固定的随机置换并重新训练，MLP 会得到完全相同的准确率——尽管打乱后的图像在人眼看来是纯粹的雪花噪声。人类通过轮廓和纹理识别一只运动鞋，而这些是由*相邻*像素构成的模式，并且无论轮廓出现在画面中的哪个位置，其含义都相同。

神经科学提供了一个早期线索。在对猫和猴子的经典实验中，Hubel 和 Wiesel 发现早期视觉皮层的神经元会对视野中局部区域内的定向边缘和条带做出响应——即每个神经元的*感受野*
:cite:`Hubel.Wiesel.1959,Hubel.Wiesel.1962,Hubel.Wiesel.1968`。后来，:citet:`Field.1987` 用一小组在图像每个位置上滑动的局部滤波器，在自然图像上建模了这些响应（:numref:`field_visual`）。

![六种感受野滤波器及其对自然图像的响应，改编自 :citet:`Field.1987`。左图是滤波器，中图是输入图像，右图是以与各滤波器尺寸成比例的间隔采样的滤波响应。不同的滤波器响应不同的局部边缘模式。](../img/field-visual.png)
:label:`field_visual`

受这些发现启发，Fukushima 的 Neocognitron :cite:`Fukushima.1980`
把局部检测器组织成在空间中重复的层级结构，而 LeCun 及其合作者展示了如何通过反向传播端到端地训练这类架构来识别手写邮编
:cite:`LeCun.Boser.Denker.ea.1989,LeCun.Jackel.Bottou.ea.1995`。训练好的视觉网络的更深层甚至与灵长类视觉通路的高级阶段表现出表征上的相似性
:cite:`Kuzovkin.Vicente.Petton.ea.2018`，不过生物学只是架构上的灵感来源，而非硅基计算的蓝图。

这些架构的核心是*卷积层*，它把一小组共享的权重核在图像的每个邻域上滑动。每个输出单元只依赖附近的像素，平移输入只是简单地平移输出，从而把局部性与平移等变性直接构建进网络，同时把参数量削减几个数量级。这些*卷积神经网络*（CNN）推动了 ImageNet 上的分水岭式突破
:cite:`Deng.Dong.Socher.ea.2009,Krizhevsky.Sutskever.Hinton.2012`，并与视觉变换器（:numref:`chap_transformers`）一道，至今仍是计算机视觉的基石。

本章分三步从第一性原理推导并构建 CNN。我们首先证明：对稠密层施加局部性与平移等变性约束后，卷积是唯一的线性选择（:numref:`sec_why-conv`）；然后实现二维互相关，用梯度下降学出一个边缘检测核，把卷积改写为矩阵乘法（*im2col*），并追踪堆叠层如何拓宽感受野（:numref:`sec_conv_layer`）。接着，我们通过填充、步幅与扩张（:numref:`sec_padding`）、多通道滤波器组与 $1 \times 1$ 瓶颈（:numref:`sec_channels`），以及局部与全局池化（:numref:`sec_pooling`）来控制空间分辨率、视野与特征容量。最后，我们把这些部件组装成 LeNet（:numref:`sec_lenet`），在 Fashion-MNIST 上与我们的 MLP 对比，检查其学到的第一层滤波器，并在像素打乱的图像上重训 LeNet——根据对称性，打乱不改变 MLP 的准确率——以分离空间归纳偏置的贡献。现代深度卷积架构见 :numref:`chap_modern_cnn`。

```toc
:maxdepth: 2

why-conv
conv-layer
padding-and-strides
channels
pooling
lenet
```

## Resources and Further Reading {.unnumbered}

以下资源配合本章各节使用；每条都注明了对应的节。除非特别说明，全部可在线免费获取。

**书籍**

- [Deep Learning（Goodfellow, Bengio & Courville）](https://www.deeplearningbook.org/)：免费 HTML；第 9 章详细展开稀疏交互、参数共享与等变性（:numref:`sec_why-conv`、:numref:`sec_pooling`）。
- [Understanding Deep Learning（Simon J. D. Prince）](https://udlbook.github.io/udlbook/)：免费 PDF；第 10 章以清晰的几何图示讲解卷积、步幅、扩张与感受野（:numref:`sec_conv_layer`、:numref:`sec_padding`）。
- [Neural Networks and Deep Learning（Michael Nielsen）](http://neuralnetworksanddeeplearning.com/chap6.html)：免费在线；第 6 章从第一性原理介绍卷积层、共享权重与池化（:numref:`sec_conv_layer`、:numref:`sec_pooling`）。

**课程与视频**

- [Stanford CS231n: Deep Learning for Computer Vision](https://cs231n.github.io/convolutional-networks/)：免费讲义；"Convolutional Networks" 模块（层算术、参数计数、层模式）是本章广泛使用的在线配套材料（:numref:`sec_padding`、:numref:`sec_channels`）。
- [Michigan EECS 498-007: Deep Learning for Computer Vision（Justin Johnson）](https://web.eecs.umich.edu/~justincj/teaching/eecs498/)：免费课程视频，以与本章相当的节奏讲解卷积与池化算术（:numref:`sec_conv_layer`、:numref:`sec_pooling`）。

**教程、笔记与交互式材料**

- [A guide to convolution arithmetic for deep learning（Dumoulin & Visin, 2016）](https://arxiv.org/abs/1603.07285)：免费，附[动画](https://github.com/vdumoulin/conv_arithmetic)；填充、步幅、扩张与转置卷积的可视化参考（:numref:`sec_padding`）。
- [CNN Explainer（Wang et al., Polo Club）](https://poloclub.github.io/cnn-explainer/)：交互式浏览器卷积网络，可检查激活、卷积核与感受野（:numref:`sec_channels`、:numref:`sec_lenet`）。
- [Computing Receptive Fields of Convolutional Neural Networks（Araujo, Norris & Sim, 2019, *Distill*）](https://distill.pub/2019/computing-receptive-fields/)：推导 :numref:`sec_conv_layer` 中引入的闭式感受野算术，包括带步幅与多路径的情形。
- [Conv Nets: A Modular Perspective（Chris Olah）](https://colah.github.io/posts/2014-07-Conv-Nets-Modular/)：短小的经典文章，建立"卷积即结构化权重共享"的直觉（:numref:`sec_why-conv`）。
- [Image Kernels Explained Visually（Victor Powell）](https://setosa.io/ev/image-kernels/)：在图像上滑动手工设计核的交互工具，配合 :numref:`sec_conv_layer` 使用。
- [Feature Visualization（Olah, Mordvintsev & Schubert, 2017, *Distill*）](https://distill.pub/2017/feature-visualization/)：对卷积网络单元响应内容的可视化探索，配合 :numref:`sec_lenet`。

**奠基论文**

- [Gradient-Based Learning Applied to Document Recognition（LeCun, Bottou, Bengio & Haffner, 1998, *Proc. IEEE*）](http://yann.lecun.com/exdb/publis/pdf/lecun-98.pdf)：免费 PDF；:numref:`sec_lenet` 背后的 LeNet-5 论文。
- [Backpropagation Applied to Handwritten Zip Code Recognition（LeCun et al., 1989, *Neural Computation*）](https://doi.org/10.1162/neco.1989.1.4.541)：第一个用反向传播端到端训练的卷积网络（付费）（:numref:`sec_lenet`）。
- [Neocognitron（Fukushima, 1980, *Biological Cybernetics*）](https://doi.org/10.1007/BF00344251)：卷积与池化交替结构在反向传播出现之前的祖先（付费）（:numref:`sec_pooling`）。
- [Receptive fields, binocular interaction and functional architecture in the cat's visual cortex（Hubel & Wiesel, 1962, *J. Physiology*）](https://pmc.ncbi.nlm.nih.gov/articles/PMC1359523/)：免费（PMC）；局部感受野与层级特征检测的生物学根源（:numref:`sec_why-conv`）。

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §6]{.kicker}

Convolutional Neural Networks: Geometry-Aware Vision Layers<br>**局部性 · 平移等变性 · 互相关 · 填充 · 通道 · 池化 · LeNet**
:::
:::

::: {.slide title="Flattening Images Destroys Spatial Geometry"}
[动机与归纳偏置]{.kicker}

::: {.cols .vc}
::: {.col}
- **置换盲视：** 用一个固定置换打乱 Fashion-MNIST 的全部 784 个像素，MLP 的准确率不变（$\approx 87\%$）。
- **规模下的参数爆炸：** 一层处理 1 百万像素 RGB 图像的稠密层需要 $(3 \times 10^6)^2 = 9 \times 10^{12}$ 个权重（`float32` 下 **36 TB**）。
- **几何先验：** 强制施加**局部性**与**平移等变性**，把数万亿权重压缩为一个仅有几百个参数的共享卷积核。
:::

::: {.col .fig .big}
@fig:ch06-cnn-flatten-vs-grid
:::
:::
:::

::: {.slide title="Receptive Fields in Biological and Silicon Vision"}
[从视觉皮层到卷积网络]{.kicker}

Hubel 和 Wiesel 发现早期视觉皮层神经元会对局部*感受野*内的定向边缘做出响应，这启发了在空间中滑动的层级滤波器组：

::: {.cols .vc}
::: {.col .fig}
![](../img/field-visual.png){.nostretch width=100%}
:::

::: {.col}
- **局部滤波器组（左 $\to$ 右）：** 六种定向边缘滤波器与自然图像做卷积，产生稀疏的激活图，突出不同方向与尺度上的局部轮廓。
- **端到端学习：** 卷积神经网络（CNN）不手工设计滤波器组，而是通过反向传播同时学习所有层的卷积核权重。
:::
:::
:::

::: {.slide title="Mathematical and Architectural Roadmap of Chapter §{num:chap_cnn}"}
[本章架构]{.kicker}

::: {.cols .vc}
::: {.col}
- **§§{sec_why-conv}–§{num:sec_conv_layer}（对称性与卷积层）：** 平移等变性与局部性导出二维互相关 $\mathbf{Y} = \mathbf{X} \star \mathbf{K}$，经 `im2col` GEMM 执行。
- **§§{sec_padding}–§{num:sec_channels}（几何与通道）：** 填充 $p$、步幅 $s$、扩张 $d$、4D 滤波器组 $(c_\textrm{o}, c_\textrm{i}, k_\textrm{h}, k_\textrm{w})`，以及 `$1 \times 1$ 瓶颈。
- **§§{sec_pooling}–§{num:sec_lenet}（池化与 LeNet）：** 无参数的池化，以及 LeNet 与我们 MLP 的端到端验证。
:::

::: {.col .fig .big}
@fig:ch06-cnn-roadmap-pipeline
:::
:::
:::

::: {.slide title="Concrete Benchmarks Across Chapter §{num:chap_cnn}"}
[量化锚点]{.kicker}

::: {.cols .vc}
::: {.col}
- **与分辨率无关的权重：** 一个 $3 \times 3$ 的 RGB-to-64 通道起始层在任何图像分辨率下都只用 $1{,}792$ 个参数；$1 \times 1$ 瓶颈把深层 $3 \times 3$ 的开销削减 $8.5\times$。
- **几何可达范围与平移容差：** 步幅 $(2,2,1)$ 或扩张 $(1,2,4)$ 把 3 层的可达范围从 $r=7` 翻倍到 `$r=15$；$2 \times 2$ 池化吸收 $50\%$ 的 1 像素平移。
- **LeNet 资源分布：** 卷积只占权重的 $4.2\%$，却执行了 $85.9\%$ 的乘加运算。
:::

::: {.col .fig .big}
@fig:ch06-cnn-benchmarks-overview
:::
:::
:::

::: {.slide title="Concept Check & Chapter Study Strategy"}
[检验与综合]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 分辨率缩放（$224^2 \to 448^2$）：** 当高度和宽度翻倍时，参数量、乘加运算与激活内存如何缩放？
- **2. 归纳偏置测试：** 为什么 CNN 在自然图像上胜过 MLP，而在固定随机像素置换下失去这一优势？
- **答案：** 参数保持 **$1\times$**（由 $c_\textrm{o}, c_\textrm{i}, k$ 固定），而乘加运算与激活随面积 $H \times W$ 缩放 **$4\times$**。打乱像素摧毁了二维局部性。
:::

::: {.col .fig .big}
@fig:ch06-cnn-resolution-scaling
:::
:::
:::
