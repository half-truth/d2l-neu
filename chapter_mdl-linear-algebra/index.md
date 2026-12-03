# 线性代数
:label:`chap_mdl-linear-algebra`

本书中的每一个神经网络都由矩阵乘积构成：线性层将输入与权重矩阵相乘，注意力机制将查询与键相乘，循环网络在每一步都将隐藏状态与同一个矩阵相乘。在 :numref:`sec_linear-algebra` 中，我们计算了这些乘积，却没有追问矩阵对它所作用的向量究竟*做了什么*。本可选章节将回答这个几何问题，并附上证明；正文中的任何内容都不依赖于它，但看清矩阵乘积背后的几何，会改变你阅读本书中几乎每一个模型的方式。

考虑一幅 784 像素的 Fashion-MNIST 图像被映射为 256 个特征。两幅图像有多相似？这一层丢弃了多少信息？如果我们把同一个线性映射连续应用五十次，会发生什么？由于我们无法在 784 维中作图，我们的答案来自一种把平面几何带入任意维度的代数。

沿着正确的方向看，一个复杂的矩阵就会变得透明。大约在 1810 年，高斯用最小二乘法将小行星智神星（Pallas）的轨道拟合到比未知数更多的观测上——这个问题我们的第一节将予以求解，最后一节还会重访。在标准正交轴下，长度与角度归结为点积；沿着特征向量，方阵在每个方向上的作用归结为单个标量的缩放；而在一对奇异基下，*任何*矩阵都分解为相互独立的拉伸。这些思想解释了注意力机制为何将得分除以 $\sqrt{d}$（:numref:`sec_attention-scoring-functions`）、循环网络的梯度何时爆炸（:numref:`sec_bptt`），以及低秩适配器能表示什么。

本章分两个阶段展开。首先，我们只应用一次矩阵：:numref:`sec_mdl-geometry-linear-algebraic-ops` 推广了长度、角度和正交投影（给出子空间中的最近点），而 :numref:`sec_mdl-linear-maps` 追踪哪些方向坍缩为零，以及映射何时可逆。接下来，我们为矩阵量身定制坐标：对称矩阵的特征向量与谱定理（:numref:`sec_mdl-eigendecompositions`）、仅凭特征值会遗漏的非正规行为（:numref:`sec_mdl-spectra-in-practice`），以及适用于任意形状矩阵的奇异向量与最优低秩截断（:numref:`sec_mdl-svd-low-rank`）。两个小矩阵贯穿全书、使我们保持诚实：具有复特征值的 $\mathbf{A}=\left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$，以及特征向量无法张成整个平面的剪切矩阵 $\mathbf{T}=\left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$。

初读时，尽可略过 $n$ 维行列式，以及 :numref:`sec_mdl-spectra-in-practice` 中关于 Gershgorin 圆盘、PageRank 和伪谱的讨论。数值特征值求解器与线性求解器的概述见 :numref:`sec_mdl-linear-algebra-further-reading`。

```toc
:maxdepth: 2

mdl-geometry-linear-algebraic-ops
mdl-linear-maps
mdl-eigendecomposition
mdl-spectra-in-practice
mdl-svd-low-rank
further-reading
```

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §33]{.kicker}

线性代数：几何、谱与低秩结构<br>**投影 · 线性映射 · 特征分解 · 谱稳定性 · 奇异值分解**
:::
:::

::: {.slide title="为什么深度学习需要几何线性代数"}
[Motivation]{.kicker}

::: {.cols .vc}
::: {.col}
- **超越机械的乘法：** 从几何视角看待 $\mathbf{X}\mathbf{W}$，可以揭示一个层在 $\mathbb{R}^d$ 中保留、坍缩或放大了什么。
- **高维直觉：** 点积把长度、角度和正交投影（“影子”）带入 784 像素的图像或 4096 维的嵌入。
- **选择自然的坐标轴：** 沿着标准正交的子空间基、特征向量或奇异向量，矩阵会变得透明。
:::

::: {.col .fig .big}
@fig:ch33-la-motivation-axes
:::
:::
:::

::: {.slide title="两阶段路线图：从单次映射到自然坐标轴"}
[Chapter Structure]{.kicker}

::: {.cols .vc}
::: {.col}
- **阶段 1：标准坐标（§§{sec_mdl-geometry-linear-algebraic-ops}–§{num:sec_mdl-linear-maps}）：** 度量相似性、向子空间投影（$\mathbf{P} = \mathbf{Q}\mathbf{Q}^\top$、$\mathbf{A} = \mathbf{Q}\mathbf{R}$），并追踪存留与坍缩的维度（$\operatorname{rank}\mathbf{A} + \dim\ker\mathbf{A} = n$、$\det\mathbf{A}$）。
- **阶段 2：为矩阵量身定制的坐标（§§{sec_mdl-eigendecompositions}–§{num:sec_mdl-svd-low-rank}）：** 对重复作用的方阵对角化（$\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$），分析幂迭代与非正规增长，并用 SVD 分解任意 $m \times n$ 矩阵（$\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$）。
:::

::: {.col .fig .big}
@fig:ch33-la-roadmap-two-stage
:::
:::
:::

::: {.slide title="第 §{num:chap_mdl-linear-algebra} 章的三个里程碑定理"}
[Core Theory]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 正交投影（$\mathbf{P} = \mathbf{Q}\mathbf{Q}^\top$）：** $S$ 中的最近点使得残差 $\mathbf{y} - \mathbf{P}\mathbf{y} \perp S$，从而把最小二乘变成一个直角三角形。
- **2. 谱定理（$\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$）：** 每个实对称矩阵都有实特征值和一组标准正交的特征基。
- **3. Eckart–Young–Mirsky 定理（$\mathbf{A}_k$）：** 在秩 $k$ 处截断 SVD，给出谱范数与 Frobenius 范数下最优的秩 $k$ 近似。
:::

::: {.col .fig .big}
@fig:ch33-la-three-theorems
:::
:::
:::

::: {.slide title="贯穿全章的矩阵与实证基准"}
[Pedagogical Thread]{.kicker}

::: {.cols .vc}
::: {.col}
- **具体的 $2 \times 2$ 测试矩阵：** 贯穿矩阵 $\mathbf{A}$（复特征值 $\lambda = 2 \pm i$，$\det = 5$）、亏损剪切矩阵 $\mathbf{T}$（$g = 1 < a = 2$，线性漂移），以及秩 1 的奇异矩阵 $\mathbf{B}$。
- **真实的高维数据：** $\mathbb{R}^{784}$ 中的 Fashion-MNIST（最近均值超平面 $92\%$；非各向同性的余弦值），以及一幅 $400 \times 500$ 的猫的照片（秩 20 的 SVD 仅需 $9\%$ 的存储，误差 $8\%$）。
:::

::: {.col .fig .big}
@fig:ch33-la-running-benchmarks
:::
:::
:::

::: {.slide title="如何阅读本章"}
[Study Guide]{.kicker}

::: {.cols}
::: {.col}
- **第一遍必读的核心内容：** 聚焦正交投影与 $1/\sqrt{d}$ 注意力缩放（§{sec_mdl-geometry-linear-algebraic-ops}）、列空间/零空间与秩–零化度定理（§{sec_mdl-linear-maps}）、谱定理与正定性（§{sec_mdl-eigendecompositions}）、幂迭代与暂态增长（§{sec_mdl-spectra-in-practice}），以及完整的 SVD / LoRA / 条件数工作流（§{sec_mdl-svd-low-rank}）。
- **初读可略过的内容：** 公理化的 $n$ 维置换行列式（§{sec_mdl-linear-maps}）、Gershgorin 圆盘、PageRank 与 $\varepsilon$-伪谱（§{sec_mdl-spectra-in-practice}）可以跳过而不影响主线。
:::

::: {.col}
- **实空间与复空间：** 全文在实向量空间 $\mathbb{R}^d$ 中展开，只有当旋转或 $\mathbf{A}$ 这样的实矩阵迫使出现复特征值时，才引入复数 $\mathbb{C}$。
- **数值思维方式：** 每一节都把精确定理与浮点运算的现实配对——为什么要将余弦裁剪到 $[-1, 1]$、为什么用 QR/SVD 而不用正规方程、为什么调用 `solve` 而不是 `inv`，以及如何为微小的奇异值设置阈值。
:::
:::

::: {.d2l-note}
**接下来（§{sec_mdl-geometry-linear-algebraic-ops} 向量、角度与投影）：** 点积如何把平面上的长度、角度、正交“影子”和分离超平面推广到 784 维。
:::
:::
