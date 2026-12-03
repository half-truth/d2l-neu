# 微积分与自动微分
:label:`chap_mdl-calculus`

在本书中，训练神经网络遵循同一节奏：计算损失，请框架给出其梯度，然后沿梯度方向将每个权重向下调整一小步。我们一直依赖这个循环，却未曾停下来问两个关于它如何工作的自然问题。第一，假设我们将学习率加倍后，训练运行突然发散。梯度本身仍然正确，但步长已将我们带出局部斜率能可靠预测损失的小邻域。那个线性近似能被信任多远？第二，注意梯度是多么便宜。通过每次扰动一亿个权重中的一个来估计每个斜率，需要一亿次前向传递，而一次后向调用以大约几次前向传递的成本就返回所有斜率。这是如何做到的？

这两个问题都属于微积分，这是一门诞生于十七世纪的学科，当时牛顿和莱布尼茨问如何测量连续变化以及如何把无数个微小片段加起来。他们的两个工具，导数和积分，彼此是逆运算。在深度学习中，导数提供了当前权重附近损失曲面的最佳线性模型，除了损失值本身，它是优化器所见的唯一信息。一旦数据或权重是随机的，积分就登场了：概率或期望损失是一条曲线下的面积，而像策略梯度（:numref:`sec_policygradient`）这样的方法必须对它们所采样的分布求该积分的导数。

在书的前面部分，我们陈述了求导的基本规则（:numref:`sec_calculus`），并将自动微分视为一个现成的工具（:numref:`sec_autograd`）。主要章节不需要更多内容，因此本附录章可供想了解机制为何工作及其保证来自何处的读者选读。三个结果承担了大部分工作：下降引理，它将曲率上界转化为 :numref:`sec_gd` 中引用的安全步长规则；以雅可比乘积形式写出的链式法则，当从损失向后相乘时变得更便宜，从而得到反向传播（:numref:`sec_backprop`）；以及两种对期望梯度进行估计的互补方法，它们在泛用性与方差之间做权衡。

本章分三部分展开。我们首先在单变量（:numref:`sec_mdl-single_variable_calculus）和多变量（:numref:`sec_mdl-multivariable_calculus`）中构建函数的线性与二次近似，从而能够界定安全步长，并区分极小点与鞍点。接着，我们从计算图上的路径和（:numref:`sec_mdl-chain-rule-graphs`）沿链式法则前进，到层级雅可比乘积（:numref:`sec_mdl-matrix-calculus`），最后到自动将它们相乘的算法（:numref:`sec_mdl-matrix-calculus-autodiff`）。最后一部分介绍积分（:numref:`sec_mdl-integral_calculus`），并将采样与求微分结合起来，以估计期望的梯度（:numref:`sec_mdl-expectation-gradients`）。

如果你已经对初等微积分感到自在，可以跳过各节开头的热身页。我们省略了梯度以外的向量微积分（如散度与 Stokes 公式）以及测度论；关于微分方程，参见 :numref:`chap_mdl-dynamics`。

```toc
:maxdepth: 2

mdl-single-variable-calculus
mdl-multivariable-calculus
mdl-chain-rule-graphs
mdl-matrix-calculus
mdl-matrix-calculus-autodiff
mdl-integral-calculus
mdl-expectation-gradients
further-reading
```

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §34]{.kicker}

微积分与自动微分：从局部模型到反向传播<br>**泰勒近似 · 下降引理 · 梯度与 Hessian · 计算图 · 矩阵微积分 · 自动微分 · 期望梯度**
:::
:::

::: {.slide title="训练每一步背后的两个核心问题"}
[Motivation]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 局部斜率能被信任多远？** 梯度 $\nabla\ell(\mathbf{w})$ 是一阶线性模型；曲率将损失弯曲离开的速度决定了哪些学习率 $\eta$ 是安全的。
- **2. 为什么 $10^8$ 个权重的梯度如此廉价？** 逐个扰动 $10^8$ 个权重需要约 12 天，而一次后向传递在约 30 ms 内返回所有 $10^8$ 个精确偏导数。
:::

::: {.col .fig .big}
@fig:ch34-calc-two-questions
:::
:::
:::

::: {.slide title="支撑深度学习微积分的三大支柱"}
[Unifying Principles]{.kicker}

::: {.cols .vc}
::: {.col}
- **支柱 1：下降引理（§§{sec_mdl-single_variable_calculus}–§{num:sec_mdl-multivariable_calculus}）：** Taylor 拉格朗日余项将曲率界 $|f''| \le L$ 转化为安全步长 $0 < \eta < 2/L$（$\eta^\star = 1/L$）。
- **支柱 2：逆模式雅可比乘积（§§{sec_mdl-chain-rule-graphs}–§{num:sec_mdl-matrix-calculus-autodiff}）：** 将 $((\mathbf{u}^\top\mathbf{J}_K)\mathbf{J}_{K-1})\cdots\mathbf{J}_1$ 从输出端向后关联，用 $O(1)$ 次扫除即可计算所有梯度。
- **支柱 3：对期望求微分（§§{sec_mdl-integral_calculus}–§{num:sec_mdl-expectation-gradients}）：** 评分函数（REINFORCE）与路径重参数化在泛用性与蒙特卡洛方差之间权衡。
:::

::: {.col .fig .big}
@fig:ch34-calc-three-pillars
:::
:::
:::

::: {.slide title="第 §{num:chap_mdl-calculus} 章路线图：从一维切片到采样"}
[Architectural Progression]{.kicker}

::: {.cols .vc}
::: {.col}
- **第一部分：局部模型（§§{sec_mdl-single_variable_calculus}–§{num:sec_mdl-multivariable_calculus}）**：泰勒多项式、拉格朗日余项、下降引理、梯度 $\nabla f \perp$ 水平集，以及对称的 Hessian $\mathbf{H}_f$。
- **第二部分：链式法则与自动微分（§§{sec_mdl-chain-rule-graphs}–§{num:sec_mdl-matrix-calculus-autodiff}）**：DAG 上的路径和、微分方法 $df = \langle \nabla f, d\mathbf{X}\rangle$、双数、Wengert 磁带、$2\sqrt{T}$ 检查点、HVP 与隐式微分。
- **第三部分：积分与期望（§§{sec_mdl-integral_calculus}–§{num:sec_mdl-expectation-gradients}）**：黎曼和、牛顿—莱布尼茨公式、Fubini 定理、流形中的 $|\det\mathbf{J}_{\boldsymbol{\phi}}|$、莱布尼茨法则、REINFORCE 与路径梯度。
:::

::: {.col .fig .big}
@fig:ch34-calc-roadmap-three-parts
:::
:::
:::

::: {.slide title="贯穿各节的运行基准测试"}
[Concrete Pedagogical Thread]{.kicker}

::: {.cols .vc}
::: {.col}
- **局部模型与矩阵模型（§§{sec_mdl-single_variable_calculus}–§{num:sec_mdl-matrix-calculus}）**：逻辑损失 $\ell(w) = \log(1+e^{-w})$（$L = 1/4$）、$(0, \log 2)$ 处的 log-sum-exp（$\nabla f = (\tfrac{1}{3}, \tfrac{2}{3})^\top$）、4 输入整数 DAG（$\bar{w} = 73{,}472$）以及 2-2-1 ReLU MLP。
- **自动微分与随机微积分（§§{sec_mdl-matrix-calculus-autodiff}–§{num:sec_mdl-expectation-gradients}）**：从零开始的 `Dual`/`Var` 引擎（$802$ vs. $80{,}200$ 次运算）、极坐标高斯积分 $\sqrt{2\pi}$ 以及 $\mathbb{E}[X^2]$ 方差（$\sigma = 2.0$ vs. $7.18$）。
:::

::: {.col .fig .big}
@fig:ch34-calc-running-benchmarks
:::
:::
:::

::: {.slide title="如何浏览第 §{num:chap_mdl-calculus} 章"}
[Study Guide]{.kicker}

::: {.cols}
::: {.col}
- **若你已掌握初等微积分：** 浏览 §{sec_mdl-single_variable_calculus} 中的求导表和 §{sec_mdl-integral_calculus} 中的黎曼和/原函数复习，直接跳到**平均值定理、拉格朗日余项与下降引理**（§{sec_mdl-single_variable_calculus}）以及 $\mathbb{R}^n$ 中的**变量代换**（§{sec_mdl-integral_calculus}）。
- **深度学习理论与推导所必需：** 掌握 §{sec_mdl-matrix-calculus} 中的**微分方法** $df = \langle \nabla f, d\mathbf{X}\rangle$ 和迹移动规则——它取代了成百上千项的矩阵导数表，并可防止方阵上隐式的转置 bug。
:::

::: {.col}
- **系统与现代机器学习所必需：** 学习 **§{sec_mdl-matrix-calculus-autodiff}（自动微分）** 以了解逆模式为何大约只需 3 次前向传递、激活检查点如何将内存从 $O(T)$ 压缩到 $2\sqrt{T}$、前向-over-反向如何在不构建 4 TB Hessian 的情况下计算 $\mathbf{H}\mathbf{v}$，以及 **§{sec_mdl-expectation-gradients}** 以了解蒙特卡洛梯度方差。
:::
:::

::: {.d2l-note}
**接下来（§{sec_mdl-single_variable_calculus} 单变量微积分）：** 一阶与二阶导数如何构建局部线性与二次模型，界定近似误差，并为梯度下降认证安全步长。
:::
:::
