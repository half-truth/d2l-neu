# Preliminaries
:label:`chap_preliminaries`

在深入学习深度学习之前，你需要掌握几项基本的生存技能：(i) 在内存中存储和操作多维数据的技术（:numref:`sec_ndarray`）；(ii) 从原始文件中摄取并清洗表格数据的工具，这些数据可能带有缺失项和分类文本字段（:numref:`sec_pandas`）；(iii) 熟练掌握线性代数运算，以变换高维表示并度量其规模（:numref:`sec_linear-algebra`）；(iv) 微分学，用于确定应该朝哪个方向调整每个参数以降低损失函数（:numref:`sec_calculus`）；(v) 自动微分，让框架替你处理跨越数百万个参数的链式法则（:numref:`sec_autograd`）；(vi) 对概率与统计的切实理解——它们是我们在不确定性下进行推理、区分真实信号与抽样噪声的主要语言（:numref:`sec_prob`）。

深度学习为经典线性代数、微积分和概率论所添加的是*规模*：我们把它们应用到数百万乃至数十亿个变量上，手工计算完全不可行。要做到这一点，依赖两根后续每章都视为理所当然的软件支柱：*张量库*，它在 CPU 和 GPU 上并行地对整个数值数组执行编译好的运算；以及*自动微分*，它以机械的方式对任意数值程序求导。

本章对这些预备知识提供了一门快速上手的速成课。如果你已经熟悉 NumPy、线性代数和多元微积分，可以快速略过熟悉的部分；不过我们仍建议阅读关于自动微分的 :numref:`sec_autograd`，以及关于标准误差与统计估计的 :numref:`sec_prob`，因为后续章节会频繁用到这两部分内容。如果想要带有完整证明与推导的更深入的理论基础，我们的《深度学习数学》附录完整地展开了线性代数（:numref:`chap_mdl-linear-algebra`）、微积分（:numref:`chap_mdl-calculus`）以及概率与统计（:numref:`chap_mdl-probability-statistics`）。

```toc
:maxdepth: 2

ndarray
pandas
linear-algebra
calculus
autograd
probability
```

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §1]{.kicker}

Mathematical Foundations and Software Pillars of Deep Learning<br>**张量 · 数据预处理 · 线性代数 · 微积分 · 自动微分 · 概率**
:::
:::

::: {.slide title="为什么深度学习需要两根新的软件支柱"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **规模让标量代码失效：** 一个 256 张图像的 Fashion-MNIST 批次包含 $200{,}704$ 个像素；基础模型每步更新 $10^9\text{--}10^{12}$ 个权重。
- **支柱一——连续张量核：** 将数据打包进无装箱的 RAM/VRAM 缓冲区，并在 SIMD/GPU 通道上整批变换。
- **支柱二——反向模式自动微分：** 记录执行 DAG，在单次反向扫描中得到所有参数梯度 $\nabla_{\mathbf{w}} L$。
- **统计基础：** 界定测试集不确定性（$\sigma/\sqrt{n}$），并通过贝叶斯法则更新信念。
:::

::: {.col .fig .big}
@fig:prelim-pillars
:::
:::
:::

::: {.slide title="一次完整机器学习迭代的解剖"}
[学习闭环]{.kicker}

::: {.cols .vc}
::: {.col}
- **数据变张量：** 解析原始表格，在不泄露信息的前提下填补缺口，并把批次打包进连续的 `float32` / `bfloat16` 缓冲区。
- **前向传播：** 通过批量矩阵乘积 $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$ 将输入投影为类别 logit。
- **损失与反向扫描：** 计算标量损失 $L$，并反向传播向量–雅可比积以求得 $\nabla_{\mathbf{W}} L$。
- **更新与统计评估：** 更新参数，并量化有限样本的误差范围。
:::

::: {.col .fig .big}
@fig:prelim-ml-loop
:::
:::
:::

::: {.slide title="贯穿各节的具体运行示例"}
[教学主线]{.kicker}

::: {.cols .vc}
::: {.col}
- **张量与线性代数（`images` 批次）：** Fashion-MNIST 小批次 `(256, 1, 28, 28)` 展平为 $\mathbf{X} \in \mathbb{R}^{256 \times 784}$，再与 $\mathbf{W} \in \mathbb{R}^{784 \times 10}$ 相乘。
- **数据预处理（`house_tiny.csv`）：** 10 处房屋，带缺失的房间数、分类的屋顶类型，以及 $500\times$ 的量级差距。
- **微积分与自动微分（直线损失与控制流）：** 在 3 个点上拟合 $L(\mathbf{w}) = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|_2^2$，并对 Python 循环求导。
- **概率（抛硬币与筛查）：** $1/\sqrt{n}$ 置信带与两阶段贝叶斯医学诊断。
:::

::: {.col .fig .big}
@fig:prelim-running-example
:::
:::
:::

::: {.slide title="如何在学习预备章与数学附录之间导航"}
[学习指南]{.kicker}

::: {.cols .vc}
::: {.col}
- **动手系统视角：** 每个概念都直接配套可执行的框架代码，涵盖形状、dtype、内存别名与梯度。
- **必读小节：** 即使你已掌握 NumPy 和微积分，也请研读**自动微分一节**（DAG 语义、`detach`、就地操作的风险）与**概率一节**（有限样本标准误差）。
- **深入的理论证明：** 直达**第 §{num:chap_mdl-linear-algebra}、§{num:chap_mdl-calculus} 与 §{num:chap_mdl-probability-statistics} 章（数学附录）**，查看 SVD、矩阵微积分恒等式与 MLE 渐近理论。
:::

::: {.col .fig .big}
@fig:prelim-study-roadmap
:::
:::
:::
