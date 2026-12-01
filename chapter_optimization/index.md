# 优化算法
:label:`chap_optimization`

前面各章的每个深度网络都用标准配方训练——例如带动量的小批量 SGD（动量 0.9），或带线性预热与余弦衰减的 AdamW（:numref:`sec_training_recipes`）。训练运行发散成 `nan` 时，我们降低学习率；进度停滞时，我们调整调度或批量大小。本章打开优化器这个黑盒，回答三个实际问题：什么决定了最大安全学习率及其以下的收敛速度？现代训练配方的每个组成部分如何重塑更新步？当模型与批量大小增长时，这些超参数必须如何缩放？

梯度下降本身早于现代计算：Augustin-Louis Cauchy 在 1847 年为计算行星轨道而提出它，1951 年 Herbert Robbins 与 Sutton Monro 在噪声观测下用衰减步长分析了求根问题。无论在经典还是现代场景中，两个根本性障碍限制了任何基于梯度的优化器：

1. **病态（曲率不均）：** 当损失面在某些方向上曲率高、在另一些方向上曲率低时，一个小到足以沿最陡方向保持稳定的步长，会沿最平坦方向进展得极其缓慢。
2. **梯度噪声：** 由于梯度是由有限小批量而非全数据集估计的，每次更新都携带抽样方差，使恒定步长的迭代无法稳定在最小值处。

![同一山谷上的两个障碍（横方向曲率比纵方向大 $20$ 倍，$\kappa = 20$）。左图：梯度下降沿陡方向之字形前进、沿平方向缓慢挪动。右图：带噪声梯度与恒定步长时，迭代到达最小值却永不安定，在噪声球内徘徊（虚线椭圆：两个标准差）。](../img/mdl-opt-two-obstacles.svg)
:label:`fig_opt_two_obstacles`

:numref:`fig_opt_two_obstacles` 在同一个二维山谷上展示了两个障碍。现代优化器中的每个设计选择都通过三个杠杆针对其中之一：

* **步向：** 动量（:numref:`sec_momentum`）、Adam/AdamW 这类逐坐标自适应方法，以及 Muon 这类矩阵级正交化方法（:numref:`sec_muon`），用预条件或平滑后的方向取代原始梯度，使迭代沿病态山谷跑得更快。
* **步长调度：** 学习率预热、余弦或线性衰减，以及预热--稳定--衰减（WSD）调度（:numref:`sec_scheduler`），在快速早期遍历与低最终噪声之间导航。
* **小批量大小与缩放：** 临界批量大小（:numref:`sec_batch_size`）决定更大的小批量何时不再减少优化步数，而最大更新参数化（$\mu\text{P}$，:numref:`sec_scaling`）允许在小代理模型上调好的学习率直接迁移到宽得多的网络。

我们通过"解析模型（条件数为 $\kappa = 20$ 的二维二次山谷）+ 两个神经网络基准上的系统实测"来发展每个方法，这两个基准由 :numref:`sec_test_models` 引入：卷积分类器 `FashionCNN` 与字节级 Transformer 语言模型 `TinyLM`。最后，:numref:`sec_practice` 把梯度裁剪、权重平均与超参数缩放组合成配置与诊断大规模训练运行的端到端协议。

本章假设读者熟悉梯度、对称矩阵的特征值与基本小批量 SGD（:numref:`subsec_linear-regression-minibatch-sgd`）。凡能直接指导超参数选择的推导都简洁给出，更长的数学证明推迟到 :numref:`chap_mdl-optimization`。教科书、论文与从业者手册的带注释参考文献收录于 :numref:`sec_optimization-further-reading`。

```toc
:maxdepth: 2

gd
sgd
test-models
momentum
adam
muon
lr-scheduler
batch-size
scaling
practice
further-reading
```

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §9]{.kicker}

Optimization Algorithms: Geometry, Stochasticity, and Scaling<br>**病态 · 梯度噪声 · 动量 · AdamW 与 Muon · 调度 · 临界批量大小 · μP**
:::
:::

::: {.slide title="两个障碍限制着每个深度学习优化器"}
[核心问题]{.kicker}

::: {.cols .vc}
::: {.col}
- **障碍 1——病态（$\kappa = \lambda_{\max}/\lambda_{\min} \gg 1$）：**
  - 在 $f(\mathbf{x}) = 0.1x_1^2 + 2x_2^2$（$\lambda_1 = 0.2, \lambda_2 = 4, \kappa = 20$）上，沿 $x_2$ 的稳定性把 $\eta$ 封顶在 $2/\lambda_2 = 0.5$，迫使 $x_1$ 每步只缩小不到 $10\%$（$47$ 步才降到 $1\%$ 误差）。
- **障碍 2——小批量梯度噪声（$\operatorname{tr}(\boldsymbol{\Sigma})/b$）：**
  - 采样 $b$ 个样本会把恒定步长的迭代困在方差为 $\eta\sigma^2 / (2\lambda b)$ 的驻留**噪声球**内。
- **本章论点：** 现代优化器的每个杠杆都攻击这两个瓶颈之一。
:::

::: {.col .fig .big}
@fig:ch09-opt-two-obstacles
:::
:::
:::

::: {.slide title="现代训练配方的三个设计杠杆"}
[架构框架]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 步向与预条件（§§{sec_momentum}–§{num:sec_muon}）：**
  - 用动量速度（$\mathbf{v}_t$）、逐坐标 RMS 归一化（AdamW）或谱正交化（$\mathbf{U}\mathbf{V}^\top$，Muon）取代 $-\nabla f(\mathbf{x})$。
- **2. 步长调度 $\eta_t$（§{sec_scheduler}）：**
  - 预热期爬升 $\eta_t$ 以保持在 $2/\eta_0$ 之下，维持高遍历预算 $B_T = \sum_t \eta_t$，再把 $\eta_T \to 0$。
- **3. 批量大小、宽度缩放与防护（§§{sec_batch_size}–§{num:sec_practice}）：**
  - 把 $b$ 匹配到 $b_{\text{noise}}$，经 $\mu\text{P}$（$\eta/m$）跨宽度迁移学习率，并用全局范数裁剪与权重 EMA 做防护。
:::

::: {.col .fig .big}
@fig:ch09-opt-three-levers
:::
:::
:::

::: {.slide title="从精确解析模型到神经基准"}
[教学方法论]{.kicker}

::: {.cols .vc}
::: {.col}
- **解析二次与线性数据（§§{sec_gd}–§{num:sec_sgd}）：**
  - 在 $\kappa=20$ 山谷与 NASA 翼型数据集（$n=1{,}500, d=6$）上解出精确稳定性上限、$\sqrt{\kappa}$ 临界阻尼与过剩损失 $\frac{\eta\operatorname{tr}\boldsymbol{\Sigma}}{4b}$。
- **两个互补的神经网络（§§{sec_test_models}–§{num:sec_practice}）：**
  - **`FashionCNN`（$421\text{K}$ 参数）：** 多 epoch 图像分类（$b = 256$ 下 $2{,}000$ 步即 $8.5$ 个 epoch），带留出测试精度。
  - **`TinyLM`（$471\text{K}$ / $3.3\text{M}$ 参数）：** 在 WikiText-103 上的单遍字节级 Transformer（$40\times$ 层梯度散布）。
:::

::: {.col .fig .big}
@fig:ch09-opt-four-testbeds
:::
:::
:::

::: {.slide title="本章 §{num:chap_optimization} 路线图：各节与核心不变量"}
[章节地图]{.kicker}

::: {.cols .vc}
::: {.col}
- **基础与基准（§§{sec_gd}–§{num:sec_test_models}）：**
  - 稳定性 $\eta < 2/\lambda_{\max}$、稳定边缘 $\lambda_{\max} \approx 2/\eta$、噪声球 $\frac{\eta\sigma^2}{2\lambda b}$、计数地标与 $3\times$ 多阈值。
- **预条件方向（§§{sec_momentum}–§{num:sec_muon}）：**
  - 动量 $\eta_{\text{eff}} = \frac{\eta}{1-\beta}$（$O(\sqrt{\kappa})$）、AdamW 时标 $\tau = \frac{1}{\eta\lambda}$、Muon 五步 Newton–Schulz 正交化 $-\eta\mathbf{U}\mathbf{V}^\top$。
- **调度、缩放与运维（§§{sec_scheduler}–§{num:sec_practice}）：**
  - 预热 + WSD/余弦预算 $B_T$、临界批量大小 $b_{\text{noise}} = \frac{\operatorname{tr}\boldsymbol{\Sigma}}{\|\nabla f\|^2}$、$\mu\text{P}$ 隐藏层学习率 $\eta/m$、裁剪（$\theta=1$）与权重 EMA。
:::

::: {.col .fig .big}
@fig:ch09-opt-roadmap
:::
:::
:::

::: {.slide title="如何研读本章 §{num:chap_optimization} 与数学附录"}
[学习指南]{.kicker}

::: {.cols}
::: {.col}
- **核心从业者序列（§{sec_gd}–§{sec_adam}、§{sec_scheduler}–§{sec_batch_size}、§{sec_practice}）：**
  - 掌握两个瓶颈（**§{sec_gd}–§{sec_sgd}**）、实验基准（**§{sec_test_models}**）、动量与 AdamW（**§{sec_momentum}–§{sec_adam}**）、学习率调度（**§{sec_scheduler}**）、临界批量大小（**§{sec_batch_size}**）与生产诊断（**§{sec_practice}**）。
- **高级缩放与矩阵方法（§{sec_muon}、§{sec_scaling}）：**
  - 研读 **§{sec_muon}（Muon）**：经 Newton–Schulz 多项式做谱范数最速下降；**§{sec_scaling}（扩大规模）**：经 $\mu\text{P}$ 跨宽度零样本迁移学习率。
:::

::: {.col}
- **与后续章节及证明的联系：**
  - `TinyLM`、其 WikiText-103 字节加载器与其 AdamW/调度框架会在注意力、Transformer、状态空间模型与性能各章回归。
  - 直接指导超参数选择的简洁推导内联给出；完整收敛证明与凸分析收录于 **第 §{num:chap_mdl-optimization} 章（《深度学习数学：优化》）**。
:::
:::

::: {.d2l-note}
**下一节（§{sec_gd} 景观与梯度下降）：** 方向性曲率与条件数 $\kappa = \lambda_{\max}/\lambda_{\min}$ 如何决定最大稳定步长与稳定边缘。
:::
:::

