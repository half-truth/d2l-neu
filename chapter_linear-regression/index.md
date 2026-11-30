# 线性回归
:label:`chap_regression`

只要目标是一个有意义的数字而非离散类别，*回归*（regression）就是定量预测的主力：根据建筑面积和房龄估计房屋售价、根据生命体征预测病人的住院时长、预测下一季度的电力需求，皆是如此。它也是深度学习的理想练兵场。神经网络训练的几乎每一个要素——参数化的前向计算、以最大似然为根基的损失函数、小批量随机梯度下降、可复用的训练框架、泛化诊断、权重范数正则化——都已在*线性回归*中以最简单、最透明的形式出现。

我们将在 :numref:`sec_linear_regression` 中表述仿射模型与平方误差损失，用正交投影闭式求解、用小批量随机梯度下降（SGD）迭代求解，并把平方损失与高斯最大似然联系起来。在接触真实数据之前，:numref:`sec_synthetic-regression-data` 构建一个带有已知真值参数 $(\mathbf{w}^*, b^*)$ 和噪声水平 $\sigma$ 的合成基准，给我们一个精确的标靶来检验代码。接下来三节分阶段搭建训练流水线：先从原始张量和自动微分做起（:numref:`sec_linear_scratch`），再解耦为驱动全书其余部分的 `Module`、`DataModule` 和 `Trainer` 类（:numref:`sec_oo-design`），最后用高层框架层和优化器在几行代码内完成（:numref:`sec_linear_concise`）。

拟合训练数据只是问题的一半。借助多项式曲线拟合，:numref:`sec_generalization_basics` 区分训练误差与泛化误差，把期望测试误差分解为平方偏差、方差与噪声三项，并展示验证切分与 $K$ 折交叉验证如何在不偷看测试数据的情况下选择模型复杂度。最后，:numref:`sec_weight_decay` 通过加入平方 $\ell_2$ 惩罚驯服高维过拟合，说明权重衰减如何有选择地收缩训练输入所不能良好决定的方向。

```toc
:maxdepth: 2

linear-regression
synthetic-regression-data
linear-regression-scratch
oo-design
linear-regression-concise
generalization
weight-decay
```

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §2]{.kicker}

用于回归的线性神经网络<br>
**仿射模型 · 平方损失 · 正规方程 · 小批量 SGD · 泛化 · 权重衰减**
:::
:::

::: {.slide title="线性回归是深度学习的缩影"}
[练兵场]{.kicker}

::: {.cols .vc}
::: {.col}
- **参数化前向与损失：** 经 $\hat{y} = \mathbf{w}^\top \mathbf{x} + b$ 预测，经 $L(\mathbf{w}, b) = \frac{1}{2n}\|\mathbf{X}\mathbf{w} + b - \mathbf{y}\|_2^2$ 度量失配，根基是高斯最大似然。
- **精确闭式 vs. 可扩展迭代：** 正规方程 $\mathbf{X}^\top\mathbf{X}\mathbf{w}^* = \mathbf{X}^\top\mathbf{y}$ 以 $O(nd^2 + d^3)$ 正交投影，而小批量 SGD 每步 $O(|\mathcal{B}|d)$。
- **两种反复出现的失效模式：** 一个无声的形状 bug（$(32,) - (32, 1) \to 32 \times 32$）仍能让损失下降；一个插值 20 个含噪点的高次多项式在新数据上会失灵。
:::

::: {.col .fig .big}
@fig:ch02-lr-miniature
:::
:::
:::

::: {.slide title="从第一性原理到可复用的训练流水线"}
[架构路线图]{.kicker}

::: {.cols .vc}
::: {.col}
- **理论与合成标靶：** 表述仿射模型、平方损失、正规方程与小批量 SGD，再对照已知真值 $(\mathbf{w}^*, b^*)$ 和噪声底 $\sigma^2/2$ 验证。
- **三层实现：** 从零构建张量自动微分循环，解耦为 `Module` / `DataModule` / `Trainer`，再换成框架的稠密层与优化器。
- **泛化与权重衰减：** 经偏差–方差与 $K$ 折交叉验证诊断欠拟合与过拟合，用 $\ell_2$ 岭回归收缩抑制共线噪声。
:::

::: {.col .fig .big}
@fig:ch02-lr-roadmap
:::
:::
:::

::: {.slide title="贯穿全章的具体基准"}
[定量锚点]{.kicker}

::: {.cols .vc}
::: {.col}
- **投影与合成试验台：** 三点直线 $(0,1),(1,1),(2,0)$ 给出 $\hat{\mathbf{w}} = (7/6, -1/2)^\top$ 且 $\mathbf{X}^\top\mathbf{r} = \mathbf{0}$；在 $n = 1{,}000$ 个样本、$\mathbf{w}^* = (2, -3.4)^\top, b^* = 4.2, \sigma = 0.01$ 上，损失从 $16.6$ 降到 $\sigma^2/2 = 5 \times 10^{-5}$。
- **多项式曲线拟合（$n = 20$）：** 三次函数的含噪采样（$\sigma = 0.1$）：一次多项式欠拟合，三次恰中 $\sigma^2 = 0.01$，十九次爆炸。
- **高维岭回归（$d = 200, n = 300$）：** 先验惩罚 $\lambda = \sigma^2/(n\tau^2) = 1/3$ 把有效参数收缩到 $\operatorname{df} \approx 127$。
:::

::: {.col .fig .big}
@fig:ch02-lr-benchmarks
:::
:::
:::

::: {.slide title="完整的监督学习闭环"}
[端到端视角]{.kicker}

本书余下的每个模型——从多层感知机到 Transformer——都复用我们在本章构建的这条流水线：

::: {.cols .vc}
::: {.col}
- **前向与损失（`Module`）：** 把小批量输入 $\mathbf{X} \in \mathbb{R}^{|\mathcal{B}| \times d}$ 映射为预测 $\hat{\mathbf{y}}$，并评估带惩罚的经验损失 $L_{\mathcal{B}}(\mathbf{w}, b) + \frac{\lambda}{2}\|\mathbf{w}\|_2^2$。
- **反向与更新（`Trainer`）：** 经反向模式自动微分求 $L_{\mathcal{B}}$ 的梯度，按 $(\mathbf{w}, b) \leftarrow (\mathbf{w}, b) - \eta \nabla L_{\mathcal{B}}$ 更新参数。
- **验证与选择（`DataModule`）：** 每轮之后跟踪留出风险，在不泄露测试数据的前提下调优超参数 $(\eta, |\mathcal{B}|, \lambda)$。
:::

::: {.col .fig}
![](../img/singleneuron.svg){.nostretch width=100%}
:::
:::

::: {.d2l-note .rule}
把线性回归看作神经网络，它就是一个有 $d$ 个输入、$1$ 个线性输出神经元的全连接层。
:::
:::
