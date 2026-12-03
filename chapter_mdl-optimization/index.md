# 优化
:label:`chap_mdl-optimization`

本书中每个神经网络都由同样的基本循环训练：计算损失的梯度，沿反方向走一步，重复。在 :numref:`chap_optimization` 中，我们实证地看到动量、自适应步长和学习率表对该循环在真实网络上的作用，留下三个问题。为什么学习率存在一个硬上限？为什么低于该上限的步长仍可能疼痛般地缓慢？为什么梯度噪声阻止训练收敛？

优化理论将每个问题都与目标函数的几何结构联系起来。最陡的曲率决定了最大安全步长；最陡曲率与最平缓曲率的比值决定了迭代次数；凸性决定了驻点是否为全局最优。贯穿本章，我们反复回到狭窄的抛物面 $\tfrac12(x_1^2 + 1000\,x_2^2)$，它在一个方向上比另一个方向陡一千倍：沿陡峭边坡保持安全的步长，沿平坦山谷仅能轻轻推动迭代点。而 :numref:`chap_optimization` 关注实践与测量，本章提供自包含的证明与底层几何。

本章分为三个部分展开。在精确梯度下，:numref:`sec_mdl-gradient-based-optimization` 证明步长上限与迭代次数，并展示动量如何将曲率比替换为其平方根；:numref:`sec_mdl-convexity` 建立了驻点为全局最小值的条件；二者之间，:numref:`sec_mdl-curvature-methods` 介绍主动建模曲率的牛顿法、拟牛顿法和信赖域方法。转向有噪声梯度时，:numref:`sec_mdl-stochastic-gradient-methods` 展示了固定步长 SGD 为何停滞在与步长成比例的噪声底端，:numref:`sec_mdl-adaptive-stochastic-methods` 测试了逐坐标缩放与 AdamW 相对于重球动量的表现。最后，:numref:`sec_mdl-constrained-optimization-duality` 和 :numref:`sec_mdl-lagrangian-duality` 发展了 KKT 条件、投影、近端步及背后的对偶性，支撑范数预算 (:numref:`sec_weight_decay`)；:numref:`sec_mdl-numerical-stability-conditioning` 分析浮点精度、消失尾差与条件数 (:numref:`sec_numerics`)。

我们假设熟悉梯度与黑塞矩阵 (:numref:`sec_mdl-multivariable_calculus`) 和特征分解 (:numref:`sec_mdl-eigendecompositions`)。由于深度网络损失既非全局光滑也非凸，我们的定理仅作为局部模型，各章节明确注明其局限性；内点法与算子分割方法在 :numref:`sec_mdl-optimization-further-reading` 中作调查。

```toc
:maxdepth: 2

mdl-gradient-based-optimization
mdl-curvature-methods
mdl-convexity
mdl-stochastic-gradient-methods
mdl-adaptive-stochastic-methods
mdl-constrained-optimization-duality
mdl-lagrangian-duality
mdl-numerical-stability-conditioning
further-reading
```

## 符号表 {.unnumbered}

贯穿本章，我们遵循 :numref:`tab_mdl-opt-notation` 汇总的惯例。各小节重述其最常用的符号，单个小节特有的符号在其首次出现处介绍。

:优化章节符号。星号 $\star$ 标记最优值，星号 $*$ 标记凸共轭。矩阵加粗。
:label:`tab_mdl-opt-notation`

| 符号 | 含义 |
|:--|:--|
| $f$, $\ell(\mathbf{w})$ | 目标函数；作为权重函数的训练损失 |
| $\mathbf{x}^\star$, $f^\star$ | 一个极小点和最小值 |
| $\nabla f$, $\nabla^2 f$, $\mathbf{g}_k$ | 梯度、黑塞矩阵；第 $k$ 步使用的梯度（或随机梯度） |
| $L$, $\mu$ | 光滑度与强凸常数，$\mu\mathbf{I} \preceq \nabla^2 f \preceq L\mathbf{I}$ |
| $\kappa = L/\mu$; $\kappa(\mathbf{A})$ | 问题的条件数；矩阵的条件数，$\sigma_{\max}(\mathbf{A})/\sigma_{\min}(\mathbf{A})$ |
| $\lambda_i$, $\lambda_{\max}(\mathbf{A})$ | 黑塞矩阵或二次型矩阵 $\mathbf{A}$ 的特征值 |
| $\eta$, $\beta$ | 步长（学习率）；动量系数 |
| $k$, $t$ | 迭代索引；自适应方法的优化步 |
| $\epsilon$ | 目标精度；在 Adam 中，使除法保持有限的常数 |
| $n$, $d$, $\mathcal{B}$, $b$ | 样本数；变量数；小批量及其大小 |
| $\boldsymbol{\Sigma}$ | 单样本梯度的协方差 |
| $\mathbf{m}_t$, $\mathbf{v}_t$; $\beta_1$, $\beta_2$ | Adam 的一阶与二阶矩估计；它们的衰减率 |
| $\mathbf{P}$ | 预条件子：步长为 $-\eta\,\mathbf{P}^{-1}\mathbf{g}$ |
| $g_i$, $h_j$ | 不等式约束 $g_i(\mathbf{x}) \le 0$；等式约束 $h_j(\mathbf{x}) = 0$ |
| $\lambda$, $\nu$ | 不等式与等式约束的乘数；$\lambda$ 还对衰减项 $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ 加权 |
| $\mathcal{L}$, $q$ | 拉格朗日函数；对偶函数 |
| $p^\star$, $d^\star$ | 原问题与对偶问题的最优值 |
| $f^*$ | $f$ 的凸共轭 |
| $\Pi_C$, $\mathrm{prox}_\psi$ | 集合 $C$ 上的欧氏投影；$\psi$ 的近端算子 |
| $u$, $\varepsilon_{\mathrm{mach}}$ | 浮点格式的单位舍入误差与机器精度，$u = \varepsilon_{\mathrm{mach}}/2$ |

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §35]{.kicker}

Mathematics for Deep Learning: Optimization<br>**smoothness · condition number · momentum · curvature · convexity · stochastic noise · preconditioning · duality · numerics**
:::
:::

::: {.slide title="每个训练循环留下的三个问题"}
[Motivation]{.kicker}

::: {.cols .vc}
::: {.col}
- **为什么存在硬步长上限？** 沿最陡方向跨过 $2/L$ 会越过山谷边墙并增加损失。
- **为什么安全步长却爬行缓慢？** 当曲率相差 $\kappa = L/\mu$ 时，最陡边坡限制了 $\eta$，而最平缓方向则停滞不前。
- **为什么小批量噪声阻止高于 $f^\star$ 的收敛？** 固定步长 SGD 落入与 $\eta\sigma^2/b$ 成比例的静态噪声球。
:::

::: {.col .fig .big}
@fig:ch35-opt-three-questions
:::
:::
:::

::: {.slide title="运行基准：病态狭谷"}
[Unifying Thread]{.kicker}

::: {.cols .vc}
::: {.col}
我们对 $f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$（$\mu = 1, L = 1000, \kappa = 1000$）验证每个定理：

- **一阶缩放：** 固定步长 GD 耗时 $6{,}908$ 步（$O(\kappa)$），而重球与 Nesterov 动量耗时 $315$–$508$ 步（$O(\sqrt{\kappa})$）。
- **预条件 vs. 旋转：** 精确牛顿法在 $1$ 步内完成。排列 Adam 在 $22$–$48$ 步内达到 $f < 10^{-8}$，GD 则需 $6{,}160$ 步，但 $45^\circ$ 旋转会破坏对角缩放。
- **随机噪声底端：** 固定步长 SGD（$\eta = 10^{-3}, \sigma^2 = 1$）在损失 $7.5 \times 10^{-4}$ 处停滞。
:::

::: {.col .fig .big}
@fig:ch35-opt-benchmark-valley
:::
:::
:::

::: {.slide title="章节架构：三大核心部分"}
[Chapter Roadmap]{.kicker}

::: {.cols .vc}
::: {.col}
- **第一部分：精确梯度与几何（§§{sec_mdl-gradient-based-optimization}–§{num:sec_mdl-convexity}）：** $L$-光滑下降引理，$\kappa$ 与 $\sqrt{\kappa}$ 动量定律，牛顿/BFGS/信赖域，以及凸性保证。
- **第二部分：随机与自适应方法（§§{sec_mdl-stochastic-gradient-methods}–§{num:sec_mdl-adaptive-stochastic-methods}）：** $1/b$ 方差定律，静态噪声底端，Robbins–Monro 表，AdamW，矩阵预条件（K-FAC，Muon）。
- **第三部分：约束、对偶与数值（§§{sec_mdl-constrained-optimization-duality}–§{num:sec_mdl-numerical-stability-conditioning}）：** KKT 条件，投影，近端 ISTA，Fenchel 对偶，浮点条件。
:::

::: {.col .fig .big}
@fig:ch35-opt-chapter-architecture
:::
:::
:::

::: {.slide title="核心数学量与记号"}
[Notation Reference]{.kicker}

::: {.cols}
::: {.col}
- **曲率与条件：**
  - $L$, $\mu$：光滑上限与强凸下限，$\mu\mathbf{I} \preceq \nabla^2 f(\mathbf{x}) \preceq L\mathbf{I}$。
  - $\kappa = L/\mu$：问题条件数；对矩阵 $\mathbf{A}$，$\kappa(\mathbf{A}) = \sigma_{\max}(\mathbf{A})/\sigma_{\min}(\mathbf{A})$。
  - $\mathbf{P}$：重缩放步长为 $-\eta \mathbf{P}^{-1}\mathbf{g}_k$ 的预条件子矩阵。
- **随机与自适应状态：**
  - $\boldsymbol{\Sigma}$, $b$：单样本梯度协方差与小批量大小（噪声功率 $\operatorname{tr}\boldsymbol{\Sigma}/b$）。
  - $\mathbf{m}_t, \mathbf{v}_t$：带衰减因子 $\beta_1, \beta_2$ 的一阶与二阶矩移动平均。
:::

::: {.col}
- **约束、对偶与算子：**
  - $g_i(\mathbf{x}) \le 0$, $h_j(\mathbf{x}) = 0$：带乘数 $\lambda_i \ge 0$ 与 $\nu_j$ 的不等式与等式约束。
  - $\mathcal{L}$, $q$, $p^\star$, $d^\star$：拉格朗日函数、对偶函数、原最优值与对偶最优值（$d^\star \le p^\star$）。
  - $f^*$, $\Pi_C$, $\mathrm{prox}_\psi$：凸共轭、集合 $C$ 上的欧氏投影、近端算子。
- **浮点精度：**
  - $\varepsilon_{\mathrm{mach}} = 2^{-p}$, $u = 2^{-p-1}$：$p$ 位尾数的机器精度与单位舍入误差。
:::
:::
:::

::: {.slide title="如何浏览本章"}
[Study Guide]{.kicker}

::: {.cols .vc}
::: {.col}
- **核心必修（§{sec_mdl-gradient-based-optimization} & §{sec_mdl-convexity}）：** 从这里开始，了解 $2/L$ 步长上限，$\sqrt{\kappa}$ 动量加速，切线下界，Jensen 不等式，以及全局收敛率。
- **深度学习主力（§{sec_mdl-stochastic-gradient-methods} & §{sec_mdl-adaptive-stochastic-methods}）：** 接下来阅读，了解 SGD 噪声底端，cosine/WSD 表，Adam 尺度不变性，解耦 AdamW 与 Muon。
- **按需深入（§{sec_mdl-curvature-methods}, §§{sec_mdl-constrained-optimization-duality}–§{num:sec_mdl-numerical-stability-conditioning}）：** 查阅 L-BFGS/信赖域，KKT/投影/ISTA，Fenchel 对偶，以及 `bf16` 数值稳定性。
:::

::: {.col .fig .big}
@fig:ch35-opt-study-roadmap
:::
:::
:::
