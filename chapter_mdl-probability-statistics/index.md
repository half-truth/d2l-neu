# Probability and Statistical Learning
:label:`chap_mdl-probability-statistics`

在本书正文中，我们用平方误差训练回归模型，用交叉熵训练分类器（:numref:`sec_linear_regression`、
:numref:`sec_softmax`），在有限的测试集上报告准确率，并通过比较验证分数来挑选模型
（:numref:`sec_generalization_basics`）。上述每一步都是从有限样本中做出一次推断。考虑一枚
在 $13$ 次抛掷中正面朝上 $9$ 次的硬币：它的经验偏差是 $9/13 \approx 0.69$，然而一枚均匀硬币
在八次试验中就会有一次产生至少九次正面。测试准确率就是这同一枚硬币，每个测试样本抛掷一次；
本章要发展的数学，正是解释有限样本何时支持可靠结论、何时会误导我们。

厘清样本的不确定性依赖于四个彼此独立的想法：描述结果如何变化的*分布*；把样本映射为一个数的
*估计量*，其在假想样本间的波动不同于以眼前这单个样本为条件的*后验*；以及*泛化界*，它证实在
何种情形下有限样本上的低误差能保证在新数据上同样低误差。

我们按顺序讨论这四个想法。首先，我们建立连续密度（:numref:`sec_mdl-random_variables`）、
联合分布与雅可比变换（:numref:`sec_mdl-joint-distributions`）、标准命名分布
（:numref:`sec_mdl-distributions`），以及它们在指数族中的统一
（:numref:`sec_mdl-exponential-family`）——后者解释了为什么线性、逻辑斯谛和 softmax 回归都
共享"预测减观测"这一梯度。接下来，:numref:`sec_mdl-statistics` 讲授误差条、假设检验、置信
区间与自助法，而 :numref:`sec_mdl-maximum_likelihood` 从最大似然推导出我们的训练损失，并把
参数方差与 Fisher 曲率联系起来。隐变量引出证据下界与期望最大化
（:numref:`sec_mdl-latent-em-elbo`）；当后验没有闭式解时，随后是 Laplace 近似、蒙特卡罗、
马尔可夫链蒙特卡罗与变分近似（:numref:`sec_mdl-bayesian-computation`）。最后，
:numref:`sec_mdl-concentration-generalization` 证明有限样本尾界与高维壳层集中性，
:numref:`sec_mdl-generalization-bounds` 将其扩展到选择后的一致收敛
（:numref:`chap_classification_generalization`），而 :numref:`sec_mdl-naive_bayes` 则把分布、
平滑与校准应用到图像分类上。

熟悉 :numref:`sec_prob` 的读者可以略过开头的矩代数；:numref:`sec_mdl-bayesian-computation`
与 :numref:`sec_mdl-naive_bayes` 在第一遍阅读时可以跳过而不破坏后续的依赖关系。完整的熵与散度
理论在 :numref:`chap_mdl-information-theory` 中继续，而测度论、时间序列与非参数扩展则在
:numref:`sec_mdl-probability-statistics-further-reading` 中概述。

```toc
:maxdepth: 2

mdl-random-variables
mdl-joint-distributions
mdl-distributions
mdl-exponential-family
mdl-statistics
mdl-maximum-likelihood
mdl-latent-em-elbo
mdl-bayesian-computation
mdl-concentration-generalization
mdl-generalization-bounds
mdl-naive-bayes
further-reading
```

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §36]{.kicker}

Probability and Statistical Learning: Foundations of Inference Under Uncertainty<br>**densities & Jacobians · exponential families · estimation & testing · MLE & ELBO · Bayesian computation · concentration & generalization**
:::
:::

::: {.slide title="Why Deep Learning Needs Statistical Foundations"}
[Motivation]{.kicker}

::: {.cols .vc}
::: {.col}
- **贯穿全书的硬币（$13$ 次抛掷 $9$ 次正面）：** $\hat{\theta} = 9/13 \approx 0.692$，而均匀硬币（$\theta = 0.5$）有 $13.3\%$ 的概率产生 $\ge 9$ 次正面——这与在有限留出集上的测试准确率如出一辙。
- **前向与反向推理：** *概率*（§{sec_mdl-random_variables}–§{num:sec_mdl-exponential-family}）把已知模型映射到结果的频率；*统计*（§{sec_mdl-statistics}–§{num:sec_mdl-bayesian-computation}）把有限数据映射回估计量、误差条与后验。
- **选择后的保证（§{sec_mdl-concentration-generalization}–§{num:sec_mdl-generalization-bounds}）：** 在多轮验证中挑选最优模型，本质上是伪装起来的多重检验，需要一致收敛界。
:::

::: {.col .fig .big}
@fig:ch36-prob-coin-thread
:::
:::
:::

::: {.slide title="Four Pillars of Probabilistic Learning"}
[Chapter Architecture]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 分布与统一形式（§{sec_mdl-random_variables}–§{num:sec_mdl-exponential-family}）：** 密度、雅可比、命名分布，以及指数族 $h(\mathbf{x})e^{\boldsymbol{\eta}^\top T(\mathbf{x}) - A(\boldsymbol{\eta})}$。
- **2. 估计、检验与似然（§{sec_mdl-statistics}–§{num:sec_mdl-maximum_likelihood}）：** 偏差–方差权衡、$p$ 值、置信区间、作为 KL 投影的 MLE，以及 Fisher 信息。
- **3. 隐变量模型与后验（§{sec_mdl-latent-em-elbo}–§{num:sec_mdl-bayesian-computation}）：** 边际似然 $\log p(\mathbf{x})$、Jensen 不等式、ELBO、EM、Laplace 近似、变分推断与 MCMC。
- **4. 集中性与泛化（§{sec_mdl-concentration-generalization}–§{num:sec_mdl-naive_bayes}）：** Chernoff/Hoeffding 界、高维壳层几何、Rademacher 复杂度与朴素贝叶斯。
:::

::: {.col .fig .big}
@fig:ch36-prob-four-pillars
:::
:::
:::

::: {.slide title="Roadmap: Distributions to Posteriors (§{sec_mdl-random_variables}–§{num:sec_mdl-bayesian-computation})"}
[Section Guide (Part I)]{.kicker}

::: {.cols .vc}
::: {.col}
- **§{sec_mdl-random_variables}–§{num:sec_mdl-joint-distributions}（连续微积分）：** $F'(x) = p(x)$、逆变换采样 $X = F^{-1}(U)$、Eve 律，以及雅可比体积拉伸 $|\det J_g|^{-1}$。
- **§{sec_mdl-distributions}–§{num:sec_mdl-exponential-family}（分布目录与指数族）：** 二项到泊松与中心极限定理的极限、Schur 高斯条件化、累积量导数 $\nabla A = \mathbb{E}[T]$，以及共轭更新。
- **§{sec_mdl-statistics}–§{num:sec_mdl-bayesian-computation}（推断与隐变量）：** $\mathrm{MSE} = \mathrm{Bias}^2 + \mathrm{Var}$、配对检验、自助法、Fisher 曲率 $nI(\theta)$、经由 ELBO 的 EM，以及 MCMC/变分后验。
:::

::: {.col .fig .big}
@fig:ch36-prob-roadmap-p1
:::
:::
:::

::: {.slide title="Roadmap: Guarantees and Synthesis (§{sec_mdl-concentration-generalization}–§{num:sec_mdl-naive_bayes})"}
[Section Guide (Part II)]{.kicker}

::: {.cols .vc}
::: {.col}
- **§{sec_mdl-concentration-generalization} 集中不等式：** 通过 Chernoff/Hoeffding 把 Chebyshev 的 $1/(n\varepsilon^2)$ 界升级为指数衰减 $\exp(-2n\varepsilon^2)$，并证明为什么高维高斯集中在半径 $\sqrt{d}$ 的薄壳上。
- **§{sec_mdl-generalization-bounds} 泛化界：** 通过并界、Rademacher 复杂度与良性过拟合，对模型搜索中最坏情况的泛化误差 $\sup_{h \in \mathcal{H}} |R(h) - \hat{R}_n(h)|$ 定界。
- **§{sec_mdl-naive_bayes} 朴素贝叶斯分类器：** 把类别/伯努利似然与 Laplace 加一平滑组合成端到端的生成式图像分类器。
:::

::: {.col .fig .big}
@fig:ch36-prob-roadmap-p2
:::
:::
:::

::: {.slide title="How to Navigate Chapter §{num:chap_mdl-probability-statistics}"}
[Study Guide]{.kicker}

::: {.cols}
::: {.col}
- **核心理论主干：** 依次阅读 **§{sec_mdl-random_variables}–§{num:sec_mdl-maximum_likelihood}**，看连续密度与指数族如何统一正文中每一个监督损失函数与统计误差条。
- **快速通道：** 如果你对 §{sec_prob}（预备的离散概率）已经熟悉，可略过 §{sec_mdl-random_variables}–§{num:sec_mdl-joint-distributions} 中的基础矩代数，专注于逆变换采样、Eve 律、雅可比行列式与高斯条件化。
:::

::: {.col}
- **模块化的进阶主题：** **§{sec_mdl-bayesian-computation}（贝叶斯计算）** 与 **§{sec_mdl-naive_bayes}（朴素贝叶斯）** 内容自足，第一遍阅读时可以跳过而不破坏后续依赖。
- **与其他数学章节的联系：** 线性代数的谱与正定性来自 **第 §{num:chap_mdl-linear-algebra} 章**，多元雅可比与凸性来自 **第 §{num:chap_mdl-calculus}–§{num:chap_mdl-optimization} 章**，而完整的熵/KL 理论在 **第 §{num:chap_mdl-information-theory} 章** 中继续。
:::
:::

::: {.d2l-note}
**下一节（§{sec_mdl-random_variables} 随机变量）：** 为什么连续结果的点概率为零、密度与累积分布函数如何经由 $F'(x) = p(x)$ 相关联，以及为什么重尾会破坏样本均值。
:::
:::
