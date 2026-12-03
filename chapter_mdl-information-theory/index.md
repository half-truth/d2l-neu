# 深入信息论
:label:`chap_mdl-information-theory`

本书中的大多数模型都是通过最小化交叉熵损失来训练的：它把"给观测到的结果赋予高概率"这一非正式目标，转化为一个可用于梯度下降的平滑目标函数。然而这个损失数值究竟度量了什么？当一个语言模型报告每字符 1.2 nats 时，它最低能降到多少？当我们把交叉熵替换为变分自编码器的 KL 惩罚项或生成对抗网络的判别器时，我们比较的又是什么？

Claude Shannon 在 1948 年回答了这些问题，当时他正在思考一条消息能以多高的效率穿过一条有噪声的线路。他提出的不可预测性度量——*熵*（entropy）——设定了一个硬性下界，任何模型的交叉熵都不会低于它（:numref:`subsec_info_theory_basics`）。三条推论贯穿整个深度学习。第一，交叉熵超出数据熵的部分等于数据到模型的*KL 散度*（KL divergence），只有当二者完全一致时才消失。第二，以比特计的模型总损失实际上就是一个压缩文件的大小（最多相差两个开销比特），这为语言模型的困惑度（:numref:`subsec_perplexity`）赋予了直接的操作性含义。第三，学习到的判别器只能给出散度和互信息的下界：在对比学习中，从 $N$ 个候选中识别出一个配对至多能证明 $\log N$ nats 的信息，而弱对抗判别器（:numref:`sec_gan_objectives`）可以让相距甚远的分布显得很接近。

本章分三部分展开。第一部分介绍熵与交叉熵（:numref:`sec_mdl-information_theory`），并把对数损失直接与无损压缩和困惑度联系起来（:numref:`sec_mdl-coding-compression`）。第二部分讨论密度比散度的一个关键失败模式（:numref:`sec_mdl-divergences-distances`）：当模型样本与数据不重叠时，KL 发散到无穷，而有界的 $f$-散度则以零梯度饱和。比较平滑检验函数的期望或最优传输代价（:numref:`sec_mdl-test-functions-transport`）可以恢复有信息量的梯度，而匹配对数密度斜率（:numref:`sec_mdl-scores`）则无需处理难解的配分函数即可比较未归一化的模型。第三部分通过互信息、数据处理不等式、Fano 不等式和信息瓶颈研究随机变量对（:numref:`sec_mdl-mutual-information`），最终落到基于样本的估计与 InfoNCE（:numref:`sec_mdl-mi-estimation`）；如果你想把传输和得分的内容留到 :numref:`chap_gans` 和 :numref:`chap_diffusion` 再学，最后两节在学完 :numref:`sec_mdl-information_theory` 之后是自成一体的。

我们假设读者熟悉 Jensen 不等式（:numref:`chap_mdl-optimization`）、条件分布和最大似然（:numref:`chap_mdl-probability-statistics`）。纠错码、Kolmogorov 复杂度和信息几何在 :numref:`sec_mdl-information-theory-further-reading` 中概述。

```toc
:maxdepth: 2

mdl-information-theory
mdl-coding-compression
mdl-divergences-distances
mdl-test-functions-transport
mdl-scores
mdl-mutual-information
mdl-mi-estimation
further-reading
```

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §37]{.kicker}

Information Theory and Divergences<br>**entropy · cross-entropy · source coding · f-divergences · optimal transport · scores · mutual information**
:::
:::

::: {.slide title="为什么用交叉熵训练模型？"}
[Central Questions of Chapter §{num:chap_mdl-information-theory}]{.kicker}

::: {.cols .vc}
::: {.col}
- **损失数值度量了什么？** 每个交叉熵损失都可分解为一个不可约减的数据下界加上一个非负的散度间隙：$\textrm{CE}(P, Q) = H(P) + D_{\textrm{KL}}(P \| Q) \ge H(P)$。
- **为什么对数损失实实在在是一个文件大小？** 算术编码可以把在 $q(x_i \mid x_{<i})$ 之下的 $n$ 个符号压缩到 $n\,\textrm{CE}_2(P, Q) + 2$ 比特。
- **KL 爆炸了怎么办？** 最优传输（$W_1$）、核 MMD 和得分匹配仅凭样本或斜率就能比较分布。
:::

::: {.col .fig .big}
@fig:ch37-info-ce-decomposition
:::
:::
:::

::: {.slide title="每个实践者都需要的三条核心定理"}
[Core Mathematical Pillars]{.kicker}

::: {.cols .vc}
::: {.col}
- **Gibbs 不等式（§{sec_mdl-information_theory}）：** $D_{\textrm{KL}}(P \| Q) \ge 0$（$= 0 \iff P = Q$），因此任何分类器都无法超越条件标签熵 $H(Y \mid X)$。
- **信源编码（§{sec_mdl-coding-compression}）：** Kraft 不等式（$\sum_i 2^{-\ell_i} \le 1$）与算术编码能把任何因果 LLM 变成无损压缩器。
- **变分判别器（§§{sec_mdl-divergences-distances}–§{num:sec_mdl-mi-estimation}）：** $f$-GAN 与 InfoNCE 从样本出发给出散度和互信息的下界；InfoNCE 的界在批大小为 $N$ 时封顶于 $\log N$ nats。
:::

::: {.col .fig .big}
@fig:ch37-info-three-pillars
:::
:::
:::

::: {.slide title="第 §{num:chap_mdl-information-theory} 章路线图：七个环环相扣的章节"}
[Chapter Architecture]{.kicker}

::: {.cols .vc}
::: {.col}
- **主线 1：对数损失、编码与困惑度（§§{sec_mdl-information_theory}–§{num:sec_mdl-coding-compression}）：** 惊奇度、Shannon 熵、Gibbs 下界、标签平滑、蒸馏、Kraft 不等式、算术编码、MDL、AEP 与困惑度。
- **主线 2：散度、传输与得分（§§{sec_mdl-divergences-distances}–§{num:sec_mdl-scores}）：** $f$-散度、Pinsker 不等式、$f$-GAN、IPM、核 MMD、Wasserstein $W_1$、Sinkhorn 最优传输、Stein 恒等式、得分匹配与 KSD。
- **主线 3：相关性与对比式界（§§{sec_mdl-mutual-information}–§{num:sec_mdl-mi-estimation}）：** 互信息、DPI、Fano 不等式、信息瓶颈、KSG 近邻、McAllester–Stratos 上限与 InfoNCE。
:::

::: {.col .fig .big}
@fig:ch37-info-chapter-roadmap
:::
:::
:::

::: {.slide title="按可用的信息类型选择分布比较方法"}
[Practical Decision Guide]{.kicker}

::: {.cols .vc}
::: {.col}
- **归一化密度 $q_{\boldsymbol{\theta}}(\mathbf{x}) > 0$：** 通过最大似然最小化**前向 KL** $D_{\textrm{KL}}(P \| Q_{\boldsymbol{\theta}})$（覆盖模式）。
- **未归一化目标 $\tilde{p}(\mathbf{z}, \mathbf{x})$ 且 $q_{\boldsymbol{\theta}}$ 易处理：** 通过变分推断 / ELBO 最小化**反向 KL** $D_{\textrm{KL}}(Q_{\boldsymbol{\theta}} \| P)$（追寻模式）。
- **隐式样本生成器或 EBM：** 仅凭样本的生成器使用**核 MMD** / **Wasserstein $W_1$**；当只有得分 $-\nabla_{\mathbf{x}}E_{\boldsymbol{\theta}}$ 易处理时，使用 **Fisher 散度** / **KSD**。
:::

::: {.col .fig .big}
@fig:ch37-info-access-decision-tree
:::
:::
:::

::: {.slide title="基准测试与学习路径"}
[How to Navigate This Chapter]{.kicker}

本章中的每一个理论界都在具体、可复现的基准上检验过：

- **离散基准：** 二进可分信源 $(\tfrac12, \tfrac14, \tfrac18, \tfrac18)$、非对称分布对 $P = (0.6, 0.3, 0.1)$ vs. $Q = (0.2, 0.5, 0.3)$、翻转比特（$\delta = 0.1$），以及 *The Time Machine* 的字符级压缩。
- **连续基准：** 平移与方差缩放的高斯分布 $\mathcal{N}(0, 1)$ vs. $\mathcal{N}(d, \sigma^2)$、双峰高斯混合（$70/30$ 混合比），以及 $\rho = 0.9$ 和 $\rho = 0.99$ 的相关双变量高斯分布对。
- **三条模块化学习路径：**
  1. **对数损失与语言模型（§§{sec_mdl-information_theory}–§{num:sec_mdl-coding-compression}）：** 为监督学习和困惑度而读，可一路读到底。
  2. **生成式建模比较（§§{sec_mdl-divergences-distances}–§{num:sec_mdl-scores}）：** GAN、流匹配和扩散模型的重要背景。
  3. **相关性与对比学习（§§{sec_mdl-mutual-information}–§{num:sec_mdl-mi-estimation}）：** 在 §{sec_mdl-information_theory} 之后自成一体；为 VAE、SimCLR 和 CLIP 而读。
:::
