# 生成对抗网络
:label:`chap_gans`

假设我们从 100 维随机向量 $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ 出发，将其送入神经网络 $G(\mathbf{z})$ 来生成一张图像。写下这样一个生成器网络只需几行代码；训练它才是挑战所在。与最大化已观测标签或词元的对数似然的分类器或自回归语言模型不同，直接生成器在图像上定义了一个隐式分布，却没有可最大化的显式密度 $q(\mathbf{x})$。当我们只能从中采样、却无法计算其似然时，该如何训练这样的生成模型？

我们已经看到，分类器如何仅凭样本就能比较两个分布。在 :numref:`subsec_covariate-shift-correction` 中修正协变量偏移时，我们训练了一个二分类器来区分训练输入与测试输入，其最优 logit 恰好恢复了两个分布之间的对数密度比。:citet:`Goodfellow.Pouget-Abadie.Mirza.ea.2014` 将这种双样本比较转化为一条生成式训练原则：在*生成对抗网络*（generative adversarial network, GAN）中，*判别器*（discriminator，或称*评论员*，critic）$D$ 被训练来区分真实数据与生成的样本，而*生成器*（generator）$G$ 则被训练来生成判别器无法与真实数据区分开的样本。借助判别器的梯度，生成器得以了解自己的样本相对于数据分布在哪些区域过多或过少，而全程无需显式写出任何密度。

尽管扩散模型与流匹配模型（:numref:`chap_diffusion`）已在通用图像合成中大幅取代了独立的 GAN，对抗目标仍是现代生成系统的核心组成部分：它训练着潜扩散模型背后的潜自编码器、神经音频声码器，以及从多步扩散教师蒸馏而来的一步生成器。

本章分三个阶段展开对抗式建模。我们首先讨论目标函数与散度：:numref:`sec_basic_gan` 推导最优对数损失判别器、其 Jensen–Shannon 散度以及非饱和生成器损失；:numref:`sec_gan_objectives` 将该框架推广到 $f$-散度与积分概率度量（最大均值差异与 Wasserstein-1 距离）；:numref:`sec_gan_relativistic` 则引入基于 Bradley–Terry 排序的相对论式配对判别器（RpGAN）。接着，:numref:`sec_gan_convergence` 在 Dirac-GAN 上研究极小极大训练动力学，说明为什么未正则化的更新会旋转或向外螺旋，以及零中心梯度惩罚（$R_1$ 与 $R_2$）如何稳定 R3GAN 配方 :cite:`Huang.Gokaslan.Kuleshov.ea.2024`。最后，:numref:`sec_dcgan` 和 :numref:`sec_gan_conditional` 将卷积与投影条件化架构扩展到图像合成，并介绍特征空间评估指标（FID、KID 以及 $k$-NN 精确率与召回率），而 :numref:`sec_gan_beyond` 则解释对抗判别器如何在扩散蒸馏、图像词元器与语音声码器中防止条件均值模糊。

```toc
:maxdepth: 2

gan
objectives
relativistic
convergence
dcgan
conditional
adversarial-losses
further-reading
```

## 记号 {.unnumbered}

:numref:`tab_gan_notation` 总结了本章使用的记号。散度与熵以 nat 为单位，并沿用 :numref:`chap_mdl-information-theory` 的约定：$D_{\textrm{KL}}$ 表示 Kullback–Leibler 散度，$\mathrm{JS}$ 表示 Jensen–Shannon 散度，$H$ 表示微分熵或离散熵，$H_b(t)$ 表示参数为 $t$ 的伯努利分布的二元熵。

:本章使用的记号。
:label:`tab_gan_notation`

| 符号 | 含义 | 首次出现 | 常见替代记号 |
|:--|:--|:--|:--|
| $p$, $q$, $m = \tfrac12(p + q)$ | 数据、生成器与均衡混合分布的密度 | :numref:`sec_basic_gan` | $p_{\textrm{data}}$, $p_g$ |
| $x \sim p$, $x' \sim q$; $y \in \{0, 1\}$ | 真实样本、生成样本与来源标签（$1$ = 真实） | :numref:`sec_basic_gan` | |
| $z \in \mathbb{R}^{d_z}$, $G$ | 潜向量与生成器网络（$x' = G(z)$） | :numref:`sec_basic_gan` | |
| $D$; $V(D)$ | 评论员/判别器的真实性 logit；极小极大价值函数 | :numref:`sec_basic_gan` | |
| $\rho = p/q$, $\lambda = \log(p/q)$ | 密度比与对数密度比 | :numref:`sec_basic_gan` | |
| $w_{\textrm{sat}}$, $w_{\textrm{ns}}$, $w_{\textrm{Rp}}$ | 逐样本生成器梯度权重（饱和、非饱和、相对论式） | :numref:`sec_basic_gan`, :numref:`sec_gan_relativistic` | |
| $\eta = p/(p + q)$ | 贝叶斯类别后验 $P(y = 1 \mid x)$ | :numref:`sec_gan_objectives` | |
| $\ell$, $L(\eta)$, $\Delta_\ell(p, q)$ | 间隔收益、条件贝叶斯风险与贝叶斯风险差距 | :numref:`sec_gan_objectives` | |
| $D_f(p \,\|\, q)$; $k(x, x')$ | 带凸函数 $f$ 的 $f$-散度；正定核 | :numref:`sec_gan_objectives` | |
| $\Phi(D)$, $d_{\mathrm{Rp}}(p, q)$ | 相对论式配对目标与配对散度 | :numref:`sec_gan_relativistic` | |
| $R_1$, $R_2$; $\gamma$ | 在真实样本与生成样本处的零中心梯度惩罚；惩罚权重 | :numref:`sec_gan_convergence` | |
| $c$, $e_c$, $\phi(x)$ | 条件变量、条件嵌入与特征表示 | :numref:`sec_dcgan`, :numref:`sec_gan_conditional` | |

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §16]{.kicker}

生成对抗网络<br>**隐式密度估计 · 极小极大双样本博弈 · $f$-散度与 IPM · 旋转动力学与梯度惩罚 · 条件生成与感知判别器**
:::
:::

::: {.slide title="无似然训练隐式生成器"}
[核心问题]{.kicker}

**隐式生成器**（implicit generator）抽取一个潜向量 $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{d_z})$（$d_z = 100$），并在一次前向传播中产生图像 $\mathbf{x}' = G(\mathbf{z}) \in \mathbb{R}^{d_x}$——定义了一个采样过程，却没有可最大化的易处理密度 $q(\mathbf{x})$：

::: {.cols .vc}
::: {.col}
- **低维流形支撑：** 将 $100$ 个潜坐标映射到 $784$ 个（Fashion-MNIST）或 $12{,}288$ 个（$64 \times 64$ RGB）像素上，会使生成样本集中在一张没有 Lebesgue 密度的薄面上。
- **似然为何误导（Theis 等人，2016）：** 将真实密度与 $99\%$ 噪声混合，$\tilde{p} = 0.01\,p_{\textrm{data}} + 0.99\,p_{\textrm{noise}}$，则满足 $\log \tilde{p}(\mathbf{x}) \ge \log p_{\textrm{data}}(\mathbf{x}) - \log 100$——距最优模型仅差 $4.6$ nat（图像上总共有数千 nat），却输出了 $99\%$ 的纯噪声。
- **核心思想：** 用一个学习到的**双样本评论员** $D$ 取代似然评估，直接检视生成样本。
:::

::: {.col .fig}
![](../img/mdl-gan-dcgan.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="作为密度比估计的双样本分类"}
[核心机制]{.kicker}

Goodfellow 等人（2014）将双样本二分类转化为一条生成式训练原则：让**生成器** $G$ 与**判别器（评论员）** $D$ 相互对抗：

::: {.cols .vc}
::: {.col}
- **均衡双样本博弈：** 将真实样本 $x \sim p$ 标为 $y = 1$，将生成样本 $x' = G(z) \sim q$ 标为 $y = 0$，二者的先验概率各为 $\frac{1}{2}$。
- **最优评论员恢复对数密度比：** 最小化二元对数损失得到贝叶斯后验 $\sigma(D^\star(x)) = \frac{p(x)}{p(x) + q(x)}$，因此最优 logit 为：
  $$D^\star(x) = \log \frac{p(x)}{q(x)} = \lambda(x)$$
- **无需密度的梯度：** 通过 $D$ 反向传播，会沿 $\nabla_x D(x')$ 将生成样本 $x' = G(z)$ 推向上坡方向，把概率质量从样本过多的区域（$q > p \implies D^\star < 0$）移向样本不足的区域（$p > q \implies D^\star > 0$）。
:::

::: {.col .narrow}
![](../img/mdl-gan-architecture.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="每个对抗博弈的三个设计维度"}
[统一框架]{.kicker}

::: {.cols .vc}
::: {.col}
- **经典极小极大为何饱和：** 当生成样本偏离数据支撑集时，$\max_D V(D) = 2\,\mathrm{JS}(p, q) - 2\log 2$ 在 $\mathrm{JS}(p, q) = \log 2 \approx 0.6931$ nat 处趋于平坦，梯度消失。
- **三种正交的修改：** 每个 GAN 目标函数都在改变评论员估计什么（$D^\star(\lambda)$ 还是见证函数 $T$）、如何为样本打分（单样本还是 Bradley–Terry 配对），或如何正则化评论员梯度（$R_1 + R_2$）。
- **现代化的 R3GAN 配方（Huang 等人，2024）：** 将配对排序（`RpGAN`）与零中心惩罚 $R_1 + R_2$ 相结合，在不使用 BatchNorm 的情况下抑制旋转动力学。
:::

::: {.col .fig .big}
@fig:ch16-gan-three-axes
:::
:::
:::

::: {.slide title="第 §{num:chap_gans} 章路线图：理论、动力学与系统"}
[架构与数学路线图]{.kicker}

::: {.cols .vc}
::: {.col}
- **第 I 部分：目标与散度（§§{sec_basic_gan}–§{num:sec_gan_relativistic}）：** 从对数损失密度比估计（$D^\star = \log(p/q)$）与非饱和权重（$2\,D_{\textrm{KL}}(m \,\|\, p)$），到 $f$-散度、IPM（$W_1$、MMD）与相对论式配对（$d_{\mathrm{Rp}}$）。
- **第 II 部分：动力学与收敛（§{sec_gan_convergence}）：** 为什么未加惩罚的极小极大步在 Dirac-GAN 上绕行或向外螺旋，以及零中心惩罚 $R_1 + R_2$ 如何将 Jacobian 特征值移入开左半平面。
- **第 III 部分：图像、条件化与应用（§§{sec_dcgan}–§{num:sec_gan_beyond}）：** DCGAN 与无归一化骨干网络的对比、FID/KID 与 $K$-NN 精确率/召回率、投影评论员，以及扩散蒸馏（ADD/DMD2）。
:::

::: {.col .fig .big}
@fig:ch16-gan-roadmap
:::
:::
:::

::: {.slide title="贯穿的基准与学习指南"}
[教学主线]{.kicker}

::: {.cols .vc}
::: {.col}
- **精确密度的二维高斯与混合分布（§{sec_basic_gan}–§{num:sec_gan_relativistic}）：** 将评论员 logit 与解析式 $\lambda(x) = \log(p(x)/q(x))$ 对照，并以 $D_{\textrm{KL}}(q \,\|\, p)$ 与 $\mathrm{JS}(p, q)$ 的精确 nat 值度量生成器的拟合程度。
- **25 个高斯的 $5 \times 5$ 网格（§{sec_gan_convergence}）：** 分辨究竟是配对排序还是 $R_1 + R_2$ 梯度惩罚消除了模式丢失。
- **图像与条件合成（§{sec_basic_gan}，§{sec_dcgan}–§{num:sec_gan_conditional}）：** Fashion-MNIST（$28 \times 28$）、Pokémon 精灵图（$64 \times 64$）与 10 类 CIFAR-10（$32 \times 32$）。
- **双峰回归与蒸馏（§{sec_gan_beyond}）：** 双带基准 $x = c \pm 1 + 0.05\,\xi$，配有精确闭式解的去噪教师。
:::

::: {.col .fig}
![](../img/mdl-gan-weights.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="概念自测：驾驭对抗式表述"}
[检验你的理解]{.kicker}

用本章概述中的三个基础情境检验你的直觉：

1. **解读最优评论员的 logit：** 最优对数损失评论员在点 $x_1$ 处返回 $D^\star(x_1) = 1.2$，在点 $x_2$ 处返回 $D^\star(x_2) = -2.0$。每个点处的密度比 $p(x)/q(x)$ 是多少？生成器应在哪个点附近降低其样本密度？
2. **诊断三种失效模式：** 训练中你观察到：(a) 生成样本远离数据，且生成器梯度几乎为零；(b) 两者的损失都在均衡点附近徘徊，而生成样本却沿一个环旋转；(c) 请求生成 *“鸟”* 时总是返回完全相同的典型鸟图像。本章的哪个机制对应处理每种症状？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 由于 $D^\star(x) = \log(p(x)/q(x))$，可得 $p(x_1)/q(x_1) = e^{1.2} \approx \mathbf{3.32}$（真实数据的密度是 $3.3\times$ 倍），$p(x_2)/q(x_2) = e^{-2.0} \approx \mathbf{0.135}$（生成器的密度约多出 $7.4\times$ 倍）。生成器必须把概率质量从 **$x_2$** 移向 **$x_1$**。
2. **(a)** 使用**非饱和生成器损失**（§{sec_basic_gan}）或平滑/带惩罚的评论员（§{sec_gan_objectives}），使被拒绝的样本（$D(x') \ll 0$）仍保持单位梯度权重。**(b)** 加入**零中心梯度惩罚 $R_1 + R_2$**（§{sec_gan_convergence}）与指数移动平均（**EMA**，§{sec_dcgan}），以抑制旋转的极小极大动力学。**(c)** 度量**逐类 $K$-NN 召回率**（§{sec_gan_conditional}），以捕获被高分类器对齐掩盖的类内模式塌缩。
:::
:::

::: {.slide title="小结：核心记号与本章综合"}
[要点]{.kicker}

::: {.cols .vc}
::: {.col}
- **双样本领域与对数比：** 真实样本 $x \sim p$ 与生成样本 $x' = G(z) \sim q$ 构成均衡混合分布 $m = \frac{1}{2}(p + q)$，最优评论员目标为 $\lambda(x) = \log(p(x)/q(x))$，贝叶斯后验为 $\eta(x) = \sigma(\lambda(x))$。
- **逐样本生成器权重：** 用 $w_{\textrm{sat}} = \sigma(D(x'))$、$w_{\textrm{ns}} = \sigma(-D(x'))$ 或平移不变的 $1 - w_{\textrm{Rp}} = \mathbb{E}_p[\sigma(D(x) - D(x'))]$ 对 $\nabla_\theta D(G_\theta(z))$ 重新缩放。
- **均衡点阻尼：** 零中心惩罚 $R_1 + R_2 = \frac{\gamma}{2}(\mathbb{E}_p\|\nabla_x D\|^2 + \mathbb{E}_q\|\nabla_{x'} D\|^2)$ 在 $q = p$（$\nabla_x D^\star = \mathbf{0}$）处为零，同时稳定极小极大轨迹。
:::

::: {.col .fig .big}
@fig:ch16-gan-notation-map
:::
:::
:::
