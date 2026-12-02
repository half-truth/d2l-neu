# 扩散模型
:label:`chap_diffusion`

对于 :numref:`chap_gans` 中的对抗生成器而言，需要一个额外的网络，即判别器或评论员，因为一个将噪声映射为数据的生成器没有直接的回归目标。扩散模型与流匹配模型通过逐步用高斯噪声污染每个训练样本，构建一个回归目标；要反转一步高斯噪声，需要估计干净数据在给定噪声观测下的条件期望。

这一视角统一了三条研究线：非平衡热力学与去噪扩散概率模型（denoising diffusion probabilistic model, DDPM）:cite:`sohl2015deep,ho2020denoising`，基于得分的生成式建模 :cite:`song2019generative,song2021score`，以及流匹配或随机插值 :cite:`Lipman.Chen.BenHamu.ea.2022,Liu.Gong.Liu.2022,Albergo.Boffi.VandenEijnden.2023`。在三种表述中，一个神经网络在每一个噪声水平 $t \in [0, 1]$ 都学会了预测干净数据（或等价地，所加噪声、得分 $\nabla_{\mathbf{x}} \log p_t(\mathbf{x})$、或沿路径的速度），并有一个数值采样器从 $t = 1$ 的纯噪声出发，把预测积分回 $t = 0$ 的数据。

将对抗式极小极大目标换成回归，解决了 GAN 的三项局限：训练只需一个通过平方误差优化的网络；加权回归损失对数似然提供了变分界（并通过概率流 ODE 给出精确的对数似然），而似然目标则惩罚缺失的模式。在本章中，我们默认采用这样的表述：在线性路径 $\mathbf{x}_t = (1 - t)\mathbf{x}_0 + t\boldsymbol\epsilon$ :cite:`Esser.Kulal.Blattmann.ea.2024` 上回归速度，而在保持方差不变的路径上使用去噪扩散概率模型的噪声预测器。

前三节推出了完整的数学与算法核心，建立在一个包含三个高斯的二维混合分布上，其中真实密度、得分、后验均值与速度场都有闭式解。:numref:`sec_diffusion-images` 转向 Fashion-MNIST 图像，介绍了时间条件的 U-Net、Fréchet 距离评估与分类器无监督引导。接下来四个节依次讨论采样器（:numref:`sec_diffusion-samplers`）、似然界与设计空间（:numref:`sec_diffusion-design-space`）、潜扩散与 Transformer 骨干（:numref:`sec_diffusion-latent`），以及通过流映射的少步蒸馏（:numref:`sec_diffusion-few-step`）。最后，:numref:`sec_diffusion-discrete` 把扩散扩展到离散词元，方法是用词元掩码替换高斯噪声。更长的数学证明出现在 :numref:`chap_mdl-dynamics`，外部教程、课程和参考实现则收集在 :numref:`sec_diffusion-further-reading`。

```toc
:maxdepth: 2

denoising
gaussian-paths
integration
image-diffusion
samplers
design-space
latent-diffusion
few-step
discrete-diffusion
further-reading
```

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §17]{.kicker}

扩散模型与流式生成模型<br>**去噪与得分 · 高斯概率路径 · ODE 与 SDE 积分 · U-Net 与 DiT · 快速采样器 · 离散掩码**
:::
:::

::: {.slide title="扩散模型为何取代了对抗极小极大博弈"}
[动机]{.kicker}

一个将随机噪声映射为数据的生成器没有直接的监督目标——迫使 GAN 训练一个竞争性的判别器。逐步的高斯污染在每一个噪声水平上都创造了一个明确的回归目标：

::: {.cols .vc}
::: {.col}
- **单网络回归：** 把一个训练样本 $\mathbf{x}_0$ 污染为 $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$，让一个网络直接用平方误差回归到干净点、所加噪声、得分或速度。
- **精确似然与界：** 加权去噪损失对数似然提供了变分界（并通过概率流 ODE 给出精确的对数似然），而确定性概率流 ODE 通过变量变换给出精确的对数密度。
- **模式覆盖保证：** 最小化期望负对数似然 $\mathbb{E}_p[-\log p_{\boldsymbol\theta}] = H(p) + D_{\textrm{KL}}(p \,\|\, p_{\boldsymbol\theta})$ 会严重惩罚丢弃任何一个数据模式。
:::

::: {.col .fig}
![](../img/mdl-diffusion-forward-reverse.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="高斯路径与共享的 log-SNR 时钟"}
[前向过程与时间约定]{.kicker}

本章中的每个连续模型，都在 $t = 0$ 处的干净数据与 $t = 1$ 处的标准高斯噪声 $\boldsymbol\epsilon \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ 之间进行插值：

::: {.cols .vc}
::: {.col}
$$\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$$

- **线性路径（流匹配默认）：** $\alpha_t = 1 - t$ 与 $\sigma_t = t$，以恒定的条件速度 $\dot{\mathbf{x}}_t = \boldsymbol\epsilon - \mathbf{x}_0$ 移动每个训练对。
- **保持方差不变（VP）路径（去噪扩散概率模型）：** $\alpha_t^2 + \sigma_t^2 = 1$，跨越 $T = 1{,}000$ 个离散前向步骤保持单位方差。
- **标准 log-SNR 时钟：** $\lambda_t = \log(\alpha_t^2 / \sigma_t^2)$ 从 $t = 0$ 处的 $+\infty$ 降到 $t = 1$ 处的 $-\infty$；采样器总是从 $t = 1$ 向后积分到 $t = 0$。
:::

::: {.col .fig}
![](../img/mdl-diffusion-paths.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="一个后验均值统一了四个回归目标"}
[数学核心]{.kicker}

因为平方误差由给定输入的条件期望最小化，所以针对每个样本的目标训练能恢复出后验均值 $\hat{\mathbf{x}}_0(\mathbf{x}_t) = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$：

::: {.cols .vc}
::: {.col}
- **Tweedie 恒等式：** 干净点与噪声 $\hat{\boldsymbol\epsilon} = \mathbb{E}[\boldsymbol\epsilon \mid \mathbf{x}_t]$ 的后验均值，决定了边缘密度 $p_t$ 的得分：
  $$\nabla_{\mathbf{x}_t} \log p_t(\mathbf{x}_t) = -\frac{\hat{\boldsymbol\epsilon}(\mathbf{x}_t)}{\sigma_t}$$
- **仿射目标等价：** 由于 $\mathbf{x}_t = \alpha_t \hat{\mathbf{x}}_0 + \sigma_t \hat{\boldsymbol\epsilon}$，干净预测 $\hat{\mathbf{x}}_0$、噪声 $\hat{\boldsymbol\epsilon}$、得分 $\nabla \log p_t$ 与边缘速度 $\mathbf{u}_t = \dot\alpha_t \hat{\mathbf{x}}_0 + \dot\sigma_t \hat{\boldsymbol\epsilon}$ 彼此是仿射再参数化的等价形式。
- **反向时间积分：** 一个数值 ODE 或 SDE 求解器，把 $\mathbf{u}_t(\mathbf{x})$ 从 $\mathbf{x}_1 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ 积分到 $\mathbf{x}_0$。
:::

::: {.col .fig}
![](../img/mdl-dyn-tweedie.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="跨文献的时间约定"}
[阅读扩散与流匹配论文]{.kicker}

扩散论文把干净数据放在 $t = 0$，而许多流匹配论文反转时间，把噪声放在 $t = 0$：

::: {.cols .vc}
::: {.col}
- **我们的一致约定（扩散标准）：** 干净数据位于 $t = 0$（$\mathbf{x}_0$），纯噪声位于 $t = 1$（$\mathbf{x}_1 = \boldsymbol\epsilon$），生成从 $t = 1$ 积分到 $t = 0$。
- **转换流匹配论文：** 把它们的时刻 $t_{\textrm{FM}}$ 换成 $1 - t$，把它们的初始噪声 $\mathbf{x}_0^{\textrm{FM}}$ 映射为 $\boldsymbol\epsilon$，把目标数据 $\mathbf{x}_1^{\textrm{FM}}$ 映射为 $\mathbf{x}_0$，并把每个速度向量取反（$\mathbf{v}_t^{\textrm{FM}} = -\mathbf{u}_{1-t}$）。
- **基于对数信噪比的合理性检查：** 始终验证某篇论文的时间 $t = 0.8$ 对应的是高 SNR（$\lambda > 0$，多为数据）还是低 SNR（$\lambda < 0$，多为噪声）。
:::

::: {.col .fig}
![](../img/mdl-dyn-time-conventions.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="第 §{num:chap_diffusion} 章的具体运行基准"}
[经验锚定]{.kicker}

每一个理论主张与架构选择，都在一些拥有精确参考或校准特征指标的受控基准上得到检验：

::: {.cols .vc}
::: {.col}
- **二维三模式高斯混合（§{sec_diffusion-denoising}–§{num:sec_diffusion-integration}, §{sec_diffusion-design-space}, §{sec_diffusion-few-step}）：** 权重 $(0.5, 0.3, 0.2)$ 与宽度 $s = 0.5$，其中精确密度、得分、后验均值、速度与熵（约 $2.5$ 奈特）有闭式解。
- **Fashion-MNIST 像素与潜变量（§{sec_diffusion-images}–§{num:sec_diffusion-few-step}）：** $[-1, 1]$ 中的 $28 \times 28$ 图像与 $7 \times 7 \times 4$ 的 VAE 潜变量，以 Fréchet 距离（FD）作为有限样本真实对真实的参考下界进行评估。
- **离散词元序列（§{sec_diffusion-discrete}）：** 量化后的 $32 \times 32$ 网格对，以及被词元掩码 $[\textrm{M}]$ 破坏的 784 词元二值服装序列。
:::

::: {.col .fig}
![](../img/mdl-diffusion-score-field.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="第 §{num:chap_diffusion} 章路线图：从得分匹配到词元"}
[学习指南]{.kicker}

::: {.cols .vc}
::: {.col}
- **§§{sec_diffusion-denoising}–§{num:sec_diffusion-integration} 核心理论：** 去噪得分匹配、Tweedie 公式、高斯路径（$\lambda_t$），以及反向 ODE/SDE 传输（训练出的 MLP 与精确二维 oracle 权重的误差在 $0.004$ 以内）。
- **§§{sec_diffusion-images}–§{num:sec_diffusion-design-space} 图像、快速求解器与设计空间：** U-Net + CFG（类别一致率约 $90\%$）、20-NFE 的 Heun 与多步求解器、连续 ELBO（$w(\lambda) \equiv 1$）与 EDM 预条件。
- **§§{sec_diffusion-latent}–§{num:sec_diffusion-discrete} 潜变量、少步与离散词元：** KL 自动编码器 + `adaLN-Zero` DiT（FLOPs 减少 $>10\times$）、两次流映射蒸馏（$2$ 跳即可匹配 $15$ 步 Euler）、以及吸收式掩码扩散（$0.17$ bpp）。
:::

::: {.col .fig .big}
@fig:ch17-diff-roadmap
:::
:::
:::
