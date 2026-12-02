# 延伸阅读
:label:`sec_gan-further-reading`

本节将本章的核心概念（密度比估计、散度形式、相对论目标、梯度惩罚以及对抗式后训练）与更广泛的文献和开源实现联系起来。

## 推荐的入门文献与代码库

1. **局部收敛与梯度惩罚：** :citet:`Mescheder.Geiger.Nowozin.2018` 证明了 :numref:`sec_gan_convergence` 中引用的局部收敛定理，表明零中心梯度惩罚（$R_1$ 与 $R_2$）能在平衡点附近稳定交替梯度更新，而权重裁剪和单中心惩罚（WGAN-GP）在此处会失效。他们的 [GAN 稳定性代码库](https://github.com/LMescheder/GAN_stability) 包含 Dirac-GAN 与 $R_1$/$R_2$ 正则化器的实现。
2. **现代化的 GAN 基线（R3GAN）：** :citet:`Huang.Gokaslan.Kuleshov.ea.2024` 将相对论配对损失与 $R_1 + R_2$ 惩罚及现代卷积模块结合，表明一个正则化良好的目标函数可以省去早期 GAN 中的许多特设架构稳定技巧（[R3GAN 官方代码库](https://github.com/brownvc/R3GAN)）。
3. **评估指标（精确率、召回率、FID、KID）：** :citet:`Kynkaanniemi.Karras.Laine.ea.2019` 提出了 :numref:`subsec_gan_precision_recall` 中的 $k$ 近邻精确率与召回率指标，将样本保真度与模式覆盖区分开来。[StyleGAN3 代码库](https://github.com/NVlabs/stylegan3) :cite:`Karras.Aittala.Laine.ea.2021` 提供了完整规模的 FID、KID、精确率与召回率的参考实现。
4. **对抗式扩散蒸馏：** DMD2 :cite:`Yin.Gharbi.Park.ea.2024` 将分布匹配的分数蒸馏与一个针对真实图像训练的判别器相结合，使单步学生生成器的表现超过其多步扩散教师。
5. **交互式可视化与历史综述：** [NIPS 2016 教程](https://arxiv.org/abs/1701.00160) :cite:`Goodfellow.2016` 和 [ganhacks 清单](https://github.com/soumith/ganhacks) 记录了早期的 GAN 训练经验法则，而 [GAN Lab](https://poloclub.github.io/ganlab/) :cite:`Kahng.Thorat.Chau.ea.2018` 则在浏览器中可视化二维生成器与判别器的动态过程。在大规模基准测试中，:citet:`Lucic.Kurach.Michalski.ea.2018` 证明许多对抗目标（:numref:`sec_gan_objectives`）在相等的超参数调优预算下能达到相当的 FID。

## 目标函数与极小极大动力学

- **最小二乘 GAN（LSGAN）的编码方案：** :numref:`sec_gan_objectives` 中已看到，0–1 最小二乘判别器计算的正是 $\tfrac14 \chi^2(p \,\|\, m)$。:citet:`Mao.Li.Xie.ea.2017` 分析了一般的目标标签 $b$（真实）、$a$（伪造）与 $c$（生成器目标），表明在最优评判器处生成器目标约化为 $\tfrac14 (a + b - 2c)^2 + \tfrac14 (b - a)^2 \chi^2(p \,\|\, m)$——对任意 $b \neq a$，它都是同一个 $\chi^2$ 散度的正倍数。
- **$f$-GAN 的输出激活：** 为确保评判器输出 $t$ 落在凸共轭 $f^*(t)$ 有限的定义域内（:numref:`sec_gan_objectives`），:citet:`Nowozin.Cseke.Tomioka.2016` 对原始网络输出 $v$ 施加随散度而异的输出激活 $t(v)$：前向 KL 用恒等映射，反向 KL 用 $-e^{-v}$（此时 $t < 0$），Jensen–Shannon 用 $\log 2 - \mathrm{softplus}(-v)$（此时 $t < \log 2$）。
- **一般的相对论散度：** :citet:`Jolicoeur-Martineau.2020` 证明，相对论配对目标（:numref:`sec_gan_relativistic`）经校准后的最优值对任意满足 $\ell(0) = 0$、$\ell'(0) \neq 0$ 且 $\sup_{t > 0} \ell(t) > 0$ 的凹支付函数 $\ell$ 都定义了一个合法的散度。
- **双线性极小极大问题的优化算法：** 对于双线性问题 $\min_\theta \max_\psi \theta\psi$，步长为 $h$ 的同步梯度下降每一步都会将到原点的距离放大 $\sqrt{1 + h^2}$ 倍。*extragradient* 方法 :cite:`Korpelevich.1976` 在一个前瞻试探点处计算梯度，当 $0 < h < 1$ 时将距离收缩为 $\sqrt{1 - h^2 + h^4} < 1$。*乐观梯度下降* :cite:`Daskalakis.Ilyas.Syrgkanis.ea.2018` 用上一步的梯度近似前瞻，负动量 :cite:`Gidel.Askari-Hemmat.Pezeshki.ea.2019` 则稳定交替更新。这些方法修改的是优化器，而大规模图像 GAN 则通过 $R_1$/$R_2$ 梯度惩罚修改目标函数（:numref:`sec_gan_convergence`）。

## 固定散度与可学习散度

能否在没有评判器网络的情况下，直接针对一个固定的双样本距离训练生成器？生成矩匹配网络（Generative Moment Matching Networks）:cite:`Li.Swersky.Zemel.2015` 最小化固定核的 MMD（:numref:`sec_gan_objectives`）；隐式最大似然估计（IMLE）:cite:`Li.Malik.2018` 将每个真实样本匹配到距离其最近的生成样本，以防模式丢失；切片 Wasserstein 生成器 :cite:`Deshpande.Zhang.Schwing.2018` 则对随机投影上的 1D 最优传输距离取平均。然而在自然图像上，固定的像素空间核与随机投影难以捕捉感知层面的差异，这促成了 MMD-GAN :cite:`Li.Chang.Cheng.ea.2017,Binkowski.Sutherland.Arbel.ea.2018` 中的对抗式核学习。

## 架构、特征空间与数据效率

- **架构演进（2015–2021）：** 从 DCGAN :cite:`Radford.Metz.Chintala.2015` 到 R3GAN :cite:`Huang.Gokaslan.Kuleshov.ea.2024`，架构上的进展主要解决训练稳定性与高分辨率合成：渐进增长 :cite:`Karras.Aila.Laine.ea.2017`、SAGAN 与 BigGAN 中的谱归一化和自注意力 :cite:`Miyato.Kataoka.Koyama.ea.2018,Zhang.Goodfellow.Metaxas.ea.2019,Brock.Donahue.Simonyan.2019`，以及 StyleGAN 的隐变量映射网络、风格调制/解调制和无混叠重采样 :cite:`Karras.Laine.Aila.2019,Karras.Laine.Aittala.ea.2020,Karras.Aittala.Laine.ea.2021`。
- **特征空间与度量陷阱：** :citet:`Kynkaanniemi.Karras.Aittala.ea.2023` 表明，Inception-v3 特征深受 ImageNet 类别边界的影响，而自监督的 DINOv2 特征与人类感知判断更为一致 :cite:`Stein.Cresswell.Hosseinzadeh.ea.2023,Karras.Aittala.Kynkaanniemi.ea.2024`。此外，带混叠的图像缩放会扭曲 FID :cite:`Parmar.Zhang.Zhu.2022`，且有限样本的 FID 偏差以 $O(1/n)$ 的速度增长，其斜率随模型而异 :cite:`Chong.Forsyth.2020`。
- **评判器中的预训练特征：** Projected GAN :cite:`Sauer.Chitta.Muller.ea.2021` 与 StyleGAN-T :cite:`Sauer.Karras.Laine.ea.2023` 在冻结的预训练视觉主干之上施加轻量判别器头，从而加速收敛；这样做时，评估应始终使用独立的特征提取器。
- **摊销梯度惩罚：** 由于 $R_1$ 与 $R_2$ 需要穿过评判器进行二阶反向传播，StyleGAN2 每 16 个小批量才计算一次惩罚（*惰性正则化*，:citet:`Karras.Laine.Aittala.ea.2020`）；而大规模视频扩散后训练则在小的高斯输入扰动下用有限差分近似 $R_1$ :cite:`Lin.Xia.Ren.ea.2025`。
- **无泄漏的数据增广：** 在小数据集上，判别器会迅速记住训练图像（:numref:`sec_dcgan`）。自适应判别器增广（ADA）:cite:`Karras.Aittala.Hellsten.ea.2020` 与 DiffAugment :cite:`Zhao.Liu.Lin.ea.2020` 在梯度路径内对真实图像和生成图像施加可逆的、*无泄漏*的变换，在不破坏目标分布的前提下防止判别器过拟合。

## 条件化、转换与现代混合系统

- **特征调制层：** :numref:`sec_gan_conditional` 中按通道的仿射调制 $a(c) \odot h + b(c)$ 以多种形式出现：条件批量归一化 :cite:`De-Vries.Strub.Mary.ea.2017`、FiLM :cite:`Perez.Strub.De-Vries.ea.2018`、用于风格迁移的自适应实例归一化（AdaIN）:cite:`Huang.Belongie.2017`，以及用于语义图像合成的空间可变 SPADE :cite:`Park.Liu.Wang.ea.2019`。
- **成对与非成对的图像到图像转换：** Pix2pix :cite:`Isola.Zhu.Zhou.ea.2017` 将 U-Net 生成器与块级判别器（PatchGAN）配对，以锐化 $L_1$ 重建。CycleGAN :cite:`Zhu.Park.Isola.ea.2017` 通过强制循环一致性（$F(G(x)) \approx x$）把转换扩展到非成对域；不过当两个域的熵不同时，循环一致的映射可能把源信息藏进高频的隐写扰动中 :cite:`Chu.Zhmoginov.Sandler.2017`。
- **分词器、少步蒸馏与声码器：** 在视觉分词器（VQGAN、ViTok）中，对抗式解码器损失以逐像素 PSNR 换取感知重建质量 :cite:`Esser.Rombach.Ommer.2021,Hansen-Estruch.Yan.Chung.ea.2025,Hansen-Estruch.Chen.Ramanujan.ea.2026`。在扩散蒸馏方面，LADD :cite:`Sauer.Boesel.Dockhorn.ea.2024`（用于 FLUX.1-schnell，:citet:`BlackForestLabs.2024`）与 SDXL-Lightning :cite:`Lin.Wang.Yang.2024` 直接在潜空间或块空间中应用判别器，而 MeanFlow :cite:`Geng.Deng.Bai.ea.2025` 与连续时间一致性模型 :cite:`Lu.Song.2025` 则探索无需评判器的少步回归目标。在语音合成中，RAF :cite:`Lee.Choi.2026` 用 :numref:`sec_gan_relativistic` 的相对论配对目标升级了 BigVGAN :cite:`Lee.Ping.Ginsburg.ea.2023`。
- **似然模型作为隐式评判器（DDO）：** 直接判别优化 :cite:`Zheng.Chen.Chen.ea.2025` 将评判器本身参数化为对数似然比 $D_\theta(x) = \beta \log(q_\theta(x) / q_{\textrm{ref}}(x))$，据此针对冻结的参考副本 $q_{\textrm{ref}}$ 微调似然模型或扩散模型 $q_\theta$，从而省去单独的判别器网络（练习 :exref:`ex_adversarial-losses-ddo-plays-log-loss`）。

[Discussions](https://d2l.discourse.group/t/36874)
