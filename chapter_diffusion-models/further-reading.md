# 延伸阅读
:label:`sec_diffusion-further-reading`

本节收录本章方法延伸出的专著、教程、参考实现与原始文献。

## 专著、课程与代码

- [*The Principles of Diffusion Models*](https://arxiv.org/abs/2510.21890) :cite:`Lai.Song.Kim.ea.2025` 沿着变分、基于得分与基于流的路线推导扩散模型，并说明各路线在何处相遇。
- MIT 6.S184 课程的 [笔记、讲义与实验](https://diffusion.csail.mit.edu/) :cite:`Holderrieth.Erives.2025` 介绍了流匹配、潜扩散 Transformer 与离散扩散。
- [*Diffusion Meets Flow Matching*](https://diffusionflow.github.io/) :cite:`Gao.Hoogeboom.Heek.ea.2024` 用交互式图形说明 DDIM 与欧拉流匹配采样器在调度重新缩放下等价。
- [*The Flow Matching Guide and Code*](https://arxiv.org/abs/2412.06264) :cite:`Lipman.Havasi.Holderrieth.ea.2024` 及其 [库](https://github.com/facebookresearch/flow_matching) 提供了 :numref:`sec_diffusion-gaussian-paths` 的完整证明与参考代码。
- [*Step-by-Step Diffusion*](https://arxiv.org/abs/2406.08929) :cite:`Nakkiran.Bradley.Zhou.ea.2025` 从初等概率出发推导确定性与随机采样器 (:numref:`sec_diffusion-integration` 与 :numref:`sec_diffusion-samplers`)，而无需随机微积分。
- Sander Dieleman's [博客](https://sander.ai/) 考察了频率空间的去噪 :cite:`Dieleman.2024`，潜变量表示 :cite:`Dieleman.2025`，流映射 :cite:`Dieleman.2026`，以及用于语言的连续扩散与离散扩散 :cite:`Dieleman.2026b`。
- 参考实现包括 [官方 DDPM 仓库](https://github.com/hojonathanho/diffusion) :cite:`ho2020denoising`，[Score SDE 仓库](https://github.com/yang-song/score_sde_pytorch) :cite:`song2021score`，以及 [MDLM 仓库](https://github.com/kuleshov-group/mdlm) :cite:`Sahoo.Arriola.Schiff.ea.2024`。
- [*Deep Generative Models* course](https://kuleshov-group.github.io/dgm-website/) :cite:`Kuleshov.2023`，Yang Song 的 [score-based 教程](https://yang-song.net/blog/2021/score/) :cite:`Song.2021`，Lilian Weng 的 [*What Are Diffusion Models?*](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/) :cite:`Weng.2021`，以及 :citet:`Luo.2022` 提供了对得分匹配与变分扩散的易懂评述。

五篇基础性论文尤其关键。:citet:`Karras.Aittala.Aila.ea.2022`（EDM）分离了采样器、先验条件化与噪声调度；:citet:`Esser.Kulal.Blattmann.ea.2024`（Stable Diffusion 3）把流匹配与多模态扩散 Transformer 结合起来；:citet:`Lu.Zhou.Bao.ea.2025`（DPM-Solver++）在引导下分析了高阶求解器；:citet:`Lu.Song.2025`（sCM）在规模上稳定了连续时间的一致性模型；而 :citet:`Sahoo.Arriola.Schiff.ea.2024`（MDLM）给出了掩码离散扩散的简洁表述。与此相邻的话题出现在 :numref:`sec_gan-further-reading`（对抗与分布匹配蒸馏、FID 评估）与 :numref:`sec_mdl-dynamics-further-reading`（指数积分器、得分误差界与 Schrödinger 桥）。

## 能量模型与得分匹配

**训练能量模型.** :citet:`Song.Kingma.2021` 调查了未归一化密度上的最大似然训练。对比散度初始化了短的 MCMC 链在数据 :cite:`Hinton.2002` 处，从而防止模式分离（:numref:`sec_diffusion-denoising`）；而持续性对比散度在每次参数更新后保持链状态 :cite:`Tieleman.2008,Du.Mordatch.2019`。

**噪声对比估计.** 与其通过微分消除正规化因子，:citet:`Gutmann.Hyvarinen.2012` 把它当作可学习参数，并通过逻辑回归对已知噪声分布训练模型。

**得分匹配的局限.** :citet:`Wenliang.Kanagawa.2020` 分析了 Fisher 散度对低密度谷（:numref:`sec_diffusion-denoising`）的盲目性，而 :citet:`Koehler.Heckett.Risteski.2022` 用等周常数界定了得分匹配的统计效率。

**噪声阶梯启发式.** :citet:`Song.Ermon.2020` 给出了四条几何噪声阶梯的实用规则 (:numref:`sec_diffusion-gaussian-paths`): 把最大噪声尺度设为最大成对训练距离，选择相邻水平足够接近以使高概率壳重叠 (Exercise :exref:`ex_gaussian-paths-ladder-spacing` of :numref:`sec_diffusion-gaussian-paths`)，调优 Langevin 步长，并对权重应用指数移动平均。

**经验贝叶斯.** Tweedie 公式源于经验贝叶斯估计 :cite:`Robbins.1956`，而 :citet:`Efron.2011` 推广了它用于高维估计中的选择偏差校正。

## 图像网络与引导

**大规模 U-Net 架构.** :citet:`Dhariwal.Nichol.2021`（ADM）在 DDPM U-Net 上增加了多分辨率注意力、残差重采样与自适应组归一化。:citet:`Karras.Aittala.Lehtinen.ea.2024`（EDM2）重新设计了 U-Net，以保留激活与权重的幅度，并引入了周期检查点上的事后 EMA 重建。

**无饱和的引导.** 大规模的引导尺度可能使像素强度饱和 (Exercise :exref:`ex_image-diffusion-thresholding` of :numref:`sec_diffusion-images`)。:citet:`Sadat.Hilliges.Weber.2025` 把引导更新分解为与条件预测平行与正交的分量，并抑制平行分量以防饱和。

**空间条件.** ControlNet :cite:`Zhang.Rao.Agrawala.2023` 利用可训练的编码器副本（通过零初始化层连接）对预训练的文本到图像模型施加空间映射（边缘、深度、姿态）的条件。

## 评估、记忆化与泛化

**提示对齐.** 因为 Fréchet 距离衡量的是分布相似性而非提示遵循，CLIPScore :cite:`Hessel.Holtzman.Forbes.ea.2021` 在联合嵌入中衡量图像与文本的相似性，而 GenEval :cite:`Ghosh.Hajishirzi.Schmidt.2023` 用目标检测器验证物体数量、位置与属性。

**记忆化.** :citet:`Carlini.Hayes.Nasr.ea.2023` 从大规模文本到图像模型中提取训练图像的近似重复，而 :citet:`Biroli.Bonnaire.deBortoli.ea.2024` 在反向过程中识别出对应类别承诺（speciation）与训练点记忆（collapse）的不同动力学状态。

**去噪器的泛化.** 尽管去噪目标的精确经验最小解会记忆有限的训练集，:citet:`Bertrand.Gagneux.Massias.ea.2025` 表明仅靠目标噪声无法解释泛化。在不相交子集上训练的去噪器会学到几乎相同的得分场 :cite:`Kadkhodaie.Guth.Simoncelli.ea.2024`，这在很大程度上受卷积局部性与等变性 :cite:`Kamb.Ganguli.2025` 支配；另见 :citet:`Massias.Bertrand.2026` 的综述。

## 采样器、编辑与逆问题

**引导采样求解器.** 大规模的引导尺度会使高阶噪声预测求解器不稳定 (Exercise :exref:`ex_samplers-dpm-solver` of :numref:`sec_diffusion-samplers`)。DPM-Solver++ :cite:`Lu.Zhou.Bao.ea.2025` 改为用干净图像估计来参数化多步更新，而 UniPC :cite:`Zhao.Bai.Rao.ea.2023` 增加了一个零开销的校正步骤。

**ODE 求解器中的随机性.** :citet:`Karras.Aittala.Aila.ea.2022` 在每次 Heun 步骤前注入少量噪声，而 Restart 采样 :cite:`Xu.Deng.Cheng.ea.2023` 在确定性 ODE 积分与更大的前向噪声跳跃之间交替，以收紧累积的离散化误差。

**精确反演.** 由于 DDIM 反演 (:numref:`sec_diffusion-samplers`) 在分类器自由引导下累积离散化误差，null-text 反演 :cite:`Mokady.Hertz.Aberman.ea.2023` 围绕无引导轨迹优化无条件嵌入，而 EDICT :cite:`Wallace.Gokul.Naik.2023` 使用耦合仿射变换实现精确可逆。

**无需重新训练的逆问题.** 对于去模糊或超分辨率等线性逆问题，Diffusion Posterior Sampling (DPS) :cite:`Chung.Kim.Mccann.ea.2023` 在后验均值 $\hat{\mathbf{x}}_0(\mathbf{x}_t)$ 处近似测量似然梯度，而 DDRM :cite:`Kawar.Elad.Ermon.ea.2022` 在测量算子谱域中运行。

## 调度、加权与似然

**学习的逆方差.** 伴随余弦调度 (:numref:`sec_diffusion-gaussian-paths`), :citet:`Nichol.Dhariwal.2021` 把反向方差参数化为在变分下界上训练得到的 $\tilde\beta_k$ 与 $\beta_k$ 之间的学习插值。

**Min-SNR 加权.** :citet:`Hang.Gu.Li.ea.2023` 用 $\min(\mathrm{SNR}_t, \gamma)$ 给干净图像平方误差加权（等价地，用 $\min(1, \gamma e^{-\lambda})$ 给噪声误差加权），以防止低噪声步骤主导梯度更新。

**似然优化.** 变分扩散模型 (VDM) :cite:`Kingma.Salimans.Poole.ea.2021` 优化噪声调度以最小化 ELBO 估计器的方差；:citet:`Song.Durkan.Murray.ea.2021` 推导出连续时间得分匹配的似然加权调度；而 :citet:`Zheng.Lu.Chen.ea.2023` 改进了概率流 ODE 的精确似然训练与评估。

## 潜变量、文本与视频

**文本条件.** 大文本到图像模型通过交叉注意力 (:numref:`sec_diffusion-latent`) 或联合图像文本自注意力 :cite:`Esser.Kulal.Blattmann.ea.2024` 作用于冻结的 CLIP :cite:`radford2021learning` 或 T5 :cite:`raffel2020exploring` 文本编码器；:citet:`saharia2022photorealistic` 表明，缩放文本编码器比缩放 U-Net 更能提升提示对齐。

**表示对齐与自动编码器.** REPA :cite:`Yu.Kwak.Jang.ea.2025` 加速潜 DiT 的训练，方法是让中间隐藏状态与预训练视觉编码器对齐。Deep Compression Autoencoders（DC-AE）:cite:`Chen.Cai.Chen.ea.2025` 在空采样上实现了 $8\times$ 以上的下采样，而表示自动编码器 :cite:`Zheng.Ma.Tong.ea.2026` 将冻结的语义编码器（如 DINO）与学习解码器配对。

**视频生成.** 视频扩散模型应用 3D 时空自编码器，并在空间与时间上使用因式分解或联合注意力 :cite:`Ho.Salimans.Gritsenko.ea.2022,Blattmann.Dockhorn.Kulal.ea.2023,Polyak.Zohar.Brown.ea.2024`。

## 少步生成

**渐进与引导蒸馏.** Progressive distillation :cite:`Salimans.Ho.2022` 迭代地减半教师的步数，并为低 SNR 下的数值稳定引入了 $\mathbf{v}$-预测。:citet:`Meng.Rombach.Gao.ea.2023` 把分类器自由引导蒸馏为一个以引导尺度 $\gamma$ 为条件的单步过程。

**一致性与流映射的规模.** 改进的一致性训练（iCT）:cite:`Song.Dhariwal.2024` 在离散时间中移除教师，而 sCM :cite:`Lu.Song.2025` 使用三角路径与切线归一化，在 ImageNet 规模上稳定连续时间的一致性训练。改进的 MeanFlow :cite:`Geng.Lu.Wu.ea.2026` 直接对瞬时速度进行回归，而 :citet:`Boffi.Albergo.VandenEijnden.2025` 分析了欧拉、拉格朗日与组合流映射恒等式的自蒸馏。

## 离散扩散

**替代核与重新掩码.** 离散流匹配 :cite:`Gat.Remez.Shaul.ea.2024` 通过单纯形上的概率路径来形式化离散生成。均匀腐蚀核允许在任意步骤修订 token，而 :citet:`Sahoo.Deschenaux.Gokaslan.ea.2025` 把均匀离散扩散与阈值化高斯扩散联系起来。ReMDM :cite:`Wang.Schiff.Sahoo.ea.2025` 把重新掩码引入吸收扩散，而 :citet:`Kim.Shah.Kontonis.ea.2025` 演示了置信度有序未掩码化在数独等推理任务上的强效果。

**扩散语言模型.** LLaDA :cite:`Nie.Zhu.You.ea.2025` 从头训练一个 8B 的掩码扩散语言模型，而 Dream :cite:`Ye.Xie.Zheng.ea.2025` 从自回归检查点初始化。Block diffusion :cite:`Arriola.Gokaslan.Chiu.ea.2025` 把块跨块的自回归生成与块内的并行扩散结合，而 Fast-dLLM :cite:`Wu.Zhang.Xue.ea.2026` 增加了 KV-cache 复用（:numref:`sec_kv-cache`）。:citet:`Zheng.Chen.Mao.ea.2025` 警告，32 位 Gumbel-max 采样人为降低了采样温度，这让报告的生成困惑度看起来更好，却以样本熵为代价。

## 后训练与视觉、文本之外的应用

**强化学习与偏好优化.** DDPO :cite:`Black.Janner.Du.ea.2024` 与 Flow-GRPO :cite:`Liu.Liu.Liang.ea.2025` 将策略梯度更新（:numref:`sec_rl_sequences`）应用于扩散与流匹配模型的随机逆转变。Diffusion-DPO :cite:`Wallace.Dang.Rafailov.ea.2024` 用扩散的 ELBO 替换难处理的模型对数似然，从而适配直接偏好优化。

**音频、机器人与蛋白质.** DiffWave :cite:`Kong.Ping.Huang.ea.2021` 将扩散应用于原始音频波形。扩散策略 :cite:`Chi.Feng.Du.ea.2023` 建模受视觉观察条件化的多模态机器人动作轨迹，避免直接 MSE 策略回归的模式平均失败。多模态蛋白模型 :cite:`Campbell.Yim.Barzilay.ea.2024` 联合扩散连续 3D 原子坐标与离散氨基酸序列。

[Discussions](https://d2l.discourse.group/t/36894)
