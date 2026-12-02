# 延伸阅读
:label:`sec_optimization-further-reading`

本节收录奠基教科书、综述论文与延伸本章方法的研究。正文所引收敛率的数学证明见 :numref:`chap_mdl-optimization`（附加理论参考见 :numref:`sec_mdl-optimization-further-reading`），自动化超参数优化见 :numref:`chap_hyperopt`，分布式多设备训练系统见 :numref:`chap_performance`。

## 奠基教科书、综述与从业者手册

* **凸优化与数值优化：** :citet:`Boyd.Vandenberghe.2004`（*[凸优化](https://web.stanford.edu/~boyd/cvxbook/)*）是条件数、梯度下降、牛顿法（:numref:`sec_gd`）与一般范数下最速下降（:numref:`sec_muon`）的标准参考。:citet:`Nocedal.Wright.2006`（*数值优化*）全面论述牛顿法、拟牛顿法、线搜索与信赖域方法。
* **随机优化：** :citet:`Bottou.Curtis.Nocedal.2018`（*[大规模机器学习优化方法](https://arxiv.org/abs/1606.04838)*）综述随机梯度噪声球、步长衰减（:numref:`sec_sgd`）与方差缩减。
* **交互式指南与从业者手册：** Gabriel Goh 的 *[为什么动量真的有效](https://distill.pub/2017/momentum/)*（Distill，2017）提供临界阻尼与 $\sqrt{\kappa}$ 加速律（:numref:`sec_momentum`）的交互式可视化；Jeremy Bernstein 的 *[推导 Muon](https://jeremybernste.in/writing/deriving-muon)* 与 :citet:`Bernstein.Newhouse.2024` 在各类范数球上统一最速下降（:numref:`sec_muon`）；EleutherAI 的 *[最大更新参数化从业者指南](https://blog.eleuther.ai/mutransfer/)* 详细给出 $\mu\text{P}$ 坐标检查（:numref:`sec_scaling`）；Google Research 的 *[深度学习调参手册](https://github.com/google-research/tuning_playbook)* :cite:`Godbole.Dahl.Gilmer.ea.2023` 形式化 :numref:`sec_test_models` 与 :numref:`sec_practice` 通篇使用的科学超参数、干扰超参数与固定超参数之别。

## 损失面

### 高维损失景观的可视化与模态连通性
:label:`subsec_optimization-fr-connected-minima`

神经网络损失面的低维截面若不逐滤波器归一化扰动方向以消除正齐次尺度不变性（$c\,\mathbf{W}_1$ 与 $c^{-1}\mathbf{W}_2$ 计算同一个 ReLU 网络），可能误导。使用滤波器归一化切片，:citet:`Li.Xu.Taylor.ea.2018` 证明残差连接（:numref:`sec_resnet`）把参差、非凸的面变成平滑盆地。

两个独立训练网络之间的线性插值会跨越高损失壁垒，而 :citet:`Garipov.Izmailov.Podoprikhin.ea.2018` 与 :citet:`Draxler.Veschgini.Salmhofer.ea.2018` 发现了**模态连通性**：单拐点的分段线性曲线沿训练与测试损失均匀低的路径连接独立极小值。:citet:`Entezari.Sedghi.Saukh.ea.2022` 与 :citet:`Ainsworth.Hayase.Srinivasa.2023` 证明经置换对称性（:numref:`sec_gd`）对齐隐藏单元后，宽网络间的线性壁垒几乎消失。

### 平坦极小值与尖锐度感知最小化（SAM）
:label:`subsec_optimization-fr-flat-minima`

受"更平坦的极小值泛化更好"假设驱动，**尖锐度感知最小化（SAM）** :cite:`Foret.Kleiner.Mobahi.ea.2021` 在当前权重周围 $\ell_2$ 球内最小化最坏情况损失——先取一步梯度上升扰动，再评估下降梯度（每次更新梯度代价 $2\times$）。但注意，原始 Hessian 尖锐度对逐层重参数化并非不变 :cite:`Dinh.Pascanu.Bengio.ea.2017`。

## 经典二阶方法与方差缩减方法

### 拟牛顿法、线搜索与信赖域方法
:label:`subsec_optimization-fr-quasi-newton`

**拟牛顿法**只用一阶梯度从相继割线对 $(\mathbf{x}_{t+1} - \mathbf{x}_t, \mathbf{g}_{t+1} - \mathbf{g}_t)$ 近似逆 Hessian $\mathbf{H}^{-1}$。有限记忆 BFGS（**L-BFGS**，:citet:`Liu.Nocedal.1989`）以 $O(md)$ 内存存最近 $m$ 对，是确定性光滑问题（:numref:`subsec_mdl-quasi-newton`）的首选，但对小批量梯度差异敏感。**线搜索**（经 Armijo 充分下降检查动态选 $\eta_t$）与**信赖域方法**（:numref:`subsec_mdl-trust-region`；Muon 的信赖域分析见 :citet:`Kovalev.2025`）同样在确定性优化中表现出色。

### 无 Hessian 与无鞍点牛顿法
:label:`subsec_optimization-fr-hessian-free`

为在不构造 $d \times d$ Hessian 的情况下把二阶方法用于深度网络，**无 Hessian 优化** :cite:`Martens.2010` 用 Hessian--向量积（:numref:`subsec_mdl-hvp`）在正半定 Gauss--Newton 矩阵上经共轭梯度近似求解 $\mathbf{H}\mathbf{d} = -\mathbf{g}$，而**无鞍点牛顿法** :cite:`Dauphin.Pascanu.Gulcehre.ea.2014` 在低维 Krylov 空间上用 $|\mathbf{H}|^{-1}$ 预条件，使负曲率方向排斥而非吸引迭代。

### 随机收敛速率与方差缩减

对一般凸目标，小批量 SGD 达到 minimax 最优的 $O(1/\sqrt{T})$ 速率 :cite:`Nemirovski.Yudin.1983`（:numref:`subsec_mdl-fixed-budget-rates`）；在非凸光滑目标上保证 $\min_{t \le T} \mathbb{E}[\|\nabla f(\mathbf{x}_t)\|^2] = O(1/\sqrt{T})$ :cite:`Ghadimi.Lan.2013`（:numref:`subsec_mdl-nonconvex-sgd`）。Polyak–Ruppert 迭代平均 :cite:`Polyak.Juditsky.1992` 达到最优渐近协方差（:numref:`subsec_practice-weight-averaging`）。在有限数据集上，**SVRG** :cite:`Johnson.Zhang.2013`（:numref:`sec_mdl-variance-reduction`）经周期性全数据集控制变量消除驻留噪声球，尽管数据增强与快速漂移的特征限制了它在深度学习中的效果。

## 矩阵级与结构性优化器

* **自然梯度、K-FAC 与 SOAP：** **自然梯度** :cite:`Amari.1998` 以逆 Fisher 信息矩阵预条件更新，在输出分布空间中度量步长。**K-FAC** :cite:`Martens.Grosse.2015` 把逐层 Fisher 块近似为输入协方差与输出梯度协方差的 Kronecker 积（:numref:`subsec_mdl-preconditioning-ladder`），而 **SOAP** :cite:`Vyas.Morwani.Zhao.ea.2024` 在 Shampoo 左右预条件子的特征基中运行 Adam :cite:`Gupta.Koren.Singer.2018`。
* **理解与缩放 Muon：** :citet:`Wang.Zhang.Li.ea.2025` 把 Muon 相对 AdamW 的加速追溯到尾部特征上的关联记忆投影（注意力值/输出与 MLP 矩阵），呼应 Adam 相对 SGD 在稀有 token 上的优势 :cite:`Kunstner.Chen.Lavington.ea.2023,Kunstner.Yadav.Milligan.ea.2024`；而 :citet:`Shah.Polloreno.Stratos.ea.2025` 发现 Muon 在比 AdamW 更大的批量下仍保持数据高效。**Scion** :cite:`Pethick.Xie.Antonakopoulos.ea.2025` 把算子范数最速下降扩展到每一层（含嵌入与读出头），不回退到 AdamW。
* **高效与分布式正交化：** **Polar Express** :cite:`Amsel.Persson.Musco.ea.2026` 与 :citet:`Cesista.You.Jordan.2025` 优化每步 Newton–Schulz 多项式系数（:numref:`fig_opt_ns_maps`），:citet:`Kim.Oh.2026` 分析不精确 $q$ 步正交化下的收敛，而 **Dion** :cite:`Ahn.Xu.Abreu.ea.2025` 对低秩动量近似正交化以减少分片训练中的跨设备通信。

## 调度、平均与大规模基准

* **热重启、无调度优化与模型汤：** 余弦退火最初以周期性热重启引入（**SGDR**，:citet:`Loshchilov.Hutter.2016`），支持跨周期平均预测的**快照集成** :cite:`Huang.Li.Pleiss.ea.2017`；**模型汤** :cite:`Wortsman.Ilharco.Gadre.ea.2022` 则平均从同一初始化微调的模型权重。**无调度 SGD 与 AdamW** :cite:`Defazio.Yang.Mehta.ea.2024` 消除预定地平线调度 $T$，在活迭代与滚动迭代平均的插值处评估梯度。
* **批量爬升与缩放律：** :citet:`Malladi.Lyu.Panigrahi.ea.2022` 随批量增长导出 Adam 矩 $(\beta_1, \beta_2, \epsilon)$ 的完整 SDE 缩放律；:citet:`Zhang.Morwani.Vyas.ea.2024` 与 :citet:`Merrill.Arora.Groeneveld.ea.2025` 证明临界批量大小主要随已处理 token 数（而非模型规模）增长；:citet:`Dey.Gosal.Chen.ea.2023`、:citet:`Bi.Chen.Chen.ea.2024` 与 :citet:`Meta.2025` 记录了生产级语言模型跨规模的超参数迁移。
* **优化器基准与协议：** 新优化器的表观增益（如 LARS/LAMB :cite:`You.Gitman.Ginsburg.2017` 或 NorMuon :cite:`Li.Liu.Liang.ea.2026`）一旦基线干扰超参数以同等精力调优后往往缩水甚至消失 :cite:`Nado.Gilmer.Shallue.ea.2021,Schmidt.Schneider.Hennig.2021,Wen.Hall.Ma.ea.2025`。**AlgoPerf** :cite:`Dahl.Schneider.Nado.ea.2023,Kasimbeg.Schneider.Eschenhagen.ea.2025` 等标准化基准、语言模型基准套件 :cite:`Semenov.Pagliardini.Jaggi.2025` 与 **NanoGPT 竞速**优化赛道 :cite:`Jordan.2024,Jordan.2026` 强制显式调优预算与统计显著性阈值。最后，公开的 **OPT-175B 训练日志** :cite:`zhang2022opt` 提供大规模训练中途中损失尖峰、检查点回退与硬件恢复的逐日无过滤记录。

[Discussions](https://d2l.discourse.group/t/36851)
