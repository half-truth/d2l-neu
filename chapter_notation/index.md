# 记号
:label:`chap_notation`

清晰、一致的记号能让人在一本横跨线性代数、微积分、概率论、优化与现代神经架构的书中，更容易把数学概念与代码联系起来。在本书全篇中，我们遵循统一的排版层级：小写斜体字母（$x$）表示标量，粗体小写字母（$\mathbf{x}$）表示向量，粗体大写字母（$\mathbf{X}$）表示矩阵，无衬线大写字母（$\mathsf{X}$）表示更高阶的张量，花体字母（$\mathcal{X}$）表示集合，大写斜体字母（$X$）表示随机变量。

在下面的参考列表中，不定冠词 *“一个”* 表示一种一般性的排版约定（例如，“$x$：一个标量”表示小写斜体字母通常代表标量），而定冠词 *“该”* 表示具有特定固定含义的符号，例如“$\mathbb{R}$：实数集”。

由于字母表是有限的，少数标准字母在不同子领域中会承载不止一种含义。在每种情况下，符号的语法形式和上下文都会消除歧义：例如，sigmoid 函数 $\sigma(\cdot)$ 接受带括号的参数，标准差 $\sigma_X$ 把随机变量作为下标，奇异值 $\sigma_i(\mathbf{X})$ 带索引并作用于矩阵，而扩散模型的噪声调度 $\sigma_t$ 由时间 $t$ 索引。我们在下文中会明确指出潜在的歧义。引入较多领域专用词汇的章节也会以专门的记号表开篇，包括优化（:numref:`tab_mdl-opt-notation`）、信息论（:numref:`tab_mdl-it-notation`）、动力学（:numref:`tab_mdl-dyn-notation`）、强化学习（:numref:`tab_rl_notation`）、生成对抗网络（:numref:`tab_gan_notation`）和扩散模型（:numref:`tab_diffusion-notation`）。本章的最后几节总结了若干高级主题的核心记号。



## 数值对象

* $x$：一个标量
* $\mathbf{x}$：一个向量（默认为列向量）
* $(x_1, \ldots, x_n)$：各分量为 $x_1, \ldots, x_n$ 的列向量以行内方式书写；矩阵的一行在正文中也按同样方式书写，如“行 $(0, 1, 2)$ 和 $(3, 4, 5)$”
* $\mathbf{X}$：一个矩阵
* $\mathsf{X}$：一个轴数多于二的张量
* $\mathbf{I}$：维数由上下文确定的单位矩阵（主对角线上为 $1$、其余处为 $0$ 的方阵）
* $\mathbf{0}$, $\mathbf{1}$：维数由上下文确定的全零向量和全一向量
* $x_i$：向量 $\mathbf{x}$ 的第 $i^\textrm{th}$ 个元素
* $x_{ij}$, $[\mathbf{X}]_{i,j}$：矩阵 $\mathbf{X}$ 中位于第 $i$ 行第 $j$ 列的元素



## 集合论

* $\mathcal{X}$：一个集合
* $\mathbb{R}$：实数集
* $\mathbb{R}^n$：$n$ 维实向量构成的集合
* $\mathbb{R}^{a\times b}$：$a$ 行 $b$ 列实矩阵构成的集合
* $|\mathcal{X}|$：集合 $\mathcal{X}$ 的基数（元素个数）
* $\mathcal{A}\cup\mathcal{B}$：集合 $\mathcal{A}$ 与 $\mathcal{B}$ 的并集
* $\mathcal{A}\cap\mathcal{B}$：集合 $\mathcal{A}$ 与 $\mathcal{B}$ 的交集
* $\mathcal{A}\setminus\mathcal{B}$：集合差（属于 $\mathcal{A}$ 但不属于 $\mathcal{B}$ 的元素）



## 函数与算子

* $f(\cdot)$：一个函数
* $\log(\cdot)$：自然对数（以 $e$ 为底）
* $\log_2(\cdot)$：以 $2$ 为底的对数
* $\exp(\cdot)$：指数函数
* $\sigma(\cdot)$：logistic sigmoid 函数，$\sigma(x) = 1/(1 + e^{-x})$
* $\mathrm{softmax}(\mathbf{o})$：各分量为 $\exp(o_i) / \sum_j \exp(o_j)$ 的 softmax 向量
* $\mathbf{1}(\cdot)$：指示函数，当其布尔参数为真时等于 $1$，否则等于 $0$（通过接受参数与全一向量 $\mathbf{1}$ 区分）
* $\operatorname{argmax}_x f(x)$, $\operatorname{argmin}_x f(x)$：使 $f(x)$ 取最大值或最小值的 $x$ 的值
* $\sum$：对一组元素求和
* $\prod$：对一组元素求积
* $O(\cdot)$：在常数因子意义下的渐近上界，如 $O(n^2)$ 次运算的代价
* $\propto$：成正比（两边相差一个与所关注变量无关的常数因子）
* $\stackrel{\textrm{def}}{=}$：按左边符号的定义而成立的相等



## 线性代数

* $(\cdot)^\top$：向量或矩阵的转置
* $\mathbf{X}^{-1}$：方阵 $\mathbf{X}$ 的逆
* $\mathbf{X}^{+}$：矩阵 $\mathbf{X}$ 的 Moore–Penrose 伪逆
* $\langle \mathbf{x}, \mathbf{y} \rangle$：向量 $\mathbf{x}$ 与 $\mathbf{y}$ 的内积（点积），也写作 $\mathbf{x}^\top \mathbf{y}$
* $\odot$：Hadamard 积（逐元素乘积）
* $[\cdot, \cdot]$：向量或矩阵的拼接
* $\|\cdot\|_p$：$\ell_p$ 向量范数
* $\|\cdot\|$：欧几里得（$\ell_2$）范数
* $\|\mathbf{X}\|_2$：矩阵 $\mathbf{X}$ 的谱范数（算子范数），等于其最大奇异值
* $\|\mathbf{X}\|_F$：矩阵 $\mathbf{X}$ 的 Frobenius 范数，等于其各元素的 $\ell_2$ 范数
* $\|\mathbf{X}\|_*$：矩阵 $\mathbf{X}$ 的核范数（迹范数），等于其各奇异值之和
* $\operatorname{diag}(\mathbf{x})$：以向量 $\mathbf{x}$ 的各分量为对角元的对角矩阵
* $\operatorname{rank}\mathbf{X}$, $\operatorname{tr}\mathbf{X}$, $\det\mathbf{X}$：矩阵 $\mathbf{X}$ 的秩、迹与行列式
* $\lambda_i$, $\lambda_{\max}(\mathbf{X})$：方阵的一个特征值，以及对称矩阵 $\mathbf{X}$ 的最大特征值
* $\sigma_i(\mathbf{X})$：矩阵 $\mathbf{X}$ 第 $i^\textrm{th}$ 大的奇异值（不要与 sigmoid 函数 $\sigma(\cdot)$ 混淆）
* $\kappa(\mathbf{X})$：矩阵 $\mathbf{X}$ 的条件数，等于其最大非零奇异值与最小非零奇异值之比
* $\rho(\mathbf{X})$：方阵 $\mathbf{X}$ 的谱半径，等于其各特征值中绝对值（模）的最大者（不要与下文的相关系数 $\rho(X, Y)$ 混淆）
* $\mathbf{X}\succeq 0$, $\mathbf{X}\succ 0$：对称矩阵 $\mathbf{X}$ 是半正定的（$\mathbf{X}\succeq 0$）或正定的（$\mathbf{X}\succ 0$）



## 微积分

* $\frac{dy}{dx}$, $f'(x)$：$y$ 关于 $x$ 的导数，以及 $f$ 在 $x$ 处的导数
* $\frac{\partial y}{\partial x}$：$y$ 关于 $x$ 的偏导数
* $\nabla_{\mathbf{x}} y$：标量 $y$ 关于向量 $\mathbf{x}$ 的梯度
* $\mathbf{J}$, $\frac{\partial \mathbf{f}}{\partial \mathbf{x}}$：向量值函数 $\mathbf{f}$ 关于 $\mathbf{x}$ 的雅可比矩阵
* $\nabla^2 f$：$f$ 的海森矩阵，包含其各二阶偏导数
* $\nabla \cdot \mathbf{f}$, $\Delta f$：向量场 $\mathbf{f}$ 的散度与标量函数 $f$ 的拉普拉斯算子
* $\int_a^b f(x) \,dx$：$f$ 关于 $x$ 从 $a$ 到 $b$ 的定积分
* $\int f(x) \,dx$：$f$ 关于 $x$ 的不定积分（原函数）



## 概率与信息论

* $X$：一个随机变量
* $P$：一个概率分布
* $X \sim P$：随机变量 $X$ 服从分布 $P$
* $P(X=x)$：赋予随机变量 $X$ 取值为 $x$ 这一事件的概率
* $P(X \mid Y)$：给定 $Y$ 时 $X$ 的条件概率分布
* $p(\cdot)$：与分布 $P$ 相关联的概率密度函数（PDF）或概率质量函数（PMF）
* $\mathbb{E}[X]$：随机变量 $X$ 的期望
* $\mathbb{E}_{x \sim P}[f(x)]$：当 $x$ 采自分布 $P$ 时 $f(x)$ 的期望
* $X \perp Y$：随机变量 $X$ 与 $Y$ 统计独立
* $X \perp Y \mid Z$：随机变量 $X$ 与 $Y$ 在给定 $Z$ 时条件独立
* $\sigma$, $\sigma_X$：一般意义下的标准差，特别是随机变量 $X$ 的标准差
* $\textrm{Var}(X)$：随机变量 $X$ 的方差，等于 $\sigma^2_X$
* $\textrm{Cov}(X, Y)$：随机变量 $X$ 与 $Y$ 的协方差
* $\boldsymbol{\Sigma}$：一个协方差矩阵
* $\rho(X, Y)$：$X$ 与 $Y$ 之间的 Pearson 相关系数，等于 $\frac{\textrm{Cov}(X, Y)}{\sigma_X \sigma_Y}$
* $\mathcal{N}(\mu, \sigma^2)$：均值为 $\mu$、方差为 $\sigma^2$ 的一维高斯（正态）分布；$\mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$ 表示其多元形式
* $H(X)$, $h(X)$：离散随机变量 $X$ 的香农熵，以及连续随机变量 $X$ 的微分熵
* $I(X; Y)$：随机变量 $X$ 与 $Y$ 之间的互信息
* $D_{\textrm{KL}}(P\|Q)$：从分布 $P$ 到分布 $Q$ 的 Kullback–Leibler（KL）散度（相对熵）



## 数据、模型与训练

* $n$：数据集中样本的个数
* $d$：输入特征的个数（样本的维数）
* $\mathbf{x}^{(i)}$, $y^{(i)}$：第 $i^\textrm{th}$ 个样本的特征向量与目标标签
* $\mathcal{D}$：一个数据集，如 $\{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^n$
* $\mathbf{X} \in \mathbb{R}^{n \times d}$：一个设计矩阵或小批量矩阵，每行放一个样本
* $\mathcal{B}$：一个样本小批量，大小为 $|\mathcal{B}|$
* $\hat{y}$：模型对目标 $y$ 的预测
* $\mathbf{w}$, $b$：线性模型的权重向量与标量偏置
* $\mathbf{W}^{(\ell)}$, $\mathbf{b}^{(\ell)}$：第 $\ell$ 层的权重矩阵与偏置向量，如 $\mathbf{W}^{(1)}$
* $\theta$, $\boldsymbol{\theta}$：模型的参数（当汇集为单个向量时写作粗体 $\boldsymbol{\theta}$）
* $l$, $\ell$：单个样本的损失函数
* $L$：在数据集或小批量上平均的经验损失
* $\eta$：基于梯度的优化器的学习率（步长）
* $\lambda$：$\ell_2$ 权重衰减惩罚 $\frac{\lambda}{2}\|\mathbf{w}\|^2$ 的正则化强度
* $t$, $T$：离散或连续的时间步 $t$，以及序列的总长度 $T$
* $\mathbf{x}_t$, $\mathbf{h}_t$：时间步 $t$ 的输入与隐藏状态



## 注意力与 Transformer

这些符号在 :numref:`chap_attention` 中引入，并在 :numref:`chap_transformers` 及在其基础上构建的章节中通篇使用。

* $\mathbf{q}$, $\mathbf{k}_i$, $\mathbf{v}_i$：一个查询向量，以及条目 $i$ 的键向量与值向量（:numref:`sec_queries-keys-values`）
* $a(\mathbf{q}, \mathbf{k})$：一个注意力打分函数，如缩放点积注意力的 $\mathbf{q}^\top \mathbf{k} / \sqrt{d}$
* $\alpha(\mathbf{q}, \mathbf{k}_i)$：分配给键 $i$ 的注意力权重，由对全部键的打分应用 softmax 函数得到
* $\mathbf{Q}$, $\mathbf{K}$, $\mathbf{V}$：$n$ 个查询、$m$ 个键和 $m$ 个值（每行一个）堆叠成的矩阵，缩放点积注意力将其映射为 $\mathrm{softmax}(\mathbf{Q}\mathbf{K}^\top / \sqrt{d})\,\mathbf{V}$（:numref:`sec_attention-scoring-functions`）
* $d$, $d_v$：查询与键的维数（宽度）（$d$），以及值的维数（$d_v$）
* $H$, $d_h$：注意力头的个数与每个头的维数，$d_h = d/H$（:numref:`sec_multihead-attention`）



## 状态空间模型

这些符号在 :numref:`chap_modern_rnn` 中引入。

* $\mathbf{A}$, $\mathbf{B}$, $\mathbf{C}$, $D$：状态空间模型的状态转移矩阵、输入投影、输出读出与直通（跳跃）项（:numref:`subsec_state-space`）
* $N$：每个通道的潜在状态维数
* $\lambda_n$：对角状态矩阵的第 $n^\textrm{th}$ 个对角元（速率），其对应的状态分量每步衰减 $e^{\Delta \lambda_n}$
* $\Delta$, $\Delta_t$：离散化步长（:numref:`subsec_zoh`），以及 Mamba 中依赖输入的（选择性）对应物（:numref:`sec_mamba`）
* $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$：一个矩阵值的循环状态，通过外积 $\mathbf{v}_t \mathbf{k}_t^\top$ 更新并以查询 $\mathbf{q}_t$ 读取（:numref:`sec_matrix-state`）；此处键维数写作 $d_k$，与值维数 $d_v$ 并列
* $\beta_t$：delta 更新规则的写入强度（学习率）（:numref:`sec_deltanet`）



## 强化学习

这些符号用于 :numref:`chap_reinforcement_learning` 与 :numref:`chap_deep_rl` 全篇；:numref:`tab_rl_notation` 给出完整列表以及每个符号定义所在的章节。

* $\mathcal{S}$, $\mathcal{A}$：状态空间与动作空间
* $s_t$, $a_t$, $r_t$：时间步 $t$ 的状态、动作与标量奖励
* $P(s' \mid s, a)$：马尔可夫转移核，给出在动作 $a$ 下从状态 $s$ 转移到状态 $s'$ 的概率
* $r(s, a)$：在状态 $s$ 下采取动作 $a$ 的期望即时奖励
* $\gamma$：折扣因子，$\gamma \in [0, 1)$
* $\tau$, $R(\tau)$：一条轨迹 $(s_0, a_0, r_0, s_1, \ldots)$ 及其折扣回报 $R(\tau) = \sum_t \gamma^t r_t$
* $\pi(a \mid s)$：一个随机性策略，给出在状态 $s$ 中选择动作 $a$ 的概率；对于确定性策略，$\pi(s)$ 表示所选的动作
* $\pi_\theta$, $J(\theta)$：一个带参数 $\theta$ 的参数化策略，及其期望折扣回报
* $V^\pi(s)$, $Q^\pi(s, a)$：策略 $\pi$ 下的状态价值函数与动作价值函数（从状态 $s$ 出发的期望回报，以及从状态 $s$ 出发先采取动作 $a$ 后的期望回报）
* $V^*$, $Q^*$：最优状态价值函数与最优动作价值函数
* $A^\pi(s, a)$：优势函数，$A^\pi(s, a) = Q^\pi(s, a) - V^\pi(s)$
* $\delta_t$：第 $t$ 步的时序差分（TD）误差
* $\epsilon$：$\epsilon$-greedy 动作选择中的探索概率



## 生成对抗网络

这些符号属于 :numref:`chap_gans`；:numref:`tab_gan_notation` 列出了每个符号及其定义章节与文献中常见的替代记号。

* $p$, $q$, $m$：真实数据密度、生成器的模型密度，以及二者相等的混合 $m = \tfrac12(p + q)$
* $x \sim p$, $x' \sim q$：采自数据分布的真实样本，以及采自生成器的合成样本
* $y$：样本的二值来源标签（真实数据 $y = 1$，生成样本 $y = 0$）
* $z$, $G$：潜在噪声变量与生成器网络，产生 $x' = G(z)$
* $D$：评论家（判别器）的真实性 logit，因此 $\sigma(D(x))$ 表示样本 $x$ 为真实数据的估计概率
* $V$：极小极大对数损失博弈的价值函数
* $\rho = p/q$, $\lambda = \log \rho$：似然比（密度比）与对数密度比
* $\eta = p/(p + q)$：样本为真实数据的贝叶斯最优类后验概率（注意在 :numref:`chap_gans` 中，优化器的步长写作 $h$ 而非 $\eta$）
* $f$, $D_f$：一个散度函数及其 $f$-散度
* $\Phi$, $d_{\mathrm{Rp}}$：配对（相对论性）目标函数及其在最优评论家处的取值
* $\gamma$, $R_1$, $R_2$：梯度惩罚权重，以及在真实数据（$R_1$）与生成样本（$R_2$）上求得的零中心梯度惩罚
* $c$：一个条件变量，如类别标签或文本提示



## 扩散模型

这些符号属于 :numref:`chap_diffusion`，并与 :numref:`chap_mdl-dynamics` 的约定一致（:numref:`tab_mdl-dyn-notation`）。在本书全篇中，我们使用统一的时间方向：干净数据位于 $t = 0$，纯噪声位于 $t = 1$，生成式采样器从 $t = 1$ 向下积分到 $t = 0$。（注意某些流匹配论文反转了这一约定；见 :numref:`sec_diffusion-gaussian-paths`。）该章在 :numref:`tab_diffusion-notation` 中汇集了其符号以及论文为它们使用的记号。

* $\mathbf{x}_0$, $\boldsymbol{\epsilon}$：一个干净数据点，以及一个独立的标准高斯噪声向量，$\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$
* $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol{\epsilon}$：高斯概率路径上时刻 $t \in [0, 1]$ 的带噪状态
* $\alpha_t$, $\sigma_t$：沿路径的信号与噪声调度系数（不同于学习率或数据的标准差）
* $\bar\alpha_t = \alpha_t^2$, $\beta(t)$：方差保持路径的信号系数的平方及其速率（:numref:`sec_diffusion-gaussian-paths`）
* $k$, $T$, $\beta_k$：DDPM 链的一步、总步数，以及第 $k$ 步加入的方差（:numref:`sec_diffusion-gaussian-paths`）
* $\lambda_t = \log(\alpha_t^2 / \sigma_t^2)$：对数信噪比（log-SNR），从干净数据处（$t=0$）的 $+\infty$ 单调下降到纯噪声处（$t=1$）的 $-\infty$
* $p_t$, $\nabla \log p_t$：$\mathbf{x}_t$ 在时刻 $t$ 的边际密度及其得分函数
* $\hat{\mathbf{x}}_0$, $\hat{\boldsymbol{\epsilon}}$：去噪网络预测的后验期望 $\mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$ 与 $\mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t]$
* $\mathbf{u}_t$, $\mathbf{u}_{\boldsymbol{\theta}}$, $\hat{\mathbf{u}}$：沿路径搬运样本的概率流速度场、训练来近似它的以 $\boldsymbol{\theta}$ 为参数的神经网络，以及该网络预测的速度
* $\bar{\mathbf{x}} = \mathbf{x}_t / \alpha_t$, $\bar\sigma = \sigma_t / \alpha_t$：在这种坐标下每条高斯路径都读作 $\bar{\mathbf{x}} = \mathbf{x}_0 + \bar\sigma \boldsymbol{\epsilon}$、采样器也在此坐标中迈步（:numref:`sec_diffusion-integration`）；此处顶横杠表示除以 $\alpha_t$，而不是 $\bar\alpha_t = \alpha_t^2$ 中所表示的平方
* $\mathbf{v} = \alpha_t \boldsymbol{\epsilon} - \sigma_t \mathbf{x}_0$：$\mathbf{v}$-prediction 中的目标向量（:numref:`sec_diffusion-gaussian-paths`）
* $\tilde{\mathbf{u}}$：无分类器引导的速度场（:numref:`subsec_diffusion-images-guided`）
* $\bar{\mathbf{u}}(\mathbf{x}_t, s, t)$, $\mathbf{u}_{\textrm{ref}}$：时刻 $t$ 与 $s$ 之间的平均速度，以及少步蒸馏损失中使用的参考速度（教师模型的预测 $\hat{\mathbf{u}}$ 或条件速度 $\boldsymbol{\epsilon} - \mathbf{x}_0$）（:numref:`sec_diffusion-few-step`）
* $c$, $\gamma$：一个条件信号与引导尺度（:numref:`subsec_diffusion-images-guided`）



[讨论](https://d2l.discourse.group/t/25)
