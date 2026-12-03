# 动力学：微分方程与生成流
:label:`chap_mdl-dynamics`

残差网络在每一层对输入加上一个小的更新，梯度下降一步步把权重推向低处，扩散模型沿着一个学到的向量场把噪声变成图像。这三者都在对微分方程做离散化——微分方程就是规定状态变化快慢的规则。随之而来的是两个实际问题：采样器最少能走多少步？以及如何仅凭示例图像学到速度场或得分（score）方向？

从反方向回答第二个问题的办法，是对训练图像逐渐加噪。虽然每个噪声粒子都在不可预测地游走，但整团云的密度却确定性地演化，而逆转这一演化就能把高斯噪声变回数据。前面各章都止步于这套机制之外：反向传播对固定的计算图求导，而不是对一个 ODE 的解求导；静态概率不追踪移动的密度；且量级为 $\sqrt{\Delta t}$ 的布朗增量会破坏普通的链式法则。

本章分三个阶段展开。第一阶段，确定性 ODE 精确地、数值地移动单个状态：衰减最快的模态决定了梯度下降与所有显式 Runge–Kutta 求解器的步长上限（:numref:`sec_mdl-euler-runge-kutta`），而更直的输运路径则使少步生成成为可能（:numref:`sec_mdl-rectified-flow`）。在此过程中，受驱动的线性 ODE 给出状态空间模型的递推（:numref:`subsec_mdl-ode-driven-linear`、:numref:`sec_ssm`），深度残差网络（:numref:`sec_resnet`）则过渡到神经常微分方程与连续归一化流（:numref:`sec_mdl-neural-odes-cnf`）。第二阶段，随机微积分修复了链式法则（:numref:`sec_mdl-sdes`），并通过 Fokker–Planck 方程追踪云团密度，证明时间反演只需要 *得分* $\nabla \log p_t$（:numref:`sec_mdl-fokker-planck-probability-flow`）。第三阶段，对带噪或插值配对做最小二乘回归，无需真值场标签即可直接学习得分或边际速度（:numref:`sec_mdl-score-matching-diffusion-flow`、:numref:`sec_mdl-flow-matching-transport`）。

想直接奔向 :numref:`chap_diffusion` 的读者，第一遍可以跳过连续伴随方法（:numref:`sec_mdl-adjoint-method`）与最优传输（:numref:`sec_mdl-ot-connection`）。本章的大多数实验在闭式向量场上测试采样器，以便干净地分离离散化误差。我们假定读者已掌握特征分解（:numref:`sec_mdl-eigendecompositions`）、Jacobian 矩阵（:numref:`subsec_mdl-jacobian`）与高斯条件分布，而不需要测度论。

```toc
:maxdepth: 2

mdl-odes-solvers
mdl-numerical-solvers
mdl-neural-odes
mdl-sdes
mdl-fokker-planck-probability-flow
mdl-score-matching-diffusion-flow
mdl-flow-matching-transport
further-reading
```

## 记号 {.unnumbered}

:numref:`tab_mdl-dyn-notation` 列出了各节反复出现的符号。每一节都会重述它需要的符号，并定义只用一次的字母。当表中某个字母带有两种含义时，其所在行会说明各自的适用之处。

:动力学一章的记号。
:label:`tab_mdl-dyn-notation`

| 符号 | 含义 | 首次出现于 |
|----------|----------------|------|
| $\mathbf x(t)\in\mathbb R^d$, $\dot{\mathbf x}$ | 状态及其时间导数 | :numref:`sec_mdl-odes-solvers` |
| $\mathbf x_0$ | $t=0$ 时的状态：轨迹的起点；对加噪过程而言是一个数据点 | :numref:`sec_mdl-odes-solvers` |
| $\mathbf f(\mathbf x,t)$ | ODE 的向量场；SDE 的漂移项 | :numref:`sec_mdl-odes-solvers`; :numref:`sec_mdl-sdes` |
| $\Phi_t$; $\Phi_{s\to t}$ | 流映射，$\Phi_t(\mathbf x_0)=\mathbf x(t)$；从时刻 $s$ 的状态到时刻 $t$ 的状态的映射 | :numref:`sec_mdl-odes-solvers` |
| $L$ | $\mathbf f$ 的 Lipschitz 常数 | :numref:`sec_mdl-odes-solvers` |
| $T$ | 终止时间（视界） | :numref:`sec_mdl-odes-solvers` |
| $\mathbf A$; $\lambda_j=a_j+\mathrm i\,b_j$; $\mathbf V$, $\boldsymbol\Lambda$ | 线性场 $\dot{\mathbf x}=\mathbf A\mathbf x$ 的矩阵；其特征值；特征向量矩阵与特征值对角矩阵 | :numref:`sec_mdl-odes-solvers` |
| $\lambda$ | $\mathbf A$ 或某个 Jacobian 矩阵的特征值；对反时间采样器而言，指它们注入的噪声幅度的倍数 $\lambda g$ | :numref:`sec_mdl-odes-solvers`; :numref:`sec_mdl-fokker-planck-probability-flow` |
| $\mathbf K$ | 旋转 $\dot{\mathbf x}=\mathbf K\mathbf x$ 的矩阵 $\left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$ | :numref:`sec_mdl-odes-solvers` |
| $\mathbf J$ | $\mathbf f$ 的 Jacobian 矩阵 | :numref:`sec_mdl-odes-solvers` |
| $\mathbf x^\star$ | 向量场的不动点，$\mathbf f(\mathbf x^\star)=\mathbf 0$；对梯度流而言是损失的临界点 | :numref:`sec_mdl-odes-solvers` |
| $\mathbf u(t)$, $\mathbf B$ | 输入及其矩阵，见 $\dot{\mathbf x}=\mathbf A\mathbf x+\mathbf B\mathbf u(t)$ | :numref:`sec_mdl-odes-solvers` |
| $h$, $t_n=nh$, $\mathbf x_n$ | 步长（在 :numref:`sec_mdl-sdes` 与 :numref:`sec_mdl-fokker-planck-probability-flow` 中写作 $\Delta t$）、时间网格、$t_n$ 时刻的状态（精确解或求解器的迭代值） | :numref:`sec_mdl-odes-solvers`; :numref:`sec_mdl-euler-runge-kutta` |
| $\bar{\mathbf A}$, $\bar{\mathbf B}$ | 输入在 $h$ 上保持不变时的精确单步，$\mathbf x_{n+1}=\bar{\mathbf A}\mathbf x_n+\bar{\mathbf B}\mathbf u_n$ | :numref:`sec_mdl-odes-solvers` |
| $R(z)$, $z=h\lambda$ | 求解器的稳定性函数 | :numref:`sec_mdl-euler-runge-kutta` |
| $\varepsilon_n$ | 全局误差 $\lVert\mathbf x_n-\mathbf x(t_n)\rVert$ | :numref:`sec_mdl-euler-runge-kutta` |
| $\mathcal L$, $\eta$, $\mathbf H$ | 损失、学习率、Hessian 矩阵 | :numref:`sec_mdl-odes-solvers`; :numref:`sec_mdl-euler-runge-kutta` |
| $N$ | 到达终止时间的步数：求解器步 $n=1,\ldots,N$ 满足 $Nh=T$（前两节也用 $n$ 表示这个数目）；在 :numref:`sec_mdl-score-matching-diffusion-flow` 中还表示 DDPM 的噪声层级 $t=1,\ldots,N$ | :numref:`sec_mdl-neural-odes-cnf` |
| $\boldsymbol\theta$ | 网络参数 | :numref:`sec_mdl-neural-odes-cnf` |
| $\mathbf a(t)$ | 伴随状态 | :numref:`sec_mdl-neural-odes-cnf` |
| $p_t$ | 时刻 $t$ 的状态密度 | :numref:`sec_mdl-neural-odes-cnf` |
| $\boldsymbol\epsilon$ | 在 :numref:`sec_mdl-neural-odes-cnf` 中指迹估计器的随机探针；从 :numref:`sec_mdl-sdes` 起指标准高斯噪声，如 $\mathbf x_t=\alpha_t\mathbf x_0+\sigma_t\boldsymbol\epsilon$，:numref:`sec_mdl-flow-matching-transport` 也把它写作 $\mathbf x_1$，即噪声端点 | :numref:`sec_mdl-neural-odes-cnf`; :numref:`sec_mdl-sdes` |
| $\mathbf X_t$（一维时写作 $X_t$） | 随机过程在时刻 $t$ 的状态，是一个随机变量；$\mathbf x$ 是它取的一个值 | :numref:`sec_mdl-sdes` |
| $\mathbf W_t$ | 布朗运动 | :numref:`sec_mdl-sdes` |
| $g$, $g(t)$; $\mathbf G$ | SDE 的噪声幅度（其扩散系数），可为常数或随时间变化；噪声矩阵 | :numref:`sec_mdl-sdes` |
| $\theta$ | OU 过程 $dX=-\theta X\,dt+g\,dW$ 的速率；在 :numref:`sec_mdl-neural-odes-cnf` 的标量示例中指 $\dot x=\theta x$ 的参数 | :numref:`sec_mdl-neural-odes-cnf`; :numref:`sec_mdl-sdes` |
| $\alpha_t$, $\sigma_t$ | 给定 $\mathbf X_0$ 时 $\mathbf X_t$ 的均值因子与标准差；$\sigma_t$ 是噪声水平 | :numref:`sec_mdl-sdes` |
| $\phi$ | 状态的光滑函数：Itô 引理中的函数以及 Fokker--Planck 方程背后的检验函数（其他场合指角度） | :numref:`sec_mdl-sdes` |
| $\psi$ | 光滑标量场，见于向量微积分预备知识 | :numref:`sec_mdl-fokker-planck-probability-flow` |
| $\mathbf s_t=\nabla\log p_t$; $\mathbf s_{\boldsymbol\theta}$ | 得分；学到的得分 | :numref:`sec_mdl-fokker-planck-probability-flow`; :numref:`sec_mdl-score-matching-diffusion-flow` |
| $\mathbf u_t$; $\mathbf u_{\boldsymbol\theta}$ | 输运 $p_t$ 的速度（概率流速度），与输入 $\mathbf u(t)$ 无关；学到的速度 | :numref:`sec_mdl-fokker-planck-probability-flow`; :numref:`sec_mdl-flow-matching-transport` |
| $\mathbf j$ | 概率流 | :numref:`sec_mdl-fokker-planck-probability-flow` |
| $\bar t=T-t$ | 反转的时钟 | :numref:`sec_mdl-fokker-planck-probability-flow` |
| $w_k$, $r_k(\mathbf x)$, $v_k$ | 混合权重、责任度、分量方差 | :numref:`sec_mdl-fokker-planck-probability-flow` |
| $\beta(t)$; $\beta_t$, $\bar\alpha_t$ | 方差保持 SDE 的速率；DDPM 的噪声调度，约为步长乘以 $\beta(t)$（在 :numref:`sec_mdl-sdes` 中写作 $\beta_k$），以及其运行乘积 $\bar\alpha_t=\prod_{s\le t}(1-\beta_s)$，即我们的 $\alpha_t^2$ | :numref:`sec_mdl-sdes`; :numref:`sec_mdl-score-matching-diffusion-flow` |
| $\bar{\mathbf x}_t$, $\bar\sigma_t$ | DDIM 坐标：重新缩放的点 $\mathbf x_t/\sqrt{\bar\alpha_t}$ 及其噪信比 $\sqrt{(1-\bar\alpha_t)/\bar\alpha_t}$ | :numref:`sec_mdl-score-matching-diffusion-flow` |
| $w(t)$; $\gamma$ | 损失中噪声水平 $t$ 的权重；引导强度 | :numref:`sec_mdl-score-matching-diffusion-flow` |
| $\pi$ | 耦合：数据与噪声配对的联合分布，也称配对方案 | :numref:`sec_mdl-flow-matching-transport` |
<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §38]{.kicker}

动力学：微分方程、随机流与输运<br>**ODE 与求解器 · 神经 ODE · Itô SDE · Fokker–Planck 方程 · 得分匹配 · 流匹配**
:::
:::

::: {.slide title="为什么深度学习需要连续时间动力学"}
[Motivation]{.kicker}

::: {.cols .vc}
::: {.col}
- **架构与优化器即 Euler 步：** ResNet 块 $\mathbf{x}_{l+1} = \mathbf{x}_l + \mathbf{f}(\mathbf{x}_l)$（$h=1$）与梯度下降 $\mathbf{w}_{k+1} = \mathbf{w}_k - \eta\nabla\mathcal{L}$（$h=\eta$）都是一个 ODE 的前向 Euler 步，且受限于 $\eta < 2/\lambda_{\max}(\mathbf{H})$。
- **逆转噪声做生成采样：** 加入布朗扰动（$\sim \sqrt{dt}$）会通过 Fokker–Planck 方程确定性地平滑 $p_t(\mathbf{x})$，而这一演化可以从 $\mathcal{N}(\mathbf{0}, \mathbf{I})$ 反演回 $p_{\text{data}}$。
:::

::: {.col .fig .big}
@fig:ch38-dyn-unified-primitives
:::
:::
:::

::: {.slide title="第 §{num:chap_mdl-dynamics} 章的三阶段数学路线图"}
[Architecture of the Chapter]{.kicker}

::: {.cols .vc}
::: {.col}
- **阶段一：确定性 ODE 与流（§§{sec_mdl-odes-solvers}–§{num:sec_mdl-neural-odes-cnf})：** Picard–Lindelöf 唯一性、矩阵指数 $e^{\mathbf{A}t}$、Runge–Kutta 稳定性 $R(h\lambda)$、连续伴随 ODE，以及 Liouville 迹法则 $\frac{d}{dt}\log p_t = -\operatorname{tr}\mathbf{J}$。
- **阶段二：随机微积分与密度流（§§{sec_mdl-sdes}–§{num:sec_mdl-fokker-planck-probability-flow})：** 二次变差 $(dW)^2 = dt$、Itô 引理、OU 高斯核、Fokker–Planck 方程、Anderson 反向 SDE，以及概率流 ODE。
- **阶段三：学习生成场（§§{sec_mdl-score-matching-diffusion-flow}–§{num:sec_mdl-flow-matching-transport})：** Vincent 的去噪得分匹配、Tweedie 公式、DDPM/DDIM、条件流匹配（Conditional Flow Matching）与 Reflow。
:::

::: {.col .fig .big}
@fig:ch38-dyn-three-stage-roadmap
:::
:::
:::

::: {.slide title="贯穿全章的具体运行基准"}
[Pedagogical Thread]{.kicker}

::: {.cols .vc}
::: {.col}
- **线性刚性与刚性 ODE：** 平面螺旋汇（$\lambda = -0.5 \pm \mathrm{i}$）与刚性双模态衰减（$\mathrm{diag}(-50, -1)$）用于检验 $e^{\mathbf{A}t}$、RK4 阶数、伴随方法与显式步长上限。
- **随机与多峰基准：** Ornstein–Uhlenbeck SDE（$dX = -\theta X\,dt + g\,dW$）与双峰高斯混合用于检验精确转移核、得分、反向 SDE 与 DDIM 步幅。
- **2D 输运基准：** 双月牙数据与 $\mathcal{N}(\mathbf{0}, \mathbf{I})$ 配对，用于检验交叉段、CFM 下界 $C$ 与 Reflow 拉直。
:::

::: {.col .fig .big}
@fig:ch38-dyn-five-benchmarks
:::
:::
:::

::: {.slide title="统一方程：粒子、密度、反演"}
[Core Dictionary]{.kicker}

::: {.cols .vc}
::: {.col}
- **前向与反向 SDE：** $d\mathbf{X} = \mathbf{f}\,dt + g\,d\mathbf{W}$ 经由 $d\mathbf{X} = [\mathbf{f} - g^2\nabla\log p_t]\,dt + g\,d\bar{\mathbf{W}}$ 反演。
- **确定性概率流 ODE：** $\dot{\mathbf{x}} = \mathbf{u}_t(\mathbf{x}) = \mathbf{f}(\mathbf{x}, t) - \tfrac12 g(t)^2\nabla\log p_t(\mathbf{x})$ 与之共享所有边际分布 $p_t(\mathbf{x})$。
- **关键恒等式：** 改写 $\tfrac12 g^2\Delta p_t = \nabla\cdot(p_t \cdot \tfrac12 g^2\nabla\log p_t)$ 可把拉普拉斯扩散变成沿得分场的确定性输运。
:::

::: {.col .fig .big}
@fig:ch38-dyn-four-equations-bridge
:::
:::
:::

::: {.slide title="第 §{num:chap_mdl-dynamics} 章的先修要求与阅读路径"}
[Study Guide]{.kicker}

::: {.cols}
::: {.col}
- **数学先修：** 特征分解与谱范数（§{chap_mdl-linear-algebra}）、多元 Jacobian、散度与分部积分（§{chap_mdl-calculus}），以及高斯条件期望（§{chap_mdl-probability-statistics}）。不需要测度论。
- **优化与 SSM 路径（§{sec_mdl-odes-solvers}–§{num:sec_mdl-euler-runge-kutta})：** 涵盖状态空间模型（Mamba/S4）的精确零阶保持离散化、动量法中的非正规瞬态增长，以及梯度下降中的数值刚性。
:::

::: {.col}
- **直达扩散与流模型的快速路径：** 流与 Runge–Kutta 求解器看 **§{sec_mdl-odes-solvers}–§{num:sec_mdl-euler-runge-kutta}**，Itô 引理与 Ornstein–Uhlenbeck 核看 **§{sec_mdl-sdes}**，反时间 SDE 与概率流 ODE 看 **§{sec_mdl-fokker-planck-probability-flow}**，得分匹配与流匹配看 **§{sec_mdl-score-matching-diffusion-flow}–§{num:sec_mdl-flow-matching-transport}**。
- **可选的深入内容：** 第一遍阅读以图像生成为目标时，可以跳过连续伴随方法（**§{sec_mdl-neural-odes-cnf}**）与 Wasserstein 最优传输理论（**§{sec_mdl-flow-matching-transport}**）。
:::
:::
:::
