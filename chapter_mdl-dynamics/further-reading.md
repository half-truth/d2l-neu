# 延伸阅读
:label:`sec_mdl-dynamics-further-reading`

七个章节带我们从单个点的轨迹走到了把噪声变成数据的流，途中掠过了许许多多未曾驻足的问题。哪个随机积分刻画了物理系统中的噪声？当模型本身是一个 SDE 时，伴随方法会变成什么？下面每一条文献都接手其中一个问题，并指出它的答案在哪里。

扩散模型的实践属于 :numref:`chap_diffusion` 及其延伸阅读
(:numref:`sec_diffusion-further-reading`)，因此在那里处理过的方法只得到一个指针，不再赘述。剩下的就是数学了。我们会先读三条：指数积分器，它是扩散采样器只需少数几步的原因之一；Wasserstein 梯度流，它说明扩散中的密度在下降什么；以及 Schrödinger 桥，它是最优配对的随机对应物。其余条目回答的问题，读者可读可不读。停在 :numref:`sec_mdl-flow-matching-transport` 的读者，不会错过本书其余部分用到的任何东西。

## 求解器

### 指数积分器

带学习到的分数的 VP 过程的概率流 ODE
(:numref:`sec_mdl-score-based-generative-modeling`)，
$\dot{\mathbf x}=-\tfrac12\beta\,\mathbf x-\tfrac12\beta\,\mathbf s_{\boldsymbol\theta}(\mathbf x,t)$，
是半线性的：一项是已知闭式解的线性项，另一项是学习到的部分。Runge--Kutta 一步把两者同时离散化，于是线性项也加入误差，并且通过 :numref:`sec_mdl-stiffness-implicit` 的稳定性上限限制了步长，无论学习到的部分多么光滑。这是一种浪费，因为线性项本可以精确解出。指数积分器把学习到的部分视为一个受驱线性方程的输入
(:numref:`subsec_mdl-ode-driven-linear`)：常数变易公式让状态精确地穿过线性项，只有学习到的那部分的积分才需要近似。

把学习到的部分在一步之内固定，得到的就是那一小节的零阶保持，其中网络的输出作为输入。如果该输出不变化，这一步就是精确的；由于它确实在变，这一步是一阶的。本章曾不加名字地走过这一步：在 :numref:`sec_mdl-ddim-guidance` 中除以 $\sqrt{\bar\alpha_t}$ 消去了线性项，而 DDIM 在一个步幅内把噪声预测固定不变。DDIM 就是一阶的指数积分器。

这一族采样器的区别在于它们固定哪个输出（分数、噪声预测或干净点的预测），以及用哪个时钟。更高阶的方法用穿过若干个预测的多项式取代常数。:citet:`Hochbruck.Ostermann.2010` 综述了这一理论。建立在其上的扩散采样器包括 DEIS :cite:`Zhang.Chen.2023` 与
DPM-Solver :cite:`Lu.Zhou.Bao.ea.2022`。后者是
:numref:`sec_diffusion-samplers` 的习题
:exref:`ex_samplers-dpm-solver` 的主题，其后续变体列于
:numref:`sec_diffusion-further-reading`。对 SDE 而言，同样的想法给出
:exref:`ex_mdl-sdes-exact-vp-discretization` 中
:numref:`sec_mdl-sdes` 的指数 Euler--Maruyama 步。

### 几何积分与蛙跳法

在无摩擦的振子上，前向 Euler 每一步都增加能量，后向 Euler 每一步都损失能量，于是长时间运行时前者发散飞出，后者趋于静止。更高阶的方法只是推迟这一结局。*几何积分* 对方法提出另一种要求：它要保持精确流的某个结构，至于是否紧跟流的轨迹则在所不论。*辛* 方法，如辛 Euler 或蛙跳法，在位置—动量平面上保持面积，与精确流一样（坐标更多时面积变成体积）。

随后反向误差分析表明，这样的方法在指数小量 $1/h$ 的误差之内，跟随的是一个略有不同的能量的精确流。因此它在真实能量上的误差在极长的时间里保持有界，而不是随时间范围增长。习题
:exref:`ex_mdl-odes-solvers-symplectic-euler` （属
:numref:`sec_mdl-euler-runge-kutta`）为振子上的辛 Euler 找出了那个不同的能量：它的水平集是接近真实能量圆周的椭圆。梯度下降有同样的分析，只需把能量换成损失，而它加到损失上的项就是 :citet:`Barrett.Dherin.2021` 的隐式梯度正则化（同一节的习题
:exref:`ex_mdl-odes-solvers-implicit-gradient-regularization`）。:citet:`Hairer.Lubich.Wanner.2006` 发展了这一理论。

蛙跳法也是哈密顿蒙特卡洛内部的积分器
:cite:`Duane.Kennedy.Pendleton.ea.1987,Neal.2011`。这个采样器通过模拟一个无摩擦的粒子来提出一次远距离的移动，其势能是目标分布的负对数密度，并按 Metropolis 规则接受或拒绝它 (:numref:`sec_mdl-bayes-mcmc`)。这个移动之所以能被接受，是因为蛙跳的能量误差保持有界。而且由于蛙跳一步可逆且保持体积，该规则只需比较两个能量，无需雅可比。

## 连续时间模型

### 行列式廉价的流

离散归一化流限制每一层，使其雅可比的行列式是廉价的，而 :numref:`sec_mdl-continuous-normalizing-flows` 点出了通常的限制方式——三角雅可比——却没说一层如何得来。耦合层 :cite:`dinh2014nice,dinh2017density` 让一半坐标保持不变，另一半由前一半的函数进行平移和缩放。它的雅可比是三角的，且该层可以通过一次减法和一次除法求逆。一层只改变一半的状态，因此要把许多层堆叠起来，两半逐层交换位置。

可逆残差网络 :cite:`Behrmann.Grathwohl.Chen.ea.2019` 限制的是别的东西。残差块是一个 Euler 步
(:numref:`sec_mdl-neural-odes`)，而一个 Lipschitz 常数小于 1 的分支使这一步可逆，正如 Lipschitz 场的流一样
(:numref:`subsec_mdl-ode-flow-map`)。雅可比保持一般形状，其对数行列式由习题
:exref:`ex_mdl-odes-solvers-residual-logdet` （属
:numref:`sec_mdl-neural-odes-cnf`）的幂级数估计。
:citet:`Papamakarios.Nalisnick.Rezende.ea.2021` 综述了这些家族以及各自付出的代价。

### 可逆求解器与正则化流

:numref:`sec_mdl-adjoint-method` 的伴随方法通过在回程上重建前向状态来节省内存，而收缩流会放大这一重建的舍入误差。重建还有第二种误差，它不需要收缩就存在。求解器的一步后向接近一步前向的逆，但并不等于逆。因此回来的状态不是出发时的那些，梯度也不再是实际那次计算的梯度。可逆求解器被构造成每一步都能代数地撤销，这就消除了第二种误差。舍入仍被放大，因此对刚性场来说，检查点仍是更安全的选择；:citet:`Kidger.2022` (ch. 5) 比较了两者。

以似然训练的流没有理由易于积分：似然取决于每个点落在哪里，而不取决于它走过的路线。因此 :citet:`Finlay.Jacobsen.Nurbekyan.ea.2020` 在训练中惩罚动能
$\int\mathbb{E}\|\mathbf f_{\boldsymbol\theta}\|^2\,dt$。在两个固定端点之间，匀速的直线路径动能最小，所以这个惩罚把路径拉直，求解器只需很少几步就能穿过一条直路。流匹配通过其直的回归目标以及噪声与数据的配对追求同一个目标
(:numref:`sec_mdl-ot-connection`)。

### 潜变量与受控微分方程

本章的模型把一个初始状态映射到一个最终状态。时间序列，比如病人的病历，以不规则的时刻到来，它的模型应当在每个观测到来时就接纳它。潜 ODE
:cite:`Rubanova.Chen.Duvenaud.2019` 做到了一半。它把观测编码进一个初始状态，再在任意一组时刻解码轨迹，所以之后到来的观测无法改变轨迹的走向。

神经受控微分方程
:cite:`Kidger.Morrill.Foster.ea.2020` 让每个观测都起作用。它由插值出的数据路径 $\mathbf X_t$ 本身驱动状态，
$d\mathbf z=\mathbf f_{\boldsymbol\theta}(\mathbf z)\,d\mathbf X_t$，其中 $\mathbf f_{\boldsymbol\theta}$ 取矩阵值。这个方程具有 SDE 的形式，只是数据取代了布朗路径，但插值出的路径是光滑的，所以积分就是通常的那个积分。它的 Euler 步，
$\mathbf z_{n+1}=\mathbf z_n+\mathbf f_{\boldsymbol\theta}(\mathbf z_n)(\mathbf X_{n+1}-\mathbf X_n)$，
是一个读取数据增量的循环网络。

### 作为相互作用粒子的 Transformer

残差网络用若干 Euler 步移动一个状态
(:numref:`sec_mdl-neural-odes`)。Transformer 一次移动一个序列的全部词元，而注意力使每个词元的速度依赖于其他词元的位置。词元成了相互作用的粒子。
:citet:`Geshkovski.Letrouit.Polyanskiy.ea.2023` 在一个理想化的模型中研究这个系统，其中层归一化使每个词元保持在单位球面上，并证明随着深度增长，词元聚集成簇。它与本章的唯一区别在于场依赖于它所移动的密度，于是连续性方程对密度不再线性。

## 噪声

### Wasserstein 梯度流

梯度流上的一个点沿其损失下降
(:numref:`sec_mdl-gd-as-solver`)。扩散的密度也确定性地移动，由 Fokker--Planck 方程支配。它在下降什么吗？当漂移是梯度 $\mathbf f=-\nabla V$ 且 $g$ 为常数时，答案是肯定的。此时密度下降的是自由能
$\mathcal F(p)=\int Vp\,d\mathbf x+\tfrac{g^2}2\int p\log p\,d\mathbf x$。
第一项是平均势能，全部质量都聚在 $V$ 的底部时它最低。第二项是负熵，质量铺展开时它最低。漂移服务于第一项，噪声服务于第二项，两者在平稳密度处达到平衡，该密度正比于 $e^{-2V/g^2}$。

最陡下降依赖于距离怎么量，而这里两个密度之间的距离必须是 Wasserstein-2 距离，它度量把一个输运成另一个的代价。:numref:`sec_mdl-gd-as-solver` 的后向 Euler 步揭示了距离从哪里进入：对凸损失，它最小化
$\mathcal L(\mathbf x)+\tfrac1{2\eta}\|\mathbf x-\mathbf x_k\|^2$。JKO 格式
:cite:`Jordan.Kinderlehrer.Otto.1998` 就是把点换成密度、把平方距离换成输运代价的这一步，
$p_{k+1}=\arg\min_p\,\mathcal F(p)+\tfrac1{2\eta}W_2^2(p,p_k)$。当
$\eta\to0$ 时，它的步收敛到 Fokker--Planck 方程的解。

朗之万动力学是值得记住的情形。它的漂移是其目标分数的一半，其噪声有 $g=1$ (:numref:`sec_mdl-langevin-sampling`)。记 $p_\infty$ 为目标，以便把 $p$ 留给云团的密度。那么 $V=-\tfrac12\log p_\infty$，自由能就是
$\tfrac12D_{\textrm{KL}}(p\,\|\,p_\infty)$。一团朗之万粒子在对其到目标的 KL 散度做梯度下降，距离以输运来度量。这就是为什么输运，从连续性方程到 Benamou--Brenier
:cite:`Benamou.Brenier.2000`，在本章中不断重现。

### 物理噪声与 Wong--Zakai 定理

:numref:`sec_mdl-ito-integral` 用左端点定义了 Itô 积分，并指出定义 Stratonovich 积分的 midpoint 规则保持通常的链式法则。两者中哪一个刻画了物理系统？物理系统中的噪声不是布朗路径。它有短的记忆和光滑的路径，而对光滑路径只有一种积分，即通常的那种。:citet:`Wong.Zakai.1965` 证明了当这类路径逼近布朗路径时，通常方程的解收敛到 Stratonovich 解。在一维中，$dX=f\,dt+g\,dW$ 的 Stratonovich 读法就是带漂移
$f+\tfrac12g\,\partial_xg$ 的 Itô 方程。

对扩散模型的加性噪声，两种读法一致。对乘性噪声它们不同，而定理说明了如何选择。把光滑物理噪声理想化得到的方程按 Stratonovich 读。一个以离散时间构造的模型，其系数看不到它所乘的增量，按 Itô 读，随机梯度下降的一步正属此类。

### 作为 SDE 的随机梯度下降

梯度下降是梯度流上的前向 Euler
(:numref:`sec_mdl-gd-as-solver`)。那么随机梯度下降是什么的离散化？一个小批梯度是全梯度加噪声，其协方差 $\boldsymbol\Sigma$ 随批大小 $B$ 以 $1/B$ 收缩。:citet:`Li.Tai.E.2017` 提出了 SDE
$d\boldsymbol\theta=-\nabla\mathcal L\,dt+\sqrt{\eta}\,\boldsymbol\Sigma^{1/2}d\mathbf W$。
取长度为 $\eta$ 的一步 Euler--Maruyama。它再给噪声系数乘上另一个 $\sqrt\eta$，其结果就是学习率为 $\eta$ 的随机梯度下降的一步。

于是学习率出现了两次，一次作为步长，一次在噪声之内。当 $\boldsymbol\Sigma$ 处处都是单位阵的同一个倍数
$c\,\mathbf I$ 时，上面的自由能以 $V=\mathcal L$ 与 $g^2=\eta c$ 适用，它把熵与损失权衡起来。在这个意义上，学习率是一个温度。在二次损失上，迭代点安定到一个 OU 过程的平稳高斯分布中
(:numref:`sec_mdl-ornstein-uhlenbeck`)，其方差随比值 $\eta/B$ 增长。:citet:`Mandt.Hoffman.Blei.2017` 利用这一点把随机梯度下降当作近似后验采样器来运行。该模型需要小的学习率和近高斯的梯度噪声，而这两个假设在实践中都可能不成立。

### 神经 SDE

当学到的模型本身是一个 SDE，带有学到的漂移和学到的噪声幅度 $g$ 时，伴随方法会变成什么？它变成一个由同一条布朗路径驱动的后向 SDE，而这条路径必须被存储或由其随机种子再生
:cite:`Li.Wong.Chen.ea.2020`。损失也随之改变。这样的模型的输出是随机的，所以一个端点无法与一个目标比较。训练信号是整条路径的律之间的散度，或者是比较这些律的判别器 :cite:`Kidger.2022`。

Girsanov 定理 :cite:`Oksendal.2003` 对两个具有相同 $g$、漂移分别为 $\mathbf f$ 与
$\mathbf f'$ 的过程，给出了这个散度的闭式解。它们的路径律之间的 KL 散度，等于其起始律之间的 KL 散度加上
$\tfrac12\int\mathbb{E}\|\mathbf f-\mathbf f'\|^2/g^2\,dt$，期望取在第一个过程的路径上。关于 $g$ 的条件不能省去：两个 $g$ 不同的过程可以仅凭一条路径区分开来，靠的是它的二次变差
(:numref:`sec_mdl-quadratic-variation`)，而且它们的路径律之间的 KL 散度为无穷。

端点的律之间的差不会超过路径的律之间的差，依据是
:numref:`subsec_mdl-f-div-data-processing` 的数据处理不等式。因此把 Girsanov 公式应用于扩散模型的精确反向漂移与学到的反向漂移，就得到习题
:exref:`ex_mdl-score-matching-diffusion-flow-likelihood-bound` （属
:numref:`sec_mdl-score-matching-diffusion-flow`）不用路径律推导出的那个似然界。

## 学到的生成器

本章之后这一方向的大部分内容都在 :numref:`chap_diffusion` 中讲授。预测目标、损失加权和调度表在 :numref:`sec_diffusion-design-space`，其中信噪比的对数，即 :numref:`sec_mdl-ddim-guidance` 记号下的 $-2\log\bar\sigma_t$，把各种选择排了序
:cite:`Kingma.Salimans.Poole.ea.2021`。一步或几步生成在 :numref:`sec_diffusion-few-step`。有四个主题超出这两章之外。

### 切片分数匹配

:numref:`sec_mdl-score-matching` 因其迹的代价把隐式分数匹配搁置一旁，并提到一条它未曾采用的出路：Hutchinson 估计，每个随机方向一次向量—雅可比积。用这一估计训练的方法称为切片分数匹配
:cite:`Song.Garg.Shi.ea.2019`。它学习数据自身的分数，没有需要选择的噪声水平。扩散模型用不上这个优点。它需要每一个噪声水平上加噪数据的分数，而去噪分数匹配不需要迹就能给出这些分数，这正是去噪成为标准的原因。

### 分数误差与采样误差

本章几乎每个采样器都运行在精确分数上，而训练出的分数处处不精确。它必须好到什么程度？在平均意义下好，仅此而已。:citet:`Chen.Chewi.Li.ea.2023` 用三项之和把数据与离散化反向 SDE 的输出之间的全变差界定住，而本章已分别单独见过这三项。采样器起点处 $p_T$ 与高斯分布的距离像 $e^{-T}$ 那样衰减，离散化误差随维度增长、随步长下降；
:numref:`sec_mdl-time-reversal` 两者都测量过。第三项是分数在加噪数据下的均方根误差，也就是去噪损失在其下限之上度量的东西。定理说再没有别的因素进入，而它的要求很少：数据的二阶矩有限，加噪密度的分数满足 Lipschitz。不要求单峰，所以在 :numref:`sec_mdl-langevin-sampling` 中击败朗之万动力学的双峰情形也被覆盖。

### Schrödinger 桥与熵输运

1931 年 Schrödinger �出了一个关于粒子的问题。一团自由扩散的云现在呈现出一个形状，后来呈现出另一个不大可能的形状：它最可能是怎么到那里的？对一大团独立粒子，看到这团云遵循某个别的路径律的概率呈指数式下降，其速率由该律与自由扩散的 KL 散度给出。因此答案是：在具有这两个给定边缘分布的路径律中，与自由扩散 KL 散度最接近的那一个。它被称为 *Schrödinger bridge*（Schrödinger 桥）。

把这个桥与 :numref:`sec_mdl-ot-connection` 的小批配对并排放置。那个配对是每个批次上的精确指派，它训练出的生成器是一个 ODE。桥用熵正则化最优传输的方案把两端配对，方案由 :numref:`subsec_mdl-sinkhorn` 的 Sinkhorn 迭代计算
:cite:`Cuturi.2013,Peyre.Cuturi.2019`，而它的生成器是一个 SDE。随着自由扩散的噪声缩小，该方案趋于一个最优方案。

与扩散模型并排，桥是更难的问题。扩散模型固定其前向过程，只学习反向过程，且只是近似地到达其先验。桥要在有限时间内连接两个给定的律，所以两个方向都必须学习。:citet:`DeBortoli.Thornton.Heng.ea.2021` 交替拟合前向与后向扩散，而交替的第一轮就是一个扩散模型的训练。
:citet:`Albergo.Boffi.VandenEijnden.2023` 不解桥问题就同时得到两种生成器，ODE 与 SDE。取任意两个分布的样本 $\mathbf x_0$ 与
$\mathbf x_1$，以及一个独立高斯 $\mathbf w$。路径
$a_t\mathbf x_0+b_t\mathbf x_1+c_t\mathbf w$，其中 $c_t$ 在两端为零，其边缘分布可以由一个 ODE 或一族 SDE 生成（习题
:exref:`ex_mdl-score-matching-diffusion-flow-stochastic-interpolants` ，属
:numref:`sec_mdl-flow-matching-transport`）。

### 直耦合与最优耦合

reflow 使其不变的那种配对具有互不相交的直线路径，而在多于一个维度时它不必是最优的。:numref:`sec_mdl-ot-connection` 的例子把高斯云的每一点与其四分之一旋转配对。这些线段永不相交，而在 $W_2^2=0$ 处它们花费 $4$。这个配对有而最优配对没有的是旋转。最优流的速度场是一个梯度
:cite:`Benamou.Brenier.2000`，而使云团绕原点旋转的场不是。

因此 :citet:`Liu.2022` 把速度场限制为梯度 $\nabla\phi_t$，并论证这一受限 reflow 使其不变的配对就是最优配对。这个命题需要的假设比它给出的更多。
:citet:`Hertrich.Chambolle.Delon.2025` 在传输中的云在每个时刻覆盖全空间时证明了它，并给出了云由分离的碎块组成的反例。所以这个限制没有解决
:numref:`sec_mdl-ot-connection` 留下的问题：如何仅凭训练找到一个最优配对。

## 一般动力学与生成流资源

在翻开下面的文献之前先提醒一句：MIT 讲义与课程、Flow Matching Guide，以及两篇流匹配论文，都让时间从噪声（$0$）跑到数据（$1$），而本章的走向恰好相反
(:numref:`fig_mdl-dyn-time-conventions`)。

**书籍与讲义**

- [Nonlinear Dynamics and Chaos — Steven Strogatz](https://www.stevenstrogatz.com/books/nonlinear-dynamics-and-chaos-with-applications-to-physics-biology-chemistry-and-engineering)：关于流、不动点及其稳定性的几何化导论，即 :numref:`sec_mdl-odes-solvers` 的材料。
- [On Neural Differential Equations — Patrick Kidger (2022)](https://arxiv.org/abs/2202.02435)：关于神经 ODE、受控与随机微分方程的书级论著，完整展示了 :numref:`sec_mdl-neural-odes-cnf` 的伴随机制，并对 :numref:`sec_mdl-euler-runge-kutta` 的求解器如何选择给出了建议。
- [Applied Stochastic Differential Equations — Särkkä & Solin](https://users.aalto.fi/~asolin/sde-book/sde-book.pdf)：面向应用的 Itô 演算、SDE 与 Fokker--Planck 方程论著，对应 :numref:`sec_mdl-sdes` 与 :numref:`sec_mdl-fokker-planck-probability-flow`；作者提供了全文 PDF。
- [Stochastic Differential Equations: An Introduction with Applications — Bernt Øksendal](https://link.springer.com/book/10.1007/978-3-642-14394-6)：布朗运动、Itô 积分与存在性理论的严谨参考书，是 :numref:`sec_mdl-sdes` 背后的依托。
- [Numerical Solution of Stochastic Differential Equations — Kloeden & Platen](https://link.springer.com/book/10.1007/978-3-662-12616-5)：Euler--Maruyama、Milstein 及更高阶格式及其强、弱收敛阶的权威参考，对应 :numref:`sec_mdl-sdes` 的仿真部分。
- [An Introduction to Flow Matching and Diffusion Models (MIT 6.S184 lecture notes) — Holderrieth & Erives](https://diffusion.csail.mit.edu/docs/lecture-notes.pdf)：自成一体的讲义，从 SDE 和连续性方程导出扩散与流匹配，是 :numref:`sec_mdl-score-matching-diffusion-flow` 与 :numref:`sec_mdl-flow-matching-transport` 的同伴。

**课程与教程**

- [MIT 6.S184: Generative AI with Stochastic Differential Equations](https://diffusion.csail.mit.edu/)：从第一性原理构建扩散模型的课程、幻灯片与实验，沿着 :numref:`sec_mdl-fokker-planck-probability-flow` 到 :numref:`sec_mdl-flow-matching-transport` 的路线；开放许可。
- [Understanding Diffusion Models: A Unified Perspective — Calvin Luo (2022)](https://arxiv.org/abs/2208.11970)：并排导出扩散的变分视角与基于分数的视角，对应 :numref:`sec_mdl-score-matching-diffusion-flow`。
- [Flow Matching Guide and Code — Lipman et al. (2024)](https://arxiv.org/abs/2412.06264)：关于流匹配的详尽参考，对应 :numref:`sec_mdl-flow-matching-transport`，并配有 [`facebookresearch/flow_matching`](https://github.com/facebookresearch/flow_matching) PyTorch 库。

**奠基论文**

- [Neural Ordinary Differential Equations — Chen et al. (NeurIPS 2018)](https://arxiv.org/abs/1806.07366)：把网络的动力学参数化为一个 ODE 并用伴随方法训练，如同 :numref:`sec_mdl-neural-odes-cnf`。
- [Generative Modeling by Estimating Gradients of the Data Distribution — Song & Ermon (NeurIPS 2019)](https://arxiv.org/abs/1907.05600)：用去噪分数匹配与退火朗之万采样的基于分数的生成，对应 :numref:`sec_mdl-score-matching-diffusion-flow`。
- [Denoising Diffusion Probabilistic Models — Ho, Jain & Abbeel (NeurIPS 2020)](https://arxiv.org/abs/2006.11239)：离散时间的 DDPM 表述，:numref:`sec_mdl-score-matching-diffusion-flow` 把它读作离散化的 SDE。
- [Score-Based Generative Modeling through SDEs — Song et al. (ICLR 2021)](https://arxiv.org/abs/2011.13456)：把分数匹配与扩散统一为前向与反向 SDE，并引入 :numref:`sec_mdl-fokker-planck-probability-flow` 的概率流 ODE。
- [Denoising Diffusion Implicit Models — Song, Meng & Ermon (ICLR 2021)](https://arxiv.org/abs/2010.02502)：:numref:`sec_mdl-score-matching-diffusion-flow` 的确定性采样器，以更少的步数复用训练好的 DDPM。
- [Flow Matching for Generative Modeling — Lipman et al. (ICLR 2023)](https://arxiv.org/abs/2210.02747)：通过回归条件向量场实现免模拟的连续流训练，即 :numref:`sec_mdl-flow-matching-transport` 的方法。
- [Flow Straight and Fast: Rectified Flow — Liu, Gong & Liu (ICLR 2023)](https://arxiv.org/abs/2209.03003)：用于少步采样的直插值路径与 reflow，对应 :numref:`sec_mdl-flow-matching-transport`。

**博客与可视化讲解**

- [Generative Modeling by Estimating Gradients of the Data Distribution — Yang Song](https://yang-song.net/blog/2021/score/)：作者亲自撰写的讲解，把分数匹配、朗之万动力学与 :numref:`sec_mdl-score-matching-diffusion-flow` 的 SDE 图景连接起来，并配有图示。
- [What are Diffusion Models? — Lilian Weng](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/)：从 DDPM 到分数 SDE 与引导的扩散综述，更新至 2024 年，对应 :numref:`sec_mdl-score-matching-diffusion-flow`。
- [Perspectives on Diffusion — Sander Dieleman](https://sander.ai/2023/07/20/perspectives.html)：说明扩散模型如何同时是去噪器、分数估计器、反向 SDE 求解器和流，即 :numref:`sec_mdl-score-velocity-dictionary` 的那本词典。
- [The Annotated Diffusion Model — Hugging Face](https://huggingface.co/blog/annotated-diffusion)：逐行讲解的 DDPM PyTorch 实现，把 :numref:`sec_mdl-score-matching-diffusion-flow` 的数学与可运行代码连接起来。

[Discussions](https://d2l.discourse.group/t/36870)
