# 延伸阅读
:label:`sec_mdl-optimization-further-reading`

本节把视野扩展到本章之外，其中各主题的紧迫程度并不相同。有五个主题与训练神经网
络直接相关，因此我们将其放在最前面，置于各自的小节之下：稳定边缘、迭代平均、插
值、Fisher  矩阵，以及鞍点方法。其余主题来自经典优化与数值分析，其后是一般性的
教材、课程与综述；:numref:`sec_optimization-further-reading`  则综述了训练的实
践层面。书中其余内容均不依赖本节，读者可以放心地选读。





## 梯度方法

### 在稳定边缘处的自稳定

当你用全批量梯度下降训练神经网络时，会出现一件令人惊讶的事情：损失的锐度（其最
大的  Hessian  特征值）会攀升到稳定性极限  $2/\eta$，然后就在该极限附近徘徊，
而不是发散  :cite:`Cohen.Kaur.Li.ea.2021`。
:numref:`subsec_mdl-edge-of-stability`  中的二次模型解释了这一行为的前一半，说
明了为什么一旦锐度越过  $2/\eta$，最高特征模态就会增长；然而纯粹的二次模型预测
无界的发散，无法解释是什么把锐度拉了回来。:citet:`Damian.Nichani.Lee.2023`  通
过在  Taylor  展开中多保留一项——沿最高特征向量的三次项——解开了这个谜。一旦沿该
方向的振荡建立起来，这一三次耦合便推动迭代点沿着锐度自身的梯度方向移动，从而把
锐度重新压回  $2/\eta$  之下，让振荡衰减，直到循环再次重复。若没有三次项，振荡
将不受约束地持续增长。






### 最优多项式与共轭梯度

考虑最小化二次型  $f = \tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$，其特征值
落在  $[\mu, L]$  内，且极小点为  $\mathbf{0}$。任何第  $k$  步停留在迄今所见
梯度张成空间内的一阶方法，产生的迭代点都形如 
$\mathbf{x}_k = p_k(\mathbf{A})\mathbf{x}_0$，其中  $p_k$  是次数至多为  $k$、
满足  $p_k(0) = 1$  的多项式。这样看来，在二次型上设计快速梯度方法等价于选择一
个在区间  $[\mu, L]$  上尽可能小的多项式。在整个区间上取得最小最大值的多项式是
一个缩放  Chebyshev  多项式，其峰值等于 
$2\rho^k/(1 + \rho^{2k}) \approx 2\rho^k$，与重球法（heavy   ball）出现的收缩
因子  $\rho = (\sqrt\kappa - 1)/(\sqrt\kappa + 1)$  完全相同（
:numref:`subsec_mdl-momentum-acceleration`）。当维度  $d$  远大于  $k$  时，特
征值可能散布于整个区间，因此该族中没有任何方法能超越这一最坏情况速率。共轭梯度
法在实践中表现得还要更好：它在每一步都会自动找出针对*实际*矩阵  $\mathbf{A}$  
和起点  $\mathbf{x}_0$  最小化  $f$  的多项式，完全无需知道  $\mu$  或  $L$，
且在精确算术下至多  $d$  步后终止。:citet:`Nocedal.Wright.2006`（第  5  章）同
时推导了标准方法及其预条件变体。







### 由半定规划证明的速率

手工证明紧致的收敛速率是出了名的精细。我们在 
:numref:`subsec_mdl-convergence-rates`  中的手工证明得到了每步  $1 - \mu/L$  
的收缩因子，而那一节引用的精确因子是  $(1 - \mu/L)^2$，它把所需步数砍半。这一
更紧的界来自一种称为*性能估计*（performance   estimation）的技术。
:citet:`Drori.Teboulle.2014`  不是靠手工寻找巧妙的代数技巧，而是把算法在所有 
$L$ -光滑凸函数上的最坏性能转化为对其迭代点与梯度的  Gram  矩阵（所有两两内积
的表）上的一个优化问题。对该问题加以界定会得到一个小型半定规划，其对偶解会逐字
给出一份可由人工核查的证明。:citet:`Taylor.Hendrickx.Glineur.2018`  正是以这种
方式得到了平方因子。从控制论的角度出发，:citet:`Lessard.Recht.Packard.2016`  
把梯度视为仅受  $\mu$  和  $L$  约束的线性动力系统中的一个未知非线性环节，用规
模不随步数增长的半定规划来证明收敛速率。值得注意的是，同一套机制也能揭示反例：
他们正是这样发现了重球法不收敛的那个函数（
:numref:`subsec_mdl-momentum-acceleration`）。








## 随机方法与自适应方法

### 带常数步长的平均

正如  :numref:`subsec_mdl-stochastic-gradients`  所见，常数步长的  SGD  会稳定
在一个与步长  $\eta$  成正比的噪声底板上。随时间缩小  $\eta$  可以消除该底板，
但也会减慢后期的进展，并使调度对调参十分敏感。对迭代点取平均提供了一条更干净的
出路：各次迭代点仍在极小点附近跳动，而其滑动平均抵消了零均值噪声。
:citet:`Polyak.Juditsky.1992`  证明，对以慢于  $1/k$  的速度衰减的步长得到的迭
代点取平均即可达到渐近最优的协方差。对于最小二乘，:citet:`Bach.Moulines.2013`
 更进一步证明了*常数*步长已经足够：平均后的迭代点在处理  $n$  个样本后达到 
$1/n$  量级的误差，即便没有强凸性也如此。





### 插值

经典的随机优化假设各个训练样本在最优值处把参数拉向相互冲突的方向，从而造成不可
避免的噪声底板。现代过参数化的神经网络常常运行在一个截然不同的情形中：当模型精
确拟合每个训练样本时，每个逐样本梯度在极小点处都为零。此时噪声底板消失，在强凸
损失上，常数步长的  SGD  无需任何方差削减即可线性收敛（
:numref:`sec_mdl-variance-reduction`）。:citet:`Ma.Bassily.Belkin.2018`  分析
了最小二乘的这一插值情形，并找出了临界批量大小，超过它之后更大的小批量便不再加
速训练；有趣的是，该阈值由逐样本曲率与全批量曲率之比决定，而不是由梯度噪声决
定。在一种相关的*强增长条件*（strong   growth   condition）下——梯度方差按全梯
度的平方范数成比例缩减——SGD  甚至可以被加速到与动量法相当的速率 
:cite:`Vaswani.Bach.Schmidt.2019`。






### Fisher 矩阵与 Gauss–Newton 矩阵

K-FAC（:numref:`subsec_mdl-preconditioning-ladder`）这类二阶近似旨在逼近 
Fisher  信息矩阵  $\mathbf{F} = \mathbb{E}[\nabla\log p\,\nabla\log p^\top]$，
其中期望从模型自身的预测分布中抽取标签 
:cite:`Amari.1998,Martens.Grosse.2015`。对于  softmax  交叉熵和平方误差等标准
损失，$\mathbf{F}$  与  Gauss–Newton  矩阵 
$\mathbf{J}^\top\mathbf{H}_{\mathrm{out}}\mathbf{J}$  重合，其中 
$\mathbf{H}_{\mathrm{out}}$  是损失关于网络输出的  Hessian。更一般地，只要网络
输出参数化了一个指数族似然的自然参数，该恒等式就成立（
:numref:`sec_mdl-exponential-family`）。实践中的一个常见陷阱是代入*经验*  
Fisher，它是对真实数据集标签、而非从模型采样，平均同样的外积。它计算起来更便
宜，在代码库中也常被标为  "Fisher"，但一般而言它既不等于真正的  Fisher，也不等
于  Gauss–Newton  矩阵  :cite:`Martens.2020`。






### 镜像下降

在  AdaGrad（:numref:`subsec_mdl-per-coordinate`）的度量视角中，步长是在二次欧
氏范数下度量的。这种几何适用于  $\mathbb{R}^d$  这类无约束空间，其中所有方向看
起来都一样；但在概率单纯形上就显得别扭了：坐标必须保持非负且和为一，乘性更新要
自然得多。镜像下降通过把梯度步的邻近形式中的平方距离 
$\tfrac12\|\mathbf{x} - \mathbf{y}\|^2$  替换为  Bregman  散度 
$D_\phi(\mathbf{x}, \mathbf{y}) = \phi(\mathbf{x}) - \phi(\mathbf{y}) - \nabla\phi(\mathbf{y})^\top(\mathbf{x} - \mathbf{y})$，
来调整梯度下降的几何  :cite:`Nemirovski.Yudin.1983,Beck.Teboulle.2003`。取 
$\phi$  为负熵会把更新变成指数梯度规则 
$x_i \leftarrow x_i e^{-\eta g_i} / \sum_j x_j e^{-\eta g_j}$。当梯度逐坐标有
界时，这一选择把  :numref:`subsec_mdl-per-coordinate`  中定义的遗憾在  $d$  维
单纯形上从投影梯度下降的  $\sqrt{d}$  缩放改进到温和得多的  $\sqrt{\log d}$。






## 约束与对偶

### 鞍点方法

我们在拉格朗日对偶（:numref:`subsec_mdl-strong-duality`）中遇到的鞍点，也会作
为两人博弈的均衡直接出现，包括  GAN  训练（:numref:`sec_basic_gan`）。遗憾的
是，对一方做同时梯度下降、对另一方做梯度上升的天真策略表现很差：在简单的双线性
博弈  $xy$  上，对任何正步长它都会从鞍点向外螺旋（练习 
:exref:`ex_mdl-lagrangian-duality-descent-ascent`）。外梯度（extragradient）方
法通过向前窥探一步来打破这种螺旋：它先走一步试探步，在该前瞻点求梯度，然后从原
始迭代点出发应用该梯度。在梯度为  Lipschitz  的凸–凹问题上，其平均迭代点以 
$O(1/k)$  的速率收敛  :cite:`Nemirovski.2004`。乐观方法以一半的梯度开销取得类
似的稳定效果，它复用上一步的梯度作为试探梯度的廉价替身，这一思想被 
:citet:`Daskalakis.Ilyas.Syrgkanis.ea.2018`  成功地应用于稳定  GAN  训练。







### 问题类与内点法

我们在  :numref:`subsec_mdl-worked-duals`  中手工求解的对偶问题是二次规划，它
位于凸优化类的一个标准嵌套层级之中：线性规划、二次规划、二阶锥规划与半定规划。
现代内点法以多项式时间把所有这些类求解到高精度。它们不直接处理不等式 
$g_i(\mathbf{x}) \le 0$，而是向目标加入一个光滑的对数障碍 
$-\tfrac1s\sum_i \log(-g_i(\mathbf{x}))$，并随着  $s$  增大追踪无约束极小点，
描绘出通向边界的*中心路径*。在这条路径的每一点上，量 
$-1/(s\,g_i(\mathbf{x}))$  自动构成对偶可行乘子，对  $m$  个约束给出  $m/s$  
的对偶间隙证书。这为我们曾在  :numref:`sec_mdl-lagrangian-duality`  中手工建立
的最优性证书提供了一个自动化版本 
:cite:`Boyd.Vandenberghe.2004,Nesterov.2018`。





### 算子分裂与 ADMM

:numref:`subsec_mdl-proximal-operators`  的近端梯度步处理的是光滑损失加单个简
单的非光滑惩罚。许多结构化问题则具有复合形式 
$\min_{\mathbf{x}} f(\mathbf{x}) + h(\mathbf{A}\mathbf{x})$，其中两项都是凸的
且可能非光滑；其  Fenchel  对偶为 
$\max_{\mathbf{y}} -f^*(-\mathbf{A}^\top\mathbf{y}) - h^*(\mathbf{y})$  
:cite:`Rockafellar.1970`。为了解耦这两项、使各项可被分别处理，我们引入辅助变量
  $\mathbf{z} = \mathbf{A}\mathbf{x}$，并向拉格朗日函数加入二次惩罚 
$\tfrac{\tau}{2}\|\mathbf{A}\mathbf{x} - \mathbf{z}\|^2$。交替地先对 
$\mathbf{x}$  极小化，再对  $\mathbf{z}$  极小化（它归结为对  $h$  的一个近端
步），最后对  $\mathbf{y}$  走一个对偶上升步，就得到交替方向乘子法（ADMM），它
对每个  $\tau > 0$  都收敛。:citet:`Boyd.Parikh.Chu.ea.2011`  展示了这种分裂如
何自然地把大规模优化问题分布到多台机器上，而  :citet:`Parikh.Boyd.2014`  为常
见正则项与约束提供了一个随手可查的闭式近端算子目录。





### Frank–Wolfe 方法

投影梯度下降要求每次迭代都投影到约束集上。对箱子或  $\ell_2$  球而言这毫不费
力，但在核范数球（奇异值之和至多为给定界的矩阵）上，一次投影的代价就是一次完整
  SVD。Frank–Wolfe  方法  :cite:`Frank.Wolfe.1956`  则完全避免投影：它改为在约
束集上最小化目标的一个线性近似，即求 
$\mathbf{s}_k = \operatorname{argmin}_{\mathbf{s} \in C} \nabla f(\mathbf{x}_k)^\top\mathbf{s}$，
并取凸组合 
$\mathbf{x}_{k+1} = (1 - \gamma_k)\mathbf{x}_k + \gamma_k\mathbf{s}_k$，其中步
长  $\gamma_k = 2/(k + 2)$。在核范数球上，该线性子问题只需要梯度的最高奇异向量
对；在概率单纯形上，它归结为找出单个最小的坐标。该方法在直径为  $D$  的集合上
以  $O(LD^2/k)$  的速率收敛，而且作为附赠，量 
$\nabla f(\mathbf{x}_k)^\top(\mathbf{x}_k - \mathbf{s}_k)$  在每一步都无需额外
计算地给出  $f(\mathbf{x}_k) - f^\star$  的一个上界  :cite:`Jaggi.2013`。






## 浮点数

### 概率化的舍入误差分析

:numref:`subsec_mdl-catastrophic-cancellation`  中的最坏情况求和界随  $n$  项
顺序相加以  $nu$  线性增长，但实践中测得的舍入误差通常小得多。原因在于最坏情况
分析假设每个舍入误差都朝同一对抗方向推进。:citet:`Higham.Mary.2019`  则把各个
舍入误差建模为独立的、零均值的随机变量，证明了以高概率成立的  $\sqrt{n}\,u$  
量级的界，与实验中通常看到的随机游走式抵消相吻合。同样重要的是，他们的分析澄清
了乐观的  $\sqrt{n}\,u$  行为何时失效：只要舍入误差强相关就会失效，比如那一小
节中  $10^7$  份  $0.1$  的求和，其中长串的加法全都向同一方向舍入。







### 增长因子与迭代精化

在  :numref:`subsec_mdl-conditioning-revisited`  中，我们注意到带部分主元的 
LU  分解在实践中是向后稳定的。严格地说，其向后误差由一个  $n$  的低次多项式乘
以  $\rho_n u$  所界定，其中*增长因子*   $\rho_n$  度量消元过程中产生的最大中
间元素与  $\mathbf{A}$  的最大元素之比。在最坏情况下，Wilkinson  著名的病态矩
阵会把  $\rho_n$  一直推到  $2^{n-1}$。然而对真实计算中遇到的几乎所有矩阵，
$\rho_n$  都保持适中；而如果你需要一个铁定的保证，QR  分解能以大约两倍的算术代
价完全消除指数增长  :cite:`Higham.2002,Trefethen.Bau.1997`。为了不必处处支付双
精度的代价就能恢复高精度，混合精度迭代精化用  fp32  廉价地对  $\mathbf{A}$  分
解，用  fp64  计算残差，再用低精度因子求解校正量；
:numref:`sec_mdl-numerical-stability-conditioning`  的最后一道练习恰好确定了在
这一基本循环停滞之前  $\mathbf{A}$  可以病态到什么程度。把低精度因子改用作 
GMRES（一种求解一般线性系统的迭代法）内部的预条件子，则能把混合精度精化推进到
病态得多的矩阵  :cite:`Carson.Higham.2018`。








## 一般优化资源

**图书**

- [Convex Optimization — Boyd & Vandenberghe](https://web.stanford.edu/~boyd/cvxbook/)：凸集与凸函数、对偶以及内点法，附免费 [PDF](https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf)；是 :numref:`sec_mdl-convexity`、:numref:`sec_mdl-constrained-optimization-duality` 与 :numref:`sec_mdl-lagrangian-duality` 的参考书。
- [Numerical Optimization — Nocedal & Wright (2nd ed., Springer)](https://doi.org/10.1007/978-0-387-40065-5)：线搜索、信赖域、拟牛顿与共轭梯度方法，以及约束优化，比 :numref:`sec_mdl-gradient-based-optimization`、:numref:`sec_mdl-curvature-methods` 与 :numref:`sec_mdl-constrained-optimization-duality` 更深入。
- [Lectures on Convex Optimization — Nesterov (2nd ed., Springer)](https://doi.org/10.1007/978-3-319-91578-4)：复杂度界与加速一阶方法，包含 :numref:`sec_mdl-gradient-based-optimization` 与 :numref:`sec_mdl-convexity` 所引用的一般性证明。
- [Optimization for Data Analysis — Wright & Recht (Cambridge, 2022)](https://www.cambridge.org/core/books/optimization-for-data-analysis/C02C3708905D236AA354D1CE1739A6A2)：面向数据分析的梯度方法、加速方法、随机方法与坐标方法，是 :numref:`sec_mdl-gradient-based-optimization` 至 :numref:`sec_mdl-adaptive-stochastic-methods` 的伴侣读物。
- [Accuracy and Stability of Numerical Algorithms — Higham (2nd ed., SIAM)](https://doi.org/10.1137/1.9780898718027)：舍入误差分析、求和，以及线性系统与最小二乘的条件数（:numref:`sec_mdl-numerical-stability-conditioning`）。
- [Mathematics for Machine Learning — Deisenroth, Faisal & Ong](https://mml-book.github.io/)：关于梯度下降、约束优化与凸性的免费且自成一体的章节。

**课程与视频讲座**

- [Stanford EE364a: Convex Optimization I — Boyd](https://web.stanford.edu/class/ee364a/)：Boyd & Vandenberghe 教材的幻灯片、作业与软件，附 [2023 年课程视频](https://www.youtube.com/playlist?list=PLoROMvodv4rMJqxxviPa4AmDClvcbHi6h)（:numref:`sec_mdl-convexity`、:numref:`sec_mdl-lagrangian-duality`）。
- [CMU 10-725: Convex Optimization — Tibshirani](https://www.stat.cmu.edu/~ryantibs/convexopt/)：面向机器学习的幻灯片与课堂记录笔记，涵盖次梯度、近端方法与随机方法、对偶以及 ADMM，附 [2016 年秋季课程视频](https://www.youtube.com/playlist?list=PLjbUi5mgii6AVdvImLB9-Hako68p9MpIC)（:numref:`sec_mdl-stochastic-gradient-methods`、:numref:`sec_mdl-constrained-optimization-duality`、:numref:`sec_mdl-lagrangian-duality`）。

**教程、笔记与综述**

- [Why Momentum Really Works — Goh (Distill)](https://distill.pub/2017/momentum/)：动量法在凸二次型上的交互式图示（:numref:`subsec_mdl-momentum-acceleration`）。
- [Optimization Methods for Large-Scale Machine Learning — Bottou, Curtis & Nocedal](https://arxiv.org/abs/1606.04838)：大规模学习中随机梯度方法的理论（:numref:`sec_mdl-stochastic-gradient-methods`）。
- [An overview of gradient descent optimization algorithms — Ruder](https://www.ruder.io/optimizing-gradient-descent/)：把动量法、Nesterov 加速、AdaGrad、RMSProp 与 Adam 并列对照（:numref:`sec_mdl-adaptive-stochastic-methods`）。
- [What Every Computer Scientist Should Know About Floating-Point Arithmetic — Goldberg](https://doi.org/10.1145/103162.103163)：IEEE 格式、舍入与消去（:numref:`sec_mdl-numerical-stability-conditioning`）。
- [Optimization (Chapter 5), Patterns, Predictions, and Actions — Hardt & Recht](https://mlstory.org/optimization.html)：对监督学习中优化的简明叙述（:numref:`sec_mdl-gradient-based-optimization`、:numref:`sec_mdl-stochastic-gradient-methods`）。

[讨论](https://d2l.discourse.group/t/36861)
