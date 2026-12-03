# 延伸阅读
:label:`sec_mdl-calculus-further-reading`

本章我们在整洁的假设下证明了主要结果，而深度学习实践却常常打破这些假设：ReLU 网络处处是尖角，反向传播记录带（tape）很容易撑爆 GPU 显存，而千维积分无法放在网格上。下面的短注释总结当这些假设不成立时会发生什么，并附上涵盖本章核心材料的教材、课程和教程精选列表。两个话题与日常训练关系直接，值得先读：保守场（conservative fields），它们说明在尖角处反向传播在何种意义上仍然有效；递归检查点（recursive checkpointing），它在长计算中使显存可控。本书其他地方都不依赖本节。

## 尖角处的导数

### 保守场

如 :numref:`sec_mdl-single_variable_calculus` 所示，采用标准约定 $\mathrm{ReLU}'(0)=0$ 会导致一个奇特的怪象：如果把恒等函数写成 $\mathrm{ReLU}(x)-\mathrm{ReLU}(-x)=x$，则反向传播在 $x=0$ 处返回斜率 $0$，这个值既不是真导数，也不是 $x$ 的一个有效子梯度。经典子微分无法解释这种行为，因为其求和法则和链式法则一旦构成函数不再凸就只作为集合包含关系成立。为弥补这一差距，:citet:`Bolte.Pauwels.2021` 引入了 *保守场（conservative fields）*，即按构造遵守链式法则并除零测度集外与普通梯度一致的导数的集合推广。任何在每个尖角处取固定斜率的反向传播都始终返回这样的场中的一个元素。而尖角的例外集为何无害地小呢？由拉达切彻定理 :cite:`Rademacher.1919`，$\mathbb R^n$ 上任何 Lipschitz 函数几乎到处可微，因此 ReLU 网络损失的尖角占据一个零测度集合。

该著作还解决了由这些反向传播值驱动的随机梯度下降是否仍然会收敛这一实践问题。对于由标准神经网络层构建的损失，在假设迭代点有界以及通常的步长和梯度噪声条件下，迭代点收敛到保守场包含零的临界点集合。该保证在精确算术下成立，而在有限精度浮点数中，迭代点实际上会落在尖角上。:numref:`sec_mdl-single_variable_calculus` 报告了这种情况在三种数值精度下出现的频率，依据是 :citet:`Bertoin.Bolte.Gerchinovitz.ea.2021` 的测量及其 2023 年勘误表，并展示 $\mathrm{ReLU}'(0)$ 的选择最终对训练影响有多小。

### 子梯度方法

平滑优化依赖下降引理，它保证沿梯度方向走一小步就能降低目标。不可微函数打破这一保证：在 $|x|$ 的最小值处，有效子梯度 $\tfrac12$ 实际上指向上坡，如 :numref:`sec_mdl-single_variable_calculus` 所示。令人惊讶的是，子梯度方法仍会收敛，因为其分析跟踪的是到极小点的欧氏距离而非目标值本身。在步长递减且满足 $\sum_t\eta_t=\infty$ 与 $\sum_t\eta_t^2<\infty$ 时，目前为止看到的最优目标值收敛到最小值。要获得最优收敛速率需要不同的步数表：对于子梯度范数至多为 $G$ 的凸函数，从距极小点距离 $R$ 处开始，恒定步长 $R/(G\sqrt T)$ 使 $T$ 次迭代的最优点与最小值的差距为 $RG/\sqrt T$。当维数超过 $T$ 时，任何仅依赖子梯度的方法都不能将此速率改善超过一个常数因子 :cite:`Nesterov.2018`。如需对子微分微积分进行系统的展开，包括求和法则成立于等号的精确条件，参见 :citet:`Rockafellar.1970`。

## 向量与矩阵映射的导数

### 向量值映射的平均值定理

在一元情形下，:numref:`sec_mdl-single_variable_calculus` 中的平均值定理保证存在一个中间点 $\xi$ 使得 $f(b)-f(a)=f'(\xi)(b-a)$。很想认为相同的等式也成立于向量值曲线 $\boldsymbol\gamma:\mathbb R\to\mathbb R^n$，但完全不成立。取单位圆 $\boldsymbol\gamma(t)=(\cos t,\sin t)$：在 $t=2\pi$ 处旋转一整圈后，曲线回到起点，故 $\boldsymbol\gamma(2\pi)-\boldsymbol\gamma(0)=\mathbf 0$，然而速度 $\boldsymbol\gamma'(\xi)$ 长度为单位且对任意 $\xi$ 都不为 $\mathbf 0$。在高维中仅存活的是 *平均值不等式*：$\|\boldsymbol\gamma(b)-\boldsymbol\gamma(a)\|\le\sup_\xi\|\boldsymbol\gamma'(\xi)\|\,|b-a|$（Rudin :cite:`Rudin.1976` 的定理 5.19）。幸运的是，:numref:`sec_mdl-multivariable_calculus` 中的泰勒界限不需要向量形式的定理，因为它们将标量损失限制在线段上，一元定理直接适用。

### 矩阵值映射的雅可比矩阵

在 :numref:`sec_mdl-matrix-calculus` 中，我们对标量损失求微分，因此每个梯度方便地与其矩阵变量形状相同。然而，一旦对矩阵值函数相对于矩阵输入求微分，完整导数就成为一个四索引数组。一种保持代数线性和熟悉的标准方法是将两个矩阵都用列堆叠算子 $\operatorname{vec}$ 展平，将四索引张量变为普通的雅可比矩阵。在此展平下，矩阵微分 $d\mathbf F=\mathbf A\,d\mathbf X\,\mathbf B$ 变为 $d\operatorname{vec}\mathbf F=(\mathbf B^\top\otimes\mathbf A)\,d\operatorname{vec}\mathbf X$，而链式法则只需相乘克罗内克积。:citet:`Giles.2008b` 提供了矩阵乘积、逆矩阵、行列式和标准矩阵分解的前向与反向微分规则的便利目录。

## 自动微分

### 最优雅可比累积

如 :numref:`sec_mdl-matrix-calculus` 所示，仅仅改变一系列雅可比矩阵相乘的顺序就可将计算成本改变大约一倍的层宽。对于由 $K$ 个因子组成的直链，找到最便宜的括号化是经典的矩阵链乘问题，动态规划在 $O(K^3)$ 时间内解决。具有分支和跳跃连接的一般计算图打开了一个更大的消元顺序空间：每个中间节点可以通过相乘其入边和出边上的偏导数，以任意顺序消元。找到乘法次数最少的消元顺序被证明是 NP 完全的 :cite:`Naumann.2008`。因此深度学习框架不尝试对消元顺序进行全局优化，而是提供前向模式、反向模式及其组合，模式的选择留给用户。:citet:`Griewank.Walther.2008` 在完全一般性下发展了顶点、边和面消元，并回顾了导数编译器使用的启发式。

### 递归检查点

:numref:`sec_mdl-matrix-calculus-autodiff` 中的一级检查点方案将峰值激活显存降至 $T/s+s$ 个存储状态，在最优块大小 $s$ 处达到 $2\sqrt T$，代价是多一次前向传递 :cite:`Chen.Xu.Zhang.ea.2016`。对于非常长序列或展开的迭代求解器，即使 $O(\sqrt T)$ 显存也可能太大。将同样的想法在每个重新计算片段内部递归应用，将显存全部降至 $O(\log T)$，同时需要 $O(T\log T)$ 重新计算 :cite:`Griewank.1992`。当每一步成本相同时，Griewank 的二项式检查点表对任何固定显存预算都被证明是最优的 :cite:`Griewank.Walther.2008`。在实践中，检查点实用工具对每个标记块实现一级检查点。

:begin_tab:`pytorch`
PyTorch 提供 `torch.utils.checkpoint`。
:end_tab:

:begin_tab:`tensorflow`
TensorFlow 提供 `tf.recompute_grad`。
:end_tab:

:begin_tab:`jax`
JAX 提供 `jax.checkpoint`；嵌套这些块可手动构建递归日程表。
:end_tab:

### 泰勒模式

嵌套 $k$ 次前向模式自动微分以计算 $k$ 阶方向导数是浪费的，因为每次嵌套都会使状态加倍并每个值携带 $2^k$ 个分量。*泰勒模式* 通过用截断幂级数 $a_0+a_1\varepsilon+\cdots+a_k\varepsilon^k$（满足 $\varepsilon^{k+1}=0$）替代双重数来避免这种指数级爆炸。每个初等运算在单次传递中传播所有 $k+1$ 个系数：乘法以 $O(k^2)$ 次运算卷积两个系数序列，$\exp$、$\log$ 和 $\sin$ 等超越函数则遵循相同 $O(k^2)$ 成本的递推 :cite:`Griewank.Walther.2008`。:numref:`sec_mdl-matrix-calculus-autodiff` 中关于在一次前向传递中计算二阶导数的练习是 $k=2$ 的例子。

:begin_tab:`jax`
`jax.experimental.jet` 为任意阶 $k$ 实现了泰勒模式。
:end_tab:

### 前向梯度

反向模式求微分需要存储中间值的记录带，而前向模式避免记录带但每个输入参数需要一次传递。:citet:`Baydin.Pearlmutter.Syme.ea.2022` 绕过两者的成本：运行单次沿高斯随机切线 $\mathbf v\sim\mathcal N(\mathbf 0,\mathbf I)$ 的前向传递，并取 $(\nabla\ell^\top\mathbf v)\,\mathbf v$ 作为随机梯度估计。由于 $\mathbb{E}[\mathbf v\mathbf v^\top]=\mathbf I$，该估计无偏，且对 $n$ 个参数其均方误差为 $(n+1)\|\nabla\ell\|^2$。记录带完全消失，但权衡很尖锐：典型估计误差大约为真梯度范数的 $\sqrt n$ 倍，对小模型尚可接受，却在现代神经网络规模下难以承受。

## 积分

### 勒贝格积分

黎曼积分将定义域划分为区间，这一策略在形变奇特的函数上失效：如 :numref:`sec_mdl-integral_calculus` 所示，有理数的指示函数的带标记和永不趋稳，甚至黎曼可积函数的逐点极限也未必仍黎曼可积。勒贝格的洞见是切片 *值域* 而不是定义域：测量 $f$ 超过每个高度层级的集合的大小，并将这些度量相加。零测度集（如有理数或极坐标中的射线 $\theta=0$）不贡献任何东西，因此有理数的指示函数简洁地积分为 $0$。:numref:`sec_mdl-integral_calculus` 和 :numref:`sec_mdl-expectation-gradients` 都未经证明地引用了该理论中三个常用定理：Fubini–Tonelli、$n$ 维变元公式，以及无界定义域上对积分求微分。三者都依赖单调收敛定理与支配收敛定理，它们规定何时可以将极限与积分互换：若 $f_k\to f$ 逐点且存在单个可积函数 $g$ 使得 $|f_k|\le g$，则 $\int f_k\to\int f$ :cite:`Folland.1999`。

### 准蒙特卡洛

在 :numref:`subsec_mdl-monte-carlo` 中，我们将误差衰减为 $N^{-2/d}$ 的二阶网格与误差与维数无关地按 $N^{-1/2}$ 衰减的蒙特卡洛积分进行比较。然而纯随机样本不可避免地留下偶然的簇与空隙。*低差异* 点集（如 Sobol 序列、Halton 序列和格点规则）被构造得在单位立方体中填充得均匀得多，对有界变差（在 Hardy–Krause 意义下）的被积函数达到 $O(N^{-1}(\log N)^d)$ 的误差。仅作为最坏情况保证，这个界很扫兴：忽略常数，它对于 $d=2$ 要在数千个点之后才低于 $N^{-1/2}$，对于 $d=5$ 则要在 $10^{15}$ 个点之后。在实践中，准蒙特卡洛即使在高维下也经常优于普通蒙特卡洛，通常是因为真实被积函数一次只依赖于少量有效坐标。由于确定性点集没有内置误差条，*随机化准蒙特卡洛* 通过随机平移或打乱点集，使独立复现给出无偏方差估计。:citet:`Owen.2013` 在第 15–17 章中涵盖了确定性和随机化方法。

### 得分与路径式之外的梯度估计器

在 :numref:`sec_mdl-expectation-gradients` 中，我们推导了得分函数和路径式估计器，并使用常数基线降低了得分函数估计器的方差。更复杂的控制变量利用模型本身的结构：REBAR :cite:`Tucker.Mnih.Maddison.ea.2017` 从得分函数估计器中减去连续松弛的路径式梯度并加回其解析期望，在保持估计器对离散随机变量无偏的同时降低方差。连续松弛本身（如 Gumbel-softmax :cite:`Jang.Gu.Poole.2017,Maddison.Mnih.Teh.2017` 与直通估计器 :cite:`Bengio.Leonard.Courville.2013`）提供低方差，但相对于原始离散目标引入了偏差。第三种方法，*测度值导数（measure-valued derivatives）* 将概率密度的导数表达为两个密度的缩放差，并通过从两者采样估计梯度。:citet:`Mohamed.Rosca.Figurnov.ea.2020` 将三个家族统一在单个框架中，并阐明每个方法适用的条件。

## 书籍、课程与教程

**书籍**

- [Mathematics for Machine Learning](https://mml-book.github.io/) by Deisenroth, Faisal, and Ong：第 5 章（“向量微积分”）涵盖梯度、雅可比矩阵和链式法则（用于机器学习，参考 :numref:`sec_mdl-single_variable_calculus` 和 :numref:`sec_mdl-multivariable_calculus`）。
- [Calculus](https://ocw.mit.edu/courses/res-18-001-calculus-fall-2023/) by Gilbert Strang (MIT OpenCourseWare)：一本免费教材，其中关于积分、微积分基本定理与多重积分的章节伴随 :numref:`sec_mdl-integral_calculus`。
- [The Matrix Cookbook](https://archive.org/details/imm3274) by Petersen and Pedersen：矩阵导数恒等式参考表，用于检验由微分法推导出的结果（参考 :numref:`sec_mdl-matrix-calculus`）。
- [Evaluating Derivatives: Principles and Techniques of Algorithmic Differentiation](https://epubs.siam.org/doi/book/10.9780898717761) by Griewank and Walther，以及 [The Art of Differentiating Computer Programs](https://epubs.siam.org/doi/book/10.1137/1.9781611972078) by Naumann：关于前向与反向模式、VJP 与 JVP、检查点以及导数编译器的标准专著（参考 :numref:`sec_mdl-matrix-calculus-autodiff`）。

**课程与教程**

- [Essence of Calculus](https://www.3blue1brown.com/topics/calculus) by 3Blue1Brown，[Single Variable Calculus (18.01SC)](https://ocw.mit.edu/courses/18-01sc-single-variable-calculus-fall-2010/)，以及 [Multivariable Calculus (18.02SC)](https://ocw.mit.edu/courses/18-02sc-multivariable-calculus-fall-2010/) 均在 MIT OpenCourseWare 上。
- [Matrix Calculus for Machine Learning and Beyond (18.S096)](https://ocw.mit.edu/courses/18-s096-matrix-calculus-for-machine-learning-and-beyond-january-iap-2023/) by Edelman and Johnson (MIT OCW)，[The Matrix Calculus You Need For Deep Learning](https://explained.ai/matrix-calculus/) by Parr and Howard，以及 [matrixcalculus.org](https://www.matrixcalculus.org/) by Laue, Mitterreiter, and Giesen。
- [Calculus on Computational Graphs: Backpropagation](https://colah.github.io/posts/2015-08-Backprop/) by Christopher Olah，[Automatic Differentiation in Machine Learning: a Survey](https://www.jmlr.org/papers/volume18/17-468/17-468.pdf) by Baydin 等，JAX 文档中的 [The Autodiff Cookbook](https://docs.jax.dev/en/latest/notebooks/autodiff_cookbook.html) 与 [Autodidax](https://docs.jax.dev/en/latest/autodidax.html)（参考 :numref:`sec_mdl-matrix-calculus-autodiff`），以及 Mohamed 等人的 [Monte Carlo Gradient Estimation in Machine Learning](https://jmlr.org/papers/v21/19-346.html)，涵盖得分函数（REINFORCE）估计器、路径式重参数化与控制变量方差缩减（参考 :numref:`sec_mdl-expectation-gradients`）。

[Discussions](https://d2l.discourse.group/t/36858)
