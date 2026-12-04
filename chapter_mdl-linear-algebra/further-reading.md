# 延伸阅读
:label:`sec_mdl-linear-algebra-further-reading`

本节将本章发展的线性代数与数值分析、随机矩阵理论以及深度学习应用联系起来，并给出一份涵盖本章核心内容的教材与课程精选清单。如果你的主要兴趣是深度学习，可以先读随机投影、迭代求解器、随机矩阵与可训练深度、草图（sketching）方法，然后直接跳到最后关于低秩注意力和谱范数优化器的两个条目。书中其余部分都不依赖于本节内容。

## 几何与线性映射

### 其他内积：核方法（Kernel Methods）

:numref:`subsec_mdl-nearest-mean` 中的最近均值规则通过一次点积将测试图像与两个类均值进行比较，从而完成分类，这迫使决策边界成为一个平坦的超平面。一旦某个类别是弯曲的或分裂成多个簇，这种简单性就会失效——区分 T 恤和衬衫时就会发生这种情况。核方法（kernel methods）保持完全相同的几何规则，只改变内积本身：我们把 $\mathbf{x}\cdot\mathbf{x}_i$ 替换为相似度函数 $k(\mathbf{x},\mathbf{x}_i)$，它对应于另一个可能无穷维的特征空间中的真实内积。类均值成为该隐藏空间中的均值，每个训练样本都以权重 $k(\mathbf{x},\mathbf{x}_i)$ 投票，所得的边界便可以在原始输入空间中自由弯曲。追问哪些训练点真正需要非零权重，就直接引出了支持向量机。:citet:`Scholkopf.Smola.2002` 在其书的开篇便介绍了这个分类器，并由此构建了核方法的完整理论。

### 随机投影

在 :numref:`sec_mdl-geometry-linear-algebraic-ops` 中我们看到，高维空间 $\mathbb{R}^d$ 中的随机方向彼此几乎正交。令人惊讶的是，这一几何特性让我们能够完全不查看数据就缩减数据集的维度。Johnson--Lindenstrauss 引理 :cite:`Johnson.Lindenstrauss.1984` 保证：对任意 $n$ 个点的集合，乘上一个经过适当缩放、映射到 $k$ 维（$k$ 与 $\varepsilon^{-2}\log n$ 同阶）的随机高斯矩阵后，所有 $\binom{n}{2}$ 个两两距离都会以高概率被保持在 $1\pm\varepsilon$ 的因子之内。与主成分分析（:numref:`subsec_mdl-pca`）不同，随机投影是完全与数据无关的，其目标维度 $k$ 甚至不依赖于环境维度 $d$。因此，当 $d$ 远大于 $\varepsilon^{-2}\log n$ 时，这一技巧收益最大。:citet:`Dasgupta.Gupta.2003` 给出了一个带显式常数的极短证明，而 :citet:`Vershynin.2018` 则把该引理置于随机向量集中现象的更广理论之中。

### 大规模求解线性方程组

在 :numref:`subsec_mdl-numerical-issues` 中，我们通过 LU 分解求解线性方程组，并指出大型稀疏矩阵的逆通常是稠密的。尽管存在病态的最坏情形矩阵，为什么带部分主元消去的高斯消去法在浮点运算中仍然如此可靠？:citet:`Trefethen.Bau.1997` 对这种最坏情形与实际稳定性之间的差距给出了富有启发性的解释，:citet:`Higham.2002` 则提供了权威的舍入误差分析。

在大规模场景下，稀疏求解器从不显式构造 $\mathbf{A}^{-1}$，而且常常完全避免构造稠密的 LU 因子。稀疏直接法会精心地对未知量重新排序，使消去过程引入尽可能少的新非零元。迭代方法更进一步，只通过矩阵–向量乘积 $\mathbf{A}\mathbf{x}$ 来访问矩阵，这与幂迭代（:numref:`subsec_mdl-power-iteration`）非常相似。当 $\mathbf{A}$ 是对称正定矩阵时，:citet:`Hestenes.Stiefel.1952` 提出的共轭梯度法保证在 $\mathbf{A}$ 诱导的范数下，$k$ 步之后的误差至少按因子 $2\bigl((\sqrt\kappa-1)/(\sqrt\kappa+1)\bigr)^k$ 缩减，其中 $\kappa$ 是 :numref:`subsec_mdl-condition-number` 中的条件数。:citet:`Golub.Van-Loan.1996` 完整而详尽地讨论了共轭梯度法及其相关方法。

### 收缩顺序与张量分解

:numref:`subsec_mdl-einsum` 中的 `einsum` 记法给出了对若干张量进行收缩的数学结果，但没有规定两两收缩的执行顺序。这一选择可能带来巨大差别：对 $n\times n$ 矩阵而言，计算 $(\mathbf{A}\mathbf{B})\mathbf{x}$ 大约需要 $n^3$ 次乘法，而 $\mathbf{A}(\mathbf{B}\mathbf{x})$ 只需 $2n^2$。当涉及多个因子时，挑选最廉价的顺序就变成了在加括号方式上的搜索，`np.einsum(..., optimize=True)` 和 `opt_einsum` 包 :cite:`Smith.Gray.2018` 将其自动化了。

低秩近似的思想还可以从矩阵推广到更高阶的张量，但有一个令人清醒的限制。三阶张量可以写成秩一外积 $\mathbf{a}_i\otimes\mathbf{b}_i\otimes\mathbf{c}_i$ 之和（CP 分解），写成一个小核心张量沿每个模式乘一个因子矩阵（Tucker 分解），或者写成三阶核心的链条（:citet:`Oseledets.2011` 的张量列车）。遗憾的是，Eckart--Young 定理那样的漂亮结论对张量一般并不成立：确定 CP 秩是 NP难的，而且给定 CP 秩的最优近似甚至可能不存在。:citet:`Kolda.Bader.2009` 的综述是 CP 与 Tucker 分解及其算法的标准指南。

## 特征值与谱

### 实践中如何计算特征值

对五次及以上的多项式，不存在根的根式表示，因此任何实用的特征值求解器都必须迭代。更糟的是，没有哪个生产级库会构造 :numref:`subsec_mdl-finding-eigenvalues` 中的特征多项式，因为多项式的根对其系数的微小舍入误差可能极其敏感。实际做法是：`eig` 先施加正交相似变换把矩阵化为 Hessenberg 形（第一条次对角线以下全为零），这需要 $O(n^3)$ 次运算；然后运行带位移的 QR 算法：分解 $\mathbf{H}-\mu\mathbf{I}=\mathbf{Q}\mathbf{R}$，构造 $\mathbf{R}\mathbf{Q}+\mu\mathbf{I}$，再重复进行。每一步都是相似变换，因此特征值始终不变，而次对角元逐渐趋于零，对角线上便显露出谱（实矩阵的复共轭对会收敛为 $2\times 2$ 的对角块）。对对称矩阵，Hessenberg 形是三对角的，`eigh` 会利用这一结构获得显著的加速。:citet:`Trefethen.Bau.1997` 从子空间上的幂迭代出发干净利落地推导了 QR 算法，:citet:`Golub.Van-Loan.1996` 则给出了生产级实现的工程细节。

### 伪谱与 Kreiss 矩阵定理

在 :numref:`subsec_mdl-pseudospectra` 中我们看到，对非正规矩阵而言，特征值位于单位圆盘之内并不能阻止 $\|\mathbf{A}^k\|_2$ 出现巨大的瞬态增长。Kreiss 矩阵定理把伪谱的视觉直觉转化为定量界。将 Kreiss 常数定义为 $K(\mathbf{A})=\sup_{|z|>1}(|z|-1)\|(z\mathbf{I}-\mathbf{A})^{-1}\|_2$，该定理对任意 $n\times n$ 矩阵的幂范数最坏情形给出了双侧夹逼：$K(\mathbf{A})\le\sup_k\|\mathbf{A}^k\|_2\le e\,n\,K(\mathbf{A})$。下界可以作为练习在 :numref:`sec_mdl-spectra-in-practice` 中证明；上界则保证伪谱紧贴单位圆盘的矩阵不会经历无界的瞬态增长。:citet:`Trefethen.Embree.2005` 深入发展了这一理论，包括它对流体失稳转变为湍流的经典应用——即使每一个线性化特征值都严格稳定。

### 混合时间与谱隙

在 :numref:`sec_mdl-eigendecompositions` 的两页马尔可夫链中，到平稳分布的距离每一步都缩减为原来的四分之一，因为第二特征值是 $1/4$。一般马尔可夫链需要多少步才能混合？对可逆链，设 $\lambda_\star$ 是除 $1$ 之外所有特征值中模最大的那个。要使与平稳分布的总变差距离进入 $\varepsilon$ 之内，所需步数从上、从下都被 $1/(1-\lambda_\star)$ 的若干倍所界定，其中常数依赖于 $\varepsilon$ 和最小的平稳概率。对懒惰链（即以至少 $1/2$ 的概率停留在当前状态的链），所有特征值都非负，因此 $\lambda_\star$ 就是第二特征值 $\lambda_2$。Cheeger 不等式随即将谱隙 $1-\lambda_2$ 与链的*电导*（conductance，离开任一子集的概率流量相对其平稳质量的最小值）从两侧联系起来。换言之，你可以直接从图的瓶颈读出收敛速度。:citet:`Levin.Peres.2017` 以极高的清晰度呈现了这一理论，以及 :numref:`subsec_mdl-pagerank` 引用自 :citet:`Horn.Johnson.2012` 的那些收敛结果。

### 随机矩阵与可训练深度

在 :numref:`subsec_mdl-jacobian-products` 中我们看到，各层雅可比矩阵的谱半径并不能控制长雅可比乘积的行为。那么，究竟是什么决定了一个非常深的网络能否从初始化出发被训练？:citet:`Saxe.McClelland.Ganguli.2014` 精确求解了深度线性网络的学习动力学，并证明正交初始化的权重使训练时间与深度无关，而缩放的高斯权重会随深度增长使学习变慢。:citet:`Pennington.Schoenholz.Ganguli.2017` 将该分析推广到非线性网络，用自由概率计算了输入–输出雅可比矩阵完整的奇异值分布。他们证明，*动力学等距*（dynamical isometry，即所有奇异值都紧密聚集在 $1$ 附近的情形）可以用正交权重和 $\tanh$ 激活实现，但用 ReLU 不行，并且在这种情形下初始化的网络在大深度时训练得显著更快。

### 训练后权重的谱

:numref:`subsec_mdl-sample-covariance-mp` 的 Marchenko--Pastur 律描述了纯独立噪声矩阵的奇异值谱，而刚初始化的网络其权重矩阵看上去正是如此。:citet:`Martin.Mahoney.2021` 将训练后的神经网络权重谱与这一随机矩阵基线进行比较，观察到训练同时产生了尖锐的离群值和沉重的幂律尾巴。他们把尾部指数解释为隐式自正则化的标志。虽然这种对 Marchenko--Pastur 的偏离在许多架构中一致出现，但在不进行测试数据评估的情况下用尾部指数来给模型质量排序，仍只是经验相关性，而非已证明的定理。

## 截断 SVD 之外的低秩

### 矩阵补全与核范数

电影评分矩阵可能只有百分之几的元素被观测到，而 Eckart--Young 定理（:numref:`subsec_mdl-eckart-young`）要求事先知道整个矩阵。矩阵补全通过最小化 *核范数*（nuclear norm）$\|\mathbf{Z}\|_*=\sum_i\sigma_i$ 来弥合这一差距——它作为矩阵秩的凸替身，正如 $\ell_1$ 范数充当向量稀疏性的替身——并约束其匹配所有已观测元素。:citet:`Candes.Recht.2009` 证明：只要奇异向量在各个坐标上分散开而非集中在少数尖峰上，这一凸优化问题就能以高概率从远少于 $n^2$ 个随机观测元素中精确恢复出底层的低秩矩阵。Soft-Impute :cite:`Mazumder.Hastie.Tibshirani.2010` 通过交替进行填充步骤与奇异值的软阈值化，求解了该问题的带罚项版本。

### CUR 分解与草图方法

尽管截断 SVD 在逼近误差上是最优的，但它的奇异向量混合了所有行与列，难以解释，而且对 $m\times n$ 矩阵做完整 SVD 需要 $O(mn\min(m,n))$ 次运算。CUR 分解则改用数据矩阵中真实的列 $\mathbf{C}$ 和真实的行 $\mathbf{R}$ 构造近似，中间由一个小核心矩阵 $\mathbf{U}$ 连接。在 :numref:`subsec_mdl-eckart-young` 中我们看到，按范数最大挑选列的朴素策略会远逊于截断 SVD。:citet:`Mahoney.Drineas.2009` 展示了如何修复这一点：按*杠杆分数*（leverage scores，即列和行到顶部奇异向量投影长度的平方）采样列与行，就能以高概率将误差控制在 Eckart--Young 误差的一个小常数因子之内。

更一般地说，:numref:`subsec_mdl-spectrum-control` 的随机化值域探测器（randomized range finder）:cite:`Halko.Martinsson.Tropp.2011` 是*草图方法*（sketching）的一个例子：把一个大矩阵乘以一个细长的随机矩阵，再在这个小得多的草图上求解问题。:citet:`Woodruff.2014` 综述了同样的思想如何加速最小二乘与回归：用一个行数远少于原数据集的草图，返回最优解 $1+\varepsilon$ 因子之内的解。

### Adapter 变体

LoRA（:numref:`subsec_mdl-low-rank-updates`）将其低秩更新 $\mathbf{B}\mathbf{A}$ 初始化为 $\mathbf{B}=\mathbf{0}$ 加上随机的 $\mathbf{A}$，这意味着最早的梯度步只能通过与预训练权重无关的一个随机 $k$ 维子空间看到输入。若干变体以简单的方式改变了这一初始化或参数化。PiSSA :cite:`Meng.Wang.Zhang.2024` 将 $\mathbf{B}\mathbf{A}$ 初始化为预训练权重的 rank-$k$ 截断 SVD 并冻结残差，因此微调立即适应原矩阵的主方向。DoRA :cite:`Liu.Wang.Yin.ea.2024` 把每一列权重分解为一个标量幅值和一个单位方向，直接训练幅值，而只把低秩更新施加到方向上。

### 注意力中的低秩

对长度为 $n$ 的序列做自注意力会形成一个 $n\times n$ 的得分矩阵，注意力章节中的若干高效架构用低秩分解替换这个矩阵或其键–值缓存。线性注意力（:numref:`sec_windowed-linear-attention`）把注意力得分表示为特征点积 $\phi(\mathbf{q})\cdot\phi(\mathbf{k})$，将得分矩阵的秩限制在特征维度之内。多头潜在注意力（:numref:`subsec_kv-cache-low-rank`）:cite:`DeepSeek-AI.2024` 通过为每个 token 只存储一个低维潜在向量、而非为每个头分别存储键和值来压缩缓存。Linformer
:cite:`Wang.Li.Khabsa.ea.2020` 从经验观察出发——训练后的注意力矩阵奇异值迅速衰减——沿序列维度把键和值投影到固定长度。

### 其他范数下的最速下降

在 :numref:`subsec_mdl-orthogonalized-updates` 中，我们计算了梯度矩阵的极分解因子 $\mathbf{U}\mathbf{V}^\top$。从几何上看，当步长以谱范数而非欧氏范数度量时，这一矩阵就是最速下降方向。:citet:`Bernstein.Newhouse.2024` 把这一观察转化为审视深度学习优化器的统一视角：关闭各自的移动平均后，Adam 退化为符号下降（$\ell_\infty$ 范数下的最速下降），而 Shampoo 退化为谱范数下的最速下降。由此看来，为每一层选择合适的范数才是核心设计决策，更新规则随之自动确定。建立在这一思想之上的谱范数优化器在 :numref:`sec_muon` 中展开。

## 书籍、课程与笔记

**书籍**

- [Mathematics for Machine Learning](https://mml-book.github.io/)，作者 Deisenroth、Faisal 和 Ong：一本免费教材，其第 2 章（线性代数）、第 3 章（解析几何）和第 4 章（矩阵分解）从机器学习视角覆盖了本章的内容。
- [Introduction to Applied Linear Algebra: Vectors, Matrices, and Least Squares](https://web.stanford.edu/~boyd/vmls/)，作者 Boyd 和 Vandenberghe：一本围绕最小二乘与数据组织的免费书籍，配有幻灯片和代码，与 :numref:`sec_mdl-geometry-linear-algebraic-ops` 和 :numref:`sec_mdl-svd-low-rank` 搭配良好。
- [Introduction to Linear Algebra, 6th ed.](https://math.mit.edu/~gs/linearalgebra/ila6/indexila6.html) 与 [Linear Algebra and Learning from Data](https://math.mit.edu/~gs/learningfromdata/)，作者 Gilbert Strang：围绕列图像和四个基本子空间构建的经典入门教材，以及它那本以 SVD 为中心、面向数据分析与优化的姊妹篇。
- [Linear Algebra Done Right, 4th ed.](https://linear.axler.net/)，作者 Sheldon Axler：一本免费、避开行列式来讲解特征值、算子与谱定理的教材（:numref:`sec_mdl-eigendecompositions`）。
- [Numerical Linear Algebra](https://people.maths.ox.ac.uk/trefethen/text.html)，作者 Trefethen 和 Bau：对条件数、稳定性、QR 以及 `solve`、`eig` 和 `svd` 背后的浮点算法的平易阐述。

**课程与教程**

- [MIT 18.06 Linear Algebra](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/) 与 [MIT 18.065 Matrix Methods in Data Analysis, Signal Processing, and Machine Learning](https://ocw.mit.edu/courses/18-065-matrix-methods-in-data-analysis-signal-processing-and-machine-learning-spring-2018/)，作者 Gilbert Strang：附有讲义和习题集的完整课程。
- [Essence of Linear Algebra](https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab)（作者 3Blue1Brown）与 [Singular Value Decomposition](https://www.youtube.com/playlist?list=PLMrJAkhIeNNSVjnsviglFoY2nXildDCcv)（作者 Steve Brunton）：关于线性映射、行列式、特征向量和 SVD 的可视化讲座。
- [Linear Algebra Review and Reference](https://cs229.stanford.edu/section/cs229-linalg.pdf)（作者 Kolter 和 Do，Stanford CS229）与 [Immersive Linear Algebra](http://immersivemath.com/ila/index.html)（作者 Ström、Åström 和 Akenine-Möller）。

[讨论](https://d2l.discourse.group/t/36856)
