# 延伸阅读
:label:`sec_mdl-probability-statistics-further-reading`

本节末尾的清单汇集了与本章所讲内容配套的书籍和课程。我们先来看本章略去了
哪些内容。按照本章的顺序，每条简短条目都从我们讲过的方法的一处局限出发，
说明文献是如何越过它的。其中有两个想法——保形预测（conformal prediction）与
置信序列（confidence sequence）——在实践中立即可用，它们能在真实实验的杂乱
条件下修补 :numref:`sec_mdl-statistics` 的区间与检验。另一些想法，例如 VC
维，主要具有理论意义；还有一些，比如梯度噪声是否真的重尾，至今仍有激烈争论。
书中后续内容不依赖本节，因此不妨把它当作一张供进一步探索的地图。

## 概率模型

我们从对分布讨论的三项扩展开始：一类在离散与连续之间悄然游走的微妙分布、
方差无穷时平均值的极限律，以及当各选项看起来相似时 softmax 的一个经典怪癖。

### 既无原子也无密度的分布

在 :numref:`sec_mdl-random_variables` 中，我们指出具有密度的随机变量没有点质量
（原子），并把每个分布都当作离散的、带密度的连续的，或二者的混合。出人意料
的是，反过来并不成立：没有原子并不足以保证存在密度。要看清原因，可以用只含
数字 $0$ 和 $2$ 的 $3$ 进制在 $[0, 1]$ 中构造一个随机数，每一位都借助公平硬币独立
选取。它的累积分布函数处处连续，因而没有任何单点承载正概率，然而它的全部质量
都落在总长度为零的 Cantor 集上。没有任何密度函数能在长度为零的集合上积分到 $1$。

*Lebesgue 分解*补全了这一分类：实数轴上的每个概率分布都是三部分的混合——离散
部分、带密度的部分，以及像 Cantor 分布那样的*奇异连续*部分。拥有密度恰好等价
于关于长度*绝对连续*，此时 Radon--Nikodym 定理给出该密度。
:citet:`Billingsley.1995` 在这一测度论基础上展开概率论，其中期望成为关于该分布
的单一积分，而本章中的求和与积分则只是两个特例。

### 重尾与稳定律

正如 :numref:`sec_mdl-random_variables` 所指出的，独立 Cauchy 样本的平均值具有
完全相同的 Cauchy 分布，而练习 :exref:`ex_mdl-random-variables-heavy-tail-averages`
表明，幂律尾变量的平均值收敛得远比熟悉的 $1/\sqrt{n}$ 速率慢。如果它们不趋近
高斯分布，那会收敛到什么？当尾部 $P(|X| > x)$ 按 $x^{-\alpha}$ 衰减且
$0 < \alpha < 2$ 时，方差为无穷，适当中心化后按 $n^{1/\alpha}$（而非 $\sqrt{n}$）
缩放的和会收敛到*$\alpha$-稳定*律。Cauchy 分布是 $\alpha = 1$ 的对称稳定律，而
高斯分布位于边界 $\alpha = 2$。:citet:`Gnedenko.Kolmogorov.1954` 发展了这些
极限律的经典理论。

在深度学习中，重尾在两处引起了关注：小批量梯度噪声，被
:citet:`Simsekli.Sagun.Gurbuzbalaban.2019` 建模为 $\alpha$-稳定分布；以及训练后
权重矩阵的特征值谱 :cite:`Martin.Mahoney.2021`。不过要保留一分怀疑：这类经验
论断都依赖于估计尾部指数 $\alpha$，而这些估计会随着观察尾部的远近发生剧烈变化。

### 选择模型与无关备选项

在 :numref:`subsec_mdl-softmax-origins` 中，我们通过给每个选项的得分加上独立的
Gumbel 噪声推导出了 softmax。这种独立性带来一个后果：任意两个选择之间的几率比
$p_i / p_j = e^{z_i - z_j}$ 会忽略菜单上的其他所有选项。一旦两个选项近乎重复，
该性质就会失效。设想一位通勤者在开车与乘坐红色公交之间平均分配。如果城市新增
一辆完全相同的蓝色公交，通勤者仍应有一半时间开车，并把剩下的一半分给两辆公交。
然而在 softmax 下，三个选项都会得到概率 $\tfrac{1}{3}$。

允许相似选项的噪声相关（例如在嵌套 logit 模型，或带相关高斯噪声的 probit 模型
中），可以让汽车的概率保持在 $\tfrac{1}{2}$ 附近，代价是失去闭式选择概率。
:citet:`McFadden.1974` 从 Gumbel 噪声推导出 logit，并把这一限制——即 Luce 的
*无关备选项独立性*——标为其核心建模局限。

## 估计与检验

:numref:`sec_mdl-statistics` 的置信区间与假设检验依赖三项便利：高斯近似、已知
的误差模型，或在看到数据之前就固定好的样本量。下面三个主题分别说明，当我们
放弃其中一根拐杖时会发生什么。

### 更好的自助法区间

:numref:`sec_mdl-statistics` 中简单的百分位自助法会继承重采样估计中的任何偏差
或偏斜，因此在样本量小或统计量偏斜时，其实际覆盖率可能明显低于名义水平。两种
改进能弥合大部分差距。*学生化*（studentized）自助法重采样的是自归一化枢轴量
$(\hat\theta^* - \hat\theta)/\widehat{\textrm{se}}^*$，而不是 $\hat\theta^*$ 本身；
*BCa*（偏差校正与加速）区间则移动百分位切点，以同时考虑偏差以及标准误随
$\theta$ 变化的方式。对于单侧区间，两种改进都把覆盖误差从 $1/\sqrt{n}$ 阶降到
$1/n$ 阶 :cite:`Hall.1992`。在数千个测试样本上报告准确率时你很少需要它们，但在
小型评估集或错误率之比上，它们立刻就能带来回报。:citet:`DiCiccio.Efron.1996`
对这些方法给出了清晰的综述。

### 保形预测

训练好的神经网络交给我们一个点预测，但除非我们愿意假设参数化的误差模型，否则
它不会给出有覆盖率保证的预测区间。*分裂保形预测*（split conformal prediction）
完全绕开了建模假设。用 $n$ 个留出的校准点，我们为模型对每个点的偏差打分，例如
用残差 $|y - f(\mathbf{x})|$。对于新输入，我们返回所有得分不超过第
$\lceil(n+1)(1-\alpha)\rceil$ 小校准得分的标签。

只要校准点与测试点可交换，所得预测集就以至少 $1 - \alpha$ 的概率包含真实标签，
且对*任意*模型与*任意*数据分布都成立。其证明使用了置换检验背后的同一种对称性：
在可交换性下，测试得分在全部 $n + 1$ 个得分中的秩是均匀分布的。实践中有个需要
注意的地方：该保证是在输入上平均成立的，而不是对每个单独输入条件成立。
:citet:`Vovk.Gammerman.Shafer.2022` 发展了完整理论，
:citet:`Angelopoulos.Bates.2023` 则提供了一份易于上手的教程，附有用于分类和
回归的代码。

### 置信序列

:numref:`sec_mdl-statistics` 的 $z$ 检验假定你在看任何一个结果之前就选定了样本
量 $n$。相反，如果你在每个批次后偷看一次正在进行的实验，并在 $p < 0.05$ 的
那一刻停止，那么只要看得足够久，误报几乎必然发生。练习
:exref:`ex_mdl-statistics-peeking` 构造了一个高斯混合鞅检验，无论你查看多少次都
保持有效。*置信序列*把这一想法推广为完整的区间，它们在每个样本量 $n$ 处同时
成立，且适用于任意有界或次高斯数据，而非单一参数模型。为此付出的代价是区间更宽，
不过对于最锐利的边界，额外宽度增长得极为缓慢，仅为 $\sqrt{\log\log n}$ 量级。
:citet:`Howard.Ramdas.McAuliffe.ea.2021` 由非负上鞅构造这些序列，
:citet:`Johari.Koomen.Pekelis.ea.2017` 则描述了始终有效的 $p$ 值如何被部署在
一个商业 A/B 测试平台中。

## 后验计算

在 :numref:`sec_mdl-bayesian-computation` 中，我们只在双参数后验上使用了一条
马尔可夫链，即随机游走 Metropolis 算法。真实的贝叶斯模型有数千乃至数百万个参数，
这需要更锐利的采样器和可扩展的近似方法。

### Gibbs 采样与哈密顿蒙特卡罗

随机游走 Metropolis（:numref:`sec_mdl-bayes-mcmc`）需要在每个方向上调节提议
尺度，并以微小的扩散步伐缓慢前进。当后验是高维或高度相关时，链会把大部分时间
浪费在来回游荡上。*Gibbs 采样*通过从其精确的条件分布逐个坐标更新，避免了提议
调节，因此每一步都被接受；问题在于这些条件分布必须易于采样，而且坐标间的强相关
仍会拖慢它 :cite:`Geman.Geman.1984`。

*哈密顿蒙特卡罗*（Hamiltonian Monte Carlo）采用更具物理色彩的做法：它把
$-\log\tilde{p}$ 视为势能，注入随机动量，并用梯度模拟由此产生的轨迹许多步。
由于动力学几乎守恒能量，单次提议可以滑过很远的后验区域，同时仍以高概率被接受。
:citet:`Neal.2011` 对该方法及其调节给出了清晰的介绍，
:citet:`Hoffman.Gelman.2014` 则用 No-U-Turn Sampler 自动确定轨迹长度，后者成为
Stan 背后的默认引擎。

### 神经网络的后验

:numref:`sec_mdl-bayesian-computation` 中的每个算法都在每一步对整个数据集计算
完整的对数联合项，而 Laplace 近似需要存储并求逆一个 $d \times d$ 的 Hessian
矩阵。对于拥有数百万参数和数百万训练样本的神经网络，这两者都不可行。*随机梯度
Langevin 动力学*通过代入小批量梯度和不断缩小的步长，改造了练习
:exref:`ex_mdl-bayesian-computation-mala` 中未经调整的 Langevin 更新，以每步与
普通 SGD 相同的代价换掉了 Metropolis 接受检验 :cite:`Welling.Teh.2011`。
Laplace 近似则以另一种方式扩展：只保留曲率中信息量最大的切片——每层一个
Kronecker 因子化块，或仅最后一层的 Hessian。
:citet:`Daxberger.Kristiadi.Immer.ea.2021` 表明，这些轻量近似常常以极小的计算
代价达到昂贵得多的贝叶斯方法的效果。

## 集中与学习理论

下面前两个主题把 :numref:`sec_mdl-concentration-generalization` 与
:numref:`sec_mdl-generalization-bounds` 的工具推广到简单平均值与 Rademacher
复杂度之外。后两个主题则接续我们理论各节收尾时留下的谜题：如何为算法实际找到的
特定解证明保证，而不是为其假设类中最坏的那个函数证明保证。

### 有界差分与 Lipschitz 函数

:numref:`sec_mdl-concentration-generalization` 中的 Chernoff 方法依赖于独立项
之和。我们关心的许多量——例如整个模型类上真实风险与经验风险之间的最大差距——
依赖独立输入，却不是简单的和。*McDiarmid 不等式*把 Hoeffding 界推广到这类函数：
把“每一项落在一个长度为 $c_i$ 的区间内”换成“仅改变输入 $i$ 至多使函数移动
$c_i$”，完全相同的尾部界 $e^{-2t^2/\sum_i c_i^2}$ 依然成立，其证明是把矩生成
函数之积换成鞅。

高斯向量享有更干净的性质：对任意维度 $d$ 的标准高斯向量，每个 $L$-Lipschitz
函数 $f$ 都满足 $P(|f - \mathbb{E}f| \ge t) \le 2e^{-t^2/(2L^2)}$。由于欧几里得
范数是 $1$-Lipschitz 的，它在薄壳附近的涨落始终是 $1$ 阶，无论 $d$ 增长到多大。
:citet:`Boucheron.Lugosi.Massart.2013` 对这两个结果及其背后的机制给出了全面论述。

### VC 维与覆盖数

在 :numref:`sec_mdl-generalization-bounds` 中，我们通过 Rademacher 复杂度控制了
无限假设类。经典替代方案则统计一个类在有限点集上能产生多少种不同标记。假设某个
二分类器族无法实现任意 $d+1$ 个点的全部 $2^{d+1}$ 种标记（例如 $\mathbb{R}^m$
中的线性半空间有 $d = m + 1$）。那么 Sauer 引理保证，该类别在任意 $n \ge d$
个点上至多产生 $(en/d)^d$ 种标记，对这些标记取并集界便得到
$\sqrt{d \log n / n}$ 阶的泛化差距，这正是 :citet:`Vapnik.Chervonenkis.1971` 的
著名论证。对于实值函数类，人们改为在每个分辨率 $\epsilon$ 上用有限多个代表元
覆盖该类；一种称为*链式*（chaining）的技术跨尺度求和，削去多余的 $\log n$ 因子
:cite:`Vershynin.2018`。

### PAC-Bayes 界

:numref:`sec_mdl-generalization-bounds` 中的每个界都防范在见到数据之前固定的
假设类中最坏的那个函数。*PAC-Bayes* 界转换了视角：它评估的是在看到数据*之后*
选出的、定义在函数上的后验分布 $Q$，并以事先固定的先验 $P$ 为度量。此时类复杂度
项被替换为根号下的 $D_{\textrm{KL}}(Q\|P)/n$ :cite:`McAllester.1999`。即便整个
假设类极其庞大，只要后验保持接近先验，就只需付出很小的复杂度惩罚。沿着这一想法，
:citet:`Dziugaite.Roy.2017` 围绕 SGD 找到的权重优化了一个高斯后验，并在二值
MNIST 任务上为参数远多于训练样本的随机网络给出了非空泛的泛化界。

### 算法稳定性

随机标签实验（:numref:`subsec_random_labels`）清楚表明，神经网络*能够*表示的
函数类远大于 SGD 在真实数据上实际访问的子集。*算法稳定性*界定的对象是学习算法
而非假设类。如果换掉任意一个训练样本至多使所学模型在任意测试点上的损失改变
$\beta$，那么期望泛化差距也是 $\beta$ 阶，而 McDiarmid 不等式把这一期望提升为
高概率界 :cite:`Bousquet.Elisseeff.2002`。对于光滑、Lipschitz 凸的损失，SGD 是
稳定的，其 $\beta$ 正比于各步长之和除以 $n$，因此在训练步数更少或步长更小时能
给出更紧的保证 :cite:`Hardt.Recht.Singer.2016`。

## 基于计数的分类器

最后，我们给出 :numref:`sec_mdl-naive_bayes` 的两个延伸：在单一温度不够时修正
校准不良的概率，以及用生成式分类器从无标签数据中学习——这是纯判别式拟合无法
直接做到的。

### 超越单一温度的校准

温度缩放（练习 :exref:`ex_mdl-naive-bayes-temperature-scaling`）在一个分类器的
得分仅相差一个乘性尺度时有效。当失真更复杂时，更丰富的映射会有帮助。*Platt
缩放*在把二值得分映射为概率的逻辑斯谛曲线内同时拟合斜率与偏移
:cite:`Platt.1999`，而保序回归（isotonic regression）可拟合任意非减函数；
:citet:`Zadrozny.Elkan.2002` 用保序回归校准朴素贝叶斯和其他分类器。权衡是
老生常谈：更灵活的校准器需要更多留出数据以避免过拟合，而对于现代深度网络，
单一温度往往同样有效 :cite:`Guo.Pleiss.Sun.Weinberger.2017`。

### 半监督朴素贝叶斯

在许多真实问题中，有标签样本代价高昂，而无标签输入却十分充裕。由于朴素贝叶斯
对每个类如何生成其特征建模，无标签样本可以通过把其缺失的类当作隐变量，自然地
纳入似然。随后 :numref:`sec_mdl-latent-em-elbo` 的 EM 算法在两步之间交替：
为无标签样本计算类后验，并用这些后验作为分数标签更新词频或像素计数。
:citet:`Nigam.McCallum.Thrun.ea.2000` 在只有少量文档有标签时展示了文本分类上
可观的准确率提升，同时也提醒：当生成模型对数据拟合不佳时，无标签数据反而可能
有害。

## 一般概率与统计资源

**图书**

- [Introduction to Probability — Blitzstein & Hwang](https://probabilitybook.net/)：一份引人入胜的入门，涵盖随机变量、期望、条件作用，以及 :numref:`sec_mdl-random_variables` 与 :numref:`sec_mdl-distributions` 中的命名分布；Harvard 的 Stat 110 课程配有免费 PDF。
- [Mathematics for Machine Learning — Deisenroth, Faisal & Ong](https://mml-book.github.io/)：第 6 章提供了概率与分布的自包含回顾，包括 :numref:`sec_mdl-exponential-family` 的指数族。
- [All of Statistics — Wasserman](https://www.stat.cmu.edu/~larry/all-of-statistics/)：对估计、检验、置信区间与自助法给出清晰、对计算机科学家友好的论述，涵盖 :numref:`sec_mdl-statistics` 与 :numref:`sec_mdl-maximum_likelihood`；配套页面包含勘误、代码与数据集。
- [Computer Age Statistical Inference — Efron & Hastie](https://hastie.su.domains/CASI/)：探讨自助法、大规模检验，以及频率学派与贝叶斯推断之间的关系，补充 :numref:`sec_mdl-statistics`。
- [Pattern Recognition and Machine Learning — Bishop](https://www.microsoft.com/en-us/research/publication/pattern-recognition-machine-learning/)：涵盖指数族、混合模型与 EM（:numref:`sec_mdl-latent-em-elbo`），以及 :numref:`sec_mdl-bayesian-computation` 的 Laplace 与变分近似；Microsoft Research 提供免费 PDF。
- [Probabilistic Machine Learning: An Introduction — Murphy](https://probml.github.io/pml-book/book1.html)：通过概率与决策理论展开机器学习，包括 MAP 估计（:numref:`sec_mdl-maximum_likelihood`）与生成式分类器（:numref:`sec_mdl-naive_bayes`），附免费草稿与可运行的 notebook。
- [Information Theory, Inference, and Learning Algorithms — MacKay](https://www.inference.org.uk/itila/book.html)：把推断与信息论编织在一起；其中关于 Laplace 方法、蒙特卡罗方法与变分推断的章节与 :numref:`sec_mdl-bayesian-computation` 配套。
- [Bayesian Data Analysis — Gelman et al.](https://sites.stat.columbia.edu/gelman/book/)：涵盖先验、后验、带诊断的马尔可夫链蒙特卡罗，以及 :numref:`sec_mdl-bayesian-computation` 的实用贝叶斯工作流；第三版提供免费 PDF。
- [High-Dimensional Probability — Vershynin](https://www.math.uci.edu/~rvershyn/papers/HDP-book/HDP-book.html)：展开集中不等式、次高斯变量与高维几何，延伸 :numref:`sec_mdl-concentration-generalization`。
- [Understanding Machine Learning: From Theory to Algorithms — Shalev-Shwartz & Ben-David](https://www.cs.huji.ac.il/~shais/UnderstandingMachineLearning/)：推导一致收敛、Rademacher 复杂度与间隔界，与 :numref:`sec_mdl-generalization-bounds` 一致；作者提供免费 PDF。

**课程与视频讲座**

- [Statistics 110: Probability — Harvard (Blitzstein)](https://stat110.hsites.harvard.edu/)：提供讲座视频、习题集，以及 250 多道带解答的练习题，对应 :numref:`sec_mdl-random_variables` 与 :numref:`sec_mdl-distributions`。
- [Stat 110 lecture videos — YouTube](https://stat110.hsites.harvard.edu/youtube)：包含关于概率、分布与条件作用的完整讲座系列。

**教程与笔记**

- [Probability Theory Review — Stanford CS229 (Maleki & Do)](https://cs229.stanford.edu/section/cs229-prob.pdf)：回顾随机变量、期望、方差、高斯分布以及面向机器学习的多元概率，是 :numref:`sec_mdl-random_variables` 的简明伴侣。

[讨论](https://d2l.discourse.group/t/36864)
