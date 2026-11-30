# Softmax 回归
:label:`sec_softmax`

回归是回答*多大？*或*多少？*这类问题时我们顺手的工具。然而许多监督学习问题问的是*哪一类？*：垃圾邮件过滤器把邮件分进两个类别，临床工具在候选诊断中做选择，语言模型从上万词的词表中预测下一个 token。

假设一家线上零售商想把商品照片归入十个服装类别：T 恤、长裤、套头衫、连衣裙、外套、凉鞋、衬衫、运动鞋、包和短靴。为什么不把这些类别编号为 $1$ 到 $10$，直接套用线性回归？因为无序类别的整数编码是任意的名字，不是数值量：预测出 $5.5$ 会把一张照片放在"外套"与"凉鞋"的正中间；而平方误差会把把 T 恤（$1$）误认成短靴（$10$）的错误，惩罚得比误认成长裤（$2$）重 $81$ 倍。此外，即便我们最终需要的是*硬分配*（挑出单个类别），我们几乎总希望模型输出*软分配*（每个候选类别的校准概率），好让下游决策把置信度与犯错代价放在一起权衡。

*Softmax 回归*（又称*多项逻辑回归*（multinomial logistic regression））干净地解决这两个问题：它为每个类别计算一个仿射分数，再经 softmax 算子把这些分数映射成一个合法的概率分布。按照 :numref:`sec_linear_regression` 的最大似然配方，最小化观测类别的负对数似然即得*交叉熵损失*（cross-entropy loss）。

## 模型

### 类别标签
:label:`subsec_classification-problem`

从一个具体的 $2 \times 2$ 灰度图像分类问题开始：四个标量像素特征 $x_1, x_2, x_3, x_4$，三个类别——猫（$1$）、鸡（$2$）、狗（$3$）。一般地，若有 $q$ 个类别，样本的标签是整数 $y \in \{1, \ldots, q\}$。

为了表示无序类别而不强加虚假的数值顺序，统计学家使用*独热编码*（one-hot encoding）：一个向量 $\mathbf{y} \in \{0, 1\}^q$，在真实类的坐标处置 $1$（$y_y = 1$），其余为 $0$。在三分类的例子里，猫是 $(1, 0, 0)$，鸡是 $(0, 1, 0)$，狗是 $(0, 0, 1)$。每两个不同类别之间的欧氏距离都等于 $\sqrt{2}$，且 $\mathbf{y}$ 本身就是一个合法的概率分布——把全部质量放在真实类上的退化分布——我们可以直接拿它与模型预测的分布 $\hat{\mathbf{y}}$ 比较。（公式中使用 $1$ 起始的类别下标 $y$ 与独热向量 $\mathbf{y}$；Python 代码中直接存 $0$ 起始的整数下标。）

### 线性分数

为了同时给全部 $q$ 个类别打分，softmax 回归为每个类别 $j \in \{1, \ldots, q\}$ 各配一个关于输入特征的仿射函数。记 $w_{kj}$ 为连接特征 $k$ 与类别 $j$ 的权重、$b_j$ 为类别 $j$ 的偏置，我们的 $2 \times 2$ 图像分类器计算三个未归一化的分数（*logits*）：

$$
\begin{aligned}
o_1 &= x_1 w_{11} + x_2 w_{21} + x_3 w_{31} + x_4 w_{41} + b_1,\\
o_2 &= x_1 w_{12} + x_2 w_{22} + x_3 w_{32} + x_4 w_{42} + b_2,\\
o_3 &= x_1 w_{13} + x_2 w_{23} + x_3 w_{33} + x_4 w_{43} + b_3.
\end{aligned}
$$

视作神经网络（:numref:`fig_softmaxreg`），softmax 回归是单层全连接网络：$d$ 个输入、$q$ 个输出单元（$d \cdot q$ 个权重、$q$ 个偏置）。

![单层全连接神经网络形式的 softmax 回归。每个输入 $x_k$ 经权重 $w_{kj}$ 连到每个输出 logit $o_j$。](../img/softmaxreg.svg)
:label:`fig_softmaxreg`

把权重收进矩阵 $\mathbf{W} \in \mathbb{R}^{d \times q}$（每个特征一行，每个类别一列 $\mathbf{w}_j \in \mathbb{R}^d$），偏置收进 $\mathbf{b} \in \mathbb{R}^q$，输入 $\mathbf{x} \in \mathbb{R}^d$ 的 logit 向量可以紧凑地写成

$$\mathbf{o} = \mathbf{W}^\top \mathbf{x} + \mathbf{b},$$

其中 $o_j = \mathbf{w}_j^\top \mathbf{x} + b_j$。对 :numref:`sec_fashion_mnist` 中分类的 $28 \times 28$ Fashion-MNIST 服装图像，$d = 784$、$q = 10$，共 $7{,}840$ 个权重与 $10$ 个偏置。

### Softmax
:label:`subsec_softmax_operation`

设线性层输出的 logits 为 $\mathbf{o} = (1.0, 2.2, 0.3)$，对应猫、鸡、狗。鸡的分数最高，但裸 logits 并非概率：它们加起来是 $3.5$ 而不是 $1$，而且仿射分数既可能为负也可能超过 $1$。*softmax* 函数把每个 logit 取指数、再除以总和，从而把任意实向量 $\mathbf{o} \in \mathbb{R}^q$ 转换成合法的概率分布 $\hat{\mathbf{y}}$（$q$ 个正数、和为 $1$），同时保持分数的大小次序：

$$\hat{\mathbf{y}} = \mathrm{softmax}(\mathbf{o}) \quad \textrm{where} \quad \hat{y}_j = \frac{\exp(o_j)}{\sum_{k=1}^q \exp(o_k)}.$$
:eqlabel:`eq_softmax_y_and_o`

对 $\mathbf{o} = (1.0, 2.2, 0.3)$，指数为 $(2.72, 9.03, 1.35)$，和为 $13.09$，得 $\hat{\mathbf{y}} = (0.21, 0.69, 0.10)$：鸡的预测概率为 $69\%$。由于 $\exp$ 严格递增，softmax 保持 logits 的顺序，所以最可能的类别总是 logit 最大的类别：

$$\operatorname*{argmax}_j \hat{y}_j = \operatorname*{argmax}_j o_j.$$

推断时若只需要最可能的类别，可以完全跳过取指数，直接取 $\operatorname{argmax}_j o_j$。

为什么用指数而不是其他正的增函数？因为指数把加法变成乘法，赋予 softmax 三条奠基性质：

1. **平移不变性（只有 logits 之差重要）：** 给 $\mathbf{o}$ 的每个分量加同一常数 $c$，:eqref:`eq_softmax_y_and_o` 的分子分母同乘 $\exp(c)$，概率不变：$\mathrm{softmax}(\mathbf{o} + c\mathbf{1}) = \mathrm{softmax}(\mathbf{o})$。等价地，任意两个 logits 之差就是其预测概率的对数几率比（log-odds ratio）：
   $$o_i - o_j = \log \frac{\hat{y}_i}{\hat{y}_j}.$$
   在我们的例子里，$o_2 - o_1 = 1.2$，所以鸡的概率是猫的 $e^{1.2} \approx 3.3$ 倍（$0.69 / 0.21$）。平移不变性还带来一个关键的数值保护（:numref:`sec_softmax_scratch`）：取指数前先减去 $o_{\max} = \max_k o_k$，结果不变却避免了浮点溢出。
2. **$q = 2$ 时退化为逻辑回归：** 两类时，概率只取决于单个差值 $o = o_1 - o_2$：
   $$\hat{y}_1 = \frac{\exp(o_1)}{\exp(o_1) + \exp(o_2)} = \frac{1}{1 + \exp(-o)} = \sigma(o),$$
   :eqlabel:`eq_softmax_to_sigmoid`
   其中 $\sigma(o)$ 是*逻辑斯谛 S 形函数*（logistic sigmoid）。于是两类 softmax 回归与经典的*逻辑回归*（logistic regression）完全相同，$o = \log(\hat{y}_1 / \hat{y}_2)$ 是对数几率（log-odds）——*logit* 一词的历史来源。
3. **最大似然下干净的梯度：** 正如下面要展示的，softmax 中的指数与似然中的对数相互配合，使损失的梯度坍缩为残差 $\hat{\mathbf{y}} - \mathbf{y}$。

### 小批量
:label:`subsec_softmax_vectorization`

为了在含 $n$ 个样本、$d$ 个特征的小批量上向量化，我们把输入堆成 $\mathbf{X} \in \mathbb{R}^{n \times d}$、权重堆成 $\mathbf{W} \in \mathbb{R}^{d \times q}$、偏置堆成 $\mathbf{b} \in \mathbb{R}^{1 \times q}$：

$$
\begin{aligned}
\mathbf{O} &= \mathbf{X} \mathbf{W} + \mathbf{b},\\
\hat{\mathbf{Y}} &= \mathrm{softmax}(\mathbf{O}),
\end{aligned}
$$
:eqlabel:`eq_minibatch_softmax_reg`

其中 $\mathbf{b}$ 向 $\mathbf{O} \in \mathbb{R}^{n \times q}$ 的 $n$ 行广播，$\mathrm{softmax}$ 逐*行*应用（对 $\mathbf{O}$ 取指数，再把每行除以它自己的行和）。

### 决策区域

由于 softmax 保持仿射 logits $o_j = \mathbf{w}_j^\top\mathbf{x} + b_j$ 的大小次序，softmax 回归把输入空间 $\mathbb{R}^d$ 划分成平面的凸多面体（:numref:`fig_mdl-clf-decision-regions`）。凡 $o_j \geq o_k$ 对所有 $k \neq j$ 成立之处，类别 $j$ 获胜；这是 $q - 1$ 个半空间 $(\mathbf{w}_j - \mathbf{w}_k)^\top\mathbf{x} + (b_j - b_k) \geq 0$ 的交，相邻类别在两者 logits 打平的超平面上相接。与线性回归一样，类间边界总是*平坦的*超平面；要雕刻弯曲或非凸的决策区域，需要隐藏层（:numref:`chap_perceptrons`）。

![softmax 回归在 $\mathbb{R}^2$ 中的决策区域。左：三个类别时，平面被分成三个凸区域，沿两两 logits 打平的直线相接。右：两个类别时，概率 $\hat{y}_1 = \sigma(o)$ 的等值线是垂直于 $\mathbf{w}_1 - \mathbf{w}_2$ 的平行线，决策边界在 $\hat{y}_1 = 1/2$ 处。](../img/mdl-clf-decision-regions.svg)
:label:`fig_mdl-clf-decision-regions`

记住我们的核心结构假设：每个样本属于*无序*类别集中*恰好一个*类。当多个标签可以同时作用于同一输入（*多标签分类*（multi-label classification））时，应使用每个标签独立的二元 sigmoid，而非相互竞争的 softmax :cite:`Tsoumakas.Katakis.2007`；当类别有天然的排序（*有序回归*（ordinal regression））时，有专门的阈值模型利用该排序 :cite:`Moon.Smola.Chang.ea.2010`。

## 交叉熵损失
:label:`subsec_softmax-regression-loss-func`

### 最大似然

如何度量预测的概率分布 $\hat{\mathbf{y}}$ 与观测标签 $y$ 之间的偏差？按照 :numref:`sec_linear_regression` 的最大似然原则，把 $\hat{y}_j = P(y = j \mid \mathbf{x})$ 解释为类别 $j$ 的条件概率。利用独热向量 $\mathbf{y} \in \{0, 1\}^q$，赋予观测类别 $y$ 的概率可写作

$$P(y \mid \mathbf{x}) = \hat{y}_y = \prod_{j=1}^q \hat{y}_j^{y_j}.$$

跨 $n$ 个独立训练样本，负对数似然是逐样本损失之和：

$$
\begin{aligned}
-\log \prod_{i=1}^n P(y^{(i)} \mid \mathbf{x}^{(i)}) &= \sum_{i=1}^n l(\mathbf{y}^{(i)}, \hat{\mathbf{y}}^{(i)}), \\
\textrm{where} \quad l(\mathbf{y}, \hat{\mathbf{y}}) &= -\sum_{j=1}^q y_j \log \hat{y}_j = -\log \hat{y}_y.
\end{aligned}
$$
:eqlabel:`eq_l_cross_entropy`

这一目标函数就是*交叉熵损失*（cross-entropy loss）。注意它的行为：

- 由于 $\hat{y}_y \in (0, 1)$，总有 $l(\mathbf{y}, \hat{\mathbf{y}}) > 0$。它随 $\hat{y}_y \to 1$ 趋于 $0$，随 $\hat{y}_y \to 0$ 发散到 $+\infty$（重罚自信的错误）。
- 在 logits 为 $(1.0, 2.2, 0.3)$、概率为 $(0.21, 0.69, 0.10)$ 的图像上，若真标签是鸡（$y = 2$），损失为 $-\log 0.69 \approx 0.37$ nats；若图像其实是狗（$y = 3$），损失跳升六倍到 $-\log 0.10 \approx 2.30$ nats。

### 梯度
:label:`subsec_softmax_and_derivatives`

我们对 logits $\mathbf{o}$ 求交叉熵损失的导数。把 :eqref:`eq_softmax_y_and_o` 代入 :eqref:`eq_l_cross_entropy`，并利用 $\sum_{j=1}^q y_j = 1$，损失可以直接用 $\mathbf{o}$ 表达：

$$
\begin{aligned}
l(\mathbf{y}, \hat{\mathbf{y}}) &= -\sum_{j=1}^q y_j \log \frac{\exp(o_j)}{\sum_{k=1}^q \exp(o_k)} \\
&= \sum_{j=1}^q y_j \log \sum_{k=1}^q \exp(o_k) - \sum_{j=1}^q y_j o_j \\
&= \log \sum_{k=1}^q \exp(o_k) - o_y.
\end{aligned}
$$

第一项 $\log \sum_{k=1}^q \exp(o_k)$ 是*log-sum-exp* 函数——$\max_k o_k$ 的光滑凸上界，最多高出 $\max_k o_k$ 一个 $\log q$（练习 :exref:`ex_softmax-regression-realsoftmax`）。对 $o_j$ 求导得

$$
\begin{aligned}
\frac{\partial l}{\partial o_j} &= \frac{\exp(o_j)}{\sum_{k=1}^q \exp(o_k)} - y_j = \mathrm{softmax}(\mathbf{o})_j - y_j, \\
\textrm{or} \quad \nabla_{\mathbf{o}}\, l &= \hat{\mathbf{y}} - \mathbf{y}.
\end{aligned}
$$

正如平方损失下的线性回归，**对自然参数 $\mathbf{o}$ 的梯度就是预测减去观测，$\hat{\mathbf{y}} - \mathbf{y}$**（这是指数族广义线性模型的普适性质；见 :numref:`subsec_mdl-glm`）。在我们的鸡图像上（$\mathbf{y} = (0, 1, 0)$），$\nabla_{\mathbf{o}}\, l = (0.21, -0.31, 0.10)$：一步梯度下降抬高鸡的 logit，同时按每个对手错误占走的概率质量精确成比例地压低猫和狗的 logits。经链式法则穿过 $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$，关于 $\mathbf{W}$ 的小批量梯度是 $\frac{1}{n}\mathbf{X}^\top(\hat{\mathbf{Y}} - \mathbf{Y})$，且损失对 $(\mathbf{W}, \mathbf{b})$ 全局*凸*（其对 $\mathbf{o}$ 的 Hessian 是从 $\hat{\mathbf{y}}$ 抽取的类别分布的协方差矩阵；见练习 :exref:`ex_softmax-regression-hessian`）。

| | 线性回归 | Softmax 回归 |
|:--|--|--|
| **目标** | 连续 $y \in \mathbb{R}$ | 类别 $y \in \{1, \ldots, q\}$，独热 $\mathbf{y}$ |
| **预测** | $\hat{y} = \mathbf{w}^\top \mathbf{x} + b$ | $\hat{\mathbf{y}} = \mathrm{softmax}(\mathbf{W}^\top \mathbf{x} + \mathbf{b})$ |
| **概率模型** | 高斯 $\mathcal{N}(\hat{y}, \sigma^2)$ | 类别分布 $\mathrm{Cat}(\hat{\mathbf{y}})$ |
| **损失（NLL）** | $\frac{1}{2}(\hat{y} - y)^2$ | $-\sum_{j=1}^q y_j \log \hat{y}_j = -\log \hat{y}_y$ |
| **梯度** | $\hat{y} - y$（对 $\hat{y}$） | $\hat{\mathbf{y}} - \mathbf{y}$（对 $\mathbf{o}$） |

### 熵与交叉熵
:label:`subsec_info_theory_basics`

*交叉熵*之名来自 Claude Shannon 的信息论（:numref:`sec_mdl-information_theory`）。当概率为 $p$ 的事件发生时，Shannon 把它的*惊讶度*（surprisal，信息量）定义为 $-\log p$（用自然对数时单位为 *nats*，用 $\log_2$ 时为*比特*（bits），$1\textrm{ nat} = 1/\log 2 \approx 1.44\textrm{ bits}$）。对 $q$ 个类别上的真实分布 $\mathbf{p} = (p_1, \ldots, p_q)$，期望惊讶度即其*熵*（entropy）：

$$H(\mathbf{p}) = -\sum_{j=1}^q p_j \log p_j,$$

取值从 $0$（某结果必然发生）到 $\log q$（$q$ 个结果等可能）。如果观测者改用针对模型分布 $\hat{\mathbf{p}}$ 优化的编码来编码来自 $\mathbf{p}$ 的结果，其平均码长（期望惊讶度）就是*交叉熵*：

$$H(\mathbf{p}, \hat{\mathbf{p}}) = -\sum_{j=1}^q p_j \log \hat{p}_j.$$

由 *Gibbs 不等式*，$H(\mathbf{p}, \hat{\mathbf{p}}) \geq H(\mathbf{p})$，等号成立当且仅当 $\hat{\mathbf{p}} = \mathbf{p}$（两者的差即 Kullback--Leibler 散度 $D_{\mathrm{KL}}(\mathbf{p} \,\|\, \hat{\mathbf{p}}) = H(\mathbf{p}, \hat{\mathbf{p}}) - H(\mathbf{p}) \geq 0$）。把 $H(\mathbf{p}, \hat{\mathbf{p}})$ 与 :eqref:`eq_l_cross_entropy` 对照，我们的逐样本损失 $l(\mathbf{y}, \hat{\mathbf{y}}) = H(\mathbf{y}, \hat{\mathbf{y}})$ 正是经验标签分布 $\mathbf{y}$ 与预测分布 $\hat{\mathbf{y}}$ 之间的交叉熵。更好的是，当输入天然含混时——比如一张 60% 可能是衬衫、40% 可能是 T 恤的模糊照片——Gibbs 不等式保证：模型报出真实校准的概率 $(0.6, 0.4)$ 而非过度自信的猜测时，期望交叉熵损失被唯一最小化。

## 准确率与置信度

### 错误率

虽然我们用*准确率*（accuracy，或*错误率*（error rate）$= 1 - \textrm{accuracy}$）评估分类器，却无法直接对零一误差求导来训练。把样本的*间隔*（margin）定义为其真实类的 logit 减去最高的竞争 logit：

$$m = o_y - \max_{j \neq y} o_j.$$

分类器犯错（$m < 0$）或预测正确（$m > 0$）由 $m$ 的一个不连续阶跃函数决定（:numref:`fig_mdl-clf-margin-losses`），它在可导处导数全为零，梯度下降得不到任何学习信号。交叉熵用一条光滑、严格递减的凸代理曲线（$q = 2$ 时为 $\log(1 + e^{-m})$）取代那个平坦的阶跃，上界零一误差（按 $\log 2$ 换算成比特时）并为每个样本提供非零梯度。

![作为间隔 $m = o_y - \max_{j \neq y} o_j$ 的函数的零一分类误差与两类交叉熵损失（以比特计，$\log_2(1 + e^{-m})$）。](../img/mdl-clf-margin-losses.svg)
:label:`fig_mdl-clf-margin-losses`

### 校准与温度

注意 :numref:`fig_mdl-clf-margin-losses` 中光滑曲线的一个后果：即便 $m > 0$、分类决策已经正确之后，交叉熵仍在继续下降。如果训练数据集是*线性可分*的，即某个 $(\mathbf{W}, \mathbf{b})$ 把每个训练样本都分对（所有 $i$ 都有 $m^{(i)} > 0$），那么把 $(\mathbf{W}, \mathbf{b})$ 乘以任何尺度因子 $c > 1$ 都会把每个间隔乘以 $c$，使训练损失无界地趋于零（练习 :exref:`ex_softmax-regression-separable`），把所有预测概率推向 $0$ 和 $1$，而决策边界纹丝不动。

更一般地，在应用 softmax 之前把所有 logits 除以正的*温度*（temperature）$T > 0$，

$$\hat{\mathbf{y}} = \mathrm{softmax}(\mathbf{o} / T),$$

$T \to 0$ 时分布向 one-hot argmax 尖锐化，$T \to \infty$ 时向均匀分布 $(1/q, \ldots, 1/q)$ 展平（:numref:`fig_mdl-clf-temperature`），而 logits 的次序（从而分类器的准确率）保持不变。训练出的模型预测概率是否与真实经验准确率相符（*校准*（calibration））是一个经验问题，我们将在 :numref:`sec_classification` 于留出数据上检验。

![logits $\mathbf{o} = (1.0, 2.2, 0.3)$ 在三个温度下的 softmax 概率：$T = 0.25$（尖锐）、$T = 1$（标准 softmax）、$T = 4$（近乎均匀）。](../img/mdl-clf-temperature.svg)
:label:`fig_mdl-clf-temperature`

## 小结

Softmax 回归通过为每个类别计算一个仿射 logit（$\mathbf{o} = \mathbf{W}^\top\mathbf{x} + \mathbf{b}$）并把它们归一化为概率 $\hat{y}_j = \exp(o_j)/\sum_k \exp(o_k)$ 来预测无序的离散类别，把输入空间划分为由超平面围成的凸多面体决策区域。由于 softmax 算子只依赖两两 logit 之差 $o_i - o_j = \log(\hat{y}_i/\hat{y}_j)$，它对 $\mathbf{o}$ 的一致平移不变，并在 $q = 2$ 时退化为二元逻辑回归。最大化独热目标 $\mathbf{y}$ 的类别似然得到凸的交叉熵损失 $l(\mathbf{y}, \hat{\mathbf{y}}) = -\log \hat{y}_y = \log\sum_k \exp(o_k) - o_y$，它是零一分类误差的光滑上界，其对 logits 的梯度坍缩为残差 $\hat{\mathbf{y}} - \mathbf{y}$。把 logits 除以温度 $T > 0$，可在确定性 argmax 与均匀分布之间调节预测置信度，而不改变类别排序或准确率。

## 练习

1. **Softmax 与 sigmoid。** 由 :eqref:`eq_softmax_to_sigmoid`，逻辑回归就是去掉一个冗余 logit 的两类 softmax 回归。一位同事递给你一个已拟合的逻辑模型 $P(y = 1 \mid x) = \sigma(\hat\beta_0 + \hat\beta_1 x)$，其中 $\hat\beta_0 = 2$、$\hat\beta_1 = -1$。
    1. 刻画所有与该逻辑模型对每个 $x$ 预测一致的两组系数 $(w_1, b_1)$、$(w_2, b_2)$，并指出 $o_2 \equiv 0$ 的那一组。
    1. 证明在两类 softmax 模型的交叉熵损失上做梯度下降，$w_1 + w_2$ 与 $b_1 + b_2$ 永不改变。设梯度下降从同事训练数据上的 $w_1 = w_2 = b_1 = b_2 = 0$ 出发，收敛到能复现逻辑模型的系数。判断它到达的是哪一组。

    *改编自 James, Witten, Hastie, and Tibshirani，
    [An Introduction to Statistical Learning](https://www.statlearning.com/)，习题 4.12。*

1. **Softmax Hessian。** 如 :numref:`subsec_softmax_and_derivatives`，把交叉熵损失写成 logits 的函数 $l(\mathbf{y}, \mathbf{o}) = g(\mathbf{o}) - \mathbf{y}^\top \mathbf{o}$，其中 $g(\mathbf{o}) = \log \sum_k \exp(o_k)$。
    1. 计算 Hessian $\partial^2_{\mathbf{o}}\, l(\mathbf{y}, \mathbf{o})$，证明它与 $\mathbf{y}$ 无关。
    1. 设 $\mathbf{e}_Y$ 为从 $\mathrm{softmax}(\mathbf{o})$ 抽出的类别 $Y$ 的独热向量。计算 $\mathbf{e}_Y$ 的协方差矩阵，并证明它等于上一步的 Hessian。
    1. 得出结论：$g$ 是凸的，且交叉熵损失对 logits 是凸的。
   :exlabel:`ex_softmax-regression-hessian`

1. **Bradley--Terry 模型。** [Bradley--Terry 模型](https://en.wikipedia.org/wiki/Bradley%E2%80%93Terry_model) :cite:`Bradley.Terry.1952` 用逻辑模型刻画偏好。在苹果与橙子之间选择的用户，以两个分数 $o_{\textrm{apple}}$ 与 $o_{\textrm{orange}}$ 的 softmax 给出的概率挑选每件物品。现在添加"两者都不选"的默认选项，其分数固定为 $o_{\textrm{none}} = 0$。
    1. 判断给 $o_{\textrm{apple}}$ 与 $o_{\textrm{orange}}$ 加同一常数是否改变选择概率：先对无默认选项、再对有默认选项的情形回答。并得出结论：每种模型中观测到的选择能确定哪些分数。
    1. 比较有、无默认选项时的比值 $P(\textrm{apple}) / P(\textrm{orange})$。描述一个真实用户不会保持该比值不变的选择情境。

1. **Log-sum-exp。** 函数 $\mathrm{lse}(a, b) = \log(\exp(a) + \exp(b))$ 是 :numref:`subsec_softmax_and_derivatives` 的 log-sum-exp 在两个变元下的情形，其梯度即 $(a, b)$ 的 softmax。
    1. 证明
       $$\max(a, b) < \mathrm{lse}(a, b) \leq \max(a, b) + \log 2,$$
       右边等号恰在 $a = b$ 时成立，并证明与 $\max(a, b)$ 的差可以任意小。提示：不失一般性设 $b = 0$、$a \geq 0$。
    1. 证明对每个 $\lambda > 0$
       $$\max(a, b) < \lambda^{-1} \mathrm{lse}(\lambda a, \lambda b) \leq \max(a, b) + \lambda^{-1} \log 2,$$
       并得出 $\lambda \to \infty$ 时 $\lambda^{-1} \mathrm{lse}(\lambda a, \lambda b) \to \max(a, b)$。
    1. 构造类似的光滑最小值。
    1. 把定义与两条界推广到 $q$ 个数，证明与 $\max_i a_i$ 的差至多为 $\log q$。
   :exlabel:`ex_softmax-regression-realsoftmax`

1. **温度。** 设 $P = \mathrm{softmax}(\mathbf{o})$，温度 $T$ 下的分布为 $\mathrm{softmax}(\mathbf{o}/T)$。取另一个分布 $Q$，满足 $Q(i) \propto P(i)^\alpha$（$\alpha > 0$）。
    1. 哪个 $\alpha$ 对应温度加倍？哪个对应减半？
    1. 设恰有 $s$ 个 logits 取到最大值。求 $T \to 0$ 时 $\mathrm{softmax}(\mathbf{o}/T)$ 的极限。
    1. 设 $\bar{o} = \frac{1}{q}\sum_j o_j$ 为平均 logit。证明对大的 $T$
       $$\mathrm{softmax}(\mathbf{o}/T)_i = \frac{1}{q} + \frac{o_i - \bar{o}}{qT} + O(T^{-2}).$$
    1. 温度缩放通过在留出集上最小化交叉熵来拟合单个 $T$，此时分类器的 logits 固定。证明该交叉熵是 $\beta = 1/T$ 的凸函数，从而拟合是一维凸问题。提示：利用练习 :exref:`ex_softmax-regression-hessian` 中 $g$ 的凸性。
   :exlabel:`ex_softmax-regression-temperature`

1. **可分数据。** ● 设某组参数 $(\mathbf{W}, \mathbf{b})$ 把每个训练样本都分对且无并列：在每个样本上，真实类的 logit 严格超过其他所有 logit。考虑放缩后的参数 $(c\mathbf{W}, c\mathbf{b})$（$c > 0$）。
    1. 证明每个训练样本的交叉熵损失随 $c$ 增大严格下降，且 $c \to \infty$ 时趋于 $0$。
    1. 得出结论：训练损失没有最小化子，且任何训练损失趋于 $0$ 的参数序列范数无界。
    1. 在训练损失上加上 :numref:`sec_weight_decay` 的权重衰减惩罚（作用于权重与偏置）$\frac{\lambda}{2}(\|\mathbf{W}\|^2 + \|\mathbf{b}\|^2)$（$\lambda > 0$）。证明带惩罚的损失有最小化子。
   :exlabel:`ex_softmax-regression-separable`

1. **概率上的平方误差。** 也可以不用交叉熵，而用平方损失 $\frac{1}{2}\|\hat{\mathbf{y}} - \mathbf{y}\|^2$ 把预测概率拟合到独热标签。
    1. 证明 softmax 的导数为 $\partial \hat{y}_k / \partial o_j = \hat{y}_k(\mathbf{1}(j = k) - \hat{y}_j)$，并用它计算平方损失对 logits 的梯度。
    1. 对两个类别，把两种损失都写成间隔 $m$ 的函数，并求其对 $m$ 的导数。证明 $m \to -\infty$（自信的错误）时，平方损失的导数趋于 0，而交叉熵的导数趋于 $-1$。
    1. 解释这一差别对一个以自信的错误预测开始训练的模型意味着什么。

1. [code] **Gumbel-max 技巧。** ● 设标签这样生成：给每个 logit 加独立噪声，报告扰动后分数最大的类别，$y = \operatorname*{argmax}_i \, (o_i + \gamma_i)$。高斯噪声给出 probit 模型，其类别概率没有闭式解；还有一种噪声分布能精确复现 softmax 概率。设 $\gamma_1, \ldots, \gamma_q$ 为独立同分布地抽自标准 [Gumbel 分布](https://en.wikipedia.org/wiki/Gumbel_distribution)，其 CDF 为 $P(\gamma \leq z) = \exp(-\exp(-z))$。
    1. 证明 $P(o_k + \gamma_k \leq z) = \exp(-\exp(o_k)\exp(-z))$。
    1. 证明 $P\left(\operatorname{argmax}_i \, (o_i + \gamma_i) = k\right) = \mathrm{softmax}(\mathbf{o})_k$。提示：对 $o_k + \gamma_k$ 的取值条件化，并作代换 $u = \exp(-z)$。
    1. 得出结论：缩放噪声 $\gamma_i \mapsto T\gamma_i$ 后，采样自 $\mathrm{softmax}(\mathbf{o}/T)$。
    1. 数值核验：对 $\mathbf{o} = (1.0, 2.2, 0.3)$ 与 $T \in \{0.25, 1, 4\}$，抽取 $10^5$ 个 $\operatorname{argmax}_i (o_i + T\gamma_i)$ 的样本，确认标签频率在蒙特卡洛误差内与 $\mathrm{softmax}(\mathbf{o}/T)$ 一致。
   :exlabel:`ex_softmax-regression-gumbel-max-trick`

[Discussions](https://d2l.discourse.group/t/46)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §3.1]{.kicker}

Softmax 回归：类别概率的线性模型<br>**独热编码 · 仿射 logits · softmax · 平移不变性 · 交叉熵 · $\hat{\mathbf{y}} - \mathbf{y}$ 梯度 · 温度**
:::
:::

::: {.slide title="为什么标量回归在无序类别上失效"}
[动机与失效模式]{.kicker}

::: {.cols .vc}
::: {.col}
用连续标量回归把服装照片归入 $q = 10$ 个无序类别，立刻碰壁：

- **任意的度量排序：** 预测 $\hat{y} = 5.5$ 把照片放在外套（$5$）与凉鞋（$6$）的正中间，强加了虚假的数值顺序。
- **扭曲的平方误差惩罚：** 在 $\frac{1}{2}(\hat{y} - y)^2$ 下，把 T 恤（$1$）误认成短靴（$10$）的代价是误认成长裤（$2$）的 $(10 - 1)^2 = 81$ 倍。
- **需要校准的分布：** 下游决策需要覆盖全部 $q$ 个候选类别的完整概率向量 $\hat{\mathbf{y}} \in \Delta^q$。
:::

::: {.col .fig .big}
@fig:ch03-cls-ordinal-trap
:::
:::
:::

::: {.slide title="独热编码把类别表示为分布"}
[目标表示]{.kicker}

::: {.cols .vc}
::: {.col}
考虑一幅 $2 \times 2$ 灰度图像：四个像素特征 $(x_1, x_2, x_3, x_4)$、$q = 3$ 个类别——猫（$1$）、鸡（$2$）、狗（$3$）：

- **独热标签向量：** 把类别 $y \in \{1, \ldots, q\}$ 编码为 $\mathbf{y} \in \{0, 1\}^q$，其中 $y_y = 1$、其余为 $0$：猫 $(1, 0, 0)$、鸡 $(0, 1, 0)$、狗 $(0, 0, 1)$。
- **对称的单形顶点：** 每两个不同类别都处于精确的欧氏距离 $\|\mathbf{e}_i - \mathbf{e}_j\|_2 = \sqrt{2}$，消除任何人为排序。
- **记忆约定：** 数学使用独热 $\mathbf{y} \in \{0, 1\}^q$；代码以 $O(1)$ 空间存整数下标 $y \in \{0, \ldots, q-1\}$。
:::

::: {.col .fig .big}
@fig:ch03-cls-onehot-simplex
:::
:::
:::

::: {.slide title="每个候选类别一个仿射分数（logit）"}
[线性层]{.kicker}

softmax 回归为每个类别 $j \in \{1, \ldots, q\}$ 各配一个权重向量 $\mathbf{w}_j \in \mathbb{R}^d$ 与偏置 $b_j \in \mathbb{R}$：

::: {.cols .vc}
::: {.col}
- **未归一化的类别分数（logits）：** 对输入 $\mathbf{x} \in \mathbb{R}^d$，类别 $j$ 得到仿射分数 $o_j = \mathbf{w}_j^\top\mathbf{x} + b_j$。
- **矩阵形式：** 把列 $\mathbf{w}_j$ 堆成 $\mathbf{W} \in \mathbb{R}^{d \times q}$、偏置堆成 $\mathbf{b} \in \mathbb{R}^q$，得：
  $$\mathbf{o} = \mathbf{W}^\top \mathbf{x} + \mathbf{b}$$
- **参数量：** $2\times 2$ 图像（$d=4, q=3$）用 $4\times 3 + 3 = 15$ 个参数；$28\times 28$ 的 Fashion-MNIST 图像（$d=784, q=10$）用 $7{,}840 + 10 = 7{,}850$ 个参数。
:::

::: {.col .fig}
![](../img/softmaxreg.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="softmax 算子把 logits 映射为概率"}
[概率归一化]{.kicker}

::: {.cols .vc}
::: {.col}
**softmax** 算子对每个 logit 取指数、再除以配分和：

$$\hat{y}_j = \mathrm{softmax}(\mathbf{o})_j = \frac{\exp(o_j)}{\sum_{k=1}^q \exp(o_k)}$$

- **具体演算：** logits $\mathbf{o} = (1.0, 2.2, 0.3)$ 取指数得 $(2.72, 9.03, 1.35)$（和 $13.09$），给出 $\hat{\mathbf{y}} = (0.21, 0.69, 0.10)$。
- **合法单形与保序：** 每个 $\hat{y}_j \in (0, 1)$，$\sum_j \hat{y}_j = 1$，且 $\operatorname{argmax}_j \hat{y}_j = \operatorname{argmax}_j o_j$。
:::

::: {.col .fig}
@fig:ch03-cls-softmax-pipe
:::
:::
:::

::: {.slide title="平移不变性与对数几率比"}
[softmax 的结构性质]{.kicker}

::: {.cols .vc}
::: {.col}
指数把加性平移变成一个公共因子后相消：

$$\mathrm{softmax}(\mathbf{o} + c\mathbf{1})_j = \frac{\exp(c)\exp(o_j)}{\exp(c)\sum_{k=1}^q \exp(o_k)} = \mathrm{softmax}(\mathbf{o})_j$$

- **logit 差即对数几率：** $o_i - o_j = \log(\hat{y}_i / \hat{y}_j)$，故鸡（$2.2$）对猫（$1.0$）的几率为 $e^{1.2} \approx 3.3\times$。
- **溢出保护：** 减去 $c = \max_k o_k$ 使每个指数 $\le 0$，避免 `float32` 溢出（$o > 88.7$）。
:::

::: {.col .fig}
@fig:ch03-cls-shift-invariance
:::
:::
:::

::: {.slide title="两类 softmax 退化为逻辑回归"}
[与二元分类的联系]{.kicker}

::: {.cols .vc}
::: {.col}
当 $q = 2$ 时，平移不变性意味着两个概率只取决于标量差 $o = o_1 - o_2$：

$$\hat{y}_1 = \frac{1}{1 + \exp(-(o_1 - o_2))} = \sigma(o_1 - o_2)$$

- **等价于逻辑斯谛 S 形：** 其中 $\sigma(o) = (1 + e^{-o})^{-1}$，且 $\hat{y}_2 = 1 - \hat{y}_1 = \sigma(-o)$。
- **冗余的参数化：** 参数 $(\mathbf{w}_1, b_1)$、$(\mathbf{w}_2, b_2)$ 坍缩成单个差向量 $(\mathbf{w}_1 - \mathbf{w}_2, b_1 - b_2)$，其对数几率为 $o = \log(\hat{y}_1 / \hat{y}_2)$。
:::

::: {.col .fig}
@fig:ch03-cls-two-class-sigmoid
:::
:::
:::

::: {.slide title="在小批量上向量化 softmax"}
[批量的矩阵表述]{.kicker}

::: {.cols .vc}
::: {.col}
在代码中，处理 $n$ 个样本、$d$ 个特征的小批量只需一次 GEMM 加逐行 softmax：

$$\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}, \qquad \hat{\mathbf{Y}} = \mathrm{softmax}(\mathbf{O})$$

- **张量形状：** $\mathbf{X} \in \mathbb{R}^{n \times d}$ 乘 $\mathbf{W} \in \mathbb{R}^{d \times q}$ 加广播的 $\mathbf{b} \in \mathbb{R}^{1 \times q}$，得 $\mathbf{O} \in \mathbb{R}^{n \times q}$。
- **逐行归一化：** 每行 $i$ 除以自己的配分和 $\sum_{k=1}^q \exp(O_{ik})$（`axis=1, keepdims=True`）。
:::

::: {.col .fig}
@fig:ch03-cls-batched-softmax
:::
:::
:::

::: {.slide title="softmax 决策区域的几何"}
[线性决策边界]{.kicker}

由于 softmax 保持 logit 次序，凡 $o_j \ge o_k$ 对所有 $k \neq j$ 成立之处类别 $j$ 获胜：

::: {.cols .vc}
::: {.col}
- **半空间的交：** 条件 $o_j \ge o_k$ 展开为 $(\mathbf{w}_j - \mathbf{w}_k)^\top\mathbf{x} + (b_j - b_k) \ge 0$，故每个决策区域都是 $q - 1$ 个半空间相交形成的平面**凸多面体**。
- **成对超平面边界：** 相邻类别 $j$ 与 $k$ 在两者 logits 打平（$o_j = o_k$）的平坦超平面上相接。
- **适用性假设：** 竞争式的 softmax 输出假设类别*互斥且无序*（多标签任务对每个标签使用独立的二元 sigmoid）。
:::

::: {.col .fig .big}
![](../img/mdl-clf-decision-regions.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="最大似然给出交叉熵损失"}
[概率损失的推导]{.kicker}

::: {.cols .vc}
::: {.col}
在 $\hat{y}_j = P(y = j \mid \mathbf{x})$ 下观测到真类 $y$（独热 $\mathbf{y} \in \{0, 1\}^q$）的负对数似然即**交叉熵损失**：

$$l(\mathbf{y}, \hat{\mathbf{y}}) = -\sum_{j=1}^q y_j \log \hat{y}_j = -\log \hat{y}_y$$

- **边界行为：** $\hat{y}_y \to 1$ 时 $l \to 0$，$\hat{y}_y \to 0$ 时发散到 $+\infty$，重罚自信的错误。
- **$(0.21, 0.69, 0.10)$ 上的具体演算：** 真鸡（$y = 2$）付 $-\log 0.69 \approx 0.37\text{ nats}$；真狗（$y = 3$）跳升六倍到 $-\log 0.10 \approx 2.30\text{ nats}$。
:::

::: {.col .fig}
@fig:ch03-cls-ce-surprisal
:::
:::
:::

::: {.slide title="为什么平方误差在 softmax 概率上失效"}
[优化陷阱：大错时梯度消失]{.kicker}

::: {.cols .vc}
::: {.col}
对 softmax 输出最小化平方误差 $\frac{1}{2}\|\hat{\mathbf{y}} - \mathbf{y}\|_2^2$，在自信的大错上会停滞：

- **softmax 雅可比饱和：** 由于 $\partial \hat{y}_k / \partial o_j = \hat{y}_k(\mathbf{1}_{j=k} - \hat{y}_j)$ 带着因子 $\hat{y}_k$，任何 $\hat{y}_y \to 0$ 的类其 logit 导数都会消失。
- **交叉熵中 log 相消 exp：** 两类间隔 $m = o_y - o_{\text{other}} \ll 0$ 时，平方损失梯度 $-2\sigma(m)(1-\sigma(m))^2 \to 0$，而交叉熵梯度 $-(1-\sigma(m)) \to -1$ 提供整整一个单位的恢复力。
:::

::: {.col .fig .big}
@fig:ch03-cls-mse-vs-ce-grad
:::
:::
:::

::: {.slide title="Log-Sum-Exp 形式与残差梯度"}
[精确的梯度推导]{.kicker}

::: {.cols .vc}
::: {.col}
经 **log-sum-exp** 函数，把交叉熵直接写成 logits $\mathbf{o}$ 的表达式：

$$l(\mathbf{y}, \hat{\mathbf{y}}) = \log \sum_{k=1}^q \exp(o_k) - o_y$$

对 $o_j$ 求导即得精确的残差向量：

$$\nabla_{\mathbf{o}}\, l = \hat{\mathbf{y}} - \mathbf{y}$$

- **预测减观测：** 对 $\hat{\mathbf{y}} = (0.21, 0.69, 0.10)$ 与真鸡 $\mathbf{y} = (0, 1, 0)$，$\nabla_{\mathbf{o}}\, l = (0.21, -0.31, 0.10)$ 按比例抬高鸡、压低对手。
:::

::: {.col .fig}
@fig:ch03-cls-residual-grad
:::
:::
:::

::: {.slide title="权重梯度与全局凸性"}
[链式法则到参数]{.kicker}

::: {.cols .vc}
::: {.col}
对 $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$ 反向传播，得到小批量参数梯度：

$$\nabla_{\mathbf{W}} L = \frac{1}{n}\mathbf{X}^\top(\hat{\mathbf{Y}} - \mathbf{Y}), \qquad \nabla_{\mathbf{b}} L = \frac{1}{n}(\hat{\mathbf{Y}} - \mathbf{Y})^\top\mathbf{1}_n$$

- **模板推拉：** 对单个样本 $\mathbf{x}$，$-\nabla_{\mathbf{w}_j} l = (y_j - \hat{y}_j)\mathbf{x}$ 把真类模板 $\mathbf{w}_y$ 拉向 $\mathbf{x}$、把对手模板 $\mathbf{w}_{j \neq y}$ 推开。
- **全局凸性：** logit Hessian $\nabla^2_{\mathbf{o}}\, l = \mathrm{diag}(\hat{\mathbf{y}}) - \hat{\mathbf{y}}\hat{\mathbf{y}}^\top \succeq \mathbf{0}$ 是类别分布的协方差矩阵，使 $L(\mathbf{W}, \mathbf{b})$ 全局凸。
:::

::: {.col .fig}
@fig:ch03-cls-template-nudge
:::
:::
:::

::: {.slide title="信息论视角：惊讶度、熵与 KL"}
[为何叫交叉熵]{.kicker}

::: {.cols .vc}
::: {.col}
在 Shannon 的信息论中，概率为 $p$ 的事件携带**惊讶度** $-\log p$：

- **分解为熵 + KL 散度：**
  $$H(\mathbf{p}, \hat{\mathbf{p}}) = -\sum_{j=1}^q p_j \log \hat{p}_j = H(\mathbf{p}) + D_{\mathrm{KL}}(\mathbf{p} \,\|\, \hat{\mathbf{p}})$$
- **Gibbs 不等式（$D_{\mathrm{KL}} \ge 0$）：** 因为 $D_{\mathrm{KL}}(\mathbf{p} \,\|\, \hat{\mathbf{p}}) = 0 \iff \hat{\mathbf{p}} = \mathbf{p}$，当预测概率匹配真实条件分布 $\hat{\mathbf{p}} = \mathbf{p}$ 时，期望交叉熵被唯一最小化（正则评分规则）。
:::

::: {.col .fig}
@fig:ch03-cls-entropy-kl
:::
:::
:::

::: {.slide title="交叉熵作为 0–1 误差的光滑代理"}
[准确率 vs. 可微训练]{.kicker}

把样本的分类**间隔**定义为其真类 logit 减去最高的竞争 logit：$m = o_y - \max_{j \neq y} o_j$：

::: {.cols .vc}
::: {.col}
- **零一误差不可微：** $m < 0$ 时分类器犯错、$m > 0$ 时成功。该阶跃函数在可导处导数为 $0$，不提供任何梯度信号。
- **凸上界：** 以比特计的两类交叉熵 $\log_2(1 + e^{-m})$ 是 $0\text{--}1$ 误差的光滑、严格递减的凸上界。
- **错误下界：** 每个被误分类的样本（$m \le 0$）至少产生 $\log 2 \approx 0.693\text{ nats}$（$1\text{ bit}$）的交叉熵损失。
:::

::: {.col .fig}
![](../img/mdl-clf-margin-losses.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="可分数据、无界权重与温度"}
[置信度 vs. 决策边界]{.kicker}

由于 $m > 0$ 后交叉熵仍在下降，最小化它会把预测概率推向 $0$ 与 $1$，即便每个决策都已经正确：

::: {.cols .vc}
::: {.col}
- **线性可分数据上的失控权重：** 若 $(\mathbf{W}, \mathbf{b})$ 把每个训练点都分对（$m^{(i)} > 0$），以 $c \to \infty$ 放缩 $(c\mathbf{W}, c\mathbf{b})$ 会让损失无界地趋于 $0$，决策边界不变；权重衰减（$\frac{\lambda}{2}\|\mathbf{W}\|_F^2$）恢复有限的最小化子。
- **温度缩放：** 在 softmax 前把 logits 除以 $T > 0$：
  $$\hat{\mathbf{y}}(T) = \mathrm{softmax}(\mathbf{o} / T)$$
  $T \to 0$ 时向 argmax 尖锐化，$T \to \infty$ 时向 $(1/q, \ldots, 1/q)$ 展平，不改变 $\operatorname{argmax}_j o_j$ 或准确率。
:::

::: {.col .fig}
![](../img/mdl-clf-temperature.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="概念自查：softmax 不变性与交叉熵"}
[概念自查]{.kicker}

用 softmax 与交叉熵的性质推演以下三题：

1. **平移不变性：** 已知 $\mathrm{softmax}(2, 0, 0) \approx (0.79, 0.11, 0.11)$（因 $e^2 \approx 7.39$），$\mathrm{softmax}(102, 100, 100)$ 是多少？类别 1 的概率是类别 2 的多少倍？
2. **诚实的校准（Gibbs 不等式）：** 对 60% 是衬衫、40% 是 T 恤的含混图像，哪个恒定预测的期望交叉熵更低：$(0.6, 0.4)$ 还是 $(0.9, 0.1)$？
3. **代理误差界：** 若分类器在 $60{,}000$ 张训练图像上的平均交叉熵损失为 $0.10\text{ nats}$，它最多能把多少张训练图像分错？

::: {.d2l-note .fragment .fade-up}
**答案：** **(1)** 每个 logit 减 $100$ 得 $\mathrm{softmax}(2, 0, 0) \approx (0.79, 0.11, 0.11)$，比值 $e^{102-100} = e^2 \approx 7.39$。**(2)** $(0.6, 0.4)$ 给出 $H(\mathbf{p}) = -0.6\log 0.6 - 0.4\log 0.4 \approx 0.67\text{ nats}$，胜过 $(0.9, 0.1)$ 的 $-0.6\log 0.9 - 0.4\log 0.1 \approx 0.98\text{ nats}$。**(3)** 总损失为 $60{,}000 \times 0.10 = 6{,}000\text{ nats}$，每个错误（$m \le 0$）至少付 $\log 2 \approx 0.693\text{ nats}$，故最多 $6{,}000 / 0.693 \approx 8{,}656$ 个错误（$14.4\%$）。
:::
:::

::: {.slide title="小结：softmax 回归的要点"}
[本节小结]{.kicker}

| 概念 | 数学形式 | 关键性质 / 实践角色 |
|:--|:--|:--|
| **独热目标** | $\mathbf{y} \in \{0, 1\}^q,\; y_y = 1,\; \sum_j y_j = 1$ | 所有类别两两等距 $\sqrt{2}$；合法的类别分布 |
| **批量仿射 logits** | $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b} \in \mathbb{R}^{n \times q}$ | $d \cdot q + q$ 个参数（Fashion-MNIST 上 $7{,}850$）；边界为平坦超平面 |
| **softmax 算子** | $\hat{y}_j = \exp(o_j) / \sum_{k=1}^q \exp(o_k)$ | 保序（$\operatorname{argmax} \hat{y}_j = \operatorname{argmax} o_j$）；平移不变（$\mathrm{softmax}(\mathbf{o}+c\mathbf{1}) = \mathrm{softmax}(\mathbf{o})$） |
| **对数几率与 $q=2$ 极限** | $o_i - o_j = \log(\hat{y}_i / \hat{y}_j),\; \hat{y}_1 = \sigma(o_1 - o_2)$ | logit 差即对数几率；两类 softmax 等于二元逻辑回归 |
| **交叉熵损失** | $l(\mathbf{y}, \hat{\mathbf{y}}) = -\log \hat{y}_y = \log\sum_k \exp(o_k) - o_y$ | 负对数似然；对 $(\mathbf{W}, \mathbf{b})$ 凸；上界 $0\text{--}1$ 误差（错误处 $\ge \log 2$） |
| **logit 与权重梯度** | $\nabla_{\mathbf{o}} l = \hat{\mathbf{y}} - \mathbf{y},\; \nabla_{\mathbf{W}} L = \frac{1}{n}\mathbf{X}^\top(\hat{\mathbf{Y}}-\mathbf{Y})$ | 预测减目标；自信的错误上不消失（不同于平方误差） |
| **温度缩放** | $\hat{\mathbf{y}}(T) = \mathrm{softmax}(\mathbf{o} / T),\; T > 0$ | 调节置信度（$T \to 0$ argmax，$T \to \infty$ 均匀），不改变类别预测 |
:::
