# 统计学
:label:`sec_mdl-statistics`

本书中的每一个模型最终都要由一个在留存数据上计算出的数字来评判：测试准确率、验证损失或基准得分。我们往往把这个数字当作模型的内在属性，但它同时也反映了恰好落入测试集的那些具体样本。假设一个分类器在 1,000 道测试题中答对 912 道，准确率为 91.2%。换成来自同一来源的另一套 1,000 道题，它的得分会略高或略低一些，所以 91.2% 实际上只是某个随机变量的一次实现。再假设第二个模型在同一批题上答对了 921 道。它真的更好吗，还是恰好这一批题偏向了它？

统计学通过追问"一个估计量在所有我们从未抽到的替代样本之间会如何波动"来回答这类问题。这些波动服从一个分布——估计量的*抽样分布*——本节的每一个工具都是为了描述它或利用它进行推理而构建的。它的中心与散布告诉我们一个估计是否系统性地偏离目标，以及它散射得有多宽。假设检验检查一个观测到的差异是否恰好落在仅凭偶然就能产生的散布范围之内。置信区间收集数据无法排除的所有参数取值。而当没有闭式公式能描述抽样分布时，自助法直接用手头的数据把它模拟出来。

在深度学习中，这些工具之所以重要，是因为几乎每一个工程决策都依赖于对带噪数字的比较：部署哪个模型、哪个超参数获胜、一个新想法是否真的有效。依据小于自身噪声的差距采取行动，与抛硬币无异。本章前面几节描述了当底层分布已知时数据如何表现，而本节则反其道而行，把观测到的数据转化为带有诚实误差棒的估计。数据甚至不必来自外部世界。当我们用计算机生成的样本取平均来近似一个期望（即蒙特卡洛估计）时，结果只是另一个样本均值，因此同一套理论给出了它的误差棒（:numref:`subsec_mdl-monte-carlo`）。同样，测试准确率的表现就像每道题抛一次的硬币，所以前面章节中的那枚硬币（13 次抛掷 9 次正面）会作为一次合理性检查在途中再次出现。

如果阅读本节后你只想记住三个想法，那就是：均方误差可以干净地分解为偏差的平方加上方差；当原假设为真时，$p$ 值服从均匀分布；置信区间就是假设检验无法拒绝的那些参数取值的集合。初读时，你可以放心地略过关于一致性和德尔塔方法的讨论。但要始终记住一个告诫：下面的每一条保证都假定估计量或检验是在查看数据*之前*选定的。在本节末尾，我们将看到当不满足这一前提时，这些保证会多么轻易地失效。

```{.python .input #statistics-imports}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #statistics-imports}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #statistics-imports}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #statistics-imports}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #mdl-statistics-statistics-1}
from scipy.stats import norm
```

```{.python .input #mdl-statistics-statistics-2}
rng = np.random.default_rng()
```

## 估计量及其抽样分布

在决定该有多信任那个 91.2% 的准确率之前，我们需要给产生它的规则一个精确的名字，并为测试题如何到来建立一个简单的概率模型。

### 估计量与样本比例

*估计量*是将样本 $x_1,\ldots,x_n$ 变换为一个数 $\hat\theta_n$ 的任何规则，这个数旨在近似未知参数 $\theta$。样本均值、样本中位数以及测试集上答对题目的比例都是估计量。因为数据是随机的，$\hat\theta_n$ 也是随机的，它在容量为 $n$ 的重复抽样中的分布就是它的*抽样分布*。

为了给分类器的测试准确率建模，令 $x_i=1$ 表示模型答对第 $i$ 题，否则 $x_i=0$。假设测试题独立地抽取自一个大题库，分类器在题库上的真实准确率为 $\theta$，那么这些示性变量 $x_i$ 是均值为 $\theta$ 的 i.i.d. 伯努利随机变量。我们的估计是 $n$ 道题中答对比例 $\hat\theta$。由期望的线性性，$\mathbb{E}[\hat\theta]=\theta$，并且如 :numref:`sec_prob` 所述，其方差为 $\textrm{Var}(\hat\theta)=\theta(1-\theta)/n$。换言之，样本比例恰好以真实准确率为中心，其典型误差以 $1/\sqrt n$ 的速率收缩。代入 $\theta=0.912$ 和 $n=1{,}000$ 得到标准差 $\sqrt{0.912\cdot0.088/1000}\approx0.0090$，约 0.9 个百分点。由中心极限定理，抽样分布可被高斯分布很好地近似，因此大约 95% 的测试集给出的准确率落在 $\theta$ 的 $\pm1.8$ 个百分点之内。

与其只依赖公式，我们可以直接观测这个抽样分布。让我们为一个真实准确率为 $0.912$ 的分类器模拟 10,000 个独立的、各含 1,000 道题的测试集，并检验所得准确率的均值与散布。

```{.python .input #statistics-estimator-metrics}
theta, n = 0.912, 1000
acc = rng.binomial(n, theta, 10000) / n      # accuracy on 10,000 test sets
print(f'mean {acc.mean():.4f}, std {acc.std():.4f}, '
      f'formula {np.sqrt(theta * (1 - theta) / n):.4f}')
```

正如公式所预测，模拟出的准确率聚集在 $0.912$ 附近，标准差为 $0.0090$。这团代表我们从未抽到的假想测试集准确率的 10,000 个数字，正是本节中每个工具所推理的对象。

现在回到第二个模型，它答对了 921 道题。如果它的得分是在另一个独立的、含 1,000 道题的测试集上测得的，那么两个准确率之间 $0.009$ 的观测差距的标准差将为 $\sqrt{0.0090^2+0.0085^2}\approx0.012$，其中 $0.0085$ 来自把同一公式代入 $0.921$。$0.009$ 的差距只有其自身标准误的约 0.7 倍，远不足以区分两个模型。不过在这里，两个模型是在*同一* 1,000 道题上评估的。在 :numref:`subsec_mdl-paired-comparisons` 中，我们将看到一旦利用了这个共享测试集，比较会变得多么锐利。

### 偏差与方差

估计量可能以两种截然不同的方式偏离真值：平均而言瞄准偏心，或者围绕自身平均值大范围散射。$\hat\theta_n$ 的*偏差*度量第一类误差，即估计量平均值与真实参数之间的系统性偏移，

$$
\textrm{Bias}(\hat\theta_n) = \mathbb{E}[\hat\theta_n] - \theta ,
$$
:eqlabel:`eq_mdl-bias`

其中期望是对样本的随机抽取取的。当偏差对 $\theta$ 的每个可能取值都为零时，我们称该估计量是*无偏的*。*方差*度量第二类误差，即 $\hat\theta_n$ 围绕自身中心波动的幅度，其平方根是*标准误*，

$$
\textrm{Var}(\hat\theta_n) = \mathbb{E}\bigl[(\hat\theta_n - \mathbb{E}[\hat\theta_n])^2\bigr],
\qquad
\textrm{se}(\hat\theta_n) = \sqrt{\textrm{Var}(\hat\theta_n)} .
$$
:eqlabel:`eq_mdl-var_est`

简单地说，偏差告诉我们估计平均落在何处，而标准误告诉我们典型的一次抽取离该平均有多远。在我们的准确率例子中，样本比例的偏差为 $0$，标准误为 $0.009$。注意，方差是围绕估计量自身的均值度量的，而不是围绕 $\theta$：一条完全无视数据、永远输出 $0.5$ 的固执规则方差为零，它的全部误差都来自偏差。

### 样本方差

样本比例是无偏的，这可能让人觉得无偏性是理所当然的。然而，一旦我们试图从数据计算标准误，有偏的估计量立刻就出现了。样本均值的标准误取决于总体方差 $\sigma^2$，而它几乎从不可知，必须从同一个样本中估计。最自然的选择是*代入方差*，即偏离样本均值 $\bar x$ 的平方偏差的平均，

$$
s_0^2 = \frac1n\sum_{i=1}^n (x_i-\bar x)^2 .
$$

出人意料，$s_0^2$ 系统性地偏小。为什么？因为 $\bar x$ 是使*这个*特定样本的平方偏差之和最小的唯一一点。相对于真实均值 $\mu$（另一个不同的点）度量偏差总会得到更大的和，所以用 $\bar x$ 替换 $\mu$ 会缩小分子。

最小的非平凡样本 $n=2$ 让这一收缩的规模一目了然。此时样本均值就是 $x_1$ 与 $x_2$ 的中点，两个偏差都等于 $\pm(x_1-x_2)/2$，于是

$$
\sum_{i=1}^2 (x_i-\bar x)^2 = \frac{(x_1-x_2)^2}{2} .
$$

由于 $x_1$ 与 $x_2$ 独立且均值为 $\mu$、方差为 $\sigma^2$，它们的差 $x_1-x_2$ 均值为 $0$、方差为 $2\sigma^2$。因此右边部分的期望为 $\sigma^2$。如果除以 $n=2$，我们平均得到 $\sigma^2/2$，只有真实方差的一半。改为除以 $n-1=1$ 则平均恢复出 $\sigma^2$。令人惊叹的是，同样的 $n-1$ 修正在每个样本容量 $n$ 下都消除了偏差。

**命题（无偏样本方差）。** *设 $x_1,\ldots,x_n$ i.i.d.，均值为 $\mu$，方差 $\sigma^2$ 有限，且 $n\ge2$。则*

$$
s^2 = \frac{1}{n-1}\sum_{i=1}^n (x_i-\bar x)^2
\qquad\textrm{satisfies}\qquad
\mathbb{E}[s^2] = \sigma^2 .
$$
:eqlabel:`eq_mdl-unbiased-var`

**证明。** 为了比较围绕 $\bar x$ 的偏差与围绕 $\mu$ 的偏差，写 $x_i-\bar x=(x_i-\mu)-(\bar x-\mu)$ 并展开平方。利用 $\sum_i(x_i-\mu)=n(\bar x-\mu)$ 化简交叉项得到

$$
\begin{aligned}
\sum_{i=1}^n (x_i-\bar x)^2
 &= \sum_{i=1}^n (x_i-\mu)^2 - 2(\bar x-\mu)\cdot n(\bar x-\mu) + n(\bar x-\mu)^2 \\
 &= \sum_{i=1}^n (x_i-\mu)^2 - n(\bar x-\mu)^2 .
\end{aligned}
$$

交叉项恰为末项的两倍且符号相反，所以以 $\bar x$ 而非 $\mu$ 为中心，使平方和减去了 $n(\bar x-\mu)^2$。现在对两边取期望。每一项 $\mathbb{E}[(x_i-\mu)^2]$ 都等于 $\sigma^2$，所以第一个和的期望为 $n\sigma^2$。同时，样本均值的方差为 $\sigma^2/n$，故 $\mathbb{E}[n(\bar x-\mu)^2]=\sigma^2$。于是平方偏差之和的期望为 $(n-1)\sigma^2$，除以 $n-1$ 得到 $\mathbb{E}[s^2]=\sigma^2$。$\blacksquare$

记住这个因子的一个好办法是*自由度*。$n$ 个偏差 $x_i-\bar x$ 被约束为总和为零，因此其中只有 $n-1$ 个可以自由变动：从数据中估计 $\bar x$ 用掉了一个自由度。代入方差 $s_0^2$ 的偏差为 $\frac{n-1}{n}\sigma^2-\sigma^2=-\sigma^2/n$，它在小 $n$ 时不可忽略，并随样本增大而消失。

值得注意的一个告诫是：无偏性经不起非线性变换。对凹的平方根函数应用詹森不等式，得 $\mathbb{E}[s]\le\sqrt{\mathbb{E}[s^2]}=\sigma$，且只要 $s$ 不恒等于常数，不等号就是严格的。对 $n=2$ 的高斯数据，样本标准差为 $s=|x_1-x_2|/\sqrt2$，其期望为 $\mathbb{E}[s]=\sigma\sqrt{2/\pi}\approx0.80\,\sigma$。因此，对无偏的方差估计开平方仍会平均低估标准差 20%。

在数值库中，你可以用"德尔塔自由度"标志在这两种分母之间选择：`np.var(x, ddof=0)` 除以 $n$，而 `np.var(x, ddof=1)` 除以 $n-1$。

### 偏差–方差分解
:label:`subsec_mdl-bias-variance-decomposition`

为了观察偏差与方差如何相互作用，让我们构造一个刻意以一方换另一方的估计量。假设我们观测到 $n=30$ 个带噪测量 $x_i\sim\mathcal N(\theta,\sigma^2)$，其中 $\theta=1$，$\sigma=4$。普通的样本均值 $\bar x$ 是无偏的，方差为 $\sigma^2/n=16/30\approx0.533$（标准误 $0.73$）。现在考虑*收缩均值* $c\,\bar x$，其中因子 $0<c<1$，它把样本均值向 $0$ 拉近。向零拉近引入了 $c\theta-\theta=(c-1)\theta$ 的偏差，但也将方差压缩到 $c^2\sigma^2/n$。在 $c=0.65$ 时，偏差为 $-0.35$，而标准误从 $0.73$ 骤降到 $0.47$。:numref:`fig_mdl-sampling-distribution` 并排展示了这两个抽样分布。

![两个 $\theta=1$ 的估计量在 30 次 $\mathcal N(1,16)$ 抽取下的抽样分布。左：样本均值 $\bar x$，偏差为 0，标准误 0.73。右：收缩均值 $0.65\,\bar x$，偏差为 $-0.35$，标准误 0.47。偏差是中心相对 $\theta$ 的偏移；标准误是宽度。](../img/mdl-prob-sampling-distribution.svg)
:label:`fig_mdl-sampling-distribution`

哪个估计量实际上更好？收缩均值系统性地偏离目标，但由于它散射得小得多，它的单次抽取往往比 $\bar x$ 更靠近 $\theta$。要裁定这场比较，我们需要一个同时计入两类误差的单一分数。*均方误差*（MSE）是估计量到真实参数的平均平方距离，

$$
\textrm{MSE}(\hat\theta_n) = \mathbb{E}\bigl[(\hat\theta_n-\theta)^2\bigr] .
$$
:eqlabel:`eq_mdl-mse_est`

方便的是，MSE 干净地分解为我们刚刚定义的两个量。

**命题（偏差–方差分解）。** *若 $\hat\theta_n$ 的方差有限，则*

$$
\textrm{MSE}(\hat\theta_n) = \textrm{Bias}(\hat\theta_n)^2 + \textrm{Var}(\hat\theta_n) .
$$
:eqlabel:`eq_mdl-bias-variance`

**证明。** 设 $m=\mathbb{E}[\hat\theta_n]$ 为估计量的中心，在平方内加减 $m$：

$$
(\hat\theta_n-\theta)^2 = (\hat\theta_n-m)^2 + 2(\hat\theta_n-m)(m-\theta) + (m-\theta)^2 .
$$

现在逐项取期望。第一项给出 $\textrm{Var}(\hat\theta_n)$，第三项是常数 $\textrm{Bias}(\hat\theta_n)^2$。交叉项消失，因为 $m-\theta$ 是常数，而由 $m$ 的定义 $\mathbb{E}[\hat\theta_n-m]=0$。$\blacksquare$

有一种漂亮的几何方式来想象这个恒等式：它是伪装起来的毕达哥拉斯定理。若把随机变量当作配备了内积 $\langle U,V\rangle=\mathbb{E}[UV]$ 的向量，那么零均值涨落 $\hat\theta_n-m$ 与任何常数 $a$ 正交，因为 $\langle\hat\theta_n-m,\,a\rangle=a\,\mathbb{E}[\hat\theta_n-m]=0$。把总误差 $\hat\theta_n-\theta$ 写成这一涨落与常偏差 $m-\theta$ 之和，便把它分解成两条长度分别为 $\textrm{se}$ 与 $|\textrm{Bias}|$ 的垂直直角边，其平方长度之和等于斜边的平方 $\textrm{MSE}$。从这个角度看，$\mathbb{E}[X]$ 是 $X$ 到常数子空间上的正交投影，正是 :numref:`sec_mdl-geometry-linear-algebraic-ops` 中遇到过的那个投影，只是期望扮演了点积的角色。:numref:`fig_mdl-stat-mse-triangle` 展示了这个直角三角形。

![对 30 次 $\mathcal N(1,16)$ 抽取下 $\theta=1$ 的估计量，偏差–方差分解表现为毕达哥拉斯定理。每个估计量位于横坐标 $|\textrm{bias}|$、纵坐标 $\textrm{se}$ 处，因此它到原点的距离为 $\sqrt{\textrm{MSE}}$。把 $\bar x$ 收缩为 $0.65\,\bar x$ 增加了 0.35 的水平直角边，却把垂直直角边从 0.73 缩短到 0.47，将斜边缩减到 0.59，使其落入与 $\bar x$ 同样精确的估计量所构成的虚线圆之内。样本中位数无偏，却位于圆外。](../img/mdl-prob-stat-mse-triangle.svg)
:label:`fig_mdl-stat-mse-triangle`

有了这个分解，我们就能定量地给估计量排序。对我们的 30 观测问题，公式预测样本均值的 MSE 为 $0.533$（全是方差），而收缩均值 $0.65\,\bar x$ 为 $0.123+0.225=0.348$。样本中位数呢？由高斯分布的对称性它是无偏的，但我们还没有它的方差公式。让我们模拟 10,000 个容量为 30 的数据集，并从经验上比较这三个估计量。

```{.python .input #statistics-sampling-distribution}
theta, sigma, n = 1.0, 4.0, 30
data = rng.normal(theta, sigma, (10000, n))   # 10,000 data sets of size 30
estimates = {'mean': data.mean(axis=1),
             '0.65 * mean': 0.65 * data.mean(axis=1),
             'median': np.median(data, axis=1)}
```

对 `estimates` 中的每个估计量，我们计算其在 10,000 个模拟数据集上的经验平方偏差、方差和总 MSE，并将和式 $\textrm{Bias}^2 + \textrm{Var}$ 与我们的解析预测作比较：

```{.python .input #statistics-verify-decomposition}
predicted = {'mean': sigma**2 / n,            # bias^2 + variance, by formula
             '0.65 * mean': (0.35 * theta)**2 + 0.65**2 * sigma**2 / n,
             'median': None}                  # no formula yet
print(f'{"estimator":>12} {"bias^2":>7} {"var":>6} {"MSE":>6} {"predicted":>9}')
for name, est in estimates.items():
    bias2 = (est.mean() - theta) ** 2
    var = est.var()                           # a plain average: divides by the count
    mse = ((est - theta) ** 2).mean()
    pred = '-' if predicted[name] is None else f'{predicted[name]:.3f}'
    print(f'{name:>12} {bias2:7.3f} {var:6.3f} {mse:6.3f} {pred:>9}')
```

模拟印证了公式：样本均值的 MSE 接近 $0.53$，而收缩均值落在 $0.12+0.23=0.35$。样本中位数落后，约为 $0.80$；尽管无偏，其方差大约是 $\bar x$ 的一半再多一点。注意这一要点：有偏估计量可以明显胜过无偏估计量，而无偏并不是精度的保证。

### 收缩均值与权衡

这场比较立刻引出一个实用问题：为了换取更小的方差，我们应该接受多大的偏差？对收缩均值 $c\,\bar x$，我们可以闭式地解出这一权衡。把它的偏差和方差代入 :eqref:`eq_mdl-bias-variance` 得到

$$
\textrm{MSE}(c) = (1-c)^2\theta^2 + c^2\frac{\sigma^2}{n} .
$$

当我们把 $c$ 向零收缩时，平方偏差增大而方差下降。对 $c$ 求导并令 $-2(1-c)\theta^2+2c\,\sigma^2/n=0$，得到最优收缩因子及其最小误差，

$$
c^\star = \frac{\theta^2}{\theta^2+\sigma^2/n},
\qquad
\textrm{MSE}(c^\star) = \frac{\theta^2\,\sigma^2/n}{\theta^2+\sigma^2/n} < \frac{\sigma^2}{n} .
$$

注意，最优收缩总是胜过未收缩的样本均值，并且当噪声 $\sigma^2/n$ 相对于信号 $\theta^2$ 较大时收益最大。对于我们贯穿全节的数字（$\theta=1$，$\sigma=4$，$n=30$），公式给出 $c^\star=1/1.533\approx0.65$，正是我们先前选的因子，并把 MSE 从 $0.533$ 降到 $0.348$。:numref:`fig_mdl-bias-variance-u-curve` 将两个误差分量及其总和随 $c$ 的变化画在一起。这里经典的 U 形曲线是精确的，因为它就是一条递减的抛物线与一条递增的抛物线之和。

![对 $\theta=1$、$\sigma=4$、$n=30$，收缩均值 $c\,\bar x$ 的平方偏差与方差随 $c$ 的变化。其总和（MSE）在 $c^\star\approx0.65$ 处达到最小，降到 0.35，而 $c=1$ 处未收缩的样本均值为 0.53。](../img/mdl-prob-bias-variance-u-curve.svg)
:label:`fig_mdl-bias-variance-u-curve`

当然，这里有一个陷阱：$c^\star$ 依赖于未知参数 $\theta$，所以我们无法直接从数据算出它。更糟的是，在不知道 $\theta$ 的情况下选择一个固定的收缩因子可能适得其反。如果真实均值为 $\theta=10$，仍用 $c=0.65$ 将带来 $-3.5$ 的偏差和 $12.25+0.23\approx12.5$ 的 MSE，比 $\bar x$ 的 $0.533$ 差二十多倍。向 $0$ 收缩只有在真值确实靠近 $0$ 时才有帮助。习题 :exref:`ex_mdl-statistics-shrinking-mean` 探讨了把 $\theta$ 的估计代入 $c^\star$ 会发生什么，而习题 :exref:`ex_mdl-statistics-stein` 揭示了一个著名的意外：在三维或更高维，类似的由数据驱动的收缩对*每一个* $\theta$ 都胜过样本均值。

同样的偏差–方差权衡支配着有监督预测。在任一固定输入 $x$ 处，在随机数据集上训练的模型的预测 $\hat f(x)$ 是真实回归函数 $f^*(x)$ 的估计量。它在一条新标签上的期望平方误差等于该估计量的 MSE 加上标签噪声的不可约方差（:numref:`sec_generalization_basics`）。在许多模型族上，增加灵活性会降低偏差而增大方差，而正则化的作用很像收缩因子 $c$ :cite:`Geman.Bienenstock.Doursat.1992`。不过要记住，现代过参数化模型的测试误差并不总是简单的 U 形：越过模型完全拟合训练数据的插值阈值之后，测试误差可以再次下降（:numref:`subsec_mdl-double-descent-example`）。

### 一致性与有效性

偏差和方差在固定样本容量 $n$ 下评价估计量。另一个问题是，随着数据越积越多会发生什么：估计最终会锁定真值吗？如果估计量 $\hat\theta_n$ *依概率收敛*到 $\theta$，我们就称它是*一致的*，即

$$
P\bigl(|\hat\theta_n-\theta|>\varepsilon\bigr)\to 0
\quad\textrm{as } n\to\infty,\ \textrm{for every } \varepsilon>0 ,
$$

记作 $\hat\theta_n\xrightarrow{P}\theta$。直观地说，对任何容差 $\varepsilon>0$，偏离 $\theta$ 超过 $\varepsilon$ 的概率随样本增大而收缩到零。

偏差–方差分解给了我们一条检验一致性的捷径。把马尔可夫不等式（:numref:`sec_mdl-random_variables`）应用于非负随机变量 $(\hat\theta_n-\theta)^2$，以 $\varepsilon^2$ 为阈值，可以直接用 MSE 界住大误差的概率：

$$
P\bigl(|\hat\theta_n-\theta|>\varepsilon\bigr)
\le \frac{\textrm{MSE}(\hat\theta_n)}{\varepsilon^2}
= \frac{\textrm{Bias}(\hat\theta_n)^2+\textrm{Var}(\hat\theta_n)}{\varepsilon^2} .
$$

因此，若偏差和方差都随 $n\to\infty$ 消失，估计量必定是一致的。两个条件单独都不够。只保留第一条观测，$\hat\theta_n=x_1$ 对每个 $n$ 都无偏，但其方差停在 $\sigma^2$ 不动，所以永不收敛。反过来，$\bar x+1$ 的方差为 $\sigma^2/n\to0$，却收敛到错误的值。代入方差 $s_0^2$ 则展示了愉快的中间地带：尽管它在每个有限的 $n$ 下都是有偏的，其偏差 $-\sigma^2/n$ 和方差（假设四阶矩有限）都随 $n$ 增大而消失，所以它是一致的。

将这一界应用于样本均值，便得到使"取平均"得以成立的基础结果。

**命题（弱大数定律）。** *若 $x_1,\ldots,x_n$ i.i.d.，均值为 $\mu$，方差 $\sigma^2$ 有限，则样本均值 $\bar x_n=\frac1n\sum_{i=1}^n x_i$ 满足*

$$
P\bigl(|\bar x_n - \mu| > \varepsilon\bigr) \le \frac{\sigma^2}{n\,\varepsilon^2}
\quad\textrm{for every } \varepsilon > 0,
\qquad\textrm{so}\qquad
\bar x_n \xrightarrow{P} \mu .
$$
:eqlabel:`eq_mdl-lln`

**证明。** 由期望的线性性，$\mathbb{E}[\bar x_n]=\mu$，所以偏差为零。由于变量相互独立，它们和的方差等于方差之和，得 $\textrm{Var}(\bar x_n)=n\sigma^2/n^2=\sigma^2/n$。把 $\textrm{MSE}=\sigma^2/n$ 代入上面的马尔可夫界即得不等式，其右边随 $n\to\infty$ 趋于零。$\blacksquare$

事实上，在仅有有限均值 $\mathbb{E}|x_1|<\infty$ 这一更弱的假设下该定律仍然成立，只是证明更长 :cite:`Wasserman.2013`。这个简单的定理支撑着机器学习的许多内容：它解释了为什么积分的蒙特卡洛估计会收敛、为什么大测试集上的准确率反映真实准确率、为什么平均训练损失能跟踪期望损失。话虽如此，这个界本身相当松。对我们那个在 1,000 道题上准确率 91.2% 的分类器，它只保证测试准确率偏离 $\theta$ 超过 3 个百分点的概率至多为 $0.0803/(1000\cdot0.03^2)\approx0.09$，而高斯近似给出的概率接近 $0.001$。它真正的力量在于普适性：除有限方差外它不假设任何东西。在 :numref:`sec_mdl-concentration-generalization` 中，当更强的尾部假设成立时，我们会推导出紧凑得多的界。

一致性只是一个基线；它无法区分两个一致的估计量。在无偏估计量之中，方差较小者更*有效*，即用更少的样本达到同样的精度。对高斯数据，样本均值与样本中位数对 $\mu$ 都是无偏的，但对大 $n$，中位数的方差约为 $\frac{\pi}{2}\,\sigma^2/n$（习题 :exref:`ex_mdl-statistics-median-se`）。因此，中位数需要约 $\pi/2\approx1.57$ 倍的数据才能匹配均值的标准误，其有效性为 $2/\pi\approx64\%$。我们 $n=30$ 的模拟已暗示了这一比例：$0.80$ 对 $0.53$。相比之下，样本比例在伯努利参数的一切无偏估计量中方差最小，这是一个基本下界，称为克拉默–拉奥界（:numref:`subsec_mdl-cramer-rao`）。

### 蒙特卡洛估计
:label:`subsec_mdl-monte-carlo`

到目前为止，我们的样本都来自外部数据：测试题、带噪测量或训练运行。然而，大数定律并不在乎样本从何而来，这使样本均值成为一个强大的计算工具。我们在深度学习中遇到的绝大多数期望（一个期望损失、一个归一化常数，或两者的梯度）都是没有闭式的积分，往往跨越数千维，数值网格在那里贵得离谱。即便我们无法构造网格，通常仍能抽取样本。这一思想可追溯到最早的电子计算机 :cite:`Metropolis.Ulam.1949`：要对密度为 $p$ 的随机变量 $X$ 近似 $\mathbb{E}[g(X)]$，从 $p$ 抽取独立样本 $x_1,\dots,x_n$，并对函数值取平均，

$$
\mathbb{E}[g(X)] \approx \frac{1}{n}\sum_{i=1}^n g(x_i).
$$
:eqlabel:`eq_mdl-monte-carlo`

你可以把**蒙特卡洛**估计想成一个求积点随机选取且权重同为 $1/n$ 的黎曼和，它在密度 $p$ 高的地方自动放置更多的点。由大数定律 :eqref:`eq_mdl-lln`，这个平均是无偏的，且当 $n\to\infty$ 时收敛到 $\mathbb{E}[g(X)]$。其收敛速率由它的方差支配：若 $X_1,\dots,X_n$ i.i.d.，密度为 $p$，且 $\sigma^2=\textrm{Var}(g(X))$ 有限，则

$$
\textrm{Var}\Bigl(\frac1n\sum_{i=1}^ng(X_i)\Bigr)=\frac{\sigma^2}{n}.
$$
:eqlabel:`eq_mdl-mc-variance`

这里在数学上并没有什么新东西：这就是大数定律中样本均值的 $\sigma^2/n$ 方差，只是 $g(X_i)$ 扮演了 $x_i$ 的角色（:numref:`sec_mdl-joint-distributions`）。令人惊叹的是它的推论。均方根误差按 $\sigma/\sqrt n$ 收缩。表面上看这很慢：多获得一位十进制精度需要多 100 倍的样本。然而，$x$ 的维数从未出现在指数里，而这种与维数无关性正是抽样在高维中可行的全部理由。唯一的本质要求是方差有限；如 :numref:`sec_mdl-random_variables` 所见，重尾会让平均失灵（见习题 :exref:`ex_mdl-random-variables-heavy-tail-averages`）。

与确定性网格作个比较。在 $d$ 维中达到网格间距 $\epsilon$ 需要 $N=\epsilon^{-d}$ 个求积点。:numref:`sec_mdl-integral_calculus` 的左端点规则的误差正比于 $\epsilon=N^{-1/d}$，而像*中点规则*（在每个胞的中心取值）这样的二阶规则将其改进为 $\epsilon^2=N^{-2/d}$。与此同时，蒙特卡洛在每个维度都保持 $N^{-1/2}$ 的速率。在一维，中点网格轻松获胜；$d=4$ 时指数打平；到 $d=10$，网格放慢到 $N^{-1/5}$，而蒙特卡洛仍以 $N^{-1/2}$ 收敛。虽然分子 $\sigma$ 仍可随 $d$ 增长，但指数永不退化（习题 :exref:`ex_mdl-integral-calculus-grids-monte-carlo`）。

让我们在一个具体的积分上看看这个 $1/\sqrt n$ 速率：$\int_0^1e^{-x^2}dx=\mathbb{E}[e^{-U^2}]$，其中 $U$ 在 $[0,1]$ 上均匀。它的精确值为 $\tfrac{\sqrt\pi}2\operatorname{erf}(1)=0.746824$。下面我们跟踪跨十的幂次的滚动平均，把实际误差与预测的量级 $\sigma/\sqrt n$ 比较，其中 $\sigma=\mathrm{sd}(e^{-U^2})\approx0.2$ 由样本估计。

```{.python .input #integral-monte-carlo}
exact = math.sqrt(math.pi) / 2 * math.erf(1)
g = np.exp(-rng.uniform(size=10**5)**2)             # g(U), U uniform on [0, 1]
running = np.cumsum(g) / np.arange(1, 10**5 + 1)    # average of the first n
sigma = g.std()
for n in [10, 100, 1000, 10000, 100000]:
    print(f'n={n:<6}  estimate={running[n - 1]:.5f}  '
          f'error={abs(running[n - 1] - exact):.1e}  sigma/sqrt(n)={sigma / n**0.5:.1e}')
print(f'exact (sqrt(pi)/2) erf(1) = {exact:.6f}')
```

观测到的误差紧贴预测的 $\sigma/\sqrt n$ 量级，不过每一行仍只是一次随机实现：单个误差很少超过 $\sigma/\sqrt n$ 的两三倍，偶尔又远低于它。为了看清误差如何随样本容量连续变化，让我们把一条滚动平均在 200 个对数间距的 $n$ 值上画出来，并在旁边画上 200 次独立运行的均方根误差——那正是 :eqref:`eq_mdl-mc-variance` 所预测的量。

```{.python .input #mdl-integral-calculus-monte-carlo-estimation-1}
n = np.unique(np.logspace(1, 5, 200).astype(int))
sq = np.zeros(len(n))
for _ in range(200):                                # 200 independent runs
    g_run = np.exp(-rng.uniform(size=10**5)**2)
    sq += (np.cumsum(g_run)[n - 1] / n - exact)**2
rms = np.sqrt(sq / 200)                             # root-mean-square error
ratio = rms * np.sqrt(n) / sigma
print(f'RMS error / (sigma/sqrt(n)) over all n: {ratio.min():.2f} to {ratio.max():.2f}')
d2l.plot(n, [np.abs(running[n - 1] - exact), rms, sigma / np.sqrt(n)],
         'samples n', 'error', xscale='log', yscale='log',
         legend=['one run', 'RMS over 200 runs', 'sigma / sqrt(n)'])
```

注意两条曲线的差别。单条滚动平均在理论线上下徘徊，因为相邻 $n$ 处的值几乎共享全部相同的样本，且每当误差穿过零时它会急剧下探。相比之下，对 200 次独立运行取平均的均方根误差在所有 $n$ 处都保持在 $\sigma/\sqrt n$ 的约 20% 以内，以 $-\tfrac12$ 的斜率在全部四个数量级上稳定下降。

## 假设检验

误差棒告诉我们单个估计有多不确定，但机器学习中的大多数决策是把两个估计拿来比较：新的架构、优化器或正则化技巧是否真的胜过了基线？在这一小节中，我们先通过模拟从零构建一个比较检验，然后推导它的闭式对应物，最后问一个实验需要多少数据才能可靠地检测出真实的提升。

### 两个模型的比较

训练神经网络本质上是随机的：权重初始化、数据打乱和 dropout 掩码都随随机种子变化，所以把同一个训练脚本运行两次会得到略有不同的测试准确率。假设我们对模型 A 和模型 B 各训练 20 个种子并记录它们的测试准确率。设想种子间噪声使单次运行移动约一个百分点，而模型 B 确实好 0.8 个百分点。仅凭这 40 个数字，我们能看出 B 更好吗？自然的概括是两个平均准确率之差，它将作为我们的*检验统计量*。

每一个假设检验都始于构造它试图推翻的怀疑性主张。这里，*原假设* $H_0$ 断言两列准确率来自同一个分布，即两个模型平均而言表现相同。*备择假设* $H_A$ 断言它们的分布不同。然后我们问：如果 $H_0$ 为真，看到至少与我们一样大的差距会有多令人惊讶？如果这个差距在仅凭偶然的情况下极不可能出现，我们就*拒绝* $H_0$；否则，我们*未能拒绝*它。这种不对称的措辞是有意的：未能拒绝 $H_0$ 并不证明两个模型相等，正如法庭上"无罪"的判决并不证明清白。

### 置换检验
:label:`subsec_mdl-permutation-test`

要判断观测到的差距在 $H_0$ 下是否令人惊讶，我们需要知道它在 $H_0$ 成立时的分布，称为*零分布*。令人惊叹的是，我们可以在不假设高斯性或任何其他参数形式的情况下，直接从数据构造这个分布，使用的就是*置换检验* :cite:`Fisher.1935`。逻辑很简单：如果两列数字真的来自同一个分布，那么标签"A"和"B"就不携带任何信息。把 40 个数字任意重新分配成两组各 20 个，本应与我们所观测到的划分同样可能。通过打乱标签、重算均值差距并重复 $R$ 次，我们描绘出纯偶然产生的差距范围。下面的辅助函数将全部 $R$ 次打乱一次性向量化，并统计打乱后的差距在绝对值上至少与观测值一样大的次数。

```{.python .input #mdl-statistics-the-permutation-test-1}
def perm_p(acc_a, acc_b, rng, R=2000):
    """Two-sided permutation p-value and the R shuffled gaps."""
    k = len(acc_a)
    observed = acc_b.mean() - acc_a.mean()
    pooled = np.tile(np.concatenate([acc_a, acc_b]), (R, 1))
    shuffled = rng.permuted(pooled, axis=1)    # R relabelings
    gaps = shuffled[:, k:].mean(1) - shuffled[:, :k].mean(1)
    p = (1 + (np.abs(gaps) >= abs(observed)).sum()) / (R + 1)
    return p, gaps
```

把观测到的标签安排也算作 $R+1$ 次打乱之一，就得到*$p$ 值*，

$$
p = \frac{1+\#\{r:\ |\textrm{gap}_r|\ge|\textrm{gap}_{\textrm{obs}}|\}}{R+1} ,
$$

它估计的是在 $H_0$ 下看到至少与实际所见同样极端的差距的概率。极小的 $p$ 值意味着，如果标签毫无意义，如此大的差距将很少出现。注意这个 $p$ 值是*双侧的*：任一方向上的大差距都算作不利于 $H_0$ 的证据。（如果我们只问 B 是否胜过 A，单侧检验将只统计不小于观测到的正差距的那些打乱差距。）

在查看数据之前，我们承诺一个*显著性水平* $\alpha$，习惯上取 $\alpha=0.05$，并约定只要 $p\le\alpha$ 就拒绝 $H_0$。让我们用上面的数字运行一次模拟实验，看看这个检验如何工作。

```{.python .input #statistics-permutation-test}
k = 20                                       # training seeds per model
acc_a = rng.normal(0.850, 0.010, k)          # per-seed accuracy, model A
acc_b = rng.normal(0.858, 0.010, k)          # model B: a true gap of 0.008
p, gaps = perm_p(acc_a, acc_b, rng, R=10000)
observed = acc_b.mean() - acc_a.mean()
print(f'observed gap {observed:.4f}, permutation p-value {p:.3f}')
```

因为每次实验都抽取新的种子，观测到的差距在每次运行中围绕真实的 $0.008$ 波动。在大多数运行中，$p$ 降到 $0.05$ 以下、检验拒绝 $H_0$，但在显著的少数运行中它未能拒绝，这里可能就是如此。在整整一个百分点的种子噪声下，每个模型 20 个种子并不总能捕捉到 0.8 个百分点的提升。稍后我们会精确测量这种情况发生的频率，并看到它反映的是实验的样本量，而非检验本身的缺陷。

把打乱差距的直方图与观测差距（及其负镜像）画在一起，可以直观地看到零分布。

```{.python .input #mdl-statistics-the-permutation-test-2}
counts, edges = np.histogram(gaps, bins=50)
centers = (edges[:-1] + edges[1:]) / 2
top = counts.max()
d2l.plot([centers, [observed] * 2, [-observed] * 2],
         [counts, [0, top], [0, top]], 'gap under label shuffling', 'count',
         legend=['shuffled gaps', '±observed gap'],
         fmts=('-', 'm--', 'm--'))
```

尽管置换检验没有对数据的形状作任何假设，打乱差距仍汇聚成一条以零为中心的漂亮钟形曲线，而观测差距通常落在某一侧的尾部。最妙的是，这一完全相同的配方适用于*任何*两组比较的汇总统计量：中位数之差、错误率或验证损失。（以闭式比较均值时，它的经典对应物是 Welch $t$ 检验。）每个假设检验都遵循同样的纪律：先陈述 $H_0$ 与 $H_A$，固定 $\alpha$ 并选择足以检测有意义效应的样本量，然后才收集数据、计算 $p$ 值，并在 $p\le\alpha$ 时拒绝 $H_0$。

### $z$ 检验

打乱是从经验上构建零分布的，而假设数据为高斯且方差已知，则为我们给出 $p$ 值和检出率的闭式公式。设 $x_1,\ldots,x_n$ i.i.d. $\mathcal N(\mu,\sigma^2)$ 且 $\sigma$ 已知，我们希望检验 $H_0\!:\mu=0$。将样本均值用其标准误标准化，得到检验统计量

$$
T = \frac{\sqrt n\,\bar x}{\sigma} .
$$

在 $H_0$ 下，$\bar x\sim\mathcal N(0,\sigma^2/n)$，所以 $T$ 服从标准正态分布。记 $\Phi$ 为标准正态的 c.d.f.，$z_q$ 为其 $q$ 分位数，由 $\Phi(z_q)=q$ 定义（例如 $z_{0.975}\approx1.96$）。双侧 $p$ 值为 $2(1-\Phi(|T|))$，所以条件 $p\le\alpha$ �价于 $|T|\ge z_{1-\alpha/2}$。在 $\alpha=0.05$ 时，只要样本均值偏离 $0$ 超过 $1.96$ 个标准误，我们就拒绝 $H_0$。:numref:`fig_mdl-statistical_significance` 高亮了这两个拒绝尾部。

![双侧 $z$ 检验在 $\alpha=0.05$ 时的拒绝域。在 $H_0$ 下，标准化统计量服从标准正态分布：中间区域拥有概率 $1-\alpha=0.95$，而 $\pm1.96$ 之外的两个尾部合计拥有 $\alpha$。在任一尾部观测到统计量在 $H_0$ 下都很罕见，因此我们拒绝 $H_0$。](../img/mdl-prob-significance.svg)
:label:`fig_mdl-statistical_significance`

我们的两模型比较有一个直接的两样本版本。设每个模型有 $k$ 个独立种子、种子间标准差为 $\sigma$，则均值差距 $\bar x_B-\bar x_A$ 的方差为 $2\sigma^2/k$，故 $T=(\bar x_B-\bar x_A)/(\sigma\sqrt{2/k})$ 在 $H_0$ 下是标准正态。代入 $\sigma=0.01$ 和 $k=20$ 得到差距的标准误为 $0.0032$。因此，$0.008$ 的真实提升位于零点以上 $2.5$ 个标准误处，越过了 $1.96$ 的阈值，但优势并不宽裕。

### 两类错误与功效
:label:`subsec_mdl-power`

任何假设检验都可能以两种方式出错，好的实验设计将二者都控制在手。*第一类错误*（或假阳性）发生在我们拒绝了为真的 $H_0$ 时，宣称了一个并不存在的提升。*第二类错误*（或假阴性）发生在我们未能拒绝为假的 $H_0$ 时，错过了一个真正的提升。它们的概率是

$$
\alpha = P(\textrm{reject } H_0 \mid H_0 \textrm{ true}),
\qquad
\beta = P(\textrm{fail to reject } H_0 \mid H_0 \textrm{ false}),
$$

其中 $\beta$ 在某个特定备择下取值，例如真实差距为 0.8 个百分点。补 $1-\beta$ 称为检验的*功效*：实验真正检测到该效应的概率。:numref:`fig_mdl-type-i-ii-matrix` 总结了四种可能的结果。

![假设检验的 $2\times 2$ 决策矩阵：对角线上是正确的决策，非对角线上是第一类错误（率 $\alpha$）和第二类错误（率 $\beta$），正确拒绝的格子里是统计功效（$1-\beta$）。](../img/mdl-prob-type-i-ii-matrix.svg)
:label:`fig_mdl-type-i-ii-matrix`

为什么"当 $p\le\alpha$ 时拒绝"这一简单规则能保证第一类错误率恰为 $\alpha$？因为在 $H_0$ 下，$p$ 值在 $[0,1]$ 上均匀分布。这个事实值得证明：它不仅解释了显著性水平的含义，也是后面理解多重检验的关键。

**命题（$p$ 值在原假设下均匀分布）。** *设检验统计量 $T$ 在 $H_0$ 下有连续 c.d.f. $F$，并设 $p=1-F(T)$（单侧）或 $p=2\min\{F(T),1-F(T)\}$（双侧）。则对每个 $\alpha\in[0,1]$ 都有 $P_{H_0}(p\le\alpha)=\alpha$。*

**证明。** 我们先证明 $U=F(T)$ 在 $[0,1]$ 上均匀。对任意 $u\in(0,1)$，设 $t_u$ 为满足 $F(t)=u$ 的最大 $t$；这样的值存在，因为 $F$ 连续且从 $0$ 取到 $1$。由于 $F$ 不减，$F(T)\le u$ 当且仅当 $T\le t_u$，于是 $P(U\le u)=F(t_u)=u$。对单侧 $p$ 值，立即可得 $P(1-U\le\alpha)=P(U\ge1-\alpha)=\alpha$。对双侧 $p$ 值，事件 $2\min\{U,1-U\}\le\alpha$ 意味着 $U\le\alpha/2$ 或 $U\ge1-\alpha/2$；这两个不相交的事件各有概率 $\alpha/2$，所以它们的并的概率为 $\alpha$。$\blacksquare$

对置换 $p$ 值，一个更简单的计数论证给出同样的保证。在 $H_0$ 下，观测到的标签安排与 $R$ 次随机打乱完全可交换，所以观测差距等可能地落在 $R+1$ 个名次的任何一个上。因此，$p\le\alpha$ 仅当观测差距按绝对值排在最大的 $\lfloor\alpha(R+1)\rfloor$ 名之内时发生，从而 $P_{H_0}(p\le\alpha)\le\alpha$（并列只会使 $p$ 增大）。这正是分子分母中的 $+1$ 重要的原因：它确保水平为 $\alpha$ 的检验拒绝真实原假设的频率至多占比 $\alpha$。

当 $H_0$ 为假时，$p$ 值的分布会怎样？为了看清对比，让我们模拟 2,000 次每模型 20 个种子的两样本 $z$ 检验，先在没有真实差距的情况下，再在我们 $0.008$ 的真实差距下，并把得到的 $p$ 值以十个等宽的箱子作直方图。

```{.python .input #mdl-statistics-two-kinds-of-error-and-power-1}
se = 0.010 * np.sqrt(2 / k)                  # se of the gap, k seeds per model
for gap in (0.0, 0.008):
    acc_a = rng.normal(0.850, 0.010, (2000, k))
    acc_b = rng.normal(0.850 + gap, 0.010, (2000, k))
    T = (acc_b.mean(axis=1) - acc_a.mean(axis=1)) / se
    p = 2 * norm.sf(np.abs(T))                # two-sided z-test p-values
    hist = np.histogram(p, bins=10, range=(0, 1))[0] / 2000
    print(f'gap {gap:.3f}:', ' '.join(f'{h:.2f}' for h in hist),
          f'  p <= 0.05: {np.mean(p <= 0.05):.2f}')
```

当 $H_0$ 成立（差距 $0.000$）时，直方图是平的：大约十分之一的 $p$ 值落在每个箱中，约 5% 落在 $0.05$ 处或以下。当存在 $0.008$ 的真实差距时，$p$ 值急剧堆积在零附近：约 80% 落在 $0.1$ 以下，70% 到 74% 落在 $0.05$ 处或以下。这一拒绝比例就是检验的功效，下面的闭式公式预测它为 $0.72$。

在推导这个公式之前，值得防范对 $p$ 值的两种经典误读 :cite:`Wasserstein.Lazar.2016`。第一，$p$ 值是*在 $H_0$ 为真的前提下*看到至少这样极端的数据的概率；它*不是* $H_0$ 为真的概率（后者需要先验和贝叶斯法则）。第二，大的 $p$ 值并不证明 $H_0$ 成立；它只告诉我们实验未能检测到效应，也许是因为缺乏这样做的功效。

让我们对单样本 $z$ 检验显式地计算这个功效。当真实均值为 $\mu\ne0$ 时，统计量 $T$ 是均值 $\sqrt n\,\mu/\sigma$、方差 1 的正态变量。定义*标准化效应* $\delta=|\mu|/\sigma$（以噪声为单位度量的效应大小），检验在 $|T|\ge z_{1-\alpha/2}$ 时拒绝，这发生的概率为

$$
1-\beta \approx \Phi\bigl(\delta\sqrt n - z_{1-\alpha/2}\bigr) ,
$$

其中舍去了可忽略的相反尾部 $\Phi(-\delta\sqrt n-z_{1-\alpha/2})$。因此功效随效应大小 $\delta$ 和 $\sqrt n$ 增长。对 $\delta=1$ 的大效应，即便 $n=8$ 个观测也给出功效 $\Phi(2.83-1.96)\approx0.81$。

在我们的两样本模型比较中，统计量的均值为 $\delta\sqrt{k/2}$，其中 $\delta=0.008/0.010=0.8$，所以每模型 $k$ 个种子的 $z$ 检验功效为 $\Phi(0.8\sqrt{k/2}-1.96)$：20 个种子时约 $0.72$，5 个种子时仅 $0.24$。由于该公式假设我们预先知道 $\sigma$，让我们检验一下什么都不预先估计的置换检验，对每个种子预算在 400 次全新模拟实验中的表现。

```{.python .input #mdl-statistics-two-kinds-of-error-and-power-2}
def power(k, gap, rng, num_experiments=400):
    """Fraction of fresh experiments in which the permutation test rejects."""
    rejections = 0
    for _ in range(num_experiments):
        acc_a = rng.normal(0.850, 0.010, k)
        acc_b = rng.normal(0.850 + gap, 0.010, k)
        rejections += perm_p(acc_a, acc_b, rng)[0] <= 0.05
    return rejections / num_experiments

for k in (20, 5):
    print(f'{k:2d} seeds: rejects in {power(k, 0.008, rng):.2f} of runs, '
          f'formula {norm.cdf(0.8 * np.sqrt(k / 2) - 1.96):.2f}')
```

在 400 次运行中，置换检验在 20 个种子时约 70% 的实验中拒绝，5 个种子时只有约 20%（每个比率在每次运行间波动约两个百分点）。两个数字都略低于 $z$ 检验公式，因为置换检验实际上是在从数据中估计噪声，这要付出少量功效的代价。于是，即便有 20 个种子，我们的实验大约十次里三次错过真实的 0.8 个百分点提升；只有 5 个种子时，五次里四次错过。功效为 $0.2$ 的"未能拒绝"几乎不告诉我们任何东西。实践中，实验者通常追求至少 $0.8$ 的功效。

### 样本量

与其事后发现实验功效不足，不如预先规划样本量。令功效公式等于 $1-\beta$，得 $\delta\sqrt n-z_{1-\alpha/2}=z_{1-\beta}$，解出 $n$，就得到以显著性水平 $\alpha$、功效 $1-\beta$ 检测标准化效应 $\delta$ 所需的样本量：

$$
n = \frac{\bigl(z_{1-\alpha/2} + z_{1-\beta}\bigr)^{2}}{\delta^{2}} .
$$
:eqlabel:`eq_mdl-power-sample-size`

注意陡峭的 $1/\delta^2$ 缩放：把目标效应大小减半需要四倍的数据。对 $\alpha=0.05$、功效 $0.8$ 这一标准基准，我们有 $z_{0.975}\approx1.960$ 和 $z_{0.8}\approx0.842$，化简后得到好用的经验法则 $n\approx7.85/\delta^2$。:numref:`fig_mdl-power` 画出了相应的跨效应大小的功效曲线。

![双侧 $z$ 检验在 $\alpha=0.05$ 时随样本容量 $n$ 变化的功效，每个标准化效应 $\delta$ 一条曲线。每条曲线从 $\alpha$ 附近（虚线）起步——那里检验只是凭偶然拒绝——并攀升至 $1$。虚线标出 $0.8$ 的功效目标，在 $n\propto 1/\delta^2$ 处达到：$\delta=1$ 约需 8 个观测，$\delta=0.01$ 则升至约 78,500。](../img/mdl-prob-power.svg)
:label:`fig_mdl-power`

当比较两组独立的、各 $k$ 个观测、公共标准差为 $\sigma$ 的数据时，差值的方差加倍为 $\textrm{Var}(\bar x_B-\bar x_A)=2\sigma^2/k$。相应地，每组所需的样本量也加倍：

$$
k = \frac{2\bigl(z_{1-\alpha/2} + z_{1-\beta}\bigr)^{2}}{\delta^{2}},
\qquad \delta = \frac{|\mu_B-\mu_A|}{\sigma} .
$$
:eqlabel:`eq_mdl-two-sample-size`

对我们的模型比较，$\delta=0.8$，达到 80% 功效需要每模型 $k=2\cdot7.85/0.64\approx25$ 个种子，这解释了为什么 20 个种子差之毫厘。

### 配对比较
:label:`subsec_mdl-paired-comparisons`

现在回到开篇的谜题：两个分别在 1,000 道题中得 912 分和 921 分的分类器。前面我们注意到，把两个得分当作独立的会使差距被噪声淹没。然而关键在于，两个模型回答的是*相同*的 1,000 道题。有些题对两个模型都容易，有些对两个模型都难，而非配对的分析把所有这些共享的题目难度都归入了噪声。

*配对*比较直接使用逐题差异 $d_i\in\{-1,0,1\}$——定义为模型 B 在第 $i$ 题的答对情况减去模型 A 的——剥离掉这份共享的变异。每当两个模型一致时，$d_i=0$。假设它们在 41 道题上不一致：仅 B 答对 25 道，仅 A 答对 16 道，给出 $+9$ 的净领先（0.9 个百分点）。在两个模型可互换的原假设下，每一次不一致都像一次公平的掷硬币，等可能地偏向 A 或 B。因此合适的零模拟是对每个非零 $d_i$ 随机翻转符号，这一做法称为*符号翻转置换检验*。让我们对这 41 次不一致运行它。

```{.python .input #mdl-statistics-paired-comparisons}
d = np.r_[np.ones(25), -np.ones(16), np.zeros(959)]   # B only, A only, agree
nonzero = d[d != 0]                                    # agreements never change
signs = rng.choice([-1, 1], size=(100000, len(nonzero)))
flipped = (signs * nonzero).sum(axis=1) / len(d)       # gaps under H_0
p = (1 + (np.abs(flipped) >= abs(d.mean())).sum()) / (len(flipped) + 1)
print(f'gap {d.mean():.3f}, sign-flip p-value {p:.2f}')
```

符号翻转检验给出 $p\approx0.21$（把随机符号翻转换成精确的二项概率，就得到 McNemar 检验）。与之相比，对完全相同的计数做非配对分析只得到 $0.7$ 个标准误的差距和 $p\approx0.47$。配对把差距的标准误砍半，从 $0.012$ 降到 $\sqrt{41}/1000\approx0.006$，因为 959 道两个模型一致的题不再注入噪声。尽管如此，41 次不一致中 25 比 16 的分裂仍太小而缺乏说服力：1,000 道题的测试上九道题的领先不足以确立模型 B 更好。

当你从头设计一次评估时，配对最为重要。假设两个模型的真实准确率为 90% 和 91%，且在 4% 的题上不一致（仅 B 答对 2.5%，仅 A 答对 1.5%）。那么 $d_i$ 的均值为 $0.01$，方差为 $\mathbb{E}[d_i^2]-0.01^2=0.04-0.0001=0.0399$，标准化效应为 $\delta=0.01/\sqrt{0.0399}\approx0.050$。由 :eqref:`eq_mdl-power-sample-size`，配对检验以约 $7.85\cdot0.0399/0.01^2\approx3{,}100$ 道题达到 80% 功效。相比之下，在两个独立的测试集上评估这两个模型，每对题留下 $0.9\cdot0.1+0.91\cdot0.09=0.1719$ 的非配对方差，需要大约 $7.85\cdot0.1719/0.01^2\approx13{,}500$ 道题*每模型*。

在这个例子里，配对把每个测试集缩小四倍以上，把总标注工作量减少近九倍，而且当两个模型更频繁地一致时，节省还会更大。实用法则很明确：永远在同一个测试集上评估相互竞争的模型，并分析逐题差异。同样的原则适用于随机种子：当两个模型共享相同的训练种子时，对逐种子差异翻转符号（习题 :exref:`ex_mdl-statistics-paired-comparisons`）。

### 多重检验

到目前为止，每一项显著性保证 $P(\textrm{reject}\mid H_0)=\alpha$ 都假设我们运行的是*单个*预先选定的检验。然而在机器学习中，超参数扫描动辄同时进行几十个比较。假设你把 20 个新配置与一个基线比较，而它们实际上没有一个更好，每个都以 $\alpha=0.05$ 检验。如果这些检验相互独立，至少有一个配置虚假地显得显著的概率是 $1-0.95^{20}\approx0.64$。只挑赢家，或者反复调整分析直到 $p\le\alpha$（即 *$p$ 值操纵*），就能可靠地把纯噪声变成看似可发表的收益。

最简单的防线是*邦费罗尼校正* :cite:`Bonferroni.1936`：运行 $m$ 个检验时，把每个单独的阈值降到 $\alpha/m$。记 $A_j$ 为第 $j$ 个检验虚假拒绝真实原假设的事件，并集界给出

$$
P\Bigl(\bigcup_{j=1}^m A_j\Bigr) \le \sum_{j=1}^m P(A_j) = m\cdot\frac{\alpha}{m} = \alpha .
$$

注意这个界有多惊人的普适：它把做出*任何*虚假发现的概率封顶在 $\alpha$，而对这些 $m$ 个检验如何相关不作任何假设。对 20 个以 $0.05/20$ 运行的独立检验，至少一个假阳性的机会从 $0.64$ 降到 $1-(1-0.0025)^{20}\approx0.049$。

遗憾的是，当 $m$ 达到成百上千时，除以 $m$ 会使邦费罗尼阈值严格到真正的发现也被掩埋。在大规模筛选中，统计学家转而控制*错误发现率*，即我们拒绝的假设中假阳性的期望比例。本杰米尼–霍赫贝格程序 :cite:`Benjamini.Hochberg.1995` 在 $p$ 值独立或正相关时将这一比率保持在 $\alpha$ 或以下；习题 :exref:`ex_mdl-statistics-multiple-comparisons` 介绍了这条规则并在模拟中检验它。

## 置信区间
:label:`subsec_mdl-confidence-intervals`

$p$ 值回答的是关于单个候选参数值的二元问题。实践中，我们通常想要更多：与数据一致的全部参数取值范围，直接以估计量周围的误差棒的形式报告。

### 定义与解读

*置信区间*由一条规则产生，该规则保证在重复实验的指定比例中捕获固定而未知的参数 :cite:`Neyman.1937`。形式上，$1-\alpha$ 置信区间是一个由数据计算的随机区间 $C_n$，满足

$$
P_\theta(C_n \ni \theta) \ge 1 - \alpha \quad \textrm{for every } \theta .
$$
:eqlabel:`eq_mdl-confidence`

我们刻意写成 $C_n\ni\theta$ 而非 $\theta\in C_n$，以强调随机性在哪里：$\theta$ 是固定的数，而区间 $C_n$ 从一个数据集到下一个数据集在移动。概率 $1-\alpha$ 是*程序*的属性。跨越许多独立实验，至少 95% 的所得 95% 置信区间会覆盖 $\theta$。你计算的任何一个区间要么包含 $\theta$，要么错过它，而区间本身对发生了哪种情况不提供任何暗示。:numref:`fig_mdl-prob-coverage` 用来自 100 个独立样本的 100 个区间展示了这一点。实践中使用的许多区间只在大样本极限下满足这一保证：*渐近的* $1-\alpha$ 区间对每个 $\theta$ 满足 $\liminf_{n\to\infty}P_\theta(C_n\ni\theta)\ge1-\alpha$。

![一百个 95% 置信区间，每个都由它自己的独立样本构造，对照固定的真实均值（虚线）画出。大多数区间覆盖真值，橙色者错过。95% 的保证描述的是该程序的长期命中率；单个区间对自身是否成功不给出任何迹象。](../img/mdl-prob-coverage.svg)
:label:`fig_mdl-prob-coverage`

### 高斯区间

让我们从最干净的情形开始，那里每一步都是精确的。设 $x_1,\ldots,x_n$ i.i.d. $\mathcal N(\mu,\sigma^2)$ 且 $\sigma$ 已知。因为 $\bar x\sim\mathcal N(\mu,\sigma^2/n)$，把半宽设为 $h=z_{1-\alpha/2}\,\sigma/\sqrt n$ 保证 $\bar x$ 以概率 $1-\alpha$ 落在 $\mu$ 的 $h$ 之内。现在把这个不等式反过来，使它成为关于 $\mu$ 的陈述：

$$
|\bar x-\mu|\le h
\quad\Longleftrightarrow\quad
\mu\in[\bar x-h,\ \bar x+h] .
$$

于是对每个 $\mu$ 都有 $P_\mu(\mu\in[\bar x-h,\bar x+h])=1-\alpha$。这个简单的代数反转就是置信区间背后的全部思想。在 $\alpha=0.05$ 时，区间为 $\bar x\pm1.96\,\sigma/\sqrt n$。

在真实问题中 $\sigma$ 很少已知，所以我们代入 :eqref:`eq_mdl-unbiased-var` 的样本标准差 $s$。一旦 $s$ 由数据估计，学生化统计量 $T=(\bar x-\mu)/(s/\sqrt n)$ 就不再正态。对高斯数据，它服从自由度为 $n-1$ 的学生 $t$ 分布 :cite:`Student.1908`，其尾部比正态更重，以计入 $s$ 中的额外随机性。（这里我们直接相信这一分布；习题 :exref:`ex_mdl-distributions-student-t` 把它推导为精度随机的高斯分布。）把 $z_{1-\alpha/2}$ 换成 $t$ 分位数 $t_{n-1,1-\alpha/2}$ 得到

$$
\left[\bar x - t_{n-1,1-\alpha/2}\,\frac{s}{\sqrt n},\; \bar x + t_{n-1,1-\alpha/2}\,\frac{s}{\sqrt n}\right] ,
$$
:eqlabel:`eq_mdl-t-interval`

它对高斯数据在每个 $n\ge2$ 处都达到覆盖率 $1-\alpha$。在小样本容量下，这一区别至关重要：$t_{n-1,0.975}$ 在 $n=2$ 时为 $12.71$，$n=5$ 时为 $2.776$，$n=100$ 时为 $1.984$，随 $n$ 增大而趋向 $1.96$。贯穿应用工作使用的那个主力区间只是代入大样本极限，

$$
\left[\bar x - 1.96\,\frac{s}{\sqrt n},\; \bar x + 1.96\,\frac{s}{\sqrt n}\right] ,
$$
:eqlabel:`eq_mdl-gauss_confidence`

这是一个渐近 95% 区间，在每个有限的 $n$ 处都略偏窄。对高斯数据，其实际覆盖率为 $P(|t_{n-1}|\le1.96)$，在 $n=100$ 时接近名义值（$0.947$），但在 $n=5$ 时降到 $0.878$。

如果数据不是高斯的呢？由中心极限定理（:numref:`subsec_mdl-gaussian-clt`），只要方差有限，$\sqrt n(\bar x-\mu)/\sigma$ 收敛到标准正态，且由大数定律 $s$ 收敛到 $\sigma$。因此，:eqref:`eq_mdl-gauss_confidence` 对*任何*有限方差分布的均值都保持为渐近 95% 区间。$n$ 需要多大取决于数据的形状：偏斜的分布需要更多样本（习题 :exref:`ex_mdl-statistics-coverage-small-n`），而接近 100% 的准确率需要的远不止如此，因为许多测试集会以零样本方差产生满分（习题 :exref:`ex_mdl-statistics-delta-boundary`）。无论如何，半宽按 $1/\sqrt n$ 缩放，所以把误差棒砍半需要四倍的数据。

因为测试准确率是 0/1 示性变量的均值，$s^2\approx\hat\theta(1-\hat\theta)$，同一公式给出 $\hat\theta\pm1.96\sqrt{\hat\theta(1-\hat\theta)/n}$，即著名的*沃尔德区间*。让我们对我们的 1,000 道题分类器和贯穿全节的抛硬币例子（13 次抛掷 9 次正面）求值。

```{.python .input #statistics-confidence-interval}
for n_correct, n in ((912, 1000), (9, 13)):
    theta_hat = n_correct / n
    half = 1.96 * np.sqrt(theta_hat * (1 - theta_hat) / n)
    print(f'{n_correct:3d} of {n:4d}: '
          f'({theta_hat - half:.3f}, {theta_hat + half:.3f})')
```

对分类器，我们得到 $91.2\%\pm1.8$ 个百分点。对硬币，区间 $(0.44,0.94)$ 从容地包含 $\tfrac12$，确认了 13 次抛掷远不足以断定硬币有偏。要把它的偏差钉到 $\pm0.05$，大约需要 $1.96^2\cdot0.69\cdot0.31/0.05^2\approx330$ 次抛掷。

与之对照，为同一枚硬币给出贝叶斯*可信区间*很有启发。贝叶斯分析把 $\theta$ 本身当作随机的，在其上放一个先验，并报告一个在观测到抛掷结果后包含后验概率 $1-\alpha$ 的区间。在均匀先验下，后验为 $\mathrm{Beta}(10,5)$（:numref:`sec_mdl-exponential-family`），其中央 95% 可信区间（介于 2.5% 与 97.5% 后验分位数之间）为 $(0.42,0.87)$。虽然这里的数字看起来相近，两个区间做出的是根本不同的断言。可信区间说的是：在所选先验下，$\theta$ 以概率 $0.95$ 落在 $(0.42,0.87)$ 中。置信区间说的是：其构造程序在至少 95% 的重复实验中捕获固定的真 $\theta$，无论 $\theta$ 是多少。还要记住，沃尔德区间只是渐近地满足其保证：在 13 次抛掷下，它在 $\theta=\frac12$ 处的实际覆盖率约 91%，在 $\theta=0.05$ 处降到 50% 以下。

因为覆盖率是跨重复实验的频率，我们可以直接用模拟检验它。让我们抽取 1,000 个各含 $n=100$ 个标准正态观测的独立数据集，对每一个计算渐近区间 :eqref:`eq_mdl-gauss_confidence`，并统计有多少覆盖了真实均值 $0$。

```{.python .input #mdl-statistics-a-gaussian-example-1}
mu, n, trials = 0.0, 100, 1000
data = rng.normal(mu, 1.0, (trials, n))           # one row = one data set
mu_hat = data.mean(axis=1)
se = data.std(axis=1, ddof=1) / np.sqrt(n)
hits = np.abs(mu_hat - mu) <= 1.96 * se           # does the interval contain mu?
print(f'first interval ({mu_hat[0] - 1.96 * se[0]:.3f}, '
      f'{mu_hat[0] + 1.96 * se[0]:.3f}) contains 0: {hits[0]}')
print(f'{hits.sum()} of {trials} intervals contain the true mean '
      f'(nominal 950, exact 947)')
```

第一个区间在约 95% 的运行中覆盖 $0$，而总命中数以 947 为中心（通常在 $\pm14$ 之内）而非 950。这三次的缺口不是随机噪声。在 $n=100$ 时，精确的 $t$ 分位数是 $t_{99,0.975}=1.984$ 而非 $1.96$，所以 1.96 区间的真实覆盖率为 $P(|t_{99}|\le1.96)=0.947$。947 周围 $\pm14$ 的散布不过是两个二项标准差，$2\sqrt{1000\cdot0.947\cdot0.053}\approx14$。这同一配方给出了跨 $k$ 个训练种子的平均准确率的误差棒：取种子间标准差除以 $\sqrt k$，再乘以适当的分位数。

### 检验与区间

你可能已经注意到，数字 $1.96$ 刚刚出现了两次：一次作为 $z$ 检验的拒绝阈值，一次作为高斯置信区间中的乘数。这并非巧合；检验和置信区间是同一枚硬币的两面。

考虑 $\sigma$ 已知的高斯数据。$H_0\!:\mu=\mu_0$ 的双侧 $z$ 检验恰在 $|T|\le z_{1-\alpha/2}$ 时未能拒绝 $H_0$，其中 $T=\sqrt n(\bar x-\mu_0)/\sigma$。重排该不等式得 $|\bar x-\mu_0|\le h$，其中 $h=z_{1-\alpha/2}\,\sigma/\sqrt n$，这恰恰陈述了 $\mu_0\in[\bar x-h,\,\bar x+h]$。简言之，*95% 置信区间就是 5% 水平的假设检验所保留的零值集合*。它的覆盖保证立刻由检验的第一类错误率得出：对每个 $\mu$，$P_\mu(\mu\in[\bar x-h,\bar x+h])=1-P_\mu(\textrm{the test of }H_0\!:\mu\textrm{ rejects})=1-\alpha$。

使这一对偶如此有用的是它对*任何*假设检验族都成立。如果对每个候选 $\theta_0$ 我们都有 $H_0\!:\theta=\theta_0$ 的水平 $\alpha$ 检验，那么收集检验不拒绝的全部 $\theta_0$ 自动构成 $1-\alpha$ 置信集，论证同样只需一行。每当显式公式失效或表现不佳时，我们可以改为反转一个检验。例如，如果一个模型在 30 道题中答对 29 道，沃尔德区间荒谬地越过了准确率 $1$，而反转一个精确二项检验产生 $[0,1]$ 之内的有效区间（习题 :exref:`ex_mdl-statistics-delta-boundary`）。

这一对偶还提示了一个比较两个模型时更好的习惯：报告差值的置信区间，例如跨 $k$ 个种子的 $\bar x_B-\bar x_A\pm1.96\,\sigma\sqrt{2/k}$。它当且仅当假设检验拒绝时排除 $0$，同时还告诉你提升实际上可能有多大。

### 德尔塔方法
:label:`subsec_mdl-delta-method`

我们关心的往往不是 $\hat\theta$ 本身，而是它的光滑函数 $g(\hat\theta)$：准确率的对数几率、两个损失之比，或相对误差下降。如何让误差棒穿过 $g$ 传播？当 $g$ 在 $\theta$ 处可微时，一阶泰勒展开给出

$$
g(\hat\theta)\approx g(\theta)+g'(\theta)\,(\hat\theta-\theta) .
$$

在 $\theta$ 附近，函数 $g$ 只是以其斜率 $|g'(\theta)|$ 缩放小的偏差。取标准差并把 $g'$ 中的未知 $\theta$ 代入 $\hat\theta$，便得到*德尔塔方法* :cite:`Wasserman.2013`：

$$
\textrm{se}\bigl(g(\hat\theta)\bigr) \approx \bigl|g'(\hat\theta)\bigr|\,\textrm{se}(\hat\theta) .
$$
:eqlabel:`eq_mdl-delta-method`

让我们在一个具体数字上试一试。$n=1{,}000$ 道题上 $\hat\theta=0.90$ 的准确率有标准误 $\textrm{se}(\hat\theta)=\sqrt{0.9\cdot0.1/1000}\approx0.0095$。它的对数几率 $g(\hat\theta)=\log\frac{\hat\theta}{1-\hat\theta}\approx2.20$ 的导数为 $g'(\hat\theta)=1/(\hat\theta(1-\hat\theta))\approx11.1$，所以对数几率的标准误约为 $11.1\cdot0.0095\approx0.105$。

同样的线性化直接扩展到带协方差矩阵 $\boldsymbol\Sigma$ 的估计量向量 $\hat{\boldsymbol\theta}$，给出 $\textrm{Var}(g(\hat{\boldsymbol\theta}))\approx\nabla g^\top\boldsymbol\Sigma\,\nabla g$。注意 $\boldsymbol\Sigma$ 中非对角的协方差很重要：如果你取在同一测试集上测得的两个损失之比，分子与分母是一起波动的。

与任何线性近似一样，德尔塔方法有明确的限度。首先，它要求 $g'(\theta)\ne0$：在如 $g(\theta)=(\theta-\frac12)^2$ 于 $\theta=\frac12$ 处取值的驻点，线性项消失，$g(\hat\theta)$ 以更快的 $1/n$ 而非 $1/\sqrt n$ 速率波动。其次，$\hat\theta$ 必须留在 $g$ 近乎线性的区域内，这对非常接近 100% 的准确率不再成立（习题 :exref:`ex_mdl-statistics-delta-boundary`）。而当一个统计量根本没有顺手的导数时，我们需要一条完全不同的路径：重抽样。

## 自助法
:label:`subsec_mdl-bootstrap`

到目前为止我们计算的每一个标准误都来自解析公式。然而实践中我们关心的许多量，比如样本中位数、AUC 或 BLEU 分数，都像准确率一样随测试集波动，却没有一个整齐的方差公式。自助法通过直接从数据模拟抽样分布来解决这一问题。下面我们先在一个答案已知的情况上验证该方法，再把它应用到没有简单公式可用的场合，最后考察它失效的两种有启发的方式。

### 代入原理

如果我们知道真实的数据生成分布 $F$，求*任何*统计量的抽样分布都将毫不费力：只需从 $F$ 抽取数千个新数据集并在每个上重算统计量。当然，我们并不知道 $F$。*自助法* :cite:`Efron.1979` 做了一个大胆的替换：它用*经验分布* $\hat F_n$ 替换未知的 $F$，后者在每个观测数据点上放置概率 $1/n$。从 $\hat F_n$ 抽取一个容量 $n$ 的新样本，就是从我们的数据中*有放回地*抽 $n$ 个点。整个算法只需三步：

1. 从观测样本中有放回地抽 $n$ 个点，构成一个*自助重抽样*（一些原始点出现多次，一些完全不出现）。
2. 在该重抽样上重算统计量 $\hat\theta^*$。
3. 重复 $R$ 次，收集复本 $\hat\theta^*_1,\ldots,\hat\theta^*_R$。

这 $R$ 个复本的标准差估计 $\textrm{se}(\hat\theta)$，它们的 $\alpha/2$ 与 $1-\alpha/2$ 分位数构成*百分位置信区间*。:numref:`fig_mdl-bootstrap` 展示了这一工作流。简单性的背后是两个关键假设：观测是 i.i.d. 的，且统计量在数据的小扰动下光滑变化。

![普通自助法。从一份数据集中的一个观测样本（左上）出发，我们以有放回的方式抽取许多同样大小的重抽样（左下，其中刻度线的高度计录每个观测被选中的次数）并重算统计量，这里是中位数。复本的直方图（右）近似 $\hat\theta$（虚线）周围的抽样分布：其标准差估计标准误，其中央分位数构成百分位区间。直方图看起来参差，因为任何重抽样的中位数必等于少数观测值之一；这种轻微的块状对最大值统计量会变成彻底的失效。](../img/mdl-prob-bootstrap.svg)
:label:`fig_mdl-bootstrap`

### 自助法标准误

在把自助法信任到一个困难的统计量之前，让我们先对照一个已知的公式检验它。我们的开篇测试集有 912 对 88 错，理论标准误 $0.0090$。让我们对这 1,000 个二值示性变量重抽样 5,000 次，看看自助法是否恢复同一个数。

```{.python .input #statistics-bootstrap-contrast}
correct = np.r_[np.ones(912), np.zeros(88)]          # the opening's test set
idx = rng.integers(0, len(correct), (5000, len(correct)))  # 5,000 resamples
boot = correct[idx].mean(axis=1)                     # accuracy of each resample
print(f'bootstrap se {boot.std(ddof=1):.4f}, '
      f'formula {np.sqrt(0.912 * 0.088 / 1000):.4f}')
```

两个估计在百分之几的范围内吻合。现在转向一个没有实用闭式标准误的统计量：均值为 1 的指数分布 200 次抽取的中位数，一个右偏的分布，其真实中位数 $\log2\approx0.69$ 低于其均值。中位数的标准误的确存在渐近公式，即 $1/(2f(m)\sqrt n)$，其中 $f(m)$ 是中位数 $m$ 处的密度（习题 :exref:`ex_mdl-statistics-median-se`），但现实中我们并不知道 $f(m)$。在我们的合成实验里我们*确实*知道它，$f(m)=e^{-\log2}=\frac12$，给出 $1/\sqrt{200}\approx0.071$ 的理论基准，用以评判自助法。

```{.python .input #statistics-bootstrap}
data = rng.exponential(1.0, 200)    # its median's se formula needs the unknown density
theta_hat = np.median(data)
idx = rng.integers(0, len(data), (10000, len(data)))  # resample with replacement
boot = np.median(data[idx], axis=1)                   # one median per resample
lo, hi = np.percentile(boot, [2.5, 97.5])
print(f'median {theta_hat:.3f}, bootstrap se {boot.std(ddof=1):.3f}, '
      f'95% percentile interval ({lo:.3f}, {hi:.3f})')
```

在从未被告知密度的情况下，自助法通常落在 $0.07$ 附近。跨不同数据集，样本中位数围绕 $\log2$ 波动（通常在 $0.15$ 之内），而自助法标准误本身在约 $0.05$ 与 $0.11$ 之间变化。为何变异如此之大？因为任何重抽样的中位数必等于样本中部附近少数原始数据点之一，使自助法分布呈块状，并对这些点之间的随机间隔很敏感。因此，百分位区间有些粗糙，偶尔勉强覆盖 $\log2$。即便如此，中位数对自助法而言足够光滑，因为它在中位数处的底层密度严格为正。

### 自助法的失效

同样重要的是知道自助法何时会失灵。它的两个核心假设——光滑性与独立性——在实践中都可能失效。

第一，当统计量过于尖锐地依赖极端数据点时，自助法失效。经典的反例是样本最大值。设 $x_1,\ldots,x_n$ i.i.d. 均匀于 $[0,\theta]$，估计量为 $\hat\theta=\max_i x_i$。任何自助重抽样都取得完全相同的最大值 $\hat\theta$，除非全部 $n$ 次抽取恰好都错过唯一最大的那个观测，这给出

$$
P(\hat\theta^*=\hat\theta)=1-\Bigl(1-\frac1n\Bigr)^n \;\to\; 1-\frac1e\approx0.63 .
$$

于是，尽管 $\hat\theta$ 的真实抽样分布是连续的，自助分布却把 63% 的概率质量堆积到一个点上。更糟的是，没有重抽样能超过 $\hat\theta$，而它严格小于 $\theta$，所以百分位区间包含 $\theta$ 的机会为零。

第二，当重抽样的单位并不独立时，自助法失效，这是现代 NLP 与视觉基准中的常见陷阱。考虑一个包含 $G$ 篇文章、每篇 $m$ 道题的阅读理解基准。如果一个模型误解了一篇文章，它往往会一次错过其中的好几道题。假设同一篇文章上两道题的答对示性变量相关系数为 $\rho$，而不同文章相互独立。那么总体准确率的方差为

$$
\textrm{Var}(\hat\theta)=\frac{\theta(1-\theta)}{Gm}\bigl(1+(m-1)\rho\bigr) ,
$$

相比 $Gm$ 道独立题被放大了 $1+(m-1)\rho$ 倍。逐题重抽样的朴素自助法无视这种文章内相关性，把标准误低估了 $\sqrt{1+(m-1)\rho}$ 倍。即便 $m=20$、中等相关 $\rho=0.1$，它也把误差棒低估了 $\sqrt{2.9}\approx1.7$ 倍 :cite:`Miller.2024`。修正方法很直接：整篇文章地重抽样，而不是逐题重抽样（习题 :exref:`ex_mdl-statistics-clustered`）。

我们以两个悬而未决的重要问题结束本节。第一，我们研究了如何评估一个给定的估计量并为它加上误差棒，但还没有问如何*构造*一个好的估计量，以及任何估计量能把参数钉得多紧；:numref:`sec_mdl-maximum_likelihood` 通过似然函数及其曲率回答这两个问题。第二，本节的每一条保证都假设估计量或假设检验是在看到数据*之前*固定的。因为在一个验证集上取得最高分而被选中的模型不满足这一假设：从众多候选中挑选赢家是变相的多重检验。在 :numref:`sec_mdl-generalization-bounds` 中，我们将问需要多大的样本，我们的保证才能同时跨一整个模型族成立。

## 总结

从随机数据算出的任何数字本身就是一个随机变量，它在假想的替代数据集上的抽样分布决定了我们能信任它到何种程度。因为均方误差分解为偏差的平方加方差，像收缩均值这样的有偏估计量可以胜过无偏的样本均值。把积分看成期望，使样本均值变成蒙特卡洛估计，其 $\sigma/\sqrt n$ 的误差速率不随维数退化，与确定性网格不同。假设检验在观测到的差异凭偶然很罕见时拒绝原假设；由于 $p$ 值在原假设下均匀分布，在 $p\le\alpha$ 时拒绝将假阳性率控制在 $\alpha$，而统计功效随标准化效应乘以 $\sqrt n$ 增长，并当相互竞争的模型在同一批题上配对时显著提高。置信区间就是假设检验未能拒绝的参数取值集合。最后，当不存在解析标准误时，自助法通过重抽样数据模拟抽样分布，对独立观测的光滑统计量效果良好，而对最大值这样的极端量和聚类的测试集则会失灵。

## 习题

1. [code] **收缩样本均值。** 正文发现，i.i.d. $\mathcal N(\theta,\sigma^2)$ 的 $x_1,\ldots,x_n$ 的收缩均值 $c\,\bar x$ 在 $c^\star=\theta^2/(\theta^2+\sigma^2/n)$ 处取得最小 MSE。
    1. 把正文中对样本均值、收缩均值和中位数的模拟扩展到因子网格 $c\in[0,1]$ 上，取 $\theta=1$、$\sigma=4$ 和 $n=30$。用 `d2l.plot` 把平方偏差、方差和 MSE 对 $c$ 画出来，并把经验最小化子与 $c^\star$ 比较。
    1. 不向 $0$ 收缩，而向某个点 $a$ 收缩，估计量为 $a+c(\bar x-a)$。计算它的 MSE 与最优因子。你会选哪个 $a$？这个答案对正文中 $0$ 的选择说明了什么？
    1. $c^\star$ 不是一个估计量，因为它包含 $\theta$。把 $\bar x$ 代入 $\theta$、$s^2$ 代入 $\sigma^2$，得 $\hat c=\bar x^2/(\bar x^2+s^2/n)$，并在 $\theta\in\{0,1,3,10\}$ 处用模拟测出 $\hat c\,\bar x$ 的 MSE。它在哪些 $\theta$ 上胜过 $\bar x$，哪些上落败？习题 :exref:`ex_mdl-statistics-stein` 表明，在三维或更高维，类似的代入对每个 $\theta$ 都获胜。

   *关于 (c) 的提示：*在 $\theta=0$ 处代入因子本身是有噪的；观察它的分布。
   :exlabel:`ex_mdl-statistics-shrinking-mean`

1. [code] **多重比较。** 超参数扫描把许多配置与一个基线比较，因此同时运行许多检验。
    1. 二十个都不优于基线的模型，各自以 $\alpha=0.05$ 的独立检验与基线比较。计算至少一个比较显著的概率，以及邦费罗尼阈值 $\alpha/20$ 下的同一概率。证明即便各检验相关，邦费罗尼校正也把至少一个假阳性的概率保持在 $\alpha$ 或以下。
    1. 本杰米尼–霍赫贝格程序 :cite:`Benjamini.Hochberg.1995` 把 $m$ 个 $p$ 值排序，$p_{(1)}\le\cdots\le p_{(m)}$，找出满足 $p_{(k)}\le k\alpha/m$ 的最大 $k$，并拒绝 $p$ 值最小的这 $k$ 个假设。模拟一次 $m=200$ 个配置的扫描，其中 $m_0=180$ 个没有效应。对这 180 个从 $\mathcal N(0,1)$ 抽取 $z$ 统计量，对其余 20 个从 $\mathcal N(3,1)$ 抽取，并计算双侧 $p$ 值 `2 * norm.sf(np.abs(z))`。在 $1{,}000$ 次重复中，对未校正阈值 $0.05$、邦费罗尼和本杰米尼–霍赫贝格，报告真实与虚假发现的平均数以及平均错误发现比例（拒绝中为假的比例，无拒绝时为 $0$）。对独立检验，本杰米尼–霍赫贝格保证期望错误发现比例至多 $\alpha m_0/m$。模拟结果一致吗？
   :exlabel:`ex_mdl-statistics-multiple-comparisons`

1. [code] **小 $n$ 下的覆盖率。** 区间 :eqref:`eq_mdl-gauss_confidence` 用高斯分位数 $1.96$ 代替 $t$ 分位数，并假设样本均值近似高斯。
    1. 以 $n\in\{2,5,10,30,100\}$ 和 $100{,}000$ 次试验运行正文的覆盖模拟（来自标准正态数据集的 1,000 个区间），记录区间的覆盖率。然后把 $1.96$ 换成自由度为 $n-1$ 的 $t$ 分布的 $97.5\%$ 分位数（对这些 $n$ 依次为 $12.71$、$2.776$、$2.262$、$2.045$ 和 $1.984$），再次记录覆盖率。
    1. 设 $n=2$，把 $1.96$ 换成 $1.0$，即自由度为 1 的 $t$ 分布的 $75\%$ 分位数，使区间具有 $50\%$ 覆盖率。分别对宽于与窄于中位宽度的区间计算覆盖率。这一差异与 :eqref:`eq_mdl-confidence` 矛盾吗？你会把短区间读作估计精确的标志吗？
    1. 在 $n=10$ 时从均值为 $1$ 的指数分布抽取数据，保留 $t$ 分位数 $2.262$。测量覆盖率，并分别统计完全位于真实均值之下与之上的区间。从分布的形状解释这种不对称性。
   :exlabel:`ex_mdl-statistics-coverage-small-n`

1. [code] **边界附近的德尔塔方法。** 由 :eqref:`eq_mdl-delta-method`，在 $n=1{,}000$ 个测试样本上测得的 $\hat\theta=0.90$ 的准确率，其对数几率标准误约为 $0.105$。
    1. 通过从 $n=1{,}000$、$\theta=0.9$ 的二项分布抽取正确预测数，模拟 $100{,}000$ 个测试集。比较对数几率的标准差与德尔塔方法的值。
    1. 以 $\theta=0.999$ 重复。估计 $\hat\theta=1$ 的测试集所占比例，与精确值比较，并写出这种测试集的对数几率。
    1. 一阶展开背后的哪个假设在 $\theta=0.999$ 处失效？对两个 $\theta$ 值计算期望错误回答数 $n(1-\theta)$，并解释为什么是这个计数而非 $n$ 单独决定德尔塔方法和沃尔德区间是否可信。
    1. 一个基准有 30 道题，一个模型答对 29 道。计算沃尔德区间 $\hat\theta\pm1.96\sqrt{\hat\theta(1-\hat\theta)/30}$ 并注意它终止于何处。然后反转一个检验：对 $[0.5,1]$ 上的细网格中的每个 $\theta_0$，计算 $H_0\!:\theta=\theta_0$ 的精确双侧 $p$ 值 $\min\{1,\,2\min\{P_{\theta_0}(K\le29),\,P_{\theta_0}(K\ge29)\}\}$，其中 $K\sim\mathrm{Binomial}(30,\theta_0)$，并收集它在 $\alpha=0.05$ 下保留的 $\theta_0$。比较这两个区间，以及它们在 $\theta=0.95$ 处跨 $100{,}000$ 个模拟基准的覆盖率。
   :exlabel:`ex_mdl-statistics-delta-boundary`

1. [code] **配对比较。** ● 在相同测试样本或相同种子上评估的两个模型共享部分噪声，配对检验可以将其消除。
    1. 正文中两个模型在 41 道题上不一致，25 比 16。在 $H_0$ 下仅 B 答对的题数服从 $\mathrm{Binomial}(41,\tfrac12)$。计算精确双侧 $p$ 值，并与 :numref:`subsec_mdl-paired-comparisons` 中符号翻转单元的蒙特卡洛值比较。然后把净差距固定为 9 并改变不一致数：对 9 比 0、17 比 8、25 比 16 和 55 比 46 计算 $p$。决定结论的是差距还是不一致数？
    1. 用两个模型共享的种子效应给逐种子准确率建模：对种子 $s$，准确率为 $0.850+u_s+e_{A,s}$ 和 $0.858+u_s+e_{B,s}$，其中 $u_s\sim\mathcal N(0,0.01^2)$，而 $e_{A,s},e_{B,s}\sim\mathcal N(0,0.003^2)$ 相互独立。把逐种子差异上的符号翻转检验实现为精确检验：有 $k$ 个种子时，枚举全部 $2^k$ 个符号模式而非随机抽取。在 $10$ 个种子的 $1{,}000$ 次实验中，把它的功效与非配对置换检验 `perm_p` 比较。
    1. 以 $5$ 个种子重复。精确符号翻转检验能返回的最小双侧 $p$ 值是多少，它在 $\alpha=0.05$ 下意味着什么？一个像 `perm_p` 抽取随机打乱那样抽取 $999$ 个随机符号模式的蒙特卡洛版本，在这些实验中只有百分之几拒绝。为什么？
   :exlabel:`ex_mdl-statistics-paired-comparisons`

1. **中位数的标准误。** ● 设 $x_1,\ldots,x_n$ i.i.d.，c.d.f. 为 $F$，中位数为 $m$，且在中位数处密度 $f(m)>0$。样本中位数 $\hat m$ 至多为 $m+t$，当且仅当至少一半的观测至多为 $m+t$。
    1. 经验 c.d.f. $\hat F_n(m+t)$ 的均值为 $F(m+t)$，方差为 $F(m+t)\bigl(1-F(m+t)\bigr)/n$。用中心极限定理证明，对小的 $t$ 有 $P(\hat m\le m+t)\approx\Phi\bigl(2\sqrt n\,f(m)\,t\bigr)$，并得出 $\textrm{se}(\hat m)\approx 1/\bigl(2f(m)\sqrt n\bigr)$。把因子 $1/f(m)$ 与 :eqref:`eq_mdl-delta-method` 中的斜率 $g'$ 联系起来。
    1. 在 $n=200$ 处对均值为 $1$ 的指数分布求值该近似，并与你运行正文的中位数自助法时打印的自助法标准误比较。把该单元重跑几次：打印值在约 $0.05$ 与 $0.11$ 之间移动。为什么中位数标准误的自助估计随数据集变化如此之大，而均值标准误的自助估计并非如此？
    1. 对大 $n$ 的高斯数据与拉普拉斯数据计算比值 $\textrm{Var}(\hat m)/\textrm{Var}(\bar x)$。对重尾数据你会选择哪个位置估计量？

   *关于 (b) 的提示：*重抽样的中位数是靠近 $\hat m$ 的少数观测值之一，而这些值的间隔是随机的。
   :exlabel:`ex_mdl-statistics-median-se`

1. [code] **网格对阵蒙特卡洛。** ● :numref:`subsec_mdl-monte-carlo` 比较了指数：在 $d$ 维用 $N$ 次求值，二阶网格误差为 $N^{-2/d}$ 阶，蒙特卡洛为 $N^{-1/2}$ 阶。在 $f(\mathbf x)=\exp(-\|\mathbf x\|^2)$ 于 $[0,1]^d$ 上检验这一比较，其积分由富比尼乘积法则（:numref:`sec_mdl-integral_calculus`）为 $\bigl(\tfrac{\sqrt\pi}{2}\operatorname{erf}(1)\bigr)^d$。
    1. 在 $m^d$ 个立方体的完整网格上实现中点规则，并对 $N=m^d$ 个均匀样本实现蒙特卡洛平均 :eqref:`eq_mdl-monte-carlo`。对 $d\in\{1,2,4,5,6\}$ 和 $N$ 至约 $10^6$，在对数–对数坐标轴上把相对误差对 $N$ 画出来，蒙特卡洛使用 $20$ 次重复的均方根误差。斜率与预测的指数吻合吗？
    1. 在 $d=4$ 处指数打平。哪种方法在那里更精确？各速率前面的常数由什么决定，每个常数如何随 $d$ 变化？
    1. 两种误差都可以预测。$f$ 的中点和是一维中点和的乘积。由 :eqref:`eq_mdl-mc-variance`，蒙特卡洛的均方根误差为 $\mathrm{sd}\bigl(f(\mathbf U)\bigr)/\sqrt N$，$\mathbf U$ 在 $[0,1]^d$ 上均匀，而乘积法则把 $\mathbb{E}\bigl[f(\mathbf U)^2\bigr]$ 分解为一维积分。对 $d\in\{4,5,6\}$ 在 $N\approx 10^5$ 处计算两个预测的相对误差，并与你的测量比较。在哪个 $d$ 处两法打平？在那个 $d$ 处，$20$ 次重复对比较的判定有多可靠？
   :exlabel:`ex_mdl-integral-calculus-grids-monte-carlo`

1. [code] **聚类的测试集。** ● 评估集往往由相关条目的簇组成，例如关于同一篇文章的几道题，此时 i.i.d. 自助法会低估标准误 :cite:`Miller.2024`。一个测试集有 $G$ 个簇、每簇 $m$ 个条目，其期望准确率为 $\theta$，同一簇中两个条目的答对示性变量相关系数为 $\rho$，不同簇的条目相互独立。
    1. 证明具有公共方差 $v$、两两相关 $\rho$ 的 $m$ 个变量，其平均的方差为 $v\bigl(1+(m-1)\rho\bigr)/m$，并得出测试集上的准确率 $\hat\theta$ 的方差为
       $$\textrm{Var}(\hat\theta)=\frac{\theta(1-\theta)}{Gm}\bigl(1+(m-1)\rho\bigr).$$
    1. 模拟 $G=100$、$m=20$，为每个簇抽取簇准确率 $\theta_g\sim\mathrm{Beta}(6.3,2.7)$，并在给定 $\theta_g$ 的条件下生成相互独立的条目。这些选择给出 $\theta=0.7$ 和 $\rho=1/(6.3+2.7+1)=0.1$。在 $300$ 个测试集上，比较 $\hat\theta$ 的标准差与平均 i.i.d. 自助法标准误（像正文中准确率的自助法那样逐条目重抽样，每个用 $R=1{,}000$ 次重抽样），以及平均簇自助法标准误（整簇重抽样）。i.i.d. 自助法把标准误低估了多少倍？把该倍数与 (a) 的预测比较。
   :exlabel:`ex_mdl-statistics-clustered`

1. [code] **斯坦因悖论。** ●● 观测 $\mathbf x\sim\mathcal
   N(\boldsymbol\theta,\mathbf I_d)$，并用风险 $\mathbb{E}\|\hat{\boldsymbol\theta}-\boldsymbol\theta\|^2$（把平方换成范数平方的 MSE）来度量估计量。估计量 $\mathbf x$ 对每个 $\boldsymbol\theta$ 的风险为 $d$。:citet:`James.Stein.1961` 证明，对 $d\ge3$，估计量
   $$\hat{\boldsymbol\theta}_{\textrm{JS}}=\left(1-\frac{d-2}{\|\mathbf x\|^2}\right)\mathbf x$$
   对每个 $\boldsymbol\theta$ 的风险都更小。
    1. 证明斯坦因引理 :cite:`Stein.1981`：若 $z\sim\mathcal N(\theta,1)$，$h$ 可微且 $\mathbb{E}|h'(z)|<\infty$，则 $\mathbb{E}[(z-\theta)h(z)]=\mathbb{E}[h'(z)]$。用分部积分。
    1. 对估计量 $\mathbf x+\mathbf g(\mathbf x)$，其中 $\mathbf g$ 弱可微（这里指：在原点之外可微，且 $\mathbb{E}\|\mathbf g(\mathbf x)\|^2<\infty$），证明其风险为
       $$d+\mathbb{E}\|\mathbf g(\mathbf x)\|^2+2\sum_{i=1}^d\mathbb{E}\left[\frac{\partial g_i}{\partial x_i}(\mathbf x)\right].$$
       利用这个恒等式证明 $\hat{\boldsymbol\theta}_{\textrm{JS}}$ 的风险为 $d-(d-2)^2\,\mathbb{E}\bigl[1/\|\mathbf x\|^2\bigr]$。论证在哪里需要 $d\ge3$？
    1. 对 $d=10$ 和 $\|\boldsymbol\theta\|\in\{0,1,2,5,10,20\}$，模拟 $\mathbf x$、$\hat{\boldsymbol\theta}_{\textrm{JS}}$ 和正部估计量 $\max\bigl(0,1-(d-2)/\|\mathbf x\|^2\bigr)\mathbf x$ 的风险，并把它们对 $\|\boldsymbol\theta\|$ 画出来。
    1. 写出 $d$ 维中 $c\,\mathbf x$ 的最优因子 $c^\star$，即正文 $c^\star$ 的对应物。数据的哪个函数替换了 $\hat{\boldsymbol\theta}_{\textrm{JS}}$ 中的未知量，为什么这个替代随 $d$ 增大而变准？与习题 :exref:`ex_mdl-statistics-shrinking-mean`c 比较。
   :exlabel:`ex_mdl-statistics-stein`

1. [extended] **窥视进行中的检验。** ●● A/B 测试或训练期间的评估常常边来边看，一旦结果显得显著就停止 :cite:`Johari.Koomen.Pekelis.ea.2017`。设 $x_1,x_2,\ldots$ i.i.d. $\mathcal N(\mu,1)$，$H_0\!:\mu=0$，$S_n=\sum_{i\le n}x_i$。时刻 $n$ 的 $z$ 检验在 $|S_n|/\sqrt n\ge1.96$ 时拒绝。
    1. 在 $H_0$ 下模拟 $4{,}000$ 次长度 $N=10{,}000$ 的运行。估计 $K$ 个等间隔查看中至少一个拒绝的概率，$K\in\{1,2,5,10,100,1000,10000\}$。迭代对数定律意味着随着监视无限继续，这一概率趋于 1。在你的表格中它增长得多快？
    1. 给 $\mu$ 放上先验 $\mathcal N(0,\tau^2)$ 并定义混合似然比
       $$\Lambda_n=\int\prod_{i=1}^n\frac{p(x_i\mid\mu)}{p(x_i\mid0)}\,\mathcal N(\mu;0,\tau^2)\,d\mu.$$
       证明 $\Lambda_n=(1+n\tau^2)^{-1/2}\exp\bigl(\tau^2S_n^2/(2(1+n\tau^2))\bigr)$，且在 $H_0$ 下它是鞅：$\mathbb{E}[\Lambda_{n+1}\mid x_1,\ldots,x_n]=\Lambda_n$。
    1. 维尔不等式（我们不加证明地采用）指出，满足 $\Lambda_0=1$ 的非负鞅满足 $P(\sup_n\Lambda_n\ge1/\alpha)\le\alpha$。由此得出，在第一个 $\Lambda_n\ge1/\alpha$ 的 $n$ 处拒绝的第一类错误至多为 $\alpha$，无论查看数据多频繁。推导 $|S_n|$ 的拒绝边界，并把它的增长与固定边界 $1.96\sqrt n$ 比较。
    1. 对 $\tau^2\in\{0.01,0.1,1\}$ 用模拟检验序贯检验的第一类错误。然后设 $\mu=0.2$，取其 $n$ 由 :eqref:`eq_mdl-power-sample-size` 在功效 $0.8$ 下得出的固定样本 $z$ 检验作为参照。对三个 $\tau^2$ 值的每一个，报告序贯检验按该 $n$ 的功效、其中位停止时间，以及按 $N$ 的功效。$\tau^2$ 的选择如何影响这些数字？在每次查看处都有效的检验放弃了什么，又得到了什么？
   :exlabel:`ex_mdl-statistics-peeking`

:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/419)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/1102)
:end_tab:

:begin_tab:`tensorflow`
[Discussions](https://d2l.discourse.group/t/1103)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/1103)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §36.5]{.kicker}

点估计、假设检验、置信区间与自助法<br>**sampling distributions · bias–variance triangle · Monte Carlo · permutation & $z$-tests · statistical power · confidence intervals · bootstrap**
:::
:::

::: {.slide title="921/1,000 真的优于 912/1,000 吗？"}
[Motivation]{.kicker}

::: {.cols .vc}
::: {.col}
- **1,000 道题的测试集：** 分类器 A 得分 $912/1000$（$91.2\%$），分类器 B 得分 $921/1000$（$92.1\%$），单模型标准误 $\mathrm{se} \approx 0.90\%$。
- **非配对对阵配对比较：** 视为两个独立的测试集时，$+0.9\%$ 的差距淹没在 $\mathrm{se} = 1.24\%$ 之中；在*相同*题目上配对可抵消共享的题目难度，而对一对在 $4\%$ 的题上不一致的 $90\%$ 对 $91\%$ 模型，它把所需标注量削减约 $9\times$。
:::

::: {.col .fig .big}
@fig:ch36-prob-paired-vs-unpaired
:::
:::
:::

::: {.slide title="估计量及其抽样分布"}
[Fluctuations Across Hypothetical Datasets]{.kicker}

**估计量** $\hat{\theta}_n = T(x_1, \dots, x_n)$ 是把容量为 $n$ 的随机样本映射为参数估计的任何规则。它在整份数据的重复抽取中的分布就是它的**抽样分布**：

- **作为样本比例的测试准确率：** 令 $x_i \in \{0, 1\}$ 示性第 $i$ 题是否答对（$x_i \stackrel{\text{i.i.d.}}{\sim} \mathrm{Bernoulli}(\theta)$）。样本准确率 $\hat{\theta}_n = \frac{1}{n}\sum_{i=1}^n x_i$ 有精确矩：
  $$\mathbb{E}[\hat{\theta}_n] = \theta, \qquad \mathrm{Var}(\hat{\theta}_n) = \frac{\theta(1 - \theta)}{n}, \qquad \mathrm{se}(\hat{\theta}_n) = \sqrt{\frac{\theta(1 - \theta)}{n}}$$
- 在真实准确率 $\theta = 0.912$ 处模拟 $10{,}000$ 个容量 $n = 1{,}000$ 的独立测试集：

@!statistics-estimator-metrics

::: {.d2l-note}
**频率派统计的根本心智模型：** 我们实际只观测到*一个*测试集，但通过分析规则在我们没有抽到的 $10{,}000$ 个假想测试集之间如何散射，来评估该规则的可信度。
:::
:::

::: {.slide title="偏差与标准误：偏移对阵散射"}
[Two Distinct Modes of Estimation Error]{.kicker}

::: {.cols .vc}
::: {.col}
- **偏差（中心相对 $\theta$ 的系统性偏移）：**
  $$\mathrm{Bias}(\hat{\theta}_n) = \mathbb{E}[\hat{\theta}_n] - \theta \quad (\text{unbiased if } \mathrm{Bias} = 0\ \forall\theta)$$
- **方差与标准误（围绕 $\mathbb{E}[\hat{\theta}_n]$ 的宽度）：**
  $$\mathrm{Var}(\hat{\theta}_n) = \mathbb{E}\Bigl[\bigl(\hat{\theta}_n - \mathbb{E}[\hat{\theta}_n]\bigr)^2\Bigr], \quad \mathrm{se}(\hat{\theta}_n) = \sqrt{\mathrm{Var}(\hat{\theta}_n)}$$
- **基准（来自 $\mathcal{N}(1, 16)$ 的 $n = 30$ 次抽取）：**
  - 样本均值 $\bar{x}$：$\mathrm{Bias} = 0$，$\mathrm{se} = 4/\sqrt{30} \approx 0.73$。
  - 收缩均值 $0.65\,\bar{x}$：$\mathrm{Bias} = -0.35$，$\mathrm{se} = 0.65(0.73) \approx 0.47$。
:::

::: {.col .fig}
@fig:mdl-prob-sampling-distribution
:::
:::
:::

::: {.slide title="为什么除以 n 会低估方差"}
[Bessel's n − 1 Correction & Degrees of Freedom]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbb{E}\!\left[\sum_{i=1}^n (x_i - \bar{x})^2\right] = n\sigma^2 - n\,\mathrm{Var}(\bar{x}) = (n - 1)\sigma^2$$

- **为什么 $\bar{x}$ 会缩小残差：** 样本均值 $\bar{x}$ 使手头样本的 $\sum_i (x_i - c)^2$ 最小，使 $\sum_i (x_i - \bar{x})^2$ 恰好比 $\sum_i (x_i - \mu)^2$ 小 $n(\bar{x} - \mu)^2$。
- **贝塞尔校正（`ddof=1`）：** 除以 $n - 1$ 个自由度使 $s^2 = \frac{1}{n-1}\sum_{i=1}^n (x_i - \bar{x})^2$ 无偏（$\mathbb{E}[s^2] = \sigma^2$）。
:::

::: {.col .fig}
@fig:ch36-prob-bessel-dof
:::
:::
:::

::: {.slide title="作为毕达哥拉斯定理的偏差–方差分解"}
[Orthogonal Error Decomposition]{.kicker}

::: {.cols .vc}
::: {.col}
- **均方误差（MSE）** 度量到真值 $\theta$ 的总平方距离：
  $$\mathrm{MSE}(\hat{\theta}_n) = \mathbb{E}\bigl[(\hat{\theta}_n - \theta)^2\bigr] = \mathrm{Bias}(\hat{\theta}_n)^2 + \mathrm{Var}(\hat{\theta}_n)$$
- **证明与几何：** 设 $m = \mathbb{E}[\hat{\theta}_n]$ 并拆分 $\hat{\theta}_n - \theta = (\hat{\theta}_n - m) + (m - \theta)$。在内积 $\langle U, V \rangle = \mathbb{E}[UV]$ 下，零均值涨落 $\hat{\theta}_n - m$ 与常偏差 $m - \theta$ 正交：
  $$\mathbb{E}\bigl[(\hat{\theta}_n - m)(m - \theta)\bigr] = (m - \theta)\,\underbrace{\mathbb{E}[\hat{\theta}_n - m]}_{0} = 0$$
- **毕达哥拉斯斜边：** $\sqrt{\mathrm{MSE}} = \sqrt{\mathrm{Bias}^2 + \mathrm{se}^2}$（$0.65\bar{x}$ 的斜边为 $0.59 < 0.73$）。
:::

::: {.col .fig}
![](../img/mdl-prob-stat-mse-triangle.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="经验排序：有偏的收缩胜过无偏"}
[Unbiased Does Not Mean Accurate]{.kicker}

把样本均值 $\bar{x}$、收缩均值 $0.65\,\bar{x}$ 和样本中位数在来自 $\mathcal{N}(1, 16)$ 的 $10{,}000$ 个 $n = 30$ 抽取的数据集上比较：

@!statistics-verify-decomposition

::: {.d2l-note .rule}
**中位数相对均值的效率：** 对高斯数据，样本中位数由对称性无偏，但其渐近方差为 $\frac{\pi}{2}\frac{\sigma^2}{n} \approx 1.57\frac{\sigma^2}{n}$（$n=30$ 时 $0.80$ 对 $0.53$），其有效性为 $2/\pi \approx 64\%$。
:::
:::

::: {.slide title="最优收缩与偏差–方差权衡"}
[Regularization in Miniature]{.kicker}

::: {.cols .vc}
::: {.col}
- 对收缩估计量 $c\,\bar{x}$（$0 < c < 1$），MSE 是 $c$ 的两条抛物线之和：
  $$\mathrm{MSE}(c) = (1 - c)^2\theta^2 + c^2\frac{\sigma^2}{n}$$
- 令 $\frac{d}{dc}\mathrm{MSE}(c) = 0$ 得到最优收缩：
  $$c^\star = \frac{\theta^2}{\theta^2 + \sigma^2/n} < 1, \quad \mathrm{MSE}(c^\star) = \frac{\theta^2\,\sigma^2/n}{\theta^2 + \sigma^2/n} < \frac{\sigma^2}{n}$$
- **陷阱：** $c^\star$ 依赖未知的 $\theta$（$\theta=1$ 时，$c^\star \approx 0.65$ 给出 $\mathrm{MSE} = 0.35$；若 $\theta=10$，$c=0.65$ 给出 $\mathrm{MSE} = 12.5 \gg 0.53$）。在 $d \ge 3$ 维中，由数据驱动的 **James–Stein 收缩** $\left(1 - \frac{d-2}{\|\mathbf{x}\|^2}\right)\mathbf{x}$ 对*每一个* $\boldsymbol{\theta}$ 都胜过 $\mathbf{x}$。
:::

::: {.col .fig}
@fig:mdl-prob-bias-variance-u-curve
:::
:::
:::

::: {.slide title="一致性与弱大数定律"}
[Asymptotic Convergence as n → ∞]{.kicker}

估计量 $\hat{\theta}_n$ 是**一致的**（$\hat{\theta}_n \xrightarrow{P} \theta$），若对每个容差 $\varepsilon > 0$，当 $n \to \infty$ 时 $P(|\hat{\theta}_n - \theta| > \varepsilon) \to 0$。把马尔可夫不等式应用于 $(\hat{\theta}_n - \theta)^2 > \varepsilon^2$，把一致性与 MSE 直接联系起来：

$$P\bigl(|\hat{\theta}_n - \theta| > \varepsilon\bigr) \le \frac{\mathrm{MSE}(\hat{\theta}_n)}{\varepsilon^2} = \frac{\mathrm{Bias}(\hat{\theta}_n)^2 + \mathrm{Var}(\hat{\theta}_n)}{\varepsilon^2}$$

- **一致性的充分条件：** 若当 $n \to \infty$ 时 $\mathrm{Bias}(\hat{\theta}_n) \to 0$ 且 $\mathrm{Var}(\hat{\theta}_n) \to 0$，则 $\hat{\theta}_n \xrightarrow{P} \theta$。
  - *尽管有限 $n$ 有偏仍一致：* 代入方差 $s_0^2 = \frac{n-1}{n}s^2$ 的偏差 $-\sigma^2/n \to 0$，方差 $O(1/n) \to 0$。
  - *尽管零偏差仍不一致：* 第一条观测 $\hat{\theta}_n = x_1$ 的 $\mathrm{Bias} = 0$ 但 $\mathrm{Var} = \sigma^2 \not\to 0$。
- **命题（弱大数定律）：** 对均值为 $\mu$、方差 $\sigma^2 < \infty$ 的 i.i.d. $x_1, \dots, x_n$，$\bar{x}_n$ 的 $\mathrm{Bias} = 0$ 且 $\mathrm{Var}(\bar{x}_n) = \sigma^2/n$，故
  $$P\bigl(|\bar{x}_n - \mu| > \varepsilon\bigr) \le \frac{\sigma^2}{n\,\varepsilon^2} \xrightarrow{n \to \infty} 0 \implies \bar{x}_n \xrightarrow{P} \mu$$
:::

::: {.slide title="蒙特卡洛估计对阵确定性网格"}
[Beating the Curse of Dimensionality]{.kicker}

::: {.cols .vc}
::: {.col}
$$\hat{I}_N = \frac{1}{N}\sum_{i=1}^N g(\mathbf{x}_i), \qquad \mathrm{RMSE}(\hat{I}_N) = \frac{\sigma}{\sqrt{N}} = O\bigl(N^{-1/2}\bigr)$$

- **网格上的维数灾难：** $N = \epsilon^{-d}$ 个点的二阶中点网格误差为 $O(\epsilon^2) = O(N^{-2/d})$，在高维中崩溃。
- **与维数无关的蒙特卡洛：** $N$ 个 i.i.d. 抽取的平均在*每个*维度 $d$ 都以 $\sigma N^{-1/2}$ 收敛，在 $d = 4$ 与中点网格打平，并对所有 $d > 4$ 获胜。
:::

::: {.col .fig}
@fig:ch36-prob-mc-vs-grid
:::
:::
:::

::: {.slide title="蒙特卡洛收敛：单次运行对阵 RMS 误差"}
[Empirical Verification of σ / √n]{.kicker}

::: {.cols .vc}
::: {.col}
- 估计 $\int_0^1 e^{-x^2}\,dx = \mathbb{E}[e^{-U^2}] = \frac{\sqrt{\pi}}{2}\mathrm{erf}(1) \approx 0.746824$，其中 $U \sim \mathrm{Unif}(0, 1)$（$\sigma = \mathrm{sd}(e^{-U^2}) \approx 0.201$）：
  - $n = 10^2$：$\sigma/\sqrt{n} \approx 2.0 \times 10^{-2}$
  - $n = 10^4$：$\sigma/\sqrt{n} \approx 2.0 \times 10^{-3}$
- **单次运行对阵集合 RMS：** 单条滚动平均会徘徊，且每当误差穿过零时急剧下探，而 $200$ 次独立运行的均方根误差在四个数量级上锁定理论 $\sigma/\sqrt{n}$ 线，斜率 $-1/2$。
:::

::: {.col .fig}
@!mdl-integral-calculus-monte-carlo-estimation-1
:::
:::
:::

::: {.slide title="假设检验：零分布与 p 值"}
[Comparing Models Across Random Seeds]{.kicker}

设我们对模型 A 和模型 B 各训练 $k = 20$ 个随机种子（种子标准差 $\sigma = 1.0\%$，真实提升 $\mu_B - \mu_A = +0.8\%$）。仅凭这 $40$ 个数字，我们能看出模型 B 更好吗？

::: {.cols .vc}
::: {.col}
- **原假设（$H_0$）：** 两列准确率来自同一分布（$\mu_A = \mu_B$）。
- **备择假设（$H_A$）：** 分布不同（$\mu_A \ne \mu_B$）。
- **置换检验（Fisher, 1935）：** 在 $H_0$ 下，分组标签 `"A"` 和 `"B"` 毫无意义。把全部 $40$ 个得分合并，跨 $R$ 次置换把它们打乱成两组各 $20$ 个，并计算双侧**$p$ 值**：
  $$p = \frac{1 + \#\bigl\{r : |\text{gap}_r| \ge |\text{gap}_{\text{obs}}|\bigr\}}{R + 1}$$
:::

::: {.col .fig}
@!mdl-statistics-the-permutation-test-2
:::
:::
:::

::: {.slide title="代码中的向量化置换检验"}
[Distribution-Free Model Comparison]{.kicker}

对合并后的准确率向量化 $R$ 次随机重贴标签，并检验每模型 $k = 20$ 个种子：

@mdl-statistics-the-permutation-test-1

@!statistics-permutation-test

::: {.d2l-note}
**分子分母中的 $+1$ 为何重要：** 把观测到的标签安排当作 $H_0$ 下 $R + 1$ 个可交换安排之一，保证观测差距的名次在 $\{1, \dots, R+1\}$ 上均匀，从而保证 $P_{H_0}(p \le \alpha) \le \alpha$。
:::
:::

::: {.slide title="参数化 z 检验与拒绝域"}
[Closed-Form Hypothesis Testing]{.kicker}

::: {.cols .vc}
::: {.col}
- 对已知 $\sigma$ 的 $x_1, \dots, x_n \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(\mu, \sigma^2)$，检验 $H_0 : \mu = 0$ 使用标准化统计量：
  $$T = \frac{\bar{x}}{\sigma / \sqrt{n}} = \frac{\sqrt{n}\,\bar{x}}{\sigma} \;\underset{H_0}{\sim}\; \mathcal{N}(0, 1)$$
- **双侧 $p$ 值与临界阈值：**
  $$p = 2\bigl(1 - \Phi(|T|)\bigr) \le \alpha \iff |T| \ge z_{1 - \alpha/2}$$
  在 $\alpha = 0.05$ 时，$z_{0.975} \approx 1.96$：只要 $\bar{x}$ 偏离 $0$ 超过 $1.96$ 个标准误，我们就拒绝 $H_0$。
- **两样本种子比较：** $T = \frac{\bar{x}_B - \bar{x}_A}{\sigma\sqrt{2/k}}$ 有 $\mathrm{se} = 0.01\sqrt{2/20} \approx 0.00316$（$+0.008$ 为 $2.53\,\mathrm{se}$）。
:::

::: {.col .fig}
@fig:mdl-prob-significance
:::
:::
:::

::: {.slide title="第一类错误、第二类错误与统计功效"}
[The 2×2 Decision Matrix of an Experiment]{.kicker}

::: {.cols .vc}
::: {.col}
- **第一类错误（假阳性，率 $\alpha$）：** 在 $H_0$ 为真时拒绝 $H_0$（宣称虚假的提升）。
- **第二类错误（假阴性，率 $\beta$）：** 在 $H_A$ 为真时未能拒绝 $H_0$（错过真实的收益）。
- **统计功效（$1 - \beta$）：** 检测出大小为 $\delta$ 的真实效应的概率：
  $$1 - \beta = P(\text{reject } H_0 \mid H_A \text{ true})$$
- **要避免的两个经典 $p$ 值谬误：**
  1. $p$ 是 $P(\text{data this extreme} \mid H_0)$，**不是** $P(H_0 \mid \text{data})$。
  2. $p > 0.05$ **并不**证明 $H_0$ 为真：功效不足的检验（$k = 5$ 个种子）会常态化地错过真实收益。
:::

::: {.col .fig}
@fig:mdl-prob-type-i-ii-matrix
:::
:::
:::

::: {.slide title="为什么 p 值在原假设下均匀分布"}
[Exact Calibration of the False-Positive Rate]{.kicker}

**命题：** 若 $T$ 在 $H_0$ 下有连续 CDF $F$，则单侧 $p$ 值 $p = 1 - F(T)$ 与双侧 $p$ 值 $p = 2\min\{F(T), 1 - F(T)\}$ 在 $H_0$ 下都服从 $\mathrm{Unif}(0, 1)$，故 $P_{H_0}(p \le \alpha) = \alpha$。

- **证明：** 由逆变换抽样的逆命题，$U = F(T)$ 满足 $P(U \le u) = P(T \le F^{-1}(u)) = F(F^{-1}(u)) = u$，故 $U \sim \mathrm{Unif}(0, 1)$。于是 $P(2\min\{U, 1-U\} \le \alpha) = P(U \le \alpha/2) + P(U \ge 1 - \alpha/2) = \alpha/2 + \alpha/2 = \alpha$。$\blacksquare$

@!mdl-statistics-two-kinds-of-error-and-power-1
:::

::: {.slide title="功效分析与样本量规划"}
[Why 5 Seeds Miss Real Gains & the 1/δ² Scaling Law]{.kicker}

::: {.cols .vc}
::: {.col}
- 在 $H_A$ 下，标准化效应为 $\delta = |\mu|/\sigma$ 时，$T \sim \mathcal{N}(\delta\sqrt{n}, 1)$ 在 $T \ge z_{1-\alpha/2}$ 时拒绝，给出功效：
  $$1 - \beta \approx \Phi\bigl(\delta\sqrt{n} - z_{1-\alpha/2}\bigr)$$
- **达到目标功效 $1 - \beta$ 的样本量（$\alpha = 0.05$、power $0.80$ $\implies$ $z_{0.975} + z_{0.80} = 1.96 + 0.842 = 2.802$）：**
  $$n = \frac{(z_{1-\alpha/2} + z_{1-\beta})^2}{\delta^2} \approx \frac{7.85}{\delta^2}$$
  （两样本检验时每组加倍为 $k \approx \frac{15.7}{\delta^2}$）。
- 在 $\delta = 0.8$ 处，$80\%$ 功效需要每模型 $k = 25$ 个种子（$k = 20$ 给出 $72\%$ 功效；$k = 5$ 仅 $24\%$）。
:::

::: {.col .fig}
@fig:mdl-prob-power
:::
:::
:::

::: {.slide title="配对比较：剥离共享噪声"}
[Why Competing Models Must Share the Same Test Set]{.kicker}

在*相同*的 $1{,}000$ 道题上评估分类器 A（$912/1000$）与分类器 B（$921/1000$），使我们能分析逐题差异 $d_i = x_{B,i} - x_{A,i} \in \{-1, 0, +1\}$。当 $959$ 次一致有 $d_i = 0$，仅 $41$ 道题不一致（B 25 道、A 16 道）时，**符号翻转置换检验**对这 $41$ 次不一致翻转符号：

@!mdl-statistics-paired-comparisons

- **海量的样本量节省（标签减少 $9\times$）：** 因为 $\mathrm{Var}(X_B - X_A) = \mathrm{Var}(X_B) + \mathrm{Var}(X_A) - 2\,\mathrm{Cov}(X_B, X_A)$，共享题目上的正相关砍掉了噪声。在模型于 $4\%$ 的题上不一致时检测 $91\%$ 对 $90\%$ 的准确率（$\mathrm{Var}(d_i) \approx 0.0399$）需要 **$n \approx 3{,}100$ 道配对题**，而非配对则需**每模型 $13{,}500$ 道题**（合计 $27{,}000$）。
:::

::: {.slide title="多重检验、p 值操纵与邦费罗尼"}
[Controlling False Discoveries in Hyperparameter Sweeps]{.kicker}

::: {.cols .vc}
::: {.col}
- **假阳性膨胀：** 在 $\alpha = 0.05$ 下检验 $m = 20$ 个零模型，以 $1 - 0.95^{20} \approx \mathbf{64.2\%}$ 的概率产生至少一个虚假发现。
- **邦费罗尼校正（$\alpha/m$）：** 只在 $p_j \le \alpha/m$ 时拒绝，经并集界保证 $\mathrm{FWER} \le m(\alpha/m) = \alpha$，即便各检验相关。
- **本杰米尼–霍赫贝格（FDR $\le \alpha$）：** 排序 $p_{(1)} \le \dots \le p_{(m)}$ 并找出满足 $p_{(k)} \le \frac{k}{m}\alpha$ 的最大 $k$，在大扫描（$m \gg 100$）中保持功效。
:::

::: {.col .fig .big}
@fig:ch36-prob-bonferroni-fdr
:::
:::
:::

::: {.slide title="置信区间：程序命中率对阵真值"}
[Frequentist Coverage Guarantee]{.kicker}

::: {.cols .vc}
::: {.col}
- **$1 - \alpha$ 置信区间**是一个随机区间 $C_n = [L(x_{1:n}), U(x_{1:n})]$，其构造程序以至少 $1 - \alpha$ 的概率捕获固定参数 $\theta$：
  $$P_\theta(C_n \ni \theta) \ge 1 - \alpha \quad \text{for every } \theta$$
- **随机性在哪里：** $\theta$ 固定；区间 $C_n$ 随样本移动。$100$ 个独立实验中，$\sim 95$ 个区间覆盖 $\theta$，$\sim 5$ 个错过。
- **置信对阵可信（$9/13$ 硬币）：**
  - *频率派 $95\%$ 沃尔德区间 $(0.44, 0.94)$：* 该程序的目标是在重复实验中以 $95\%$ 覆盖固定 $\theta$，但只是渐近地：在 $13$ 次抛掷下，$\theta = 1/2$ 处的覆盖率约 $91\%$。
  - *贝叶斯 $95\%$ 可信区间 $(0.42, 0.87)$：* 在 $\mathrm{Beta}(1,1)$ 先验下，$P(\theta \in (0.42, 0.87) \mid x=9) = 0.95$。
:::

::: {.col .fig}
@fig:mdl-prob-coverage
:::
:::
:::

::: {.slide title="高斯、学生 t 与沃尔德置信区间"}
[Inverting the Sampling Distribution]{.kicker}

把概率陈述 $|\bar{x} - \mu| \le h \iff \mu \in [\bar{x} - h, \bar{x} + h]$ 反转，得到置信区间：

- **已知 $\sigma$ 对估计的 $s$：** $\sigma$ 已知时，$h = z_{1-\alpha/2}\frac{\sigma}{\sqrt{n}}$（$95\%$ 时为 $1.96\frac{\sigma}{\sqrt{n}}$）。把 $\sigma$ 换成样本标准差 $s$ 引入额外的分母噪声，故 $(\bar{x} - \mu)/(s/\sqrt{n}) \sim t_{n-1}$，需要尾部更重的**学生 $t$ 分位数** $t_{n-1, 0.975}$（$n=2$ 时 $12.71$；$n=5$ 时 $2.776$；$n=100$ 时 $1.984$ $\to$ $1.96$）。
- **准确率的沃尔德区间（$\hat{\theta} \pm 1.96\sqrt{\hat{\theta}(1-\hat\theta)/n}$）** 与 $n = 100$ 时跨 $1{,}000$ 次试验的经验覆盖率：

@!statistics-confidence-interval

@!mdl-statistics-a-gaussian-example-1
:::

::: {.slide title="检验–区间对偶与德尔塔方法"}
[Inverting Tests & Propagating Error Bars Through Functions]{.kicker}

::: {.cols}
::: {.col}
**1. 检验与置信集的对偶**

- $H_0 : \mu = \mu_0$ 的双侧水平 $\alpha$ 检验当且仅当 $|\bar{x} - \mu_0| \le 1.96\frac{\sigma}{\sqrt{n}} \iff \mu_0 \in [\bar{x} - h, \bar{x} + h]$ 时未能拒绝 $H_0$。
- **普适反转定理：** 对 $H_0 : \theta = \theta_0$ 的*任何*水平 $\alpha$ 检验，收集所有未被拒绝的参数值
  $$C_n = \bigl\{\theta_0 : \text{test of } H_0:\theta=\theta_0 \text{ does not reject}\bigr\}$$
  自动构成精确的 $1 - \alpha$ 置信集。
- **修护边界越界（29/30 全对）：** 沃尔德区间 $(0.90, 1.03)$ 越过 $1.0$，而反转精确二项检验保留的是 $(0.83, 0.999) \subset [0, 1]$。
:::

::: {.col}
**2. 光滑函数 $g(\hat{\theta})$ 的德尔塔方法**

- $\hat{\theta}$ 中的不确定性如何传播到 $g(\hat{\theta})$（如对数几率）？线性化 $g(\hat{\theta}) \approx g(\theta) + g'(\theta)(\hat{\theta} - \theta)$ 以局部斜率缩放标准误：
  $$\mathrm{se}\bigl(g(\hat{\theta})\bigr) \approx \bigl|g'(\hat{\theta})\bigr|\,\mathrm{se}(\hat{\theta})$$
  （向量情形为 $\mathrm{Var}(g(\hat{\boldsymbol{\theta}})) \approx \nabla g^\top \boldsymbol{\Sigma}\nabla g$）。
- **$\hat{\theta} = 0.90$ 的对数几率（$n = 1{,}000$，$\mathrm{se} = 0.0095$）：**
  由于 $g(\theta) = \log\frac{\theta}{1-\theta}$ 的导数 $g'(0.9) = \frac{1}{0.9 \times 0.1} \approx 11.11$，$\mathrm{se}(\text{log-odds}) \approx 11.11 \times 0.0095 \approx \mathbf{0.105}$。
:::
:::
:::

::: {.slide title="非参数自助法：代入式重抽样"}
[Error Bars Where No Closed-Form Formula Exists]{.kicker}

::: {.cols .vc}
::: {.col}
- **Efron 的代入原理（1979）：** 用经验分布 $\hat{F}_n$（在每个观测点 $x_i$ 上放质量 $1/n$）替换未知的真实分布 $F$。
- **三步算法：**
  1. 从 $\{x_1, \dots, x_n\}$ 中**有放回地**抽 $n$ 个点。
  2. 在重抽样 $r$ 上重算统计量 $\hat{\theta}^*_r$。
  3. 重复 $R$ 次；用 $\mathrm{sd}(\hat{\theta}^*_{1:R})$ 作为 $\mathrm{se}(\hat{\theta})$，用 $2.5\%$ 与 $97.5\%$ 分位数作为 $95\%$ 百分位区间。
- 当观测 i.i.d. 且泛函光滑时，自动适用于复杂指标（中位数、AUC、F1、BLEU）。
:::

::: {.col .fig}
@fig:mdl-prob-bootstrap
:::
:::
:::

::: {.slide title="自助法验证与两个经典失效"}
[When Resampling Succeeds and When It Breaks]{.kicker}

::: {.cols .vc}
::: {.col}
- **对光滑统计量成功：** 恢复出精确的准确率 SE $0.0090$，并在不知道密度 $f(m)$ 的情况下估计 $\mathrm{Exp}(1)$ 中位数的 SE（$\approx 0.071$）：

@!statistics-bootstrap-contrast

@!statistics-bootstrap
:::

::: {.col}
- **失效 1：非光滑的极端量（$U(0, \theta)$ 上的 $\hat{\theta} = \max_i x_i$）：** 每个重抽样都有 $\hat{\theta}^* \le \hat{\theta} < \theta$（CI 覆盖率 $0\%$），并把质量堆积在样本最大值处：
  $$P(\hat{\theta}^* = \hat{\theta}) = 1 - \left(1 - \frac{1}{n}\right)^n \xrightarrow{n \to \infty} 1 - \frac{1}{e} \approx 0.632$$
- **失效 2：聚类的基准（$G$ 篇文章 $\times$ $m$ 道题，文章内相关性 $\rho$）：**
  $$\mathrm{Var}(\hat{\theta}) = \frac{\theta(1 - \theta)}{Gm}\bigl(1 + (m - 1)\rho\bigr)$$
  在 $m = 20$、$\rho = 0.1$ 处，逐题重抽样把 $\mathrm{se}$ 低估 $\sqrt{2.9} \approx \mathbf{1.7\times}$。**修正：**对整篇文章做簇自助法。
:::
:::
:::

::: {.slide title="概念检查：贝塞尔校正、功效与自助法"}
[Check Your Understanding]{.kicker}

用三个实用的统计设计问题检验你的理解：

1. **目标效应的样本量：** 用 $n \approx 7.85/\delta^2$（$\alpha = 0.05$，$80\%$ 功效），检测 $\delta = 0.5$ 的标准化效应需要多少个独立观测？若 $\delta$ 缩小五倍到 $\delta = 0.1$ 呢？
2. **聚类基准的误差棒：** 一个视觉基准有 $G = 200$ 段视频、每段 $m = 16$ 帧。同一视频内各帧的预测相关系数 $\rho = 0.2$。朴素的逐帧自助法把真实标准误低估了多少倍？
3. **为什么单个样本最大值在 63.2% 的重抽样中重复：** 在 $n$ 个不同点的样本中，当 $n \to \infty$ 时，某个特定观测 $x_i$ 在容量 $n$ 的自助重抽样中*从不*被选中的概率是多少？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 在 $\delta = 0.5$ 处，$n \approx 7.85 / 0.25 \approx \mathbf{32}$ 个观测。把 $\delta$ 缩小 $5\times$ 到 $0.1$ 需要 $5^2 = 25\times$ 的数据：$n \approx 7.85 / 0.01 = \mathbf{785}$ 个观测。
2. 方差膨胀因子为 $1 + (m - 1)\rho = 1 + 15(0.2) = 4.0$，所以朴素的逐帧自助法把真实标准误低估 **$\sqrt{4.0} = 2.0\times$**。
3. $n$ 次抽取的每一次以 $1 - 1/n$ 的概率错过 $x_i$，所以全部 $n$ 次都错过 $x_i$ 的概率为 **$(1 - 1/n)^n \to e^{-1} \approx 36.8\%$**（即每个重抽样包含约 $63.2\%$ 的原始不同点）。
:::
:::

::: {.slide title="总结：统计估计与检验"}
[Key Takeaways]{.kicker}

| 统计工具 | 数学公式/规则 | §{sec_mdl-statistics} 中的基准数值 | 深度学习工程角色 |
| :--- | :--- | :--- | :--- |
| **样本比例 $\hat{\theta}_n$** | $\mathbb{E}[\hat{\theta}_n] = \theta$，$\mathrm{se}(\hat{\theta}_n) = \sqrt{\theta(1-\theta)/n}$ | $912/1000 \implies 91.2\% \pm 0.90\%$（$\mathrm{se}$） | 分类测试准确率上的误差棒 |
| **无偏方差 $s^2$** | $s^2 = \frac{1}{n-1}\sum_{i=1}^n (x_i - \bar{x})^2$（`ddof=1`） | 除以 $n$ 有偏差 $-\sigma^2/n$ | 小 $k$ 时估计种子间方差 |
| **偏差–方差三角形** | $\mathrm{MSE}(\hat{\theta}_n) = \mathrm{Bias}(\hat{\theta}_n)^2 + \mathrm{Var}(\hat{\theta}_n)$ | 收缩均值 $0.65\bar{x}$（$0.35$）胜过 $\bar{x}$（$0.53$） | 正则化、收缩与模型复杂度 |
| **蒙特卡洛积分** | $\mathrm{RMSE}(\frac{1}{N}\sum_{i=1}^N g(\mathbf{x}_i)) = \sigma / \sqrt{N}$ | 对 $d > 4$ 胜过二阶网格（$N^{-2/d}$） | 高维损失、ELBO 与梯度估计 |
| **置换与配对检验** | $p = \frac{1 + \#\{\|\text{gap}_r\| \ge \|\text{gap}_{\text{obs}}\|\}}{R+1}$；$P_{H_0}(p \le \alpha) \le \alpha$ | 配对把 $90\%\text{ 对 }91\%$ 的预算削减 $9\times$ | 跨共享测试集/种子比较模型 |
| **功效与样本量** | $1 - \beta \approx \Phi(\delta\sqrt{n} - z_{1-\alpha/2})$；$n \approx 7.85/\delta^2$ | $\delta = 0.8$：$k=25$ 个种子（$80\%$）、$k=5$（$24\%$） | 消融预算与邦费罗尼（$\alpha/m$）的规模设定 |
| **置信区间与自助法** | $P_\theta(C_n \ni \theta) \ge 1-\alpha$；有放回重抽 $n$ 个 | $\bar{x} \pm t_{n-1, 0.975}s/\sqrt{n}$；按组簇重抽样 | 准确率、对数几率与 F1/BLEU 的有效不确定性 |
:::
