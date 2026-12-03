# 分布
:label:`sec_mdl-distributions`

在 :numref:`sec_mdl-random_variables` 与 :numref:`sec_mdl-joint-distributions` 中，我们建立了描述随机量的一套通用语言：概率质量函数、密度、期望与方差。深度学习中的每一个预测模型都在说这套语言，无论它是否明说。二分类器输出单个数字，即标签为 1 的概率。语言模型为其词表中的每个词元输出一个概率，并受总和为一的约束。回归网络预测一个实数，并通过最小化平方误差来训练。在每种情形下，模型都在隐式地为其标签选择一种概率分布，而这个选择决定了它最小化的损失函数。这些分布分别是什么？它们从何而来？我们又该如何计算它们的均值与方差？

令人惊讶的是，仅仅一次抛硬币就足以带我们走完几乎全部答案。假设一枚硬币在 13 次抛掷中 9 次正面朝上。如果这枚硬币是公平的，这个结果有多不寻常？回答这个问题需要知道重复抛掷中正面次数的分布，而这个分布恰好也是支配分类器答对多少测试样本的同一个分布。稍后我们就会看到，出现 9 个正面的概率约为 9%。

本节的核心思想是：少数几个基本分布全都从那次抛硬币中生长出来。在固定次数的抛掷中数正面，得到二项分布。让大量抛掷各自很少出现正面，就引出泊松分布；而等到下一次稀有事件所需的等待时间，则给出指数分布。把许多普通抛掷相加并重新缩放，便产生高斯分布。由于每种分布都由更简单的部件构造而成，它的均值与方差可以直接从构造中推出，而且每次论证都简短而富有启发性。

选择合适的分布并不只是记号问题。例如，一个方差过小的计数模型，会让由它算出的每个误差棒都窄得具有欺骗性。本节有三个结果的意义远超本节：泊松极限及其等待时间、中心极限定理，以及高斯向量的条件化公式。相比之下，离散均匀分布、Gamma 分布与拉普拉斯分布初读时可以略过。

:numref:`fig_mdl-prob-family-tree` 勾勒出我们要研究的分布如何彼此构造。

![本节中的每种分布都由一次抛硬币生长而来。实线箭头构造出一种新分布（通过求和、等待时间、随机符号、坐标向量或等概率），虚线箭头表示在试验次数或点数增长时取极限。泊松分布与指数分布描述同一事件流：一个在窗口内计数，一个在到达之间计时。](../img/mdl-prob-family-tree.svg)
:label:`fig_mdl-prob-family-tree`

```{.python .input #distributions-imports}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #distributions-imports}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #distributions-imports}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #distributions-imports}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 离散分布

离散随机变量取值于一个可数集合，例如 $\{0,1\}$ 或 $\{0,1,2,\dots\}$。它的分布由概率质量函数（pmf）$P(X=k)\ge0$ 给出，并满足 $\sum_k P(X=k)=1$。其均值为 $\mathbb{E}[X]=\sum_k k\,P(X=k)$，方差为 $\textrm{Var}(X)=\mathbb{E}[X^2]-\mathbb{E}[X]^2$。:numref:`fig_mdl-prob-discrete-pmfs` 预览了本部分将会遇到的离散分布，它们都在贯穿全节的示例上求值。

![贯穿全节的示例上的四个概率质量函数。Bernoulli$(9/13)$：与观测到的正面频率相符的硬币的单次抛掷。Binomial$(13,\frac{1}{2})$：13 次公平抛掷中正面的次数，橙色茎线标出 $P(X=9)=715/8192\approx0.087$。Poisson$(4)$：平均速率为每分钟四次的服务器请求。由 logits $(2, 1, 0.1, -1)$ 产生的四类别分布，并与均匀概率 $1/4$ 对照。二项分布与泊松分布的峰值都在各自均值附近（$6.5$ 与 $4$），并共用同一纵轴；结果数较少的两幅面板共用另一个纵轴。](../img/mdl-prob-discrete-pmfs.svg)
:label:`fig_mdl-prob-discrete-pmfs`

### 伯努利分布

最简单的随机量只有两个结果：硬币正面或反面朝上，用户点击或忽略广告，分类器答对或答错一个样本。一个数字就完整描述了这个实验：我们标记为 $1$ 的结果的概率 $p$。

*伯努利*随机变量 $X\sim\mathrm{Bernoulli}(p)$ 以概率 $p$ 取值 $1$，以概率 $1-p$ 取值 $0$，其中 $0\le p\le1$。两种情形可以整齐地合并为一个公式：

$$
P(X=x) = p^{x}(1-p)^{1-x}, \qquad x\in\{0,1\}.
$$
:eqlabel:`eq_mdl-bernoulli_pmf`

这里的指数起到开关的作用：当 $x=1$ 时公式化为 $p$，当 $x=0$ 时化为 $1-p$。

各阶矩容易计算（如 :numref:`sec_prob` 中那样）。均值就是 $\mathbb{E}[X]=1\cdot p + 0\cdot(1-p)=p$。由于 $X$ 只取 $0$ 和 $1$，有 $X^2=X$，所以 $\mathbb{E}[X^2]=p$。因此方差为 $\textrm{Var}(X)=p-p^2=p(1-p)$，即两个结果概率之积。当结果确定时（$p=0$ 或 $p=1$）它为零，而对公平硬币（$p=\tfrac12$）达到最大值 $\tfrac14$。

在深度学习中，二分类器输出标签 $y$ 等于 $1$ 的概率的一个估计 $\hat p$。由 :eqref:`eq_mdl-bernoulli_pmf`，它赋予观测标签的负对数概率为 $-\log P(y)=-y\log\hat p-(1-y)\log(1-\hat p)$，这正是*二元交叉熵*损失。因此，用二元交叉熵训练分类器等价于为每个标签拟合一个伯努利分布。

后文会出现两枚不同的硬币，把它们区分开是有好处的。开篇问题问的是一枚公平硬币，$p=\tfrac12$。相比之下，概率与观测数据相符的那枚硬币是 $p=9/13\approx0.69$，其单次抛掷的方差为 $\tfrac{9}{13}\cdot\tfrac{4}{13}\approx0.21$。

### 二项分布

回到开篇的谜题，我们想知道 13 次公平抛掷中正面次数的分布，尤其想看到 9 个正面有多可能。

从最小的非平凡情形——两次抛掷——开始。四种可能结果是 TT、HT、TH 和 HH，因此

$$
P(X=0)=(1-p)^2,\qquad P(X=1)=2p(1-p),\qquad P(X=2)=p^2 .
$$

$P(X=1)$ 中的因子 $2$ 计入了安排一个正面和一个反面的两种方式，而由二项式展开，三个概率之和为 $(p+1-p)^2=1$。

一般地，$n$ 次抛掷中的正面数是 $n$ 个指示变量之和，每次抛掷对应一个。若抛掷 $X_1,\dots,X_n$ 相互独立且各自服从具有相同 $p$ 的 $\mathrm{Bernoulli}(p)$，则它们的和服从*二项*分布：

$$
X = \sum_{i=1}^{n} X_i \sim \mathrm{Binomial}(n,p).
$$
:eqlabel:`eq_mdl-binomial_sum`

从 $n$ 次抛掷中选出哪 $k$ 次正面朝上有 $\binom nk$ 种方式，而由独立性，每种具体排列的概率都是 $p^k(1-p)^{n-k}$。排列数乘以任一排列的概率，便得到二项 pmf：

$$
P(X=k) = \binom{n}{k}\,p^k(1-p)^{n-k}, \qquad k=0,1,\dots,n.
$$
:eqlabel:`eq_mdl-binomial_pmf`

对 $n=2$，由此可复现上面的三个概率。对公平硬币，13 次抛掷中出现 9 个正面可以有 $\binom{13}{9}=715$ 种不同排列，每种的概率为 $2^{-13}=1/8192$，所以

$$
P(X=9) = \frac{715}{8192} \approx 0.087 .
$$

看到 9 个正面*或更多*的概率是 $(715+286+78+13+1)/8192$，等于 $1093/8192\approx0.133$。$13.3\%$ 的尾概率是否足以让人怀疑硬币的公平性，这是一个统计学问题，我们暂且搁置。

**均值与方差。** 直接从 pmf 计算 $\sum_k k\,P(X=k)$ 会很繁琐。相反，求和表示 :eqref:`eq_mdl-binomial_sum` 让我们一行就得到两个矩。因为期望对任意一组随机变量都是线性的，无论它们是否相关，

$$
\mathbb{E}[X] = \sum_{i=1}^n \mathbb{E}[X_i] = np .
$$

对于方差，回忆 :numref:`sec_mdl-joint-distributions` 中的结论：独立变量的协方差为零，因此*独立*变量之和的方差等于各自方差之和：

$$
\textrm{Var}(X) = \sum_{i=1}^n \textrm{Var}(X_i) = np(1-p).
$$

于是 $n$ 次独立抛掷的均值和方差都是单次抛掷的 $n$ 倍。对 13 次公平抛掷，均值为 $6.5$，方差为 $3.25$，标准差为 $\sqrt{3.25}\approx1.80$。看到 9 个正面意味着我们处在均值上方 $(9-6.5)/1.80\approx1.4$ 个标准差处。

注意这两个矩公式依赖不同的假设，这一区别很容易被忽视。均值 $np$ 即使在各次抛掷相关时也成立；如果第 $i$ 次抛掷有自己的概率 $p_i$，均值就直接变成 $\sum_i p_i$。然而方差公式关键性地要求独立性。如果我们的 13 次"抛掷"实际上是把一次公平抛掷复制了 13 份，那么 $X$ 只会取 $0$ 或 $13$，其方差为 $13^2\cdot\tfrac14=42.25$，比 $np(1-p)$ 大十三倍。

**相邻比。** 直接计算 :eqref:`eq_mdl-binomial_pmf` 涉及阶乘，当 $n$ 很大时会迅速溢出。幸运的是，我们可以不借助任何阶乘来计算整个 pmf：考察相邻概率之比，所有阶乘都会消去：

$$
\frac{\binom{n}{k+1}}{\binom nk}
= \frac{k!\,(n-k)!}{(k+1)!\,(n-k-1)!} = \frac{n-k}{k+1},
\qquad\text{so}\qquad
\frac{P(X=k+1)}{P(X=k)} = \frac{n-k}{k+1}\cdot\frac{p}{1-p}.
$$

这个比值有直接的组合意义。从一个含 $k$ 个正面的集合出发，我们可以任选 $n-k$ 个剩余反面之一把它翻成正面；每个得到的 $k+1$ 个正面的集合都能以 $k+1$ 种方式到达，而因子 $p/(1-p)$ 把一个反面的概率换成正面的概率。从 $P(X=0)=(1-p)^n$ 出发，反复乘以这个比值即可生成整个 pmf。此外，该比值在 $k+1<(n+1)p$ 时大于 $1$，此后降到 $1$ 以下，这证明二项 pmf 平滑上升至均值附近的单一峰值，然后下降。

这个递推只需三行 Python。我们把它封装为可复用函数，因为下文要用它与泊松极限和高斯钟形曲线作比较。

```{.python .input #distributions-binomial}
def binomial_pmf(n, p, kmax):
    """P(X=k) for k = 0..kmax, built from P(X=0) by the successive ratio."""
    pmf = [(1 - p) ** n]
    for k in range(kmax):
        pmf.append(pmf[-1] * max(n - k, 0) / (k + 1) * p / (1 - p))
    return np.array(pmf)

n, p = 13, 0.5
pmf = binomial_pmf(n, p, n)
print(f'P(X=9): by the ratio {pmf[9]:.4f}, by counting {math.comb(13, 9) / 2**13:.4f}')
print(f'P(X>=9) = {pmf[9:].sum():.4f}')
print(f'mean np = {n * p}, variance np(1-p) = {n * p * (1 - p)}')
```

正如预期，比值递推复现了 $715/8192\approx0.0873$ 与尾概率 $0.1334$。

### 泊松分布

许多现实世界的计数没有自然的上限 $n$。假设一台 Web 服务器以平均每分钟 $\lambda=4$ 的速率接收请求，而对可能到达多少请求没有固定上限。完全静默的一分钟有多可能？突然爆发 10 个或更多请求又有多可能？

为了把它与我们抛硬币的机制联系起来，设想把这一分钟分成 $n$ 个微小子区间。我们的模型作两个简化假设：每个子区间足够短，以至于两个请求绝不会落在同一时间片内；各时间片作为独立试验，具有相同的到达概率 $4/n$。在这些假设下，一分钟内的总计数服从 $\mathrm{Binomial}(n,4/n)$。它对每个 $n$ 的均值都是 $n\cdot\tfrac4n=4$，而方差 $4(1-\tfrac4n)$ 稳步趋近 $4$。静默一分钟的概率为 $(1-\tfrac4n)^n$，在 $n=20$ 时等于 $0.0115$，在 $n=100$ 时等于 $0.0169$，在 $n=1000$ 时等于 $0.0182$，收敛到 $e^{-4}\approx0.0183$。随着时间片越来越细，概率趋于稳定，指向一个干净的极限分布。

**极限的推导。** 考虑固定计数 $k$、令 $n\to\infty$ 时的 $\mathrm{Binomial}(n,\lambda/n)$。重写二项 pmf 会显出四个因子，其中三个有初等极限：

$$
\begin{aligned}
\binom{n}{k}\Bigl(\frac\lambda n\Bigr)^k\Bigl(1-\frac\lambda n\Bigr)^{n-k}
&= \underbrace{\frac{n(n-1)\cdots(n-k+1)}{n^k}}_{\to\,1}
  \cdot \frac{\lambda^k}{k!} \\
&\quad\cdot \underbrace{\Bigl(1-\frac\lambda n\Bigr)^{n}}_{\to\,e^{-\lambda}}
  \cdot \underbrace{\Bigl(1-\frac\lambda n\Bigr)^{-k}}_{\to\,1} .
\end{aligned}
$$

第一个因子是 $k$ 个各自趋近 $1$ 的分式之积；第三个是定义指数函数的经典极限 $(1-\lambda/n)^n\to e^{-\lambda}$；最后一个趋近 $1$，因为 $k$ 保持固定。同样的论证适用于任何满足 $np_n\to\lambda$ 的成功概率序列 $p_n$，因为 $(1-p_n)^n\to e^{-\lambda}$ 仍然成立。这一结果称为*稀有事件定律*，保留下来的因子给出速率为 $\lambda>0$ 的*泊松* pmf：

$$
P(X=k) = \frac{\lambda^k e^{-\lambda}}{k!}, \qquad k=0,1,2,\dots
$$
:eqlabel:`eq_mdl-poisson_pmf`

我们记 $X\sim\mathrm{Poisson}(\lambda)$。只要一个计数来自大量独立机会、每个机会单独看都不太可能，而期望总数 $\lambda$ 固定，泊松分布就会出现。由 Taylor 级数 $\sum_{k\ge0}\lambda^k/k!=e^{\lambda}$，它的概率立刻可知总和为一。

**均值与方差。** 我们可以直接从 pmf 读出两个矩。在 $\mathbb{E}[X]$ 的求和中，$k=0$ 项消失，因子 $k$ 与 $k!$ 相消，再把指标平移为 $j=k-1$，就剩下泊松变量的总概率：

$$
\mathbb{E}[X] = \sum_{k\ge1} k\,\frac{e^{-\lambda}\lambda^k}{k!}
= \lambda\sum_{k\ge1}\frac{e^{-\lambda}\lambda^{k-1}}{(k-1)!}
= \lambda\sum_{j\ge0}\frac{e^{-\lambda}\lambda^{j}}{j!} = \lambda .
$$

对 $k(k-1)$ 施加完全相同的技巧可得 $\mathbb{E}[X(X-1)]=\lambda^2$，由此得到方差：

$$
\textrm{Var}(X) = \mathbb{E}[X(X-1)] + \mathbb{E}[X] - \mathbb{E}[X]^2
= \lambda^2+\lambda-\lambda^2 = \lambda .
$$

泊松分布的一个标志性特征是其均值与方差相等。对我们的 Web 服务器，$P(X=0)=e^{-4}\approx0.018$，$P(X=4)=\tfrac{4^4}{4!}e^{-4}\approx0.195$，$P(X\ge10)\approx0.008$：静默一分钟大约每小时发生一次，十个或更多请求的爆发大约每两小时一次。均值与方差的这种相等也是一种敏锐的诊断。如果许多分钟内的观测请求计数的方差达到均值的数倍，那么我们的建模假设至少有一条已经失效（也许是流量在一小时内波动，或者请求会触发级联的后续请求），而来自泊松模型的误差棒将会危险地偏窄。标准补救办法——让泊松速率本身随机——在习题 :exref:`ex_mdl-distributions-gamma-poisson-mixture` 中探讨。

**泊松过程。** 把我们切分时间片的图景以每单位时间速率 $\lambda$ 推广到整条时间轴上，就得到连续时间中事件到达的模型。任意长度为 $t$ 的窗口包含 $nt$ 个时间片，因此其事件计数为 $\mathrm{Binomial}(nt,\lambda/n)$，收敛到 $\mathrm{Poisson}(\lambda t)$。互不重叠的窗口取自不相交的时间片，因此它们的计数相互独立。这一连续时间的事件流就是速率为 $\lambda$ 的*泊松过程*。在下一部分我们将看到，其事件之间的等待时间服从指数分布。

与二项分布一样，泊松 pmf 服从简单的相邻比 $P(X=k+1)/P(X=k)=\lambda/(k+1)$。让我们用它计算服务器的各项概率，并用 $100{,}000$ 个模拟分钟检验各阶矩。

```{.python .input #distributions-poisson}
rng = np.random.default_rng()

def poisson_pmf(lam, kmax):
    """P(X=k) for k = 0..kmax, built from P(X=0) = e^-lam by the ratio lam/(k+1)."""
    pmf = [math.exp(-lam)]
    for k in range(kmax):
        pmf.append(pmf[-1] * lam / (k + 1))
    return np.array(pmf)

pmf = poisson_pmf(4.0, 60)
print(f'P(0) = {pmf[0]:.3f}, P(4) = {pmf[4]:.3f}, P(X>=10) = {pmf[10:].sum():.3f}')
counts = rng.poisson(4.0, 100000)
print(f'100,000 simulated minutes: mean {counts.mean():.2f}, '
      f'variance {counts.var(ddof=1):.2f}')
```

模拟计数的均值与方差都在 $4$ 左右。

**二项到泊松的极限。** $\mathrm{Binomial}(n,4/n)$ 多快收敛到 $\mathrm{Poisson}(4)$？让我们把它们的 pmf 画在一起，并用*全变差距离* $\tfrac12\sum_k|P_{\mathrm{Bin}}(k)-P_{\mathrm{Poi}}(k)|$ 度量差异，它等于两种分布赋予任何事件的概率之间的最大差。

```{.python .input #distributions-binomial-to-poisson}
ns, ks = (5, 20, 100), np.arange(15)
d2l.plot(ks, [binomial_pmf(n, 4 / n, 14) for n in ns] + [poisson_pmf(4.0, 14)],
         xlabel='k', ylabel='P(X=k)', fmts=('o-', 's--', '^-.', 'k*:'),
         legend=[f'Binomial({n}, 4/{n})' for n in ns] + ['Poisson(4)'],
         figsize=(5, 3))
for n in (20, 100, 1000):
    tv = 0.5 * np.abs(binomial_pmf(n, 4 / n, 60) - poisson_pmf(4.0, 60)).sum()
    print(f'n = {n:4d}: total-variation distance {tv:.3f}')
```

在 $n=5$ 时，二项分布不可能超过五个请求，其峰值明显偏高。到 $n=100$ 时，两个 pmf 在视觉上已无法区分。全变差距离从 $n=20$ 的 $0.056$ 降到 $n=100$ 的 $0.010$，再到 $n=1000$ 的 $0.001$，大致按 $1/n$ 的比例缩小。

### 类别分布与多项分布

具有 $K$ 个类别的分类器，或从词表预测下一个词元的语言模型，都要在多于两个的结果中做选择。类别分布不过是一枚 $K$ 面的硬币。

*类别*随机变量取值于 $\{1,\dots,K\}$，其概率由向量 $\mathbf p=(p_1,\dots,p_K)$ 给出，其中 $p_k\ge0$ 且 $\sum_k p_k=1$：

$$
P(X=k) = p_k .
$$
:eqlabel:`eq_mdl-categorical_pmf`

当 $K=2$ 时，它退化为伯努利分布。在神经网络中，我们很少直接预测概率；相反，网络输出称为 *logits* 的无约束实数得分 $z_1,\dots,z_K$，并通过 *softmax* 函数把它们转换为类别分布：

$$
p_k = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}} .
$$
:eqlabel:`eq_mdl-softmax`

取指数保证每一项都为正，除以总和则确保它们加起来为一。例如，logits $\mathbf z=(2,1,0.1,-1)$ 产生 $\mathbf p\approx(0.638,0.235,0.095,0.032)$。把真实类别写成独热向量 $\mathbf y$，赋予观测标签的负对数概率为 $-\log p_y=-\sum_k y_k\log p_k$，即 :numref:`subsec_softmax-regression-loss-func` 中的 *softmax 交叉熵*损失。正如二元交叉熵拟合伯努利分布，softmax 交叉熵为每个标签拟合一个类别分布。

**离散均匀分布。** 最简单的类别分布赋予每个结果相同的概率。在 $\{1,\dots,n\}$ 上取 $p_k=1/n$，就得到*离散均匀*分布 $\mathrm{Unif}\{1,\dots,n\}$：一枚公平的骰子，或均匀随机抽取的一个下标。它的均值与方差来自标准求和 $\sum_{i=1}^n i=\tfrac{n(n+1)}2$ 与 $\sum_{i=1}^n i^2=\tfrac{n(n+1)(2n+1)}6$：

$$
\begin{aligned}
\mathbb{E}[X] &= \frac1n\sum_{i=1}^n i = \frac{n+1}{2}, \\
\textrm{Var}(X) &= \frac{(n+1)(2n+1)}{6} - \frac{(n+1)^2}{4} \\
&= \frac{(n+1)\bigl(2(2n+1)-3(n+1)\bigr)}{12} = \frac{n^2-1}{12}.
\end{aligned}
$$

均值正好位于中点，而方差按 $n^2$ 增长，因为结果跨越长度为 $n-1$ 的范围。对一枚公平的六面骰子，均值为 $3.5$，方差为 $35/12\approx2.92$。

**多项分布。** 正如把伯努利试验重复 $n$ 次得到二项分布，从类别分布中独立抽取 $n$ 个样本并统计每个类别出现的次数，便得到*多项*分布。受 $\sum_k x_k=n$ 约束的计数向量 $\mathbf x=(x_1,\dots,x_K)$ 具有 pmf

$$
P(\mathbf x) = \frac{n!}{x_1!\cdots x_K!}\,\prod_{k=1}^{K} p_k^{x_k}.
$$
:eqlabel:`eq_mdl-multinomial_pmf`

与二项分布一样，前面的多项式系数计算 $n$ 次抽取中产生计数 $\mathbf x$ 的排列数，而乘积给出任一单个排列的概率。对 $K=2$，系数退化为 $\binom{n}{x_1}$，我们便回到二项分布（$13!/(9!\,4!)=715$）。孤立地看任一类别 $k$，每次抽取要么落入类别 $k$，要么不落入，所以 $x_k\sim\mathrm{Binomial}(n,p_k)$，其 $\mathbb{E}[x_k]=np_k$，$\textrm{Var}(x_k)=np_k(1-p_k)$。把所有类别联合起来看，计数向量的均值为 $n\mathbf p$，协方差矩阵为 $n\bigl(\operatorname{diag}(\mathbf p)-\mathbf p\mathbf p^\top\bigr)$，推导见习题 :exref:`ex_mdl-distributions-multinomial-covariance`。注意每个非对角元素都是负的：因为抽取总数 $n$ 固定，某个类别多出的计数必然以其他类别为代价。当 $n=1$ 时，计数向量就是单次类别抽取的独热编码。

让我们为示例 logits 计算 softmax 概率，并从所得类别分布中抽取 $10{,}000$ 个样本，以检验经验频率。

```{.python .input #distributions-categorical}
z = np.array([2.0, 1.0, 0.1, -1.0])          # logits for K = 4 classes
p_cat = np.exp(z) / np.exp(z).sum()           # softmax
draws = rng.choice(4, size=10000, p=p_cat)
print('softmax p   =', p_cat.round(3))
print('frequencies =', (np.bincount(draws, minlength=4) / 10000).round(3))
```

经验频率与 $\mathbf p$ 的偏差约在一个百分点以内。

## 连续分布

连续随机变量由概率密度函数 $p(x)\ge0$ 描述，并满足 $\int p(x)\,dx=1$。概率是密度曲线下的面积，期望与方差则是积分，如 :numref:`sec_mdl-random_variables` 中所述。我们从指数分布开始，因为泊松过程已经把它交到了我们手中。

### 指数分布

让我们回到 Web 服务器。泊松分布告诉我们一分钟内到达多少请求。一位正在配置超时的工程师会问关于同一股流量的一个密切相关的问题：我们要等多久才会有下一个请求到达？

奇妙的是，这两个问题共享同一个答案。为下一个请求等待超过一分钟，与在这一分钟内观测到零个请求是完全相同的事件，因此 $P(\text{wait}>1)=P(N=0)=e^{-4}\approx0.018$，正是我们已算出的泊松概率。:numref:`fig_mdl-prob-poisson-timeline` 展示了两种分布如何描述同一事件流。

![一股平均每分钟到达四个请求的事件流，用两种方式观察。(a) 三分钟内的事件时刻：单位窗口分别包含 $N = 4$、$2$ 和 $5$ 个请求，而 $T_1$、$T_2$、$T_3$ 是前三个等待时间。(b) 一分钟内的请求数服从 Poisson$(4)$，因此静默一分钟的概率为 $e^{-4}\approx0.018$。(c) 等待超过 $t$ 分钟的概率为 $e^{-4t}$，在对数轴上是一条直线；等待超过一分钟与看到静默的一分钟是同一事件。](../img/mdl-prob-poisson-timeline.svg)
:label:`fig_mdl-prob-poisson-timeline`

完全相同的推理适用于任意时长 $t\ge0$。在速率为 $\lambda$ 的泊松过程中，从时刻 $0$ 到第一个事件的等待时间 $T$ 超过 $t$，当且仅当区间 $[0,t]$ 内没有事件。由于 $[0,t]$ 中的计数服从 $\mathrm{Poisson}(\lambda t)$，我们得到

$$
P(T>t) = P\bigl(N(t)=0\bigr) = e^{-\lambda t}, \qquad t\ge0 .
$$

因此累积分布函数为 $F(t)=1-e^{-\lambda t}$，对它求导便得到速率为 $\lambda>0$ 的*指数*分布的密度：

$$
p(t) = \lambda e^{-\lambda t}\quad (t\ge0),
\qquad
p(t) = 0\quad (t<0),
\qquad
F(t) = 1 - e^{-\lambda t},
\qquad T\sim\mathrm{Exp}(\lambda).
$$
:eqlabel:`eq_mdl-exponential_pdf`

换言之，密度度量的是空窗口概率衰减的速率。由于泊松过程在任何一次到达之后的未来时间片都是全新的独立试验，每个事件之后的等待时间具有相同的分布：相邻到达之间的间隔是相互独立的 $\mathrm{Exp}(\lambda)$ 随机变量。

**均值与方差。** 两次快速的分部积分即可得到各阶矩。利用 $\int_0^\infty u\,e^{-u}\,du=[-ue^{-u}]_0^\infty+\int_0^\infty e^{-u}\,du=1$ 与 $\int_0^\infty u^2e^{-u}\,du=[-u^2e^{-u}]_0^\infty+2\int_0^\infty u\,e^{-u}\,du=2$，作代换 $u=\lambda t$ 可得

$$
\mathbb{E}[T] = \int_0^\infty t\,\lambda e^{-\lambda t}\,dt = \frac1\lambda,
\qquad
\mathbb{E}[T^2] = \frac{2}{\lambda^2},
\qquad
\textrm{Var}(T) = \frac{2}{\lambda^2}-\frac1{\lambda^2} = \frac1{\lambda^2}.
$$

正如直觉所要求，到达率越高，等待越短。在每分钟四个请求下，平均等待为 $\tfrac14$ 分钟，即 15 秒。中位数 $m$ 满足 $F(m)=\tfrac12$，给出 $m=\log2/\lambda\approx10.4$ 秒：尽管均值为 15 秒，所有等待中有一半不到约 10 秒。由于密度在 $t=0$ 处达到峰值并在右侧拖着长尾，均值被拉得远高于中位数。

**无记忆性。** 假设你已经等了 $s$ 分钟仍未见到请求。你还需要至少再等 $t$ 分钟的概率是多少？

$$
P(T>s+t \mid T>s)
= \frac{P(T>s+t)}{P(T>s)}
= \frac{e^{-\lambda(s+t)}}{e^{-\lambda s}}
= e^{-\lambda t}
= P(T>t).
$$

已经花掉的等待时间对剩余等待毫无信息。在 $(0,\infty)$ 上的所有连续分布中，指数分布是唯一具有这一*无记忆*性质的分布，习题 :exref:`ex_mdl-distributions-memoryless-converse` 给出了证明。无记忆性也标出了该模型适用范围的边界。灯丝会随使用而磨损的灯泡，越老就越可能在接下来一小时内失效，因此其寿命不是指数分布。

**Gamma 分布。** 如果我们要问的是等到第 $k$ 个请求到达的时间 $T_k$ 呢？由于 $T_k$ 是 $k$ 个独立指数等待之和，期望的线性性与独立性立刻给出其均值 $k/\lambda$ 与方差 $k/\lambda^2$。它的密度也直接从泊松过程中掉落出来：第 $k$ 次到达发生在时刻 $t$ 之后，当且仅当 $[0,t]$ 中至多发生 $k-1$ 个事件，所以

$$
P(T_k>t) = P\bigl(N(t)\le k-1\bigr) = \sum_{j=0}^{k-1} e^{-\lambda t}\frac{(\lambda t)^j}{j!}.
$$

当我们对第 $j$ 项关于 $t$ 求导时，乘积法则产生 $-\lambda e^{-\lambda t}\frac{(\lambda t)^j}{j!}+\lambda e^{-\lambda t}\frac{(\lambda t)^{j-1}}{(j-1)!}$。注意第二项如何与前一顶的第一项相消。整个求和望远镜式地消去，只留下最后一项（$j=k-1$）的第一部分：

$$
p(t) = -\frac{d}{dt}P(T_k>t) = \frac{\lambda^k\,t^{k-1}e^{-\lambda t}}{(k-1)!},
\qquad t>0 .
$$

对 $k=1$，我们回到指数密度。要把这一族推广到非整数 $k$，我们用*Gamma 函数* $\Gamma(z)=\int_0^\infty u^{z-1}e^{-u}\,du$（$z>0$）替换 $(k-1)!$。分部积分表明 $\Gamma(z+1)=z\,\Gamma(z)$，而由于 $\Gamma(1)=1$，对每个非负整数 $n$ 都有 $\Gamma(n+1)=n!$。这就定义了形状为 $\alpha>0$、速率为 $\beta>0$ 的 *Gamma 分布*：

$$
p(t) = \frac{\beta^{\alpha}\,t^{\alpha-1}e^{-\beta t}}{\Gamma(\alpha)},
\qquad t>0,
\qquad T\sim\mathrm{Gamma}(\alpha,\beta).
$$
:eqlabel:`eq_mdl-gamma_pdf`

代换 $u=\beta t$ 把 $p(t)$ 的积分化为 $\Gamma(\alpha)/\Gamma(\alpha)=1$，同样的代换给出 $\mathbb{E}[T]=\Gamma(\alpha+1)/(\beta\,\Gamma(\alpha))=\alpha/\beta$ 与 $\textrm{Var}(T)=\alpha/\beta^2$。当 $\alpha=k$、$\beta=\lambda$ 时，这些与第 $k$ 个等待时间的各阶矩一致。对我们的 Web 服务器，第 4 个请求平均在 $1$ 分钟后到达，标准差为 $0.5$ 分钟，且 $P(T_4>1)=P(N(1)\le3)\approx0.43$：在 43% 的分钟里到达的请求少于四个，尽管平均值是四个。

**采样。** 回忆 :numref:`sec_mdl-random_variables` 中的结论：逆变换法通过计算 $X=F^{-1}(U)$，把均匀抽样 $U$ 转换为任何具有可逆累积分布函数 $F$ 的连续分布的样本。对指数分布，$F^{-1}(q)=-\log(1-q)/\lambda$，所以 $T=-\log(1-U)/\lambda$。尽管 $1-U$ 与 $U$ 同分布，实践中写 $1-U$ 很重要：随机数生成器返回值在 $[0,1)$ 内，其中 $U=0$ 可能出现，而 $-\log U$ 会溢出为无穷。

如果泊松过程与指数分布之间的联系是严密的，我们应当能够反向运行这一构造：生成独立的指数间隔，把它们累加成到达时刻，再恢复每分钟的泊松计数。让我们用速率为 $4$ 的 $60{,}000$ 个间隔来检验，并考察前 $10{,}000$ 分钟。

```{.python .input #distributions-exponential}
lam = 4.0                                       # requests per minute
gaps = -np.log(1 - rng.random(60000)) / lam     # inverse transform: Exp(lam)
times = np.cumsum(gaps)                         # event times, about 15,000 min
counts = np.bincount(times[times < 10000].astype(int), minlength=10000)
print(f'requests per minute: mean {counts.mean():.2f}, variance {counts.var(ddof=1):.2f}')
print(f'silent minutes {np.mean(counts == 0):.4f},   waits over 1 min '
      f'{np.mean(gaps > 1):.4f},   e^-4 = {math.exp(-4):.4f}')
print(f'mean wait {gaps.mean():.3f} min,   minutes with at most 3 requests '
      f'{np.mean(counts <= 3):.3f}')
```

模拟计数的均值与方差确实接近 $4$。静默分钟的占比与超过一分钟的等待占比都恰好在 $e^{-4}$ 附近，而至多三个请求的分钟占比与 Gamma 预测 $P(T_4>1)\approx0.43$ 相符。生成指数间隔复现了泊松计数。

### 均匀分布

本节中的每个采样器都从同一种原材料出发：一个从 $[0,1)$ 中均匀随机抽取的数。这一分布推广到任何有限区间，就是连续均匀分布。

区间 $[a,b]$（$a<b$）上的*均匀*分布 $U(a,b)$ 具有常数密度，由积分等于一的要求固定：

$$
p(x) = \begin{cases}\frac{1}{b-a} & x\in[a,b],\\ 0 & \text{otherwise.}\end{cases}
$$
:eqlabel:`eq_mdl-cont_uniform_pdf`

每个等长的子区间获得相同的概率，即其长度除以 $b-a$。两个矩都可直接积分得到。对于方差，把区间以其中点为中心更简洁，使它从 $-c$ 延伸到 $c$，其中 $c=\tfrac{b-a}2$：

$$
\mathbb{E}[X] = \int_a^b \frac{x}{b-a}\,dx = \frac{b^2-a^2}{2(b-a)} = \frac{a+b}{2},
\qquad
\textrm{Var}(X) = \int_{-c}^{c} \frac{y^2}{2c}\,dy = \frac{c^2}{3} = \frac{(b-a)^2}{12}.
$$

特别地，$U(0,1)$ 的均值为 $\tfrac12$，方差为 $\tfrac1{12}$，而 $U(-\sqrt3,\sqrt3)$ 的方差为 $(2\sqrt3)^2/12=1$。注意这个公式正是离散均匀分布的连续极限：$n$ 个等可能、间距为 $h$ 的点具有方差 $h^2(n^2-1)/12$，当这些点以 $nh=b-a$ 填满 $[a,b]$ 时，它收敛到 $(b-a)^2/12$。通过逆变换，$U(0,1)$ 可以被塑造成任何连续分布，正如我们刚才对指数分布所做的那样。从视觉上看，均匀分布的密度平坦、边缘生硬、完全没有尾部，因此与高斯分布毫无相似之处。这也使它成为理想的测试案例，让我们在下文观察中心极限定理如何把均匀分布之和变成钟形曲线。

### 高斯分布
:label:`subsec_mdl-gaussian-clt`

我们的相邻比能以高精度计算任何二项概率，但它没有告诉我们整个分布长什么样。它在峰值附近是否有简单的闭式表达式？奇妙的是，有，而且其中只出现硬币的均值与方差。这就把我们引向概率论与机器学习中最重要的分布。

**均值附近的相邻比之对数。** 令 $q=1-p$，并用计数到均值的距离 $x$ 来度量计数，于是 $k=np+x$。把它代入二项分布的相邻比，得到

$$
\frac{P(X=k+1)}{P(X=k)} = \frac{(n-k)\,p}{(k+1)\,q}
= \frac{(nq-x)\,p}{(np+x+1)\,q}
= \frac{1-x/(nq)}{1+(x+1)/(np)} .
$$

当 $x$ 与标准差 $\sqrt{npq}$ 同阶、且 $n$ 很大时，$x/(nq)$ 与 $(x+1)/(np)$ 都很小。取对数并应用线性近似 $\log(1+\epsilon)\approx\epsilon$，得到

$$
\log\frac{P(X=k+1)}{P(X=k)} \approx -\frac{x}{nq}-\frac{x+1}{np}
= -\frac{x}{npq}-\frac{1}{np},
$$

其中我们用 $\frac1{nq}+\frac1{np}=\frac{p+q}{npq}=\frac{1}{npq}$ 合并了分式。到首阶为止，从 $\log P(X=k)$ 到 $\log P(X=k+1)$ 的每一步都随离均值的距离 $x$ 线性变化，斜率为 $-1/(npq)$。什么样的函数具有线性变化的步长？抛物线。确实，抛物线 $-x^2/(2npq)$ 在 $x$ 增加 $1$ 时变化

$$
-\frac{(x+1)^2-x^2}{2npq} = -\frac{x}{npq}-\frac{1}{2npq}
$$

这与 $\log P$ 的步长只差一个微小常数 $(p-q)/(2npq)$；对公平硬币它完全消失，而一般情况下在峰值附近的 $\sqrt{npq}$ 步内只累积到 $O(1/\sqrt n)$。我们由此得出结论：

$$
\log P(X=np+x) \approx C-\frac{x^2}{2npq}
$$

对某个常数 $C$ 成立，适用于均值几个标准差内的每个计数 $k=np+x$，无论 $np$ 是否为整数（对我们的 13 次抛掷，$np=6.5$）。对两边取指数，我们看到二项分布在峰值附近呈钟形 $e^{C}e^{-x^2/(2npq)}$，以均值为中心，宽度由标准差 $\sqrt{npq}$ 决定。由于我们非正式地丢掉了高阶余项，这只是一份推导草图而非严格证明；严格版本是*棣莫弗–拉普拉斯定理*，即中心极限定理最早的形式。

**归一化常数。** 为了确定常数 $C$，我们利用概率总和为一这一事实。由于整数计数间距为 $1$，钟形在所有 $k$ 上的求和可由积分 $e^C\int_{-\infty}^\infty e^{-x^2/(2npq)}\,dx$ 很好地近似。因此一切都归结为计算 $I=\int_{-\infty}^\infty e^{-x^2/2}\,dx$。乍看之下这个积分毫无希望，因为 $e^{-x^2/2}$ 没有初等原函数。经典技巧是改算 $I^2$：作为平面上的二重积分，切换到极坐标 $x=r\cos\theta$、$y=r\sin\theta$，面积元为 $dx\,dy=r\,dr\,d\theta$，被积函数就变成初等的了：

$$
\begin{aligned}
I^2 &= \int_{-\infty}^{\infty}\!\int_{-\infty}^{\infty} e^{-(x^2+y^2)/2}\,dx\,dy
= \int_0^{2\pi}\!\!\int_0^\infty e^{-r^2/2}\,r\,dr\,d\theta \\
&= 2\pi\,\Bigl[-e^{-r^2/2}\Bigr]_0^\infty = 2\pi .
\end{aligned}
$$

因此 $I=\sqrt{2\pi}$。来自极坐标 Jacobian 的额外因子 $r$ 使 $r\,e^{-r^2/2}$ 拥有初等原函数 $-e^{-r^2/2}$，而 $e^{-x^2/2}$ 单独并不具备。再通过 $x=\sqrt{npq}\,u$ 作变量替换，得到 $\int_{-\infty}^\infty e^{-x^2/(2npq)}\,dx=\sqrt{2\pi npq}$，从而定出 $e^C=1/\sqrt{2\pi npq}$，留下

$$
P(X=np+x)\approx \frac{1}{\sqrt{2\pi npq}}\,e^{-x^2/(2npq)} .
$$

让我们在 13 次公平抛掷上检验它。这里 $npq=3.25$，$k=9$ 对应 $x=2.5$：钟形给出 $e^{-2.5^2/6.5}/\sqrt{2\pi\cdot3.25}\approx0.0846$，即便 $n$ 如此之小，也与精确值 $0.0873$ 惊人地接近。下文我们将度量随着 $n$ 增长，钟形近似多快变得锐利。

```{.python .input #mdl-distributions-gaussian-2}
for n in (13, 100, 1000):
    k = np.arange(n + 1)
    bell = np.exp(-(k - n / 2)**2 / (n / 2)) / np.sqrt(np.pi * n / 2)
    exact = binomial_pmf(n, 0.5, n)
    peak = n // 2
    print(f'n = {n:4d}: relative error at the peak {abs(bell[peak] / exact[peak] - 1):.2%}')
print(f'n = 13, k = 9: bell {np.exp(-2.5**2 / 6.5) / np.sqrt(np.pi * 6.5):.4f},'
      f' exact {binomial_pmf(13, 0.5, 13)[9]:.4f}')
```

在 $n=13$、$k=9$ 时，钟形只偏低约 3%，而它在峰值处的相对误差从 $n=13$ 的 $1.7\%$ 降到 $n=100$ 的 $0.25\%$，再到 $n=1000$ 的 $0.03\%$，大致按 $1/n$ 缩小。

**标准高斯分布。** 抛物线形的指数提示了一种自然的重新缩放。标准化计数 $Y^{(n)}=(X-np)/\sqrt{npq}$ 对每个 $n$ 都有均值 $0$ 与方差 $1$，其可能取值间距为 $1/\sqrt{npq}$。在这些单位下，我们的钟形近似写作 $P(X=k)\approx\phi(y)/\sqrt{npq}$，其中 $y=(k-np)/\sqrt{npq}$：即一个光滑密度 $\phi(y)$ 乘以网格间距，其中

$$
\phi(y) = \frac{1}{\sqrt{2\pi}}\,e^{-y^2/2}.
$$

这就是*标准高斯分布* $\mathcal N(0,1)$ 的密度，也是标准化二项分布的极限分布。它积分等于一，因为 $I=\sqrt{2\pi}$；由关于原点的对称性，其均值为 $0$。对于方差，取 $u=x$、$dv=x\,e^{-x^2/2}\,dx$ 分部积分可得

$$
\int_{-\infty}^{\infty} x^2\,\frac{e^{-x^2/2}}{\sqrt{2\pi}}\,dx
= \frac{1}{\sqrt{2\pi}}\Bigl(\bigl[-x\,e^{-x^2/2}\bigr]_{-\infty}^{\infty}
+ \int_{-\infty}^{\infty} e^{-x^2/2}\,dx\Bigr) = 0 + 1 = 1 .
$$

因此标准高斯分布的方差为 $1$。把 $Y$ 平移 $\mu$ 并以 $\sigma>0$ 缩放，得到 $X=\mu+\sigma Y$。由 :numref:`sec_mdl-joint-distributions` 的变量替换公式，其密度为 $\phi((x-\mu)/\sigma)/\sigma$，这就定义了一般的*高斯*（或正态）分布：

$$
p(x) = \frac{1}{\sqrt{2\pi\sigma^2}}\,\exp\!\Bigl(-\frac{(x-\mu)^2}{2\sigma^2}\Bigr),
\qquad X\sim\mathcal N(\mu,\sigma^2).
$$
:eqlabel:`eq_mdl-gaussian_pdf`

因为 $X=\mu+\sigma Y$，其均值为 $\mu$，方差为 $\sigma^2$：两个参数直接就是前两阶矩，其中 $\sigma$ 控制钟形的宽度。

**中心极限定理。** 回看我们的推导，最终形状中来自抛硬币的东西少得惊人，除了它们的均值与方差。事实上，一般定理不需要别的。设 $X_1,X_2,\dots$ 是独立同分布随机变量，均值为 $\mu$，方差有限且 $0<\sigma^2<\infty$，并令 $S_n=\sum_{i=1}^n X_i$。那么对每个实数 $y$，

$$
\lim_{n\to\infty} P\Bigl(\frac{S_n-n\mu}{\sigma\sqrt n}\le y\Bigr) = \Phi(y)
= \int_{-\infty}^{y}\phi(u)\,du .
$$
:eqlabel:`eq_mdl-clt`

用文字说，*任何*方差有限的分布的大量独立副本之和，标准化后都收敛到标准高斯分布。对伯努利求和项，这就是棣莫弗–拉普拉斯定理；一般证明见 :cite:`Wasserman.2013`。极限中只留下单个求和项的均值与方差，这正是为什么由许多微小独立效应构造的量——例如传感器或测量噪声——如此可靠地看起来像高斯分布。

**均匀分布之和。** 中心极限定理在亲眼观察时更加引人注目。让我们从 $U(0,1)$ 出发，它完全平坦、边缘尖锐、尾部为零；把 $n$ 个独立抽样相加，用均值 $n/2$ 与标准差 $\sqrt{n/12}$ 标准化，再把所得直方图与 $\phi$ 比较。

```{.python .input #mdl-distributions-gaussian-1}
ns, x = (1, 2, 8, 32), np.arange(-4, 4, 0.01)
curves = []
for n in ns:                                   # standardized sums of n uniforms
    s = (rng.random((100000, n)).sum(1) - n / 2) / np.sqrt(n / 12)
    hist, edges = np.histogram(s, bins=80, range=(-4, 4), density=True)
    curves.append(np.interp(x, (edges[:-1] + edges[1:]) / 2, hist))
curves.append(np.exp(-x**2 / 2) / np.sqrt(2 * np.pi))     # N(0, 1) density
d2l.plot(x, curves, xlabel='standardized sum', ylabel='density',
         legend=[f'n = {n}' for n in ns] + ['N(0, 1)'])
```

在 $n=1$ 时我们看到均匀分布的平坦高原，在 $n=2$ 时看到一个尖锐的三角形。到 $n=8$ 时，直方图已经紧密跟随高斯钟形；到 $n=32$ 时，在图的解析度下两条曲线已无法区分。

然而，有限方差假设不能丢弃。正如我们在 :numref:`sec_mdl-random_variables` 中看到的，柯西抽样的平均无论平均多少样本都绝不收敛，而 $n$ 个标准高斯分布的平均服从 $\mathcal N(0,1/n)$，紧密集中在零附近。

**高斯噪声与平方误差。** 当回归网络预测 $\hat y$ 并把观测标签建模为 $y\sim\mathcal N(\hat y,\sigma^2)$ 时，它赋予 $y$ 的负对数概率为 $-\log p(y)=(y-\hat y)^2/(2\sigma^2)+\tfrac12\log(2\pi\sigma^2)$。相差一个正常数缩放因子与一个可加常数，这就是平方误差损失（:numref:`subsec_normal_distribution_and_squared_loss`）。

### 拉普拉斯分布

由于平方误差按二次增长，残差 $10$ 受到的惩罚是残差 $1$ 的一百倍，少数离群点就能把拟合远远拉偏。只线性增长的损失——绝对误差——对应于尾部更重的噪声分布（:numref:`subsec_linreg-loss-menu`）。

为了构造它，取一个公平的随机符号 $S$，满足 $P(S=1)=P(S=-1)=\tfrac12$，再取一个独立的指数变量 $E$，均值为 $b>0$（速率 $1/b$），并令 $X=\mu+SE$。当 $S=1$ 时，$X$ 位于 $\mu$ 上方且 $X-\mu=E$，因此对 $x>\mu$，密度为 $\tfrac12\cdot\tfrac1b e^{-(x-\mu)/b}$。由对称性，把 $x-\mu$ 换成 $|x-\mu|$，同一表达式在 $\mu$ 下方也成立。这就给出*拉普拉斯*分布：

$$
p(x) = \frac{1}{2b}\,e^{-|x-\mu|/b},
\qquad X\sim\mathrm{Laplace}(\mu,b).
$$
:eqlabel:`eq_mdl-laplace_pdf`

分布的每一半都携带一个指数分布一半的质量。密度关于 $\mu$ 对称，在 $\mu$ 处形成尖峰，并在两侧指数衰减。

**均值与方差。** 两个矩都立即由 $X=\mu+SE$ 得到。由独立性，$\mathbb{E}[SE]=\mathbb{E}[S]\,\mathbb{E}[E]=0$，所以 $\mathbb{E}[X]=\mu$。又因为始终有 $S^2=1$，方差就简单地是指数分布的二阶矩，即 $2/\lambda^2$，其中 $\lambda=1/b$：

$$
\textrm{Var}(X) = \mathbb{E}\bigl[S^2E^2\bigr] = \mathbb{E}[E^2] = 2b^2 .
$$

**拉普拉斯噪声与绝对误差。** 如果回归网络把标签建模为 $y\sim\mathrm{Laplace}(\hat y,b)$，其负对数概率为 $-\log p(y)=|y-\hat y|/b+\log 2b$，相差缩放与一个常数就是绝对误差。作为模型权重上的先验，拉普拉斯密度产生 LASSO :cite:`Tibshirani.1996` 的 $\ell_1$ 惩罚 $\|\mathbf w\|_1$。此外，当把位置参数 $\mu$ 拟合到数据 $x_1,\dots,x_m$ 时，最大化拉普拉斯概率等价于最小化 $\sum_i|x_i-\mu|$，其解在样本中位数处取得。单个被污染的点可以把样本均值拖到任意远处，但至多把中位数移动一个名次。

**尾部。** :numref:`fig_mdl-prob-continuous-pdfs` 比较了缩放到相同方差的均匀、高斯与拉普拉斯密度。在匹配方差 $\sigma^2=2b^2$ 下，拉普拉斯变量落在距中心超过三个标准差处的概率为 $P(|X-\mu|>3\sigma)=e^{-3\sigma/b}=e^{-3\sqrt2}\approx0.014$，而高斯分布为 $0.0027$：大约五倍的尾部质量。

![三个单位方差的密度：$[-\sqrt{3},\sqrt{3}]$ 上的均匀分布、标准高斯分布，以及 $b=1/\sqrt{2}$ 的拉普拉斯分布。(a) 线性尺度上的密度。(b) 对数尺度上的相同密度，其中高斯分布是抛物线，拉普拉斯分布形成两条直线，均匀分布是终止于 $\pm\sqrt{3}$ 的平坦高原。超过三个标准差后，拉普拉斯分布的尾部概率约为高斯分布的五倍。](../img/mdl-prob-continuous-pdfs.svg)
:label:`fig_mdl-prob-continuous-pdfs`

让我们通过从其构造中采样拉普拉斯分布（随机符号乘以指数变量）并统计抽样超过三个标准差的频率，来直接验证这一尾部比较。

```{.python .input #distributions-laplace}
b, m = 1.0, 200000
lap = rng.choice([-1.0, 1.0], m) * rng.exponential(b, m)   # S * E
sigma = math.sqrt(2) * b                                    # matched sd
gau = rng.normal(0.0, sigma, m)
print(f'sample variances: Laplace {lap.var(ddof=1):.2f}, '
      f'Gaussian {gau.var(ddof=1):.2f}   (2b^2 = 2)')
print(f'P(|X| > 3 sd): Laplace {np.mean(np.abs(lap) > 3 * sigma):.4f}, '
      f'Gaussian {np.mean(np.abs(gau) > 3 * sigma):.4f}')
```

两个样本方差都落在 $2$ 附近，而超过三个标准差的尾部比例分别约为 $0.014$ 与 $0.003$。

## 多元高斯分布

在深度学习中，随机量很少是标量：图像噪声、生成模型中的隐表示，以及一批输入上的预测，都是坐标彼此作用的向量。多元高斯分布是相关向量上唯一一个在几乎所有我们关心的运算下仍保持解析可处理的分布。作为贯穿全节的示例，考虑一对坐标，各自方差为 $2$、协方差为 $1$：

$$
\boldsymbol\Sigma = \begin{pmatrix}2&1\\1&2\end{pmatrix}.
$$

### 等高线与特征向量
:label:`subsec_mdl-mvn-contours`

$\mathbb R^d$ 上的*多元高斯分布* $\mathcal N(\boldsymbol\mu,\boldsymbol\Sigma)$ 由均值向量 $\boldsymbol\mu$ 与对称正定协方差矩阵 $\boldsymbol\Sigma$ 参数化。其密度为

$$
p(\mathbf x) = \frac{1}{(2\pi)^{d/2}|\boldsymbol\Sigma|^{1/2}}
\exp\!\Bigl(-\tfrac12(\mathbf x-\boldsymbol\mu)^\top\boldsymbol\Sigma^{-1}(\mathbf x-\boldsymbol\mu)\Bigr),
$$
:eqlabel:`eq_mdl-mvn_pdf`

其中 $|\boldsymbol\Sigma|$ 表示 $\boldsymbol\Sigma$ 的行列式。当 $d=1$ 时，它退化为 :eqref:`eq_mdl-gaussian_pdf`。因为 $\mathbf x$ 仅通过指数中的二次型进入密度，所以密度在二次型取常值的水平集上是常数。这些等高线具有什么几何形状？

**手工分析贯穿示例。** 取 $\boldsymbol\mu=\mathbf 0$，把坐标轴旋转 $45^\circ$ 到和坐标与差坐标 $u=(x_1+x_2)/\sqrt2$ 与 $w=(x_1-x_2)/\sqrt2$。它们的方差与协方差直接由 $\boldsymbol\Sigma$ 的元素得到：

$$
\textrm{Var}(u) = \frac{2+2+2\cdot1}{2} = 3,
\qquad
\textrm{Var}(w) = \frac{2+2-2\cdot1}{2} = 1,
\qquad
\textrm{Cov}(u,w) = \frac{2-2}{2} = 0 .
$$

在这些旋转后的坐标中，协方差矩阵是对角的。新坐标轴恰好是 $\boldsymbol\Sigma$ 的特征向量 $\mathbf v_1=(1,1)/\sqrt2$ 与 $\mathbf v_2=(1,-1)/\sqrt2$，特征值为 $\gamma_1=3$ 与 $\gamma_2=1$（确实，$\boldsymbol\Sigma\mathbf v_1=(3,3)/\sqrt2=3\mathbf v_1$）。

**一般情形。** 由谱定理，每个对称矩阵都有特征向量的正交归一基，$\boldsymbol\Sigma=\mathbf V\operatorname{diag}(\gamma_1,\dots,\gamma_d)\mathbf V^\top$，其中 $\mathbf V^\top\mathbf V=\mathbf I$；正定性保证每个特征值满足 $\gamma_i>0$。转到特征坐标 $\mathbf u=\mathbf V^\top(\mathbf x-\boldsymbol\mu)$，二次型变成一个简单的加权平方和：

$$
(\mathbf x-\boldsymbol\mu)^\top\boldsymbol\Sigma^{-1}(\mathbf x-\boldsymbol\mu)
= \mathbf u^\top\operatorname{diag}(\gamma_1^{-1},\dots,\gamma_d^{-1})\,\mathbf u
= \sum_{i=1}^d \frac{u_i^2}{\gamma_i}.
$$

使该和等于 $r^2$ 的水平集是一个与特征向量 $\mathbf v_i$ 对齐的椭球，半轴长度为 $r\sqrt{\gamma_i}$。因此任何多元高斯分布的等高线都是椭球，其主轴是 $\boldsymbol\Sigma$ 的特征向量，按标准差 $\sqrt{\gamma_i}$ 成比例拉伸。对我们的贯穿示例，它们是倾斜 $45^\circ$、轴比为 $\sqrt3:1$ 的椭圆（:numref:`fig_mdl-prob-mvn-contours`，左）。由于 $|\boldsymbol\Sigma|=\prod_i\gamma_i$，密度在 $\mathbf u$ 中也分解为 $d$ 个一维高斯分布之积：沿特征向量方向，坐标相互独立，方差为 $\gamma_i$。在特殊情形 $\boldsymbol\Sigma=\sigma^2\mathbf I$ 下，等高线是球面，原始坐标已经独立。

![协方差为 $\boldsymbol{\Sigma}$（行为 $(2, 1)$ 与 $(1, 2)$）的贯穿双变量高斯分布。(a) 400 个样本，以及指数中二次型分别等于 $1$、$4$、$9$ 的三条密度等高线。椭圆的轴沿 $\boldsymbol{\Sigma}$ 的特征向量，半长与 $\sqrt{\gamma_1} = \sqrt{3}$ 和 $\sqrt{\gamma_2} = 1$ 成正比；箭头 $\mathbf{v}_1$ 与 $\mathbf{v}_2$ 抵达中间那条等高线。(b) 观测到 $x_2 = 2$ 会沿虚线切过密度，得到 $x_1$ 的条件密度 $\mathcal{N}(1, \frac{3}{2})$。在所有切片上，条件均值都落在 $x_1 = x_2/2$ 上，条件方差固定为 $3/2$。](../img/mdl-prob-mvn-contours.svg)
:label:`fig_mdl-prob-mvn-contours`

有一点值得及早提醒。在高维中，我们关于钟形集中在均值附近的低维直觉可能造成误导：$\mathbb R^d$ 中的标准高斯向量几乎总是具有接近 $\sqrt d$ 的范数，而两个独立抽样几乎正交。我们在 :numref:`sec_mdl-concentration-generalization` 中证明这两个事实。

### 线性映射与采样
:label:`subsec_mdl-mvn-linear-maps`

实践中，我们经常通过混合坐标或投影到子空间，从已有的高斯向量构造新的高斯向量。两者都是线性映射，而高斯分布如此便利的一个关键原因是线性映射保持高斯性。我们先对可逆方阵证明这一点，这正是采样所需要的；矩形投影将留到下一小节，在证明高斯向量的任何子向量仍是高斯向量之后。

**命题（可逆线性映射）。** 设 $\mathbb R^d$ 中 $\mathbf x\sim\mathcal N(\boldsymbol\mu,\boldsymbol\Sigma)$，$\mathbf A$ 为可逆 $d\times d$ 矩阵，$\mathbf b\in\mathbb R^d$。则

$$
\mathbf A\mathbf x+\mathbf b\sim\mathcal N\bigl(\mathbf A\boldsymbol\mu+\mathbf b,\;\mathbf A\boldsymbol\Sigma\mathbf A^\top\bigr).
$$

**证明。** 由期望的线性性，所述的均值与协方差对任何二阶矩有限的分布都成立：$\mathbb{E}[(\mathbf A\mathbf x-\mathbf A\boldsymbol\mu)(\mathbf A\mathbf x-\mathbf A\boldsymbol\mu)^\top]$ 等于 $\mathbf A\,\mathbb{E}[(\mathbf x-\boldsymbol\mu)(\mathbf x-\boldsymbol\mu)^\top]\,\mathbf A^\top =\mathbf A\boldsymbol\Sigma\mathbf A^\top$。只需再检验变换后的密度是高斯密度。由 :numref:`sec_mdl-joint-distributions` 的变量替换公式，$\mathbf y=\mathbf A\mathbf x+\mathbf b$ 的密度为 $p_{\mathbf y}(\mathbf y)=p_{\mathbf x}(\mathbf A^{-1}(\mathbf y-\mathbf b))/|\det\mathbf A|$。令 $\mathbf c=\mathbf y-\mathbf A\boldsymbol\mu-\mathbf b$，指数可改写为 $-\tfrac12\mathbf c^\top\mathbf A^{-\top}\boldsymbol\Sigma^{-1}\mathbf A^{-1}\mathbf c =-\tfrac12\mathbf c^\top(\mathbf A\boldsymbol\Sigma\mathbf A^\top)^{-1}\mathbf c$，而归一化因子满足 $|\det\mathbf A|\,|\boldsymbol\Sigma|^{1/2}=|\mathbf A\boldsymbol\Sigma\mathbf A^\top|^{1/2}$。因此 $p_{\mathbf y}$ 就是具有所述均值与协方差的高斯密度。$\blacksquare$

这里的可逆性是必要的。若 $\mathbf A=\left(\begin{smallmatrix}1&1\\1&1\end{smallmatrix}\right)$，两个输出坐标总是相同，$\mathbf A\boldsymbol\Sigma\mathbf A^\top=\left(\begin{smallmatrix}6&6\\6&6\end{smallmatrix}\right)$ 是奇异的。所得的随机向量完全位于直线 $y_1=y_2$ 上，在平面中没有二维密度。

**通过矩阵因子采样。** 当我们的随机数生成器只产生独立标准正态变量时，如何从 $\mathcal N(\boldsymbol\mu,\boldsymbol\Sigma)$ 抽样？把 $d$ 个独立抽样堆叠成 $\mathbf z\sim\mathcal N(\mathbf 0,\mathbf I_d)$，其联合密度是 $d$ 个 $\phi$ 之积。对任何满足 $\mathbf L\mathbf L^\top=\boldsymbol\Sigma$ 的方阵 $\mathbf L$，$\mathbf L$ 必然可逆（因为 $\boldsymbol\Sigma$ 正定），而我们的命题保证 $\mathbf x=\boldsymbol\mu+\mathbf L\mathbf z$ 是高斯的，均值为 $\boldsymbol\mu$，协方差为 $\mathbf L\,\mathbf I\,\mathbf L^\top=\boldsymbol\Sigma$。

简而言之，乘以一个矩阵因子把独立噪声变成相关噪声。由于对固定的抽样 $\mathbf z$，$\mathbf x$ 是 $\boldsymbol\mu$ 与 $\mathbf L$ 的光滑可微函数，这一构造正是让变分自编码器能够通过随机层反向传播的*重参数化技巧*（:numref:`subsec_mdl-stochastic-gradient-estimators`）。计算最快的因子是 *Cholesky 因子*：每个对称正定矩阵都有唯一分解 $\boldsymbol\Sigma=\mathbf L\mathbf L^\top$，其中 $\mathbf L$ 是对角元为正的下三角矩阵。对我们的贯穿示例，把 $\mathbf L\mathbf L^\top$ 的元素与 $\boldsymbol\Sigma$ 逐一匹配，得到 $L_{11}=\sqrt2$，然后 $L_{21}=\Sigma_{21}/L_{11}=1/\sqrt2$，最后 $L_{22}=\sqrt{\Sigma_{22}-L_{21}^2}=\sqrt{3/2}$；确实，$L_{21}^2+L_{22}^2=\tfrac12+\tfrac32=2$。

任何其他平方根因子同样有效，例如特征因子 $\mathbf V\operatorname{diag}(\sqrt{\gamma_1},\dots,\sqrt{\gamma_d})$。如习题 :exref:`ex_mdl-distributions-two-factors` 所示，同一 $\boldsymbol\Sigma$ 的任意两个因子只相差一个正交矩阵。实践中各库的采样器有所不同：许多使用 Cholesky 因子，而 NumPy 的 `multivariate_normal` 默认使用由奇异值分解得到的因子。

与其调用库采样器，不如直接实现 Cholesky 配方，以便看清机制如何运转，并验证样本协方差及其特征值。

```{.python .input #distributions-mvn}
Sigma = np.array([[2.0, 1.0], [1.0, 2.0]])
L = np.linalg.cholesky(Sigma)                   # Sigma = L L^T
x = rng.standard_normal((400000, 2)) @ L.T      # each row is x = L z
C = np.cov(x.T)
print('L =', L.round(3).tolist())
print('sample covariance =', C.round(2).tolist())
print('its eigenvalues   =', np.linalg.eigvalsh(C).round(2))
```

Cholesky 因子与我们的手工计算相符，经验协方差与 $\boldsymbol\Sigma$ 的偏差约在 $0.01$ 以内，其特征值接近 $1$ 和 $3$。

### 条件化
:label:`subsec_mdl-mvn-conditioning`

我们经常观测到高斯向量的某些坐标，并希望推断其余坐标。在贯穿示例中，如果观测到 $x_2=2$，我们应当期望 $x_1$ 落在何处？把向量分成两块 $\mathbf x=(\mathbf x_1,\mathbf x_2)$，并相应地分块其均值与协方差：

$$
\boldsymbol\mu = \begin{pmatrix}\boldsymbol\mu_1\\\boldsymbol\mu_2\end{pmatrix},
\qquad
\boldsymbol\Sigma = \begin{pmatrix}\boldsymbol\Sigma_{11} & \boldsymbol\Sigma_{12}\\
\boldsymbol\Sigma_{21} & \boldsymbol\Sigma_{22}\end{pmatrix}.
$$

高斯条件化背后的技巧既几何又干净：从 $\mathbf x_1$ 中减去基于 $\mathbf x_2$ 对 $\mathbf x_1$ 的线性预测。剩下的残差关于 $\mathbf x_2$ 不携带任何信息。

**命题（残差与边缘分布）。** 令 $\mathbf B=\boldsymbol\Sigma_{12}\boldsymbol\Sigma_{22}^{-1}$。则残差 $\mathbf r=\mathbf x_1-\mathbf B\mathbf x_2$ 与 $\mathbf x_2$ 独立，且第二块的边缘分布为 $\mathbf x_2\sim\mathcal N(\boldsymbol\mu_2,\boldsymbol\Sigma_{22})$。

**证明。** 由于 $\boldsymbol\Sigma_{22}$ 是正定矩阵的主对角块，它正定因而可逆。按构造，残差与 $\mathbf x_2$ 不相关：$\textrm{Cov}(\mathbf r,\mathbf x_2)=\boldsymbol\Sigma_{12}-\mathbf B\boldsymbol\Sigma_{22}=\mathbf 0$。线性映射 $\mathbf x\mapsto(\mathbf r,\mathbf x_2)$ 对应方阵块矩阵 $\left(\begin{smallmatrix}\mathbf I&-\mathbf B\\\mathbf 0&\mathbf I\end{smallmatrix}\right)$，其行列式为 $1$，因此由我们关于可逆线性映射的命题，$(\mathbf r,\mathbf x_2)$ 联合高斯。由于它的非对角协方差块消失（$\textrm{Cov}(\mathbf r,\mathbf x_2)=\mathbf 0$），其协方差矩阵为块对角。于是逆协方差也是块对角，指数中的二次型干净地拆成 $\mathbf r$ 的函数加上 $\mathbf x_2$ 的函数，而行列式分解为两个块行列式之积。因此联合密度分解为 $\mathbf r$ 的高斯密度乘以 $\mathbf x_2$ 的高斯密度：两块相互独立，且 $\mathbf x_2$ 的均值为 $\boldsymbol\mu_2$，协方差为 $\boldsymbol\Sigma_{22}$。$\blacksquare$

整个证明的关键在于选择 $\mathbf B$ 使残差与 $\mathbf x_2$ 不相关。作为额外收获，第二个结论证明了高斯向量的任何边缘子向量本身也是高斯的（对第一块，只需交换块次序，这也是一个可逆线性映射）。这立刻解决了我们此前推迟的矩形线性映射问题。

**推论（宽矩阵）。** 若 $\mathbf A$ 是行满秩 $m\le d$ 的 $m\times d$ 矩阵，且 $\mathbf b\in\mathbb R^m$，则 $\mathbf A\mathbf x+\mathbf b\sim\mathcal N(\mathbf A\boldsymbol\mu+\mathbf b,\mathbf A\boldsymbol\Sigma\mathbf A^\top)$。确实，我们可以给 $\mathbf A$ 增加 $d-m$ 行，构成可逆的 $d\times d$ 矩阵；它对 $\mathbf x$ 的像为高斯，而 $\mathbf A\mathbf x+\mathbf b$ 只是该像的第一块。

对 $\mathbf x_2$ 条件化现在轻而易举。因为 $\mathbf x_1=\mathbf r+\mathbf B\mathbf x_2$ 且 $\mathbf r$ 与 $\mathbf x_2$ 独立，固定 $\mathbf x_2$ 只是把高斯变量 $\mathbf r$ 平移已知向量 $\mathbf B\mathbf x_2$。残差的均值为 $\boldsymbol\mu_1-\mathbf B\boldsymbol\mu_2$，协方差为 $\boldsymbol\Sigma_{11}-\mathbf B\boldsymbol\Sigma_{21}-\boldsymbol\Sigma_{12}\mathbf B^\top+\mathbf B\boldsymbol\Sigma_{22}\mathbf B^\top$，它等于 $\boldsymbol\Sigma_{11}-\boldsymbol\Sigma_{12}\boldsymbol\Sigma_{22}^{-1}\boldsymbol\Sigma_{21}$，所以 $\mathbf x_1\mid\mathbf x_2$ 是高斯的，参数为

$$
\begin{aligned}
\boldsymbol\mu_{1\mid 2} &= \boldsymbol\mu_1 + \boldsymbol\Sigma_{12}\boldsymbol\Sigma_{22}^{-1}(\mathbf x_2-\boldsymbol\mu_2), \\
\boldsymbol\Sigma_{1\mid 2} &= \boldsymbol\Sigma_{11} - \boldsymbol\Sigma_{12}\boldsymbol\Sigma_{22}^{-1}\boldsymbol\Sigma_{21}.
\end{aligned}
$$
:eqlabel:`eq_mdl-mvn_conditional`

:eqref:`eq_mdl-mvn_conditional` 有两个特征很突出：条件均值是观测块 $\mathbf x_2$ 的仿射函数，而条件协方差完全不依赖观测值。在我们的贯穿示例中，$\mathbf B=\tfrac12$，所以观测到 $x_2=2$ 给出条件均值 $\tfrac12\cdot2=1$ 与条件方差 $2-1\cdot\tfrac12\cdot1=\tfrac32$。于是 $x_1\mid x_2=2\sim\mathcal N(1,\tfrac32)$，与 :numref:`fig_mdl-prob-mvn-contours`（右）中 $x_2=2$ 处的水平切片一致。

注意 $\mathbf B$ 正是从 $\mathbf x_2$ 预测 $\mathbf x_1$ 的线性回归矩阵：它是 $\mathbf x_2$ 的某个倍数，减去它之后相关性为零。在多元高斯分布中，条件期望*就是*直接从协方差矩阵读出的线性回归。同时，条件协方差在线性代数中称为 $\boldsymbol\Sigma_{22}$ 的 *Schur 补*（:numref:`subsec_mdl-block-matrices`），它永远不超过 $\boldsymbol\Sigma_{11}$，因为被减去的项 $\boldsymbol\Sigma_{12}\boldsymbol\Sigma_{22}^{-1}\boldsymbol\Sigma_{21}$ 是半正定的。观测 $x_2$ 把我们关于 $x_1$ 的不确定性从方差 $2$ 缩小到 $\tfrac32$。当 $\mathbf x_2$ 表示未知函数的观测值、$\mathbf x_1$ 表示其在新测试输入处的值时，这个公式就成为高斯过程回归（:numref:`chap_gp`）。

细心的读者可能会反对：协方差为零一般并不蕴含独立。确实如此，而我们的证明依赖了更强的东西：$(\mathbf r,\mathbf x_2)$ *联合*高斯。没有联合高斯性，结论就会失效。例如，令 $Z\sim\mathcal N(0,1)$，$S$ 为独立的公平随机符号。则 $SZ$ 的边缘分布也是 $\mathcal N(0,1)$，并满足 $\textrm{Cov}(SZ,Z)=\mathbb{E}[S]\,\mathbb{E}[Z^2]=0$，然而 $|SZ|=|Z|$，所以这两个变量强烈相关。

我们也可以直接在 Cholesky 样本上检验高斯条件化，而不用任何矩阵公式：只需保留 $x_2$ 落在 $2$ 的 $0.05$ 范围内的样本，考察其 $x_1$ 值的分布，并检查残差 $r=x_1-\tfrac12x_2$。

```{.python .input #mdl-distributions-conditioning}
r = x[:, 0] - 0.5 * x[:, 1]                     # residual x1 - B x2, B = 1/2
print(f'Cov(r, x2) = {np.cov(r, x[:, 1])[0, 1]:.3f},  Var(r) = {r.var(ddof=1):.3f}')
near = x[np.abs(x[:, 1] - 2) < 0.05, 0]         # x1 of samples with x2 near 2
print(f'{near.size} samples with x2 near 2: mean of x1 {near.mean():.2f}, '
      f'variance {near.var(ddof=1):.2f}')
```

正如预测，残差与 $x_2$ 的协方差接近 $0$，方差接近 $\tfrac32$。大约四千个样本落在切片内，其 $x_1$ 值的均值接近 $1$、方差接近 $\tfrac32$，与 $\mathcal N(1,\tfrac32)$ 相符。

还有两个自然的问题悬而未决。第一，我们遇到的几乎所有分布都共享同一个代数模板，:numref:`sec_mdl-exponential-family` 利用它来统一它们的损失、梯度与共轭更新。第二，我们开篇对 $715/8192$ 的计算假设硬币是公平的；从 13 次抛掷推断未知偏置并量化我们对其的不确定性，是 :numref:`sec_mdl-statistics` 的主题。

## 小结

下表按出现顺序汇总了本节介绍的分布。在类别分布与多项分布两行中，每次抽样都表示为独热向量，这与交叉熵损失编码类别标签的方式一致。

| 分布 | pmf 或 pdf | 均值 | 方差 | 模型假设 |
|:----------|:------------|:----|:-------|:------------|
| $\mathrm{Bernoulli}(p)$ | $p^x(1-p)^{1-x}$ | $p$ | $p(1-p)$ | 单次是/否结果 |
| $\mathrm{Binomial}(n,p)$ | $\binom nk p^k(1-p)^{n-k}$ | $np$ | $np(1-p)$ | $n$ 固定，独立试验，同一个 $p$ |
| $\mathrm{Poisson}(\lambda)$ | $\lambda^k e^{-\lambda}/k!$ | $\lambda$ | $\lambda$ | 大量稀有独立机会；均值等于方差 |
| $\mathrm{Categorical}(\mathbf p)$ | $p_k$ | $\mathbf p$ | $\operatorname{diag}(\mathbf p)-\mathbf p\mathbf p^\top$ | $K$ 个结果之一 |
| $\mathrm{Multinomial}(n,\mathbf p)$ | :eqref:`eq_mdl-multinomial_pmf` | $n\mathbf p$ | $n\bigl(\operatorname{diag}(\mathbf p)-\mathbf p\mathbf p^\top\bigr)$ | $n$ 固定，独立抽样 |
| $\mathrm{Unif}\{1,\dots,n\}$ | $1/n$ | $(n+1)/2$ | $(n^2-1)/12$ | 等可能取值 |
| $\mathrm{Exp}(\lambda)$ | $\lambda e^{-\lambda t}$, $t\ge0$ | $1/\lambda$ | $1/\lambda^2$ | 事件率恒定（无老化） |
| $\mathrm{Gamma}(\alpha,\beta)$ | $\beta^\alpha t^{\alpha-1}e^{-\beta t}/\Gamma(\alpha)$ | $\alpha/\beta$ | $\alpha/\beta^2$ | 第 $\alpha$ 个事件的时刻（$\alpha$ 为整数） |
| $U(a,b)$ | $[a,b]$ 上的 $1/(b-a)$ | $(a+b)/2$ | $(b-a)^2/12$ | 等长区间等可能 |
| $\mathcal N(\mu,\sigma^2)$ | $\frac{1}{\sqrt{2\pi\sigma^2}}e^{-(x-\mu)^2/(2\sigma^2)}$ | $\mu$ | $\sigma^2$ | 大量有限方差的小独立效应之和 |
| $\mathrm{Laplace}(\mu,b)$ | $\frac{1}{2b}e^{-\lvert x-\mu\rvert/b}$ | $\mu$ | $2b^2$ | 对称、指数尾 |
| $\mathcal N(\boldsymbol\mu,\boldsymbol\Sigma)$ | :eqref:`eq_mdl-mvn_pdf` | $\boldsymbol\mu$ | $\boldsymbol\Sigma$ | 坐标联合高斯 |

本章别处还出现了其他几个重要分布：:numref:`sec_mdl-random_variables` 中的柯西分布、:numref:`sec_mdl-joint-distributions` 中的对数正态分布、:numref:`sec_mdl-exponential-family` 中的 Beta 分布与 Dirichlet 分布，以及习题 :exref:`ex_mdl-distributions-gamma-poisson-mixture`、:exref:`ex_mdl-distributions-memoryless-converse` 与 :exref:`ex_mdl-distributions-student-t` 中的负二项分布、几何分布与 Student-$t$ 分布。

一个紧凑的分布族为大多数机器学习系统的标签与噪声建模，而每种分布的负对数概率都产生一个标准训练损失。它们全都通过求和、极限、等待时间、随机符号或相关向量，从一次抛硬币生长出来。这些构造只需几行就给我们每种分布的均值、方差与采样算法。中心极限定理解释了为什么只要许多有限方差的小独立效应相加，高斯分布就会出现。最后，多元高斯分布在线性变换与条件化下保持封闭，其中把一个块对另一个块条件化直接归结为线性回归。

## 习题

1. **Gamma--泊松混合。** 让泊松速率本身随机，$\lambda\sim\mathrm{Gamma}(\alpha,\beta)$，密度为 :eqref:`eq_mdl-gamma_pdf`，并令 $X\mid\lambda\sim\mathrm{Poisson}(\lambda)$。
    1. 利用全期望公式 $\mathbb{E}[X]=\mathbb{E}\bigl[\mathbb{E}[X\mid\lambda]\bigr]$ 与全方差公式

       $$
       \textrm{Var}(X)=\mathbb{E}\bigl[\textrm{Var}(X\mid\lambda)\bigr]+\textrm{Var}\bigl(\mathbb{E}[X\mid\lambda]\bigr)
       $$

       计算 $\mathbb{E}[X]$ 与 $\textrm{Var}(X)$。把方差写成均值 $m=\alpha/\beta$ 与形状 $\alpha$ 的表达式。在 $\alpha$ 与 $\beta$ 的哪个极限下泊松分布会重新出现？
    1. 借助 Gamma 归一化常数对 $\lambda$ 积分，证明 $X$ 具有*负二项* pmf

       $$P(X=k)=\frac{\Gamma(k+\alpha)}{k!\,\Gamma(\alpha)}\Bigl(\frac{\beta}{1+\beta}\Bigr)^{\alpha}\Bigl(\frac{1}{1+\beta}\Bigr)^{k},\qquad k=0,1,2,\dots,$$

    1. 一个计数数据集的样本均值为 $2$，样本方差为 $6$。选择 $\alpha$ 与 $\beta$ 使模型同时匹配两者。结果得到哪个有名字的分布？
   :exlabel:`ex_mdl-distributions-gamma-poisson-mixture`

1. **无记忆性的逆命题。** ● 指数分布具有无记忆性。本题证明其逆命题。
    1. 设 $X>0$ 为连续随机变量，其生存函数 $G(t)=P(X>t)$ 对所有 $s,t\ge0$ 满足 $G(s+t)=G(s)\,G(t)$。证明对某个 $\lambda>0$ 有 $G(t)=e^{-\lambda t}$。从 $G(1)$ 出发，把公式推广到有理数 $t$，然后利用 $G$ 非增。为什么 $G(1)$ 既不能为 $0$ 也不能为 $1$？
    1. 设 $X$ 取值于 $\{1,2,\dots\}$，并对所有整数 $s,t\ge0$ 满足 $P(X>s+t\mid X>s)=P(X>t)$。证明 $X$ 是几何分布，即对某个 $p\in(0,1]$ 有 $P(X>t)=(1-p)^t$。
   :exlabel:`ex_mdl-distributions-memoryless-converse`

1. [extended] **词频的突发性。** ●● :citet:`Church.Gale.1995` 发现，文本中的词频在不同文档间的变化超过泊松模型所允许的范围，而负二项等泊松混合分布能更好地拟合它们。在 *The Time Machine*（:numref:`sec_text-sequence`）上小规模复现这一发现。用 `d2l.download(d2l.DATA_URL + 'timemachine.txt')` 下载文本，像 `d2l.TimeMachine._preprocess` 那样只保留字母，把它切成单词，并把单词序列切成连续的、长度为 $L=500$ 个单词的块，它们扮演文档的角色。
    1. 对 "the"、"and"、"of"、"time"、"traveller"、"weena" 与 "morlocks" 中的每个词，统计它在每个块中出现的次数，并计算计数的样本方差与样本均值之比。泊松模型预测的比值是多少？哪些词偏离它最多？
    1. 用最大似然为每个词的计数拟合泊松模型与负二项模型（习题 :exref:`ex_mdl-distributions-gamma-poisson-mixture`b），并比较最大化后的对数似然。用均值 $m$ 与形状 $\alpha$ 参数化负二项分布。最大似然 $m$ 就是样本均值，因此只有 $\alpha$ 需要一维搜索，例如在对数网格上。
    1. 对每个词，比较不含该词的块的实证占比，以及实证*适应度* $P(X\ge2\mid X\ge1)$，与两个拟合模型的预测。适应度度量了什么？为什么泊松模型会低估 "traveller" 这类名字的适应度？
    1. 对块长度 $L\in\{100,250,500,2000\}$ 重复 (a)。假设一个词在块中的速率是 $L$ 乘以从形状固定的 Gamma 分布中抽取的每词速率。用习题 :exref:`ex_mdl-distributions-gamma-poisson-mixture`a 预测方差均值比如何随 $L$ 增长，并把预测与你的测量结果比较。
   :exlabel:`ex_mdl-distributions-word-burstiness`

1. **作为 Gamma 尺度混合的 Student-$t$ 分布。** ● 若一个高斯分布的精度（方差的倒数）本身随机，它的尾部会比任何高斯分布都重。结果就是 Student's $t$ 分布，:numref:`sec_mdl-statistics` 用它来处理小样本的均值。令 $\tau\sim\mathrm{Gamma}(\nu/2,\nu/2)$，密度为 :eqref:`eq_mdl-gamma_pdf`（形状与速率均为 $\nu/2$，对某个 $\nu>0$），并令 $X\mid\tau\sim\mathcal N(\mu,1/\tau)$。
    1. 对 $\tau$ 积分，证明 $X$ 具有密度

       $$p(x)=\frac{\Gamma\bigl(\frac{\nu+1}{2}\bigr)}{\sqrt{\pi\nu}\,\Gamma\bigl(\frac{\nu}{2}\bigr)}\Bigl(1+\frac{(x-\mu)^2}{\nu}\Bigr)^{-(\nu+1)/2},$$

       即具有 $\nu$ 个自由度的 *Student's $t$ 分布*。*提示：* 对 $a,c>0$，$\int_0^\infty\tau^{a-1}e^{-c\tau}\,d\tau=\Gamma(a)/c^a$。
    1. 证明 $p(x)$ 按 $|x|^{-(\nu+1)}$ 衰减，因此 $\mathbb{E}|X-\mu|^k$ 仅对 $k<\nu$ 有限。:numref:`sec_mdl-random_variables` 中哪个分布对应 $\nu=1$ 的情形？
    1. 利用全方差公式证明，对 $\nu>2$ 有 $\textrm{Var}(X)=\nu/(\nu-2)$，

       $$
       \textrm{Var}(X)=\mathbb{E}\bigl[\textrm{Var}(X\mid\tau)\bigr]+\textrm{Var}\bigl(\mathbb{E}[X\mid\tau]\bigr).
       $$

    1. [code] 用混合配方（先 $\tau$，再 $X$）为 $\nu=3$、$\mu=0$ 抽取 $10^5$ 个样本，并把 $|X|>3$ 的占比与高斯分布的 $0.0027$ 比较。然后抽取 $10^4$ 个各含 20 次抽样的样本均值，把它们的标准差与 $\sqrt{3/20}$ 比较。
   :exlabel:`ex_mdl-distributions-student-t`

1. **同一协方差的两个因子。** ● 令 $\boldsymbol\Sigma=\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$。
    1. 手工计算 Cholesky 因子 $\mathbf L$，并由文中求得的特征向量与特征值计算特征因子 $\mathbf M=\mathbf V\operatorname{diag}(\sqrt{\gamma_1},\sqrt{\gamma_2})$。验证 $\mathbf L\mathbf L^\top=\mathbf M\mathbf M^\top=\boldsymbol\Sigma$。
    1. 证明任意两个满足 $\mathbf M_1\mathbf M_1^\top=\mathbf M_2\mathbf M_2^\top$ 的可逆因子都满足 $\mathbf M_2=\mathbf M_1\mathbf Q$，其中 $\mathbf Q$ 正交（*提示：* 令 $\mathbf Q=\mathbf M_1^{-1}\mathbf M_2$）。对 $\mathbf z\sim\mathcal N(\mathbf 0,\mathbf I)$，$\mathbf Q\mathbf z$ 的分布是什么？由此推出 $\boldsymbol\mu+\mathbf M_1\mathbf z$ 与 $\boldsymbol\mu+\mathbf M_2\mathbf z$ 同分布。
    1. *白化。* 证明当 $\mathbf x\sim\mathcal N(\boldsymbol\mu,\boldsymbol\Sigma)$ 时，$\mathbf z=\mathbf L^{-1}(\mathbf x-\boldsymbol\mu)$ 的协方差为 $\mathbf I$。解释为什么在已知 $\mathbf L$ 后，为一个 $\mathbf x$ 计算 $\mathbf z$ 约需 $d^2$ 次运算，而计算 $\mathbf L$ 约需 $d^3/3$ 次。
    1. [code] 用每个因子各采样 $10{,}000$ 个点，打印两个经验协方差；用三角求解白化 Cholesky 样本，并打印结果的协方差。
   :exlabel:`ex_mdl-distributions-two-factors`

1. **叠加、抽稀与到达次序。** ● 请求从两个独立来源到达服务器，它们分别是速率为 $\lambda_1$ 与 $\lambda_2$ 的泊松过程。
    1. 证明合并后的流是速率为 $\lambda_1+\lambda_2$ 的泊松过程。使用切分时间片的图景，或由二项式定理证明独立的 $\mathrm{Poisson}(\lambda_1)$ 与 $\mathrm{Poisson}(\lambda_2)$ 计数之和为 $\mathrm{Poisson}(\lambda_1+\lambda_2)$。
    1. 速率为 $\lambda$ 的过程中的每个请求以概率 $q$ 被独立记录。证明被记录的请求构成速率为 $q\lambda$ 的泊松过程：对请求数条件化，并对泊松分布求和二项分布。取每分钟 $\lambda=4$ 且 $q=\tfrac14$，一分钟没有任何记录的概率是多少？
    1. 已知恰有 $n$ 个事件落在 $[0,t]$ 中，证明它们的时刻分布与 $n$ 个独立 $U(0,t)$ 抽样排序后的分布相同。使用切分时间片的图景：每个时间片包含一个事件的可能性相同。
    1. [code] 用指数间隔模拟速率为 $4$ 的过程 $1{,}000$ 分钟，以 $q=\tfrac14$ 抽稀，并检验每分钟的抽稀计数均值与方差接近 $1$。收集恰有三个事件的分钟里事件在该分钟内的位置，并检验其直方图是平坦的。
   :exlabel:`ex_mdl-distributions-poisson-process`

1. **多项分布的协方差。** ● 把多项计数向量写成 $\mathbf x=\sum_{i=1}^n\mathbf e_{Y_i}$，即 $n$ 个独立独热向量之和，其中 $P(Y_i=k)=p_k$。
    1. 证明 $\mathbb{E}[\mathbf e_Y]=\mathbf p$ 且 $\textrm{Cov}(\mathbf e_Y)=\operatorname{diag}(\mathbf p)-\mathbf p\mathbf p^\top$，从而 $\mathbb{E}[\mathbf x]=n\mathbf p$，$\textrm{Cov}(\mathbf x)=n\bigl(\operatorname{diag}(\mathbf p)-\mathbf p\mathbf p^\top\bigr)$。读出 $\textrm{Var}(x_k)=np_k(1-p_k)$ 以及对 $j\ne k$ 的 $\textrm{Cov}(x_j,x_k)=-np_jp_k$。为什么每个协方差都是负的？
    1. 证明 $\textrm{Cov}(\mathbf x)\mathbf 1=\mathbf 0$，并用约束 $\sum_kx_k=n$ 解释它。
    1. 对一枚公平骰子的 12 次投掷，计算 $\textrm{Var}(x_k)$、$\textrm{Cov}(x_j,x_k)$，以及两个计数之间的相关系数。
    1. 把其余 $K-1$ 个类别合并为一个，证明单独的 $x_k$ 服从 $\mathrm{Binomial}(n,p_k)$。
   :exlabel:`ex_mdl-distributions-multinomial-covariance`

:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/417)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/1098)
:end_tab:

:begin_tab:`tensorflow`
[Discussions](https://d2l.discourse.group/t/1099)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/1099)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §36.3]{.kicker}

常见概率分布：从一次抛硬币到多元高斯分布<br>**伯努利与二项 · 泊松与指数 · 类别与 softmax · 高斯与中心极限定理 · 拉普拉斯 · 多元高斯与条件化**
:::
:::

::: {.slide title="每个训练损失都是一种概率分布"}
[Motivation]{.kicker}

::: {.cols .vc}
::: {.col}
- **损失 = 负对数似然：** 每个预测网络都隐式地为目标选择一种分布 $p(y \mid \hat{y})$，并最小化 $-\log p(y \mid \hat{y})$。
- **四组经典配对：** 伯努利 $\to$ 二元交叉熵；类别分布 $\to$ 多类交叉熵；高斯 $\to$ 平方误差（$L_2$）；拉普拉斯 $\to$ 绝对误差（$L_1$）。
- **超越点预测：** 方差错配（例如对突发计数使用泊松）会让置信区间危险地过度自信。
:::

::: {.col .fig .big}
@fig:ch36-prob-loss-dist-map
:::
:::
:::

::: {.slide title="一次抛硬币生成整棵家族树"}
[The Generative Lineage]{.kicker}

::: {.cols .vc}
::: {.col}
- 本节中的每个分布都由一次 $\mathrm{Bernoulli}(p)$ 抛硬币构造：
  - **$n$ 次抛掷的有限和：** $\mathrm{Binomial}(n, p)$。
  - **稀有事件极限（$n \to \infty, np \to \lambda$）：** $\mathrm{Poisson}(\lambda)$。
  - **泊松流中的等待时间：** $\mathrm{Exp}(\lambda)$（第 $1$ 次到达）与 $\mathrm{Gamma}(k, \lambda)$（第 $k$ 次到达）。
  - **随机符号 $\times$ 指数变量：** $\mathrm{Laplace}(\mu, b)$。
  - **标准化和（$n \to \infty$）：** $\mathcal{N}(\mu, \sigma^2)$（中心极限定理）与相关向量 $\mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$。
:::

::: {.col .fig .big}
@fig:mdl-prob-family-tree
:::
:::
:::

::: {.slide title="贯穿示例上的四个离散分布"}
[Discrete Probability Mass Functions]{.kicker}

::: {.cols .vc}
::: {.col}
- 离散 PMF 为可数结果赋予质量 $P(X = k) \ge 0$，且 $\sum_k P(X = k) = 1$：
  1. **$\mathrm{Bernoulli}(9/13)$：** 与经验硬币频率相符的一次抛掷（$0.692$ 对 $0.308$）。
  2. **$\mathrm{Binomial}(13, 1/2)$：** $13$ 次公平抛掷中正面的次数，峰值在 $6$ 和 $7$（$\mu = 6.5$）。
  3. **$\mathrm{Poisson}(4)$：** 速率为 $\lambda = 4$ 的每分钟 Web 服务器请求，在 $\{0, 1, 2, \dots\}$ 上无界。
  4. **$\mathrm{Categorical}(\mathbf{p})$：** 由 logits $\mathbf{z} = (2, 1, 0.1, -1)$ 得到的四类别 softmax 分布。
:::

::: {.col .fig .big}
@fig:mdl-prob-discrete-pmfs
:::
:::
:::

::: {.slide title="伯努利分布：单次二元试验"}
[Single 0/1 Outcome]{.kicker}

::: {.cols .vc}
::: {.col}
$$P(X = x) = p^x(1 - p)^{1 - x}, \qquad x \in \{0, 1\}$$

- **借助 $X^2 = X$ 求矩：** $\mathbb{E}[X] = p$ 且 $\mathrm{Var}(X) = \mathbb{E}[X^2] - p^2 = p(1 - p)$。
- **方差抛物线：** $\mathrm{Var}(X) = p(1-p)$ 在 $p \in \{0, 1\}$ 处为零，对公平硬币（$p = 1/2$）在 **$1/4 = 0.25$** 处达到峰值，而 $p = 9/13$ 时为 $0.213$。
:::

::: {.col .fig}
@fig:ch36-prob-bernoulli-var
:::
:::
:::

::: {.slide title="二项分布：数 n 次抛掷中的正面"}
[Sum of Independent Bernoulli Trials]{.kicker}

::: {.cols .vc}
::: {.col}
$$P(X = k) = \binom{n}{k} p^k (1 - p)^{n - k}, \qquad k \in \{0, 1, \dots, n\}$$

- **组合结构：** $\binom{n}{k}$ 种不同的 $k$ 个正面与 $n-k$ 个反面的排列，每种概率为 $p^k(1-p)^{n-k}$。
- **由 $X = \sum_{i=1}^n X_i$ 求矩：** $\mathbb{E}[X] = np$，且由独立性 $\mathrm{Var}(X) = np(1 - p)$（若所有 $13$ 次抛掷都复制同一次公平抛掷，方差会从 $3.25$ 跳到 $42.25$，增大 $13\times$）。
:::

::: {.col .fig}
@fig:ch36-prob-binomial-grid
:::
:::
:::

::: {.slide title="通过比值免阶乘地计算二项分布"}
[Numerical Stability & Unimodality]{.kicker}

当 $n > 170$ 时，计算 $n!$ 会使 64 位浮点数溢出。取相邻概率之比可以消去所有阶乘：

$$\frac{P(X = k + 1)}{P(X = k)} = \frac{n - k}{k + 1}\cdot\frac{p}{1 - p}, \qquad P(X = 0) = (1 - p)^n$$

- **组合意义与峰值：** 从 $k$ 个正面出发，$n - k$ 个反面中的任一个都能以 $k + 1$ 种等价方式翻成正面；该比值大于 $1$ 当且仅当 $k + 1 < (n + 1)p$，这证明二项分布上升至 $np$ 附近的单一峰值。
:::

::: {.slide title="通过比值免阶乘地计算二项分布（续）"}
[Numerical Stability & Unimodality]{.kicker}

@distributions-binomial
:::

::: {.slide title="稀有事件定律：从二项到泊松"}
[Unbounded Counts in Continuous Time]{.kicker}

::: {.cols .vc}
::: {.col}
$$P(X = k) = \lim_{n \to \infty} \binom{n}{k}\left(\frac{\lambda}{n}\right)^k\left(1 - \frac{\lambda}{n}\right)^{n-k} = \frac{\lambda^k e^{-\lambda}}{k!}$$

- **切分连续时间：** 把一分钟分成 $n$ 个微小时隙，每个的到达概率为 $p_n = \lambda/n$；当 $n \to \infty$ 时，$(1 - \lambda/n)^n \to e^{-\lambda}$ 且 $\binom{n}{k}n^{-k} \to 1/k!$。
- **均值等于方差：** 对 $X \sim \mathrm{Poisson}(\lambda)$，$\mathbb{E}[X] = \mathrm{Var}(X) = \lambda$。
:::

::: {.col .fig}
@fig:ch36-prob-poisson-slicing
:::
:::
:::

::: {.slide title="收敛到泊松极限与过度离散"}
[Approximation Rate & Modeling Diagnostics]{.kicker}

::: {.cols .vc}
::: {.col}
- **收敛速率：** 全变差距离 $\frac{1}{2}\sum_k |P_{\mathrm{Bin}}(k) - P_{\mathrm{Poi}}(k)|$ 按 $O(1/n)$ 缩小（$n=20$ 时 $0.056$ $\to$ $n=100$ 时 $0.010$ $\to$ $n=1000$ 时 $0.001$）。
- **$\lambda = 4\text{ req/min}$ 的服务器流量：**
  - 静默分钟：$P(X = 0) = e^{-4} \approx 0.0183$。
  - 峰值计数：$P(X = 4) = \frac{4^4}{4!}e^{-4} \approx 0.195$。
  - 爆发（$\ge 10$）：$P(X \ge 10) \approx 0.008$。
- **过度离散诊断：** 若经验计数方差超过均值（$\mathrm{Var} \gg \mathbb{E}$），则到达率在波动或聚集（改用 Gamma–泊松 / 负二项混合）。
:::

::: {.col .fig}
@!distributions-binomial-to-poisson
:::
:::
:::

::: {.slide title="类别分布、softmax 与多项分布"}
[Multi-Class Labels and Token Counts]{.kicker}

$K$ 类分类器或语言模型把伯努利硬币推广到 $K$ 个结果：

::: {.cols .vc}
::: {.col}
- **类别分布与 softmax（$n = 1$ 次抽取）：** 把无约束 logits $\mathbf{z} \in \mathbb{R}^K$ 映射为概率 $P(X = k) = p_k$：
  $$p_k = \frac{e^{z_k}}{\sum_{j=1}^K e^{z_j}}, \qquad -\log P(\mathbf{y}) = -\sum_{k=1}^K y_k \log p_k$$
- **离散均匀分布（$\mathrm{Unif}\{1, \dots, n\}$）：** $p_k = 1/n$ 的均值为 $\frac{n+1}{2}$，方差为 $\frac{n^2 - 1}{12}$（骰子为 $3.5$ 与 $\frac{35}{12}$）。
- **多项分布（$n$ 次独立抽取）：** 计数向量 $\mathbf{x} = (x_1, \dots, x_K)$ 满足 $\sum_k x_k = n$，其 PMF 为 $\frac{n!}{x_1!\cdots x_K!}\prod_{k=1}^K p_k^{x_k}$，均值为 $n\mathbf{p}$，协方差为 $n(\mathrm{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top)$（非对角元 $-np_j p_k < 0$）。
:::

::: {.col}
在 logits $\mathbf{z} = (2, 1, 0.1, -1)$ 上计算 softmax，并在 $10{,}000$ 次抽取中验证频率：

@distributions-categorical
:::
:::
:::

::: {.slide title="泊松过程与指数等待时间"}
[Counts in Windows vs. Gaps Between Arrivals]{.kicker}

::: {.cols .vc}
::: {.col}
- 在速率为 $\lambda$ 的连续时间**泊松过程**中，任意长度为 $t$ 的窗口内计数为 $N(t) \sim \mathrm{Poisson}(\lambda t)$。
- **基本对偶性：** 到第一个请求的等待时间 $T$ 超过 $t$ *当且仅当* $[0, t]$ 内到达零个请求：
  $$P(T > t) = P\bigl(N(t) = 0\bigr) = e^{-\lambda t}, \quad t \ge 0$$
- 对 $F(t) = 1 - e^{-\lambda t}$ 求导得到**指数分布** $T \sim \mathrm{Exp}(\lambda)$：
  $$p(t) = \lambda e^{-\lambda t} \quad (t \ge 0), \qquad \mathbb{E}[T] = \frac{1}{\lambda}, \qquad \mathrm{Var}(T) = \frac{1}{\lambda^2}$$
- 当 $\lambda = 4\text{/min}$：平均等待为 $15\text{ s}$，而中位等待 $F^{-1}(0.5) = \frac{\log 2}{\lambda}$ 为 $10.4\text{ s}$。
:::

::: {.col .fig}
@fig:mdl-prob-poisson-timeline
:::
:::
:::

::: {.slide title="无记忆性、Gamma 等待与采样"}
[Continuous-Time Stream Verification]{.kicker}

- **无记忆性质：** 过去的等待时间 $s$ 对剩余等待 $t$ 不传递任何信息：
  $$P(T > s + t \mid T > s) = \frac{P(T > s + t)}{P(T > s)} = \frac{e^{-\lambda(s+t)}}{e^{-\lambda s}} = e^{-\lambda t} = P(T > t)$$
- **第 $k$ 次到达的时刻（$T_k \sim \mathrm{Gamma}(k, \lambda)$）：** 由于 $T_k > t \iff N(t) \le k - 1$，对 $\sum_{j=0}^{k-1} e^{-\lambda t}\frac{(\lambda t)^j}{j!}$ 求导可望远镜式地消去，得到 **Gamma 密度** $p(t) = \frac{\beta^\alpha t^{\alpha-1}e^{-\beta t}}{\Gamma(\alpha)}$，均值为 $\frac{\alpha}{\beta}$，方差为 $\frac{\alpha}{\beta^2}$。
- **逆变换采样（$T = -\log(1 - U)/\lambda$）：** 写 $1 - U$ 而非 $U \in [0, 1)$，可避免 $-\log(0) = \infty$：

@!distributions-exponential
:::

::: {.slide title="连续均匀分布"}
[Constant Density & Moments]{.kicker}

::: {.cols .vc}
::: {.col}
$$p(x) = \frac{1}{b - a} \mathbf{1}_{x \in [a, b]}, \qquad \mathbb{E}[X] = \frac{a + b}{2}, \qquad \mathrm{Var}(X) = \frac{(b - a)^2}{12}$$

- **通过居中求方差：** 把 $[a, b]$ 平移到 $[-c, c]$，其中 $c = (b-a)/2$，得到 $\mathrm{Var}(X) = \int_{-c}^c \frac{y^2}{2c}\,dy = \frac{c^2}{3} = \frac{(b-a)^2}{12}$。
- **关键基准：** $U(0, 1)$ 的方差为 $1/12$；$U(-\sqrt{3}, \sqrt{3})$ 的均值为 $0$、方差为单位 $1$。
:::

::: {.col .fig}
@fig:ch36-prob-uniform-center
:::
:::
:::

::: {.slide title="从二项比值到高斯抛物线"}
[De Moivre–Laplace Derivation]{.kicker}

$\mathrm{Binomial}(n, p)$ 在均值 $np$ 附近呈什么形状？令 $q = 1 - p$，用计数到均值的偏移 $x$ 表示计数 $k = np + x$，并用 $\log(1 + \epsilon) \approx \epsilon$ 对相邻比取对数：

$$\log\frac{P(X = k + 1)}{P(X = k)} = \log\frac{1 - x/(nq)}{1 + (x + 1)/(np)} \approx -\frac{x}{nq} - \frac{x + 1}{np} = -\frac{x}{npq} - \frac{1}{np}$$

- **线性斜率 $\implies$ 抛物线形对数概率：** 因为 $x$ 每步变化使 $\log P$ 改变 $-\frac{x}{npq}$，把各步求和就积分出抛物线 $\log P(X = np + x) \approx C - \frac{x^2}{2npq}$，即 $P(X = np + x) \approx \frac{1}{\sqrt{2\pi npq}}e^{-x^2/(2npq)}$：

@!mdl-distributions-gaussian-2
:::

::: {.slide title="高斯归一化常数、矩与平方损失"}
[The Polar Coordinate Integral Trick]{.kicker}

为了归一化标准高斯密度 $\phi(y) = \frac{1}{\sqrt{2\pi}}e^{-y^2/2}$，我们把 $I = \int_{-\infty}^\infty e^{-x^2/2}\,dx$ 平方成二维积分，并切换到极坐标 $(x, y) = (r\cos\theta, r\sin\theta)$，其中 $dx\,dy = r\,dr\,d\theta$：

$$I^2 = \int_{-\infty}^{\infty}\!\int_{-\infty}^{\infty} e^{-(x^2 + y^2)/2}\,dx\,dy = \int_0^{2\pi}\!\!\int_0^{\infty} e^{-r^2/2}\,r\,dr\,d\theta = 2\pi\bigl[-e^{-r^2/2}\bigr]_0^{\infty} = 2\pi \implies I = \sqrt{2\pi}$$

- **分部积分求单位方差（$u = x, dv = xe^{-x^2/2}dx$）：**
  $$\int_{-\infty}^{\infty} x^2 \phi(x)\,dx = \frac{1}{\sqrt{2\pi}}\left(\bigl[-xe^{-x^2/2}\bigr]_{-\infty}^{\infty} + \int_{-\infty}^{\infty} e^{-x^2/2}\,dx\right) = 0 + 1 = 1$$
- **一般高斯 $X = \mu + \sigma Y \sim \mathcal{N}(\mu, \sigma^2)$：** 变量替换给出 $p(x) = \frac{1}{\sqrt{2\pi\sigma^2}}\exp\!\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)$，其负对数似然 $-\log p(y \mid \hat{y}) = \frac{(y - \hat{y})^2}{2\sigma^2} + \frac{1}{2}\log(2\pi\sigma^2)$ 就是**平方误差损失**。
:::

::: {.slide title="中心极限定理的实际表现"}
[Universal Convergence of Standardized Sums]{.kicker}

::: {.cols .vc}
::: {.col}
- **中心极限定理（CLT）：** 对*任意*均值为 $\mu$、方差有限且 $0 < \sigma^2 < \infty$ 的独立同分布序列 $X_1, X_2, \dots$，标准化和 $S_n = \sum_{i=1}^n X_i$ 依分布收敛到 $\mathcal{N}(0, 1)$：
  $$\lim_{n \to \infty} P\!\left(\frac{S_n - n\mu}{\sigma\sqrt{n}} \le y\right) = \Phi(y) = \int_{-\infty}^y \phi(u)\,du$$
- **观察均匀分布变成高斯：** 单个 $U(0, 1)$（$n=1$）是一个平坦的箱子；$n=2$ 是三角形；到 $n=8$ 与 $n=32$ 时，标准化和在视觉上与 $\phi(y)$ 已无法区分。
- **为什么有限方差必不可少：** 柯西抽样（$\sigma^2 = \infty$）在平均下绝不收敛。
:::

::: {.col .fig}
@!mdl-distributions-gaussian-1
:::
:::
:::

::: {.slide title="拉普拉斯分布、L1 损失与重尾"}
[A Random Sign Times an Exponential]{.kicker}

::: {.cols .vc}
::: {.col}
- **构造：** 把独立的公平符号 $S \in \{\pm 1\}$ 乘以指数变量 $E \sim \mathrm{Exp}(1/b)$，再平移 $\mu$，得到 $X = \mu + SE \sim \mathrm{Laplace}(\mu, b)$：
  $$p(x) = \frac{1}{2b}\exp\!\left(-\frac{|x - \mu|}{b}\right)$$
- **由 $X = \mu + SE$ 求矩：** 因为 $S^2 = 1$ 且 $\mathbb{E}[S] = 0$，所以 $\mathbb{E}[X] = \mu$，$\mathrm{Var}(X) = \mathbb{E}[E^2] = 2b^2$。
- **在深度学习中的作用：**
  - 负对数密度是 **$L_1$ / MAE 损失** $|y - \hat{y}|/b$（由抗离群点的样本中位数最小化）。
  - 作为权重先验，它产生 **LASSO $\ell_1$ 正则化** $\|\mathbf{w}\|_1$。
:::

::: {.col .fig}
@fig:mdl-prob-continuous-pdfs
:::
:::
:::

::: {.slide title="模拟拉普拉斯与高斯的尾部质量"}
[Five Times More Probability Beyond 3σ]{.kicker}

在匹配方差 $\sigma^2 = 2b^2$ 下，拉普拉斯尾部按 $e^{-|x|/\sigma \cdot \sqrt{2}}$ 衰减，而非 $e^{-x^2/(2\sigma^2)}$，使超过 $3\sigma$ 的 $P(|X - \mu| > 3\sigma) = e^{-3\sqrt{2}} \approx 1.43\%$ 对高斯分布的 $0.27\%$（重 $5.3\times$）：

@distributions-laplace

::: {.d2l-note}
**为什么平方损失对离群点敏感：** 对 $10\sigma$ 的离群点，高斯 NLL 的惩罚为 $\frac{1}{2}(10)^2 = 50$，而拉普拉斯 NLL 的惩罚为 $10\sqrt{2} \approx 14.1$，且梯度有界为 $\pm 1/b$。
:::
:::

::: {.slide title="多元高斯分布与特征椭球"}
[Geometry of Correlated Random Vectors]{.kicker}

::: {.cols .vc}
::: {.col}
- $\mathbb{R}^d$ 中协方差为对称正定 $\boldsymbol{\Sigma} \succ \mathbf{0}$ 的向量 $\mathbf{x} \sim \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$ 具有密度：
  $$p(\mathbf{x}) = \frac{1}{(2\pi)^{d/2}|\boldsymbol{\Sigma}|^{1/2}}\exp\!\left(-\frac{1}{2}(\mathbf{x}-\boldsymbol{\mu})^\top\boldsymbol{\Sigma}^{-1}(\mathbf{x}-\boldsymbol{\mu})\right)$$
- **谱对角化：** 写成 $\boldsymbol{\Sigma} = \mathbf{V}\mathrm{diag}(\gamma_1, \dots, \gamma_d)\mathbf{V}^\top$ 并旋转到 $\mathbf{u} = \mathbf{V}^\top(\mathbf{x} - \boldsymbol{\mu})$，指数解耦为独立的 1D 高斯：
  $$(\mathbf{x}-\boldsymbol{\mu})^\top\boldsymbol{\Sigma}^{-1}(\mathbf{x}-\boldsymbol{\mu}) = \sum_{i=1}^d \frac{u_i^2}{\gamma_i}$$
- **贯穿示例 $\boldsymbol{\Sigma} = \begin{pmatrix}2&1\\1&2\end{pmatrix}$：** 特征向量 $\mathbf{v}_{1,2} = \frac{1}{\sqrt{2}}(1, \pm 1)^\top$ 的特征值为 $\gamma_1 = 3, \gamma_2 = 1$（$45^\circ$ 椭圆，半轴比 $\propto \sqrt{3} : 1$）。
:::

::: {.col .fig}
@fig:mdl-prob-mvn-contours
:::
:::
:::

::: {.slide title="线性映射与 Cholesky 重参数化"}
[Affine Closure & Sampling Correlated Vectors]{.kicker}

**命题（仿射封闭性）：** 若 $\mathbb{R}^d$ 中 $\mathbf{x} \sim \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$，且 $\mathbf{A} \in \mathbb{R}^{m \times d}$ 行满秩 $m \le d$，则

$$\mathbf{A}\mathbf{x} + \mathbf{b} \sim \mathcal{N}\bigl(\mathbf{A}\boldsymbol{\mu} + \mathbf{b},\ \mathbf{A}\boldsymbol{\Sigma}\mathbf{A}^\top\bigr)$$

- **通过 Cholesky 分解采样（$\boldsymbol{\Sigma} = \mathbf{L}\mathbf{L}^\top$）：** 抽取标准正态噪声 $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_d)$ 并令 $\mathbf{x} = \boldsymbol{\mu} + \mathbf{L}\mathbf{z}$，其中 $\mathbf{L}$ 为下三角（$\mathbf{L}\mathbf{I}\mathbf{L}^\top = \boldsymbol{\Sigma}$）。对 $\boldsymbol{\Sigma} = \begin{pmatrix}2&1\\1&2\end{pmatrix}$，$\mathbf{L} = \begin{pmatrix}\sqrt{2} & 0 \\ 1/\sqrt{2} & \sqrt{3/2}\end{pmatrix}$。
- **VAE 重参数化技巧：** 因为对固定的 $\mathbf{z}$，$\mathbf{x} = \boldsymbol{\mu} + \mathbf{L}\mathbf{z}$ 关于 $\boldsymbol{\mu}$ 与 $\mathbf{L}$ 可微，梯度可以干净地反向传播通过随机高斯层。

@!distributions-mvn
:::

::: {.slide title="条件化高斯分布就是线性回归"}
[The Orthogonal Residual Trick & Schur Complement]{.kicker}

把 $\mathbf{x} = (\mathbf{x}_1, \mathbf{x}_2)$ 分块，均值为 $(\boldsymbol{\mu}_1, \boldsymbol{\mu}_2)$，块协方差为 $\boldsymbol{\Sigma} = \begin{pmatrix}\boldsymbol{\Sigma}_{11} & \boldsymbol{\Sigma}_{12} \\ \boldsymbol{\Sigma}_{21} & \boldsymbol{\Sigma}_{22}\end{pmatrix}$。选择回归矩阵 $\mathbf{B} = \boldsymbol{\Sigma}_{12}\boldsymbol{\Sigma}_{22}^{-1}$，使残差 $\mathbf{r} = \mathbf{x}_1 - \mathbf{B}\mathbf{x}_2$ 与 $\mathbf{x}_2$ 不相关：

$$\mathrm{Cov}(\mathbf{r}, \mathbf{x}_2) = \boldsymbol{\Sigma}_{12} - \mathbf{B}\boldsymbol{\Sigma}_{22} = \mathbf{0} \implies \mathbf{r} \perp \mathbf{x}_2 \quad \text{(by joint Gaussianity!)}$$

- 由于 $\mathbf{x}_1 = \mathbf{r} + \mathbf{B}\mathbf{x}_2$ 且 $\mathbf{r} \perp \mathbf{x}_2$，对 $\mathbf{x}_2$ 条件化只是把 $\mathbf{r}$ 平移 $\mathbf{B}\mathbf{x}_2$，得到 $\mathbf{x}_1 \mid \mathbf{x}_2 \sim \mathcal{N}(\boldsymbol{\mu}_{1\mid 2}, \boldsymbol{\Sigma}_{1\mid 2})$：
  $$\boldsymbol{\mu}_{1\mid 2} = \boldsymbol{\mu}_1 + \boldsymbol{\Sigma}_{12}\boldsymbol{\Sigma}_{22}^{-1}(\mathbf{x}_2 - \boldsymbol{\mu}_2), \qquad \boldsymbol{\Sigma}_{1\mid 2} = \boldsymbol{\Sigma}_{11} - \boldsymbol{\Sigma}_{12}\boldsymbol{\Sigma}_{22}^{-1}\boldsymbol{\Sigma}_{21}$$
- **贯穿示例（$x_2 = 2$，$B = 1/2$）：** $x_1 \mid x_2 = 2 \sim \mathcal{N}\!\left(0 + \frac{1}{2}(2),\ 2 - \frac{1^2}{2}\right) = \mathcal{N}\!\left(1,\ \frac{3}{2}\right)$：

@!mdl-distributions-conditioning
:::

::: {.slide title="概念检查：泊松等待、中心极限定理与条件化"}
[Check Your Understanding]{.kicker}

用分布目录中的三个计算检验你的直觉：

1. **泊松计数与指数等待：** 请求以每分钟 $\lambda = 4$ 的泊松速率到达。静默一分钟（$0$ 个请求）的概率是多少？为下一个请求等待超过 $30$ 秒（$t = 0.5\text{ min}$）的概率是多少？
2. **双变量高斯条件化：** 设 $(X_1, X_2)$ 联合高斯，均值为 $\mathbf{0}$，单位方差 $\Sigma_{11} = \Sigma_{22} = 1$，相关系数为 $\rho \in (-1, 1)$。条件分布 $X_1 \mid X_2 = x_2$ 是什么？
3. **为什么联合高斯性重要：** 若 $Z \sim \mathcal{N}(0, 1)$，$S \in \{\pm 1\}$ 为公平随机符号，则 $Z$ 与 $Y = SZ$ 的边缘分布都是 $\mathcal{N}(0, 1)$，且 $\mathrm{Cov}(Y, Z) = 0$。为什么 $Y \mid Z = 2$ 不服从 $\mathcal{N}(0, 1)$？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. $P(N(1) = 0) = \mathbf{e^{-4} \approx 0.0183}$。等待超过 $t = 0.5\text{ min}$ 是事件 $N(0.5) = 0$，其概率为 $e^{-4(0.5)} = \mathbf{e^{-2} \approx 0.1353}$。
2. 这里 $B = \Sigma_{12}\Sigma_{22}^{-1} = \rho$，所以 **$X_1 \mid X_2 = x_2 \sim \mathcal{N}(\rho x_2,\ 1 - \rho^2)$**。注意条件方差 $1 - \rho^2$ 从不依赖观测值 $x_2$。
3. $(Y, Z)$ **不是联合高斯**（所有质量都落在两条直线 $y = \pm z$ 上）。给定 $Z = 2$，$Y$ 只能以各 $1/2$ 的概率取值 $+2$ 或 $-2$。
:::
:::

::: {.slide title="小结：离散概率分布"}
[Key Takeaways (Part I)]{.kicker}

| 分布 | PMF $P(X = k)$ | 均值 $\mathbb{E}[X]$ | 方差 $\mathrm{Var}(X)$ | 深度学习与建模作用 |
| :--- | :--- | :--- | :--- | :--- |
| **$\mathrm{Bernoulli}(p)$** | $p^x(1-p)^{1-x}$, $x \in \{0,1\}$ | $p$ | $p(1-p)$ | 二分类与二元交叉熵 |
| **$\mathrm{Binomial}(n, p)$** | $\binom{n}{k}p^k(1-p)^{n-k}$ | $np$ | $np(1-p)$ | 在 $n$ 个样本的测试集上答对的数量 |
| **$\mathrm{Poisson}(\lambda)$** | $\lambda^k e^{-\lambda}/k!$, $k \ge 0$ | $\lambda$ | $\lambda$ | 稀有事件到达计数与计数回归 |
| **$\mathrm{Categorical}(\mathbf{p})$** | $p_k = e^{z_k}/\sum_j e^{z_j}$ | $\mathbf{p}$（独热） | $\mathrm{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$ | 多类 softmax 与大语言模型词元预测 |
| **$\mathrm{Multinomial}(n, \mathbf{p})$** | $\frac{n!}{x_1!\cdots x_K!}\prod_{k=1}^K p_k^{x_k}$ | $n\mathbf{p}$ | $n(\mathrm{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top)$ | 词袋直方图与类别计数 |
| **$\mathrm{Unif}\{1, \dots, n\}$** | $1/n$ | $\frac{n+1}{2}$ | $\frac{n^2 - 1}{12}$ | 随机小批量下标与打乱 |
:::

::: {.slide title="小结：连续概率分布"}
[Key Takeaways (Part II)]{.kicker}

| 分布 | 密度 $p(x)$ | 均值 $\mathbb{E}[X]$ | 方差 $\mathrm{Var}(X)$ | 深度学习与建模作用 |
| :--- | :--- | :--- | :--- | :--- |
| **$\mathrm{Exp}(\lambda)$** | $\lambda e^{-\lambda t}$（$t \ge 0$） | $1/\lambda$ | $1/\lambda^2$ | 无记忆的到达间隔等待时间 |
| **$\mathrm{Gamma}(\alpha, \beta)$** | $\frac{\beta^\alpha t^{\alpha-1}e^{-\beta t}}{\Gamma(\alpha)}$（$t > 0$） | $\alpha/\beta$ | $\alpha/\beta^2$ | $\alpha$ 个等待之和；速率的共轭先验 |
| **$\mathrm{Unif}(a, b)$** | $[a, b]$ 上的 $\frac{1}{b-a}$ | $\frac{a+b}{2}$ | $\frac{(b-a)^2}{12}$ | 逆变换采样的基础 RNG 种子 |
| **$\mathcal{N}(\mu, \sigma^2)$** | $\frac{1}{\sqrt{2\pi\sigma^2}}e^{-(x-\mu)^2/(2\sigma^2)}$ | $\mu$ | $\sigma^2$ | 中心极限定理极限、平方误差损失与权重初始化 |
| **$\mathrm{Laplace}(\mu, b)$** | $\frac{1}{2b}e^{-\|x-\mu\|/b}$ | $\mu$ | $2b^2$ | 稳健 $L_1$ / MAE 损失与 LASSO $\ell_1$ 稀疏性 |
| **$\mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$** | $(2\pi)^{-d/2}\|\boldsymbol{\Sigma}\|^{-1/2}e^{-\frac{1}{2}\|\mathbf{x}-\boldsymbol{\mu}\|_{\boldsymbol{\Sigma}^{-1}}^2}$ | $\boldsymbol{\mu}$ | $\boldsymbol{\Sigma}$ | VAE Cholesky 重参数化与高斯过程条件化 |
:::
