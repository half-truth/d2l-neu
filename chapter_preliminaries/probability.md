```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# Probability and Statistics
:label:`sec_prob`

机器学习全在于不确定性下的推理：预测病人心脏病发作的可能性、判断一个传感器读数是否异常，或者分辨准确率从 $0.90$（$230/256$ 张测试图像）到下一个小批次的 $0.87$ 是真实变化还是随机的抽样波动。

概率论最干净的思想实验仍是抛硬币：如果一枚硬币在 $100$ 次投掷中 $56$ 次正面朝上，我们是否应怀疑它有偏？即使是公平的硬币也很少恰好 $50$ 次正面朝上，因此我们必须问：$6$ 次的偏差是否大于偶然通常会产生的波动。*概率*从已知模型（一枚公平的硬币）出发向前推理结果的似然，而*统计*从观测数据（$100$ 次投掷中 $56$ 次正面）出发向后推理，以推断底层过程的性质。

在本节中，我们模拟抛硬币以观察抽样波动如何展开，介绍样本空间、事件、随机变量、联合分布与独立性，并经由期望与方差推导*标准误差* $\sigma/\sqrt{n}$，从而解答硬币问题。随后我们在一个两阶段的医学诊断测试上展开条件概率与贝叶斯定理。

```{.python .input #probability-probability-and-statistics}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #probability-probability-and-statistics}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #probability-probability-and-statistics}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #probability-probability-and-statistics}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #probability-probability-and-statistics-1}
%%tab mxnet, jax
import random
```

```{.python .input #probability-probability-and-statistics-1}
%%tab pytorch
import random
from torch.distributions.multinomial import Multinomial
```

```{.python .input #probability-probability-and-statistics-1}
%%tab tensorflow
import random
from tensorflow_probability import distributions as tfd
```

## Sampling

### Simulated Coin Tosses

对一枚*公平的*硬币，正反面的对称性意味着 $P(\textrm{heads}) = 0.5$。从随机过程中抽取实现值称为*采样*（sampling）：下面我们模拟 $100$ 次投掷——先通过检测 $[0, 1)$ 上的均匀抽样是否超过 $0.5$，再用框架的*多项分布*采样器（$n = 100$，概率 $(0.5, 0.5)$）：

```{.python .input #probability-a-simple-example-tossing-coins-1}
num_tosses = 100
heads = sum([random.random() > 0.5 for _ in range(num_tosses)])
tails = num_tosses - heads
print("heads, tails: ", [heads, tails])
```

:begin_tab:`jax`
In JAX, we split an explicit PRNG key seeded from `random` so each run produces fresh counts.
:end_tab:

```{.python .input #probability-a-simple-example-tossing-coins-2}
%%tab mxnet
fair_probs = [0.5, 0.5]
mnp.random.multinomial(100, fair_probs)
```

```{.python .input #probability-a-simple-example-tossing-coins-2}
%%tab pytorch
fair_probs = torch.tensor([0.5, 0.5])
Multinomial(100, fair_probs).sample()
```

```{.python .input #probability-a-simple-example-tossing-coins-2}
%%tab tensorflow
fair_probs = tf.constant([0.5, 0.5])
tfd.Multinomial(100, probs=fair_probs).sample()
```

```{.python .input #probability-a-simple-example-tossing-coins-2}
%%tab jax
key = jax.random.key(random.getrandbits(32))  # A new seed on each run
key, subkey = jax.random.split(key)
fair_probs = jnp.array([0.5, 0.5])
jax.random.multinomial(subkey, 100, fair_probs)
```

### Frequencies and Probabilities

把观测到的计数除以 $n$，得到经验*频率* $\hat{p}$，它是真实概率 $p = P(\textrm{heads}) = 0.5$ 的一个*估计量*。同时重复五次 100 次投掷的实验，会得到一个 $5 \times 2$ 的经验频率矩阵，它们在 $0.5$ 附近明显波动：

```{.python .input #probability-a-simple-example-tossing-coins-3}
%%tab mxnet
mnp.random.multinomial(100, fair_probs, size=5) / 100
```

```{.python .input #probability-a-simple-example-tossing-coins-3}
%%tab pytorch
Multinomial(100, fair_probs).sample((5,)) / 100
```

```{.python .input #probability-a-simple-example-tossing-coins-3}
%%tab tensorflow
tfd.Multinomial(100, probs=fair_probs).sample(5) / 100
```

```{.python .input #probability-a-simple-example-tossing-coins-3}
%%tab jax
key, subkey = jax.random.split(key)
jax.random.multinomial(subkey, 100, fair_probs, shape=(5,)) / 100
```

把样本量扩大一百倍到 $n = 10{,}000$ 次投掷，会使典型抽样误差缩小 $\sqrt{100} = 10$ 倍，把正反面的经验频率拉得远更接近 $(0.5, 0.5)$：

```{.python .input #probability-a-simple-example-tossing-coins-4}
%%tab mxnet
mnp.random.multinomial(10000, fair_probs) / 10000
```

```{.python .input #probability-a-simple-example-tossing-coins-4}
%%tab pytorch
Multinomial(10000, fair_probs).sample() / 10000
```

```{.python .input #probability-a-simple-example-tossing-coins-4}
%%tab tensorflow
tfd.Multinomial(10000, probs=fair_probs).sample() / 10000
```

```{.python .input #probability-a-simple-example-tossing-coins-4}
%%tab jax
key, subkey = jax.random.split(key)
jax.random.multinomial(subkey, 10000, fair_probs) / 10000
```

通过 `cumsum` 跟踪从第 $1$ 次到第 $10{,}000$ 次投掷的滚动频率，可以直观展示*大数定律*（:numref:`sec_mdl-statistics`），它保证当 $n \to \infty$ 时 $\hat{p} \to p$：

```{.python .input #probability-a-simple-example-tossing-coins-5}
%%tab mxnet
n = 10000
tosses = (mnp.random.uniform(size=n) < 0.5).astype(mnp.float32)  # 1 is heads
estimates = tosses.cumsum() / mnp.arange(1, n + 1)
d2l.plot(mnp.arange(1, n + 1), [estimates, mnp.full(n, 0.5)], 'tosses',
         'frequency of heads', legend=['running frequency', 'P(heads)'],
         xscale='log', figsize=(4.5, 3))
```

```{.python .input #probability-a-simple-example-tossing-coins-5}
%%tab pytorch
n = 10000
tosses = (torch.rand(n) < 0.5).to(torch.float32)  # 1 is heads, 0 is tails
estimates = tosses.cumsum(dim=0) / torch.arange(1, n + 1)
d2l.plot(torch.arange(1, n + 1), [estimates, torch.full((n,), 0.5)],
         'tosses', 'frequency of heads',
         legend=['running frequency', 'P(heads)'], xscale='log',
         figsize=(4.5, 3))
```

```{.python .input #probability-a-simple-example-tossing-coins-5}
%%tab tensorflow
n = 10000
tosses = tf.cast(tf.random.uniform((n,)) < 0.5, tf.float32)  # 1 is heads
estimates = tf.cumsum(tosses) / tf.range(1, n + 1, dtype=tf.float32)
d2l.plot(tf.range(1, n + 1), [estimates, tf.fill((n,), 0.5)], 'tosses',
         'frequency of heads', legend=['running frequency', 'P(heads)'],
         xscale='log', figsize=(4.5, 3))
```

```{.python .input #probability-a-simple-example-tossing-coins-5}
%%tab jax
n = 10000
key, subkey = jax.random.split(key)
tosses = jax.random.uniform(subkey, (n,)) < 0.5  # True is heads
estimates = tosses.cumsum() / jnp.arange(1, n + 1)
d2l.plot(jnp.arange(1, n + 1), [estimates, jnp.full(n, 0.5)], 'tosses',
         'frequency of heads', legend=['running frequency', 'P(heads)'],
         xscale='log', figsize=(4.5, 3))
```

要知道 $\hat{p}$ *多快*稳定下来——以及 $56/100$ 是否可疑——我们现在把随机变量及其离散程度形式化。

## Events and Random Variables

### Sample Spaces and Events

随机实验的所有可能结果组成的集合是它的*样本空间* $\mathcal{S}$（掷一次骰子，$\mathcal{S} = \{1, 2, 3, 4, 5, 6\}$）。*事件*是任一子集 $\mathcal{A} \subseteq \mathcal{S}$（例如"掷出偶数"，$\mathcal{A} = \{2, 4, 6\}$，或"至少 $5$"，$\mathcal{B} = \{5, 6\}$）。*概率*函数 $P` 给每个事件 `$\mathcal{A} \subseteq \mathcal{S}$ 指派一个实数，并受柯尔莫哥洛夫三条公理约束 :cite:`Kolmogorov.1933`：

* **非负性：** $P(\mathcal{A}) \geq 0$；
* **归一化：** $P(\mathcal{S}) = 1$；
* **可列可加性：** 对互斥事件 $\mathcal{A}_1, \mathcal{A}_2, \ldots$（当 $i \neq j$ 时 $\mathcal{A}_i \cap \mathcal{A}_j = \emptyset$），$P(\bigcup_i \mathcal{A}_i) = \sum_i P(\mathcal{A}_i)$。

由这些公理可得补集法则 $P(\mathcal{A}') = 1 - P(\mathcal{A})$、$P(\emptyset) = 0$，以及容斥公式（:numref:`fig_prob_venn`）：

$$P(\mathcal{A} \cup \mathcal{B}) = P(\mathcal{A}) + P(\mathcal{B}) - P(\mathcal{A} \cap \mathcal{B}).$$

![样本空间 $\mathcal{S}$ 中的两个事件 $\mathcal{A}$ 与 $\mathcal{B}$。和 $P(\mathcal{A}) + P(\mathcal{B})$ 把重叠部分 $\mathcal{A} \cap \mathcal{B}$ 计算了两次。](../img/probability-venn.svg)
:label:`fig_prob_venn`

### Random Variables and Distributions

*随机变量* $X$ 把 $\mathcal{S}$ 中的结果映射为数值（例如，$100$ 次投掷中的正面次数把 $2^{100}$ 个序列映射到 $\{0, \ldots, 100\}$）。*离散*随机变量给每个值 $v$ 分派概率质量 $P(X = v)$（即其*分布* $P(X)$）。*连续*随机变量（如一个人的精确身高）则由*概率密度* $p(x)$ 描述（:numref:`fig_prob_density`），落在 $[a, b]$ 内的概率是密度曲线下的面积，$P(a \leq X \leq b) = \int_a^b p(x)\,dx$（:numref:`sec_mdl-random_variables`）。

![离散随机变量把概率放在单个值上（左）。连续随机变量有密度，区间的概率是密度下的面积（右）。](../img/probability-density.svg)
:label:`fig_prob_density`

### Joint, Marginal, and Independent Distributions

两个随机变量的*联合分布* $P(X = x, Y = y)$ 给出 $X = x$ 与 $Y = y$ 同时发生的概率。例如，某一天下雨（$X$）与带伞（$Y$）的联合分布：

| $P(X, Y)$ | umbrella | no umbrella |
|:--|--:|--:|
| rain | 0.25 | 0.05 |
| no rain | 0.10 | 0.60 |

把一个变量求和消去，即可恢复另一个变量的*边缘分布*（*边缘化*，:numref:`fig_prob_joint`）：

$$P(X = x) = \sum_y P(X = x, Y = y),$$

因此 $P(\textrm{rain}) = 0.25 + 0.05 = 0.30$，$P(\textrm{umbrella}) = 0.25 + 0.10 = 0.35$。

![以表格表示的联合分布 $P(X, Y)$。对一行或一列求和给出边缘分布。把一行除以其和给出条件分布，此处为 $P(Y \mid X = x_2)$。](../img/probability-joint-grid.svg)
:label:`fig_prob_joint`

若两个随机变量 $X$ 与 $Y$ 的联合分布可分解为各自边缘分布的乘积，则称它们*独立*（$X \perp Y$）：

$$P(X, Y) = P(X) P(Y).$$

相继的抛硬币是独立的，而下雨与带伞则不是（$0.25 \neq 0.30 \cdot 0.35 = 0.105$）。

## Expectation and Variance

### Expectation

离散随机变量 $X$ 的*期望*（或*均值*）是其按概率加权的平均：

$$\mathbb{E}[X] = \sum_x x \, P(X = x),$$

且对任意函数 $f$，$\mathbb{E}[f(X)] = \sum_x f(x)\,P(X = x)$。对一项以概率 $0.5$ 回报 $0\times$、以概率 $0.4$ 回报 $2\times$、以概率 $0.1$ 回报 $10\times$ 的投资，$\mathbb{E}[X] = 0.5(0) + 0.4(2) + 0.1(10) = 1.8$。对抛硬币指示变量 $X = \mathbf{1}(\textrm{heads}) \in \{0, 1\}$，$\mathbb{E}[X] = 1\cdot p + 0\cdot(1-p) = p$。

期望总是*线性的*：无论 $X$ 与 $Y$ 是否独立，$\mathbb{E}[aX + bY] = a\,\mathbb{E}[X] + b\,\mathbb{E}[Y]$ 都成立。因此，样本频率 $\hat{p} = \frac{1}{n}\sum_{i=1}^n X_i$ 满足 $\mathbb{E}[\hat{p}] = \frac{1}{n}\sum_{i=1}^n \mathbb{E}[X_i] = p$，即 $\hat{p}$ 是 $p` 的*无偏*估计量。

### Variance and Sums of Independent Variables

为度量围绕 $\mu = \mathbb{E}[X]$ 的离散程度，*方差*对偏差的平方求平均，而*标准差* $\sigma = \sqrt{\textrm{Var}(X)}$ 恢复原始单位：

$$\textrm{Var}(X) = \mathbb{E}\left[(X - \mu)^2\right] = \mathbb{E}[X^2] - \mu^2, \qquad \textrm{Var}(aX + b) = a^2\,\textrm{Var}(X).$$

对我们的投资，$\mathbb{E}[X^2] = 0.5(0) + 0.4(4) + 0.1(100) = 11.6$，因此 $\textrm{Var}(X) = 11.6 - 1.8^2 = 8.36$（$\sigma \approx 2.9$）。对单个抛硬币指示变量 $X \in \{0, 1\}$，$X^2 = X$，故 $\textrm{Var}(X) = p - p^2 = p(1 - p)$，在 $p = 0.5$ 时达到最大值 $1/4$。当像 :numref:`sec_pandas` 中那样从 $n$ 个观测围绕其样本均值估计方差时，除以 $n - 1$（*Bessel 校正*）补偿了除以 $n$ 带来的轻微向下偏倚。

对两个随机变量之和，展开 $\mathbb{E}[(X - \mu_X + Y - \mu_Y)^2]$ 给出

$$
\begin{aligned}
\textrm{Var}(X + Y) &= \textrm{Var}(X) + \textrm{Var}(Y) + 2\,\textrm{Cov}(X, Y), \\
\textrm{Cov}(X, Y) &= \mathbb{E}\left[(X - \mu_X)(Y - \mu_Y)\right],
\end{aligned}
$$

其中*协方差* $\textrm{Cov}(X, Y)$ 与无量纲的*相关系数* $\rho = \textrm{Cov}(X, Y)/(\sigma_X\sigma_Y) \in [-1, 1]$ 度量线性协同变动（:numref:`fig_prob_covariance`）。更一般地，对均值为 $\boldsymbol{\mu} = \mathbb{E}[\mathbf{x}]$ 的随机向量 $\mathbf{x} \in \mathbb{R}^d$，收集所有两两协方差 $\Sigma_{ij} = \textrm{Cov}(x_i, x_j)$ 即构成对称的 $d \times d$ *协方差矩阵* $\boldsymbol{\Sigma} = \mathbb{E}[(\mathbf{x}-\boldsymbol{\mu})(\mathbf{x}-\boldsymbol{\mu})^\top]$，而任何线性组合 $\mathbf{v}^\top\mathbf{x}$ 的方差为 $\textrm{Var}(\mathbf{v}^\top\mathbf{x}) = \mathbf{v}^\top\boldsymbol{\Sigma}\mathbf{v}$。

![三对随机变量的样本，协方差分别为正、近零和负。](../img/probability-covariance.svg)
:label:`fig_prob_covariance`

当 $X$ 与 $Y` *独立*时，其期望可分解，故 $\textrm{Cov}(X, Y) = \mathbb{E}[X - \mu_X]\mathbb{E}[Y - \mu_Y] = 0`，且**独立变量的方差相加**：

$$\textrm{Var}(X + Y) = \textrm{Var}(X) + \textrm{Var}(Y).$$

但零协方差并不意味着独立：若 $X$ 以等概率取 $-1, 0, +1`，且 `$Y = X^2$，则 $Y$ 完全由 $X$ 决定，但由对称性 $\mathbb{E}[X] = 0$、$\mathbb{E}[XY] = \mathbb{E}[X^3] = 0$，故 $\textrm{Cov}(X, Y) = 0$。

## Estimation Error

### The Standard Error of a Frequency

由于 $n$ 次独立抛硬币各具方差 $p(1 - p)$，其和的方差为 $np(1 - p)$，而除以 $n$ 使方差缩为 $1/n^2$ 倍：

$$\textrm{Var}(\hat{p}) = \frac{p(1-p)}{n}.$$
:eqlabel:`eq_prob_var_phat`

开平方即得 $\hat{p}$ 的*标准误差*：$\sqrt{p(1-p)/n}$，对公平硬币（$p = 0.5$）为 $0.5/\sqrt{n}$（$n = 100$ 时为 $0.05$；$n = 10{,}000$ 时为 $0.005$）。由于 $1/\sqrt{n}$ 的速率，要把误差减半需要 $4\times$ 的数据。更一般地，任何 $n$ 个方差为 $\sigma^2$ 的独立抽样的平均，其标准误差为 $\sigma/\sqrt{n}$。在每个 $n \in \{10, 100, 1000, 10000\}$ 处模拟 $1000$ 次重复，证实了斜率为 $-1/2$ 的 $0.5/\sqrt{n}$ 直线：

```{.python .input #probability-a-simple-example-tossing-coins-6}
%%tab mxnet
ns = [10, 100, 1000, 10000]
stds = [float((mnp.random.uniform(size=(1000, n)) < 0.5)
              .astype(mnp.float32).mean(axis=1).std()) for n in ns]
d2l.plot(ns, [stds, [0.5 / n ** 0.5 for n in ns]], 'tosses n',
         'std of frequency', legend=['simulation', r'$0.5/\sqrt{n}$'],
         xscale='log', yscale='log', fmts=('o', '-'))
```

```{.python .input #probability-a-simple-example-tossing-coins-6}
%%tab pytorch
ns = [10, 100, 1000, 10000]
stds = [float((torch.rand(1000, n) < 0.5).to(torch.float32)
              .mean(dim=1).std()) for n in ns]
d2l.plot(ns, [stds, [0.5 / n ** 0.5 for n in ns]], 'tosses n',
         'std of frequency', legend=['simulation', r'$0.5/\sqrt{n}$'],
         xscale='log', yscale='log', fmts=('o', '-'))
```

```{.python .input #probability-a-simple-example-tossing-coins-6}
%%tab tensorflow
ns = [10, 100, 1000, 10000]
stds = [float(tf.math.reduce_std(tf.reduce_mean(
    tf.cast(tf.random.uniform((1000, n)) < 0.5, tf.float32), axis=1)))
    for n in ns]
d2l.plot(ns, [stds, [0.5 / n ** 0.5 for n in ns]], 'tosses n',
         'std of frequency', legend=['simulation', r'$0.5/\sqrt{n}$'],
         xscale='log', yscale='log', fmts=('o', '-'))
```

```{.python .input #probability-a-simple-example-tossing-coins-6}
%%tab jax
ns = [10, 100, 1000, 10000]
key, *subkeys = jax.random.split(key, len(ns) + 1)
stds = [float((jax.random.uniform(k, (1000, n)) < 0.5).mean(axis=1).std())
        for k, n in zip(subkeys, ns)]
d2l.plot(ns, [stds, [0.5 / n ** 0.5 for n in ns]], 'tosses n',
         'std of frequency', legend=['simulation', r'$0.5/\sqrt{n}$'],
         xscale='log', yscale='log', fmts=('o', '-'))
```

### Testing for Bias and Uncertainty

现在我们可以回答硬币问题了。在 $100$ 次投掷中，$\hat{p} = 0.56$ 距 $0.5$ 有 $0.06 / 0.05 = 1.2$ 个标准误差；在 $10{,}000$ 次投掷中，同样的频率 $\hat{p} = 0.56$（$5{,}600$ 次正面）则相差 $0.06 / 0.005 = 12$ 个标准误差。模拟 $1000$ 次公平硬币实验可以显示公平硬币偏离这么远的频率（估计 *p 值*）：

```{.python .input #probability-is-the-coin-biased}
%%tab mxnet
def fraction_as_far(heads, n, num_experiments=1000):
    """Fraction of fair-coin experiments at least as far from n/2 as heads."""
    tosses = mnp.random.uniform(size=(num_experiments, n)) < 0.5
    counts = tosses.astype(mnp.float32).sum(axis=1)
    return (mnp.abs(counts - n / 2) >= abs(heads - n / 2)).mean()

fraction_as_far(56, 100), fraction_as_far(5600, 10000)
```

```{.python .input #probability-is-the-coin-biased}
%%tab pytorch
def fraction_as_far(heads, n, num_experiments=1000):
    """Fraction of fair-coin experiments at least as far from n/2 as heads."""
    counts = (torch.rand(num_experiments, n) < 0.5).sum(dim=1)
    far = (counts - n / 2).abs() >= abs(heads - n / 2)
    return far.to(torch.float32).mean()

fraction_as_far(56, 100), fraction_as_far(5600, 10000)
```

```{.python .input #probability-is-the-coin-biased}
%%tab tensorflow
def fraction_as_far(heads, n, num_experiments=1000):
    """Fraction of fair-coin experiments at least as far from n/2 as heads."""
    tosses = tf.random.uniform((num_experiments, n)) < 0.5
    counts = tf.reduce_sum(tf.cast(tosses, tf.float32), axis=1)
    far = tf.abs(counts - n / 2) >= abs(heads - n / 2)
    return tf.reduce_mean(tf.cast(far, tf.float64))  # no float32 print noise

float(fraction_as_far(56, 100)), float(fraction_as_far(5600, 10000))
```

```{.python .input #probability-is-the-coin-biased}
%%tab jax
def fraction_as_far(key, heads, n, num_experiments=1000):
    """Fraction of fair-coin experiments at least as far from n/2 as heads."""
    counts = (jax.random.uniform(key, (num_experiments, n)) < 0.5).sum(axis=1)
    far = jnp.abs(counts - n / 2) >= abs(heads - n / 2)
    return far.sum().item() / num_experiments

key, k1, k2 = jax.random.split(key, 3)
fraction_as_far(k1, 56, 100), fraction_as_far(k2, 5600, 10000)
```

在公平硬币的 100 次投掷中，大约四分之一的运行会偏离 $6$ 次或更多，因此 $56/100` 并非有偏的证据；而 $1000` 次公平的 10,000 次投掷运行中，没有一次接近 $5{,}600$。两个一般性定理量化了这些尾部概率：*切比雪夫不等式*（:numref:`sec_mdl-random_variables`）保证对任何方差有限的分布有 $P(|X - \mu| \geq k\sigma) \leq 1/k^2$；*中心极限定理*（:numref:`sec_mdl-distributions`）则表明独立抽样的平均趋近于高斯钟形曲线，约 $95\%$ 的时间落在 $2$ 个标准误差之内。同样的算术支配着模型评估：真实准确率为 $0.9` 的分类器在单个 `$256$ 张图像的小批次上标准误差为 $\sqrt{0.9 \cdot 0.1 / 256} \approx 0.019$（因此 $\pm 2\%$ 的波动只是普通噪声），而在 $10{,}000$ 张图像的测试集上为 $0.003$。

最后注意：收集更多数据会缩小*认知不确定性*（关于模型参数 $p$ 的不确定性，按 $1/\sqrt{n}$ 衰减），但永远不会减少*偶然不确定性*（下一次抛硬币本身固有的 50/50 随机性，或一张本质上有歧义的图像）:cite:`Der-Kiureghian.Ditlevsen.2009`。

## Conditional Probability

### Conditioning, Bayes' Theorem, and Conditional Independence

把注意力限制在 $X = x$（$P(X = x) > 0$）的结果上并重新归一化，即定义了在 $X = x$ 条件下 $Y = y$ 的*条件概率*：

$$P(Y = y \mid X = x) = \frac{P(X = x, Y = y)}{P(X = x)} \quad \Longrightarrow \quad P(X, Y) = P(Y \mid X) P(X).$$

在我们的天气表中，以下雨为条件把雨那一行 $(0.25, 0.05)$ 按比例 $0.30$ 重缩放，得到 $P(\textrm{umbrella} \mid \textrm{rain}) = 0.25/0.30 \approx 0.83$（相比之下，无条件时为 $0.35$）。把联合概率按两种顺序写出，$P(X, Y) = P(Y \mid X)P(X) = P(X \mid Y)P(Y)$，再除以 $P(Y) = \sum_x P(Y \mid X = x)P(X = x)$，即得*贝叶斯定理* :cite:`Bayes.1763`：

$$P(X \mid Y) = \frac{P(Y \mid X) P(X)}{P(Y)}.$$

对假设 $H$ 与观测数据 $D$，贝叶斯定理经由*似然* $P(D \mid H)$ 与证据 $P(D)$ 更新*先验* $P(H)$，产生*后验* $P(H \mid D) \propto P(D \mid H)P(H)$。

若 $P(X, Y \mid Z) = P(X \mid Z)P(Y \mid Z)$，则称 $X$ 与 $Y` 在给定 `$Z$ 时*条件独立*（$X \perp Y \mid Z$）。条件化既可能消除依赖，也可能引入依赖（:numref:`fig_prob_explaining_away`）：观测*共同原因* $Z$（如孩子的年龄）会消除鞋码与阅读水平之间的相关性；在*马尔可夫链* $X \to Y \to Z$ 中观测当前状态 $Y` 会使过去的 `$X$ 与未来的 $Z$ 独立；反之，以*共同结果* $Z` 为条件（*解释掉*，explaining away）会把两个独立的原因耦合起来——例如，得知住院病人有一处骨折会降低他因肺癌入院的概率。

![条件化改变依赖关系。共同原因 $Z$ 使 $X$ 与 $Y$ 相关，观测 $Z$ 后这种相关性消失。在链中，给定 $Y$ 时 $X$ 与 $Z$ 独立。共同结果 $Z$ 一旦被观测，就使其独立的原因相互关联。](../img/probability-explaining-away.svg)
:label:`fig_prob_explaining_away`

### Example: Diagnostic Testing
:label:`subsec_probability_hiv_app`

设想一位病人接受 HIV 筛查测试 $D_1 \in \{0, 1\}$，其真实 HIV 状态为 $H \in \{0, 1\}$。该测试灵敏度为 $100\%$，假阳性率为 $1\%$：

| $P(D_1 \mid H)$ | $H=1$ (HIV) | $H=0$ (healthy) |
|:--|--:|--:|
| test positive, $D_1 = 1$ | 1.00 | 0.01 |
| test negative, $D_1 = 0$ | 0.00 | 0.99 |

若人群患病率为 $P(H = 1) = 0.0015$（$P(H = 0) = 0.9985$），且病人检测为阳性（$D_1 = 1$），边缘化给出 $P(D_1 = 1) = 0.01(0.9985) + 1(0.0015) = 0.011485$，贝叶斯定理给出

$$P(H = 1 \mid D_1 = 1) = \frac{P(D_1=1 \mid H=1) P(H=1)}{P(D_1=1)} = \frac{0.0015}{0.011485} = 0.1306.$$

在 $10{,}000$ 人中（:numref:`fig_prob_natural_freq`），全部 $15$ 名感染者检测为阳性，但 $9{,}985$ 名健康人中也有 $1\%$（约 $100$ 例假警报）为阳性，因此阳性结果中只有 $15 / 115 \approx 13\%$ 真正感染。

![对 10,000 人施加的 HIV 检测。15 名感染者检测为阳性，9,985 名健康人中约有 100 人也为阳性，因此约 115 个阳性结果中只有 15 个是正确的。](../img/probability-natural-frequencies.svg)
:label:`fig_prob_natural_freq`

现在假设后续检测 $D_2$（$P(D_2 = 1 \mid H = 1) = 0.98$，假阳性率 $P(D_2 = 1 \mid H = 0) = 0.03$）也呈阳性。假设 $D_1$ 与 $D_2` 在给定 `$H$ 时条件独立，则联合假阳性率降为 $0.01 \cdot 0.03 = 0.0003$，而灵敏度为 $1 \cdot 0.98 = 0.98$。边缘化给出 $P(D_1 = 1, D_2 = 1) = 0.0003(0.9985) + 0.98(0.0015) = 0.00176955$，贝叶斯定理把感染的后验概率（:numref:`fig_prob_update`）提高到

$$P(H = 1 \mid D_1 = 1, D_2 = 1) = \frac{0.98 \cdot 0.0015}{0.00176955} = 0.8307.$$

模拟两百万个虚拟病人，得到的经验比例约为 $0.82\text{--}0.83`；在约 `$3{,}500` 名双重阳性的病人中，它与精确值 `$0.8307$ 相差不到两个 $\pm 0.006$ 的标准误差（$\sqrt{0.83 \cdot 0.17 / 3500}$）。

![病人患有 HIV 的概率：先验、一次阳性检测之后，以及两次条件独立的阳性检测之后。](../img/probability-bayes-update.svg)
:label:`fig_prob_update`

```{.python .input #probability-worked-example-hiv-testing-1}
%%tab mxnet
n = 2000000
H = mnp.random.uniform(size=n) < 0.0015
D1 = mnp.random.uniform(size=n) < mnp.where(H, 1.00, 0.01)
D2 = mnp.random.uniform(size=n) < mnp.where(H, 0.98, 0.03)
H[D1 & D2].astype(mnp.float32).mean()  # Exact value: 0.8307
```

```{.python .input #probability-worked-example-hiv-testing-1}
%%tab pytorch
n = 2000000
H = torch.rand(n) < 0.0015
D1 = torch.rand(n) < torch.where(H, 1.00, 0.01)
D2 = torch.rand(n) < torch.where(H, 0.98, 0.03)
H[D1 & D2].to(torch.float32).mean()  # Exact value: 0.8307
```

```{.python .input #probability-worked-example-hiv-testing-1}
%%tab tensorflow
n = 2000000
H = tf.random.uniform((n,)) < 0.0015
D1 = tf.random.uniform((n,)) < tf.where(H, 1.00, 0.01)
D2 = tf.random.uniform((n,)) < tf.where(H, 0.98, 0.03)
fraction = tf.reduce_mean(tf.cast(H[D1 & D2], tf.float32))
round(float(fraction), 4)  # Exact value: 0.8307
```

```{.python .input #probability-worked-example-hiv-testing-1}
%%tab jax
n = 2000000
key, k1, k2, k3 = jax.random.split(key, 4)
H = jax.random.uniform(k1, (n,)) < 0.0015
D1 = jax.random.uniform(k2, (n,)) < jnp.where(H, 1.00, 0.01)
D2 = jax.random.uniform(k3, (n,)) < jnp.where(H, 0.98, 0.03)
H[D1 & D2].mean()  # Exact value: 0.8307
```

## Summary

概率从模型出发向前推理结果的似然，而统计从观测数据出发向后推理以推断底层过程的性质。以柯尔莫哥洛夫三条公理为基础，联合分布 $P(X, Y)$ 通过对变量求和做边缘化，并在变量独立时分解为 $P(X)P(Y)$。期望 $\mathbb{E}[X]$ 总是线性的，而方差 $\textrm{Var}(X) = \mathbb{E}[(X-\mu)^2]$ 对独立变量相加，从而 $n$ 个独立抽样的平均具有标准误差 $\sigma/\sqrt{n}$：以标准误差为单位度量偏差，就能看出为什么 $56/100$ 次正面（$1.2$ 个标准误差）只是寻常的偶然，而 $5{,}600/10{,}000$（$12$ 个标准误差）是决定性的，以及为什么收集更多数据按 $1/\sqrt{n}$ 缩小*认知*不确定性而*偶然*不确定性不变。最后，贝叶斯定理 $P(H \mid D) = P(D \mid H)P(H)/P(D)$ 依据证据更新先验信念，解释了为什么对一种罕见疾病（患病率 $0.15\%$、假阳性率 $1\%$）的单次阳性检测只给出 $13.1\%$ 的后验，直到第二次条件独立的检测把它提高到 $83.1\%$。

## Exercises

1. **Portfolio return and risk.** 假设你管理一个由 $n$ 只股票组成的投资组合，其收益 $\mathbf{s} \in \mathbb{R}^n$ 是随机的，均值为 $\boldsymbol{\mu} = \mathbb{E}[\mathbf{s}]$，协方差矩阵为 $\boldsymbol{\Sigma}$。你把资本的比例 $\alpha_i \geq 0$ 投资于第 $i$ 只股票，且 $\sum_i \alpha_i = 1$。
    1. 计算组合 $\boldsymbol{\alpha}$ 的期望收益与收益方差。
    1. 假设每只股票的方差为 $\sigma^2$，且每对不同的股票之间的相关系数为 $\rho \geq 0`。计算等权组合 `$\alpha_i = 1/n$ 的方差及其在 $n \to \infty$ 时的极限。把 $\rho = 0$ 的情形与 :eqref:`eq_prob_var_phat` 比较。
    1. （选做。）把"在方差约束于上界的前提下最大化期望收益"表述为一个优化问题。这就是 [Markowitz 投资组合](https://en.wikipedia.org/wiki/Markowitz_model)问题 :cite:`Markowitz.1952`。此类约束问题的方法见 :numref:`sec_mdl-constrained-optimization-duality`。

1. [code] **Chebyshev for the coin-toss estimator.**
   :eqref:`eq_prob_var_phat` 给出 $n$ 次投掷后正面频率 $\hat{p}$ 的方差。
    1. 对公平硬币与 $n = 100$，用切比雪夫不等式给出 $P(|\hat{p} - p| \geq 0.1)$ 的界。
    1. 通过模拟 $10{,}000$ 次重复的 100 次投掷估计同一概率，与该界比较，并解释差距。
    1. 确定切比雪夫不等式需要多少次投掷才能对公平硬币保证 $P(|\hat{p} - p| \geq 0.01) \leq 0.05$，并与标准误差 $\sqrt{p(1-p)/n}$ 本身等于 $0.01$ 时的 $n$ 比较。

1. **Comparing two classifiers.** ● 两个分类器在同一个 $n = 10{,}000$ 张图像的测试集上评估。分类器 A 正确标注了 9,050 张，分类器 B 正确标注了 9,000 张。把测试图像视为独立抽样。
    1. 计算各自准确率的标准误差。
    1. 假设两个准确率相互独立，计算它们之差的标准误差。$0.005$ 的差异与噪声相比大吗？
    1. 两个准确率是在同一批图像上度量的，因此并不独立。假设两个分类器在 300 张图像上不一致，其中 A 对 175 张、B 对 125 张。对图像 $i$，令 $Z_i = 1$（只有 A 对）、$Z_i = -1$（只有 B 对）、否则 $Z_i = 0`，于是准确率之差就是 `$Z_i$ 的平均。计算该平均的标准误差，并与上一问的答案比较。
    1. 用 $\textrm{Var}(X - Y) = \textrm{Var}(X) + \textrm{Var}(Y) - 2\,\textrm{Cov}(X, Y)$解释这一差异。两个分类器在同一图像上的正确性之间的协方差取什么符号，为什么？

1. **Factorizing a chain.** 设 $X$、$Y$、$Z$ 为随机变量，且 $Z$ 在给定 $Y$ 时与 $X` 条件独立，如 :numref:`fig_prob_explaining_away` 的链式结构。
    1. 把联合概率 $P(X, Y, Z)$ 写成每个因子至多涉及两个变量的乘积。
    1. 推广到序列 $X_1, \ldots, X_T$，其中每个 $X_t$ 只通过 $X_{t-1}$ 依赖更早的变量。若每个 $X_t$ 取 $k$ 个值，与 $T$ 个此类变量的任意联合分布相比，指定该联合分布需要多少个数？

1. **Conditioning on a common effect.** 抛两枚独立的公平硬币，令 $X, Y \in \{0, 1\}$ 分别指示各自正面朝上。令 $Z = \max(X, Y)$ 指示至少一枚正面朝上。计算 $P(X = 1)$、$P(X = 1 \mid Z = 1)$ 与 $P(X = 1 \mid Z = 1, Y = 1)$。用这些值判断 $X$ 与 $Y` 在给定 `$Z = 1` 时是否条件独立，并把第二个值到第三个值的变化与 :numref:`fig_prob_explaining_away` 联系起来。

1. **A second, correlated test.** ● 重新审视 :numref:`subsec_probability_hiv_app`，这次有两个新检测，它们对 HIV 感染者条件独立，但对健康人不是。任一检测单独的假阳性率为 10%、假阴性率为 1%：

   $$P(D_i = 1 \mid H = 0) = 0.1, \quad P(D_i = 0 \mid H = 1) = 0.01 \quad \textrm{for } i = 1, 2.$$

   对 $H = 1`，联合分布分解为 `$P(D_1, D_2 \mid H = 1) = P(D_1 \mid H = 1)\, P(D_2 \mid H = 1)$。对 $H = 0`，两个结果通过 `$P(D_1 = D_2 = 1 \mid H = 0) = 0.02$ 耦合。基线概率仍为 $P(H = 1) = 0.0015$。
    1. 写出给定 $H = 0$ 时 $D_1$ 与 $D_2$ 的联合概率表。
    1. 在第一次检测为阳性之后、第二次检测尚未进行时，推导病人患有 HIV 的概率。
    1. 在两次检测都为阳性之后，推导病人患有 HIV 的概率。
    1. 对在给定 $H = 0$ 时也条件独立的检测重复上述计算，并解释两个后验为何不同。

1. **A defense lawyer's statistics.** 一名嫌疑人曾有虐待其现已遇害妻子的记录。他的律师辩称，统计上每一千名虐待妻子者中只有一人后来谋杀妻子，因此虐待记录是微弱的证据，陪审团应判无罪。记 $M$ 为"嫌疑人谋杀了妻子"、$K` 为"其妻子被杀"、`$B$ 为"他有虐待她的记录"。
    1. 用这些记号表达律师的"千分之一"数字与有罪的后验概率，并指出律师把哪个概率混淆成了哪个。
    1. 假设在律师统计所涵盖的时间跨度内，一名被虐待的妻子以概率 $10^{-5}$ 被其丈夫以外的人谋杀。计算有罪的后验概率，并与律师的数字比较。

    *Adapted from MIT 18.05,
    [problem set 7](https://ocw.mit.edu/courses/18-05-introduction-to-probability-and-statistics-spring-2022/mit18_05_s22_pset07_sol.pdf),
    Problem 4.*

:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/36)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/37)
:end_tab:

:begin_tab:`tensorflow`
[Discussions](https://d2l.discourse.group/t/198)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/17971)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §1.6]{.kicker}

Probability and Statistics: Reasoning Under Uncertainty in Machine Learning<br>**偶然 vs. 认知不确定性 · 分布与条件化 · 贝叶斯定理 · 期望与协方差 · $\sigma/\sqrt{n}$ 误差线**
:::
:::

::: {.slide title="Why Probability and Statistics Are the Language of Machine Learning"}
[Motivation]{.kicker}

::: {.cols .vc}
::: {.col}
- **Calibrated predictions & losses:** Softmax outputs $P(Y \mid \mathbf{x})$ quantify predictive risk; cross-entropy and MSE arise directly from maximum likelihood $P(\mathcal{D} \mid \mathbf{w})$.
- **Monte Carlo training & evaluation:** Minibatch SGD estimates $\nabla \mathbb{E}[\ell]$ from $B = 256$ examples, while standard errors $\sigma/\sqrt{n}$ separate true gains from test-set noise.
- **Forward vs. inverse duality:** Probability predicts data from known $\boldsymbol{\theta}$; statistics infers $\hat{\boldsymbol{\theta}}$ and error bars from data $\mathcal{D}$.
:::

::: {.col .fig .big}
@fig:probability-forward-inverse
:::
:::
:::

::: {.slide title="Two Sources of Uncertainty: Aleatoric vs. Epistemic"}
[Taxonomy of Uncertainty]{.kicker}

::: {.cols .vc}
::: {.col}
- **Data (aleatoric) uncertainty — *irreducible*:** Intrinsic randomness or ambiguity in the observation itself.
  - Even when we know a coin is fair ($p = 0.5$), the next toss is still 50/50.
  - A blurry $28 \times 28$ Fashion-MNIST image that humans split 60/40 between *pullover* and *coat* stays ambiguous no matter how many training images we collect.
- **Model (epistemic) uncertainty — *reducible*:** Ignorance about true parameters ($p$ or weights $\mathbf{w}$) due to finite sample size $n$.
  - Shrinks at rate **$1/\sqrt{n}$** as we collect more data.
:::

::: {.col .fig .big}
@fig:probability-uncertainty
:::
:::
:::

::: {.slide title="Sampling and Empirical Frequencies"}
[From Models to Data]{.kicker}

Drawing realizations from a distribution $P$ is called **sampling**. For $n$ independent tosses of a fair coin with $P = (0.5, 0.5)$, the count vector follows a **multinomial distribution**:

::: {.cols .vc}
::: {.col}
- Dividing observed counts by $n$ gives the empirical **frequency** $\hat{P}_n = \textrm{counts}/n$, an estimator of the true probability $P = (0.5, 0.5)$.
- In a single $100$-toss trial, counts routinely deviate from $(50, 50)$ by several heads:

@probability-a-simple-example-tossing-coins-2
:::

::: {.col}
- Across five independent $100$-toss experiments, $\hat{p}_n$ fluctuates noticeably around $0.50$ (whereas at $n = 10{,}000$, fluctuations tighten tenfold to $\approx \pm 0.005$):

@probability-a-simple-example-tossing-coins-3
:::
:::
:::

::: {.slide title="The Law of Large Numbers: Convergence of Running Frequencies"}
[Asymptotic Consistency]{.kicker}

::: {.cols .vc}
::: {.col}
- Tracking the running frequency $\hat{p}_n = \frac{1}{n}\sum_{i=1}^n X_i$ after every toss $n = 1, 2, \ldots, 10{,}000$ via `cumsum` illustrates the **Law of Large Numbers (LLN)**:
  $$\hat{p}_n = \frac{1}{n}\sum_{i=1}^n X_i \xrightarrow{n \to \infty} p = 0.5$$
- Early swings at $n < 100$ are wide, but as $n \to 10{,}000$, the empirical curve locks onto $P(\textrm{heads}) = 0.5$.

::: {.d2l-note}
**The missing piece:** The LLN guarantees *eventual* convergence as $n \to \infty$, but does not tell us **how fast** estimation error shrinks at finite $n$.
:::
:::

::: {.col .fig .big}
@!probability-a-simple-example-tossing-coins-5
:::
:::
:::

::: {.slide title="How Fast Do Empirical Estimates Converge? The 1/√n Envelope"}
[Rate of Convergence]{.kicker}

::: {.cols .vc}
::: {.col}
- Simulating $1{,}000$ experiments at each sample size $n \in \{10, 100, 1{,}000, 10{,}000\}$ reveals a straight line of **slope $-1/2$** on a log–log plot:
  $$\textrm{std}(\hat{p}_n) = \frac{0.5}{\sqrt{n}}$$
- **The quadratic cost of precision:**
  - Shrinking error by **$2\times$** requires **$4\times$** more evaluation examples.
  - Shrinking error by **$10\times$** requires **$100\times$** more examples ($n = 100 \to \pm 5\%$; $n = 10{,}000 \to \pm 0.5\%$).
- To derive this $1/\sqrt{n}$ law from first principles, we formalize events, random variables, expectation, and variance.
:::

::: {.col .fig .big}
@!probability-a-simple-example-tossing-coins-6
:::
:::
:::

::: {.slide title="Sample Spaces, Events, and Kolmogorov's Axioms"}
[概率的基础]{.kicker}

::: {.cols .vc}
::: {.col}
- 随机实验有一个由所有可能结果组成的**样本空间** $\mathcal{S}$；**事件**是任一子集 $\mathcal{A} \subseteq \mathcal{S}$。
- **柯尔莫哥洛夫三公理**（1933）：
  1. **非负性：** 对每个 $\mathcal{A} \subseteq \mathcal{S}$ 有 $P(\mathcal{A}) \ge 0$。
  2. **归一化：** $P(\mathcal{S}) = 1$（且 $P(\emptyset) = 0$）。
  3. **可加性：** 对互斥事件（$\mathcal{A}_i \cap \mathcal{A}_j = \emptyset$），$P(\bigcup_i \mathcal{A}_i) = \sum_i P(\mathcal{A}_i)$。
- **补集（$P(\mathcal{A}^\complement) = 1 - P(\mathcal{A})$）与容斥：**
  $$P(\mathcal{A} \cup \mathcal{B}) = P(\mathcal{A}) + P(\mathcal{B}) - P(\mathcal{A} \cap \mathcal{B})$$
:::

::: {.col .fig}
@fig:probability-venn

*掷骰子（$\mathcal{S} = \{1,\ldots,6\}$）：* 对 $\mathcal{A} = \{2, 4, 6\}$（偶数）与 $\mathcal{B} = \{5, 6\}$（$\ge 5$），$\mathcal{A} \cap \mathcal{B} = \{6\}$，故 $P(\mathcal{A} \cup \mathcal{B}) = \frac{3}{6} + \frac{2}{6} - \frac{1}{6} = \frac{2}{3}$。
:::
:::
:::

::: {.slide title="Discrete vs. Continuous Random Variables"}
[随机变量与分布]{.kicker}

::: {.cols .vc}
::: {.col}
- **随机变量** $X: \mathcal{S} \to \mathbb{R}$ 把结果映射为数值（例如把 $2^{100}$ 个硬币序列映射到 $\{0, \ldots, 100\}$ 个正面）。
- **离散（概率质量函数）：** 给单个值分派质量 $P(X = v) \ge 0$，且 $\sum_v P(X = v) = 1$（如类别或词表词元上的 softmax）。
- **连续（概率密度函数）：** 由密度 $p(x) \ge 0` 描述，概率是**曲线下的面积**：
  $$P(a \le X \le b) = \int_a^b p(x)\,dx, \quad \int_{-\infty}^{\infty} p(x)\,dx = 1$$
  注意：$p(x)$ 可以超过 $1$，而 $P(X = x)$ 在任何单点都为 $0$。
:::

::: {.col .fig .big}
@fig:probability-density
:::
:::
:::

::: {.slide title="Joint, Marginal, and Conditional Probability"}
[和法则与乘积法则]{.kicker}

::: {.cols .vc}
::: {.col}
- **联合分布 $P(X = x, Y = y)$：** $X = x$ 与 $Y = y$ 同时发生的概率（一个条目之和为 $1$ 的二维表）。
- **和法则（边缘化）：** 沿一个轴对讨厌变量或隐变量求和（`sum(axis=1)`）：
  $$P(X = x) = \sum_y P(X = x, Y = y)$$
- **条件化与乘积（链式）法则：** 限制到行 $X = x` 并按 `$P(X = x)$ 重新归一化：
  $$P(Y \mid X) = \frac{P(X, Y)}{P(X)} \iff P(X, Y) = P(Y \mid X)\,P(X)$$
  迭代乘积法则可分解自回归语言模型：$P(x_1, \ldots, x_T) = \prod_{t=1}^T P(x_t \mid x_{<t})$。
:::

::: {.col .fig}
@fig:probability-joint-grid
:::
:::
:::

::: {.slide title="Bayes' Theorem: Reversing Conditioning"}
[逆概率]{.kicker}

::: {.cols .vc}
::: {.col}
- 把联合分布按两种顺序写出，$P(H, D) = P(D \mid H)P(H) = P(H \mid D)P(D)$，再除以 $P(D)$，即得**贝叶斯定理**：
  $$P(H \mid D) = \frac{P(D \mid H)\,P(H)}{P(D)} = \frac{\textrm{似然} \times \textrm{先验}}{\textrm{证据}}$$
  其中 $P(D) = \sum_h P(D \mid H = h)\,P(H = h)$ 把后验在所有假设上归一化。
- **正向模型 $\to$ 逆向推断：** 生成模型规定隐藏原因或标签 $H` 如何产生观测特征或检测结果 `$D$（$P(D \mid H)$）；贝叶斯定理将其求逆以推断 $P(H \mid D)$。
:::

::: {.col .fig}
@fig:probability-bayes-update
:::
:::
:::

::: {.slide title="Dependence, Independence, and 'Explaining Away'"}
[图结构与条件化]{.kicker}

::: {.cols .vc}
::: {.col}
- **边缘独立（$X \perp Y$）：** $P(X, Y) = P(X)P(Y)$。
- **条件独立（$X \perp Y \mid Z$）：** $P(X, Y \mid Z) = P(X \mid Z)P(Y \mid Z)$。条件化可能*破坏*或*创造*依赖：
  1. **共同原因（$X \leftarrow Z \to Y$）：** 边缘上相关，但一旦观测到共同原因 $Z$ 即独立。
  2. **马尔可夫链（$X \to Y \to Z$）：** 给定当前 $Y$，过去的 $X$ 与未来的 $Z$ 独立。
  3. **共同结果（$X \to Z \leftarrow Y$，*解释掉*）：** 一旦观测到共同结果 $Z = 1`（湿草地），独立的原因（雨 $\perp$ 洒水器）便成为**负相关**。
:::

::: {.col .fig}
@fig:probability-explaining-away
:::
:::
:::

::: {.slide title="Expectation: Center of Mass and Unbiased Estimators"}
[一阶矩]{.kicker}

::: {.cols .vc}
::: {.col}
- **期望**（均值 $\mu = \mathbb{E}[X]$）是按概率加权的重心：
  $$\mathbb{E}[X] = \sum_x x\,P(X = x), \qquad \mathbb{E}[f(X)] = \sum_x f(x)\,P(X = x)$$
- *示例：* 投资回报 $0.5(0) + 0.4(2) + 0.1(10) = 1.8$；伯努利指示变量 $X \in \{0, 1\}$ 的 $\mathbb{E}[X] = p$。
- **期望的线性性（恒成立，即使 $X, Y$ 相关）：**
  $$\mathbb{E}[aX + bY] = a\,\mathbb{E}[X] + b\,\mathbb{E}[Y]$$
  因此 $\mathbb{E}[\hat{p}_n] = \frac{1}{n}\sum_{i=1}^n \mathbb{E}[X_i] = p`：样本频率与小批量 SGD 梯度都是**无偏**估计量。
:::

::: {.col .fig}
@fig:probability-expectation
:::
:::
:::

::: {.slide title="Variance and Standard Deviation: Measuring Spread"}
[二阶中心矩]{.kicker}

::: {.cols .vc}
::: {.col}
- **方差**度量围绕 $\mu = \mathbb{E}[X]$ 的期望平方偏差；**标准差** $\sigma = \sqrt{\mathrm{Var}(X)}` 恢复 `$X$ 的原始单位：
  $$\mathrm{Var}(X) = \mathbb{E}\!\left[(X - \mu)^2\right] = \mathbb{E}[X^2] - (\mathbb{E}[X])^2$$
- **平移不变与二次缩放：** $\mathrm{Var}(aX + b) = a^2\,\mathrm{Var}(X)$。
- *投资回报：* $\mathbb{E}[X^2] = 0.5(0) + 0.4(4) + 0.1(100) = 11.6$，故 $\mathrm{Var}(X) = 11.6 - 1.8^2 = 8.36$（$\sigma \approx 2.9$）。
- *伯努利指示变量 $X \in \{0, 1\}$：* 由于 $X^2 = X$，$\mathrm{Var}(X) = p - p^2 = p(1 - p) \le \frac{1}{4}$（在 $p = 0.5$ 时最大）。
:::

::: {.col .fig}
@fig:probability-spread
:::
:::
:::

::: {.slide title="Covariance, Correlation, and the Variance of an Average"}
[协同变动与 $1/\sqrt{n}$ 缩放]{.kicker}

::: {.cols .vc}
::: {.col}
- **协方差与相关系数**（$\rho = \frac{\mathrm{Cov}(X, Y)}{\sigma_X \sigma_Y} \in [-1, 1]$）量化线性协同变动：
  $$\mathrm{Cov}(X, Y) = \mathbb{E}\!\left[(X - \mu_X)(Y - \mu_Y)\right]$$
- **和的方差：** 展开 $\mathbb{E}[(X - \mu_X + Y - \mu_Y)^2]$ 给出
  $$\mathrm{Var}(X + Y) = \mathrm{Var}(X) + \mathrm{Var}(Y) + 2\,\mathrm{Cov}(X, Y)$$
- **为什么平均把方差除以 $n$：** 对 $n$ 个独立抽样（$\mathrm{Cov} = 0$），方差相加（$\mathrm{Var}(\sum_{i=1}^n X_i) = n\sigma^2$），除以 $n$ 使方差缩为 $1/n^2$ 倍：
  $$\mathrm{Var}(\bar{X}_n) = \frac{\sigma^2}{n} \implies \mathrm{SE}(\bar{X}_n) = \frac{\sigma}{\sqrt{n}}$$
:::

::: {.col .fig}
@fig:probability-covariance
:::
:::
:::

::: {.slide title="Chebyshev's Inequality, the Central Limit Theorem, and Bias Testing"}
[统计显著性]{.kicker}

::: {.cols .vc}
::: {.col}
- 对公平硬币（$p = 0.5$），$\mathrm{SE}(\hat{p}_n) = \sqrt{p(1-p)/n} = 0.5/\sqrt{n}$。比较两个样本量下的 $\hat{p} = 0.56$：
  - **$56/100$ 次投掷（$\mathrm{SE} = 0.05$）：** 偏差 $0.06$ 是 **$1.2\,\mathrm{SE}$**（$p\text{-value} \approx 0.27$，寻常的偶然波动）。
  - **$5{,}600/10{,}000$ 次投掷（$\mathrm{SE} = 0.005$）：** 偏差 $0.06$ 是 **$12\,\mathrm{SE}$**（$p\text{-value} \approx 0$，决定性的有偏证据）。
- **切比雪夫不等式（任意分布）：** $P(|X - \mu| \ge k\sigma) \le 1/k^2$（$k=2$ 时尾部 $\le 25\%$）。
- **中心极限定理（平均的高斯尾部）：** $\bar{X}_n$ 落在 $\pm 1\sigma / \pm 2\sigma / \pm 3\sigma$ 内的概率为 **$68\% / 95\% / 99.7\%$**（$95\%$ 置信区间：$\hat{p} \pm 1.96\,\mathrm{SE}$）。
:::

::: {.col}
@probability-is-the-coin-biased
:::
:::
:::

::: {.slide title="Evaluating Classifiers: Minibatch Noise vs. Paired Comparisons"}
[机器学习评估与误差线]{.kicker}

::: {.cols .vc}
::: {.col}
Each test prediction is Bernoulli with $\mathrm{SE}(\hat{p}_n) = \sqrt{p(1-p)/n}$:

- **Minibatch ($n = 256$) vs. test set ($n = 10{,}000$) at $p = 0.90$:** Minibatch $\mathrm{SE} \approx \mathbf{1.9\%}$ (a $3\%$ dip is normal noise), whereas test-set $\mathrm{SE} = \mathbf{0.30\%}$.
- **Why paired evaluation on the *same* test set wins:** On $10{,}000$ shared images, $9{,}700$ agreements cancel ($\mathrm{Cov} > 0$), cutting $\mathrm{SE}(\hat{p}_A - \hat{p}_B)$ from $0.42\%$ to **$\mathbf{0.17\%}$** ($+0.5\%$ gain $= 2.9\,\mathrm{SE}$).
:::

::: {.col .fig}
@fig:probability-paired-comparison
:::
:::
:::

::: {.slide title="Worked Example: Base-Rate Neglect in Medical & Anomaly Screening"}
[贝叶斯定理实战]{.kicker}

::: {.cols .vc}
::: {.col}
- 一个针对 HIV 状态 $H \in \{0, 1\}$ 的诊断测试 $D_1 \in \{0, 1\}$ 具有 **$100\%$ 灵敏度**（$P(D_1{=}1 \mid H{=}1) = 1.00$）与 **$99\%$ 特异度**（$P(D_1{=}1 \mid H{=}0) = 0.01$），患病率为 $P(H{=}1) = 0.0015$。
- 由和法则，$P(D_1{=}1) = 1.00(0.0015) + 0.01(0.9985)$ $= 0.011485$。贝叶斯定理给出：
  $$P(H{=}1 \mid D_1{=}1) = \frac{0.0015}{0.011485} = \mathbf{0.1306} \;(13.1\%)$$
- **为什么这么低？** 在 $10{,}000$ 人中，全部 $15$ 例感染者检测为阳性，但 $9{,}985$ 名健康人的 $1\%$ 造成**约 $100$ 例假警报**（$15 / 115 \approx 13.1\%$）。
:::

::: {.col .fig}
@fig:probability-natural-frequencies
:::
:::
:::

::: {.slide title="Sequential Bayesian Updating and Correlated Evidence"}
[两阶段筛查与蒙特卡洛]{.kicker}

::: {.cols .vc}
::: {.col}
- **后续检测 $D_2$**（灵敏度 $0.98$，假阳性率 $0.03$）：在条件独立 $D_1 \perp D_2 \mid H$ 下，联合假阳性率降至 $0.01 \times 0.03 = 0.0003$：
  $$P(H{=}1 \mid D_1{=}1, D_2{=}1) = \frac{0.00147}{0.00147 + 0.00030} = \mathbf{0.8307}$$
- **相关的错误：** 如果共享的生化机制使假阳性相互耦合（$P(D_1{=}1, D_2{=}1 \mid H{=}0) > 0.0003$），假警报会成倍增加，后验随之下降（例如，联合假阳性率十倍升至 $0.003$ 时降至 $32.9\%$）。
:::

::: {.col .fig}
@fig:probability-bayes-update

@probability-worked-example-hiv-testing-1
:::
:::
:::

::: {.slide title="Concept Check: Standard Errors & Bayesian Updating"}
[检验理解]{.kicker}

用三个实际的机器学习设计问题检验你的直觉：

1. **确定测试集规模：** 你的分类器准确率为 $p \approx 0.90$。要达到标准误差 $\mathrm{SE}(\hat{p}_n) = 0.005$（$0.5\%$）需要多少测试样本 $n$？$\mathrm{SE} = 0.0025$ 呢？
2. **解释掉：** 抛两枚独立的公平硬币 $X, Y \in \{0, 1\}$，并观测到 $Z = \max(X, Y) = 1$（至少一枚正面）。$P(X = 1 \mid Z = 1)$ 是多少？随后观测到 $Y = 1` 时它如何变化？
3. **移动先验：** 如果第一次 HIV 检测（$100\%$ 灵敏度、$1\%$ 假阳性率）用于患病率为 $P(H = 1) = 0.01$（$1\%$）而非 $0.15\%$ 的高危诊所，$P(H = 1 \mid D_1 = 1)$ 是多少？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. $\sqrt{0.9 \times 0.1 / n} = 0.005 \implies n = 0.09 / 0.000025 = \mathbf{3{,}600}$ 张图像。把 $\mathrm{SE}` 减半到 `$0.0025` 需要 $4\times$ 的数据：**$\mathbf{14{,}400}$** 张图像。
2. $P(X = 1 \mid Z = 1) = \mathbf{2/3}$（在 $\{(1,0), (0,1), (1,1)\}$ 之中）。观测到 $Y = 1` 把 `$Z = 1$ *解释掉*，$P(X = 1 \mid Z = 1, Y = 1)$ 回落到 **$\mathbf{1/2}$**。
3. $P(H = 1 \mid D_1 = 1) = \frac{1.00 \times 0.01}{1.00(0.01) + 0.01(0.99)} = \frac{0.01}{0.0199} \approx \mathbf{50.3\%}$（真阳性与假阳性现在是 $1{:}1$）。
:::
:::

::: {.slide title="Summary: Probabilistic Tools and Their Deep Learning Roles"}
[要点回顾]{.kicker}

| 概念 / 法则 | 数学形式 | 缩放 / 行为 | 主要深度学习角色 |
| :--- | :--- | :--- | :--- |
| **边缘化（和法则）** | $P(X) = \sum_y P(X, Y)$ | 折叠一个轴（`sum(axis=...)`） | 对隐变量与集成求平均 |
| **链式法则（乘积法则）** | $P(X, Y) = P(Y \mid X)\,P(X)$ | 任意联合分布 $P(\mathbf{x})$ 的精确分解 | 自回归 LLM 的 $\prod_t P(x_t \mid x_{<t})$ |
| **贝叶斯定理** | $P(H \mid D) = \frac{P(D \mid H)P(H)}{P(D)}$ | 后验 $\propto$ 似然 $\times$ 先验 | MAP 估计、异常与医学筛查 |
| **期望的线性性** | $\mathbb{E}[aX + bY] = a\mathbb{E}[X] + b\mathbb{E}[Y]$ | 即使 $X, Y$ 相关也成立 | 无偏的小批量 SGD 梯度估计 |
| **均值的标准误差** | $\mathrm{SE}(\bar{X}_n) = \sigma / \sqrt{n}$ | $4\times$ 数据 $\to \frac{1}{2}$ 误差；$100\times$ 数据 $\to \frac{1}{10}$ 误差 | 测试集规模确定与配对模型比较 |
| **偶然 vs. 认知** | 数据噪声 vs. 参数无知 | 偶然：不可约；认知：$\propto 1/\sqrt{n}$ | softmax 校准 vs. 主动数据收集 |
:::
