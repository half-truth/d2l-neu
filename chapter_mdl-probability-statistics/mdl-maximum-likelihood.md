# 极大似然
:label:`sec_mdl-maximum_likelihood`

假设我们抛一枚硬币十三次，看到九次正面、四次反面。任何人都会把正面的概率估计为 $9/13\approx 0.69$。然而紧接着就有两个自然而然的问题：为什么恰好是这个数字？我们应该在多大程度上信任它？这枚硬币还可能是公平的吗？

一条原理同时回答了这两个问题：选择使观测数据最有可能出现的那些参数。这就是*极大似然*原理，它构成了本书中几乎每一个训练损失的基础。对硬币来说，它给出 $9/13$。对神经网络来说，它把关于目标中噪声的假设转化为我们最小化的损失：平方误差和交叉熵——前几章因为它们效果好而采用了它们——都是以这种方式产生的。值得注意的是，同一个损失还告诉我们数据把参数约束得有多紧。损失曲线在其极小值附近弯曲得越尖锐，误差条就越小，而对于我们的硬币，这一曲率将告诉我们十三次抛掷是否足以排除公平硬币的可能。

前面 :numref:`sec_mdl-statistics` 度量了封闭形式给出的估计量（如样本均值或样本比例）的误差。这里估计量由一个优化问题定义，其误差条直接来自损失本身。我们首先展示前几章的标准损失如何从极大似然导出。然后我们转向本节的核心：极大似然估计有多准确？它的主要结果——估计误差随样本增大趋于高斯分布，方差由损失的曲率决定——是需要记住的一个结论。最后，连续三次看到正面展示了数据稀缺时会出什么问题，以及在看数据之前持有的先验信念如何变成一个正则化项。观测中有一部分被隐藏的模型将在 :numref:`sec_mdl-latent-em-elbo` 中讨论。

```{.python .input #maximum-likelihood-imports}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #maximum-likelihood-imports}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #maximum-likelihood-imports}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #maximum-likelihood-imports}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 极大似然原理

概率模型为它本可能生成的每一个数据集赋予一个概率。一旦数据在手，我们就把这个视角反过来：固定观测到的数据，问它们在每个候选参数设置下有多大的可能性。

设 $\boldsymbol{\theta}$ 表示模型的参数，$X$ 表示观测到的数据集。**似然**（likelihood）是观测数据的概率（对连续数据则是其密度）被视为参数的函数，即 $P(X\mid\boldsymbol{\theta})$。**极大似然估计**（maximum likelihood estimate，MLE）是使这个函数最大的参数设置，

$$
\hat{\boldsymbol{\theta}}
 = \mathop{\mathrm{argmax}}_{\boldsymbol{\theta}}
   P(X \mid \boldsymbol{\theta}).
$$
:eqlabel:`eq_mdl-mle`

在所有候选参数中，MLE 是使我们实际观测到的东西最有可能出现的那一个。注意，这条规则把 $\boldsymbol{\theta}$ 视为未知常数而非随机变量：它为数据集赋予概率，从不为参数值赋予概率。当我们在 :numref:`subsec_mdl-map` 中引入先验时，这一区分将很重要。

### 硬币

有偏硬币是最简单的模型，我们可以在其上把这条原理完整地走一遍。它唯一的参数是正面向上的概率 $\theta$。在 :numref:`sec_mdl-distributions` 中我们把这个数记作 $p$；既然它现在是一个待估计的未知量，我们写作 $\theta$。由于各次抛掷相互独立，它们的概率相乘，因此一个含 $n_H$ 次正面、$n_T$ 次反面的特定序列的概率为

$$
P(X \mid \theta) = \theta^{n_H}(1-\theta)^{n_T}.
$$
:eqlabel:`eq_mdl-coin-like`

视为 $\theta$ 的函数时，这个表达式就是似然。对我们的十三次抛掷序列 HHHTHTTHHHHHT，其中 $n_H=9$ 次正面、$n_T=4$ 次反面，它等于 $\theta^9(1-\theta)^4$。公平硬币给这个序列分配的概率是 $2^{-13}\approx 1.2\times10^{-4}$，而 $\theta=9/13$ 的硬币给它的概率是 $3.3\times10^{-4}$，约为其 $2.7$ 倍。

为了定位最大值，我们先取对数。因为对数严格递增，它不改变最大值的位置，同时把乘积变成一个极易求导的和。令导数为零，得到

$$
\frac{d}{d\theta}\Big[9\log\theta + 4\log(1-\theta)\Big]
  = \frac{9}{\theta} - \frac{4}{1-\theta} = 0
  \quad\Longrightarrow\quad 9(1-\theta) = 4\theta
  \quad\Longrightarrow\quad \hat\theta = \frac{9}{13}.
$$

端点 $\theta=0$ 与 $\theta=1$ 给任何同时含正面和反面的序列分配的概率为零，因此最大值必在内部 $(0,1)$，而这个驻点确实是全局最大值点。对一般似然 :eqref:`eq_mdl-coin-like` 重复同样的计算，得到

$$
\frac{n_H}{\theta} - \frac{n_T}{1-\theta} = 0
\quad\Longrightarrow\quad
\hat\theta = \frac{n_H}{n_H+n_T}.
$$

硬币偏差的 MLE 恰好就是观测到的正面频率，正如直觉所期望的。然而请仔细看这个导数：把每次抛掷编码为 $x\in\{0,1\}$（正面取 $x=1$，反面取 $x=0$），导数是每抛一次一项的和，$x/\theta-(1-x)/(1-\theta)$。每一项都是单次观测对数概率的梯度，而当我们度量 $\hat\theta$ 的准确性时，它将走上舞台中央。

现在假设同样的频率来自十倍数量的抛掷：130 次中 90 次正面。点估计不会改变，因为它只取决于比值。改变的是数据把这个值单挑出来的尖锐程度。下面我们把两条似然曲线画出来，各自除以自身的最大值，使两条曲线共用同一个纵轴。

```{.python .input #maximum-likelihood-a-concrete-example}
theta = np.linspace(0.001, 0.999, 999)

def likelihood(theta, n_H, n_T):  # divided by its maximum
    lik = theta**n_H * (1 - theta)**n_T
    return lik / lik.max()

d2l.plot(theta, [likelihood(theta, 9, 4), likelihood(theta, 90, 40)], 'theta',
         'likelihood / max', legend=['9 of 13', '90 of 130'])
```

两条曲线都在 $9/13\approx 0.69$ 处达到峰值，但第二条大约窄三倍。在本节后面，我们会把这个峰的宽度变成一个精确的误差条。

### 负对数似然
:label:`subsec_mdl-nll`

硬币给了我们一个封闭形式的答案。一个拥有数百万参数的模型没有这样的答案，因此必须数值优化，而在浮点算术中，原始的似然根本无法使用。对 $n$ 个独立数据点，它是 $n$ 个概率的乘积，

$$
P(X\mid\boldsymbol{\theta}) = \prod_{i=1}^n p(x_i\mid\boldsymbol{\theta}),
$$

每个因子都落在 $[0,1]$ 中。十亿个接近 $1/2$ 的因子相乘大约得到 $(1/2)^{10^9}$，这在任何浮点格式中都远在能计算梯度之前就下溢为零。

取对数把这个乘积变成一个始终保持在范围内的和：

$$
\log\!\big((1/2)^{10^9}\big) = 10^9 \cdot \log(1/2) \approx -6.93\times10^{8}.
$$

因此，最大化似然等价于最大化*对数似然* $\log P(X\mid\boldsymbol{\theta})$。由于优化例程都是为最小化损失而非最大化目标而写的，我们翻转符号，定义**负对数似然**（negative log-likelihood，NLL）：

$$
\ell(\boldsymbol{\theta}) = -\log P(X\mid\boldsymbol{\theta})
  = -\sum_{i=1}^n \log p(x_i\mid\boldsymbol{\theta}).
$$
:eqlabel:`eq_mdl-nll`

NLL 是每条观测一项的和，度量模型在每个数据点上的惊讶程度。对硬币它写成 $\ell(\theta) = -\big(n_H\log\theta + n_T\log(1-\theta)\big)$，而且没有什么阻止我们用梯度下降来最小化它，就好像封闭形式不存在一样。下面我们在近九百万次抛掷上运行梯度下降，并把结果与 $n_H/(n_H+n_T)$ 比较。

```{.python .input #maximum-likelihood-numerical-optimization-and-the-negative-log-likelihood}
#@tab mxnet
n_H = 8675309
n_T = 256245
theta = mnp.array(0.5)
theta.attach_grad()
lr = 1e-9
for _ in range(100):
    with autograd.record():
        loss = -(n_H * mnp.log(theta) + n_T * mnp.log(1 - theta))
    loss.backward()
    theta -= lr * theta.grad
theta, n_H / (n_H + n_T)
```

```{.python .input #maximum-likelihood-numerical-optimization-and-the-negative-log-likelihood}
#@tab pytorch
n_H = 8675309
n_T = 256245
theta = torch.tensor(0.5, requires_grad=True)
lr = 1e-9
for _ in range(100):
    loss = -(n_H * torch.log(theta) + n_T * torch.log(1 - theta))
    loss.backward()
    with torch.no_grad():
        theta -= lr * theta.grad
    theta.grad.zero_()
theta, n_H / (n_H + n_T)
```

```{.python .input #maximum-likelihood-numerical-optimization-and-the-negative-log-likelihood}
#@tab tensorflow
n_H = 8675309
n_T = 256245
theta = tf.Variable(0.5)
lr = 1e-9
for _ in range(100):
    with tf.GradientTape() as t:
        loss = -(n_H * tf.math.log(theta) + n_T * tf.math.log(1 - theta))
    theta.assign_sub(lr * t.gradient(loss, theta))
theta, n_H / (n_H + n_T)
```

```{.python .input #maximum-likelihood-numerical-optimization-and-the-negative-log-likelihood}
#@tab jax
n_H = 8675309
n_T = 256245
theta = jnp.float32(0.5)

def nll(theta):
    return -(n_H * jnp.log(theta) + n_T * jnp.log(1 - theta))

grad_nll = jax.grad(nll)
lr = 1e-9
for _ in range(100):
    theta = theta - lr * grad_nll(theta)
theta, n_H / (n_H + n_T)
```

梯度下降落在 $0.9713$ 上，与观测频率在所有打印出的位数上一致。学习率 $10^{-9}$ 看似极小，而把损失求和迫使我们采用它：对近九百万次抛掷求和的损失，其梯度带有因子 $n$，因此最大稳定步长按比例缩小（:numref:`subsec_mdl-quadratic-model`）。这就是为什么本书中的小批量损失对样本取平均而非求和。

取对数还让梯度获得一个干净的加性形式，

$$
\nabla_{\boldsymbol{\theta}}\, \ell(\boldsymbol{\theta})
  = -\sum_{i=1}^n \frac{\nabla_{\boldsymbol{\theta}}\, p(x_i\mid\boldsymbol{\theta})}{p(x_i\mid\boldsymbol{\theta})},
$$

每个样本一个独立项；而直接对似然应用乘积法则会产生 $n$ 个含 $n-1$ 个因子的乘积。因此，一个随机小批量样本给出 $\nabla\ell$ 的无偏估计，这正是随机梯度下降成为可能的原因。

## 作为负对数似然的损失

对硬币，我们直接从概率模型导出了 NLL。相比之下，在前几章中我们是直接写下平方误差、交叉熵这样的训练损失并因为它们有效而使用它们。那些标准损失中的大多数，实际上都是变装的负对数似然，这意味着选择一个损失函数就等于选择一个数据的概率模型。

### 交叉熵与熵下限
:label:`subsec_mdl-nll-crossentropy`

分类器的训练损失是平均 NLL，而它的训练曲线常常在一个正值处趋平，而不是降到零。为了理解这个值代表什么、它最低能到多少，让我们把平均 NLL 重写为对不同结果的求和，而不是对单个样本的求和。设 $\hat p_{\textrm{data}}$ 为样本的*经验分布*：在 $n$ 个观测中出现 $n_x$ 次的结果 $x$ 获得概率 $\hat p_{\textrm{data}}(x) = n_x/n$，即它的观测频率。对我们的硬币序列，$\hat p_{\textrm{data}}(\textrm{H}) = 9/13$，$\hat p_{\textrm{data}}(\textrm{T}) = 4/13$。

现在我们把对数据点的求和重组为对*不同结果*的求和，把所有 $x_i = x$ 的观测汇集到一起。对硬币，九次正面汇成九份 $\log p_{\boldsymbol{\theta}}(\textrm{H})$，因此正面以权重 $9/13$、反面以权重 $4/13$ 进入平均。一般地，

$$
\begin{aligned}
\frac{1}{n}\,\ell(\boldsymbol{\theta})
  &= -\frac{1}{n}\sum_{i=1}^n \log p_{\boldsymbol{\theta}}(x_i)
  = -\sum_{x} \frac{n_x}{n}\,\log p_{\boldsymbol{\theta}}(x) \\
  &= -\sum_{x} \hat p_{\textrm{data}}(x)\,\log p_{\boldsymbol{\theta}}(x)
  = \textrm{CE}\!\left(\hat p_{\textrm{data}},\, p_{\boldsymbol{\theta}}\right).
\end{aligned}
$$

右端是从经验分布到模型的*交叉熵*，$\textrm{CE}(p,q)=-\sum_x p(x)\log q(x)$。由于用正常数 $1/n$ 缩放不会移动极小值点，离散结果上的极大似然等价于最小化交叉熵。这一行重组解释了分类损失为何得名。

这个交叉熵能低到多少？它干净地分裂成由数据固定的一部分和由模型控制的一部分。回忆 :numref:`subsec_mdl-max-entropy-derivation`：有限集合上分布 $p$ 的熵是 $H(p) = -\sum_x p(x)\log p(x)$，即它的平均惊讶度。Kullback--Leibler（KL）散度 $D_{\textrm{KL}}(p\,\|\,q) = \sum_x p(x)\log\frac{p(x)}{q(x)}$ 度量在 $p$ 成立时使用 $q$ 带来的平均额外惊讶（:numref:`sec_mdl-information_theory` 完整地展开了这两者）。全文使用自然对数，因此这三个量都以*奈特*（nat）为单位。加上再减去 $\sum_x p(x)\log p(x)$，得到

$$
\textrm{CE}(p, q) = -\sum_x p(x)\log q(x)
  = -\sum_x p(x)\log p(x) + \sum_x p(x)\log\frac{p(x)}{q(x)}
  = H(p) + D_{\textrm{KL}}(p\,\|\,q).
$$

注意熵只依赖 $p$；只有 KL 散度依赖模型 $q$。由 Gibbs 不等式（:numref:`subsec_mdl-max-entropy-derivation`），KL 散度永不为负，且仅当 $q=p$ 时为零。

取 $p=\hat p_{\textrm{data}}$、$q=p_{\boldsymbol{\theta}}$，我们看到训练损失永远不会低于观测频率的熵，而且只有当模型族能精确复现这些频率时才会触到这个下限。训练所能降低的全部，是从经验频率到模型的 KL 散度。对硬币，下限是 $H(9/13) = -\tfrac{9}{13}\log\tfrac{9}{13}-\tfrac{4}{13}\log\tfrac{4}{13} =
0.617$ 奈特。公平硬币模型的交叉熵为 $\log 2 = 0.693$ 奈特，留下 $0.076$ 奈特的 KL 差距；$\theta=0.9$ 的模型留下 $0.164$ 奈特的差距。:numref:`fig_mdl-mle-kl` 画出了整条曲线。

![硬币数据（$9$ 次正面、$4$ 次反面）的逐次抛掷交叉熵，作为模型偏差 $\theta$ 的函数。损失从不超过观测频率的熵，即 $0.617$ 奈特（虚线），在 MLE $9/13$ 处触及该下限，而在其他任何 $\theta$ 处超出它的量，正是从数据频率到模型的 KL 散度（橙色）：在 $\theta=1/2$ 处为 $0.076$ 奈特，在 $\theta=0.9$ 处为 $0.164$ 奈特。](../img/mdl-prob-mle-kl.svg)
:label:`fig_mdl-mle-kl`

同一个恒等式也适用于分类器。分类器建模 $p_{\boldsymbol{\theta}}(y\mid\mathbf x)$，其平均 NLL 把 $-\log p_{\boldsymbol{\theta}}(y_i\mid\mathbf x_i)$ 在训练集上取平均。把样本按输入分组，就在每个不同输入处恢复了交叉熵分解，该输入处的经验标签频率扮演 $\hat p_{\textrm{data}}$ 的角色（习题
:exref:`ex_mdl-maximum-likelihood-cross-entropy-floor`）。对 one-hot 标签和 softmax 输出，这个平均 NLL 恰是 :numref:`sec_softmax` 的 softmax 交叉熵损失。在典型的数据集中，每个训练输入只出现一次，因此每个输入处的经验标签分布是 one-hot 的，训练损失的下限为零，无论标签多么嘈杂。实践者遇到的不可约下限出现在留出数据上：期望损失不能低于标签在给定输入下的条件熵（:numref:`subsec_mdl-irreducible-loss`）。

语言模型就是同一个分类器配上一个非常大的标签集：输入是到目前为止的文本，标签是下一个词元，训练最小化每个词元的平均 NLL。它通常通过其指数来报告，即*困惑度*（perplexity，:numref:`subsec_perplexity`），也就是会引发同样平均惊讶度的等可能词元个数。这里留出数据的下限远非零。大多数句子可以沿许多合理的方式继续，因此下一个词元的条件熵很大，任何模型——无论多大——都无法把留出损失压到其下。

### 密度
:label:`subsec_mdl-mle-densities`

对连续数据，定义似然需要多走一步。观测到任何单个精确实数的概率是零，因此照字面理解，似然对每个 $\boldsymbol{\theta}$ 都是 $0$，无法区分不同的参数设置。作为替代，我们只要求每个观测在容差 $\epsilon$ 之内匹配，然后注意到 $\epsilon$ 会从优化中消去。

对密度为 $p(x\mid\boldsymbol{\theta})$ 的 i.i.d. 观测 $x_1,\ldots,x_n$，每个 $X_i$ 都落在 $x_i$ 附近宽度为 $\epsilon$ 的区间内的概率，在 $\epsilon$ 的一阶近似下为

$$
P\big(X_i \in [x_i, x_i+\epsilon]\ \forall i \mid \boldsymbol{\theta}\big)
  \approx \epsilon^n \prod_{i=1}^n p(x_i\mid\boldsymbol{\theta}).
$$

取负对数，得到

$$
-\log P\big(X_i \in [x_i, x_i+\epsilon]\ \forall i\mid\boldsymbol{\theta}\big)
  \approx -n\log\epsilon - \sum_{i} \log p(x_i\mid\boldsymbol{\theta}).
$$

容差 $\epsilon$ 只通过加性常数 $-n\log\epsilon$ 进入，而这个常数不依赖 $\boldsymbol{\theta}$。要求四位精度还是四百位精度，只是平移这个常数而不移动极小值点，因此我们把它丢掉，最小化 $-\sum_i \log p(x_i\mid\boldsymbol{\theta})$，与离散情形一样。请记住，密度值本身不是概率：只有乘积 $\epsilon\, p(x_i\mid\boldsymbol{\theta})$ 近似一个概率，所以 $p$ 带有 $x$ 的倒数单位，可以超过 $1$。

交叉熵恒等式的总体形式直接延续到连续数据。样本上的平均负对数密度仍是我们的目标，它在真实数据生成密度 $p_\star$ 下的期望为

$$
\begin{aligned}
\mathbb{E}_{x\sim p_\star}\big[-\log p(x\mid\boldsymbol{\theta})\big]
  &= h(p_\star) + D_{\textrm{KL}}(p_\star\,\|\,p_{\boldsymbol{\theta}}), \\
h(p_\star) &= -\int p_\star(x)\log p_\star(x)\,dx,
\end{aligned}
$$

用的是同一个加一减一的论证，只是用积分替换了求和。由于*微分熵* $h(p_\star)$ 不依赖 $\boldsymbol{\theta}$，总体层面的极大似然仍在最小化一个 KL 散度。离散情形的有限样本恒等式没有连续对应物，因为 $n$ 个互不相同的实数的经验分布不是密度。

### 高斯噪声与平方误差
:label:`subsec_mdl-gaussian-mse`

只要我们为目标中的噪声指定一个模型，标准的回归损失就会从同一条原理中出现。:numref:`subsec_normal_distribution_and_squared_loss` 曾对线性回归导出过这一联系，而那个推导没有任何依赖于模型是线性的地方。假设每个目标等于模型的预测加上*固定*方差的高斯噪声，$y_i \sim \mathcal{N}(\hat y_i, \sigma^2)$，其中 $\hat y_i = f_{\boldsymbol{\theta}}(\mathbf{x}_i)$。把高斯密度 $(2\pi\sigma^2)^{-1/2}\exp\!\big(-(y-\hat y)^2/(2\sigma^2)\big)$ 的负对数在 $n$ 个独立样本上求和，得到

$$
-\log \prod_{i=1}^n \mathcal{N}(y_i;\,\hat y_i,\,\sigma^2)
  = \frac{1}{2\sigma^2}\sum_{i=1}^n (y_i-\hat y_i)^2 + \frac{n}{2}\log(2\pi\sigma^2).
$$
:eqlabel:`eq_mdl-gaussian-nll`

由于方差 $\sigma^2$ 固定，第二项对 $\boldsymbol{\theta}$ 是常数，而首项系数 $1/(2\sigma^2)$ 是正常数。因此最小化这个 NLL 等价于最小化 $\sum_i (y_i-\hat y_i)^2$：平方误差回归是高斯残差假设下的极大似然。同一条配方把许多我们熟悉的损失——包括下面列出的四种——联系到条件分布 $p(y\mid\mathbf x)$ 的 NLL。每一行都通过取分布的负对数并丢弃不依赖 $\boldsymbol{\theta}$ 的常数得到。

| 噪声模型 $p(y\mid\mathbf x)$ | 负对数似然 $-\log p(y\mid\mathbf x)$ | 深度学习损失 |
|----|----|----|
| 高斯，固定方差 $\sigma^2$ | $\tfrac{1}{2\sigma^2}(y-\hat y)^2 + \textrm{const}$ | 均方误差（MSE） |
| 伯努利 | $-\,y\log\hat p - (1-y)\log(1-\hat p)$ | 二元交叉熵（BCE） |
| 类别分布（one-hot $y$） | $-\sum_k y_k \log \hat p_k$ | softmax 交叉熵 |
| 拉普拉斯，固定尺度 $s$ | $\tfrac{1}{s}\lvert y-\hat y\rvert + \textrm{const}$ | 平均绝对误差（MAE） |

对所有这些损失，选择损失函数就是在选择噪声模型。然而并非每个有用的损失都以这种方式产生：支持向量机的合页损失没有任何与模型输出无关的归一化常数，因此它不是任何条件分布的 NLL，甚至加性常数意义下也不是（习题 :exref:`ex_mdl-maximum-likelihood-losses-not-likelihoods`）。

一旦数据中出现离群点，噪声模型的选择就开始要紧了。假设我们用单个常数 $c$ 去拟合五个传感器读数 $\{1,2,3,4,100\}$，其中最后一个读数来自故障传感器。在高斯噪声下，我们最小化 $\tfrac12\sum_i(y_i-c)^2$，其导数 $-\sum_i(y_i-c)$ 在样本均值 $c=22$ 处为零。在拉普拉斯噪声下，我们最小化 $\sum_i\lvert y_i-c\rvert$，一个 V 形曲线的和，其在 $c$ 处的斜率等于低于 $c$ 的读数个数减去高于 $c$ 的读数个数。这个斜率在中位数左边为负、右边为正，因此极小值落在中位数 $c=3$ 处。若第五个读数是 $5$，两种噪声模型都会返回 $3$。如 :numref:`fig_mdl-mle-gauss-laplace` 所示，故障读数把高斯拟合一路拖到 $22$，而拉普拉斯拟合岿然不动。

![对读数 $1, 2, 3, 4, 100$ 拟合单个常数 $c$。(a) 每个样本的负对数似然作为残差的函数：高斯噪声下为二次形，拉普拉斯噪声下为 V 形。(b) 求和后的平方损失形成一条抛物线，其极小值——均值 $22$——被远远拉向离群点。(c) 求和后的绝对损失在每个读数处有一个折点（黑色刻度），并在中位数 $3$ 处达到极小；每个点都以一单位斜率拉动 $c$，无论它有多远。](../img/mdl-prob-mle-gauss-laplace.svg)
:label:`fig_mdl-mle-gauss-laplace`

## 极大似然估计的准确性
:label:`subsec_mdl-mle-estimator-theory`

现在我们可以回到开篇的问题：对 $9/13$ 应该有多大把握？对样本比例，:numref:`sec_mdl-statistics` 给出了标准误差 $\sqrt{\hat\theta(1-\hat\theta)/n}$，它估计 $\hat\theta$ 在重复抽样中的标准差。然而在一般模型中，MLE 并不是简单的样本平均，因此我们需要一种从损失直接读出误差条的一般方法。两样工具可以胜任：我们在硬币上见过的逐样本梯度，以及 NLL 的曲率。

### 计分与 Fisher 信息

单条观测的**计分**（score）是其对数概率对参数的梯度，

$$
s(x;\boldsymbol{\theta}) = \nabla_{\boldsymbol{\theta}} \log p(x\mid\boldsymbol{\theta}).
$$

它把硬币的逐次抛掷梯度推广到任何概率模型，而方程 $\sum_i s(x_i;\hat{\boldsymbol{\theta}}) = \mathbf 0$ 就是定位 MLE 的一阶最优性条件。

计分的一个非凡性质是：在真实参数处，它的期望为零。为看清原因，在积分号下对归一化条件 $\int p(x\mid\boldsymbol{\theta})\,dx = 1$ 求导：

$$
\begin{aligned}
\mathbf 0
  &= \nabla_{\boldsymbol{\theta}} \int p(x\mid\boldsymbol{\theta})\,dx
  = \int \nabla_{\boldsymbol{\theta}}\, p(x\mid\boldsymbol{\theta})\,dx \\
  &= \int s(x;\boldsymbol{\theta})\, p(x\mid\boldsymbol{\theta})\,dx
  = \mathbb{E}_{\boldsymbol{\theta}}\!\big[\,s(x;\boldsymbol{\theta})\,\big],
\end{aligned}
$$

其中第三个等号使用了对数导数恒等式 $\nabla_{\boldsymbol{\theta}}\, p = p\,\nabla_{\boldsymbol{\theta}} \log p = p\,s$。换言之，对从模型抽取的数据取平均，对数似然的梯度在生成数据的参数处为零。由于计分均值为零，其协方差矩阵等于其二阶矩。这个协方差就是 **Fisher 信息**：cite:`Fisher.1925`，

$$
\begin{aligned}
I(\boldsymbol{\theta}) &= \textrm{Var}_{\boldsymbol{\theta}}\!\big[\,s(x;\boldsymbol{\theta})\,\big]
  = \mathbb{E}_{\boldsymbol{\theta}}\!\big[\,s(x;\boldsymbol{\theta})\,s(x;\boldsymbol{\theta})^\top\,\big] \\
  &= -\,\mathbb{E}_{\boldsymbol{\theta}}\!\big[\nabla^2_{\boldsymbol{\theta}} \log p(x\mid\boldsymbol{\theta})\big].
\end{aligned}
$$
:eqlabel:`eq_mdl-fisher`

中间的等号反映均值为零的性质。最后一个等号是*信息恒等式*：计分的方差等于 NLL 的期望曲率。它通过对 $\mathbb{E}_{\boldsymbol{\theta}}[s]=\mathbf 0$ 再求一次导得到，同样把导数移入积分号内。乘积法则把导数分裂成两项，

$$
\begin{aligned}
\mathbf 0
  &= \nabla_{\boldsymbol{\theta}} \int s(x;\boldsymbol{\theta})\,p(x\mid\boldsymbol{\theta})\,dx \\
  &= \int \nabla^2_{\boldsymbol{\theta}} \log p(x\mid\boldsymbol{\theta})\; p(x\mid\boldsymbol{\theta})\,dx
  + \int s(x;\boldsymbol{\theta})\,\big(\nabla_{\boldsymbol{\theta}}\, p(x\mid\boldsymbol{\theta})\big)^\top dx.
\end{aligned}
$$

把 $\nabla_{\boldsymbol{\theta}}\, p = p\,s$ 代入第二个积分，它变成 $\mathbb{E}_{\boldsymbol{\theta}}[\,s\,s^\top]$，于是

$$
\mathbb{E}_{\boldsymbol{\theta}}\!\big[\nabla^2_{\boldsymbol{\theta}} \log p(x\mid\boldsymbol{\theta})\big]
  + \mathbb{E}_{\boldsymbol{\theta}}\!\big[\,s\,s^\top\,\big] = \mathbf 0,
$$

整理即得 :eqref:`eq_mdl-fisher` 的最后一个等号。直观地说，弯曲尖锐的 NLL 把参数牢牢钉住，而平坦的 NLL 让参数松散不定。Fisher信息 度量单条观测 NLL 的曲率在来自模型的数据上的平均。

上面两个推导都不加说明地把导数移进了积分号。后续结果建立在一小串*正则性条件*上，我们在此一次性列出：

- 密度对 $\boldsymbol{\theta}$ 二次连续可微；
- 其支撑集——即 $p(x\mid\boldsymbol{\theta})>0$ 的 $x$ 的集合——不依赖 $\boldsymbol{\theta}$；
- 求导与积分可以交换（:numref:`sec_mdl-expectation-gradients` 的工具），它为上面每个推导中的第二个等号辩护，也是移动的支撑集会破坏的一步；
- 真实参数位于参数空间的内部；
- Fisher 信息有限且非奇异。

习题 :exref:`ex_mdl-maximum-likelihood-relu-symmetries` 与
:exref:`ex_mdl-maximum-likelihood-moving-support` 具体展示了当 Fisher 信息奇异或支撑集随参数移动时会破坏什么。

让我们在三个日渐丰富的模型上计算 $I(\theta)$。首先对硬币，单次抛掷 $x\in\{0,1\}$ 的对数似然为 $\log p(x\mid\theta) = x\log\theta + (1-x)\log(1-\theta)$，因此其计分与二阶导数为

$$
s(x;\theta) = \frac{x}{\theta} - \frac{1-x}{1-\theta},
\qquad
\frac{d}{d\theta}\, s(x;\theta) = -\frac{x}{\theta^2} - \frac{1-x}{(1-\theta)^2}.
$$

取 $-\mathbb{E}[\,\cdot\,]$，利用 $\mathbb{E}[x]=\theta$，得到每次抛掷的 Fisher 信息及其除以 $n$ 的逆，

$$
I(\theta) = \frac{1}{\theta} + \frac{1}{1-\theta} = \frac{1}{\theta(1-\theta)},
\qquad
\frac{I(\theta)^{-1}}{n} = \frac{\theta(1-\theta)}{n}.
$$
:eqlabel:`eq_mdl-coin-fisher`

注意每次抛掷的信息在 $\theta = 1/2$ 处最小：公平硬币最难钉住，因为每次抛掷携带的关于偏差的信息最少。

接下来，一个两参数模型展示矩阵形式。对均值为 $\mu$、标准差为 $\sigma$ 的高斯分布，单条观测的 NLL 在相差一个常数意义下是 $\log\sigma + (x-\mu)^2/(2\sigma^2)$。它对 $\mu$ 的二阶导数是 $1/\sigma^2$，对 $\sigma$ 的二阶导数是 $-1/\sigma^2+3(x-\mu)^2/\sigma^4$，其期望为 $2/\sigma^2$。混合导数 $2(x-\mu)/\sigma^3$ 的期望为零，因此非对角元为零，$I(\mu,\sigma)=\operatorname{diag}(1/\sigma^2,\,2/\sigma^2)$。NLL 在 $\sigma$ 方向的弯曲是 $\mu$ 方向的两倍，意味着数据对尺度的钉住比对均值更紧。:numref:`fig_mdl-prob-mle-fisher` 展示了 $30$ 次抽样的这个碗。

![高斯参数 $(\mu,\sigma)$ 在从 $\mathcal{N}(1, 1.5^2)$ 抽取 $n=30$ 个样本时的负对数似然，MLE 用圆点标出。虚线椭圆是 $I(\hat\mu,\hat\sigma)^{-1}/n$：它紧贴最内层等高线——NLL 在那里高出其极小值一半——并且沿 $\mu$ 方向比沿 $\sigma$ 方向更宽。](../img/mdl-prob-mle-fisher.svg)
:label:`fig_mdl-prob-mle-fisher`

对硬币和高斯分布，MLE 都是样本平均，因此本可以不借 Fisher 信息算出它的散布。一个 MLE 不是平均值的模型则能显示这份理论到底增添了什么。*柯西位置模型*的密度为

$$
p(x\mid\theta) = \frac{1}{\pi\big(1+(x-\theta)^2\big)},
$$

一个以 $\theta$ 为中心的对称钟形，其尾部极重，以至于正如 :numref:`sec_mdl-random_variables` 所示，它的均值不存在。记 $u = x-\theta$，计分为 $s = 2u/(1+u^2)$，其导数为 $\partial_\theta s = -2(1-u^2)/(1+u^2)^2$。我们可以用一次三角代换一眼看出 Fisher 信息：令 $u=\tan\varphi$。由于 $d\varphi = du/(1+u^2)$，标准柯西变量的角度 $\varphi$ 在 $(-\pi/2,\pi/2)$ 上均匀分布，于是

$$
s = \frac{2\tan\varphi}{1+\tan^2\varphi} = \sin 2\varphi,
\qquad\textrm{所以}\qquad
I = \mathbb{E}\big[\sin^2 2\varphi\big] = \frac12 .
$$

因此每条柯西观测携带半个单位关于其中心的信息，与 $\sigma^2=2$ 的高斯观测相同。还请注意，计分的幅度从不超过 $1$，并且对远处的点衰减为零，这就是极端离群点几乎不动 MLE 的原因。

即使没有封闭形式的技巧，自动微分也能直接计算 $I$ 的两种形式。下面的单元在 $\theta^\star=0$ 处抽取 $10{,}000$ 条柯西观测，打印计分的均值、计分的方差以及负的平均曲率。利用均匀角度表示，这三个估计的蒙特卡洛标准误差约为 $0.007$、$0.004$ 和 $0.008$。

```{.python .input #maximum-likelihood-fisher-information}
#@tab mxnet
def score(theta, x):  # per-example score of the Cauchy location model
    theta = theta.copy()
    theta.attach_grad()
    with autograd.record():
        log_p = -mnp.log1p((x - theta)**2) - np.log(np.pi)
    log_p.backward()
    return theta.grad

x = mnp.array(np.random.default_rng().standard_cauchy(10_000))  # theta* = 0
theta, eps = mnp.zeros_like(x), 1e-3
s = score(theta, x)
h = (score(theta + eps, x) - score(theta - eps, x)) / (2 * eps)  # curvature
print(f'mean score {s.mean():.3f}, variance of score {s.var():.3f}, '
      f'-mean curvature {-h.mean():.3f}')
```

```{.python .input #maximum-likelihood-fisher-information}
#@tab pytorch
def log_p(theta, x):  # log density of the Cauchy location model
    return -torch.log1p((x - theta)**2) - np.log(np.pi)

x = torch.tensor(np.random.default_rng().standard_cauchy(10_000),
                 dtype=torch.float32)  # theta* = 0
score = torch.func.vmap(torch.func.grad(log_p), in_dims=(None, 0))
curv = torch.func.vmap(torch.func.grad(torch.func.grad(log_p)),
                       in_dims=(None, 0))
s, h = score(torch.tensor(0.0), x), curv(torch.tensor(0.0), x)
print(f'mean score {s.mean():.3f}, variance of score {s.var():.3f}, '
      f'-mean curvature {-h.mean():.3f}')
```

```{.python .input #maximum-likelihood-fisher-information}
#@tab tensorflow
x = tf.constant(np.random.default_rng().standard_cauchy(10_000),
                tf.float32)  # theta* = 0
theta = tf.Variable(tf.zeros_like(x))  # one copy of theta per example
with tf.GradientTape() as outer:
    with tf.GradientTape() as inner:
        log_p = -tf.math.log1p((x - theta)**2) - np.log(np.pi)
    s = inner.gradient(log_p, theta)  # per-example score
h = outer.gradient(s, theta)  # per-example curvature
print(f'mean score {tf.reduce_mean(s):.3f}, '
      f'variance of score {tf.math.reduce_variance(s):.3f}, '
      f'-mean curvature {-tf.reduce_mean(h):.3f}')
```

```{.python .input #maximum-likelihood-fisher-information}
#@tab jax
def log_p(theta, x):  # log density of the Cauchy location model
    return -jnp.log1p((x - theta)**2) - jnp.log(jnp.pi)

x = np.random.default_rng().standard_cauchy(10_000)  # theta* = 0
score = jax.vmap(jax.grad(log_p), in_axes=(None, 0))
curv = jax.vmap(jax.grad(jax.grad(log_p)), in_axes=(None, 0))
s, h = score(0.0, x), curv(0.0, x)
print(f'mean score {s.mean():.3f}, variance of score {s.var():.3f}, '
      f'-mean curvature {-h.mean():.3f}')
```

:begin_tab:`mxnet`
MXNet 的 autograd 无法对这个计分求二次导数，因此该单元把曲率取为两个自动微分得到的计分在 $\theta\pm10^{-3}$ 处的中心差分。
:end_tab:

:begin_tab:`pytorch`
`torch.func.grad` 对单条观测的对数密度求导，`vmap` 把它映射到全部 $10{,}000$ 条观测上；应用 `grad` 两次即得曲率。
:end_tab:

:begin_tab:`tensorflow`
每条观测获得自己的一份 $\theta$，因此求和后的对数密度对该向量的梯度就是逐样本计分组成的向量；第二条带再对计分求一次导。
:end_tab:

:begin_tab:`jax`
`jax.grad` 对单条观测的对数密度求导，`vmap` 把它映射到全部 $10{,}000$ 条观测上；应用 `grad` 两次即得曲率。
:end_tab:

三个样本估计都落在其理论值 $0$、$0.5$、$0.5$ 的两三个标准误差之内。

### 硬币的误差条
:label:`subsec_mdl-coin-error-bar`

Fisher 信息给了我们本节开头所要求的 $9/13$ 的误差条。在下一小节我们将证明，对大的 $n$，MLE 的方差近似为 $1/\big(nI(\theta)\big)$。暂且信任这个结果，我们就可以立刻应用它。对硬币，由 :eqref:`eq_mdl-coin-fisher` 有 $1/(nI)=\theta(1-\theta)/n$，把 $\hat\theta$ 代入未知的 $\theta$，得到估计的标准误差

$$
\widehat{\textrm{se}} = \sqrt{\frac{\hat\theta(1-\hat\theta)}{n}}
  = \sqrt{\frac{(9/13)(4/13)}{13}} = 0.128.
$$

于是 $\hat\theta = 0.69 \pm 0.13$。近似的 $95\%$ 置信区间 $\hat\theta\pm1.96\,\widehat{\textrm{se}}=[0.44,\,0.94]$ 从容地包含 $1/2$，因此十三次抛掷无法把这枚硬币与公平硬币区分开。要在 $95\%$ 置信度下把 $\theta$ 钉到 $\pm0.05$，大约需要 $1.96^2\,\hat\theta(1-\hat\theta)/0.05^2 = 1.96^2\cdot 0.213/0.05^2\approx 330$
次抛掷。

至关重要的是，完全相同的数字直接从损失本身得出。硬币 NLL 在 $\hat\theta$ 处的二阶导数为

$$
\ell''(\hat\theta) = \frac{n_H}{\hat\theta^2} + \frac{n_T}{(1-\hat\theta)^2}
  = \frac{9}{(9/13)^2} + \frac{4}{(4/13)^2} = 61.0,
$$

而 $1/\sqrt{61.0} = 0.128$。对硬币而言，这个吻合是精确的：由于 $n_H=n\hat\theta$、$n_T=n(1-\hat\theta)$，观测到的曲率等于
$n/\big(\hat\theta(1-\hat\theta)\big) = nI(\hat\theta)$。对任何满足我们正则性条件的模型，同样的关系在 $n$ 大时近似成立。拟合模型之后，我们可以计算 NLL 在其极小值处的曲率（其 Hessian），取其一平方根作为误差条。对参数向量，各自的误差条是逆 Hessian 对角元的平方根。深度神经网络违反这些正则性条件，:numref:`subsec_mdl-mle-limits` 解释了这套配方在那里还剩下什么。曲率还解释了本节开头的似然图：十倍的数据把曲率乘以十，把峰收窄 $\sqrt{10}\approx 3.2$ 倍。

### 一致性与渐近正态性

MLE 的方差为什么近似是 $1/(nI)$？要回答这个问题，我们首先需要确信 MLE 确实朝着正确的值前进，然后描述它如何围绕那个目标波动。来自前面各节的三件工具可以完成这项工作。从 :numref:`sec_mdl-statistics` 我们使用一致性（$\hat{\boldsymbol{\theta}}\xrightarrow{P}\boldsymbol{\theta}^\star$）和弱大数定律。从 :numref:`sec_mdl-distributions` 我们使用中心极限定理，它指出 $n$ 个 i.i.d. 均值为零、方差为 $v$ 的项之和除以 $\sqrt n$ 后依分布（$\xrightarrow{d}$）收敛到 $\mathcal N(0,v)$。

:numref:`subsec_mdl-nll-crossentropy` 的交叉熵恒等式解释了 MLE 为什么逼近真实参数。假设数据来自真实参数为 $\boldsymbol{\theta}^\star$ 的模型。由于平均 NLL 是 i.i.d. 项的平均，大数定律意味着它收敛到总体 NLL，

$$
\mathbb{E}_{\boldsymbol{\theta}^\star}\big[-\log p(x\mid\boldsymbol{\theta})\big]
  = H(p_{\boldsymbol{\theta}^\star})
  + D_{\textrm{KL}}\big(p_{\boldsymbol{\theta}^\star}\,\|\,p_{\boldsymbol{\theta}}\big),
$$

对连续密度用微分熵 $h$ 替换 $H$（:numref:`subsec_mdl-mle-densities`）。由 Gibbs 不等式（:numref:`subsec_mdl-max-entropy-derivation`），这个目标在 KL 散度为零处取得极小，即 $\boldsymbol{\theta}=\boldsymbol{\theta}^\star$。若模型是**可识别的**——即不同的参数向量总定义不同的分布——该极小值点唯一。神经网络不可识别：把一层的隐藏单元连同其入边和出边权重一起置换，参数向量改变而计算出的函数不变。对这样的模型，一致性是关于拟合分布、或产生它的参数等价类的陈述，而不是关于单个参数向量的陈述。

我们不加证明地陈述一致性保证：cite:`Wasserman.2013`。当四个条件成立时 MLE 是一致的：数据 i.i.d. 来自 $p_{\boldsymbol{\theta}^\star}$；模型可识别；总体最优值分得足够开，即远离 $\boldsymbol{\theta}^\star$ 的 $\boldsymbol{\theta}$ 不会任意接近最优值（在目标连续的紧参数集上，唯一性即足够）；并且平均 NLL 在 $\boldsymbol{\theta}$ 上一致收敛到总体 NLL。一致性是一个容易被忽视的精微要求：大数定律保证在每固定的 $\boldsymbol{\theta}$ 处收敛，而仅有逐点收敛并不迫使极小值点也收敛。当然，对硬币来说不需要任何定理：$\hat\theta = n_H/n\to\theta^\star$ 直接由大数定律得出。

一致性告诉我们 $\hat{\boldsymbol{\theta}}$ 落在哪里。要得到误差条，我们需要它围绕 $\boldsymbol{\theta}^\star$ 波动的大小和形状。对标量参数 $\theta$，推导只需三小步，而其中唯一聪明的想法是对一阶最优性条件而非 NLL 本身做 Taylor 展开。记 $S_n(\theta)=\sum_i s(x_i;\theta)$ 为总计分。

**I.** 由定义，MLE 满足 $S_n(\hat\theta)=0$。把 $S_n(\hat\theta)$ 在 $\theta^\star$ 附近展开到一阶，得到

$$
0 = S_n(\hat\theta) \approx S_n(\theta^\star) + S_n'(\theta^\star)\,(\hat\theta-\theta^\star).
$$

**II.** 解出估计误差并乘以 $\sqrt n$，把它写成两个平均之比，

$$
\sqrt n\,(\hat\theta-\theta^\star) \approx
\frac{S_n(\theta^\star)/\sqrt n}{-S_n'(\theta^\star)/n}.
$$

**III.** 分子是 $n$ 个 i.i.d. 计分之和，每个均值为零、方差为 $I(\theta^\star)$，再除以 $\sqrt n$；由中心极限定理，它依分布收敛到 $\mathcal N\big(0, I(\theta^\star)\big)$。分母是 $n$ 个 i.i.d. 项 $-\partial_\theta s(x_i;\theta^\star)$ 的平均，由信息恒等式其期望为 $I(\theta^\star)$；由大数定律，它收敛到 $I(\theta^\star)$。方差为 $I$ 的高斯除以常数 $I$，得到方差为 $I/I^2=1/I$ 的高斯。

注意 Fisher 信息的两种形式在此多么干净地相遇：分子使用计分的方差，而分母使用期望曲率。信息恒等式使两者等于同一个数 $I$，这正是最终公式如此简单的原因。向量情形遵循完全相同的带矩阵的代数，得到协方差 $I^{-1}II^{-1}=I^{-1}$。严格的证明还要控制 Taylor 余项，这正是下面命题中可积曲率界的作用。

**命题（渐近正态性）。** *在正则性条件、上面的一致性条件，以及界 $\lVert\nabla^2_{\boldsymbol{\theta}}\log p(x\mid\boldsymbol{\theta})\rVert\le M(x)$（$\mathbb{E}_{\boldsymbol{\theta}^\star}[M(x)]<\infty$，对 $\boldsymbol{\theta}^\star$ 附近的所有 $\boldsymbol{\theta}$）之下，*

$$
\sqrt{n}\,\big(\hat{\boldsymbol{\theta}} - \boldsymbol{\theta}^\star\big)
  \;\xrightarrow{d}\; \mathcal{N}\!\big(\mathbf{0},\; I(\boldsymbol{\theta}^\star)^{-1}\big)
$$
:eqlabel:`eq_mdl-asymptotic-normality`

:cite:`Wasserman.2013`。我们不会证明超出上述三步的内容，但它是本节的中心结果：误差条、MLE 的有效性以及理论的极限都建立在它之上。平实地讲，MLE 的估计误差近似高斯，以 $1/\sqrt n$ 的速率收缩，协方差由逆 Fisher 信息给出。在有限 $n$ 时我们使用近似 $\textrm{Cov}(\hat{\boldsymbol{\theta}})\approx I(\boldsymbol{\theta}^\star)^{-1}/n$，这正是我们对硬币使用的误差条。特别地，把误差条减半需要四倍的数据。当模型被错误设定时，$I$ 的方差形式与曲率形式不再重合，协方差变成 :numref:`subsec_mdl-mle-limits` 的“三明治”公式。

要在一个非平凡场景中检验渐近正态性，我们需要一个 MLE 不是样本均值的模型，柯西位置模型正合适。它的似然方程 $\sum_i 2u_i/(1+u_i^2)=0$ 没有封闭形式的解，因此我们用 **Fisher 打分**（Fisher scoring）数值求解，它就是把期望曲率 $nI=n/2$ 替换观测曲率的牛顿法：

$$
\theta \leftarrow \theta + \frac{S_n(\theta)}{nI} = \theta + \frac{2}{n}\,S_n(\theta).
$$

用 $nI$ 替换观测曲率不只是图方便：期望曲率总是正的，而柯西 NLL 的观测曲率在远离极小值处可能变为负，使朴素的牛顿步爬向上坡。我们把每轮运行初始化在样本中位数——它已经接近解——并在 $\theta^\star=0$ 处拟合 $4{,}000$ 个 $n=100$ 观测的数据集，每个用十步打分。如果渐近近似在 $n=100$ 时已经准确，$\sqrt n\,\hat\theta$ 的直方图应当匹配 $\mathcal N(0, 1/I)=\mathcal N(0,2)$。

```{.python .input #mdl-maximum-likelihood-estimator-theory-why-maximum-likelihood-works}
reps, n = 4000, 100
x = np.random.default_rng().standard_cauchy((reps, n))  # theta* = 0
theta = np.median(x, axis=1)
for _ in range(10):  # Fisher scoring: theta += S_n / (n I) with I = 1/2
    u = x - theta[:, None]
    theta += (2 / n) * (2 * u / (1 + u**2)).sum(axis=1)
z = np.sqrt(n) * theta  # sqrt(n) (theta_hat - theta*)
hist, edges = np.histogram(z, bins=40, range=(-5, 5), density=True)
grid = np.linspace(-5, 5, 201)
d2l.plot([(edges[:-1] + edges[1:]) / 2, grid],
         [hist, np.exp(-grid**2 / 4) / np.sqrt(4 * np.pi)],
         'sqrt(n) * theta_hat', 'density', legend=['4,000 data sets', 'N(0, 2)'])
print(f'standard deviation of sqrt(n) * theta_hat: {z.std():.2f}')
```

直方图在中心、宽度和高度上都跟住了预测的曲线。跨运行来看，$\sqrt n\,\hat\theta$ 的标准差落在约 $1.40$ 与 $1.47$ 之间，接近渐近极限 $\sqrt2\approx 1.41$；在 $n=100$ 时方差仍比其极限值高出几个百分点。

### Cramér--Rao 界
:label:`subsec_mdl-cramer-rao`

$1/(nI)$ 的方差算好吗？有没有更聪明的估计量能击败它？事实证明，Fisher 信息还设立了一道硬性下限，任何平均而言正确的估计量都无法突破。回忆 :numref:`sec_mdl-statistics`：若 $\mathbb{E}_\theta[\tilde\theta]=\theta$ 对每个 $\theta$ 成立，则估计量 $\tilde\theta$ 是*无偏的*。

**命题（Cramér--Rao 界）。** *在正则性条件下，来自 $n$ 个 i.i.d. 观测的标量参数的任何无偏估计量 $\tilde\theta$ 满足*

$$
\textrm{Var}\big(\tilde\theta\big) \;\ge\; \frac{1}{n\,I(\theta)}
$$
:eqlabel:`eq_mdl-cramer-rao`

:cite:`Cramer.1946,Radhakrishna-Rao.1945`。换言之，没有无偏估计量能比似然的曲率所允许的更精确。证明只花三行，其唯一的想法是把估计量与计分关联起来。

**证明。** 设 $S_n=\partial_\theta\log P(X\mid\theta)$ 为整个数据集的计分，它是 $n$ 个独立的逐样本计分之和；其均值为零，方差为 $nI(\theta)$。无偏性断言 $\int\tilde\theta(X)\,P(X\mid\theta)\,dX=\theta$。在积分号下对两边求导并代入 $\partial_\theta P = P\,S_n$，得

$$
1 = \int \tilde\theta(X)\,S_n\,P(X\mid\theta)\,dX
  = \mathbb{E}\big[\tilde\theta\,S_n\big]
  = \textrm{Cov}\big(\tilde\theta,\,S_n\big),
$$

其中最后一个等号使用 $\mathbb{E}[S_n]=0$。对协方差应用 Cauchy--Schwarz 不等式，得
$1\le\textrm{Var}(\tilde\theta)\textrm{Var}(S_n)=\textrm{Var}(\tilde\theta)\,nI(\theta)$。
$\blacksquare$

无偏性通过左端的“$1$”进入，而固定支撑集则在我们于积分号下求导时进入；习题
:exref:`ex_mdl-maximum-likelihood-moving-support` 构造了一个当支撑集随 $\theta$ 移动时能击败该界的无偏估计量。对向量参数，界在半正定序下推广为
$\textrm{Cov}(\tilde{\boldsymbol{\theta}}) \succeq I(\boldsymbol{\theta})^{-1}/n$。

MLE 的极限方差 :eqref:`eq_mdl-asymptotic-normality` 恰好等于这个下限，使 MLE *渐近有效*：在大样本极限下，没有无偏估计量能达到更小的方差。对硬币，这个下限在每个有限 $n$ 处都被取到，而不仅是在极限中，因为 $n_H/n$ 是方差为 $\theta(1-\theta)/n = 1/(nI)$ 的无偏样本均值。不过一般而言，MLE 只在 $n\to\infty$ 时到达下限。在有限 $n$ 时它可能有偏，此时该界对它不适用，正如接下来对高斯方差将看到的。

渐近有效性在实践中有多要紧？在柯西位置模型上，样本中位数是天然的竞争者，样本均值则是天真的那一个；由对称性，MLE 和中位数都无偏。$n$ 倍方差的 Cramér--Rao 下限是 $1/I=2$，而中位数的渐近理论预测 $\pi^2/4\approx 2.47$。在阅读下面的输出之前，先猜猜样本均值会怎样。该单元复用我们的 $4{,}000$ 个数据集。

```{.python .input #mdl-maximum-likelihood-the-cram-r-rao-bound}
print(f'n Var(MLE) = {n * theta.var():.2f}, '
      f'n Var(median) = {n * np.median(x, axis=1).var():.2f}, '
      f'n Var(mean) = {n * x.mean(axis=1).var():.3g}')
```

MLE 落在约 $1.9$ 与 $2.2$ 之间，正好在下限 $2$ 附近，而中位数坐在 $2.5$ 附近；MLE 用少约 $20\%$ 的观测达到相同的误差条。与此同时，样本均值表现出巨大的方差，并且从一次运行到另一次运行剧烈波动：$n$ 个独立柯西变量的平均仍是柯西的，因此平均根本帮不上忙。

### 理论的极限
:label:`subsec_mdl-mle-limits`

上面的保证在所述正则性条件下、并在 $n\to\infty$ 的极限中成立。下面前四种情形各自破坏其中一个条件，并在习题中展开。第五种情形——被错误设定的模型——是每个深度学习实践者都身处其中的领域，所以我们在这里考察它。

- *有限样本偏差。* 高斯方差的 MLE 把残差平方和除以 $n$，平均而言把 $\sigma^2$ 低估了因子 $(n-1)/n$（:numref:`sec_mdl-statistics`）。MLE 在极限中最优，而不是在每个 $n$ 都无偏。
- *边界。* 当真实参数靠近其取值范围的边缘时——比如偏差为 $0.95$ 的硬币——高斯近似需要多得多的数据才能变准：起支配作用的是稀有结果的期望计数，而不是单独的 $n$。在边界本身上，MLE 甚至可能不存在（习题 :exref:`ex_mdl-maximum-likelihood-small-samples-boundary`）。
- *随参数移动的支撑集。* 对 $[0,\theta]$ 上的均匀分布，MLE 是 $\max_i x_i$。其误差以 $1/n$ 而非 $1/\sqrt n$ 的速率收缩，并且一个无偏的重缩放能击败 Cramér--Rao 下限（习题 :exref:`ex_mdl-maximum-likelihood-moving-support`）。
- *奇异信息。* ReLU 网络的重缩放对称性给 Fisher 矩阵 $I$ 一个零特征向量，因此 $I^{-1}$ 不存在（习题
  :exref:`ex_mdl-maximum-likelihood-relu-symmetries`）。

*错误设定（misspecification）。*当模型族中没有任何成员 $p_{\boldsymbol{\theta}}$ 与真实的数据生成分布匹配时，MLE 收敛到使与真值的 KL 散度最小的参数 :cite:`White.1982`。期望计分在那个极限处仍为零，但计分的方差 $B$ 与 NLL 的期望曲率 $A$ 不再一致。于是我们推导的第 III 步给出方差 $B/A^2$ 而非 $1/I$，矩阵形式即*三明治*协方差 $\mathbf A^{-1}\mathbf B\mathbf A^{-1}$（习题
:exref:`ex_mdl-maximum-likelihood-sandwich`）。例如，考虑用率为 $\lambda$ 的泊松模型去拟合均值为 $m$、方差为 $m+m^2/\alpha$ 的过度离散计数。由于泊松 MLE 是样本均值，它仍恢复 $m$，真实方差为 $(m+m^2/\alpha)/n$。然而泊松模型的 Fisher 信息 $I=1/\lambda$ 预测方差 $m/n$，太小了因子 $1+m/\alpha$ 倍——当 $m=4$、$\alpha=2$ 时就是 $3$ 倍。

深度神经网络既被错误设定又不可识别，因此我们无法给单个权重附上经典误差条。理论仍然支持的是关于拟合出的预测分布的陈述，参数对称性不改变它。Fisher 矩阵本身将在本书后面出现两次：作为参数族中相邻分布之间 KL 散度的局部曲率（Hessian）（:numref:`sec_mdl-divergences-distances`），以及作为自然梯度优化所用的预条件子（:numref:`sec_mdl-adaptive-stochastic-methods`）。

## MAP 估计与正则化
:label:`subsec_mdl-map`

十三次抛掷给了我们一个合理的估计；三次抛掷却可能彻底击垮极大似然。假设三次抛掷都是正面（HHH）。MLE 是 $\hat\theta=3/3=1$，它给反面分配的概率为零，因此我们随后观测到的第一个反面就带来无穷大的 NLL。任何基于计数的分类器，一旦遇到训练中从未见过的特征-类别组合，都会面临完全相同的病态。凡是摆弄过硬币的人都不会相信三次正面证明反面不可能。我们需要一种有原则的方式，在看任何数据之前就表达出“硬币很少完全一边倒”。

参数上的概率分布捕捉了这样的先验知识。极大似然没有给它留位置，因为它只在数据集上放概率。引入**先验** $p(\boldsymbol{\theta})$ 后，贝叶斯法则把先验与似然结合，产生在给定观测数据下参数的分布：

$$
p(\boldsymbol{\theta}\mid X)
  = \frac{P(X\mid\boldsymbol{\theta})\,p(\boldsymbol{\theta})}{P(X)},
\qquad
P(X) = \int P(X\mid\boldsymbol{\theta})\,p(\boldsymbol{\theta})\,d\boldsymbol{\theta}.
$$
:eqlabel:`eq_mdl-bayes-theta`

左端是**后验**，代表我们看过数据后更新的信念。分母是**证据**（evidence），即数据对所有参数值取平均后的边际概率；关键在于它不依赖 $\boldsymbol{\theta}$。**最大后验**（maximum a posteriori，MAP）估计是后验的众数（峰）。由于证据对 $\boldsymbol{\theta}$ 是常数，最大化后验并取负对数，得到

$$
\begin{aligned}
\hat{\boldsymbol{\theta}}_{\textrm{MAP}}
  &= \mathop{\mathrm{argmax}}_{\boldsymbol{\theta}}\, P(X\mid\boldsymbol{\theta})\,p(\boldsymbol{\theta}) \\
  &= \mathop{\mathrm{argmin}}_{\boldsymbol{\theta}}\,
    \Big[\underbrace{-\textstyle\sum_i \log p(x_i\mid\boldsymbol{\theta})}_{\textrm{data fit (NLL)}}
       \;\underbrace{-\log p(\boldsymbol{\theta})}_{\textrm{penalty}}\Big].
\end{aligned}
$$
:eqlabel:`eq_mdl-map`

因此 MAP 估计最小化熟悉的 NLL 加上一个加性惩罚——负对数先验。给极端参数值分配低概率的先验会惩罚它们，扮演的正是正则化器的角色。对 HHH，一个等价于加一个想象正面和一个想象反面的先验（下文的 $\mathrm{Beta}(2,2)$ 先验）给出 $\hat\theta_{\textrm{MAP}}=(3+1)/(3+2)=4/5$。随后的一个反面于是付出 $-\log(1/5)=1.6$ 奈特，是有限的惊讶而非无穷。

### 高斯先验与权重衰减
:label:`subsec_mdl-gaussian-prior-weight-decay`

权重衰减——深度学习的标准正则化器——正是高斯先验的 MAP 惩罚。这对 $L_2$ 惩罚形式的权重衰减成立；与 Adam 一起使用的解耦变体（:numref:`sec_adamw`）不再严格是 MAP 惩罚。:numref:`sec_weight_decay` 曾对线性回归导出这一对应；这里我们用本节的记号对任何具有高斯目标噪声的模型陈述它。假设每个参数先验地小且独立，$\theta_j \sim \mathcal{N}(0,\tau^2)$，其中 $\tau$ 反映我们期望的典型幅度。先验密度正比于 $\exp\!\big(-\lVert\boldsymbol{\theta}\rVert_2^2/(2\tau^2)\big)$，因此其负对数在相差一个常数意义下等于 $\lVert\boldsymbol{\theta}\rVert_2^2/(2\tau^2)$。把它与高斯 NLL :eqref:`eq_mdl-gaussian-nll` 结合，MAP 目标 :eqref:`eq_mdl-map` 变成

$$
\hat{\boldsymbol{\theta}}_{\textrm{MAP}}
  = \mathop{\mathrm{argmin}}_{\boldsymbol{\theta}}\;
    \frac{1}{2\sigma^2}\sum_{i}(y_i-\hat y_i)^2
      + \frac{1}{2\tau^2}\lVert\boldsymbol{\theta}\rVert_2^2 .
$$

乘以正常数 $\sigma^2/n$ 不改变极小值点，并恢复 :numref:`sec_weight_decay` 的权重衰减目标，

$$
\frac{1}{n}\sum_{i=1}^n \frac12\big(y_i-\hat y_i\big)^2 + \frac{\lambda}{2}\lVert\boldsymbol{\theta}\rVert_2^2,
\qquad \lambda = \frac{\sigma^2}{n\tau^2}.
$$

像本书通常所做的那样让偏置 $b$ 不受惩罚，对应于 $b$ 上的平坦先验。注意平均损失中的惩罚权重 $\lambda$ 按 $1/n$ 缩小：先验在数据稀缺时最要紧，并随样本增大而淡出。:numref:`subsec_mdl-weight-decay-duality` 把同一个惩罚等价地解释为对权重范数的约束。

把高斯先验换成尺度为 $s$ 的*拉普拉斯*先验
$p(\boldsymbol{\theta})\propto e^{-\lVert\boldsymbol{\theta}\rVert_1/s}$，产生 $L_1$ 惩罚 $\lVert\boldsymbol{\theta}\rVert_1/s$，它在零处的尖锐折点鼓励精确的零，从而稀疏的参数向量。:numref:`fig_mdl-prob-map-prior` 在一维中画出了这场拔河：NLL 把估计拉向 MLE，负对数先验把它拉向先验均值，MAP 估计则停在两者之间。

![最大后验在数据与先验之间取得平衡。负对数似然（蓝色）在 MLE 处最小；加上以先验均值为中心的高斯先验的负对数（橙色，虚线）产生 MAP 目标（绿色），把极小值从 MLE 拉向先验均值。更紧的先验（更小的 $\tau$）拉得更狠，而当 $\tau\to\infty$ 时先验变平，MAP 退化为 MLE。](../img/mdl-prob-map-prior.svg)
:label:`fig_mdl-prob-map-prior`

同一幅图让两个极限情形一目了然。当先验变平（$\tau\to\infty$ 或 $s\to\infty$）时惩罚消失；当样本量 $n$ 增大时，NLL 随 $n$ 成比例加深而先验保持不变。无论哪种极限，MAP 都收敛回 MLE。

### Beta 先验与伪计数
:label:`subsec_mdl-beta-map`

对硬币，参数 $\theta$ 落在 $[0,1]$ 上，使 Beta 族成为自然的先验。$a,b>0$ 的 $\mathrm{Beta}(a,b)$ 先验的密度正比于 $\theta^{a-1}(1-\theta)^{b-1}$。把它与硬币似然 :eqref:`eq_mdl-coin-like` 相乘，只是把观测计数加到指数上，因此后验仍在 Beta 族中——这正是 :numref:`sec_mdl-exponential-family` 的共轭更新：

$$
p(\theta\mid X) \;\propto\; \theta^{\,n_H + a - 1}\,(1-\theta)^{\,n_T + b - 1}.
$$

这个后验与一枚有 $n_H+a-1$ 次正面、$n_T+b-1$ 次反面的硬币似然具有完全相同的函数形式。只要两个指数都为正，最大化它就与求硬币的 MLE 完全一样：“正面指数除以总指数”：

$$
\hat\theta_{\textrm{MAP}} \;=\; \frac{n_H + a - 1}{n + a + b - 2},
\qquad n = n_H + n_T.
$$
:eqlabel:`eq_mdl-beta-map`

于是对后验众数而言，先验的作用相当于在取经验频率之前给样本追加 $a-1$ 个想象正面和 $b-1$ 个想象反面。这与 :numref:`sec_mdl-exponential-family` 的约定一致：$a$ 与 $b$ 是后验*均值*的*伪计数*，而 $a-1$ 与 $b-1$ 是后验众数的伪计数。$\mathrm{Beta}(2,2)$ 先验给众数加上每种结果一次想象抛掷，把我们的 $9/13\approx 0.692$ 移到 $(9+1)/(13+2) = 2/3$，把 HHH 移到 $4/5$。一个强的 $\mathrm{Beta}(30,30)$ 先验把 MAP 估计锚定在 $1/2$ 附近，直到观测到的抛掷压过它那 $58$ 次想象抛掷。

这两种摘要在一个经典公式中相遇。在平坦先验 $\mathrm{Beta}(1,1)$ 下，后验均值是拉普拉斯继承法则 $(n_H+1)/(n+2)$ :cite:`Laplace.1814`，在基于计数的分类器中以加一平滑之名广为人知。同一个比值恰是 $\mathrm{Beta}(2,2)$ 下的 MAP 估计，而平坦 $\mathrm{Beta}(1,1)$ 先验下的 MAP 只返回朴素的 MLE。因此加一平滑是平坦先验下的后验均值，而不是平坦先验的 MAP 估计。

### 后验众数与后验分布
:label:`subsec_mdl-map-vs-posterior`

后验众数有一个微妙的弱点：它依赖于我们如何参数化模型。在非线性的变量替换下，概率密度会被一个 Jacobian 因子相乘，这使得它的峰移动，即便所有区域的概率保持不变。$\mathrm{Beta}(1,1)$ 先验在 $\theta$ 中是平坦的，然而用对数几率 $\eta=\log\frac{\theta}{1-\theta}$ 表达的完全相同的信念却不平坦，在 $\eta$ 中取 MAP 会给出 $10/15$ 而非 $9/13$（习题
:exref:`ex_mdl-maximum-likelihood-map-log-odds`）。似然没有 Jacobian，因为它的值是直接附着在参数空间点上的数据概率。因此 MLE 是**等变的**（equivariant）：若 $\hat\theta$ 是 $\theta$ 的 MLE，则对任何一一变换 $g$，$g(\hat\theta)$ 是 $g(\theta)$ 的 MLE :cite:`Wasserman.2013`。例如，硬币对数几率的 MLE 就是 $\log\frac{9/13}{4/13}=\log\frac94$。这就是为什么极大似然被定义成不使用先验，而不是“平坦先验下的 MAP”——后者的答案会随我们重写参数而移动。等变性也有自己的代价：正如同一个习题所示，在任何重参数化下都等变且都无偏的估计量并不存在。

更深一层的局限是：MAP 和 MLE 一样，把我们的知识坍缩成单个参数向量。完整的后验 $p(\boldsymbol{\theta}\mid X)$ 刻画了看过数据后参数仍有多大的不确定性。通过对这种不确定性取平均来做预测——$\int p(x\mid\boldsymbol{\theta})\,p(\boldsymbol{\theta}\mid X)\,d\boldsymbol{\theta}$——把参数的不确定性纳入考量，而代入众数则把它丢弃。由于这样的积分很少有封闭形式，近似它们是 :numref:`sec_mdl-bayesian-computation` 的主题。

一个更迫近的障碍先来。本节的一切都假定我们可以把每条观测的概率直接写成参数的函数。当每个数据点来自若干隐藏来源之一、而我们又观测不到是哪一个时，这个概率变成对隐藏可能性的求和，而和的对数不再干净地分裂成简单的项。:numref:`sec_mdl-latent-em-elbo` 展示该优化什么。

## 小结

极大似然选择使观测数据最有可能出现的那些参数；在实践中，这意味着最小化负对数似然——一个逐样本惊讶度之和。大多数标准训练损失都以这种方式从噪声模型的选择中产生：平方误差来自高斯噪声，绝对误差来自拉普拉斯噪声，交叉熵来自离散结果，其中平均损失永远不低于经验频率的熵。同一个损失的曲率量化精度：在正则性条件下，MLE 的误差近似高斯，方差为 $1/(nI)$，其中 Fisher 信息 $I$ 既是计分的方差又是 NLL 的期望曲率，与无偏估计量的 Cramér--Rao 下限吻合。这些经典保证在模型被错误设定或不可识别时失效，而深度神经网络两者兼备。最后，引入先验把 MAP 估计变成 NLL 加正则化器：高斯先验给出权重衰减，Beta 先验加上伪计数，不过 MAP 估计仍把后验坍缩成单点。

## 习题

1. **交叉熵下限。** 对离散结果，平均 NLL 由 :numref:`subsec_mdl-nll-crossentropy` 等于
   $H(\hat p_{\textrm{data}})+D_{\textrm{KL}}(\hat p_{\textrm{data}}\,\|\,p_{\boldsymbol{\theta}})$，因此不可能低于经验熵。
    1. 对 $9$ 次正面、$4$ 次反面的硬币序列，以奈特为单位求出这个下限，以及公平硬币模型 $\theta=1/2$ 的 KL 差距。
    1. 一个分类器建模 $p(y\mid\mathbf x)$，并可以对每个不同输入分别表示标签上的任意分布。证明它在训练集上可达到的最小平均 NLL 是经验条件熵
       $\sum_{\mathbf x}\hat p_{\textrm{data}}(\mathbf x)\,H\big(\hat p_{\textrm{data}}(\cdot\mid\mathbf x)\big)$。
       对一个二元任务求出它的值：该任务有 $100$ 个不同输入，每个出现 $10$ 次，且在恰好一次出现中带着错误标签。
    1. 现在假设每个训练输入只出现一次，如同典型的图像数据集。(b) 的下限是多少？为什么此时接近零的训练损失对标签的嘈杂程度什么也说明不了？我们可以测量的哪个量以总体条件熵 $H(Y\mid X)$ 为下限？
   :exlabel:`ex_mdl-maximum-likelihood-cross-entropy-floor`

1. **可学习的噪声方差。** 高斯 NLL :eqref:`eq_mdl-gaussian-nll` 把方差 $\sigma^2$ 固定。这里方差也被学习。
    1. 设一个共享的 $\sigma^2$ 是与 $\boldsymbol{\theta}$ 并列的参数。在固定 $\boldsymbol{\theta}$ 下对 $\sigma^2$ 最小化 NLL，证明剩余的目标是 $\tfrac n2\log\big(\tfrac1n\sum_i(y_i-\hat y_i)^2\big)$ 加一个常数。对 $\boldsymbol{\theta}$ 的极小值点还是最小二乘拟合吗？
    1. 一个网络对每个输入输出均值 $\hat y(\mathbf x)$ 和方差 $\hat\sigma^2(\mathbf x)>0$。在相差一个加性常数的意义下，它在训练集上的 NLL 为

       $$\sum_{i=1}^n\Big[\frac{(y_i-\hat y(\mathbf x_i))^2}{2\hat\sigma^2(\mathbf x_i)}+\frac12\log\hat\sigma^2(\mathbf x_i)\Big].$$

       证明：若网络能在收缩方差的同时精确拟合一个训练点，则该目标下方无界。:numref:`sec_mdl-latent-em-elbo` 中高斯混合似然的哪个性质有相同的原因？
    1. 计算样本 $i$ 的项对 $\hat y(\mathbf x_i)$ 的梯度。假设预测方差跟踪残差平方，$\hat\sigma^2(\mathbf x_i)\approx r_i^2$，其中 $r_i=y_i-\hat y(\mathbf x_i)$。此时梯度的大小如何依赖于 $|r_i|$？与平方误差相比如何？在当前拟合较差的区域，这种加权对均值的拟合有什么作用 :cite:`Seitzer.Tavakoli.Antic.ea.2022`？
   :exlabel:`ex_mdl-maximum-likelihood-learned-noise-variance`

1. **不是似然的损失。** 设 $\phi(y,o)$ 是标签 $y$ 和模型输出 $o$ 的损失，并设 $Z(o)=\sum_y e^{-\phi(y,o)}$。若 $Z(o)$ 不依赖 $o$，则 $e^{-\phi(y,o)}/Z$ 是给定 $o$ 时 $y$ 的条件分布，其 NLL 为 $\phi$ 加常数，因此最小化 $\phi$ 就是极大似然。
    1. 对标签 $y\in\{-1,+1\}$，证明 logistic 损失 $\phi(y,o)=\log(1+e^{-yo})$ 满足 $Z(o)=1$，并指出模型给 $y=+1$ 分配的概率。
    1. 对支持向量机的合页损失 $\phi(y,o)=\max(0,1-yo)$ 计算 $Z(o)$，分别在 $|o|\le1$ 和 $|o|>1$ 时。得出结论：合页损失在相差一个常数的意义下不是任何给定 $o$ 时 $y$ 的条件分布的 NLL。要得到 $e^{-\phi(y,o)}/Z(o)$ 的 NLL，必须在合页损失上加上哪一项？当 $|o|$ 增大时那一项如何变化？
    1. 对实值目标 $y$ 和预测 $\hat y$，取任何残差的损失 $\phi(y,\hat y)=\rho(y-\hat y)$（满足 $\int e^{-\rho(r)}\,dr<\infty$），例如 Huber 损失。证明 $Z(\hat y)=\int e^{-\rho(y-\hat y)}\,dy$ 不依赖 $\hat y$。为什么这个条件对此类回归损失自动成立，而对分类损失却是限制？
   :exlabel:`ex_mdl-maximum-likelihood-losses-not-likelihoods`

1. [code] **边界：可分数据与稀有结果。** 当最优参数落在取值范围的边缘上时，极大似然会表现失常。
    1. 两个带标签的点，$x=-1$ 配 $y=0$、$x=+1$ 配 $y=1$，用不带偏置的 logistic 回归 $P(y=1\mid x)=\operatorname{sigmoid}(wx)$ 拟合。证明 NLL 为 $2\log(1+e^{-w})$，它对每个 $w$ 递减并趋于 $0$，而没有任何有限的 $w$ 取到它。正文中的哪个硬币序列有同样的问题？$w\to\infty$ 对 $x=0.1$ 处的新点预测什么？
    1. 加入先验 $w\sim\mathcal N(0,\tau^2)$。证明 MAP 估计满足 $2\operatorname{sigmoid}(-w)=w/\tau^2$，并对 $\tau=1$ 数值求解。推广：对任何线性可分数据集，logistic NLL 的下确界为 $0$ 且没有极小值点，而高斯先验恢复出有限的 MAP 估计。
    1. 对硬币，$\hat\theta=n_H/n$ 的偏度为 $(1-2\theta)/\sqrt{n\theta(1-\theta)}$。对 $\theta=0.7$ 与 $\theta=0.95$ 在 $n=400$ 时求它的值，并找出 $\theta=0.95$ 在哪个 $n$ 处达到 $\theta=0.7$ 在 $n=400$ 时的偏度。对接近 $1$ 的 $\theta$，用期望反面次数 $n(1-\theta)$ 表示偏度。为什么决定高斯极限是否准确的正是这个计数，而不是 $n$？
    1. 模拟 $20{,}000$ 个 $n=400$ 次抛掷的数据集
       (`rng.binomial(n, theta, 20000) / n`)，并把 $\sqrt n(\hat\theta-\theta)$ 在 $\theta=0.7$ 与 $\theta=0.95$ 时的直方图与 $\mathcal N\big(0,\theta(1-\theta)\big)$ 比较。描述 $\theta=0.95$ 的直方图如何偏离曲线。
   :exlabel:`ex_mdl-maximum-likelihood-small-samples-boundary`

1. **对数几率中的 MAP。** 用对数几率 $\eta=\log\frac{\theta}{1-\theta}$ 参数化硬币，使 $\theta=\operatorname{sigmoid}(\eta)$、$\frac{d\theta}{d\eta}=\theta(1-\theta)$。保留 $\theta$ 上的均匀先验 $\mathrm{Beta}(1,1)$ 以及 $9$ 次正面、$4$ 次反面的序列。
    1. 用密度的换元公式 $p_\eta(\eta)=p_\theta(\theta)\,\lvert d\theta/d\eta\rvert$（:numref:`sec_mdl-joint-distributions`）求出这个信念蕴含的 $\eta$ 的先验密度。证明它就是 logistic 密度 $e^{-\eta}/(1+e^{-\eta})^2$，即 $\log\frac{U}{1-U}$（$U$ 均匀分布）的分布，并不用计算、用逆变换抽样解释这个结果。
    1. 求 $\eta$ 的 MAP 估计并映射回 $\theta$。把它与 $\theta$ 参数化中的 MAP 估计、:numref:`subsec_mdl-map-vs-posterior` 中的 MLE $\log\frac94$、以及拉普拉斯继承法则比较。
    1. 对一般的先验 $\mathrm{Beta}(a,b)$ 与计数 $n_H,n_T$ 重复 (b)。对数几率 MAP 估计复现了 $\theta$ 的后验的哪种摘要？
    1. MLE 是等变的，因此 $\theta^2$ 的 MLE 是 $\hat\theta^2$。证明其偏差为 $\mathbb{E}[\hat\theta^2]-\theta^2=\textrm{Var}(\hat\theta)=\theta(1-\theta)/n$，并在 $\theta=9/13$、$n=13$ 处求值。得出结论：不存在在任何光滑一一重参数化下等变且对它们都无偏的估计量。
   :exlabel:`ex_mdl-maximum-likelihood-map-log-odds`

1. **ReLU 网络的对称性。** ● 考虑网络
   $f_{\boldsymbol{\theta}}(x)=\sum_{j=1}^h a_j\,\mathrm{ReLU}(w_jx)$，输入为标量 $x$，参数为 $\boldsymbol{\theta}=(a_1,w_1,\ldots,a_h,w_h)$，以及固定 $\sigma^2$ 的回归模型 $y\sim\mathcal N(f_{\boldsymbol{\theta}}(x),\sigma^2)$。可识别性在
   :numref:`subsec_mdl-mle-estimator-theory` 中定义。
    1. 证明把 $(a_j,w_j)$ 换成 $(c\,a_j,\,w_j/c)$（任意 $c>0$）不改变 $f_{\boldsymbol{\theta}}$。当没有两个单元重合时，置换隐藏单元能产生多少个具有相同函数的不同参数向量？
    1. 由 :eqref:`eq_mdl-fisher` 证明该模型的 Fisher 信息为
       $I(\boldsymbol{\theta})=\mathbb{E}_x\big[\nabla_{\boldsymbol{\theta}}f_{\boldsymbol{\theta}}(x)\,\nabla_{\boldsymbol{\theta}}f_{\boldsymbol{\theta}}(x)^\top\big]/\sigma^2$。
       把 (a) 的重缩放对 $c$ 在 $c=1$ 处求导，找出满足 $I(\boldsymbol{\theta})\mathbf v=\mathbf 0$ 的非零向量 $\mathbf v$。:eqref:`eq_mdl-asymptotic-normality` 背后的哪个假设失效了？
    1. 均方误差 $\tfrac1n\sum_i(y_i-f_{\boldsymbol{\theta}}(x_i))^2$ 对 $a_j$ 的 Hessian 元为 $\tfrac2n\sum_i\mathrm{ReLU}(w_jx_i)^2$。这个元在 (a) 的重缩放下如何变化？算出对 $w_j$ 的元，并解释为什么对 ReLU 单元它不含残差项（在折点 $w_jx_i=0$ 之外）。它在重缩放下如何变化？这对基于 Hessian 特征值的极小值平坦度度量意味着什么 :cite:`Dinh.Pascanu.Bengio.ea.2017`？
   :exlabel:`ex_mdl-maximum-likelihood-relu-symmetries`

1. **移动的支撑集。** ● 设 $x_1,\ldots,x_n$ 在 $[0,\theta]$（未知 $\theta>0$）上独立且均匀分布。该模型违反了 :numref:`subsec_mdl-mle-estimator-theory` 的一条正则性条件。
    1. 写出作为 $\theta$ 函数的似然，证明 MLE 是 $\hat\theta=\max_i x_i$。为什么令导数为零找不到它？
    1. 证明对 $0\le t\le n\theta$ 有
       $P\big(n(\theta-\hat\theta)>t\big)=\big(1-\tfrac{t}{n\theta}\big)^n$，并求 $n\to\infty$ 时的极限。误差以 $n$ 的哪个速率收缩？极限是高斯的吗？
    1. 在支撑集上，计分为 $s(x;\theta)=-1/\theta$。计算 $\mathbb{E}_\theta[s]$。均值零计分推导的哪一步失效了（比较
       :numref:`sec_mdl-expectation-gradients` 的习题
       :exref:`ex_mdl-integral-calculus-moving-support`）？
    1. 无偏估计量 $\tfrac{n+1}{n}\hat\theta$ 的方差为 $\theta^2/(n(n+2))$。把它与 :eqref:`eq_mdl-cramer-rao` 将给出的作为下限的值 $1/(n\,\mathbb{E}_\theta[s^2])$ 比较。该界证明的哪一步在此失效？
   :exlabel:`ex_mdl-maximum-likelihood-moving-support`

1. [extended] **错误设定与三明治。** ●● 本题在 Fisher 信息两种形式不同时完成渐近正态性的启发式推导。当模型族中没有成员是数据生成律时，MLE 收敛到使总体 KL 散度最小的伪真参数 $\boldsymbol{\theta}^\dagger$（:numref:`subsec_mdl-mle-limits`），其散布不再是 $I^{-1}/n$
   :cite:`White.1982`。记
   $\mathbf A=-\mathbb{E}\big[\nabla^2_{\boldsymbol{\theta}}\log p(x\mid\boldsymbol{\theta}^\dagger)\big]$
   与
   $\mathbf B=\mathbb{E}\big[s(x;\boldsymbol{\theta}^\dagger)\,s(x;\boldsymbol{\theta}^\dagger)^\top\big]$，
   期望在数据生成律下取。
    1. 把一阶条件 $\sum_i s(x_i;\hat{\boldsymbol{\theta}})=\mathbf 0$ 在 $\boldsymbol{\theta}^\dagger$ 附近展开到一阶，并对 $\tfrac{1}{\sqrt n}\sum_i s(x_i;\boldsymbol{\theta}^\dagger)$ 应用中心极限定理，论证

       $$\sqrt n\,\big(\hat{\boldsymbol{\theta}}-\boldsymbol{\theta}^\dagger\big)\xrightarrow{d}\mathcal N\big(\mathbf 0,\ \mathbf A^{-1}\mathbf B\mathbf A^{-1}\big).$$

       为什么尽管模型是错的，$\mathbb{E}\big[s(x;\boldsymbol{\theta}^\dagger)\big]=\mathbf 0$ 仍成立？证明模型正确时协方差退化为 :eqref:`eq_mdl-asymptotic-normality` 中的那一个。
    1. 用率为 $\lambda$ 的泊松模型去拟合来自均值为 $m$、形状为 $\alpha$（方差为 $m+m^2/\alpha$）的负二项分布的计数。求 $\hat\lambda$、$\lambda^\dagger$、$\mathbf A$ 和 $\mathbf B$。逆 Fisher 信息把 $\hat\lambda$ 的方差低估了多少倍？
    1. 用一个特征的泊松回归 $\log\lambda(x)=w_0+w_1x$ 以牛顿法拟合，对该模型牛顿法读作
       $\mathbf w\leftarrow\mathbf w+(\mathbf Z^\top\operatorname{diag}(\lambda_i)\mathbf Z)^{-1}\mathbf Z^\top(\mathbf y-\boldsymbol\lambda)$，
       其中 $\mathbf Z$ 的行是 $(1, x_i)$，$\lambda_i=\lambda(x_i)$。此时一条观测是数对 $(x_i,y_i)$，且 $\log p(y_i\mid x_i,\mathbf w)$ 取代 $\mathbf A$ 和 $\mathbf B$ 中的 $\log p(x\mid\boldsymbol{\theta})$；在拟合出的 $\hat{\mathbf w}$ 处用样本平均估计两者。生成 $2{,}000$ 个 $n=500$ 对的数据集，取 $x\sim\mathcal N(0,1)$、$\mathbf w=(1,0.5)$、$\alpha=2$ 的负二项计数：先从形状为 $\alpha$、均值为 $\lambda(x)$ 的 Gamma 分布抽取一个率，再按该率抽取泊松计数。比较 $\hat w_1$ 的三个标准误差：来自逆 Fisher 信息、来自三明治、以及来自 $\hat w_1$ 跨数据集的散布。前两者的名义 $95\%$ 区间覆盖 $w_1=0.5$ 的比例各是多少？取 $\alpha=10^6$ 重复。
    1. :numref:`sec_mdl-exponential-family` 的习题 :exref:`ex_mdl-distributions-poisson-regression`c 证明即使计数过度离散，泊松拟合仍恢复 $\mathbf w$。模型的哪部分必须出错，$\mathbf w^\dagger$ 才会不同于 $\mathbf w$？那种情形下 (c) 的三明治区间覆盖的是哪个参数？
   :exlabel:`ex_mdl-maximum-likelihood-sandwich`

:begin_tab:`mxnet`
[讨论区](https://d2l.discourse.group/t/416)
:end_tab:

:begin_tab:`pytorch`
[讨论区](https://d2l.discourse.group/t/1096)
:end_tab:

:begin_tab:`tensorflow`
[讨论区](https://d2l.discourse.group/t/1097)
:end_tab:

:begin_tab:`jax`
[讨论区](https://d2l.discourse.group/t/1097)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §36.6]{.kicker}

极大似然、Fisher 信息与 MAP 估计<br>**likelihood & NLL · KL floor · noise models · score & Fisher information · Cramér–Rao bound · MAP & priors**
:::
:::

::: {.slide title="十三次抛掷中的九次正面：为什么是 9/13？"}
[Motivation & Core Problem]{.kicker}

::: {.cols .vc}
::: {.col}
- **哪条原理挑选出 $\hat{\theta} = 9/13 \approx 0.692$？** 为什么经验频率是正确的估计量？同一条原理如何为 $10^9$ 参数的网络定义损失？
- **$13$ 次抛掷把 $\theta$ 钉得多紧？** 曲率 $1/\sqrt{nI(\hat{\theta})} \approx 0.128$ 给出 $95\%$ 区间 $[0.44, 0.94]$，它仍覆盖公平硬币（$\theta = 0.5$）。
- **如果 $3$ 次抛掷全是正面 $\mathrm{HHH}$ 会怎样？** 先验（MAP）正则化小样本，使反面永远不会被宣告为不可能（$\hat{\theta} = 1$）。
:::

::: {.col .fig .big}
@fig:ch36-prob-coin-three-q
:::
:::
:::

::: {.slide title="极大似然原理"}
[The Likelihood Function]{.kicker}

::: {.cols .vc}
::: {.col}
$$\hat{\boldsymbol{\theta}}_{\mathrm{MLE}} = \mathop{\mathrm{argmax}}_{\boldsymbol{\theta}} P(X \mid \boldsymbol{\theta})$$

- **概率与似然：** 固定 $\boldsymbol{\theta}$、变动 $X$，得到数据集上的归一化分布；固定观测到的 $X$、变动 $\boldsymbol{\theta}$，得到**似然**（它对 $\boldsymbol{\theta}$ 不积分到 $1$）。
- **频率学派视角：** $\boldsymbol{\theta}$ 是固定的未知常数；MLE 选出使观测数据集 $X$ 最有可能出现的参数向量。
:::

::: {.col .fig}
@fig:ch36-prob-lik-vs-prob
:::
:::
:::

::: {.slide title="算例：硬币似然"}
[Bernoulli Maximum Likelihood]{.kicker}

::: {.cols .vc}
::: {.col}
- **独立抛掷相乘：** 对 $n_H$ 次正面、$n_T$ 次反面，似然为 $P(X \mid \theta) = \theta^{n_H}(1-\theta)^{n_T}$。
- **对数保持峰值：** 对 $\log P(X \mid \theta) = n_H \log \theta + n_T \log(1-\theta)$ 求导给出：
  $$\frac{n_H}{\theta} - \frac{n_T}{1-\theta} = 0 \implies \hat{\theta} = \frac{n_H}{n_H + n_T}$$
- **样本量锐化曲率：** 从 $9/13$ 放大到 $90/130$，峰值仍在 $\hat{\theta} = 9/13 \approx 0.69$，但似然曲线收窄约 $\sqrt{10} \approx 3.2\times$。
:::

::: {.col .fig}
@!maximum-likelihood-a-concrete-example
:::
:::
:::

::: {.slide title="浮点下溢与 NLL"}
[Numerical Stability]{.kicker}

::: {.cols .vc}
::: {.col}
$$\ell(\boldsymbol{\theta}) = -\log P(X \mid \boldsymbol{\theta}) = -\sum_{i=1}^n \log p(x_i \mid \boldsymbol{\theta})$$

- **乘积下溢：** 把 $10^9$ 个接近 $1/2$ 的因子相乘，在 `float32` 和 `float64` 中得到 $(1/2)^{10^9} = \texttt{0.0}$，摧毁全部梯度信号。
- **加性 NLL 与 SGD：** 取 $-\log$ 把乘积变成一个良态的和，其梯度解耦为无偏的小批量平均。
:::

::: {.col .fig}
@fig:ch36-prob-underflow-nll
:::
:::
:::

::: {.slide title="用梯度下降最小化 NLL"}
[Numerical Optimization]{.kicker}

即使存在封闭形式的解，我们也可以对 $n_H = 8{,}675{,}309$ 次正面、$n_T = 256{,}245$ 次反面的硬币 NLL $\ell(\theta) = -\bigl(n_H \log \theta + n_T \log(1-\theta)\bigr)$ 数值最小化：

@!maximum-likelihood-numerical-optimization-and-the-negative-log-likelihood

::: {.d2l-note .warn}
**系统陷阱（求和损失与平均损失）：** 由于 $\ell(\theta)$ 是对 $n \approx 8.9 \times 10^6$ 次抛掷*求和*的，其梯度带有因子 $n$，迫使学习率 `lr = 1e-9` 极小。除以 $n$ 来最小化*平均* NLL $\frac{1}{n}\ell(\boldsymbol{\theta})$，可使稳定步长与批量或数据集大小无关。
:::
:::

::: {.slide title="交叉熵与经验熵下限"}
[Information-Theoretic View]{.kicker}

::: {.cols .vc}
::: {.col}
$$\frac{1}{n}\ell(\boldsymbol{\theta}) = \mathrm{CE}(\hat{p}_{\mathrm{data}}, p_{\boldsymbol{\theta}}) = H(\hat{p}_{\mathrm{data}}) + D_{\mathrm{KL}}\bigl(\hat{p}_{\mathrm{data}} \,\|\, p_{\boldsymbol{\theta}}\bigr)$$

- **为什么训练曲线在零上方趋平：** 经验熵 $H(\hat{p}_{\mathrm{data}})$ 由数据固定（$9/13$ 正面时为 $0.617$ 奈特）。
- **MLE 作为前向 KL 投影：** 最小化平均 NLL 等价于把 $D_{\mathrm{KL}}(\hat{p}_{\mathrm{data}} \,\|\, p_{\boldsymbol{\theta}}) \ge 0$ 压到模型族所允许的尽可能接近零。
:::

::: {.col .fig}
@fig:ch36-prob-ce-kl-split
:::
:::
:::

::: {.slide title="MLE 作为前向 KL 散度最小化"}
[Geometry of Cross-Entropy]{.kicker}

::: {.cols .vc}
::: {.col}
- **不可约的数据下限：** 对 $9$ 次正面、$4$ 次反面，经验熵下限为 $H(9/13) = 0.617$ 奈特，仅在 $\hat{\theta} = 9/13$ 处触及。
- **参数错设的 KL 惩罚：** 公平硬币（$\theta = 0.5$）付出 $\log 2 = 0.693$ 奈特（含 $0.076$ 奈特的 KL 散度）；$\theta = 0.9$ 留下 $0.164$ 奈特的 KL 差距。
- **分类的训练下限与测试下限：** 当每个训练输入 $\mathbf{x}_i$ 唯一时，其经验标签分布是 one-hot 的（$H = 0$），因此过参数化网络可以把训练 NLL 压到 $0$，而留出测试 NLL 仍以 $H(Y \mid X)$ 为下界。
:::

::: {.col .fig}
@fig:mdl-prob-mle-kl
:::
:::
:::

::: {.slide title="连续数据与微分熵"}
[Continuous Likelihoods]{.kicker}

对来自密度 $p(x \mid \boldsymbol{\theta})$ 的连续观测 $x_1, \dots, x_n$，命中任何精确实数的概率是零。我们改为要求每条观测在小的容差 $\epsilon > 0$ 内匹配：

$$-\log P\bigl(X_i \in [x_i, x_i + \epsilon]\ \forall i \mid \boldsymbol{\theta}\bigr) \approx -n\log\epsilon - \sum_{i=1}^n \log p(x_i \mid \boldsymbol{\theta})$$

- **精度容差自动消去：** 加性常数 $-n\log\epsilon$ 不依赖 $\boldsymbol{\theta}$，因此最小化负对数密度 $-\sum_i \log p(x_i \mid \boldsymbol{\theta})$ 与 $\epsilon$ 无关。
- **密度可以超过 $1$（NLL 可以为负）：** 因为只有 $\epsilon\,p(x \mid \boldsymbol{\theta})$ 是无量纲的概率，方差 $\sigma^2 \ll 1$ 的窄密度有 $p(x \mid \boldsymbol{\theta}) > 1$ 且 $\log p > 0$。
- **总体 KL 目标：** 在真实密度 $p_\star$ 下的总体层面，$\mathbb{E}_{x \sim p_\star}[-\log p(x \mid \boldsymbol{\theta})] = h(p_\star) + D_{\mathrm{KL}}(p_\star \,\|\, p_{\boldsymbol{\theta}})$，其中 $h(p_\star) = -\int p_\star(x)\log p_\star(x)\,dx$ 是微分熵。
:::

::: {.slide title="噪声模型决定训练损失"}
[Probabilistic Loss Functions]{.kicker}

假设目标服从 $y_i = f_{\boldsymbol{\theta}}(\mathbf{x}_i) + \varepsilon_i$，其中噪声 $\varepsilon_i \sim \mathcal{N}(0, \sigma^2)$ 为高斯，则 $-\log \prod_i \mathcal{N}(y_i; \hat{y}_i, \sigma^2) = \frac{1}{2\sigma^2}\sum_i (y_i - \hat{y}_i)^2 + \frac{n}{2}\log(2\pi\sigma^2)$。每个标准训练损失都对应一个条件噪声分布 $p(y \mid \mathbf{x})$：

| 噪声模型 $p(y \mid \mathbf{x})$ | 逐样本 NLL $-\log p(y \mid \mathbf{x})$ | 深度学习损失 |
| :--- | :--- | :--- |
| **高斯**（固定 $\sigma^2$） | $\tfrac{1}{2\sigma^2}(y - \hat{y})^2 + \tfrac{1}{2}\log(2\pi\sigma^2)$ | 均方误差（MSE） |
| **伯努利**（$y \in \{0, 1\}$） | $-y\log \hat{p} - (1-y)\log(1-\hat{p})$ | 二元交叉熵（BCE） |
| **类别分布**（one-hot $\mathbf{y}$） | $-\sum_{k=1}^K y_k \log \hat{p}_k$ | softmax 交叉熵 |
| **拉普拉斯**（固定尺度 $s$） | $\tfrac{1}{s}\lvert y - \hat{y}\rvert + \log(2s)$ | 平均绝对误差（MAE / $L_1$） |

::: {.d2l-note}
并非每个损失都是负对数似然：SVM 的合页损失 $\max(0, 1 - y\hat{y})$ 缺少一个与模型输出 $\hat{y}$ 无关的有限归一化常数 $Z(\hat{y}) = \sum_{y \in \{\pm 1\}} e^{-\phi(y,\hat{y})}$。
:::
:::

::: {.slide title="离群点之下：高斯噪声对比拉普拉斯噪声"}
[Robustness & Tail Behavior]{.kicker}

::: {.cols .vc}
::: {.col}
- **传感器读数 $\{1, 2, 3, 4, 100\}$：** 假设第五个读数是被污染的离群点，我们用单个常数 $c$ 去拟合。
- **高斯 NLL（二次）：** 最小化 $\frac{1}{2}\sum_i (y_i - c)^2$ 使 $\sum_i (c - y_i) = 0$，把估计拉向**样本均值** $c = 22$，因为梯度随残差线性增长。
- **拉普拉斯 NLL（分段线性）：** 最小化 $\sum_i \lvert y_i - c\rvert$ 给每个点单位斜率 $\pm 1$、与距离无关，把估计锚定在**样本中位数** $c = 3$。
:::

::: {.col .fig}
![](../img/mdl-prob-mle-gauss-laplace.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="计分函数的期望为零"}
[First-Order Optimality]{.kicker}

::: {.cols .vc}
::: {.col}
$$s(x; \boldsymbol{\theta}) = \nabla_{\boldsymbol{\theta}} \log p(x \mid \boldsymbol{\theta}), \qquad \mathbb{E}_{\boldsymbol{\theta}}\bigl[s(x; \boldsymbol{\theta})\bigr] = \mathbf{0}$$

- **一阶最优性：** MLE $\hat{\boldsymbol{\theta}}$ 满足 $\sum_{i=1}^n s(x_i; \hat{\boldsymbol{\theta}}) = \mathbf{0}$。
- **为什么在 $\boldsymbol{\theta}^\star$ 处计分均值为零：** 利用 $\nabla_{\boldsymbol{\theta}} p = p\,\nabla_{\boldsymbol{\theta}} \log p$，在积分号下对 $\int p(x \mid \boldsymbol{\theta})\,dx = 1$ 求导给出 $\mathbb{E}_{\boldsymbol{\theta}}[s(x; \boldsymbol{\theta})] = \nabla_{\boldsymbol{\theta}} 1 = \mathbf{0}$。
:::

::: {.col .fig}
@fig:ch36-prob-score-zero
:::
:::
:::

::: {.slide title="Fisher 信息与曲率恒等式"}
[Second-Order Geometry]{.kicker}

::: {.cols .vc}
::: {.col}
$$I(\boldsymbol{\theta}) = \operatorname{Var}_{\boldsymbol{\theta}}\bigl[s(x; \boldsymbol{\theta})\bigr] = -\mathbb{E}_{\boldsymbol{\theta}}\bigl[\nabla^2_{\boldsymbol{\theta}} \log p(x \mid \boldsymbol{\theta})\bigr]$$

- **信息恒等式：** 用乘积法则对 $\int s(x;\boldsymbol{\theta})p(x\mid\boldsymbol{\theta})\,dx = \mathbf{0}$ 再求一次导，即证 $\mathbb{E}[\nabla^2 \log p] + \mathbb{E}[s\,s^\top] = \mathbf{0}$。
- **对偶性：** Fisher 信息同时等于**逐样本梯度的方差**和 **NLL 的期望曲率（Hessian）**。
:::

::: {.col .fig}
@fig:ch36-prob-fisher-duality
:::
:::
:::

::: {.slide title="三个模型上的 Fisher 信息"}
[Concrete Fisher Matrices]{.kicker}

::: {.cols .vc}
::: {.col}
- **伯努利硬币：** $s(x;\theta) = \frac{x}{\theta} - \frac{1-x}{1-\theta}$，$-s'(x;\theta) = \frac{x}{\theta^2} + \frac{1-x}{(1-\theta)^2}$，取期望并利用 $\mathbb{E}[x] = \theta$ 得：
  $$I(\theta) = \frac{1}{\theta(1-\theta)}$$
- **高斯 $\mathcal{N}(\mu, \sigma^2)$：** $I(\mu, \sigma) = \operatorname{diag}\bigl(\frac{1}{\sigma^2},\, \frac{2}{\sigma^2}\bigr)$，因此 NLL 沿 $\sigma$ 方向的弯曲是沿 $\mu$ 方向的两倍。
- **柯西位置：** 对 $p(x\mid\theta) = \frac{1}{\pi(1+(x-\theta)^2)}$，令 $x-\theta = \tan\varphi$ 得 $s = \sin 2\varphi$，$I(\theta) = \mathbb{E}[\sin^2 2\varphi] = \frac{1}{2}$。
:::

::: {.col .fig}
![](../img/mdl-prob-mle-fisher.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="用自动微分验证信息恒等式"}
[Automatic Differentiation]{.kicker}

当封闭形式积分过于繁琐时，对计分及其导数做逐样本自动微分，可以在 $\theta^\star = 0$ 处的 $10{,}000$ 条柯西抽样上直接求出 Fisher 信息的两种形式：

@!maximum-likelihood-fisher-information

::: {.d2l-note}
虽然柯西分布的尾部很重、均值和方差都不存在，但其计分 $s(x;\theta) = \frac{2(x-\theta)}{1+(x-\theta)^2}$ 有界于 $[-1, 1]$，给出有限的 Fisher 信息 $I = 0.5$，并自动降低极端离群点的权重。
:::
:::

::: {.slide title="从 NLL 曲率读出误差条"}
[Practical Uncertainty]{.kicker}

::: {.cols .vc}
::: {.col}
$$\widehat{\mathrm{se}}(\hat{\theta}) = \frac{1}{\sqrt{\ell''(\hat{\theta})}} = \sqrt{\frac{\hat{\theta}(1-\hat{\theta})}{n}} = 0.128$$

- **观测曲率法则：** 在 $\hat{\theta} = 9/13$ 处，$\ell''(\hat{\theta}) = 61.0 \implies \widehat{\mathrm{se}} = 1/\sqrt{61.0} = 0.128$。
- **公平硬币未被排除：** $95\%$ 置信区间 $[0.44, 0.94]$ 包含 $\theta = 0.5$；要把半宽缩到 $\pm 0.05$，需要 $n \approx 330$ 次抛掷。
:::

::: {.col .fig}
@fig:ch36-prob-nll-se-readout
:::
:::
:::

::: {.slide title="极大似然估计的一致性"}
[Large-Sample Convergence]{.kicker}

在分析围绕 $\boldsymbol{\theta}^\star$ 的波动之前，必须先确认 $\hat{\boldsymbol{\theta}}_n \xrightarrow{P} \boldsymbol{\theta}^\star$（$n \to \infty$）。由大数定律，经验平均 NLL 收敛到总体交叉熵：

$$\frac{1}{n}\ell(\boldsymbol{\theta}) \xrightarrow{P} \mathbb{E}_{\boldsymbol{\theta}^\star}\bigl[-\log p(x \mid \boldsymbol{\theta})\bigr] = H(p_{\boldsymbol{\theta}^\star}) + D_{\mathrm{KL}}\bigl(p_{\boldsymbol{\theta}^\star} \,\|\, p_{\boldsymbol{\theta}}\bigr)$$

- **一致性的四个条件：** (1) 数据 i.i.d. 来自 $p_{\boldsymbol{\theta}^\star}$；(2) **可识别性**（$p_{\boldsymbol{\theta}} = p_{\boldsymbol{\theta}^\star} \implies \boldsymbol{\theta} = \boldsymbol{\theta}^\star$）；(3) 分离良好的总体极小值；(4) $\frac{1}{n}\ell(\boldsymbol{\theta})$ 在 $\boldsymbol{\theta}$ 上**一致收敛**。
- **为什么逐点收敛不够：** 大数定律在每个固定 $\boldsymbol{\theta}$ 处成立，但要保证随机曲线的*极小值点*收敛到极限曲线的极小值点，需要一致收敛。
- **深度网络中的不可识别性：** 置换隐藏单元或重缩放 ReLU 层会改变 $\boldsymbol{\theta}$ 而不改变预测分布 $p_{\boldsymbol{\theta}}(y \mid \mathbf{x})$。
:::

::: {.slide title="MLE 的渐近正态性"}
[The Three-Step Derivation]{.kicker}

::: {.cols .vc}
::: {.col}
$$\sqrt{n}\bigl(\hat{\boldsymbol{\theta}} - \boldsymbol{\theta}^\star\bigr) \approx \frac{S_n(\boldsymbol{\theta}^\star)/\sqrt{n}}{-S_n'(\boldsymbol{\theta}^\star)/n} \xrightarrow{d} \mathcal{N}\bigl(\mathbf{0},\, I(\boldsymbol{\theta}^\star)^{-1}\bigr)$$

- **1. 在 $\boldsymbol{\theta}^\star$ 处线性化计分：** $0 = S_n(\hat{\theta}) \approx S_n(\theta^\star) + S_n'(\theta^\star)(\hat{\theta} - \theta^\star)$。
- **2. CLT 加 LLN：** 由中心极限定理，$S_n(\theta^\star)/\sqrt{n} \xrightarrow{d} \mathcal{N}(0, I(\theta^\star))$；由大数定律，$-S_n'(\theta^\star)/n \xrightarrow{P} I(\theta^\star)$，得到方差 $I / I^2 = 1/I$。
:::

::: {.col .fig}
@fig:ch36-prob-asymptotic-norm
:::
:::
:::

::: {.slide title="柯西位置模型上的 Fisher 打分"}
[Empirical Verification]{.kicker}

::: {.cols .vc}
::: {.col}
- **为什么朴素牛顿法在柯西上失效：** 远离极小值处，观测到的柯西二阶导数 $\frac{2(1-u^2)}{(1+u^2)^2}$ 在 $\lvert u\rvert > 1$ 时变负，使牛顿步爬向上坡。
- **Fisher 打分：** 用期望曲率 $nI = n/2 > 0$ 替换观测曲率，得到稳定更新 $\theta \leftarrow \theta + \frac{2}{n}S_n(\theta)$。
- **$n = 100$ 时已相当吻合：** 跨 $4{,}000$ 个数据集，$\sqrt{n}(\hat{\theta} - \theta^\star)$ 的直方图跟随 $\mathcal{N}(0, 1/I) = \mathcal{N}(0, 2)$（跨运行 $\mathrm{sd} \approx 1.40$–$1.47$，对比极限 $\sqrt{2} \approx 1.41$）。
:::

::: {.col .fig}
@!mdl-maximum-likelihood-estimator-theory-why-maximum-likelihood-works
:::
:::
:::

::: {.slide title="Cramér–Rao 下界与有效性"}
[Optimality of the MLE]{.kicker}

有没有无偏估计量（对所有 $\theta$ 满足 $\mathbb{E}_\theta[\tilde{\theta}] = \theta$）能达到比 $\frac{1}{nI(\theta)}$ 更小的方差？在积分号下对 $\int \tilde{\theta}(X)\,P(X \mid \theta)\,dX = \theta$ 求导并以 $\partial_\theta P = P\,S_n$ 代入，得：

$$1 = \mathbb{E}_\theta\bigl[\tilde{\theta}\,S_n\bigr] = \operatorname{Cov}_\theta\bigl(\tilde{\theta},\, S_n\bigr) \le \sqrt{\operatorname{Var}(\tilde{\theta})\,\operatorname{Var}(S_n)} = \sqrt{\operatorname{Var}(\tilde{\theta})\cdot nI(\theta)}$$

两边平方即建立 **Cramér–Rao 界** $\operatorname{Var}(\tilde{\theta}) \ge \frac{1}{nI(\theta)}$，证明 MLE **渐近有效**。在我们那 $4{,}000$ 个数据集上比较三个柯西位置估计量，确认了这一差距：

@!mdl-maximum-likelihood-the-cram-r-rao-bound
:::

::: {.slide title="经典 MLE 理论何时失效"}
[Statistical Pitfalls & Misspecification]{.kicker}

渐近正态性与 Cramér–Rao 界背后的每条正则性条件都可能在真实工作流中失效：

- **有限样本偏差与边界：** 高斯方差的 MLE 除以 $n$（$\mathbb{E}[\hat{\sigma}^2] = \frac{n-1}{n}\sigma^2$）；在线性可分的 logistic 回归数据或 $\mathrm{HHH}$ 硬币抛掷上，NLL 的下确界位于 $\pm\infty$ 或边界上。
- **依赖参数的支撑集：** 对 $\mathrm{Uniform}(0, \theta)$，$\hat{\theta} = \max_i x_i$ 以 $1/n$ 而非 $1/\sqrt{n}$ 的速率收敛，且 $\frac{n+1}{n}\hat\theta$ 达到方差 $O(1/n^2)$，击败形式化的 Cramér–Rao 公式，因为在移动边界 $x = \theta$ 处积分号下求导失效。
- **ReLU 网络中的奇异 Fisher 矩阵：** 重缩放 $(a_j, w_j) \mapsto (c a_j, w_j/c)$ 使 $a_j \mathrm{ReLU}(w_j x)$ 不变，在 $I(\boldsymbol{\theta})$ 中制造零特征值，故 $I(\boldsymbol{\theta})^{-1}$ 不存在。
- **错误设定与三明治协方差：** 当真实数据律 $p_\star \notin \{p_{\boldsymbol{\theta}}\}$ 时，MLE 收敛到 KL 投影 $\boldsymbol{\theta}^\dagger$，但计分方差 $\mathbf{B} = \mathbb{E}[s\,s^\top]$ 不再等于期望曲率 $\mathbf{A} = -\mathbb{E}[\nabla^2 \log p]$，给出 **Huber–White 三明治协方差** $\sqrt{n}(\hat{\boldsymbol{\theta}} - \boldsymbol{\theta}^\dagger) \xrightarrow{d} \mathcal{N}(\mathbf{0}, \mathbf{A}^{-1}\mathbf{B}\mathbf{A}^{-1})$。
:::

::: {.slide title="小样本病态与 MAP 估计"}
[Priors as Regularizers]{.kicker}

::: {.cols .vc}
::: {.col}
$$\hat{\boldsymbol{\theta}}_{\mathrm{MAP}} = \mathop{\mathrm{argmin}}_{\boldsymbol{\theta}} \Bigl[-\sum_{i=1}^n \log p(x_i \mid \boldsymbol{\theta}) - \log p(\boldsymbol{\theta})\Bigr]$$

- **MLE 的零计数坍缩：** 在 $3$ 次正面（$\mathrm{HHH}$）上，$\hat{\theta}_{\mathrm{MLE}} = 3/3 = 1$，给未来第一个反面分配无穷 NLL（$-\log 0 = \infty$）。
- **MAP 正则化：** $\mathrm{Beta}(2,2)$ 先验加上 $1$ 个虚拟正面和 $1$ 个虚拟反面，把 $\hat{\theta}_{\mathrm{MAP}}$ 拉到 $4/5 = 0.80$（未来反面上付出 $1.61$ 奈特）。
:::

::: {.col .fig}
@fig:ch36-prob-map-hhh
:::
:::
:::

::: {.slide title="高斯与拉普拉斯先验给出 L2 与 L1 惩罚"}
[Weight Decay & Sparsity]{.kicker}

::: {.cols .vc}
::: {.col}
- **高斯先验 $\to$ $L_2$ 权重衰减：** 各向同性先验 $\theta_j \sim \mathcal{N}(0, \tau^2)$ 加上 $-\log p(\boldsymbol{\theta}) = \frac{1}{2\tau^2}\|\boldsymbol{\theta}\|_2^2 + \mathrm{const}$。与高斯目标噪声 $\mathcal{N}(\hat{y}_i, \sigma^2)$ 结合并乘以 $\sigma^2 / n$：
  $$\frac{1}{n}\sum_{i=1}^n \frac{1}{2}(y_i - \hat{y}_i)^2 + \frac{\lambda}{2}\|\boldsymbol{\theta}\|_2^2, \quad \lambda = \frac{\sigma^2}{n\tau^2}$$
- **拉普拉斯先验 $\to$ $L_1$ 稀疏性：** $p(\boldsymbol{\theta}) \propto e^{-\|\boldsymbol{\theta}\|_1 / s}$ 加上 $\frac{1}{s}\|\boldsymbol{\theta}\|_1$，其在 $0$ 处的折点把小权重推向精确的零。
- **渐近淡出：** 当 $n \to \infty$ 或 $\tau \to \infty$ 时，$\lambda \to 0$，MAP 收敛回 MLE。
:::

::: {.col .fig}
@fig:mdl-prob-map-prior
:::
:::
:::

::: {.slide title="Beta 先验、伪计数与重参数化"}
[Conjugate Priors & Equivariance]{.kicker}

把硬币似然 $\theta^{n_H}(1-\theta)^{n_T}$ 乘以共轭的 $\mathrm{Beta}(a,b)$ 先验 $\propto \theta^{a-1}(1-\theta)^{b-1}$，得到 $\mathrm{Beta}(n_H + a,\, n_T + b)$ 后验 $\propto \theta^{n_H+a-1}(1-\theta)^{n_T+b-1}$：

$$\hat{\theta}_{\mathrm{MAP}} = \frac{n_H + a - 1}{n + a + b - 2} \qquad \text{vs.} \qquad \mathbb{E}[\theta \mid X] = \frac{n_H + a}{n + a + b}$$

- **加一平滑是后验均值：** 在平坦先验 $\mathrm{Beta}(1,1)$ 下，后验均值是拉普拉斯继承法则 $\frac{n_H+1}{n+2}$，而平坦先验的 MAP 估计只是朴素 MLE $\frac{n_H}{n}$（要达到 $\frac{n_H+1}{n+2}$ 需要 $\mathrm{Beta}(2,2)$）。
- **MAP 对重参数化不不变：** 在变量替换 $\eta = g(\theta)$ 下，后验密度获得 Jacobian 因子 $\lvert d\theta / d\eta\rvert$。$\theta$ 中平坦的 $\mathrm{Beta}(1,1)$ 先验在对数几率 $\eta = \log\frac{\theta}{1-\theta}$ 中成为 logistic 密度 $e^{-\eta}/(1+e^{-\eta})^2$，把 $9/13$ 的 MAP 估计移到 $10/15 = 2/3$。
- **MLE 是等变的：** 因为似然没有 Jacobian 因子，$g(\theta)$ 的 MLE 总是 $g(\hat{\theta}_{\mathrm{MLE}})$。
:::

::: {.slide title="概念检查：极大似然、Fisher 与 MAP"}
[Check Your Understanding]{.kicker}

1. **由 Fisher 曲率求样本量：** 一枚硬币在 $13$ 次抛掷中显示 $9$ 次正面（$\hat{\theta} \approx 0.69$）。需要多少次抛掷才能把 $95\%$ 置信区间 $\hat{\theta} \pm 1.96/\sqrt{nI(\hat{\theta})}$ 的半宽缩到 $\pm 0.05$？
2. **$\mathrm{HHH}$ 之后的三个估计量：** 对 $3$ 次抛掷全是正面，MLE、$\mathrm{Beta}(2,2)$ 下的 MAP 估计、以及 $\mathrm{Beta}(1,1)$ 下的后验均值各是什么？
3. **被错误设定的 Fisher 信息：** 假设我们用泊松模型（$\operatorname{Var}(X) = \lambda$）去拟合真实均值 $m = 4$、方差 $m + m^2/\alpha = 12$（$\alpha = 2$）的过度离散计数。$(nI)^{-1}$ 把 $\operatorname{Var}(\hat{\lambda}_{\mathrm{MLE}})$ 低估了多少倍？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 令 $1.96\sqrt{0.69(0.31)/n} = 0.05$，得 $n = \frac{1.96^2 \cdot 0.2139}{0.05^2} \approx 329$ 次抛掷——把误差条缩小 $5\times$ 大约需要 $25\times$ 的数据。
2. $\hat{\theta}_{\mathrm{MLE}} = 1$；$\hat{\theta}_{\mathrm{MAP}} = \frac{3+2-1}{3+2+2-2} = \frac{4}{5}$；$\mathbb{E}[\theta \mid X] = \frac{3+1}{3+1+1} = \frac{4}{5}$（拉普拉斯继承法则）。
3. 泊松 MLE 是 $\bar{X}$，真实方差为 $12/n$，而泊松 Fisher 信息 $I = 1/\lambda$ 预测 $4/n$——把真实方差低估了 $1 + m/\alpha = 3$ 倍（由三明治方差 $B/A^2$ 校正）。
:::
:::

::: {.slide title="小结：极大似然、Fisher 与 MAP"}
[Key Takeaways]{.kicker}

| 概念 | 数学形式 | 统计与深度学习角色 |
| :--- | :--- | :--- |
| **负对数似然** | $\ell(\boldsymbol{\theta}) = -\sum_{i=1}^n \log p(x_i \mid \boldsymbol{\theta})$ | 防止下溢；把乘积变成加性的小批量损失 |
| **熵–KL 分解** | $\frac{1}{n}\ell(\boldsymbol{\theta}) = H(\hat{p}_{\mathrm{data}}) + D_{\mathrm{KL}}(\hat{p}_{\mathrm{data}} \,\|\, p_{\boldsymbol{\theta}})$ | MLE 在数据熵下限之上最小化前向 KL 散度 |
| **噪声 $\to$ 训练损失** | $\mathcal{N}(\hat{y}, \sigma^2) \to \mathrm{MSE}$；$\mathrm{Laplace}(\hat{y}, s) \to \mathrm{MAE}$ | 损失函数的选择编码了对目标残差尾部的假设 |
| **计分与 Fisher 信息** | $I(\boldsymbol{\theta}) = \operatorname{Var}[s] = -\mathbb{E}[\nabla^2 \log p(x \mid \boldsymbol{\theta})]$ | 把梯度波动与损失之碗的期望曲率联系起来 |
| **渐近正态性与 CRLB** | $\sqrt{n}(\hat{\boldsymbol{\theta}} - \boldsymbol{\theta}^\star) \xrightarrow{d} \mathcal{N}\bigl(\mathbf{0}, I(\boldsymbol{\theta}^\star)^{-1}\bigr)$ | 当 $n \to \infty$ 时 MLE 达到 Cramér–Rao 方差下界 |
| **MAP 估计** | $\operatorname{argmin}_{\boldsymbol{\theta}} [\ell(\boldsymbol{\theta}) - \log p(\boldsymbol{\theta})]$ | 高斯先验给出 $L_2$ 权重衰减（$\lambda = \frac{\sigma^2}{n\tau^2}$）；Beta 先验加上伪计数 |
:::


