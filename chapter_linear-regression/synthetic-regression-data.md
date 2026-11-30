```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 合成数据
:label:`sec_synthetic-regression-data`

真实世界的数据集杂乱无章，更糟的是从不附带答案卷：当你在真实房产记录上训练一个新算法、得到权重向量 $\hat{\mathbf{w}}$ 时，你无从得知真实的数据生成参数 $\mathbf{w}^*$ 和不可约的噪声底。在把实现投向真实数据之前，老练的研究者总会先在由已知真值模型生成的*合成数据*上测试它。

在合成数据集上，我们控制特征分布、真实权重 $\mathbf{w}^*$ 与偏置 $b^*$、样本量 $n$ 和噪声水平 $\sigma$。这给了我们两道对代码的直接检验：我们可以测试学到的参数 $(\hat{\mathbf{w}}, \hat{b})$ 是否逼近 $(\mathbf{w}^*, b^*)$，也可以把最终损失与理论噪声底 $\frac{1}{2}\sigma^2$ 相比较。本节构建接下来三节通用的合成数据集，检视它的散点图，并计算最小二乘拟合作为参照基准。

```{.python .input #synthetic-regression-data}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #synthetic-regression-data}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #synthetic-regression-data}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #synthetic-regression-data}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 生成数据

为了让可视毫不费力、同时锻炼多特征的矩阵代数，我们生成 $n = 1{,}000$ 个带 $d = 2$ 个特征的训练样本。设计矩阵 $\mathbf{X} \in \mathbb{R}^{1000 \times 2}$ 的元素取独立的标准正态分布 $X_{ij} \sim \mathcal{N}(0, 1)$，标签由线性模型生成

$$\mathbf{y} = \mathbf{X} \mathbf{w}^* + b^* + \boldsymbol{\epsilon},$$

真值参数为

$$\mathbf{w}^* = (2,\, -3.4)^\top, \qquad b^* = 4.2,$$

加性高斯噪声 $\epsilon^{(i)} \sim \mathcal{N}(0, \sigma^2)$ 的标准差为 $\sigma = 0.01$。注意信号 $(\mathbf{X}\mathbf{w}^* + b^*)$ 以几个单位为尺度变化，而噪声 $\sigma = 0.01$ 比它小几百倍——因此任何健康的优化器都应能把 $\mathbf{w}^*$ 和 $b^*$ 恢复到千分之几的误差之内。

:begin_tab:`jax`
由于 JAX 使用显式的函数式伪随机密钥（:numref:`sec_ndarray`），我们的数据生成器多接受一个参数 `key`，它取自有状态的密钥辅助函数 `d2l.get_key`。
:end_tab:

```{.python .input #synthetic-regression-data-generating-the-data-1}
%%tab pytorch, mxnet
def synthetic_data(w, b, noise, n):  #@save
    """n examples with standard normal features and labels Xw + b + noise."""
    X = d2l.randn(n, len(w))
    eps = d2l.randn(n, 1) * noise
    return X, d2l.matmul(X, d2l.reshape(w, (-1, 1))) + b + eps
```

```{.python .input #synthetic-regression-data-generating-the-data-1}
%%tab tensorflow
def synthetic_data(w, b, noise, n):  #@save
    """n examples with standard normal features and labels Xw + b + noise."""
    X = tf.random.normal((n, w.shape[0]))
    eps = tf.random.normal((n, 1)) * noise
    return X, d2l.matmul(X, d2l.reshape(w, (-1, 1))) + b + eps
```

```{.python .input #synthetic-regression-data-generating-the-data-1}
%%tab jax
def synthetic_data(w, b, noise, n, key):  #@save
    """n examples with standard normal features and labels Xw + b + noise."""
    key1, key2 = jax.random.split(key)
    X = jax.random.normal(key1, (n, w.shape[0]))
    eps = jax.random.normal(key2, (n, 1)) * noise
    return X, d2l.matmul(X, d2l.reshape(w, (-1, 1))) + b + eps
```

我们抽取 $2{,}000$ 个样本，使用 $\mathbf{w}^* = (2, -3.4)$、$b^* = 4.2$ 和 $\sigma = 0.01$：前 $1{,}000$ 个留作训练，后 $1{,}000$ 个留作验证。由于验证样本来自完全相同的分布、却在拟合过程中从未被触碰，在其上评估损失就能揭示模型对未见数据预测得多准——这一区分将在 :numref:`sec_generalization_basics` 中细究。

```{.python .input #synthetic-regression-data-generating-the-dataset-2}
%%tab pytorch, tensorflow, mxnet
w_star, b_star, noise = d2l.tensor([2, -3.4]), 4.2, 0.01
X, y = synthetic_data(w_star, b_star, noise, 2000)
```

```{.python .input #synthetic-regression-data-generating-the-dataset-2}
%%tab jax
w_star, b_star, noise = d2l.tensor([2, -3.4]), 4.2, 0.01
X, y = synthetic_data(w_star, b_star, noise, 2000, d2l.get_key())
```

`X` 的每一行存储一个二维特征向量，`y` 的每一行存储其对应的标量标签。查看第一个样本、并反推出它的噪声 $\epsilon^{(1)} = y^{(1)} - (\mathbf{w}^{*\top}\mathbf{x}^{(1)} + b^*)$，就能立刻做一个健全性检查。

```{.python .input #synthetic-regression-data-generating-the-dataset-3}
x, label = X[0], y[0, 0]
eps = label - (d2l.reduce_sum(w_star * x) + b_star)
print(f'features: ({float(x[0]):.4f}, {float(x[1]):.4f})')
print(f'label: {float(label):.4f}, noise: {float(eps):.4f}')
```

对第一个样本，动手核验一下数学：$2 x_1^{(1)} - 3.4 x_2^{(1)} + 4.2$ 与 $y^{(1)}$ 相符，只差一个 $\mathcal{N}(0, 0.01^2)$ 的微小扰动。

## 检视数据

在拟合任何模型之前，先把标签 $y$ 分别对特征 $x_1$ 和 $x_2$ 画出来：

```{.python .input #synthetic-regression-data-inspecting-the-data}
d2l.set_figsize((7, 2.5))
_, axes = d2l.plt.subplots(1, 2, sharey=True)
for j, ax in enumerate(axes):
    ax.scatter(d2l.numpy(X[:1000, j]), d2l.numpy(y[:1000, 0]), s=2)
    ax.set_xlabel(f'$x_{j + 1}$')
    ax.set_ylabel('$y$' if j == 0 else '')
```

每幅散点图都呈现出符号如期的清晰线性趋势：$y$ 随 $x_1$ 上升（斜率 $+2$），随 $x_2$ 更陡地下降（斜率 $-3.4$）。$\sigma = 0.01$ 这么小，为什么每幅二维散点图看起来是一条粗带而非一条细如刀锋的线？因为单独画 $y$ 对 $x_2$ 时忽略了每个点在 $x_1$ 上的变化：未被画出的项 $2 x_1$ 标准差为 $2$，把点的纵向位置摊开成数个单位宽的带。看多变量关系的边际二维投影，总会把未画出的坐标折叠进表面的纵向散布里。

## 恢复参数
:label:`subsec_synthetic-regression-data-recovery`

既然我们已在 :numref:`subsec_linear-regression-analytic-solution` 推导了闭式正规方程，现在就用 `lstsq` 在增广设计矩阵 $[\mathbf{X}, \mathbf{1}]$ 上，对这 1,000 个样本算出精确的最小二乘解 $(\hat{\mathbf{w}}, \hat{b})$。这就是金标准的有限样本拟合，:numref:`sec_linear_scratch` 中的小批量 SGD 将以它为目标：

```{.python .input #synthetic-regression-data-recovering-the-parameters-1}
%%tab pytorch
n = 1000                                          # The training examples
X1 = torch.cat((X[:n], torch.ones(n, 1)), 1)      # A column of ones for b
w_hat = torch.linalg.lstsq(X1, y[:n]).solution[:, 0]
```

```{.python .input #synthetic-regression-data-recovering-the-parameters-1}
%%tab tensorflow
n = 1000                                          # The training examples
X1 = tf.concat((X[:n], tf.ones((n, 1))), 1)       # A column of ones for b
w_hat = tf.linalg.lstsq(X1, y[:n], fast=False)[:, 0]
```

```{.python .input #synthetic-regression-data-recovering-the-parameters-1}
%%tab jax
n = 1000                                          # The training examples
X1 = jnp.concatenate((X[:n], jnp.ones((n, 1))), 1)  # A column of ones for b
w_hat = jnp.linalg.lstsq(X1, y[:n])[0][:, 0]
```

```{.python .input #synthetic-regression-data-recovering-the-parameters-1}
%%tab mxnet
n = 1000                                          # The training examples
X1 = mnp.concatenate((X[:n], mnp.ones((n, 1))), 1)  # A column of ones for b
w_hat = mnp.linalg.lstsq(X1, y[:n], rcond=None)[0][:, 0]
```

现在打印实际的估计误差，并与我们预测的标准误差 $\sigma / \sqrt{n}$ 对照。

```{.python .input #synthetic-regression-data-recovering-the-parameters-2}
e_w = d2l.numpy(w_hat[:2] - w_star)
print(f'error in w: ({e_w[0]:.1e}, {e_w[1]:.1e})')
print(f'error in b: {float(w_hat[2] - b_star):.1e}')
print(f'standard error: {noise / n ** 0.5:.1e}')
```

即便 `lstsq` 把经验损失解到机器精度，$(\hat{\mathbf{w}}, \hat{b})$ 与真值 $(2, -3.4, 4.2)$ 仍在第四位小数上有差异。这个微小的偏差是*统计估计误差*，而不是数值误差：1,000 次噪声抽样 $\boldsymbol{\epsilon}$ 恰好与 $\mathbf{X}$ 的列有轻微相关，把最小二乘平面倾斜了一个 $\sigma / \sqrt{n} = 0.01 / \sqrt{1000} \approx 3 \times 10^{-4}$ 量级的量（练习 :exref:`ex_synthetic-regression-data-recovery-under-noise`）。这是数据的极限，而非求解器的极限：从这 1,000 个含噪点算出的任何无偏估计量，期望平方误差都不会更小（*Cramér–Rao 界*），虽然单次运行可能靠运气更接近真值。正如练习 :exref:`ex_synthetic-regression-data-misspecified` 所探讨的，当真实的数据生成函数是非线性时，最小二乘找到的是它在特征分布上的最佳线性近似。

## 小结

从已知线性模型 $\mathbf{y} = \mathbf{X}\mathbf{w}^* + b^* + \boldsymbol{\epsilon}$（$\mathbf{w}^* = (2, -3.4)^\top$、$b^* = 4.2$、$\sigma = 0.01$）生成合成数据，给了我们两个真实数据没有的定量检验：$\frac{1}{2}\sigma^2 = 5 \times 10^{-5}$ 的不可约损失底和已知的真值参数。把 $y$ 对单个坐标 $x_j$ 作图，会把未画出的特征的变化折叠进纵向散布，把一个近乎无噪的平面变成一条宽的二维带。即便是精确的最小二乘求解器，也会因 $\sigma/\sqrt{n}$ 量级（$n = 1{,}000$ 时约 $3 \times 10^{-4}$）的统计估计误差而偏离 $(\mathbf{w}^*, b^*)$——这为下一节的迭代优化设定了精度目标。

## 练习

1. [code] **噪声下的恢复。** ● 对下列每种设置，在 1,000 个独立数据集上重复 :numref:`subsec_synthetic-regression-data-recovery` 的最小二乘拟合，并测得第一个权重的估计误差 $\hat{w}_1 - w_1^*$ 的标准差。
    1. 固定 1,000 个训练样本，让 `noise` 在 $\{0.001, 0.01, 0.1, 1\}$ 中变化；固定 `noise=0.01`，让训练样本数 $n$ 在 $\{10, 100, 1{,}000, 10{,}000\}$ 中变化。把两次测量都以对数坐标对照预测值 $\sigma/\sqrt{n}$ 作图。
    1. 找出测量与 $\sigma/\sqrt{n}$ 相差不超过 10% 的最小 $n$，并说明该预测背后的哪个近似在小样本时失效。
    1. 记 $\tilde{\mathbf{X}} = [\mathbf{X}, \mathbf{1}]$、$\tilde{\mathbf{w}}^* = (\mathbf{w}^*, b^*)$、$\hat{\tilde{\mathbf{w}}} = (\hat{\mathbf{w}}, \hat{b})$。从正规方程出发证明 $\hat{\tilde{\mathbf{w}}} - \tilde{\mathbf{w}}^* = (\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}})^{-1}\tilde{\mathbf{X}}^\top\boldsymbol{\epsilon}$，并由此推导 $\textrm{Cov}(\hat{\tilde{\mathbf{w}}}) = \sigma^2(\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}})^{-1}$。然后生成相关特征 $x_2 = \rho x_1 + \sqrt{1 - \rho^2}\, z$（$x_1$ 与 $z$ 独立且标准正态），取 $\rho \in \{0, 0.9, 0.99\}$。用该公式预测 $\hat{w}_1$ 的标准误差，数值核对，并解释为什么当权重本身不准确时，对新样本（同分布抽取、$\tilde{\mathbf{x}} = (\mathbf{x}, 1)$）的预测 $\hat{\tilde{\mathbf{w}}}^\top \tilde{\mathbf{x}}$ 依然准确。
   :exlabel:`ex_synthetic-regression-data-recovery-under-noise`

1. [code] **不成立的模型。** ● 给每个标签加上 $c\,x_1^2$（$c = 0.5$），使标签不再服从特征的线性函数，然后按本节方法用最小二乘拟合线性模型。
    1. 利用 $\mathbb{E}[x_1^2] = 1$ 和 $\mathbb{E}[x_1^3] = 0$，预测 $\hat{w}_1$、$\hat{w}_2$、$\hat{b}$ 中哪些会偏离真值、偏离多少。
    1. 在 $n \in \{100, 1{,}000, 10{,}000\}$ 个训练样本上核验预测。哪些估计误差随 $n$ 增大而缩小、哪些不缩小？缩小的那些与 $\sigma/\sqrt{n}$ 相比如何？
    1. 一个把超过 $10^{-3}$（约三个标准误差）的参数误差都标记出来的测试，能在本节数据上通过正确的实现。在这些数据上，它会把正确的实现判为有错吗？解释当模型不成立时，这类测试的通过或失败能告诉你什么。
   :exlabel:`ex_synthetic-regression-data-misspecified`

1. **损失底及其波动。** 下一节用验证损失——$\frac{1}{2}(\hat{y} - y)^2$ 在 1,000 个验证样本上的平均——来评判一次训练。
    1. 证明真值参数的模型在新样本上的期望损失为 $\sigma^2/2$，且没有其他参数的期望损失更小。这就是一次正确的训练会平稳到达的底线。
    1. 对 $\epsilon \sim \mathcal{N}(0, \sigma^2)$ 有 $\mathbb{E}[\epsilon^4] = 3\sigma^4$。计算单个样本的损失 $\frac{1}{2}\epsilon^2$ 的标准差，进而算出真值参数在 $n' = 1{,}000$ 个验证样本上验证损失的标准误差（以底线为单位的分数表示）。
    1. [code] 在许多独立验证集上评估真值参数，核对这两个数。然后用 (a) 的结论找出能把期望损失抬高一个验证损失标准误差的最小参数误差，并与上一练习中 $10^{-3}$ 的参数误差阈值比较。
   :exlabel:`ex_synthetic-regression-data-loss-floor`

:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/6662)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/6663)
:end_tab:

:begin_tab:`tensorflow`
[Discussions](https://d2l.discourse.group/t/6664)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/17975)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §2.2]{.kicker}

合成回归数据：真值验证<br>
**已知参数 · 高斯生成器 · 噪声底 · 统计估计误差**
:::
:::

::: {.slide title="为什么要在合成数据上调试机器学习代码？"}
[调试困境]{.kicker}

::: {.cols .vc}
::: {.col}
- **真实世界的含糊：** 当损失在真实数据上走平时，是模型设定错了、标签被污染了，还是代码里有无声的 bug？
- **受控的真值：** 生成 $\mathbf{y} = \mathbf{X}\mathbf{w}^* + b^* + \boldsymbol{\epsilon}$（$\mathbf{w}^* = (2, -3.4)^\top$、$b^* = 4.2$、$\sigma = 0.01$）使线性模型与平方损失由构造即为统计最优。
- **定量的通过/失败判据：** 任何未能压到损失底 $\frac{1}{2}\sigma^2 = 5 \times 10^{-5}$、或未能在 $\sim 3\sigma/\sqrt{n} \approx 10^{-3}$ 内恢复 $(\mathbf{w}^*, b^*)$ 的行为，都可判定代码有错。
:::

::: {.col .fig .big}
@fig:ch02-lr-synth-oracle
:::
:::
:::

::: {.slide title="真值数据生成过程"}
[数学设定]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{y} = \mathbf{X}\mathbf{w}^* + b^* + \boldsymbol{\epsilon}, \qquad X_{ij} \sim \mathcal{N}(0, 1), \quad \epsilon^{(i)} \sim \mathcal{N}(0, \sigma^2)$$

- **真值参数与高信噪比：** 权重 $\mathbf{w}^* = (2, -3.4)^\top$，偏置 $b^* = 4.2$，信号标准差 $\sqrt{2^2 + (-3.4)^2} \approx 3.94$（是噪声 $\sigma = 0.01$ 的 $400\times$）。
- **训练/验证切分：** 抽取 $2{,}000$ 个独立同分布样本，$1{,}000$ 个用于拟合的训练样本，$1{,}000$ 个用于样本外评估的验证样本。
:::

::: {.col .fig}
@fig:ch02-lr-synth-dgp
:::
:::
:::

::: {.slide title="实现合成生成器"}
[向量化的数据生成]{.kicker}

::: {.cols .vc}
::: {.col}
@synthetic-regression-data-generating-the-data-1

- **显式的列形状 `(-1, 1)`：** 把 `w` 重塑为 `(d, 1)`，确保 `matmul(X, w)` 产出与 `eps` 形状 `(n, 1)` 相配的 `(n, 1)` 列，避免 `(n, n)` 外积广播的灾难。
:::

::: {.col .fig}
@fig:ch02-lr-synth-shapes
:::
:::
:::

::: {.slide title="JAX 中显式的 PRNG 密钥切分" only="jax"}
[无状态随机性 · JAX]{.kicker}

::: {.cols .vc}
::: {.col}
```{.python #synthetic-regression-data-exercises}
key1, key2 = jax.random.split(key)
X = jax.random.normal(key1, (n, w.shape[0]))
eps = jax.random.normal(key2, (n, 1)) * noise
```

- **为何切分密钥：** 把*同一个* `key` 传给 `X` 和 `eps` 会抽出相同的正态变量；`jax.random.split` 确定性地分叉出独立的子密钥 `key1` 与 `key2`。
:::

::: {.col .fig}
@fig:ch02-lr-jax-key-split
:::
:::
:::

::: {.slide title="检视生成的张量与实际实现的噪声"}
[数据的健全性检查]{.kicker}

我们抽取 $2{,}000$ 个样本，检视第一个训练对 $(\mathbf{x}^{(1)}, y^{(1)})$ 及其实际噪声 $\epsilon^{(1)} = y^{(1)} - (\mathbf{w}^{*\top}\mathbf{x}^{(1)} + b^*)$：

@synthetic-regression-data-generating-the-dataset-2

@synthetic-regression-data-generating-the-dataset-3

::: {.d2l-note}
直接核验算术：$2 x_1^{(1)} - 3.4 x_2^{(1)} + 4.2$ 与观测标签 $y^{(1)}$ 相符，只差 $\sigma = 0.01$ 量级的微小高斯扰动 $\epsilon^{(1)}$。
:::
:::

::: {.slide title="为什么二维边际散点图看起来像粗带"}
[几何直觉]{.kicker}

::: {.cols .vc}
::: {.col}
$\sigma = 0.01$ 这么小，为什么把 $y$ 对 $x_1$ 和 $x_2$ 作图时，看到的是数个单位宽的纵向云团，而不是细如刀锋的线？

- **漏变量投影：** 在三维空间 $(x_1, x_2, y)$ 中，$1{,}000$ 个点几乎全部落在倾斜平面 $y = 2x_1 - 3.4x_2 + 4.2$ 的 $\pm 0.03$（$3\sigma$）之内。
- **未画特征方差：** 投影到 $(x_2, y)$ 把每个点未画出的坐标 $2x_1 \sim \mathcal{N}(0, 4)$ 折进纵向散布（$\textrm{std} = 2.0$）；投影到 $(x_1, y)$ 则折进 $-3.4x_2$（$\textrm{std} = 3.4$）。
:::

::: {.col .fig}
@!synthetic-regression-data-inspecting-the-data
:::
:::

::: {.d2l-note .rule}
多变量函数的边际二维散点图，总会把未画出特征的变化折叠进纵向散布。
:::
:::

::: {.slide title="真值参数不可约的损失底"}
[理论基准]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbb{E}\bigl[L(\mathbf{w}^*, b^*)\bigr] = \frac{1}{2}\,\mathbb{E}\bigl[(-\epsilon)^2\bigr] = \frac{\sigma^2}{2} = 5 \times 10^{-5}$$

- **不可约噪声底：** 由于未来的噪声抽取 $\epsilon \sim \mathcal{N}(0, \sigma^2)$ 与 $\mathbf{x}$ 独立，*任何*预测器的期望验证损失都不低于 $\frac{1}{2}\sigma^2 = 5 \times 10^{-5}$。
- **有限样本波动：** 在 $n' = 1{,}000$ 个验证样本上，$\frac{1}{2}\epsilon^2$ 的样本均值围绕 $5 \times 10^{-5}$ 波动，标准误差为 $\sigma^2/\sqrt{2n'} \approx 2.2 \times 10^{-6}$。
:::

::: {.col .fig}
@fig:ch02-lr-noise-floor
:::
:::
:::

::: {.slide title="恢复 I：估计误差与噪声呈线性"}
[统计恢复分析]{.kicker}

::: {.cols .vc}
::: {.col}
$$\hat{\tilde{\mathbf{w}}} - \tilde{\mathbf{w}}^* = \bigl(\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}\bigr)^{-1}\tilde{\mathbf{X}}^\top\boldsymbol{\epsilon}$$

- **信号抵消：** 把 $\mathbf{y} = \tilde{\mathbf{X}}\tilde{\mathbf{w}}^* + \boldsymbol{\epsilon}$ 代入正规方程，真值参数向量 $\tilde{\mathbf{w}}^*$ 被消去。
- **无偏性与无噪声极限：** 因为 $\mathbb{E}[\boldsymbol{\epsilon}] = \mathbf{0}$，$\hat{\tilde{\mathbf{w}}}$ 无偏（$\mathbb{E}[\hat{\tilde{\mathbf{w}}}] = \tilde{\mathbf{w}}^*$），且当 $\sigma = 0$ 时以机器精度恢复 $\tilde{\mathbf{w}}^*$。
:::

::: {.col .fig}
@fig:ch02-lr-recovery-decomp
:::
:::
:::

::: {.slide title="恢复 II：各向同性特征使 X̃ᵀX̃ ≈ nI"}
[GraM 矩阵上的大数定律]{.kicker}

::: {.cols .vc}
::: {.col}
$$\frac{1}{n}\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}} \approx \mathbf{I}_3 \quad\Longrightarrow\quad \hat{\tilde{\mathbf{w}}} - \tilde{\mathbf{w}}^* \approx \frac{1}{n}\tilde{\mathbf{X}}^\top\boldsymbol{\epsilon}$$

- **对角线集中：** 样本方差 $\frac{1}{n}\sum_{i=1}^n (x_j^{(i)})^2$ 紧密集中在 $\mathbb{E}[x_j^2] = 1$ 附近。
- **非对角解耦：** 样本交叉项 $\frac{1}{n}\sum_{i=1}^n x_j^{(i)} x_k^{(i)}$ 集中在 $\mathbb{E}[x_j x_k] = 0$ 附近，使三个参数的误差相互解耦。
:::

::: {.col .fig}
@fig:ch02-lr-gram-concentration
:::
:::
:::

::: {.slide title="恢复 III：σ/√n 的标准误差底线"}
[统计极限]{.kicker}

::: {.cols .vc}
::: {.col}
$$\operatorname{SE}(\hat{w}_j) = \operatorname{SE}(\hat{b}) \approx \frac{\sigma}{\sqrt{n}} = \frac{0.01}{\sqrt{1000}} \approx 3.16 \times 10^{-4}$$

- **样本量的平方根伸缩：** 把估计误差缩小 $10\times$ 需要 $100\times$ 的训练样本（$n = 100{,}000$）；而把 $\sigma$ 缩小 $10\times$ 立即使误差缩小 $10\times$。
- **精确协方差：** $\operatorname{Cov}(\hat{\tilde{\mathbf{w}}} \mid \tilde{\mathbf{X}}) = \sigma^2 (\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}})^{-1}$ 在特征共线时膨胀。
:::

::: {.col .fig}
@fig:ch02-lr-se-scaling
:::
:::
:::

::: {.slide title="在代码中验证最小二乘参照拟合"}
[金标准基准]{.kicker}

::: {.cols .vc}
::: {.col}
我们用 `lstsq` 在 $n = 1{,}000$ 个训练样本上解正规方程，把实际参数误差与 $\sigma / \sqrt{n} \approx 3 \times 10^{-4}$ 对照：

@synthetic-regression-data-recovering-the-parameters-1

@synthetic-regression-data-recovering-the-parameters-2

- **通过/失败容差：** 本章任何收敛的迭代优化器都必须落在 $(\mathbf{w}^*, b^*)$ 的 $\sim 10^{-3}$（约 $3\text{ SE}$）之内。
:::

::: {.col .fig}
@fig:ch02-lr-lstsq-reference
:::
:::
:::

::: {.slide title="概念自查：损失底、样本量与共线性"}
[检验你的理解]{.kicker}

预测对合成基准的每种修改会带来怎样的定量影响：

1. **样本量 vs. 噪声：** 当 (a) $n = 100, \sigma = 0.01$、(b) $n = 1{,}000, \sigma = 0.1$ 时，$\hat{w}_1$ 的标准误差各是多少？
2. **设定错误的二次项：** 设真实标签由 $y = 2x_1 - 3.4x_2 + 4.2 + 0.5x_1^2 + \epsilon$ 生成（$x_1, x_2 \sim \mathcal{N}(0, 1)$），而我们拟合线性模型 $\hat{y} = w_1 x_1 + w_2 x_2 + b$。当 $n \to \infty$ 时，哪个参数吸收了未建模的 $0.5x_1^2$ 项？
3. **相关特征：** 若 $x_2 = 0.99 x_1 + \sqrt{1 - 0.99^2}\,z$，为什么单个权重的误差 $|\hat{w}_j - w_j^*|$ 膨胀约 $7\times$，而对同分布新测试点的预测 $\hat{\mathbf{w}}^\top\mathbf{x}$ 依然准确？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. (a) $\sigma / \sqrt{n} = 0.01 / \sqrt{100} = 10^{-3}$；(b) $0.1 / \sqrt{1000} \approx 3.16 \times 10^{-3}$。
2. 因为 $\mathbb{E}[x_1^2] = 1$ 且 $\mathbb{E}[x_1 \cdot x_1^2] = \mathbb{E}[x_1^3] = 0$，二次项 $0.5x_1^2$ 与 $x_1$、$x_2$ 正交，但把标签均值抬高 $+0.5$，故 $\hat{b} \to 4.2 + 0.5 = 4.7$ 而 $\hat{\mathbf{w}} \to (2, -3.4)^\top$。
3. 当 $x_1 \approx x_2$ 时，差方向 $x_1 - x_2$ 的方差极小（$1 - \rho = 0.01$），使 $\operatorname{Var}(\hat{w}_1 - \hat{w}_2)$ 膨胀；但同分布的新测试点同样满足 $x_1 \approx x_2$，只探测被良好确定的和 $\hat{w}_1 + \hat{w}_2$。
:::
:::

::: {.slide title="小结与要点"}
[小结]{.kicker}

| 基准量 | 公式 / 定义 | 运行示例上的取值 | 在后续章节中的诊断作用 |
|---|---|---|---|
| **数据生成器** | $\mathbf{y} = \mathbf{X}\mathbf{w}^* + b^* + \boldsymbol{\epsilon}$ | $\mathbf{w}^* = (2, -3.4)^\top$、$b^* = 4.2$、$\sigma = 0.01$ | 真值线性试验台（$1{,}000$ 训练、$1{,}000$ 验证） |
| **不可约损失底** | $\mathbb{E}[L(\mathbf{w}^*, b^*)] = \frac{1}{2}\sigma^2$ | $5 \times 10^{-5}$（不带 $\frac{1}{2}$ 则为 $\sigma^2 = 10^{-4}$） | 训练与验证损失曲线的趋平台阶 |
| **估计误差** | $\hat{\tilde{\mathbf{w}}} - \tilde{\mathbf{w}}^* = (\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}})^{-1}\tilde{\mathbf{X}}^\top\boldsymbol{\epsilon}$ | $\sigma = 0$ 时恰为零 | 区分统计噪声底与优化误差 |
| **参数标准误差** | $\operatorname{SE}(\hat{w}_j) \approx \sigma / \sqrt{n}$ | $0.01 / \sqrt{1000} \approx 3.2 \times 10^{-4}$ | 为恢复的权重设定 $3\text{ SE} \approx 10^{-3}$ 的通过/失败容差 |
:::
