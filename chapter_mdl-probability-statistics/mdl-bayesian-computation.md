# 贝叶斯计算
:label:`sec_mdl-bayesian-computation`

在本书的整个基础篇中，我们总是把每个模型训练到单个参数向量上：要么用极大似然，要么在加正则项时用后验峰值处的最大后验（MAP）估计。在 :numref:`sec_mdl-maximum_likelihood` 中，我们更进一步，为这个估计配上了误差条。即便如此，我们的预测仍然来自那一个向量，尽管还有许多其他参数向量几乎同样好地解释训练数据。这些看似合理的模型之间究竟有多大分歧？当它们分歧时，我们又该预测什么？

考虑一个具体例子：带截距和斜率的逻辑回归，拟合到二十个带标签的点上，其输入位于 $0$ 与 $4$ 之间。在测试输入 $-3$ 处——远低于训练数据——拟合出的 MAP 直线给标签 $1$ 的概率约为千分之四。然而，其他几乎同样好地拟合这二十个点的参数向量在该处的预测相差好几个数量级。如果我们对它们的预测取平均，并按每个向量在给定数据下的合理程度加权，得到的概率几乎大五倍。在输入 $2$ 处——恰好在训练数据内部——单向量预测与平均预测的差异在 $0.01$ 以内。对于欺诈警报或医学诊断之类的罕见事件，预测概率上五倍的差距就足以改变我们做出的决定。

这个加权平均就是贝叶斯预测，而计算它是一个与贝叶斯法则本身同样古老的问题。后验分布要除以证据，即对所有参数向量做的一个积分，而它很少具有闭式形式。1774 年，拉普拉斯绕开了这个积分，用一个与峰值匹配的高斯去替代比例参数的后验。1953 年，Metropolis 及其同事展示了如何让一个随机游走按与某个分布成正比的频率访问各个状态，即使该分布的归一化常数未知 :cite:`Metropolis.Rosenbluth.Rosenbluth.ea.1953`。到了 1990 年代，研究者们又把积分问题转化成了优化问题。一个统一的技巧贯穿于所有这些方法：我们可以对一个只知道到归一化常数的分布求平均，因为每种方法都只依赖密度之比，而未知常数在其中相消。

本节通过依次提出四个问题来发展四种方法。第一，能否用一个与峰值匹配的高斯来近似后验？第二，能否从一个更简单的分布中抽样，再对每个样本加以修正？第三，能否让一个随机游走在每个区域中停留的时间与该区域的后验质量成正比？第四，能否优化一个简单的分布，使其尽可能接近后验？前三种方法各自弥补前一种方法的局限，而第四种则用优化取代抽样。对于只知道到常数因子的分布而言，低维后验是最干净的场景，尽管同样的思想会贯穿全书再次出现；:numref:`sec_mdl-bayes-decision-map` 描绘了每种方法在哪里回归。四种方法都旨在计算新输入 $\mathbf x_\star$ 处标签 $y_\star$ 的**后验预测**分布，

$$
p(y_\star\mid\mathbf x_\star,\mathcal D)
=\int p(y_\star\mid\mathbf x_\star,\boldsymbol\theta)\,
       p(\boldsymbol\theta\mid\mathcal D)\,d\boldsymbol\theta,
$$
:eqlabel:`eq_mdl-bayes-predictive`

它对每个参数向量的预测取平均，权重是给定数据 $\mathcal D$ 后该向量的后验密度。

```{.python .input #bayesian-computation-imports}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #bayesian-computation-imports}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #bayesian-computation-imports}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #bayesian-computation-imports}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 贝叶斯逻辑回归的后验
:label:`sec_mdl-bayes-target`

为了公平地比较各种近似方法，我们需要一个没有闭式解、却仍能对照精确答案检验的后验。回忆一下，当后验与先验同属一个分布族时，称先验与似然*共轭*，正如硬币上的 Beta 先验在任意多次抛掷之后仍是 Beta 分布（:numref:`sec_mdl-exponential-family`）。高斯先验与逻辑似然并不共轭：我们可以在任意参数向量处计算未归一化的后验，却无法解析地对其积分。不过，由于我们的示例只有两个参数，一个精细的二维网格仍然能给出精确的参照，用来评判每一种近似。

### 模型及其未归一化后验

在一维逻辑回归中，每个二值标签 $y_i\in\{0,1\}$ 的概率由输入 $x_i$ 的线性函数决定，

$$
P(y_i=1\mid x_i,\boldsymbol\theta)
=\operatorname{sigmoid}(\theta_0+\theta_1x_i)
=\operatorname{sigmoid}(\mathbf z_i^\top\boldsymbol\theta),
\qquad
\operatorname{sigmoid}(z)=\frac{1}{1+e^{-z}},
$$

其中 $\mathbf z_i=(1,x_i)^\top$。预测概率在线性函数过零处——即 $x=-\theta_0/\theta_1$ 处——穿过 $\tfrac12$，而斜率 $\theta_1$ 控制曲线在该处上升的陡峭程度。我们为截距和斜率放置独立的高斯先验 $\theta_j\sim\mathcal N(0,\tau^2)$，先验标准差为 $\tau$。由贝叶斯法则，后验正比于 $n$ 个标签的似然乘以先验：

$$
p(\boldsymbol\theta\mid\mathcal D)
\propto
\left[\prod_{i=1}^n
 \operatorname{sigmoid}(\mathbf z_i^\top\boldsymbol\theta)^{y_i}
 \big(1-\operatorname{sigmoid}(\mathbf z_i^\top\boldsymbol\theta)\big)^{1-y_i}\right]
\exp\!\left(-\frac{\|\boldsymbol\theta\|^2}{2\tau^2}\right).
$$
:eqlabel:`eq_mdl-bayes-logistic-posterior`

方括号中的乘积是似然，指数因子是先验。缺失的归一化常数就是**证据** $p(\mathcal D)=\int p(\mathcal D,\boldsymbol\theta)\,d\boldsymbol\theta$，它是对所有参数向量的积分，没有闭式形式。我们把右端记为 $\widetilde p(\boldsymbol\theta)=p(\mathcal D,\boldsymbol\theta)$，即*未归一化后验*，于是归一化后的后验就是 $\widetilde p/p(\mathcal D)$。

对于贯穿全节的运行数据集，我们取 $n=20$ 个从 $[0,4]$ 均匀抽取的输入，并由真实参数向量 $\boldsymbol\theta^\star=(-3,1.5)$ 生成标签，其概率曲线在 $x=2$ 处穿过 $\tfrac12$，并从 $x=0$ 处的 $\operatorname{sigmoid}(-3)\approx0.05$ 上升到 $x=4$ 处的 $\operatorname{sigmoid}(3)\approx0.95$。我们把先验方差设为 $\tau^2=4$。在二十个数据点下，后验仍然足够宽，使本节中每一种近似效应都能清楚显现。我们不在每次运行时重新抽取数据集，而是固定一组有代表性的二十个点（在下面测量的后验摘要上，从 1,500 个模拟数据集中挑选出的最典型的一组），以便引用具体的参照数值。我们运行的每个采样器仍使用新的随机数，因此采样器结果以典型范围的形式报告。在代码中，`log_joint` 计算 $\log\widetilde p$，用 `logaddexp(0, z)` 计算 $\log(1+e^z)$，以防 logits 很大时溢出。

```{.python .input #bayesian-computation-model}
rng = np.random.default_rng()
n, prior_var = 20, 4.0                        # prior_var is tau^2
theta_star = np.array([-3.0, 1.5])

def sigmoid(z):
    return np.exp(-np.logaddexp(0.0, -z))

x = np.array([0.1, 0.3, 0.3, 0.4, 0.8, 1.4, 1.5, 1.6, 1.8, 2.1,
              2.2, 2.3, 2.6, 2.7, 3.0, 3.1, 3.4, 3.5, 3.6, 3.7])
y = np.array([0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1])
Z = np.column_stack([np.ones(n), x])          # rows z_i = (1, x_i)

def log_joint(theta, Z=Z, y=y, prior_var=prior_var):
    """log p(D, theta) up to a constant; theta has final dimension 2."""
    logits = np.einsum('...d,nd->...n', theta, Z)
    log_lik = (y * logits - np.logaddexp(0.0, logits)).sum(axis=-1)
    return log_lik - 0.5 * (theta**2).sum(axis=-1) / prior_var

print(f'{n} points, {y.sum()} of them labeled 1')
```

### 梯度与海森矩阵

下面的若干方法依赖 $\log\widetilde p$ 的斜率和曲率，所以值得先一次性把它们推导出来。对每个对数似然项 $y_i\,\mathbf z_i^\top\boldsymbol\theta-\log(1+e^{\mathbf z_i^\top\boldsymbol\theta})$ 求导得到 $(y_i-p_i)\,\mathbf z_i$，其中 $p_i=\operatorname{sigmoid}(\mathbf z_i^\top\boldsymbol\theta)$，而高斯先验贡献 $-\boldsymbol\theta/\tau^2$。把输入行 $\mathbf z_i^\top$ 堆叠成 $n\times2$ 的矩阵 $\mathbf Z$，得到梯度 $\nabla\log\widetilde p(\boldsymbol\theta)=\mathbf Z^\top(\mathbf y-\mathbf p)-\boldsymbol\theta/\tau^2$。它的几何意义一目了然：每个训练点沿 $\mathbf z_i$ 方向推 $\boldsymbol\theta$，推力与其预测残差 $y_i-p_i$ 成正比，而先验则轻轻地把参数拉回原点。再求一次导数得到负海森矩阵

$$
\mathbf H(\boldsymbol\theta)
=-\nabla^2\log\widetilde p(\boldsymbol\theta)
=\mathbf Z^\top\operatorname{diag}\!\big(p_i(1-p_i)\big)\mathbf Z
+\tau^{-2}\mathbf I.
$$
:eqlabel:`eq_mdl-bayes-hessian`

这里数据项是输入的加权 Gram 矩阵。由于每个权重 $p_i(1-p_i)\le\tfrac14$ 在 $p_i=\tfrac12$ 处取最大，模型最不确定的点贡献的曲率最大。加上先验项 $\tau^{-2}\mathbf I$ 后，每个特征值至少提升 $\tau^{-2}$，因此 $\mathbf H(\boldsymbol\theta)$ 处处严格正定。于是对数后验严格凹，并具有唯一最大值。即使训练数据线性可分，该最大值仍然有限，因为对数似然永不为正，而二次先验惩罚在每个方向上都无界下降。

```{.python .input #mdl-bayesian-computation-the-gradient-and-the-hessian-1}
def grad_log_joint(theta, Z=Z, y=y, prior_var=prior_var):
    """Gradient of log p(D, theta); one row per row of theta."""
    theta = np.atleast_2d(theta)
    return (y - sigmoid(theta @ Z.T)) @ Z - theta / prior_var

def neg_hessian(theta, Z=Z, y=y, prior_var=prior_var):
    """H(theta) = Z^T diag(p (1 - p)) Z + I / tau^2."""
    p = sigmoid(Z @ theta)
    return Z.T @ (Z * (p * (1 - p))[:, None]) + np.eye(2) / prior_var
```

只有两个参数时，手写这些导数毫不费力。对于更大的模型，我们只会实现 $\log\widetilde p$，让自动微分提供梯度和海森矩阵。

注意，本节中每种方法都只通过 $\widetilde p$ 来访问后验，无论是通过它的取值、梯度还是海森矩阵。

### 后验众数与拉普拉斯近似
:label:`subsec_mdl-bayes-laplace`

我们的第一种、也是最廉价的近似，直接建立在一个我们已经会运行的优化之上。后验的峰值就是 MAP 估计，即 :numref:`sec_mdl-maximum_likelihood` 中的带惩罚拟合，而牛顿法 $\boldsymbol\theta\leftarrow\boldsymbol\theta+\mathbf H(\boldsymbol\theta)^{-1}\nabla\log\widetilde p(\boldsymbol\theta)$ 只需几次迭代就能到达该点。再额外求一次海森矩阵，就把这个点估计变成一个高斯分布。

具体来说，我们拟合一个以众数 $\boldsymbol\theta_{\mathrm{MAP}}$ 为中心的高斯。把 $\log\widetilde p$ 在 $\boldsymbol\theta_{\mathrm{MAP}}$ 附近展开到二阶，并记 $\mathbf H=\mathbf H(\boldsymbol\theta_{\mathrm{MAP}})$，得到

$$
\log\widetilde p(\boldsymbol\theta)
\approx\log\widetilde p(\boldsymbol\theta_{\mathrm{MAP}})
-\tfrac12(\boldsymbol\theta-\boldsymbol\theta_{\mathrm{MAP}})^\top
\mathbf H(\boldsymbol\theta-\boldsymbol\theta_{\mathrm{MAP}}).
$$
:eqlabel:`eq_mdl-bayes-laplace-taylor`

这里没有线性项，因为梯度在众数处为零。差一个可加常数，右端正是均值为 $\boldsymbol\theta_{\mathrm{MAP}}$、协方差为 $\mathbf H^{-1}$ 的高斯的对数密度。因此取指数就得到**拉普拉斯近似**，

$$
p(\boldsymbol\theta\mid\mathcal D)
\approx\mathcal N(\boldsymbol\theta_{\mathrm{MAP}},\mathbf H^{-1}).
$$
:eqlabel:`eq_mdl-bayes-laplace`

要使这个近似有良好定义，$\log\widetilde p$ 必须在一个内部众数处二阶可微，且负海森矩阵 $\mathbf H$ 正定，这两点在这里都成立。直观上，尖锐的峰值曲率大，因此产生的窄高斯方差小。这个高斯只匹配后验峰值的位置与局部曲率，别的一概不管。

一个一维例子能让这种行为立刻可见。考虑偏斜的后验 $\mathrm{Gamma}(4,1)$，其未归一化密度为 $\theta^3e^{-\theta}$（$\theta>0$）。它的对数密度 $3\log\theta-\theta$ 的导数为 $3/\theta-1$，在众数 $\theta=3$ 处为零，二阶导数为负，等于 $3/\theta^2=\tfrac13$。因此拉普拉斯近似是 $\mathcal N(3,3)$，标准差 $\sqrt{3}\approx1.73$。由于精确后验的均值为 $4$、方差为 $4$，这个高斯偏左太多、太窄，甚至把 $\Phi(-\sqrt3)\approx4.2\%$ 的质量放在 $\theta=0$ 以下——那里真实密度为零（:numref:`fig_mdl-prob-bayes-laplace`）。

把同样的计算用到均匀先验下一枚抛出 9 次正面、4 次反面的硬币上，就能重现 :numref:`subsec_mdl-coin-error-bar` 中的极大似然估计 $9/13$ 及其标准误 $0.128$。事实上，在平坦先验下，拉普拉斯近似不过就是极大似然估计配上它的渐近误差条（练习 :exref:`ex_mdl-bayesian-computation-laplace-parameterization`）。

![偏斜一维后验（众数为 3 的 Gamma(4,1) 密度）上的拉普拉斯近似。左：对数密度的二次拟合只匹配众数处的取值、斜率与曲率，别的一概不管。右：取指数之后，拉普拉斯高斯 $\mathcal{N}(3,3)$ 匹配了峰值，却错过了偏斜，把 4.2% 的质量（橙色阴影）放在支撑边界 $\theta=0$ 以下——那里后验为零——同时低估了右尾；真实均值为 4。](../img/mdl-prob-bayes-laplace.svg)
:label:`fig_mdl-prob-bayes-laplace`

注意，未知的证据从未进入这个计算：$\log p(\mathcal D)$ 在 $\log p(\boldsymbol\theta\mid\mathcal D)$ 中只是一个可加常数，因此求导时便消失了。更好的是，对 :eqref:`eq_mdl-bayes-laplace-taylor` 右端的指数函数积分，甚至能给出证据本身的一个估计：在 $d$ 维下 $p(\mathcal D)\approx\widetilde p(\boldsymbol\theta_{\mathrm{MAP}})(2\pi)^{d/2}\det(\mathbf H)^{-1/2}$（练习 :exref:`ex_mdl-bayesian-computation-evidence`）。

由于拉普拉斯近似只用到单个峰值处的局部导数，它对偏斜、重尾、参数边界以及额外的众数都视而不见，而且它把分布的中心放在众数而非均值处。可扩展性也是个问题：对于有 $d$ 个参数的神经网络，$\mathbf H$ 有 $d^2$ 个元素，因此实际应用通常只保留它的对角线，或把近似限制在最后一层。

在代码中，从原点出发的十步牛顿迭代定位众数，一次矩阵求逆给出拉普拉斯协方差。

```{.python .input #bayesian-computation-map-predictive}
theta_map = np.zeros(2)
for _ in range(10):                                   # Newton's method
    theta_map += np.linalg.solve(neg_hessian(theta_map),
                                 grad_log_joint(theta_map)[0])
laplace_cov = np.linalg.inv(neg_hessian(theta_map))
laplace_sd = np.sqrt(np.diag(laplace_cov))
laplace_rho = laplace_cov[0, 1] / (laplace_sd[0] * laplace_sd[1])
print('MAP                :', theta_map.round(3))
print('Laplace sd         :', laplace_sd.round(3))
print('Laplace correlation:', round(laplace_rho, 3))
```

后验众数位于 $(-2.14,\,1.12)$，比生成参数 $(-3,1.5)$ 对应的直线更平缓。拉普拉斯标准差对截距是 $1.00$，对斜率是 $0.46$，使真值在每个坐标上相距略小于一个标准差。还要注意很强的负相关 $-0.86$：更陡的直线必须从更低处出发，才能穿过同一团点。

### 网格参照

要看拉普拉斯近似究竟有多准，我们需要把精确后验作为基准。只有两个参数时，我们可以在一个精细的 $m\times m$ 网格上计算 $\log\widetilde p$，为数值稳定性减去最大值，取指数，再把权重归一化为和为一。在 $d$ 维下，这样的格点需要 $m^d$ 次计算，所以网格积分纯粹是低维参照。即便在二维，我们也得知道盒子放在哪里：把网格中心放在 $\boldsymbol\theta_{\mathrm{MAP}}$，每个方向跨七个拉普拉斯标准差，只把可忽略的尾部留在外面。

```{.python .input #bayesian-computation-grid}
k, m = 7, 241                    # half-width in Laplace sds, points per axis
grid_axes = [np.linspace(c - k * s, c + k * s, m)
             for c, s in zip(theta_map, laplace_sd)]
B0, B1 = np.meshgrid(*grid_axes, indexing='ij')
grid_theta = np.stack([B0.ravel(), B1.ravel()], axis=1)
grid_logp = log_joint(grid_theta)
grid_weight = np.exp(grid_logp - grid_logp.max())
grid_weight /= grid_weight.sum()
post_mean = grid_weight @ grid_theta
centered = grid_theta - post_mean
post_cov = (centered * grid_weight[:, None]).T @ centered
post_sd = np.sqrt(np.diag(post_cov))
post_rho = post_cov[0, 1] / (post_sd[0] * post_sd[1])
print('grid mean       :', post_mean.round(3), '  MAP:', theta_map.round(3))
print('grid sd         :', post_sd.round(3), '  Laplace:', laplace_sd.round(3))
print('grid correlation:', round(post_rho, 3))
print('(mean - MAP)/sd :', ((post_mean - theta_map) / post_sd).round(2))
```

网格揭示出拉普拉斯近似错过的偏斜。斜率的后验均值 $1.24$ 比 MAP 估计 $1.12$ 高出四分之一个后验标准差，而截距的均值 $-2.35$ 比其 MAP 低五分之一个标准差。拉普拉斯标准差窄了 $4$ 到 $5\%$，相关系数则吻合到两位数字。这些宽度误差不算大；更重要的差异在于后验偏向更陡的直线，所以它的均值与众数并不重合。

### 代入式预测与后验预测

现在我们可以直接回答开篇的问题了。*代入式*预测 $\operatorname{sigmoid}(\mathbf z_\star^\top\boldsymbol\theta_{\mathrm{MAP}})$ 只依赖众数，而后验预测 :eqref:`eq_mdl-bayes-predictive` 则用后验权重把 $\operatorname{sigmoid}(\mathbf z_\star^\top\boldsymbol\theta)$ 在网格上平均。我们在三个测试输入 $x_\star\in\{-3,2,7\}$ 处比较两种预测——它们分别位于训练数据下方、内部和上方——并对照在所有看似合理的参数向量上覆盖中间 90% 预测值的区间。

```{.python .input #mdl-bayesian-computation-the-plug-in-and-the-posterior-predictive-1}
x_new = np.array([-3.0, 2.0, 7.0])
Z_new = np.column_stack([np.ones(len(x_new)), x_new])
grid_probs = sigmoid(grid_theta @ Z_new.T)     # each grid vector's answer
plug_in = sigmoid(Z_new @ theta_map)
predictive = grid_weight @ grid_probs
for j, x0 in enumerate(x_new):
    order = np.argsort(grid_probs[:, j])
    cdf = np.cumsum(grid_weight[order])
    lo, hi = grid_probs[order[np.searchsorted(cdf, [0.05, 0.95])], j]
    print(f'x={x0:+.0f}: plug-in {plug_in[j]:.4f}, predictive '
          f'{predictive[j]:.4f}, middle 90%: [{lo:.2g}, {hi:.4f}]')
a = grid_theta @ Z_new[0]                      # logits at x = -3
mu = grid_weight @ a
s2 = grid_weight @ (a - mu)**2
print(f'x=-3, log scale: plug-in {np.log(plug_in[0]):.2f}, '
      f'mean logit {mu:.2f}, plus s^2/2 {mu + s2 / 2:.2f},')
print(f'                 log E[e^a] {np.log(grid_weight @ np.exp(a)):.2f}, '
      f'predictive {np.log(predictive[0]):.2f}')
```

在训练范围内部 $x_\star=2$ 处，两种预测（$0.524$ 与 $0.529$）的差异在 $0.01$ 以内，而看似合理的参数向量给出的预测跨度为 $0.32$ 到 $0.74$ 这个中等区间。在远离数据的 $x_\star=-3$ 处，中部 90% 的合理预测跨越三个数量级以上，从 $4\times10^{-5}$ 到 $0.09$，而后验预测（$0.019$）是代入式数值（$0.0041$）的 $4.6$ 倍。在 $x_\star=7$ 处，标签 $0$ 的概率也出现同样的放大（$0.017$ 对 $0.003$）。由于如此接近 $0$ 或 $1$ 的概率在对数几率尺度 $\log\frac{P}{1-P}$ 上最容易比较，我们在更宽的范围上绘制两条曲线，并在底部标出训练输入。

```{.python .input #mdl-bayesian-computation-the-plug-in-and-the-posterior-predictive-2}
def log_odds(p):
    return np.log(p) - np.log1p(-p)

xs = np.linspace(-4, 8, 121)
Z_xs = np.column_stack([np.ones_like(xs), xs])
plug_xs = Z_xs @ theta_map                       # log-odds of the plug-in
pred_xs = log_odds(grid_weight @ sigmoid(grid_theta @ Z_xs.T))
rug = np.full(n, min(plug_xs.min(), pred_xs.min()) - 1)
d2l.plot([xs, xs, x], [plug_xs, pred_xs, rug],
         xlabel='x', ylabel='log-odds of y = 1', fmts=('-', 'm--', 'k|'),
         legend=['plug-in (MAP)', 'posterior predictive', 'training inputs'],
         figsize=(5, 3))
```

在对数几率尺度上，代入式预测就是直线 $\theta_0+\theta_1x$。在 $[0,4]$ 内部，后验预测紧贴这条直线；在训练数据之外，它弯回零的方向。两种相互竞争的效应造成了这一差距。第一，后验均值的斜率比 MAP 估计更陡，这把极端预测推*离* $\tfrac12$。第二，在一个 logit 分布上对 sigmoid 取平均，会把预测拉*向* $\tfrac12$：在远离数据处，斜率更平缓的合理参数向量给出的概率远大于典型向量，而这些较大的概率主导了平均。

哪一种效应占上风，又占多少？一个快速的粗略推算可以估计平均效应的大小。在概率很小的地方，$\operatorname{sigmoid}(a)\approx e^a$，所以预测概率大致就是 $e^a$ 在后验上的平均，其中 logit 为 $a=\mathbf z_\star^\top\boldsymbol\theta$。如果 $a$ 服从均值为 $\mu$、方差为 $s^2$ 的高斯分布，其矩母函数给出 $\mathbb{E}[e^a]=e^{\mu+s^2/2}$，把对数概率在均值 logit 处的取值提高 $s^2/2$。在 $x_\star=-3$ 处，网格给出 $s^2/2=2.87$，这预示着 $e^{2.87}\approx18$ 倍的放大。然而实际倍数只有 $4.6$，在对数尺度上仅上升 $1.51$。缺失的 $1.36$ 奈特去了哪里？上面代码的最后两行从代入式预测一步步走到后验预测：

| $x_\star=-3$ 处的步骤 | 对数概率 | 变化 |
|:--|:--:|--:|
| 代入式：众数处的 logit | $-5.49$ | |
| logit 的后验均值 | $-6.06$ | $-0.57$ |
| 加上 $s^2/2$，如同高斯 logit | $-3.19$ | $+2.87$ |
| 在 logit 的实际分布上对 $e^a$ 取平均 | $-3.66$ | $-0.47$ |
| 用 $\operatorname{sigmoid}(a)$ 而非 $e^a$ 取平均：即预测值 | $-3.98$ | $-0.32$ |

三项向下的修正解释了 $2.87$ 与 $1.51$ 之间的全部差距。第一，$s^2/2$ 的提升从均值 logit 出发而非代入式 logit，而更陡的后验均值低了 $0.57$。第二，logit 是偏斜的而非高斯的：它朝非常负的取值方向有一条长尾，朝零方向有一条较短的尾，而 $e^a$ 的平均几乎全部质量都落在后者，于是又削减 $0.47$。第三，主导平均的那些向量在 $x_\star=-3$ 处的概率已不再微小，所以 sigmoid 弯到 $e^a$ 以下，再减去最后的 $0.32$。总共，$2.87-0.57-0.47-0.32=1.51$。

因此，高斯计算是有用的向导，而非精确定律：它把方向、大致量级以及关于 $x_\star$ 的渐近依赖关系都搞对了。具体来说，logit 方差 $\textrm{Var}(\theta_0)+2x_\star\textrm{Cov}(\theta_0,\theta_1)+x_\star^2\textrm{Var}(\theta_1)$ 随距数据的距离二次增长，而均值偏移只线性增长。远离训练输入时，方差项不可避免地占上风，而在数据内部两种效应都可忽略（练习 :exref:`ex_mdl-bayesian-computation-moderated-predictions`）。

注意，更大的预测概率未必更接近生成数据的真值。真实直线在 $x_\star=-3$ 处给出 $\operatorname{sigmoid}(-3-1.5\cdot3)=\operatorname{sigmoid}(-7.5)\approx0.0006$，它低于代入式预测和后验预测，因为二十个点无法确定斜率，而先验把它向零收缩。该真实概率确实稳稳落在 90% 后验区间内，这对一个典型数据集来说正是预期之中的。后验预测并不声称知道真实参数；它给出的是与先验及二十个观测相容的所有参数向量上 $y_\star=1$ 的精确概率的平均。本节余下部分要问的是：当参数空间大到无法使用网格时，如何计算这样的平均。

## 拒绝采样与重要性采样
:label:`sec_mdl-bayes-importance`

拉普拉斯近似很快，但它以众数为中心，忽略了偏斜。如果我们能直接从精确后验中抽样，它们的经验平均就能干净地估计任何后验期望，自动捕捉偏斜与尾部。本节的两个方法把来自可处理*提议*分布 $q$ 的样本，变成来自后验的精确样本或加权样本，且只依赖比值 $\widetilde p/q$。

### 拒绝采样
:label:`subsec_mdl-bayes-rejection`

最简单的精确采样器从 $q$ 中抽取候选，保留一部分，丢弃其余。选择一个易于采样和求值的提议 $q$，以及一个常数 $M$，使得对每个 $\boldsymbol\theta$ 都有 $Mq(\boldsymbol\theta)\ge\widetilde p(\boldsymbol\theta)$，从而在未归一化后验上方形成一个包络。对每个样本 $\boldsymbol\theta\sim q$，我们以如下概率保留它

$$
a(\boldsymbol\theta)=\frac{\widetilde p(\boldsymbol\theta)}{M\,q(\boldsymbol\theta)}.
$$
:eqlabel:`eq_mdl-bayes-rejection`

几何上，接受概率是目标高度与包络高度在提议点处的比值。每个被接受的样本都是 $p(\boldsymbol\theta\mid\mathcal D)$ 的精确样本，总体接受率为 $p(\mathcal D)/M$。验证只需两行：一个提议以概率 $q(\boldsymbol\theta)\,d\boldsymbol\theta$ 落在 $\boldsymbol\theta$ 周围无穷小区域 $d\boldsymbol\theta$ 内，并以概率 $a(\boldsymbol\theta)$ 被接受，所以落在此处且被保留的联合概率是 $\widetilde p(\boldsymbol\theta)\,d\boldsymbol\theta/M$。对所有 $\boldsymbol\theta$ 积分得到边际接受概率 $\int\widetilde p/M=p(\mathcal D)/M$，用联合密度除以该边际，就得到被保留样本的条件密度 $\widetilde p(\boldsymbol\theta)/p(\mathcal D)=p(\boldsymbol\theta\mid\mathcal D)$。

关键在于，未知的证据只出现在接受率中，从不出现在接受或拒绝的规则本身里。如果我们选先验作为提议 $q$，那么 $\widetilde p/q$ 就是似然，而 $M$ 是它的最大值：我们从先验中抽参数向量，并以其似然除以最大似然的概率保留每一个。

要看拒绝采样随着数据积累而退化得多快，考虑均匀先验下一枚抛出 9 次正面、4 次反面的硬币。似然 $\theta^9(1-\theta)^4$ 在 $\theta=9/13$ 处取最大值 $M=(9/13)^9(4/13)^4\approx3.3\times10^{-4}$，而证据为 $p(\mathcal D)=\int_0^1\theta^9(1-\theta)^4\,d\theta=9!\,4!/14!\approx1.0\times10^{-4}$，接受率为 $0.305$。把数据乘以十（90 次正面、40 次反面），接受率降到 $0.10$；乘以一百，降到 $0.03$。由于后验宽度按 $1/\sqrt n$ 收缩而先验保持不变，接受率在一维下按 $1/\sqrt n$ 衰减，在 $d$ 维下按 $n^{-d/2}$ 衰减。一次从均匀先验抽取 100,000 个样本的快速模拟印证了这一计算。

```{.python .input #mdl-bayesian-computation-rejection-sampling}
N = 100_000
theta_coin = rng.random(N)                    # draws from the uniform prior
lik = theta_coin**9 * (1 - theta_coin)**4     # likelihood of 9 heads, 4 tails
M = (9 / 13)**9 * (4 / 13)**4                 # its maximum, at theta = 9/13
kept = theta_coin[rng.random(N) < lik / M]
print(f'acceptance {len(kept) / N:.3f}, mean {kept.mean():.3f}, '
      f'sd {kept.std():.3f}')
```

在实践中，两个严重障碍限制了拒绝采样。第一，我们必须知道一个有效的上界 $M$，而在简单模型之外这很少可得。第二，即使每个观测对应的参数数量固定，接受率也至少随维度 $d$ 指数衰减。

### 重要性权重

拒绝采样丢弃了它生成的大部分样本。与其用比值 $w=\widetilde p/q$ 抛硬币来丢弃候选，我们可以保留每个样本并按 $w$ 加权。要理解为什么这行得通，把任意后验期望写成两个积分之比，并在两个积分内部都乘除 $q$：

$$
\begin{aligned}
\mathbb{E}_{p(\cdot\mid\mathcal D)}[h(\boldsymbol\theta)]
&=\frac{\int h\,\widetilde p\,d\boldsymbol\theta}{\int\widetilde p\,d\boldsymbol\theta}
=\frac{\int h\,\frac{\widetilde p}{q}\,q\,d\boldsymbol\theta}
      {\int\frac{\widetilde p}{q}\,q\,d\boldsymbol\theta} \\
&=\frac{\mathbb{E}_q[w(\boldsymbol\theta)h(\boldsymbol\theta)]}
     {\mathbb{E}_q[w(\boldsymbol\theta)]},
\qquad
w(\boldsymbol\theta)=\frac{\widetilde p(\boldsymbol\theta)}
                           {q(\boldsymbol\theta)}.
\end{aligned}
$$
:eqlabel:`eq_mdl-bayes-importance`

分母 $\mathbb{E}_q[w]$ 等于未知的证据 $p(\mathcal D)=\int\widetilde p$，我们永远不需要显式计算它，因为同一个归一化常数同时缩放分子和分母。把两个期望替换为在样本 $\boldsymbol\theta_1,\ldots,\boldsymbol\theta_N\sim q$ 上的平均，就得到**自归一化重要性采样** $\sum_sw_sh(\boldsymbol\theta_s)/\sum_sw_s$。由大数定律，当 $N\to\infty$ 时这个比值收敛到精确的后验期望，不过在有限的 $N$ 下它带有小的偏差，因为它是两个随机平均之比。由于许多似然项相乘在浮点中很快下溢，我们总是先计算对数权重，在取指数之前减去最大的对数权重，正如 log-sum-exp 技巧那样。当 $q$ 是先验时，重要性权重就退化为似然：每个先验样本按其解释观测数据的程度加权。

### 有效样本量

保留每个样本并不意味着每个样本都同样有用。在一个加权样本中，如果单个样本几乎承载了全部权重，那么无论 $N$ 多大，它在效果上都只值一个样本。为了量化这一点，我们用归一化权重 $\bar w_s=w_s/\sum_rw_r$ 定义**有效样本量**（ESS）：

$$
N_{\mathrm{eff}}=\frac{1}{\sum_{s=1}^N\bar w_s^2}.
$$
:eqlabel:`eq_mdl-bayes-is-ess`

当所有权重相等时（$\bar w_s=1/N$），$N_{\mathrm{eff}}=N$；当单个样本拿走全部权重时，$N_{\mathrm{eff}}=1$。粗略地说，ESS 估计的是这个加权样本相当于多少个来自精确后验的独立样本。然而我们很快就会看到，它仍可能在两个重要方面产生误导。

**命题。** 当 $N\to\infty$ 时，

$$
\frac{N_{\mathrm{eff}}}{N}\to\frac{(\mathbb{E}_q[w])^2}{\mathbb{E}_q[w^2]}
=\frac{1}{1+\chi^2(p\,\|\,q)},
\qquad
\chi^2(p\,\|\,q)=\int\frac{p^2}{q}\,d\boldsymbol\theta-1,
$$
:eqlabel:`eq_mdl-bayes-ess-limit`

其中 $p$ 是归一化后的后验。对同一个提议 $q$，这个极限效率总是不低于拒绝采样的接受率 $p(\mathcal D)/M$。

**证明。** 把 :eqref:`eq_mdl-bayes-is-ess` 的分子和分母都除以 $N^2$，得到 $N_{\mathrm{eff}}/N=(\frac1N\sum_sw_s)^2/(\frac1N\sum_sw_s^2)$，大数定律适用于这两个平均。代入 $w=p(\mathcal D)\,p/q$ 得到 $\mathbb{E}_q[w^2]=p(\mathcal D)^2\int p^2/q$ 与 $\mathbb{E}_q[w]=p(\mathcal D)$，即 $\chi^2$ 散度表达式。最后，由于 $w\le M$，有 $\mathbb{E}_q[w^2]\le M\,\mathbb{E}_q[w]$，所以极限至少是 $\mathbb{E}_q[w]/M=p(\mathcal D)/M$。$\blacksquare$

因此，ESS 是 $q$ 与 $p$ 匹配程度的一个经验度量。在 $N$ 很大的极限下，重要性采样保留的有效样本至少与拒绝采样接受的样本一样多，而且从不需要包络界 $M$。回到以均匀先验为提议的硬币，$\mathbb{E}_q[w^2]=\int_0^1\theta^{18}(1-\theta)^8\,d\theta$，给出的极限 ESS 比例为 $0.42$，而拒绝采样的接受率为 $0.305$。我们可以复用拒绝采样单元中的同一批样本，只是对它们重新加权，而不是丢弃其中的三分之二。

```{.python .input #mdl-bayesian-computation-the-effective-sample-size}
w = lik / lik.sum()                           # normalized weights
post_coin = w @ theta_coin
print(f'ESS fraction {1 / (w @ w) / N:.3f}, mean {post_coin:.3f}, '
      f'sd {np.sqrt(w @ (theta_coin - post_coin)**2):.3f}')
```

这个极限公式还揭示了尺度不当的提议可以失败得多么剧烈。对于标准差为 $s_p$ 的一维高斯目标，以及标准差为 $s_q=rs_p$ 的中心化高斯提议，极限 ESS 比例为 $\sqrt{2r^2-1}/r^2$（练习 :exref:`ex_mdl-bayesian-computation-weight-ess`）。该曲线在 $r=0.8$ 处等于 $0.83$，在 $r=1$ 时达到峰值 $1$，然后平缓地降到 $r=2$ 处的 $0.66$ 和 $r=3$ 处的 $0.46$。然而，当 $r\le1/\sqrt2$ 时，它因为 $\mathbb{E}_q[w^2]=\infty$ 而骤降为零。过窄的提议失败得远比过宽的提议更惨烈。

两个条件保证重要性恒等式 :eqref:`eq_mdl-bayes-importance` 成立：在 $\widetilde p(\boldsymbol\theta)>0$ 的所有地方 $q(\boldsymbol\theta)>0$，且 $\mathbb{E}_q|wh|<\infty$。要得到中心极限定理、从而得到 $O(1/\sqrt N)$ 的误差条，我们还需要 $\mathbb{E}_q[w^2]$ 与 $\mathbb{E}_q[w^2h^2]$ 有限。即便这些条件都成立，有限样本下的 ESS 仍可能危险地乐观，正如 :numref:`fig_mdl-prob-bayes-importance` 所示。

![用两种不同提议对双峰目标做重要性采样；竖线显示 24 个样本的归一化权重。左：较窄的提议从未访问右侧的峰，因此其权重看起来近乎均匀（24 个中 ESS 为 23），尽管它的估计错得离谱。右：较宽的提议覆盖了两个峰；其权重不那么均匀（24 个中 ESS 为 17），但它的估计准确得多。ESS 衡量的是权重的不均匀程度，而不是提议是否找到了后验的全部质量。](../img/mdl-prob-bayes-importance.svg)
:label:`fig_mdl-prob-bayes-importance`

### 逻辑后验的提议分布

我们应当如何为逻辑回归后验选择提议？让我们比较两个高斯——用 20,000 个样本的先验，和用 5,000 个样本的拉普拉斯近似——记录 ESS 占样本数的比例、最大的归一化权重，以及估计的后验均值相对于网格参照的误差（以后验标准差为单位）。

```{.python .input #bayesian-computation-importance}
def gaussian_logpdf(samples, mean, cov):
    diff = samples - mean
    _, logdet = np.linalg.slogdet(cov)
    maha = np.einsum('ni,ij,nj->n', diff, np.linalg.inv(cov), diff)
    return -0.5 * (len(mean) * np.log(2 * np.pi) + logdet + maha)

def importance(log_target, mean, cov, N):
    """Self-normalized importance sampling from a Gaussian proposal."""
    samples = rng.multivariate_normal(mean, cov, N)
    log_w = log_target(samples) - gaussian_logpdf(samples, mean, cov)
    w = np.exp(log_w - log_w.max())
    w /= w.sum()
    return w @ samples, 1 / (w @ w), w.max()

for name, mean, cov, N in [('prior', np.zeros(2), prior_var * np.eye(2), 20000),
                           ('Laplace', theta_map, laplace_cov, 5000)]:
    estimate, ess, w_max = importance(log_joint, mean, cov, N)
    error = np.abs(estimate - post_mean) / post_sd
    print(f'{name:8s}: ESS {ess / N:.1%} of {N}, largest weight '
          f'{w_max:.4f}, error in sds {error.round(3)}')
```

以先验作为提议，ESS 仅为样本数的大约 4%，因为大多数先验样本落在似然可忽略的地方。用拉普拉斯高斯把提议瞄准后验，会把 ESS 大幅提升：通常有 80% 到 90% 的样本有效，尽管偶尔某次运行会低得多。两种提议通常都能把后验均值估计到网格参照的百分之几个后验标准差以内，很少偏差超过 $0.15$。

然而，拉普拉斯提议隐藏着一个典型的 ESS 输出永远不会暴露的微妙缺陷。在远离原点处，后验的尾部由先验支配：沿任意射线 $\boldsymbol\theta=t\mathbf v$，对数似然至多随 $t$ 线性衰减（练习 :exref:`ex_mdl-bayesian-computation-posterior-tails`），而对数先验按 $-t^2/(2\tau^2)$ 二次衰减。因此，对于高斯提议 $\mathcal N(\mathbf m,\mathbf S)$，只要 $\mathbf S$ 的某个特征值低于 $\tau^2/2=2$，积分 $\mathbb{E}_q[w^2]=\int\widetilde p^2/q$ 就发散。这里拉普拉斯协方差的两个特征值（大约 $1.17$ 和 $0.05$）都远低于 $2$，所以重要性权重在*每个*方向上方差都是无穷，而不只是沿某一条细轴。

为什么我们那次 5,000 样本的运行看起来如此健康？因为权重爆炸的区域位于许多个拉普拉斯标准差之外，所以大多数 5,000 样本的运行从不会撞进去。然而，在百来次运行中有少数几次，一个遥远的样本会占据总权重的巨大份额，ESS 骤然崩塌。单次运行无法暴露这种不稳定性；只有重复运行或尾部分析才能。两个简单的修正可以恢复有限的权重方差：用尾更重的 Student-$t$ 提议替代高斯（练习 :exref:`ex_mdl-bayesian-computation-posterior-tails`），或者使用*防御性混合*，例如 $q=0.9\,\mathcal N(\boldsymbol\theta_{\mathrm{MAP}},\mathbf H^{-1})+0.1\,\text{prior}$。由于混合密度总是至少为先验密度的十分之一，每个权重都被限制在似然的十倍以内，而似然从不超过 $1$。

重要性采样自动消去了未知的证据，但它仍然要求一个覆盖整个后验的单一全局提议 $q$。在高维中，没有任何简单的全局分布能做到这一点。

## 马尔可夫链蒙特卡洛
:label:`sec_mdl-bayes-mcmc`

与其寻找一个覆盖整个后验的全局提议，我们可以通过局部移动来探索参数空间，设计一个在每个区域停留的时间与该区域后验质量成正比的随机游走。这样的游走就是一条*马尔可夫链*：它的下一个状态只通过*转移规则* $T(\boldsymbol\theta'\mid\boldsymbol\theta)$ 依赖于当前状态，即从 $\boldsymbol\theta$ 移动到 $\boldsymbol\theta'$ 的概率。如果从 $\pi$ 中抽取当前状态后，下一状态也服从 $\pi$，则称分布 $\pi$ 对该链是*平稳的*：

$$
\sum_{\boldsymbol\theta}\pi(\boldsymbol\theta)\,
T(\boldsymbol\theta'\mid\boldsymbol\theta)=\pi(\boldsymbol\theta')
\quad\text{for every }\boldsymbol\theta',
$$
:eqlabel:`eq_mdl-bayes-stationary`

其中对连续参数求和变为积分。我们的目标是构造一个简单的转移规则，使其平稳分布就是后验。

### Metropolis 规则

Metropolis 算法从任意对称提议 $g(\boldsymbol\theta'\mid\boldsymbol\theta)=g(\boldsymbol\theta\mid\boldsymbol\theta')$ 构造这样的链，例如局部高斯步 $\boldsymbol\theta'=\boldsymbol\theta+\mathbf L\boldsymbol\epsilon$。从当前状态 $\boldsymbol\theta$ 出发，我们提议一个候选 $\boldsymbol\theta'\sim g(\cdot\mid\boldsymbol\theta)$。如果候选的后验密度更高或相等，即 $\widetilde p(\boldsymbol\theta')\ge\widetilde p(\boldsymbol\theta)$，我们总是移动到 $\boldsymbol\theta'$。如果它向下走，我们以概率 $\widetilde p(\boldsymbol\theta')/\widetilde p(\boldsymbol\theta)$ 接受它，否则停留在 $\boldsymbol\theta$。关键在于，被拒绝的提议会重复当前状态，而这个重复计入链中的下一个状态（:numref:`fig_mdl-prob-bayes-metropolis`）。

![后验等高线上的 Metropolis 随机游走。从起点方块出发，每一步都提议一个局部移动：上坡移动总被接受（路径），下坡移动依概率被接受，而被拒绝的提议（叉号）让链原地停留一步。长期来看，在任何区域停留的时间比例等于该区域的后验质量。](../img/mdl-prob-bayes-metropolis.svg)
:label:`fig_mdl-prob-bayes-metropolis`

Hastings :cite:`Hastings.1970` 把该规则推广到非对称提议：在密度比上乘以一个修正因子 $g(\boldsymbol\theta\mid\boldsymbol\theta')/g(\boldsymbol\theta'\mid\boldsymbol\theta)$，以补偿提议中的任何方向偏好。于是候选以如下概率被接受

$$
\alpha(\boldsymbol\theta,\boldsymbol\theta')
=\min\!\left(1,
\frac{\widetilde p(\boldsymbol\theta')\,
      g(\boldsymbol\theta\mid\boldsymbol\theta')}
     {\widetilde p(\boldsymbol\theta)\,
      g(\boldsymbol\theta'\mid\boldsymbol\theta)}\right).
$$
:eqlabel:`eq_mdl-bayes-mh`

朝提议很少访问的状态的移动更容易被接受，而当 $g$ 对称时修正因子等于 $1$。又一次地，未知的证据在 $\widetilde p$ 取值的比值中相消。

最小可能的链说明了为什么必须把拒绝计入。考虑两个状态，目标分布为 $\pi=(\tfrac14,\tfrac34)$，以及一个总是提议*另一个*状态的对称提议。从状态 $1$ 出发，目标比值为 $3$，所以链总是跳到状态 $2$。从状态 $2$ 出发，比值为 $\tfrac13$，所以它以概率 $\tfrac13$ 跳到状态 $1$，以概率 $\tfrac23$ 留在状态 $2$。以当前状态为行写出转移矩阵，我们可以直接检验平稳性：

$$
\mathbf T=\begin{pmatrix}0&1\\\tfrac13&\tfrac23\end{pmatrix},
\qquad
\left(\tfrac14,\,\tfrac34\right)\mathbf T
=\left(\tfrac34\cdot\tfrac13,\;\tfrac14+\tfrac34\cdot\tfrac23\right)
=\left(\tfrac14,\,\tfrac34\right).
$$

如果我们丢弃拒绝、只记录被接受的移动，序列就只是交替的 $2, 1, 2, 1$，得到 $(\tfrac12,\tfrac12)$ 而非 $(\tfrac14,\tfrac34)$。正是拒绝之后对状态 $2$ 的反复访问，才赋予状态 $2$ 应有的权重（:numref:`fig_mdl-prob-bayes-two-state`）。

![目标为 $\pi=(1/4,3/4)$ 的两状态 Metropolis 链。从状态 1 到状态 2 的概率流为 $\frac14\cdot1$，回流为 $\frac34\cdot\frac13$；两者都等于 $1/4$，所以占据分布 $(1/4,3/4)$ 在每一步都保持不变。自环表示从状态 2 出发被拒绝的移动；只记录被接受的移动会得到 $(1/2,1/2)$。](../img/mdl-prob-bayes-two-state.svg)
:label:`fig_mdl-prob-bayes-two-state`

### 细致平衡与平稳性

:numref:`fig_mdl-prob-bayes-two-state` 抓住了 Metropolis–Hastings 背后的核心机制：在一步之内，从状态 $1$ 流向状态 $2$ 的概率质量等于流回的质量，因此两个状态都不增不减概率。当这种成对平衡对每一对状态都成立时，目标分布就一定是平稳的。如果你只从本节记住一个理论结果，就记这个。

**命题。** 如果转移规则满足*细致平衡*，

$$
\pi(\boldsymbol\theta)\,T(\boldsymbol\theta'\mid\boldsymbol\theta)
=\pi(\boldsymbol\theta')\,T(\boldsymbol\theta\mid\boldsymbol\theta')
\quad\text{for all }\boldsymbol\theta,\boldsymbol\theta',
$$
:eqlabel:`eq_mdl-bayes-detailed-balance`

那么 $\pi$ 对该链是平稳的。此外，Metropolis–Hastings 链在 $\pi\propto\widetilde p$ 下满足细致平衡。

**证明。** 把 :eqref:`eq_mdl-bayes-detailed-balance` 两边对 $\boldsymbol\theta$ 求和，得到 :eqref:`eq_mdl-bayes-stationary` 的左端，而右端化简为 $\pi(\boldsymbol\theta')\sum_{\boldsymbol\theta}T(\boldsymbol\theta\mid\boldsymbol\theta')=\pi(\boldsymbol\theta')$，因为从 $\boldsymbol\theta'$ 出发的转移概率之和为 $1$。对于第二个论断，当 $\boldsymbol\theta'=\boldsymbol\theta$ 时细致平衡自动成立。当 $\boldsymbol\theta'\ne\boldsymbol\theta$ 时，移动发生当且仅当 $\boldsymbol\theta'$ 被提议并被接受，因此

$$
\begin{aligned}
\pi(\boldsymbol\theta)\,T(\boldsymbol\theta'\mid\boldsymbol\theta)
&=\pi(\boldsymbol\theta)\,g(\boldsymbol\theta'\mid\boldsymbol\theta)\,
\alpha(\boldsymbol\theta,\boldsymbol\theta') \\
&=\min\big\{\pi(\boldsymbol\theta)\,g(\boldsymbol\theta'\mid\boldsymbol\theta),\;
\pi(\boldsymbol\theta')\,g(\boldsymbol\theta\mid\boldsymbol\theta')\big\},
\end{aligned}
$$

它关于 $\boldsymbol\theta$ 与 $\boldsymbol\theta'$ 明显对称。由于 $\pi$ 的归一化常数在 $\alpha$ 内部相消，我们可以用 $\widetilde p$ 替代 $\pi$。$\blacksquare$

关键的代数步骤是把 $\pi g$ 拉进最小值内部，这让对称性一目了然。在连续状态空间上，被拒绝移动的点质量需要稍加小心（练习 :exref:`ex_mdl-bayesian-computation-mh-acceptance`）。

仅有平稳性并不能保证链从任意起点收敛到 $\pi$。链还必须能够到达每个后验质量为正的区域，并且不能在区域之间确定性地循环。在这两个温和条件下，链在任何区域停留的长期时间比例收敛到该区域的后验概率。

实现 Metropolis 只需寥寥几行。下面我们用拉普拉斯协方差的 Cholesky 因子 $\mathbf L\mathbf L^\top=\mathbf H^{-1}$ 来塑造高斯提议。

```{.python .input #bayesian-computation-metropolis}
def metropolis(log_target, start, proposal_chol, n_steps):
    current = np.array(start, dtype=float)
    current_logp = log_target(current)
    states, accepted = np.empty((n_steps, len(current))), 0
    for t in range(n_steps):
        proposal = current + proposal_chol @ rng.standard_normal(len(current))
        proposal_logp = log_target(proposal)
        if np.log(rng.random()) < proposal_logp - current_logp:   # accept
            current, current_logp = proposal, proposal_logp
            accepted += 1
        states[t] = current            # a rejection repeats the state
    return states, accepted / n_steps
```

我们从比拉普拉斯高斯宽两倍的过度分散起点 $\boldsymbol\theta_{\mathrm{MAP}}+2\mathbf L\boldsymbol\epsilon$ 出发，启动四条各 12,000 步的独立链，提议步长为 $1.1\,\mathbf L\boldsymbol\epsilon$。由于早期状态仍记得每条链的起点，我们在计算平均之前丢弃每条链的前 2,000 次迭代，即*预热*期。

```{.python .input #mdl-bayesian-computation-detailed-balance-and-stationarity-1}
def run_chains(scale, n_chains=4, n_steps=12000, warmup=2000):
    L = np.linalg.cholesky(laplace_cov)
    chains, rates = [], []
    for _ in range(n_chains):
        start = theta_map + 2 * L @ rng.standard_normal(2)  # over-dispersed
        states, rate = metropolis(log_joint, start, scale * L, n_steps)
        chains.append(states[warmup:])
        rates.append(rate)
    return np.array(chains), np.array(rates)

chains, rates = run_chains(1.1)
print('acceptance rates:', rates.round(3))
```

每条链都有大约一半的提议被接受。记住，决定平稳分布的是 Metropolis 接受规则而非高斯提议，所以形状不当的提议只会拖慢链，而不会引入偏差。

### 马尔可夫链混合的诊断
:label:`subsec_mdl-bayes-mcmc-diagnostics`

与独立样本不同，马尔可夫链中连续的状态是相关的，而且每条链都从我们初始化它的地方开始。在信任任何由链计算出的平均之前，我们先问三个诊断问题，并用具体的度量回答每一个。

*各条链是否已经忘记起点并收敛到同一分布？* 直观上，每条链的轨迹图会暴露停滞或漂移，而 $\widehat R$ 量化链间的不一致。给定多条各含 $N$ 个状态的链，令 $W$ 表示链内方差的平均，$B$ 表示链均值的方差的 $N$ 倍。则

$$
\widehat R^2=\frac{\frac{N-1}{N}W+\frac1NB}{W}.
$$
:eqlabel:`eq_mdl-bayes-split-rhat`

分子估计总的后验方差，在链仍彼此分离时倾向于高估它，而 $W$ 在每条链只探索了后验的一部分时会低估它。于是 $\widehat R$ 比较两个方差估计，并随着链混合到一起而趋近 $1$。在实践中，我们先计算**拆分 $\widehat R$**，即把每条链一分为二，这样即使只有一条漂移的链也会被登记为两条不一致的链。输出可信的前提是它保持在距 $1$ 不超过 $0.01$ 的范围内，但仅有这一点永远不够：所有都错过同一个遥远众数的链会愉快地彼此吻合。

*这些相关的状态实际上值多少个独立样本？* 令 $\rho_k$ 表示相隔 $k$ 步的状态之间的自相关。积分自相关时间 $\kappa=1+2\sum_{k\ge1}\rho_k$ 度量的是多少步链才携带与一个独立样本相同的信息。因此，$c$ 条各含 $N$ 个状态的链给出的有效样本量为 $N_{\mathrm{eff}}=cN/\kappa$，其含义与符号与重要性采样中一致。

序列相关最简单的模型是一阶自回归过程 AR(1)，由 $x_t=\phi x_{t-1}+\varepsilon_t$ 给出，其中噪声 $\varepsilon_t$ 独立且 $|\phi|<1$：每一步链保留其前一个取值的比例 $\phi$。它的滞后 $k$ 自相关为 $\rho_k=\phi^k$，从而

$$
\kappa=1+2\sum_{k\ge1}\phi^k=\frac{1+\phi}{1-\phi}.
$$

在 $\phi=0.9$ 时，$\kappa=19$，意味着 10,000 个状态只值约 530 个独立样本；在 $\phi=0.99$ 时，$\kappa=199$，只剩勉强 50 个独立样本。

由于在很大的滞后处，估计出的自相关被噪声主导，我们的实现把它们按连续成对 $\rho_{2k}+\rho_{2k+1}$ 分组，并在第一对为负处截断求和。生产级推断软件包会进一步改进这两个诊断，使用秩归一化的 $\widehat R$ 以及分别针对分布主体与尾部的有效样本量。

*我们估计的后验均值有多准？* 由马尔可夫链中心极限定理，估计后验均值的**蒙特卡洛标准误**（MCSE）是后验标准差除以 $\sqrt{N_{\mathrm{eff}}}$。

```{.python .input #bayesian-computation-mcmc-diagnostics}
def split_rhat(chains):
    """Split R-hat per coordinate; chains has shape (c, N, d)."""
    half = chains.shape[1] // 2
    halves = np.concatenate([chains[:, :half], chains[:, half:2 * half]])
    W = halves.var(axis=1, ddof=1).mean(axis=0)
    B = half * halves.mean(axis=1).var(axis=0, ddof=1)
    return np.sqrt(((half - 1) / half * W + B / half) / W)

def autocorrelation(x):
    """rho_k of one sequence for k = 0, ..., N - 1, by FFT."""
    x = x - x.mean()
    f = np.fft.rfft(x, n=2 * len(x))
    acov = np.fft.irfft(f * np.conj(f))[:len(x)]
    return acov / acov[0]

def chain_ess(chains):
    """c N / kappa per coordinate, summing rho in pairs (Geyer)."""
    c, N, d = chains.shape
    ess = np.empty(d)
    for j in range(d):
        rho = np.mean([autocorrelation(chain[:, j]) for chain in chains],
                      axis=0)
        pairs = rho[:N - 1:2] + rho[1:N:2]        # rho_2k + rho_2k+1
        negative = np.flatnonzero(pairs < 0)
        n_pairs = negative[0] if len(negative) else len(pairs)
        ess[j] = c * N / (-1 + 2 * pairs[:n_pairs].sum())
    return ess
```

让我们检验这些诊断。如果我们的误差条是校准过的，四条链给出的 MCMC 均值应当落在精确网格均值的大约一个 MCSE 之内。我们还检查斜率的实测自相关时间 $\kappa$ 与在滞后 1 自相关 $\rho_1$ 处取值的 AR(1) 公式吻合得有多好。

```{.python .input #mdl-bayesian-computation-diagnostics-for-markov-chain-mixing-1}
flat = chains.reshape(-1, 2)
ess = chain_ess(chains)
mcmc_mean, mcmc_sd = flat.mean(axis=0), flat.std(axis=0, ddof=1)
mcse = mcmc_sd / np.sqrt(ess)
rho1 = np.mean([autocorrelation(chain[:, 1])[1] for chain in chains])
print('split R-hat       :', split_rhat(chains).round(3))
print('ESS               :', ess.round().astype(int), 'of', len(flat))
print('(MCMC - grid)/MCSE:', ((mcmc_mean - post_mean) / mcse).round(1))
print(f'slope: rho_1 {rho1:.2f}, AR(1) kappa {(1 + rho1) / (1 - rho1):.1f},'
      f' measured kappa {len(flat) / ess[1]:.1f}')
```

斜率的预热后前 600 次迭代的轨迹图，为我们的一系列诊断检查画上句号。

```{.python .input #mdl-bayesian-computation-diagnostics-for-markov-chain-mixing-2}
d2l.plot(np.arange(600), [chain[:600, 1] for chain in chains],
         xlabel='iteration', ylabel='slope', figsize=(6, 2.5))
```

诊断看起来干净：拆分 $\widehat R$ 保持在距 $1$ 不超过 $0.01$ 的范围内，四条轨迹图紧密交织。ESS 大约是 40,000 个保留状态的十分之一，给出 $\kappa\approx10$，正好与由滞后 1 自相关 $\rho_1\approx0.8$ 得出的 AR(1) 预测一致。最令人放心的是，MCMC 均值与精确网格均值相差大约一个 MCSE，验证了我们的不确定性估计确实匹配真实的估计误差。

### 提议尺度与混合失败

接受率是从一次 Metropolis 运行中最容易打印出来的数字，但它本身能告诉我们的东西很少。让我们把提议尺度分别设为 $0.05$ 和 $10$（而不是 $1.1$）重新运行四条链。在看数字之前，先停下来猜一猜：两个极端中哪一个产生的有效样本更少？

```{.python .input #mdl-bayesian-computation-proposal-scale-and-mixing-failures}
for scale in [0.05, 10]:
    bad_chains, bad_rates = run_chains(scale)
    print(f'scale {scale:5}: acceptance {bad_rates.mean():.3f}, max R-hat '
          f'{split_rhat(bad_chains).max():.2f}, '
          f'min ESS {chain_ess(bad_chains).min():.0f}')
```

在微小步长下（尺度 $0.05$），大约 97% 的提议被接受，然而 $\widehat R$ 升到远高于 $1.01$，且 40,000 次迭代只产生几十个有效样本，因为每一步几乎不动。在巨大步长下（尺度 $10$），只有约 2% 的提议被接受，链在很长一段里卡在重复状态上，不过它仍能获得几百个有效样本。最优步长轻松地落在这两个极端之间（练习 :exref:`ex_mdl-bayesian-computation-proposal-scale`）。更根本地说，盲目的随机游走只能靠运气上坡，而由 $\log\widetilde p$ 的梯度引导的提议则从设计上就会向上漂移。这样的梯度引导移动来自 Langevin 动力学（:numref:`sec_mdl-langevin-sampling`），其经 Metropolis 调整的版本在练习 :exref:`ex_mdl-bayesian-computation-mala` 中展开。

## 变分推断
:label:`sec_mdl-bayes-approximations`

采样方法每次都要重新估计每个后验期望，并且始终带有蒙特卡洛噪声。*变分推断*走了一条根本不同的路线，把积分转化为优化。我们选择一个由变分参数 $\psi$ 索引的可处理分布族 $q_\psi$，优化 $\psi$ 使 $q_\psi$ 尽可能接近后验，然后在 $q_\psi$ 下通过闭式或快速的独立采样计算期望。

### 证据下界

要优化 $q_\psi$，我们需要一个衡量与后验接近程度的目标，且不要求未知的归一化常数 $p(\mathcal D)$。幸运的是，我们已经在 :numref:`sec_mdl-latent-em-elbo` 中推导出这样一个目标：潜变量上的近似分布 $q$ 给出了对数证据的一个下界，其差距是一个 KL 散度。把参数向量 $\boldsymbol\theta$ 视为潜变量、把数据集 $\mathcal D$ 视为观测，就得到完全相同的恒等式：

$$
\log p(\mathcal D)
=\underbrace{\mathbb{E}_{q_\psi}\big[\log p(\mathcal D,\boldsymbol\theta)
-\log q_\psi(\boldsymbol\theta)\big]}_{\mathcal L(\psi)}
+D_{\textrm{KL}}\big(q_\psi\,\|\,p(\cdot\mid\mathcal D)\big).
$$
:eqlabel:`eq_mdl-bayes-elbo-gap`

由于 KL 散度总是非负的，$\mathcal L(\psi)$ 就是 $q_\psi$ 的**证据下界**（ELBO），

$$
\mathcal L(\psi)
=\mathbb{E}_{q_\psi}
 [\log p(\mathcal D,\boldsymbol\theta)-\log q_\psi(\boldsymbol\theta)]
\le\log p(\mathcal D).
$$
:eqlabel:`eq_mdl-bayes-vi-elbo`

由于 :eqref:`eq_mdl-bayes-elbo-gap` 右端的两个项之和为固定常数 $\log p(\mathcal D)$，$\mathcal L(\psi)$ 每增加一个单位，$D_{\textrm{KL}}(q_\psi\,\|\,p(\cdot\mid\mathcal D))$ 就恰好减少一个单位。因此，在 $\psi$ 上最大化 ELBO 等价于最小化 KL 散度，未知的证据作为可加常数被消掉。期望内部的每一项都可以逐点计算，而期望本身可以很容易地用来自 $q_\psi$ 的样本估计。

### KL 散度的方向

注意 :eqref:`eq_mdl-bayes-elbo-gap` 中参数的顺序：变分推断最小化的是 $D_{\textrm{KL}}(q\|p)=\int q\log(q/p)$，即*反向* KL 散度，$q$ 位于第一个位置。由于它的被积函数在 $q>0$ 而 $p\approx0$ 的地方爆炸，反向 KL 会严厉惩罚 $q$ 在后验没有质量的地方放置质量。结果，$q$ 会从低密度区域收缩开，倾向于锁定到单个众数上：反向 KL 是*寻求众数*的。相比之下，*正向*散度 $D_{\textrm{KL}}(p\|q)=\int p\log(p/q)$ 惩罚 $p>0$ 而 $q\approx0$ 的区域，迫使 $q$ 伸展到后验的全部质量之上：正向 KL 是*覆盖质量*的。对于高斯族，最小化正向 KL 就是简单地匹配后验的精确均值与协方差，但计算它需要在难以处理的后验 $p$ 下求期望，而反向 KL 只需要在 $q$ 下求期望。:numref:`fig_mdl-prob-bayes-kl-modes` 在一个双峰目标上对比了这两种行为。

![KL 散度的方向决定了一个过度简单的近似如何失败。在一个双峰目标上，变分推断找到的反向 KL 高斯锁定到单个众数并低估不确定性，而正向 KL 高斯覆盖两个峰，并把它的峰值放在两者之间的低密度山谷里。](../img/mdl-prob-bayes-kl-modes.svg)
:label:`fig_mdl-prob-bayes-kl-modes`

### 平均场高斯拟合

最简单的变分族是*平均场*高斯 $q=\mathcal N(\mathbf m,\operatorname{diag}(\mathbf s^2))$，它把参数建模为相互独立。为了计算 ELBO 关于 $\mathbf m$ 与 $\log\mathbf s$ 的梯度，我们把一个样本重参数化为 $\boldsymbol\theta=\mathbf m+\mathbf s\odot\boldsymbol\epsilon$，其中 $\boldsymbol\epsilon\sim\mathcal N(\mathbf 0,\mathbf I)$。由于噪声分布不依赖变分参数，我们可以把梯度移到期望内部（:numref:`subsec_mdl-stochastic-gradient-estimators`）。熵 $-\mathbb{E}_q[\log q]$ 等于 $\sum_j\log s_j$ 加上一个可加常数，从而给出无偏梯度公式

$$
\nabla_{\mathbf m}\mathcal L
=\mathbb{E}[\nabla_{\boldsymbol\theta}\log p(\mathcal D,\boldsymbol\theta)],
\qquad
\nabla_{\log\mathbf s}\mathcal L
=\mathbb{E}[\nabla_{\boldsymbol\theta}\log p(\mathcal D,\boldsymbol\theta)
 \odot\mathbf s\odot\boldsymbol\epsilon]+\mathbf1,
$$
:eqlabel:`eq_mdl-bayes-vi-gradients`

其中 $\mathbf 1$ 来自对熵 $\sum_j\log s_j$ 关于 $\log\mathbf s$ 求导。第一个梯度在平均意义上把均值往坡上推；第二个梯度扩张 $q$，直到熵向外推与后验向下的曲率相平衡。在把优化器用到我们的逻辑后验上之前，我们可以通过精确求解高斯目标的情形来预测会发生什么。

**命题。** 对于精度矩阵为 $\boldsymbol\Lambda$ 的高斯目标 $p=\mathcal N(\boldsymbol\mu,\boldsymbol\Lambda^{-1})$，最小化 $D_{\textrm{KL}}(q\|p)$ 的平均场高斯的均值为 $\boldsymbol\mu$，方差为 $s_j^2=1/\Lambda_{jj}$，即目标的*条件*方差。在相关系数为 $\rho$ 的二维情形下，每个 $s_j$ 是真实边际标准差的 $\sqrt{1-\rho^2}$ 倍。

**证明。** 略去与 $q$ 无关的常数，$D_{\textrm{KL}}(q\|p)=-\sum_j\log s_j+\tfrac12\mathbb{E}_q[(\boldsymbol\theta-\boldsymbol\mu)^\top\boldsymbol\Lambda(\boldsymbol\theta-\boldsymbol\mu)]$。由于在 $q$ 下各坐标相互独立，均值为 $m_j$、方差为 $s_j^2$，涨落中的所有交叉项在期望中消失，剩下 $\sum_j\Lambda_{jj}s_j^2+(\mathbf m-\boldsymbol\mu)^\top\boldsymbol\Lambda(\mathbf m-\boldsymbol\mu)$。由于 $\boldsymbol\Lambda$ 正定，关于 $\mathbf m$ 的二次型在 $\mathbf m=\boldsymbol\mu$ 处最小。令关于 $s_j$ 的导数为零，$-1/s_j+\Lambda_{jj}s_j=0$，得到 $s_j^2=1/\Lambda_{jj}$。对于 $d=2$，对 $2\times2$ 协方差矩阵求逆得到 $1/\Lambda_{jj}=\sigma_j^2(1-\rho^2)$，其中 $\sigma_j$ 是边际标准差。$\blacksquare$

对角高斯无法旋转其轴来对齐一个相关的后验，而且在反向 KL 下，它一旦溢出到低密度角落就要付出高昂惩罚。因此它收缩到穿过后验的条件切片的宽度，而非完整的边际宽度（:numref:`fig_mdl-prob-bayes-mean-field`）。注意这种收缩是因子化族与反向 KL 相结合的特有结果：用完全相同的 ELBO 目标把一个全协方差高斯拟合到高斯目标上，可以无误差地恢复它。在我们的逻辑回归例子中，$\rho=-0.86$，因此该命题预测平均场标准差大约为真实边际标准差的 $\sqrt{1-0.86^2}=0.51$ 倍，约窄一半。

![对角高斯拟合到一个相关的后验高斯，其标准差为 $(1,0.5)$、相关系数为 $\rho=-0.85$，图中显示为 2 倍标准差椭圆。由于因子化族无法倾斜，反向 KL（橙色）收缩到条件宽度，即边际标准差的 $\sqrt{1-\rho^2}\approx0.53$ 倍，而正向 KL（绿色）在溢出到低密度区域的同时保持了边际宽度。](../img/mdl-prob-bayes-mean-field.svg)
:label:`fig_mdl-prob-bayes-mean-field`

让我们用数值来检验这个预测。我们从拉普拉斯近似处初始化，使用 :eqref:`eq_mdl-bayes-vi-gradients` 运行 3,000 次随机梯度上升迭代，每步 256 个重参数化样本，学习率按 $1/\sqrt t$ 衰减。对最后 1,000 次迭代取平均可以抹平优化噪声，让我们能用网格相关系数 $\rho$ 直接把拟合出的标准差与命题的预测相比较。

```{.python .input #bayesian-computation-variational}
m_vi, log_s_vi = theta_map.copy(), np.log(laplace_sd)
m_avg, log_s_avg = np.zeros(2), np.zeros(2)
n_steps, n_avg = 3000, 1000
for t in range(1, n_steps + 1):
    eps = rng.standard_normal((256, 2))
    s_vi = np.exp(log_s_vi)
    g = grad_log_joint(m_vi + s_vi * eps)        # at theta = m + s * eps
    lr = 0.05 / np.sqrt(t)
    m_vi += lr * g.mean(axis=0)
    log_s_vi += lr * ((g * eps * s_vi).mean(axis=0) + 1)
    if t > n_steps - n_avg:                      # average the last iterates
        m_avg += m_vi / n_avg
        log_s_avg += log_s_vi / n_avg
s_avg = np.exp(log_s_avg)
print('             mean             sd')
print('grid      ', post_mean.round(3), post_sd.round(3))
print('Laplace   ', theta_map.round(3), laplace_sd.round(3))
print('mean-field', m_avg.round(3), s_avg.round(3))
print('predicted sd, grid sd * sqrt(1 - rho^2):',
      (post_sd * np.sqrt(1 - post_rho**2)).round(3))
```

平均场均值落在网格均值的大约十分之一个后验标准差之内，而其标准差收缩到真实宽度的大约一半，与我们的解析预测（$0.54$ 和 $0.25$）吻合到 $2\%$ 以内。优化器已干净地收敛，所以剩余的差异完全来自受限的变分族。更丰富的族——如全协方差高斯、混合分布或归一化流——能以更高的计算代价弥补这一差距。请记住，收敛的 ELBO 只确认优化*在所选族内*已经完成；它本身从不证明该族真的拟合了后验。

## 各方法的比较
:label:`sec_mdl-bayes-decision-map`

现在我们对同一个后验有了四种不同的近似。一张图把它们并排放在斜率 $\theta_1$ 的边际密度上：精确网格曲线、拉普拉斯与平均场高斯，以及 Metropolis 样本的直方图。

```{.python .input #bayesian-computation-comparison-plot}
def gauss_pdf(t, mean, sd):
    return np.exp(-0.5 * ((t - mean) / sd)**2) / (sd * np.sqrt(2 * np.pi))

b1 = grid_axes[1]
exact = grid_weight.reshape(m, m).sum(axis=0) / (b1[1] - b1[0])
hist, edges = np.histogram(flat[:, 1], bins=60, density=True)
d2l.plot([b1, b1, b1, (edges[:-1] + edges[1:]) / 2],
         [exact, gauss_pdf(b1, theta_map[1], laplace_sd[1]),
          gauss_pdf(b1, m_avg[1], s_avg[1]), hist],
         xlabel='slope', ylabel='density', figsize=(5, 3),
         xlim=(post_mean[1] - 4 * post_sd[1], post_mean[1] + 4 * post_sd[1]),
         legend=['grid (exact)', 'Laplace', 'mean-field', 'Metropolis'])
```

Metropolis 直方图忠实地追随着精确后验，包括它的偏斜。拉普拉斯曲线以众数为中心，位于真实均值左侧，且略窄。平均场高斯的宽度大约是精确边际的一半，并且依构造它报告的相关性为零，而真实值为 $\rho=-0.86$。

| 方法 | 表示 | 主要诊断 | 典型失效 |
|----|----|----|----|
| 网格 | 格点上的加权点 | 网格边缘处的质量 | 在 $d$ 维下代价为 $m^d$ |
| 拉普拉斯 | 众数处的一个高斯 | 与样本比较 | 偏斜、尾部、边界、其他众数 |
| 拒绝采样 | 独立精确样本 | 接受率 | 接受率按 $n^{-d/2}$ 下降；需要界 $M$ |
| 重要性采样 | 独立加权样本 | 权重 ESS、最大权重、重复运行 | 轻尾或位置不当的提议 |
| MCMC | 相关的后验样本 | 轨迹图、拆分 $\widehat R$、ESS、MCSE | 混合缓慢、未访问的众数 |
| 变分推断 | 族中优化后的成员 | 与样本比较 | 族过窄；因子化 $q$ 过于自信 |

实践中该用哪种方法？只有少数几个参数时，用网格。对于光滑的单峰后验，拉普拉斯近似给出快速的初步答案和强有力的起始提议。当某个期望需要可信的误差条时，转向 MCMC 并配上它的三项诊断。当后验近似必须嵌入一个更大的优化循环时，变分推断大放异彩——前提是你记得因子化族会低估不确定性。由于两种高斯近似都不自带精度检验，只要可行，两者都应借助采样器验证。

关于规模，坦率地说：这四种方法没有一个能干净地扩展到大型神经网络的完整参数后验上。重要性权重随维度增长而崩溃，随机游走 MCMC 每个独立样本需要越来越多的步，完整海森矩阵有 $d^2$ 个元素，而平均场 $q$ 按我们刚推导出的相关因子低估不确定性。更糟的是，神经网络的架构对称性会为隐藏单元的每一种置换和符号翻转复制出每一个后验众数（练习 :exref:`ex_mdl-bayesian-computation-two-modes`）。

对于大型网络，本节开篇问题最广为使用的答案比这四种方法中的任何一个都更简单。我们把同一个网络从不同的随机初始化训练若干次，并对预测概率取平均。这样的*深度集成* :cite:`Lakshminarayanan.Pritzel.Blundell.2017` 是后验预测 :eqref:`eq_mdl-bayes-predictive` 的一种粗略蒙特卡洛估计，其中少数几个独立训练的网络代替后验样本。每次运行会落在不同的众数上，所以平均跨越多个众数，这是单个拉普拉斯或平均场拟合做不到的。在成员彼此不一致的地方——通常远离训练数据——平均后的预测变得不那么自信。然而，成员并不是后验样本，也没有任何东西保证它们应当被等权对待。它们的误差也彼此相关，所以增加成员只在某种程度上有效：在成对相关系数 $\rho$ 下，平均的方差永远不会低于单个成员方差的 $\rho$ 倍（:numref:`sec_mdl-joint-distributions` 中的练习 :exref:`ex_mdl-random-variables-using-textrmvar-x-y`）。

尽管如此，本节的核心思想会在深度学习中凡是分布只知道到归一化常数的地方反复出现。证据下界训练变分自编码器 :cite:`Kingma.Welling.2014`（:numref:`sec_diffusion-latent`），其中编码器网络输出 $q$，它还训练离散扩散模型（:numref:`sec_diffusion-discrete`）。重要性权重与有效样本量让策略梯度方法能够复用过去的轨迹（:numref:`sec_ppo`）。而经梯度引导的提议在去掉接受–拒绝步骤之后，就成为驱动基于分数的生成模型的 Langevin 采样器（:numref:`sec_diffusion-denoising`）。最后，每种采样方法返回的都是有限多个样本上的经验平均；下一节要问的是，当样本独立时，这类有限样本平均在其期望周围集中得有多紧。

## 小结

把模型训练到单个参数向量，等于把这个点估计当作已被确知。在远离训练数据处，看似合理的参数向量可能相差几个数量级，而在后验预测中对它们取平均，可以把罕见事件的概率移动数倍。计算这个平均需要针对一个只知道到归一化常数的后验做积分。本节的四种方法都通过只使用常数相消的比值或差值来绕开这个未知常数：众数处的局部曲率（拉普拉斯）、密度比 $\widetilde p/q$（拒绝采样与重要性采样）、接受比 $\widetilde p(\boldsymbol\theta')/\widetilde p(\boldsymbol\theta)$（Metropolis–Hastings），以及一个与反向 KL 散度相差常数的优化目标（变分推断）。采样器自带诊断（重要性采样的权重 ESS，以及 MCMC 的拆分 $\widehat R$、自相关时间 $\kappa$ 和 MCSE），而高斯近似必须对照样本检验。尽管对于大型神经网络，完整的贝叶斯推断仍难以处理，但只要我们处理未归一化的分布，证据下界、重要性权重和 Langevin 动力学就会在全书各处回归。

## 习题

1. **Metropolis–Hastings 接受概率。** 接受概率
   :eqref:`eq_mdl-bayes-mh` 把任意提议变成一条以该后验为目标的链。
    1. 在连续状态空间上，转移核有一部分密度
       $g(\boldsymbol\theta'\mid\boldsymbol\theta)\alpha(\boldsymbol\theta,\boldsymbol\theta')$
       以及位于当前状态 $\boldsymbol\theta$ 处、质量为
       $r(\boldsymbol\theta)=1-\int g(\boldsymbol\theta'\mid\boldsymbol\theta)\alpha(\boldsymbol\theta,\boldsymbol\theta')\,d\boldsymbol\theta'$
       的原子，即被拒绝的概率。证明后验是平稳的，并把该原子计入。*提示：*
       一步之后，该原子对 $\boldsymbol\theta'$ 处密度的贡献为
       $\pi(\boldsymbol\theta')r(\boldsymbol\theta')$。
    1. 独立采样器不管当前状态如何都提议 $\boldsymbol\theta'\sim q$。
       证明其接受概率为 $\min(1,w(\boldsymbol\theta')/w(\boldsymbol\theta))$，其中 $w$ 是
       :eqref:`eq_mdl-bayes-importance` 中的重要性权重。当链到达一个权重远大于
       典型提议权重的状态后，它会怎样？
    1. Barker 规则以概率
       $\widetilde p(\boldsymbol\theta')/(\widetilde
       p(\boldsymbol\theta)+\widetilde p(\boldsymbol\theta'))$ 接受对称提议。证明它
       满足细致平衡。写出正文中两状态链的转移矩阵，并证明 Metropolis 链从两个
       状态出发都移动得更频繁。对于两状态链，状态任意函数的自相关为
       $\rho_k=\lambda^k$，其中 $\lambda$ 是转移矩阵的第二个特征值。对两种规则
       分别计算 $\lambda$ 和 $\kappa=(1+\lambda)/(1-\lambda)$。在步数相同时，哪一种
       的蒙特卡洛误差更小？*提示：* Barker 的对角线外元素为 $3/4$ 和 $1/4$，
       而 Metropolis 为 $1$ 和 $1/3$。
   :exlabel:`ex_mdl-bayesian-computation-mh-acceptance`

1. [code] **提议尺度。** 函数 `run_chains` 把 `laplace_cov` 的
   Cholesky 因子乘以一个尺度，正文中为 $1.1$。
    1. 在 $\{0.05,0.2,0.5,1.1,1.7,2.4,3,10\}$ 上扫描该尺度，保持每条链
       12,000 步及预热。对每个取值，记录接受率、拆分 $\widehat R$，以及
       `chain_ess` 的最小 ESS 除以四条链的 $48{,}000$ 次对数联合密度计算
       所得的商。把每次计算的 ESS 对接受率作图。在接受率的哪个范围内，
       每次计算的 ESS 保持在其最大值的两倍以内？
    1. 对于 $d$ 维标准高斯目标和提议
       $\mathcal N(\boldsymbol\theta,(\ell^2/d)\mathbf I)$，
       :citet:`Roberts.Gelman.Gilks.1997` 证明当 $d\to\infty$ 时效率在
       $\ell\approx2.38$ 处最大，此时接受率约为 $0.234$。逻辑后验接近其
       拉普拉斯近似，因此 Cholesky 因子使它大致标准化。这个结果对 $d=2$
       建议什么尺度？你的扫描中的最佳尺度及其接受率与之相比如何？
    1. 正文中的哪些诊断能标出尺度为 $0.05$ 的那次运行？接受率是其中之一吗？
       那次运行的后验均值距网格均值多远（以其自身 MCSE 为单位）？
   :exlabel:`ex_mdl-bayesian-computation-proposal-scale`

1. **拉普拉斯近似与参数化。** 一枚硬币出现 9 次正面、4 次反面。在
   均匀先验下，其正面概率 $\theta$ 的后验为
   $\mathrm{Beta}(10,5)$，均值为 $2/3$，标准差为 $0.118$，中央 $95\%$
   区间为 $[0.419,0.872]$。
    1. 参数 $\theta$ 中的拉普拉斯近似 :eqref:`eq_mdl-bayes-laplace`
       均值为 $9/13$，标准差为 $0.128$，如正文所算。给出它的中央 $95\%$
       区间，以及它放在 $[0,1]$ 之外的概率。
    1. 在对数几率 $\eta=\log(\theta/(1-\theta))$ 中，后验密度正比于
       $\operatorname{sigmoid}(\eta)^{10}(1-\operatorname{sigmoid}(\eta))^5$，
       因为雅可比 $d\theta/d\eta=\theta(1-\theta)$ 给每一侧各加了一个计数。
       证明其众数为 $\eta=\log2$，计算该处对数密度的曲率，并把拉普拉斯
       近似的中央 $95\%$ 区间映射回 $\theta$。
    1. 两种近似中哪一个更接近精确后验？为什么拉普拉斯近似依赖于
       参数化，而诸如 $\theta>1/2$ 这样的事件的精确后验概率却不依赖？
   :exlabel:`ex_mdl-bayesian-computation-laplace-parameterization`

1. [code] **缓和后的预测。** ● 在拉普拉斯近似
   :eqref:`eq_mdl-bayes-laplace` 下，带有
   $\mathbf z_\star=(1,x_\star)^\top$ 的测试输入处，logit
   $a=\mathbf z_\star^\top\boldsymbol\theta$ 服从均值为
   $\mu_a=\mathbf z_\star^\top\boldsymbol\theta_{\mathrm{MAP}}$、方差为
   $s_a^2=\mathbf z_\star^\top\mathbf H^{-1}\mathbf z_\star$ 的高斯分布。probit
   近似 $\operatorname{sigmoid}(a)\approx\Phi(\lambda a)$（其中
   $\lambda^2=\pi/8$，$\Phi$ 是标准正态 c.d.f.）把预测积分
   :eqref:`eq_mdl-bayes-predictive` 变成闭式
   :cite:`MacKay.1992`。
    1. 证明当 $a\sim\mathcal N(\mu_a,s_a^2)$ 时
        $\mathbb{E}[\Phi(\lambda a)]=\Phi\bigl(\lambda\mu_a/\sqrt{1+\lambda^2s_a^2}\bigr)$。
        *提示：* 把 $\Phi(\lambda a)$ 写成 $P(U\le\lambda a)$，其中 $U$ 是独立的
        标准正态变量。由此得出，缓和后的预测
        $\operatorname{sigmoid}\bigl(\mu_a/\sqrt{1+\pi s_a^2/8}\bigr)$ 位于
        $\operatorname{sigmoid}(\mu_a)$ 与 $1/2$ 之间。
    1. 由 `theta_map` 和 `laplace_cov` 计算 $x_\star\in\{-3,2,7\}$ 处的
       缓和预测，并把它们与你的运行打印出的代入式预测和后验预测值相比较。
    1. 在相同输入处计算三个量：代入式
        $\operatorname{sigmoid}(\mathbf z_\star^\top\boldsymbol\theta_{\mathrm{MAP}})$、
        后验均值处的预测
        $\operatorname{sigmoid}(\mathbf z_\star^\top\mathbb{E}[\boldsymbol\theta\mid\mathcal D])$，
        以及后验预测
        $\mathbb{E}[\operatorname{sigmoid}(\mathbf z_\star^\top\boldsymbol\theta)\mid\mathcal D]$。
        两步之中——从众数到均值、从均值到平均——哪一步把预测推离 $1/2$，
        哪一步把它推向该值？为什么两步在 $x_\star=2$ 处都很小，而在
        $x_\star=-3$ 或 $x_\star=7$ 处却不小？
        这对用拉普拉斯近似来缓和过度自信的预测意味着什么？
   :exlabel:`ex_mdl-bayesian-computation-moderated-predictions`

1. [code] **预测权重 ESS。** ● 由正文的命题，当样本数 $N$ 增大时
   $N_{\mathrm{eff}}/N$ 趋近 $(\mathbb{E}_q[w])^2/\mathbb{E}_q[w^2]$。
    1. 设一维归一化目标为 $\mathcal N(\mu,s_p^2)$、提议为
       $\mathcal N(\nu,s_q^2)$，并令 $r=s_q/s_p$。证明当 $s_q^2>s_p^2/2$ 时

       $$\frac{\mathbb{E}_q[w^2]}{(\mathbb{E}_q[w])^2}=\frac{r^2}{\sqrt{2r^2-1}}\exp\!\left(\frac{(\mu-\nu)^2}{2s_q^2-s_p^2}\right),$$

       且当 $s_q^2\le s_p^2/2$ 时该比值为无穷。当 $\mu=\nu$ 时，哪个 $r$
       使该比值最小？
    1. 用网格均值与标准差把后验近似为相互独立的高斯（忽略相关性），
       使该比值按坐标因子化。预测 20,000 个先验提议样本的 ESS，并与
       打印值比较。对 $\tau=0.5$ 和 $\tau=10$ 的先验提议重复此过程：在
       模型单元中设 `prior_var` $=\tau^2$，重新运行到重要性采样单元为止的
       各单元，比较预测与测量。公式中的哪个因子使窄先验成为糟糕的提议，
       哪个因子使宽先验成为糟糕的提议？
    1. 在同样的近似下，提议 $\mathcal N(\boldsymbol\theta_{\mathrm{MAP}},0.3\,\mathbf I)$
       对你的运行中哪些坐标具有无穷的权重方差？用 5,000 个样本运行十次，
       记录 ESS、最大归一化权重和估计的后验均值。为什么一次估计看起来
       合理的运行并不能表明提议是充分的？
    1. 从先验出发的拒绝采样以概率
       $L(\boldsymbol\theta)/\max L$ 保留一个样本，其中 $L$ 是似然，$\max L$
       是它在极大似然估计处的取值（对可分数据，其上确界为 1）。在你的数据
       上以及点数十倍的数据上测量接受率。从后验体积的角度解释其随 $n$ 的
       衰减，并把该比率与同一先验上重要性采样的 ESS 比例相比较。
   :exlabel:`ex_mdl-bayesian-computation-weight-ess`

1. [code] **估计证据。** ● 设 $q$ 是归一化提议，
   令 $w=p(\mathcal D,\boldsymbol\theta)/q(\boldsymbol\theta)$，并对独立样本
   $\boldsymbol\theta_s\sim q$ 令
   $\hat Z_N=\frac1N\sum_{s=1}^Nw(\boldsymbol\theta_s)$。
    1. 证明 $\hat Z_N$ 是 $p(\mathcal D)$ 的无偏估计，且
       $\mathbb{E}[\log\hat Z_N]\le\log p(\mathcal D)$。证明
       $\mathbb{E}[\log\hat Z_1]$ 是 $q$ 的 ELBO :eqref:`eq_mdl-bayes-vi-elbo`，
       且 $\mathbb{E}[\log\hat Z_N]$ 不随 $N$ 减小
       :cite:`Burda.Grosse.Salakhutdinov.2016`。
    1. 函数 `log_joint` 略去了二维先验的归一化常数
       $-\log(2\pi\tau^2)$。补上它，并用三种方式计算 $\log p(\mathcal D)$：
       把密度在网格上求和再乘以一个网格单元的面积；用 5,000 个拉普拉斯
       提议样本的 $\hat Z_N$；以及拉普拉斯证据
       $\log\widetilde p(\boldsymbol\theta_{\mathrm{MAP}})+\log2\pi-\tfrac12\log\det\mathbf H$。
       拉普拉斯对 $p(\mathcal D)$ 的估计偏低几个百分点，在
       $\log p(\mathcal D)$ 上约低 $0.04$。后验的哪个特征——在网格单元中
       可见——解释了该符号？
    1. 用各自 $10^5$ 个样本估计拉普拉斯近似与平均场拟合的 ELBO，并报告
       每个估计的 MCSE。由 :eqref:`eq_mdl-bayes-elbo-gap`，
       $\log p(\mathcal D)$ 与 $q$ 的 ELBO 之间的差距是
       $D_{\textrm{KL}}(q\|p(\cdot\mid\mathcal D))$。按这个散度比较两个
       高斯。
   :exlabel:`ex_mdl-bayesian-computation-evidence`

1. [code] **一个有两个众数的后验。** ● 五十个观测按
   $y_i\sim\mathcal N(\theta^2,1)$ 抽取，真值为 $\theta=1$，且
   $\theta$ 的先验为 $\mathcal N(0,4)$。似然只通过 $\theta^2$ 依赖
   $\theta$，正如神经网络的损失在某个 $\tanh$ 隐藏单元的输入权重、偏置和
   输出权重一起变号时并不改变。因此后验在 $\theta\mapsto-\theta$ 下
   是对称的。
    1. 在一维网格上计算后验。报告
       $\mathbb{E}[\theta\mid\mathcal D]$、
       $\mathbb{E}[\theta^2\mid\mathcal D]$，以及 $\theta=0$ 处后验密度
       与某个众数处取值之比。
    1. 证明最小化正向散度 $D_{\textrm{KL}}(p\|q)$ 的高斯匹配 $p$ 的均值
       与方差。对于当前后验，这个高斯把它的众数放在哪里，该点在 $p$ 下
       有多合理？
    1. 拟合三种局部近似：正众数处的拉普拉斯近似；从 $m=0.5$ 出发运行
       变分单元的 ELBO 上升所拟合的一维高斯；以及四条提议标准差为 $0.2$、
       起点为 $\theta\in\{0.5,1,1.5,2\}$ 的 Metropolis 链。然后从
       $\theta\in\{-2,-0.5,0.5,2\}$ 重新运行链。哪些方法只报告一个众数？
       对每次运行，它的哪些诊断（链的拆分 $\widehat R$ 与 ESS，变分拟合
       的 ELBO）暴露了问题？
    1. 单众数近似仍能正确估计哪些后验期望？一个有 $h$ 个隐藏 $\tanh$
       单元的网络，对每个单元都有此问题的符号翻转，此外还有其隐藏单元的
       $h!$ 种置换（练习
       :exref:`ex_mdl-maximum-likelihood-relu-symmetries`）。在各向同性
       高斯先验下，它的后验有多少个等价的众数副本？这对用本节任一方法
       近似神经网络的后验意味着什么？
   :exlabel:`ex_mdl-bayesian-computation-two-modes`

1. [code] **逻辑后验的尾部。** ●● 重要性采样的中心极限定理需要权重
   的第二矩有限。重要性采样单元的拉普拉斯提议通常能达到很高的 ESS。
   全文中，$\tau^2=$ `prior_var` $=4$ 是后验
   :eqref:`eq_mdl-bayes-logistic-posterior` 中的先验方差。
    1. 固定单位向量 $\mathbf v$，令 $\boldsymbol\theta=t\mathbf v$。
       证明当 $t\to\infty$ 时，
       :eqref:`eq_mdl-bayes-logistic-posterior` 中的对数似然等于
       $-c(\mathbf v)t+O(1)$，其中 $c(\mathbf v)$ 是对满足 $y_i=1$ 且
       $\mathbf z_i^\top\mathbf v<0$，或满足 $y_i=0$ 且
       $\mathbf z_i^\top\mathbf v>0$ 的观测求和得到的
       $|\mathbf z_i^\top\mathbf v|$。对哪些数据集，每个 $\mathbf v$ 都有
       $c(\mathbf v)>0$？
    1. 由此得出：当 $\mathbf S$ 的某个特征值小于 $\tau^2/2$ 时，高斯提议
       $\mathcal N(\mathbf m,\mathbf S)$ 有 $\mathbb{E}_q[w^2]=\infty$；而当
       $\mathbf S$ 的所有特征值都超过 $\tau^2/2$ 时，
       $\mathbb{E}_q[w^2]<\infty$。重要性采样单元的两个提议中，哪一个的
       权重具有有限方差？把这个答案与练习
       :exref:`ex_mdl-bayesian-computation-weight-ess`a 的公式在把后验近似为
       高斯时对拉普拉斯提议给出的结果相比较。
    1. 沿 `laplace_cov` 的每个特征向量、在正反两个方向上，找出到
       $\boldsymbol\theta_{\mathrm{MAP}}$ 的马氏距离超过多少之后
       $\widetilde p^2/q$ 超过其在 $\boldsymbol\theta_{\mathrm{MAP}}$ 处的
       取值。单个拉普拉斯提议样本落到那么远的可能性有多大？把你的答案与
       你的运行打印出的 ESS 相调和。
    1. :citet:`Geweke.1989` 在后验众数处用多元 Student-$t$
       近似构造重要性密度。使用自由度为 $3$、位置为
       $\boldsymbol\theta_{\mathrm{MAP}}$、尺度矩阵为 `laplace_cov` 的
       Student-$t$ 提议，并证明其权重具有有限方差。在 20 次运行上，比较
       它与拉普拉斯提议的 ESS，以及对尾概率
       $P(\theta_1>\bar\theta_1+3s_1\mid\mathcal D)$ 的估计，其中
       $\bar\theta_1$ 和 $s_1$ 是斜率的网格均值与标准差；作为参照值，
       在宽两倍的网格上计算后验。也试试正文中的防御性混合，并解释为什么
       它的权重有界。
   :exlabel:`ex_mdl-bayesian-computation-posterior-tails`

1. [code] **Langevin 提议。** ●● 经 Metropolis 调整的 Langevin 算法提议
   $\boldsymbol\theta'=\boldsymbol\theta+\tfrac{\epsilon^2}{2}\mathbf
   C\nabla\log\widetilde p(\boldsymbol\theta)+\epsilon\,\mathbf
   C^{1/2}\boldsymbol\xi$，其中 $\boldsymbol\xi\sim\mathcal N(\mathbf
   0,\mathbf I)$，$\mathbf C$ 是预条件子；取 $\mathbf C$ 为拉普拉斯
   协方差 $\mathbf H^{-1}$，$\mathbf C^{1/2}$ 为其 Cholesky 因子。
    1. 写出提议密度 $g(\boldsymbol\theta'\mid\boldsymbol\theta)$ 以及接受
       规则 :eqref:`eq_mdl-bayes-mh` 的 Hastings 因子。为什么该提议不是
       对称的？
    1. 用 `grad_log_joint` 实现该采样器，并对
       $\epsilon\in\{0.5,1,1.5\}$ 各运行四条链。报告接受率、拆分
       $\widehat R$，以及每次梯度计算的 ESS，并与随机游走的每次对数联合
       密度计算的 ESS 相比较。
    1. 去掉接受步骤后，链就是未调整的 Langevin 算法。在 $\epsilon=1$ 处
       运行它，把它的均值与标准差同网格相比较。两种误差——离散化的偏差
       与蒙特卡洛误差——中，Metropolis 步骤去除了哪一种？
   :exlabel:`ex_mdl-bayesian-computation-mala`

[Discussions](https://d2l.discourse.group/t/36833)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §36.8]{.kicker}

贝叶斯计算：拉普拉斯、重要性采样、MCMC 与 VI<br>**后验预测 · 拉普拉斯近似 · 重要性采样与 ESS · Metropolis–Hastings · 混合诊断 · 变分推断**
:::
:::

::: {.slide title="为什么点估计在远离训练数据时会失败"}
[Motivation & Core Problem]{.kicker}

::: {.cols .vc}
::: {.col}
- **$n = 20$ 个点（$x_i \in [0, 4]$）上的一维逻辑回归：** 在训练范围内部 $x_\star = 2$ 处，MAP 代入式预测（$0.524$）与后验平均（$0.529$）的差异在 $0.01$ 以内。
- **在数据之外相差几个数量级：** 在 $x_\star = -3$ 处，看似合理的参数向量给出的预测从 $4 \times 10^{-5}$ 到 $0.09$ 不等。
- **罕见事件五倍的移动：** 后验预测平均为 $0.019$——大约是 MAP 代入式预测（$0.0041$）的 **$4.6\times$**，把数据之外的对数几率曲线弯回零的方向。
:::

::: {.col .fig}
@!mdl-bayesian-computation-the-plug-in-and-the-posterior-predictive-2
:::
:::
:::

::: {.slide title="后验预测与未归一化目标"}
[The Integration Problem]{.kicker}

::: {.cols .vc}
::: {.col}
$$p(y_\star \mid \mathbf{x}_\star, \mathcal{D}) = \int p(y_\star \mid \mathbf{x}_\star, \boldsymbol{\theta})\,p(\boldsymbol{\theta} \mid \mathcal{D})\,d\boldsymbol{\theta}$$

- **未归一化联合密度：** 在贝叶斯逻辑回归中，$\widetilde{p}(\boldsymbol{\theta}) = p(\mathcal{D} \mid \boldsymbol{\theta})p(\boldsymbol{\theta})$，其导数 $\nabla \log \widetilde{p}, \mathbf{H}(\boldsymbol{\theta})$ 可在 $O(n)$ 时间内计算。
- **$p(\mathcal{D})$ 如何相消：** 由于证据 $p(\mathcal{D}) = \int \widetilde{p}(\boldsymbol{\theta})\,d\boldsymbol{\theta}$ 难以处理，拉普拉斯、重要性采样、MCMC 与 VI 都只使用 $p(\mathcal{D})$ 被消掉的比值或差值。
:::

::: {.col .fig}
@fig:ch36-prob-predictive-integral
:::
:::
:::

::: {.slide title="对数后验的斜率与曲率"}
[Gradient and Negative Hessian]{.kicker}

对 $\log \widetilde{p}(\boldsymbol{\theta})$ 关于 $\boldsymbol{\theta}$ 求导，得到优化、拉普拉斯与梯度引导采样器所使用的梯度与负海森矩阵：

$$\nabla \log \widetilde{p}(\boldsymbol{\theta}) = \mathbf{Z}^\top(\mathbf{y} - \mathbf{p}) - \tau^{-2}\boldsymbol{\theta}, \qquad \mathbf{H}(\boldsymbol{\theta}) = -\nabla^2 \log \widetilde{p}(\boldsymbol{\theta}) = \mathbf{Z}^\top \operatorname{diag}\bigl(p_i(1-p_i)\bigr)\mathbf{Z} + \tau^{-2}\mathbf{I}$$

- **由残差驱动的梯度：** 每个观测 $i$ 沿 $\mathbf{z}_i$ 方向拉 $\boldsymbol{\theta}$，拉力与其预测误差 $y_i - p_i$ 成正比，而先验把 $\boldsymbol{\theta}$ 径向拉向原点。
- **按不确定性加权的曲率：** 由于 $p_i(1-p_i) \le 1/4$ 在 $p_i = 1/2$ 处取最大，靠近决策边界的样本对 $\mathbf{H}(\boldsymbol{\theta})$ 贡献的曲率最大。
- **严格对数凹：** 先验加上 $\tau^{-2}\mathbf{I}$，把 $\mathbf{H}(\boldsymbol{\theta})$ 的每个特征值提升到至少 $\tau^{-2} > 0$，因此即使在线性可分数据上，后验也具有唯一、有限的全局众数 $\boldsymbol{\theta}_{\mathrm{MAP}}$。
:::

::: {.slide title="拉普拉斯近似：众数处的一个高斯"}
[Method 1: Local Quadratic Fit]{.kicker}

::: {.cols .vc}
::: {.col}
- **在 $\boldsymbol{\theta}_{\mathrm{MAP}}$ 处的二阶泰勒展开：** 由于 $\nabla \log \widetilde{p}(\boldsymbol{\theta}_{\mathrm{MAP}}) = \mathbf{0}$，以 $\mathbf{H} = \mathbf{H}(\boldsymbol{\theta}_{\mathrm{MAP}})$ 在众数附近展开得到：
  $$\log \widetilde{p}(\boldsymbol{\theta}) \approx \log \widetilde{p}(\boldsymbol{\theta}_{\mathrm{MAP}}) - \frac{1}{2}(\boldsymbol{\theta} - \boldsymbol{\theta}_{\mathrm{MAP}})^\top \mathbf{H}(\boldsymbol{\theta} - \boldsymbol{\theta}_{\mathrm{MAP}})$$
- **取指数得到一个高斯：** $p(\boldsymbol{\theta} \mid \mathcal{D}) \approx \mathcal{N}\bigl(\boldsymbol{\theta}_{\mathrm{MAP}},\, \mathbf{H}^{-1}\bigr)$。
- **对偏斜与边界视而不见：** 在 $\mathrm{Gamma}(4,1) \propto \theta^3 e^{-\theta}$（$\theta > 0$）上，拉普拉斯在众数 $\theta = 3$ 处拟合 $\mathcal{N}(3, 3)$，错过了真实均值 $4$，并把 $4.2\%$ 的质量漏到 $\theta = 0$ 以下。
:::

::: {.col .fig}
@fig:mdl-prob-bayes-laplace
:::
:::
:::

::: {.slide title="用牛顿法计算拉普拉斯近似"}
[Mode and Curvature in Code]{.kicker}

从原点出发的十步牛顿迭代 $\boldsymbol{\theta} \leftarrow \boldsymbol{\theta} + \mathbf{H}(\boldsymbol{\theta})^{-1}\nabla \log \widetilde{p}(\boldsymbol{\theta})$ 定位 $\boldsymbol{\theta}_{\mathrm{MAP}}$，一次矩阵求逆 $\mathbf{H}(\boldsymbol{\theta}_{\mathrm{MAP}})^{-1}$ 给出协方差：

@!bayesian-computation-map-predictive

- **向原点的收缩：** 相对于真实的生成参数 $\boldsymbol{\theta}^\star = (-3.0, 1.5)$，先验把拟合出的众数 $\boldsymbol{\theta}_{\mathrm{MAP}} = (-2.14, 1.12)$ 拉向零。
- **强负相关（$\rho = -0.86$）：** 由于所有训练输入 $x_i \in [0, 4]$ 都为正，增大斜率 $\theta_1$ 需要减小截距 $\theta_0$，以使决策边界 $-\theta_0/\theta_1 \approx 2$ 留在数据云内部。
:::

::: {.slide title="精确网格基准：偏斜使均值偏移"}
[Low-Dimensional Ground Truth]{.kicker}

在 $d = 2$ 个参数下，在跨 $\boldsymbol{\theta}_{\mathrm{MAP}} \pm 7$ 个拉普拉斯标准差的 $241 \times 241$ 格点上计算 $\widetilde{p}(\boldsymbol{\theta})$，就得到一个精确的基准：

@!bayesian-computation-grid

- **偏斜使均值与众数分离：** 由于只要远离边界的点都以接近 $0$ 或 $1$ 的概率被分类，更陡的斜率就仍然合理，后验偏向更大的斜率：真实斜率均值（$1.24$）比 MAP 斜率（$1.12$）高 $+0.25$ 个标准差。
- **维数灾难：** 每轴 $m$ 个点的格点需要 $m^d$ 次计算（$2\text{D}$ 下 $241^2 \approx 5.8 \times 10^4$，但 $100\text{D}$ 下 $241^{100} \approx 10^{238}$），使网格积分纯粹成为低维参照。
:::

::: {.slide title="代入式预测与后验预测的外推"}
[Predictive Moderation]{.kicker}

在 $x_\star \in \{-3, 2, 7\}$ 处把 MAP 代入式预测 $\operatorname{sigmoid}(\mathbf{z}_\star^\top \boldsymbol{\theta}_{\mathrm{MAP}})$ 与精确网格后验预测相比较，揭示了参数不确定性如何缓和极端预测：

@!mdl-bayesian-computation-the-plug-in-and-the-posterior-predictive-1

- **为什么不确定性把预测拉向 $1/2$：** 对于负的 logit $a = \mathbf{z}_\star^\top \boldsymbol{\theta} \ll 0$，$\operatorname{sigmoid}(a) \approx e^a$ 严格凸。由 Jensen 不等式，$\mathbb{E}[e^a] > e^{\mathbb{E}[a]}$：斜率更平缓的模型在 $x_\star = -3$ 处给出大得多的概率，并主导后验平均。
:::

::: {.slide title="解释 x = -3 处 1.51 奈特的预测移动"}
[Dissecting the Log-Probability]{.kicker}

::: {.cols .vc}
::: {.col}
- **方差带来的二次提升（$+2.87$ 奈特）：** 高斯 logit $a \sim \mathcal{N}(\mu, s^2)$ 有 $\log \mathbb{E}[e^a] = \mu + s^2/2$，把对数概率从 $-6.06$ 提升到 $-3.19$。
- **三项反向修正（共 $-1.36$ 奈特）：** 从众数到均值的偏斜（$-0.57$）、较短的上侧 logit 尾（$-0.47$），以及 sigmoid 饱和 $\operatorname{sigmoid}(a) < e^a$（$-0.32$），合起来得到净 $+1.51$ 奈特（$4.6\times$）的提升。
:::

::: {.col .fig .big}
@fig:ch36-prob-predictive-shift
:::
:::
:::

::: {.slide title="拒绝采样与维度崩塌"}
[Method 2A: Envelope Acceptance]{.kicker}

给定可处理的提议 $q(\boldsymbol{\theta})$ 以及一个上包络常数 $M$，使得处处有 $M q(\boldsymbol{\theta}) \ge \widetilde{p}(\boldsymbol{\theta})$，**拒绝采样**以概率 $a(\boldsymbol{\theta}) = \frac{\widetilde{p}(\boldsymbol{\theta})}{M q(\boldsymbol{\theta})}$ 接受每个样本 $\boldsymbol{\theta} \sim q$：

@!mdl-bayesian-computation-rejection-sampling

- **无需知道 $p(\mathcal{D})$ 即可精确：** 被接受的样本恰好服从 $\widetilde{p}(\boldsymbol{\theta})/p(\mathcal{D}) = p(\boldsymbol{\theta} \mid \mathcal{D})$，而未知的证据只决定边际接受率 $\int \frac{\widetilde{p}(\boldsymbol{\theta})}{M}\,d\boldsymbol{\theta} = \frac{p(\mathcal{D})}{M}$。
- **随 $d$ 指数崩塌：** 由于后验沿 $d$ 个坐标中的每一个都以 $n^{-1/2}$ 的速率围绕 $\boldsymbol{\theta}^\star$ 收缩，它相对于先验的体积按 $n^{-d/2}$ 缩小（$9\text{H}, 4\text{T}$ 的 $30.5\%$ $\to$ $90\text{H}, 40\text{T}$ 的 $10\%$ $\to$ $900\text{H}, 400\text{T}$ 的 $3\%$）。
:::

::: {.slide title="自归一化重要性采样"}
[Method 2B: Reweighting All Draws]{.kicker}

**重要性采样**不丢弃提议，而是保留每个样本 $\boldsymbol{\theta}_1, \dots, \boldsymbol{\theta}_N \sim q$，并按未归一化比值 $w(\boldsymbol{\theta}) = \frac{\widetilde{p}(\boldsymbol{\theta})}{q(\boldsymbol{\theta})}$ 加权：

$$\mathbb{E}_{p(\cdot \mid \mathcal{D})}\bigl[h(\boldsymbol{\theta})\bigr] = \frac{\int h(\boldsymbol{\theta})\,\frac{\widetilde{p}(\boldsymbol{\theta})}{q(\boldsymbol{\theta})}\,q(\boldsymbol{\theta})\,d\boldsymbol{\theta}}{\int \frac{\widetilde{p}(\boldsymbol{\theta})}{q(\boldsymbol{\theta})}\,q(\boldsymbol{\theta})\,d\boldsymbol{\theta}} = \frac{\mathbb{E}_q\bigl[w(\boldsymbol{\theta})\,h(\boldsymbol{\theta})\bigr]}{\mathbb{E}_q\bigl[w(\boldsymbol{\theta})\bigr]} \approx \sum_{s=1}^N \bar{w}_s\,h(\boldsymbol{\theta}_s)$$

其中 $\bar{w}_s = \frac{w_s}{\sum_{r=1}^N w_r}$ 是自归一化权重（通过 log-sum-exp 稳定计算），而 $\mathbb{E}_q[w] = p(\mathcal{D})$ 在比值中相消：

@!mdl-bayesian-computation-the-effective-sample-size
:::

::: {.slide title="有效样本量与卡方散度"}
[Diagnosing Weight Degeneracy]{.kicker}

::: {.cols .vc}
::: {.col}
- **有效样本量（ESS）：** 当单个样本几乎承载全部权重时，$N$ 个加权样本只值一个样本。ESS 通过归一化权重 $\bar{w}_s$ 量化这一点：
  $$N_{\mathrm{eff}} = \frac{1}{\sum_{s=1}^N \bar{w}_s^2}$$
- **大样本极限：** 当 $N \to \infty$ 时，$\frac{N_{\mathrm{eff}}}{N} \to \frac{(\mathbb{E}_q[w])^2}{\mathbb{E}_q[w^2]} = \frac{1}{1 + \chi^2(p \,\|\, q)} \ge \frac{p(\mathcal{D})}{M}$，总是优于拒绝采样（硬币上 $42.0\%$ 对 $30.5\%$）。
- **未看见质量的危险：** 经验 ESS 衡量的是已观测样本之间的权重不均，而不是 $q$ 是否覆盖了 $p$ 的所有峰。
:::

::: {.col .fig}
@fig:mdl-prob-bayes-importance
:::
:::
:::

::: {.slide title="陷阱：轻尾与无穷的权重方差"}
[Proposal Tails on Logistic Regression]{.kicker}

在我们的逻辑后验上比较宽高斯先验（$N = 20{,}000$）与瞄准目标的拉普拉斯高斯（$N = 5{,}000$），揭示了一个关键的尾部危险：

@!bayesian-computation-importance

- **为什么拉普拉斯提议有无穷的权重方差（$\mathbb{E}_q[w^2] = \infty$）：** 沿任意射线 $\boldsymbol{\theta} = t\mathbf{v}$，逻辑对数似然只随 $t$ 线性衰减，所以后验的尾部是方差为*先验*方差 $\tau^2 = 4$ 的高斯。因此，只要提议协方差 $\mathbf{S}$ 有某个特征值满足 $\lambda_{\min}(\mathbf{S}) \le \tau^2/2 = 2$，就有 $\int (\widetilde{p}^2 / q)\,d\boldsymbol{\theta} = \infty$。
- **防御性修正：** 拉普拉斯协方差的两个特征值（$1.17$ 和 $0.05$）都低于 $2$，导致在多次重复运行中出现罕见的灾难性 ESS 崩塌。使用尾更重的 **Student-$t$ 提议**，或者**防御性混合** $q = 0.9\,\mathcal{N}(\boldsymbol{\theta}_{\mathrm{MAP}}, \mathbf{H}^{-1}) + 0.1\,\text{prior}$，可保证权重有界 $w \le 10$。
:::

::: {.slide title="马尔可夫链蒙特卡洛与 Metropolis 规则"}
[Method 3: Local Random Walks]{.kicker}

::: {.cols .vc}
::: {.col}
- **平稳马尔可夫链：** MCMC 不寻找单个全局提议 $q$，而是构造一个让后验保持不变的转移核 $T(\boldsymbol{\theta}' \mid \boldsymbol{\theta})$：$\int \pi(\boldsymbol{\theta})T(\boldsymbol{\theta}' \mid \boldsymbol{\theta})\,d\boldsymbol{\theta} = \pi(\boldsymbol{\theta}')$。
- **Metropolis–Hastings 接受概率：** 从状态 $\boldsymbol{\theta}$ 出发，提议 $\boldsymbol{\theta}' \sim g(\cdot \mid \boldsymbol{\theta})$ 并以如下概率接受：
  $$\alpha(\boldsymbol{\theta}, \boldsymbol{\theta}') = \min\!\left(1,\, \frac{\widetilde{p}(\boldsymbol{\theta}')\,g(\boldsymbol{\theta} \mid \boldsymbol{\theta}')}{\widetilde{p}(\boldsymbol{\theta})\,g(\boldsymbol{\theta}' \mid \boldsymbol{\theta})}\right)$$
- **证据在比值中相消：** 对于对称提议 $g(\boldsymbol{\theta}'\mid\boldsymbol{\theta}) = g(\boldsymbol{\theta}\mid\boldsymbol{\theta}')$，上坡移动（$\widetilde{p}' \ge \widetilde{p}$）总被接受，下坡移动以概率 $\widetilde{p}'/\widetilde{p}$ 被接受。
:::

::: {.col .fig}
@fig:mdl-prob-bayes-metropolis
:::
:::
:::

::: {.slide title="为什么被拒绝的提议必须重复当前状态"}
[Two-State Metropolis Worked Example]{.kicker}

::: {.cols .vc}
::: {.col}
- **目标 $\pi = (1/4, 3/4)$ 与交换提议：** 当提议总是建议*另一个*状态时，$1 \to 2$ 是上坡（$\widetilde{p}_2/\widetilde{p}_1 = 3 \implies \alpha = 1$），而 $2 \to 1$ 是下坡（$\alpha = 1/3$）。
- **平稳性检验：** 转移矩阵 $\mathbf{T} = \begin{pmatrix}0 & 1 \\ 1/3 & 2/3\end{pmatrix}$ 保持 $\pi$ 不变：
  $$\bigl(\tfrac{1}{4},\, \tfrac{3}{4}\bigr)\begin{pmatrix}0 & 1 \\ 1/3 & 2/3\end{pmatrix} = \bigl(\tfrac{1}{4},\, \tfrac{3}{4}\bigr)$$
- **为什么重复很重要：** 自环 $T_{22} = 2/3$ 记录了从状态 $2$ 出发被拒绝的移动。丢弃拒绝会得到交替的 $2, 1, 2, 1$，收敛到 $(1/2, 1/2)$。
:::

::: {.col .fig}
@fig:mdl-prob-bayes-two-state
:::
:::
:::

::: {.slide title="细致平衡保证后验平稳"}
[The Fundamental MCMC Theorem]{.kicker}

::: {.cols .vc}
::: {.col}
$$\pi(\boldsymbol{\theta})\,T(\boldsymbol{\theta}' \mid \boldsymbol{\theta}) = \pi(\boldsymbol{\theta}')\,T(\boldsymbol{\theta} \mid \boldsymbol{\theta}')$$

- **Metropolis–Hastings 下的对称通量：** 对于 $\boldsymbol{\theta}' \ne \boldsymbol{\theta}$，$\pi(\boldsymbol{\theta})g(\boldsymbol{\theta}'\mid\boldsymbol{\theta})\alpha(\boldsymbol{\theta}, \boldsymbol{\theta}') = \min\bigl\{\pi(\boldsymbol{\theta})g(\boldsymbol{\theta}'\mid\boldsymbol{\theta}),\, \pi(\boldsymbol{\theta}')g(\boldsymbol{\theta}\mid\boldsymbol{\theta}')\bigr\}$。
- **细致平衡 $\implies$ 平稳性：** 把两边对 $\boldsymbol{\theta}$ 积分得到 $\int \pi(\boldsymbol{\theta})T(\boldsymbol{\theta}'\mid\boldsymbol{\theta})\,d\boldsymbol{\theta} = \pi(\boldsymbol{\theta}')$。
:::

::: {.col .fig}
@fig:ch36-prob-detailed-balance
:::
:::
:::

::: {.slide title="用 NumPy 实现带预条件的 Metropolis"}
[Cholesky-Scaled Random Walk]{.kicker}

用拉普拉斯协方差的 Cholesky 因子 $\mathbf{L}\mathbf{L}^\top = \mathbf{H}^{-1}$ 塑造局部高斯提议 $\boldsymbol{\theta}' = \boldsymbol{\theta} + s\mathbf{L}\boldsymbol{\epsilon}$，使随机游走与后验的 $-0.86$ 相关性对齐：

@bayesian-computation-metropolis

从过度分散的起点 $\boldsymbol{\theta}_{\mathrm{MAP}} + 2\mathbf{L}\boldsymbol{\epsilon}$ 出发、以尺度 $s = 1.1$ 启动 $4$ 条链，并丢弃 $2{,}000$ 步预热，可得到大约 $50\%$ 的接受率：

@!mdl-bayesian-computation-detailed-balance-and-stationarity-1
:::

::: {.slide title="MCMC 混合与精度的三项诊断"}
[Split R-Hat, Autocorrelation Time, and MCSE]{.kicker}

由于马尔可夫链的状态序列相关，且起点远离平衡，每次 MCMC 运行都需要三项定量检查：

- **1. 拆分 $\widehat{R}$（潜在尺度缩减因子）：** 把 $c$ 条长度为 $N$ 的链拆成 $2c$ 条长度为 $N/2$ 的半链，比较链间方差 $B$ 与平均链内方差 $W$：
  $$\widehat{R} = \sqrt{\frac{\frac{N-1}{N}W + \frac{1}{N}B}{W}} \qquad (\text{require } \widehat{R} < 1.01)$$
- **2. 积分自相关时间 $\kappa$ 与 $N_{\mathrm{eff}}$：** 设滞后 $k$ 自相关为 $\rho_k$，则 $\kappa = 1 + 2\sum_{k \ge 1} \rho_k$ 度量多少相关步才等于一个独立样本，从而给出 $N_{\mathrm{eff}} = \frac{cN}{\kappa}$。对于 AR(1) 链 $x_t = \phi x_{t-1} + \varepsilon_t$，$\rho_k = \phi^k \implies \kappa = \frac{1+\phi}{1-\phi}$（$\phi = 0.9 \implies \kappa = 19$；$\phi = 0.99 \implies \kappa = 199$）。
- **3. 蒙特卡洛标准误（MCSE）：** 由马尔可夫链 CLT，链均值的标准误为 $\mathrm{MCSE} = \frac{\hat{\sigma}_{\mathrm{post}}}{\sqrt{N_{\mathrm{eff}}}}$。
:::

::: {.slide title="在逻辑后验上验证 MCMC 收敛"}
[Diagnostics & Trace Plots in Action]{.kicker}

::: {.cols .vc}
::: {.col}
@!mdl-bayesian-computation-diagnostics-for-markov-chain-mixing-1

- **健康的混合：** 拆分 $\widehat{R} \le 1.002$，且 $4$ 条链在轨迹图中紧密交织。
- **校准的不确定性：** 在 $\rho_1 \approx 0.80$ 下，$\kappa \approx 10$（$40{,}000$ 步中的 $N_{\mathrm{eff}} \approx 4{,}000$），且 MCMC 均值落在精确网格均值的 $\sim 1\ \mathrm{MCSE}$ 以内。
:::

::: {.col .fig}
@!mdl-bayesian-computation-diagnostics-for-markov-chain-mixing-2
:::
:::
:::

::: {.slide title="刚刚好的提议尺度与梯度引导"}
[Step-Size Trade-Offs]{.kicker}

为什么仅凭接受率永远无法证明收敛？把我们的 $4$ 条链在极端提议尺度 $s = 0.05$ 与 $s = 10$ 下重新运行，会暴露两种失效模式：

@!mdl-bayesian-computation-proposal-scale-and-mixing-failures

- **微小步长（$s = 0.05$，接受率 $97\%$）：** 几乎每一步都被接受，但随机游走扩散得太慢，以至于 $\widehat{R} > 1.04$，$40{,}000$ 步只产生 $\sim 40$ 个有效样本。
- **巨大步长（$s = 10$，接受率 $2\%$）：** 提议几乎总是跳进低密度尾部并被拒绝，链在几十步里卡在同一状态上。
- **高维尺度与 Langevin 动力学：** 随机游走 Metropolis 需要 $O(1/d)$ 的提议方差（目标接受率 $23.4\%$），而 **Langevin 提议** $\boldsymbol{\theta}' = \boldsymbol{\theta} + \frac{\epsilon^2}{2}\mathbf{C}\nabla\log\widetilde{p}(\boldsymbol{\theta}) + \epsilon\mathbf{C}^{1/2}\boldsymbol{\xi}$ 用梯度漂移有目的地向上坡移动。
:::

::: {.slide title="变分推断：把积分变成优化"}
[Method 4: Parametric ELBO Maximization]{.kicker}

**变分推断（VI）**不抽取相关样本，而是设定一个可处理的密度族 $q_{\boldsymbol{\psi}}(\boldsymbol{\theta})$，并优化 $\boldsymbol{\psi}$ 以最小化到后验的 KL 散度。把 $\boldsymbol{\theta}$ 当作 §{sec_mdl-latent-em-elbo} 中 ELBO 恒等式的潜变量，得到：

$$\log p(\mathcal{D}) = \underbrace{\mathbb{E}_{q_{\boldsymbol{\psi}}}\bigl[\log \widetilde{p}(\boldsymbol{\theta}) - \log q_{\boldsymbol{\psi}}(\boldsymbol{\theta})\bigr]}_{\mathcal{L}(\boldsymbol{\psi})\ (\mathrm{ELBO})} + D_{\mathrm{KL}}\bigl(q_{\boldsymbol{\psi}}(\boldsymbol{\theta}) \,\|\, p(\boldsymbol{\theta} \mid \mathcal{D})\bigr)$$

- **未知证据被消掉：** 由于 $\log p(\mathcal{D})$ 不依赖 $\boldsymbol{\psi}$，可计算的 ELBO $\mathcal{L}(\boldsymbol{\psi})$ 每增加 $1$ 奈特，$D_{\mathrm{KL}}(q_{\boldsymbol{\psi}} \,\|\, p(\cdot \mid \mathcal{D}))$ 就减少 $1$ 奈特。
- **重参数化梯度：** 写成 $\boldsymbol{\theta} = \mathbf{m} + \mathbf{s} \odot \boldsymbol{\epsilon}$，其中 $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$，把 $\boldsymbol{\psi} = (\mathbf{m}, \log\mathbf{s})$ 移到 $\log \widetilde{p}$ 内部，得到低方差的无偏随机梯度 $\nabla_{\mathbf{m}}\mathcal{L} = \mathbb{E}[\nabla_{\boldsymbol{\theta}}\log \widetilde{p}]$ 与 $\nabla_{\log\mathbf{s}}\mathcal{L} = \mathbb{E}[\nabla_{\boldsymbol{\theta}}\log \widetilde{p} \odot \mathbf{s} \odot \boldsymbol{\epsilon}] + \mathbf{1}$。
:::

::: {.slide title="反向 KL（寻求众数）与正向 KL"}
[Asymmetry of KL Divergence]{.kicker}

::: {.cols .vc}
::: {.col}
- **反向 KL（$D_{\mathrm{KL}}(q \,\|\, p) = \int q \log\frac{q}{p}$，VI 使用）：** 在 $p(\boldsymbol{\theta} \mid \mathcal{D}) \approx 0$ 而 $q(\boldsymbol{\theta}) > 0$ 的地方爆炸到 $+\infty$。这种**归零**（寻求众数）惩罚迫使 $q$ 锁定到单个众数并低估支撑宽度。
- **正向 KL（$D_{\mathrm{KL}}(p \,\|\, q) = \int p \log\frac{p}{q}$）：** 在 $p > 0$ 而 $q \approx 0$ 的地方爆炸。这种**覆盖质量**惩罚迫使 $q$ 跨越所有峰（把它的峰值放在一个空山谷里），并且需要在难以处理的 $p$ 下求期望。
:::

::: {.col .fig}
![](../img/mdl-prob-bayes-kl-modes.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="为什么平均场 VI 低估后验不确定性"}
[Conditional vs. Marginal Variance]{.kicker}

::: {.cols .vc}
::: {.col}
- **相关高斯上的平均场定理：** 当 $p = \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Lambda}^{-1})$ 的精度矩阵为 $\boldsymbol{\Lambda}$、相关系数为 $\rho$ 时，在因子化高斯 $q = \mathcal{N}(\mathbf{m}, \operatorname{diag}(\mathbf{s}^2))$ 上最小化 $D_{\mathrm{KL}}(q \,\|\, p)$ 得到 $\mathbf{m} = \boldsymbol{\mu}$ 以及：
  $$s_j^2 = \frac{1}{\Lambda_{jj}} = \sigma_j^2(1 - \rho^2)$$
- **切片宽度与投影宽度：** 由于轴对齐的椭圆无法倾斜，反向 KL 把每个 $s_j$ 缩小 $\sqrt{1 - \rho^2}$（$\rho = -0.86$ 时为 $0.51\times$），以避免低密度角落：

@!bayesian-computation-variational
:::

::: {.col .fig}
@fig:mdl-prob-bayes-mean-field
:::
:::
:::

::: {.slide title="在斜率边际上比较各近似"}
[Side-by-Side Synthesis]{.kicker}

::: {.cols .vc}
::: {.col}
- **Metropolis（直方图）：** 忠实恢复精确网格边际，包括其右偏与真实宽度。
- **拉普拉斯（橙色）：** 以 MAP 众数（$1.12$）为中心，位于后验均值（$1.24$）左侧，且窄了 $4\%$。
- **平均场 VI（绿色）：** 准确捕捉后验均值（$1.22$），但收缩到真实边际宽度的一半（$s_1 = 0.25$ 对 $0.48$），并假定 $\rho = 0$。
:::

::: {.col .fig}
@!bayesian-computation-comparison-plot
:::
:::
:::

::: {.slide title="概念检查：贝叶斯计算"}
[Check Your Understanding]{.kicker}

1. **自相关与有效样本量：** 一条预热后有 $N = 19{,}000$ 步的 MCMC 链表现得像一个滞后 1 自相关为 $\phi = 0.90$ 的 AR(1) 过程。它的积分自相关时间 $\kappa$ 是多少，这条链值多少个独立样本？
2. **诊断 $97\%$ 的接受率：** 为什么一条接受率为 $97\%$ 的 Metropolis 随机游走几乎肯定没在探索后验？哪个诊断能揭示这种失效？
3. **平均场方差收缩：** 一个 $2\text{D}$ 高斯后验的边际标准差为 $(\sigma_1, \sigma_2) = (2.0, 1.0)$，相关系数为 $\rho = -0.80$。平均场变分推断会收敛到怎样的标准差 $(s_1, s_2)$？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. $\kappa = \frac{1 + \phi}{1 - \phi} = \frac{1.90}{0.10} = 19$，所以 $N_{\mathrm{eff}} = \frac{19{,}000}{19} = 1{,}000$ 个独立样本（蒙特卡洛标准误减小为原来的 $\sqrt{1000} \approx 31.6$ 分之一，而不是 $\sqrt{19000} \approx 137.8$ 分之一）。
2. $97\%$ 的接受率意味着提议步长很小（$s \ll 1$），所以链在扩散式地缓慢爬行；**拆分 $\widehat{R} \gg 1.01$** 与极小的 **$N_{\mathrm{eff}}$** 会立刻暴露这种缓慢混合。
3. 由 $s_j = \sigma_j\sqrt{1 - \rho^2}$，其中 $\sqrt{1 - (-0.80)^2} = \sqrt{0.36} = 0.60$，平均场 VI 收敛到 $(s_1, s_2) = (1.20, 0.60)$——把边际不确定性低估了 $40\%$。
:::
:::

::: {.slide title="小结：贝叶斯计算方法"}
[Key Takeaways]{.kicker}

| 方法 | 后验表示 | 归一化常数 $p(\mathcal{D})$ 如何相消 | 主要诊断 | 典型失效模式 |
| :--- | :--- | :--- | :--- | :--- |
| **拉普拉斯近似** | 众数处的 $\mathcal{N}(\boldsymbol{\theta}_{\mathrm{MAP}}, \mathbf{H}^{-1})$ | 可加常数 $\log p(\mathcal{D})$ 在 $\nabla, \nabla^2$ 中消失 | 与 MCMC 样本比较 | 错过偏斜、重尾、边界与多峰 |
| **拒绝采样** | 独立精确样本 | 只出现在接受率 $p(\mathcal{D})/M$ 中 | 经验接受率 | 接受率按 $n^{-d/2}$ 崩塌；需要全局界 $M$ |
| **重要性采样** | 加权样本 $(\boldsymbol{\theta}_s, \bar{w}_s)$ | 在自归一化比值 $\frac{\sum w_s h_s}{\sum w_s}$ 中相消 | 权重 ESS $1/\sum \bar{w}_s^2$ 与最大权重 | 若 $q$ 的尾比 $p$ 更轻，则权重方差无穷 |
| **Metropolis–Hastings** | 相关的马尔可夫链状态 | 在接受比 $\frac{\widetilde{p}(\boldsymbol{\theta}')}{\widetilde{p}(\boldsymbol{\theta})}$ 中相消 | 拆分 $\widehat{R} < 1.01$、ESS $cN/\kappa$、MCSE | 高 $d$ 下随机游走混合缓慢；困在单个众数中 |
| **变分推断** | 优化后的参数化 $q_{\boldsymbol{\psi}}(\boldsymbol{\theta})$ | 把 ELBO $\mathcal{L}(\boldsymbol{\psi})$ 平移一个固定常数 | 与 MCMC / 留出 NLL 比较 | 寻求众数的反向 KL；平均场把标准差缩小 $\sqrt{1-\rho^2}$ |
:::

