```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 泛化
:label:`sec_generalization_basics`

想象两个大学生，Ellie 和 Irene，用历年试卷备考统计学的期末考试。Ellie 把每道旧题和它的精确数值答案一字不差地背下来；在这些练习卷上打分，她得 100%。Irene 则致力于理解背后的概念和公式；她在练习题上得 92%，因为偶尔会有算术失误。可当真正的期末考试带着全新题目到来时，Irene 考了 90%，Ellie 却一筹莫展。

机器学习模型面临同样的分野。我们的终极目标从来不是在已有的有限*训练集*上得高分，而是对来自更广总体的未见样本做出准确预测——这一性质称为*泛化*（generalization）。在前文的合成线性回归中，我们用 3 个参数拟合 1,000 个样本，记忆无从谈起，训练损失与验证损失紧紧相随。然而一旦模型类丰富到能围着单个数据点打弯，把训练误差压到零反而可能让新数据上的预测*变差*。本节中，我们形式化训练误差与泛化误差的区别，用多项式曲线拟合演示*欠拟合*（underfitting）与*过拟合*（overfitting），拆解*偏差--方差分解*（bias--variance decomposition），并引入*验证集*与*$K$ 折交叉验证*以进行有原则的模型选择。

```{.python .input #generalization-polynomial-curve-fitting-1}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #generalization-polynomial-curve-fitting-1}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #generalization-polynomial-curve-fitting-1}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #generalization-polynomial-curve-fitting-1}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

## 训练误差与泛化误差
:label:`subsec_empirical-risk-and-risk`

在监督学习中，我们假设训练样本和部署时将遇到的未来测试样本都独立地抽取自同一潜在概率分布 $P(\mathbf{x}, y)$——即*独立同分布*（i.i.d.）假设。

给定从 $P$ 独立同分布抽取的 $n$ 个样本组成的有限训练数据集 $\mathcal{D} = \{(\mathbf{x}^{(1)}, y^{(1)}), \ldots, (\mathbf{x}^{(n)}, y^{(n)})\}$，预测器 $f$ 在损失 $l$ 下的*训练误差*（training error，或*经验风险*（empirical risk））是其在 $\mathcal{D}$ 上的样本平均：

$$R_{\textrm{emp}}[f] = \frac{1}{n} \sum_{i=1}^n l\left(\mathbf{x}^{(i)}, y^{(i)}, f(\mathbf{x}^{(i)})\right).$$
:eqlabel:`eq_empirical-risk-min`

相比之下，*泛化误差*（generalization error，或*真实风险*（true risk）/ *总体风险*（population risk））是从 $P$ 抽取的新样本 $(\mathbf{x}, y)$ 上的期望损失：

$$R[f] = \mathbb{E}_{(\mathbf{x}, y) \sim P}\Big[l\big(\mathbf{x}, y, f(\mathbf{x})\big)\Big] = \int l\big(\mathbf{x}, y, f(\mathbf{x})\big)\, dP(\mathbf{x}, y).$$
:eqlabel:`eq_true-risk`

我们想找最小化真实风险 $R[f]$ 的函数 $f$，却永远无法直接接触分布 $P$：我们只观测到有限样本 $\mathcal{D}$，于是训练算法转而最小化 $R_{\textrm{emp}}[f]$（*经验风险最小化*）。

为什么 $R_{\textrm{emp}}[\hat{f}]$ 会如此严重地低估 $R[\hat{f}]$？如果我们*预先*选定一个*固定*的函数 $f$、再去看 $\mathcal{D}$，那么按大数定律，$R_{\textrm{emp}}[f]$ 是 $R[f]$ 的无偏估计，波动为 $1/\sqrt{n}$ 量级。然而训练出的模型 $\hat{f}$ *并非*独立于 $\mathcal{D}$ 固定：它是专门从整个模型类 $\mathcal{F}$ 中选出来、在 $\mathcal{D}$ 上误差最小的那一个。只要 $\mathcal{F}$ 灵活到能咬住 $\mathcal{D}$ 中偶然的噪声怪癖，训练误差 $R_{\textrm{emp}}[\hat{f}]$ 相对真实风险 $R[\hat{f}]$ 就带有向下乐观的偏倚（练习 :exref:`ex_generalization-optimism`）。要诚实地度量 $R[\hat{f}]$，必须在独立的留出*测试集*（或*验证集*）$\mathcal{D}'$ 上评估 $\hat{f}$——它在拟合参数时未起任何作用。

## 欠拟合与过拟合

对比训练误差与验证误差，可以诊断出两种相反的失效模式：

- **欠拟合（高偏差）：** 模型太僵硬，抓不住数据中真实的潜在趋势，于是*训练误差和验证误差*都居高不下且彼此接近。
- **过拟合（高方差）：** 相对数据集规模，模型过于灵活，以致在信号之外还拟合了训练样本中的随机噪声；训练误差变得极小，而验证误差攀得高得多，拉开一个巨大的*泛化差距*（generalization gap）$R[\hat{f}] - R_{\textrm{emp}}[\hat{f}]$。

### 多项式曲线拟合
:label:`subsec_polynomial-curve-fitting`

不必离开线性回归，我们就能目睹欠拟合、恰到好处的拟合与灾难性过拟合的展开。设标量输入 $x$ 均匀抽取自 $[-1, 1]$，真实标签由一条光滑曲线加高斯噪声生成：

$$y = f^*(x) + \epsilon, \qquad f^*(x) = 5 + 1.2x - 3.4x^2 + 5.6x^3, \qquad \epsilon \sim \mathcal{N}(0, \sigma^2),$$

其中 $\sigma = 0.1$。注意，对平方误差 $(\hat{y} - y)^2$ 而言，不可约的总体噪声底是 $\sigma^2 = 0.01$：即便是真函数 $f^*(x)$，也会因不可预测的噪声 $\epsilon$ 而带有 $0.01$ 的期望平方误差。

要用线性回归拟合曲线函数，我们把标量输入 $x$ 映射为单项式*多项式特征*（polynomial feature）向量 $(1, x, x^2, \ldots, x^k)^\top \in \mathbb{R}^{k+1}$。$k$ 次多项式

$$\hat{y} = \sum_{j=0}^k w_j x^j$$

对 $x$ 是非线性的，却**对权重 $\mathbf{w} = (w_0, \ldots, w_k)^\top$ 是线性的**。因此，只要构造出元素 $X_{ij} = (x^{(i)})^j$ 的 Vandermonde 设计矩阵 $\mathbf{X} \in \mathbb{R}^{n \times (k+1)}$ 并调用 `lstsq`（正如 :numref:`subsec_linear-regression-analytic-solution` 中那样），就能在 $n$ 个训练点上拟合任意 $k$ 次多项式。让我们生成 $n = 20$ 个训练点和 $1{,}000$ 个测试点（足以准确估计测试误差），然后比较三个次数：$k = 1$（直线）、$k = 3$（三次曲线）、$k = 19$（用 $20$ 个参数拟合 $20$ 个点的 19 次多项式）：

```{.python .input #generalization-polynomial-curve-fitting-2}
def target(x):
    """The cubic f* that generates the labels."""
    return 5 + 1.2 * x - 3.4 * x**2 + 5.6 * x**3

def make_data(rng, n, sigma):
    """Draw n inputs uniformly from [-1, 1] and label them by the noisy cubic."""
    x = rng.uniform(-1, 1, n)
    return x, target(x) + rng.normal(0, sigma, n)

sigma = 0.1                               # standard deviation of the noise
rng = np.random.default_rng()             # a new random draw on every run
x_train, y_train = make_data(rng, 20, sigma)  # few, so high degrees overfit
x_test, y_test = make_data(rng, 1000, sigma)
```

下面，`features(x, d)` 构建设计矩阵 $[1, x, \ldots, x^d]$，`fit_degree` 求出精确的最小二乘权重，`mse` 计算普通的均方误差（省去因子 $\frac{1}{2}$，好让噪声底整齐地落在 $\sigma^2 = 0.01$）：

```{.python .input #generalization-polynomial-curve-fitting-3}
def features(x, d):
    """Design matrix whose columns are the powers x^0, x^1, ..., x^d."""
    return x.reshape(-1, 1) ** np.arange(d + 1)

def fit_degree(x, y, d):
    """Least-squares weights of the degree-d polynomial fitted to (x, y)."""
    return np.linalg.lstsq(features(x, d), y, rcond=None)[0]

def mse(w, x, y):
    """Mean squared error of the polynomial with weights w on (x, y)."""
    return ((features(x, len(w) - 1) @ w - y) ** 2).mean()
```

我们把次数 $1$、$3$、$19$ 的拟合，连同 $20$ 个含噪训练点与真实的三次曲线画在一起：

```{.python .input #generalization-polynomial-curve-fitting-6}
xs = np.linspace(-1, 1, 200)
_, axes = d2l.plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
for ax, d in zip(axes, (1, 3, 19)):
    w = fit_degree(x_train, y_train, d)
    d2l.plot([xs, xs, x_train], [target(xs), features(xs, d) @ w, y_train],
             xlabel='x', ylim=(-7, 11), fmts=('--', '-', 'o'),
             legend=['cubic', 'fit', 'training data'] if d == 1 else None,
             axes=ax)
    ax.set_title(f'degree {d}')
```

这三幅图讲完了监督学习两大经典失效模式的全部故事：

- **次数 $k = 1$（欠拟合）：** 一条直线无法弯曲以跟随 S 形的三次曲线；训练点与测试点都 missed。
- **次数 $k = 3$（匹配得当）：** 三次多项式恰好具备 $f^*$ 的灵活性；其拟合与真实曲线几乎无法区分。
- **次数 $k = 19$（过拟合）：** $k + 1 = 20$ 个参数对上 $n = 20$ 个互异的训练点，多项式有足够的自由度穿过每一个训练点（练习 :exref:`ex_generalization-exact-polynomial`）。但在数据点之间，曲线剧烈振荡，测试误差飙升数个数量级。

多项式过拟合时，学到的权重 $w_j$ 本身怎么样了？让我们打印三个次数各自的训练误差、测试误差和最大权重幅值 $\max_j |\hat{w}_j|$：

```{.python .input #generalization-polynomial-curve-fitting-4}
for d in (1, 3, 19):
    w = fit_degree(x_train, y_train, d)
    print(f'degree {d:2d}: train {mse(w, x_train, y_train):.2g}, '
          f'test {mse(w, x_test, y_test):.2g}, '
          f'largest |weight| {np.abs(w).max():.2g}')
```

尽管每次随机抽样的具体数字略有不同，对比却非常悬殊。次数 $1$ 在两个切分上都误差巨大（测试 MSE 约 $2$，约为 $\sigma^2 = 0.01$ 噪声底的 $200\times$）。次数 $3$ 把训练与测试误差都压到 $\sigma^2 = 0.01$ 的底线上，其最大权重正落在真实的首项系数 $5.6$ 附近。次数 $19$ 把训练误差压到远低于噪声底——几乎为零——而测试误差爆炸性地高出许多个数量级。看它的权重便知机制：次数 $19$ 依赖巨大的正负系数，它们在 $20$ 个训练输入处精巧地相互抵消，在其他任何地方都爆炸。

把次数从 $1$ 扫到 $19$，就在对数坐标上画出完整的过渡曲线：

```{.python .input #generalization-polynomial-curve-fitting-5}
degrees = list(range(1, 20))
weights = [fit_degree(x_train, y_train, d) for d in degrees]
train_err = [mse(w, x_train, y_train) for w in weights]
test_err = [mse(w, x_test, y_test) for w in weights]
d2l.plot(degrees, [train_err, test_err], xlabel='polynomial degree',
         ylabel='mean squared error', legend=['train', 'test'],
         yscale='log', ylim=(1e-4, 1e3))
```

随着 $k$ 增大，训练误差单调下降（因为加入 $x^{k+1}$ 只会扩大最小二乘可用的函数子空间），到 $k = 19$ 时远低于 $\sigma^2$。相比之下，测试误差走出一 条经典的 **U 形曲线**：它先随欠拟合消失而陡降到 $k = 3$（或邻近次数）的最小值，随后随着额外的 $x$ 幂次去拟合 20 个训练点中的随机噪声而攀升数个数量级。由于 $x^{17}$ 与 $x^{19}$ 在 $[-1, 1]$ 上几乎一模一样，高次拟合靠一个的巨大正倍数与另一个的巨大负倍数相抵来穿过这 20 个含噪点——这一不稳定将在 :numref:`sec_weight_decay` 中用权重衰减直接治愈。

### 偏差与方差

为什么模型复杂度产生 U 形的泛化曲线？我们来分解模型 $\hat{f}_{\mathcal{D}}$（在随机数据集 $\mathcal{D}$ 上训练）在测试点 $x$ 处的期望平方误差，其中 $y = f^*(x) + \epsilon$（$\mathbb{E}[\epsilon] = 0$，$\mathrm{Var}(\epsilon) = \sigma^2$，且 $\epsilon$ 独立于 $\mathcal{D}$）。记 $\bar{f}(x) = \mathbb{E}_{\mathcal{D}}[\hat{f}_{\mathcal{D}}(x)]$ 为跨所有大小为 $n$ 的可能训练集的平均预测器。在 $\mathbb{E}_{\mathcal{D}, \epsilon}[(\hat{f}_{\mathcal{D}}(x) - y)^2]$ 内部加减 $f^*(x)$ 与 $\bar{f}(x)$，注意交叉项消失，即得著名的*偏差--方差分解*：

$$
\begin{aligned}
\mathbb{E}_{\mathcal{D}, \epsilon}\!\left[\big(\hat{f}_{\mathcal{D}}(x) - y\big)^2\right] &= \underbrace{\big(\bar{f}(x) - f^*(x)\big)^2}_{\textrm{bias}^2(x)} \\
&\quad + \underbrace{\mathbb{E}_{\mathcal{D}}\!\left[\big(\hat{f}_{\mathcal{D}}(x) - \bar{f}(x)\big)^2\right]}_{\textrm{variance}(x)} + \underbrace{\sigma^2}_{\textrm{noise}}.
\end{aligned}
$$
:eqlabel:`eq_generalization-bias-variance`

每个模型的期望测试误差都是三个非负部分之和：

1. **平方偏差 $(\bar{f}(x) - f^*(x))^2$：** *平均*拟合出的模型（即便对无穷多训练数据集取平均）离真函数 $f^*(x)$ 有多远。僵硬的模型（如在三次曲线上用直线 $k = 1$）偏差高。
2. **方差 $\mathbb{E}_{\mathcal{D}}[(\hat{f}_{\mathcal{D}}(x) - \bar{f}(x))^2]$：** 拟合出的模型从一个随机训练样本 $\mathcal{D}$ 到下一个的波动有多敏感。过度灵活的模型（$k = 12$）随每批新抽的 20 个点剧烈摆动，方差巨大。
3. **不可约噪声 $\sigma^2$：** 标签 $y$ 围绕 $f^*(x)$ 本身的方差，任何预测器都无法超越。

在我们的多项式实验里，三项都能直接测量。让我们固定 $20$ 个训练输入、只重抽标签噪声。由于最小二乘权重对 $\mathbf{y}$ 线性、噪声均值为零，平均拟合 $\bar{f}$ 恰是对无噪标签 $f^*(x^{(i)})$ 的拟合——这精确给出平方偏差；跨 $200$ 次独立的训练噪声重抽再拟合，则估计出每个测试点处的方差：

```{.python .input #generalization-bias-variance-decomposition}
noise = rng.normal(0, sigma, (len(x_train), 200))   # 200 draws of the noise
bias2, var = [], []
for d in degrees:
    w_avg = fit_degree(x_train, target(x_train), d)               # average fit
    W = fit_degree(x_train, target(x_train)[:, None] + noise, d)  # fit per draw
    bias2.append(mse(w_avg, x_test, target(x_test)))
    var.append((features(x_test, d) @ W).var(axis=1).mean())
d2l.plot(degrees, [bias2, var, [sigma**2] * len(degrees),
                   np.add(bias2, var) + sigma**2],
         xlabel='polynomial degree', ylabel='mean squared error',
         fmts=('-', 'C1-.', 'g:', 'm--'), yscale='log', ylim=(1e-4, 1e3))
d2l.plt.legend(['bias$^2$', 'variance', r'noise $\sigma^2$',
                'expected test error'], ncol=2, frameon=False,
               loc='lower center', bbox_to_anchor=(0.5, 1));  # above the plot
```

看这些曲线多么干净地解释了测试误差的 U 形：平方偏差在次数 $1$ 和 $2$ 很大，到次数 $3$（第一个足以容纳该三次函数的族）塌缩为零。方差则随每加一次幂而上行，从 $\sigma^2(k+1)/n$ 附近（按每样本参数量缩放的噪声方差；见练习 :exref:`ex_generalization-optimism`）起步，最终高出噪声底数个数量级。欠拟合是*偏差*主导的误差；过拟合是*方差*主导的误差。:numref:`fig_capacity_vs_error` 所示的理想化权衡在经典统计与机器学习中反复出现：训练误差随复杂度稳步下降，而测试误差在中间的甜点上达到最小（永不低于 $\sigma^2$）。

![训练误差与测试误差随模型复杂度的变化。在最佳复杂度左侧，模型欠拟合、两项误差都高；右侧则过拟合，训练误差降到噪声水平之下，泛化差距拉大。](../img/mdl-gen-capacity-error.svg)
:label:`fig_capacity_vs_error`


### 模型复杂度

正如 :numref:`fig_capacity_vs_error` 示意的那样，增大模型复杂度（容量）在降低偏差的同时增大方差。最优的泛化表现落在平方偏差与方差之和最小的甜点上。经典参数模型中，复杂度由参数个数 $p$ 和权重幅值 $\|\mathbf{w}\|$ 支配；在深度学习中（:numref:`sec_generalization_deep`），我们将看到正则化、架构设计与数据集规模如何重塑这条曲线。

### 数据集大小

除了限制模型复杂度，压垮方差最直接的办法是收集*更多训练数据*。对固定的多项式次数 $k$，用 $n = 1{,}000$ 个点而非 $n = 20$ 个点来拟合，能把随机噪声平均掉，并干净地钉住即使高次的系数（估计方差按 $(k + 1)\sigma^2 / n$ 衰减）。让我们看看次数 $1$、$3$、$19$ 如何随新训练集从 $n = 20$ 增长到 $n = 1{,}000$ 而变化：

```{.python .input #generalization-dataset-size}
for n in (20, 50, 100, 1000):
    x, y = make_data(rng, n, sigma)          # a fresh training set of size n
    errs = [mse(fit_degree(x, y, d), x_test, y_test) for d in (1, 3, 19)]
    print(f'n = {n:4d}: test error of degrees 1, 3, 19:',
          ', '.join(f'{e:.2g}' for e in errs))
```

看这组对比。扩大数据集戏剧性地拯救了过拟合的 19 次多项式：它的测试误差到 $n = 100$ 时已下降数个数量级，到 $n = 1{,}000$ 时与真实三次曲线相当。与此同时，欠拟合的直线几乎纹丝不动（其测试误差仍卡在 $2$ 附近）：收集更多数据能缩小*方差*，却永远治不好*偏差*。模型从不孤立地"过于复杂"；它只是*相对于*可约束它的信号与数据而言过于复杂。这一伸缩原理是深度学习在海量数字数据普及后崛起的一大原因，不过深度网络将在 :numref:`sec_generalization_deep` 给这条经典曲线添上重要的转折。

## 模型选择
:label:`subsec_generalization-model-selection`

### 验证集

在合成实验里我们知道 $f^*(x)$，并能随意生成 1,000 个测试点。在真实问题中，该如何选择超参数——多项式次数 $k$、学习率 $\eta$、权重衰减强度 $\lambda$？

我们绝不能用最小化训练误差来选超参数：训练误差总是偏爱最复杂、最爱记忆的模型（$k = 19$）。也不该靠反复查询最终*测试集*来调超参数，那会把测试集的噪声泄漏进设计选择（:numref:`chap_classification_generalization`）。正确做法是把可用数据划分为三个互不相交的切分：

1. **训练集：** 用于为每个候选超参数设置拟合模型参数 $(\mathbf{w}, b)$。
2. **验证集：** 用于比较候选超参数设置并选出胜者（*模型选择*（model selection））。
3. **测试集：** 锁进保险柜，只在最后评估*一次*，以报告所选模型泛化误差的无偏估计。

### 交叉验证

当数据集很小（比如 $n = 20$ 或 $n = 100$ 条临床记录）时，切出一个固定的 20% 验证集，训练用的样本太少，验证也不可靠。*$K$ 折交叉验证*（:numref:`fig_kfold_cv`）让每个样本身兼两职。我们把数据集随机划成 $K$ 个等大且互不相交的子集（*折*（fold））$\mathcal{D}_1, \ldots, \mathcal{D}_K$（通常 $K = 5$ 或 $K = 10$）。在第 $i \in \{1, \ldots, K\}$ 轮，我们在 $K - 1$ 个折 $\mathcal{D} \setminus \mathcal{D}_i$ 上从零训练模型，并在留出的折 $\mathcal{D}_i$ 上评估其验证损失。对 $K$ 个留出损失取平均，即得 $K$ 折交叉验证分数；选出胜出超参数后，再在全部 $n$ 个样本上重新训练模型。（极端情形 $K = n$ 称为*留一法交叉验证*，每折只有一个数据点；对线性最小二乘，一个漂亮的代数恒等式可以从*单次*拟合算出全部 $n$ 个留一残差，而不必重训 $n$ 次——见练习 :exref:`ex_generalization-leave-one-out-shortcut`。）

![$K$ 折交叉验证（图中 $K = 5$）中，数据集被划成 $K$ 折；每轮留出一折用于验证（橙色），在其余 $K - 1$ 折上训练。](../img/mdl-mlp-kfold.svg)
:label:`fig_kfold_cv`

折必须来自*随机*排列，因为真实数据集常常是排好序的，而且每折只有四个点时单次切分噪声很大。所以下面的 `kfold_splits` 抽取十次独立的随机划分（每次分 $K = 5$ 折，即*重复*交叉验证），`cv_error` 对多项式拟合在所有这些折上的验证误差取平均：

```{.python .input #generalization-cross-validation-1}
def kfold_splits(rng, n, K=5, repeats=10):
    """Random partitions of the indices 0, ..., n-1 into K folds."""
    return [np.array_split(rng.permutation(n), K) for _ in range(repeats)]

def cv_error(x, y, d, splits):
    """Validation error of the degree-d fit, averaged over all folds."""
    return np.mean([mse(fit_degree(np.delete(x, f), np.delete(y, f), d),
                        x[f], y[f]) for folds in splits for f in folds])
```

让我们只用 $20$ 个训练样本来选多项式次数：每个次数都在同一组折上评估以保证公平比较，然后检查这一选择与真实测试集最优（交叉验证从未见过它）有多接近：

```{.python .input #generalization-cross-validation-2}
splits = kfold_splits(rng, len(x_train))  # the same folds for every degree
cv_err = [cv_error(x_train, y_train, d, splits) for d in degrees]
print('cross-validation picks degree:', degrees[np.argmin(cv_err)])
print('lowest test error at degree:  ', degrees[np.argmin(test_err)])
```

把 5 折交叉验证曲线与全部 19 个次数上的测试误差曲线并排画出：

```{.python .input #generalization-cross-validation-3}
d2l.plot(degrees, [test_err, cv_err], xlabel='polynomial degree',
         ylabel='mean squared error', fmts=('m--', 'g-.'), yscale='log',
         ylim=(1e-4, 1e3))
d2l.plt.legend(['test', '5-fold cross-validation'], ncol=2, frameon=False,
               loc='lower center', bbox_to_anchor=(0.5, 1));  # above the plot
```

从头到尾不瞥一眼测试集，重复的 5 折交叉验证就可靠地定位了测试误差谷的底部，通常选出次数 $3$，或偶尔选出测试误差几乎无法区分的邻近次数。在最小值附近，两条曲线在小因子内同步，交叉验证天然略微更噪一些，因为它对 $20$ 个点而非 $1{,}000$ 个点取平均。高次数处两条曲线都飙升数个数量级。交叉验证升得更早是有原因的：每折只用 $16$ 个点而非 $20$ 个训练，所以次数 $15$ 已经插值了全部 $16$ 个训练点，任何靠近 $[-1, 1]$ 边缘的验证点都落在拟合范围之外，而高次多项式在那里爆炸。不过对单次抽取的 $20$ 个点而言，两条曲线谁先上升都可能。

该如何选 $K$？由于每折只在数据集的 $(K - 1) / K$ 比例上训练，其拟合出的模型略逊于用全部 $n$ 个样本训练的模型，使 $K$ 折交叉验证带有轻微的悲观偏倚（练习 :exref:`ex_generalization-fold-cross-validation` 精确算出这一点）。推到 $K = n$（*留一法*交叉验证）几乎消除该偏倚。但对一般的学习器，它要求每个候选做 $n$ 次独立拟合。而对决策树这类不稳定的学习器——去掉单个样本就可能改变整个模型——$n$ 个几乎相同的训练集反而会让估计比更粗的切分更噪。这就是每个拟合都很昂贵时，$K = 5$ 或 $K = 10$ 是常见默认值的原因 :cite:`Kohavi.1995`。最小二乘既不昂贵也不不稳定：单次拟合就给出全部 $n$ 个留一残差，且拟合随数据平滑变化。

让我们为三次拟合测一测偏倚与噪声。在 500 个各含 20 个点的新训练集上，我们把三次多项式拟合到全部 20 个点并记录其测试误差，同时记录只用这 20 个点的三种误差估计：留一法（$K = 20$，每折一点）、单次随机切分上的 5 折，以及在十次切分上重复的 5 折：

```{.python .input #generalization-cross-validation-4}
loo = kfold_splits(rng, 20, K=20, repeats=1)  # K = n: one point per fold
est = {'test error': [], 'leave-one-out': [], '5-fold, 1 split': [],
       '5-fold, 10 splits': []}
for _ in range(500):                          # 500 fresh training sets
    x, y = make_data(rng, 20, sigma)
    est['test error'].append(mse(fit_degree(x, y, 3), x_test, y_test))
    est['leave-one-out'].append(cv_error(x, y, 3, loo))
    est['5-fold, 1 split'].append(
        cv_error(x, y, 3, kfold_splits(rng, 20, repeats=1)))
    est['5-fold, 10 splits'].append(cv_error(x, y, 3, kfold_splits(rng, 20)))
for name, e in est.items():
    print(f'{name:18s} mean {np.mean(e):.4f}   std {np.std(e):.4f}')
```

平均而言，留一法落在测试误差附近，相差约十分之一。两个 5 折估计都高于留一法，反映了用 16 个点而非 19 个点训练的悲观偏倚。三个交叉验证估计中，留一法在 500 次抽样上的标准差也最小，所以"留一法更噪"的流言在这里并不成立。把 5 折切分重复十次能收窄其散布，却收不到留一法那么小：散布的大部分来自抽到哪 20 个点的运气，而非如何切分。于是对最小二乘而言，留一法既便宜又最准；而对后续章节的网络——单次拟合动辄几分钟或几小时——粗切分仍是务实之选。

选择离散的多项式次数在这里行得通，是因为我们的特征天然构成层级 $1, x, x^2, \ldots, x^k$。当数据集带着数百个无序特征、没有逐列丢弃的明显顺序时，该怎么办？在 :numref:`sec_weight_decay` 中，我们用对权重范数的连续惩罚取代离散的特征选择。

## 小结

监督学习在有限训练样本上最小化经验风险 $R_{\textrm{emp}}[f]$，同时追求未见数据上低的总体风险 $R[f] = \mathbb{E}[l(f(\mathbf{x}), y)]$。由于优化专门挑出 $\hat{f}$ 去拟合训练集，只要模型类灵活到能吸收标签噪声，$R_{\textrm{emp}}[\hat{f}]$ 就带有向下乐观的偏倚。期望平方测试误差分解为平方偏差、估计方差与不可约噪声 $\sigma^2$：僵硬的模型高偏差而欠拟合，小样本上过度灵活的模型高方差而过拟合，收集更多训练数据以 $1/n$ 缩小方差却不减偏差。因为训练误差总偏爱记忆、反复查询会污染最终测试集，超参数必须在留出的验证切分上或经 $K$ 折交叉验证来选。

## 练习

1. **IID 失效之时。** 举三个例子：相关的观测使把数据集当作 IID 处理并不可取。对每个例子，说明随机的训练/验证切分会高估还是低估泛化误差，并描述一种能避开该问题的切分方式。


1. **精确多项式回归。** 证明当 $n$ 个训练输入 $x^{(1)}, \ldots, x^{(n)}$ 互不相同时，$n-1$ 次多项式能精确拟合这 $n$ 个标签，并解释互异性在哪里被用到。当两个输入相同而标签不同时，最小二乘会返回什么？
   :exlabel:`ex_generalization-exact-polynomial`

1. [code] **19 次的更好基。** 高次幂 $x^{17}$ 与 $x^{19}$ 在 $[-1, 1]$ 上相差不到 0.05，所以 `features(x, 19)` 的列几乎平行。切比雪夫多项式 $T_0, \ldots, T_{19}$ 张成同一组函数，但在区间上保持在 $-1$ 与 $1$ 之间。
    1. 先预测：若在切比雪夫基下对 20 个训练点拟合 19 次多项式，训练误差、测试误差、最大权重三者中哪些会变、变多少？
    1. 多次运行核验预测：把训练与测试输入的 `features(x, 19)` 都换成 `np.polynomial.chebyshev.chebvander(x, 19)`，比较两个设计矩阵的条件数（`np.linalg.cond`）、训练与测试误差以及最大权重。
    1. 解释为什么在精确算术下两个拟合是同一个多项式，而哪些数字在 float64 下不同、为什么。更好的基能否在 20 个点上拯救 19 次多项式？你的答案对"权重幅值作为复杂度度量"有何提示？
   :exlabel:`ex_generalization-chebyshev-basis`

1. **训练误差的乐观性。** ● 考虑列满秩的固定 $n \times p$ 设计矩阵 $\mathbf{X}$ 上的最小二乘，标签 $\mathbf{y} = \mathbf{X}\mathbf{w}^* + \boldsymbol{\epsilon}$，噪声项独立、均值零、方差 $\sigma^2$。拟合的预测为 $\hat{\mathbf{y}} = \mathbf{H}\mathbf{y}$，其中 $\mathbf{H} = \mathbf{X}(\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top$。
    1. 证明期望训练误差为 $\mathbb{E}[\|\mathbf{y} - \hat{\mathbf{y}}\|^2]/n = \sigma^2 (n - p)/n$。提示：$\mathbf{y} - \hat{\mathbf{y}} = (\mathbf{I} - \mathbf{H})\boldsymbol{\epsilon}$，且 $\mathbf{I} - \mathbf{H}$ 的迹为 $n - p$。
    1. 在相同输入处抽取新标签 $\mathbf{y}' = \mathbf{X}\mathbf{w}^* + \boldsymbol{\epsilon}'$。证明 $\hat{\mathbf{y}}$ 在其上的期望误差为 $\sigma^2 (n + p)/n$，即训练误差低估了 $2\sigma^2 p/n$。证明 $\sigma^2 p/n$ 是预测值在 $n$ 个输入上平均后的方差。
    1. 对 :numref:`subsec_polynomial-curve-fitting` 的三次拟合（$n = 20$、$p = 4$、$\sigma = 0.1$）求两个表达式的值，并与多次实验运行中次数 3 的训练与测试误差比较。解释差异：单次运行的训练误差围绕其期望散布多宽？(b) 的公式在训练输入处成立，为何不能精确适用于测试输入？
   :exlabel:`ex_generalization-optimism`

1. **$K$ 折交叉验证。**
    1. 设在 $m$ 个样本上训练的模型有期望泛化误差 $R(m) = R_\infty + c/m$（$c > 0$）。每折的模型在 $(K-1)n/K$ 个样本上训练。计算 $K$ 折估计相对 $R(n)$（用全部 $n$ 个样本训练的模型的误差）的偏倚。把该偏倚表示为 $R(n) - R_\infty$ 的分数，并对 $K = 2$、$5$、$10$、$n$ 求此分数。
    1. 经交叉验证选定超参数后，最终模型在全部 $n$ 个样本上重新训练。解释为什么"最优值依赖训练集大小"的超参数会让这一步变复杂，并举例说明。
   :exlabel:`ex_generalization-fold-cross-validation`

1. **留一法捷径。** ● 对一般的学习器，留一法交叉验证需要 $n$ 次模型拟合。考虑设计矩阵为 $\mathbf{X}$（行向量为 $\mathbf{x}^{(i)\top}$）的最小二乘。设 $\mathbf{A} = \mathbf{X}^\top\mathbf{X}$，并假设从 $\mathbf{X}$ 中去掉任意一行后它仍可逆。设 $\hat{y}^{(i)}$ 为用全部 $n$ 个样本的拟合在 $\mathbf{x}^{(i)}$ 处的预测，$\hat{y}^{(-i)}$ 为省略样本 $i$ 的拟合在 $\mathbf{x}^{(i)}$ 处的预测，$h_i = \mathbf{x}^{(i)\top}\mathbf{A}^{-1}\mathbf{x}^{(i)}$。用 Sherman--Morrison 恒等式（:numref:`sec_mdl-linear-maps`）

   $$(\mathbf{A} - \mathbf{u}\mathbf{u}^\top)^{-1} = \mathbf{A}^{-1} + \frac{\mathbf{A}^{-1}\mathbf{u}\mathbf{u}^\top\mathbf{A}^{-1}}{1 - \mathbf{u}^\top\mathbf{A}^{-1}\mathbf{u}}$$

   取 $\mathbf{u} = \mathbf{x}^{(i)}$，证明

   $$y^{(i)} - \hat{y}^{(-i)} = \frac{y^{(i)} - \hat{y}^{(i)}}{1 - h_i}.$$

   说明与单次拟合相比，留一法交叉验证对最小二乘的代价如何。
   :exlabel:`ex_generalization-leave-one-out-shortcut`

:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/96)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/97)
:end_tab:

:begin_tab:`tensorflow`
[Discussions](https://d2l.discourse.group/t/234)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/17978)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §2.6]{.kicker}

泛化、偏差–方差与模型选择<br>
**经验风险 vs. 总体风险 · 欠拟合与过拟合 · 偏差–方差分解 · 交叉验证**
:::
:::

::: {.slide title="记住样本 vs. 学习总体模式"}
[监督学习的核心问题]{.kicker}

用 20 个多项式权重拟合来自三次曲线的 20 个含噪点，把训练损失压到零的同时，在新输入上灾难性失败：

@!generalization-polynomial-curve-fitting-6

- **次数 1（左 — 欠拟合）：** 太僵硬而无法弯曲；既错过数据点也错过真实曲线。
- **次数 3（中 — 平衡）：** 恰属三次函数族，紧贴虚线的真实曲线。
- **次数 19（右 — 过拟合）：** $20$ 个参数穿过全部 $20$ 个含噪点，在点间剧烈振荡。
:::

::: {.slide title="经验风险（训练误差）vs. 总体风险"}
[统计基础]{.kicker}

::: {.cols .vc}
::: {.col}
$$R_{\textrm{emp}}[f] = \frac{1}{n} \sum_{i=1}^n l\bigl(f(\mathbf{x}^{(i)}), y^{(i)}\bigr), \quad R[f] = \mathbb{E}_{(\mathbf{x}, y) \sim P}\Bigl[l\bigl(f(\mathbf{x}), y\bigr)\Bigr]$$

- **经验风险（$R_{\textrm{emp}}[f]$）：** $n$ 个训练样本 $\mathcal{D}$ 上的平均损失；训练中被最小化。
- **总体风险（$R[f]$）：** 从 $P(\mathbf{x}, y)$ 抽取的未见样本上的期望损失；决定部署精度。
- **泛化差距（$R[\hat{f}] - R_{\textrm{emp}}[\hat{f}]$）：** 度量 $\hat{f}$ 在新数据上比在 $\mathcal{D}$ 上差多少。
:::

::: {.col .fig}
@fig:ch02-lr-emp-vs-pop-risk
:::
:::
:::

::: {.slide title="为什么训练误差带有向下乐观的偏倚"}
[经验风险最小化的乐观]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbb{E}\bigl[R_{\textrm{emp}}\bigr] = \sigma^2\Bigl(1 - \frac{p}{n}\Bigr), \qquad \mathbb{E}\bigl[R_{\textrm{in-sample}}\bigr] = \sigma^2\Bigl(1 + \frac{p}{n}\Bigr)$$

- **优化的选择偏倚：** 因为 $\hat{f}$ 是为在 $\mathcal{D}$ 上最小化损失而选出的，每个拟合参数都吸收了 $\sigma^2/n$ 的训练噪声。
- **$p = n = 20$ 时的精确插值：** 期望训练 MSE 为零（$\sigma^2(1 - 20/20) = 0$），哪怕拟合的是纯噪声。
:::

::: {.col .fig}
@fig:ch02-lr-erm-optimism
:::
:::
:::

::: {.slide title="多项式回归：单项式上的线性拟合"}
[受控容量基准]{.kicker}

::: {.cols .vc}
::: {.col}
@generalization-polynomial-curve-fitting-3

- **对权重 $\mathbf{w}$ 线性：** 把 $x \in [-1, 1]$ 映射到 $[1, x, x^2, \ldots, x^d]$，把 $d$ 次多项式拟合变成线性最小二乘 $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w}$，作用于来自 $f^*(x) = 5 + 1.2x - 3.4x^2 + 5.6x^3$（$\sigma = 0.1$）的 $n = 20$ 个点。
:::

::: {.col .fig}
@fig:ch02-lr-vandermonde
:::
:::
:::

::: {.slide title="次数 1、3、19：误差与权重爆炸"}
[定量诊断]{.kicker}

::: {.cols .vc}
::: {.col}
@!generalization-polynomial-curve-fitting-4

- **权重为何在 19 次时爆炸：** 高次幂 $x^{17}$ 与 $x^{19}$ 在 $[-1, 1]$ 上近乎共线，最小二乘只能用互抵的巨大交替系数（$|\hat{w}_j| > 10^6$）穿过 20 个点。
:::

::: {.col .fig}
@fig:ch02-lr-weight-explosion
:::
:::
:::

::: {.slide title="次数 1 到 19 的 U 形测试误差曲线"}
[训练 vs. 泛化轨迹]{.kicker}

把多项式次数 $d$ 从 $1$ 扫到 $19$，训练误差的单调下降与测试误差的 U 形轨迹形成对照：

::: {.cols .vc}
::: {.col}
- **单调的训练误差：** 因为次数 $d+1$ 严格包含次数 $d$（令 $w_{d+1} = 0$ 即可），添加单项式*永远不会*增大最小二乘的训练误差。
- **测试误差的甜点（$d = 3$）：** 测试 MSE 从 $d = 1$ 到 $d = 3$ 下降两个数量级，随后随额外参数拟合噪声而一路攀升。
- **诊断规则：** 训练误差高 ⟹ **欠拟合**；训练误差低而泛化差距大 ⟹ **过拟合**。
:::

::: {.col .fig .big}
@!generalization-polynomial-curve-fitting-5
:::
:::
:::

::: {.slide title="期望测试误差的偏差–方差分解"}
[理论分解]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbb{E}_{\mathcal{D}, \epsilon}\Bigl[\bigl(y - \hat{f}_{\mathcal{D}}(x)\bigr)^2\Bigr] = \bigl(f^*(x) - \bar{f}(x)\bigr)^2 + \operatorname{Var}_{\mathcal{D}}\bigl(\hat{f}_{\mathcal{D}}(x)\bigr) + \sigma^2$$

- **平方偏差：** 即便数据无穷多，模型族仍有的系统性近似误差（在僵硬模型 $d = 1, 2$ 中占主导）。
- **方差与噪声 $\sigma^2$：** $\hat{f}_{\mathcal{D}}$ 对随机训练样本噪声的敏感度（在灵活模型 $d \gg 3$ 中占主导），叠加在不可约底线 $\sigma^2$ 之上。
:::

::: {.col .fig}
@fig:ch02-lr-bias-var-bullseye
:::
:::
:::

::: {.slide title="跨多项式次数实测的偏差²与方差"}
[度量分解]{.kicker}

在固定输入下重抽 20 点训练噪声 $200$ 次，我们在每个次数上计算 $\textrm{bias}^2$（来自无噪的平均拟合）与 $\textrm{variance}$（来自 200 次拟合的散布）：

::: {.cols .vc}
::: {.col}
- **平方偏差在 $d = 3$ 塌缩：** 在 $d = 1, 2$ 巨大（直线与抛物线无法匹配三次曲线），$d \geq 3$ 后降为零，因为每个 $d \geq 3$ 的族都包含 $f^*(x)$。
- **方差单调攀升：** 低次数时按 $\approx \sigma^2 (d + 1) / n$ 伸缩，随后在 Vandermonde 矩阵于 $d = 19$ 附近近奇异时爆炸。
- **最优权衡：** $\textrm{bias}^2 + \textrm{variance} + \sigma^2$ 在 $d = 3$ 取得最小值。
:::

::: {.col .fig}
@!generalization-bias-variance-decomposition
:::
:::
:::

::: {.slide title="模型复杂度与经典容量曲线"}
[偏差–方差权衡]{.kicker}

在经典参数模型族中，增大容量使误差从偏差转移到方差：

::: {.cols .vc}
::: {.col}
- **最优左侧（欠拟合）：** 模型容量太低；高偏差使训练风险与总体风险都居高不下。
- **最优右侧（过拟合）：** 容量超过 $n$ 个样本所含的信息；训练误差降到噪声底 $\sigma^2$ 之下，方差把测试风险推高。
- **权重范数即连续容量：** 即便在 19 次，系数 $\|\mathbf{w}\|_2$ 小的函数也无法剧烈振荡——引出下一节的权重衰减。
:::

::: {.col .fig .big}
![](../img/mdl-gen-capacity-error.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="数据规模：更多数据治方差，永远不治偏差"}
[样本复杂度]{.kicker}

::: {.cols .vc}
::: {.col}
@!generalization-dataset-size

- **方差按 $O(p / n)$ 衰减：** 把 $n$ 从 $20$ 增到 $1{,}000$，19 次的测试 MSE 直落 $\sigma^2 = 0.01$ 底线；而欠拟合的一次直线仍卡在 $2$ 附近。
:::

::: {.col .fig}
@fig:ch02-lr-sample-scale
:::
:::
:::

::: {.slide title="有原则的模型选择：三分数据"}
[防止测试集泄漏]{.kicker}

::: {.cols .vc}
::: {.col}
- **绝不用训练误差选择：** 训练误差总偏爱最复杂、最爱记忆的模型（$d = 19$）。
- **绝不用测试集调参：** 反复查询测试集会把超参数拟合到测试集的噪声上。
- **三路划分：** 在**训练切分**上拟合 $(\mathbf{w}, b)$，在**验证切分**上选超参数 $(d, \eta, \lambda)$，最后在**测试切分**上只评估**一次**胜者。
:::

::: {.col .fig .big}
@fig:ch02-lr-three-way-split
:::
:::
:::

::: {.slide title="数据稀缺时的 K 折交叉验证"}
[样本高效的验证]{.kicker}

当总数据稀缺（$n = 20$）时，切出一个单独的验证切分会浪费宝贵的训练样本。**$K$ 折交叉验证**把 $n$ 个样本划成 $K$ 个等大的折：

::: {.cols .vc}
::: {.col}
- **轮转留出折：** 在第 $k \in \{1, \ldots, K\}$ 轮，在 $K - 1$ 折（$\frac{K-1}{K}n$ 个样本）上从零训练，在留出的第 $k$ 折上验证；对 $K$ 个验证分数取平均。
- **重训胜者：** 选定最佳超参数 $d^*$ 后，在全部 $n$ 个样本上重训最终模型。
- **选 $K$（$5$ 或 $10$ vs. $K = n$）：** 较小的 $K$ 每折训练样本更少（轻微悲观偏倚）；留一法（$K = n$）几乎无偏，但对一般学习器要付 $n$ 次拟合（最小二乘只需一次）。
:::

::: {.col .fig}
![](../img/mdl-mlp-kfold.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="用 5 折交叉验证选次数"}
[代码中的交叉验证]{.kicker}

只用 $n = 20$ 个训练样本（$K = 5$，每折在 $16$ 点上训练、$4$ 点上验证），5 折交叉验证定位了测试误差曲线的底部，而从未见过测试集：

::: {.cols .vc}
::: {.col}
@!generalization-cross-validation-2

- **准确的模型选择：** 交叉验证稳定地选出次数 $3$（或测试 MSE 与最优相差极小的邻近次数）。
- **为何 CV 在高次时更早上升：** 每折只用 $16$ 个点而非 $20$ 个训练，次数 $15$ 已插值该折，并在留出的边界点上爆炸。
:::

::: {.col .fig}
@!generalization-cross-validation-3
:::
:::
:::

::: {.slide title="概念自查：风险差距、样本量与 CV 代价"}
[检验你的理解]{.kicker}

把泛化与模型选择的原则应用到这三个问题上：

1. **差距的统计显著性：** 一个模型在 $n' = 400$ 个留出样本上取得训练损失 $0.020$、验证损失 $0.030$，其中逐样本损失的标准差为 $\sigma_l = 0.04$。这 $0.010$ 的差距可能是验证集的随机波动吗？
2. **何时收集更多数据：** 模型 A 训练误差 $1.9$、验证误差 $2.0$。模型 B 训练误差 $10^{-14}$、验证误差 $10^4$。对哪个模型，收集 $10\times$ 的训练样本会改善验证表现？
3. **留一法捷径：** 对 $n = 20$ 个点上的 19 个多项式次数做朴素的留一法 CV，需要 $19 \times 20 = 380$ 次拟合。用恒等式 $y^{(i)} - \hat{y}^{(-i)} = (y^{(i)} - \hat{y}^{(i)}) / (1 - H_{ii})$（$\mathbf{H} = \mathbf{X}(\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top$），需要多少次拟合？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 标准误差为 $\sigma_l / \sqrt{n'} = 0.04 / 20 = 0.002$，故 $0.010$ 的差距是 $5$ 个标准误差：真实的差距。
2. **模型 B**（过拟合，高方差；更多数据压垮方差）。模型 A 欠拟合（高偏差）：更多数据让它仍停在 $2.0$ 附近，需要更丰富的模型类。
3. 只需 **$19$ 次拟合**（每个次数一次）：一次拟合的残差与对角元 $H_{ii}$ 以 $O(n)$ 的算术给出精确的留一残差。
:::
:::

::: {.slide title="小结与要点"}
[小结]{.kicker}

| 概念 / 现象 | 数学表达 | 伸缩 / 行为 | 实践对策 |
|---|---|---|---|
永远不要用训练误差评估或选择模型 |
| **欠拟合（高偏差）** | $\textrm{bias}^2(x) = (\bar{f}(x) - f^*(x))^2 \gg \sigma^2$ | 训练与验证误差都高（$d=1$） | 增大容量 / 加特征（更多数据无济于事） |
| **过拟合（高方差）** | $\operatorname{Var}(\hat{f}_{\mathcal{D}}(x)) \approx \sigma^2 p / n \gg \sigma^2$ | 训练误差 $\to 0$，验证误差爆炸（$d=19$） | 加数据（$n \uparrow$）、减 $p$，或用权重衰减（§{sec_weight_decay}） |
| **偏差–方差恒等式** | $\mathbb{E}[(y - \hat{f}(x))^2] = \textrm{bias}^2 + \operatorname{Var} + \sigma^2$ | U 形测试风险在中间的 $d^*$ 最小 | 在逼近容量与样本量 $n$ 之间取得平衡 |
| **验证与 $K$ 折 CV** | $K$ 个留出折 $\mathcal{D}_k$ 上的平均损失 | 每折在 $\frac{K-1}{K}n$ 个点上训练（$K=5$ 或 $10$） | 所有超参数都在验证/CV 上调；测试集只碰一次 |
:::
