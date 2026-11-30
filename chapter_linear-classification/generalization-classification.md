```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 分类中的泛化
:label:`chap_classification_generalization`

我们的 Fashion-MNIST 分类器在 $10{,}000$ 张验证图像上达到约 $83\%$ 的准确率。这个数字作为对未来服装表现的保证能信几分？横在面前的是两个根本障碍：

1. **有限样本的不确定性与测试集复用：** 就算是全新的 $n = 10{,}000$ 张测试集，也只是有限的随机样本；更糟的是，真实开发中我们会在比较模型、调超参数时反复查询同一个评估切分。
2. **记忆 vs. 学习：** 在每个训练图像都互不相同的高维空间里，一个查表记忆器能拿到 $100\%$ 的训练准确率，却对每张新图像胡乱猜测。为什么*线性*分类器的低训练误差能证明低的总体误差，而记忆器的零训练误差什么也证明不了？

:numref:`sec_generalization_basics` 定性地为回归介绍了过拟合与验证切分；本节把分类的泛化定量化：我们为大小为 $n$ 的测试集推导精确与渐近的置信区间，量化测试集复用下选择偏差与自适应过拟合对分数的抬升，并引入统计学习理论中的 *Vapnik--Chervonenkis（VC）维*与*一致收敛*。

```{.python .input #generalization-classification-the-test-set-1}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #generalization-classification-the-test-set-1}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #generalization-classification-the-test-set-1}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #generalization-classification-the-test-set-1}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

## 测试集

### 经验误差与总体误差

在从总体分布 $P(X, Y)$ 独立同分布抽取独立测试集 $\mathcal{D} = \{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^n$ *之前*，先固定单个分类器 $f$。它在 $\mathcal{D}$ 上的*经验误差*与真实的*总体误差*分别为

$$\epsilon_\mathcal{D}(f) = \frac{1}{n}\sum_{i=1}^n \mathbf{1}\left(f(\mathbf{x}^{(i)}) \neq y^{(i)}\right), \qquad \epsilon(f) = P\left(f(X) \neq Y\right).$$

由于 $f$ 事先固定，每个误差指示 $\mathbf{1}(f(\mathbf{x}^{(i)}) \neq y^{(i)})$ 都是独立抛掷的 $\mathrm{Bernoulli}(\epsilon(f))$ 硬币，均值 $\epsilon(f)$、方差 $\epsilon(f)(1 - \epsilon(f)) \leq 1/4$。因此测试误差 $\epsilon_{\mathcal{D}}(f)$ 是无偏估计（$\mathbb{E}[\epsilon_{\mathcal{D}}(f)] = \epsilon(f)$），标准误差为

$$\mathrm{SE}\big(\epsilon_{\mathcal{D}}(f)\big) = \sqrt{\frac{\epsilon(f)(1 - \epsilon(f))}{n}} \leq \frac{0.5}{\sqrt{n}}.$$

对我们的 Fashion-MNIST 分类器（$\epsilon(f) \approx 0.17$）在 $n = 10{,}000$ 张测试图像上，标准误差为 $\sqrt{0.17 \times 0.83 / 10{,}000} \approx 0.0038$（$0.38$ 个百分点）。注意 $1/\sqrt{n}$ 的伸缩律：把测量不确定度减半需要*四倍*的测试样本。

### 置信区间与 Hoeffding 不等式

把标准误差换算成 $95\%$ 置信区间 $\epsilon_{\mathcal{D}}(f) \pm r$，我们有两件工具：

1. **渐近正态区间（中心极限定理）：** 对大的 $n$，$\epsilon_{\mathcal{D}}(f)$ 近似正态，以约 $0.95$ 的概率落在 $\epsilon(f)$ 的 $1.96$ 个标准误差之内：
   $$P\left(|\epsilon_\mathcal{D}(f) - \epsilon(f)| \leq 1.96\sqrt{\frac{\epsilon(f)(1 - \epsilon(f))}{n}}\right) \approx 0.95.$$
   在 $\epsilon \approx 0.17$、$n = 10{,}000$ 处，$95\%$ 的正态半径是 $1.96 \times 0.0038 \approx 0.007$（$\pm 0.7$ 个百分点）；最坏情形（$\epsilon = 1/2$）下，保证 $95\%$ 半径 $\leq 0.01$ 需要 $n \geq (1.96 \times 0.5 / 0.01)^2 = 9{,}604$ 个样本。这是读 MNIST、Fashion-MNIST 与 CIFAR-10 的 $10{,}000$ 样本测试集的一种有用方式：它们把准确率钉在约一个百分点。
2. **有限样本的 Hoeffding 区间：** 当 $\epsilon(f)$ 非常接近 $0$ 时，正态近似可能严重覆盖不足（小测试集可能观测到零次错误，把代入的正态半径坍缩为 $0$），因此 *Hoeffding 不等式* :cite:`Hoeffding.1963` 只用"每个误差都在 $[0, 1]$ 内"这一事实，给出对每个 $n$、每个分布都有效的精确界（:numref:`sec_mdl-concentration-generalization`）：
   $$
   P\left(|\epsilon_\mathcal{D}(f) - \epsilon(f)| \geq t\right) \leq 2\exp\left(-2nt^2\right).
   $$
   :eqlabel:`eq_generalization-classification-hoeffding`
   令右边等于 $\delta = 0.05$，得 $95\%$ 的 Hoeffding 半径 $r = \sqrt{\log(2/\delta)/(2n)}$（要求 $r \leq 0.01$ 需 $n \geq \log(40)/(2 \times 0.01^2) \approx 18{,}445$ 个样本，约为正态处方量的两倍：两者都假设最坏情形方差 $1/4$，但 Hoeffding 的指数尾界对每个 $n$ 都成立，且比精确的正态分位数更松）。

Let us simulate $10{,}000$ independent test sets across sizes $n \in [100, 10{,}000]$ for two classifiers (one with $\epsilon = 0.17$ and one with $\epsilon = 0.01$) and plot the empirical coverage of both $95\%$ intervals:

```{.python .input #generalization-classification-the-test-set-2}
rng = np.random.default_rng()
num_sets = 10000
ns = np.array([100, 200, 500, 1000, 2000, 5000, 10000])
curves, legend = [], []
for eps in [0.17, 0.01]:
    # The number of errors on a test set of size n is Binomial(n, eps)
    errs = [rng.binomial(n, eps, num_sets) / n for n in ns]
    normal = [1.96 * np.sqrt(e * (1 - e) / n) for e, n in zip(errs, ns)]
    hoeffding = [np.sqrt(np.log(2 / 0.05) / (2 * n)) for n in ns]
    for name, radii in [('normal', normal), ('Hoeffding', hoeffding)]:
        curves.append([np.mean(np.abs(e - eps) <= r)  # coverage
                       for e, r in zip(errs, radii)])
        legend.append(rf'{name}, $\epsilon = {eps}$')
d2l.plot(ns, curves + [[0.95] * len(ns)], 'test set size n', 'coverage',
         legend=legend + ['0.95'], xscale='log', ylim=(0.5, 1.02),
         fmts=('C0-', 'C0--', 'C1-', 'C1--', 'k:'), figsize=(4.5, 3))
```


在 $\epsilon = 0.17$ 处，代入的正态区间在所有 $n$ 上都接近 $95\%$ 的覆盖率；在 $\epsilon = 0.01$ 且 $n$ 小时，一旦出现零错误的测试集，正态区间就跌到约 $63\%$ 的覆盖率，而 Hoeffding 的保守区间处处都超过 $95\%$。

## 测试集复用

### 从多个分类器中选择

在*同一个*测试集 $\mathcal{D}$ 上评估 $k$ 个固定的候选分类器 $f_1, \ldots, f_k$ 并报告赢家，会发生什么？即便所有 $k$ 个候选都在抽取 $\mathcal{D}$ 之前固定，挑出最好的分数也是在"挑樱桃"——专挑在 $\mathcal{D}$ 上最走运的那个候选。把*并界*（union bound，$k$ 个坏事件至少发生一个的概率至多为各自概率之和）应用到 :eqref:`eq_generalization-classification-hoeffding`，得

$$
P\left(\max_{j=1,\ldots,k} |\epsilon_\mathcal{D}(f_j) - \epsilon(f_j)| \geq t\right) \leq 2k\exp\left(-2nt^2\right).
$$
:eqlabel:`eq_generalization-classification-union`

令右边等于 $\delta$ 可见：要同时保证全部 $k$ 个模型 $1 - \delta$ 的准确率，置信半径要放大到 $\sqrt{\log(2k/\delta)/(2n)}$。注意良性的对数 $\sqrt{\log k}$ 增长：比较 $k = 1{,}000$ 个固定模型只把半径放大一个对数因子；但若在 $n = 1{,}000$ 个掷硬币式的测试标签上给 $k = 10{,}000$ 个纯随机掷币的猜测者打分（每一个的真实准确率都是 $0.50$），最幸运的猜测者的测试准确率会沿 $0.5 + \sqrt{\log(k)/(2n)}$ 稳步爬到约 $0.56$：

```{.python .input #generalization-classification-test-set-reuse-1}
n, k = 1000, 10000
labels = rng.random(n) < 0.5            # one test set with coin-flip labels
guesses = rng.random((k, n)) < 0.5      # k classifiers that guess at random
accuracy = (guesses == labels).mean(axis=1)
ks = np.arange(1, k + 1)
d2l.plot(ks, [np.maximum.accumulate(accuracy),
              0.5 + np.sqrt(np.log(ks) / (2 * n))],
         'number of classifiers k', 'best test accuracy',
         legend=['best of k', r'$0.5 + \sqrt{\log(k) / (2n)}$'], xscale='log',
         ylim=(0.4, 0.6))
```


### 自适应过拟合

当新的候选是*自适应地*依据先前的测试分数来挑选时，选择偏差的危险性大得多 :cite:`Dwork.Feldman.Hardt.ea.2015`。一旦测试反馈开始指导模型设计，分类器就不再独立于 $\mathcal{D}$，并界 :eqref:`eq_generalization-classification-union` 完全失效。跟随 :citet:`Blum.Hardt.2015`，看看这样的情形：取上例中前 $1{,}000$ 个随机掷币的猜测者，只保留恰好在测试集上得分超过 $0.50$ 的那些，再让它们对每个测试样本做多数投票：

```{.python .input #generalization-classification-adaptive-overfitting}
kept = guesses[:1000][accuracy[:1000] > 0.5]  # guessers that scored above 0.5
vote = kept.mean(axis=0) > 0.5                # their majority vote
print(f'majority vote: {(vote == labels).mean():.3f}, '
      f'best single guesser: {accuracy[:1000].max():.3f}')
```


在从未见过任何单个测试标签的情况下，只用了 $1{,}000$ 次标量准确率查询，纯掷币者的多数投票就把测试准确率跳到约 $70\%$，而它在任何新数据上的总体准确率仍是 $50\%$。（事实上，$O(n)$ 次查询就能重建每一个测试标签；见练习 :exref:`ex_generalization-classification-leaking-test-set`。）这正是为什么超参数调优与架构探索属于验证切分（练习 :exref:`ex_generalization-classification-validation-split`），而把测试集留给一次性最终评估。

十年的复用给标准基准造成了多大损害？当 :citet:`Recht.Roelofs.Schmidt.ea.2019` 为 CIFAR-10 与 ImageNet 收集全新测试集时，准确率下降了 $3$ 到 $15$ 个百分点，但模型的排名几乎未变。上面最坏的情形是可能的，但通常的模型开发对这些测试集的过拟合远小于理论允许的量。下降本身更宜归因于数据分布的一个小变化——那是 :numref:`sec_environment-and-distribution-shift` 的主题。

## 统计学习理论

### 一致收敛

如何*先验地*保证：从假设类 $\mathcal{F}$ 中、通过最小化大小为 $n$ 的训练集 $\mathcal{S}$ 上的训练误差 $\epsilon_{\mathcal{S}}(f)$ 选出的分类器 $f_{\mathcal{S}}$，能泛化到总体？由于学习器是在检视 $\mathcal{S}$ *之后*挑选 $f_{\mathcal{S}} \in \mathcal{F}$ 的，我们需要训练误差对*每一个 $f \in \mathcal{F}$ 同时*都接近总体误差（*一致收敛*（uniform convergence））。若 $\mathcal{F}$ 有限（$|\mathcal{F}| < \infty$），把并界 :eqref:`eq_generalization-classification-union` 应用到 $\mathcal{S}$ 上全部 $k = |\mathcal{F}|$ 个假设，即得以至少 $1 - \delta$ 的概率：

$$
|\epsilon_\mathcal{S}(f) - \epsilon(f)| \leq \sqrt{\frac{\log(2|\mathcal{F}|/\delta)}{2n}} \quad \textrm{for every } f \in \mathcal{F}.
$$
:eqlabel:`eq_generalization-classification-finite`

### VC 维与 VC 界

对 $\mathbb{R}^d$ 上的线性半空间 $f(\mathbf{x}) = \operatorname{sign}(\mathbf{w}^\top\mathbf{x} + b)$ 这类连续参数族，$|\mathcal{F}| = \infty$，:eqref:`eq_generalization-classification-finite` 变得空洞。然而 :citet:`Vapnik.Chervonenkis.1971` 观察到：在任意 $n$ 个点的有限集合上，产生完全相同的 $\pm 1$ 二元标注的两个分类器在 $\mathcal{S}$ 上无法区分。若 $\mathcal{F}$ 中的函数能实现 $m$ 个点的全部 $2^m$ 种二元标注，就称 $\mathcal{F}$*打散*（shatter）这组点。*Vapnik--Chervonenkis（VC）维* $v = \mathrm{VC}(\mathcal{F})$ 是 $\mathcal{F}$ 能打散的最大点集大小：

- **平面（$\mathbb{R}^2$）上的直线 VC 维为 $3$（:numref:`fig_mdl-clf-shattering`）：** 任意三个不共线的点都能被直线以全部 $2^3 = 8$ 种方式打散；而 $\mathbb{R}^2$ 中没有任何四个点能被打散（分开凸四边形对角的两个点需要交叉的对角线，而包含三角形三个顶点的半平面必然包含其内部的任何点）。
- **$\mathbb{R}^d$ 中的线性半空间 VC 维为 $d + 1$（练习 :exref:`ex_generalization-classification-linear-vc`）：** 它们能打散原点与 $d$ 个标准基向量；而由 Radon 定理，$\mathbb{R}^d$ 中没有 $d + 2$ 个点能被打散。
- **无约束的查表记忆器 $v = \infty$：** 它们能打散任何互异点的有限集合。

![$\mathbb{R}^2$ 中的直线能打散三个不共线的点（左，全部 $2^3 = 8$ 种标注），却无法打散任何四个点（中、右）。](../img/mdl-clf-shattering.svg)
:label:`fig_mdl-clf-shattering`

由 *Sauer 引理*，一旦 $n \geq v$，VC 维为 $v$ 的类在 $n$ 个点上能诱导的不同标注数只按多项式增长——至多 $(en/v)^v$ 而非 $2^n$。对这些标注跑一个对称化的并界（:numref:`sec_mdl-generalization-bounds`），即得 *VC 界*：对某个绝对常数 $c$，在训练抽样 $\mathcal{S}$ 上以至少 $1 - \delta$ 的概率，

$$
\epsilon(f) \leq \epsilon_\mathcal{S}(f) + c\sqrt{\frac{v + \log(1/\delta)}{n}} \quad \textrm{for every } f \in \mathcal{F}.
$$
:eqlabel:`eq_generalization-classification-vc`

这一定理回答了我们的概念谜题：因为 $\mathbb{R}^d$ 中的线性分类器有有限的 VC 维 $v = d + 1$，当 $n \gg d$ 时压低训练误差即保证对*任何*分布 $P$ 的低总体误差；而无限 VC 维的记忆器什么界都享受不到。同时，由于最坏情形的一致收敛界必须对对抗性分布也成立，:eqref:`eq_generalization-classification-vc` 在自然图像上数值上很松（单个一对多半空间在常数 $c$ 之前就有 $\sqrt{785 / 60{,}000} \approx 0.11$，十个类的总容量更大，而我们在 Fashion-MNIST 上的经验训练—测试差距是 $0.01$），并且对能记忆随机标签的过参数化深度神经网络变得空洞（$v \geq n$）:cite:`zhang2021understanding`。我们将在 :numref:`sec_generalization_deep` 重访这个谜题，同时依靠留出的测试集做锐利的经验测量。

## 小结

在未触碰过的 $n$ 样本测试集上，固定分类器的经验误差 $\epsilon_{\mathcal{D}}(f)$ 的标准误差为 $\sqrt{\epsilon(1-\epsilon)/n} \leq 0.5/\sqrt{n}$；要以 $95\%$ 置信度把准确率钉在一个百分点内，正态近似约需 $10{,}000$ 个测试样本，Hoeffding 有限样本界则约需 $18{,}500$ 个。复用同一测试集在 $k$ 个固定模型中选择，会使不确定度以 $\sqrt{\log(2k/\delta)/(2n)}$ 缓慢放大；而由过去测试分数引导的自适应设计，用少得多的查询就能过拟合测试集。为了仅凭训练误差界定泛化，统计学习理论用 VC 维 $v$——类能打散的最大点集大小（$\mathbb{R}^d$ 中线性半空间为 $v = d + 1$）——度量假设类容量，给出 $O(\sqrt{v/n})$ 的一致界；它解释了线性模型为何无法记忆大数据集，但对过参数化的深度网络则是空洞的。

## 练习

1. **两个模型，一个测试集。** 一篇论文报告：在一个 10,000 张图像的测试集上，模型 A 达到 91.2%，模型 B 达到 91.6%。
    1. 计算各自准确率的标准误差与正态近似的 95% 半径。若两个模型是在两个这样规模的独立测试集上评估的，0.4 个百分点的差别有意义吗？
    1. 实际上两个模型是在同一批 10,000 张图像上评估的。解释为什么此时问题变成"两个模型意见相左的那些图像"，并说明如果论文对每张测试图像都报告了各模型是否答对，你会如何判定。
    1. 多大的测试集才能让两个独立评估的模型之间 0.4 个百分点的差别落在半径之外？


1. **测试集上零错误。** 某分类器在一个 $n$ 个样本的测试集上没有犯任何错误。
    1. 写出正态近似（把 $\epsilon_\mathcal{D}(f)$ 代入 $\epsilon(f)$）报告的区间，以及 Hoeffding 区间。
    1. 证明总体误差为 $\epsilon$ 的分类器在 $n$ 个独立测试样本上零错误的概率为 $(1 - \epsilon)^n \leq e^{-n\epsilon}$。从而得出：若 $\epsilon \geq 3/n$，零错误的测试集出现的概率低于 0.05（"三倍法则"）。
    1. 比较 $3/n$ 与 Hoeffding 半径在 $n = 100$ 与 $n = 10{,}000$ 时的值，并解释差别。

1. **泄漏测试集。** 别人持有一个带二元标签、含 $n$ 个样本的测试集 $\mathcal{D}$，只公布输入。你可以提交任意模型 $f$（对模型类没有限制），并只会收到它的测试误差 $\epsilon_\mathcal{D}(f)$。
    1. 给出一种能恢复每个测试标签的策略（从而得到一个测试误差为 0、无论其总体误差如何的模型），并数出它用了多少次提交。
    1. 每个回答 $\epsilon_\mathcal{D}(f)$ 取 $n+1$ 个值之一。利用这一点，为"区分全部 $2^n$ 种标注所需的提交次数"给出下界。
   :exlabel:`ex_generalization-classification-leaking-test-set`

1. [code] **为 Fashion-MNIST 留一个验证切分。** 本章是在 10,000 张测试图像上选择模型的。改为从 60,000 张训练图像中留出 10,000 张作为验证切分，在其余 50,000 张上训练 softmax 回归。
    1. 以验证切分上的准确率为准，从 $\{0.01, 0.03, 0.1, 0.3, 1\}$ 中选学习率。
    1. 把选出的模型在测试图像上评估一次，比较其测试准确率与验证准确率。差别是否落在 10,000 样本的 95% 区间半径之内？
    1. 解释为什么"选定之后测一次"的测试准确率是所选模型的无偏估计，而最好的验证准确率不是。
   :exlabel:`ex_generalization-classification-validation-split`

1. **线性分类器的 VC 维。** ● 考虑 $\mathbb{R}^d$ 上的线性分类器 $f(\mathbf{x}) = \operatorname{sign}(\mathbf{w}^\top \mathbf{x} + b)$。
    1. 证明它们能打散 $d+1$ 个点 $\mathbf{0}, \mathbf{e}_1, \ldots, \mathbf{e}_d$。给定任意标签 $y_0, y_1, \ldots, y_d \in \{\pm 1\}$，构造能产生它们的 $b$ 与 $\mathbf{w}$。提示：$f(\mathbf{0})$ 只取决于 $b$，所以先选 $b$。
    1. 设 $\mathbf{x}_1, \ldots, \mathbf{x}_{d+2} \in \mathbb{R}^d$。证明 $d + 2$ 个向量 $[\mathbf{x}_i, 1] \in \mathbb{R}^{d+1}$（每个 $\mathbf{x}_i$ 后面补一个 1）线性相关，即存在不全为零的 $a_i$ 使 $\sum_i a_i [\mathbf{x}_i, 1] = \mathbf{0}$。设 $I$ 为 $a_i > 0$ 的下标、$J$ 为 $a_i < 0$ 的下标。证明两者都不空，且没有线性分类器能把 $I$ 中的点标为 $+1$、$J$ 中的点标为 $-1$。提示：用两种方式计算 $\sum_i a_i (\mathbf{w}^\top \mathbf{x}_i + b)$。
    1. 得出 VC 维为 $d + 1$ 的结论，并证明 $\{\mathbf{x}_i : i \in I\}$ 与 $\{\mathbf{x}_j : j \in J\}$ 的凸包相交。
   :exlabel:`ex_generalization-classification-linear-vc`


1. **多项式的 VC 维。** 分类器类 $f(x) = \operatorname{sign}(p(x))$（$p$ 是 $x \in \mathbb{R}$ 上次数至多为五的多项式）的 VC 维是多少？对 $\mathbf{x} \in \mathbb{R}^d$ 呢？提示：这样的分类器是 $\mathbf{x}$ 的各单项式上的线性分类器。然后说明 VC 界对五次多项式分类器在 Fashion-MNIST 上的训练误差会给出什么预测，以及为什么没人真去训练一个。

[Discussions](https://d2l.discourse.group/t/6829)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §3.5]{.kicker}

分类中的泛化：误差棒、测试复用与 VC 理论<br>**经验误差 vs. 总体误差 · CLT 与 Hoeffding 区间 · 并界 · 自适应过拟合 · 打散与 VC 维**
:::
:::

::: {.slide title="横在测量准确率与真实准确率之间的两个障碍"}
[泛化为何需要定量理论]{.kicker}

::: {.cols .vc}
::: {.col}
我们的 Fashion-MNIST 分类器在 $10{,}000$ 张验证图像上得约 $83\%$、在 $60{,}000$ 张训练图像上得约 $84\%$。这两个数字对未来的服装能信几分？

- **有限样本不确定性与测试复用：** 即便是未触碰的 $n = 10{,}000$ 测试集也有统计误差棒——而反复查询该切分来选模型会侵蚀这些保证。
- **记忆 vs. 学习：** 查表记忆器拿到 $100\%$ 训练准确率（$0\%$ 误差）却对新图像随机猜测。为什么记忆器的零误差什么也证明不了，低训练误差却能证成*线性*模型？
:::

::: {.col .fig .big}
@fig:ch03-cls-gen-obstacles
:::
:::
:::

::: {.slide title="固定分类器的经验误差 vs. 总体误差"}
[作为二项平均的测试误差]{.kicker}

::: {.cols .vc}
::: {.col}
在抽取 i.i.d. 测试集 $\mathcal{D} = \{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^n \sim P(X, Y)$ **之前**固定单个分类器 $f$：

$$\epsilon_{\mathcal{D}}(f) = \frac{1}{n}\sum_{i=1}^n \mathbf{1}\!\left(f(\mathbf{x}^{(i)}) \neq y^{(i)}\right), \qquad \epsilon(f) = P\!\left(f(X) \neq Y\right)$$

- **无偏的 Bernoulli 平均：** 每个指示变量都是独立的 $\mathrm{Bernoulli}(\epsilon(f))$ 试验，$\mathbb{E}[\epsilon_{\mathcal{D}}(f)] = \epsilon(f)$，标准误差：
  $$\mathrm{SE}\big(\epsilon_{\mathcal{D}}(f)\big) = \sqrt{\frac{\epsilon(f)(1 - \epsilon(f))}{n}} \le \frac{0.5}{\sqrt{n}}$$
- **基准（$\epsilon \approx 0.17, n = 10\text{k}$）：** $\mathrm{SE} \approx 0.38\%$；减半它需要 $4\times$ 的测试数据。
:::

::: {.col .fig}
@fig:ch03-cls-bernoulli-se
:::
:::
:::

::: {.slide title="经中心极限定理的渐近 95% 区间"}
[n = 10,000 个测试样本能测出什么]{.kicker}

::: {.cols .vc}
::: {.col}
由中心极限定理，$\epsilon_{\mathcal{D}}(f)$ 以约 $0.95$ 的概率落在 $\epsilon(f)$ 的 $1.96$ 个标准误差内：

$$P\!\left(\big|\epsilon_{\mathcal{D}}(f) - \epsilon(f)\big| \le 1.96\sqrt{\frac{\epsilon(f)(1 - \epsilon(f))}{n}}\right) \approx 0.95$$

- **Fashion-MNIST 半径（$\epsilon = 0.17, n = 10\text{k}$）：** $r_{\text{normal}} = 1.96 \times 0.0038 \approx \pm 0.7\%$。
- **读 $n = 10{,}000$：** 最坏情形（$\epsilon = 1/2$）下要半径 $\le \pm 1\%$ 需 $n \ge (1.96 \times 0.5 / 0.01)^2 = 9{,}604$ 张测试图像，所以 MNIST、Fashion-MNIST 与 CIFAR-10 的 $10{,}000$ 张测试集把准确率钉在约一个百分点。
:::

::: {.col .fig}
@fig:ch03-cls-clt-10k
:::
:::
:::

::: {.slide title="经 Hoeffding 不等式的有限样本保证"}
[免分布的集中性]{.kicker}

::: {.cols .vc}
::: {.col}
当小测试集上 $\epsilon_{\mathcal{D}}(f) = 0$ 时，代入的正态半径坍缩为 $0$。**Hoeffding 不等式**给出对每个 $n$、每个 $\epsilon(f) \in [0, 1]$ 都成立的精确有限样本界：

$$P\!\left(\big|\epsilon_{\mathcal{D}}(f) - \epsilon(f)\big| \ge t\right) \le 2\exp\!\left(-2nt^2\right)$$

- **精确的 $(1 - \delta)$ 置信半径：**
  $$r_{\text{Hoeffding}} = \sqrt{\frac{\log(2/\delta)}{2n}}$$
- **有限样本保证的代价：** $95\%$ 置信（$\delta = 0.05$）且 $r \le 0.01$ 时，Hoeffding 需要 $n \ge 18{,}445$（约为正态样本量 $9{,}604$ 的 $2\times$；两者都假设方差 $1/4$，但指数尾界比正态分位数更松）。
:::

::: {.col .fig}
@fig:ch03-cls-hoeffding-vs-clt
:::
:::
:::

::: {.slide title="实测覆盖率：正态 vs. Hoeffding 区间"}
[跨测试集规模的蒙特卡洛模拟]{.kicker}

对 $\epsilon = 0.17$ 与 $\epsilon = 0.01$，在每个规模 $n \in [100, 10{,}000]$ 上模拟 $10{,}000$ 个独立测试集，比较 $95\%$ 区间的实际覆盖率：

::: {.cols .vc}
::: {.col}
- **中等误差（$\epsilon = 0.17$，蓝）：** 代入的正态区间（实线）在所有 $n$ 上接近 $95\%$ 覆盖率，而 Hoeffding（虚线）保守（覆盖率高于 $99.9\%$）。
- **近零误差（$\epsilon = 0.01$，橙）：** $n \le 200$ 时，约 $13\%\text{--}37\%$ 的测试集观测到零次错误（$\epsilon_{\mathcal{D}} = 0$），使代入的正态区间覆盖不足、低至约 $63\%$。
- **Hoeffding 处处成立：** 始终保持在 $0.95$ 虚线之上。
:::

::: {.col .fig}
@!generalization-classification-the-test-set-2
:::
:::
:::

::: {.slide title="比较 k 个固定分类器：并界"}
[共享测试集上的选择偏差]{.kicker}

::: {.cols .vc}
::: {.col}
在*同一个*测试集 $\mathcal{D}$ 上评估 $k$ 个固定模型 $f_1, \ldots, f_k$，失败概率至多乘以 $k$（Boole **并界**）：

$$P\!\left(\max_{1 \le j \le k} \big|\epsilon_{\mathcal{D}}(f_j) - \epsilon(f_j)\big| \ge t\right) \le 2k\exp\!\left(-2nt^2\right)$$

令右边等于 $\delta$，得同时的置信半径：

$$r(k, n, \delta) = \sqrt{\frac{\log(2k/\delta)}{2n}}$$

- **良性的 $\sqrt{\log k}$ 增长：** $n = 10{,}000, \delta = 0.05$ 时，半径从 $1.36\%$（$k = 1$）平缓地长到 $2.30\%$（$k = 10^3$）与 $2.96\%$（$k = 10^6$）。
:::

::: {.col .fig}
@fig:ch03-cls-union-bound
:::
:::
:::

::: {.slide title="选择偏差如何抬升 k 个掷币者中的最优者"}
[专挑最走运的模型]{.kicker}

即便全部 $k$ 个模型都在检视 $\mathcal{D}$ 之前固定，报告 $\max_{1 \le j \le k} \text{acc}_{\mathcal{D}}(f_j)$ 也是在挑最走运的抽样：

::: {.cols .vc}
::: {.col}
- **实验（$n = 1{,}000$ 个标签，$k = 10{,}000$ 个随机猜测者）：** 每个分类器独立掷一枚公平硬币（真实总体准确率 $= 0.50$）。
- **对数式抬升：** 前 $k$ 个随机猜测者中最好的测试分数沿 $0.5 + \sqrt{\frac{\log k}{2n}}$ 稳步爬升，$k = 10{,}000$ 时达 **$\approx 0.56$**，而实际没学到任何信号。
:::

::: {.col .fig}
@!generalization-classification-test-set-reuse-1
:::
:::
:::

::: {.slide title="自适应过拟合打破并界"}
[当过去的测试分数指导新模型]{.kicker}

::: {.cols .vc}
::: {.col}
当工程师用测试集反馈设计下一个模型（*自适应复用*）时，过拟合会打破 $\sqrt{\log k}$ 界：

@generalization-classification-adaptive-overfitting

- **$1{,}000$ 次查询从 $50\%$ 到约 $70\%$：** 对测试集上得分 $> 0.50$ 的掷币者做多数投票，达**约 $70\%$ 测试准确率**，而在新数据上仍是 $50\%$。
- **三路切分纪律：** 在 `train` 上训练、`val` 上选择，`test` 只**碰一次**。
:::

::: {.col .fig}
@fig:ch03-cls-adaptive-overfit
:::
:::
:::

::: {.slide title="假设类上的一致收敛"}
[统计学习理论]{.kicker}

::: {.cols .vc}
::: {.col}
因为训练出的模型 $f_{\mathcal{S}} \in \mathcal{F}$ 依赖训练集 $\mathcal{S}$，要证成 $\epsilon(f_{\mathcal{S}})$，需同时约束*全部* $f \in \mathcal{F}$ 的最坏差距（**一致收敛**）：

$$\sup_{f \in \mathcal{F}} \big|\epsilon_{\mathcal{S}}(f) - \epsilon(f)\big|$$

- **有限假设类（$|\mathcal{F}| < \infty$）：** 经 $k = |\mathcal{F}|$ 的并界，以 $\ge 1 - \delta$ 的概率对所有 $f \in \mathcal{F}$：
  $$\epsilon(f) \le \epsilon_{\mathcal{S}}(f) + \sqrt{\frac{\log(2|\mathcal{F}|/\delta)}{2n}}$$
:::

::: {.col .fig}
@fig:ch03-cls-uniform-conv
:::
:::
:::

::: {.slide title="从无限函数类到有限标注"}
[为何记忆器失败而线性模型泛化]{.kicker}

::: {.cols .vc}
::: {.col}
若 $|\mathcal{F}| = \infty$ 呢？比如 $\mathbb{R}^d$ 上的连续线性半空间 $f(\mathbf{x}) = \operatorname{sign}(\mathbf{w}^\top\mathbf{x} + b)$？

- **$n$ 个点上的有限二分：** 在任意 $n$ 个点 $\mathbf{x}^{(1)}, \ldots, \mathbf{x}^{(n)}$ 上，二元 $\pm 1$ 标注至多 $2^n$ 种（Vapnik & Chervonenkis, 1971）。
- **打散与 VC 维：** 若 $\mathcal{F}$ 能实现 $m$ 个点上的全部 $2^m$ 种二元标注，就称它**打散**这组点；**VC 维** $v = \mathrm{VC}(\mathcal{F})$ 是 $\mathcal{F}$ 能打散的最大 $m$（无约束记忆器 $v = \infty$）。
:::

::: {.col .fig .big}
@fig:ch03-cls-dichotomies
:::
:::
:::

::: {.slide title="平面中的打散：直线 VC 维为 3"}
[VC 维的几何直觉]{.kicker}

考虑 $\mathbb{R}^2$ 中的定向线性半平面 $f(\mathbf{x}) = \operatorname{sign}(w_1 x_1 + w_2 x_2 + b)$：

![](../img/mdl-clf-shattering.svg){.nostretch width=78% fig-align="center"}

- **$\mathrm{VC} \ge 3$（左）：** $\mathbb{R}^2$ 中任意 $3$ 个不共线的点都能被直线以全部 $2^3 = 8$ 种方式划分。
- **$\mathrm{VC} < 4$（中、右）：** $\mathbb{R}^2$ 中*没有* $4$ 个点能被打散。若 $4$ 个点构成凸四边形（中），直线无法分开对角的顶点（`+` 对 `-`）；若一点在其余三点的三角形内（右），包含三个顶点的半平面必然包含内部点。故 $\mathrm{VC} = 3$。
:::

::: {.slide title="d 维空间中线性分类器的 VC 维"}
[容量：不要盲目数参数]{.kicker}

::: {.cols .vc}
::: {.col}
在 $\mathbb{R}^d$ 中，线性半空间 $f(\mathbf{x}) = \operatorname{sign}(\mathbf{w}^\top\mathbf{x} + b)$ 有精确的 VC 维：

$$\mathrm{VC}\big(\text{linear halfspaces in }\mathbb{R}^d\big) = d + 1$$

- **下界（$v \ge d + 1$）：** 原点 $\mathbf{0}$ 与 $d$ 个标准基向量 $\mathbf{e}_1, \ldots, \mathbf{e}_d$ 能被独立打散。
- **上界（$v \le d + 1$，Radon 定理）：** 任意 $d + 2$ 个升维点 $[\mathbf{x}_i, 1] \in \mathbb{R}^{d+1}$ 线性相关，分成两个子集，其相交的凸包无法被任何超平面分离。
- **VC $\neq$ 参数量：** $f_\omega(x) = \operatorname{sign}(\sin(\omega x))$ 只有 $1$ 个参数，但 $v = \infty$。
:::

::: {.col .fig}
@fig:ch03-cls-radon-vc
:::
:::
:::

::: {.slide title="Sauer 引理与 VC 泛化界"}
[二分的多项式增长]{.kicker}

::: {.cols .vc}
::: {.col}
为什么有限的 VC 维 $v < \infty$ 能保证一致收敛？

- **Sauer–Shelah 引理：** 对 $n \ge v$，$\mathcal{F}$ 在*任意* $n$ 个点上能诱导的不同二元标注数以 $\sum_{i=0}^v \binom{n}{i} \le (en/v)^v = O(n^v)$ 为界，而非 $2^n$。
- **VC 泛化界：** 以 $\ge 1 - \delta$ 的概率，对**每个** $f \in \mathcal{F}$ 同时成立：
  $$\epsilon(f) \;\le\; \epsilon_{\mathcal{S}}(f) + c\sqrt{\frac{v + \log(1/\delta)}{n}}$$
:::

::: {.col .fig}
@fig:ch03-cls-sauer-growth
:::
:::
:::

::: {.slide title="VC 理论在深度学习中的强项与局限"}
[免分布的松界 vs. 留出评估]{.kicker}

::: {.cols .vc}
::: {.col}
VC 界对 Fashion-MNIST——以及对深度网络——说了什么？

- **为何线性模型无法记忆（$n \gg d$）：** 对单个半空间，$d = 784, v = 785, n = 60{,}000$，$\sqrt{v/n} \approx 0.114$ 在常数 $c$ 之内约束*任何*分布下的差距（实测差距更紧，约 $0.01$）。
- **对深度网络的空洞：** 过参数化的网络能在 $n$ 个点上拟合随机标签（$v \ge n, \sqrt{v/n} \ge 1$），所以深度学习里锐利的证书要**训练之后**靠未触碰的留出测试集给出（$n = 10{,}000$ 时 $\pm 0.7\%$）。
:::

::: {.col .fig .big}
@fig:ch03-cls-vc-vs-heldout
:::
:::
:::

::: {.slide title="概念自查：样本量、零错误与 VC 理论"}
[概念自查]{.kicker}

用三个问题检验你对测试集统计与 VC 理论的掌握：

1. **置信半径减半：** 最坏情形（$\epsilon = 1/2$）下，要保证 $95\%$ 置信半径至多 $\pm 0.5$ 个百分点（$t = 0.005$），正态近似与 Hoeffding 不等式各需多少测试样本 $n$？
2. **零测试错误的"三倍法则"（练习 2）：** 若分类器在 $n = 100$ 的测试集上**零错误**，为什么代入的正态区间 $0 \pm 0$ 有误导性？总体误差 $\epsilon$ 满足什么条件时 $(1 - \epsilon)^n \le e^{-n\epsilon} \le 0.05$ 成立？
3. **二次决策边界：** 平面 $\mathbb{R}^2$ 上二次分类器 $f(\mathbf{x}) = \operatorname{sign}(w_0 + w_1 x_1 + w_2 x_2 + w_3 x_1^2 + w_4 x_1 x_2 + w_5 x_2^2)$ 的 VC 维是多少？

::: {.d2l-note .fragment .fade-up}
**答案：** **(1)** 半径从 $0.01$ 减到 $0.005$ 使 $n$ 乘 $4$：正态需 $(1.96 \times 0.5 / 0.005)^2 = 38{,}416$ 个样本；Hoeffding 需 $\log(40)/(2 \times 0.005^2) \approx 73{,}778$。**(2)** 观测到 $0$ 个错误时，代入的方差为零；解 $e^{-n\epsilon} \le 0.05$ $\iff$ $\epsilon \ge \frac{\log 20}{n} \approx \frac{3}{n}$，得**$[0,\; 3/n]$ 三倍法则**（$n = 100$ 时为 $[0, 3\%]$，比 Hoeffding 的 $O(1/\sqrt{n})$ 界约 $13.6\%$ 更紧）。**(3)** 它是 $5$ 维升维特征映射 $\phi(x_1, x_2) = (x_1, x_2, x_1^2, x_1 x_2, x_2^2)$ 加偏置 $w_0$ 上的线性半空间，故 $\mathrm{VC} = 5 + 1 = 6$。
:::
:::

::: {.slide title="小结：分类中的泛化保证"}
[本节小结]{.kicker}

| 情形 / 设定 | 误差界 / 半径（$95\%$ 置信，$\delta = 0.05$） | 伸缩律与实践教训 |
|:--|:--|:--|
| **单个固定模型（正态 CLT）** | $\big|\epsilon_{\mathcal{D}}(f) - \epsilon(f)\big| \le 1.96\sqrt{\epsilon(1-\epsilon)/n} \le 0.98/\sqrt{n}$ | Fashion-MNIST 上 $\pm 0.7\%$（$n = 10\text{k}$）；最坏 $\pm 1\%$ 需 $n \ge 9{,}604$ |
| **单个固定模型（Hoeffding）** | $\big|\epsilon_{\mathcal{D}}(f) - \epsilon(f)\big| \le \sqrt{\log(2/\delta)/(2n)}$ | 对所有 $n, \epsilon \in [0, 1]$ 精确；$\pm 1\%$ 需 $n \ge 18{,}445$（约为正态 $n$ 的 $2\times$） |
| **$k$ 个固定模型之最优（并界）** | $\max_{1\le j\le k}\big|\epsilon_{\mathcal{D}}(f_j) - \epsilon(f_j)\big| \le \sqrt{\log(2k/\delta)/(2n)}$ | 按 $\sqrt{\log k}$ 缓慢增长；$10\text{k}$ 个公平掷币猜测者之最优达 $\approx 0.56$ |
| **自适应测试集复用** | 打破并界（$O(n)$ 次查询即可过拟合） | $1\text{k}$ 个过滤后猜测者的多数投票达 $\sim 0.70$；只在验证切分上调参 |
| **有限假设类 $\mathcal{F}$** | $\sup_{f\in\mathcal{F}}\big|\epsilon_{\mathcal{S}}(f) - \epsilon(f)\big| \le \sqrt{\log(2|\mathcal{F}|/\delta)/(2n)}$ | 跨全部 $f \in \mathcal{F}$ 一致收敛，含训练出的 $f_{\mathcal{S}}$ |
| **VC 维 $v = \mathrm{VC}(\mathcal{F})$** | $\epsilon(f) \le \epsilon_{\mathcal{S}}(f) + c\sqrt{(v + \log(1/\delta))/n}$ | $\mathbb{R}^d$ 中线性分类器 $v = d + 1$；记忆器 $v = \infty$；对深度网络空洞 |
:::
