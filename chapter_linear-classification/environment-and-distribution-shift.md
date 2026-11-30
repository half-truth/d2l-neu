```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 环境与分布偏移
:label:`sec_environment-and-distribution-shift`

:numref:`chap_classification_generalization` 中的每一条保证都建立在同一个安静的假设上：部署数据与我们的训练、测试集抽自完全相同的分布。真实世界里，这个假设不断被打破。扫描仪与相机升级换代，季节性流感一夜之间改变疾病患病率，地方俚语在演化；更糟的是，部署模型*本身*就可能促使总体改变行为。假设一家银行从历史记录里发现穿牛津鞋的贷款申请人比穿运动鞋的更常按时还款，于是部署一个"批准牛津鞋、拒绝运动鞋"的分类器；几周之内，每个申请人都穿上了牛津鞋，而潜在的违约率纹丝不动——这是*古德哈特定律*（Goodhart's law）的教科书式例子（当一项统计相关成为决策目标时，它就不再是一个有效的相关）。

本节研究如何在*源分布*（source distribution）$p_S(\mathbf{x}, y)$（我们有带标签的训练数据）与*目标分布*（target distribution）$p_T(\mathbf{x}, y)$（只观测到无标签的部署输入 $\mathbf{x}$）之间检测并修正分布偏移。我们按联合分布中保持不变的那个因子组织三种经典的被动偏移类型，推导并实现*重要性加权的协变量偏移修正*与*基于混淆矩阵的标签偏移修正*，最后以概念偏移与反馈回路收尾。

```{.python .input #environment-and-distribution-shift-a-two-dimensional-example-1}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #environment-and-distribution-shift-a-two-dimensional-example-1}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #environment-and-distribution-shift-a-two-dimensional-example-1}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #environment-and-distribution-shift-a-two-dimensional-example-1}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

## 分布偏移的类型

若没有*某种*连接 $p_S(\mathbf{x}, y)$ 与 $p_T(\mathbf{x}, y)$ 的结构假设，适应无标签的目标域在数学上是不可能的：若 $p_T(\mathbf{x}) = p_S(\mathbf{x})$ 保持不变，而猫和狗的标签一夜之间悄悄对调（$p_T(y = \textrm{cat} \mid \mathbf{x}) = p_S(y = \textrm{dog} \mid \mathbf{x})$），任何只看无标签目标图像的算法都永远无法检测到这次对调。

每个联合分布都有两种分解方式：

$$p(\mathbf{x}, y) = p(\mathbf{x})\, p(y \mid \mathbf{x}) = p(y)\, p(\mathbf{x} \mid y).$$

固定一个条件因子不变而让边缘漂移，即定义了分布偏移的三种经典形态（:numref:`fig_mdl-clf-shift-types`）：

| 偏移形态 | 变化的是什么 | 不变的是什么 | 天然的因果场景 |
|:--|:--|:--|:--|
| **协变量偏移** | $p(\mathbf{x})$ | $p(y \mid \mathbf{x})$ | 特征 $\mathbf{x}$ 导致标签 $y$ |
| **标签偏移** | $p(y)$ | $p(\mathbf{x} \mid y)$ | 标签 $y$ 导致特征 $\mathbf{x}$ |
| **概念偏移** | $p(y \mid \mathbf{x})$ | 常有 $p(\mathbf{x})$ | 标签定义随时间或空间漂移 |

![一维输入 $x$、两个类别时分布偏移的三种形态（上：源 $p_S$；下：目标 $p_T$；虚线：最优决策边界）。协变量偏移移动 $p(x)$ 而保持 $p(y \mid x)$ 与真实边界不动；标签偏移改变类先验 $p(y)$ 而保持 $p(x \mid y)$ 不变（把贝叶斯边界推向更稀少的类）；概念偏移直接改变 $p(y \mid x)$。](../img/mdl-clf-shift-types.svg)
:label:`fig_mdl-clf-shift-types`

### 协变量偏移、标签偏移与概念偏移

1. **协变量偏移（$p(y \mid \mathbf{x})$ 不变）：** 只要 $\mathbf{x}$ 导致 $y$，便是自然情形。假设我们在真实照片上训练猫狗分类器（:numref:`fig_cat-dog-train`），却部署到卡通图上（:numref:`fig_cat-dog-test`）。卡通猫仍然是猫（$p(y \mid \mathbf{x})$ 不变），但边缘输入分布 $p(\mathbf{x})$ 已漂移到像素空间的新区域。即便真实的贝叶斯边界没有移动，拟合到源照片上的误设或容量受限的模型会把准确率集中在 $p_S(\mathbf{x})$ 密集之处，并在 $p_T(\mathbf{x})$ 所在之处惨败。
2. **标签偏移（$p(\mathbf{x} \mid y)$ 不变）：** 只要 $y$ 导致 $\mathbf{x}$，便是自然情形：例如疾病导致症状，于是流感流行期间 $p(y)$ 的患病率激增，而流感病人的症状分布 $p(\mathbf{x} \mid y)$ 保持不变。由贝叶斯定理，$p(y \mid \mathbf{x}) \propto p(\mathbf{x} \mid y)\,p(y)$，故类先验的偏移会移动最优决策边界。修正标签偏移只需估计 $q$ 个类先验比值，而非 $\mathbf{x}$ 上的高维密度比值。
3. **概念偏移（$p(y \mid \mathbf{x})$ 改变）：** 标签本身的含义随地域或时间改变，无论是美国各县对软饮料的叫法之别（:numref:`fig_popvssoda`）、不断演化的诊断标准，还是季节性的购物意向。

![猫狗分类的源训练图像：照片（图：Lafeez Hossain / 500px / Getty Images; ilkermetinkursova / iStock / Getty Images Plus; GlobalP / iStock / Getty Images Plus; Musthafa Aboobakuru / 500px / Getty Images）。](../img/cat-dog-train.png)
:label:`fig_cat-dog-train`

![猫狗分类的目标部署图像：卡通图（图：SIBAS_minich / iStock / Getty Images Plus; Ghrzuzudu / iStock / Getty Images Plus; id-work / DigitalVision Vectors / Getty Images; Yime / iStock / Getty Images Plus）。](../img/cat-dog-test.png)
:label:`fig_cat-dog-test`

![地理性的概念偏移：美国各县"甜味碳酸饮料"最常见的叫法（"pop"、"soda" 或 "coke"）（CC-BY: Alan McConchie, PopVsSoda.com）。](../img/popvssoda.png)
:label:`fig_popvssoda`

## 协变量偏移修正
:label:`subsec_covariate-shift-correction`

### 重要性权重

部署时我们想最小化*目标风险*（target risk）$R_T[f] = \mathbb{E}_{(\mathbf{x}, y) \sim p_T}[l(f(\mathbf{x}), y)]$。在协变量偏移下（$p_T(y \mid \mathbf{x}) = p_S(y \mid \mathbf{x}) = p(y \mid \mathbf{x})$），只要源的支撑覆盖目标（凡 $p_T(\mathbf{x}) > 0$ 处皆有 $p_S(\mathbf{x}) > 0$），对 $p_S(\mathbf{x})$ 乘除便可把目标风险改写成*源*分布上的期望 :cite:`Shimodaira.2000`：

$$
\begin{aligned}
R_T[f] &= \sum_{y} \int l(f(\mathbf{x}), y)\, p(y \mid \mathbf{x})\, p_T(\mathbf{x}) \;d\mathbf{x} \\
&= \sum_{y} \int l(f(\mathbf{x}), y)\, p(y \mid \mathbf{x})\, p_S(\mathbf{x})\, \frac{p_T(\mathbf{x})}{p_S(\mathbf{x})} \;d\mathbf{x} \\
&= \mathbb{E}_{(\mathbf{x}, y) \sim p_S}\left[\beta(\mathbf{x})\, l(f(\mathbf{x}), y)\right],
\end{aligned}
$$
:eqlabel:`eq_covariate-shift-identity`

其中 $\beta(\mathbf{x}) = p_T(\mathbf{x}) / p_S(\mathbf{x})$ 是输入 $\mathbf{x}$ 的*重要性权重*（importance weight）。在我们的 $n$ 个带标签源样本上近似 :eqref:`eq_covariate-shift-identity`，得*加权经验风险最小化*：

$$
\begin{aligned}
\mathop{\mathrm{minimize}}_f \; &\frac{1}{n} \sum_{i=1}^n \beta_i\, l(f(\mathbf{x}^{(i)}), y^{(i)}), \\
\textrm{where } &\beta_i = \frac{p_T(\mathbf{x}^{(i)})}{p_S(\mathbf{x}^{(i)})}.
\end{aligned}
$$
:eqlabel:`eq_weighted-empirical-risk-min`

注意为什么*支撑重叠*（凡 $p_T(\mathbf{x}) > 0$ 处皆有 $p_S(\mathbf{x}) > 0$）是不可妥协的：如果一家医疗创业公司从老年病人那里收集患病血样、却只从 20 岁的大学生那里收集健康对照样本，那么任何重加权都无法在 $p_S(\mathbf{x}) = 0$ 处凭空造出健康的老年对照。即便支撑重叠，极端的右尾比值（:numref:`fig_mdl-clf-density-ratio`）也会让少数几个点主导整个求和，使*有效样本量*（effective sample size）$n_{\textrm{eff}} = (\sum_i \beta_i)^2 / \sum_i \beta_i^2$ 崩塌；把权重在 $\min(\beta_i, c)$ 处截断，用一小条偏倚换一个 $n_{\textrm{eff}}$ 的大幅提升。

![源密度 $p_S = \mathcal{N}(0, 1)$、偏移后的目标密度 $p_T = \mathcal{N}(2, 1)$（上），以及由此得到的重要性权重 $\beta(x_1) = p_T(x_1)/p_S(x_1) = e^{2x_1 - 2}$（对数尺度，截断阈值 $c = 5$）（下）。](../img/mdl-clf-density-ratio.svg)
:label:`fig_mdl-clf-density-ratio`

### 用域分类器估计权重

不分别估计高维密度 $p_S$ 与 $p_T$，如何估计 $\beta(\mathbf{x}) = p_T(\mathbf{x}) / p_S(\mathbf{x})$？把 $n$ 个源输入（赋域标签 $z = 0$）与 $m$ 个无标签目标输入（赋域标签 $z = 1$）合并起来，训练一个二元逻辑回归*域分类器*（domain classifier）$P(z = 1 \mid \mathbf{x}) = \sigma(h(\mathbf{x}))$，其 logit 为 $h(\mathbf{x})$。由贝叶斯定理，

$$
\begin{aligned}
\frac{P(z = 1 \mid \mathbf{x})}{P(z = 0 \mid \mathbf{x})} &= \frac{m}{n}\,\frac{p_T(\mathbf{x})}{p_S(\mathbf{x})} = \exp(h(\mathbf{x})), \\
\textrm{so} \quad \beta(\mathbf{x}) &= \frac{n}{m}\exp(h(\mathbf{x})).
\end{aligned}
$$

丢掉常数因子 $n/m$（它只缩放目标而不移动最小化子），直接给每个源样本赋权 $\beta_i = \exp(h(\mathbf{x}^{(i)}))$（或 $\min(\exp(h(\mathbf{x}^{(i)})), c)$）即可。

域分类器还有第二个用途：它告诉我们是否存在需要修正的偏移。若 $p_T(\mathbf{x}) = p_S(\mathbf{x})$，没有任何东西能把源输入与目标输入分开，在它没训练过的合并输入上域分类器只能停在随机水平（$n = m$ 时为 $1/2$）。因此明显高于随机的准确率就是输入已发生偏移的证据。这一检查被称为*分类器二样本检验*（classifier two-sample test）:cite:`Lopez-Paz.Oquab.2017`。标签偏移还有更便宜的检查：把部署的分类器跑在无标签的目标输入上，比较它对每个类别的预测频率与源验证数据上的频率是否一致。部署的系统应同时盯着这两个数，因为偏移必须先被察觉才能被修正。

### 一个二维示例

来看域分类器重加权如何在二维问题上拯救线性分类器：$p_S = \mathcal{N}(\mathbf{0}, \mathbf{I}_2)$、$p_T = \mathcal{N}((2, 0)^\top, \mathbf{I}_2)$，真实标签为 $y = \mathbf{1}(x_2 > \frac{1}{2}x_1^2 - 1)$。由于真实的抛物线边界向上弯曲，$(0, 0)$ 附近最好的线性边界几乎水平，在 $(2, 0)$ 附近则惨败。生成 $n = 1{,}000$ 个源点与 $1{,}000$ 个目标点，拟合逻辑域分类器 $h(\mathbf{x})$ 估计 $\beta_i = \exp(h(\mathbf{x}^{(i)}))$，再比较无加权、重要性加权与截断（$c = 5$）的逻辑回归：

```{.python .input #environment-and-distribution-shift-covariate-shift-correction-1}
rng = np.random.default_rng()
n = 1000
X_src = rng.normal(0, 1, (n, 2))            # source p_S: centered at (0, 0)
X_tgt = rng.normal(0, 1, (n, 2)) + [2, 0]   # target p_T: centered at (2, 0)
label = lambda X: (X[:, 1] > 0.5 * X[:, 0]**2 - 1).astype(float)
y_src, y_tgt = label(X_src), label(X_tgt)   # one labeling rule for both
```

我们唯一的学习原语是经梯度下降训练的加权逻辑回归。由 :numref:`subsec_softmax_and_derivatives`，交叉熵对 logit 的梯度是残差 $\sigma(\mathbf{w}^\top \mathbf{x} + b) - y$，所以给样本 $i$ 赋权 $\beta_i$ 只是把它的残差乘以 $\beta_i$。

```{.python .input #environment-and-distribution-shift-a-two-dimensional-example-2}
def fit_logreg(X, y, weights=None, lr=0.1, steps=2000):
    """Logistic regression by gradient descent on the weighted mean loss."""
    w, b = np.zeros(X.shape[1]), 0.0
    v = np.ones(len(y)) if weights is None else weights / weights.mean()
    for _ in range(steps):
        r = v * (1 / (1 + np.exp(-(X @ w + b))) - y)   # weighted error
        w -= lr * X.T @ r / len(y)
        b -= lr * r.mean()
    return w, b
```

首先，合并 `X_src`（域标签 $z = 0$）与 `X_tgt`（$z = 1$），经 `fit_logreg` 训练域分类器 `(w_h, b_h)`；把学到的 logit $h(\mathbf{x})$ 与解析的高斯对数比 $2x_1 - 2$ 比较；检查得到的源重要性权重 `beta` 与其有效样本量 `ess`。最后几行抽取新的源与目标输入，测量域分类器区分它们的频率：

```{.python .input #environment-and-distribution-shift-covariate-shift-correction-2}
z = np.concatenate([np.zeros(n), np.ones(n)])      # domain label: 1 = target
w_h, b_h = fit_logreg(np.concatenate([X_src, X_tgt]), z)
beta = np.exp(X_src @ w_h + b_h)                   # weights of source examples
ess = lambda v: v.sum()**2 / (v**2).sum()          # effective sample size
print(f'learned h(x) = {w_h[0]:.2f} x1 {w_h[1]:+.2f} x2 {b_h:+.2f}'
      f'   (true log-ratio: 2 x1 - 2)')
print(f'largest weight: {beta.max():.0f}; effective sample size: '
      f'{ess(beta):.0f} of {n}, {ess(np.minimum(beta, 5)):.0f} if clipped at 5')
X_out = np.concatenate([rng.normal(0, 1, (n, 2)),          # fresh source and
                        rng.normal(0, 1, (n, 2)) + [2, 0]])  # target inputs
print(f'domain classifier accuracy on held-out inputs: '
      f'{((X_out @ w_h + b_h > 0) == (z == 1)).mean():.2f} (chance: 0.50)')
```

在新输入上，域分类器以约 $0.84$ 的准确率把源与目标分开，随机水平为 $0.50$，说明这个偏移容易检测。没有分类器能做得更好：两个高斯只在 $x_1$ 的均值上不同，最好的规则是 $x_1 > 1$，其正确概率为 $\Phi(1) \approx 0.84$，$\Phi$ 是标准正态分布函数。

接下来，在带标签的源数据 `(X_src, y_src)` 上按三种加权方案（`'unweighted'`、原始重要性权重 `'weighted'`、以及 $5$ 处截断的 `'clipped'`）训练 `fit_logreg`，并在 `X_tgt` 与 `X_src` 上评估各分类器的准确率：

```{.python .input #environment-and-distribution-shift-covariate-shift-correction-3}
acc = lambda wb, X, y: ((X @ wb[0] + wb[1] > 0) == (y == 1)).mean()
models = {name: fit_logreg(X_src, y_src, v) for name, v in [
    ('unweighted', None), ('weighted', beta), ('clipped', np.minimum(beta, 5))]}
for name, wb in models.items():
    print(f'{name:10s}  target accuracy {acc(wb, X_tgt, y_tgt):.3f}'
          f'   source accuracy {acc(wb, X_src, y_src):.3f}')
print(f'always predicting the most common target class: '
      f'{max(y_tgt.mean(), 1 - y_tgt.mean()):.3f}')
```

为可视化重加权为何如此戏剧性地有效，我们把目标与源点云画在一起（每个源标记的面积按 `beta` 缩放），并叠加真实的抛物线 $x_2 = \frac{1}{2}x_1^2 - 1$ 与 `'unweighted'`、`'weighted'` 两条线性决策边界：

```{.python .input #environment-and-distribution-shift-a-two-dimensional-example-3}
x1 = np.linspace(-2.5, 4.5, 50)
d2l.set_figsize((4.5, 3.5))
d2l.plt.scatter(*X_tgt.T, s=2, c='C1', label='target')
d2l.plt.scatter(*X_src.T, s=np.clip(beta, 0.2, 20), c='C0',
                label=r'source, area $\propto \beta$')
d2l.plt.plot(x1, 0.5 * x1**2 - 1, 'k--', label='true boundary')
for name, fmt in [('unweighted', 'C2'), ('weighted', 'C3')]:
    (w1, w2), b = models[name]
    d2l.plt.plot(x1, -(w1 * x1 + b) / w2, fmt, label=name)
d2l.plt.xlabel('$x_1$'), d2l.plt.ylabel('$x_2$'), d2l.plt.ylim(-3, 5)
d2l.plt.legend();
```


看结果：在偏移后的目标点云上，无加权训练只得约 $50\%$–$60\%$（比总猜多数类的约 $70\%$ 还差），而重要性重加权让线性决策边界沿抛物线的右臂倾斜，在*零*目标标签下把目标准确率抬到约 $95\%$。

由此得出"协变量偏移下总该重加权"的结论是错误的。重加权在这里有效，是因为直线无法追随抛物线：模型是误设的，不得不选择在哪里保持准确。一个灵活到能在源有数据的任何地方拟合 $p(y \mid \mathbf{x})$ 的模型则一无所获，因为加权与无加权的目标此时共享同一个最小化子 :cite:`Shimodaira.2000`。深度网络接近这种状态：一旦训练到低训练损失，重要性权重的作用便消退 :cite:`Byrd.Lipton.2019`；而且在真实偏移的 WILDS 集合上，为分布偏移设计的方法很少胜过朴素的经验风险最小化 :cite:`Koh.Sagawa.Marklund.ea.2021`。实践中，协变量偏移主要靠在更广的数据上训练、以及在少量带标签的目标样本上微调来处理。

## 标签偏移修正
:label:`subsec_label-shift-correction`

在标签偏移下（$p_T(\mathbf{x} \mid y) = p_S(\mathbf{x} \mid y)$ 而类别比例 $p_T(y) \neq p_S(y)$ 发生偏移），完全相同的重要性加权恒等式把类别 $y$ 的每个源样本按类先验比值 $\beta(y) = p_T(y) / p_S(y)$ 加权。由于 $p_S(y)$ 可由训练标签得知，唯一的挑战是从*无标签*的目标数据估计目标类别比例 $\mathbf{p}_T \in \mathbb{R}^q$。

### 经混淆矩阵估计目标比例

设 $\mathbf{C} \in \mathbb{R}^{q \times q}$ 为源分类器在 :numref:`sec_softmax_scratch` 中的按列归一化混淆矩阵，其元素 $C_{ij} = P_S(\hat{c} = i \mid y = j)$ 在带标签的源验证数据上估计。由于 $\hat{c}$ 只是 $\mathbf{x}$ 的函数，而 $p(\mathbf{x} \mid y)$ 在标签偏移下不变，$P_T(\hat{c} = i \mid y = j) = C_{ij}$ 在目标域上同样成立。由全概率公式，无标签目标输入上预测类别频率的向量 $\boldsymbol{\mu} \in \mathbb{R}^q$ 满足 :cite:`Saerens.Latinne.Decaestecker.2002,Lipton.Wang.Smola.2018`

$$
\begin{aligned}
\mu_i &= \sum_{j=1}^q P(\hat{c} = i \mid y = j)\, p_T(y = j) = \sum_{j=1}^q C_{ij}\, p_T(y = j), \\
\textrm{or} \quad \mathbf{C}\, \mathbf{p}_T &= \boldsymbol{\mu}.
\end{aligned}
$$
:eqlabel:`eq_label-shift-system`

只要 $\mathbf{C}$ 可逆（若分类器对每个类别的正确率过半，即 $C_{jj} > 1/2$，则必有可逆；见练习 :exref:`ex_environment-and-distribution-shift-label-shift-system`），解 $q \times q$ 线性方程组 $\hat{\mathbf{p}}_T = \mathbf{C}^{-1}\boldsymbol{\mu}$ 即可在不用一个目标标签的情况下恢复未知的目标类别比例。更进一步，若源分类器的概率近似源后验 $p_S(y \mid \mathbf{x})$（比 :numref:`sec_classification` 的最高类校准更强的要求），贝叶斯法则无需重训练即可把其预测立即适配到目标域：给每个类别的 logit 加上对数先验偏移 $\log(\hat{p}_T(y) / p_S(y))$。

让我们在 Fashion-MNIST 上测试混淆矩阵求逆与贝叶斯 logit 调整。先在均衡的训练切分上训练 `d2l.SoftmaxRegression`，收集其验证 logits `O`、标签 `y` 与预测类别 `pred = O.argmax(axis=1)`：

```{.python .input #environment-and-distribution-shift-label-shift-on-fashion-mnist}
data = d2l.FashionMNIST(batch_size=256)
model = d2l.SoftmaxRegression(num_outputs=10, lr=0.1)
trainer = d2l.Trainer(max_epochs=10)
trainer.board.display = False
trainer.fit(model, data)
O, y = [], []
for X, Y in data.val_dataloader():
    O.append(d2l.numpy(model(X)))
    y.append(d2l.numpy(Y))
O, y = np.concatenate(O), np.concatenate(y)
pred = O.argmax(axis=1)
```

接下来，把 $10{,}000$ 个验证样本随机分成 $5{,}000$ 张图像的源验证集 `src`（用于估计按列归一化的 $10 \times 10$ 混淆矩阵 `C`）与目标池 `pool`；从后者抽取倾斜的目标集 `tgt`，其中 $50\%$ 的服装是衬衫（$400$ 件衬衫、其余各类各 $45$ 件），然后从无标签的目标预测频率 `mu` 解 `p_hat = np.linalg.solve(C, mu)`：

```{.python .input #environment-and-distribution-shift-label-shift-on-fashion-mnist-2}
perm = rng.permutation(len(y))
src, pool = perm[:5000], perm[5000:]  # Source validation set; target pool
C = np.zeros((10, 10))
np.add.at(C, (pred[src], y[src]), 1)  # The confusion matrix of the source
C /= C.sum(axis=0, keepdims=True)     # Each column sums to 1
counts = np.full(10, 45)
counts[6] = 400                       # Half of the target images are shirts
p_T = counts / counts.sum()
tgt = np.concatenate([rng.choice(pool[y[pool] == j], counts[j], replace=False)
                      for j in range(10)])
mu = np.bincount(pred[tgt], minlength=10) / len(tgt)  # Needs no labels
p_hat = np.linalg.solve(C, mu)
for j, name in enumerate(data.text_labels(range(10))):
    print(f'{name:10s} true {p_T[j]:.2f}, predicted {mu[j]:.3f}, '
          f'estimated {p_hat[j]:.3f}')
```

最后，通过把对数先验偏移 `log_w = np.log(np.maximum(p_hat, 1e-6) / 0.1)` 加到目标 logits `O[tgt]` 上，让分类器的预测适配估计出的目标分布，并比较调整前后的目标准确率：

```{.python .input #environment-and-distribution-shift-label-shift-on-fashion-mnist-3}
log_w = np.log(np.maximum(p_hat, 1e-6) / 0.1)  # log p_T(y) - log p_S(y)
accuracy = lambda O: (O.argmax(axis=1) == y[tgt]).mean()
print(f'target accuracy: {accuracy(O[tgt]):.3f} as trained, '
      f'{accuracy(O[tgt] + log_w):.3f} adapted to the estimated proportions')
```


尽管原始分类器只对约 $20\%$–$40\%$ 的目标图像预测"衬衫"（把其余泼进了相似的上装），$\mathbf{C}^{-1}\boldsymbol{\mu}$ 解开了这场混乱，恢复出接近真实值 $0.50$ 的衬衫比例（通常误差百分之几，偶尔差近十分之一）；往 logits 上加 $\log(\hat{\mathbf{p}}_T / 0.1)$ 在零目标标签、零梯度步的情况下把目标准确率抬升约 5 到 15 个百分点。

## 概念偏移与反馈

当*概念偏移*改变 $p(y \mid \mathbf{x})$ 本身时，历史标签已经过时，对旧数据做任何重要性重加权都教不会新的标注规则；在少量新标注样本的细流上持续监视，并周期性微调或重训练，是必不可少的。

当模型的预测触发*重塑未来训练数据的行动*时（*执行性预测*（performative prediction）与*反馈回路*），需要更加小心。在预测式警务中（:numref:`fig_mdl-clf-feedback-loop`），向预测犯罪率高的社区加派巡逻，导致那里记录到更多事件；把这些有偏的逮捕记录喂回下一轮训练，又在失控的回路中强化了预测。打破或审计这类回路需要随机化探索或独立的数据采集，从被动监督学习跨入*强化学习*（:numref:`chap_reinforcement_learning`）。

![预测式警务中失控的反馈回路：模型预测指导巡逻分配，巡逻的存在决定事件在哪里被观测到，记录的事件又成为下一份训练数据集。](../img/mdl-clf-feedback-loop.svg)
:label:`fig_mdl-clf-feedback-loop`

## 小结

适应一个无标签的部署环境，若没有连接源 $p_S(\mathbf{x}, y)$ 与目标 $p_T(\mathbf{x}, y)$ 的结构不变性是不可能的；这些不变性可分解为协变量偏移（$p(y \mid \mathbf{x})$ 不动而 $p(\mathbf{x})$ 漂移）、标签偏移（$p(\mathbf{x} \mid y)$ 不动而 $p(y)$ 漂移）或概念偏移（$p(y \mid \mathbf{x})$ 漂移）。在支撑重叠的协变量偏移下，用 $\beta(\mathbf{x}) = p_T(\mathbf{x})/p_S(\mathbf{x}) \propto \exp(h(\mathbf{x}))$（由区分源与无标签目标输入的逻辑域分类器估计）为源损失加权，可使误设的模型对齐目标风险。在标签偏移下，经 $\hat{\mathbf{p}}_T = \mathbf{C}^{-1}\boldsymbol{\mu}$ 求逆源混淆矩阵，可从无标签的目标预测恢复目标类别比例，并直接给校准的 logits 加 $\log(\hat{\mathbf{p}}_T/\mathbf{p}_S)$ 完成适配。当概念偏移或决策驱动的反馈回路改变环境本身时，被动的重加权不再足够：部署的系统需要新鲜的目标标签与独立的探索。

## 练习

1. **缺失的支撑。** 设 $p_S(\mathbf{x}) = 0$ 在输入的某个区域 $\mathcal{A}$ 上，而该区域在目标下的概率 $\pi > 0$；$\mathcal{A}$ 之外处处 $p_S(\mathbf{x}) > 0$。在 $\mathcal{A}$ 之外定义 $\beta(\mathbf{x}) = p_T(\mathbf{x})/p_S(\mathbf{x})$。
    1. 证明加权的源风险 $\mathbb{E}_{(\mathbf{x}, y) \sim p_S}[\beta(\mathbf{x})\, l(f(\mathbf{x}), y)]$ 等于去掉 $\mathcal{A}$ 贡献之后的目标风险。把缺失的项写成 $\pi$ 乘以一个条件期望。
    1. 解释为什么对源样本的任何赋权都无法恢复缺失的项。构造两个在 $\mathcal{A}$ 之外一致、加权源风险相同而目标风险不同的模型。

1. [code] **重加权何时失效。** :numref:`subsec_covariate-shift-correction` 的代码（`fit_logreg`、`X_src`、`X_tgt`、`label`）把目标均值放在 $(2, 0)$。把目标均值沿 $(s, 0)$ 扫过 $s \in \{0, 0.5, 1, 2, 3, 4, 6\}$，保持 $n = 1000$ 与标注规则不变。
    1. 对每个 $s$，报告域分类器 $h$ 在留出的合并数据上的准确率，并用偏移的可检测性解释它随 $s$ 的增长。
    1. 对每个 $s$，记录无加权、加权、截断（$c = 5$）模型的目标准确率，以及永远预测最常见目标类的准确率。解释为什么在大的 $s$ 处，仅凭目标准确率无法判断重加权是否奏效。
   :exlabel:`ex_environment-and-distribution-shift-when-reweighting-fails`

1. **标签偏移方程组。** 设 $\mathbf{C}$ 为 :eqref:`eq_label-shift-system` 的按列归一化混淆矩阵。
    1. 证明只要每个类别 $j$ 满足 $C_{jj} > \frac{1}{2}$，$\mathbf{C}$ 就可逆。提示：设某 $\mathbf{v} \neq \mathbf{0}$ 使 $\mathbf{v}^\top \mathbf{C} = \mathbf{0}$，看 $|v_j|$ 最大的那一列，并利用该列和为 1。
    1. 举一个使 $\mathbf{C}$ 奇异的分类器的例子，并描述此时 $\boldsymbol{\mu}$ 仍能揭示 $\mathbf{p}_T$ 的哪些信息。
    1. 对两个类别，证明预测为阳性的比例 $\mu_1$ 上的误差 $\delta$ 会把估计的阳性比例改变 $\delta/(C_{11} - C_{10})$。用从 $m$ 个目标输入估计比例的标准误差 $\sqrt{\mu_1 (1 - \mu_1)/m}$，求筛查例子为使估计的病患比例标准误差达 0.01 需要多少个目标输入。对同一总体上 $C_{11} = 0.6$、$C_{10} = 0.4$ 的较弱测试重复计算。
   :exlabel:`ex_environment-and-distribution-shift-label-shift-system`


1. [code] **学到的权重与真实权重。** ● 复用练习 :exref:`ex_environment-and-distribution-shift-when-reweighting-fails` 对目标均值 $(s, 0)$ 的扫描。
    1. 推导真实对数比 $\log(p_T(\mathbf{x})/p_S(\mathbf{x}))$ 关于 $s$ 的表达式，并在每个 $s$ 处与学到的 $h$ 比较。解释为什么域分类器在大的 $s$ 处能达到高准确率，而 $h$ 远离真实对数比。
    1. 证明在源分布下真实权重满足 $\mathbb{E}[\beta(\mathbf{x})] = 1$ 与 $\mathbb{E}[\beta(\mathbf{x})^2] = e^{s^2}$，从而 $n$ 大时其有效样本量约为 $n e^{-s^2}$。对 $n = 1000$ 与 $s = 1, 2, 3$ 求值。
    1. 对每个 $s$，在真实源样本上计算真实权重与学到的权重的有效样本量。解释为什么在 $s = 2$ 时样本值通常远大于 $1000\, e^{-4} \approx 18$，以及这对"仅凭样本判断重加权拟合的可靠性"意味着什么。$c = 5$ 的截断能修复短缺吗？
   :exlabel:`ex_environment-and-distribution-shift-learned-true-weights`

1. **从无标签数据看偏移假设。** ● 在一个二元源域中，$p_S(y = 1) = p_S(y = 0) = \frac{1}{2}$，标量输入满足 $x \mid y = 1 \sim \mathcal{N}(1, 1)$ 与 $x \mid y = 0 \sim \mathcal{N}(-1, 1)$。于是 $p_S(y = 1 \mid x) = 1/(1 + \exp(-2x))$。无标签的目标输入服从混合分布

   $$p_T(x) = 0.8\, \mathcal{N}(x; 1, 1) + 0.2\, \mathcal{N}(x; -1, 1).$$

    1. 假设标签偏移。给出 $p_T(y = 1)$ 与贝叶斯最优目标分类器在 $x$ 上的阈值。
    1. 改为假设具有同一 $p_T(x)$ 的协变量偏移。数值计算 $p_T(y = 1)$ 并给出贝叶斯最优阈值。
    1. 用你的结果解释：为什么对无标签目标样本的任何统计量都无法判定本节的两种修正中哪一种适用。


[Discussions](https://d2l.discourse.group/t/105)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §3.6]{.kicker}

环境与分布偏移：协变量、标签与概念偏移<br>**联合分解 · 协变量偏移 · 密度比重要性加权 · 域分类器 · 标签偏移求逆 · 反馈回路**
:::
:::

::: {.slide title="当高测试准确率在部署中崩坏"}
[部署鸿沟]{.kicker}

§{chap_classification_generalization} 的每条统计保证都假设部署数据与我们的训练、测试切分来自完全相同的分布 $p_S(\mathbf{x}, y)$。实践中，部署分布 $p_T(\mathbf{x}, y)$ 不断漂移：

::: {.cols .vc}
::: {.col}
![](../img/cat-dog-train.png){.nostretch width=100%}
:::

::: {.col}
![](../img/cat-dog-test.png){.nostretch width=100%}
:::
:::

- **被动与主动偏移：** 相机与医院扫描仪升级（照片 $\to$ 卡通），季节性流行病一夜改变患病率，部署的决策规则还会触发策略性的人类适应（*古德哈特定律*：给牛津鞋放贷导致申请人换鞋，而违约风险并未下降）。
:::

::: {.slide title="为什么无标签的适应需要不变性假设"}
[无假设迁移的不可能性]{.kicker}

::: {.cols .vc}
::: {.col}
部署时，我们观测到带标签的**源**样本 $\{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^n \sim p_S(\mathbf{x}, y)$ 与**无标签目标**输入 $\{\tilde{\mathbf{x}}^{(j)}\}_{j=1}^m \sim p_T(\mathbf{x})$：

- **对抗性标签对调的反例：** 设 $p_T(\mathbf{x}) = p_S(\mathbf{x})$，而条件标签一夜之间悄悄对调（$p_T(y = \text{cat} \mid \mathbf{x}) = p_S(y = \text{dog} \mid \mathbf{x})$）。
- **无标签输入下不可辨识：** 因为 $p_T(\mathbf{x}) = p_S(\mathbf{x})$，对无标签目标输入的任何检验都永远无法检测到这次对调（$100\%$ 源准确率 $\to 0\%$ 目标准确率）。
:::

::: {.col .fig .big}
@fig:ch03-cls-label-swap-trap
:::
:::
:::

::: {.slide title="两种分解定义三种偏移形态"}
[分布偏移的分类学]{.kicker}

::: {.cols .vc}
::: {.col}
每个联合分布 $p(\mathbf{x}, y)$ 都有两种因果方向的分解：

$$p(\mathbf{x}, y) = p(\mathbf{x})\,p(y \mid \mathbf{x}) = p(y)\,p(\mathbf{x} \mid y)$$

- **协变量偏移（$\mathbf{x} \to y$）：** $p(\mathbf{x})$ 漂移而 $p(y \mid \mathbf{x})$ 不变（如照片 $\to$ 卡通）。
- **标签偏移（$y \to \mathbf{x}$）：** $p(y)$ 漂移而 $p(\mathbf{x} \mid y)$ 不变（如冬季流感激增）。
- **概念偏移：** 条件规则 $p(y \mid \mathbf{x})$ 本身随地域或时间漂移（"soda" vs. "pop"）。
:::

::: {.col .fig}
@fig:ch03-cls-causal-factorizations
:::
:::
:::

::: {.slide title="几何地比较三种偏移形态"}
[一维输入密度与最优贝叶斯边界]{.kicker}

源（上）对目标（下）的联合密度 $p(x, y)$；虚线是贝叶斯最优边界：

![](../img/mdl-clf-shift-types.svg){.nostretch width=50% fig-align="center"}

- **协变量偏移（左）：** $p(x)$ 右移而 $p(y \mid x)$ 与贝叶斯边界不动——然而在 $p_S(x)$ 密集处拟合的误设模型，可能在 $p_T(x)$ 所在之处失败。
- **标签偏移（中）与概念偏移（右）：** 改变 $p(y)$ 经 $p(y \mid x) \propto p(x \mid y)p(y)$ 把边界推向更稀少的类；概念偏移直接改变 $p(y \mid x)$。
:::

::: {.slide title="细看协变量 vs. 标签偏移"}
[为何误设的模型需要重加权]{.kicker}

::: {.cols .vc}
::: {.col}
- **协变量偏移（$p(y \mid \mathbf{x})$ 不动）：** 若 $\mathcal{F}$ 包含真实的 $p(y \mid \mathbf{x})$，在无穷源数据上拟合便处处最优。受限的模型（用直线追曲线边界）则牺牲 $p_S(\mathbf{x})$ 小处的准确率。
- **标签偏移（$p(\mathbf{x} \mid y)$ 不动）：** 适配只需 **$q$ 个类别比例** $p_T(y)$，而非 $\mathbb{R}^d$ 上的密度比。
:::

::: {.col .fig}
![](../img/mdl-clf-shift-covariate.svg){.nostretch width=76%}
:::
:::
:::

::: {.slide title="概念偏移：标注规则移动之时"}
[地理与时间的漂移]{.kicker}

::: {.cols .vc}
::: {.col}
- **标签语义漂移：** 概念偏移中，条件分布 $p(y \mid \mathbf{x})$ 本身改变——相同的产品特征或饮料描述，在五大湖区标 `"pop"`、东北部标 `"soda"`、南部标 `"coke"`。
- **为什么无标签输入治不了概念偏移：** 当 $p(y \mid \mathbf{x})$ 漂移而 $p(\mathbf{x})$ 不变时，历史标签已经过时；适配需要采集少量新鲜的目标标签，并持续微调或重训练。
:::

::: {.col .fig}
![](../img/popvssoda.png){.nostretch width=100%}
:::
:::
:::

::: {.slide title="协变量偏移下的重要性加权"}
[让源训练对齐目标风险]{.kicker}

::: {.cols .vc}
::: {.col}
在支撑重叠（凡 $p_T(\mathbf{x}) > 0$ 处皆有 $p_S(\mathbf{x}) > 0$）的协变量偏移（$p_T(y \mid \mathbf{x}) = p_S(y \mid \mathbf{x}) = p(y \mid \mathbf{x})$）下，目标风险可改写为 $p_S$ 上的加权期望（Shimodaira, 2000）：

$$R_T[f] = \mathbb{E}_{(\mathbf{x}, y)\sim p_S}\!\Big[\beta(\mathbf{x})\,l(f(\mathbf{x}), y)\Big], \qquad \beta(\mathbf{x}) = \frac{p_T(\mathbf{x})}{p_S(\mathbf{x})}$$

- **加权 ERM：** 在 $n$ 个带标签的源样本上最小化 $\frac{1}{n}\sum_{i=1}^n \beta_i\,l(f(\mathbf{x}^{(i)}), y^{(i)})$。
:::

::: {.col .fig}
@fig:ch03-cls-importance-reweight
:::
:::
:::

::: {.slide title="支撑重叠、右尾爆炸与权重截断"}
[方差与有效样本量]{.kicker}

重要性加权面临两个根本的统计隐患：

::: {.cols .vc}
::: {.col}
- **支撑缺失（$p_T(\mathbf{x}) > 0$ 处 $p_S(\mathbf{x}) = 0$）：** 若源对照组只有 20 岁人、目标病人是 70 岁人，$\beta(\mathbf{x})$ 无定义，任何对 20 岁人的重加权都造不出 70 岁的数据。
- **权重爆炸与有效样本量（$n_{\text{eff}}$）：** 对 $p_S = \mathcal{N}(0,1)$、$p_T = \mathcal{N}(2,1)$，$\beta(x_1) = e^{2x_1 - 2}$ 在 $x_1 = 3$ 处达 $55$，使下式崩塌：
  $$n_{\mathrm{eff}} = \frac{\big(\sum_{i=1}^n \beta_i\big)^2}{\sum_{i=1}^n \beta_i^2} \ll n$$
- **权重截断：** 封顶 $\tilde{\beta}_i = \min(\beta_i, c)$（如 $c = 5$），用小偏倚换方差的大幅下降。
:::

::: {.col .fig}
![](../img/mdl-clf-density-ratio.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="经域分类器估计密度比"}
[避免高维密度估计]{.kicker}

::: {.cols .vc}
::: {.col}
不在 $\mathbb{R}^d$ 中分别估计 $p_S(\mathbf{x})$ 与 $p_T(\mathbf{x})$，而是把 $n$ 个源输入（$z = 0$）与 $m$ 个无标签目标输入（$z = 1$）合并，训练逻辑**域分类器** $P(z = 1 \mid \mathbf{x}) = \sigma(h(\mathbf{x}))$：

$$\frac{P(z = 1 \mid \mathbf{x})}{P(z = 0 \mid \mathbf{x})} = \frac{m}{n}\,\frac{p_T(\mathbf{x})}{p_S(\mathbf{x})} = \exp\!\big(h(\mathbf{x})\big)$$

- **直接的密度比公式：** $\beta(\mathbf{x}) = \frac{n}{m}\exp(h(\mathbf{x})) \propto \exp(h(\mathbf{x}))$，需要**零目标标签**。
:::

::: {.col .fig}
@fig:ch03-cls-domain-classifier
:::
:::
:::

::: {.slide title="二维协变量偏移基准：设置"}
[偏移高斯下的抛物线真实边界]{.kicker}

设 $p_S = \mathcal{N}(\mathbf{0}, \mathbf{I}_2)$、$p_T = \mathcal{N}((2, 0)^\top, \mathbf{I}_2)$、真实的不变规则 $y = \mathbf{1}(x_2 > \frac{1}{2}x_1^2 - 1)$：

@-environment-and-distribution-shift-covariate-shift-correction-1
:::

::: {.slide title="训练域分类器与重要性权重"}
[偏移高斯下的抛物线真实边界]{.kicker}

合并 `X_src`（$z = 0$）与 `X_tgt`（$z = 1$），估计对数密度比 $h(\mathbf{x})$、源权重 $\beta_i = \exp(h(\mathbf{x}^{(i)}))$ 及其有效样本量：

@-environment-and-distribution-shift-covariate-shift-correction-2
:::

::: {.slide title="域分类器恢复对数比"}
[偏移高斯下的抛物线真实边界]{.kicker}

::: {.cols .vc}
::: {.col}
@!environment-and-distribution-shift-covariate-shift-correction-2

- **对数比与截断：** 学到的 $h(\mathbf{x}) \approx 2x_1 - 2$ 与 $\log(p_T/p_S)$ 吻合；$\beta_i \le 5$ 的截断把 $n_{\mathrm{eff}}$ 抬到约 $200$。
- **偏移被检测：** 留出数据上的域准确率 $\approx 0.84$ 与贝叶斯天花板 $\Phi(1) \approx 0.84$ 一致（随机水平 $0.50$）。
:::

::: {.col .fig}
@fig:ch03-cls-ess-clipping
:::
:::
:::

::: {.slide title="重要性加权的逻辑回归"}
[无加权 vs. 重要性加权 vs. 截断 ERM]{.kicker}

::: {.cols .vc}
::: {.col}
在 `fit_logreg` 内部把每个源样本的梯度残差按 $\beta_i = \exp(h(\mathbf{x}^{(i)}))$ 加权：

@-environment-and-distribution-shift-a-two-dimensional-example-2
:::

::: {.col .fig}
@fig:ch03-cls-weighted-grad
:::
:::
:::

::: {.slide title="加权逻辑回归抬升目标准确率"}
[无加权 vs. 重要性加权 vs. 截断 ERM]{.kicker}

重加权把目标准确率从约 $50\%$–$60\%$ 抬到约 $95\%$，而不动用一个目标标签：

@environment-and-distribution-shift-covariate-shift-correction-3
:::

::: {.slide title="重要性权重如何倾斜线性决策边界"}
[协变量偏移修正的几何效果]{.kicker}

画出源点云（圆面积 $\propto \beta_i$）、偏移的目标点云（橙）与拟合出的线性边界，即可解释 $35$ 到 $45$ 个百分点的准确率跳升：

::: {.cols .vc}
::: {.col}
- **无加权的线性边界（绿）：** 在 $(0, 0)$ 附近以近乎水平的线（$x_2 \approx -0.6$）拟合抛物线底部，把 $(2, 0)$ 附近的目标点云近半数分错。
- **重要性加权的边界（红）：** 降低 $x_1 \le 0$ 附近的点权、强调右尾（$x_1 > 1$）的源点，使直线贴住目标数据所在的抛物线右臂。
:::

::: {.col .fig}
@!environment-and-distribution-shift-a-two-dimensional-example-3
:::
:::
:::

::: {.slide title="经混淆矩阵修正标签偏移"}
[黑箱偏移估计（BBSE / Saerens 等）]{.kicker}

::: {.cols .vc}
::: {.col}
在**标签偏移**下（$p_T(\mathbf{x} \mid y) = p_S(\mathbf{x} \mid y)$，$p_T(y) \neq p_S(y)$），如何从**无标签**的目标输入估计未知的目标先验 $\mathbf{p}_T \in \mathbb{R}^q$？

- **按列归一化混淆矩阵 $\mathbf{C}$ 的不变性：** 由于 $p(\mathbf{x} \mid y)$ 不变，$C_{ij} = P(\hat{c}(\mathbf{x}) = i \mid y = j)$ 在源与目标上相同。
- **目标预测 $\boldsymbol{\mu}$ 上的全概率公式：**
  $$\mu_i = P_T(\hat{c}(\mathbf{x}) = i) = \sum_{j=1}^q C_{ij}\,p_T(y = j) \iff \mathbf{C}\,\mathbf{p}_T = \boldsymbol{\mu}$$
:::

::: {.col .fig}
@fig:ch03-cls-bbse-pipeline
:::
:::
:::

::: {.slide title="求逆 C 以恢复目标类别比例"}
[演算的临床例子与可逆条件]{.kicker}

::: {.cols .vc}
::: {.col}
只要 $\mathbf{C}$ 可逆（每类查全率 $C_{jj} > 1/2$ 即保证），解 $\hat{\mathbf{p}}_T = \mathbf{C}^{-1}\boldsymbol{\mu}$ 便在零目标标签下恢复目标类先验：

- **演算的临床例子（$90\%$ 灵敏度、$5\%$ 假阳性率）：** 当冬季诊室看到 $\mu_2 = 13.5\%$ 的阳性警报：
  $$0.05(1 - p) + 0.90p = 0.135 \implies 0.85p = 0.085 \implies p = 0.10$$
  从 $4.5\%$ 的误报与 $1\%$ 的漏检中解开 $10\%$ 的真实流感患病率。
:::

::: {.col .fig}
@fig:ch03-cls-clinical-bbse
:::
:::
:::

::: {.slide title="在 Fashion-MNIST 上解开标签偏移"}
[50% 衬衫激增与即时的贝叶斯 logit 调整]{.kicker}

在 $5{,}000$ 张均衡验证图像上估计 $\mathbf{C}$，并在**衬衫从 $10\%$ 激增到 $50\%$** 的无标签目标集上测试：

@!environment-and-distribution-shift-label-shift-on-fashion-mnist-2

@environment-and-distribution-shift-label-shift-on-fashion-mnist-3
:::

::: {.slide title="即时的贝叶斯 logit 调整"}
[50% 衬衫激增与即时的贝叶斯 logit 调整]{.kicker}

::: {.cols .vc}
::: {.col}
- **即时的贝叶斯 logit 调整：** 给每个类别的 logit 加 $\log\frac{\hat{p}_T(y)}{p_S(y)}$，在零梯度步中抬升目标准确率约 $5\text{--}15$ 个百分点。
- **无需重训练：** 源权重不动，移动的只有类别先验。
:::

::: {.col .fig}
@fig:ch03-cls-logit-prior-shift
:::
:::
:::

::: {.slide title="概念偏移与执行性反馈回路"}
[当模型重塑自己的环境]{.kicker}

在部署的社会—技术系统中，预测不只是观测世界——它们触发改变未来数据分布的**行动**（*执行性预测*（performative prediction））：

::: {.cols .vc}
::: {.col}
- **预测式警务中失控的反馈回路：** 社区 $A$ 的预测犯罪高，便向 $A$ 加派巡逻；巡逻增多使 $A$ 记录到更多轻微犯罪，而社区 $B$ 无人巡逻；在记录的逮捕上重训练，又强化了初始的偏见。
- **打破反馈回路：** 被动的的重要性重加权治不了被模型自己的决策审查过的数据；审计需要随机化探索（老虎机 / RL）或独立的结局测量。
:::

::: {.col .fig}
![](../img/mdl-clf-feedback-loop.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="概念自查：诊断并修复分布偏移"}
[概念自查]{.kicker}

检验你对分布偏移的诊断与数学理解：

1. **为偏移分类：** 判断每种场景是*协变量偏移*、*标签偏移*还是*概念偏移*：*(a)* 把高速公路收费摄像头升级到更高对比度；*(b)* 夏季热浪使网店凉鞋订单翻三倍；*(c)* 一部精神病学手册修订某疾病的诊断标准。
2. **重要性权重之比：** 在 $\beta(\mathbf{x}) = \exp(2x_1 - 2)$ 的二维高斯例子里，$(3, 0)$ 处的源点的权重是 $(1, 0)$ 处源点的多少倍？偏移距离 $s = 2$（$\mathbb{E}_S[\beta^2] = e^{s^2}$）时理论上的大 $n$ 有效样本量 $n_{\text{eff}} / n = 1 / \mathbb{E}_S[\beta^2]$ 是多少？
3. **无因果知识时的不可辨识（练习 5）：** 若无标签的目标输入 $x$ 向正值偏移，对无标签目标输入的任何统计检验能告诉你发生的是*协变量偏移*还是*标签偏移*吗？

::: {.d2l-note .fragment .fade-up}
**答案：** **(1)** *(a)* 协变量偏移（$p(\mathbf{x})$ 变，车辆身份 $p(y\mid\mathbf{x})$ 不变）；*(b)* 标签偏移（$p(y)$ 变，商品照片 $p(\mathbf{x}\mid y)$ 不变）；*(c)* 概念偏移（$p(y\mid\mathbf{x})$ 变）。**(2)** $\beta(3,0) = e^4 \approx 54.6$ 对 $\beta(1,0) = e^0 = 1$（重 $54.6\times$）；理论上 $n_{\mathrm{eff}} \approx n e^{-s^2} = 1000 e^{-4} \approx 18.3$ 个有效样本。**(3)** 不能：完全相同的目标边缘 $p_T(x)$ 既可能来自 $p_T(x)$ 偏移而 $p(y\mid x)$ 不动（最优阈值不动），也可能来自 $p_T(y=1)$ 上升而 $p(x\mid y)$ 不动（最优阈值移动）。选对修正需要因果领域的知识。
:::
:::

::: {.slide title="小结：分布偏移的形态与修正"}
[本节小结]{.kicker}

| 偏移形态 | 不变因子 | 修正算法 | 关键前提与陷阱 |
|:--|:--|:--|:--|
| **协变量偏移** | $p(y \mid \mathbf{x})$ 不动（$p(\mathbf{x})$ 偏移） | 加权 ERM，$\beta(\mathbf{x}) = \frac{p_T(\mathbf{x})}{p_S(\mathbf{x})} \propto \exp(h(\mathbf{x}))$，由逻辑域分类器估计 | 需支撑重叠（$p_S > 0$ 于 $p_T > 0$ 处）；用 $\min(\beta_i, c)$ 截断以保住 $n_{\mathrm{eff}}$ |
| **标签偏移** | $p(\mathbf{x} \mid y)$ 不动（$p(y)$ 偏移） | 解 $\mathbf{C}\,\hat{\mathbf{p}}_T = \boldsymbol{\mu}$ 得目标先验；按 $\hat{p}_T(y)/p_S(y)$ 加权或给 logits 加 $+\log\frac{\hat{p}_T(y)}{p_S(y)}$ | 需源混淆矩阵 $\mathbf{C}$ 可逆（每类查全率 $C_{jj} > 1/2$ 即保证） |
| **概念偏移** | 皆非（$p(y \mid \mathbf{x})$ 漂移） | 在新标注的目标数据上持续监视 + 周期性微调 / 重训练 | $p(\mathbf{x})$ 不变时，无标签目标输入无法检测概念偏移 |
| **反馈回路** | 执行性：模型行为改变 $p_T(\mathbf{x}, y)$ | 采集不被模型决策过滤的独立留出数据；使用随机化探索 | 在被模型审查的记录上重训练会造成自我证实的失控回路 |
:::
