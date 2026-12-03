# 一致收敛与泛化
:label:`sec_mdl-generalization-bounds`

上一节展示了如何为从数据算出的平均值配上一个误差条。一个在 10,000 张留出图像上评估的分类器，
其真实误差以 95% 的置信度落在其测试误差约 1.4 个百分点以内。这一保证依赖一个容易被忽视的
条件：分类器必须在抽取测试图像*之前*就固定下来。实践中我们很少那样做。我们会训练许多配置，
查看它们的验证分数，然后保留最好的那个。我们报告的分数属于一场竞赛的获胜者，而这个获胜者
在某种程度上就是在样本上运气最好的那个配置。

:numref:`chap_classification_generalization` 引入了这个问题，以及 Vapnik 和 Chervonenkis
:cite:`Vapnik.Chervonenkis.1971` 的补救办法：要求一个对所有候选函数同时成立的保证，这样它就
自动覆盖了学习器所选中的那一个。当候选列表有限时，界的放宽程度只随候选数目的对数增长。这里
我们简要回顾这个有限类结果，并配上一个具体实验，说明可供挑选的运气究竟有多大：把 1,000 枚
公平硬币各抛 100 次，保留正面最多的一枚。它显示出多少个正面？

然而，本节的核心是我们实际训练的无限函数类。针对它们，后来的一个想法通过衡量一个类能多好地
拟合纯粹的抛硬币标签——即它的*Rademacher 复杂度*——来度量该类的丰富程度。这一度量解释了为什么
线性模型的容量取决于其权重范数而非参数个数，也揭示了均匀收敛在何处达到极限：在灵活到足以拟合
随机标签的模型上，例如正文中的深度网络。最后一部分，我们在一个简单到可以闭式算出机制每一环的
模型上，重新审视 :numref:`subsec_double_descent` 的双下降实验。

```{.python .input #mdl-generalization-bounds-uniform-convergence-and-generalization}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #mdl-generalization-bounds-uniform-convergence-and-generalization}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #mdl-generalization-bounds-uniform-convergence-and-generalization}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #mdl-generalization-bounds-uniform-convergence-and-generalization}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #mdl-generalization-bounds-uniform-convergence-and-generalization-1}
rng = np.random.default_rng()
```

## 一致收敛

在测试集上评估一个固定模型与训练一个学习器，区别仅在于两个事件的顺序：选择函数与抽取样本。
这里我们度量颠倒这一顺序会使分数扭曲多少，以及一旦选择依赖于样本，我们需要多出多少数据。

### 多枚硬币中的最好者
:label:`subsec_mdl-best-of-many-coins`

让我们先用贯穿本节的记号陈述单函数保证。样本
$S=\{(\mathbf x_1,y_1),\ldots,(\mathbf x_n,y_n)\}$ 由来自未知分布的 $n$
个独立抽取组成，损失 $\ell$ 取值于 $[0,1]$，为每个预测打分，例如 0-1 损失，出错时为
$1$，否则为 $0$。

函数 $f$ 的*经验风险*是它在样本上的平均损失，
$\hat R(f)=\frac1n\sum_{i=1}^n\ell(f(\mathbf x_i),y_i)$，而它的*风险*是
它在一个新抽取上的期望损失，$R(f)=\mathbb{E}[\ell(f(\mathbf x),y)]$。
（对 0-1 损失，它们就是正文中的经验误差 $\epsilon_\mathcal{S}(f)$
与总体误差 $\epsilon(f)$。）当 $f$ 在抽取 $S$ 之前固定时，$\hat R(f)$ 是 $n$ 个取值于
$[0,1]$、均值为 $R(f)$ 的独立项的平均。因此 Hoeffding 不等式
（:numref:`sec_mdl-concentration-generalization`）用 $2e^{-2nt^2}$ 界定
$P(|\hat R(f)-R(f)|\ge t)$。令该失败概率等于 $\delta=0.05$ 并解出 $t$，得到半宽
$\sqrt{\log(2/\delta)/(2n)}$，正文称之为 Hoeffding 半径。对 $n=10{,}000$
这给出 $0.0136$，即上文引用的 1.4 个百分点。

学习器则颠倒事件的顺序。它在一个函数类 $\mathcal F$ 中搜索，返回在观测样本上经验风险
$\hat R$ 最小的预测器 $\hat f$。每个 $\hat R(f)$ 都在其真实风险 $R(f)$ 附近波动，
学习器自然会挑中一个随机波动恰好有利的函数。由于 $\hat R(\hat f)$ 是许多波动量的最小值，
一个对每个固定 $f$ 单独成立的不等式不再能覆盖它。

我们的抛硬币实验表明这种选择效应可以有多大。假设我们把 $k=1{,}000$ 枚公平硬币各抛
$m=100$ 次。对事先指定的一枚硬币，Hoeffding 不等式在 $\delta=0.05$ 时允许
正面比例有 $\sqrt{\log 40/200}=0.136$ 的偏差，因此该硬币以至少 95% 的概率落在 37 到
63 个正面之间（精确概率为 99.3%）。1,000 枚中最好的那枚却不享有这样的保证。让我们把实验
重复 2,000 次，测量获胜硬币偏离多远，以及它多频繁地逃出单枚硬币的区间。

```{.python .input #mdl-generalization-bounds-the-best-of-many-coins}
k, m, repeats = 1000, 100, 2000          # coins, flips per coin, experiments
best = rng.binomial(m, 0.5, size=(repeats, k)).max(axis=1) / m
one = np.sqrt(np.log(2 / 0.05) / (2 * m))       # Hoeffding, one fixed coin
many = np.sqrt(np.log(2 * k / 0.05) / (2 * m))  # union bound over k coins
print(f'best of {k} coins: median {np.median(best):.2f}, 90% of experiments '
      f'in [{np.percentile(best, 5):.2f}, {np.percentile(best, 95):.2f}]')
print(f'95% half-width: one coin {one:.3f}, all {k} coins {many:.3f}')
print(f'experiments in which the best coin leaves the one-coin band: '
      f'{np.mean(best > 0.5 + one):.0%}')
```

在典型的一次实验中，最好的硬币显示 66 个正面；十次实验中有九次它落在 64 到 69 之间。
它在 96% 到 97% 的运行中逃出单枚硬币的区间，因此一个对每枚事先指定硬币都成立的保证，对
事后选出的那枚几乎总是失效。没有哪枚硬币是有偏的。获胜者偏离了 16 个百分点，仅仅因为我们
检查了 1,000 个随机波动并保留了最大的那个。

:numref:`fig_mdl-gen-best-of-many` 让原因变得可见。任何单枚硬币越过区间上沿的概率是
$0.0033$，这本身是稀有事件；然而在 1,000 枚硬币中，预期约 $3.3$ 枚会如此。一枚硬币
几乎永远不会触及的尾部，在一千枚硬币被抛出后就变得相当拥挤。

![1,000 枚公平硬币各抛 100 次时正面比例的期望直方图，以对数刻度显示。虽然单枚硬币的 95% Hoeffding 区间覆盖了 99% 的硬币，但预期约有 3.3 枚硬币位于其上沿之上，而最好的硬币通常落在 0.66 附近。覆盖全部 1,000 枚硬币的更宽的联合界区间则覆盖了最好的硬币。](../img/mdl-prob-gen-best-of-many.svg)
:label:`fig_mdl-gen-best-of-many`

在验证集上进行模型选择正是同一个实验，只是标签不同：每个配置是一枚硬币，每个验证样本是一次
抛掷。验证配置共享同样的样本且具有不同的真实误差，这与我们相互独立的公平硬币不同，但我们接下来
推导的界既不要求候选之间独立，也不要求均值相等。

那么，我们怎样才能得到一个仍然覆盖被选中函数的保证呢？假设整个类上的最大偏差，

$$
\sup_{f\in\mathcal F}\ \bigl|\hat R(f) - R(f)\bigr|,
$$

至多为 $t$。那么每个函数的经验风险与其真实风险之差都在 $t$ 以内，特别是学习器所选中的
那个函数也是如此。关于这个上确界的界称为*一致收敛*界
:cite:`Vapnik.Chervonenkis.1971`。只要保证在数据到来之前对所有候选成立，那么在看过数据之后
再选择就变得安全，因为我们选中的任何候选都已被覆盖
（:numref:`fig_mdl-gen-uniform-sup`）。

![一致收敛。对类中的每个函数，经验风险 $\hat R(f)$（橙色）都同时落在真实风险 $R(f)$（蓝色）的 $t$ 邻域内。学习器选择经验风险的最小值点 $\hat f$，它位于真实风险下方的一个下凹处。该区间同样覆盖这个函数，因此 $R(\hat f)\le\hat R(\hat f)+t$。](../img/mdl-prob-gen-uniform-sup.svg)
:label:`fig_mdl-gen-uniform-sup`

### 有限类与联合界
:label:`subsec_mdl-finite-class`

最简单的设定是事先固定的有限候选列表，例如预先指定的超参数配置网格。对这种情况，正文已在
:numref:`chap_classification_generalization` 中陈述了结果，其证明只需两行。Hoeffding
不等式把单个固定 $f$ 偏差达到 $t$ 或更多的概率界定为 $2e^{-2nt^2}$。对全部
$|\mathcal F|$ 个候选应用联合界
（:numref:`sec_mdl-concentration-generalization`），就把*任何一个*候选偏差达到 $t$
或更多的概率界定为 $2|\mathcal F|e^{-2nt^2}$。令这个总失败概率等于 $\delta$ 并解出 $t$，
就得到我们的第一个均匀收敛定理：对于取值于 $[0,1]$ 的损失和大小为 $n$ 的独立同分布样本，以
至少 $1-\delta$ 的概率，

$$
\bigl|\hat R(f) - R(f)\bigr|
 \le \sqrt{\frac{\log(2|\mathcal F|/\delta)}{2n}}
\qquad\textrm{simultaneously for every } f\in\mathcal F .
$$
:eqlabel:`eq_mdl-finite-class`

与评估单个固定函数相比，在 $|\mathcal F|$ 个候选中选择只是在平方根内多了一个
$\log|\mathcal F|$，仅此而已。

在我们的硬币实验中，令 $|\mathcal F|=1{,}000$、$n=100$，得到半宽
$\sqrt{\log(2{,}000/0.05)/200}=0.230$，因此以至少 95% 的概率，每枚硬币——包括获胜的
那枚——都落在 27 到 73 个正面之间。必须承认这个界是保守的：某枚硬币落在 27 到 73 个正面之外
的真实概率约为 0.17%，远低于 5% 的预算。这个 30 倍的松弛几乎全部来自针对单枚硬币的 Hoeffding
不等式：它对离开该范围的允许概率是 $5\times10^{-5}$，而实际只有 $1.7\times10^{-6}$；联合界
本身对稀有的独立事件几乎是紧的。不管保守与否，这个区间是有效的，而单枚硬币的区间则不是。

对于 10,000 个样本的验证集，正文记录了一半宽：单个函数为 $0.014$，一百万个为 $0.030$。
从 :eqref:`eq_mdl-finite-class` 解出样本量 $n$，可以更清楚地看到搜索的代价：

$$
n=\frac{\log(2/\delta)+\log|\mathcal F|}{2t^2}.
$$

每多一个单位的 $\log|\mathcal F|$，就需要多 $1/(2t^2)$ 个样本。在容差 $t=0.01$ 下，
候选模型数量翻倍要多花 $\log 2/(2\cdot 10^{-4})\approx3{,}500$ 个验证样本。

这种对数依赖是 Hoeffding 指数尾的直接馈赠。如果我们改用 Chebyshev 不等式（注意取值于
$[0,1]$ 的损失方差至多为 $\tfrac14$），同样的联合界会给出
$t=\sqrt{|\mathcal F|/(4n\delta)}$。对 10,000 个样本上的 2,000 个配置、$\delta=0.05$，
Chebyshev 给出 $t=1$，覆盖了损失的整个范围，什么也没告诉我们，而 Hoeffding 给出 $t=0.024$。

该证明在其第一步就依赖一个关键假设：候选类 $\mathcal F$ 必须在抽取样本之前固定。公共基准
排行榜只要每个新提交是在查看先前提交的测试分数之后选出的，就违背了这一假设
:cite:`Dwork.Feldman.Hardt.ea.2015`。一旦候选适应了留出集，误差保证就从 $k$ 个固定候选的
$\sqrt{\log k/n}$ 量级退化到由 $k$ 个随机猜测者构成的自适应多数投票的 $\sqrt{k/n}$ 量级
（习题 :exref:`ex_mdl-concentration-generalization-leaderboard-attack`）。

## Rademacher 复杂度

我们实际训练的函数类是无限的。每个权重向量 $\mathbf w\in\mathbb{R}^d$ 都定义了一个不同的
线性分类器，而对无限多个事件取联合界是空洞的。经典学习理论要么用有限个代表来近似这个类
（覆盖数），要么计算它能在 $n$ 个点上实现多少种不同的标记（VC 维，在
:numref:`chap_classification_generalization` 中有所勾勒）来绕开这一点。这里我们采取一种更直接
的方法 :cite:`Bartlett.Mendelson.2002`，它提出一个任何实践者都能检验的操作性问题：这个类能
多好地拟合纯噪声？

本节的两个核心结果都在这一部分：均匀收敛定理 :eqref:`eq_mdl-rademacher-bound`，以及范数
有界线性模型的复杂度界 $Br/\sqrt n$，即 :eqref:`eq_mdl-linear-rademacher`。唯一微妙的一步是
第一个定理证明中的对称化论证。

### 与随机符号的相关性
:label:`subsec_mdl-rademacher-definition`

如果一个函数类能拟合完全不含信号的标签，它同样能轻易拟合真实标签中的噪声，于是它的经验风险
对真实风险的指示作用就很小。为了检验一个类记忆噪声的能力，我们喂给它虚构的随机标签。设
$\varepsilon_1,\ldots,\varepsilon_n$ 为独立的公平随机符号，各以 $\tfrac12$ 的概率取
$+1$ 或 $-1$；它们被称为*Rademacher 变量*。给定符号向量 $\boldsymbol\varepsilon$，平均值
$\frac1n\sum_i\varepsilon_if(\mathbf x_i)$ 度量 $f$ 在样本上与这些符号的相关程度，而对
$f\in\mathcal F$ 取上确界则度量该类能达到的最佳相关性。

**定义。** 函数类 $\mathcal F$（由样本点
$S=(\mathbf x_1,\ldots,\mathbf x_n)$ 上的实值函数组成）的*经验 Rademacher 复杂度*是该类与
随机符号所能达到的最佳相关性的期望，

$$
\widehat{\mathfrak R}_S(\mathcal F)
 = \mathbb{E}_{\boldsymbol\varepsilon}\!\left[\,
   \sup_{f\in\mathcal F}\ \frac1n \sum_{i=1}^n \varepsilon_i\, f(\mathbf x_i)
 \right],
$$
:eqlabel:`eq_mdl-rademacher`

而它的*Rademacher 复杂度*
$\mathfrak R_n(\mathcal F)=\mathbb{E}_S[\widehat{\mathfrak R}_S(\mathcal F)]$
是这个量在大小为 $n$ 的随机样本上的平均。

能匹配任何符号模式的类得分高，而自由度很小的类得分接近零。确切的上限取决于函数的取值范围。
如果每个 $f\in\mathcal F$ 取值于 $[-1,1]$，那么每个相关性至多为 $1$，而取值为 $[-1,1]$
的*所有*函数构成的类，在互不相同的点上通过令
$f(\mathbf x_i)=\varepsilon_i$ 对每个符号模式都达到 $1$。对取值于 $[0,1]$ 的类，可能的最大
复杂度是 $\tfrac12$：最优选择是在 $\varepsilon_i=+1$ 处令 $f(\mathbf x_i)=1$、其余为
$0$，得分为正号的比例，其平均为 $\tfrac12$。无界的类（例如我们马上要研究的线性函数）没有
这样的上限：如果它能在样本上插值任何符号模式，其复杂度至少为 $1$，甚至可以更大。

为了对数量有个感觉，考虑最简单的非平凡类：两个常数函数 $\{+1,-1\}$。它与符号向量的最佳相关性
是 $\max(\bar\varepsilon,-\bar\varepsilon)=|\bar\varepsilon|$，其中
$\bar\varepsilon$ 是符号的样本均值。对 $n=2$，四个等可能的模式
$(+,+),(+,-),(-,+),(-,-)$ 给出 $|\bar\varepsilon|=1,0,0,1$，所以
$\widehat{\mathfrak R}_S=\tfrac12$。对 $n=4$，符号之和以概率 $\tfrac2{16}$ 为 $\pm4$、
以概率 $\tfrac8{16}$ 为 $\pm2$、其余为 $0$，给出
$\widehat{\mathfrak R}_S=\tfrac38$。对大的 $n$，$\bar\varepsilon$ 近似正态，均值为 $0$、
方差为 $1/n$，所以 $\widehat{\mathfrak R}_S\approx\sqrt{2/(\pi n)}$；在 $n=100$ 时，精确
值为 $0.0796$，而正态近似给出 $0.0798$。即便只有两个函数的类也会以 $1/\sqrt n$ 的速率与噪声
相关，只因为 $n$ 个随机符号的平均正是在这个尺度上波动。相比之下，单元素类 $\{f\}$ 的复杂度为
$0$：没有可选的余地，$\mathbb{E}[\frac1n\sum_i\varepsilon_if(\mathbf x_i)]=0$。

对线性类，最佳相关性有一个清晰的几何解释，在 :numref:`fig_mdl-gen-rademacher` 中已有所
预示：它是输入向量的带符号和长度除以 $n$。我们很快在 :numref:`subsec_mdl-linear-class` 中
证明这一点。

![平面上八个单位向量与单位范数线性函数类的 Rademacher 复杂度。(a) 对单个符号模式，实心点表示 $+1$，空心点表示 $-1$。最佳相关性由与带符号和 $\mathbf s=\sum_i\varepsilon_i\mathbf x_i$ 对齐的单位权重向量 $\mathbf w^*$ 取得，等于 $\|\mathbf s\|/n=0.27$。(b) 最佳相关性在全部 256 个符号模式上的精确分布。其均值即经验 Rademacher 复杂度为 0.316，而正文证明的界 $Br/\sqrt n=0.354$。](../img/mdl-prob-gen-rademacher.svg)
:label:`fig_mdl-gen-rademacher`

取值于 $[-1,1]$ 的有限类满足*Massart 引理*，
$\widehat{\mathfrak R}_S(\mathcal F)\le\sqrt{2\log|\mathcal F|/n}$（习题
:exref:`ex_mdl-concentration-generalization-massart-l1`），因此其复杂度只随函数数目的对数
增长。更一般地，Rademacher 复杂度刻画了一个类在实际样本点上能多自由地变化，与它有多少参数或
成员无关。

### 均匀收敛定理
:label:`subsec_mdl-rademacher-theorem`

现在我们准备证明 Rademacher 复杂度控制了整个类上经验风险与真实风险之间的最大差距。先做一个
小心的记账区分，因为预测与损失属于不同的函数类。*预测器类* $\mathcal F$ 包含我们拟合的模型，
而我们比较其平均值的量是损失。因此我们定义*损失类*

$$
\mathcal G=\bigl\{(\mathbf x,y)\mapsto\ell(f(\mathbf x),y):f\in\mathcal F\bigr\},
$$

其函数取值于 $[0,1]$。用 $z=(\mathbf x,y)$ 表示一个带标签样本，对
$g\in\mathcal G$ 记 $R(g)=\mathbb{E}[g(z)]$ 与
$\hat R_S(g)=\frac1n\sum_ig(z_i)$。预测器的风险就是其对应损失函数的风险。

**命题（通过 Rademacher 复杂度的一致收敛）**
:cite:`Bartlett.Mendelson.2002`。*设 $S=(z_1,\ldots,z_n)$ 为独立同分布
样本，$\mathcal G$ 为取值于 $[0,1]$ 的函数类。则以至少 $1-\delta$ 的概率，*

$$
R(g) \le \hat R_S(g) + 2\,\mathfrak R_n(\mathcal G)
 + \sqrt{\frac{\log(1/\delta)}{2n}}
\qquad\textrm{simultaneously for every } g\in\mathcal G .
$$
:eqlabel:`eq_mdl-rademacher-bound`

注意这个界与有限类界具有完全相同的三部分结构：训练样本上的经验风险、度量类丰富程度的复杂度项，
以及即使对单个固定函数也会出现的置信项。这里，丰富程度项是该类拟合随机符号能力的两倍。

**证明。** 我们先用三步界定期望最坏差距
$\mathbb{E}_S\bigl[\sup_g(R(g)-\hat R_S(g))\bigr]\le2\mathfrak R_n(\mathcal G)$；
高概率陈述由集中不等式推出。

I. *幽灵样本。* 引入样本 $S$ 的一个独立副本 $S'=(z'_1,\ldots,z'_n)$，它纯粹作为证明内部的
分析工具。由于 $R(g)=\mathbb{E}_{S'}[\hat R_{S'}(g)]$，且期望的上确界至多是上确界的期望，我们
得到

$$
\mathbb{E}_S\Bigl[\sup_{g\in\mathcal G}\bigl(R(g)-\hat R_S(g)\bigr)\Bigr]
 \le \mathbb{E}_{S,S'}\Bigl[\sup_{g\in\mathcal G}\ \frac1n\sum_{i=1}^n
 \bigl(g(z'_i)-g(z_i)\bigr)\Bigr].
$$
:eqlabel:`eq_mdl-symmetrization`

未知的总体风险已被替换为新样本上的经验风险。

II. *符号交换。* 把 $z_i$ 与 $z'_i$ 交换完全不改变 $(S,S')$ 的联合分布，因为两个点都是来自同一
分布的独立抽取。然而这一交换同时对每个 $g\in\mathcal G$ 使第 $i$ 个差
$g(z'_i)-g(z_i)$ 变号。因此，对任意固定选择的符号
$\varepsilon_1,\ldots,\varepsilon_n\in\{-1,+1\}$，把第 $i$ 个差乘以 $\varepsilon_i$ 不改变
:eqref:`eq_mdl-symmetrization` 的右端。对随机符号取平均同样不改变它：

$$
\mathbb{E}_{S,S'}\Bigl[\sup_{g}\ \frac1n\sum_i\bigl(g(z'_i)-g(z_i)\bigr)\Bigr]
 = \mathbb{E}_{S,S',\boldsymbol\varepsilon}\Bigl[\sup_{g}\ \frac1n\sum_i
 \varepsilon_i\bigl(g(z'_i)-g(z_i)\bigr)\Bigr].
$$

III. *拆分。* 由于和的上确界至多是上确界之和，右端被如下界定：

$$
\mathbb{E}_{S',\boldsymbol\varepsilon}\Bigl[\sup_{g}\ \frac1n\sum_i
 \varepsilon_i\,g(z'_i)\Bigr]
 + \mathbb{E}_{S,\boldsymbol\varepsilon}\Bigl[\sup_{g}\ \frac1n\sum_i
 (-\varepsilon_i)\,g(z_i)\Bigr]
 = 2\,\mathfrak R_n(\mathcal G),
$$

因为 $-\boldsymbol\varepsilon$ 与 $\boldsymbol\varepsilon$ 同分布，使两个期望都等于
$\mathfrak R_n(\mathcal G)$。因子 $2$ 正是来自这次拆分。

为了从期望过渡到高概率界，定义 $\Phi(S)=\sup_g(R(g)-\hat R_S(g))$。替换单个样本点 $z_i$
至多使每个经验风险 $\hat R_S(g)$ 改变 $1/n$（因为 $g$ 取值于 $[0,1]$），因而至多使上确界
$\Phi(S)$ 改变 $1/n$。*McDiarmid 不等式* :cite:`McDiarmid.1989` 把 Hoeffding 不等式从和推广
到任何单个输入都无法大幅改变其值的函数，据此给出 $P(\Phi-\mathbb{E}\Phi\ge t)\le e^{-2nt^2}$
（习题 :exref:`ex_mdl-concentration-generalization-mcdiarmid-s-inequality`）。令右端等于
$\delta$ 并与 $\mathbb{E}\Phi\le2\mathfrak R_n(\mathcal G)$ 结合，即得
:eqref:`eq_mdl-rademacher-bound`。$\blacksquare$

这一*对称化*论证背后的直觉异常干净。幽灵样本代表总体。由于真实点与幽灵点可交换，交换任何一对
都不改变分布；而一旦这些交换被随机化，剩下的就只有抛硬币：训练风险与总体风险之间的最坏差距由该
类追逐随机符号的能力决定。

还有一个实用细节。定理用期望复杂度 $\mathfrak R_n(\mathcal G)$ 陈述该界，而在真实数据集上我们
只能评估手头样本上的经验复杂度 $\widehat{\mathfrak R}_S(\mathcal G)$。由于改变一个样本点至多
也使 $\widehat{\mathfrak R}_S(\mathcal G)$ 改变 $1/n$，再次应用 McDiarmid 不等式就允许我们在
:eqref:`eq_mdl-rademacher-bound` 中用 $\widehat{\mathfrak R}_S(\mathcal G)$ 代替
$\mathfrak R_n(\mathcal G)$，代价是把置信项放宽到 $3\sqrt{\log(2/\delta)/(2n)}$。我们下面的
数值检验使用这一经验形式。

检验一个定理在其极端情形下是否成立总是值得的。对单元素类，$\mathfrak R_n=0$，
:eqref:`eq_mdl-rademacher-bound` 直接退化为单侧 Hoeffding。对有限类，Massart 引理恢复了
:eqref:`eq_mdl-finite-class` 的形状，尽管常数更松：对 10,000 个样本上的 2,000 个配置，仅
复杂度项就是 $2\sqrt{2\log 2000/n}=0.078$，而联合界的整个半宽才 $0.024$。Rademacher 复杂度
在有限类上付出常数因子的代价，换来毫不费力地处理无限类。对二分类器，计算能在 $n$ 个点上实现的
标记数可把 $\mathfrak R_n$ 界定为一个常数乘以
$\sqrt{d_{\mathrm{VC}}\log n/n}$ :cite:`boucheron2005theory`，其中
$d_{\mathrm{VC}}$ 是正文中的 VC 维，即该类能实现所有可能标记的最大点数。

在相反的极端，任何取值于 $[0,1]$ 的损失类都满足
$\mathfrak R_n(\mathcal G)\le\tfrac12$。当等号成立时，复杂度项
$2\mathfrak R_n(\mathcal G)$ 等于 $1$，该界变得空洞，允许任何至多 100% 的风险。对在 0-1 损失
$g(\mathbf x,y)=(1-yf(\mathbf x))/2$ 下取值于 $\{-1,+1\}$ 的二分类器，损失复杂度与预测器
复杂度恰好成二倍关系。展开相关性得到
$\sum_i\varepsilon_ig(z_i)=\tfrac12\sum_i\varepsilon_i+\tfrac12\sum_i(-\varepsilon_iy_i)f(\mathbf x_i)$。
第一个和的均值为零且不依赖于 $f$；而对固定标签 $y_i\in\{-1,+1\}$，乘积
$-\varepsilon_iy_i$ 仍是独立的公平随机符号。取上确界与期望得到

$$
\widehat{\mathfrak R}_S(\mathcal G)=\tfrac12\,\widehat{\mathfrak R}_S(\mathcal F).
$$

因此，如果一个二值预测器类能拟合样本上的每个符号模式，则
$\widehat{\mathfrak R}_S(\mathcal F)=1$，损失复杂度的两倍为 $1$，均匀收敛定理承诺的不过是一个
低于 100% 的错误率。

### 线性类
:label:`subsec_mdl-linear-class`

一个泛化定理的用处，取决于我们能否在真正关心的类上评估其复杂度项。对权重范数有界的线性预测器，
计算只需四行，而答案出人意料地与输入维数无关。

**命题（范数有界线性类的 Rademacher 复杂度）。** *设
$\mathcal F=\{\mathbf x\mapsto\langle\mathbf w,\mathbf x\rangle :
\|\mathbf w\|_2\le B\}$，并假设每个样本输入满足
$\|\mathbf x_i\|_2\le r$。则*

$$
\widehat{\mathfrak R}_S(\mathcal F)
 = \frac Bn\,\mathbb{E}_{\boldsymbol\varepsilon}\Bigl\|\sum_{i=1}^n\varepsilon_i\mathbf x_i\Bigr\|
 \le \frac{B\,r}{\sqrt n}.
$$
:eqlabel:`eq_mdl-linear-rademacher`

**证明。** 内层上确界有闭式。由内积的线性性和 Cauchy--Schwarz 不等式，最大值由长度为
$B$、指向带符号和方向的权重向量 $\mathbf w$ 取得：

$$
\sup_{\|\mathbf w\|\le B}\ \frac1n\sum_{i=1}^n
 \varepsilon_i \langle\mathbf w,\mathbf x_i\rangle
 = \sup_{\|\mathbf w\|\le B}\ \frac1n
   \Bigl\langle\mathbf w,\ \sum_i \varepsilon_i\mathbf x_i\Bigr\rangle
 = \frac Bn\,\Bigl\|\sum_{i=1}^n \varepsilon_i\mathbf x_i\Bigr\| .
$$

对 $\boldsymbol\varepsilon$ 取期望即得命题中的等式。为得到上界，利用平方根的凹性
（$\mathbb{E}\|\cdot\|\le\sqrt{\mathbb{E}\|\cdot\|^2}$）并展开范数的平方：

$$
\mathbb{E}_{\boldsymbol\varepsilon}\Bigl\|\sum_i\varepsilon_i\mathbf x_i\Bigr\|
 \le \sqrt{\sum_{i,j} \mathbb{E}[\varepsilon_i\varepsilon_j]\,
   \langle\mathbf x_i,\mathbf x_j\rangle}
 = \sqrt{\sum_i \|\mathbf x_i\|^2}
 \le r\sqrt n .
$$

所有交叉项都消失，因为独立公平符号对 $i\ne j$ 满足
$\mathbb{E}[\varepsilon_i\varepsilon_j]=0$。乘以 $B/n$ 得到 $Br/\sqrt n$。
$\blacksquare$

:numref:`fig_mdl-gen-rademacher` 的 (a) 图说明了这个证明的第一步：对任何符号模式，最优权重
向量都简单地与输入的带符号和方向对齐。

值得注意的是，这个证明中只有一步引入了松弛。由于恒等式
$\mathbb{E}\|\sum_i\varepsilon_i\mathbf x_i\|^2=\sum_i\|\mathbf x_i\|^2$ 是精确的，全部
差距都来自把带符号和的平均长度替换为其均方根长度。当长度在符号模式之间变化很小时，这个
不等式是紧的。对图中的八个点，松弛为 11%（$0.316$ 对 $0.354$）。在二维中，许多分布良好的
单位向量的带符号和表现得像一个二维高斯向量，其平均长度是均方根长度的
$\sqrt\pi/2\approx0.89$ 倍，所以无论 $n$ 多大，松弛都保持在 11% 附近。然而在二十维中，由
:numref:`subsec_mdl-thin-shell` 的薄壳现象，带符号和的长度紧密集中在其均方根附近，松弛降到
约 1%。

注意 :eqref:`eq_mdl-linear-rademacher` 中缺少了什么：输入维数 $d$ 完全没有出现。它只通过
$B$ 与 $r$ 间接进入。在这个界中，线性模型的容量由权重范数与输入半径的乘积决定，无论它作用于
十个特征还是百万个特征。这为权重衰减（:numref:`sec_weight_decay`）提供了干净的理论动机：保持
$\|\mathbf w\|$ 小会收缩包含训练模型的函数类。这种与维数无关的行为也不限于线性模型：一个输出
权重 $\ell_1$ 范数至多为 $B_1$、隐藏权重向量 $\ell_2$ 范数至多为 $B_2$ 的两层 ReLU 网络，
其 Rademacher 复杂度至多为 $2B_1B_2r/\sqrt n$，与宽度无关（习题
:exref:`ex_mdl-generalization-bounds-two-layer-norm-bound`）。

细心的读者可能提出一个自然的反对意见：命题要求在看到数据*之前*固定半径 $B$，而训练后权重向量
的范数只有在训练*之后*才已知。这个反对意见是有效的，对一族半径取联合界即可解决。把定理应用于
每个半径 $B_j=2^j$，失败概率取 $\delta_j=\delta/(j(j+1))$（它们之和为 $\delta$），并在包含
拟合权重向量的最小 $B_j$ 处评估该界。对 $\|\mathbf w\|>1$，这在复杂度项上至多多花一个因子
$2$，并加上一个温和的 $\sqrt{\log\log\|\mathbf w\|/n}$ 惩罚（习题
:exref:`ex_mdl-concentration-generalization-margin-bound`）。

在把 :eqref:`eq_mdl-linear-rademacher` 变成线性分类器的泛化界之前，还差一环。均匀收敛
定理需要*损失*类 $\mathcal G$ 的复杂度，而我们的命题界定的是*预测器*类 $\mathcal F$。一个
Lipschitz 损失把两者连接起来。

**引理（收缩）** :cite:`Boucheron.Lugosi.Massart.2013`。*设
$\phi_1,\ldots,\phi_n:\mathbb{R}\to\mathbb{R}$ 各自是 $L$-Lipschitz 的。则对任何函数类
$\mathcal F$ 与点 $\mathbf x_1,\ldots,\mathbf x_n$，*

$$
\mathbb{E}_{\boldsymbol\varepsilon}\Bigl[\sup_{f\in\mathcal F}\sum_{i=1}^n
 \varepsilon_i\,\phi_i\bigl(f(\mathbf x_i)\bigr)\Bigr]
 \le L\,\mathbb{E}_{\boldsymbol\varepsilon}\Bigl[\sup_{f\in\mathcal F}
 \sum_{i=1}^n\varepsilon_i\,f(\mathbf x_i)\Bigr].
$$
:eqlabel:`eq_mdl-contraction`

用平实的话说，把一个函数类与至多把距离拉伸 $L$ 倍的变换复合，至多把它 Rademacher 复杂度乘以
$L$。允许每个 $\phi_i$ 不同，正是有监督损失所需要的：在第 $i$ 个样本处，$\phi_i$ 是映射
$u\mapsto\ell(u,y_i)$，标签 $y_i$ 固定。不需要中心化条件，因为给 $\phi_i$ 加上常数 $c$ 会使
和偏移 $c\,\varepsilon_i$，其期望为零。我们不加证明地陈述这个收缩引理。

均匀收敛定理还要求损失有界于 $[0,1]$。常见的训练损失如合页损失和逻辑损失是无界的：在我们
范数有界的线性类上它们可达约 $1+Br$，所以直接应用定理需要除以此最大值并对缩放后的损失作界。
分析上更干净的选择是本身就有界的损失：作用于分类间隔 $u=yf(\mathbf x)$ 的*斜坡损失*，

$$
\phi_\gamma(u)=\min\bigl\{1,\max\{0,\,1-u/\gamma\}\bigr\}.
$$

斜坡损失在出错时（$u\le0$）等于 $1$，当预测正确且至少达到间隔 $\gamma$（$u\ge\gamma$）
时降到 $0$，中间线性插值。它处处是 0-1 损失的上界，并且是 $(1/\gamma)$-Lipschitz 的，如
:numref:`fig_mdl-gen-ramp-margin` 所示。

![斜坡损失 $\phi_\gamma$（蓝色）作为间隔 $u=yf(\mathbf{x})$ 的函数，以及 0-1 损失 $\mathbf{1}\{u\le0\}$（虚线）。两者除 $0<u<\gamma$（阴影区）外一致；在该区域预测正确的程度小于间隔，斜坡以斜率 $-1/\gamma$ 下降。](../img/mdl-prob-gen-ramp-margin.svg)
:label:`fig_mdl-gen-ramp-margin`

记 $\hat R_\gamma(\mathbf w)=\frac1n\sum_i\phi_\gamma(y_i\langle\mathbf w,\mathbf x_i\rangle)$
为样本上的经验斜坡损失。当每个输入满足 $\|\mathbf x\|\le r$ 时，把收缩引理与我们的线性类命题
结合，可把损失类复杂度界定为 $Br/(\gamma\sqrt n)$。把它代入
:eqref:`eq_mdl-rademacher-bound` 得到一个*间隔界*：以至少 $1-\delta$ 的概率，对所有满足
$\|\mathbf w\|\le B$ 的 $\mathbf w$ 同时成立，

$$
P\bigl(y\langle\mathbf w,\mathbf x\rangle\le0\bigr)
 \le \hat R_\gamma(\mathbf w) + \frac{2Br}{\gamma\sqrt n}
 + \sqrt{\frac{\log(1/\delta)}{2n}} .
$$
:eqlabel:`eq_mdl-margin-bound`

左端是真实的分类错误率，右端是训练斜坡损失加上两个可计算的项。为了感受这些数字的规模，取一个
示例性设定 $Br/\gamma=10$、$n=50{,}000$、$\delta=0.05$（选择这个比值，而不是在某个具体数据集
上测量它）。复杂度项为 $0.089$，置信项为 $0.005$，合计 $0.095$。因此，在 $B=10\gamma/r$ 事先
固定的情况下，类中任何以间隔 $\gamma$ 分开其训练集的线性分类器，都以 95% 的置信度保证真实错误
率低于 $9.5\%$。相反，强迫一个线性模型以间隔 $\gamma$ 拟合随机标签会推高 $Br/\gamma$：超过
$Br/\gamma\approx10.6$ 时两个惩罚项之和超过 $0.1$，而在 $Br/\gamma\approx110$ 附近仅复杂度项
就达到 $1$，使该界变得空洞。

### 数值中的 Rademacher 复杂度
:label:`subsec_mdl-coin-flips-code`

由于 :eqref:`eq_mdl-linear-rademacher` 把线性类的经验 Rademacher 复杂度表示为期望欧几里得
范数，我们可以通过对随机符号向量取平均直接估计它。下面我们针对 $d=2$、$20$ 和 $1{,}000$ 维中
的 50 个单位范数点这样做。我们的松弛分析预测：在二维中估计值比界 $Br/\sqrt n=1/\sqrt{50}$ 低约
11%，而一旦达到二十维，就落在界的大约 1% 以内。

```{.python .input #mdl-concentration-generalization-coin-flips-in-code}
n, B, num_signs = 50, 1.0, 2000
signs = rng.choice([-1.0, 1.0], size=(num_signs, n))  # rows: sign vectors
for d in (2, 20, 1000):
    X = rng.standard_normal((n, d))
    X /= np.linalg.norm(X, axis=1, keepdims=True)       # ||x_i|| = r = 1
    sup_corr = B * np.linalg.norm(signs @ X, axis=1) / n  # closed-form sup
    print(f'd = {d:4d}: Monte-Carlo R_S = {sup_corr.mean():.3f}, '
          f'bound B r / sqrt(n) = {B / np.sqrt(n):.3f}')
```

蒙特卡罗估计在平面上落在 $0.125$ 左右，在 20 和 1,000 维中落在 $0.139$ 到 $0.141$ 之间，
紧贴 $0.141$ 的界，正如预测的那样。把维数从 20 增加到 1,000 五十倍，复杂度保持不变。

在谱系的另一端，是一个丰富到足以*插值*的类，即它能在训练样本上精确复现任何标签指派。考虑在
$p=2n$ 个标准高斯特征上的最小二乘，其中特征矩阵
$\boldsymbol\Phi\in\mathbb{R}^{n\times p}$ 以 $n$ 个点的特征向量为行。使用
:numref:`subsec_mdl-pseudoinverse` 中的伪逆，解
$\mathbf w=\boldsymbol\Phi^+\boldsymbol\varepsilon$ 对每个符号向量
$\boldsymbol\varepsilon$ 都返回最小范数插值函数，按构造在每个模式上达到相关性 $1$。我们的命题
告诉我们容纳所有这些拟合需要多大的权重球：任何能插值每个符号模式的类都必须有
$\widehat{\mathfrak R}_S\ge1$，而 :eqref:`eq_mdl-linear-rademacher` 把它界定为
$Br/\sqrt n$，因此任何包含全部插值函数的球都必须满足 $Br/\sqrt n\ge1$。实际拟合离这个下界有
多近？接下来我们拟合 2,000 个随机符号向量，把它们的权重范数与理论预测
$\sqrt{n/(p-n-1)}$（在习题
:exref:`ex_mdl-concentration-generalization-fitting-random-signs` 中推导）比较，并对包含它们
的最小球评估 $Br/\sqrt n$。

```{.python .input #mdl-generalization-bounds-rademacher-complexity-in-numbers-1}
p = 2 * n                                     # more features than points
Phi = rng.standard_normal((n, p))
W = np.linalg.pinv(Phi) @ signs.T             # min-norm fit of each sign vector
w_norm = np.linalg.norm(W, axis=0)
r = np.linalg.norm(Phi, axis=1).max()         # input radius: largest row norm
row_norm = np.linalg.norm(Phi, axis=1).mean()
print(f'mean ||w|| = {w_norm.mean():.2f} (predicted '
      f'{np.sqrt(n / (p - n - 1)):.2f}), largest {w_norm.max():.2f}')
print(f'typical fit: mean ||w|| * mean row norm / sqrt(n) = '
      f'{w_norm.mean() * row_norm / np.sqrt(n):.2f}')
print(f'r = {r:.1f}, B r / sqrt(n) with B = largest ||w||: '
      f'{w_norm.max() * r / np.sqrt(n):.1f}')
```

每个拟合的权重范数都接近 $1$，而 $\boldsymbol\Phi$ 各行的平均长度接近 $\sqrt p=10$，使典型
拟合处于 $\|\mathbf w\|r/\sqrt n\approx1.4$。在 2,000 个符号模式上，最大权重范数落在 $1.3$ 到
$1.8$ 之间，最长行落在 $11$ 到 $12.5$ 之间，因此包含全部 2,000 个拟合的球有 $Br/\sqrt n$ 在
$2$ 到 $3$ 之间。因此插值纯噪声所需的范数只是理论下界的 1.5 到 3 倍：即便在
$Br/\sqrt n$ 不再有信息量的区间，线性类界仍几乎紧。

同样的算术直接适用于神经网络。考虑某个架构能表示的所有分类器构成的类。只要在随机符号
$\boldsymbol\varepsilon$ 上训练能找到几乎在每个点上都与之匹配的函数，
:eqref:`eq_mdl-rademacher` 中的上确界对该 $\boldsymbol\varepsilon$ 就接近 $1$；如果这对典型
符号向量也成立，Rademacher 复杂度本身就接近 $1$。在 :numref:`subsec_random_labels` 中，一个
MLP 在其训练图像上以零误差拟合随机标签，与 :citet:`zhang2021understanding` 的图像分类实验
相呼应。（那些实验只测试了十个类下的少数几种标记，因此是经验证据而非形式证明。）于是损失复杂度
的两倍接近 $1$，:eqref:`eq_mdl-rademacher-bound` 允许任何测试误差。然而同一个网络在真实标签上
训练时泛化良好。因此，决定其测试误差的东西对整个函数类的任何最坏情形界都是不可见的：它取决于
数据、优化器，以及训练所到达的具体解。为了看清这一点，我们转向一个学习到的解可以闭式分析的
模型。

## 插值与双下降

在 :numref:`subsec_double_descent` 中，我们扫描了一个隐藏层冻结在随机初始化的网络的宽度
$h$。测试误差在 $h=n$ 处出现尖峰，那正是插值首次成为可能的阈值，隐藏表示的最小奇异值在此坍塌；
随着 $h$ 继续增长，测试误差又回落。这里我们在合成数据上重建这一构造，使得机制的每一环都能显式
计算，并在正文叙述之外加入两个要素：用奇异值表示拟合权重的闭式公式，以及把测试误差分解为真实
目标引起的部分与标签噪声引起的部分。特征是
$\boldsymbol\phi(\mathbf x)=\mathrm{ReLU}(\mathbf V\mathbf x)$，其中 $\mathbf V$ 是冻结的随机
矩阵，这被称为*随机特征*模型 :cite:`Rahimi.Recht.2007`，我们只拟合线性输出头 $\mathbf w$。
初读的读者可以跳过这一部分而不失本章的脉络。

### 最小范数插值函数
:label:`subsec_mdl-min-norm-interpolant`

为了理解为什么插值阈值 $p=n$ 表现得如此剧烈，让我们把解写成闭式。有 $p$ 个特征和 $n$ 个训练点
时，把训练特征向量堆叠为 $\boldsymbol\Phi\in\mathbb{R}^{n\times p}$ 的各行，并拟合
$\mathbf w=\boldsymbol\Phi^+\mathbf y$。在 $p=n$ 以下，这是普通最小二乘；在 $p=n$ 以上，它是
最小欧几里得范数的插值函数。

最小范数插值函数并非在众多插值函数中的任意选择：它是训练所找到的那一个。平方损失的梯度
$\boldsymbol\Phi^\top(\boldsymbol\Phi\mathbf w-\mathbf y)$ 是训练特征向量的组合，因此从
$\mathbf w=\mathbf 0$ 开始的梯度下降永远不会离开 $\boldsymbol\Phi$ 的行空间。该行空间中唯一的
插值函数就是 $\boldsymbol\Phi^+\mathbf y$，梯度下降收敛到它而无需任何范数惩罚。优化器在许多
同样好地拟合数据的解中偏好某一个，这被称为它的*隐式偏差*。

奇异值分解照亮了三种情形：阈值以下、阈值处和阈值以上。假设 $\boldsymbol\Phi$ 满秩
$q=\min(n,p)$，奇异值分解为
$\boldsymbol\Phi=\sum_{i=1}^q\sigma_i\mathbf u_i\mathbf v_i^\top$，其中
$\sigma_1\ge\cdots\ge\sigma_q>0$。则伪逆解为

$$
\mathbf w=\boldsymbol\Phi^+\mathbf y=\sum_{i=1}^{q}
 \frac{\langle\mathbf u_i,\mathbf y\rangle}{\sigma_i}\,\mathbf v_i .
$$
:eqlabel:`eq_mdl-svd-interpolant`

$\mathbf y$ 沿左奇异向量 $\mathbf u_i$ 的每个分量都被其奇异值 $\sigma_i$ 除，因此最小奇异值
$\sigma_{\min}=\sigma_q$ 充当最强的放大器。$\mathbf y$ 落在 $\mathbf u_q$ 方向上的任何分量都会
以 $1/\sigma_{\min}$ 的倍数进入 $\mathbf w$，而这种放大会同时作用于标签噪声和特征近似得不好的
那部分真实目标。

当 $p<n$ 时，拟合预测 $\boldsymbol\Phi\mathbf w$ 只是把 $\mathbf y$ 投影到
$\mathbf u_i$ 张成的 $p$ 维空间上，其余部分留作训练残差。然而在 $p=n$ 时，这 $n$ 个方向张成
整个 $\mathbb{R}^n$：拟合变得精确，没有残差来吸收表示不佳的分量。方形的随机 ReLU 特征矩阵几乎
必然可逆，却很少*良*条件：其最小奇异值通常极小，而由
:numref:`subsec_mdl-condition-number` 的条件数分析，解会沿 $\mathbf v_q$ 方向猛增。在 $p=n$
之外增加特征，使矩阵有额外的空间来张成 $\mathbb{R}^n$，$\sigma_{\min}$ 随之回升。

越过阈值后，只要特征集是嵌套的（$(p+1)$ 个特征的模型保留全部 $p$ 个先前特征并追加一个），
解范数只能随着特征增加而减小。这可由 :numref:`subsec_double_descent` 的填充论证推出：给新特征
赋零权重，就把最小范数 $p$ 特征插值函数变成一个范数相同的合法 $(p+1)$ 特征插值函数，因此新的
最小范数不可能更大。注意这种单调性依赖于精确插值。在 $p=n$ 以下，最小二乘拟合并不插值，其范数
实际上随 $p$ *增长*：在下面的扫描中，它从 $p=2$ 时的约 $0.5$ 攀升到 $p=15$ 时的近 $2$。

我们的线性类界提示了一个沿扫描过程监测的自然量：*容量乘积*
$\|\mathbf w\|\cdot\max_i\|\boldsymbol\phi(\mathbf x_i)\|/\sqrt n$，它对应于包含拟合权重的
最小球的 $Br/\sqrt n$。我们纯粹把它当作诊断量借用，而非形式化的界，因为这次扫描在无界回归目标
上使用平方损失，而不是有界的分类损失。越过阈值后，特征半径像 $\sqrt p$ 那样增长而
$\|\mathbf w\|$ 收缩，所以该乘积的净行为事先并不明显。

### 双下降扫描
:label:`subsec_mdl-double-descent-example`

让我们在一个具体问题上观察这些量如何一起移动。我们从 $d=15$ 维的线性教师
$y=\langle\boldsymbol\beta,\mathbf x\rangle$ 中抽取 $n=40$ 个训练点，取
$\|\boldsymbol\beta\|=1$，标签噪声为标准差 $0.1$ 的高斯噪声。我们构造嵌套的 ReLU 随机特征，
并通过 `pinv` 拟合线性头，在 $p=40$ 以下给出最小二乘，以上给出最小范数插值函数。我们让 $p$ 从
$2$ 扫描到 $400$，包括 $p=39$、$40$ 和 $41$，以便把阈值处的尖峰清晰地分辨出来。对每个 $p$，
我们记录测试 MSE、训练 MSE、$\|\mathbf w\|$、$\sigma_{\min}$ 和容量乘积，以及
:numref:`subsec_mdl-benign-overfitting` 中分析的测试误差的两个分量：*干净部分*（拟合无噪声
标签的测试误差）与*噪声部分*（标签噪声注入的额外测试误差）。对 20 次独立试验取中位数使曲线保持
可读。

```{.python .input #mdl-concentration-generalization-double-descent-in-twenty-five-lines}
n, n_test, d_in, p_max, trials, noise = 40, 500, 15, 400, 20, 0.1
p_grid = np.array([2, 5, 10, 15, 20, 25, 30, 35, 38, 39, 40, 41, 42, 45, 50,
                   60, 80, 120, 200, 400])
keys = ('test', 'train', 'norm', 's_min', 'capacity', 'clean', 'noise',
        'ratio_q', 'ratio')
stats = np.zeros((len(keys), trials, len(p_grid)))
ols = np.zeros(trials)                               # least squares on x itself
for tr in range(trials):
    beta = rng.standard_normal(d_in)
    beta /= np.linalg.norm(beta)                     # teacher: y = <beta, x>
    X, X_te = (rng.standard_normal((size, d_in)) for size in (n, n_test))
    y_clean, y_te = X @ beta, X_te @ beta
    y = y_clean + noise * rng.standard_normal(n)     # noisy training labels
    ols[tr] = np.mean((X_te @ np.linalg.lstsq(X, y, rcond=None)[0] - y_te) ** 2)
    V = rng.standard_normal((p_max, d_in)) / np.sqrt(d_in)
    Phi, Phi_te = np.maximum(X @ V.T, 0), np.maximum(X_te @ V.T, 0)
    for j, p in enumerate(p_grid):                   # nested feature prefixes
        F, F_te = Phi[:, :p], Phi_te[:, :p]
        P = np.linalg.pinv(F)                        # least squares / min norm
        w = P @ y
        r = np.linalg.norm(F, axis=1).max()          # feature radius
        _, S, Vt = np.linalg.svd(F, full_matrices=False)
        ratio = ((np.linalg.norm(F_te @ Vt.T, axis=0) ** 2 / n_test)
                 / (S ** 2 / n))                     # test/train feature power
        stats[:, tr, j] = (
            np.mean((F_te @ w - y_te) ** 2),                 # test MSE
            np.mean((F @ w - y) ** 2),                       # training MSE
            np.linalg.norm(w),                               # ||w||
            S.min(),                                         # sigma_min
            np.linalg.norm(w) * r / np.sqrt(n),              # capacity
            np.mean((F_te @ (P @ y_clean) - y_te) ** 2),     # clean part
            noise ** 2 * np.linalg.norm(F_te @ P) ** 2 / n_test,  # noise part
            ratio[-1], ratio.mean())                 # along v_q, average
med = dict(zip(keys, np.median(stats, axis=1)))
```

下图在对数坐标轴上绘制测试 MSE、解范数和容量乘积的中位数。

```{.python .input #mdl-generalization-bounds-a-double-descent-sweep-1}
d2l.plot([p_grid] * 3 + [[n, n]],
         [med['test'], med['norm'], med['capacity'], [1e-2, 1e2]],
         'number of random features p', 'median over 20 runs',
         legend=['test MSE', '||w||', 'capacity', 'p = n'], xscale='log',
         yscale='log', fmts=('-', 'm--', 'g-.', 'k:'), figsize=(6, 3.5))
```

下表在七个有代表性的特征数处打印完整分解。最后两列属于
:numref:`subsec_mdl-benign-overfitting`，最后一行报告直接在原始输入上做最小二乘的经典基线。

```{.python .input #mdl-generalization-bounds-a-double-descent-sweep-2}
print('   p ' + ' '.join(f'{key:>8}' for key in keys))
for p in (15, 38, 40, 42, 50, 80, 400):
    row = [med[key][p_grid == p][0] for key in keys]
    print(f'{p:4d} ' + ' '.join(f'{v:8.2g}' for v in row))
print(f'least squares on the {d_in} raw inputs: test MSE {np.median(ols):.4f}')
```

这张表最好分三种情形来读：阈值以下、阈值处和阈值以上。

*阈值以下*，模型表现经典：参数少于训练点。其测试误差先从 $p=2$ 时的约 $1$ 降到 $p=15$ 附近的
约 $0.65$–$0.85$，然后随着 $p$ 接近 $40$ 再次攀升，勾勒出熟悉的经典 U 形曲线。在把任何东西与
这种情形比较之前，有两点至关重要。第一，即使在其最佳处，这种经典拟合也很弱：目标的方差为 $1$
（始终预测零的误差），所以 U 形曲线的最小值至多消除约三分之一的方差。第二，存在一个好得多的
经典模型。由于真实的教师在 15 个原始输入中是线性的，直接在这些原始输入上做普通最小二乘的期望
测试误差为 $0.01\cdot15/(40-15-1)\approx0.006$（噪声方差乘以 $d=15$ 时的 $d/(n-d-1)$），
输出的最后一行证实了这一点。随机特征模型在设计中就处于劣势：它必须从 ReLU 脊重建一个线性函数，
而四十个点对此远远不够。

*在阈值处*，三列同步变化。训练误差从 $p=38$ 时的几倍 $10^{-3}$ 骤降到约 $10^{-28}$，达到
浮点精度内的精确插值。同时，最小奇异值降到 $0.01$–$0.04$ 左右，比 $p=38$ 或 $p=42$ 时
小好几倍。由于 :eqref:`eq_mdl-svd-interpolant` 要除以 $\sigma_{\min}$，解爆炸了：$\|\mathbf w\|$
跳到 $10$ 到 $30$ 之间，测试 MSE 猛增到 $10$ 到 $70$ 之间，比 U 形曲线最小值高一到两个数量级。
这些范围之所以宽，是因为尖峰是重尾的，就像方形高斯矩阵
$\mathbb{E}[1/\sigma_{\min}^2]=\infty$ 一样；即使对 20 次试验取中位数，每次运行之间也会明显
波动。

*越过阈值后*，一切猛增的东西都回落。最小奇异值在 $p=400$ 时恢复到约 $2.8$。正如填充论证所
保证的，$\|\mathbf w\|$ 在每次试验中都单调下降（不只是中位数），达到约 $0.4$。测试 MSE 随之
下降，在 $p=80$ 时约为 $0.2$，在 $p=400$ 时为 $0.04$–$0.07$。与此同时，有一列完全沉默了：在
$p=40$ 之后的任何位置训练误差都为零（在浮点精度内），因此任何基于训练损失的准则都无法把
$p=42$ 与 $p=400$ 区分开，尽管它们的测试误差相差一个数量级以上。解范数、$\sigma_{\min}$ 和
容量乘积都能清楚地区分它们。

那么，这次扫描实际证明了什么？比那条戏剧性曲线乍看之下所暗示的要少。在随机特征的嵌套族内，
最宽的模型以约十倍的幅度胜过所有更窄的模型，包括最佳欠参数化模型，甚至远在它记住所有标签
噪声之后。这是一个真实而令人惊讶的现象。然而它仍然以另一个十倍的幅度输给在原始输入上的
普通最小二乘。插值模型能否胜过设定良好的小模型是另一个问题，而这里的答案是不能。

容量乘积在 $p=40$ 时于 10 到 35 附近达到峰值，在 $p=400$ 时回落到约 $1.2$–$1.3$。它的
形状与测试曲线相仿，但我们不应把它误当作泛化证书：本节没有任何定理覆盖无界的平方损失，该乘积
对目标的重新缩放并不不变，而且 $B$ 是从拟合解中读出的，而不是在看到数据之前固定的。

最后注意，标签噪声*并非*尖峰的成因。用 `noise = 0` 重跑扫描会产生高度几乎相同的尖峰，表格
说明了原因：在 $p=40$ 时，测试误差的干净部分已经大于噪声部分，通常大好几倍。由于线性教师无法
写成 ReLU 特征的有限组合，沿 $\mathbf u_q$ 的近似误差才是 $\sigma_{\min}$ 所除的东西。如果我们
把教师换成前十个特征的精确线性组合并去掉噪声，尖峰就完全消失（习题
:exref:`ex_mdl-generalization-bounds-square-case`）。

### 良性过拟合
:label:`subsec_mdl-benign-overfitting`

还剩一个谜题。在 $p=400$ 时，模型以零残差插值每个带噪声的训练标签，却取得了扫描中最低的
测试误差。为什么在那里拟合噪声造成的损害如此之小？

我们可以通过把测试误差分成两个可计算的部分来回答。把带噪声的训练标签写成
$\mathbf y=\mathbf y_0+\boldsymbol\xi$，其中 $\mathbf y_0$ 是无噪声标签，
$\boldsymbol\xi$ 是每个样本方差 $\sigma_\xi^2=0.01$ 的独立噪声。由伪逆的线性性，
$\mathbf w=\boldsymbol\Phi^+\mathbf y_0+\boldsymbol\Phi^+\boldsymbol\xi$，于是测试预测分解为
$\boldsymbol\Phi_{\mathrm{te}}\boldsymbol\Phi^+\mathbf y_0+\boldsymbol\Phi_{\mathrm{te}}\boldsymbol\Phi^+\boldsymbol\xi$。
由于 $\boldsymbol\xi$ 均值为零，交叉项在期望中消失，留下对 $n_{\mathrm{te}}$ 个测试点的期望
测试 MSE 的精确分解：

$$
\begin{aligned}
\mathbb{E}_{\boldsymbol\xi}\bigl[\textrm{test error}\bigr]
 &= \underbrace{\frac{1}{n_{\mathrm{te}}}\bigl\|\boldsymbol\Phi_{\mathrm{te}}\boldsymbol\Phi^+\mathbf y_0-\mathbf y_{\mathrm{te}}\bigr\|^2}_{\textrm{clean part}} \\
 &\quad + \underbrace{\frac{\sigma_\xi^2}{n_{\mathrm{te}}}\bigl\|\boldsymbol\Phi_{\mathrm{te}}\boldsymbol\Phi^+\bigr\|_F^2}_{\textrm{noise part}} .
\end{aligned}
$$

我们表格的 `clean` 与 `noise` 两列打印这两个项。在 $p=40$ 时，噪声部分约为 $1$ 到 $4$
（是 $0.01$ 标签噪声方差的一百倍或更多），而干净部分更大。到 $p=42$ 时噪声部分降到十分之几，
$p=80$ 时约为 $0.02$，$p=400$ 时略低于 $0.01$。在同一区间内，干净部分从峰值处的约 8–60 降到
$p=400$ 时的约 $0.05$，因此越过阈值后的改进大多来自更好地近似目标。

为什么除以小奇异值——正是在 $p=40$ 时制造尖峰的机制——在 $p=400$ 时变得几乎无害？由
:eqref:`eq_mdl-svd-interpolant`，沿 $\mathbf u_i$ 的噪声分量以 $1/\sigma_i$ 的倍数沿
$\mathbf v_i$ 进入权重，并按测试特征沿 $\mathbf v_i$ 的分量成比例地移动测试预测。利用
$\|\boldsymbol\Phi_{\mathrm{te}}\boldsymbol\Phi^+\|_F^2=\sum_i\|\boldsymbol\Phi_{\mathrm{te}}\mathbf v_i\|^2/\sigma_i^2$
以及 $\sigma_i^2=\|\boldsymbol\Phi\mathbf v_i\|^2$，$p\ge n$ 时的噪声部分呈现出一个富有启发性的
形式

$$
\sigma_\xi^2\cdot\frac1n\sum_{i=1}^{n}
 \frac{\|\boldsymbol\Phi_{\mathrm{te}}\mathbf v_i\|^2/n_{\mathrm{te}}}
      {\|\boldsymbol\Phi\mathbf v_i\|^2/n} ,
$$

即噪声方差乘以沿每个右奇异方向 $\mathbf v_i$ 的测试特征均方能量与训练特征均方能量之比的均值。
一个极小的奇异值 $\sigma_i$ 只有在测试输入沿同一方向携带可观能量时才会造成麻烦。在 $p=n$ 时，
极小的 $\sigma_{\min}$ 是那四十个训练点的偶然产物：沿 $\mathbf v_q$，测试特征的均方通常比训练
特征大几千倍。相比之下，在 $p=400$ 时，小的 $\sigma_i$ 标记的是训练点和测试点特征都小的方向。
表的最后两列证实了这一点：`ratio_q`（沿 $\mathbf v_q$）仅约为 $2$，而 `ratio`（对所有方向取
平均）略低于 $1$，因此小的分母被小的分子抵消。这就是过拟合被称为*良性*的含义。注意良性意味着
*有界*而非零：在 $p=400$ 时，预测仍携带大约单个带噪声训练标签的方差。

:citet:`Bartlett.Long.Lugosi.Tsigler.2020` 通过输入协方差矩阵的两个有效秩，把这一现象在线性
回归中精确化，习题 :exref:`ex_mdl-concentration-generalization-benign-spectra` 直接计算了
它们。在深度神经网络中，特征本身是学习得到的，其谱在整个训练过程中演化，因此能预测训练网络
测试误差的第一性原理理论仍然遥不可及。本节中每个形式化的界都覆盖在见到数据之前选定的类中最坏
的函数，而我们部署的预测器是优化器找到的具体解。弥合这一差距——给出依赖于算法和数据而非仅依赖
函数类的保证——是本节留下的核心开放问题。

## 小结

对数据之前固定的单个函数的集中不等式，不能覆盖因为在样本上得分最高而被选中的模型。均匀收敛
通过对类中每个函数同时界定估计误差来弥补这一差距。对有限类 $\mathcal F$，Hoeffding 不等式与
联合界以在容差 $t$ 下多需要 $\log|\mathcal F|/(2t^2)$ 个样本为代价实现这一点。对无限类，用
幽灵样本做对称化把最坏差距化为与随机符号的相关性，从而在经验风险上加上损失类 Rademacher 复杂度
的两倍。对范数有界的线性模型（$\|\mathbf w\|_2\le B$，$\|\mathbf x_i\|_2\le r$），该复杂度至多
为 $Br/\sqrt n$，与维数无关。均匀收敛在灵活到足以插值任意符号模式的类上达到边界，例如拟合随机
标签的深度网络，此时界变得空洞。我们的随机特征扫描说明了为什么在这种情形下泛化仍能成功：测试
误差在 $\sigma_{\min}$ 坍塌处出现尖峰，并随着最小范数插值函数收缩而下降——这些都是学习到的解的
性质，而非整个函数类的性质。

## 习题

1. **McDiarmid 不等式。** ● :citet:`McDiarmid.1989` 的不等式把 Hoeffding 不等式从和推广
   到具有*有界差分*的函数。假设只改变 $g(x_1,\ldots,x_n)$ 的第 $i$ 个自变量至多使其值移动
   $c_i$，且 $X_1,\ldots,X_n$ 相互独立。则

   $$P\bigl(g(X_1,\ldots,X_n)-\mathbb{E}[g(X_1,\ldots,X_n)]\ge t\bigr)\le\exp\left(-\frac{2t^2}{\sum_{i=1}^n c_i^2}\right),$$

   并且下尾也有同样的界。请接受这个陈述；其证明用到鞅。
    1. 由它恢复独立项 $X_i\in[a_i,b_i]$ 之平均的 Hoeffding 不等式。
    1. 设 $\Phi(S)=\sup_{g\in\mathcal G}\bigl(R(g)-\hat R_S(g)\bigr)$，其中损失类
       $\mathcal G$ 取值于 $[0,1]$。证明 $\Phi$ 具有有界差分 $c_i=1/n$。把 McDiarmid
       不等式与正文的对称化界
       $\mathbb{E}_S[\Phi(S)]\le 2\mathfrak R_n(\mathcal G)$ 结合，导出
       :eqref:`eq_mdl-rademacher-bound`。
    1. 对 $[0,1]$ 中的数据，样本均值具有有界差分 $1/n$。构造一个 $[0,1]$ 中奇数大小 $n$ 的
       样本，使改变一个点就使样本中位数移动 $1$。这对用 McDiarmid 不等式为
       :numref:`sec_mdl-statistics` 中中位数自助法估计加上误差条意味着什么？
   :exlabel:`ex_mdl-concentration-generalization-mcdiarmid-s-inequality`

1. **Massart 引理与 $\ell_1$ 球。** ● 有限类的 Massart 引理与 $\ell_1$ 有界线性类的
   Rademacher 复杂度都依赖于一个关于次高斯变量期望最大值的界。
    1. 设 $Z_1,\ldots,Z_N$ 中心化且为方差代理 $\sigma^2$ 的次高斯变量，即对所有
       $\lambda$ 有 $\mathbb{E}[e^{\lambda Z_j}]\le e^{\lambda^2\sigma^2/2}$，但不一定
       独立。通过把 $e^{\lambda \mathbb{E}[\max_j Z_j]}$ 界定为
       $\sum_j \mathbb{E}[e^{\lambda Z_j}]$ 并对 $\lambda>0$ 优化，证明
       $\mathbb{E}[\max_j Z_j]\le\sigma\sqrt{2\log N}$。由此推出取值于 $[-1,1]$ 的有限类的
       Massart 引理 $\widehat{\mathfrak R}_S(\mathcal F)\le\sqrt{2\log|\mathcal F|/n}$。
    1. 设 $\mathcal F=\{\mathbf x\mapsto\langle\mathbf w,\mathbf x\rangle:
       \|\mathbf w\|_1\le B\}$，且对所有 $i$ 有 $\|\mathbf x_i\|_\infty\le r$。仿照
       :eqref:`eq_mdl-linear-rademacher` 的证明，用对偶
       $\sup_{\|\mathbf w\|_1\le B}\langle\mathbf w,\mathbf
       v\rangle=B\|\mathbf v\|_\infty$ 代替 Cauchy--Schwarz，证明
       $\widehat{\mathfrak R}_S(\mathcal F)\le Br\sqrt{2\log(2d)/n}$。为什么现在维数 $d$
       出现了，而且只是对数地出现？
    1. 设输入位于 $\{-1,+1\}^d$，目标权重向量有 $k$ 个非零元，每个等于 $\pm1$。把 (b) 的
       界与 :eqref:`eq_mdl-linear-rademacher` 比较，各自取包含目标的最小半径 $B$。当
       $d=10^4$ 时，对哪些 $k$，$\ell_1$ 界更小？
   :exlabel:`ex_mdl-concentration-generalization-massart-l1`

1. **间隔界。** ● 设 $\mathcal F=\{\mathbf x\mapsto\langle\mathbf
   w,\mathbf x\rangle:\|\mathbf w\|_2\le B\}$ 且 $\|\mathbf x\|_2\le r$，
   标签 $y\in\{-1,+1\}$，斜坡损失
   $\phi_\gamma(u)=\min\{1,\max\{0,1-u/\gamma\}\}$ 在固定 $\gamma>0$ 下作用于间隔
   $u=yf(\mathbf x)$。
    1. 证明 $\phi_\gamma(yf(\mathbf x))$ 至少是 0-1 损失
       $\mathbf 1\{yf(\mathbf x)\le 0\}$，且 $\phi_\gamma$ 是 $(1/\gamma)$-Lipschitz 的。
       证明把每个预测 $f(\mathbf x_i)$ 乘以固定标签 $y_i$ 不改变
       $\widehat{\mathfrak R}_S(\mathcal F)$。
    1. 把 (a)、收缩引理 :eqref:`eq_mdl-contraction`、:eqref:`eq_mdl-rademacher-bound`
       和 :eqref:`eq_mdl-linear-rademacher` 组合成 :eqref:`eq_mdl-margin-bound`。对
       $n=50{,}000$ 与 $\delta=0.05$，求使复杂度项与置信项之和保持在 $0.1$ 以下的最大比值
       $Br/\gamma$。
    1. 该界对在抽取数据之前固定的半径 $B$ 成立，而训练后权重向量的范数只有事后才已知。对每个
       $j\ge1$ 以半径 $B_j=2^j$ 与置信度 $\delta_j=\delta/(j(j+1))$ 应用该界，并对 $j$
       取联合界。陈述对在看到数据之后选出的、满足 $\|\mathbf w\|>1$ 的权重向量成立的界。证明
       选择半径的自由度在复杂度项上至多花费一个因子 $2$，并额外增加一个
       $\sqrt{\log\log\|\mathbf w\|/n}$ 量级的项。
   :exlabel:`ex_mdl-concentration-generalization-margin-bound`

1. [code] **拟合随机符号。** ● :numref:`subsec_mdl-coin-flips-code` 的第二个单元在
   $p=2n$ 个标准高斯特征上用 $\mathbf w=\boldsymbol\Phi^+\boldsymbol\varepsilon$ 拟合
   $2{,}000$ 个符号向量 $\boldsymbol\varepsilon\in\{-1,+1\}^n$，并测量拟合的范数。
    1. 设 $p<n$ 且 $\boldsymbol\Phi$ 列满秩。证明相关性
       $\frac1n\sum_i\varepsilon_i(\boldsymbol\Phi\mathbf w)_i$ 在符号上的期望为 $p/n$。
       矩阵 $\boldsymbol\Phi\boldsymbol\Phi^+$ 是一个投影。
    1. 设 $p>n$，$r$ 为 $\boldsymbol\Phi$ 的最大行范数，$B$ 大到使类
       $\{\|\mathbf w\|\le B\}$ 包含每个符号向量的一个插值函数。解释为什么此时
       $Br/\sqrt n$ 不可能小于 $1$。对 $p>n+1$ 的标准高斯 $\boldsymbol\Phi$，
       $\mathbb{E}[(\boldsymbol\Phi\boldsymbol\Phi^\top)^{-1}]=\mathbf I_n/(p-n-1)$。
       利用这个恒等式预测典型的 $\|\mathbf w\|$，以及典型的 $\|\mathbf w\|$ 乘以
       $\boldsymbol\Phi$ 的典型行范数再除以 $\sqrt n$，作为 $p$ 与 $n$ 的函数。
    1. 对 $p\in\{10,25,45,55,100,400,1000\}$ 用 $n=50$ 重跑该单元（对 $p<n$ 打印相关性
       而非范数），并与 (a) 和 (b) 比较。当 $p\to\infty$ 时 (b) 的容量值如何变化，为什么
       取最大行范数的版本仍保持在 $1$ 以上？
   :exlabel:`ex_mdl-concentration-generalization-fitting-random-signs`

1. [code] **排行榜攻击。** ●● 一个排行榜报告每个提交的标签向量在 $n=4{,}000$ 个样本、
   标签 $\mathbf y\in\{0,1\}^n$ 的留出集上的 0-1 损失。:citet:`Blum.Hardt.2015` 的*提升
   攻击*不使用任何任务知识：提交 $k$ 个均匀随机的标签向量，保留报告损失至多为
   $\tfrac12$ 的那些，并提交它们的逐坐标多数投票。在新数据上，多数投票的损失为
   $\tfrac12$。
    1. 对均匀随机的 $\mathbf y$ 和 $k\in\{10,30,100,300,1000,3000\}$ 实现该攻击，记录
       多数投票的报告损失。把它与 $\tfrac12$ 的距离同 :eqref:`eq_mdl-finite-class` 在
       $\delta=0.05$ 下对预先注册的 $k+1$ 个模型池所允许的偏差作比较。从哪个 $k$ 开始
       攻击超过这一偏差，它违背了命题的哪个假设？
    1. :citet:`Blum.Hardt.2015` 证明报告损失为 $\tfrac12-\Omega(\sqrt{k/n})$，但没有给出
       常数。用高斯近似启发式地推导它：估计被保留向量与 $\mathbf y$ 的期望超额一致度，然后
       估计约 $k/2$ 个这样的向量在一个坐标上多数正确的概率。把常数与 (a) 的测量值比较。
    1. :citet:`Blum.Hardt.2015` 的*阶梯*机制只在某提交比已发布的最佳分数高出超过一步
       $\eta$ 时才发布新分数，把它舍入到 $\eta$ 的倍数，否则重复之前的分数。面对阶梯机制，
       攻击者只能保留那些降低了已发布分数的向量。对 $\eta\in\{0.005,0.01\}$ 与
       $k\in\{100,1000,3000\}$ 实现两者。现在多数投票能比 $\tfrac12$ 低多少，这与 (a)
       的偏差相比如何？
   :exlabel:`ex_mdl-concentration-generalization-leaderboard-attack`

1. [code] **方形情形。** ● 使用 :numref:`subsec_mdl-double-descent-example` 中双下降
   实验的扫描。
    1. 由存储的范数说明嵌套单调性在阈值以下失效，并解释为什么填充论证在那里不适用。
    1. 在 $p=n$ 时，沿 :eqref:`eq_mdl-svd-interpolant` 分解 $\mathbf w$。以跨试验的中位数
       报告最小奇异方向的系数 $|\langle\mathbf u_n,\mathbf y\rangle|/\sigma_{\min}$ 与
       $\|\mathbf w\|$ 的对比。这一个方向承担了范数的多大份额？
    1. 用 `noise = 0` 重跑扫描。然后把教师换成目标
       $y=\langle\mathbf c,\boldsymbol\phi_{1:10}(\mathbf x)\rangle$，它是前十个特征的精确
       组合，$\|\mathbf c\|=1$ 且无噪声。描述两条曲线。在每种情形中，$\sigma_{\min}$ 除的
       是什么？当目标只用到十个特征时，为什么最小范数插值函数随着特征增加反而变得*更差*？
    1. 给 (c) 的目标加上标准差 $0.1$ 的标签噪声。此时测试误差在哪里最高，峰值与噪声方差
       相比如何，误差在哪里最低？
   :exlabel:`ex_mdl-generalization-bounds-square-case`

1. [extended] **良性谱。** ●●
   :citet:`Bartlett.Long.Lugosi.Tsigler.2020` 刻画了线性回归中最小范数插值函数何时具有
   小的超额风险，也就是 :numref:`subsec_mdl-benign-overfitting` 用文字描述的机制。设
   $\mathbf x\sim\mathcal N(\mathbf 0,\boldsymbol\Sigma)$，其中
   $\boldsymbol\Sigma=\operatorname{diag}(\lambda_1,\ldots,\lambda_p)$ 且
   $\lambda_1\ge\lambda_2\ge\cdots$，$y=\langle\boldsymbol\theta^*,\mathbf x\rangle+\xi$，
   $\xi\sim\mathcal N(0,\sigma^2)$，把 $n<p$ 个训练输入堆叠为
   $\mathbf X\in\mathbb R^{n\times p}$，令 $\hat{\boldsymbol\theta}=\mathbf X^+\mathbf y$。
   超额风险为
   $(\hat{\boldsymbol\theta}-\boldsymbol\theta^*)^\top\boldsymbol\Sigma
   (\hat{\boldsymbol\theta}-\boldsymbol\theta^*)$。
    1. 证明它关于噪声的期望是一个偏差项
       $\boldsymbol\theta^{*\top}(\mathbf I-\mathbf P)\boldsymbol\Sigma
       (\mathbf I-\mathbf P)\boldsymbol\theta^*$（其中
       $\mathbf P=\mathbf X^+\mathbf X$）与一个方差项
       $\sigma^2\operatorname{tr}\bigl((\mathbf X^+)^\top\boldsymbol\Sigma
       \mathbf X^+\bigr)$ 之和。实现这两项；不需要测试集。
    1. 论文的有效秩为 $\rho_k=\sum_{i>k}\lambda_i/\lambda_{k+1}$ 与
       $\varrho_k=\bigl(\sum_{i>k}\lambda_i\bigr)^2/\sum_{i>k}\lambda_i^2$。设 $k^*$
       为使 $\rho_k\ge bn$ 的最小 $k$，方差项在常数因子内为
       $\sigma^2(k^*/n+n/\varrho_{k^*})$ 量级；取 $b=1$。使用 $n=100$、$\sigma=1$、
       五个 $\lambda_i=1$ 的强方向（其中包含单位范数的 $\boldsymbol\theta^*$），以及 $q$ 个
       各为 $\lambda_i=1/q$ 的弱方向，$q\in\{100,300,10^3,3\cdot10^3,10^4\}$。把测得的
       方差与 $\sigma^2(k^*/n+n/\varrho_{k^*})$ 比较。在 $q=100$ 时会发生什么，为什么？
    1. 对截断在 $p=40n$ 的幂律谱 $\lambda_i=i^{-\alpha}$ 重复，
       $\alpha\in\{0.5,1,2\}$，$\boldsymbol\theta^*=\mathbf e_1$，
       $n\in\{50,100,200,400\}$。哪些谱的超额风险随 $n$ 减小？对其余的，是偏差还是方差
       失效，$\rho_0/n$、$k^*/n$ 和 $n/\varrho_{k^*}$ 如何体现？
   :exlabel:`ex_mdl-concentration-generalization-benign-spectra`

1. **范数而非宽度：一个两层网络。** ●● 设
   $\mathcal F_1=\{\mathbf x\mapsto\mathrm{ReLU}(\langle\mathbf v,\mathbf x\rangle):
   \|\mathbf v\|_2\le B_2\}$ 与
   $\mathcal F_2=\{\mathbf x\mapsto\sum_{j=1}^hw_j\,\mathrm{ReLU}(\langle\mathbf
   v_j,\mathbf x\rangle):\|\mathbf w\|_1\le B_1,\ \|\mathbf v_j\|_2\le B_2\}$，
   作用于满足 $\|\mathbf x_i\|\le r$ 的点上。
    1. 证明 $\widehat{\mathfrak R}_S(\mathcal F_1)\le B_2r/\sqrt n$。
    1. 证明 $\mathcal F_2$ 包含于 $B_1$ 倍的 $\mathcal F_1\cup(-\mathcal F_1)$ 的凸包中，
       并证明对一个类取凸包不改变其经验 Rademacher 复杂度。提示：
       $\sum_jw_jf_j=\|\mathbf w\|_1\sum_j\frac{|w_j|}{\|\mathbf w\|_1}(\pm f_j)$。
    1. 利用 $0\in\mathcal F_1$，证明
       $\mathbb{E}_{\boldsymbol\varepsilon}\sup_{f\in\mathcal F_1}|\sum_i\varepsilon_if(\mathbf x_i)|\le2n\,\widehat{\mathfrak R}_S(\mathcal F_1)$，
       并得出结论 $\widehat{\mathfrak R}_S(\mathcal F_2)\le2B_1B_2r/\sqrt n$。
    1. 宽度 $h$ 没有出现在界中。该界对两层上的权重衰减说明了什么？为什么它不能解释
       :numref:`subsec_random_labels` 的随机标签实验？
   :exlabel:`ex_mdl-generalization-bounds-two-layer-norm-bound`

[讨论](https://d2l.discourse.group/t/36863)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §36.10]{.kicker}

泛化界、对称化与 Rademacher 复杂度<br>**一致收敛 · 联合界 · 幽灵样本对称化 · Rademacher 复杂度 · 间隔界 · 双下降与良性过拟合**
:::
:::

::: {.slide title="1,000 枚公平硬币中的最好者显示 66 个正面"}
[Motivation & Selection Bias]{.kicker}

::: {.cols .vc}
::: {.col}
- **提前指定的一枚硬币（$m = 100$ 次抛掷）：** 由 Hoeffding 不等式，一枚公平硬币以至少 $95\%$ 的概率落在 $50 \pm 13.6$ 个正面（$[37, 63]$）内（精确值为 $99.3\%$）。
- **从 $k = 1{,}000$ 枚公平硬币中选出获胜者：** 尽管每枚硬币超过 $63$ 个正面的概率仅为 $0.0033$，在 $1{,}000$ 枚硬币中预期约有 $3.3$ 枚会越过该阈值。
- **纯粹的波动看起来像信号：** 获胜硬币通常显示 **$66$ 个正面**（$90\%$ 的试验中为 $[64, 69]$），尽管每枚硬币都完全公平。
:::

::: {.col .fig}
![](../img/mdl-prob-gen-best-of-many.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="在模型选择中模拟赢家诅咒"}
[Empirical Verification]{.kicker}

把 $1{,}000$ 枚硬币的实验重复 $2{,}000$ 次表明，单枚硬币的 $95\%$ 置信区间在应用于事后获胜者时几乎总是失效（$96\%\text{--}97\%$）：

@!mdl-generalization-bounds-the-best-of-many-coins

- **验证集就是抛硬币锦标赛：** 每个超参数配置或训练检查点都是一枚硬币，每个验证样本都是一次抛掷。
- **颠倒选择与采样的顺序：** 当我们在看到样本 $S$ *之后*选择 $\hat{f} = \operatorname{argmin}_{f \in \mathcal{F}} \hat{R}_S(f)$ 时，我们系统性地收割了最有利的向下波动。
:::

::: {.slide title="从逐点集中到一致收敛"}
[The Supremum Over a Function Class]{.kicker}

::: {.cols .vc}
::: {.col}
$$\bigl\lvert\hat{R}_S(\hat{f}) - R(\hat{f})\bigr\rvert \le \sup_{f \in \mathcal{F}} \bigl\lvert\hat{R}_S(f) - R(f)\bigr\rvert$$

- **逐点界为何失效：** 由于 $\hat{f} = \operatorname{argmin}_{f \in \mathcal{F}} \hat{R}_S(f)$ 依赖于 $S$，它会系统性地挑选经验风险中最大的下凹。
- **一致收敛的补救：** 同时对全部 $f \in \mathcal{F}$ 界定上确界，就认证了每个候选，包括 $\hat{f}(S)$。
:::

::: {.col .fig}
@fig:ch36-prob-uniform-sup
:::
:::
:::

::: {.slide title="有限函数类与联合界"}
[Logarithmic Cost of Search]{.kicker}

::: {.cols .vc}
::: {.col}
$$\sup_{f \in \mathcal{F}} \bigl\lvert\hat{R}_S(f) - R(f)\bigr\rvert \le \sqrt{\frac{\log(2\lvert\mathcal{F}\rvert/\delta)}{2n}}$$

- **搜索的对数代价：** 在 Hoeffding 的指数尾下，在 $n = 10{,}000$ 个样本上搜索 $\lvert\mathcal{F}\rvert$ 个固定模型，会把 $95\%$ 区间从 $\pm 1.36\%$（$1$ 个模型）温和地加宽到 $\pm 2.38\%$（$2{,}000$ 个模型）和 $\pm 2.96\%$（$10^6$ 个模型）。
- **多项式尾会崩溃：** 在 Chebyshev 的 $1/n$ 尾下，对 $2{,}000$ 个模型取联合界会给出空洞的 $\pm 100\%$ 界。
:::

::: {.col .fig}
@fig:ch36-prob-union-log-cost
:::
:::
:::

::: {.slide title="陷阱：自适应排行榜会破坏联合界"}
[Non-Adaptive vs. Adaptive Queries]{.kicker}

::: {.cols .vc}
::: {.col}
- **非自适应池（$\sqrt{\log k / n}$）：** 在查看留出分数*之前*固定全部 $k$ 个候选，即便 $k = 10^6$ 也能保持对数联合界。
- **自适应 Blum–Hardt 攻击（$\sqrt{k / n}$）：** 在每次查询后查看排行榜，攻击者可以提交 $k$ 个随机抛硬币向量，保留误差 $\le 1/2$ 的那些并取其多数投票——把留出误差压到 $\frac{1}{2} - \Omega(\sqrt{k/n})$，而真实误差仍是 $50\%$。
:::

::: {.col .fig .big}
@fig:ch36-prob-leaderboard-attack
:::
:::
:::

::: {.slide title="Rademacher 复杂度：与抛硬币噪声的相关性"}
[Measuring Infinite Function Classes]{.kicker}

::: {.cols .vc}
::: {.col}
$$\widehat{\mathfrak{R}}_S(\mathcal{F}) = \mathbb{E}_{\boldsymbol{\varepsilon}}\Biggl[\sup_{f \in \mathcal{F}} \frac{1}{n}\sum_{i=1}^n \varepsilon_i\,f(\mathbf{x}_i)\Biggr]$$

- **可操作的丰富程度度量：** 度量 $\mathcal{F}$ 在观测输入 $S$ 上能多好地与随机抛硬币符号 $\varepsilon_i \in \{\pm 1\}$ 对齐。
- **三个容量层级：** 单元素 $\{f\}$ 有 $\widehat{\mathfrak{R}}_S = 0$；两个常数 $\{\pm 1\}$ 有 $\mathbb{E}|\bar{\varepsilon}| \approx \sqrt{2/(\pi n)}$；$[-1, 1]$ 中的打散类有 $\widehat{\mathfrak{R}}_S = 1.0$。
:::

::: {.col .fig}
@fig:ch36-prob-rademacher-noise
:::
:::
:::

::: {.slide title="各类函数的 Rademacher 复杂度谱"}
[From Singletons to Shattering Classes]{.kicker}

Rademacher 复杂度从固定函数的零，平滑地增长到能在 $S = (\mathbf{x}_1, \dots, \mathbf{x}_n)$ 上记住任意符号模式的类的 $1$：

| 函数类 $\mathcal{F}$ | 经验 Rademacher 复杂度 $\widehat{\mathfrak{R}}_S(\mathcal{F})$ | 随样本量 $n$ 的缩放 |
| :--- | :--- | :--- |
| **单元素类** $\{f\}$ | $\mathbb{E}_{\boldsymbol{\varepsilon}}\bigl[\frac{1}{n}\sum_i \varepsilon_i f(\mathbf{x}_i)\bigr] = 0$ | 恒为 $0$（无选择） |
| **两个常数** $\{+1, -1\}$ | $\mathbb{E}_{\boldsymbol{\varepsilon}}\bigl[\lvert\bar{\varepsilon}\rvert\bigr] \approx \sqrt{\frac{2}{\pi n}}$ | 以 $O(n^{-1/2})$ 的速率收缩 |
| $[-1, 1]$ 中的**有限类** | $\le \sqrt{\frac{2\log\lvert\mathcal{F}\rvert}{n}}$（**Massart 引理**） | 对 $\lvert\mathcal{F}\rvert$ 呈对数，$O(\sqrt{\log\lvert\mathcal{F}\rvert / n})$ |
| $\{-1, +1\}$ 中的 **VC 二值类** | $\le C\sqrt{\frac{d_{\mathrm{VC}}\log n}{n}}$ | 由 VC 维 $d_{\mathrm{VC}}$ 控制 |
| 映入 $[0, 1]$ 的**所有函数** | $\mathbb{E}_{\boldsymbol{\varepsilon}}\bigl[\frac{1}{n}\sum_i \mathbf{1}\{\varepsilon_i = +1\}\bigr] = \frac{1}{2}$ | 常数 $\frac{1}{2}$（无泛化） |
| 映入 $[-1, 1]$ 的**所有函数** | $\mathbb{E}_{\boldsymbol{\varepsilon}}\bigl[\frac{1}{n}\sum_i \varepsilon_i^2\bigr] = 1$（在互不相同的 $\mathbf{x}_i$ 上） | 常数 $1$（完全记忆） |
:::

::: {.slide title="定理：通过 Rademacher 复杂度的一致收敛"}
[Generalization Bound for Infinite Classes]{.kicker}

为了界定泛化风险，我们把 Rademacher 复杂度应用于**取值于 $[0, 1]$ 的损失类** $\mathcal{G} = \{z = (\mathbf{x}, y) \mapsto \ell(f(\mathbf{x}), y) : f \in \mathcal{F}\}$。以至少 $1 - \delta$ 的概率，在大小为 $n$ 的独立同分布样本 $S$ 上，对每个 $g \in \mathcal{G}$ 同时成立：

$$R(g) \le \hat{R}_S(g) + 2\,\mathfrak{R}_n(\mathcal{G}) + \sqrt{\frac{\log(1/\delta)}{2n}}$$

- **依赖数据的经验形式：** 再次应用 McDiarmid 不等式，用可计算的样本量 $\widehat{\mathfrak{R}}_S(\mathcal{G})$ 替换总体平均 $\mathfrak{R}_n(\mathcal{G})$，代价是把置信项放宽到 $3\sqrt{\frac{\log(2/\delta)}{2n}}$。
- **二值 $0\text{--}1$ 分类中的精确关系：** 对预测器 $f(\mathbf{x}) \in \{-1, +1\}$ 与标签 $y \in \{-1, +1\}$，$0\text{--}1$ 损失为 $g(\mathbf{x}, y) = \frac{1 - yf(\mathbf{x})}{2}$。由于 $-\varepsilon_i y_i$ 与 $\varepsilon_i$ 完全同分布，$\widehat{\mathfrak{R}}_S(\mathcal{G}) = \frac{1}{2}\widehat{\mathfrak{R}}_S(\mathcal{F})$，且 $2\widehat{\mathfrak{R}}_S(\mathcal{G}) = \widehat{\mathfrak{R}}_S(\mathcal{F})$。
:::

::: {.slide title="对称化证明：幽灵样本与符号交换"}
[The Three-Step Symmetrization Argument]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbb{E}_S\Bigl[\sup_{g \in \mathcal{G}}\bigl(R(g) - \hat{R}_S(g)\bigr)\Bigr] \le 2\,\mathfrak{R}_n(\mathcal{G})$$

- **1. 幽灵样本 $S'$：** 由 Jensen 不等式把期望 $R(g) = \mathbb{E}_{S'}[\hat{R}_{S'}(g)]$ 移到上确界之外。
- **2. 可交换的符号交换（$z_i \leftrightarrow z'_i$）：** 把每个差 $g(z'_i) - g(z_i)$ 乘以独立的 Rademacher 符号 $\varepsilon_i \in \{\pm 1\}$，并把上确界拆成 $2\,\mathfrak{R}_n(\mathcal{G})$。
:::

::: {.col .fig}
@fig:ch36-prob-symmetrization-ghost
:::
:::
:::

::: {.slide title="线性模型 Rademacher 复杂度的几何"}
[Norm-Bounded Linear Predictors]{.kicker}

::: {.cols .vc}
::: {.col}
- **范数有界的线性类：** 考虑 $\mathcal{F} = \bigl\{\mathbf{x} \mapsto \langle\mathbf{w}, \mathbf{x}\rangle : \|\mathbf{w}\|_2 \le B\bigr\}$，样本输入满足 $\|\mathbf{x}_i\|_2 \le r$。
- **经由 Cauchy–Schwarz 的精确内层上确界：** 由内积的线性性，$\frac{1}{n}\sum_{i=1}^n \varepsilon_i \langle\mathbf{w}, \mathbf{x}_i\rangle = \bigl\langle\mathbf{w},\, \frac{1}{n}\sum_{i=1}^n \varepsilon_i \mathbf{x}_i\bigr\rangle$，当 $\mathbf{w}^*$ 沿带符号向量和 $\mathbf{s} = \sum_{i=1}^n \varepsilon_i \mathbf{x}_i$ 方向时取最大：
  $$\widehat{\mathfrak{R}}_S(\mathcal{F}) = \frac{B}{n}\,\mathbb{E}_{\boldsymbol{\varepsilon}}\Biggl[\Biggl\|\sum_{i=1}^n \varepsilon_i \mathbf{x}_i\Biggr\|_2\Biggr]$$
:::

::: {.col .fig}
![](../img/mdl-prob-gen-rademacher.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="与维数无关的线性 Rademacher 复杂度"}
[Proving R_S(F) <= B r / sqrt(n)]{.kicker}

通过 Jensen 不等式（$\mathbb{E}\|\mathbf{s}\|_2 \le \sqrt{\mathbb{E}\|\mathbf{s}\|_2^2}$）用均方根范数界定 $\mathbf{s} = \sum_{i=1}^n \varepsilon_i \mathbf{x}_i$ 的期望欧几里得范数，得到一个闭式上界：

$$\mathbb{E}_{\boldsymbol{\varepsilon}}\Biggl[\Biggl\|\sum_{i=1}^n \varepsilon_i \mathbf{x}_i\Biggr\|_2\Biggr] \le \sqrt{\sum_{i=1}^n \sum_{j=1}^n \mathbb{E}[\varepsilon_i \varepsilon_j]\,\langle\mathbf{x}_i, \mathbf{x}_j\rangle} = \sqrt{\sum_{i=1}^n \|\mathbf{x}_i\|_2^2} \le r\sqrt{n} \implies \widehat{\mathfrak{R}}_S(\mathcal{F}) \le \frac{Br}{\sqrt{n}}$$

- **独立符号的正交性：** 每个交叉项 $i \neq j$ 都消失，因为 $\mathbb{E}[\varepsilon_i \varepsilon_j] = \mathbb{E}[\varepsilon_i]\mathbb{E}[\varepsilon_j] = 0$，而 $\varepsilon_i^2 = 1$。
- **环境维数 $d$ 完全消失：** 无论 $\mathbf{x}_i$ 位于 $\mathbb{R}^{10}$ 还是 $\mathbb{R}^{10^6}$，复杂度都只由范数乘积 $Br$ 决定，这为 **$L_2$ 权重衰减**提供了依据。
- **推广到两层 ReLU 网络：** 对 $f(\mathbf{x}) = \sum_{j=1}^h w_j \mathrm{ReLU}(\langle\mathbf{v}_j, \mathbf{x}\rangle)$，若 $\|\mathbf{w}\|_1 \le B_1$ 且 $\|\mathbf{v}_j\|_2 \le B_2$，则 $\widehat{\mathfrak{R}}_S \le \frac{2B_1 B_2 r}{\sqrt{n}}$，与隐藏宽度 $h$ 无关。
:::

::: {.slide title="Talagrand 收缩引理与间隔界"}
[From Real-Valued Scores to Classification Risk]{.kicker}

::: {.cols .vc}
::: {.col}
$$P\bigl(y\langle\mathbf{w}, \mathbf{x}\rangle \le 0\bigr) \le \hat{R}_\gamma(\mathbf{w}) + \frac{2Br}{\gamma\sqrt{n}} + \sqrt{\frac{\log(1/\delta)}{2n}}$$

- **斜坡损失 $\phi_\gamma(u)$：** 处处是 $0\text{--}1$ 阶梯损失的上界，且在 $[0, \gamma]$ 上是 $(1/\gamma)$-Lipschitz 的。
- **Talagrand 收缩：** 把线性 Rademacher 复杂度 $Br/\sqrt{n}$ 乘以 $1/\gamma$，证明大间隔 $\gamma / B$ 在任何维数 $d$ 下都能认证低测试误差。
:::

::: {.col .fig}
@fig:ch36-prob-ramp-margin
:::
:::
:::

::: {.slide title="与维数无关复杂度的蒙特卡罗验证"}
[Empirical Rademacher Complexity in Code]{.kicker}

对 $n = 50$ 个单位向量（$B = r = 1$），在维数 $d \in \{2, 20, 1000\}$ 下把精确上确界 $\frac{B}{n}\bigl\|\sum_{i=1}^n \varepsilon_i \mathbf{x}_i\bigr\|_2$ 在 $2{,}000$ 个随机符号向量上取平均，验证了我们的理论：

@!mdl-concentration-generalization-coin-flips-in-code

- **为什么界在高维中变得更紧：** 我们证明中唯一的不等式是 Jensen 不等式 $\mathbb{E}\|\mathbf{s}\|_2 \le \sqrt{\mathbb{E}\|\mathbf{s}\|_2^2}$。在 $d = 2$ 中，二维高斯的平均长度是其均方根长度的 $\frac{\sqrt{\pi}}{2} \approx 0.89$（$0.125$ 对 $0.141$）；在 $d \ge 20$ 中，薄壳范数集中（§{sec_mdl-concentration-generalization}）使 $\|\mathbf{s}\|_2$ 在符号模式之间几乎恒定，把松弛降到 $< 1\%$。
:::

::: {.slide title="一致收敛止步之处：拟合随机标签"}
[The Interpolation Boundary]{.kicker}

当一个模型族过参数化（$p = 2n = 100$ 个标准高斯特征作用于 $n = 50$ 个点），并能通过 $\mathbf{w} = \boldsymbol{\Phi}^+\boldsymbol{\varepsilon}$ 插值任何随机符号向量 $\boldsymbol{\varepsilon} \in \{\pm 1\}^n$ 时，会发生什么？

@!mdl-generalization-bounds-rademacher-complexity-in-numbers-1

- **插值噪声迫使 $Br/\sqrt{n} \ge 1$：** 由于 $\boldsymbol{\Phi}\mathbf{w} = \boldsymbol{\varepsilon}$ 在每个符号模式上达到相关性 $1$，任何包含这些插值函数的权重球 $\|\mathbf{w}\|_2 \le B$ 都有 $\widehat{\mathfrak{R}}_S(\mathcal{F}) \ge 1$ 且 $Br/\sqrt{n} \approx 2.4 > 1$。
- **Zhang 等人（2017）的随机标签之谜：** 由于深度神经网络能以零训练误差拟合随机标签，对不受约束的架构类有 $2\mathfrak{R}_n(\mathcal{G}) \approx 1$，使对整个类的一致收敛界变得空洞：泛化取决于优化器所选择的具体解。
:::

::: {.slide title="最小范数插值与 SVD 谱"}
[Analytical Mechanism of Double Descent]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{w} = \boldsymbol{\Phi}^+\mathbf{y} = \sum_{i=1}^{\min(n,p)} \frac{\langle\mathbf{u}_i, \mathbf{y}\rangle}{\sigma_i}\,\mathbf{v}_i$$

- **为什么 $p = n$ 会爆炸：** 在插值阈值 $p = n$ 处，残差消失，而方形随机矩阵有一个极小的奇异值 $\sigma_n \ll 1$，使 $1/\sigma_n$ 与 $\|\mathbf{w}\|_2$ 急剧增大。
- **为什么 $p \gg n$ 会恢复：** 增加特征会抬高 $\sigma_n$，并单调收缩最小范数插值函数（$\|\mathbf{w}_{p+1}\|_2 \le \|\mathbf{w}_p\|_2$）。
:::

::: {.col .fig}
@fig:ch36-prob-svd-interpolant
:::
:::
:::

::: {.slide title="在随机 ReLU 特征上模拟双下降"}
[The Three Regimes in Code]{.kicker}

::: {.cols .vc}
::: {.col}
- **设定（$n = 40, d_{\mathrm{in}} = 15, \sigma_\xi = 0.1$）：** 在 $20$ 次试验中扫描 $p \in [2, 400]$ 个嵌套随机 ReLU 特征，勾出完整的双下降曲线。
- **欠参数化（$p < 40$）：** 经典 U 形曲线在 $p = 15$ 附近下凹（$\mathrm{MSE} \approx 0.7$），随后在 $\|\mathbf{w}\|_2$ 增长的同时向阈值上升。
- **插值尖峰（$p = n = 40$）与第二次下降（$p > 40$）：** 测试 MSE 在 $p = 40$ 时猛增到约 $10\text{--}70$，比 U 形曲线最小值高一到两个数量级，随后随 $\|\mathbf{w}\|_2$ 收缩到 $0.4$ 而单调下降到 $p = 400$ 时的 $\approx 0.06$。
:::

::: {.col .fig}
@!mdl-generalization-bounds-a-double-descent-sweep-1
:::
:::
:::

::: {.slide title="剖析双下降扫描表"}
[Singular Values, Norms, and Baselines]{.kicker}

检查 $p \in \{15, 38, 40, 42, 50, 80, 400\}$ 上的全部九个诊断量，揭示出三个关键细节：

@!mdl-generalization-bounds-a-double-descent-sweep-2

- **训练误差在 $p = 40$ 之后是盲的：** 对每个 $p \ge 40$，训练 MSE 都是浮点零（$\sim 10^{-28}$），但测试 MSE 从 $p = 40$ 到 $400$ 下降超过 $100\times$，$\sigma_{\min}$（$0.02 \to 2.8$）与 $\|\mathbf{w}\|_2$（$10$–$30 \to 0.4$）跟踪着这一变化。
- **仅目标设定错误就足以触发尖峰：** 即使在 $p = 40$，无噪声的 `clean` 误差也超过 `noise` 误差，因为线性教师沿 $\mathbf{u}_n$ 被 $40$ 条 ReLU 脊近似得很差。
- **设定良好的小模型仍然胜出：** 虽然 $p = 400$ 胜过每个更小的 ReLU 模型，但直接在 $15$ 个原始输入上做普通最小二乘可达到 $\mathrm{MSE} \approx 0.006$，又低 $10\times$。
:::

::: {.slide title="插值拟合的偏差–方差分解"}
[Clean Error vs. Noise Error]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbb{E}_{\boldsymbol{\xi}}\bigl[\mathrm{MSE}_{\mathrm{test}}\bigr] = \frac{1}{n_{\mathrm{te}}}\bigl\|\boldsymbol{\Phi}_{\mathrm{te}}\boldsymbol{\Phi}^+\mathbf{y}_0 - \mathbf{y}_{\mathrm{te}}\bigr\|_2^2 + \frac{\sigma_\xi^2}{n}\sum_{i=1}^n \frac{\|\boldsymbol{\Phi}_{\mathrm{te}}\mathbf{v}_i\|_2^2 / n_{\mathrm{te}}}{\|\boldsymbol{\Phi}\mathbf{v}_i\|_2^2 / n}$$

- **$\boldsymbol{\Phi}^+$ 的线性性：** 写成 $\mathbf{w} = \boldsymbol{\Phi}^+\mathbf{y}_0 + \boldsymbol{\Phi}^+\boldsymbol{\xi}$，把无噪声目标近似误差与标签噪声放大分离开来。
- **平均能量比：** 对 $p \ge n$，噪声误差等于 $\sigma_\xi^2$ 乘以 $n$ 个奇异方向上测试与训练特征能量比的平均值。
:::

::: {.col .fig}
@fig:ch36-prob-clean-vs-noise
:::
:::
:::

::: {.slide title="为什么在大宽度（p >> n）下过拟合变得良性"}
[Test-to-Train Feature Energy Ratios]{.kicker}

::: {.cols .vc}
::: {.col}
- **阈值 $p = n = 40$（灾难性）：** $\mathbf{v}_n$ 是 $40$ 个训练点上的偶然收缩（$\sigma_{\min}^2/n \approx 10^{-5}$），而测试输入携带 $O(1)$ 能量，给出 $\sim 10^4\times$ 的能量比。
- **宽极限 $p = 400$（良性过拟合）：** 标签噪声被吸收到低方差方向，在那里测试输入的投影*也*很小，使平均能量比保持在 $\approx 0.9\times$。
:::

::: {.col .fig .big}
@fig:ch36-prob-benign-directions
:::
:::
:::

::: {.slide title="诊断量与证书：一致界的局限"}
[What Theory Certifies and What Remains Open]{.kicker}

我们如何把 Rademacher 间隔界 $\frac{Br}{\gamma\sqrt{n}}$ 与经验的双下降扫描协调起来？

- **为什么 $B$ 不能事后简单代入：** 线性 Rademacher 界要求在观测 $S$ *之前*固定范数半径 $B$。为覆盖依赖数据的范数 $\|\hat{\mathbf{w}}\|_2$，**结构风险最小化**对几何梯度的半径 $B_j = 2^j$ 取联合界，失败预算为 $\delta_j = \frac{\delta}{j(j+1)}$（$\sum_{j=1}^\infty \delta_j = \delta$），至多在 $\|\hat{\mathbf{w}}\|_2$ 上付出因子 $2$，外加一个 $O\bigl(\sqrt{\frac{\log\log\|\hat{\mathbf{w}}\|_2}{n}}\bigr)$ 的置信项。
- **容量乘积何时是诊断量而非界：** 在我们的回归扫描中，$\|\hat{\mathbf{w}}\|_2 r/\sqrt{n}$ 跟踪测试 MSE 的峰值与下降（$15 \to 1.2$），解释了最小范数插值函数*落在哪个*子类中，尽管无界平方损失并不在 $[0, 1]$ 损失定理的范围内。
- **深度学习理论的开放前沿：** 一致收敛界定事先指定类 $\mathcal{F}$ 中最*坏*的函数，而现代过参数化训练依赖**优化器的隐式偏差**（例如最小范数或最大间隔），从一个大到足以拟合噪声的类中选出一个良性解。
:::

::: {.slide title="比较泛化框架"}
[Single Model, Finite Pool, Linear Margin, Interpolating Regime]{.kicker}

| 设定 | 复杂度度量 | 泛化差距界 / 缩放 | 关键要求或限制 |
| :--- | :--- | :--- | :--- |
| **单个固定模型** $\{f\}$ | $\mathfrak{R}_n = 0$ | $\sqrt{\frac{\log(2/\delta)}{2n}}$ | $f$ 必须在抽取测试集 $S$ *之前*固定 |
| **有限候选池** $\mathcal{F}$ | $\log\lvert\mathcal{F}\rvert$ | $\sqrt{\frac{\log(2\lvert\mathcal{F}\rvert/\delta)}{2n}}$ | 候选池 $\mathcal{F}$ 必须是非自适应的（无排行榜反馈） |
| **一般无限类** $\mathcal{G}$ | $2\,\mathfrak{R}_n(\mathcal{G})$ | $2\,\mathfrak{R}_n(\mathcal{G}) + \sqrt{\frac{\log(1/\delta)}{2n}}$ | 要求损失有界于 $[0, 1]$ 且数据独立同分布 |
| **线性间隔分类器** | $\frac{Br}{\gamma\sqrt{n}}$ | $\hat{R}_\gamma(\mathbf{w}) + \frac{2Br}{\gamma\sqrt{n}} + \sqrt{\frac{\log(1/\delta)}{2n}}$ | 与维数无关；一旦 $Br/\gamma \gtrsim \sqrt{n}$ 就变得空洞 |
| **两层 ReLU 网络** | $\frac{2B_1 B_2 r}{\sqrt{n}}$ | 由 $\ell_1 \times \ell_2$ 路径范数控制 | 与宽度无关，但训练后的范数常超过 $\sqrt{n}$ |
| **最小范数插值函数** | $\sigma_{\min}(\boldsymbol{\Phi})$ 与有效秩 | 噪声误差 $\frac{\sigma_\xi^2}{n}\sum_i \frac{\|\boldsymbol{\Phi}_{\mathrm{te}}\mathbf{v}_i\|^2/n_{\mathrm{te}}}{\|\boldsymbol{\Phi}\mathbf{v}_i\|^2/n}$ | 依赖算法；在 $p = n$ 处尖峰，对 $p \gg n$ 良性 |
:::

::: {.slide title="概念检查：一致收敛与双下降"}
[Check Your Understanding]{.kicker}

1. **超参数网格翻倍的样本代价：** 利用有限类联合界 $n = \frac{\log(2/\delta) + \log\lvert\mathcal{F}\rvert}{2t^2}$，每当候选模型数 $\lvert\mathcal{F}\rvert$ 翻倍时，为保持容差 $t = 0.01$ 需要多少个额外验证样本？
2. **插值分类器的 Rademacher 复杂度：** 假设一个二值分类器族 $\mathcal{F} \subseteq \{\pm 1\}^{\mathcal{X}}$ 能打散（在其上拟合每个符号模式 $\boldsymbol{\varepsilon} \in \{\pm 1\}^n$）训练集 $S$。$\widehat{\mathfrak{R}}_S(\mathcal{F})$ 和由此得到的 Rademacher $0\text{--}1$ 风险界是什么？
3. **区分两个零训练误差的拟合：** 在我们的随机特征扫描中，$p = 42$ 与 $p = 400$ 都达到训练 MSE $\approx 10^{-28}$。说出 SVD 分析中能区分它们泛化行为的三个量。

::: {.d2l-note .fragment .fade-up}
**答案：**

1. $\lvert\mathcal{F}\rvert$ 翻倍会给 $\log\lvert\mathcal{F}\rvert$ 增加 $\log 2 \approx 0.693$，需要 $\frac{\log 2}{2(0.01)^2} \approx 3{,}466$ 个额外验证样本，与当前池的大小无关。
2. 由于 $\mathcal{F}$ 精确匹配每个 $\boldsymbol{\varepsilon}$，$\widehat{\mathfrak{R}}_S(\mathcal{F}) = 1$。对 $0\text{--}1$ 损失类 $\mathcal{G}$，$\widehat{\mathfrak{R}}_S(\mathcal{G}) = \frac{1}{2}\widehat{\mathfrak{R}}_S(\mathcal{F}) = \frac{1}{2}$，于是复杂度惩罚 $2\widehat{\mathfrak{R}}_S(\mathcal{G}) = 1.0$（$100\%$）使该界空洞。
3. 从 $p = 42$ 到 $p = 400$：(1) 解范数 $\|\mathbf{w}\|_2$ 从 $\sim 5$ 降到 $0.4$；(2) 最小奇异值 $\sigma_{\min}$ 从 $\sim 0.08$ 升到 $2.8$；(3) 沿 $\mathbf{v}_{\min}$ 的测试与训练特征能量比从 $\sim 500$–$800$ 降到 $\sim 2$。
:::
:::

::: {.slide title="小结：泛化与双下降"}
[Key Takeaways]{.kicker}

| 概念 | 数学形式 | 统计与深度学习中的作用 |
| :--- | :--- | :--- |
| **一致收敛** | $\sup_{f \in \mathcal{F}} \lvert\hat{R}_S(f) - R(f)\rvert \le t$ | 保护依赖数据的模型选择 $\hat{f} = \operatorname{argmin}_f \hat{R}_S(f)$ |
| **有限类联合界** | $\lvert\hat{R}_S(f) - R(f)\rvert \le \sqrt{\frac{\log(2\lvert\mathcal{F}\rvert/\delta)}{2n}}$ | 得益于指数尾，搜索 $\lvert\mathcal{F}\rvert$ 个固定模型只需付出 $\log\lvert\mathcal{F}\rvert$ |
| **Rademacher 复杂度** | $\widehat{\mathfrak{R}}_S(\mathcal{F}) = \mathbb{E}_{\boldsymbol{\varepsilon}}\bigl[\sup_{f \in \mathcal{F}} \frac{1}{n}\sum_i \varepsilon_i f(\mathbf{x}_i)\bigr]$ | 幽灵样本对称化把泛化差距化为拟合随机符号 |
| **线性与间隔界** | $\widehat{\mathfrak{R}}_S(\mathcal{F}) \le \frac{Br}{\sqrt{n}}$；$R_{0\text{--}1} \le \hat{R}_\gamma + \frac{2Br}{\gamma\sqrt{n}} + \sqrt{\frac{\log(1/\delta)}{2n}}$ | 容量取决于范数乘积 $Br/\gamma$，而非维数 $d$ |
| **SVD 插值尖峰** | $\mathbf{w} = \boldsymbol{\Phi}^+\mathbf{y} = \sum_{i=1}^q \frac{\langle\mathbf{u}_i, \mathbf{y}\rangle}{\sigma_i}\mathbf{v}_i$ | $\sigma_{\min}$ 在 $p = n$ 处的坍塌使 $\|\mathbf{w}\|_2$ 与测试误差爆炸 |
| **良性过拟合** | $\text{Noise MSE} = \frac{\sigma_\xi^2}{n}\sum_{i=1}^n \frac{\|\boldsymbol{\Phi}_{\mathrm{te}}\mathbf{v}_i\|^2/n_{\mathrm{te}}}{\|\boldsymbol{\Phi}\mathbf{v}_i\|^2/n}$ | 对 $p \gg n$，噪声被吸收到测试特征也很小的低能量方向 |
:::

