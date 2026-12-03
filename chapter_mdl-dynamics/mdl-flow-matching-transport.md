# 流匹配与最优传输
:label:`sec_mdl-flow-matching-transport`

上一节的采样器每步要调用一次得分，反向链要调用上千次，而其确定性大步只需几十次。之所以需要这么多步，是因为从噪声到数据的路径是弯曲的，而求解器只能一小段一小段地跟随弯曲路径。这些路径不是谁设计出来的，它们是随加噪过程而来的。我们能否自己为从噪声到数据的路径做主，并选一条求解器可以迈开大步的路径？

想象两个数据点位于 $-2$ 和 $+2$，一团高斯噪声必须终止在它们之上。如果每个粒子都以恒定速度沿直线移向自己的目标点，那么一步长度为 1 的欧拉法就会把它精确送到。但速度场是位置和时间的一个函数。去往不同目标的粒子会经过同一位置，而那里的场只能指向一个方向。

流匹配 :cite:`Lipman.Chen.BenHamu.ea.2022` 与整流流 :cite:`Liu.Gong.Liu.2022` 确实做了选择：它们规定路径，只学习沿路径搬运质量的速度。哪些路径最便宜是一个老得多的问题，即*最优传输*问题。Gaspard Monge 在 1781 年针对把一堆土搬进坑里提出了这个问题，而在平方距离之下，最便宜的运动恰恰就是我们刚才希望的那样：每个粒子沿直线恒速前进
:cite:`McCann.1997,Benamou.Brenier.2000`。

一次回归就能训练由简单片段拼装而成的任何路径的速度，因为这个速度是粒子的平均，而最小二乘学的是平均（:numref:`sec_mdl-flow-matching`）。直线段仍会给出弯曲的流。把噪声与数据重新配对可以把它拉直（:numref:`sec_mdl-rectified-flow`），而最优传输说明了重新配对的目标所在（:numref:`sec_mdl-ot-connection`）。有两部分可以留待二次阅读：一是 :numref:`sec_mdl-score-velocity-dictionary` 中高斯路径定义之后给出的得分、噪声与速度之间的换算，二是 :numref:`sec_mdl-sampling-learned-dynamics` 的求解器比较。

::: {.callout-important title="统一的时钟"}
时间与上一节一样运行：数据在 $t = 0$，噪声现在在 $t = 1$。这对得分和速度同样成立：训练是沿时间把数据向前加噪，而每个采样器都是从 $t = 1$ 向下积分到 $t = 0$。

本节引用的流匹配论文及其代码的时间方向相反：噪声在 $0$，数据在 $1$
（:numref:`fig_mdl-dyn-time-conventions`）。要把公式与它们对比，请把我们的 $t$ 换成它们的 $1 - t$，把它们的噪声 $\mathbf{x}_0$ 读作我们的
$\boldsymbol{\epsilon}$，把它们的数据 $\mathbf{x}_1$ 读作我们的
$\mathbf{x}_0$，并把每个速度翻转符号。
:::

![本书的时钟与论文的时钟。本书（上）把数据放在 $t = 0$、噪声放在 $t = 1$，沿时间把数据向前加噪，并通过从 $1$ 到 $0$ 积分得分或速度来采样。流匹配论文（下）把噪声放在 $0$、数据放在 $1$，并向前采样。端点分布相同；代入 $t \mapsto 1 - t$ 即可把一个时钟换算成另一个，并把每个速度翻转符号。](../img/mdl-dyn-time-conventions.svg)
:label:`fig_mdl-dyn-time-conventions`

数据为 $\mathbf{x}_0 \sim p_0$，而 $p_t$ 是一条从 $p_0$ 到噪声
$p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$ 的密度路径。噪声一端的样本有两个名字：当它是高斯噪声时叫 $\boldsymbol{\epsilon}$，与上一节一样；在关于配对的陈述中叫 $\mathbf{x}_1$，这些陈述对任意两个端点分布都成立。

```{.python .input #mdl-flow-matching-transport-flow-matching-and-optimal-transport}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #mdl-flow-matching-transport-flow-matching-and-optimal-transport}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #mdl-flow-matching-transport-flow-matching-and-optimal-transport}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #mdl-flow-matching-transport-flow-matching-and-optimal-transport}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #mdl-flow-matching-transport-flow-matching-and-optimal-transport-1}
#@tab mxnet
from mxnet import lr_scheduler
```

## 流匹配
:label:`sec_mdl-flow-matching`

### 概率路径与速度场

扩散的路径来自加噪过程，然后为了把这个过程倒着运行而不得不学习得分。而这里路径由我们自己选择。**概率路径**（probability path）是一族密度 $(p_t)_{t \in [0, 1]}$，其中 $p_0$ 是数据、$p_1$ 是噪声。若一个速度场 $\mathbf{u}_t$ 与该路径一起满足 :numref:`sec_mdl-continuity-equation` 的连续性方程，即一个被速度场搬运的密度按质量的净流入而变化，就称 $\mathbf{u}_t$
*实现*（realize）了这条路径：

$$
\partial_t p_t + \nabla \cdot (p_t\, \mathbf{u}_t) = 0 .
$$

于是，对一个 Lipschitz 场，从 $t = 1$ 时 $p_1$ 的一个样本出发，把 $\dot{\mathbf{x}} = \mathbf{u}_t(\mathbf{x})$ 从 $t = 1$ 积分到 $t = 0$，就在每个时刻得到 $p_t$ 的样本，并在 $t = 0$ 得到数据的样本。注意方向。场的指向与加噪的方向一致，从数据指向噪声，而采样器逆着它走。如果一个网络 $\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t)$ 近似 $\mathbf{u}_t$，生成就成了一次从噪声出发的 ODE 求解。这样的模型是一个在时间上倒着运行的连续归一化流（:numref:`sec_mdl-continuous-normalizing-flows`）：它从 $t = 1$ 到 $t = 0$ 的流映射就是生成器。流匹配训练它，却连一次 ODE 都不必求解。自然的目标就是**流匹配损失**（flow-matching loss）

$$
\mathcal{L}_{\mathrm{FM}}(\boldsymbol{\theta})
= \mathbb{E}_{t \sim \mathcal{U}[0,1],\ \mathbf{x} \sim p_t}
\left[\, \left\| \mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t) - \mathbf{u}_t(\mathbf{x}) \right\|^2 \right].
$$
:eqlabel:`eq_mdl-fm-loss`

它是网络对真实速度的均方误差，按时间和按云团平均。但就其本身而言它毫无用处，因为它对一个我们无法求值的场做回归：$\mathbf{u}_t$ 依赖于整个数据分布。

因此我们用写得出闭式的片段来搭建路径。设一个从分布 $q$ 抽取的条件变量 $\mathbf{z}$ 是一个数据点，或是一对（噪声点，数据点）。对每个 $\mathbf{z}$ 的取值，取一个随时间移动的小团块 $p_t(\mathbf{x} \mid \mathbf{z})$，它在 $t = 0$ 时落在数据点上，在 $t = 1$ 时终止于噪声：若 $\mathbf{z}$ 是数据点，则摊满整个噪声分布；若 $\mathbf{z}$ 是一对，则落在它自己的噪声点上。每个团块都带有我们闭式可知的速度 $\mathbf{u}_t(\mathbf{x} \mid \mathbf{z})$。整条路径是团块的混合，
$p_t(\mathbf{x}) = \int p_t(\mathbf{x} \mid \mathbf{z})\, q(\mathbf{z})\, d\mathbf{z}$，
我们把它的一个粒子记作 $\mathbf{x}_t$：先从 $q$ 抽 $\mathbf{z}$，再在时刻 $t$ 从它的团块中抽一点。是哪个速度在搬运这个混合体？本节的一切都建立在这个答案之上。

**命题（边缘速度是一个后验均值）。** *设对每个 $\mathbf{z}$，密度 $p_t(\cdot \mid \mathbf{z})$ 为正且在 $(\mathbf{x}, t)$ 中连续可微，它满足连续性方程
$\partial_t p_t(\mathbf{x} \mid \mathbf{z}) = -\nabla \cdot \left( p_t(\mathbf{x} \mid \mathbf{z})\, \mathbf{u}_t(\mathbf{x} \mid \mathbf{z}) \right)$
且其速度连续可微，并设下面积分号下可微。在 $\{p_t > 0\}$ 上定义*
**边缘速度**（marginal velocity）

$$
\mathbf{u}_t(\mathbf{x})
= \mathbb{E}\left[ \mathbf{u}_t(\mathbf{x} \mid \mathbf{z}) \mid \mathbf{x}_t = \mathbf{x} \right]
= \int \mathbf{u}_t(\mathbf{x} \mid \mathbf{z})\,
\frac{p_t(\mathbf{x} \mid \mathbf{z})\, q(\mathbf{z})}{p_t(\mathbf{x})}\, d\mathbf{z}.
$$
:eqlabel:`eq_mdl-marginal-velocity`

*则 $(p_t, \mathbf{u}_t)$ 满足连续性方程。*

云团在 $\mathbf{x}$ 处的速度，是那些可能把一个粒子送到 $\mathbf{x}$ 的团块速度的加权平均，权重是各自的可能性大小。

**证明。** 在积分号下对混合体求导，代入条件连续性方程，再把散度从积分中提出来：

$$
\begin{aligned}
\partial_t p_t(\mathbf{x})
&= \int \partial_t p_t(\mathbf{x} \mid \mathbf{z})\, q(\mathbf{z})\, d\mathbf{z} \\
&= -\nabla \cdot \int p_t(\mathbf{x} \mid \mathbf{z})\, \mathbf{u}_t(\mathbf{x} \mid \mathbf{z})\, q(\mathbf{z})\, d\mathbf{z}
= -\nabla \cdot \left( p_t(\mathbf{x})\, \mathbf{u}_t(\mathbf{x}) \right).
\end{aligned}
$$

最后一步是乘以再除以 $p_t(\mathbf{x})$ 并认出 :eqref:`eq_mdl-marginal-velocity`。$\blacksquare$

只有一条团块经过的地方，边缘速度就是那条团块的速度。多条经过的地方，它是它们的平均，而这种平均正是让流弯曲的原因。

### 条件流匹配定理

:eqref:`eq_mdl-fm-loss` 的目标是边缘速度 :eqref:`eq_mdl-marginal-velocity`，即一个我们能为每个样本计算的量的后验均值。由回归引理（:numref:`sec_mdl-denoising-score-matching`），对逐样本目标做最小二乘拟合的是它的条件均值。因此我们可以对逐样本的量做回归，这正是**条件流匹配**（conditional flow matching, CFM）损失所做的事：

$$
\mathcal{L}_{\mathrm{CFM}}(\boldsymbol{\theta})
= \mathbb{E}_{t,\ \mathbf{z} \sim q,\ \mathbf{x} \sim p_t(\cdot \mid \mathbf{z})}
\left[\, \left\| \mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t) - \mathbf{u}_t(\mathbf{x} \mid \mathbf{z}) \right\|^2 \right].
$$
:eqlabel:`eq_mdl-cfm-loss`

它只需要一个 $(t, \mathbf{z}, \mathbf{x})$ 的样本和闭式的条件速度。

**定理（CFM 训练的是边缘场）。** *设 $\mathbf{u}_t$ 为边缘速度 :eqref:`eq_mdl-marginal-velocity`，并设 $\mathbb{E}\|\mathbf{u}_t(\mathbf{x} \mid \mathbf{z})\|^2 < \infty$。则*

$$
\mathcal{L}_{\mathrm{CFM}}(\boldsymbol{\theta})
= \mathcal{L}_{\mathrm{FM}}(\boldsymbol{\theta}) + C
$$

*其中 $C$ 与 $\boldsymbol{\theta}$ 无关。特别地，两个目标有相同的梯度和相同的最小值点* :cite:`Lipman.Chen.BenHamu.ea.2022,Tong.Fatras.Malkin.ea.2023`。

**证明。** 取 $X = (\mathbf{x}, t)$，其中 $\mathbf{x} \sim p_t(\cdot \mid \mathbf{z})$，$Y = \mathbf{u}_t(\mathbf{x} \mid \mathbf{z})$（由假设它平方可积），对它们应用回归引理。$X$ 的分布是 $t \sim \mathcal{U}[0,1]$ 且 $\mathbf{x} \sim p_t$，而给定 $X$ 时 $Y$ 的条件均值按其定义 :eqref:`eq_mdl-marginal-velocity` 就是边缘速度。引理把 $\mathcal{L}_{\mathrm{CFM}}$ 拆成 $\mathbb{E}\| \mathbf{u}_{\boldsymbol{\theta}}(X) - \mathbf{u}_t(\mathbf{x}) \|^2 = \mathcal{L}_{\mathrm{FM}}$ 与 $C = \mathbb{E}\| Y - \mathbf{u}_t(\mathbf{x}) \|^2$，后者不含 $\boldsymbol{\theta}$。$\blacksquare$

这个证明只有一行，是因为引理做了全部工作，而这个定理除平方可积的目标外对路径不需要任何假设。它只说明该回归有正确的最小值点。而把这个最小值点从 $t = 1$ 积分到 $t = 0$ 时把 $p_1$ 搬到 $p_0$，是它之前的那个命题保证的。常数 $C$ 是目标的条件方差。它衡量经过同一点的各逐样本速度有多不一致，因此一个完美场的 CFM 损失等于 $C$ 而非零。我们称 $C$ 为损失的*地板*（floor）。去噪得分匹配有同样的结构：以加噪核的得分为逐样本的量，以边缘得分为其后验均值。

这个损失里没有出现任何求解器，训练中也不积分任何轨迹。:numref:`sec_mdl-neural-odes` 中那个通过十步欧拉法训练出来的模型，用十步就能命中目标，而积分得更细时反而偏离：它拟合的是一个十步的程序。这里的回归拟合的是一个场，步数是之后才选的。

### 得分、噪声与速度
:label:`sec_mdl-score-velocity-dictionary`

边缘速度命题要求团块带有已知速度，而我们至今还没有点名任何一族。第一个家族是我们已有的。上一节的高斯路径就属于这类概率路径，其上的速度并不是什么新对象。假设一个网络已经像扩散模型那样被训练来预测噪声。我们还需要再训练一次才能得到速度吗？不需要。得分、噪声、干净点与速度都是同一个后验均值的仿射函数，学会了噪声的网络已经学会了其余三个。

取数据点为条件，$\mathbf{z} = \mathbf{x}_0$，并取路径

$$
\mathbf{x}_t = \alpha_t\, \mathbf{x}_0 + \sigma_t\, \boldsymbol{\epsilon},
\qquad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}),
$$
:eqlabel:`eq_mdl-gaussian-path`

其中系数 $(\alpha_t, \sigma_t)$ 光滑，$(\alpha_0, \sigma_0) = (1, 0)$，
$(\alpha_1, \sigma_1) = (0, 1)$。围绕 $\alpha_t \mathbf{x}_0$ 的团块宽度为 $\sigma_t$：在 $t = 0$ 时它是数据点，在 $t = 1$ 时是噪声。这就是上一节的加噪核，只是把噪声端放在了 $t = 1$。

我们从最小的情形开始：一维高斯数据 $x_0 \sim \mathcal{N}(0, s_0^2)$，走在余弦路径 $\alpha_t = \cos\frac{\pi t}{2}$、$\sigma_t = \sin\frac{\pi t}{2}$ 上。边缘分布是 $\mathcal{N}(0, s_t^2)$，其中 $s_t^2 = \alpha_t^2 s_0^2 + \sigma_t^2$；得分是 $-x/s_t^2$；速度是 $u_t(x) = (\dot{s}_t/s_t)\, x$：一团高斯云只会拉伸或收缩（练习 :exref:`ex_mdl-flow-matching-transport-kinetic-energy`）。取 $s_0 = 2$，在 $t = \tfrac12$ 处 $s_t^2 = 2.5$，位于 $x$ 的粒子速度为 $-0.94\, x$。场指向内部，因为加噪在收缩这团云：从 $t = 0$ 时的宽度 $2$ 收缩到 $t = 1$ 时的宽度 $1$。采样器逆着它运行，把云拉伸回宽度 $2$。若 $s_0 = 1$，则每个 $p_t$ 都是标准高斯，云永远不动：$u \equiv 0$。

**命题（得分–速度恒等式）。** *对高斯路径 :eqref:`eq_mdl-gaussian-path`，在任意 $\alpha_t, \sigma_t > 0$ 的时刻 $t$、集合 $\{p_t > 0\}$ 上，边缘速度是边缘得分的仿射函数：*

$$
\mathbf{u}_t(\mathbf{x})
= \frac{\dot{\alpha}_t}{\alpha_t}\, \mathbf{x}
- \left( \sigma_t \dot{\sigma}_t - \sigma_t^2\, \frac{\dot{\alpha}_t}{\alpha_t} \right)
\nabla \log p_t(\mathbf{x}).
$$
:eqlabel:`eq_mdl-score-velocity`

速度是位置的一个倍数加上得分的一个倍数，而仅凭调度就能定出这两个倍数。数据只通过得分进入。得分前面的括号等于
$\sigma_t^2\, \frac{d}{dt} \log(\sigma_t/\alpha_t)$，只要噪声对信号之比在增长它就为正，而我们使用的每条路径上都是如此。于是该恒等式也可以解出得分，两个场互相决定。

**证明。** 我们证明两边都是同一个后验均值
$\hat{\mathbf{x}}_0 = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x}]$ 的仿射函数。对路径求导给出条件速度
$\dot{\mathbf{x}}_t = \dot{\alpha}_t \mathbf{x}_0 + \dot{\sigma}_t \boldsymbol{\epsilon}$，
且 $\boldsymbol{\epsilon} = (\mathbf{x} - \alpha_t \mathbf{x}_0)/\sigma_t$。
如 :eqref:`eq_mdl-marginal-velocity` 那样取后验均值，

$$
\mathbf{u}_t(\mathbf{x})
= \frac{\dot{\sigma}_t}{\sigma_t}\, \mathbf{x}
+ \left( \dot{\alpha}_t - \alpha_t\, \frac{\dot{\sigma}_t}{\sigma_t} \right) \hat{\mathbf{x}}_0.
$$

边缘得分是各核的得分的后验均值，即上一节的 Tweedie 公式。核
$\mathcal{N}(\alpha_t \mathbf{x}_0, \sigma_t^2 \mathbf{I})$ 的得分为
$(\alpha_t \mathbf{x}_0 - \mathbf{x})/\sigma_t^2$，所以

$$
\begin{aligned}
\nabla \log p_t(\mathbf{x})
&= \mathbb{E}\left[ \frac{\alpha_t \mathbf{x}_0 - \mathbf{x}}{\sigma_t^2} \,\middle|\, \mathbf{x}_t = \mathbf{x} \right]
= \frac{\alpha_t \hat{\mathbf{x}}_0 - \mathbf{x}}{\sigma_t^2}, \\
\hat{\mathbf{x}}_0 &= \frac{\mathbf{x} + \sigma_t^2\, \nabla \log p_t(\mathbf{x})}{\alpha_t}.
\end{aligned}
$$

把这个 $\hat{\mathbf{x}}_0$ 代入速度并整理 $\mathbf{x}$ 与 $\nabla \log p_t$ 的项即得 :eqref:`eq_mdl-score-velocity`。$\blacksquare$

两个特例值得写出。在方差保持路径上，$\alpha_t^2 + \sigma_t^2 = 1$，于是
$\sigma_t \dot{\sigma}_t = -\alpha_t \dot{\alpha}_t$，得分的系数坍缩为 $\dot{\alpha}_t/\alpha_t$：
$\mathbf{u}_t(\mathbf{x}) = \frac{\dot{\alpha}_t}{\alpha_t}\big(\mathbf{x} + \nabla \log p_t(\mathbf{x})\big)$。
对上一节的方差保持 SDE，
$\alpha_t = \exp\big(-\tfrac12 \int_0^t \beta(s)\, ds\big)$，于是
$\dot{\alpha}_t/\alpha_t = -\tfrac12 \beta(t)$，速度为
$-\tfrac12 \beta(t) \big(\mathbf{x} + \nabla \log p_t(\mathbf{x})\big)$。
这正是概率流速度
$\mathbf{f} - \tfrac12 g^2 \nabla \log p_t$（:numref:`sec_mdl-continuity-equation`），其中 $\mathbf{f} = -\tfrac12 \beta\, \mathbf{x}$
且 $g^2 = \beta$。在这条路径上，流匹配速度与概率流 ODE 在同一个时钟上是同一个场。高斯示例的余弦路径也是方差保持的，所以可以在它上面核对这个形式：$\nabla \log p_t = -x/s_t^2$ 给出
$\frac{\dot\alpha_t}{\alpha_t}(1 - 1/s_t^2)\, x = \alpha_t \dot{\alpha}_t (s_0^2 - 1)\, x / s_t^2$，
即上面求得的拉伸速率 $\dot{s}_t/s_t$。

在本节其余部分使用的直线路径 $\alpha_t = 1 - t$、$\sigma_t = t$ 上，该恒等式读作
$\mathbf{u}_t(\mathbf{x}) = -\big(\mathbf{x} + t\, \nabla \log p_t(\mathbf{x})\big)/(1 - t)$。

同一个后验均值也是实践中网络被训练去预测的各目标的基础（:numref:`tab_mdl-score-noise-velocity`）。

:高斯路径上网络的目标。每一行给出网络预测的量、它所估计的后验均值，以及它从得分换算的方式。$\mathbf{v}$-预测这个名字来自文献；在余弦路径上，它的目标 $\alpha_t\boldsymbol\epsilon - \sigma_t\mathbf{x}_0$ 是速度目标的 $2/\pi$ 倍。
:label:`tab_mdl-score-noise-velocity`

| 网络预测 | 后验均值 | 从得分 $\mathbf{s} = \nabla \log p_t$ 换算 |
| :-- | :-- | :-- |
| 得分 $\mathbf{s}_{\boldsymbol{\theta}}$ | $\nabla \log p_t(\mathbf{x})$ | $\mathbf{s}$ |
| 噪声 $\hat{\boldsymbol{\epsilon}}$ | $\mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t = \mathbf{x}]$ | $-\sigma_t\, \mathbf{s}$ |
| 干净点 $\hat{\mathbf{x}}_0$ | $\mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x}]$ | $(\mathbf{x} + \sigma_t^2\, \mathbf{s})/\alpha_t$ |
| 速度 $\mathbf{u}_{\boldsymbol{\theta}}$ | $\mathbb{E}[\dot{\mathbf{x}}_t \mid \mathbf{x}_t = \mathbf{x}]$ | 恒等式 :eqref:`eq_mdl-score-velocity` |
| $\mathbf{v}$-预测 $\hat{\mathbf{v}}$ | $\mathbb{E}[\alpha_t \boldsymbol{\epsilon} - \sigma_t \mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x}]$ | $-\tfrac{\sigma_t}{\alpha_t}\, \mathbf{x} - \sigma_t\, \tfrac{\alpha_t^2 + \sigma_t^2}{\alpha_t}\, \mathbf{s}$ |

每一行都是同一个后验均值的带 $t$ 依赖的仿射函数，所以在任何一行上训练出的网络都能定义所有行。哪一行最容易学是另一个问题，关乎路径两端训练目标的方差（练习
:exref:`ex_mdl-flow-matching-transport-target-conditioning`）。因此一个噪声预测器同时也是一个速度场：本节的采样器经过
:numref:`tab_mdl-score-noise-velocity` 的换算之后都适用于它。

### 示例：一维中的两个点
:label:`subsec_mdl-fm-two-point`

在几条路径之间做选择之前，我们先把一个算到底。对开篇的两点数据集，前面出现的每个对象都有闭式，而闭式显示出 :numref:`sec_mdl-rectified-flow` 所要修复的那个失败。数据是 $x_0 = \pm a$，各以概率 $\tfrac12$，取 $a = 2$：这正是本章贯穿始终的混合的两个模态，只是去掉了宽度。噪声为 $\epsilon \sim \mathcal{N}(0, 1)$，与 $x_0$ 独立抽取。我们取 $\alpha_t = 1 - t$、$\sigma_t = t$ 的高斯路径，它把每个数据点与其噪声点用一条恒速直线相连：$x_t = (1 - t)\, x_0 + t\, \epsilon$，速度为 $\dot{x}_t = \epsilon - x_0$。

取数据点为条件变量，$\mathbf{z} = x_0$。给定 $x_0$，位置 $x_t$ 是 $\mathcal{N}((1 - t)\, x_0, t^2)$，在 $t > 0$ 时为正密度，所以边缘速度命题适用。消去
$\epsilon = (x - (1 - t)\, x_0)/t$ 把速度表达为当前位置的函数：$u_t(x \mid x_0) = (x - x_0)/t$。沿时间倒着运行时，粒子以恰好能在 $t = 0$ 时刻赶到的速度奔向它的数据点。

要对这个速度求平均，我们需要 $x_0$ 在点 $x$ 处的后验分布。$+a$ 对 $-a$ 在 $x$ 处的后验几率是两条高斯密度之比。指数中 $x^2$ 与 $(1 - t)^2 a^2$ 两项相消，只剩交叉项，所以几率为
$\exp\big(2 (1 - t)\, a x / t^2\big)$，后验均值为
$\mathbb{E}[x_0 \mid x_t = x] = a \tanh\big((1 - t)\, a x / t^2\big)$。因此边缘速度为

$$
u_t(x) = \frac{x - a \tanh\!\big(\frac{(1 - t)\, a x}{t^2}\big)}{t}.
$$
:eqlabel:`eq_mdl-two-point-velocity`

沿时间倒着运行时，$x$ 处的云团以恰好按时赶到的速度，奔向两个目标的加权平均，权重是从 $x$ 看各自的合理性。在 $(t, x) = (0.5, 0.5)$ 处速度为 $-2.86$；在
$(0.7, -1)$ 处为 $0.97$。
从 :eqref:`eq_mdl-two-point-velocity` 可以读出三条性质，
:numref:`fig_mdl-dyn-two-point-flow` 画出了前两条。

* **在 $t = 1$ 处场为 $u_1(x) = x$。** 噪声样本不携带关于其目标的任何信息，所以后验均值是数据均值 $0$。从 $t = 1$ 到 $t = 0$ 的一步欧拉法，$x \mapsto x - u_1(x)$，把*每个*样本都送到 $0$。这对独立配对下的任何数据都成立：
  $\mathbf{u}_1(\mathbf{x}) = \mathbb{E}[\boldsymbol{\epsilon} - \mathbf{x}_0 \mid \boldsymbol{\epsilon} = \mathbf{x}] = \mathbf{x} - \mathbb{E}[\mathbf{x}_0]$，
  所以精确场的一步就落在数据均值上。
* **原点先吸引，后排斥。** $t$ 下降时，采样器逆着 $u_t$ 运动，所以原点处的正斜率把粒子拉向它，负斜率把粒子推开。斜率为
  $\partial_x u_t(0) = \big(1 - (1 - t)\, a^2/t^2\big)/t$：在
  $t = 0.9$ 为 $+0.56$，在 $t^* = 2\sqrt{2} - 2 \approx 0.83$ 处为零（$(1 - t)\, a^2 = t^2$ 的根），在 $t = 0.8$ 为 $-0.31$，在 $t = 0.5$ 为 $-14$。靠近 $0$ 的粒子朝 $0$ 漂移，直到 $t$ 降到 $t^*$，之后才离开去往一个模态，所以流很晚才选定模态。远离原点处 $\tanh$ 饱和，$u_t \approx (x \mp a)/t$，即条件速度本身。
* **地板几乎全在噪声端收集。** 目标 $\epsilon - x_0$ 的均方为 $a^2 + 1 = 5$。其中
  $C = \mathbb{E}_t \mathbb{E}_x \textrm{Var}(x_0 \mid x_t)/t^2 \approx 2.0$
  是地板，其中
  $\textrm{Var}(x_0 \mid x_t = x) = a^2 \operatorname{sech}^2\big((1 - t)\, a x/t^2\big)$，
  其余的 $3.0$ 是边缘速度的均方。几乎全部 $C$ 来自 $t > 0.5$，那里两条团块重叠，一个位置看不出它的粒子要去哪个点。$t < 0.4$ 以下就能看出了，那里只收集到约千分之一的地板，尽管条件速度 $(x - x_0)/t$ 无界增长（练习 :exref:`ex_mdl-flow-matching-transport-late-decisions`）。

![两个数据点位于 $\pm 2$，标准高斯噪声配以独立配对；采样从 $t=1$ 的噪声（右）运行到 $t=0$ 的数据（左）。(a) 精确边缘流的轨迹叠加在两条条件团块的各一个标准差带之上：在 $t$ 降到 $t^*=0.83$ 之前，每条轨迹都朝 $0$ 移动，而从 $0$ 附近出发的轨迹只在 $t\approx 0.6$ 以下才离开去往某个模态。(b) 速度 $u_t(x)$ 在 $t=1$ 时为 $x$，随 $t$ 下降其在原点处的斜率变负变陡，并在远离原点处趋于 $(x\mp 2)/t$。](../img/mdl-dyn-two-point-flow.svg)
:label:`fig_mdl-dyn-two-point-flow`

代码单元在三个时刻用有限差分取原点处的斜率。接着它检验第一条性质，并追问更多的步会有什么效果。它把精确场从 $t = 1$ 到 $t = 0$ 分别用 $1$、$2$、$4$ 和 $8$ 个等长欧拉步积分，从整个噪声分布出发，并打印有多少质量落在离数据点 $0.1$ 之内，以及结束时 $|x|$ 的均值。噪声分布是按高斯密度加权的细网格出发点，所以输出中没有任何随机的东西。

```{.python .input #mdl-flow-matching-transport-example-two-points-in-one-dimension}
a = 2.0                                       # data at -a and +a, noise N(0, 1)
def u_two_point(x, t):                        # closed form of the marginal velocity
    return (x - a * np.tanh((1 - t) * a * x / t**2)) / t

ts = np.array([0.9, 0.8, 0.5])
print('slope at the origin at t = 0.9, 0.8, 0.5:',
      ((u_two_point(1e-6, ts) - u_two_point(-1e-6, ts)) / 2e-6).round(2),
      '   t* =', round(2 * np.sqrt(2) - 2, 4))
x1 = np.linspace(-6, 6, 4001)                 # the noise law N(0, 1), as a weighted grid
w = np.exp(-x1**2 / 2) / np.exp(-x1**2 / 2).sum()
for K in (1, 2, 4, 8):                        # K equal Euler steps from t = 1 to t = 0
    x, ts = x1, np.linspace(1, 0, K + 1)
    for t, t_next in zip(ts[:-1], ts[1:]):
        x = x - (t - t_next) * u_two_point(x, t)
    print(f'{K} Euler step(s): mass within 0.1 of +-a {w @ (abs(abs(x) - a) < 0.1):.3f}, '
          f'mean |x| {w @ abs(x):.2f}')
```

斜率与公式一致。一步欧拉之后，数据点附近完全没有质量，$|x|$ 的均值为 $0$：每个样本都落在数据均值上。开篇的愿望在第一次检验就失败了。每条条件路径都是直的，然而边缘流是弯的，而我们希望迈出的那一个大步把每个样本都坍缩到了均值上。

更多的步数很快修复了损伤。两步把略多于三分之一的 mass 送到数据点，四步除约百分之一外全都到位，八步实际上全部到位。之所以这么少就够了，是因为网格的最后一步落在后验均值 $a \tanh(\cdot)$ 上——只要前面的步把粒子挪得离原点足够远，它就等于 $\pm a$（练习
:exref:`ex_mdl-flow-matching-transport-late-decisions`）。可我们要省的恰恰是步数。如何为噪声与数据配对，才能让流变直、一步就够，是
:numref:`sec_mdl-rectified-flow` 的主题。

## 整流流
:label:`sec_mdl-rectified-flow`

### 直线路径与它们的交叉

两点示例使用的是直的条件路径。在 $d$ 维中，同样的构造把一个数据样本 $\mathbf{x}_0$ 与一个独立抽取的噪声样本 $\boldsymbol{\epsilon}$ 配对，并用一条恒速走过的直线段连接它们：

$$
\mathbf{x}_t = (1 - t)\, \mathbf{x}_0 + t\, \boldsymbol{\epsilon},
\qquad
\mathbf{u}_t(\mathbf{x}_t \mid \mathbf{z}) = \dot{\mathbf{x}}_t = \boldsymbol{\epsilon} - \mathbf{x}_0,
\qquad \mathbf{z} = (\mathbf{x}_0, \boldsymbol{\epsilon}).
$$
:eqlabel:`eq_mdl-rf-path`

条件速度不依赖 $t$，而 CFM 损失
:eqref:`eq_mdl-cfm-loss` 变成**整流流**（rectified flow）目标
:cite:`Liu.Gong.Liu.2022,Lipman.Chen.BenHamu.ea.2022`

$$
\begin{aligned}
\mathcal{L}_{\mathrm{RF}}(\boldsymbol{\theta})
&= \mathbb{E}_{t,\ \mathbf{x}_0 \sim p_0,\ \boldsymbol{\epsilon} \sim p_1} \\
&\quad \left[\, \left\| \mathbf{u}_{\boldsymbol{\theta}}\big( (1 - t) \mathbf{x}_0 + t \boldsymbol{\epsilon},\ t \big)
- (\boldsymbol{\epsilon} - \mathbf{x}_0) \right\|^2 \right].
\end{aligned}
$$
:eqlabel:`eq_mdl-rf-loss`

训练时抽取数据与噪声，在两者之间插值，并对差值做回归。这就是全部算法。它的名字在展望未来：*rectified* 意为拉直，而一旦配对被修复，流就变直了。我们刚看到，独立配对的流并不直。

有一个技术要点需要交代。对于高斯噪声，我们可以像两点示例那样只对 $\mathbf{x}_0$ 条件化，边缘速度命题即可适用。对整对配对条件化正是日后可以更换配对的原因，但给定整对之后，沿直线滑动的一个点没有密度，所以命题按原陈述不再适用。它的结论仍然成立，只需把同样的计算用于光滑测试函数 $\varphi$ 的期望
$\mathbb{E}\,\varphi(\mathbf{x}_t)$
（练习 :exref:`ex_mdl-flow-matching-transport-reflow-fixed-points`）。

流为什么会弯？两条在 $(\mathbf{x}, t)$ 处交叉的线段给后验均值 :eqref:`eq_mdl-marginal-velocity` 送来两个不同的方向（:numref:`fig_mdl-dyn-fm-paths`）。函数在每个点只有一个值，所以场把它们平均。一个在 $\mathbf{x}$ 中 Lipschitz 的场所对应的 ODE，过每个点恰有一条轨迹
（:numref:`sec_mdl-ode-existence-uniqueness`），所以学得的流的两条轨迹永远不能相遇。线段交叉之处，轨迹只能彼此弯开。

![一维中三个数据–噪声对由直线段（虚线）连接，其中两对交叉（×）。线段交叉处，边缘速度对它们的方向取平均，所以其流（实线）的轨迹从 $t = 1$ 的噪声运行到 $t = 0$ 的数据时弯折且永不相遇。每条轨迹结束在与自己线段不同的数据点上，且轨迹按出发的先后次序到达。](../img/mdl-dyn-fm-paths.svg)
:label:`fig_mdl-dyn-fm-paths`

我们的目标是这样一个场：它的轨迹是恒速走过的直线。这样的场沿每条轨迹为常数，所以任意长度的一步欧拉法都是精确的。独立配对离这个极限很远。损失已被正确的场最小化，各线段也已直到了线段所能直的程度，于是唯一还能改的就是哪个噪声点连到哪个数据点。

### 示例：两个月亮

两个点有公式，而公式说一步会失败。在没有公式的数据上，训练出的网络需要多少步？我们取两个月亮——平面上两个交错的月牙形——在其上训练一个小网络，然后数步数。要数就需要给样本打分，我们使用一阶矩有限的分布 $P$ 与 $Q$ 之间的**平方能量距离**（squared energy distance）:cite:`Szekely.Rizzo.2013`，

$$
\mathcal{E}^2(P, Q) = 2\, \mathbb{E}\|X - Y\| - \mathbb{E}\|X - X'\| - \mathbb{E}\|Y - Y'\|,
$$

其中 $X, X' \sim P$ 与 $Y, Y' \sim Q$ 独立。它比较 $P$ 的一点与 $Q$ 的一点的平均距离与各自分布内部的平均距离。Székely 与 Rizzo 把这个表达式本身叫作能量距离；我们称之为平方的，是因为它的平方根才是度量。它是一个平方 MMD（:numref:`sec_mdl-ipm-mmd`），且只在 $P = Q$ 时为零。我们用无偏 U 统计量从两个样本估计它，下文引用的每个分数都是这个平方距离。

代码单元构建数据——按坐标标准化为零均值单位方差——一个 $2{,}048$ 点的留出样本，以及一个每次比较都复用的噪声数组 `z_eval`。然后它对留出样本给两个参照打分：一个新抽的数据样本，以及数据均值处的点质量——后者正是精确场一步欧拉所能产生的。

```{.python .input #score-matching-diffusion-flow-two-moons}
def two_moons(n, rng, noise=0.07):
    t = rng.uniform(0.0, np.pi, n)
    m = rng.integers(0, 2, n)                      # which moon
    X = np.stack([np.cos(t) * (1 - 2 * m) + m,
                  np.sin(t) * (1 - 2 * m) + 0.5 * m], axis=1)
    return X + noise * rng.standard_normal((n, 2))

rng = np.random.default_rng()
raw = two_moons(8192, rng)
mu, sd = raw.mean(0), raw.std(0)
moons = (raw - mu) / sd                            # standardized training data
held_out = (two_moons(2048, rng) - mu) / sd
z_eval = rng.standard_normal((2048, 2))            # noise for every comparison

def energy_distance(a, b):                         # squared energy distance, U-statistic
    d = lambda u, v: np.linalg.norm(u[:, None, :] - v[None, :, :], axis=-1)
    n, m = len(a), len(b)
    return (2 * d(a, b).mean() - d(a, a).sum() / (n * (n - 1))
            - d(b, b).sum() / (m * (m - 1)))

print(f'fresh data sample vs held-out: {energy_distance(moons[:2048], held_out):+.4f}')
print(f'point mass at the data mean vs held-out: '
      f'{energy_distance(np.zeros((2048, 2)), held_out):.3f}')
```

同一分布的两个样本的分数在零附近几个千分之内，这是该度量在这个样本量下的分辨率。点质量的分数约为 $0.9$。

模型是一个小型的 tanh 网络，输入 $(\mathbf{x}, t)$，输出一个速度；`field` 对它求值。函数 `train_rf` 接受一个配对采样器，以便日后更换配对。它返回网络以及最后 $500$ 批损失的平均值——单批会散——并且按两个坐标平均，所以打印的值是 $\mathcal{L}_{\mathrm{RF}}/2$。

```{.python .input #score-matching-diffusion-flow-cfm-train}
#@tab mxnet
def make_net():                         # init.Xavier() is Glorot uniform; biases 0
    net = gluon.nn.HybridSequential()
    net.add(gluon.nn.Dense(256, activation='tanh'),
            gluon.nn.Dense(256, activation='tanh'), gluon.nn.Dense(2))
    net.initialize(init.Xavier())
    net.hybridize()
    return net

def field(net, x, t):                   # the time enters centered, as 2t - 1
    return net(mnp.concatenate([x, 2 * t - 1], axis=1))

def train_rf(sample_pairs, steps=10000, batch=2048, tail=500):
    """Regress v(x_t, t) on eps - x0 (papers: -(x1 - x0) at time 1 - t).
    Return the net and the mean tail loss."""
    net = make_net()
    lr = lr_scheduler.CosineScheduler(steps, base_lr=3e-3)   # 3e-3 -> 0
    trainer = gluon.Trainer(net.collect_params(), 'adam',
                            {'learning_rate': 3e-3, 'lr_scheduler': lr})
    tail_sum = 0
    for step in range(steps):
        x0, eps = sample_pairs(batch)              # data, noise
        t = mnp.random.uniform(0, 1, (batch, 1))
        xt = (1 - t) * x0 + t * eps                # a point on each segment
        with autograd.record():
            loss = ((field(net, xt, t) - (eps - x0))**2).mean()
        loss.backward()
        trainer.step(1)
        if step >= steps - tail:
            tail_sum = tail_sum + loss             # stays on the device
    return net, float(tail_sum) / tail
```

```{.python .input #score-matching-diffusion-flow-cfm-train}
#@tab pytorch
def make_net():                         # 3 -> 256 -> 256 -> 2, Glorot weights, zero biases
    net = nn.Sequential(nn.Linear(3, 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh(),
                        nn.Linear(256, 2))
    for layer in net[::2]:
        nn.init.xavier_uniform_(layer.weight)
        nn.init.zeros_(layer.bias)
    return net

def field(net, x, t):                   # the time enters centered, as 2t - 1
    return net(torch.cat([x, 2 * t - 1], 1))

def train_rf(sample_pairs, steps=10000, batch=2048, tail=500):
    """Regress v(x_t, t) on eps - x0 (papers: -(x1 - x0) at time 1 - t).
    Return the net and the mean tail loss."""
    net = make_net()
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)   # 3e-3 -> 0
    tail_sum = torch.zeros(())
    for step in range(steps):
        x0, eps = sample_pairs(batch)              # data, noise
        t = torch.rand(batch, 1)
        xt = (1 - t) * x0 + t * eps                # a point on each segment
        loss = ((field(net, xt, t) - (eps - x0))**2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step >= steps - tail:
            tail_sum += loss.detach()              # stays on the device
    return net, (tail_sum / tail).item()
```

```{.python .input #score-matching-diffusion-flow-cfm-train}
#@tab tensorflow
def make_net():                         # Dense: Glorot-uniform weights, zero biases
    net = tf.keras.Sequential([tf.keras.layers.Dense(256, 'tanh'),
                               tf.keras.layers.Dense(256, 'tanh'),
                               tf.keras.layers.Dense(2)])
    net.build((None, 3))
    return net

def field(net, x, t):                   # the time enters centered, as 2t - 1
    return net(tf.concat([x, 2 * t - 1], 1))

def train_rf(sample_pairs, steps=10000, batch=2048, tail=500):
    """Regress v(x_t, t) on eps - x0 (papers: -(x1 - x0) at time 1 - t).
    Return the net and the mean tail loss."""
    net = make_net()
    lr = tf.keras.optimizers.schedules.CosineDecay(3e-3, steps)   # 3e-3 -> 0
    opt = tf.keras.optimizers.Adam(lr)

    @tf.function
    def train_step():
        x0, eps = sample_pairs(batch)              # data, noise
        t = tf.random.uniform((batch, 1))
        xt = (1 - t) * x0 + t * eps                # a point on each segment
        with tf.GradientTape() as tape:
            loss = tf.reduce_mean((field(net, xt, t) - (eps - x0))**2)
        grads = tape.gradient(loss, net.trainable_variables)
        opt.apply_gradients(zip(grads, net.trainable_variables))
        return loss

    tail_sum = tf.zeros(())
    for step in range(steps):
        loss = train_step()
        if step >= steps - tail:
            tail_sum += loss                       # stays on the device
    return net, float(tail_sum) / tail
```

```{.python .input #score-matching-diffusion-flow-cfm-train}
#@tab jax
def make_params(key, sizes=(3, 256, 256, 2)):  # Glorot-uniform weights, zero biases
    glorot = jax.nn.initializers.glorot_uniform()
    keys = jax.random.split(key, len(sizes) - 1)
    return [(glorot(k, (i, o)), jnp.zeros(o))
            for k, i, o in zip(keys, sizes[:-1], sizes[1:])]

def mlp(params, x):
    for W, b in params[:-1]:
        x = jnp.tanh(x @ W + b)
    W, b = params[-1]
    return x @ W + b

def field(params, x, t):                # the time enters centered, as 2t - 1
    return mlp(params, jnp.concatenate([x, 2 * t - 1], 1))

def train_rf(sample_pairs, steps=10000, batch=2048, tail=500):
    """Regress v(x_t, t) on eps - x0 (papers: -(x1 - x0) at time 1 - t).
    Return the parameters and the mean tail loss; sample_pairs(key, n) draws
    n (data, noise) pairs."""
    opt = optax.adam(optax.cosine_decay_schedule(3e-3, steps))   # 3e-3 -> 0
    def loss_fn(params, key):
        k_pairs, k_t = jax.random.split(key)
        x0, eps = sample_pairs(k_pairs, batch)     # data, noise
        t = jax.random.uniform(k_t, (batch, 1))
        xt = (1 - t) * x0 + t * eps                # a point on each segment
        return ((field(params, xt, t) - (eps - x0))**2).mean()
    def step(carry, key):
        params, state = carry
        loss, grads = jax.value_and_grad(loss_fn)(params, key)
        updates, state = opt.update(grads, state)
        return (optax.apply_updates(params, updates), state), loss
    k_init, k_steps = jax.random.split(jax.random.key(int(rng.integers(2**31))))
    params = make_params(k_init)
    (params, _), losses = jax.lax.scan(step, (params, opt.init(params)),
                                       jax.random.split(k_steps, steps))
    return params, float(losses[-tail:].mean())
```

第一次运行让噪声与数据独立配对。由 CFM 定理，其损失到不了零，它停在哪里就衡量了线段交叉的程度。地板 $C$ 是给定 $\mathbf{x}_t$ 时 $\boldsymbol{\epsilon} - \mathbf{x}_0$ 的条件方差对 $t$ 的平均。训练之前能知道它吗？对有限数据集能，而且不需要任何网络。给定 $\mathbf{x}_t$，$\mathbf{x}_0$ 的后验在每个训练点 $\mathbf{x}_0'$ 上放置的权重正比于
$\exp\big(-\|\mathbf{x}_t - (1 - t)\, \mathbf{x}_0'\|^2 / 2t^2\big)$。目标是 $\boldsymbol{\epsilon} - \mathbf{x}_0 = (\mathbf{x}_t - \mathbf{x}_0)/t$，所以它的条件方差是 $\mathbf{x}_0$ 的后验方差除以 $t^2$。函数 `pairing_floor` 把这个量对 $4{,}000$ 次 $(t, \mathbf{x}_0, \boldsymbol{\epsilon})$ 抽取取平均再减半，因为 `train_rf` 报告的损失是按坐标的。

```{.python .input #mdl-flow-matching-transport-example-two-moons-2}
def pairing_floor(data, rng, m=4000, chunk=500):
    """Floor C of independent pairing, per coordinate: E Var(eps - x0 | x_t) / 2."""
    t = rng.uniform(0, 1, (m, 1))
    xt = (1 - t) * data[rng.integers(0, len(data), m)] + t * rng.standard_normal((m, 2))
    var = []
    for i in range(0, m, chunk):              # posterior of x0 over all training points
        ti, xi = t[i:i + chunk], xt[i:i + chunk]
        d2 = ((xi**2).sum(1, keepdims=True) - 2 * (1 - ti) * xi @ data.T
              + (1 - ti)**2 * (data**2).sum(1))           # |x_t - (1 - t) x0'|^2
        logw = -d2 / (2 * ti**2)
        r = np.exp(logw - logw.max(1, keepdims=True))
        r /= r.sum(1, keepdims=True)
        v = r @ (data**2).sum(1) - ((r @ data)**2).sum(1)  # Var(x0 | x_t), summed
        var.append(v / ti[:, 0]**2)           # eps - x0 = (x_t - x0) / t
    return np.concatenate(var).mean() / 2

print(f'floor of the independent pairing, per coordinate: {pairing_floor(moons, rng):.2f}')
```

地板约为每坐标 $1.37$，且估计值在第二位小数上随抽取而动。一个完美的网络会停在那里。我们的网络有两个 $256$ 单元的隐层和 $10{,}000$ 步、每步 $2{,}048$ 个配对，用来接近它。

```{.python .input #mdl-flow-matching-transport-example-two-moons-1}
#@tab mxnet
data = mnp.array(moons)
def independent_pairs(n):                       # random data rows, fresh noise
    return data[mnp.random.randint(0, len(data), (n,))], mnp.random.normal(0, 1, (n, 2))

net, plateau = train_rf(independent_pairs)
print(f'CFM loss, mean of the last 500 batches: {plateau:.2f}')
```

```{.python .input #mdl-flow-matching-transport-example-two-moons-1}
#@tab pytorch
data = torch.tensor(moons, dtype=torch.float32)
def independent_pairs(n):                       # random data rows, fresh noise
    return data[torch.randint(0, len(data), (n,))], torch.randn(n, 2)

net, plateau = train_rf(independent_pairs)
print(f'CFM loss, mean of the last 500 batches: {plateau:.2f}')
```

```{.python .input #mdl-flow-matching-transport-example-two-moons-1}
#@tab tensorflow
data = tf.constant(moons, tf.float32)
def independent_pairs(n):                       # random data rows, fresh noise
    return (tf.gather(data, tf.random.uniform((n,), 0, len(moons), tf.int32)),
            tf.random.normal((n, 2)))

net, plateau = train_rf(independent_pairs)
print(f'CFM loss, mean of the last 500 batches: {plateau:.2f}')
```

```{.python .input #mdl-flow-matching-transport-example-two-moons-1}
#@tab jax
data = jnp.asarray(moons, dtype=jnp.float32)
def independent_pairs(key, n):                  # random data rows, fresh noise
    k_rows, k_noise = jax.random.split(key)
    return (data[jax.random.randint(k_rows, (n,), 0, len(data))],
            jax.random.normal(k_noise, (n, 2)))

net, plateau = train_rf(independent_pairs)
print(f'CFM loss, mean of the last 500 batches: {plateau:.2f}')
```

损失停在每坐标约 $1.4$，离地板只差百分之几。所以 $1.4$ 的损失并不意味着拟合得差。其中几乎全部是交叉线段的分歧，任何网络都无法消除。由 CFM 定理，只有超出地板的部分才是场的误差。

不过那百分之几并不像看起来那么小。目标的均方是每坐标 $2$，噪声与标准化数据各贡献一，而其中 $1.37$ 是地板。因此场本身的均方只有约 $0.6$，其误差是它的百分之几。在样本中我们还会再见到这个误差。

采样是用欧拉法（:numref:`sec_mdl-euler-runge-kutta`）把 $\dot{\mathbf{x}} = \mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t)$ 从 $t = 1$ 积分到 $0$：$K$ 步，每步长 $1/K$，在
$t = 1, 1 - 1/K, \ldots, 1/K$ 处各减去 $\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t)/K$。函数 `euler_path` 返回整条轨迹，形状为 `(steps + 1, n, 2)`；其最后一行就是样本。

```{.python .input #score-matching-diffusion-flow-cfm-sample}
#@tab mxnet
def euler_path(net, z, steps):
    q = mnp.array(z, dtype='float32')
    path = [q]
    for k in range(steps):                     # t = 1, 1 - 1/steps, ..., 1/steps
        t = mnp.full((len(z), 1), 1 - k / steps)
        q = q - field(net, q, t) / steps
        path.append(q)
    return mnp.stack(path).asnumpy()
```

```{.python .input #score-matching-diffusion-flow-cfm-sample}
#@tab pytorch
@torch.inference_mode()
def euler_path(net, z, steps):
    q = torch.tensor(z, dtype=torch.float32)
    path = [q]
    for k in range(steps):                     # t = 1, 1 - 1/steps, ..., 1/steps
        t = torch.full((len(z), 1), 1 - k / steps)
        q = q - field(net, q, t) / steps
        path.append(q)
    return torch.stack(path).numpy()
```

```{.python .input #score-matching-diffusion-flow-cfm-sample}
#@tab tensorflow
def euler_path(net, z, steps):
    q = tf.constant(z, tf.float32)
    path = [q]
    for k in range(steps):                     # t = 1, 1 - 1/steps, ..., 1/steps
        t = tf.fill((len(z), 1), 1 - k / steps)
        q = q - field(net, q, t) / steps
        path.append(q)
    return tf.stack(path).numpy()
```

```{.python .input #score-matching-diffusion-flow-cfm-sample}
#@tab jax
def euler_path(params, z, steps):
    def step(q, t):
        q = q - field(params, q, jnp.full((len(z), 1), t)) / steps
        return q, q
    q1 = jnp.asarray(z, dtype=jnp.float32)                # noise at t = 1
    _, path = jax.lax.scan(step, q1, 1 - jnp.arange(steps) / steps)
    return np.concatenate([np.asarray(q1)[None], np.asarray(path)])
```

精确场的一步会给出分数 $0.9$ 的点质量。对训练出的场，代码单元用 $K = 1, 2, 4, \ldots, 64$ 步积分噪声数组 `z_eval`，并在对数–对数坐标上画出到留出数据的平方能量距离。估计是无偏的，所以在度量的分辨率下它可能为负；绘图把它截断在 $10^{-3}$。

```{.python .input #score-matching-diffusion-flow-steps-quality}
steps_list = [1, 2, 4, 8, 16, 32, 64]
eds = [energy_distance(euler_path(net, z_eval, K)[-1], held_out) for K in steps_list]
print('  '.join(f'{K}: {e:.3f}' for K, e in zip(steps_list, eds)))
d2l.plot(steps_list, np.maximum(eds, 1e-3), 'Euler steps',
         'squared energy distance', xscale='log', yscale='log')
```

一步的分数为 $0.7$ 到 $0.75$，与均值处的点质量（$0.9$）同一量级：网络不完美地学会了精确场在 $t = 1$ 处施行的坍缩。两步为 $0.16$ 到 $0.19$，四步 $0.03$ 到 $0.04$，八步约 $0.01$ 或更少，从十六步起分数停留在零附近几个千分之内。这个下降是欧拉法的离散化误差。剩下的是训练场的误差，它小到了度量在 $2{,}048$ 个点上能分辨的极限。步数越多越好，正如对一个不用求解器拟合的场所应当的那样；而 :numref:`sec_mdl-neural-odes` 中通过十步欧拉训练的场在其步数变细时反而变差了。

分数只是一个数字，值得看看它概括了什么。下一个单元画出 $1$、$2$、$8$ 和 $32$ 步的样本，旁边是留出数据。

```{.python .input #score-matching-diffusion-flow-cfm-panels}
panels = [(f'{K} Euler step(s)', euler_path(net, z_eval, K)[-1]) for K in (1, 2, 8, 32)]
fig, axes = d2l.plt.subplots(1, 5, figsize=(12, 2.6), sharex=True, sharey=True)
for ax, (title, s) in zip(axes, panels + [('held-out data', held_out)]):
    d2l.plot(s[:, 0], s[:, 1], title, fmts=('.',),
             xlim=(-2.5, 2.5), ylim=(-2.5, 2.5), axes=ax)
```

一步给出一团围绕均值的云，两步给出一条斜带。八步把云摊成两个月牙，之间仍散布着许多点。三十二步清掉了其中大部分，画出两个分开的月亮，像最后一幅的数据。但把它们放在数据旁边，它们略显厚重，缝隙里还留着几个点。更多的步也消不掉它们，所以这些瑕疵属于场而不属于求解器：它们就是损失与地板之间那百分之几的样子。

分数几乎察觉不到这些瑕疵。它比较点与点之间的平均距离，所以它早就报告质量在哪里，却很晚才报告边缘有多锋利；分数达到度量分辨率并不能保证样本像数据一样锋利。更多的步确实能消除的是求解器的误差，按分数算，这需要每个样本十六到三十二次网络调用。这就是独立配对在流中建造的弯曲的代价。

### Reflow
:label:`subsec_mdl-reflow`

独立配对是让流弯曲的原因，而训练出的模型能提供一个更好的配对。从新噪声运行它的 ODE，把每个噪声点 $\boldsymbol{\epsilon}$ 与它到达的端点
$\hat{\mathbf{x}}_0(\boldsymbol{\epsilon})$ 配对。一个流的轨迹从不交叉，所以这些配对比独立配对交叉得少得多。在新配对上重新训练同一架构，称为 **reflow** :cite:`Liu.Gong.Liu.2022`。

重新配对会有什么坏处吗？它可能破坏端点分布，或把相距更远的点配成一对。两者都没有。一个配对把它的点搬多远，用它的*传输代价*
$\mathbb{E}\, c(\mathbf{x}_1 - \mathbf{x}_0)$ 来衡量，即位移的凸函数 $c$（如位移的平方长度）在配对上的平均。在下面的陈述中，大写字母表示随机路径：$\mathbf{X}_t$ 是一对的直线段，$\mathbf{Z}_t$ 是从同一噪声点出发的流的轨迹。

**命题（reflow 保持边缘分布并降低传输代价）。**
*设数据点与噪声点的对 $(\mathbf{X}_0, \mathbf{X}_1)$ 有有限二阶矩，设 $\mathbf{X}_t = (1 - t) \mathbf{X}_0 + t \mathbf{X}_1$，
设 $\mathbf{u}_t$ 为这条直线路径的边缘速度，并设 $\mathbf{Z}_t$ 从噪声端
$\mathbf{Z}_1 = \mathbf{X}_1$ 出发沿时间倒着解 $\dot{\mathbf{Z}}_t = \mathbf{u}_t(\mathbf{Z}_t)$。设
$\mathbf{X}_t$ 对每个 $t > 0$ 有正密度，且 $\mathbf{u}_t$ 在 $\mathbf{x}$ 中连续可微且 Lipschitz、常数与 $t$ 无关，从而这个流存在。则
(i) 对每个 $t$，$\mathbf{Z}_t$ 的分布与 $\mathbf{X}_t$ 相同，特别地 $\mathbf{Z}_0 \sim p_0$；
(ii) 对每个凸函数 $c$，*

$$
\mathbb{E}\, c(\mathbf{Z}_1 - \mathbf{Z}_0) \;\le\; \mathbb{E}\, c(\mathbf{X}_1 - \mathbf{X}_0).
$$
:eqlabel:`eq_mdl-reflow-cost`

**证明。** (i) 由以 $\mathbf{z} = (\mathbf{X}_0, \mathbf{X}_1)$ 代入的边缘速度命题（取覆盖点质量的弱形式），$\mathbf{X}_t$ 的分布与 $\mathbf{u}_t$ 一起满足连续性方程。$\mathbf{Z}_t$ 的分布也满足它，因为 $\mathbf{Z}_t$ 随场 $\mathbf{u}_t$ 运动。两者在 $t = 1$ 时都等于 $p_1$，而同一个场下在某一时刻相符的两个连续性方程的解在每个时刻都相符。这个唯一性是我们没有完整证明的一步：
:numref:`sec_mdl-probability-flow-ode` 对光滑正密度给出了论证——沿每条轨迹两个对数密度都以速率
$-\nabla \cdot \mathbf{u}_t$ 变化——我们在此直接使用，不在弱形式中重做。(ii) 把位移写成时间积分并两次应用 Jensen 不等式：

$$
\begin{aligned}
\mathbb{E}\, c(\mathbf{Z}_1 - \mathbf{Z}_0)
&= \mathbb{E}\, c\Big(\int_0^1 \mathbf{u}_t(\mathbf{Z}_t)\, dt\Big)
\le \int_0^1 \mathbb{E}\, c\big(\mathbf{u}_t(\mathbf{Z}_t)\big)\, dt \\
&= \int_0^1 \mathbb{E}\, c\big(\mathbb{E}[\mathbf{X}_1 - \mathbf{X}_0 \mid \mathbf{X}_t]\big)\, dt
\le \mathbb{E}\, c(\mathbf{X}_1 - \mathbf{X}_0).
\end{aligned}
$$

第一个不等式是时间平均的 Jensen 不等式。等式先用 (i) 把 $\mathbf{Z}_t$ 换成 $\mathbf{X}_t$，再用边缘速度的定义。最后一个不等式是条件 Jensen 不等式。
$\blacksquare$

取 $c = \|\cdot\|^2$ 时，最后一步恰好损失掉条件方差，所以代价至少降低旧配对的地板那么多：
$\mathbb{E}\|\mathbf{Z}_1 - \mathbf{Z}_0\|^2 \le \mathbb{E}\|\mathbf{X}_1 - \mathbf{X}_0\|^2 - C$。
地板 $C$，训练中的煞风景之物，正是一轮 reflow 所保证的节省。在没有线段交叉之处，地板为零，重新配对无利可图。

这些假设比我们的示例所能满足的更强。对两个点，以及对任何与高斯噪声独立配对的有限训练集，边缘场在 $[\delta, 1]$（每个 $\delta > 0$）上 Lipschitz，但直到 $t = 0$ 不然：两点场在 $t = 0.5$ 处的斜率 $-14$ 在 $t \to 0$ 时无界增长。于是证明只覆盖到时刻 $\delta$ 的流：它给出 $t \ge \delta$ 时的 (i)，以及形式为
$\mathbb{E}\, c\big((\mathbf{Z}_1 - \mathbf{Z}_\delta)/(1 - \delta)\big) \le \mathbb{E}\, c(\mathbf{X}_1 - \mathbf{X}_0)$ 的 (ii)。
$\delta \to 0$ 的极限我们没有证明，在这个意义上，随后的示例超出了该命题。

对两个点，结论可以直接验证。一维中的流保序，所以一轮就把每个噪声点 $\epsilon$ 与 $a \operatorname{sign}(\epsilon)$ 配对（练习
:exref:`ex_mdl-flow-matching-transport-reflow-two-points`）。这个配对的代价是 $a^2 - 2a\sqrt{2/\pi} + 1 = 1.81$，相比之下独立配对为 $a^2 + 1 = 5$，且其线段从不交叉，所以第二轮 $C = 0$，其场可被一步欧拉精确积分。

对两个月亮，代码单元抽取 $8{,}192$ 个新噪声点，把训练好的模型积分 $32$ 步得到它们的端点，然后用 `train_rf` 在这些固定配对上训练一个新网络。

```{.python .input #mdl-score-matching-diffusion-flow-one-reflow-round-measured}
#@tab mxnet
eps_pairs = rng.standard_normal((8192, 2))            # noise endpoints, kept
x0_pairs = euler_path(net, eps_pairs, 32)[-1]         # the model's own endpoints
X0, Eps = mnp.array(x0_pairs), mnp.array(eps_pairs)
def model_pairs(n):                                   # the same pairs, never re-paired
    i = mnp.random.randint(0, len(x0_pairs), (n,))
    return X0[i], Eps[i]

net2, plateau2 = train_rf(model_pairs)
print(f'reflow loss, mean of the last 500 batches: {plateau2:.4f}')
```

```{.python .input #mdl-score-matching-diffusion-flow-one-reflow-round-measured}
#@tab pytorch
eps_pairs = rng.standard_normal((8192, 2))            # noise endpoints, kept
x0_pairs = euler_path(net, eps_pairs, 32)[-1]         # the model's own endpoints
X0, Eps = (torch.tensor(p, dtype=torch.float32) for p in (x0_pairs, eps_pairs))
def model_pairs(n):                                   # the same pairs, never re-paired
    i = torch.randint(0, len(X0), (n,))
    return X0[i], Eps[i]

net2, plateau2 = train_rf(model_pairs)
print(f'reflow loss, mean of the last 500 batches: {plateau2:.4f}')
```

```{.python .input #mdl-score-matching-diffusion-flow-one-reflow-round-measured}
#@tab tensorflow
eps_pairs = rng.standard_normal((8192, 2))            # noise endpoints, kept
x0_pairs = euler_path(net, eps_pairs, 32)[-1]         # the model's own endpoints
X0, Eps = (tf.constant(p, tf.float32) for p in (x0_pairs, eps_pairs))
def model_pairs(n):                                   # the same pairs, never re-paired
    i = tf.random.uniform((n,), 0, len(x0_pairs), tf.int32)
    return tf.gather(X0, i), tf.gather(Eps, i)

net2, plateau2 = train_rf(model_pairs)
print(f'reflow loss, mean of the last 500 batches: {plateau2:.4f}')
```

```{.python .input #mdl-score-matching-diffusion-flow-one-reflow-round-measured}
#@tab jax
eps_pairs = rng.standard_normal((8192, 2))            # noise endpoints, kept
x0_pairs = euler_path(net, eps_pairs, 32)[-1]         # the model's own endpoints
X0, Eps = jnp.asarray(x0_pairs, jnp.float32), jnp.asarray(eps_pairs, jnp.float32)
def model_pairs(key, n):                              # the same pairs, never re-paired
    i = jax.random.randint(key, (n,), 0, len(X0))
    return X0[i], Eps[i]

net2, plateau2 = train_rf(model_pairs)
print(f'reflow loss, mean of the last 500 batches: {plateau2:.4f}')
```

reflow 的损失停在千分之一以下，而第一个损失停在 $1.4$，所以新的线段几乎从不交叉。没有交叉的场沿其轨迹近乎常数，那么几个欧拉步就该够用。下一个单元从同一个噪声数组出发，分别用 $1$、$2$ 和 $32$ 步从两个模型采样。

它还打印新旧配对的均方长度，即命题所约束的那个代价。旧配对代价为 $4$：噪声与标准化数据在两个坐标中各有单位方差，而独立抽取的方差相加。独立配对的地板按两个坐标相加是上面打印值的两倍，约 $2.75$。因此对精确边缘流，命题保证新的配对代价至多约 $1.25$。

```{.python .input #mdl-flow-matching-transport-reflow-1}
for K in (1, 2, 32):
    e1 = energy_distance(euler_path(net, z_eval, K)[-1], held_out)
    e2 = energy_distance(euler_path(net2, z_eval, K)[-1], held_out)
    print(f'{K:2d} Euler step(s): squared energy distance  original {e1:.3f}'
          f'  reflowed {e2:.3f}')
x0_indep = moons[rng.integers(0, len(moons), len(eps_pairs))]
print(f'mean squared pair length: independent {np.mean(np.sum((eps_pairs - x0_indep)**2, 1)):.2f}'
      f', reflowed {np.mean(np.sum((eps_pairs - x0_pairs)**2, 1)):.2f}')
```

reflow 后的模型一步欧拉的分数与原模型三十二步相同：至多一两个千分，即度量的分辨率，而原模型的一步曾得到约 $0.7$。它不可能做得更好：reflow 后的网络被训练来复现原模型的 $32$ 步端点，所以它连同样本一起继承了第一个模型的误差。

配对的均方长度从 $4$ 降到约 $0.3$，远低于界所保证的 $1.25$。松弛出在证明的第一步：时间平均的 Jensen 不等式在第一个流的弯曲轨迹上远非紧。

直度也可以度量：看每条 $32$ 步轨迹与连接其两端的弦的平均距离。

```{.python .input #mdl-flow-matching-transport-reflow-2}
def chord_gap(P):                                     # P: (steps + 1, n, 2) trajectory
    chord = P[0] + (P[-1] - P[0]) * np.linspace(0, 1, len(P))[:, None, None]
    return np.linalg.norm(P - chord, axis=-1).mean()

print(f'mean distance from the chord: original {chord_gap(euler_path(net, z_eval, 32)):.3f}'
      f', reflowed {chord_gap(euler_path(net2, z_eval, 32)):.3f}')
```

原模型的轨迹偏离弦约四分之一单位。它们先朝均值出发——单步欧拉留下的地方——之后才转向月亮。reflow 后的轨迹保持在弦的半个百分之点以内，近了约五十倍，这就是一步就够的原因。reflow 能把流拉直，却不能使它最优。在多于一个维度的空间里，流可以既直又无交叉，却仍把质量搬得比必要的更远。

## 最优传输与直度
:label:`sec_mdl-ot-connection`

### 耦合与 Wasserstein 距离

reflow 降低了传输代价。它能低到多少，最便宜配对的流是直的吗？我们重述
:numref:`sec_mdl-optimal-transport` 的术语。$p_0$ 与 $p_1$ 的一个**耦合**（coupling）$\pi$ 是具有这两个边缘的联合分布，一份说明多少质量从每个源点走到每个目标点的计划。**2-Wasserstein 距离**是平方距离下最便宜计划的代价，

$$
W_2^2(p_0, p_1) = \min_{\pi \in \Pi(p_0, p_1)}\ \mathbb{E}_{(\mathbf{x}_0, \mathbf{x}_1) \sim \pi}
\left[\, \| \mathbf{x}_1 - \mathbf{x}_0 \|^2 \right],
$$
:eqlabel:`eq_mdl-w2`

其中 $\Pi(p_0, p_1)$ 是耦合的集合。所以 $W_2^2$ 是把一个分布变成另一个的最小均方位移。

最便宜的计划长什么样？当两个分布之一有密度且二阶矩都有限时，它是唯一的，而且不分拆质量：它是从有密度的那个分布出发的映射。对我们而言这个分布是噪声 $p_1$，从噪声到数据的映射是一个凸函数的梯度，即 *Brenier 映射*。这是 Brenier 定理
:cite:`Brenier.1991`，我们引用而不证明。数据不需要有密度：两个点没有，$8{,}192$ 个月亮这样的有限训练集也没有。在直线上这个定理很容易想象：一元凸函数的导数永不减少，所以最优映射保持点的次序。

最小的情形是一维高斯：数据 $\mathcal{N}(m, s^2)$，$s > 0$，噪声 $\mathcal{N}(0, 1)$。排序配对把每个分位数送到同一分位数，$x_0 = m + s\epsilon$，代价为 $\mathbb{E}(m + s\epsilon - \epsilon)^2 = m^2 + (s - 1)^2$。独立配对的代价是 $\mathbb{E}(\epsilon - x_0)^2 = m^2 + 1 + s^2$。在一维中，排序配对对每个凸代价都是最优的：若两对交叉，交换它们的目标不会增加代价
（练习 :exref:`ex_mdl-divergences-distances-eqref-eq-mdl-w1`d of
:numref:`sec_mdl-test-functions-transport`）。因此

$$
W_2^2\big(\mathcal{N}(0, 1), \mathcal{N}(m, s^2)\big) = m^2 + (s - 1)^2 .
$$
:eqlabel:`eq_mdl-w2-gaussian-1d`

这个距离把平移均值的代价与拉伸宽度的代价分开。在 $\mathcal{N}(0, 4)$ 与 $\mathcal{N}(0, 1)$ 之间它是 $1$，而独立配对为 $5$（:numref:`fig_mdl-dyn-couplings-energy` 的面板 (a) 和 (b)）：独立配对把五分之四的代价花在让质量越过其他质量上。

这解释了 :numref:`fig_mdl-dyn-fm-paths` 中轨迹的终点。一维中流的轨迹不能交叉，所以流保序，而保序配对就是最优配对。在直线上，一轮 reflow 因此就达到最优传输
（练习 :exref:`ex_mdl-flow-matching-transport-reflow-two-points`）。

在二维中，不交叉并不够。让一个标准高斯云绕原点在单位时间内转四分之一圈，场给点 $(\xi_1, \xi_2)$ 指派速度
$\tfrac{\pi}{2}\, (-\xi_2, \xi_1)$。没有任何两条轨迹交叉，云最终回到起点，所以
$W_2^2(p_0, p_1) = 0$。然而每个粒子都在动，速度为
$\tfrac{\pi}{2}\|\mathbf{x}\|$。它是一个旋转木马：人人都在旅行，而人群整体哪儿也不去
（:numref:`fig_mdl-dyn-couplings-energy` 的面板 (c)）。

把弧线拉直治不了这个。把每个 $\mathbf{x}_0$ 与它的四分之一转 $\mathbf{R}\mathbf{x}_0$ 配对并用线段连接。线段 $\big((1 - t)\mathbf{I} + t\mathbf{R}\big)\mathbf{x}_0$ 从不交叉，因为该矩阵对每个 $t$ 都可逆，且每条线段都是恒速走过的。所以 $C = 0$，reflow 不改变这个配对，然而它的代价是 $\mathbb{E}\|\mathbf{R}\mathbf{x}_0 - \mathbf{x}_0\|^2 = 4$，相比之下 $W_2^2 = 0$。在直线上，交叉是浪费运动的唯一方式。在平面里，一个配对可以既直又无交叉却仍然错。Brenier 定理说明了它缺什么。最优映射是凸函数的梯度，而四分之一转不是任何东西的梯度：梯度的导数是对称矩阵，而 $\mathbf{R}$ 不对称。

![移动一个高斯分布的三种方式。(a) 数据 $\mathcal{N}(0,4)$（$t=0$）与噪声 $\mathcal{N}(0,1)$（$t=1$）的独立配对，画出十个等距分位数水平（$0.05, 0.15, \ldots, 0.95$）：线段交叉，均方位移为 $5$。(b) 排序配对 $x_0=2\epsilon$ 永不交叉，代价为 $1$，即平方 Wasserstein 距离。(c) 平面上的标准高斯云转过四分之一圈。旋转的弧（虚线）动能为 $\pi^2/2$。把每个点与它的四分之一转配对的弦（箭头）是直的、从不交叉且代价为 $4$。云回到起点，所以 $W_2^2=0$：在二维中，直的、无交叉的配对不必是最优的。](../img/mdl-dyn-couplings-energy.svg)
:label:`fig_mdl-dyn-couplings-energy`

配对只记录每个粒子终止在哪里。中间的运动该怎么计费？考虑一个粒子在单位时间内沿某条路径 $\mathbf{x}_t$ 从 $\mathbf{x}_1$ 走到 $\mathbf{x}_0$。按时间平均的 Jensen 不等式，

$$
\int_0^1 \|\dot{\mathbf{x}}_t\|^2\, dt
\;\ge\; \Big\| \int_0^1 \dot{\mathbf{x}}_t\, dt \Big\|^2
= \|\mathbf{x}_1 - \mathbf{x}_0\|^2,
$$

等号只在速度为常数时成立。平方速率的积分在恒速直线上最小，它对每一次绕路与每一次变速都计费。它对粒子的平均就是一个流的**动能**，
$\int_0^1 \mathbb{E}\|\mathbf{u}_t(\mathbf{x}_t)\|^2\, dt$。旋转木马的动能为
$(\pi/2)^2\, \mathbb{E}\|\mathbf{x}\|^2 = \pi^2/2 \approx 4.9$，
全部浪费掉了。

动能也给端点相同的流排序。取数据 $\mathcal{N}(0, 4)$ 与噪声 $\mathcal{N}(0, 1)$ 之间的三个流：排序配对的直的流、独立配对下直线段的边缘流，以及
:numref:`sec_mdl-score-velocity-dictionary` 的余弦路径。哪个最便宜？由直线段拼装的流会胜过不是的流吗？三个流都有高斯边缘 $\mathcal{N}(0, s_t^2)$，所以速度为
$(\dot{s}_t/s_t)\, x$，动能为 $\int_0^1 \dot{s}_t^2\, dt$
（练习 :exref:`ex_mdl-flow-matching-transport-kinetic-energy`）。代码单元先用样本排序核对两个配对代价 $5$ 与 $1$。

```{.python .input #mdl-flow-matching-transport-couplings-and-the-wasserstein-distance}
n = 200_000
x0, eps = 2 * rng.standard_normal(n), rng.standard_normal(n)
print(f'data N(0,4), noise N(0,1): independent pairing {np.mean((eps - x0)**2):.2f}, '
      f'sorted pairing {np.mean((np.sort(eps) - np.sort(x0))**2):.3f}')

def kinetic_energy(s, t):                    # marginals N(0, s_t^2): u_t(x) = (s'/s) x
    return np.sum(np.diff(s)**2 / np.diff(t))  # the integral of (ds/dt)^2

t = np.linspace(0, 1, 100_001)
for name, s in [('sorted, straight', 2 - t),
                ('independent, straight', np.sqrt(4 * (1 - t)**2 + t**2)),
                ('cosine path', np.sqrt(1 + 3 * np.cos(np.pi * t / 2)**2))]:
    print(f'{name:22s} kinetic energy {kinetic_energy(s, t):.3f}')
```

排序的直流最便宜，其动能为 $W_2^2 = 1$。意外的是另外两个的次序。独立配对的直线段产生的边缘流代价为 $1.86$，高于余弦路径的 $1.23$。其方差 $s_t^2 = 4(1 - t)^2 + t^2$ 先缩小——$t$ 从 $1$ 降到 $0.8$——然后增大，所以它的粒子先向内再向外。错误配对下的直的条件线段造不出直流。

### Benamou–Brenier 定理

三个流中最便宜的恰好花 $W_2^2$，即最便宜配对的代价。这不是高斯的偶然。两个分布之间最便宜的流总花最便宜配对的代价，而且它就是把该配对的每一对沿其线段恒速搬运的流。这是本节最深的事实。它把配端点的静态问题 :eqref:`eq_mdl-w2` 与流匹配训练的对象——流——连接起来。

**定理（Benamou–Brenier）。** *设 $p_0$ 与 $p_1$ 有有限二阶矩，且其中之一，这里是噪声 $p_1$，有密度。若 $\mathbf{u}_t$ 在 $\mathbf{x}$ 中连续可微且 Lipschitz、常数与 $t$ 无关，且该对满足以 $p_0$ 与 $p_1$ 为端点的连续性方程，则称对 $(p_t, \mathbf{u}_t)$ 为容许的。
(i) 每个容许对的动能至少为 $W_2^2(p_0, p_1)$。
(ii) 把一个最优耦合的各对用直线段连接。若这条路径的边缘速度是容许的，则其动能为
$W_2^2(p_0, p_1)$，于是，对容许对取最小，* :cite:`Benamou.Brenier.2000`

$$
W_2^2(p_0, p_1)
= \min_{(p_t, \mathbf{u}_t)}\ \int_0^1 \int \| \mathbf{u}_t(\mathbf{x}) \|^2\, p_t(\mathbf{x})\, d\mathbf{x}\, dt .
$$
:eqlabel:`eq_mdl-benamou-brenier`

例如，当 Brenier 映射是一个光滑微分同胚、其导数与逆导数都有界时，(ii) 中的条件成立。没有它等式仍然成立，只是最小值取在平方可积速度的连续性方程的弱解之上。这个一般形式我们不证明，而我们的示例也用不到它：两个点的最优场斜率为 $1/t$，不容许。

**证明。** 我们从下方和上方把最小动能用 $W_2^2$ 约束。步骤 II 是下界 (i)，步骤 III 给出 (ii)。

I. *每个流定义一个耦合。* 设 $\mathbf{Z}_t$ 从 $\mathbf{Z}_1 \sim p_1$ 出发沿时间倒着解
$\dot{\mathbf{Z}}_t = \mathbf{u}_t(\mathbf{Z}_t)$。
由 reflow 命题中用过的唯一性事实，$\mathbf{Z}_t \sim p_t$ 对每个 $t$，所以 $(\mathbf{Z}_0, \mathbf{Z}_1)$ 是 $p_0$ 与 $p_1$ 的一个耦合。

II. *下界。* 这个耦合的代价至少是 $W_2^2$，而时间平均的 Jensen 不等式用动能约束它：

$$
\begin{aligned}
W_2^2(p_0, p_1)
&\le \mathbb{E} \left\| \mathbf{Z}_1 - \mathbf{Z}_0 \right\|^2
= \mathbb{E} \left\| \int_0^1 \mathbf{u}_t(\mathbf{Z}_t)\, dt \right\|^2 \\
&\le \int_0^1 \mathbb{E} \left\| \mathbf{u}_t(\mathbf{Z}_t) \right\|^2 dt
= \int_0^1\!\! \int \|\mathbf{u}_t\|^2\, p_t\, d\mathbf{x}\, dt .
\end{aligned}
$$

III. *上界。* 取最优耦合 $\pi^\star$ 及其直线插值 $\mathbf{X}_t = (1 - t)\mathbf{X}_0 + t\mathbf{X}_1$，其边缘速度为
$\mathbf{u}_t(\mathbf{x}) = \mathbb{E}[\mathbf{X}_1 - \mathbf{X}_0 \mid \mathbf{X}_t = \mathbf{x}]$。
按弱形式的边缘速度命题，这一对满足以正确端点为界的连续性方程，而按条件 Jensen 不等式，其动能为

$$
\int_0^1 \mathbb{E}\big\|\mathbb{E}[\mathbf{X}_1 - \mathbf{X}_0 \mid \mathbf{X}_t]\big\|^2\, dt
\le \mathbb{E}\|\mathbf{X}_1 - \mathbf{X}_0\|^2 = W_2^2(p_0, p_1).
$$

两个界相遇。$\blacksquare$

这个定理对模型说了什么？在一个最优配对上训练整流流，开篇的愿望就实现了：地板为零，精确场沿每条轨迹为常数，一步长度为一的欧拉法无误差地积分它。这两个性质都是证明中取等号的情形，那两个不等式我们在 reflow 命题里见过。当最优耦合的流容许时，它达到下界，所以 III 中的不等式对它是等式，条件方差为零：最优耦合的线段不交叉。II 中的 Jensen 不等式只在每个粒子恒速运动时才紧，所以每个最小值点都让粒子沿直线恒速运动。逆命题不成立，四分之一转已经表明。流可以又直、又无交叉、一步精确却不是最便宜的；只有当它的配对也是最优的时候，它才达到 $W_2^2$
（练习 :exref:`ex_mdl-flow-matching-transport-reflow-fixed-points`）。

最优耦合是目标，而实践中有两个近似它的办法。reflow 按模型重新配对。*小批量最优传输*配对
:cite:`Tong.Fatras.Malkin.ea.2023,Pooladian.BenHamu.DomingoEnrich.ea.2023`
不需要训练好的模型：在每个训练步之前，它按总平方距离最小的指派对批内的噪声点与数据点重新配对。练习 :exref:`ex_mdl-flow-matching-transport-minibatch-ot`
用这种配对训练两个月亮，并度量它对损失平台、一步分数与配对长度的影响。两种方法都找不到两个分布的最优耦合。一个批内计划依赖于批。reflow 停在任何无交叉的配对上，最优与否都一样，正如四分之一转表明的那样，而且它还继承了第一个模型的误差。

## 用学得的场采样
:label:`sec_mdl-sampling-learned-dynamics`

把流拉直是省下网络调用的一种办法。另一种是把调用用得更好：更高阶的求解器，或把步子放在路径移动之处。这不仅适用于学得的速度，也适用于学得的得分，因为
:numref:`sec_mdl-score-based-generative-modeling` 的概率流 ODE 把得分变成速度场，而在方差保持路径上恰好变成流匹配会学到的那个场。一个样本的代价是每个求解器阶段一次场求值，问题是如何用掉这笔预算。我们做一个实验，用没有学习误差的场，这样其中每个误差都是求解器的。

Heun 法是二阶的，但每步要两次场求值。值得花两次吗？我们取贯穿全章的混合——位于 $\pm 2$、方差 $0.25$ 的两个成分——的*精确*得分的概率流 ODE，采用 $\beta(t)$ 从 $0.1$ 线性升到 $20$ 的方差保持调度。代码单元分别用欧拉法与 Heun 法（:numref:`sec_mdl-euler-runge-kutta`）从 $t = 1$ 积分到 $t = 0$，把 $8{,}000$ 个出发点的端点与一个 $800$ 步的 Heun 解比较。两种方法拿到相同的 $10$ 到 $80$ 次场求值预算（打印表的 NFE 行，"number of function evaluations"），花在两份时间网格上：$t$ 的等距步，以及向数据端 $t = 0$ 收缩的*平方*网格
$t_k = (1 - k/K)^2$（$k = 0, \ldots, K$）。Heun 的误差按步数的平方下降，欧拉的按步数下降，所以求值足够多时 Heun 必胜。十次够吗？

```{.python .input #score-matching-diffusion-flow-euler-vs-heun}
bmin, bmax = 0.1, 20.0
beta_fn = lambda t: bmin + t * (bmax - bmin)            # VP noise schedule
abar_fn = lambda t: np.exp(-(bmin * t + 0.5 * (bmax - bmin) * t**2))
def score_vp(q, t, means=(-2.0, 2.0), var=0.25):        # exact mixture score
    a = abar_fn(t)
    v = a * var + (1 - a)
    w = np.stack([np.exp(-(q - np.sqrt(a) * m)**2 / (2 * v)) for m in means])
    return (w * np.stack([(np.sqrt(a) * m - q) / v
                          for m in means])).sum(0) / w.sum(0)
def pf_ode(q, t):                                       # probability-flow ODE
    return -0.5 * beta_fn(t) * (q + score_vp(q, t))
def solve(q, ts, heun=False):                           # steps along grid ts
    for t1, t2 in zip(ts[:-1], ts[1:]):
        h, d1 = t2 - t1, pf_ode(q, t1)
        q = q + 0.5 * h * (d1 + pf_ode(q + h * d1, t2)) if heun else q + h * d1
    return q
grids = {'uniform': lambda K: np.linspace(1, 0, K + 1),     # equal steps in t
         'squared': lambda K: np.linspace(1, 0, K + 1)**2}  # dense near t = 0
z = rng.standard_normal(8000)
ref = solve(z, grids['uniform'](800), heun=True)        # fine reference
nfes = [10, 20, 40, 80]                                 # Heun: n // 2 steps
errs = {f'{m}, {g}': [np.abs(solve(z, grid(n // k), k == 2) - ref).mean()
                      for n in nfes]
        for g, grid in grids.items() for m, k in (('Euler', 1), ('Heun', 2))}
print(f'{"NFE":16s}' + ''.join(f'{n:8d}' for n in nfes))
for name, e in errs.items():
    print(f'{name:16s}' + ''.join(f'{v:8.4f}' for v in e))
d2l.plot(nfes, list(errs.values()), 'field evaluations', 'mean endpoint error',
         legend=list(errs), xscale='log', yscale='log')
```

在均匀网格上，阶数显示在速率里。预算每翻一倍，欧拉的误差大约减半，Heun 的误差除以一个从约三增长到四的因子。但在同等代价下，Heun 在 $10$ 次求值时（约 $0.08$ 对欧拉的 $0.04$）与 $20$ 次时（约 $0.03$ 对 $0.02$）都输了，只有从 $40$ 起才领先。在平方网格上 Heun 在每个预算下都赢，且在 $10$ 次求值时其误差约 $0.03$，低于欧拉在任何网格上的误差。欧拉则相反：平方网格把它的误差翻了一倍还多。在这个场上、小预算下，胜负由网格决定。

一阶方法怎么会胜过二阶方法？端点误差是带符号的步误差之和，而带符号的误差可以抵消。下一个单元度量抵消了多少。它取第 $k$ 个粗步从精确路径上一点出发时的误差，并把它乘以端点对该时刻位移的敏感度——从精确流的一条邻近轨迹读出。乘积 $c_k$ 是该步对端点误差的一阶贡献。单元打印两个表：求和后幸存的份额
$|\sum_k c_k| / \sum_k |c_k|$，以及任何抵消之前的总量
$\sum_k |c_k|$，都对出发点平均。它的最后一行说明每条路径的长度中有多大比例位于 $t = 1$ 与 $t = 0.5$ 之间。

```{.python .input #mdl-flow-matching-transport-solver-order-at-equal-cost-1}
def exact_path(q, ts):                  # fine Heun path, and the gain dx(0)/dx(t)
    qs = [np.stack([q, q + 1e-6])]      # the path and a close neighbor
    for t1, t2 in zip(ts[:-1], ts[1:]):
        qs.append(solve(qs[-1], [t1, t2], heun=True))
    qs = np.array(qs)
    return qs[:, 0], (qs[-1, 1] - qs[-1, 0]) / (qs[:, 1] - qs[:, 0])

def step_errors(ts, qs, gain, steps, heun):   # c_k, shape (steps, starting points)
    j = np.arange(0, len(ts), (len(ts) - 1) // steps)    # coarse nodes
    return np.array([gain[b] * (solve(qs[a], ts[[a, b]], heun) - qs[b])
                     for a, b in zip(j[:-1], j[1:])])   # step error, carried to 0

paths = {g: exact_path(z, grid(400)) for g, grid in grids.items()}   # 400 fine steps
cs = {f'{m}, {g}': [step_errors(grids[g](400), qs, gain, n // k, k == 2) for n in nfes]
      for g, (qs, gain) in paths.items() for m, k in (('Euler', 1), ('Heun', 2))}
stats = {'surviving share': (lambda c: np.abs(c.sum(0)).mean() / np.abs(c).sum(0).mean(), '.2f'),
         'total of |c_k|': (lambda c: np.abs(c).sum(0).mean(), '.4f')}   # sum_k |c_k|
for title, (stat, fmt) in stats.items():
    print(f'{title:16s}' + ''.join(f'{n:8d}' for n in nfes))
    for name, c in cs.items():
        print(f'{name:16s}' + ''.join(f'{stat(c_n):8{fmt}}' for c_n in c))
d = np.abs(np.diff(paths['uniform'][0], axis=0))    # |fine step| along each path
share = (d[:200].sum(0) / d.sum(0)).mean()           # first 200 steps: t from 1 to 0.5
print(f'share of the path length covered by t = 0.5: {share:.2f}')
```

到 $t = 0.5$ 时，路径走完的长度不到十分之一，因为在那段时间的大部分里，加噪后的分布接近 $\mathcal{N}(0, 1)$，后者的得分抵消了漂移。$t$ 的等距步把一半预算花在这十分之一上，这正是要试试密集网格的原因。

这些份额解释了欧拉的领先。在每个预算下，等距步上欧拉的步误差只有约八分之一幸存到端点，Heun 的却超过一半。抵消之前，欧拉的步误差其实更大：在第二个表里它的总量在每个预算下都是 Heun 的两倍多。倘若同样大的份额幸存，欧拉会处处落败。它的领先来自抵消，是这个场在这个网格上的性质，而不是这个方法的性质。平方网格把它拿走了：欧拉的步误差约三分之一幸存，Heun 的四分之一到五分之二。

出人意料的是，这几乎就是平方网格改变的全部。总量几乎不理会网格。$10$ 次求值的 Heun 总量在等距步上是 $0.13$，在平方网格上是 $0.125$，且在每个预算下两者都只差百分之几。欧拉的总量在平方网格上甚至更小，$10$ 次求值时约小七分之一，$80$ 次时约小十分之一，可它的端点误差却翻了一倍还多。所以把步子挤密只让步误差总量小了一点点。它改变的是抵消的多少——Heun 得利，欧拉受损。平方网格比看上去更粗糙：它在时刻 $t$ 的步长约为等距步的 $2\sqrt{t}$ 倍，在 $t = 1/4$ 以下更短，以上更长。

图像模型的采样器也把步子向数据端挤，而且它们靠测量来调节挤多少
:cite:`Karras.Aittala.Aila.ea.2022`，正如 :numref:`sec_diffusion-samplers`
所述。我们的表格说明了它们为什么必须测量：在一份网格上比较求解器，得到的是关于那份网格的陈述。

两个问题仍然悬而未决。没人知道如何在高维中廉价地找到最优配对；reflow 与批内重新配对只是逼近它。而章节开头的问题——一个模型能少到几步——对每个新场仍靠试验回答：步数与其位置是调出来的，不是推出来的。:numref:`chap_diffusion` 就图像问题接着讨论这两个问题。

## 小结

从噪声到数据的路径是可以选的。实现它的速度是逐样本路径的速度的后验均值，所以条件流匹配用最小二乘训练它，损失带一个地板 $C$，衡量这些路径的分歧程度。本节与上一节的每个模型都是这样训练的：它拟合一个闭式可知的逐样本量的条件均值，并用一个求解器采样。在高斯路径上，得分、噪声与速度都是同一个后验均值的仿射函数，所以一个网络可以读作其中任何一个。直的条件路径在线段交叉之处给出弯曲的流；reflow 用流自己的端点重新配对噪声，不增加传输代价，并在两个月亮上让一步欧拉追平三十二步。代价不能低于平方 Wasserstein 距离——端点之间任何流的最小动能——它只在最优配对下被恒速直线运动达到。一个场需要多少步还取决于步子放在哪里，因为网格决定了步误差抵消的多少。在贯穿全章的混合的精确场上，Heun 法在均匀网格上约 $40$ 次求值以下输给欧拉，而在向数据端挤密的网格上每个预算都赢。

## 练习

1. **随机插值。** ● :citet:`Albergo.Boffi.VandenEijnden.2023`
   把本节与上一节的路径写成
   $\mathbf{x}_t = a_t \mathbf{x}_0 + b_t \mathbf{x}_1 + c_t \mathbf{w}$，
   其中 $(\mathbf{x}_0, \mathbf{x}_1)$ 抽自 $p_0$ 与 $p_1$ 的一个耦合，$\mathbf{w} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ 与两者独立，且光滑的调度满足 $a_0 = b_1 = 1$ 与
   $a_1 = b_0 = c_0 = c_1 = 0$。当 $p_1$ 是高斯时，扩散与整流流的路径是单侧情形 $c \equiv 0$；潜变量项
   $c_t \mathbf{w}$ 服务于任意 $p_0$ 与 $p_1$ 之间的双侧路径。
    1. 在边缘速度 :eqref:`eq_mdl-marginal-velocity` 中取 $\mathbf{z} = (\mathbf{x}_0, \mathbf{x}_1, \mathbf{w})$。证明它等于
       $\mathbb{E}[\dot{a}_t \mathbf{x}_0 + \dot{b}_t \mathbf{x}_1 + \dot{c}_t \mathbf{w} \mid \mathbf{x}_t = \mathbf{x}]$，并写出相应的 CFM 损失 :eqref:`eq_mdl-cfm-loss`。
    1. 给出恢复整流流 :eqref:`eq_mdl-rf-path` 与余弦路径的调度，后者的数据与噪声系数分别为
       $\cos \tfrac{\pi t}{2}$ 与 $\sin \tfrac{\pi t}{2}$，两者都以独立端点与 $p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$ 为前提。
    1. 对 $p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$、独立端点与 $c_t > 0$，证明该插值与 $c \equiv 0$ 且用 $\sqrt{b_t^2 + c_t^2}$ 代替 $b_t$ 的插值有相同的边缘速度。
    1. 对 $c_t > 0$，证明
       $\nabla \log p_t(\mathbf{x}) = -\mathbb{E}[\mathbf{w} \mid \mathbf{x}_t = \mathbf{x}] / c_t$。
       当 $p_1$ 是任意分布而非高斯时，内部噪声提供了什么？
   :exlabel:`ex_mdl-score-matching-diffusion-flow-stochastic-interpolants`

1. **迟来的决定。** 取数据为 $\pm a$ 的两点示例。
    1. 给 $+a$ 点权重 $w$、$-a$ 点权重 $1 - w$。重做 :eqref:`eq_mdl-two-point-velocity` 的推导，证明后验均值变为
       $a \tanh\big((1 - t)\, a x/t^2 + \tfrac12 \log\tfrac{w}{1 - w}\big)$。
       从 $t = 1$ 到 $t = 0$ 的一步欧拉现在落在哪里？
    1. 对等权重，证明
       $\partial_x u_t(0) = \big(1 - (1 - t)\, a^2/t^2\big)/t$，
       且随 $t$ 下降，原点在 $t^* = \tfrac12\big(\sqrt{a^4 + 4a^2} - a^2\big)$ 处从吸引转为排斥，对 $a = 2$ 即
       $2\sqrt{2} - 2 \approx 0.83$。$t^*$ 在 $a \to \infty$ 与 $a \to 0$ 时如何变化？解释两个极限。
    1. 证明远离原点处斜率 $\partial_x u_t$ 趋于 $1/t$，且从 $t = h$ 到 $t = 0$ 的一步欧拉从任何 $\tanh$ 已饱和的点出发都恰好落在 $\pm a$ 上。那么流的哪一部分限制了定步长求解器？在哪些时刻？
    1. 地板为
       $C = \mathbb{E}_t \mathbb{E}_x \textrm{Var}(x_0 \mid x_t)/t^2$，其中
       $\textrm{Var}(x_0 \mid x_t = x) = a^2 \operatorname{sech}^2\big((1 - t)\, a x/t^2\big)$。
       证明 $C \le a^2 + 1$。然后解释为什么 $t = 0$ 附近的时刻对 $C$ 几乎没有贡献，尽管条件速度
       $(x - x_0)/t$ 在那里无界。利用 $x_t$ 在 $0$ 附近的密度为 $e^{-(1 - t)^2 a^2/2t^2}/t$ 量级这一事实。
   :exlabel:`ex_mdl-flow-matching-transport-late-decisions`

1. **高斯路径的动能。**
    1. 证明若一维中 $p_t = \mathcal{N}(0, s_t^2)$，速度 $u_t(x) = (\dot{s}_t/s_t)\, x$ 满足连续性方程，且其动能为 $\int_0^1 \dot{s}_t^2\, dt$。为什么高斯云不需要别的速度？
    1. 对数据 $\mathcal{N}(0, 4)$ 与噪声 $\mathcal{N}(0, 1)$，写出代码单元中三个流的 $s_t$：排序配对的直流、独立配对下直线段的边缘流，以及余弦路径。证明前两个的动能恰为 $1$ 与 $5 - \pi$。
    1. 对数据 $\mathcal{N}(0, 1)$ 重做独立配对。证明其边缘流动能为 $2 - \pi/2 \approx 0.43$，尽管 $W_2^2 = 0$。哪个配对不花代价？它的流是什么？
   :exlabel:`ex_mdl-flow-matching-transport-kinetic-energy`

1. [code] **两个点上的一轮 reflow。** 取数据 $\pm a$、噪声
   $\mathcal{N}(0, 1)$、独立配对，以及两点示例的边缘流
   :eqref:`eq_mdl-two-point-velocity`。
    1. 利用保序性命题
       :numref:`subsec_mdl-flow-order` 与对称性，证明
       从 $t = 1$ 到 $t = 0$ 的流映射为
       $\epsilon \mapsto a \operatorname{sign}(\epsilon)$，所以一轮 reflow 产生排序配对。
    1. 证明其代价为 $a^2 - 2a\sqrt{2/\pi} + 1$，对 $a = 2$ 约 $1.81$，相比之下独立配对为 $a^2 + 1 = 5$，并解释为什么这个代价就是 $W_2^2$。
    1. 证明 reflow 后的线段 $(1 - t)\, a \operatorname{sign}(\epsilon) + t\, \epsilon$ 从不交叉，所以第二轮的地板为 $C = 0$，并写出它的场。它的一步欧拉精确吗？
    1. 用 RK4 把闭式场从 $t = 1$ 的 $20{,}000$ 个高斯样本积分到 $t = 10^{-3}$（场的斜率如 $1/t$ 增长，所以在 $0$ 之前停下），并核对端点与代价。
    1. 对 $a = 2$，独立配对的地板为 $C \approx 2.03$。用练习
       :exref:`ex_mdl-flow-matching-transport-late-decisions` 中 (d) 部分的公式数值积分求出它，并找到收集了其中 $99\%$ 的时刻。核对 reflow 命题的界
       $\mathbb{E}\|\mathbf{Z}_1 - \mathbf{Z}_0\|^2 \le \mathbb{E}\|\mathbf{X}_1 - \mathbf{X}_0\|^2 - C$。它在这里留了多少松弛？
   :exlabel:`ex_mdl-flow-matching-transport-reflow-two-points`

1. [code] **小批量最优传输配对。** 把 `independent_pairs` 换成一个采样器：它以 $256$ 个噪声点与 $256$ 个数据点为一块抽取批量，并按总平方距离最小的指派
   （对 $256 \times 256$ 代价矩阵用 `scipy.optimize.linear_sum_assignment`）重新配对每一块，然后用 `train_rf` 训练。
    1. 报告损失平台、$1$、$2$、$8$ 和 $32$ 步时的平方能量距离，以及重新配对前后的均方配对长度。与独立配对和 reflow 比较。
    1. 证明重新配对后的噪声点仍是标准高斯样本，重新配对后的数据点仍是来自数据的样本，所以边缘场仍把 $p_1$ 搬到 $p_0$。
    1. 解释为什么批内配对不是两个分布的最优耦合，以及当块增大时会发生什么。两种重新配对方法哪个需要训练好的模型？哪个继承其误差？
   :exlabel:`ex_mdl-flow-matching-transport-minibatch-ot`

1. **预测目标的条件化。** 取高斯路径
   :eqref:`eq_mdl-gaussian-path`，数据为一维的
   $x_0 \sim \mathcal{N}(0, 1)$，走余弦路径。
    1. 计算作为 $t$ 的函数的 :numref:`tab_mdl-score-noise-velocity` 中各训练目标的方差：条件得分 $-\epsilon/\sigma_t$、噪声 $\epsilon$、干净点 $x_0$、速度 $\dot{\alpha}_t x_0 + \dot{\sigma}_t \epsilon$，以及 $\mathbf{v}$-目标 $\alpha_t \epsilon - \sigma_t x_0$。哪些会爆炸？在路径的哪一端？
    1. 在噪声上训练的网络输出 $\hat{\epsilon}$，误差为 $\delta$。证明由此导出的干净点
       $(x - \sigma_t \hat{\epsilon})/\alpha_t$ 带误差 $\sigma_t \delta/\alpha_t$，而由误差为 $\delta$ 的干净点预测导出的噪声带误差 $\alpha_t \delta/\sigma_t$。各自的误差在路径的哪一端被放大？
    1. 证明在余弦路径上速度目标等于 $\mathbf{v}$-目标的 $\pi/2$ 倍，所以 $\mathbf{v}$-预测就是速度预测，而由噪声预测导出的速度带误差
       $\pi\delta/(2\alpha_t)$。哪些参数化在两端都让误差有界？
    1. :numref:`tab_mdl-score-noise-velocity` 的换算对任何数据都成立。在 $t = 0.4$ 的余弦路径上，对混合 $\tfrac12 \mathcal{N}(-2, 0.25) + \tfrac12 \mathcal{N}(2, 0.25)$
       数值核对 :eqref:`eq_mdl-score-velocity`。在网格点上，把边缘速度算两次：一次作为
       $\dot{\alpha}_t x_0 + \dot{\sigma}_t \epsilon$ 的后验均值（每个成分按其后验概率加权），一次由加噪混合的得分得到。两者应在舍入误差内一致。当混合权重变成
       $0.8$ 与 $0.2$ 时，计算中哪些数字改变，哪些不变？
   :exlabel:`ex_mdl-flow-matching-transport-target-conditioning`

1. **Reflow 保持边缘并可能停滞。**
    1. 对直线路径——其条件分布是点质量——详细证明 reflow 命题的第 (i) 部分。对紧支集的光滑测试函数 $\varphi$，证明
       $\frac{d}{dt}\mathbb{E}\,\varphi(\mathbf{X}_t) = \mathbb{E}\big[\nabla\varphi(\mathbf{X}_t) \cdot \mathbf{u}_t(\mathbf{X}_t)\big]$，
       这就是弱形式的连续性方程。塔性质在哪里用到？Lipschitz 假设又在哪里？
    1. 设 $\pi_k$ 为 $k$ 轮之后的配对。证明
       $\mathbb{E}_{\pi_k}\|\mathbf{x}_1 - \mathbf{x}_0\|^2$ 不增且有下界 $W_2^2$，从而收敛。
    1. 证明若某一轮什么也没改变，即 $\pi_{k+1} = \pi_k$，则对 $\pi_k$ 有 $C = 0$。在一维中指出这个不动点。
    1. 在二维中把每个 $\mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$
       与 $\mathbf{R}\mathbf{x}_0$ 配对，其中 $\mathbf{R}$ 是四分之一转旋转。证明线段
       $\big((1 - t)\mathbf{I} + t\mathbf{R}\big)\mathbf{x}_0$ 从不交叉
       （该矩阵对每个 $t$ 可逆，因为其特征值为
       $(1 - t) \pm \mathrm{i}\, t$），所以 $C = 0$ 且 reflow 什么也不改变，而代价是
       $\mathbb{E}\|\mathbf{R}\mathbf{x}_0 - \mathbf{x}_0\|^2 = 4$，相比之下 $W_2^2 = 0$。对哪些矩阵 $\mathbf{A}$，线性映射
       $\mathbf{x} \mapsto \mathbf{A}\mathbf{x}$ 是某个凸函数的梯度，从而是 $\mathcal{N}(\mathbf{0}, \mathbf{I})$ 与其像之间的最优配对？
   :exlabel:`ex_mdl-flow-matching-transport-reflow-fixed-points`

1. [code] **流匹配模型的随机采样器。** ●
    1. 在直线路径 $\alpha_t = 1 - t$、$\sigma_t = t$ 上，对
       :eqref:`eq_mdl-score-velocity` 求逆，得
       $\nabla \log p_t(\mathbf{x}) = -\big(\mathbf{x} + (1 - t)\, \mathbf{u}_t(\mathbf{x})\big)/t$。
    1. 证明对每个 $g \ge 0$，SDE
       $d\mathbf{X} = \big[\mathbf{u}_t(\mathbf{X}) - \tfrac12 g^2 \nabla \log p_t(\mathbf{X})\big] dt + g\, d\bar{\mathbf{W}}$
       沿时间倒着（用沿时间倒流的布朗运动 $\bar{\mathbf{W}}$）从 $t = 1$ 积分到 $t = 0$，其边缘分布为 $p_t$。代入 $\tau = 1 - t$，在 $\tau$ 下写出 Fokker–Planck 方程，并用 $\nabla \cdot (p \nabla \log p) = \Delta p$。为什么得分项在这里以负号进入？因此一个训练好的速度场定义了一族随机采样器。
    1. 用 Euler–Maruyama 为训练好的两个月亮场实现该采样器，取 $g \in \{0, \tfrac12, 1\}$ 与 $K \in \{8, 32, 128\}$ 步。只在 $t = 1, 1 - 1/K, \ldots, 1/K$ 处求值得分，因为它在 $t = 0$ 奇异，并报告每次运行的平方能量距离。给定质量，哪个 $g$ 需要的步数最少？$K = 8$ 时噪声有帮助吗？
    1. 对 reflow 后的场重复。从其轨迹的直度出发，解释为什么任何一步随机样本都无法匹敌它的一步确定性样本。
   :exlabel:`ex_mdl-flow-matching-transport-stochastic-sampler`

[讨论](https://d2l.discourse.group/t/36869)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §38.7]{.kicker}

流匹配、整流流与最优传输<br>**概率路径 · Conditional Flow Matching · 得分–速度词典 · Reflow · Wasserstein 最优传输**
:::
:::

::: {.slide title="为什么扩散采样器需要这么多步？"}
[Motivation]{.kicker}

::: {.cols .vc}
::: {.col}
- **弯曲的扩散路径：** 概率流 ODE 轨迹继承自 OU / VP-SDE 加噪，随时间弯曲。在本节的混合上，它们长度的 $90\%$ 以上在 $t = 0.5$ 之下走完，求解器需要 20–50 步才能跟随。
- **直线恒速的理想：** 若粒子沿 $\mathbf{x}_t = (1 - t)\mathbf{x}_0 + t\mathbf{x}_1$ 旅行且不交叉（$\dot{\mathbf{x}}_t = \mathbf{x}_1 - \mathbf{x}_0$），**单步**欧拉（$h = 1$）$100\%$ 精确。
- **流匹配范式：** 直接规定 $p_t$，用最小二乘把 $\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t)$ 回归到逐样本速度上。
:::

::: {.col .fig .big}
@fig:ch38-dyn-curved-diffusion-vs-straight
:::
:::
:::

::: {.slide title="时间约定：数据在 t = 0，噪声在 t = 1"}
[Unified Chapter Clock]{.kicker}

为了在完全相同的基础上比较基于得分的扩散（§{sec_mdl-score-matching-diffusion-flow}）与流匹配（§{sec_mdl-flow-matching-transport}），本书始终只用**一个时钟**：数据 $\mathbf{x}_0 \sim p_0$ 在 $t = 0$，标准高斯噪声 $\mathbf{x}_1 = \boldsymbol{\epsilon} \sim p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$ 在 $t = 1$。

![](../img/mdl-dyn-time-conventions.svg)

- **采样从 $t = 1$ 向下积分到 $t = 0$：** 速度 $\mathbf{u}_t(\mathbf{x})$ 指向前向加噪方向（$t: 0 \to 1$），所以生成式欧拉步减去 $\Delta t\,\mathbf{u}_t(\mathbf{x})$。
- **换算流匹配论文：** 把噪声放在 $t = 0$、数据放在 $t = 1$ 的文献，用替换 $t \mapsto 1 - t$、交换 $(\mathbf{x}_0, \mathbf{x}_1)$、并把速度取负 $\mathbf{u} \mapsto -\mathbf{u}$ 得到。
:::

::: {.slide title="概率路径与边缘速度场"}
[Flow Matching Formulation]{.kicker}

速度场 $\mathbf{u}_t: \mathbb{R}^d \to \mathbb{R}^d$ **实现**介于 $p_0$ 与 $p_1$ 之间的概率路径 $(p_t)_{t \in [0, 1]}$，若该对满足连续性方程 $\partial_t p_t + \nabla \cdot (p_t\,\mathbf{u}_t) = 0$。当 $p_0$ 只通过样本已知时，如何构造 $(p_t, \mathbf{u}_t)$？

- **用条件团块拼装 $p_t$：** 设 $\mathbf{z} \sim q$ 是条件变量（干净数据点 $\mathbf{x}_0$，或耦合对 $(\mathbf{x}_0, \mathbf{x}_1)$），取一个可处理的条件密度 $p_t(\mathbf{x} \mid \mathbf{z})$，其速度 $\mathbf{u}_t(\mathbf{x} \mid \mathbf{z})$ 已知且满足 $\partial_t p_t(\mathbf{x} \mid \mathbf{z}) = -\nabla\cdot\big(p_t(\mathbf{x} \mid \mathbf{z})\mathbf{u}_t(\mathbf{x} \mid \mathbf{z})\big)$。
- **命题（边缘速度是后验均值）：** 混合 $p_t(\mathbf{x}) = \int p_t(\mathbf{x} \mid \mathbf{z})q(\mathbf{z})\,d\mathbf{z}$ 满足连续性方程 $\partial_t p_t + \nabla\cdot(p_t\mathbf{u}_t) = 0$，其**边缘速度**为：
  $$\mathbf{u}_t(\mathbf{x}) = \mathbb{E}\!\left[\mathbf{u}_t(\mathbf{x} \mid \mathbf{z}) \,\middle|\, \mathbf{x}_t = \mathbf{x}\right] = \int \mathbf{u}_t(\mathbf{x} \mid \mathbf{z})\,\frac{p_t(\mathbf{x} \mid \mathbf{z})\,q(\mathbf{z})}{p_t(\mathbf{x})}\,d\mathbf{z}$$
- **一行证明：** 在积分号下求导给出 $\partial_t p_t(\mathbf{x}) = -\nabla\cdot\int p_t(\mathbf{x} \mid \mathbf{z})\mathbf{u}_t(\mathbf{x} \mid \mathbf{z})q(\mathbf{z})\,d\mathbf{z} = -\nabla\cdot\big(p_t(\mathbf{x})\mathbf{u}_t(\mathbf{x})\big)$。
:::

::: {.slide title="条件流匹配（CFM）定理"}
[Simulation-Free Training]{.kicker}

::: {.cols .vc}
::: {.col}
由于边缘速度是后验均值 $\mathbf{u}_t(\mathbf{x}) = \mathbb{E}[\mathbf{u}_t(\mathbf{x} \mid \mathbf{z}) \mid \mathbf{x}_t = \mathbf{x}]$，回归引理把边缘目标与条件目标相差一个常数地板 $C$ 地等同起来：

$$\mathcal{L}_{\text{CFM}}(\boldsymbol{\theta}) = \mathbb{E}_{t, \mathbf{z}, \mathbf{x}}\!\left[\left\|\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t) - \mathbf{u}_t(\mathbf{x} \mid \mathbf{z})\right\|^2\right] = \mathcal{L}_{\text{FM}}(\boldsymbol{\theta}) + C$$

- **交叉方差地板 $C$：** $C = \mathbb{E}[\operatorname{Var}(\mathbf{u}_t(\mathbf{x} \mid \mathbf{z}) \mid \mathbf{x}_t)]$ 为零（$C = 0$）当且仅当不同的样本路径从不交叉。
:::

::: {.col .fig}
@fig:ch38-dyn-cfm-marginal-posterior
:::
:::
:::

::: {.slide title="高斯路径上的得分–速度词典"}
[Unifying Diffusion and Flow Matching]{.kicker}

::: {.cols .vc}
::: {.col}
在任何高斯路径 $\mathbf{x}_t = \alpha_t\mathbf{x}_0 + \sigma_t\boldsymbol{\epsilon}$ 上，得分 $\mathbf{s}$、噪声 $\hat{\boldsymbol{\epsilon}}$、干净点 $\hat{\mathbf{x}}_0$ 与速度 $\mathbf{u}_t$ 都是彼此的仿射换算：

$$\mathbf{u}_t(\mathbf{x}) = \frac{\dot{\alpha}_t}{\alpha_t}\,\mathbf{x} - \left(\sigma_t\dot{\sigma}_t - \sigma_t^2\,\frac{\dot{\alpha}_t}{\alpha_t}\right)\nabla\log p_t(\mathbf{x})$$

- **一个后验均值：** 学 $\mathbf{s}_{\boldsymbol{\theta}}$、$\hat{\boldsymbol{\epsilon}} = -\sigma_t\mathbf{s}$、$\hat{\mathbf{x}}_0 = (\mathbf{x} + \sigma_t^2\mathbf{s})/\alpha_t$ 或 $\mathbf{u}_{\boldsymbol{\theta}}$，训练的都是同一个底层条件期望。
:::

::: {.col .fig}
@fig:ch38-dyn-score-velocity-dictionary
:::
:::
:::

::: {.slide title="闭式演算：位于 ±2 的两个数据点"}
[Analytic Flow Matching]{.kicker}

取两个数据点 $x_0 \in \{-a, +a\}$（$a = 2$，各以概率 $\frac{1}{2}$）与噪声 $\epsilon \sim \mathcal{N}(0, 1)$ **独立**配对，沿直线路径 $x_t = (1 - t)x_0 + t\epsilon$（$\dot{x}_t = \epsilon - x_0 = \frac{x_t - x_0}{t}$）：

::: {.cols .vc}
::: {.col}
- **精确边缘速度：** 由贝叶斯法则，$\mathbb{E}[x_0 \mid x_t = x] = a\tanh\!\big(\frac{(1-t)ax}{t^2}\big)$，于是：
  $$u_t(x) = \frac{x - a\tanh\!\big(\frac{(1-t)ax}{t^2}\big)}{t}$$
- **迟来的模态决定（$t^* = 2\sqrt{2} - 2 \approx 0.83$）：** 原点处的斜率为 $\partial_x u_t(0) = \frac{1}{t}\big(1 - \frac{(1-t)a^2}{t^2}\big)$。从 $t = 1$ 降到 $t^* = 0.83$，$\partial_x u_t(0) > 0$ 把粒子拉向 $x = 0$；只有在 $t^* = 0.83$ 之下原点才把粒子排斥向 $\pm 2$。
:::

::: {.col .fig}
![](../img/mdl-dyn-two-point-flow.svg)
:::
:::
:::

::: {.slide title="为什么独立配对的一步欧拉坍缩到 0"}
[The 1-Step Collapse]{.kicker}

在 $t = 1$，噪声样本 $\mathbf{x}_1 = \boldsymbol{\epsilon}$ 不携带关于其独立抽取的数据搭档 $\mathbf{x}_0$ 的任何信息，所以 $\mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_1 = \mathbf{x}] = \mathbb{E}[\mathbf{x}_0]$ 且 $\mathbf{u}_1(\mathbf{x}) = \mathbf{x} - \mathbb{E}[\mathbf{x}_0]$。从 $t = 1$ 到 $t = 0$ 的一步长度为 $1$ 的欧拉因此把**每个**样本都映射到数据均值 $\mathbf{x} - \mathbf{u}_1(\mathbf{x}) = \mathbb{E}[\mathbf{x}_0] = \mathbf{0}$：

@!mdl-flow-matching-transport-example-two-points-in-one-dimension
:::

::: {.slide title="整流流：会交叉的直线段"}
[Why the Marginal Flow Bends]{.kicker}

**整流流**把 $\mathbf{x}_0 \sim p_0$ 与 $\boldsymbol{\epsilon} \sim p_1$ 沿恒速直线段 $\mathbf{x}_t = (1-t)\mathbf{x}_0 + t\boldsymbol{\epsilon}$ 配对，并用最小二乘对常量差 $\boldsymbol{\epsilon} - \mathbf{x}_0$ 训练 $\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)$：

$$\mathcal{L}_{\text{RF}}(\boldsymbol{\theta}) = \mathbb{E}_{t,\, \mathbf{x}_0,\, \boldsymbol{\epsilon}}\!\left[\left\|\mathbf{u}_{\boldsymbol{\theta}}\big((1 - t)\mathbf{x}_0 + t\boldsymbol{\epsilon},\; t\big) - (\boldsymbol{\epsilon} - \mathbf{x}_0)\right\|^2\right]$$

::: {.cols .vc}
::: {.col}
- **交叉线段 vs. 不交叉的 ODE 流：** 当两条直线段 $(\mathbf{x}_0, \boldsymbol{\epsilon})$ 与 $(\mathbf{x}_0', \boldsymbol{\epsilon}')$ 在 $(\mathbf{x}, t)$ 交叉时，它们要求两个不同的速度。
- **平均造成弯曲：** 边缘场 $\mathbf{u}_t(\mathbf{x})$ 对交叉的速度取平均。因为 Lipschitz ODE 过每个点只有一条轨迹，积分出的路径不能交叉——它们**彼此弯开**并交换端点。
:::

::: {.col .fig}
![](../img/mdl-dyn-fm-paths.svg)
:::
:::
:::

::: {.slide title="两个月亮基准与平方能量距离"}
[Evaluating 2D Sample Quality]{.kicker}

为了在 $\mathbb{R}^2$ 中为流匹配做基准，我们把来自两个月亮分布的 $8{,}192$ 个训练点标准化，并用**平方能量距离**度量与 $2{,}048$ 个留出点的分布距离：

$$\mathcal{E}^2(P, Q) = 2\,\mathbb{E}\|X - Y\| - \mathbb{E}\|X - X'\| - \mathbb{E}\|Y - Y'\| \ge 0 \qquad (\mathcal{E}^2 = 0 \iff P = Q)$$

@!score-matching-diffusion-flow-two-moons

- **度量校准：** 来自真实数据分布的两次独立的 $2{,}048$ 大小样本之间的分数在零附近几个千分之内，而把所有样本坍缩到数据均值 $\mathbf{0}$（精确独立场的一步欧拉所做的）得分为 $\approx 0.9$。
:::

::: {.slide title="训练之前预测 CFM 损失地板"}
[The Crossing Variance Floor]{.kicker}

在训练任何神经网络之前，我们可以对 $8{,}192$ 个训练点平均 $\mathbf{x}_0$ 的后验方差，精确算出每坐标不可约的 CFM 损失地板 $C = \frac{1}{2}\mathbb{E}_{t, \mathbf{x}_t}\big[\operatorname{Var}(\boldsymbol{\epsilon} - \mathbf{x}_0 \mid \mathbf{x}_t)\big]$：

@!mdl-flow-matching-transport-example-two-moons-2

- **总目标方差近 70% 是地板：** 由于独立的直线段在两个月亮与 $\mathcal{N}(\mathbf{0}, \mathbf{I})$ 之间大量交叉，总目标二阶矩 $2.00$（每坐标）中有 $C \approx 1.37$ 是不可约的交叉分歧。
:::

::: {.slide title="在独立配对上训练整流流"}
[Reaching the Crossing Plateau]{.kicker}

训练一个 2 隐层 `tanh` MLP（每层 256 单元），用 Adam 与余弦学习率衰减，在 $10{,}000$ 个大小为 $2{,}048$ 的独立 $(\mathbf{x}_0, \boldsymbol{\epsilon})$ 配对小批量上进行：

@!mdl-flow-matching-transport-example-two-moons-1

- **为什么损失 $1.4$ 是好拟合：** 由 CFM 定理，$\mathcal{L}_{\text{CFM}}(\boldsymbol{\theta}) = \mathcal{L}_{\text{FM}}(\boldsymbol{\theta}) + C$。网络的终态损失 $\approx 1.40$ 只比总体地板 $C \approx 1.37$ 高百分之几，即 $\mathcal{L}_{\text{FM}}(\boldsymbol{\theta}) \approx 0.03$（每坐标）。
:::

::: {.slide title="两个月亮上的采样质量 vs. 欧拉步数"}
[Discretization vs. Field Error]{.kicker}

把训练好的速度场 $\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t)$ 从 $t = 1$ 反向积分到 $t = 0$，在 $2{,}048$ 个噪声点上取 $K \in \{1, 2, 4, 8, 16, 32, 64\}$ 步欧拉：

@!score-matching-diffusion-flow-steps-quality

- **一步坍缩（$K = 1$，$\mathcal{E}^2 \approx 0.7$）：** 复现朝数据均值 $\mathbf{0}$ 的理论坍缩。
- **弯曲惩罚（$K = 16\text{–}32$，$\mathcal{E}^2 \le 0.01$）：** 跟随独立配对诱导的弯曲轨迹，每个样本需要 16–32 次网络求值。
:::

::: {.slide title="两个月亮上 1、2、8、32 步欧拉的可视化"}
[Solver Error vs. Network Error]{.kicker}

画出不同步数下的生成点云，把求解器的离散化误差与网络的近似误差分开：

@!score-matching-diffusion-flow-cfm-panels

::: {.d2l-note}
把步数从 $K = 1$ 增到 $K = 8$，均值处的一团云展开成两个月牙，$K = 32$ 清掉了散布其间的大部分点（消除欧拉截断误差）。$K = 32$ 时略显厚重的月牙和残留的几个散点不会随步数增多而消失：它们来自高出地板 $C$ 的约 $0.03$ 的回归损失。
:::
:::

::: {.slide title="Reflow：用模型重新配对来拉直流"}
[Rectified Flow Re-Pairing]{.kicker}

::: {.cols .vc}
::: {.col}
**Reflow** 把训练好的 ODE 从噪声 $\mathbf{Z}_1 = \mathbf{X}_1 \sim p_1$ 积分到 $t = 0$，得到确定性配对 $(\mathbf{Z}_0, \mathbf{Z}_1)$，并在这条直弦上重新训练：

$$\mathbb{E}\!\left[\|\mathbf{Z}_1 - \mathbf{Z}_0\|^2\right] \le \mathbb{E}\!\left[\|\mathbf{X}_1 - \mathbf{X}_0\|^2\right] - C$$

- **边缘保持与代价下降：** 对时间和后验 $\mathbb{E}[\mathbf{X}_1 - \mathbf{X}_0 \mid \mathbf{X}_t]$ 应用 Jensen 不等式，保证凸传输代价更低并消除线段交叉（$C \to 0$）。
:::

::: {.col .fig}
@fig:ch38-dyn-reflow-jensen-straightening
:::
:::
:::

::: {.slide title="一轮 Reflow 把损失从 1.4 降到 0.001 以下"}
[Eliminating Segment Crossings]{.kicker}

把第一个网络积分 $32$ 步欧拉生成 $8{,}192$ 个耦合对 $(\hat{\mathbf{x}}_0(\boldsymbol{\epsilon}), \boldsymbol{\epsilon})$，并在这重新配对的端点上重新训练完全相同的架构：

@!mdl-score-matching-diffusion-flow-one-reflow-round-measured

- **交叉地板消失：** 由于确定性 ODE 流的轨迹从不交叉，连接 $\boldsymbol{\epsilon}$ 与 $\hat{\mathbf{x}}_0(\boldsymbol{\epsilon})$ 的直弦在时空中几乎从不交叉，把训练损失地板从 $1.37$ 压到 $0.001$ 以下。
:::

::: {.slide title="一轮 Reflow 后，1 步追平 32 步"}
[Reflow Measured on Two Moons]{.kicker}

在 $K \in \{1, 2, 32\}$ 步欧拉与配对位移代价上比较原网络与 reflow 后的网络：

@!mdl-flow-matching-transport-reflow-1

- **测试时 32 倍加速：** reflow 后网络的**单步欧拉**达到与原模型 $32$ 步相同的平方能量距离（$\le 0.002$，即度量的分辨率），而均方配对长度下降约 $13\times$（$\approx 4.0 \to \approx 0.3$，远低于理论界 $4.00 - 2.75 = 1.25$）。
:::

::: {.slide title="用弦偏差度量轨迹直度"}
[Geometric Straightening]{.kicker}

$32$ 步 ODE 轨迹偏离连接噪声起点 $\mathbf{Z}_1$ 与生成数据终点 $\mathbf{Z}_0$ 的直线段（弦）有多远？

@!mdl-flow-matching-transport-reflow-2

- **轨迹直了约 50 倍：** 原轨迹先朝原点 $\mathbf{0}$ 内弯再转向月亮（平均弦偏差 $0.25$），而 reflow 后的轨迹沿近乎直线的路径旅行（平均弦偏差 $\approx 0.005$）。
:::

::: {.slide title="最优传输、Wasserstein 距离与旋转"}
[Static vs. Dynamic Couplings]{.kicker}

**耦合** $\pi \in \Pi(p_0, p_1)$ 是以 $p_0$ 与 $p_1$ 为边缘的联合分布，平方 **2-Wasserstein 距离**是所有耦合上最小的均方位移：

$$W_2^2(p_0, p_1) = \min_{\pi \in \Pi(p_0, p_1)} \mathbb{E}_{(\mathbf{x}_0, \mathbf{x}_1) \sim \pi}\!\left[\|\mathbf{x}_1 - \mathbf{x}_0\|^2\right]$$

![](../img/mdl-dyn-couplings-energy.svg)

- **一维单调排序 vs. 二维四分之一转旋转木马：** 在一维，不交叉的保序性就足以保证最优性（对 $m=0, s=2$，$W_2^2(\mathcal{N}(0, 1), \mathcal{N}(m, s^2)) = m^2 + (s - 1)^2 = 1$，而独立配对为 $5$）。
- **为什么在 $\mathbb{R}^d$（$d \ge 2$）中不交叉还不够：** 把 $\mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ 与其 $90^\circ$ 旋转 $\mathbf{R}\mathbf{x}_0$ 配对，产生**从不交叉**的直线段 $((1-t)\mathbf{I} + t\mathbf{R})\mathbf{x}_0$（$C = 0$，是 Reflow 的不动点），却代价为 $\mathbb{E}\|\mathbf{R}\mathbf{x}_0 - \mathbf{x}_0\|^2 = 4$，而 $W_2^2 = 0$。按 **Brenier 定理**，最优映射必须是凸函数 $\nabla\psi$ 的梯度（Jacobian 对称），而 $\mathbf{R} \ne \mathbf{R}^\top$ 有旋度。
:::

::: {.slide title="定理：动态最优传输（Benamou–Brenier）"}
[Kinetic Energy Lower Bound]{.kicker}

静态 Wasserstein 距离 $W_2^2(p_0, p_1)$ 与流匹配学得的连续速度场 $\mathbf{u}_t(\mathbf{x})$ 有何关系？

::: {.d2l-note .rule}
**定理（Benamou–Brenier, 2000）：** 在所有从 $p_0$ 到 $p_1$、求解连续性方程 $\partial_t p_t + \nabla\cdot(p_t\mathbf{u}_t) = 0$ 的容许对 $(p_t, \mathbf{u}_t)$ 中，最小**动能**等于 $W_2^2(p_0, p_1)$：
$$W_2^2(p_0, p_1) = \min_{(p_t, \mathbf{u}_t)} \int_0^1 \int_{\mathbb{R}^d} \|\mathbf{u}_t(\mathbf{x})\|^2\,p_t(\mathbf{x})\,d\mathbf{x}\,dt$$
且由把最优 Brenier 耦合 $\pi^\star$ 的每对 $(\mathbf{x}_0, \mathbf{x}_1)$ 沿直线恒速搬运达到（$C = 0$，$1$ 步欧拉精确）。
:::

@!mdl-flow-matching-transport-couplings-and-the-wasserstein-distance
:::

::: {.slide title="等预算下求解器阶数 vs. 时间网格位置"}
[Euler vs. Heun on PF-ODE]{.kicker}

当从弯曲的概率流 ODE 采样、预算只有 $10$ 到 $80$ 次函数求值（NFE）时，二阶 **Heun**（每步 $2$ NFE）是否总是胜过一阶 **Euler**（每步 $1$ NFE）？

::: {.cols .vc}
::: {.col}
@!score-matching-diffusion-flow-euler-vs-heun[out=1]

- **网格敏感性：** 在**均匀网格**上，Euler 在 10 与 20 NFE 时胜过 Heun。在向数据端 $t = 0$ 挤密的**平方网格** $t_k = (1 - k/K)^2$ 上，Heun 在每个预算下都赢，并把 10-NFE 误差降到约 $0.034$。
:::

::: {.col .fig}
@!score-matching-diffusion-flow-euler-vs-heun[out=2]
:::
:::
:::

::: {.slide title="为什么 Euler 在均匀网格上领先：误差抵消" layout="tall-output"}
[Diagnosing Step Errors]{.kicker}

把终端误差分解为携带到 $t = 0$ 的带符号步贡献 $c_k$，显示网格位置与求解器阶数如何相互作用：

::: {.cols .vc}
::: {.col}
@!mdl-flow-matching-transport-solver-order-at-equal-cost-1
:::

::: {.col}
- **大部分运动来得晚：** 路径在 $t = 0.5$ 之下走完长度的 $>90\%$；在 $t = 1$ 附近分布几乎是 $\mathcal{N}(0, 1)$，所以均匀步把一半 NFE 预算花在 $t = 0.5$ 之上，只覆盖 $<10\%$ 的行程。
- **偶然的符号抵消：** Euler 的绝对步误差 $\sum_k |c_k|$ 在两个网格上都是 Heun 的约 $2\times$ 或更多，但在均匀网格上异号抵消掉 $88\%$（幸存份额 $0.12$）。把步子向 $t = 0$ 挤密后，Heun 的 $O(h^2)$ 精度得以主导。
:::
:::
:::

::: {.slide title="概念自测：流匹配、Reflow 与传输"}
[Concept Check]{.kicker}

测试你对条件流匹配、Reflow 与最优传输的理解：

1. **独立配对下的一步欧拉：** 对 $\mathbb{R}^d$ 中均值为 $\boldsymbol{\mu} = (3, -1)$ 的数据集，与 $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ 独立配对、沿 $\mathbf{x}_t = (1-t)\mathbf{x}_0 + t\boldsymbol{\epsilon}$，用精确边缘速度 $\mathbf{u}_1(\mathbf{x})$ 从 $t = 1$ 到 $t = 0$ 的一步欧拉把每个噪声点送到哪里？
2. **一维 Reflow 最优性：** 对一维数据 $p_0$ 与高斯噪声 $p_1$，为什么**一轮**精确 Reflow 总能达到精确的 $W_2$-最优传输耦合、损失地板 $C = 0$？
3. **Reflow 在二维的不动点：** 给出一个 $p_0 = \mathcal{N}(\mathbf{0}, \mathbf{I})$ 与 $p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$ 之间的二维耦合的例子：其直线段从不交叉（$C = 0$，所以 Reflow 不改变它），但其传输代价严格大于 $W_2^2(p_0, p_1) = 0$。
:::

::: {.slide title="概念自测：流匹配、Reflow 与传输（续）"}
[Concept Check]{.kicker}

::: {.d2l-note}
**解答：**

1. 在 $t = 1$，$\mathbf{u}_1(\mathbf{x}) = \mathbb{E}[\boldsymbol{\epsilon} - \mathbf{x}_0 \mid \boldsymbol{\epsilon} = \mathbf{x}] = \mathbf{x} - \mathbb{E}[\mathbf{x}_0] = \mathbf{x} - \boldsymbol{\mu}$。一步欧拉 $\mathbf{x} - 1 \cdot \mathbf{u}_1(\mathbf{x}) = \boldsymbol{\mu} = (3, -1)$ 把每个点坍缩到数据均值上。
2. 在一维，Lipschitz ODE 的轨迹不能交叉，所以流映射 $\Phi_{1 \to 0}$ 严格递增（单调）。一维中唯一的单调映射是分位数排序耦合，它是凸函数的梯度，并最小化每个凸传输代价（$W_2^2$）。
3. $90^\circ$ 旋转配对 $\mathbf{x}_1 = \mathbf{R}\mathbf{x}_0$，其中 $\mathbf{R} = \left(\begin{smallmatrix}0 & -1 \\ 1 & 0\end{smallmatrix}\right)$：矩阵 $(1-t)\mathbf{I} + t\mathbf{R}$ 对所有 $t \in [0, 1]$ 可逆（特征值 $(1-t) \pm \mathrm{i}t \ne 0$），所以线段从不交叉（$C = 0$），然而 $\mathbb{E}\|\mathbf{R}\mathbf{x}_0 - \mathbf{x}_0\|^2 = 4 > W_2^2 = 0$。
:::
:::

::: {.slide title="小结：流匹配、Reflow 与最优传输"}
[Key Takeaways]{.kicker}

| 概念 / 定理 | 数学形式 | 在生成建模中的作用 |
| :--- | :--- | :--- |
| **边缘速度** | $\mathbf{u}_t(\mathbf{x}) = \mathbb{E}\big[\mathbf{u}_t(\mathbf{x} \mid \mathbf{z}) \mid \mathbf{x}_t = \mathbf{x}\big]$ | 逐样本速度的后验均值满足 $\partial_t p_t + \nabla\cdot(p_t\mathbf{u}_t) = 0$ |
| **CFM 定理** | $\mathcal{L}_{\text{CFM}}(\boldsymbol{\theta}) = \mathcal{L}_{\text{FM}}(\boldsymbol{\theta}) + C$ | 免模拟的最小二乘训练 $\mathbf{u}_{\boldsymbol{\theta}}$；地板 $C$ 度量路径交叉 |
| **得分–速度恒等式** | $\mathbf{u}_t(\mathbf{x}) = \frac{\dot{\alpha}_t}{\alpha_t}\mathbf{x} - (\sigma_t\dot{\sigma}_t - \sigma_t^2\frac{\dot{\alpha}_t}{\alpha_t})\nabla\log p_t$ | 无需重训即可把任何扩散的噪声/得分预测器换成流速度 |
| **整流流与 Reflow** | $\mathbf{x}_t = (1-t)\mathbf{x}_0 + t\boldsymbol{\epsilon}$，重配 $(\mathbf{Z}_0, \mathbf{Z}_1)$ | 消除交叉（$C \to 0$），降低代价 $\mathbb{E}\,c(\mathbf{Z}_1 - \mathbf{Z}_0)$，实现一步欧拉生成 |
| **Benamou–Brenier 定理** | $W_2^2(p_0, p_1) = \min_{(p_t, \mathbf{u}_t)} \int_0^1 \mathbb{E}_{p_t}\|\mathbf{u}_t\|^2\,dt$ | 最小动能等于 $W_2^2$，由直线恒速的 Brenier 映射达到 |
:::
