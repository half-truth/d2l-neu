# 得分匹配与扩散模型
:label:`sec_mdl-score-matching-diffusion-flow`

我们已经知道如何把高斯噪声变成数据：积分逆时 SDE 或概率流 ODE。但二者都要求一件事作为回报，即在它们到达的每一点处给出加噪数据的得分 $\nabla\log p_t$。对于上一节的两个众数的混合分布，一个公式就把它给了出来。图像只有样本而没有公式。这里的样本是来自该混合分布的 4,096 次抽取，扮演一个图像训练集的角色。我们必须学习一个连在哪怕一个点上都无法求值的场。

用最大似然拟合密度再对其求导并无帮助，因为一个灵活的密度——网络输出的指数——需要一个归一化常数，即对全空间的积分。Aapo Hyvärinen 在 2005 年观察到得分并不需要归一化因子，而且一次分部积分就能把未知的数据得分从目标中消去 :cite:`Hyvarinen.2005`。Pascal Vincent 注意到了更简单的事情 :cite:`Vincent.2011`。加噪数据的得分是——对可能生成这个带噪点的那些干净点取平均——指向干净点的方向。这个方向对每一个训练对都是已知的，所以普通最小二乘就能仅凭样本学出得分。

扩散模型正是这样训练的：它们的标准损失"预测你加进去的噪声"就是这个回归在特定加权下的形式。它们最著名的两个采样器 DDPM 和 DDIM 同样没有引入新方程：每个都只是对我们已有方程之一的离散化。一个一维高斯分布让每个论断都变成一个数字，我们可以在混合分布检验它之前先手工验证。

本节不训练任何网络。我们在一个噪声水平上用最小二乘学习得分，所用模型小到可以精确求解。然后我们在混合分布的精确得分上分析这些采样器，使我们测得的每一个误差都属于采样器本身：先在单个噪声水平上（结果证明这并不够），再同时在所有水平上。仅有一次，在接近结尾处，采样器在每一个水平上都用最小二乘拟合的得分运行。网络及其误差是 :numref:`chap_diffusion` 的事务，它建立在本节的三个结果之上：Vincent 定理、DDPM 与 :numref:`sec_mdl-sdes` 的方差保持 SDE 的同一性，以及 DDIM 与欧拉法的同一性。Hyvärinen 恒等式的证明与关于引导的小节可在初读时跳过。

```{.python .input #score-matching-diffusion-flow-imports}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #score-matching-diffusion-flow-imports}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #score-matching-diffusion-flow-imports}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #score-matching-diffusion-flow-imports}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 学习得分
:label:`sec_mdl-score-matching`

我们想要一个向量场 $\mathbf{s}_{\boldsymbol{\theta}}$，实践中是一个有 $d$ 个输入和 $d$ 个输出的网络，它近似数据的得分，而我们手里只有样本。第一个任务是找到一个目标函数，它把模型与真实场相比较，并且可以仅凭样本求值。

### 无归一化因子的目标

神经网络通过能量最灵活地定义一个密度：*基于能量的模型*（*energy-based model*）是
$p_{\boldsymbol{\theta}}(\mathbf{x}) = e^{-E_{\boldsymbol{\theta}}(\mathbf{x})}/Z_{\boldsymbol{\theta}}$，
其中 $E_{\boldsymbol{\theta}}$ 是网络，而归一化因子为
$Z_{\boldsymbol{\theta}} = \int e^{-E_{\boldsymbol{\theta}}(\mathbf{x})}\, d\mathbf{x}$
:cite:`LeCun.Chopra.Hadsell.ea.2006`。最大似然需要
$\nabla_{\boldsymbol{\theta}} \log Z_{\boldsymbol{\theta}}$，一个随
$\boldsymbol{\theta}$ 的每次更新而变化的 $d$ 维积分。而 $\mathbf{x}$ 中的得分则看不到它：
$Z_{\boldsymbol{\theta}}$ 在 $\mathbf{x}$ 中是常数，所以
$\nabla_{\mathbf{x}} \log p_{\boldsymbol{\theta}} = -\nabla_{\mathbf{x}} E_{\boldsymbol{\theta}}$。

于是我们比较的是场而不是密度。设 $\nabla\log p$ 为数据的得分，**显式得分匹配**（explicit score matching）目标就是两个场之间的均方距离，按数据所在之处加权：

$$
J_{\mathrm{ESM}}(\boldsymbol{\theta})
= \tfrac{1}{2}\, \mathbb{E}_{\mathbf{x} \sim p}
\left[\, \left\| \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) - \nabla \log p(\mathbf{x}) \right\|^2 \right].
$$
:eqlabel:`eq_mdl-esm-objective`

它恰好为零，当且仅当模型场在数据有质量的每一点都等于数据得分。当 $\mathbf{s}_{\boldsymbol{\theta}}$ 是某个密度 $q$ 的得分时，这就是
:numref:`sec_mdl-fisher-divergence` 的 Fisher 散度，那里还讨论了这种散度能看到什么、看不到什么。这里 $\mathbf{s}_{\boldsymbol{\theta}}$ 可以是任意向量场，因为有 $d$ 个输出的网络不必是任何东西的梯度。这个目标已经消掉了归一化因子，但它仍然含有 $\nabla \log p$，也就是我们不知道的那一个场。Hyvärinen 的分部积分把它消掉。

**命题（Hyvärinen 恒等式）。** *设 $p$ 为光滑正密度，$\mathbf{s}_{\boldsymbol{\theta}}$ 为光滑向量场，且当 $\|\mathbf{x}\| \to \infty$ 时 $p(\mathbf{x})\, \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) \to \mathbf{0}$，下面所有期望均有限。那么*

$$
J_{\mathrm{ESM}}(\boldsymbol{\theta})
= \mathbb{E}_{\mathbf{x} \sim p}
\left[\, \tfrac{1}{2} \| \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) \|^2
+ \nabla \cdot \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) \right] + C,
$$
:eqlabel:`eq_mdl-hyvarinen`

*其中 $\nabla \cdot \mathbf{s}_{\boldsymbol{\theta}} = \sum_i \partial s_i / \partial x_i$
是散度，而 $C = \tfrac12\mathbb{E}_p\|\nabla\log p\|^2$ 不依赖于 $\boldsymbol{\theta}$。*

**证明。** 把 :eqref:`eq_mdl-esm-objective` 中的平方展开。项
$\tfrac12 \mathbb{E}\|\nabla \log p\|^2$ 是常数 $C$，项
$\tfrac12 \mathbb{E}\|\mathbf{s}_{\boldsymbol{\theta}}\|^2$ 原样出现在
:eqref:`eq_mdl-hyvarinen` 中，剩下的是变换交叉项。在一维情形，

$$
-\mathbb{E}_{x \sim p}\left[ s_{\boldsymbol{\theta}}(x)\, (\log p)'(x) \right]
= -\int s_{\boldsymbol{\theta}}(x)\, \frac{p'(x)}{p(x)}\, p(x)\, dx
= -\int s_{\boldsymbol{\theta}}(x)\, p'(x)\, dx,
$$

再用边界项
$\left[ s_{\boldsymbol{\theta}} \, p \right]_{-\infty}^{\infty} = 0$
分部积分，留下
$+\int s_{\boldsymbol{\theta}}'(x)\, p(x)\, dx = \mathbb{E}_p[s_{\boldsymbol{\theta}}']$。
这正是 :numref:`sec_mdl-stein-discrepancy` 的 Stein 恒等式
$\mathbb{E}_p[s_{\boldsymbol{\theta}}' + s_{\boldsymbol{\theta}}\, (\log p)'] = 0$：
导数从已知的密度上移到了模型上。在 $d$ 维情形，对每个坐标 $i$ 施行同样的步骤，把
$s_{\boldsymbol{\theta}}$ 换成 $s_i$，把 $p'$ 换成 $\partial_i p$，先对 $x_i$ 积分；
在所述可积性条件下 Fubini 定理允许这样做。对 $i$ 求和后，交叉项变为
$\mathbb{E}_p[\sum_i \partial_i s_i] = \mathbb{E}_p[\nabla \cdot \mathbf{s}_{\boldsymbol{\theta}}]$。
$\blacksquare$

:eqref:`eq_mdl-hyvarinen` 右边的每一项都是 $p$ 下某个可以对给定模型求值的东西的期望，所以样本平均就能估计它，既不需要 $Z_{\boldsymbol{\theta}}$，也不需要 $\nabla \log p$。右边被称为**隐式得分匹配**（implicit score matching）。

高斯分布表明这个恒等式确实有效。设数据为
$x \sim \mathcal{N}(0, v)$，其得分为 $-x/v$，取单参数模型
$s_w(x) = -x/w$。那么
$\tfrac12 s_w^2 + s_w' = x^2/(2w^2) - 1/w$，所以隐式目标为
$J(w) = v/(2w^2) - 1/w$。它的导数 $-v/w^3 + 1/w^2$ 在 $w = v$ 处为零：
目标从未见过数据得分，却仍然返回了方差。常数项也吻合。在极小点 $J(v) = -1/(2v)$，而
$C = \tfrac12\mathbb{E}[x^2/v^2] = 1/(2v)$，所以在那里显式目标为
$J(v) + C = 0$，正如模型匹配数据时它必须的那样。

实践中期望是样本平均。让我们把 $J$ 中的 $v$ 换成来自 $\mathcal{N}(0, 2)$ 的 10,000 次抽取上 $x^2$ 的均值，并在一组 $w$ 的网格上求极小。此时的极小值点就是那个样本均值，其标准误差为 $v\sqrt{2/10^4} \approx 0.03$，所以我们应当看到 $2$ 上下浮动百分之几。

```{.python .input #mdl-score-matching-diffusion-flow-a-normalizer-free-objective}
rng = np.random.default_rng()
v = 2.0
x = rng.normal(0.0, np.sqrt(v), 10000)        # data x ~ N(0, v)
w = np.linspace(0.5, 4.0, 701)                # model s_w(x) = -x / w
J_ism = (x**2).mean() / (2 * w**2) - 1 / w    # E[s_w^2 / 2 + s_w']
print(f'implicit score matching picks w = {w[J_ism.argmin()]:.2f}  (v = {v})')
```

果然如此。:eqref:`eq_mdl-hyvarinen` 的两项相互抗衡，高斯的情形说明了它们如何抗衡。散度项 $-1/w$ 奖励在样本处指向内部的场，即在数据所在之处的一个汇，而且汇越陡奖励越多。平方范数 $x^2/(2w^2)$ 阻止这个场无界增长。平衡点就落在真实方差处。

隐式得分匹配有两个局限。证明需要边界项消失。对于有界区间上的数据它不消失，此时隐式目标会选错场。第二个局限是代价。散度是雅可比矩阵的迹，
$\nabla \cdot \mathbf{s}_{\boldsymbol{\theta}} = \operatorname{tr}\, (\partial \mathbf{s}_{\boldsymbol{\theta}} / \partial \mathbf{x})$。
精确计算它需要对雅可比矩阵的每一行做一次反向模式传播，共 $d$ 次，而对图像 $d$ 在百万量级。Hutchinson 估计量
（:numref:`sec_mdl-continuous-normalizing-flows`）把迹换成每个随机方向上一次向量-雅可比积，但它增加了方差。去噪得分匹配则完全避开这个迹。

### 去噪得分匹配
:label:`sec_mdl-denoising-score-matching`

我们想要一个不含迹的目标，而且想要得分在采样器将需要它的地方——包括靠近但不落在数据上的那些点——都成立。匹配*加噪*数据的得分同时满足这两个要求。用尺度为 $\sigma$ 的高斯噪声扰动每个样本：

$$
\begin{aligned}
\tilde{\mathbf{x}} &= \mathbf{x} + \sigma \boldsymbol{\epsilon}, \qquad
\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}), \\
p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}) &= \mathcal{N}(\tilde{\mathbf{x}};\, \mathbf{x},\, \sigma^2 \mathbf{I}).
\end{aligned}
$$

加噪后的边缘分布
$p_\sigma(\tilde{\mathbf{x}}) = \int p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})\, p(\mathbf{x})\, d\mathbf{x}$
是被高斯模糊过的数据密度，且当 $\sigma$ 缩小时趋于 $p$。它的得分和数据得分一样未知。然而*条件*分布的得分可以从高斯密度的对数直接得出：

$$
\nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})
= \frac{\mathbf{x} - \tilde{\mathbf{x}}}{\sigma^2}
= -\frac{\boldsymbol{\epsilon}}{\sigma}.
$$
:eqlabel:`eq_mdl-dsm-target`

这个向量从带噪观测指向产生它的干净样本，而对我们生成的每一对这个方向都已知。**去噪得分匹配**（denoising score matching，DSM）把它作为回归目标：

$$
\begin{aligned}
J_{\mathrm{DSM}}(\boldsymbol{\theta})
&= \tfrac12\,\mathbb{E}_{\mathbf{x} \sim p,\ \tilde{\mathbf{x}} \sim p_\sigma(\cdot \mid \mathbf{x})} \\
&\quad \left[\, \left\| \mathbf{s}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}})
- \nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}) \right\|^2 \right].
\end{aligned}
$$
:eqlabel:`eq_mdl-dsm-loss`

这个损失要求网络仅凭带噪点预测指向它看不见的那个干净点的方向。目标依赖于干净点，而我们想要的得分只依赖于带噪点。最小二乘把二者联系起来，因为它拟合的是目标的条件均值。下面的引理陈述这一事实。它是初等的，而本节和下一节都建立在它之上；下一节把它应用于一个速度。

**引理（回归到条件均值）。** *设 $(X, Y)$ 联合分布且 $\mathbb{E}\|Y\|^2 < \infty$，令
$\mathbf{m}(X) = \mathbb{E}[Y \mid X]$。那么对每一个满足
$\mathbb{E}\|\mathbf{v}(X)\|^2 < \infty$ 的可测 $\mathbf{v}$，*

$$
\mathbb{E} \left\| \mathbf{v}(X) - Y \right\|^2
= \mathbb{E} \left\| \mathbf{v}(X) - \mathbf{m}(X) \right\|^2
+ \mathbb{E} \left\| Y - \mathbf{m}(X) \right\|^2.
$$
:eqlabel:`eq_mdl-regression-lemma`

*第二项不含 $\mathbf{v}$：以带噪目标 $Y$ 为对象的最小二乘损失，与以条件均值 $\mathbf{m}(X)$ 为对象的最小二乘损失，相差一个可加常数，是同一个极小化问题。*

**证明。** 插入 $\pm\mathbf{m}(X)$ 并展开。交叉项是
$2\, \mathbb{E}\left[ (\mathbf{v}(X) - \mathbf{m}(X))^\top (\mathbf{m}(X) - Y) \right]$。
由塔规则 $\mathbb{E}[Z] = \mathbb{E}[\mathbb{E}[Z \mid X]]$
（:numref:`sec_mdl-joint-distributions`）可以固定 $X$ 先对 $Y$ 取平均，而
$\mathbb{E}[\mathbf{m}(X) - Y \mid X] = \mathbf{0}$ 使交叉项为零。$\blacksquare$

**命题（Vincent 定理）。** *设加噪核
$p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})$ 对
$\tilde{\mathbf{x}}$ 可微，梯度与对 $\mathbf{x}$ 的积分可交换（对高斯核两者都成立），且 DSM 目标与
$\mathbf{s}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}})$ 有有限二阶矩。那么*

$$
J_{\mathrm{DSM}}(\boldsymbol{\theta})
= \tfrac12\,\mathbb{E}_{\tilde{\mathbf{x}} \sim p_\sigma}
\left[\, \left\| \mathbf{s}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}}) - \nabla \log p_\sigma(\tilde{\mathbf{x}}) \right\|^2 \right] + C,
$$

*其中 $C$ 与 $\boldsymbol{\theta}$ 无关。右边就是 $p_\sigma$ 的显式目标
:eqref:`eq_mdl-esm-objective`，所以对加噪数据的去噪得分匹配与显式得分匹配有相同的极小值点和相同的梯度。*

**证明。** 取 $X = \tilde{\mathbf{x}}$ 与
$Y = \nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})$ 应用引理。
剩下的是确定 $Y$ 的条件均值，而这一确认正是定理的内容：*边缘得分是条件得分的后验均值*。用贝叶斯法则写出后验 $p(\mathbf{x} \mid \tilde{\mathbf{x}})$，再交换梯度与积分，

$$
\begin{aligned}
\mathbb{E}\left[ Y \mid \tilde{\mathbf{x}} \right]
&= \int \frac{\nabla_{\tilde{\mathbf{x}}}\, p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})}{p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})}
\; \frac{p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})\, p(\mathbf{x})}{p_\sigma(\tilde{\mathbf{x}})}\, d\mathbf{x} \\
&= \frac{\nabla_{\tilde{\mathbf{x}}} \int p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})\, p(\mathbf{x})\, d\mathbf{x}}{p_\sigma(\tilde{\mathbf{x}})}
= \nabla \log p_\sigma(\tilde{\mathbf{x}}).
\end{aligned}
$$

$\blacksquare$

证明没有用到高斯的任何性质（可微性除外），也没有用到数据分布的任何性质：对有限训练集，积分变成求和，定理返回的是被模糊后的训练集的得分。这有一个令人清醒的推论。一个在每个噪声水平都达到极小的网络，加上一个无误差地跟随其得分的采样器，将只会返回训练点，别无其他
（练习
:exref:`ex_mdl-score-matching-diffusion-flow-bayes-risk-floor` 取极限
$\sigma\to0$）。因此，一个能生成新样本的模型把这一点归功于一个未达到极小值就停止的回归，而不是归功于目标函数本身；
:numref:`sec_diffusion-further-reading` 列出了关于回归何时会停在极小之前已知的结论。选择高斯噪声是因为它的条件得分
:eqref:`eq_mdl-dsm-target` 就是噪声本身，只是缩放了 $-1/\sigma$。预测得分与预测噪声
$\boldsymbol{\epsilon}$ 因而是同一项任务，一个预测噪声的网络
$\boldsymbol{\epsilon}_{\boldsymbol{\theta}}$ 定义了得分模型
$\mathbf{s}_{\boldsymbol{\theta}} = -\boldsymbol{\epsilon}_{\boldsymbol{\theta}}/\sigma$。
这种*噪声预测*（noise-prediction）形式正是扩散模型所采用的形式。

**例子：高斯。** 再设数据为 $x \sim \mathcal{N}(0, v)$，
在水平 $\sigma$ 上加噪。加噪后的边缘为
$p_\sigma = \mathcal{N}(0, v + \sigma^2)$，其得分为
$-\tilde x/(v + \sigma^2)$。两个高斯的贝叶斯法则给出干净点的后验，

$$
x \mid \tilde x \;\sim\; \mathcal{N}\Big(\frac{v}{v + \sigma^2}\,\tilde x,\ \frac{v \sigma^2}{v + \sigma^2}\Big),
$$

即带噪点向数据均值的收缩，其散布不依赖于 $\tilde x$。本小节的每个论断都变成一个公式。目标
$Y = (x - \tilde x)/\sigma^2$ 的条件均值是
$\big(\tfrac{v}{v + \sigma^2} - 1\big)\tilde x/\sigma^2 = -\tilde x/(v + \sigma^2)$，
正如 Vincent 定理所说，就是边缘得分。最好的均方误差，即
:eqref:`eq_mdl-regression-lemma` 的第二项，是目标的后验方差，
$\textrm{Var}(x \mid \tilde x)/\sigma^4 = \tfrac{1}{\sigma^2} - \tfrac{1}{v + \sigma^2}$。
取 $v = 1$、$\sigma = 0.5$，下限为 $4 - 0.8 = 3.2$，而干净点的后验均值为
$0.8\,\tilde x$。对 100,000 对做一次蒙特卡洛验证这两个数。

```{.python .input #mdl-score-matching-diffusion-flow-denoising-score-matching}
x, eps = rng.standard_normal((2, 100000))             # v = 1
xt, y = x + 0.5 * eps, -eps / 0.5                      # sigma = 0.5; DSM target y
print(f'mean squared error of the conditional mean -xt/1.25: {((y + xt / 1.25)**2).mean():.3f}'
      '  (floor 3.2)')
print(f'least-squares slope of x on xt: {(xt * x).mean() / (xt**2).mean():.3f}  (0.8)')
```

最好的回归函数在目标上的均方误差是 $3.2$ 而不是 $0$，因为许多干净点共同解释一个带噪点，而回归只能返回它们的平均。这里损失为 $3.2$ 是完美拟合，损失为零是不可能的。斜率 $0.80$ 就是收缩因子
$v/(v+\sigma^2)$。这两点观察都不是高斯特有的。

这个斜率是 *Tweedie 公式*的一个实例，该公式由 Robbins 发表并归功于 Tweedie
:cite:`Robbins.1956,Efron.2011`。
把 Vincent 恒等式
$\mathbb{E}[(\mathbf{x} - \tilde{\mathbf{x}})/\sigma^2 \mid \tilde{\mathbf{x}}] = \nabla \log p_\sigma(\tilde{\mathbf{x}})$
重排得

$$
\mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}] = \tilde{\mathbf{x}} + \sigma^2\, \nabla \log p_\sigma(\tilde{\mathbf{x}}).
$$
:eqlabel:`eq_mdl-tweedie`

平方误差下最好的去噪器把带噪点沿加噪数据的得分移动一步，步长为 $\sigma^2$
（:numref:`fig_mdl-dyn-tweedie`）。
对高斯它是
$\tilde x - \sigma^2 \tilde x/(v + \sigma^2) = 0.8\,\tilde x$，正是刚测得的斜率。

![对混合分布 $\tfrac12\mathcal{N}(-2, 0.5^2) + \tfrac12\mathcal{N}(2, 0.5^2)$ 在 $\sigma = 0.5$ 加噪的 Tweedie 公式。带噪观测 $\tilde{x}$ 位于加噪密度 $p_\sigma$ 的低密度谷中。干净点的后验是双峰但不对称的，步子 $\tilde{x} + \sigma^2 \nabla \log p_\sigma(\tilde{x})$ 落在其均值 $\hat{x}_0 = \mathbb{E}[x \mid \tilde{x}]$ 上，即最优去噪器。](../img/mdl-dyn-tweedie.svg)
:label:`fig_mdl-dyn-tweedie`

这个下限也是一般性的。在最优解处，均方误差 $2J_{\mathrm{DSM}}$ 等于
$\mathbb{E}\|Y - \mathbf{m}(X)\|^2$，即目标的平均后验方差，也即这个回归的*贝叶斯风险*。
为计算它，对场 $\mathbf{v} = \mathbf{0}$ 应用引理
:eqref:`eq_mdl-regression-lemma`，得到
$\mathbb{E}\|Y\|^2 = \mathbb{E}\|\mathbf{m}(X)\|^2 + \mathbb{E}\|Y - \mathbf{m}(X)\|^2$。
目标 $Y = -\boldsymbol{\epsilon}/\sigma$ 在 $d$ 维中的
$\mathbb{E}\|Y\|^2 = d/\sigma^2$，而其条件均值是得分，所以

$$
\mathbb{E}\left\| Y - \nabla \log p_\sigma(\tilde{\mathbf{x}}) \right\|^2
= \frac{d}{\sigma^2} - \mathbb{E}_{\tilde{\mathbf{x}} \sim p_\sigma} \left\| \nabla \log p_\sigma(\tilde{\mathbf{x}}) \right\|^2 .
$$
:eqlabel:`eq_mdl-dsm-floor`

对高斯这又是 $\tfrac{1}{\sigma^2} - \tfrac{1}{v + \sigma^2}$。观测到的损失还含有拟合自身的误差，所以应当与这个下限比较，而不是与零比较。

这个下限还说明了在很小的噪声水平上会出什么问题。对密度光滑的数据，它随 $\sigma \to 0$ 以 $d/\sigma^2$ 的速度增长。目标 $-\boldsymbol{\epsilon}/\sigma$ 变得很大，而它平均到的得分仍保持有限的均方。因此单个小的噪声水平给出一个病态的回归，其目标大多只是噪声。

Tweedie 公式说明了最好的去噪器把带噪点送往哪里。再对它求一次导数则说明这个答案随带噪点变化多快，而这被证明限制了加噪密度可以弯曲得多厉害。我们只需要用到这个界一次，在最后一个小节里，那里一个采样器被导向某个类别；但证明趁后验还摆在眼前在这里花几行写完。

**命题（加噪密度的曲率）。** *对任何数据分布和任何 $\sigma > 0$，*

$$
\nabla^2 \log p_\sigma(\tilde{\mathbf{x}})
= -\frac{\mathbf{I}}{\sigma^2} + \frac{1}{\sigma^4}\, \textrm{Cov}\left[ \mathbf{x} \mid \tilde{\mathbf{x}} \right],
$$
:eqlabel:`eq_mdl-noised-curvature`

*因此 $-\nabla^2 \log p_\sigma$ 的特征值没有一个超过 $1/\sigma^2$。*

**证明。** 由 Tweedie 公式 :eqref:`eq_mdl-tweedie`，
$\nabla \log p_\sigma(\tilde{\mathbf{x}}) = (\mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}] - \tilde{\mathbf{x}})/\sigma^2$，
所以剩下的是对后验均值
$\mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}] = \int \mathbf{x}\, p(\mathbf{x} \mid \tilde{\mathbf{x}})\, d\mathbf{x}$
求导。后验通过贝叶斯法则依赖于 $\tilde{\mathbf{x}}$，
后者给出
$\nabla_{\tilde{\mathbf{x}}} \log p(\mathbf{x} \mid \tilde{\mathbf{x}}) = \nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}) - \nabla \log p_\sigma(\tilde{\mathbf{x}}) = (\mathbf{x} - \mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}])/\sigma^2$。
利用 $\nabla p = p\, \nabla \log p$ 在积分号下求导，后验均值的雅可比是

$$
\int \mathbf{x}\, \frac{(\mathbf{x} - \mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}])^\top}{\sigma^2}\, p(\mathbf{x} \mid \tilde{\mathbf{x}})\, d\mathbf{x}
= \frac{1}{\sigma^2}\, \textrm{Cov}\left[ \mathbf{x} \mid \tilde{\mathbf{x}} \right].
$$

减去 $\tilde{\mathbf{x}}$ 的雅可比 $\mathbf{I}$ 再除以 $\sigma^2$ 即得
:eqref:`eq_mdl-noised-curvature`。协方差是半正定的，这就给出了界。$\blacksquare$

加噪密度弯曲得不可能比它自己的噪声更厉害：它的峰没有一个比模糊它的那个高斯更窄。对高斯数据，
:eqref:`eq_mdl-noised-curvature` 的右边是
$-\tfrac{1}{\sigma^2} + \tfrac{v}{\sigma^2 (v + \sigma^2)} = -\tfrac{1}{v + \sigma^2}$，
即 $\log \mathcal{N}(0, v + \sigma^2)$ 的曲率，正如应当的那样。

### 一维中的最小二乘得分

高斯的得分是线性的，单参数模型就能表示它。带噪对上的最小二乘也能恢复一条弯曲的得分吗？数据是上一节的混合分布，
$p = \tfrac12 \mathcal{N}(-2, 0.5^2) + \tfrac12 \mathcal{N}(2, 0.5^2)$，
在 $\sigma = 0.5$ 上加噪。加噪给每个分量的方差加上 $\sigma^2$，所以 $p_\sigma$ 仍是一个混合分布，分量为
$0.25 + 0.25 = 0.5$。如 :numref:`sec_mdl-score-function` 所推导的，均值
$\pm\mu$、公共分量方差 $v$ 的对称混合分布的得分为
$(\mu \tanh(\mu x/v) - x)/v$。取 $\mu = 2$、$v = 0.5$，目标曲线是

$$
\nabla \log p_\sigma(\tilde x) = 4 \tanh(4 \tilde x) - 2 \tilde x .
$$

在众数附近它接近 $-(\tilde x \mp 2)/0.5$，即单个分量的线性得分。在两众数之间，它从
$\tilde x = -0.45$ 处的约 $-2.9$ 上升到 $\tilde x = 0.45$ 处的 $+2.9$，把点推出谷底。

模型不是网络。它是 17 个固定特征的线性组合：以 $[-4.5, 4.5]$ 为中心的十六个宽度 $0.6$
的高斯凸起，加上恒等映射 $x$。我们选择它是因为拟合 DSM 损失
:eqref:`eq_mdl-dsm-loss` 于是就变成对
$(\tilde x, -\epsilon/\sigma)$ 上的普通最小二乘，而 `np.linalg.lstsq`
可以精确求解：拟合与得分之间的任何差距都是抽样误差，无法归咎于优化器。画噪声不费任何代价，所以
4,096 个干净点中的每一个都被加噪四次。我们在这 16,384 对上拟合模型，把它与解析得分比较，并在远离数据之处、即 $x = 8$
处对二者求值。打印出的均方误差是 $2J_{\mathrm{DSM}}$，即回归引理所拆分的那个量。

```{.python .input #score-matching-diffusion-flow-dsm-train}
n, sigma = 4096, 0.5
def mixture_score(q, var, means=(-2.0, 2.0), ws=(0.5, 0.5)):   # analytic score, any level
    logw = np.stack([np.log(w) - (q - mu)**2 / (2 * var) for mu, w in zip(means, ws)])
    r = np.exp(logw - logw.max(0))                              # responsibilities, stable softmax
    return (r * np.stack([(mu - q) / var for mu in means])).sum(0) / r.sum(0)
def noisy_pairs(n, rng):                                        # n points of p, four noisings each
    x = np.repeat(rng.normal(4.0 * rng.integers(0, 2, n) - 2.0, 0.5), 4)   # x ~ p, the mixture
    eps = rng.standard_normal(x.size)
    return x + sigma * eps, -eps / sigma                        # the (input, target) pairs
centers = np.linspace(-4.5, 4.5, 16)
def features(q):                                                # identity + 16 bumps, width 0.6
    return np.column_stack([q, np.exp(-(q[:, None] - centers)**2 / 0.72)])
def fit(xt, y):                                                 # least squares = the regression
    return np.linalg.lstsq(features(xt), y, rcond=None)[0]
xt, y = noisy_pairs(n, rng)
w_ls = fit(xt, y)
s_hat = lambda q: features(q) @ w_ls
g = np.linspace(-8, 8, 16001); dg = g[1] - g[0]
p_sigma = 0.5 * (np.exp(-(g + 2)**2) + np.exp(-(g - 2)**2)) / np.sqrt(np.pi)  # var 0.5 each
floor = 1 / sigma**2 - (p_sigma * mixture_score(g, 0.5)**2).sum() * dg
excess = (p_sigma * (s_hat(g) - mixture_score(g, 0.5))**2).sum() * dg
print(f'mean squared error: fit {((s_hat(xt) - y)**2).mean():.2f}, exact score '
      f'{((mixture_score(xt, 0.5) - y)**2).mean():.2f}, population floor {floor:.2f}')
print(f'excess risk {excess:.3f}; fit at x = 8: {s_hat(np.array([8.0]))[0]:+.1f}, '
      f'exact score {4 * np.tanh(32) - 16:.0f} (no pairs there)')
grid = np.linspace(-4, 4, 201)
d2l.plot([xt[:600], grid, grid], [y[:600], 4 * np.tanh(4 * grid) - 2 * grid, s_hat(grid)],
         'noisy input', 'target and score', fmts=('.', '-', '--'),
         legend=['pairs', 'score of p_sigma', 'least-squares fit'], figsize=(5.5, 3))
```

这张图展示了回归所看到的一切：一团目标
$-\epsilon/\sigma$，在每一个 $\tilde x$ 处散布好几个单位。穿过这团云的是它的条件均值，即
$p_\sigma$ 的得分，而最小二乘拟合正落在其上。打印输出遵循回归引理。总体下限
:eqref:`eq_mdl-dsm-floor`，这里即
$\tfrac{1}{\sigma^2} - \mathbb{E}_{p_\sigma}(\nabla\log p_\sigma)^2$，由数值积分算得为 $2.11$。
它是云围绕曲线的均方竖直散布。拟合与精确得分的均方误差都打印在这个下限十分之一以内，而且二者彼此之差约为百分之一量级。它们都不必落在
$2.11$ 上，因为每一个都是对一个样本对的平均，而这种平均随样本而变。区分拟合与得分的是*超额风险*（excess risk），即引理的第一项。它约为
$0.01$，不到下限的百分之一。

最后一个数字揭示了这一方法的局限。没有带噪对落在 $|\tilde x| \approx 5$
之外，所以在 $x = 8$ 处拟合值只是基函数外推到那里的任何东西。打印值可能落在精确值 $-12$
附近，也可能相去甚远，而一次拟合无法告诉我们要期待哪种。因此让我们把实验重复二十次，每次都用全新的数据和噪声。我们记录精确得分的均方误差，看一个样本能让它移动多远，并在两点记录拟合值：在
$x = 1$ 处，右众数的侧翼，那里样本对很多；以及在 $x = 8$ 处，那里一个也没有。

```{.python .input #mdl-score-matching-diffusion-flow-a-least-squares-score-in-one-dimension-1}
runs = [noisy_pairs(n, rng) for _ in range(20)]                 # 20 fresh draws of data and noise
errs = np.array([((mixture_score(xt_r, 0.5) - y_r)**2).mean() for xt_r, y_r in runs])
W = np.array([fit(xt_r, y_r) for xt_r, y_r in runs])            # (20, 17) fitted weights
print(f'exact score over 20 draws: mean squared error {errs.mean():.2f}, sd {errs.std():.3f}')
for q in (1.0, 8.0):
    s_q = W @ features(np.array([q]))[0]
    print(f'fit at x = {q:.0f} over 20 draws: from {s_q.min():+.1f} to {s_q.max():+.1f} '
          f'(exact score {4 * np.tanh(4 * q) - 2 * q:+.1f})')
```

在二十次抽取中，精确得分的均方误差的标准差为 $0.03$ 到 $0.05$。因此一对样本给出的下限精度不过百分之几
（练习
:exref:`ex_mdl-score-matching-diffusion-flow-bayes-risk-floor` 从单个样本得到同样的数字）。在
$x = 1$ 处，二十次拟合都保持在精确得分 $+2.0$ 的十分之二以内。在 $x = 8$
处它们散布在几十个单位的范围并取两种符号：在某些抽取中拟合得分为正，指向背离数据的方向。回归对它没有见过样本对的地方没有意见，但它在那种地方照样返回一个数。最小二乘只在样本对落下的地方约束拟合，所以一个从远离数据处出发的采样器在那里遇到的是一个任意的场。

## 用得分采样
:label:`sec_mdl-langevin-sampling`

上一节的采样器需要一个前向过程的每一个噪声水平上的得分。只有单个水平上的得分，或者 $p$
本身的精确得分时，我们仍能采样，方法是根本不需要前向过程。它以 Paul Langevin
的名字命名，后者在 1908 年用力加随机踢动描述了流体中的粒子。

### Langevin 动力学

设想一个粒子沿对数密度爬坡，同时被噪声推挤。漂移把它拉向高密度处，噪声则阻止它坍缩到某个众数上。**Langevin
动力学**就是如下 SDE

$$
d\mathbf{X} = \tfrac{1}{2} \nabla \log p(\mathbf{X})\, dt + d\mathbf{W},
$$
:eqlabel:`eq_mdl-langevin`

其漂移是得分的一半，其噪声是标准布朗运动 $\mathbf{W}$。要证的论断是 $p$ 是它的平稳分布。

对高斯 $p = \mathcal{N}(0, v)$，其得分为 $-x/v$，我们其实已经知道这一点。此时
:eqref:`eq_mdl-langevin` 变为
$dX = -\tfrac{X}{2v}\, dt + dW$，即一个 Ornstein–Uhlenbeck 过程。OU 过程
$dX = -\theta X\, dt + g\, dW$ 的平稳分布为
$\mathcal{N}(0, g^2/(2\theta))$（:numref:`sec_mdl-ornstein-uhlenbeck`），而这里
$\theta = 1/(2v)$、$g = 1$ 给出方差 $v$。命题把这推广到得分至多线性增长的光滑目标。

**命题（平稳性）。** *设 $p$ 为光滑正密度，其得分 $\nabla \log p$ 局部 Lipschitz
且至多线性增长，使得 :eqref:`eq_mdl-langevin` 有唯一不爆炸的解，且其 Fokker–Planck
方程对每个初始密度有唯一解。若 $\mathbf{X}_0 \sim p$，则对所有 $t \ge 0$ 都有
$\mathbf{X}_t \sim p$。*

**证明。** 对单位扩散的 SDE $d\mathbf{X} = \mathbf{b}\, dt + d\mathbf{W}$，
$\mathbf{X}_t$ 的密度 $q_t$ 满足 Fokker–Planck 方程
$\partial_t q = -\nabla \cdot (q\, \mathbf{b}) + \tfrac12 \Delta q$
（:numref:`sec_mdl-fokker-planck`）。代入 $\mathbf{b} = \tfrac12 \nabla \log p$
和 $q = p$，并用 $p\, \nabla \log p = \nabla p$：

$$
-\nabla \cdot \left( \tfrac{1}{2}\, p\, \nabla \log p \right) + \tfrac{1}{2} \Delta p
= -\tfrac{1}{2} \nabla \cdot (\nabla p) + \tfrac{1}{2} \Delta p = 0.
$$

所以 $q_t \equiv p$ 以初始密度 $p$ 求解该方程。唯一性把"$p$
求解该方程"变成"$\mathbf{X}_t$ 的分布是 $p$"。$\blacksquare$

漂移把质量沿对数密度向上搬运的速率，恰好等于噪声把质量摊开的速率。平稳性还没有说到从别处出发的链，而采样器总是从别处出发。对命题那样的目标——光滑、正、得分至多线性增长——$\mathbf{X}_t$
的分布确实从每个起点都收敛到 $p$ :cite:`Roberts.Tweedie.1996`。我们不予证明。收敛需要多长时间是另一回事，下面的实验测量了它。

要采样就得离散化。:eqref:`eq_mdl-langevin` 步长为 $h$ 的 Euler–Maruyama 步就是
**Langevin 采样器**

$$
\mathbf{x} \leftarrow \mathbf{x} + \tfrac{h}{2}\, \mathbf{s}(\mathbf{x}) + \sqrt{h}\, \boldsymbol{\xi},
\qquad \boldsymbol{\xi} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}),
$$

它只需要一个得分 $\mathbf{s}$，精确的或学到的都行。离散化后的链并不继承 SDE
的平稳性。对高斯，该步是线性递推
$x \leftarrow (1 - \tfrac{h}{2v})\, x + \sqrt{h}\, \xi$，其平稳方差 $V$ 满足
$V = (1 - \tfrac{h}{2v})^2 V + h$。于是
$V = v/(1 - h/(4v))$，采样器把方差高估约 $h/4$
（练习
:exref:`ex_mdl-score-matching-diffusion-flow-langevin-stationarity`
对此进行了测量）。

高斯只有一个众数，而单个众数把困难藏了起来。让我们给采样器
:numref:`sec_mdl-time-reversal` 中那个不对称的混合分布，
$p = 0.8\, \mathcal{N}(-2, 0.5^2) + 0.2\, \mathcal{N}(2, 0.5^2)$，并且给它 $p$
的精确得分而不是拟合值，这样无论出什么问题都是采样器自己造成的。$p$ 有五分之一的质量位于零的右边，而无论权重如何
$\mathbb{E}X^2 = 4 + 0.25 = 4.25$。我们跑 10,000 条链，每条 2,000 步、步长
$h = 0.01$，跑三次：从宽广的起点 $\mathcal{N}(0, 3^2)$、从左均值、从右均值。在读输出之前，先猜一猜宽广起点中有多少比例落到零的右边，以及从一个众数出发的链中有多少条会终结在另一个众数。

```{.python .input #score-matching-diffusion-flow-langevin}
def langevin(q, h, steps, var=0.25, ws=(0.8, 0.2)):   # var: component variance of p
    for _ in range(steps):
        xi = rng.standard_normal(q.shape)
        q = q + 0.5 * h * mixture_score(q, var, ws=ws) + np.sqrt(h) * xi
    return q
warm = langevin(rng.normal(0.0, 3.0, 10000), 0.01, 2000)
print(f'broad start: P(X > 0) = {(warm > 0).mean():.3f}, '
      f'E[X^2] = {(warm**2).mean():.2f}  (truth 0.2, 4.25)')
for start, w in ((-2.0, 0.8), (2.0, 0.2)):              # every chain in one mode
    q = langevin(np.full(10000, start), 0.01, 2000)
    print(f'all chains at {start:+.0f} (weight {w}): '
          f'{(np.sign(q) != np.sign(start)).mean():.3f} end on the other side')
```

从重众数出发的 10,000 条链中，约每两百条有一条终结在另一边。从轻众数出发的约每四五十条有一条。在谷中密度极小，漂移指向链条来的那个众数。跨越需要一串同一方向的罕见噪声，而等待时间随
$-\log p$ 中势垒的高度呈指数增长。

两个比例不同，这是应当的。平衡时从左流向右的质量与从右流向左的一样多，所以质量只有重众数四分之一的轻众数必须以四倍的轻易程度交出自己的链。采样器的两个速率大致处于正确的比例。但它们小得太多了。一个两态系统以两个速率之和遗忘其初始比例，而打印的两个比例加起来每次运行约
$0.03$。因此比例的误差每 $2{,}000/0.03 \approx 67{,}000$ 步才缩小一个 $e$
倍，比我们运行的长度长三十多倍。

这改变了第一行输出的读法。二阶矩与 $4.25$ 吻合到百分之几以内，即 10,000
条链的抽样误差（步长偏差 $h/4 \approx 0.0025$ 远小于它）。每条链都在它落入的众数内部达到了平衡。但几乎一半的链终结在零的右边，而 $p$
在那里只有五分之一的质量。起点是对称的，每条链滑入谷它那一边的众数，几乎无一离开。比例是起点的比例，而不是 $p$
的（:numref:`sec_diffusion-denoising` 用一个学到的得分在三个众数上测量了同样的盲性）。

一条链忘记它从哪里开始所需的时间是它的*混合时间*（mixing time）。慢混合是 SDE
自身的性质，所以更小的步长治不了它。更小的步长只消除离散化偏差。

### 单个噪声水平的局限

单个噪声水平上的得分如今已在三个方面失败了。在没有带噪对落下的地方，学到的得分是任意的。即使得分正确，Langevin
动力学也几乎从不在众数间的谷中跨越。而且它的样本带着起点的比例：在一个只占五分之一质量的众数里留下几乎一半的样本。第三个失败并非采样器独有。在由分得很开的众数组成的混合分布有质量的地方，无论权重如何，其得分几乎就是最近众数的得分
（:numref:`sec_mdl-fisher-divergence`）：在低噪声下得分几乎不记录比例。

:numref:`sec_mdl-time-reversal` 的逆时采样器从一个同样对称的起点遇到同一个不对称的混合分布，却把五分之四的质量送回左边。它拥有
Langevin 动力学所缺少的东西：每一个噪声水平上的得分。它的比例是在中等噪声处确定的，在那里两个分量仍然重叠而它们的拉力已经不同，于是权重决定粒子去哪里。

一个递减的噪声水平序列应对全部三个局限。在大 $\sigma$ 处加噪密度没有谷，带噪对覆盖采样器访问的整个区域。对对称的混合分布，$p_\sigma$
的分量方差为 $0.25 + \sigma^2$，一旦其分量标准差达到从中心到每个均值的距离 $2$，它就变成单峰的
（上一节练习
:exref:`ex_mdl-fokker-planck-probability-flow-mode-merging`），即对
$\sigma \ge 1.94$。不相等的权重更早关闭谷。随着 $\sigma$
缩小细节回归，而一个已把质量摊到两个众数上的采样器只需精化它。

*退火 Langevin 动力学*（annealed Langevin dynamics）
:cite:`song2019generative` 让采样器沿这样一个序列下行，每个水平用它自己的得分。练习
:exref:`ex_mdl-score-matching-diffusion-flow-annealing` 用这个办法把链从单个众数中解放出来，而
:numref:`sec_diffusion-gaussian-paths` 表明这样的序列能恢复不相等的权重。一个一个挑出来的水平留下两个未决问题：如何排列它们，以及如何从一个移到下一个。前向过程把两者都解决了。它提供一个噪声水平的连续统，而它的逆就是这个采样器。

## 跨噪声水平的得分
:label:`sec_mdl-score-based-generative-modeling`

从这里开始，模型是一个场 $\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t)$，它把噪声水平作为第二个输入，并按下一小节的损失同时在每个水平上训练。采样器就是我们出发时的那两个：:numref:`sec_mdl-time-reversal` 的逆时 SDE 和
:numref:`sec_mdl-probability-flow-ode` 的概率流 ODE。

### 前向过程与噪声条件损失

DSM 需要带噪点在给定干净点时的条件分布，而且需要这个分布是高斯的，以便目标是显式的。每个漂移对 $\mathbf{x}$ 线性、噪声幅度不依赖于 $\mathbf{x}$
的 SDE 都有高斯转移核，正如 :numref:`sec_mdl-ornstein-uhlenbeck` 对 OU
过程所展示的。:numref:`sec_mdl-sdes` 的两个标准前向过程正属此类，它们的核可以一次写出、对二者通用：

$$
p_t(\mathbf{x}_t \mid \mathbf{x}_0) = \mathcal{N}(\alpha_t \mathbf{x}_0,\ \sigma_t^2 \mathbf{I}),
\qquad\textrm{i.e.}\qquad
\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol{\epsilon}.
$$

系数 $\alpha_t$ 收缩信号，$\sigma_t$ 缩放噪声。两个过程的差别只在这两个数上。

* **方差爆炸（VE）** SDE
  $d\mathbf{X} = \sqrt{\tfrac{d}{dt}\sigma^2(t)}\; d\mathbf{W}$，其中
  $\sigma^2(t)$ 递增且 $\sigma(0) = 0$，只加噪声而不收缩数据：$\alpha_t = 1$、$\sigma_t = \sigma(t)$。它是退火 Langevin
  动力学沿之下行的那列噪声水平的连续版本。
* **方差保持（VP）** SDE 是一个带时变速率的 Ornstein–Uhlenbeck 过程，

  $$
  d\mathbf{X} = -\tfrac12 \beta(t)\, \mathbf{X}\, dt + \sqrt{\beta(t)}\; d\mathbf{W},
  $$

  其中 $\alpha_t = e^{-\frac12 \int_0^t \beta(r)\, dr}$、
  $\sigma_t^2 = 1 - \alpha_t^2$，使单位方差的数据在每个 $t$ 都保持单位方差
  （:numref:`sec_mdl-sdes`）。

本节余下部分使用 VP 过程。VE 过程还会出现一次，作为 DDIM 显得简单的那组坐标。

在每个 $t$ 都是高斯核的条件下，条件得分是
$-\boldsymbol{\epsilon}/\sigma_t$，DSM 适用于每个水平。以权重 $w(t) > 0$
对水平取平均，得到**噪声条件 DSM 损失**

$$
\mathcal{L}(\boldsymbol{\theta})
= \tfrac12\, \mathbb{E}_{t}\, w(t)\; \mathbb{E}_{\mathbf{x}_0,\, \boldsymbol{\epsilon}}
\left[\, \left\| \mathbf{s}_{\boldsymbol{\theta}}(\alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol{\epsilon}, t)
+ \frac{\boldsymbol{\epsilon}}{\sigma_t} \right\|^2 \right],
$$
:eqlabel:`eq_mdl-ncsm-loss`

其中 $t$ 从训练范围内均匀抽取。每一次 $(t, \mathbf{x}_0, \boldsymbol{\epsilon})$
的抽取就是一个回归对。本节余下部分用的就是这个损失。权重的选择——我们现在转向它——初读时可以当作细节。

权重决定网络把哪些水平服务得最好，而不决定它学到什么。对任何正的 $w$，总体极小值点在每个 $t$ 都是
$\mathbf{s}(\cdot, t) = \nabla \log p_t$，只要网络能表示它，这是每个水平上的 Vincent
定理。权重改变的是每个水平贡献的大小。由 :eqref:`eq_mdl-dsm-floor`，水平 $t$
处的下限为 $d/\sigma_t^2 - \mathbb{E}\|\nabla \log p_t\|^2$，在小 $\sigma_t$
处以 $d/\sigma_t^2$ 增长。因此不加权的损失被噪声最小的那些水平支配。

两个权重是标准的。下一小节的离散时间模型用 $w(t) = \sigma_t^2$，它抵消了这个增长，使每个水平的贡献同阶。

*似然加权*（likelihood weighting）$w = g^2$，即前向 SDE 扩散系数的平方，是在这个权重下得分误差控制似然。在此权重下得分误差的平方对水平积分，界定了从数据到逆时 SDE
所定义的模型的 KL 散度，只差一个 $p_T$ 与采样器出发的高斯之间的失配项
（练习
:exref:`ex_mdl-score-matching-diffusion-flow-likelihood-bound`）。我们能计算的损失在这个误差之上还含有下限，而在似然加权下下限是麻烦的。对 VP
过程 $g^2 = \beta$，加权下限随 $t \to 0$ 以 $d/t$ 增长，所以它积到 $t = 0$
的积分是无穷的。因此训练从一个小时刻 $\varepsilon > 0$ 开始
（练习
:exref:`ex_mdl-score-matching-diffusion-flow-weightings`）。

生成不需要任何新东西。两个采样器都让学到的场代替精确得分来运行。对前向 SDE
$d\mathbf{X} = \mathbf{f}(\mathbf{X}, t)\, dt + g(t)\, d\mathbf{W}$（在
$[0, T]$ 上），我们从近似 $p_T$ 的高斯出发，把逆时 SDE
（:numref:`sec_mdl-time-reversal`）或概率流 ODE
（:numref:`sec_mdl-probability-flow-ode`）从 $t = T$ 积分到 $0$：

$$
d\mathbf{X} = \big[\mathbf{f} - g^2\, \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{X}, t)\big]\, dt + g\, d\bar{\mathbf{W}},
\qquad
\frac{d\mathbf{x}}{dt} = \mathbf{f} - \tfrac12 g^2\, \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t),
$$
:eqlabel:`eq_mdl-score-samplers`

其中 $\bar{\mathbf{W}}$ 是逆着时间运行的布朗运动。对 VP，$\mathbf{f} = -\tfrac12 \beta \mathbf{x}$、$g^2 = \beta$。

于是，一个生成模型就是三件套：一个前向过程、一个学到的得分和一个采样器。
:numref:`fig_mdl-dyn-noising-denoising` 在二维中展示这三者协同工作，是
:numref:`fig_mdl-dyn-forward-reverse` 的前向与逆向密度的伴图。

![二弯月分布经历 VP 前向过程，在 $t/T = 0$、$0.02$ 和 $1$（上排，从左到右），趋向一个各向同性高斯。下排反向遍历同样的边缘分布，从右到左；短箭头显示加噪数据精确得分 $\nabla\log p_t$ 的方向。高噪声时得分是指向原点的拉力；低噪声时它指向数据。](../img/mdl-dyn-noising-denoising.svg)
:label:`fig_mdl-dyn-noising-denoising`

### DDPM 与方差保持 SDE
:label:`sec_mdl-ddpm-discretized-sde`

去噪扩散概率模型（DDPM） :cite:`ho2020denoising` 写在离散时间里，初看像一个独立的构造。它有三部分：一条加噪链、一个损失和一个采样器，而每一部分都被证明是我们已有的东西。链是一条
$N = 1000$ 步加噪的马尔可夫链，带调度
$\beta_1, \ldots, \beta_N \in (0, 1)$，

$$
\mathbf{x}_t = \sqrt{1 - \beta_t}\; \mathbf{x}_{t-1} + \sqrt{\beta_t}\; \boldsymbol{\epsilon}_t,
\qquad \boldsymbol{\epsilon}_t \sim \mathcal{N}(\mathbf{0}, \mathbf{I})\ \textrm{i.i.d.},
$$
:eqlabel:`eq_mdl-ddpm-forward`

每步略微收缩状态并加一点噪声。本小节和下一小节中，$t$ 计数水平，$t = 0, 1, \ldots, N$，水平 $t$
代表 SDE 的时刻 $t\, \Delta$，其中 $\Delta = T/N$。

这条链与 VP-SDE 的关系如何？取 $\beta_t = \beta((t-1)\Delta)\, \Delta$，该步对 $\beta_t$
的一阶近似与 VP-SDE 的 Euler–Maruyama 步
$(1 - \tfrac12 \beta_t)\, \mathbf{x}_{t-1} + \sqrt{\beta_t}\, \boldsymbol{\epsilon}_t$
一致。更多的结论成立，而 :numref:`sec_mdl-euler-maruyama` 对常速率证明了它：该步是 VP
过程的一个*精确*转移，只是发生在一个几乎等长的区间上。在任意两个时刻之间，VP
核具有我们从时刻 $0$ 写下的形式，只是 $\beta$ 的积分取在这两个时刻之间。取一个使
$\int \beta(r)\, dr = -\log(1 - \beta_t)$ 的区间。其核的均值系数为
$e^{-\frac12 \int \beta} = \sqrt{1 - \beta_t}$，方差为
$1 - (1 - \beta_t) = \beta_t$，即在给定 $\mathbf{x}_{t-1}$ 时
:eqref:`eq_mdl-ddpm-forward` 的分布。对标准调度的最大步长 $\beta_t = 0.02$，这样的区间积分值为
$\int \beta = 0.0202$ 而非 $0.02$。因此 DDPM 链就是在离散时刻观测的 VP
过程，而给定 $\mathbf{x}_0$ 时 $\mathbf{x}_t$ 的分布是从时刻 $0$ 出发的 VP
核。这是本小节要记住的结果；DDPM 训练损失由它两行就推出来。用 DDPM 自己的记号，边缘分布也可以直接在链上验证，无需借助 SDE。

**命题（$\bar{\alpha}$-边缘分布）。** *令
$\bar{\alpha}_t = \prod_{s=1}^{t} (1 - \beta_s)$。那么在给定 $\mathbf{x}_0$ 的条件下，*

$$
\mathbf{x}_t = \sqrt{\bar{\alpha}_t}\; \mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t}\; \boldsymbol{\epsilon},
\qquad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}).
$$
:eqlabel:`eq_mdl-ddpm-marginal`

**证明。** 对 $t$ 归纳；$t = 0$ 的情形在 $\bar\alpha_0 = 1$ 时成立。设在 $t - 1$
时 :eqref:`eq_mdl-ddpm-marginal` 成立，并把它代入
:eqref:`eq_mdl-ddpm-forward`：

$$
\mathbf{x}_t
= \sqrt{(1 - \beta_t) \bar{\alpha}_{t-1}}\; \mathbf{x}_0
+ \sqrt{(1 - \beta_t) (1 - \bar{\alpha}_{t-1})}\; \boldsymbol{\epsilon}'
+ \sqrt{\beta_t}\; \boldsymbol{\epsilon}_t,
$$

其中 $\boldsymbol{\epsilon}'$ 与 $\boldsymbol{\epsilon}_t$ 是独立的标准高斯。独立高斯之和仍是高斯，方差相加：
$(1 - \beta_t)(1 - \bar{\alpha}_{t-1}) + \beta_t = 1 - (1 - \beta_t)\bar{\alpha}_{t-1} = 1 - \bar{\alpha}_t$，
且 $(1 - \beta_t)\bar{\alpha}_{t-1} = \bar{\alpha}_t$。$\blacksquare$

用上一小节的核记号，DDPM 有
$\alpha_t = \sqrt{\bar{\alpha}_t}$、$\sigma_t = \sqrt{1 - \bar{\alpha}_t}$。
因此训练从不模拟这条链。它靠 :eqref:`eq_mdl-ddpm-marginal` 一步跳到任意水平，而且因为核是高斯的，DSM
直接适用：条件得分是 $-\boldsymbol{\epsilon}/\sigma_t$。把得分模型通过一个噪声预测网络参数化，
$\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) = -\boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) / \sigma_t$。那么

$$
\left\| \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) + \frac{\boldsymbol{\epsilon}}{\sigma_t} \right\|^2
= \frac{1}{\sigma_t^2} \left\| \boldsymbol{\epsilon} - \boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) \right\|^2,
$$

所以 DDPM 的*简单损失*
$\tfrac12\mathbb{E}_{t, \mathbf{x}_0, \boldsymbol{\epsilon}} \| \boldsymbol{\epsilon} - \boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) \|^2$
就是带权重 $w(t) = \sigma_t^2 = 1 - \bar{\alpha}_t$ 的噪声条件 DSM 损失
:eqref:`eq_mdl-ncsm-loss`。"预测你加进去的噪声"就是带一个抵消下限 $1/\sigma_t^2$
增长的权重的去噪得分匹配：每个水平的贡献都是 $d$ 量级的损失。（给 :cite:`ho2020denoising`
的读者一个提醒：论文用 $\alpha_t$ 记 $1 - \beta_t$，而我们的 $\alpha_t$ 是信号系数
$\sqrt{\bar\alpha_t}$，且其简单损失没有我们的因子 $\tfrac12$。）

第三部分是采样器。*祖先采样*（ancestral sampling）从 $N$ 逐水平下行到 $1$，

$$
\mathbf{x}_{t-1} = \frac{\mathbf{x}_t + \beta_t\, \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)}{\sqrt{1 - \beta_t}} + \sqrt{\beta_t}\; \boldsymbol{\xi},
\qquad \boldsymbol{\xi} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}),
$$

最后一步去掉噪声。对 $\beta_t$ 的一阶近似，这是
$\mathbf{x}_t + \tfrac12 \beta_t \mathbf{x}_t + \beta_t \mathbf{s}_{\boldsymbol{\theta}} + \sqrt{\beta_t}\, \boldsymbol{\xi}$，即
:eqref:`eq_mdl-score-samplers` 中 VP 过程的逆时 SDE 的 Euler–Maruyama
步。这个模型最初是沿另一条路线推导的 :cite:`sohl2015deep,ho2020denoising`，作为一个隐变量模型对数似然的界，也就是
:numref:`sec_diffusion-design-space` 沿用的路线；它给出同样的回归，只是每个水平上的权重不同。

下面的采样器使用标准调度，$\beta_t$ 在 $N = 1000$ 个水平上从 $10^{-4}$
线性到 $0.02$。VP 过程是为单位方差的数据设计的，所以从现在起混合分布被*标准化*：除以
$\sqrt{4.25}$，众数在 $\pm 2/\sqrt{4.25} = \pm 0.970$，分量标准差 $0.243$。在任何采样之前，先看看调度本身。我们打印三个水平上的
$\bar\alpha_t$，并在第一个和最后一个水平打印噪声与信号之比
$\sqrt{(1 - \bar\alpha_t)/\bar\alpha_t}$，下一小节把它当作时间变量。

```{.python .input #score-matching-diffusion-flow-ddpm-marginal}
N = 1000
beta = np.linspace(1e-4, 0.02, N)                       # the DDPM schedule
alpha_bar = np.cumprod(1.0 - beta)
sigma_bar = np.sqrt((1 - alpha_bar) / alpha_bar)        # noise scale of x_t / sqrt(alpha_bar)
print(f'alpha_bar at t = 10, 100, 1000: {alpha_bar[9]:.3f}, {alpha_bar[99]:.3f}, '
      f'{alpha_bar[-1]:.0e}; sigma_bar from {sigma_bar[0]:.2f} to {sigma_bar[-1]:.0f}')
```

信号起初消退得很慢，最后完全消失。在 $t = 100$，
$\bar{\alpha} = 0.897$，加噪后的分布仍是双峰的，众数在
$\pm\sqrt{0.897} \cdot 0.970 = \pm 0.92$，分量标准差
$\sqrt{0.897 \cdot 0.243^2 + 0.103} = 0.39$。在 $t = N$，
$\bar\alpha_N \approx 4 \times 10^{-5}$，无论数据是什么，样本都是一个标准高斯。从第一个水平到最后一个，噪声与信号之比从
$0.01$ 增长到 $157$，四个数量级。

## 确定性采样与引导
:label:`sec_mdl-ddim-guidance`

祖先采样每个水平调用一次网络，每个样本调用 $N = 1000$
次。同一个网络能否用少得多的调用产生样本？DDIM 做到了，原因在于关于 ODE
求解器的一个事实。我们在精确得分上证明它，然后在拟合得分上运行一次 DDIM，最后问当一个采样器被导向某个类别时它跟随的是什么。

### 去噪扩散隐式模型

概率流 ODE 是确定性的、光滑的，所以一个粗糙的水平网格应当足以对它积分。去噪扩散隐式模型（DDIM）
:cite:`Song.Meng.Ermon.2020` 用一个更新实现了这一点，该更新复用训练好的噪声预测网络并跳过水平。在水平 $t$
处，网络的噪声估计通过反转边缘分布 :eqref:`eq_mdl-ddpm-marginal` 给出对干净样本的猜测，

$$
\hat{\mathbf{x}}_0
= \frac{\mathbf{x}_t - \sqrt{1 - \bar{\alpha}_t}\; \boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)}{\sqrt{\bar{\alpha}_t}}.
$$

要移动到更早的任何水平 $t' < t$，DDIM 用这个猜测和*同一个*噪声估计、配上水平 $t'$
的系数重建样本：

$$
\mathbf{x}_{t'}
= \sqrt{\bar{\alpha}_{t'}}\; \hat{\mathbf{x}}_0
+ \sqrt{1 - \bar{\alpha}_{t'}}\; \boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t).
$$
:eqlabel:`eq_mdl-ddim-update`

这个更新是确定性的：没有新的噪声进入。照字面理解，它把样本沿对
$(\hat{\mathbf{x}}_0, \boldsymbol{\epsilon}_{\boldsymbol{\theta}})$ 的前向曲线
$\sqrt{\bar\alpha_t}\,\mathbf{x}_0 + \sqrt{1 - \bar\alpha_t}\,\boldsymbol{\epsilon}$
移动。但由最小二乘训练的网络返回的是条件均值
$\mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t]$，而不是产生这个样本的噪声，而且这个估计逐水平变化。那么，DDIM
积分的究竟是什么？一次长跨步的误差有多大？

一个坐标变换回答了两个问题。除以 $\sqrt{\bar\alpha_t}$。重缩放后的点
$\bar{\mathbf{x}}_t = \mathbf{x}_t/\sqrt{\bar{\alpha}_t}$ 等于
$\mathbf{x}_0 + \bar\sigma_t \boldsymbol{\epsilon}$，其中
$\bar\sigma_t = \sqrt{(1 - \bar{\alpha}_t)/\bar{\alpha}_t}$，即我们随调度打印的噪声信号比。在这组坐标里
VP 过程是一个 VE 过程：干净数据加尺度为 $\bar\sigma$ 的噪声，$\bar\sigma$
从第一个水平的 $0.01$ 增长到最后一个水平的 $157$。调度只决定网格访问哪些 $\bar\sigma$
的值。在 $\bar{\mathbf{x}}_t$ 和 $\bar\sigma_t$ 上，横杠标记重缩放后的点及其噪声水平；$\bar\alpha_t$
上的横杠是 DDPM 的记号，含义不同。

**命题（DDIM 是欧拉法）。** *在坐标 $(\bar\sigma, \bar{\mathbf{x}})$ 下，DDIM 更新
:eqref:`eq_mdl-ddim-update` 化为*

$$
\bar{\mathbf{x}}_{t'} = \bar{\mathbf{x}}_t + (\bar\sigma_{t'} - \bar\sigma_t)\, \boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t),
$$
:eqlabel:`eq_mdl-ddim-euler`

*即 ODE
$d\bar{\mathbf{x}}/d\bar\sigma = \boldsymbol{\epsilon}_{\boldsymbol{\theta}}$
的一步欧拉步。若 $\boldsymbol{\epsilon}_{\boldsymbol{\theta}}$ 是精确噪声预测
$\hat{\boldsymbol{\epsilon}}(\mathbf{x}_t, t) = \mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t]$，
则该 ODE 就是 VP 过程的概率流 ODE 写在坐标 $(\bar\sigma, \bar{\mathbf{x}})$ 下的形式。*

**证明。** 步 (i) 是代数；实质在 (ii) 与 (iii)，它们证明概率流 ODE
在新坐标下取此形式。在 (ii) 中，$t$ 是 SDE 的连续时间。

(i) 把 :eqref:`eq_mdl-ddim-update` 除以 $\sqrt{\bar\alpha_{t'}}$ 并代入
$\hat{\mathbf{x}}_0 = \bar{\mathbf{x}}_t - \bar\sigma_t \boldsymbol{\epsilon}_{\boldsymbol{\theta}}$：
$\bar{\mathbf{x}}_{t'} = \hat{\mathbf{x}}_0 + \bar\sigma_{t'}\boldsymbol{\epsilon}_{\boldsymbol{\theta}} = \bar{\mathbf{x}}_t + (\bar\sigma_{t'} - \bar\sigma_t)\boldsymbol{\epsilon}_{\boldsymbol{\theta}}$。

(ii) 对 VP 概率流 ODE
$d\mathbf{x}/dt = -\tfrac12\beta\mathbf{x} - \tfrac12\beta\nabla_{\mathbf{x}}\log p_t$
（来自 :eqref:`eq_mdl-score-samplers`）做变量替换，取 $\alpha_t = \sqrt{\bar\alpha(t)}$、
$\bar\alpha(t) = e^{-\int_0^t\beta}$。令 $\bar p_t$ 为 $\bar{\mathbf{x}}_t$
的密度；则 $\nabla_{\mathbf{x}}\log p_t = \nabla_{\bar{\mathbf{x}}}\log\bar p_t/\sqrt{\bar\alpha}$。
由于 $d\sqrt{\bar\alpha}/dt = -\tfrac12\beta\sqrt{\bar\alpha}$，收缩项相消，得
$d\bar{\mathbf{x}}/dt = -\tfrac{\beta}{2\bar\alpha}\nabla\log\bar p_t$。
又因 $\bar\sigma^2 = 1/\bar\alpha - 1$，有
$d\bar\sigma/dt = \beta/(2\bar\alpha\bar\sigma)$，相除得
$d\bar{\mathbf{x}}/d\bar\sigma = -\bar\sigma\, \nabla \log \bar p(\bar{\mathbf{x}})$。

(iii) 对核 $\mathcal{N}(\mathbf{x}_0, \bar\sigma^2\mathbf{I})$ 使用 Tweedie 公式得
$\mathbb{E}[\mathbf{x}_0 \mid \bar{\mathbf{x}}] = \bar{\mathbf{x}} + \bar\sigma^2\nabla\log\bar p$，
于是 $\mathbb{E}[\boldsymbol{\epsilon} \mid \bar{\mathbf{x}}] = (\bar{\mathbf{x}} - \mathbb{E}[\mathbf{x}_0\mid\bar{\mathbf{x}}])/\bar\sigma = -\bar\sigma\nabla\log\bar p$，
正是 (ii) 的右端。在 $\bar{\mathbf{x}}_t$ 上取条件与在 $\mathbf{x}_t$
上取条件等价。$\blacksquare$

因此 DDIM 是概率流 ODE 的一阶求解器，只是把噪声水平当作时间。它的误差就是欧拉误差：一步跨步把
$\boldsymbol{\epsilon}_{\boldsymbol{\theta}}$ 固定，而精确的
$\hat{\boldsymbol{\epsilon}}$ 沿轨迹在变化。两个推论标记了这个误差的两个极端。

**推论（点质量被无误差积分）。** *若数据是单点 $\mathbf{x}_0$，则用精确
$\hat{\boldsymbol{\epsilon}}$ 的每一次 DDIM 跨步都落在概率流轨迹上，无论步长多长。*
这里 $\hat{\boldsymbol{\epsilon}} = (\bar{\mathbf{x}} - \mathbf{x}_0)/\bar\sigma$，而沿
$d\bar{\mathbf{x}}/d\bar\sigma = (\bar{\mathbf{x}} - \mathbf{x}_0)/\bar\sigma$
的解，比值 $(\bar{\mathbf{x}} - \mathbf{x}_0)/\bar\sigma$ 是常数。右端为常数的欧拉步是精确的。

**推论（高斯数据收缩）。** *对数据
$\mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$，精确流是恒等映射，但一次带精确噪声预测的 DDIM
跨步把每个样本乘以*

$$
\sqrt{\bar\alpha_t \bar\alpha_{t'}} + \sqrt{(1 - \bar\alpha_t)(1 - \bar\alpha_{t'})}
= \cos(\phi_t - \phi_{t'}),
\qquad \bar\alpha_t = \cos^2\phi_t,
$$

*它对每一个正长度的跨步都小于 $1$。* VP 过程对这样的数据原样保留：边缘分布在每个水平都是
$\mathcal{N}(\mathbf{0}, \mathbf{I})$，得分是 $-\mathbf{x}$，概率流漂移
$-\tfrac12 \beta \mathbf{x} - \tfrac12 \beta (-\mathbf{x})$ 为零，所以精确流的样本纹丝不动。由 Tweedie，
$\hat{\boldsymbol{\epsilon}}(\mathbf{x}_t, t) = \sqrt{1 - \bar\alpha_t}\, \mathbf{x}_t$，代入
:eqref:`eq_mdl-ddim-update` 即得该因子。写 $\bar\alpha_t = \cos^2\phi_t$
把它变成所前进角度的余弦。在横杠坐标里精确解是
$\bar{\mathbf{x}} \propto \sqrt{1 + \bar\sigma^2}$，因此
$\hat{\boldsymbol{\epsilon}} = \bar\sigma\bar{\mathbf{x}}/(1 + \bar\sigma^2)$
沿它在变化。把一个跨步固定住就除掉了过多的信号，如上因子所示。

推论给出的是单步的因子。整个采样过程中各步因子相乘，我们对 DDPM 调度上 10、50、999
个等距跨步计算乘积；999 步逐一经过它的 1,000 个水平。这个误差有多少在非高斯数据上仍然存在？为了看清，DDIM
在标准化混合分布上以其精确噪声预测
$\hat{\epsilon} = -\sqrt{1 - \bar\alpha_t}\, \nabla \log p_t$ 运行，其中水平 $t$
处加噪后的分布众数为 $\pm\sqrt{\bar\alpha_t}\, m$、分量方差为
$\bar\alpha_t v_0 + 1 - \bar\alpha_t$，$m = 0.970$、$v_0 = 0.243^2$
是干净时的值。我们从同样的初始抽取出发，用两种方式比较 10 步、50 步与 999 步：按配对终点之间的平均距离，以及按两个样本的
Kolmogorov–Smirnov（KS）统计量，即其经验分布函数之间的最大间隙。

```{.python .input #mdl-score-matching-diffusion-flow-ddim-trading-noise-for-speed}
m, v0 = 2 / np.sqrt(4.25), 0.25 / 4.25                  # standardized: modes +-m, variance v0
def ks(a, b):                                           # two-sample Kolmogorov-Smirnov statistic
    q = np.sort(np.concatenate([a, b]))
    return np.abs(np.searchsorted(np.sort(a), q, 'right') / len(a)
                  - np.searchsorted(np.sort(b), q, 'right') / len(b)).max()
def strides(K):                                         # K equal strides from level N to level 1
    return np.linspace(N - 1, 0, K + 1).round().astype(int)
for K in (10, 50, 999):                                 # the Gaussian corollary
    a = alpha_bar[strides(K)]
    print(f'N(0,1) data, {K:4d} strides: every sample times '
          f'{np.prod(np.sqrt(a[:-1] * a[1:]) + np.sqrt((1 - a[:-1]) * (1 - a[1:]))):.3f}')
def eps_hat(xt, a, ws=(0.5, 0.5)):                      # exact noise prediction of the mixture
    means = (-np.sqrt(a) * m, np.sqrt(a) * m)
    return -np.sqrt(1 - a) * mixture_score(xt, a * v0 + 1 - a, means, ws)
def ddim(z, K, eps_fn):                                 # K DDIM strides from noise z
    xt, idx = z.copy(), strides(K)
    for t1, t2 in zip(idx[:-1], idx[1:]):
        a1, a2 = alpha_bar[t1], alpha_bar[t2]
        e = eps_fn(xt, a1)
        xt = np.sqrt(a2) * (xt - np.sqrt(1 - a1) * e) / np.sqrt(a1) + np.sqrt(1 - a2) * e
    return xt
z = rng.standard_normal(8000)                           # one draw, shared by every stride count
x_ref = ddim(z, 999, eps_hat)
for K in (10, 50):
    x_K = ddim(z, K, eps_hat)
    print(f'mixture, {K:3d} strides vs 999: mean |gap| {np.abs(x_K - x_ref).mean():.3f}, '
          f'KS {ks(x_K, x_ref):.3f}')
```

10 步把单位方差的高斯数据收缩 $0.832$ 倍，50 步 $0.964$ 倍，999 步 $0.998$ 倍。这些因子是确定性的，且只度量欧拉误差，因为噪声预测是精确的。步数增加五倍把亏缺从
$0.17$ 降到 $0.04$，正如一阶方法应当的那样。混合分布的表现一样。在众数位于 $\pm 0.97$
的尺度上，10 步平均落在离 999 步结果 $0.08$ 处，KS 统计量同样是 $0.08$。50 步把两个数都降到约
$0.02$。
:numref:`fig_mdl-dyn-ddim-strides` 画出这两个实验。

![(a) 标准化混合分布的每个前向对 $(x_0,\epsilon)$ 拥有一条曲线；蓝色的对越过了谷。从同一个噪声端出发，带精确噪声预测的 DDIM 沿概率流 ODE（10 步，点；999 步即每水平一步，虚线）进入另一个众数：它从不看到样本自己的那条曲线。(b) 对单位方差高斯数据，精确流是恒等映射（虚线）；带精确噪声预测的十步 DDIM 把每个样本收缩 $0.83$，即高斯推论的欧拉误差。](../img/mdl-dyn-ddim-strides.svg)
:label:`fig_mdl-dyn-ddim-strides`

面板 (a) 回答了对更新的字面解读。样本沿经过其噪声端的概率流轨迹移动，而不是沿产生它的前向曲线移动。DDIM
是逆向过程家族
（:numref:`sec_mdl-time-reversal`）的确定性一端，家族成员重新注入选定剂量的噪声并共享前向过程的单时刻边缘分布，因此一个训练好的网络服务于它们全部。
:numref:`sec_diffusion-samplers` 在它们之间选择。

### 拟合得分上的 DDIM

到目前为止每个采样器都被交给了精确得分。我们现在学一个得分并用它采样，用挫败了 Langevin
动力学的那些数据：位于 $-m$ 与 $+m$ 的两个标准化众数，重新加权使左边占 $0.8$ 的质量、右边占
$0.2$。

模型就是单个水平上奏效的那个：17 个固定特征，现在在 50 步 DDIM 运行访问的 50
个水平上分别拟合。在每个水平上，我们把 4,096 个干净抽取加噪四次，再把噪声 $\epsilon$ 对带噪点的特征回归，特征在
$\sqrt{4.25}\, x_t$ 处求值，使凸起覆盖标准化数据的方式与覆盖原始数据时相同。小的权重衰减
（:numref:`sec_weight_decay`）处理给定水平上没有样本对到达的那些凸起：最小二乘会让它们的权重任意，正如它在 $x = 8$
处让拟合任意一样，而惩罚项把它们设为零。然后 DDIM 从上一个单元的噪声出发跑两次，一次用不对称混合分布的精确噪声预测，一次用拟合的。如果每个水平上的回归学到了单个水平学不到的东西，两行都会显示出质量为
$0.2$ 的轻众数。

```{.python .input #mdl-score-matching-diffusion-flow-denoising-diffusion-implicit-models-1}
ws = (0.8, 0.2)                                         # the right mode is the light one
def draw(size):                                         # standardized modes +-m, weights ws
    return rng.normal(np.where(rng.random(size) < ws[0], -m, m), np.sqrt(v0))
x_pairs = np.repeat(draw(4096), 4)                      # four noisy copies per clean point
def fit_eps(a, x_pairs):                                # ridge least squares for eps at one level
    e = rng.standard_normal(x_pairs.size)
    F = features(np.sqrt(4.25) * (np.sqrt(a) * x_pairs + np.sqrt(1 - a) * e))
    return np.linalg.solve(F.T @ F + 1e-6 * e.size * np.eye(17), F.T @ e)
coef = {a: fit_eps(a, x_pairs) for a in alpha_bar[strides(50)[:-1]]}   # the levels DDIM visits
x_exact = ddim(z, 50, lambda q, a: eps_hat(q, a, ws))
x_fit = ddim(z, 50, lambda q, a: features(np.sqrt(4.25) * q) @ coef[a])
x_true = draw(8000)
for name, xs in (('exact', x_exact), ('fitted', x_fit)):
    L, R = xs[xs < 0], xs[xs > 0]
    print(f'{name:6s} scores: light mode {(xs > 0).mean():.3f}, means {L.mean():+.2f} '
          f'{R.mean():+.2f}, widths {L.std():.3f} {R.std():.3f}, KS to p0 {ks(xs, x_true):.2f}')
print(f'truth: light mode 0.2, means {-m:+.2f} {m:+.2f}, widths {np.sqrt(v0):.3f}; '
      f'KS between the clouds {ks(x_exact, x_fit):.2f}')
```

确实学到了。两行都把五分之一的样本放进轻众数，误差在百分之一二以内，而单个水平上带精确得分的 Langevin
动力学留下了几乎一半。拟合采样器从未见过密度、得分或数字 $0.2$。它见到的只是带噪点和产生它们的噪声。

两行从同一个噪声出发，所以它们共享的是采样器的误差，区分它们的是拟合的误差。它们共享一个比 $0.97$
少百分之几的轻众数和一个稍窄的重众数，约 $0.23$ 对 $0.243$。带精确噪声预测时唯一的误差是欧拉的，所以这就是五十步的误差。它的大小正合高斯推论的预期：百分之几的收缩，即五十步下高斯数据被乘以
$0.964$ 的那一次。拟合又添了一个属于它自己的可见误差：轻众数宽度为 $0.25$ 到 $0.28$，而精确那行约为
$0.24$。两个众数除了在数据中的份额外毫无差别，所以超额来自那里。最小二乘把它的 17
个权重花在样本对所在之处，而只有五分之一的样本对落在轻众数中。KS 统计量也一致。每一行离新抽取的数据都差百分之几，两行彼此之间也不更远。

扩散模型并不在每个水平上分别拟合。它的网络把水平作为输入，在各个水平间共享权重
（练习
:exref:`ex_mdl-score-matching-diffusion-flow-learned-noise`）。回归、采样器和两种误差都保持不变。

### 用贝叶斯法则引导

$p$ 的采样器返回 $p$ 所包含的每一种样本。通常我们只想要一种：一个类别的图像，或符合一条说明文字的图像。*引导*（guidance）通过改变采样器跟随的得分把它导向类别 $y$。
:numref:`sec_diffusion-images` 构造带引导的采样器并在图像上测量它们。这里我们只保留混合分布让我们能手工验证的两个事实：引导就是得分上的贝叶斯法则，而且尺度大于一时采样器跟随的密度是任何加噪数据都不可能有的。

在等权重的标准化混合分布上，令 $y$ 为"右边的众数"，于是我们只想要来自类别
$\mathcal{N}(m, v_0)$ 的样本，$m = 0.970$、$v_0 = 0.243^2$。噪声水平 $t$ 处的贝叶斯法则
$p_t(\mathbf{x} \mid y) \propto p_t(\mathbf{x})\, p_t(y \mid \mathbf{x})$
对得分是可加的，因为证据 $p(y)$ 不依赖 $\mathbf{x}$：

$$
\nabla_{\mathbf{x}} \log p_t(\mathbf{x} \mid y)
= \nabla_{\mathbf{x}} \log p_t(\mathbf{x})
+ \nabla_{\mathbf{x}} \log p_t(y \mid \mathbf{x}).
$$
:eqlabel:`eq_mdl-guidance-bayes`

条件得分是无条件得分加上一个分类器对数概率的梯度，本节的每个采样器都原样用它运行。**分类器引导**
（classifier guidance） :cite:`Dhariwal.Nichol.2021`
把第二项取自一个对带噪输入的分类器
$p_{\boldsymbol{\phi}}(y \mid \mathbf{x}, t)$，并乘以**引导尺度** $\gamma$：

$$
\begin{aligned}
\tilde{\mathbf{s}}(\mathbf{x}, t)
&= \nabla \log p_t(\mathbf{x}) + \gamma\, \nabla \log p_{\boldsymbol{\phi}}(y \mid \mathbf{x}, t), \\
\tilde{\mathbf{s}} &= \nabla \log \tilde p_t,\qquad
\tilde p_t(\mathbf{x}) \propto p_t(\mathbf{x})\, p_{\boldsymbol{\phi}}(y \mid \mathbf{x}, t)^{\gamma}.
\end{aligned}
$$

$\gamma = 1$ 时这就是贝叶斯法则。$\gamma > 1$ 时被引导的场是一个*倾斜*密度的得分，该密度把分类器的概率升幂。
**无分类器引导（CFG）** :cite:`Ho.Salimans.2022` 把
:eqref:`eq_mdl-guidance-bayes` 从右往左读，
$\nabla \log p_t(y \mid \mathbf{x}) = \nabla \log p_t(\mathbf{x} \mid y) - \nabla \log p_t(\mathbf{x})$，
因而无需分类器，只要一个条件得分模型
$\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t, y)$ 和一个无条件得分模型
$\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t, \varnothing)$，一个网络就能同时提供
（:numref:`subsec_diffusion-images-guided`）：

$$
\tilde{\mathbf{s}}(\mathbf{x}, t)
= \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t, \varnothing)
+ \gamma \left[ \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t, y)
- \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t, \varnothing) \right],
$$
:eqlabel:`eq_mdl-cfg`

等价地 $(1 - \gamma)\, \mathbf{s}_\varnothing + \gamma\, \mathbf{s}_y$，当 $\gamma > 1$
时它向条件得分之外外推。

一个事实限制了 $\gamma > 1$ 的解释。倾斜密度 $\tilde p_t$ 一般不是*任何*干净分布的加噪边缘。边缘 $p_t$
是 $\sqrt{\bar\alpha_t}\, \mathbf{x}_0$ 加上尺度 $\sigma_t$
噪声后的分布，因此由曲率界 :eqref:`eq_mdl-noised-curvature`，
$-\nabla^2 \log p_t$ 的特征值没有一个超过 $1/\sigma_t^2$，无论数据如何。把分类器升到 $\gamma$
次幂增加了曲率，大部分增加在两类之间。对混合分布，一旦
$\gamma > 1 + v_0 v_t/(\sigma_t^2 m^2)$，该处就违反这个界，其中
$v_t = \bar\alpha_t v_0 + \sigma_t^2$ 是加噪类别的方差
（练习
:exref:`ex_mdl-score-matching-diffusion-flow-guided-marginals`）。这个阈值在噪声最大的水平上是
$1.0625$，在 $t = 100$ 处是 $1.09$。$\gamma = 3$ 时该界只在千来个水平中的大约十个上成立，都是噪声最小的那些；$\gamma = 10$
时更少。

为什么要在意？如果那些倾斜密度是某一个干净分布的加噪边缘，在它们的得分上运行的逆向链就会终结在那个分布上，正如它对 $p$
做的那样。它们不是，所以没有什么预先告诉我们被引导的链会在哪里结束。让我们看看。我们在精确得分上运行
:numref:`sec_mdl-ddpm-discretized-sde` 的祖先链：混合分布的无条件得分和类别条件得分——单个高斯
$\mathcal{N}(\sqrt{\bar\alpha_t}\, m,\ v_t)$ 的得分——按 :eqref:`eq_mdl-cfg`
以 $\gamma \in \{1, 3, 10\}$ 组合。

```{.python .input #mdl-score-matching-diffusion-flow-guidance-steering-with-bayes-rule}
def cfg_sample(gamma, n=8000):                          # ancestral chain with the guided score
    xt = rng.standard_normal(n)
    for t in range(N - 1, -1, -1):
        a, b = alpha_bar[t], beta[t]
        v = a * v0 + 1 - a                              # noised component variance
        s_uncond = mixture_score(xt, v, (-np.sqrt(a) * m, np.sqrt(a) * m))
        s_cond = (np.sqrt(a) * m - xt) / v              # class y = the right mode
        xt = (xt + b * ((1 - gamma) * s_uncond + gamma * s_cond)) / np.sqrt(1 - b)
        if t > 0:
            xt = xt + np.sqrt(b) * rng.standard_normal(n)
    return xt
for gamma in (1.0, 3.0, 10.0):
    xs = cfg_sample(gamma)
    print(f'gamma = {gamma:4.1f}: mass right of 0 {(xs > 0).mean():.3f}, '
          f'mean {xs.mean():.3f}, std {xs.std():.3f}')
print(f'exact conditional: mean {m:.3f}, std {np.sqrt(v0):.3f}')
```

$\gamma = 1$ 时链重现了该类别：所有质量都位于零的右边，而无条件混合只把一半放在那里，均值和标准差与精确的 $0.970$
和 $0.243$ 相差约 $0.01$ 以内。$\gamma = 3$ 和 $10$
时已经没有质量可以在众数间移动了，于是引导移动众数本身，移到约 $1.03$，再移到 $1.07$
与 $1.08$ 之间，远离类别边界。宽度几乎不变，保持在 $0.24$ 的约 $5\%$ 以内。

这正是那个被打破的界显露之处。在干净水平上两类相距八个标准差，分类器是确定的，所以那里的倾斜密度就是类别本身，均值 $0.970$ 对每个
$\gamma$ 都一样。跟随一个前向过程的各条边缘的链会终结在其上。而我们的链在 $\gamma = 3$ 和 $10$
时终结在它右侧约 $0.06$ 和 $0.1$ 处，因为它所跟随得分的那些密度并不属于同一个过程。偏移产生在中间水平，那里加噪的类别互相重叠
（练习
:exref:`ex_mdl-score-matching-diffusion-flow-guidance-levels`）。因此 $\gamma > 1$
的引导把样本推离另一个类别，越过类别本身所在之处。单一高斯众数的类别没有多少多样性可损失；在图像上损失是可测的
（:numref:`subsec_diffusion-images-guided`）。

无论引导与否，本节的每个采样器都要对得分求值多次，因为它的路径是弯曲的。高斯推论表明即使最简单的数据也在 DDIM
的时钟里使路径弯曲。我们采用前向过程是为它的高斯核，却从未问过它的路径是否容易跟随。从噪声到数据的哪些路径是直的？

## 小结

得分不需要归一化常数，而对加噪数据，它是每个训练对都已知的目标
$-\boldsymbol{\epsilon}/\sigma$
的条件均值。因此带噪对上的最小二乘仅凭样本就能学出它，而且其损失终止于后验方差的下限，而不是零。单个噪声水平是不够的：远离数据处拟合是任意的，而且
Langevin 动力学保持起点的比例，在一个只占五分之一质量的众数里留下几乎一半的样本。有了前向过程每个水平上的得分，两个最著名的采样器不过是我们已有方程的离散化。DDPM
是在离散时刻观测的方差保持 SDE，损失为以 $\sigma_t^2$
加权的去噪得分匹配。DDIM 是概率流 ODE 在坐标 $(\bar\sigma, \bar{\mathbf{x}})$
下的欧拉法，对点质量精确，对高斯数据过度收缩。在每个水平上都用最小二乘拟合的得分运行时，DDIM
返回了单个水平无法恢复的权重 $0.8$ 和 $0.2$。引导是得分上的贝叶斯法则，而 $\gamma > 1$
时它跟随的密度弯曲得比任何加噪密度都厉害。

## 练习

1. [code] **Langevin 离散化偏差。** 对高斯目标
   $p = \mathcal{N}(0, v)$，:eqref:`eq_mdl-langevin` 的 Langevin
   采样器在步长 $h$ 下是线性递推
   $x \leftarrow (1 - \tfrac{h}{2v})\, x + \sqrt{h}\, \xi$。
    1. 找出递推有平稳分布的步长范围，计算其方差，并把偏差展开到 $h$ 的一阶。
    1. 把定义 `langevin` 的单元中混合分布的每个众数当作 $v = 0.25$
       的独立高斯，预测 $h \in \{0.01, 0.1, 0.25, 0.5\}$ 时的平稳
       $\mathbb{E}[X^2]$。把每个预测的偏差与来自 10,000 条链的估计的蒙特卡洛标准误差比较。然后对每个步长从
       `warm` 的初始点 `rng.normal(0.0, 3.0, 10000)` 出发运行 `langevin`
       2,000 步。实验从哪个步长起能分辨出偏差？
    1. Metropolis 调整的 Langevin 算法 :cite:`Roberts.Tweedie.1996`
       用一个需要密度比 $p(\mathbf{x}') / p(\mathbf{x})$
       的接受–拒绝检验消除偏差。为什么只有训练得分网络
       $\mathbf{s}_{\boldsymbol{\theta}}$ 的采样器无法直接应用这个检验？
   :exlabel:`ex_mdl-score-matching-diffusion-flow-langevin-stationarity`

1. [code] **从单个众数中退火。** 在定义 `langevin`
   的单元中，从 $0.8\, \mathcal{N}(-2, 0.5^2) + 0.2\, \mathcal{N}(2, 0.5^2)$
   的某个众数出发的链留在原地，而宽广起点把几乎一半的质量留在右边。退火 Langevin
   动力学先在平滑密度 $p_\sigma$
   上运行采样器——这里是分量方差为 $0.25 + \sigma^2$
   的混合分布——沿递减的噪声水平序列 $\sigma = 2, 1, 0.5, 0.25, 0.1, 0$。
    1. 等权重时，$\sigma \ge 1.94$ 的 $p_\sigma$ 没有谷，正如正文所发现。权重为 $0.8$
       和 $0.2$ 时谷更早关闭。在细网格上数 `mixture_score` 在
       `ws=(0.8, 0.2)` 下的符号变化，找出没有谷的最小 $\sigma$。序列中哪些水平没有谷？
    1. 在序列的每个水平上运行 $300$ 步 `langevin`，把分量方差 $0.25 + \sigma^2$
       作为 `var` 传入，对从 $-2$ 出发的 10,000 条链和从 $+2$
       出发的 10,000 条链各做一次。一次用固定步长 $h = 0.01$，一次用
       $h = 0.04\, (0.25 + \sigma^2)$（它在 $\sigma = 0$ 时等于 $0.01$）。报告四次运行结束时
       $X > 0$ 的链的比例。哪种步长规则遗忘了起点？其比例接近目标 $0.2$
       但未达到。计算每个水平上 $p_\sigma$ 在零右边的质量，并说明比例是在哪个水平上确定的。
    1. :citet:`song2019generative` 把每个水平的步长按 $\sigma^2$
       缩放。用练习
       :exref:`ex_mdl-score-matching-diffusion-flow-langevin-stationarity`
       中线性递推的收缩因子解释为什么固定步长在大的噪声水平上失败。
   :exlabel:`ex_mdl-score-matching-diffusion-flow-annealing`

1. [code] **贝叶斯风险下限。** ● 拟合 `w_ls`
   的单元打印拟合和精确得分的均方误差——都是对同一 16,384 个带噪对的平均——以及数值积分得到的总体下限。
    1. 正文从引理（取 $\mathbf{v} = \mathbf{0}$）得到下限
       :eqref:`eq_mdl-dsm-floor`，即回归的贝叶斯风险。用 Tweedie 公式
       :eqref:`eq_mdl-tweedie` 证明它也等于
       $\mathbb{E}\, \operatorname{tr} \textrm{Cov}[\mathbf{x} \mid \tilde{\mathbf{x}}] / \sigma^4$，
       并对 $\mathbf{x} \sim \mathcal{N}(\mathbf{0}, v \mathbf{I})$
       验证两个表达式一致。对密度光滑的数据，$\sigma \to 0$ 时下限如何？对 $n$
       个互异点的训练集呢？该极限下训练集的最优去噪器返回什么？
    1. 打印出的精确得分平均值不是下限。用两种方式计算其标准误差：把 16,384
       个逐对平方误差当作独立来算，以及把每个干净点的四个带噪副本上的 4,096
       个平均来算。为什么两者不同，哪一个与正文打印的 `errs.std()`（二十次新抽取上的标准差）一致？打印值与总体下限一致吗？然后解释为什么在同一批对上求值的拟合与精确得分彼此之差远小于这个标准误差。
   :exlabel:`ex_mdl-score-matching-diffusion-flow-bayes-risk-floor`

1. **各噪声水平上的加权。** ● 考虑线性调度
   $\beta(t) = \beta_{\min} + t\, (\beta_{\max} - \beta_{\min})$（在 $[0, 1]$ 上）的
   VP-SDE，$\beta_{\min} = 0.1$、$\beta_{\max} = 20$，于是
   $\bar{\alpha}(t) = \exp\big(-\beta_{\min} t - \tfrac12 (\beta_{\max} - \beta_{\min}) t^2\big)$，
   $\sigma_t^2 = 1 - \bar{\alpha}(t)$。设 $\mathbb{R}^d$
   中的数据有光滑密度，并设 $\mathbb{E} \| \nabla \log p_t \|^2$ 在 $t \to 0$
   时保持有界。记 $R(t)$ 为噪声条件 DSM 损失 :eqref:`eq_mdl-ncsm-loss` 在水平 $t$
   处的贝叶斯风险，即把 :eqref:`eq_mdl-dsm-floor` 中的 $\sigma$ 换成 $\sigma_t$。
    1. 证明当 $t \to 0$ 时 $R(t) \approx d / (\beta_{\min} t)$。
    1. 求 $w(t)\, R(t)$ 在 $t \to 0$ 时的行为：对 $w = 1$、DDPM 加权
       $w = \sigma_t^2$、以及似然加权 $w = g^2 = \beta(t)$。对哪些加权
       $\int_0^1 w(t)\, R(t)\, dt$ 有限？每种加权强调哪些噪声水平？
    1. 训练从 $[\varepsilon, 1]$ 均匀抽取 $t$。对似然加权，证明此抽取下
       $w(t)\, R(t)$ 的二阶矩以 $1/\varepsilon$ 增长。
       :citet:`Song.Durkan.Murray.ea.2021`（第 5.1 节）改为从 $[\varepsilon, 1]$
       上正比于 $\beta(t) / \sigma_t^2$ 的密度抽取 $t$，并把抽到的水平上的 DSM
       项乘以 $c\, \sigma_t^2$，其中常数
       $c = \tfrac{1}{1 - \varepsilon} \int_\varepsilon^1 \beta(r) / \sigma_r^2\, dr$。
       证明这个估计对似然加权的损失是无偏的，且其在最优解处的值
       $c\, \sigma_t^2\, R(t)$ 在 $t \to 0$ 时保持有界。
   :exlabel:`ex_mdl-score-matching-diffusion-flow-weightings`

1. [code] **按噪声水平引导。** ● 在定义 `cfg_sample` 的单元中，把 $\gamma$ 从 $1$
   提到 $10$ 把被引导样本的均值从约 $0.97$ 移到 $1.07$ 与 $1.08$ 之间。
    1. 正文声称在干净水平上倾斜密度就是类别本身。请验证。在链的最后一个水平（`cfg_sample`
       中的 $t = 0$）上，右众数的类别后验是 $x$
       的逻辑斯蒂函数。写出它，并用数值积分计算该水平上正比于
       $p_t(x)\, p_t(y \mid x)^{\gamma}$ 的倾斜密度在
       $\gamma \in \{1, 3, 10\}$ 时的均值。每个均值离 $m$ 多远？打印出的均值离多远？
    1. 修改 `cfg_sample`，使它只在步 $t \ge 500$、只在 $200 \le t < 500$、或只在
       $t < 200$ 上用 $\gamma = 10$，其余步上用 $\gamma = 1$。哪一段噪声水平产生偏移？把答案与两个加噪类别的分离度
       $\sqrt{\bar{\alpha}_t}\, m / \sqrt{v_t}$ 联系起来，其中 $m$ 与 $v_0$
       是变量 `m` 和 `v0`，$v_t = \bar{\alpha}_t\, v_0 + 1 - \bar{\alpha}_t$ 是
       `cfg_sample` 中的变量 `v`。
    1. :citet:`Kynkaanniemi.Aittala.Karras.ea.2024` 在图像模型上发现：引导在高噪声水平有害，在低噪声水平基本不必要，在两者之间有益。这个模式中哪些部分被一维例子重现了，哪些是它无法表现的？
   :exlabel:`ex_mdl-score-matching-diffusion-flow-guidance-levels`

1. **被引导的密度与加噪边缘。** ● 取 $\gamma > 1$ 的被引导场
   :eqref:`eq_mdl-cfg` 是倾斜密度
   $\tilde{p}_t(\mathbf{x}) \propto p_t(\mathbf{x})\, p_t(y \mid \mathbf{x})^{\gamma}$
   的得分。若一个密度是某个干净分布加噪后水平 $t$
   处的边缘分布——即它是 $\sqrt{\bar{\alpha}_t}\, \mathbf{x}_0 + \sigma_t \boldsymbol{\epsilon}$（其中
   $\sigma_t^2 = 1 - \bar{\alpha}_t$）的分布——就称它为水平 $t$ 的加噪边缘。
    1. 对干净变量 $\sqrt{\bar{\alpha}_t}\, \mathbf{x}_0$ 应用
       :eqref:`eq_mdl-noised-curvature`，证明加噪边缘 $p_t$ 满足

       $$\nabla^2 \log p_t(\mathbf{x}) = -\frac{\mathbf{I}}{\sigma_t^2} + \frac{\bar{\alpha}_t}{\sigma_t^4} \textrm{Cov}\left[ \mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x} \right].$$

       由此得出：无论干净分布如何，$-\nabla^2 \log p_t$ 的特征值没有一个超过
       $1 / \sigma_t^2$。
    1. 在 `cfg_sample` 中，两个加噪类别是
       $\mathcal{N}(\pm \sqrt{\bar{\alpha}_t}\, m, v_t)$，其中 $m$ 与 $v_0$
       是变量 `m` 和 `v0`，$v_t = \bar{\alpha}_t\, v_0 + \sigma_t^2$
       是加噪分量方差。标签 $y$ 指右边的类。证明
       $-(\log \tilde{p}_t)''(x) = 1/v_t + (\gamma - 1)\, a_t^2\, \varsigma(a_t x)\, (1 - \varsigma(a_t x))$，
       其中 $a_t = 2 \sqrt{\bar{\alpha}_t}\, m / v_t$，
       $\varsigma(u) = 1 / (1 + e^{-u})$ 是逻辑斯蒂函数。
    1. 求使 $\tilde{p}_t$ 在某个 $x$ 处违反 (a) 的界的最小 $\gamma$。在
       `alpha_bar` 的水平 $t = 0$、$100$、$500$
       处求值，并求 $t \to N$ 时的极限。这些值对 $\gamma = 3$
       时 `cfg_sample` 的链所跟随的密度说明什么？
   :exlabel:`ex_mdl-score-matching-diffusion-flow-guided-marginals`

1. **得分误差与似然。** ●● 在似然加权 $w = g^2$
   下，总体得分损失界定从数据到模型的 Kullback–Leibler 散度，依据
   :citet:`Song.Durkan.Murray.ea.2021` 的定理 1。该论文用路径测度证明这个界；本题沿
   :citet:`Lu.Zheng.Bao.ea.2022` 从 :numref:`sec_mdl-fokker-planck` 的
   Fokker–Planck 方程推导它——他们对 SDE（其命题 C.1）和概率流 ODE（其定理 3.1）走的都是这条路。设前向 SDE
   $d\mathbf{x} = \mathbf{f}(\mathbf{x}, t)\, dt + g(t)\, d\mathbf{W}$ 在 $[0, T]$
   上有边缘 $p_t$。在逆时 $\bar t = T - t$ 中，精确的逆过程与模型分别是

   $$\begin{aligned}d\mathbf{x} &= \left[ -\mathbf{f} + g^2\, \nabla \log p_t \right] d\bar t + g\, d\mathbf{B}_{\bar t}, \\ d\mathbf{x} &= \left[ -\mathbf{f} + g^2\, \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t) \right] d\bar t + g\, d\mathbf{B}_{\bar t},\end{aligned}$$

   在 $t = T - \bar t$ 处求值。前者的边缘是 $p_t$；后者从 $\bar t = 0$
   处的先验 $\pi$ 出发，边缘为 $q_t$。设所有密度都光滑、正，且衰减得足够快使每次分部积分都成立。
    1. 把两个 Fokker–Planck 方程在 $\bar t$ 中写成
       $\partial_{\bar t} \rho = -\nabla \cdot (\rho\, \mathbf{u})$
       的形式，并确定速度 $\mathbf{u}_p$ 和 $\mathbf{u}_q$。
    1. 证明
       $\frac{d}{d\bar t} D_{\textrm{KL}}(p_t \,\|\, q_t) = \mathbb{E}_{p_t}\left[ (\mathbf{u}_p - \mathbf{u}_q)^\top \nabla \log (p_t / q_t) \right]$。
    1. 把右边用
       $\tfrac12 g^2\, \mathbb{E}_{p_t} \| \mathbf{s}_{\boldsymbol{\theta}} - \nabla \log p_t \|^2$
       界住，对 $\bar t$ 积分，得到

       $$\begin{aligned}D_{\textrm{KL}}(p_0 \,\|\, q_0) &\le D_{\textrm{KL}}(p_T \,\|\, \pi) \\ &\quad + \frac12 \int_0^T g(t)^2\, \mathbb{E}_{p_t} \left\| \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t) - \nabla \log p_t(\mathbf{x}) \right\|^2 dt.\end{aligned}$$

       对 $q_t$ 的什么条件使导数的界是紧的？
    1. 对概率流 ODE、把得分换成
       $\mathbf{s}_{\boldsymbol{\theta}}$，重复 (a) 和 (b)。哪个使 (c)
       成为可能的项消失了？为什么单凭得分损失不再界定
       $D_{\textrm{KL}}(p_0 \,\|\, q_0)$？
   :exlabel:`ex_mdl-score-matching-diffusion-flow-likelihood-bound`

1. [extended] **学到的噪声预测。** ●● 定义 `fit_eps`
   的单元用 17 个固定特征、在 $50$ 个水平上分别拟合来学习噪声预测。扩散模型对所有水平只用一个网络。请为同样的数据——不对称标准化混合分布的抽取
   `draw(size)`——在 DDPM 调度 `beta` 与 `alpha_bar`
   下构造这个网络。
    1. 在你所用框架的 tab 中，训练一个噪声预测网络
       $\epsilon_{\boldsymbol{\theta}}(x_t, t)$，输入为 $(x_t, t/1000)$，两层各
       $64$ 个 tanh 单元的隐藏层，用 Adam、学习率
       $3\times10^{-3}$、共 4,000 步、每批 $256$
       个新抽取，$t$ 在 1,000 个水平上均匀分布，损失为简单损失。在若干水平 $t$ 上，对 $p_t$
       的样本计算它相对精确噪声预测
       `eps_hat(xt, a, ws)` 的均方根误差；对正文在相应水平上拟合的特征模型做同样的计算。每种误差在哪里最大？
    1. 用 `ddim` 从噪声 `z` 以 $K = 10$ 和 $K = 50$
       采样，并用 :numref:`sec_mdl-ddpm-discretized-sde` 的祖先步——即 `cfg_sample`
       的循环、把引导得分换成网络的得分——采样。把每组样本与 `x_exact`、`x_fit`、`x_true`
       按轻众数的质量、两个众数的宽度和 `ks` 比较。哪个采样器对 (a)
       的误差最敏感？误差从该采样器的哪一步进入？
    1. 用对应于 $w = 1$ 和似然加权 $w = \beta$
       的逐水平权重重新训练，即把水平 $t$ 上的噪声损失乘以
       $w(t) / (1 - \bar{\alpha}_t)$，并重复 (a) 和 (b)。练习
       :exref:`ex_mdl-score-matching-diffusion-flow-weightings`
       预测了每种加权服务于哪些水平：误差与之一致吗？

   最终交付物是一张表，列出每种加权和采样器下 (b) 的统计量，外加一幅 (a)
   的误差对 $t$ 的图。
   :exlabel:`ex_mdl-score-matching-diffusion-flow-learned-noise`

[讨论](https://d2l.discourse.group/t/36840)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §38.6]{.kicker}

去噪得分匹配与基于得分的扩散模型<br>**Hyvärinen 与 Vincent 定理 · Tweedie 公式 · Langevin 混合 · DDPM 与 DDIM · 无分类器引导**
:::
:::

::: {.slide title="如何学习一个我们无法求值的得分场？"}
[Motivation]{.kicker}

两个生成性逆过程——Anderson 的逆时 SDE 与概率流 ODE——都只需要一个未知量：加噪数据分布的得分 $\nabla_{\mathbf{x}}\log p_t(\mathbf{x})$。

- **最大似然为何在基于能量的模型上卡住：** 参数化灵活密度 $p_{\boldsymbol{\theta}}(\mathbf{x}) = \frac{e^{-E_{\boldsymbol{\theta}}(\mathbf{x})}}{Z_{\boldsymbol{\theta}}}$ 需要归一化常数 $Z_{\boldsymbol{\theta}} = \int_{\mathbb{R}^d} e^{-E_{\boldsymbol{\theta}}(\mathbf{x})}\,d\mathbf{x}$，它在高维中不可行。
- **得分消除归一化因子：** 对 **状态 $\mathbf{x}$** 求导 $\log p_{\boldsymbol{\theta}}(\mathbf{x})$ 使 $\log Z_{\boldsymbol{\theta}}$ 消失：
  $$\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) = \nabla_{\mathbf{x}}\log p_{\boldsymbol{\theta}}(\mathbf{x}) = -\nabla_{\mathbf{x}}E_{\boldsymbol{\theta}}(\mathbf{x})$$
- **训练悖论：** 我们想极小化**显式得分匹配（ESM）**目标 $J_{\text{ESM}}(\boldsymbol{\theta}) = \frac{1}{2}\mathbb{E}_{\mathbf{x}\sim p}\big[\|\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) - \nabla\log p(\mathbf{x})\|^2\big]$，但只有 $n = 4{,}096$ 个数据样本 $\mathbf{x}_i \sim p$，连在单个点上都无法求值 $\nabla\log p(\mathbf{x}_i)$。
:::

::: {.slide title="隐式得分匹配：分部积分"}
[Hyvärinen's Identity (2005)]{.kicker}

把 $J_{\text{ESM}}(\boldsymbol{\theta})$ 中的平方展开，并对交叉项 $-\int \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) \cdot (\nabla\log p(\mathbf{x}))\,p(\mathbf{x})\,d\mathbf{x} = -\int \mathbf{s}_{\boldsymbol{\theta}} \cdot \nabla p\,d\mathbf{x}$ 分部积分，就把导数从未知数据密度 $p$ 移到了网络 $\mathbf{s}_{\boldsymbol{\theta}}$ 上：

$$J_{\text{ESM}}(\boldsymbol{\theta}) = \mathbb{E}_{\mathbf{x} \sim p}\!\left[\frac{1}{2}\|\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x})\|^2 + \nabla \cdot \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x})\right] + C, \qquad C = \frac{1}{2}\mathbb{E}_p\|\nabla\log p(\mathbf{x})\|^2$$

- **几何机制：** 极小化 $\nabla \cdot \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) < 0$ 在观测数据样本处制造一个向内的**汇**（$\nabla\cdot\mathbf{s}_{\boldsymbol{\theta}}$ 为负），而二次惩罚 $\frac{1}{2}\|\mathbf{s}_{\boldsymbol{\theta}}\|^2$ 阻止汇变得无限陡。
- **计算瓶颈：** 求散度 $\nabla \cdot \mathbf{s}_{\boldsymbol{\theta}} = \operatorname{tr}(\partial\mathbf{s}_{\boldsymbol{\theta}}/\partial\mathbf{x})$ 需要每个训练样本 $d$ 次反向传播（每幅图像数百万次）。
:::

::: {.slide title="在一维高斯上验证隐式得分匹配"}
[Sanity Check]{.kicker}

对数据 $x \sim \mathcal{N}(0, v)$ 和线性得分模型 $s_w(x) = -x/w$，隐式目标为 $J(w) = \mathbb{E}[\frac{1}{2}s_w^2 + s_w'] = \frac{v}{2w^2} - \frac{1}{w}$，其导数 $-\frac{v}{w^3} + \frac{1}{w^2} = 0$ 仅凭样本就恢复了 $w = v$：

@!mdl-score-matching-diffusion-flow-a-normalizer-free-objective
:::

::: {.slide title="回归引理：最小二乘拟合 E[Y | X]"}
[Foundational Identity]{.kicker}

::: {.cols .vc}
::: {.col}
对任意一对 $(X, Y)$，记条件期望 $\mathbf{m}(X) = \mathbb{E}[Y \mid X]$，塔规则消去交叉项：

$$\mathbb{E}\!\left[\|\mathbf{v}(X) - Y\|^2\right] = \mathbb{E}\!\left[\|\mathbf{v}(X) - \mathbf{m}(X)\|^2\right] + \mathbb{E}\!\left[\|Y - \mathbf{m}(X)\|^2\right]$$

- **无迹推论：** 把 $\mathbf{v}(X)$ 回归到带噪声的逐样本目标 $Y$，与回归到不可行的条件均值 $\mathbf{m}(X) = \mathbb{E}[Y \mid X]$，具有**完全相同的梯度和极小值点**。
:::

::: {.col .fig}
@fig:ch38-dyn-regression-lemma-floor
:::
:::
:::

::: {.slide title="去噪得分匹配与 Vincent 定理"}
[Trace-Free Score Learning]{.kicker}

用尺度 $\sigma$ 的高斯噪声扰动每个干净样本 $\mathbf{x} \sim p$：$\tilde{\mathbf{x}} = \mathbf{x} + \sigma\boldsymbol{\epsilon}$（$\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$），于是 $p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}) = \mathcal{N}(\tilde{\mathbf{x}}; \mathbf{x}, \sigma^2\mathbf{I})$。虽然边缘得分 $\nabla\log p_\sigma(\tilde{\mathbf{x}})$ 未知，**条件得分**却对每个训练对都有闭式：

$$\nabla_{\tilde{\mathbf{x}}}\log p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}) = \frac{\mathbf{x} - \tilde{\mathbf{x}}}{\sigma^2} = -\frac{\boldsymbol{\epsilon}}{\sigma}$$

- **Vincent 恒等式（边缘得分 = 条件得分的后验均值）：** 由贝叶斯法则，
  $$\mathbb{E}\!\left[\nabla_{\tilde{\mathbf{x}}}\log p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}) \,\middle|\, \tilde{\mathbf{x}}\right] = \int \frac{\nabla_{\tilde{\mathbf{x}}}p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})}{p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})}\frac{p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})p(\mathbf{x})}{p_\sigma(\tilde{\mathbf{x}})}\,d\mathbf{x} = \frac{\nabla_{\tilde{\mathbf{x}}}\int p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})p(\mathbf{x})\,d\mathbf{x}}{p_\sigma(\tilde{\mathbf{x}})} = \nabla_{\tilde{\mathbf{x}}}\log p_\sigma(\tilde{\mathbf{x}})$$
- **定理（Vincent, 2011）：** 由回归引理，**去噪得分匹配（DSM）**损失
  $$J_{\text{DSM}}(\boldsymbol{\theta}) = \frac{1}{2}\mathbb{E}_{\mathbf{x}, \boldsymbol{\epsilon}}\!\left[\left\|\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x} + \sigma\boldsymbol{\epsilon}) + \frac{\boldsymbol{\epsilon}}{\sigma}\right\|^2\right] = \frac{1}{2}\mathbb{E}_{\tilde{\mathbf{x}} \sim p_\sigma}\!\left[\left\|\mathbf{s}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}}) - \nabla\log p_\sigma(\tilde{\mathbf{x}})\right\|^2\right] + C$$
  以**零雅可比迹**的普通最小二乘学习 $\nabla\log p_\sigma$。
:::

::: {.slide title="Tweedie 公式与非零 DSM 损失下限"}
[Optimal Denoising]{.kicker}

把 Vincent 恒等式 $\nabla\log p_\sigma(\tilde{\mathbf{x}}) = \mathbb{E}\!\left[\frac{\mathbf{x} - \tilde{\mathbf{x}}}{\sigma^2} \,\middle|\, \tilde{\mathbf{x}}\right]$ 重排，得到 MMSE 干净点估计器 $\hat{\mathbf{x}}_0(\tilde{\mathbf{x}}) = \mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}]$ 的 **Tweedie 公式**：

::: {.cols .vc}
::: {.col}
- **Tweedie 公式：**
  $$\mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}] = \tilde{\mathbf{x}} + \sigma^2\,\nabla_{\tilde{\mathbf{x}}}\log p_\sigma(\tilde{\mathbf{x}})$$
- **噪声预测（$\boldsymbol{\epsilon}_{\boldsymbol{\theta}}$）：** 把 $\mathbf{s}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}}) = -\boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}})/\sigma$ 参数化，使得分匹配等同于预测所加的噪声 $\boldsymbol{\epsilon}$。
- **不可约 DSM 损失下限（$2J_{\text{DSM}}^\star$）：** 在回归引理中取 $\mathbf{v} = \mathbf{0}$ 得：
  $$\mathbb{E}\!\left[\left\|-\frac{\boldsymbol{\epsilon}}{\sigma} - \nabla\log p_\sigma(\tilde{\mathbf{x}})\right\|^2\right] = \frac{d}{\sigma^2} - \mathbb{E}_{p_\sigma}\|\nabla\log p_\sigma\|^2$$
:::

::: {.col .fig}
![](../img/mdl-dyn-tweedie.svg)
:::
:::
:::

::: {.slide title="验证 DSM 下限与曲率界"}
[Gaussian Check & Curvature]{.kicker}

对高斯数据 $x \sim \mathcal{N}(0, v)$，取 $v = 1$、噪声 $\sigma = 0.5$，加噪边缘为 $p_\sigma = \mathcal{N}(0, 1.25)$，Tweedie 最优去噪器收缩 $\frac{v}{v+\sigma^2}\tilde{x} = 0.8\,\tilde{x}$，不可约 MSE 下限为 $\frac{1}{\sigma^2} - \frac{1}{v+\sigma^2} = 4 - 0.8 = 3.2 > 0$：

@!mdl-score-matching-diffusion-flow-denoising-score-matching

::: {.d2l-note .rule}
**任何加噪密度的曲率界：** 对 Tweedie 公式再对 $\tilde{\mathbf{x}}$ 求一次导即证：
$$\nabla^2\log p_\sigma(\tilde{\mathbf{x}}) = -\frac{\mathbf{I}}{\sigma^2} + \frac{1}{\sigma^4}\operatorname{Cov}[\mathbf{x} \mid \tilde{\mathbf{x}}] \quad \Longrightarrow \quad -\nabla^2\log p_\sigma(\tilde{\mathbf{x}}) \preceq \frac{1}{\sigma^2}\mathbf{I}$$
被 $\sigma$ 模糊的密度的峰，其弯曲程度不可能超过模糊它的那个高斯核 $\mathcal{N}(\mathbf{0}, \sigma^2\mathbf{I})$。
:::
:::

::: {.slide title="用最小二乘拟合弯曲的双峰得分"}
[1D Mixture Experiment]{.kicker}

对来自 $p = \frac{1}{2}\mathcal{N}(-2, 0.5^2) + \frac{1}{2}\mathcal{N}(2, 0.5^2)$ 的 $4{,}096$
个抽取在 $\sigma = 0.5$ 下各加噪四次（$16{,}384$ 对），用 `np.linalg.lstsq` 拟合 17
个固定基函数、目标为 $y = -\epsilon/\sigma$，恢复出精确得分 $4\tanh(4\tilde{x}) - 2\tilde{x}$：

@!score-matching-diffusion-flow-dsm-train
:::

::: {.slide title="用最小二乘拟合弯曲的双峰得分（续）"}
[1D Mixture Experiment]{.kicker}

::: {.d2l-note}
虽然目标 $-\epsilon/\sigma$ 的云以方差 $\approx 2.11$（总体下限）竖直散布，其条件均值正是精确得分曲线，而最小二乘拟合的超额风险仅 $0.01$。
:::
:::

::: {.slide title="训练对未曾落到处的外推危险"}
[Out-of-Support Variance]{.kicker}

把最小二乘拟合在 20 次独立的数据与噪声抽取上重复，揭示了单水平得分匹配的一个根本局限：

@!mdl-score-matching-diffusion-flow-a-least-squares-score-in-one-dimension-1

- **支撑内准确（$x = 1$）：** 带噪对充足之处，全部 20 次拟合都保持在真实得分 $+2.0$ 的 $\pm 0.2$ 之内。
- **远尾部任意（$x = 8$）：** 因为没有训练对落在 $|\tilde{x}| \approx 5$
  之外，回归损失在 $x = 8$ 处毫无约束——拟合得分在几十个单位的范围内剧烈摆动，甚至翻转符号（指向*背离*数据的方向）。
:::

::: {.slide title="单场采样：Langevin 动力学"}
[MCMC via the Score]{.kicker}

给定单个噪声水平上的得分场 $\nabla\log p(\mathbf{x})$，**Langevin
动力学**沿对数密度爬坡，同时注入单位布朗噪声以防坍缩到某个众数上：

$$d\mathbf{X}_t = \frac{1}{2}\nabla\log p(\mathbf{X}_t)\,dt + d\mathbf{W}_t \;\xrightarrow{\text{Euler–Maruyama, step } h}\; \mathbf{x}_{k+1} = \mathbf{x}_k + \frac{h}{2}\mathbf{s}(\mathbf{x}_k) + \sqrt{h}\,\boldsymbol{\xi}_k$$

- **命题（$p$ 是平稳分布）：** 把漂移 $\mathbf{b} = \frac{1}{2}\nabla\log p$、单位扩散 $g = 1$、$q_t = p$ 代入 Fokker–Planck 方程得：
  $$\partial_t q_t = -\nabla \cdot \left(\frac{1}{2}p\,\nabla\log p\right) + \frac{1}{2}\Delta p = -\frac{1}{2}\nabla\cdot(\nabla p) + \frac{1}{2}\Delta p = 0$$
- **步长方差偏差：** 在 $p = \mathcal{N}(0, v)$ 上，离散递推 $x_{k+1} = (1 - \frac{h}{2v})x_k + \sqrt{h}\xi_k$ 的平稳方差为 $V = \frac{v}{1 - h/(4v)} \approx v + \frac{h}{4}$，把真实方差高估了 $O(h)$。
:::

::: {.slide title="为什么单水平 Langevin 在多峰数据上失败"}
[The Mode-Mixing Bottleneck]{.kicker}

用不对称混合分布 $p = 0.8\,\mathcal{N}(-2, 0.5^2) + 0.2\,\mathcal{N}(2, 0.5^2)$ 的**精确得分**运行
$10{,}000$ 条 Langevin 链、每条 $2{,}000$ 步（$h = 0.01$），会发生什么？

@!score-matching-diffusion-flow-langevin

- **指数级的谷困滞：** 越过 $x = 0$ 附近的低密度谷、对抗回复拉力，需要指数级罕见的同向噪声序列（重众数的转移率为
  $0.5\%$，轻众数 $2$–$2.5\%$；混合弛豫需 $\sim 67{,}000$ 步）。
- **错误的众数比例（$0.48$ 对 $0.20$）：** 从对称的 $\mathcal{N}(0, 3^2)$
  出发的链干脆滑入最近的众数并困在那里，保持初始的 $50/50$
  比例而不是 $80/20$ 的数据权重。
:::

::: {.slide title="多尺度噪声如何解决全部三个失败"}
[Noise-Conditional Score Matching]{.kicker}

在连续统的高斯加噪水平 $\mathbf{x}_t = \alpha_t\mathbf{x}_0 + \sigma_t\boldsymbol{\epsilon}$
上训练一个以时间为条件的单一得分网络 $\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)$，治愈单水平得分匹配的全部三个缺陷：

::: {.cols .vc}
::: {.col}
1. **高噪声处没有空白区域：** 大 $\sigma_t$
   时加噪密度填满采样器出发的整个空间。
2. **没有谷的势垒（$\sigma \ge 1.94$）：** 一旦分量方差 $0.25 + \sigma^2 \ge \mu^2 = 4$，双峰的谷消失为单个单峰钟形。
3. **正确的众数比例：** 逆向采样中噪声减小时，得分在中间 $\sigma_t$
   处的分水岭按混合权重 $(0.8, 0.2)$ 精确地分配粒子。
:::

::: {.col .fig}
![](../img/mdl-dyn-noising-denoising.svg)
:::
:::
:::

::: {.slide title="噪声条件 DSM 损失与水平加权"}
[Training Across All Levels]{.kicker}

::: {.cols .vc}
::: {.col}
以权重调度 $w(t) > 0$ 把 DSM 损失在噪声水平 $t \sim \mathcal{U}[\varepsilon, T]$ 上平均：

$$\mathcal{L}(\boldsymbol{\theta}) = \frac{1}{2}\mathbb{E}_{t}\!\left[w(t)\,\mathbb{E}_{\mathbf{x}_0, \boldsymbol{\epsilon}}\!\left[\left\|\mathbf{s}_{\boldsymbol{\theta}}(\alpha_t\mathbf{x}_0 + \sigma_t\boldsymbol{\epsilon}, t) + \frac{\boldsymbol{\epsilon}}{\sigma_t}\right\|^2\right]\right]$$

- **三种权重调度：** 不加权 $w(t) = 1$ 以 $d/\sigma_t^2$ 爆炸；**DDPM
  简单加权** $w(t) = \sigma_t^2$ 把下限在所有水平上均衡到 $d = O(1)$（$\tfrac12\|\boldsymbol{\epsilon} - \boldsymbol{\epsilon}_{\boldsymbol{\theta}}\|^2$）；**似然加权**
  $w(t) = g(t)^2$ 界定逆时 SDE 的 KL。
:::

::: {.col .fig}
@fig:ch38-dyn-dsm-weight-schedules
:::
:::
:::

::: {.slide title="DDPM 是离散时间中的方差保持 SDE"}
[Connecting Discrete & Continuous]{.kicker}

**去噪扩散概率模型（DDPM）**运行一条 $N = 1000$ 步的马尔可夫链，调度 $\beta_1, \ldots, \beta_N \in [10^{-4}, 0.02]$：

$$\mathbf{x}_t = \sqrt{1 - \beta_t}\,\mathbf{x}_{t-1} + \sqrt{\beta_t}\,\boldsymbol{\epsilon}_t \quad \Longrightarrow \quad \mathbf{x}_t = \sqrt{\bar{\alpha}_t}\,\mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t}\,\boldsymbol{\epsilon}, \qquad \bar{\alpha}_t = \prod_{s=1}^t (1 - \beta_s)$$

@!score-matching-diffusion-flow-ddpm-marginal

- **精确的 VP-SDE 转移：** DDPM 的每一步都是 VP-SDE
  $d\mathbf{X} = -\frac{1}{2}\beta(s)\mathbf{X}\,ds + \sqrt{\beta(s)}\,d\mathbf{W}$
  在满足 $\int \beta(s)\,ds = -\log(1 - \beta_t) \approx \beta_t$
  的区间上的*精确*转移。
- **一次抽取跳到任意水平：** 训练从不模拟 1,000
  步链——它在 $O(1)$ 时间内直接从 $\mathbf{x}_0$ 采样 $\mathbf{x}_t$，此时噪声信号比
  $\bar{\sigma}_t = \sqrt{(1-\bar{\alpha}_t)/\bar{\alpha}_t}$ 从 $0.01$ 增长到 $157$。
:::

::: {.slide title="DDPM 简单损失与祖先逆时 SDE 采样器"}
[Noise Prediction & Sampling]{.kicker}

把得分模型通过噪声预测网络参数化 $\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) = -\boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) / \sigma_t$（$\sigma_t = \sqrt{1 - \bar{\alpha}_t}$），统一了 DDPM 训练与基于得分的 SDE 采样：

- **DDPM"预测噪声"损失：** 把 $\mathbf{s}_{\boldsymbol{\theta}} = -\boldsymbol{\epsilon}_{\boldsymbol{\theta}}/\sigma_t$ 代入权重 $w(t) = \sigma_t^2 = 1 - \bar{\alpha}_t$
  的噪声条件 DSM 损失，抵消了 $1/\sigma_t^2$ 因子：
  $$\frac{1}{2}\sigma_t^2\left\|\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) + \frac{\boldsymbol{\epsilon}}{\sigma_t}\right\|^2 = \frac{1}{2}\left\|\boldsymbol{\epsilon} - \boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)\right\|^2$$
- **祖先采样即逆向 Euler–Maruyama：** 从 $t = N$ 下行到 $1$，
  $$\mathbf{x}_{t-1} = \frac{\mathbf{x}_t + \beta_t\,\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)}{\sqrt{1 - \beta_t}} + \sqrt{\beta_t}\,\boldsymbol{\xi}_t \approx \mathbf{x}_t + \left(\frac{1}{2}\beta_t\mathbf{x}_t + \beta_t\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)\right) + \sqrt{\beta_t}\,\boldsymbol{\xi}_t$$
  在 $\beta_t$ 的一阶近似下正是 Anderson 逆时 VP-SDE 的 Euler–Maruyama
  离散化（每个生成样本 $1{,}000$ 次网络求值）。
:::

::: {.slide title="DDIM：作为前向欧拉法的快速确定性采样"}
[Skipping Levels via the PF-ODE]{.kicker}

::: {.cols .vc}
::: {.col}
**DDIM** 预测 $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sqrt{1-\bar{\alpha}_t}\boldsymbol{\epsilon}_{\boldsymbol{\theta}})/\sqrt{\bar{\alpha}_t}$ 并直接跳到更早的水平 $t' < t$。在重缩放坐标 $\bar{\mathbf{x}}_t = \mathbf{x}_t/\sqrt{\bar{\alpha}_t}$、$\bar{\sigma}_t = \sqrt{(1-\bar{\alpha}_t)/\bar{\alpha}_t}$ 下：

$$\bar{\mathbf{x}}_{t'} = \bar{\mathbf{x}}_t + (\bar{\sigma}_{t'} - \bar{\sigma}_t)\,\boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)$$

- **精确的前向欧拉步：** DDIM 是 VP 概率流 ODE $\frac{d\bar{\mathbf{x}}}{d\bar{\sigma}} = \mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t]$
  上的一阶前向欧拉，可做 20–50 次确定性跨步。
:::

::: {.col .fig}
@fig:ch38-dyn-ddpm-to-ddim-euler
:::
:::
:::

::: {.slide title="DDIM 跨步误差：点质量对高斯收缩"}
[Analyzing DDIM Truncation Error]{.kicker}

因为 DDIM 是 $\bar{\sigma}$ 时钟里的一阶欧拉求解器，其跨步误差取决于
$\hat{\boldsymbol{\epsilon}}(\mathbf{x}_t, t) = \mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t]$
沿概率流轨迹弯曲的程度：

::: {.cols .vc}
::: {.col}
- **对单个点质量精确：** 当 $p_0 = \delta_{\mathbf{x}_0}$ 时，$\hat{\boldsymbol{\epsilon}} = (\bar{\mathbf{x}} - \mathbf{x}_0)/\bar{\sigma}$
  沿精确射线为常数，所以**任意长度的 DDIM 单步都精确**。
- **对 $\mathcal{N}(\mathbf{0}, \mathbf{I})$ 数据收缩：** 精确流是恒等映射，但把 $\hat{\boldsymbol{\epsilon}} = \sqrt{1-\bar{\alpha}_t}\mathbf{x}_t$
  在一步中固定会把每个样本收缩：
  $$\sqrt{\bar{\alpha}_t\bar{\alpha}_{t'}} + \sqrt{(1-\bar{\alpha}_t)(1-\bar{\alpha}_{t'})} = \cos(\phi_t - \phi_{t'}) < 1$$
  其中 $\bar{\alpha}_t = \cos^2\phi_t$（10 步 $0.832\times$，50 步 $0.964\times$）。
:::

::: {.col .fig}
![](../img/mdl-dyn-ddim-strides.svg)
:::
:::
:::

::: {.slide title="测量 DDIM 跨步收缩与收敛"}
[10 vs. 50 vs. 999 Strides]{.kicker}

把 10、50、999（每水平一步）次等距 DDIM 跨步与精确噪声预测 $\hat{\epsilon} = -\sqrt{1-\bar{\alpha}_t}\nabla\log p_t$ 在 $\mathcal{N}(0, 1)$ 数据和标准化双峰混合分布上比较：

@!mdl-score-matching-diffusion-flow-ddim-trading-noise-for-speed

- **一阶欧拉收敛：** 从 $10$ 步增到 $50$ 步（步长细 $5\times$）把高斯收缩误差除以 $4.7$（$1 - 0.832 = 0.168 \to 1 - 0.964 = 0.036$），并把混合分布的终点间隙从约 $0.08$ 降到约 $0.015$。
:::

::: {.slide title="最小二乘得分上的 DDIM 恢复众数权重"}
[End-to-End Multi-Level Learning]{.kicker}

在 50 步 DDIM 采样器访问的 $50$
个噪声水平上分别用岭最小二乘拟合我们的 17 特征线性模型，数据为 $0.8 / 0.2$ 的不对称混合分布：

@!mdl-score-matching-diffusion-flow-denoising-diffusion-implicit-models-1

::: {.d2l-note .rule}
**多水平回归解决众数加权：** 带*精确*得分的单水平 Langevin 把 $48\%$
的样本留在轻众数中，而在*最小二乘拟合*得分上运行的 50 步 DDIM 恢复出真实的 $20\%$
轻众数质量（误差在一二个百分点以内），并且与精确得分的 DDIM 轨迹只差百分之几的 KS 距离。
:::
:::

::: {.slide title="经由贝叶斯法则的分类器与无分类器引导"}
[Conditional Steering]{.kicker}

::: {.cols .vc}
::: {.col}
由贝叶斯法则，$\nabla\log p_t(y \mid \mathbf{x}) = \mathbf{s}_y - \mathbf{s}_\varnothing$。**无分类器引导（CFG）**以引导尺度 $\gamma \ge 1$ 放大这个类别差：

$$\tilde{\mathbf{s}}_{\boldsymbol{\theta}}(\mathbf{x}, t, y) = \mathbf{s}_\varnothing + \gamma\big(\mathbf{s}_y - \mathbf{s}_\varnothing\big) = (1 - \gamma)\mathbf{s}_\varnothing + \gamma\mathbf{s}_y$$

- **被打破的曲率界（$\gamma > 1$）：** $\gamma$
  足够大时，$-\nabla^2\log\tilde{p}_t$ 超过任何真实加噪密度的普适界 $1/\sigma_t^2$，使末端的众数更尖并向外偏移。
:::

::: {.col .fig}
@fig:ch38-dyn-cfg-extrapolation
:::
:::
:::

::: {.slide title="测量高引导尺度下的众数偏移"}
[Guidance Experiment]{.kicker}

以不同引导尺度 $\gamma \in \{1, 3, 10\}$ 运行 1,000
步的祖先逆向链、导向右边的众数（$y = \mathcal{N}(+0.970, 0.243^2)$）：

@!mdl-score-matching-diffusion-flow-guidance-steering-with-bayes-rule

::: {.d2l-note}
$\gamma = 1$（精确贝叶斯法则）时，链恢复出精确的类别均值 $0.970$ 和标准差 $0.243$。$\gamma = 3$ 与
$\gamma = 10$
时，线性外推把样本推*离*对面的左众数，把末端均值向外移到 $1.03$ 和 $1.08$。
:::
:::

::: {.slide title="概念自测：得分匹配、DDIM 与引导"}
[Concept Check]{.kicker}

测试你对得分匹配与扩散采样器的理解：

1. **非零的 DSM 损失：** 你在 $d = 100$ 维数据、噪声水平 $\sigma = 0.1$
   上训练一个高容量得分网络，DSM 损失 $2J_{\text{DSM}}$ 停在 $9{,}800$
   附近。这个大损失说明欠拟合吗？
2. **Tweedie 去噪器：** 给定噪声尺度 $\sigma = 0.5$ 下的带噪观测 $\tilde{\mathbf{x}}$，且学到的得分在该点取值
   $\mathbf{s}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}}) = (+4, -2)$，MMSE 估计
   $\hat{\mathbf{x}}_0 = \mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$ 是什么？
3. **CFG 线性组合：** 在尺度 $\gamma = 7.5$
   的无分类器引导中，条件得分 $\mathbf{s}_y$ 与无条件得分 $\mathbf{s}_\varnothing$ 各占什么权重？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **不。** 由回归引理，不可约的贝叶斯风险下限是 $\frac{d}{\sigma^2} - \mathbb{E}\|\nabla\log p_\sigma\|^2 = \frac{100}{0.01} - \mathbb{E}\|\nabla\log p_\sigma\|^2 = 10{,}000 - \mathbb{E}\|\nabla\log p_\sigma\|^2$。损失 $9{,}800$ 可以是全局最优的拟合。
2. 由 Tweedie 公式，$\hat{\mathbf{x}}_0 = \tilde{\mathbf{x}} + \sigma^2 \mathbf{s}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}}) = \tilde{\mathbf{x}} + 0.25\,(4, -2) = \tilde{\mathbf{x}} + (1, -0.5)$。
3. $\tilde{\mathbf{s}} = (1 - \gamma)\mathbf{s}_\varnothing + \gamma\mathbf{s}_y = -6.5\,\mathbf{s}_\varnothing + 7.5\,\mathbf{s}_y$（一次越出 $\mathbf{s}_y$、远离 $\mathbf{s}_\varnothing$ 的线性外推）。
:::
:::

::: {.slide title="总结：得分匹配与扩散采样器"}
[Key Takeaways]{.kicker}

| 方法 / 定理 | 数学公式 | 作用与实践特征 |
| :--- | :--- | :--- |
| **Hyvärinen 恒等式（ISM）** | $\mathbb{E}_p\big[\frac{1}{2}\|\mathbf{s}_{\boldsymbol{\theta}}\|^2 + \nabla\cdot\mathbf{s}_{\boldsymbol{\theta}}\big] + C$ | 消去未知的 $\nabla\log p$，但为求 $\nabla\cdot\mathbf{s}_{\boldsymbol{\theta}}$ 需 $O(d)$ 次反向传播 |
| **Vincent 定理（DSM）** | $\frac{1}{2}\mathbb{E}_{\mathbf{x}_0, \boldsymbol{\epsilon}}\big\|\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) + \boldsymbol{\epsilon}/\sigma_t\big\|^2$ | 无迹地回归到 $-\boldsymbol{\epsilon}/\sigma_t$；最优下限为 $\frac{d}{\sigma_t^2} - \mathbb{E}\|\nabla\log p_t\|^2$ |
| **Tweedie 公式** | $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}] = \tilde{\mathbf{x}} + \sigma^2\nabla\log p_\sigma(\tilde{\mathbf{x}})$ | 把任何得分或噪声预测器转换为 MMSE 干净点去噪器 |
| **DDPM 前向与损失** | $\mathbf{x}_t = \sqrt{\bar{\alpha}_t}\mathbf{x}_0 + \sqrt{1-\bar{\alpha}_t}\boldsymbol{\epsilon}$，$w(t) = \sigma_t^2$ | 精确的离散 VP-SDE 转移；$\sigma_t^2$ 权重抵消 $1/\sigma_t^2$ 下限 |
| **DDIM 确定性跨步** | $\bar{\mathbf{x}}_{t'} = \bar{\mathbf{x}}_t + (\bar{\sigma}_{t'} - \bar{\sigma}_t)\boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)$ | VP 概率流 ODE 在 $(\bar{\sigma}, \bar{\mathbf{x}})$ 坐标下的前向欧拉 |
| **无分类器引导** | $\tilde{\mathbf{s}} = (1 - \gamma)\mathbf{s}_\varnothing + \gamma\mathbf{s}_y$ | 经贝叶斯法则放大类别方向；$\gamma > 1$ 打破 $1/\sigma_t^2$ 曲率界 |
:::
