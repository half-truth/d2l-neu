# Adaptive Methods
:label:`sec_mdl-adaptive-stochastic-methods`

本书中的 transformer，与大多数大型神经网络一样，都是用 Adam 或其变体 AdamW
(:numref:`sec_adamw`) 而非普通的随机梯度下降来训练的。一个主要原因在于步长。
:numref:`sec_mdl-stochastic-gradient-methods` 的方法对每个坐标施加同一个步长，
只随时间调整它。然而现代网络拥有 $10^7$ 到 $10^{11}$ 个参数，其曲率相差数个
数量级且事先未知。当所有坐标共享一个步长时，最陡的方向限制了步长，而平坦的
方向几乎不动。本节要问的是：优化器如何仅凭梯度为每个坐标选择单独的步长——
以及这一策略在何处失效。

我们用贯穿全节的例子来说明利害关系。考虑从 $(1, 1)$ 出发的狭窄山谷
$f(\mathbf{x}) = \tfrac12\bigl(x_1^2 + 1000\, x_2^2\bigr)$。采用最优单一折减
步长的梯度下降，$\eta = 2/1001$，需要 6,160 步才能把 $f$ 压到 $10^{-8}$ 以下，
因为小到足以保持 $x_2$ 稳定的步长对 $x_1$ 来说小了千倍。
:numref:`sec_mdl-gradient-based-optimization` 中的重球法（heavy-ball）在每个
新步上叠加前一步的一部分，把它缩短为 296 步。（两个计数都略低于那里给出的
$6{,}908$ 和 $315$ 步，因为那一节以到极小点的距离为停止条件，而本节以 $f$ 的
值为停止条件。）一个为每个坐标赋予自己步长的优化器——纯粹从它观测到的梯度
估计——只需要几十步。更引人注目的是这一计数不依赖于什么：把山谷再收窄一百
倍，迭代次数只增加六步。

这类 headline 计数容易产生也容易误读，因此本节的许多篇幅都用于让比较公平。
我们会让重球法以其理论最优设置运行，给 Adam 一个简单的步长扫描，并把山谷旋转
$45^\circ$。在这个更公平的测试下，Adam 的优势与最初计数所暗示的大不相同。

其底层机制很简单：像 AdaGrad、RMSProp 和 Adam 那样，把每个坐标的步长除以其
历史梯度的均方根。我们首先证明这一归一化使 Adam 对每个坐标的尺度不敏感，然后
沿着这个对称性走向它失效的边界：山谷的旋转、周期性的凸损失序列、权重衰减、
训练的初始若干步，以及一层的矩阵结构。两个结果分量最重：尺度不变性命题和
AdamW 的不动点分析。AdaGrad 的遗憾界以及结尾处的结构化预条件子可以在初读时
跳过。全节中，$t$ 为优化器步数的下标，$h_i$ 表示坐标 $i$ 的曲率，$\lambda$
是权重衰减系数。

```{.python .input #adaptive-stochastic-methods-imports}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #adaptive-stochastic-methods-imports}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #adaptive-stochastic-methods-imports}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #adaptive-stochastic-methods-imports}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 逐坐标步长
:label:`subsec_mdl-per-coordinate`

### 对角二次函数

二次函数上的梯度下降所需步数与条件数 $\kappa = h_{\max}/h_{\min}$ 成正比，
因为其唯一的步长必须保持在 $2/h_{\max}$ 以下
(:numref:`sec_mdl-gradient-based-optimization`)。最简单、能看清救治之道的场景
是双变量对角二次函数，

$$
f(\mathbf{x}) = \tfrac12\bigl(h_1 x_1^2 + h_2 x_2^2\bigr),
\qquad
\frac{\partial f}{\partial x_i} = h_i x_i .
$$

由于每个偏导数只依赖于自己的坐标，没有什么迫使两个坐标共享步长。给每个坐标
单独的步长 $\eta_i$，$x_i$ 更新为
$x_i - \eta_i h_i x_i = (1 - \eta_i h_i)\, x_i$，而取
$\eta_i = 1/h_i$ 可一步把每个坐标送到零。对
$h = (1, 1000)$，理想步长是 $1$ 和 $10^{-3}$。这就是对角 Hessian 情形下的
牛顿法，条件数从迭代次数中消失了。

这个理想与实用的优化器之间隔着两个障碍：曲率 $h_i$ 未知且在训练过程中变化，
而我们观测到的梯度是带噪的小批量估计。因此我们必须仅凭梯度推断每个坐标的
步长，用梯度幅值作为代理。在对角二次函数上，梯度分量
$g_i = h_i x_i$ 的幅值为 $h_i |x_i|$。只要各坐标大小相仿，梯度大的坐标曲率
也高，除以其梯度幅值实际上就是除以其曲率。然而当坐标尺度差别悬殊时，
$g_i/|g_i|$ 的幅值仍是 1：归一化把每步走过的距离固定在 $\eta$，
而不是取真正的牛顿步 $x_i$。

### AdaGrad

曲率变化只是给每个坐标单独步长的一个原因。另一个独立的原因是各坐标被更新的
频率差异悬殊。全局衰减步长如 $\eta/\sqrt{t}$——在线与非光滑凸优化中的经典
选择——对所有坐标一视同仁。假设坐标 1 每步都收到 $\pm 1$ 的梯度，而坐标 2
每 $10^4$ 步才收到一次，就像词袋模型中稀有词的权重那样。到 $t = 10^4$，
全局调度把两个步长都降到 $\eta/100$，于是关于稀有坐标的那一份证据只能把它
移动 $\eta$ 的百分之一。如果改为让每个坐标累积自己的平方梯度，运行和分别为
$10^4$ 和 $1$，把 $\eta$ 除以它们的平方根，就给繁忙坐标 $\eta/100$ 而让稀有
坐标保持在 $\eta$。

这就是 **AdaGrad** :cite:`Duchi.Hazan.Singer.2011`。记
$\mathbf{g}_t \odot \mathbf{g}_t$ 为梯度分量平方组成的向量（下文缩写为
$\mathbf{g}_t^2$），向量的平方根与除法同样逐元素进行。AdaGrad 维护平方梯度
的运行和 $\mathbf{s}_t$，并把步长除以其平方根：

$$
\mathbf{s}_t = \mathbf{s}_{t-1} + \mathbf{g}_t \odot \mathbf{g}_t,
\qquad
\mathbf{x}_{t+1} = \mathbf{x}_t - \frac{\eta}{\sqrt{\mathbf{s}_t} + \epsilon}\, \mathbf{g}_t,
$$
:eqlabel:`eq_mdl-opt-adagrad`

从 $\mathbf{s}_0 = \mathbf{0}$ 出发，其中小常数 $\epsilon$ 防止除以零
（正文 :numref:`sec_adam` 把 $\epsilon$ 放在平方根内，这在定性上没有区别）。
现在每个坐标的步长按照自己的梯度历史而非全局步数衰减。

*度量视角。* 最陡下降取决于我们如何度量步长。在加权范数
$\|\mathbf{d}\|_{\mathbf{P}} = \sqrt{\mathbf{d}^\top \mathbf{P}\, \mathbf{d}}$
（$\mathbf{P}$ 为正定矩阵）下，最陡下降方向是
$-\mathbf{P}^{-1}\nabla f$（:numref:`sec_mdl-gradient-based-optimization` 的
练习 :exref:`ex_mdl-gradient-based-optimization-show-that-is-de`）。AdaGrad
就是在对角度量 $\mathbf{P}_t = \mathrm{diag}(\sqrt{\mathbf{s}_t})$ 下的最陡
下降：沿坐标 $i$ 移动所受的惩罚与其梯度一直很大的累积证据
$\sqrt{\sum_{\tau \le t} g_{\tau,i}^2}$ 成正比。像 $\mathbf{P}_t$ 这样在走步
之前缩放梯度的矩阵称为**预条件子**。牛顿法用的是真实曲率
$\mathrm{diag}(h_i)$，AdaGrad 则代之以梯度历史（练习
:exref:`ex_mdl-adaptive-stochastic-methods-adagrad-metric-view`）。

*遗憾视角。* AdaGrad 最初是为**在线凸优化**设计的：凸损失 $f_1, f_2, \ldots$
依次到来，学习者必须在看到 $f_t$ 之前选择 $\mathbf{x}_t$。$T$ 轮的性能用
**遗憾**（regret）来度量，
$\sum_{t=1}^T f_t(\mathbf{x}_t) - \min_{\mathbf{x}} \sum_{t=1}^T f_t(\mathbf{x})$：
即相对事后选出的最优固定点的累积超额损失。在这个框架中，当算法的平均遗憾
（遗憾除以 $T$）趋于零时，称它在学习。

在欧氏直径为 $D_2$、梯度有界 $\|\mathbf{g}_t\| \le G$ 的凸集上，调好全局
步长的在线梯度下降达到 $D_2 G \sqrt{T}$ 量级的遗憾
（证明见练习 :exref:`ex_mdl-adaptive-stochastic-methods-regret-ogd`）。
相比之下，AdaGrad 达到 :cite:`Duchi.Hazan.Singer.2011` 量级的遗憾

$$
D_\infty \sum_{i=1}^{d} \sqrt{\textstyle\sum_{t=1}^{T} g_{t,i}^2} ,
$$

其中 $D_\infty$ 是集合在 $\ell_\infty$ 范数下的直径。$d$ 个坐标中的每一个
只需为自己的梯度历史付出代价，而不必为跨越所有坐标的最坏梯度范数付出代价。

在方盒 $[-1, 1]^d$ 上，$D_2 = \sqrt{d}\, D_\infty$。当梯度质量集中在坐标的
一个小子集上时，AdaGrad 的界最多小 $\sqrt{d}$ 倍；当质量均匀分布在各坐标上
时，两个界相等。对以概率 $p_i$ 命中坐标 $i$ 的 one-hot 梯度，两个界的期望比
至多为 $\sum_i \sqrt{p_i}/\sqrt{d}$
（练习 :exref:`ex_mdl-adaptive-stochastic-methods-concentrated-gradients`）。
对均匀的 $p_i$，即便每个梯度都是稀疏的，这个比值也是 $1.00$；而对在
$d = 10^4$ 时指数为 $1$ 的齐普夫（Zipf）词频，它降到 $0.63$。因此 AdaGrad
的优势来自梯度质量在特定坐标上的*集中*，而非稀疏性本身。

:eqref:`eq_mdl-opt-adagrad` 中的平方根并非任意选取：它恰是遗憾证明中平衡两个
相互竞争的项的指数（练习
:exref:`ex_mdl-adaptive-stochastic-methods-regret-ogd`c）。

然而在线凸优化之外，无界的累积成为 AdaGrad 的主要弱点。在方差为 $\sigma^2$
的持续梯度噪声下，和按 $s_{t,i} \approx \sigma^2 t$ 增长，于是有效步长按
$\eta/(\sigma\sqrt{t})$ 收缩。AdaGrad 因此带着一个内置的衰减调度，它绑定在
步数而非优化进展上。这个 $1/\sqrt{t}$ 速率对凸遗憾是最优的，但在漫长的非凸
训练中，无论损失是否还在改善，它都让步长无情地衰减，等优化器到达后期平台时
几乎不剩任何步长。

### RMSProp

**RMSProp** :cite:`Tieleman.Hinton.2012` 通过把全时段的和换成指数移动平均来
修复这一衰减，使尺度估计保持对近期梯度的响应：

$$
\mathbf{v}_t = \beta_2\, \mathbf{v}_{t-1} + (1 - \beta_2)\, \mathbf{g}_t^2,
\qquad
\mathbf{x}_{t+1} = \mathbf{x}_t - \frac{\eta}{\sqrt{\mathbf{v}_t} + \epsilon}\, \mathbf{g}_t .
$$
:eqlabel:`eq_mdl-opt-rmsprop`

展开递推可知 $\mathbf{v}_t$ 给 $k$ 步之前的平方梯度赋予权重
$(1 - \beta_2)\beta_2^k$，因此旧梯度大约每 $\log 2/(1 - \beta_2)$ 步权重减半
——按 RMSProp 惯用的 $\beta_2 = 0.9$ 是每 7 步，$\beta_2 = 0.999$ 时是每
693 步。步长不再按构造趋于消失。代价是任何单个大梯度也会在同样的时间尺度上
被遗忘，我们将在下面的反例中利用这一点。

### Adam and Its Bias Correction

**Adam** :cite:`Kingma.Ba.2014` 把 RMSProp 的二阶矩估计与梯度本身的指数移动
平均结合起来，并对两者从零初始化带来的偏差进行校正。按 :numref:`sec_adam`
的记号，更新式为

$$
\begin{aligned}
\mathbf{m}_t &= \beta_1\, \mathbf{m}_{t-1} + (1 - \beta_1)\, \mathbf{g}_t,
\qquad &
\hat{\mathbf{m}}_t &= \mathbf{m}_t / (1 - \beta_1^t), \\
\mathbf{v}_t &= \beta_2\, \mathbf{v}_{t-1} + (1 - \beta_2)\, \mathbf{g}_t^2,
\qquad &
\hat{\mathbf{v}}_t &= \mathbf{v}_t / (1 - \beta_2^t), \\
\mathbf{x}_{t+1} &= \mathbf{x}_t - \eta\; \frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon},
\end{aligned}
$$
:eqlabel:`eq_mdl-opt-adam`

其中 $\mathbf{m}_0 = \mathbf{v}_0 = \mathbf{0}$，标准默认值为
$\beta_1 = 0.9$、$\beta_2 = 0.999$、$\epsilon = 10^{-8}$。一阶矩
$\mathbf{m}_t$ 是 :numref:`subsec_mdl-momentum-acceleration` 的重球速度缩以
$1 - \beta_1$，把运行和变成加权平均，从而平滑普通 RMSProp 直接踏过去的小批量
噪声。

除以 $1 - \beta_2^t$ 补偿了从 $\mathbf{v}_0 = \mathbf{0}$ 出发的初始化亏损。
展开递推得
$\mathbf{v}_t = (1 - \beta_2) \sum_{\tau \le t} \beta_2^{\,t-\tau}\, \mathbf{g}_\tau^2$。
若平方梯度尺度平稳，即对每个 $\tau$ 有
$\mathbb{E}[\mathbf{g}_\tau^2] = \overline{\mathbf{g}^2}$，对几何级数求和给出

$$
\mathbb{E}[\mathbf{v}_t]
= (1 - \beta_2)\, \overline{\mathbf{g}^2} \sum_{\tau=1}^{t} \beta_2^{\,t-\tau}
= \left(1 - \beta_2^t\right) \overline{\mathbf{g}^2} .
$$
:eqlabel:`eq_mdl-opt-bias-correction`

因此在平稳性下，$\hat{\mathbf{v}}_t$ 在每一步都是 $\overline{\mathbf{g}^2}$
的无偏估计；对 $\beta_1$ 做同样的计算可知 $\hat{\mathbf{m}}_t$ 是平均梯度的
无偏估计。

没有这一校正时，初始化亏损既大又持久：在默认的 $\beta_2 = 0.999$ 下，
$\mathbf{v}_{10}$ 只捕捉到其平稳目标的约 $1\%$，即便到 $t = 1000$ 也只达到
$63\%$（:numref:`sec_adam`）。更值得注意的是误差如何随时间演化。去掉两个
偏差校正会把更新 $\mathbf{m}_t/\sqrt{\mathbf{v}_t}$ 错误地缩放因子
$(1 - \beta_1^t)/\sqrt{1 - \beta_2^t}$，它从 $t = 1$ 时的 $3.16$ 出发，或许
出人意料地在 $t = 12$ 攀到峰值 $6.6$。一阶矩平均大约十步填满，而二阶矩平均
需要约一千步。:numref:`fig_mdl-opt-bias-correction` 同时画出了这一亏损和由此
造成的步长膨胀。

![Adam 中的偏差校正。左：从零出发，运行平均 $\mathbf{v}_t$ 只捕捉到平方梯度尺度的 $1-\beta_2^t$（$\beta_2=0.999$ 时 $t=1000$ 处为 $63\%$）；除以 $1-\beta_2^t$ 在每一步都恢复完整尺度。右：不做偏差校正时，更新 $\mathbf{m}_t/\sqrt{\mathbf{v}_t}$ 被 $(1-\beta_1^t)/\sqrt{1-\beta_2^t}$ 膨胀，从 $t=1$ 时的 $3.16$ 出发，在 $t=12$ 达到峰值 $6.6$——分子十步填满而分母要一千步——直到 $1/(1-\beta_2)$ 的时间尺度上才回到 $1$。于是未校正的 Adam 在其预条件子依赖的梯度最少时迈出最大的步子。](../img/mdl-opt-bias-correction.svg)
:label:`fig_mdl-opt-bias-correction`

即便 $\hat{\mathbf{v}}_t$ 无偏，也不意味着步长本身无偏。由于 Adam 除以的是
$\sqrt{\hat{\mathbf{v}}_t}$ 而非 $\hat{\mathbf{v}}_t$，平方根函数的凹性使分母
向下偏：由詹森（Jensen）不等式，
$\mathbb{E}\sqrt{\hat{v}_t} < \sqrt{\mathbb{E}[\hat{v}_t]}$，除非
$\hat{v}_t$ 为常数。第一步是极端情形。在 $t = 1$，
$\hat{m}_1 = g_1$ 且 $\sqrt{\hat{v}_1} = |g_1|$，故比值为
$\mathrm{sign}(g_1)$，于是每一步的幅值在每个坐标上都是 $\eta$——不管梯度
多大——而不是尺度为 $\sigma$ 的梯度所对应的 $\eta\,|g_1|/\sigma$。我们在
:numref:`subsec_mdl-schedules-warmup` 中考察这在多大程度上要紧。

### 尺度不变性

在开篇的例子中，$h_2 = 1000\, h_1$，然而 Adam 跨越山谷时仿佛这个千倍的比值
并不存在。原因在于更新的一条精确对称性，而这正是本节的中心结果。

**命题（Adam 无视每个坐标的尺度）。** *令
$\epsilon = 0$，令 $\mathbf{C} = \mathrm{diag}(c_1, \ldots, c_d)$ 且每个
$c_i > 0$。设两个问题的梯度在每个 $\mathbf{x}$ 处满足
$\nabla \tilde{f}(\mathbf{x}) = \mathbf{C}\, \nabla f(\mathbf{x})$。那么只要
更新式保持有定义，取相同 $\beta_1$、$\beta_2$、步长调度与起点的 Adam 在两个
问题上产生完全相同的迭代。*

换言之，第二个问题是第一个问题的坐标 $i$ 的梯度被正常数 $c_i$ 缩放后的版本。
我们用波浪号标记它的量。

**证明。** 对 $t$ 归纳。设迭代点直到 $\mathbf{x}_t$ 一致，则对每个
$\tau \le t$ 有 $\tilde{\mathbf{g}}_\tau = \mathbf{C}\mathbf{g}_\tau$。因为
$\mathbf{m}$ 和 $\mathbf{v}$ 的递推对 $\mathbf{g}_\tau$ 和 $\mathbf{g}_\tau^2$
是线性的，得 $\tilde{m}_{t,i} = c_i m_{t,i}$ 与
$\tilde{v}_{t,i} = c_i^2 v_{t,i}$。偏差校正的分母在两个问题中是同样的标量，
故第二个问题校正后的比值
$\hat{m}_{t,i}/\sqrt{\hat{v}_{t,i}}$ 为
$c_i \hat{m}_{t,i}/(c_i \sqrt{\hat{v}_{t,i}}) = \hat{m}_{t,i}/\sqrt{\hat{v}_{t,i}}$。
更新因而重合，给出 $\tilde{\mathbf{x}}_{t+1} = \mathbf{x}_{t+1}$。$\blacksquare$

在对角二次函数上，$\nabla f(\mathbf{x}) = \mathrm{diag}(h)\,\mathbf{x}$
就是圆碗 $\tfrac12\|\mathbf{x}\|^2$ 的梯度乘以
$\mathbf{C} = \mathrm{diag}(h)$。于是，$1000{:}1$ 山谷上的 Adam 逐步走出与
圆碗上 Adam 完全相同的轨迹——而在圆碗上，两个从相同值出发的坐标永远保持
相等。每个坐标都在 $\tfrac12 x^2$ 上遵循同一套一维迭代，

$$
x_{t+1} = x_t \Bigl(1 - \frac{\eta}{\sqrt{\hat{v}_t}}\Bigr)
\qquad (\beta_1 = 0),
$$

其中 $\hat{v}_t$ 平均了过去的平方 $x_\tau^2$（$\tau \le t$）。由于更早的
迭代点更大，从第二步起 $\sqrt{\hat{v}_t}$ 超过 $|x_t|$，所以每次更新移动
不足 $\eta$，并以因子 $1 - \eta/\sqrt{\hat{v}_t}$ 几何收缩。在
$\eta = 0.1$ 时，随着 $\hat{v}_t$ 追上不断缩小的迭代点，该因子从 $t = 1$
时的 $0.9$ 收紧到 $t = 48$ 时的 $0.67$。迭代点本身与 $h_2/h_1$ 完全无关。
只有停止判据依赖于曲率比，因为
$f(\mathbf{x}_t) = \tfrac12(h_1 + h_2)\, x_t^2$ 以曲率加权共同的迭代点。
因此，把山谷变得远更窄应该只增加屈指可数的几个几何收缩步，而绝不是
$\kappa$ 倍。

步数*确实*依赖的是以 $\eta$ 为单位度量的起始距离，因为早期的每步长度约为
$\eta$，与曲率无关。下一小节的实验直接检验这两个预测。

简言之，Adam 以每个坐标自身的梯度大小为单位度量它，使得逐坐标缩放对它不可
见。三个警告为这一不变性划定边界。第一，一旦某坐标的梯度缩到 $\epsilon$ 的
量级，$\epsilon > 0$ 就打破对称性。第二，命题对混合坐标的基变换没有说什么，
我们接下来在旋转的山谷上检验这一点。第三，Adam 一般不是符号下降：它的更新
只在三种特殊情形下归结为**符号步** $\eta\,\mathrm{sign}(\mathbf{g}_t)$——在
$t = 1$；当 $\beta_1 = \beta_2 = 0$ 时（练习
:exref:`ex_mdl-adaptive-stochastic-methods-rotation-sensitivity`d）；以及，
在 $\beta_1 = 0$ 且每个坐标的梯度幅值在 $\hat{\mathbf{v}}$ 的记忆范围内保持
恒定时。

## 坐标缩放及其界限

### 对齐与旋转的山谷

梯度下降的 6,160 步中，仅靠逐坐标缩放能消除多少？这个收益在山谷被旋转后还能
保住吗？为了把逐坐标缩放与动量分开，我们比较四种方法：取最优单一折减步长的
梯度下降；取最优步长与动量的重球法；$\beta_1 = 0$、只做缩放的 Adam；以及取
默认动量 $\beta_1 = 0.9$ 的 Adam。要把问题旋转角度 $\theta$，我们把
$\mathrm{diag}(h)$ 换成
$\mathbf{A}_\theta = \mathbf{R}_\theta\, \mathrm{diag}(h)\, \mathbf{R}_\theta^\top$，
其中 $\mathbf{R}_\theta$ 是 $2 \times 2$ 旋转矩阵，并随之旋转起点
$\mathbf{x}_0 = \mathbf{R}_\theta (1, 1)^\top$，使初始点沿两条曲率轴保留相同
的分量。在 $\theta = \pi/4$ 时，这给出
$\mathbf{A} = \left(\begin{smallmatrix}500.5 & -499.5\\ -499.5 & 500.5\end{smallmatrix}\right)$。
下面的代码定义了山谷、一个数出到目标容差的步数的循环，以及三个优化器更新。

```{.python .input #adaptive-stochastic-methods-adam-vs-gd}
h = np.array([1.0, 1000.0])                      # curvatures h_i, kappa = 1000

def rotated(theta):
    """A = R diag(h) R^T and the start R (1, 1): the valley turned by theta."""
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s], [s, c]])
    return R @ np.diag(h) @ R.T, R @ np.ones(2)

def run(step, A, x0, K=40000, tol=1e-8):
    """First t with f(x_t) = x_t^T A x_t / 2 < tol, or None within K steps."""
    x, state = x0.copy(), {}
    for t in range(1, K + 1):
        x = step(x, A @ x, t, state)
        if 0.5 * x @ A @ x < tol:
            return t
    return None

def gd(eta):
    return lambda x, g, t, state: x - eta * g

def heavy_ball(eta, beta):
    def step(x, g, t, state):
        state['d'] = beta * state.get('d', 0.0) - eta * g    # velocity
        return x + state['d']
    return step

def adam(eta, beta1=0.9, beta2=0.999, eps=1e-8):
    def step(x, g, t, state):
        state['m'] = beta1 * state.get('m', 0.0) + (1 - beta1) * g
        state['v'] = beta2 * state.get('v', 0.0) + (1 - beta2) * g * g
        m_hat, v_hat = state['m'] / (1 - beta1**t), state['v'] / (1 - beta2**t)
        return x - eta * m_hat / (np.sqrt(v_hat) + eps)
    return step
```

在读步数之前，先注意每个方法拿到了什么信息。梯度下降与重球法以其理论最优
设置运行，这些设置由真实曲率 $1$ 和 $1000$ 闭式算得。这是很慷慨的让步，因为
实践中没人知道神经网络的极端曲率。Adam 没有闭式公式，所以我们给它从业者会
用的东西：从 $0.002$ 到 $2$ 的七个对数间隔步长（约按三倍间隔），并在每行的
最优处读数。网格刻意跳过 $\eta = 1$：由于 Adam 的第一步在每个坐标上的长度
都是 $\eta$（:numref:`subsec_mdl-schedules-warmup`），从 $(1, 1)$ 出发、
$\eta = 1$ 时会一步直达原点。那是起点的巧合，不是对优化器速度的公平度量。

```{.python .input #mdl-adaptive-stochastic-methods-the-running-example-aligned-and-rotated-1}
mu, L = h.min(), h.max()
rho = (np.sqrt(L) - np.sqrt(mu)) / (np.sqrt(L) + np.sqrt(mu))
tuned = {'GD, eta = 2/(mu + L)': gd(2 / (mu + L)),
         'heavy ball, tuned': heavy_ball(4 / (np.sqrt(L) + np.sqrt(mu))**2,
                                         rho**2)}
valleys = {'aligned': rotated(0.0), 'rotated 45': rotated(np.pi / 4)}
print(f'{"steps to f < 1e-8":28s}{"aligned":>9s}{"rotated 45":>12s}')
for name, step in tuned.items():
    hits = [run(step, *problem) for problem in valleys.values()]
    print(f'{name:28s}{hits[0] or "never":>9}{hits[1] or "never":>12}')
etas = np.geomspace(0.002, 2.0, 7)              # step sizes for Adam
print(f'\n{"Adam, eta =":28s}' + ''.join(f'{eta:>7.2g}' for eta in etas))
for beta1 in (0.0, 0.9):
    for name, problem in valleys.items():
        hits = [run(adam(eta, beta1=beta1), *problem) for eta in etas]
        print(f'{f"beta1 = {beta1}, {name}":28s}'
              + ''.join(f'{k or "never":>7}' for k in hits))
```

先看对齐的山谷。仅逐坐标缩放（$\beta_1 = 0$）在其最优步长下只需 22 步，而
梯度下降要 6,160 步、重球法要 296 步——比一个被同时告知两条真实曲率的重球
法少十三倍，而使用它的优化器一无所知。这一行还澄清了调 Adam 到底在调什么。
迭代次数大致按 $1/\eta$ 缩放，因为早期的每步长度约为 $\eta$，而总步数主要
反映以步长为单位的到极小点距离。然而在两个最大的步长下，仅缩放永不收敛：
迭代点越过极小点，陷入让每个坐标在 $+\eta/2$ 与 $-\eta/2$ 之间弹跳的循环。
Adam 于是把一个未知量（曲率）换成了另一个：以 $\eta$ 为单位的到极小点距离。

加上 Adam 的默认动量（$\beta_1 = 0.9$）后，从 $0.02$ 到 $2$ 的整个步长范围
内步数介于 165 到 205 之间。有两个特征突出。其一是鲁棒性：$\eta$ 变化一百
倍，迭代次数只变化约四分之一；而且没有动量时永远循环的两个最大步长现在干净
地收敛了，因为动量平均阻尼了交替的符号。重球法没有这样的余量：其最优步长距
稳定极限 $(2 + 2\beta)/\lambda_{\max}$ 不到 $0.1\%$（:numref:`sec_mdl-gradient-based-optimization`
的练习 :exref:`ex_mdl-gradient-based-optimization-edge-of-stability-momentum`a），
因此它 296 步的结果预设了对最大曲率的近乎精确的了解。其二是这一鲁棒性的
代价：动量让 Adam 比仅缩放慢大约七倍。原因是
:numref:`subsec_mdl-momentum-acceleration` 的 $\sqrt\beta$ 收缩极限：动量为
$\beta$ 的迭代以每步 $\sqrt\beta$ 的速率——而且不会再快——收缩任何具有复根
的模态。逐坐标缩放之后，两个坐标实际上都在条件数为 1 的圆碗上运行，而那里
的最优动量是零。$\beta_1 = 0.9$ 时，收缩因子为每步
$\sqrt{0.9} \approx 0.95$，预计约 230 步达到容差，与观测步数密切吻合。在
病态山谷上加速前进的动量在圆碗上成了刹车，而 Adam 的默认设置不加条件地施加
它。

现在转向旋转的山谷。梯度下降与重球法需要与之前完全相同的步数，因为它们的
更新是旋转不变的，只是随问题一起旋转。Adam 的更新不是。仅缩放在网格的每一
个步长上都无法达到容差。带动量的 Adam 确实收敛，但只在网格的上端：其最优
步数是 $\eta = 2$ 时的 559，几乎是重球法 296 的两倍；在最小步长处它需要
12,862 步——是普通梯度下降的两倍。它的步长鲁棒性也消失了，网格上的步数现在
跨越二十多倍。

因此公平的结论分两半。当坐标轴与主曲率方向对齐时，逐坐标缩放以数量级优势
击败调到完美的重球法，而所需先验知识少得多。当山谷被旋转时，对角缩放的好处
完全消失；剩下的收敛全靠动量，而调得好的重球法干这件事快两倍。让我们更细致
地考察这两半。

在对齐的山谷上，我们的尺度不变性命题预言两个坐标遵循完全相同的迭代点，而
刚性的坐标收到的有效步长小一千倍。下面我们打印仅缩放 Adam（$\epsilon = 0$、
$\eta = 0.1$）的迭代点与有效步长 $\eta/\sqrt{\hat{\mathbf{v}}_t}$。最后两行
通过把曲率比变化五个数量级、把起点移离原点一百倍，来检验到底是什么在控制
迭代次数。

```{.python .input #mdl-adaptive-stochastic-methods-the-running-example-aligned-and-rotated-2}
A, x = rotated(0.0)
step, state, eta, gap = adam(0.1, beta1=0.0, eps=0.0), {}, 0.1, 0.0
for t in range(1, 49):
    x = step(x, A @ x, t, state)
    gap = max(gap, abs(x[0] - x[1]))
    if t in (1, 10, 48):
        eff = eta / np.sqrt(state['v'] / (1 - 0.999**t))
        print(f't = {t:2d}: x = {x[0]:.3g}, {x[1]:.3g};  '
              f'eta/sqrt(v_hat) = {eff[0]:.3g}, {eff[1]:.3g}')
print(f'largest |x_1 - x_2| over the run: {gap:.1e}')
counts = [run(adam(0.1, beta1=0.0), np.diag([1.0, r]), np.ones(2))
          for r in (1.0, 1e3, 1e5)]
print('steps to f < 1e-8 at curvature ratios 1, 1e3, 1e5:', *counts)
print('steps from (100, 100) at ratio 1e3:',
      run(adam(0.1, beta1=0.0), A, 100 * np.ones(2)))
```

从第一步起，有效步长就精确地站在 $1000{:}1$ 的比值上——仅凭梯度幅值恢复出
真实曲率比，从未形成 Hessian。两个坐标全程在浮点精度上一致，而平坦坐标上的
有效步长随 $\hat{v}_t$ 适应不断缩小的梯度而从 $0.1$ 增至 $0.33$。把曲率比从
$1$ 提高到 $10^3$ 再到 $10^5$，步数只从 40 增到 48 再到 54：病态程度恶化
十万倍只多花十四步。然而把起点移远一百倍，步数就推高到 4,145。迭代次数度量
的是以 $\eta$ 为单位的起始距离，对曲率几乎没有感觉。

为什么 $45^\circ$ 的旋转对这一切是致命的？旋转后的矩阵对角元在 $500$ 附近，
其陡峭方向 $(-1, 1)/\sqrt{2}$ 在两个坐标轴上的投影相等。于是每个坐标的梯度
都被陡峭模态主导，两个坐标累积的尺度估计几乎相同（在各次运行中，它们的
$\hat{v}$ 在百分之一以内一致）。由于逐坐标预条件子只给每个坐标分配一个标量，
它无法在缩小坐标梯度陡峭分量的同时不同样缩小其平坦分量。两个坐标尺度相同
时，预条件子退化为单位阵的标量倍。于是仅缩放 Adam（$\beta_1 = 0$）退化为
步长由陡峭模态决定的梯度下降，留下平坦模态爬行。$\beta_1 = 0.9$ 的 Adam
退化为重球法：其动量接近最优的 $0.88$，但其有效步长
$\eta/\sqrt{\hat{v}_t}$ 由梯度历史而非曲率决定，即便网格上最优点也比调好的
重球法慢一倍。

没有动量时，旋转后的运行以振荡收场。随着陡峭分量起初缩小，$\hat{\mathbf{v}}$
减小、有效步长增大，直到越过陡峭模态的稳定极限 $2/h_{\max}$。在
$\eta = 0.2$——对齐山谷的最优步长——时，损失在 $t = 1{,}700$ 附近降到约
$10^{-3}$，此时陡峭模态开始振荡。这一稳定的振荡把梯度幅值锁在原地，驱动
$\hat{\mathbf{v}}_t \to \mathbf{g}_t^2$，使更新坍缩为跨越山谷、长为
$\eta\sqrt{2}$ 的符号步 $\eta\,\mathrm{sign}(\mathbf{g}_t)$。迭代点永远被困
在幅值为 $\eta/\sqrt{2}$、损失为 $f = 250\,\eta^2 = 10$ 的二循环中（练习
:exref:`ex_mdl-adaptive-stochastic-methods-rotation-sensitivity` 在步长网格上
验证了这一公式）。动量把这些交替的步平均掉，这正是 $\beta_1 = 0.9$ 的运行
最终达到目标容差的原因。:numref:`fig_mdl-opt-per-coordinate` 在一个浅到足以
画清楚的山谷上展示了全部三种行为。

![二维山谷（$\kappa=20$；正文中的运行使用 $\kappa=10^3$，其等高线太细而无法画出）上从同一起点出发的比较。(a) 单一折减步长接近稳定极限的梯度下降在陡峭方向上振荡，同时沿平坦方向爬行。(b) 逐坐标归一化（$\beta_1=0$ 的 Adam）以相同速度移动两个坐标并平滑地弯入极小点。(c) 把山谷和起点旋转 $45^\circ$ 使坐标轴偏离曲率方向，迭代点沿谷底爬行（40 步后 $f=0.19$，而 (b) 中为 $4\times10^{-7}$）。](../img/mdl-opt-per-coordinate.svg)
:label:`fig_mdl-opt-per-coordinate`

**逐坐标缩放当且仅当坐标轴与曲率的特征向量对齐时才能消除病态。** 缩放以
对角矩阵改变度量，而没有哪个对角矩阵能捕捉沿混合坐标方向的曲率。由外积
$\mathbf{g}_\tau\mathbf{g}_\tau^\top$ 构造的完整矩阵随问题旋转并避免这一
缺陷，但对大型神经网络而言，存储并求逆它过于昂贵。本节结尾的结构化预条件子
用混合坐标的紧凑因子为权重矩阵解决这一局限。

### Adam 的一个凸反例
:label:`subsec_mdl-adam-counterexample`

RMSProp 与 Adam 会遗忘过去的梯度，而 AdaGrad 无限期地记住它们。这种遗忘能否
让一个简单的凸问题都变得不可解？:citet:`Reddi.Kale.Kumar.2019` 证明可以，
用的是一维周期性的凸损失序列。

**命题（Adam 未必收敛）。** *令 $C > 2$，考虑 $x \in [-1, 1]$ 上带周期损失的
在线优化*

$$
f_t(x) =
\begin{cases}
C\,x, & t \bmod 3 = 1, \\
-x, & \textrm{otherwise}.
\end{cases}
$$
:eqlabel:`eq_mdl-opt-reddi`

*不加偏差校正地运行 Adam，取 $\beta_1 = 0$、
$\beta_2 = 1/(1 + C^2)$、满足
$\eta < \sqrt{1 - \beta_2}$ 的步长 $\eta_t = \eta/\sqrt{t}$，并把每次迭代投影
回 $[-1, 1]$，从 $x_1 = 1$ 出发。则对每个 $t$ 有 $x_t > 0$，且对每个
$k \ge 0$ 有 $x_{3k+1} = 1$。每个三步周期至少给遗憾加上
$2C - 4 > 0$，故平均遗憾永不趋于零。*
:cite:`Reddi.Kale.Kumar.2019`

这里，到 $[-1, 1]$ 的投影就是裁剪
（:numref:`sec_mdl-constrained-optimization-duality` 一般性地讨论投影）。
由于每个三步周期内的梯度之和为 $C - 2 > 0$，事后最优固定点是 $x^\star = -1$。
然而 Adam 却在每个周期开始时回到区间内最坏的点 $x = +1$。每个周期至少让
Adam 花费 $C - 2$（它在 $x = 1$ 的第一步损失 $C$，在另外两步各至少损失
$-1$），而 $x^\star = -1$ 损失 $-(C - 2)$，从而每个周期的遗憾增量至少为
$2C - 4$。证明按周期归纳进行；练习
:exref:`ex_mdl-adaptive-stochastic-methods-reddi-by-hand` 走过关键一步，其中
$\eta < \sqrt{1 - \beta_2}$ 保证向下的步留在 $(0, 1]$ 内。这一失败也不是
$\beta_1 = 0$ 设置的产物：同一篇论文对每对满足 $\beta_1 < \sqrt{\beta_2}$
的固定参数，构造了 Adam 不收敛的在线凸序列与随机凸问题。

在 $C = 4$、$\beta_2 = 1/17$ 的单个周期里，一旦 $v$ 进入其稳态周期循环，我们
就能直接看到这一机制。跟随梯度 $+4, -1, -1$，二阶矩估计 $v$ 取值
$15.12$、$1.83$、$1.05$，于是 $\sqrt{v}$ 为 $3.89$、$1.35$、$1.02$。由此
产生的三个位移 $-\eta g_t/\sqrt{v_t}$ 为

$$
-1.03\,\eta, \qquad +0.74\,\eta, \qquad +0.98\,\eta,
$$

每周期产生朝 $+1$ 的净漂移 $+0.69\,\eta$。归一化把罕见的大梯度 $+C$ 限制为
约 $\eta$ 的移动——比大小为 $1$ 的梯度的移动大不了多少——而 $v$ 在两步之内
就忘记了 $C^2$ 的尖峰。于是两个 $-1$ 梯度合力把 $x$ 向上推得比单个 $+C$
梯度向下拉得更远。相比之下，步长为 $\eta g_t/C$ 的普通 SGD 移动 $-\eta$、
$+0.25\,\eta$、$+0.25\,\eta$，净位移是朝最优点的 $-0.5\,\eta$。与恒定步长
SGD 的噪声地板（:numref:`sec_mdl-stochastic-gradient-methods`）不同，Adam
的错向漂移并不随步长缩小而消失：它在每个步长上都指向 $+1$。

为修复这一缺陷，:citet:`Reddi.Kale.Kumar.2019` 提出了 **AMSGrad**，
它把分母中的 $\mathbf{v}_t$ 换成未校正平均的运行最大值
$\tilde{\mathbf{v}}_t = \max(\tilde{\mathbf{v}}_{t-1}, \mathbf{v}_t)$。于是
有效步长 $\eta_t/\sqrt{\tilde{v}_t}$ 不增，大梯度永不被遗忘。在我们的周期
例子里，$\tilde{v}$ 全程钉在 $15.12$，把三个位移变为 $-1.03\,\eta$、
$+0.26\,\eta$、$+0.26\,\eta$——朝最优点的净位移 $-0.51\,\eta$。因此 Adam
应当收敛到 $+1$，而 AMSGrad 与 SGD 收敛到 $-1$。下面的单元用相同的
$1/\sqrt{t}$ 衰减、从区间的中点 $x = 0$ 出发测试这三者，这样 Adam 甚至不在
坏的端点上初始化。

```{.python .input #adaptive-stochastic-methods-reddi}
def online(update, C=4.0, T=15000, alpha=0.5):
    """Projected iterates on the periodic losses; beta_1 = 0, no bias correction."""
    beta2 = 1 / (1 + C * C)
    x, v, vmax, xs = 0.0, 0.0, 0.0, []
    for t in range(1, T + 1):
        g = C if t % 3 == 1 else -1.0            # rare +C, frequent -1
        v = beta2 * v + (1 - beta2) * g * g
        vmax = max(vmax, v)                      # running maximum (AMSGrad)
        x = min(1.0, max(-1.0, x - alpha / np.sqrt(t) * update(g, v, vmax, C)))
        xs.append(x)
    return xs

updates = {'adam': lambda g, v, vmax, C: g / (np.sqrt(v) + 1e-8),
           'amsgrad': lambda g, v, vmax, C: g / (np.sqrt(vmax) + 1e-8),
           'sgd': lambda g, v, vmax, C: g / C}
print('x_t at t =        30      300     3000    15000   (x* = -1)')
for name, update in updates.items():
    xs = online(update)
    print(f'{name:9s}' + ''.join(f'{xs[t - 1]:9.3f}' for t in (30, 300, 3000, 15000)))
```

这里 `alpha` 扮演命题中 $\eta$ 的角色，且
$\eta = 0.5 < \sqrt{16/17}$，步长假设成立。即便从区间中点出发，Adam 仍然
径直走向 $+1$：从 $t \approx 300$ 起，它在每个周期都回到 $+1$，从不低于
$0.97$。与此同时，AMSGrad 与 SGD 稳步逼近最优值 $-1$，并在小数点后两位上
一致。这个反例证明 Adam 缺乏一般的凸收敛保证，不过应把它读作一个存在性
结果，而不是对典型深度学习问题上失败的预言。

## 解耦的权重衰减
:label:`subsec_mdl-decoupled-weight-decay`

### 耦合与解耦衰减

几乎每个现代训练配方都包含权重衰减，这迫使自适应优化器做一个设计选择：
衰减项要不要经过预条件子？在 SGD 下这一区分不存在。给损失加 $\ell_2$ 惩罚
$\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ 等于在梯度中加 $\lambda \mathbf{w}$，
得到的更新
$\mathbf{w}_t - \eta\,(\mathbf{g}_t + \lambda \mathbf{w}_t) = (1 - \eta\lambda)\, \mathbf{w}_t - \eta\, \mathbf{g}_t$
同时是对损失的梯度步和对权重的均匀收缩（:numref:`sec_adamw`，那里以
$\mathbf{x}$ 记权重）。然而在 Adam 内部，这两个机制分道扬镳。把带惩罚的
梯度输入 :eqref:`eq_mdl-opt-adam` 并孤立出衰减项（为清晰起见取
$\beta_1 = 0$，于是更新为
$-\eta\,(\mathbf{g}_t + \lambda\mathbf{w}_t)/(\sqrt{\hat{\mathbf{v}}_t} + \epsilon)$），
坐标 $i$ 的每步收缩成为

$$
\textrm{coupled ($\ell_2$ through Adam):}\quad
\frac{\eta\,\lambda}{\sqrt{\hat{v}_{t,i}} + \epsilon}\; w_{t,i}
\qquad \textrm{versus} \qquad
\textrm{decoupled:}\quad \eta\,\lambda\, w_{t,i} .
$$
:eqlabel:`eq_mdl-opt-adamw`

在耦合的 Adam 中，预条件子同时除以损失梯度和惩罚梯度，因此坐标的收缩率与其
梯度尺度成反比：梯度大的权重几乎不被衰减，而安静的权重被重重衰减。
**AdamW** :cite:`Loshchilov.Hutter.2019` 把两个操作解耦，让只有损失梯度经过
预条件子，而权重衰减直接作用于参数：

$$
\mathbf{w}_{t+1} = (1 - \eta\lambda)\, \mathbf{w}_t - \eta\; \frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon}.
$$
:eqlabel:`eq_mdl-opt-adamw-decoupled`

现在每个坐标每步都按同样的因子 $1 - \eta\lambda$ 收缩，与 SGD 中一样，而矩
平均只追踪损失梯度。

:begin_tab:`pytorch`
`torch.optim.Adam(weight_decay=...)` 把 $\lambda\mathbf{w}$ 加到梯度上：它
实现的是耦合规则。`torch.optim.AdamW` 实现解耦规则
:eqref:`eq_mdl-opt-adamw-decoupled`。
:end_tab:

:begin_tab:`mxnet`
`mx.optimizer.Adam(wd=...)` 把 $\lambda\mathbf{w}$ 加到梯度上：它实现的是
耦合规则。`mx.optimizer.AdamW` 在预条件子之外施加权重衰减。
:end_tab:

:begin_tab:`tensorflow`
在 Keras 中，`weight_decay` 是每个优化器都有的参数，并在预条件子之外施加到
权重上，因此 `keras.optimizers.Adam(weight_decay=...)` 与
`keras.optimizers.AdamW` 都实现解耦规则。耦合规则需要在损失中显式加
$\ell_2$ 惩罚。
:end_tab:

:begin_tab:`jax`
`optax.adam` 没有权重衰减参数；`optax.adamw` 实现解耦规则。耦合规则需要在
损失中显式加惩罚，或用
`optax.chain(optax.add_decayed_weights(lam), optax.adam(eta))`，它在 Adam
看到梯度之前把 $\lambda\mathbf{w}$ 加到梯度上。
:end_tab:

:eqref:`eq_mdl-opt-adamw` 最尖锐的检验是一个损失梯度为纯零均值噪声的权重，
此时权重衰减是唯一系统性的漂移。若噪声标准差为 $\sigma$，则
$\sqrt{\hat{v}} \approx \sigma$，因此我们预期耦合 Adam 在 $T$ 步后把该权重
收缩到约 $e^{-\eta\lambda T/\sigma}$，而 AdamW 应把每个权重收缩到
$(1 - \eta\lambda)^T$，与 $\sigma$ 无关。下面，我们以噪声尺度
$\sigma = 10$ 初始化 $10^4$ 个权重、以 $\sigma = 0.1$ 初始化 $10^4$ 个，
全部置于 $w = 1$，对每种方法以 $\eta = 10^{-3}$、$\lambda = 0.1$ 跑
4,000 步，并把各组均值与这些预测比较。

```{.python .input #adaptive-stochastic-methods-adamw}
sigma, eta, lam, T, n = np.array([[10.0], [0.1]]), 1e-3, 0.1, 4000, 10_000
rng = np.random.default_rng()

def decay(decoupled, beta1=0.9, beta2=0.999, eps=1e-8):
    """Mean of w over n weights per noise scale after T Adam steps from w = 1."""
    w, m, v = np.ones((2, n)), np.zeros((2, n)), np.zeros((2, n))
    for t in range(1, T + 1):
        g = sigma * rng.standard_normal((2, n))     # loss gradient: pure noise
        if decoupled:
            w = (1 - eta * lam) * w                 # decay outside the preconditioner
        else:
            g = g + lam * w                         # l2 penalty inside the gradient
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g * g
        w = w - eta * (m / (1 - beta1**t)) / (np.sqrt(v / (1 - beta2**t)) + eps)
    return w.mean(axis=1)

print('per-step decay rates: coupled', eta * lam / sigma.ravel(), ' AdamW', eta * lam)
print('mean w, coupled:', decay(False).round(3),
      '  predictions exp(-eta lam T / sigma):', np.exp(-eta * lam * T / sigma.ravel()).round(3))
print('mean w, AdamW:  ', decay(True).round(3),
      '  prediction (1 - eta lam)^T:', round((1 - eta * lam)**T, 3))
```

单个 $\lambda$ 值给两组每步 $10^{-5}$ 与 $10^{-3}$ 的耦合衰减率——相差
百倍。噪声大的权重如预测般保留了初始幅值的 $0.96$，而安静的权重降到约
$0.03$，略高于 $0.018$ 的估计值。这一小小的亏空有直接的原因：在 $w = 1$
附近，安静权重上的惩罚梯度 $\lambda w = 0.1$ 与其噪声相当，膨胀了它自己的
$\hat{v}$，拖慢了初始衰减。相比之下，AdamW 下两组都恰好落在
$0.67 = (1 - \eta\lambda)^{4000}$。对 AdamW，这个预测在期望上精确，因为
归一化后的噪声步均值为零，而乘性收缩在每一步都相同。

### 不动点

纯噪声实验没有驻点，因为它的梯度从不停息。然而在精确梯度下，优化器可以停下
来，而在不动点处，$\lambda$ 呈现出出人意料的另一种含义。

**命题（耦合与解耦衰减的不动点）。** *设损失 $\ell$ 的梯度
$\mathbf{g}(\mathbf{w}) = \nabla\ell(\mathbf{w})$ 是精确的（无噪声），令
$\epsilon > 0$，并称 $\mathbf{w}$ 为一个更新的不动点，如果在矩估计安定下来
之后更新在那里消失。(a) Adam 在 $\ell + \tfrac{\lambda}{2}\|\mathbf{w}\|^2$
上以 $\mathbf{w}$ 为不动点，当且仅当
$\nabla\ell(\mathbf{w}) + \lambda\mathbf{w} = \mathbf{0}$，即与带惩罚损失上的
SGD 相同的驻点。(b) AdamW 以 $\mathbf{w}$ 为不动点，当且仅当对每个坐标
$i$，*

$$
\lambda\, w_i \bigl(|g_i| + \epsilon\bigr) = -g_i ,
\qquad g_i = \partial_i \ell(\mathbf{w}).
$$
:eqlabel:`eq_mdl-opt-adamw-fixed-point`

*因此 AdamW 的每个不动点都严格位于盒子
$|w_i| < 1/\lambda$ 内部，且当 $\epsilon \to 0$ 时条件化为一个二分法：要么
$g_i = 0$，要么 $|w_i| = 1/\lambda$ 且 $w_i$ 与 $g_i$ 符号相反。*

**证明。** 在不动点处，送入矩平均的向量 $\mathbf{u}$ 为常数，故
$\hat{\mathbf{m}}_t \to \mathbf{u}$ 且
$\hat{\mathbf{v}}_t \to \mathbf{u}^2$。(a) 对耦合 Adam，
$\mathbf{u} = \mathbf{g} + \lambda\mathbf{w}$，坐标 $i$ 的更新趋于
$-\eta\, u_i/(|u_i| + \epsilon)$，它当且仅当
$u_i = 0$ 时消失。(b) 对 AdamW，$\mathbf{u} = \mathbf{g}$，坐标 $i$ 的更新
趋于 $-\eta\lambda w_i - \eta\, g_i/(|g_i| + \epsilon)$；
令其为零并两边乘以 $(|g_i| + \epsilon)/\eta$
得 :eqref:`eq_mdl-opt-adamw-fixed-point`。取绝对值得
$|w_i| = |g_i|/\bigl(\lambda(|g_i| + \epsilon)\bigr) < 1/\lambda$。令
$\epsilon \to 0$ 把条件变成 $\lambda w_i |g_i| = -g_i$，它恰在
$g_i = 0$ 或 $\lambda w_i = -\mathrm{sign}(g_i)$ 时成立。
$\blacksquare$

这个命题刻画了不动点；它并不断言不动点存在或迭代收敛于它。这个二分法也不
只是个极限里的趣事：由于
$1 - \lambda|w_i| = \epsilon/(|g_i| + \epsilon)$，在
$\epsilon = 10^{-8}$ 时每个坐标要么离盒子边界不到 $\epsilon/|g_i|$，要么
梯度是 $\epsilon$ 量级。

一个一维的例子让对比落到实处。考虑
$\ell(w) = \tfrac12 (w - 3)^2$，其无约束极小点为 $w = 3$。
$\lambda = \tfrac14$ 时，耦合 Adam 停在带惩罚的极小点
$3/(1 + \lambda) = 2.4$，而 AdamW 停在 $3.0$：盒子 $|w| \le 4$ 不起约束
作用，解耦衰减不触及极小点。$\lambda = 1$ 时，耦合 Adam 停在 $1.5$，而
AdamW 被钉在 $1.0$，正好在盒子的边界上。

于是 $\lambda$ 的两种解释截然不同。在训练的噪声主导区间，AdamW 对所有坐标
施加均匀的每步收缩，而耦合 Adam 按梯度尺度扭曲它。在精确梯度不动点处，角色
反转：耦合 Adam 保住权重上高斯先验的最大后验（MAP）解
（:numref:`sec_mdl-maximum_likelihood`），而 AdamW 把 $\lambda$ 变成
$\ell_\infty$ 约束盒的半径 $1/\lambda$
:cite:`Xie.Li.2024`。练习
:exref:`ex_mdl-adaptive-stochastic-methods-adamw-linf` 把这个盒子直接与约束
优化联系起来。

## 预热
:label:`subsec_mdl-schedules-warmup`

在 $t = 1$ 步，Adam 偏差校正后的矩为
$\hat{\mathbf{m}}_1 = \mathbf{g}_1$ 与
$\hat{\mathbf{v}}_1 = \mathbf{g}_1^2$，所以更新就是
$\eta\,\mathrm{sign}(\mathbf{g}_1)$——在每个坐标上都是满额 $\eta$ 的一步。
一个梯度为 $10^{-6}$ 的坐标走得和一个梯度为 $10^3$ 的坐标一样远，而依据只是
一个小批量。**预热**（warmup）让步长在训练的开头几步从近零爬升
:cite:`Goyal.Dollar.Girshick.ea.2017`，把这些早期更新保持得很小。人们很容易
把这种早期不稳定归咎于预条件子 $\hat{\mathbf{v}}_t$——它在 $t = 1$ 时只
依赖一个样本。一个简单的实验表明另有所因。

大小为 $\eta$ 的一步真的太大吗？对梯度一致的坐标并非如此，其稳态步长同样是
$\eta$。但对梯度为纯噪声的坐标，这是无用功。为了度量这种无用功有多大，我们
每步抽取 $2 \times 10^4$ 个来自 $\mathcal{N}(0, 1)$ 的独立梯度坐标，运行
默认的 Adam，并以 $\eta$ 为单位跟踪更新的均方根。我们比较四条曲线：标准
Adam；用精确方差 $\sigma^2 = 1$ 替换 $\hat{\mathbf{v}}_t$ 的 Adam（完全消除
预条件子估计误差）；去掉两个偏差校正的 Adam；以及乘以前 $20$ 步线性预热的
Adam。

```{.python .input #mdl-adaptive-stochastic-methods-warmup}
n, T, beta1, beta2, eps, T_w = 20_000, 3000, 0.9, 0.999, 1e-8, 20
m, v = np.zeros(n), np.zeros(n)
rms = {'Adam': [], 'exact variance': [], 'no bias correction': [],
       f'warmup over {T_w} steps': []}
for t in range(1, T + 1):
    g = rng.standard_normal(n)                      # pure noise, sigma = 1
    m = beta1 * m + (1 - beta1) * g
    v = beta2 * v + (1 - beta2) * g * g
    m_hat, v_hat = m / (1 - beta1**t), v / (1 - beta2**t)
    step = m_hat / (np.sqrt(v_hat) + eps)          # Adam's update / eta
    for r, u in zip(rms.values(), (step, m_hat, m / (np.sqrt(v) + eps),
                                   min(1.0, t / T_w) * step)):
        r.append(np.sqrt(np.mean(u**2)))
d2l.plot(np.arange(1, T + 1), list(rms.values()), 't', 'RMS update / eta',
         legend=list(rms), xscale='log')
ts = (1, 2, 3, 10, 20, 30, 100, 1000, 3000)
print(f'{"t:":24s}' + ''.join(f'{t:>6d}' for t in ts))
for name, r in rms.items():
    print(f'{name + ":":24s}' + ''.join(f'{r[t - 1]:6.2f}' for t in ts))
```

标准 Adam 以 $1.00\,\eta$ 的 RMS 更新出发，到 $t = 10$ 降到
$0.33\,\eta$，并在约五十步内稳定于
$\sqrt{(1 - \beta_1)/(1 + \beta_1)}\,\eta = 0.23\,\eta$——独立单位噪声的
指数移动平均的稳态大小。在纯噪声坐标上，Adam 的开头几步大约是稳态大小的
四倍，这一瞬态持续约十步。

是带噪的预条件子的错吗？第二条曲线说不是。用精确方差替换
$\hat{\mathbf{v}}_t$，每一步的 RMS 更新在 $0.01$（$2 \times 10^4$ 个坐标的
抽样噪声）以内不变。四倍的膨胀来自*动量*平均，它需要约
$1/(1 - \beta_1) = 10$ 步来平均掉独立噪声。预条件子在 $t = 1$ 真正做的，是
把不同尺度的坐标拉平；当所有坐标共享 $\sigma = 1$ 时，这一效应是隐藏的。

偏差校正因为重要得多。没有它，开头的更新跳到
$3.16\,\eta$——与 :numref:`fig_mdl-opt-bias-correction` 中的
$(1 - \beta_1)/\sqrt{1 - \beta_2}$ 因子相符——而且瞬态从十步拉长到几百步：
$t = 100$ 时更新仍在 $0.75\,\eta$ 附近，$t = 1000$ 时是 $0.29\,\eta$，因为
未校正的 $\mathbf{v}_t$ 在缓慢的 $1/(1 - \beta_2) = 1000$ 时间尺度上填充。
一个未校正的优化器需要千步级的预热，仅仅为了抵消它自己的零初始化。有了
偏差校正，短短 $20$ 步的线性斜坡就驯服了剩余部分，使预热曲线全程保持在
$0.26\,\eta$ 以下。

这解释了几十步的预热，却解释不了大规模训练中常用的几千步。更长的预热回应的
是这个噪声模型中缺席的第二个机制：曲率。步长只有在最陡曲率方向施加的上限
$2/\lambda_{\max}$ 之下才稳定
（:numref:`subsec_mdl-quadratic-model`）。随机初始化之后不久，该曲率可能
异常大且变化迅速，因此训练后期安全的步长起初可能不稳定。
:numref:`subsec_scheduler-warmup` 在一个真实神经网络上重温这两个机制，并
直接测量开头的步长。

## 结构化预条件子
:label:`subsec_mdl-preconditioning-ladder`

### Kronecker 因子

我们那个旋转的山谷击败了每一个对角预条件子。本节所有方法共享预条件形式
$\mathbf{x}_{t+1} = \mathbf{x}_t - \eta\, \mathbf{P}_t^{-1} \mathbf{g}_t$，
其中 $\mathbf{P}_t$ 为正定矩阵：梯度下降取 $\mathbf{P} = \mathbf{I}$，牛顿法
取 Hessian $\nabla^2 f$，Adam 则取从过去梯度估计的对角矩阵。完整的曲率矩阵
能捕捉沿任何方向——无论是否与坐标轴对齐——的陡峭程度，但它大到无法存储。
单个 $4096 \times 4096$ 的权重矩阵已有 $1.7 \times 10^7$ 个参数；它的完整
曲率矩阵将包含 $2.8 \times 10^{14}$ 个元素，双精度下大约需要两个 PB。

让中间道路成为可能的是神经网络参数以矩阵的方式组织。考虑线性层
$\mathbf{y} = \mathbf{W}\mathbf{a}$，权重矩阵
$\mathbf{W} \in \mathbb{R}^{m \times n}$，输入 $\mathbf{a} \in \mathbb{R}^n$，
输出梯度
$\boldsymbol{\delta} = \partial\ell/\partial\mathbf{y} \in \mathbb{R}^m$。
关于 $\mathbf{W}$ 的梯度是秩一外积
$\boldsymbol{\delta}\mathbf{a}^\top$。记 $\mathrm{vec}(\mathbf{V})$ 为把矩阵
$\mathbf{V}$ 的列堆叠而成的向量，我们有
$\mathrm{vec}(\boldsymbol{\delta}\mathbf{a}^\top) = \mathbf{a} \otimes \boldsymbol{\delta}$，
其中 **Kronecker 积** $\mathbf{B} \otimes \mathbf{D}$ 是 $(i, j)$ 块为
$b_{ij}\mathbf{D}$ 的块矩阵。

这一层的外积曲率——Fisher 信息矩阵
$\mathbb{E}[\nabla\log p\,\nabla\log p^\top]$（将在
:numref:`sec_mdl-maximum_likelihood` 研究）中对应 $\mathbf{W}$ 的块——因此是
$\mathbb{E}\bigl[(\mathbf{a}\mathbf{a}^\top) \otimes (\boldsymbol{\delta}\boldsymbol{\delta}^\top)\bigr]$。
**K-FAC** :cite:`Martens.Grosse.2015` 用 Kronecker 积
$\mathbf{S}_{\mathrm{in}} \otimes \mathbf{S}_{\mathrm{out}}$ 逼近这个期望，
其中 $\mathbf{S}_{\mathrm{in}} = \mathbb{E}[\mathbf{a}\mathbf{a}^\top]$
是 $n \times n$，
$\mathbf{S}_{\mathrm{out}} = \mathbb{E}[\boldsymbol{\delta}\boldsymbol{\delta}^\top]$
是 $m \times m$。若输入与输出梯度统计独立，这一分解将是精确的；没人指望在
训练过的网络中如此，但这个近似因可以廉价求逆而被采纳。

具体地，Kronecker 积的逆直接作用在未堆叠的梯度矩阵上。对对称可逆的因子，

$$
\bigl(\mathbf{S}_{\mathrm{in}} \otimes \mathbf{S}_{\mathrm{out}}\bigr)^{-1} \mathrm{vec}(\mathbf{V})
= \mathrm{vec}\bigl(\mathbf{S}_{\mathrm{out}}^{-1}\, \mathbf{V}\, \mathbf{S}_{\mathrm{in}}^{-1}\bigr).
$$
:eqlabel:`eq_mdl-opt-kronecker`

为验证这个恒等式，把乘积
$\mathbf{D}\mathbf{V}\mathbf{B}$ 的第 $j$ 列写成
$\sum_k b_{kj}\, \mathbf{D}\mathbf{v}_k$，其中 $\mathbf{v}_k$ 是 $\mathbf{V}$
的第 $k$ 列。堆叠这些列得到块乘积
$(\mathbf{B}^\top \otimes \mathbf{D})\,\mathrm{vec}(\mathbf{V})$，故
$\mathrm{vec}(\mathbf{D}\mathbf{V}\mathbf{B}) = (\mathbf{B}^\top \otimes \mathbf{D})\,\mathrm{vec}(\mathbf{V})$。
利用 $(\mathbf{B} \otimes \mathbf{D})^{-1} = \mathbf{B}^{-1} \otimes \mathbf{D}^{-1}$
以及因子的对称性，取
$\mathbf{B} = \mathbf{S}_{\mathrm{in}}^{-1}$ 与
$\mathbf{D} = \mathbf{S}_{\mathrm{out}}^{-1}$ 便得
:eqref:`eq_mdl-opt-kronecker`。这样，一个有
$(mn)^2$ 个元素的曲率矩阵通过两个大小为 $n$ 和 $m$ 的适度的逆来求逆与应用。
下面的单元比较了我们的 $4096 \times 4096$ 层的存储量与运算量。

```{.python .input #mdl-adaptive-stochastic-methods-kronecker-factors}
m = n = 4096
print(f'stored entries: full {(m * n)**2:.1e}, two factors {m**2 + n**2:.1e}')
print(f'flops to invert: full {(m * n)**3:.1e}, two factors {m**3 + n**3:.1e}')
```

分解把存储从 $2.8 \times 10^{14}$ 个元素降到
$3.4 \times 10^7$，并把求逆代价从 $4.7 \times 10^{21}$
次运算降到约 $1.4 \times 10^{11}$。

### K-FAC、Shampoo 与 Muon

Kronecker 恒等式留下两个开放的选择：分解哪些矩阵，以及对它们取什么指数。
现代结构化优化器共享双边预条件形式
$\mathbf{G} \mapsto \mathbf{P}_{\mathrm{l}}^{-a}\mathbf{G}\,\mathbf{P}_{\mathrm{r}}^{-a}$，
作用在一层的梯度矩阵 $\mathbf{G}$ 上（粗体，以区别于遗憾分析中标量梯度界
$G$）。它们合起来构成从 Adam 的对角缩放到矩阵级归一化的自然阶梯。

K-FAC 以指数 $a = 1$ 从层输入和输出梯度的二阶矩构造其因子。它用 Fisher 信息
矩阵逼近预条件——即**自然梯度** :cite:`Amari.1998`，也就是以 Fisher 矩阵为
度量的 AdaGrad 度量视角。对 softmax 交叉熵与平方损失，Fisher 矩阵（标签从
模型采样）与 Gauss–Newton 矩阵重合，后者是 Hessian 的半正定近似，丢掉了涉及
网络二阶导数的项。因此对这些损失，K-FAC 逼近的是真实的曲率。

**Shampoo** :cite:`Gupta.Koren.Singer.2018` 则以 AdaGrad 的精神直接从累积的
梯度矩阵构造其左右因子，取
$\mathbf{P}_{\mathrm{l}} = \sum_t \mathbf{G}_t\mathbf{G}_t^\top$ 与
$\mathbf{P}_{\mathrm{r}} = \sum_t \mathbf{G}_t^\top\mathbf{G}_t$，
指数 $a = \tfrac14$。**Muon** :cite:`Jordan.Jin.Boza.ea.2024` 可视为无记忆的
Shampoo：只用当前矩阵
$\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$（设其为方阵且
可逆），

$$
\bigl(\mathbf{G}\mathbf{G}^\top\bigr)^{-1/4}\, \mathbf{G}\, \bigl(\mathbf{G}^\top\mathbf{G}\bigr)^{-1/4}
= \mathbf{U}\boldsymbol{\Sigma}^{-1/2}\, \boldsymbol{\Sigma}\, \boldsymbol{\Sigma}^{-1/2}\mathbf{V}^\top
= \mathbf{U}\mathbf{V}^\top ,
$$

即 $\mathbf{G}$ 的极化因子。它保持 $\mathbf{G}$ 的奇异向量同时把每个奇异值
置一。Adam 拉平更新的坐标，Muon 拉平其奇异方向——并且与逐坐标归一化不同，
这一映射与行列的正交旋转交换（练习
:exref:`ex_mdl-adaptive-stochastic-methods-rotation-sensitivity`d）。把这一
正交化施加于动量矩阵的实用优化器 Muon 见正文（:numref:`sec_muon`），而仅用
矩阵乘法计算极化因子的 Newton–Schulz 迭代在
:numref:`subsec_mdl-orthogonalized-updates` 中分析。

这三个方法没有一个能复现完整的牛顿法。Muon 不存储二阶矩矩阵，每步只需少数
几次矩阵乘积，而 K-FAC 与 Shampoo 要对两个因子求逆或取矩阵根，通常把这一
代价分摊到若干步上。此外，本节每一条正面结果都假设曲率或与坐标轴对齐，或与
各层的 Kronecker 结构对齐。由于深度神经网络的真实曲率既非对角也非固定，
解释这些自适应方法在实践中为何表现如此之好仍是一个活跃的开放问题。

## 小结

把每个坐标的更新除以其过去梯度的均方根——贯穿 AdaGrad、RMSProp 与 Adam 的
共同线索——在曲率与坐标轴对齐时消除条件数。$\epsilon = 0$ 时，Adam 的迭代
对逐坐标缩放严格不变，使得仅缩放在对齐的山谷上以数量级优势击败调到最优的
重球法。然而把山谷旋转 $45^\circ$，这一优势便消失：仅缩放永不收敛，带动量的
Adam 所需步数大约是重球法的两倍。

遗忘过去的梯度带来进一步的微妙之处。在周期性的凸损失序列上，Adam 短暂的
二阶矩记忆可以把它驱赶到定义域的最坏点，AMSGrad 的运行最大值修复了这一
失败。带权重衰减时，让 $\ell_2$ 惩罚经过 Adam 使每个坐标的收缩与其梯度大小
成反比，同时保住 MAP 不动点；AdamW 解耦衰减，让每个坐标每步均匀收缩，在
精确梯度不动点处把 $\lambda$ 变成 $\ell_\infty$ 盒子的半径 $1/\lambda$。

最后，Adam 在纯噪声坐标上的开头更新大约是其稳态大小的四倍，原因是动量平均
而非预条件子，而去掉偏差校正会在几百步内把膨胀推得更远；实践中更长的预热
针对的是早期曲率。超越对角缩放，K-FAC、Shampoo、Muon 等 Kronecker 分解的
预条件子用两个紧凑因子捕捉权重矩阵内跨坐标的结构，其中 Muon 拉平一层更新的
奇异方向。

## 练习

1. **度量视角下的 AdaGrad。** :numref:`sec_mdl-gradient-based-optimization`
   的练习 :exref:`ex_mdl-gradient-based-optimization-show-that-is-de`b 证明了
   在范数
   $\|\mathbf{d}\|_{\mathbf{P}} = \sqrt{\mathbf{d}^\top \mathbf{P} \mathbf{d}}$
   下最陡下降方向与 $-\mathbf{P}^{-1}\nabla f$ 成正比。
    1. 取
       $\mathbf{P}_t = \mathrm{diag}\bigl(\sqrt{\mathbf{s}_t}\bigr) + \epsilon \mathbf{I}$，
       其中 $\mathbf{s}_t = \sum_{\tau \le t} \mathbf{g}_\tau^2$，
       恢复 :eqref:`eq_mdl-opt-adagrad`。
    1. 把目标 $f$ 换成 $cf$（常数 $c > 0$）并取 $\epsilon = 0$。AdaGrad 的
       更新如何变化？若 $\mathbf{P}_t$ 由 $\mathbf{s}_t$ 而非
       $\sqrt{\mathbf{s}_t}$ 构造呢？把两者分别与梯度下降和牛顿法比较。
    1. 设某坐标的梯度 i.i.d.，且
       $\mathbb{E}[g_{t,i}^2] = \sigma^2$。在这两种选择下，该坐标的有效步长
       在 $t$ 中衰减多快，它与 $\sigma$ 的依赖关系如何？
   :exlabel:`ex_mdl-adaptive-stochastic-methods-adagrad-metric-view`

1. **集中的梯度与 AdaGrad 的界。** 在常数因子之内，调好全局步长的投影在线
   梯度下降在 $\|\mathbf{g}_t\| \le G$ 时，于欧氏直径 $D_2$ 的凸集上有遗憾
   $D_2 G \sqrt{T}$（练习
   :exref:`ex_mdl-adaptive-stochastic-methods-regret-ogd`）。
   对角 AdaGrad 的遗憾为
   $D_\infty \sum_{i=1}^{d} \sqrt{\sum_{t=1}^{T} g_{t,i}^2}$，其中
   $D_\infty$ 是集合在 $\ell_\infty$ 范数下的直径
   :cite:`Duchi.Hazan.Singer.2011`。取方盒 $[-1, 1]^d$ 与 one-hot 梯度：每步
   一个坐标 $i$（以独立抽取的概率 $p_i$ 选出）收到梯度 $+1$ 或 $-1$，其余
   坐标收到 $0$。
    1. 计算两个界。对 AdaGrad，用詹森不等式对每个平方根的期望封界，并证明
       AdaGrad 的界与梯度下降的界之比至多为
       $\sum_i \sqrt{p_i}/\sqrt{d}$。
    1. 对均匀的 $p_i$ 以及 $d = 10^4$、$\alpha \in \{1, 2, 3\}$ 的齐普夫频率
       $p_i \propto i^{-\alpha}$ 计算这个比值。
    1. 自然文本中的词频服从指数 $\alpha \approx 1$ 的齐普夫定律，此时你的
       比值约为 $0.63$。词袋模型能获得 :numref:`subsec_mdl-per-coordinate`
       中 $\sqrt{d}$ 因子的多少？哪种梯度质量的分布能全部获得？
   :exlabel:`ex_mdl-adaptive-stochastic-methods-concentrated-gradients`

1. **手推 Reddi 例子。** 取 $C = 4$、$\beta_1 = 0$、命题中的
   $\beta_2 = 1/(1 + C^2) = 1/17$，且不加偏差校正，如 `online` 中那样。
    1. 设固定步长 $\eta$、迭代点在 $[-1, 1]$ 内部、$v_t$ 进入其周期模式。记
       $v_a$ 为 $+C$ 步之后 $v$ 的值，闭式求解 $v_a$ 的三步递推，导出周期值
       $15.12$、$1.83$、$1.05$ 以及正文中的三个位移。计算 SGD 的三步
       $\eta g_t/C$。相对 SGD，Adam 放大了哪些步，为什么？
    1. AMSGrad 把 $v_t$ 换成
       $\tilde{v}_t = \max(\tilde{v}_{t-1}, v_t)$。证明只要 $\eta_t$ 不增，
       其有效步长 $\eta_t/\sqrt{\tilde{v}_t}$ 在 $t$ 中也不增。在周期区间中
       计算它的三个位移，并证明净位移为 $-0.51\,\eta$。
    1. 命题对步长 $\eta_t = \eta/\sqrt{t}$ 需要
       $\eta < \sqrt{1 - \beta_2}$。指出它在哪里被用到：从 $x = 1$ 开始一个
       周期，用 $+C$ 梯度之后的 $v \ge (1-\beta_2)C^2$ 证明周期的第一步落在
       $(0, 1)$ 内，从而投影不对它起作用。
   :exlabel:`ex_mdl-adaptive-stochastic-methods-reddi-by-hand`

1. **在线梯度下降的遗憾。** ● 投影在线梯度下降按
   $\mathbf{x}_{t+1} = \Pi_{\mathcal{C}}(\mathbf{x}_t - \eta_t \mathbf{g}_t)$
   进行，其中 $\mathbf{g}_t = \nabla f_t(\mathbf{x}_t)$，$\Pi_{\mathcal{C}}$
   是到直径为 $D$ 的闭凸集 $\mathcal{C}$ 的欧氏投影，
   $\|\mathbf{g}_t\| \le G$，步长 $\eta_t$ 不增
   :cite:`Zinkevich.2003`。
    1. 证明遗憾满足

       $$\sum_{t=1}^{T} f_t(\mathbf{x}_t) - \min_{\mathbf{x} \in \mathcal{C}} \sum_{t=1}^{T} f_t(\mathbf{x}) \;\le\; \frac{D^2}{2\eta_T} + \frac{G^2}{2} \sum_{t=1}^{T} \eta_t.$$

       从
       $f_t(\mathbf{x}_t) - f_t(\mathbf{x}) \le \mathbf{g}_t^\top(\mathbf{x}_t - \mathbf{x})$
       出发，并利用投影不增大到 $\mathcal{C}$ 中点的距离这一事实。
    1. 证明 $\eta_t = D/(G\sqrt{t})$ 给出至多
       $\tfrac32 DG\sqrt{T}$ 的遗憾，而对 $\eta_t = c/t$，对每个 $c > 0$，
       界随 $T$ 线性增长。
    1. 把这两个界与练习
       :exref:`ex_mdl-adaptive-stochastic-methods-adagrad-metric-view`c 的
       衰减率结合起来，解释 AdaGrad 为何除以 $\sqrt{\mathbf{s}_t}$ 而非
       $\mathbf{s}_t$。
   :exlabel:`ex_mdl-adaptive-stochastic-methods-regret-ogd`

1. [code] **旋转敏感性。** ● 使用
   `#adaptive-stochastic-methods-adam-vs-gd` 单元中的 `rotated`、`run` 与各
   更新工厂。
    1. 证明梯度下降与重球法在 $\mathbf{A}_\theta$ 上从
       $\mathbf{R}_\theta(1, 1)^\top$ 出发的迭代点，是它们在对齐山谷上的
       迭代点乘以 $\mathbf{R}_\theta$，从而其步数不依赖于 $\theta$。
    1. 对 $\theta = \pi/4$ 处的 $\beta_1 = 0$，在表格网格的每个 $\eta$ 下
       打印 $40{,}000$ 步后的 $f$，并与正文的值 $250\,\eta^2$ 比较。Adam 的
       哪个成分提供了它对梯度下降剩余的优势？
    1. 在 $\theta = \pi/16$ 处打印 Adam 的逐坐标有效步长。为什么连这么小的
       旋转也会消除 Adam 在对齐山谷上建立起的大部分步长比？
    1. :numref:`sec_mdl-gradient-based-optimization` 的练习
       :exref:`ex_mdl-gradient-based-optimization-steepest-other-norms`
       把 $-\mathrm{sign}(\mathbf{g})$ 识别为 $\ell_\infty$ 范数下的最陡
       方向，把 $-\mathbf{U}\mathbf{V}^\top$ 识别为谱范数下的最陡方向，其中
       $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$。证明
       $\beta_1 = \beta_2 = 0$、$\epsilon = 0$ 的 Adam 沿
       $-\mathrm{sign}(\mathbf{g}_t)$ 走步。再设 $\mathbf{Q}_1$ 与
       $\mathbf{Q}_2$ 为正交阵，证明映射
       $\mathbf{G} \mapsto \mathbf{U}\mathbf{V}^\top$ 与
       $\mathbf{G} \mapsto \mathbf{Q}_1 \mathbf{G} \mathbf{Q}_2$ 交换，并给出
       一个符号映射不与之交换的 $2 \times 2$ 例子。这对 Muon 相对 Adam 的
       旋转敏感性意味着什么？
   :exlabel:`ex_mdl-adaptive-stochastic-methods-rotation-sensitivity`

1. [extended] **AdamW 的隐式 $\ell_\infty$ 约束。** ●●
   :numref:`subsec_mdl-decoupled-weight-decay` 的命题发现，AdamW 的不动点
   位于盒子 $|w_i| < 1/\lambda$ 内，且在 $\epsilon \to 0$ 时，凡梯度不为零
   处都落在其边界上。:citet:`Xie.Li.2024` 证明：若全批 AdamW 满足
   $\beta_1 \le \beta_2$、步长调度不增且其和发散，则它收敛到的极限是
   $\min_{\mathbf{w}} \ell(\mathbf{w})$ 在约束
   $\|\mathbf{w}\|_\infty \le 1/\lambda$ 下的 KKT 点。
    1. 可行的 $\mathbf{w}$ 是此问题的 KKT 点
       （:numref:`sec_mdl-constrained-optimization-duality` 一般性地推导这些
       条件），当每个坐标满足：若 $|w_i| < 1/\lambda$ 则
       $\partial_i \ell(\mathbf{w}) = 0$；若 $|w_i| = 1/\lambda$ 则
       $w_i\, \partial_i \ell(\mathbf{w}) \le 0$。证明在这样的点处没有可行
       方向在一阶上降低 $\ell$。
    1. 在 AdamW 条件 :eqref:`eq_mdl-opt-adamw-fixed-point` 中取
       $\epsilon = 0$（定理的设置）。证明梯度
       $\partial_i \ell \ne 0$ 的坐标满足 KKT 条件。为什么单凭该条件不能
       说明梯度为零的坐标满足 $|w_i| \le 1/\lambda$？
    1. 生成线性可分的逻辑回归数据：$n = 100$、$d = 5$、特征为标准正态、标签
       $y_i = \mathrm{sign}(\mathbf{x}_i^\top \mathbf{w}_{\mathrm{true}})$，
       使未正则化的损失没有有限极小点。以 $\epsilon = 10^{-16}$ 运行全批
       AdamW $5 \times 10^4$ 步，$\eta$ 按余弦调度从 $10^{-2}$ 衰减到 $0$，
       $\lambda \in \{0.05, 0.1, 0.2\}$。把结果与投影梯度下降算出的盒约束
       问题的解比较（后者在每个梯度步后把每个坐标裁剪到
       $[-1/\lambda, 1/\lambda]$），并与 $\ell + \tfrac{\lambda}{2}\|\mathbf{w}\|^2$
       上的 Adam 比较。
    1. 用大小为 $10$ 和 $50$ 的小批量梯度重复 AdamW 运行。迭代点相对盒子
       落在哪里，为什么？
    1. 根据这些结果，$\lambda$ 在 AdamW 中控制什么？这与
       :numref:`sec_mdl-maximum_likelihood` 中对 $\lambda$ 的高斯先验解读
       有何不同？
   :exlabel:`ex_mdl-adaptive-stochastic-methods-adamw-linf`

1. **Kronecker 恒等式及其代价。** 对 $\mathrm{vec}$ 使用列堆叠。
    1. 通过写出乘积的第 $j$ 列证明
       $\mathrm{vec}(\mathbf{D}\mathbf{V}\mathbf{B}) = (\mathbf{B}^\top \otimes \mathbf{D})\,\mathrm{vec}(\mathbf{V})$，
       并证明
       $(\mathbf{B} \otimes \mathbf{D})(\mathbf{B}' \otimes \mathbf{D}') = (\mathbf{B}\mathbf{B}') \otimes (\mathbf{D}\mathbf{D}')$。
    1. 对对称可逆的因子推出 :eqref:`eq_mdl-opt-kronecker`。对非对称的因子，
       哪个公式取代它？对行堆叠又是哪个？
    1. 对一个 $m \times n$ 的层，数一数求逆并应用完整的 $mn \times mn$
       矩阵所需运算量，与求逆两个因子并按 :eqref:`eq_mdl-opt-kronecker`
       应用它们（$O(m^3 + n^3 + mn(m + n))$）相比。在 $m = n = 4096$ 以及
       $m = 4096$、$n = 16384$ 处计算这两个量。
    1. 对单个梯度
       $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$，取
       $\mathbf{P}_{\mathrm{l}} = \mathbf{G}\mathbf{G}^\top$ 与
       $\mathbf{P}_{\mathrm{r}} = \mathbf{G}^\top\mathbf{G}$。证明 Shampoo
       步 $\mathbf{P}_{\mathrm{l}}^{-1/4}\mathbf{G}\,\mathbf{P}_{\mathrm{r}}^{-1/4}$
       等于 $\mathbf{U}\mathbf{V}^\top$。当 $\mathbf{G}$ 不是方阵时，逆四次
       根必须是什么含义？结果保留了哪些奇异向量？

[Discussions](https://d2l.discourse.group/t/36829)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §35.5]{.kicker}

自适应方法<br>**AdaGrad · RMSProp · Adam 与偏差校正 · 尺度不变性 · 旋转敏感性 · AdamW · 预热 · K-FAC 与 Muon**
:::
:::

::: {.slide title="为什么单一全局学习率成为瓶颈"}
[Motivation]{.kicker}

::: {.cols .vc}
::: {.col}
现代神经网络拥有 $10^7$ 到 $10^{11}$ 个参数，其曲率在层间和坐标间相差数个数量级。在 $f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$ 上从 $(1, 1)$ 出发，要到 $f(\mathbf{x}) < 10^{-8}$：

- **最优单一折减步长的 GD（$\eta = 2/1001$）：** $6{,}160$ 步。
- **调好的重球动量：** $296$ 步。
- **逐坐标 RMS 缩放（对齐）：** **$22$ 步**，且 $\kappa$ 从 $10^3$ 增到 $10^5$ 只增加 $6$ 步。
- **旋转 $45^\circ$：** 仅缩放**永远**达不到 $10^{-8}$。
:::

::: {.col .fig}
@fig:mdl-opt-per-coordinate
:::
:::
:::

::: {.slide title="理想对角预条件与梯度代理对比"}
[Per-Coordinate Scaling]{.kicker}

::: {.cols .vc}
::: {.col}
在对角碗 $f(\mathbf{x}) = \tfrac12\sum_i h_i x_i^2$ 上，每个坐标按 $x_{t+1,i} = (1 - \eta_i h_i)x_{t,i}$ 更新：

- **对角牛顿理想：** 取 $\eta_i = 1/h_i$ 一步到达零并消除 $\kappa = h_{\max}/h_{\min}$。
- **未知且带噪的曲率：** 在深度学习中，$h_i$ 未知并被小批量噪声掩盖。
- **梯度 RMS 代理：** 由于 $|g_i| = h_i|x_i|$，把每步除以过去梯度的运行 RMS $\sqrt{v_{t,i}}$ 会自动给更陡的轴分配更小的步长。
:::

::: {.col .fig .big}
@fig:ch35-opt-diagonal-precond-proxy
:::
:::
:::

::: {.slide title="AdaGrad：逐坐标的累积归一化"}
[AdaGrad]{.kicker}

::: {.cols .vc}
::: {.col}
**AdaGrad** 逐元素累积平方梯度和 $\mathbf{s}_t$，并把每步除以 $\sqrt{s_{t,i}}$：

$$\mathbf{s}_t = \mathbf{s}_{t-1} + \mathbf{g}_t \odot \mathbf{g}_t, \qquad \mathbf{x}_{t+1} = \mathbf{x}_t - \frac{\eta}{\sqrt{\mathbf{s}_t} + \epsilon}\,\mathbf{g}_t$$

- **稀有 vs. 频繁特征：** $10^4$ 步之后，繁忙特征（$g_{t,1} = \pm 1$）得到的步长是 $\eta/100$，而只触发一次的稀有词嵌入得到完整步长 $\eta$。
- **对角度量：** $\mathbf{P}_t = \mathrm{diag}(\sqrt{\mathbf{s}_t})$ 下的最陡下降。
:::

::: {.col .fig}
@fig:ch35-opt-adagrad-rare-frequent
:::
:::
:::

::: {.slide title="在线凸遗憾与 AdaGrad 的内置衰减"}
[AdaGrad]{.kicker}

AdaGrad 为**在线凸优化**而设计，最小化累积遗憾 $\sum_{t=1}^T f_t(\mathbf{x}_t) - \min_{\mathbf{x}} \sum_{t=1}^T f_t(\mathbf{x})$：

- **坐标自适应遗憾界：** 在 $\ell_\infty$ 直径为 $D_\infty$ 的盒上（$D_2 = \sqrt{d}\,D_\infty$），在线梯度达到遗憾 $O(D_2 G\sqrt{T})$，而 AdaGrad 达到：
  $$\text{Regret}_T(\text{AdaGrad}) = O\!\left(D_\infty \sum_{i=1}^d \sqrt{\sum_{t=1}^T g_{t,i}^2}\right)$$
  当梯度质量集中在坐标的小子集上时（如齐普夫词频），AdaGrad 的界最多小 $\sqrt{d}$ 倍。
- **AdaGrad 为何在深度网络上停滞：** 在方差为 $\sigma^2$ 的持续小批量噪声下，累积和线性增长（$s_{t,i} \approx \sigma^2 t$），迫使有效步长 $\eta/(\sigma\sqrt{t})$ 无情衰减到零，哪怕优化器还远未到达极小点。
:::

::: {.slide title="RMSProp：平方的指数移动平均"}
[RMSProp]{.kicker}

::: {.cols .vc}
::: {.col}
**RMSProp** 把 AdaGrad 的全时段和换成平方梯度的指数移动平均（EMA）：

$$\mathbf{v}_t = \beta_2\,\mathbf{v}_{t-1} + (1 - \beta_2)\,\mathbf{g}_t^2, \qquad \mathbf{x}_{t+1} = \mathbf{x}_t - \frac{\eta}{\sqrt{\mathbf{v}_t} + \epsilon}\,\mathbf{g}_t$$

- **有限的记忆窗口：** 过去的平方梯度每 $k_{1/2} = \frac{\log 2}{1 - \beta_2}$ 步权重减半（$\beta_2 = 0.9$ 时约 $7$ 步，$\beta_2 = 0.999$ 时约 $693$ 步）。
- **不消失的步长：** 平稳噪声下有效步长保持有界地远离零，并能追踪变化的曲率。
:::

::: {.col .fig}
@fig:ch35-opt-rmsprop-ema-window
:::
:::
:::

::: {.slide title="Adam：动量与 RMS 归一化的结合"}
[Adam]{.kicker}

::: {.cols .vc}
::: {.col}
**Adam** 把 RMSProp 的二阶矩 EMA $\mathbf{v}_t$ 与一阶矩动量 EMA $\mathbf{m}_t$ 配对，并对两者的零初始化加以校正：

$$\hat{\mathbf{m}}_t = \frac{\mathbf{m}_t}{1 - \beta_1^t}, \quad \hat{\mathbf{v}}_t = \frac{\mathbf{v}_t}{1 - \beta_2^t}, \quad \mathbf{x}_{t+1} = \mathbf{x}_t - \eta\,\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon}$$

- **标准默认值：** $\beta_1 = 0.9$（半衰期约 $7$ 步）、$\beta_2 = 0.999$（半衰期约 $693$ 步）、$\epsilon = 10^{-8}$。
- **双重作用：** $\hat{\mathbf{m}}_t$ 在按 $\sqrt{\hat{\mathbf{v}}_t}$ 重新缩放之前平均掉高频振荡。
:::

::: {.col .fig}
@fig:ch35-opt-adam-dual-moment-flow
:::
:::
:::

::: {.slide title="为什么零初始化需要偏差校正"}
[Adam]{.kicker}

::: {.cols .vc}
::: {.col}
若平方梯度尺度平稳（$\mathbb{E}[\mathbf{g}_\tau^2] = \overline{\mathbf{g}^2}$），对几何级数求和给出：

$$\mathbb{E}[\mathbf{v}_t] = (1 - \beta_2)\,\overline{\mathbf{g}^2}\sum_{\tau=1}^t \beta_2^{t-\tau} = \big(1 - \beta_2^t\big)\,\overline{\mathbf{g}^2}$$

- 在 $\beta_2 = 0.999$ 时，$\mathbf{v}_{10}$ 只持有 $\overline{\mathbf{g}^2}$ 的 $1\%$，$\mathbf{v}_{1000}$ 也只持有 $63\%$。
- **无校正时的步长膨胀：** 去掉两个校正会把更新乘以 $\frac{1 - \beta_1^t}{\sqrt{1 - \beta_2^t}}$，从 $3.16\times$（$t=1$）出发，在 $t=12$ 达到峰值 **$6.6\times$**，因为 $\mathbf{m}_t$ 的填充比 $\mathbf{v}_t$ 快 $100\times$。
:::

::: {.col .fig}
@fig:mdl-opt-bias-correction
:::
:::
:::

::: {.slide title="Adam 的精确坐标尺度不变性"}
[Scale Invariance]{.kicker}

::: {.cols .vc}
::: {.col}
当 $\epsilon = 0$ 且 $\nabla\tilde{f}(\mathbf{x}) = \mathrm{diag}(c_1, \ldots, c_d)\nabla f(\mathbf{x})$（$c_i > 0$）时，EMA 的线性给出 $\tilde{m}_{t,i} = c_i m_{t,i}$ 与 $\tilde{v}_{t,i} = c_i^2 v_{t,i}$：

$$\frac{\hat{\tilde{m}}_{t,i}}{\sqrt{\hat{\tilde{v}}_{t,i}}} = \frac{c_i\,\hat{m}_{t,i}}{\sqrt{c_i^2\,\hat{v}_{t,i}}} = \frac{\hat{m}_{t,i}}{\sqrt{\hat{v}_{t,i}}}$$

- **完全相同的轨迹：** $\tfrac12(x_1^2 + 1000\,x_2^2)$ 上从 $(1, 1)$ 出发的 Adam，与圆碗 $\tfrac12(x_1^2 + x_2^2)$ 上的 Adam 走出完全相同的路径 $x_{t,1} = x_{t,2}$。
:::

::: {.col .fig}
@fig:ch35-opt-adam-scale-invariance
:::
:::
:::

::: {.slide title="尺度不变性的后果与界限"}
[Scale Invariance]{.kicker}

把尺度不变性定理应用于 $f(\mathbf{x}) = \tfrac12\sum_{i=1}^d h_i x_i^2$，既解释了 Adam 在对齐山谷上的强项，也解释了它的结构性边界：

- **每个对齐的山谷都是圆碗：** 由于 $\nabla f(\mathbf{x}) = \mathrm{diag}(h)\,\mathbf{x}$ 是各向同性球 $\tfrac12\|\mathbf{x}\|^2$ 的梯度按 $c_i = h_i$ 缩放的结果，$\tfrac12(x_1^2 + 1000\,x_2^2)$ 上从 $(1, 1)$ 出发的 Adam 与 $\tfrac12(x_1^2 + x_2^2)$ 上的 Adam 走出*完全相同的轨迹* $x_{t,1} = x_{t,2}$。
- **距离取代曲率：** 由于早期的每步让每个坐标移动约 $\pm\eta$、与 $h_i$ 无关，迭代次数按初始距离 $\|\mathbf{x}_0\|_\infty / \eta$ 而非 $\kappa = h_{\max}/h_{\min}$ 缩放。
- **不变性的三条边界：**
  1. 一旦 $|g_{t,i}| \lesssim \epsilon$，$\epsilon > 0$ 就打破不变性。
  2. Adam 一般*不是*符号下降：它只在 $t=1$、$\beta_1 = \beta_2 = 0$、或 $|g_{t,i}|$ 在 $\hat{v}_t$ 的记忆内恒定时才归结为 $-\eta\,\mathrm{sign}(\mathbf{g}_t)$。
  3. 不变性只对*对角*坐标缩放成立，在正交旋转下失效。
:::

::: {.slide title="公平基准：对齐山谷 vs. 45° 旋转山谷"}
[Rotation Sensitivity]{.kicker}

我们在对齐山谷与旋转 $\theta = 45^\circ$ 的山谷上，把调到最优的 GD 与重球法（给定精确特征值 $\mu = 1, L = 1000$）与 Adam 的 7 点学习率扫描（$\beta_1 = 0$ 仅缩放 vs. $\beta_1 = 0.9$）比较：

@!mdl-adaptive-stochastic-methods-the-running-example-aligned-and-rotated-1
:::

::: {.slide title="剖析基准：鲁棒性 vs. 旋转"}
[Rotation Sensitivity]{.kicker}

::: {.cols .vc}
::: {.col}
- **对齐（$\theta = 0^\circ$）：** 仅缩放 Adam（$\beta_1 = 0$）以 **$22$ 步**完成，默认 Adam（$\beta_1 = 0.9$）在 $100\times$ 范围的 $\eta$ 上以 $165$–$205$ 步完成。
- **旋转（$\theta = 45^\circ$）：** GD（$6{,}160$ 步）与重球法（$296$ 步）旋转不变，而仅缩放 Adam 锁入二循环，默认 Adam 减速到 $559$–$12{,}862$ 步。
- **为何 $45^\circ$ 打破对角缩放：** 陡峭模态 $(-1, 1)/\sqrt{2}$ 在两个轴上的投影相等，使 $\hat{v}_{t,1} \approx \hat{v}_{t,2}$，对角预条件子坍缩为一个标量。
:::

::: {.col .fig .big}
@fig:ch35-opt-rotated-valley-failure
:::
:::
:::

::: {.slide title="跨曲率比的有效步长"}
[Rotation Sensitivity]{.kicker}

在对齐山谷上（$\beta_1 = 0, \eta = 0.1, \epsilon = 0$），Adam 在第 1 步仅凭梯度幅值就发现了 $1000{:}1$ 的曲率比：

@!mdl-adaptive-stochastic-methods-the-running-example-aligned-and-rotated-2

- 把 $\kappa$ 增大 $10^5\times$（$1$ $\to$ $10^3$ $\to$ $10^5$）只增加 $14$ 步（$40$ $\to$ $48$ $\to$ $54$），而把 $\mathbf{x}_0$ 移远 $100\times$（$1$ $\to$ $100$）却把步数乘上约 $86\times$（$48$ $\to$ $4{,}145$）。
:::

::: {.slide title="Reddi 的凸反例：Adam 何时发散"}
[Convergence Limits]{.kicker}

::: {.cols .vc}
::: {.col}
在 $x \in [-1, 1]$ 上，考虑 3 周期的凸损失 $(+4x, -x, -x)$，其斜率在每个周期内之和为 $+2$，唯一最优解为 $x^\star = -1$：

- **短的 EMA 记忆（$\beta_2 = 1/17, \beta_1 = 0$）：** 跨 $(+4, -1, -1)$，$\sqrt{v_t}$ 稳定在 $(3.89, 1.35, 1.02)$，产生归一化步长 $-1.03\eta, +0.74\eta, +0.98\eta$（朝最坏点 $x = +1$ 的净漂移 **$+0.69\eta > 0$**）。
- **AMSGrad 修复：** 用运行最大值 $\tilde{v}_t = \max(\tilde{v}_{t-1}, v_t)$ 把 $\sqrt{\tilde{v}_t}$ 钉在 $3.89$，恢复朝 $x^\star = -1$ 的净漂移 $-0.51\eta$。
:::

::: {.col .fig .big}
@fig:ch35-opt-reddi-cycle-drift
:::
:::
:::

::: {.slide title="AMSGrad 用运行最大值恢复收敛"}
[Convergence Limits]{.kicker}

**AMSGrad** 通过把分母中的 $\mathbf{v}_t$ 换成其运行最大值 $\tilde{\mathbf{v}}_t = \max(\tilde{\mathbf{v}}_{t-1}, \mathbf{v}_t)$ 修复 Reddi 反例，保证有效步长 $\eta_t / \sqrt{\tilde{\mathbf{v}}_t}$ 不增：

@!adaptive-stochastic-methods-reddi

- $\tilde{v}_t$ 钉在 $15.12$ 时，三步变为 $-1.03\eta, +0.26\eta, +0.26\eta$（朝 $x^\star = -1$ 的净漂移 $-0.51\eta$），与 SGD 一致，而标准 Adam 锁定在 $x = +1$。
:::

::: {.slide title="自适应方法中的权重衰减：耦合 vs. AdamW"}
[Decoupled Weight Decay]{.kicker}

在普通 SGD 中，给损失加 $\ell_2$ 惩罚 $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$（$\mathbf{g}_t \leftarrow \mathbf{g}_t + \lambda\mathbf{w}_t$）与每步把权重乘以 $(1 - \eta\lambda)$ 完全相同。在 Adam 中，让 $\lambda\mathbf{w}_t$ 经过预条件子 $\sqrt{\hat{\mathbf{v}}_t}$ 会把衰减耦合到梯度尺度上：

$$\text{Coupled ($\ell_2$ inside Adam):}\quad \Delta w_{t,i}^{\mathrm{decay}} = -\frac{\eta\lambda}{\sqrt{\hat{v}_{t,i}} + \epsilon}\,w_{t,i} \qquad \text{vs.} \qquad \text{Decoupled (AdamW):}\quad \Delta w_{t,i}^{\mathrm{decay}} = -\eta\lambda\,w_{t,i}$$

- **耦合 $\ell_2$ 衰减的缺陷：** 历史梯度大的坐标（$\sqrt{\hat{v}_{t,i}} \gg 1$）几乎得不到权重衰减，而安静的坐标（$\sqrt{\hat{v}_{t,i}} \ll 1$）被激进收缩。
- **AdamW 更新（Loshchilov and Hutter, 2019）：**
  $$\mathbf{w}_{t+1} = (1 - \eta\lambda)\,\mathbf{w}_t - \eta\,\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon}$$
  只有数据损失的梯度进入 $\mathbf{m}_t$ 与 $\mathbf{v}_t$，而乘性收缩 $(1 - \eta\lambda)$ 均匀地作用于所有参数。
:::

::: {.slide title="噪声下耦合衰减如何扭曲收缩"}
[Decoupled Weight Decay]{.kicker}

模拟两组各 $10^4$ 个初始化为 $w_0 = 1$ 的权重，在 $T = 4{,}000$ 步内（$\eta = 10^{-3}, \lambda = 0.1$）接收尺度为 $\sigma_1 = 10$ 与 $\sigma_2 = 0.1$ 的纯零均值高斯梯度噪声：

@!adaptive-stochastic-methods-adamw

- 耦合 Adam 让安静权重的衰减快 $100\times$（每步 $10^{-3}$ vs $10^{-5}$，终点约 $0.03$ vs $0.96$），而 AdamW 把两组均匀收缩到 $(1 - \eta\lambda)^T \approx \exp(-0.4) \approx 0.670$。
:::

::: {.slide title="精确梯度不动点：MAP vs. ℓ∞ 盒"}
[Decoupled Weight Decay]{.kicker}

::: {.cols .vc}
::: {.col}
当精确梯度安定下来（$\hat{\mathbf{m}}_t \to \mathbf{u}, \hat{\mathbf{v}}_t \to \mathbf{u}^2$）时，耦合 Adam 与 AdamW 收敛到不同的驻点：

$$\lambda\,w_i\big(|g_i| + \epsilon\big) = -g_i \implies |w_i| = \frac{|g_i|}{\lambda(|g_i| + \epsilon)} < \frac{1}{\lambda}$$

- **耦合 Adam：** 当且仅当 $\nabla\ell(\mathbf{w}) + \lambda\mathbf{w} = \mathbf{0}$ 时消失（高斯 MAP）。
- **解耦 AdamW（$\epsilon \to 0$）：** 施加隐式 $\ell_\infty$ 盒约束 $\min_{\|\mathbf{w}\|_\infty \le 1/\lambda} \ell(\mathbf{w})$ 的 KKT 条件。
:::

::: {.col .fig}
@fig:ch35-opt-adamw-linf-box
:::
:::
:::

::: {.slide title="开头几步的解剖与学习率预热"}
[Warmup Dynamics]{.kicker}

在 $t = 1$ 步，偏差校正给出 $\hat{\mathbf{m}}_1 = \mathbf{g}_1$ 与 $\hat{\mathbf{v}}_1 = \mathbf{g}_1^2$，因此 Adam 的第一个更新在每个坐标上都是满额的符号步：

$$\mathbf{x}_2 = \mathbf{x}_1 - \eta\,\frac{\mathbf{g}_1}{|\mathbf{g}_1| + \epsilon} \approx \mathbf{x}_1 - \eta\,\mathrm{sign}(\mathbf{g}_1)$$

- **为何纯噪声坐标在 $t = 1$ 时跳得远 $4\times$：** 在梯度为独立零均值噪声 $g_t \sim \mathcal{N}(0, \sigma^2)$ 的坐标上，$t = 1$ 的步长 RMS 幅值为 $1.00\,\eta$。
- **动量 EMA 的稳态方差：** 一旦 $\mathbf{m}_t = (1 - \beta_1)\sum_{\tau \le t}\beta_1^{t-\tau}g_\tau$ 平均了约 $\frac{1}{1-\beta_1} = 10$ 个独立样本，其方差降到 $\frac{1 - \beta_1}{1 + \beta_1}\sigma^2$，于是稳态 RMS 更新仅为：
  $$\text{RMS}\!\left(\frac{\hat{m}_t}{\sqrt{\hat{v}_t}}\right) \to \sqrt{\frac{1 - \beta_1}{1 + \beta_1}} = \sqrt{\frac{0.1}{1.9}} \approx 0.23$$
:::</
:::

::: {.slide title="分解早期不稳定性：动量 vs. 偏差"}
[Warmup Dynamics]{.kicker}

跨 $20{,}000$ 个独立噪声坐标跟踪 RMS 更新（以 $\eta$ 为单位），分离动量窗口、偏差校正与线性预热的作用：

@!mdl-adaptive-stochastic-methods-warmup
:::

::: {.slide title="分解早期不稳定性：动量 vs. 偏差（续）"}
[Warmup Dynamics]{.kicker}

- 用精确方差 $\sigma^2 = 1$ 替换 $\hat{\mathbf{v}}_t$ 后，$1.00 \to 0.23$ 的曲线不变：带噪坐标上的早期步长膨胀来自 $10$ 步的动量窗口（$20$ 步的预热即可驯服），而深度网络中更长的预热则防备初始 Hessian 陡峭度 $\lambda_{\max}$ 过高。
:::

::: {.slide title="超越对角缩放：Kronecker 分解的度量"}
[Structured Preconditioners]{.kicker}

为了在不必为完整的 $d \times d$ 预条件子支付 $O(d^2)$ 存储的情况下处理曲率混合坐标的旋转山谷，结构化方法利用神经网络层的**矩阵形状**：

- **秩一层梯度：** 对线性层 $\mathbf{y} = \mathbf{W}\mathbf{a}$（$\mathbf{W} \in \mathbb{R}^{m \times n}$，输入 $\mathbf{a} \in \mathbb{R}^n$，输出梯度 $\boldsymbol{\delta} = \partial\ell/\partial\mathbf{y} \in \mathbb{R}^m$），权重梯度为 $\mathbf{G} = \boldsymbol{\delta}\mathbf{a}^\top$，堆叠向量形式为 $\mathrm{vec}(\mathbf{G}) = \mathbf{a} \otimes \boldsymbol{\delta}$。
- **Kronecker 分解：** 把 $(mn) \times (mn)$ 外积曲率 $\mathbb{E}[(\mathbf{a}\mathbf{a}^\top) \otimes (\boldsymbol{\delta}\boldsymbol{\delta}^\top)]$ 逼近为 $\mathbf{S}_{\mathrm{in}} \otimes \mathbf{S}_{\mathrm{out}}$（其中 $\mathbf{S}_{\mathrm{in}} = \mathbb{E}[\mathbf{a}\mathbf{a}^\top] \in \mathbb{R}^{n \times n}$，$\mathbf{S}_{\mathrm{out}} = \mathbb{E}[\boldsymbol{\delta}\boldsymbol{\delta}^\top] \in \mathbb{R}^{m \times m}$），使我们能通过两个小矩阵乘积求逆并应用预条件子：
  $$\big(\mathbf{S}_{\mathrm{in}} \otimes \mathbf{S}_{\mathrm{out}}\big)^{-1}\mathrm{vec}(\mathbf{V}) = \mathrm{vec}\big(\mathbf{S}_{\mathrm{out}}^{-1}\,\mathbf{V}\,\mathbf{S}_{\mathrm{in}}^{-1}\big)$$
:::

::: {.slide title="Kronecker 分解的存储与 FLOP 节省"}
[Structured Preconditioners]{.kicker}

对单个 $4096 \times 4096$ 的 Transformer 权重矩阵（$d = mn \approx 1.68 \times 10^7$ 参数），比较完整的 $(mn) \times (mn)$ 曲率矩阵与两个 $4096 \times 4096$ 的 Kronecker 因子：

@!mdl-adaptive-stochastic-methods-kronecker-factors

- Kronecker 分解把存储减少 **$8.4 \times 10^6\times$**（从 $2.8 \times 10^{14}$ 个元素到 $3.4 \times 10^7$），把求逆代价减少 **$3.4 \times 10^{10}\times$**（从 $4.7 \times 10^{21}$ FLOPs 到 $1.4 \times 10^{11}$ FLOPs）。
:::

::: {.slide title="预条件阶梯：K-FAC、Shampoo、Muon"}
[Structured Preconditioners]{.kicker}

::: {.cols .vc}
::: {.col}
现代矩阵优化器把双边预条件 $\mathbf{G} \mapsto \mathbf{P}_{\mathrm{l}}^{-a}\mathbf{G}\mathbf{P}_{\mathrm{r}}^{-a}$ 施加于 $m \times n$ 的梯度/动量矩阵 $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$：

$$\big(\mathbf{G}\mathbf{G}^\top\big)^{-1/4}\,\mathbf{G}\,\big(\mathbf{G}^\top\mathbf{G}\big)^{-1/4} = \mathbf{U}\mathbf{V}^\top$$

- **K-FAC（$a = 1$）与 Shampoo（$a = 1/4$）：** 通过行与列的协方差逼近 Fisher / 矩阵版 AdaGrad 因子。
- **Muon（极化因子 $\mathbf{U}\mathbf{V}^\top$）：** 通过快速 Newton–Schulz 迭代把所有奇异值拉平为 $1$，并与任意正交旋转交换。
:::

::: {.col .fig}
@fig:ch35-opt-preconditioning-ladder
:::
:::
:::

::: {.slide title="概念自检：尺度不变性、AdamW 与 Muon"}
[Concept Check]{.kicker}

检验你对自适应与矩阵预条件优化器的理解：

1. 在 $t = 1$ 步，偏差校正后的 Adam（$\epsilon = 10^{-8}$）会把梯度 $g_{1,i} = 10^{-6}$ 的坐标移动多远？$\beta_2 = 0.999$ 需要多少步才能把旧平方梯度的权重减半？
2. 在一维损失 $\ell(w) = \tfrac12(w - 3)^2$ 上取精确梯度、$\lambda = 1$，耦合 Adam（$\ell_2$ 惩罚）与解耦 AdamW（$\epsilon \to 0$）的驻定不动点分别是什么？
3. 为什么把 $1000{:}1$ 的山谷旋转 $45^\circ$ 能击破 Adam 的对角缩放，却让 Muon 的极化因子 $\mathbf{U}\mathbf{V}^\top$ 保持等变？

::: {.d2l-note .fragment .fade-up}
**Answers:** **(1)** 在 $t = 1$，$\hat{m}_{1,i}/\sqrt{\hat{v}_{1,i}} = \mathrm{sign}(g_{1,i})$，故步长为 $\eta \frac{10^{-6}}{10^{-6} + 10^{-8}} \approx \mathbf{0.99\,\eta}$。$\beta_2 = 0.999$ 的半衰期是 $\frac{\log 2}{1 - 0.999} \approx \mathbf{693\text{ 步}}$。**(2) 耦合 Adam** 解 $(w - 3) + \lambda w = 0 \implies w^\star = \frac{3}{1+1} = \mathbf{1.5}$。**AdamW** 把无约束极小点 $w = 3$ 裁剪到 $\ell_\infty$ 盒 $|w| \le 1/\lambda = 1$，停在 $w^\star = \mathbf{1.0}$。**(3)** $45^\circ$ 旋转混合了坐标，使两个轴都看到陡峭模态（$\hat{v}_1 \approx \hat{v}_2$），把 Adam 的对角预条件子约化为标量单位阵。相比之下，在正交旋转 $\mathbf{Q}_1\mathbf{G}\mathbf{Q}_2^\top = (\mathbf{Q}_1\mathbf{U})\boldsymbol{\Sigma}(\mathbf{Q}_2\mathbf{V})^\top$ 下，极化因子映射为 $\mathbf{Q}_1(\mathbf{U}\mathbf{V}^\top)\mathbf{Q}_2^\top$，随基干净地旋转。
:::
:::

::: {.slide title="总结：自适应与结构化预条件子"}
[Key Takeaways]{.kicker}

| 优化器 | 预条件子 / 更新形式 | 不变性 | 内存开销 | 主要优点与局限 |
| :--- | :--- | :--- | :--- | :--- |
| **AdaGrad** | $\mathbf{s}_t = \sum_{\tau \le t}\mathbf{g}_\tau^2$，步长 $\propto \mathbf{s}_t^{-1/2}\mathbf{g}_t$ | 对角坐标尺度 | $1$ 个向量（$d$） | 稀疏凸遗憾最优；$1/\sqrt{t}$ 衰减在深度网络上停滞 |
| **RMSProp** | $\mathbf{v}_t = \beta_2\mathbf{v}_{t-1} + (1-\beta_2)\mathbf{g}_t^2$ | 对角坐标尺度 | $1$ 个向量（$d$） | 步长不消失；无动量平滑时带噪 |
| **Adam / AMSGrad** | 偏差校正的 $\hat{\mathbf{m}}_t / (\sqrt{\hat{\mathbf{v}}_t} + \epsilon)$ | 精确对角尺度（$\epsilon=0$） | $2$ 个向量（$2d$） | 在轴对齐山谷上快而稳；$45^\circ$ 旋转下失效 |
| **AdamW** | 解耦的 $(1-\eta\lambda)\mathbf{w}_t - \eta\hat{\mathbf{m}}_t/\sqrt{\hat{\mathbf{v}}_t}$ | 跨尺度均匀衰减 | $2$ 个向量（$2d$） | Transformer 的默认选择；不动点位于 $\ell_\infty$ 盒 $\|\mathbf{w}\|_\infty \le 1/\lambda$ |
| **K-FAC / Shampoo** | 双边 $\mathbf{P}_{\mathrm{l}}^{-a}\mathbf{G}\mathbf{P}_{\mathrm{r}}^{-a}$（$m \times n$ 层） | 层级行/列变换 | 每层 $m^2 + n^2$ | 捕捉跨坐标相关性；周期性的矩阵根/求逆 |
| **Muon** | $\mathbf{M}_t$ 的正交极化因子 $\mathbf{U}\mathbf{V}^\top$ | 正交行/列旋转 | $1$ 个矩阵（$mn$） | 通过快速 Newton–Schulz 矩阵乘法拉平奇异值 |
:::
