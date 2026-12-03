# 积分微积分
:label:`sec_mdl-integral_calculus`

前几章使用了连续随机变量，却未追问其概率是如何计算的。我们用密度 (:numref:`subsec_normal_distribution_and_squared_loss`) 描述正态分布，将期望损失写成该密度上的平均值，并将两者视为已知。本节要问的是：如何对连续分布在一个区间上的量求和？

标准正态分布，即熟悉的钟形曲线，说明连续求和为何需要小心。标准正态随机变量 $Z$ 的密度为 $p(z)=e^{-z^2/2}/\sqrt{2\pi}$。在 $z=0$ 处曲线高度约为 $p(0)\approx 0.40$，然而落在零点上的概率 $P(Z=0)=0$，对其他每个孤立点也同样如此。相比之下，区间是携带概率的：$P(-1\le Z\le 1)\approx 0.68$。几何上，这个数字就是 $-1$ 到 $1$ 之间 $p$ 曲线下的面积，而 $1/\sqrt{2\pi}$ 是使曲线下总面积等于 $1$ 的常数。$\sqrt{2\pi}$ 从何而来，又如何计算出 $0.68$？

这些问题远远超出钟形曲本身。每一个连续变量上的概率和期望损失，本质上都是此类面积。像变分自编码器和策略梯度方法那样通过随机采样训练模型，也需要对这种面积关于模型参数求微分。

我们的策略很简单：将面积切成薄片，把各片面积相加，再让薄片宽度趋于零。这个极限就是积分。微积分基本定理将这种无穷加法替换为微分的逆运算，从而一行之内解决绝大多数积分。但它解决不了钟形曲，其归一化常数 $\sqrt{2\pi}$ 需要绕道二维空间。本节由三个结果支撑：微积分基本定理 :eqref:`eq_mdl-ftc`、多元变元公式 :eqref:`eq_mdl-change_var_nd`、以及高斯积分 :eqref:`eq_mdl-gaussian-integral`。如果你手头已有大学微积分基础，可以直接略读至 :numref:`subsec_mdl-improper-integrals`。关于参数上的积分求微分，在 :numref:`sec_mdl-expectation-gradients` 另设一节，它建立在上述所有工具之上。我们不涉及测度论与勒贝格积分，有兴趣的读者请参见 :numref:`sec_mdl-calculus-further-reading`。

```{.python .input #integral-imports}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #integral-imports}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #integral-imports}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #integral-imports}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 定积分

### 黎曼和

概率密度给出的是单位长度上的概率，因此在宽度为 $\epsilon$ 的短区间上，概率约为密度乘以宽度。在较长区间上，我们将其切成薄片，对每片计算高度乘以宽度，再将结果相加。这一思路并非专属于密度：对任意函数都适用。

先从一个可手工求解的例子入手。取 $[0,1]$ 上的 $f(x)=x^2$，将区间划分为宽度 $\epsilon=1/N$ 的 $N$ 等份。在第 $i$ 个切片 $[i/N,(i+1)/N]$ 上，用左端点处的函数值 $(i/N)^2$ 作为矩形高度来近似面积。将所有 $N$ 个矩形相加得到

$$
\sum_{i=0}^{N-1}\frac1N\Bigl(\frac iN\Bigr)^2
=\frac{1}{N^3}\sum_{i=0}^{N-1}i^2
=\frac{(N-1)N(2N-1)}{6N^3}
=\frac13-\frac1{2N}+\frac1{6N^2},
$$

其中中间步骤使用了经典恒等式 $\sum_{i=0}^{N-1}i^2=(N-1)N(2N-1)/6$。随着 $N$ 增大，矩形和趋于 $\tfrac13$，与极限的差约为 $\tfrac1{2N}$，是切片宽度 $\epsilon$ 上的一阶误差。

辅助函数 `left_sum` 对任意函数 $f$ 实现这个**左端点法则**：将 $[a,b]$ 划分为宽度为 $\epsilon$ 的切片，并在每个切片的左端点计算 $f$，如 :numref:`fig_mdl-riemann` 所示。我们将用 `left_sum` 计算本节中每一个网格和，先从对 $x^2$ 的快速检查开始。

```{.python .input #mdl-integral-calculus-riemann-sums-1}
def left_sum(f, a, b, eps):
    """Left-endpoint Riemann sum of f on [a, b] with slices of width eps."""
    x = a + eps * np.arange(round((b - a) / eps))   # left ends of the slices
    return float(np.sum(eps * f(x)))

for N in [10, 100, 1000]:
    print(f'N={N:<5} left sum={left_sum(lambda x: x**2, 0, 1, 1 / N):.6f}  '
          f'formula={1/3 - 1/(2*N) + 1/(6*N**2):.6f}')
```

数值和与闭式公式匹配到每个打印的数位。

**定义。** 这一构造不要求切片等宽或取左端点。更一般地，一个 *分划* $P:a=x_0<x_1<\cdots<x_N=b$ 将 $[a,b]$ 切成若干子区间，一个 *标记点* $\xi_i\in[x_{i-1},x_i]$ 在每个切片内选取一个采样点，而 *网格尺寸* $\|P\|=\max_i(x_i-x_{i-1})$ 衡量最宽切片的宽度。有界函数 $f$ 在 $[a,b]$ 上称为 **黎曼可积**，如果存在一个数 $I$，使得每个带标记的和在网格尺寸趋于零时都趋向 $I$，而与标记点的选取无关：

$$
\int_a^b f(x)\,dx = I = \lim_{\|P\|\to0}\sum_{i=1}^N f(\xi_i)(x_i-x_{i-1}).
$$
:eqlabel:`eq_mdl-riemann`

简而言之，定积分是切片和在切片变得任意薄时的共同极限。我们手工计算的结果确立了 $\int_0^1x^2\,dx=\tfrac13$。$[a,b]$ 上的每个连续函数都是黎曼可积，每个仅有有限个跳跃不连续点的有界函数也是 :cite:`Rudin.1976`。某些病态的有界函数，如有理数的指示函数，没有黎曼积分；勒贝格积分 (:numref:`sec_mdl-calculus-further-reading`) 将积分扩展到这类函数，同时在黎曼积分存在时与之一致。

从定义直接可得两个基本性质，下面的证明将用到它们。首先，积分是 **单调** 的：如果在 $[a,b]$ 上到处 $f\le g$，则 $f$ 的每个带标记和都不大于 $g$ 对应的带标记和，取极限保持不等式，从而得到 $\int_a^b f\,dx\le\int_a^b g\,dx$。其次，积分对 **子区间可加**：对于任意 $a\le b\le c$，
$\int_a^c f\,dx=\int_a^b f\,dx+\int_b^c f\,dx$，因为任何包含点 $b$ 的分划都能干净地拆分为 $[a,b]$ 的一个分划和 $[b,c]$ 的一个分划。

**运行示例。** 在我们到达高斯积分之前，将用一个具体例子贯穿本节：

$$
\int_0^2\frac{x}{1+x^2}\,dx=\tfrac12\log5\approx 0.80472.
$$

一旦确立了求值法则 :eqref:`eq_mdl-ftc-eval`，我们就会明白它的值为何是 $\tfrac12\log5$。:numref:`fig_mdl-riemann` 说明了该曲线下三种切片宽度的左端点矩形。

![$[0,2]$ 上 $f(x)=x/(1+x^2)$ 的左端点矩形，切片宽度分别为 $\epsilon=0.5$、$0.2$ 和 $0.05$。每个切片取其左端点处的 $f$ 值作为高度，矩形和随着 $\epsilon\to0$ 趋近面积 $\tfrac12\log 5$。](../img/mdl-cal-riemann.svg)
:label:`fig_mdl-riemann`

左和以多快的速度收敛到 $\tfrac12\log5$？对于 $[0,1]$ 上的 $x^2$，误差为 $\tfrac1{2N}=\tfrac\epsilon2$。如果一阶收敛是普遍情况，将切片变薄十倍应使误差减小十倍。让我们在打印误差的同时也打印 $0.2\,\epsilon$ 来验证。

```{.python .input #integral-riemann-converge}
f = lambda x: x / (1 + x**2)
truth = math.log(5) / 2
for eps in [1e-1, 1e-2, 1e-3, 1e-4]:
    s = left_sum(f, 0, 2, eps)
    print(f'eps={eps:.0e}  sum={s:.6f}  truth-sum={truth - s:.2e}  '
          f'0.2*eps={0.2 * eps:.0e}')
print(f'truth = (1/2) log 5 = {truth:.6f}')
```

每次 $\epsilon$ 缩小十倍，误差也缩小十倍，且每个和都低于真实值。常数 $0.2$ 恰好是 $f(2)-f(0)=0.4$ 的一半。这并非巧合，一旦微积分基本定理建立，我们就会推导出背后的公式。

### 有向面积

位于水平轴下方的矩形高度 $f(\xi_i)<0$，带负号进入黎曼和。因此积分测量的是 *有向面积*：$f<0$ 的区域贡献负值，如 $\int_0^1(-1)\,dx=-1$。按照惯例，从右向左积分也会对结果取负，$\int_b^a f\,dx=-\int_a^b f\,dx$。这一惯例保证了可加性不受 $a$、$b$、$c$ 顺序的影响。:numref:`fig_mdl-signed-area` 在单条曲线上说明了这两种惯例。

![有向面积。轴上的叶片计为正，轴下的叶片计为负，因此 $\int_a^b f$ 以符号累加阴影区域；颠倒积分限则从右向左遍历相同的面积，并对总值取负。](../img/mdl-cal-signed-area.svg)
:label:`fig_mdl-signed-area`

## 微积分基本定理

### 定理

切片相加之所以对 $x^2$ 得到 $\tfrac13$，仅因为 $\sum i^2$ 恰巧有闭式形式。对我们的运行示例，左和为 $\sum_i\epsilon\cdot i\epsilon/(1+i^2\epsilon^2)$，没有代数恒等式能将其化简。我们需要一种无需逐片相加即可求积分的方法。

突破来自将上限视为变量。固定一个基点 $a$，定义 **累积面积函数**

$$
F(x) = \int_a^x f(y)\,dy,
$$
:eqlabel:`eq_mdl-area-fn`

它记录从 $a$ 累计到 $x$ 的有向面积。这个函数编码了 $f$ 的每一个定积分：由可加性，任意区间 $[x_1,x_2]$ 上的面积仅为两个累积面积的差，

$$
\int_{x_1}^{x_2} f(x)\,dx = F(x_2) - F(x_1),
$$

如 :numref:`fig_mdl-area-subtract` 所示。求出 $F$ 即解决了整个问题。

![累积面积函数：从左侧基点 $a$ 累积到 $x_1$ 和 $x_2$ 的两个面积之差即为 $x_1$ 到 $x_2$ 之间的面积，$\int_{x_1}^{x_2} f\,dx=\int_a^{x_2} f\,dx-\int_a^{x_1} f\,dx$。](../img/mdl-cal-sub-area.svg)
:label:`fig_mdl-area-subtract`

当我们把 $x$ 略微向右推动时，$F$ 如何变化？:numref:`fig_mdl-ftc-sliver` 展示了直到 $x$ 的累积面积，以及移动到 $x+\epsilon$ 时增加的宽度为 $\epsilon$ 的薄条。该薄条近似为高度为 $f(x)$ 的矩形，所以 $F(x+\epsilon)-F(x)\approx\epsilon f(x)$。除以 $\epsilon$ 表明 $F'(x)=f(x)$。

![面积累积函数 $F(x)$：$f(y)=y/(1+y^2)$ 从 $a=0$ 到 $x=1.2$ 下方的面积（浅色），以及移动到 $x+\epsilon$ 时增加的薄条（深色）。该薄条接近高度为 $f(x)$ 的虚线矩形，因此 $F(x+\epsilon)-F(x)\approx\epsilon f(x)$。](../img/mdl-cal-ftc-sliver.svg)
:label:`fig_mdl-ftc-sliver`

**Theorem（微积分基本定理）。** *设 $f$ 在 $[a,b]$ 上是黎曼可积的，令 $F(x)=\int_a^x f(y)\,dy$，并设 $f$ 在点 $x\in(a,b)$ 处连续。则 $F$ 在 $x$ 处可微，且*

$$
\frac{dF}{dx}(x) = f(x).
$$
:eqlabel:`eq_mdl-ftc`

*换句话说，面积积累的速率等于曲线当前的高度。*

**Proof.** 用 $\epsilon>0$ 推动 $x$，观察增加的面积。由 :eqref:`eq_mdl-area-fn` 和可加性，变化量为单个薄条，

$$
F(x+\epsilon) - F(x) = \int_x^{x+\epsilon} f(y)\,dy .
$$

令 $m_\epsilon = \inf_{[x,x+\epsilon]} f$ 与 $M_\epsilon = \sup_{[x,x+\epsilon]} f$ 为在该薄条上对 $f$ 的最紧上下界；由于可积函数有界，两者皆有限。由于在整个 $[x,x+\epsilon]$ 上都有 $m_\epsilon\le f\le M_\epsilon$，积分的单调性将薄条的面积夹在两个宽度为 $\epsilon$ 的矩形之间：

$$
\epsilon\, m_\epsilon
\ \le\ F(x+\epsilon) - F(x)\ \le\
\epsilon\, M_\epsilon .
$$

两边同时除以 $\epsilon$。由于 $f$ 在 $x$ 处连续，对于任意 $\delta>0$，整个区间 $[x,x+\epsilon]$ 最终都位于 $|f(y)-f(x)|<\delta$ 的区域内。因此 $m_\epsilon$ 与 $M_\epsilon$ 在 $\epsilon\to0$ 时都收敛到 $f(x)$，夹挤定理迫使 $\lim_{\epsilon\to 0}\frac{F(x+\epsilon)-F(x)}{\epsilon}=f(x)$。当 $\epsilon<0$ 时，薄条位于 $x$ 左侧，相同的界限依然成立，差商中的两个符号翻转相互抵消。该极限即为 $F'(x)$。$\blacksquare$

注意，证明仅使用了单调性和可加性，即我们从定义中读出的两个性质。该定理将求面积的问题转化为求 **原函数** 的问题，即满足 $G'=f$ 的函数 $G$，我们通常可以直接从 :numref:`sec_mdl-derivative_table` 的导数表中读出。任何原函数都能通过 **求值法则** 给出定积分：*如果 $f$ 在 $[a,b]$ 上连续且在 $[a,b]$ 的所有点上 $G'=f$，则*

$$
\int_a^b f(x)\,dx = G(b) - G(a).
$$
:eqlabel:`eq_mdl-ftc-eval`

为何任意原函数都适用，而不仅仅是 $F$？因为 $F$ 与 $G$ 在 $(a,b)$ 上共享相同的导数 $f$，所以它们的差 $G-F$ 导数为零，根据平均值定理 (:numref:`sec_mdl-mvt`) 必为常数；该加法常数在 $G(b)-G(a)=F(b)-F(a)=\int_a^b f\,dx$ 中抵消。

“在 $[a,b]$ 的所有点上”这一要求至关重要。由于 $(-1/x)'=x^{-2}$，盲目应用该法则会得到 $\int_{-1}^1x^{-2}\,dx=[-1/x]_{-1}^1=-2$，这是对严格正被积函数的一个负结果——荒谬。该法则在这里不适用，因为在 $x=0$ 处 $G'=f$ 失效，两个函数都未定义；事实上该积分发散 (:numref:`subsec_mdl-improper-integrals`)。

倒过来读，每个导数公式都变成一个积分公式：$(y^3)'=3y^2$ 给出 $\int_0^1y^2\,dy=\tfrac13$，无需任何切片；$(e^t)'=e^t$ 给出 $\int_0^xe^t\,dt=e^x-1$。对我们的运行示例，取 $G(x)=\tfrac12\log(1+x^2)$。由链式法则，$G'(x)=\tfrac12\cdot\frac{2x}{1+x^2}=\frac{x}{1+x^2}$，所以

$$
\int_0^2\frac{x}{1+x^2}\,dx=G(2)-G(0)=\tfrac12\log5-\tfrac12\log1=\tfrac12\log5,
$$

这证实了黎曼和所趋近的极限。

**左法则的误差。** 求值法则也解释了左和误差中常数 $0.2$ 的来源。从 $x_i$ 开始的切片上，一阶展开给出 $f(x)\approx f(x_i)+f'(x_i)(x-x_i)$。在 $[x_i,x_i+\epsilon]$ 上积分表明，切片的真实面积超过其矩形 $\epsilon f(x_i)$ 约 $\tfrac{\epsilon^2}2f'(x_i)$。将所有切片的这些三角形剩余部分相加，得到 $\tfrac\epsilon2$ 乘以 $f'$ 的左和，后者近似
$\tfrac\epsilon2\int_a^bf'\,dx=\tfrac\epsilon2(f(b)-f(a))$。在 $\epsilon$ 的一阶意义下，

$$
\text{left sum}-\int_a^b f(x)\,dx\approx\frac\epsilon2\bigl(f(a)-f(b)\bigr).
$$

对于 $[0,1]$ 上的 $x^2$，这给出 $-\tfrac\epsilon2=-\tfrac1{2N}$，与我们手工找到的首项误差项相匹配。对运行示例，$f(0)=0$ 且 $f(2)=0.4$ 给出 $-0.2\,\epsilon$。这个估计属于数值分析而非纯粹微积分，却解释了本节中三个后续实验的残余误差，并作为 :numref:`subsec_mdl-monte-carlo` 中随机采样被评判的基准。

微积分基本定理告诉我们的不止于 $\int_0^2f=G(2)-G(0)$：累积面积函数 $F(x)$ 在每个 $x$ 处都必须等于 $G(x)-G(0)$。让我们通过将 $F$ 作为 $[0,2]$ 上的累积左和来计算，并在每个网格点上将其与 $G(x)-G(0)$ 对比来验证。两者不会精确匹配到机器精度，因为 $[0,x]$ 上的左和带有偏差 $\tfrac\epsilon2\bigl(f(0)-f(x)\bigr)$。该偏差在 $f$ 达峰值处最大，即 $x=1$ 处 $f(1)=\tfrac12$，因此整个区间上的最大差异应为 $\tfrac\epsilon4$。

```{.python .input #integral-ftc-check}
G = lambda x: np.log(1 + x**2) / 2             # antiderivative of f
for eps in [1e-2, 1e-3, 1e-4]:
    x = eps * np.arange(round(2 / eps))        # left ends of the slices of [0, 2]
    F = np.cumsum(eps * f(x))                  # F[k]: left sum on [0, x_k + eps]
    gap = np.abs(F - (G(x + eps) - G(0))).max()
    print(f'eps={eps:.0e}  max over x of |F(x) - (G(x) - G(0))| = {gap:.2e}')
```

在每个切片宽度下，最大差异都为 $\tfrac\epsilon4$，正如预测。累积和在整个区间上追踪原函数，而不仅仅是在右端点 $x=2$。

### 广义积分
:label:`subsec_mdl-improper-integrals`

正态、指数及许多其他概率密度生活在无界定义域上，而 :eqref:`eq_mdl-riemann` 仅定义了有限区间 $[a,b]$ 上的积分。我们以同样的方式扩展定义，即取极限。在 $[a,\infty)$ 上的 **广义积分** 为

$$
\int_a^\infty f(x)\,dx = \lim_{b\to\infty}\int_a^b f(x)\,dx ,
$$
:eqlabel:`eq_mdl-improper`

即 $b\to\infty$ 时累积到 $b$ 的面积极限。如果此极限存在且为有限值，则积分 *收敛*；否则 *发散*。要在整条实轴上积分，在任意方便的点处将 $\int_{-\infty}^\infty f\,dx$ 拆分为两个单侧广义积分，*两者*都必须独立收敛。对称极限不够：对每个 $b$ 都有 $\int_{-b}^b x\,dx=0$，然而 $\int_0^\infty x\,dx=\infty$，所以 $\int_{-\infty}^\infty x\,dx$ 不存在。

幂函数 $x^{-s}$（指数 $s>0$）是判断尾部衰减是否足够快以围住有限面积的标准基准。在 $[1,b]$ 上应用求值法则并取 $b\to\infty$ 得到

$$
\begin{aligned}
\int_1^b x^{-s}\,dx &= \frac{b^{1-s}-1}{1-s} \\
&\xrightarrow{\ b\to\infty\ }
\begin{cases} \dfrac{1}{s-1}, & s>1\ \text{(converges)},\\[1ex] \infty, & s\le 1\ \text{(diverges)}.\end{cases}
\end{aligned}
$$

（在 $s=1$ 处，表达式读作 $0/0$；定积分为 $\log b$，是公式在 $s\to 1$ 时的极限，并在 $b\to\infty$ 时发散。）因此 $\int_1^\infty x^{-2}\,dx=1$ 而 $\int_1^\infty x^{-1}\,dx=\infty$：有限与无限面积之间的分界正好位于 $s=1$。

幂律是标准的 **重尾** 分布 (:numref:`sec_mdl-random_variables`，其中也考察了重尾如何影响平均值)。对于尾部 $p(x)\propto x^{-s}$ 的密度，其归一化常数仅在 $s>1$ 时有限，而均值通过对 $x\cdot x^{-s}=x^{1-s}$ 应用相同准则检验，仅在 $s>2$ 时有限。

同样的极限设备也能处理在端点处发散的被积函数：$\int_0^1 f\,dx=\lim_{a\to0^+}\int_a^1 f\,dx$。对于幂函数 $x^{-s}$，条件则相反：

$$
\int_0^1x^{-s}\,dx=\lim_{a\to0^+}\frac{1-a^{1-s}}{1-s}=\frac1{1-s}\quad\text{for } s<1,
$$

而对于 $s\ge1$ 积分发散。例如在 $s=\tfrac12$ 时，$x^{-1/2}$ 在 $0$ 处趋向无穷，但其下方的面积仅为 $2$。在无穷远处，幂律必须比 $1/x$ 衰减得更快才能拥有有限面积；在零处，它的增长必须比 $1/x$ 更慢。

在数值上逼近广义积分时，会引入两种不同的误差：我们将定义域截断于有限 $b$，并对宽度为 $\epsilon$ 的有限切片求和。对于 $\int_0^\infty e^{-x}\,dx = 1$，我们可以将两者分开。下面我们在 $\epsilon=10^{-3}$ 的左和旁，打印由原函数 $-e^{-x}$ 得到的精确部分积分 $\int_0^b e^{-x}\,dx = 1-e^{-b}$。

```{.python .input #integral-improper}
for b in [1, 2, 5, 10, 20]:
    left = left_sum(lambda x: np.exp(-x), 0, b, 1e-3)
    print(f'b={b:<3}  left sum={left:.6f}  exact 1-e^-b={1 - math.exp(-b):.6f}')
```

精确部分积分迅速收敛到 $1$：在 $b$ 处停止带来的 *截断误差* 为 $e^{-b}$，到 $b=20$ 时已低于第六位小数。然而，左和附近稳定在 $1.0005$ 而不是 $1$。那部分剩余是 *离散化误差*，即我们左法则的偏差 $\tfrac{\epsilon}{2}\bigl(f(0)-f(b)\bigr)\to\tfrac{\epsilon}{2}=0.0005$。首阶意义下，两种误差简单相加：提高 $b$ 消除截断误差，而缩小 $\epsilon$ 消除离散化误差。

### 分部积分
:label:`subsec_mdl-integration-by-parts`

每个求导规则，通过求值法则倒过来读，都会产生一个对应的积分规则。产品规则变为分部积分。

对于在 $[a,b]$ 上连续可微的函数 $u$ 和 $v$，

$$
\int_a^b u(x)\,v'(x)\,dx
= \Bigl[\,u(x)\,v(x)\,\Bigr]_a^b - \int_a^b u'(x)\,v(x)\,dx ,
$$
:eqlabel:`eq_mdl-parts`

其中 $[\,h(x)\,]_a^b$ 是 $h(b)-h(a)$ 的缩写。证明只需一行：由产品规则，$uv$ 是 $u'v + uv'$ 的一个原函数，所以 :eqref:`eq_mdl-ftc-eval` 给出 $\int_a^b (u'v + uv')\,dx = [\,u(x)v(x)\,]_a^b$，从两边减去 $\int_a^b u'v\,dx$ 即得 :eqref:`eq_mdl-parts`。

这个公式的作用是：以支付一个边界项为代价，将导数从一个因子移到另一个因子上。当新被积函数 $u'v$ 比 $uv'$ 更简单时，它很有价值。取 $u(x)=x$ 且 $v'(x)=e^{-x}$（因此 $u'=1$，$v=-e^{-x}$），在 $[0,b]$ 上应用 :eqref:`eq_mdl-parts`，并令 $b\to\infty$ 得到

$$
\int_0^\infty x\,e^{-x}\,dx
= \Bigl[\,-x\,e^{-x}\,\Bigr]_0^\infty + \int_0^\infty e^{-x}\,dx
= 0 + 1 = 1 .
$$

边界项在两个端点都趋于 $0$，因为 $x e^{-x}\to 0$，剩下的是我们刚刚求出的广义积分。这个积分是指数分布的均值 (:numref:`sec_mdl-distributions`)。

由于期望是乘积的积分，概率与机器学习中一个反复出现的技巧是：将导数从一个难处理的因子移到一个易处理的因子上。钟形曲线以最纯粹的形式展示了这一技术。考虑未归一化的钟形权重 $w(z)=e^{-z^2/2}$，它满足 $w'(z)=-z\,w(z)$。设 $g$ 为连续可微且当 $z\to\pm\infty$ 时 $g(z)w(z)\to0$，并假设下面两个积分都收敛。在 $[-a,b]$ 上进行分部积分，然后分别令 $a\to\infty$ 与 $b\to\infty$，得到

$$
\int_{-\infty}^{\infty}g'(z)\,w(z)\,dz
=\Bigl[\,g(z)\,w(z)\,\Bigr]_{-\infty}^{\infty}-\int_{-\infty}^{\infty}g(z)\,w'(z)\,dz
=\int_{-\infty}^{\infty}z\,g(z)\,w(z)\,dz .
$$
:eqlabel:`eq_mdl-stein-1d`

在钟形权重下，乘以 $z$ 的效果等同于对 $g$ 求导。对每个多项式 $g$ 两个假设都成立。取 $g(z)=z$ 得到 $\int z^2 w\,dz=\int w\,dz$：钟形权重下 $z^2$ 的均值为 $1$，与归一化常数 $\int w\,dz$ 到底是多少无关（我们将在 :eqref:`eq_mdl-normal-normalizer` 中展示其为 $\sqrt{2\pi}$）。取 $g(z)=z^3$ 得到 $\int z^4 w\,dz=3\int z^2 w\,dz=3\int w\,dz$，所以 $z^4$ 的均值为 $3$。一旦将 $w$ 归一化为标准正态密度 $p=w/\sqrt{2\pi}$，这便变为 $\mathbb{E}[g'(Z)]=\mathbb{E}[Z\,g(Z)]$，即标准正态上的 Stein 恒等式。将导数从未知因子移到已知因子上，也是 score matching (:numref:`sec_mdl-score-matching-diffusion-flow`, :cite:`Hyvarinen.2005`) 背后的关键步骤。在 $\mathbb{R}^d$ 中，相应的规则移动的是散度而不是一维导数；:numref:`sec_mdl-dyn-vector-calculus` 在首次需要时介绍了散度、拉普拉斯算子以及那个多元恒等式。

### 换元积分

将链式法则通过求值法则倒过来读，产生换元法则。假设 $u$ 在 $[a,b]$ 上连续可微，$f$ 在包含 $u([a,b])$ 的一个区间上连续，且 $G$ 是其原函数。由链式法则，$(G\circ u)'(x)=f(u(x))\,u'(x)$，所以

$$
\int_a^b f(u(x))\,u'(x)\,dx=\int_a^b (G\circ u)'(x)\,dx=G(u(b))-G(u(a))=\int_{u(a)}^{u(b)}f(y)\,dy .
$$

从右向左读，这是 **变元公式**

$$
\int_{u(a)}^{u(b)} f(y)\,dy = \int_a^b f(u(x))\,\frac{du}{dx}\,dx .
$$
:eqlabel:`eq_mdl-change_var`

换言之，积分域上的 $y$ 积分可以改写为 $x$ 积分，前提是将被积函数乘以局部伸展因子 $du/dx$。注意 $u$ 甚至不需要单调。

一个薄切片使伸展因子变得显而易见。将 $[a,b]$ 划分为宽度为 $\epsilon$ 的切片。映射 $u$ 将 $x$ 处的切片带到 $y=u(x)$ 处的一个近似宽度为 $\epsilon\,u'(x)$ 的切片，在那里曲线的高度为 $f(y)=f(u(x))$。因此其面积为 $f(u(x))\,u'(x)\,\epsilon$，正是 $x$ 积分所求和的量 (:numref:`fig_mdl-rect-transform`)。

![在变换 $y=u(x)$ 下的一个薄条。左侧是 $x$ 侧（公式的右侧）：$x$ 处宽度为 $\epsilon$、高度为 $f(u(x))$ 的薄条。右侧是 $y$ 侧：其像，宽度为 $\epsilon\,u'(x)$、高度相同。要匹配两个面积，需要因子 $du/dx$。](../img/mdl-cal-rect-trans.svg)
:label:`fig_mdl-rect-transform`

在实践中，换元法通过在被积函数中识别模式 $f(u(x))\,u'(x)$ 来起作用。在 $\int_0^1 x\,e^{-x^2}\,dx$ 中，令 $u(x)=x^2$，于是 $u'(x)=2x$；被积函数为 $\tfrac12 e^{-u(x)}u'(x)$，因而

$$
\int_0^1x\,e^{-x^2}\,dx=\frac12\int_0^1e^{-y}\,dy=\frac{1-e^{-1}}2\approx 0.316 .
$$

这里因子 $x$ 提供了换元所需的 $u'(x)$。去掉那个 $x$，就只剩下 $\int e^{-x^2}\,dx$，它没有初等原函数，正是钟形曲归一化常数 $1/\sqrt{2\pi}$ 所依赖的积分。要在 :eqref:`eq_mdl-gaussian-integral` 中对其求值，我们将通过进入二维空间并切换到极坐标来获得缺失的因子。

## 多重积分

从这一点起，我们不证明两个标准定理，两者均出自 :cite:`Folland.1999`：Fubini 定理与多元变元公式。

### 二重积分与 Fubini 定理

由于我们通向 $\int e^{-x^2}\,dx$ 的路径要经过二维空间，我们首先将积分从区间扩展到平面区域。考虑平面上的二维钟面 $f(x,y)=e^{-x^2-y^2}$，在正方形 $[-2,2]^2$ 上，它在基平面之上围合一个体积。我们近似该体积，就像近似面积一样：用 $\epsilon\times\epsilon$ 正方形铺设底面，在每个正方形上竖起高度为 $f$ 的柱子，并将柱子体积相加 (:numref:`fig_mdl-bell-surface`)。对于矩形 $R=[a,b]\times[c,d]$ 上的函数 $f$，这些盒子和在 $\epsilon\to0$ 时的极限就是 **二重积分** $\iint_R f(x,y)\,dx\,dy$，即曲面下的有向体积。

![钟面 $z=e^{-x^2-y^2}$ 在正方形 $[-2,2]^2$ 上。用 $\epsilon\times\epsilon$ 的正方形（$\epsilon=0.5$）铺设底面，并在每个正方形上放置高度为 $f$ 的盒子，以近似曲面下的体积；固定 $x$ 处高亮显示的柱子对应 Fubini 定理中的一个内部和。](../img/mdl-bell-surface.svg)
:label:`fig_mdl-bell-surface`

我们如何用一维工具计算这样一个体积？任何有限和都可以按任意顺序求和。将网格正方形沿 $x$ 方向索引为 $i$、沿 $y$ 方向索引为 $j$，我们可以按列求和（:numref:`fig_mdl-sum-order`）：

$$
\sum_{i,j}\epsilon^2 f(a+\epsilon i,c+\epsilon j)
=\sum_i \epsilon\Bigl(\sum_j \epsilon\, f(a+\epsilon i,c+\epsilon j)\Bigr).
$$

内部和是 $\int_c^d f(a+\epsilon i,y)\,dy$ 的左端点近似，即在 $x=a+\epsilon i$ 处曲面的横截面面积（:numref:`fig_mdl-bell-surface` 中高亮列），而外部和将该切片面积在 $x$ 方向上积分。

![将角点为 $(a,c)$ 的 $\epsilon\times\epsilon$ 网格单元按 $i$（沿 $x$）和 $j$（沿 $y$）索引进行求和。（1）在固定 $i$ 处对每一列按 $j$ 求和。（2）从左到右将列总计相加。对有限和重排序不改变任何东西；这一离散事实支撑着逐次积分。](../img/mdl-cal-sum-order.svg)
:label:`fig_mdl-sum-order`

对有限网格和重排序是基本事实，但要确保这种等式在 $\epsilon\to0$ 的极限中成立，需要一个定理和一个条件。**Fubini 定理**指出，如果 $f$ 在 $R$ 上是 **绝对可积** 的，即 $\iint_R|f(x,y)|\,dx\,dy<\infty$，那么二重积分等于任一逐次积分：

$$
\iint_R f(x,y)\,dx\,dy
= \int_c^{d}\!\left(\int_a^{b} f(x,y)\,dx\right)dy
= \int_a^{b}\!\left(\int_c^{d} f(x,y)\,dy\right)dx .
$$
:eqlabel:`eq_mdl-fubini`

几何上，体积可以按任一方向逐片计算。当 $f\ge0$ 时，无需任何可积性检查，这种等式就成立，三边都可以等于 $+\infty$（Tonelli 定理）。概率密度、平方损失及其他非负被积函数因此无需验证；对于带符号的被积函数，我们必须先检查 $\iint|f|<\infty$。每当我们从联合密度中边缘化一个变量，或将一个期望与另一个积分互换时，Fubini 定理都在起作用。

最常见的特例是积分被积函数 $f(x,y)=g(x)h(y)$。由于 $g(x)$ 对 $y$ 是常数，它可以直接从内部积分中提出，$\int_c^d g(x)h(y)\,dy=g(x)\int_c^d h(y)\,dy$，从而得到

$$
\iint_R g(x)\,h(y)\,dx\,dy=\int_a^b g(x)\,dx\int_c^d h(y)\,dy .
$$
:eqlabel:`eq_mdl-fubini-product`

积分被积函数逐因子积分。至关重要的是，二维钟面以这种方式分解，$e^{-x^2-y^2}=e^{-x^2}e^{-y^2}$，而我们下面对高斯积分的求值就建立在此观察之上。

绝对可积性假设并非纯粹形式。考虑 $[0,1]^2$ 上的 $f(x,y)=(x^2-y^2)/(x^2+y^2)^2$。快速求导表明 $\partial_y\bigl(y/(x^2+y^2)\bigr)=f(x,y)$，因此求值法则给出 $x>0$ 时的 $\int_0^1 f(x,y)\,dy=\frac1{1+x^2}$，并在 $x$ 上积分得到 $\int_0^1\frac{dx}{1+x^2}=\arctan 1=\frac\pi4$。然而，由于 $f(x,y)=-f(y,x)$，反向顺序的积分给出 $-\frac\pi4$。两种顺序的结果不一致，因为 $\iint|f|=\infty$：在原点附近，$|f|$ 类似于距离的平方倒数，其总体积发散。

当定义域 $D$ 不是矩形时，$\int_D f(\mathbf x)\,d\mathbf x$ 通过 *零扩展* 定义：在 $D$ 外部将 $f$ 设为 $0$，并在包含 $D$ 的任意矩形上积分。

### 多维变元公式

一维伸展因子 $du/dx$ 自然地推广到更高维度，而线性映射已经展示了它必须采取的形式。线性映射以其行列式的绝对值缩放每个面积或体积（:numref:`sec_mdl-linear-maps`），而行列式的符号仅追踪方向。例如，映射 $\boldsymbol\phi(u,v)=(au,bv)$，其中 $a,b>0$ 的行列式为 $ab$，它将单位圆盘（面积 $\pi$）拉伸为椭圆 $x^2/a^2+y^2/b^2\le1$，其面积因此为 $\pi ab$。

局部地，一个光滑非线性映射看起来是线性的，其雅可比矩阵作为线性近似；体积缩放因子随点而异。设 $\Omega\subseteq\mathbb{R}^n$ 为开集，并让 $\boldsymbol{\phi}:\Omega\to\mathbb{R}^n$ 是其像上的一个 **$C^1$-同胚映射**：$\boldsymbol{\phi}$ 是连续可微且单射的，且其雅可比矩阵 $\mathbf J_{\boldsymbol\phi}$（来自 :numref:`sec_mdl-matrix-calculus` 的偏导数矩阵）在 $\Omega$ 上的每一点都满足 $\det\mathbf J_{\boldsymbol\phi}(\mathbf{x})\neq 0$。单射性防止映射将空间折叠到自身上，而非零行列式防止其将一个区域压扁到较低维度。在这些条件下，对于任何绝对可积的 $f$，

$$
\int_{\boldsymbol{\phi}(\Omega)} f(\mathbf{y})\,d\mathbf{y}
= \int_{\Omega} f(\boldsymbol{\phi}(\mathbf{x}))\,
  \bigl|\det \mathbf J_{\boldsymbol\phi}(\mathbf{x})\bigr|\,d\mathbf{x}.
$$
:eqlabel:`eq_mdl-change_var_nd`

$\mathbf x$ 处体积为 $d\mathbf x$ 的无穷小立方体，在 $\mathbf y=\boldsymbol\phi(\mathbf x)$ 处映射为体积为 $|\det\mathbf J_{\boldsymbol\phi}(\mathbf x)|\,d\mathbf x$ 的无穷小平行多面体，雅可比行列式相应地调整被积函数以补偿该局部畸变。:numref:`fig_mdl-cov-jacobian` 将一维和二维图并列展示。

![左侧：一维变换将长度为 $\epsilon$ 的线段按 $u'(x)$ 缩放。右侧：二维中，线性映射 $\boldsymbol\phi$ 将单位正方形送到一个平行四边形，其面积为体积因子 $|\det\mathbf J_{\boldsymbol\phi}|$。](../img/mdl-cal-cov-jacobian.svg)
:label:`fig_mdl-cov-jacobian`

为何 :eqref:`eq_mdl-change_var_nd` 带有绝对值 $|\det\mathbf J_{\boldsymbol\phi}|$ 而非 $\det\mathbf J_{\boldsymbol\phi}$？因为左侧在无方向集合上积分，而非在有序端点之间积分。在一维中，积分限的顺序承载符号：如果 $u$ 递减，:eqref:`eq_mdl-change_var` 中的积分限反向，而 $u'<0$，两个负号抵消，因此我们可以等价地以 $|u'|$ 在像区间上积分。$\mathbb R^n$ 中的区域没有自然顺序，因此只有这个无符号形式才能推广。

当 $f$ 是概率密度时，:eqref:`eq_mdl-change_var_nd` 告诉我们密度如何在光滑可逆映射下变换，这正是归一化流计算其输出密度的方式 (:numref:`sec_mdl-joint-distributions`)。

### 高斯积分

钟形曲的归一化常数 $1/\sqrt{2\pi}$ 源于一维积分 $\int_{-\infty}^\infty e^{-x^2}\,dx$。微积分基本定理无法给出闭式解：$e^{-x^2}$ 当然有一个原函数，因为它是连续的，但那是一种根本性的新函数，无法用初等函数表示。令人惊讶的是，整条实轴上的积分仍然可以通过绕道二维空间求出闭式形式。该论证分三步进行，是本节中最优雅的计算。（归一化后，原函数是 **误差函数** $\operatorname{erf}(x)=\frac2{\sqrt\pi}\int_0^x e^{-t^2}\,dt$，它在 $x\to\infty$ 时趋于 $1$，即我们即将证明的结果；标准库将其作为 `math.erf` 提供。）

**I. 平方与因式分解。** 在正方形 $[-b,b]^2$ 上，乘积规则 :eqref:`eq_mdl-fubini-product` 给出
$\iint_{[-b,b]^2}e^{-x^2-y^2}\,dx\,dy=\bigl(\int_{-b}^b e^{-x^2}\,dx\bigr)^2$。令 $b\to\infty$ 在两边取极限得到

$$
\left(\int_{-\infty}^{\infty} e^{-x^2}\,dx\right)^{\!2}
= \lim_{b\to\infty}\iint_{[-b,b]^2} e^{-x^2-y^2}\,dx\,dy
= \iint_{\mathbb R^2} e^{-x^2-y^2}\,dx\,dy .
$$
:eqlabel:`eq_mdl-gauss-square`

我们一维积分的平方就是二维钟面下的体积，该曲面绕原点具有旋转对称性。

**II. 极坐标。** 旋转对称性邀请使用极坐标，$\boldsymbol{\phi}(r,\theta)=(r\cos\theta, r\sin\theta)$，在开集 $\Omega=(0,\infty)\times(0,2\pi)$ 上，该映射是单射的。其雅可比行列式为

$$
\bigl|\det \mathbf J_{\boldsymbol\phi}\bigr|
= \left|\det\begin{bmatrix}\cos\theta & -r\sin\theta\\ \sin\theta & r\cos\theta\end{bmatrix}\right|
= r(\cos^2\theta + \sin^2\theta) = r .
$$

几何上，一个径向边长为 $dr$ 且弧长为 $r\,d\theta$ 的极单元，其面积约为 $r\,dr\,d\theta$ (:numref:`fig_mdl-polar-cell`)，这反映了离原点更远的单元更宽。至关重要的是，这个因子 $r$ 正好提供了我们在替换示例 $\int_0^1 x\,e^{-x^2}\,dx$ 中缺失的因子 $x$。

![一个带一个阴影单元的极坐标网格：径向边 $dr$ 与弧边 $r\,d\theta$，面积约为 $r\,dr\,d\theta$。切换到极坐标会将被积函数乘以 $|\det\mathbf J_{\boldsymbol\phi}|=r$。](../img/mdl-cal-polar-cell.svg)
:label:`fig_mdl-polar-cell`

**III. 求积分。** 应用 :eqref:`eq_mdl-change_var_nd` 并利用 $r e^{-r^2}$ 的原函数 $-\tfrac12 e^{-r^2}$，我们得到

$$
\iint_{\mathbb{R}^2} e^{-x^2-y^2}\,dx\,dy
= \int_0^{2\pi}\!\!\int_0^\infty r\,e^{-r^2}\,dr\,d\theta
= 2\pi\cdot\frac12 = \pi .
$$

对 :eqref:`eq_mdl-gauss-square` 取正平方根得到

$$
\int_{-\infty}^{\infty} e^{-x^2}\,dx = \sqrt{\pi} .
$$
:eqlabel:`eq_mdl-gaussian-integral`

因此 $e^{-x^2}$ 下方的总面积为 $\sqrt\pi\approx 1.7725$。

三个技术点使该论证完全严谨。首先，由于被积函数非负，在扩大正方形和在扩展圆盘上的积分趋于同一极限：每个圆盘都放得进某个正方形，而每个正方形也都放得进某个圆盘，因此增长区域的形状无关紧要。其次，极坐标映射省去了非负射线 $\theta=0$，它具有零面积，对积分不作贡献。第三，我们在有限矩形 $(0,b)\times(0,2\pi)$ 上应用变元公式，在那里被积函数有界且连续，然后再令 $b\to\infty$。

标准正态的归一化常数现在由单次替换得出。在 :eqref:`eq_mdl-change_var` 中令 $z=\sqrt2\,x$ 得到

$$
\int_{-\infty}^{\infty}e^{-z^2/2}\,dz=\sqrt2\int_{-\infty}^{\infty}e^{-x^2}\,dx=\sqrt{2\pi}.
$$
:eqlabel:`eq_mdl-normal-normalizer`

将钟形 $e^{-z^2/2}$ 除以 $\sqrt{2\pi}\approx 2.5066$ 可将其总面积缩放为 $1$，这就是标准正态密度中常数的来源。

让我们数值检验步骤 I：扩大正方形 $[-b,b]^2$ 是否真的穷尽平面并收敛到 $\pi$？下面的代码在 $\epsilon=0.01$ 时计算 $[-b,b]^2$ 上的二维网格和，与精确方体积 $\bigl(\int_{-b}^b e^{-x^2}\,dx\bigr)^2=\pi\operatorname{erf}(b)^2$ 和极限值 $\pi$ 一并打印。

```{.python .input #integral-gaussian}
eps = 0.01
for b in [1, 2, 3, 6]:
    g = -b + eps * np.arange(round(2 * b / eps))    # left ends of the slices
    x, y = np.meshgrid(g, g, indexing='ij')
    grid = np.sum(eps**2 * np.exp(-x**2 - y**2))
    print(f'b={b}  grid sum={grid:.6f}  pi*erf(b)^2={math.pi * math.erf(b)**2:.6f}'
          f'  pi={math.pi:.6f}')
```

网格和紧密追踪 $\pi\operatorname{erf}(b)^2$ 并上升至 $\pi$；到 $b=3$ 时，正方形外剩下的体积仅约为 $10^{-4}$。在 $\epsilon=0.01$ 时四位或更多小数的吻合，有简单的解释：对于对称区间上的偶函数，左法则的首阶偏差 $\tfrac\epsilon2\bigl(f(-b)-f(b)\bigr)$ 恰好恒为零。

我们现在也可以计算标准正态概率 $P(-1\le Z\le1)\approx0.68$ 了。令 $z=\sqrt2\,t$ 将 $p(z)=e^{-z^2/2}/\sqrt{2\pi}$ 下方的面积转化为误差函数：

$$
P(-1\le Z\le1)=\frac{1}{\sqrt{2\pi}}\int_{-1}^1e^{-z^2/2}\,dz
=\frac{1}{\sqrt\pi}\int_{-1/\sqrt2}^{1/\sqrt2}e^{-t^2}\,dt
=\operatorname{erf}\bigl(1/\sqrt2\bigr)\approx 0.683 .
$$

我们开头关于钟形曲的两个问题现在都有了答案，而表面上的悖论——$p(0)\approx 0.40$ 却 $P(Z=0)=0$——也消失了：密度测量的是单位长度上的概率，而一个单点是长度为零的区间。

开头还有一个悬而未决的问题。通过随机采样训练模型，需要知道当密度的一个参数变动时，这种面积如何变化，为此我们需要对积分求微分。

## 小结

定积分是薄片和的极限，测量曲线下的有向面积。微积分基本定理用反求导代替了这个极限：由于累积面积函数满足 $F'=f$，任何原函数 $G$ 都给出 $\int_a^b f\,dx=G(b)-G(a)$。分部积分与换元分别是产品规则与链式法则的逆运算。在多维中，Fubini 定理将体积积分归约为逐次的一维积分，而变元的伸展因子成为局部体积畸变 $|\det\mathbf J_{\boldsymbol\phi}|；结合极坐标，这得出了 $\int_{-\infty}^\infty e^{-x^2}\,dx=\sqrt\pi$ 和标准正态归一化常数 $\sqrt{2\pi}$。

## 练习

1. **激活函数作为累积面积。** 设 $H$ 为单位阶跃，$H(t)=1$ 当 $t>0$ 且 $H(t)=0$ 当 $t\le 0$。设 $\phi(t)=e^{-t^2/2}/\sqrt{2\pi}$ 为标准高斯密度，$\Phi(x)=\int_{-\infty}^x \phi(t)\,dt$ 为其分布函数。
    1. 证明 $\int_{-\infty}^{x} H(t)\,dt=\mathrm{ReLU}(x)$。微积分基本定理 :eqref:`eq_mdl-ftc` 的哪个假设在 $x=0$ 处失效？该积分在 $x=0$ 处的单侧导数分别是多少？
    1. 写出 $\Phi(x)=\Phi(0)+\int_0^x \phi(t)\,dt$ 以得出 $\Phi'=\phi$。然后替换 $t=\sqrt2\,s$ 以证明 $\Phi(x)=\tfrac12\bigl(1+\operatorname{erf}(x/\sqrt2)\bigr)$。
    1. :numref:`sec_mlp` 中的 GELU 激活函数为 $x\Phi(x)$。推导其导数，找出导数最大和最小的点，并在它们处用 `math.erf` 求值。GELU 的斜率落在哪个区间，该区间与 ReLU 的斜率 $0$ 和 $1$ 相比如何？
   :exlabel:`ex_mdl-integral-calculus-activation-areas`

1. **重尾。** 尾指数 $\alpha>0$ 的 *Pareto 密度* 为 $p(x)=\alpha x^{-\alpha-1}$ 当 $x\ge 1$ 时，否则 $p(x)=0$。*Cauchy 密度* 为 $p(x)=\tfrac{1}{\pi(1+x^2)}$，定义在 $\mathbb R$ 上。
    1. 证明 Pareto 密度对每个 $\alpha>0$ 都归一化。对于哪些 $\alpha$，$\mathbb{E}[X]$ 和 $\mathbb{E}[X^2]$ 是有限的？在有限的情况下计算 $\mathbb{E}[X]$。
    1. 证明 Cauchy 密度归一化，使用 $\tfrac{1}{1+x^2}$ 的原函数 $\arctan x$。
    1. 证明对于 Cauchy 密度，对每个 $b>0$ 都有 $\int_{-b}^{b} x\,p(x)\,dx=0$。为什么根据 :eqref:`eq_mdl-improper` 之后的 $\int_{-\infty}^{\infty}$ 定义，Cauchy 密度仍然没有均值？$\int_0^b x\,p(x)\,dx$ 随 $b$ 以何种速度增长？
   :exlabel:`ex_mdl-integral-calculus-heavy-tails`

1. **利用分部积分的 Gamma 函数。** *Gamma 函数* 为 $\Gamma(t)=\int_0^\infty u^{t-1}e^{-u}\,du$。对于 $t<1$，被积函数在 $u=0$ 处无界，且在 $0$ 附近的积分由极限定义，$\int_0^1=\lim_{a\to 0^+}\int_a^1$，如 :numref:`subsec_mdl-improper-integrals` 中所述。
    1. 积分在 $u=0$ 处对哪些 $t$ 收敛？将条件与 :numref:`subsec_mdl-improper-integrals` 中 $\int_0^1x^{-s}\,dx$ 的检验进行比较。
    1. 在一般 $t>0$ 处利用 :eqref:`eq_mdl-parts` 进行分部积分，以证明 $\Gamma(t+1)=t\,\Gamma(t)$，并得出对每个整数 $n\ge 0$ 都有 $\Gamma(n+1)=n!$。论证在哪里使用了 $t>0$？利用结果计算指数密度 $e^{-u}$ 在 $u\ge 0$ 上的方差，其均值已在 :numref:`subsec_mdl-integration-by-parts` 中计算。
    1. 替换 $u=x^2$ 并利用高斯积分 :eqref:`eq_mdl-gaussian-integral` 求出 $\Gamma(\tfrac12)$。
    1. 将乘积规则 :eqref:`eq_mdl-fubini-product` 应用 $d$ 次，得到 $\int_{\mathbb R^d}e^{-\|\mathbf x\|^2}\,d\mathbf x=\pi^{d/2}$。在极坐标形式下，相同积分为 $S_{d-1}\int_0^\infty r^{d-1}e^{-r^2}\,dr$，其中 $S_{d-1}$ 是 $\mathbb R^d$ 中单位球面的表面积。证明径向积分为 $\tfrac12\Gamma(d/2)$ 并推导 $S_{d-1}=2\pi^{d/2}/\Gamma(d/2)$。在 $r\in[0,1]$ 上积分 $S_{d-1}r^{d-1}$ 以表明单位球的体积为 $V_d=\pi^{d/2}/\Gamma(d/2+1)$。对 $d\in\{1,2,3,5,10,20\}$ 求 $V_d$ 并解释为什么 $V_d\to0$。在立方体 $[-1,1]^{10}$ 上，每轴三个点的中点网格有 $3^{10}$ 个点；其中有多少分落在单位球内部，这对高维网格意味着什么？
   :exlabel:`ex_mdl-integral-calculus-gamma-function`

1. **交换积分顺序。** Fubini 定理 :eqref:`eq_mdl-fubini`，连同非矩形区域的零扩展，允许我们选择积分顺序。
    1. $\int_0^1\bigl(\int_y^1 e^{-x^2}\,dx\bigr)\,dy$ 的内部积分没有初等原函数。画出积分区域的三角形，反转顺序，并以闭式形式求出该积分。
    1. 设 $X\ge 0$ 具有密度 $p$。将 $x=\int_0^x dt$ 写入 $\mathbb{E}[X]=\int_0^\infty x\,p(x)\,dx$ 并交换两个积分，以证明 $\mathbb{E}[X]=\int_0^\infty P(X>t)\,dt$。即使 $\mathbb{E}[X]=\infty$，交换为何仍然有效？在密度 $\lambda e^{-\lambda x}$（$x\ge 0$）上验证该公式。
   :exlabel:`ex_mdl-integral-calculus-order-of-integration`

1. **高斯归一化常数与矩。** 本文归一化了标准正态并利用钟形权重上的 Stein 恒等式 :eqref:`eq_mdl-stein-1d` 计算了其矩。设 $p(x)=\tfrac{1}{\sqrt{2\pi\sigma^2}}\exp\bigl(-\tfrac{(x-\mu)^2}{2\sigma^2}\bigr)$，其中 $\sigma>0$。
    1. 替换 $x=\mu+\sigma z$ 并利用 :eqref:`eq_mdl-normal-normalizer` 表明 $p$ 归一化。密度 $\tfrac{1}{\sqrt\pi}e^{-x^2}$ 的 $\mu$ 和 $\sigma^2$ 是多少？
    1. 设 $X$ 具有密度 $p$，并设 $g$ 为连续可微且当 $x\to\pm\infty$ 时 $g(x)\,p(x)\to 0$。利用 $p'(x)=-\tfrac{x-\mu}{\sigma^2}\,p(x)$ 与分部积分，证明

       $$\mathbb{E}\bigl[(X-\mu)\,g(X)\bigr]=\sigma^2\,\mathbb{E}\bigl[g'(X)\bigr].$$

       推导出 $\mathbb{E}[(X-\mu)^2]=\sigma^2$ 和 $\mathbb{E}[(X-\mu)^4]=3\sigma^4$。
    1. 设 $\boldsymbol\Sigma=\mathbf L\mathbf L^\top$ 为具有可逆 $\mathbf L$ 的 $d\times d$ 协方差矩阵。利用 :eqref:`eq_mdl-change_var_nd` 中的变元 $\mathbf x=\mathbf L\mathbf z$ 与乘积规则 :eqref:`eq_mdl-fubini-product`，证明

       $$\int_{\mathbb R^d}\exp\bigl(-\tfrac12\mathbf x^\top\boldsymbol\Sigma^{-1}\mathbf x\bigr)\,d\mathbf x=(2\pi)^{d/2}\,(\det\boldsymbol\Sigma)^{1/2}.$$
   :exlabel:`ex_mdl-integral-calculus-gaussian-normalizers`

:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/414)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/1092)
:end_tab:


:begin_tab:`tensorflow`
[Discussions](https://d2l.discourse.group/t/1093)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/1093)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §34.6]{.kicker}

Integral Calculus<br>**Riemann sums · Fundamental Theorem · improper integrals · integration by parts & substitution · Fubini's theorem · Jacobian determinants · Gaussian integral**
:::
:::

::: {.slide title="Why Continuous Probabilities Require Integration"}
[Motivation]{.kicker}

::: {.cols .vc}
::: {.col}
- **The Standard Normal Paradox:** For $Z \sim \mathcal{N}(0, 1)$, density height peaks at $p(0) \approx 0.40$, yet single-point probability is $P(Z = 0) = 0$; only intervals carry positive area ($P(-1 \le Z \le 1) = \int_{-1}^1 p(z)\,dz \approx 0.683$).
- **Two Foundational Questions:** How do we evaluate definite integrals via antiderivatives, and why does $\int_{-\infty}^\infty e^{-z^2/2}\,dz = \sqrt{2\pi}$?
:::

::: {.col .fig .big}
@fig:ch34-calc-density-area-paradox
:::
:::
:::

::: {.slide title="Riemann Sums: Slicing Area into Thin Rectangles"}
[The Definite Integral]{.kicker}

::: {.cols .vc}
::: {.col}
- **Left-endpoint rectangles on $f(x) = x^2$ over $[0, 1]$:** Dividing $[0, 1]$ into $N$ slices of width $\epsilon = 1/N$ gives the exact closed-form sum:
  $$\sum_{i=0}^{N-1} \frac{1}{N}\left(\frac{i}{N}\right)^2 = \frac{1}{3} - \frac{1}{2N} + \frac{1}{6N^2}$$
  which converges to $\tfrac{1}{3}$ with first-order error $\approx \tfrac{1}{2N} = \tfrac{\epsilon}{2}$.
- **General Riemann integral:** A bounded function $f$ is **Riemann integrable** on $[a, b]$ if every tagged partition sum $\sum_{i=1}^N f(\xi_i)(x_i - x_{i-1})$ converges to the same limit $\int_a^b f(x)\,dx$ as the maximum slice width $\|P\| \to 0$.
:::

::: {.col .fig}
![](../img/mdl-cal-riemann.svg){width=100%}
:::
:::
:::

::: {.slide title="First-Order Discretization Error of Left Sums"}
[Convergence Rate]{.kicker}

On our running integral $\int_0^2 \frac{x}{1 + x^2}\,dx = \tfrac{1}{2}\log 5 \approx 0.804719$, cutting the slice width $\epsilon$ tenfold reduces the left-sum error tenfold:

@!integral-riemann-converge

::: {.d2l-note}
**Why the error equals $\tfrac{\epsilon}{2}(f(a) - f(b)) = -0.2\epsilon$:** Summing the triangular excess $\tfrac{\epsilon^2}{2}f'(x_i)$ above each left rectangle yields $\tfrac{\epsilon}{2}\int_a^b f'(x)\,dx = \tfrac{\epsilon}{2}(f(b) - f(a))$.
:::
:::

::: {.slide title="Signed Area and Monotonicity of the Integral"}
[Integral Properties]{.kicker}

::: {.cols .vc}
::: {.col}
- **Signed area above and below the axis:** Lobes below the horizontal axis ($f(\xi_i) < 0$) enter Riemann sums with negative height and subtract from the total area.
- **Oriented limits:** Integrating from right to left negates slice widths, so $\int_b^a f(x)\,dx = -\int_a^b f(x)\,dx$.
- **Monotonicity:** If $f(x) \le g(x)$ everywhere on $[a, b]$, every tagged sum of $f$ is bounded by that of $g$, so $\int_a^b f(x)\,dx \le \int_a^b g(x)\,dx$.
:::

::: {.col .fig}
![](../img/mdl-cal-signed-area.svg){width=100%}
:::
:::
:::

::: {.slide title="Interval Additivity and the Area-So-Far Function"}
[Accumulated Area]{.kicker}

::: {.cols .vc}
::: {.col}
- **Additivity over subintervals:** Any partition containing $b \in [a, c]$ splits into partitions of $[a, b]$ and $[b, c]$, giving $\int_a^c f\,dx = \int_a^b f\,dx + \int_b^c f\,dx$.
- **The area-so-far function $F(x)$:** Fix a base point $a$ and treat the upper endpoint $x$ as a variable:
  $$F(x) = \int_a^x f(y)\,dy$$
- **Every integral is a difference of $F$:** By additivity, the area over $[x_1, x_2]$ is simply $\int_{x_1}^{x_2} f(x)\,dx = F(x_2) - F(x_1)$.
:::

::: {.col .fig}
![](../img/mdl-cal-sub-area.svg){width=100%}
:::
:::
:::

::: {.slide title="The Fundamental Theorem of Calculus (FTC)"}
[Rate of Area Accumulation]{.kicker}

::: {.cols .vc}
::: {.col}
- **Theorem (FTC Part 1):** Let $f$ be Riemann integrable on $[a, b]$ and define $F(x) = \int_a^x f(y)\,dy$. At any interior point $x \in (a, b)$ where $f$ is continuous, $F$ is differentiable and
  $$\frac{dF}{dx}(x) = f(x)$$
- **Squeeze proof via monotonicity & additivity:** Nudging $x \mapsto x+\epsilon$ ($\epsilon > 0$) adds a single sliver $F(x+\epsilon) - F(x) = \int_x^{x+\epsilon} f(y)\,dy$. Setting $m_\epsilon = \inf_{[x, x+\epsilon]} f$ and $M_\epsilon = \sup_{[x, x+\epsilon]} f$, monotonicity traps the sliver between two rectangles:
  $$m_\epsilon \le \frac{F(x+\epsilon) - F(x)}{\epsilon} \le M_\epsilon$$
  By continuity of $f$ at $x$, both $m_\epsilon, M_\epsilon \to f(x)$ as $\epsilon \to 0$.
:::

::: {.col .fig}
![](../img/mdl-cal-ftc-sliver.svg){width=100%}
:::
:::
:::

::: {.slide title="The Evaluation Rule and Antiderivative Pitfalls"}
[Computing Integrals]{.kicker}

::: {.cols .vc}
::: {.col}
- **Evaluation Rule (FTC Part 2):** If $f$ is continuous on $[a, b]$ and $G'(x) = f(x)$ for **all** $x \in [a, b]$, then $\int_a^b f(x)\,dx = G(b) - G(a)$.
- **Running Example:** $\int_0^2 \frac{x}{1+x^2}\,dx = [\tfrac{1}{2}\log(1+x^2)]_0^2 = \tfrac{1}{2}\log 5$.
- **Singular Antiderivative Trap:** Writing $\int_{-1}^1 x^{-2}\,dx = [-1/x]_{-1}^1 = -2$ is false because $-1/x$ blows up at $x = 0 \in [-1, 1]$.
:::

::: {.col .fig .big}
@fig:ch34-calc-ftc-eval-pitfall
:::
:::
:::

::: {.slide title="Verifying the Area-So-Far Function Across [0, 2]"}
[Numerical Check]{.kicker}

Comparing the cumulative left-endpoint sum $F(x) = \int_0^x \frac{y}{1+y^2}\,dy$ against $G(x) - G(0) = \tfrac{1}{2}\log(1+x^2)$ across the entire grid $[0, 2]$ confirms that the maximum gap sits at $x = 1$ (where $f(1) = \tfrac{1}{2}$ peaks) and equals $\tfrac{\epsilon}{2}f(1) = \tfrac{\epsilon}{4}$:

@!integral-ftc-check
:::

::: {.slide title="Improper Integrals and Heavy-Tailed Power Laws"}
[Unbounded Domains & Blow-Ups]{.kicker}

::: {.cols .vc}
::: {.col}
- **Power-Law Convergence Thresholds:**
  - Unbounded tail $\int_1^\infty x^{-s}\,dx = \frac{1}{s-1}$ converges iff $s > 1$.
  - Endpoint blow-up $\int_0^1 x^{-s}\,dx = \frac{1}{1-s}$ converges iff $s < 1$.
- **Heavy-Tailed Moment Existence ($p(x) \propto x^{-s}$):** Normalizable for $s > 1$, finite mean for $s > 2$, and finite variance for $s > 3$.
:::

::: {.col .fig .big}
@fig:ch34-calc-improper-power-laws
:::
:::
:::

::: {.slide title="Truncation Error vs. Discretization Error"}
[Numerical Quadrature Pitfall]{.kicker}

Approximating an improper integral $\int_0^\infty e^{-x}\,dx = 1$ on a finite grid $[0, b]$ with slice width $\epsilon = 10^{-3}$ introduces two independent errors—domain **truncation error** $e^{-b}$ and slice **discretization error** $\tfrac{\epsilon}{2} = 0.0005$:

@!integral-improper

::: {.d2l-note}
Increasing the cutoff $b$ from $1$ to $20$ drives the truncation error $e^{-b}$ below $10^{-8}$, yet the left sum plateaus at $1.000500$: pushing $b \to \infty$ never reduces the discretization bias $\tfrac{\epsilon}{2}(f(0) - 0) = 0.0005$.
:::
:::

::: {.slide title="Integration by Parts and Stein's Identity"}
[Reversing the Product Rule]{.kicker}

::: {.cols .vc}
::: {.col}
- **Integration by Parts:** $\int_a^b u(x)v'(x)\,dx = [u(x)v(x)]_a^b - \int_a^b u'(x)v(x)\,dx$.
- **Stein's Identity for $w(z) = e^{-z^2/2}$ ($w' = -zw$):** Integrating $g'(z)w(z)$ by parts gives $\mathbb{E}[Z\,g(Z)] = \mathbb{E}[g'(Z)]$ for $Z \sim \mathcal{N}(0, 1)$, yielding $\mathbb{E}[Z^2] = 1$ and $\mathbb{E}[Z^4] = 3$ without antiderivatives.
:::

::: {.col .fig .big}
@fig:ch34-calc-ibp-stein
:::
:::
:::

::: {.slide title="Change of Variables (Substitution) in 1D"}
[Reversing the Chain Rule]{.kicker}

::: {.cols .vc}
::: {.col}
- **Chain rule read backward:** If $G' = f$, then $(G \circ u)'(x) = f(u(x))\,u'(x)$, so the evaluation rule yields the **1D change-of-variables formula**:
  $$\int_{u(a)}^{u(b)} f(y)\,dy = \int_a^b f(u(x))\,\frac{du}{dx}\,dx$$
- **Geometric stretch factor $du/dx$:** A slice of width $\epsilon$ at $x$ maps to an image slice at $y = u(x)$ of width $\Delta y \approx u'(x)\epsilon$ and height $f(u(x))$.
- **Worked example:** In $\int_0^1 x e^{-x^2}\,dx$, setting $y = u(x) = x^2$ ($dy = 2x\,dx$) supplies the derivative factor $u'(x)$ and yields $\tfrac{1}{2}\int_0^1 e^{-y}\,dy = \tfrac{1 - e^{-1}}{2} \approx 0.316$.
:::

::: {.col .fig}
![](../img/mdl-cal-rect-trans.svg){width=100%}
:::
:::
:::

::: {.slide title="Double Integrals and Volume Under a Surface"}
[Multiple Integrals]{.kicker}

::: {.cols .vc}
::: {.col}
- **From intervals to rectangles $R = [a, b] \times [c, d]$:** Tile the base plane with $\epsilon \times \epsilon$ squares of area $\epsilon^2$, erect a vertical column of height $f(x_i, y_j)$ on each cell, and take the limit as $\epsilon \to 0$:
  $$\iint_R f(x, y)\,dx\,dy = \lim_{\epsilon \to 0} \sum_{i, j} \epsilon^2 f(x_i, y_j)$$
- **Signed volume:** Just as in 1D, regions where $f(x, y) > 0$ contribute positive volume and regions where $f(x, y) < 0$ contribute negative volume.
- **2D Gaussian bell:** The surface $z = e^{-x^2 - y^2}$ over $[-2, 2]^2$ is rotationally symmetric and factors as $e^{-x^2}e^{-y^2}$.
:::

::: {.col .fig}
![](../img/mdl-cal-bell-surface.svg){width=100%}
:::
:::
:::

::: {.slide title="Fubini's Theorem and Factoring Product Integrands"}
[Iterated Integration]{.kicker}

::: {.cols .vc}
::: {.col}
- **Fubini's theorem:** If $f$ is **absolutely integrable** on $R$ ($\iint_R |f| < \infty$), or if $f \ge 0$ everywhere (**Tonelli's theorem**), we can compute the double integral by slicing in either order:
  $$\iint_R f(x,y)\,dx\,dy = \int_a^b\!\left(\int_c^d f(x,y)\,dy\right)dx$$
- **Product integrands split completely:** When $f(x, y) = g(x)h(y)$, the inner factor pulls out so $\iint_R g(x)h(y)\,dx\,dy = \bigl(\int_a^b g\,dx\bigr)\bigl(\int_c^d h\,dy\bigr)$.
- **Why $\iint |f| < \infty$ matters:** For $f(x,y) = \frac{x^2-y^2}{(x^2+y^2)^2}$ on $[0,1]^2$, $\iint |f| = \infty$ and the two orders disagree ($+\frac{\pi}{4}$ vs. $-\frac{\pi}{4}$).
:::

::: {.col .fig}
![](../img/mdl-cal-sum-order.svg){width=100%}
:::
:::
:::

::: {.slide title="Multivariable Change of Variables & Jacobian Det"}
[Volume Distortion in R^n]{.kicker}

::: {.cols .vc}
::: {.col}
- **From 1D stretch $|u'(x)|$ to $n$-D volume factor $|\det \mathbf{J}_{\boldsymbol{\phi}}|$:** Let $\boldsymbol{\phi} : \Omega \to \mathbb{R}^n$ be a $C^1$-diffeomorphism (continuously differentiable, injective, with $\det \mathbf{J}_{\boldsymbol{\phi}}(\mathbf{x}) \ne 0$ everywhere on open $\Omega$).
- **Change-of-variables theorem:** For any absolutely integrable $f$,
  $$\int_{\boldsymbol{\phi}(\Omega)} f(\mathbf{y})\,d\mathbf{y} = \int_{\Omega} f(\boldsymbol{\phi}(\mathbf{x}))\,\bigl|\det \mathbf{J}_{\boldsymbol{\phi}}\bigr|\,d\mathbf{x}$$
- **Geometric meaning:** Locally, $\boldsymbol{\phi}$ acts like its Jacobian matrix $\mathbf{J}_{\boldsymbol{\phi}}(\mathbf{x})$, mapping an infinitesimal cube of volume $d\mathbf{x}$ to a parallelepiped of volume $|\det \mathbf{J}_{\boldsymbol{\phi}}(\mathbf{x})|\,d\mathbf{x}$.
:::

::: {.col .fig}
![](../img/mdl-cal-cov-jacobian.svg){width=100%}
:::
:::
:::

::: {.slide title="Density Transformation in Normalizing Flows"}
[Deep Generative Models]{.kicker}

::: {.cols .vc}
::: {.col}
- **Conservation of Probability Mass ($\mathbf{Y} = \boldsymbol{\phi}(\mathbf{X})$):** $P(\mathbf{Y} \in \boldsymbol{\phi}(\Omega)) = P(\mathbf{X} \in \Omega)$ forces $p_{\mathbf{Y}}(\boldsymbol{\phi}(\mathbf{x}))\,|\det\mathbf{J}_{\boldsymbol{\phi}}(\mathbf{x})| = p_{\mathbf{X}}(\mathbf{x})$.
- **Exact Log-Likelihood Formula:** $\log p_{\mathbf{Y}}(\boldsymbol{\phi}(\mathbf{x})) = \log p_{\mathbf{X}}(\mathbf{x}) - \log|\det\mathbf{J}_{\boldsymbol{\phi}}(\mathbf{x})|$.
- **Architectural Impact:** Triangular/coupling flow layers evaluate $\log|\det\mathbf{J}_{\boldsymbol{\phi}}|$ in $O(n)$ instead of $O(n^3)$.
:::

::: {.col .fig .big}
@fig:ch34-calc-flow-density-transform
:::
:::
:::

::: {.slide title="Evaluating the Gaussian Integral via Polar Coords"}
[The √(2π) Normalizer]{.kicker}

::: {.cols .vc}
::: {.col}
Because $e^{-x^2}$ lacks an elementary antiderivative, we evaluate $I = \int_{-\infty}^\infty e^{-x^2}\,dx$ by squaring it into a 2D integral and switching to polar coordinates $\boldsymbol{\phi}(r, \theta) = (r\cos\theta, r\sin\theta)$:

- **1. Square & factor (Fubini):** $I^2 = \iint_{\mathbb{R}^2} e^{-x^2-y^2}\,dx\,dy$.
- **2. Polar Jacobian determinant:** A polar cell with sides $dr$ and $r\,d\theta$ has volume factor $|\det \mathbf{J}_{\boldsymbol{\phi}}(r, \theta)| = r(\cos^2\theta + \sin^2\theta) = r$.
- **3. Integrate with the supplied $r$ factor:**
  $$I^2 = \int_0^{2\pi}\!\!\int_0^\infty r e^{-r^2}\,dr\,d\theta = 2\pi \cdot \frac{1}{2} = \pi$$
  Taking the square root gives $I = \sqrt{\pi} \approx 1.7725$.
:::

::: {.col .fig}
![](../img/mdl-cal-polar-cell.svg){width=100%}
:::
:::
:::

::: {.slide title="Exhausting the Plane & Standard Normal Probabilities"}
[Code Verification]{.kicker}

Substituting $z = \sqrt{2}\,x$ ($dz = \sqrt{2}\,dx$) into $\int_{-\infty}^\infty e^{-x^2}\,dx = \sqrt{\pi}$ gives the standard normal normalizer $\int_{-\infty}^\infty e^{-z^2/2}\,dz = \sqrt{2\pi} \approx 2.5066$, and $P(-1 \le Z \le 1) = \operatorname{erf}(1/\sqrt{2}) \approx 0.6827$:

@!integral-gaussian

::: {.d2l-note}
Why do the 2D grid sums on $[-b, b]^2$ at $\epsilon = 0.01$ match $\pi\operatorname{erf}(b)^2$ to 6 digits even though the left rule is normally $O(\epsilon)$? For an even integrand on a symmetric interval $[-b, b]$, the first-order bias $\tfrac{\epsilon}{2}(f(-b) - f(b))$ cancels identically to zero.
:::
:::

::: {.slide title="Concept Check: Integral Calculus"}
[Review & Practice]{.kicker}

Test your understanding of the Fundamental Theorem, change of variables, and Gaussian moments:

1. **GELU & ReLU as integrals:** Let $\phi(t) = \frac{1}{\sqrt{2\pi}}e^{-t^2/2}$ be the standard normal density and $\Phi(x) = \int_{-\infty}^x \phi(t)\,dt$ its CDF. Using the Fundamental Theorem and product rule, what is the derivative of the $\mathrm{GELU}$ activation $\mathrm{GELU}(x) = x\Phi(x)$?
2. **Swapping integration order (Fubini):** The inner integral of $\int_0^1 \bigl(\int_y^1 e^{-x^2}\,dx\bigr)\,dy$ has no elementary antiderivative. Reverse the order of integration over the triangle $0 \le y \le x \le 1$ and evaluate it in closed form.
3. **Multivariate Gaussian normalizer:** For a $d$-dimensional covariance matrix $\boldsymbol{\Sigma} = \mathbf{L}\mathbf{L}^\top$ ($\det \mathbf{L} > 0$), use $\mathbf{x} = \mathbf{L}\mathbf{z}$ to evaluate $\int_{\mathbb{R}^d} \exp(-\tfrac{1}{2}\mathbf{x}^\top\boldsymbol{\Sigma}^{-1}\mathbf{x})\,d\mathbf{x}$.

::: {.d2l-note .fragment .fade-up}
**Answers:**

1. By the Fundamental Theorem, $\Phi'(x) = \phi(x)$, so the product rule gives $\mathrm{GELU}'(x) = \Phi(x) + x\phi(x)$.
2. The triangle $0 \le y \le x \le 1$ slices vertically as $0 \le x \le 1$ and $0 \le y \le x$: $\int_0^1 \bigl(\int_0^x e^{-x^2}\,dy\bigr)\,dx = \int_0^1 x e^{-x^2}\,dx = \tfrac{1}{2}(1 - e^{-1})$, as the inner $y$-integral supplies the exact missing factor $x$.
3. Under $\mathbf{x} = \mathbf{L}\mathbf{z}$, $|\det \mathbf{J}| = |\det \mathbf{L}| = (\det \boldsymbol{\Sigma})^{1/2}$ and $\mathbf{x}^\top\boldsymbol{\Sigma}^{-1}\mathbf{x} = \|\mathbf{z}\|_2^2$, so Fubini factors the integral into $(\det \boldsymbol{\Sigma})^{1/2}\prod_{i=1}^d \int_{-\infty}^\infty e^{-z_i^2/2}\,dz_i = (2\pi)^{d/2}(\det \boldsymbol{\Sigma})^{1/2}$.
:::
:::

::: {.slide title="Summary: Integral Calculus Toolkit"}
[Key Takeaways]{.kicker}

| Theorem / Technique | Mathematical Formula | Role in Probability & Deep Learning |
| :--- | :--- | :--- |
| **Definite Integral & Bias** | $\int_a^b f(x)\,dx = \lim_{\|P\|\to 0}\sum_i f(\xi_i)\Delta x_i$ | Left-sum bias is $\tfrac{\epsilon}{2}(f(a)-f(b))$; vanishes on symmetric bells |
| **Fundamental Theorem (FTC)** | $\frac{d}{dx}\int_a^x f(y)\,dy = f(x)$; $\int_a^b f(x)\,dx = G(b)-G(a)$ | Replaces slice summation with antidifferentiation ($G'=f$ on $[a,b]$) |
| **Improper Power-Law Test** | $\int_1^\infty x^{-s}dx = \frac{1}{s-1}$ ($s>1$); $\int_0^1 x^{-s}dx = \frac{1}{1-s}$ ($s<1$) | Governs when heavy-tailed distributions have finite mean/variance |
| **Integration by Parts & Stein** | $\int_a^b u v'\,dx = [uv]_a^b - \int_a^b u'v\,dx$; $\mathbb{E}[g'(Z)] = \mathbb{E}[Z g(Z)]$ | Shifts derivatives off unknown densities (score matching, moments) |
| **Fubini's Theorem** | $\iint_R f\,dx\,dy = \int_a^b(\int_c^d f\,dy)dx$ ($\iint\|f\|<\infty$ or $f\ge 0$) | Marginalizes joint densities; factors independent product integrals |
| **$n$-D Change of Variables** | $\int_{\boldsymbol{\phi}(\Omega)} f(\mathbf{y})\,d\mathbf{y} = \int_\Omega f(\boldsymbol{\phi}(\mathbf{x}))\|\det\mathbf{J}_{\boldsymbol{\phi}}(\mathbf{x})\|\,d\mathbf{x}$ | Adjusts densities by $\log\|\det\mathbf{J}_{\boldsymbol{\phi}}\|$ in normalizing flows |
| **Gaussian Integral** | $\int_{-\infty}^\infty e^{-x^2}dx = \sqrt{\pi}$ $\implies$ $\int_{-\infty}^\infty e^{-z^2/2}dz = \sqrt{2\pi}$ | Proved via 2D polar coordinates ($\|\det\mathbf{J}\| = r$); normalizes $\mathcal{N}(0,1)$ |
:::
