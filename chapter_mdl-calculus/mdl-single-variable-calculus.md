# 单变量微积分
:label:`sec_mdl-single_variable_calculus`

在深度学习中，训练神经网络的循环已很熟悉：计算损失，请框架给出梯度，把每个权重沿下降方向调小一步。我们依赖这个循环，却从未停下来问它是如何工作的。本节把导数、线性与二阶近似、步长安全界以及不可导点抽出来逐一审视。

## 极限与差商
:label:`sec_mdl-limit-approx`

训练神经网络遵循同一节奏：计算损失，请框架给出其梯度，然后沿梯度方向把每个权重向下调整一小步。我们一直依赖这个循环，却未曾停下来问两个关于它如何工作的自然问题。第一，假设我们将学习率加倍后，训练运行突然发散。梯度本身仍然正确，但步长已将我们带出局部斜率能可靠预测损失的小邻域。那个线性近似能被信任多远？第二，注意梯度是多么便宜。通过每次扰动一亿个权重中的一个来估计每个斜率，需要一亿次前向传递，而一次后向调用以大约几次前向传递的成本就返回所有斜率。这是如何做到的？

这两个问题都属于微积分，这是一门诞生于十七世纪的学科，当时牛顿和莱布尼茨问如何测量连续变化以及如何把无数个微小片段加起来。他们的两个工具，导数和积分，彼此是逆运算。在深度学习中，导数提供了当前权重附近损失曲面的最佳线性模型，除了损失值本身，它是优化器所见的唯一信息。一旦数据或权重是随机的，积分就登场了：概率或期望损失是一条曲线下的面积，而像策略梯度（:numref:`sec_policygradient`）这样的方法必须对它们所采样的分布求该积分的导数。

在书的前面部分，我们陈述了求导的基本规则（:numref:`sec_calculus`），并将自动微分视为一个现成的工具（:numref:`sec_autograd`）。主要章节不需要更多内容，因此本节可供想了解机制为何工作及其保证来自何处的读者选读。三个结果承担了大部分工作：下降引理，它将曲率上界转化为 :numref:`sec_gd` 中引用的安全步长规则；以雅可比乘积形式写出的链式法则，当从损失向后相乘时变得更便宜，从而得到反向传播（:numref:`sec_backprop`）；以及两种对期望梯度进行估计的互补方法，它们在泛用性与方差之间做权衡。

### 差商
:label:`subsec_mdl-difference-quotient`

我们先从一个具体的函数开始，它会在本节中反复出现。令

$$
f(x) = x^2 + 1701(x-4)^3.
$$

这不是一个你会在神经网络中遇到的损失函数，但它说明了有限差分为什么脆弱。在 $x=4$ 处的斜率是 $f'(4)=2(4)=8$。有限差分估计它为

$$
\frac{f(4+\epsilon)-f(4)}{\epsilon},
$$

我们把 $\epsilon$ 越来越小，看看估计值是否稳定：

```{.python .input #single-variable-calculus-imports}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #single-variable-calculus-imports}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #single-variable-calculus-imports}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #single-variable-calculus-imports}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #single-variable-calculus-differential-calculus-4}
def f(x):
    return x**2 + 1701*(x-4)**3

# Slope of the secant through x=4, for shrinking epsilon
for epsilon in [0.1, 0.001, 0.0001, 0.00001]:
    print(f'epsilon = {epsilon:.5f} -> {(f(4+epsilon) - f(4)) / epsilon:.5f}')
```

At $\epsilon=0.1$，割线斜率是 $25.11$，超过真极限的三倍，打印出的值只有在 $\epsilon$ 达到 $0.001$ 时才靠近 $8$。展开 $f(4+\epsilon)-f(4)=8\epsilon+\epsilon^2+1701\epsilon^3$ 说明了原因：差商等于 $8+\epsilon+1701\epsilon^2$，所以三次项在 $\epsilon=0.1$ 时贡献 $17$，但在 $\epsilon=10^{-5}$ 时只贡献 $1.7\times10^{-7}$。大的系数延缓了对极限的趋近，却没有改变极限。自动微分完全回避了这个问题：它从不选取 $\epsilon$，而直接套用求导规则（:numref:`sec_mdl-matrix-calculus-autodiff`）。

### 导数与线性近似

函数 $f$ 在 $x$ 处的**导数**是割线斜率的极限，

$$
f'(x) = \frac{df}{dx}(x) = \lim_{\epsilon \rightarrow 0}\frac{f(x+\epsilon) - f(x)}{\epsilon},
$$
:eqlabel:`eq_mdl-der_def`

只要该极限存在，此时我们说 $f$ 在 $x$ 处*可微*。对上面的三次函数，$f'(4)=8$。我们写 $f'$ 或 $\frac{df}{dx}$，对 bulky 表达式则写 $\frac{d}{dx}[\ldots]$。极限也可能不存在，如 $|x|$ 在 $0$ 处；我们将在 :numref:`sec_mdl-tangent-fails` 中回到这类拐点。

重排这个定义很有启发。令 $r(\epsilon)=f(x+\epsilon)-f(x)-\epsilon f'(x)$ 表示直线预测的误差；极限 :eqref:`eq_mdl-der_def` 表示 $r(\epsilon)/\epsilon\to0$。写 $o(\epsilon)$ 为任意满足 $r(\epsilon)/\epsilon\to0$（当 $\epsilon\to0$ 时）的量 $r(\epsilon)$，我们得到**线性近似**

$$
f(x+\epsilon) = f(x) + \epsilon f'(x) + o(\epsilon).
$$
:eqlabel:`eq_mdl-small_change`

换句话说，小步 $\epsilon$ 使输出变化 $\epsilon f'(x)$，误差消失得比 $\epsilon$ 更快。逆命题也成立：若对某常数 $a$ 有 $f(x+\epsilon)=f(x)+a\epsilon+o(\epsilon)$，则除以 $\epsilon$ 并令 $\epsilon\to0$ 可证 $f$ 在 $x$ 处可微且 $f'(x)=a$。展开 :eqref:`eq_mdl-small_change` 和极限 :eqref:`eq_mdl-der_def` 承载相同的信息，我们对求和规则与链式法则的证明将依赖这种等价性。

将 $f(x)+\epsilon f'(x)$ 视作 $x+\epsilon$ 的函数并作图，它是图在 $x$ 处的*切线*，即旋转割线的极限。这就是预测 $w=0.1$ 处 logistic loss 的那条线，而 $0.00125$ 的差额正是其 $o(\epsilon)$ 余项。仅凭 $o(\epsilon)$ 承诺很少：一个 $o(\epsilon)$ 阶的误差可能只比 $\epsilon$ 略快地收敛。但在此例中，差额按 $\epsilon^2$ 收敛，正如我们将在 :numref:`subsec_mdl-taylor-series` 中看到，二次误差衰减是所有二次可微函数的常态。

## 求导法则
:label:`sec_mdl-derivative_table`

实践中，没人通过取极限来求导数。相反，如 :numref:`sec_calculus` 中所述，我们将初等导数的简表与求和、乘积、复合的规则结合起来。这里我们直接从线性近似证明每条规则。表中项，我们推导指数、对数和幂法则；正弦与余弦项，以及存在一个使指数在 $0$ 处斜率为 $1$ 的底的事实，取自初等微积分课程。

### 常用导数表

以下公式在右侧定义处成立：幂法则对任意实 $n$ 成立（当 $x>0$ 时；整数 $n$ 则对定义 $x^n$ 的处成立），对数对 $x>0$ 成立。

* **常数的导数。** $\frac{d}{dx}c = 0$。
* **一次函数的导数。** $\frac{d}{dx}(ax) = a$。
* **幂法则。** $\frac{d}{dx}x^n = nx^{n-1}$。
* **指数的导数。** $\frac{d}{dx}e^x = e^x$。
* **对数的导数。** $\frac{d}{dx}\log(x) = \frac{1}{x}$。
* **正弦的导数。** $\frac{d}{dx}\sin(x) = \cos(x)$。
* **余弦的导数。** $\frac{d}{dx}\cos(x) = -\sin(x)$。

指数项源于一个一行观察，同时也揭示了底 $e$ 的特殊之处。对任意 $a>0$，$a^x$ 的差商因式分解为

$$
\frac{a^{x+\epsilon}-a^x}{\epsilon} = a^x\,\frac{a^\epsilon-1}{\epsilon},
$$

其中第二因子正是在 $0$ 处的差商。因此，若 $a^x$ 在 $0$ 处可微且斜率为 $c_a$，则对每个 $x$ 都有 $\frac{d}{dx}a^x=c_a\,a^x$：指数的斜率始终与它的高度成正比，每个底对应一个比例常数。数值上，在 $\epsilon=10^{-6}$ 时，底 $2$ 下 $(2^\epsilon-1)/\epsilon=0.69315$，底 $10$ 下 $(10^\epsilon-1)/\epsilon=2.30259$。数 $e$ 被定义为使常数为 $1$ 的唯一底，这直接给出 $\frac{d}{dx}e^x=e^x$。一旦有了对数的导数，链式法则将把 $c_a$ 推导到每个其他底。

### 组合求导法则

损失函数在上表之上构建求和、乘积、商和复合。设 $g$ 和 $h$ 在 $x$ 处可微（链式法则假设 $h$ 在 $x$ 处可微，$g$ 在 $h(x)$ 处可微）。则：

* **求和规则。** $\frac{d}{dx}\bigl(g(x) + h(x)\bigr) = g'(x) + h'(x)$。
* **乘积规则。** $\frac{d}{dx}\bigl(g(x)\, h(x)\bigr) = g(x)h'(x) + g'(x)h(x)$。
* **商规则。** $\frac{d}{dx}\frac{g(x)}{h(x)} = \frac{g'(x)h(x) - g(x)h'(x)}{h(x)^2}$，其中 $h(x)\neq 0$。
* **链式法则。** $\frac{d}{dx}g(h(x)) = g'(h(x))\, h'(x)$。

求和规则与乘积规则都很常规；只有链式法则需要真正的小心，因为天真的论证要除以 $h(x+\epsilon)-h(x)$，即使 $\epsilon\neq 0$ 它也可能为零。所有证明都依赖一个基本事实：**在 $x$ 处可微的函数在 $x$ 处连续**，因为 $g(x+\epsilon)-g(x)=\epsilon\cdot\frac{g(x+\epsilon)-g(x)}{\epsilon}$ 趋于 $0\cdot g'(x)=0$，当 $\epsilon\to 0$。

**求和规则。** 对 $g$ 和 $h$ 的线性近似相加得到

$$
g(x+\epsilon) + h(x+\epsilon) = g(x) + h(x) + \epsilon\bigl(g'(x) + h'(x)\bigr) + o(\epsilon),
$$

因为两个消失得比 $\epsilon$ 更快的量的和也消失得比 $\epsilon$ 更快。根据线性近似的逆命题，$\epsilon$ 的系数就是导数：一阶变化直接相加。$\blacksquare$

**乘积规则。** 在分子中加减 $g(x+\epsilon)h(x)$，把乘积的差商拆分成两个已知的商：

$$
\frac{g(x+\epsilon)h(x+\epsilon)-g(x)h(x)}{\epsilon}
= g(x+\epsilon)\,\frac{h(x+\epsilon)-h(x)}{\epsilon} + h(x)\,\frac{g(x+\epsilon)-g(x)}{\epsilon}.
$$

当 $\epsilon\to0$ 时，连续性给出 $g(x+\epsilon)\to g(x)$，所以右边收敛到 $g(x)h'(x)+h(x)g'(x)$。$\blacksquare$

**链式法则。** 与其除以 $h(x+\epsilon)-h(x)$，不如将内函数的变化直接代入外函数的线性近似。因为 $g$ 在 $h(x)$ 处可微，误差比 $\rho(t)=\frac{g(h(x)+t)-g(h(x))}{t}-g'(h(x))$（$t\neq0$），按 $\rho(0)=0$ 扩展后，趋于 $0$，当 $t\to0$。对每个 $t$（包括 $t=0$），我们都可以写成

$$
g(h(x)+t) = g(h(x)) + \bigl(g'(h(x)) + \rho(t)\bigr)\,t.
$$

令 $t=h(x+\epsilon)-h(x)=\epsilon h'(x)+o(\epsilon)$。由 $h$ 的连续性，$t\to0$ 当 $\epsilon\to0$，因此 $\rho(t)\to0$ 也成立。代入这个 $t$ 得到

$$
\begin{aligned}
g(h(x+\epsilon)) - g(h(x))
&= \bigl(g'(h(x)) + \rho(t)\bigr)\bigl(\epsilon h'(x) + o(\epsilon)\bigr) \\
&= \epsilon\, g'(h(x))\, h'(x) + o(\epsilon),
\end{aligned}
$$

因为除 $g'(h(x))\,\epsilon h'(x)$ 以外的每一项都包含一个消失得比 $\epsilon$ 更快的因子。应用线性近似的逆命题完成证明。$\blacksquare$

沿复合的比率相乘。逐层应用于神经网络，链式法则产生一串局部斜率的乘积，高效计算该乘积正是反向传播所做的。商规则紧随其后，对 $g\cdot h^{-1}$ 应用乘积规则与链式法则即可得到。

### 反函数

链式法则也对“撤销”另一个函数的函数求导。若函数 $g$ 在点附近满足 $g(f(x))=x$ 对所有 $x$ 成立，则称 $g$ 是 $f$ 的*反函数*。假设这样的 $g$ 存在且在 $f(x)$ 处可微；由反函数定理（:cite:`Rudin.1976`，我们不证明直接使用），只要 $f'$ 在 $x$ 附近连续且非零，两者都成立。对 $g(f(x))=x$ 两边用链式法则求导得到

$$
g'(f(x))\,f'(x) = 1, \qquad\text{所以}\qquad g'(y) = \frac{1}{f'(g(y))} \quad\text{在 } y = f(x) \text{ 处。}
$$

换句话说，反函数的斜率是 $f$ 的斜率的倒数，在匹配点处取值。几何上，$g$ 的图是 $f$ 的图关于对角线的反射，把一条线关于对角线反射，把 rise over run 倒过来。

由于对数撤销 $e^x$，此规则给出 $\log'(y)=1/e^{\log y}=1/y$，即表中的第五项。注意条件 $f'(x)\neq0$ 严格必要。对 $f(x)=x^3$，有 $f'(0)=0$，所以公式在 $y=0$ 处失效；确实，其反函数 $x^{1/3}$ 在 $0$ 处不可微，因为差商 $\epsilon^{1/3}/\epsilon=\epsilon^{-2/3}$ 无界，图在该处有垂直切线。

有了对数，链式法则解决了表中剩余两项。写 $a^x=e^{x\log a}$ 给出 $\frac{d}{dx}a^x=(\log a)\,a^x$，从而识别出常数 $c_a=\log a$；确实，$\log 2=0.69315$ 和 $\log 10=2.30259$ 是我们之前数值测得的常数。同样，对 $x>0$ 写 $x^n=e^{n\log x}$ 得到 $\frac{d}{dx}x^n=e^{n\log x}\cdot\frac{n}{x}=nx^{n-1}$ 对任意实 $n$ 成立。

### Softplus、Sigmoid 与 Logit

现在我们可以将这些规则应用于我们的运行函数 $s(x)=\log(1+e^x)$。用链式法则，外函数 $\log$，内函数 $1+e^x$ 得到

$$
s'(x) = \frac{e^x}{1+e^x} = \frac{1}{1+e^{-x}} = \sigma(x),
$$

所以 softplus 的导数是 *sigmoid* $\sigma$。再对 $\sigma(x)=(1+e^{-x})^{-1}$ 用一次链式法则，外函数 $u^{-1}$，内函数 $1+e^{-x}$ 的斜率为 $-e^{-x}$，得到

$$
\sigma'(x) = \frac{e^{-x}}{(1+e^{-x})^2} = \sigma(x)\bigl(1-\sigma(x)\bigr),
$$

因为 $1-\sigma(x)=e^{-x}/(1+e^{-x})$。由于乘积 $p(1-p)$ 在 $p=\tfrac12$ 处最大，sigmoid 在原点处最陡，此时 $\sigma(0)=\tfrac12$ 且 $\sigma'(0)=\tfrac14$。$\sigma$ 的反函数是 *logit* 函数 $\mathrm{logit}(p)=\log\frac{p}{1-p}$，反函数规则立即给出 $\mathrm{logit}'(p)=1/\sigma'(\mathrm{logit}\,p)=\frac{1}{p(1-p)}$。在 $p=\tfrac12$ 处，这等于 $4=1/\tfrac14$，与 sigmoid 的斜率之倒数一致。

现在我们可以验证开篇 logistic-loss 例子中的两个常数。由于 $\ell(w)=s(-w)$，链式法则给出 $\ell'(w)=-\sigma(-w)$，所以 $\ell'(0)=-\tfrac12$。再求一次导得到 $\ell''(w)=\sigma(-w)\bigl(1-\sigma(-w)\bigr)$，故 $\ell''(0)=\tfrac14$，即原点处的曲率。让我们数值上检查 $\ell(\epsilon)$ 与其线性近似 $\ell(0)-\tfrac12\epsilon$ 之间的差额是否确实按 $\epsilon^2$ 收缩，首项常数为 $\tfrac12\ell''(0)=\tfrac18$。

```{.python .input #mdl-single-variable-calculus-the-softplus-the-sigmoid-and-the-logit-1}
# The logistic loss l(w) = log(1 + e^{-w}) near w = 0, where l'(0) = -1/2
def ell(w):
    return np.log(1 + np.exp(-w))

for eps in [0.1, 0.01, 0.001]:
    line = ell(0) - 0.5 * eps          # the linear approximation
    gap = ell(eps) - line
    print(f'eps = {eps:<5}: l = {ell(eps):.6f}, line = {line:.6f}, '
          f'gap = {gap:.2e}, gap / eps^2 = {gap / eps**2:.4f}')
```

果然，差额每当我们将 $\epsilon$ 缩小十倍时就下降一百倍，且 $\text{gap}/\epsilon^2$ 趋于 $0.125=\tfrac12\ell''(0)$。线性近似的误差确实是二阶的，首项常数由曲率决定。还要注意，第一行打印的是 $0.1249$ 而非 $0.1250$：差额不完全是 $\epsilon^2/8$，而 :numref:`subsec_mdl-taylor-series` 将识别导致这一细微差别的更高阶项。

至此，每次计算都发生在单点的无穷小邻域内。询问斜率告诉我们关于函数在整个区间上的行为，这是另一类问题。

## 平均值定理
:label:`sec_mdl-mvt`

在优化中，我们常常凭两种直觉行事：正斜率意味着函数在上升，斜率为零的点是极小值的候选。梯度下降依赖两者。然而，每个说法都从个别点的导数推断 $f$ 在区间上的行为，两者都不是导数定义内置的。我们先证明第二个说法，因为它更简单。

**Lemma (Fermat).** *若 $f$ 在区间内一点 $\xi$ 处取得局部最大值或局部最小值，且在 $\xi$ 处可微，则 $f'(\xi)=0$。*

**Proof.** 在局部最大值处，对所有足够小的正负 $\epsilon$，都有 $f(\xi + \epsilon) - f(\xi) \le 0$。差商因此对 $\epsilon > 0$ 时 $\le 0$，对 $\epsilon < 0$ 时 $\ge 0$。因为 $f$ 在 $\xi$ 处可微，两侧单边极限都必须等于 $f'(\xi)$，唯一既 $\le 0$ 又 $\ge 0$ 的数是零。局部最小值由同样论证且不等式反向得出。$\blacksquare$

第一种直觉需要更深的工具：平均值定理。本节余下部分的每个误差界，都是通过将该定理应用于精心选择的辅助函数得到的。几何上（:numref:`fig_mdl-mvt`），它指出连接图上 $[a,b]$ 端点的弦与某内点的切线平行。

![从 $a$ 到 $b$ 的区间上，端点割线弦的斜率等于平均变化率；平均值定理保证某内点 $\xi$ 的切线坡与之相同，平行于弦。](../img/mdl-cal-mvt.svg)
:label:`fig_mdl-mvt`

以简单例子 $f(x)=x^2$ 在 $[0,2]$ 上为例，弦的斜率为 $(4-0)/2=2$，切线斜率 $f'(\xi)=2\xi$ 在中点 $\xi=1$ 处匹配。请注意，定理确实要求在每个内点处可微。绝对值 $|x|$ 在 $[-1,1]$ 上满足 $f(-1)=f(1)$，所以其弦是水平的，但无内点斜率为 $0$：斜率在左侧为 $-1$，右侧为 $+1$，在 $0$ 处未定义。

**Proposition (Mean Value Theorem).** *若 $f$ 在 $[a,b]$ 上连续且在 $(a,b)$ 上可微，则存在一点 $\xi \in (a,b)$ 使得*

$$
f'(\xi) = \frac{f(b) - f(a)}{b - a}.
$$
:eqlabel:`eq_mdl-mvt`

**Proof.** 先考虑平坦情况 $f(a) = f(b)$，称为罗尔定理。我们调用实分析的一个基础结果，**极值定理**：闭区间上的连续函数同时取得最大值和最小值 :cite:`Rudin.1976`。若两个极值都出现在端点，则 $f$ 是常数且内部处处 $f' \equiv 0$。否则，至少有一个极值出现在内点 $\xi$，其中 $f'(\xi)=0$ 由费马引理得到。

对一般情况，我们减去弦以将端点拉平。定义倾斜函数 $\tilde f(x) = f(x) - \frac{f(b)-f(a)}{b-a}(x - a)$。因为 $\tilde f(a) = \tilde f(b) = f(a)$，罗尔定理提供一个内点 $\xi$ 使 $\tilde f'(\xi) = 0$，这直接重排为 :eqref:`eq_mdl-mvt`。$\blacksquare$

换句话说，区间上的平均变化率总是在内部某点作为瞬时变化率实现。两个后果将在本章反复出现：

1. *若 $f'>0$ 在区间上，则 $f$ 在该区间严格单调递增。* 对区间内任意 $x_1<x_2$，:eqref:`eq_mdl-mvt` 给出 $f(x_2)-f(x_1)=f'(\xi)(x_2-x_1)>0$ 对某个它们之间的 $\xi$。同理，$f'<0$ 意味着 $f$ 严格单调递减，$f'=0$ 意味着 $f$ 是常数。
2. *若 $f'<0$ 在 $(x_0-\delta,x_0)$ 上且 $f'>0$ 在 $(x_0,x_0+\delta)$ 上，对某个 $\delta>0$，且 $f$ 在 $x_0$ 处连续，则 $x_0$ 是严格局部极小。* 在两侧分别应用第一个后果表明 $f$ 从左侧落入 $x_0$ 并从右侧上升。

回到我们的运行函数，$s'=\sigma>0$ 处处成立，所以 softplus 在整个 $\mathbb R$ 上严格递增。

## 一元梯度下降

### 梯度下降步

线性近似预测 $f$ 对任意小步 $\epsilon$ 的响应：$f(x+\epsilon)\approx f(x)+\epsilon f'(x)$。要减小 $f$，应选择与斜率方向相反的 $\epsilon$。令 $\epsilon=-\eta f'(x)$，其中正的*步长* $\eta>0$，线性模型预测的变化为

$$
f\bigl(x-\eta f'(x)\bigr) - f(x) \approx -\eta\, f'(x)^2,
$$

当 $f'(x)\neq0$ 时，这严格为负。无论斜率正负，沿其反方向走步都会以与斜率平方成正比的量降低线性模型（:numref:`fig_mdl-gd-step`）。

![一维碗上的一次梯度下降步。在 $x$ 处切线斜率为 $f'(x)$；步长 $-\eta f'(x)$ 沿反斜率方向移动并落到 $x - \eta f'(x)$，处于曲线更低处，下降量以首阶近似等于 $\eta f'(x)^2$。](../img/mdl-cal-gd-step.svg)
:label:`fig_mdl-gd-step`

迭代此更新得到一维**梯度下降**：

$$
x_{t+1} = x_t - \eta\, f'(x_t).
$$
:eqlabel:`eq_mdl-gd-loop`

每步沿局部斜率反方向移动，迭代在*驻点*处停歇，即 $f'(x_t)=0$。在神经网络中，每个权重更新的坐标 $w_i\leftarrow w_i-\eta\,\partial\ell/\partial w_i$ 都采用此形式，所有坐标同时更新。在我们的 logistic loss 上，从 $w=0$ 开始，斜率为 $\ell'(0)=-\tfrac12$，所以步长 $\eta$ 使权重移动 $\epsilon=\eta/2$，并预测损失下降 $\eta/4$。

注意线性模型一个明显的局限：其预测变化 $-\eta f'(x)^2$ 对每个 $\eta > 0$ 都是负的，无论 $\eta$ 有多大。实际上，步长过大可能越过极小值并落到比起点更高的地方。切线无法警告我们这种危险，因为它对曲线的弯曲一无所知。最简单的碗 $f(x)=x^2$ 已揭示了线性预测失效之处。

### 二次情况

对 $f(x)=x^2$，斜率为 $f'(x)=2x$，梯度下降更新简化为

$$
x_{t+1} = x_t - \eta\,(2x_t) = (1 - 2\eta)\, x_t.
$$

每步将当前迭代乘以相同的因子 $1-2\eta$，给出闭式 $x_t=(1-2\eta)^t x_0$。因此，迭代当且仅当 $|1 - 2\eta| < 1$ 时收敛到极小值 $x = 0$，即 $0 < \eta < 1$。在此收敛范围内，小 $\eta$ 单调地向 $0$ 爬行，$\eta = \tfrac12$ 一步到达极小值，$\tfrac12 < \eta < 1$ 越过并向内震荡。正好在边界 $\eta = 1$ 时，迭代在 $+x_0$ 和 $-x_0$ 之间永远反弹，而对 $\eta > 1$ 则发散。

让我们从 $x_0=1$ 开始，跨五个步长（各取一个区间）各运行十步，以并排观察这些轨迹。

```{.python .input #single-variable-calculus-gradient-descent}
# Gradient descent on f(x) = x^2 from x0 = 1, for several step sizes
def gd(eta, steps=10, x0=1.0):
    xs = [x0]
    for _ in range(steps):
        xs.append(xs[-1] - eta * (2 * xs[-1]))  # x <- x - eta * f'(x)
    return xs

etas = [0.05, 0.5, 0.9, 1.0, 1.1]
trajectories = [gd(eta) for eta in etas]
for eta, xs in zip(etas, trajectories):
    print(f'eta = {eta:.2f} -> x_10 = {xs[-1]:+.5f}')
d2l.plot(list(range(11)), trajectories, 'step t', 'x_t', ylim=[-2.5, 2.5],
         legend=[f'eta = {eta}' for eta in etas],
         fmts=('-', 'm--', 'g-.', 'r:', 'c-'))
```

打印值与闭式幂 $(1-2\eta)^{10}$ 匹配：谨慎的步 $\eta=0.05$ 仅爬行到 $0.349$，$\eta=0.9$ 已向外 zig-zag 到 $0.107$，$\eta=1$ 回到 $1$，$\eta=1.1$ 已发散到 $6.19$。注意稳定性阈值 $\eta=1$ 等于 $2/f''$，因为 $f''\equiv2$ 对 $x^2$。正如我们将在 :numref:`subsec_mdl-descent-lemma` 中看到，这并非巧合：对曲率的任何上界 $L$ 都给出了每个光滑函数的安全步长阈值 $2/L$。

## 曲率与泰勒级数

我们能多大程度信赖线性近似，安全的步长有多大？两个问题都取决于斜率本身变化的速度。

### 二阶导数

由于 $f'$ 本身是 $x$ 的函数，我们可以对它再求导。结果是*二阶导数*，$f''=\frac{d^2f}{dx^2}=\frac{d}{dx}\bigl(\frac{df}{dx}\bigr)$，它测量斜率的变化率。重复此过程 $n$ 次得到 $n$ 阶导数，

$$
f^{(n)}(x) = \frac{d^{n}f}{dx^{n}} = \left(\frac{d}{dx}\right)^{n} f.
$$

几何上，$f''>0$ 意味着斜率在增加，所以图向上弯曲如碗；$f''<0$ 意味着斜率在减小，所以图向下弯曲如穹顶。在驻点处，这个符号将局部极小与局部极大区分开。

**Proposition (二阶导数检验法).** *令 $f'(x_0)=0$ 且假设 $f''(x_0)$ 存在。若 $f''(x_0)>0$，则 $x_0$ 是严格局部极小；若 $f''(x_0)<0$，则为严格局部极大。*

**Proof.** 因为 $f'(x_0)=0$，$f''(x_0)$ 的定义简化为 $f''(x_0)=\lim_{\epsilon\to0}f'(x_0+\epsilon)/\epsilon$。若此极限为正，则对所有足够小的 $\epsilon\neq0$，商 $f'(x_0+\epsilon)/\epsilon$ 必为正。因此 $f'(x_0+\epsilon)$ 与 $\epsilon$ 同号：$x_0$ 左侧负、右侧正。由平均值定理的第二个后果，$x_0$ 是严格局部极小。$f''(x_0)<0$ 的情况完全同理，所有符号反转。$\blacksquare$

请注意证明中的真正工作：将 $f'$ 的局部符号模式转化为区间上的极小，需要平均值定理。还要注意，该检验仅认证 $x_0$ 的一个邻域，而非整个定义域。当我们进入多变量时，二阶导数矩阵（Hessian）的特征值符号将发挥相同的作用。

![二阶导数检验法。行：$f''(0)>0$（碗，极小）、$f''(0)<0$（穹顶，极大）和 $f''(0)=0$，其中 $x^3$、$x^4$ 和 $-x^4$ 共享 $f'(0)=f''(0)=0$，但在 $0$ 处分别为拐点、极小和极大。列：$f''$、$f'$、$f$。](../img/mdl-cal-second-derivative-1d.svg)
:label:`fig_mdl-second-derivative-test`

当 $f''(x_0)=0$ 在驻点处时，检验法无结果（:numref:`fig_mdl-second-derivative-test`，底行）：$x^3$、$x^4$ 和 $-x^4$ 都满足 $f'(0)=f''(0)=0$，但 $0$ 对第一个是拐点，对第二个是极小，对第三个是极大；更高阶导数决定这些平坦驻点。

### 泰勒多项式
:label:`subsec_mdl-taylor-series`

切线在基点 $x_0$ 处匹配 $f$ 的值与斜率。要捕捉弯曲，我们可以拟合抛物线。一般二次 $q(x)=ax^2+bx+c$ 有导数

$$
q'(x) = 2ax + b, \qquad q''(x) = 2a,
$$

所以其曲率是常数 $2a$。匹配 $f$ 在 $x_0$ 处的曲率固定了 $a=f''(x_0)/2$，匹配值与斜率固定了 $b$ 和 $c$。对 $f(x) = \sin(x)$，其中 $\sin'=\cos$ 且 $\sin''=-\sin$，在 $x_0$ 处最佳抛物线为

$$
q(x) = \sin(x_0) + \cos(x_0)\,(x - x_0) - \tfrac{1}{2}\sin(x_0)\,(x-x_0)^2.
$$

由于这条抛物线跟随正弦曲线的弯曲，它在比切线宽得多的区间内保持准确（:numref:`fig_mdl-best-parabola`，在 $x_0$ 处 $\sin x_0\neq0$ 画出，因此抛物线具有非零曲率）。

![正弦曲线及其在 $x_0$ 处的两个局部模型：切线匹配值与斜率，而最佳抛物线也匹配曲率并在更宽的区间内保持准确。](../img/mdl-cal-best-parabola.svg)
:label:`fig_mdl-best-parabola`

对我们的运行函数在 $x_0=0$ 处，$s(0)=\log2$、$s'(0)=\tfrac12$ 和 $s''(0)=\tfrac14$ 产生最佳抛物线 $\log2+\tfrac{x}{2}+\tfrac{x^2}{8}$。其二次系数 $\tfrac18$ 正是 $\text{gap}/\epsilon^2$ 趋于的精确常数，对应于 logistic loss $\ell(w)=s(-w)$。

同样的思想扩展到任意度 $n$。$f$ 在 $x_0$ 处的度-$n$ **泰勒多项式**是

$$
P_n(x) = \sum_{i = 0}^{n} \frac{f^{(i)}(x_0)}{i!}(x-x_0)^{i},
$$

这是度至多 $n$ 的唯一多项式，其值与前 $n$ 阶导数与 $f$ 在 $x_0$ 处一致。阶乘出现是因为对 $(x-x_0)^i$ 在 $x_0$ 处恰好求导 $i$ 次产生 $i!$，而其他每一项都消失。在此记号下，$P_1$ 是切线，$P_2$ 是最佳抛物线。对 $e^x$ 在 $x_0=0$ 处，每一阶导数都等于 $1$，我们得到 $P_n(x)=\sum_{i=0}^n x^i/i!$，每一新项都使多项式离原点更远处贴合指数曲线。为了知道我们能多大程度信赖 $P_n$，以及其误差超出该范围增长的速度，我们需要一个明确的余项公式。

### 拉格朗日余项

平均值定理给出 $P_n$ 误差的精确公式，用单个未知内点表示。这是本节的中心：下降引理和牛顿的二次收敛率都从其 $n=1$ 情况得出。

**Proposition (拉格朗日余项).** *若 $f$ 在含 $x_0$ 与 $x$ 的开区间上 $(n+1)$ 次可微，且 $x\neq x_0$，则*

$$
f(x) = P_n(x) + R_n(x), \qquad R_n(x) = \frac{f^{(n+1)}(\xi)}{(n+1)!}\,(x - x_0)^{n+1},
$$
:eqlabel:`eq_mdl-lagrange`

*其中 $\xi$ 严格介于 $x_0$ 与 $x$ 之间。注意 $n=0$ 的情况恢复平均值定理，$f(x) = f(x_0) + f'(\xi)(x - x_0)$。*

**Proof.** 唯一巧妙的步骤是选择合适的辅助函数；其余都是直接求导。固定 $x$，将基点 $t$ 视为变量：对介于 $x_0$ 与 $x$ 之间的 $t$，定义

$$
G(t) = f(x) - \sum_{k=0}^{n} \frac{f^{(k)}(t)}{k!}\,(x-t)^k - M\,\frac{(x-t)^{n+1}}{(n+1)!},
$$

这是在 $x$ 处以 $t$ 为中心的泰勒多项式的误差，减去一个形式如我们期望的误差的项。选定常数 $M$ 使 $G(x_0)=0$。证明现在分三步完成。

第一，$G$ 在两端点都消失。我们选定的 $M$ 确保 $G(x_0)=0$，而 $G(x)=0$ 因为每个 $(x-t)$ 的正幂在 $t=x$ 处消失，$k=0$ 项留下 $f(x)-f(x)=0$。罗尔定理因此保证一个严格介于 $x_0$ 与 $x$ 之间的点 $\xi$，其中 $G'(\xi)=0$。

第二，对 $t$ 对 $G(t)$ 求导。按乘积法则，每个 $k\geq1$ 的项贡献

$$
-\frac{f^{(k+1)}(t)}{k!}(x-t)^k + \frac{f^{(k)}(t)}{(k-1)!}(x-t)^{k-1}
$$

到 $G'(t)$，而 $k=0$ 项贡献 $-f'(t)$。相邻项成对抵消（求和望远镜状），只留下最高阶导数与 $M$ 项的导数：

$$
G'(t) = -\frac{f^{(n+1)}(t)}{n!}\,(x-t)^n + M\,\frac{(x-t)^n}{n!}.
$$

第三，在 $t=\xi$ 处求值。因为 $\xi$ 严格介于 $x_0$ 与 $x$ 之间，所以 $(x-\xi)^n\neq0$，因此 $G'(\xi)=0$ 强制 $M=f^{(n+1)}(\xi)$。将其代入 $G(x_0)=0$ 得出 :eqref:`eq_mdl-lagrange`。$\blacksquare$

余项看起来就像泰勒多项式的下一项，只不过 $(n+1)$ 阶导数是在未知内点 $\xi$ 处而非 $x_0$ 处求值。只要 $f^{(n+1)}$ 在 $x_0$ 附近有界，误差就按 $|x-x_0|^{n+1}$ 缩放：每多匹配一阶导数，精度阶数就提高一。

让我们用运行函数验证这一点。对 softplus，$s'''=\sigma(1-\sigma)(1-2\sigma)$ 在 $0$ 处消失且 $s''''(0)=-\tfrac18$，给出四次多项式

$$
P_4(x) = \log 2 + \frac{x}{2} + \frac{x^2}{8} - \frac{x^4}{192}.
$$

在 $x=0.5$ 处，其值为 $0.974072$，而真实值 $s(0.5)=0.974077$，误差仅 $5\times10^{-6}$。事实上，误差比 $x^5$ 估计所暗示的更小，因为 $s(x)-\tfrac{x}{2}=\log\bigl(2\cosh\tfrac{x}{2}\bigr)$ 是偶函数，所以所有更高阶奇数项消失，下一个非零项是六阶。那个四次项也解释了为什么我们之前的脚本在 $\epsilon=0.1$ 时打印了 $0.1249$ 而非 $0.1250$：我们看到的是 $\tfrac18-\tfrac{\epsilon^2}{192}=0.12495$。

我们可以直接在代码中检查 $h^{n+1}$ 缩放。若 $P_n$ 在窗口 $|x|\le h$ 上的最坏情况误差按 $h^{n+1}$ 表现，则将 $h$ 减半应将最大误差除以 $2^{n+1}$：切线除以 $4$，抛物线除以 $8$，立方除以 $16$。让我们在 $e^x$ 上 $x_0=0$ 处验证此预测。

```{.python .input #single-variable-calculus-taylor-error-rate}
# Max error of P_n for e^x on |x| <= h. Lagrange predicts error ~ h^(n+1),
# so halving h should divide it by 2^(n+1)
def taylor_error(n, h, m=1000):
    x = h * np.arange(-m, m + 1) / m
    P = sum(x**k / math.factorial(k) for k in range(n + 1))
    return np.max(np.abs(np.exp(x) - P))

hs = [0.4, 0.2, 0.1, 0.05]
errs = [[taylor_error(n, h) for h in hs] for n in (1, 2, 3)]
for n, e in zip((1, 2, 3), errs):
    ratios = ' '.join(f'{a / b:.1f}' for a, b in zip(e, e[1:]))
    print(f'n = {n}: ratios between successive windows {ratios}, '
          f'predicted {2**(n + 1)}')
d2l.plot(hs, errs, 'window h', 'max error', xscale='log', yscale='log',
         legend=['n = 1', 'n = 2', 'n = 3'])
```

测得的比率确实接近 $4$、$8$ 和 $16$，在对数-对数图上，三条误差曲线呈直线，斜率为 $2$、$3$ 和 $4$，匹配 $n+1$。比率在较宽窗口上略超过理论值，因为余项中的因子 $e^{\xi}$ 在那里更大。

拉格朗日余项也回答了无穷泰勒级数何时复现函数本身。对 $e^x$，每阶导数都等于 $e^x$，所以 :eqref:`eq_mdl-lagrange` 在 $x_0=0$ 处给出

$$
\bigl|e^x - P_n(x)\bigr| = \frac{e^{\xi}\,|x|^{n+1}}{(n+1)!} \le \frac{e^{|x|}\,|x|^{n+1}}{(n+1)!}.
$$

对任意固定 $x$，当 $n\to\infty$ 时右侧消失，因为阶乘最终会超过幂次。因此

$$
e^{x} = \sum_{n = 0}^\infty \frac{x^{n}}{n!} = 1 + x + \frac{x^2}{2} + \frac{x^3}{6} + \cdots
$$

在整个 $\mathbb R$ 上成立。要小心：拥有无限多阶导数并不保证函数等于其泰勒级数。对 $f(x) = e^{-1/x^2}$（按 $f(0) = 0$ 扩展），每阶导数在 $0$ 处都消失，所以其在原点的泰勒级数恒为零且仅在 $x=0$ 处与 $f$ 一致（:numref:`fig_mdl-smooth-not-analytic`）。幸运的是，我们后来不依赖无穷级数：我们专用有限泰勒多项式 $P_n$，其误差由 :eqref:`eq_mdl-lagrange` 直接界定。

![光滑函数 $f(x) = e^{-1/x^2}$ 在原点处每阶导数都等于零，所以其在原点处的泰勒级数恒为零。级数处处收敛却仅在 $x=0$ 处与 $f$ 一致：光滑并不意味着解析。](../img/mdl-cal-smooth-not-analytic.svg)
:label:`fig_mdl-smooth-not-analytic`

### 下降引理
:label:`subsec_mdl-descent-lemma`

对曲率的上界能否保证梯度下降降低任何光滑函数，如同它对 $x^2$ 所做的那样？$n=1$ 时的拉格朗日余项给出肯定答案。本节中，这是优化理论最常用的结果。

**Proposition (下降引理).** *令 $f$ 在开区间 $I$ 上二次可微，该区间含 $x$ 与 $x-\eta f'(x)$，且在 $I$ 上 $|f''|\le L$。则*

$$
f\bigl(x - \eta\, f'(x)\bigr) \;\le\; f(x) - \eta\Bigl(1 - \frac{L\eta}{2}\Bigr)f'(x)^2.
$$
:eqlabel:`eq_mdl-descent`

*特别是，当 $0 < \eta < 2/L$ 且 $f'(x) \neq 0$ 时，$f$ 严格下降，保证下降量在 $\eta = 1/L$ 处最大，等于 $f'(x)^2/(2L)$。*

**Proof.** 对任意步长 $u$，$n=1$ 时的拉格朗日余项给出 $f(x+u)=f(x)+f'(x)u+\tfrac12f''(\xi)u^2\le f(x)+f'(x)u+\tfrac L2u^2$。令 $u=-\eta f'(x)$ 将右边转为 $f(x)-\eta(1-L\eta/2)f'(x)^2$。因子 $1-L\eta/2$ 在 $\eta<2/L$ 为正，二次式 $\eta(1-L\eta/2)$ 在 $\eta=1/L$ 处取最大。$\blacksquare$

几何上，该引理用最坏曲率界 $L$ 替代了未知的局部曲率 $f''(\xi)$。所得二次式 $f(x)+f'(x)u+\tfrac L2u^2$ 作为上界抛物线，在 $x$ 处与 $f$ 相切并在整个 $I$ 内保持在其上方。步长 $\eta=1/L$ 仅是跳到该天花板抛物线的精确极小值（:numref:`fig_mdl-descent-lemma`）。这个界是光滑优化的工作马 :cite:`Nesterov.2018`。事实上，它甚至不要求二阶导数：只要 $f'$ 是 *$L$-Lipschitz*，即任意两点斜率差至多为 $L$ 倍距离，即 $|f'(u)-f'(v)|\le L|u-v|$，则成立。即 :numref:`sec_mdl-gradient-based-optimization` 中多变量优化使用的形式，而练习 :exref:`ex_mdl-single-variable-calculus-logistic-smoothness` 在一元中证明它。

![对 $|f''|\le L$，$f(x) + f'(x)u + \frac{L}{2}u^2$ 是关于步长 $u$ 的二次上界，在基点处等于 $f$。$\eta=1/L$ 的梯度步最小化该界并保证至少下降 $\frac{1}{2L}f'(x)^2$。此处 $f(x) = \sin(2x)$，$L = 4$，实际下降超过最坏情况保证。](../img/mdl-cal-descent-lemma.svg)
:label:`fig_mdl-descent-lemma`

让我们在两个熟悉函数上验证引理。对 $x^2$，有 $L=2$，因此 $2/L=1$ 恢复了由闭式得到的精确稳定性阈值。对 logistic loss，$\ell''(w)=\sigma(-w)\bigl(1-\sigma(-w)\bigr)\le\tfrac14$，在 $w=0$ 处取等号，所以 $L=\tfrac14$，且每个 $\eta<8$ 都保证从任何起始权重减少 $\ell$。从 $w=0$ 开始，$\eta=1$ 移动到 $w_1=0.5$：界保证损失至多为 $0.693147-(1-\tfrac18)\cdot\tfrac14=0.4744$，实际值为 $\ell(0.5)=0.4741$。此处界几乎紧，因为曲率在该短步上接近其最大值 $L$。较大步长 $\eta=4=1/L$，界承诺 $0.1931$ 而实际损失下降到 $\ell(2)=0.1269$：远离原点，曲率变平，曲线下降程度超过了最坏情况天花板的预测。

### 牛顿法
:label:`subsec_mdl-newton`

下降引理使用全局最坏情况曲率 $L$ 构建其二次模型。如果我们改用当前迭代处的实际局部曲率 $f''(x_t)$，我们得到一步就最小化任何二次函数的步长。在 $x_t$ 处的局部模型是二阶泰勒多项式 $P_2$，

$$
q(x) = f(x_t) + f'(x_t)\,(x - x_t) + \tfrac{1}{2}f''(x_t)\,(x - x_t)^2.
$$

只要 $f''(x_t)>0$，该抛物线向上开口且具有唯一极小值。令 $q'(x) = f'(x_t) + f''(x_t)(x - x_t) = 0$ 并求 $x$ 得出**牛顿法**的更新：

$$
x_{t+1} = x_t - \frac{f'(x_t)}{f''(x_t)}.
$$
:eqlabel:`eq_mdl-newton`

这是带自适应局部步长 $1/f''(x_t)$ 的梯度步，在任何向上开口的抛物线上它一步落到精确极小值。:numref:`fig_mdl-newton-step` 在 $f(x)=x^4/4-x$ 上说明了一步，其极小值为 $x^\star=1$。在 $x_t=2$ 处，有 $f(2)=2$、$f'(2)=7$ 和 $f''(2)=12$，所以抛物线的极小值位于 $x_{t+1}=2-7/12=1.4167$。

![$f(x)=x^4/4-x$ 上从 $x_t=2$ 的一次牛顿步。抛物线 $q$ 在 $x_t$ 处匹配 $f$ 的值、斜率与曲率；其极小值是下一次迭代 $x_{t+1}=x_t-f'(x_t)/f''(x_t)=2-7/12$，更接近极小值 $x^\star=1$。](../img/mdl-cal-newton-step.svg)
:label:`fig_mdl-newton-step`

让我们看看牛顿法从 $x_0=2$ 对 $x^4/4-x$ 收敛有多快，也测试第二个函数 $x\arctan x-\tfrac12\log(1+x^2)$ 的情况，从 $x_0=1.4$ 和 $x_0=1.3$ 开始。我们将在检查数字后立即分析第二个例子。

```{.python .input #mdl-single-variable-calculus-newton-s-method}
# Newton on f(x) = x^4/4 - x: solve f'(x) = x^3 - 1 = 0, root x* = 1
x = 2.0
for t in range(6):
    print(f't = {t}: x = {x:.12f}, error = {abs(x - 1):.1e}')
    x = x - (x**3 - 1) / (3 * x**2)  # x - f'(x) / f''(x)

# Newton on the convex f(x) = x arctan(x) - log(1 + x^2)/2,
# with f' = arctan(x) and f'' = 1/(1 + x^2)
for x0 in [1.4, 1.3]:
    x, xs = x0, []
    for t in range(6):
        x = x - math.atan(x) * (1 + x**2)
        xs.append(x)
    print(f'from x0 = {x0}:', ', '.join(f'{v:.2f}' for v in xs))
```

对 $x^4/4-x$，误差陡降通过 $1.0$、$0.42$、$0.11$、$1.1\times10^{-2}$、$1.1\times10^{-4}$ 和 $1.2\times10^{-8}$：一旦靠近极小值，每一步都将前一次误差平方，大约将正确位数加倍。相比之下，梯度下降对 $x^2$ 每步将误差乘以常因 $|1-2\eta|$，每次迭代仅增固定数量的位数。

拉格朗日余项解释了误差为何平方。令 $x^\star$ 为驻点，$e_t=x_t-x^\star$ 表示步 $t$ 处的误差。对 $f'$ 以基点 $x_t$ 应用 :eqref:`eq_mdl-lagrange` 并求值于 $x^\star$，得到 $0=f'(x_t)-f''(x_t)\,e_t+\tfrac12f'''(\xi_t)\,e_t^2$。除以 $f''(x_t)\neq0$ 并代入牛顿更新 :eqref:`eq_mdl-newton` 得到

$$
e_{t+1} = \frac{f'''(\xi_t)}{2f''(x_t)}\,e_t^2
$$
:eqlabel:`eq_mdl-newton-error`

对某个介于 $x_t$ 与 $x^\star$ 之间的 $\xi_t$，前提是 $f$ 三次可微。对 $x^4/4-x$，前项收敛到 $f'''(1)/(2f''(1))=6/(2\cdot3)=1$，打印的误差确实给出 $e_{t+1}/e_t^2\approx0.42$、$0.64$、$0.87$ 和 $0.99$。多变量一般定理，给出从足够接近且曲率为正的极小值处的任意起点的二次收敛，将出现在 :numref:`sec_mdl-curvature-methods`。

“足够接近”这个限定条件至关重要，即使对严格凸函数也是如此。考虑 $f(x)=x\arctan x-\tfrac12\log(1+x^2)$，其 $f'(x)=\arctan x$ 且 $f''(x)=1/(1+x^2)>0$，所以它是严格凸且具有唯一全局极小值 $0$。从 $x_0=1.4$ 开始，上面的第二个循环打印 $-1.41, 1.45, -1.55, 1.85, -2.89, 8.71$：牛顿法剧烈发散。从稍微更近的 $x_0=1.3$ 开始，它平滑收敛（$-1.16$、$0.86$、$-0.37$、$0.03$、…），收敛与发散之间的阈值位于 $x_0\approx1.39$ 附近。

局部抛物线解释了出了什么问题。远离原点，曲率 $1/(1+x^2)$ 变得很小，所以近似抛物线 $q$ 几乎平坦并将其极小值远远放在 $x^\star$ 之外。标准修正方法是按一个确保 $f$ 确实下降的因子缩减步长，一种称为*阻尼*的技术。我们将在 :numref:`subsec_mdl-why-not-newton` 中开发阻尼牛顿步，并检查在高维中计算它们的代价。

## 不可导点
:label:`sec_mdl-tangent-fails`

每个 ReLU 网络都布满拐点：$\mathrm{ReLU}(x)=\max(0,x)$ 在 $0$ 处无导数。然而反向传播仍然在那里返回一个数值。它选取哪个数，又在什么意义上该数是一个有效的斜率？

### 单边导数

差商 :eqref:`eq_mdl-der_def` 立即暴露了问题。对 $f(x) = |x|$ 在 $x = 0$ 处，

$$
\frac{|0+\epsilon| - |0|}{\epsilon} = \frac{|\epsilon|}{\epsilon} =
\begin{cases} +1 & \epsilon > 0, \\ -1 & \epsilon < 0. \end{cases}
$$

商在 $0$ 的两侧均为常数，但两个常数不一致。从右侧趋近，图以斜率 $+1$ 上升；从左侧趋近，图以斜率 $-1$ 下降。这些极限是**单边导数**，$f'_+(0) = +1$ 和 $f'_-(0) = -1$，普通导数仅在两者匹配时存在。对在 $0$ 处的 ReLU 进行同样的计算，给出平坦左侧的 $f'_-(0) = 0$ 和右侧的 $f'_+(0) = 1$。在这些拐点处不存在切线斜率，但自动微分引擎仍必须返回一个数值。让我们看看自动微分实际返回什么。

```{.python .input #single-variable-calculus-one-sided}
#@tab mxnet
# What autograd returns at the corner, where no derivative exists
for name, fn in [('d|x|/dx', mnp.abs), ("ReLU'", npx.relu)]:
    x = mnp.array(0.0)
    x.attach_grad()
    with autograd.record():
        y = fn(x)
    y.backward()
    print(f"{name} at 0: autograd returns {float(x.grad):.1f}")
```

```{.python .input #single-variable-calculus-one-sided}
#@tab pytorch
# What autograd returns at the corner, where no derivative exists
for name, fn in [('d|x|/dx', torch.abs), ("ReLU'", torch.relu)]:
    x = torch.tensor(0.0, requires_grad=True)
    fn(x).backward()
    print(f"{name} at 0: autograd returns {x.grad.item():.1f}")
```

```{.python .input #single-variable-calculus-one-sided}
#@tab tensorflow
# What autograd returns at the corner, where no derivative exists
for name, fn in [('d|x|/dx', tf.abs), ("ReLU'", tf.nn.relu)]:
    x = tf.Variable(0.0)
    with tf.GradientTape() as t:
        y = fn(x)
    print(f"{name} at 0: autograd returns {t.gradient(y, x).numpy():.1f}")
```

```{.python .input #single-variable-calculus-one-sided}
#@tab jax
# What autograd returns at the corner, where no derivative exists
for name, fn in [('d|x|/dx', jnp.abs), ("ReLU'", jax.nn.relu)]:
    print(f"{name} at 0: autograd returns {jax.grad(fn)(0.0):.1f}")
```

对 $\mathrm{ReLU}'(0)$，autograd 返回 $0$，即左侧斜率。对在 $0$ 处的 $\frac{d}{dx}|x|$，它返回一个按约定选定的固定值。

:begin_tab:`mxnet, pytorch, tensorflow`
这里它返回 $0$，遵循约定 $\operatorname{sign}(0)=0$。
:end_tab:

:begin_tab:`jax`
JAX 返回 $1$，即右侧斜率。
:end_tab:

### 次梯度与最优性

尽管拐点没有单一的切线，但它有一整条支撑线家族，这些线在拐点处接触图却从不高于图。对于*凸*函数（其弦全在图上方或之上 (:numref:`sec_mdl-convexity)`），这些支撑线承担切线的角色。若一数 $g$ 满足

$$
f(y) \ge f(x) + g\,(y - x) \quad \textrm{for all } y,
$$
:eqlabel:`eq_mdl-subgrad`

则称其为凸函数 $f$ 在 $x$ 处的**次梯度**，意味着过 $(x, f(x))$ 斜率为 $g$ 的线处处在 $f$ 的图下方或之上。在 $x$ 处的所有次梯度的集合称为**次微分** $\partial f(x)$ :cite:`Rockafellar.1970`。在 $f$ 可微的任何点，$\partial f(x)$ 只包含单一数 $f'(x)$。在拐点，它扩展为单边导数之间的闭区间，对应于 :numref:`fig_mdl-relu-corner` 中的支撑线扇形：

$$
\partial |x|(0) = [-1, 1], \qquad \partial\, \mathrm{ReLU}(0) = [0, 1].
$$

自动微分返回的每个值都位于相应区间内。

![两个拐点及其次微分：$|x|$ 在原点处（左）和 ReLU（右）处的支撑线扇形，斜率分别遍历 $\partial|x|(0)$ 与 $\partial\,\mathrm{ReLU}(0)$。拐点外存在单一切线，次微分坍缩为普通导数。](../img/mdl-cal-relu-corner.svg)
:label:`fig_mdl-relu-corner`

我们的运行函数直观地展示了这个区间的来源。 sharpened softplus $\mathrm{softplus}_\beta(x)=\tfrac1\beta s(\beta x)$ 当 $\beta\to\infty$ 时收敛到 $\mathrm{ReLU}(x)$，其导数为 $\sigma(\beta x)$ (:numref:`fig_mdl-softplus-relu`)。在 $x=\pm0.1$ 处，当 $\beta=4$ 时斜率为 $0.40$ 和 $0.60$，当 $\beta=16$ 时 sharpen 到 $0.17$ 和 $0.83$。次微分 $[0,1]$ 正是这些平滑近似在 $\beta\to\infty$ 且 $x\to0$ 同时发生时所趋近的斜率集合。

![平滑拐点。左：$\mathrm{softplus}_\beta(x) = \frac1\beta\log(1+e^{\beta x})$ 在 $\beta$ 增长时一致收敛到 $\mathrm{ReLU}(x)$。右：其斜率 $\sigma(\beta x)$ 在宽度为 $O(1/\beta)$ 的窗口内从 $0$ 平滑过渡到 $1$；在原点附近，平滑邻域的斜率填满了区间 $[0,1]$，即 ReLU 在拐点处的次微分。](../img/mdl-cal-softplus-relu.svg)
:label:`fig_mdl-softplus-relu`

次梯度也给出一个清晰的最优性检验。在 :eqref:`eq_mdl-subgrad` 中令 $g=0$ 得到 $f(y)\ge f(x)$ 对所有 $y$ 成立，所以点 $x$ 是凸函数 $f$ 的全局极小值当且仅当

$$
0 \in \partial f(x).
$$
:eqlabel:`eq_mdl-subopt`

等价性的两个方向都直接来自该公式。对 $|x|$，成员关系 $0 \in [-1,1]$ 证明原点是全局极小值，即使在那里不存在导数。相比之下，无凸性时，$f'(x)=0$ 只是必要条件（费马引理）：$x^3$ 满足 $f'(0)=0$ 却根本不存在极小值。

我们将次梯度扩展到多变量（:numref:`sec_mdl-convexity`），但一个警告属于这里：与真梯度步不同，次梯度步不保证下降。就在 $|x|$ 的极小值处，数 $g = \tfrac12$ 是一个有效的次梯度，然而步到 $x=-\eta/2$ 实际上增加了 $|x|$。次梯度方法通过逐步缩小步长而非每步保证进展来收敛 :cite:`Nesterov.2018`。

### 网络中的拐点
:label:`subsec_mdl-nonsmooth-training`

网络中每个拐点都源于一个简单的凸构件，如 $|x|$、ReLU 或铰链损失。在拐点处，autograd 从该构件的次微分中选取一个固定元素（例如，$\mathrm{ReLU}'(0)=0$），并使用链式法则将其通过周围的复合传播。不幸的是，对单个片段的有效次梯度进行机械链式，可能产生根本不是复合函数在该点处的次梯度的数。最简单的反例是以绕圈方式写的恒等函数：

$$
\varphi(x) = \mathrm{ReLU}(x) - \mathrm{ReLU}(-x) = x \quad \textrm{for all } x.
$$

由于 $\varphi(x)=x$ 处处成立，其在 $0$ 处唯一的真斜率是 $1$。然而机械应用链式法则给出 $\varphi'(x) = \mathrm{ReLU}'(x) + \mathrm{ReLU}'(-x)$，在除 $x=0$ 以外处处等于 $1$，而在 $x=0$ 处，按约定 $\mathrm{ReLU}'(0)=0$ 得出 $0 + 0 = 0$。让我们验证自动微分确实如此。

```{.python .input #mdl-single-variable-calculus-why-sgd-shrugs}
#@tab mxnet
# phi(x) = relu(x) - relu(-x) is the identity, so the true slope at 0 is 1
x = mnp.array(0.0)
x.attach_grad()
with autograd.record():
    phi = npx.relu(x) - npx.relu(-x)
phi.backward()
print(f"autograd: phi'(0) = {float(x.grad):.1f}  (true slope: 1.0)")
```

```{.python .input #mdl-single-variable-calculus-why-sgd-shrugs}
#@tab pytorch
# phi(x) = relu(x) - relu(-x) is the identity, so the true slope at 0 is 1
x = torch.tensor(0.0, requires_grad=True)
phi = torch.relu(x) - torch.relu(-x)
phi.backward()
print(f"autograd: phi'(0) = {x.grad.item():.1f}  (true slope: 1.0)")
```

```{.python .input #mdl-single-variable-calculus-why-sgd-shrugs}
#@tab tensorflow
# phi(x) = relu(x) - relu(-x) is the identity, so the true slope at 0 is 1
x = tf.Variable(0.0)
with tf.GradientTape() as t:
    phi = tf.nn.relu(x) - tf.nn.relu(-x)
print(f"autograd: phi'(0) = {t.gradient(phi, x).numpy():.1f}  (true slope: 1.0)")
```

```{.python .input #mdl-single-variable-calculus-why-sgd-shrugs}
#@tab jax
# phi(x) = relu(x) - relu(-x) is the identity, so the true slope at 0 is 1
def phi(x):
    return jax.nn.relu(x) - jax.nn.relu(-x)

print(f"autograd: phi'(0) = {jax.grad(phi)(0.0):.1f}  (true slope: 1.0)")
```

正如预测，autograd 为恒等函数报告斜率 $0$。

触发此类错误需要预激活恰好落在 $0$ 上。在精确实数运算中，当数据与初始权重来自连续分布时，这在任意固定步发生的概率为零。但在有限浮点运算中，精确零确实会发生。:citet:`Bertoin.Bolte.Gerchinovitz.ea.2021` 在小型全连接网络上测量了这种情况的频率。我们引用作者 2023 年勘误表中的数字（修正了发表实验中的 bug 并扭转部分结论的修订版 arXiv 版本）。带有 $\mathrm{ReLU}'(0)=0$ 和 $\mathrm{ReLU}'(0)=1$ 的反向传播，在 16 位精度下对每个初始化至少在一个小批量上产生不同梯度，在 32 位精度下对不到一半初始化如此，64 位精度下则没有。

这些差异是否影响训练是一个独立的问题，答案令人放心：实际上几乎不影响。在 32 位运算中，每百万小批量中只有几个受影响，即使在那些中，两个梯度也仅以约 $10^{-3}$ 的相对量不同。在修正的实验中，任何 $\mathrm{ReLU}'(0)$ 在 $[0,1]$ 中的选择都产生几乎相同的训练损失和测试精度；训练仅在极端选择（如 $\mathrm{ReLU}'(0)=10^4$）下退化，且批归一化和 Adam 能驯服即使那些。因此，约定是运行间真实的微小数值差异来源，但却是无害的。练习 :exref:`ex_mdl-single-variable-calculus-chained-subgradients` 在小规模上考察此行为。

本节所有内容都涉及单个标量权重。神经网络有数百万个权重共同移动：哪个联合方向降低损失，多维中的曲率意味着什么，是 :numref:`sec_mdl-multivariable_calculus` 的主题。

## 小结

导数 $f'(x)$ 是线性近似 $f(x+\epsilon)=f(x)+\epsilon f'(x)+o(\epsilon)$ 的斜率。从此近似证明的求和、乘积和链式法则，让我们能够对任何由简短初等函数表构成的复合求导，如 $s'=\sigma$ 对 softplus。要从单点斜率进入区间上的保证，我们依赖平均值定理及其高阶延伸，拉格朗日余项，它在 $f^{(n+1)}$ 有界时以 $|x-x_0|^{n+1}$ 的倍数界定度-$n$ 泰勒多项式的误差。

在 $n=1$ 时应用，拉格朗日余项给出下降引理：若在步长区间上 $|f''|\le L$ 且 $f'(x)\neq0$，则每个 $0<\eta<2/L$ 的梯度步都严格降低 $f$。将全局界 $L$ 替换为局部曲率 $f''(x_t)$ 得到牛顿步 $-f'/f''$，它在 $f''>0$ 的极小值附近将误差平方，但远离极小值时也可能发散，即使对严格凸函数也是如此。最后，在凸函数的不可导拐点处，次微分 $\partial f(x)$ 替代导数，$0\in\partial f(x)$ 刻画全局极小；autograd 每个拐点选取一个元素，尽管在浮点中将这些选择链式可能无法产生真正的次梯度，但对训练的影响可忽略。

## 练习

1. **Logistic loss 的光滑性。** 下降引理 :eqref:`eq_mdl-descent` 要求一个曲率上界 $L$。
   1. 用平均值定理 :eqref:`eq_mdl-mvt` 证明，若在区间上 $|f''| \le L$，则 $f'$ 在该区间上是 $L$-Lipschitz。反之，由定义 :eqref:`eq_mdl-der_def` 表明，一个二次可微且具有 $L$-Lipschitz $f'$ 的 $f$ 满足 $|f''| \le L$。
   1. 具有单一权重 $w$、输入 $a_i \in \mathbb{R}$ 和标签 $y_i \in \{-1, 1\}$ 的逻辑回归最小化

      $$\ell(w) = \frac{1}{n}\sum_{i=1}^{n} \log\bigl(1 + e^{-y_i a_i w}\bigr).$$

      用 $\sigma$ 表示 $\ell''$。找出在 $\mathbb{R}$ 上使 $\ell'$ 为 $L$-Lipschitz 的最小 $L$，以及 :eqref:`eq_mdl-descent` 保证从每个起始点减少的步长。
   1. 证明当 $f$ 仅可微且 $f'$ 在步长的区间上 $L$-Lipschitz 时的下降引理。对 $u=-\eta f'(x)$ 令 $\psi(t)=f(x+tu)-f(x)-tf'(x)u-\tfrac L2t^2u^2$。证明 $\psi(0)=0$ 且 $\psi'(t)=u\,\bigl(f'(x+tu)-f'(x)\bigr)-Ltu^2\le0$ 对 $t\in[0,1]$，并由平均值定理推出 $\psi(1)\le0$。这是优化中对多变量函数使用的引理形式。
   :exlabel:`ex_mdl-single-variable-calculus-logistic-smoothness`
1. **熵极限。** 正面概率为 $p$ 的硬币的二元熵为

   $$H(p) = -p\log p - (1-p)\log(1-p), \qquad 0 < p < 1.$$

   1. 找出 $f(x) = x\log x$ 在 $x \ge 0$ 上的极小值，其中 $f(0) = 0$ 是极限值。为什么极小值不位于边界 $x = 0$？
   1. 证明 $H'(p) = -\log\frac{p}{1-p}$，即 $p$ 的负 logit。定位 $H$ 的驻点并用二阶导数检验法对其分类。
   1. 找出 $p\to0$ 时 $H'(p)$ 的极限。然后用 logit $z$ 参数化硬币，使 $p = \sigma(z)$，并计算 $\frac{d}{dz}H(\sigma(z))$。在哪个参数化下，$H$ 的斜率在整个定义域上为 Lipschitz，以使 :eqref:`eq_mdl-descent` 认证每个起始点上对 $-H$ 的梯度下降的单一步长？
1. **牛顿法在退化极小值处。** 对 $p > 1$，函数 $f_p(x) = |x|^p/p$ 是凸且具有唯一极小值 $x = 0$。
   1. 证明 $f_p$ 处处可微（包括 $0$ 处），且 $f_p'(x) = \operatorname{sign}(x)\,|x|^{p-1}$，并对 $x \neq 0$ 计算 $f_p''(x)$。对哪些 $p$，$f_p''(0)$ 存在，其值是多少？
   1. 证明牛顿法 :eqref:`eq_mdl-newton` 将每个 $x_t \neq 0$ 映射到 $x_{t+1} = \frac{p-2}{p-1}\,x_t$。对哪些 $p$ 迭代收敛？对 $p = 4$ 收敛有多快？
   1. :numref:`subsec_mdl-newton` 中局部收敛声明的哪个假设对 $p = 4/3$ 失效，哪个对 $p = 4$ 失效？
   1. 对 $p = 4/3$，阻尼更新 $x_{t+1} = x_t - \alpha f_p'(x_t)/f_p''(x_t)$ 用因子 $\alpha > 0$ 缩短牛顿步。对哪些 $\alpha$ 它从每个 $x_0$ 收敛，收敛率如何？

   *改编自 MIT 18.01SC，[Session 33 problems](https://ocw.mit.edu/courses/18-01sc-single-variable-calculus-fall-2010/resources/mit18_01scf10_ex33prb/)，"Cube Root of x"。*
   :exlabel:`ex_mdl-single-variable-calculus-newton-degenerate`
1. [code] **拐点处的极小值。** 具有一个权重 $x$、权重衰减 $\lambda > 0$ 和单个标签乘以输入等于 $1$ 的训练样本的支持向量机最小化

   $$F(x) = \max(0, 1 - x) + \frac{\lambda}{2}x^2.$$

   1. 由 :eqref:`eq_mdl-subgrad` 计算铰链损失 $\max(0, 1-x)$ 在每个 $x$ 处的次微分。
   1. 作为已知，将可微凸函数 $q$ 加到凸函数 $h$ 会将 $q'$ 加到每个次梯度上，$\partial(q + h)(x) = q'(x) + \partial h(x)$。利用最优性条件 :eqref:`eq_mdl-subopt`，找出每个 $\lambda > 0$ 下的 $F$ 极小值。对哪些 $\lambda$ 它位于拐点处？
   1. 取 $\lambda = 1/2$，从 $x_0 = 0$ 开始运行次梯度方法 $x_{t+1} = x_t - \eta_t g_t$ 共 $10^4$ 步，其中 $g_t$ 是 autograd 在将铰链写为 $\mathrm{ReLU}(1-x)$ 时对 $F'(x_t)$ 返回的值。比较常数步 $\eta_t = 0.1$ 和 $\eta_t = 0.01$ 与衰减步 $\eta_t = 0.5/\sqrt{t+1}$。最终到极小值的距离如何依赖于步长表？
   1. 拐点 $\{x = 1\}$ 是一个单点，密度取样几乎不命中。(b) 和 (c) 对 :numref:`subsec_mdl-nonsmooth-training` 中“训练很少遇到拐点”的论证有何含义？
1. [code] **链式次梯度。** autograd 返回 $\mathrm{ReLU}'(0) = 0$ 并将该值链式到每个表达式中，如 :numref:`subsec_mdl-nonsmooth-training`。
   1. 设 $f_1$ 和 $f_2$ 为凸函数，$g_1 \in \partial f_1(x)$，$g_2 \in \partial f_2(x)$，$c_1, c_2 \ge 0$。由 :eqref:`eq_mdl-subgrad` 表明 $c_1 g_1 + c_2 g_2 \in \partial (c_1 f_1 + c_2 f_2)(x)$。为何此论证不覆盖 $\mathrm{ReLU}(x) - \mathrm{ReLU}(-x)$？
   1. 证明对每个实 $c$，

      $$k_c(x) = \mathrm{ReLU}(x) + \mathrm{ReLU}(-x) + c\,\bigl(x - \mathrm{ReLU}(x) + \mathrm{ReLU}(-x)\bigr) = |x|.$$

      预测 autograd 对 $k_c'(0)$ 返回的值，并对 $c = 0$、$1$、$5$ 检验预测。对哪些 $c$ 返回的值是 $|x|$ 在 $0$ 处的次梯度？
   1. 使用 autograd 导数对 $\varphi(x) = \mathrm{ReLU}(x) - \mathrm{ReLU}(-x)$ 运行梯度下降，从 $x_0 = 0.5$ 开始共 $10$ 步，一次 $\eta = 0.125$，一次 $\eta = 0.1$。每次运行发生了什么？为何两个步长行为不同？差异对浮点运算中 :numref:`subsec_mdl-nonsmooth-training` 的概率零论证意味着什么？
   :exlabel:`ex_mdl-single-variable-calculus-chained-subgradients`
1. **四次下降。** ● $f(x) = x^4/4$ 的极小值是平坦的，因为 $f''(0) = 0$。$f$ 上的梯度下降 :eqref:`eq_mdl-gd-loop` 读作 $x_{t+1} = x_t - \eta x_t^3$。
   1. 使用问题 :exref:`ex_mdl-single-variable-calculus-logistic-smoothness`a，找出 $f'$ 在 $[-R, R]$ 上为 $L$-Lipschitz 的最小 $L$。对给定的 $\eta$，下降引理 :eqref:`eq_mdl-descent` 覆盖哪些起始点 $x_0$？为何没有固定的 $\eta$ 能覆盖所有点？
   1. 证明若 $\eta x_0^2 < 2$ 迭代收敛到 $0$，若 $\eta x_0^2 > 2$ 则发散。若 $\eta x_0^2 = 2$ 会发生什么？将此阈值与 (a) 中覆盖的起始点比较。
   1. 证明 $1/x_{t+1}^2 = 1/x_t^2 + 2\eta + O(x_t^2)$，并得出 $x_t^2 \approx 1/(x_0^{-2} + 2\eta t)$。对 $\eta = 0.1$ 和 $x_0 = 1$ 在 $t = 10$、$100$、$1000$ 处检验该预测。此率与 $x^2$ 上的梯度下降相比如何，与问题 :exref:`ex_mdl-single-variable-calculus-newton-degenerate`b 中 $x^4/4$ 上的牛顿法相比如何？
   :exlabel:`ex_mdl-single-variable-calculus-quartic-descent`
1. [code] **中心差分。** ● 前向差分 $D_+f(x)=\frac{f(x+\epsilon)-f(x)}{\epsilon}$ 与中心差分 $D_0f(x)=\frac{f(x+\epsilon)-f(x-\epsilon)}{2\epsilon}$ 都近似 $f'(x)$。
   1. 用拉格朗日余项 :eqref:`eq_mdl-lagrange` 证明 $D_+f(x)-f'(x)=\tfrac12f''(\xi)\,\epsilon$ 与 $D_0f(x)-f'(x)=\tfrac16f'''(\xi')\,\epsilon^2$，对某个靠近 $x$ 的 $\xi$、$\xi'$，其中 $f$ 三次连续可微（$f'''$ 的连续性将两个余项点合为一个）。以所需阶数展开 $f(x\pm\epsilon)$ 并相减。
   1. 对 $f(x)=x^2+1701(x-4)^3$ 在 $x=4$ 处，证明两个误差为 $\epsilon+1701\epsilon^2$ 与 $1701\epsilon^2$。在 $\epsilon=0.1$ 时它们为 $17.11$ 与 $17.01$，几乎相等。中心差分将误差阶数升高，这仅在 $\epsilon$ 足够小才有帮助。中心误差在哪个 $\epsilon$ 处是前向误差的一百分之一？

   在浮点运算中，舍入误差为 $\epsilon$ 设置了下限。:numref:`sec_mdl-chain-rule-graphs` 中的梯度检查练习将其与 (a) 的截断误差权衡。
   :exlabel:`ex_mdl-single-variable-calculus-central-differences`
1. [code] **越过 $2/L$ 的梯度下降。** ●● 在 $f(x) = x^2$ 上，每个 $\eta > 2/L$ 的步长都发散。在其他函数上，超过此阈值的梯度下降可能沉降于振荡而非发散 :cite:`Chen.Bruna.2023`，这是边缘稳定性 :cite:`Cohen.Kaur.Li.ea.2021` 的一个一维版本。令 $x^\star$ 为四次连续可微函数 $f$ 的局部极小值，且 $f''(x^\star) > 0$，写 $T(x) = x - \eta f'(x)$ 为 :eqref:`eq_mdl-gd-loop` 的一次步。
   1. 用 :eqref:`eq_mdl-mvt` 证明，从足够接近 $x^\star$ 开始的迭代若 $\eta < 2/f''(x^\star)$ 收敛到 $x^\star$。证明若 $\eta > 2/f''(x^\star)$，则在 $x^\star$ 的某个邻域内，除 $x^\star$ 本身外的每个迭代随后都会得到一个离 $x^\star$ 更远的点。
   1. 周期-2 轨道是一对 $a \neq b$，使 $T(a) = b$ 且 $T(b) = a$。证明对每个周期-2 轨道，存在严格介于 $a$ 与 $b$ 之间的点 $\xi$，使 $f''(\xi) = 2/\eta$。
   1. 令 $\eta = (1 + \delta)\,2/f''(x^\star)$，其中小 $\delta > 0$。在 $x^\star$ 附近将 $T(T(x))$ 展开到三阶，并表明一个靠近 $x^\star$ 且吸引附近迭代的周期-2 轨道存在，若

      $$3 f'''(x^\star)^2 - f''(x^\star)\, f''''(x^\star) > 0.$$

      以 $\delta$ 的首阶推导轨道半宽 $|a - b|/2$。
   1. 在双井 $f(x) = \tfrac14 (x^2 - 1)^2$ 上，从 $x_0 = 0.5$ 开始，对每个步长 $\eta \in [0.9, 1.5]$ 运行梯度下降 5000 步，并将最后 100 个迭代针对 $\eta$ 作图。将 $\eta = 1$ 附近轨道的半宽与 (c) 比较。将具有稳定周期-2 轨道的 $\eta$ 范围与 :citet:`Chen.Bruna.2023` 证明几乎从每个 $0 < x_0 < 1$ 收敛到轨道的范围 $1 < \eta < \sqrt{4.5} - 1$ 比较。
   1. 由 (c) 预测 $\eta = 2.02$ 时梯度下降对 $\log\cosh x$ 和 $x^2/2 + x^4/4$ 的行为，两者均具有 $x^\star = 0$ 且 $f''(x^\star) = 1$。从 $x_0 = 0.01$ 开始，各运行 500 步以验证预测。

:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/412)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/1088)
:end_tab:

:begin_tab:`tensorflow`
[Discussions](https://d2l.discourse.group/t/1089)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/1089)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §34.1]{.kicker}

单变量微积分<br>**线性近似 · 求导法则 · 平均值定理 · Taylor 余项 · 下降引理 · 牛顿法 · 次梯度**
:::
:::

::: {.slide title="局部斜率预测与曲率漂移"}
[Motivation]{.kicker}

::: {.cols .vc}
::: {.col}
- **1D Logistic Loss Benchmark:** $\ell(w) = \log(1 + e^{-w}) = s(-w)$ at $w = 0$ has $\ell(0) = \log 2 \approx 0.693147$ and slope $\ell'(0) = -\tfrac{1}{2}$.
- **First-Order Prediction:** Stepping to $w = 0.1$ along the tangent line predicts $0.693147 - 0.05 = 0.643147$.
- **Second-Order Curvature Gap:** True loss $\ell(0.1) \approx 0.644397$ differs by $0.001250 = \tfrac{1}{2}\ell''(0)(0.1)^2$ ($\ell''(0) = 1/4$).
:::

::: {.col .fig .big}
@fig:ch34-calc-logistic-curvature-gap
:::
:::
:::

::: {.slide title="放大：光滑曲线趋于切线"}
[Geometric Intuition]{.kicker}

::: {.cols .vc}
::: {.col}
- **局部线性：** 将光滑函数 $f(x)$ 的图像在基点 $x_0$ 附近放大时，曲线逐渐变平，直到肉眼看去与直线无异。
- **缩小观察窗口：** 对 $f(x) = \sin(x^x)$ 在 $x_0 = 2$ 附近，把半宽从 $0.6$ 依次缩小十倍到 $0.06$ 再到 $0.006$，弯曲的图像（实线）便坍缩到其切线（虚线）上。
- **核心优化问题：** 导数是这条极限直线的斜率，而二阶导数度量窗口放大时曲线偏离这条直线的快慢。
:::

::: {.col .fig}
![](../img/mdl-cal-zoom-sequence.svg){width=100%}
:::
:::
:::

::: {.slide title="从割线差商到切线"}
[The Derivative]{.kicker}

::: {.cols .vc}
::: {.col}
- **割线斜率（差商）：** 连接 $(x, f(x))$ 与 $(x+\epsilon, f(x+\epsilon))$ 的直线的斜率为：
  $$\frac{f(x+\epsilon) - f(x)}{\epsilon}$$
- **取极限：** 当 $\epsilon \to 0$ 时，割线旋转到切线位置，其极限斜率便定义了**导数** $f'(x) = \frac{df}{dx}(x)$。
- **极限存在时：** 我们称 $f$ 在 $x$ 处*可微*；若左、右割线极限不一致（如 $|x|$ 在 $x = 0$ 处），则切线不存在。
:::

::: {.col .fig}
![](../img/mdl-cal-secant-to-tangent.svg){width=100%}
:::
:::
:::

::: {.slide title="为什么有限差分步长如此脆弱"}
[Numerical Pitfalls]{.kicker}

$\epsilon$ 要小到什么程度，有限差分 $(f(x+\epsilon)-f(x))/\epsilon$ 才能准确估计 $f'(x)$？并不存在通用的阈值，因为高阶项在中等步长下可能占据主导：

::: {.cols .vc}
::: {.col}
- **高曲率多项式：** 取 $f(x) = x^2 + 1701(x-4)^3$ 在 $x = 4$ 处，其真实导数为 $f'(4) = 2(4) = 8$。
- **精确差商：** 展开 $f(4+\epsilon) - f(4) = 8\epsilon + \epsilon^2 + 1701\epsilon^3$，得到割线斜率 $8 + \epsilon + 1701\epsilon^2$。
- **收敛滞后：** 在 $\epsilon = 0.1$ 时，三次项贡献 $17.01$，得到 $25.11$（超过真实斜率的 $3\times$）。自动微分通过传播精确的导数法则，完全避开了选取 $\epsilon$ 的问题。
:::

::: {.col .fig}
@!single-variable-calculus-differential-calculus-4
:::
:::
:::

::: {.slide title="线性近似与小 o 余项"}
[First-Order Model]{.kicker}

::: {.cols .vc}
::: {.col}
- **线性近似等价：** $f$ 在 $x$ 处可导且导数为 $f'(x)$，当且仅当 $f(x + \epsilon) = f(x) + \epsilon f'(x) + o(\epsilon)$，其中 $\lim_{\epsilon \to 0} r(\epsilon)/\epsilon = 0$。
- **证明：** 将 $r(\epsilon) = f(x+\epsilon) - f(x) - \epsilon a$ 除以 $\epsilon$ 可知 $r(\epsilon)/\epsilon \to 0 \iff (f(x+\epsilon)-f(x))/\epsilon \to a = f'(x)$。
- **连续性：** $f(x+\epsilon) - f(x) = \epsilon f'(x) + o(\epsilon) \to 0$。
:::

::: {.col .fig .big}
@fig:ch34-calc-little-o-linear
:::
:::
:::

::: {.slide title="初等导数与底数 e 的特殊性"}
[Differentiation Rules]{.kicker}

::: {.cols .vc}
::: {.col}
- **闭式原函数：** 自动微分把每个损失分解为常数、幂函数（$nx^{n-1}$）、指数（$e^x$）、对数（$1/x$）与三角函数。
- **底数 $e$ 为何唯一：** 将 $(a^{x+\epsilon}-a^x)/\epsilon = a^x(a^\epsilon-1)/\epsilon \to (\log a)a^x$ 分解可知，$e$ 是在 $x = 0$ 处斜率为 1 的唯一底数。
:::

::: {.col .fig .big}
@fig:ch34-calc-elementary-rules
:::
:::
:::

::: {.slide title="局部证明和、积与链式法则"}
[Algebra of Derivatives]{.kicker}

::: {.cols .vc}
::: {.col}
- **和法则 $(g+h)' = g' + h'$：** 相加线性模型将两个 $o(\epsilon)$ 余项合并为一个 $o(\epsilon)$。
- **积法则 $(gh)' = gh' + g'h$：** 相乘线性模型使角落项 $\epsilon^2 g'h' = o(\epsilon)$ 消失。
- **链式法则 $(g \circ h)'(x) = g'(h(x))h'(x)$：** 复合将局部斜率相乘：$\Delta g \approx g'(h(x))\Delta h \approx \epsilon g'(h(x))h'(x)$。
:::

::: {.col .fig .big}
@fig:ch34-calc-sum-product-chain
:::
:::
:::

::: {.slide title="反函数、Softplus、Sigmoid 与 Logit"}
[Running Example]{.kicker}

::: {.cols .vc}
::: {.col}
- **Softplus $\to$ Sigmoid：** 对 $s(x) = \log(1 + e^x)$ 求导得 $s'(x) = \frac{e^x}{1+e^x} = \frac{1}{1+e^{-x}} = \sigma(x)$。
- **Sigmoid 曲率：** $\sigma'(x) = \sigma(x)(1 - \sigma(x)) \le \tfrac{1}{4}$（在 $x = 0$ 处达到峰值）。
- **Logit 逆（$\sigma^{-1}(p) = \log\frac{p}{1-p}$）：** 由 $g'(y) = 1/f'(g(y))$ 可得 $\mathrm{logit}'(p) = \frac{1}{p(1-p)}$（在 $p = 1/2$ 处为 4）。
:::

::: {.col .fig .big}
@fig:ch34-calc-softplus-sigmoid-logit
:::
:::
:::

::: {.slide title="二次误差衰减的数值验证"}
[Empirical Check]{.kicker}

对于逻辑损失 $\ell(w) = s(-w) = \log(1+e^{-w})$，链式法则给出 $\ell'(0) = -\sigma(0) = -\tfrac{1}{2}$，曲率为 $\ell''(0) = \sigma(0)(1-\sigma(0)) = \tfrac{1}{4}$。把 $\epsilon$ 缩小十倍，线性模型的差距便缩小一百倍：

@!mdl-single-variable-calculus-the-softplus-the-sigmoid-and-the-logit-1

::: {.d2l-note}
比值 $\text{gap}/\epsilon^2$ 收敛到 $\tfrac{1}{2}\ell''(0) = \tfrac{1}{8} = 0.1250$。$\epsilon = 0.1$ 处的微小偏差 $0.1249$ 来自四阶泰勒项 $-\epsilon^4/192$。
:::
:::

::: {.slide title="Fermat 引理与中值定理"}
[From Points to Intervals]{.kicker}

要从逐点的导数推断函数在整个区间 $[a, b]$ 上的行为，微积分依靠费马引理与中值定理（MVT）：

::: {.cols .vc}
::: {.col}
- **费马引理：** 若 $f$ 在内点 $\xi$ 处取得局部极值且在该处可导，则左、右差商符号相反，迫使 $f'(\xi) = 0$。
- **中值定理：** 若 $f$ 在 $[a,b]$ 上连续、在 $(a,b)$ 内可导，减去割线弦并应用罗尔定理，便得到一个内点 $\xi \in (a,b)$，使切线与弦平行：
  $$f'(\xi) = \frac{f(b) - f(a)}{b - a}$$
- **区间内部处处可导必不可少：** 在 $[-1,1]$ 上，$|x|$ 有一条水平弦（$|-1|=|1|$），却没有一点的斜率为 $0$。
:::

::: {.col .fig}
![](../img/mdl-cal-mvt.svg){width=100%}
:::
:::
:::

::: {.slide title="中值定理的推论与一维梯度下降"}
[First-Order Optimization]{.kicker}

::: {.cols .vc}
::: {.col}
- **MVT 带来的区间保证：** 由于 $f(x_2) - f(x_1) = f'(\xi)(x_2 - x_1)$，在区间上 $f' > 0$ 意味着 $f$ 严格递增，$f' < 0$ 意味着严格递减，而 $f'$ 在 $x_0$ 两侧由 $-$ 变为 $+$ 证明严格局部极小。
- **一维梯度下降更新：** 以学习率 $\eta > 0$ 沿斜率的反方向步进 $\epsilon = -\eta f'(x_t)$，得到：
  $$x_{t+1} = x_t - \eta\, f'(x_t)$$
- **一阶下降与过冲：** 线性模型预测 $f(x - \eta f'(x)) - f(x) \approx -\eta f'(x)^2 < 0$，但由于直线忽略了曲率，过大的 $\eta$ 会冲过谷底。
:::

::: {.col .fig}
![](../img/mdl-cal-gd-step.svg){width=100%}
:::
:::
:::

::: {.slide title="二次碗上的五种步长区间"}
[Stability Threshold]{.kicker}

::: {.cols .vc}
::: {.col}
在 $f(x) = x^2$（其中 $f'(x) = 2x$，曲率 $f''(x) \equiv 2$）上，梯度下降服从精确递推 $x_{t+1} = (1 - 2\eta)x_t = (1 - 2\eta)^{t+1}x_0$，当且仅当 $|1 - 2\eta| < 1$（$0 < \eta < 1 = 2/f''$）时收敛：

- **$0 < \eta < \tfrac{1}{2}$（谨慎单调）：** 在 $\eta = 0.05$ 时，迭代点沿碗的一侧缓慢下行（$x_{10} = 0.349$）。
- **$\eta = \tfrac{1}{2} = 1/f''$（一步到位）：** 立即落在 $x_1 = 0$。
- **$\tfrac{1}{2} < \eta < 1$（阻尼振荡）：** 在 $\eta = 0.9$ 时，迭代点跨越谷底来回跳动并衰减（$x_{10} = 0.107$）。
- **$\eta = 1 = 2/f''$ 与 $\eta > 1$：** 在 $\eta = 1$ 时，迭代点永远在 $\pm x_0$ 之间反弹；在 $\eta = 1.1$ 时，它们发散（$x_{10} = +6.19$）。
:::

::: {.col .fig}
@!single-variable-calculus-gradient-descent
:::
:::
:::

::: {.slide title="曲率与二阶导数判别法"}
[Second-Order Geometry]{.kicker}

::: {.cols .vc}
::: {.col}
- **二阶导数 $f'' = \frac{d^2 f}{dx^2}$：** 度量斜率 $f'$ 的变化率。
- **严格局部极小（$f'(x_0)=0, f''(x_0)>0$）：** 由于 $\lim_{\epsilon \to 0} f'(x_0+\epsilon)/\epsilon > 0$，斜率 $f'$ 在 $x_0$ 左侧为负、右侧为正；由中值定理，$f$ 下降进入 $x_0$ 又上升离开（顶行：碗）。
- **严格局部极大（$f'(x_0)=0, f''(x_0)<0$）：** 斜率 $f'$ 从 $+$ 变到 $-$（中行：穹顶）。
- **无结论的平坦情形（$f''(x_0)=0$）：** 在 $x_0 = 0$ 处，$x^3$（拐点）、$x^4$（极小）与 $-x^4$（极大）都满足 $f'(0) = f''(0) = 0$（底行）。
:::

::: {.col .fig}
![](../img/mdl-cal-second-derivative-1d.svg){width=100%}
:::
:::
:::

::: {.slide title="高阶局部模型：泰勒多项式"}
[Taylor Expansion]{.kicker}

::: {.cols .vc}
::: {.col}
- **在 $x_0$ 处匹配 $n$ 个导数：** 值与前 $n$ 个导数都在 $x_0$ 处与 $f$ 一致的唯一 $n$ 次多项式，就是**泰勒多项式**：
  $$P_n(x) = \sum_{i=0}^{n} \frac{f^{(i)}(x_0)}{i!}(x - x_0)^i$$
- **切线（$P_1$）与最佳抛物线（$P_2$）：** 对 $\sin x$，$P_2(x) = \sin x_0 + \cos x_0(x-x_0) - \tfrac{1}{2}\sin x_0(x-x_0)^2$ 在比 $P_1$ 宽得多的窗口内紧贴弯曲处。
- **在 $x_0 = 0$ 处的 softplus：** 由于 $s'''(0) = 0$ 且 $s^{(4)}(0) = -\tfrac{1}{8}$，$P_4(x) = \log 2 + \tfrac{x}{2} + \tfrac{x^2}{8} - \tfrac{x^4}{192}$，与 $s(0.5)$ 的偏差在 $5 \times 10^{-6}$ 以内。
:::

::: {.col .fig}
![](../img/mdl-cal-best-parabola.svg){width=100%}
:::
:::
:::

::: {.slide title="Lagrange 余项：通过 Rolle 定理得到精确误差"}
[Error Bounds]{.kicker}

::: {.cols .vc}
::: {.col}
- **精确拉格朗日余项：** 对 $(n+1)$ 次可导的 $f$，存在严格介于 $x_0$ 与 $x$ 之间的某个 $\xi$，使 $f(x) = P_n(x) + \frac{f^{(n+1)}(\xi)}{(n+1)!}(x - x_0)^{n+1}$。
- **裂项相消证明：** 让 $G(t)$ 中的基点 $t$ 变动并应用罗尔定理（$G'(\xi) = 0$），由乘积法则使相邻项相消。
- **核心特例：** $n = 0$ 即中值定理；$n = 1$ 给出 $f(x_0) + f'(x_0)u + \tfrac{1}{2}f''(\xi)u^2$。
:::

::: {.col .fig .big}
@fig:ch34-calc-lagrange-remainder
:::
:::
:::

::: {.slide title="在对数-对数坐标轴上验证泰勒余项的量级"}
[Order of Accuracy]{.kicker}

当 $|f^{(n+1)}|$ 在 $x_0$ 附近有界时，$P_n$ 在 $|x - x_0| \le h$ 上的最坏误差按 $O(h^{n+1})$ 缩放，因此把窗口 $h$ 减半就把误差除以 $2^{n+1}$（$P_1$ 为 4，$P_2$ 为 8，$P_3$ 为 16）：

::: {.cols .vc}
::: {.col}
- **在 $x_0 = 0$ 附近检验 $e^x$：** 此时 $P_n(x) = \sum_{k=0}^n x^k/k!$ 且 $|e^x - P_n(x)| = \frac{e^\xi |x|^{n+1}}{(n+1)!}$。
- **逐次减半比率：** 在窗口 $h \in \{0.4, 0.2, 0.1, 0.05\}$ 上，相邻误差比率趋近 $2^{n+1} = 4, 8, 16$。
- **对数坐标斜率：** 在 log-log 坐标上，$\log(\text{error}) \approx (n+1)\log h + c$ 呈现为斜率为 $2$、$3$、$4$ 的直线。

@!single-variable-calculus-taylor-error-rate[out=1]
:::

::: {.col .narrow}
@!single-variable-calculus-taylor-error-rate[out=2]
:::
:::
:::

::: {.slide title="解析函数与光滑函数：级数何时失效"}
[Analyticity Pitfall]{.kicker}

::: {.cols .vc}
::: {.col}
- **无穷级数何时收敛到 $f$：** 对 $e^x$，对每个 $x \in \mathbb{R}$，当 $n \to \infty$ 时 $|R_n(x)| \le \frac{e^{|x|}|x|^{n+1}}{(n+1)!}$ $\to$ $0$，因为阶码的增长超过幂次，从而证明 $e^x = \sum_{n=0}^\infty x^n/n!$。
- **光滑（$C^\infty$）不等于解析：** 平谷函数 $f(x) = e^{-1/x^2}$（取 $f(0) = 0$）处处无穷阶可导，却对每个 $n \ge 0$ 都有 $f^{(n)}(0) = 0$。
- **优化为何只用有限项 $P_n$：** 该函数在 $0$ 处的泰勒级数恒为 0，仅在 $x = 0$ 处与 $f$ 相等。因此所有优化证明都使用带精确拉格朗日余项 $R_n$ 的有限项 $P_1$ 或 $P_2$。
:::

::: {.col .fig}
![](../img/mdl-cal-smooth-not-analytic.svg){width=100%}
:::
:::
:::

::: {.slide title="下降引理与安全步长"}
[Optimization Guarantee]{.kicker}

应用 $n = 1$ 的拉格朗日余项，把曲率的界（$|f''| \le L$，或 $L$-Lipschitz 梯度 $|f'(u)-f'(v)| \le L|u-v|$）转化为梯度下降保证安全的步长：

::: {.cols .vc}
::: {.col}
- **二次上界：** 由于 $f''(\xi) \le L$，任意步长 $u$ 都满足 $f(x+u) \le f(x) + f'(x)u + \tfrac{L}{2}u^2$。
- **代入 $u = -\eta f'(x)$：**
  $$f\bigl(x - \eta f'(x)\bigr) \le f(x) - \eta\Bigl(1 - \frac{L\eta}{2}\Bigr)f'(x)^2$$
- **安全区间与最优步长：** 只要 $0 < \eta < 2/L$ 且 $f'(x) \ne 0$，损失就严格下降。保证的下降量在 $\eta = 1/L$（上界抛物线的顶点）处最大，至少下降 $f'(x)^2/(2L)$。
- **逻辑损失检验：** 由于 $\ell''(w) \le \tfrac{1}{4} = L$，每个 $\eta < 8$ 都全局安全，且 $\eta = 1/L = 4$ 最优。
:::

::: {.col .fig}
![](../img/mdl-cal-descent-lemma.svg){width=100%}
:::
:::
:::

::: {.slide title="牛顿法：一步跳到抛物线最低点"}
[Second-Order Optimization]{.kicker}

::: {.cols .vc}
::: {.col}
- **用局部曲率 $f''(x_t)$ 代替全局 $L$：** 拟合局部泰勒抛物线 $q(x) = f(x_t) + f'(x_t)(x-x_t) + \tfrac{1}{2}f''(x_t)(x-x_t)^2$。
- **当 $f''(x_t) > 0$ 时最小化 $q(x)$：** 令 $q'(x) = f'(x_t) + f''(x_t)(x-x_t) = 0$，得到**牛顿更新**：
  $$x_{t+1} = x_t - \frac{f'(x_t)}{f''(x_t)}$$
- **在 $x^\star$ 附近的二次收敛：** 将 $0 = f'(x^\star)$ 在 $x_t$ 附近一阶展开并带拉格朗日余项，得到误差递推 $e_{t+1} = \frac{f'''(\xi_t)}{2f''(x_t)}e_t^2$，每步把误差平方一次。
:::

::: {.col .fig}
![](../img/mdl-cal-newton-step.svg){width=100%}
:::
:::
:::

::: {.slide title="牛顿法的二次收敛与远点发散"}
[Basin of Attraction]{.kicker}

在 $f''(x^\star) > 0$ 的极小点附近，牛顿法每步使正确位数翻倍——但远离 $x^\star$ 时，局部曲率过小使抛物线近乎平坦，把迭代点甩出吸引盆：

@!mdl-single-variable-calculus-newton-s-method

::: {.d2l-note .warn}
在严格凸函数 $f(x) = x\arctan x - \tfrac{1}{2}\log(1+x^2)$ 上（$f'(x)=\arctan x$，$f''(x)=1/(1+x^2)$），牛顿法从 $x_0 = 1.3$ 出发收敛，但从 $x_0 = 1.4$（$|x_0| \gtrsim 1.39$）出发则剧烈发散，除非对步长做**阻尼**。
:::
:::

::: {.slide title="不可导尖点与次微分"}
[Nonsmooth Calculus]{.kicker}

::: {.cols .vc}
::: {.col}
- **不一致的单侧斜率：** 在 $x = 0$ 处，$|x|$ 有 $f'_-(0) = -1$ 与 $f'_+(0) = +1$，而 $\mathrm{ReLU}(x) = \max(0, x)$ 有 $f'_-(0) = 0$ 与 $f'_+(0) = +1$。
- **凸函数的次梯度：** 若斜率 $g$ 对所有 $y$ 其直线都从下方支撑图像，则 $g$ 是凸函数 $f$ 在 $x$ 处的**次梯度**：
  $$f(y) \ge f(x) + g\,(y - x)$$
- **次微分 $\partial f(x)$：** 在拐角处，支撑斜率构成区间 $[f'_-(x), f'_+(x)]$，因此 $\partial |x|(0) = [-1, 1]$ 且 $\partial\,\mathrm{ReLU}(0) = [0, 1]$。
- **凸最优性：** $x^\star$ 是凸函数 $f$ 的全局极小点，当且仅当 $0 \in \partial f(x^\star)$。
:::

::: {.col .fig}
![](../img/mdl-cal-relu-corner.svg){width=100%}
:::
:::
:::

::: {.slide title="平滑 ReLU 解释次微分区间"}
[Limiting Slopes]{.kicker}

::: {.cols .vc}
::: {.col}
- **锐化的 softplus 近似：** 光滑函数 $\mathrm{softplus}_\beta(x) = \frac{1}{\beta}\log(1 + e^{\beta x})$ 在 $\beta \to \infty$ 时一致收敛到 $\mathrm{ReLU}(x)$。
- **拐点附近斜率填满 $[0, 1]$：** 其导数为 $\sigma(\beta x)$，在原点附近宽度为 $O(1/\beta)$ 的窗口内从 $0$ 平滑过渡到 $1$。
- **$x = 0$ 处的框架约定：** 在确切的拐角 $x = 0$ 处，各框架按约定从 $\partial f(0)$ 中返回一个固定值：

@!single-variable-calculus-one-sided
:::

::: {.col .fig}
![](../img/mdl-cal-softplus-relu.svg){width=100%}
:::
:::
:::

::: {.slide title="浮点下链式次梯度的怪癖"}
[Autodiff at Kinks]{.kicker}

在复合计算图上链接固定的次梯度约定，可能产出一个并非复合函数有效次梯度的数值：

- **用两个拐角写出的恒等函数：** 对 $\varphi(x) = \mathrm{ReLU}(x) - \mathrm{ReLU}(-x) = x$，其真实导数处处为 1，但在 $x = 0$ 处按 $\mathrm{ReLU}'(0) = 0$ 机械链接却返回 $0 + 0 = 0$：

@!mdl-single-variable-calculus-why-sgd-shrugs

::: {.d2l-note}
**为什么 SGD 训练不受影响（Bertoin et al., 2021，据其 2023 年勘误修正）：** 触发这种失配需要某个预激活值恰好落在 $0.0$ 上。在 32 位 `float32` 运算下，在 $[0, 1]$ 内改动 $\mathrm{ReLU}'(0)$，每百万个小批量中只有几个批量的梯度变化约 $\sim 10^{-3}$，训练与测试精度完全相同。
:::
:::

::: {.slide title="概念检查：单变量微积分"}
[Review & Practice]{.kicker}

请用泰勒余项、下降引理与次微分定义求解以下三道题：

1. **泰勒误差缩放：** 对一个四阶导数有界的光滑函数，当 $h$ 缩为原来的 $1/3$ 时，三次泰勒多项式 $P_3(x)$ 在 $|x - x_0| \le h$ 上的最坏误差按什么比例缩小？
2. **安全学习率：** 设损失 $\ell(w)$ 处处满足 $|\ell''(w)| \le L = 10$。哪些步长 $\eta$ 由下降引理保证使 $\ell$ 下降？哪个 $\eta$ 最大化保证的单步下降量？
3. **次梯度最优性：** 对 $F(x) = |x| + \frac{1}{2}(x - 1)^2$，利用 $\partial F(0) = \partial|x|(0) + (0 - 1)$ 检验 $x = 0$ 是否为全局极小点。

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 由拉格朗日余项，$|R_3(x)| \le \frac{\max|f^{(4)}|}{4!}h^4$，因此把 $h$ 除以 3 会使误差界缩小 $3^4 = 81$ 倍。
2. 每个满足 $0 < \eta < 2/L = 0.2$ 的步长都被保证使 $\ell$ 下降，且 $\eta^\star = 1/L = 0.1$ 最大化保证的下降量 $\ell'(w)^2 / (2L) = \ell'(w)^2 / 20$。
3. 在 $x = 0$ 处，$\partial F(0) = [-1, 1] - 1 = [-2, 0]$。由于 $0 \in [-2, 0]$，最优性条件 $0 \in \partial F(0)$ 成立，$x = 0$ 是唯一的全局极小点。
:::
:::

::: {.slide title="小结：单变量微积分工具箱"}
[Key Takeaways]{.kicker}

| 概念 / 定理 | 数学表述 | 深度学习与优化中的作用 |
| :--- | :--- | :--- |
| **线性近似** | $f(x+\epsilon) = f(x) + \epsilon f'(x) + o(\epsilon)$ | 局部斜率模型；证明和、积与链式法则 |
| **Softplus 与 Sigmoid** | $s(x)=\log(1+e^x)$, $s'=\sigma$, $s''=\sigma(1-\sigma) \le \tfrac{1}{4}$ | $\mathrm{ReLU}$ 的光滑对应；二元逻辑损失的曲率 |
| **中值定理** | $f'(\xi) = \frac{f(b)-f(a)}{b-a}$（对某个 $\xi \in (a,b)$） | 将逐点导数与区间单调性联系起来 |
| **泰勒与拉格朗日 $R_n$** | $f(x) = \sum_{i=0}^n \frac{f^{(i)}(x_0)}{i!}(x-x_0)^i + \frac{f^{(n+1)}(\xi)}{(n+1)!}(x-x_0)^{n+1}$ | 量化 $n$ 次局部模型的 $O(h^{n+1})$ 截断误差 |
| **下降引理** | $f(x-\eta f'(x)) \le f(x) - \eta(1 - \frac{L\eta}{2})f'(x)^2$ | 证明安全学习率 $0 < \eta < 2/L$ 与最优的 $\eta = 1/L$ |
| **牛顿法** | $x_{t+1} = x_t - f'(x_t)/f''(x_t)$, $e_{t+1} \approx \frac{f'''(x^\star)}{2f''(x^\star)}e_t^2$ | 最小化局部抛物线 $P_2$；局部二次收敛 |
| **次微分** | $\partial f(x) = \{g : f(y) \ge f(x) + g(y-x)\ \forall y\}$ | 处理 $\mathrm{ReLU}$ 与 $\|x\|$ 的拐角；当且仅当 $0 \in \partial f(x)$ 时为全局极小 |
:::
