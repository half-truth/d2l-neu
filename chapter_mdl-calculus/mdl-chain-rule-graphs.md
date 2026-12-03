# 计算图上的链式法则
:label:`sec_mdl-chain-rule-graphs`

本书中每一步训练都以一次 `backward()` 或 `grad` 调用开始，返回损失对网络中每个权重的斜坡。在 :numref:`sec_mdl-multivariable_calculus` 中我们看到这些斜坡意味着什么：它们合起来构成梯度，即预测参数任意微小联合移动下损失如何变化的向量。我们尚未解释的是，程序如何在大约只需评估几次网络的时间内计算数百万个这样的斜坡。天真的方法——一次只扰动一个权重并为每个扰动重新运行网络——需要每个权重一次单独的通道，很快就不可行。

链式法则好得多，而且即使不写下任何代数，原因也一目了然。神经网络是简单函数的深层复合，所以对其众多权重的导数几乎共享全部工作：每个权重的影响都必须通过更后面的层才能到达损失。单一的嵌套公式隐藏了这种共享结构，而 *计算图*（computational graph）将其展露无遗：每个中间值一个节点，每个直接依赖一条有向边。在图上看，链式法则就变成了路径之和，而利用共享工作则等于选择如何分组这个和。将从输出出发的路径向后分组，就能在单次通道中得到每个输入的导数。这个分组就是反向传播。

为了让每一步都具体且易于手工验证，我们在整个章节中都使用标量变量、取整数值的小图。整个发展建立在一个事实之上，来自 :numref:`sec_mdl-multivariable_calculus`：在任何函数可微的点附近，其变化近似于步长与其梯度的点积，即 :numref:`subsec_mdl-gradient` 中的线性模型。将想法扩展到向量到向量的层，并在真实网络上度量其计算成本，留给接下来的两个章节。

```{.python .input #mdl-chain-rule-graphs-the-chain-rule-on-computational-graphs}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #mdl-chain-rule-graphs-the-chain-rule-on-computational-graphs}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #mdl-chain-rule-graphs-the-chain-rule-on-computational-graphs}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #mdl-chain-rule-graphs-the-chain-rule-on-computational-graphs}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 链式法则作为路径之和
:label:`subsec_mdl-chain-rule-paths`

### 标量图

让我们从一个足够具体、可以完全手工追踪的例子开始。四个标量输入 $w, x, y, z$ 通过两层中间变量产生一个单一的标量输出：

$$
\begin{aligned}
f(u, v) & = (u+v)^{2}, \\
u(a, b) & = (a+b)^{2}, \qquad v(a, b) = (a-b)^{2}, \\
a(w, x, y, z) & = (w+x+y+z)^{2}, \qquad b(w, x, y, z) = (w+x-y-z)^2.
\end{aligned}
$$
:eqlabel:`eq_mdl-multi_func_def`

这些方程定义了一个有向无环图（:numref:`fig_mdl-chain-1`），其中每个节点保存一个中间值，每个箭头表示一个直接的函数依赖。平方运算没有什么特别之处；我们选择它们仅仅是因为它们使所有中间值和导数都保持精确的整数。在整个章节中，$f$ 表示所研究图的标量输出。

![:eqref:`eq_mdl-multi_func_def` 的依赖图：每个节点表示一个变量，每条有向边表示一个直接的函数依赖。](../img/mdl-cal-chain-net1.svg)
:label:`fig_mdl-chain-1`

### 一步中的两条路径

在处理整个图之前，先只考虑其最后的复合步骤 $f(u(a,b), v(a,b))$，并问当我们将 $a$ 扰动一个小量 $\epsilon$ 时，$f$ 如何响应。两个中间节点都根据其偏导数感受到扰动：$u$ 移动到 $u + \epsilon\frac{\partial u}{\partial a}$，$v$ 移动到 $v + \epsilon\frac{\partial v}{\partial a}$。将两个移动代入 $f$ 的一阶线性近似（:numref:`subsec_mdl-gradient`）得到

$$
f\!\left(u + \epsilon\tfrac{\partial u}{\partial a},\, v + \epsilon\tfrac{\partial v}{\partial a}\right)
\approx f(u, v) + \epsilon\left[\frac{\partial f}{\partial u}\frac{\partial u}{\partial a} + \frac{\partial f}{\partial v}\frac{\partial v}{\partial a}\right].
$$

读取 $\epsilon$ 的系数，就得到复合函数对 $a$ 的导数，即多变量链式法则：

$$
\frac{\mathrm{d} f}{\mathrm{d} a} = \frac{\partial f}{\partial u}\frac{\partial u}{\partial a} + \frac{\partial f}{\partial v}\frac{\partial v}{\partial a}.
$$

注意求导符号有两种不同；从这里开始我们将严格区分它们。花体 $\partial$ 表示一个节点的定义函数对其一直接参数的导数，保持其余参数固定。直立 $\mathrm{d}$ 表示 *全导数*（total derivative）$\mathrm{d}f/\mathrm{d}a$，它允许 $a$ 下游的每个变量都作出响应。（对于输入节点，全导数与仅将 $f$ 视为输入函数时的普通偏导数一致。）几何上，$a$ 影响 $f$ 有两条有向 *路径*，即 $a \to u \to f$ 和 $a \to v \to f$。每条路径贡献其边上导数的乘积，总导数将所有路径上的贡献相加。

这个推导镜像了链式法则的一变量证明（:numref:`sec_mdl-derivative_table`）：我们将内层函数的线性变化输入外层的线性模型。但因为两个变量同时移动，$f$ 在 $(u, v)$ 处必须 *可微*，而不仅仅是拥有偏导数。回顾 :numref:`subsec_mdl-gradient` 中的反例 $2xy/(x^2+y^2)$：沿对角线 $x = y = t$，两个偏导数在原点处都消失，所以链式法则会预测 $t=0$ 处的导数为 0，然而函数却从 0 跳跃到 1。

### 边导数与全导数

同样的推理通过归纳法扩展到任何有向无环图。定义节点对其一父节点的 *边导数*（edge derivative）为该节点函数对该父节点的偏导数，所有其他父节点固定。那么输出 $f$ 对输入 $x$ 的全导数为

$$
\frac{\mathrm{d} f}{\mathrm{d} x} = \sum_{\text{directed paths } x \to \cdots \to f} \;\; \prod_{\text{edges on the path}} (\text{edge derivative}).
$$
:eqlabel:`eq_mdl-chain-rule-paths`

换句话说，从 $x$ 到 $f$ 的每条有向路径沿其边相乘局部变化率，全导数将这些路径乘积相加。

一个带跳连接（skip connection）的图说明了为什么边导数和全导数绝不能混淆。考虑五节点系统

$$
\begin{aligned}
p(x, y) & = x + y, \qquad q(x, y) = x - y, \\
r(p) & = p^2, \qquad s(q) = q^2, \\
f(r, p, s) & = r + p + s.
\end{aligned}
$$
:eqlabel:`eq_mdl-multi_func_def_2`

这里 $f$ 依赖于 $r$ 和 $s$，并且也通过一条跳边直接依赖于 $p$（:numref:`fig_mdl-chain-2`）。因此，输入 $y$ 沿三条不同的路径到达 $f$：$y \to p \to r \to f$、捷径 $y \to p \to f$ 和 $y \to q \to s \to f$。局部边导数为 $\partial f/\partial r = \partial f/\partial p = \partial f/\partial s = 1$，$\partial r/\partial p = 2p$，$\partial s/\partial q = 2q$，$\partial p/\partial y = 1$，以及 $\partial q/\partial y = -1$。将三条路径乘积相加给出

$$
\begin{aligned}
\frac{\mathrm{d} f}{\mathrm{d} y} &= \underbrace{1 \cdot 2p \cdot 1}_{y \to p \to r \to f} + \underbrace{1 \cdot 1}_{y \to p \to f} + \underbrace{1 \cdot 2q \cdot (-1)}_{y \to q \to s \to f} \\
&= 2p + 1 - 2q = 1 + 4y.
\end{aligned}
$$

我们可以通过将所有内容代入 $f$ 来直接验证：$f = (x+y)^2 + (x+y) + (x-y)^2$，其对 $y$ 的导数确实为 $1 + 4y$。在 $(x, y) = (1, 2)$ 处，我们有 $p = 3$ 和 $q = -1$，所以三条路径分别贡献 $6 + 1 + 2 = 9 = 1 + 4 \cdot 2$。注意在节点 $p$ 处的鲜明区别：*边* 导数 $\partial f/\partial p$ 仅为 $1$（保持 $r$ 固定），而 *全* 导数 $\mathrm{d}f/\mathrm{d}p$ 同时考虑跳边和通过 $r$ 的间接路径，给出 $2p + 1 = 7$。混淆这两个量是在应用多变量链式法则时最常见的错误。

![:eqref:`eq_mdl-multi_func_def_2` 的依赖图：输入 $y$ 通过三条路径到达 $f$，即 $y\to p\to r\to f$、跳边 $y\to p\to f$ 和 $y\to q\to s\to f$。](../img/mdl-cal-chain-net2.svg)
:label:`fig_mdl-chain-2`

这种路径和的观点也解释了梯度如何在深层架构中传播。诸如 LSTM 中的门（:numref:`sec_lstm`）或残差网络中的跳连接（:numref:`sec_resnet`）等打开或关闭路径的机制，通过控制哪些路径将梯度信号传回更早的层，直接影响学习。

## 反向传播
:label:`subsec_mdl-backpropagation`

作为数学恒等式，路径之和 :eqref:`eq_mdl-chain-rule-paths` 是完全通用的：它给出了每个计算图上每个导数。但作为字面算法，它却是无望的，因为路径的数量会随深度指数级增长。即使是每个阶段有两个并行节点的简单 $m$ 阶链，从起点到终点也已有 $2^m$ 条路径。幸运的是，这些路径高度重叠，被许多路径共享的任何子乘积只需计算一次。我们因子化共享子乘积的顺序决定了计算成本。

### 前向模式

让我们比较在四输入函数 :eqref:`eq_mdl-multi_func_def` 上两种分组求和的方式，在点 $(w, x, y, z) = (1, 1, -2, 1)$ 处。*前向通道*（forward pass）按拓扑顺序评估节点：$a = 1^2 = 1$，$b = 3^2 = 9$，$u = 10^2 = 100$，$v = (-8)^2 = 64$，以及 $f = 164^2 = 26896$。从这些节点值中我们读出所有局部边导数：

$$
\begin{aligned}
\frac{\partial f}{\partial u} = \frac{\partial f}{\partial v} &= 2(u+v) = 328, \\
\frac{\partial u}{\partial a} = \frac{\partial u}{\partial b} &= 2(a+b) = 20, \\
\frac{\partial v}{\partial a} = 2(a-b) &= -16, \qquad \frac{\partial v}{\partial b} = -2(a-b) = 16, \\
\frac{\partial a}{\partial w} = \frac{\partial a}{\partial x} = \frac{\partial a}{\partial y} = \frac{\partial a}{\partial z} &= 2(w+x+y+z) = 2, \\
\frac{\partial b}{\partial w} = \frac{\partial b}{\partial x} = 2(w+x-y-z) &= 6, \qquad \frac{\partial b}{\partial y} = \frac{\partial b}{\partial z} = -6.
\end{aligned}
$$

每个边导数是一个局部数字，仅由一个节点及其直接父节点计算得出。

要找到 $\mathrm{d}f/\mathrm{d}w$，注意从 $w$ 到 $f$ 的所有四条路径都先经过 $a$ 或 $b$，然后再经过 $u$ 或 $v$。从输入 $w$ 向前通过图分组这些路径给出

$$
\begin{aligned}
\frac{\mathrm{d} f}{\mathrm{d} w} &= \frac{\partial f}{\partial u}\Bigl(\frac{\partial u}{\partial a}\frac{\partial a}{\partial w} + \frac{\partial u}{\partial b}\frac{\partial b}{\partial w}\Bigr) + \frac{\partial f}{\partial v}\Bigl(\frac{\partial v}{\partial a}\frac{\partial a}{\partial w} + \frac{\partial v}{\partial b}\frac{\partial b}{\partial w}\Bigr) \\
&= 328\,(20\cdot 2 + 20 \cdot 6) + 328\,(-16 \cdot 2 + 16 \cdot 6) \\
&= 328 \cdot 224 = 73472.
\end{aligned}
$$

两个括号内的和正是 $\mathrm{d}u/\mathrm{d}w = 160$ 和 $\mathrm{d}v/\mathrm{d}w = 64$，即中间节点对 $w$ 的全导数。以这种方式将一个输入的敏感度向前通过图传播，称为 *前向模式*（forward mode）。我们可以用纯 Python 验证这个计算：

```{.python .input #multivariable-calculus-the-backpropagation-algorithm-1}
w, x, y, z = 1, 1, -2, 1
# Forward pass: node values
a, b = (w + x + y + z)**2, (w + x - y - z)**2
u, v = (a + b)**2, (a - b)**2
f = (u + v)**2
print('a, b, u, v, f =', a, b, u, v, f)

# Edge derivatives
df_du, df_dv = 2*(u + v), 2*(u + v)
du_da, du_db, dv_da, dv_db = 2*(a + b), 2*(a + b), 2*(a - b), -2*(a - b)
da_dw, db_dw = 2*(w + x + y + z), 2*(w + x - y - z)

# Forward mode: push the dependence on w through the graph
du_dw, dv_dw = du_da*da_dw + du_db*db_dw, dv_da*da_dw + dv_db*db_dw
df_dw = df_du*du_dw + df_dv*dv_dw
print('df/dw =', df_dw)
```

前向模式返回 $\mathrm{d}f/\mathrm{d}w = 73472$，但它的任何中间导数都无法用于 $x$、$y$ 或 $z$：$\mathrm{d}u/\mathrm{d}w$ 和 $\mathrm{d}v/\mathrm{d}w$ 都只与 $w$ 相关。因为训练神经网络要求对每个参数求单个标量损失的导数，一次一个输入地计算会让大部分共享结构闲置。

### 伴随与反向通道

补救方法是逆转视角：保持输出不变，而非输入。前向模式固定一个输入并询问每个下游节点如何响应它。现在我们固定单个输出 $f$，并询问它对每个上游节点如何响应。定义节点 $n$ 的 *伴随*（adjoint）$\bar{n}$ 为输出对 $n$ 的全导数 $\mathrm{d}f/\mathrm{d}n$：即所有从 $n$ 到 $f$ 的有向路径上边导数乘积之和。每条路径都必须通过 $n$ 的一个直接子节点 $c$ 离开 $n$，而从 $c$ 到 $f$ 的其余路径之和为 $\bar{c}$。按第一条边对路径和 :eqref:`eq_mdl-chain-rule-paths` 分组，将其变成一个简单的递归：

$$
\bar{f} = 1, \qquad
\bar{n} = \sum_{\text{children } c \text{ of } n} \bar{c}\,\frac{\partial c}{\partial n}.
$$
:eqlabel:`eq_mdl-adjoint`

右边只出现局部边导数和下游节点的伴随。从 $\bar f = 1$ 开始，按逆拓扑顺序访问节点，当我们需要它时，每个子节点的伴随都已经知道。例如，在跳边图 :eqref:`eq_mdl-multi_func_def_2` 上，递归给出 $\bar r = 1$ 和 $\bar p = \bar r \cdot 2p + \bar f \cdot 1 = 7$，与我们前面找到的全导数相符。对我们的四输入图应用同样的扫描得到：

* $\bar{u} = \bar{v} = 328$；
* $\bar{a} = \bar{u}\cdot 20 + \bar{v}\cdot(-16) = 1312$ 与 $\bar{b} = \bar{u}\cdot 20 + \bar{v}\cdot 16 = 11808$；
* $\bar{w} = \bar{x} = \bar{a}\cdot 2 + \bar{b}\cdot 6 = 73472$ 与 $\bar{y} = \bar{z} = \bar{a}\cdot 2 - \bar{b}\cdot 6 = -68224$。

一次 *反向通道*（backward pass）因此一次性产生了对所有四个输入的偏导数（:numref:`fig_mdl-cal-backward-sweep`）。让我们在 Python 中运行这个反向扫描，复用上一单元中的边导数。

![(a) 前向通道记录每个节点值和局部边导数。(b) 反向通道从 $\bar f = 1$ 开始累积伴随，给出 $\bar a = 328\cdot 20 + 328\cdot(-16) = 1312$ 和 $\bar w = 1312\cdot 2 + 11808\cdot 6 = 73472$。](../img/mdl-cal-backward-sweep.svg)
:label:`fig_mdl-cal-backward-sweep`

```{.python .input #multivariable-calculus-the-backpropagation-algorithm-2}
da_dy, db_dy = 2*(w + x + y + z), -2*(w + x - y - z)  # also for x, z
# Backward pass: adjoints from the output toward the inputs
u_bar, v_bar = df_du, df_dv
a_bar = u_bar*du_da + v_bar*dv_da
b_bar = u_bar*du_db + v_bar*dv_db
print(f'adjoints: u {u_bar}, v {v_bar}, a {a_bar}, b {b_bar}')
w_bar = a_bar*da_dw + b_bar*db_dw  # x enters a, b like w
y_bar = a_bar*da_dy + b_bar*db_dy  # z enters a, b like y
print('gradient:', {'w': w_bar, 'x': w_bar, 'y': y_bar, 'z': y_bar})
```

对 $w$ 和 $x$ 的导数相同，对 $y$ 和 $z$ 也是如此，因为 $f$ 对输入的依赖仅通过组合 $w + x$ 和 $y + z$。

一次快速的运算次数统计使优势具体化。前向模式每个输入需要六次乘法（对 $\mathrm{d}u/\mathrm{d}w$、$\mathrm{d}v/\mathrm{d}w$ 和 $\mathrm{d}f/\mathrm{d}w$ 各两次），对所有四个输入总共 $24$ 次。反向通道需要四次乘法来计算 $\bar a$ 和 $\bar b$，然后每个输入再两次，总共 $12$ 次，因为它只遍历图的共享上半部分一次。在玩具图上两倍的优势不大，但差距随输入数量迅速扩大：每个额外输入都会让前向模式多一次完整的图遍历，而反向通道只需两次额外乘法。

### 框架中的反向传播

将伴随从输出传播回输入来计算导数的方法是 *反向传播*（backpropagation） :cite:`Rumelhart.Hinton.Williams.ea.1988`，:numref:`sec_backprop` 将其应用于多层感知机。每个现代自动微分引擎都执行相同的两次通道：它在前向通道中记录中间值（或形成边导数所需的操作），然后在反向通道中累积伴随。让我们在相同的四个输入上，用框架的自动微分来检查我们的手算结果。

```{.python .input #multivariable-calculus-the-backpropagation-algorithm-3}
#@tab mxnet
wxyz = mnp.array([1., 1., -2., 1.])
wxyz.attach_grad()
with autograd.record():
    w, x, y, z = wxyz[0], wxyz[1], wxyz[2], wxyz[3]
    a, b = (w + x + y + z)**2, (w + x - y - z)**2
    u, v = (a + b)**2, (a - b)**2
    f = (u + v)**2
f.backward()  # one backward pass
print(wxyz.grad)
```

```{.python .input #multivariable-calculus-the-backpropagation-algorithm-3}
#@tab pytorch
wxyz = torch.tensor([1., 1., -2., 1.], requires_grad=True)
w, x, y, z = wxyz
a, b = (w + x + y + z)**2, (w + x - y - z)**2
u, v = (a + b)**2, (a - b)**2
f = (u + v)**2
f.backward()  # one backward pass
print(wxyz.grad)
```

```{.python .input #multivariable-calculus-the-backpropagation-algorithm-3}
#@tab tensorflow
wxyz = tf.Variable([1., 1., -2., 1.])
with tf.GradientTape() as t:
    w, x, y, z = tf.unstack(wxyz)
    a, b = (w + x + y + z)**2, (w + x - y - z)**2
    u, v = (a + b)**2, (a - b)**2
    f = (u + v)**2
print(t.gradient(f, wxyz).numpy())  # one backward pass
```

```{.python .input #multivariable-calculus-the-backpropagation-algorithm-3}
#@tab jax
def f_graph(wxyz):
    w, x, y, z = wxyz
    a, b = (w + x + y + z)**2, (w + x - y - z)**2
    u, v = (a + b)**2, (a - b)**2
    return (u + v)**2

print(jax.grad(f_graph)(jnp.array([1., 1., -2., 1.])))  # one backward pass
```

框架返回 $(73472, 73472, -68224, -68224)$，与我们的手算结果相匹配。一致性是精确的而非近似的，因为每个中间数都是低于 $2^{24}$ 的整数，单精度不带舍入误差地表示它。

到目前为止，我们的图中每个节点都是标量，我们可以在信封背面数乘法次数。在真实神经网络中，每一层将向量映射到向量，因此边导数变成矩阵，这些矩阵相乘的顺序比标量乘法的顺序重要得多。我们将在 :numref:`sec_mdl-matrix-calculus` 中迈出这一步。

## Summary

在计算图上，输出对输入的全导数等于所有有向路径上局部边导数乘积之和。节点的伴随，即输出对该节点的全导数，收集了从该节点出发的每条路径。按其第一条出边对路径分组，产生一个递归，从输出向后运行即可在单次通道中计算每个伴随。这种反向累积就是反向传播。向前传播一个输入只计算该输入的导数，这就是为什么对标量损失相对于许多参数求导总是使用反向模式。

## Exercises

1. [code] **两个 tanh 单元的反向通道。** 一个具有一个输入 $x$、两个隐藏单元和一个输出的网络，对目标 $t$ 计算

   $$h_i = \tanh(w_i x + b_i) \quad (i = 1, 2), \qquad f = v_1 h_1 + v_2 h_2, \qquad \ell = \tfrac12 (f - t)^2.$$

   1. 绘制 $\ell$ 的依赖图。用纯 Python 编写一个存储每个中间值的前向通道和一个返回 $\ell$ 对所有六个参数 $w_1, b_1, w_2, b_2, v_1, v_2$ 的偏导数的反向通道。在 $x = 1.5$、$t = 0.5$ 以及 $(w_1, b_1, w_2, b_2, v_1, v_2) = (0.5, 0, -1, 0.2, 1, -0.5)$ 处，与自动微分对照检查。六个偏导数中的每一个都重用哪个中间导数？
   1. 设置 $w_1 = 5$ 和 $x = 2$，保持其他值不变。用纯 Python 反向通道计算 $\partial \ell / \partial w_1$，并从其路径上的边导数乘积解释其大小。将其与自动微分在单精度下返回的值对比，并解释差异。这对预激活值大的单元的训练意味着什么？
   1. 设置 $w_1 = w_2$、$b_1 = b_2$ 和 $v_1 = v_2$。从反向通道表明两个单元接收相同的梯度，所以梯度下降使它们在每一步都保持相同。这对隐藏单元的初始化意味着什么？

1. **残差堆栈中的路径。** ● 在 :numref:`sec_resnet` 的残差网络的一维模型中，标量块计算 $x_{l+1} = x_l + g_l(x_l)$，其中 $l = 0, \ldots, m-1$，$g_l$ 为可微函数。
   1. 使用链式法则将 $\partial x_m / \partial x_0$ 写成 $m$ 个因子的乘积。
   1. 展开乘积，将每个项与依赖图中从 $x_0$ 到 $x_m$ 的一条有向路径对应起来。共有多少条路径？有多少条路径恰好通过 $k$ 个函数 $g_l$？将路径数量与反向通道计算 $\partial x_m / \partial x_0$ 所需的乘法次数对比。
   1. 对于具有 $m = 54$ 个残差块的训练网络，:citet:`Veit.Wilber.Belongie.2016` 发现几乎所有梯度都沿着通过 $5$ 到 $17$ 个块的路径流动。所有路径中，这些路径所占的比例是多少？现在假设每个块的 $g_l'(x_l) = c > 0$。哪个 $c$ 值使通过大约 $11$ 个块的路径对 $\partial x_m / \partial x_0$ 的贡献最大？此时通过 $5$ 到 $17$ 个块的路径承担导数的多大份额？

1. [code] **单精度中的梯度检查。** ● 梯度检查将反向通道与中心差分 $\bigl(f(w + h, x, y, z) - f(w - h, x, y, z)\bigr) / (2h)$ 进行对比。设 $f$ 为 :eqref:`eq_mdl-multi_func_def` 的函数，其在 $(w, x, y, z) = (1, 1, -2, 1)$ 处的精确偏导数为 $\partial f / \partial w = 73472$。
   1. 在 NumPy 中实现 $f$，并在该点对 $h = 10^{-1}, 10^{-2}, \ldots, 10^{-12}$ 分别在 `float64` 和 `float32` 下计算中心差分。对两种精度，将相对误差与 $h$ 在对数-对数轴上绘图，并读出最佳 $h$ 及其各自的最小相对误差。
   1. 中心差分的误差是一个 $h^2$ 级别的截断部分，加上一个 $\varepsilon_{\textrm{mach}} |f| / h$ 级别的舍入部分，其中机器精度 $\varepsilon_{\textrm{mach}}$ 对 `float64` 约为 $2.2 \times 10^{-16}$，对 `float32` 约为 $1.2 \times 10^{-7}$。从 `float64` 到 `float32`，最佳 $h$ 和最小相对误差应各变化多少倍？将预测的因子与图对比。
   1. `float32` 梯度检查可以使用什么相对误差容差而不会拒绝正确的反向通道？为什么梯度检查在双精度下运行？
   1. 为什么 `float32` 估计对于最小的 $h$ 值会变为精确的零？
   :exlabel:`ex_mdl-multivariable-calculus-gradient-check`

[Discussions](https://d2l.discourse.group/t/36877)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §34.3]{.kicker}

The Chain Rule on Computational Graphs<br>**dependency DAGs · edge vs. total derivatives · sum over paths · forward mode · adjoints & backpropagation**
:::
:::

::: {.slide title="Why One Backward Pass Replaces a Million Perturbations"}
[Motivation]{.kicker}

::: {.cols .vc}
::: {.col}
- **Perturbation Bottleneck:** Nudging $N = 10^8$ parameters one by one requires $10^8$ separate forward passes.
- **Shared Downstream Sub-Paths:** Every early parameter's effect travels through the exact same upper layers to reach the scalar loss $f$.
- **Backpropagation as Path Factoring:** Grouping the path-sum chain rule from $f$ backward reuses every downstream derivative across all inputs.
:::

::: {.col .fig .big}
@fig:ch34-calc-graph-sharing
:::
:::
:::

::: {.slide title="Representing a Function as a Computation Graph"}
[Directed Acyclic Graphs]{.kicker}

::: {.cols .vc}
::: {.col}
- **Concrete 4-input integer benchmark:** Four inputs $(w, x, y, z)$ pass through Layer 1 nodes $a = (w + x + y + z)^2$ and $b = (w + x - y - z)^2$, then Layer 2 nodes $u = (a + b)^2$ and $v = (a - b)^2$, to produce scalar output:
  $$f(u, v) = (u + v)^2$$
- **Nodes and directed edges:** Each node stores one intermediate variable, and a directed edge $n \to c$ indicates that node $c$'s defining formula directly takes $n$ as an argument.
- **Exact integer arithmetic:** Squaring keeps all node values and derivatives exact integers so we can verify every step without floating-point rounding.
:::

::: {.col .fig}
![](../img/mdl-cal-chain-net1.svg){width=100%}
:::
:::
:::

::: {.slide title="Propagating a Perturbation Across Parallel Branches"}
[Multivariable Chain Rule]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. Perturb Intermediate Children:** Nudging $a \mapsto a + \epsilon$ shifts $u$ by $\Delta u \approx \epsilon\frac{\partial u}{\partial a}$ and $v$ by $\Delta v \approx \epsilon\frac{\partial v}{\partial a}$.
- **2. Substitute into Linear Model of $f(u, v)$:** $\Delta f \approx \frac{\partial f}{\partial u}\Delta u + \frac{\partial f}{\partial v}\Delta v$.
- **3. Sum Parallel Branches:** $\frac{\mathrm{d}f}{\mathrm{d}a} = \frac{\partial f}{\partial u}\frac{\partial u}{\partial a} + \frac{\partial f}{\partial v}\frac{\partial v}{\partial a}$.
:::

::: {.col .fig .big}
@fig:ch34-calc-parallel-branches
:::
:::
:::

::: {.slide title="Edge Derivatives (∂) vs. Total Derivatives (d)"}
[Notation & Semantics]{.kicker}

::: {.cols .vc}
::: {.col}
- **Edge Derivative $\frac{\partial c}{\partial n}$:** Local partial of child $c$'s formula with respect to parent $n$, holding **all other direct parents of $c$ fixed**.
- **Total Derivative (Adjoint) $\bar{n} = \frac{\mathrm{d}f}{\mathrm{d}n}$:** Total rate of change of final output $f$ when node $n$ is nudged and **all downstream nodes respond** along every directed path $n \to \cdots \to f$.
:::

::: {.col .fig .big}
@fig:ch34-calc-edge-vs-total
:::
:::
:::

::: {.slide title="The General Chain Rule as a Sum Over Paths"}
[Path-Sum Formula]{.kicker}

::: {.cols .vc}
::: {.col}
- **Path-Sum Chain Rule:** $\frac{\mathrm{d}f}{\mathrm{d}x} = \sum_{\text{paths } x \to \cdots \to f} \prod_{(u \to v)} \frac{\partial v}{\partial u}$ (multiply along edges of each path, add across parallel paths).
- **Exponential Blow-Up of Naive Enumeration:** An $m$-stage graph with 2 parallel nodes per stage has $2^m$ paths; dynamic programming (AD) factors shared nodes in $O(|\text{Edges}|)$ time.
:::

::: {.col .fig .big}
@fig:ch34-calc-path-sum-rule
:::
:::
:::

::: {.slide title="Skip Connections and Multi-Path Interference"}
[Worked Example]{.kicker}

::: {.cols .vc}
::: {.col}
- **A 5-node DAG with a skip edge:** Let $p = x + y$, $q = x - y$, $r = p^2$, $s = q^2$, and $f(r, p, s) = r + p + s$.
- **Three paths from $y$ to $f$:** Path $y \to p \to r \to f$ contributes $1 \cdot 2p \cdot 1 = 2p$, the skip edge $y \to p \to f$ contributes $1 \cdot 1 = 1$, and path $y \to q \to s \to f$ contributes $1 \cdot 2q \cdot (-1) = -2q$:
  $$\frac{\mathrm{d}f}{\mathrm{d}y} = 2p + 1 - 2q = 1 + 4y$$
- **At $(x, y) = (1, 2)$ ($p = 3, q = -1$):** The three paths contribute $6 + 1 + 2 = 9 = 1 + 4(2)$.
- **Edge vs. total at node $p$:** The direct skip edge has $\frac{\partial f}{\partial p} = 1$ (holding $r$ fixed), whereas the total derivative is $\frac{\mathrm{d}f}{\mathrm{d}p} = 2p + 1 = 7$.
:::

::: {.col .fig}
![](../img/mdl-cal-chain-net2.svg){width=100%}
:::
:::
:::

::: {.slide title="Architectural Lesson: ResNets and Gates Shape Paths"}
[Deep Learning Connection]{.kicker}

::: {.cols .vc}
::: {.col}
- **Residual Stack ($x_{l+1} = x_l + g_l(x_l)$):** Each block branches into an identity skip edge (slope $1$) and a residual branch (slope $g_l'$), yielding $\frac{\mathrm{d}x_m}{\mathrm{d}x_0} = \prod_{l=0}^{m-1}(1 + g_l'(x_l))$.
- **Path Ensemble ($2^m$ Paths):** Expanding the product gives $\binom{m}{k}$ paths passing through $k$ nonlinear blocks and skipping $m - k$ blocks with unit slope (Veit et al., 2016).
:::

::: {.col .fig .big}
@fig:ch34-calc-resnet-paths
:::
:::
:::

::: {.slide title="Forward Pass and Local Edge Derivatives"}
[Hand Trace: Step 1]{.kicker}

::: {.cols .vc}
::: {.col}
- **Forward Values at $(1, 1, -2, 1)$:** Layer 1 gives $a = 1^2 = 1$ and $b = 3^2 = 9$; Layer 2 gives $u = 10^2 = 100$ and $v = (-8)^2 = 64$; output is $f = 164^2 = 26{,}896$.
- **All 14 Edge Slopes Known Immediately:** Local partials ($\partial a/\partial w = 2$, $\partial b/\partial w = 6$, $\partial u/\partial a = 20$, $\partial v/\partial a = -16$, $\partial f/\partial u = 328$) depend only on each node and its immediate parents.
:::

::: {.col .fig .big}
@fig:ch34-calc-forward-edge-table
:::
:::
:::

::: {.slide title="Forward Mode: Factoring Paths from One Input Outward"}
[Forward Accumulation]{.kicker}

::: {.cols .vc}
::: {.col}
- **Push One Input Sensitivity Forward:** Fixing $w$, we compute $\mathrm{d}a/\mathrm{d}w = 2, \mathrm{d}b/\mathrm{d}w = 6 \implies \mathrm{d}u/\mathrm{d}w = 160, \mathrm{d}v/\mathrm{d}w = 64 \implies \mathrm{d}f/\mathrm{d}w = 328(160 + 64) = 73{,}472$.
- **Why Forward Mode Scales Poorly with $N$:** Intermediate tangents $\mathrm{d}u/\mathrm{d}w$ and $\mathrm{d}v/\mathrm{d}w$ are specific to $w$, requiring $N$ separate sweeps ($4 \times 6 = 24$ mults) for $N$ inputs.
:::

::: {.col .fig .big}
@fig:ch34-calc-forward-mode-trace
:::
:::
:::

::: {.slide title="Executing Forward Mode in Plain Python"}
[Code Verification]{.kicker}

Running the forward pass and pushing the sensitivity to $w$ forward in Python confirms $\mathrm{d}f/\mathrm{d}w = 73472$ at a cost of $6$ multiplications for that single input:

@-multivariable-calculus-the-backpropagation-algorithm-1
:::

::: {.slide title="Executing Forward Mode in Plain Python (cont.)"}
[Code Verification]{.kicker}

@!multivariable-calculus-the-backpropagation-algorithm-1

::: {.d2l-note .warn}
Computing the full gradient over all $4$ inputs by forward mode requires $4 \times 6 = 24$ multiplications ($N$ separate forward sweeps for $N$ inputs).
:::
:::

::: {.slide title="Adjoints and Reverse-Mode Path Factoring"}
[Backward Accumulation]{.kicker}

::: {.cols .vc}
::: {.col}
- **Flip the perspective—fix the output $f$:** Define the **adjoint** $\bar{n} = \frac{\mathrm{d}f}{\mathrm{d}n}$ of node $n$ as the total derivative of the final output $f$ with respect to $n$, seeded at $\bar{f} = 1$.
- **Group paths by their first outgoing edge:** Every path from $n$ to $f$ must step first to some immediate child $c$ of $n$, and the remaining paths from $c$ to $f$ sum to $\bar{c}$:
  $$\bar{n} = \sum_{c \in \mathrm{children}(n)} \bar{c}\,\frac{\partial c}{\partial n}$$
- **One reverse sweep for all inputs:** Visiting nodes in reverse topological order ensures every child adjoint $\bar{c}$ is ready before $\bar{n}$ is computed.
:::

::: {.col .fig}
![](../img/mdl-cal-backward-sweep.svg){width=100%}
:::
:::
:::

::: {.slide title="Tracing the Backward Sweep Across All Nodes"}
[Hand Trace: Step 2]{.kicker}

::: {.cols .vc}
::: {.col}
- **Top-Down Adjoint Recursion ($\bar{n} = \sum_c \bar{c}\frac{\partial c}{\partial n}$):** Seed $\bar{f} = 1 \implies \bar{u} = \bar{v} = 328 \implies \bar{a} = 1{,}312, \bar{b} = 11{,}808$.
- **All 4 Inputs in 12 Multiplications:** $\bar{w} = \bar{x} = 1312(2) + 11808(6) = 73{,}472$ and $\bar{y} = \bar{z} = 1312(2) - 11808(6) = -68{,}224$.
:::

::: {.col .fig .big}
@fig:ch34-calc-backward-mode-trace
:::
:::
:::

::: {.slide title="Executing the Backward Sweep in Plain Python"}
[Code Verification]{.kicker}

Because $\bar{a} = 1312$ and $\bar{b} = 11808$ already summarize the entire upper graph, each additional input costs only $2$ multiplications at the bottom layer:

@multivariable-calculus-the-backpropagation-algorithm-2

::: {.d2l-note}
Symmetry check: $w$ and $x$ enter $a$ and $b$ only through $w + x$, so $\bar{w} = \bar{x} = 73472$; similarly $y$ and $z$ enter only through $y + z$ with a minus sign in $b$, so $\bar{y} = \bar{z} = -68224$.
:::
:::

::: {.slide title="Verifying Hand Adjoints Against Framework Autograd"}
[Framework Execution]{.kicker}

Every modern automatic differentiation engine executes this exact two-phase algorithm—recording values during the forward pass and accumulating adjoints during `backward()`:

@multivariable-calculus-the-backpropagation-algorithm-3

::: {.d2l-note}
The framework returns `[73472., 73472., -68224., -68224.]`, matching our hand calculation bit-for-bit because every integer intermediate is below $2^{24} \approx 1.68 \times 10^7$, the exact integer limit of IEEE 754 `float32`.
:::
:::

::: {.slide title="Practical Pitfall: Gradient Checks in Float32"}
[Numerical Verification]{.kicker}

::: {.cols .vc}
::: {.col}
- **Competing Errors in Central Differences:** Truncation error scales as $O(h^2)$ for large $h$, while subtractive cancellation scales as $O(\varepsilon_{\text{mach}}|f|/h)$ for small $h$, giving optimal $h^\star \propto \varepsilon_{\text{mach}}^{1/3}$ and min error $O(\varepsilon_{\text{mach}}^{2/3})$.
- **Why `float64` Is Mandatory:** `float64` reaches $\sim 10^{-11}$ relative error at $h^\star \approx 10^{-5}$, whereas `float32` stalls at $\sim 10^{-4}$ and underflows $w + h == w$ to zero for $h \le 10^{-8}$.
:::

::: {.col .fig .big}
@fig:ch34-calc-grad-check-precision
:::
:::
:::

::: {.slide title="Concept Check: Chain Rule on Computation Graphs"}
[Review & Practice]{.kicker}

Work out these three questions on computation graphs and adjoints:

1. **Edge vs. total derivative:** In the graph $p = x + y$, $r = p^2$, $f = r + 3p$, what are the edge derivative $\frac{\partial f}{\partial p}$ and the total derivative (adjoint) $\bar{p} = \frac{\mathrm{d}f}{\mathrm{d}p}$ at $p = 4$?
2. **Shared intermediate adjoint:** In a network with two hidden units $h_1, h_2$, prediction $f = v_1 h_1 + v_2 h_2$, and loss $\ell = \tfrac{1}{2}(f - t)^2$, which adjoint is computed once and reused by every weight in the network?
3. **Symmetry Pitfall (Weight Initialization):** If two hidden units $h_1 = \tanh(w_1 x + b_1)$ and $h_2 = \tanh(w_2 x + b_2)$ are initialized identically ($w_1 = w_2$, $b_1 = b_2$, $v_1 = v_2$), what happens to their adjoints $\bar{w}_1, \bar{w}_2$ during backpropagation?

::: {.d2l-note .fragment .fade-up}
**Answers:**

1. The direct edge derivative holding $r$ fixed is $\frac{\partial f}{\partial p} = 3$. The total derivative sums both paths out of $p$: $\bar{p} = \frac{\partial f}{\partial r}\frac{\partial r}{\partial p} + \frac{\partial f}{\partial p} = 1(2p) + 3 = 2(4) + 3 = 11$.
2. Every parameter path to $\ell$ passes through $f$, so the prediction adjoint $\bar{f} = \frac{\mathrm{d}\ell}{\mathrm{d}f} = f - t$ is computed once and shared by all parameters.
3. Because the two paths are symmetric, $\bar{h}_1 = \bar{h}_2$, $\bar{w}_1 = \bar{w}_2$, and $\bar{b}_1 = \bar{b}_2$ at every step, so gradient descent updates both units identically forever. Hidden units must be initialized with random asymmetry.
:::
:::

::: {.slide title="Summary: Computation Graphs & Backpropagation"}
[Key Takeaways]{.kicker}

| Concept / Method | Mathematical Formula | Computational & Architectural Role |
| :--- | :--- | :--- |
| **Edge Derivative ($\partial$)** | $\frac{\partial c}{\partial n}$ (other direct parents of $c$ fixed) | Local sensitivity of a single elementary operation |
| **Total Derivative ($\mathrm{d}$ / $\bar{n}$)** | $\bar{n} = \frac{\mathrm{d}f}{\mathrm{d}n}$ (all downstream nodes respond) | True sensitivity of final output $f$ to intermediate node $n$ |
| **Path-Sum Chain Rule** | $\frac{\mathrm{d}f}{\mathrm{d}x} = \sum_{\text{paths } x \to f} \prod_{(u \to v)} \frac{\partial v}{\partial u}$ | Explains skip-connection gradient highways ($2^m$ paths in ResNets) |
| **Forward-Mode Sweep** | $\dot{n} = \frac{\mathrm{d}n}{\mathrm{d}x_j} = \sum_{p \in \mathrm{parents}(n)} \frac{\partial n}{\partial p}\dot{p}$ | Pushes one input seed forward; requires $N$ sweeps for $N$ parameters |
| **Reverse-Mode (Backprop)** | $\bar{f} = 1$, $\bar{n} = \sum_{c \in \mathrm{children}(n)} \bar{c}\frac{\partial c}{\partial n}$ | Pulls one output seed backward; computes all $N$ gradients in $1$ sweep |
| **Central-Difference Check** | $\frac{f(w+h)-f(w-h)}{2h} = f'(w) + O(h^2) + O(\frac{\varepsilon_{\text{mach}}}{h})$ | Must run in `float64` ($h \approx 10^{-5}$) to avoid `float32` roundoff floor |
:::
