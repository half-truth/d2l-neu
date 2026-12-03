# 自动微分
:label:`sec_mdl-matrix-calculus-autodiff`

在 Basics 部分中，每个梯度都来自框架自动微分引擎的一次调用。上一节展示了该调用在数学上计算的内容：网络的导数是逐层的雅可比乘积，而这些矩阵的相乘顺序决定了代价。然而，真实程序并非一张整齐的矩阵列表；它是一系列加法、乘法和函数调用。框架如何从普通代码中提取这些因子，又如何以廉价顺序相乘它们？

廉价顺序节省多少，在现代网络上不言而喻。考虑一个具有 $10^8$ 个参数并输出单个标量损失 $\ell$ 的模型。每次训练步都需要 $\ell$ 相对于全部 $10^8$ 个参数的导数。直接有限差分方法一次扰动一个参数，重新运行网络，并将 $\ell$ 的变化除以扰动量。这每步需要 $10^8$ 次运行。按每次运行 10 ms 计算，计算单个梯度将耗时 $10^6$ s，将近十二天，而且步长选择仍会引入截断误差和舍入误差。后向传播返回全部 $10^8$ 个导数，精度受限于浮点舍入误差，代价大约为三次前向运行，约 30 ms。本节解释 $10^8$ 这个因子去哪里了。

核心思想出奇地简单：雅可比乘积可以从任一端求值。从输入端开始，每次传递传播一个输入方向向前，因此 $10^8$ 个输入需要 $10^8$ 次传递。从损失端开始，每次传递传播一个输出方向向后，而标量损失只有一个输出。

在 :numref:`sec_autograd` 中，我们学习了如何在深度学习框架中调用两种模式。在这里，我们打开引擎盖。我们将从零开始用几十行 Python 构建前向模式和反向模式，证明它们返回真导数，手动追踪一次后向传递，并测量两种模式的代价。然后，我们将组合两种模式来计算沿某个方向的二阶曲率，以及对求解器解进行求微分而不必对求解器本身求微分。两个要点尤为突出：对程序求 *双数*（dual number）计算会自动得出导数（本节的唯一命题），以及每次扫除的代价仅是一次程序求值的小倍数，其中前向模式每个输入方向需要一次扫除，反向模式每个输出方向需要一次扫除。首次阅读的读者可以将 :numref:`subsec_mdl-composing-products` 留到第二遍阅读。

三个小的运行示例将贯穿讨论：本章的 log-sum-exp $\ell(\mathbf x)=\log\sum_j e^{x_j}$，其梯度是 softmax；前一节的平面映射 $\mathbf f(x,y)=(x+\sin y,\ y+x^2/2)$；以及足以完全手动追踪的多项式表达式 $y=(uv+u)^2$。

本节中我们使用以下导入。

```{.python .input #matrix-calculus-autodiff-imports}
#@tab mxnet
from mxnet import autograd, npx
from mxnet import np as mnp
import numpy as np
npx.set_np()
```

```{.python .input #matrix-calculus-autodiff-imports}
#@tab pytorch
import numpy as np
import torch
```

```{.python .input #matrix-calculus-autodiff-imports}
#@tab tensorflow
import numpy as np
import tensorflow as tf
```

```{.python .input #matrix-calculus-autodiff-imports}
#@tab jax
import numpy as np
import jax
from jax import numpy as jnp
```

## 前向模式与双数
:label:`subsec_mdl-forward-mode`

### 双数

我们希望从单次运行中同时得到程序的值及其导数，无需调节步长，也无需事先写下 $f'$ 的符号公式。技巧是对实数进行一个显著小的扩展。我们添加一个新符号 $\varepsilon$，它非零，但其平方消失：

$$
\varepsilon^2 = 0, \qquad \varepsilon\neq0.
$$
:eqlabel:`eq_mdl-dual-rule`

有了这一条规则，我们就用普通代数规则计算形式为 $a+b\varepsilon$ 的表达式，称为 *双数*（dual numbers）。：numref:`sec_mdl-single_variable_calculus` 中的每个微分规则都通过丢弃二阶项来工作，而将 $\varepsilon^2=0$ 直接构建进运算中。

让我们看看将该规则应用于 $3+\varepsilon$ 会发生什么。平方和立方给出

$$
(3+\varepsilon)^2=9+6\varepsilon+\varepsilon^2=9+6\varepsilon,
\qquad
(3+\varepsilon)^3=(9+6\varepsilon)(3+\varepsilon)=27+27\varepsilon .
$$

看 $\varepsilon$ 的系数：$6$ 和 $27$ 分别是 $x^2$ 和 $x^3$ 在 $x=3$ 处的导数。我们没有调用任何微分规则；导数直接从乘法中落出。对任何乘积都成立。将两个双数相乘并丢弃 $\varepsilon^2$ 项得到

$$
(a+b\varepsilon)(c+d\varepsilon) = ac + (ad+bc)\,\varepsilon.
$$
:eqlabel:`eq_mdl-dual-mul`

如果 $b$ 和 $d$ 分别是两个值为 $a$ 和 $c$ 的量的导数，则 $ad+bc$ 就是它们乘积的导数。双数乘法本身就是乘积规则。

怀疑的读者可能会反对：没有一个数可以非零且平方为零。当然，没有实数可以，但矩阵可以。取 $\varepsilon=\left(\begin{smallmatrix}0&1\\0&0\end{smallmatrix}\right)$。那么 $\varepsilon^2=\mathbf 0$，双数 $a+b\varepsilon$ 变成 $2\times2$ 矩阵 $\left(\begin{smallmatrix}a&b\\0&a\end{smallmatrix}\right)$，普通矩阵乘法 $\left(\begin{smallmatrix}a&b\\0&a\end{smallmatrix}\right)\left(\begin{smallmatrix}c&d\\0&c\end{smallmatrix}\right)=\left(\begin{smallmatrix}ac&ad+bc\\0&ac\end{smallmatrix}\right)$ 重现了 :eqref:`eq_mdl-dual-mul`。双数与 $2\times2$ 矩阵一样具体，正如复数与平面上的旋转和缩放一样具体。

实际程序也会调用 $\sin$、$\exp$、$\log` 等初等函数。对于由其在 $a$ 处的泰勒级数给出的函数 $\varphi$，将 $a+b\varepsilon$ 代入级数，会杀死 $(b\varepsilon)^2$ 及以后的每一项，只留下线性近似：

$$
\varphi(a+b\varepsilon)=\varphi(a)+\varphi'(a)\,b\,\varepsilon .
$$

因此，$e^{a+b\varepsilon}=e^a+e^a b\,\varepsilon$ 和 $\sin(a+b\varepsilon)=\sin a+(\cos a)\,b\,\varepsilon$ 是由代数本身强制要求的。对于仅在 $a$ 处可微而非解析的原语，我们将上述公式作为其对双数作用的定义。在这两种情况下，$\varepsilon$ 部分服从链式法则：参数传入的导数 $b$ 乘以局部导数 $\varphi'(a)$。

**Proposition（双数计算导数）。** *设 $f$ 是由常数、恒等映射、和、积以及原语 $\varphi$（如 $\sin$、$\exp$、$\log`）构建的表达式。假设每个原语在其接收到的参数处可微（对于 $\log`，参数为正）。那么对双数 $x+\varepsilon$ 求同一表达式的值给出*

$$
f(x + \varepsilon) = f(x) + f'(x)\,\varepsilon.
$$
:eqlabel:`eq_mdl-dual-eval`

**Proof.** 我们对表达式进行结构归纳。常数 $c$ 表示为 $c+0\varepsilon`，恒等映射表示为 $x+1\varepsilon$，因此它们的 $\varepsilon$ 部分即为导数 $0$ 和 $1$。现在假设两个子表达式满足 $g(x+\varepsilon)=g(x)+g'(x)\varepsilon$ 和 $h(x+\varepsilon)=h(x)+h'(x)\varepsilon$。它们的和具有 $\varepsilon$ 部分 $g'+h'=(g+h)'`。由 :eqref:`eq_mdl-dual-mul`，它们的积具有 $\varepsilon$ 部分 $g'h+gh'=(gh)'`。最后，将原语 $\varphi` 应用于 $g$ 产生，按照上述规则取 $a=g(x)$ 和 $b=g'(x)$，具有 $\varepsilon$ 部分 $\varphi'(g(x))\,g'(x)=(\varphi\circ g)'(x)`。每种子表达式组合方式都保持该性质，因此整个表达式满足 :eqref:`eq_mdl-dual-eval`。$\blacksquare$

因此，要对程序求微分，我们在 $x+\varepsilon$ 上运行它，并读取输出的 $\varepsilon$ 部分。带有循环和分支的程序也会被自动处理：对于任何固定输入，程序执行一个具体的初等操作序列，这是这种形式的表达式，双数运行对该执行路径求微分（:numref:`subsec_autograd_control_flow` 在框架中演示这一点）。不过请注意，结果是执行路径的导数，只有当所有附近输入都走相同分支时才等于 $f'(x)$。一个若 `x != 0` 返回 `x`，否则返回 `0.0` 的程序计算的是恒等映射，但在 $x=0` 处执行常数分支，双数运行报告斜率 $0`。这就是我们在 :numref:`subsec_mdl-nonsmooth-training` 中遇到的 $\mathrm{ReLU}(x)-\mathrm{ReLU}(-x)` 失败。输入的 $\varepsilon$ 部分，这里为 $1`，称为 *种子*（seed）。从不构建 $f'$ 的符号表达式，也从不选择步长；唯一的误差是浮点舍入。

### 一个前向模式引擎

运算符重载将这套代数直接转化为代码。下面的 `Dual` 类存储一个值 $a$ 及其导数部分 $b`，我们称其为 *切向量*（tangent）并为量 $v` 写作 $\dot v`。它为 `*` 实现 :eqref:`eq_mdl-dual-mul`，并为 `sin`、`exp`、`log` 配备原语规则。一个类计数器 `ops` 统计执行了多少个原语操作，我们将在 :numref:`subsec_mdl-cost-asymmetry` 中用它来衡量代价。

```{.python .input #matrix-calculus-autodiff-dual-numbers}
class Dual:
    """A dual number a + b*eps with eps^2 = 0; b carries the derivative."""
    ops = 0                                         # primitive operations run
    def __init__(self, a, b=0.0):
        self.a, self.b = a, b                       # value, tangent
    def __add__(self, o):
        o = o if isinstance(o, Dual) else Dual(o)
        Dual.ops += 1
        return Dual(self.a + o.a, self.b + o.b)
    __radd__ = __add__
    def __mul__(self, o):
        o = o if isinstance(o, Dual) else Dual(o)
        Dual.ops += 1
        return Dual(self.a * o.a, self.a * o.b + self.b * o.a)   # product rule
    __rmul__ = __mul__
    def sin(self):
        Dual.ops += 1
        return Dual(np.sin(self.a), np.cos(self.a) * self.b)     # chain rule
    def exp(self):
        Dual.ops += 1
        return Dual(np.exp(self.a), np.exp(self.a) * self.b)
    def log(self):
        Dual.ops += 1
        return Dual(np.log(self.a), self.b / self.a)
    def __repr__(self):
        return f'{np.round(self.a, 6)} + {np.round(self.b, 6)} eps'
```

让我们在 $x=1.3` 处对 $f(x)=\sin(x^2)+e^x` 测试 `Dual`，传入 $1.3+\varepsilon`，并将其 $\varepsilon$ 部分与手导数的导数 $f'(x)=2x\cos(x^2)+e^x` 进行比较：

```{.python .input #matrix-calculus-autodiff-dual-eval}
def f(x):
    return (x * x).sin() + x.exp()                  # sin(x^2) + e^x, in dual algebra

x0 = 1.3
out = f(Dual(x0, 1.0))                              # seed the derivative with 1
exact = 2 * x0 * np.cos(x0**2) + np.exp(x0)         # f'(x) by hand
print('dual result :', out)
print('value f(x)  :', np.sin(x0**2) + np.exp(x0))
print("derivative  : dual %.6f  vs  exact %.6f" % (out.b, exact))
```

单次运行同时返回函数值 $4.6622` 和导数 $3.360101`，与解析公式匹配到每个打印的数位。

然而，单变量示例隐藏了前向模式的主要局限。考虑三维输入 $\mathbf x=(1,-0.5,2)` 处的 log-sum-exp，其梯度为 softmax $\partial\ell/\partial x_j=e^{x_j}/\sum_k e^{x_k}=p_j`。前向模式需要多少次传递才能获得完整梯度？对输入 $j$ 种子为 $1` 且所有其他输入种子为 $0`，在输出的 $\varepsilon$ 部分中得到单个偏导数 $\partial\ell/\partial x_j`，除此之外无一。

```{.python .input #mdl-matrix-calculus-autodiff-a-forward-mode-engine-1}
def lse_dual(xs):                                   # log-sum-exp, in dual algebra
    total = 0.0
    for x in xs:
        total = total + x.exp()
    return total.log()

x_lse = [1.0, -0.5, 2.0]
p = np.exp(x_lse) / np.exp(x_lse).sum()             # softmax, the known gradient
for j in range(3):                                  # one pass per input direction
    out = lse_dual([Dual(x, 1.0 if k == j else 0.0) for k, x in enumerate(x_lse)])
    print(f'seed e{j + 1}: value {out.a:.6f}, partial {out.b:.6f}, '
          f'softmax {p[j]:.6f}')
```

需要三次传递。每次传递都重新计算相同的值 $2.371539`，并只恢复一个 softmax 条目：$0.253716`、`0.056612` 或 $0.689672`。更一般地，对 $n$ 个输入求梯度需要 $n$ 次传递。对于开篇的 $10^8` 参数网络，这让我们又回到了每步 $10^8` 次程序运行。前向模式消除了有限差分步长，但没有消除运行次数。

### 向量切向量与雅可比列

现在考虑一个向量值映射 $\mathbf f:\mathbb R^n\to\mathbb R^m`，具有 $m\times n` 雅可比矩阵 $\mathbf J`。一次前向传递计算什么？假设我们以任意方向 $\mathbf v` 对输入进行种子设置，将输入 $j` 设为 $x_j+v_j\varepsilon`。对一维切片 $t\mapsto f_i(\mathbf x+t\mathbf v)` 应用我们的命题表明，输出 $i` 出现为 $f_i(\mathbf x)+(\nabla f_i\cdot\mathbf v)\,\varepsilon`。在所有 $m$ 个输出中收集 $\varepsilon$ 部分，因此产生向量 $\mathbf J\mathbf v`，称为 *雅可比-向量积*（JVP）。当 $\mathbf v` 为第 $j$ 个标准基向量 $\mathbf e_j` 时，JVP 选出 $\mathbf J` 的第 $j$ 列。一次前向传递通过整个映射携带一个输入方向。

让我们在 $(0.5,0.5)` 处的平面映射 $\mathbf f(x,y)=(x+\sin y,\ y+x^2/2)` 上验证这一点。其雅可比矩阵（行 $i` 保存输出 $i` 的偏导数）为

$$
\mathbf J=\begin{pmatrix}1&\cos y\\ x&1\end{pmatrix}
=\begin{pmatrix}1&0.877583\\0.5&1\end{pmatrix}.
$$

先用 $\mathbf e_1` 再用 $\mathbf e_2` 的两次前向传递，恢复其两列。

```{.python .input #matrix-calculus-autodiff-forward-jvp}
def plane_dual(x, y):
    return [x + y.sin(), y + 0.5 * (x * x)]         # (x + sin y, y + x^2/2)

z0 = (0.5, 0.5)
cols = []
for seed in ((1.0, 0.0), (0.0, 1.0)):               # e1, then e2
    out = plane_dual(Dual(z0[0], seed[0]), Dual(z0[1], seed[1]))
    cols.append([out[0].b, out[1].b])               # tangent = J @ seed, a column
J_fwd = np.array(cols).T                            # columns side by side
J_exact = np.array([[1.0, np.cos(0.5)], [0.5, 1.0]])
print('forward-mode J:\n', J_fwd.round(6))
print('matches the analytic Jacobian:', np.allclose(J_fwd, J_exact))
```

注意，`Dual` 中没有任何东西强制切向量必须是标量。如果给 $x` 一个向量切向量 $(1,0)` 且给 $y$ 一个向量切向量 $(0,1)`，则每个操作同时传播两个输入方向，输出 $i` 的切向量变为 $\mathbf J` 的第 $i` 行。单次传递能恢复整个矩阵吗？

```{.python .input #mdl-matrix-calculus-autodiff-vector-tangents-and-jacobian-columns-1}
out = plane_dual(Dual(z0[0], np.array([1.0, 0.0])),     # identity seed:
                 Dual(z0[1], np.array([0.0, 1.0])))     # both directions at once
J_one = np.array([out[0].b, out[1].b])                  # row i = tangent of f_i
print('one-pass J:\n', J_one.round(6))
print('matches the analytic Jacobian:', np.allclose(J_one, J_exact))
```

可以，但节省只是表面的。每个切向量操作现在作用于长度 $n` 的数组，因此单次传递大约进行 $n` 倍的标量传递算术运算。计算传递次数和计算算术运算不是同一回事，我们将在 :numref:`subsec_mdl-cost-asymmetry` 中直接测量算术运算。对于具有 $10^8` 个输入的标量损失，前向模式要么需要 $10^8` 次标量传递，要么一次传递携带长度 $10^8` 的切向量。无论哪种方式，其总工作量都与程序的 $n` 次运行成正比。

## 反向模式与磁带
:label:`subsec_mdl-reverse-mode`

### 一个乘积的两个结合顺序

要消除因子 $n`，我们必须以相反顺序相乘导数链。在 :numref:`sec_mdl-matrix-calculus` 中，我们看到 $K` 步程序 $\mathbf f=\mathbf f_K\circ\cdots\circ\mathbf f_1` 的雅可比矩阵是步骤雅可比矩阵的乘积，

$$
\mathbf J = \mathbf J_K\,\mathbf J_{K-1}\cdots\mathbf J_1,
$$
:eqlabel:`eq_mdl-ad-jacobian-product`

并且这个乘积的括号决定了其代价：对宽度为 1000 的三层，左结合时由行向量左乘需要 $3\times10^6` 次乘法，而右结合需要 $2\times10^9` 次（:numref:`fig_mdl-cal-jacobian-chain-order`）。自动微分引擎从不显式构建这些雅可比矩阵。相反，它通过一个接一个的步骤传播种子向量。前向模式从右侧乘入列方向 $\mathbf v`；反向模式从左侧乘入行向量 $\mathbf u^\top`：

$$
\mathbf J\mathbf v=\mathbf J_K\Bigl(\cdots\bigl(\mathbf J_2(\mathbf J_1\mathbf v)\bigr)\Bigr),
\qquad
\mathbf u^\top\mathbf J=\Bigl(\bigl((\mathbf u^\top\mathbf J_K)\mathbf J_{K-1}\bigr)\cdots\Bigr)\mathbf J_1.
$$
:eqlabel:`eq_mdl-ad-two-orders`

由于种子向量从一开始就存在，每个步骤都是矩阵-向量积，而非矩阵-矩阵积。在左侧，输入方向向前传播以产生 JVP $\mathbf J\mathbf v`。在右侧，输出方向向后传播以产生 *向量-雅可比积*（VJP）$\mathbf u^\top\mathbf J`，即由 $\mathbf u$ 加权的 $\mathbf J` 行的线性组合。设置 $\mathbf u=\mathbf e_i` 提取 $\mathbf J` 的第 $i` 行。

由此对称性产生自动微分的基本代价规则。前向模式每个输入方向需要一次扫除，而反向模式每个输出方向需要一次扫除，每次扫除的代价仅为一次程序求值的小常数倍。对于由 $+,-,\times,\div` 构建的程序，Baur 和 Strassen 证明，计算所有偏导数一起最多需要程序操作次数的固定倍数，介于三到五之间，取决于计算哪些操作 :cite:`Baur.Strassen.1983`。标量损失具有 $1\times n` 雅可比矩阵，即单行，因此以 $1` 种子的一次反向扫除即可一次返回完整梯度。:numref:`fig_mdl-cal-jacobian-shapes` 从矩阵形状的角度说明了此规则。

![雅可比矩阵的形状决定更廉价的模式。标量损失具有 $1\times n` 雅可比矩阵：单行，单 VJP，单后向传递。具有一个输入的映射具有 $m\times 1` 雅可比矩阵：单列，单 JVP，单前向传递。完整 $m\times n` 雅可比矩阵用更廉价模式的 $\min(m,n)` 次传递。](../img/mdl-cal-jacobian-shapes.svg)
:label:`fig_mdl-cal-jacobian-shapes`

两种模式从两端求同一个矩阵积。哪一端获胜仅取决于 $\mathbf J` 的形状：更廉价的模式是其种子数与较短边匹配的那个。具有单个标量输出和数百万或数十亿个参数的神经网络损失，具有最不平衡的雅可比矩阵。

### 磁带

前向模式和反向模式传播根本不同的量。在将输入 $x` 带到输出 $y` 的程序中，中间变量 $v` 的切向量 $\dot v` 测量当输入沿方向 $\dot x` 移动时 $v` 变化的速度。相比之下，:numref:`sec_mdl-chain-rule-graphs` 引入的 *伴随*（adjoint）$\bar v` 是最终输出 $y$ 相对于 $v` 的总导数，对所有从 $v` 到 $y` 的路径求和。切向量仅依赖于 $v` *之前*的步骤，而伴随依赖于 $v` *之后*的步骤。例如，在 $y=v^2` 与 $v=3x` 中，我们有来自下方的 $\dot v=3\dot x` 和来自上方的 $\bar v=2v`。

这种不对称性决定了每种模式如何执行（:numref:`fig_mdl-cal-fwd-vs-rev`）。由于切向量与值同方向移动，前向模式在程序本身的单次传递中完成；`Dual` 从不需要记住过去的中间值。然而，伴随逆着执行方向传播：计算某个节点的伴随需要依赖它的每个节点的伴随，而这些伴随仅在程序到达其输出后才存在。因此，反向模式分为两个阶段。首先，它向前执行程序，同时记录每个初等操作；然后，它反向回放该记录。该记录称为 *磁带*（tape），或 Wengert 列表，以 :citet:`Wengert.1964` 为其引入的用于前向模式的初等操作列表命名；反转列表产生反向模式，由 :citet:`Linnainmaa.1970` 引入。

![链 $x\to a\to b\to\ell` 上的前向模式与反向模式。两种模式都从左到右评估链（灰色）。前向模式（顶部）将切向量 $\dot v` 与值一起携带，每次扫除一个输入方向。反向模式（底部）先运行链，然后从种子 $\bar\ell=1` 将伴随 $\bar v`，即 $\ell` 相对于 $v` 的总导数，向回传递，每次扫除一个输出方向，对于标量损失即整个梯度。](../img/mdl-cal-fwd-vs-rev.svg)
:label:`fig_mdl-cal-fwd-vs-rev`

我们可以用大约四十行 Python 构建一个工作的反向模式引擎。磁带上的每个节点存储其前向值、其父节点和一个小的后向闭包。给定节点自身的伴随 $g`，该闭包将节点的贡献添加到每个父节点的伴随：对于 $c=a+b`，它将 $g` 添加到两个父节点，而对于 $c=ab`，它将 $b\,g` 添加到 $\bar a` 和 $a\,g` 添加到 $\bar b`。函数 `backprop` 对图进行拓扑排序，使每个节点出现在其父节点之后，将输出伴随种子设为 $1`，并按反向顺序调用闭包。就像 `Dual` 一样，类在前向和后向步骤中维护 `ops` 计数器。

```{.python .input #matrix-calculus-autodiff-tape}
class Var:
    """A scalar node on the autodiff tape; .grad accumulates the adjoint."""
    ops = 0                                         # recorded ops + backward steps
    def __init__(self, value, parents=(), backward=lambda g: None):
        self.value = value
        self.grad = 0.0
        self._parents = parents                     # nodes this one depends on
        self._backward = backward                   # pushes adjoint to parents
    def __add__(self, o):
        o = o if isinstance(o, Var) else Var(o)
        Var.ops += 1
        out = Var(self.value + o.value, (self, o))
        def back(g):                                # d(a+b) = 1*g to each parent
            Var.ops += 1
            self.grad += g; o.grad += g
        out._backward = back
        return out
    __radd__ = __add__
    def __mul__(self, o):
        o = o if isinstance(o, Var) else Var(o)
        Var.ops += 1
        out = Var(self.value * o.value, (self, o))
        def back(g):                                # product rule, reversed
            Var.ops += 1
            self.grad += o.value * g; o.grad += self.value * g
        out._backward = back
        return out
    __rmul__ = __mul__

def backprop(node):
    """Topologically sort the tape and replay it backward from `node`."""
    order, seen = [], set()
    def visit(v):
        if v not in seen:
            seen.add(v)
            for p in v._parents:
                visit(p)
            order.append(v)
    visit(node)
    node.grad = 1.0                                 # seed the output adjoint
    for v in reversed(order):
        v._backward(v.grad)
```

虽然 `Var` 仅实现 `+` 和 `*`，但这已足够用于第三个运行示例 $y=(uv+u)^2`。在运行代码之前，让我们在 $u=2`、$v=-3` 手动追踪完整的后向扫除。前向传递记录了三个初等操作：$t=uv=-6`，然后 $r=t+u=-4`，最后 $y=r\cdot r=16`。后向扫除以反向拓扑顺序访问节点，例如 $y,r,t,u,v`，确保每个节点仅在所有依赖它的节点之后处理一次（`backprop` 碰巧先访问 $v` 再访问 $u`，这同样有效）。每个伴随是沿其出边到达的贡献之和，每个贡献将消费者的伴随乘以局部导数：

| node | outgoing edges and their contributions | adjoint |
|----|----|----|
| $y$ | none: the seed | $\bar y=1` |
| $r$ | both arguments of $y=r\cdot r$: $\bar y\,r+\bar y\,r` | $\bar r=-8` |
| $t$ | $r=t+u`: $\bar r\cdot1` | $\bar t=-8` |
| $u$ | $r=t+u` 和 $t=uv`: $\bar r\cdot1+\bar t\cdot v` | $\bar u=-8+24=16` |
| $v$ | $t=uv`: $\bar t\cdot u` | $\bar v=-16` |

对 $y=(uv+u)^2` 的直接微分确认了两个答案：$\partial y/\partial u=2(uv+u)(v+1)=2(-4)(-2)=16` 和 $\partial y/\partial v=2(uv+u)\,u=2(-4)(2)=-16`。请注意，积累在图的两个位置至关重要：$r` 为最终乘积提供两个因子，而 $u` 同时提供 $t` 和 $r`（:numref:`fig_mdl-cal-tape-dag`）。如果用覆盖而非相加，将留下 $\bar r=-4`，即使修复 $\bar r`，也会根据哪个闭包最后运行，将 $\bar u` 留作 $-8$ 或 $24`。由于伴随对所有出边求和（链式法则对路径的求和），每个后向闭包都必须用 `+=` 累积。

![$y=(uv+u)^2` 在 $u=2`、`v=-3` 处的磁带。每个框显示其节点的前向值；橙色标签显示其伴随，即 $y` 相对于该节点的导数。图是一个菱形而非链：$u` 同时提供 $t=uv` 和 $r=t+u`，而 $r` 同时提供 $y=r\cdot r$ 的两个参数，因此 $r` 和 $u` 的伴随是两个贡献之和。](../img/mdl-cal-tape-dag.svg)
:label:`fig_mdl-cal-tape-dag`

用 `Var` 记录同一表达式并运行一次后向扫除，得到：

```{.python .input #mdl-matrix-calculus-autodiff-the-tape-1}
u, v = Var(2.0), Var(-3.0)
r = u * v + u                                       # t = uv, then r = t + u
y = r * r                                           # r feeds both arguments
backprop(y)
print('our tape  : dy/du = %.4f  dy/dv = %.4f' % (u.grad, v.grad))
```

这些与我们手动追踪的 $\bar u` 和 $\bar v` 匹配。生产深度学习框架在张量规模上运行完全相同的算法，并产生相同的两个导数：

```{.python .input #matrix-calculus-autodiff-tape-check}
#@tab pytorch
ut = torch.tensor(2.0, requires_grad=True)
vt = torch.tensor(-3.0, requires_grad=True)
rt = ut * vt + ut
(rt * rt).backward()                                # framework autograd
print('torch     : dy/du = %.4f  dy/dv = %.4f' % (ut.grad, vt.grad))
```

```{.python .input #matrix-calculus-autodiff-tape-check}
#@tab mxnet
um, vm = mnp.array(2.0), mnp.array(-3.0)
um.attach_grad(); vm.attach_grad()
with autograd.record():                             # framework autograd
    rm = um * vm + um
    ym = rm * rm
ym.backward()
print('mxnet     : dy/du = %.4f  dy/dv = %.4f' % (float(um.grad), float(vm.grad)))
```

```{.python .input #matrix-calculus-autodiff-tape-check}
#@tab tensorflow
ut, vt = tf.Variable(2.0), tf.Variable(-3.0)
with tf.GradientTape() as tape:                     # framework autograd
    rt = ut * vt + ut
    yt = rt * rt
du, dv = tape.gradient(yt, [ut, vt])
print('tensorflow: dy/du = %.4f  dy/dv = %.4f' % (float(du), float(dv)))
```

```{.python .input #matrix-calculus-autodiff-tape-check}
#@tab jax
def g(u, v):
    r = u * v + u
    return r * r
du, dv = jax.grad(g, argnums=(0, 1))(2.0, -3.0)     # framework autograd
print('jax       : dy/du = %.4f  dy/dv = %.4f' % (float(du), float(dv)))
```

生产框架与我们的玩具 `Var` 引擎在三个实际方面有所不同，这些不同都不改变底层算法。首先，其节点存储整个张量而非标量，因此每个后向闭包实现整个张量操作的 VJP，例如矩阵乘法的 $\bar{\mathbf X}=\bar{\mathbf Y}\mathbf W^\top` 和 $\bar{\mathbf W}=\mathbf X^\top\bar{\mathbf Y}`（:numref:`subsec_mdl-layer-vjp`）。其次，其原语库要大得多，每个原语都配备手工调制的 VJP 规则。第三，框架以两种方式之一构建计算图。一个 *热切磁带*（eager tape）在程序执行时动态记录操作，就像 `Var` 一样。相比之下，一个 *追踪器*（tracer）在抽象占位符输入上运行程序一次以捕获其操作序列，为每个步骤构建线性化前向模式规则，然后转置并反转序列。两种路径都产生完全相同的后向扫除。应用于神经网络时，这种反向模式扫除就是深度学习所谓的 *后向传播*（backpropagation）:cite:`Rumelhart.Hinton.Williams.ea.1988`。

:begin_tab:`pytorch`
PyTorch 热切记录：每个 `requires_grad=True` 的张量上的操作都向图中添加一个节点，`backward()` 按反向顺序回放这些节点。
:end_tab:

:begin_tab:`mxnet`
MXNet 在 `autograd.record()` 内热切记录，`backward()` 按反向顺序回放记录的图。
:end_tab:

:begin_tab:`tensorflow`
TensorFlow 在 `GradientTape` 上下文中热切记录，`tape.gradient` 按反向顺序回放磁带。
:end_tab:

:begin_tab:`jax`
JAX 是追踪器：`jax.grad` 追踪函数并返回一个执行转置后向扫除的新 Python 函数。
:end_tab:

框架也继承了双数命题的假设：每个原语必须在其接收到的参数处可微。掩盖是实践中该假设最常失效的地方。假设我们对填充向量的实条目求 $\log x_i` 之和，并且一个 `where` 将填充条目设为零。`where` 在两个都已计算的值之间选择，因此 `log` 仍然在填充上运行，这里 $x_2=0`。前向传递不受影响：$-\infty` 被丢弃，损失为 $\log 2\approx0.6931`。然而，在后向扫除中，`where` 将伴随 $0` 发送到被丢弃的分支，而 `log` 的 VJP 将其乘以局部导数 $1/0=\infty`。在浮点算术中，$0\cdot\infty` 不是 $0`，而是 NaN。

```{.python .input #mdl-matrix-calculus-autodiff-the-tape-2}
#@tab pytorch
x = torch.tensor([2.0, 0.0], requires_grad=True)    # x[1] is padding
mask = torch.tensor([True, False])
loss = torch.where(mask, torch.log(x), 0.0).sum()   # sum of log x, real entries
loss.backward()
print('one where   : loss = %.4f, grad =' % loss.item(), x.grad.numpy())
x.grad = None
safe = torch.where(mask, x, 1.0)                    # padding never reaches log
loss = torch.where(mask, torch.log(safe), 0.0).sum()
loss.backward()
print('double where: loss = %.4f, grad =' % loss.item(), x.grad.numpy())
```

```{.python .input #mdl-matrix-calculus-autodiff-the-tape-2}
#@tab mxnet
x = mnp.array([2.0, 0.0])                           # x[1] is padding
mask = mnp.array([True, False])
x.attach_grad()
with autograd.record():
    loss = mnp.where(mask, mnp.log(x), 0.0).sum()   # sum of log x, real entries
loss.backward()
print('one where   : loss = %.4f, grad =' % float(loss), x.grad)
with autograd.record():
    safe = mnp.where(mask, x, 1.0)                  # padding never reaches log
    loss = mnp.where(mask, mnp.log(safe), 0.0).sum()
loss.backward()
print('double where: loss = %.4f, grad =' % float(loss), x.grad)
```

```{.python .input #mdl-matrix-calculus-autodiff-the-tape-2}
#@tab tensorflow
x = tf.Variable([2.0, 0.0])                         # x[1] is padding
mask = tf.constant([True, False])
with tf.GradientTape(persistent=True) as tape:
    one = tf.reduce_sum(tf.where(mask, tf.math.log(x), 0.0))
    safe = tf.where(mask, x, 1.0)                   # padding never reaches log
    two = tf.reduce_sum(tf.where(mask, tf.math.log(safe), 0.0))
g1, g2 = tape.gradient(one, x), tape.gradient(two, x)
print('one where   : loss = %.4f, grad =' % float(one), g1.numpy())
print('double where: loss = %.4f, grad =' % float(two), g2.numpy())
```

```{.python .input #mdl-matrix-calculus-autodiff-the-tape-2}
#@tab jax
x = jnp.array([2.0, 0.0])                           # x[1] is padding
mask = jnp.array([True, False])
def one(x):                                         # sum of log x, real entries
    return jnp.where(mask, jnp.log(x), 0.0).sum()
def two(x):
    safe = jnp.where(mask, x, 1.0)                  # padding never reaches log
    return jnp.where(mask, jnp.log(safe), 0.0).sum()
print('one where   : loss = %.4f, grad =' % one(x), jax.grad(one)(x))
print('double where: loss = %.4f, grad =' % two(x), jax.grad(two)(x))
```

第一行报告梯度 $(0.5, \textrm{NaN})$，尽管损失根本不依赖填充条目，且该处的真导数为 $0`。单个 NaN 不是局部瑕疵：每个 $x_2` 上游的参数都会收到它。第二行展示了标准补救措施，即 *双 where*（double where）。内部 `where` 在原语看到它们之前，将掩盖条目替换为无害值，这里为 $1`，从而永不形成无限局部导数，梯度为 $(0.5, 0)`。将参数远离定义域边缘的钳制起到相同的作用。$\sqrt{x}` 在 $0` 处也存在同样的陷阱，以及将范数计算为 $\sqrt{\sum_i x_i^2` 在 $\mathbf x=\mathbf 0` 处。

### 参数梯度
:label:`subsec_mdl-param-gradients`

到目前为止，雅可比乘积 :eqref:`eq_mdl-ad-jacobian-product` 跟踪了相对于网络输入的导数，而训练需要相对于其权重的导数。幸运的是，权重梯度也来自完全相同的后向扫除，通过层 VJP 规则（:numref:`subsec_mdl-layer-vjp`）。对于线性层 $\mathbf h_k=\mathbf W_k\mathbf h_{k-1}`，其重量矩阵 $\mathbf W_k` 形状为 $d_k\times d_{k-1}`，该规则读作

$$
\nabla_{\mathbf W_k}\ell=\bar{\mathbf h}_k\,\mathbf h_{k-1}^\top,
$$
:eqlabel:`eq_mdl-ad-param-grad`

即从上方到达的伴随与从下方存储的激活的外积。直觉上，一个权重的重要性与其输出对损失的影响程度及其输入激活的大小成正比。对于我们的代价分析，重要的是这条规则需要多少算术运算。

形成外积 $\bar{\mathbf h}_k\,\mathbf h_{k-1}^\top` 需要 $d_kd_{k-1}` 次乘法，与前向矩阵-向量积 $\mathbf W_k\mathbf h_{k-1}` 的计数相同。将伴随向下传递至前一层，$\bar{\mathbf h}_{k-1}^\top=\bar{\mathbf h}_k^\top\mathbf W_k`，又花费 $d_kd_{k-1}` 次乘法。以乘法计算，后向扫除大约花费一次前向传递的两倍，因此一次前向传递加一次后向扫除大约花费三次前向传递，与开篇的 30 ms 数字一致。相比之下，前向模式必须将每个单独的权重视为其自身输入方向，对于单层而言就需要 $d_kd_{k-1}` 次传递。这就是没有框架在前向模式下训练神经网络的原因。

### 两种模式的代价
:label:`subsec_mdl-cost-asymmetry`

因为我们自己构建了两种引擎，所以可以直接测量其操作计数，而不依赖渐近论点。考虑 $n=200` 个输入 $x_j=0.01\,j`（$j=1,\ldots,200`）上的 $f(\mathbf x)=(\sum_j x_j^2)^2`。我们选择仅由 $+$ 和 $\times` 构建的多项式，以便 `Var` 能记录它而无需添加 `exp` 和 `log` 闭包（这些会镜像 `Dual` 的方法）。其梯度为 $\nabla f=4\bigl(\sum_jx_j^2\bigr)\mathbf x`，一次普通求值运行 $2n+1=401` 个原语操作：$n$ 次平方，$n$ 次加法，以及一次最终平方。前向模式显然需要 $200` 次传递，每次 $401` 个操作。在阅读下面的输出之前，暂停并猜测反向模式需要多少个操作。

```{.python .input #mdl-matrix-calculus-autodiff-the-cost-asymmetry-measured}
n = 200
def f(xs):                       # f: R^n -> R, from + and * alone
    total = 0.0
    for x in xs:
        total = total + x * x
    return total * total         # (sum of squares)^2

xs0 = [0.01 * (j + 1) for j in range(n)]
Dual.ops = 0
grad_fwd = [f([Dual(x, 1.0 if k == j else 0.0) for k, x in enumerate(xs0)]).b
            for j in range(n)]   # forward mode: one pass per input direction
Var.ops = 0
xs = [Var(x) for x in xs0]       # reverse mode: one recorded pass...
backprop(f(xs))                  # ...and one backward sweep for all n partials
grad_rev = [x.grad for x in xs]

gap = max(abs(a - b) for a, b in zip(grad_fwd, grad_rev))
print(f'forward mode: {Dual.ops:,} operations ({n} passes of {2 * n + 1})')
print(f'reverse mode: {Var.ops:,} operations (one recorded pass, one sweep)')
print(f'ratio {Dual.ops / Var.ops:.1f}, largest gradient difference {gap:.1e}')
```

前向模式执行了 $80{,}200=n(2n+1)` 个操作，而反向模式仅执行了 $802=2(2n+1)` 个：前向传递中记录了 $401` 个，扫除中的后向闭包有 $401` 个。比率为 $100=n/2`，两个梯度匹配到每个打印的数位。对于这些引擎，传递次数相差因子 $n`，操作计数相差因子 $n/2`；在 $n=10^8` 时，这恢复了开篇的因子，直到相同的小常数。

乍一看，测量到的因子两倍可能似乎与我们引用的因子三倍相矛盾。事实并非如此：`Var.ops` 将每个后向闭包计为单个操作，尽管乘法的闭包本身执行两个乘法。直接计算标量乘法，后向扫除为 $402$ 次，前向传递为 $201$ 次，因此计算值和梯度的总成本仅为单独计算值的三倍，与线性层一样。包括累积伴随的加法，将后向扫除带到 $1204` 个操作，总因子达到四倍，仍远在 Baur–Strassen 界限之内。

反向模式用内存换取速度。磁带必须保留所有 $401` 个记录的中间值，直到后向扫除消耗它们，而前向模式（如同原始程序）仅在其切向量旁保留当前值。

### 梯度检查点
:label:`subsec_mdl-checkpointing`

$T` 步计算将所有 $T` 个中间值保持在内存中，直到后向扫除到达它们。在深度神经网络中，这些值是批次中每个示例每个层的激活值，而激活内存而非算术运算往往限制了批量大小或深度。

最简单的补救措施是将磁带分为每段 $s` 步的片段。在前向传递期间，我们仅保存每 $s` 个值，即 $T/s` 个 *检查点*，并丢弃中间的所有内容。当后向扫除到达一个片段时，它从保存的检查点重新计算该片段的 $s` 步到一个临时磁带上，反向扫除该短磁带，并立即释放它。在任何时刻，内存只保存 $T/s` 个检查点加一个长度 $s` 的活动片段。选择 $s` 以平衡这两项可最小化峰值内存：

$$
M(s)=\frac{T}{s}+s,
\qquad
\min_s M(s)=M(\sqrt T)=2\sqrt T.
$$
:eqlabel:`eq_mdl-ad-checkpoint-memory`

最小值要么来自 $M'(s)=1-T/s^2=0`，要么来自 AM–GM 不等式 $T/s+s\ge2\sqrt T`。峰值内存现在只随计算长度 $T` 的平方根而增长，而非线性增长。由于每个步骤重新计算一次，额外计算仅为一次额外的前向传递。对于 $T=400`，片段长度 $s=1,5,10,20,100,400` 产生峰值内存 $M=401,85,50,40,104,401`，最小值在 $s=20=\sqrt{400}` 处。在 $T=10^4` 时，长度 $s=100` 的片段仅存储 $200` 个值，而不是 $10{,}000` 个 :cite:`Chen.Xu.Zhang.ea.2016`。:numref:`fig_mdl-cal-checkpointing` 说明了此调度。

![$T` 步磁带上的梯度检查点。普通反向模式（顶部）将所有 $T` 个值保留直到后向扫除使用它们。检查点（底部）仅保存每 $s` 个值；当后向扫除到达一个片段时，从其检查点重新计算该片段，然后扫除它。内存为 $T/s+s`，在 $s=\sqrt T` 处为 $2\sqrt T`，代价为一次额外的前向传递。](../img/mdl-cal-checkpointing.svg)
:label:`fig_mdl-cal-checkpointing`

重要的是，检查点改变了时间和内存而不改变梯度，只要重新计算是确定性的：重新计算的中间值将相同，因此结果导数与普通反向模式逐比特匹配。深度学习框架在网络块级别公开这种权衡，仅存储检查块的输入并在后向传播期间重新运行该块。在那里，该前提需要小心。重新运行的块会绘制新的丢弃掩码，除非恢复随机数生成器的状态；批量归一化会第二次更新其运行统计信息，而非确定性 GPU 内核可能不复现第一次运行的位。在每个片段内递归应用相同的想法，将内存推至 $O(\log T)`，代价为 $O(T\log T)` 重新计算。

## 组合雅可比乘积
:label:`subsec_mdl-composing-products`

自动微分提供了我们玩具引擎刚刚构建的两个线性算子：前向模式 JVP $\mathbf J\mathbf v` 和反向模式 VJP $\mathbf u^\top\mathbf J`。一旦两者都作为可组合的原语可用，我们就可以计算方向曲率、通过数值求解器求微分，或在需要时组装完整雅可比矩阵。

:begin_tab:`mxnet`
MXNet 的 autograd 仅提供反向模式 VJP，因此下面的 MXNet 代码绕过缺失的 JVP。
:end_tab:

### 雅可比-向量积与向量-雅可比积
:label:`subsec_mdl-jvp-vjp`

在 :numref:`subsec_autograd_fwd_rev` 中，我们学习了两种产品的框架 API。让我们在 $(0.5,0.5)` 处的平面映射上评估它们，取 $\mathbf v=\mathbf u=(1,2)`。使用我们之前用 `Dual` 计算的雅可比矩阵，我们期望 $\mathbf J\mathbf v=(1+2\cdot0.8776,\ 0.5+2)=(2.7552,\ 2.5)` 和 $\mathbf u^\top\mathbf J=(1+2\cdot0.5,\ 0.8776+2)=(2,\ 2.8776)`，框架调用直接匹配这些值。

```{.python .input #mdl-matrix-calculus-autodiff-jacobian-vector-and-vector-jacobian-products}
#@tab pytorch
def plane(z):                                       # (x + sin y, y + x^2/2)
    return torch.stack([z[0] + torch.sin(z[1]), z[1] + 0.5 * z[0]**2])

z0 = torch.tensor([0.5, 0.5])
v, u = torch.tensor([1.0, 2.0]), torch.tensor([1.0, 2.0])
_, Jv = torch.func.jvp(plane, (z0,), (v,))          # forward mode: J v
_, vjp_fn = torch.func.vjp(plane, z0)               # reverse mode: records once,
uJ, = vjp_fn(u)                                     # then u^T J per seed
J = torch.func.jacrev(plane)(z0)                    # one VJP per row
print('J v   =', Jv.numpy().round(4))
print('u^T J =', uJ.numpy().round(4))
print('J     =', J.numpy().astype(float).round(4).tolist())
```

```{.python .input #mdl-matrix-calculus-autodiff-jacobian-vector-and-vector-jacobian-products}
#@tab mxnet
def plane(z):                                       # (x + sin y, y + x^2/2)
    return mnp.stack([z[0] + mnp.sin(z[1]), z[1] + 0.5 * z[0]**2])

def vjp(u):                                         # one reverse sweep seeded with u
    z = mnp.array([0.5, 0.5])
    z.attach_grad()
    with autograd.record():
        y = plane(z)
    y.backward(u)
    return z.grad

v, u = mnp.array([1.0, 2.0]), mnp.array([1.0, 2.0])
uJ = vjp(u)                                         # reverse mode: u^T J
J = mnp.stack([vjp(mnp.array([1.0, 0.0])),          # one VJP per row
               vjp(mnp.array([0.0, 1.0]))])
Jv = mnp.dot(J, v)                                  # no forward mode: J v from J
print('J v   =', Jv.asnumpy().round(4))
print('u^T J =', uJ.asnumpy().round(4))
print('J     =', J.asnumpy().astype(float).round(4).tolist())
```

```{.python .input #mdl-matrix-calculus-autodiff-jacobian-vector-and-vector-jacobian-products}
#@tab tensorflow
def plane(z):                                       # (x + sin y, y + x^2/2)
    return tf.stack([z[0] + tf.sin(z[1]), z[1] + 0.5 * z[0]**2])

z0 = tf.constant([0.5, 0.5])
v, u = tf.constant([1.0, 2.0]), tf.constant([1.0, 2.0])
with tf.autodiff.ForwardAccumulator(z0, v) as acc:  # forward mode: J v
    y = plane(z0)
Jv = acc.jvp(y)
with tf.GradientTape(persistent=True) as tape:      # reverse mode: one tape
    tape.watch(z0)
    y = plane(z0)
uJ = tape.gradient(y, z0, output_gradients=u)       # u^T J
J = tape.jacobian(y, z0)                            # one VJP per row
print('J v   =', Jv.numpy().round(4))
print('u^T J =', uJ.numpy().round(4))
print('J     =', J.numpy().astype(float).round(4).tolist())
```

```{.python .input #mdl-matrix-calculus-autodiff-jacobian-vector-and-vector-jacobian-products}
#@tab jax
def plane(z):                                       # (x + sin y, y + x^2/2)
    return jnp.stack([z[0] + jnp.sin(z[1]), z[1] + 0.5 * z[0]**2])

z0 = jnp.array([0.5, 0.5])
v, u = jnp.array([1.0, 2.0]), jnp.array([1.0, 2.0])
_, Jv = jax.jvp(plane, (z0,), (v,))                 # forward mode: J v
_, vjp_fn = jax.vjp(plane, z0)                      # reverse mode: records once,
uJ, = vjp_fn(u)                                     # then u^T J per seed
J = jax.jacfwd(plane)(z0)                           # one JVP per column
print('J v   =', np.asarray(Jv).round(4))
print('u^T J =', np.asarray(uJ).round(4))
print('J     =', np.asarray(J, dtype=float).round(4).tolist())
```

:begin_tab:`mxnet`
MXNet 的 autograd 仅支持反向模式。本标签从两个 VJP 构建 $\mathbf J`，每行一个，然后将其乘以 $\mathbf v`；对于 $2\times2` 映射，代价不超过两个 JVP。
:end_tab:

JVP 和 VJP 都花费一次扫除，且仅传播一个向量的导数信息，尽管 VJP 还必须在其磁带上保留前向中间值。组装密集 $m\times n` 雅可比矩阵需要更廉价模式的 $\min(m,n)` 次扫除加上 $mn` 个数字的存储。当 $n` 较小时（如本例中的 $2\times2` 映射），或当算法需要其行列式时（如通过 $|\det\mathbf J|` 转换概率密度的归一化流），物化完整矩阵是正确的选择。

### Hessian–Vector Products
:label:`subsec_mdl-hvp`

对于 $n=10^6` 个参数的模型，Hessian 具有 $10^{12}` 个条目，在 float32 中将占用 4 TB。然而，二阶优化方法很少需要矩阵本身。Newton 方法仅使用 Hessian 来求解 $\mathbf H\mathbf d=-\nabla\ell` 以获取更新步 $\mathbf d`，而 Newton–CG（或截断 Newton）通过共轭梯度法求解该线性系统，该迭代求解器仅通过矩阵-向量积 $\mathbf H\mathbf v` 访问 $\mathbf H` :cite:`Nocedal.Wright.2006,Martens.2010`。能否不形成 $\mathbf H` 即计算 $\mathbf H\mathbf v`？

可以，通过组合反向模式和前向模式。由于 Hessian 是梯度映射 $\nabla\ell` 的雅可比矩阵，乘积 $\mathbf H\mathbf v` 只是梯度的 JVP，即沿 $\mathbf v` 测量梯度变化率的：

$$
\mathbf H\mathbf v
   = \mathbf J_{\nabla \ell}\,\mathbf v
   = \left.\frac{d}{dt}\right|_{t=0}\nabla \ell(\mathbf x + t\mathbf v).
$$
:eqlabel:`eq_mdl-hvp`

一次反向扫除评估 $\nabla\ell`，并对该梯度计算运行一次种子切向量 $\mathbf v` 的前向模式传递，以沿 $\mathbf v` 对其求微分。这种组合称为 *前向-over-反向*（forward over reverse）:cite:`Pearlmutter.1994`。无论维度 $n` 为何，其代价仅为计算单个梯度的小常数倍。

Log-sum-exp 给出了一个带有闭形式答案的干净测试。其梯度是 softmax $\mathbf p`，因此其 Hessian 是 softmax 雅可比矩阵（:numref:`sec_mdl-matrix-calculus`，等价于从 $\mathbf p` 绘制的一热向量 $\mathbf e_J` 的协方差矩阵，其中 $J` 服从 $\mathbf p`）。因此，

$$
\mathbf H=\operatorname{diag}(\mathbf p)-\mathbf p\mathbf p^\top,
\qquad
\mathbf H\mathbf v=\mathbf p\odot\mathbf v-\mathbf p\,(\mathbf p^\top\mathbf v),
$$
:eqlabel:`eq_mdl-ad-lse-hessian`

其中 $\odot` 表示逐元素乘法。评估右侧仅需 $3n` 次乘法，从不构建 $n\times n` 矩阵。在 $\mathbf x=(1,-0.5,2)` 和 $\mathbf v=(1,0.5,-1)` 处，我们有 $\mathbf p=(0.2537,0.0566,0.6897)` 和 $\mathbf p^\top\mathbf v=-0.4077`，这给出

$$
\mathbf H\mathbf v=(0.3571,\ 0.0514,\ -0.4085).
$$

请注意，这是一个真正的检查，不像在二次型 $\tfrac12\mathbf x^\top\mathbf A\mathbf x` 上测试那样。对于二次型，$\mathbf v` 处的梯度恰好等于 $\mathbf H\mathbf v`，因此一个有缺陷的实现仍可能通过；对于 log-sum-exp，$\mathbf H` 随 $\mathbf x` 变化，而 $\mathbf v` 处的梯度 $\operatorname{softmax}(\mathbf v)=(0.574,0.348,0.078)` 与 $\mathbf H\mathbf v` 相差甚远。

当两种模式都可用时，前向-over-反向仅需一行代码。

```{.python .input #mdl-matrix-calculus-autodiff-hessian-vector-products-one-order-up}
#@tab pytorch
x = torch.tensor([1.0, -0.5, 2.0])
v = torch.tensor([1.0, 0.5, -1.0])
lse = lambda x: torch.logsumexp(x, 0)
_, Hv = torch.func.jvp(torch.func.grad(lse), (x,), (v,))  # forward over reverse
p = torch.softmax(x, 0)
print('forward over reverse :', Hv.numpy().round(4))
print('p*v - p (p.v)        :', (p * v - p * (p @ v)).numpy().round(4))
```

```{.python .input #mdl-matrix-calculus-autodiff-hessian-vector-products-one-order-up}
#@tab mxnet
def grad_lse(x):                                    # reverse-mode gradient of lse
    x = x.copy()
    x.attach_grad()
    with autograd.record():
        ell = mnp.log(mnp.exp(x).sum())
    ell.backward()
    return x.grad

x = mnp.array([1.0, -0.5, 2.0], dtype=np.float64)
v = mnp.array([1.0, 0.5, -1.0], dtype=np.float64)
h = 1e-4                                            # directional derivative of
Hv = (grad_lse(x + h * v) - grad_lse(x - h * v)) / (2 * h)   # the gradient
p = mnp.exp(x) / mnp.exp(x).sum()
print('derivative of gradient:', Hv.asnumpy().round(4))
print('p*v - p (p.v)         :', (p * v - p * mnp.dot(p, v)).asnumpy().round(4))
```

```{.python .input #mdl-matrix-calculus-autodiff-hessian-vector-products-one-order-up}
#@tab tensorflow
x = tf.Variable([1.0, -0.5, 2.0])
v = tf.constant([1.0, 0.5, -1.0])
with tf.autodiff.ForwardAccumulator(x, v) as acc:   # forward over ...
    with tf.GradientTape() as tape:                 # ... reverse
        ell = tf.reduce_logsumexp(x)
    g = tape.gradient(ell, x)
Hv = acc.jvp(g)
p = tf.nn.softmax(x)
print('forward over reverse :', Hv.numpy().round(4))
print('p*v - p (p.v)        :', (p * v - p * tf.tensordot(p, v, 1)).numpy().round(4))
```

```{.python .input #mdl-matrix-calculus-autodiff-hessian-vector-products-one-order-up}
#@tab jax
x = jnp.array([1.0, -0.5, 2.0])
v = jnp.array([1.0, 0.5, -1.0])
_, Hv = jax.jvp(jax.grad(jax.nn.logsumexp), (x,), (v,))  # forward over reverse
p = jax.nn.softmax(x)
print('forward over reverse :', np.asarray(Hv).round(4))
print('p*v - p (p.v)        :', np.asarray(p * v - p * (p @ v)).round(4))
```

:begin_tab:`mxnet`
MXNet 缺乏前向模式，且其二阶 autograd 不覆盖 `exp`。本标签因此以 $h=10^{-4}` 在 float64 中以反向模式梯度的中心差分直接评估 :eqref:`eq_mdl-hvp`，与解析公式匹配到大约八位数字。
:end_tab:

计算的乘积与 :eqref:`eq_mdl-ad-lse-hessian` 匹配到完整打印精度，而无需形成 $3\times3` Hessian 矩阵。在练习 :exref:`ex_mdl-matrix-calculus-autodiff-hessian-vector-product` 中，您将直接从我们的 `Dual` 和 `Var` 类构建相同的乘积，并比较前向-over-反向与反向-over-反向。

### 隐式微分
:label:`subsec_mdl-implicit-diff`

并非所有感兴趣的量都来自显式公式。许多量被隐式定义为方程的解，并由迭代求解器计算：递归的不动点、物理系统的平衡，或内层优化问题的极小值器。记录二十次 Newton 迭代在磁带上并通过所有迭代后向传播确实有效，但它存储了每个中间迭代，并对求解器碰巧遵循的特定轨迹求微分。能否仅从定义方程得到导数？

从最简单的情况开始：单个一元方程 $g(x,\theta)=x^2-\theta=0`，其解为 $x^\star=\sqrt\theta`。与其对闭式求微分，不如直接对恒等式 $x^\star(\theta)^2-\theta\equiv0` 关于 $\theta` 求微分。这给出 $2x^\star\,dx^\star/d\theta-1=0`，求解导数得到

$$
\frac{dx^\star}{d\theta}=\frac{1}{2x^\star}=\frac{1}{2\sqrt\theta},
$$

确实是 $\sqrt\theta` 的导数（在 $\theta=4` 处等于 $0.25`）。关键在于，我们从未使用 $x^\star` 的显式公式，仅使用方程 $g(x,\theta)=0` 和解本身的值。

一般结果是 *隐函数定理*（implicit function theorem）:cite:`Rudin.1976`，我们不给出证明。设 $\mathbf g(\mathbf x,\boldsymbol\theta)$ 将 $\mathbb R^d\times\mathbb R^p` 映射到 $\mathbb R^d`，假设 $\mathbf g$ 在解 $(\mathbf x^\star,\boldsymbol\theta)` 附近的 $\mathbf g=\mathbf 0` 处连续可微，并且雅可比矩阵 $\partial\mathbf g/\partial\mathbf x` 在该处可逆。那么，在 $\boldsymbol\theta` 的一个邻域内，解是可微函数 $\mathbf x^\star(\boldsymbol\theta)`。对恒等式 $\mathbf g(\mathbf x^\star(\boldsymbol\theta),\boldsymbol\theta)\equiv\mathbf 0` 应用链式法则，得到 $\frac{\partial\mathbf g}{\partial\mathbf x}\frac{\partial\mathbf x^\star}{\partial\boldsymbol\theta}+\frac{\partial\mathbf g}{\partial\boldsymbol\theta}=\mathbf 0`，因此

$$
\frac{\partial\mathbf x^\star}{\partial\boldsymbol\theta}
   = -\Bigl(\frac{\partial\mathbf g}{\partial\mathbf x}\Bigr)^{\!-1}
     \frac{\partial\mathbf g}{\partial\boldsymbol\theta}.
$$
:eqlabel:`eq_mdl-implicit-grad`

右侧两个雅可比矩阵仅在解 $(\mathbf x^\star,\boldsymbol\theta)` 处求值。计算完整导数矩阵的代价为 $\partial\mathbf g/\partial\mathbf x` 每个参数的一次线性求解，无论求解器进行了多少次迭代。更好的是，以 VJP 形式，它仅需一次线性求解即可处理所有参数：$\mathbf u^\top\partial\mathbf x^\star/\partial\boldsymbol\theta=-\mathbf a^\top\partial\mathbf g/\partial\boldsymbol\theta`，其中伴随向量 $\mathbf a` 解 $(\partial\mathbf g/\partial\mathbf x)^\top\mathbf a=\mathbf u`。

这一原理为机器学习中的几种主要技术提供动力：用于 ODE 求解器的伴随方法（:numref:`sec_mdl-adjoint-method`）、将整个层定义为不动点 $\mathbf z^\star=\mathbf f(\mathbf z^\star,\boldsymbol\theta)` 并通过 :eqref:`eq_mdl-implicit-grad` 对其训练的深度平衡模型 :cite:`Bai.Kolter.Koltun.2019`，以及通过内层极小化进行基于梯度的超参数调整。

让我们在非线性 $2\times2` 系统 $g_1=x_1^2+\theta x_2-2=0` 和 $g_2=x_1x_2+\theta-1=0` 上测试 :eqref:`eq_mdl-implicit-grad`，使用二十步 Newton 求解，并检查隐式梯度与求解器输出的中心差分。

```{.python .input #mdl-matrix-calculus-autodiff-differentiating-through-equations}
# Implicit gradient dx*/dtheta = -(dg/dx)^{-1} dg/dtheta on a 2x2 system,
# checked against a finite difference of the solver output
def g(x, th):                        # g(x, theta) = 0 defines x*(theta)
    return np.array([x[0]**2 + th * x[1] - 2, x[0] * x[1] + th - 1])

def dg_dx(x, th):                    # Jacobian in x, evaluated at (x, th)
    return np.array([[2 * x[0], th], [x[1], x[0]]])

def solve(th):                       # Newton iteration, from a fixed start
    x = np.array([1.0, 1.0])
    for _ in range(20):
        x = x - np.linalg.solve(dg_dx(x, th), g(x, th))
    return x

th, h = 0.3, 1e-6
xs = solve(th)
dg_dth = np.array([xs[1], 1.0])      # dg/dtheta at the solution
implicit = -np.linalg.solve(dg_dx(xs, th), dg_dth)
fd = (solve(th + h) - solve(th - h)) / (2 * h)
print('implicit-function gradient:', implicit.round(8))
print('finite-difference check   :', fd.round(8))
```

两个向量匹配到有限差分的完整精度，且二十次 Newton 迭代均未出现在隐式公式中。由于导数仅取决于 $\mathbf g` 和解 $\mathbf x^\star`，任何收敛至同一根的求解器都产生相同梯度。

与任何定理一样，隐函数定理有两个明确的边界，两者在实践中都易于观察。首先，$\partial\mathbf g/\partial\mathbf x` 在解处必须可逆。在我们的标量示例 $x^2=\theta` 中，在 $\theta=0` 处，$\partial g/\partial x=2x^\star=0`，因此公式除以零，反映了 $\sqrt\theta` 在原点处的垂直切线。其次，公式假设求解器已实际收敛。为了看看未收敛时会出错，让我们在 $x^2=4` 上运行 Newton 方法，从 $x=1` 开始，在 $k=1,2,3` 步时提前停止，比较在未收敛迭代 $\tilde x_k` 处计算的隐式公式 $1/(2\tilde x_k)` 与 $k` 步未展开求解器本身的导数（通过 $\theta` 中心差分估计）。

```{.python .input #mdl-matrix-calculus-autodiff-implicit-differentiation-1}
def newton(theta, k, x=1.0):                        # k Newton steps on x^2 = theta
    for _ in range(k):
        x = x - (x * x - theta) / (2 * x)
    return x

theta, h = 4.0, 1e-6
for k in (1, 2, 3):
    x_k = newton(theta, k)
    unrolled = (newton(theta + h, k) - newton(theta - h, k)) / (2 * h)
    print(f'k={k}: x = {x_k:.5f}, formula {1 / (2 * x_k):.4f}, '
          f'unrolled {unrolled:.4f}, exact 0.25')
```

经过一、两、三步，Newton 方法分别达到 $2.5`、$2.05` 和 $2.00061`。相对于真导数 $0.25`，隐式公式返回 $0.2000`、`0.2439` 和 $0.2499`，而未展开导数给出 $0.5000`、`0.2900` 和 $0.2509`。在收敛前，两者都不准确：隐式公式继承了求解器的残余误差，而未展开导数（对截断迭代路径求微分）在此处偏离更远。补救方法很简单：先让求解器收敛。

一个根本问题仍然悬而未决。自动微分以浮点舍入精度准确计算乘积 $\mathbf J_K\cdots\mathbf J_1`，但它无法改变该乘积的值。跨越多层时，长雅可比乘积仍可能几何地收缩或爆炸（:numref:`sec_mdl-matrix-calculus`），而 $10^{-20}` 的精确梯度与零对训练同样无用。控制梯度消失和爆炸需要仔细的初始化和架构选择，这将从 :numref:`sec_numerical_stability` 开始讨论。

## Summary

程序的导数是其初等步骤的雅可比矩阵乘积，自动微分根据种子向量对该乘积求值，使每一步都是矩阵-向量积而非矩阵-矩阵积。前向模式在双数上运行程序，以每次传递一个输入方向计算一个雅可比-向量积；反向模式在前向传递期间记录磁带并反向回放，以每次扫除一个输出方向计算一个向量-雅可比积。雅可比矩阵的形状决定哪种模式更便宜。由于标量损失只有一个输出，一次反向扫除即可一次得到所有参数梯度，代价约为评估损失的三倍。在 $(\sum_j x_j^2)^2` 且 $n=200` 输入上，反向模式用了 $802` 个操作，而前向模式用了 $80{,}200` 个。磁带的内存随计算长度 $T` 线性增长，梯度检查点将峰值内存降至 $2\sqrt T`，代价为一次额外的前向传递。最后，将前向模式组合到反向模式之上，以单个梯度求值的小常数倍计算 Hessian–向量积；隐函数定理以收敛解的一次线性求解对求解器输出求微分。

## Exercises

1. [code] **双数与复数步。** 取 $\mathbf f(x,y)=(x+\sin y,\ y+x^2/2)` 在 $\mathbf x_0=(0.5,0.5)` 处及其雅可比矩阵的第二列 $\mathbf J\mathbf e_2=(\cos0.5,\ 1)`。中心差分 $(\mathbf f(\mathbf x_0+t\mathbf e_2)-\mathbf f(\mathbf x_0-t\mathbf e_2))/(2t)` 具有来自截断的 $t^2` 阶误差加上来自舍入的 $u/t` 阶误差，其中 $u\approx10^{-16}` 是 float64 单位舍入误差。
    1. 预测最佳步长和最小误差，然后为 $t=10^{-1},10^{-2},\ldots,10^{-12}` 检查该预测（您应该发现接近 $t=10^{-5}` 时约为 $2\times10^{-11}`）。与种子为 $\mathbf e_2` 的一次 `Dual` 传递比较。为什么双数计算中没有步长进入？
    1. 为第一列 $\mathbf J\mathbf e_1` 重复 (a)，并解释为什么中心差分在每个 $t$ 上均精确，仅受舍入误差影响。（提示：$\mathbf f` 在 $x` 中是二次多项式。）
    1. 将 $\varepsilon$ 替换为虚数单位 $i`，给出复数步估计 $\operatorname{Im}\mathbf f(\mathbf x_0+it\mathbf e_2)/t` :cite:`Squire.Trapp.1998`，适用于解析扩展到复数参数的 $\mathbf f`，该函数即如此。将 $\mathbf f(\mathbf x_0+it\mathbf e_2)` 以 $t` 的第三阶展开，并显示估计的误差为 $O(t^2)`。为什么估计不减去两个几乎相等的数？
    1. 使用 NumPy 的复数算术为 $t=10^{-1},10^{-2},\ldots,10^{-20}` 评估复数步估计，并将其误差与 (a) 进行比较。$\varepsilon^2=0` 与 $i^2=-1` 之间的哪个差异导致复数步的 $O(t^2)` 误差？

1. [code] **超参数梯度。** 带有一个每个特征的惩罚 $\lambda_j>0` 的岭回归拟合

   $$\mathbf w^\star(\boldsymbol\lambda)=\operatorname*{argmin}_{\mathbf w}\ \|\mathbf X\mathbf w-\mathbf y\|^2+\sum_{j=1}^d\lambda_jw_j^2$$

   在训练数据 $(\mathbf X,\mathbf y)` 上，其在验证数据 $(\mathbf X_{\text{v}},\mathbf y_{\text{v}})` 上的验证损失为 $V(\boldsymbol\lambda)=\|\mathbf X_{\text{v}}\mathbf w^\star(\boldsymbol\lambda)-\mathbf y_{\text{v}}\|^2`。
    1. 证明 $\mathbf w^\star$ 求解 $\mathbf g(\mathbf w,\boldsymbol\lambda)=(\mathbf X^\top\mathbf X+\operatorname{diag}(\boldsymbol\lambda))\,\mathbf w-\mathbf X^\top\mathbf y=\mathbf 0`，并使用 :eqref:`eq_mdl-implicit-grad` 推导 $\partial\mathbf w^\star/\partial\boldsymbol\lambda`。
    1. 证明 $\nabla_{\boldsymbol\lambda}V=-\mathbf a\odot\mathbf w^\star`，其中 $\mathbf a` 求解一个具有矩阵 $\mathbf X^\top\mathbf X+\operatorname{diag}(\boldsymbol\lambda)$ 的线性系统，并给出其右边。前向路径通过 $\partial\mathbf w^\star/\partial\boldsymbol\lambda` 对 $d$ 个惩罚需要多少个线性求解，而伴随路径需要多少个？
    1. 在随机数据上用 NumPy 实现 $V` 和伴随梯度，包含 50 个训练示例、50 个验证示例和 $d=10` 个特征。将梯度与 $V` 的中心差分进行检查。

    *改编自 Alan Edelman 和 Steven G. Johnson，《机器学习及其以后的矩阵微积分，问题集 2》，MIT 18.S096，IAP 2023，问题 1。*

1. [code] **Hessian–向量积。** ● 函数 $f(\mathbf x)=\bigl(\sum_j x_j^2\bigr)^2` 在 :numref:`subsec_mdl-cost-asymmetry` 中，在具有 $n=200` 的输入 `xs0` 上求值，仅由加法和乘法构建，因此 `Dual` 和 `Var` 均可对其求值。
    1. 推导 $\nabla f` 和 Hessian $\mathbf H`，并以不构建 $\mathbf H` 的形式写出 $\mathbf H\mathbf v`。
    1. 绘制随机方向 $\mathbf v`，将每个输入 $x_j` 包装为 `Var(Dual(x_j, v_j))`，运行 `backprop`。显示得到的伴随的值部分形成 $\nabla f`，而其 $\varepsilon` 部分形成 $\mathbf H\mathbf v`，并将两者与 (a) 和 :numref:`subsec_mdl-hvp` 中对同一 $f` 的 Hessian–向量积进行比较。后向闭包中的哪些操作在双数算术中运行，为什么这使计算在 :eqref:`eq_mdl-hvp` 意义上成为前向-over-反向？
    1. 将磁带嵌套于自身中。将每个输入包装为 `Var(Var(x_j))` 并运行 `backprop`；伴随现在是 `Var` 对象。从它们中形成 $\sum_j(\nabla f)_jv_j`，并在其上运行 `backprop` 以通过反向-over-反向获取 $\mathbf H\mathbf v`。为每种方法计算创建的 `Var` 对象数量（例如，在 `Var.__init__` 中使用计数器），并将两种计数与一次普通梯度的计数进行比较。哪种方法记录了后向传递，这在内存上花费多少？
   :exlabel:`ex_mdl-matrix-calculus-autodiff-hessian-vector-product`

1. [code] **磁带上的检查点。** ● 令 $x_k=x_{k-1}-0.01\,x_{k-1}^2`，其中 $k=1,\ldots,T` 且 $T=400`，$x_0=1`，并对 $x_0` 对 $x_T` 求微分。`Var` 没有减法，因此将每个步骤记录为 `x + (-0.01) * x * x`。
    1. 使用普通 `backprop` 在磁带上记录链，并计算后向扫除开始时磁带保持的节点数。
    1. `backprop` 将输出伴随种子设为 $1`。将其推广以接受任何种子。显示，记录一段从新叶 $x_i` 的 $x_i\mapsto x_j` 并用种子 $\partial x_T/\partial x_j` 从 $x_j` 运行推广的 `backprop`，将返回叶伴随中的 $\partial x_T/\partial x_i`。
    1. 使用 :numref:`fig_mdl-cal-checkpointing` 的片段长度 $s` 步实现检查点调度：一次用浮点数的前向传递存储 $x_0,x_s,x_{2s},\ldots`，随后是一次反向传递，从最后到第一个重新记录一段，并应用 (b)。检查结果是否等于 (a) 的梯度。
    1. 对 $s\in\{1,5,10,20,100,400`，报告存储检查点的数量、最大磁带（以步数计）以及步骤 $x\mapsto x-0.01x^2` 的评估次数（包括第一次前向传递）。验证 :eqref:`eq_mdl-ad-checkpoint-memory` 的内存 $T/s+s`，即 $401,85,50,40,104,401`，以及其最小化器 $s=\sqrt T=20`。对 $T=100` 和 $T=1600` 重复该扫除，对 $T` 的除数 $s\le800` 进行遍历（单个 1600 步片段将超过 `backprop` 中 Python 的默认递归限制）。最小化的 $s` 如何随 $T` 缩放，最佳调度需要多少步评估？

1. [extended] **平衡层。** ●● 深度平衡层 :cite:`Bai.Kolter.Koltun.2019` 输出不动点

   $$\mathbf z^\star=\tanh(\mathbf W\mathbf z^\star+\mathbf c),$$

   其中 $\mathbf c` 取决于层的输入。设损失为 $\ell=\tfrac12\|\mathbf z^\star-\mathbf y\|^2`，并写出 $\mathbf D=\operatorname{diag}\bigl(1-(z^\star_1)^2,\ldots,1-(z^\star_d)^2\bigr)` 作为 $\tanh` 在不动点处的导数。
    1. 证明映射 $\mathbf z\mapsto\tanh(\mathbf W\mathbf z+\mathbf c)` 在 $\|\mathbf W\|_2<1` 时为收缩，因此不动点存在且唯一，并且 $\mathbf I-\mathbf D\mathbf W` 此时可逆。使用 :eqref:`eq_mdl-implicit-grad` 推导 $\nabla_{\mathbf W}\ell`，并证明其等于 $(\mathbf D\mathbf a)(\mathbf z^\star)^\top`，其中伴随 $\mathbf a` 求解 $(\mathbf I-\mathbf D\mathbf W)^\top\mathbf a=\mathbf z^\star-\mathbf y`。
    1. 取 $d=20`，标准正态 $\mathbf G\in\mathbb R^{d\times d}`，$\mathbf S=\mathbf G+\mathbf G^\top`，和 $\mathbf W=\rho\,\mathbf S/\|\mathbf S\|_2`，其中 $\rho\in\{0.5,0.9,0.99`，并从 $\mathcal N(0,0.1^2)` 独立绘制 $\mathbf c` 和 $\mathbf y` 的条目。在 NumPy 中，通过不动点迭代计算 $\mathbf z^\star` 并使用一次线性求解计算 (a) 的梯度。将其部分条目与 $\ell` 的中心差分进行检查。
    1. 未展开微分从 $\mathbf z_0=\mathbf 0` 运行 $K` 次迭代，并对所有迭代进行后向传播。逐次迭代手动实现此后向扫除，每次迭代一个 VJP。绘制对 $K` 的误差，即未展开梯度相对于 (b) 梯度的误差，以及前向误差 $\|\mathbf z_K-\mathbf z^\star\|`。将两种误差的衰减率与 $\mathbf D\mathbf W` 的谱半径进行比较。两种误差的比率随 $K` 的增长如何表现，为什么？每种梯度的内存如何随 $K` 缩放？
    1. 用 $m` 次迭代 $\mathbf a\leftarrow(\mathbf z^\star-\mathbf y)+(\mathbf D\mathbf W)^\top\mathbf a` 从 $\mathbf a=\mathbf 0` 开始替代线性求解，这是一个截断的 Neumann 系列，被 :citet:`Geng.Zhang.Bai.ea.2021` 用作 *幻影梯度*。证明此截断伴随与从 $\mathbf z^\star` 开始通过 $m` 次迭代进行后向传播给出相同梯度。对每个 $\rho` 绘制截断梯度与精确梯度之间的余弦相对于 $m`。$m=1` 的梯度不需要线性求解，是 :citet:`Fung.Heaton.Li.ea.2022` 的雅可比矩阵无后向传播。它仍然是 $\ell` 的下降方向吗？

1. [code] **一次前向传递中的二阶导数。** 添加带有 $\varepsilon^3=0`（但 $\varepsilon^2\neq0`）的 $\varepsilon`，并将 $a+b\varepsilon+c\varepsilon^2` 写为三元组 $(a,b,c)`。
    1. 推导乘积 $(a,b,c)(a',b',c')=(aa',\ ab'+ba',\ ac'+bb'+ca')`，并证明对于解析 $\varphi`，
       $\varphi(a+b\varepsilon+c\varepsilon^2)=\varphi(a)+\varphi'(a)\,b\,\varepsilon+\bigl(\varphi'(a)\,c+\tfrac12\varphi''(a)\,b^2\bigr)\varepsilon^2`。
    1. 实现 `Dual2` 具有 `__add__`、`__mul__`、`sin` 和 `exp`，并在 $(1.3,1,0)` 上评估 $f(x)=\sin(x^2)+e^x`。显示结果为 $(f(1.3),\ f'(1.3),\ \tfrac12f''(1.3))`，并检查 $f''(1.3)\approx-3.2806` 与手导公式 $f''(x)=2\cos x^2-4x^2\sin x^2+e^x`。
    1. 对于 $\ell:\mathbb R^n\to\mathbb R` 且输入由方向 $\mathbf v` 种子设置，$\varepsilon^2` 部分返回什么？（答案：$\tfrac12\mathbf v^\top\mathbf H\mathbf v`，一个数。）极化得到向量 $\mathbf H\mathbf v` 需要多少次此类传递，而与一次前向-over-反向传递相比如何？
    1. 将 $\varepsilon` 写为具有 $\varepsilon^3=\mathbf 0` 的 $3\times3` 矩阵，并通过矩阵乘法验证 (a) 的乘积。

[Discussions](https://d2l.discourse.group/t/36827)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §34.5]{.kicker}

Automatic Differentiation<br>**dual numbers & forward mode · reverse mode & the tape · parameter gradients · checkpointing · HVPs · implicit differentiation**
:::
:::

::: {.slide title="12 Days vs. 30 Milliseconds: The 10⁸-Parameter Gap"}
[Motivation]{.kicker}

::: {.cols .vc}
::: {.col}
- **Finite Differences ($10^8$ Passes):** Nudging $10^8$ parameters one by one at 10 ms/pass takes ~11.6 days per step.
- **Reverse-Mode Autodiff (1 Sweep):** Returns all $10^8$ exact partial derivatives in ~3 forward-pass times (~30 ms).
- **Columns vs. Rows of $\mathbf{J} = \mathbf{J}_K \cdots \mathbf{J}_1$:** Forward mode propagates 1 input column per pass; reverse mode propagates 1 output row.
:::

::: {.col .fig .big}
@fig:ch34-calc-perturbation-vs-ad
:::
:::
:::

::: {.slide title="Dual Numbers: Truncating Taylor Series Algebraically"}
[Forward-Mode Algebra]{.kicker}

::: {.cols .vc}
::: {.col}
- **Dual Arithmetic ($a + b\varepsilon$ with $\varepsilon^2 = 0$):** $(a + b\varepsilon)(c + d\varepsilon) = ac + (ad + bc)\varepsilon$ encodes the product rule automatically.
- **Exact Powers at $x = 3$:** $(3 + \varepsilon)^2 = 9 + 6\varepsilon$ and $(3 + \varepsilon)^3 = 27 + 27\varepsilon$ with zero step-size error.
- **$2 \times 2$ Matrix Isomorphism:** $a + b\varepsilon \leftrightarrow \left(\begin{smallmatrix}a & b \\ 0 & a\end{smallmatrix}\right)$.
:::

::: {.col .fig .big}
@fig:ch34-calc-dual-number-algebra
:::
:::
:::

::: {.slide title="Proving Dual Evaluation Returns Exact Derivatives"}
[Structural Induction]{.kicker}

::: {.cols .vc}
::: {.col}
- **Overloaded Primitives:** Defining $\varphi(a + b\varepsilon) = \varphi(a) + \varphi'(a)b\varepsilon$ ensures $f(x + 1\varepsilon) = f(x) + f'(x)\varepsilon$ for any composed program.
- **Proof by Structural Induction:** Base cases ($c + 0\varepsilon`, $x + 1\varepsilon`) and inductive steps ($+$, $\times`, $\varphi \circ g`) preserve exact derivatives of the executed path, through loops and branches.
:::

::: {.col .fig .big}
@fig:ch34-calc-dual-induction
:::
:::
:::

::: {.slide title="Implementing Dual Numbers via Operator Overloading"}
[Forward-Mode Engine]{.kicker}

In Python, a short `Dual(a, b)` class overloads `+`, `*`, `sin`, `exp`, and `log` to propagate the value `a` and tangent `b` ($\dot{v}$) side by side. Evaluating $f(x) = \sin(x^2) + e^x$ on `Dual(1.3, 1.0)` returns $f(1.3)$ and $f'(1.3) = 2x\cos(x^2) + e^x$ in one call:

@!matrix-calculus-autodiff-dual-eval

::: {.d2l-note}
Both the function value $4.6622$ and the derivative $3.360101$ match the analytic formula to every printed digit, with no step size to tune.
:::
:::

::: {.slide title="Forward Mode on Log-Sum-Exp: One Pass per Input"}
[The O(n) Bottleneck]{.kicker}

::: {.cols .vc}
::: {.col}
- **One Partial Derivative per Run:** Seeding input $j$ with `Dual(x_j, 1.0)` extracts only $\partial\ell/\partial x_j = p_j$, requiring $n$ passes for $n$ inputs.

@!mdl-matrix-calculus-autodiff-a-forward-mode-engine-1
:::

::: {.col .fig}
@fig:ch34-calc-fwd-lse-passes
:::
:::
:::

::: {.slide title="Jacobian-Vector Products (JVPs) and Vector Tangents"}
[Columns vs. Arithmetic]{.kicker}

::: {.cols .vc}
::: {.col}
- **Directional JVP:** Seeding inputs with $\mathbf{x} + \mathbf{v}\varepsilon$ evaluates $\mathbf{f}(\mathbf{x}) + (\mathbf{J}\mathbf{v})\varepsilon$ in one pass.
- **Vector Tangent Illusion:** Passing length-$n$ array tangents $\mathbf{I}_n$ runs in one Python call but performs the same $O(n)$ vector arithmetic at every primitive op.

@!mdl-matrix-calculus-autodiff-vector-tangents-and-jacobian-columns-1
:::

::: {.col .fig}
@fig:ch34-calc-jvp-vector-tangent
:::
:::
:::

::: {.slide title="Two Association Orders: JVP (Right) vs. VJP (Left)"}
[Complexity Rule]{.kicker}

::: {.cols .vc}
::: {.col}
- **Never materialize intermediate Jacobians:** Autodiff engines multiply a seed vector through $\mathbf{J} = \mathbf{J}_K \mathbf{J}_{K-1} \cdots \mathbf{J}_1$ one step at a time, either forward ($\mathbf{J}\mathbf{v} = \mathbf{J}_K(\cdots(\mathbf{J}_1\mathbf{v}))$) or reverse:
  $$\mathbf{u}^\top\mathbf{J} = \bigl((\mathbf{u}^\top\mathbf{J}_K)\mathbf{J}_{K-1}\cdots\bigr)\mathbf{J}_1$$
- **Match the shorter dimension of $\mathbf{J} \in \mathbb{R}^{m \times n}$:**
  - **Forward mode:** $1$ sweep per input direction ($n$ sweeps for full $\mathbf{J}$; ideal when $n \ll m$).
  - **Reverse mode:** $1$ sweep per output direction ($m$ sweeps for full $\mathbf{J}$; for a scalar loss $m = 1$, **one sweep** gives the entire gradient).
:::

::: {.col .fig}
![](../img/mdl-cal-jacobian-shapes.svg){width=100%}
:::
:::
:::

::: {.slide title="Why Reverse Mode Needs a Tape (Wengert List)"}
[Execution Asymmetry]{.kicker}

::: {.cols .vc}
::: {.col}
- **Tangents ($\dot{v}$) vs. Adjoints ($\bar{v}$):**
  - Tangent $\dot{v} = \frac{\mathrm{d}v}{\mathrm{d}x}$ depends only on operations **before** $v$ and flows forward alongside values without storing history.
  - Adjoint $\bar{v} = \frac{\mathrm{d}\ell}{\mathrm{d}v}$ depends on every consumer **after** $v$ ($\bar{v} = \sum_c \bar{c}\frac{\partial c}{\partial n}$) and flows backward against execution.
- **Two-phase execution (Wengert, 1964; Linnainmaa, 1970):** Reverse mode must first run the program forward while recording every operation and intermediate value onto a **tape**, then replay that tape in reverse topological order from $\bar{\ell} = 1$.
:::

::: {.col .fig}
![](../img/mdl-cal-fwd-vs-rev.svg){width=100%}
:::
:::
:::

::: {.slide title="Anatomy of a 40-Line Reverse-Mode Tape Engine"}
[Reverse-Mode Engine]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. DAG Node (`Var`):** Stores `.value`, `.grad` (initialized to `0.0`), `._parents`, and `._backward(g)`.
- **2. Local VJP Closures:** Addition adds `g` to both parents; multiplication multiplies `g` by the *other* parent's forward `.value`.
- **3. Post-Order Topological Sort:** Replaying `reversed(order)` from `node.grad = 1.0` ensures every child adjoint is accumulated before `v._backward(v.grad)` runs.
:::

::: {.col .fig .big}
@fig:ch34-calc-var-tape-anatomy
:::
:::
:::

::: {.slide title="Hand-Tracing a Diamond Tape: Why += Is Mandatory"}
[Multi-Consumer Nodes]{.kicker}

::: {.cols .vc}
::: {.col}
- **Forward tape of $y = (uv + u)^2$ at $(2, -3)$:** Records $t = uv = -6$, $r = t + u = -4$, and $y = r \cdot r = 16$.
- **Reverse sweep from $\bar{y} = 1$:**
  - Node $r$ feeds **both** factors of $y = r \cdot r$, so $\bar{r} = \bar{y}r + \bar{y}r = -4 + (-4) = -8`, and $\bar{t} = \bar{r}(1) = -8`.
  - Input $u$ feeds **both** $r = t+u` and $t = uv`， so $\bar{u} = \bar{r}(1) + \bar{t}(v) = -8 + (-8)(-3) = 16`, while $\bar{v} = \bar{t}(u) = -16`.
- **Why `+=` is essential:** Overwriting with `=` at fan-out nodes $r` and $u` drops parallel paths.
:::

::: {.col .fig}
![](../img/mdl-cal-tape-dag.svg){width=100%}
:::
:::
:::

::: {.slide title="Toy Tape vs. Production Framework Autograd"}
[Code Verification]{.kicker}

Both our 40-line `Var` tape and production framework autograd (which scales `Var` to tensor VJPs) return $\partial y/\partial u = 16$ and $\partial y/\partial v = -16$:

@!mdl-matrix-calculus-autodiff-the-tape-1

@!matrix-calculus-autodiff-tape-check
:::

::: {.slide title="Why Parameter Gradients Cost ~3 Forward Passes"}
[Arithmetic Budget]{.kicker}

::: {.cols .vc}
::: {.col}
- **Three Matrix Products per Layer ($\mathbf{h}_k = \mathbf{W}_k\mathbf{h}_{k-1}$):**
  1. Forward pass: $\mathbf{h}_k = \mathbf{W}_k\mathbf{h}_{k-1}` ($d_k d_{k-1}` mults, saves $\mathbf{h}_{k-1}`).
  2. Weight gradient: $\nabla_{\mathbf{W}_k}\ell = \bar{\mathbf{h}}_k\mathbf{h}_{k-1}^\top` ($d_k d_{k-1}` mults).
  3. Adjoint pushdown: $\bar{\mathbf{h}}_{k-1} = \mathbf{W}_k^\top\bar{\mathbf{h}}_k` ($d_k d_{k-1}` mults).
- **Total Cost:** $3\times$ one forward pass (within the Baur–Strassen $3\text{--}5\times` bound).
:::

::: {.col .fig .big}
@fig:ch34-calc-three-forward-budget
:::
:::
:::

::: {.slide title="Measuring the Operation Count Gap: 80,200 vs. 802"}
[Empirical Benchmark]{.kicker}

::: {.cols .vc}
::: {.col}
- **Benchmark $f(\mathbf{x}) = (\sum_{j=1}^{200} x_j^2)^2` ($2n+1 = 401` Ops):** Forward mode takes $200 \times 401 = 80{,}200` ops; reverse mode takes $2 \times 401 = 802` ops ($100\times` speedup).

@!mdl-matrix-calculus-autodiff-the-cost-asymmetry-measured
:::

::: {.col .fig}
@fig:ch34-calc-ops-count-gap
:::
:::
:::

::: {.slide title="The Memory Bottleneck and Activation Checkpointing"}
[Memory-Compute Trade-off]{.kicker}

::: {.cols .vc}
::: {.col}
- **Why reverse mode is memory-bound:** A $T`-step computation stores all $T` intermediate activations on the tape until the backward sweep consumes them.
- **Checkpointing every $s`-th step (Chen et al., 2016):** Save only $T/s` checkpoints during the forward pass; during the backward sweep, recompute each length-$s` segment from its checkpoint onto a local tape of size $s`.
- **Optimal segment length $s^\star = \sqrt{T`:** Peak memory is
  $$M(s) = \frac{T}{s} + s \ge 2\sqrt{T}$$
  At $T = 400` ($s^\star = 20`), peak memory drops $10\times` ($401 \to 40`) for just **one extra forward pass**.
:::

::: {.col .fig}
![](../img/mdl-cal-checkpointing.svg){width=100%}
:::
:::
:::

::: {.slide title="Composable Primitives: JVP and VJP in Frameworks" only="pytorch,tensorflow,jax"}
[Framework APIs]{.kicker}

Modern frameworks expose both linear operators, forward-mode `jvp` ($\mathbf{J}\mathbf{v}$) and reverse-mode `vjp` ($\mathbf{u}^\top\mathbf{J}$), as composable higher-order transformations. On $\mathbf{f}(x, y) = (x + \sin y,\ y + x^2/2)^\top` at $(0.5, 0.5)^\top` with $\mathbf{v} = \mathbf{u} = (1, 2)^\top`:

@!mdl-matrix-calculus-autodiff-jacobian-vector-and-vector-jacobian-products

::: {.d2l-note}
Both $\mathbf{J}\mathbf{v} = (2.7552, 2.5)^\top` and $\mathbf{u}^\top\mathbf{J} = (2.0, 2.8776)` require only a single sweep and never allocate an $m \times n` matrix. Materialize the dense Jacobian $\mathbf{J}$ only when $\min(m, n)` is small or when $\det \mathbf{J}` is needed (e.g., normalizing flows).
:::
:::

::: {.slide title="Composable Primitives: JVP and VJP in Frameworks" only="mxnet"}
[Framework APIs]{.kicker}

Forward mode gives $\mathbf{J}\mathbf{v}` and reverse mode gives $\mathbf{u}^\top\mathbf{J}$。 On $\mathbf{f}(x, y) = (x + \sin y,\ y + x^2/2)^\top` at $(0.5, 0.5)^\top` with $\mathbf{v} = \mathbf{u} = (1, 2)^\top`:

@!mdl-matrix-calculus-autodiff-jacobian-vector-and-vector-jacobian-products

::: {.d2l-note}
MXNet's autograd supports reverse mode only. This tab builds $\mathbf{J}$ from two VJPs, one per row, and then multiplies it by $\mathbf{v}`； on a $2\times2` map that costs no more than two JVPs. Materialize the dense Jacobian $\mathbf{J}$ only when $\min(m, n)` is small or when $\det \mathbf{J}` is needed (e.g., normalizing flows).
:::
:::

::: {.slide title="Hessian-Vector Products (HVPs) Without Forming H"}
[Second-Order Autodiff]{.kicker}

::: {.cols .vc}
::: {.col}
- **Avoiding the 4 TB Hessian ($n = 10^6$):** Second-order methods only need $\mathbf{H}\mathbf{v} = \mathbf{J}_{\nabla\ell}(\mathbf{x})\mathbf{v} = \left.\frac{d}{dt}\nabla\ell(\mathbf{x} + t\mathbf{v})\right|_{t=0}$.
- **Pearlmutter's Forward-Over-Reverse Trick:** Running one forward-mode JVP (seeded with tangent $\mathbf{v}$) through the reverse-mode gradient computes $\mathbf{H}\mathbf{v}$ in $O(n)` time and memory without recording a second tape.
:::

::: {.col .fig .big}
@fig:ch34-calc-pearlmutter-hvp
:::
:::
:::

::: {.slide title="Verifying Forward-Over-Reverse HVP on Log-Sum-Exp" only="pytorch,tensorflow,jax"}
[Closed-Form Check]{.kicker}

For log-sum-exp $\ell(\mathbf{x}) = \log\sum_j e^{x_j}`， the gradient is $\mathbf{p} = \operatorname{softmax}(\mathbf{x})` and the Hessian is $\mathbf{H} = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top`， so $\mathbf{H}\mathbf{v} = \mathbf{p} \odot \mathbf{v} - \mathbf{p}(\mathbf{p}^\top\mathbf{v})$ in $3n` scalar multiplications:

@!mdl-matrix-calculus-autodiff-hessian-vector-products-one-order-up

::: {.d2l-note}
At $\mathbf{x} = (1, -0.5, 2)^\top` and $\mathbf{v} = (1, 0.5, -1)^\top`， forward-over-reverse returns $(0.3571, 0.0514, -0.4085)^\top`， matching $\mathbf{p}\odot\mathbf{v} - \mathbf{p}(\mathbf{p}^\top\mathbf{v})$ to every digit without building a $3 \times 3` matrix.
:::
:::

::: {.slide title="Verifying the HVP on Log-Sum-Exp" only="mxnet"}
[Closed-Form Check]{.kicker}

For log-sum-exp $\ell(\mathbf{x}) = \log\sum_j e^{x_j}`， the gradient is $\mathbf{p} = \operatorname{softmax}(\mathbf{x})` and the Hessian is $\mathbf{H} = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top`， so $\mathbf{H}\mathbf{v} = \mathbf{p} \odot \mathbf{v} - \mathbf{p}(\mathbf{p}^\top\mathbf{v})$ in $3n` scalar multiplications:

@!mdl-matrix-calculus-autodiff-hessian-vector-products-one-order-up

::: {.d2l-note}
MXNet lacks forward mode, and its second-order autograd does not cover `exp`。 This tab therefore evaluates $\mathbf{H}\mathbf{v}$ as a central difference of the reverse-mode gradient with step $h=10^{-4}` in float64： at $\mathbf{x} = (1, -0.5, 2)^\top` and $\mathbf{v} = (1, 0.5, -1)^\top` it returns $(0.3571, 0.0514, -0.4085)^\top`， matching $\mathbf{p}\odot\mathbf{v} - \mathbf{p}(\mathbf{p}^\top\mathbf{v})$ without building a $3 \times 3` matrix.
:::
:::

::: {.slide title="Implicit Differentiation Through Iterative Solvers"}
[Implicit Function Theorem]{.kicker}

::: {.cols .vc}
::: {.col}
- **Equilibrium Layers ($\mathbf{g}(\mathbf{x}^\star, \boldsymbol{\theta}) = \mathbf{0}$):** Differentiating at the root gives $\frac{\partial\mathbf{x}^\star}{\partial\boldsymbol{\theta}} = -\bigl(\frac{\partial\mathbf{g}}{\partial\mathbf{x}}\bigr)^{-1}\frac{\partial\mathbf{g}}{\partial\boldsymbol{\theta}}$ with $O(1)` memory (no unrolled solver tape).
- **One Adjoint Linear Solve:** Solve $\bigl(\frac{\partial\mathbf{g}}{\partial\mathbf{x}}\bigr)^\top\mathbf{a} = \mathbf{u}$ once for $\mathbf{a} \in \mathbb{R}^d`， then form $\mathbf{u}^\top\frac{\partial\mathbf{x}^\star}{\partial\boldsymbol{\theta}} = -\mathbf{a}^\top\frac{\partial\mathbf{g}}{\partial\boldsymbol{\theta}}$.
:::

::: {.col .fig .big}
@fig:ch34-calc-implicit-diff-solve
:::
:::
:::

::: {.slide title="Implicit Gradient vs. Unrolling 20 Newton Steps"}
[Solver-Independent Gradients]{.kicker}

On the nonlinear $2 \times 2` system $g_1(x, \theta) = x_1^2 + \theta x_2 - 2 = 0`， $g_2(x, \theta) = x_1 x_2 + \theta - 1 = 0` at $\theta = 0.3`， solving $-\bigl(\frac{\partial \mathbf{g}}{\partial \mathbf{x}}\bigr)^{-1}\frac{\partial \mathbf{g}}{\partial \theta}$ once at the converged root $\mathbf{x}^\star$ matches central differences of the 20-step Newton solver to 8 digits：

@!mdl-matrix-calculus-autodiff-differentiating-through-equations

::: {.d2l-note}
Memory cost is $O(1)` in the number of solver steps $K`， and any solver (Newton, Anderson acceleration, fixed-point iteration) that reaches $\mathbf{x}^\star` yields the exact same implicit gradient.
:::
:::

::: {.slide title="Two Failure Modes of Implicit Differentiation"}
[Boundary Conditions]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. Singular Jacobian ($\partial g/\partial x = 0$):** At $\theta = 0` on $x^2 - \theta = 0`， $1/(2x^\star)$ divides by zero.
- **2. Unconverged Solver ($\tilde{x}_k \not\to x^\star$):** At $k = 1` on $\theta = 4`， both implicit ($0.20`) and unrolled ($0.50`) miss $0.25` until $k \ge 3`.

@!mdl-matrix-calculus-autodiff-implicit-differentiation-1
:::

::: {.col .fig}
@fig:ch34-calc-implicit-failures
:::
:::
:::

::: {.slide title="What Autodiff Cannot Fix: Ill-Conditioned Products"}
[Architectural Outlook]{.kicker}

::: {.cols .vc}
::: {.col}
- **Exact Evaluation of a Vanishing Number:** If 50 layers each shrink activations by $0.5\times`， reverse-mode AD computes $0.5^{50} \approx 8.9 \times 10^{-16}` rapidly and accurately， yet training stalls.
- **Architectural Remedies:** Keeping singular values of $\mathbf{J}_K \cdots \mathbf{J}_1$ near $1` requires Xavier/He initialization, LayerNorm/BatchNorm, and residual skip connections.
:::

::: {.col .fig .big}
@fig:ch34-calc-autodiff-vs-conditioning
:::
:::
:::

::: {.slide title="Concept Check: Automatic Differentiation"}
[Review & Practice]{.kicker}

Test your grasp of forward vs. reverse mode, checkpointing, and implicit differentiation:

1. **Choosing the cheaper mode:** Suppose an encoder $\mathbf{f} : \mathbb{R}^{3} \to \mathbb{R}^{1000}` maps 3 camera pose parameters to a 1000-pixel rendered column, and we need its full $1000 \times 3` Jacobian $\mathbf{J`}. How many sweeps does forward mode need vs. reverse mode?
2. **Activation checkpointing budget:** A deep recurrent network unrolls for $T = 10{,}000` time steps. How many intermediate states must plain reverse mode store, and what is the minimum peak memory $2\sqrt{T` achieved by optimal single-level checkpointing?
3. **Adjoint implicit solve:** In ridge regression $\mathbf{w}^\star(\boldsymbol{\lambda})` with $d = 5000` regularization penalties $\lambda_j`， computing $\partial\mathbf{w}^\star/\partial\boldsymbol{\lambda}` directly requires $5000` linear solves. How many linear solves does the VJP adjoint route require to compute the gradient of scalar validation loss $V(\mathbf{w}^\star(\boldsymbol{\lambda}))` with respect to all $5000` penalties?
:::

::: {.slide title="Concept Check: Automatic Differentiation (cont.)"}
[Review & Practice]{.kicker}

::: {.d2l-note}
**Answers:**

1. Here $n = 3 \ll m = 1000`： **forward mode needs only $3` JVP sweeps** (one per input column $\mathbf{e}_1, \mathbf{e}_2, \mathbf{e}_3` with zero tape memory)， whereas reverse mode would require $1000` VJP sweeps.
2. Plain reverse mode stores all $10{,}000` states； checkpointing every $s^\star = \sqrt{10{,}000} = 100` steps holds at most $T/s + s = 100 + 100 = 200` states in memory (a **$50\times` memory reduction** for one extra forward pass).
3. **Just $1` linear solve：** solving $(\partial\mathbf{g}/\partial\mathbf{w})^\top \mathbf{a} = \nabla_{\mathbf{w}} V$ once for the adjoint vector $\mathbf{a} \in \mathbb{R}^{5000}` yields all $5000` hyperparameter derivatives via $-\mathbf{a}^\top(\partial\mathbf{g}/\partial\boldsymbol{\lambda})$.
:::
:::

::: {.slide title="Summary: Automatic Differentiation Modes & Costs"}
[Key Takeaways]{.kicker}

| Method / Technique | Mathematical Mechanism | Complexity & Memory Profile |
| :--- | :--- | :--- |
| **Forward Mode (JVP)** | Dual numbers $f(\mathbf{x}+\mathbf{v}\varepsilon) = f(\mathbf{x}) + (\mathbf{J}\mathbf{v})\varepsilon` ($\varepsilon^2=0$) | $1` pass per input seed ($n` passes for $\mathbb{R}^n \to \mathbb{R}^m`); $O(1)` extra memory |
| **Reverse Mode (VJP)** | Forward tape + reverse sweep $\bar{n} = \sum_c \bar{c}\frac{\partial c}{\partial n}$ | $1` sweep per output seed ($1` sweep for scalar loss, $\sim 3\times` fwd FLOPs); $O(T)` tape memory |
| **Layer Weight Gradient** | $\nabla_{\mathbf{W}_k}\ell = \bar{\mathbf{h}}_k \mathbf{h}_{k-1}^\top`, $\bar{\mathbf{h}}_{k-1} = \mathbf{W}_k^\top \bar{\mathbf{h}}_k` | $2 d_k d_{k-1}` backward mults vs. $1 d_k d_{k-1}` forward mults |
| **Gradient Checkpointing** | Save every $s`-th step； recompute length-$s` segments | Cuts tape memory from $T` to $T/s + s = 2\sqrt{T` at $s = \sqrt{T` (+1 fwd pass) |
| **Forward-Over-Reverse HVP** | $\mathbf{H}\mathbf{v} = \mathbf{J}_{\nabla\ell}\mathbf{v} = \frac{d}{dt}\nabla\ell(\mathbf{x}+t\mathbf{v})\big|_{t=0}` | Exact Hessian–vector product in $O(1)` sweeps without $O(n^2)` Hessian storage |
| **Implicit Differentiation** | $\mathbf{g}(\mathbf{x}^\star, \boldsymbol{\theta})=\mathbf{0}` $\Rightarrow$ $(\frac{\partial\mathbf{g}}{\partial\mathbf{x}})^\top\mathbf{a} = \mathbf{u}`, $\nabla_{\boldsymbol{\theta}}\ell = -\mathbf{a}^\top\frac{\partial\mathbf{g}}{\partial\boldsymbol{\theta}}$ | Differentiates converged roots in $1` linear solve & $O(1)` memory |
:::
