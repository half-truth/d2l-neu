# 矩阵微积分
:label:`sec_mdl-matrix-calculus`

在上两节中，我们将损失视作标量变量的函数。在 :numref:`sec_mdl-multivariable_calculus` 中我们将其梯度组织为偏导数列，并在 :numref:`sec_mdl-chain-rule-graphs` 中通过对每节点只有一个数值的计算图进行一次后向传递来计算这一列。然而，神经网络并非用标量编写：每一层将向量映射到向量，其权重构成矩阵。损失对向量或矩阵的导数是什么，又如何一次计算整个层？

小到足以手算的网络展示了所需内容。考虑一个具有两个输入、两个 ReLU 隐藏单元和一个输出的网络，

$$
g(\mathbf x)=\mathbf w_2^\top\boldsymbol\varphi(\mathbf W_1\mathbf x+\mathbf b),\qquad
\mathbf W_1=\begin{pmatrix}1&2\\3&-1\end{pmatrix},\quad
\mathbf b=\begin{pmatrix}0\\-4\end{pmatrix},\quad
\mathbf w_2=\begin{pmatrix}2\\-1\end{pmatrix},
$$

其中 $\boldsymbol\varphi$ 对每个元素应用 $\max(0,\cdot)$。在 $\mathbf x=(1,1)$ 处，预激活为 $\mathbf W_1\mathbf x+\mathbf b=(3,-2)$，所以第二个隐藏单元关闭，隐藏向量为 $(3,0)$，输出为 $g=6$。一次训练步对这个输出提出三个问题。第一，如果输入移动一个小量 $\boldsymbol\delta$，输出将变化 $2\delta_1+4\delta_2$，这是一个两元素的行向量，等于列梯度的转置。第二，如果重量矩阵移动 $\Delta\mathbf W_1$，输出将变化 $2\,\Delta W_{11}+2\,\Delta W_{12}$，而第二行完全没有贡献，所以相对于矩阵的导数本身就是一个矩阵，$\left(\begin{smallmatrix}2&2\\0&0\end{smallmatrix}\right)$。第三，隐藏层 $\mathbf x\mapsto\boldsymbol\varphi(\mathbf W_1\mathbf x+\mathbf b)$ 将向量映射到向量。既不是标量斜坡也不是梯度向量能描述其导数，然而输出仅通过该层依赖于 $\mathbf W_1$。

这样的导数出人意料地容易手算错误。如果在平方重量矩阵上漏掉一个转置，尺寸仍然匹配，不会报错，训练只会偏离方向。矩阵导数参考表包含数百个条目，然而查表很少能防止这种疏忽。

本节用一个对象和一个原则回答所有三个问题。向量值映射的导数是一个矩阵，即 *雅可比矩阵*（Jacobian），定义为该映射的最佳线性近似。复合映射相乘它们的雅可比矩阵，所以网络的导数变成一系列矩阵的乘积，每层一个。每一层需要的每个梯度（线性和二次型、最小二乘、矩阵乘积和 softmax）都遵循同一方法：写下函数的一阶变化，并将梯度读作其系数。该方法也产生了 :numref:`sec_backprop` 中每层的后向传递，以及 :numref:`subsec_softmax_and_derivatives` 中分类器梯度 $\mathbf p-\mathbf y$。

值得记住的三个结果是：雅可比矩阵的乘积 :eqref:`eq_mdl-jacobian-product`、梯度始终与其变量形状相同的规则，以及矩阵乘积的后向规则 :eqref:`eq_mdl-matmul-vjp`。第一次阅读时可以跳过链式法则的证明，但不能跳过微分方法（:numref:`subsec_mdl-differential-method`），因为接下来的所有内容都依赖于它。

本节中我们使用以下导入。

```{.python .input #mdl-matrix-calculus-matrix-calculus}
#@tab mxnet
from mxnet import autograd, npx
from mxnet import np as mnp
import numpy as np
npx.set_np()
```

```{.python .input #mdl-matrix-calculus-matrix-calculus}
#@tab pytorch
import numpy as np
import torch
```

```{.python .input #mdl-matrix-calculus-matrix-calculus}
#@tab tensorflow
import numpy as np
import tensorflow as tf
```

```{.python .input #mdl-matrix-calculus-matrix-calculus}
#@tab jax
import numpy as np
import jax
from jax import numpy as jnp
```

## 雅可比矩阵
:label:`subsec_mdl-jacobian`

### 最佳线性近似

在 $\mathbf x=(1,1)$ 附近，隐藏层是仿射的，所以其线性近似在那里是精确的，没有误差可供研究。因此，让我们从一个曲线映射开始，我们将在本节和下一节中反复使用它，然后回到网络，一旦定义就位：

$$
\mathbf f(x,y)=\begin{pmatrix}x+\sin y\\ y+x^2/2\end{pmatrix},\qquad
\mathbf x_0=(0.5,\ 0.5).
$$

在 $\mathbf x_0$ 处，映射取值为 $\mathbf f(\mathbf x_0)=(0.9794,\ 0.6250)$。两个输出各有两个偏导数：$\partial f_1/\partial x=1$，$\partial f_1/\partial y=\cos y=0.8776$，$\partial f_2/\partial x=x=0.5$，以及 $\partial f_2/\partial y=1$。我们将这四个数字排列成一个矩阵，每行对应一个输出，每列对应一个输入，

$$
\mathbf J(\mathbf x_0)=\begin{pmatrix}1&\cos 0.5\\0.5&1\end{pmatrix}
=\begin{pmatrix}1&0.8776\\0.5&1\end{pmatrix}.
$$

第 $j$ 列记录当输入 $j$ 移动时两个输出如何响应。这个矩阵就是 $\mathbf f$ 在 $\mathbf x_0$ 处的导数，其含义是 $\mathbf f(\mathbf x_0+\boldsymbol\delta)\approx\mathbf f(\mathbf x_0)+\mathbf J\boldsymbol\delta$，对于足够小的 $\boldsymbol\delta$，没有其他矩阵能更紧密地近似 $\mathbf f$。

在一元情形中，导数是最佳直线拟合的斜率，$f(x+\delta)\approx f(x)+f'(x)\,\delta$。向量值推广建立在相同的局部近似之上。我们说 $\mathbf f:\mathbb R^n\to\mathbb R^m$ 在 $\mathbf x$ 处 *可微*，如果存在一个矩阵 $\mathbf J\in\mathbb R^{m\times n}$ 使得

$$
\mathbf f(\mathbf x+\boldsymbol\delta)
   = \mathbf f(\mathbf x) + \mathbf J\,\boldsymbol\delta + o(\|\boldsymbol\delta\|),
$$
:eqlabel:`eq_mdl-jacobian-linearization`

意味着线性模型 $\mathbf f(\mathbf x)+\mathbf J\boldsymbol\delta$ 的误差除以 $\|\boldsymbol\delta\|$ 在 $\boldsymbol\delta\to\mathbf 0$ 时趋于零。只要存在这样的矩阵，它就是唯一的。我们称其为 *雅可比矩阵*（Jacobian）$\mathbf J_{\mathbf f}(\mathbf x)$，其条目只是偏导数：

$$
[\mathbf J_{\mathbf f}]_{ij} = \frac{\partial f_i}{\partial x_j}.
$$
:eqlabel:`eq_mdl-jacobian-entries`

要理解为什么，将扰动 $\boldsymbol\delta=t\,\mathbf e_j$（沿坐标轴 $j$ 的一小步）代入 :eqref:`eq_mdl-jacobian-linearization` 并查看分量 $i$。除以 $t$ 并让 $t\to0$ 会留下 $\partial f_i/\partial x_j$ 在 $(i,j)$ 插槽中，无论我们最初使用哪个矩阵 $\mathbf J$。因此，偏导数提供了 $\mathbf J$ 的条目，而线性近似定义了它。

仅偏导数的存在并不能保证可微性。考虑函数 $f(x,y)=2xy/(x^2+y^2)$，与 $f(0,0)=0$ 来自 :numref:`subsec_mdl-gradient`：两个偏导数在原点都为 0，然而 $f$ 在对角线 $x=y$ 上处处等于 1。唯一的候选雅可比矩阵是零行向量，其近似误差沿对角线保持为 1，无论 $\boldsymbol\delta$ 多么小，所以 $f$ 在原点没有雅可比矩阵。偏导数的连续性足以排除此类行为：如果每个偏导数 $\partial f_i/\partial x_j$ 在 $\mathbf x$ 的某个邻域内存在且在 $\mathbf x$ 处连续，则 $\mathbf f$ 在 $\mathbf x$ 处可微 :cite:`Rudin.1976`。

:numref:`fig_mdl-cal-jacobian-ellipse` 几何地说明了定义：在 $\mathbf x_0$ 附近，映射几乎就像其雅可比矩阵。围绕 $\mathbf x_0$ 的半径为 $r$ 的圆几乎映射到椭圆 $\mathbf f(\mathbf x_0)+\mathbf J\boldsymbol\delta$（$\|\boldsymbol\delta\|=r$），其半轴为 $r$ 倍 $\mathbf J$ 的奇异值（如 :numref:`sec_mdl-svd-low-rank` 所示，任何矩阵都将单位圆映射为具有这些半轴的椭圆）。这里奇异值为 $1.706$ 和 $0.329$，所以半径为 $0.35$ 的圆变成半轴为 $0.60$ 和 $0.12$ 的椭圆。真实图像与椭圆之间的最大间隙为 $r=0.35$ 时的 $0.061$ 和 $r=0.175$ 时的 $0.015$：将半径减半会使间隙减小四倍。

![一个可微映射在局部就是其雅可比矩阵。围绕 $\mathbf x_0=(0.5,0.5)$ 的半径为 $0.35$ 和 $0.175$ 的两个圆（左）及其在 $\mathbf f(x,y)=(x+\sin y,\ y+x^2/2)$ 下的像（右，蓝色）与椭圆 $\mathbf f(\mathbf x_0)+\mathbf J(\mathbf x_0)\boldsymbol\delta$（橙色，虚线）对比。每个椭圆的半轴是半径乘以 $\mathbf J$ 的奇异值 $1.71$ 和 $0.33$。将半径减半会使图像与椭圆之间的最大间隙从 $0.061$ 削减至 $0.015$，即 $o(\|\boldsymbol\delta\|)$ 余项。](../img/mdl-cal-jacobian-ellipse.svg)
:label:`fig_mdl-cal-jacobian-ellipse`

定义保证线性模型的误差除以 $\|\boldsymbol\delta\|$ 趋于零，但它不说收敛有多快。让我们将扰动逐次缩小十倍并检查该比率。

```{.python .input #matrix-calculus-autodiff-jacobian-finite-diff}
def f(v):                                   # the running map, R^2 -> R^2
    x, y = v
    return np.array([x + np.sin(y), y + x**2 / 2])

def J(v):                                   # its Jacobian, entry by entry
    x, y = v
    return np.array([[1.0, np.cos(y)], [x, 1.0]])

x0 = np.array([0.5, 0.5])
for s in [1, 0.1, 0.01, 0.001]:
    delta = s * np.array([0.2, 0.1])
    err = np.linalg.norm(f(x0 + delta) - f(x0) - J(x0) @ delta)
    print(f'|delta| = {np.linalg.norm(delta):.1e}   '
          f'error / |delta| = {err / np.linalg.norm(delta):.1e}')
```

比率从 $0.09$ 下降到 $0.009$、$0.0009$ 和 $0.00009$。它趋于零，确认了定义中的 $o(\|\boldsymbol\delta\|)$ 余项。注意，它也随 $\|\boldsymbol\delta\|$ 每减小十倍而减小十倍，这意味着误差本身减小一百倍，是 $O(\|\boldsymbol\delta\|^2)$。定义只承诺第一种性质；更快的二次衰减成立是因为 $\mathbf f$ 具有连续的二阶导数。

### 梯度、Hessian 与导数形状

来自 :numref:`sec_mdl-multivariable_calculus` 的梯度和 Hessian 都是雅可比矩阵的特例。这样看待它们解决了每次手推导时出现的形状问题：导数是行向量还是列向量，以及相对于矩阵的导数应如何排列。

对于标量函数 $f:\mathbb R^n\to\mathbb R$（$m=1$），雅可比矩阵是单行 $\partial f/\partial\mathbf x=[\partial f/\partial x_1,\ldots,\partial f/\partial x_n]$，而 :eqref:`eq_mdl-jacobian-linearization` 变为一阶展开式 $f(\mathbf x+\boldsymbol\delta)\approx f(\mathbf x)+(\partial f/\partial\mathbf x)\,\boldsymbol\delta$。在 :numref:`sec_mdl-multivariable_calculus` 中我们将梯度写为列向量。二者仅互为转置，

$$
\nabla_{\mathbf x} f = \Bigl(\frac{\partial f}{\partial\mathbf x}\Bigr)^{\!\top},
$$
:eqlabel:`eq_mdl-grad-is-jacobian-transpose`

我们在这本书中同时使用二者，各有用途。向量值映射的雅可比矩阵是 $m\times n$，每行对应一个输出，这样下面的链式法则可以干净地组合而无需转置。标量的梯度是列向量，$\nabla_{\mathbf x}f$，与 $\mathbf x$ 的形状匹配，这样优化器可以直接减去它们。对于我们的开篇网络，$\partial g/\partial\mathbf x=(2,\ 4)$ 是一个 $1\times2$ 雅可比矩阵，而 $\nabla_{\mathbf x}g=(2,4)^\top$ 是列梯度。

对矩阵 $\mathbf W\in\mathbb R^{p\times q}$ 的标量函数还需要一个约定。我们将其梯度 $\nabla_{\mathbf W}f$ 定义为 $p\times q$ 矩阵，其条目为 $\partial f/\partial W_{ij}$，与 $\mathbf W$ 的形状匹配。一阶展开则读为

$$
f(\mathbf W+\mathbf E)=f(\mathbf W)+\langle\nabla_{\mathbf W}f,\ \mathbf E\rangle+o(\|\mathbf E\|),
\qquad
\langle\mathbf A,\mathbf B\rangle=\operatorname{tr}(\mathbf A^\top\mathbf B)=\sum_{ij}A_{ij}B_{ij},
$$
:eqlabel:`eq_mdl-matrix-gradient`

其中内积 $\langle\cdot,\cdot\rangle$ 将形状相同的两个矩阵逐元素相乘并求和，就像将矩阵展平为向量的普通点积一样。换句话说，$f$ 的一阶变化是所有条目中“灵敏度乘以扰动”的总和。在我们的开篇示例中，$\nabla_{\mathbf W_1}g$ 是 $2\times2$ 矩阵 $\left(\begin{smallmatrix}2&2\\0&0\end{smallmatrix}\right)$，而 $\langle\nabla_{\mathbf W_1}g,\Delta\mathbf W_1\rangle=2\,\Delta W_{11}+2\,\Delta W_{12}$ 恢复了我们先前找到的变化。这为本节的每个公式提供了一个单一的健全性检查：梯度始终具有其变量的形状。如果推导出的梯度不符合，则缺少一个转置。

再求一次导数引入 Hessian。梯度场 $\nabla f:\mathbb R^n\to\mathbb R^n$ 本身是一个向量值映射，其雅可比矩阵是二阶偏导数矩阵，即 Hessian $\mathbf H_f$，其条目为 $[\mathbf H_f]_{ij}=\partial^2 f/\partial x_i\partial x_j$。严格来说，$[\mathbf J_{\nabla f}]_{ij}=\partial^2 f/\partial x_j\partial x_i$ 按相反顺序求两个导数，但当混合偏导数连续时两者一致，$\mathbf H_f$ 是对称的（Clairaut–Schwarz 定理，见 :numref:`sec_mdl-multivariable_calculus`）。

## 雅可比矩阵的链式法则

神经网络是层的复合。在标量节点的图上，链式法则将每条从输入到输出的路径上的导数乘积求和（:numref:`subsec_mdl-chain-rule-paths`）。当层为向量值映射时，该路径和变为矩阵乘积。

### 复合即矩阵乘积

**Proposition（链式法则）。** *若 $\mathbf f:\mathbb R^n\to\mathbb R^p$ 在 $\mathbf x$ 处可微，且 $\mathbf g:\mathbb R^p\to\mathbb R^m$ 在 $\mathbf f(\mathbf x)$ 处可微，则 $\mathbf g\circ\mathbf f$ 在 $\mathbf x$ 处可微，且*

$$
\mathbf J_{\mathbf g\circ\mathbf f}(\mathbf x)
   = \mathbf J_{\mathbf g}\!\bigl(\mathbf f(\mathbf x)\bigr)\,\mathbf J_{\mathbf f}(\mathbf x).
$$
:eqlabel:`eq_mdl-jacobian-chain`

**Proof.** 写 $\mathbf y=\mathbf f(\mathbf x)$、$\mathbf A=\mathbf J_{\mathbf f}(\mathbf x)$ 和 $\mathbf B=\mathbf J_{\mathbf g}(\mathbf y)$。想法很简单：将 $\mathbf f$ 的线性模型代入 $\mathbf g$ 的线性模型。由 :eqref:`eq_mdl-jacobian-linearization`，$\mathbf f(\mathbf x+\boldsymbol\delta)=\mathbf y+\mathbf A\boldsymbol\delta+o(\|\boldsymbol\delta\|)$。将该位移记为 $\boldsymbol\eta=\mathbf A\boldsymbol\delta+o(\|\boldsymbol\delta\|)$ 并传递给 $\mathbf g$，得到

$$
\mathbf g\bigl(\mathbf f(\mathbf x+\boldsymbol\delta)\bigr)
   = \mathbf g(\mathbf y) + \mathbf B\,\boldsymbol\eta + o(\|\boldsymbol\eta\|)
   = \mathbf g(\mathbf y) + \mathbf B\mathbf A\,\boldsymbol\delta + o(\|\boldsymbol\delta\|).
$$

第二个等式依赖于两个事实。第一，将 $o(\|\boldsymbol\delta\|)$ 余项乘以固定矩阵 $\mathbf B$ 仍使其为 $o(\|\boldsymbol\delta\|)$。第二，由于 $\|\boldsymbol\eta\|\le\|\mathbf A\|\,\|\boldsymbol\delta\|+o(\|\boldsymbol\delta\|)$ 被 $\|\boldsymbol\delta\|$ 的一个常数倍所界定，$\mathbf g$ 来自的余项 $o(\|\boldsymbol\eta\|)$ 也是 $o(\|\boldsymbol\delta\|)$；这是唯一非纯代数的一步。因此 $\boldsymbol\delta$ 的系数是一个满足 :eqref:`eq_mdl-jacobian-linearization` 的矩阵，由唯一性它是复合的雅可比矩阵：$\mathbf J_{\mathbf g\circ\mathbf f}=\mathbf B\mathbf A$。$\blacksquare$

观察乘积中的单个条目恢复了标量路径上的求和：$[\mathbf B\mathbf A]_{ik}=\sum_j (\partial g_i/\partial y_j)(\partial f_j/\partial x_k)$，对所有中间变量 $y_j$ 求和，沿每条从 $x_k$ 到 $g_i$ 的路径上的导数乘积。

### 网络的雅可比矩阵

回到我们的开篇网络，我们可以将其视为三个映射的复合：仿射变换 $\mathbf a=\mathbf W_1\mathbf x+\mathbf b$、ReLU 激活 $\mathbf h=\boldsymbol\varphi(\mathbf a)$，以及线性输出 $g=\mathbf w_2^\top\mathbf h$。第一个映射已经是仿射的，因此其雅可比矩阵为 $\mathbf W_1$；偏移改变值而不改变斜率。ReLU 对每个条目独立作用，在 $a_i>0$ 处斜率为 1，在 $a_i<0$ 处斜率为 0，因此其雅可比矩阵是由斜率掩码 $\mathbf m$ 形成的对角矩阵 $\operatorname{diag}(\mathbf m)$。最后，输出映射具有雅可比矩阵 $\mathbf w_2^\top$。在 $\mathbf x=(1,1)$ 处，其中 $\mathbf a=(3,-2)$ 和 $\mathbf m=(1,0)$，链式法则将三个因子相乘：

$$
\mathbf J_g(\mathbf x)=\mathbf w_2^\top\operatorname{diag}(\mathbf m)\,\mathbf W_1
=\begin{pmatrix}2&-1\end{pmatrix}\begin{pmatrix}1&0\\0&0\end{pmatrix}\begin{pmatrix}1&2\\3&-1\end{pmatrix}
=\begin{pmatrix}2&0\end{pmatrix}\begin{pmatrix}1&2\\3&-1\end{pmatrix}
=\begin{pmatrix}2&4\end{pmatrix}.
$$

掩码将 $\mathbf w_2^\top$ 的第二个条目置零，因此 $\mathbf W_1$ 的第二行永远不会到达输出：非活跃单元的权重对导数没有贡献（:numref:`fig_mdl-cal-relu-net-jacobian`）。得到的行 $(2,4)$ 与开篇的变化 $2\delta_1+4\delta_2$ 相匹配。在不同的输入处，掩码会改变，雅可比矩阵也随之改变。例如，在 $\mathbf x=(2,-3)$ 处，预激活为 $(-4,5)$，掩码翻转为 $(0,1)$，而 $\mathbf J_g=(0,\ -1)\,\mathbf W_1=(-3,\ 1)$。由于 ReLU 是分段线性的，沿每个轴进行的有限差分对任何足够小的步长都能精确复现这些条目（只要保持掩码固定，见练习 :exref:`ex_mdl-matrix-calculus-relu-jacobian`）。

![在 $\mathbf x=(1,1)$ 处，2-2-1 ReLU 网络的雅可比矩阵是三个矩阵的乘积。第二个单元的预激活为 $-2$，因此其掩码条目为 0，$\mathbf W_1$ 的第二行永远不会到达输出：$\mathbf J_g=\mathbf w_2^\top\operatorname{diag}(1,0)\,\mathbf W_1=(2,\ 4)$。](../img/mdl-cal-relu-net-jacobian.svg)
:label:`fig_mdl-cal-relu-net-jacobian`

每个多层感知机都由相同两种因子构建。密集层 $\mathbf x\mapsto\mathbf W\mathbf x$ 具有雅可比矩阵 $\mathbf W$。逐元素激活 $\boldsymbol\varphi(\mathbf x)=(\varphi(x_1),\ldots,\varphi(x_n))$ 不耦合不同坐标，因此其雅可比矩阵是对角矩阵：$\mathbf J_{\boldsymbol\varphi}(\mathbf x)=\operatorname{diag}\bigl(\varphi'(x_1),\ldots,\varphi'(x_n)\bigr)$。这假设 $\varphi$ 在每个 $x_i$ 处可微；ReLU 在 0 处没有导数，框架按照惯例提供一个固定值（:numref:`sec_mdl-tangent-fails`）。深度为 $K$ 的网络是复合 $\mathbf f=\mathbf f_K\circ\cdots\circ\mathbf f_1$，迭代 :eqref:`eq_mdl-jacobian-chain` 将其导数变为单个乘积，

$$
\mathbf J = \mathbf J_K\,\mathbf J_{K-1}\cdots\mathbf J_1,
$$
:eqlabel:`eq_mdl-jacobian-product`

每个因子在其自身层的输入处求值。对于交替的密集层和激活，这变为 $\mathbf J=\operatorname{diag}(\boldsymbol\varphi_K')\,\mathbf W_K\cdots\operatorname{diag}(\boldsymbol\varphi_1')\,\mathbf W_1$：重量矩阵与对角矩阵交替出现。由于将向量乘以对角矩阵只需缩放每个条目，每个激活因子的代价为 $O(n)$ 操作，而非 $O(n^2)$。

让我们现在在代码中定义 2-2-1 网络，我们将在本节后面重用它，并将乘积 $\mathbf w_2^\top\operatorname{diag}(\mathbf m)\mathbf W_1$ 与自动微分返回的梯度进行比较。

```{.python .input #mdl-matrix-calculus-the-jacobian-of-a-network}
#@tab mxnet
W1, b = mnp.array([[1.0, 2.0], [3.0, -1.0]]), mnp.array([0.0, -4.0])
w2, x = mnp.array([2.0, -1.0]), mnp.array([1.0, 1.0])

def g(x, W1, b, w2):                         # the 2-2-1 ReLU network
    return mnp.dot(w2, npx.relu(mnp.dot(W1, x) + b))

m = (mnp.dot(W1, x) + b > 0).astype('float32')   # the ReLU mask
x.attach_grad()
with autograd.record():
    out = g(x, W1, b, w2)
out.backward()
print('by hand    :', mnp.dot(mnp.dot(w2, mnp.diag(m)), W1).asnumpy())
print('by autograd:', x.grad.asnumpy())
```

```{.python .input #mdl-matrix-calculus-the-jacobian-of-a-network}
#@tab pytorch
W1, b = torch.tensor([[1.0, 2.0], [3.0, -1.0]]), torch.tensor([0.0, -4.0])
w2, x = torch.tensor([2.0, -1.0]), torch.tensor([1.0, 1.0])

def g(x, W1, b, w2):                         # the 2-2-1 ReLU network
    return w2 @ torch.relu(W1 @ x + b)

m = (W1 @ x + b > 0).float()                 # the ReLU mask
print('by hand    :', (w2 @ torch.diag(m) @ W1).numpy())
print('by autograd:', torch.func.grad(g)(x, W1, b, w2).numpy())
```

```{.python .input #mdl-matrix-calculus-the-jacobian-of-a-network}
#@tab tensorflow
W1, b = tf.constant([[1.0, 2.0], [3.0, -1.0]]), tf.constant([0.0, -4.0])
w2, x = tf.constant([2.0, -1.0]), tf.constant([1.0, 1.0])

def g(x, W1, b, w2):                         # the 2-2-1 ReLU network
    return tf.tensordot(w2, tf.nn.relu(tf.linalg.matvec(W1, x) + b), 1)

m = tf.cast(tf.linalg.matvec(W1, x) + b > 0, tf.float32)   # the ReLU mask
with tf.GradientTape() as tape:
    tape.watch(x)
    out = g(x, W1, b, w2)
print('by hand    :', (w2[None, :] @ tf.linalg.diag(m) @ W1)[0].numpy())
print('by autograd:', tape.gradient(out, x).numpy())
```

```{.python .input #mdl-matrix-calculus-the-jacobian-of-a-network}
#@tab jax
W1, b = jnp.array([[1.0, 2.0], [3.0, -1.0]]), jnp.array([0.0, -4.0])
w2, x = jnp.array([2.0, -1.0]), jnp.array([1.0, 1.0])

def g(x, W1, b, w2):                         # the 2-2-1 ReLU network
    return w2 @ jax.nn.relu(W1 @ x + b)

m = (W1 @ x + b > 0).astype(jnp.float32)     # the ReLU mask
print('by hand    :', np.asarray(w2 @ jnp.diag(m) @ W1))
print('by autograd:', np.asarray(jax.grad(g)(x, W1, b, w2)))
```

两行都打印 $(2,4)$，与预期一致。

乘积 :eqref:`eq_mdl-jacobian-product` 也告诉我们导数通过深层网络能增长或缩小多少。当每个因子都是相同的矩阵 $\mathbf W$ 时（如在每一步应用一个重量矩阵的循环网络，忽略激活），乘积简化为 $\mathbf W^K$。对于可对角化的矩阵 $\mathbf W=\mathbf V\boldsymbol\Lambda\mathbf V^{-1}$，我们有 $\mathbf W^K=\mathbf V\boldsymbol\Lambda^K\mathbf V^{-1}$，因此对于大的 $K$，其范数增长或收缩如 $|\lambda_{\max}|^K$，其中 $\lambda_{\max}$ 是模最大的特征值：$0.9^{50}\approx0.005$，而 $1.1^{50}\approx117$。这种指数级缩放是深层和循环网络的梯度消失与爆炸问题（:numref:`sec_numerical_stability`，:numref:`sec_bptt`）。请记住，$|\lambda_{\max}|^K$ 只描述长期收敛速率。当 $\mathbf V$ 中的特征向量远非正交时，乘积在最终衰减前可以在许多步骤中增长（:numref:`subsec_mdl-transient-growth`），而不同因子的乘积由奇异值而非特征值控制（:numref:`subsec_mdl-jacobian-products`）。

然而，请注意 :eqref:`eq_mdl-jacobian-product` 对训练有一个重要的局限性：它给出了相对于 *输入* 的导数。重量矩阵 $\mathbf W_k$ 在其中作为固定因子出现，因此它尚未告诉我们输出如何随重量变化。计算重量梯度需要每层再一条规则，:numref:`subsec_mdl-layer-vjp` 将推导并将其应用于此网络。

### 乘法顺序

由于矩阵乘法满足结合律，我们可以以任何顺序加括号 :eqref:`eq_mdl-jacobian-product` 并得到完全相同的矩阵。然而，不同的加括号方式在代价上有巨大差异，差异随网络宽度增长。在训练中，我们想要标量损失 $\ell$ 的梯度，所以链式法则从左边开始，使用行向量：损失相对于最后一层输出 $\mathbf h_K$ 的 $1\times h$ 雅可比矩阵 $\mathbf u^\top=\partial\ell/\partial\mathbf h_K$。从左边乘法使每个中间结果都是行向量，因此每一步都是矩阵-向量乘积。从右边乘法则形成昂贵的矩阵-矩阵乘积，直到行向量最终到达末端。廉价的顺序是使每一步都保持为矩阵-向量乘积的那个。

一个快速的操作计数使差距具体化。考虑 $\mathbf u^\top\mathbf J_3\mathbf J_2\mathbf J_1$，形状分别为 $1\times h$、$h\times h$、$h\times h$ 和 $h\times n$，取 $h=n=1000$，并回顾将一个 $p\times q$ 矩阵乘以一个 $q\times r$ 矩阵的代价为 $pqr$ 次乘法。从左边，我们执行三个矩阵-向量乘积，总共 $h^2+h^2+hn=3\times10^6$ 次乘法。从右边，形成 $\mathbf J_2\mathbf J_1$ 然后 $\mathbf J_3(\mathbf J_2\mathbf J_1)$ 每个花费 $h^2n=10^9$ 次乘法，最终与 $\mathbf u^\top$ 的乘积再增加 $hn=10^6$，总计 $2.001\times10^9$。三百万对二十亿，大约 $670$ 倍，即 $2h/3$（:numref:`fig_mdl-cal-jacobian-chain-order`）。

![两个 $\mathbf u^\top\mathbf J_3\mathbf J_2\mathbf J_1$ 的顺序，其中 $h=n=1000$。从左边，每个中间结果都是一个 $1\times h$ 行，每一步都是矩阵-向量乘积：$3\times10^6$ 次乘法。从右边，前两步是每个 $10^9$ 次乘法的矩阵-矩阵乘积。形状，而非深度，决定代价。](../img/mdl-cal-jacobian-chain-order.svg)
:label:`fig_mdl-cal-jacobian-chain-order`

这两个顺序对应于穿过网络的两个方向。从左边乘法将输出的灵敏度向后传播至各层，每层的代价为一个矩阵-向量乘积。从右边乘法是当列向量 $\mathbf v$ 位于链式的右端时的廉价顺序：它向前传播一个单一输入方向并产生 $\mathbf J\mathbf v$。自动化这两个顺序的算法称为反向模式和前向模式自动微分（:numref:`sec_mdl-matrix-calculus-autodiff`）。

上述计数假设各层宽度相等。当因子形状不同时，两端的任何顺序都未必最优。对于链式，最便宜的加括号可以通过动态规划找到（练习 :exref:`ex_mdl-matrix-calculus-chain-order`）；对于一般计算图，该问题是 NP-完全的 :cite:`Naumann.2008`。

## 向量与矩阵的导数
:label:`subsec_mdl-matrix-identities`

训练一个层需要标量损失相对于向量和矩阵的梯度：其输入、权重和偏差。在本节中，我们用单一方法推导每个所需梯度，该方法自动将每个结果返回为其变量的形状。

### 微分方法
:label:`subsec_mdl-differential-method`

写 $d\mathbf x$ 表示变量的小扰动，$df$ 表示 $f$ 中与 $d\mathbf x$ 线性的部分——即 :eqref:`eq_mdl-jacobian-linearization` 中项 $\mathbf J\boldsymbol\delta$ 将 $\boldsymbol\delta$ 重命名为 $d\mathbf x$。由 :eqref:`eq_mdl-jacobian-linearization` 和 :eqref:`eq_mdl-matrix-gradient`，这一线性部分是梯度的内积，

$$
df=\langle\nabla f,\ d\mathbf x\rangle,
$$
:eqlabel:`eq_mdl-differential-rule`

对于向量变量（$\langle\mathbf a,\mathbf b\rangle=\mathbf a^\top\mathbf b$）和矩阵变量均成立。可以从两个角度阅读 :eqref:`eq_mdl-differential-rule`。给定梯度，它告诉我们 $f$ 对一次扰动的响应。给定 $f$，它提供了梯度的直接配方：使用普通求导规则计算 $df$，将其重新排列为形式 $\langle\mathbf M,\,d\mathbf x\rangle$，并读出 $\nabla f=\mathbf M$。这种读取是无歧义的，因为 $d\mathbf x$ 的线性函数只能以唯一的 $\mathbf M$ 写成 $\langle\mathbf M,d\mathbf x\rangle$：将 $d\mathbf x$ 设为在位置 $(i,j)$ 处仅有一个 $1$、其余均为 0 的矩阵，可隔离出 $M_{ij}$。

四个熟悉规则足以计算 $df$。第一，微分是线性的。第二，它服从乘积规则 $d(\mathbf A\mathbf B)=d\mathbf A\,\mathbf B+\mathbf A\,d\mathbf B$，因为展开 $(\mathbf A+d\mathbf A)(\mathbf B+d\mathbf B)$ 与 $\mathbf A\mathbf B+d\mathbf A\,\mathbf B+\mathbf A\,d\mathbf B$ 的区别仅在于二阶项 $d\mathbf A\,d\mathbf B$。第三，它与转置交换，$d(\mathbf A^\top)=(d\mathbf A)^\top$。第四，逐元素应用的标量函数在每个条目中服从标量链式法则，$d\varphi(\mathbf X)=\varphi'(\mathbf X)\odot d\mathbf X$，其中 $\odot$ 表示逐元素乘法。

为了将 $df$ 重新排列为形式 $\langle\mathbf M,d\mathbf x\rangle$，我们还需要一个工具。*移动规则*（move rule）将位于 $d\mathbf x$ 旁边的一个因子移动到内积的另一侧：

$$
\langle\mathbf A,\ \mathbf B\mathbf C\rangle
=\langle\mathbf B^\top\mathbf A,\ \mathbf C\rangle
=\langle\mathbf A\mathbf C^\top,\ \mathbf B\rangle,
$$

这直接来自迹的循环性质，$\operatorname{tr}(\mathbf X\mathbf Y)=\operatorname{tr}(\mathbf Y\mathbf X)$：$\operatorname{tr}(\mathbf A^\top\mathbf B\mathbf C)=\operatorname{tr}\bigl((\mathbf B^\top\mathbf A)^\top\mathbf C\bigr)
=\operatorname{tr}(\mathbf C\mathbf A^\top\mathbf B)=\operatorname{tr}\bigl((\mathbf A\mathbf C^\top)^\top\mathbf B\bigr)$。换句话说，变量左侧的因子通过其转置移动到左侧，变量右侧的因子通过其转置移动到右侧。逐元素因子移动时保持不变，$\langle\mathbf A,\mathbf B\odot\mathbf C\rangle=\langle\mathbf A\odot\mathbf B,\mathbf C\rangle$，因为两边都等于 $\sum_{ij}A_{ij}B_{ij}C_{ij}$。

两个最简单的例子各只需一行。对于线性形式，$d(\mathbf a^\top\mathbf x)=\mathbf a^\top d\mathbf x=\langle\mathbf a,d\mathbf x\rangle$，所以 $\nabla_{\mathbf x}\,\mathbf a^\top\mathbf x=\mathbf a$。对于二次型，乘积规则同时作用于 $\mathbf x$ 的两个副本：

$$
\begin{aligned}
d(\mathbf x^\top\mathbf A\mathbf x)
&=d\mathbf x^\top\mathbf A\mathbf x+\mathbf x^\top\mathbf A\,d\mathbf x
=\mathbf x^\top\mathbf A^\top d\mathbf x+\mathbf x^\top\mathbf A\,d\mathbf x \\
&=\bigl\langle(\mathbf A+\mathbf A^\top)\mathbf x,\ d\mathbf x\bigr\rangle.
\end{aligned}
$$

在第二个等式中，我们转置了一个 $1\times1$ 矩阵：$d\mathbf x^\top\mathbf A\mathbf x$ 是标量，所以它等于其自身的转置 $\mathbf x^\top\mathbf A^\top d\mathbf x$。读取系数得到 $\nabla_{\mathbf x}\,\mathbf x^\top\mathbf A\mathbf x=(\mathbf A+\mathbf A^\top)\mathbf x$，当 $\mathbf A$ 对称时简化为 $2\mathbf A\mathbf x$。

写出索引提供了第二条路径。逐条目，相同的导数为 $\partial\bigl(\sum_{ij}x_iA_{ij}x_j\bigr)/\partial x_k=\sum_jA_{kj}x_j+\sum_ix_iA_{ik}$，恢复了 $(\mathbf A+\mathbf A^\top)\mathbf x$ 的第 $k$ 条目。索引推导更长，但对转置不会留下疑问；:numref:`sec_backprop` 用它们推导矩阵乘积规则。

任何矩阵恒等式的快速健全性检查是将每个矩阵设为 $1\times1$，在这种情况下，公式必须归约为熟悉的标量规则。我们的二次型梯度通过检查，因为 $\frac{d}{dx}(ax^2)=2ax=(a+a)x$。这个 *$1\times1$ 检查* 能可靠捕捉错误的系数或缺失项，但对转置和因子顺序视而不见，因为 $1\times1$ 矩阵交换并等于其自身转置。形状规则能捕捉大多数转置错误，但在因子为平方时失效——这正是本节开头警告过的陷阱。对于平方因子，只有数值检查才能捕捉错误。取 $\mathbf A=\left(\begin{smallmatrix}0&1\\0&0\end{smallmatrix}\right)$ 和 $\mathbf x=(1,2)$。则 $\mathbf x^\top\mathbf A\mathbf x=x_1x_2$，其真梯度 $(x_2,x_1)=(2,1)$ 等于 $(\mathbf A+\mathbf A^\top)\mathbf x$。天真猜测 $2\mathbf A\mathbf x=(4,0)$（由标量规则 $2ax$ 提出）通过 $1\times1$ 检查，形状正确，但仍然错误。

微分方法对矩阵变量也毫不费力。对于最小二乘损失 $\ell=\|\mathbf W\mathbf x-\mathbf y\|^2$ 和残差 $\mathbf r=\mathbf W\mathbf x-\mathbf y$，变化 $\mathbf W$ 给出 $d\mathbf r=d\mathbf W\,\mathbf x$，并应用移动规则将 $\mathbf x$ 移到另一侧：$d\ell=2\mathbf r^\top d\mathbf r=\langle 2\mathbf r,\ d\mathbf W\,\mathbf x\rangle=\langle2\mathbf r\mathbf x^\top,\ d\mathbf W\rangle$。因此，

$$
\nabla_{\mathbf W}\|\mathbf W\mathbf x-\mathbf y\|^2 = 2\,(\mathbf W\mathbf x-\mathbf y)\,\mathbf x^\top,
$$
:eqlabel:`eq_mdl-lstsq-grad`

是残差与输入的秩一外积，自动符合 $\mathbf W$ 的形状。当 $\mathbf x$ 变化时，$d\mathbf r=\mathbf W\,d\mathbf x$ 和 $\nabla_{\mathbf x}\ell=2\mathbf W^\top\mathbf r$。在两种情况下，梯度都是残差乘以变量乘数因子的转置的两倍。

### 层的后向规则
:label:`subsec_mdl-layer-vjp`

在网络内部，一个层 $\mathbf Y=\mathbf F(\mathbf X)$ 是以标量损失 $\ell$ 结束的长计算中的一个步骤。形成其完整雅可比矩阵是不可能的：一个 $1000\times1000$ 的重量矩阵作用于 $1000$ 个样本的小批量，产生 $10^6$ 个输出来自 $10^6$ 个权重，所以输出相对于重量的雅可比矩阵将有 $10^{12}$ 个条目。幸运的是，后向传播需要的要少得多。一个层所要做的就是将损失相对于其输出的梯度转换为相对于其输入和重量的梯度。沿用 :numref:`subsec_mdl-backpropagation`，我们写 $\bar{\mathbf Y}=\nabla_{\mathbf Y}\ell$ 为 $\mathbf Y$ 的伴随——一个与 $\mathbf Y$ 形状相同、保存损失相对于 $\mathbf Y$ 中每个条目的全导数的矩阵。

**Proposition（层的后向规则）。** *设 $\mathbf Y=\mathbf F(\mathbf X)$ 在 $\mathbf X$ 处可微，且 $\ell$ 是 $\mathbf Y$ 的可微标量函数。则复合 $\ell(\mathbf F(\mathbf X))$ 的伴随 $\bar{\mathbf X}$ 是唯一满足以下条件的矩阵*

$$
\langle\bar{\mathbf X},\ d\mathbf X\rangle=\langle\bar{\mathbf Y},\ d\mathbf Y\rangle
\quad\textit{对任意 } d\mathbf X\text{ 成立},
$$

*其中 $d\mathbf Y$ 是由 $d\mathbf X$ 引起的 $\mathbf F$ 的一阶变化。*

**Proof.** 由链式法则 :eqref:`eq_mdl-jacobian-chain`（将矩阵视为展平向量），复合的线性部分是 $\ell$ 的线性部分作用于 $\mathbf F$ 的线性部分：$d\ell=\langle\bar{\mathbf Y},d\mathbf Y\rangle$。由于 $d\mathbf Y$ 是 $d\mathbf X$ 的线性函数，所以 $d\ell$ 也是，这意味着它可以写为唯一矩阵 $\mathbf M$ 的 $\langle\mathbf M,d\mathbf X\rangle$。由 :eqref:`eq_mdl-differential-rule`，$\mathbf M=\bar{\mathbf X}$。$\blacksquare$

在实践中，应用此命题归结为应用移动规则。对于向量层，若 $d\mathbf y=\mathbf J\,d\mathbf x$，则 $\langle\bar{\mathbf y},\mathbf J\,d\mathbf x\rangle=\langle\mathbf J^\top\bar{\mathbf y},d\mathbf x\rangle$，所以 $\bar{\mathbf x}=\mathbf J^\top\bar{\mathbf y}$：层的后向规则仅仅是其线性化的转置。线性映射的转置也称为其伴随，名称由此而来。写作 $\bar{\mathbf x}^\top=\bar{\mathbf y}^\top\mathbf J$，这仅仅是 :eqref:`eq_mdl-jacobian-product` 中从左到右顺序的一步。行向量乘以雅可比矩阵称为 *向量–雅可比积*（vector–Jacobian product）。命题让我们对矩阵变量计算它，而无需形成雅可比矩阵。

深度学习中最常见的导数是矩阵乘积的导数。根据是处理小批量还是单个向量，重量矩阵位于数据的右侧或左侧，因此让我们一起推导两种布局。一个小批量 $\mathbf X\in\mathbb R^{n\times d}$，每行一个样本（主文贯穿使用的约定），乘以重量矩阵 $\mathbf W\in\mathbb R^{d\times q}$ 产生 $\mathbf Y=\mathbf X\mathbf W$。乘积规则给出 $d\mathbf Y=d\mathbf X\,\mathbf W+\mathbf X\,d\mathbf W$，并应用移动规则将内积拆分为每个变量一项：$\langle\bar{\mathbf Y},d\mathbf X\,\mathbf W\rangle+\langle\bar{\mathbf Y},\mathbf X\,d\mathbf W\rangle
=\langle\bar{\mathbf Y}\mathbf W^\top,d\mathbf X\rangle+\langle\mathbf X^\top\bar{\mathbf Y},d\mathbf W\rangle$。读取两个系数给出

$$
\bar{\mathbf X}=\bar{\mathbf Y}\,\mathbf W^\top,\qquad
\bar{\mathbf W}=\mathbf X^\top\bar{\mathbf Y}.
$$
:eqlabel:`eq_mdl-matmul-vjp`

对于写成列向量的单个样本，$\mathbf y=\mathbf W\mathbf x$，完全相同的计算得出

$$
\bar{\mathbf W}=\bar{\mathbf y}\,\mathbf x^\top,\qquad
\bar{\mathbf x}=\mathbf W^\top\bar{\mathbf y},
$$

与 :eqref:`eq_mdl-lstsq-grad` 匹配的模式：重量梯度是输出伴随与输入的外积。两种布局互为转置。如果 $\mathbf x_i^\top$ 和 $\bar{\mathbf y}_i^\top$ 是 $\mathbf X$ 和 $\bar{\mathbf Y}$ 的行，则小批量公式 $\mathbf X^\top\bar{\mathbf Y}=\sum_i\mathbf x_i\bar{\mathbf y}_i^\top$ 对每个样本求和这样一个外积。

因此，线性层的后向传递包含两个矩阵乘积，每个都与前向乘积大小相同：前向传递花费 $ndq$ 次乘法，后向传递花费 $2ndq$ 次。检查形状确认两个转置：$\bar{\mathbf Y}\mathbf W^\top$ 是 $n\times d$，如同 $\mathbf X$，而 $\mathbf X^\top\bar{\mathbf Y}$ 是 $d\times q$，如同 $\mathbf W$。更复杂的矩阵运算（逆、行列式和分解）的后向规则遵循完全相同的方法 :cite:`Giles.2008b`。

还有两个层完成多层感知机。逐元素激活 $\mathbf Y=\boldsymbol\varphi(\mathbf X)$ 具有 $d\mathbf Y=\varphi'(\mathbf X)\odot d\mathbf X$，因此将 $\varphi'(\mathbf X)$ 移过内积得到 $\bar{\mathbf X}=\varphi'(\mathbf X)\odot\bar{\mathbf Y}$——即前文提到的对角雅可比矩阵，直接作为掩码应用。偏差加法 $\mathbf y=\mathbf z+\mathbf b$ 具有 $d\mathbf y=d\mathbf b$，所以 $\bar{\mathbf b}=\bar{\mathbf y}$。对于小批量，偏差通过 $\mathbf Z=\mathbf X\mathbf W+\mathbf 1\mathbf b^\top$ 广播至各行，这只是另一个矩阵乘积，给出 $\bar{\mathbf b}=\bar{\mathbf Z}^\top\mathbf 1$，即对所有样本求和伴随。这三个局部规则是 :numref:`sec_backprop` 用于组装多层感知机完整后向传递的构建块。

它们还让我们从开篇推导重量梯度矩阵。运行 :numref:`fig_mdl-cal-relu-net-jacobian` 中的网络，从 $\bar g=1$ 开始逐层向后传递，在 $\mathbf x=(1,1)$ 处：

1. 输出 $g=\mathbf w_2^\top\mathbf h$ 给出 $\bar{\mathbf h}=\mathbf w_2=(2,-1)$ 和 $\bar{\mathbf w}_2=\mathbf h=(3,0)$。
2. ReLU 给出 $\bar{\mathbf a}=\mathbf m\odot\bar{\mathbf h}=(2,0)$，偏差给出 $\bar{\mathbf b}=\bar{\mathbf a}=(2,0)$。
3. 仿射映射 $\mathbf a=\mathbf W_1\mathbf x+\mathbf b$ 给出 $\bar{\mathbf W}_1=\bar{\mathbf a}\,\mathbf x^\top=\left(\begin{smallmatrix}2&2\\0&0\end{smallmatrix}\right)$ 和 $\bar{\mathbf x}=\mathbf W_1^\top\bar{\mathbf a}=(2,4)$。

注意 $\bar{\mathbf x}$ 是我们先前找到的雅可比行 $(2,4)$ 的转置，而 $\bar{\mathbf W}_1$ 是我们通过扰动重量得到的矩阵。在代码中对 `g` 相对于 $\mathbf W_1$、$\mathbf b$ 和 $\mathbf w_2$ 求导，可确认所有三个数组。

```{.python .input #mdl-matrix-calculus-backward-rules-of-a-layer-1}
#@tab mxnet
for p in (W1, b, w2):
    p.attach_grad()
with autograd.record():
    out = g(x, W1, b, w2)
out.backward()
h = npx.relu(mnp.dot(W1, x) + b)
show = lambda t: (t.asnumpy() + 0.0).tolist()   # + 0.0 turns -0.0 into 0.0
print('dg/dW1 = (w2*m) x^T:', show(mnp.outer(w2 * m, x)),
      '  autograd:', show(W1.grad))
print('dg/db  = w2*m      :', show(w2 * m), '  autograd:', show(b.grad))
print('dg/dw2 = h         :', show(h), '  autograd:', show(w2.grad))
```

```{.python .input #mdl-matrix-calculus-backward-rules-of-a-layer-1}
#@tab pytorch
gW1, gb, gw2 = torch.func.grad(g, argnums=(1, 2, 3))(x, W1, b, w2)
h = torch.relu(W1 @ x + b)
show = lambda t: (t.numpy() + 0.0).tolist()     # + 0.0 turns -0.0 into 0.0
print('dg/dW1 = (w2*m) x^T:', show(torch.outer(w2 * m, x)),
      '  autograd:', show(gW1))
print('dg/db  = w2*m      :', show(w2 * m), '  autograd:', show(gb))
print('dg/dw2 = h         :', show(h), '  autograd:', show(gw2))
```

```{.python .input #mdl-matrix-calculus-backward-rules-of-a-layer-1}
#@tab tensorflow
W1, b, w2 = tf.Variable(W1), tf.Variable(b), tf.Variable(w2)
with tf.GradientTape() as tape:
    out = g(x, W1, b, w2)
gW1, gb, gw2 = tape.gradient(out, [W1, b, w2])
h = tf.nn.relu(tf.linalg.matvec(W1, x) + b)
show = lambda t: (np.asarray(t) + 0.0).tolist()  # + 0.0 turns -0.0 into 0.0
print('dg/dW1 = (w2*m) x^T:', show(tf.tensordot(w2 * m, x, axes=0)),
      '  autograd:', show(gW1))
print('dg/db  = w2*m      :', show(w2 * m), '  autograd:', show(gb))
print('dg/dw2 = h         :', show(h), '  autograd:', show(gw2))
```

```{.python .input #mdl-matrix-calculus-backward-rules-of-a-layer-1}
#@tab jax
gW1, gb, gw2 = jax.grad(g, argnums=(1, 2, 3))(x, W1, b, w2)
h = jax.nn.relu(W1 @ x + b)
show = lambda t: (np.asarray(t) + 0.0).tolist()  # + 0.0 turns -0.0 into 0.0
print('dg/dW1 = (w2*m) x^T:', show(jnp.outer(w2 * m, x)),
      '  autograd:', show(gW1))
print('dg/db  = w2*m      :', show(w2 * m), '  autograd:', show(gb))
print('dg/dw2 = h         :', show(h), '  autograd:', show(gw2))
```

值得注意的是零值的位置。非活跃隐藏单元留下三个零：$\bar{\mathbf W}_1$ 中的一行零、$\bar{\mathbf b}$ 中的一个零和 $\bar{\mathbf w}_2$ 中的一个零（因为其输出 $h_2=0$ 是 $w_{2,2}$ 乘以的内容）。在这个输入上的一次训练步将该单元的所有四个参数都不变地保留。

我们仍欠一个能捕捉平方因子误置转置的数值测试。一个无法失败的测试什么都证明不了，因此我们设计这个测试来暴露错误：下面每个因子都是随机方阵（因此是非对称的），我们打印每个正确规则与一个相同形状的合理错误猜测。我们同时测试二次型和矩阵乘积。对于乘积，我们对标量 $\langle\bar{\mathbf Y},\mathbf X\mathbf W\rangle$ 求导，其中 $\bar{\mathbf Y}$ 随机；根据我们的后向规则命题，其相对于 $\mathbf X$ 和 $\mathbf W$ 的梯度恰好是 $\bar{\mathbf X}$ 和 $\bar{\mathbf W}$。

```{.python .input #mdl-matrix-calculus-autodiff-a-few-key-identities-derived-not-tabulated-1}
#@tab mxnet
A, x = mnp.array(np.random.randn(3, 3)), mnp.array(np.random.randn(3))
X, W, Ybar = (mnp.array(np.random.randn(3, 3)) for _ in range(3))  # square
ok = lambda u, v: np.allclose(u.asnumpy(), v.asnumpy(), atol=1e-5)
x.attach_grad()
with autograd.record():
    quad = mnp.dot(x, mnp.dot(A, x))
quad.backward()
X.attach_grad(); W.attach_grad()
with autograd.record():
    s = (Ybar * mnp.dot(X, W)).sum()
s.backward()
gx, gX, gW = x.grad, X.grad, W.grad
print('grad x^T A x: (A + A^T) x', ok(gx, mnp.dot(A + A.T, x)),
      '| wrong guess 2 A x       ', ok(gx, 2 * mnp.dot(A, x)))
print('Xbar        : Ybar W^T   ', ok(gX, mnp.dot(Ybar, W.T)),
      '| wrong guess Ybar W      ', ok(gX, mnp.dot(Ybar, W)))
print('Wbar        : X^T Ybar   ', ok(gW, mnp.dot(X.T, Ybar)),
      '| wrong guess (X^T Ybar)^T', ok(gW, mnp.dot(X.T, Ybar).T))
```

```{.python .input #mdl-matrix-calculus-autodiff-a-few-key-identities-derived-not-tabulated-1}
#@tab pytorch
A, x = torch.tensor(np.random.randn(3, 3)), torch.tensor(np.random.randn(3))
X, W, Ybar = (torch.tensor(np.random.randn(3, 3)) for _ in range(3))  # square
ok = lambda u, v: torch.allclose(u, v, atol=1e-5)
grad = torch.func.grad
gx = grad(lambda x: x @ A @ x)(x)
gX, gW = grad(lambda X, W: (Ybar * (X @ W)).sum(), argnums=(0, 1))(X, W)
print('grad x^T A x: (A + A^T) x', ok(gx, (A + A.T) @ x),
      '| wrong guess 2 A x       ', ok(gx, 2 * A @ x))
print('Xbar        : Ybar W^T   ', ok(gX, Ybar @ W.T),
      '| wrong guess Ybar W      ', ok(gX, Ybar @ W))
print('Wbar        : X^T Ybar   ', ok(gW, X.T @ Ybar),
      '| wrong guess (X^T Ybar)^T', ok(gW, (X.T @ Ybar).T))
```

```{.python .input #mdl-matrix-calculus-autodiff-a-few-key-identities-derived-not-tabulated-1}
#@tab tensorflow
A, x = tf.constant(np.random.randn(3, 3)), tf.constant(np.random.randn(3))
X, W, Ybar = (tf.constant(np.random.randn(3, 3)) for _ in range(3))  # square
ok = lambda u, v: np.allclose(u, v, atol=1e-5)
T = tf.transpose
with tf.GradientTape(persistent=True) as tape:
    tape.watch([x, X, W])
    quad = tf.tensordot(x, tf.linalg.matvec(A, x), 1)
    s = tf.reduce_sum(Ybar * (X @ W))
gx, (gX, gW) = tape.gradient(quad, x), tape.gradient(s, [X, W])
print('grad x^T A x: (A + A^T) x', ok(gx, tf.linalg.matvec(A + T(A), x)),
      '| wrong guess 2 A x       ', ok(gx, 2 * tf.linalg.matvec(A, x)))
print('Xbar        : Ybar W^T   ', ok(gX, Ybar @ T(W)),
      '| wrong guess Ybar W      ', ok(gX, Ybar @ W))
print('Wbar        : X^T Ybar   ', ok(gW, T(X) @ Ybar),
      '| wrong guess (X^T Ybar)^T', ok(gW, T(T(X) @ Ybar)))
```

```{.python .input #mdl-matrix-calculus-autodiff-a-few-key-identities-derived-not-tabulated-1}
#@tab jax
A, x = jnp.array(np.random.randn(3, 3)), jnp.array(np.random.randn(3))
X, W, Ybar = (jnp.array(np.random.randn(3, 3)) for _ in range(3))  # square
ok = lambda u, v: bool(jnp.allclose(u, v, atol=1e-5))
gx = jax.grad(lambda x: x @ A @ x)(x)
gX, gW = jax.grad(lambda X, W: (Ybar * (X @ W)).sum(), argnums=(0, 1))(X, W)
print('grad x^T A x: (A + A^T) x', ok(gx, (A + A.T) @ x),
      '| wrong guess 2 A x       ', ok(gx, 2 * A @ x))
print('Xbar        : Ybar W^T   ', ok(gX, Ybar @ W.T),
      '| wrong guess Ybar W      ', ok(gX, Ybar @ W))
print('Wbar        : X^T Ybar   ', ok(gW, X.T @ Ybar),
      '| wrong guess (X^T Ybar)^T', ok(gW, (X.T @ Ybar).T))
```

导出的规则打印 `True`，而错误猜测打印 `False`。这里测试的设计比结果本身更重要。使用矩形因子，例如 $\mathbf X$ 形状为 $3\times4$ 且 $\mathbf W$ 形状为 $4\times2$，乘积的两个错误猜测甚至无法执行：误置转置会在任何数值被比较前触发形状错误，这就是形状规则发挥作用的地方。同样，对称的 $\mathbf A$ 会使错误猜测 $2\mathbf A\mathbf x$ 匹配真梯度并悄然通过测试。棘手的情况是方非对称因子，因此数值检查必须针对它设计。

矩阵乘积规则对乘积中两个因子都未知的损失同样轻松处理，如矩阵分解损失 $\|\mathbf X-\mathbf U\mathbf V\|_F^2$ 在练习 :exref:`ex_mdl-matrix-calculus-matmul-rules` 中。在每种情况下，后向规则将传入的伴随乘以前向传递中乘数的转置。请注意每条规则所需的前向值：矩阵乘积需要 $\mathbf X$ 和 $\mathbf W$，激活需要 $\varphi'(\mathbf X)$，偏差则不需要任何前向值。后向传递必须保留前向传递中的这些中间值，这是 :numref:`sec_mdl-matrix-calculus-autodiff` 直接测量的内存代价。

### Softmax 与交叉熵

分类器评估最频繁的导数是 softmax 与交叉熵损失组合的导数。softmax 将一组分数（logits）$\mathbf z$ 转换为概率向量：设 $S=\sum_k e^{z_k}$，则 $p_i=e^{z_i}/S$。与给出 log-sum-exp Hessian（适用于两个 logits，见 :numref:`sec_mdl-multivariable_calculus`）的同一商法则，对于任意数量的类别产生 softmax 雅可比矩阵。定义 $\delta_{ij}=1$ 若 $i=j$，否则为 0，

$$
\frac{\partial p_i}{\partial z_j}
=\frac{\delta_{ij}e^{z_i}S-e^{z_i}e^{z_j}}{S^2}
=p_i(\delta_{ij}-p_j),
\qquad
\mathbf J_{\operatorname{softmax}} = \operatorname{diag}(\mathbf p) - \mathbf p\mathbf p^\top.
$$
:eqlabel:`eq_mdl-softmax-jacobian`

换句话说，增加 logit $i$ 以速率 $p_i(1-p_i)$ 提升 $p_i$，并以降速率 $p_ip_j$ 降低每个其他概率 $p_j$。作为快速检查，$\mathbf J\mathbf 1=\mathbf p-\mathbf p(\mathbf p^\top\mathbf 1)=\mathbf 0$，因为概率之和为一。这必须成立，因为给每个 logit 加上相同常数不改变 $\mathbf p$；因此 softmax 雅可比矩阵总是奇异的。

注意 $\mathbf J_{\operatorname{softmax}}$ 也是对称的，这是任意雅可比矩阵不必具有的性质。原因是它实际上是一个 Hessian：softmax 是 log-sum-exp 函数 $\operatorname{LSE}(\mathbf z)=\log\sum_k e^{z_k}$ 的梯度，这是本章的运行示例，因为 $\partial\operatorname{LSE}/\partial z_i=e^{z_i}/S=p_i$，而梯度的雅可比矩阵是其 Hessian。:eqref:`eq_mdl-softmax-jacobian` 对那个两个 logits 公式所增加的是对矩阵的清晰统计解释。它是一热向量的协方差矩阵，该向量按概率 $\mathbf p$ 绘制，因此对于每个 $\mathbf z$ 和每个向量 $\mathbf v$，二次形式 $\mathbf v^\top\mathbf J\mathbf v=\sum_ip_iv_i^2-\bigl(\sum_ip_iv_i\bigr)^2$ 是 $\mathbf v$ 在分布 $\mathbf p$ 下条目的方差。由于方差永远非负，此 Hessian 处处半正定，证明了 log-sum-exp 是凸函数。常量向量 $\mathbf v$ 具有零方差，再次恢复零向量 $\mathbf 1$。

现在将 softmax 与交叉熵损失 $\ell=-\sum_i y_i\log p_i$ 组合，目标分布为 $\mathbf y$。链式法则将行 $\partial\ell/\partial\mathbf p=(-y_i/p_i)_i$ 与 :eqref:`eq_mdl-softmax-jacobian` 相乘，代数大幅简化：

$$
\frac{\partial\ell}{\partial z_j}
   = -\sum_i \frac{y_i}{p_i}\,p_i(\delta_{ij}-p_j)
   = -y_j + p_j\sum_i y_i
   = p_j - y_j,
\qquad\text{也就是说，}\qquad
\nabla_{\mathbf z}\ell=\mathbf p-\mathbf y.
$$
:eqlabel:`eq_mdl-softmax-ce-grad`

相对于 logits 的梯度仅为预测概率减去目标，即 :numref:`subsec_softmax_and_derivatives` 中写作 $\hat{\mathbf y}-\mathbf y$ 的公式。因为最后一步仅使用了 $\sum_iy_i=1$，所以该结果对任意概率向量 $\mathbf y$ 成立，而不仅适用于一热标签——因此标签平滑和蒸馏目标遵循完全相同的公式。对于不满足总和为一的目标，梯度则为 $(\sum_iy_i)\,\mathbf p-\mathbf y$。例如，在 $\mathbf z=(1,-0.5,2)$ 处，我们有 $\mathbf p=(0.254,\ 0.057,\ 0.690)$；若第二个类别为目标，则梯度为 $(0.254,\ -0.943,\ 0.690)$。

在实践中，库将 softmax 和交叉熵融合为单个原语，以数值稳定性（:numref:`subsec_softmax-implementation-revisited`，:numref:`subsec_mdl-stable-softmax`）。下面，我们通过自动微分在 $\mathbf z$ 处计算 softmax 雅可比矩阵并打印其特征值，我们的方差论证预测其非负且有一个零特征值。然后对两个目标求解融合损失的导数：上述一热目标以及两热目标 $\mathbf y=(1,1,0)$，其条目之和不为一。

```{.python .input #matrix-calculus-autodiff-softmax-jacobian}
#@tab mxnet
z = mnp.array([1.0, -0.5, 2.0])
z.attach_grad()
rows = []
for i in range(3):          # head gradient e_i: z.grad = J^T e_i = row i of J
    with autograd.record():
        p = npx.softmax(z)
    p.backward(mnp.eye(3)[i])
    rows.append(z.grad.asnumpy().copy())
J, p = np.stack(rows), p.asnumpy()               # the Jacobian, by autograd
print('eigenvalues of J:', np.linalg.eigvalsh(J).round(3) + 0.0)
for y in [mnp.array([0.0, 1.0, 0.0]), mnp.array([1.0, 1.0, 0.0])]:
    with autograd.record():
        loss = -(y * npx.log_softmax(z)).sum()
    loss.backward()
    print(f'y = {y.asnumpy()}: d loss / d z = {z.grad.asnumpy().round(4)}, '
          f'p - y = {(p - y.asnumpy()).round(4)}')
```

```{.python .input #matrix-calculus-autodiff-softmax-jacobian}
#@tab pytorch
z = torch.tensor([1.0, -0.5, 2.0])
p = torch.softmax(z, 0)
J = torch.func.jacrev(lambda z: torch.softmax(z, 0))(z)   # the Jacobian, by autograd
print('eigenvalues of J:', torch.linalg.eigvalsh(J).numpy().round(3) + 0.0)
loss = lambda z, y: -(y * torch.log_softmax(z, 0)).sum()
for y in [torch.tensor([0.0, 1.0, 0.0]), torch.tensor([1.0, 1.0, 0.0])]:
    print(f'y = {y.numpy()}: d loss / d z = {torch.func.grad(loss)(z, y).numpy().round(4)}, '
          f'p - y = {(p - y).numpy().round(4)}')
```

```{.python .input #matrix-calculus-autodiff-softmax-jacobian}
#@tab tensorflow
z = tf.constant([1.0, -0.5, 2.0])
with tf.GradientTape() as tape:
    tape.watch(z)
    p = tf.nn.softmax(z)
J = tape.jacobian(p, z)                           # the Jacobian, by autograd
print('eigenvalues of J:', np.linalg.eigvalsh(J.numpy()).round(3) + 0.0)
for y in [tf.constant([0.0, 1.0, 0.0]), tf.constant([1.0, 1.0, 0.0])]:
    with tf.GradientTape() as tape:
        tape.watch(z)
        loss = -tf.reduce_sum(y * tf.nn.log_softmax(z))
    print(f'y = {y.numpy()}: d loss / d z = {tape.gradient(loss, z).numpy().round(4)}, '
          f'p - y = {(p - y).numpy().round(4)}')
```

```{.python .input #matrix-calculus-autodiff-softmax-jacobian}
#@tab jax
z = jnp.array([1.0, -0.5, 2.0])
p = jax.nn.softmax(z)
J = jax.jacobian(jax.nn.softmax)(z)               # the Jacobian, by autograd
print('eigenvalues of J:', np.linalg.eigvalsh(np.asarray(J)).round(3) + 0.0)
loss = lambda z, y: -(y * jax.nn.log_softmax(z)).sum()
for y in [jnp.array([0.0, 1.0, 0.0]), jnp.array([1.0, 1.0, 0.0])]:
    print(f'y = {np.asarray(y)}: d loss / d z = {np.asarray(jax.grad(loss)(z, y)).round(4)}, '
          f'p - y = {np.asarray(p - y).round(4)}')
```

特征值为 $0$、$0.079$ 和 $0.378$：一个零，对应方向 $\mathbf 1$，以及两个正值。对于一热目标，融合损失的梯度为 $\mathbf p-\mathbf y=(0.2537,-0.9434,0.6897)$，与我们的手算结果匹配。对于两热目标，它返回 $(-0.4926,-0.8868,1.3793)$，即 $2\mathbf p-\mathbf y$，而非旁边打印的 $\mathbf p-\mathbf y$。“预测减去目标”是总和为一的目标的性质，而非损失本身的性质。

至此我们手算计算了简单三层链中 $\mathbf J_K\cdots\mathbf J_1$。在实践中，程序必须处理分支和合并的任意计算图，保留每条后向规则所需的前向值，并以与评估网络相近的常数倍成本计算所有梯度，无论其有多少参数。该程序就是自动微分，将在 :numref:`sec_mdl-matrix-calculus-autodiff` 中讨论。

## Summary

$\mathbf f:\mathbb R^n\to\mathbb R^m$ 的雅可比矩阵是其最佳线性近似的 $m\times n$ 矩阵，条目为 $[\mathbf J_{\mathbf f}]_{ij}=\partial f_i/\partial x_j$；梯度（单行，写成列）和 Hessian（梯度的雅可比矩阵）都是它的特例。网络相对于其输入的导数是其各层雅可比矩阵的乘积 $\mathbf J_K\cdots\mathbf J_1$，乘法顺序决定代价：三层宽度为 1000 时，三百万次与二十亿次乘法的差距。微分规则 $df=\langle\nabla f,d\mathbf x\rangle$ 自动以变量的形状导出每一层所需梯度，包括矩阵乘积后向规则 $\bar{\mathbf X}=\bar{\mathbf Y}\mathbf W^\top$ 和 $\bar{\mathbf W}=\mathbf X^\top\bar{\mathbf Y}$，以及 softmax 与交叉熵折叠为 $\mathbf p-\mathbf y$。虽然形状规则和 $1\times1$ 检查能捕捉手推导中的大多数错误，但平方因子上的误置转置会逃逸两者，需要在非对称矩阵上进行数值测试。

## Exercises

1. **ReLU 网络的雅可比矩阵。** 设
   $\mathbf g(\mathbf x)=\mathbf W_2\,\boldsymbol\varphi(\mathbf W_1\mathbf x+\mathbf b)$，
   其中 $\mathbf W_1\in\mathbb R^{h\times n}$、$\mathbf b\in\mathbb R^h$、$\mathbf W_2\in\mathbb R^{m\times h}$，以及逐元素 ReLU $\boldsymbol\varphi$。假设预激活 $\mathbf W_1\mathbf x+\mathbf b$ 的任何条目均不为零。由
   :eqref:`eq_mdl-jacobian-chain`，
   $\mathbf J_{\mathbf g}(\mathbf x)=\mathbf W_2\mathbf M(\mathbf x)\mathbf W_1$，
   其中对角矩阵 $\mathbf M(\mathbf x)$ 对每个活跃隐藏单元的条目为 1，对每个非活跃单元的条目为 0。

    1. 证明
       $\mathbf g(\mathbf x+\boldsymbol\delta)=\mathbf g(\mathbf x)+\mathbf J_{\mathbf g}(\mathbf x)\,\boldsymbol\delta$
       对每个足够小的 $\boldsymbol\delta$ 都精确成立，因此 :eqref:`eq_mdl-jacobian-linearization` 中的余项恒等地消失。对于本节中的 2-2-1 网络，在 $\mathbf x=(1,1)$ 处，找到最大的 $r$，使得对所有 $\|\boldsymbol\delta\|_\infty<r$ 的 $\boldsymbol\delta$ 都成立。对于 $n=m=2$，小圆在 $\mathbf g$ 下的像与 :numref:`fig_mdl-cal-jacobian-ellipse` 中的那个有何不同？
    1. 设有 $k$ 个隐藏单元在 $\mathbf x$ 处活跃。证明 $\operatorname{rank}\mathbf J_{\mathbf g}(\mathbf x)\le k$。对于 $n=m=2$ 和 $k=1$，围绕 $\mathbf x$ 的小圆的像是什么？
    1. 描述某些预激活为零的输入集合。当 $\mathbf x$ 越过此集合时，$\mathbf J_{\mathbf g}$ 会发生什么变化？
   :exlabel:`ex_mdl-matrix-calculus-relu-jacobian`

1. [code] **最优链式顺序。** ● 由 :eqref:`eq_mdl-jacobian-product`，$K$ 个映射链的雅可比矩阵为 $\mathbf J_K\cdots\mathbf J_1$，其中 $\mathbf J_k\in\mathbb R^{d_k\times d_{k-1}}$。将一个 $p\times q$ 矩阵乘以一个 $q\times r$ 矩阵的代价为 $pqr$ 次乘法。
    1. 给出从右乘法的前向顺序和从左乘法的反向顺序的代价，作为 $d_0,\ldots,d_K$ 的函数。对 $(d_0,\ldots,d_4)=(1000,10,1000,10,1000)$（一个层在宽与窄之间交替的映射）评估两者，并与本节对 $(1\times h)(h\times h)(h\times h)(h\times n)$ 的计数进行比较。
    1. 编写一个基于子链 $\mathbf J_j\cdots\mathbf J_i$ 的动态规划程序来找到最优加括号方式，并在 (a) 的维度上运行。它选择哪种顺序，比 (a) 中两种顺序的较优者便宜多少？
    1. 对于标量输出，$d_K=1$，在 $K$ 介于 2 到 6 之间且每个 $d_0,\ldots,d_{K-1}$ 均匀从 $\{1,\ldots,10\}$ 抽取的几千个随机维度向量上，比较最优解与反向顺序。描述某些其他顺序更便宜的向量。
   :exlabel:`ex_mdl-matrix-calculus-chain-order`

:begin_tab:`mxnet`
3. [code] **矩阵乘积的后向规则。**
    1. 对于 $\mathbf Y=\mathbf X\mathbf W$，用微分方法推导 :eqref:`eq_mdl-matmul-vjp`，再用索引推导一次以确认转置。
    1. 用向量–雅可比积 `backward(head_grad)` 验证两条规则，针对 $\mathbf X\in\mathbb R^{3\times4}$、$\mathbf W\in\mathbb R^{4\times2}$ 和随机伴随 $\bar{\mathbf Y}$。计算前向乘积和两条后向乘积的乘法次数。
    1. 对于分解损失 $\|\mathbf X-\mathbf U\mathbf V\|_F^2$，其中 $\mathbf R=\mathbf X-\mathbf U\mathbf V$，数值检查 $\nabla_{\mathbf U}=-2\mathbf R\mathbf V^\top$ 和 $\nabla_{\mathbf V}=-2\mathbf U^\top\mathbf R$。然后编写交替最小二乘步，令另一个因子固定时将一个梯度置零，并证明每步都是一次线性求解。
   :exlabel:`ex_mdl-matrix-calculus-matmul-rules`
:end_tab:

:begin_tab:`pytorch`
3. [code] **矩阵乘积的后向规则。**
    1. 对于 $\mathbf Y=\mathbf X\mathbf W$，用微分方法推导 :eqref:`eq_mdl-matmul-vjp`，再用索引推导一次以确认转置。
    1. 用 `torch.func.vjp` 验证两条规则，针对 $\mathbf X\in\mathbb R^{3\times4}$、$\mathbf W\in\mathbb R^{4\times2}$ 和随机伴随 $\bar{\mathbf Y}$。计算前向乘积和两条后向乘积的乘法次数。
    1. 对于分解损失 $\|\mathbf X-\mathbf U\mathbf V\|_F^2$，其中 $\mathbf R=\mathbf X-\mathbf U\mathbf V$，数值检查 $\nabla_{\mathbf U}=-2\mathbf R\mathbf V^\top$ 和 $\nabla_{\mathbf V}=-2\mathbf U^\top\mathbf R$。然后编写交替最小二乘步，令另一个因子固定时将一个梯度置零，并证明每步都是一次线性求解。
   :exlabel:`ex_mdl-matrix-calculus-matmul-rules`
:end_tab:

:begin_tab:`tensorflow`
3. [code] **矩阵乘积的后向规则。**
    1. 对于 $\mathbf Y=\mathbf X\mathbf W$，用微分方法推导 :eqref:`eq_mdl-matmul-vjp`，再用索引推导一次以确认转置。
    1. 用 `tape.gradient(..., output_gradients=...)` 验证两条规则，针对 $\mathbf X\in\mathbb R^{3\times4}$、$\mathbf W\in\mathbb R^{4\times2}$ 和随机伴随 $\bar{\mathbf Y}$。计算前向乘积和两条后向乘积的乘法次数。
    1. 对于分解损失 $\|\mathbf X-\mathbf U\mathbf V\|_F^2$，其中 $\mathbf R=\mathbf X-\mathbf U\mathbf V$，数值检查 $\nabla_{\mathbf U}=-2\mathbf R\mathbf V^\top$ 和 $\nabla_{\mathbf V}=-2\mathbf U^\top\mathbf R$。然后编写交替最小二乘步，令另一个因子固定时将一个梯度置零，并证明每步都是一次线性求解。
   :exlabel:`ex_mdl-matrix-calculus-matmul-rules`
:end_tab:

:begin_tab:`jax`
3. [code] **矩阵乘积的后向规则。**
    1. 对于 $\mathbf Y=\mathbf X\mathbf W$，用微分方法推导 :eqref:`eq_mdl-matmul-vjp`，再用索引推导一次以确认转置。
    1. 用 `jax.vjp` 验证两条规则，针对 $\mathbf X\in\mathbb R^{3\times4}$、$\mathbf W\in\mathbb R^{4\times2}$ 和随机伴随 $\bar{\mathbf Y}$。计算前向乘积和两条后向乘积的乘法次数。
    1. 对于分解损失 $\|\mathbf X-\mathbf U\mathbf V\|_F^2$，其中 $\mathbf R=\mathbf X-\mathbf U\mathbf V$，数值检查 $\nabla_{\mathbf U}=-2\mathbf R\mathbf V^\top$ 和 $\nabla_{\mathbf V}=-2\mathbf U^\top\mathbf R$。然后编写交替最小二乘步，令另一个因子固定时将一个梯度置零，并证明每步都是一次线性求解。
   :exlabel:`ex_mdl-matrix-calculus-matmul-rules`
:end_tab:

4. **Softmax 向量–雅可比积。** 后向传递从不形成 softmax 雅可比矩阵 :eqref:`eq_mdl-softmax-jacobian`。它将概率的伴随 $\mathbf u=\bar{\mathbf p}$ 映射到 logits 的伴随 $\bar{\mathbf z}=\mathbf J_{\operatorname{softmax}}^\top\mathbf u$。
    1. 证明
       $\mathbf J_{\operatorname{softmax}}^\top\mathbf u=\mathbf p\odot\bigl(\mathbf u-(\mathbf p^\top\mathbf u)\,\mathbf 1\bigr)$，
       其中 $\odot$ 是逐元素乘积。对于 $n$ 个类别，计算该公式的操作次数，以及形成 $\mathbf J_{\operatorname{softmax}}$ 并将其乘以 $\mathbf u$ 的操作次数。
    1. 自注意力对一个 $n\times n$ 得分矩阵 $\mathbf S$ 的每一行应用 softmax，并产生权重 $\mathbf P$。$\mathbf P$ 相对于 $\mathbf S$ 的雅可比矩阵有多少条目，其中有多少可非零？对于 $n=4096$ 个标记的 float32，比较完整雅可比矩阵、其非零条目以及在 $S$ 上逐行应用 (a) 的公式所返回的伴随的内存。

1. [code] **LayerNorm 的雅可比矩阵。** 层归一化 :cite:`Ba.Kiros.Hinton.2016` 将 $\mathbf x\in\mathbb R^n$ 映射到 $\hat{\mathbf x}=(\mathbf x-\mu\mathbf 1)/\sigma$，其中 $\mu=\frac1n\sum_ix_i$ 且 $\sigma^2=\frac1n\sum_i(x_i-\mu)^2>0$（无学习缩放，无 $\epsilon$）。
    1. 利用微分方法证明
       $\mathbf J=\frac1\sigma\bigl(\mathbf I-\frac1n\mathbf 1\mathbf 1^\top-\frac1n\hat{\mathbf x}\hat{\mathbf x}^\top\bigr)$。
       *提示：* $d\mu=\frac1n\mathbf 1^\top d\mathbf x$ 和 $d\sigma=\frac1n\hat{\mathbf x}^\top d\mathbf x$。
    1. 证明 $\mathbf 1$ 与 $\hat{\mathbf x}$ 正交且 $\|\hat{\mathbf x}\|^2=n$。得出 $\sigma\mathbf J$ 是正交投影到 $\operatorname{span}\{\mathbf 1,\hat{\mathbf x}\}$ 的补空间，且对于 $n\ge2$ 有 $\operatorname{rank}\mathbf J=n-2$。LayerNorm 无法看到输入的哪两种变化，以及为什么？
    1. 对随机 $\mathbf x\in\mathbb R^5$ 检查 (a) 和两个零向量，并打印自动微分计算的 $\mathbf J$ 的特征值。

1. **Log-determinant 导数。** ● 正则化流 :cite:`rezende2015variational` 将随机向量 $\mathbf X$ 传递通过可逆层。对于一层 $\mathbf Y=\mathbf g(\mathbf X)$，$\mathbf Y$ 在 $\mathbf g(\mathbf x)$ 处的对数密度为 $\log p_{\mathbf X}(\mathbf x)-\log|\det\mathbf J_{\mathbf g}(\mathbf x)|$，根据密度变量代换公式。对于线性层 $\mathbf x\mapsto\mathbf A\mathbf x$，修正项为 $-\log|\det\mathbf A|$，因此极大似然训练对 $\mathbf A$ 对 $\log|\det\mathbf A|$ 求导。
    1. 将 $\det(\mathbf I+t\mathbf M)$ 以 $t$ 的一次阶展开，并利用 $\det(\mathbf A+d\mathbf A)=\det\mathbf A\,\det(\mathbf I+\mathbf A^{-1}d\mathbf A)$ 推导 Jacobi 公式 $d\det\mathbf A=\det\mathbf A\,\operatorname{tr}(\mathbf A^{-1}d\mathbf A)$，适用于可逆 $\mathbf A$。结合 :eqref:`eq_mdl-differential-rule` 得出 $\nabla_{\mathbf A}\log|\det\mathbf A|=\mathbf A^{-\top}$。为什么 $\det\mathbf A$ 的符号无关紧要？
    1. 对随机可逆 $3\times3$ 矩阵用 `np.linalg.slogdet` 的中心差分检查该恒等式。
    1. 当 $\mathbf A$ 接近奇异矩阵时，梯度的范数如何表现？这对一个权重矩阵近乎奇异的流层意味着什么？

1. **谱范数的梯度。** ● 谱归一化 :cite:`Miyato.Kataoka.Koyama.ea.2018` 将网络中每个重量矩阵 $\mathbf W$ 除以其最大奇异值 $\sigma_1(\mathbf W)$，因此训练对 $\sigma_1$ 求导。
    1. 设 $\mathbf S$ 为带有单个特征值 $\lambda$ 和单位特征向量 $\mathbf q$ 的实对称矩阵，将其扰动为 $\mathbf S+t\mathbf E$，其中 $\mathbf E$ 对称。假设 $\lambda(t)$ 和 $\mathbf q(t)$ 在 $t=0$ 附近可微（隐函数定理给出这一点，因为 $\lambda$ 是单值），定义为 $(\mathbf S+t\mathbf E)\mathbf q=\lambda\mathbf q$ 和 $\mathbf q^\top\mathbf q=1$。在 $t=0$ 处对两个方程求导以展示 Hellmann–Feynman 定理 $\lambda'(0)=\mathbf q^\top\mathbf E\,\mathbf q$，并针对内积 $\operatorname{tr}(\mathbf A^\top\mathbf B)$ 给出 $\nabla_{\mathbf S}\lambda$。
    1. 将 (a) 应用于 $\sigma_1(\mathbf W)^2=\lambda_{\max}(\mathbf W^\top\mathbf W)$，以显示当 $\sigma_1>0$ 是单值时 $\nabla_{\mathbf W}\sigma_1=\mathbf u_1\mathbf v_1^\top$，其中 $\mathbf u_1$ 和 $\mathbf v_1$ 是最大的左奇异向量和右奇异向量。为什么需要 $\sigma_1>0$？考虑 $\mathbf W=\mathbf w\in\mathbb R^{n\times1}$ 靠近 $\mathbf w=\mathbf 0$ 的情况。在随机 $5\times3$ 矩阵上用 NumPy 中心差分检查该公式。
    1. 计算小正负 $t$ 的 $\sigma_1(\mathbf I+t\operatorname{diag}(1,-1))$。$\sigma_1$ 在 $2\times2$ 单位矩阵处可微吗？哪个 (a) 的假设失败了？

    *改编自 Alan Edelman 和 Steven G. Johnson，《机器学习及其以后的矩阵微积分，问题集 2》，MIT 18.S096，IAP 2023，问题 3。*

:begin_tab:`mxnet`
:end_tab:

:begin_tab:`pytorch`
:end_tab:

:begin_tab:`tensorflow`
:end_tab:

:begin_tab:`jax`
:end_tab:

[Discussions](https://d2l.discourse.group/t/36857)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §34.4]{.kicker}

矩阵微积分<br>**雅可比矩阵 · 链式法则与乘法顺序 · 微分方法 · 层后向规则（VJP） · softmax 与交叉熵**
:::
:::

::: {.slide title="从标量节点到向量和矩阵层"}
[Motivation]{.kicker}

::: {.cols .vc}
::: {.col}
- **2-2-1 ReLU 网络在 $\mathbf{x} = (1, 1)^\top$ 处：** $g(\mathbf{x}) = \mathbf{w}_2^\top\boldsymbol{\varphi}(\mathbf{W}_1\mathbf{x} + \mathbf{b})$ 给出 $\mathbf{a} = (3, -2)^\top$、$\mathbf{h} = (3, 0)^\top$ 和 $g = 6$。
- **三种不同的导数形状：** 输入雅可比矩阵 $\partial g/\partial\mathbf{x} \in \mathbb{R}^{1 \times 2}$、重量梯度 $\nabla_{\mathbf{W}_1}g \in \mathbb{R}^{2 \times 2}$ 和隐藏层雅可比矩阵 $\partial\mathbf{h}/\partial\mathbf{x} \in \mathbb{R}^{2 \times 2}$。
- **转置错误风险：** 在平方重量矩阵上缺少转置不会触发形状错误；微分方法可防止此问题。
:::

::: {.col .fig .big}
@fig:ch34-calc-three-deriv-shapes
:::
:::
:::

::: {.slide title="雅可比矩阵：向量函数的最佳线性映射"}
[Definition & Entries]{.kicker}

::: {.cols .vc}
::: {.col}
- **一阶向量线性化：** $\mathbf{f}(\mathbf{x} + \boldsymbol{\delta}) = \mathbf{f}(\mathbf{x}) + \mathbf{J}_{\mathbf{f}}(\mathbf{x})\boldsymbol{\delta} + o(\|\boldsymbol{\delta}\|)$，其中 $[\mathbf{J}_{\mathbf{f}}(\mathbf{x})]_{ij} = \frac{\partial f_i}{\partial x_j}(\mathbf{x}) \in \mathbb{R}^{m \times n}$。
- **行与列视角：** 第 $i$ 行是 $\nabla f_i(\mathbf{x})^\top$；第 $j$ 列是 $\partial\mathbf{f}/\partial x_j$。
- **曲线映射 $(x+\sin y, y+x^2/2)^\top$ 在 $(0.5, 0.5)^\top$ 处：** $\mathbf{J}_{\mathbf{f}} = \left(\begin{smallmatrix}1 & \cos 0.5 \\ 0.5 & 1\end{smallmatrix}\right)$。
:::

::: {.col .fig .big}
@fig:ch34-calc-jacobian-grid
:::
:::
:::

::: {.slide title="雅可比矩阵几何：圆映射为椭圆"}
[Singular Value Distortion]{.kicker}

::: {.cols .vc}
::: {.col}
- **局部仿射扭曲：** 在 $\mathbf{x}_0 = (0.5, 0.5)^\top$ 附近，$\mathbf{f}(\mathbf{x}_0 + \boldsymbol{\delta})$ 像线性变换 $\mathbf{f}(\mathbf{x}_0) + \mathbf{J}(\mathbf{x}_0)\boldsymbol{\delta}$ 一样作用。
- **奇异值决定半轴：** 任何矩阵将半径为 $r$ 的圆映射为半轴为 $r\sigma_1$ 和 $r\sigma_2$ 的椭圆，其中 $\sigma_1 \approx 1.706$ 和 $\sigma_2 \approx 0.329$ 是 $\mathbf{J}(\mathbf{x}_0)$ 的奇异值。
- **间隙的二次收敛：** 在半径 $r = 0.35$ 处，真实图像（蓝色）与雅可比椭圆（橙色虚线）的最大偏差为 $0.061$；将半径减半到 $r = 0.175$ 使间隙减小四倍至 $0.015$。
:::

::: {.col .fig}
![](../img/mdl-cal-jacobian-ellipse.svg){width=100%}
:::
:::
:::

::: {.slide title="验证雅可比矩阵二阶余项衰减"}
[Empirical Check]{.kicker}

将步长 $\boldsymbol{\delta}$ 逐次缩小十倍，可确认相对线性近似误差 $\|\mathbf{f}(\mathbf{x}_0 + \boldsymbol{\delta}) - \mathbf{f}(\mathbf{x}_0) - \mathbf{J}(\mathbf{x}_0)\boldsymbol{\delta}\| / \|\boldsymbol{\delta}\|$ 随 $\|\boldsymbol{\delta}\|$ 线性消失：

@!matrix-calculus-autodiff-jacobian-finite-diff

::: {.d2l-note .rule}
**雅可比矩阵的充分条件：** 如同 §{sec_mdl-multivariable_calculus} 中所述，偏导数的存在本身不够（$2xy/(x^2+y^2)$ 在 $\mathbf{0}$ 处没有雅可比矩阵）；若所有偏导数 $\partial f_i / \partial x_j$ 在 $\mathbf{x}$ 附近**连续**，则 $\mathbf{f}$ 在 $\mathbf{x}$ 处可微，且光滑（$C^2$）映射具有 $O(\|\boldsymbol{\delta}\|^2)$ 误差。
:::
:::

::: {.slide title="分子与分母布局及形状规则"}
[Shape Conventions]{.kicker}

::: {.cols .vc}
::: {.col}
- **雅可比矩阵 $\mathbf{J}_{\mathbf{f}} \in \mathbb{R}^{m \times n}$（分子布局）：** 可直接通过 $\mathbf{J}_{\mathbf{g}}\mathbf{J}_{\mathbf{f}}$ 组合，无需转置。
- **梯度 $\nabla_{\mathbf{X}} f$（黄金形状不变量）：** 始终与 $\mathbf{X}$ 的精确形状匹配（列 $\mathbb{R}^{n \times 1}$ 或矩阵 $\mathbb{R}^{p \times q}$），通过 $df = \langle \nabla_{\mathbf{X}} f, d\mathbf{X}\rangle$ 实现。
- **Hessian $\mathbf{H}_f = \mathbf{J}_{\nabla f} \in \mathbb{R}^{n \times n}$：** 梯度映射的雅可比矩阵。
:::

::: {.col .fig .big}
@fig:ch34-calc-shape-conventions
:::
:::
:::

::: {.slide title="雅可比矩阵链式法则：矩阵乘法"}
[Composition of Maps]{.kicker}

::: {.cols .vc}
::: {.col}
- **矩阵链式法则：** 若 $\mathbf{f} : \mathbb{R}^n \to \mathbb{R}^p$ 和 $\mathbf{g} : \mathbb{R}^p \to \mathbb{R}^m$ 可微，则 $\mathbf{J}_{\mathbf{g} \circ \mathbf{f}}(\mathbf{x}) = \mathbf{J}_{\mathbf{g}}(\mathbf{f}(\mathbf{x}))\,\mathbf{J}_{\mathbf{f}}(\mathbf{x})$。
- **三行证明：** $\boldsymbol{\eta} = \mathbf{A}\boldsymbol{\delta} + o(\|\boldsymbol{\delta}\|) \implies \mathbf{g}(\mathbf{y}+\boldsymbol{\eta}) = \mathbf{g}(\mathbf{y}) + \mathbf{B}\mathbf{A}\boldsymbol{\delta} + o(\|\boldsymbol{\delta}\|)$。
- **路径和联系：** $[\mathbf{B}\mathbf{A}]_{ik} = \sum_{j=1}^p \frac{\partial g_i}{\partial y_j}\frac{\partial f_j}{\partial x_k}$。
:::

::: {.col .fig .big}
@fig:ch34-calc-jacobian-chain-proof
:::
:::
:::

::: {.slide title="多层感知机的雅可比矩阵"}
[Layer Factors]{.kicker}

::: {.cols .vc}
::: {.col}
- **我们的 2-2-1 $\mathrm{ReLU}$ 网络中的三个组合层：**
  1. 仿射层 $\mathbf{a} = \mathbf{W}_1\mathbf{x} + \mathbf{b}$ 具有雅可比矩阵 $\mathbf{J}_1 = \mathbf{W}_1$。
  2. 逐元素 $\mathrm{ReLU}$ $\mathbf{h} = \boldsymbol{\varphi}(\mathbf{a})$ 解耦坐标，因此其雅可比矩阵为对角矩阵：$\mathbf{J}_2 = \operatorname{diag}(\mathbf{m})$，其中掩码指示器 $m_i = \mathbf{1}(a_i > 0)$。
  3. 输出层 $g = \mathbf{w}_2^\top \mathbf{h}$ 具有 $1 \times 2$ 行雅可比矩阵 $\mathbf{J}_3 = \mathbf{w}_2^\top$。
- **在 $\mathbf{x} = (1, 1)^\top$ 处（$\mathbf{a} = (3, -2)^\top$，$\mathbf{m} = (1, 0)^\top$）：** 乘积给出 $(2, 4)$：
  $$\mathbf{J}_g(\mathbf{x}) = \mathbf{w}_2^\top \operatorname{diag}(\mathbf{m})\,\mathbf{W}_1$$
:::

::: {.col .fig}
![](../img/mdl-cal-relu-net-jacobian.svg){width=100%}
:::
:::
:::

::: {.slide title="检查 2-2-1 网络雅可比矩阵"}
[Autograd Verification]{.kicker}

对于 $K$ 层网络 $\mathbf{f} = \mathbf{f}_K \circ \cdots \circ \mathbf{f}_1$，迭代链式法则得到 $\mathbf{J} = \mathbf{J}_K \mathbf{J}_{K-1} \cdots \mathbf{J}_1$，将重量矩阵 $\mathbf{W}_k$ 与 $O(n)$ 对角激活掩码 $\operatorname{diag}(\boldsymbol{\varphi}_k')$ 交错：

@mdl-matrix-calculus-the-jacobian-of-a-network
:::

::: {.slide title="深层雅可比乘积：范数消失与爆炸"}
[Spectral Scaling]{.kicker}

::: {.cols .vc}
::: {.col}
- **指数级深度缩放（$\mathbf{J} = \mathbf{J}_K \cdots \mathbf{J}_1$）：** 对重复的 $\mathbf{W} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$，$\mathbf{W}^K = \mathbf{V}\boldsymbol{\Lambda}^K\mathbf{V}^{-1}$ 以 $|\lambda_{\max}|^K$ 缩放。
- **深度 $K = 50$ 时：** $|\lambda_{\max}| = 0.9 \implies 0.9^{50} \approx 0.005$（消失）；$|\lambda_{\max}| = 1.1 \implies 1.1^{50} \approx 117$（爆炸）。
- **输入与重量梯度：** $\mathbf{J}_K \cdots \mathbf{J}_1$ 给出 $\partial g/\partial\mathbf{x}$；训练需要 $\nabla_{\mathbf{W}_k}\ell$。
:::

::: {.col .fig .big}
@fig:ch34-calc-deep-jacobian-norms
:::
:::
:::

::: {.slide title="结合律与 670 倍代价差距"}
[Multiplication Order]{.kicker}

::: {.cols .vc}
::: {.col}
- **相同乘积，不同括号方式：** 对标量损失 $\ell$，我们将 $1 \times h$ 行向量 $\mathbf{u}^\top = \partial\ell/\partial\mathbf{h}_3$ 乘入 $\mathbf{J}_3\mathbf{J}_2\mathbf{J}_1$（其中 $h = n = 1000$）。
- **从左到右（反向模式 / VJP）：** $(((\mathbf{u}^\top \mathbf{J}_3)\mathbf{J}_2)\mathbf{J}_1)$ 使每个中间结果都是 $1 \times h$ 行向量：三个矩阵-向量乘积代价为 $h^2 + h^2 + hn = 3 \times 10^6$ 次乘法。
- **从右到左（矩阵-矩阵陷阱）：** 先形成 $\mathbf{J}_2\mathbf{J}_1$ 和 $\mathbf{J}_3(\mathbf{J}_2\mathbf{J}_1)$，代价为 $2h^2n + hn = 2.001 \times 10^9$ 次乘法——**减速 $667\times$（$2h/3$）**。
:::

::: {.col .fig}
![](../img/mdl-cal-jacobian-chain-order.svg){width=100%}
:::
:::
:::

::: {.slide title="微分方法：一条规则代替查表"}
[First-Order Differentials]{.kicker}

::: {.cols .vc}
::: {.col}
- **第一步：展开 $df$：** 应用线性性、矩阵乘积规则 $d(\mathbf{A}\mathbf{B}) = (d\mathbf{A})\mathbf{B} + \mathbf{A}(d\mathbf{B})$、转置 $d(\mathbf{A}^\top) = (d\mathbf{A})^\top$ 和逐元素 $d\varphi(\mathbf{X}) = \varphi'(\mathbf{X})\odot d\mathbf{X}$。
- **第二步：匹配标准内积：** 重新排列为 $df = \langle \mathbf{M}, d\mathbf{X}\rangle = \operatorname{tr}(\mathbf{M}^\top d\mathbf{X})$ 并读出 $\nabla_{\mathbf{X}} f = \mathbf{M}$。
:::

::: {.col .fig .big}
@fig:ch34-calc-differential-recipe
:::
:::
:::

::: {.slide title="用于隔离 dX 的迹移动规则"}
[Adjoint Algebra]{.kicker}

::: {.cols .vc}
::: {.col}
- **循环迹恒等式（$\operatorname{tr}(\mathbf{U}\mathbf{V}) = \operatorname{tr}(\mathbf{V}\mathbf{U})$）：**
  - 左乘数：$\langle \mathbf{A}, \mathbf{B}\mathbf{C}\rangle = \langle \mathbf{B}^\top\mathbf{A}, \mathbf{C}\rangle$。
  - 右乘数：$\langle \mathbf{A}, \mathbf{B}\mathbf{C}\rangle = \langle \mathbf{A}\mathbf{C}^\top, \mathbf{B}\rangle$。
  - Hadamard 掩码：$\langle \mathbf{A}, \mathbf{B} \odot \mathbf{C}\rangle = \langle \mathbf{A} \odot \mathbf{B}, \mathbf{C}\rangle$。
:::

::: {.col .fig .big}
@fig:ch34-calc-trace-move-rule
:::
:::
:::

::: {.slide title="推导线性、二次和最小二乘梯度"}
[Worked Derivations]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 线性形式 $\mathbf{a}^\top\mathbf{x}$：** $df = \langle \mathbf{a}, d\mathbf{x}\rangle \implies \nabla_{\mathbf{x}}(\mathbf{a}^\top\mathbf{x}) = \mathbf{a}$。
- **2. 二次形式 $\mathbf{x}^\top\mathbf{A}\mathbf{x}$：** $df = \langle (\mathbf{A} + \mathbf{A}^\top)\mathbf{x}, d\mathbf{x}\rangle \implies \nabla_{\mathbf{x}}(\mathbf{x}^\top\mathbf{A}\mathbf{x}) = (\mathbf{A} + \mathbf{A}^\top)\mathbf{x}$（仅当 $\mathbf{A} = \mathbf{A}^\top$ 时才等于 $2\mathbf{A}\mathbf{x}$）。
- **3. 最小二乘 $\|\mathbf{W}\mathbf{x} - \mathbf{y}\|_2^2$：** $d\ell = \langle 2\mathbf{r}\mathbf{x}^\top, d\mathbf{W}\rangle \implies \nabla_{\mathbf{W}}\ell = 2(\mathbf{W}\mathbf{x} - \mathbf{y})\mathbf{x}^\top$。
:::

::: {.col .fig .big}
@fig:ch34-calc-worked-matrix-grads
:::
:::
:::

::: {.slide title="健全性检查：形状、1×1 标量和非对称测试"}
[Debugging Matrix Gradients]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 形状检查：** 捕捉矩形矩阵上的缺失转置（$p \neq q$），但遗漏平方矩阵（$p = q$）。
- **2. $1 \times 1$ 标量检查：** 捕捉缺失的因子 2 和符号，但遗漏所有转置。
- **3. 非对称数值测试：** 在随机非对称平方矩阵上与自动微分比较能捕捉 *每个* 错误。
:::

::: {.col .fig .big}
@fig:ch34-calc-three-sanity-checks
:::
:::
:::

::: {.slide title="层的通用后向规则（VJP）"}
[Layer Adjoints]{.kicker}

::: {.cols .vc}
::: {.col}
- **无 $10^{12}$ 条目张量雅可比矩阵：** 层 $\mathbf{Y} = \mathbf{F}(\mathbf{X})$ 直接将上游伴随 $\bar{\mathbf{Y}} = \nabla_{\mathbf{Y}}\ell$ 映射到 $\bar{\mathbf{X}} = \nabla_{\mathbf{X}}\ell$。
- **伴随对偶恒等式：** $\bar{\mathbf{X}}$ 是唯一使得对所有 $d\mathbf{X}$ 都有 $\langle \bar{\mathbf{X}}, d\mathbf{X}\rangle = \langle \bar{\mathbf{Y}}, d\mathbf{Y}\rangle$ 成立的矩阵。
- **向量 VJP：** 当 $d\mathbf{y} = \mathbf{J}\,d\mathbf{x}$ 时，$\bar{\mathbf{x}} = \mathbf{J}^\top\bar{\mathbf{y}}$。
:::

::: {.col .fig .big}
@fig:ch34-calc-layer-vjp-duality
:::
:::
:::

::: {.slide title="批量矩阵乘法的后向规则"}
[Core MLP Primitives]{.kicker}

::: {.cols .vc}
::: {.col}
- **批量矩阵乘法（$\mathbf{Y} = \mathbf{X}\mathbf{W}$）：** $\langle \bar{\mathbf{Y}}, (d\mathbf{X})\mathbf{W} + \mathbf{X}(d\mathbf{W})\rangle$ 立即给出 $\bar{\mathbf{X}} = \bar{\mathbf{Y}}\mathbf{W}^\top$ 和 $\bar{\mathbf{W}} = \mathbf{X}^\top\bar{\mathbf{Y}}$。
- **逐元素与偏差规则：** $\mathbf{Y} = \boldsymbol{\varphi}(\mathbf{X}) \implies \bar{\mathbf{X}} = \varphi'(\mathbf{X}) \odot \bar{\mathbf{Y}}$；$\mathbf{Z} = \mathbf{Y} + \mathbf{1}\mathbf{b}^\top \implies \bar{\mathbf{b}} = \bar{\mathbf{Z}}^\top\mathbf{1}$。
:::

::: {.col .fig .big}
@fig:ch34-calc-batched-matmul-vjp
:::
:::
:::

::: {.slide title="在代码中捕捉平方矩阵转置错误"}
[Numerical Verification]{.kicker}

我们可以直接通过在随机 **方非对称** $3\times3$ 矩阵上对标量探针 $s = \langle \bar{\mathbf{Y}}, \mathbf{X}\mathbf{W}\rangle$ 求导，并与相同形状的合理转置错误并排检验，来测试矩阵乘积后向规则：

@!mdl-matrix-calculus-autodiff-a-few-key-identities-derived-not-tabulated-1

::: {.d2l-note}
每个导出规则打印 `True`，而每个合理错误猜测（`2 A x`、`Ybar W` 和 `(X^T Ybar)^T`）打印 `False`。始终在非对称矩阵上测试自定义后向规则。
:::
:::

::: {.slide title="逐步跟踪 2-2-1 网络的所有重量梯度"}
[Complete Layer Sweep]{.kicker}

在 $\mathbf{x} = (1, 1)^\top$ 处（$\mathbf{a} = (3, -2)^\top$，掩码 $\mathbf{m} = (1, 0)^\top$，$\mathbf{h} = (3, 0)^\top$）从 $\bar{g} = 1$ 开始应用三个局部 VJP 规则向后传递，可得 2-2-1 网络的每个参数梯度：

1. **输出层 $g = \mathbf{w}_2^\top\mathbf{h}$：** $\bar{\mathbf{h}} = \bar{g}\mathbf{w}_2 = (2, -1)^\top$ 和 $\bar{\mathbf{w}}_2 = \bar{g}\mathbf{h} = (3, 0)^\top$。
2. **ReLU 与偏差：** $\bar{\mathbf{h}} = \boldsymbol{\varphi}(\mathbf{a})$，$\bar{\mathbf{a}} = \mathbf{m} \odot \bar{\mathbf{h}} = (2, 0)^\top$ 和 $\bar{\mathbf{b}} = \bar{\mathbf{a}} = (2, 0)^\top$。
3. **第一个线性层：** $\bar{\mathbf{W}}_1 = \bar{\mathbf{a}}\mathbf{x}^\top = \begin{pmatrix} 2 & 2 \\ 0 & 0 \end{pmatrix}$ 和 $\bar{\mathbf{x}} = \mathbf{W}_1^\top\bar{\mathbf{a}} = (2, 4)^\top$。

@!mdl-matrix-calculus-backward-rules-of-a-layer-1
:::

::: {.slide title="Softmax 雅可比矩阵与 Log-Sum-Exp 凸性"}
[Classifier Derivatives]{.kicker}

::: {.cols .vc}
::: {.col}
- **Softmax 雅可比矩阵：** 对 $p_i = e^{z_i}/\sum_k e^{z_k}$ 求导得到 $\mathbf{J}_{\operatorname{softmax}}(\mathbf{z}) = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$，零向量 $\mathbf{1}$ 来自平移不变性。
- **LSE 凸性的统计证明：** 由于 $\mathbf{p} = \nabla\operatorname{LSE}(\mathbf{z})$，$\mathbf{v}^\top\mathbf{H}_{\operatorname{LSE}}\mathbf{v} = \operatorname{Var}_{I \sim \mathbf{p}}(v_I) \ge 0$ 处处成立。
:::

::: {.col .fig .big}
@fig:ch34-calc-softmax-jacobian-var
:::
:::
:::

::: {.slide title="Softmax + 交叉熵折叠为 p − y"}
[Logit Gradient]{.kicker}

::: {.cols .vc}
::: {.col}
- **$1/p_i$ 的干净抵消：** 将 $\frac{\partial\ell}{\partial p_i} = -\frac{y_i}{p_i}$ 乘入 $\mathbf{J}_{\operatorname{softmax}} = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$ 抵消分母中的 $p_i$。
- **Logit 梯度公式：** $\nabla_{\mathbf{z}}\ell = \bigl(\sum_{i=1}^C y_i\bigr)\mathbf{p} - \mathbf{y}$，当 $\sum_{i=1}^C y_i = 1$ 时折叠为 $\mathbf{p} - \mathbf{y}$。
:::

::: {.col .fig .big}
@fig:ch34-calc-softmax-ce-cancel
:::
:::
:::

::: {.slide title="验证 Softmax 谱与两热目标陷阱"}
[Code Verification]{.kicker}

在 logits $\mathbf{z} = (1, -0.5, 2)^\top$ 处，softmax 雅可比矩阵具有一个零特征值（沿 $\mathbf{1}$）和两个正特征值，而未归一化的两热目标 $\mathbf{y} = (1, 1, 0)^\top$（$\sum_i y_i = 2$）的梯度为 $2\mathbf{p} - \mathbf{y}$，而非 $\mathbf{p} - \mathbf{y}$：

@!matrix-calculus-autodiff-softmax-jacobian
:::

::: {.slide title="概念检查：矩阵微积分"}
[Review & Practice]{.kicker}

利用微分方法、迹移动规则和雅可比矩阵链式法则回答以下三个问题：

1. **矩阵分解梯度：** 对损失 $\ell(\mathbf{U}, \mathbf{V}) = \tfrac{1}{2}\|\mathbf{U}\mathbf{V} - \mathbf{X}\|_F^2$，其中残差 $\mathbf{R} = \mathbf{U}\mathbf{V} - \mathbf{X} \in \mathbb{R}^{m \times n}$、$\mathbf{U} \in \mathbb{R}^{m \times r}$、$\mathbf{V} \in \mathbb{R}^{r \times n}$，利用 $d\ell = \langle \mathbf{R}, (d\mathbf{U})\mathbf{V} + \mathbf{U}(d\mathbf{V})\rangle$ 求 $\nabla_{\mathbf{U}}\ell$ 和 $\nabla_{\mathbf{V}}\ell$。
1. **Softmax VJP 复杂度：** 在 C 个类别/标记上的自注意中，形成 $\mathbf{J}_{\operatorname{softmax}} \in \mathbb{R}^{C \times C}$ 并将其乘以 $\mathbf{u}$ 需要 $O(C^2)$ 操作。不形成 $\mathbf{J}$ 的情况下，$\mathbf{J}_{\operatorname{softmax}}^\top\mathbf{u} = (\operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top)\mathbf{u}$ 能以多快计算？
1. **死 ReLU 参数：** 在我们的 2-2-1 $\mathrm{ReLU}$ 网络中，在 $\mathbf{x} = (1, 1)^\top$ 处，隐藏单元 2 的预激活为 $a_2 = -2 < 0$。此示例中单元 2 的哪些参数收到非零梯度？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 应用迹移动规则得到 $d\ell = \langle \mathbf{R}\mathbf{V}^\top, d\mathbf{U}\rangle + \langle \mathbf{U}^\top\mathbf{R}, d\mathbf{V}\rangle$，所以 $\nabla_{\mathbf{U}}\ell = \mathbf{R}\mathbf{V}^\top \in \mathbb{R}^{m \times r}$ 和 $\nabla_{\mathbf{V}}\ell = \mathbf{U}^\top\mathbf{R} \in \mathbb{R}^{r \times n}$（均与其变量形状匹配）。
1. 将 $(\operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top)\mathbf{u}$ 改写为 $\mathbf{p} \odot \bigl(\mathbf{u} - (\mathbf{p}^\top\mathbf{u})\mathbf{1}\bigr)$，只需一次点积 $\mathbf{p}^\top\mathbf{u}$、一次广播减法和一次逐元素乘法：**$O(C)$ 时间与内存**，而非 $O(C^2)$。
1. **都没有：** $\bar{\mathbf{W}}_1$ 的第 2 行是 $(0, 0)$，$\bar{b}_2 = 0$（因为 $m_2 = 0$），且 $\bar{w}_{2,2} = h_2 = 0$。如果一个 $\mathrm{ReLU}$ 单元在整个训练集上都为负，梯度下降永远不会更新其权重（“死 $\mathrm{ReLU}$”）。
:::
:::

::: {.slide title="总结：矩阵微积分与层后向规则"}
[Key Takeaways]{.kicker}

| 操作/概念 | 前向公式 | 雅可比 / 后向 VJP 规则 |
| :--- | :--- | :--- |
| **向量映射线性化** | $\mathbf{y} = \mathbf{f}(\mathbf{x}) : \mathbb{R}^n \to \mathbb{R}^m$ | $\mathbf{f}(\mathbf{x}+\boldsymbol{\delta}) \approx \mathbf{f}(\mathbf{x}) + \mathbf{J}_{\mathbf{f}}\boldsymbol{\delta}$，$[\mathbf{J}_{\mathbf{f}}]_{ij} = \frac{\partial f_i}{\partial x_j}$ |
| **链式法则与 VJP 顺序** | $\mathbf{f} = \mathbf{f}_K \circ \cdots \circ \mathbf{f}_1$ | $\mathbf{u}^\top\mathbf{J} = ((\mathbf{u}^\top\mathbf{J}_K)\cdots)\mathbf{J}_1$（$O(Kh^2)$ 对比从右到左的 $O(Kh^3)$） |
| **微分与移动规则** | $df = \langle \nabla_{\mathbf{X}}f, d\mathbf{X}\rangle = \operatorname{tr}((\nabla_{\mathbf{X}}f)^\top d\mathbf{X})$ | $\langle \mathbf{A}, \mathbf{B}\mathbf{C}\rangle = \langle \mathbf{B}^\top\mathbf{A}, \mathbf{C}\rangle$ $= \langle \mathbf{A}\mathbf{C}^\top, \mathbf{B}\rangle$ |
| **二次型** | $f(\mathbf{x}) = \mathbf{x}^\top\mathbf{A}\mathbf{x}$ | $\nabla_{\mathbf{x}} f = (\mathbf{A} + \mathbf{A}^\top)\mathbf{x}$（仅当 $\mathbf{A} = \mathbf{A}^\top$ 时才等于 $2\mathbf{A}\mathbf{x}$） |
| **批量线性层** | $\mathbf{Y} = \mathbf{X}\mathbf{W} + \mathbf{1}\mathbf{b}^\top$ | $\bar{\mathbf{X}} = \bar{\mathbf{Y}}\mathbf{W}^\top$，$\bar{\mathbf{W}} = \mathbf{X}^\top\bar{\mathbf{Y}}$，$\bar{\mathbf{b}} = \bar{\mathbf{Y}}^\top\mathbf{1}$ |
| **逐元素激活** | $\mathbf{Y} = \boldsymbol{\varphi}(\mathbf{X})$ | $\bar{\mathbf{X}} = \varphi'(\mathbf{X}) \odot \bar{\mathbf{Y}}$（对角掩码，$O(n)$ 操作） |
| **Softmax 与交叉熵** | $\mathbf{p} = \operatorname{softmax}(\mathbf{z})$，$\ell = -\mathbf{y}^\top\log\mathbf{p}$ | $\mathbf{J}_{\operatorname{softmax}} = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$；$\nabla_{\mathbf{z}}\ell = \mathbf{p} - \mathbf{y}$（当 $\sum_i y_i = 1$ 时）|
:::
