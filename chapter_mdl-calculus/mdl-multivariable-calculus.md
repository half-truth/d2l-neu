# 多变量微积分
:label:`sec_mdl-multivariable_calculus`

在上一节中，我们把损失看作单个权重的函数，其余权重都固定不动。真正的训练从不这样工作：梯度下降的每一步都会同时调整所有权重，因此我们需要知道损失对一次联合扰动的响应，以及哪一次联合扰动能让它下降得最快。每个权重都有一个斜坡，光有上百万个独立的斜坡也回答不了这两个问题。

然而，只要满足一个适度的假设，这些斜坡就能同时回答这两个问题。当损失可微时，斜坡组成的向量——叫做 *梯度*（gradient）——能一次性预测每一次微小联合扰动的一阶影响，并指出最陡上升的方向。要进一步区分局部极小点和鞍点，我们需要一张对称的二阶导数表，即 *Hessian*（黑森矩阵），它度量曲面如何弯曲。本节将阐述这两个对象对多元函数所能告诉我们的内容。计算机如何为大型网络实际计算梯度，是另一个问题，由 :numref:`sec_mdl-chain-rule-graphs` 接下来承担。

:numref:`sec_calculus` 已陈述了求导规则并把梯度付诸使用。此处我们奠基，如同 :numref:`sec_mdl-single_variable_calculus` 为单变量所做的那样：证明线性近似何时成立，以及二阶导数如何分类临界点。两个结果贯穿整个节：多变量线性模型和二阶导数检验。关于切平面的短小小节，以及结尾的拉格朗日乘数法材料，在首次阅读时可以安全跳过。在整个节中，我们都会用一个运行示例来检验每个观点：两个变量的 log-sum-exp 函数 $f(x, y) = \log(e^x + e^y)$，在 $(0, \log 2)$ 处计算。它的梯度将证明是熟悉的 softmax。

## 偏导数与梯度

### 偏导数

如果冻结除 $w_1$ 以外的所有权重，损失就变成一个单变量函数。它的普通导数就是 *偏导数*（partial derivative）$\partial\ell/\partial w_1$，来自 :numref:`sec_calculus`；几何上，它是只改变 $w_1$ 时所得的 $\ell$ 图像的一维切片的斜坡。正如单变量微积分中一样，这个斜坡预测了仅对 $w_1$ 作一个小扰动 $\epsilon_1$ 的影响，

$$\ell(w_1+\epsilon_1, w_2, \ldots, w_N) \approx \ell(w_1, w_2, \ldots, w_N) + \epsilon_1 \frac{\partial \ell}{\partial w_1}(w_1, w_2, \ldots, w_N).$$
:eqlabel:`eq_mdl-part_der`

让我们计算运行示例 $f(x, y) = \log(e^x + e^y)$ 的偏导数。保持 $y$ 不变并对 $x$ 求导，得到 $\partial f/\partial x = e^x/(e^x+e^y)$，对称地，$\partial f/\partial y = e^y/(e^x+e^y)$。在点 $(0, \log 2)$ 处，我们有 $e^x = 1$ 和 $e^y = 2$，所以 $f(0, \log 2) = \log 3 \approx 1.0986$，$\partial f/\partial x = \tfrac13$，$\partial f/\partial y = \tfrac23$。换句话说，单独扰动 $y$ 使 $f$ 上升的速度是单独扰动 $x$ 的两倍。

### 可微性与梯度
:label:`subsec_mdl-gradient`

偏导数告诉我们沿每个坐标轴一次一个方向的斜坡，但它们不能自动告诉我们当所有坐标同时移动时会发生什么，例如我们从 $(0, \log 2)$ 沿 $\boldsymbol{\epsilon} = (0.01, -0.03)$ 迈出一步。很自然地猜测两个坐标方向的变化会简单相加，给出 $\tfrac13 \cdot 0.01 + \tfrac23 \cdot (-0.03)$。这个猜测对 $f$ 在该点附近的行为是一个很强的主张，并且需要一个假设。

该假设是：在 $\mathbf{w}$ 附近，函数 $\ell$ 看起来近似线性，误差消失得比步长更快。形式上，我们说 $\ell$ 在 $\mathbf{w}$ 处 *可微*（differentiable），如果存在一个线性映射 $\Lambda$，使得

$$
\ell(\mathbf{w} + \boldsymbol{\epsilon}) = \ell(\mathbf{w}) + \Lambda(\boldsymbol{\epsilon}) + o(\|\boldsymbol{\epsilon}\|),
$$
:eqlabel:`eq_mdl-differentiable`

其中 $o(\|\boldsymbol{\epsilon}\|)$ 表示任意满足：除以 $\|\boldsymbol{\epsilon}\|$ 后趋于零的余项，当 $\boldsymbol{\epsilon} \to \mathbf{0}$ 时。

只要这样的线性映射 $\Lambda$ 存在，偏导数就完全确定了它。将 $\boldsymbol{\epsilon} = h\mathbf{e}_i$ 代入 :eqref:`eq_mdl-differentiable`，两边同除以 $h$，再令 $h \to 0$，强制得到 $\Lambda(\mathbf{e}_i) = \partial\ell/\partial w_i$。由于 $\Lambda$ 是线性的，它对任意联合步长 $\boldsymbol{\epsilon}$ 的作用就固定下来了：

$$
\Lambda(\boldsymbol{\epsilon}) = \Lambda\Bigl(\sum_{i=1}^N \epsilon_i \mathbf{e}_i\Bigr) = \sum_{i=1}^N \epsilon_i \frac{\partial \ell}{\partial w_i} = \boldsymbol{\epsilon} \cdot \nabla_{\mathbf{w}} \ell,
\qquad
\nabla_{\mathbf{w}} \ell = \left[\frac{\partial \ell}{\partial w_1}, \ldots, \frac{\partial \ell}{\partial w_N}\right]^\top.
$$

我们称这个偏导数组成的列向量 $\nabla_{\mathbf{w}}\ell$ 为 $\ell$ 的 *梯度*（gradient）。将它代回 :eqref:`eq_mdl-differentiable`，得到多变量线性近似

$$\ell(\mathbf{w} + \boldsymbol{\epsilon}) = \ell(\mathbf{w}) + \boldsymbol{\epsilon}\cdot \nabla_{\mathbf{w}} \ell(\mathbf{w}) + o(\|\boldsymbol{\epsilon}\|).$$
:eqlabel:`eq_mdl-nabla_use`

将其与单变量近似 $f(x+\epsilon) \approx f(x) + \epsilon f'(x)$ 比较：形状完全相同，标量斜坡被矢量取代，普通乘法被点积取代。梯度是唯一一个向量，它的点积给出 $\ell$ 的第一阶变化。关于梯度的所有理解方式中，这是该记住的一个。在本书中，我们始终把梯度视为列向量。

回到运行示例，在 $(0, \log 2)$ 处我们有 $\nabla f = [\tfrac13, \tfrac23]^\top$。将 $\boldsymbol{\epsilon} = (0.01, -0.03)$ 代入 :eqref:`eq_mdl-nabla_use` 预测 $f(0.01, \log 2 - 0.03) \approx \log 3 + \tfrac13 \cdot 0.01 - \tfrac23 \cdot 0.03 \approx 1.081946$。注意在 *每个* 点 $(x, y)$ 上，$\nabla f$ 的两个分量都为正且和为一：log-sum-exp 的梯度就是 softmax $\mathbf{p} = \operatorname{softmax}(x, y)$，其分量为 $e^x/(e^x+e^y)$ 和 $e^y/(e^x+e^y)$。

值得停下来看看，可微性所要求的，不仅仅是偏导数的存在。考虑 $f(x, y) = 2xy/(x^2+y^2)$，并取 $f(0, 0) = 0$。沿两个坐标轴，$f$ 恒等于零，所以原点处两个偏导数都为 $0$，常数函数 $0$ 是唯一可能的线性模型。然而沿对角线 $x = y \neq 0$，无论我们离原点多近，$f(x, x) = 1$ 永远成立，所以任何线性近似都无法成立。这里 $f$ 在原点甚至不连续，练习 :exref:`ex_mdl-multivariable-calculus-no-gradient` 表明，即使是连续函数，拥有所有偏导数仍可能不可微。

幸运的是，我们很少需要直接检查 :eqref:`eq_mdl-differentiable`。一个方便的充分条件是：所有偏导数在 $\mathbf{w}$ 的一个邻域内存在，并且在 $\mathbf{w}$ 处连续 :cite:`Rudin.1976`。由于 log-sum-exp 的偏导数处处连续，它处处可微。

可微性的定义只承诺近似误差是 $o(\|\boldsymbol{\epsilon}\|)$，即缩小得比 $\|\boldsymbol{\epsilon}\|$ 更快。在实际中快多少？在运行下一个单元前，先猜一想：当我们把步长 $\boldsymbol{\epsilon} = (0.01, -0.03)$ 缩小到十分之一时，线性模型的误差缩小了多少倍？下面的实验用纯 NumPy 来检验。

```{.python .input #multivariable-calculus-imports}
#@tab mxnet
from mxnet import autograd, np as mnp, npx
import numpy as np
npx.set_np()
```

```{.python .input #multivariable-calculus-imports}
#@tab pytorch
import numpy as np
import torch
```

```{.python .input #multivariable-calculus-imports}
#@tab tensorflow
import numpy as np
import tensorflow as tf
```

```{.python .input #multivariable-calculus-imports}
#@tab jax
import numpy as np
import jax
from jax import numpy as jnp
```

```{.python .input #multivariable-calculus-higher-dimensional-differentiation}
def lse(xy):  # f(x, y) = log(e^x + e^y), computed stably
    return np.logaddexp(xy[0], xy[1])

def grad_lse(xy):  # its gradient, the softmax of (x, y)
    return np.exp(xy - lse(xy))

xy0 = np.array([0.0, np.log(2)])
print('gradient:', grad_lse(xy0))
for scale in [1, 0.1, 0.01]:
    eps = scale * np.array([0.01, -0.03])
    linear = lse(xy0) + eps @ grad_lse(xy0)
    true = lse(xy0 + eps)
    print(f'|eps| {np.linalg.norm(eps):.1e}: linear {linear:.8f}, '
          f'true {true:.8f}, gap {true - linear:.3e}')
```

在 $\|\boldsymbol{\epsilon}\| \approx 0.03$ 时，线性模型与真实值相差 $1.79 \times 10^{-4}$（只在第四位小数），每次将步长缩小十倍，差距都缩小一百倍。这意味着误差在步长中是二阶的，比可微性本身所保证的要严格得多。很快，Hessian 将让我们准确地预测这个差距（:numref:`subsec_mdl-second-order-taylor`）。

### 方向导数

到目前为止，我们使用梯度来预测小步长。它还能给出沿任何方向（不仅是坐标轴）的精确瞬时斜坡。取任意单位向量 $\mathbf{u}$，将 $\boldsymbol{\epsilon} = h\mathbf{u}$ 代入 :eqref:`eq_mdl-nabla_use`，两边同除以 $h$，再令 $h \to 0$。余项 $o(\|h\mathbf{u}\|)$ 消失，得到

$$
\lim_{h \to 0} \frac{\ell(\mathbf{w} + h\mathbf{u}) - \ell(\mathbf{w})}{h} = \mathbf{u} \cdot \nabla_{\mathbf{w}} \ell(\mathbf{w}).
$$
:eqlabel:`eq_mdl-directional-derivative`

左边的极限是沿 $\mathbf{u}$ 的 *方向导数*（directional derivative）；右边说它只是梯度在 $\mathbf{u}$ 上的投影。一个向量因此一次性编码了每一个可能方向上的斜坡。

对于在 $(0, \log 2)$ 处的运行示例，三个方向展示了完整的行为范围。沿对角线 $\mathbf{u} = (1, 1)/\sqrt{2}$，斜坡为 $(\tfrac13 + \tfrac23)/\sqrt{2} = 1/\sqrt{2} \approx 0.707$。事实上，这个斜坡在 *每个* 点都是一样的，因为 $f(x+t, y+t) = \log\bigl(e^t(e^x+e^y)\bigr) = f(x, y) + t$：沿对角线移动距离 $\sqrt{2}\,t$ 始终使 $f$ 上升 $t$。沿梯度的反方向，即 $\mathbf{u} = -(1, 2)/\sqrt{5}$，斜坡为 $-(\tfrac13 + \tfrac43)/\sqrt{5} = -\sqrt{5}/3 \approx -0.745$。最后，沿 $\mathbf{u} = (2, -1)/\sqrt{5}$，斜坡为 $(\tfrac23 - \tfrac23)/\sqrt{5} = 0$，所以 $f$ 在该方向上一阶不变。

## 梯度的几何

### 最陡下降
:label:`subsec_mdl-steepest-descent`

梯度下降（:numref:`sec_linear_regression`）将参数沿损失下降最快的方向移动一小段距离。由 :eqref:`eq_mdl-directional-derivative`，我们要找的单位向量 $\mathbf{v}$ 使其投影 $\mathbf{v}\cdot\nabla\ell$ 尽可能为负。:numref:`sec_calculus` 从 $\mathbf{v}$ 与梯度之间夹角的余弦识别出了这个方向；柯西–施瓦茨不等式给出了一个更简洁的证明，并确认该方向是唯一的。

**Proposition（最陡上升与下降）。** *在任何 $\nabla \ell \neq \mathbf{0}$ 的点，在所有单位向量 $\mathbf{v}$ 中，方向导数 $\mathbf{v}\cdot\nabla \ell$ 由 $\mathbf{v} = \nabla\ell/\|\nabla\ell\|$ 取得最大值，由 $\mathbf{v} = -\nabla\ell/\|\nabla\ell\|$ 取得最小值。因此 $+\nabla \ell$ 是最陡上升方向，$-\nabla \ell$ 是最陡下降方向。*

**Proof.** 柯西–施瓦茨不等式（:numref:`sec_mdl-geometry-linear-algebraic-ops`）指出 $|\mathbf{v}\cdot\mathbf{g}| \le \|\mathbf{v}\|\|\mathbf{g}\|$，当且仅当 $\mathbf{v}$ 与 $\mathbf{g}$ 共线时取等号。对于单位向量 $\mathbf{v}$ 和 $\mathbf{g} = \nabla \ell$，这可读作

$$
-\|\nabla \ell\| \;\le\; \mathbf{v}\cdot\nabla \ell \;\le\; \|\nabla \ell\|.
$$

每个边界都由与 $\nabla \ell$ 共线的单位向量唯一地达到：上界由 $\mathbf{v} = \nabla \ell/\|\nabla \ell\|$ 达到，下界由 $\mathbf{v} = -\nabla \ell/\|\nabla \ell\|$ 达到。$\blacksquare$

在我们的运行示例中，在 $(0, \log 2)$ 处，最陡下降方向是 $-(1, 2)/\sqrt{5}$，斜坡为 $-\|\nabla f\| = -\sqrt{5}/3 \approx -0.745$，这是前面刚计算过的三个斜坡中最负的一个。沿 $-\nabla_{\mathbf{w}} \ell$ 迈一步，给出了熟悉的梯度下降更新

$$
\mathbf{w} \leftarrow \mathbf{w} - \eta\,\nabla_{\mathbf{w}} \ell(\mathbf{w}).
$$

注意更新并不归一化梯度。其步长为 $\eta\|\nabla\ell\|，这自然会随梯度在极小点附近变小而缩小。

很容易忽略，命题中的“单位”指的是单位 *欧几里得* 长度，而这是一种建模选择，而非自然法则。如果我们改为约束每个坐标的步长最大绝对值为一，最陡下降步长就变成了逐坐标应用的 $-\operatorname{sign}(\nabla \ell)$。在 $(0, \log 2)$ 处，该步长为 $(-1, -1)$，斜坡为 $-(\tfrac13 + \tfrac23) = -1$。像 Adam 这样的自适应优化器，将更新的每个坐标除以其尺度的运行估计（:numref:`chap_optimization`），其行为与这个符号步长更像，而非像欧几里得最陡下降。练习 :exref:`ex_mdl-gradient-based-optimization-steepest-other-norms` 探讨了其他范数下的最陡下降。

### 梯度与水平集

我们也可以直接从等高线图中读取梯度，而无需讨论步长。$\ell$ 的一个 *水平集*（level set）是所有 $\ell$ 取固定值 $c$ 的点的集合。因为沿水平集移动保持 $\ell$ 不变，沿任何切向方向的方向导数应消失。

**Proposition（梯度正交于水平集）。** *设 $\ell$ 在 $\mathbf{x}$ 处可微。则 $\nabla \ell(\mathbf{x})$ 正交于通过 $\mathbf{x}$ 的水平集 $\{\mathbf{x}' : \ell(\mathbf{x}') = c\}$ 在 $\mathbf{x}$ 处的每个切向方向。*

**Proof.** 一个向量 $\mathbf{v}$ 若是 $\mathbf{x}$ 处水平集的 *切向*，则存在某条位于水平集内的可微曲线 $\boldsymbol{\gamma}(t)$，满足 $\mathbf{v} = \boldsymbol{\gamma}'(0)$ 且 $\boldsymbol{\gamma}(0) = \mathbf{x}$。沿这样一条曲线，所有 $t$ 都有 $\ell(\boldsymbol{\gamma}(t)) = c$，所以 $t \mapsto \ell(\boldsymbol{\gamma}(t))$ 在 $t=0$ 处的导数必须为零。一阶来看，$\boldsymbol{\gamma}(t) = \mathbf{x} + t\mathbf{v} + o(t)$，因此 :eqref:`eq_mdl-nabla_use` 告诉我们该导数等于 $\mathbf{v}\cdot\nabla \ell(\mathbf{x})$。故 $\mathbf{v}\cdot\nabla \ell(\mathbf{x}) = 0$。$\blacksquare$

在我们的运行示例中检验这一点。通过 $(0, \log 2)$ 的 $f$ 的水平集是曲线 $e^x + e^y = 3$。沿该曲线微分得 $e^x\,dx + e^y\,dy = 0$，所以在 $(0, \log 2)$ 处的切向量为 $(e^y, -e^x) = (2, -1)$。将其与梯度点积得到 $(2, -1)\cdot(\tfrac13, \tfrac23) = 0$，即前面找到的零斜坡方向。

在等高线图中，梯度因此与每条等高线成直角，指向更大的值方向。而且，若相邻等高线之差为 $\Delta c$ 且间隔距离为 $d$，则穿过它们的斜坡大约为 $\Delta c/d$，因此梯度在等高线最紧密的地方最长（:numref:`fig_mdl-cal-gradient-field`）。

![损失 $\ell$ 的等高线（灰色）与若干点上的 $\nabla \ell$。每个梯度都正交于其等高线，指向更大值的方向，并且在等高线最紧密处最长。](../img/mdl-cal-gradient-field.svg)
:label:`fig_mdl-cal-gradient-field`

### 切平面

如果我们从线性近似 :eqref:`eq_mdl-nabla_use` 中去掉误差项，并将预测高度写作 $z$，我们就得到了函数 $f$ 图像在 $\mathbf{x}_0$ 处的 *切平面*（tangent plane），

$$
z = f(\mathbf{x}_0) + \nabla f(\mathbf{x}_0)\cdot(\mathbf{x}-\mathbf{x}_0).
$$
:eqlabel:`eq_mdl-tangent_plane`

对于运行示例，在 $(0, \log 2)$ 处，该平面为 $z = \log 3 + \tfrac13 x + \tfrac23 (y - \log 2)$。将 :eqref:`eq_mdl-tangent_plane` 改写为 $\nabla f(\mathbf{x}_0)\cdot(\mathbf{x}-\mathbf{x}_0) - (z - f(\mathbf{x}_0)) = 0$，立即表明向量 $[\nabla f(\mathbf{x}_0), -1]^\top$ 在 $(\mathbf{x}, z)$ 空间中正交于切平面。去掉其高度分量后，剩下 $\nabla f(\mathbf{x}_0)$，即基平面上水平曲线的法向（:numref:`fig_mdl-tangent-plane`）。

![曲面 $z = f(\mathbf{x})$（蓝色）及其在一点处的切平面（橙色）。向量 $[-\nabla f, 1]$（即 $[\nabla f, -1]$ 的相反数）是平面的法向（黑色箭头）。去掉高度分量后，留下 $\nabla f$ 的一个倍数，它在基平面上（橙色箭头）正交于该点的水平曲线（黑色）。](../img/mdl-cal-tangent-plane.svg)
:label:`fig_mdl-tangent-plane`

### 临界点

深度学习损失过于复杂，无法闭式求极小，但线性模型仍给出了每个极小点必须遵守的必要条件，而梯度下降正好会在此条件成立处停止。在整个讨论中，假设 $f$ 定义在整个 $\mathbb{R}^n$ 上，且在 $\mathbf{x}_0$ 处可微。

如果 $\nabla f(\mathbf{x}_0) \neq \mathbf{0}$，我们可以沿其反方向迈出一步，即设 $\boldsymbol{\epsilon} = -\eta\nabla f(\mathbf{x}_0)$ 并取 $\eta > 0$。由 :eqref:`eq_mdl-nabla_use`，产生的 $f$ 变化为 $-\eta\|\nabla f(\mathbf{x}_0)\|^2 + o(\eta)$，对于每个足够小的 $\eta$ 都严格为负。因此 $\mathbf{x}_0$ 不可能是局部极小点；将同样的论证用 $+\eta$ 重复表明它也不可能是局部极大点。因此，**在任何局部极小值或极大值处，$\nabla f(\mathbf{x}_0) = \mathbf{0}$。** 梯度消失的点叫做 *临界点*（critical points）。这个一阶条件是必要的而非充分的，下一个例子表明，要确信我们找到了全局极值还需要更多条件。

考虑 $\psi(x, y) = x e^{-x^2-y^2}$，一个对 $x>0$ 有正丘、对 $x<0$ 有负坑的曲面。它的偏导数为

$$
\frac{\partial \psi}{\partial x} = (1 - 2x^2)\,e^{-x^2-y^2}, \qquad
\frac{\partial \psi}{\partial y} = -2xy\,e^{-x^2-y^2}.
$$

将第二个偏导数置零，迫使 $x=0$ 或 $y=0$。由于 $x=0$ 使第一个偏导数等于 $e^{-y^2} \neq 0$，我们必须有 $y=0$，接着 $1-2x^2=0$ 给出 $x = \pm 1/\sqrt{2}$。两个临界点的值为 $\psi(\mp 1/\sqrt{2}, 0) = \mp e^{-1/2}/\sqrt{2} \approx \mp 0.4289$。

要断定 $(-1/\sqrt{2}, 0)$ 是 *全局* 最小点，我们还需要知道全局最小点是否存在。在半径 $R=2$ 的圆盘之外，指数衰减迫使 $|\psi| \le R e^{-R^2} < 0.04$，而圆盘内部 $\psi(-1/\sqrt{2}, 0) \approx -0.43$。由于 $\psi$ 是连续的，它在闭圆盘上取得其最小值；由于该最小值低于 $-0.04$，它不可能位于边界上，因而必须是 $\psi$ 在整个 $\mathbb{R}^2$ 上的全局最小点，因此也是一个临界点。比较我们的两个候选点，识别出 $(-1/\sqrt{2}, 0)$ 为全局最小点，同样的论证识别出 $(+1/\sqrt{2}, 0)$ 为全局最大点。跳过存在性检查，逻辑就崩溃了：$x^3$ 只有一个临界点，却在任何地方都没有极小。

请注意，一阶信息也无法做到什么：极小值和极大值的梯度都为零，所以仅靠梯度无法将二者区分开。为此，我们转向二阶导数（:numref:`subsec_mdl-second-derivative-test`）。

## Hessian

### Hessian 的对称性
:label:`subsec_mdl-hessian-symmetry`

线性模型只捕捉一阶行为。一个临界点是极小值、极大值，还是既非极小也非极大，取决于曲面如何从其切平面处弯曲，而曲率由二阶导数度量。一个 $n$ 变量函数有 $n^2$ 个二阶偏导数，

$$
\frac{\partial^2 f}{\partial x_i \partial x_j} = \frac{\partial}{\partial x_i}\left(\frac{\partial f}{\partial x_j}\right),
$$

我们将其收集到 *Hessian*（黑森矩阵）

$$\mathbf{H}_f(\mathbf{x}) = \begin{bmatrix} \frac{\partial^2 f}{\partial x_1 \partial x_1} & \cdots & \frac{\partial^2 f}{\partial x_1 \partial x_n} \\ \vdots & \ddots & \vdots \\ \frac{\partial^2 f}{\partial x_n \partial x_1} & \cdots & \frac{\partial^2 f}{\partial x_n \partial x_n} \\ \end{bmatrix}.$$
:eqlabel:`eq_mdl-hess_def`

第 $(i, j)$ 个元素度量当我们沿坐标 $x_i$ 移动时，第 $j$ 个斜坡变化的快慢。Hessian 也写作 $\nabla^2 f$，当函数和点从上下文中清楚时，我们简单地写作 $\mathbf{H}$。

对于 log-sum-exp，让我们写 $(x_1, x_2) = (x, y)$ 并对 softmax 条目 $p_i = e^{x_i}/(e^{x_1}+e^{x_2})$ 再求一次导。应用商法则给出 $\partial p_i/\partial x_j = p_i\delta_{ij} - p_ip_j$，其中 $\delta_{ij}$ 在 $i=j$ 时为 $1$，否则为 $0$。以矩阵形式，

$$
\begin{aligned}
\mathbf{H}_f &= \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top, \\
\mathbf{H}_f(0, \log 2) &= \begin{bmatrix} \tfrac13 - \tfrac19 & -\tfrac29 \\ -\tfrac29 & \tfrac23 - \tfrac49 \end{bmatrix} = \frac{2}{9}\begin{bmatrix} 1 & -1 \\ -1 & 1 \end{bmatrix}.
\end{aligned}
$$
:eqlabel:`eq_mdl-lse-hessian`

这个 $2\times 2$ 矩阵沿 $(1, 1)$ 有特征值 $0$，沿 $(1, -1)$ 有特征值 $\tfrac49$。零特征值与我们已看到的内容相符：沿对角线 $(1, 1)$，$f(x+t, y+t) = f(x, y) + t$ 完全是线性的，根本没有曲率。我们将在二阶导数检验中再次遇到这个正半定且奇异的 Hessian。

Hessian 的 $n^2$ 个条目并非独立。每当 $f$ 是二阶连续可微时，求导顺序无关，Hessian 是对称的，这是经典的 Clairaut–Schwarz 定理 :cite:`Rudin.1976`。这种对称性至关重要：它通过谱定理（:numref:`sec_mdl-eigendecompositions`）保证实特征值和正交特征向量，从而使二阶导数检验成为可能。

**Proposition（Hessian 的对称性；Clairaut–Schwarz）。** *假设 $f$ 的第一阶偏导数以及混合偏导数 $\frac{\partial^2 f}{\partial x_i \partial x_j}$ 和 $\frac{\partial^2 f}{\partial x_j \partial x_i}$ 在 $\mathbf{x}$ 附近存在，并且混合偏导数在 $\mathbf{x}$ 处连续。那么*

$$
\frac{\partial^2 f}{\partial x_i \partial x_j}(\mathbf{x}) = \frac{\partial^2 f}{\partial x_j \partial x_i}(\mathbf{x}).
$$

*当这对所有 $i, j$ 成立时，Hessian 是对称的：$\mathbf{H}_f = \mathbf{H}_f^\top$。*

**Proof.** 思路是将两个混合偏导数实现为同一数量——对称的二阶差分——的极限，

$$
\Delta_h = \frac{f(\mathbf{x}+h\mathbf{e}_i+h\mathbf{e}_j) - f(\mathbf{x}+h\mathbf{e}_i) - f(\mathbf{x}+h\mathbf{e}_j) + f(\mathbf{x})}{h^2},
$$
:eqlabel:`eq_mdl-second-difference`

它明显在交换 $i$ 与 $j$ 时不变。我们的任务是将 $\Delta_h$ 表示为一个附近点处的混合偏导数。定义一元函数 $\varphi(t) = f(\mathbf{x}+t\mathbf{e}_i+h\mathbf{e}_j) - f(\mathbf{x}+t\mathbf{e}_i)$，这样 $h^2\Delta_h = \varphi(h)-\varphi(0)$。对 $\varphi$ 应用两次中值定理（:numref:`sec_mdl-mvt`），第一次对 $\varphi$，然后沿 $x_j$ 对 $\varphi'$ 内的第一阶偏导数之差，得到 $0$ 与 $h$ 之间的数 $\tau$ 和 $\sigma$，使得

$$
\begin{aligned}
\varphi(h)-\varphi(0) &= h\,\varphi'(\tau)
= h\Bigl[\frac{\partial f}{\partial x_i}(\mathbf{x}+\tau\mathbf{e}_i+h\mathbf{e}_j) - \frac{\partial f}{\partial x_i}(\mathbf{x}+\tau\mathbf{e}_i)\Bigr] \\
&= h^2\,\frac{\partial^2 f}{\partial x_j \partial x_i}(\mathbf{x}+\tau\mathbf{e}_i+\sigma\mathbf{e}_j).
\end{aligned}
$$

因此 $\Delta_h = \frac{\partial^2 f}{\partial x_j \partial x_i}(\boldsymbol{\xi}_h)$，在一个点 $\boldsymbol{\xi}_h$ 处，该点位于以 $\mathbf{x}$ 和 $\mathbf{x} + h\mathbf{e}_i + h\mathbf{e}_j$ 为角的正方形内，距离 $\mathbf{x}$ 最多为 $\sqrt{2}\,|h|$。交换 $i$ 与 $j$ 的角色会使 $\Delta_h$ 不变，并给出 $\Delta_h = \frac{\partial^2 f}{\partial x_i \partial x_j}(\boldsymbol{\xi}'_h)$，在同一正方形中的另一点。令 $h \to 0$，混合偏导数在 $\mathbf{x}$ 处的连续性将两个表达式发送到两个混合偏导数在 $\mathbf{x}$ 处。由于它们对每个 $h$ 都相等，它们的极限必定相等。$\blacksquare$

连续性假设是严格需要的：存在混合偏导数处处存在但在原点处不连续，且在原点处不相等的函数。

### 二阶泰勒近似
:label:`subsec_mdl-second-order-taylor`

正如梯度为 $f$ 提供最佳线性近似一样，Hessian 提供了最佳 *二次* 近似。为了看清系数来自哪里，先从一个精确的二次函数读出它们有所帮助。取 $f(x_1, x_2) = a + b_1x_1 + b_2x_2 + c_{11}x_1^{2} + c_{12}x_1x_2 + c_{22}x_2^{2}$。在原点处计算它的值、梯度和 Hessian（:eqref:`eq_mdl-hess_def`）得到

$$
f(0,0) = a, \qquad
\nabla f (0,0) = \begin{bmatrix}b_1 \\ b_2\end{bmatrix}, \qquad
\mathbf{H}_f (0,0) = \begin{bmatrix}2 c_{11} & c_{12} \\ c_{12} & 2c_{22}\end{bmatrix},
$$

将这些部分组装起来，精确地恢复多项式：$f(\mathbf{x}) = f(\mathbf{0}) + \nabla f(\mathbf{0}) \cdot \mathbf{x} + \tfrac12\mathbf{x}^\top \mathbf{H}_f(\mathbf{0})\, \mathbf{x}$。$\tfrac12$ 的因子仅仅是为了抵消对平方求导时产生的 $2$。

对于一般函数 $f$，这个二次函数不再精确，但将 $f$ 限制在线段上表明它有多准确。假设 $f$ 在连接 $\mathbf{x}_0$ 到 $\mathbf{x}$ 的线段附近二阶连续可微。将位移写作 $\boldsymbol{\delta} = \mathbf{x} - \mathbf{x}_0$，并考虑单变量切片 $\varphi(t) = f(\mathbf{x}_0 + t\boldsymbol{\delta})$。由线性模型 :eqref:`eq_mdl-nabla_use`，其一阶导数为 $\varphi'(t) = \sum_i \frac{\partial f}{\partial x_i}(\mathbf{x}_0 + t\boldsymbol{\delta})\,\delta_i$。由于该求和中的每个偏导数本身也可微，再应用一次相同的步骤给出二阶导数：$\varphi''(t) = \sum_{i,j} \delta_j\frac{\partial^2 f}{\partial x_j\partial x_i}(\mathbf{x}_0 + t\boldsymbol{\delta})\,\delta_i = \boldsymbol{\delta}^\top \mathbf{H}_f(\mathbf{x}_0 + t\boldsymbol{\delta})\,\boldsymbol{\delta}$。

现在对 $\varphi$ 在 $0$ 与 $1$ 之间应用带拉格朗日余项的一元泰勒定理（:numref:`subsec_mdl-taylor-series`），次数为 1：存在 $\tau \in (0, 1)$ 使得 $\varphi(1) = \varphi(0) + \varphi'(0) + \tfrac12\varphi''(\tau)$。将其翻译回 $f$ 得到

$$
f(\mathbf{x}) = f(\mathbf{x}_0) + \nabla f(\mathbf{x}_0)\cdot\boldsymbol{\delta} + \tfrac{1}{2}\boldsymbol{\delta}^\top \mathbf{H}_f(\boldsymbol{\xi})\,\boldsymbol{\delta}, \qquad \boldsymbol{\xi} = \mathbf{x}_0 + \tau\boldsymbol{\delta}.
$$

这个恒等式是精确的，代价是在线段上的一个未知中间点 $\boldsymbol{\xi}$ 处而非 $\mathbf{x}_0$ 处计算 Hessian。由于二阶偏导数是连续的，用 $\mathbf{H}_f(\mathbf{x}_0)$ 替换 $\mathbf{H}_f(\boldsymbol{\xi})$ 将二次项改变最多为 $\tfrac12\|\mathbf{H}_f(\boldsymbol{\xi}) - \mathbf{H}_f(\mathbf{x}_0)\|\,\|\boldsymbol{\delta}\|^2 = o(\|\boldsymbol{\delta}\|^2)$。这就给出了 *二阶泰勒近似*：

$$
\begin{aligned}
f(\mathbf{x}) &= f(\mathbf{x}_0) + \nabla f (\mathbf{x}_0) \cdot (\mathbf{x}-\mathbf{x}_0) \\
&\quad + \frac{1}{2}(\mathbf{x}-\mathbf{x}_0)^\top \mathbf{H}_f (\mathbf{x}_0) (\mathbf{x}-\mathbf{x}_0) + o(\|\mathbf{x}-\mathbf{x}_0\|^2).
\end{aligned}
$$
:eqlabel:`eq_mdl-second_taylor`

这个二次模型只以一个比步长平方小得高阶的误差来偏离 $f$，并且是具有该性质的唯一二次模型。每当 $f$ 有三阶连续导数时，误差在步长中是三阶的。

沿任何单一方向 $\mathbf{v}$，步长 $t\mathbf{v}$ 会产生二次项 $\tfrac{t^2}{2}\mathbf{v}^\top\mathbf{H}\mathbf{v}$。数值 $\mathbf{v}^\top\mathbf{H}\mathbf{v} = \tfrac{d^2}{dt^2}f(\mathbf{x}_0 + t\mathbf{v})\big|_{t=0}$ 是 *二阶方向导数*（second directional derivative）：它度量沿 $\mathbf{v}$ 的 $f$ 切片的曲率。

我们现在可以解释第一个代码单元中线性模型留下的差距了。对于从 $(0, \log 2)$ 出发的步长 $\boldsymbol{\epsilon} = (0.01, -0.03)$，Hessian :eqref:`eq_mdl-lse-hessian` 预测二阶修正为 $\tfrac12\boldsymbol{\epsilon}^\top\mathbf{H}\boldsymbol{\epsilon} = \tfrac19(\epsilon_1 - \epsilon_2)^2 = \tfrac19 (0.04)^2 \approx 1.78 \times 10^{-4}$，这与测得的差距 $1.786 \times 10^{-4}$ 非常接近。让我们在代码中验证 $\mathbf{H}$ 的特征值和预测的差距。

```{.python .input #mdl-multivariable-calculus-the-second-order-taylor-approximation-1}
p = grad_lse(xy0)                # the softmax at (0, log 2)
H = np.diag(p) - np.outer(p, p)  # Hessian of log-sum-exp
print('9 H =', (9 * H).round(6).tolist())
print('eigenvalues:', np.linalg.eigvalsh(H).round(6) + 0.0)  # no '-0.'
for scale in [1, 0.1]:
    eps = scale * np.array([0.01, -0.03])
    print(f'|eps| {np.linalg.norm(eps):.1e}: '
          f'predicted gap {0.5 * eps @ H @ eps:.4e}')
```

矩阵及其特征值，$0$ 和 $\tfrac49$，与 :eqref:`eq_mdl-lse-hessian` 一致。预测的差距 $1.7778 \times 10^{-4}$ 和 $1.7778 \times 10^{-6}$ 与测得的 $1.786 \times 10^{-4}$ 和 $1.779 \times 10^{-6}$ 在两到三位有效数字上一致。第一个差距中大约 $10^{-6}$ 的微小剩余来自三阶项，当步长缩小十倍时，该剩余大约下降一千倍，低于打印的数字。

在 log-sum-exp 示例中，一个方向完全平坦。让我们看看一个在两个方向上都弯曲的函数：$\psi(x, y) = xe^{-x^2-y^2}$，在基点 $\mathbf{x}_0 = (-1, 0)$ 处。从前面计算的偏导数，$\psi(-1, 0) = -e^{-1}$ 和 $\nabla \psi(-1, 0) = (-e^{-1}, 0)$，再求一次导给出 $\mathbf{H}_\psi(-1, 0) = 2e^{-1}\mathbf{I}$。将这些代入 :eqref:`eq_mdl-second_taylor` 给出二次模型 $q(x, y) = e^{-1}\bigl(-1 - (x+1) + (x+1)^2 + y^2\bigr)$。如 :numref:`fig_mdl-taylor-quadratic` 所示，曲面及其二次近似在 $(-1, 0)$ 附近几乎无法区分，随后向远处分离。

![曲面 $z = xe^{-x^2-y^2}$（蓝色）及其在基点 $(-1, 0)$ 处的二阶泰勒二次近似（橙色）。两者在基点处在值、斜坡和曲率上一致，因此在基点附近几乎无法区分，并在更远处分离。](../img/mdl-cal-taylor-quadratic.svg)
:label:`fig_mdl-taylor-quadratic`

如果这个二次模型的误差确实是三阶的，那么将步长加倍应使差距乘以大约 8。下一个单元从 $(-1, 0)$ 出发，在每个坐标上按步长 $d$ 计算 $\psi$ 和 $q$ 来检验这一点。

```{.python .input #multivariable-calculus-hessians}
def psi(x, y):
    return x * np.exp(-x**2 - y**2)

def quad(x, y):  # second-order Taylor model of psi at (-1, 0)
    return np.exp(-1) * (-1 - (x + 1) + (x + 1)**2 + y**2)

for d in [0.0, 0.05, 0.1, 0.3]:  # step d in each coordinate from (-1, 0)
    x, y = -1 + d, d
    print(f'step {d:.2f}: psi = {psi(x, y):.6f}, quadratic = {quad(x, y):.6f}, '
          f'gap = {abs(psi(x, y) - quad(x, y)):.6f}')
```

如预期，差距在基点处消失，并将步长从 $0.05$ 加倍到 $0.1$ 使差距乘以略小于 8（从 $0.000119$ 到 $0.000921$），与三阶余项相符。将局部二次模型拟合并逐步直接跳至其极小值，是牛顿法，:numref:`subsec_mdl-newton` 在一变量中引入了它，:numref:`subsec_gd-newton` 将其发展为多变量优化器。

### 二阶导数检验
:label:`subsec_mdl-second-derivative-test`

在临界点 $\mathbf{x}_0$ 处，:eqref:`eq_mdl-second_taylor` 中的线性项消失。在 $\mathbf{x}_0$ 附近，函数因此类似于其二次项，误差为 $o(\|\mathbf{x} - \mathbf{x}_0\|^2)$，所以当我们沿方向 $\mathbf{v}$ 移动时，$f$ 是上升还是下降由 $\mathbf{v}^\top\mathbf{H}\mathbf{v}$ 的符号决定，前提是曲率非零。

$\mathbf{H}$ 的特征值清晰地组织了这些符号。由于 $\mathbf{H}$ 是对称的，谱定理（:numref:`sec_mdl-eigendecompositions`）保证存在一组正交归一特征向量 $\mathbf{q}_i$ 和实特征值 $\lambda_i$。在此基础下展开，二次型变成简单的平方加权和：

$$
\mathbf{v}^\top \mathbf{H}\mathbf{v} = \sum_{i=1}^n \lambda_i \,(\mathbf{q}_i^\top \mathbf{v})^2.
$$
:eqlabel:`eq_mdl-quadform-eig`

由此公式我们可以一眼看出临界点处的局部几何。如果每个 $\lambda_i > 0$，则曲率在每个方向上都严格为正，且至少为 $\lambda_{\min}\|\mathbf{v}\|^2$。如果特征值符号混合，曲面沿某些特征向量向上弯曲，沿其他特征向量向下弯曲。

**Proposition（二阶条件）。** *设 $f$ 在临界点 $\mathbf{x}_0$ 附近二阶连续可微，并写 $\mathbf{H} = \mathbf{H}_f(\mathbf{x}_0)$。*

1. *如果 $\mathbf{x}_0$ 是局部极小点，则 $\mathbf{H} \succeq 0$（所有特征值 $\ge 0$）。*
2. *如果 $\mathbf{H} \succ 0$（所有特征值 $> 0$），则 $\mathbf{x}_0$ 是严格局部极小点。*
3. *如果 $\mathbf{H}$ 既有正特征值又有负特征值，则 $\mathbf{x}_0$ 既不是局部极小点也不是局部极大点，与任何零特征值无关：它是鞍点。*

*关于极大值的对应结论，通过对 $-f$ 应用该命题得到。当 $\mathbf{H}$ 奇异且半定时，第 2 条和第 3 条均不适用，二阶导数检验无结论。*

**Proof.** (1) 假设存在某个方向 $\mathbf{v}$ 满足 $\mathbf{v}^\top\mathbf{H}\mathbf{v} < 0$。一元切片 $\varphi(t) = f(\mathbf{x}_0 + t\mathbf{v})$ 满足 $\varphi'(0) = \nabla f(\mathbf{x}_0)\cdot\mathbf{v} = 0$ 且 $\varphi''(0) = \mathbf{v}^\top\mathbf{H}\mathbf{v} < 0$。由一元二阶导数检验，$\varphi$ 在 $t=0$ 处有严格局部极大值，所以 $f$ 在 $\mathbf{x}_0$ 附近任意处取得严格低于 $f(\mathbf{x}_0)$ 的值，这与 $\mathbf{x}_0$ 是局部极小点的假设矛盾。

(2) 这是需要谨慎的步骤，因为我们必须在所有方向上统一控制余项。使用带 $\nabla f(\mathbf{x}_0) = \mathbf{0}$ 的精确泰勒恒等式，我们有 $f(\mathbf{x}_0 + \boldsymbol{\delta}) - f(\mathbf{x}_0) = \tfrac12 \boldsymbol{\delta}^\top\mathbf{H}_f(\boldsymbol{\xi})\boldsymbol{\delta}$，其中 $\boldsymbol{\xi}$ 位于从 $\mathbf{x}_0$ 到 $\mathbf{x}_0 + \boldsymbol{\delta}$ 的线段上。将 Hessian 拆分为 $\mathbf{H}_f(\boldsymbol{\xi}) = \mathbf{H} + \bigl(\mathbf{H}_f(\boldsymbol{\xi}) - \mathbf{H}\bigr)$。由 :eqref:`eq_mdl-quadform-eig`，主项满足 $\boldsymbol{\delta}^\top\mathbf{H}\boldsymbol{\delta} \ge \lambda_{\min}\|\boldsymbol{\delta}\|^2$。由二阶偏导数的连续性，对于足够小的 $\boldsymbol{\delta}$，都有 $\|\mathbf{H}_f(\boldsymbol{\xi}) - \mathbf{H}\| \le \tfrac12\lambda_{\min}$。结合两个界得到 $f(\mathbf{x}_0 + \boldsymbol{\delta}) - f(\mathbf{x}_0) \ge \tfrac12\bigl(\lambda_{\min} - \tfrac12\lambda_{\min}\bigr)\|\boldsymbol{\delta}\|^2 = \tfrac14\lambda_{\min}\|\boldsymbol{\delta}\|^2 > 0$，对每个足够小的 $\boldsymbol{\delta} \neq \mathbf{0}$ 成立。

(3) 沿着一个正特征值 $\lambda > 0$ 的特征向量，切片 $\varphi$ 满足 $\varphi'(0) = 0$ 且 $\varphi''(0) = \lambda > 0$，所以 $f$ 在 $\mathbf{x}_0$ 附近任意处取得严格大于 $f(\mathbf{x}_0)$ 的值。沿着负特征值 $\lambda < 0$ 的特征向量，它取得严格小于 $f(\mathbf{x}_0)$ 的值。$\blacksquare$

三条陈述中，第二条是要记住的一条，也是唯一一条证明需要真正费力的。请注意，无结论的情形绝非纯理论上的注脚：沿零特征向量，二次模型完全平坦，更高阶项掌控一切。例如，$x^2 + y^4$ 和 $x^2 - y^4$ 在原点处共享同一个 Hessian $\operatorname{diag}(2, 0)$，然而第一个有严格极小值，而第二个是鞍点（练习 :exref:`ex_mdl-multivariable-calculus-flat` 将这一现象进一步推进）。:numref:`fig_mdl-cal-second-derivative-test` 以我们运行示例中的二次模型说明了所有四种情形。

![二次模型 $\tfrac12\mathbf{v}^\top\mathbf{H}\mathbf{v}$ 的等高线（灰色）、其特征向量方向及其特征值（虚线），以及下降箭头 $-\mathbf{H}\mathbf{v}$（红色）。（a）$\mathbf{H}\succ 0$：极小值，每个下降箭头都指向内部。（b）$\mathbf{H}\prec 0$：极大值。（c）不定：鞍点；下降沿一个特征向量流入，沿另一个流出。（d）奇异半定：二次模型沿零特征向量平坦，二阶检验无结论。](../img/mdl-cal-second-derivative-test.svg)
:label:`fig_mdl-cal-second-derivative-test`

在 :numref:`fig_mdl-cal-second-derivative-test` 中，面板 (a) 显示的是 $\psi$ 在 $(-1/\sqrt{2}, 0)$ 处的 Hessian，等于 $e^{-1/2}\operatorname{diag}(2\sqrt{2}, \sqrt{2})$，而面板 (b) 显示其在 $(+1/\sqrt{2}, 0)$ 处的负值。面板 (c) 显示的是 $x^4 + y^4 - 4xy$ 在原点处的图像，其 Hessian 为 $\left(\begin{smallmatrix} 0 & -4 \\ -4 & 0 \end{smallmatrix}\right)$。面板 (d) 纯粹作为一个示例矩阵复用 log-sum-exp Hessian :eqref:`eq_mdl-lse-hessian`：log-sum-exp 本身没有临界点，因为其梯度 softmax 永远不会消失。

当我们数值上实现二阶导数检验并将其应用于平坦方向时会发生什么？由有限差分构建的 Hessian 几乎永远不会产生精确的零特征值，因此我们必须选择一个容差，低于它的特征值被视为零。在下一个单元中，中心混合差分 `fxy` 是二阶差分 :eqref:`eq_mdl-second-difference`，步长为 $2h$，锚定在 $(x-h, y-h)$。

```{.python .input #mdl-multivariable-calculus-the-second-derivative-test}
def hessian(f, x, y, h=1e-4):  # 2x2 Hessian from second differences
    fxx = (f(x + h, y) - 2 * f(x, y) + f(x - h, y)) / h**2
    fyy = (f(x, y + h) - 2 * f(x, y) + f(x, y - h)) / h**2
    fxy = (f(x + h, y + h) - f(x + h, y - h)
           - f(x - h, y + h) + f(x - h, y - h)) / (4 * h**2)
    return np.array([[fxx, fxy], [fxy, fyy]])

def classify(lo, hi, tol=1e-6):  # from the smallest, largest eigenvalue
    if lo > tol:
        return 'minimum'
    if hi < -tol:
        return 'maximum'
    if lo < -tol < tol < hi:
        return 'saddle'
    return 'inconclusive'

quartic = lambda x, y: x**4 + y**4 - 4 * x * y
trough = lambda x, y: x**2 + y**4
for fn, x0 in [(psi, -1 / np.sqrt(2)), (psi, 1 / np.sqrt(2)),
               (quartic, 0.0), (trough, 0.0)]:
    lo, hi = np.linalg.eigvalsh(hessian(fn, x0, 0.0))
    print(f'({x0:+.4f}, 0): eigenvalues {lo:+.3f}, {hi:+.3f} '
          f'-> {classify(lo, hi)}')
```

在 $(-1/\sqrt{2}, 0)$ 处，特征值为 $0.858$ 和 $1.716$（与 $\sqrt{2}e^{-1/2}$ 和 $2\sqrt{2}e^{-1/2}$ 匹配），确认了前面找到的全局极小值。在 $(+1/\sqrt{2}, 0)$ 处，两者都翻转符号，确认是极大值。在 $x^4 + y^4 - 4xy$ 的原点处，特征值为 $\pm 4$，给出一个鞍点，其上升和下降方向 $(1, -1)$ 和 $(1, 1)$ 远离坐标轴。第四个点是有教益的。在 $x^2 + y^4$ 的原点处，有限差分沿平坦方向返回 $2h^2 = 2 \times 10^{-8}$；由于这低于我们的容差，程序正确地报告“无结论”，尽管原点是严格极小值。二阶信息根本看不到四次方上升，正是容差阻止了数值检验声称否则。

### 高维鞍点

在 $n$ 维中，局部极小值要求 Hessian 的所有 $n$ 个特征值都非负，而非退化极小值要求所有 $n$ 个特征值都严格为正。如果随机临界点的特征值符号表现得像独立的抛硬币，那么所有 $n$ 个都为正的概率为 $2^{-n}$，当 $n$ 很大时已经微乎其微。

令人惊讶的是，这个抛硬币启发式 *高估了* 找到极小值的机会。考虑高斯正交集中的随机对称矩阵，其对角线元素的方差是非对角线元素的两倍。即使在 $n=2$ 时，两个特征值都为正的精确概率也是 $(1 - 1/\sqrt{2})/2 \approx 0.146$，而非 $0.25$（练习 :exref:`ex_mdl-multivariable-calculus-random-hessians`）。对于大 $n$，概率衰减远快于指数，如 $\exp\bigl(-\tfrac{\ln 3}{4}n^2\bigr)$ :cite:`Dean.Majumdar.2006`，因为随机对称矩阵的特征值互相排斥，几乎从不聚集于零的一侧。

在随机高维景观中，典型（高）函数值处的临界点压倒性地是鞍点。只有在低函数值处，Hessian 才会转向正特征值，使极小值开始占主导地位 :cite:`Bray.Dean.2007`。神经网络也表现出相同行为：当牛顿法在小网络的损失曲面上定位临界点时，高损失临界点是鞍点 :cite:`Dauphin.Pascanu.Gulcehre.ea.2014`。实际上，当优化器在高损失处停滞时，不良局部极小值是最不可能的解释。优化器可能正停留在鞍点附近，或者更常见的是，正穿过一个条件不良区域，在那里梯度一点也不小。

## 约束优化与拉格朗日乘数法
:label:`subsec_mdl-lagrange`

到目前为止，我们的变量可以向任何方向移动。许多机器学习问题将参数限制在一个曲面上：权重归一化为单位长度，概率约束为和为一，或最接近原点的曲线上的点。在所有这些中，我们都想要最小化 $f(\mathbf{x})$，受限于约束 $g(\mathbf{x}) = c$。无约束条件 $\nabla f = \mathbf{0}$ 不再成立，因为在最佳可行点 $\nabla f$ 不需要消失；它只需要在沿着约束曲面的移动上不产生一阶减少。显著的是，取代 $\nabla f = \mathbf{0}$ 的条件直接来自水平集的几何，完全不需要二阶导数。

假设 $f$ 和 $g$ 都是可微的。在可行点，允许的无穷小移动是切于约束曲面 $\{g = c\}$ 的方向 $\mathbf{v}$。在局部约束极小点 $\mathbf{x}^\star$ 处，没有任何允许移动能使 $f$ 一阶下降，所以对每个切向方向 $\mathbf{v}$ 都有 $\mathbf{v}\cdot\nabla f(\mathbf{x}^\star) \ge 0$。因为 $-\mathbf{v}$ 也是切向，我们必须有等式：$\nabla f(\mathbf{x}^\star)$ 正交于每个切向方向。由水平集命题，$\nabla g(\mathbf{x}^\star)$ 也正交于每个切向方向，这迫使两个梯度对齐。

**Proposition（拉格朗日条件）。** *设 $\mathbf{x}^\star$ 是 $f$ 在 $\{\mathbf{x} : g(\mathbf{x}) = c\}$ 上的局部极小点。假设 $f$ 在 $\mathbf{x}^\star$ 处可微，$g$ 在 $\mathbf{x}^\star$ 附近连续可微，且 $\nabla g(\mathbf{x}^\star) \neq \mathbf{0}$。则存在一个标量 $\mu$，称为拉格朗日乘数，使得*

$$
\nabla f(\mathbf{x}^\star) = \mu\,\nabla g(\mathbf{x}^\star).
$$
:eqlabel:`eq_mdl-lagrange-condition`

**Proof.** 证明依赖约束集的一个几何事实。在最后两个假设下，$\{g = c\}$ 在 $\mathbf{x}^\star$ 附近是一个平滑曲面，且每个满足 $\nabla g(\mathbf{x}^\star)\cdot\mathbf{v} = 0$ 的向量 $\mathbf{v}$ 都是某条位于 $\{g = c\}$ 内的可微曲线 $\boldsymbol{\gamma}$ 在 $\boldsymbol{\gamma}(0) = \mathbf{x}^\star$ 处的速度 $\boldsymbol{\gamma}'(0)$ :cite:`Rudin.1976`。沿这样一条曲线，一元函数 $t \mapsto f(\boldsymbol{\gamma}(t))$ 在 $t=0$ 处有局部极小值，其导数必须消失。如同在水平集证明中，该导数等于 $\mathbf{v}\cdot\nabla f(\mathbf{x}^\star)$。因此，$\nabla f(\mathbf{x}^\star)$ 正交于整个正交于 $\nabla g(\mathbf{x}^\star)$ 的超平面。唯一正交于该超平面的向量是 $\nabla g(\mathbf{x}^\star)$ 的标量倍数，所以 $\nabla f(\mathbf{x}^\star) = \mu\nabla g(\mathbf{x}^\star)$。$\blacksquare$

几何上，在受约束最优点，$f$ 和 $g$ 的梯度平行，即通过 $\mathbf{x}^\star$ 的 $f$ 的水平集与约束曲面相切。代数上，将 :eqref:`eq_mdl-lagrange-condition` 的 $n$ 个方程与约束 $g(\mathbf{x}) = c$ 配对，在 $n+1$ 个未知数 $\mathbf{x}$ 和 $\mu$ 中给出 $n+1$ 个方程。

作为具体例子，让我们找出双曲线 $xy = 1$ 上距原点最近的点：我们想要最小化 $f(x, y) = x^2 + y^2$，受限于 $g(x, y) = xy = 1$。梯度为 $\nabla f = (2x, 2y)$ 和 $\nabla g = (y, x)$，且在双曲线上处处有 $\nabla g \neq \mathbf{0}$。拉格朗日条件给出 $2x = \mu y$ 和 $2y = \mu x$。将第二个方程代入第一个得到 $4x = \mu^2 x$，即 $x(4 - \mu^2) = 0$。由于 $x=0$ 在 $xy = 1$ 上不可能，我们必须有 $\mu = \pm 2$。选择 $\mu = -2$ 强制 $y = -x$，因此 $xy = -x^2 = 1$，没有实数解。剩下 $\mu = 2$ 和 $x = y$，给出两个候选点 $(1, 1)$ 和 $(-1, -1)$，两者 $f = 2$。由于 $f = x^2 + 1/x^2$ 当 $x \to 0$ 或 $|x| \to \infty$ 时在每个分支上无界，全局最小值必须存在，因此这两个点确实是最近的点。在 $(1, 1)$ 处，圆 $x^2 + y^2 = 2$ 与双曲线相切，且 $\nabla f = (2, 2) = 2\,\nabla g$（:numref:`fig_mdl-lagrange-tangency`）。

![双曲线 $xy = 1$ 距原点最近的点。在 $(1, 1)$ 处，圆 $x^2+y^2=2$ 与双曲线相切，且 $\nabla f = (2,2) = 2\nabla g$，所以 $\mu = 2$；镜像解 $(-1,-1)$ 在图像之外。在非最优可行点，两个梯度指向不同方向，$\nabla f$ 沿约束保持一个分量。](../img/mdl-cal-lagrange-tangency.svg)
:label:`fig_mdl-lagrange-tangency`

双曲线使得几何容易绘制，但同样的工具把我们带回运行示例。考虑在概率向量 $\mathbf{p}$ 上最大化 $\mathbf{z}\cdot\mathbf{p} - \sum_i p_i\log p_i$，受限于 $\sum_i p_i = 1$。写出拉格朗日条件得到每个坐标 $i$ 的 $z_i - \log p_i - 1 = \mu$，这意味着 $p_i \propto e^{z_i}$。最优分布因此是 softmax，达到的最大值是 log-sum-exp（:numref:`sec_mdl-lagrangian-duality`）。

正则性假设 $\nabla g(\mathbf{x}^\star) \neq \mathbf{0}$ 不能丢弃：没有它，拉格朗日乘数根本不一定存在（练习 :exref:`ex_mdl-multivariable-calculus-rayleigh` 给出了一个清晰的反例）。稍后，:numref:`sec_mdl-constrained-optimization-duality` 将此条件通过 KKT 条件扩展到不等式约束，而 :numref:`sec_mdl-lagrangian-duality` 发展双问题。

本节中每个结果都将梯度视为已知。对于一个二变量黑板公式，手动计算梯度轻而易举。对于一个有百万个权重的神经网络，高效获得梯度才是难点。

## Summary

一个可微函数以一阶变化等于步长与其梯度的点积；仅有偏导数并不保证这一点。几何上，负梯度指向最陡下降方向，梯度与每个水平集正交。再高一阶，对称的 Hessian 定义局部二次近似：在临界点，其特征值的符号区分极小值、极大值和鞍点，而奇异半定 Hessian 使检验无结论。当变量被限制在约束曲面 $g(\mathbf{x}) = c$ 上时，水平集的几何将 $\nabla f = \mathbf{0}$ 替换为拉格朗日条件 $\nabla f = \mu\nabla g$。

## Exercises

1. **没有梯度的方向导数。** 设 $f(x, y) = x^2 y / (x^2 + y^2)$ 对 $(x, y) \neq (0, 0)$ 成立，且 $f(0, 0) = 0$。
   1. 表明 $f$ 在原点处连续。
   1. 计算 $f$ 在原点处的两个偏导数，以及沿每个单位向量 $\mathbf{u} = [\cos\theta, \sin\theta]^\top$ 的方向导数。
   1. 表明不存在任何向量 $\mathbf{g}$ 能将这些方向导数表示为 $\mathbf{u}\cdot\mathbf{g}$，所以 $f$ 在原点处不可微。在 :numref:`subsec_mdl-gradient` 中可微性的充分条件的哪个假设失败？这个函数展示了反例 $2xy/(x^2+y^2)$ 所没有的什么？
   :exlabel:`ex_mdl-multivariable-calculus-no-gradient`

1. **细长碗的梯度。** 设 $f(x, y) = x^2 + \kappa y^2$，$\kappa \ge 1$。其极小值点为原点，$\kappa$ 度量 $f$ 沿 $y$ 比沿 $x$ 弯曲得多强。
   1. 找到 $f$ 通过 $(1, 1)$ 处的水平线的一条切线方向，检验它正交于 $\nabla f(1, 1)$，并计算 $-\nabla f(1, 1)$ 与从 $(1, 1)$ 指向极小值点的方向 $-[1, 1]^\top$ 之间的夹角。在哪些点 $(x, y) \neq (0, 0)$ 上，负梯度指向极小值点？
   1. 找到该夹角的余弦在所有点 $(x, y) \neq (0, 0)$ 上的最小值及其达到点。（提示：令 $\rho = y/x$ 并在 $\rho$ 上最小化。）对 $\kappa = 10$ 求值。结果对在如此损失上执行梯度下降步意味着什么？

1. **平坦方向。**
   1. 给出三个在 $(x, y)$ 上、在原点处有临界点且 Hessian 为 $\operatorname{diag}(2, 0)$ 的函数：一个有严格局部极小值，一个有非严格局部极小值，一个没有局部极小值。
   1. 函数 $f(x, y) = (x - y^2)(x - 2y^2)$ 在原点处也具有 Hessian $\operatorname{diag}(2, 0)$。表明其限制在原点通过的每条直线上在原点处都有严格局部极小值。描绘平面上 $f < 0$ 的区域，并表明原点 nevertheless 不是 $f$ 的局部极小值。这对通过在少数方向上探测损失来检验临界点意味着什么？
   1. *猴鞍* $f(x, y) = x^3 - 3xy^2$ 在原点处有一个临界点。计算其在原点处的 Hessian，将 $f$ 写成极坐标形式，并找出 $f$ 下降的方向。$\|\nabla f\|$ 与到原点的距离的缩放相比如何，与鞍点 $x^2 - y^2$ 相比？这对近似两个鞍点启动的梯度下降意味着什么？
   :exlabel:`ex_mdl-multivariable-calculus-flat`

1. [code] **随机 Hessians。** ● 局部极小值要求 Hessian 的所有特征值非负，非退化极小值要求全部为正；本节的抛硬币启发式将后者置于 $2^{-n}$。在随机对称矩阵 $\mathbf{A} = (\mathbf{G} + \mathbf{G}^\top)/\sqrt{2}$ 上测试该启发式，其中 $n\times n$ 矩阵 $\mathbf{G}$ 有独立标准正态元素。
   1. 对于 $n=2$，表明 $s = (a_{11} + a_{22})/2$，$d = (a_{11} - a_{22})/2$，和 $a_{12}$ 是独立标准正态变量，且 $\mathbf{A} \succ 0$ 当且仅当 $s > \sqrt{d^2 + a_{12}^2}$。利用三维标准正态分布的旋转对称性，精确计算 $P(\mathbf{A} \succ 0)$，并与 $2^{-2}$ 比较。
   1. 通过蒙特卡洛估计 $n = 1, \ldots, 6$ 的 $P(\mathbf{A} \succ 0)$，对 $n \le 5$ 使用 $10^6$ 次抽样，对 $n = 6$ 使用 $10^7$ 次抽样，分批次生成。将 $\log P$ 与 $n$ 绘制在一起，并与 $\log 2^{-n}$ 对比，将二次函数拟合到估计值上。:citet:`Dean.Majumdar.2006` 证明对大 $n$，$\log P \approx -\tfrac{\ln 3}{4} n^2$。将该系数与拟合的二次系数比较。启发式高估还是低估了极小值的概率，它忽略了特征值的什么性质？
   1. 对大 $n$，$\mathbf{A}$ 的最小特征值接近 $-2\sqrt{n}$。对于 $n = 5, 10, 20$，找到使一半矩阵 $\mathbf{A} + \beta\mathbf{I}$ 正定的移量 $\beta$，并与 $2\sqrt{n}$ 比较。在 :citet:`Bray.Dean.2007` 的随机景观中，临界点处的 Hessian 表现得像这样一个移量矩阵，移量随随机函数在临界点处的值降低而增大。你的结果对低损失临界点有何暗示？
   :exlabel:`ex_mdl-multivariable-calculus-random-hessians`

1. [extended] **线性网络的鞍点。** ●● 设 $\mathbf{A}$ 是一个对称 $n\times n$ 矩阵，特征值为 $\lambda_1 > \lambda_2 > \cdots > \lambda_n > 0$，特征向量为正交的 $\mathbf{q}_1, \ldots, \mathbf{q}_n$。一个具有一个隐藏单元、输入权重 $\mathbf{v}$ 和输出权重 $\mathbf{u}$ 的线性网络将 $\mathbf{x}$ 映射为 $\mathbf{u}\mathbf{v}^\top\mathbf{x}$。在白化输入（$\mathbb{E}[\mathbf{x}\mathbf{x}^\top] = \mathbf{I}$）和目标 $\mathbf{A}\mathbf{x}$ 下训练，其一半期望平方误差为

   $$\ell(\mathbf{u}, \mathbf{v}) = \tfrac12 \|\mathbf{A} - \mathbf{u}\mathbf{v}^\top\|_F^2.$$

   :citet:`Baldi.Hornik.1989` 表明此类线性网络的局部极小值都是全局极小值。本问题推导临界点的完整集合，并将其与 :citet:`Dauphin.Pascanu.Gulcehre.ea.2014` 对非线性网络测得的损失与指数关系进行比较；临界点的 *指数*（index）是其 Hessian 负特征值的比例。
   1. 计算 $\nabla_{\mathbf{u}} \ell$ 和 $\nabla_{\mathbf{v}} \ell$。表明临界点是原点以及点 $\mathbf{u} = \alpha\mathbf{q}_i$，$\mathbf{v} = (\lambda_i / \alpha)\mathbf{q}_i$（$\alpha \neq 0$），并计算每个点的 $\ell$ 值。
   1. 计算平衡点 $\mathbf{u} = \mathbf{v} = \sqrt{\lambda_i}\,\mathbf{q}_i$ 处和原点处 $2n \times 2n$ Hessian 的特征值。（在特征向量基中，Hessian 分裂为每个沿 $\mathbf{q}_j$ 在 $\mathbf{u}$ 和 $\mathbf{v}$ 上的配对坐标的 $2 \times 2$ 块。）每个临界点有多少负特征值？用 $\ell$ 的对称性解释零特征值，并得出每个局部极小值都是全局极小值。
   1. 取 $n = 4$，$(\lambda_1, \ldots, \lambda_4) = (4, 3, 2, 1)$，以及随机正交特征向量基。从许多不同尺度的随机起点运行牛顿法，记录它到达的每个临界点的损失和指数。Hessian 在除原点外的每个临界点都奇异，所以通过最小二乘法计算每个牛顿步。将损失与指数绘制在一起，如 :citet:`Dauphin.Pascanu.Gulcehre.ea.2014` 图 1 所示。牛顿法多久以每种类型的临界点结束，以及从小随机初始化开始的梯度下降最终到达哪里？
   1. 将 $\mathbf{u}\mathbf{v}^\top$ 替换为 $\mathbf{U}\mathbf{V}^\top$，使两个隐藏单元，因此 $\mathbf{U}$ 和 $\mathbf{V}$ 是 $4 \times 2$ 矩阵。根据秩一分析预测临界点的损失值，并用牛顿法确认。临界点的 Hessian 有多少个零特征值，哪种对称性解释它们？指数是否是损失的单调函数？

1. **拉格朗日乘数法和瑞利商。** 设 $\mathbf{A}$ 是对称 $n\times n$ 矩阵。最大化 $f(\mathbf{x}) = \mathbf{x}^\top\mathbf{A}\mathbf{x}$，受限于 $g(\mathbf{x}) = \|\mathbf{x}\|^2 = 1$。
   1. 写出拉格朗日条件并表明它读作 $\mathbf{A}\mathbf{x} = \mu\mathbf{x}$：每个受约束临界点都是单位特征向量，其乘数是特征值。
   1. 表明在每个受约束临界点 $f(\mathbf{x}) = \mu$。为什么受约束最大值一定存在？断定最大值为 $\lambda_{\max}(\mathbf{A})$，最小值为 $\lambda_{\min}(\mathbf{A})$。
   1. 对 $\mathbf{A} = \left(\begin{smallmatrix} 2 & 1 \\ 1 & 2 \end{smallmatrix}\right)$ 找出最大化点和最小化点及其值，并在最大化点处检查通过它的 $f$ 的水平集是否与单位圆相切。
   1. $g(\mathbf{x}) = \|\mathbf{x}\|^2$ 在单位球面的每个点满足拉格朗日命题的哪个假设？现在最小化线性函数 $\mathbf{c}^\top\mathbf{x}$，$\mathbf{c} \neq \mathbf{0}$，受限于 $\|\mathbf{x}\|^2 = 0$。最小化器是什么，为什么没有乘数 $\mu$ 满足 $\nabla f = \mu\nabla g$？
   :exlabel:`ex_mdl-multivariable-calculus-rayleigh`

:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/413)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/1090)
:end_tab:

:begin_tab:`tensorflow`
[Discussions](https://d2l.discourse.group/t/1091)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/1091)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §34.2]{.kicker}

多变量微积分<br>**偏导数 · 梯度 · 方向导数 · 水平集 · Hessian · 临界点 · 拉格朗日乘数**
:::
:::

::: {.slide title="跨越百万权重的联合参数移动"}
[Motivation]{.kicker}

::: {.cols .vc}
::: {.col}
- **从切片到联合移动：** 梯度下降通过 $\boldsymbol{\epsilon} \in \mathbb{R}^N$ 同时更新全部 $N = 10^6$ 个权重。
- **一阶斜率用一个向量：** 列向量**梯度** $\nabla_{\mathbf{w}}\ell$ 通过 $\boldsymbol{\epsilon}\cdot\nabla_{\mathbf{w}}\ell$ 预测任意微小联合移动，并指向最陡上升方向。
- **曲面曲率用一个矩阵：** 对称的 **Hessian** $\mathbf{H}_\ell$ 刻画方向上的弯曲，并区分极小值与鞍点。
:::

::: {.col .fig .big}
@fig:ch34-calc-joint-perturbation
:::
:::
:::

::: {.slide title="偏导数与 Log-Sum-Exp 基准"}
[Coordinate Slices]{.kicker}

::: {.cols .vc}
::: {.col}
- **坐标切片导数：** 冻结除 $w_i$ 外的所有坐标，得到偏导数 $\partial\ell/\partial w_i$。
- **Log-Sum-Exp $f(x, y) = \log(e^x + e^y)$：** $\frac{\partial f}{\partial x} = \frac{e^x}{e^x+e^y}$ 与 $\frac{\partial f}{\partial y} = \frac{e^y}{e^x+e^y}$ 构成概率向量 $\mathbf{p} = \operatorname{softmax}(x, y)$。
- **在 $(0, \log 2)$ 处：** $f = \log 3$，$\nabla f = (\tfrac{1}{3}, \tfrac{2}{3})^\top$。
:::

::: {.col .fig .big}
@fig:ch34-calc-lse-partials
:::
:::
:::

::: {.slide title="多变量可微性与梯度"}
[First-Order Linear Model]{.kicker}

::: {.cols .vc}
::: {.col}
- **多变量可微性：** $\ell(\mathbf{w} + \boldsymbol{\epsilon}) = \ell(\mathbf{w}) + \boldsymbol{\epsilon}\cdot\nabla_{\mathbf{w}}\ell(\mathbf{w}) + o(\|\boldsymbol{\epsilon}\|)$。
- **为什么偏导数确定线性映射：** 沿 $\boldsymbol{\epsilon} = h\mathbf{e}_i$ 探测迫使 $\Lambda(\mathbf{e}_i) = \partial\ell/\partial w_i$，故 $\Lambda(\boldsymbol{\epsilon}) = \sum_i \epsilon_i \frac{\partial\ell}{\partial w_i}$。
- **在 $(0, \log 2)$ 处的联合预测：** 步长 $\boldsymbol{\epsilon} = (0.01, -0.03)$ 预测 $\Delta f \approx \tfrac{1}{3}(0.01) + \tfrac{2}{3}(-0.03) = -0.01667$。
:::

::: {.col .fig .big}
@fig:ch34-calc-multivar-gradient
:::
:::
:::

::: {.slide title="为什么只有偏导数还不够"}
[Differentiability Pitfall]{.kicker}

::: {.cols .vc}
::: {.col}
- **病态山脊 $f(x, y) = \frac{2xy}{x^2+y^2}$（$f(0,0)=0$）：** 沿两条坐标轴恒为零（$\partial_x f(0,0) = \partial_y f(0,0) = 0$），但沿对角线 $y = x \neq 0$ 等于 $1$。
- **$C^1$ 充分条件：** 若所有偏导数在 $\mathbf{w}$ 的邻域内存在且在 $\mathbf{w}$ 处**连续**，则 $\ell$ 在 $\mathbf{w}$ 处必可微。
:::

::: {.col .fig .big}
@fig:ch34-calc-ridge-counterexample
:::
:::
:::

::: {.slide title="数值验证：线性误差按 O(‖ε‖²) 缩小"}
[Numerical Verification]{.kicker}

可微性只保证线性近似误差为 $o(\|\boldsymbol{\epsilon}\|)$；而对于 log-sum-exp 这样的光滑函数，把步长 $\boldsymbol{\epsilon} = (0.01, -0.03)$ 缩小十倍，偏差会缩小百倍：

@!multivariable-calculus-higher-dimensional-differentiation

::: {.d2l-note}
在 $\|\boldsymbol{\epsilon}\| = 3.2 \times 10^{-2}$ 时，线性模型偏差为 $1.786 \times 10^{-4}$；把 $\|\boldsymbol{\epsilon}\|$ 缩小 $10\times$ 和 $100\times$ 后，偏差分别降到 $1.779 \times 10^{-6}$ 和 $1.778 \times 10^{-8}$，体现了 $O(\|\boldsymbol{\epsilon}\|^2)$ 的二阶误差衰减。
:::
:::

::: {.slide title="方向导数：沿任意射线的斜率"}
[Projections of the Gradient]{.kicker}

::: {.cols .vc}
::: {.col}
- **方向导数公式：** 对任意单位向量 $\mathbf{u}$（$\|\mathbf{u}\|_2 = 1$），$D_{\mathbf{u}}\ell(\mathbf{w}) = \lim_{h \to 0}\frac{\ell(\mathbf{w}+h\mathbf{u})-\ell(\mathbf{w})}{h} = \mathbf{u}\cdot\nabla_{\mathbf{w}}\ell(\mathbf{w})$。
- **$(0, \log 2)$ 处的三条射线，$\nabla f = (\tfrac{1}{3}, \tfrac{2}{3})^\top$：**
  - 平移射线 $(1, 1)/\sqrt{2}$ 给出 $+1/\sqrt{2} \approx +0.707$。
  - 最陡下降 $-(1, 2)/\sqrt{5}$ 给出 $-\sqrt{5}/3 \approx -0.745$。
  - 等高线切向 $(2, -1)/\sqrt{5}$ 给出 $0$。
:::

::: {.col .fig .big}
@fig:ch34-calc-directional-rays
:::
:::
:::

::: {.slide title="柯西–施瓦茨意义下的最陡下降"}
[First-Order Optimization]{.kicker}

::: {.cols .vc}
::: {.col}
- **方向斜率的柯西–施瓦茨界：** 对任意单位向量 $\mathbf{v}$（$\|\mathbf{v}\|_2 = 1$），
  $$-\|\nabla \ell\|_2 \le \mathbf{v} \cdot \nabla \ell \le \|\nabla \ell\|_2$$
- **唯一的最陡方向：** 上界由 $\mathbf{v} = +\nabla \ell / \|\nabla \ell\|_2$（最陡上升）唯一达到，下界由 $\mathbf{v} = -\nabla \ell / \|\nabla \ell\|_2$（最陡下降）唯一达到。
- **对范数的依赖（SGD 与 Adam）：** “最陡”取决于约束步长的范数：在 $\ell_\infty$ 盒约束 $\|\mathbf{v}\|_\infty \le 1$ 下，最陡下降步是逐坐标的 $-\operatorname{sign}(\nabla \ell)$，与 Adam 的归一化更新十分相似。
:::

::: {.col .fig}
![](../img/mdl-cal-gradient-field.svg){width=100%}
:::
:::
:::

::: {.slide title="梯度与水平集正交"}
[Contour Geometry]{.kicker}

::: {.cols .vc}
::: {.col}
- **用水平集曲线证明：** 对位于 $\{\ell(\mathbf{x}) = c\}$ 内的任意曲线 $\boldsymbol{\gamma}(t)$（$\boldsymbol{\gamma}(0) = \mathbf{x}$，速度 $\mathbf{v} = \boldsymbol{\gamma}'(0)$），对 $\ell(\boldsymbol{\gamma}(t)) = c$ 求导得 $0 = \mathbf{v}\cdot\nabla\ell(\mathbf{x})$。
- **在 $(0, \log 2)$ 处验证 LSE：** 水平曲线 $e^x + e^y = 3$ 的切向为 $\mathbf{v} = (e^y, -e^x) = (2, -1)$，与 $\nabla f = (\tfrac{1}{3}, \tfrac{2}{3})^\top$ 正交。
:::

::: {.col .fig .big}
@fig:ch34-calc-level-set-orthogonality
:::
:::
:::

::: {.slide title="损失曲面的切平面"}
[Surface Linearization]{.kicker}

::: {.cols .vc}
::: {.col}
- **线性近似的图：** 从一阶展开中舍去 $o(\|\mathbf{x} - \mathbf{x}_0\|)$ 余项，得到曲面 $z = f(\mathbf{x})$ 在 $\mathbf{x}_0$ 处的**切平面**：
  $$z = f(\mathbf{x}_0) + \nabla f(\mathbf{x}_0) \cdot (\mathbf{x} - \mathbf{x}_0)$$
- **3D 曲面法向量对阵 2D 等高线法向量：** 把平面改写为 $\nabla f(\mathbf{x}_0) \cdot (\mathbf{x} - \mathbf{x}_0) - (z - f(\mathbf{x}_0)) = 0$ 可见 $[\nabla f(\mathbf{x}_0), -1]^\top$（或 $[-\nabla f(\mathbf{x}_0), 1]^\top$）在 $(\mathbf{x}, z)$ 空间中与切平面垂直。
- **水平切片：** 把该 3D 法向量投影到底平面上即去掉 $z$ 分量，剩下 $\nabla f(\mathbf{x}_0)$ 与水平曲线垂直。
:::

::: {.col .fig}
![](../img/mdl-cal-tangent-plane.svg){width=100%}
:::
:::
:::

::: {.slide title="临界点与全局存在性检查"}
[First-Order Optimality]{.kicker}

::: {.cols .vc}
::: {.col}
- **临界点（$\nabla f(\mathbf{x}_0) = \mathbf{0}$）：** 对 $\psi(x, y) = x e^{-x^2 - y^2}$，令 $\nabla\psi = \mathbf{0}$ 迫使 $y = 0$ 且 $x = \pm 1/\sqrt{2}$（$\psi \approx \mp 0.4289$）。
- **为什么全局检查是必须的：** $\nabla f = \mathbf{0}$ 本身不能证明极小值存在（$x^3$ 在 $0$ 处）。
- **紧圆盘界：** 在 $R = 2$ 之外，$|\psi| \le 2e^{-4} < 0.04$，因此极值定理证明 $(-1/\sqrt{2}, 0)$ 是全局最小值。
:::

::: {.col .fig .big}
@fig:ch34-calc-critical-disc-bound
:::
:::
:::

::: {.slide title="Hessian 矩阵与 Log-Sum-Exp 曲率"}
[Second Partial Derivatives]{.kicker}

::: {.cols .vc}
::: {.col}
- **Hessian 条目：** $[\mathbf{H}_f(\mathbf{x})]_{ij} = \frac{\partial^2 f}{\partial x_i \partial x_j}(\mathbf{x})$ 度量斜率 $j$ 沿轴 $i$ 的变化。
- **Log-Sum-Exp 的 Hessian：** 对 $p_i = e^{x_i}/\sum_k e^{x_k}$ 求导得 $\mathbf{H}_f(\mathbf{x}) = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$。
- **在 $(0, \log 2)$ 处的谱：** 沿 $(1, 1)^\top$ 特征值为 $0$（平坦平移射线），沿 $(1, -1)^\top$ 为 $\tfrac{4}{9}$。
:::

::: {.col .fig .big}
@fig:ch34-calc-hessian-lse
:::
:::
:::

::: {.slide title="Hessian 的对称性：Clairaut–Schwarz 定理"}
[Mixed Partials]{.kicker}

::: {.cols .vc}
::: {.col}
- **Clairaut–Schwarz 定理：** 当混合偏导 $\partial^2_{ij}f$ 与 $\partial^2_{ji}f$ 在 $\mathbf{x}$ 处连续时二者相等，故 $\mathbf{H}_f(\mathbf{x}) = \mathbf{H}_f(\mathbf{x})^\top$。
- **对称二阶差分证明：** 两种求导次序都是同一个 $i \leftrightarrow j$ 对称的四角比值 $\Delta_h$ 的极限。
- **谱定理的回报：** 每个 $C^2$ Hessian 都有实特征值和正交特征基。
:::

::: {.col .fig .big}
@fig:ch34-calc-clairaut-schwarz
:::
:::
:::

::: {.slide title="多变量二阶泰勒展开"}
[Quadratic Approximation]{.kicker}

::: {.cols .vc}
::: {.col}
- **一维切片归约（$\varphi(t) = f(\mathbf{x}_0 + t\boldsymbol{\delta})$）：** $\varphi'(t) = \nabla f\cdot\boldsymbol{\delta}$，$\varphi''(t) = \boldsymbol{\delta}^\top\mathbf{H}_f\boldsymbol{\delta}$。
- **精确拉格朗日形式：** $f(\mathbf{x}_0 + \boldsymbol{\delta}) = f(\mathbf{x}_0) + \nabla f(\mathbf{x}_0)\cdot\boldsymbol{\delta} + \tfrac{1}{2}\boldsymbol{\delta}^\top\mathbf{H}_f(\boldsymbol{\xi})\boldsymbol{\delta}$，其中 $\boldsymbol{\xi}$ 位于线段上。
- **局部二次碗：** 把 $\mathbf{H}_f(\boldsymbol{\xi})$ 换成 $\mathbf{H}_f(\mathbf{x}_0)$ 后余项为 $o(\|\boldsymbol{\delta}\|^2)$（$C^3$ 时为 $O(\|\boldsymbol{\delta}\|^3)$）。
:::

::: {.col .fig .big}
@fig:ch34-calc-second-order-taylor
:::
:::
:::

::: {.slide title="用 Hessian 预测线性模型偏差"}
[Second-Order Accuracy]{.kicker}

对于 $(0, \log 2)$ 处的 log-sum-exp，取步长 $\boldsymbol{\epsilon} = (0.01, -0.03)$，二次项 $\tfrac{1}{2}\boldsymbol{\epsilon}^\top \mathbf{H}_f \boldsymbol{\epsilon} = \tfrac{1}{9}(\epsilon_1 - \epsilon_2)^2$ $= \tfrac{1}{9}(0.04)^2$ $\approx 1.7778 \times 10^{-4}$ 以两位有效数字（误差 0.5% 以内）预测了实测偏差 $1.786 \times 10^{-4}$：

@!mdl-multivariable-calculus-the-second-order-taylor-approximation-1

::: {.d2l-note}
真实偏差与 $\tfrac{1}{2}\boldsymbol{\epsilon}^\top \mathbf{H}_f \boldsymbol{\epsilon}$ 之间微小的残余差（$\approx 8 \times 10^{-7}$）是三阶 $O(\|\boldsymbol{\epsilon}\|^3)$ 泰勒项，$\|\boldsymbol{\epsilon}\|$ 缩小十倍时它缩小千倍。
:::
:::

::: {.slide title="可视化弯曲曲面及其泰勒碗"}
[3D Quadratic Fit]{.kicker}

::: {.cols .vc}
::: {.col}
- **$\psi(x, y) = x e^{-x^2 - y^2}$ 在 $(-1, 0)$ 处的二次模型：** 由 $\psi(-1, 0) = -e^{-1}$、$\nabla \psi(-1, 0) = (-e^{-1}, 0)^\top$、$\mathbf{H}_\psi(-1, 0) = 2e^{-1}\mathbf{I}$，二阶泰勒二次函数为：
  $$q(x, y) = e^{-1}\bigl(-1 - (x + 1) + (x + 1)^2 + y^2\bigr)$$
- **几何上的一致：** 在 $(-1, 0)$ 附近，曲面 $z = \psi(x, y)$（蓝）与其泰勒抛物面 $z = q(x, y)$（橙）在函数值、梯度和曲率上都一致。
:::

::: {.col .fig}
![](../img/mdl-cal-taylor-quadratic.svg){width=100%}
:::
:::
:::

::: {.slide title="验证泰勒碗的三阶余项缩放"}
[Third-Order Remainder]{.kicker}

在离开 $(-1, 0)$ 的步长 $(-1 + d, d)$ 处求 $\psi(x, y)$ 与其二阶二次近似 $q(x, y)$ 的值，证实余项按 $O(d^3)$ 缩放：

@!multivariable-calculus-hessians

::: {.d2l-note}
把坐标步长 $d$ 从 $0.05$ 翻倍到 $0.10$，会使偏差 $|\psi - q|$ 增大约 $8 = 2^3$ 倍（$0.000119 \to 0.000921$）。每一步都直接跳到该局部二次模型的最小值，就是多变量牛顿法。
:::
:::

::: {.slide title="基于特征值的二阶导数检验"}
[Critical Point Classification]{.kicker}

在临界点 $\nabla f(\mathbf{x}_0) = \mathbf{0}$ 处，把 $\mathbf{v}$ 在对称 Hessian $\mathbf{H} = \mathbf{H}_f(\mathbf{x}_0)$ 的正交归一特征基 $\{(\lambda_i, \mathbf{q}_i)\}$ 中展开，即可将二次型对角化：

$$\mathbf{v}^\top \mathbf{H} \mathbf{v} = \sum_{i=1}^n \lambda_i (\mathbf{q}_i^\top \mathbf{v})^2$$

::: {.d2l-note .rule}
**命题（$\nabla f(\mathbf{x}_0) = \mathbf{0}$ 处的二阶最优性条件）：**

1. **局部最小的必要条件：** 若 $\mathbf{x}_0$ 是局部最小值，则 $\mathbf{H} \succeq 0$（所有 $\lambda_i \ge 0$）。
2. **严格局部最小的充分条件：** 若 $\mathbf{H} \succ 0$（所有 $\lambda_i > 0$），则当 $\boldsymbol{\delta} \ne \mathbf{0}$ 充分小时，$f(\mathbf{x}_0 + \boldsymbol{\delta}) - f(\mathbf{x}_0) \ge \tfrac{1}{4}\lambda_{\min}\|\boldsymbol{\delta}\|^2 > 0$，因此 $\mathbf{x}_0$ 是严格局部最小值（若 $\mathbf{H} \prec 0$，则为严格局部最大值）。
3. **鞍点：** 若 $\mathbf{H}$ 既有严格正特征值又有严格负特征值，则 $f$ 沿正特征向量上升、沿负特征向量下降，故 $\mathbf{x}_0$ 是**鞍点**。
:::
:::

::: {.slide title="临界点处的四种曲率形态"}
[Geometric Classification]{.kicker}

![](../img/mdl-cal-second-derivative-test.svg){width=92%}

- **(a) $\mathbf{H} \succ 0$（局部最小值）：** 所有特征值为正（$\psi$ 在 $(-1/\sqrt{2}, 0)$ 处）；等高线为椭圆，$-\mathbf{H}\mathbf{v}$ 指向内部。
- **(b) $\mathbf{H} \prec 0$（局部最大值）：** 所有特征值为负（$\psi$ 在 $(+1/\sqrt{2}, 0)$ 处）；曲面沿所有方向向下弯曲。
- **(c) 不定 $\mathbf{H}$（鞍点）：** 特征值符号混合（$x^4 + y^4 - 4xy$ 在 $\mathbf{0}$ 处 $\lambda = \pm 4$）；双曲等高线沿一个轴向内、沿另一轴向外流动。
- **(d) 奇异半定 $\mathbf{H}$（无法判定）：** 零特征值使更高阶项起主导（$x^2 + y^4$ 是最小值，$x^2 - y^4$ 是鞍点，但两者的 $\mathbf{H}(\mathbf{0}) = \operatorname{diag}(2, 0)$）。
:::

::: {.slide title="数值分类与平坦方向陷阱"}
[Finite-Difference Hessians]{.kicker}

用中心二阶差分计算 $2 \times 2$ Hessian 并按特征值对临界点分类时，需要给零点容差 `tol` 取正值，以免沿平坦四次方向上的差分截断误差被误认为真实的曲率：

@!mdl-multivariable-calculus-the-second-derivative-test

::: {.d2l-note .warn}
在谷形曲面 $x^2 + y^4$ 的 $(0, 0)$ 处，真实的二阶偏导 $\partial_{yy} f(0, 0)$ 为 $0$，但步长 $h = 10^{-4}$ 的有限差分给出 $2h^2 = 2 \times 10^{-8} > 0$。取 `tol=1e-6` 就会正确地把二阶检验标记为**无法判定**。
:::
:::

::: {.slide title="为什么鞍点在高维景观中占主导"}
[Random Matrix Theory]{.kicker}

::: {.cols .vc}
::: {.col}
- **随机 Hessian 中的特征值排斥：** 在 $n$ 维中，局部极小值要求全部 $n$ 个特征值为正。对 GOE 随机对称矩阵，$P(\mathbf{H} \succ 0) \sim \exp(-\frac{\ln 3}{4}n^2) \ll 2^{-n}$。
- **损失与指数（Dauphin 等，2014）：** 高损失处的临界点压倒性地是鞍点（负 $\lambda_i$ 占比高），而局部极小值集中在接近全局最小损失的底部附近。
:::

::: {.col .fig .big}
@fig:ch34-calc-highd-saddles
:::
:::
:::

::: {.slide title="约束优化与拉格朗日乘数"}
[Constraint Surfaces]{.kicker}

::: {.cols .vc}
::: {.col}
- **把 $\mathbf{x}$ 限制在 $\{g(\mathbf{x}) = c\}$ 上：** 在约束局部最优点 $\mathbf{x}^\star$ 处，任何切于约束曲面的移动 $\mathbf{v}$ 必须使 $f$ 的一阶变化为零，故 $\mathbf{v} \cdot \nabla f(\mathbf{x}^\star) = 0$。
- **相切处梯度共线：** 由于 $\nabla g(\mathbf{x}^\star) \ne \mathbf{0}$ 是约束曲面的法向，每个与 $\nabla g(\mathbf{x}^\star)$ 正交的向量也与 $\nabla f(\mathbf{x}^\star)$ 正交，从而得到**拉格朗日条件**：
  $$\nabla f(\mathbf{x}^\star) = \mu\,\nabla g(\mathbf{x}^\star)$$
- **算例（$xy = 1$ 上的 $\min x^2 + y^2$）：** $(2x, 2y) = \mu(y, x)$ 联立 $xy = 1$ 得 $\mu = 2$，最近点为 $\pm(1, 1)$，距离平方为 $2$。
:::

::: {.col .fig}
![](../img/mdl-cal-lagrange-tangency.svg){width=100%}
:::
:::
:::

::: {.slide title="概念检查：多变量微积分"}
[Review & Practice]{.kicker}

检验你对方向导数、Hessian 特征值和拉格朗日乘数的理解：

1. **方向导数与水平集：** 在 $(0, \log 2)$ 处，log-sum-exp 有 $\nabla f = (\tfrac{1}{3}, \tfrac{2}{3})^\top$。在所有单位向量 $\mathbf{u}$ 上，方向导数 $D_{\mathbf{u}}f$ 的最大可能值是多少？它沿哪个单位向量 $\mathbf{u}$ 达到？
2. **Hessian 分类：** 设 $\nabla f(\mathbf{x}_0) = \mathbf{0}$ 且 $\mathbf{H}_f(\mathbf{x}_0) = \begin{bmatrix} 1 & 3 \\ 3 & 1 \end{bmatrix}$。$\mathbf{x}_0$ 是局部极小值、局部极大值还是鞍点？
3. **最大熵的拉格朗日乘数：** 在约束 $g(\mathbf{p}) = \sum_i p_i = 1$ 下最大化 $\mathbf{z} \cdot \mathbf{p} - \sum_i p_i \log p_i$，得 $z_i - \log p_i - 1 = \mu$。哪个概率分布 $\mathbf{p}^\star$ 是其解？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 由柯西–施瓦茨不等式，方向导数的最大值为 $\|\nabla f\|_2 = \sqrt{(1/3)^2 + (2/3)^2} = \sqrt{5}/3 \approx 0.745$，沿 $\mathbf{u} = \nabla f / \|\nabla f\|_2 = \frac{1}{\sqrt{5}}(1, 2)^\top$ 达到。
2. $\mathbf{H}_f(\mathbf{x}_0)$ 的迹为 $2$，行列式为 $1 - 9 = -8 < 0$（特征值 $\lambda_1 = 4 > 0$ 沿 $(1,1)^\top$，$\lambda_2 = -2 < 0$ 沿 $(1,-1)^\top$）。由于特征值异号，尽管对角线元素为正，$\mathbf{x}_0$ 仍是**鞍点**。
3. 解 $z_i - \log p_i - 1 = \mu$ 得 $p_i = e^{z_i - 1 - \mu} \propto e^{z_i}$；归一化使 $\sum_i p_i = 1$，即得 **softmax** 分布 $p_i^\star = e^{z_i} / \sum_k e^{z_k}$。
:::
:::

::: {.slide title="总结：多变量微积分工具箱"}
[Key Takeaways]{.kicker}

| 数学对象 / 法则 | 公式与条件 | 几何与深度学习解释 |
| :--- | :--- | :--- |
| **多变量线性模型** | $\ell(\mathbf{w}+\boldsymbol{\epsilon}) = \ell(\mathbf{w}) + \boldsymbol{\epsilon}\cdot\nabla_{\mathbf{w}}\ell(\mathbf{w}) + o(\|\boldsymbol{\epsilon}\|)$ | 偏导数连续（$C^1$）时成立；预测权重的联合移动 |
| **方向导数** | $D_{\mathbf{u}}\ell(\mathbf{w}) = \mathbf{u} \cdot \nabla_{\mathbf{w}}\ell(\mathbf{w})$（$\|\mathbf{u}\|_2 = 1$） | 沿射线 $\mathbf{u}$ 的瞬时斜率；界于 $[-\|\nabla\ell\|_2, +\|\nabla\ell\|_2]$ |
| **最陡下降与等高线** | $\mathbf{u}^\star = -\nabla\ell / \|\nabla\ell\|_2$；$\mathbf{v}_{\text{tangent}} \cdot \nabla\ell = 0$ | $-\nabla\ell$ 垂直于水平集 $\{\ell = c\}$ 并指向下坡方向 |
| **对称 Hessian $\mathbf{H}_f$** | $[\mathbf{H}_f]_{ij} = \frac{\partial^2 f}{\partial x_i \partial x_j} = \frac{\partial^2 f}{\partial x_j \partial x_i}$ | 刻画曲面曲率；对 log-sum-exp，$\mathbf{H} = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$ |
| **二阶泰勒模型** | $f(\mathbf{x}_0+\boldsymbol{\delta}) \approx f(\mathbf{x}_0) + \nabla f\cdot\boldsymbol{\delta} + \tfrac{1}{2}\boldsymbol{\delta}^\top\mathbf{H}_f\boldsymbol{\delta}$ | 局部二次碗；解释切平面的 $O(\|\boldsymbol{\delta}\|^2)$ 偏差 |
| **二阶导数检验** | 在 $\nabla f(\mathbf{x}_0)=\mathbf{0}$ 处 $\mathbf{v}^\top\mathbf{H}\mathbf{v} = \sum_i \lambda_i (\mathbf{q}_i^\top\mathbf{v})^2$ | $\lambda_i > 0 \Rightarrow$ 严格极小；$\lambda_i < 0 \Rightarrow$ 严格极大；符号混合 $\Rightarrow$ 鞍点 |
| **拉格朗日乘数** | 在 $g(\mathbf{x}) = c$ 上 $\nabla f(\mathbf{x}^\star) = \mu\,\nabla g(\mathbf{x}^\star)$ | $f$ 的水平集与约束曲面相切（$\nabla g(\mathbf{x}^\star) \ne \mathbf{0}$） |
:::
