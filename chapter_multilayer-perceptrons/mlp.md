```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 多层感知机
:label:`sec_mlp`

在 :numref:`chap_classification` 中，softmax 回归通过对输入像素取仿射加权和 $o_j = \sum_{i=1}^d x_i w_{ij} + b_j$ 为每个服装类别打分。这种线性形式固化了两条严重的限制：

1. **单调性：** 增大特征 $x_i$ 总是把 $o_j$ 推向同一方向（$w_{ij} > 0$ 时向上，$w_{ij} < 0$ 时向下）。然而许多真实关系是非单调的：体温无论向*哪个*方向偏离 $37^\circ\textrm{C}$，健康风险都会上升。
2. **没有特征交互：** 把 $x_i$ 增大一单位，$o_j$ 就改变 $w_{ij}$，与其他所有坐标的取值无关。但在图像中，$(13, 17)$ 处的一个亮像素含义完全不同，取决于邻近像素构成的是衣领、衣袖还是手提包带。

:numref:`fig_mdl-mlp-temperature-risk` 画出了体温的例子。最好的线性分数随温度一路上升，于是它会把体温过低的病人评为最安全。

![健康风险对体温。风险在 $37^\circ\textrm{C}$ 附近最低、两侧都上升，而线性分数只能单调升降。虚线是所画范围内最小二乘的线性拟合。](../img/mdl-mlp-temperature-risk.svg)
:label:`fig_mdl-mlp-temperature-risk`

*多层感知机*（multilayer perceptron，MLP）通过插入一个或多个*隐藏层*（hidden layer）克服这两个限制——隐藏层把原始输入变换成学到的中间表征——在线性输出层做最终预测之前，先施加一个仿射映射，再接一个非线性*激活函数*（activation function）。本节中，我们证明没有线性模型能解四点的 XOR 问题，用两个 ReLU 隐藏单元显式解出 XOR，考察浅层与深层网络能表示什么函数，并比较现代深度学习中使用的各种激活函数。

```{.python .input #mlp-multilayer-perceptrons}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #mlp-multilayer-perceptrons}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #mlp-multilayer-perceptrons}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #mlp-multilayer-perceptrons}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```


## 线性模型的局限：XOR 问题

特征交互最直白的演示只用四个数据点：单位正方形 $\{0, 1\}^2$ 的四个角点，按其*异或*（XOR）标注——当且仅当*恰好一个*坐标等于 $1$ 时 $y = 1$：

| $x_1$ | $x_2$ | $y$ |
|:---:|:---:|:---:|
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

注意这个交互：把 $x_1$ 从 $0$ 翻到 $1$，在 $x_2 = 0$ 时增大 $y$，在 $x_2 = 1$ 时却减小 $y$。

**命题.** 对一切 $w_1, w_2, b \in \mathbb{R}$，线性决策规则"$w_1 x_1 + w_2 x_2 + b > 0$ 则预测类别 1"至少误分四个 XOR 点之一。

**证明.** 反设某 $w_1, w_2, b$ 能正确分类全部四个角点。两个类别 1 的点 $(0, 1)$ 与 $(1, 0)$ 要求 $w_2 + b > 0$ 与 $w_1 + b > 0$，相加得 $w_1 + w_2 + 2b > 0$。同时，两个类别 0 的点 $(0, 0)$ 与 $(1, 1)$ 要求 $b \leq 0$ 与 $w_1 + w_2 + b \leq 0$，相加得 $w_1 + w_2 + 2b \leq 0$，矛盾立现。$\blacksquare$

从几何上看，单位正方形的两条对角线共享中点 $(1/2, 1/2)$（:numref:`fig_mdl-mlp-xor-diagonals`），而任何仿射函数在该点的值等于其在任一对角线两端点值的平均，因此没有直线能分开这两条对角线。

![四个 XOR 点，按类别标注。每条对角线连接同一类的两点，两条对角线交于 $(1/2, 1/2)$，故没有直线能分开两类。](../img/mdl-mlp-xor-diagonals.svg)
:label:`fig_mdl-mlp-xor-diagonals`

## 隐藏层

### 模型

为逃离线性，MLP 在输入特征与输出层之间插入一个或多个*隐藏层*（:numref:`fig_mlp`）。对小批量设计矩阵 $\mathbf{X} \in \mathbb{R}^{n \times d}$（$n$ 个样本、$d$ 个输入特征），宽度 $h$ 的单个隐藏层持有权重 $\mathbf{W}^{(1)} \in \mathbb{R}^{d \times h}$ 与偏置 $\mathbf{b}^{(1)} \in \mathbb{R}^h$，输出层持有权重 $\mathbf{W}^{(2)} \in \mathbb{R}^{h \times q}$ 与偏置 $\mathbf{b}^{(2)} \in \mathbb{R}^q$。两层（单隐藏层）MLP 计算

$$
\begin{aligned}
\mathbf{H} &= \phi\left(\mathbf{X}\mathbf{W}^{(1)} + \mathbf{b}^{(1)}\right),\\
\mathbf{O} &= \mathbf{H}\mathbf{W}^{(2)} + \mathbf{b}^{(2)},
\end{aligned}
$$
:eqlabel:`eq_mlp`

其中偏置沿行广播，非线性*激活函数* $\phi$ 逐元素作用于*预激活*（pre-activation）$\mathbf{Z} = \mathbf{X}\mathbf{W}^{(1)} + \mathbf{b}^{(1)}$，产生隐藏*激活*（activation）$\mathbf{H} \in \mathbb{R}^{n \times h}$。注意参数量：$(d + 1)h + (h + 1)q$。在 Fashion-MNIST（$d = 784, q = 10$）上，$h = 256$ 个单元的隐藏层有 $785 \times 256 + 257 \times 10 = 203{,}530$ 个参数，是 softmax 回归 $7{,}850$ 的 26 倍。

![一个 MLP：4 个输入、1 个含 5 个隐藏单元的隐藏层、3 个输出。两个参数化层都是全连接的。](../img/mlp.svg)
:label:`fig_mlp`

### 非线性的作用

为什么非线性激活 $\phi$ 至关重要？假设我们省略 $\phi$（令 $\phi(z) = z$），则 $\mathbf{H} = \mathbf{X}\mathbf{W}^{(1)} + \mathbf{b}^{(1)}$。把 $\mathbf{H}$ 代入输出方程，两层便坍缩回单个仿射变换：

$$\mathbf{O} = \left(\mathbf{X}\mathbf{W}^{(1)} + \mathbf{b}^{(1)}\right)\mathbf{W}^{(2)} + \mathbf{b}^{(2)} = \mathbf{X}\underbrace{\mathbf{W}^{(1)}\mathbf{W}^{(2)}}_{\mathbf{W}} + \underbrace{\mathbf{b}^{(1)}\mathbf{W}^{(2)} + \mathbf{b}^{(2)}}_{\mathbf{b}}.$$

没有非线性，堆叠再多全连接层也绝不会把函数族扩展到单个线性层之外（而且若隐藏层窄于 $\min(d, q)$，它实际上还把 $\mathbf{W}$ 限制为低秩；见练习 :exref:`ex_mlp-linear-networks`）。插入一个逐元素的非线性，如*修正线性单元*（rectified linear unit，ReLU）

$$\mathrm{ReLU}(z) = \max(z, 0),$$

即可阻止这种代数坍缩。

### 用两个 ReLU 单元解 XOR

有了 ReLU 激活，仅 $h = 2$ 个单元的隐藏层就能干净地解出 XOR :cite:`Goodfellow.Bengio.Courville.2016`。设

$$\mathbf{W}^{(1)} = \begin{pmatrix} 1 & 1 \\ 1 & 1 \end{pmatrix}, \quad \mathbf{b}^{(1)} = (0, -1), \quad \mathbf{w}^{(2)} = (1, -2), \quad b^{(2)} = 0.$$

两个隐藏单元都依赖坐标和 $s = x_1 + x_2$：单元 1 计算 $h_1 = \mathrm{ReLU}(s) = s$，单元 2 计算 $h_2 = \mathrm{ReLU}(s - 1)$，*只在* $s = 2$（即 $(1, 1)$ 处）开启，于是 $o = h_1 - 2h_2$ 减去 $2$，把输出折回 $0$：

```{.python .input #mlp-xor}
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
W1, b1 = np.array([[1, 1], [1, 1]]), np.array([0, -1])
w2, b2 = np.array([1, -2]), 0
H = np.maximum(X @ W1 + b1, 0)  # hidden layer with ReLU
o = H @ w2 + b2  # output layer
for x, h, out in zip(X, H, o):
    print(f'x = {x}, h = {h}, o = {out}')
```

看 :numref:`fig_mdl-mlp-xor` 中的几何：隐藏层把*两个*类别 1 的角点 $(0, 1)$ 与 $(1, 0)$ 映到完全相同的隐藏点 $(1, 0)$，从而让隐藏空间（右）中的直线 $h_1 - 2h_2 = 1/2$ 在输入空间（左）中切出非半空间的对角带 $1/2 < x_1 + x_2 < 3/2$。

![用两个 ReLU 隐藏单元解 XOR。左：在输入空间 $(x_1, x_2)$ 中，网络在对角带 $1/2 < x_1 + x_2 < 3/2$ 内预测类别 1。右：在隐藏空间 $(h_1, h_2)$ 中，两个类别 1 的点坍缩到 $(1, 0)$，一条直线 $h_1 - 2h_2 = 1/2$ 即可分开两类。](../img/mdl-mlp-xor.svg)
:label:`fig_mdl-mlp-xor`

### 更深的网络

更一般地，$K$ 层 MLP 在 $\mathbf{H}^{(0)} = \mathbf{X}$ 之上堆叠 $K - 1$ 个隐藏层，

$$
\begin{aligned}
\mathbf{H}^{(k)} &= \phi\left(\mathbf{H}^{(k-1)}\mathbf{W}^{(k)} + \mathbf{b}^{(k)}\right) \quad (k = 1, \ldots, K-1), \\
\mathbf{O} &= \mathbf{H}^{(K-1)}\mathbf{W}^{(K)} + \mathbf{b}^{(K)},
\end{aligned}
$$

构建从原始输入到类别 logits 的组合式表征层级。

## 表达能力

### 万能逼近

单隐藏层（$K = 2$）可计算的函数类有多丰富？在实数轴（$d = 1$）上，每个 ReLU 隐藏单元 $a_j\,\mathrm{ReLU}(x - t_j)$ 贡献一个*铰链*（hinge）：在其节点 $t_j$ 左侧平坦，右侧斜率改变 $a_j$（:numref:`fig_mdl-mlp-uat-hinges`）。$h$ 个铰链加上一个常数，可产生任意带 $h$ 个内部节点的连续分段折线；由于闭有界区间 $[a, b]$ 上的任何连续函数都能被足够细的折线一致逼近到任意 $\epsilon > 0$ 之内，单个足够宽的 ReLU 隐藏层能以任意精度逼近任何连续的一维函数。

![用 ReLU 铰链之和 $a_j\,\mathrm{ReLU}(x - t_j)$ 逼近区间上的光滑曲线，每处斜率变化一个隐藏单元。](../img/mdl-mlp-uat-hinges.svg)
:label:`fig_mdl-mlp-uat-hinges`

*万能逼近定理*（universal approximation theorem）把这一事实推广到任意输入维度 $d$：单隐藏层 MLP 可用*任意*连续的非多项式激活函数 $\phi$，在 $\mathbb{R}^d$ 的任何紧子集上一致逼近*任何*连续函数到任意精度 :cite:`Cybenko.1989,Leshno.Lin.Pinkus.ea.1993`（经脊函数与 Stone--Weierstrass 定理的二维证明见练习 :exref:`ex_mlp-one-hidden-layer`）。

### 深度与空间折叠

既然一个隐藏层已能逼近任何东西，为什么还要构建*深*网络？因为万能逼近丝毫没有说单个层需要*多少单元*（它可能随 $d$ 指数增长），也没说梯度下降能否从有限数据中学到或泛化。

深度通过*组合*空间折叠映射实现指数级的参数效率 :cite:`Telgarsky.2016`。考虑由两个 ReLU 单元计算的一维帐篷函数（tent function），定义在 $[0, 1]$ 上：

$$g(z) = 2\,\mathrm{ReLU}(z) - 4\,\mathrm{ReLU}(z - 1/2),$$

它在 $[0, 1/2]$ 上从 $0$ 升到 $1$，在 $[1/2, 1]$ 上从 $1$ 落回 $0$（:numref:`fig_mdl-mlp-depth-folding`）。$g$ 与自身复合，每层把 $[0, 1]$ 对折一次：$g \circ g$ 有 $4$ 段线性，$g \circ g \circ g$ 有 $8$ 段，而 $m$ 次复合 $g^{\circ m}$ 由 $m$ 个各含 $2$ 个 ReLU 单元的隐藏层计算（共 $2m$ 个单元），产生有 $2^m$ 段线性的锯齿波。要用*单个*隐藏层表示同样的 $2^m$ 段锯齿，至少需要 $2^m - 1$ 个隐藏单元（$m = 10$ 时一层 $1{,}023$ 个单元，对 $10$ 层共 $20$ 个单元）。

![把两 ReLU 的帐篷函数 $g$ 自身复合 $m$ 次，每层使线性段数翻倍，只用 $2m$ 个隐藏单元便产生 $2^m$ 段。](../img/mdl-mlp-depth-folding.svg)
:label:`fig_mdl-mlp-depth-folding`

## 激活函数
:label:`subsec_activation-functions`

虽然几乎任何非多项式 $\phi$ 都足以万能逼近，但梯度下降的优化严重依赖导数 $\phi'(z)$。对预激活为 $z_j = \sum_i x_i w^{(1)}_{ij} + b^{(1)}_j$、激活为 $h_j = \phi(z_j)$ 的隐藏单元 $j$，链式法则把每个进入的权重梯度乘上局部斜率 $\phi'(z_j)$：

$$\frac{\partial l}{\partial w^{(1)}_{ij}} = \frac{\partial l}{\partial h_j}\,\phi'(z_j)\,x_i.$$

凡 $\phi'(z_j) \approx 0$ 处，梯度流便会停滞。:numref:`fig_mdl-mlp-activations` 比较四种主要激活函数及其导数。

![Four activation functions $\phi(z)$ (left) and their derivatives $\phi'(z)$ (right): ReLU and GELU (top), sigmoid and $\tanh$ (bottom).](../img/mdl-mlp-activations.svg)
:label:`fig_mdl-mlp-activations`

- **ReLU 与 Leaky ReLU：** $\mathrm{ReLU}(z) = \max(z, 0)$ 在 $z > 0$ 时导数为 $1$，$z < 0$ 时为 $0$（习惯上 $z = 0$ 处取 $0$）。由于它在整个正半轴上斜率恒为 $1$，活跃的 ReLU 单元不会随 $z$ 增大而衰减梯度 :cite:`Nair.Hinton.2010,Glorot.Bordes.Bengio.2011`。但如果某单元的权重移到在*所有*训练输入上 $z < 0$，其梯度便永久消失（*死 ReLU*）；*Leaky ReLU* $\max(z, \alpha z)$（$\alpha \approx 0.01$）在 $z < 0$ 时保留小的正斜率，让死单元得以恢复。
- **GELU 与 SiLU（Swish）：** *高斯误差线性单元* $\mathrm{GELU}(z) = z\,\Phi(z)$（$\Phi$ 为标准正态分布函数）及其近亲 $\mathrm{SiLU}(z) = z\,\sigma(z)$ 平滑了 ReLU 在原点的折角（在 $z = 0$ 处以斜率 $1/2$ 通过，并在 $z \approx -0.75$ 附近有轻微的负向凹陷），是现代 Transformer 的默认激活 :cite:`Hendrycks.Gimpel.2016`。
- **Sigmoid 与 Tanh：** 逻辑斯蒂 sigmoid $\sigma(z) = 1/(1 + e^{-z}) \in (0, 1)$ 的导数为 $\sigma'(z) = \sigma(z)(1 - \sigma(z)) \leq 1/4$；零中心的雙曲正切 $\tanh(z) = (1 - e^{-2z})/(1 + e^{-2z}) = 2\sigma(2z) - 1 \in (-1, 1)$（练习 :exref:`ex_mlp-sigmoid-tanh`）的导数为 $1 - \tanh^2(z) \leq 1$。当 $|z|$ 超过约 $3$ 后，两者都饱和到平坦的水平渐近线（$\phi'(z) \to 0$）；$\sigma'(z) \leq 1/4$ 跨 $K$ 层相乘至少把梯度缩小 $4^{-K}$ 倍（*梯度消失*，在 :numref:`sec_numerical_stability` 中分析）。今天，sigmoid 与 $\tanh$ 主要作为有界的*门控*与状态压缩器用于循环架构（:numref:`chap_modern_rnn`）。

## 小结

线性模型在每个坐标上都单调，且无法捕捉 XOR 这类特征交互。多层感知机通过在线性输出层之前插入隐藏层 $\mathbf{H}^{(k)} = \phi(\mathbf{H}^{(k-1)}\mathbf{W}^{(k)} + \mathbf{b}^{(k)})$ 克服这两条限制；没有非线性激活 $\phi$，堆叠的仿射变换会坍缩成单个线性映射。单个足够宽、配任意连续非多项式激活的隐藏层可以逼近紧集上的任何连续函数；而复合 $m$ 个隐藏层反复折叠空间，用 $O(m)$ 个单元造出 $2^m$ 个线性区域。在激活函数中，ReLU（$\max(z, 0)$）与 GELU（$z\Phi(z)$）等修正单元在正输入上保持单位或近单位斜率，避免了 sigmoid 或 $\tanh$ 单元深层堆叠时的尾部饱和对梯度的衰减。

## 练习

1. **线性网络。** 没有激活函数时，堆叠层把仿射映射复合成另一个仿射映射。考虑这样一个输入维度 $d$、输出维度 $q$、隐藏宽度 $h_1, \ldots, h_{K-1}$ 的网络。证明它表示的恰是权重矩阵 $\mathbf{W}$ 秩至多为 $\min(h_1, \ldots, h_{K-1})$ 的仿射映射 $\mathbf{X}\mathbf{W} + \mathbf{b}$。用这一结果举一个例子：给线性模型加一个隐藏层反而严格缩小了其函数类。
   :exlabel:`ex_mlp-linear-networks`
1. **手算 XOR。** :numref:`fig_mdl-mlp-xor` 展示了一个两单元 ReLU 网络：把类别 1 的两个输入映到同一隐藏点来计算 XOR。
    1. 找出另一个两单元 ReLU 网络的权重，它同样计算 XOR，但把类别 1 的两个输入映到*不同*的隐藏点，并在四个输入上验证。
    1. 证明任何只有一个 ReLU 隐藏单元加线性输出的网络，无论对其输出取什么阈值，都无法正确分类 XOR。
1. **Sigmoid 与 tanh。** 这两个压缩函数关系密切。
    1. 证明 $\tanh(z) = 2\sigma(2z) - 1$。
    1. 证明对每个带 tanh 隐藏激活的 MLP，都存在同架构、带 sigmoid 隐藏激活且计算同一函数的 MLP，反之亦然。说明权重与偏置如何变化。
   :exlabel:`ex_mlp-sigmoid-tanh`

1. **深度与线性段数。** ● 实数轴上带 $h$ 个隐藏单元的单隐藏层 ReLU 网络至多有 $h + 1$ 段线性，而每与 :numref:`fig_mdl-mlp-depth-folding` 的两单元帐篷复合一次，段数便翻倍。本题对每层三单元的网络把深度的收益算精确。
    1. 取三个隐藏单元 $\mathrm{ReLU}(w_j x + b_j)$，输入权重 $w_1 = w_2 = 1$、$w_3 = -1$，节点 $-b_j/w_j$ 位于 $1/6$、$2/6$、$4/6$。选输出权重与输出偏置，使网络的输出 $f$ 在 $x = 0, 1/6, 2/6, 4/6, 1$ 处取值 $0, 1, 0, 1, 0$。
    1. 数出 $f \circ f$ 在 $[0, 1]$ 上的线性段数，以及 $m$ 次复合 $f \circ \cdots \circ f$ 的段数。用"与 $f$ 复合如何折叠图像"解释：为什么每次复合是乘而非加。
    1. $m$ 次复合由每层三单元、共 $m$ 个隐藏层的网络计算。单隐藏层网络要用多少隐藏单元才能表示同一函数？比较两个网络的参数量。

    *改编自 Simon Prince，
    [Understanding Deep Learning](https://udlbook.github.io/udlbook/)，习题 4.8。*
1. **一个隐藏层就够了。** ● 在实数轴上，单个隐藏层以折线逼近连续函数，每个节点一个铰链。在平面上没有可安放的节点，证明需要另一个想法：只沿一个方向变化的函数。
    1. 设 $\psi$ 在 $\mathbb{R}$ 上连续，$\mathbf{w} \in \mathbb{R}^2$。证明单个隐藏层能在平面的任何紧子域上一致逼近*脊函数*（ridge function）$\psi(\mathbf{w}^\top \mathbf{x})$——它沿每条与 $\mathbf{w}$ 正交的直线都是常数。
    1. Stone–Weierstrass 定理陈述如下：设紧集上的一组连续函数对和、积与数乘封闭，包含常数函数，且对任意两个不同点都有函数在其中取不同值，则紧集上的每个连续函数都是这组函数的一致极限。证明 $\cos(\boldsymbol{\omega}^\top \mathbf{x})$ 与 $\sin(\boldsymbol{\omega}^\top \mathbf{x})$（$\boldsymbol{\omega} \in \mathbb{R}^2$）的有限线性组合构成这样一组函数。
    1. 得出结论：单个隐藏层能逼近平面紧子集上的任何连续函数。
   :exlabel:`ex_mlp-one-hidden-layer`

    *改编自 Michael Nielsen，
    [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/chap4.html)，第 4 章。*

:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/90)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/91)
:end_tab:

:begin_tab:`tensorflow`
[Discussions](https://d2l.discourse.group/t/226)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/17984)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §4.1]{.kicker}

多层感知机：隐藏层与非线性<br>**XOR 与特征交互 · 隐藏表征 · 万能逼近 · 深度折叠 · 激活函数导数**
:::
:::

::: {.slide title="线性模型的两条结构性限制"}
[线性为何失败]{.kicker}

::: {.cols .vc}
::: {.col}
- **每个坐标上都单调：** 增大特征 $x_i$ 总把 $o_j = \sum_i x_i w_{ij} + b_j$ 推向同一方向，而真实量（如健康风险对体温）在 $37^\circ\textrm{C}$ *两侧*都上升。
- **零特征交互：** $x_i$ 加 $1$ 就把 $o_j$ 移 $w_{ij}$，与其他特征无关；而一个亮像素的含义取决于邻居构成的是衣领还是衣袖。
- **学到的中间特征：** 手工枚举 $d = 784$ 个像素间的多像素交互不可行——隐藏层直接从数据中学出它们。
:::

::: {.col .fig .big}
@fig:ch04-mlp-monotonicity-limits
:::
:::
:::

::: {.slide title="XOR 问题：四点无直线可分"}
[特征交互]{.kicker}

::: {.cols .vc}
::: {.col}
- **$\{0, 1\}^2$ 上的方向反转：** 把 $x_1$ 从 $0$ 翻到 $1$，在 $x_2 = 0$ 时*增大* $y = x_1 \oplus x_2$，在 $x_2 = 1$ 时却*减小* $y$。
- **不可能性的代数证明：** 类 1 于 $(0, 1), (1, 0)$ 要求 $w_1 + w_2 + 2b > 0$，类 0 于 $(0, 0), (1, 1)$ 要求 $w_1 + w_2 + 2b \le 0$——矛盾。$\blacksquare$
- **共享的对角线中点：** 两条对角线都交于 $(1/2, 1/2)$，故每个线性分类器至少误分一个角点。
:::

::: {.col .fig .big}
@fig:ch04-mlp-xor-impossibility
:::
:::
:::

::: {.slide title="隐藏层：仿射映射之后接非线性"}
[MLP 架构]{.kicker}

MLP 通过插入一个或多个*隐藏层*克服线性：在输出层之前，把小批量 $\mathbf{X} \in \mathbb{R}^{n \times d}$ 变换为学到的表征 $\mathbf{H} \in \mathbb{R}^{n \times h}$：

::: {.cols .vc}
::: {.col}
$$\mathbf{H} = \phi\left(\mathbf{X}\mathbf{W}^{(1)} + \mathbf{b}^{(1)}\right)$$
$$\mathbf{O} = \mathbf{H}\mathbf{W}^{(2)} + \mathbf{b}^{(2)}$$

- **第一层参数：** $\mathbf{W}^{(1)} \in \mathbb{R}^{d \times h}$ 与广播的行偏置 $\mathbf{b}^{(1)} \in \mathbb{R}^h$ 计算预激活 $\mathbf{Z} \in \mathbb{R}^{n \times h}$。
- **逐元素激活 $\phi$：** 逐项施加标量非线性（如 $\mathrm{ReLU}(z) = \max(z, 0)$）。
- **输出层：** $\mathbf{W}^{(2)} \in \mathbb{R}^{h \times q}$ 与 $\mathbf{b}^{(2)} \in \mathbb{R}^q$ 把隐藏特征 $\mathbf{H}$ 映为类别 logits $\mathbf{O} \in \mathbb{R}^{n \times q}$。
:::

::: {.col .fig}
![](../img/mlp.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="为何不带 φ 的线性堆叠会坍缩"}
[非线性的作用]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{O} = \mathbf{X}\underbrace{\mathbf{W}^{(1)}\mathbf{W}^{(2)}}_{\mathbf{W}} + \underbrace{\mathbf{b}^{(1)}\mathbf{W}^{(2)} + \mathbf{b}^{(2)}}_{\mathbf{b}}$$

- **表达能力零增益：** 没有 $\phi$，任何线性层堆叠都乘成单个 $d \times q$ 仿射映射，仍然解不了 XOR。
- **低秩瓶颈：** 若 $h_k < \min(d, q)$，则 $\mathrm{rank}(\mathbf{W}) \le h_k$，反而严格*缩小*线性模型类。
- **非线性阻断结合律：** 逐元素的 $\mathrm{ReLU}(z) = \max(z, 0)$ 阻止 $\mathrm{ReLU}(\mathbf{X}\mathbf{W}^{(1)})\mathbf{W}^{(2)}$ 分解为 $\mathbf{X}(\mathbf{W}^{(1)}\mathbf{W}^{(2)})$。
:::

::: {.col .fig}
@fig:ch04-mlp-linear-collapse
:::
:::
:::

::: {.slide title="用两个 ReLU 隐藏单元显式解 XOR"}
[构造性示例]{.kicker}

取 $h = 2$ 个 ReLU 隐藏单元，让两个单元都读坐标和 $s = x_1 + x_2$、阈值分别设在 $0$ 与 $1$，即可闭式地解出 XOR：

@mlp-xor

- **单元 1（$h_1 = \mathrm{ReLU}(x_1 + x_2)$）：** 跟踪四个角点上的和 $s \in \{0, 1, 2\}$。
- **单元 2（$h_2 = \mathrm{ReLU}(x_1 + x_2 - 1)$）：** 在 $(0, 0), (0, 1), (1, 0)$ 上保持 $0$，*只在* $(1, 1)$ 开启（$h_2 = 1$），于是 $o = h_1 - 2h_2$ 减 $2$，把 $(1, 1)$ 折回 $0$。
:::

::: {.slide title="另一组 XOR 权重与单单元的极限"}
[构造性示例 · 唯一性]{.kicker}

::: {.cols .vc}
::: {.col}
- **不同的隐藏点：** 设 $h_1 = \mathrm{ReLU}(x_1 - x_2)$、$h_2 = \mathrm{ReLU}(x_2 - x_1)$，则 $(1, 0) \mapsto (1, 0)$、$(0, 1) \mapsto (0, 1)$，而两个类 0 的角点 $(0, 0)$ 与 $(1, 1)$ 都坍缩到 $(0, 0)$，$o = h_1 + h_2$ 干净地解出 XOR。
- **为什么 1 个 ReLU 隐藏单元解不了 XOR：** 单个单元 $h_1 = \mathrm{ReLU}(w_1 x_1 + w_2 x_2 + b)$ 沿 $(w_1, w_2)$ 单调，至多切出一个半空间——故 $h \ge 2$ 是最小值。
:::

::: {.col .fig .big}
@fig:ch04-mlp-xor-two-solutions
:::
:::
:::

::: {.slide title="XOR 的几何：折叠空间直到可分"}
[表征学习]{.kicker}

并排看输入空间 $(x_1, x_2)$ 与学到的隐藏空间 $(h_1, h_2)$，揭示隐藏层如何分类不可分的集合：

::: {.cols .vc}
::: {.col}
- **输入空间（左）：** 网络用两个半空间的交切出对角带 $1/2 < x_1 + x_2 < 3/2$。
- **隐藏空间（右）：** 映射 $(x_1, x_2) \mapsto (h_1, h_2)$ 沿 $x_1 + x_2 = 1$ 折叠单位正方形，把*两个*类 1 的角点 $(0, 1)$ 与 $(1, 0)$ 坍缩到同一个隐藏点 $(1, 0)$。
- **线性读出：** 在隐藏空间中，一条直线 $h_1 - 2h_2 = 1/2$ 干净地分开类别 $1$ 与类别 $0$。
:::

::: {.col .fig .big}
![](../img/mdl-mlp-xor.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="参数缩放与深度组合层级"}
[从 2 层到 K 层]{.kicker}

::: {.cols .vc}
::: {.col}
- **一般的单隐藏层参数量：** $(d + 1)h + (h + 1)q = dh + h + hq + q$ 个参数，每样本 $dh + hq$ 次乘加。
- **Fashion-MNIST 上的第一层主导（$d = 784, h = 256, q = 10$）：** $\mathbf{W}^{(1)}, \mathbf{b}^{(1)}$ 持有 $203{,}530$ 个参数中的 $785 \times 256 = 200{,}960$ 个，占模型的近 $99\%$。
- **加第二个隐藏层（$256 \to 256$）：** 增加 $257 \times 256 = 65{,}792$ 个参数（共 $269{,}322$）。
:::

::: {.col .fig .big}
@fig:ch04-mlp-param-scaling
:::
:::
:::

::: {.slide title="一维万能逼近：ReLU 铰链之和"}
[表达能力 · 宽度]{.kicker}

单个隐藏层（$K = 2$）能表示什么函数？在实数轴（$d = 1$）上，每个 ReLU 单元 $a_j\,\mathrm{ReLU}(x - t_j)$ 相当于节点 $t_j$ 处的*铰链*：

::: {.cols .vc}
::: {.col}
- **分段折线：** 单元 $j$ 在 $x \le t_j$ 时为 $0$，在 $x > t_j$ 时把总斜率改变 $a_j$。$h$ 个铰链加一个输出偏置即可构造带 $h$ 个内部节点（$h + 1$ 段线性）的*任意*连续折线。
- **$[a, b]$ 上的一致逼近：** 由于闭有界区间上的任何连续函数都能被足够细的折线逼近到 $\epsilon > 0$ 之内，足够宽的单个 ReLU 层可逼近任何连续的一维函数。
:::

::: {.col .fig .big}
![](../img/mdl-mlp-uat-hinges.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="万能逼近定理及其极限"}
[表达能力 · 保证 vs. 现实]{.kicker}

::: {.cols .vc}
::: {.col}
- **万能逼近（Cybenko, 1989; Leshno 等, 1993）：** 对任意连续非多项式 $\phi$ 与紧集 $K \subset \mathbb{R}^d$ 上的连续 $f$，单隐藏层 MLP $g(\mathbf{x}) = \sum_{j=1}^h v_j\phi(\mathbf{w}_j^\top\mathbf{x} + b_j) + b^{(2)}$ 满足 $\sup_{\mathbf{x} \in K}|f(\mathbf{x}) - g(\mathbf{x})| < \epsilon$。
- **指数宽度诅咒：** 在 $\mathbb{R}^d$ 中用单个隐藏层匹配振荡函数可能需要 $h = \Omega(\epsilon^{-d})$ 个单元。
- **无可学习性保证：** 只证明好权重*存在*，不保证 SGD 能找到它们或从有限样本泛化。
:::

::: {.col .fig .big}
@fig:ch04-mlp-uat-curse
:::
:::
:::

::: {.slide title="深度为何重要：复合折叠使段数相乘"}
[表达能力 · 深度效率]{.kicker}

给*单个*隐藏层加单元是逐个加铰链（$h + 1$ 段线性）；而堆叠层是*组合*空间折叠映射，**相乘**线性段数（Telgarsky, 2016）：

::: {.cols .vc}
::: {.col}
- **两 ReLU 的帐篷映射：** 在 $[0, 1]$ 上，两个 ReLU 单元计算对称的帐篷函数：
  $$g(z) = 2\,\mathrm{ReLU}(z) - 4\,\mathrm{ReLU}(z - 1/2)$$
- **跨深度的指数折叠：** 每与 $g$ 复合一次就把 $[0, 1]$ 对折，线性段翻倍：$g^{\circ m}$ 有 $2^m$ 段线性，只用 $m$ 个各 2 单元的隐藏层（共 $2m$ 个单元）。
- **10 层 vs. 1 层：** $m = 10$ 时，$20$ 个 ReLU 单元的深网络产出 $2^{10} = 1{,}024$ 段；单隐藏层要匹配它需要 $2^{10} - 1 = 1{,}023$ 个单元。
:::

::: {.col .fig}
![](../img/mdl-mlp-depth-folding.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="激活函数与梯度流"}
[激活函数 · 概览]{.kicker}

任何非多项式 $\phi$ 都足以万能逼近，但梯度下降训练依赖导数 $\phi'(z)$——链式法则用它在每个入口为权重梯度放行：

::: {.cols .vc}
::: {.col}
$$\frac{\partial l}{\partial w^{(1)}_{ij}} = \frac{\partial l}{\partial h_j}\,\phi'(z_j)\,x_i$$

- **修正激活（上）：** ReLU 在正预激活上保持斜率 $1$，GELU 在 $z \gtrsim 1$ 后接近 $1$，让梯度跨深层不衰减地通过。
- **压缩激活（下）：** Sigmoid 与 $\tanh$ 把 $\mathbb{R}$ 压进有界区间，其导数 $\phi'(z) \to 0$ 在两个尾部（$|z| \gtrsim 3$）饱和。
:::

::: {.col .fig}
![](../img/mdl-mlp-activations.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="修正激活：ReLU、Leaky ReLU 与 GELU"}
[激活函数 · 不饱和]{.kicker}

现代深度网络的隐藏层默认使用修正非线性，因为它们在正输入上从不饱和：

- **ReLU（$\mathrm{ReLU}(z) = \max(z, 0)$）：** 导数在 $z > 0$ 时为 $1$、$z < 0$ 时为 $0$（$z = 0$ 处习惯取 $0$）。单次比较即可求值，活跃单元的梯度无衰减通过。
- **死 ReLU 陷阱与 Leaky ReLU：** 若一次大的梯度更新把某单元的权重推到*所有*训练样本上 $z_j < 0$，$\phi'(z_j) = 0$ 便永久清零其权重梯度。*Leaky ReLU* $\max(z, \alpha z)$（$\alpha \approx 0.01$）保留小的负半轴斜率，让不活跃的单元得以恢复。
- **GELU（$z\,\Phi(z)$）与 SiLU（$z\,\sigma(z)$）：** 用标准正态分布函数 $\Phi(z)$（或逻辑斯蒂 $\sigma(z)$）加权 $z$，平滑 ReLU 在 $z = 0$ 的折角（$\mathrm{GELU}'(0) = 1/2$），并在 $z \approx -0.75$ 附近有轻微负向凹陷。现代 Transformer 的标准配置。
:::

::: {.slide title="压缩激活：Sigmoid、Tanh 与饱和"}
[激活函数 · 有界门控]{.kicker}

经典神经网络用光滑的 S 形曲线把 $\mathbb{R}$ 压进 $(0, 1)$ 或 $(-1, 1)$，但跨深度会严重衰减梯度：

- **逻辑斯蒂 sigmoid：** $\sigma(z) = \frac{1}{1 + e^{-z}} \in (0, 1)$ 的导数 $\sigma'(z) = \sigma(z)(1 - \sigma(z)) \le 1/4$（在 $z = 0$ 处最大）。即便在 $z = 0$ 附近，堆 $K = 10$ 层 sigmoid 也至少把梯度缩小 $4^{-10} \approx 10^{-6}$。
- **双曲正切：** $\tanh(z) = \frac{1 - e^{-2z}}{1 + e^{-2z}} = 2\sigma(2z) - 1 \in (-1, 1)$ 零中心，导数在 $z = 0$ 处为 $1 - \tanh^2(z) \le 1$ 的最大值，避免了原点附近的 $1/4$ 惩罚。
- **$|z| = 4$ 处的尾部饱和：** $z = \pm 4$ 时 $\sigma'(\pm 4) \approx 0.018$、$\tanh'(\pm 4) \approx 0.0013$——两者都把梯度压掉 $>98\%$。今天，$\sigma$ 与 $\tanh$ 多作为概率输出或 LSTM/GRU 中的乘性*门控*，而非深层隐藏激活。
:::

::: {.slide title="激活导数的定量比较"}
[激活函数 · 正面对决]{.kicker}

::: {.cols .vc}
::: {.col}
- **正尾（$z = +4$）：** ReLU、Leaky ReLU 与 GELU 都保持单位斜率（$\phi'(+4) = 1.000$）；sigmoid（$0.018$）与 $\tanh$（$0.0013$）把梯度衰减 $>98\%$。
- **原点（$z = 0$）：** sigmoid 峰值 $\sigma'(0) = 0.25$（即便不饱和每层也缩 $4\times$）；$\tanh'(0) = 1.00$、$\mathrm{GELU}'(0) = 0.50$。
- **负尾（$z = -4$）：** ReLU 为 $0$（若所有输入都 $z < 0$ 则死亡）；Leaky ReLU 保留斜率 $0.01$ 以便恢复。
:::

::: {.col .fig .big}
@fig:ch04-mlp-rectifier-vs-squashing
:::
:::
:::

::: {.slide title="概念自查：参数、段数与梯度存活"}
[检查]{.kicker}

用三个快算检验你对 MLP 机制的掌握：

1. **双隐藏层参数量：** 在 Fashion-MNIST（$d = 784, q = 10$）上，两个宽度 $256$ 的隐藏层（$784 \to 256 \to 256 \to 10$，含偏置）的 MLP 共有多少参数？若把所有 $\phi$ 去掉呢？
2. **深度 vs. 宽度的段数：** 对一维输入输出，$12$ 个 ReLU 单元放在 $1$ 个隐藏层与放在 $6$ 个各 2 单元的隐藏层，各能造出多少段线性？
3. **5 层斜率乘积：** 沿一串单位权重（$w = 1$）的 $5$ 个隐藏单元，若每个单元在 sigmoid 下位于 $z = 0$、在 ReLU 下位于 $z = 4$，上游梯度各存活多少比例？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **参数：** $785 \times 256 + 257 \times 256 + 257 \times 10 = 200{,}960 + 65{,}792 + 2{,}570 = 269{,}322$。没有 $\phi$ 时，整个网络坍缩为单个 $784 \times 10$ 仿射映射（有效参数 $7{,}850$）。
2. **段数：** 一层 $12$ 个单元至多 $12 + 1 = 13$ 段；$6$ 层各 2 单元（$g^{\circ 6}$）产出 $2^6 = 64$ 段。
3. **梯度存活：** sigmoid 在 $z = 0$ 时保留 $(1/4)^5 = 1/1024 \approx 0.1\%$；ReLU 在 $z = 4$ 时保留 $1^5 = 100\%$。
:::
:::

::: {.slide title="小结：多层感知机与激活函数"}
[要点]{.kicker}

| 概念 / 运算 | 数学形式 | 关键性质 / 复杂度 | 深度学习角色 |
|:--|:--|:--|:--|
| **单隐藏层 MLP** | $\mathbf{H} = \phi(\mathbf{X}\mathbf{W}^{(1)} + \mathbf{b}^{(1)})$, $\mathbf{O} = \mathbf{H}\mathbf{W}^{(2)} + \mathbf{b}^{(2)}$ | $(d + 1)h + (h + 1)q$ 个参数 | 学习非线性特征交互（XOR、图像部件等） |
| **线性坍缩（$\phi = \mathrm{id}$）** | $\mathbf{O} = \mathbf{X}(\mathbf{W}^{(1)}\mathbf{W}^{(2)}) + \mathbf{b}$ | 秩 $\le \min(d, h, q)$ | 证明每个隐藏层的非线性 $\phi$ 不可或缺 |
| **万能逼近** | $\sum_{j=1}^h v_j\,\phi(\mathbf{w}_j^\top\mathbf{x} + b_j) + b^{(2)}$ | 逼近紧集 $K \subset \mathbb{R}^d$ 上的任何连续 $f$ | 保证 $K = 2$ 时存在，但宽度 $h$ 可按 $\Omega(\epsilon^{-d})$ 增长 |
| **深度空间折叠** | $g^{\circ m}(z)$，2-ReLU 帐篷 $g$ | $2m$ 个单元得 $2^m$ 段（$O(m)$ 对 $O(2^m)$） | 解释深层复合为何获得指数参数效率 |
| **ReLU / GELU** | $\max(z, 0)$ / $z\,\Phi(z)$ | $z \gg 0$ 时 $\phi'(z) = 1$；$z \ll 0$ 时 $\phi'(z) = 0$ | 默认隐藏层激活；防止尾部梯度饱和 |
| **Sigmoid / Tanh** | $\frac{1}{1+e^{-z}}$ / $2\sigma(2z) - 1$ | $\sigma'(0) = 1/4$，$\tanh'(0) = 1$；$\phi'(\pm 4) < 0.02$ | 有界门控、二值概率与循环状态压缩器 |
:::

