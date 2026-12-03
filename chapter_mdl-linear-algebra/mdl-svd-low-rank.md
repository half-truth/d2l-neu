# 奇异值分解与低秩近似
:label:`sec_mdl-svd-low-rank`

在 :numref:`sec_mdl-eigendecompositions` 中，我们看到了特征分解如何用矩阵仅仅
做拉伸的那些方向来描述一个方阵，把矩阵的幂化为简单的数字幂。然而，深度学习中
的大多数矩阵并非如此。权重矩阵把一种宽度的输入映射为另一种宽度的输出，而数据
矩阵每一行是一个样本、每一列是一个特征。二者都不会被重复作用于自身的输出，也
都不必是方阵。即使矩阵*恰好*是方阵，特征值仍可能让我们失望。剪切矩阵
$\mathbf{T}=\left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$ 是
*亏损的*（defective）：平面需要两个特征向量方向，它却只有一个；而且在
:numref:`sec_mdl-spectra-in-practice` 中我们见过一个矩阵，它的两个特征值都小于
1，其六次幂却能把一个向量拉长十倍。我们需要一种对*每一个*矩阵都存在的分解，
能直接度量拉伸，并告诉我们用多少个数字就能很好地近似一个大矩阵。

一张具体的照片让最后一个要求变得容易理解。一幅 $400\times500$ 像素的灰度猫照
片不过是一个由 200,000 个数字组成的矩阵。像任何矩阵一样，它可以写成秩一（rank-
one）片段之和，每个片段由一列与一行的外积构成。令人惊讶的是，只需二十个精心挑
选的片段（18,020 个数字，即原始数据的 9%）就能以仅 8% 的相对误差重现这张照片
（:numref:`fig_mdl-la-eckart-young`）。是哪二十个片段做到了这一点？换别的二十
个能否更好？同样的问题贯穿深度学习：它告诉我们一个大型模型的微调适配器需要多
少参数，以及数据集中哪些方向才真正值得保留。

关键想法是：不再要求同一组基同时服务于输入和输出。如果我们允许输入空间有一组
标准正交基、输出空间有另一组标准正交基，那么*每一个*矩阵都化归为一列相互独立
的非负拉伸 $\sigma_1\ge\sigma_2\ge\cdots\ge0$。从这一列数字出发，我们可以直接
读出一个矩阵的秩、它的最佳低秩近似、主成分分析、最小二乘解，以及一个线性系统
对测量误差的敏感程度。回顾 :numref:`sec_linear-algebra` 引入的两种矩阵大小的
度量：Frobenius 范数 $\|\mathbf{A}\|_F$（元素平方和的平方根）与谱范数
$\|\mathbf{A}\|_2$（$\mathbf{A}$ 能拉伸单位向量的最大倍数）。在本节中，二者都
将成为奇异值 $\sigma_i$ 的简单函数。

两个主要结果支撑起后面的内容：对任意矩阵都成立的奇异值分解的存在性，以及
Eckart--Young 定理——它保证截断该分解就得到每个秩上的最佳近似。在此基础上，
伪逆和条件数只需几行即可推出。最后一个小节把这些工具与现代深度学习联系起来，
初读时可以跳过。下面所有数值实验都使用 NumPy；除非另有说明，全文中
$\mathbf{T}$ 表示剪切矩阵，$\mathbf{A}$ 表示一般矩阵。

```{.python .input #svd-imports}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #svd-imports}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #svd-imports}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #svd-imports}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 奇异值分解

### 分解及其几何
:label:`subsec_mdl-svd-rotate-scale-rotate`

在 :numref:`sec_linear-algebra` 中，我们看到对称矩阵
$\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$ 把单位圆映射为一个
椭圆，其半轴沿特征向量 $(1,1)$ 与 $(-1,1)$ 方向，半轴长度为 3 和 1。令人惊讶的
是，一个*非对称*矩阵同样把单位圆映射为一个椭圆（若矩阵奇异则压扁成一条线
段），这一点我们很快会证明。区别在于：落在这个椭圆轴上的正交输入方向不再就是
这些轴本身。取而代之的是两组标准正交标架，一组属于输入空间，一组属于输出空间，
而奇异值分解（singular value decomposition, SVD）同时给出这两组标架。

**定理（奇异值分解）。** *每个实 $m\times n$ 矩阵 $\mathbf{A}$ 都可以写为*

$$
\mathbf{A} = \mathbf{U}\,\boldsymbol{\Sigma}\,\mathbf{V}^\top,
$$
:eqlabel:`eq_mdl-svd`

*其中 $\mathbf{U}\in\mathbb{R}^{m\times m}$ 与
$\mathbf{V}\in\mathbb{R}^{n\times n}$ 是正交矩阵
（$\mathbf{U}^\top\mathbf{U}=\mathbf{I}$，$\mathbf{V}^\top\mathbf{V}=\mathbf{I}$），
而 $\boldsymbol{\Sigma}\in\mathbb{R}^{m\times n}$ 除主对角线上的非负元素
$\sigma_1\ge\sigma_2\ge\cdots\ge\sigma_{\min(m,n)}\ge0$ 外全为零。* $\mathbf{V}$
的列 $\mathbf{v}_i$ 称为*右奇异向量*（right singular vectors），$\mathbf{U}$
的列 $\mathbf{u}_i$ 称为*左奇异向量*（left singular vectors），对角线元素
$\sigma_i$ 称为*奇异值*（singular values）。

用几何语言说，*每个*矩阵无论形状如何，都只是一个正交变换、接着一次对角拉伸、
再接着另一个正交变换。写出 $\mathbf{A}\mathbf{V}=\mathbf{U}\boldsymbol{\Sigma}$
并逐列读出，就把矩阵的作用按方向逐一显式化：

$$
\mathbf{A}\mathbf{v}_i = \sigma_i\,\mathbf{u}_i, \qquad i\le\min(m,n).
$$
:eqlabel:`eq_mdl-svd-action`

每个输入方向 $\mathbf{v}_i$ 被送到对应的输出方向 $\mathbf{u}_i$，并拉伸
$\sigma_i$ 倍；当 $n>m$ 时，多余的方向
$\mathbf{v}_{m+1},\ldots,\mathbf{v}_n$ 被压缩为零。从右往左读
:eqref:`eq_mdl-svd`，把 $\mathbf{A}$ 作用于向量 $\mathbf{x}$ 分三个阶段展开：

1. $\mathbf{V}^\top$ 旋转输入，使每个右奇异向量 $\mathbf{v}_i$ 与坐标轴
   $\mathbf{e}_i$ 对齐；
2. $\boldsymbol{\Sigma}$ 把第 $i$ 条轴拉伸 $\sigma_i$ 倍，且当 $m\ne n$ 时，
   或者补上零坐标、或者去掉多余的坐标，以匹配输出维度；
3. $\mathbf{U}$ 旋转被拉伸的各轴，使第 $i$ 条轴指向 $\mathbf{u}_i$。

这里的"旋转"是正交映射的简便说法，其中也可能包含反射。

:numref:`fig_mdl-la-svd-action` 以剪切 $\mathbf{T}$ 为例展示这三个阶段。它的奇
异值是 $\sigma_1=1.618$ 与 $\sigma_2=0.618$；第一个右奇异向量 $\mathbf{v}_1$
指向 $x$ 轴上方 $58.3^\circ$ 处，而它的像方向 $\mathbf{u}_1$ 指向
$31.7^\circ$。由于输入与输出标架不同，$\mathbf{U}\ne\mathbf{V}$。我们将在
:numref:`subsec_mdl-svd-via-ata` 中推导这些精确数字。

![剪切矩阵 $\mathbf{T}=\left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ 作用于单位圆，从左往右读：$\mathbf{V}^\top$ 旋转 $-58.3^\circ$，$\boldsymbol{\Sigma}$ 沿 $x$ 拉伸 $\varphi=1.618$、沿 $y$ 拉伸 $1/\varphi=0.618$，$\mathbf{U}$ 旋转 $31.7^\circ$。输入标架 $\{\mathbf{v}_i\}$ 与输出标架 $\{\mathbf{u}_i\}$ 不同。](../img/mdl-la-svd-action.svg)
:label:`fig_mdl-la-svd-action`

在 $n$ 维空间中，同样的三个阶段把单位球面变形为一个椭球，其半轴是向量
$\sigma_i\mathbf{u}_i$。如果只有 $r<n$ 个输入方向具有正奇异值，其余 $n-r$ 个
方向被压缩为零，像就是一个平坦的 $r$ 维椭球，位于
$\mathbf{u}_1,\ldots,\mathbf{u}_r$ 张成的空间之内。

**紧形式与瘦形式。** 设 $r$ 为正奇异值的个数（在 :numref:`subsec_mdl-svd-subspaces`
中我们将验证 $r$ 恰为 $\mathbf{A}$ 的秩）。$\boldsymbol{\Sigma}$ 中第 $r$ 行列
之外的每一行和每一列都是零，因此与之配对的奇异向量对乘积毫无贡献。去掉这些零
元素便得到*紧 SVD*（compact SVD），
$\mathbf{A}=\mathbf{U}_r\boldsymbol{\Sigma}_r\mathbf{V}_r^\top$，其中
$\mathbf{U}_r\in\mathbb{R}^{m\times r}$ 与 $\mathbf{V}_r\in\mathbb{R}^{n\times r}$
保存前 $r$ 个奇异向量，且
$\boldsymbol{\Sigma}_r=\operatorname{diag}(\sigma_1,\ldots,\sigma_r)$。介于完整
形式与紧形式之间的是*瘦 SVD*（thin SVD），即数值库按请求返回的默认约简形式：
它在 $\mathbf{U}$ 与 $\mathbf{V}$ 中保留 $\min(m,n)$ 列，且当
$r<\min(m,n)$ 时仍会记录零奇异值。对一个秩为 2 的 $3\times2$ 矩阵，完整因子的
形状是 $3\times3$、$3\times2$ 和 $2\times2$，而瘦因子的形状是 $3\times2$、
$2\times2$ 和 $2\times2$（此处与紧 SVD 一致，因为该矩阵列满秩）。矩阵不是方阵
时完整形式与瘦形式不同；矩阵秩亏损时瘦形式与紧形式不同。
:numref:`fig_mdl-la-svd-forms` 画的是一个秩为 3 的 $6\times4$ 矩阵，对它三种
形式两两不同。

![秩为 $r$ 的 $m\times n$ 矩阵的 SVD 因子形状，按 $m=6$、$n=4$、$r=3$ 等比绘制：(a) 完整形式，(b) 瘦形式，(c) 紧形式，(d) $r$ 个秩一项的二元和。$\boldsymbol{\Sigma}$ 对角线上的实心方块是正奇异值，虚线方块是零奇异值。$\mathbf{U}$ 与 $\mathbf{V}^\top$ 的虚线部分只乘到 $\boldsymbol{\Sigma}$ 的零元素，因此每个更小的形式可以丢弃其中一些而不改变乘积。](../img/mdl-la-svd-forms.svg)
:label:`fig_mdl-la-svd-forms`

**二元和。** 把紧 SVD 按列乘以行展开，就把 $\mathbf{A}$ 表示成秩一矩阵的加权和，
这些秩一矩阵常被称为*二元体*（dyads）：

$$
\mathbf{A} = \sum_{i=1}^{r} \sigma_i\,\mathbf{u}_i\mathbf{v}_i^\top.
$$
:eqlabel:`eq_mdl-svd-dyadic`

每一项 $\mathbf{u}_i\mathbf{v}_i^\top$ 是一个输出方向与一个输入方向的外积，按其
奇异值缩放，且各项已按权重从重到轻排好。对于剪切矩阵，
$\mathbf{T}=\varphi\,\mathbf{u}_1\mathbf{v}_1^\top+\varphi^{-1}\,\mathbf{u}_2\mathbf{v}_2^\top$，
它把矩阵拆成一个权重为 $1.618$ 的片段和一个权重为 $0.618$ 的片段。只保留最重
的若干片段，正是 :numref:`subsec_mdl-eckart-young` 中低秩近似的思想。

### 存在性
:label:`subsec_mdl-svd-via-ata`

$\sigma_i$、$\mathbf{v}_i$ 和 $\mathbf{u}_i$ 从何而来？为什么输出方向恰好标准
正交？:numref:`subsec_mdl-spectral-theorem` 的谱定理保证每个对称矩阵都拥有一组
特征值为实数的标准正交特征向量基。我们可以把它应用于 *Gram 矩阵*
$\mathbf{A}^\top\mathbf{A}$，即由 $\mathbf{A}$ 各列两两点积构成的 $n\times n$
矩阵。这个矩阵是对称的，而且是半正定的（:numref:`subsec_mdl-psd`），因为
$\mathbf{x}^\top\mathbf{A}^\top\mathbf{A}\mathbf{x}=\|\mathbf{A}\mathbf{x}\|^2\ge0$
对每个向量 $\mathbf{x}$ 成立。

**:eqref:`eq_mdl-svd` 的证明（存在性）。** 由谱定理，
$\mathbf{A}^\top\mathbf{A}$ 有一组标准正交特征向量
$\mathbf{v}_1,\ldots,\mathbf{v}_n$，特征值为
$\lambda_1\ge\cdots\ge\lambda_n$。每个特征值都非负，因为
$\lambda_i=\mathbf{v}_i^\top\mathbf{A}^\top\mathbf{A}\mathbf{v}_i=\|\mathbf{A}\mathbf{v}_i\|^2$。
定义

$$
\sigma_i = \sqrt{\lambda_i}, \qquad r = \#\{i : \sigma_i > 0\} .
$$

于是奇异值就是 Gram 矩阵特征值的平方根，$r$ 数出其中为正的个数。对每个
$i\le r$，令 $\mathbf{u}_i = \mathbf{A}\mathbf{v}_i/\sigma_i$。关键的检验是：
这些"推过去"的向量自动标准正交，这由 $\mathbf{v}_j$ 是
$\mathbf{A}^\top\mathbf{A}$ 的特征向量以及 $\mathbf{v}_i$ 标准正交得到：

$$
\mathbf{u}_i^\top\mathbf{u}_j
  = \frac{1}{\sigma_i\sigma_j}\,\mathbf{v}_i^\top\mathbf{A}^\top\mathbf{A}\,\mathbf{v}_j
  = \frac{\lambda_j}{\sigma_i\sigma_j}\,\mathbf{v}_i^\top\mathbf{v}_j
  = \frac{\lambda_j}{\sigma_i\sigma_j}\,\delta_{ij}
  = \delta_{ij} .
$$

因此输入标架的标准正交性经过 $\mathbf{A}^\top\mathbf{A}$ 直接传递到输出标架。
接着检查维度。由于 $r$ 个标准正交向量 $\mathbf{u}_1,\ldots,\mathbf{u}_r$ 位于
$\mathbb{R}^m$ 中，有 $r\le m$；又因为总共有 $n$ 个特征值，$r\le n$；故
$r\le\min(m,n)$，且对每个 $i>r$ 有 $\lambda_i=0$。把
$\mathbf{u}_1,\ldots,\mathbf{u}_r$ 扩充为 $\mathbb{R}^m$ 的标准正交基
$\mathbf{u}_1,\ldots,\mathbf{u}_m$（例如对任意一组扩充向量做 Gram--Schmidt）。
对 $r<i\le n$，$\|\mathbf{A}\mathbf{v}_i\|^2=\lambda_i=0$，于是
$\mathbf{A}\mathbf{v}_i=\mathbf{0}$。逐列比较 $\mathbf{A}\mathbf{V}$ 与
$\mathbf{U}\boldsymbol{\Sigma}$：$\mathbf{U}\boldsymbol{\Sigma}$ 的第 $i$ 列在
$i\le\min(m,n)$ 时为 $\sigma_i\mathbf{u}_i$（当 $i>r$ 时为零），在 $i>m$ 时为
$\mathbf{0}$（此时 $\boldsymbol{\Sigma}$ 没有对角元）。每种情形下，
$\mathbf{A}\mathbf{V}$ 的第 $i$ 列都与 $\mathbf{U}\boldsymbol{\Sigma}$ 的第
$i$ 列一致。故 $\mathbf{A}\mathbf{V}=\mathbf{U}\boldsymbol{\Sigma}$，右乘
$\mathbf{V}^\top=\mathbf{V}^{-1}$ 即得
$\mathbf{A}=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$。$\blacksquare$

这个证明同时是一份操作指南：对对称矩阵 $\mathbf{A}^\top\mathbf{A}$ 做对角化，
取平方根得到奇异值，再把特征向量经 $\mathbf{A}$ 映射过去得到左奇异向量。

让我们手算一遍剪切矩阵，看看每一步的实际运作。对
$\mathbf{T}=\left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$，Gram
矩阵为
$\mathbf{T}^\top\mathbf{T}=\left(\begin{smallmatrix}1&1\\1&2\end{smallmatrix}\right)$。
它的迹为 3、行列式为 1，故特征多项式为 $\lambda^2-3\lambda+1$，特征值为
$(3\pm\sqrt5)/2$。引入黄金比 $\varphi=(1+\sqrt5)/2$，它满足
$\varphi^2=\varphi+1$，这些特征值便整齐地化简为 $\varphi^2$ 和
$\varphi^{-2}$。奇异值因此是 $\sigma_1=\varphi\approx1.618$ 与
$\sigma_2=1/\varphi\approx0.618$，其乘积为 $1=|\det\mathbf{T}|$。

现在求奇异向量。对第一个右奇异向量 $(x,y)$，
$(\mathbf{T}^\top\mathbf{T}-\varphi^2\mathbf{I})(x,y)=\mathbf{0}$ 的第一行为
$(1-\varphi^2)x+y=0$；利用 $\varphi^2-1=\varphi$ 得 $y=\varphi x$，故
$\mathbf{v}_1\propto(1,\varphi)$。作用 $\mathbf{T}$ 得
$\mathbf{T}(1,\varphi)=(1+\varphi,\varphi)=\varphi\,(\varphi,1)$，故
$\mathbf{u}_1\propto(\varphi,1)$。两个向量的长度都是
$\sqrt{1+\varphi^2}=\sqrt{\varphi+2}$，给出角度 $\arctan\varphi=58.3^\circ$ 处
的 $\mathbf{v}_1\approx(0.526,0.851)$ 与 $31.7^\circ$ 处的
$\mathbf{u}_1\approx(0.851,0.526)$。第二对由正交性得到：
$\mathbf{v}_2=(-\varphi,1)/\sqrt{\varphi+2}$ 与
$\mathbf{u}_2=(-1,\varphi)/\sqrt{\varphi+2}$，且确实
$\mathbf{T}\mathbf{v}_2=(1-\varphi,1)/\sqrt{\varphi+2}=\varphi^{-1}\mathbf{u}_2$，
因为 $(1-\varphi)\varphi=-1$。$\mathbf{V}$ 与 $\mathbf{U}$ 都是旋转
$\mathbf{R}_\theta=\left(\begin{smallmatrix}\cos\theta&-\sin\theta\\\sin\theta&\cos\theta\end{smallmatrix}\right)$，
于是剪切矩阵分解为

$$
\mathbf{T} = \begin{bmatrix} 1 & 1\\ 0 & 1\end{bmatrix}
= \mathbf{R}_{31.7^\circ}
  \begin{bmatrix} \varphi & 0\\ 0 & 1/\varphi\end{bmatrix}
  \mathbf{R}_{58.3^\circ}^\top .
$$
:eqlabel:`eq_mdl-shear-svd`

几何上，剪切先把平面旋转 $-58.3^\circ$，再沿 $x$ 轴拉伸 $1.618$ 倍、沿 $y$ 轴
拉伸 $0.618$ 倍，最后只旋转回 $31.7^\circ$。两个角之和为 $90^\circ$，因为
$\mathbf{u}_1$ 不过是 $\mathbf{v}_1$ 交换坐标的结果，这反映了交换矩阵
$\mathbf{J}=\left(\begin{smallmatrix}0&1\\1&0\end{smallmatrix}\right)$ 满足的对称
性 $\mathbf{T}^\top=\mathbf{J}\mathbf{T}\mathbf{J}$。

NumPy 的 `np.linalg.svd` 与我们的手算一致吗？由于奇异向量只在符号上不定
（:numref:`subsec_mdl-svd-uniqueness`），下面的单元把剪切存为 `A`，先固定符号，
使 $\mathbf{u}_1$ 位于第一象限、$\mathbf{U}$ 是真旋转。

```{.python .input #svd-defective-shear}
A = np.array([[1., 1.], [0., 1.]])
U, s, Vt = np.linalg.svd(A)
if U[0, 0] < 0:                         # joint sign choice: u_1 in the first quadrant
    U[:, 0], Vt[0] = -U[:, 0], -Vt[0]
if np.linalg.det(U) < 0:                # joint sign choice: U a rotation (then so is V)
    U[:, 1], Vt[1] = -U[:, 1], -Vt[1]
phi = (1 + np.sqrt(5)) / 2
print('singular values', s.round(4), '  phi, 1/phi', np.array([phi, 1 / phi]).round(4))
print('U =', U.round(3).tolist(), '  Vt =', Vt.round(3).tolist())
print('angles of u_1, v_1 (degrees):', np.degrees(np.arctan2(U[1, 0], U[0, 0])).round(1),
      np.degrees(np.arctan2(Vt[0, 1], Vt[0, 0])).round(1))
print('A v_1 = sigma_1 u_1:', np.allclose(A @ Vt[0], s[0] * U[:, 0]),
      '  sigma_1 sigma_2 =', s.prod().round(6))
```

结果吻合：库返回了 $\varphi$ 与 $1/\varphi$，以及 :eqref:`eq_mdl-shear-svd` 中的
两个旋转。

同样的构造对矩形矩阵原封不动地成立。考虑行为 $(3,1)$、$(1,3)$、$(0,2)$ 的
$3\times2$ 矩阵。其 Gram 矩阵为
$\left(\begin{smallmatrix}10&6\\6&14\end{smallmatrix}\right)$，特征值为
$12\pm\sqrt{40}$。下一个单元直接执行证明的三个步骤（
$\mathbf{A}^\top\mathbf{A}$ 的特征向量、平方根、以及
$\mathbf{u}_i=\mathbf{A}\mathbf{v}_i/\sigma_i$），并把结果与 `np.linalg.svd`
比较。

```{.python .input #svd-verify}
A = np.array([[3., 1.], [1., 3.], [0., 2.]])
lam, V = np.linalg.eigh(A.T @ A)
lam, V = lam[::-1], V[:, ::-1]                     # descending order
sigma = np.sqrt(lam)
U = A @ V / sigma                                   # u_i = A v_i / sigma_i
U_lib, s_lib, Vt_lib = np.linalg.svd(A, full_matrices=False)
print('sigma from eigh:', sigma.round(5), '  from svd:', s_lib.round(5))
print('U orthonormal:', np.allclose(U.T @ U, np.eye(2)), '  same U, V up to sign:',
      np.allclose(abs(U), abs(U_lib)), np.allclose(abs(V), abs(Vt_lib.T)))
print('rebuild error:', np.linalg.norm((U * sigma) @ V.T - A).round(12))
```

两条路径都给出 $\sigma_1=\sqrt{12+\sqrt{40}}\approx4.281$ 与
$\sigma_2=\sqrt{12-\sqrt{40}}\approx2.382$。正如证明所承诺的，推过去的向量
$\mathbf{u}_i$ 自动标准正交，且 $\mathbf{U}$ 与 $\mathbf{V}$ 在符号上与库的输出
一致。

### 唯一性与最大拉伸
:label:`subsec_mdl-svd-uniqueness`

矩阵的 SVD 唯一吗？奇异*值*总是唯一的，因为它们是
$\mathbf{A}^\top\mathbf{A}$ 特征值的平方根，而后者完全由 $\mathbf{A}$ 决定。相
比之下，奇异*向量*有三类自由度：

* 对单（不重复）的 $\sigma_i>0$，唯一的选择是联合翻转符号
  $(\mathbf{u}_i,\mathbf{v}_i)\to(-\mathbf{u}_i,-\mathbf{v}_i)$。两个向量必须
  一起翻转，因为只翻一边会破坏 $\mathbf{A}\mathbf{v}_i=\sigma_i\mathbf{u}_i$。
* 对有重复的奇异值 $\sigma>0$（指标集 $\mathcal{I}$），列
  $\mathbf{V}_{\mathcal I}$ 可以被任何尺寸匹配的正交矩阵 $\mathbf{Q}$ 旋转成
  $\mathbf{V}_{\mathcal I}\mathbf{Q}$，但 $\mathbf{U}_{\mathcal I}$ 必须被
  *同一个* $\mathbf{Q}$ 旋转，以保持
  $\mathbf{U}_{\mathcal I}=\mathbf{A}\mathbf{V}_{\mathcal I}/\sigma$。
* 对 $\sigma=0$，零空间向量 $\mathbf{v}_{r+1},\ldots,\mathbf{v}_n$ 与左零空间
  向量 $\mathbf{u}_{r+1},\ldots,\mathbf{u}_m$ 可以完全独立地旋转，因为它们不
  出现在二元和 :eqref:`eq_mdl-svd-dyadic` 中。

这种自由度解释了为什么两个数值库，甚至同一库在两台不同的机器上，都可能给出符
号相反的奇异向量，也解释了为什么我们的代码单元在打印向量之前先固定一种符号
约定。

除了分解 $\mathbf{A}$ 之外，最大奇异值有直接的几何含义：它是 $\mathbf{A}$
拉伸任何单位向量的最大倍数，

$$
\sigma_1 = \max_{\|\mathbf{x}\|=1}\|\mathbf{A}\mathbf{x}\| = \|\mathbf{A}\|_2 .
$$
:eqlabel:`eq_mdl-sigma1-variational`

这立刻由 :numref:`subsec_mdl-rayleigh` 的 Rayleigh 命题得到：该命题说，在单位
向量 $\mathbf{x}$ 上，对称矩阵 $\mathbf{S}$ 的二次型
$\mathbf{x}^\top\mathbf{S}\mathbf{x}$ 在它的首特征向量处取最大值，且最大值等于
首特征值。取 $\mathbf{S}=\mathbf{A}^\top\mathbf{A}$，可见
$\|\mathbf{A}\mathbf{x}\|^2=\mathbf{x}^\top\mathbf{A}^\top\mathbf{A}\mathbf{x}$
在 $\mathbf{x}=\mathbf{v}_1$ 处取最大值 $\lambda_1=\sigma_1^2$。因此
$\sigma_1$ 正是 :numref:`sec_linear-algebra` 中的谱范数 $\|\mathbf{A}\|_2$：
对剪切矩阵，没有单位向量被拉伸超过 $\varphi=1.618$ 倍，而 $\mathbf{v}_1$ 恰好
达到这一拉伸。其余奇异值解决的是把先前的右奇异向量排除之后的同一个最大化问题，
这一做法称为*压缩*（deflation）：
$\sigma_k=\max\{\|\mathbf{A}\mathbf{x}\| : \|\mathbf{x}\|=1,\ \mathbf{x}\perp\mathbf{v}_1,\ldots,\mathbf{v}_{k-1}\}$。
事实上，练习 :exref:`ex_mdl-svd-low-rank-norms-singular-values`a 反过来利用这
一逻辑，仅凭最大拉伸构造出整个 SVD，而不必动用谱定理。

### 奇异值与特征值
:label:`subsec_mdl-svd-eigenvalues`

奇异值与特征值如何联系？把 :eqref:`eq_mdl-svd` 代入两个 Gram 矩阵，并利用
$\mathbf{U}^\top\mathbf{U}=\mathbf{I}$ 与 $\mathbf{V}^\top\mathbf{V}=\mathbf{I}$
得

$$
\mathbf{A}^\top\mathbf{A} = \mathbf{V}\,\boldsymbol{\Sigma}^\top\boldsymbol{\Sigma}\,\mathbf{V}^\top,
\qquad
\mathbf{A}\mathbf{A}^\top = \mathbf{U}\,\boldsymbol{\Sigma}\boldsymbol{\Sigma}^\top\,\mathbf{U}^\top .
$$
:eqlabel:`eq_mdl-svd-gram`

两个表达式都是对称的特征分解：右奇异向量是 $\mathbf{A}^\top\mathbf{A}$ 的特征
向量，左奇异向量是 $\mathbf{A}\mathbf{A}^\top$ 的特征向量，而平方
$\sigma_i^2$ 是两个 Gram 矩阵共有的非零特征值。当 $\mathbf{A}$ 对称半正定时，
它的 SVD 与特征分解重合，$\mathbf{U}=\mathbf{V}$。

然而对其他任何矩阵，两种分解并不相同，把奇异值当成特征值的模是一个常见错误。
考虑本章贯穿使用的矩阵
$\mathbf{A}=\left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$，其特征
值为 $2\pm i$，模均为 $\sqrt5\approx2.236$
（:numref:`sec_mdl-eigendecompositions`）。它的 Gram 矩阵
$\mathbf{A}^\top\mathbf{A}=\left(\begin{smallmatrix}2&-1\\-1&13\end{smallmatrix}\right)$
迹为 15、行列式为 25，给出 $\sigma_{1,2}^2=(15\pm5\sqrt5)/2$，从而
$\sigma_{1,2}=(5\pm\sqrt5)/2\approx3.618,\,1.382$，远非 $2.236$。不过，有一条
干净的恒等式把每个方阵的这两列数字联系起来：

$$
|\det\mathbf{A}| = \prod_i \sigma_i = \prod_i |\lambda_i| .
$$

第一个等式成立是因为正交矩阵的行列式为 $\pm1$；第二个等式是因为行列式是全部
特征值之积。对一个具有公共模 $|\lambda|$ 的共轭特征值对的 $2\times2$ 矩阵，
这迫使 $|\lambda|=\sqrt{\sigma_1\sigma_2}$；此处确实
$\sqrt{3.618\cdot1.382}=\sqrt5$。这条恒等式还重现了
:numref:`sec_mdl-linear-maps` 中行列式的体积解释：旋转保持面积，所以对角拉伸
$\boldsymbol{\Sigma}$ 贡献了全部面积变化，而我们贯穿使用的矩阵把单位正方形映
为一个面积为 $3.618\cdot1.382=5$ 的平行四边形。

**实践中计算 SVD。** 虽然我们的存在性证明从 $\mathbf{A}^\top\mathbf{A}$ 出发
构造 SVD，数值库从不真正构造这个乘积。构造 $\mathbf{A}^\top\mathbf{A}$ 会把
条件数平方（:numref:`subsec_mdl-condition-number`），在浮点运算中可能抹掉小的
奇异值。因此，库直接对 $\mathbf{A}$ 施加正交变换，把它化为双对角形式
（Golub--Kahan 双对角化），再对这个双对角矩阵做对角化
:cite:`Golub.Van-Loan.1996`。

### 四个基本子空间
:label:`subsec_mdl-svd-subspaces`

$\mathbf{A}$ 把哪些输入压缩为零？它能到达哪些输出？在
:numref:`sec_mdl-linear-maps` 中，我们把这两个集合分别命名为零空间和列空间，
并把秩定义为线性无关列的个数。由于 $\mathbf{U}$ 与 $\mathbf{V}$ 可逆，乘以它们
不改变任何维度，故
$\operatorname{rank}\mathbf{A}=\operatorname{rank}\boldsymbol{\Sigma}$，后者就
是非零对角元的个数：

$$
\operatorname{rank}\mathbf{A} = \#\{i : \sigma_i > 0\} = r .
$$
:eqlabel:`eq_mdl-rank-sigma`

换言之，秩数的是那些没有被压扁而存活下来的方向。配合一个舍入容差（见下），数
奇异值是数值上最可靠的确定秩的方法。它比高斯消元代价高，但稳定得多：一个扰动
$\mathbf{E}$（例如浮点舍入误差）使任何奇异值的移动不超过
$\|\mathbf{E}\|_2$（:numref:`subsec_mdl-eckart-young` 中的 Weyl 不等式）。因此，
大的奇异值与极小奇异值之间的明显空隙可以放心信任。

更进一步，在指标 $r$ 处把奇异向量切开，就直接从二元和
:eqref:`eq_mdl-svd-dyadic` 得到 $\mathbf{A}$ 全部四个基本子空间的标准正交基：

* $\mathbf{A}$ 的**列空间**（值域）是
  $\operatorname{span}\{\mathbf{u}_1,\ldots,\mathbf{u}_r\}$，因为每个输出
  $\mathbf{A}\mathbf{x}=\sum_{i\le r}\sigma_i(\mathbf{v}_i^\top\mathbf{x})\mathbf{u}_i$
  都是这些向量的线性组合，而每一个都可通过
  $\mathbf{u}_i=\mathbf{A}(\mathbf{v}_i/\sigma_i)$ 达到。
* $\mathbf{A}$ 的**零空间**是
  $\operatorname{span}\{\mathbf{v}_{r+1},\ldots,\mathbf{v}_n\}$，因为由同一公式，
  $\mathbf{A}\mathbf{x}=\mathbf{0}$ 当且仅当对每个 $i\le r$ 有
  $\mathbf{v}_i^\top\mathbf{x}=0$（$\mathbf{u}_i$ 线性无关而 $\sigma_i$ 为正），
  即 $\mathbf{x}$ 与 $\mathbf{v}_1,\ldots,\mathbf{v}_r$ 正交。
* **行空间**（$\mathbf{A}^\top$ 的列空间）是
  $\operatorname{span}\{\mathbf{v}_1,\ldots,\mathbf{v}_r\}$，**左零空间**
  （$\mathbf{A}^\top$ 的零空间）是
  $\operatorname{span}\{\mathbf{u}_{r+1},\ldots,\mathbf{u}_m\}$——只需把同样的
  两段论证应用于
  $\mathbf{A}^\top=\mathbf{V}\boldsymbol{\Sigma}^\top\mathbf{U}^\top$，它不过
  交换了 $\mathbf{u}_i$ 与 $\mathbf{v}_i$ 的角色。

这给出了任何线性映射的一幅异常清晰的图景。输入空间分裂为两个正交部分：
$r$ 维行空间与 $(n-r)$ 维零空间。同样，输出空间分裂为 $r$ 维列空间与
$(m-r)$ 维左零空间。在行空间上，$\mathbf{A}$ 把每个 $\mathbf{v}_i$ 映到
$\sigma_i\mathbf{u}_i$，是到列空间上的一一对应；零空间中的一切都被送到零。

用最简单的非平凡例子看这一点：考虑 :numref:`sec_mdl-linear-maps` 中的奇异矩阵
$\mathbf{B}=\left(\begin{smallmatrix}2&1\\4&2\end{smallmatrix}\right)$。它的
Gram 矩阵 $\left(\begin{smallmatrix}20&10\\10&5\end{smallmatrix}\right)$ 的特
征值为 25 和 0，故 $\sigma_1=5$、$\sigma_2=0$、$r=1$。四个子空间是由下列向量
张成的直线：

$$
\mathbf{v}_1=\tfrac{1}{\sqrt5}(2,1),\quad
\mathbf{v}_2=\tfrac{1}{\sqrt5}(-1,2),\quad
\mathbf{u}_1=\tfrac{1}{\sqrt5}(1,2),\quad
\mathbf{u}_2=\tfrac{1}{\sqrt5}(-2,1),
\qquad
\mathbf{B} = 5\,\mathbf{u}_1\mathbf{v}_1^\top .
$$

这里列空间是沿 $\mathbf{u}_1$ 的直线 $y=2x$，左零空间是沿 $\mathbf{u}_2$ 的垂
线。在输入平面中，零空间是沿 $(1,-2)$ 的直线，与张成行空间的行向量 $(2,1)$
垂直。:numref:`fig_mdl-la-svd-subspaces` 展示了这一般性的几何；正如
:numref:`subsec_mdl-pseudoinverse` 将要看到的，伪逆不过是把从行空间到列空间的
一一对应反过来运行。

![四个基本子空间。$\mathbf{A}$ 把行空间 $\operatorname{span}\{\mathbf{v}_1,\dots,\mathbf{v}_r\}$ 经 $\mathbf{v}_i\mapsto\sigma_i\mathbf{u}_i$ 一一映到列空间 $\operatorname{span}\{\mathbf{u}_1,\dots,\mathbf{u}_r\}$，并把零空间映为零。伪逆 $\mathbf{A}^{+}$（虚线）把该映射反过来运行，$\sigma_i\mathbf{u}_i\mapsto\mathbf{v}_i$，并把左零空间送到零。](../img/mdl-la-svd-subspaces.svg)
:label:`fig_mdl-la-svd-subspaces`

**数值秩。** 在浮点运算中，数学上秩亏损的矩阵不能指望其奇异值严格为零；舍入误
差通常留下量级为 $\epsilon_{\text{mach}}\sigma_1$ 的微小值。实践中因此用阈值来
判定秩。NumPy 的 `np.linalg.matrix_rank` 统计大于
$\sigma_1\max(m,n)\,\epsilon_{\text{mach}}$ 的奇异值，这个容差随最大奇异值和矩
阵尺寸自然缩放。让我们看看一个秩为 2 的 $4\times4$ 矩阵的"零"奇异值实际是
什么样子。

```{.python .input #svd-numerical-rank}
A = np.random.standard_normal((4, 2)) @ np.random.standard_normal((2, 4))   # rank <= 2
s = np.linalg.svd(A, compute_uv=False)
tol = s[0] * max(A.shape) * np.finfo(float).eps
print('singular values:', np.array2string(s, formatter={'float_kind': '{:.1e}'.format}))
print(f'tolerance {tol:.1e};  exact zeros: {(s == 0).sum()};  '
      f'numerical rank: {np.linalg.matrix_rank(A)}')
```

两个奇异值的量级为 1，而其余两个纯属舍入噪声：$10^{-15}$ 或更小，远低于容差。
舍入碰巧可能把其中一个留在精确的零，但很少两个都如此。因此数精确零会误报秩，
而阈值则恢复了真实的秩 2。

## 低秩近似

### 最佳低秩近似
:label:`subsec_mdl-eckart-young`

现在可以回到本节开头的那张猫照片了：该保留哪二十个秩一片段？二元和
:eqref:`eq_mdl-svd-dyadic` 已把 $\mathbf{A}$ 的各片段按权重从重到轻排序，自然的
候选就是保留前 $k$ 项。这给出*截断 SVD*（truncated SVD），

$$
\mathbf{A}_k = \sum_{i=1}^{k}\sigma_i\,\mathbf{u}_i\mathbf{v}_i^\top .
$$
:eqlabel:`eq_mdl-truncated-svd`

矩阵 $\mathbf{A}_k$ 的秩至多为 $k$，存储它只需要 $k$ 个奇异值、$k$ 个长度为
$m$ 的列和 $k$ 个长度为 $n$ 的列，共 $k(m+n+1)$ 个数字，而非 $mn$ 个。对我们的
$400\times500$ 照片取 $k=20$，就是 200,000 个数字中的 18,020 个。两个问题随
之而来：近似误差有多大？某个更聪明的秩 $k$ 矩阵能否做得更好？

**作为奇异值的矩阵范数。** 要度量近似误差，我们需要一个矩阵范数。
:numref:`sec_linear-algebra` 的 Frobenius 范数
$\|\mathbf{A}\|_F^2=\sum_{ij}a_{ij}^2$ 把 $\mathbf{A}$ 各列的长度的平方加起来，
而这些列正是 $\mathbf{A}^\top\mathbf{A}$ 的对角元；因此
$\|\mathbf{A}\|_F^2=\operatorname{tr}(\mathbf{A}^\top\mathbf{A})$。代入 SVD，并
利用迹的循环性质（:numref:`sec_mdl-linear-maps`）把 $\mathbf{V}$ 挪到后面，得

$$
\|\mathbf{A}\|_F^2
  = \operatorname{tr}(\mathbf{V}\boldsymbol{\Sigma}^\top\boldsymbol{\Sigma}\mathbf{V}^\top)
  = \operatorname{tr}(\boldsymbol{\Sigma}^\top\boldsymbol{\Sigma}\,\mathbf{V}^\top\mathbf{V})
  = \sum_i \sigma_i^2 .
$$
:eqlabel:`eq_mdl-frobenius-singular`

因此 Frobenius 范数是奇异值平方和的平方根，这立刻说明两侧乘以正交矩阵都不改变
它。对剪切矩阵，$1+1+0+1=3=\varphi^2+\varphi^{-2}$。与此同时，谱范数就是最大
奇异值 $\|\mathbf{A}\|_2=\sigma_1$，由 :eqref:`eq_mdl-sigma1-variational` 可知。

两个范数都用奇异值表达之后，就可以陈述线性代数中心的近似定理了。

**定理（Eckart--Young--Mirsky）。** *设 $\sigma_i=0$ 对 $i>r$。对每个
$k\ge0$，秩至多 $k$ 的矩阵所能达到的最小谱范数误差为*

$$
\min_{\operatorname{rank}\mathbf{B}\le k}\|\mathbf{A}-\mathbf{B}\|_2 = \sigma_{k+1},
$$
:eqlabel:`eq_mdl-eckart-young`

*而最小的 Frobenius 误差平方为
$\min_{\operatorname{rank}\mathbf{B}\le k}\|\mathbf{A}-\mathbf{B}\|_F^2=\sum_{i>k}\sigma_i^2$。
两个最小值都在截断 SVD $\mathbf{B}=\mathbf{A}_k$ 处取得。*

简言之，在任何一种范数下，秩 $k$ 矩阵都无法胜过截断 SVD：最佳秩 $k$ 近似在谱
范数下差出它丢掉的第一个奇异值，在 Frobenius 范数下差出所有被丢掉的奇异值的
总能量。Eckart 与 Young 证明了 Frobenius 情形
:cite:`Eckart.Young.1936`，Mirsky 后来把它推广到所有在两侧正交乘法下不变的范
数 :cite:`Mirsky.1960`。我们先证明谱范数界；Frobenius 界随后可以从一个额外的
要素——Weyl 不等式——干净地推出，它恰好从同一论证中直接掉出来。

在写出一般证明之前，先想象 $n=3$、$k=1$ 的情形。任何秩一矩阵 $\mathbf{B}$
把一整个平面上的输入压为零，而 $\mathbf{A}$ 的前两个右奇异向量张成另一个平
面。在 $\mathbb{R}^3$ 中，两个过原点的平面必至少相交于一条直线。沿这条直线，
$\mathbf{B}$ 输出零，而 $\mathbf{A}$ 把每个向量至少拉伸 $\sigma_2$ 倍，故
$\mathbf{A}-\mathbf{B}$ 必把某个单位向量至少拉伸 $\sigma_2$ 倍
（:numref:`fig_mdl-la-svd-dimension-count`）。下面的证明只是把这个维数计数带进
$n$ 维。

![Eckart--Young 在 $n=3$、$k=1$ 时的维数计数：$\ker\mathbf{B}$ 所在平面与前两个右奇异向量张成的平面必交于一条直线。在这条直线上 $\mathbf{B}$ 为零，而 $\mathbf{A}$ 仍至少拉伸 $\sigma_2$ 倍。](../img/mdl-la-svd-dimension-count.svg)
:label:`fig_mdl-la-svd-dimension-count`

**证明（谱范数）。** *首先，截断达到 $\sigma_{k+1}$。*残差
$\mathbf{A}-\mathbf{A}_k=\sum_{i>k}\sigma_i\mathbf{u}_i\mathbf{v}_i^\top$ 已是
紧 SVD 形式，最大奇异值为 $\sigma_{k+1}$，故由
:eqref:`eq_mdl-sigma1-variational` 得
$\|\mathbf{A}-\mathbf{A}_k\|_2=\sigma_{k+1}$。同样，
:eqref:`eq_mdl-frobenius-singular` 给出
$\|\mathbf{A}-\mathbf{A}_k\|_F^2=\sum_{i>k}\sigma_i^2$。

*其次，秩至多 $k$ 的矩阵不可能更好。*若 $k\ge r$，误差为零，无可证明；故设
$k<r$ 且 $\operatorname{rank}\mathbf{B}\le k$。由秩--零化度定理
（:numref:`sec_mdl-linear-maps`），零空间 $\mathcal{K}=\ker\mathbf{B}$ 的维数
至少为 $n-k$。与此同时，前 $k+1$ 个右奇异向量的张成
$\mathcal{V}=\operatorname{span}\{\mathbf{v}_1,\ldots,\mathbf{v}_{k+1}\}$ 的维
数为 $k+1$。由于这两个维数之和超过 $n$，两个子空间必共有一个非零向量：

$$
\dim(\mathcal{K}\cap\mathcal{V})
  = \dim\mathcal{K}+\dim\mathcal{V}-\dim(\mathcal{K}+\mathcal{V})
  \ge (n-k) + (k+1) - n = 1 ,
$$

其中等式是两个子空间的维数公式，不等式用了
$\dim(\mathcal{K}+\mathcal{V})\le n$。（为验证维数公式：把
$\mathcal{K}\cap\mathcal{V}$ 的一组基分别扩充为 $\mathcal{K}$ 的一组基和
$\mathcal{V}$ 的一组基；合并起来的向量线性无关，张成 $\mathcal{K}+\mathcal{V}$，
且个数为 $\dim\mathcal{K}+\dim\mathcal{V}-\dim(\mathcal{K}\cap\mathcal{V})$。）
取单位向量 $\mathbf{x}\in\mathcal{K}\cap\mathcal{V}$，展开为
$\mathbf{x}=\sum_{i\le k+1}c_i\mathbf{v}_i$，$\sum_i c_i^2=1$。则
$\mathbf{B}\mathbf{x}=\mathbf{0}$，利用 $\mathbf{A}\mathbf{v}_i=\sigma_i\mathbf{u}_i$
以及 $\mathbf{u}_i$ 的标准正交性，

$$
\|\mathbf{A}\mathbf{x}\|^2 = \Bigl\|\sum_{i\le k+1}c_i\sigma_i\mathbf{u}_i\Bigr\|^2
   = \sum_{i\le k+1} c_i^2\sigma_i^2
   \ge \sigma_{k+1}^2 \sum_{i\le k+1} c_i^2
   = \sigma_{k+1}^2 .
$$

故
$\|\mathbf{A}-\mathbf{B}\|_2\ge\|(\mathbf{A}-\mathbf{B})\mathbf{x}\|=\|\mathbf{A}\mathbf{x}\|\ge\sigma_{k+1}$。
$\blacksquare$

几何值得用一句话重复：任何秩 $k$ 的竞争者 $\mathbf{B}$ 必须在前 $k+1$ 个右奇
异向量的张成内至少压扁一个方向，而 $\mathbf{A}$ 把该张成内的每个方向都至少拉
伸 $\sigma_{k+1}$ 倍。对 $k=1$ 的剪切 $\mathbf{T}$，截断
$\mathbf{T}_1=\varphi\,\mathbf{u}_1\mathbf{v}_1^\top=\tfrac{1}{\sqrt5}\left(\begin{smallmatrix}\varphi&\varphi^2\\1&\varphi\end{smallmatrix}\right)\approx\left(\begin{smallmatrix}0.724&1.171\\0.447&0.724\end{smallmatrix}\right)$
在两种范数下都差出 $1/\varphi=0.618$（残差秩一，故其谱范数与 Frobenius 范数相
等），且没有秩一矩阵能更接近。

为在 Frobenius 范数下完成定理，我们先从刚才证明的谱范数界中收获一个一般的扰
动不等式。

**引理（奇异值的 Weyl 不等式）。** *对任意两个同形状的矩阵
$\mathbf{X},\mathbf{Y}$ 以及满足 $i+j-1\le\min(m,n)$ 的指标 $i,j\ge1$，*

$$
\sigma_{i+j-1}(\mathbf{X}+\mathbf{Y})\le\sigma_i(\mathbf{X})+\sigma_j(\mathbf{Y}) .
$$
:eqlabel:`eq_mdl-weyl-singular`

**证明。** 设 $\mathbf{X}_{i-1}$ 与 $\mathbf{Y}_{j-1}$ 为截断 SVD
:eqref:`eq_mdl-truncated-svd`（约定 $\mathbf{X}_0=\mathbf{0}$）。它们的和
$\mathbf{X}_{i-1}+\mathbf{Y}_{j-1}$ 秩至多 $i+j-2$，故对 $\mathbf{X}+\mathbf{Y}$
以 $k=i+j-2$ 应用谱范数下界得
$\sigma_{i+j-1}(\mathbf{X}+\mathbf{Y})\le\|\mathbf{X}+\mathbf{Y}-\mathbf{X}_{i-1}-\mathbf{Y}_{j-1}\|_2$。
由三角不等式及 Eckart--Young 的可达性一半，右端至多为
$\|\mathbf{X}-\mathbf{X}_{i-1}\|_2+\|\mathbf{Y}-\mathbf{Y}_{j-1}\|_2=\sigma_i(\mathbf{X})+\sigma_j(\mathbf{Y})$。
$\blacksquare$

换言之，把 $\mathbf{Y}$ 加到 $\mathbf{X}$ 上，至多能把第 $(i+j-1)$ 个奇异值抬
高到 $\mathbf{X}$ 的第 $i$ 个奇异值之上再多数 $\sigma_j(\mathbf{Y})$。取
$j=1$ 并双向应用该不等式可知：以 $\mathbf{Y}$ 扰动一个矩阵，任何奇异值的移动
不超过 $\|\mathbf{Y}\|_2$ :cite:`Horn.Johnson.2012`；练习
:exref:`ex_mdl-svd-low-rank-weyl-perturbation` 给出细节。

**证明（Frobenius 范数）。** 取 $\mathbf{X}=\mathbf{A}-\mathbf{B}$、
$\mathbf{Y}=\mathbf{B}$、$j=k+1$ 应用 Weyl 引理。由于
$\operatorname{rank}\mathbf{B}\le k$，有 $\sigma_{k+1}(\mathbf{B})=0$，从而对
每个 $i\ge1$ 得 $\sigma_{k+i}(\mathbf{A})\le\sigma_i(\mathbf{A}-\mathbf{B})$。
对 $i$ 平方求和，再应用 :eqref:`eq_mdl-frobenius-singular`，

$$
\|\mathbf{A}-\mathbf{B}\|_F^2=\sum_{i\ge1}\sigma_i(\mathbf{A}-\mathbf{B})^2
  \ge\sum_{i\ge1}\sigma_{k+i}(\mathbf{A})^2=\sum_{j>k}\sigma_j(\mathbf{A})^2 ,
$$

而截断 $\mathbf{A}_k$ 达到该值。$\blacksquare$

**最小化子的唯一性。** 两种范数之间有一处微妙差别。在谱范数下，当 $k\ge1$ 且
$\sigma_{k+1}>0$ 时，最佳秩 $k$ 近似从不唯一：对
$\mathbf{A}=\operatorname{diag}(3,2,1)$ 与 $k=1$，每个
$\mathbf{B}=\operatorname{diag}(3+t,0,0)$（$|t|\le1$）都给出
$\|\mathbf{A}-\mathbf{B}\|_2=\max(|t|,2,1)=2=\sigma_2$。相比之下，在 Frobenius
范数下，只要 $\sigma_k>\sigma_{k+1}$ 或 $\sigma_{k+1}=0$（此时
$\mathbf{A}_k=\mathbf{A}$），$\mathbf{A}_k$ 就是*唯一*的最小化子
:cite:`Golub.Van-Loan.1996`。这一唯一性是接下来主成分分析在 Frobenius 范数下
表述的原因之一。

现在在我们的 $400\times500$ 猫照片上检验这一定理。Eckart--Young 把每个截断的
谱误差固定在 $\sigma_{k+1}$，但它不告诉我们真实图像的奇异值衰减得多快，也不告
诉我们一个自然的秩 $k$ 竞争者会差多少。下面的单元加载 `img/cat1.jpg`，用红绿
蓝的标准亮度权重转为灰度，并用 `np.einsum` 构造各截断（它把输入相乘并对箭头
之后省略的每个下标求和；由于 `Vt` 的第 $i$ 行是 $\mathbf{v}_i^\top$，
`'i,mi,in->mn'` 计算的正是二元和）。

```{.python .input #mdl-svd-low-rank-rotate-scale-rotate}
img = d2l.plt.imread('../img/cat1.jpg') @ np.array([0.299, 0.587, 0.114])  # 400 x 500
U, s, Vt = np.linalg.svd(img, full_matrices=False)
m, n = img.shape
fro = np.linalg.norm(img)
energy = np.cumsum(s**2) / (s**2).sum()                        # energy kept at each rank
slope = np.polyfit(np.log(np.arange(1, 101)), np.log(s[:100]), 1)[0]
print(f'{m} x {n} = {m * n} numbers;  slope of log sigma_i on log i: {slope:.2f}')
print(f'energy kept at rank 1: {energy[0]:.3f}, at rank 4: {energy[3]:.3f}')
for k in [1, 5, 20, 50]:
    A_k = np.einsum('i,mi,in->mn', s[:k], U[:, :k], Vt[:k])    # first k dyads
    print(f'k={k:2d}: ||A-A_k||_2={np.linalg.norm(img - A_k, 2):6.0f}  '
          f'sigma_{k + 1}={s[k]:6.0f}  rel. err {np.linalg.norm(img - A_k) / fro:.3f}  '
          f'stores {k * (m + n + 1) / (m * n):.1%}')
cols = np.argsort(-np.linalg.norm(img, axis=0))[:20]           # 20 largest columns
C = img[:, cols]
proj = C @ np.linalg.pinv(C) @ img
print(f'projection onto the 20 largest columns: rel. err {np.linalg.norm(img - proj) / fro:.3f}')
```

谱误差在每个秩上都等于 $\sigma_{k+1}$，正如定理保证的那样；秩 20 只存 9% 的数
字，相对误差 8%。在 :numref:`fig_mdl-la-eckart-young` 中，猫在秩 1 时是一团明
亮的模糊，秩 5 时是一只带四只爪子、可辨认的轮廓，到秩 20 已毫无疑问是一只仰
卧的猫。左图说明了为什么这么少的片段就够：在前一百个指标上，奇异值大致按幂律
衰减，$\sigma_i\propto i^{-1.1}$。

![Eckart--Young 在 $400\times500$ 照片上的表现。左：奇异值大致按幂律衰减（双对数坐标；阴影带标出秩 20 面板中保留的二十个）。右：各截断 $\mathbf{A}_k$ 及其相对 Frobenius 误差和所存数字占比 $k(m+n+1)/mn$。](../img/mdl-la-eckart-young.svg)
:label:`fig_mdl-la-eckart-young`

**能量比。** Frobenius 误差公式给出了选择 $k$ 的实用法则。秩 $k$ 截断保留的
总平方"能量" $\sum_i\sigma_i^2$ 的比例为

$$
\frac{\sum_{i\le k}\sigma_i^2}{\sum_{i}\sigma_i^2}
  = 1 - \frac{\|\mathbf{A}-\mathbf{A}_k\|_F^2}{\|\mathbf{A}\|_F^2} ,
$$
:eqlabel:`eq_mdl-energy-ratio`

即相对 Frobenius 误差是 1 减能量比之后的平方根。保留 95% 的能量对应相对误差
$\sqrt{0.05}\approx22\%$，保留 99% 则把误差降到 10%。不过读这个比例要小心。
在照片上，单是 $\sigma_1^2$ 就占能量的 89%，因为常值图像秩一（所有行相同），
而照片的平均亮度很大，所以第一个二元体主要捕获了这个均值。秩 4 已保留 95% 的
能量（相对误差 21%），而一旦减去平均像素值，达到 95% 需要秩 8 而非 4（我们在
:numref:`subsec_mdl-spectrum-control` 中验证）。务必检查 $\sigma_1$ 是否被非
零均值主导，或者先减去均值，正如主成分分析所做的那样。

为看清 Eckart--Young 相比朴素的秩 20 方案省了多少，单元的最后几行选出照片中
范数最大的 20 个实际列，并把每列投影到它们的张成上（这是 CUR 分解的思想，即
用矩阵自身的行、列子集来近似它）。其相对误差为 0.31，几乎差出截断 SVD 的
0.08 的四倍。

**截断即去噪。** 压缩并不是截断 SVD 的唯一理由；去噪是另一个。设观测到的
$m\times n$ 矩阵（$m\le n$）由低秩信号加随机噪声组成，
$\mathbf{A}=\mathbf{B}+\mathbf{N}$，其中 $\mathbf{N}$ 的元素相互独立、均值为
零、标准差为 $\sigma_{\text{noise}}$。把
:numref:`subsec_mdl-sample-covariance-mp` 的 Marchenko--Pastur 律应用于
$\mathbf{N}\mathbf{N}^\top/n$：大噪声矩阵的奇异值集中在区间
$[(\sqrt n-\sqrt m)\sigma_{\text{noise}},(\sqrt n+\sqrt m)\sigma_{\text{noise}}]$
之内。奇异值远高于上缘的信号分量会干净地从噪声体中凸显出来，较弱的则消失其中。
对噪声水平已知的方阵，Gavish 与 Donoho 证明了渐近最优的硬阈值为
$\tfrac{4}{\sqrt3}\sqrt n\,\sigma_{\text{noise}}\approx2.309\sqrt n\,\sigma_{\text{noise}}$，
略高于噪声边缘 $2\sqrt n\,\sigma_{\text{noise}}$
:cite:`Gavish.Donoho.2014`。练习
:exref:`ex_mdl-svd-low-rank-optimal-hard-threshold` 推导常数 $4/\sqrt3$。

### 主成分分析
:label:`subsec_mdl-pca`

设我们有一个数据集，其样本是 $\mathbf{X}\in\mathbb{R}^{n\times d}$ 的各行，
共 $n$ 个数据点、$d$ 个特征。数据的大多数变化常常只沿少数几个方向。两个自然
的问题随之而来：哪个单位方向捕获数据最大的方差？哪个 $k$ 维仿射子空间以最小
的平方误差近似这些点？出人意料，两个问题的答案完全相同：就是中心化数据的截断
SVD。

**中心化。** 先任取一个 $k$ 维子空间，其正交投影为 $\mathbf{P}$，问哪个偏移
$\mathbf{c}$ 使总平方重构误差
$\sum_i\|(\mathbf{I}-\mathbf{P})(\mathbf{x}_i-\mathbf{c})\|^2$ 最小。这个目标
函数是 $\mathbf{c}$ 的凸二次函数，其梯度
$-2(\mathbf{I}-\mathbf{P})\sum_i(\mathbf{x}_i-\mathbf{c})$ 在样本均值
$\mathbf{c}=\bar{\mathbf{x}}$ 处为零，与 $\mathbf{P}$ 无关。因此最佳仿射子空
间总是穿过均值，所以我们先*中心化*数据：
$\tilde{\mathbf{X}}=\mathbf{X}-\mathbf{1}\bar{\mathbf{x}}^\top$。它的经验协方
差是对称半正定矩阵 $\mathbf{C}=\tfrac1n\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}$。
（用无偏因子 $\tfrac1{n-1}$ 只是把每个特征值等比缩放，既不改变主方向，也不改
变它们解释的方差比例。）

**命题（经 Rayleigh 的 PCA）。** *在所有单位向量 $\mathbf{w}$ 上，投影方差
$\tfrac1n\|\tilde{\mathbf{X}}\mathbf{w}\|^2=\mathbf{w}^\top\mathbf{C}\mathbf{w}$
被 $\mathbf{C}$ 的首特征向量最大化，而它正是 $\tilde{\mathbf{X}}$ 的首个右奇
异向量 $\mathbf{v}_1$，最大方差为 $\sigma_1^2/n$。*

**证明。** 把中心化后的点投影到 $\mathbf{w}$ 上得到标量坐标
$\tilde{\mathbf{x}}^\top\mathbf{w}$，其经验方差为
$\tfrac1n\sum_i(\tilde{\mathbf{x}}_i^\top\mathbf{w})^2=\tfrac1n\|\tilde{\mathbf{X}}\mathbf{w}\|^2=\mathbf{w}^\top\mathbf{C}\mathbf{w}$。
由 :numref:`subsec_mdl-rayleigh` 的 Rayleigh 命题，这个二次型被 $\mathbf{C}$
的首特征向量最大化，最大值为 $\lambda_1(\mathbf{C})$。由
:eqref:`eq_mdl-svd-gram`，
$\mathbf{C}=\tfrac1n\mathbf{V}\boldsymbol{\Sigma}^\top\boldsymbol{\Sigma}\mathbf{V}^\top$，
故 $\mathbf{C}$ 的特征向量是 $\tilde{\mathbf{X}}$ 的右奇异向量 $\mathbf{v}_i$，
其特征值为 $\sigma_i^2/n$。$\blacksquare$

在与 $\mathbf{v}_1$ 正交的单位向量中，方差由 $\mathbf{v}_2$ 最大化；如此归纳
下去，得到前 $k$ 个*主方向* $\mathbf{v}_1,\ldots,\mathbf{v}_k$，其中第 $i$ 个
分量解释方差 $\sigma_i^2/n$。现在看重构误差。把每个中心化后的点投影到
$\operatorname{span}\{\mathbf{v}_1,\ldots,\mathbf{v}_k\}$ 上，对应于把
$\tilde{\mathbf{X}}$ 右乘 $\mathbf{V}_k\mathbf{V}_k^\top$。由于
$\mathbf{V}^\top\mathbf{V}_k$ 选出单位矩阵的前 $k$ 列，

$$
\tilde{\mathbf{X}}\mathbf{V}_k\mathbf{V}_k^\top
  = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top\mathbf{V}_k\mathbf{V}_k^\top
  = \mathbf{U}_k\boldsymbol{\Sigma}_k\mathbf{V}_k^\top
  = \tilde{\mathbf{X}}_k .
$$

因此向前 $k$ 个主方向投影与取中心化数据的秩 $k$ 截断 SVD 完全相同。由
Frobenius 范数下的 Eckart--Young，任何其他投影——实际上任何其他秩 $k$ 矩阵
——都不能以更小的平方误差重构中心化后的点。被丢弃的方差
$\sum_{i>k}\sigma_i^2/n$ 等于平均平方重构误差，而解释方差比就是
$\tilde{\mathbf{X}}$ 的能量比 :eqref:`eq_mdl-energy-ratio`。

:numref:`fig_mdl-la-pca` 展示了一团 300 个点的点云，它沿旋转 $\pi/5=36^\circ$
后的坐标轴的标准差为 3 和 0.8，并画出了它的两条主轴。在总体中，第一个方向占
有 $9/9.64\approx93.4\%$ 的方差，并与长轴对齐。下面的单元检验 300 个点的有限
样本恢复这些值的精度。

![中心在 $(1,0.6)$、沿旋转 $36^\circ$ 后坐标轴标准差为 3 和 0.8 的一团 300 个点的点云，及其从均值出发画出的主轴，每条长 $2\sigma_i/\sqrt{n}$。第一条轴指向方差最大的方向。](../img/mdl-la-pca.svg)
:label:`fig_mdl-la-pca`

```{.python .input #svd-pca}
theta = np.pi / 5
rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
X = np.random.standard_normal((300, 2)) * np.array([3.0, 0.8]) @ rot.T   # the cloud
Xc = X - X.mean(0)
U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
X1 = np.outer(U[:, 0] * s[0], Vt[0])                                    # rank-1 reconstruction
print('explained-variance ratio:', (s**2 / (s**2).sum()).round(3), ' (population 0.934, 0.066)')
print('angle of v_1 to the long axis:',
      np.degrees(np.arccos(abs(Vt[0] @ rot[:, 0]))).round(1), 'degrees')
print('mean squared rank-1 error:', (((Xc - X1)**2).sum() / 300).round(4),
      '  sigma_2^2 / n:', (s[1]**2 / 300).round(4))
```

在不同随机抽样中，第一主方向解释大约 91% 到 95% 的方差，且与真实长轴相差不过
几度。然而如果忘记中心化数据，一旦均值的偏移超过点云的散布，第一个奇异向量就
会摆向点云的均值；此时它描述的是点云*在哪儿*，而不是它*如何*变化。练习
:exref:`ex_mdl-svd-low-rank-centering-pca` 定量刻画这一效应。

## 用 SVD 求解线性系统

### 伪逆与最小二乘
:label:`subsec_mdl-pseudoinverse`

方程多于未知数的线性系统 $\mathbf{A}\mathbf{x}=\mathbf{b}$ 一般没有精确解，而
方程少于未知数的则有无穷多解。在这两种情形下，我们寻找
:numref:`sec_mdl-geometry-linear-algebraic-ops` 引入的最小二乘解（把目标写作
$\mathbf{b}$ 而非 $\mathbf{y}$），

$$
\min_{\mathbf{x}} \|\mathbf{A}\mathbf{x}-\mathbf{b}\|^2 ,
$$

而当多个 $\mathbf{x}$ 达到相同的最小残差时，我们选取范数最小的那一个。

先考虑最简单的欠定例子：两个未知数的一个方程 $x_1+x_2=2$。它的解构成一条直
线，且直线处处残差为零。该选直线上的哪个点？这里 $\mathbf{A}=(1\;\;1)$，它有
一个非零奇异值 $\sigma_1=\sqrt2$，右奇异向量 $\mathbf{v}_1=(1,1)/\sqrt2$，
$u_1=1$。方程把 $\mathbf{x}$ 沿 $\mathbf{v}_1$ 的坐标固定为 $\sqrt2$，而沿零
空间方向 $\mathbf{v}_2=(1,-1)/\sqrt2$ 的坐标完全不影响残差。把这个自由坐标置
零得 $(1,1)$，即从原点向直线所作垂线的垂足，范数为 $\sqrt2$；其他任何解
$(1+t,1-t)$ 的平方范数 $2+2t^2$ 都严格更大（:numref:`fig_mdl-la-min-norm`）。

![一个方程、两个未知数的最小二乘。直线上的每一点都解 $x_1+x_2=2$；伪逆返回最靠近原点的那一点，即垂线的垂足。](../img/mdl-la-min-norm.svg)
:label:`fig_mdl-la-min-norm`

一般的法则不过是把每个非零奇异值取倒数，并把正交因子转置。$\mathbf{A}$ 的
*Moore--Penrose 伪逆*（pseudoinverse）为

$$
\mathbf{A}^{+} = \mathbf{V}\boldsymbol{\Sigma}^{+}\mathbf{U}^\top,
\qquad
\boldsymbol{\Sigma}^{+}_{ii} = \begin{cases} 1/\sigma_i & \sigma_i>0,\\ 0 & \sigma_i=0,\end{cases}
$$
:eqlabel:`eq_mdl-pseudoinverse`

其中 $\boldsymbol{\Sigma}^{+}$ 的形状为 $n\times m$，即 $\boldsymbol{\Sigma}$
的转置形状。几何上，$\mathbf{A}^{+}$ 把每一个可以逆转的拉伸逆转，并把左零空
间送到零。对剪切矩阵，$\mathbf{T}^{+}=\mathbf{T}^{-1}=\left(\begin{smallmatrix}1&-1\\0&1\end{smallmatrix}\right)$；
对 $\mathbf{A}=(1\;\;1)$，
$\mathbf{A}^{+}=\mathbf{v}_1\sigma_1^{-1}u_1=(\tfrac12,\tfrac12)^\top$，故
$\mathbf{A}^{+}\cdot2=(1,1)$。

**命题（最小范数最小二乘）。** *在
$\|\mathbf{A}\mathbf{x}-\mathbf{b}\|$ 的所有最小化子中，范数唯一的那个是
$\hat{\mathbf{x}}=\mathbf{A}^{+}\mathbf{b}$。*

**证明。** 换元到奇异基：令 $\mathbf{y}=\mathbf{V}^\top\mathbf{x}$ 与
$\mathbf{c}=\mathbf{U}^\top\mathbf{b}$。由于 $\mathbf{U}$ 正交，它保持欧氏范
数，故

$$
\|\mathbf{A}\mathbf{x}-\mathbf{b}\|^2
   = \|\mathbf{U}^\top(\mathbf{A}\mathbf{x}-\mathbf{b})\|^2
   = \|\boldsymbol{\Sigma}\mathbf{y}-\mathbf{c}\|^2
   = \sum_{i\le r}(\sigma_i y_i - c_i)^2 + \sum_{i> r} c_i^2 .
$$

旋转到奇异基把系统解耦为相互独立的标量方程。第一个和通过在 $i\le r$ 时取
$y_i=c_i/\sigma_i$ 逐项最小化。第二个和是固定常数——$\mathbf{b}$ 落在列空间
之外的部分——任何 $\mathbf{x}$ 都无法削减。同时，$i>r$ 的坐标 $y_i$ 完全不
进入残差；由于 $\|\mathbf{x}\|=\|\mathbf{y}\|$，把它们置零便给出范数最小的唯
一最小化子。该选择即 $\mathbf{y}=\boldsymbol{\Sigma}^{+}\mathbf{c}$，翻译回去
就是
$\hat{\mathbf{x}}=\mathbf{V}\boldsymbol{\Sigma}^{+}\mathbf{U}^\top\mathbf{b}=\mathbf{A}^{+}\mathbf{b}$。
$\blacksquare$

在奇异基中，最小化残差与最小化范数掌管的坐标完全不相交（$i\le r$ 对
$i>r$），所以两个目标同时达成。当 $\mathbf{A}$ 是可逆方阵时，每个 $\sigma_i$
都为正，且
$\mathbf{A}^{+}=\mathbf{V}\boldsymbol{\Sigma}^{-1}\mathbf{U}^\top=\mathbf{A}^{-1}$。
然而同一公式也暴露了最小二乘的主要危险：除以一个微小的 $\sigma_i$ 会把
$\mathbf{b}$ 中沿 $\mathbf{u}_i$ 的噪声放大 $1/\sigma_i$ 倍。

两种标准补救手段驯服这些不稳定的方向。*岭回归*（ridge regression）对
$\lambda>0$ 最小化 $\|\mathbf{A}\mathbf{x}-\mathbf{b}\|^2+\lambda\|\mathbf{x}\|^2$，
给出
$\mathbf{x}_\lambda=(\mathbf{A}^\top\mathbf{A}+\lambda\mathbf{I})^{-1}\mathbf{A}^\top\mathbf{b}$。
*截断伪逆* $\mathbf{x}_k$ 则只保留 $\mathbf{A}^{+}\mathbf{b}$ 的前 $k$ 个奇异
项。代入 SVD 并注意
$\mathbf{A}^\top\mathbf{A}+\lambda\mathbf{I}=\mathbf{V}(\boldsymbol{\Sigma}^\top\boldsymbol{\Sigma}+\lambda\mathbf{I})\mathbf{V}^\top$，
两个解都呈透明的滤波形式：

$$
\mathbf{x}_\lambda = \sum_{i\le r}\frac{\sigma_i^2}{\sigma_i^2+\lambda}\,
   \frac{\mathbf{u}_i^\top\mathbf{b}}{\sigma_i}\,\mathbf{v}_i,
\qquad
\mathbf{x}_k = \sum_{i\le k}\frac{\mathbf{u}_i^\top\mathbf{b}}{\sigma_i}\,\mathbf{v}_i .
$$
:eqlabel:`eq_mdl-ridge-filter`

二者都从无正则化的伪逆项 $\mathbf{u}_i^\top\mathbf{b}/\sigma_i$ 出发。岭回归
用平滑的滤波因子 $\sigma_i^2/(\sigma_i^2+\lambda)$ 缩放第 $i$ 个分量，它在
$\sigma_i^2\gg\lambda$ 时接近 1，在 $\sigma_i^2\ll\lambda$ 时缩向 0；截断则
施加 1 或 0 的阶跃函数。当 $\lambda=1$ 时，奇异值 $3$、$1$、$0.3$ 得到的滤
波因子分别为 $0.9$、$0.5$、$0.083$。对用平方损失训练的线性模型，权重衰减
（:numref:`sec_weight_decay`）恰是岭回归，这些滤波因子准确显示了它压低了哪些
方向。

**正规方程。** 教科书里求最小二乘的经典路线是解正规方程
$\mathbf{A}^\top\mathbf{A}\mathbf{x}=\mathbf{A}^\top\mathbf{b}$。对任何
$\mathbf{A}$，其解都是最小二乘最小化子（因为
$\mathbf{A}^\top(\mathbf{A}\mathbf{x}-\mathbf{b})=\mathbf{0}$ 表示残差与列空间
正交），且当 $\mathbf{A}$ 列满秩时解唯一。然而数值上构造
$\mathbf{A}^\top\mathbf{A}$ 是个坏主意，因为它把条件数平方
（:numref:`subsec_mdl-condition-number`）。现代库因此改经 SVD 或 QR 分解来求
解最小二乘问题。

让我们在超定与欠定两个系统上检验伪逆。第一个把直线 $b\approx x_1+x_2 t$ 拟合
到 $t=1,2,3,4$ 处的四个观测 $\mathbf{b}=(6,5,7,10)$；第二个就是我们的单方程
$x_1+x_2=2$。

```{.python .input #svd-least-squares}
A = np.array([[1., 1.], [1., 2.], [1., 3.], [1., 4.]])     # 4 equations, 2 unknowns
b = np.array([6., 5., 7., 10.])
x_pinv = np.linalg.pinv(A) @ b
x_lstsq = np.linalg.lstsq(A, b, rcond=None)[0]
print('overdetermined: pinv', x_pinv.round(4), ' lstsq', x_lstsq.round(4),
      ' residual', np.linalg.norm(A @ x_pinv - b).round(4))
A1 = np.array([[1., 1.]])                                  # 1 equation: x1 + x2 = 2
x1 = np.linalg.pinv(A1) @ np.array([2.])
print('underdetermined: pinv gives', x1.round(4), ' norm', np.linalg.norm(x1).round(4))
```

伪逆与 `np.linalg.lstsq` 在拟合直线 $3.5+1.4t$ 上一致，残差
$\sqrt{4.2}\approx2.049$；对单方程，伪逆返回垂足 $(1,1)$。

### 条件数
:label:`subsec_mdl-condition-number`

实践中，线性系统的数据来自带噪声的测量或有限精度的舍入。在信任计算出的解之前，
我们需要知道数据的微小变化能多大程度改变答案。一个简单的 $2\times2$ 系统显示
这种放大可以多么剧烈。考虑 $\mathbf{K}\mathbf{x}=\mathbf{b}$，其中
$\mathbf{K}=\left(\begin{smallmatrix}1&1\\1&1.0001\end{smallmatrix}\right)$，
$\mathbf{b}=(2,2.0001)$。其精确解为 $\mathbf{x}=(1,1)$。现在把 $b_2$ 只挪动
$10^{-4}$，变为 $2.0002$：解一跃而到 $(0,2)$。数据中约十万分之三的扰动就完全
改变了答案。$\mathbf{K}$ 的奇异值约为 $2.00005$ 与 $5\times10^{-5}$，这说明了
原因。

秩为 $r$ 的矩阵 $\mathbf{A}$ 的*条件数*（condition number）是其最大与最小非零
奇异值之比，

$$
\kappa(\mathbf{A}) = \frac{\sigma_1}{\sigma_r} .
$$
:eqlabel:`eq_mdl-condition-number`

几何上，$\kappa(\mathbf{A})$ 度量 $\mathbf{A}$ 拉伸不同方向的不均匀程度：对
$\mathbf{K}$ 它约为 $4\times10^4$，而对剪切矩阵只有 $\varphi^2\approx2.618$。
当 $\mathbf{A}$ 对称正定时，其奇异值与特征值相等，故
$\kappa=\lambda_{\max}/\lambda_{\min}$，这重现了
:numref:`subsec_mdl-rayleigh` 中二次碗的条件数。下一个命题表明，
$\kappa(\mathbf{A})$ 恰是线性求解中相对误差的最坏情形放大因子。

**命题（误差放大）。** *设 $\mathbf{A}$ 为可逆方阵，
$\mathbf{A}\mathbf{x}=\mathbf{b}$，$\mathbf{b}\ne\mathbf{0}$，扰动
$\delta\mathbf{b}$ 把解变为 $\mathbf{x}+\delta\mathbf{x}$。则*

$$
\frac{\|\delta\mathbf{x}\|}{\|\mathbf{x}\|}
   \le \kappa(\mathbf{A})\,\frac{\|\delta\mathbf{b}\|}{\|\mathbf{b}\|},
$$
:eqlabel:`eq_mdl-condition-bound`

*且对每个 $\mathbf{A}$ 都存在 $\mathbf{b}$ 与 $\delta\mathbf{b}$ 使等号成立。*

**证明。** 由 $\mathbf{A}\,\delta\mathbf{x}=\delta\mathbf{b}$ 得
$\delta\mathbf{x}=\mathbf{A}^{-1}\delta\mathbf{b}$。
$\mathbf{A}^{-1}=\mathbf{V}\boldsymbol{\Sigma}^{-1}\mathbf{U}^\top$ 的最大奇异
值为 $1/\sigma_n$，故 :eqref:`eq_mdl-sigma1-variational` 给出
$\|\delta\mathbf{x}\|\le\sigma_n^{-1}\|\delta\mathbf{b}\|$。同样，
$\mathbf{b}=\mathbf{A}\mathbf{x}$ 给出
$\|\mathbf{b}\|\le\sigma_1\|\mathbf{x}\|$。合并两个不等式得

$$
\frac{\|\delta\mathbf{x}\|}{\|\mathbf{x}\|}
   \le \frac{\sigma_1}{\sigma_n}\,\frac{\|\delta\mathbf{b}\|}{\|\mathbf{b}\|}
   = \kappa(\mathbf{A})\,\frac{\|\delta\mathbf{b}\|}{\|\mathbf{b}\|} .
$$

当 $\mathbf{b}=\mathbf{u}_1$（使 $\mathbf{x}=\sigma_1^{-1}\mathbf{v}_1$ 成为单
位右端项下尽可能短的解）且 $\delta\mathbf{b}=\varepsilon\mathbf{u}_n$（使
$\delta\mathbf{x}=\varepsilon\sigma_n^{-1}\mathbf{v}_n$ 成为大小为
$\varepsilon$ 的扰动下尽可能大的变化）时，两个界的等号同时成立。$\blacksquare$

因此数据中的相对误差至多被放大 $\kappa$ 倍。取 $\kappa=10^4$，$\mathbf{b}$ 中
$10^{-8}$ 的相对误差可能长成 $\mathbf{x}$ 中的 $10^{-4}$，损失四位精度。在我们
的 $2\times2$ 例子里，$\mathbf{b}$ 的相对变化是
$10^{-4}/\|\mathbf{b}\|\approx3.5\times10^{-5}$，故界允许 $\mathbf{x}$ 相对变
化 $1.41$，而实际发生的变化是 $1.0$。扰动 $(0,10^{-4})$ 把其长度的
$1/\sqrt2$ 放在放大最猛的方向 $\mathbf{u}_2\approx(1,-1)/\sqrt2$ 上，而
$\mathbf{b}$ 几乎正对着 $\mathbf{u}_1$。

在理想的极端，正交矩阵的所有奇异值都等于 1，故 $\kappa=1$：旋转与反射从不放
大误差。这正是用正交因子 $\mathbf{U}$ 与 $\mathbf{V}$ 计算在数值上安全的原因，
也是正交初始化的权重矩阵保持每个输入向量范数的原因。在相反的极端，构造 Gram
矩阵会把条件数平方，

$$
\kappa(\mathbf{A}^\top\mathbf{A})=\kappa(\mathbf{A})^2 ,
$$

因为 :eqref:`eq_mdl-svd-gram` 正是 $\mathbf{A}^\top\mathbf{A}$ 的 SVD，奇异值
为 $\sigma_i^2$（对任意秩的任意矩阵 $\mathbf{A}$）。对剪切矩阵，$\kappa$ 从
$\varphi^2\approx2.62$ 跳到 $\varphi^4\approx6.85$。下面的单元验证我们的
$2\times2$ 例子，并对上面的直线拟合矩阵比较 $\kappa(\mathbf{A})$ 与
$\kappa(\mathbf{A}^\top\mathbf{A})$。

```{.python .input #mdl-svd-low-rank-the-condition-number}
K = np.array([[1., 1.], [1., 1.0001]])
b = np.array([2., 2.0001])
x = np.linalg.solve(K, b)
x2 = np.linalg.solve(K, b + np.array([0., 1e-4]))
print('x =', x.round(4), '  after changing b_2 by 1e-4:', x2.round(4) + 0.)
kappa = np.linalg.cond(K)
print(f'kappa(K) = {kappa:.0f};  bound {kappa * 1e-4 / np.linalg.norm(b):.2f};  '
      f'realized {np.linalg.norm(x2 - x) / np.linalg.norm(x):.2f}')
A = np.array([[1., 1.], [1., 2.], [1., 3.], [1., 4.]])
print(f'kappa(A) = {np.linalg.cond(A):.3f};  kappa(A^T A) = {np.linalg.cond(A.T @ A):.2f};  '
      f'kappa(A)^2 = {np.linalg.cond(A)**2:.2f}')
```

输出证实了我们的手算：解从 $(1,1)$ 跳到 $(0,2)$，
$\kappa(\mathbf{K})\approx40{,}002$。即使是温和的 $4\times2$ 直线拟合矩阵，
也有 $\kappa=7.47$，构造正规方程会把条件数抬到 $\kappa^2=55.8$。

**病态性与碗的形状。** 大的条件数也会在优化中以拉长的等高线集的形式直接出现。
对列满秩的最小二乘目标 $\tfrac12\|\mathbf{A}\mathbf{x}-\mathbf{b}\|^2$，Hessian
为 $\mathbf{H}=\mathbf{A}^\top\mathbf{A}$，其等高线集是半轴沿 $\mathbf{v}_i$
方向、长度与 $1/\sigma_i$ 成正比的椭球。等高线的轴比因此是
$\kappa(\mathbf{A})$，而 Hessian 本身的条件数是 $\kappa(\mathbf{A})^2$。在这样
一条狭谷上，梯度下降在陡壁之间来回之字形折返，沿谷底的进展缓慢
（:numref:`fig_mdl-la-condition`），收敛速度由 $\kappa(\mathbf{H})$ 决定，我们
将在 :numref:`sec_mdl-gradient-based-optimization` 中推导。

![梯度下降在病态良好的二次碗（$\kappa(\mathbf{H})=1.3$，等高线近圆，路径几乎笔直）与病态严重的二次碗（$\kappa(\mathbf{H})=18$，跨过狭谷的之字形轨迹）上的对比。面板标题给出 Hessian 的条件数 $\kappa(\mathbf{H})$；等高线按其平方根拉长，第二面板中约为 $4.2$ 倍。](../img/mdl-la-condition.svg)
:label:`fig_mdl-la-condition`

## 深度学习中的 SVD
:label:`sec_mdl-svd-modern-dl`

现代大模型训练中反复出现的三个问题都可以直接归结为权重矩阵的奇异值：微调适配
器需要多少参数，如何构造对权重空间每个方向一视同仁的更新，以及单个层能把输入
拉伸多少。

### 低秩更新
:label:`subsec_mdl-low-rank-updates`

微调时更新大型预训练模型的每个参数在内存和计算上都很昂贵。LoRA
:cite:`Hu.Shen.Wallis.ea.2021` 的做法是冻结每个预训练权重矩阵
$\mathbf{W}\in\mathbb{R}^{m\times n}$，只学习秩 $k$ 的修正
$\Delta\mathbf{W}=\mathbf{B}\mathbf{A}$，其中 $\mathbf{B}\in\mathbb{R}^{m\times k}$
与 $\mathbf{A}\in\mathbb{R}^{k\times n}$（这里的 $\mathbf{A}$ 沿用论文中
$k\times n$ 下投影的记号，不是前几小节的一般矩阵）。适配器用 $k(m+n)$ 个可训
练参数代替 $mn$ 个。对 $k=8$ 的 $4096\times4096$ 层，参数量从
$16{,}777{,}216$ 降到 $8\cdot8192=65{,}536$，仅 0.39%。如
:numref:`fig_mdl-la-lora` 所示，冻结的权重与低秩旁路并行作用于同一输入，并把
各自的输出相加。

![单层的 LoRA 架构。预训练的 $\mathbf{W}$（$m=n=4096$ 时共 $mn = 16.8$M 个参数）保持冻结；一条并行的旁路先用 $\mathbf{A}$ 把输入压缩到 $k=8$ 维，再用 $\mathbf{B}$ 扩展回去，因此只训练 $k(m+n) \approx 65.5$K 个参数（约 $0.39\%$）。两条分支相加：$\mathbf{h} = \mathbf{W}\mathbf{x} + \mathbf{B}\mathbf{A}\mathbf{x}$。训练后 $\mathbf{B}\mathbf{A}$ 可并入 $\mathbf{W}$，部署零额外开销。](../img/mdl-la-lora.svg)
:label:`fig_mdl-la-lora`

Eckart--Young 在这里说了什么，又*没*说什么？若完全微调会产出一个奇异值为
$\sigma_1\ge\sigma_2\ge\cdots$ 的更新，那么 Eckart--Young 保证没有秩 $k$ 适配
器能在谱范数下比 $\sigma_{k+1}$（或在 Frobenius 范数下比
$(\sum_{i>k}\sigma_i^2)^{1/2}$）更接近那个特定的更新。它*并不*规定梯度下降实
际学到哪个适配器。只要*某个*低秩更新能达到低损失，LoRA 就会成功——即便它不是
对完全微调更新最接近的秩 $k$ 近似。这样的低秩解在许多下游任务上确实存在，是
LoRA 背后的经验发现。练习
:exref:`ex_mdl-svd-low-rank-weyl-perturbation` 给出秩 $k$ 适配器能扰动
$\mathbf{W}$ 奇异值多远的界。

### 正交化更新
:label:`subsec_mdl-orthogonalized-updates`

Muon 优化器 :cite:`Jordan.Jin.Boza.ea.2024` 更新权重矩阵时不沿其原始动量矩阵
$\mathbf{M}$，而是沿 $\mathbf{M}$ 的*极因子*（polar factor）——保持 $\mathbf{M}$
的奇异向量、把每个非零奇异值置为 1 的矩阵。:numref:`sec_muon` 给出并展开完整
的优化器；这里我们补充它所依赖的两个线性代数工具：极因子是什么，以及如何只用
矩阵乘法计算它。

**极分解。** 对方阵 $\mathbf{A}$，把 $\mathbf{V}^\top\mathbf{V}=\mathbf{I}$ 代
入 SVD，可把它拆成一个正交因子乘一个对称拉伸：

$$
\mathbf{A}
  = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top
  = (\mathbf{U}\mathbf{V}^\top)\,(\mathbf{V}\boldsymbol{\Sigma}\mathbf{V}^\top)
  = \mathbf{Q}\,\mathbf{P}.
$$
:eqlabel:`eq_mdl-polar`

这里 $\mathbf{Q}=\mathbf{U}\mathbf{V}^\top$ 正交（作为正交矩阵之积），
$\mathbf{P}=\mathbf{V}\boldsymbol{\Sigma}\mathbf{V}^\top$ 对称半正定，特征值为
$\sigma_i$。每个方阵因此分解为一次对称拉伸加一个正交映射——这正是把复数写成极
形式 $z=e^{i\theta}|z|$ 的矩阵版本。注意 $\mathbf{Q}$ 未必是纯旋转：当
$\mathbf{A}$ 可逆时，$\det\mathbf{Q}=\operatorname{sign}\det\mathbf{A}$，故
$\det\mathbf{A}<0$ 时 $\mathbf{Q}$ 含有反射。对剪切 $\mathbf{T}$，
:eqref:`eq_mdl-shear-svd` 给出
$\mathbf{Q}=\mathbf{R}_{31.7^\circ}\mathbf{R}_{58.3^\circ}^\top=\mathbf{R}_{-26.6^\circ}=\tfrac{1}{\sqrt5}\left(\begin{smallmatrix}2&1\\-1&2\end{smallmatrix}\right)$
（因为 $\tan26.6^\circ=\tfrac12$）与
$\mathbf{P}=\tfrac{1}{\sqrt5}\left(\begin{smallmatrix}2&1\\1&3\end{smallmatrix}\right)$。
验算乘积确认
$\mathbf{Q}\mathbf{P}=\tfrac15\left(\begin{smallmatrix}5&5\\0&5\end{smallmatrix}\right)=\mathbf{T}$，
且 $\mathbf{P}^2=\left(\begin{smallmatrix}1&1\\1&2\end{smallmatrix}\right)=\mathbf{T}^\top\mathbf{T}$。

对具有瘦 SVD $\mathbf{M}=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ 的矩形
矩阵 $\mathbf{M}$，极因子仍是 $\mathbf{U}\mathbf{V}^\top$：它与 $\mathbf{M}$ 共
享奇异向量，所有奇异值都为 1，故其列（当 $m\ge n$ 时）或行（当 $m\le n$ 时）
标准正交。当 $\mathbf{M}$ 秩亏损（$r<\min(m,n)$）时，极因子不唯一，自然的规范
选择是紧 SVD 的 $\mathbf{U}_r\mathbf{V}_r^\top$。练习
:exref:`ex_mdl-svd-low-rank-polar-procrustes` 证明：对方阵，
$\mathbf{U}\mathbf{V}^\top$ 还是 Frobenius 范数下最靠近 $\mathbf{A}$ 的正交矩
阵。

**矩阵的奇多项式。** 在每个训练步对每个权重矩阵做完整的 SVD 会慢得不可行。幸
运的是，可以只用矩阵乘法就改变奇异值而不触碰奇异向量。

**命题（奇多项式作用于奇异值）。** *设 $\mathbf{X}=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$
为瘦 SVD，$p(\sigma)=\sum_j c_j\sigma^{2j+1}$ 为奇多项式。则*

$$
p(\mathbf{X}) := \sum_j c_j\,\mathbf{X}(\mathbf{X}^\top\mathbf{X})^j
  = \mathbf{U}\,p(\boldsymbol{\Sigma})\,\mathbf{V}^\top .
$$
:eqlabel:`eq_mdl-odd-polynomial`

**证明。** 由于 $\mathbf{X}^\top\mathbf{X}=\mathbf{V}\boldsymbol{\Sigma}^2\mathbf{V}^\top$，
取幂得 $(\mathbf{X}^\top\mathbf{X})^j=\mathbf{V}\boldsymbol{\Sigma}^{2j}\mathbf{V}^\top$，
再左乘 $\mathbf{X}=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ 得
$\mathbf{X}(\mathbf{X}^\top\mathbf{X})^j=\mathbf{U}\boldsymbol{\Sigma}^{2j+1}\mathbf{V}^\top$。
对 $j$ 求和即完成证明。$\blacksquare$

因此任何奇的矩阵多项式都保持 $\mathbf{U}$ 与 $\mathbf{V}$ 不变，只把标量函数
$p$ 独立地施加到每个奇异值上。要到达极因子 $\mathbf{U}\mathbf{V}^\top$，只需
一个奇多项式 $p$，其反复作用把每个正奇异值驱向 1。

**Newton--Schulz。** 经典的 *Newton--Schulz 迭代*
$\mathbf{X}\leftarrow\tfrac12(3\mathbf{X}-\mathbf{X}\mathbf{X}^\top\mathbf{X})$
把三次多项式 $p(\sigma)=\tfrac12(3\sigma-\sigma^3)$ 施加到每个奇异值上。它的
不动点是 $0$ 与 $\pm1$。在 $(0,1]$ 上，$p$ 把每个值向上推而从不越过 1，因为
$p(\sigma)-\sigma=\tfrac12\sigma(1-\sigma^2)\ge0$，且 $p$ 达到最大值
$p(1)=1$。事实上，$p$ 把整个区间 $(0,\sqrt3)$ 映入 $(0,1]$，所以这个 1 的
*即时盆地*内的任何初值都收敛到 1，而更大的初值可能行为混乱（练习
:exref:`ex_mdl-svd-low-rank-newton-schulz-basin`）。把初始矩阵缩放为
$\mathbf{X}_0=\mathbf{M}/\|\mathbf{M}\|_F$ 保证每个奇异值从 $(0,1]$ 内出发，因
为 $\|\mathbf{M}\|_F\ge\sigma_1(\mathbf{M})$。任何零奇异值保持为零（因为
$p(0)=0$），故秩亏损的 $\mathbf{M}$ 干净地收敛到
$\mathbf{U}_r\mathbf{V}_r^\top$。

这需要多少次迭代？在 0 附近，$p(\sigma)\approx\tfrac32\sigma$，所以小的奇异值
$s$ 每步增长 $3/2$ 倍，约需 $\log_{3/2}(1/s)$ 步到达量级一。在 1 附近，展开得
$p(1-e)=1-\tfrac32e^2+\tfrac12e^3$：误差大约每步平方一次，从量级一缩到
$10^{-6}$ 再需约四步。把两个阶段拼起来，预计约 $\log_{3/2}(1/s_{\min})+4$ 步，
由最小的归一化奇异值
$s_{\min}=\sigma_{\min}(\mathbf{M})/\|\mathbf{M}\|_F$ 决定。让我们在替身动量矩
阵——一个随机 $6\times4$ 矩阵——上检验这个粗略估计。

```{.python .input #mdl-svd-low-rank-the-svd-in-modern-deep-learning-1}
M = np.random.standard_normal((6, 4))                # a stand-in momentum matrix
X = M / np.linalg.norm(M)                            # Frobenius normalization: sigma in (0, 1]
s_min = np.linalg.svd(X, compute_uv=False)[-1]
for k in range(1, 41):
    X = 1.5 * X - 0.5 * X @ X.T @ X                  # p(sigma) = (3 sigma - sigma^3) / 2
    if np.abs(np.linalg.svd(X, compute_uv=False) - 1).max() < 1e-6:
        break
U, s, Vt = np.linalg.svd(M, full_matrices=False)
print(f'smallest scaled sigma {s_min:.3f};  predicted steps '
      f'{np.log(1 / s_min) / np.log(1.5) + 4:.1f}')
print(f'steps until max|sigma_i - 1| < 1e-6: {k};  distance to U V^T: '
      f'{np.linalg.norm(X - U @ Vt):.1e}')
```

实际步数与预测相差不到一次迭代，且迭代终值落在完整 SVD 极因子的 $10^{-5}$ 以
内。由于 $s_{\min}$ 随随机抽样而变，步数也随之变化；接近秩亏损的
$\mathbf{M}$ 需要更久。实践中，Muon 把三次多项式换成调好的五次多项式，以牺牲
到 1 的精确收敛换取速度（:numref:`subsec_muon-newton-schulz`）。

### 度量与控制谱
:label:`subsec_mdl-spectrum-control`

我们的第三个问题问线性层能把输入拉伸多少，而最大奇异值直接回答了它。更广地
说，完整的奇异谱告诉我们一个矩阵是否真的接近低秩。现代训练配方因此对奇异值
进行界住、检查与近似，而不必为完整 SVD 付费。

**谱归一化。** 由 :eqref:`eq_mdl-sigma1-variational`，线性层
$\mathbf{x}\mapsto\mathbf{W}\mathbf{x}$ 满足
$\|\mathbf{W}\mathbf{x}-\mathbf{W}\mathbf{x}'\|\le\sigma_1\|\mathbf{x}-\mathbf{x}'\|$，
且当 $\mathbf{x}-\mathbf{x}'$ 与 $\mathbf{v}_1$ 对齐时取等号。界住一个映射能放
大输入差异的最小常数是其 *Lipschitz 常数*，故这里 Lipschitz 常数就是
$\sigma_1=\|\mathbf{W}\|_2$。把 $\mathbf{W}$ 除以 $\sigma_1$ 把该层的拉伸封顶
在 1，这一技巧稳定了 GAN 判别器的训练
:cite:`Miyato.Kataoka.Koyama.ea.2018`。$\sigma_1$ 不通过完整 SVD 而是用
$\mathbf{W}^\top\mathbf{W}$ 上的幂迭代估计（:numref:`subsec_mdl-power-iteration`）。
实践中，交替执行 $\mathbf{u}\leftarrow\mathbf{W}\mathbf{v}$ 与
$\mathbf{v}\leftarrow\mathbf{W}^\top\mathbf{u}$，每半步归一化；两者合计执行一
次 $\mathbf{W}^\top\mathbf{W}$ 乘法，$\|\mathbf{W}\mathbf{v}\|$ 即 $\sigma_1$
的估计。每一轮把 $\mathbf{v}$ 拉近 $\mathbf{v}_1$，误差大约按
$(\sigma_2/\sigma_1)^2$ 缩小。:citet:`Miyato.Kataoka.Koyama.ea.2018` 经验上
发现，从上一步的向量热启动后，每训练步一轮就足够了。（对卷积层，把核重排为
2D 矩阵给出卷积谱范数的一个近似，但不是其精确值。）

**度量谱。** 我们之前 0.39% 的 LoRA 数字假设秩 8 就够。一个矩阵是否真的接近
低秩完全取决于其奇异值衰减多快，所以应当先度量再截断。下面的单元比较两个
$400\times500$ 矩阵：毫无结构的随机高斯矩阵，以及减去平均像素值后的猫照片。

```{.python .input #svd-weight-spectrum}
G = np.random.standard_normal(img.shape)                       # no structure
for name, W in [('Gaussian', G), ('photograph', img - img.mean())]:
    s = np.linalg.svd(W, compute_uv=False)
    r95 = int(np.searchsorted(np.cumsum(s**2) / (s**2).sum(), 0.95)) + 1
    print(f'{name:10s}: sigma from {s[0]:.3g} to {s[-1]:.2g};  95% energy at rank {r95:3d};  '
          f'adapter {r95 * (m + n) / (m * n):.1%} of W')
```

对比鲜明。高斯矩阵的奇异值散布在来自 :numref:`subsec_mdl-eckart-young` 的
Marchenko--Pastur 区间 $[\sqrt n-\sqrt m,\sqrt n+\sqrt m]\approx[2.4,42.4]$
上，没有衰减：捕获其 95% 的能量需要 400 个秩中约 270 个，因此低秩适配器实际
上会用*更多*的参数。相比之下，中心化的照片在秩 8 就达到 95% 的能量，对应参数
量不到 4% 的适配器。两个矩阵都不是训练过的神经网络权重，所以这对例子只展示两
个极端；对 LoRA 而言，重要的是任务特定的更新矩阵，它的谱必须实测而非假设。

**随机化 SVD。** 当矩阵大到无法直接分解时，*随机化 SVD*
:cite:`Halko.Martinsson.Tropp.2011` 只用少量 $\mathbf{A}$ 的矩阵--向量乘积就
能算出精确的秩 $k$ 近似。它的核心材料是*值域探子*（range finder）：把 $\mathbf{A}$
乘以列数略多于 $k$ 的随机高斯矩阵 $\boldsymbol{\Omega}$，把
$\mathbf{A}\boldsymbol{\Omega}$ 的列标准正交化为 $\mathbf{Q}$，再对小得多的矩
阵 $\mathbf{Q}^\top\mathbf{A}$ 做 SVD。只要奇异值衰减，顶部的奇异方向就会主导
$\mathbf{A}$ 各列的每个随机线性组合，所以 $\mathbf{Q}$ 以高概率捕获它们。练习
:exref:`ex_mdl-svd-low-rank-randomized-range-finder` 实现该算法并为衰减缓慢的
谱配上幂迭代精化，:numref:`sec_mdl-linear-algebra-further-reading` 则把它放进
随机化草拟（sketching）的更宏背景中。

最后，记住 SVD 的三个局限。第一，完整的 SVD 代价是
$O(mn\min(m,n))$ 次运算（对单个 $4096\times4096$ 权重矩阵约为
$4096^3\approx7\times10^{10}$），这正是 Newton--Schulz 与随机化值域探子等实用
算法只依赖矩阵乘积的原因。第二，低秩是数据的性质，从来不是免费的保证，正如高
斯矩阵刚才演示的。第三，SVD 只捕获*线性*结构：平面上落在一个圆上的点构成秩 2
的数据矩阵，尽管圆本身天然是一维的。理解弯曲的函数和非线性结构需要导数，那就
是下一章要转向的地方。

## 小结

每个实矩阵 $\mathbf{A}$，无论形状如何，都容许一组标准正交输入基
$\{\mathbf{v}_i\}$ 与一组标准正交输出基 $\{\mathbf{u}_i\}$，在二者之间它的作
用只是非负拉伸的简单列表：$\mathbf{A}\mathbf{v}_i=\sigma_i\mathbf{u}_i$，其中
$\sigma_1\ge\sigma_2\ge\cdots\ge0$。该分解由对 Gram 矩阵
$\mathbf{A}^\top\mathbf{A}$ 应用谱定理得到，
$\sigma_i=\sqrt{\lambda_i(\mathbf{A}^\top\mathbf{A})}$。

从这唯一一列排好序的奇异值出发，五个核心量一次到位：秩（正 $\sigma_i$ 的个
数）、谱范数与 Frobenius 范数（$\|\mathbf{A}\|_2=\sigma_1$ 与
$\|\mathbf{A}\|_F^2=\sum_i\sigma_i^2$）、截断 SVD $\mathbf{A}_k$ 给出的最优秩
$k$ 近似（Eckart--Young，在中心化数据上即为主成分分析）、返回最小范数最小二乘
解的 Moore--Penrose 伪逆 $\mathbf{A}^{+}$，以及界住相对误差放大的条件数
$\kappa=\sigma_1/\sigma_r$。在深度学习中，同一奇异谱为低秩微调适配器定尺寸，
定义 Muon 所用的极因子，并给出谱归一化所控制的 Lipschitz 常数。

## 练习

1. **范数与最大拉伸。** 正文由谱定理得到 :eqref:`eq_mdl-sigma1-variational`。
   最大拉伸也能独立地把 SVD 建起来。
    1. 令 $\sigma_1=\max_{\|\mathbf{x}\|=1}\|\mathbf{A}\mathbf{x}\|$，设
       $\sigma_1>0$，不用谱定理构造一个 SVD。(i) 证明最大值在某个单位向量
       $\mathbf{v}_1$ 处取得，并令 $\mathbf{u}_1=\mathbf{A}\mathbf{v}_1/\sigma_1$。
       (ii) 对满足 $\mathbf{w}\perp\mathbf{v}_1$ 的单位向量 $\mathbf{w}$，函数
       $t\mapsto\|\mathbf{A}(\mathbf{v}_1+t\mathbf{w})\|^2/(1+t^2)$ 在 $t=0$ 处
       取最大，故其在该处的导数为零。推出 $\mathbf{u}_1^\top\mathbf{A}\mathbf{w}=0$：
       $\mathbf{A}$ 把 $\mathbf{v}_1^\perp$ 映入 $\mathbf{u}_1^\perp$。(iii) 对
       $\mathbf{A}$ 限制在 $\mathbf{v}_1^\perp$ 上递归。单位球面的紧性在哪里
       用到了？
    1. 证明 $\|\mathbf{A}\|_2 \le \|\mathbf{A}\|_F \le \sqrt{r}\,\|\mathbf{A}\|_2$，
       其中 $r = \operatorname{rank}\mathbf{A}$。哪些矩阵在两侧分别取等号？
    1. 比值 $\|\mathbf{A}\|_F^2/\|\mathbf{A}\|_2^2$ 称为 $\mathbf{A}$ 的*稳定
       秩*（stable rank）；由 (b) 它介于 1 与 $\operatorname{rank}\mathbf{A}$
       之间。对衰减谱 $\sigma_i=e^{-i/12}$（$i=0,\ldots,255$，一个几何级数）以
       封闭形式计算它，并证明需要秩 18 才能保有该谱 95% 的能量。然后由
       $\|\mathbf{G}\|_F^2\approx mn$ 与 $\sigma_1\approx\sqrt m+\sqrt n$ 估计
       :numref:`subsec_mdl-spectrum-control` 中 $400\times500$ 高斯矩阵的稳定
       秩，并与保有 95% 能量的约 270 的秩比较。为什么稳定秩可以远低于秩？
   :exlabel:`ex_mdl-svd-low-rank-norms-singular-values`

1. **Weyl 扰动界。** 一个更新 $\boldsymbol{\Delta}$——例如秩 $k$ 的 LoRA 更新
   $\mathbf{B}\mathbf{A}$（论文的记号）——会改变权重矩阵 $\mathbf{W}$ 的奇异
   值。在 :numref:`subsec_mdl-eckart-young` 中证明的 Weyl 不等式
   :eqref:`eq_mdl-weyl-singular` 限住了它们移动多远。
    1. 在 :eqref:`eq_mdl-weyl-singular` 中取 $j = 1$ 并双向应用该不等式，导出
       对每个 $i$ 有
       $|\sigma_i(\mathbf{W}+\boldsymbol{\Delta})-\sigma_i(\mathbf{W})|\le\sigma_1(\boldsymbol{\Delta})$。
    1. 取 $\mathbf{W} = \operatorname{diag}(1, 2)$ 与
       $\boldsymbol{\Delta} = 0.1\,\mathbf{1}\mathbf{1}^\top$。计算
       $\mathbf{W}+\boldsymbol{\Delta}$ 的奇异值，并把每个变化与
       $\sigma_1(\boldsymbol{\Delta})$ 比较。
    1. 现在设 $\operatorname{rank}\boldsymbol{\Delta}\le k$。
       :numref:`subsec_mdl-eckart-young` 的 Frobenius 证明把
       :eqref:`eq_mdl-weyl-singular` 以 $j = k+1$ 应用于秩至多 $k$ 的矩阵。把
       同一步应用于 $\boldsymbol{\Delta}$，得到交错不等式
       $\sigma_{i+k}(\mathbf{W})\le\sigma_i(\mathbf{W}+\boldsymbol{\Delta})$ 与
       $\sigma_{i+k}(\mathbf{W}+\boldsymbol{\Delta})\le\sigma_i(\mathbf{W})$。
       用它们证明：$\mathbf{W}+\boldsymbol{\Delta}$ 与 $\mathbf{W}$ 的秩至多差
       $k$，且无论 $\sigma_1(\boldsymbol{\Delta})$ 多大，
       $\mathbf{W}+\boldsymbol{\Delta}$ 中超过 $\sigma_1(\mathbf{W})$ 的奇异值
       至多 $k$ 个。为什么 (a) 的界给不出这些结论？
   :exlabel:`ex_mdl-svd-low-rank-weyl-perturbation`

1. [code] **PCA 中的中心化与 Fashion-MNIST。** 设 $\mathbf{X}\in\mathbb{R}^{n\times d}$
   的行为数据点，均值行为 $\bar{\mathbf{x}}$，协方差为 $\mathbf{C}$，如
   :numref:`subsec_mdl-pca` 的主成分分析所示。
    1. 证明
       $\tfrac1n\mathbf{X}^\top\mathbf{X} = \mathbf{C}+\bar{\mathbf{x}}\bar{\mathbf{x}}^\top$。
    1. 生成一个类似 :numref:`subsec_mdl-pca` 的点云（300 个点，沿旋转 $\pi/5$
       后的轴的标准差为 3 和 0.8），并把每个点平移 $c\,(1,-1)/\sqrt2$，其中
       $c\in\{0, 1, 3, 10, 30\}$。对每个 $c$，计算*未中心化*数据的首个右奇异
       向量、它与主轴 $(\cos\frac\pi5, \sin\frac\pi5)$ 的夹角，以及比值
       $\sigma_1^2/\sum_i\sigma_i^2$。
    1. 利用 (a)，从 $\mathbf{C}$ 的特征值预测首个奇异向量从主轴转向均值时的
       偏移。
    1. 再次利用 (a) 近似大 $c$ 时 $\sigma_1^2/\sum_i\sigma_i^2$ 的比值，并求
       $c\to\infty$ 时的极限。在 $c = 10$ 时该比值接近中心化的解释方差比。这
       种一致反映的是数据还是所选的偏移？
    1. 通过 `d2l.FashionMNIST` 加载 t 恤与裤子的 Fashion-MNIST 测试图像，如
       :numref:`sec_mdl-geometry-linear-algebraic-ops`；把它们展平为长 784 的
       向量，中心化，并计算前两个右奇异向量。把两个类别画在前两个主成分的平
       面上。这两个方向占多少方差的比例？计算 $\mathbf{v}_1$ 与类均值之差
       $\bar{\mathbf{x}}_{\text{trouser}}-\bar{\mathbf{x}}_{\text{t-shirt}}$ 的
       夹角，并解释为什么两个方向接近但不相等。最后，用前 5、20 和 50 个分量
       重构一件 t 恤，并报告各自的相对误差。
   :exlabel:`ex_mdl-svd-low-rank-centering-pca`

1. [code] **无岭极限与梯度下降。** 过参数化线性模型的参数多于方程，因此最小二
   乘有无穷多个最小化子。(a) 对一切形状和秩成立；(b) 与 (c) 使用
   $\mathbf{A}\in\mathbb{R}^{m\times n}$，$m < n$。
    1. 利用滤波形式 :eqref:`eq_mdl-ridge-filter` 证明：对任意形状和秩的矩阵
       $\mathbf{A}$，当 $\lambda\to0^{+}$ 时
       $(\mathbf{A}^\top\mathbf{A}+\lambda\mathbf{I})^{-1}\mathbf{A}^\top\to\mathbf{A}^{+}$。
       为什么 $m<n$ 时 $(\mathbf{A}^\top\mathbf{A})^{-1}\mathbf{A}^\top$ 不存
       在？
    1. 对 $\tfrac12\|\mathbf{A}\mathbf{x}-\mathbf{b}\|^2$ 以步长
       $0 < \eta < 2/\sigma_1^2$ 做梯度下降，更新为
       $\mathbf{x}_{t+1} = \mathbf{x}_t-\eta\,\mathbf{A}^\top(\mathbf{A}\mathbf{x}_t-\mathbf{b})$。
       证明 $\mathbf{x}_t-\mathbf{x}_0$ 始终留在 $\mathbf{A}$ 的行空间中，且
       $\mathbf{x}_t$ 收敛到
       $\mathbf{A}^{+}\mathbf{b}+(\mathbf{I}-\mathbf{A}^{+}\mathbf{A})\mathbf{x}_0$。
       初始化 $\mathbf{x}_0 = \mathbf{0}$ 选出的是哪个解？
    1. 对 $20\times50$ 的高斯 $\mathbf{A}$ 与高斯 $\mathbf{b}$ 检验 (a) 与
       (b)：分别从 $\mathbf{x}_0 = \mathbf{0}$ 和随机 $\mathbf{x}_0$ 出发跑梯
       度下降，比较两个极限及其范数与 $\mathbf{A}^{+}\mathbf{b}$。
   :exlabel:`ex_mdl-svd-low-rank-ridgeless-gradient-descent`

1. [code] **Newton--Schulz 盆地。** :numref:`subsec_mdl-orthogonalized-updates`
   的 Newton--Schulz 迭代
   $\mathbf{X}\leftarrow\tfrac12(3\mathbf{X}-\mathbf{X}\mathbf{X}^\top\mathbf{X})$
   从 $\mathbf{X} = \mathbf{M}/\|\mathbf{M}\|_F$ 出发。
    1. 设 $\mathbf{X} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ 为瘦 SVD。
       不用 :eqref:`eq_mdl-odd-polynomial`，直接证明一步产生
       $\mathbf{U}\,p(\boldsymbol{\Sigma})\,\mathbf{V}^\top$，其中
       $p(\sigma) = \tfrac12(3\sigma-\sigma^3)$ 施加到每个对角元上。
    1. 证明 $(0,\sqrt3)$ 是 1 的即时盆地：$p$ 把它映入 $(0, 1]$，且对每个
       $\sigma_0\in(0,\sqrt3)$，迭代 $p(p(\cdots p(\sigma_0)))$ 收敛到 1。证明
       $\sqrt3$ 之外的某些初值也到达 1（试 $2.15$），另一些则不然（试 2）。把
       $p(1-e)$ 按 $e$ 的幂展开。一旦误差变小，到 1 的距离缩小多快？
    1. 对 $6\times4$ 的高斯 $\mathbf{M}$，数一数当迭代从 $\mathbf{M}/c$ 出发
       且 $c = \|\mathbf{M}\|_F$ 与 $c = \sigma_1(\mathbf{M})$ 时，达到
       $\|\mathbf{X}-\mathbf{U}\mathbf{V}^\top\|_F < 10^{-6}$ 各需多少步。把两
       个步数与 $\log_{3/2}(1/s_{\min})+4$ 比较，其中 $s_{\min}$ 是缩放后的最
       小奇异值。既然 $\sigma_1(\mathbf{M})$ 能省一步，为什么 Muon 仍除以
       $\|\mathbf{M}\|_F$？
    1. 让迭代从 $\mathbf{M}/c$ 出发，取 $c = \sigma_1(\mathbf{M})/2$ 与
       $c = \sigma_1(\mathbf{M})/2.5$。每种情形收敛到什么？用 (b) 的多项式
       $p$ 解释两种结果。
   :exlabel:`ex_mdl-svd-low-rank-newton-schulz-basin`

1. [code] **极因子与 Procrustes。** ● 极分解 :eqref:`eq_mdl-polar` 把方阵写成
   $\mathbf{A} = \mathbf{Q}\mathbf{P}$，其中 $\mathbf{Q}$ 正交、$\mathbf{P}$
   对称半正定。
    1. 证明 $\mathbf{P} = (\mathbf{A}^\top\mathbf{A})^{1/2}$ 由 $\mathbf{A}$
       确定，且当 $\mathbf{A}$ 可逆时 $\mathbf{Q}$ 也由 $\mathbf{A}$ 确定。给
       出 $\operatorname{diag}(1, 0)$ 的两个不同的极分解。
    1. 证明 $\mathbf{Q} = \mathbf{U}\mathbf{V}^\top$ 是 Frobenius 范数下最靠近
       $\mathbf{A}$ 的正交矩阵。把问题归结为在正交 $\mathbf{R}$ 上最大化
       $\operatorname{tr}(\mathbf{R}^\top\mathbf{A})$。
    1. 两个相差一个旋转的嵌入空间可以从配对点
       $\mathbf{X},\mathbf{Y}\in\mathbb{R}^{d\times N}$ 出发，通过在正交
       $\mathbf{R}$ 上最小化 $\|\mathbf{R}\mathbf{X}-\mathbf{Y}\|_F$ 来对齐。利
       用 (b) 证明最小化子是 $\mathbf{Y}\mathbf{X}^\top$ 的极因子。用
       $d = 50$、$N = 1000$、随机正交 $\mathbf{R}$（某高斯矩阵 QR 分解的
       $\mathbf{Q}$ 因子）、高斯 $\mathbf{X}$，以及
       $\mathbf{Y} = \mathbf{R}\mathbf{X}+\mathbf{E}$（其中 $\mathbf{E}$ 的元素
       为独立同分布的 $\mathcal{N}(0, s^2)$，$s\in\{0, 0.1, 1, 3\}$）来测试。
       对此估计与无约束的最小二乘估计 $\mathbf{Y}\mathbf{X}^{+}$ 比较
       $\|\hat{\mathbf{R}}-\mathbf{R}\|_F/\sqrt d$。
   :exlabel:`ex_mdl-svd-low-rank-polar-procrustes`

1. [code] **随机化值域探子。** ● :numref:`subsec_mdl-spectrum-control` 的随机化
   SVD 把 $\mathbf{A}$ 乘以高斯矩阵
   $\boldsymbol\Omega\in\mathbb{R}^{n\times(k+p)}$，把
   $\mathbf{Y} = \mathbf{A}\boldsymbol\Omega$ 标准正交化为 $\mathbf{Q}$，再把
   $\mathbf{Q}^\top\mathbf{A}$ 的 SVD 截断到秩 $k$。
    1. 实现它。把 $\mathbf{A}\in\mathbb{R}^{1000\times500}$ 构造为
       $\mathbf{U}\operatorname{diag}(\sigma_1,\ldots,\sigma_{500})\mathbf{V}^\top$，
       其中 $\mathbf{U}$ 与 $\mathbf{V}$ 为随机正交矩阵：一次用快速衰减
       $\sigma_i = e^{-i/5}$，一次用慢速衰减 $\sigma_i = 1/i$。对 $k = 20$ 与
       $p\in\{0, 5, 10\}$，把秩 $k$ 结果的谱范数误差除以
       :eqref:`eq_mdl-eckart-young` 的最小值 $\sigma_{k+1}$，并对 10 次抽取的
       $\boldsymbol\Omega$ 取平均。为什么仅靠过采样对其中一个谱够用，对另一个
       却不够？
    1. 把 $\mathbf{Y}$ 换成
       $(\mathbf{A}\mathbf{A}^\top)^q\mathbf{A}\boldsymbol\Omega$，
       $q\in\{1, 2\}$。两个谱的比值如何变化？用
       $(\mathbf{A}\mathbf{A}^\top)^q\mathbf{A}$ 的奇异值解释 $q$ 的作用。每种
       变体各需要多少次与 $\mathbf{A}$ 或 $\mathbf{A}^\top$ 的乘积？
   :exlabel:`ex_mdl-svd-low-rank-randomized-range-finder`

1. [code] **最优硬阈值。** ●● :citet:`Gavish.Donoho.2014` 的阈值
   $\tfrac{4}{\sqrt3}\sqrt n\,\sigma_{\text{noise}}$ 来自单个信号分量的行为。
   设 $\mathbf{A} = \theta\,\mathbf{u}\mathbf{v}^\top+\mathbf{N}$ 为
   $n\times n$，其中 $\mathbf{u},\mathbf{v}$ 为单位向量，$\theta > 0$，
   $\mathbf{N}$ 的元素为独立同分布的高斯 $\mathcal{N}(0, \sigma_{\text{noise}}^2)$。
   写 $x = \theta/(\sqrt n\,\sigma_{\text{noise}})$，并设
   $(\sigma_1, \hat{\mathbf{u}}, \hat{\mathbf{v}})$ 为 $\mathbf{A}$ 的顶部奇异
   三元组，这对的符号取得使 $\mathbf{u}^\top\hat{\mathbf{u}}\ge0$。当
   $n\to\infty$ 时，:citet:`Benaych-Georges.Nadakuditi.2012` 证明：当 $x\le1$
   时，$\sigma_1$ 趋于体边缘 $2\sqrt n\,\sigma_{\text{noise}}$，且奇异向量与
   $\mathbf{u}$、$\mathbf{v}$ 变为正交；而当 $x > 1$ 时

   $$\frac{\sigma_1}{\sqrt n\,\sigma_{\text{noise}}}\to x+\frac1x,\qquad
   (\mathbf{u}^\top\hat{\mathbf{u}})^2\to1-\frac1{x^2},\qquad
   (\mathbf{v}^\top\hat{\mathbf{v}})^2\to1-\frac1{x^2}.$$

   $x = 1$ 处的这一转变正是 :numref:`sec_mdl-eigendecompositions` 练习
   :exref:`ex_mdl-eigendecomposition-spiked-covariance` 中 $\beta = \sqrt c$ 处
   特征值转变的奇异值版本。

    1. 信号 $\theta\,\mathbf{u}\mathbf{v}^\top$ 的两个估计是秩一截断
       $\sigma_1\hat{\mathbf{u}}\hat{\mathbf{v}}^\top$ 与零矩阵。把二者的平方
       Frobenius 误差分别用 $\theta$、$\sigma_1$、
       $\mathbf{u}^\top\hat{\mathbf{u}}$ 与 $\mathbf{v}^\top\hat{\mathbf{v}}$
       表示。
    1. 利用上述极限证明：恰好当 $x > \sqrt3$ 时截断的渐近误差更小，且
       $x = \sqrt3$ 处的奇异值为 $\tfrac{4}{\sqrt3}\sqrt n\,\sigma_{\text{noise}}$。
       哪些信号强度会产生高于噪声边缘、却理应被丢弃的奇异值？
    1. 取 $n = 500$ 与 $\sigma_{\text{noise}} = 1/\sqrt n$，以及
       $x\in\{0.5, 1.2, 1.5, \sqrt3, 2, 3\}$、每种抽 10 次，检验 (a) 与
       (b)：比较 $\sigma_1$、平方余弦和两个误差与各自的极限。
   :exlabel:`ex_mdl-svd-low-rank-optimal-hard-threshold`

[Discussions](https://d2l.discourse.group/t/36826)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §33.5]{.kicker}

奇异值分解与低秩近似<br>**两组标准正交基 · 四个子空间 · Eckart–Young 与 PCA · 伪逆与病态性 · LoRA 与 Muon**
:::
:::

::: {.slide title="为什么单一基对深度学习不够用"}
[Motivation]{.kicker}

::: {.cols .vc}
::: {.col}
- **矩形层与数据表：** 权重矩阵 $\mathbf{W} \in \mathbb{R}^{m \times n}$ 与数据表 $\mathbf{X} \in \mathbb{R}^{n \times d}$ 不是方阵，因此特征值不适用。
- **两组标准正交基（$\mathbf{V}$ 与 $\mathbf{U}$）：** 为输入配上基 $\mathbf{V}$、为输出配上基 $\mathbf{U}$，就把*每个*矩阵都变成非负拉伸 $\mathbf{A}\mathbf{v}_i = \sigma_i\mathbf{u}_i$。
- **低秩压缩：** 保留 $400 \times 500$ 猫照片的 $k = 20$ 个秩一片段，只存 $9\%$，相对误差 $8\%$。
:::

::: {.col .fig .big}
@fig:ch33-la-svd-two-bases
:::
:::
:::

::: {.slide title="SVD：旋转、沿轴拉伸、再旋转"}
[The Factorization]{.kicker}

![](../img/mdl-la-svd-action.svg){.nostretch width=92%}

- **定理（$\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$）：** 每个实 $m \times n$ 矩阵都分解为正交的 $\mathbf{U} \in \mathbb{R}^{m \times m}$（左奇异向量 $\mathbf{u}_i$）、对角的 $\boldsymbol{\Sigma} \in \mathbb{R}^{m \times n}$（$\sigma_1 \ge \sigma_2 \ge \cdots \ge 0$）与正交的 $\mathbf{V} \in \mathbb{R}^{n \times n}$（右奇异向量 $\mathbf{v}_i$）。
- **方向性的作用（$\mathbf{A}\mathbf{v}_i = \sigma_i\mathbf{u}_i$）：** 从右往左读 $\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top\mathbf{x}$：先把输入标架 $\{\mathbf{v}_i\}$ 旋到坐标轴上（$\mathbf{V}^\top$），再把第 $i$ 条轴拉伸 $\sigma_i$ 倍（$\boldsymbol{\Sigma}$），最后旋到输出标架 $\{\mathbf{u}_i\}$ 上（$\mathbf{U}$）。
:::

::: {.slide title="SVD 的完整、瘦、紧与二元形式"}
[SVD Representations]{.kicker}

::: {.cols .vc}
::: {.col}
- **完整与瘦 SVD：** 完整 SVD 保留方形正交的 $\mathbf{U}_{m\times m}, \mathbf{V}_{n\times n}$；瘦 SVD 保留 $p = \min(m, n)$ 列（`full_matrices=False`）。
- **紧 SVD（$r = \operatorname{rank}\mathbf{A}$）：** 只保留正拉伸 $\sigma_1 \ge \cdots \ge \sigma_r > 0$。
- **二元和：** $\mathbf{A} = \sum_{i=1}^r \sigma_i\mathbf{u}_i\mathbf{v}_i^\top$ 把秩一外积按权重从重到轻排好。
:::

::: {.col .fig .big}
@fig:ch33-la-svd-four-forms
:::
:::
:::

::: {.slide title="存在性证明：对 AᵀA 用谱定理"}
[Why the SVD Always Exists]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 对半正定 Gram 矩阵 $\mathbf{A}^\top\mathbf{A}$ 对角化：** 标准正交特征向量 $\mathbf{v}_1, \ldots, \mathbf{v}_n$ 的特征值为 $\lambda_1 \ge \cdots \ge \lambda_n \ge 0$。
- **2. 推过去（$\sigma_i = \sqrt{\lambda_i}$）：** 对 $i \le r$，令 $\mathbf{u}_i = \mathbf{A}\mathbf{v}_i/\sigma_i$；对 $i > r$，$\|\mathbf{A}\mathbf{v}_i\|^2 = 0 \implies \mathbf{A}\mathbf{v}_i = \mathbf{0}$。
- **3. 自动标准正交：** $\mathbf{u}_i^\top\mathbf{u}_j = \frac{\mathbf{v}_i^\top\mathbf{A}^\top\mathbf{A}\mathbf{v}_j}{\sigma_i\sigma_j} = \delta_{ij}$。
:::

::: {.col .fig .big}
@fig:ch33-la-svd-existence-proof
:::
:::
:::

::: {.slide title="手算示例：亏损剪切矩阵 T 的 SVD"}
[By-Hand & Numerical SVD]{.kicker}

- **黄金比拉伸：** 对 $\mathbf{T} = \left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$，$\mathbf{T}^\top\mathbf{T} = \left(\begin{smallmatrix}1&1\\1&2\end{smallmatrix}\right)$ 满足 $\operatorname{tr} = 3, \det = 1$，特征值 $\lambda = (3 \pm \sqrt{5})/2 = \varphi^2, \varphi^{-2}$，其中 $\varphi = (1+\sqrt{5})/2 \approx 1.618$，给出 $\sigma_1 = \varphi \approx 1.618$ 与 $\sigma_2 = 1/\varphi \approx 0.618$。
- **输入与输出角度：** 解 $(\mathbf{T}^\top\mathbf{T} - \varphi^2\mathbf{I})\mathbf{v}_1 = \mathbf{0}$ 得 $\mathbf{v}_1 \propto (1, \varphi)$（角度 $58.3^\circ$），且 $\mathbf{u}_1 = \mathbf{T}\mathbf{v}_1/\varphi \propto (\varphi, 1)$（角度 $31.7^\circ$），故 $\mathbf{T} = \mathbf{R}_{31.7^\circ}\operatorname{diag}(\varphi, 1/\varphi)\mathbf{R}_{58.3^\circ}^\top$：
:::

::: {.slide title="手算示例：亏损剪切矩阵 T 的 SVD（续）"}
[By-Hand & Numerical SVD]{.kicker}

@svd-defective-shear
:::

::: {.slide title="在代码中由 AᵀA 构造矩形 SVD"}
[By-Hand & Numerical SVD]{.kicker}

在 $3 \times 2$ 矩阵（$\mathbf{A}^\top\mathbf{A} = \left(\begin{smallmatrix}10&6\\6&14\end{smallmatrix}\right)$，$\lambda = 12 \pm \sqrt{40}$）上执行证明的操作指南，结果在联合符号翻转 $(\mathbf{u}_i, \mathbf{v}_i) \mapsto (-\mathbf{u}_i, -\mathbf{v}_i)$ 下重现 `np.linalg.svd`：

@svd-verify

::: {.d2l-note .warn}
**为什么库使用 Golub–Kahan 双对角化：** 虽然 $\mathbf{A}^\top\mathbf{A}$ 能证明存在性，但在浮点中构造 $\mathbf{A}^\top\mathbf{A}$ 会把条件数平方为 $\kappa(\mathbf{A})^2$，抹掉小的奇异值。生产级 SVD 求解器直接对 $\mathbf{A}$ 施加正交变换。
:::
:::

::: {.slide title="最大拉伸、范数与特征值的联系"}
[Singular Values vs. Eigenvalues]{.kicker}

::: {.cols .vc}
::: {.col}
- **由奇异值得范数：** $\|\mathbf{A}\|_2 = \max_{\|\mathbf{x}\|=1}\|\mathbf{A}\mathbf{x}\| = \sigma_1$（在 $\mathbf{v}_1$ 处取得），$\|\mathbf{A}\|_F^2 = \sum_{i=1}^r \sigma_i^2$。
- **奇异值 $\neq$ 特征值的模：** 贯穿矩阵 $\mathbf{A} = \left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$ 有 $|\lambda_{1,2}| = \sqrt{5} \approx 2.236$，而 $\sigma_1 \approx 3.618, \sigma_2 \approx 1.382$。
- **体积恒等式：** $|\det\mathbf{A}| = \prod_i \sigma_i = \prod_i |\lambda_i| = 5$。
:::

::: {.col .fig .big}
@fig:ch33-la-svd-vs-eigen
:::
:::
:::

::: {.slide title="由 SVD 得到的四个基本子空间"}
[Subspace Geometry]{.kicker}

::: {.cols .vc}
::: {.col}
- **精确秩（$r = \#\{\sigma_i > 0\}$）：** 正交矩阵保持维数，故 $\operatorname{rank}\mathbf{A} = \operatorname{rank}\boldsymbol{\Sigma} = r$。
- **全部四个子空间的标准正交基：**
  - *行空间* $\operatorname{col}(\mathbf{A}^\top) = \operatorname{span}\{\mathbf{v}_1, \ldots, \mathbf{v}_r\} \subseteq \mathbb{R}^n$
  - *零空间* $\ker(\mathbf{A}) = \operatorname{span}\{\mathbf{v}_{r+1}, \ldots, \mathbf{v}_n\} \subseteq \mathbb{R}^n$
  - *列空间* $\operatorname{col}(\mathbf{A}) = \operatorname{span}\{\mathbf{u}_1, \ldots, \mathbf{u}_r\} \subseteq \mathbb{R}^m$
  - *左零空间* $\ker(\mathbf{A}^\top) = \operatorname{span}\{\mathbf{u}_{r+1}, \ldots, \mathbf{u}_m\} \subseteq \mathbb{R}^m$
- **行空间上的一一对应：** $\mathbf{A}$ 把 $\mathbf{v}_i \mapsto \sigma_i\mathbf{u}_i$（$i \le r$）一一映射，并把 $\ker\mathbf{A}$ 压为零。
:::

::: {.col .fig}
![](../img/mdl-la-svd-subspaces.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="数值秩与浮点阈值"}
[Subspace Geometry in Practice]{.kicker}

- **精确零不可靠：** 舍入误差对奇异值的扰动至多 $\|\mathbf{E}\|_2 \sim \epsilon_{\text{mach}}\sigma_1$（Weyl 不等式），因此数学上的零通常表现为 $10^{-15}\sigma_1$ 附近的微小数，只在某些时候是精确的 $0$。
- **标准秩容差：** `np.linalg.matrix_rank` 统计超过 $\text{tol} = \sigma_1 \max(m, n)\,\epsilon_{\text{mach}}$ 的奇异值：

@svd-numerical-rank
:::

::: {.slide title="截断 SVD 与 Eckart–Young 定理"}
[Best Low-Rank Approximation]{.kicker}

::: {.cols .vc}
::: {.col}
- **秩 $k$ 截断 SVD：** $\mathbf{A}_k = \sum_{i=1}^k \sigma_i\mathbf{u}_i\mathbf{v}_i^\top$ 存储 $k(m + n + 1)$ 个数字而非 $mn$ 个。
- **Eckart–Young–Mirsky 定理：** 在谱范数（$\sigma_{k+1}$）与 Frobenius 范数（$\sqrt{\sum_{i>k}\sigma_i^2}$）下，$\mathbf{A}_k$ 都在所有 $\operatorname{rank}\mathbf{B} \le k$ 中最小化 $\|\mathbf{A} - \mathbf{B}\|$。
- **唯一性：** 只要 $\sigma_k > \sigma_{k+1}$，在 Frobenius 范数下最小化子唯一。
:::

::: {.col .fig .big}
@fig:ch33-la-eckart-young-bounds
:::
:::
:::

::: {.slide title="用子空间相交证明 Eckart–Young"}
[Proof of Eckart–Young]{.kicker}

::: {.cols .vc}
::: {.col}
- **维数计数（$\dim\mathcal{K} + \dim\mathcal{V} > n$）：** 任何 $\operatorname{rank}\mathbf{B} \le k$ 的竞争者 $\mathbf{B}$，其零空间 $\mathcal{K} = \ker\mathbf{B}$ 的维数至少 $n - k$，而 $\mathcal{V} = \operatorname{span}\{\mathbf{v}_1, \ldots, \mathbf{v}_{k+1}\}$ 的维数为 $k + 1$。
- **非平凡相交：** 由于 $(n - k) + (k + 1) = n + 1 > n$，$\mathcal{K} \cap \mathcal{V}$ 含有单位向量 $\mathbf{x} = \sum_{i=1}^{k+1} c_i\mathbf{v}_i$（$\sum c_i^2 = 1$），其上 $\mathbf{B}\mathbf{x} = \mathbf{0}$。
- **下界：** 在这个 $\mathbf{x}$ 上，$\mathbf{A}$ 仍至少拉伸 $\sigma_{k+1}$ 倍：
  $$\|\mathbf{A} - \mathbf{B}\|_2^2 \ge \|\mathbf{A}\mathbf{x}\|^2 = \sum_{i=1}^{k+1} c_i^2\sigma_i^2 \ge \sigma_{k+1}^2$$
:::

::: {.col .fig}
![](../img/mdl-la-svd-dimension-count.svg){.nostretch width=92%}
:::
:::
:::

::: {.slide title="Weyl 不等式与 Frobenius 范数证明"}
[Perturbation & Frobenius Bound]{.kicker}

::: {.cols .vc}
::: {.col}
- **Weyl 引理：** $\sigma_{i+j-1}(\mathbf{X} + \mathbf{Y}) \le \sigma_i(\mathbf{X}) + \sigma_j(\mathbf{Y})$，通过与秩 $(i+j-2)$ 的截断 $\mathbf{X}_{i-1} + \mathbf{Y}_{j-1}$ 比较得到。
- **1-Lipschitz 稳定性（$j = 1$）：** $|\sigma_i(\mathbf{A} + \mathbf{E}) - \sigma_i(\mathbf{A})| \le \|\mathbf{E}\|_2$。
- **Frobenius 证明（$j = k + 1$）：** $\sigma_i(\mathbf{A} - \mathbf{B}) \ge \sigma_{k+i}(\mathbf{A}) \implies \|\mathbf{A} - \mathbf{B}\|_F^2 \ge \sum_{i>k}\sigma_i^2$。
:::

::: {.col .fig .big}
@fig:ch33-la-weyl-frobenius
:::
:::
:::

::: {.slide title="Eckart–Young 在 400×500 照片上的表现"}
[Low-Rank Compression]{.kicker}

![](../img/mdl-la-eckart-young.svg){.nostretch width=95%}

- **幂律衰减（$\sigma_i \propto i^{-1.1}$）：** 由于自然图像的奇异值迅速衰减，$k = 20$ 个二元体以 $9\%$ 的参数捕获 $99.4\%$ 的 Frobenius 能量（相对误差 $8\%$），比向 20 个最大的图像列投影（误差 $31\%$）好出近 $4\times$。
:::

::: {.slide title="能量比、中心化与 SVD 去噪"}
[Choosing the Rank k]{.kicker}

- **Frobenius 能量比：** 秩 $k$ 保留的总平方能量比例直接决定相对 Frobenius 误差：
  $$\text{Energy}(k) = \frac{\sum_{i \le k} \sigma_i^2}{\sum_{i=1}^r \sigma_i^2} = 1 - \frac{\|\mathbf{A} - \mathbf{A}_k\|_F^2}{\|\mathbf{A}\|_F^2}$$

- **均值主导与 Gavish–Donoho 去噪：** 在未中心化的照片上，$\sigma_1^2$ 仅凭平均亮度就占 $89\%$ 的能量；在加性噪声 $\mathbf{A} = \mathbf{B} + \mathbf{N}$（$\sigma_{\text{noise}}$）下，最优硬阈值丢弃低于 $\tfrac{4}{\sqrt{3}}\sqrt{n}\,\sigma_{\text{noise}} \approx 2.309\sqrt{n}\,\sigma_{\text{noise}}$ 的奇异值。

@!mdl-svd-low-rank-rotate-scale-rotate
:::

::: {.slide title="能量比、中心化与 SVD 去噪（续）"}
[Choosing the Rank k]{.kicker}

@-mdl-svd-low-rank-rotate-scale-rotate
:::

::: {.slide title="经中心化 SVD 的主成分分析"}
[Dimensionality Reduction]{.kicker}

::: {.cols .vc}
::: {.col}
- **先中心化（$\tilde{\mathbf{X}} = \mathbf{X} - \mathbf{1}\bar{\mathbf{x}}^\top$）：** 最优的 $k$ 维仿射平面总是穿过样本均值 $\bar{\mathbf{x}}$，协方差为 $\mathbf{C} = \tfrac{1}{n}\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}} = \tfrac{1}{n}\mathbf{V}\boldsymbol{\Sigma}^\top\boldsymbol{\Sigma}\mathbf{V}^\top$。
- **最大方差 = 最小误差：** 由 Rayleigh 与 Eckart–Young，$\tilde{\mathbf{X}}$ 的前几个右奇异向量 $\mathbf{v}_1, \ldots, \mathbf{v}_k$ 同时最大化投影方差（$\sigma_i^2/n$）并最小化重构误差：
  $$\tilde{\mathbf{X}}\mathbf{V}_k\mathbf{V}_k^\top = \mathbf{U}_k\boldsymbol{\Sigma}_k\mathbf{V}_k^\top = \tilde{\mathbf{X}}_k$$
:::

::: {.col .fig}
![](../img/mdl-la-pca.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="代码中的 PCA 方差与重构误差"}
[PCA in Practice]{.kicker}

对旋转 $36^\circ$、总体标准差 $3.0$ 与 $0.8$ 的 300 点点云，中心化数据的 SVD 恢复主轴，且秩 1 平均平方误差与 $\sigma_2^2/n$ 吻合：

@svd-pca

::: {.d2l-note .warn}
**忘记中心化会怎样？** 若不减去 `X.mean(0)`，$\mathbf{v}_1$ 会从原点指向点云的质心 $\bar{\mathbf{x}}$，而不是沿其散布最大的轴。
:::
:::

::: {.slide title="Moore–Penrose 伪逆 A⁺"}
[Solving Linear Systems]{.kicker}

::: {.cols .vc}
::: {.col}
- **逆转非零拉伸：** 对任何 $\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top \in \mathbb{R}^{m \times n}$，*Moore–Penrose 伪逆* $\mathbf{A}^+ \in \mathbb{R}^{n \times m}$ 为：
  $$\mathbf{A}^+ = \mathbf{V}\boldsymbol{\Sigma}^+\mathbf{U}^\top$$
  其中 $\boldsymbol{\Sigma}^+_{ii} = 1/\sigma_i$（$\sigma_i > 0$），否则为 $0$。
- **最小范数最小二乘（$\hat{\mathbf{x}} = \mathbf{A}^+\mathbf{b}$）：** 在奇异坐标 $\mathbf{y} = \mathbf{V}^\top\mathbf{x}$ 与 $\mathbf{c} = \mathbf{U}^\top\mathbf{b}$ 下，$\|\mathbf{A}\mathbf{x} - \mathbf{b}\|^2 = \sum_{i \le r}(\sigma_i y_i - c_i)^2 + \sum_{i > r} c_i^2$。
- **互不相交的角色：** 取 $y_i = c_i/\sigma_i$（$i \le r$）最小化残差，取零空间坐标 $y_i = 0$（$i > r$）最小化 $\|\mathbf{x}\| = \|\mathbf{y}\|$。
:::

::: {.col .fig}
![](../img/mdl-la-min-norm.svg){.nostretch width=90%}
:::
:::
:::

::: {.slide title="作为谱滤波器的岭回归"}
[Regularized Least Squares]{.kicker}

- **小奇异值为何危险：** 在 $\mathbf{A}^+\mathbf{b} = \sum_{i \le r} \frac{\mathbf{u}_i^\top\mathbf{b}}{\sigma_i}\mathbf{v}_i$ 中，除以微小的 $\sigma_i$ 会把 $\mathbf{u}_i$ 方向上的测量噪声放大 $1/\sigma_i$ 倍。
- **岭回归与截断 SVD 的滤波因子：** 岭回归 $\min_{\mathbf{x}} \|\mathbf{A}\mathbf{x} - \mathbf{b}\|^2 + \lambda\|\mathbf{x}\|^2$（权重衰减）平滑地压低 $\sigma_i^2 \ll \lambda$ 的方向，而非生硬切断：
  $$\mathbf{x}_\lambda = (\mathbf{A}^\top\mathbf{A} + \lambda\mathbf{I})^{-1}\mathbf{A}^\top\mathbf{b} = \sum_{i=1}^r \underbrace{\frac{\sigma_i^2}{\sigma_i^2 + \lambda}}_{\text{ridge filter}} \frac{\mathbf{u}_i^\top\mathbf{b}}{\sigma_i}\,\mathbf{v}_i$$
:::

::: {.slide title="作为谱滤波器的岭回归（续）"}
[Regularized Least Squares]{.kicker}

@svd-least-squares
:::

::: {.slide title="条件数 κ(A) = σ₁ / σᵣ"}
[Sensitivity & Conditioning]{.kicker}

::: {.cols .vc}
::: {.col}
- **极端拉伸之比：** $\kappa(\mathbf{A}) = \sigma_1/\sigma_r \ge 1$（正交 $\mathbf{Q}$ 时 $\kappa = 1$；奇异矩阵时 $\kappa = \infty$）。
- **相对误差放大：** 把 $\mathbf{A}\mathbf{x} = \mathbf{b}$ 扰动 $\delta\mathbf{b}$，解的相对误差至多放大 $\kappa(\mathbf{A})$ 倍：$\frac{\|\delta\mathbf{x}\|}{\|\mathbf{x}\|} \le \kappa(\mathbf{A})\frac{\|\delta\mathbf{b}\|}{\|\mathbf{b}\|}$。
- **Gram 平方：** $\kappa(\mathbf{A}^\top\mathbf{A}) = (\sigma_1/\sigma_r)^2 = \kappa(\mathbf{A})^2$。
:::

::: {.col .fig .big}
@fig:ch33-la-cond-error-bound
:::
:::
:::

::: {.slide title="条件数放大与狭窄山谷"}
[Conditioning in Code & Optimization]{.kicker}

::: {.cols .vc}
::: {.col}
@mdl-svd-low-rank-the-condition-number
:::

::: {.col .fig}
![](../img/mdl-la-condition.svg){.nostretch width=100%}

- **梯度下降的之字形折返：** 在 $\tfrac{1}{2}\|\mathbf{A}\mathbf{x} - \mathbf{b}\|^2$ 上，等高线集的轴比为 $\kappa(\mathbf{A})$，而 Hessian $\mathbf{H} = \mathbf{A}^\top\mathbf{A}$ 的条件数为 $\kappa(\mathbf{A})^2$，使梯度下降在陡峭的谷壁间来回弹跳。
:::
:::
:::

::: {.slide title="LoRA：预训练权重的低秩适配"}
[SVD in Modern Deep Learning]{.kicker}

::: {.cols .vc}
::: {.col}
- **并行的秩 $k$ 旁路：** LoRA 冻结预训练权重 $\mathbf{W} \in \mathbb{R}^{m \times n}$，学习秩 $k$ 更新 $\Delta\mathbf{W} = \mathbf{B}\mathbf{A}$（$\mathbf{B} \in \mathbb{R}^{m \times k}$，$\mathbf{A} \in \mathbb{R}^{k \times n}$）：
  $$\mathbf{h} = \mathbf{W}\mathbf{x} + \mathbf{B}\mathbf{A}\mathbf{x}$$
- **$256\times$ 参数压缩：** 对 $4096 \times 4096$ 的 Transformer 层（$16.8\text{M}$ 个权重），秩 $k = 8$ 只训练 $k(m+n) = 65{,}536$ 个参数（$0.39\%$），并可并入 $\mathbf{W}$，推理零开销。
- **Eckart–Young 说了什么：** 任何完整更新 $\Delta\mathbf{W}_{\text{full}}$ 都能被秩 $k$ 适配器在 $\sigma_{k+1}(\Delta\mathbf{W}_{\text{full}})$ 之内匹配；LoRA 之所以有效，是因为*某个*低秩更新达到了低损失——这是经验发现，而非 Eckart–Young 的推论。
:::

::: {.col .fig}
![](../img/mdl-la-lora.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="极分解与 Muon 的 Newton–Schulz 循环"}
[Orthogonalized Matrix Updates]{.kicker}

::: {.cols .vc}
::: {.col}
- **极因子（$\mathbf{Q} = \mathbf{U}\mathbf{V}^\top$）：** 最靠近的正交矩阵（$\sigma_i \to 1$），Muon 用它在单位尺度上更新所有活跃方向。
- **矩阵乘法的 Newton–Schulz 循环：** 从 $\mathbf{M}/\|\mathbf{M}\|_F$ 出发迭代 $\mathbf{X}_{t+1} = \tfrac{1}{2}(3\mathbf{X}_t - \mathbf{X}_t\mathbf{X}_t^\top\mathbf{X}_t)$，即施加 $p(\sigma) = \tfrac{1}{2}(3\sigma - \sigma^3) \to 1$。
:::

::: {.col .fig}
@fig:ch33-la-muon-newton-schulz
:::
:::
:::

::: {.slide title="极分解与 Muon 的 Newton–Schulz 循环（续）"}
[Orthogonalized Matrix Updates]{.kicker}

@mdl-svd-low-rank-the-svd-in-modern-deep-learning-1
:::

::: {.slide title="谱归一化与衰减的度量"}
[Controlling and Auditing Spectra]{.kicker}

- **经 $\sigma_1 = \|\mathbf{W}\|_2$ 控制 Lipschitz：** 由于 $\|\mathbf{W}\mathbf{x} - \mathbf{W}\mathbf{x}'\| \le \sigma_1\|\mathbf{x} - \mathbf{x}'\|$，谱归一化把 $\mathbf{W}$ 除以 $\sigma_1$ 的估计值，后者由每次更新一轮交替幂迭代（$\mathbf{u} \leftarrow \mathbf{W}\mathbf{v}$，$\mathbf{v} \leftarrow \mathbf{W}^\top\mathbf{u}$）跟踪。
- **低秩必须实测，不能假设：** 把 $400 \times 500$ 的高斯噪声矩阵与中心化的猫照片对比，可见低秩压缩为何依赖谱衰减：

@svd-weight-spectrum
:::

::: {.slide title="概念自检：SVD、Eckart–Young 与病态性"}
[Concept Check]{.kicker}

1. **奇异值与特征值：** 对 $\mathbf{A} = \left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$（特征值 $2 \pm i$，$|\lambda| = \sqrt{5}$），它的奇异值等于 $\sqrt{5}$ 吗？$\sigma_1, \sigma_2$ 与 $\det\mathbf{A} = 5$ 有何关系？
2. **剪切矩阵的条件数：** 剪切 $\mathbf{T} = \left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$ 的奇异值为 $\sigma_1 = \varphi$ 与 $\sigma_2 = 1/\varphi$（$\varphi \approx 1.618$）。$\kappa(\mathbf{T})$ 与 $\kappa(\mathbf{T}^\top\mathbf{T})$ 是多少？
3. **欠定系统的伪逆：** 对单方程 $x_1 + x_2 = 2$，伪逆返回的解 $\hat{\mathbf{x}} = \mathbf{A}^+\mathbf{b}$ 是什么？为什么？

::: {.d2l-note .fragment .fade-up}
**答案：**
**1.** 不等：$\mathbf{A}^\top\mathbf{A} = \left(\begin{smallmatrix}2&-1\\-1&13\end{smallmatrix}\right)$ 的特征值为 $\sigma_{1,2}^2 = (15 \pm 5\sqrt{5})/2$，给出 $\sigma_1 \approx 3.618$ 与 $\sigma_2 \approx 1.382$；其乘积为 $\sigma_1\sigma_2 = 5 = |\det\mathbf{A}| = |\lambda_1\lambda_2|$。
**2.** $\kappa(\mathbf{T}) = \sigma_1/\sigma_2 = \varphi / (1/\varphi) = \varphi^2 \approx 2.618$，构造 Gram 矩阵把它平方为 $\kappa(\mathbf{T}^\top\mathbf{T}) = \varphi^4 \approx 6.854$。
**3.** $\hat{\mathbf{x}} = (1, 1)$，是直线 $x_1 + x_2 = 2$ 上最靠近原点的唯一点（沿零空间向量 $(1, -1)$ 的分量为零）。
:::
:::

::: {.slide title="小结：奇异值分解"}
[Key Takeaways]{.kicker}

| 概念 / 工具 | 数学表达式 | 核心性质与深度学习角色 |
| :--- | :--- | :--- |
| **SVD 与二元和** | $\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top = \sum_{i=1}^r \sigma_i\mathbf{u}_i\mathbf{v}_i^\top$ | 对任何 $m \times n$ 矩阵都存在；$\mathbf{A}\mathbf{v}_i = \sigma_i\mathbf{u}_i$，$\sigma_i = \sqrt{\lambda_i(\mathbf{A}^\top\mathbf{A})}$ |
| **四个子空间与范数** | $r = \#\{\sigma_i > 0\}$，$\|\mathbf{A}\|_2 = \sigma_1$，$\|\mathbf{A}\|_F^2 = \sum \sigma_i^2$ | $\mathbf{v}_{1..r}$ 张成行空间，$\mathbf{v}_{r+1..n}$ 零空间，$\mathbf{u}_{1..r}$ 列空间，$\mathbf{u}_{r+1..m}$ 左零空间 |
| **Eckart–Young 与 PCA** | $\|\mathbf{A} - \mathbf{A}_k\|_2 = \sigma_{k+1}$，$\|\mathbf{A} - \mathbf{A}_k\|_F^2 = \sum_{i>k} \sigma_i^2$ | 截断 SVD $\mathbf{A}_k$ 是最优秩 $k$ 近似；中心化数据上 $\tilde{\mathbf{X}}_k$ 即 PCA |
| **伪逆与岭回归** | $\mathbf{A}^+ = \mathbf{V}\boldsymbol{\Sigma}^+\mathbf{U}^\top$，滤波因子 $\frac{\sigma_i^2}{\sigma_i^2 + \lambda}$ | $\hat{\mathbf{x}} = \mathbf{A}^+\mathbf{b}$ 是最小范数最小二乘拟合；岭回归压低小 $\sigma_i$ 的噪声 |
| **条件数 $\kappa(\mathbf{A})$** | $\kappa(\mathbf{A}) = \sigma_1/\sigma_r$，$\frac{\|\delta\mathbf{x}\|}{\|\mathbf{x}\|} \le \kappa\frac{\|\delta\mathbf{b}\|}{\|\mathbf{b}\|}$ | 界住误差放大与山谷拉长；$\kappa(\mathbf{A}^\top\mathbf{A}) = \kappa(\mathbf{A})^2$ |
| **LoRA、Muon 与 Lipschitz** | $\Delta\mathbf{W} = \mathbf{B}\mathbf{A}$，$\mathbf{Q} = \mathbf{U}\mathbf{V}^\top$，$\mathbf{W}/\sigma_1$ | LoRA 压缩适配器；Newton–Schulz 为 Muon 计算 $\mathbf{U}\mathbf{V}^\top$；$\sigma_1$ 界住层的拉伸 |
:::
