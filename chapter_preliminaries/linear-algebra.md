```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# Linear Algebra
:label:`sec_linear-algebra`

把图像小批次除以 $255$ 是对每个像素的孤立重缩放，而预测模型必须把成百上千个输入特征组合成一个决策。*线性代数*正是这类加权组合的数学语言：它让我们用一个紧凑的等式表达整个层在小批次上的前向传播，并提前读出输出形状和浮点运算开销。

设想一个线性图像分类器，把 $28 \times 28$ 的灰度服饰图像（:numref:`chap_classification`）分到 $10$ 个类别。展平每张照片得到 $28 \times 28 = 784$ 个像素。把 $256$ 张展平图像按行堆成数据矩阵 $\mathbf{X} \in \mathbb{R}^{256 \times 784}$，把每个类别的 $784$ 个权重按列排成 $\mathbf{W} \in \mathbb{R}^{784 \times 10}$，把 $10$ 个类别偏置收进 $\mathbf{b} \in \mathbb{R}^{10}$（共 $7{,}850$ 个参数），则小批次上全部 $256 \times 10 = 2{,}560$ 个类别得分为

$$\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b},$$

其中 $\mathbf{b}$ 通过广播加到每一行上（:numref:`fig_la_matmul`）。

![线性分类器对一个 256 幅图像、10 类别小批次的打分。$\mathbf{X}$ 的第 $i$ 行是第 $i$ 幅图像，$\mathbf{W}$ 的第 $j$ 列是类别 $j$ 的权重，二者在得分 $o_{ij}$ 处相遇。](../img/linear-algebra-matmul.svg)
:label:`fig_la_matmul`

在本节中，我们从标量、向量、矩阵和张量出发，经由归约、点积和矩阵乘积，一步步搭建起 $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$，最后以*范数*与*特征值*收尾（记号约定汇总于 :numref:`chap_notation`）。

```{.python .input #linear-algebra}
%%tab mxnet
from mxnet import np as mnp, npx
npx.set_np()
```

```{.python .input #linear-algebra}
%%tab pytorch
import torch
```

```{.python .input #linear-algebra}
%%tab tensorflow
import tensorflow as tf
```

```{.python .input #linear-algebra}
%%tab jax
import random
import jax
from jax import numpy as jnp
```

## Scalars, Vectors, Matrices, and Tensors

我们在 :numref:`sec_ndarray` 中已经创建并重塑过零阶、一阶、二阶和四阶数组；这里我们把每个阶（代码中的 `ndim`）与其标准数学名称和记号配对。

### Scalars

单个数称为*标量*（scalar），用普通的小写斜体字母表示（$x, y, z$）。写作 $x \in \mathbb{R}$ 表示 $x$ 是一个实数。在代码中，标量是形状为空 `()` 的零阶张量：

```{.python .input #linear-algebra-scalars}
%%tab mxnet
x = mnp.array(3.0)
x, x.shape
```

```{.python .input #linear-algebra-scalars}
%%tab pytorch
x = torch.tensor(3.0)
x, x.shape
```

```{.python .input #linear-algebra-scalars}
%%tab tensorflow
x = tf.constant(3.0)
x, x.shape
```

```{.python .input #linear-algebra-scalars}
%%tab jax
x = jnp.array(3.0)
x, x.shape
```

### Vectors

*向量*（vector）是由标量构成其*元素*（或*分量*）的定长一维数组，用粗体小写字母表示（$\mathbf{x}, \mathbf{y}, \mathbf{w}$）。我们写 $\mathbf{x} \in \mathbb{R}^n$ 表示 $n$ 维实向量，默认视为*列向量*：

$$\mathbf{x} =\begin{bmatrix}x_{1} \\ \vdots \\ x_{n}\end{bmatrix},$$
:eqlabel:`eq_vec_def`

或行内写作 $\mathbf{x} = (x_1, \ldots, x_n)$。在代码中，向量是一阶张量：

```{.python .input #linear-algebra-vectors-1}
%%tab mxnet
x = mnp.arange(3)
x
```

```{.python .input #linear-algebra-vectors-1}
%%tab pytorch
x = torch.arange(3, dtype=torch.float32)
x
```

```{.python .input #linear-algebra-vectors-1}
%%tab tensorflow
x = tf.range(3, dtype=tf.float32)
x
```

```{.python .input #linear-algebra-vectors-1}
%%tab jax
x = jnp.arange(3, dtype=jnp.float32)
x
```

数学记号使用从 1 开始的索引（$x_1, \ldots, x_n$），而 Python 使用从 0 开始的索引，因此第三个分量 $x_3$ 要通过 `x[2]` 访问：

```{.python .input #linear-algebra-vectors-2}
x[2]
```

向量的*维数* $n$（即其分量个数）由 Python 内置的 `len(x)` 返回，或作为其一元形状元组 `x.shape` 中的唯一条目给出：

```{.python .input #linear-algebra-vectors-4}
len(x), x.shape
```

To prevent confusion when "dimension" is used informally, we reserve *order* (`ndim`) for the number of axes of a tensor and *dimensionality* for the number of components of a vector.

### Matrices

*矩阵*（matrix）是二阶张量，用粗体大写字母表示（$\mathbf{A}, \mathbf{X}, \mathbf{W}$）。写作 $\mathbf{A} \in \mathbb{R}^{m \times n}$ 表示 $m$ 行 $n$ 列（当 $m = n$ 时，$\mathbf{A}$ 是*方阵*），位于第 $i$ 行第 $j$ 列的条目记作 $a_{ij}$：

$$\mathbf{A}=\begin{bmatrix} a_{11} & a_{12} & \cdots & a_{1n} \\ a_{21} & a_{22} & \cdots & a_{2n} \\ \vdots & \vdots & \ddots & \vdots \\ a_{m1} & a_{m2} & \cdots & a_{mn} \\ \end{bmatrix}.$$
:eqlabel:`eq_matrix_def`

表格数据和展平的小批次矩阵 $\mathbf{X} \in \mathbb{R}^{n \times d}$ 每行存一个样本、每列存一个特征。下面我们构造一个 $2 \times 3$ 矩阵 `A`：

```{.python .input #linear-algebra-matrices-1}
%%tab mxnet
A = mnp.arange(6).reshape(2, 3)
A
```

```{.python .input #linear-algebra-matrices-1}
%%tab pytorch
A = torch.arange(6, dtype=torch.float32).reshape(2, 3)
A
```

```{.python .input #linear-algebra-matrices-1}
%%tab tensorflow
A = tf.reshape(tf.range(6, dtype=tf.float32), (2, 3))
A
```

```{.python .input #linear-algebra-matrices-1}
%%tab jax
A = jnp.arange(6, dtype=jnp.float32).reshape(2, 3)
A
```

交换矩阵的行和列得到其*转置* $\mathbf{A}^\top \in \mathbb{R}^{n \times m}$，满足 $[\mathbf{A}^\top]_{ij} = a_{ji}$，在代码中通过 `.T` 访问：

:begin_tab:`tensorflow`
在 TensorFlow 中，使用 `tf.transpose(A)`。
:end_tab:

```{.python .input #linear-algebra-matrices-2}
%%tab mxnet, pytorch, jax
A.T
```

```{.python .input #linear-algebra-matrices-2}
%%tab tensorflow
tf.transpose(A)
```

若 $\mathbf{S} = \mathbf{S}^\top$（对所有 $i, j$ 都有 $s_{ij} = s_{ji}$），则称方阵是*对称的*：

```{.python .input #linear-algebra-matrices-3}
%%tab mxnet
S = mnp.array([[2.0, 1.0], [1.0, 2.0]])
(S == S.T).all()
```

```{.python .input #linear-algebra-matrices-3}
%%tab pytorch
S = torch.tensor([[2.0, 1.0], [1.0, 2.0]])
(S == S.T).all()
```

```{.python .input #linear-algebra-matrices-3}
%%tab tensorflow
S = tf.constant([[2.0, 1.0], [1.0, 2.0]])
tf.reduce_all(S == tf.transpose(S))
```

```{.python .input #linear-algebra-matrices-3}
%%tab jax
S = jnp.array([[2.0, 1.0], [1.0, 2.0]])
(S == S.T).all()
```

### Higher-Order Tensors

具有三个或更多轴的张量用无衬线大写字母表示（$\mathsf{X}, \mathsf{Y}, \mathsf{Z}$）。下面我们生成一个形状为 $(256, 1, 28, 28)$、条目在 $[0, 1]$ 内的合成 4D 图像小批次 `images`，并把每幅图像展平，构成二维矩阵 $\mathbf{X} \in \mathbb{R}^{256 \times 784}$：

```{.python .input #linear-algebra-tensors}
%%tab mxnet
images = mnp.random.uniform(size=(256, 1, 28, 28))
X = images.reshape(256, -1)  # One row of 784 pixels per image
images.shape, X.shape
```

```{.python .input #linear-algebra-tensors}
%%tab pytorch
images = torch.rand(256, 1, 28, 28)
X = images.reshape(256, -1)  # One row of 784 pixels per image
images.shape, X.shape
```

```{.python .input #linear-algebra-tensors}
%%tab tensorflow
images = tf.random.uniform((256, 1, 28, 28))
X = tf.reshape(images, (256, -1))  # One row of 784 pixels per image
images.shape, X.shape
```

```{.python .input #linear-algebra-tensors}
%%tab jax
key = jax.random.key(random.getrandbits(32))  # A new seed on each run
key, subkey = jax.random.split(key)
images = jax.random.uniform(subkey, (256, 1, 28, 28))
X = images.reshape(256, -1)  # One row of 784 pixels per image
images.shape, X.shape
```

## Elementwise Operations and Reductions

### Elementwise Operations and the Hadamard Product

两个同形矩阵 $\mathbf{A}, \mathbf{B} \in \mathbb{R}^{m \times n}$ 的逐元素乘积称为它们的 *Hadamard 积* $\mathbf{A} \odot \mathbf{B}$，其条目为 $[\mathbf{A} \odot \mathbf{B}]_{ij} = a_{ij} b_{ij}$，在代码中用 `*` 计算：

```{.python .input #linear-algebra-basic-properties-of-tensor-arithmetic-1}
A * A
```

### Reductions Along Axes
:label:`subsec_lin-alg-reduction`

给 `.sum()` 传入 `axis=0` 表示沿行方向求和，得到各列之和组成的向量（$\sum_{i=1}^m a_{ij}$）；`axis=1` 则沿列方向求和，得到各行之和组成的向量（$\sum_{j=1}^n a_{ij}$）；省略 `axis` 则对所有条目求和（:numref:`fig_la_reduce`）：

![对 $2 \times 3$ 矩阵的归约。沿轴 0 求和后每列剩一个和，沿轴 1 求和后每行剩一个和；被归约的轴从形状中消失。使用 `keepdims=True` 时，行和保持形状 $(2, 1)$，广播把它沿三列拉伸，除法 `A / sum_A` 便把每一行都缩放到和为 1。](../img/linear-algebra-reduce-axes.svg)
:label:`fig_la_reduce`

```{.python .input #linear-algebra-reduction-2}
%%tab mxnet, pytorch, jax
A.sum(), A.sum(axis=0), A.sum(axis=1)
```

```{.python .input #linear-algebra-reduction-2}
%%tab tensorflow
tf.reduce_sum(A), tf.reduce_sum(A, axis=0), tf.reduce_sum(A, axis=1)
```

### Keeping the Reduced Axis for Broadcasting
:label:`subsec_lin-alg-non-reduction`

要以行和对 `A`（形状 `(2, 3)`）的每一行做归一化，`A.sum(axis=1)`（形状 `(2,)`）无法与 `(2, 3)` 广播，因为末尾维度 $2$ 与 $3$ 冲突。传入 `keepdims=True` 可让被归约的轴以长度 $1$ 保留，使 `sum_A` 的形状为 `(2, 1)`：

```{.python .input #linear-algebra-non-reduction-sum-1}
%%tab mxnet, pytorch, jax
sum_A = A.sum(axis=1, keepdims=True)
sum_A, sum_A.shape
```

```{.python .input #linear-algebra-non-reduction-sum-1}
%%tab tensorflow
sum_A = tf.reduce_sum(A, axis=1, keepdims=True)
sum_A, sum_A.shape
```

:begin_tab:`pytorch`
PyTorch 同时接受 `dim`/`keepdim` 与 NumPy 别名 `axis`/`keepdims`。
:end_tab:

:begin_tab:`tensorflow`
TensorFlow 张量没有 `.sum` 或 `.mean` 方法：请改用 `tf.reduce_sum(A, axis=1)` 与 `tf.reduce_mean(X, axis=1)`。
:end_tab:

由于 `sum_A` 的形状是 `(2, 1)`，除法 `A / sum_A` 会把每个行和沿三列广播，使所得 $2 \times 3$ 矩阵的每一行之和为 $1$：

```{.python .input #linear-algebra-non-reduction-sum-2}
A / sum_A
```

在 $256 \times 784$ 的小批次 $\mathbf{X}$ 上，减去逐像素的列均值（`axis=0`，形状 `(784,)`）可直接广播；而减去逐图像的行均值（`axis=1`）则需要 `keepdims=True`（形状 `(256, 1)`）：

```{.python .input #linear-algebra-keeping-reduced-axes-1}
%%tab mxnet, pytorch, jax
col_means = X.mean(axis=0)
row_means = X.mean(axis=1, keepdims=True)
col_means.shape, row_means.shape, (X - row_means).shape
```

```{.python .input #linear-algebra-keeping-reduced-axes-1}
%%tab tensorflow
col_means = tf.reduce_mean(X, axis=0)
row_means = tf.reduce_mean(X, axis=1, keepdims=True)
col_means.shape, row_means.shape, (X - row_means).shape
```

当心：如果 $\mathbf{X}$ 恰好是方阵（$784 \times 784$），`X - X.mean(axis=1)` 中省略 `keepdims=True` 不会报错，而是悄悄把图像 $j$ 的均值从每幅图像的第 $j$ 列中减去（习题 :exref:`ex_linear-algebra-shape-prediction`）。

## Products

### Dot Products

给定两个向量 $\mathbf{x}, \mathbf{y} \in \mathbb{R}^d$，它们的*点积*（或*内积*）$\mathbf{x}^\top \mathbf{y}$（也写作 $\langle \mathbf{x}, \mathbf{y} \rangle$）是对应条目乘积之和：

$$\mathbf{x}^\top \mathbf{y} = \sum_{i=1}^{d} x_i y_i.$$

在代码中，我们用框架的 `dot` 函数直接计算两个一维向量 `x` 和 `y` 的点积：

:begin_tab:`tensorflow`
TensorFlow 用 `tf.tensordot(x, y, axes=1)` 计算。
:end_tab:

```{.python .input #linear-algebra-dot-products-1}
%%tab mxnet
y = mnp.ones(3)
x, y, mnp.dot(x, y)
```

```{.python .input #linear-algebra-dot-products-1}
%%tab pytorch
y = torch.ones(3)
x, y, torch.dot(x, y)
```

```{.python .input #linear-algebra-dot-products-1}
%%tab tensorflow
y = tf.ones(3)
x, y, tf.tensordot(x, y, axes=1)
```

```{.python .input #linear-algebra-dot-products-1}
%%tab jax
y = jnp.ones(3)
x, y, jnp.dot(x, y)
```

等价地，我们可以先逐元素相乘 `x * y`，再用 `sum` 对所得乘积求和（当 $\mathbf{y} = \mathbf{1}$ 时返回 $\sum_i x_i = 0 + 1 + 2 = 3$）：

```{.python .input #linear-algebra-dot-products-2}
%%tab mxnet
mnp.sum(x * y)
```

```{.python .input #linear-algebra-dot-products-2}
%%tab pytorch
torch.sum(x * y)
```

```{.python .input #linear-algebra-dot-products-2}
%%tab tensorflow
tf.reduce_sum(x * y)
```

```{.python .input #linear-algebra-dot-products-2}
%%tab jax
jnp.sum(x * y)
```

### Matrix--Vector Products

把 $\mathbf{A} \in \mathbb{R}^{m \times n}$ 按其 $m$ 个行向量 $\mathbf{a}_1^\top, \ldots, \mathbf{a}_m^\top \in \mathbb{R}^n$ 分块，*矩阵–向量积* $\mathbf{A}\mathbf{x}$（其中 $\mathbf{x} \in \mathbb{R}^n$）就是各行点积组成的 $m$ 维向量（:numref:`fig_la_matvec`）：

$$
\mathbf{A}\mathbf{x}
= \begin{bmatrix}
\mathbf{a}^\top_{1} \\
\vdots \\
\mathbf{a}^\top_m \\
\end{bmatrix}\mathbf{x}
= \begin{bmatrix}
 \mathbf{a}^\top_{1} \mathbf{x}  \\
\vdots\\
 \mathbf{a}^\top_{m} \mathbf{x}\\
\end{bmatrix} \in \mathbb{R}^m.
$$

![矩阵–向量积 $\mathbf{A}\mathbf{x}$ 对 $\mathbf{A}$ 的每一行做一次点积，因此 $2\times3$ 矩阵把长度为 3 的向量映射为长度为 2 的向量。第一行给出 $0 \cdot 0 + 1 \cdot 1 + 2 \cdot 2 = 5$。](../img/linear-algebra-matvec.svg)
:label:`fig_la_matvec`

:begin_tab:`mxnet, pytorch, jax`
在 Python 中，中缀运算符 `@` 同时计算矩阵–向量积与矩阵–矩阵积：
:end_tab:

:begin_tab:`tensorflow`
在 TensorFlow 中，`@` 要求二维矩阵，因此矩阵–向量积使用 `tf.linalg.matvec(A, x)`：
:end_tab:

```{.python .input #linear-algebra-matrix-vector-products}
%%tab mxnet, pytorch, jax
A.shape, x.shape, A @ x
```

```{.python .input #linear-algebra-matrix-vector-products}
%%tab tensorflow
A.shape, x.shape, tf.linalg.matvec(A, x).numpy()
```

逐列来看，$\mathbf{A}\mathbf{x} = \sum_{j=1}^n x_j (\mathbf{A}\mathbf{e}_j)$ 是 $\mathbf{A}$ 各列的线性组合，其中第 $j$ 列 $\mathbf{A}\mathbf{e}_j$ 是第 $j$ 个标准基向量 $\mathbf{e}_j$ 的像。在 $\mathbb{R}^2$ 中，$2 \times 2$ 矩阵把 $\mathbf{e}_1, \mathbf{e}_2$ 张成的单位正方形映射到其各列张成的平行四边形上（:numref:`fig_la_maps`）。

![$2 \times 2$ 矩阵把单位正方形（虚线）映射到由其列 $\mathbf{A}\mathbf{e}_1$ 与 $\mathbf{A}\mathbf{e}_2$ 张成的平行四边形上。从左到右：旋转 $90^\circ$、沿 $\mathbf{e}_1$ 缩放 2 且沿 $\mathbf{e}_2$ 缩放 $1/2$，以及一个剪切。](../img/mdl-prelim-linear-maps.svg)
:label:`fig_la_maps`

### Matrix--Matrix Products

给定 $\mathbf{A} \in \mathbb{R}^{m \times k}$ 与 $\mathbf{B} \in \mathbb{R}^{k \times n}$，其矩阵乘积 $\mathbf{C} = \mathbf{A}\mathbf{B} \in \mathbb{R}^{m \times n}$ 的 $(i, j)$ 条目等于 $\mathbf{A}$ 的第 $i$ 行与 $\mathbf{B}$ 的第 $j$ 列的点积：

$$c_{ij} = \sum_{l=1}^{k} a_{il}\, b_{lj}.$$
:eqlabel:`eq_matmul`

```{.python .input #linear-algebra-matrix-matrix-multiplication}
%%tab mxnet
B = mnp.ones((3, 4))
A @ B
```

```{.python .input #linear-algebra-matrix-matrix-multiplication}
%%tab pytorch
B = torch.ones(3, 4)
A @ B
```

```{.python .input #linear-algebra-matrix-matrix-multiplication}
%%tab tensorflow
B = tf.ones((3, 4))
A @ B
```

```{.python .input #linear-algebra-matrix-matrix-multiplication}
%%tab jax
B = jnp.ones((3, 4))
A @ B
```

现在我们可以在 $256 \times 784$ 的小批次 `X` 上求值十分类线性分类器 $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$，并沿轴 $1$ 用 `argmax` 取出每幅图像得分最高的类别：

```{.python .input #linear-algebra-matrix-matrix-products-1}
%%tab mxnet
W = 0.01 * mnp.random.normal(size=(784, 10))  # Column j: category j
b = mnp.zeros(10)                             # Entry j: category j
O = X @ W + b                                 # Row i: image i
O.shape, O.argmax(axis=1).shape
```

```{.python .input #linear-algebra-matrix-matrix-products-1}
%%tab pytorch
W = 0.01 * torch.randn(784, 10)  # Column j: category j
b = torch.zeros(10)              # Entry j: category j
O = X @ W + b                    # Row i: image i
O.shape, O.argmax(dim=1).shape
```

```{.python .input #linear-algebra-matrix-matrix-products-1}
%%tab tensorflow
W = 0.01 * tf.random.normal((784, 10))  # Column j: category j
b = tf.zeros(10)                        # Entry j: category j
O = X @ W + b                           # Row i: image i
O.shape, tf.argmax(O, axis=1).shape
```

```{.python .input #linear-algebra-matrix-matrix-products-1}
%%tab jax
key, subkey = jax.random.split(key)
W = 0.01 * jax.random.normal(subkey, (784, 10))  # Column j: category j
b = jnp.zeros(10)                             # Entry j: category j
O = X @ W + b                                 # Row i: image i
O.shape, O.argmax(axis=1).shape
```

$m \times k$ 矩阵乘以 $k \times n$ 矩阵要计算 $mn$ 个长度为 $k$ 的点积，开销约为 $2mkn$ FLOPs（对 `X @ W` 即 $2 \times 256 \times 784 \times 10 \approx 4 \times 10^6$ FLOPs；对两个 $n \times n$ 矩阵则是 $2n^3$ FLOPs 对比仅 $3n^2$ 个内存条目；见 :numref:`chap_performance`）。线性代数中有两个特殊的方阵反复出现：*单位矩阵* $\mathbf{I} \in \mathbb{R}^{n \times n}$（主对角线上为 $1$，其余为 $0$），它使每个向量保持不变（$\mathbf{I}\mathbf{x} = \mathbf{x}$）；以及可逆矩阵 $\mathbf{A}$ 的*逆* $\mathbf{A}^{-1}$，由 $\mathbf{A}^{-1}\mathbf{A} = \mathbf{A}\mathbf{A}^{-1} = \mathbf{I}$ 定义（:numref:`subsec_mdl-inverses`）。

后面的模型会一次乘一整摞矩阵，每个小批次样本一个。`@` 运算符无需循环即可做到：对轴数超过 2 的张量，它沿最后两个轴相乘，并在前面的轴上广播（:numref:`subsec_broadcasting`）。当 `@` 不适用时，`einsum` 让我们逐下标写出 :eqref:`eq_matmul` 的和。字符串 `'bil,lj->bij'` 命名了每个因子和结果的轴，结果中缺失的下标（这里是 `l`）被求和掉。我们把 `A` 的三个倍数堆叠起来，并把它们全部与 `B` 相乘：

```{.python .input #linear-algebra-matrix-matrix-products-2}
%%tab mxnet
As = mnp.stack([A, 2 * A, 3 * A])  # Three 2 x 3 matrices, shape (3, 2, 3)
C = As @ B                         # B is broadcast across the batch
C.shape, (mnp.einsum('bil,lj->bij', As, B) == C).all()
```

```{.python .input #linear-algebra-matrix-matrix-products-2}
%%tab pytorch
As = torch.stack([A, 2 * A, 3 * A])  # Three 2 x 3 matrices, shape (3, 2, 3)
C = As @ B                           # B is broadcast across the batch
C.shape, (torch.einsum('bil,lj->bij', As, B) == C).all()
```

```{.python .input #linear-algebra-matrix-matrix-products-2}
%%tab tensorflow
As = tf.stack([A, 2 * A, 3 * A])  # Three 2 x 3 matrices, shape (3, 2, 3)
C = As @ B                        # B is broadcast across the batch
C.shape, tf.reduce_all(tf.einsum('bil,lj->bij', As, B) == C)
```

```{.python .input #linear-algebra-matrix-matrix-products-2}
%%tab jax
As = jnp.stack([A, 2 * A, 3 * A])  # Three 2 x 3 matrices, shape (3, 2, 3)
C = As @ B                         # B is broadcast across the batch
C.shape, (jnp.einsum('bil,lj->bij', As, B) == C).all()
```

结果中包含三个 $2 \times 4$ 乘积，堆叠中的每个矩阵一个，且 `einsum` 与 `@` 在每个条目上都一致。

## Norms
:label:`subsec_lin-algebra-norms`

*范数*（norm）度量向量或矩阵的大小，在机器学习中既充当*损失函数*（度量预测误差 $\hat{\mathbf{y}} - \mathbf{y}$），也充当*正则化惩罚*（约束权重大小）。

### Euclidean Length and Angle

$\mathbf{x} \in \mathbb{R}^n$ 的*$\ell_2$ 范数*（或*欧氏范数*）为

$$\|\mathbf{x}\|_2 = \sqrt{\mathbf{x}^\top \mathbf{x}} = \sqrt{\sum_{i=1}^n x_i^2},$$

常简写作 $\|\mathbf{x}\|$。对夹角为 $\theta$ 的两个平面内向量 $\mathbf{x}, \mathbf{y}$，把余弦定律 $\|\mathbf{x} - \mathbf{y}\|^2 = \|\mathbf{x}\|^2 + \|\mathbf{y}\|^2 - 2\|\mathbf{x}\|\|\mathbf{y}\|\cos\theta$ 与双线性展开 $(\mathbf{x} - \mathbf{y})^\top(\mathbf{x} - \mathbf{y}) = \|\mathbf{x}\|^2 - 2\mathbf{x}^\top\mathbf{y} + \|\mathbf{y}\|^2$ 相等起来，即得（:numref:`fig_la_dot`）

$$\mathbf{x}^\top \mathbf{y} = \|\mathbf{x}\| \|\mathbf{y}\| \cos\theta.$$
:eqlabel:`eq_dot_cos`

在任意维度 $d$ 中，我们反过来读 :eqref:`eq_dot_cos`，定义非零向量之间的*余弦相似度*：

$$\cos\theta = \frac{\mathbf{x}^\top \mathbf{y}}{\|\mathbf{x}\| \|\mathbf{y}\|},$$
:eqlabel:`eq_cos_sim`

它只依赖于方向，取值从 $+1$（同向）经 $0$（正交）到 $-1$（反向）（:numref:`fig_la_cosine`）。

![点积 $\mathbf{x}^\top\mathbf{y} = \|\mathbf{x}\|\|\mathbf{y}\|\cos\theta$ 是 $\mathbf{x}$ 的长度乘以 $\mathbf{y}$ 在过 $\mathbf{x}$ 的直线上的投影的有符号长度 $\|\mathbf{y}\|\cos\theta$。](../img/linear-algebra-dot.svg)
:label:`fig_la_dot`

![夹角为 $\theta$ 的两个单位向量：其点积等于 $\cos\theta$，从 $1$（同向）经 $0$（垂直）到 $-1$（反向）。](../img/mdl-prelim-cosine.svg)
:label:`fig_la_cosine`

*柯西–施瓦茨不等式*保证 $|\mathbf{x}^\top\mathbf{y}| \leq \|\mathbf{x}\|\|\mathbf{y}\|$（因此 $\cos\theta \in [-1, 1]$）：对单位向量 $\mathbf{u} = \mathbf{x}/\|\mathbf{x}\|$ 与 $\mathbf{v} = \mathbf{y}/\|\mathbf{y}\|$，展开 $0 \leq \|\mathbf{u} \mp \mathbf{v}\|^2 = 2 \mp 2\mathbf{u}^\top\mathbf{v}$ 即得 $|\mathbf{u}^\top\mathbf{v}| \leq 1$。

```{.python .input #linear-algebra-dot-products-3}
%%tab mxnet
def cosine(x, y):
    return mnp.dot(x, y) / (mnp.linalg.norm(x) * mnp.linalg.norm(y))

x, y = mnp.array([1.0, 1, 1, 1]), mnp.array([1.0, 1, 1, -1])
cosine(x, y), cosine(2 * x, y), mnp.arccos(cosine(x, y))
```

```{.python .input #linear-algebra-dot-products-3}
%%tab pytorch
def cosine(x, y):
    return torch.dot(x, y) / (torch.linalg.vector_norm(x) *
                              torch.linalg.vector_norm(y))

x, y = torch.tensor([1.0, 1, 1, 1]), torch.tensor([1.0, 1, 1, -1])
cosine(x, y), cosine(2 * x, y), torch.acos(cosine(x, y))
```

```{.python .input #linear-algebra-dot-products-3}
%%tab tensorflow
def cosine(x, y):
    return tf.tensordot(x, y, axes=1) / (tf.norm(x) * tf.norm(y))

x, y = tf.constant([1.0, 1, 1, 1]), tf.constant([1.0, 1, 1, -1])
cosine(x, y).numpy(), cosine(2 * x, y).numpy(), tf.acos(cosine(x, y)).numpy()
```

```{.python .input #linear-algebra-dot-products-3}
%%tab jax
def cosine(x, y):
    return jnp.dot(x, y) / (jnp.linalg.norm(x) * jnp.linalg.norm(y))

x, y = jnp.array([1.0, 1, 1, 1]), jnp.array([1.0, 1, 1, -1])
cosine(x, y), cosine(2 * x, y), jnp.arccos(cosine(x, y))
```

### The $\ell_1$, $\ell_p$, and Frobenius Norms

*$\ell_1$ 范数*（或*曼哈顿距离*）对各分量的绝对值求和（:numref:`fig_la_norms`）：

$$\|\mathbf{x}\|_1 = \sum_{i=1}^n |x_i|.$$

![$\mathbf{x}$ 的 $\ell_2$ 范数是到 $\mathbf{x}$ 的直线路径的长度；$\ell_1$ 范数是沿网格行走的路径长度。](../img/linear-algebra-norms.svg)
:label:`fig_la_norms`

```{.python .input #linear-algebra-norms-2}
%%tab mxnet
x = mnp.array([3.0, -4.0])
mnp.linalg.norm(x), mnp.abs(x).sum()
```

```{.python .input #linear-algebra-norms-2}
%%tab pytorch
x = torch.tensor([3.0, -4.0])
torch.linalg.vector_norm(x), torch.abs(x).sum()
```

```{.python .input #linear-algebra-norms-2}
%%tab tensorflow
x = tf.constant([3.0, -4.0])
tf.norm(x).numpy(), tf.reduce_sum(tf.abs(x)).numpy()
```

```{.python .input #linear-algebra-norms-2}
%%tab jax
x = jnp.array([3.0, -4.0])
jnp.linalg.norm(x), jnp.abs(x).sum()
```

由于 $\ell_2$ 对分量取平方而 $\ell_1$ 不然，$\ell_1$ 损失对大的离群误差更稳健，且 $\ell_1$ 权重惩罚会把权重推向精确的零（稀疏性）。二者都属于*$\ell_p$ 范数*家族 $\|\mathbf{x}\|_p = (\sum_{i=1}^n |x_i|^p)^{1/p}$（$p \geq 1$），当 $p \to \infty$ 时得到 $\|\mathbf{x}\|_\infty = \max_i |x_i|$。任何有效范数都满足：(i) 绝对齐次性 $\|\alpha\mathbf{x}\| = |\alpha|\|\mathbf{x}\|$；(ii) 三角不等式 $\|\mathbf{x} + \mathbf{y}\| \leq \|\mathbf{x}\| + \|\mathbf{y}\|$；(iii) 正定性（对 $\mathbf{x} \neq \mathbf{0}$ 有 $\|\mathbf{x}\| > 0$）。

对 $m \times n$ 矩阵 $\mathbf{A}$，*Frobenius 范数*计算其 $mn$ 个条目的 $\ell_2$ 范数：

$$\|\mathbf{A}\|_\textrm{F} = \sqrt{\sum_{i=1}^m \sum_{j=1}^n a_{ij}^2}.$$

```{.python .input #linear-algebra-norms-3}
%%tab mxnet
mnp.linalg.norm(mnp.ones((4, 9)))
```

```{.python .input #linear-algebra-norms-3}
%%tab pytorch
torch.linalg.matrix_norm(torch.ones(4, 9))
```

```{.python .input #linear-algebra-norms-3}
%%tab tensorflow
tf.norm(tf.ones((4, 9)))
```

```{.python .input #linear-algebra-norms-3}
%%tab jax
jnp.linalg.norm(jnp.ones((4, 9)))
```

:begin_tab:`pytorch`
PyTorch 把 `torch.linalg.vector_norm` 与 `torch.linalg.matrix_norm` 分开；后者把三维张量视为一批二维矩阵。
:end_tab:

## Eigenvectors and Eigenvalues
:label:`subsec_lin-alg-eigenvalues`

当一个 50 层的网络把输入向量 $\mathbf{x}$ 反复乘以矩阵时会发生什么？若 $\mathbf{A} \in \mathbb{R}^{n \times n}$ 乘以非零向量 $\mathbf{v} \neq \mathbf{0}$ 只是缩放 $\mathbf{v}$ 而不旋转它，则 $\mathbf{v}$ 称为 $\mathbf{A}$ 的*特征向量*，对应的标量 $\lambda$ 称为*特征值*：

$$\mathbf{A}\mathbf{v} = \lambda \mathbf{v} \quad \Longrightarrow \quad \mathbf{A}^k\mathbf{v} = \lambda^k\mathbf{v}.$$

对我们的对称矩阵 $\mathbf{S} = \left[\begin{smallmatrix} 2 & 1 \\ 1 & 2 \end{smallmatrix}\right]$ 而言，$(1, 1)$ 是特征值 $\lambda = 3$ 的特征向量，$(-1, 1)$ 是特征值 $\lambda = 1$ 的特征向量（:numref:`fig_la_eigen`）。

![左：$\mathbf{S}$ 把单位圆（虚线）映射为一个椭圆，椭圆的轴即其特征向量，分别被拉伸 $\lambda = 3$ 与 $\lambda = 1$ 倍，而 $\mathbf{e}_1$ 被转到 $\mathbf{S}\mathbf{e}_1 = (2, 1)$。右：$\mathbf{S}^k\mathbf{e}_1$ 在 $k = 0, \ldots, 4$ 时的方向逐渐逼近最大特征值的特征向量 $(1, 1)$。](../img/mdl-prelim-eigen.svg)
:label:`fig_la_eigen`

我们用 `linalg.eigh` 计算实对称矩阵的特征值和单位特征向量：

```{.python .input #linear-algebra-eigenvalues-1}
%%tab mxnet
S = mnp.array([[2.0, 1.0], [1.0, 2.0]])
eigenvalues, eigenvectors = mnp.linalg.eigh(S)
eigenvalues, eigenvectors
```

```{.python .input #linear-algebra-eigenvalues-1}
%%tab pytorch
S = torch.tensor([[2.0, 1.0], [1.0, 2.0]])
eigenvalues, eigenvectors = torch.linalg.eigh(S)
eigenvalues, eigenvectors
```

```{.python .input #linear-algebra-eigenvalues-1}
%%tab tensorflow
S = tf.constant([[2.0, 1.0], [1.0, 2.0]])
eigenvalues, eigenvectors = tf.linalg.eigh(S)
eigenvalues, eigenvectors
```

```{.python .input #linear-algebra-eigenvalues-1}
%%tab jax
S = jnp.array([[2.0, 1.0], [1.0, 2.0]])
eigenvalues, eigenvectors = jnp.linalg.eigh(S)
eigenvalues, eigenvectors
```

根据*谱定理*（:numref:`sec_mdl-eigendecompositions`），每个实对称 $n \times n$ 矩阵 $\mathbf{A}$ 都有 $n$ 个实特征值和一组完备的标准正交特征向量基 $\mathbf{v}_1, \ldots, \mathbf{v}_n$。把任意向量展开为 $\mathbf{x} = \sum_{i=1}^n c_i \mathbf{v}_i$（其中 $c_i = \mathbf{v}_i^\top \mathbf{x}$），可得

$$\mathbf{A}^k \mathbf{x} = \sum_{i=1}^n c_i \lambda_i^k \mathbf{v}_i.$$
:eqlabel:`eq_matrix_power`

随着 $k$ 增大，$|\lambda_i|$ 最大的那项占主导：$\mathbf{A}^k\mathbf{x}$ 与主导特征向量对齐，并每步增长 $\max_i |\lambda_i|$ 倍（*幂迭代*）。对对称矩阵而言，这个增长率也是矩阵拉伸任意向量的最大倍数，即其*谱范数* $\|\mathbf{A}\|_2 = \max_{\mathbf{x}\neq\mathbf{0}} \|\mathbf{A}\mathbf{x}\|/\|\mathbf{x}\|$。

```{.python .input #linear-algebra-eigenvalues-2}
%%tab mxnet
v = mnp.array([1.0, 0.0])
for _ in range(10):
    v_prev, v = v, S @ v
growth = mnp.linalg.norm(v) / mnp.linalg.norm(v_prev)
growth, v / mnp.linalg.norm(v)
```

```{.python .input #linear-algebra-eigenvalues-2}
%%tab pytorch
norm = torch.linalg.vector_norm
v = torch.tensor([1.0, 0.0])
for _ in range(10):
    v_prev, v = v, S @ v
growth = norm(v) / norm(v_prev)
growth, v / norm(v)
```

```{.python .input #linear-algebra-eigenvalues-2}
%%tab tensorflow
v = tf.constant([1.0, 0.0])
for _ in range(10):
    v_prev, v = v, tf.linalg.matvec(S, v)
growth = tf.norm(v) / tf.norm(v_prev)
round(float(growth), 4), (v / tf.norm(v)).numpy().round(4)
```

```{.python .input #linear-algebra-eigenvalues-2}
%%tab jax
v = jnp.array([1.0, 0.0])
for _ in range(10):
    v_prev, v = v, S @ v
growth = jnp.linalg.norm(v) / jnp.linalg.norm(v_prev)
growth, v / jnp.linalg.norm(v)
```

回到 50 层的思想实验：对 $\mathbf{M} = \left[\begin{smallmatrix} 1 & 0.1 \\ 0.1 & 1 \end{smallmatrix}\right]$，其特征值 $\lambda_1 = 1.1$ 与 $\lambda_2 = 0.9$ 与 $1$ 只差 $10\%$，把它的两个单位特征向量乘以 $\mathbf{M}$ 共 $50$ 次，第一个被放大 $1.1^{50} \approx 117.4$ 倍，第二个则缩到 $0.9^{50} \approx 0.0052$：

```{.python .input #linear-algebra-powers-of-a-matrix-1}
%%tab mxnet
M = mnp.array([[1.0, 0.1], [0.1, 1.0]])
# The eigenvectors (1, 1) and (-1, 1) of M, as columns of length 1
V = mnp.array([[1.0, -1.0], [1.0, 1.0]]) / 2 ** 0.5
for _ in range(50):  # 50 "layers"
    V = M @ V
mnp.linalg.norm(V, axis=0)
```

```{.python .input #linear-algebra-powers-of-a-matrix-1}
%%tab pytorch
M = torch.tensor([[1.0, 0.1], [0.1, 1.0]])
# The eigenvectors (1, 1) and (-1, 1) of M, as columns of length 1
V = torch.tensor([[1.0, -1.0], [1.0, 1.0]]) / 2 ** 0.5
for _ in range(50):  # 50 "layers"
    V = M @ V
torch.linalg.vector_norm(V, dim=0)
```

```{.python .input #linear-algebra-powers-of-a-matrix-1}
%%tab tensorflow
M = tf.constant([[1.0, 0.1], [0.1, 1.0]])
# The eigenvectors (1, 1) and (-1, 1) of M, as columns of length 1
V = tf.constant([[1.0, -1.0], [1.0, 1.0]]) / 2 ** 0.5
for _ in range(50):  # 50 "layers"
    V = M @ V
tf.norm(V, axis=0).numpy()
```

```{.python .input #linear-algebra-powers-of-a-matrix-1}
%%tab jax
M = jnp.array([[1.0, 0.1], [0.1, 1.0]])
# The eigenvectors (1, 1) and (-1, 1) of M, as columns of length 1
V = jnp.array([[1.0, -1.0], [1.0, 1.0]]) / 2 ** 0.5
for _ in range(50):  # 50 "layers"
    V = M @ V
jnp.linalg.norm(V, axis=0)
```

网络的权重矩阵并不对称，多数甚至不是方阵。特征值还能告诉我们这样的矩阵把一个向量拉伸多少吗？不能。$\mathbf{A} = \left[\begin{smallmatrix} 0 & 2 \\ 0 & 0 \end{smallmatrix}\right]$ 的两个特征值都是 $0$，且 $\mathbf{A}^2 = \mathbf{0}$，但 $\mathbf{A}$ 把 $\mathbf{e}_2$ 映到 $2\mathbf{e}_1$，长度翻倍。由于 $\|\mathbf{A}\mathbf{x}\|_2^2 = \mathbf{x}^\top\mathbf{A}^\top\mathbf{A}\mathbf{x}$，拉伸由对称矩阵 $\mathbf{A}^\top\mathbf{A}$ 决定。其特征值的平方根 $\sigma_i = \sqrt{\lambda_i(\mathbf{A}^\top\mathbf{A})}$ 就是 $\mathbf{A}$ 的*奇异值*，它们对任何矩阵都存在，无论是否方阵。我们对 $\mathbf{S}$ 和 $\mathbf{A}$ 分别计算：

```{.python .input #linear-algebra-eigenvectors-and-eigenvalues-1}
%%tab mxnet
A = mnp.array([[0.0, 2.0], [0.0, 0.0]])  # Both eigenvalues are 0
# The middle output of svd holds the singular values
(mnp.linalg.svd(S)[1], mnp.linalg.svd(A)[1],
 mnp.sqrt(mnp.linalg.eigvalsh(A.T @ A)), mnp.linalg.matrix_rank(A))
```

```{.python .input #linear-algebra-eigenvectors-and-eigenvalues-1}
%%tab pytorch
A = torch.tensor([[0.0, 2.0], [0.0, 0.0]])  # Both eigenvalues are 0
svdvals = torch.linalg.svdvals
(svdvals(S), svdvals(A), torch.linalg.eigvalsh(A.T @ A).sqrt(),
 torch.linalg.matrix_rank(A))
```

```{.python .input #linear-algebra-eigenvectors-and-eigenvalues-1}
%%tab tensorflow
A = tf.constant([[0.0, 2.0], [0.0, 0.0]])  # Both eigenvalues are 0
svdvals = lambda M: tf.linalg.svd(M, compute_uv=False)
(svdvals(S), svdvals(A), tf.sqrt(tf.linalg.eigvalsh(tf.transpose(A) @ A)),
 tf.linalg.matrix_rank(A))
```

```{.python .input #linear-algebra-eigenvectors-and-eigenvalues-1}
%%tab jax
A = jnp.array([[0.0, 2.0], [0.0, 0.0]])  # Both eigenvalues are 0
(jnp.linalg.svdvals(S), jnp.linalg.svdvals(A),
 jnp.sqrt(jnp.linalg.eigvalsh(A.T @ A)), jnp.linalg.matrix_rank(A))
```

对对称的 $\mathbf{S}$，奇异值为 $3$ 和 $1$（在舍入误差内），即其特征值的绝对值：对对称矩阵，两种概念一致。对 $\mathbf{A}$，奇异值是 $2$ 和 $0$，而 $\mathbf{A}^\top\mathbf{A}$ 的特征值以升序给出同样的两个数。最大奇异值是任何矩阵的谱范数。非零奇异值的个数是它的*秩*，即乘法之后幸存的独立方向数，对 $\mathbf{A}$ 而言是 1。这两点都由奇异值分解得出（:numref:`sec_mdl-svd-low-rank`）。

除非每层的权重矩阵把向量长度的平均值保持在 $1$ 附近，否则激活值和梯度会随深度*爆炸*或*消失*（:numref:`sec_numerical_stability`）。

## Summary

线性代数以紧凑的方式表达整批模型：把 $256$ 张展平图像堆成 $\mathbf{X} \in \mathbb{R}^{256 \times 784}$，即可用 $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$ 一次算出全部 $2{,}560$ 个类别得分。归约沿指定的轴聚合（`keepdims=True` 把该轴保留为长度 $1$ 以便广播）。点积 $\mathbf{x}^\top\mathbf{y} = \sum_i x_i y_i$ 构成矩阵–向量积 $\mathbf{A}\mathbf{x}$ 和矩阵–矩阵积 $\mathbf{A}\mathbf{B}$（开销约 $2mkn$ FLOPs）。范数（$\ell_2$、$\ell_1$、$\ell_p$、Frobenius 与谱范数）度量向量和矩阵的大小，归一化的点积给出余弦相似度 $\cos\theta = \mathbf{x}^\top\mathbf{y}/(\|\mathbf{x}\|\|\mathbf{y}\|)$，而特征向量（$\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$）解释了为什么反复矩阵相乘会把分量按 $\lambda^k$ 缩放。对不对称的矩阵，奇异值度量拉伸程度，其中最大者即谱范数。

## Exercises

1. **Transposes and matrix products.** 证明下列代数恒等式：
    1. 证明矩阵乘积的转置会颠倒因子的顺序：只要 $\mathbf{A}\mathbf{B}$ 有定义，就有 $(\mathbf{A}\mathbf{B})^\top = \mathbf{B}^\top\mathbf{A}^\top$。（用 :eqref:`eq_matmul` 写出两边的 $(i, j)$ 条目。）
    1. 证明对*任意*矩形矩阵 $\mathbf{X} \in \mathbb{R}^{m \times n}$，乘积 $\mathbf{X}\mathbf{X}^\top$ 总是方阵且对称（$\mathbf{X}^\top\mathbf{X}$ 同理）。对我们的 $256 \times 784$ 图像小批次 $\mathbf{X}$，$\mathbf{X}\mathbf{X}^\top$ 的形状是什么？它的 $(i, j)$ 条目度量什么？

:begin_tab:`mxnet, pytorch, jax`
2. [code] **Predicting reduction and broadcasting shapes.** 在不运行任何代码的情况下，预测下列表达式对形状为 $(256, 1, 28, 28)$ 的 `images` 和形状为 $(256, 784)$ 的 `X` 的输出形状（或报错），然后用代码验证：
    1. `len(images)` 返回什么？`images.sum(axis=(2, 3))` 在 `keepdims=False` 与 `keepdims=True` 时的形状各是什么？哪一个能通过广播直接除 `images`？`images / images.sum(axis=(2, 3), keepdims=True)` 计算的是什么？
    1. 在我们的 $256 \times 784$ 矩阵 `X` 上求值 `X - X.mean(axis=1)` 会发生什么？`keepdims=True` 如何修复它？
    1. 现在假设小批次恰好包含 $n = 784$ 幅图像，`X` 是 $784 \times 784$ 的方阵。证明 `X - X.mean(axis=1)` *不抛出任何错误地*执行完毕。写出 `X - X.mean(axis=1)` 的条目 $(i, j)$ 实际上用 `X` 的哪些条目计算，并解释为什么方阵上的无声广播 bug 远比形状错误危险。
   :exlabel:`ex_linear-algebra-shape-prediction`
:end_tab:

:begin_tab:`tensorflow`
2. [code] **Predicting reduction and broadcasting shapes.** 在不运行任何代码的情况下，预测下列表达式对形状为 $(256, 1, 28, 28)$（先转成 `float32`）的 `images` 和形状为 $(256, 784)$ 的 `X` 的输出形状（或报错），然后用代码验证：
    1. `len(images)` 返回什么？`tf.reduce_sum(images, axis=(2, 3))` 在 `keepdims=False` 与 `keepdims=True` 时的形状各是什么？哪一个能通过广播直接除 `images`？`images / tf.reduce_sum(images, axis=(2, 3), keepdims=True)` 计算的是什么？
    1. 在我们的 $256 \times 784$ 矩阵 `X` 上求值 `X - tf.reduce_mean(X, axis=1)` 会发生什么？`keepdims=True` 如何修复它？
    1. 现在假设小批次恰好包含 $n = 784$ 幅图像，`X` 是 $784 \times 784$ 的方阵。证明 `X - tf.reduce_mean(X, axis=1)` *不抛出任何错误地*执行完毕。写出 `X - tf.reduce_mean(X, axis=1)` 的条目 $(i, j)$ 实际上用 `X` 的哪些条目计算，并解释为什么方阵上的无声广播 bug 远比形状错误危险。
   :exlabel:`ex_linear-algebra-shape-prediction`
:end_tab:

3. **How mutually obtuse can a set of vectors be?** 以下问题探讨 $k$ 个向量之间的两两点积能同时有多"负"。
    1. 平面中的三个向量 $\mathbf{u}, \mathbf{v}, \mathbf{w} \in \mathbb{R}^2$ 能否同时满足 $\mathbf{u}^\top\mathbf{v} < 0$、$\mathbf{v}^\top\mathbf{w} < 0$ 且 $\mathbf{u}^\top\mathbf{w} < 0$？给出一个具体的数值例子，或证明不存在。
    1. 设 $k \geq 2$ 个单位向量 $\mathbf{u}_1, \ldots, \mathbf{u}_k \in \mathbb{R}^d$（$d \geq k - 1$）对称地排列，使每个不同的对都有完全相同的点积：对所有 $i \neq j$，$\mathbf{u}_i^\top\mathbf{u}_j = c$。通过展开 $0 \leq \|\mathbf{u}_1 + \cdots + \mathbf{u}_k\|_2^2$，证明 $c \geq -\frac{1}{k - 1}$。当十分类器中的 $10$ 个单位长度类别模板彼此等角分开时，这个界对它们的两两余弦相似度意味着什么？

    *Adapted from MIT 18.06, [Problem Set 1](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/22297c2a6dcf06d82e93ee4af115e91a_MIT18_06S10_pset1_s10_soln.pdf), Section 1.2, Problem 28.*

1. [code] **Norms across multiple parameter tensors.** 本节介绍的向量范数例程同样可以作用于高阶张量。
    1. 在形状为 $(2, 3, 4)$ 的三维张量上用默认参数求向量范数，用文字说明它计算的是什么数学公式，并通过手动平方、求和、开方验证你的答案。
    1. 深度神经网络把可学习参数存放在一系列阶数和形状各异的权重与偏置张量中。在监控训练或裁剪梯度时（:numref:`sec_rnn-scratch`），我们常常需要把所有参数拼接成一个巨型向量后的全局 $\ell_2$ 范数。不展平、不拼接张量，用各张量的范数表示这个全局 $\ell_2$ 范数，并在形状为 $(3, 4)$、$(4,)$、$(2, 3, 5)$ 的三个张量上用代码验证你的公式。

1. **Associativity of matrix multiplication and computational cost.** 虽然矩阵乘法满足结合律，即数学上 $(\mathbf{A}\mathbf{B})\mathbf{C} = \mathbf{A}(\mathbf{B}\mathbf{C})$，但为矩阵乘积链加括号的顺序不同，其计算开销可能相差数量级。给定 $\mathbf{A} \in \mathbb{R}^{1000 \times 50000}$、$\mathbf{B} \in \mathbb{R}^{50000 \times 20}$、$\mathbf{C} \in \mathbb{R}^{20 \times 10000}$，分别计算 $(\mathbf{A}\mathbf{B})\mathbf{C}$ 与 $\mathbf{A}(\mathbf{B}\mathbf{C})$ 两种括号方式的总 FLOP 数以及中间乘积矩阵的条目数。两种求值顺序在算术工作量和中间内存上相差多少倍？

1. [code] **All-pairs Euclidean distance matrix without loops.** ● 给定 $\mathbb{R}^8$ 中的两组各 $50$ 个向量，按行堆叠为 $\mathbf{X} \in \mathbb{R}^{50 \times 8}$ 与 $\mathbf{Y} \in \mathbb{R}^{50 \times 8}$，我们希望不用 Python 循环计算 $50 \times 50$ 的平方欧氏距离矩阵 $\mathbf{D}$，其中 $D_{ij} = \|\mathbf{x}_i - \mathbf{y}_j\|_2^2$：
    1. 先用三维广播计算 $\mathbf{D}$：把 $\mathbf{X}$ 重塑为 $(50, 1, 8)$、$\mathbf{Y}$ 重塑为 $(1, 50, 8)$，相减、平方、沿最后一轴求和。其次，用二次展开 $\|\mathbf{x}_i - \mathbf{y}_j\|_2^2 = \|\mathbf{x}_i\|_2^2 + \|\mathbf{y}_j\|_2^2 - 2\mathbf{x}_i^\top\mathbf{y}_j$ 计算 $\mathbf{D}$，它只需要行范数归约、二维广播和一次矩阵乘法 $\mathbf{X}\mathbf{Y}^\top$。验证两个结果在浮点精度内一致。
    1. 当 $\mathbf{X}$ 和 $\mathbf{Y}$ 各含 $\mathbb{R}^{128}$ 中的 $10{,}000$ 个向量时，三维广播方法要比矩阵乘法方法多分配多少个中间浮点数？在大规模场景下你应使用哪种方法？
    1. 解释为什么当 $\mathbf{x}_i = \mathbf{y}_j$ 时，$\|\mathbf{x}_i\|_2^2 + \|\mathbf{y}_j\|_2^2 - 2\mathbf{x}_i^\top\mathbf{y}_j$ 的浮点舍入偶尔会产生微小的负数（如 $-10^{-7}$），并展示如何在开平方前对输出做钳位。

    *Adapted from Stanford CS231n, [Assignment 1](https://cs231n.github.io/assignments2026/assignment1/) ($k$-nearest-neighbor distances), and fast.ai, [Deep Learning from the Foundations](https://github.com/fastai/course-v3/blob/master/files/dl-2019/notes/notes-2-8.md), Lesson 8.*

1. [code] **Power iteration and convergence rate.** ● 在 $3 \times 3$ 对称矩阵

   $$\mathbf{A} = \begin{bmatrix} 1 & 2 & 3 \\ 2 & 0 & 4 \\ 3 & 4 & 5 \end{bmatrix}$$

   上实现归一化的幂迭代：从随机单位向量 $\mathbf{v}_0$ 出发，反复更新 $\mathbf{v}_{k+1} = \mathbf{A}\mathbf{v}_k / \|\mathbf{A}\mathbf{v}_k\|_2$。

    1. 记录相邻两次迭代之间的绝对余弦相似度 $|\mathbf{v}_k^\top \mathbf{v}_{k-1}|$ 超过 $0.999$ 的首个迭代轮数 $k$。把收敛后的向量 $\mathbf{v}_k` 与 `eigh(A)` 返回的主特征向量比较，并解释为什么两者可能相差一个整体符号 $\pm 1$。
    1. 每步度量 $\mathbf{v}_k$ 与真实主特征向量 $\mathbf{u}_{\max}$ 夹角的正弦 $\sin\theta_k = \sqrt{1 - (\mathbf{v}_k^\top \mathbf{u}_{\max})^2}$，并计算每步收缩比 $\sin\theta_{k+1} / \sin\theta_k$。利用 :eqref:`eq_matrix_power` 用 $\mathbf{A}$ 的特征值表示这个渐近比值，并用它解释为什么幂迭代这么快就收敛了。
    1. 现在在平移后的矩阵 $\mathbf{B} = \mathbf{A} - 9\mathbf{I}$ 上运行幂迭代。此时幂迭代收敛到 $\mathbf{A}$ 的哪个特征值和特征向量？相邻迭代 $\mathbf{v}_k$ 与 $\mathbf{v}_{k+1}$ 的符号发生了什么，为什么？

    *Adapted from MIT 18.06, [Problem Set 1](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/22297c2a6dcf06d82e93ee4af115e91a_MIT18_06S10_pset1_s10_soln.pdf), Section 2.1, Problems 29–30.*

:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/30)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/31)
:end_tab:

:begin_tab:`tensorflow`
[Discussions](https://d2l.discourse.group/t/196)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/17968)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §1.3]{.kicker}

Linear Algebra: The Computational Engine of Deep Learning<br>**张量与对称性 · 按轴归约 · 投影与矩阵乘积 · 范数 · 谱动力学**
:::
:::

::: {.slide title="Why Linear Algebra Powers Deep Learning"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **线性与非线性映射交替：** 每个全连接层、卷积层和注意力层都在**线性变换**（$\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$）与**非线性激活**之间交替。
- **从单个向量到硬件批次：** 把 $256$ 张展平的 Fashion-MNIST 图像堆成 $\mathbf{X} \in \mathbb{R}^{256 \times 784}$、把 $10$ 个类别模板排成 $\mathbf{W} \in \mathbb{R}^{784 \times 10}$，$256$ 次求值就作为**一次矩阵乘积**在 GPU Tensor Core 上运行。
- **形状与开销可预知：** 输出形状 $(256, 10)$ 与工作量（$2 \times 256 \times 784 \times 10 \approx 4.0 \times 10^6\text{ FLOPs}$）在执行前就已确定。
:::

::: {.col .fig .big}
@fig:linear-algebra-matmul
:::
:::
:::

::: {.slide title="Scalars, Vectors, and Dimensionality vs. Tensor Order"}
[基本构件]{.kicker}

::: {.cols .vc}
::: {.col}
- **标量（$x \in \mathbb{R}$）：** 形状为空 `()` 的零阶张量（如损失 $\mathcal{L}$ 或学习率 $\eta$）。
- **向量（$\mathbf{x} \in \mathbb{R}^d$）：** 形状为 `(d,)` 的一阶张量，数学上视为列向量 $\mathbf{x} = [x_1, \ldots, x_d]^\top$。
- **术语陷阱：** 向量的**维数** $d$ 是它沿轴 0 的长度（`len(x)`），而张量的**阶（秩）**是轴的个数（`ndim`）。一个 $784$ 维向量是一阶张量。

@linear-algebra-scalars
:::

::: {.col}
@linear-algebra-vectors-1

@linear-algebra-vectors-4
:::
:::
:::

::: {.slide title="Matrices, Transposition, and Symmetry"}
[二维表示]{.kicker}

::: {.cols .vc}
::: {.col}
- **设计矩阵（$\mathbf{X} \in \mathbb{R}^{n \times d}$）：** 每行 $i$ 存一个样本，每列 $j$ 存一个特征。
- **转置（$[\mathbf{A}^\top]_{ij} = a_{ji}$）：** 把条目沿主对角线反射，形状 $(m, n) \to (n, m)$。
- **对称（$\mathbf{S} = \mathbf{S}^\top$）：** 协方差 $\frac{1}{n}\mathbf{X}^\top\mathbf{X}$ 与 Hessian $\nabla^2 \mathcal{L}$。

@linear-algebra-matrices-2
:::

::: {.col .fig}
@fig:linear-algebra-transpose
:::
:::
:::

::: {.slide title="Higher-Order Tensors and Elementwise (Hadamard) Arithmetic"}
[张量与 Hadamard 积]{.kicker}

::: {.cols .vc}
::: {.col}
- **高阶张量：** 三维词元序列 `(B, T, d)` 与四维图像 `(256, 1, 28, 28)` 经 `reshape(256, -1)` 展开为二维矩阵。
- **Hadamard 积（$\mathbf{A} \odot \mathbf{B}$，`A * B`）：** 逐条目相乘 $[\mathbf{A} \odot \mathbf{B}]_{ij} = a_{ij} b_{ij}$，用于门控（LSTM、SwiGLU），区别于矩阵乘积 `A @ B`。

@linear-algebra-basic-properties-of-tensor-arithmetic-1
:::

::: {.col .fig}
@fig:linear-algebra-hadamard
:::
:::
:::

::: {.slide title="Axis Reductions: Collapsing Dimensions"}
[归约]{.kicker}

::: {.cols .vc}
::: {.col}
- 归约（`.sum()`、`.mean()`）沿选定的轴聚合条目，并**把该轴从形状中移除**：
  - **全部轴（`A.sum()`）：** 把 `(2, 3) -> ()` 折叠成标量。
  - **沿行方向（`axis=0`）：** $c_j = \sum_{i=1}^m a_{ij}$ 得到形状为 **`(3,)`** 的列和。
  - **跨列方向（`axis=1`）：** $r_i = \sum_{j=1}^n a_{ij}$ 得到形状为 **`(2,)`** 的行和。

@linear-algebra-reduction-2
:::

::: {.col .fig .big}
@fig:linear-algebra-reduce-axes
:::
:::
:::

::: {.slide title="Non-Reduction Sums (keepdims=True) and Broadcasting Normalization"}
[归约 + 广播]{.kicker}

::: {.cols .vc}
::: {.col}
- **为什么 `A / A.sum(axis=1)` 会失败：** 把 `(2, 3)` 除以 `(2,)` 时右对齐为 `(2, 3)` 对 `(1, 2)`——末尾维度 $3 \neq 2$ 冲突。
- **`keepdims=True` 保留长度 1 的轴（`(2, 1)`）：** 现在 `A / sum_A` 沿列广播，每一行之和为 $1$（**softmax**、**注意力**）。
- **对 $\mathbf{X} \in \mathbb{R}^{256 \times 784}$ 居中：** 逐像素均值（`axis=0`，`(784,)`）可直接广播；逐图像均值（`axis=1`，`(256, 1)`）需要 `keepdims=True`（**LayerNorm**）。
:::

::: {.col}
@linear-algebra-non-reduction-sum-1

@linear-algebra-non-reduction-sum-2
:::
:::
:::

::: {.slide title="The Dot Product: Weighted Sums and Geometric Projection"}
[内积]{.kicker}

::: {.cols .vc}
::: {.col}
- 给定 $\mathbf{x}, \mathbf{y} \in \mathbb{R}^d$，它们的**点积**（内积）对相应坐标的乘积求和：
  $$\mathbf{x}^\top \mathbf{y} = \langle \mathbf{x}, \mathbf{y} \rangle = \sum_{i=1}^{d} x_i y_i = \|\mathbf{x}\|_2 \|\mathbf{y}\|_2 \cos\theta$$
- **深度学习中的角色：** 单个神经元的预激活 $\mathbf{w}^\top \mathbf{x} + b$ 是一个带偏移的点积；当 $w_i \geq 0$ 且 $\sum_i w_i = 1$ 时，$\mathbf{w}^\top \mathbf{x}$ 计算的是凸加权平均。

@linear-algebra-dot-products-1
:::

::: {.col .fig}
@fig:linear-algebra-dot

@linear-algebra-dot-products-2
:::
:::
:::

::: {.slide title="Cosine Similarity and the Cauchy–Schwarz Inequality"}
[高维空间中的夹角]{.kicker}

::: {.cols .vc}
::: {.col}
- 除以欧氏长度即可在任意维度 $d$ 下定义**余弦相似度**：
  $$\cos\theta = \frac{\mathbf{x}^\top \mathbf{y}}{\|\mathbf{x}\|_2 \|\mathbf{y}\|_2} \in [-1, 1]$$
- **尺度不变性：** 改变亮度或嵌入的模长（`2 * x`）不改变 $\cos\theta$——这使它成为词元、图像与检索嵌入的主力相似度分数。
- **柯西–施瓦茨（$|\mathbf{x}^\top\mathbf{y}| \leq \|\mathbf{x}\|_2\|\mathbf{y}\|_2$）：** 对单位向量 $\mathbf{u}, \mathbf{v}$，直接由 $0 \leq \|\mathbf{u} \mp \mathbf{v}\|_2^2 = 2 \mp 2\mathbf{u}^\top\mathbf{v}$ 得出。
:::

::: {.col}
![](../img/mdl-prelim-cosine.svg){.nostretch width=100%}

@linear-algebra-dot-products-3
:::
:::
:::

::: {.slide title="Matrix–Vector Products: Linear Maps on Feature Spaces"}
[矩阵–向量积]{.kicker}

::: {.cols .vc}
::: {.col}
- 矩阵 $\mathbf{A} \in \mathbb{R}^{m \times n}$ 定义一个线性映射 $\mathbb{R}^n \to \mathbb{R}^m$，有两种互补的视角：
  1. **按行（$m$ 个并行的点积）：** $[\mathbf{A}\mathbf{x}]_i = \mathbf{a}_i^\top \mathbf{x}$ 把输入 $\mathbf{x}$ 投影到 $\mathbf{A}$ 的 $m$ 个行模板中的每一个上。
  2. **按列（基的组合）：** $\mathbf{A}\mathbf{x} = \sum_{j=1}^n x_j \mathbf{a}_{:,j}$ 构成 $\mathbf{A}$ 各列的线性组合，权重为 $\mathbf{x}$ 的坐标。

@linear-algebra-matrix-vector-products
:::

::: {.col .fig}
@fig:linear-algebra-matvec
:::
:::
:::

::: {.slide title="Geometric View: How Matrices Transform Space"}
[Linear Geometry]{.kicker}

![](../img/mdl-prelim-linear-maps.svg){.nostretch width=95% fig-align="center"}

- 因为 $\mathbf{A}\mathbf{e}_j` 取出 `$\mathbf{A}$ 的第 $j^\textrm{th}$ 列，各列显示了标准基向量 $\mathbf{e}_1, \mathbf{e}_2$ 落到了哪里：
  - **旋转、轴缩放与剪切**把虚线画的单位正方形变形为由 $\mathbf{A}\mathbf{e}_1$ 与 $\mathbf{A}\mathbf{e}_2$ 张成的平行四边形。
  - 在神经网络的各层之间，每个权重矩阵 $\mathbf{W}$ 对特征空间做旋转、拉伸与投影，使纠缠的类别变得线性可分。
:::

::: {.slide title="Matrix–Matrix Multiplication: Batching Linear Layers"}
[矩阵–矩阵积]{.kicker}

::: {.cols .vc}
::: {.col}
- 对 $\mathbf{A} \in \mathbb{R}^{m \times k}$ 与 $\mathbf{B} \in \mathbb{R}^{k \times n}$，$\mathbf{C} = \mathbf{A}\mathbf{B} \in \mathbb{R}^{m \times n}$（`A @ B`）计算 $mn$ 个长度为 $k$ 的点积：
  $$c_{ij} = \mathbf{a}_i^\top \mathbf{b}_{:,j} = \sum_{l=1}^{k} a_{il}\, b_{lj}$$
- **形状规则：** $(m, k) \times (k, n) \to (m, n)$——内层维度 $k$ 必须相等并在乘积中收缩掉。

@linear-algebra-matrix-matrix-multiplication
:::

::: {.col}
- **十分类器的批处理（$\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$）：** `(256, 784) @ (784, 10) + (10,) -> (256, 10)` 一次算出全部 $2{,}560$ 个 logit；沿轴 1 的 `argmax` 预测每幅图像的类别：

@linear-algebra-matrix-matrix-products-1
:::
:::
:::

::: {.slide title="Computational Complexity and Arithmetic Intensity of Matmul"}
[系统与 FLOPs]{.kicker}

::: {.cols .vc}
::: {.col}
- **FLOP 计数：** $(m, k) \times (k, n)$ 的乘法计算 $mn$ 个长度为 $k$ 的点积，开销**约 $2mkn\text{ FLOPs}$**。
- **$O(n^2)$ 字节 vs. $O(n^3)$ FLOPs：** 逐元素运算（$0.33\text{ FLOP/el}$）和单向量矩阵–向量积（$2\text{ FLOP/el}$）会被 HBM 带宽饿死。
- **为什么要批处理：** 把向量组成矩阵 $\mathbf{X}\mathbf{W}$ 会把算术强度提升到 $O(n)$（$n=4096$ 时 $2{,}730\text{ FLOP/el}$），把 GPU Tensor Core 喂满。
:::

::: {.col .fig .big}
@fig:linear-algebra-arithmetic-intensity
:::
:::
:::

::: {.slide title="Concept Check: Predicting Reduction, Broadcast, and Matmul Shapes"}
[检验理解]{.kicker}

给定形状为 `(256, 784)` 的展平小批次 `X` 与按行存储、形状为 `(10, 784)` 的权重矩阵 `W_T`：

1. 为什么 `X @ W_T` 会失败？哪个表达式能算出 `(256, 10)` 的 logit 矩阵？
2. `X.sum(axis=0)` 与 `X.sum(axis=1, keepdims=True)` 的形状各是什么？
3. 假设小批次恰好包含 $n = 784$ 幅图像，`X` 为方阵 `(784, 784)`。在*不使用* `keepdims=True` 的情况下求值 `X - X.mean(axis=1)` 会发生什么？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 内层维度 $784 \neq 10$ 不匹配；转置为 **`X @ W_T.T`** 后对齐为 `(256, 784) @ (784, 10) -> (256, 10)`。
2. `X.sum(axis=0)` 的形状是 **`(784,)`**（逐像素之和）；`X.sum(axis=1, keepdims=True)` 的形状是 **`(256, 1)`**（逐图像之和）。
3. **无声的广播 bug：** `X.mean(axis=1)` 的形状是 `(784,)`，右对齐为 `(1, 784)`，会把*图像 $j$ 的均值从每幅图像的第 $j$ 个像素*中减去，且不报错。
:::
:::

::: {.slide title="Vector and Matrix Norms: Measuring Magnitude"}
[范数]{.kicker}

::: {.cols .vc}
::: {.col}
- 每个范数 $\|\cdot\|$ 都满足 $\|\alpha\mathbf{x}\| = |\alpha|\|\mathbf{x}\|$、$\|\mathbf{x} + \mathbf{y}\| \leq \|\mathbf{x}\| + \|\mathbf{y}\|$，以及对 $\mathbf{x} \neq \mathbf{0}$ 有 $\|\mathbf{x}\| > 0$：
  - **欧氏（$\ell_2$）：** $\|\mathbf{x}\|_2 = \sqrt{\sum_i x_i^2}$（对 $(3, -4)$，$\|\mathbf{x}\|_2 = 5$）。
  - **曼哈顿（$\ell_1$）：** $\|\mathbf{x}\|_1 = \sum_i |x_i|$（对 $(3, -4)$，$\|\mathbf{x}\|_1 = 7$）。
  - **$\ell_p$ 与 Frobenius：** $\|\mathbf{x}\|_p = (\sum_i |x_i|^p)^{1/p}$，$\|\mathbf{A}\|_\textrm{F} = \sqrt{\sum_{i,j} a_{ij}^2}$。

@linear-algebra-norms-2
:::

::: {.col .fig}
@fig:linear-algebra-norms

@linear-algebra-norms-3
:::
:::
:::

::: {.slide title="Why Choice of Norm Matters: Outliers, Weight Decay, and Sparsity"}
[机器学习中的范数]{.kicker}

::: {.cols .vc}
::: {.col}
- **离群值（$\ell_2^2$ vs. $\ell_1$ 损失）：** 对 $\mathbf{r} = (1, -1, 1, -1, 10)$，单个离群值 $10$ 占 $\|\mathbf{r}\|_2^2$ 的 **$96\%$**（梯度斜率 $2r$），而只占 $\|\mathbf{r}\|_1$ 的 **$71\%$**（斜率有界于 $\pm 1$）。
- **权重衰减（$\frac{\lambda}{2}\|\mathbf{W}\|_\textrm{F}^2$）：** 圆润的 $\ell_2$ 球把权重平滑地缩向零。
- **稀疏性（$\lambda\|\mathbf{w}\|_1$）：** $\ell_1$ 菱形尖锐的轴角把无关权重推向**精确的零**。
:::

::: {.col .fig .big}
@fig:linear-algebra-norm-outliers-sparsity
:::
:::
:::

::: {.slide title="Eigendecomposition: Invariant Directions and the Spectral Theorem"}
[特征分解]{.kicker}

::: {.cols .vc}
::: {.col}
- 若 $\mathbf{A}\mathbf{v} = \lambda \mathbf{v} \Longrightarrow \mathbf{A}^k \mathbf{v} = \lambda^k \mathbf{v}$，则非零向量 $\mathbf{v}$ 是 $\mathbf{A} \in \mathbb{R}^{n \times n}$ 的**特征向量**，$\lambda$ 是**特征值**。
- **谱定理：** 每个实对称矩阵 $\mathbf{S} = \mathbf{S}^\top$ 都有 $n$ 个**实特征值**和一组**标准正交特征基**（`linalg.eigh`）。

@linear-algebra-eigenvalues-1
:::

::: {.col .fig}
![](../img/mdl-prelim-eigen.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="Power Iteration and the Spectral Norm"}
[重复矩阵相乘]{.kicker}

::: {.cols .vc}
::: {.col}
- 把任意输入 $\mathbf{x} = \sum_{i=1}^n c_i \mathbf{v}_i$ 在标准正交特征基上展开，可见重复相乘的演化规律：
  $$\mathbf{A}^k \mathbf{x} = \sum_{i=1}^n c_i \lambda_i^k \mathbf{v}_i$$
- **幂迭代：** 随着 $k$ 增大，$|\lambda_i|$ 最大的那项占主导——$\mathbf{A}^k\mathbf{x}$ 与主导特征向量对齐，其范数每步被拉伸 $\max_i |\lambda_i|$ 倍。
- 对对称的 $\mathbf{A}$，$\max_i |\lambda_i|$ 等于**谱范数** $\|\mathbf{A}\|_2 = \max_{\mathbf{x}\neq\mathbf{0}} \|\mathbf{A}\mathbf{x}\|_2 / \|\mathbf{x}\|_2$（最大拉伸倍数）。
:::

::: {.col}
@linear-algebra-eigenvalues-2
:::
:::
:::

::: {.slide title="Spectral Dynamics in Deep Networks: Exploding and Vanishing Signals"}
[为什么初始化与归一化至关重要]{.kicker}

::: {.cols .vc}
::: {.col}
- 跨 $L = 50$ 层，即使特征值只偏离 $10\%$（$\lambda_1 = 1.1$、$\lambda_2 = 0.9$），也会爆炸为 $1.1^{50} \approx \mathbf{117.4\times}$ 或消失为 $0.9^{50} \approx \mathbf{0.0052\times}$。
- 把每层的拉伸因子（其奇异值）保持在 $1$ 附近，正是 **Xavier/He 初始化**、**残差连接**与 **LayerNorm** 的动机。

@linear-algebra-powers-of-a-matrix-1
:::

::: {.col .fig}
@fig:linear-algebra-spectral-depth
:::
:::
:::

::: {.slide title="Summary: Linear Algebra Operations, Shapes, and Roles"}
[要点回顾]{.kicker}

| 运算 | 形式 | 形状规则 | FLOPs | 深度学习角色 |
| :--- | :--- | :--- | :--- | :--- |
| **Hadamard 积** | $\mathbf{A} \odot \mathbf{B}$（`A * B`） | $(m, n) \to (m, n)$ | $mn$ | LSTM、SwiGLU 的门控，掩码 |
| **按轴归约** | `sum(axis=1, keepdims=True)` | $(m, n) \to (m, 1)$ | $mn$ | softmax 归一化、LayerNorm |
| **点积与余弦** | $\mathbf{x}^\top\mathbf{y} = \|\mathbf{x}\|_2\|\mathbf{y}\|_2\cos\theta$ | $(d,), (d,) \to ()$ | $2d$ | 神经元 logit、query–key 相似度 |
| **矩阵–向量** | $\mathbf{A}\mathbf{x}$（`A @ x`） | $(m, n) \times (n,) \to (m,)$ | $2mn$ | 单样本线性映射 |
| **矩阵–矩阵** | $\mathbf{C} = \mathbf{X}\mathbf{W}$（`X @ W`） | $(n, k) \times (k, m) \to (n, m)$ | $2nkm$ | 批量全连接层与注意力层 |
| **范数（$\ell_2, \ell_1, \textrm{F}$）** | $\|\mathbf{x}\|_2, \|\mathbf{x}\|_1, \|\mathbf{W}\|_\textrm{F}$ | 任意张量 $\to ()$ | $2N$ | MSE/MAE 损失、权重衰减、梯度裁剪 |
| **Eigendecomposition** | $\mathbf{A}\mathbf{v} = \lambda\mathbf{v} \Rightarrow \mathbf{A}^k\mathbf{v} = \lambda^k\mathbf{v}$ | $(n, n) \to (\lambda_i, \mathbf{v}_i)$ | $O(n^3)$ | Exploding/vanishing signals, curvature |
:::
