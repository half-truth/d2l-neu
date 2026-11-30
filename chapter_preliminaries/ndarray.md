```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# Data Manipulation
:label:`sec_ndarray`

要在机器学习中做成任何事，我们需要一种在内存中高效存储和操作数据的方式。我们从 $n$ 维数组开始，它在深度学习中被称为*张量*（tensor）。

为了说明为什么专用的数组容器不可或缺，设想一个*小批次*（minibatch）：$256$ 张分辨率为 $28 \times 28$ 像素的灰度照片，共含 $256 \times 28 \times 28 = 200{,}704$ 个数。图像文件把每个像素存为 $\{0, \ldots, 255\}$ 中的整数，我们将其除以 $255$ 缩放到 $[0, 1]$。在纯 Python 中，三层嵌套循环会在解释器里执行 $200{,}704$ 次独立的标量除法；而在张量库中，单个表达式 `images / 255` 会分派到编译好的 C++ 或 CUDA 核函数，在 CPU 或 GPU 上并行地除以全部 $200{,}704$ 个数。纵观深度学习，我们总是整体操作张量，而不是在 Python 循环中逐个遍历标量元素。

在所有现代深度学习框架中，张量类都紧贴 NumPy 的 `ndarray` :cite:`Harris.Millman.Walt.ea.2020`，但有两项关键增强：

1. **硬件加速：** 框架张量可在 GPU 和专用 AI 加速器上执行，而 NumPy 只能运行在 CPU 上。
2. **自动微分：** 框架会跟踪张量上的计算，并通过反向传播自动计算梯度（:numref:`sec_autograd`）。

:begin_tab:`mxnet`
在 MXNet 中，张量类是 `ndarray`。我们将 MXNet 兼容 NumPy 的数组模块导入为 `mnp`（标准 NumPy 仍保留为 `np`），同时导入 `npx`（`numpy_extension`），并调用 `npx.set_np()` 来激活兼容 NumPy 的张量语义。
:end_tab:

:begin_tab:`pytorch`
在 PyTorch 中，张量类是 `torch.Tensor`。我们导入 PyTorch（`torch`）。
:end_tab:

:begin_tab:`tensorflow`
在 TensorFlow 中，张量类是 `tf.Tensor`。我们按惯例以别名 `tf` 导入 TensorFlow。
:end_tab:

:begin_tab:`jax`
在 JAX 中，张量类是 `jax.Array`。我们导入 `jax` 及其兼容 NumPy 的数组接口 `jax.numpy`（记作 `jnp`）。
:end_tab:

```{.python .input #ndarray-getting-started-1}
%%tab mxnet
from mxnet import np as mnp, npx
npx.set_np()
```

```{.python .input #ndarray-getting-started-1}
%%tab pytorch
import torch
```

```{.python .input #ndarray-getting-started-1}
%%tab tensorflow
import tensorflow as tf
```

```{.python .input #ndarray-getting-started-1}
%%tab jax
import random
import jax
from jax import numpy as jnp
```

## Tensor Creation

### Shape

A tensor arranges numerical values along one or more *axes*. A tensor with one axis is a *vector*, with two axes a *matrix*, and with $k > 2$ axes a $k^\textrm{th}$-*order tensor* (its number of axes is its *order*, exposed in code as `ndim`). Our running minibatch of grayscale images is a $4^\textrm{th}$-order tensor of shape $(256, 1, 28, 28)$: axis $0$ indexes the image in the batch, axis $1$ the color channel ($1$ for grayscale, $3$ for RGB), axis $2$ the vertical pixel row, and axis $3$ the horizontal pixel column.

Calling `arange(n)` creates a 1D vector of evenly spaced values from $0$ (included) to $n$ (excluded). Newly created tensors reside in main memory for CPU computation by default; here we request 32-bit floating-point values (`float32`):

:begin_tab:`tensorflow`
In TensorFlow, this function is named `tf.range`.
:end_tab:

```{.python .input #ndarray-getting-started-2}
%%tab mxnet
x = mnp.arange(12)
x
```

```{.python .input #ndarray-getting-started-2}
%%tab pytorch
x = torch.arange(12, dtype=torch.float32)
x
```

```{.python .input #ndarray-getting-started-2}
%%tab tensorflow
x = tf.range(12, dtype=tf.float32)
x
```

```{.python .input #ndarray-getting-started-2}
%%tab jax
x = jnp.arange(12, dtype=jnp.float32)
x
```

Each value in a tensor is an *element*. We can query the total number of elements in `x` (its *size*):

:begin_tab:`pytorch`
In PyTorch, the total element count is returned by `numel()`.
:end_tab:

```{.python .input #ndarray-getting-started-3}
%%tab mxnet, jax
x.size
```

```{.python .input #ndarray-getting-started-3}
%%tab pytorch
x.numel()
```

```{.python .input #ndarray-getting-started-3}
%%tab tensorflow
tf.size(x)
```

Next, we inspect the tensor's *shape* tuple via `x.shape`, which lists its length along each axis (here a 1-tuple `(12,)` for our 12-element vector):

```{.python .input #ndarray-getting-started-4}
x.shape
```

:numref:`fig_ndarray_shapes` illustrates tensors of orders $0$ through $3$. A single number (*scalar*) is a $0^\textrm{th}$-order tensor with empty shape `()`. For any tensor, the size equals the product of the lengths in its shape tuple ($256 \times 1 \times 28 \times 28 = 200{,}704$ for our image minibatch).

![具有零、一、二、三个轴的张量。形状（shape）列出每个轴的长度，大小（size）是这些长度的乘积：1、4、12 和 24 个元素。](../img/ndarray-rank-ladder.svg)
:label:`fig_ndarray_shapes`

### Data Types

每个张量都带有*数据类型*（`dtype`），指明每个元素的二进制表示。深度学习模型的大部分算术使用 32 位浮点（`float32`，每个元素 $4$ 字节，约 $7$ 位十进制精度）或 16 位格式（`float16` / `bfloat16`，每个元素 $2$ 字节；见 :numref:`sec_numerics`）。原始图像像素通常存为 8 位无符号整数（`uint8`，每像素 $1$ 字节，取值 $\{0, \ldots, 255\}$），因此我们这个 $200{,}704$ 像素的小批次按 `uint8` 存储占 $0.2\textrm{ MB}$，按 `float32` 占 $0.8\textrm{ MB}$。

:begin_tab:`mxnet`
MXNet 默认使用 `float32`；用 `x.astype('int32')` 进行类型转换。
:end_tab:

:begin_tab:`pytorch`
对整数参数，`torch.arange` 默认返回 `int64`；用 `x.to(torch.int32)` 进行类型转换。
:end_tab:

:begin_tab:`tensorflow`
对整数参数，`tf.range` 默认返回 `int32`；用 `tf.cast(x, tf.int32)` 进行类型转换。
:end_tab:

:begin_tab:`jax`
对整数参数，`jnp.arange` 默认返回 `int32`；用 `x.astype(jnp.int32)` 进行类型转换。
:end_tab:

### Initial Values

函数 `zeros` 和 `ones` 构造任意形状的、全为 $0$ 或全为 $1$ 的张量（常用作偏置或缓冲区）：

```{.python .input #ndarray-getting-started-6}
%%tab mxnet
mnp.zeros((2, 3, 4))
```

```{.python .input #ndarray-getting-started-6}
%%tab pytorch
torch.zeros((2, 3, 4))
```

```{.python .input #ndarray-getting-started-6}
%%tab tensorflow
tf.zeros((2, 3, 4))
```

```{.python .input #ndarray-getting-started-6}
%%tab jax
jnp.zeros((2, 3, 4))
```

神经网络权重通常通过从概率分布中独立采样各元素来初始化（:numref:`sec_numerical_stability`）。下面我们从标准高斯分布（均值 $0$，标准差 $1$）中抽取一个 $3 \times 4$ 矩阵：

```{.python .input #ndarray-getting-started-8}
%%tab mxnet
mnp.random.normal(0, 1, size=(3, 4))
```

```{.python .input #ndarray-getting-started-8}
%%tab pytorch
torch.randn(3, 4)
```

```{.python .input #ndarray-getting-started-8}
%%tab tensorflow
tf.random.normal(shape=[3, 4])
```

```{.python .input #ndarray-getting-started-8}
%%tab jax
# A key determines the sample: the same key always gives the same numbers
key = jax.random.key(random.getrandbits(32))  # A new seed on each run
jax.random.normal(key, (3, 4))
```

计算机生成的随机数是*伪随机的*：它们由确定性算法从一个整数*种子*（seed）计算而来，因此从同一种子重新开始会得到完全相同的序列（下例中 `a` 与 `c` 相同，而 `b` 不同）：

:begin_tab:`mxnet`
MXNet 通过 `mnp.random.seed` 重置其全局生成器。
:end_tab:

:begin_tab:`pytorch`
PyTorch 通过 `torch.manual_seed` 重置其全局生成器。
:end_tab:

:begin_tab:`tensorflow`
TensorFlow 通过 `tf.random.set_seed` 重置其全局生成器。
:end_tab:

:begin_tab:`jax`
JAX 是纯函数式的，没有全局随机状态：每个随机函数都显式接受一个 PRNG *密钥*（key），而 `jax.random.split` 会确定性地派生出新的独立子密钥。下例中 `c` 复用了 `key_a`，因此它重复了 `a`。
:end_tab:

```{.python .input #ndarray-initial-values-1}
%%tab mxnet
mnp.random.seed(42)
a = mnp.random.normal(size=3)
b = mnp.random.normal(size=3)  # The generator has moved on
mnp.random.seed(42)
c = mnp.random.normal(size=3)  # Same seed: c repeats a
a, b, c
```

```{.python .input #ndarray-initial-values-1}
%%tab pytorch
torch.manual_seed(42)
a = torch.randn(3)
b = torch.randn(3)  # The generator has moved on
torch.manual_seed(42)
c = torch.randn(3)  # Same seed: c repeats a
a, b, c
```

```{.python .input #ndarray-initial-values-1}
%%tab tensorflow
tf.random.set_seed(42)
a = tf.random.normal([3])
b = tf.random.normal([3])  # The generator has moved on
tf.random.set_seed(42)
c = tf.random.normal([3])  # Same seed: c repeats a
print(a, b, c, sep='\n')
```

```{.python .input #ndarray-initial-values-1}
%%tab jax
key_a, key_b = jax.random.split(jax.random.key(42))
a = jax.random.normal(key_a, (3,))
b = jax.random.normal(key_b, (3,))  # A different key
c = jax.random.normal(key_a, (3,))  # Same key: c repeats a
a, b, c
```

当我们事先知道一个小张量的精确取值时，可以直接从嵌套的 Python 列表构造它（下例创建一个 $3 \times 4$ 矩阵：外层列表给出三行，每个内层列表提供四列）：

```{.python .input #ndarray-getting-started-9}
%%tab mxnet
mnp.array([[2, 1, 4, 3], [1, 2, 3, 4], [4, 3, 2, 1]])
```

```{.python .input #ndarray-getting-started-9}
%%tab pytorch
torch.tensor([[2, 1, 4, 3], [1, 2, 3, 4], [4, 3, 2, 1]])
```

```{.python .input #ndarray-getting-started-9}
%%tab tensorflow
tf.constant([[2, 1, 4, 3], [1, 2, 3, 4], [4, 3, 2, 1]])
```

```{.python .input #ndarray-getting-started-9}
%%tab jax
jnp.array([[2, 1, 4, 3], [1, 2, 3, 4], [4, 3, 2, 1]])
```

最后，我们构造贯穿全节的合成小批次 `images`：形状为 `(256, 1, 28, 28)`、类型为 `uint8`，填充 $\{0, \ldots, 255\}$ 中的随机整数：

```{.python .input #ndarray-initial-values-2}
%%tab mxnet
# 256 grayscale images of 28 x 28 pixels, each pixel an integer in [0, 255]
images = mnp.random.randint(0, 256, size=(256, 1, 28, 28)).astype('uint8')
images.shape, images.dtype
```

```{.python .input #ndarray-initial-values-2}
%%tab pytorch
# 256 grayscale images of 28 x 28 pixels, each pixel an integer in [0, 255]
images = torch.randint(0, 256, (256, 1, 28, 28), dtype=torch.uint8)
images.shape, images.dtype
```

```{.python .input #ndarray-initial-values-2}
%%tab tensorflow
# 256 grayscale images of 28 x 28 pixels, each pixel an integer in [0, 255];
# TensorFlow draws random integers as int32 or int64, so we cast them
images = tf.random.uniform((256, 1, 28, 28), maxval=256, dtype=tf.int32)
images = tf.cast(images, tf.uint8)
images.shape, images.dtype
```

```{.python .input #ndarray-initial-values-2}
%%tab jax
# 256 grayscale images of 28 x 28 pixels, each pixel an integer in [0, 255]
key, subkey = jax.random.split(key)
images = jax.random.randint(subkey, (256, 1, 28, 28), 0, 256,
                            dtype=jnp.uint8)
images.shape, images.dtype
```

## Reshaping and Indexing

### Reshaping

调用 `reshape` 会重新配置张量的各个轴，同时保持元素总数和内存中的行主序不变（:numref:`fig_ndarray_reshape`）。这里我们把 12 元素的向量 `x` 重塑为 $3 \times 4$ 矩阵 `X`：

![将 12 个元素的向量重塑为 $3 \times 4$ 矩阵。元素保持原有顺序，逐行填入矩阵。](../img/ndarray-reshape.svg)
:label:`fig_ndarray_reshape`

```{.python .input #ndarray-getting-started-5}
%%tab mxnet, pytorch, jax
X = x.reshape(3, 4)
X
```

```{.python .input #ndarray-getting-started-5}
%%tab tensorflow
X = tf.reshape(x, (3, 4))
X
```

由于总大小固定，把某一维传成 `-1` 可让框架自动推断其长度；例如，我们可以把形状为 $(256, 1, 28, 28)$ 的图像小批次展平成 $(256, 784)$ 矩阵，每行一幅图像：

:begin_tab:`tensorflow`
在 TensorFlow 中，`reshape` 是函数 `tf.reshape(x, (-1, 4))`。
:end_tab:

```{.python .input #ndarray-reshaping-1}
%%tab mxnet, pytorch, jax
images.reshape(256, -1).shape
```

```{.python .input #ndarray-reshaping-1}
%%tab tensorflow
tf.reshape(images, (256, -1)).shape
```

用 `None` 索引会在该位置插入一个长度为 $1$ 的新单例轴，而 `squeeze` 则移除长度为 $1$ 的轴：

:begin_tab:`pytorch`
在 PyTorch 中，`image.unsqueeze(0)` 同样能在位置 `0` 处插入一个单例轴。
:end_tab:

:begin_tab:`tensorflow`
在 TensorFlow 中，`squeeze` 写作 `tf.squeeze`。
:end_tab:

```{.python .input #ndarray-reshaping-2}
%%tab mxnet, pytorch, jax
image = images[0]
image[None].shape, image.squeeze(0).shape
```

```{.python .input #ndarray-reshaping-2}
%%tab tensorflow
image = images[0]
image[None].shape, tf.squeeze(image, 0).shape
```

重塑会保持元素的先后顺序，只是重新分组，因此它永远无法交换两个轴。有些库要求图像小批次的通道轴在最后，即 $(256, 28, 28, 1)$。要从我们的 $(256, 1, 28, 28)$ 小批次得到它，意味着把轴 $1$ 移到末尾。这是一种*转置*（transpose）：我们按新顺序列出原有的轴，这里是 $(0, 2, 3, 1)$。矩阵只有一种这样的重排——行列交换，写作 `X.T`。我们把它与同形状的重塑对比：

:begin_tab:`pytorch`
在 PyTorch 中，重排所有轴的方法叫 `permute`；`transpose(i, j)` 只交换 `i`、`j` 两个轴。
:end_tab:

:begin_tab:`tensorflow`
在 TensorFlow 中，`tf.transpose(x, perm)` 以 `perm` 给出轴的新顺序，`tf.transpose(X)` 等价于 `X.T`。
:end_tab:

```{.python .input #ndarray-reshaping-3}
%%tab mxnet, jax
images.transpose(0, 2, 3, 1).shape, X.reshape(4, 3), X.T
```

```{.python .input #ndarray-reshaping-3}
%%tab pytorch
images.permute(0, 2, 3, 1).shape, X.reshape(4, 3), X.T
```

```{.python .input #ndarray-reshaping-3}
%%tab tensorflow
tf.transpose(images, (0, 2, 3, 1)).shape, tf.reshape(X, (4, 3)), tf.transpose(X)
```

两个矩阵都是 $4 \times 3$，但重塑的结果仍按行依次读作 $0, 1, 2, \ldots$，而转置把 `X` 的行变成了列。由于形状一致，把该写转置的地方写成重塑不会报错——它只是把正确的数字送到了错误的位置上，交给下一层。

### Indexing and Slicing

元素和子张量通过从 $0$ 开始的整数索引（负索引从末尾倒数）和半开区间切片 `start:stop`（含 `start`，不含 `stop`）访问，多个轴之间用逗号分隔：

```{.python .input #ndarray-indexing-and-slicing-1}
X[-1], X[1:3]
```

注意形状上的差别（:numref:`fig_ndarray_index`）：整数索引（`X[-1]`）会压缩该轴，返回形状为 `(4,)` 的向量；而切片（`X[1:3]`）保留该轴，返回形状为 `(2, 4)` 的矩阵。

![对 $3 \times 4$ 矩阵进行索引。整数索引 `X[-1]` 选取最后一行并移除轴 0，留下形状 $(4,)$。切片 `X[1:3]` 选取第 1、2 行并保留轴 0，留下形状 $(2, 4)$。](../img/ndarray-index-read.svg)
:label:`fig_ndarray_index`

在形状为 $(256, 1, 28, 28)$ 的图像小批次上，`images[0]` 取出第一幅图像 $(1, 28, 28)$，`images[:32]` 切出前 $32$ 幅图像 $(32, 1, 28, 28)$，而 `images[:, 0, 14, 14]` 提取全部 $256$ 幅图像的中心像素 $(256,)$：

```{.python .input #ndarray-indexing-and-slicing-4}
images[0].shape, images[:32].shape, images[:, 0, 14, 14].shape
```

我们还可以用*整数索引张量*（*gather*）来索引张量：传入两个一维整数张量 `rows = (0, 1, 2)` 和 `cols = (3, 0, 2)`，即可选出 `(0, 3)`、`(1, 0)` 和 `(2, 2)` 三处元素：

:begin_tab:`tensorflow`
在 TensorFlow 中，`tf.gather(X, cols, batch_dims=1)` 从 `X` 的第 `i` 行收集第 `cols[i]` 个元素：
:end_tab:

```{.python .input #ndarray-indexing-and-slicing-5}
%%tab mxnet
rows, cols = mnp.arange(3), mnp.array([3, 0, 2])
X[rows, cols]
```

```{.python .input #ndarray-indexing-and-slicing-5}
%%tab pytorch
rows, cols = torch.arange(3), torch.tensor([3, 0, 2])
X[rows, cols]
```

```{.python .input #ndarray-indexing-and-slicing-5}
%%tab tensorflow
cols = tf.constant([3, 0, 2])
tf.gather(X, cols, batch_dims=1)
```

```{.python .input #ndarray-indexing-and-slicing-5}
%%tab jax
rows, cols = jnp.arange(3), jnp.array([3, 0, 2])
X[rows, cols]
```

类似地，逐元素比较会生成由 `True`/`False` 组成的*布尔掩码*（可用 `&`、`|`、`~` 组合）。用 `X[mask]` 索引会把 `mask` 为 `True` 的所有条目提取成一个展平的一维向量：

:begin_tab:`jax`
由于 `X[mask]` 的输出长度依赖于数据，布尔掩码索引只能在急切（eager）模式下使用；在 `jax.jit` 编译的函数内，请使用 `jnp.where`。
:end_tab:

```{.python .input #ndarray-indexing-and-slicing-6}
mask = (X > 2) & (X < 8)
X[mask]
```

如果我们想保留 `X` 的 $3 \times 4$ 形状，`where(mask, X, 0)` 会在 `mask` 为 `True` 处选取 `X` 的值，其余位置全部填 `0`：

```{.python .input #ndarray-indexing-and-slicing-7}
%%tab mxnet
mnp.where(mask, X, 0)
```

```{.python .input #ndarray-indexing-and-slicing-7}
%%tab pytorch
torch.where(mask, X, 0)
```

```{.python .input #ndarray-indexing-and-slicing-7}
%%tab tensorflow
tf.where(mask, X, 0)
```

```{.python .input #ndarray-indexing-and-slicing-7}
%%tab jax
jnp.where(mask, X, 0)
```

:numref:`fig_ndarray_gather_mask` 把这三种选取方式放在一起对比。它们的差别在于返回的形状：索引张量每行给出一个条目，掩码给出长度依赖于数据的向量，而 `where` 给出与 `X` 同形的张量。

![从 $3 \times 4$ 矩阵 `X` 中选取元素。(a) 索引张量 `rows = (0, 1, 2)` 与 `cols = (3, 0, 2)` 从每行各选一个条目。(b) 掩码 `(X > 2) & (X < 8)` 把 $2$ 到 $8$ 之间的五个条目提取为向量，而 `where` 保持 `X` 的形状、其余位置写 $0$。](../img/ndarray-gather-mask.svg)
:label:`fig_ndarray_gather_mask`

### Writing Elements

张量能否被就地覆写取决于框架的设计：

:begin_tab:`mxnet`
MXNet 张量是*可变的*：`X[i, j] = val` 会就地覆写内存。我们把 `17` 赋给 `X[1, 2]`（展平索引 $6$），然后查看 `X` 和 `x`：
:end_tab:

:begin_tab:`pytorch`
PyTorch 张量是*可变的*：`X[i, j] = val` 会就地覆写内存。而且 `reshape` 返回的是共享原缓冲区的零拷贝*视图*，因此修改 `X` 也会修改 `x`。我们把 `17` 赋给 `X[1, 2]`（展平索引 $6$），然后查看 `X` 和 `x`：
:end_tab:

:begin_tab:`tensorflow`
TensorFlow 张量是*不可变的*。可学习参数保存在可变的 `tf.Variable` 容器中，通过 `.assign()` 更新：
:end_tab:

:begin_tab:`jax`
JAX 数组是*不可变的*。JAX 提供函数式更新 `X.at[1, 2].set(17)`，返回新数组而 `X` 保持不变：
:end_tab:

```{.python .input #ndarray-indexing-and-slicing-2}
%%tab mxnet, pytorch
X[1, 2] = 17
X, x
```

```{.python .input #ndarray-indexing-and-slicing-2}
%%tab tensorflow
X_var = tf.Variable(X)
X_var[1, 2].assign(17)
X_var
```

```{.python .input #ndarray-indexing-and-slicing-2}
%%tab jax
X_new = X.at[1, 2].set(17)  # X is unchanged
X_new
```

:begin_tab:`mxnet`
在 MXNet 中，`x[6]` 仍是 `6.0`，因为 `reshape` 分配了一份拷贝。
:end_tab:

:begin_tab:`pytorch`
在 PyTorch 中，`x[6]` 变成了 `17.`，因为 `reshape` 返回了与 `x` 共享存储的视图。
:end_tab:

在赋值号左侧使用切片可以一次给整个区块赋值：

```{.python .input #ndarray-indexing-and-slicing-3}
%%tab mxnet, pytorch
X[:2, :] = 12
X
```

```{.python .input #ndarray-indexing-and-slicing-3}
%%tab tensorflow
X_var[:2, :].assign(12)
X_var
```

```{.python .input #ndarray-indexing-and-slicing-3}
%%tab jax
X_new = X_new.at[:2, :].set(12)
X_new
```

## Operations

### Elementwise Operations

标准的二元算术运算符（`+`、`-`、`*`、`/`、`**`）把标量算术提升为对两个同形张量 `x` 与 `y` 的每一对对应元素独立执行：

```{.python .input #ndarray-operations-2}
%%tab mxnet
x = mnp.array([1.0, 2, 4, 8])
y = mnp.array([2.0, 2, 2, 2])
x + y, x - y, x * y, x / y, x ** y
```

```{.python .input #ndarray-operations-2}
%%tab pytorch
x = torch.tensor([1.0, 2, 4, 8])
y = torch.tensor([2.0, 2, 2, 2])
x + y, x - y, x * y, x / y, x ** y
```

```{.python .input #ndarray-operations-2}
%%tab tensorflow
x = tf.constant([1.0, 2, 4, 8])
y = tf.constant([2.0, 2, 2, 2])
x + y, x - y, x * y, x / y, x ** y
```

```{.python .input #ndarray-operations-2}
%%tab jax
x = jnp.array([1.0, 2, 4, 8])
y = jnp.array([2.0, 2, 2, 2])
x + y, x - y, x * y, x / y, x ** y
```

诸如 `exp` 之类的一元数学函数同样是逐元素作用的，为 `x` 的每个条目计算 $e^{x_i}$：

```{.python .input #ndarray-operations-1}
%%tab mxnet
mnp.exp(x)
```

```{.python .input #ndarray-operations-1}
%%tab pytorch
torch.exp(x)
```

```{.python .input #ndarray-operations-1}
%%tab tensorflow
tf.exp(x)
```

```{.python .input #ndarray-operations-1}
%%tab jax
jnp.exp(x)
```

把 `uint8` 小批次 `images` 除以 `255`，可一次性重新缩放全部 $200{,}704$ 个像素，并把结果提升为 `float32`：

```{.python .input #ndarray-elementwise-operations-1}
scaled = images / 255
print(scaled.dtype, images[0, 0, 0, :4], scaled[0, 0, 0, :4], sep='\n')
```

诸如 `x == y` 之类的关系运算符同样逐元素作用，返回一个布尔张量，在 `x` 与 `y` 相等的位置为 `True`（本例中只有索引 $1$，两者都等于 `2.0`）：

```{.python .input #ndarray-operations-4}
x == y
```

用 `sum()` 对张量求和会把所有条目折叠成单个标量（对 `x` 而言即 $1 + 2 + 4 + 8 = 15$）；由于 `True` 计为 $1$、`False` 计为 $0$，对布尔掩码求和 `(x == y).sum()` 即可统计有多少个条目相等：

:begin_tab:`tensorflow`
在 TensorFlow 中使用 `tf.reduce_sum`（先用 `tf.cast` 把布尔值转成数值）。
:end_tab:

```{.python .input #ndarray-operations-5}
%%tab mxnet, pytorch, jax
x.sum(), (x == y).sum()
```

```{.python .input #ndarray-operations-5}
%%tab tensorflow
tf.reduce_sum(x), tf.reduce_sum(tf.cast(x == y, tf.int32))
```

### Broadcasting
:label:`subsec_broadcasting`

很多时候我们组合的是*不同*形状的张量，例如把一个 4 元素的偏置向量 `v` 加到 $3 \times 4$ 矩阵 `X` 的每一行上：

```{.python .input #ndarray-broadcasting-4}
%%tab mxnet
X = mnp.arange(12).reshape(3, 4)
v = mnp.array([100.0, 200, 300, 400])
X + v
```

```{.python .input #ndarray-broadcasting-4}
%%tab pytorch
X = torch.arange(12, dtype=torch.float32).reshape(3, 4)
v = torch.tensor([100.0, 200, 300, 400])
X + v
```

```{.python .input #ndarray-broadcasting-4}
%%tab tensorflow
X = tf.reshape(tf.range(12, dtype=tf.float32), (3, 4))
v = tf.constant([100.0, 200, 300, 400])
X + v
```

```{.python .input #ndarray-broadcasting-4}
%%tab jax
X = jnp.arange(12, dtype=jnp.float32).reshape(3, 4)
v = jnp.array([100.0, 200, 300, 400])
X + v
```

张量库并不生成物理副本，而是执行两步式的*广播*（broadcasting）规则：

1. **从右对齐形状：** 在低阶张量形状元组的左侧补 $1$，直到两个形状长度相同。对齐后的两个维度若相等、或其中之一为 $1$，则兼容。
2. **拉伸单例轴：** 把任何长度为 $1$ 的轴虚拟地复制到另一张量对应的长度 $k > 1$，不实际拷贝内存，然后执行逐元素运算。

为了同时观察两个张量被拉伸的过程（:numref:`fig_ndarray_broadcasting`），我们来构造一个 $3 \times 1$ 列向量 `a` 和一个 $1 \times 2$ 行向量 `b`：

![广播会拉伸长度为 1 的轴。形状为 $(3, 1)$ 的列向量 `a` 和形状为 $(1, 2)$ 的行向量 `b` 都被扩展为 $(3, 2)$（虚线表示虚拟拷贝）之后，才执行逐元素加法。](../img/ndarray-broadcasting.svg)
:label:`fig_ndarray_broadcasting`

```{.python .input #ndarray-broadcasting-1}
%%tab mxnet
a = mnp.arange(3).reshape(3, 1)
b = mnp.arange(2).reshape(1, 2)
a, b
```

```{.python .input #ndarray-broadcasting-1}
%%tab pytorch
a = torch.arange(3).reshape(3, 1)
b = torch.arange(2).reshape(1, 2)
a, b
```

```{.python .input #ndarray-broadcasting-1}
%%tab tensorflow
a = tf.reshape(tf.range(3), (3, 1))
b = tf.reshape(tf.range(2), (1, 2))
a, b
```

```{.python .input #ndarray-broadcasting-1}
%%tab jax
a = jnp.arange(3).reshape(3, 1)
b = jnp.arange(2).reshape(1, 2)
a, b
```

计算 `a + b` 时，`a` 被虚拟复制到两列、`b` 被虚拟复制到三行，得到由所有两两之和 $a_{i0} + b_{0j}$ 组成的 $3 \times 2$ 矩阵：

```{.python .input #ndarray-broadcasting-2}
a + b
```

如果任意一对对齐后的维度不同、且都不为 $1$（例如 `(3, 2)` 与 `(2, 3)`），广播会抛出错误：

:begin_tab:`mxnet`
我们打印 MXNet 异常信息的最后一行摘要：
:end_tab:

:begin_tab:`tensorflow`
我们打印异常类的名字：
:end_tab:

```{.python .input #ndarray-broadcasting-3}
%%tab mxnet
try:
    mnp.ones((3, 2)) + mnp.ones((2, 3))
except Exception as e:
    print(str(e).splitlines()[-1].rsplit(': ', 1)[-1])
```

```{.python .input #ndarray-broadcasting-3}
%%tab pytorch
try:
    torch.ones((3, 2)) + torch.ones((2, 3))
except Exception as e:
    print(e)
```

```{.python .input #ndarray-broadcasting-3}
%%tab tensorflow
try:
    tf.ones((3, 2)) + tf.ones((2, 3))
except Exception as e:
    print(type(e).__name__)
```

```{.python .input #ndarray-broadcasting-3}
%%tab jax
try:
    jnp.ones((3, 2)) + jnp.ones((2, 3))
except Exception as e:
    print(e)
```

因此，从形状为 $(256, 1, 28, 28)$ 的 `images` 中减去一张 $(28, 28)$ 的均值图像会顺利地按 $(1, 1, 28, 28)$ 广播；而把形状为 $(256,)$ 的逐图像向量加到展平后的 $(256, 784)$ 图像上则会失败，除非先把它重塑为列 $(256, 1)$。

报错还算是幸运的结果。把形状为 $(3,)$ 的标签从形状为 $(3, 1)$ 的预测中减去，在同一规则下是合法的，但它返回一个 $3 \times 3$ 的两两之差矩阵，而我们想要的是三个误差（:numref:`fig_ndarray_broadcast_bug`）。对那个矩阵取平均仍然是一个单一的数，所以在模型学不到东西之前，一切看起来都正常。

![没有报错的广播。(a) 形状为 $(3, 1)$ 的预测 `y_hat` 减去形状为 $(3,)$ 的标签 `y`，给出全部九个两两之差；只有对角线（实线）才是我们想要的三个误差。(b) 把 `y` 重塑为 $(3, 1)$ 后，同样的减法只返回那三个误差。](../img/ndarray-broadcast-bug.svg)
:label:`fig_ndarray_broadcast_bug`

### Concatenation

`concatenate`（或 `cat` / `concat`）沿*已有*的轴把张量首尾相接（其余各轴的长度必须一致）：把两个 $3 \times 4$ 矩阵 `X` 和 `Y` 沿 `axis=0` 连接，会把它们的行堆叠成 `(6, 4)`；而 `axis=1` 则把它们的列连接成 `(3, 8)`：

```{.python .input #ndarray-operations-3}
%%tab mxnet
X = mnp.arange(12).reshape(3, 4)
Y = mnp.array([[2, 1, 4, 3], [1, 2, 3, 4], [4, 3, 2, 1]])
mnp.concatenate([X, Y], axis=0), mnp.concatenate([X, Y], axis=1)
```

```{.python .input #ndarray-operations-3}
%%tab pytorch
X = torch.arange(12, dtype=torch.float32).reshape(3, 4)
Y = torch.tensor([[2.0, 1, 4, 3], [1, 2, 3, 4], [4, 3, 2, 1]])
torch.cat((X, Y), dim=0), torch.cat((X, Y), dim=1)
```

```{.python .input #ndarray-operations-3}
%%tab tensorflow
X = tf.reshape(tf.range(12, dtype=tf.float32), (3, 4))
Y = tf.constant([[2.0, 1, 4, 3], [1, 2, 3, 4], [4, 3, 2, 1]])
tf.concat([X, Y], axis=0), tf.concat([X, Y], axis=1)
```

```{.python .input #ndarray-operations-3}
%%tab jax
X = jnp.arange(12, dtype=jnp.float32).reshape(3, 4)
Y = jnp.array([[2.0, 1, 4, 3], [1, 2, 3, 4], [4, 3, 2, 1]])
jnp.concatenate((X, Y), axis=0), jnp.concatenate((X, Y), axis=1)
```

与之相对，`stack` 沿一条*新*轴连接同形张量：默认（`axis=0`）把 `X` 和 `Y` 打包成形状为 `(2, 3, 4)` 的三阶张量，而沿 `axis=2` 堆叠时得到 `(3, 4, 2)`：

```{.python .input #ndarray-concatenation-1}
%%tab mxnet
mnp.stack([X, Y]).shape, mnp.stack([X, Y], axis=2).shape
```

```{.python .input #ndarray-concatenation-1}
%%tab pytorch
torch.stack((X, Y)).shape, torch.stack((X, Y), dim=2).shape
```

```{.python .input #ndarray-concatenation-1}
%%tab tensorflow
tf.stack([X, Y]).shape, tf.stack([X, Y], axis=2).shape
```

```{.python .input #ndarray-concatenation-1}
%%tab jax
jnp.stack((X, Y)).shape, jnp.stack((X, Y), axis=2).shape
```

## Memory and Conversion

### Allocation and In-Place Updates
:label:`subsec_saving_memory`

像 `Y = Y + X` 这样的标准表达式会分配一个新缓冲区，并把 `Y` 重新绑定到新地址，用 Python 的 `id()` 即可验证：

```{.python .input #ndarray-saving-memory-1}
before = id(Y)
Y = Y + X
id(Y) == before
```

对于拥有数十亿字节数参数的模型，不必要的分配会浪费内存带宽，还可能让其他引用指向过时的缓冲区（不过在前向传播内部，你不能覆写自动微分仍需要的激活值；见 :numref:`sec_autograd`）。

:begin_tab:`mxnet, pytorch`
在 MXNet 和 PyTorch 中，切片赋值 `Z[:] = X + Y` 会把结果写入预先分配好的缓冲区 `Z`，因此 `id(Z)` 始终不变：
:end_tab:

:begin_tab:`tensorflow`
在 TensorFlow 中，`Z.assign(X + Y)` 就地更新可变的 `tf.Variable` 缓冲区 `Z`，因此 `id(Z)` 保持不变：
:end_tab:

:begin_tab:`jax`
在 JAX 中，数组不可变；缓冲区复用由 `@jax.jit` 下的 XLA 编译器自动处理。
:end_tab:

```{.python .input #ndarray-saving-memory-2}
%%tab mxnet
Z = mnp.zeros_like(Y)
before = id(Z)
Z[:] = X + Y
id(Z) == before
```

```{.python .input #ndarray-saving-memory-2}
%%tab pytorch
Z = torch.zeros_like(Y)
before = id(Z)
Z[:] = X + Y
id(Z) == before
```

```{.python .input #ndarray-saving-memory-2}
%%tab tensorflow
Z = tf.Variable(tf.zeros_like(Y))
before = id(Z)
Z.assign(X + Y)
id(Z) == before
```

当 `X` 的旧值不再需要时，增广赋值 `X += Y` 会要求把和直接写入 `X` 本身；`id(X)` 能显示框架是否做到了这一点：

```{.python .input #ndarray-saving-memory-3}
before = id(X)
X += Y
id(X) == before
```

:begin_tab:`mxnet, pytorch`
`id(X) == before` 为 `True`：`X` 被就地更新了。
:end_tab:

:begin_tab:`tensorflow, jax`
由于 `X` 是不可变张量，`id(X) == before` 为 `False`。
:end_tab:

### Conversion to Other Python Objects

在框架张量与 NumPy 数组之间转换，是在绘图或数据类库的边界上的常规操作，但各框架在转换时是共享内存还是复制上有所不同：

:begin_tab:`mxnet`
`X.asnumpy()` 和 `mnp.array(A)` 各自分配独立副本，因此执行下方的写入后，`X[0, 0]` 和 `B[0, 0]` 都保持不变。
:end_tab:

:begin_tab:`pytorch`
在 CPU 上，`X.numpy()` 和 `torch.from_numpy(A)` **共享完全相同的底层内存缓冲区**，因此就地修改其中之一会立即改变另一个：执行下方的写入后，`X[0, 0]` 和 `B[0, 0]` 都会变成 `100.0`。
:end_tab:

:begin_tab:`tensorflow`
`X.numpy()` 和 `tf.constant(A)` 各自分配独立副本，因此执行下方的写入后，`X[0, 0]` 和 `B[0, 0]` 都保持不变。
:end_tab:

:begin_tab:`jax`
`jax.device_get(X)` 返回只读的 NumPy 数组（在 CPU 上可能是零拷贝），`jax.device_put(A)` 把它传回。由于该 NumPy 视图是只读的，下方的写入会抛出 `ValueError`。
:end_tab:

```{.python .input #ndarray-conversion-to-other-python-objects-1}
%%tab mxnet
A = X.asnumpy()
B = mnp.array(A)
type(A), type(B)
```

```{.python .input #ndarray-conversion-to-other-python-objects-1}
%%tab pytorch
A = X.numpy()
B = torch.from_numpy(A)
type(A), type(B)
```

```{.python .input #ndarray-conversion-to-other-python-objects-1}
%%tab tensorflow
A = X.numpy()
B = tf.constant(A)
type(A), type(B)
```

```{.python .input #ndarray-conversion-to-other-python-objects-1}
%%tab jax
A = jax.device_get(X)
B = jax.device_put(A)
type(A), type(B)
```

We can verify whether `A`, `B`, and `X` share memory by overwriting `A[0, 0] = 100` in the NumPy array and inspecting `X[0, 0]` and `B[0, 0]`:

```{.python .input #ndarray-conversion-to-other-python-objects-3}
%%tab mxnet
A[0, 0] = 100  # Write to the NumPy copy
X[0, 0], B[0, 0]
```

```{.python .input #ndarray-conversion-to-other-python-objects-3}
%%tab pytorch
A[0, 0] = 100  # Write to the NumPy array
X[0, 0], B[0, 0]
```

```{.python .input #ndarray-conversion-to-other-python-objects-3}
%%tab tensorflow
A[0, 0] = 100  # Write to the NumPy copy
X[0, 0].numpy(), B[0, 0].numpy()
```

```{.python .input #ndarray-conversion-to-other-python-objects-3}
%%tab jax
try:
    A[0, 0] = 100
except ValueError as e:
    print(e)
```

:begin_tab:`mxnet, pytorch, jax`
要把单元素（零阶）张量提取为 Python 的 `float` 或 `int`（例如记录标量损失时），可调用 `.item()`、`float()` 或 `int()`；注意这样做会强制 CPU 与任何尚在排队的 GPU 核函数同步：
:end_tab:

:begin_tab:`tensorflow`
要把单元素（零阶）张量提取为 Python 的 `float` 或 `int`（例如记录标量损失时），可调用 `.numpy()`、`float()` 或 `int()`；注意这样做会强制 CPU 与任何尚在排队的 GPU 核函数同步：
:end_tab:

```{.python .input #ndarray-conversion-to-other-python-objects-2}
%%tab mxnet
a = mnp.array(3.5)
a, a.item(), float(a), int(a)
```

```{.python .input #ndarray-conversion-to-other-python-objects-2}
%%tab pytorch
a = torch.tensor(3.5)
a, a.item(), float(a), int(a)
```

```{.python .input #ndarray-conversion-to-other-python-objects-2}
%%tab tensorflow
a = tf.constant(3.5)
a, a.numpy(), float(a), int(a)
```

```{.python .input #ndarray-conversion-to-other-python-objects-2}
%%tab jax
a = jnp.array(3.5)
a, a.item(), float(a), int(a)
```

> **提示：探索框架 API。** 每当遇到陌生的模块或函数时，用 `dir(obj)`（或 Tab 补全）列出可用属性，用 `help(fn)` 或 Jupyter 中的 `fn?` 查看其签名和文档字符串（`fn??` 可查看其 Python 源码），并用一个你能手工预测输出的小型测试输入来验证自己的理解。

## Summary

张量以 `shape` 和 `dtype` 刻画的 $n$ 维数组的形式存储输入、参数、激活值和梯度。深度学习代码一次性表达对整个张量的计算，例如用单个编译好的运算（`images / 255`）重新缩变小批次的全部 $200{,}704$ 个像素。我们用 `reshape` 重配轴，用整数索引、切片和布尔掩码（`where`）提取或修改子集，用 `concatenate` 和 `stack` 连接张量，并通过*广播*（从右对齐形状、拉伸单例轴）组合不同形状的张量。最后，在张量可变的地方，就地更新（`Z[:] = ...`、`X += Y`）能复用内存；否则由可变容器或编译器承担这一角色。

## Exercises

1. [code] **Inferred reshape axes.** 假设一个由 $n$ 张 $28 \times 28$ 分辨率灰度图像组成的小批次以形状 $(n, 1, 28, 28)$ 的张量到达，每幅图像需被展平为含 $784$ 个像素值的行向量。请在代码中验证下面的每个预测：
    1. 分别预测把小批次重塑为 `(-1, 784)` 与 `(256, -1)` 时的输出形状：先取完整小批次 $n = 256$，再取某个 epoch 末尾较小的 $n = 100$ 的小批次。两个目标形状中，哪一个能对*任意*批次大小 $n$ 都可靠？
    1. 假设图像被误按 3 通道 RGB 格式加载，形状为 $(n, 3, 28, 28)$。把这个张量重塑为 `(-1, 784)` 会发生什么？`reshape(-1, 784)` 能捕获通道数的错误，还是会悄悄打乱批次维度？

:begin_tab:`mxnet, pytorch, jax`
2. [code] **Broadcasting shapes and silent bugs.** 广播从右侧对齐两个形状元组。
    1. 构造两个三阶张量 `a` 和 `b`，要求它们在每个轴上长度都不同、却又广播兼容。手工预测 `a + b` 的形状，然后运行代码验证你的预测。
    1. 一个回归模型对五个样本输出形状为 $(5, 1)$ 的预测列 `y_hat`，其真值目标 `y` 以形状为 $(5,)` 的一维向量存储。预测残差 `y_hat - y` 的形状。接着，令 `y` 为 `[0.0, 1.0, 2.0, 3.0, 4.0]`，并设 `y_hat = y.reshape(5, 1)`，使每个预测都恒等于其真值标签。计算 `y_hat - y` 各元素的平方的均值，解释为什么预测完美无缺时这个“均方误差”却不为零，并说明应如何重塑 `y`（或 `y_hat`）才能让每个预测只与自己的标签比较。
:end_tab:

:begin_tab:`tensorflow`
2. [code] **Broadcasting shapes and silent bugs.** 广播从右侧对齐两个形状元组。
    1. 构造两个三阶张量 `a` 和 `b`，要求它们在每个轴上长度都不同、却又广播兼容。手工预测 `a + b` 的形状，然后运行代码验证你的预测。
    1. 一个回归模型对五个样本输出形状为 $(5, 1)$ 的预测列 `y_hat`，其真值目标 `y` 以形状为 $(5,)` 的一维向量存储。预测残差 `y_hat - y` 的形状。接着，令 `y` 为 `[0.0, 1.0, 2.0, 3.0, 4.0]`，并设 `y_hat = tf.reshape(y, (5, 1))`，使每个预测都恒等于其真值标签。计算 `y_hat - y` 各元素的平方的均值，解释为什么预测完美无缺时这个“均方误差”却不为零，并说明应如何重塑 `y`（或 `y_hat`）才能让每个预测只与自己的标签比较。
:end_tab:

3. [code] **Arithmetic limits of data types.** `images` 中的原始像素以 8 位无符号整数（`uint8`）存储，而神经网络层以浮点（`float32`）计算。
    1. 预测把 `100` 加到一个值为 `200` 的 `uint8` 张量元素上的数值结果，并在代码中验证。解释为什么会出现这种回绕（wrap-around），并说明如何在不发生整数溢出的前提下把 `images` 的第一幅图像提亮 $100$ 个亮度级（钳位或提升类型均可）。
    1. IEEE 754 `float32` 数分配了 $24$ 位的尾数精度。解释为什么 `float32` 能精确表示直到 $2^{24} = 16{,}777{,}216$ 的每个连续整数，并在代码中验证 `float32(2**24) + float32(1)` 的结果仍停留在 $16{,}777{,}216$。如果训练循环用一个 `float32` 标量计数器（每次加 $1$）累计已处理的样本数或词元数，那么处理多少个样本后计数器将完全不再增长？应该改用什么数据类型？

:begin_tab:`pytorch`
4. [code] **In-place composition.** ● 对两个同形的 `float32` 张量 `A` 和 `B`，*在不分配任何中间张量的前提下*求值 `(A + B) * (-A / 2)`，只允许使用 PyTorch 的就地方法（`add_`、`div_`、`neg_`、`mul_`）或 `out=` 关键字参数。确认 `A.data_ptr()` 与 `B.data_ptr()` 保持不变，且最终结果与脱离原地的表达式 `(A + B) * (-A / 2)` 一致。解释为什么写 `A[:] = A + B` 并*不*满足零临时分配的要求。

    *Adapted from Nicolas P. Rougier, [100 numpy exercises](https://github.com/rougier/numpy-100/blob/master/100_Numpy_exercises.md), problem 35.*
:end_tab:

:begin_tab:`mxnet`
4. [code] **In-place composition.** ● 对两个同形的 `float32` 数组 `A` 和 `B`，*在不分配任何中间数组的前提下*求值 `(A + B) * (-A / 2)`，只使用增广赋值运算符 `+=`、`*=` 和 `/=`。确认最终结果与脱离原地的表达式 `(A + B) * (-A / 2)` 一致，并解释为什么写 `A[:] = A + B` 并*不*满足零临时分配的要求。

    *Adapted from Nicolas P. Rougier, [100 numpy exercises](https://github.com/rougier/numpy-100/blob/master/100_Numpy_exercises.md), problem 35.*
:end_tab:

:begin_tab:`tensorflow`
4. [code] **In-place composition.** ● 由于普通的 TensorFlow 张量不可变，每个算术运算符都会分配新张量。把两个同形的 `float32` 张量 `A` 和 `B` 包进 `tf.Variable` 容器，并用 `assign`、`assign_add` 及相关变量方法计算 `(A + B) * (-A / 2)`，使最终结果保存在两个变量之一里。列出计算的每一步，指出在急切执行下哪些步骤仍会分配临时 `Tensor`，并解释为什么急切执行在不使用 `@tf.function` 图编译时无法消除这些临时量。

    *Adapted from Nicolas P. Rougier, [100 numpy exercises](https://github.com/rougier/numpy-100/blob/master/100_Numpy_exercises.md), problem 35.*
:end_tab:

:begin_tab:`jax`
4. [code] **In-place composition and compiler fusion.** ● 由于 JAX 数组不可变，每个急切算术运算都会分配新数组。把 `(A + B) * (-A / 2)` 写进一个 Python 函数 `f(A, B)`，并数出急切求值会创建多少个中间数组。然后用 `jax.jit(f)` 编译 `f`，并通过 `jax.jit(f).lower(A, B).compile().as_text()` 检查下沉后的 HLO 程序，看还剩多少个融合核。把这次编译执行与覆写 `A` 的可变 NumPy 就地实现比较：`jax.jit` 自动消除了哪些急切的中间分配？编译后的函数在什么情况下仍会分配输出缓冲区（除非指定 `donate_argnums`）？

    *Adapted from Nicolas P. Rougier, [100 numpy exercises](https://github.com/rougier/numpy-100/blob/master/100_Numpy_exercises.md), problem 35.*
:end_tab:

5. [code] **Python loops versus broadcasting.** ● 给定一个含 $200$ 个元素的一维向量 `a` 和一个含 $300$ 个元素的一维向量 `b`，我们要计算 $200 \times 300$ 的两两绝对差矩阵 $D$，其元素为 $d_{ij} = |a_i - b_j|$。
    1. 先用两层嵌套的 Python `for` 循环计算 $D$，再把 `a` 重塑为 `(200, 1)`、`b` 重塑为 `(1, 300)` 后用单次广播减法计算。验证两个矩阵数值一致，分别测量两种方法的实际执行时间，并报告加速倍数。
    1. 尽管广播避免了复制输入 `a` 和 `b`，输出矩阵 $D$ 仍必须在内存中实际生成。若 `a` 和 `b` 各含 $10{,}000$ 个元素，`float32` 类型的 $D$ 占用多少兆字节？关于广播式外积运算的峰值内存占用，这给你什么教训？

:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/26)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/27)
:end_tab:

:begin_tab:`tensorflow`
[Discussions](https://d2l.discourse.group/t/187)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/17966)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §1.1]{.kicker}

Tensors as Contiguous Memory, Geometric Views, and Parallel Compute<br>**存储缓冲区 · 形状与 dtype · 零拷贝视图 · 广播 · 内存控制**
:::
:::

::: {.slide title="Why Tensors? From Python Pointers to Parallel Kernels"}
[Motivation]{.kicker}

::: {.cols .vc}
::: {.col}
- **Batch scale:** One 256-image Fashion-MNIST batch ($28 \times 28$) holds $200{,}704$ pixels; modern networks update billions of parameters per step.
- **Python lists (`PyObject*`):** Chasing 8-byte pointers to scattered 24-byte heap boxes causes cache misses and interpreter loop overhead.
- **Contiguous tensor buffers:** Unboxed values (`uint8`, `float32`, `bfloat16`) sit back-to-back in RAM/HBM, feeding one vectorized CPU/GPU kernel + autograd.
:::

::: {.col .fig .big}
@fig:ndarray-pointers-vs-contiguous
:::
:::
:::

::: {.slide title="The Unifying Mental Model: Storage Buffer + Metadata Header"}
[Systems View]{.kicker}

::: {.cols .vc}
::: {.col}
Every tensor pairs a **1D contiguous storage buffer** with a small **metadata header** (`shape`, `strides`, `offset`, `dtype`):

$$\textrm{index}(i_0, \ldots, i_{k-1}) = \textrm{offset} + \sum_{r=0}^{k-1} i_r s_r$$

- **$O(1)$ strided views** (slices `X[1:3]`, transpose, broadcasting $s_r = 0$, and contiguous `reshape` where views are supported) create a new header over the *same* buffer.
- **$O(N)$ allocations** (`X + Y`, gather, mask, `cat`) write a brand-new buffer.
:::

::: {.col .fig}
@fig:ndarray-header-buffer
:::
:::
:::

::: {.slide title="Axes, Order (Rank), and Shape"}
[Geometry]{.kicker}

@fig:ndarray-rank-ladder

- **阶（秩）** 是轴的数量；**形状**列出每个轴的长度；**大小**是它们的乘积：
  - **0D 标量 `()`**（如损失 $\mathcal{L}$）$\;\to\;$ **1D 向量 `(d,)`**（偏置 $\mathbf{b}$）$\;\to\;$ **2D 矩阵 `(n, d)`**（权重 $\mathbf{W}$）。
  - **4D 图像批次 `(N, C, H, W)`：** 贯穿全书的 Fashion-MNIST 小批次 `(256, 1, 28, 28)` 含 $256 \times 1 \times 28 \times 28 = 200{,}704$ 个像素。
:::

::: {.slide title="Creating a Tensor and Inspecting Its Metadata"}
[入门]{.kicker}

::: {.cols}
::: {.col}
- `arange(n)` 在单个连续缓冲区中分配含 $n$ 个顺序值 $[0, 1, \ldots, n-1]$ 的一维张量。
- 调试任何模型时，都要检查 `.shape`（各轴长度）与元素总数（`.numel()` 或 `.size`，恒等于 $\prod_r d_r$）。

@ndarray-getting-started-2
:::

::: {.col}
@ndarray-getting-started-4

@ndarray-getting-started-3
:::
:::
:::

::: {.slide title="Data Types Control Precision, Range, and Memory Footprint"}
[数据类型]{.kicker}

::: {.cols .vc}
::: {.col}
- **`float32`（4 B）：** 主权重、梯度和损失归约的默认类型（$10^9$ 参数占 $4\text{ GB}$）。
- **`bfloat16`（2 B）：** 保留 `float32` 的 8 位指数（**动态范围相同**，避免溢出），同时把 Tensor Core 矩阵乘的 HBM 流量减半。
- **`uint8`（1 B）与 `int64`（8 B）：** 紧凑的原始图像像素（$0\ldots 255$）与精确的类别/词元索引。

@ndarray-initial-values-2
:::

::: {.col .fig}
@fig:ndarray-dtypes
:::
:::
:::

::: {.slide title="Deterministic Construction vs. Random Weight Initialization"}
[初始化]{.kicker}

::: {.cols .vc}
::: {.col}
- **常量与字面量：** `zeros` 和 `ones` 为偏置、填充掩码和累加器分配固定缓冲区；Python 列表可构建小型查找表。
- **权重为何必须随机：** 如果一层中的所有神经元都以完全相同的权重起步，每个神经元都会计算出完全相同的激活、收到完全相同的梯度。从 $\mathcal{N}(0, 1)$（`randn`）采样可以打破这种对称。
:::

::: {.col}
@ndarray-getting-started-8

@ndarray-getting-started-9
:::
:::
:::

::: {.slide title="Reproducible Randomness: Seeds and PRNG State" except="jax"}
[可复现性]{.kicker}

::: {.cols .vc}
::: {.col}
- 训练处处使用随机性：权重初始化、小批次打乱、暂退法掩码以及数据增广。
- 伪随机数生成器（PRNG）是确定性的状态机：重置**种子**即可复现完全相同的抽样序列，从而让实验可重复。
- **全局状态：** 框架在每次抽样时推进一个有状态的生成器，因此一个种子固定了其后整个序列。
:::

::: {.col}
@ndarray-initial-values-1
:::
:::
:::

::: {.slide title="Reproducible Randomness: Seeds and PRNG State" only="jax"}
[可复现性]{.kicker}

::: {.cols .vc}
::: {.col}
- 训练处处使用随机性：权重初始化、小批次打乱、暂退法掩码以及数据增广。
- 伪随机数生成器（PRNG）是确定性的状态机：重置**种子**即可复现完全相同的抽样序列，从而让实验可重复。
- **显式状态：** JAX 不推进全局生成器，而是拆分显式的 `PRNGKey`，因此并行 JIT 代码保持纯函数性。
:::

::: {.col}
@ndarray-initial-values-1
:::
:::
:::

::: {.slide title="Reshaping Reinterprets Axes in Row-Major Order"}
[重塑]{.kicker}

::: {.cols .vc}
::: {.col}
- `x.reshape(3, 4)` 把形状 `(12,)` 换成 `(3, 4)`，而不移动那 12 个元素（**行主序**：列步幅为 $1$，行步幅为 $4$）。
- 在连续的可变张量上，`reshape` 只以 $O(1)$ 时间更新形状/步幅元数据（仅在步幅非连续或后端强制复制时才分配拷贝）。

@ndarray-getting-started-5
:::

::: {.col .fig .big}
@fig:ndarray-reshape
:::
:::
:::

::: {.slide title="Automatic Dimension Inference (-1) and Singleton Axes"}
[流水线中的重塑]{.kicker}

::: {.cols .vc}
::: {.col}
- **用 `-1` 展平：** `images.reshape(256, -1)` 推断出行长 $\textrm{size}/256 = 784$；`reshape(-1, 784)` 则推断批次大小，因此也能应付更小的末批。
- **单例轴（`None` / `squeeze`）：** `None` 插入长度为 1 的轴用于组批或广播；`squeeze` 去掉长度为 1 的轴。

@ndarray-reshaping-1
:::

::: {.col .fig}
@fig:ndarray-singleton-axes
:::
:::
:::

::: {.slide title="Indexing vs. Slicing: Rank Reduction vs. Rank Preservation"}
[子集选取]{.kicker}

::: {.cols .vc}
::: {.col}
- **整数索引压缩一个轴**（阶减 1）：`X[-1]` 以一维向量 `(4,)` 返回最后一行；`images[0]` 返回一幅图像 `(1, 28, 28)`。
- **切片（`start:stop`）保留该轴**（阶不变）：`X[1:3]` 以 `(2, 4)` 矩阵视图返回第 1、2 行；`images[:32]` 取出 32 幅图像的子批次。

@ndarray-indexing-and-slicing-4
:::

::: {.col .fig}
@fig:ndarray-index-read
:::
:::
:::

::: {.slide title="Concept Check: Predicting Shapes and Zero-Copy Views"}
[检验理解]{.kicker}

给定形状为 `(256, 1, 28, 28)` 的 `images`，预测每个表达式的输出形状与内存行为：

1. `images[5]` versus `images[5:6]`
2. `images[:64, :, ::2, ::2]`
3. `images.reshape(256, -1)` versus `images.reshape(-1, 784)` on a final epoch batch of 100 images `(100, 1, 28, 28)`

::: {.d2l-note .fragment .fade-up}
**答案：**

1. `images[5]` 的形状是 **`(1, 28, 28)`**（轴 0 被移除）；`images[5:6]` 的形状是 **`(1, 1, 28, 28)`**（轴 0 保留、长度为 1）。两者都是 $O(1)$ 零拷贝视图。
2. **`(64, 1, 14, 14)`**：通过加倍空间步幅取 64 幅图像以及每隔一行/一列，仍是带步幅的切片视图。
3. `reshape(256, -1)` **报错**（$100 \times 784$ 不能被 256 整除）；`reshape(-1, 784)` 安全地推断出 **`(100, 784)`**。
:::
:::

::: {.slide title="Integer Gather and Boolean Masking in Machine Learning"}
[选择性索引]{.kicker}

::: {.cols .vc}
::: {.col}
- **整数 gather：** 把行索引与列索引配对——在交叉熵中用于取出每个样本的真类得分。
- **掩码 vs. `where`：** 掩码会把匹配项压缩成**一维向量**，而 `where(mask, X, 0)` 保持二维形状，适用于 ReLU 与注意力掩码。

@ndarray-indexing-and-slicing-5
:::

::: {.col .fig}
@fig:ndarray-gather-mask
:::
:::
:::

::: {.slide title="Views and Mutability: Writing Through a Reshaped Tensor" only="pytorch"}
[视图与可变性]{.kicker}

::: {.cols .vc}
::: {.col}
- 由于 `X = x.reshape(3, 4)` 是共享 `x` 存储缓冲区的**视图**，`X[1, 2] = 17` 会就地写入偏移 $1 \times 4 + 2 = 6$ 处，同时把 `x[6]` 改成 `17`。

@ndarray-indexing-and-slicing-2
:::

::: {.col .fig}
@fig:ndarray-index-write

@ndarray-indexing-and-slicing-3
:::
:::
:::

::: {.slide title="In-Place Assignment on Mutable Tensors" only="mxnet"}
[视图与变更]{.kicker}

::: {.cols .vc}
::: {.col}
- 在 `=` 左侧索引会覆写 `X` 存储缓冲区内的元素（`X[1, 2] = 17`、`X[:2, :] = 12`）。在 MXNet 中，`reshape` 会复制缓冲区，因此 `x` 保持不变。

@ndarray-indexing-and-slicing-2
:::

::: {.col .fig}
@fig:ndarray-index-write

@ndarray-indexing-and-slicing-3
:::
:::
:::

::: {.slide title="Functional Purity: Immutable Arrays and .at[].set() in JAX" only="jax"}
[视图与变更]{.kicker}

::: {.cols .vc}
::: {.col}
- JAX 数组是**不可变的**，因此 XLA 可以安全地融合并微分纯函数。更新使用 `X.at[1, 2].set(17)` 和 `X.at[:2, :].set(12)`（在 `@jax.jit` 内会编译成就地缓冲区复用）。

@ndarray-indexing-and-slicing-2
:::

::: {.col .fig}
@fig:ndarray-index-write@jax

@ndarray-indexing-and-slicing-3
:::
:::
:::

::: {.slide title="Immutable Tensors vs. Mutable tf.Variable State" only="tensorflow"}
[视图与变更]{.kicker}

::: {.cols .vc}
::: {.col}
- 在 TensorFlow 中，`tf.Tensor` 的值是**不可变的**，而可训练参数保存在可变的 **`tf.Variable`** 容器中，通过 `.assign(...)` 就地更新。

@ndarray-indexing-and-slicing-2
:::

::: {.col .fig}
@fig:ndarray-index-write@tensorflow
:::
:::
:::

::: {.slide title="Vectorized Elementwise Operations and Type Promotion" except="tensorflow"}
[逐元素计算]{.kicker}

::: {.cols}
::: {.col}
- 标量运算符（`+`、`-`、`*`、`/`、`**`、`exp`）逐元素作用：$c_i = f(x_i, y_i)$。注意 `x * y` 是 **Hadamard 积** $\mathbf{x} \odot \mathbf{y}$，不是矩阵乘积。

@ndarray-operations-2
:::

::: {.col}
- **类型提升：** 把 `uint8` 像素 `images` 除以 `255`，输出会被提升为 $[0, 1]$ 内的 `float32`（$0.8\text{ MB}$），随时可用于梯度计算。

@ndarray-elementwise-operations-1
:::
:::
:::

::: {.slide title="Vectorized Elementwise Operations and Type Promotion" only="tensorflow"}
[逐元素计算]{.kicker}

- 标量运算符（`+`、`-`、`*`、`/`、`**`、`exp`）逐元素作用：$c_i = f(x_i, y_i)$。注意 `x * y` 是 **Hadamard 积** $\mathbf{x} \odot \mathbf{y}$，不是矩阵乘积。

@ndarray-operations-2
:::

::: {.slide title="Vectorized Elementwise Operations and Type Promotion (cont.)" only="tensorflow"}
[逐元素计算]{.kicker}

- **类型提升：** 把 `uint8` 像素 `images` 除以 `255`，输出会被提升为 $[0, 1]$ 内的 `float32`（$0.8\text{ MB}$），随时可用于梯度计算。

@ndarray-elementwise-operations-1
:::

::: {.slide title="Boolean Comparisons and Axis Reductions"}
[比较与归约]{.kicker}

::: {.cols .vc}
::: {.col}
- **逐元素比较**（`x == y`、`x < y`、`x >= y`）返回形状完全相同的布尔掩码张量。
- **归约**（`sum`、`mean`、`max`）沿一个或全部轴聚合；对所有轴归约得到**0D 标量张量** `()`。
- **一次调用算批次准确率：** 由于 `True` 计为 `1`、`False` 计为 `0`，`(predictions == labels).sum()` 无需循环即可统计正确预测数。
:::

::: {.col}
@ndarray-operations-4

@ndarray-operations-5
:::
:::
:::

::: {.slide title="Broadcasting: Virtual Replication Without Copying Memory"}
[广播]{.kicker}

::: {.cols .vc}
::: {.col}
当两个形状不同时，**广播**分两步对齐并虚拟扩展长度为 1 的轴：

1. **右对齐形状**，给低阶张量在前面补长度为 `1` 的轴：`(3, 4)` 与 `(4,)` 对齐为 `(3, 4)` 与 `(1, 4)`。
2. **匹配或拉伸：** 在每个轴上，长度必须相等，或其中之一为 `1`。

::: {.d2l-note}
**零拷贝技巧：** 把长度为 1 的轴拉伸到长度 $n$ 会把它的**步幅设为 `0`**，于是核函数读取同一内存地址 $n$ 次而不复制数据。
:::
:::

::: {.col .fig .big}
@fig:ndarray-broadcasting

@ndarray-broadcasting-4
:::
:::
:::

::: {.slide title="When Broadcasting Fails and When It Creates Silent Bugs"}
[广播的陷阱]{.kicker}

::: {.cols .vc}
::: {.col}
- **响亮的报错（`(3, 2)` + `(2, 3)`）：** 末尾轴 $2 \neq 3$，既不相等也不为 `1`。
- **无声的 bug（`(B, 1)` − `(B,)` $\to$ `(B, B)`）：** 右对齐把 `y: (B,)` 当作 `(1, B)`，使 `y_hat - y` 变成全部 $B^2$ 个两两之差。

@ndarray-broadcasting-3
:::

::: {.col .fig}
@fig:ndarray-broadcast-bug
:::
:::
:::

::: {.slide title="Joining Tensors: Concatenation vs. Stacking"}
[组合张量]{.kicker}

::: {.cols .vc}
::: {.col}
- **`concatenate` / `cat` 沿*已有*轴连接**（阶不变）：
  - `axis=0` 堆叠行：$(3, 4) + (3, 4) \to (6, 4)$（合并批次）。
  - `axis=1` 连接列：$(3, 4) + (3, 4) \to (3, 8)$（融合特征）。
- **`stack` 创建*新*轴**（阶加 1）：堆叠两个 $(3, 4)$ 矩阵，在 `axis=0` 得到 $(2, 3, 4)$，在 `axis=2` 得到 $(3, 4, 2)$。

@ndarray-concatenation-1
:::

::: {.col .fig}
@fig:ndarray-concat
:::
:::
:::

::: {.slide title="Controlling Memory Allocation: Rebinding vs. In-Place Updates" except="jax,tensorflow"}
[内存效率]{.kicker}

::: {.cols .vc}
::: {.col}
- **重新绑定（`Y = Y + X`）：** 把 `Y + X` 求值到**新缓冲区**并重新绑定 `Y`（`id(Y)` 改变；对 $10^9$ 个 `float32` 参数，每个临时量耗费 $4\text{ GB}$）。
- **就地（`Z[:] = X + Y` 或 `X += Y`）：** 直接写入既有缓冲区（`id` 不变）。用于优化器步进，切勿用于反向梯度仍需要的激活值。

@ndarray-saving-memory-2
:::

::: {.col .fig}
@fig:ndarray-saving-memory
:::
:::
:::

::: {.slide title="Controlling Memory Allocation: Variables vs. Immutable Tensors" only="tensorflow"}
[内存效率]{.kicker}

::: {.cols .vc}
::: {.col}
- **不可变的 `tf.Tensor`（`Y = Y + X` 或 `X += Y`）：** 分配新缓冲区并重新绑定 Python 名字（`id` 改变）。
- **可变的 `tf.Variable`（`Z.assign(X + Y)`）：** 就地更新可训练参数缓冲区，无需分配第二份副本。

@ndarray-saving-memory-2
:::

::: {.col .fig}
@fig:ndarray-saving-memory@tensorflow
:::
:::
:::

::: {.slide title="Controlling Memory Allocation: Immutable Arrays and XLA Buffer Reuse" only="jax"}
[内存效率]{.kicker}

::: {.cols .vc}
::: {.col}
- 在急切的 Python 中，`Y = Y + X` 与 `X += Y` 都会分配新的 JAX 数组并重新绑定名字（`id` 改变）。
- 在 **`@jax.jit`** 内部，XLA 编译器会融合运算，并在旧值不再存活时**自动捐赠/复用输入缓冲区**。

@ndarray-saving-memory-3
:::

::: {.col .fig}
@fig:ndarray-saving-memory@jax
:::
:::
:::

::: {.slide title="Zero-Copy Interoperability with NumPy and Python Scalars" only="pytorch"}
[生态桥接]{.kicker}

::: {.cols .vc}
::: {.col}
- **共享 CPU 缓冲区（`X.numpy()` / `torch.from_numpy(A)`）：** 共享同一块连续 RAM 缓冲区（**零拷贝**），因此修改 `A` 会同时改变 `X` 和 `B`。
- **标量提取（`.item()`、`float()`）：** 把单元素张量转成 Python 数值（触发 GPU–CPU 同步屏障，因此应周期性记录日志）。

@ndarray-conversion-to-other-python-objects-3
:::

::: {.col .fig}
@fig:ndarray-numpy-share

@ndarray-conversion-to-other-python-objects-2
:::
:::
:::

::: {.slide title="Crossing the Framework–NumPy Boundary and Scalar Extraction" only="mxnet,tensorflow"}
[生态桥接]{.kicker}

::: {.cols .vc}
::: {.col}
- **转换为 NumPy（`X.asnumpy()` / `X.numpy()`）：** 把缓冲区复制成独立的 NumPy `ndarray`，供绘图、pandas 或 SciPy 使用（修改 `A` 不会影响 `X` 和 `B`）。
- **标量提取（`.item()`、`float()`、`int()`）：** 把单元素张量取出为 Python 标量（会等待排队的 GPU 核函数执行完毕）。

@ndarray-conversion-to-other-python-objects-1
:::

::: {.col}
@ndarray-conversion-to-other-python-objects-3

@ndarray-conversion-to-other-python-objects-2
:::
:::
:::

::: {.slide title="Zero-Copy Read-Only NumPy Views and Scalar Extraction in JAX" only="jax"}
[生态桥接]{.kicker}

::: {.cols .vc}
::: {.col}
- **`jax.device_get(X)` / `np.asarray(X)`：** 把 JAX 数组转换为 NumPy `ndarray`。在 CPU 上可能共享内存，因此 JAX 把 NumPy 视图标记为**只读**，以保持不可变性。
- **标量提取（`.item()`、`float()`、`int()`）：** 把单元素数组取出为 Python 数值（同步主机与设备）。

@ndarray-conversion-to-other-python-objects-1
:::

::: {.col}
@ndarray-conversion-to-other-python-objects-3

@ndarray-conversion-to-other-python-objects-2
:::
:::
:::

::: {.slide title="Summary: Metadata Views vs. Memory Allocations"}
[要点回顾]{.kicker}

| 运算 | 示例 | 输出形状 | 内存行为 | 主要深度学习用途 |
| :--- | :--- | :--- | :--- | :--- |
| **重塑 / 展平** | `images.reshape(-1, 784)` | `(256, 784)` | **视图**（连续时 $O(1)$）或拷贝 | 把 4D 空间张量接到 2D 线性层 |
| **切片 / 步幅** | `images[:32]`, `X[1:3]` | `(32, 1, 28, 28)` | **零拷贝视图**（$O(1)$） | 微批次、裁剪、带步幅的子采样 |
| **广播** | `X + b`（`(3, 4) + (4,)`） | `(3, 4)` | **虚拟步幅 $= 0$** | 逐通道偏置、批量归一化 |
| **Gather / 掩码** | `X[rows, cols]`, `X[mask]` | `(3,)`, `(k,)` | **新缓冲区**（$O(k)$ 拷贝） | 交叉熵的目标对数概率、过滤 |
| **连接 / 堆叠** | `cat([X, Y], 0)`, `stack` | `(6, 4)`, `(2, 3, 4)` | **新缓冲区**（$O(N)$ 拷贝） | 特征融合（`axis=1`）、组批 |
| **就地更新** | `X += Y`, `Z[:] = X + Y` | 不变 | **复用缓冲区** | 优化器参数步进（$W \leftarrow W - \eta \nabla \mathcal{L}$） |
:::
