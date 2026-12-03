# 转置卷积（Transposed Convolution）
:label:`sec_transposed_conv`

到目前为止，我们见过的 CNN 层，比如卷积层（:numref:`sec_conv_layer`）和池化层（:numref:`sec_pooling`），
通常会减小（下采样）输入的空间维度（高度和宽度），或者保持不变。
在逐像素分类的语义分割中，
如果输入和输出的空间维度相同，
将会非常方便。
例如，
某个输出像素处的通道维度
可以存放同一空间位置处
输入像素的分类结果。


为了实现这一点，尤其是在
CNN 层已经减小了空间维度之后，
我们可以使用另一种类型的
CNN 层，
它能够增大（上采样）
中间特征图的空间维度。
在本节中，
我们将介绍*转置卷积*（transposed convolution，也称为*分数步幅卷积*（fractionally-strided convolution））:cite:`Dumoulin.Visin.2016`，
用于逆转卷积带来的
下采样操作。

```{.python .input #transposed-conv-transposed-convolution}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #transposed-conv-transposed-convolution}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #transposed-conv-transposed-convolution}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #transposed-conv-transposed-convolution}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 基本操作

暂时忽略通道，
我们先从步幅为 1、无填充的
基本转置卷积操作开始。
假设
给定一个
$n_h \times n_w$ 的输入张量
和一个 $k_h \times k_w$ 的卷积核。
以步幅 1 滑动卷积核窗口，
每一行滑动 $n_w$ 次，
每一列滑动 $n_h$ 次，
共产生 $n_h n_w$ 个中间结果。
每个中间结果都是一个
$(n_h + k_h - 1) \times (n_w + k_w - 1)$
的张量，初始化为零。
要计算每个中间张量，
输入张量中的每个元素
都与卷积核相乘，
得到的 $k_h \times k_w$ 张量
会替换每个中间张量中的一小部分。
注意，
每个中间张量中被替换部分的位置
对应于计算所用的元素
在输入张量中的位置。
最后，将所有中间结果
相加即得到输出。

作为一个例子，
:numref:`fig_trans_conv` 演示了
如何对 $2\times 2$ 的输入张量
用 $2\times 2$ 的卷积核
计算转置卷积。


![使用 $2\times 2$ 卷积核的转置卷积。阴影部分是中间张量的一部分，以及用于计算所涉及的输入张量和卷积核张量元素。](../img/trans_conv.svg)
:label:`fig_trans_conv`


对于输入矩阵 `X` 和卷积核矩阵 `K`，我们可以实现这个基本转置卷积操作 `trans_conv`。

```{.python .input #transposed-conv-basic-operation-1}
#@tab mxnet, pytorch
def trans_conv(X, K):
    h, w = K.shape
    Y = d2l.zeros((X.shape[0] + h - 1, X.shape[1] + w - 1))
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            Y[i: i + h, j: j + w] += X[i, j] * K
    return Y
```

```{.python .input #transposed-conv-basic-operation-1}
#@tab tensorflow
def trans_conv(X, K):
    n_h, n_w = X.shape
    # Add each scaled kernel X[i, j] * K, zero-padded into place at (i, j)
    return tf.add_n([tf.pad(X[i, j] * K, [[i, n_h - 1 - i], [j, n_w - 1 - j]])
                     for i in range(n_h) for j in range(n_w)])
```

```{.python .input #transposed-conv-basic-operation-1}
#@tab jax
def trans_conv(X, K):
    h, w = K.shape
    Y = d2l.zeros((X.shape[0] + h - 1, X.shape[1] + w - 1))
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            Y = Y.at[i: i + h, j: j + w].add(X[i, j] * K)
    return Y
```

与常规卷积（:numref:`sec_conv_layer`）通过卷积核*缩小*输入元素不同，
转置卷积
通过卷积核*广播*输入元素，
从而产生
比输入更大的输出。
我们可以构造 :numref:`fig_trans_conv` 中的输入张量 `X` 和卷积核张量 `K`，来验证上述基本二维转置卷积操作的输出。

```{.python .input #transposed-conv-basic-operation-2}
X = d2l.tensor([[0.0, 1.0], [2.0, 3.0]])
K = d2l.tensor([[0.0, 1.0], [2.0, 3.0]])
trans_conv(X, K)
```

另外，
当输入 `X` 和卷积核 `K` 都是
四维张量时，
我们可以使用高层 API 来获得相同的结果。

```{.python .input #transposed-conv-basic-operation-3}
#@tab mxnet
X, K = X.reshape(1, 1, 2, 2), K.reshape(1, 1, 2, 2)
tconv = nn.Conv2DTranspose(1, kernel_size=2)
tconv.initialize(init.Constant(K))
tconv(X)
```

```{.python .input #transposed-conv-basic-operation-3}
#@tab pytorch
X, K = X.reshape(1, 1, 2, 2), K.reshape(1, 1, 2, 2)
tconv = nn.ConvTranspose2d(1, 1, kernel_size=2, bias=False)
tconv.weight.data = K
tconv(X)
```

```{.python .input #transposed-conv-basic-operation-3}
#@tab tensorflow
X, K = tf.reshape(X, (1, 2, 2, 1)), tf.reshape(K, (2, 2, 1, 1))
tconv = tf.keras.layers.Conv2DTranspose(1, kernel_size=2, use_bias=False)
tconv.build(X.shape)
tconv.kernel.assign(K)
tconv(X)
```

```{.python .input #transposed-conv-basic-operation-3}
#@tab jax
X, K = X.reshape(1, 2, 2, 1), K.reshape(2, 2, 1, 1)
# transpose_kernel=True flips the kernel: the transpose of a convolution
tconv = nnx.ConvTranspose(1, 1, kernel_size=(2, 2), padding='VALID',
                          transpose_kernel=True, use_bias=False,
                          rngs=nnx.Rngs(0))
tconv.kernel[...] = K
tconv(X)
```

## 填充、步幅和多通道

与常规卷积中
对输入应用填充不同，
在转置卷积中填充
应用于输出。
例如，
当指定高度和宽度
两侧的填充数为 1 时，
转置卷积输出的第一行和最后一行
以及第一列和最后一列
将会被移除。

:begin_tab:`tensorflow`
Keras 的 `Conv2DTranspose` 不接受数值填充，因此我们通过对它的输出切片来移除第一行和最后一行以及第一列和最后一列。
:end_tab:

:begin_tab:`jax`
我们使用不带填充的 `nnx.ConvTranspose`（`padding='VALID'`），并通过对它的输出切片来移除第一行和最后一行以及第一列和最后一列。
:end_tab:

```{.python .input #transposed-conv-padding-strides-and-multiple-channels-1}
#@tab mxnet
tconv = nn.Conv2DTranspose(1, kernel_size=2, padding=1)
tconv.initialize(init.Constant(K))
tconv(X)
```

```{.python .input #transposed-conv-padding-strides-and-multiple-channels-1}
#@tab pytorch
tconv = nn.ConvTranspose2d(1, 1, kernel_size=2, padding=1, bias=False)
tconv.weight.data = K
tconv(X)
```

```{.python .input #transposed-conv-padding-strides-and-multiple-channels-1}
#@tab tensorflow
# Keras has no numeric padding here: apply, then remove the outer border
tconv(X)[:, 1:-1, 1:-1, :]
```

```{.python .input #transposed-conv-padding-strides-and-multiple-channels-1}
#@tab jax
tconv = nnx.ConvTranspose(1, 1, kernel_size=(2, 2), padding='VALID',
                          transpose_kernel=True, use_bias=False,
                          rngs=nnx.Rngs(0))
tconv.kernel[...] = K
# Apply, then remove the outer border (the effect of padding 1)
tconv(X)[:, 1:-1, 1:-1, :]
```

在转置卷积中，
步幅是针对中间结果（也就是输出）指定的，而不是针对输入。
使用与 :numref:`fig_trans_conv` 相同的输入和卷积核张量，
将步幅从 1 改为 2
会使中间张量的高度和宽度都增加，
从而得到 :numref:`fig_trans_conv_stride2` 中的输出张量。


![使用 $2\times 2$ 卷积核、步幅为 2 的转置卷积。阴影部分是中间张量的一部分，以及用于计算所涉及的输入张量和卷积核张量元素。](../img/trans_conv_stride2.svg)
:label:`fig_trans_conv_stride2`



下面的代码片段可以验证 :numref:`fig_trans_conv_stride2` 中步幅为 2 的转置卷积输出。

```{.python .input #transposed-conv-padding-strides-and-multiple-channels-2}
#@tab mxnet
tconv = nn.Conv2DTranspose(1, kernel_size=2, strides=2)
tconv.initialize(init.Constant(K))
tconv(X)
```

```{.python .input #transposed-conv-padding-strides-and-multiple-channels-2}
#@tab pytorch
tconv = nn.ConvTranspose2d(1, 1, kernel_size=2, stride=2, bias=False)
tconv.weight.data = K
tconv(X)
```

```{.python .input #transposed-conv-padding-strides-and-multiple-channels-2}
#@tab tensorflow
tconv = tf.keras.layers.Conv2DTranspose(1, kernel_size=2, strides=2,
                                        use_bias=False)
tconv.build(X.shape)
tconv.kernel.assign(K)
tconv(X)
```

```{.python .input #transposed-conv-padding-strides-and-multiple-channels-2}
#@tab jax
tconv = nnx.ConvTranspose(1, 1, kernel_size=(2, 2), strides=(2, 2),
                          padding='VALID', transpose_kernel=True,
                          use_bias=False, rngs=nnx.Rngs(0))
tconv.kernel[...] = K
tconv(X)
```

对于多输入通道和多输出通道，
转置卷积
的工作方式与常规卷积完全相同。
假设
输入有 $c_i$ 个通道，
并且转置卷积
为每个输入通道分配一个 $k_h\times k_w$ 的卷积核张量。
当指定了多个输出通道时，
每个输出通道都会有一个 $c_i\times k_h\times k_w$ 的卷积核。


总而言之，如果我们将 $\mathsf{X}$ 输入卷积层 $f$ 得到输出 $\mathsf{Y}=f(\mathsf{X})$，并创建一个转置卷积层 $g$，它的超参数与 $f$ 相同，只是
输出通道数
为 $\mathsf{X}$ 中的通道数，
那么 $g(Y)$ 的形状将与 $\mathsf{X}$ 相同。
下面的例子可以说明这一点。
注意，当步幅大于 1 时，多个输入形状在卷积下可以映射到同一个输出形状，因此形状匹配一般是没有保证的。在这种情况下，可以使用额外的输出填充来消除歧义。

:begin_tab:`mxnet`
`nn.Conv2DTranspose` 将其作为 `output_padding` 参数。
:end_tab:

:begin_tab:`pytorch`
`nn.ConvTranspose2d` 将其作为 `output_padding` 参数。
:end_tab:

:begin_tab:`tensorflow`
`tf.keras.layers.Conv2DTranspose` 将其作为 `output_padding` 参数。
:end_tab:

:begin_tab:`jax`
`nnx.ConvTranspose` 没有 `output_padding` 参数；改用显式的 `(low, high)` 填充对来设置输出大小。
:end_tab:

```{.python .input #transposed-conv-padding-strides-and-multiple-channels-3}
#@tab mxnet
X = mnp.random.uniform(size=(1, 10, 16, 16))
conv = nn.Conv2D(20, kernel_size=5, padding=2, strides=3)
tconv = nn.Conv2DTranspose(10, kernel_size=5, padding=2, strides=3)
conv.initialize()
tconv.initialize()
tconv(conv(X)).shape == X.shape
```

```{.python .input #transposed-conv-padding-strides-and-multiple-channels-3}
#@tab pytorch
X = torch.rand(size=(1, 10, 16, 16))
conv = nn.Conv2d(10, 20, kernel_size=5, padding=2, stride=3)
tconv = nn.ConvTranspose2d(20, 10, kernel_size=5, padding=2, stride=3)
tconv(conv(X)).shape == X.shape
```

```{.python .input #transposed-conv-padding-strides-and-multiple-channels-3}
#@tab tensorflow
# Channels last: (batch, height, width, channels)
X = tf.random.uniform((1, 16, 16, 10))
conv = tf.keras.Sequential([tf.keras.layers.ZeroPadding2D(2),
                            tf.keras.layers.Conv2D(20, kernel_size=5,
                                                   strides=3)])
tconv = tf.keras.layers.Conv2DTranspose(10, kernel_size=5, strides=3)
# Padding 2 on the transposed side removes two rows/columns per border
tconv(conv(X))[:, 2:-2, 2:-2, :].shape == X.shape
```

```{.python .input #transposed-conv-padding-strides-and-multiple-channels-3}
#@tab jax
# Channels last: (batch, height, width, channels)
X = jax.random.normal(jax.random.PRNGKey(0), (1, 16, 16, 10))
conv = nnx.Conv(10, 20, kernel_size=(5, 5), padding=2, strides=(3, 3),
                rngs=nnx.Rngs(1))
tconv = nnx.ConvTranspose(20, 10, kernel_size=(5, 5), strides=(3, 3),
                          padding='VALID', transpose_kernel=True,
                          rngs=nnx.Rngs(2))
# Padding 2 on the transposed side removes two rows/columns per border
tconv(conv(X))[:, 2:-2, 2:-2, :].shape == X.shape
```

## 与矩阵转置的联系
:label:`subsec-connection-to-mat-transposition`

转置卷积得名于
矩阵转置。
为了解释这一点，
我们先来看
如何用矩阵乘法
来实现卷积。
在下面的例子中，我们定义一个 $3\times 3$ 的输入 `X` 和一个 $2\times 2$ 的卷积核 `K`，然后用 `corr2d` 函数计算卷积输出 `Y`。

```{.python .input #transposed-conv-connection-to-matrix-transposition-1}
X = d2l.reshape(d2l.arange(9.0), (3, 3))
K = d2l.tensor([[1.0, 2.0], [3.0, 4.0]])
Y = d2l.corr2d(X, K)
Y
```

接下来，我们将卷积核 `K` 重写为
一个包含大量零的
稀疏权重矩阵 `W`。
权重矩阵的形状是 ($4$, $9$)，
其中非零元素来自
卷积核 `K`。

```{.python .input #transposed-conv-connection-to-matrix-transposition-2}
#@tab mxnet, pytorch
def kernel2matrix(K):
    k, W = d2l.zeros(5), d2l.zeros((4, 9))
    k[:2], k[3:5] = K[0, :], K[1, :]
    W[0, :5], W[1, 1:6], W[2, 3:8], W[3, 4:] = k, k, k, k
    return W

W = kernel2matrix(K)
W
```

```{.python .input #transposed-conv-connection-to-matrix-transposition-2}
#@tab tensorflow
def kernel2matrix(K):
    k = tf.concat([K[0, :], d2l.zeros(1), K[1, :]], 0)  # length 5
    # Row r holds k shifted right by the r-th window offset 0, 1, 3, 4
    return tf.stack([tf.pad(k, [[s, 4 - s]]) for s in (0, 1, 3, 4)])

W = kernel2matrix(K)
W
```

```{.python .input #transposed-conv-connection-to-matrix-transposition-2}
#@tab jax
def kernel2matrix(K):
    k = jnp.zeros(5)
    k = k.at[:2].set(K[0, :])
    k = k.at[3:5].set(K[1, :])
    W = jnp.zeros((4, 9))
    W = W.at[0, :5].set(k)
    W = W.at[1, 1:6].set(k)
    W = W.at[2, 3:8].set(k)
    W = W.at[3, 4:].set(k)
    return W

W = kernel2matrix(K)
W
```

将输入 `X` 逐行拼接起来，得到一个长度为 9 的向量。然后 `W` 与向量化后的 `X` 的矩阵乘法给出一个长度为 4 的向量。
重新调整形状后，我们可以得到与上面
原始卷积操作相同的结果 `Y`：
我们只是用矩阵乘法实现了卷积。

```{.python .input #transposed-conv-connection-to-matrix-transposition-3}
Y == d2l.reshape(d2l.matmul(W, d2l.reshape(X, (-1, 1))), (2, 2))
```

同样，我们可以用
矩阵乘法来实现转置卷积。
在下面的例子中，
我们把上面
常规卷积的 $2 \times 2$ 输出 `Y`
作为转置卷积的输入。
要通过矩阵乘法实现这个操作，
我们只需要转置权重矩阵 `W`，
其新形状为 $(9, 4)$。

```{.python .input #transposed-conv-connection-to-matrix-transposition-4}
Z = trans_conv(Y, K)
Z == d2l.reshape(d2l.matmul(d2l.transpose(W), d2l.reshape(Y, (-1, 1))), (3, 3))
```

考虑通过矩阵乘法
来实现卷积。
给定输入向量 $\mathbf{x}$
和权重矩阵 $\mathbf{W}$，
卷积的前向传播函数
可以通过将其输入与权重矩阵相乘
并输出向量
$\mathbf{y}=\mathbf{W}\mathbf{x}$ 来实现。
由于反向传播
遵循链式法则，
且 $\nabla_{\mathbf{x}}\mathbf{y}=\mathbf{W}^\top$，
卷积的反向传播函数
可以通过将其输入与
转置后的权重矩阵 $\mathbf{W}^\top$ 相乘
来实现。
因此，
转置卷积层
只需交换卷积层的前向传播函数
和反向传播函数即可：
它的前向传播函数
和反向传播函数
分别将其输入向量与
$\mathbf{W}^\top$ 和 $\mathbf{W}$ 相乘。


## 小结

* 与通过卷积核缩小输入元素的常规卷积不同，转置卷积通过卷积核广播输入元素，从而产生比输入更大的输出。
* 如果我们将 $\mathsf{X}$ 输入卷积层 $f$ 得到输出 $\mathsf{Y}=f(\mathsf{X})$，并创建一个转置卷积层 $g$，它的超参数与 $f$ 相同，只是输出通道数为 $\mathsf{X}$ 中的通道数，那么 $g(Y)$ 的形状将与 $\mathsf{X}$ 相同。当步幅为 1 时这一点成立；对于步幅大于 1 的情况，可能需要额外的 `output_padding`，因为多个输入形状可以共享同一个卷积输出形状。
* 我们可以用矩阵乘法实现卷积。转置卷积层只需交换卷积层的前向传播函数和反向传播函数即可。


## 练习

1. 在 :numref:`subsec-connection-to-mat-transposition` 中，卷积输入 `X` 和转置卷积输出 `Z` 的形状相同。它们的值也相同吗？为什么？
1. 用矩阵乘法来实现卷积是否高效？为什么？
1. 根据本节的描述，推导输入高度为 $n$、卷积核高度为 $k$、填充为 $p$、步幅为 $s$ 的转置卷积的输出高度：中间结果相隔 $s$ 行放置，填充在每条边界处移除 $p$ 行。用本节的 `conv` 和 `tconv`（卷积核 5、填充 2、步幅 3）检验公式：计算 $16\times 16$ 输入下 `conv(X)` 的高度，然后计算 `tconv(conv(X))` 的高度。列出 `conv` 映射到相同输出高度的所有输入高度，并给出 `tconv` 需要恢复其中每一个所需的额外行数（即 `output_padding`）。
1. 将一个 $3\times 3$ 的全 1 卷积核、步幅为 2、无填充的转置卷积应用于 $4\times 4$ 的全 1 输入，并报告 $9\times 9$ 的输出。通过为每个输出位置统计贡献于它的输入元素个数，解释其棋盘格模式。证明对于步幅 $s$，输出的内部是常数当且仅当 $s$ 整除卷积核大小 $k$，并检验卷积核大小 2、3、4 中哪些在步幅 2 下给出常数内部。
1. 为 `trans_conv` 扩展一个 `stride` 参数，并用 :numref:`fig_trans_conv_stride2` 中的输出检验它。然后证明相同的输出可以由三步得到：在行和列方向上将相邻输入元素之间插入 $s-1$ 个零，用 $k-1$ 个零在每一侧填充结果，再用旋转 180 度的卷积核应用 `d2l.corr2d`。证明这一等价性，用随机输入和卷积核进行数值验证，并由此解释*分数步幅卷积*（fractionally-strided convolution）这一名称的由来。

:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/376)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/1450)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/1450)
:end_tab:

:begin_tab:`tensorflow`
[Discussions](https://d2l.discourse.group/t/1450)
:end_tab:

<!-- slides -->

::: {.slide title="转置卷积"}
标准的卷积 + 池化堆叠会降低空间分辨率。对于稠密预测（语义分割、生成模型、超分辨率），我们需要走*相反*的路——将特征上采样回图像分辨率。

标准工具：**转置卷积**（transposed convolution），也称为
"deconvolution"（反卷积，这是个误称——它并不是真正的逆运算）。
每个输入元素向输出广播一个*完整卷积核*，
来自邻居的贡献会被求和：

![一个 $2 \times 2$ 的转置卷积：每个输入元素将其卷积核散布到输出中。](../img/trans_conv.svg){width=68%}

输出形状变大：步幅为 1、卷积核为 $k$、无填充时，
$n_{\text{out}} = n_{\text{in}} + k - 1$。步幅为 $s$ 时，
按相应倍数增大。
:::

::: {.slide title="从零实现"}
@transposed-conv-transposed-convolution

. . .

@transposed-conv-basic-operation-1
:::

::: {.slide title="在小例子上验证"}
手写实现应当与框架算子一致。如果形状或数值不同，
常见的罪魁祸首是填充语义或通道布局：

@transposed-conv-basic-operation-2
:::

::: {.slide title="在小例子上验证（续）" except="jax,tensorflow"}
通过框架算子得到相同结果（PyTorch
`ConvTranspose2d` 等）：

@transposed-conv-basic-operation-3
:::

::: {.slide title="在小例子上验证（续）" only="jax,tensorflow" layout="code"}
通过框架算子得到相同结果（PyTorch
`ConvTranspose2d` 等）：

@transposed-conv-basic-operation-3
:::

::: {.slide title="填充、步幅与通道"}
这里的填充是*移除*输出的行/列，而不是添加——这是相反的解释方式：

@transposed-conv-padding-strides-and-multiple-channels-1
:::

::: {.slide title="步幅"}
步幅大于 1 会在散布（scatter）之前于输入元素*之间*插入零——
转置卷积就是这样上采样的：

![步幅为 2 的转置卷积：每个输入元素的卷积核被放置在间隔两倍的位置上，然后求和。](../img/trans_conv_stride2.svg){width=68%}
:::

::: {.slide title="步幅（续）" except="jax,tensorflow"}
步幅为 2 时，$2 \times 2$ 的输入变成 $4 \times 4$ 的输出：

@transposed-conv-padding-strides-and-multiple-channels-2
:::

::: {.slide title="步幅（续）" only="jax,tensorflow" layout="code"}
步幅为 2 时，$2 \times 2$ 的输入变成 $4 \times 4$ 的输出：

@transposed-conv-padding-strides-and-multiple-channels-2
:::

::: {.slide title="多通道"}
多通道的行为符合预期：输入通道经卷积核逐通道相加归约，
输出通道并行堆叠：

@transposed-conv-padding-strides-and-multiple-channels-3
:::

::: {.slide title="与矩阵转置的联系"}
标准卷积可以写成稀疏矩阵乘法
$\mathbf{y} = \mathbf{K}\mathbf{x}$，其中
$\mathbf{K}$ 编码了卷积核 + 步幅 + 填充。

转置卷积用*转置矩阵*相乘：
$\mathbf{x}' = \mathbf{K}^\top \mathbf{y}$。名字由此而来。

@transposed-conv-connection-to-matrix-transposition-1
:::

::: {.slide title="与矩阵转置的联系（续）"}
把 $2 \times 2$ 的卷积核写成一个稀疏的 $4 \times 9$ 矩阵
$\mathbf{W}$，每个输出元素对应一行：

@transposed-conv-connection-to-matrix-transposition-2
:::

::: {.slide title="矩阵视角（续）"}
@transposed-conv-connection-to-matrix-transposition-3

. . .

@transposed-conv-connection-to-matrix-transposition-4
:::

::: {.slide title="回顾"}
- 转置卷积 = 上采样算子；每个输入元素向输出散布一个完整的卷积核，重叠的贡献被求和。
- 步幅大于 1 会在输入之间插入零 → 放大 $s$ 倍。
- 数学上是一个普通卷积矩阵形式的*转置*（名字由此而来）。
- FCN、U-Net、GAN 生成器、VAE 解码器的主力算子。
- 现代替代方案：双线性上采样 + 3×3 卷积——
  可避免转置卷积可能产生的棋盘格伪影。
:::
