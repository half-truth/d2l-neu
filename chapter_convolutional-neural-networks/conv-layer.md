```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# Convolutions for Images
:label:`sec_conv_layer`

In :numref:`sec_why-conv`, we derived the convolutional layer on paper from two
geometric principles: translation equivariance and locality. Now we see what
that formula actually computes on an image, and whether gradient descent can
discover useful kernels automatically from data.

考虑定位亮区域与暗区域交界处的竖直边缘。把每个像素与其右侧邻居相减（$[\mathbf{X}]_{i,j} - [\mathbf{X}]_{i,j+1}$），在均匀区域内得到零，在白变黑处得到 $+1$，在黑变白处得到 $-1$。让这个只有两个权重的检测器 $(1, -1)` 扫过每个有效的图像位置，就得到一张*边缘图*。在本节中，我们实现二维互相关，测试这个手工设计的边缘检测器，让梯度下降直接从数据中*学出* `$(1, -1)$，展示卷积如何变成一次矩阵乘法（*im2col*），并推导堆叠层如何拓宽单元的感受野。
```{.python .input #conv-layer-convolutions-for-images}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #conv-layer-convolutions-for-images}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #conv-layer-convolutions-for-images}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #conv-layer-convolutions-for-images}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## Cross-Correlation

### The Operation

暂且把通道放在一边，设输入 $\mathbf{X}$ 为 $n_\textrm{h} \times n_\textrm{w}$ 矩阵，卷积核 $\mathbf{K}$ 为 $k_\textrm{h} \times k_\textrm{w}$ 矩阵。卷积核定义了一个形状为 $k_\textrm{h} \times k_\textrm{w}$ 的滑动*窗口*。把窗口的左上角放在 $(i, j)$ 处，将覆盖到的输入小块与 $\mathbf{K}$ 逐元素相乘并求和，得到输出在 $(i, j)$ 处的条目：

$$[\mathbf{Y}]_{i, j} = \sum_{a=0}^{k_\textrm{h}-1} \sum_{b=0}^{k_\textrm{w}-1} [\mathbf{K}]_{a, b}\, [\mathbf{X}]_{i+a, j+b}.$$
:eqlabel:`eq_corr2d`

这就是 $\mathbf{X}$ 与 $\mathbf{K}$ 的*二维互相关*，写作 $\mathbf{Y} = \mathbf{X} \star \mathbf{K}$，采用与代码一致的从零开始的下标。:numref:`sec_why-conv` 把偏移对称地放在 $-\Delta$ 到 $\Delta$ 之间；锚定在左上角只差一个固定的 $\Delta$ 平移，同时自然地处理没有中心像素的偶数尺寸卷积核（例如 $2 \times 2$ 核或我们的 $1 \times 2$ 边缘检测器）。

![二维互相关。带阴影的部分是第一个输出元素以及用来计算它的输入和卷积核元素：$0\times0+1\times1+3\times2+4\times3=19$。](../img/correlation.svg)
:label:`fig_correlation`

在 :numref:`fig_correlation` 中，我们把一个 $2 \times 2$ 卷积核在 $3 \times 3$ 输入上每次滑动一个像素，从左到右、从上到下。窗口恰好在四个位置放下，得到 $2 \times 2$ 的输出：

$$
\begin{aligned}
0\times0+1\times1+3\times2+4\times3 &= 19,\\
1\times0+2\times1+4\times2+5\times3 &= 25,\\
3\times0+4\times1+6\times2+7\times3 &= 37,\\
4\times0+5\times1+7\times2+8\times3 &= 43.
\end{aligned}
$$

注意，输出沿每个轴都略微收缩，因为卷积核必须完全落在输入之内。把宽度为 $k` 的窗口放进长度 `$n` 中，只有 `$n - k + 1$ 个有效位置，因此输出形状为

$$(n_\textrm{h}-k_\textrm{h}+1) \times (n_\textrm{w}-k_\textrm{w}+1).$$

于是 $3 \times 3$ 输入配 $2 \times 2$ 卷积核得到 $2 \times 2$；$6 \times 8$ 图像配 $1 \times 2$ 卷积核得到 $6 \times 7$；$28 \times 28$ 的 Fashion-MNIST 图像配 $5 \times 5$ 卷积核得到 $24 \times 24$。每当想保持空间尺寸时，我们就用一圈零（*填充*）包住输入；我们将在 :numref:`sec_padding` 中连同步幅与扩张一起讨论。

### Implementation

我们用一对遍历每个输出坐标的循环，在 `corr2d` 中直接实现 :eqref:`eq_corr2d`。

```{.python .input #conv-layer-the-cross-correlation-operation-1}
%%tab mxnet
def corr2d(X, K):  #@save
    """Compute 2D cross-correlation."""
    h, w = K.shape
    Y = d2l.zeros((X.shape[0] - h + 1, X.shape[1] - w + 1))
    for i in range(Y.shape[0]):
        for j in range(Y.shape[1]):
            Y[i, j] = d2l.reduce_sum((X[i: i + h, j: j + w] * K))
    return Y
```

```{.python .input #conv-layer-the-cross-correlation-operation-1}
%%tab pytorch
def corr2d(X, K):  #@save
    """Compute 2D cross-correlation."""
    h, w = K.shape
    Y = d2l.zeros((X.shape[0] - h + 1, X.shape[1] - w + 1))
    for i in range(Y.shape[0]):
        for j in range(Y.shape[1]):
            Y[i, j] = d2l.reduce_sum((X[i: i + h, j: j + w] * K))
    return Y
```

```{.python .input #conv-layer-the-cross-correlation-operation-1}
%%tab tensorflow
def corr2d(X, K):  #@save
    """Compute 2D cross-correlation."""
    h, w = K.shape
    # Build Y from its entries, so that gradients flow through it
    return tf.stack([
        tf.stack([tf.reduce_sum(X[i: i + h, j: j + w] * K)
                  for j in range(X.shape[1] - w + 1)])
        for i in range(X.shape[0] - h + 1)])
```

```{.python .input #conv-layer-the-cross-correlation-operation-1}
%%tab jax
def corr2d(X, K):  #@save
    """Compute 2D cross-correlation."""
    h, w = K.shape
    Y = jnp.zeros((X.shape[0] - h + 1, X.shape[1] - w + 1))
    for i in range(Y.shape[0]):
        for j in range(Y.shape[1]):
            Y = Y.at[i, j].set((X[i:i + h, j:j + w] * K).sum())
    return Y
```

To verify `corr2d` against our hand calculation in :numref:`fig_correlation`,
we construct the $3 \times 3$ input tensor `X` and $2 \times 2$ kernel `K` and
evaluate `corr2d(X, K)`.

```{.python .input #conv-layer-the-cross-correlation-operation-2}
X = d2l.tensor([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]])
K = d2l.tensor([[0.0, 1.0], [2.0, 3.0]])
corr2d(X, K)
```

The output reproduces :numref:`fig_correlation` entry for entry (and as shown in
:numref:`sec_why-conv`, strict mathematical convolution with a flipped kernel
$\mathbf{K}'$ learns the exact same family of layers, so we follow standard
deep learning terminology and call cross-correlation "convolution").


## Convolutional Layers

### The Layer

A two-dimensional convolutional layer cross-correlates its input with a learned
kernel and adds a scalar bias. Just like our MLP weights in
:numref:`chap_perceptrons`, we initialize the kernel from
$\mathcal{N}(0, 0.01^2)$ and the bias to zero. Below, `Conv2D` registers both
parameters and invokes `corr2d` in its forward pass; a layer with a kernel of
height $h$ and width $w$ is called an $h \times w$ convolutional layer.

```{.python .input #conv-layer-convolutional-layers}
%%tab mxnet
class Conv2D(nn.Block):
    def __init__(self, kernel_size):
        super().__init__()
        self.weight = gluon.Parameter('weight', shape=kernel_size,
                                      init=init.Normal(0.01))
        self.bias = gluon.Parameter('bias', shape=(1,), init=init.Zero())

    def forward(self, x):
        return corr2d(x, self.weight.data()) + self.bias.data()
```

```{.python .input #conv-layer-convolutional-layers}
%%tab pytorch
class Conv2D(nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        self.weight = nn.Parameter(0.01 * torch.randn(kernel_size))
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return corr2d(x, self.weight) + self.bias
```

```{.python .input #conv-layer-convolutional-layers}
%%tab tensorflow
class Conv2D(tf.keras.layers.Layer):
    def __init__(self, kernel_size):
        super().__init__()
        self.weight = self.add_weight(
            name='w', shape=kernel_size,
            initializer=tf.keras.initializers.RandomNormal(stddev=0.01))
        self.bias = self.add_weight(name='b', shape=(1,), initializer='zeros')

    def call(self, inputs):
        return corr2d(inputs, self.weight) + self.bias
```

```{.python .input #conv-layer-convolutional-layers}
%%tab jax
class Conv2D(nnx.Module):
    def __init__(self, kernel_size, rngs=None):
        rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
        self.weight = nnx.Param(
            nnx.initializers.normal(stddev=0.01)(rngs.params(), kernel_size))
        self.bias = nnx.Param(jnp.zeros(1))

    def __call__(self, x):
        return corr2d(x, self.weight) + self.bias
```

与稠密层不同，卷积层不锁定于固定的输入分辨率，因为它的参数只取决于卷积核的大小。完全相同的 $2 \times 2$ 层（共 5 个参数）既能处理我们的 $3 \times 3$ 张量 `X`，也能处理 $6 \times 8$ 图像，分别返回形状为 $2 \times 2$ 与 $5 \times 7$ 的输出：

```{.python .input #conv-layer-the-layer-1}
%%tab mxnet
layer = Conv2D((2, 2))
layer.initialize()
layer(X).shape, layer(d2l.ones((6, 8))).shape
```

```{.python .input #conv-layer-the-layer-1}
%%tab pytorch, tensorflow, jax
layer = Conv2D((2, 2))
layer(X).shape, layer(d2l.ones((6, 8))).shape
```

### Edge Detection
:label:`subsec_edge_detection`

我们现在在一幅 $6 \times 8$ 的合成图像上检验引言中的竖直边缘检测器：中间四列为黑（`0`），外侧各列为白（`1`）。

```{.python .input #conv-layer-object-edge-detection-in-images-1}
%%tab mxnet, pytorch
X = d2l.ones((6, 8))
X[:, 2:6] = 0
X
```

```{.python .input #conv-layer-object-edge-detection-in-images-1}
%%tab tensorflow
X = tf.Variable(tf.ones((6, 8)))
X[:, 2:6].assign(tf.zeros(X[:, 2:6].shape))
X
```

```{.python .input #conv-layer-object-edge-detection-in-images-1}
%%tab jax
X = jnp.ones((6, 8))
X = X.at[:, 2:6].set(0)
X
```

我们定义 $1 \times 2$ 卷积核

$$\mathbf{K} = \begin{bmatrix} 1 & -1 \end{bmatrix}.$$
:eqlabel:`eq_edge_kernel`

在每个位置 $(i, j)$，它计算水平*有限差分* $[\mathbf{X}]_{i,j} - [\mathbf{X}]_{i,j+1}$——亮度水平导数的离散近似（差一个符号）——它在平坦区域内为零，在亮度跳变处出现尖峰。

```{.python .input #conv-layer-object-edge-detection-in-images-2}
K = d2l.tensor([[1.0, -1.0]])
```

把 $6 \times 8$ 的条纹图像 `X` 与 $1 \times 2$ 的水平差分核 `K` 通过 `corr2d(X, K)` 做互相关，得到 $6 \times 7$ 的边缘图 `Y`：

```{.python .input #conv-layer-object-edge-detection-in-images-3}
Y = corr2d(X, K)
Y
```

果然，`Y` 沿白变黑边界输出 `+1`，沿黑变白边界输出 `-1`，其他位置都是 `0`。把完全相同的核作用于转置后的图像（竖直条纹变为水平条纹）得到全零：

```{.python .input #conv-layer-object-edge-detection-in-images-4}
corr2d(d2l.transpose(X), K)
```

显然，`[1, -1]` 只对竖直边缘有响应。检测水平边缘、对角线、角点或纹理则需要完全不同的卷积核。

### Learning a Kernel
:label:`subsec_learning_kernel`

当我们确切知道想要的特征时，手工构造 `[1, -1]` 很容易，但没有工程师能手工指定深度网络中的数千个中间滤波器。梯度 descent 能仅凭输入–输出对 `(X, Y)` 恢复出核 `[1, -1]` 吗？我们用各框架内置的 2D 卷积层（省略偏置，权重以 $\mathcal{N}(0, 0.01^2)$ 初始化）来测试：在 $42$ 个输出条目上以平方误差之和为损失，学习率 $0.03`，训练 `$10$ 个梯度步。由于内置层期望包含批次与通道轴的 4D 张量（:numref:`sec_channels`），我们对 `X` 与 `Y` 相应地重塑。

```{.python .input #conv-layer-learning-a-kernel-1}
%%tab mxnet
conv2d = nn.Conv2D(1, kernel_size=(1, 2), use_bias=False,
                   weight_initializer=init.Normal(0.01))
conv2d.initialize()
# Layers take (example, channel, height, width): one example, one channel
X = X.reshape(1, 1, 6, 8)
Y = Y.reshape(1, 1, 6, 7)
lr = 3e-2  # Learning rate

for i in range(10):
    with autograd.record():
        l = ((conv2d(X) - Y) ** 2).sum()
    l.backward()
    conv2d.weight.data()[:] -= lr * conv2d.weight.grad()
    if i % 3 == 0:
        print(f'step {i}, loss {float(l):.3f}')
```

```{.python .input #conv-layer-learning-a-kernel-1}
%%tab pytorch
conv2d = nn.Conv2d(1, 1, kernel_size=(1, 2), bias=False)
nn.init.normal_(conv2d.weight, std=0.01)
# Layers take (example, channel, height, width): one example, one channel
X = X.reshape((1, 1, 6, 8))
Y = Y.reshape((1, 1, 6, 7))
lr = 3e-2  # Learning rate

for i in range(10):
    l = ((conv2d(X) - Y) ** 2).sum()
    conv2d.zero_grad()
    l.backward()
    with torch.no_grad():
        conv2d.weight -= lr * conv2d.weight.grad
    if i % 3 == 0:
        print(f'step {i}, loss {l:.3f}')
```

```{.python .input #conv-layer-learning-a-kernel-1}
%%tab tensorflow
conv2d = tf.keras.layers.Conv2D(
    1, (1, 2), use_bias=False,
    kernel_initializer=tf.keras.initializers.RandomNormal(stddev=0.01))
# Layers take (example, height, width, channel): one example, one channel
X = tf.reshape(X, (1, 6, 8, 1))
Y = tf.reshape(Y, (1, 6, 7, 1))
lr = 3e-2  # Learning rate

for i in range(10):
    with tf.GradientTape() as tape:
        l = tf.reduce_sum((conv2d(X) - Y) ** 2)
    conv2d.kernel.assign_sub(lr * tape.gradient(l, conv2d.kernel))
    if i % 3 == 0:
        print(f'step {i}, loss {l:.3f}')
```

```{.python .input #conv-layer-learning-a-kernel-1}
%%tab jax
# padding='VALID' evaluates only where the window fits, as corr2d does
conv2d = nnx.Conv(1, 1, kernel_size=(1, 2), use_bias=False, padding='VALID',
                  kernel_init=nnx.initializers.normal(stddev=0.01),
                  rngs=nnx.Rngs(d2l.get_key()))
# Layers take (example, height, width, channel): one example, one channel
X = X.reshape((1, 6, 8, 1))
Y = Y.reshape((1, 6, 7, 1))
lr = 3e-2  # Learning rate

def loss(model, X, Y):
    return ((model(X) - Y) ** 2).sum()

for i in range(10):
    l, grads = nnx.value_and_grad(loss)(conv2d, X, Y)
    conv2d.kernel[...] -= lr * grads.kernel[...]
    if i % 3 == 0:
        print(f'step {i}, loss {l:.3f}')
```

起初损失接近 12（近零的随机核把全部 12 个 $\pm 1$ 边缘像素都漏掉约 1），而在仅仅九步之内就降到 0.01 以下。检查学到的核可以确认它找到了什么：

```{.python .input #conv-layer-learning-a-kernel-2}
%%tab mxnet
d2l.reshape(conv2d.weight.data(), (1, 2))
```

```{.python .input #conv-layer-learning-a-kernel-2}
%%tab pytorch
d2l.reshape(conv2d.weight.data, (1, 2))
```

```{.python .input #conv-layer-learning-a-kernel-2}
%%tab tensorflow
d2l.reshape(conv2d.kernel, (1, 2))
```

```{.python .input #conv-layer-learning-a-kernel-2}
%%tab jax
conv2d.kernel[...].reshape((1, 2))
```

两个条目都落在 `[1, -1]` 附近约 0.02 之内。这个循环中没有任何东西知道"边缘"：给定一个损失信号，梯度下降自己发现了这个滤波器。这里我们用 `Y` 直接监督这一个层；在深度 CNN 中，反向传播仅凭最终任务损失就端到端地学出每一层的卷积核。


## Convolution as Matrix Multiplication
:label:`subsec_conv_matmul`

虽然 `corr2d` 中的嵌套循环让数学一目了然，但在 Python 中每次访问一个输出像素对真实的工作负载来说太慢了。一个经典补救办法——也是库至今仍会从候选算法中挑选的一个——是把互相关改写成一次大型矩阵乘法，这正是 GPU 以峰值速度执行的运算。注意 :numref:`fig_correlation` 中的每个输出条目就是展平的 $k_\textrm{h} k_\textrm{w}$ 元素卷积核与对应的展平输入窗口的点积。取出全部
$(n_\textrm{h}-k_\textrm{h}+1)(n_\textrm{w}-k_\textrm{w}+1)$ 个窗口并按行堆叠成小块矩阵；把它与展平的核相乘，便一次性算出整个互相关。这一标准的布局变换称为 *im2col*（"image to columns"，此处即行）。:numref:`fig_conv_im2col` 在 :numref:`fig_correlation` 的例子上执行了这一变换。

![以一次矩阵乘积表示的 :numref:`fig_correlation` 的互相关。输入的四个 $2 \times 2$ 窗口各成为小块矩阵的一行，与展平的核相乘即得展平的输出。带阴影的格子跟随第一个窗口来到它的行与输出 19。中心像素 4 位于全部四个窗口中，因此出现在每一行。](../img/conv-im2col.svg)
:label:`fig_conv_im2col`

代价是额外的工作区内存，因为每个内部像素最多被复制进 $k_\textrm{h} k_\textrm{w}$ 个小块。下面我们在 :numref:`fig_correlation` 上验证这一次矩阵乘法与 `corr2d` 完全一致：

```{.python .input #conv-layer-convolution-as-matrix-multiplication-1}
X = d2l.tensor([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]])
K = d2l.tensor([[0.0, 1.0], [2.0, 3.0]])
h, w = K.shape
h_o, w_o = X.shape[0] - h + 1, X.shape[1] - w + 1
patches = d2l.stack([d2l.reshape(X[i:i + h, j:j + w], (-1,))
                     for i in range(h_o) for j in range(w_o)])
Y_mat = d2l.reshape(d2l.matmul(patches, d2l.reshape(K, (-1, 1))), (h_o, w_o))
Y_mat, d2l.reduce_sum(d2l.abs(Y_mat - corr2d(X, K)))
```

差异恒为零：一次矩阵乘积完美地复现了 `corr2d`。

等价地，我们也可以把*卷积核*（而非输入）展开成一个稀疏的带状矩阵 $\mathbf{W}$，与展平的图像相乘——这正是 :numref:`fig_why_conv_weight_sharing` 面板 (c) 的二维版本，其中每一行重复同样的一小撮核权重。把卷积看作结构化的稠密层，让我们回到 :numref:`sec_why-conv` 的推导（习题将显式地构造 $\mathbf{W}$）。

## Feature Maps and Receptive Fields

单个卷积层只能看到与核同样大小的小块，而识别完整物体需要整合宽得多的上下文。回想 :numref:`subsec_why-conv-channels`：卷积层的输出被称为*特征图*（如我们的竖直边缘图 `Y`）。对特征图中的任意元素 $x$，其*感受野*是前向传播中取值能够影响 $x$ 的输入图像（或更早一层）的区域——这个术语借自 :numref:`field_visual` 的神经生理学。

### Stacked Layers

在 :numref:`fig_correlation` 中，带阴影的输出 `19` 有一个覆盖 $\mathbf{X}$ 左上四个像素的 $2 \times 2$ 感受野。现在在 $2 \times 2$ 输出 $\mathbf{Y}$ 之上堆叠*第二个* $2 \times 2$ 卷积层，产生单个标量 $z$：$z$ 依赖于 $\mathbf{Y}$ 的全部四个元素，而这四个元素合起来又依赖于 $\mathbf{X}$ 的全部九个元素。堆叠层随深度平滑地扩大感受野。

它增长得多快？每个 $k \times k$ 卷积层比其输入的单个元素多覆盖 $k - 1$ 个像素，因此堆叠核大小为 $k_1, \ldots, k_L$ 的 $L$ 层得到边长为

$$r = 1 + \sum_{i=1}^{L} (k_i - 1).$$

的感受野。对连续 $L$ 个 $3 \times 3$ 层的堆叠，每层加 2 个像素，覆盖 $(2L + 1) \times (2L + 1)$ 个输入：两层后为 $5 \times 5$，三层后为 $7 \times 7$（:numref:`fig_conv_receptive_field`）。这种线性增长其实是件好事，而不是去用巨大卷积核的理由：三个堆叠的 $3 \times 3$ 层达到与单个 $7 \times 7$ 层相同的 $7 \times 7$ 感受野，但参数少得多（每对通道 $3 \times 9 = 27$ 个权重对比 49 个），并且交错使用三次而非一次非线性。

![核大小为 3 的三个一维层之后单个单元的感受野。带阴影的格子是顶部单元所依赖的单元，连线把它们各自与其输入相连。每层把感受野加宽 2，达到 7 个输入。](../img/conv-receptive-field.svg)
:label:`fig_conv_receptive_field`

### Effective Receptive Fields

请记住，$r$ 度量的是*理论*感受野（任何具有通向输出单元路径的输入像素），并没有说明每个像素实际贡献的强弱。:citet:`Luo.Li.Urtasun.ea.2016` 通过直接度量输入梯度发现，*有效*感受野从中心向外以近似高斯钟形急剧衰减，无论网络是否经过训练。深层单元理论上能看到图像的远处，但其敏感性强烈集中在中心附近。

数一数路径就能解释钟形。处于感受野边缘的输入沿单一连接链到达输出单元，而中心输入可以经由中间层走许多条路。:numref:`fig_conv_rf_paths` 为 :numref:`fig_conv_receptive_field` 的塔形结构数出了路径数：中心输入到顶部单元有七条路径，每个边缘输入只有一条。如果所有权重的量级相近，输入的影响力随其路径数增长。

![从每个单元到 :numref:`fig_conv_receptive_field` 顶部单元（核大小为 3 的三个一维层）的路径数。每个计数是其下游各单元计数之和。同一层中较深的格子比其他格子路径更多，条形图重复输入行的计数：1, 3, 6, 7, 6, 3, 1。](../img/conv-rf-paths.svg)
:label:`fig_conv_rf_paths`

Two practical gaps remain in our basic layer: every unpadded convolution shrinks
spatial dimensions while under-sampling border pixels, and a single kernel
detects only one pattern. We address spatial sizing and borders next in
:numref:`sec_padding`, and multi-channel feature maps in :numref:`sec_channels`.

## Summary

A convolutional layer applies two-dimensional cross-correlation with a learned
kernel plus a scalar bias, sliding the kernel across every valid window of the
input. A simple $1 \times 2$ finite-difference kernel `[1, -1]` detects vertical
edges anywhere in an image, and gradient descent recovers those exact weights
from input–output data alone, just as deep CNNs learn entire hierarchies of
filters end to end. Mathematical convolution flips the kernel, making no
difference once kernels are learned. A convolution can be evaluated as a single
matrix multiplication (*im2col*), and stacking $L$ convolutional
layers widens each unit's receptive field linearly by $k_i - 1$ per layer.

## Exercises

1. [code] **Hand-designed kernels.** 手工设计一些卷积核。
    1. 给定方向向量 $\mathbf{v} = (v_1, v_2)$，推导一个检测与 $\mathbf{v}` 正交的边缘（即方向为 `$(v_2, -v_1)$ 的边缘）的边缘检测核。
    1. 推导二阶导数的有限差分算子。图像中的哪些结构对它响应最强？
    1. 要获得 $d$ 阶导数，卷积核的最小尺寸是多少？
    1. 你会如何设计一个模糊核？为什么可能想要使用这样的核？
    1. 加载一张照片，转成单通道，下采样到约 $100 \times 100$ 像素（`corr2d` 在 Python 中循环）。应用边缘检测器、模糊核以及"两倍单位阵减模糊"的锐化核，并把每个结果与原图并排显示。照片的边缘图显示了黑条边缘图无法显示的什么内容？

    *Adapted from Stanford CS231n,
    [Assignment 2](https://cs231n.github.io/assignments2024/assignment2/),
    ConvolutionalNetworks notebook.*

2. [code] **Convolution as a banded matrix.** :numref:`subsec_conv_matmul` 的小块矩阵把输入展开。相反的构造则把卷积核展开。设 $\mathbf{X}$ 为 $4 \times 4$ 输入，$\mathbf{K}$ 为 $3 \times 3$ 卷积核，$\textrm{vec}(\cdot)$ 为逐行展平。
    1. 构造满足 $\mathbf{W}\,\textrm{vec}(\mathbf{X}) = \textrm{vec}(\mathbf{Y})$ 的 $4 \times 16$ 矩阵 $\mathbf{W}$，其中 $\mathbf{Y}` 是 `$\mathbf{X}$ 与 $\mathbf{K}$ 的互相关。$\mathbf{W}$ 的每一行有多少个非零条目？$\mathbf{W}$ 中出现了多少个不同的值？
    1. 在代码中由 `K` 构造 $\mathbf{W}$，并确认该乘积复现 `corr2d(X, K)`。
    1. 对 $n \times n$ 输入与 $k \times k$ 卷积核，分别统计：以稠密数组存储的 $\mathbf{W}$ 的条目数、$\mathbf{W}$ 的非零条目数，以及小块矩阵的条目数。每个计数随 $n$ 如何增长？
    1. 保留 $\mathbf{W}$ 的稀疏模式，但让每一行拥有自己的 $k^2$ 个值。结果是一个局部连接层：即 :numref:`sec_why-conv` 的四阶张量 $\mathsf{V}$，出现在
       $[\mathbf{H}]_{i,j} = [\mathbf{U}]_{i,j} + \sum_{a,b} [\mathsf{V}]_{i,j,a,b}[\mathbf{X}]_{i+a,j+b}$ 中，
       并在平移等变性绑定权重之前限制于偏移 $(a, b)$ 的 $k \times k$ 窗口内。对 $n \times n$ 输入，统计这一层、同输入输出形状的全连接层以及卷积各自的参数量。

    *Adapted from CMU 11-785,
    [Homework 2 Part 1](https://deeplearning.cs.cmu.edu/S21/index.html).*

3. [code] **Effective receptive field.** ● The theoretical receptive
   field $r$ of this section bounds which inputs *can* influence an
   output; the effective receptive field measures how much
   they actually do :cite:`Luo.Li.Urtasun.ea.2016`. Build a stack of $L$
   single-channel $3 \times 3$ convolutional layers with no
   padding, no bias, and no nonlinearity on a $32 \times 32$ input, using
   the built-in layer of :numref:`subsec_learning_kernel`. Draw every
   kernel entry independently from a standard normal distribution.
    1. For $L = 3$ and a single draw of the kernels, backpropagate a unit
       gradient from an output unit near the center of the last layer to
       the input and plot the magnitude of the input gradient. Compare its
       support with the $7 \times 7$ theoretical receptive field, and say
       where the magnitude is largest.
    1. Average the squared input gradient over 500 draws of the kernels,
       for $L = 3$ and for $L = 10$. Sum each averaged map over its rows
       and normalize the resulting column profile to sum to one. How does
       the ratio of the profile's standard deviation to the theoretical
       side length $2L + 1$ change with depth?
    1. :numref:`fig_conv_rf_paths` counts the paths for $L = 3$ in one
       dimension. Show that for general $L$ the expected squared input
       gradient, summed over rows, is proportional to the convolution of
       $L$ copies of the vector $(1, 1, 1)$. Derive how the standard
       deviation of the normalized profile grows with $L$.

4. [code] **Backward pass of a convolution.** ● Let $\mathbf{Y}$ be the
   single-channel cross-correlation of an input $\mathbf{X}$ with a kernel
   $\mathbf{K}$, as computed by `corr2d`, and let $\ell$ be a scalar loss
   that depends on $\mathbf{X}$ and $\mathbf{K}$ only through $\mathbf{Y}$.
    1. Derive $\partial \ell/\partial \mathbf{K}$ and
       $\partial \ell/\partial \mathbf{X}$ in terms of
       $\partial \ell/\partial \mathbf{Y}$, in the style of the
       backpropagation equations of :numref:`sec_backprop`.
    1. Implement your expression for $\partial \ell/\partial \mathbf{K}$
       without automatic differentiation for the loss
       $\ell = \sum_{i,j} G_{ij} Y_{ij}$, where $\mathbf{G}$ is a fixed
       random matrix of the shape of $\mathbf{Y}$. Compare it with a
       centered finite-difference gradient with step size $10^{-2}$ on a
       small random `X` and `K`, and report the largest relative error.
    1. Check your expression for $\partial \ell/\partial \mathbf{K}$
       against the kernel gradient that automatic differentiation
       computes in the experiment of :numref:`subsec_learning_kernel`.

    *Adapted from Michael Nielsen,
    [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/chap6.html),
    Chapter 6, and Stanford CS231n,
    [Assignment 2](https://cs231n.github.io/assignments2024/assignment2/),
    ConvolutionalNetworks notebook.*

:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/65)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/66)
:end_tab:

:begin_tab:`tensorflow`
[Discussions](https://d2l.discourse.group/t/271)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/17996)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §6.2]{.kicker}

Convolutions for Images<br>**2D cross-correlation · edge detection · learned kernels · im2col · receptive fields**
:::
:::

::: {.slide title="Detecting Local Edges Across an Image"}
[Motivation & Core Mental Model]{.kicker}

::: {.cols .vc}
::: {.col}
- **Synthetic $6 \times 8$ test image:** White outer columns (`1`) surrounding a 4-column black vertical band (`0`).
- **Horizontal finite difference:** Sweeping $\mathbf{K} = [1, -1]$ computes $[\mathbf{X}]_{i,j} - [\mathbf{X}]_{i,j+1}$, firing `+1` at white-to-black and `-1` at black-to-white edges.
- **Learning vs. hand-crafting:** Deep CNNs discover thousands of such kernels automatically via gradient descent.
:::

::: {.col .fig .big}
@fig:ch06-cnn-vertical-edge-motiv
:::
:::
:::

::: {.slide title="The 2D Cross-Correlation Operation"}
[Sliding-Window Inner Products]{.kicker}

Given an $n_\textrm{h} \times n_\textrm{w}$ input matrix $\mathbf{X}$ and a $k_\textrm{h} \times k_\textrm{w}$ kernel $\mathbf{K}$, the 2D cross-correlation $\mathbf{Y} = \mathbf{X} \star \mathbf{K}$ places the window's top-left corner at $(i, j)$ and sums elementwise products:

::: {.cols .vc}
::: {.col}
$$[\mathbf{Y}]_{i, j} = \sum_{a=0}^{k_\textrm{h}-1} \sum_{b=0}^{k_\textrm{w}-1} [\mathbf{K}]_{a, b}\, [\mathbf{X}]_{i+a, j+b}$$

- **Top-left anchor:** Zero-based indices $a, b \ge 0$ match array indexing in code and handle even-sized kernels (like $2 \times 2$ or $1 \times 2$) cleanly.
- **Shaded top-left output $(0,0)$:**
  $0\cdot 0 + 1\cdot 1 + 3\cdot 2 + 4\cdot 3 = 19$.
:::

::: {.col .fig}
![](../img/correlation.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="Valid Window Positions and Output Spatial Shape"}
[Why Unpadded Convolutions Shrink the Grid]{.kicker}

::: {.cols .vc}
::: {.col}
$$\textrm{Output shape} = (n_\textrm{h} - k_\textrm{h} + 1) \times (n_\textrm{w} - k_\textrm{w} + 1)$$

- **Valid window placements:** A $k_\textrm{h} \times k_\textrm{w}$ window fits inside an $n_\textrm{h} \times n_\textrm{w}$ grid at $n - k + 1$ positions per axis.
- **Shape examples:** $3 \times 3 \star 2 \times 2 \to 2 \times 2$ ($19, 25, 37, 43$); $28 \times 28 \star 5 \times 5 \to 24 \times 24$.
:::

::: {.col .fig}
@fig:ch06-cnn-valid-window-shrinkage
:::
:::
:::

::: {.slide title="Implementing 2D Cross-Correlation in Code"}
[Direct Nested-Loop Implementation]{.kicker}

The function `corr2d` allocates the $(n_\textrm{h} - k_\textrm{h} + 1) \times (n_\textrm{w} - k_\textrm{w} + 1)$ output tensor and computes each entry as the sum of `X[i:i+h, j:j+w] * K`:

@conv-layer-the-cross-correlation-operation-1

::: {.d2l-note}
Each iteration slices a $k_\textrm{h} \times k_\textrm{w}$ sub-window of `X`, multiplies elementwise with `K`, and reduces via `sum`.
:::
:::

::: {.slide title="Verifying corr2d and the Flipped-Kernel Equivalence"}
[Cross-Correlation vs. Mathematical Convolution]{.kicker}

::: {.cols .vc}
::: {.col}
@conv-layer-the-cross-correlation-operation-2

- **180° flipped kernel $\mathbf{K}'$:** Cross-correlating with $\mathbf{K}$ equals convolving with $[\mathbf{K}']_{a,b} = [\mathbf{K}]_{-a,-b}$.
- **Identical learned class:** Frameworks compute cross-correlation and call it convolution.
:::

::: {.col .fig}
@fig:ch06-cnn-flipped-kernel-equiv
:::
:::
:::

::: {.slide title="Building a 2D Convolutional Layer Module"}
[Learnable Kernel Weights Plus Scalar Bias]{.kicker}

A convolutional layer wraps `corr2d` with a learnable $k_\textrm{h} \times k_\textrm{w}$ weight parameter (initialized from $\mathcal{N}(0, 0.01^2)$) and a scalar bias (initialized to $0$):

@conv-layer-convolutional-layers
:::

::: {.slide title="Resolution Independence of Convolutional Layers"}
[Fixed Parameters Across Arbitrary Input Sizes]{.kicker}

::: {.cols .vc}
::: {.col}
@conv-layer-the-layer-1

- **Decoupled from $H \times W$:** The exact same 5 parameters ($2 \times 2$ kernel + 1 bias) process $3 \times 3$, $6 \times 8$, or megapixel inputs without reshaping weights.
:::

::: {.col .fig}
@fig:ch06-cnn-resolution-independence
:::
:::
:::

::: {.slide title="Constructing a Synthetic Vertical-Edge Image"}
[A 6×8 Binary Test Pattern]{.kicker}

We construct the $6 \times 8$ test image `X` with ones on the left and right borders and zeros across the middle four columns (`X[:, 2:6] = 0`):

@conv-layer-object-edge-detection-in-images-1

- **Piecewise-constant columns:** Intensity is constant (`1` or `0`) within columns $0\text{--}1$, $2\text{--}5$, and $6\text{--}7$, jumping only between columns $1 \to 2$ and $5 \to 6$.
:::

::: {.slide title="Applying the Horizontal Finite-Difference Kernel"}
[用 K = [1, -1] 检测竖直边缘]{.kicker}

把 `X` 与 $1 \times 2$ 卷积核 $\mathbf{K} = \begin{bmatrix} 1 & -1 \end{bmatrix}$ 做互相关，在每个水平相邻对上计算 $[\mathbf{Y}]_{i,j} = [\mathbf{X}]_{i,j} - [\mathbf{X}]_{i,j+1}$：

@conv-layer-object-edge-detection-in-images-2

@conv-layer-object-edge-detection-in-images-3

- **带符号的边缘图：** 第 1 列输出 `+1`（白变黑），第 5 列输出 `-1`（黑变白），所有恒定的内部列均为 `0`。
:::

::: {.slide title="Orientation Selectivity of Edge Kernels"}
[为什么一个核无法检测所有方向]{.kicker}

::: {.cols .vc}
::: {.col}
@conv-layer-object-edge-detection-in-images-4

- **对水平边缘失明：** 转置 `X`（`X.T`）使水平相邻像素相同，因此 $[1, -1]$ 输出全零。
- **滤波器组（§{sec_channels}）：** 视觉层学习并行的通道，分别对应水平、竖直与对角方向。
:::

::: {.col .fig}
@fig:ch06-cnn-orientation-selectivity
:::
:::
:::

::: {.slide title="Learning an Edge Detector via Gradient Descent"}
[在内置卷积层上用 (X, Y) 做监督]{.kicker}

::: {.cols .vc}
::: {.col}
@conv-layer-learning-a-kernel-1
:::

::: {.col .fig .narrow}
@fig:ch06-cnn-learning-edge-loop

- **4D 框架张量：** 把 `X` 与 `Y` 重塑为 4D 张量（一个样本、一个通道），在 $\eta = 0.03$ 下最小化 $\mathcal{L} = \|\hat{\mathbf{Y}} - \mathbf{Y}\|_2^2$。
:::

:::
:::

::: {.slide title="Inspecting the Learned Kernel Weights"}
[为什么初始损失是 12、卷积核收敛到 [1, -1]]{.kicker}

::: {.cols .vc}
::: {.col}
@conv-layer-learning-a-kernel-2

- **为什么损失从 $12.0$ 开始：** 近零的权重预测 $\hat{Y} \approx 0$，漏掉 `Y` 中十二个 $\pm 1$ 的边缘像素（$12 \times 1^2 = 12$）。
- **10 步内收敛：** 梯度下降自动从数据中恢复出 $[0.99, -0.99]$。
:::

::: {.col .fig}
@fig:ch06-cnn-kernel-gd-convergence
:::
:::
:::

::: {.slide title="Fast Execution: Convolution via Matrix Multiplication"}
[im2col（图像到列）变换]{.kicker}

::: {.cols .vc}
::: {.col}
@conv-layer-convolution-as-matrix-multiplication-1

- **单次稠密 GEMM：** 把每个 $k_\textrm{h} \times k_\textrm{w}$ 窗口展平为 `patches` $\in \mathbb{R}^{(h_\textrm{o} w_\textrm{o}) \times (k_\textrm{h} k_\textrm{w})}$ 的一行，并与 $\textrm{vec}(\mathbf{K})$ 相乘。
:::

::: {.col .fig}
@fig:ch06-cnn-im2col-gemm

- **权衡：** 换来 GPU Tensor Core 的峰值速度，代价是 $k_\textrm{h} k_\textrm{w}\times$ 的小块工作区重复。
:::
:::
:::

::: {.slide title="Dual View: Unrolling the Kernel into a Banded Matrix"}
[Toeplitz 权重矩阵乘法]{.kicker}

与其把输入图像展开成重复的小块，我们可以把*卷积核*展开成稀疏带状矩阵 $\mathbf{W}$，与展平的输入向量 $\textrm{vec}(\mathbf{X})$ 相乘：

![](../img/why-conv-weight-sharing.svg){.nostretch width=46% fig-align="center"}

- **矩阵–向量形式：** $\textrm{vec}(\mathbf{Y}) = \mathbf{W}\,\textrm{vec}(\mathbf{X})$，其中 $\mathbf{W}` 有 `$(n_\textrm{h}-k_\textrm{h}+1)(n_\textrm{w}-k_\textrm{w}+1)$ 行、$n_\textrm{h} n_\textrm{w}$ 列。
- **与 §{sec_why-conv} 及反向传播的联系：** $\mathbf{W}$ 的每一行都是同样的 $k_\textrm{h} k_\textrm{w}$ 个核条目沿列平移（面板 c），使得关于 $\mathbf{X}$ 的反向传播就是乘以 $\mathbf{W}^\top$（一个转置卷积）。
:::

::: {.slide title="Feature Maps and Receptive Fields Across Depth"}
[堆叠层中感受野的线性增长]{.kicker}

单元的**感受野**是原始输入图像中其像素能在前向传播中影响该单元激活的区域：

::: {.cols .vc}
::: {.col}
- **单层（$L=1$）：** $k_1 \times k_1$ 核看到 $k_1 \times k_1$ 的输入小块。
- **堆叠 $L$ 个步幅为 1 的层：** 核大小为 $k_i$ 的第 $i$ 层沿每个轴比第 $i-1$ 层的单个元素多覆盖 $k_i - 1$ 个像素：
  $$r = 1 + \sum_{i=1}^{L} (k_i - 1)$$
- **$L$ 个堆叠的 $3 \times 3$ 层：** 每层加 $3 - 1 = 2$ 个像素，边长 $r = 2L + 1$（$3 \to 5 \to 7$）。
:::

::: {.col .fig}
![](../img/conv-receptive-field.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="Why Deep Stacks of 3×3 Kernels Beat One Large Kernel"}
[参数效率与非线性的表达能力]{.kicker}

::: {.cols .vc}
::: {.col}
- **匹配的 $7 \times 7$ 感受野：** 三个堆叠的 $3 \times 3$ 层（$r = 1 + 2 + 2 + 2 = 7$）看到与一个 $7 \times 7$ 层完全相同的 $7 \times 7$ 小块。
- **参数少 45%：** 跨 $c$ 个通道用 $3 \times 9 c^2 = 27 c^2$ 个权重，而非 $49 c^2$。
- **更强的表达力：** 复合 **3 次非线性激活**而非 1 次（§{sec_blocks} 中 VGG 的核心设计规则）。
:::

::: {.col .fig .big}
@fig:ch06-cnn-stacked-3x3-vs-7x7
:::
:::
:::

::: {.slide title="Theoretical vs. Effective Receptive Fields"}
[敏感性随中心呈高斯衰减]{.kicker}

::: {.cols .vc}
::: {.col}
- **理论感受野（$r = 2L+1$）：** 至少有一条路径通向输出单元的所有像素的包围盒。
- **中心极限定理：** 中心像素经由指数级多的路径相连，而角落像素只有 **1 条路径**。
- **有效感受野（Luo 等，2016）：** 输入梯度幅值 $\partial y / \partial \mathbf{X}$ 以标准差 $\sigma \propto \sqrt{L}$ 的高斯钟形衰减。
:::

::: {.col .fig .big}
@fig:ch06-cnn-effective-rf-gaussian
:::
:::
:::

::: {.slide title="Concept Check: Cross-Correlation & Receptive Fields"}
[概念检测]{.kicker}

Test your understanding of output shapes, `im2col`, and receptive-field arithmetic:

1. **im2col matrix dimensions:** You apply an unpadded $3 \times 3$ single-channel kernel to a $10 \times 10$ image via `im2col`. What is the output spatial shape, and what are the exact dimensions of the `patches` matrix and flattened kernel vector?
2. **Depth to span Fashion-MNIST:** At stride 1, how many stacked $3 \times 3$ layers are required so a single unit's theoretical receptive field spans an entire $28 \times 28$ image? How many with $5 \times 5$ layers?
3. **Edge-loss boundary shift:** In our $6 \times 8$ vertical-edge learning experiment, why did the loss start at $\approx 12$, and what would the initial loss be if the black band extended all the way to the right edge (`X[:, 2:8] = 0`)?

::: {.d2l-note .fragment .fade-up}
**答案：**
(1) 输出形状为 $(10-3+1) \times (10-3+1) = 8 \times 8$（$64$ 个输出）。`patches` 矩阵的形状为 $(64, 9)$，与 $(9, 1)$ 的核向量相乘。
(2) 对 $3 \times 3$：$2L + 1 \ge 28 \implies L = 14$ 层。对 $5 \times 5$：$4L + 1 \ge 28 \implies L = 7$ 层。
(3) 6 行中的每一行都有两个 $\pm 1$ 边缘（$6 \times 2 \times 1^2 = 12$）。把黑带延伸到右边框会消除右侧的黑变白边缘，每行只剩一个边缘，初始损失减半到约 $6$。
:::
:::

::: {.slide title="Summary & Key Takeaways"}
[小节综合]{.kicker}

::: {.cols .vc}
::: {.col}
- **2D 互相关与边缘学习：** 在有效窗口上滑动 $\mathbf{K}$（$(n_\textrm{h}-k_\textrm{h}+1)\times(n_\textrm{w}-k_\textrm{w}+1)$）；梯度下降 10 步学出 $[1, -1]$。
- **im2col 矩阵乘法：** 以 $k_\textrm{h} k_\textrm{w}\times$ 的小块重复为代价，换取 GPU GEMM 的峰值吞吐。
- **堆叠感受野：** 对 $3 \times 3$ 堆叠，$r = 1 + \sum (k_i - 1) = 2L+1$，敏感性在中心呈高斯分布。
:::

::: {.col .fig .big}
@fig:ch06-cnn-conv-layer-summary
:::
:::
:::
