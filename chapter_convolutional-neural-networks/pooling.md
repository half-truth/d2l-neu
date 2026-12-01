```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# Pooling
:label:`sec_pooling`

卷积层回答的是局部问题（像素 $(i, j)$ 处是否有边缘），而分类器必须回答关于整幅图像的全局问题。从局部特征图跨越到全局预测，既需要宽的空间覆盖（:numref:`subsec_stride_rf`），也需要对微小空间平移的鲁棒性，使一像素的相机抖动不至于改变预测。

*池化层*同时服务于这两个目标而不增加可学习参数：它在每个通道上独立滑动窗口，并用*最大值*或*平均值*汇总每个小块。由于小块内的最大值只要峰值响应仍留在该块内就保持不变，局部池化提供了对小平移的*容忍度*；而横跨整张特征图的*全局池化*则把空间坐标压缩成单个按通道的向量。
```{.python .input #pooling}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #pooling}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #pooling}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #pooling}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #pooling-1}
%%tab tensorflow, jax
from functools import partial
```

## Maximum Pooling and Average Pooling

与卷积层一样，池化算子在其输入上滑动一个固定形状的窗口（*池化窗口*），并在每个位置计算单个标量输出。不过与卷积不同，池化层没有可学习的核权重：它对窗口内的元素施加固定的确定性归约。*最大池化*（简称 *max-pooling*）返回窗口中最大的条目，而*平均池化*返回它们的算术平均。

![池化窗口形状为 $2\times 2$ 的最大池化。带阴影的部分是第一个输出元素以及为计算它而用到的输入张量元素：$\max(0, 1, 3, 4)=4$。](../img/pooling.svg)
:label:`fig_pooling`

在 :numref:`fig_pooling` 中，一个 $2\times2$ 窗口以步幅 1 在 $3\times3` 输入上滑动，从左到右、从上到下。由于窗口沿每个轴只能放在两个位置，输出形状为 `$2\times2$，各条目由每个窗口的最大值给出：

$$
\begin{aligned}
\max(0, 1, 3, 4) &= 4,\\
\max(1, 2, 4, 5) &= 5,\\
\max(3, 4, 6, 7) &= 7,\\
\max(4, 5, 7, 8) &= 8.
\end{aligned}
$$

注意，九个输入条目中有五个（0、1、2、3、6）从来不是任何窗口的最大值。轻微扰动它们不会使输出发生任何改变，因为最大池化只取决于每个窗口中的"获胜"元素。同样的滑动窗口构造可以直接推广到任意 $k_\textrm{h} \times k_\textrm{w}$ 的池化窗口。

下面我们在 `pool2d` 中实现二维池化的前向传播。它的嵌套循环与 :numref:`sec_conv_layer` 的 `corr2d` 一一对应，只是把加权内积换成了 `max` 或 `mean`。我们还提供一个 `stride` 参数，以便接下来考察下采样。

```{.python .input #pooling-maximum-pooling-and-average-pooling-1}
%%tab mxnet, pytorch
def pool2d(X, pool_size, mode='max', stride=1):
    k_h, k_w = pool_size
    Y = d2l.zeros(((X.shape[0] - k_h) // stride + 1,
                   (X.shape[1] - k_w) // stride + 1))
    for i in range(Y.shape[0]):
        for j in range(Y.shape[1]):
            window = X[i * stride: i * stride + k_h,
                       j * stride: j * stride + k_w]
            Y[i, j] = window.max() if mode == 'max' else window.mean()
    return Y
```

```{.python .input #pooling-maximum-pooling-and-average-pooling-1}
%%tab tensorflow
def pool2d(X, pool_size, mode='max', stride=1):
    k_h, k_w = pool_size
    reduce = tf.reduce_max if mode == 'max' else tf.reduce_mean
    # Build Y from its entries, so that gradients flow through it
    return tf.stack([
        tf.stack([reduce(X[i: i + k_h, j: j + k_w])
                  for j in range(0, X.shape[1] - k_w + 1, stride)])
        for i in range(0, X.shape[0] - k_h + 1, stride)])
```

```{.python .input #pooling-maximum-pooling-and-average-pooling-1}
%%tab jax
def pool2d(X, pool_size, mode='max', stride=1):
    k_h, k_w = pool_size
    Y = jnp.zeros(((X.shape[0] - k_h) // stride + 1,
                   (X.shape[1] - k_w) // stride + 1))
    for i in range(Y.shape[0]):
        for j in range(Y.shape[1]):
            window = X[i * stride: i * stride + k_h,
                       j * stride: j * stride + k_w]
            Y = Y.at[i, j].set(window.max() if mode == 'max'
                               else window.mean())
    return Y
```

在 :numref:`fig_pooling` 的 $3\times3$ 张量上测试 `pool2d`，确认最大池化给出 4、5、7、8。

```{.python .input #pooling-maximum-pooling-and-average-pooling-2}
X = d2l.tensor([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]])
pool2d(X, (2, 2))
```

在同一输入上改用平均池化，返回四个窗口的平均值 2、3、5、6。

```{.python .input #pooling-maximum-pooling-and-average-pooling-3}
pool2d(X, (2, 2), 'avg')
```

## Tolerance to Small Shifts

池化到底能吸收多大的空间平移？让我们检验最简单的设定。步幅为 2 的 $2\times2$ 池化层把输入划分为不重叠的 $2\times2$ 块，并用单个值汇总每块。设想一张 $4\times4$ 特征图，其中只有一个值为 1 的非零响应（如同在孤立边缘处激发的边缘检测器），并让该响应在行 1 上每次移动一个像素。下面我们在三个连续的列位置上比较最大池化与平均池化的输出。

```{.python .input #pooling-tolerance-to-small-shifts}
def single_response(i, j, n=4):
    """An n x n feature map that is 1 at (i, j) and 0 elsewhere."""
    return d2l.tensor([[float(r == i and c == j) for c in range(n)]
                       for r in range(n)])

for j in range(3):
    Z = single_response(1, j)
    print(f'response at (1, {j}): max',
          d2l.numpy(pool2d(Z, (2, 2), stride=2)).tolist(),
          'avg', d2l.numpy(pool2d(Z, (2, 2), 'avg', stride=2)).tolist())
```

把响应从第 0 列移到第 1 列，两个池化输出都完全不变，因为两个位置都落在同一个 $2\times2` 块内。再向右移一个像素到第 2 列就跨越了块边界，使池化后的响应跳到相邻的输出格。因此，只要响应仍留在其块内（占全部起始列的一半），一像素的水平平移就会被吸收，否则输出平移一个位置。所以，局部池化使表示对某些小平移*容忍*，而非严格不变。:numref:`fig_pooling_shift` 展示了全部四个列位置上的最大池化输出。

![单个响应在 $4\times4$ 特征图的四列中移动（上）、其步幅 2 的 $2\times2$ 最大池化图（中）及其全局最大值（下）。粗线标出池化块。当响应留在其块内时，池化后的响应保持不动；当它跨入下一块时则跳变；全局最大值从不移动。](../img/pooling-shift.svg)
:label:`fig_pooling_shift`

还要注意最大池化与平均池化汇总小块的方式有何不同。最大池化在块内任何位置都保留激活的完整强度（1），实际上在问"该特征是否出现在这个邻域的某处"。平均池化输出 0.25，因为特征只占四格之一——它度量的是特征的空间覆盖率，会把孤立的强响应与其零值邻居稀释。

以步幅 2 下采样还引入了一个微妙的信号处理风险：当特征跨越采样边界时。在极端情形下，对高频交替信号 $1, 0, 1, 0, \ldots$ 每隔一个取样本，仅因一个像素的平移就会得到全 1 或全 0。这种失真——每当信号变化快于采样率所能分辨时就发生——被称为*混叠*（aliasing），它影响每一个步幅为 2 的下采样器，无论池化还是卷积。在下采样前施加一个小型平滑滤波器可以缓解混叠 :cite:`zhang2019making`，下文的习题将探讨这一技术。

从历史上看，平移容忍正是池化的最初动机。Fukushima 的 Neocognitron :cite:`Fukushima.1980` 让每一层特征检测细胞与类似池化的细胞配对——只要特征出现在局部邻域的任何位置，后者就激发。最大池化的早期版本出现在语音识别中 :cite:`Yamaguchi.Sakamoto.Akabane.ea.1990`，随后最大池化在计算神经科学中被提出，作为视觉皮层层级式证据聚合的模型 :cite:`Riesenhuber.Poggio.1999`。

## Global Pooling

我们在 :numref:`sec_why-conv` 中想要的、判断哇蜘是否出现在图像*任何地方*的完整平移不变性又如何？正如刚才所见，小的固定窗口无法保证这一点。把池化窗口扩大到覆盖每张特征图的*全部*空间范围就可以：无论响应位于何处，所有空间位置上的最大值或均值都给出完全相同的标量（:numref:`fig_pooling_shift` 的底行）。这一操作称为*全局池化*（global pooling），它把每个通道压缩成一个数。


不过在完整的 CNN 中，全局池化位于零填充的卷积层之上，而后者只在远离图像边界处严格平移等变（:numref:`sec_why-conv`）。如 :numref:`subsec_padding_values` 所见，内部像素参与 $3 \times 3$ 卷积核的全部九个窗口，而边框像素只参与六个（角落像素四个），因此虽然对孤立响应的全局最大值在各列间保持不变，全局平均却会在特征移动到填充边框上时下降。因此，以全局池化收尾的步幅为 1 的卷积堆叠，对使显著内容远离边界的平移是严格不变的，否则近似不变。带步幅的层会削弱这一保证：由于前面遇到的混叠，此时只有步幅乘积整数倍的平移才严格不变。

在 :numref:`chap_modern_cnn` 的现代架构中，池化的两种角色常常被分开。中间的空间下采样常由步幅为 2 的卷积处理——它们学习如何为每个窗口加权，而非固守固定的最大或平均——而网络在最终的线性分类器之前以*全局平均池化*收尾 :cite:`Lin.Chen.Yan.2013`。我们将在下一节构建的经典架构 LeNet 则早于这两种惯例。

## Padding and Stride

由于池化以与卷积完全相同的方式在空间网格上滑动窗口，深度学习框架用同样的窗口形状、填充与步幅参数来配置池化层，且输出形状服从与 :numref:`sec_padding` 完全相同的公式：对长度为 $n$ 的轴以窗口大小 $k$、步幅 $s$、每侧填充 $p$ 个像素，得到该轴上 $\lfloor(n+2p-k)/s\rfloor+1$ 个输出。唯一微妙的差别是*什么值*填充边框。为了用内置池化层演示这些行为，我们先构造一个四维张量，其中有一张条目为 0 到 15 的 $4\times4$ 特征图。

```{.python .input #pooling-padding-and-stride-1}
%%tab mxnet, pytorch
# (example, channel, height, width)
X = d2l.reshape(d2l.arange(16, dtype=d2l.float32), (1, 1, 4, 4))
X
```

```{.python .input #pooling-padding-and-stride-1}
%%tab tensorflow, jax
# (example, height, width, channel), as in the previous sections
X = d2l.reshape(d2l.arange(16, dtype=d2l.float32), (1, 4, 4, 1))
X
```

由于池化通常用于汇总不重叠的区域，大多数框架默认把步幅设为池化窗口大小，使窗口不重叠地铺满输入。在我们的 $4\times4$ 输入上，步幅为 3 的 $3\times3$ 窗口只能放下一次，返回左上 $3\times3$ 块的最大值（10）。由于池化没有可学习权重，该层不需要参数初始化。

:begin_tab:`jax`
但函数 `nnx.max_pool` 默认步幅为 1，因此我们显式传入 `strides`。
:end_tab:

```{.python .input #pooling-padding-and-stride-2}
%%tab mxnet
pool = nn.MaxPool2D(3)  # The stride defaults to the window shape
pool(X)
```

```{.python .input #pooling-padding-and-stride-2}
%%tab pytorch
pool = nn.MaxPool2d(3)  # The stride defaults to the window shape
pool(X)
```

```{.python .input #pooling-padding-and-stride-2}
%%tab tensorflow
pool = tf.keras.layers.MaxPool2D(3)  # The stride defaults to the window
pool(X)
```

```{.python .input #pooling-padding-and-stride-2}
%%tab jax
# The stride of nnx.max_pool defaults to 1, so we set it to the window shape
nnx.max_pool(X, window_shape=(3, 3), strides=(3, 3))
```

We can override these defaults whenever we want overlapping windows or
explicit padding. Setting padding to 1 and stride to 2 produces an output of
size $\lfloor(4+2-3)/2\rfloor+1 = 2$ along both height and width.

```{.python .input #pooling-padding-and-stride-3}
%%tab mxnet
pool = nn.MaxPool2D(3, padding=1, strides=2)
pool(X)
```

```{.python .input #pooling-padding-and-stride-3}
%%tab pytorch
pool = nn.MaxPool2d(3, padding=1, stride=2)
pool(X)
```

```{.python .input #pooling-padding-and-stride-3}
%%tab tensorflow
# Keras pooling layers pad only 'valid' or 'same'; tf.nn.max_pool2d takes
# the padding of each axis explicitly
pool = partial(tf.nn.max_pool2d, ksize=3, strides=2,
               padding=[[0, 0], [1, 1], [1, 1], [0, 0]])
pool(X)
```

```{.python .input #pooling-padding-and-stride-3}
%%tab jax
# One (before, after) pair of padding for each spatial axis
pool = partial(nnx.max_pool, window_shape=(3, 3), strides=(2, 2),
               padding=((1, 1), (1, 1)))
pool(X)
```

池化层的填充边框应该填什么值？在卷积中，零是天然的中性元素，因为乘以零对加权和没有贡献。但对最大池化而言，中性元素是
$-\infty$：填充格永远不可能胜过真实激活，从而保证每个输出等于其窗口内真实输入条目的最大值。在上面的例子里，窗口覆盖真实行列为 $\{0, 1\}$ 与
$\{1, 2, 3\}$，得到 5、7、13、15。用 $-\infty$ 填充还保持了*值*上的平移等变性：给每个输入条目加一个常数，会使每个池化输出平移完全相同的常数。我们可以在条目全为严格负数的 `X - 16` 上验证这一点。

```{.python .input #pooling-padding-and-stride-5}
pool(X - 16)
```

Every output decreases by exactly 16, as expected. Had the layer padded with
zeros instead, the three windows touching the border would have returned 0,
corrupting the result simply because 0 happens to be larger than all negative
inputs.

Average pooling has no analogous neutral constant. Including padded zeros in
the denominator biases border averages toward 0; the cleaner alternative is to
divide only by the count of real input entries falling inside each window.

:begin_tab:`mxnet, pytorch, jax`
Average pooling here counts the padded zeros by default
(`count_include_pad=True`); `count_include_pad=False` averages only the real
entries.
:end_tab:

:begin_tab:`tensorflow`
`tf.keras.layers.AvgPool2D` with `padding='same'` averages only the real
entries under each window.
:end_tab:

## Multiple Channels

Whereas a convolutional layer mixes information across all input channels by
summing over them (:numref:`sec_channels`), a pooling layer operates
independently on each channel. Consequently, the output always has the exact
same number of channels as the input. To verify this behavior, we concatenate
`X` and `X + 1` along the channel axis to create a two-channel tensor.

```{.python .input #pooling-multiple-channels-1}
%%tab mxnet, pytorch
X = d2l.concat((X, X + 1), 1)
X
```

```{.python .input #pooling-multiple-channels-1}
%%tab tensorflow, jax
X = d2l.concat([X, X + 1], 3)  # the channel axis is last
X
```

Applying our earlier pooling operation (padding 1, stride 2) yields two output
channels: the first reproduces 5, 7, 13, and 15, while the second returns the
same values incremented by 1.

```{.python .input #pooling-multiple-channels-2}
pool(X)
```

:begin_tab:`tensorflow, jax`
The result is in the channels-last layout, so the two channels appear side
by side in the last axis.
:end_tab:

Because pooling has no learnable weights, it discovers no patterns on its
own; it can only summarize the features detected by preceding convolutional
layers. With convolutions, padding, stride, dilation, multi-channel feature
maps, and pooling all in hand, we now have every building block needed to
assemble and train a complete convolutional neural network and compare it
directly against our earlier MLPs.

## Summary

池化层用最大值或平均值汇总输入特征图的每个空间窗口。它们不引入任何可学习参数，独立处理每个通道，并遵循与卷积完全相同的填充与步幅输出形状规则；最大池化用 $-\infty$ 填充边框，使填充位置永远不影响最大值。步幅为 2 的 $2\times2$ 池化层沿每个轴把空间分辨率减半，并吸收停留在小块内部的小平移，但当响应跨越块边界时仍会跳变。最大池化保留邻域内的峰值激活，而平均池化把孤立峰值在整个窗口内稀释。最后，全局池化把每张完整的特征图压缩成单个标量。在步幅为 1 的层之上，它对内部图案给出完整的平移不变性（在填充边框附近为近似不变）；配合带步幅的层，则只有步幅乘积整数倍的平移才严格不变。

## Exercises

1. **Pooling alternatives.**
    1. 我们需要单独的最小池化层吗，还是可以用本节已有的运算来表达它？
    1. 温度为 $\tau > 0$ 的*softmax 池化*把窗口条目 $x_1, \ldots, x_m$ 替换为它们的 softmax 加权平均
       $$\sum_{i=1}^m x_i \frac{\exp(x_i / \tau)}{\sum_{j=1}^m \exp(x_j / \tau)}.$$
       求其在 $\tau \to 0$ 与 $\tau \to \infty$ 时的极限。给出 softmax 池化相对最大池化新增的一项代价。

2. **Aliasing and blur-pool.** 朴素的步幅 2 下采样保留输入中每隔一个的条目。以"每输入样本的周期数"度量频率，使得一维信号 $(1, 0, 1, 0, 1, 0)$ 与
   $(0, 1, 0, 1, 0, 1)$ 的频率都是 $\tfrac{1}{2}$。
    1. 对这两个信号施加朴素的步幅 2 下采样（它们只差一个位置的平移），并比较两个输出。为什么这种行为被称为*混叠*？
    1. 步幅 2 的下采样器能忠实表示哪些输入频率？
    1. Blur-pool :cite:`zhang2019making` 通过在下采样前施加一个小型平均滤波器来对抗混叠。推算带有两抽头盒式滤波器
       $(\tfrac{1}{2}, \tfrac{1}{2})$ 的 blur-pool 在上述两个信号上的结果。它与本节哪种池化运算一致？

3. [code] **Backward pass of max-pooling.** 推导二维最大池化关于其输入的梯度（$k_\textrm{h} \times k_\textrm{w}$ 窗口，步幅等于窗口大小），并在不用自动微分的情况下实现它。在小随机张量上、以低于 $10^{-4}$ 的相对误差，与自动微分经由本节内置最大池化运算算出的梯度核对。

    *Adapted from Stanford CS231n,
    [Assignment 2](https://cs231n.github.io/assignments2024/assignment2/),
    ConvolutionalNetworks, naive max-pooling backward pass.*

4. **Max-pooling via ReLU.** ● 卷积是线性的，因此它自己无法计算最大值。
    1. 仅用仿射运算与 $\textrm{ReLU}(x) = \max(0, x)$ 表达 $\max(a, b)$。
    1. 用它把最大池化实现为一摞卷积层与 ReLU 层。
    1. 对 $2 \times 2$ 窗口与 $3 \times 3$ 窗口，统计你的构造所用的每层通道数与 ReLU 层数。ReLU 层数随窗口内条目数如何增长？

:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/71)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/72)
:end_tab:

:begin_tab:`tensorflow`
[Discussions](https://d2l.discourse.group/t/274)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/17999)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §6.5]{.kicker}

Pooling Layers<br>**最大与平均池化 · 局部平移容忍 · 混叠 · 全局池化 · 用 −∞ 填充**
:::
:::

::: {.slide title="Why Equivariant Feature Maps Need Spatial Aggregation"}
[动机与平移敏感性问题]{.kicker}

::: {.cols .vc}
::: {.col}
- **等变性对像素敏感：** 把输入图像平移 1 个像素，每张特征图中每处边缘激活都平移 1 个像素。
- **容忍与下采样：** 分类器需要局部平移稳定性和渐进的空间粗化。
- **无参数的池化：** 按通道用**最大值**或**均值**汇总每个 $k \times k$ 小块（$0$ 个可学习权重）。
:::

::: {.col .fig .big}
@fig:ch06-cnn-jitter-sensitivity
:::
:::
:::

::: {.slide title="Maximum Pooling and Average Pooling"}
[确定性的滑动窗口归约]{.kicker}

$k_\textrm{h} \times k_\textrm{w}$ 的池化窗口像 `corr2d` 一样滑过输入网格，但施加固定的归约（`max` 或 `mean`）而非加权内积：

::: {.cols .vc}
::: {.col}
$$\begin{aligned}
[\mathbf{Y}^{\textrm{max}}]_{i,j} &= \max_{0 \le a < k_\textrm{h},\, 0 \le b < k_\textrm{w}} [\mathbf{X}]_{i\cdot s + a,\, j\cdot s + b}, \\
[\mathbf{Y}^{\textrm{avg}}]_{i,j} &= \frac{1}{k_\textrm{h} k_\textrm{w}} \sum_{a=0}^{k_\textrm{h}-1} \sum_{b=0}^{k_\textrm{w}-1} [\mathbf{X}]_{i\cdot s + a,\, j\cdot s + b}.
\end{aligned}$$

- **$3 \times 3$ 输入上的 $2 \times 2$ 最大池化（$s=1$）：**
  $\max(0,1,3,4) = 4$、$\max(1,2,4,5) = 5$、$\max(3,4,6,7) = 7$、$\max(4,5,7,8) = 8$。
- **反向传播中的梯度路由：** 最大池化把 100% 的上游梯度路由给每个窗口中唯一的获胜条目；平均池化把它均分（$1 / (k_\textrm{h} k_\textrm{w})$）。
:::

::: {.col .fig}
![](../img/pooling.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="Implementing 2D Pooling from Scratch"}
[把核内积换成最大值或均值]{.kicker}

函数 `pool2d` 与 `corr2d` 一一对应：以 `stride` 步进左上角，并用 `.max()` 或 `.mean()` 归约每个 $k_\textrm{h} \times k_\textrm{w}$ 窗口：

@pooling-maximum-pooling-and-average-pooling-1
:::

::: {.slide title="Comparing Max-Pooling vs. Average Pooling Outputs"}
[峰值激活保留 vs. 空间平均]{.kicker}

::: {.cols .vc}
::: {.col}
@pooling-maximum-pooling-and-average-pooling-2

@pooling-maximum-pooling-and-average-pooling-3
:::

::: {.col .fig}
@fig:ch06-cnn-max-vs-avg-pool
:::
:::
:::

::: {.slide title="Testing Shift Tolerance on a Moving Impulse"}
[2×2 步幅 2 的池化如何响应 1 像素平移]{.kicker}

::: {.cols .vc}
::: {.col}
@pooling-tolerance-to-small-shifts
:::

::: {.col .fig .narrow}
@fig:ch06-cnn-block-boundary-shift

- **块内吸收（$j=0 \to 1$）：** 输出 100% 不变。
- **跨边界跳变（$j=1 \to 2$）：** 峰值进入右侧的 $2 \times 2$ 块。
:::
:::
:::

::: {.slide title="Local Shift Tolerance vs. Global Invariance"}
[为什么局部池化能吸收一半的 1 像素平移]{.kicker}

在 $4 \times 4$ 网格的全部四列上追踪该脉冲，对比局部 $2 \times 2$ 步幅 2 的池化（中）与整张网格上的全局池化（下）：

![](../img/pooling-shift.svg){.nostretch width=48% fig-align="center"}

- **局部池化（$k \times k$，步幅 $k$）：** 只要峰值不位于其块的最右列，就能吸收 1 像素的水平平移——占起始列的 $(k - 1)/k$（$k = 2$ 时 $50\%$，$k = 3$ 时 $67\%$）。
- **最大 vs. 平均的信号强度：** 最大池化在块内任何位置都保留完整的脉冲幅值（$1.0$）（*"特征是否出现？"*），而平均池化把孤立响应稀释为 $1/k^2 = 0.25$（*"它覆盖了块的几分之几？"*）。
:::

::: {.slide title="Signal-Processing Pitfall: Subsampling & Aliasing"}
[为什么步幅 2 的下采样会翻转高频信号]{.kicker}

::: {.cols .vc}
::: {.col}
- **奈奎斯特混叠：** 对 $\mathbf{x} = (1,0,1,0,1,0)$，朴素的步幅 2 下采样输出 $(1,1,1)$，而 1 像素平移 $T_1 \mathbf{x} = (0,1,0,1,0,1)$ 把输出翻转为 $(0,0,0)$。
- **BlurPool 修复（Zhang, 2019）：** 在步幅 2 下采样前做低通盒式滤波 $[\tfrac{1}{2}, \tfrac{1}{2}]$（即 $2 \times 2$ AvgPool），把两者都映射到 $(0.5, 0.5, 0.5)$。
:::

::: {.col .fig .big}
@fig:ch06-cnn-subsampling-aliasing
:::
:::
:::

::: {.slide title="Global Pooling and Boundary Caveats"}
[把每张特征图压缩为单个标量]{.kicker}

::: {.cols .vc}
::: {.col}
- **全局池化（$H \times W \to 1 \times 1$）：** 把每个通道压缩为单个标量（$c_\textrm{o}$ 维向量），免除稠密头部的空间权重。
- **严格的内部不变性：** 无论脉冲坐标如何，全局最大值都是 $1$。
- **零填充边框的告警：** 前置的带填充卷积对内部像素采样 9 个窗口，而边缘只有 6 个（均值 $9/16$ vs. $6/16$）。
:::

::: {.col .fig .big}
@fig:ch06-cnn-global-pooling-collapse
:::
:::
:::

::: {.slide title="Built-In Pooling Layers: Default Non-Overlapping Stride"}
[框架默认值与 4D 输入张量]{.kicker}

::: {.cols .vc}
::: {.col}
@pooling-padding-and-stride-1

@pooling-padding-and-stride-2
:::

::: {.col .fig}
@fig:ch06-cnn-nonoverlapping-default-stride
:::
:::
:::

::: {.slide title="Custom Padding and Stride in Pooling Layers"}
[使用与卷积完全相同的输出形状公式]{.kicker}

在 $3 \times 3$ 窗口上以 `padding=1`、`stride=2` 覆盖默认值，产生大小为 $\lfloor (n + 2p - k)/s \rfloor + 1 = \lfloor (4 + 2 - 3)/2 \rfloor + 1 = 2 \times 2$ 的输出：

@pooling-padding-and-stride-3
:::

::: {.slide title="Systems Pitfall: Why Max-Pooling Pads Borders with −∞"}
[中性元素与激活值上的平移等变]{.kicker}

::: {.cols .vc}
::: {.col}
@pooling-padding-and-stride-5

- **中性元素 $-\infty$：** 保证填充的边框格永远赢不过负的真实激活（$\max(\mathbf{X}-16) = \max(\mathbf{X})-16$）。
- **AvgPool 选项：** 用 `count_include_pad=False` 只按真实像素数做除法。
:::

::: {.col .fig}
@fig:ch06-cnn-neg-inf-padding
:::
:::
:::

::: {.slide title="Channel Independence in Pooling Layers"}
[每通道一次空间归约，零跨通道混合]{.kicker}

::: {.cols .vc}
::: {.col}
@pooling-multiple-channels-1

@pooling-multiple-channels-2
:::

::: {.col .fig}
@fig:ch06-cnn-pooling-channel-indep
:::
:::
:::

::: {.slide title="Modern Evolution: Strided Convs & Global Avg Pool"}
[当代架构如何把下采样与不变性分离]{.kicker}

::: {.cols .vc}
::: {.col}
- **中间下采样：** 现代 CNN（ResNet、ConvNeXt）用**步幅为 2 的卷积**替换阶段之间的固定局部池化，让网络自己学习下采样的权重。
- **头部聚合：** **全局平均池化**（$c \times h \times w \to c$）加单个线性层取代多层展平的稠密头部，削减超过 75% 的参数。
:::

::: {.col .fig .big}
@fig:ch06-cnn-classical-vs-modern-pooling
:::
:::
:::

::: {.slide title="Concept Check: Pooling Mechanics & Invariance"}
[概念检测]{.kicker}

Test your understanding of pooling shapes, compute cost, and shift tolerance:

1. **LeNet first pooling layer:** Takes a feature map of shape $6 \times 28 \times 28$ and applies $2 \times 2$ pooling with stride $2$ and padding $0$. What are the output shape, parameter count, and total number of pairwise comparisons (for max-pooling)?
2. **Shift-absorption probability:** An isolated peak activation sits at a uniformly random pixel $(i, j)$ in a large feature map and shifts by $+1$ row and $+1$ column (diagonally). What fraction of starting positions leave the output of a $3 \times 3$, stride-3 max-pooling layer unchanged?
3. **Expressing min-pooling and softmax pooling:** How can you compute minimum pooling $\min_{x \in W} x$ using only max-pooling, and what do the temperature limits $\tau \to 0^+$ and $\tau \to \infty$ of softmax pooling $\sum_i x_i e^{x_i/\tau} / \sum_j e^{x_j/\tau}$ recover?

::: {.d2l-note .fragment .fade-up}
**答案：**
(1) 输出形状：$6 \times 14 \times 14$（$1{,}176$ 个值）。参数：**$0$**。比较次数：每个 4 个数的 $2 \times 2$ 窗口需要 $3$ 次比较，共 $1{,}176 \times 3 = 3{,}528$ 次比较（对比前一卷积层的 $117{,}600$ 次乘加）。
(2) 峰值保持在它的 $3 \times 3$ 块内，当且仅当其行位于 $\{0, 1\} \pmod 3$ 且列位于 $\{0, 1\} \pmod 3$，占 $(2/3) \times (2/3) = 4/9 \approx 44.4\%$ 的起始位置。
(3) $\min(\mathbf{X}) = -\max(-\mathbf{X})$。当 $\tau \to 0^+$ 时，softmax 权重集中于最大条目（**最大池化**）；当 $\tau \to \infty$ 时，所有权重趋于 $1/m$（**平均池化**）。
:::
:::

::: {.slide title="Summary & Key Takeaways"}
[小节综合]{.kicker}

| 池化变体 | 窗口归约 | 填充规则 | 参数与通道规则 | 架构角色 |
|---|---|---|---|---|
| **最大池化（$k \times k$）** | $\max_{(a,b) \in W} X_{i\cdot s+a, j\cdot s+b}$ | 用 $-\infty$ 填充 | $0$ 个参数；$c_\textrm{o} = c_\textrm{i}$（逐通道） | 保留峰值特征激活；把梯度路由给获胜者 |
| **平均池化（$k \times k$）** | $\frac{1}{|W|}\sum_{(a,b) \in W} X_{i\cdot s+a, j\cdot s+b}$ | 按真实计数做除法（`count_include_pad=False`） | $0$ 个参数；$c_\textrm{o} = c_\textrm{i}$（逐通道） | 平滑高频混叠；度量面积覆盖 |
| **局部步幅 $k$ 池化** | 不重叠的 $k \times k$ 铺块 | 输出尺寸 $\lfloor (n+2p-k)/k \rfloor + 1$ | 空间位置削减 $k^2$ 倍 | 每轴吸收 $(k-1)/k$ 的 1 像素平移（局部容忍） |
| **全局池化（$H \times W$）** | 对全部 $(i,j)$ 取 $\max$ 或 $\textrm{mean}$ | 无需填充 | 输出形状 $(c_\textrm{i}, 1, 1) \to \mathbb{R}^{c_\textrm{i}}$ | 取代稠密展平头部；对内部平移不变 |

::: {.d2l-note}
**下一节（§{sec_lenet}）：** 我们把卷积、填充、多通道特征图与池化组装成完整的端到端 CNN——**LeNet**——并在有序与像素打乱的 Fashion-MNIST 图像上与我们的 MLP 一较高下。
:::
:::
