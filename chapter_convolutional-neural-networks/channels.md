```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# Multiple Input and Multiple Output Channels
:label:`sec_channels`

到目前为止，我们的卷积都是把单个二维网格映射到单个二维网格。真实的图像和隐藏表示在两侧都有多个*通道*：一张 RGB 照片是 $3 \times h \times w$ 张量（需要跨通道的比较才能检测出亮度相同的红底绿字边界），而隐藏层会并行提取几十上百种不同的特征图。

如 :numref:`sec_why-conv` 所推导，有 $c_\textrm{i}$ 个输入通道与 $c_\textrm{o}$ 个输出通道的层为每个输出通道维护一个 $c_\textrm{i} \times k_\textrm{h} \times k_\textrm{w}$ 的卷积核，在所有输入通道上做互相关并求和。本节中，我们实现多通道卷积，核算它们的参数、FLOP 与激活内存开销（由乘积 $c_\textrm{i} c_\textrm{o}$ 支配），并引入 $1 \times 1$ 瓶颈卷积。
```{.python .input #channels-multiple-input-and-multiple-output-channels}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #channels-multiple-input-and-multiple-output-channels}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #channels-multiple-input-and-multiple-output-channels}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #channels-multiple-input-and-multiple-output-channels}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## Multiple Input Channels

让我们从输入一侧开始。当输入包含 $c_\textrm{i}$
个通道时，卷积核必须为每个输入通道提供一个 $k_\textrm{h}\times k_\textrm{w}$ 的滤波器，从而得到形状为
$c_\textrm{i}\times k_\textrm{h}\times k_\textrm{w}$ 的三阶卷积核张量。我们用二维互相关（:numref:`sec_conv_layer`，由 `corr2d` 计算）把每个输入通道 $\mathbf{X}_c$ 与其对应的卷积核切片
$\mathbf{K}_c$ 做互相关，并把 $c_\textrm{i}$ 个中间网格相加：

$$\mathbf{Y} = \sum_{c=1}^{c_\textrm{i}} \mathbf{X}_c \star \mathbf{K}_c.$$

因此，得到的二维输出的每个条目是同一空间窗口在所有输入通道上的加权和，共组合了
$c_\textrm{i} k_\textrm{h} k_\textrm{w}$ 个标量乘积。
:numref:`fig_conv_multi_in` 以两个输入通道展示了这一计算，带阴影的左上输出条目等于
$(1\times1+2\times2+4\times3+5\times4)+(0\times0+1\times1+3\times2+4\times3)=56$。

![带两个输入通道的互相关：每个通道各做一次互相关，然后求和。](../img/conv-multi-in.svg)
:label:`fig_conv_multi_in`

跨通道求和正是让卷积核能够比较不同通道所携带信息（例如颜色）的关键。考虑一个在红色通道上权重为 $+1$、在绿色通道上权重为 $-1$ 的 $1\times 1$ 卷积核：它在每个像素处计算红减绿，在红色区域给出正值，在绿色区域给出负值，而无论亮度如何，在中性灰色区域给出零。只要其符号在相邻像素之间翻转，就是红色区域与绿色区域相遇之处——即使两个区域的亮度完全相同；此时灰度亮度滤波器将完全看不到边缘。

实现多输入互相关只是把公式直接翻译成 Python：对每个通道调用一次 `corr2d` 并把结果相加。

```{.python .input #channels-multiple-input-channels-1}
def corr2d_multi_in(X, K):
    """Cross-correlate each channel of X with its channel of K and add."""
    return sum(d2l.corr2d(x, k) for x, k in zip(X, K))
```

让我们在 :numref:`fig_conv_multi_in` 的输入与卷积核张量上验证这一实现；左上角的输出条目应为 56。

```{.python .input #channels-multiple-input-channels-2}
X = d2l.tensor([[[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]],
               [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]])
K = d2l.tensor([[[0.0, 1.0], [2.0, 3.0]], [[1.0, 2.0], [3.0, 4.0]]])

corr2d_multi_in(X, K)
```

## Multiple Output Channels
:label:`subsec_multi-output-channels`

无论读取多少个输入通道，单个多输入卷积核只产生一张二维*特征图*（:numref:`subsec_why-conv-channels`）。要同时提取 $c_\textrm{o}$ 张不同的特征图，卷积层要维护 $c_\textrm{o}$ 个这样的卷积核，每个形状为
$c_\textrm{i}\times k_\textrm{h}\times k_\textrm{w}$。沿一个新轴把它们堆叠起来，得到形状为
$c_\textrm{o}\times c_\textrm{i}\times k_\textrm{h}\times k_\textrm{w}$ 的四阶卷积核张量，其中输出通道 $o$ 由

$$\mathbf{Y}_o = \sum_{c=1}^{c_\textrm{i}} \mathbf{X}_c \star \mathbf{K}_{o,c}, \quad o = 1, \ldots, c_\textrm{o}.$$

给出。注意，每个输出通道经由自己的 $k_\textrm{h}\times k_\textrm{w}$ 切片 $\mathbf{K}_{o,c}$ 连接到*每一个*输入通道；这种密集的全连接通道连线是这一层计算开销的主要来源。给每个输出通道加上标量偏置 $u_o$，就恢复了 :numref:`sec_why-conv` 中推导的多通道卷积层。在典型的 CNN 架构中，通道数随着空间分辨率经由步幅或池化收缩而增长，用细粒度的空间布局换取每个位置上更丰富、联合学习的特征描述。

:begin_tab:`mxnet`
Gluon stores kernels channels-first as $(c_\textrm{o}, c_\textrm{i}, k_\textrm{h}, k_\textrm{w})$.
:end_tab:

:begin_tab:`pytorch`
PyTorch stores kernels channels-first as $(c_\textrm{o}, c_\textrm{i}, k_\textrm{h}, k_\textrm{w})$.
:end_tab:

:begin_tab:`tensorflow`
Keras stores kernels channels-last as $(k_\textrm{h}, k_\textrm{w}, c_\textrm{i}, c_\textrm{o})$.
:end_tab:

:begin_tab:`jax`
Flax stores kernels channels-last as $(k_\textrm{h}, k_\textrm{w}, c_\textrm{i}, c_\textrm{o})$.
:end_tab:

要实现多通道输出的互相关，我们遍历各个输出卷积核，对每个应用 `corr2d_multi_in`，并把得到的特征图沿轴 0 堆叠。

```{.python .input #channels-multiple-output-channels-1}
def corr2d_multi_in_out(X, K):
    """Apply corr2d_multi_in once per output channel of K and stack."""
    return d2l.stack([corr2d_multi_in(X, k) for k in K], 0)
```

让我们通过把 `K`、`K + 1` 与 `K + 2` 堆叠成具有三个输出通道的卷积核张量来测试这个函数。

```{.python .input #channels-multiple-output-channels-2}
K = d2l.stack((K, K + 1, K + 2), 0)
K.shape
```

Applying `corr2d_multi_in_out` to our two-channel input `X` and the stacked
$3 \times 2 \times 2 \times 2$ kernel `K` produces a three-channel output
tensor of shape $(3, 2, 2)$.

```{.python .input #channels-multiple-output-channels-3}
corr2d_multi_in_out(X, K)
```

第一个输出通道与先前的结果一致，因为它的卷积核就是原来的 `K`。我们可以用口算验证第二个通道：给每个核权重加 1，会使每个输出条目增大（两个输入通道中）其感受窗口内全部元素之和。对左上角的窗口，该和为 20，因此第二个通道从 $56 + 20 = 76$ 开始。

### Parameters and Cost

增加通道给网络带来表达力，但也让内存与计算迅速膨胀。计上每个输出通道一个标量偏置，一个卷积层含有

$$c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w} + c_\textrm{o}$$

个可学习参数。在网络输入附近，这个数字不大：:numref:`sec_why-conv` 中把 3 个 RGB 通道映射到 64 通道的 $3\times 3$ 层只有 1,792 个参数。然而在网络深处，通道数会变得很大：一个把 256 个通道映射到 256 个通道的 $3\times 3$ 层需要 589,824 个权重外加 256 个偏置。

再看计算开销：输出通道内的每个权重都要求每个输出元素做一次乘加（共
$c_\textrm{i} k_\textrm{h} k_\textrm{w}$ 次）。在空间大小为
$h_\textrm{o}\times w_\textrm{o}$、有 $c_\textrm{o}$ 个输出通道的输出特征图上，该层执行

$$h_\textrm{o} w_\textrm{o} \cdot c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w}$$

次乘加。作用于 $56\times 56$ 的特征图时，我们的 256-to-256 层为单幅图像执行 $56^2\cdot 589{,}824 \approx 1.8\times 10^9$ 次乘加。参数量与算术开销都随乘积
$c_\textrm{i} c_\textrm{o}$ 缩放，这意味着把每层的宽度翻倍会使二者都变为四倍。由于相同的权重在每个空间位置上被复用，算术开销也直接随输出面积
$h_\textrm{o} w_\textrm{o}$ 缩放。

第三项资源开销在训练期间同样重要却容易被忽视：*激活内存*。为了在反向传播中计算梯度，框架必须保留每层的输出激活，为每个训练样本存储
$h_\textrm{o} w_\textrm{o} c_\textrm{o}$ 个数（:numref:`subsec_memory_during_training`）。与参数内存不同，激活内存最大的地方是*最早*的层——那里空间分辨率最高，尽管参数量很小。例如，一个产生 $224\times 224$ 输出的 3-to-64 层必须为每个样本缓存
$224^2\cdot 64 \approx 3.2\times 10^6$ 个激活，约是其 1,792 个参数的两千倍。

## The $1\times 1$ Convolution
:label:`subsec_1x1`

乍看之下，$1\times 1$ 卷积（$k_\textrm{h} = k_\textrm{w} = 1$）似乎毫无意义：因为它的空间窗口只覆盖单个像素，无法检测边缘、角点或任何跨越相邻位置的模式。然而当存在多个通道时，它执行的操作非常有用，正如前面红减绿的颜色滤波器一样。在每个空间坐标 $(i, j)$ 处，$1\times 1$ 卷积把
$c_\textrm{i}$ 维的通道向量乘以共享的
$c_\textrm{o}\times c_\textrm{i}$ 权重矩阵，产生
$c_\textrm{o}$ 维的输出向量。换言之，它相当于一个在每像素上独立应用、权重在所有空间位置共享的全连接层。:numref:`fig_conv_1x1` 描绘了一个把 3 个输入通道映射到 2 个输出通道、同时保持高宽不变的 $1\times 1$ 卷积。

![一个具有三个输入通道与两个输出通道的 $1\times 1$ 卷积。每个输出元素是同一位置输入元素的线性组合。](../img/conv-1x1.svg)
:label:`fig_conv_1x1`

由于完全相同的线性映射被应用到每个像素，我们可以用一次矩阵乘法计算整个 $1\times 1$ 卷积：把输入重塑为 $c_\textrm{i}\times hw$ 矩阵，左乘
$c_\textrm{o}\times c_\textrm{i}$ 的核矩阵，再把输出重塑回
$(c_\textrm{o}, h, w)$。

```{.python .input #channels-1-times-1-convolutional-layer-1}
def corr2d_multi_in_out_1x1(X, K):
    """A 1x1 convolution as one matrix product."""
    c_i, h, w = X.shape
    c_o = K.shape[0]
    Y = d2l.matmul(d2l.reshape(K, (c_o, c_i)), d2l.reshape(X, (c_i, h * w)))
    return d2l.reshape(Y, (c_o, h, w))
```

让我们在随机输入上验证这一矩阵乘法形式与 `corr2d_multi_in_out` 一致。
```{.python .input #channels-1-times-1-convolutional-layer-2}
%%tab mxnet, pytorch
X = d2l.normal(0, 1, (3, 3, 3))
K = d2l.normal(0, 1, (2, 3, 1, 1))
Y1 = corr2d_multi_in_out_1x1(X, K)
Y2 = corr2d_multi_in_out(X, K)
float(d2l.reduce_sum(d2l.abs(Y1 - Y2)))
```

```{.python .input #channels-1-times-1-convolutional-layer-2}
%%tab tensorflow
X = d2l.normal((3, 3, 3), 0, 1)
K = d2l.normal((2, 3, 1, 1), 0, 1)
Y1 = corr2d_multi_in_out_1x1(X, K)
Y2 = corr2d_multi_in_out(X, K)
float(d2l.reduce_sum(d2l.abs(Y1 - Y2)))
```

```{.python .input #channels-1-times-1-convolutional-layer-2}
%%tab jax
X = jax.random.normal(d2l.get_key(), (3, 3, 3))
K = jax.random.normal(d2l.get_key(), (2, 3, 1, 1))
Y1 = corr2d_multi_in_out_1x1(X, K)
Y2 = corr2d_multi_in_out(X, K)
float(d2l.reduce_sum(d2l.abs(Y1 - Y2)))
```

如我们所料，两个结果在浮点舍入误差内完全一致。

为什么 $1\times 1$ 卷积在现代架构中如此普遍？它们的主要优势是以低廉的代价调整通道维度，使昂贵的空间卷积得以在更窄的表示上进行。回到我们的 256-to-256 $3\times 3$ 层：与其直接在全部 256 个通道上应用 $3\times 3$ 卷积核，我们可以先用 $1\times 1$ 卷积把 256 个通道投影到 64 个，在 64 个通道上应用 $3\times 3$ 卷积，再用第二个 $1\times 1$ 卷积扩展回 256。三层合计只用
$16{,}384 + 36{,}864 + 16{,}384 = 69{,}632$ 个权重而非 $589{,}824`，参数与乘加都约缩减 `$8.5\times$。这样的*瓶颈*把中间的空间混合限制在一个 64 通道的子空间内——ResNet（:numref:`sec_resnet`）等架构乐于做出这种权衡，以换取大得多的深度。在 $1\times 1$ 卷积之后放置激活函数，就把它变成一个在每个像素上求值的微型非线性 MLP :cite:`Lin.Chen.Yan.2013`；没有非线性，连续的线性卷积会坍缩成单个线性映射。

另外两种架构机制通过限制哪些输入通道馈入每个输出通道来削减 $c_\textrm{i} c_\textrm{o}$ 因子：由 ResNeXt（:numref:`subsec_resnext`）推广的*分组卷积*，以及支撑轻量级移动端模型的*深度可分离卷积*（:numref:`sec_depthwise_separable`）。我们将在下一章构建依赖它们的架构时分别介绍。

注意，仅凭通道并没有改变一个基本性质：只要输入平移，卷积输出仍逐像素平移。在 :numref:`sec_pooling` 中，我们将引入池化层来汇总局部邻域，从而建立对小空间平移的容忍度。

## Summary

为处理多通道输入，卷积层把每个输入通道与它自己的空间卷积核做互相关并求和，使单个滤波器得以整合颜色等跨通道的线索。为产生 $c_\textrm{o}$ 张输出特征图，该层把 $c_\textrm{o}$ 个这样的多输入卷积核堆叠成形状为
$c_\textrm{o}\times c_\textrm{i}\times k_\textrm{h}\times k_\textrm{w}$ 的张量，产生 $c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w} + c_\textrm{o}$
个参数与
$h_\textrm{o} w_\textrm{o} c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w}$
次乘加（都与 $c_\textrm{i} c_\textrm{o}$ 成正比），同时训练还必须为每个样本存储 $h_\textrm{o} w_\textrm{o} c_\textrm{o}$ 个激活。$1\times 1$ 卷积相当于在每个像素上共享的全连接层，让架构得以混合通道并构建参数与计算都高效的瓶颈。

## Exercises

1. **Composition of convolutions.** 两个步幅为 1、无填充、其间无非线性的卷积层，卷积核形状分别为
   $c_\textrm{m} \times c_\textrm{i} \times k_1 \times k_1$ 与
   $c_\textrm{o} \times c_\textrm{m} \times k_2 \times k_2$。
    1. 证明二者的复合是单个卷积，并给出其卷积核的形状。
    1. 比较这对层的权重数与单个卷积的权重数。对哪个中间宽度 $c_\textrm{m}$ 这对层更便宜？
    1. 如 :numref:`sec_conv_layer` 所示，三个堆叠的单通道 $3 \times 3$ 卷积核有 $7 \times 7` 的感受野。判断是否每个单通道的 `$7 \times 7$ 卷积核都是三个 $3 \times 3$ 卷积核的复合，并说明理由。

1. **Three costs, three layers.** 一个面向 $224\times 224$ RGB 图像的网络以四个填充 1 的 $3\times 3$ 卷积开头：3 到 64 通道（步幅 1）、64 到 128（步幅 2）、128 到 128（步幅 1）、128 到 256（步幅 2）。
    1. 对每一层给出输出形状、权重数、每幅图像的乘加次数，以及训练为反向传播必须保留的输出值数量。
    1. 哪一层权重最多？哪一层乘加最多？哪一层保留的输出值最多？解释为什么这是三个不同的层。
    1. 把图像换成 $448\times 448$ 的。三项开销中哪些会变化，各变化多少倍？

1. [code] **Multi-channel im2col.** 把 :numref:`subsec_conv_matmul` 的小块矩阵扩展到多个输入与输出通道。重建 :numref:`fig_conv_multi_in` 的两通道 `X` 与 :numref:`subsec_multi-output-channels` 的三输出通道 `K`（本节后面的单元会覆盖二者）。构造小块矩阵，其行是按该顺序展平的、形状为
   $c_\textrm{i} \times k_\textrm{h} \times k_\textrm{w}$ 的输入小块，并把 `K` 排成
   $c_\textrm{i} k_\textrm{h} k_\textrm{w} \times c_\textrm{o}$ 的核矩阵，其行遵循同样的顺序。确认二者的乘积在重排成输出形状后复现
   `corr2d_multi_in_out(X, K)`。

    *Adapted from Simon Prince,
    [Understanding Deep Learning](https://udlbook.github.io/udlbook/),
    Problems 10.6 and 10.7.*

:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/69)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/70)
:end_tab:

:begin_tab:`tensorflow`
[Discussions](https://d2l.discourse.group/t/273)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/17998)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
Multiple Input and Multiple Output Channels<br>**多通道卷积核 · 特征图 · 计算与内存缩放 · 1×1 瓶颈**
:::
:::

::: {.slide title="Why Vision Networks Need Multi-Channel Tensors"}
[动机与二次方的通道扩展墙]{.kicker}

::: {.cols .vc}
::: {.col}
- **多通道输入（$c_\textrm{i}$）：** RGB 图像每像素带 3 个通道；隐藏阶段携带 $64\text{--}512$ 张并行特征图（$c_\textrm{o}$）。
- **$c_\textrm{i} c_\textrm{o}$ 扩展墙：** 由于每个输出通道连接到每个输入通道，一个 $256 \to 256` 的 `$3 \times 3$ 层在 $56 \times 56` 时需要 **$590{,}080$ 个参数**与 **$1.85 \times 10^9$ 次乘加**。
- **解法预览：** $1 \times 1$ 瓶颈投影把二者削减 $8.5\times$。
:::

::: {.col .fig .big}
@fig:ch06-cnn-channel-scaling-wall
:::
:::
:::

::: {.slide title="Cross-Correlation with Multiple Input Channels"}
[每个输入通道一个空间滤波切片，然后求和]{.kicker}

当输入 $\mathsf{X}$ 具有形状 $(c_\textrm{i}, n_\textrm{h}, n_\textrm{w})$ 的 $c_\textrm{i}$ 个通道时，单个输出通道的卷积核 $\mathsf{K}$ 必须具有形状 $(c_\textrm{i}, k_\textrm{h}, k_\textrm{w})$。我们把每个通道 $\mathbf{X}_c$ 与其滤波切片 $\mathbf{K}_c` 做互相关，并在全部 `$c_\textrm{i}$ 个通道上求和：

::: {.cols .vc}
::: {.col}
$$\mathbf{Y} = \sum_{c=1}^{c_\textrm{i}} \mathbf{X}_c \star \mathbf{K}_c$$

- **每输出像素的标量乘积：** 每个条目 $[\mathbf{Y}]_{i,j}$ 聚合空间与通道上的 $c_\textrm{i} k_\textrm{h} k_\textrm{w}$ 个乘积。
- **带阴影的左上输出 $(0,0)$（$c_\textrm{i}=2$）：**
  - 通道 0：$0{\cdot}0 + 1{\cdot}1 + 3{\cdot}2 + 4{\cdot}3 = 19$。
  - 通道 1：$1{\cdot}1 + 2{\cdot}2 + 4{\cdot}3 + 5{\cdot}4 = 37$。
  - 求和：$19 + 37 = 56$。
:::

::: {.col .fig}
![](../img/conv-multi-in.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="How Cross-Channel Summation Detects Color Opponency"}
[为什么纯空间滤波看不见等亮度边缘]{.kicker}

::: {.cols .vc}
::: {.col}
$$[\mathbf{Y}]_{i,j} = [\mathbf{X}_{\textrm{R}}]_{i,j} - [\mathbf{X}_{\textrm{G}}]_{i,j}$$

- **对立色加权：** 红色通道配 $+1$、绿色通道配 $-1$，在红色上输出 $+1`，绿色上输出 `$-1$，任意亮度的中性灰上输出 $0$。
- **等亮度边缘：** 能检测灰度亮度完全平坦处的红底绿字边界。
:::

::: {.col .fig}
@fig:ch06-cnn-color-opponency
:::
:::
:::

::: {.slide title="Implementing Multi-Input Cross-Correlation in Code"}
[沿通道轴对 2D 互相关求和]{.kicker}

在 Python 中，`corr2d_multi_in` 把 `X` 与 `K` 的通道切片配对，对每对调用 `d2l.corr2d(x, k)`，并把得到的 2D 网格相加：

@channels-multiple-input-channels-1

@channels-multiple-input-channels-2
:::

::: {.slide title="Multiple Output Channels: The 4D Kernel Tensor"}
[提取 c_o 张并行特征图]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{Y}_o = u_o + \sum_{c=1}^{c_\textrm{i}} \mathbf{X}_c \star \mathbf{K}_{o, c}, \qquad o = 1, \ldots, c_\textrm{o}$$

- **4D 滤波器组 $\mathsf{K} \in \mathbb{R}^{c_\textrm{o} \times c_\textrm{i} \times k_\textrm{h} \times k_\textrm{w}}$：** 堆叠 $c_\textrm{o}$ 个独立的 3D 卷积核，产生 $c_\textrm{o}$ 张输出特征图。
- **内存布局：** 视框架而定，通道轴可在最前 $(B, C, H, W)$ 或最后 $(B, H, W, C)$；算术完全相同。
:::

::: {.col .fig}
@fig:ch06-cnn-multi-out-4d
:::
:::
:::

::: {.slide title="Implementing Multi-Input, Multi-Output Convolution"}
[沿轴 0 堆叠输出特征图]{.kicker}

Iterating `corr2d_multi_in(X, k)` over each 3D kernel `k` in the 4D tensor `K` and stacking along axis 0 produces the 3D output tensor $(c_\textrm{o}, h_\textrm{o}, w_\textrm{o})$:

@channels-multiple-output-channels-1

::: {.cols}
::: {.col}
@channels-multiple-output-channels-2
:::

::: {.col}
@channels-multiple-output-channels-3
:::
:::
:::

::: {.slide title="Mental-Math Verification of Multi-Channel Outputs"}
[为什么给全部卷积核权重加 +1 会在位置 (0,0) 上加 20]{.kicker}

::: {.cols .vc}
::: {.col}
- **对卷积核的线性性：** 把 $\mathsf{K}$ 的每个权重加 $+c`，会给输出加上 `$c$ 倍窗口内全部输入元素之和。
- **左上 $2 \times 2$ 窗口之和：** $(0+1+3+4) + (1+2+4+5) = 20$。
- **$(0,0)$ 处的精确输出：** 通道 0 给 $56$，通道 1（$\mathsf{K}+1$）给 $56 + 20 = 76$，通道 2（$\mathsf{K}+2$）给 $56 + 40 = 96$。
:::

::: {.col .fig .big}
@fig:ch06-cnn-kernel-shift-linearity
:::
:::
:::

::: {.slide title="Three Distinct Resource Costs of a Convolutional Layer"}
[参数、乘加（MAC）与激活内存]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 参数：** $c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w} + c_\textrm{o}$（与 $H \times W$ 无关）。
- **2. 乘加（MAC）：** $h_\textrm{o} w_\textrm{o} \cdot c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w}$（随输出面积 $\times$ 权重缩放）。
- **3. 激活内存：** 前向传播中为反向传播缓存 $B \cdot h_\textrm{o} w_\textrm{o} c_\textrm{o}$ 个数。
:::

::: {.col .fig .big}
@fig:ch06-cnn-three-resource-budgets
:::
:::
:::

::: {.slide title="Systems Pitfall: Where Memory and Compute Actually Live"}
[早期起始层 vs. 深层高通道层]{.kicker}

::: {.cols .vc}
::: {.col}
- **早期起始层（$3 \to 64$ @ $224^2$）：** 权重很小（$1{,}792$ 个参数 = $7\textrm{ KB}$），缓存的激活巨大（$3.21\textrm{M}$ = **$12.8\textrm{ MB/图}**）。
- **深层阶段（$256 \to 256$ @ $56^2$）：** 权重巨大（$590\textrm{K}$ 个参数 = **$2.36\textrm{ MB}**），激活小 $4\times$（$3.2\textrm{ MB/图}$）。
- **训练 OOM 法则：** GPU 显存由**批量大小 $\times$ 早期高分辨率特征图**主导。
:::

::: {.col .fig .big}
@fig:ch06-cnn-memory-vs-params-stages
:::
:::
:::

::: {.slide title="The 1×1 Convolution: A Per-Pixel Channel MLP"}
[不聚合空间的通道混合]{.kicker}

在 $k_\textrm{h} = k_\textrm{w} = 1$ 时，空间窗口只覆盖单个像素 $(i, j)$——那么 $1 \times 1$ 卷积究竟计算了什么？

::: {.cols .vc}
::: {.col}
$$[\mathsf{Y}]_{o, i, j} = u_o + \sum_{c=1}^{c_\textrm{i}} [\mathbf{K}]_{o, c}\, [\mathsf{X}]_{c, i, j}$$

- **跨空间共享的稠密层：** 在每个像素 $(i, j)$ 处，它把 $c_\textrm{i}$ 维输入通道向量乘以同一个 $c_\textrm{o} \times c_\textrm{i}$ 权重矩阵 $\mathbf{K}$。
- **角色：** 跨通道特征混合、升降通道数（$c_\textrm{i} \to c_\textrm{o$），以及添加逐像素非线性（后接 ReLU 时）。
:::

::: {.col .fig}
![](../img/conv-1x1.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="Implementing 1×1 Convolution as One Matrix Product"}
[Reshaping (c_i, H, W) to (c_i, H*W) Without im2col Duplication]{.kicker}

::: {.cols .vc}
::: {.col}
@channels-1-times-1-convolutional-layer-1

@channels-1-times-1-convolutional-layer-2
:::

::: {.col .fig}
@fig:ch06-cnn-1x1-matmul-reshape
:::
:::
:::

::: {.slide title="1×1 Bottlenecks: 8.5× Fewer Parameters & MACs"}
[打破宽 3×3 卷积的 c_i * c_o 开销]{.kicker}

::: {.cols .vc}
::: {.col}
- **直接 $3 \times 3$（$256 \to 256$）：** 在 $56 \times 56$ 下耗费 $589{,}824$ 个权重与 $1.85 \times 10^9$ 次乘加。
- **瓶颈（$256 \xrightarrow{1\times 1} 64 \xrightarrow{3\times 3} 64 \xrightarrow{1\times 1} 256$）：** 只用 $16{,}384 + 36{,}864 + 16{,}384 = 69{,}632$ 个权重（**缩减 $8.5\times$**）。
- **必须有非线性：** 交错插入 ReLU 防止 3 个线性层坍缩为一个秩 64 的矩阵。
:::

::: {.col .fig .big}
@fig:ch06-cnn-1x1-bottleneck-savings
:::
:::
:::

::: {.slide title="Beyond 1×1 Bottlenecks: Grouped & Depthwise Convs"}
[分解现代 CNN 中的全连接通道接线]{.kicker}

::: {.cols .vc}
::: {.col}
- **分组卷积（$g$ 组）：** 把通道拆成 $g$ 个独立的组，权重与乘加削减 $g\times$（ResNeXt、RegNet）。
- **深度可分离（$g = c_\textrm{i}$ + $1 \times 1$）：** 把空间滤波（$c_\textrm{i} k^2$）与通道混合（$c_\textrm{o} c_\textrm{i}$）解耦，在 $3 \times 3$ 层上节省约 $8\text{--}9\times$（MobileNet、ConvNeXt）。
:::

::: {.col .fig .big}
@fig:ch06-cnn-grouped-depthwise-preview
:::
:::
:::

::: {.slide title="Concept Check: Multi-Channel Arithmetic & Scaling"}
[概念检测]{.kicker}

Work out these three calculations:

1. **Hand cross-correlation:** For the two-channel $3 \times 3$ input and $2 \times 2$ kernel in our earlier worked example, we found $[\mathbf{Y}]_{0,0} = 19 + 37 = 56$. Compute the first-row, second-column entry $[\mathbf{Y}]_{0,1}$.
2. **LeNet's second conv layer:** Maps $c_\textrm{i} = 6$ to $c_\textrm{o} = 16$ channels with unpadded $5 \times 5$ kernels on a $14 \times 14$ input. What are the output shape, parameter count, and multiply-adds?
3. **Resolution doubling test:** If you double input image resolution from $224 \times 224$ to $448 \times 448$, by what exact factor do a convolutional layer's (a) parameters, (b) multiply-adds, and (c) activation memory change?

::: {.d2l-note .fragment .fade-up}
**答案：**
(1) 通道 0 右上窗口：$1{\cdot}0 + 2{\cdot}1 + 4{\cdot}2 + 5{\cdot}3 = 25$。通道 1 右上窗口：$2{\cdot}1 + 3{\cdot}2 + 5{\cdot}3 + 6{\cdot}4 = 47$。求和：$25 + 47 = 72$。
(2) 输出形状：$16 \times 10 \times 10$。参数：$16 \times 6 \times 25 + 16 = 2{,}416$。乘加：$10^2 \times 2{,}400 = 240{,}000$。
(3) (a) 参数：**$1\times$**（不变）；(b) 乘加：**$4\times$**（$h_\textrm{o} w_\textrm{o}$ 变四倍）；(c) 激活内存：**$4\times$**。
:::
:::

::: {.slide title="Summary & Key Takeaways"}
[小节综合]{.kicker}

| 概念 / 机制 | 数学 / 张量形式 | 缩放开销 | 架构角色 |
|---|---|---|---|
| **多输入卷积** | $\mathbf{Y} = \sum_{c=1}^{c_\textrm{i}} \mathbf{X}_c \star \mathbf{K}_c$ | $\mathsf{K} \in \mathbb{R}^{c_\textrm{i} \times k_\textrm{h} \times k_\textrm{w}}$ | 融合颜色等跨通道或多特征线索 |
| **多输出卷积** | $\mathbf{Y}_o = u_o + \sum_{c=1}^{c_\textrm{i}} \mathbf{X}_c \star \mathbf{K}_{o,c}$ | $c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w} + c_\textrm{o}$ 个参数 | 提取 $c_\textrm{o}$ 张并行特征图；随 $H, W$ 收缩而增长 |
| **计算与内存** | $\textrm{MAC} = h_\textrm{o} w_\textrm{o} c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w}$ | $\textrm{激活} = h_\textrm{o} w_\textrm{o} c_\textrm{o}$ | 早期层主导内存；深层宽层主导参数 |
| **$1 \times 1$ 卷积** | $\mathbf{Y} = \textrm{reshape}(\mathbf{K}\,\textrm{reshape}(\mathsf{X}))$ | $c_\textrm{o} c_\textrm{i} + c_\textrm{o}$ 个参数 | 逐像素通道 MLP；瓶颈投影削减开销 $8.5\times$ |

::: {.d2l-note}
**下一节（§{sec_pooling}）：** 如何汇总局部邻域、吸收小的空间抖动，并经由**池化层**把空间特征图压缩成平移不变的向量。
:::
:::
