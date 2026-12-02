```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 填充、步幅与扩张
:label:`sec_padding`

不带填充的 $k \times k$ 卷积沿每个轴把输入缩小 $k - 1$ 个像素（:numref:`sec_conv_layer`）。跨十个 $5 \times 5$ 层后，一张 $240 \times 240$ 的图像缩到 $200 \times 200$，沿边框丢掉 30% 的面积。而让每一层都以步幅 1 保持全分辨率则有着相反的问题：每个 $3 \times 3$ 层只把单元的感受野加宽两个像素，需要一百多层才能覆盖 $224 \times 224$ 的图像。而在语义分割这类稠密预测任务中，我们*既*要宽的视野*又*要完整的空间分辨率，还不想为巨大的卷积核付出二次方的代价。

三个几何控制量在这些权衡中导航：*填充*（padding）在输入四周加一圈边框，使卷积核能以边缘像素为中心并保持空间尺寸；*步幅*（stride）让窗口每次跨过多于一个像素，从而对特征图下采样并加快感受野的增长；*扩张*（dilation）把核权重隔开，使小卷积核在保持全分辨率的同时覆盖更大的范围。
```{.python .input #padding-and-strides-padding-and-stride}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #padding-and-strides-padding-and-stride}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #padding-and-strides-padding-and-stride}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #padding-and-strides-padding-and-stride}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 填充

### 边界像素

早在后续各层裁掉图像外周之前，靠近边界的像素就已被严重利用不足。:numref:`img_conv_reuse` 统计了无填充卷积中每个像素被滑动窗口覆盖的次数。使用 $k\times k$ 卷积核时，任何距所有边界至少 $k-1$ 步的内部像素都参与 $k^2$ 个窗口，而边缘像素最多出现在 $k$ 个窗口中，角落像素只出现在一个窗口中。对 $5\times 5$ 卷积核，内部像素贡献给 25 个输出位置，而角落像素只贡献给一个——这意味着靠近角落的物体在下一层中几乎不被注意。若不加干预，每一层都会不成比例地从其输入的中心取材。

![当 $1\times 1$、$2\times 2$ 或 $3\times 3$ 卷积核在无填充的大输入上滑动时，包含每个像素的窗口数量。内部像素被覆盖 $k^2$ 次，角落像素仅一次。每个拉长的格子代表处于该距离于边界的所有像素，无论有多少。](../img/conv-reuse.svg)
:label:`img_conv_reuse`

### 零填充

最简单的补救办法是在输入四周加上一圈额外的填充像素（通常为零）再滑动卷积核，这一技术称为*填充*（padding）。在 :numref:`img_conv_pad` 中，在上下各加一行、左右各加一列零，把 $3\times 3$ 输入扩展为 $5\times 5$ 网格，使 $2\times 2$ 卷积核能产生 $4\times 4$ 而非 $2\times 2$ 的输出。带阴影的左上角输出元素由三个填充零与原输入的角落组成：
$0\times0+0\times1+0\times2+0\times3=0$。

![每边一个像素的零填充下的二维互相关。](../img/conv-pad.svg)
:label:`img_conv_pad`

按照深度学习框架的惯例，我们按每侧计数填充：输入上方与下方各加 $p_\textrm{h}$ 行，左右各加 $p_\textrm{w}$ 列。填充后的输入形状为
$(n_\textrm{h}+2p_\textrm{h})\times(n_\textrm{w}+2p_\textrm{w})$，得到形状为

$$(n_\textrm{h}+2p_\textrm{h}-k_\textrm{h}+1)\times(n_\textrm{w}+2p_\textrm{w}-k_\textrm{w}+1).$$

的输出。任一侧的一行填充为输出增加一行，一列填充增加一列。由于卷积核会移除 $k_\textrm{h}-1$ 行和
$k_\textrm{w}-1$ 列，令 $p_\textrm{h}=(k_\textrm{h}-1)/2$ 与
$p_\textrm{w}=(k_\textrm{w}-1)/2$ 即可保持输入的高度与宽度不变。这是实践中最常见的选择：一摞保持形状的层在每个深度都维持相同的空间分辨率，使网络架构的设计与推理容易得多。

注意，把 $k-1$ 除以二也解释了为什么 CNN 几乎总是使用奇数的卷积核大小，如 1、3、5 或 7，并配以 0、1、2 或 3 的填充。奇数核有明确的中心像素，因此对称填充使计算输出 `Y[i, j]` 的窗口恰好以输入像素 `X[i, j]` 为中心，保持输入与输出网格对齐。对偶数核，$k_\textrm{h}-1$ 是奇数，保持空间尺寸需要非对称填充（一侧比另一侧多一行），并使输出网格相对输入偏移半个像素。

为了在代码中验证这些输出形状公式，我们先定义一个小助手函数。
由于内置的卷积层期望携带批量与通道轴的四维输入，
`comp_conv2d` 会在二维输入的周围插入两个大小为 1 的维度，
应用该层，然后从结果中剥去这些额外
维度。

```{.python .input #padding-and-strides-zero-padding-1}
%%tab mxnet
def comp_conv2d(conv2d, X):
    """Apply a convolutional layer to a single-channel 2D input."""
    conv2d.initialize()
    Y = conv2d(X.reshape((1, 1) + X.shape))  # input (1, 1, h, w)
    return Y.reshape(Y.shape[2:])
```

```{.python .input #padding-and-strides-zero-padding-1}
%%tab pytorch
def comp_conv2d(conv2d, X):
    """Apply a convolutional layer to a single-channel 2D input."""
    Y = conv2d(X.reshape((1, 1) + X.shape))  # input (1, 1, h, w)
    return Y.reshape(Y.shape[2:])
```

```{.python .input #padding-and-strides-zero-padding-1}
%%tab tensorflow
def comp_conv2d(conv2d, X):
    """Apply a convolutional layer to a single-channel 2D input."""
    Y = conv2d(tf.reshape(X, (1,) + X.shape + (1,)))  # input (1, h, w, 1)
    return tf.reshape(Y, Y.shape[1:3])
```

```{.python .input #padding-and-strides-zero-padding-1}
%%tab jax
def comp_conv2d(conv2d, X):
    """Apply a convolutional layer to a single-channel 2D input."""
    Y = conv2d(X.reshape((1,) + X.shape + (1,)))  # input (1, h, w, 1)
    return Y.reshape(Y.shape[1:3])
```

对于 $3\times 3$ 卷积核，保持形状的填充要求 $p = (3-1)/2 = 1$
（代码中的 `padding=1`）。将这一层应用于 $8\times 8$ 的输入应当
使空间形状保持 $8\times 8$ 不变。

```{.python .input #padding-and-strides-padding-1}
%%tab mxnet
X = mnp.random.uniform(size=(8, 8))
conv2d = nn.Conv2D(1, kernel_size=3, padding=1)
comp_conv2d(conv2d, X).shape
```

```{.python .input #padding-and-strides-padding-1}
%%tab pytorch
X = torch.rand(size=(8, 8))
conv2d = nn.LazyConv2d(1, kernel_size=3, padding=1)
comp_conv2d(conv2d, X).shape
```

```{.python .input #padding-and-strides-padding-1}
%%tab tensorflow
X = tf.random.uniform(shape=(8, 8))
conv2d = tf.keras.layers.Conv2D(1, kernel_size=3, padding='same')
comp_conv2d(conv2d, X).shape
```

```{.python .input #padding-and-strides-padding-1}
%%tab jax
X = jax.random.uniform(d2l.get_key(), shape=(8, 8))
conv2d = nnx.Conv(1, 1, kernel_size=(3, 3), padding=1,
                  rngs=nnx.Rngs(d2l.get_key()))
comp_conv2d(conv2d, X).shape
```

:begin_tab:`tensorflow`
Keras 的 `Conv2D` 接受 `padding='valid'`（不填充）或 `padding='same'`（输出大小为 $\lceil n/s \rceil$，当 $k$ 为奇数、步幅为 1 时等于对称填充 $(k-1)/2$）；自定义填充宽度则需在 `padding='valid'` 之前使用 `ZeroPadding2D`。输入是通道滞后的：`(batch, height, width, channel)`。
:end_tab:

:begin_tab:`jax`
`nnx.Conv` defaults to `padding='SAME'` and also accepts `'VALID'`, an integer (or per-axis tuple), `'REFLECT'`, or `'CIRCULAR'`. Inputs are channels-last: `(batch, height, width, channel)`.
:end_tab:
### Padding Values
:label:`subsec_padding_values`

零填充隐含地假设图像边框之外是黑色像素。更正式地说，填充规定了一个*边界条件*：在没有测量值的地方为图像边界之外提供值的规则。为考察零填充对输出的影响，我们把一张全为 1 的均匀 $5\times 5$ 图像在四周各填充一个像素的零，并用 :numref:`sec_conv_layer` 的 `corr2d` 与全为 1 的 $3\times 3$ 卷积核做互相关。此时每个输出条目统计的是落入其窗口内的真实图像像素个数。

```{.python .input #padding-and-strides-padding-values}
%%tab mxnet
img = d2l.ones((5, 5))
d2l.corr2d(mnp.pad(img, 1), d2l.ones((3, 3)))
```

```{.python .input #padding-and-strides-padding-values}
%%tab pytorch
img = d2l.ones((5, 5))
d2l.corr2d(F.pad(img, (1, 1, 1, 1)), d2l.ones((3, 3)))
```

```{.python .input #padding-and-strides-padding-values}
%%tab tensorflow
img = d2l.ones((5, 5))
d2l.corr2d(tf.pad(img, [[1, 1], [1, 1]]), d2l.ones((3, 3)))
```

```{.python .input #padding-and-strides-padding-values}
%%tab jax
img = d2l.ones((5, 5))
d2l.corr2d(jnp.pad(img, 1), d2l.ones((3, 3)))
```

内部的输出等于 9，边缘输出降到 6，角落输出降到 4：尽管原图完全均匀，这一层却看到它周围有一圈暗框。这圈人造的暗框会经由后续各层向内传播，网络可以学会把它当作隐式的位置线索；与此同时，边界伪影可能在边缘附近造成网络响应微弱的盲区 :cite:`Alsallakh.Kokhlikyan.Miglani.ea.2020`。两种常见的替代方案可以避免引入零：*反射填充*（reflect padding）把像素沿边界镜像，*复制填充*（replicate padding）把边界值向外重复。二者都把常量图像映射为常量输出，因而在图像生成与修复网络中很受欢迎——那里边框变暗会直接出现在生成的像素中。不过在分类网络中，零填充仍是标准选择，因为它简单，而且能由快速核隐式应用，无需分配更大的填充张量。

## Stride

### Strided Convolution

让 $224\times 224$ 的图像在整个网络中保持全分辨率既昂贵，聚合全局上下文也慢：每个通道每层包含 50,176 个空间位置，而由于每个 $3\times 3$ 卷积只把单元的视野扩大两个像素，单个单元要看全整幅图像需要一百多层。以更大的增量让卷积窗口跨过输入可同时解决这两个问题：既降低空间分辨率，又缩小获得全局上下文所需的深度。

到目前为止，我们的滑动窗口在每行、每列上每次前进一个像素。我们把沿高度和宽方向的步长称为*步幅*（stride）。在垂直步幅 $s_\textrm{h}$ 与水平步幅 $s_\textrm{w}$ 下，该层只在每第 $s_\textrm{h}$ 行与每第 $s_\textrm{w}$ 列上求值卷积核，把输出元素的数量大致削减 $s_\textrm{h} s_\textrm{w}$ 倍。:numref:`img_conv_stride` 在 :numref:`img_conv_pad` 的填充输入上展示了垂直步幅 3 与水平步幅 2（一个非对称的选择，便于区分两个轴）。每个带阴影的输出与产生它的窗口同色：蓝色条目等于来自第一个窗口右移两列窗口的 $0\times0+0\times1+1\times2+2\times3=8$，橙色条目等于来自下移三行窗口的 $0\times0+6\times1+0\times2+0\times3=6$。再向右跨两列就会把窗口推出填充输入的右边缘，因此每行只有两个输出。

![高度与宽度步幅分别为 3 和 2 的互相关。每个带阴影的输出与产生它的窗口同色。](../img/conv-stride.svg)
:label:`img_conv_stride`

要一般地确定输出高度，注意窗口从填充输入的第 0 行开始，且必须完全落在 $n_\textrm{h}+2p_\textrm{h}$ 个填充行之内。其有效的起始行为
$0, s_\textrm{h}, 2s_\textrm{h}, \ldots$ 直到
$n_\textrm{h}+2p_\textrm{h}-k_\textrm{h}$。对宽度应用同样的推理，得到输出形状

$$\left(\left\lfloor\frac{n_\textrm{h}+2p_\textrm{h}-k_\textrm{h}}{s_\textrm{h}}\right\rfloor+1\right)\times\left(\left\lfloor\frac{n_\textrm{w}+2p_\textrm{w}-k_\textrm{w}}{s_\textrm{w}}\right\rfloor+1\right).$$

这里的取整项统计窗口在初始放置之后还能走多少整步，$+1` 则计入起始位置。检验 :numref:`img_conv_stride` 得到 `$\lfloor 3/3\rfloor+1=2$ 行与
$\lfloor 3/2\rfloor+1=2$ 列；令 $s_\textrm{h}=s_\textrm{w}=1$ 即恢复先前的填充公式。当把步幅与保持形状的填充配对时（$2p_\textrm{h}=k_\textrm{h}-1$），输出高度化简为
$\lfloor (n_\textrm{h}-1)/s_\textrm{h}\rfloor+1=\lceil n_\textrm{h}/s_\textrm{h}\rceil$：
步幅 $s$ 把空间分辨率除以 $s$（向上取整）。

一个被 ResNet 家族（:numref:`sec_resnet`）通用的常见下采样层，是填充 1、步幅 2 的 $3\times 3$ 卷积。作用于我们的 $8\times 8$ 输入，它把两个空间维度都减半到 $4\times 4$。

```{.python .input #padding-and-strides-stride-1}
%%tab mxnet
conv2d = nn.Conv2D(1, kernel_size=3, padding=1, strides=2)
comp_conv2d(conv2d, X).shape
```

```{.python .input #padding-and-strides-stride-1}
%%tab pytorch
conv2d = nn.LazyConv2d(1, kernel_size=3, padding=1, stride=2)
comp_conv2d(conv2d, X).shape
```

```{.python .input #padding-and-strides-stride-1}
%%tab tensorflow
conv2d = tf.keras.Sequential([
    tf.keras.layers.ZeroPadding2D(padding=1),
    tf.keras.layers.Conv2D(1, kernel_size=3, padding='valid', strides=2)])
comp_conv2d(conv2d, X).shape
```

```{.python .input #padding-and-strides-stride-1}
%%tab jax
conv2d = nnx.Conv(1, 1, kernel_size=(3, 3), padding=1, strides=2,
                  rngs=nnx.Rngs(d2l.get_key()))
comp_conv2d(conv2d, X).shape
```

:begin_tab:`tensorflow`
在偶数尺寸的输入上以步幅 2 运行时，`padding='same'` 会在底部和
右侧各填充一行、一列，而顶部和左侧不填充，因此输出 $i$
以输入像素 $2i+1$ 而非 $2i$ 为中心。`ZeroPadding2D(1)`
加上 `padding='valid'` 则在两侧各填充 1。
:end_tab:

高度与宽度不必使用相同的卷积核大小、填充或步幅；
输出形状公式对每个轴独立适用。

一个重要的特殊情形是步幅等于卷积核大小且
填充为零：此时各窗口把输入划分成互不重叠的
块。例如，步幅为 16 的 $16\times 16$ 卷积把
$224\times 224$ 的图像切成 $14\times 14$ 的块网格，并把每个块
投影为一个通道输出的向量。这种 *patchify* 词干正是视觉
transformer 把图像转换为词元序列的方式，若干现代 CNN
也以同一运算开篇。

当高度与宽度共用相同设置时，我们略去下标，
简记为 $p$ 与 $s$。除非另有说明，卷积层
默认步幅为 1、零填充（$p=0$）。

:begin_tab:`jax`
In `nnx.Conv`, however, the default is `padding='SAME'`.
:end_tab:

### 步幅与感受野
:label:`subsec_stride_rf`

在 :numref:`sec_conv_layer` 中我们看到，步幅 1 下每个 $k\times k$ 层
沿每个轴把感受野扩大 $k-1$ 个像素，随深度只产生线性
增长。步幅则极大地加速这一增长。经过一个步幅为 2 的层之后，
其输出中相邻条目对应原图中相距两个像素的位置；因此，后续的
$3\times 3$ 卷积核把感受野加宽
$(3-1)\cdot 2=4$ 个输入像素而非 2 个。更一般地，
第 $i$ 层输入中的单步跨越原图的
$\prod_{j<i} s_j$ 个像素，因此一个
由卷积核大小 $k_i$ 与步幅 $s_i$ 构成的 $L$ 层堆叠的顶部单元，其
感受野的宽度为

$$r = 1 + \sum_{i=1}^{L} (k_i - 1) \prod_{j=1}^{i-1} s_j,$$
:eqlabel:`eq_receptive_field`

其中 $i = 1$ 时的空积定义为 1。每一层贡献的是以其
原图像素度量的卷积核跨距；把所有步幅
设为 1 会把每一项化归为 $k_i-1$，恢复
:numref:`sec_conv_layer` 中的线性计数。注意，填充并不进入该公式：
填充决定存在哪些输出位置，而非每个单元观察的补丁
有多宽。比较两个由 $3\times 3$ 卷积构成的三层堆叠，
步幅 $(1, 1, 1)$ 给出 $r = 1+2+2+2 = 7$，而步幅 $(2, 2, 1)$
把可达范围翻倍以上，达到 $r = 1+2+4+8 = 15$。

由于每个步幅都会乘以其上每一层的有效可达范围，
只要还在持续下采样，感受野就呈几何式增长。经过
五个步幅为 2 的阶段（这对图像分类器而言很典型，
其输入为 $224\times 224$）之后，特征图中的单步跨越 32 个输入像素，
使顶层单元仅用寥寥数
层即可看到整幅图像。

## 扩张
:label:`sec_dilation`

### 扩张卷积

带步幅的卷积以空间分辨率为代价换来宽广的感受野。
然而对某些任务，我们既想要宽广的上下文，又想在
每个输入像素上都有输出。单纯扩大卷积核固然会带来更宽的视野，但其
参数量与计算成本随卷积核大小呈二次方增长。
填充与步幅控制的是卷积核被放置的*位置*，而扩张
修改的是*卷积核自身的间距*：*扩张卷积*
:cite:`yu2016dilated` 在相邻权重之间插入间隔，使它们相距
$d$ 个像素求值，其中 $d$ 是*扩张*率。$k\times k$
的卷积核在扩张率 $d$ 下仍只含 $k^2$ 个可学习权重，
却具有 *有效卷积核尺寸*

$$k' = k + (k-1)(d-1) = d(k-1)+1$$

个像素（沿每个轴），即在连续触点之间跳过 $d-1$ 个像素。令
$d=1$ 即恢复普通的稠密卷积。:numref:`fig_conv_dilation`
对比了 $d=1$ 与 $d=2$ 的 $3\times 3$ 卷积核：在扩张率 2 下，同样九个
权重通过每隔一个像素采样覆盖 $5\times 5$ 的足迹，
同时每个输出位置仍只需九次乘法。

![扩张率 1 与扩张率 2 下的 $3\times 3$ 卷积核。在扩张率 2 下，它的九个权重跨据 $5\times 5$ 的足迹。](../img/arch-conv-dilation.svg)
:label:`fig_conv_dilation`

就输出维度而言，扩张卷积核的表现与
大小为 $k'$ 的稠密卷积核完全相同。在我们的带步幅公式中把 $k$ 换成 $k' = d(k-1)+1$，
便得到一个沿任意填充、步幅与扩张的轴计算输出大小的
单一统一表达式：

$$\left\lfloor\frac{n+2p-d(k-1)-1}{s}\right\rfloor+1,$$
:eqlabel:`eq_conv_output_shape`

它对高度与宽度各自独立适用，使用各自
的参数 $n$, $k$, $p$, $s$ 与 $d$。令 $d=1$ 即恢复带步幅的
公式，令 $s=1$ 与 $p=0$ 则一路回到 $n-k+1$。
在我们的 $8\times 8$ 输入上，扩张率为 2 的 $3\times 3$ 卷积核因此应
产生与稠密 $5\times 5$ 卷积核相同的 $4\times 4$ 输出形状。

```{.python .input #padding-and-strides-dilation}
%%tab mxnet
conv2d = nn.Conv2D(1, kernel_size=3, dilation=2)
conv5 = nn.Conv2D(1, kernel_size=5)
comp_conv2d(conv2d, X).shape, comp_conv2d(conv5, X).shape
```

```{.python .input #padding-and-strides-dilation}
%%tab pytorch
conv2d = nn.LazyConv2d(1, kernel_size=3, dilation=2)
conv5 = nn.LazyConv2d(1, kernel_size=5)
comp_conv2d(conv2d, X).shape, comp_conv2d(conv5, X).shape
```

```{.python .input #padding-and-strides-dilation}
%%tab tensorflow
conv2d = tf.keras.layers.Conv2D(1, kernel_size=3, dilation_rate=2)
conv5 = tf.keras.layers.Conv2D(1, kernel_size=5)
comp_conv2d(conv2d, X).shape, comp_conv2d(conv5, X).shape
```

```{.python .input #padding-and-strides-dilation}
%%tab jax
conv2d = nnx.Conv(1, 1, kernel_size=(3, 3), padding='VALID',
                  kernel_dilation=2, rngs=nnx.Rngs(d2l.get_key()))
conv5 = nnx.Conv(1, 1, kernel_size=(5, 5), padding='VALID',
                 rngs=nnx.Rngs(d2l.get_key()))
comp_conv2d(conv2d, X).shape, comp_conv2d(conv5, X).shape
```

### 扩张与感受野

在步幅 1 下，扩张层把感受野加宽 $k'-1 = d(k-1)$ 个像素，因此把每个 $k_i$ 换成其有效尺寸 $k'_i$ 后，:eqref:`eq_receptive_field` 仍然成立。若我们在每层把扩张率翻倍，$d_i = 1, 2, 4, \ldots, 2^{L-1}$，一摞 $L$ 个 $3\times 3$ 卷积核的层就能获得宽度为
$1 + 2(1 + 2 + \cdots + 2^{L-1}) = 2^{L+1}-1$ 的感受野。与带步幅的堆叠一样，它的感受野随深度指数增长，但每一层都保持输入的完整空间分辨率。

:numref:`fig_conv_rf_towers` 把这两种策略并排展示。面板 (a) 是我们的带步幅堆叠（步幅 $(2, 2, 1)$）：三层为顶部单元的视野分别加上 $2$、$4$、$8$ 个像素，总共达到 15 个输入像素。面板 (b) 用步幅 1 与扩张 $(1, 2, 4)$ 实现了完全相同的 15 像素感受野，把顶部单元以完全相同的连接模式连到输入。唯一的差别是空间密度：带步幅的堆叠只保留四分之一的 spatial 位置，而扩张的堆叠对全部位置求值。事实上，在没有填充且权重共享的情况下，带步幅堆叠的输出就是扩张堆叠输出的每第四个条目——即使每层之后施加逐元素非线性也是如此。这使扩张卷积对*稠密预测*任务（如语义分割）尤其有价值：那里我们必须给每个像素指派类别标签，同时还要利用宽广的周围上下文 :cite:`yu2016dilated`。代价是计算与内存，因为每一层都必须处理全分辨率的特征图；另一种方案是先用步幅下采样，之后再用可学习的上采样层（如 :numref:`sec_transposed_conv` 的转置卷积）恢复空间分辨率。

![核大小为 3 的三个堆叠层在一维下顶部单元的感受野。格子是各层计算的位置，带阴影的是顶部单元依赖的位置，连线是卷积核的触点。(a) 步幅 2, 2, 1：第 1 层保留每隔一个位置，第 2、3 层保留每隔三个位置。(b) 步幅 1，扩张 1, 2, 4：每层保留全部位置。两个顶部单元看到的都是同样的 15 个输入像素。](../img/conv-rf-towers.svg)
:label:`fig_conv_rf_towers`

到目前为止，本节的每个例子都在单通道输入上用单个卷积核。真实世界的图像包含多个颜色通道，有用的隐藏层一次要检测几十上百种不同的模式。我们在 :numref:`sec_channels` 中解除这两条限制。

## 小结

没有填充时，卷积沿每个轴把输入缩小 $k-1$ 个像素，并且边界像素被采样的窗口远少于内部像素。给奇数卷积核的每一侧加 $(k-1)/2$ 个像素的填充可以保持输入形状，并使每个输出以其对应的输入像素为中心，不过零填充引入了一个深层网络能够察觉的边界条件。使用步幅 $s > 1$ 只对每第 $s$ 个窗口位置求值，把空间分辨率与计算量按每轴约 $s$ 倍削减，同时使更高层的感受野呈几何式增长。最后，扩张 $d$ 把卷积核的权重分散到 $d(k-1)+1$ 的有效足迹上，在不增加参数的情况下以全分辨率指数扩大感受野。这三种机制都被单一的输出形状公式 :eqref:`eq_conv_output_shape` 所涵盖。

## 练习

1. [code] **Mirror padding.** 镜像填充（也称反射填充，reflect padding）通过把条目关于边界镜像来扩展张量，而不重复边界条目：把向量 $(1, 2, 3)$ 每侧填充一个条目得到 $(2, 1, 2, 3, 2)$。
    1. 实现对二维张量每一侧一个条目的镜像填充，并在一个条目各不相同的 $3 \times 3$ 张量上手工核对结果。
    1. 用镜像填充代替零填充重做 :numref:`subsec_padding_values` 的计算，并解释结果。
    1. 取 $5\times 5$ 的斜坡 $x_{ij} = j` 与条目全为 `$\frac{1}{9}$ 的 $3\times 3$ 卷积核。证明在内部输出等于输入。计算零填充与镜像填充下第一列和最后一列的输出，并找出一种能精确复现斜坡的填充方式。

2. **Dilation and gridding.** 一个网络堆叠四个步幅为 1 的 $3 \times 3$ 卷积。翻倍的扩张日程 $(1, 2, 4, 8)$ 给某个输出元素边长为 $31$ 的感受野。把它与恒定日程 $(4, 4, 4, 4)$ 比较。
    1. 用 :eqref:`eq_receptive_field`（把每个卷积核换成其有效尺寸）计算恒定日程的感受野。
    1. 对每个日程，确定输出实际依赖感受野内的哪些像素并计数。若某日程的输出只依赖其感受野内的稀疏格点，则称其表现出*网格化*（gridding）。
    1. 给出网格化对分割等稠密预测任务有害的一个原因。
    1. ● 给出步幅为 1 的 $3 \times 3$ 卷积堆叠的扩张 $d_1, \ldots, d_L$ 应满足的一个条件，保证输出依赖其感受野内的每个像素，并证明该条件充分。

3. **Strides versus dilations.** 考虑 :numref:`fig_conv_rf_towers` 的两个一维堆叠：无填充，核 $\mathbf{w}_1, \mathbf{w}_2, \mathbf{w}_3$（大小为 3）由两个堆叠共享，每层之后有一个逐元素非线性。
    1. 把每个堆叠在位置 $i$ 处的输出写成输入的函数，并证明带步幅堆叠在位置 $i$ 的输出等于扩张堆叠在位置 $4i$ 的输出。
    1. 对长度为 $n$ 的输入，统计每个堆叠执行的乘法次数（忽略边界）。
    1. 推广第一问：哪些扩张能复现步幅为 $s_1, \ldots, s_L$ 的堆叠？

4. **Shapes through a stem.** 一张 $224\times 224$ 的图像依次穿过四层：填充 3、步幅 2 的 $7\times 7$ 卷积；填充 1、步幅 2 的 $3\times 3$ 卷积；以及两个填充 1、步幅 1 的 $3\times 3$ 卷积。
    1. 给出每一层输出的高度。
    1. 用 :eqref:`eq_receptive_field` 计算最后一层某个单元的感受野。它看到图像宽度的多大比例？
    1. 把前两层替换为单个步幅 4、无填充的 $4\times 4$ 卷积（本节的 patchify 层）。再次给出输出高度与感受野。第一层的相邻窗口还会重叠吗？

:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/67)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/68)
:end_tab:

:begin_tab:`tensorflow`
[Discussions](https://d2l.discourse.group/t/272)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/17997)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §6.3]{.kicker}

填充、步幅与扩张<br>**边界控制 · 空间下采样 · 扩张足迹 · 感受野增长**
:::
:::

::: {.slide title="基础卷积的三个几何困境"}
[动机与空间权衡]{.kicker}

::: {.cols .vc}
::: {.col}
- **边界侵蚀 $\to$ 填充（$p$）：** 十个无填充的 $5 \times 5$ 层把 $240 \times 240$ 的图像缩到 $200 \times 200$（丢失 30% 的面积）；填充 $p = (k-1)/2$ 保持分辨率。
- **线性的慢速感受野增长 $\to$ 步幅（$s$）：** 步幅 1 的 $3 \times 3$ 层需要 $>110$ 层才能覆盖 $224 \times 224$；步幅 $s > 1$ 使可达范围几何式增长。
- **全分辨率上下文 $\to$ 扩张（$d$）：** 把卷积核触点隔开 $d$ 个像素，且不增加参数。
:::

::: {.col .fig .big}
@fig:ch06-cnn-border-erosion
:::
:::
:::

::: {.slide title="为何无填充卷积对边界像素采样不足"}
[边界像素利用率]{.kicker}

即使在单个无填充的 $k \times k$ 层中，靠近边框的像素参与的滑动窗口也远少于内部像素：

![](../img/conv-reuse.svg){.nostretch width=62% fig-align="center"}

- **内部与角落的悬殊：** 距边框 $\ge k-1$ 的任一内部像素参与 $k^2$ 个窗口（$5 \times 5$ 卷积核时为 $25$ 个窗口），边缘像素最多出现在 $k$ 个窗口中，角落像素则**只出现在 1 个窗口中**。
- **累积的中心偏置：** 跨堆叠的各层，无填充卷积以指数方式压低靠近图像边框的信息。
:::

::: {.slide title="零填充恢复边界与输出尺寸"}
[每侧对称填充]{.kicker}

在输入的上下各加 $p_\textrm{h}$ 行零、左右各加 $p_\textrm{w}$ 列零，把有效输入网格扩展为 $(n_\textrm{h} + 2p_\textrm{h}) \times (n_\textrm{w} + 2p_\textrm{w})$：

::: {.cols .vc}
::: {.col}
$$\textrm{Output shape} = (n_\textrm{h} + 2p_\textrm{h} - k_\textrm{h} + 1) \times (n_\textrm{w} + 2p_\textrm{w} - k_\textrm{w} + 1)$$

- **保持形状（"same"）的填充：** 取 $p_\textrm{h} = (k_\textrm{h}-1)/2$ 与 $p_\textrm{w} = (k_\textrm{w}-1)/2$ 抵消 $k - 1$ 的收缩，使输出匹配 $n_\textrm{h} \times n_\textrm{w}$。
- **示例（$3 \times 3$ 输入，$p=1$，$2 \times 2$ 卷积核）：** 填充把 $3 \times 3 \to 5 \times 5$，得到 $4 \times 4$ 而非 $2 \times 2$ 的输出。
:::

::: {.col .fig}
![](../img/conv-pad.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="为什么卷积核几乎总是奇数"}
[对称填充下的网格对齐]{.kicker}

::: {.cols .vc}
::: {.col}
- **奇数 $k \in \{1, 3, 5, 7\}$：** $k - 1$ 为偶数，因此 $p = (k-1)/2$ 对两侧对称填充，且每个窗口都以输入像素 $(i, j)$ 为中心。
- **为什么偶数 $k$ 别扭：** $k - 1$ 为奇数，迫使非对称填充（$p_{\textrm{left}} \ne p_{\textrm{right}}$）并在层间产生半个像素的坐标偏移。
:::

::: {.col .fig .big}
@fig:ch06-cnn-odd-vs-even-kernel
:::
:::
:::

::: {.slide title="在代码中验证保持形状的填充"}
[批量与通道包装助手]{.kicker}

内置的二维卷积层期望携带批量与通道轴的 4D 张量。我们的助手 `comp_conv2d` 用大小为 1 的批量/通道维度包装二维矩阵 $(H, W)$，并返回二维空间输出：

@padding-and-strides-zero-padding-1

@padding-and-strides-padding-1
:::

::: {.slide title="边界陷阱：作为暗框的零填充"}
[隐式位置泄漏 vs. 反射/复制填充]{.kicker}

::: {.cols .vc}
::: {.col}
@padding-and-strides-padding-values

- **边框变暗（$9 \to 6 \to 4$）：** 零填充制造一圈人造暗框，把绝对空间位置泄漏给深层。
- **生成式修复：** 反射或复制填充把常量强度一直保持到边界。
:::

::: {.col .fig}
@fig:ch06-cnn-padding-dark-frame
:::
:::
:::

::: {.slide title="带步幅的卷积：对网格下采样"}
[让滑动窗口每次跨过 s > 1 个像素]{.kicker}

与其在每个像素上求值卷积核（$s = 1$），垂直步幅 $s_\textrm{h}$ 与水平步幅 $s_\textrm{w}$ 使窗口每步移动 $s_\textrm{h}$ 行、$s_\textrm{w}$ 列：

::: {.cols .vc}
::: {.col}
- **示例（在填充后的 $3 \times 3$ 上取 $s_\textrm{h} = 3$、$s_\textrm{w} = 2$）：**
  - 左上窗口（灰）：$0\cdot 0 + 0\cdot 1 + 0\cdot 2 + 0\cdot 3 = 0$。
  - 右移 2 列（蓝）：$0\cdot 0 + 0\cdot 1 + 1\cdot 2 + 2\cdot 3 = 8$。
  - 下移 3 行（橙）：$0\cdot 0 + 6\cdot 1 + 0\cdot 2 + 0\cdot 3 = 6$。
- **计算节省：** 只对每第 $s$ 行、每第 $s$ 列求值，把输出激活与乘加次数削减 $s_\textrm{h} s_\textrm{w}$ 倍。
:::

::: {.col .fig}
![](../img/conv-stride.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="推导带步幅的输出形状公式"}
[统计有效步数并计入起始位置]{.kicker}

::: {.cols .vc}
::: {.col}
$$h_\textrm{o} = \left\lfloor \frac{n_\textrm{h} + 2p_\textrm{h} - k_\textrm{h}}{s_\textrm{h}} \right\rfloor + 1$$

- **步数统计：** 在下标 0 处放下第一个大小为 $k$ 的窗口后，剩余的 $n + 2p - k$ 个像素容纳 $\lfloor (n+2p-k)/s \rfloor$ 个大小为 $s$ 的步子。
- **配合 "same" 填充（$2p = k - 1$）：** 化简为 $h_\textrm{o} = \lceil n / s \rceil$，干净地把分辨率除以 $s$。
:::

::: {.col .fig}
@fig:ch06-cnn-stride-step-derivation
:::
:::
:::

::: {.slide title="代码与设计模式中的带步幅下采样"}
[三种经典的填充与步幅模式]{.kicker}

::: {.cols .vc}
::: {.col}
@padding-and-strides-stride-1

- **三种标准模式：** 保持分辨率（$k=3, p=1, s=1$）、在阶段边界减半分辨率（$k=3, p=1, s=2$）、或划分为不重叠的词元（$p=0, s=k$）。
:::

::: {.col .fig}
@fig:ch06-cnn-three-stride-regimes
:::
:::
:::

::: {.slide title="步幅下感受野的几何式增长"}
[早期步幅如何放大所有下游卷积核]{.kicker}

::: {.cols .vc}
::: {.col}
$$r = 1 + \sum_{i=1}^{L} (k_i - 1) \prod_{j=1}^{i-1} s_j$$

- **累积乘子 $\prod_{j < i} s_j$：** 每个早期的步幅都会放大其上所有层的空间可达范围（且与填充 $p$ 无关）。
- **线性 vs. 几何可达：** 三个 $3 \times 3$ 层在 $s=(1,1,1)$ 时覆盖 $r = 7$，在 $s=(2,2,1)$ 时达到 $r = 15$。
:::

::: {.col .fig}
@fig:ch06-cnn-geometric-rf-stride
:::
:::
:::

::: {.slide title="扩张卷积：在步幅 1 下扩大足迹"}
[以扩张率 d 隔开卷积核触点]{.kicker}

当任务需要宽的感受野又*不*损失空间分辨率时（如逐像素语义分割），**扩张**在相邻的卷积核触点之间插入 $d - 1$ 个像素的间隔：

::: {.cols .vc}
::: {.col}
- **有效卷积核尺寸 $k'$：** 扩张率为 $d$ 的 $k \times k$ 卷积核跨距为：
  $$k' = k + (k - 1)(d - 1) = d(k - 1) + 1$$
- **零额外参数或 FLOPs：** 在 $d = 2$ 时，$3 \times 3$ 卷积核跨过 $5 \times 5$ 的足迹（$k' = 2(2)+1 = 5$），每像素只用 **$9$ 个权重与 $9$ 次乘加**而非 $25$。
:::

::: {.col .fig}
![](../img/arch-conv-dilation.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="统一形状公式：填充、步幅与扩张"}
[代入有效卷积核尺寸 k' = d(k - 1) + 1]{.kicker}

在带步幅的输出形状公式中把 $k` 换成 `$k' = d(k - 1) + 1`，即得支配每一维卷积层沿一个轴行为的总方程：

$$n_\textrm{out} = \left\lfloor \frac{n + 2p - d(k - 1) - 1}{s} \right\rfloor + 1$$

@padding-and-strides-dilation

- **合理性检验：** 在 $8 \times 8$ 无填充输入（$p=0, s=1$）上，扩张 $d=2$ 的 $3 \times 3$ 卷积核有效尺寸为 $k' = 5$，产生与稠密 $5 \times 5$ 卷积核完全相同的 $4 \times 4$ 输出形状。
:::

::: {.slide title="带步幅的塔与扩张的塔：可达范围与密度"}
[比较步幅 (2, 2, 1) 与扩张 (1, 2, 4)]{.kicker}

在感受野公式中把 $k_i - 1$ 换成 $k'_i - 1 = d_i(k_i - 1)$ 可见：在步幅 1 下令扩张率翻倍（$d_i = 2^{i-1}$）会使感受野**指数**增长（$3 \times 3$ 卷积核时 $r = 2^{L+1} - 1$）：

![](../img/conv-rf-towers.svg){.nostretch width=60% fig-align="center"}

- **(a) 带步幅的塔（$s = 2, 2, 1$，$d = 1, 1, 1$）：** 达到 $r = 1 + 2 + 4 + 8 = 15$ 个输入像素，下采样到每第 4 个空间位置（2D 中便宜 $16\times$）。
- **(b) 扩张的塔（$s = 1, 1, 1$，$d = 1, 2, 4$）：** 经由相同的触点连线达到完全相同的 $r = 1 + 2(1) + 2(2) + 2(4) = 15$ 个输入像素，同时以全分辨率对**每个空间位置**求值。
:::

::: {.slide title="系统陷阱：扩张网格化伪影"}
[为什么恒定扩张日程会制造盲格]{.kicker}

::: {.cols .vc}
::: {.col}
- **网格化风险：** 恒定扩张 $d = (4, 4, 4, 4)$ 只采样偏移 $(i+4a, j+4b)$，在 $33 \times 33$ 的盒子里只读到 $1{,}089$ 个像素中的 $81$ 个（$7.4\%$）。
- **对细小结构失明：** 落在 4 像素格线之间的小物体永远碰不到任何权重。
- **指数修复：** 翻倍日程 $d = (1, 2, 4, 8)$ 跨过每个间隙，达到 100% 的密集覆盖（$r = 31$）。
:::

::: {.col .fig .big}
@fig:ch06-cnn-dilation-gridding
:::
:::
:::

::: {.slide title="概念自检：形状与感受野"}
[概念自检]{.kicker}

检验你对统一形状与感受野公式的掌握：

1. **无填充与带填充的堆叠：** 当 $28 \times 28$ 的图像以步幅 1 依次穿过三个无填充的 $5 \times 5$ 层时，输出形状是什么？每侧填充多少 $p$ 能在三层中都保持 $28 \times 28$？
2. **ResNet 风格的词干：** 一张 $224 \times 224$ 的图像先穿过 $7 \times 7$ 卷积（$p=3, s=2$），再穿过 $3 \times 3$ 卷积（$p=1, s=2$）。每层之后的空间输出形状是什么？第二层之后某个单元的感受野 $r$ 是多少？
3. **扩张下的保持形状填充：** 对扩张率 $d = 4$、步幅 $s = 1$ 的 $3 \times 3$ 卷积核，每侧填充多少 $p$ 能保持输入的高度与宽度？

::: {.d2l-note .fragment .fade-up}
**答案：**
(1) 每个无填充的 $5 \times 5$ 层减去 $4$ 个像素：$28 \to 24 \to 20 \to 16$（$16 \times 16$）。每侧填充 $p = (5-1)/2 = 2` 可在三层中保持 `$28 \times 28$。
(2) 第 1 层输出：$\lfloor(224+6-7)/2\rfloor + 1 = 112 \times 112$。第 2 层输出：$\lfloor(112+2-3)/2\rfloor + 1 = 56 \times 56$。第 2 层后的感受野：$r = 1 + (7-1)(1) + (3-1)(2) = 1 + 6 + 4 = 11$ 个像素。
(3) 有效卷积核尺寸为 $k' = 4(3-1)+1 = 9$，因此保持形状的填充需要每侧 $p = (k'-1)/2 = 4$ 个像素。
:::
:::

::: {.slide title="小结与要点"}
[小节综合]{.kicker}

| 超参数 | 对输出尺寸 $n_\textrm{out}$ 的影响 | 对感受野 $r$ 的影响 | 系统与架构角色 |
|---|---|---|---|
| **填充（每侧 $p$）** | 给有效输入长度加 $2p$ | 无（$r$ 与 $p$ 无关） | 防止边界收缩；$s=1$ 时 $p = (k-1)/2$ 保持 $H \times W$ |
| **步幅（$s$）** | 输出长度除以 $s$（约 $\lceil n/s \rceil$） | 把其后所有层的可达范围乘以 $s$ | 激活与乘加削减 $s^2$ 倍；感受野几何式增长 |
| **扩张（$d$）** | 把卷积核扩展为 $k \to k' = d(k-1)+1$ | 给 $r$ 加 $d(k-1) \prod_{j<i} s_j$ | 全分辨率下感受野指数增长（零额外参数） |
| **总公式** | $\lfloor (n + 2p - d(k-1) - 1)/s \rfloor + 1$ | $1 + \sum_{i=1}^L d_i(k_i - 1)\prod_{j<i} s_j$ | 支配全部 1D、2D、3D 卷积与池化层 |

::: {.d2l-note}
**下一节（§{sec_channels}）：** 把卷积从单通道 2D 网格扩展到输入与输出通道构成的 3D 堆叠，计清 $c_\textrm{i} c_\textrm{o}$ 的计算/内存开销，并构建 $1 \times 1$ 瓶颈层。
:::
:::
