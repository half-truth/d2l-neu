# 多尺度目标检测（Multiscale Object Detection）
:label:`sec_multiscale-object-detection`


在 :numref:`sec_anchor` 中，
我们为输入图像的每个像素生成了多个以它为中心的锚框（anchor box）。
本质上讲，这些锚框
是对图像不同区域的采样。
然而，
如果为*每一个*像素都生成锚框，
我们最终要计算的锚框可能会多到无法承受。
设想一张 $561 \times 728$ 的输入图像。
如果以五个形状各异的锚框为中心
为每个像素生成锚框，
那么图像上需要标记和预测的锚框将超过两百万个（$561 \times 728 \times 5$）。

## 多尺度锚框（Multiscale Anchor Boxes）
:label:`subsec_multiscale-anchor-boxes`

你可能已经意识到，
减少图像上的锚框数量并不困难。
例如，我们可以只在输入图像中
均匀采样一小部分像素，
并以它们为中心生成锚框。
此外，
在不同的尺度下，
我们可以生成不同数量、不同大小的锚框。
直观地说，
较小的物体
比较小的物体更容易
出现在图像上。
举个例子，
$1 \times 1$、$1 \times 2$ 和 $2 \times 2$ 的物体
分别有 4、2 和 1 种可能的方式
出现在 $2 \times 2$ 的图像上。
因此，当使用较小的锚框检测较小的物体时，我们可以采样更多的区域，
而对于较大的物体，我们可以采样较少的区域。

为了演示如何在多个尺度下
生成锚框，让我们先读取一张图像。
它的高度和宽度分别为 561 和 728 像素。

```{.python .input #multiscale-object-detection-multiscale-anchor-boxes-1}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #multiscale-object-detection-multiscale-anchor-boxes-1}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #multiscale-object-detection-multiscale-anchor-boxes-1}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #multiscale-object-detection-multiscale-anchor-boxes-1}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #multiscale-object-detection-multiscale-anchor-boxes-6}
#@tab mxnet
from mxnet import image
```

```{.python .input #multiscale-object-detection-multiscale-anchor-boxes-7}
#@tab mxnet
img = image.imread('../img/catdog.jpg')
h, w = img.shape[:2]
h, w
```

```{.python .input #multiscale-object-detection-multiscale-anchor-boxes-7}
#@tab pytorch, jax, tensorflow
img = d2l.plt.imread('../img/catdog.jpg')
h, w = img.shape[:2]
h, w
```

回顾一下 :numref:`sec_conv_layer` 中的内容，
我们将卷积层输出的二维数组
称为特征图（feature map）。
通过定义特征图的形状，
我们可以确定任意图像上均匀采样的锚框的中心。


`display_anchors` 函数定义如下。
我们在特征图（`fmap`）上生成锚框（`anchors`），以每个单元（像素）作为锚框的中心。
由于锚框（`anchors`）中的
$(x, y)$ 轴坐标值
已经除以了特征图（`fmap`）的宽度和高度，
这些值都介于 0 和 1 之间，
表示锚框
在特征图中的相对位置。

由于锚框（`anchors`）的中心
分布在特征图（`fmap`）上的所有单元上，
就相对空间位置而言，
这些中心必须在任意输入图像上
*均匀*分布。
更具体地说，
给定特征图的宽度和高度分别为 `fmap_w` 和 `fmap_h`，
下面的函数将在任意输入图像上
*均匀*采样
`fmap_h` 行和 `fmap_w` 列中的像素。
以这些均匀采样的像素为中心，
将生成尺度为 `s`（假设列表 `s` 的长度为 1）、
具有不同高宽比（`ratios`）的锚框。

```{.python .input #multiscale-object-detection-multiscale-anchor-boxes-2}
#@tab mxnet
def display_anchors(fmap_w, fmap_h, s):
    d2l.set_figsize()
    # Values on the first two dimensions do not affect the output
    fmap = mnp.zeros((1, 10, fmap_h, fmap_w))
    anchors = npx.multibox_prior(fmap, sizes=s, ratios=[1, 2, 0.5])
    bbox_scale = mnp.array((w, h, w, h))
    d2l.show_bboxes(d2l.plt.imshow(img.asnumpy()).axes,
                    anchors[0] * bbox_scale)
```

```{.python .input #multiscale-object-detection-multiscale-anchor-boxes-2}
#@tab pytorch
def display_anchors(fmap_w, fmap_h, s):
    d2l.set_figsize()
    # Values on the first two dimensions do not affect the output
    fmap = d2l.zeros((1, 10, fmap_h, fmap_w))
    anchors = d2l.multibox_prior(fmap, sizes=s, ratios=[1, 2, 0.5])
    bbox_scale = d2l.tensor((w, h, w, h))
    d2l.show_bboxes(d2l.plt.imshow(img).axes,
                    anchors[0] * bbox_scale)
```

```{.python .input #multiscale-object-detection-multiscale-anchor-boxes-2}
#@tab jax
def display_anchors(fmap_w, fmap_h, s):
    d2l.set_figsize()
    # Values on the first two dimensions do not affect the output
    fmap = jnp.zeros((1, 10, fmap_h, fmap_w))
    anchors = d2l.multibox_prior(fmap, sizes=s, ratios=[1, 2, 0.5])
    bbox_scale = jnp.array((w, h, w, h))
    d2l.show_bboxes(d2l.plt.imshow(img).axes,
                    anchors[0] * bbox_scale)
```

```{.python .input #multiscale-object-detection-multiscale-anchor-boxes-2}
#@tab tensorflow
def display_anchors(fmap_w, fmap_h, s):
    d2l.set_figsize()
    # Values on the first two dimensions do not affect the output
    fmap = tf.zeros((1, 10, fmap_h, fmap_w))
    anchors = d2l.multibox_prior(fmap, sizes=s, ratios=[1, 2, 0.5])
    bbox_scale = tf.constant((w, h, w, h), dtype=tf.float32)
    d2l.show_bboxes(d2l.plt.imshow(img).axes,
                    anchors[0] * bbox_scale)
```

首先，我们来考虑
较小物体的检测。
为了在显示时更容易区分，这里不同中心的锚框互不重叠：
锚框的尺度被设为 0.15，
特征图的高度和宽度被设为 4。我们可以看到，
图像上 4 行 4 列的锚框中心是均匀分布的。

```{.python .input #multiscale-object-detection-multiscale-anchor-boxes-3}
display_anchors(fmap_w=4, fmap_h=4, s=[0.15])
```

接下来，我们将特征图的高度和宽度减半，并使用更大的锚框来检测更大的物体。当尺度设为 0.4 时，
一些锚框之间会出现重叠。

```{.python .input #multiscale-object-detection-multiscale-anchor-boxes-4}
display_anchors(fmap_w=2, fmap_h=2, s=[0.4])
```

最后，我们进一步将特征图的高度和宽度减半，并将锚框的尺度增加到 0.8。此时锚框的中心就是图像的中心。

```{.python .input #multiscale-object-detection-multiscale-anchor-boxes-5}
display_anchors(fmap_w=1, fmap_h=1, s=[0.8])
```

## 多尺度检测（Multiscale Detection）


由于我们已经生成了多尺度锚框，
我们将用它们在不同尺度下
检测各种大小的物体。
在接下来的内容中，
我们将介绍一种基于 CNN 的多尺度目标检测
方法，并将在 :numref:`sec_ssd` 中
实现它。

在某个尺度下，
假设我们拥有 $c$ 个形状为 $h \times w$ 的特征图。
使用 :numref:`subsec_multiscale-anchor-boxes` 中的方法，
我们生成 $hw$ 组锚框，
其中每组包含 $a$ 个具有相同中心的锚框。
例如，
在 :numref:`subsec_multiscale-anchor-boxes` 实验的第一个尺度中，
给定十张（通道数）$4 \times 4$ 的特征图，
我们生成了 16 组锚框，
其中每组包含 3 个具有相同中心的锚框。
接下来，基于真实边界框（ground-truth bounding box），
每个锚框都会被标记上类别和偏移量。在当前尺度下，目标检测模型需要预测输入图像上 $hw$ 组锚框的类别和偏移量，其中不同组的中心各不相同。


假设这里的 $c$ 个特征图
是 CNN 基于输入图像前向传播得到的
中间输出。
由于每个特征图上有 $hw$ 个不同的空间位置，
同一空间位置可以被视为
拥有 $c$ 个单元。
根据 :numref:`sec_conv_layer` 中
感受野（receptive field）的定义，
特征图在同一空间位置上的
这 $c$ 个单元
在输入图像上拥有相同的感受野：
它们表示输入图像中
同一感受野内的信息。
因此，我们可以将特征图
在同一空间位置上的 $c$ 个单元
变换为
以该空间位置为中心生成的
$a$ 个锚框的
类别和偏移量。
从本质上讲，
我们利用输入图像在某一感受野内的信息
来预测输入图像上
接近该感受野的
那些锚框的类别和偏移量。


当不同层的特征图
在输入图像上拥有不同大小的感受野时，
它们可以用来检测不同大小的物体。
例如，我们可以设计这样一个神经网络：
越靠近输出层的特征图单元
拥有越宽的感受野，
因此它们可以从输入图像中检测到较大的物体。

简而言之，我们可以利用
深度神经网络对图像的多层次表征
来进行多尺度目标检测。
我们将在 :numref:`sec_ssd` 中
通过一个具体的例子展示它的工作原理。




## 小结

* 在多个尺度下，我们可以生成不同大小的锚框来检测不同大小的物体。
* 通过定义特征图的形状，我们可以确定任意图像上均匀采样的锚框的中心。
* 我们利用输入图像在某一感受野内的信息，来预测输入图像上接近该感受野的那些锚框的类别和偏移量。
* 通过深度学习，我们可以利用其对图像的多层次表征来进行多尺度目标检测。


## 练习

1. 根据我们在 :numref:`sec_alexnet` 中的讨论，深度神经网络会为图像学习到抽象程度逐层递增的层次化特征。在多尺度目标检测中，不同尺度下的特征图是否对应不同的抽象层次？为什么是或为什么不是？
1. 在 :numref:`subsec_multiscale-anchor-boxes` 实验的第一个尺度（`fmap_w=4, fmap_h=4`）下，生成允许彼此重叠的均匀分布锚框。
1. 给定一个形状为 $1 \times c \times h \times w$ 的特征图变量，其中 $c$、$h$ 和 $w$ 分别是特征图的通道数、高度和宽度。如何将该变量变换为锚框的类别和偏移量？输出的形状是什么？
1. 粗网格上的锚框即使大小与物体匹配，也可能错过该物体。考虑以归一化坐标表示的边长为 $s$ 的方形锚框，其中心位于一个 $f \times f$ 的网格上（就像 `display_anchors` 为比例 1 生成的那样），以及一个边长相同的方形物体，其中心可以位于任意位置。
    1. 证明物体与其最近锚框之间可能的最小 IoU 为 $u^2/(2 - u^2)$，其中 $u = \max(0, 1 - 1/(2fs))$。
    1. 对 :numref:`subsec_multiscale-anchor-boxes` 中的三种设置 $(f, s) = (4, 0.15)$、$(2, 0.4)$ 和 $(1, 0.8)$ 分别求值。当 $f = 1$ 时，利用物体必须位于图像内这一事实。
    1. 以网格步长为单位度量的锚框边长 $fs$ 必须达到多大，才能使每个这样的物体都有一个 IoU 至少为 0.5 的锚框（即 `assign_anchor_to_bbox` 的阈值）？
1. 用图像的宽度和高度对 :numref:`sec_bbox` 中的 `dog_bbox` 和 `cat_bbox` 进行归一化。对于本节中 `display_anchors` 用到的三种设置，使用 `d2l.box_iou` 分别计算每个动物与锚框之间的最大 IoU，并以表格形式报告这六个值。哪种设置对每个动物的拟合最好？然后将三种设置的全部 63 个锚框合并在一起，用 `d2l.multibox_target` 对它们进行标记。每个动物各获得多少个正类锚框？这对应 :numref:`subsec_labeling-anchor-boxes` 中分配算法的哪一步？


:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/371)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/1607)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/1607)
:end_tab:

:begin_tab:`tensorflow`
[Discussions](https://d2l.discourse.group/t/1607)
:end_tab:

<!-- slides -->

::: {.slide title="多尺度检测（Multiscale Detection）"}
单个特征图无法检测所有尺度的物体——
小物体在深层特征图上小到难以分辨，大物体
又无法被浅层特征图的感受野容纳。
解决办法是：在**多张特征图**上生成锚框，
每张特征图针对不同的大小范围。

下面是 SSD 和 FPN 都在使用的配方：

- 浅层特征图（高分辨率）→ 面向小物体的
  小锚框。
- 中间层特征图 → 中等锚框。
- 深层特征图（低分辨率，大感受野）→
  大锚框。

每张特征图都有自己的分类 + 回归头。
把所有特征图上的预测拼接起来，
再用 NMS 剪枝。
:::

::: {.slide title="Setup"}
@multiscale-object-detection-multiscale-anchor-boxes-1
@multiscale-object-detection-multiscale-anchor-boxes-7
:::

::: {.slide title="特征图上的锚框（Anchors on a feature map）"}
在特征图的每个像素上铺放 $n + m - 1$ 个
锚框。像素位置可以反投影回图像坐标，
因此更小的特征图意味着更少的候选中心，
但更大的感受野：

@multiscale-object-detection-multiscale-anchor-boxes-2
:::

::: {.slide title="细粒度特征图上的小物体（Small objects on a fine map）"}
$4 \times 4$ 特征图、较小的锚框尺度 → 对图像
小区域的密集覆盖。注意大量的锚框中心：
这种密度正是小物体所需要的。

@multiscale-object-detection-multiscale-anchor-boxes-3
:::

::: {.slide title="较粗特征图上的中等物体（Medium objects on a coarser map）"}
$2 \times 2$ 特征图、较大的锚框尺度——
更少的锚框，每个覆盖更大的范围：

@multiscale-object-detection-multiscale-anchor-boxes-4
:::

::: {.slide title="最粗特征图上的大物体（Large objects on the coarsest map）"}
$1 \times 1$ 特征图、锚框尺度 0.8——
把整幅图像当作单个锚框，并使用若干种高宽比。
这一层无法定位微小的细节，
但它能匹配占据图像大部分的物体。

@multiscale-object-detection-multiscale-anchor-boxes-5
:::

::: {.slide title="回顾（Recap）"}
- 多尺度 = 在不同分辨率的若干特征图上生成锚框。
- 每张特征图处理自己负责的大小范围；锚框
  总数随尺度数量线性增长。
- 这是 SSD 金字塔的基础；FPN 通过自顶向下的
  特征融合对此加以改进。
- 现代检测器（RetinaNet、FCOS、DETR）都依赖
  某种多尺度先验。
:::
