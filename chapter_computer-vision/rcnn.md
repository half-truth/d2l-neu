# 基于区域的卷积神经网络（Region-based CNN，R-CNN）
:label:`sec_rcnn`

除了 :numref:`sec_ssd` 中描述的单发多框检测（single shot multibox detection）之外，基于区域的卷积神经网络（region-based CNN）或称基于 CNN 特征的区域（regions with CNN features, R-CNN），也是将深度学习应用于目标检测的众多开创性方法之一 :cite:`Girshick.Donahue.Darrell.ea.2014`。本节将介绍 R-CNN 及其一系列改进：Fast R-CNN :cite:`Girshick.2015`、Faster R-CNN :cite:`Ren.He.Girshick.ea.2015` 以及 Mask R-CNN :cite:`He.Gkioxari.Dollar.ea.2017`。由于篇幅有限，我们只关注这些模型的设计。



## R-CNN（区域卷积神经网络）


*R-CNN* 首先从输入图像中提取许多（例如 2000 个）*区域提议*（region proposal）（例如，锚框也可以被视为区域提议），并为它们标注类别和边界框（例如偏移量） :cite:`Girshick.Donahue.Darrell.ea.2014`。然后，用 CNN 对每个区域提议执行前向传播以提取其特征。接着，用每个区域提议的特征来预测该区域提议的类别和边界框。


![R-CNN 模型。](../img/r-cnn.svg)
:label:`fig_r-cnn`

:numref:`fig_r-cnn` 展示了 R-CNN 模型。具体而言，R-CNN 由以下四个步骤组成：

1. 在输入图像上执行*选择性搜索*（selective search），提取多个高质量的区域提议 :cite:`Uijlings.Van-De-Sande.Gevers.ea.2013`。这些提议的区域通常在多个尺度下选取，具有不同的形状和大小。每个区域提议都将被标注一个类别和一个真实边界框。
1. 选择一个预训练的 CNN，并在其输出层之前将其截断。将每个区域提议调整为网络所需的输入尺寸，通过前向传播输出该区域提议提取的特征。
1. 将每个区域提议的提取特征和标注类别作为一个样本，训练多个支持向量机来对目标进行分类，其中每个支持向量机单独判断该样本是否包含某个特定类别。
1. 将每个区域提议的提取特征和标注边界框作为一个样本，训练一个线性回归模型来预测真实边界框。


尽管 R-CNN 模型使用预训练的 CNN 有效地提取了图像特征，但它的速度很慢。想象一下，我们从单个输入图像中选取数千个区域提议：这需要数千次 CNN 前向传播才能执行目标检测。如此巨大的计算量使得 R-CNN 难以在真实应用中被广泛使用。

## Fast R-CNN（快速 R-CNN）

R-CNN 的主要性能瓶颈在于对每个区域提议独立进行 CNN 前向传播，而没有共享计算。由于这些区域通常存在重叠，独立的特征提取导致了大量的重复计算。*Fast R-CNN* 相对于 R-CNN 的主要改进之一是，CNN 前向传播只在整张图像上执行一次 :cite:`Girshick.2015`。

![Fast R-CNN 模型。](../img/fast-rcnn.svg)
:label:`fig_fast_r-cnn`

:numref:`fig_fast_r-cnn` 描述了 Fast R-CNN 模型。它的主要计算如下：


1. 与 R-CNN 相比，Fast R-CNN 中用于特征提取的 CNN 的输入是整张图像，而不是各个区域提议。此外，这个 CNN 是可训练的。给定输入图像，设 CNN 输出的形状为 $1 \times c \times h_1 \times w_1$。
1. 假设选择性搜索生成 $n$ 个区域提议。这些区域提议（形状各异）在 CNN 输出上标出了感兴趣区域（regions of interest，形状也各异）。然后，这些感兴趣区域进一步提取相同形状的特征（比如指定高度 $h_2$ 和宽度 $w_2$），以便于拼接。为实现这一点，Fast R-CNN 引入了*感兴趣区域池化*（region of interest (RoI) pooling）层：CNN 输出和区域提议被输入该层，输出形状为 $n \times c \times h_2 \times w_2$ 的拼接特征，即对所有区域提议进一步提取的特征。
1. 使用全连接层将拼接后的特征变换为形状 $n \times d$ 的输出，其中 $d$ 取决于模型设计。
1. 预测这 $n$ 个区域提议各自的类别和边界框。更具体地说，在类别和边界框预测中，将全连接层的输出分别变换为形状 $n \times q$ 的输出（$q$ 为类别数）和形状 $n \times 4$ 的输出。类别预测使用 softmax 回归。


Fast R-CNN 提出的感兴趣区域池化层与 :numref:`sec_pooling` 中介绍的池化层不同。在池化层中，我们通过指定池化窗口、填充和步幅的大小来间接控制输出形状。相比之下，我们可以在感兴趣区域池化层中直接指定输出形状。

例如，设每个区域输出的高度和宽度分别为 $h_2$ 和 $w_2$。对于任何形状为 $h \times w$ 的感兴趣区域窗口，该窗口被划分为 $h_2 \times w_2$ 的子窗口网格，其中每个子窗口的形状约为 $(h/h_2) \times (w/w_2)$。在实践中，任何子窗口的高度和宽度都应向上取整，并取其中的最大元素作为该子窗口的输出。因此，即使感兴趣区域的形状各不相同，感兴趣区域池化层也能提取出相同形状的特征。


作为一个说明性的例子，在 :numref:`fig_roi` 中，我们在 $4 \times 4$ 的输入上选取了左上角的 $3\times 3$ 感兴趣区域。对于该感兴趣区域，我们使用 $2\times 2$ 的感兴趣区域池化层，得到 $2\times 2$ 的输出。请注意，划分出的四个子窗口分别包含元素 0、1、4、5（最大值为 5）；2 和 6（最大值为 6）；8 和 9（最大值为 9）；以及 10。

![一个 $2\times 2$ 的感兴趣区域池化层。](../img/roi.svg)
:label:`fig_roi`

下面我们演示感兴趣区域池化层的计算。假设 CNN 提取的特征 `X` 的高度和宽度均为 4，且只有一个通道。

```{.python .input #rcnn-fast-r-cnn-1}
#@tab mxnet
from mxnet import np, npx

npx.set_np()

X = np.arange(16).reshape(1, 1, 4, 4)
X
```

```{.python .input #rcnn-fast-r-cnn-1}
#@tab pytorch
import torch
import torchvision

X = torch.arange(16.).reshape(1, 1, 4, 4)
X
```

```{.python .input #rcnn-fast-r-cnn-1}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #rcnn-fast-r-cnn-1}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #rcnn-fast-r-cnn-4}
#@tab jax
X = jnp.arange(16.).reshape(1, 1, 4, 4)
X
```

```{.python .input #rcnn-fast-r-cnn-4}
#@tab tensorflow
# TF uses NHWC; we store the 4x4 feature map as (1, 4, 4, 1)
X = tf.cast(tf.reshape(tf.range(16), (1, 4, 4, 1)), tf.float32)
X
```

我们进一步假设输入图像的高度和宽度均为 40 像素，并且选择性搜索在这张图像上生成了两个区域提议。每个区域提议用五个元素表示：其目标类别，以及其左上角和右下角顶点的 $(x, y)$ 坐标。

```{.python .input #rcnn-fast-r-cnn-2}
#@tab mxnet
rois = np.array([[0, 0, 0, 20, 20], [0, 0, 10, 30, 30]])
```

```{.python .input #rcnn-fast-r-cnn-2}
#@tab pytorch
rois = torch.Tensor([[0, 0, 0, 20, 20], [0, 0, 10, 30, 30]])
```

```{.python .input #rcnn-fast-r-cnn-2}
#@tab jax
rois = jnp.array([[0, 0, 0, 20, 20], [0, 0, 10, 30, 30]])
```

```{.python .input #rcnn-fast-r-cnn-2}
#@tab tensorflow
rois = np.array([[0, 0, 0, 20, 20], [0, 0, 10, 30, 30]], dtype=np.float32)
```

由于 `X` 的高度和宽度是输入图像高度和宽度的 $1/10$，这两个区域提议的坐标根据指定的 `spatial_scale` 参数乘以 0.1。然后，这两个感兴趣区域分别在 `X` 上被标记为 `X[:, :, 0:3, 0:3]` 和 `X[:, :, 1:4, 0:4]`。最后，在 $2\times 2$ 的感兴趣区域池化中，每个感兴趣区域被划分为子窗口网格，以进一步提取形状为 $2\times 2$ 的相同特征。

:begin_tab:`tensorflow`
TensorFlow 以 NHWC 布局存储 `X`，因此这些区域是 `X[:, 0:3, 0:3, :]` 和 `X[:, 1:4, 0:4, :]`。
:end_tab:

```{.python .input #rcnn-fast-r-cnn-3}
#@tab mxnet
npx.roi_pooling(X, rois, pooled_size=(2, 2), spatial_scale=0.1)
```

```{.python .input #rcnn-fast-r-cnn-3}
#@tab pytorch
torchvision.ops.roi_pool(X, rois, output_size=(2, 2), spatial_scale=0.1)
```

```{.python .input #rcnn-fast-r-cnn-3}
#@tab jax
# JAX does not have a built-in ROI pooling operator, so we implement it
def roi_pool(X, rois, pooled_size, spatial_scale):
    c, height, width = X.shape[1:]
    ph, pw = pooled_size
    outputs = []
    for roi in np.asarray(rois):
        batch_idx = int(roi[0])
        # Round the scaled corners; both corners belong to the region
        x1, y1, x2, y2 = [int(math.floor(v * spatial_scale + 0.5))
                          for v in roi[1:]]
        bin_h = max(y2 - y1 + 1, 1) / ph
        bin_w = max(x2 - x1 + 1, 1) / pw
        pooled = jnp.zeros((c, ph, pw))
        for pi in range(ph):
            # A subwindow starts at the floor and ends at the ceiling
            hs = min(max(y1 + math.floor(pi * bin_h), 0), height)
            he = min(max(y1 + math.ceil((pi + 1) * bin_h), 0), height)
            for pj in range(pw):
                ws = min(max(x1 + math.floor(pj * bin_w), 0), width)
                we = min(max(x1 + math.ceil((pj + 1) * bin_w), 0), width)
                if hs < he and ws < we:  # empty subwindows output 0
                    sub = X[batch_idx, :, hs:he, ws:we]
                    pooled = pooled.at[:, pi, pj].set(sub.max(axis=(1, 2)))
        outputs.append(pooled)
    return jnp.stack(outputs, axis=0)

roi_pool(X, rois, pooled_size=(2, 2), spatial_scale=0.1)
```

```{.python .input #rcnn-fast-r-cnn-3}
#@tab tensorflow
# TensorFlow does not ship a built-in RoI pooling op in the public API,
# so we implement max-RoI pooling manually.  X is NHWC here.
def roi_pool(X, rois, pooled_size, spatial_scale):
    """RoI max-pooling for NHWC tensors."""
    height, width, c = X.shape[1:]
    ph, pw = pooled_size
    outputs = []
    for roi in np.asarray(rois):
        batch_idx = int(roi[0])
        # Round the scaled corners; both corners belong to the region
        x1, y1, x2, y2 = [int(math.floor(v * spatial_scale + 0.5))
                          for v in roi[1:]]
        bin_h = max(y2 - y1 + 1, 1) / ph
        bin_w = max(x2 - x1 + 1, 1) / pw
        rows = []
        for pi in range(ph):
            # A subwindow starts at the floor and ends at the ceiling
            hs = min(max(y1 + math.floor(pi * bin_h), 0), height)
            he = min(max(y1 + math.ceil((pi + 1) * bin_h), 0), height)
            row = []
            for pj in range(pw):
                ws = min(max(x1 + math.floor(pj * bin_w), 0), width)
                we = min(max(x1 + math.ceil((pj + 1) * bin_w), 0), width)
                if hs < he and ws < we:
                    sub = X[batch_idx, hs:he, ws:we, :]
                    row.append(tf.reduce_max(sub, axis=[0, 1]))
                else:  # empty subwindows output 0
                    row.append(tf.zeros((c,), X.dtype))
            rows.append(tf.stack(row, axis=0))  # (pw, C)
        outputs.append(tf.stack(rows, axis=0))  # (ph, pw, C)
    # (num_rois, ph, pw, C)
    return tf.stack(outputs, axis=0)

roi_pool(X, rois, pooled_size=(2, 2), spatial_scale=0.1)
```

## Faster R-CNN（更快 R-CNN）

要在目标检测中达到更高的精度，Fast R-CNN 模型通常必须在选择性搜索中生成大量区域提议。为了在不损失精度的情况下减少区域提议的数量，*Faster R-CNN* 提出用*区域提议网络*（region proposal network）取代选择性搜索 :cite:`Ren.He.Girshick.ea.2015`。



![Faster R-CNN 模型。](../img/faster-rcnn.svg)
:label:`fig_faster_r-cnn`


:numref:`fig_faster_r-cnn` 展示了 Faster R-CNN 模型。与 Fast R-CNN 相比，Faster R-CNN 只将区域提议方法从选择性搜索改为区域提议网络，模型的其余部分保持不变。区域提议网络的工作步骤如下：

1. 使用一个填充为 1 的 $3\times 3$ 卷积层，将 CNN 的输出变换为通道数为 $c$ 的新输出。这样，沿 CNN 提取的特征图的空间维度，每个单元都得到一个长度为 $c$ 的新特征向量。
1. 以特征图的每个像素为中心，生成多个不同尺度和长宽比的锚框并进行标注。
1. 使用每个锚框中心处长度为 $c$ 的特征向量，预测该锚框的二元类别（背景或目标）和边界框。
1. 取那些预测类别为目标的预测边界框，用非极大值抑制（non-maximum suppression）去除重叠的结果。剩下的目标预测边界框就是感兴趣区域池化层所需的区域提议。



值得注意的是，区域提议网络作为 Faster R-CNN 模型的一部分，与模型的其他部分联合训练。换言之，Faster R-CNN 的目标函数不仅包括目标检测中的类别和边界框预测，还包括区域提议网络中锚框的二元类别和边界框预测。通过端到端训练，区域提议网络学会了如何生成高质量的区域提议，从而在区域提议数量减少（从数据中学习得到）的情况下，仍能在目标检测中保持较高的精度。





## Mask R-CNN（掩码 R-CNN）

在训练数据集中，如果图像上还标注了目标的像素级位置，*Mask R-CNN* 就能有效地利用这些细粒度标注来进一步提高目标检测的精度 :cite:`He.Gkioxari.Dollar.ea.2017`。


![Mask R-CNN 模型。](../img/mask-rcnn.svg)
:label:`fig_mask_r-cnn`

如 :numref:`fig_mask_r-cnn` 所示，Mask R-CNN 是基于 Faster R-CNN 修改而来的。具体来说，Mask R-CNN 将感兴趣区域池化层替换为*感兴趣区域对齐*（region of interest (RoI) alignment）层。该感兴趣区域对齐层使用双线性插值（bilinear interpolation）来保留特征图上的空间信息，因而更适合像素级预测。该层的输出包含所有感兴趣区域的相同形状的特征图。它们不仅被用来预测每个感兴趣区域的类别和边界框，还通过一个额外的全卷积网络（fully convolutional network）来预测目标的像素级位置。关于如何使用全卷积网络预测图像的像素级语义，将在本章后续小节中详细介绍。





## 小结


* R-CNN 从输入图像中提取许多区域提议，使用 CNN 对每个区域提议执行前向传播以提取其特征，然后用这些特征预测该区域提议的类别和边界框。
* Fast R-CNN 相对于 R-CNN 的主要改进之一是，CNN 前向传播只在整张图像上执行一次。它还引入了感兴趣区域池化层，使得形状各异的感兴趣区域都能进一步提取出相同形状的特征。
* Faster R-CNN 用联合训练的区域提议网络取代了 Fast R-CNN 中使用的选择性搜索，使得前者在区域提议数量减少的情况下仍能保持较高的目标检测精度。
* 在 Faster R-CNN 的基础上，Mask R-CNN 额外引入了全卷积网络，以利用像素级标注进一步提高目标检测的精度。


## 练习

1. 请手动对正文提到的两个区域 `X[:, :, 0:3, 0:3]` 和 `X[:, :, 1:4, 0:4]` 推演一遍感兴趣区域池化。
    1. 根据"子窗口高度和宽度向上取整"的规则，列出每个区域四个子窗口中的元素，并写出两个 $2\times 2$ 的输出。将结果与本节代码的输出进行比较。
    1. 设 $L$ 为八个池化值之和。列出 `X` 中偏导数 $\partial L/\partial x_{ij}$ 非零的元素及其导数值。解释为什么某个元素会得到值为 2 的导数，并用自动微分验证你的答案。
1. 估算 R-CNN 系列方法在一张 $600\times 1000$ 图像、2000 个区域提议下的计算代价。假设骨干 CNN 对每个输入像素的代价约为 300 次乘加，且与图像大小无关（大致是 VGG-16 的代价）；R-CNN 在对每个提议运行骨干网络之前先将其调整为 $224\times 224$；Fast R-CNN 将每个区域池化为 $512\times 7\times 7$ 的特征，然后应用两个各有 4096 个输出的全连接层，与 :numref:`sec_vgg` 中的 VGG 网络一样。
    1. 计算 R-CNN 与 Fast R-CNN 的骨干代价之比。
    1. 分别统计一个区域和全部 2000 个区域下两个全连接层的乘加次数，并将总数与 Fast R-CNN 的骨干代价进行比较。
    1. Faster R-CNN 的区域提议网络大约保留 300 个提议。在同样的假设下计算其总代价，并说明提议数量的减少主要降低了哪一部分的计算。
1. 我们能把目标检测当作一个单一的回归问题来处理吗（例如直接预测边界框和类别概率）？可以参考 YOLO 模型的设计 :cite:`Redmon.Divvala.Girshick.ea.2016`。
1. 将单发多框检测与本节介绍的方法进行比较，它们的主要区别是什么？可以参考 :citet:`Zhao.Zheng.Xu.ea.2019` 的图 2。
1. Mask R-CNN 的感兴趣区域对齐层不对坐标进行取整。请实现函数 `roi_align(X, rois, pooled_size, spatial_scale)`：将每个区域缩放到特征图上的实数坐标，将其划分为等大的子窗口网格，输出 `X` 在每个子窗口中心处的双线性插值，其中 `X[0, 0, i, j]` 被视为点 $(x, y) = (j, i)$ 处的值。
    1. 将其应用于本节的 `X` 和 `rois`，并报告两个 $2\times 2$ 的输出。`X` 的元素满足 $x_{ij} = 4i + j$；验证每个输出都等于其子窗口中心 $(x, y)$ 处的 $4y + x$，并解释为什么双线性插值恰好给出这个值。
    1. 将第一个区域提议在输入图像中分别向右平移 2、4、6、8 像素，即 `X` 的 0.2 到 0.8 个格子。列出感兴趣区域池化和你的 `roi_align` 在每次平移下的输出。说明哪一个随平移连续变化，并解释这为什么对预测像素级掩码很重要。

:begin_tab:`tensorflow`
在 TensorFlow 中，`X` 是 NHWC 布局：将区域 `X[:, :, 0:3, 0:3]` 和 `X[:, :, 1:4, 0:4]` 读作 `X[:, 0:3, 0:3, :]` 和 `X[:, 1:4, 0:4, :]`，将 `X[0, 0, i, j]` 读作 `X[0, i, j, 0]`。
:end_tab:

:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/374)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/1409)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/1409)
:end_tab:

:begin_tab:`tensorflow`
[Discussions](https://d2l.discourse.group/t/1409)
:end_tab:

<!-- slides -->

::: {.slide title="R-CNN 家族"}
SSD 在一次前向传播中完成所有工作。**R-CNN 家族**
则采取不同的思路：先提出感兴趣区域，再对每个区域
进行分类和精修。单张图像的速度较慢，但历史上
精度更高、也更容易扩展（掩码、关键点）。

其发展脉络为：

- **R-CNN**（2014）——选择性搜索 + 逐区域 CNN。
- **Fast R-CNN**（2015）——一次 CNN 前向传播，逐区域
  RoI 池化。约 100× 加速。
- **Faster R-CNN**（2016）——区域提议也用学得的网络。
- **Mask R-CNN**（2017）——增加逐 RoI 的分割头。
:::

::: {.slide title="R-CNN"}
对于约 2k 个选择性搜索提议中的每一个，先缩放到
固定尺寸，再运行 CNN，用 SVM 分类，并用回归精修
边界框。概念上清晰，计算上糟糕——每张图像
2k 次前向传播：

![R-CNN：逐提议的前向传播。](../img/r-cnn.svg){width=72%}
:::

::: {.slide title="Fast R-CNN"}
在整张图像上只做一次前向传播。提议仍来自同样的
选择性搜索，但它们通过 **RoI 池化** 索引到*共享的*
特征图上——RoI 池化将大小可变的矩形裁剪并缩放为
固定尺寸的特征：

![Fast R-CNN：共享骨干 + 逐提议 RoI 池化。](../img/fast-rcnn.svg){width=72%}
:::

::: {.slide title="RoI 池化" only="pytorch,mxnet"}
特征空间中大小可变的矩形 → 固定网格（如
$2 \times 2$）。每个输出单元是该矩形子区域内
各元素的最大值。可微、快速、可批量化：

![$2 \times 2$ RoI 池化：将提议的每个子区域最大池化为固定尺寸的输出。](../img/roi.svg){width=58%}

@rcnn-fast-r-cnn-1
:::

::: {.slide title="RoI 池化" only="jax"}
特征空间中大小可变的矩形 → 固定网格（如
$2 \times 2$）。每个输出单元是该矩形子区域内
各元素的最大值。可微、快速、可批量化：

![$2 \times 2$ RoI 池化：将提议的每个子区域最大池化为固定尺寸的输出。](../img/roi.svg){width=58%}

@rcnn-fast-r-cnn-4
:::

::: {.slide title="RoI 池化" only="tensorflow" layout="code"}
特征空间中大小可变的矩形 → 固定网格（如
$2 \times 2$）。每个输出单元是该矩形子区域内
各元素的最大值。可微、快速、可批量化：

![$2 \times 2$ RoI 池化：将提议的每个子区域最大池化为固定尺寸的输出。](../img/roi.svg){width=58%}

@rcnn-fast-r-cnn-1
@rcnn-fast-r-cnn-4
:::

::: {.slide title="RoI 坐标"}
每个 RoI 行在输入图像坐标系下存储
`(batch_id, x1, y1, x2, y2)`。`spatial_scale` 在池化
之前将这些坐标映射到共享特征图上：

@rcnn-fast-r-cnn-2
:::

::: {.slide title="RoI 池化输出" except="jax,tensorflow"}
无论提议有多大，结果的形状都是固定的
`(num_rois, channels, pooled_h, pooled_w)`。正是这个
固定尺寸的张量让 Fast R-CNN 能把所有区域头批量化：

@rcnn-fast-r-cnn-3
:::

::: {.slide title="从零实现 RoI 池化" only="jax"}
这里没有内置的 RoI 池化算子，所以我们自己写一个：把
每个 RoI 映射到特征图上，再把它切分为若干子窗口：

@-rcnn-fast-r-cnn-3[1-13]
:::

::: {.slide title="从零实现 RoI 池化（续）" only="jax"}
每个子窗口对其子窗口区域取最大值；空子窗口输出 0：

@-rcnn-fast-r-cnn-3[14-25]
:::

::: {.slide title="从零实现 RoI 池化" only="tensorflow"}
这里没有内置的 RoI 池化算子，所以我们自己写一个：把
每个 RoI 映射到特征图上，再把它切分为若干子窗口：

@-rcnn-fast-r-cnn-3[1-15]
:::

::: {.slide title="从零实现 RoI 池化（续）" only="tensorflow"}
每个子窗口对其子窗口区域取最大值；空子窗口输出 0：

@-rcnn-fast-r-cnn-3[16-32]
:::

::: {.slide title="RoI 池化输出" only="jax"}
无论提议有多大，结果的形状都是固定的
`(num_rois, channels, pooled_h, pooled_w)`。正是这个
固定尺寸的张量让 Fast R-CNN 能把所有区域头批量化：

@rcnn-fast-r-cnn-3[27]
:::

::: {.slide title="RoI 池化输出" only="tensorflow" layout="code"}
无论提议有多大，结果的形状都是固定的
`(num_rois, channels, pooled_h, pooled_w)`。正是这个
固定尺寸的张量让 Fast R-CNN 能把所有区域头批量化：

@rcnn-fast-r-cnn-3[34]
:::

::: {.slide title="Faster R-CNN"}
用可学习的**区域提议网络**（Region Proposal
Network）取代选择性搜索。RPN 是一个共享同一
骨干网络的小型 CNN 头——它提出锚框，由第二阶段
的头进行分类和精修。端到端可训练：

![Faster R-CNN：RPN 取代选择性搜索；一个网络完成两个阶段。](../img/faster-rcnn.svg){width=72%}
:::

::: {.slide title="Mask R-CNN"}
增加第三个逐 RoI 的头——一个生成二元掩码的小型
FCN。从 RoI 池化切换到 **RoI 对齐**（不做取整）
对获得足够清晰、可用于实例分割的掩码至关重要：

![Mask R-CNN：Faster R-CNN + 逐 RoI 掩码 FCN。](../img/mask-rcnn.svg){width=72%}
:::

::: {.slide title="小结"}
- 两阶段检测器：先提出区域，再对每个区域进行
  分类和精修。
- Fast R-CNN 的贡献：共享骨干 + RoI 池化，
  比 R-CNN 快约 $\sim$100×。
- Faster R-CNN 的贡献：区域提议也可学习——
  端到端可训练。
- Mask R-CNN 的贡献：逐 RoI 掩码头 + RoI 对齐——
  实例分割只是一个小扩展。
- 单阶段（SSD）在速度上占优；两阶段通常在
  精度上占优。两者都是主流的生产模式。
:::
