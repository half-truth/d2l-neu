# 锚框
:label:`sec_anchor`


目标检测算法通常在输入图像中采样大量区域，然后判断这些区域是否
包含感兴趣的目标，并调整区域边界，从而更准确地预测目标的
*真实边界框*（ground-truth bounding box）。
不同的模型可能采用不同的区域采样方案。
这里我们介绍其中一种方法：
它以每个像素为中心，生成多个具有不同尺度和宽高比的边界框。
这些边界框被称为*锚框*（anchor box）。
我们将在 :numref:`sec_ssd` 中
基于锚框设计一个目标检测模型。

首先，让我们修改一下打印精度，
只是为了让输出更简洁。

```{.python .input #anchor-anchor-boxes}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #anchor-anchor-boxes}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #anchor-anchor-boxes}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #anchor-anchor-boxes}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #anchor-anchor-boxes-2}
#@tab mxnet
from mxnet import image
```

```{.python .input #anchor-anchor-boxes-1}
#@tab mxnet, jax, tensorflow
np.set_printoptions(2)  # Simplify printing accuracy
```

```{.python .input #anchor-anchor-boxes-1}
#@tab pytorch
torch.set_printoptions(2)  # Simplify printing accuracy
```

## 生成多个锚框

假设输入图像的高度为 $h$、宽度为 $w$。
我们以图像的每个像素为中心，生成形状不同的锚框。
设*尺度*（scale）为 $s\in (0, 1]$，
*宽高比*（aspect ratio，即宽与高之比）为 $r > 0$。
那么锚框的宽度和高度分别为 $ws\sqrt{r}$ 和 $hs/\sqrt{r}$。
注意，当中心位置给定时，一个已知宽和高的锚框就确定了。

为了生成多个形状不同的锚框，
让我们设置一系列尺度
$s_1,\ldots, s_n$ 和
一系列宽高比 $r_1,\ldots, r_m$。
如果使用这些尺度和宽高比的所有组合，并以每个像素为中心，
那么输入图像将总共有 $whnm$ 个锚框。尽管这些锚框可能覆盖所有的
真实边界框，但计算复杂度很容易过高。
在实践中，
我们可以只考虑包含 $s_1$ 或 $r_1$ 的那些组合：

$$(s_1, r_1), (s_1, r_2), \ldots, (s_1, r_m), (s_2, r_1), (s_3, r_1), \ldots, (s_n, r_1).$$

也就是说，以同一像素为中心的锚框数量是 $n+m-1$。对于整个输入图像，我们将总共生成 $wh(n+m-1)$ 个锚框。

上述生成锚框的方法在下面的 `multibox_prior` 函数中实现。我们指定输入图像、尺度列表和宽高比列表，然后该函数将返回所有的锚框。

```{.python .input #anchor-generating-multiple-anchor-boxes-1}
#@tab mxnet
#@save
def multibox_prior(data, sizes, ratios):
    """Generate anchor boxes with different shapes centered on each pixel."""
    in_height, in_width = data.shape[-2:]
    device, num_sizes, num_ratios = data.device, len(sizes), len(ratios)
    boxes_per_pixel = (num_sizes + num_ratios - 1)
    size_tensor = d2l.tensor(sizes, device=device)
    ratio_tensor = d2l.tensor(ratios, device=device)
    # Offsets are required to move the anchor to the center of a pixel. Since
    # a pixel has height=1 and width=1, we choose to offset our centers by 0.5
    offset_h, offset_w = 0.5, 0.5
    steps_h = 1.0 / in_height  # Scaled steps in y-axis
    steps_w = 1.0 / in_width  # Scaled steps in x-axis

    # Generate all center points for the anchor boxes
    center_h = (d2l.arange(in_height, device=device) + offset_h) * steps_h
    center_w = (d2l.arange(in_width, device=device) + offset_w) * steps_w
    shift_x, shift_y = d2l.meshgrid(center_w, center_h)
    shift_x, shift_y = shift_x.reshape(-1), shift_y.reshape(-1)

    # Generate `boxes_per_pixel` number of heights and widths that are later
    # used to create anchor box corner coordinates (xmin, xmax, ymin, ymax)
    w = mnp.concatenate((size_tensor * mnp.sqrt(ratio_tensor[0]),
                         sizes[0] * mnp.sqrt(ratio_tensor[1:]))) \
                         * in_height / in_width  # Handle rectangular inputs
    h = mnp.concatenate((size_tensor / mnp.sqrt(ratio_tensor[0]),
                         sizes[0] / mnp.sqrt(ratio_tensor[1:])))
    # Divide by 2 to get half height and half width
    anchor_manipulations = mnp.tile(mnp.stack((-w, -h, w, h)).T,
                                    (in_height * in_width, 1)) / 2

    # Each center point will have `boxes_per_pixel` number of anchor boxes, so
    # generate a grid of all anchor box centers with `boxes_per_pixel` repeats
    out_grid = d2l.stack([shift_x, shift_y, shift_x, shift_y],
                         axis=1).repeat(boxes_per_pixel, axis=0)
    output = out_grid + anchor_manipulations
    return mnp.expand_dims(output, axis=0)
```

```{.python .input #anchor-generating-multiple-anchor-boxes-1}
#@tab pytorch
#@save
def multibox_prior(data, sizes, ratios):
    """Generate anchor boxes with different shapes centered on each pixel."""
    in_height, in_width = data.shape[-2:]
    device, num_sizes, num_ratios = data.device, len(sizes), len(ratios)
    boxes_per_pixel = (num_sizes + num_ratios - 1)
    size_tensor = d2l.tensor(sizes, device=device)
    ratio_tensor = d2l.tensor(ratios, device=device)
    # Offsets are required to move the anchor to the center of a pixel. Since
    # a pixel has height=1 and width=1, we choose to offset our centers by 0.5
    offset_h, offset_w = 0.5, 0.5
    steps_h = 1.0 / in_height  # Scaled steps in y axis
    steps_w = 1.0 / in_width  # Scaled steps in x axis

    # Generate all center points for the anchor boxes
    center_h = (torch.arange(in_height, device=device) + offset_h) * steps_h
    center_w = (torch.arange(in_width, device=device) + offset_w) * steps_w
    shift_y, shift_x = torch.meshgrid(center_h, center_w, indexing='ij')
    shift_y, shift_x = shift_y.reshape(-1), shift_x.reshape(-1)

    # Generate `boxes_per_pixel` number of heights and widths that are later
    # used to create anchor box corner coordinates (xmin, xmax, ymin, ymax)
    w = torch.cat((size_tensor * torch.sqrt(ratio_tensor[0]),
                   sizes[0] * torch.sqrt(ratio_tensor[1:])))\
                   * in_height / in_width  # Handle rectangular inputs
    h = torch.cat((size_tensor / torch.sqrt(ratio_tensor[0]),
                   sizes[0] / torch.sqrt(ratio_tensor[1:])))
    # Divide by 2 to get half height and half width
    anchor_manipulations = torch.stack((-w, -h, w, h)).T.repeat(
                                        in_height * in_width, 1) / 2

    # Each center point will have `boxes_per_pixel` number of anchor boxes, so
    # generate a grid of all anchor box centers with `boxes_per_pixel` repeats
    out_grid = torch.stack([shift_x, shift_y, shift_x, shift_y],
                dim=1).repeat_interleave(boxes_per_pixel, dim=0)
    output = out_grid + anchor_manipulations
    return output.unsqueeze(0)
```

```{.python .input #anchor-generating-multiple-anchor-boxes-1}
#@tab jax
#@save
def multibox_prior(data, sizes, ratios):
    """Generate anchor boxes with different shapes centered on each pixel."""
    in_height, in_width = data.shape[-2:]
    num_sizes, num_ratios = len(sizes), len(ratios)
    boxes_per_pixel = (num_sizes + num_ratios - 1)
    size_tensor = jnp.array(sizes)
    ratio_tensor = jnp.array(ratios)
    # Offsets are required to move the anchor to the center of a pixel. Since
    # a pixel has height=1 and width=1, we choose to offset our centers by 0.5
    offset_h, offset_w = 0.5, 0.5
    steps_h = 1.0 / in_height  # Scaled steps in y axis
    steps_w = 1.0 / in_width  # Scaled steps in x axis

    # Generate all center points for the anchor boxes
    center_h = (jnp.arange(in_height) + offset_h) * steps_h
    center_w = (jnp.arange(in_width) + offset_w) * steps_w
    shift_y, shift_x = jnp.meshgrid(center_h, center_w, indexing='ij')
    shift_y, shift_x = shift_y.reshape(-1), shift_x.reshape(-1)

    # Generate `boxes_per_pixel` number of heights and widths that are later
    # used to create anchor box corner coordinates (xmin, xmax, ymin, ymax)
    w = jnp.concatenate((size_tensor * jnp.sqrt(ratio_tensor[0]),
                         sizes[0] * jnp.sqrt(ratio_tensor[1:])))\
                         * in_height / in_width  # Handle rectangular inputs
    h = jnp.concatenate((size_tensor / jnp.sqrt(ratio_tensor[0]),
                         sizes[0] / jnp.sqrt(ratio_tensor[1:])))
    # Divide by 2 to get half height and half width
    anchor_manipulations = jnp.tile(jnp.stack((-w, -h, w, h)).T,
                                    (in_height * in_width, 1)) / 2

    # Each center point will have `boxes_per_pixel` number of anchor boxes, so
    # generate a grid of all anchor box centers with `boxes_per_pixel` repeats
    out_grid = jnp.repeat(jnp.stack([shift_x, shift_y, shift_x, shift_y],
                          axis=1), boxes_per_pixel, axis=0)
    output = out_grid + anchor_manipulations
    return jnp.expand_dims(output, axis=0)
```

```{.python .input #anchor-generating-multiple-anchor-boxes-1}
#@tab tensorflow
#@save
def multibox_prior(data, sizes, ratios):
    """Generate anchor boxes with different shapes centered on each pixel."""
    in_height, in_width = data.shape[-2:]
    num_sizes, num_ratios = len(sizes), len(ratios)
    boxes_per_pixel = (num_sizes + num_ratios - 1)
    size_tensor = np.array(sizes, dtype=np.float32)
    ratio_tensor = np.array(ratios, dtype=np.float32)
    # Offsets are required to move the anchor to the center of a pixel. Since
    # a pixel has height=1 and width=1, we choose to offset our centers by 0.5
    offset_h, offset_w = 0.5, 0.5
    steps_h = 1.0 / in_height  # Scaled steps in y axis
    steps_w = 1.0 / in_width  # Scaled steps in x axis

    # Generate all center points for the anchor boxes
    center_h = (np.arange(in_height) + offset_h) * steps_h
    center_w = (np.arange(in_width) + offset_w) * steps_w
    shift_y, shift_x = np.meshgrid(center_h, center_w, indexing='ij')
    shift_y, shift_x = shift_y.reshape(-1), shift_x.reshape(-1)

    # Generate `boxes_per_pixel` number of heights and widths that are later
    # used to create anchor box corner coordinates (xmin, xmax, ymin, ymax)
    w = np.concatenate((size_tensor * np.sqrt(ratio_tensor[0]),
                        sizes[0] * np.sqrt(ratio_tensor[1:])))\
                        * in_height / in_width  # Handle rectangular inputs
    h = np.concatenate((size_tensor / np.sqrt(ratio_tensor[0]),
                        sizes[0] / np.sqrt(ratio_tensor[1:])))
    # Divide by 2 to get half height and half width
    anchor_manipulations = np.tile(np.stack((-w, -h, w, h)).T,
                                   (in_height * in_width, 1)) / 2

    # Each center point will have `boxes_per_pixel` number of anchor boxes, so
    # generate a grid of all anchor box centers with `boxes_per_pixel` repeats
    out_grid = np.repeat(np.stack([shift_x, shift_y, shift_x, shift_y],
                         axis=1), boxes_per_pixel, axis=0)
    output = tf.constant(out_grid + anchor_manipulations, dtype=tf.float32)
    return tf.expand_dims(output, axis=0)
```

我们可以看到，返回的锚框变量 `Y` 的形状是
（批量大小，锚框数量，4）。

```{.python .input #anchor-generating-multiple-anchor-boxes-2}
#@tab mxnet
img = image.imread('../img/catdog.jpg').asnumpy()
h, w = img.shape[:2]

print(h, w)
X = mnp.random.uniform(size=(1, 3, h, w))  # Construct input data
Y = multibox_prior(X, sizes=[0.75, 0.5, 0.25], ratios=[1, 2, 0.5])
Y.shape
```

```{.python .input #anchor-generating-multiple-anchor-boxes-2}
#@tab pytorch
img = d2l.plt.imread('../img/catdog.jpg')
h, w = img.shape[:2]

print(h, w)
X = torch.rand(size=(1, 3, h, w))  # Construct input data
Y = multibox_prior(X, sizes=[0.75, 0.5, 0.25], ratios=[1, 2, 0.5])
Y.shape
```

```{.python .input #anchor-generating-multiple-anchor-boxes-2}
#@tab jax
img = d2l.plt.imread('../img/catdog.jpg')
h, w = img.shape[:2]

print(h, w)
X = jax.random.uniform(jax.random.PRNGKey(0), shape=(1, 3, h, w))
Y = multibox_prior(X, sizes=[0.75, 0.5, 0.25], ratios=[1, 2, 0.5])
Y.shape
```

```{.python .input #anchor-generating-multiple-anchor-boxes-2}
#@tab tensorflow
img = d2l.plt.imread('../img/catdog.jpg')
h, w = img.shape[:2]

print(h, w)
X = tf.random.uniform(shape=(1, 3, h, w))
Y = multibox_prior(X, sizes=[0.75, 0.5, 0.25], ratios=[1, 2, 0.5])
Y.shape
```

将锚框变量 `Y` 的形状更改为（图像高度，图像宽度，以同一像素为中心的锚框数量，4）之后，
我们就可以获取以指定像素位置为中心的所有锚框。
接下来，
我们访问以 (250, 250) 为中心的第一个锚框。它有四个元素：锚框左上角和右下角的 $(x, y)$ 轴坐标。
两个轴的坐标值
分别除以了图像的宽度和高度。

```{.python .input #anchor-generating-multiple-anchor-boxes-3}
#@tab pytorch, mxnet, jax
boxes = Y.reshape(h, w, 5, 4)
boxes[250, 250, 0, :]
```

```{.python .input #anchor-generating-multiple-anchor-boxes-3}
#@tab tensorflow
boxes = tf.reshape(Y, (h, w, 5, 4))
boxes[250, 250, 0, :]
```

为了显示图像中以某个像素为中心的所有锚框，
我们定义下面的 `show_bboxes` 函数，在图像上绘制多个边界框。

```{.python .input #anchor-generating-multiple-anchor-boxes-4}
#@save
def show_bboxes(axes, bboxes, labels=None, colors=None):
    """Show bounding boxes."""

    def make_list(obj, default_values=None):
        if obj is None:
            obj = default_values
        elif not isinstance(obj, (list, tuple)):
            obj = [obj]
        return obj

    labels = make_list(labels)
    colors = make_list(colors, ['b', 'g', 'r', 'm', 'c'])
    for i, bbox in enumerate(bboxes):
        color = colors[i % len(colors)]
        rect = d2l.bbox_to_rect(d2l.numpy(bbox), color)
        axes.add_patch(rect)
        if labels and len(labels) > i:
            text_color = 'k' if color == 'w' else 'w'
            axes.text(rect.xy[0], rect.xy[1], labels[i],
                      va='center', ha='center', fontsize=9, color=text_color,
                      bbox=dict(facecolor=color, lw=0))
```

正如我们刚才看到的，变量 `boxes` 中 $x$ 轴和 $y$ 轴的坐标值已分别除以图像的宽度和高度。
绘制锚框时，
我们需要恢复它们的原始坐标值；
因此，我们在下面定义了变量 `bbox_scale`。
现在，我们可以绘制图像中以 (250, 250) 为中心的所有锚框了。
正如你所看到的，尺度为 0.75、宽高比为 1 的蓝色锚框很好地
框住了图像中的狗。

```{.python .input #anchor-generating-multiple-anchor-boxes-5}
#@tab pytorch, mxnet, jax
d2l.set_figsize()
bbox_scale = d2l.tensor((w, h, w, h))
fig = d2l.plt.imshow(img)
show_bboxes(fig.axes, boxes[250, 250, :, :] * bbox_scale,
            ['s=0.75, r=1', 's=0.5, r=1', 's=0.25, r=1', 's=0.75, r=2',
             's=0.75, r=0.5'])
```

```{.python .input #anchor-generating-multiple-anchor-boxes-5}
#@tab tensorflow
d2l.set_figsize()
bbox_scale = tf.constant((w, h, w, h), dtype=tf.float32)
fig = d2l.plt.imshow(img)
show_bboxes(fig.axes, boxes[250, 250, :, :] * bbox_scale,
            ['s=0.75, r=1', 's=0.5, r=1', 's=0.25, r=1', 's=0.75, r=2',
             's=0.75, r=0.5'])
```

## 交并比（IoU）

我们刚才提到，某个锚框能"很好地"框住图像中的狗。
如果已知目标的真实边界框，这里的"很好"该如何量化呢？
直观地说，我们可以衡量锚框与
真实边界框之间的相似性。
我们知道，*Jaccard 指数*（Jaccard index）可以衡量两个集合的相似性。给定集合 $\mathcal{A}$ 和 $\mathcal{B}$，它们的 Jaccard 指数是它们交集的大小除以并集的大小：

$$J(\mathcal{A},\mathcal{B}) = \frac{\left|\mathcal{A} \cap \mathcal{B}\right|}{\left| \mathcal{A} \cup \mathcal{B}\right|}.$$


事实上，我们可以把任何边界框的像素区域看作一个像素集合。
这样，我们就可以通过两个边界框的像素集合的 Jaccard 指数来衡量它们的相似性。对于两个边界框，我们通常把它们的 Jaccard 指数称为*交并比*（intersection over union，*IoU*），即它们的交集面积与并集面积之比，如 :numref:`fig_iou` 所示。
IoU 的取值范围在 0 和 1 之间：
0 表示两个边界框完全不重叠，
而 1 表示两个边界框完全相同。

![IoU 是两个边界框的交集面积与并集面积之比。](../img/iou.svg)
:label:`fig_iou`

在本节的后续内容中，我们将使用 IoU 来衡量锚框与真实边界框之间，以及不同锚框之间的相似性。
给定锚框或边界框的两个列表，
下面的 `box_iou` 函数将计算这两个列表之间的两两 IoU。

```{.python .input #anchor-intersection-over-union-iou}
#@tab mxnet
#@save
def box_iou(boxes1, boxes2):
    """Compute pairwise IoU across two lists of anchor or bounding boxes."""
    box_area = lambda boxes: ((boxes[:, 2] - boxes[:, 0]) *
                              (boxes[:, 3] - boxes[:, 1]))
    # Shape of `boxes1`, `boxes2`, `areas1`, `areas2`: (no. of boxes1, 4),
    # (no. of boxes2, 4), (no. of boxes1,), (no. of boxes2,)
    areas1 = box_area(boxes1)
    areas2 = box_area(boxes2)
    # Shape of `inter_upperlefts`, `inter_lowerrights`, `inters`: (no. of
    # boxes1, no. of boxes2, 2)
    inter_upperlefts = mnp.maximum(boxes1[:, None, :2], boxes2[:, :2])
    inter_lowerrights = mnp.minimum(boxes1[:, None, 2:], boxes2[:, 2:])
    inters = (inter_lowerrights - inter_upperlefts).clip(min=0)
    # Shape of `inter_areas` and `union_areas`: (no. of boxes1, no. of boxes2)
    inter_areas = inters[:, :, 0] * inters[:, :, 1]
    union_areas = areas1[:, None] + areas2 - inter_areas
    return inter_areas / union_areas
```

```{.python .input #anchor-intersection-over-union-iou}
#@tab pytorch
#@save
def box_iou(boxes1, boxes2):
    """Compute pairwise IoU across two lists of anchor or bounding boxes."""
    box_area = lambda boxes: ((boxes[:, 2] - boxes[:, 0]) *
                              (boxes[:, 3] - boxes[:, 1]))
    # Shape of `boxes1`, `boxes2`, `areas1`, `areas2`: (no. of boxes1, 4),
    # (no. of boxes2, 4), (no. of boxes1,), (no. of boxes2,)
    areas1 = box_area(boxes1)
    areas2 = box_area(boxes2)
    # Shape of `inter_upperlefts`, `inter_lowerrights`, `inters`: (no. of
    # boxes1, no. of boxes2, 2)
    inter_upperlefts = torch.max(boxes1[:, None, :2], boxes2[:, :2])
    inter_lowerrights = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])
    inters = (inter_lowerrights - inter_upperlefts).clamp(min=0)
    # Shape of `inter_areas` and `union_areas`: (no. of boxes1, no. of boxes2)
    inter_areas = inters[:, :, 0] * inters[:, :, 1]
    union_areas = areas1[:, None] + areas2 - inter_areas
    return inter_areas / union_areas
```

```{.python .input #anchor-intersection-over-union-iou}
#@tab jax
#@save
def box_iou(boxes1, boxes2):
    """Compute pairwise IoU across two lists of anchor or bounding boxes."""
    box_area = lambda boxes: ((boxes[:, 2] - boxes[:, 0]) *
                              (boxes[:, 3] - boxes[:, 1]))
    # Shape of `boxes1`, `boxes2`, `areas1`, `areas2`: (no. of boxes1, 4),
    # (no. of boxes2, 4), (no. of boxes1,), (no. of boxes2,)
    areas1 = box_area(boxes1)
    areas2 = box_area(boxes2)
    # Shape of `inter_upperlefts`, `inter_lowerrights`, `inters`: (no. of
    # boxes1, no. of boxes2, 2)
    inter_upperlefts = jnp.maximum(boxes1[:, None, :2], boxes2[:, :2])
    inter_lowerrights = jnp.minimum(boxes1[:, None, 2:], boxes2[:, 2:])
    inters = jnp.clip(inter_lowerrights - inter_upperlefts, 0)
    # Shape of `inter_areas` and `union_areas`: (no. of boxes1, no. of boxes2)
    inter_areas = inters[:, :, 0] * inters[:, :, 1]
    union_areas = areas1[:, None] + areas2 - inter_areas
    return inter_areas / union_areas
```

```{.python .input #anchor-intersection-over-union-iou}
#@tab tensorflow
#@save
def box_iou(boxes1, boxes2):
    """Compute pairwise IoU across two lists of anchor or bounding boxes."""
    box_area = lambda boxes: ((boxes[:, 2] - boxes[:, 0]) *
                              (boxes[:, 3] - boxes[:, 1]))
    # Shape of `boxes1`, `boxes2`, `areas1`, `areas2`: (no. of boxes1, 4),
    # (no. of boxes2, 4), (no. of boxes1,), (no. of boxes2,)
    areas1 = box_area(boxes1)
    areas2 = box_area(boxes2)
    # Shape of `inter_upperlefts`, `inter_lowerrights`, `inters`: (no. of
    # boxes1, no. of boxes2, 2)
    inter_upperlefts = tf.maximum(boxes1[:, None, :2], boxes2[:, :2])
    inter_lowerrights = tf.minimum(boxes1[:, None, 2:], boxes2[:, 2:])
    inters = tf.clip_by_value(inter_lowerrights - inter_upperlefts, 0,
                              float('inf'))
    # Shape of `inter_areas` and `union_areas`: (no. of boxes1, no. of boxes2)
    inter_areas = inters[:, :, 0] * inters[:, :, 1]
    union_areas = areas1[:, None] + areas2 - inter_areas
    return inter_areas / union_areas
```

## 在训练数据中标注锚框
:label:`subsec_labeling-anchor-boxes`


在训练集中，
我们把每个锚框视为一个训练样本。
为了训练目标检测模型，
我们需要为每个锚框提供*类别*和*偏移量*（offset）标签，
前者是
与该锚框相关的目标的类别，
后者是真实边界框相对于锚框的偏移量。
在预测期间，
对于每张图像，
我们生成多个锚框，
预测所有锚框的类别和偏移量，
根据预测的偏移量调整它们的位置从而得到预测边界框，
最后只输出那些满足特定条件的
预测边界框。


我们知道，目标检测训练集
带有*真实边界框*的位置
及其所围目标的类别的标签。
为了标注任何生成的*锚框*，
我们参考其*被分配的*、距离该锚框最近的真实边界框的位置和类别标签。
下面，
我们描述一种将
最近的真实边界框分配给锚框的算法。

### 将真实边界框分配给锚框

给定一张图像，
假设锚框为 $A_1, A_2, \ldots, A_{n_a}$，真实边界框为 $B_1, B_2, \ldots, B_{n_b}$，其中 $n_a \geq n_b$。
让我们定义一个矩阵 $\mathbf{X} \in \mathbb{R}^{n_a \times n_b}$，其中第 $i^\textrm{th}$ 行、第 $j^\textrm{th}$ 列的元素 $x_{ij}$ 是锚框 $A_i$ 和真实边界框 $B_j$ 的 IoU。该算法由以下步骤组成：

1. 找出矩阵 $\mathbf{X}$ 中的最大元素，并将其行索引和列索引分别记为 $i_1$ 和 $j_1$。然后将真实边界框 $B_{j_1}$ 分配给锚框 $A_{i_1}$。这很直观，因为 $A_{i_1}$ 和 $B_{j_1}$ 是所有锚框和真实边界框配对中最接近的一对。第一次分配之后，丢弃矩阵 $\mathbf{X}$ 中第 ${i_1}^\textrm{th}$ 行和第 ${j_1}^\textrm{th}$ 列的所有元素。
1. 在矩阵 $\mathbf{X}$ 中剩余的元素里找出最大的元素，并将其行索引和列索引分别记为 $i_2$ 和 $j_2$。我们将真实边界框 $B_{j_2}$ 分配给锚框 $A_{i_2}$，并丢弃矩阵 $\mathbf{X}$ 中第 ${i_2}^\textrm{th}$ 行和第 ${j_2}^\textrm{th}$ 列的所有元素。
1. 此时，矩阵 $\mathbf{X}$ 中已有两行两列的元素被丢弃。我们继续此过程，直到矩阵 $\mathbf{X}$ 中 $n_b$ 列的所有元素都被丢弃为止。此时，我们已经为 $n_b$ 个锚框各分配了一个真实边界框。
1. 只需遍历剩下的 $n_a - n_b$ 个锚框。例如，对于任意锚框 $A_i$，在矩阵 $\mathbf{X}$ 的第 $i^\textrm{th}$ 行中找到与 $A_i$ 具有最大 IoU 的真实边界框 $B_j$，并且只有当该 IoU 大于预定义阈值时，才将 $B_j$ 分配给 $A_i$。

让我们用一个具体的例子来说明上述算法。
如 :numref:`fig_anchor_label`（左）所示，假设矩阵 $\mathbf{X}$ 中的最大值为 $x_{23}$，我们将真实边界框 $B_3$ 分配给锚框 $A_2$。
然后，我们丢弃矩阵中第 2 行和第 3 列的所有元素，在剩余的元素（阴影区域）中找到最大的 $x_{71}$，并将真实边界框 $B_1$ 分配给锚框 $A_7$。
接下来，如 :numref:`fig_anchor_label`（中）所示，丢弃矩阵中第 7 行和第 1 列的所有元素，在剩余的元素（阴影区域）中找到最大的 $x_{54}$，并将真实边界框 $B_4$ 分配给锚框 $A_5$。
最后，如 :numref:`fig_anchor_label`（右）所示，丢弃矩阵中第 5 行和第 4 列的所有元素，在剩余的元素（阴影区域）中找到最大的 $x_{92}$，并将真实边界框 $B_2$ 分配给锚框 $A_9$。
之后，我们只需遍历
剩余的锚框 $A_1, A_3, A_4, A_6, A_8$，并根据阈值决定是否为它们分配真实边界框。

![将真实边界框分配给锚框。](../img/anchor-label.svg)
:label:`fig_anchor_label`

该算法在下面的 `assign_anchor_to_bbox` 函数中实现。请注意，这个例程和下面的 `nms` 函数是为教学而以逐框的显式 Python 循环编写的，以便逐步对应算法本身；生产代码应当改用向量化/库例程，因为循环内的每个 `argmax` 都会在每次迭代时强制一次设备到主机的同步。

:begin_tab:`mxnet`
MXNet 在 `npx.box_nms` 中提供了这样的非极大值抑制例程。
:end_tab:

:begin_tab:`pytorch`
PyTorch 在 `torchvision.ops.batched_nms` 中提供了这样的非极大值抑制例程。
:end_tab:

:begin_tab:`jax`
JAX 没有内置的非极大值抑制例程。
:end_tab:

:begin_tab:`tensorflow`
TensorFlow 在 `tf.image.non_max_suppression` 中提供了这样的非极大值抑制例程。
:end_tab:

```{.python .input #anchor-assigning-ground-truth-bounding-boxes-to-anchor-boxes}
#@tab mxnet
#@save
def assign_anchor_to_bbox(ground_truth, anchors, device, iou_threshold=0.5):
    """Assign closest ground-truth bounding boxes to anchor boxes."""
    num_anchors, num_gt_boxes = anchors.shape[0], ground_truth.shape[0]
    # Element x_ij in the i-th row and j-th column is the IoU of the anchor
    # box i and the ground-truth bounding box j
    jaccard = box_iou(anchors, ground_truth)
    # Initialize the tensor to hold the assigned ground-truth bounding box for
    # each anchor
    anchors_bbox_map = mnp.full((num_anchors,), -1, dtype=mnp.int32, device=device)
    # Assign ground-truth bounding boxes according to the threshold
    max_ious, indices = mnp.max(jaccard, axis=1), mnp.argmax(jaccard, axis=1)
    anc_i = mnp.nonzero(max_ious >= iou_threshold)[0]
    box_j = indices[max_ious >= iou_threshold]
    anchors_bbox_map[anc_i] = box_j
    col_discard = mnp.full((num_anchors,), -1)
    row_discard = mnp.full((num_gt_boxes,), -1)
    for _ in range(num_gt_boxes):
        max_idx = int(mnp.argmax(jaccard).item())  # Find the largest IoU
        box_idx = max_idx % num_gt_boxes
        anc_idx = max_idx // num_gt_boxes
        anchors_bbox_map[anc_idx] = box_idx
        jaccard[:, box_idx] = col_discard
        jaccard[anc_idx, :] = row_discard
    return anchors_bbox_map
```

```{.python .input #anchor-assigning-ground-truth-bounding-boxes-to-anchor-boxes}
#@tab pytorch
#@save
def assign_anchor_to_bbox(ground_truth, anchors, device, iou_threshold=0.5):
    """Assign closest ground-truth bounding boxes to anchor boxes."""
    num_anchors, num_gt_boxes = anchors.shape[0], ground_truth.shape[0]
    # Element x_ij in the i-th row and j-th column is the IoU of the anchor
    # box i and the ground-truth bounding box j
    jaccard = box_iou(anchors, ground_truth)
    # Initialize the tensor to hold the assigned ground-truth bounding box for
    # each anchor
    anchors_bbox_map = torch.full((num_anchors,), -1, dtype=torch.long,
                                  device=device)
    # Assign ground-truth bounding boxes according to the threshold
    max_ious, indices = torch.max(jaccard, dim=1)
    anc_i = torch.nonzero(max_ious >= iou_threshold).reshape(-1)
    box_j = indices[max_ious >= iou_threshold]
    anchors_bbox_map[anc_i] = box_j
    col_discard = torch.full((num_anchors,), -1)
    row_discard = torch.full((num_gt_boxes,), -1)
    for _ in range(num_gt_boxes):
        max_idx = torch.argmax(jaccard)  # Find the largest IoU
        box_idx = (max_idx % num_gt_boxes).long()
        anc_idx = torch.div(max_idx, num_gt_boxes, rounding_mode='floor')
        anchors_bbox_map[anc_idx] = box_idx
        jaccard[:, box_idx] = col_discard
        jaccard[anc_idx, :] = row_discard
    return anchors_bbox_map
```

```{.python .input #anchor-assigning-ground-truth-bounding-boxes-to-anchor-boxes}
#@tab jax
#@save
def assign_anchor_to_bbox(ground_truth, anchors, device, iou_threshold=0.5):
    """Assign closest ground-truth bounding boxes to anchor boxes."""
    num_anchors, num_gt_boxes = anchors.shape[0], ground_truth.shape[0]
    jaccard = box_iou(anchors, ground_truth)
    anchors_bbox_map = jnp.full((num_anchors,), -1, dtype=jnp.int32)
    max_ious = jnp.max(jaccard, axis=1)
    indices = jnp.argmax(jaccard, axis=1)
    mask = max_ious >= iou_threshold
    anchors_bbox_map = jnp.where(mask, indices, anchors_bbox_map)
    col_discard = jnp.full((num_anchors,), -1.0)
    row_discard = jnp.full((num_gt_boxes,), -1.0)

    # Use lax.fori_loop so JIT does not unroll (and re-trace) per gt box
    def body(_, carry):
        jaccard, anchors_bbox_map = carry
        max_idx = jnp.argmax(jaccard)
        box_idx = max_idx % num_gt_boxes
        anc_idx = max_idx // num_gt_boxes
        anchors_bbox_map = anchors_bbox_map.at[anc_idx].set(box_idx)
        jaccard = jaccard.at[:, box_idx].set(col_discard)
        jaccard = jaccard.at[anc_idx, :].set(row_discard)
        return (jaccard, anchors_bbox_map)

    _, anchors_bbox_map = jax.lax.fori_loop(
        0, num_gt_boxes, body, (jaccard, anchors_bbox_map))
    return anchors_bbox_map
```

```{.python .input #anchor-assigning-ground-truth-bounding-boxes-to-anchor-boxes}
#@tab tensorflow
#@save
def assign_anchor_to_bbox(ground_truth, anchors, device, iou_threshold=0.5):
    """Assign closest ground-truth bounding boxes to anchor boxes."""
    num_anchors, num_gt_boxes = anchors.shape[0], ground_truth.shape[0]
    # Element x_ij in the i-th row and j-th column is the IoU of the anchor
    # box i and the ground-truth bounding box j
    jaccard = box_iou(anchors, ground_truth)
    # Initialize the tensor to hold the assigned ground-truth bounding box for
    # each anchor
    anchors_bbox_map = np.full((num_anchors,), -1, dtype=np.int32)
    # Assign ground-truth bounding boxes according to the threshold
    max_ious = tf.reduce_max(jaccard, axis=1).numpy()
    indices = tf.argmax(jaccard, axis=1).numpy()
    anc_i = np.nonzero(max_ious >= iou_threshold)[0]
    box_j = indices[max_ious >= iou_threshold]
    anchors_bbox_map[anc_i] = box_j
    # Use a plain Python loop — this runs once per sample, not in training
    col_discard = np.full((num_anchors,), -1.0)
    row_discard = np.full((num_gt_boxes,), -1.0)
    jaccard_np = jaccard.numpy()
    for _ in range(num_gt_boxes):
        max_idx = int(np.argmax(jaccard_np))
        box_idx = max_idx % num_gt_boxes
        anc_idx = max_idx // num_gt_boxes
        anchors_bbox_map[anc_idx] = box_idx
        jaccard_np[:, box_idx] = col_discard
        jaccard_np[anc_idx, :] = row_discard
    return tf.constant(anchors_bbox_map, dtype=tf.int32)
```

### 标注类别和偏移量

现在我们可以为每个锚框标注类别和偏移量了。假设锚框 $A$ 被分配
了一个真实边界框 $B$。
一方面，
锚框 $A$ 的类别将被
标注为 $B$ 的类别。
另一方面，
锚框 $A$ 的偏移量
将根据
$B$ 与 $A$ 的中心坐标之间的相对位置
以及
这两个框之间的相对大小来标注。
鉴于数据集中不同框的位置和大小各不相同，
我们可以对这些相对位置和相对大小施加变换，
使得到的偏移量分布更均匀、
更容易拟合。
这里我们描述一种常见的变换。
设 $A$ 和 $B$ 的中心坐标分别为 $(x_a, y_a)$ 和 $(x_b, y_b)$，
宽度分别为 $w_a$ 和 $w_b$，
高度分别为 $h_a$ 和 $h_b$。
我们可以将 $A$ 的偏移量标注为

$$\left( \frac{ \frac{x_b - x_a}{w_a} - \mu_x }{\sigma_x},
\frac{ \frac{y_b - y_a}{h_a} - \mu_y }{\sigma_y},
\frac{ \log \frac{w_b}{w_a} - \mu_w }{\sigma_w},
\frac{ \log \frac{h_b}{h_a} - \mu_h }{\sigma_h}\right),$$

其中各常数的默认值为 $\mu_x = \mu_y = \mu_w = \mu_h = 0, \sigma_x=\sigma_y=0.1$，$\sigma_w=\sigma_h=0.2$。
该变换在下面的 `offset_boxes` 函数中实现。

```{.python .input #anchor-labeling-classes-and-offsets-1}
#@save
def offset_boxes(anchors, assigned_bb, eps=1e-6):
    """Transform for anchor box offsets."""
    c_anc = d2l.box_corner_to_center(anchors)
    c_assigned_bb = d2l.box_corner_to_center(assigned_bb)
    offset_xy = 10 * (c_assigned_bb[:, :2] - c_anc[:, :2]) / c_anc[:, 2:]
    offset_wh = 5 * d2l.log(eps + c_assigned_bb[:, 2:] / c_anc[:, 2:])
    offset = d2l.concat([offset_xy, offset_wh], axis=1)
    return offset
```

如果一个锚框没有被分配真实边界框，我们就把该锚框的类别标注为"背景"（background）。
类别为背景的锚框通常被称为*负类*锚框（negative anchor box），
其余的则被称为*正类*锚框（positive anchor box）。
我们实现下面的 `multibox_target` 函数，
来使用真实边界框（`labels` 参数）
为锚框（`anchors` 参数）标注类别和偏移量。
该函数将背景类别设为零，并将新类别的整数索引加一。

```{.python .input #anchor-labeling-classes-and-offsets-2}
#@tab mxnet
#@save
def multibox_target(anchors, labels):
    """Label anchor boxes using ground-truth bounding boxes."""
    batch_size, anchors = labels.shape[0], anchors.squeeze(0)
    batch_offset, batch_mask, batch_class_labels = [], [], []
    device, num_anchors = anchors.device, anchors.shape[0]
    for i in range(batch_size):
        label = labels[i, :, :]
        anchors_bbox_map = assign_anchor_to_bbox(
            label[:, 1:], anchors, device)
        bbox_mask = mnp.tile((mnp.expand_dims((anchors_bbox_map >= 0),
                                              axis=-1)), (1, 4)).astype('int32')
        # Initialize class labels and assigned bounding box coordinates with
        # zeros
        class_labels = d2l.zeros(num_anchors, dtype=mnp.int32, device=device)
        assigned_bb = d2l.zeros((num_anchors, 4), dtype=mnp.float32,
                                device=device)
        # Label classes of anchor boxes using their assigned ground-truth
        # bounding boxes. If an anchor box is not assigned any, we label its
        # class as background (the value remains zero)
        indices_true = mnp.nonzero(anchors_bbox_map >= 0)[0]
        bb_idx = anchors_bbox_map[indices_true]
        class_labels[indices_true] = label[bb_idx, 0].astype('int32') + 1
        assigned_bb[indices_true] = label[bb_idx, 1:]
        # Offset transformation
        offset = offset_boxes(anchors, assigned_bb) * bbox_mask
        batch_offset.append(offset.reshape(-1))
        batch_mask.append(bbox_mask.reshape(-1))
        batch_class_labels.append(class_labels)
    bbox_offset = d2l.stack(batch_offset)
    bbox_mask = d2l.stack(batch_mask)
    class_labels = d2l.stack(batch_class_labels)
    return (bbox_offset, bbox_mask, class_labels)
```

```{.python .input #anchor-labeling-classes-and-offsets-2}
#@tab pytorch
#@save
def multibox_target(anchors, labels):
    """Label anchor boxes using ground-truth bounding boxes."""
    batch_size, anchors = labels.shape[0], anchors.squeeze(0)
    batch_offset, batch_mask, batch_class_labels = [], [], []
    device, num_anchors = anchors.device, anchors.shape[0]
    for i in range(batch_size):
        label = labels[i, :, :]
        anchors_bbox_map = assign_anchor_to_bbox(
            label[:, 1:], anchors, device)
        bbox_mask = ((anchors_bbox_map >= 0).float().unsqueeze(-1)).repeat(
            1, 4)
        # Initialize class labels and assigned bounding box coordinates with
        # zeros
        class_labels = torch.zeros(num_anchors, dtype=torch.long,
                                   device=device)
        assigned_bb = torch.zeros((num_anchors, 4), dtype=torch.float32,
                                  device=device)
        # Label classes of anchor boxes using their assigned ground-truth
        # bounding boxes. If an anchor box is not assigned any, we label its
        # class as background (the value remains zero)
        indices_true = torch.nonzero(anchors_bbox_map >= 0)
        bb_idx = anchors_bbox_map[indices_true]
        class_labels[indices_true] = label[bb_idx, 0].long() + 1
        assigned_bb[indices_true] = label[bb_idx, 1:]
        # Offset transformation
        offset = offset_boxes(anchors, assigned_bb) * bbox_mask
        batch_offset.append(offset.reshape(-1))
        batch_mask.append(bbox_mask.reshape(-1))
        batch_class_labels.append(class_labels)
    bbox_offset = torch.stack(batch_offset)
    bbox_mask = torch.stack(batch_mask)
    class_labels = torch.stack(batch_class_labels)
    return (bbox_offset, bbox_mask, class_labels)
```

```{.python .input #anchor-labeling-classes-and-offsets-2}
#@tab jax
#@save
def multibox_target(anchors, labels):
    """Label anchor boxes using ground-truth bounding boxes."""
    anchors = anchors.squeeze(axis=0)
    num_anchors = anchors.shape[0]

    def per_image(label):
        anchors_bbox_map = assign_anchor_to_bbox(
            label[:, 1:], anchors, None)
        bbox_mask = jnp.tile(
            jnp.expand_dims((anchors_bbox_map >= 0).astype(jnp.float32),
                            axis=-1), (1, 4))
        valid = anchors_bbox_map >= 0
        safe_idx = jnp.maximum(anchors_bbox_map, 0)
        class_labels = jnp.where(
            valid, label[safe_idx, 0].astype(jnp.int32) + 1,
            jnp.zeros(num_anchors, dtype=jnp.int32))
        assigned_bb = jnp.where(
            valid[:, None], label[safe_idx, 1:],
            jnp.zeros((num_anchors, 4), dtype=jnp.float32))
        offset = offset_boxes(anchors, assigned_bb) * bbox_mask
        return offset.reshape(-1), bbox_mask.reshape(-1), class_labels

    # vmap over batch instead of Python for loop: one compiled kernel
    # is reused for every image instead of unrolling 32x
    bbox_offset, bbox_mask, class_labels = jax.vmap(per_image)(labels)
    return (bbox_offset, bbox_mask, class_labels)
```

```{.python .input #anchor-labeling-classes-and-offsets-2}
#@tab tensorflow
#@save
def multibox_target(anchors, labels):
    """Label anchor boxes using ground-truth bounding boxes."""
    batch_size, anchors = labels.shape[0], tf.squeeze(anchors, axis=0)
    batch_offset, batch_mask, batch_class_labels = [], [], []
    num_anchors = anchors.shape[0]
    for i in range(batch_size):
        label = labels[i, :, :]
        anchors_bbox_map = assign_anchor_to_bbox(
            label[:, 1:], anchors, None)
        bbox_mask = tf.tile(
            tf.expand_dims(
                tf.cast(anchors_bbox_map >= 0, dtype=tf.float32), axis=-1),
            [1, 4])
        # Initialize class labels and assigned bounding box coordinates with
        # zeros
        class_labels = tf.zeros(num_anchors, dtype=tf.int32)
        assigned_bb = tf.zeros((num_anchors, 4), dtype=tf.float32)
        # Label classes of anchor boxes using their assigned ground-truth
        # bounding boxes. If an anchor box is not assigned any, we label its
        # class as background (the value remains zero)
        indices_true = tf.cast(
            tf.squeeze(tf.where(anchors_bbox_map >= 0), axis=1), tf.int32)
        bb_idx = tf.gather(anchors_bbox_map, indices_true)
        class_labels = tf.tensor_scatter_nd_update(
            class_labels, tf.expand_dims(indices_true, 1),
            tf.cast(tf.gather(label[:, 0], bb_idx), tf.int32) + 1)
        assigned_bb = tf.tensor_scatter_nd_update(
            assigned_bb, tf.expand_dims(indices_true, 1),
            tf.gather(label[:, 1:], bb_idx))
        # Offset transformation
        offset = offset_boxes(anchors, assigned_bb) * bbox_mask
        batch_offset.append(tf.reshape(offset, [-1]))
        batch_mask.append(tf.reshape(bbox_mask, [-1]))
        batch_class_labels.append(class_labels)
    bbox_offset = tf.stack(batch_offset)
    bbox_mask = tf.stack(batch_mask)
    class_labels = tf.stack(batch_class_labels)
    return (bbox_offset, bbox_mask, class_labels)
```

### 一个例子

让我们通过一个具体的例子来演示
锚框的标注。
我们为加载的图像中的狗和猫定义真实边界框，
其中第一个元素是类别（0 表示狗，1 表示猫），其余四个元素是
左上角和右下角的
$(x, y)$ 轴坐标
（取值范围在 0 和 1 之间）。
我们还使用左上角和右下角的坐标
构造五个待标注的锚框：
$A_0, \ldots, A_4$（索引从 0 开始）。
然后我们在图像中绘制这些真实边界框
和锚框。

```{.python .input #anchor-an-example-1}
ground_truth = d2l.tensor([[0, 0.1, 0.08, 0.52, 0.92],
                         [1, 0.55, 0.2, 0.9, 0.88]])
anchors = d2l.tensor([[0, 0.1, 0.2, 0.3], [0.15, 0.2, 0.4, 0.4],
                    [0.63, 0.05, 0.88, 0.98], [0.66, 0.45, 0.8, 0.8],
                    [0.57, 0.3, 0.92, 0.9]])

fig = d2l.plt.imshow(img)
show_bboxes(fig.axes, ground_truth[:, 1:] * bbox_scale, ['dog', 'cat'], 'k')
show_bboxes(fig.axes, anchors * bbox_scale, ['0', '1', '2', '3', '4']);
```

使用上面定义的 `multibox_target` 函数，
我们可以基于狗和猫的真实边界框，
为这些锚框标注
类别和偏移量。
在这个例子中，
背景、狗和猫类别的索引
分别为 0、1 和 2。
下面我们为锚框和真实边界框的样本各增加一个维度。

```{.python .input #anchor-an-example-2}
#@tab mxnet
labels = multibox_target(mnp.expand_dims(anchors, axis=0),
                         mnp.expand_dims(ground_truth, axis=0))
```

```{.python .input #anchor-an-example-2}
#@tab pytorch
labels = multibox_target(anchors.unsqueeze(dim=0),
                         ground_truth.unsqueeze(dim=0))
```

```{.python .input #anchor-an-example-2}
#@tab jax
labels = multibox_target(jnp.expand_dims(anchors, axis=0),
                         jnp.expand_dims(ground_truth, axis=0))
```

```{.python .input #anchor-an-example-2}
#@tab tensorflow
labels = multibox_target(tf.expand_dims(anchors, axis=0),
                         tf.expand_dims(ground_truth, axis=0))
```

返回的结果中有三项，它们都是以张量格式给出的。
第三项包含输入锚框的标注类别。

下面我们根据锚框和真实边界框在图像中的位置来分析返回的类别标签。
首先，在所有锚框
与真实边界框的配对中，
锚框 $A_4$ 与猫的真实边界框的 IoU 是最大的。
因此，$A_4$ 的类别被标注为猫。
取出
包含 $A_4$ 或猫的真实边界框的配对后，在剩下的配对中，
锚框 $A_1$ 与狗的真实边界框的 IoU 最大。
所以 $A_1$ 的类别被标注为狗。
接下来，我们需要遍历剩下的三个未标注的锚框：$A_0$、$A_2$ 和 $A_3$。
对于 $A_0$，
与其 IoU 最大的真实边界框的类别是狗，
但 IoU 低于预定义的阈值（0.5），
所以其类别被标注为背景；
对于 $A_2$，
与其 IoU 最大的真实边界框的类别是猫且 IoU 超过了阈值，所以其类别被标注为猫；
对于 $A_3$，
与其 IoU 最大的真实边界框的类别是猫，但该值低于阈值，所以其类别被标注为背景。

```{.python .input #anchor-an-example-3}
labels[2]
```

返回的第二项是形状为（批量大小，锚框数量的四倍）的掩码变量。
掩码变量中的每四个元素
对应每个锚框的四个偏移量。
由于我们不关心背景检测，
负类的偏移量不应影响目标函数。
通过逐元素相乘，掩码变量中的零会在计算目标函数之前过滤掉负类的偏移量。

```{.python .input #anchor-an-example-4}
labels[1]
```

返回的第一项包含了为每个锚框标注的四个偏移量值。
注意，负类锚框的偏移量被标注为零。

```{.python .input #anchor-an-example-5}
labels[0]
```

## 用非极大值抑制预测边界框
:label:`subsec_predicting-bounding-boxes-nms`

在预测期间，
我们为图像生成多个锚框，并为每个锚框预测类别和偏移量。
*预测边界框*（predicted bounding box）
就是根据锚框及其预测的偏移量
得到的。
下面我们实现 `offset_inverse` 函数，
该函数以锚框和偏移量预测作为输入，
对锚框应用逆偏移变换，
从而返回预测边界框的坐标。

```{.python .input #anchor-predicting-bounding-boxes-with-non-maximum-suppression-1}
#@save
def offset_inverse(anchors, offset_preds):
    """Predict bounding boxes based on anchor boxes with predicted offsets."""
    anc = d2l.box_corner_to_center(anchors)
    pred_bbox_xy = (offset_preds[:, :2] * anc[:, 2:] / 10) + anc[:, :2]
    pred_bbox_wh = d2l.exp(offset_preds[:, 2:] / 5) * anc[:, 2:]
    pred_bbox = d2l.concat((pred_bbox_xy, pred_bbox_wh), axis=1)
    predicted_bbox = d2l.box_center_to_corner(pred_bbox)
    return predicted_bbox
```

当锚框很多时，
可能会输出许多相似的（有显著重叠的）
预测边界框
来围绕同一个目标。
为了简化输出，
我们可以使用*非极大值抑制*（non-maximum suppression，NMS）
合并属于同一目标的相似预测边界框。

下面介绍非极大值抑制的工作原理。
对于一个预测边界框 $B$，
目标检测模型会计算每个类别的预测可能性。
设 $p$ 为最大的预测可能性，
该概率对应的类别即为 $B$ 的预测类别。
具体来说，我们将 $p$ 称为预测边界框 $B$ 的*置信度*（confidence）。
在同一张图像上，
所有预测的非背景边界框
按置信度降序排列，
生成列表 $L$。
然后我们按以下步骤操作排好序的列表 $L$：

1. 从 $L$ 中选取置信度最高的预测边界框 $B_1$ 作为基准，并从 $L$ 中移除所有与 $B_1$ 的 IoU 超过预定义阈值 $\epsilon$ 的非基准预测边界框。此时，$L$ 保留了置信度最高的预测边界框，但丢弃了与它过于相似的其他边界框。简而言之，那些置信度*非极大*的边界框被*抑制*了。
1. 从 $L$ 中选取置信度次高的预测边界框 $B_2$ 作为另一个基准，并从 $L$ 中移除所有与 $B_2$ 的 IoU 超过 $\epsilon$ 的非基准预测边界框。
1. 重复上述过程，直到 $L$ 中的所有预测边界框都曾被用作基准为止。此时，$L$ 中任意一对预测边界框的 IoU 都低于阈值 $\epsilon$；因此没有任何一对过于相似。
1. 输出列表 $L$ 中的所有预测边界框。

下面的 `nms` 函数按降序对置信度进行排序并返回其索引。

```{.python .input #anchor-predicting-bounding-boxes-with-non-maximum-suppression-2}
#@tab mxnet
#@save
def nms(boxes, scores, iou_threshold):
    """Sort confidence scores of predicted bounding boxes."""
    B = scores.argsort()[::-1]
    keep = []  # Indices of predicted bounding boxes that will be kept
    while B.size > 0:
        i = B[0]
        keep.append(i)
        if B.size == 1: break
        iou = box_iou(boxes[i, :].reshape(-1, 4),
                      boxes[B[1:], :].reshape(-1, 4)).reshape(-1)
        inds = mnp.nonzero(iou <= iou_threshold)[0]
        B = B[inds + 1]
    return mnp.array(keep, dtype=mnp.int32, device=boxes.device)
```

```{.python .input #anchor-predicting-bounding-boxes-with-non-maximum-suppression-2}
#@tab pytorch
#@save
def nms(boxes, scores, iou_threshold):
    """Sort confidence scores of predicted bounding boxes."""
    B = torch.argsort(scores, dim=-1, descending=True)
    keep = []  # Indices of predicted bounding boxes that will be kept
    while B.numel() > 0:
        i = B[0]
        keep.append(i)
        if B.numel() == 1: break
        iou = box_iou(boxes[i, :].reshape(-1, 4),
                      boxes[B[1:], :].reshape(-1, 4)).reshape(-1)
        inds = torch.nonzero(iou <= iou_threshold).reshape(-1)
        B = B[inds + 1]
    return d2l.tensor(keep, device=boxes.device)
```

```{.python .input #anchor-predicting-bounding-boxes-with-non-maximum-suppression-2}
#@tab jax
#@save
def nms(boxes, scores, iou_threshold):
    """Sort confidence scores of predicted bounding boxes."""
    # Work in NumPy so the Python while-loop isn't forcing a host/device
    # sync every iteration.
    boxes_np = np.asarray(boxes)
    B = np.argsort(-np.asarray(scores))
    keep = []  # Indices of predicted bounding boxes that will be kept
    while B.size > 0:
        i = int(B[0])
        keep.append(i)
        if B.size == 1: break
        rest = B[1:]
        # Pairwise IoU between box i and every remaining box, in NumPy
        box_i, rest_boxes = boxes_np[i], boxes_np[rest]
        lt = np.maximum(box_i[:2], rest_boxes[:, :2])
        rb = np.minimum(box_i[2:], rest_boxes[:, 2:])
        inter = np.clip(rb - lt, 0, None).prod(axis=1)
        area_i = (box_i[2:] - box_i[:2]).prod()
        area_rest = (rest_boxes[:, 2:] - rest_boxes[:, :2]).prod(axis=1)
        iou = inter / (area_i + area_rest - inter)
        B = rest[iou <= iou_threshold]
    return jnp.array(keep, dtype=jnp.int32)
```

```{.python .input #anchor-predicting-bounding-boxes-with-non-maximum-suppression-2}
#@tab tensorflow
#@save
def nms(boxes, scores, iou_threshold):
    """Sort confidence scores of predicted bounding boxes."""
    # Work in NumPy so the Python while-loop isn't forcing a host/device
    # sync every iteration.
    boxes_np = np.asarray(boxes)
    B = np.argsort(-np.asarray(scores))
    keep = []  # Indices of predicted bounding boxes that will be kept
    while B.size > 0:
        i = int(B[0])
        keep.append(i)
        if B.size == 1: break
        rest = B[1:]
        # Pairwise IoU between box i and every remaining box, in NumPy
        box_i, rest_boxes = boxes_np[i], boxes_np[rest]
        lt = np.maximum(box_i[:2], rest_boxes[:, :2])
        rb = np.minimum(box_i[2:], rest_boxes[:, 2:])
        inter = np.clip(rb - lt, 0, None).prod(axis=1)
        area_i = (box_i[2:] - box_i[:2]).prod()
        area_rest = (rest_boxes[:, 2:] - rest_boxes[:, :2]).prod(axis=1)
        iou = inter / (area_i + area_rest - inter)
        B = rest[iou <= iou_threshold]
    return tf.constant(keep, dtype=tf.int32)
```

我们定义下面的 `multibox_detection`
来对预测边界框
应用非极大值抑制。
如果你觉得这个实现
有点复杂，不必担心：我们将在实现之后
立即用一个具体的例子来展示它是如何工作的。

```{.python .input #anchor-predicting-bounding-boxes-with-non-maximum-suppression-3}
#@tab mxnet
#@save
def multibox_detection(cls_probs, offset_preds, anchors, nms_threshold=0.5,
                       pos_threshold=0.009999999):
    """Predict bounding boxes using non-maximum suppression."""
    device, batch_size = cls_probs.device, cls_probs.shape[0]
    anchors = mnp.squeeze(anchors, axis=0)
    num_classes, num_anchors = cls_probs.shape[1], cls_probs.shape[2]
    out = []
    for i in range(batch_size):
        cls_prob, offset_pred = cls_probs[i], offset_preds[i].reshape(-1, 4)
        conf, class_id = mnp.max(cls_prob[1:], 0), mnp.argmax(cls_prob[1:], 0)
        predicted_bb = offset_inverse(anchors, offset_pred)
        keep = nms(predicted_bb, conf, nms_threshold)
        # Find all non-`keep` indices and set the class to background
        all_idx = mnp.arange(num_anchors, dtype=mnp.int32, device=device)
        combined = d2l.concat((keep, all_idx))
        unique, counts = mnp.unique(combined, return_counts=True)
        non_keep = unique[counts == 1]
        all_id_sorted = d2l.concat((keep, non_keep))
        class_id[non_keep] = -1
        class_id = class_id[all_id_sorted].astype('float32')
        conf, predicted_bb = conf[all_id_sorted], predicted_bb[all_id_sorted]
        # Here `pos_threshold` is a threshold for positive (non-background)
        # predictions
        below_min_idx = (conf < pos_threshold)
        class_id[below_min_idx] = -1
        conf[below_min_idx] = 1 - conf[below_min_idx]
        pred_info = d2l.concat((mnp.expand_dims(class_id, axis=1),
                                mnp.expand_dims(conf, axis=1),
                                predicted_bb), axis=1)
        out.append(pred_info)
    return d2l.stack(out)
```

```{.python .input #anchor-predicting-bounding-boxes-with-non-maximum-suppression-3}
#@tab pytorch
#@save
def multibox_detection(cls_probs, offset_preds, anchors, nms_threshold=0.5,
                       pos_threshold=0.009999999):
    """Predict bounding boxes using non-maximum suppression."""
    device, batch_size = cls_probs.device, cls_probs.shape[0]
    anchors = anchors.squeeze(0)
    num_classes, num_anchors = cls_probs.shape[1], cls_probs.shape[2]
    out = []
    for i in range(batch_size):
        cls_prob, offset_pred = cls_probs[i], offset_preds[i].reshape(-1, 4)
        conf, class_id = torch.max(cls_prob[1:], 0)
        predicted_bb = offset_inverse(anchors, offset_pred)
        keep = nms(predicted_bb, conf, nms_threshold)
        # Find all non-`keep` indices and set the class to background
        all_idx = torch.arange(num_anchors, dtype=torch.long, device=device)
        combined = torch.cat((keep, all_idx))
        uniques, counts = combined.unique(return_counts=True)
        non_keep = uniques[counts == 1]
        all_id_sorted = torch.cat((keep, non_keep))
        class_id[non_keep] = -1
        class_id = class_id[all_id_sorted]
        conf, predicted_bb = conf[all_id_sorted], predicted_bb[all_id_sorted]
        # Here `pos_threshold` is a threshold for positive (non-background)
        # predictions
        below_min_idx = (conf < pos_threshold)
        class_id[below_min_idx] = -1
        conf[below_min_idx] = 1 - conf[below_min_idx]
        pred_info = torch.cat((class_id.unsqueeze(1),
                               conf.unsqueeze(1),
                               predicted_bb), dim=1)
        out.append(pred_info)
    return d2l.stack(out)
```

```{.python .input #anchor-predicting-bounding-boxes-with-non-maximum-suppression-3}
#@tab jax
#@save
def multibox_detection(cls_probs, offset_preds, anchors, nms_threshold=0.5,
                       pos_threshold=0.009999999):
    """Predict bounding boxes using non-maximum suppression."""
    batch_size = cls_probs.shape[0]
    anchors = anchors.squeeze(axis=0)
    num_classes, num_anchors = cls_probs.shape[1], cls_probs.shape[2]
    out = []
    for i in range(batch_size):
        cls_prob, offset_pred = cls_probs[i], offset_preds[i].reshape(-1, 4)
        conf, class_id = jnp.max(cls_prob[1:], axis=0), jnp.argmax(
            cls_prob[1:], axis=0)
        predicted_bb = offset_inverse(anchors, offset_pred)
        keep = nms(predicted_bb, conf, nms_threshold)
        # Find all non-`keep` indices and set the class to background
        all_idx = jnp.arange(num_anchors, dtype=jnp.int32)
        combined = jnp.concatenate((keep, all_idx))
        unique, counts = jnp.unique(combined, return_counts=True)
        non_keep = unique[counts == 1]
        all_id_sorted = jnp.concatenate((keep, non_keep))
        class_id = class_id.at[non_keep].set(-1)
        class_id = class_id[all_id_sorted].astype(jnp.float32)
        conf, predicted_bb = conf[all_id_sorted], predicted_bb[all_id_sorted]
        # Here `pos_threshold` is a threshold for positive (non-background)
        # predictions
        below_min_idx = (conf < pos_threshold)
        class_id = jnp.where(below_min_idx, -1, class_id)
        conf = jnp.where(below_min_idx, 1 - conf, conf)
        pred_info = jnp.concatenate((jnp.expand_dims(class_id, axis=1),
                                     jnp.expand_dims(conf, axis=1),
                                     predicted_bb), axis=1)
        out.append(pred_info)
    return jnp.stack(out)
```

```{.python .input #anchor-predicting-bounding-boxes-with-non-maximum-suppression-3}
#@tab tensorflow
#@save
def multibox_detection(cls_probs, offset_preds, anchors, nms_threshold=0.5,
                       pos_threshold=0.009999999):
    """Predict bounding boxes using non-maximum suppression."""
    batch_size = cls_probs.shape[0]
    anchors = tf.squeeze(anchors, axis=0)
    num_classes, num_anchors = cls_probs.shape[1], cls_probs.shape[2]
    out = []
    for i in range(batch_size):
        cls_prob = cls_probs[i]
        offset_pred = tf.reshape(offset_preds[i], (-1, 4))
        conf = tf.reduce_max(cls_prob[1:], axis=0)
        class_id = tf.cast(tf.argmax(cls_prob[1:], axis=0), tf.int32)
        predicted_bb = offset_inverse(anchors, offset_pred)
        keep = nms(predicted_bb, conf, nms_threshold)
        # Find all non-`keep` indices and set the class to background
        all_idx = tf.cast(tf.range(num_anchors), tf.int32)
        combined = tf.concat((keep, all_idx), axis=0)
        unique, _, counts = tf.unique_with_counts(combined)
        non_keep = tf.boolean_mask(unique, counts == 1)
        all_id_sorted = tf.concat((keep, non_keep), axis=0)
        # Set non-kept boxes' class to -1
        updates = tf.fill([tf.shape(non_keep)[0]], -1)
        class_id = tf.tensor_scatter_nd_update(
            class_id, tf.expand_dims(non_keep, 1), updates)
        class_id = tf.cast(tf.gather(class_id, all_id_sorted), tf.float32)
        conf = tf.gather(conf, all_id_sorted)
        predicted_bb = tf.gather(predicted_bb, all_id_sorted)
        # Here `pos_threshold` is a threshold for positive (non-background)
        # predictions
        below_min_idx = conf < pos_threshold
        class_id = tf.where(below_min_idx, tf.fill(tf.shape(class_id), -1.0),
                            class_id)
        conf = tf.where(below_min_idx, 1 - conf, conf)
        pred_info = tf.concat((tf.expand_dims(class_id, axis=1),
                               tf.expand_dims(conf, axis=1),
                               predicted_bb), axis=1)
        out.append(pred_info)
    return tf.stack(out)
```

现在让我们把上面的实现
应用于一个具有四个锚框的具体例子。
为简单起见，我们假设
预测的偏移量全为零。
这意味着预测边界框就是锚框。
对于背景、狗和猫中的每个类别，
我们也定义它的预测可能性。

```{.python .input #anchor-predicting-bounding-boxes-with-non-maximum-suppression-4}
#@tab pytorch, mxnet, jax
anchors = d2l.tensor([[0.1, 0.08, 0.52, 0.92], [0.08, 0.2, 0.56, 0.95],
                      [0.15, 0.3, 0.62, 0.91], [0.55, 0.2, 0.9, 0.88]])
offset_preds = d2l.tensor([0] * d2l.size(anchors))
cls_probs = d2l.tensor([[0] * 4,  # Predicted background likelihood 
                      [0.9, 0.8, 0.7, 0.1],  # Predicted dog likelihood 
                      [0.1, 0.2, 0.3, 0.9]])  # Predicted cat likelihood
```

```{.python .input #anchor-predicting-bounding-boxes-with-non-maximum-suppression-4}
#@tab tensorflow
anchors = d2l.tensor([[0.1, 0.08, 0.52, 0.92], [0.08, 0.2, 0.56, 0.95],
                      [0.15, 0.3, 0.62, 0.91], [0.55, 0.2, 0.9, 0.88]])
# Use float zeros so offset_inverse arithmetic stays in float32
offset_preds = tf.zeros(d2l.size(anchors), dtype=tf.float32)
cls_probs = d2l.tensor([[0] * 4,  # Predicted background likelihood 
                      [0.9, 0.8, 0.7, 0.1],  # Predicted dog likelihood 
                      [0.1, 0.2, 0.3, 0.9]])  # Predicted cat likelihood
```

我们可以把这些预测边界框及其置信度绘制在图像上。

```{.python .input #anchor-predicting-bounding-boxes-with-non-maximum-suppression-5}
fig = d2l.plt.imshow(img)
show_bboxes(fig.axes, anchors * bbox_scale,
            ['dog=0.9', 'dog=0.8', 'dog=0.7', 'cat=0.9'])
```

现在我们可以调用 `multibox_detection` 函数
来执行非极大值抑制，
其中阈值设为 0.5。
注意，我们在张量输入中
为样本增加了一个维度。

我们可以看到，返回结果的形状是
（批量大小，锚框数量，6）。
最内层维度中的六个元素
给出了同一个预测边界框的输出信息。
第一个元素是预测类别的索引，从 0 开始（0 表示狗，1 表示猫）。值 -1 表示背景或在非极大值抑制中被移除。
第二个元素是预测边界框的置信度。
其余四个元素分别是预测边界框的左上角和
右下角的 $(x, y)$ 轴坐标（取值范围在 0 和 1 之间）。

```{.python .input #anchor-predicting-bounding-boxes-with-non-maximum-suppression-6}
#@tab mxnet
output = multibox_detection(mnp.expand_dims(cls_probs, axis=0),
                            mnp.expand_dims(offset_preds, axis=0),
                            mnp.expand_dims(anchors, axis=0),
                            nms_threshold=0.5)
output
```

```{.python .input #anchor-predicting-bounding-boxes-with-non-maximum-suppression-6}
#@tab pytorch
output = multibox_detection(cls_probs.unsqueeze(dim=0),
                            offset_preds.unsqueeze(dim=0),
                            anchors.unsqueeze(dim=0),
                            nms_threshold=0.5)
output
```

```{.python .input #anchor-predicting-bounding-boxes-with-non-maximum-suppression-6}
#@tab jax
output = multibox_detection(jnp.expand_dims(cls_probs, axis=0),
                            jnp.expand_dims(offset_preds, axis=0),
                            jnp.expand_dims(anchors, axis=0),
                            nms_threshold=0.5)
output
```

```{.python .input #anchor-predicting-bounding-boxes-with-non-maximum-suppression-6}
#@tab tensorflow
output = multibox_detection(tf.expand_dims(cls_probs, axis=0),
                            tf.expand_dims(offset_preds, axis=0),
                            tf.expand_dims(anchors, axis=0),
                            nms_threshold=0.5)
output
```

移除那些类别为 -1 的预测边界框之后，
我们就可以输出由非极大值抑制
保留下来的最终预测边界框。

```{.python .input #anchor-predicting-bounding-boxes-with-non-maximum-suppression-7}
fig = d2l.plt.imshow(img)
for i in d2l.numpy(output[0]):
    if i[0] == -1:
        continue
    label = ('dog=', 'cat=')[int(i[0])] + str(i[1])
    show_bboxes(fig.axes, [d2l.tensor(i[2:]) * bbox_scale], label)
```

在实践中，我们甚至可以在执行非极大值抑制之前就移除置信度较低的预测边界框，从而减少该算法的计算量。
我们还可以对非极大值抑制的输出进行后处理，例如，在最终输出中
只保留置信度更高的
结果。


## 小结

* 我们以图像的每个像素为中心生成形状不同的锚框。
* 交并比（IoU），也称为 Jaccard 指数，衡量两个边界框的相似性。它是两个边界框的交集面积与并集面积之比。
* 在训练集中，我们需要为每个锚框提供两种类型的标签：一种是与该锚框相关的目标的类别，另一种是真实边界框相对于该锚框的偏移量。
* 在预测期间，我们可以使用非极大值抑制（NMS）移除相似的预测边界框，从而简化输出。


## 练习

1. 改变 `multibox_prior` 函数中 `sizes` 和 `ratios` 的值。生成的锚框会发生什么变化？
1. 构造并可视化两个 IoU 为 0.5 的边界框。它们之间是如何重叠的？
1. 修改 :numref:`subsec_labeling-anchor-boxes` 和 :numref:`subsec_predicting-bounding-boxes-nms` 中的变量 `anchors`。结果会如何变化？
1. 非极大值抑制是一种通过*移除*预测边界框来抑制它们的贪心算法。有没有可能其中某些被移除的边界框实际上是有用的？如何修改该算法以实现*软*抑制？你可以参考 Soft-NMS :cite:`Bodla.Singh.Chellappa.ea.2017`。
1. 非极大值抑制能否不靠手工设计，而是被学习出来？

:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/370)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/1603)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/1603)
:end_tab:

:begin_tab:`tensorflow`
[Discussions](https://d2l.discourse.group/t/1603)
:end_tab:

<!-- slides -->

::: {.slide title="锚框"}
密集检测器不应该在每个位置都从零开始回归任意框。
**锚框**（anchor box）把问题转化为围绕结构化候选框的残差回归。

1. 将锚框附加到空间位置上，通常是映射回图像坐标的特征图单元。
2. 对每个锚框，预测**类别**和框的**偏移量**。
3. 前向传播之后，**非极大值抑制**（NMS）剪除重叠的高置信度预测。

这是 SSD、RetinaNet 以及 Faster R-CNN 中区域提议网络的核心。
一些现代检测器是无锚框的（anchor-free），但同样的思想——
密集分类、定位和 NMS——依然居于中心地位。
:::

::: {.slide title="Setup"}
@anchor-anchor-boxes
:::

::: {.slide title="Coordinates and feature maps"}
Keep three coordinate systems separate:

- **image coordinates:** box corners or centers measured in pixels;
- **feature-map cells:** locations after CNN downsampling, each with
  a receptive field in the image;
- **normalized anchors:** candidate boxes parameterized relative to
  image width/height or to a feature-map stride.

在玩具代码中，为清晰起见，我们在图像像素处生成锚框。在实际的
生产检测器中，锚框通常绑定到特征图位置，
这样每个预测都使用局部感受野。
:::

::: {.slide title="Generating anchors"}
在每个像素中心，为 $n$ 个尺度和
$m$ 个宽高比生成框——但只取涉及最小
尺度或最小宽高比的组合，因此每个像素得到 $n + m - 1$ 个框
（而不是 $nm$ 个）：

$$\text{anchor width} = w s\sqrt{r}, \quad \text{anchor height} = h s / \sqrt{r}.$$

@-anchor-generating-multiple-anchor-boxes-1[1-13]
:::

::: {.slide title="Generating anchors: centers and sizes"}
锚框中心位于归一化坐标下的像素中心；
宽度和高度遵循上面的公式：

@-anchor-generating-multiple-anchor-boxes-1[15-27]
:::

::: {.slide title="Generating anchors: corners"}
把每个中心与它的 $n + m - 1$ 个半宽和
半高配对；求和即得到角点 $(x_1, y_1, x_2, y_2)$：

@-anchor-generating-multiple-anchor-boxes-1[28-37]
:::

::: {.slide title="Anchor tensor shape"}
对于 $h \times w$ 的特征图，锚框总数 = $hw(n+m-1)$。
以形状为 `(1, num_anchors, 4)` 的张量存储：

@anchor-generating-multiple-anchor-boxes-2

. . .

@anchor-generating-multiple-anchor-boxes-3
:::

::: {.slide title="Drawing boxes"}
`show_bboxes` 在 matplotlib 坐标轴上绘制一列框，
可带标签：

@-anchor-generating-multiple-anchor-boxes-4
:::

::: {.slide title="Anchors at one pixel"}
将以单个像素为中心的 $n + m - 1$ 个锚框可视化——
不同的尺度和宽高比：

@anchor-generating-multiple-anchor-boxes-5
:::

::: {.slide title="Intersection over Union"}
我们需要一种衡量两个框之间相似性的度量，
以知道哪个锚框匹配哪个真实目标。

$$\text{IoU}(A, B) = \frac{|A \cap B|}{|A \cup B|}.$$

![IoU = intersection area / union area.](../img/iou.svg){width=42%}
:::

::: {.slide title="Intersection over Union (cont.)"}
`box_iou` 一次性计算两个框列表之间所有的两两 IoU，
得到一个 $(n_1, n_2)$ 矩阵：

@anchor-intersection-over-union-iou
:::

::: {.slide title="Matching anchors to ground truth"}
对每个锚框，决定它应该学习预测哪个真实框
（如果有的话）。常见规则：按最高 IoU 贪心分配，
并设有"正类"匹配的阈值（例如 0.5）：

![Anchor → GT assignment by IoU.](../img/anchor-label.svg){width=58%}
:::

::: {.slide title="Matching anchors to ground truth (cont.)"}
@anchor-assigning-ground-truth-bounding-boxes-to-anchor-boxes
:::

::: {.slide title="Labels and offsets"}
匹配上的锚框学习：

- **类别** = 真实类别。
- **偏移量** = 锚框与真实框之间参数化的残差，
  按每个分量的均值/标准差归一化：

$$\Big(\frac{(x_b{-}x_a)/w_a - \mu_x}{\sigma_x},\; \frac{(y_b{-}y_a)/h_a - \mu_y}{\sigma_y},\; \frac{\log(w_b/w_a) - \mu_w}{\sigma_w},\; \frac{\log(h_b/h_a) - \mu_h}{\sigma_h}\Big).$$

宽/高上的对数尺度使梯度对大框和小框
都保持稳定。

@anchor-labeling-classes-and-offsets-1
:::

::: {.slide title="Labeling implementation"}
@anchor-labeling-classes-and-offsets-2
:::

::: {.slide title="Worked example"}
手工挑选真实框（狗、猫）和几个锚框；绘制
它们：

@anchor-an-example-1
:::

::: {.slide title="Worked example: run the labeler"}
运行标注器。它返回偏移量、偏移量掩码和类别
标签；类别标签 0 表示背景，
正类标签加一：

@anchor-an-example-2

. . .

@anchor-an-example-3
:::

::: {.slide title="Worked example: masks and offsets"}
偏移量掩码把不应贡献定位损失的锚框置零；
背景锚框的偏移量为零。

@anchor-an-example-4

. . .

@anchor-an-example-5
:::

::: {.slide title="Inverse: offset → predicted box"}
在推理时，网络输出类别分数和偏移量增量；
对偏移量求逆即可恢复预测框：

@anchor-predicting-bounding-boxes-with-non-maximum-suppression-1
:::

::: {.slide title="Non-maximum suppression (NMS)"}
单个目标会产生许多高置信度的锚框。
NMS 保留得分最高的那个，并抑制与它
$\text{IoU} > \tau$ 的其他框：

1. 按置信度对框排序。
2. 保留当前的顶部框。
3. 移除与它的 IoU 超过
   $\tau$ 的得分较低的框。
4. 重复，直到没有候选框为止。
:::

::: {.slide title="NMS in code"}
`nms` 返回被保留框的索引，得分最高者在前：

@anchor-predicting-bounding-boxes-with-non-maximum-suppression-2
:::

::: {.slide title="Detection with NMS"}
`multibox_detection`：求偏移量的逆，运行 NMS，将被丢弃的框标记为 $-1$：

@anchor-predicting-bounding-boxes-with-non-maximum-suppression-3
:::

::: {.slide title="NMS demo"}
四个重叠的预测。同一目标上得分较低的框应当
消失；不同目标上的框则保留下来：

@anchor-predicting-bounding-boxes-with-non-maximum-suppression-4
:::

::: {.slide title="NMS demo (cont.)"}
NMS 之前的全部四个预测：三个狗框和一个猫框。

@anchor-predicting-bounding-boxes-with-non-maximum-suppression-5
:::

::: {.slide title="End-to-end output"}
每个输出行是 `(class_id, confidence, x1, y1, x2, y2)`。
类别为 `-1` 的行已被抑制或过滤掉；
其余行是检测器的最终框。

@anchor-predicting-bounding-boxes-with-non-maximum-suppression-6
:::

::: {.slide title="End-to-end output (cont.)"}
只绘制保留下来的框，每个目标恰好留下一个框：

@anchor-predicting-bounding-boxes-with-non-maximum-suppression-7
:::

::: {.slide title="Recap"}
- 锚框 = 密集平铺的候选矩形；网络为每个锚框预测类别 + 偏移量。
- IoU 驱动真实框的分配。
- 偏移量参数化（按宽度归一化的中心增量、
  尺寸用对数尺度）是回归稳定的关键。
- 推理时的 NMS 把冗余的高分预测剪除为每个目标一个框。
- 这整条流水线是 SSD（下一讲）和 Faster R-CNN
  中 RPN 的基础。
:::
