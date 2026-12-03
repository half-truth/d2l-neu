# 目标检测与边界框
:label:`sec_bbox`


在前面的章节中（例如 :numref:`sec_alexnet`--:numref:`sec_googlenet`），
我们介绍了各种用于图像分类的模型。
在图像分类任务中，
我们假设图像中只有*一个*主要物体，
并且只关注如何识别其类别。
然而，感兴趣的图像中往往存在*多个*物体。
我们不仅想知道它们的类别，还想知道它们在图像中的具体位置。
在计算机视觉中，我们将这类任务称为*目标检测*（object detection，或称 *object recognition*）。

目标检测已在许多领域得到广泛应用。
例如，自动驾驶需要通过检测拍摄的视频图像中
车辆、行人、道路和障碍物的位置来规划行驶路线。
此外，机器人可以在环境导航过程中
利用这项技术来检测并定位感兴趣的物体。
再者，安防系统
可能需要检测异常物体，例如入侵者或炸弹。

在接下来的几节中，我们将介绍
几种用于目标检测的深度学习方法。
我们将从介绍物体的*位置*（position，或称 location）开始。

```{.python .input #bounding-box-object-detection-and-bounding-boxes-1}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #bounding-box-object-detection-and-bounding-boxes-1}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #bounding-box-object-detection-and-bounding-boxes-1}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #bounding-box-object-detection-and-bounding-boxes-1}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #bounding-box-object-detection-and-bounding-boxes-3}
#@tab mxnet
from mxnet import image
```

我们将加载本节要使用的示例图像。可以看到，图像的左侧是一只狗，右侧是一只猫。
它们是这张图像中的两个主要物体。

```{.python .input #bounding-box-object-detection-and-bounding-boxes-2}
#@tab mxnet
d2l.set_figsize()
img = image.imread('../img/catdog.jpg').asnumpy()
d2l.plt.imshow(img);
```

```{.python .input #bounding-box-object-detection-and-bounding-boxes-2}
#@tab pytorch, tensorflow, jax
d2l.set_figsize()
img = d2l.plt.imread('../img/catdog.jpg')
d2l.plt.imshow(img);
```

## 边界框


在目标检测中，
我们通常使用*边界框*（bounding box）来描述物体的空间位置。
边界框是矩形的，由矩形左上角以及右下角的 $x$ 和 $y$ 坐标确定。
另一种常用的边界框表示方法是边界框中心的 $(x, y)$ 轴坐标
以及框的宽度和高度。

这里我们定义两个函数在这两种表示之间进行转换：
`box_corner_to_center` 将两角表示
转换为中心-宽-高表示，
而 `box_center_to_corner` 则做相反的转换。
输入参数 `boxes` 应当是一个形状为 ($n$, 4) 的二维张量，
其中 $n$ 是边界框的数量。

```{.python .input #bounding-box-bounding-boxes-1}
#@save
def box_corner_to_center(boxes):
    """Convert from (upper-left, lower-right) to (center, width, height)."""
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    w = x2 - x1
    h = y2 - y1
    boxes = d2l.stack((cx, cy, w, h), axis=-1)
    return boxes

#@save
def box_center_to_corner(boxes):
    """Convert from (center, width, height) to (upper-left, lower-right)."""
    cx, cy, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    x1 = cx - 0.5 * w
    y1 = cy - 0.5 * h
    x2 = cx + 0.5 * w
    y2 = cy + 0.5 * h
    boxes = d2l.stack((x1, y1, x2, y2), axis=-1)
    return boxes
```

我们根据坐标信息定义图中狗和猫的边界框。
图像中坐标的原点是图像的左上角，
向右和向下分别是 $x$ 轴和 $y$ 轴的正方向。

```{.python .input #bounding-box-bounding-boxes-2}
# Here `bbox` is the abbreviation for bounding box
dog_bbox, cat_bbox = [60.0, 45.0, 378.0, 516.0], [400.0, 112.0, 655.0, 493.0]
```

我们可以通过连续转换两次来验证这两个
边界框转换函数的正确性。

```{.python .input #bounding-box-bounding-boxes-3}
boxes = d2l.tensor((dog_bbox, cat_bbox))
box_center_to_corner(box_corner_to_center(boxes)) == boxes
```

让我们把边界框画在图像上，看看它们是否准确。
在画图之前，我们先定义一个辅助函数 `bbox_to_rect`。它将边界框表示为 `matplotlib` 包的边界框格式。

```{.python .input #bounding-box-bounding-boxes-4}
#@save
def bbox_to_rect(bbox, color):
    """Convert bounding box to matplotlib format."""
    # Convert the bounding box (upper-left x, upper-left y, lower-right x,
    # lower-right y) format to the matplotlib format: ((upper-left x,
    # upper-left y), width, height)
    return d2l.plt.Rectangle(
        xy=(bbox[0], bbox[1]), width=bbox[2]-bbox[0], height=bbox[3]-bbox[1],
        fill=False, edgecolor=color, linewidth=2)
```

在图像上添加边界框之后，
我们可以看到两个物体的主要轮廓基本都在这两个框内。

```{.python .input #bounding-box-bounding-boxes-5}
fig = d2l.plt.imshow(img)
fig.axes.add_patch(bbox_to_rect(dog_bbox, 'blue'))
fig.axes.add_patch(bbox_to_rect(cat_bbox, 'red'));
```

## 小结

* 目标检测不仅识别图像中所有感兴趣的物体，还识别它们的位置。位置通常用矩形的边界框表示。
* 我们可以在两种常用的边界框表示之间进行转换。

## 练习

1. 找另一张图像，尝试标注一个包含该物体的边界框。比较标注边界框和标注类别：哪个通常更耗时？
1. 为什么 `box_corner_to_center` 和 `box_center_to_corner` 的输入参数 `boxes` 的最内层维度总是 4？
1. 目标检测的数据增强必须将边界框与图像一起变换。设图像的宽度为 $W$，高度为 $H$。
    1. 证明将图像左右翻转会把框 $(x_1, y_1, x_2, y_2)$ 映射为 $(W - x_2, y_1, W - x_1, y_2)$，并且将图像逆时针旋转 90 度会把框映射为宽为 $H$、高为 $W$ 的图像中的 $(y_1, W - x_2, y_2, W - x_1)$。为什么角点必须重新排序？
    1. 对形状为 ($n$, 4) 的张量 `boxes` 实现这两种映射。将它们应用到 `dog_bbox` 和 `cat_bbox` 上，并用 `bbox_to_rect` 把结果分别画在翻转后的图像 `img[:, ::-1]` 和旋转后的图像 `img.transpose(1, 0, 2)[::-1]` 上加以检验。
1. 假设标注者在四个角点坐标 $x_1, y_1, x_2, y_2$ 上各引入一个标准差为 $\sigma$ 像素的独立误差。将 `box_corner_to_center` 写成作用于 $(x_1, y_1, x_2, y_2)^\top$ 的 $4 \times 4$ 矩阵，并用它证明：中心坐标的标准差为 $\sigma/\sqrt{2}$，宽和高的标准差为 $\sqrt{2}\sigma$，且中心与宽、高不相关。对于猫的框并取 $\sigma = 5$ 像素，用一阶近似估计框面积的相对标准差。
1. 轴对齐的框只能粗略地描述发生旋转的物体。证明一个宽为 $a$、高为 $b$ 的矩形物体旋转角度 $\theta \in [0, \pi/2]$ 后，其边界框的宽为 $a\cos\theta + b\sin\theta$，高为 $a\sin\theta + b\cos\theta$。证明框面积中被物体覆盖的比例在 $\theta = \pi/4$ 时最小，此时该比例为 $2ab/(a+b)^2$。对一个细长的物体（例如 $a = 4b$ 的钢笔）计算这一比值：它的框中有多少比例是背景？


:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/369)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/1527)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/1527)
:end_tab:

:begin_tab:`tensorflow`
[Discussions](https://d2l.discourse.group/t/1527)
:end_tab:

<!-- slides -->

::: {.slide title="边界框"}
图像分类回答"图像里有什么"。**目标
检测**回答"图像里有什么*以及在哪里*"——
定位一个或多个物体，同时返回类别标签和
边界框。

**边界框**是一个矩形。两种等价的
参数化方式：

- **角点**：$(x_1, y_1, x_2, y_2)$——左上角和
  右下角。
- **中心**：$(c_x, c_y, w, h)$——中心加上宽和高。

模型预测其中一种；我们需要转换
辅助函数。本节搭建基本的转换工具；后续
章节在其之上构建 SSD 和 R-CNN。
:::

::: {.slide title="一张示例图像"}
一张包含一只狗和一只猫的图像；我们将对两者进行标注：

@bounding-box-object-detection-and-bounding-boxes-1

. . .

@bounding-box-object-detection-and-bounding-boxes-2
:::

::: {.slide title="框格式转换"}
`box_corner_to_center` 和 `box_center_to_corner`——
互为逆函数。之所以有用，是因为某些损失函数
偏好中心坐标，而某些 IoU 代码偏好角点
坐标：

$$
c_x=\frac{x_1+x_2}{2},\quad
c_y=\frac{y_1+y_2}{2},\quad
w=x_2-x_1,\quad h=y_2-y_1.
$$

@-bounding-box-bounding-boxes-1[1-10]
:::

::: {.slide title="框格式转换（续）"}
从中心坐标到角点坐标的逆映射：

@-bounding-box-bounding-boxes-1[13-21]
:::

::: {.slide title="标注图像"}
用手工选取的框标注狗和猫；验证转换是
往返精确的。目视检查能发现最常见的
错误：宽高或 x/y 坐标写反了。

@bounding-box-bounding-boxes-2

. . .

@bounding-box-bounding-boxes-3
:::

::: {.slide title="绘制框"}
一个小辅助函数，用于在 matplotlib
坐标轴上渲染一组 `(x1, y1, x2, y2)` 框。本章将处处
复用它：

@bounding-box-bounding-boxes-4
:::

::: {.slide title="绘制框（续）"}
两个框都画在图像上；它们应当紧凑地框住狗和
猫：

@bounding-box-bounding-boxes-5
:::

::: {.slide title="回顾"}
- 边界框：一个框定物体所在位置的矩形。
- 两种参数化——角点和中心；转换是一个
  4 行的仿射运算。
- 检测的真实标注 = 每个物体一组（类别，框）。
- 此处建立的绘制辅助函数将被本章的锚框
  生成、NMS 可视化和 SSD 演示复用。
:::
