# 目标检测数据集
:label:`sec_object-detection-dataset`

目标检测领域没有 MNIST 和 Fashion-MNIST 那样的小数据集。
为了快速演示目标检测模型，
我们收集并标注了一个小数据集。
首先，我们拍摄了办公室里免费香蕉的照片，
然后经过不同的旋转和尺寸变换，
生成了 1000 张香蕉图像。
接着，我们把每张香蕉图像
放到某张背景图像的随机位置上。
最后，我们为图像中的香蕉标注了边界框（bounding box）。


## 下载数据集

包含所有图像和 csv 标签文件的香蕉检测数据集可以直接从网上下载。

```{.python .input #object-detection-dataset-downloading-the-dataset-1}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #object-detection-dataset-downloading-the-dataset-1}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #object-detection-dataset-downloading-the-dataset-1}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #object-detection-dataset-downloading-the-dataset-1}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #object-detection-dataset-downloading-the-dataset-3}
#@tab mxnet
import os
import pandas as pd
from mxnet import image
```

```{.python .input #object-detection-dataset-downloading-the-dataset-3}
#@tab pytorch
import os
import pandas as pd
import torchvision
```

```{.python .input #object-detection-dataset-downloading-the-dataset-3}
#@tab jax, tensorflow
import os
import pandas as pd
from PIL import Image
```

```{.python .input #object-detection-dataset-downloading-the-dataset-2}
#@save
d2l.DATA_HUB['banana-detection'] = (
    d2l.DATA_URL + 'banana-detection.zip',
    '5de26c8fce5ccdea9f91267273464dc968d20d72')
```

## 读取数据集

下面，我们将通过 `read_data_bananas`
函数读取香蕉检测数据集。
该数据集包含一个 csv 文件，
其中记录了目标类别标签以及
左上角和右下角的真实（ground-truth）边界框坐标。

```{.python .input #object-detection-dataset-reading-the-dataset-1}
#@tab mxnet
#@save
def read_data_bananas(is_train=True):
    """Read the banana detection dataset images and labels."""
    data_dir = d2l.download_extract('banana-detection')
    csv_fname = os.path.join(data_dir, 'bananas_train' if is_train
                             else 'bananas_val', 'label.csv')
    csv_data = pd.read_csv(csv_fname)
    csv_data = csv_data.set_index('img_name')
    images, targets = [], []
    for img_name, target in csv_data.iterrows():
        images.append(image.imread(
            os.path.join(data_dir, 'bananas_train' if is_train else
                         'bananas_val', 'images', f'{img_name}')))
        # Here `target` contains (class, upper-left x, upper-left y,
        # lower-right x, lower-right y), where all the images have the same
        # banana class (index 0)
        targets.append(list(target))
    return images, mnp.expand_dims(mnp.array(targets), 1) / 256
```

```{.python .input #object-detection-dataset-reading-the-dataset-1}
#@tab pytorch
#@save
def read_data_bananas(is_train=True):
    """Read the banana detection dataset images and labels."""
    data_dir = d2l.download_extract('banana-detection')
    csv_fname = os.path.join(data_dir, 'bananas_train' if is_train
                             else 'bananas_val', 'label.csv')
    csv_data = pd.read_csv(csv_fname)
    csv_data = csv_data.set_index('img_name')
    images, targets = [], []
    for img_name, target in csv_data.iterrows():
        images.append(torchvision.io.read_image(
            os.path.join(data_dir, 'bananas_train' if is_train else
                         'bananas_val', 'images', f'{img_name}')))
        # Here `target` contains (class, upper-left x, upper-left y,
        # lower-right x, lower-right y), where all the images have the same
        # banana class (index 0)
        targets.append(list(target))
    return images, torch.tensor(targets).unsqueeze(1) / 256
```

```{.python .input #object-detection-dataset-reading-the-dataset-1}
#@tab jax
#@save
def read_data_bananas(is_train=True):
    """Read the banana detection dataset images and labels."""
    from PIL import Image
    data_dir = d2l.download_extract('banana-detection')
    csv_fname = os.path.join(data_dir, 'bananas_train' if is_train
                             else 'bananas_val', 'label.csv')
    csv_data = pd.read_csv(csv_fname)
    csv_data = csv_data.set_index('img_name')
    images, targets = [], []
    for img_name, target in csv_data.iterrows():
        img = Image.open(
            os.path.join(data_dir, 'bananas_train' if is_train else
                         'bananas_val', 'images', f'{img_name}'))
        images.append(jnp.array(img).transpose(2, 0, 1))
        # Here `target` contains (class, upper-left x, upper-left y,
        # lower-right x, lower-right y), where all the images have the same
        # banana class (index 0)
        targets.append(list(target))
    return images, jnp.expand_dims(jnp.array(targets), axis=1) / 256
```

```{.python .input #object-detection-dataset-reading-the-dataset-1}
#@tab tensorflow
#@save
def read_data_bananas(is_train=True):
    """Read the banana detection dataset images and labels."""
    from PIL import Image
    data_dir = d2l.download_extract('banana-detection')
    csv_fname = os.path.join(data_dir, 'bananas_train' if is_train
                             else 'bananas_val', 'label.csv')
    csv_data = pd.read_csv(csv_fname)
    csv_data = csv_data.set_index('img_name')
    images, targets = [], []
    for img_name, target in csv_data.iterrows():
        img = Image.open(
            os.path.join(data_dir, 'bananas_train' if is_train else
                         'bananas_val', 'images', f'{img_name}'))
        images.append(tf.constant(np.array(img), dtype=tf.float32))
        # Here `target` contains (class, upper-left x, upper-left y,
        # lower-right x, lower-right y), where all the images have the same
        # banana class (index 0)
        targets.append(list(target))
    return images, tf.expand_dims(tf.constant(targets, dtype=tf.float32),
                                  axis=1) / 256
```

通过 `read_data_bananas` 函数读取图像和标签之后，
下面的 `BananasDataset` 类
允许我们创建一个自定义数据集类，
用于加载香蕉检测数据集。

```{.python .input #object-detection-dataset-reading-the-dataset-2}
#@tab mxnet
#@save
class BananasDataset(gluon.data.Dataset):
    """A customized dataset to load the banana detection dataset."""
    def __init__(self, is_train):
        self.features, self.labels = read_data_bananas(is_train)
        print('read ' + str(len(self.features)) + (f' training examples' if
              is_train else f' validation examples'))

    def __getitem__(self, idx):
        return (self.features[idx].astype('float32').transpose(2, 0, 1),
                self.labels[idx])

    def __len__(self):
        return len(self.features)
```

```{.python .input #object-detection-dataset-reading-the-dataset-2}
#@tab pytorch
#@save
class BananasDataset(torch.utils.data.Dataset):
    """A customized dataset to load the banana detection dataset."""
    def __init__(self, is_train):
        self.features, self.labels = read_data_bananas(is_train)
        print('read ' + str(len(self.features)) + (f' training examples' if
              is_train else f' validation examples'))

    def __getitem__(self, idx):
        return (self.features[idx].float(), self.labels[idx])

    def __len__(self):
        return len(self.features)
```

```{.python .input #object-detection-dataset-reading-the-dataset-2}
#@tab jax
#@save
class BananasDataset:
    """A customized dataset to load the banana detection dataset."""
    def __init__(self, is_train):
        self.features, self.labels = read_data_bananas(is_train)
        print('read ' + str(len(self.features)) + (f' training examples' if
              is_train else f' validation examples'))

    def __getitem__(self, idx):
        return (self.features[idx].astype(jnp.float32), self.labels[idx])

    def __len__(self):
        return len(self.features)
```

```{.python .input #object-detection-dataset-reading-the-dataset-2}
#@tab tensorflow
#@save
class BananasDataset:
    """A customized dataset to load the banana detection dataset."""
    def __init__(self, is_train):
        self.features, self.labels = read_data_bananas(is_train)
        print('read ' + str(len(self.features)) + (f' training examples' if
              is_train else f' validation examples'))

    def __getitem__(self, idx):
        return (self.features[idx], self.labels[idx])

    def __len__(self):
        return len(self.features)
```

最后，我们定义
`load_data_bananas` 函数，
它返回训练集和测试集的两个数据迭代器实例。
对于测试数据集，
无需以随机顺序读取。

```{.python .input #object-detection-dataset-reading-the-dataset-3}
#@tab mxnet
#@save
def load_data_bananas(batch_size):
    """Load the banana detection dataset."""
    train_iter = gluon.data.DataLoader(BananasDataset(is_train=True),
                                       batch_size, shuffle=True)
    val_iter = gluon.data.DataLoader(BananasDataset(is_train=False),
                                     batch_size)
    return train_iter, val_iter
```

```{.python .input #object-detection-dataset-reading-the-dataset-3}
#@tab pytorch
#@save
def load_data_bananas(batch_size):
    """Load the banana detection dataset."""
    train_iter = torch.utils.data.DataLoader(BananasDataset(is_train=True),
                                             batch_size, shuffle=True)
    val_iter = torch.utils.data.DataLoader(BananasDataset(is_train=False),
                                           batch_size)
    return train_iter, val_iter
```

```{.python .input #object-detection-dataset-reading-the-dataset-3}
#@tab jax
#@save
def load_data_bananas(batch_size):
    """Load the banana detection dataset."""
    train_dataset = BananasDataset(is_train=True)
    val_dataset = BananasDataset(is_train=False)
    train_iter = d2l.ArrayDataLoader(
        jnp.stack(train_dataset.features), train_dataset.labels,
        batch_size=batch_size, shuffle=True)
    val_iter = d2l.ArrayDataLoader(
        jnp.stack(val_dataset.features), val_dataset.labels,
        batch_size=batch_size)
    return train_iter, val_iter
```

```{.python .input #object-detection-dataset-reading-the-dataset-3}
#@tab tensorflow
#@save
def load_data_bananas(batch_size):
    """Load the banana detection dataset."""
    train_dataset = BananasDataset(is_train=True)
    val_dataset = BananasDataset(is_train=False)
    # Stack images: result shape is (N, H, W, C) — NHWC for TF
    train_images = tf.stack(train_dataset.features)
    val_images = tf.stack(val_dataset.features)
    train_iter = tf.data.Dataset.from_tensor_slices(
        (train_images, train_dataset.labels))
    # `drop_remainder=True` keeps every training minibatch the same
    # shape so the SSD `train_step` (`@tf.function`-wrapped at the call
    # site in :numref:`sec_ssd`) traces once per epoch shape instead of
    # retracing for the smaller last batch.
    train_iter = train_iter.shuffle(len(train_dataset.features)).batch(
        batch_size, drop_remainder=True).prefetch(tf.data.AUTOTUNE)
    val_iter = tf.data.Dataset.from_tensor_slices(
        (val_images, val_dataset.labels))
    val_iter = val_iter.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return train_iter, val_iter
```

让我们读取一个小批量，并打印这个小批量中
图像和标签的形状。
图像小批量的形状看起来很眼熟：
它与之前图像分类任务中的形状相同。
标签小批量的形状是
(批量大小, $m$, 5)，
其中 $m$ 是数据集中任意图像所含边界框的最大可能数量。

:begin_tab:`mxnet`
图像小批量的形状为（批量大小, 通道数, 高度, 宽度）。
:end_tab:

:begin_tab:`pytorch`
图像小批量的形状为（批量大小, 通道数, 高度, 宽度）。
:end_tab:

:begin_tab:`jax`
图像小批量的形状为（批量大小, 通道数, 高度, 宽度）。
:end_tab:

:begin_tab:`tensorflow`
TensorFlow 采用通道在后的布局，因此图像小批量的形状为（批量大小, 高度, 宽度, 通道数）。
:end_tab:

虽然以小批量方式计算效率更高，
但它要求所有图像样本包含相同数量的边界框，
才能通过拼接组成一个小批量。
一般而言，
图像可能拥有数量各不相同的边界框；
因此，
边界框数量少于 $m$ 的图像
将以非法边界框填充，
直至达到 $m$ 个。
此后，
每个边界框的标签由一个长度为 5 的数组表示。
数组中的第一个元素是边界框中目标的类别，
其中 -1 表示用于填充的非法边界框。
数组的其余四个元素是
边界框左上角和右下角的
($x$, $y$) 坐标值
（取值范围在 0 到 1 之间）。
对于香蕉数据集而言，
由于每张图像上只有一个边界框，
所以 $m=1$。

```{.python .input #object-detection-dataset-reading-the-dataset-4}
batch_size, edge_size = 32, 256
train_iter, _ = load_data_bananas(batch_size)
batch = next(iter(train_iter))
batch[0].shape, batch[1].shape
```

## 演示

让我们展示十张带有标注真实边界框的图像。
可以看到，这些图像中香蕉的旋转、大小和位置各不相同。
当然，这只是一个简单的人工数据集。
实践中，真实世界的数据集通常要复杂得多。

```{.python .input #object-detection-dataset-demonstration}
#@tab mxnet
imgs = (batch[0][:10].transpose(0, 2, 3, 1)) / 255
axes = d2l.show_images(imgs, 2, 5, scale=2)
for ax, label in zip(axes, batch[1][:10]):
    d2l.show_bboxes(ax, [label[0][1:5] * edge_size], colors=['w'])
```

```{.python .input #object-detection-dataset-demonstration}
#@tab pytorch
imgs = (batch[0][:10].permute(0, 2, 3, 1)) / 255
axes = d2l.show_images(imgs, 2, 5, scale=2)
for ax, label in zip(axes, batch[1][:10]):
    d2l.show_bboxes(ax, [label[0][1:5] * edge_size], colors=['w'])
```

```{.python .input #object-detection-dataset-demonstration}
#@tab jax
imgs = jnp.transpose(batch[0][:10], (0, 2, 3, 1)) / 255
axes = d2l.show_images(imgs, 2, 5, scale=2)
for ax, label in zip(axes, np.array(batch[1][:10])):
    d2l.show_bboxes(ax, [label[0][1:5] * edge_size], colors=['w'])
```

```{.python .input #object-detection-dataset-demonstration}
#@tab tensorflow
# Images are already NHWC (H, W, C) in TF; normalize to [0, 1]
imgs = batch[0][:10] / 255
axes = d2l.show_images(imgs, 2, 5, scale=2)
for ax, label in zip(axes, batch[1][:10]):
    d2l.show_bboxes(ax, [label[0][1:5] * edge_size], colors=['w'])
```

## 小结

* 我们收集的香蕉检测数据集可用于演示目标检测模型。
* 目标检测的数据加载与图像分类类似。但不同的是，目标检测的标签还包含真实边界框的信息，而这是图像分类中所没有的。


## 练习

1. 展示香蕉检测数据集中其他带有真实边界框的图像。它们在边界框和目标方面有何差异？
1. 假设我们想对目标检测应用数据增强，例如随机裁剪。它与图像分类中的数据增强有何不同？提示：如果裁剪出的图像只包含目标的一小部分会怎样？
1. 计算 `read_data_bananas` 返回的每个训练边界框的宽度、高度、长宽比（宽度除以高度）和面积，单位为图像尺寸。绘制它们的直方图并报告每个量的最小值、中位数和最大值。然后在 $4 \times 4$、$8 \times 8$、$16 \times 16$ 和 $32 \times 32$ 大小的特征图上，用 `d2l.multibox_prior` 每个位置生成一个锚框（尺寸 0.2，比例 1），并用 `d2l.box_iou` 报告每个特征图上最佳锚框的 IoU 至少为 0.5 的训练边界框比例。能覆盖至少 99% 边界框的最粗糙特征图是哪一个？在 $8 \times 8$ 特征图上，与将网格步长减半相比，添加你自选的尺寸和比例能把该比例提高多少？
1. 为香蕉数据集实现第 2 题中的随机裁剪：从每张 $256 \times 256$ 的训练图像中裁剪一个随机的 $192 \times 192$ 窗口，将窗口调整回 $256 \times 256$，并相应地平移、裁剪和缩放边界框标签。绘制几张增强后的图像及其边界框以检查标签。报告香蕉面积不足一半仍留在窗口内的训练图像比例。对这样的图像，你会给出什么标签？
1. 边界框数量少于 $m$ 的图像会用类别为 $-1$ 的非法边界框填充。查看 :numref:`sec_anchor` 中 `multibox_target` 的实现对这样的边界框做了什么：在 :numref:`subsec_labeling-anchor-boxes` 示例的狗和猫标签后追加一行 `[-1, 0, 0, 0, 0]`，比较追加前后返回的类别标签、掩码和偏移量。
    1. `assign_anchor_to_bbox` 中的循环将哪个锚框分配给填充边界框，为什么是那一个？
    1. 该锚框会得到什么类别标签、掩码和偏移量标签，它们会如何影响基于这些标签训练的检测器的损失？
    1. 修改 `multibox_target` 使其忽略填充边界框，并验证其输出此时与未填充的情况一致。

:begin_tab:`mxnet`
[讨论区](https://d2l.discourse.group/t/372)
:end_tab:

:begin_tab:`pytorch`
[讨论区](https://d2l.discourse.group/t/1608)
:end_tab:

:begin_tab:`jax`
[讨论区](https://d2l.discourse.group/t/1608)
:end_tab:

:begin_tab:`tensorflow`
[讨论区](https://d2l.discourse.group/t/1608)
:end_tab:

<!-- slides -->

::: {.slide title="检测数据集"}
经典的检测基准数据集（PASCAL VOC、COCO）都
很庞大——对教学演示来说太大了。因此本节
使用**香蕉检测数据集**：1000 张图像，每张
图像一个香蕉，固定尺寸，三个随机参数
（位置、尺度、旋转）。

重点不在于提升检测精度，而在于走一遍
每个检测器都需要的数据处理流程：

- 读取图像以及每张图像的 $(class, x_1, y_1, x_2, y_2)$ 列表。
- 将每张图像的标签列表填充到固定长度，
  以便放入张量。
- 产出 `(images, labels)` 小批量。标签形状为
  `(batch, max_objects, 5)`。
:::

::: {.slide title="下载"}
这个微小的香蕉数据集刻意保持简单：一个类别、
每张图像一个目标、边界框坐标已归一化。
这样在 SSD 加入锚框匹配之前，加载器
一目了然。

@object-detection-dataset-downloading-the-dataset-1

. . .

@object-detection-dataset-downloading-the-dataset-2
:::

::: {.slide title="读取数据集"}
读取所有图像，解析 CSV 风格的标注文件，
返回对齐的图像数组与标签张量：

@object-detection-dataset-reading-the-dataset-1
:::

::: {.slide title="自定义 Dataset 类"}
将加载器封装进框架的数据集抽象中，
从而得到标准的批量加载器：

@object-detection-dataset-reading-the-dataset-2
:::

::: {.slide title="训练 + 验证加载器"}
`load_data_bananas` 将两个数据划分都封装进
框架的批量加载器中：

@object-detection-dataset-reading-the-dataset-3
:::

::: {.slide title="训练 + 验证加载器（续）"}
小批量形状的检查应当能说明为什么检测标签
需要一个额外的目标维度：图像采用框架
惯常的布局，而标签的形状是
`(batch, max_objects, 5)`。

@object-detection-dataset-reading-the-dataset-4
:::

::: {.slide title="带标注的一个批量"}
每个标签行是 `(class, x1, y1, x2, y2)`，角点坐标
已归一化。在该数据集中 `max_objects = 1`，但
同样的布局通过填充即可支持可变的目标数量。

@object-detection-dataset-demonstration
:::

::: {.slide title="回顾"}
- 检测小批量 = 图像 + 每张图像可变长度的
  $(class, x_1, y_1, x_2, y_2)$ 列表。
- 标准做法：将每个列表填充到固定的 `max_objects`，
  以 $-1$ 类别表示忽略。
- 这里学到的数据处理流程会被 SSD 复用；真实数据集
  （COCO、OpenImages）只是类别更多、
  每张图像的目标更多而已。
:::
