# 语义分割和数据集
:label:`sec_semantic_segmentation`

在 :numref:`sec_bbox`--:numref:`sec_rcnn` 中讨论目标检测任务时，
我们使用矩形边界框来标注和预测图像中的物体。
本节将讨论*语义分割*（semantic segmentation）问题，
它关注如何将图像划分成属于不同语义类别的区域。
与目标检测不同，
语义分割在像素层面识别和理解图像中的内容：
它对语义区域的标注和预测都是在像素层面进行的。
:numref:`fig_segmentation` 展示了语义分割中
图像里狗、猫和背景的标签。
与目标检测相比，
语义分割中标注的像素级边界显然更加细粒度。


![语义分割中图像里狗、猫和背景的标签。](../img/segmentation.svg)
:label:`fig_segmentation`


## 图像分割与实例分割

计算机视觉领域还有两个与语义分割相似的重要任务，
即图像分割（image segmentation）和实例分割（instance segmentation）。
下面我们简要区分它们与语义分割。

* *图像分割*将图像划分为若干组成区域。这类问题的方法通常利用图像中像素之间的相关性。它在训练时不需要关于图像像素的标签信息，也无法保证预测时分割出的区域具有我们希望得到的语义。以 :numref:`fig_segmentation` 中的图像作为输入，图像分割可能会把狗分成两个区域：一个覆盖主要是黑色的嘴巴和眼睛，另一个覆盖主要是黄色的身体其余部分。
* *实例分割*也称为*同时检测与分割*（simultaneous detection and segmentation）。它研究如何识别图像中每个物体实例的像素级区域。与语义分割不同，实例分割不仅需要区分语义，还要区分不同的物体实例。例如，如果图像中有两只狗，实例分割需要区分某个像素属于这两只狗中的哪一只。



## Pascal VOC2012 语义分割数据集

最重要的语义分割数据集之一是
[Pascal VOC2012](http://host.robots.ox.ac.uk/pascal/VOC/voc2012/)。
接下来，
我们将深入了解这个数据集。

```{.python .input #semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-1}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-1}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-1}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-1}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-8}
#@tab mxnet
import os
from mxnet import image
```

```{.python .input #semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-8}
#@tab pytorch
import os
import torchvision
```

```{.python .input #semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-8}
#@tab jax, tensorflow
import os
```

该数据集的 tar 文件约为 2 GB，
因此下载可能需要一些时间。
解压后的数据集位于 `../data/VOCdevkit/VOC2012`。

```{.python .input #semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-2}
#@save
d2l.DATA_HUB['voc2012'] = (d2l.DATA_URL + 'VOCtrainval_11-May-2012.tar',
                           '4e443f8a2eca6b1dac8a6c57641b67dd40621a49')

voc_dir = d2l.download_extract('voc2012', 'VOCdevkit/VOC2012')
```

进入路径 `../data/VOCdevkit/VOC2012` 之后，
我们可以看到数据集的不同组成部分。
`ImageSets/Segmentation` 路径包含指定训练集和测试集样本的文本文件，
而 `JPEGImages` 和 `SegmentationClass` 路径
分别存储每个样本的输入图像和标签。
这里的标签也是图像格式，
其尺寸与被标注的输入图像相同。
此外，
任何标签图像中颜色相同的像素都属于同一个语义类别。
下面定义 `read_voc_images` 函数，将所有的输入图像和标签读入内存。

```{.python .input #semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-3}
#@tab mxnet
#@save
def read_voc_images(voc_dir, is_train=True):
    """Read all VOC feature and label images."""
    txt_fname = os.path.join(voc_dir, 'ImageSets', 'Segmentation',
                             'train.txt' if is_train else 'val.txt')
    with open(txt_fname, 'r') as f:
        images = f.read().split()
    features, labels = [], []
    for i, fname in enumerate(images):
        features.append(image.imread(os.path.join(
            voc_dir, 'JPEGImages', f'{fname}.jpg')))
        labels.append(image.imread(os.path.join(
            voc_dir, 'SegmentationClass', f'{fname}.png')))
    return features, labels

train_features, train_labels = read_voc_images(voc_dir, True)
```

```{.python .input #semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-3}
#@tab pytorch
#@save
def read_voc_images(voc_dir, is_train=True):
    """Read all VOC feature and label images."""
    txt_fname = os.path.join(voc_dir, 'ImageSets', 'Segmentation',
                             'train.txt' if is_train else 'val.txt')
    mode = torchvision.io.image.ImageReadMode.RGB
    with open(txt_fname, 'r') as f:
        images = f.read().split()
    features, labels = [], []
    for i, fname in enumerate(images):
        features.append(torchvision.io.read_image(os.path.join(
            voc_dir, 'JPEGImages', f'{fname}.jpg')))
        labels.append(torchvision.io.read_image(os.path.join(
            voc_dir, 'SegmentationClass' ,f'{fname}.png'), mode))
    return features, labels

train_features, train_labels = read_voc_images(voc_dir, True)
```

```{.python .input #semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-3}
#@tab jax
#@save
def read_voc_images(voc_dir, is_train=True):
    """Read all VOC feature and label images."""
    from PIL import Image
    txt_fname = os.path.join(voc_dir, 'ImageSets', 'Segmentation',
                             'train.txt' if is_train else 'val.txt')
    with open(txt_fname, 'r') as f:
        images = f.read().split()
    features, labels = [], []
    for i, fname in enumerate(images):
        features.append(np.array(Image.open(os.path.join(
            voc_dir, 'JPEGImages', f'{fname}.jpg'))))
        labels.append(np.array(Image.open(os.path.join(
            voc_dir, 'SegmentationClass', f'{fname}.png')).convert('RGB')))
    return features, labels

train_features, train_labels = read_voc_images(voc_dir, True)
```

```{.python .input #semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-3}
#@tab tensorflow
#@save
def read_voc_images(voc_dir, is_train=True):
    """Read all VOC feature and label images."""
    from PIL import Image
    txt_fname = os.path.join(voc_dir, 'ImageSets', 'Segmentation',
                             'train.txt' if is_train else 'val.txt')
    with open(txt_fname, 'r') as f:
        images = f.read().split()
    features, labels = [], []
    for i, fname in enumerate(images):
        features.append(np.array(Image.open(os.path.join(
            voc_dir, 'JPEGImages', f'{fname}.jpg'))))
        labels.append(np.array(Image.open(os.path.join(
            voc_dir, 'SegmentationClass', f'{fname}.png')).convert('RGB')))
    return features, labels

train_features, train_labels = read_voc_images(voc_dir, True)
```

我们绘制前五张输入图像及其标签。
在标签图像中，白色和黑色分别代表边界和背景，
而其他颜色则对应不同的类别。

```{.python .input #semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-4}
#@tab mxnet
n = 5
imgs = train_features[:n] + train_labels[:n]
d2l.show_images(imgs, 2, n);
```

```{.python .input #semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-4}
#@tab pytorch
n = 5
imgs = train_features[:n] + train_labels[:n]
imgs = [img.permute(1,2,0) for img in imgs]
d2l.show_images(imgs, 2, n);
```

```{.python .input #semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-4}
#@tab jax
n = 5
imgs = train_features[:n] + train_labels[:n]
d2l.show_images(imgs, 2, n);
```

```{.python .input #semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-4}
#@tab tensorflow
n = 5
imgs = train_features[:n] + train_labels[:n]
d2l.show_images(imgs, 2, n);
```

接下来，我们枚举该数据集中
所有标签的 RGB 颜色值和类别名称。

```{.python .input #semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-5}
#@save
VOC_COLORMAP = [[0, 0, 0], [128, 0, 0], [0, 128, 0], [128, 128, 0],
                [0, 0, 128], [128, 0, 128], [0, 128, 128], [128, 128, 128],
                [64, 0, 0], [192, 0, 0], [64, 128, 0], [192, 128, 0],
                [64, 0, 128], [192, 0, 128], [64, 128, 128], [192, 128, 128],
                [0, 64, 0], [128, 64, 0], [0, 192, 0], [128, 192, 0],
                [0, 64, 128]]

#@save
VOC_CLASSES = ['background', 'aeroplane', 'bicycle', 'bird', 'boat',
               'bottle', 'bus', 'car', 'cat', 'chair', 'cow',
               'diningtable', 'dog', 'horse', 'motorbike', 'person',
               'potted plant', 'sheep', 'sofa', 'train', 'tv/monitor']
```

利用上面定义的两个常量，
我们可以方便地
查找标签中每个像素的类别索引。
我们定义 `voc_colormap2label` 函数
来构建从上述 RGB 颜色值到类别索引的映射，
并定义 `voc_label_indices` 函数
将任意 RGB 值映射到其在 Pascal VOC2012 数据集中的类别索引。

```{.python .input #semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-6}
#@tab mxnet
#@save
def voc_colormap2label():
    """Build the mapping from RGB to class indices for VOC labels."""
    colormap2label = mnp.zeros(256 ** 3)
    for i, colormap in enumerate(VOC_COLORMAP):
        colormap2label[
            (colormap[0] * 256 + colormap[1]) * 256 + colormap[2]] = i
    return colormap2label

#@save
def voc_label_indices(colormap, colormap2label):
    """Map any RGB values in VOC labels to their class indices."""
    colormap = colormap.astype(mnp.int32)
    idx = ((colormap[:, :, 0] * 256 + colormap[:, :, 1]) * 256
           + colormap[:, :, 2])
    return colormap2label[idx]
```

```{.python .input #semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-6}
#@tab pytorch
#@save
def voc_colormap2label():
    """Build the mapping from RGB to class indices for VOC labels."""
    colormap2label = torch.zeros(256 ** 3, dtype=torch.long)
    for i, colormap in enumerate(VOC_COLORMAP):
        colormap2label[
            (colormap[0] * 256 + colormap[1]) * 256 + colormap[2]] = i
    return colormap2label

#@save
def voc_label_indices(colormap, colormap2label):
    """Map any RGB values in VOC labels to their class indices."""
    colormap = colormap.permute(1, 2, 0).numpy().astype('int32')
    idx = ((colormap[:, :, 0] * 256 + colormap[:, :, 1]) * 256
           + colormap[:, :, 2])
    return colormap2label[idx]
```

```{.python .input #semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-6}
#@tab jax
#@save
def voc_colormap2label():
    """Build the mapping from RGB to class indices for VOC labels."""
    colormap2label = np.zeros(256 ** 3, dtype=np.int32)
    for i, colormap in enumerate(VOC_COLORMAP):
        colormap2label[
            (colormap[0] * 256 + colormap[1]) * 256 + colormap[2]] = i
    return colormap2label

#@save
def voc_label_indices(colormap, colormap2label):
    """Map any RGB values in VOC labels to their class indices."""
    colormap = colormap.astype(np.int32)
    idx = ((colormap[:, :, 0] * 256 + colormap[:, :, 1]) * 256
           + colormap[:, :, 2])
    return colormap2label[idx]
```

```{.python .input #semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-6}
#@tab tensorflow
#@save
def voc_colormap2label():
    """Build the mapping from RGB to class indices for VOC labels."""
    colormap2label = np.zeros(256 ** 3, dtype=np.int32)
    for i, colormap in enumerate(VOC_COLORMAP):
        colormap2label[
            (colormap[0] * 256 + colormap[1]) * 256 + colormap[2]] = i
    return colormap2label

#@save
def voc_label_indices(colormap, colormap2label):
    """Map any RGB values in VOC labels to their class indices."""
    colormap = colormap.astype(np.int32)
    idx = ((colormap[:, :, 0] * 256 + colormap[:, :, 1]) * 256
           + colormap[:, :, 2])
    return colormap2label[idx]
```

例如，在第一张样本图像中，
飞机前部的类别索引为 1，
而背景的索引为 0。

```{.python .input #semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-7}
y = voc_label_indices(train_labels[0], voc_colormap2label())
y[105:115, 130:140], VOC_CLASSES[1]
```

### 数据预处理

在之前的实验（如 :numref:`sec_alexnet`--:numref:`sec_googlenet`）中，
图像会被重新缩放
以符合模型要求的输入形状。
然而，在语义分割中，
这样做
需要将预测的像素类别重新缩放回输入图像的原始形状。
这种缩放可能不够精确，
尤其是对于类别不同的分割区域。为了避免这一问题，
我们选择将图像裁剪成*固定*形状，而不是重新缩放。具体来说，我们利用图像增强中的随机裁剪，
对输入图像和标签裁剪出相同区域。

```{.python .input #semantic-segmentation-and-dataset-data-preprocessing-1}
#@tab mxnet
#@save
def voc_rand_crop(feature, label, height, width):
    """Randomly crop both feature and label images."""
    feature, rect = image.random_crop(feature, (width, height))
    label = image.fixed_crop(label, *rect)
    return feature, label
```

```{.python .input #semantic-segmentation-and-dataset-data-preprocessing-1}
#@tab pytorch
#@save
def voc_rand_crop(feature, label, height, width):
    """Randomly crop both feature and label images."""
    rect = torchvision.transforms.RandomCrop.get_params(
        feature, (height, width))
    feature = torchvision.transforms.functional.crop(feature, *rect)
    label = torchvision.transforms.functional.crop(label, *rect)
    return feature, label
```

```{.python .input #semantic-segmentation-and-dataset-data-preprocessing-1}
#@tab jax
#@save
def voc_rand_crop(feature, label, height, width):
    """Randomly crop both feature and label images."""
    # feature and label are HWC numpy arrays
    h, w = feature.shape[0], feature.shape[1]
    top = np.random.randint(0, h - height + 1)
    left = np.random.randint(0, w - width + 1)
    feature = feature[top:top+height, left:left+width, :]
    label = label[top:top+height, left:left+width, :]
    return feature, label
```

```{.python .input #semantic-segmentation-and-dataset-data-preprocessing-1}
#@tab tensorflow
#@save
def voc_rand_crop(feature, label, height, width):
    """Randomly crop both feature and label images."""
    # Use NumPy for the random crop so this is safe to run from worker
    # threads (tf.image.random_crop holds graph-side state that breaks
    # under tf.data parallel py_function calls).
    H, W = feature.shape[0], feature.shape[1]
    top = int(np.random.randint(0, H - height + 1))
    left = int(np.random.randint(0, W - width + 1))
    feat = feature[top:top + height, left:left + width, :]
    lab = label[top:top + height, left:left + width, :]
    return feat, lab
```

```{.python .input #semantic-segmentation-and-dataset-data-preprocessing-2}
#@tab mxnet
imgs = []
for _ in range(n):
    imgs += voc_rand_crop(train_features[0], train_labels[0], 200, 300)
d2l.show_images(imgs[::2] + imgs[1::2], 2, n);
```

```{.python .input #semantic-segmentation-and-dataset-data-preprocessing-2}
#@tab pytorch
imgs = []
for _ in range(n):
    imgs += voc_rand_crop(train_features[0], train_labels[0], 200, 300)

imgs = [img.permute(1, 2, 0) for img in imgs]
d2l.show_images(imgs[::2] + imgs[1::2], 2, n);
```

```{.python .input #semantic-segmentation-and-dataset-data-preprocessing-2}
#@tab jax
imgs = []
for _ in range(n):
    imgs += voc_rand_crop(train_features[0], train_labels[0], 200, 300)
d2l.show_images(imgs[::2] + imgs[1::2], 2, n);
```

```{.python .input #semantic-segmentation-and-dataset-data-preprocessing-2}
#@tab tensorflow
imgs = []
for _ in range(n):
    imgs += voc_rand_crop(train_features[0], train_labels[0], 200, 300)
d2l.show_images(imgs[::2] + imgs[1::2], 2, n);
```

### 自定义语义分割数据集类

我们通过继承高级 API 提供的 `Dataset` 类，定义一个自定义的语义分割数据集类 `VOCSegDataset`。
通过实现 `__getitem__` 函数，
我们可以任意访问数据集中索引为 `idx` 的输入图像以及该图像中每个像素的类别索引。
由于数据集中有些图像的尺寸
小于随机裁剪的输出尺寸，
这些样本会被自定义的 `filter` 函数过滤掉。
此外，我们还
定义了 `normalize_image` 函数
对输入图像的三个 RGB 通道的值进行标准化。

```{.python .input #semantic-segmentation-and-dataset-custom-semantic-segmentation-dataset-class}
#@tab mxnet
#@save
class VOCSegDataset(gluon.data.Dataset):
    """A customized dataset to load the VOC dataset."""
    def __init__(self, is_train, crop_size, voc_dir):
        self.rgb_mean = mnp.array([0.485, 0.456, 0.406])
        self.rgb_std = mnp.array([0.229, 0.224, 0.225])
        self.crop_size = crop_size
        features, labels = read_voc_images(voc_dir, is_train=is_train)
        self.features = [self.normalize_image(feature)
                         for feature in self.filter(features)]
        self.labels = self.filter(labels)
        self.colormap2label = voc_colormap2label()
        print('read ' + str(len(self.features)) + ' examples')

    def normalize_image(self, img):
        return (img.astype('float32') / 255 - self.rgb_mean) / self.rgb_std

    def filter(self, imgs):
        return [img for img in imgs if (
            img.shape[0] >= self.crop_size[0] and
            img.shape[1] >= self.crop_size[1])]

    def __getitem__(self, idx):
        feature, label = voc_rand_crop(self.features[idx], self.labels[idx],
                                       *self.crop_size)
        return (feature.transpose(2, 0, 1),
                voc_label_indices(label, self.colormap2label))

    def __len__(self):
        return len(self.features)
```

```{.python .input #semantic-segmentation-and-dataset-custom-semantic-segmentation-dataset-class}
#@tab pytorch
#@save
class VOCSegDataset(torch.utils.data.Dataset):
    """A customized dataset to load the VOC dataset."""

    def __init__(self, is_train, crop_size, voc_dir):
        self.transform = torchvision.transforms.Normalize(
            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        self.crop_size = crop_size
        features, labels = read_voc_images(voc_dir, is_train=is_train)
        self.features = [self.normalize_image(feature)
                         for feature in self.filter(features)]
        self.labels = self.filter(labels)
        self.colormap2label = voc_colormap2label()
        print('read ' + str(len(self.features)) + ' examples')

    def normalize_image(self, img):
        return self.transform(img.float() / 255)

    def filter(self, imgs):
        return [img for img in imgs if (
            img.shape[1] >= self.crop_size[0] and
            img.shape[2] >= self.crop_size[1])]

    def __getitem__(self, idx):
        feature, label = voc_rand_crop(self.features[idx], self.labels[idx],
                                       *self.crop_size)
        return (feature, voc_label_indices(label, self.colormap2label))

    def __len__(self):
        return len(self.features)
```

```{.python .input #semantic-segmentation-and-dataset-custom-semantic-segmentation-dataset-class}
#@tab jax
#@save
class VOCSegDataset:
    """A customized dataset to load the VOC dataset."""

    def __init__(self, is_train, crop_size, voc_dir):
        self.rgb_mean = np.array([0.485, 0.456, 0.406])
        self.rgb_std = np.array([0.229, 0.224, 0.225])
        self.crop_size = crop_size
        features, labels = read_voc_images(voc_dir, is_train=is_train)
        self.features = [self.normalize_image(feature)
                         for feature in self.filter(features)]
        self.labels = self.filter(labels)
        self.colormap2label = voc_colormap2label()
        print('read ' + str(len(self.features)) + ' examples')

    def normalize_image(self, img):
        return (img.astype(np.float32) / 255 - self.rgb_mean) / self.rgb_std

    def filter(self, imgs):
        return [img for img in imgs if (
            img.shape[0] >= self.crop_size[0] and
            img.shape[1] >= self.crop_size[1])]

    def __getitem__(self, idx):
        feature, label = voc_rand_crop(self.features[idx], self.labels[idx],
                                       *self.crop_size)
        return (jnp.array(feature.transpose(2, 0, 1)),
                jnp.array(voc_label_indices(label, self.colormap2label)))

    def __len__(self):
        return len(self.features)
```

```{.python .input #semantic-segmentation-and-dataset-custom-semantic-segmentation-dataset-class}
#@tab tensorflow
#@save
class VOCSegDataset:
    """A customized dataset to load the VOC dataset."""

    def __init__(self, is_train, crop_size, voc_dir):
        self.rgb_mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.rgb_std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        self.crop_size = crop_size
        features, labels = read_voc_images(voc_dir, is_train=is_train)
        self.features = [self.normalize_image(feature)
                         for feature in self.filter(features)]
        self.labels = self.filter(labels)
        self.colormap2label = voc_colormap2label()
        print('read ' + str(len(self.features)) + ' examples')

    def normalize_image(self, img):
        return (img.astype(np.float32) / 255 - self.rgb_mean) / self.rgb_std

    def filter(self, imgs):
        return [img for img in imgs if (
            img.shape[0] >= self.crop_size[0] and
            img.shape[1] >= self.crop_size[1])]

    def __getitem__(self, idx):
        feature, label = voc_rand_crop(self.features[idx], self.labels[idx],
                                       *self.crop_size)
        # feature: HWC float32; label: HWC uint8 RGB -> class indices HW int32
        label_idx = voc_label_indices(label, self.colormap2label)
        return (feature.astype(np.float32),
                label_idx.astype(np.int32))

    def __len__(self):
        return len(self.features)
```

### 读取数据集

我们使用自定义的 `VOCSegDataset` 类
分别创建训练集和测试集的实例。
假设我们
指定随机裁剪得到的输出图像形状为 $320\times 480$。
接下来我们可以查看训练集和测试集
中保留的样本数量。

```{.python .input #semantic-segmentation-and-dataset-reading-the-dataset-1}
crop_size = (320, 480)
voc_train = VOCSegDataset(True, crop_size, voc_dir)
voc_test = VOCSegDataset(False, crop_size, voc_dir)
```

我们将批量大小设置为 64，
并定义训练集的数据迭代器。
让我们打印第一个小批量的形状。
与图像分类或目标检测不同，这里的标签是三维张量。

```{.python .input #semantic-segmentation-and-dataset-reading-the-dataset-2}
#@tab mxnet
batch_size = 64
train_iter = gluon.data.DataLoader(voc_train, batch_size, shuffle=True,
                                   last_batch='discard',
                                   num_workers=d2l.get_dataloader_workers())
for X, Y in train_iter:
    print(X.shape)
    print(Y.shape)
    break
```

```{.python .input #semantic-segmentation-and-dataset-reading-the-dataset-2}
#@tab pytorch
batch_size = 64
train_iter = torch.utils.data.DataLoader(voc_train, batch_size, shuffle=True,
                                    drop_last=True,
                                    num_workers=d2l.get_dataloader_workers())
for X, Y in train_iter:
    print(X.shape)
    print(Y.shape)
    break
```

```{.python .input #semantic-segmentation-and-dataset-reading-the-dataset-2}
#@tab jax
batch_size = 64
num_examples = len(voc_train) // batch_size * batch_size
indices = np.random.permutation(len(voc_train))[:num_examples]
batch = [voc_train[i] for i in indices[:batch_size]]
X = jnp.stack([b[0] for b in batch])
Y = jnp.stack([b[1] for b in batch])
print(X.shape)
print(Y.shape)
```

```{.python .input #semantic-segmentation-and-dataset-reading-the-dataset-2}
#@tab tensorflow
batch_size = 64
indices = np.random.permutation(len(voc_train))
batch = [voc_train[i] for i in indices[:batch_size]]
X = tf.stack([b[0] for b in batch])
Y = tf.stack([b[1] for b in batch])
print(X.shape)
print(Y.shape)
```

### 整合所有组件

最后，我们定义如下的 `load_data_voc` 函数
来下载并读取 Pascal VOC2012 语义分割数据集。
它返回训练集和测试集的数据迭代器。

```{.python .input #semantic-segmentation-and-dataset-putting-it-all-together}
#@tab mxnet
#@save
def load_data_voc(batch_size, crop_size):
    """Load the VOC semantic segmentation dataset."""
    voc_dir = d2l.download_extract('voc2012', os.path.join(
        'VOCdevkit', 'VOC2012'))
    num_workers = d2l.get_dataloader_workers()
    train_iter = gluon.data.DataLoader(
        VOCSegDataset(True, crop_size, voc_dir), batch_size,
        shuffle=True, last_batch='discard', num_workers=num_workers)
    test_iter = gluon.data.DataLoader(
        VOCSegDataset(False, crop_size, voc_dir), batch_size,
        last_batch='discard', num_workers=num_workers)
    return train_iter, test_iter
```

```{.python .input #semantic-segmentation-and-dataset-putting-it-all-together}
#@tab pytorch
#@save
def load_data_voc(batch_size, crop_size):
    """Load the VOC semantic segmentation dataset."""
    voc_dir = d2l.download_extract('voc2012', os.path.join(
        'VOCdevkit', 'VOC2012'))
    num_workers = d2l.get_dataloader_workers()
    train_iter = torch.utils.data.DataLoader(
        VOCSegDataset(True, crop_size, voc_dir), batch_size,
        shuffle=True, drop_last=True, num_workers=num_workers)
    test_iter = torch.utils.data.DataLoader(
        VOCSegDataset(False, crop_size, voc_dir), batch_size,
        drop_last=True, num_workers=num_workers)
    return train_iter, test_iter
```

```{.python .input #semantic-segmentation-and-dataset-putting-it-all-together}
#@tab jax
#@save
def load_data_voc(batch_size, crop_size):
    """Load the VOC semantic segmentation dataset."""
    voc_dir = d2l.download_extract('voc2012', os.path.join(
        'VOCdevkit', 'VOC2012'))
    train_dataset = VOCSegDataset(True, crop_size, voc_dir)
    test_dataset = VOCSegDataset(False, crop_size, voc_dir)
    train_iter = d2l.ArrayDataLoader(train_dataset, batch_size=batch_size,
                                     shuffle=True, drop_last=True)
    test_iter = d2l.ArrayDataLoader(test_dataset, batch_size=batch_size,
                                    drop_last=True)
    return train_iter, test_iter
```

```{.python .input #semantic-segmentation-and-dataset-putting-it-all-together}
#@tab tensorflow
#@save
def load_data_voc(batch_size, crop_size):
    """Load the VOC semantic segmentation dataset."""
    voc_dir = d2l.download_extract('voc2012', os.path.join(
        'VOCdevkit', 'VOC2012'))
    train_dataset = VOCSegDataset(True, crop_size, voc_dir)
    test_dataset = VOCSegDataset(False, crop_size, voc_dir)
    n_train = len(train_dataset)
    n_test = len(test_dataset)
    # Drop last partial batch
    n_train = (n_train // batch_size) * batch_size
    n_test = (n_test // batch_size) * batch_size
    def make_tf_dataset(dataset, n, shuffle):
        # Cropping/labeling is plain NumPy; wrap in tf.py_function and run it
        # in parallel so the GPU isn't starved between batches. We use
        # from_tensor_slices(indices) + map(parallel) instead of a single
        # serial Python generator.
        feat0, label0 = dataset[0]
        feat_shape, label_shape = feat0.shape, label0.shape
        def load(i):
            feat, label = dataset[int(i)]
            return feat, label
        def tf_load(i):
            feat, label = tf.py_function(
                load, [i], (tf.float32, tf.int32))
            feat.set_shape(feat_shape)
            label.set_shape(label_shape)
            return feat, label
        ds = tf.data.Dataset.from_tensor_slices(
            np.arange(len(dataset), dtype=np.int64))
        if shuffle:
            ds = ds.shuffle(buffer_size=min(n, 1000),
                            reshuffle_each_iteration=True)
        ds = ds.take(n)
        ds = ds.map(tf_load, num_parallel_calls=tf.data.AUTOTUNE)
        ds = ds.batch(batch_size, drop_remainder=True)
        ds = ds.prefetch(tf.data.AUTOTUNE)
        return ds
    train_iter = make_tf_dataset(train_dataset, n_train, shuffle=True)
    test_iter = make_tf_dataset(test_dataset, n_test, shuffle=False)
    return train_iter, test_iter
```

## 小结

* 语义分割通过将图像划分成属于不同语义类别的区域，在像素层面识别和理解图像中的内容。
* 最重要的语义分割数据集之一是 Pascal VOC2012。
* 在语义分割中，由于输入图像和标签在像素上一一对应，因此将输入图像随机裁剪为固定形状，而不是重新缩放。


## 练习

1. 语义分割可以如何应用于自动驾驶汽车和医学图像诊断？你还能想到其他应用吗？
1. 回顾 :numref:`sec_image_augmentation` 中关于数据增强的描述。图像分类中使用的图像增强方法中，哪些不适合应用于语义分割？
1. 使用 `voc_label_indices` 在 `read_voc_images` 返回的所有训练标签上，计算 21 个类别中每个类别的像素占比以及每个类别出现的图像数量。报告背景类的占比以及像素最少的类别。一个在所有位置都预测背景的模型能达到多少像素精度？类别 $c$ 的交并比（IoU）是既被预测又被标注为 $c$ 的像素数，除以被预测或被标注为 $c$ 的像素数。计算该模型在每个类别上的 IoU 以及 21 个类别的平均值，并解释为什么平均 IoU 能将这个模型与一个有用的模型区分开来，而像素精度却不能。
1. 本节对图像进行裁剪而不是缩放，因为缩放标签图像是不精确的。
    1. 两个相邻的标签像素分别属于类别猫（索引 8）和狗（索引 12）。对这两个类别索引线性内插到中点会得到什么索引？它对应哪个类别？改为对它们在 `VOC_COLORMAP` 中的颜色进行内插会得到什么颜色？`voc_label_indices` 为该颜色返回什么索引？
    1. 实现一个随机缩放增强：在调用 `voc_rand_crop` 之前，用双线性插值缩放输入图像，用最近邻插值缩放标签图像，缩放系数从 $[1, 2]$ 中均匀抽取。检查结果标签的每个像素颜色都在 `VOC_COLORMAP` 中，并统计改用双线性插值缩放标签图像时不满足这一检查的像素数。
1. 在标签图像中，物体边界和难以标注的区域用颜色 $(224, 224, 192)$ 绘制，该颜色不在 `VOC_COLORMAP` 中。
    1. 从 `voc_colormap2label` 构建查找表的方式出发，确定 `voc_label_indices` 分配给这些像素的类别索引。计算此类像素在训练标签中的占比。
    1. 修改 `voc_colormap2label`，使该颜色映射到索引 255，并说明逐像素交叉熵损失和像素精度必须如何处理具有该索引的像素。
    1. 有了这样的索引之后，`VOCSegDataset` 就不再需要丢弃小于 `crop_size` 的训练图像。将其改为对图像和标签进行填充，说明填充像素的标签值，并报告 `crop_size = (320, 480)` 时该数据集包含的训练样本数量。


:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/375)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/1480)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/1480)
:end_tab:

:begin_tab:`tensorflow`
[Discussions](https://d2l.discourse.group/t/1480)
:end_tab:

<!-- slides -->

::: {.slide title="语义分割数据"}
**语义分割**为*每一个像素*分配类别标签，而不只是
为整幅图像分配一个标签。输出形状 = 输入形状；
输出通道数 = 类别数。

需要区分的两个相关任务：

- **图像分割** — 按相似性对像素分组（没有
  语义标签）。纯粹的聚类。
- **实例分割** — 与语义分割类似，但同一类别的不同实例
  获得不同的标签（Mask R-CNN）。

![语义分割：狗、猫、背景的像素级标签。](../img/segmentation.svg){width=70%}

本节幻灯片搭建 **PASCAL VOC 2012** 数据集以及
FCN 训练所需的数据管道（下一节幻灯片）。
:::

::: {.slide title="下载 VOC 2012"}
下载得到成对的目录：JPEG 图像和
分割掩码。重要的不变量是每张输入图像
对应一张 RGB 掩码，且空间尺寸相匹配。

@semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-1

. . .

@semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-2
:::

::: {.slide title="读取图像与标签"}
输入是 RGB 图像；标签也是 RGB 图像——
类别编码在*颜色*中，而不是在 1 通道的 id
张量中：

@semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-3
:::

::: {.slide title="读取图像与标签（续）"}
前五张图像及其标签掩码：

@semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-4
:::

::: {.slide title="颜色 → 类别索引"}
从 21 个 RGB 三元组构建到类别索引 0–20 的
查找表。转换之后，每个标签像素都是一个
用于交叉熵的整数目标：

@semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-5
:::

::: {.slide title="颜色 → 类别索引（续）"}
将每个 RGB 三元组哈希成查找表中的索引，
然后将每个标签像素通过该表映射：

@semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-6
:::

::: {.slide title="颜色 → 类别索引：一个标签图块" layout="code"}
第一张训练标签的一个图块：飞机的像素得到
类别 1（`aeroplane`），背景为类别 0：

@semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-7
:::

::: {.slide title="裁剪，而非缩放"}
标准的图像预处理是缩放——但缩放
*标签*会对类别 id 进行插值，这是没有意义的。
对图像和标签使用相同的随机窗口
进行随机*裁剪*：

@semantic-segmentation-and-dataset-data-preprocessing-1
:::

::: {.slide title="裁剪，而非缩放（续）"}
第一张图像及其标签的五个随机裁剪；每一对
共享同一个窗口：

@semantic-segmentation-and-dataset-data-preprocessing-2
:::

::: {.slide title="自定义 Dataset 类"}
丢弃小于裁剪尺寸的图像；在 `__getitem__` 中
将 RGB 标签转换为类别索引张量：

@semantic-segmentation-and-dataset-custom-semantic-segmentation-dataset-class
:::

::: {.slide title="训练集 + 验证集加载器"}
打印出的形状应当显示图像张量带有通道轴，
而标签张量只有 `(batch, H, W)`。标签
没有通道维度，因为每个像素只存储
一个类别 id。

@semantic-segmentation-and-dataset-reading-the-dataset-1

. . .

@semantic-segmentation-and-dataset-reading-the-dataset-2
:::

::: {.slide title="可复用的加载器工厂"}
@semantic-segmentation-and-dataset-putting-it-all-together
:::

::: {.slide title="回顾"}
- 语义分割 = 逐像素分类；输出
  形状与输入形状一致。
- VOC 标签用 RGB 三元组编码类别；构建
  查找表来转换。
- 对标签图而言缩放是错误的；对图像和标签使用
  相同窗口的随机裁剪。
- 本节幻灯片的产出：一个干净的 `(image, label)` 加载器，
  下一节幻灯片（FCN）将在其上训练。
:::
