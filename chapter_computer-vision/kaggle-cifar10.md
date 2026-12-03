# Kaggle 上的图像分类（CIFAR-10）
:label:`sec_kaggle_cifar10`

到目前为止，我们一直在使用深度学习框架的高级 API 直接获取张量格式的图像数据集。
然而，自定义的图像数据集
通常以图像文件的形式出现。
在本节中，我们将从原始图像文件开始，
逐步对它们进行整理、读取，
然后转换为张量格式。

我们在 :numref:`sec_image_augmentation` 中实验过 CIFAR-10 数据集，
它是计算机视觉中的一个重要数据集。
在本节中，
我们将运用前面几节所学的知识，
来实践 Kaggle 的
CIFAR-10 图像分类竞赛。
竞赛的网址是 https://www.kaggle.com/c/cifar-10

:numref:`fig_kaggle_cifar10` 展示了竞赛网页上的信息。
为了提交结果，
你需要注册一个 Kaggle 账号。

![CIFAR-10 图像分类竞赛网页信息。点击 "Data" 标签页即可获取竞赛数据集。](../img/kaggle-cifar10.png)
:width:`600px`
:label:`fig_kaggle_cifar10`

```{.python .input #kaggle-cifar10-image-classification-cifar-10-on-kaggle}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #kaggle-cifar10-image-classification-cifar-10-on-kaggle}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #kaggle-cifar10-image-classification-cifar-10-on-kaggle}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #kaggle-cifar10-image-classification-cifar-10-on-kaggle}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #kaggle-cifar10-image-classification-cifar-10-on-kaggle-1}
#@tab mxnet
import collections
import os
import pandas as pd
import shutil
```

```{.python .input #kaggle-cifar10-image-classification-cifar-10-on-kaggle-1}
#@tab pytorch
import collections
import os
import pandas as pd
import shutil
import torchvision
```

```{.python .input #kaggle-cifar10-image-classification-cifar-10-on-kaggle-1}
#@tab jax
import collections
import os
import pandas as pd
import shutil
import tensorflow as tf
```

```{.python .input #kaggle-cifar10-image-classification-cifar-10-on-kaggle-1}
#@tab tensorflow
import collections
import keras
import os
import pandas as pd
import shutil
```

## 获取并整理数据集

竞赛数据集分为
训练集和测试集，
分别包含 50000 张和 300000 张图像。
在测试集中，
10000 张图像将被用于评估，
而其余的 290000 张图像不会被评估：
它们的存在仅仅是为了
防止人们使用*人工*标注的
测试集结果作弊。
这个数据集中的图像
都是 png 格式的彩色（RGB 通道）图像文件，
高和宽均为 32 像素。
图像共涵盖 10 个类别，分别是飞机、汽车、鸟、猫、鹿、狗、蛙、马、船和卡车。
:numref:`fig_kaggle_cifar10` 的左上角显示了数据集中飞机、汽车和鸟类的一些图像。


### 下载数据集

登录 Kaggle 后，我们可以在 :numref:`fig_kaggle_cifar10` 所示的 CIFAR-10 图像分类竞赛网页上点击 "Data" 标签页，然后点击 "Download All" 按钮下载数据集。
将下载的文件解压到 `../data` 中，再解压其中的 `train.7z` 和 `test.7z`，你将在以下路径中找到完整的数据集：

* `../data/cifar-10/train/[1-50000].png`
* `../data/cifar-10/test/[1-300000].png`
* `../data/cifar-10/trainLabels.csv`
* `../data/cifar-10/sampleSubmission.csv`

其中 `train` 和 `test` 目录分别包含训练图像和测试图像，`trainLabels.csv` 提供训练图像的标签，`sampleSubmission.csv` 是一个提交文件的样例。

为了便于上手，我们提供了该数据集的一个小规模样本，它包含前 1000 张训练图像和 5 张随机选取的测试图像。
要使用 Kaggle 竞赛的完整数据集，你需要将下面的 `demo` 变量设置为 `False`。

```{.python .input #kaggle-cifar10-downloading-the-dataset}
#@save
d2l.DATA_HUB['cifar10_tiny'] = (d2l.DATA_URL + 'kaggle_cifar10_tiny.zip',
                                '2068874e4b9a9f0fb07ebe0ad2b29754449ccacd')

# If you use the full dataset downloaded for the Kaggle competition, set
# `demo` to False
demo = True

if demo:
    data_dir = d2l.download_extract('cifar10_tiny')
else:
    data_dir = '../data/cifar-10/'
```

### 整理数据集

我们需要整理数据集，以便于模型的训练和测试。
让我们先从 csv 文件中读取标签。
下面的函数返回一个字典，将文件名中不含扩展名的部分映射到其标签。

```{.python .input #kaggle-cifar10-organizing-the-dataset-1}
#@save
def read_csv_labels(fname):
    """Read `fname` to return a filename to label dictionary."""
    with open(fname, 'r') as f:
        # Skip the file header line (column name)
        lines = f.readlines()[1:]
    tokens = [l.rstrip().split(',') for l in lines]
    return dict(((name, label) for name, label in tokens))

labels = read_csv_labels(os.path.join(data_dir, 'trainLabels.csv'))
print('# training examples:', len(labels))
print('# classes:', len(set(labels.values())))
```

接下来，我们定义 `reorg_train_valid` 函数，从原始训练集中划分出验证集（validation set）。
该函数中的参数 `valid_ratio` 是验证集中样本数与原始训练集中样本数之比。
更具体地说，
设 $n$ 为样本数最少的类别所拥有的图像数量，$r$ 为比例。
验证集将为每个类别划分出
$\max(\lfloor nr\rfloor,1)$ 张图像。
我们以 `valid_ratio=0.1` 为例。由于原始训练集有 50000 张图像，
因此在 `train_valid_test/train` 路径中将会有 45000 张图像用于训练，
而另外 5000 张图像将被划分出来，
作为验证集存放在 `train_valid_test/valid` 路径中。整理完数据集后，同一类别的图像将被放置在同一个文件夹下。

```{.python .input #kaggle-cifar10-organizing-the-dataset-2}
#@save
def copyfile(filename, target_dir):
    """Copy a file into a target directory."""
    os.makedirs(target_dir, exist_ok=True)
    shutil.copy(filename, target_dir)

#@save
def reorg_train_valid(data_dir, labels, valid_ratio):
    """Split the validation set out of the original training set."""
    # The number of examples of the class that has the fewest examples in the
    # training dataset
    n = collections.Counter(labels.values()).most_common()[-1][1]
    # The number of examples per class for the validation set
    n_valid_per_label = max(1, math.floor(n * valid_ratio))
    label_count = {}
    for train_file in os.listdir(os.path.join(data_dir, 'train')):
        label = labels[train_file.split('.')[0]]
        fname = os.path.join(data_dir, 'train', train_file)
        copyfile(fname, os.path.join(data_dir, 'train_valid_test',
                                     'train_valid', label))
        if label not in label_count or label_count[label] < n_valid_per_label:
            copyfile(fname, os.path.join(data_dir, 'train_valid_test',
                                         'valid', label))
            label_count[label] = label_count.get(label, 0) + 1
        else:
            copyfile(fname, os.path.join(data_dir, 'train_valid_test',
                                         'train', label))
    return n_valid_per_label
```

下面的 `reorg_test` 函数对测试集进行整理，以便在预测时加载数据。

```{.python .input #kaggle-cifar10-organizing-the-dataset-3}
#@save
def reorg_test(data_dir):
    """Organize the testing set for data loading during prediction."""
    for test_file in os.listdir(os.path.join(data_dir, 'test')):
        copyfile(os.path.join(data_dir, 'test', test_file),
                 os.path.join(data_dir, 'train_valid_test', 'test',
                              'unknown'))
```

最后，我们使用一个函数来调用
上面定义的 `read_csv_labels`、`reorg_train_valid` 和 `reorg_test` 函数。

```{.python .input #kaggle-cifar10-organizing-the-dataset-4}
def reorg_cifar10_data(data_dir, valid_ratio):
    labels = read_csv_labels(os.path.join(data_dir, 'trainLabels.csv'))
    reorg_train_valid(data_dir, labels, valid_ratio)
    reorg_test(data_dir)
```

在这里，我们只为数据集的小规模样本将批量大小设置为 32。
当训练和测试
Kaggle 竞赛的完整数据集时，
`batch_size` 应设置为更大的整数，例如 128。
我们将 10% 的训练样本划分出来作为验证集，用于调节超参数。

```{.python .input #kaggle-cifar10-organizing-the-dataset-5}
batch_size = 32 if demo else 128
valid_ratio = 0.1
reorg_cifar10_data(data_dir, valid_ratio)
```

## 图像增广

我们使用图像增广（image augmentation）来解决过拟合问题。
例如，在训练过程中图像可以随机进行水平翻转。
我们还可以对彩色图像的三个 RGB 通道执行标准化。下面列出了其中一些可以调整的操作。

```{.python .input #kaggle-cifar10-image-augmentation-1}
#@tab mxnet
transform_train = gluon.data.vision.transforms.Compose([
    # Scale the image up to a square of 40 pixels in both height and width
    gluon.data.vision.transforms.Resize(40),
    # Randomly crop a square image of 40 pixels in both height and width to
    # produce a small square of 0.64 to 1 times the area of the original
    # image, and then scale it to a square of 32 pixels in both height and
    # width
    gluon.data.vision.transforms.RandomResizedCrop(32, scale=(0.64, 1.0),
                                                   ratio=(1.0, 1.0)),
    gluon.data.vision.transforms.RandomFlipLeftRight(),
    gluon.data.vision.transforms.ToTensor(),
    # Standardize each channel of the image
    gluon.data.vision.transforms.Normalize([0.4914, 0.4822, 0.4465],
                                           [0.2023, 0.1994, 0.2010])])
```

```{.python .input #kaggle-cifar10-image-augmentation-1}
#@tab pytorch
transform_train = torchvision.transforms.Compose([
    # Scale the image up to a square of 40 pixels in both height and width
    torchvision.transforms.Resize(40),
    # Randomly crop a square image of 40 pixels in both height and width to
    # produce a small square of 0.64 to 1 times the area of the original
    # image, and then scale it to a square of 32 pixels in both height and
    # width
    torchvision.transforms.RandomResizedCrop(32, scale=(0.64, 1.0),
                                                   ratio=(1.0, 1.0)),
    torchvision.transforms.RandomHorizontalFlip(),
    torchvision.transforms.ToTensor(),
    # Standardize each channel of the image
    torchvision.transforms.Normalize([0.4914, 0.4822, 0.4465],
                                     [0.2023, 0.1994, 0.2010])])
```

```{.python .input #kaggle-cifar10-image-augmentation-1}
#@tab jax
CIFAR_MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
CIFAR_STD = np.array([0.2023, 0.1994, 0.2010], dtype=np.float32)

def transform_train_fn(image, label):
    """Training augmentation: resize, random crop, flip, normalize."""
    image = tf.cast(image, tf.float32)
    image = tf.image.resize(image, [40, 40])
    image = tf.image.random_crop(image, size=[32, 32, 3])
    image = tf.image.random_flip_left_right(image)
    image = image / 255.0
    image = (image - CIFAR_MEAN) / CIFAR_STD
    return image, label

def transform_test_fn(image, label):
    """Test preprocessing: normalize only."""
    image = tf.cast(image, tf.float32) / 255.0
    image = (image - CIFAR_MEAN) / CIFAR_STD
    return image, label
```

```{.python .input #kaggle-cifar10-image-augmentation-1}
#@tab tensorflow
CIFAR_MEAN = tf.constant([0.4914, 0.4822, 0.4465], dtype=tf.float32)
CIFAR_STD = tf.constant([0.2023, 0.1994, 0.2010], dtype=tf.float32)

def transform_train_fn(image, label):
    """Training augmentation: resize, random crop, flip, normalize."""
    image = tf.cast(image, tf.float32)
    image = tf.image.resize(image, [40, 40])
    image = tf.image.random_crop(image, size=[32, 32, 3])
    image = tf.image.random_flip_left_right(image)
    image = image / 255.0
    image = (image - CIFAR_MEAN) / CIFAR_STD
    return image, label

def transform_test_fn(image, label):
    """Test preprocessing: normalize only."""
    image = tf.cast(image, tf.float32) / 255.0
    image = (image - CIFAR_MEAN) / CIFAR_STD
    return image, label
```

在测试时，
我们只对图像进行标准化，
以便
去除评估结果中的随机性。

```{.python .input #kaggle-cifar10-image-augmentation-2}
#@tab mxnet
transform_test = gluon.data.vision.transforms.Compose([
    gluon.data.vision.transforms.ToTensor(),
    gluon.data.vision.transforms.Normalize([0.4914, 0.4822, 0.4465],
                                           [0.2023, 0.1994, 0.2010])])
```

```{.python .input #kaggle-cifar10-image-augmentation-2}
#@tab pytorch
transform_test = torchvision.transforms.Compose([
    torchvision.transforms.ToTensor(),
    torchvision.transforms.Normalize([0.4914, 0.4822, 0.4465],
                                     [0.2023, 0.1994, 0.2010])])
```

```{.python .input #kaggle-cifar10-image-augmentation-2}
#@tab jax
# Test transform is defined above as transform_test_fn
```

```{.python .input #kaggle-cifar10-image-augmentation-2}
#@tab tensorflow
# Test transform is defined above as transform_test_fn
```

## 读取数据集

接下来，我们读取由原始图像文件构成的、整理好的数据集。每个样本包含一张图像和一个标签。

```{.python .input #kaggle-cifar10-reading-the-dataset-1}
#@tab mxnet
train_ds, valid_ds, train_valid_ds, test_ds = [
    gluon.data.vision.ImageFolderDataset(
        os.path.join(data_dir, 'train_valid_test', folder))
    for folder in ['train', 'valid', 'train_valid', 'test']]
```

```{.python .input #kaggle-cifar10-reading-the-dataset-1}
#@tab pytorch
train_ds, train_valid_ds = [torchvision.datasets.ImageFolder(
    os.path.join(data_dir, 'train_valid_test', folder),
    transform=transform_train) for folder in ['train', 'train_valid']]

valid_ds, test_ds = [torchvision.datasets.ImageFolder(
    os.path.join(data_dir, 'train_valid_test', folder),
    transform=transform_test) for folder in ['valid', 'test']]
```

```{.python .input #kaggle-cifar10-reading-the-dataset-1}
#@tab jax
def _load_image_folder_tf(folder_path):
    """Load images from a class-subfolder directory into a tf.data.Dataset
    of (image, label) where image is uint8 [H, W, 3] and label is int."""
    ds = tf.keras.utils.image_dataset_from_directory(
        folder_path, label_mode='int', image_size=(32, 32),
        batch_size=None, shuffle=False)
    return ds

train_ds = _load_image_folder_tf(
    os.path.join(data_dir, 'train_valid_test', 'train'))
train_valid_ds = _load_image_folder_tf(
    os.path.join(data_dir, 'train_valid_test', 'train_valid'))
valid_ds = _load_image_folder_tf(
    os.path.join(data_dir, 'train_valid_test', 'valid'))
test_ds = _load_image_folder_tf(
    os.path.join(data_dir, 'train_valid_test', 'test'))
```

```{.python .input #kaggle-cifar10-reading-the-dataset-1}
#@tab tensorflow
def _load_image_folder_tf(folder_path):
    """Load images from a class-subfolder directory into a tf.data.Dataset
    of (image, label) where image is uint8 [H, W, 3] and label is int."""
    ds = keras.utils.image_dataset_from_directory(
        folder_path, label_mode='int', image_size=(32, 32),
        batch_size=None, shuffle=False)
    return ds

train_ds = _load_image_folder_tf(
    os.path.join(data_dir, 'train_valid_test', 'train'))
train_valid_ds = _load_image_folder_tf(
    os.path.join(data_dir, 'train_valid_test', 'train_valid'))
valid_ds = _load_image_folder_tf(
    os.path.join(data_dir, 'train_valid_test', 'valid'))
test_ds = _load_image_folder_tf(
    os.path.join(data_dir, 'train_valid_test', 'test'))
```

在训练期间，
我们需要指定上面定义的所有图像增广操作。
当在调节超参数期间使用验证集
进行模型评估时，
不应引入来自图像增广的随机性。
在最终预测之前，
我们会在训练集与验证集的合并集上训练模型，以充分利用所有带标签的数据。

```{.python .input #kaggle-cifar10-reading-the-dataset-2}
#@tab mxnet
train_iter, train_valid_iter = [gluon.data.DataLoader(
    dataset.transform_first(transform_train), batch_size, shuffle=True)
    for dataset in (train_ds, train_valid_ds)]

valid_iter = gluon.data.DataLoader(
    valid_ds.transform_first(transform_test), batch_size, shuffle=False)

test_iter = gluon.data.DataLoader(
    test_ds.transform_first(transform_test), batch_size, shuffle=False)
```

```{.python .input #kaggle-cifar10-reading-the-dataset-2}
#@tab pytorch
train_iter, train_valid_iter = [torch.utils.data.DataLoader(
    dataset, batch_size, shuffle=True)
    for dataset in (train_ds, train_valid_ds)]

valid_iter = torch.utils.data.DataLoader(valid_ds, batch_size, shuffle=False)

test_iter = torch.utils.data.DataLoader(test_ds, batch_size, shuffle=False)
```

```{.python .input #kaggle-cifar10-reading-the-dataset-2}
#@tab jax
train_iter = (train_ds.map(transform_train_fn, num_parallel_calls=tf.data.AUTOTUNE)
              .shuffle(10000).batch(batch_size)
              .prefetch(tf.data.AUTOTUNE))
train_valid_iter = (train_valid_ds.map(transform_train_fn,
                    num_parallel_calls=tf.data.AUTOTUNE)
                    .shuffle(10000).batch(batch_size)
                    .prefetch(tf.data.AUTOTUNE))
valid_iter = (valid_ds.map(transform_test_fn, num_parallel_calls=tf.data.AUTOTUNE)
              .batch(batch_size)
              .prefetch(tf.data.AUTOTUNE))
test_iter = (test_ds.map(transform_test_fn, num_parallel_calls=tf.data.AUTOTUNE)
             .batch(batch_size)
             .prefetch(tf.data.AUTOTUNE))
```

```{.python .input #kaggle-cifar10-reading-the-dataset-2}
#@tab tensorflow
train_iter = (train_ds.map(transform_train_fn, num_parallel_calls=tf.data.AUTOTUNE)
              .shuffle(10000).batch(batch_size)
              .prefetch(tf.data.AUTOTUNE))
train_valid_iter = (train_valid_ds.map(transform_train_fn,
                    num_parallel_calls=tf.data.AUTOTUNE)
                    .shuffle(10000).batch(batch_size)
                    .prefetch(tf.data.AUTOTUNE))
valid_iter = (valid_ds.map(transform_test_fn, num_parallel_calls=tf.data.AUTOTUNE)
              .batch(batch_size)
              .prefetch(tf.data.AUTOTUNE))
test_iter = (test_ds.map(transform_test_fn, num_parallel_calls=tf.data.AUTOTUNE)
             .batch(batch_size)
             .prefetch(tf.data.AUTOTUNE))
```

## 定义模型

:begin_tab:`mxnet`
这里，我们基于 `HybridBlock` 类构建残差块（residual block），它与
:numref:`sec_resnet` 中描述的实现
略有不同。
这样做是为了提高计算效率。
:end_tab:

```{.python .input #kaggle-cifar10-defining-the-model-1}
#@tab mxnet
class Residual(nn.HybridBlock):
    def __init__(self, num_channels, use_1x1conv=False, strides=1):
        super(Residual, self).__init__()
        # No conv biases: the batch normalization after each conv removes them
        self.conv1 = nn.Conv2D(num_channels, kernel_size=3, padding=1,
                               strides=strides, use_bias=False)
        self.conv2 = nn.Conv2D(num_channels, kernel_size=3, padding=1,
                               use_bias=False)
        if use_1x1conv:
            self.conv3 = nn.Conv2D(num_channels, kernel_size=1,
                                   strides=strides, use_bias=False)
            self.bn3 = nn.BatchNorm()
        else:
            self.conv3 = None
        self.bn1 = nn.BatchNorm()
        self.bn2 = nn.BatchNorm()

    def forward(self, X):
        Y = npx.relu(self.bn1(self.conv1(X)))
        Y = self.bn2(self.conv2(Y))
        if self.conv3:
            X = self.bn3(self.conv3(X))
        return npx.relu(Y + X)
```

:begin_tab:`mxnet`
接下来，我们定义 ResNet-18 模型。
:end_tab:

```{.python .input #kaggle-cifar10-defining-the-model-2}
#@tab mxnet
def resnet18(num_classes):
    net = nn.HybridSequential()
    net.add(nn.Conv2D(64, kernel_size=3, strides=1, padding=1,
                      use_bias=False),
            nn.BatchNorm(), nn.Activation('relu'))

    def resnet_block(num_channels, num_residuals, first_block=False):
        blk = nn.HybridSequential()
        for i in range(num_residuals):
            if i == 0 and not first_block:
                blk.add(Residual(num_channels, use_1x1conv=True, strides=2))
            else:
                blk.add(Residual(num_channels))
        return blk

    net.add(resnet_block(64, 2, first_block=True),
            resnet_block(128, 2),
            resnet_block(256, 2),
            resnet_block(512, 2))
    net.add(nn.GlobalAvgPool2D(), nn.Dense(num_classes))
    return net
```

:begin_tab:`mxnet`
在训练开始之前，我们使用 He 初始化（:numref:`subsec_he_init`）来初始化权重，它适合于带 ReLU 激活函数的网络。
:end_tab:

:begin_tab:`pytorch, tensorflow, jax`
我们使用带三通道输入的 ResNet-18 模型 `d2l.resnet18`。其
权重从 He 初始化（:numref:`subsec_he_init`）开始，它
适合于带 ReLU 激活函数的网络。
:end_tab:

```{.python .input #kaggle-cifar10-defining-the-model-3}
#@tab mxnet
def get_net(devices):
    num_classes = 10
    net = resnet18(num_classes)
    net.initialize(device=devices, init=init.MSRAPrelu('in', 0))  # He
    return net

loss = gluon.loss.SoftmaxCrossEntropyLoss()
```

```{.python .input #kaggle-cifar10-defining-the-model-3}
#@tab pytorch
def get_net():
    return d2l.resnet18(10, 3)

loss = nn.CrossEntropyLoss(reduction="none")
```

```{.python .input #kaggle-cifar10-defining-the-model-3}
#@tab jax
def get_net():
    return d2l.resnet18(10, 3, rngs=nnx.Rngs(d2l.get_key()))

def loss_fn(logits, labels):
    return optax.softmax_cross_entropy_with_integer_labels(logits, labels)
```

```{.python .input #kaggle-cifar10-defining-the-model-3}
#@tab tensorflow
def get_net():
    return d2l.resnet18(10, 3)

loss = keras.losses.SparseCategoricalCrossentropy(
    from_logits=True, reduction='none')
```

## 定义训练函数

我们将根据模型在验证集上的表现来选择模型并调节超参数。
下面，我们定义模型的训练函数 `train`。

```{.python .input #kaggle-cifar10-defining-the-training-function}
#@tab mxnet
def train(net, train_iter, valid_iter, num_epochs, lr, wd, devices, lr_period,
          lr_decay):
    trainer = gluon.Trainer(net.collect_params(), 'sgd',
                            {'learning_rate': lr, 'momentum': 0.9, 'wd': wd})
    num_batches, timer = len(train_iter), d2l.Timer()
    legend = ['train loss', 'train acc']
    if valid_iter is not None:
        legend.append('valid acc')
    animator = d2l.Animator(xlabel='epoch', xlim=[1, num_epochs],
                            legend=legend)
    for epoch in range(num_epochs):
        metric = d2l.Accumulator(3)
        if epoch > 0 and epoch % lr_period == 0:
            trainer.set_learning_rate(trainer.learning_rate * lr_decay)
        for i, (features, labels) in enumerate(train_iter):
            timer.start()
            l, acc = d2l.train_batch_ch13(
                net, features, labels.astype('float32'), loss, trainer,
                devices, d2l.split_batch)
            metric.add(l, acc, labels.shape[0])
            timer.stop()
            if (i + 1) % (num_batches // 5) == 0 or i == num_batches - 1:
                animator.add(epoch + (i + 1) / num_batches,
                             (metric[0] / metric[2], metric[1] / metric[2],
                              None))
        if valid_iter is not None:
            valid_acc = d2l.evaluate_accuracy_gpus(net, valid_iter,
                                                   d2l.split_batch)
            animator.add(epoch + 1, (None, None, valid_acc))
    measures = (f'train loss {metric[0] / metric[2]:.3f}, '
                f'train acc {metric[1] / metric[2]:.3f}')
    if valid_iter is not None:
        measures += f', valid acc {valid_acc:.3f}'
    print(measures + f'\n{metric[2] * num_epochs / timer.sum():.1f}'
          f' examples/sec on {str(devices)}')
```

```{.python .input #kaggle-cifar10-defining-the-training-function}
#@tab pytorch
def train(net, train_iter, valid_iter, num_epochs, lr, wd, devices, lr_period,
          lr_decay):
    trainer = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9,
                              weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.StepLR(trainer, lr_period, lr_decay)
    num_batches, timer = len(train_iter), d2l.Timer()
    legend = ['train loss', 'train acc']
    if valid_iter is not None:
        legend.append('valid acc')
    animator = d2l.Animator(xlabel='epoch', xlim=[1, num_epochs],
                            legend=legend)
    net = nn.DataParallel(net, device_ids=devices).to(devices[0])
    best_valid_acc = None
    for epoch in range(num_epochs):
        net.train()
        metric = d2l.Accumulator(3)
        for i, (features, labels) in enumerate(train_iter):
            timer.start()
            l, acc = d2l.train_batch_ch13(net, features, labels,
                                          loss, trainer, devices)
            metric.add(l, acc, labels.shape[0])
            timer.stop()
            if (i + 1) % (num_batches // 5) == 0 or i == num_batches - 1:
                animator.add(epoch + (i + 1) / num_batches,
                             (metric[0] / metric[2], metric[1] / metric[2],
                              None))
        if valid_iter is not None:
            valid_acc = d2l.evaluate_accuracy_gpu(net, valid_iter)
            best_valid_acc = valid_acc if best_valid_acc is None else max(
                best_valid_acc, valid_acc)
            animator.add(epoch + 1, (None, None, valid_acc))
        scheduler.step()
    measures = (f'train loss {metric[0] / metric[2]:.3f}, '
                f'train acc {metric[1] / metric[2]:.3f}')
    if valid_iter is not None:
        measures += f', best valid acc {best_valid_acc:.3f}'
    print(measures + f'\n{metric[2] * num_epochs / timer.sum():.1f}'
          f' examples/sec on {str(devices)}')
```

```{.python .input #kaggle-cifar10-defining-the-training-function}
#@tab jax
def train(net, train_iter, valid_iter, num_epochs, lr, wd, lr_period,
          lr_decay):
    # `optax.exponential_decay` counts gradient-update steps, not epochs.
    # Scale by `num_batches` so that the learning rate decays every
    # `lr_period` epochs.
    num_batches = int(train_iter.cardinality().numpy())
    schedule = optax.exponential_decay(
        init_value=lr, transition_steps=lr_period * num_batches,
        decay_rate=lr_decay, staircase=True)
    tx = optax.chain(optax.add_decayed_weights(wd),
                     optax.sgd(schedule, momentum=0.9))
    optimizer = nnx.Optimizer(net, tx, wrt=nnx.Param)
    train_net = nnx.view(net, use_running_average=False)
    eval_net = nnx.view(net, use_running_average=True)
    timer = d2l.Timer()
    legend = ['train loss', 'train acc']
    if valid_iter is not None:
        legend.append('valid acc')
    animator = d2l.Animator(xlabel='epoch', xlim=[1, num_epochs],
                            legend=legend)

    @nnx.jit
    def train_step(net, optimizer, X, y):
        def compute_loss(net):
            logits = net(X)
            l = loss_fn(logits, y)
            return l.mean(), (l.sum(), (logits.argmax(axis=-1) == y).sum())
        (_, (l_sum, acc)), grads = nnx.value_and_grad(
            compute_loss, has_aux=True)(net)
        optimizer.update(net, grads)
        return l_sum, acc

    @nnx.jit
    def eval_step(net, X, y):
        logits = net(X)
        return (logits.argmax(axis=-1) == y).sum()

    for epoch in range(num_epochs):
        loss_sum = jnp.array(0.0)
        train_correct = jnp.array(0)
        num_examples = 0
        timer.start()
        for i, (features, labels) in enumerate(train_iter):
            X = jnp.array(features.numpy())  # Already NHWC from tf.data
            y = jnp.array(labels.numpy())
            l, acc = train_step(train_net, optimizer, X, y)
            loss_sum += l
            train_correct += acc
            num_examples += len(labels)
        loss_sum, train_correct = jax.device_get((loss_sum, train_correct))
        timer.stop()
        train_loss = float(loss_sum) / num_examples
        train_acc = float(train_correct) / num_examples
        if valid_iter is not None:
            valid_correct = jnp.array(0)
            valid_examples = 0
            for features, labels in valid_iter:
                X = jnp.array(features.numpy())  # Already NHWC
                y = jnp.array(labels.numpy())
                valid_correct += eval_step(eval_net, X, y)
                valid_examples += len(labels)
            valid_acc = float(jax.device_get(valid_correct)) / valid_examples
        animator.add(epoch + 1, (train_loss, train_acc,
                                 valid_acc if valid_iter is not None else None))
    measures = (f'train loss {train_loss:.3f}, '
                f'train acc {train_acc:.3f}')
    if valid_iter is not None:
        measures += f', valid acc {valid_acc:.3f}'
    print(measures + f'\n{num_examples * num_epochs / timer.sum():.1f}'
          f' examples/sec')
    return net
```

```{.python .input #kaggle-cifar10-defining-the-training-function}
#@tab tensorflow
def train(net, train_iter, valid_iter, num_epochs, lr, wd, lr_period,
          lr_decay):
    # Keras's `ExponentialDecay` counts gradient-update steps, not epochs.
    # Scale by `num_batches` so that the learning rate decays every
    # `lr_period` epochs.
    num_batches = sum(1 for _ in train_iter)
    lr_schedule = keras.optimizers.schedules.ExponentialDecay(
        initial_learning_rate=lr,
        decay_steps=lr_period * num_batches,
        decay_rate=lr_decay,
        staircase=True)
    optimizer = keras.optimizers.SGD(learning_rate=lr_schedule, momentum=0.9,
                                     weight_decay=wd)
    timer = d2l.Timer()
    legend = ['train loss', 'train acc']
    if valid_iter is not None:
        legend.append('valid acc')
    animator = d2l.Animator(xlabel='epoch', xlim=[1, num_epochs],
                            legend=legend)
    for epoch in range(num_epochs):
        metric = d2l.Accumulator(3)
        for i, (features, labels) in enumerate(train_iter):
            timer.start()
            with tf.GradientTape() as tape:
                logits = net(features, training=True)
                l = loss(labels, logits)
            grads = tape.gradient(l, net.trainable_variables)
            optimizer.apply_gradients(zip(grads, net.trainable_variables))
            acc = tf.reduce_sum(tf.cast(
                tf.argmax(logits, axis=1) == tf.cast(labels, tf.int64),
                tf.float32))
            metric.add(float(tf.reduce_sum(l)), float(acc), len(labels))
            timer.stop()
            if (i + 1) % (num_batches // 5) == 0 or i == num_batches - 1:
                animator.add(epoch + (i + 1) / num_batches,
                             (metric[0] / metric[2], metric[1] / metric[2],
                              None))
        if valid_iter is not None:
            valid_metric = d2l.Accumulator(2)
            for features, labels in valid_iter:
                logits = net(features, training=False)
                valid_metric.add(
                    float(tf.reduce_sum(tf.cast(
                        tf.argmax(logits, axis=1) == tf.cast(labels, tf.int64),
                        tf.float32))),
                    len(labels))
            valid_acc = valid_metric[0] / valid_metric[1]
            animator.add(epoch + 1, (None, None, valid_acc))
    measures = (f'train loss {metric[0] / metric[2]:.3f}, '
                f'train acc {metric[1] / metric[2]:.3f}')
    if valid_iter is not None:
        measures += f', valid acc {valid_acc:.3f}'
    print(measures + f'\n{metric[2] * num_epochs / timer.sum():.1f}'
          f' examples/sec')
    return net
```

## 训练并验证模型

现在，我们可以训练并验证模型了。
下面的所有超参数都可以调节。
例如，我们可以增加轮数（epoch）。
当 `lr_period` 和 `lr_decay` 分别设为 4 和 0.9 时，优化算法的学习率将在每 4 个轮后乘以 0.9。仅为便于演示，
这里我们只训练 20 个轮。
当 `demo=True` 时，这个小规模样本每个类别只有寥寥几张验证图像，
因此验证精度只是对整个流水线的一次带有噪声的冒烟测试，
而非有意义的竞赛分数。要评估模型质量，请使用完整数据集（`demo=False`）
以及练习中给出的更长训练配方。

```{.python .input #kaggle-cifar10-training-and-validating-the-model}
#@tab mxnet
# lr divided by batch_size: gluon Trainer no longer rescales (issue 7 fix in d2l.train_batch_ch13)
devices, num_epochs, lr, wd = d2l.try_all_gpus(), 20, 0.00015625, 5e-4
lr_period, lr_decay, net = 4, 0.9, get_net(devices)
net.hybridize()
train(net, train_iter, valid_iter, num_epochs, lr, wd, devices, lr_period,
      lr_decay)
```

```{.python .input #kaggle-cifar10-training-and-validating-the-model}
#@tab pytorch
devices, num_epochs, lr, wd = d2l.try_all_gpus(), 20, 0.001, 5e-4
lr_period, lr_decay, net = 4, 0.9, get_net()
train(net, train_iter, valid_iter, num_epochs, lr, wd, devices, lr_period,
      lr_decay)
```

```{.python .input #kaggle-cifar10-training-and-validating-the-model}
#@tab jax
num_epochs, lr, wd = 20, 0.005, 5e-4
lr_period, lr_decay = 4, 0.9
net = get_net()
net = train(net, train_iter, valid_iter, num_epochs, lr, wd, lr_period,
            lr_decay)
```

```{.python .input #kaggle-cifar10-training-and-validating-the-model}
#@tab tensorflow
num_epochs, lr, wd = 20, 0.001, 5e-4
lr_period, lr_decay = 4, 0.9
net = get_net()
net = train(net, train_iter, valid_iter, num_epochs, lr, wd, lr_period,
            lr_decay)
```

## 在 Kaggle 上对测试集进行分类并提交结果

在得到一组满意的超参数和模型后，
我们使用所有带标签的数据（包括验证集）重新训练模型，并对测试集进行分类。

```{.python .input #kaggle-cifar10-classifying-the-testing-set-and-submitting-results-on-kaggle}
#@tab mxnet
net, preds = get_net(devices), []
net.hybridize()
train(net, train_valid_iter, None, num_epochs, lr, wd, devices, lr_period,
      lr_decay)

for X, _ in test_iter:
    y_hat = net(X.to_device(devices[0]))
    preds.extend(y_hat.argmax(axis=1).astype(int).asnumpy())
sorted_ids = list(range(1, len(test_ds) + 1))
sorted_ids.sort(key=lambda x: str(x))
df = pd.DataFrame({'id': sorted_ids, 'label': preds})
df['label'] = df['label'].apply(lambda x: train_valid_ds.synsets[x])
df.to_csv('submission.csv', index=False)
```

```{.python .input #kaggle-cifar10-classifying-the-testing-set-and-submitting-results-on-kaggle}
#@tab pytorch
net, preds = get_net(), []
train(net, train_valid_iter, None, num_epochs, lr, wd, devices, lr_period,
      lr_decay)

for X, _ in test_iter:
    y_hat = net(X.to(devices[0]))
    preds.extend(y_hat.argmax(dim=1).type(torch.int32).cpu().numpy())
sorted_ids = list(range(1, len(test_ds) + 1))
sorted_ids.sort(key=lambda x: str(x))
df = pd.DataFrame({'id': sorted_ids, 'label': preds})
df['label'] = df['label'].apply(lambda x: train_valid_ds.classes[x])
df.to_csv('submission.csv', index=False)
```

```{.python .input #kaggle-cifar10-classifying-the-testing-set-and-submitting-results-on-kaggle}
#@tab jax
net, preds = get_net(), []
net = train(net, train_valid_iter, None, num_epochs, lr, wd, lr_period,
            lr_decay)

for X, _ in test_iter:
    X_jax = jnp.array(X.numpy())  # Already NHWC from tf.data
    y_hat = nnx.view(net, use_running_average=True)(X_jax)
    preds.extend(np.array(y_hat.argmax(axis=-1)))
# Get class names from the train_valid dataset directory
class_names = sorted(os.listdir(
    os.path.join(data_dir, 'train_valid_test', 'train_valid')))
sorted_ids = list(range(1, sum(1 for _ in test_ds) + 1))
sorted_ids.sort(key=lambda x: str(x))
df = pd.DataFrame({'id': sorted_ids, 'label': preds})
df['label'] = df['label'].apply(lambda x: class_names[x])
df.to_csv('submission.csv', index=False)
```

```{.python .input #kaggle-cifar10-classifying-the-testing-set-and-submitting-results-on-kaggle}
#@tab tensorflow
net = get_net()
net = train(net, train_valid_iter, None, num_epochs, lr, wd, lr_period,
            lr_decay)
preds = []
for X, _ in test_iter:
    y_hat = net(X, training=False)
    preds.extend(tf.argmax(y_hat, axis=1).numpy())
# Get class names from the train_valid dataset directory
class_names = sorted(os.listdir(
    os.path.join(data_dir, 'train_valid_test', 'train_valid')))
sorted_ids = list(range(1, sum(1 for _ in test_ds) + 1))
sorted_ids.sort(key=lambda x: str(x))
df = pd.DataFrame({'id': sorted_ids, 'label': preds})
df['label'] = df['label'].apply(lambda x: class_names[x])
df.to_csv('submission.csv', index=False)
```

上面的代码
会生成一个 `submission.csv` 文件，
其格式
符合 Kaggle 竞赛的要求。
向 Kaggle 提交结果的方法
与 :numref:`sec_kaggle_house` 中的方法类似。

## 小结

* 在将包含原始图像文件的数据集整理成所需格式之后，我们就可以读取它们。

:begin_tab:`mxnet`
* 在图像分类竞赛中，我们可以使用卷积神经网络、图像增广和混合式编程。
:end_tab:

:begin_tab:`pytorch`
* 在图像分类竞赛中，我们可以使用卷积神经网络和图像增广。
:end_tab:

:begin_tab:`jax`
* 在图像分类竞赛中，我们可以使用卷积神经网络和图像增广。
:end_tab:

:begin_tab:`tensorflow`
* 在图像分类竞赛中，我们可以使用卷积神经网络和图像增广。
:end_tab:

## 练习

1. `reorg_train_valid` 会把每个类别的 $\max(\lfloor nr\rfloor,1)$ 张图像放入验证集。请分别计算演示数据（从 `labels` 中找出 $n$）和完整数据集在 `valid_ratio = 0.1` 下的验证集大小。将每张验证图像视为一次独立的伯努利试验，分别计算演示划分在 50% 精度、完整划分在 90% 精度下验证精度的标准误差。以两个独立估计之差的标准误差的 2 倍作为阈值，判断每种划分能够从噪声中区分出的 0.5、2、10 个百分点的差异分别是哪些。
1. 在写出 `submission.csv` 之前，代码会将测试图像的 id 按字符串排序。请通过确定测试图像从 `train_valid_test/test/unknown` 中被读取的顺序来解释这样做的原因，并按该顺序写出 300000 张图像的完整测试集中前 8 个 id。如果 id 保持数字顺序，一个预测完全正确的分类器大约会得到多少分？为什么？
1. 使用这个 Kaggle 竞赛的完整 CIFAR-10 数据集。将超参数设为 `batch_size = 128`、`num_epochs = 100`、`lr = 0.1`、`lr_period = 50` 和 `lr_decay = 0.1`。看看你在竞赛中能取得什么精度和排名。你能进一步提升它们吗？
1. 不使用图像增广时，你能得到什么精度？
1. 本节的 ResNet-18 以步长为 1 的 $3\times 3$ 卷积开头，且没有最大池化层；而 :numref:`sec_resnet` 中面向 ImageNet 的 ResNet-18 以步长为 2 的 $7\times 7$ 卷积开头，随后是步长为 2 的 $3\times 3$ 最大池化。对于 $32\times 32$ 的输入，分别计算两个网络在四个残差阶段之后的特征图的高和宽。然后，把本节网络的起始部分替换为 ImageNet 的起始部分，在完整数据集上以相同的训练日程训练两个网络，并比较它们的验证精度。请从特征图大小的角度解释结果。
1. 测试时增广（test-time augmentation）会对每张测试图像的多个变换副本的预测取平均。对于一个在完整数据集上训练的网络，对每张验证图像及其水平翻转的 softmax 输出取平均，并将所得的验证精度与仅用未翻转图像的验证精度进行比较。利用验证精度的标准误差，说明该差异是否超过验证集的噪声，并解释为什么水平翻转适合用于此目的而垂直翻转不适合。

:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/379)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/1479)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/1479)
:end_tab:

:begin_tab:`tensorflow`
[Discussions](https://d2l.discourse.group/t/1479)
:end_tab:

<!-- slides -->

::: {.slide title="Kaggle CIFAR-10"}
一节收官课件：把本章的所有内容（增广、微调、现代 CNN 架构）整合起来，
参加一次 Kaggle 竞赛。CIFAR-10 已经被做烂了，
但它作为教学示例的体量正合适——小到能装进内存，
又大到足以让增广和集成发挥作用。

![Kaggle CIFAR-10 竞赛页面。](../img/kaggle-cifar10.png){width=72%}

@kaggle-cifar10-image-classification-cifar-10-on-kaggle
:::

::: {.slide title="Downloading"}
书中使用的是 tiny 演示子集；实际参赛时换上完整数据集：

@kaggle-cifar10-downloading-the-dataset
:::

::: {.slide title="Organizing the dataset"}
Kaggle 把所有图像放在一个文件夹里；而大多数视觉工具包期望
每个类别一个文件夹的布局（`train/<class>/img.png`）。
根据 labels.csv 构建该布局：

@kaggle-cifar10-organizing-the-dataset-1
:::

::: {.slide title="Organizing the dataset (cont.)"}
把每张训练图像复制到它所属类别的文件夹；`reorg_train_valid`
先根据最稀少的类别确定验证集的规模：

@-kaggle-cifar10-organizing-the-dataset-2[1-14]
:::

::: {.slide title="Splitting off a validation set"}
每个类别贡献相同数量的验证图像；其余的进入 `train`，
而所有图像都进入 `train_valid`：

@-kaggle-cifar10-organizing-the-dataset-2[15-28]
:::

::: {.slide title="Run the reorg"}
无标签的测试图像进入同一个 `unknown` 文件夹：

@kaggle-cifar10-organizing-the-dataset-3

. . .

@kaggle-cifar10-organizing-the-dataset-4

. . .

@kaggle-cifar10-organizing-the-dataset-5
:::

::: {.slide title="Augmentation pipelines"}
标准配方——训练时随机裁剪、翻转、标准化；
评估时仅做标准化：

@kaggle-cifar10-image-augmentation-1

. . .

@kaggle-cifar10-image-augmentation-2
:::

::: {.slide title="Data loaders" except="jax,tensorflow"}
基于文件夹的数据集 + 增广流水线：

@kaggle-cifar10-reading-the-dataset-1

. . .

@kaggle-cifar10-reading-the-dataset-2
:::

::: {.slide title="Data loaders" only="jax,tensorflow"}
四个划分的基于文件夹的数据集：

@kaggle-cifar10-reading-the-dataset-1
:::

::: {.slide title="Data loaders (cont.)" only="jax,tensorflow"}
分批并挂接增广流水线：

@kaggle-cifar10-reading-the-dataset-2
:::

::: {.slide title="ResNet-18 residual block" only="mxnet"}
从头训练：核心单元是 ResNet 残差块，
两个 3×3 卷积加上一个恒等或 1×1 的捷径连接。

@kaggle-cifar10-defining-the-model-1
:::

::: {.slide title="ResNet-18, trained from scratch" except="mxnet"}
这次不使用迁移学习——CIFAR-10 足够小，
可以从头训练。模型就是 ResNet 章节的
ResNet-18：四个残差阶段将分辨率减半并加宽通道，
然后是全局平均池化，
以及一个输出 10 类 logits 的稠密层。
:::

::: {.slide title="Assembling ResNet-18" only="mxnet"}
四个残差阶段进行下采样并加宽通道；全局平均
池化和一个稠密层输出 10 类 logits：

@kaggle-cifar10-defining-the-model-2
:::

::: {.slide title="Framework model contract"}
`get_net` 返回一个 ResNet-18，它将一个 CIFAR-10 图像小批量
映射为形状为 `(batch, 10)` 的 logits；
交叉熵作为训练损失。

@kaggle-cifar10-defining-the-model-3
:::

::: {.slide title="Training function"}
带动量的 SGD + 权重衰减 + 学习率阶梯衰减是
经典的小图像视觉配方。这个较长的辅助函数主要
是把该配方适配到各个框架，
所以请讲授这个不变的主循环：

- 增广并加载一个小批量；
- 计算 logits 和交叉熵；
- 用动量和权重衰减进行反向传播；
- 按学习率日程步进；
- 记录验证精度用于模型选择。
:::

::: {.slide title="Train"}
验证精度表明增广和学习率日程是否有帮助：

@kaggle-cifar10-training-and-validating-the-model
:::

::: {.slide title="Submit predictions"}
在训练集 + 验证集数据上重新训练，在测试集上运行，
并写出 Kaggle 格式的 CSV：

@-kaggle-cifar10-classifying-the-testing-set-and-submitting-results-on-kaggle
:::

::: {.slide title="Submit predictions (cont.)"}
在所有带标签数据上的重新训练过程：

@!kaggle-cifar10-classifying-the-testing-set-and-submitting-results-on-kaggle
:::

::: {.slide title="Recap"}
- 真实的竞赛流程：下载 → 重新整理文件 →
  增广 → 训练 → 预测 → 提交。
- 在 CIFAR-10 的规模上，增广比调整模型更重要。
- 从头训练的 ResNet-18 + 标准配方是一个强
  基线；本章的技巧（mixup、cutmix、余弦
  日程、更长时间的训练）能把它推得更高。
- 这条流水线可以扩展到 ImageNet——只是模型规模
  和训练时间会改变。
:::
