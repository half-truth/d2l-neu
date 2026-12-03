# 微调（Fine-Tuning）
:label:`sec_fine_tuning`

在前面的章节中，我们讨论了如何在仅有 60000 张图像的 Fashion-MNIST 训练数据集上训练模型。我们也介绍过 ImageNet——学术界使用最广泛的大规模图像数据集，它包含超过 1000 万张图像和 1000 个物体类别。然而，我们通常遇到的数据集规模介于这两个数据集之间。


假设我们想从图像中识别不同种类的椅子，然后向用户推荐购买链接。一种可能的做法是：先确定 100 把常见椅子，为每把椅子从不同角度拍摄 1000 张图像，然后在收集到的图像数据集上训练一个分类模型。虽然这个椅子数据集可能比 Fashion-MNIST 数据集大，但其样本数量仍不到 ImageNet 的十分之一。这可能导致适合 ImageNet 的复杂模型在这个椅子数据集上过拟合。此外，由于训练样本数量有限，训练出的模型精度可能无法满足实际需求。


为了解决上述问题，一个显而易见的办法是收集更多数据。但是，收集和标注数据会耗费大量的时间和金钱。例如，为了收集 ImageNet 数据集，研究人员花费了数百万美元的科研经费。虽然目前的数据收集成本已显著降低，但这一成本仍然不容忽视。


另一种解决方案是应用*迁移学习*（transfer learning），把从*源数据集*（source dataset）学到的知识迁移到*目标数据集*（target dataset）上。例如，虽然 ImageNet 数据集中的大多数图像与椅子毫无关系，但在此数据集上训练的模型可能会提取出更通用的图像特征，从而有助于识别边缘、纹理、形状和物体组成。这些相似的特征可能同样适用于识别椅子。


## 步骤


本节将介绍迁移学习中的一类常用技术：*微调*（fine-tuning）。如 :numref:`fig_finetune` 所示，微调包含以下四个步骤：


1. 在源数据集（例如 ImageNet 数据集）上预训练一个神经网络模型，即*源模型*（source model）。
1. 创建一个新的神经网络模型，即*目标模型*（target model）。它复制了源模型上除输出层外的所有模型设计及其参数。我们假设这些模型参数包含了从源数据集学到的知识，并且这些知识同样适用于目标数据集。我们还假设源模型的输出层与源数据集的标签密切相关，因此在目标模型中不予使用。
1. 向目标模型添加一个输出层，其输出数是目标数据集中的类别数。然后随机初始化该层的模型参数。
1. 在目标数据集（如椅子数据集）上训练目标模型。输出层将从零开始训练，而其余所有层的参数将基于源模型的参数进行微调。

![微调。](../img/finetune.svg)
:label:`fig_finetune`

当目标数据集远小于源数据集时，微调有助于提高模型的泛化能力。


## 热狗识别

让我们通过一个具体的案例来演示微调：热狗识别。我们将在一个小数据集上微调一个 ResNet 模型，该模型已在 ImageNet 数据集上预训练过。这个小数据集包含数千张有热狗和没有热狗的图像。我们将使用微调后的模型从图像中识别热狗。

```{.python .input #fine-tuning-hot-dog-recognition}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #fine-tuning-hot-dog-recognition}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #fine-tuning-hot-dog-recognition}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #fine-tuning-hot-dog-recognition}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #fine-tuning-hot-dog-recognition-1}
#@tab mxnet
import os
```

```{.python .input #fine-tuning-hot-dog-recognition-1}
#@tab pytorch
import os
import torchvision
```

```{.python .input #fine-tuning-hot-dog-recognition-1}
#@tab jax
import os
import tensorflow as tf
from d2l.nnx_resnet import Bottleneck, ResNet50
```

```{.python .input #fine-tuning-hot-dog-recognition-1}
#@tab tensorflow
import keras
import os
```

```{.python .input #fine-tuning-hot-dog-recognition-2}
#@tab jax
# Activation (gradient) checkpointing. Fine-tuning ResNet-50 at batch size 128
# would otherwise hold the whole forward graph's activations live for the
# backward pass (~23 GB). Wrapping each residual block (`Bottleneck`) in
# `nnx.remat` recomputes that block's activations during backprop instead of
# storing them, cutting the peak to ~6 GB. `nnx.remat` propagates state
# correctly, so gradients and batch-norm running statistics are identical to
# the un-checkpointed model.
if not getattr(Bottleneck, '_d2l_remat', False):
    Bottleneck.__call__ = nnx.remat(Bottleneck.__call__)
    Bottleneck._d2l_remat = True
```

### 读取数据集

我们使用的热狗数据集取自网络图像。该数据集包含 1400 张含有热狗的正类图像，以及同样数量的含有其他食物的负类图像。两类各取 1000 张图像用于训练，其余用于测试。


下载并解压数据集后，我们得到 `hotdog/train` 和 `hotdog/test` 两个文件夹。这两个文件夹都有 `hotdog` 和 `not-hotdog` 两个子文件夹，每个子文件夹存放对应类别的图像。

```{.python .input #fine-tuning-reading-the-dataset-1}
#@save
d2l.DATA_HUB['hotdog'] = (d2l.DATA_URL + 'hotdog.zip', 
                         'fba480ffa8aa7e0febbb511d181409f899b9baa5')

data_dir = d2l.download_extract('hotdog')
```

我们创建两个实例，分别读取训练数据集和测试数据集中的所有图像文件。

```{.python .input #fine-tuning-reading-the-dataset-2}
#@tab mxnet
train_imgs = gluon.data.vision.ImageFolderDataset(
    os.path.join(data_dir, 'train'))
test_imgs = gluon.data.vision.ImageFolderDataset(
    os.path.join(data_dir, 'test'))
```

```{.python .input #fine-tuning-reading-the-dataset-2}
#@tab pytorch
train_imgs = torchvision.datasets.ImageFolder(os.path.join(data_dir, 'train'))
test_imgs = torchvision.datasets.ImageFolder(os.path.join(data_dir, 'test'))
```

```{.python .input #fine-tuning-reading-the-dataset-2}
#@tab jax
# Load images as (PIL.Image, label) lists for compatibility with show_images
from PIL import Image as _PILImage
import pathlib

def _load_image_folder(path):
    """Load images from a directory with class subfolders, returning
    a list of (PIL.Image, class_index) tuples."""
    path = pathlib.Path(path)
    class_names = sorted([p.name for p in path.iterdir() if p.is_dir()])
    class_to_idx = {c: i for i, c in enumerate(class_names)}
    items = []
    for cls in class_names:
        for img_path in sorted((path / cls).iterdir()):
            try:
                img = _PILImage.open(str(img_path)).convert('RGB')
                items.append((img, class_to_idx[cls]))
            except Exception:
                continue
    return items

train_imgs = _load_image_folder(os.path.join(data_dir, 'train'))
test_imgs = _load_image_folder(os.path.join(data_dir, 'test'))
```

```{.python .input #fine-tuning-reading-the-dataset-2}
#@tab tensorflow
from PIL import Image as _PILImage
import pathlib

def _load_image_folder(path):
    """Load images from a directory with class subfolders, returning
    a list of (PIL.Image, class_index) tuples."""
    path = pathlib.Path(path)
    class_names = sorted([p.name for p in path.iterdir() if p.is_dir()])
    class_to_idx = {c: i for i, c in enumerate(class_names)}
    items = []
    for cls in class_names:
        for img_path in sorted((path / cls).iterdir()):
            try:
                img = _PILImage.open(str(img_path)).convert('RGB')
                items.append((img, class_to_idx[cls]))
            except Exception:
                continue
    return items

train_imgs = _load_image_folder(os.path.join(data_dir, 'train'))
test_imgs = _load_image_folder(os.path.join(data_dir, 'test'))
```

下面展示了前 8 张正类图像和最后 8 张负类图像。可以看到，这些图像的尺寸和纵横比各不相同。

```{.python .input #fine-tuning-reading-the-dataset-3}
hotdogs = [train_imgs[i][0] for i in range(8)]
not_hotdogs = [train_imgs[-i - 1][0] for i in range(8)]
d2l.show_images(hotdogs + not_hotdogs, 2, 8, scale=1.4);
```

在训练时，我们先从图像中随机裁剪一块随机大小、随机纵横比的区域，然后将这个区域缩放为 $224 \times 224$ 的输入图像。在测试时，我们将图像的高度和宽度都缩放到 256 像素，然后裁剪中央的 $224 \times 224$ 区域作为输入。此外，对于 RGB（红、绿、蓝）三个颜色通道，我们逐通道地对它们的取值做*标准化*（standardize）。具体来说，将通道的每个取值减去该通道的均值，再除以该通道的标准差。

:begin_tab:`jax`
图像在加载时会被缩放到 $256 \times 256$ 像素，因此训练时的裁剪是从中取出固定大小、固定纵横比的随机 $224 \times 224$ 窗口，不再另行缩放。
:end_tab:

:begin_tab:`tensorflow`
图像在加载时会被缩放到 $256 \times 256$ 像素，因此训练时的裁剪是从中取出固定大小、固定纵横比的随机 $224 \times 224$ 窗口，不再另行缩放。
我们不做标准化，而是应用 Keras 的 `resnet50.preprocess_input`，它将 RGB 转换为 BGR 并减去 ImageNet 各通道均值（不除以标准差），这正是预训练 Keras 权重所期望的约定。
:end_tab:



```{.python .input #fine-tuning-reading-the-dataset-4}
#@tab mxnet
# Specify the means and standard deviations of the three RGB channels to
# standardize each channel
normalize = gluon.data.vision.transforms.Normalize(
    [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

train_augs = gluon.data.vision.transforms.Compose([
    gluon.data.vision.transforms.RandomResizedCrop(224),
    gluon.data.vision.transforms.RandomFlipLeftRight(),
    gluon.data.vision.transforms.ToTensor(),
    normalize])

test_augs = gluon.data.vision.transforms.Compose([
    gluon.data.vision.transforms.Resize(256),
    gluon.data.vision.transforms.CenterCrop(224),
    gluon.data.vision.transforms.ToTensor(),
    normalize])
```

```{.python .input #fine-tuning-reading-the-dataset-4}
#@tab pytorch
# Specify the means and standard deviations of the three RGB channels to
# standardize each channel
normalize = torchvision.transforms.Normalize(
    [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

train_augs = torchvision.transforms.Compose([
    torchvision.transforms.RandomResizedCrop(224),
    torchvision.transforms.RandomHorizontalFlip(),
    torchvision.transforms.ToTensor(),
    normalize])

test_augs = torchvision.transforms.Compose([
    torchvision.transforms.Resize([256, 256]),
    torchvision.transforms.CenterCrop(224),
    torchvision.transforms.ToTensor(),
    normalize])
```

```{.python .input #fine-tuning-reading-the-dataset-4}
#@tab jax
# Image preprocessing. We use `tf.image` ops so the pipeline can run
# inside `tf.data.Dataset.map`. The ImageNet RGB mean/std normalization
# matches the preprocessing expected by the pretrained ImageNet ResNet
# weights.
IMG_SIZE = 224
_IMAGENET_MEAN = tf.constant([0.485, 0.456, 0.406], dtype=tf.float32)
_IMAGENET_STD  = tf.constant([0.229, 0.224, 0.225], dtype=tf.float32)

def _normalize(x):
    return (tf.cast(x, tf.float32) / 255.0 - _IMAGENET_MEAN) / _IMAGENET_STD

def train_preprocess(x):
    # `x` is a (256, 256, 3) float32 RGB image with values in [0, 255].
    x = tf.image.random_crop(x, size=(IMG_SIZE, IMG_SIZE, 3))
    x = tf.image.random_flip_left_right(x)
    return _normalize(x)

def test_preprocess(x):
    x = tf.image.resize_with_crop_or_pad(x, IMG_SIZE, IMG_SIZE)
    return _normalize(x)
```

```{.python .input #fine-tuning-reading-the-dataset-4}
#@tab tensorflow
# Plain tf.image / tf.data preprocessing for Keras ResNet50 (NHWC). Keras
# ResNet50 expects its own `preprocess_input` convention, not an RGB
# mean/std normalization.
IMG_SIZE = 224

def _normalize(x):
    return tf.keras.applications.resnet50.preprocess_input(
        tf.cast(x, tf.float32))

def train_augs(x, training=False):
    # Input is (256, 256, 3) — already resized by image_dataset_from_directory.
    x = tf.image.random_crop(x, (IMG_SIZE, IMG_SIZE, 3))
    x = tf.image.random_flip_left_right(x)
    return _normalize(x)

def test_augs(x, training=False):
    # Input is (256, 256, 3) — already resized by image_dataset_from_directory.
    # Center crop to IMG_SIZE x IMG_SIZE.
    off = (256 - IMG_SIZE) // 2
    x = x[off:off + IMG_SIZE, off:off + IMG_SIZE, :]
    return _normalize(x)
```

### 定义和初始化模型

:begin_tab:`mxnet,pytorch`
我们使用在 ImageNet 数据集上预训练的 ResNet-18 作为源模型。这里指定 `pretrained=True`，即可自动下载预训练的模型参数。如果该模型是首次使用，需要连接网络以下载。
:end_tab:

:begin_tab:`jax`
我们使用在 ImageNet 上预训练的 NNX ResNet-50 作为源模型。它来自微软的官方 safetensors 权重，从 Hugging Face 下载后直接映射进有状态的 NNX 模型。如果该模型是首次使用，需要连接网络以下载。
:end_tab:

:begin_tab:`tensorflow`
我们使用在 ImageNet 数据集上预训练的 ResNet-50 作为源模型。（Keras 3 的 `keras.applications` 未提供预训练的 ResNet-18，所以这里使用 ResNet-50。）这里指定 `weights='imagenet'`，即可自动下载预训练的模型参数。如果该模型是首次使用，需要连接网络以下载。
:end_tab:

```{.python .input #fine-tuning-defining-and-initializing-the-model-1}
#@tab mxnet
pretrained_net = gluon.model_zoo.vision.resnet18_v2(pretrained=True)
```

```{.python .input #fine-tuning-defining-and-initializing-the-model-1}
#@tab pytorch
pretrained_net = torchvision.models.resnet18(
    weights=torchvision.models.ResNet18_Weights.DEFAULT)
```

```{.python .input #fine-tuning-defining-and-initializing-the-model-1}
#@tab jax
_dummy = jnp.zeros((1, IMG_SIZE, IMG_SIZE, 3), dtype=jnp.float32)
pretrained_net = ResNet50.from_pretrained()
```

```{.python .input #fine-tuning-defining-and-initializing-the-model-1}
#@tab tensorflow
# Load pretrained ResNet50 (full model with top) to inspect the output layer
pretrained_net = keras.applications.ResNet50(weights='imagenet')
```

:begin_tab:`mxnet`
预训练的源模型实例包含两个成员变量：`features` 和 `output`。前者包含模型除输出层以外的所有层，后者为模型的输出层。这样划分的主要目的是方便对除输出层以外的所有层进行微调。源模型的成员变量 `output` 如下所示。
:end_tab:

:begin_tab:`pytorch`
预训练的源模型实例包含多个特征层和一个输出层 `fc`。这样划分的主要目的是方便对除输出层以外的所有层进行微调。源模型的成员变量 `fc` 如下所示。
:end_tab:

:begin_tab:`jax`
预训练的源模型包含一个卷积主干和一个最终的 `fc` 层（即 1000 类的 ImageNet 分类器）。这样划分的主要目的是方便对除输出层以外的所有层进行微调。源模型分类器权重的形状如下所示。
:end_tab:

:begin_tab:`tensorflow`
`keras.applications` 中预训练的 ResNet50 包含多个特征层和一个输出层。我们将复用这些预训练权重来进行迁移学习。源模型的最后一层如下所示。
:end_tab:

```{.python .input #fine-tuning-defining-and-initializing-the-model-2}
#@tab mxnet
pretrained_net.output
```

```{.python .input #fine-tuning-defining-and-initializing-the-model-2}
#@tab pytorch
pretrained_net.fc
```

```{.python .input #fine-tuning-defining-and-initializing-the-model-2}
#@tab jax
pretrained_net.fc.kernel.shape
```

```{.python .input #fine-tuning-defining-and-initializing-the-model-2}
#@tab tensorflow
pretrained_net.layers[-1]
```

作为一个全连接层，它将 ResNet 最终的全局平均池化输出变换成 ImageNet 数据集的 1000 个类别输出。接下来，我们构造一个新的神经网络作为目标模型。它的定义方式与预训练的源模型相同，只是最后一层的输出数被设置为目标数据集中的类别数（而不是 1000）。

在下面的代码中，目标模型实例 `finetune_net` 输出层之前的模型参数被初始化为源模型对应层的模型参数。由于这些模型参数是在 ImageNet 上预训练得到的，所以是有效的。因此，我们只需使用较小的学习率来*微调*这些预训练参数。相比之下，输出层中的模型参数是随机初始化的，通常需要较大的学习率才能从零开始学习。设基础学习率为 $\eta$，输出层中的模型参数将以 $10\eta$ 的学习率进行迭代。

```{.python .input #fine-tuning-defining-and-initializing-the-model-3}
#@tab mxnet
finetune_net = gluon.model_zoo.vision.resnet18_v2(classes=2)
finetune_net.features = pretrained_net.features
finetune_net.output.initialize(init.Xavier())
# The model parameters in the output layer will be iterated using a learning
# rate ten times greater
for p in finetune_net.output.collect_params().values():
    p.lr_mult = 10
```

```{.python .input #fine-tuning-defining-and-initializing-the-model-3}
#@tab pytorch
finetune_net = torchvision.models.resnet18(
    weights=torchvision.models.ResNet18_Weights.DEFAULT)
finetune_net.fc = nn.Linear(finetune_net.fc.in_features, 2)
nn.init.xavier_uniform_(finetune_net.fc.weight);
```

```{.python .input #fine-tuning-defining-and-initializing-the-model-3}
#@tab jax
finetune_net = ResNet50.from_pretrained()
finetune_net.fc = nnx.Linear(2048, 2, rngs=nnx.Rngs(1))
```

```{.python .input #fine-tuning-defining-and-initializing-the-model-3}
#@tab tensorflow
# Pretrained ResNet50 base (no top) + global average pool + fresh 2-class head
finetune_net = keras.Sequential([
    keras.applications.ResNet50(weights='imagenet', include_top=False,
                                pooling='avg',
                                input_shape=(IMG_SIZE, IMG_SIZE, 3)),
    keras.layers.Dense(2, kernel_initializer='glorot_uniform',
                       name='classifier'),
])
```

### 微调模型

首先，我们定义一个使用微调的训练函数 `train_fine_tuning`，以便它可以被多次调用。

```{.python .input #fine-tuning-fine-tuning-the-model-1}
#@tab mxnet
def train_fine_tuning(net, learning_rate, batch_size=128, num_epochs=5):
    train_iter = gluon.data.DataLoader(
        train_imgs.transform_first(train_augs), batch_size, shuffle=True)
    test_iter = gluon.data.DataLoader(
        test_imgs.transform_first(test_augs), batch_size)
    devices = d2l.try_all_gpus()
    net.reset_device(devices)
    net.hybridize()
    loss = gluon.loss.SoftmaxCrossEntropyLoss()
    trainer = gluon.Trainer(net.collect_params(), 'sgd', {
        'learning_rate': learning_rate, 'wd': 0.001})
    d2l.train_ch13(net, train_iter, test_iter, loss, trainer, num_epochs,
                   devices)
```

```{.python .input #fine-tuning-fine-tuning-the-model-1}
#@tab pytorch
# If `param_group=True`, the model parameters in the output layer will be
# updated using a learning rate ten times greater
def train_fine_tuning(net, learning_rate, batch_size=128, num_epochs=5,
                      param_group=True):
    train_iter = torch.utils.data.DataLoader(torchvision.datasets.ImageFolder(
        os.path.join(data_dir, 'train'), transform=train_augs),
        batch_size=batch_size, shuffle=True)
    test_iter = torch.utils.data.DataLoader(torchvision.datasets.ImageFolder(
        os.path.join(data_dir, 'test'), transform=test_augs),
        batch_size=batch_size)
    devices = d2l.try_all_gpus()
    loss = nn.CrossEntropyLoss(reduction="none")
    if param_group:
        params_1x = [param for name, param in net.named_parameters()
             if name not in ["fc.weight", "fc.bias"]]
        trainer = torch.optim.SGD([{'params': params_1x},
                                   {'params': net.fc.parameters(),
                                    'lr': learning_rate * 10}],
                                lr=learning_rate, weight_decay=0.001)
    else:
        trainer = torch.optim.SGD(net.parameters(), lr=learning_rate,
                                  weight_decay=0.001)    
    d2l.train_ch13(net, train_iter, test_iter, loss, trainer, num_epochs,
                   devices)
```

```{.python .input #fine-tuning-fine-tuning-the-model-1}
#@tab jax
def _make_tf_dataset(img_dir, preprocess, batch_size, shuffle=False):
    """Create a tf.data.Dataset from an image folder directory."""
    ds = tf.keras.utils.image_dataset_from_directory(
        img_dir, label_mode='int', image_size=(256, 256),
        batch_size=None, shuffle=shuffle)
    ds = ds.map(lambda x, y: (preprocess(x), y),
                num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds

# If `param_group=True`, the head learns ten times faster than the
# pretrained backbone; otherwise all parameters are trained at the same rate
# (used for `scratch_net`).
def train_fine_tuning(net, learning_rate, batch_size=128, num_epochs=5,
                      param_group=True, update_batch_stats=False,
                      momentum=0.0):
    train_ds = _make_tf_dataset(os.path.join(data_dir, 'train'),
                                train_preprocess, batch_size, shuffle=True)
    test_ds = _make_tf_dataset(os.path.join(data_dir, 'test'),
                               test_preprocess, batch_size, shuffle=False)

    # Per-parameter learning rate: 10x for the new classifier, 1x for the
    # pretrained backbone. Use a label tree to drive optax.multi_transform.
    # Weight decay and optional momentum follow the comparison recipes below.
    if param_group:
        def labels(params):
            return jax.tree_util.tree_map_with_path(
                lambda path, _: ('head' if any(
                    (getattr(p, 'key', None) == 'fc' or
                     getattr(p, 'name', None) == 'fc') for p in path)
                                 else 'base'), params)
        tx = optax.multi_transform(
            {'head': optax.chain(
                 optax.add_decayed_weights(0.001),
                 optax.sgd(learning_rate * 10, momentum=momentum)),
             'base': optax.chain(
                 optax.add_decayed_weights(0.001),
                 optax.sgd(learning_rate, momentum=momentum))},
            labels)
    else:
        tx = optax.chain(
            optax.add_decayed_weights(0.001),
            optax.sgd(learning_rate, momentum=momentum))
    optimizer = nnx.Optimizer(net, tx, wrt=nnx.Param)
    train_net = nnx.view(net, use_running_average=not update_batch_stats,
                         raise_if_not_found=False)
    eval_net = nnx.view(net, use_running_average=True,
                        raise_if_not_found=False)

    @nnx.jit
    def train_step(model, optimizer, x, y):
        def loss_fn(model):
            logits = model(x)
            loss = optax.softmax_cross_entropy_with_integer_labels(
                logits, y).mean()
            return loss, logits
        (loss, logits), grads = nnx.value_and_grad(
            loss_fn, has_aux=True)(model)
        optimizer.update(model, grads)
        acc = (jnp.argmax(logits, axis=-1) == y).mean()
        return loss, acc

    @nnx.jit
    def eval_step(model, x, y):
        logits = model(x)
        return (jnp.argmax(logits, axis=-1) == y).sum()

    for epoch in range(num_epochs):
        total_loss, total_acc, n_train = jnp.array(0.0), jnp.array(0.0), 0
        for x, y in train_ds:
            x = jnp.asarray(x.numpy()); y = jnp.asarray(y.numpy())
            loss, acc = train_step(train_net, optimizer, x, y)
            total_loss += loss * len(y)  # Weight each minibatch by its size
            total_acc += acc * len(y)
            n_train += len(y)
        test_correct, test_examples = jnp.array(0), 0
        for x, y in test_ds:
            x = jnp.asarray(x.numpy()); y = jnp.asarray(y.numpy())
            test_correct += eval_step(eval_net, x, y)
            test_examples += len(y)
        total_loss, total_acc, test_correct = jax.device_get(
            (total_loss, total_acc, test_correct))
        print(f'epoch {epoch + 1}, loss {float(total_loss) / n_train:.3f}, '
              f'train acc {float(total_acc) / n_train:.3f}, '
              f'test acc {float(test_correct) / max(test_examples, 1):.3f}')

    return net
```

```{.python .input #fine-tuning-fine-tuning-the-model-1}
#@tab tensorflow
def _make_tf_dataset(img_dir, augs, batch_size, shuffle=False):
    """Create a tf.data.Dataset from an image folder using Keras pipelines."""
    ds = keras.utils.image_dataset_from_directory(
        img_dir, label_mode='int', image_size=(256, 256),
        batch_size=None, shuffle=shuffle)
    ds = ds.map(lambda x, y: (augs(x, training=True), y),
                num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds

def _checkpointed_backbone(base):
    """Run the ResNet50 convolutional backbone with per-residual-block
    activation checkpointing. A plain `tf.GradientTape` over ResNet-50 at batch
    size 128 keeps every layer's activations live for the backward pass (~22 GB
    of GPU memory). Splitting the backbone into its 16 residual blocks and
    wrapping each in `tf.recompute_grad` recomputes a block's activations during
    backprop instead of storing them, dropping the peak to a few GB. The
    gradients are unchanged -- activations are simply traded for a little extra
    compute. Returns a callable `fn(x, training) -> 2048-d pooled features`."""
    boundaries = ['pool1_pool'] + [l.name for l in base.layers
                                   if l.name.endswith('_out')]
    segments = [keras.Model(base.input, base.get_layer(boundaries[0]).output)]
    for a, b in zip(boundaries[:-1], boundaries[1:]):
        segments.append(keras.Model(base.get_layer(a).output,
                                    base.get_layer(b).output))
    pool = keras.layers.GlobalAveragePooling2D()
    def forward(x, training=False):
        h = x
        for seg in segments:
            h = tf.recompute_grad(
                lambda t, seg=seg: seg(t, training=training))(h)
        return pool(h)
    return forward

# If `param_group=True`, the head (classifier Dense) learns ten times
# faster than the backbone. `momentum` is forwarded to both SGD optimizers; the
# from-scratch baseline uses momentum=0.9 because plain SGD cannot train a
# randomly-initialised ResNet-50 on 2 000 images in five epochs.
def train_fine_tuning(net, learning_rate, batch_size=128, num_epochs=5,
                      param_group=True, momentum=0.0):
    train_ds = _make_tf_dataset(os.path.join(data_dir, 'train'),
                                train_augs, batch_size, shuffle=True)
    test_ds  = _make_tf_dataset(os.path.join(data_dir, 'test'),
                                test_augs, batch_size, shuffle=False)
    # Backbone always trainable; discriminative LR (head at 10x) applied
    # by routing gradients to two separate optimizers below.
    net.layers[0].trainable = True
    # Running averages of the batch statistics decay 0.9 per step (the
    # Keras default is 0.99). tf.recompute_grad runs the forward pass twice
    # per step, so the averages update twice: 0.9 ** 0.5 per update
    for layer in net.layers[0].layers:
        if isinstance(layer, keras.layers.BatchNormalization):
            layer.momentum = 0.9 ** 0.5
    head_layer = net.layers[-1]
    head_vars = head_layer.trainable_variables
    head_var_ids = {id(v) for v in head_vars}
    # Activation-checkpointed backbone (see `_checkpointed_backbone`); the
    # classifier head is applied to its pooled features. Training still runs
    # over `net.trainable_variables`, so the discriminative-LR split is intact.
    backbone = _checkpointed_backbone(net.layers[0])

    opt_head = keras.optimizers.SGD(
        learning_rate=learning_rate * (10 if param_group else 1),
        momentum=momentum, weight_decay=0.001)
    opt_base = keras.optimizers.SGD(
        learning_rate=learning_rate,
        momentum=momentum, weight_decay=0.001)
    loss_fn = keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    acc_metric = keras.metrics.SparseCategoricalAccuracy()
    val_acc_metric = keras.metrics.SparseCategoricalAccuracy()

    @tf.function
    def train_step(x, y):
        with tf.GradientTape() as tape:
            logits = head_layer(backbone(x, training=True))
            loss = loss_fn(y, logits)
        grads = tape.gradient(loss, net.trainable_variables)
        head_pairs, base_pairs = [], []
        for g, v in zip(grads, net.trainable_variables):
            if g is None:
                continue
            (head_pairs if id(v) in head_var_ids
             else base_pairs).append((g, v))
        if head_pairs:
            opt_head.apply_gradients(head_pairs)
        if base_pairs:
            opt_base.apply_gradients(base_pairs)
        acc_metric.update_state(y, logits)
        return loss

    @tf.function
    def test_step(x, y):
        logits = net(x, training=False)
        val_acc_metric.update_state(y, logits)

    for epoch in range(num_epochs):
        acc_metric.reset_state()
        val_acc_metric.reset_state()
        total_loss, n_train = 0.0, 0
        for x, y in train_ds:  # Weight each minibatch by its size
            total_loss += float(train_step(x, y)) * len(y); n_train += len(y)
        for x, y in test_ds:
            test_step(x, y)
        print(f'epoch {epoch + 1}, loss {total_loss / max(n_train, 1):.3f}, '
              f'train acc {float(acc_metric.result()):.3f}, '
              f'test acc {float(val_acc_metric.result()):.3f}')
```

我们把基础学习率设为一个较小的值，以便*微调*通过预训练获得的模型参数。根据前文的设置，我们将以十倍于基础学习率的学习率从零开始训练目标模型的输出层参数。

```{.python .input #fine-tuning-fine-tuning-the-model-2}
#@tab mxnet
# lr divided by batch_size: gluon Trainer no longer rescales (issue 7 fix in d2l.train_batch_ch13)
train_fine_tuning(finetune_net, 7.8125e-5)
```

```{.python .input #fine-tuning-fine-tuning-the-model-2}
#@tab pytorch
train_fine_tuning(finetune_net, 5e-5)
```

```{.python .input #fine-tuning-fine-tuning-the-model-2}
#@tab jax
print('fine-tuned model')
finetune_net = train_fine_tuning(finetune_net, 1e-4, momentum=0.9)
```

```{.python .input #fine-tuning-fine-tuning-the-model-2}
#@tab tensorflow
train_fine_tuning(finetune_net, 5e-5, momentum=0.9)
```

作为对比，我们定义一个相同的模型，但将其所有模型参数都初始化为随机值。由于整个模型需要从头训练，我们可以使用较大的学习率。

```{.python .input #fine-tuning-fine-tuning-the-model-3}
#@tab mxnet
scratch_net = gluon.model_zoo.vision.resnet18_v2(classes=2)
scratch_net.initialize(init=init.Xavier())
# lr divided by batch_size: gluon Trainer no longer rescales (issue 7 fix in d2l.train_batch_ch13)
train_fine_tuning(scratch_net, 7.8125e-4)
```

```{.python .input #fine-tuning-fine-tuning-the-model-3}
#@tab pytorch
scratch_net = torchvision.models.resnet18()
scratch_net.fc = nn.Linear(scratch_net.fc.in_features, 2)
train_fine_tuning(scratch_net, 5e-4, param_group=False)
```

```{.python .input #fine-tuning-fine-tuning-the-model-3}
#@tab jax
print('scratch baseline')
scratch_net = ResNet50(num_classes=2, rngs=nnx.Rngs(2))
scratch_net = train_fine_tuning(
    scratch_net, 1e-3, num_epochs=6, param_group=False,
    update_batch_stats=True, momentum=0.9)
```

```{.python .input #fine-tuning-fine-tuning-the-model-3}
#@tab tensorflow
# Train from scratch: same architecture but with random (no-pretrain) weights.
scratch_base = keras.applications.ResNet50(
    weights=None, include_top=False, pooling='avg',
    input_shape=(IMG_SIZE, IMG_SIZE, 3))
scratch_net = keras.Sequential([
    scratch_base,
    keras.layers.Dense(2, kernel_initializer='glorot_uniform',
                       name='classifier'),
])
# Plain SGD (momentum=0) cannot train a randomly-initialised ResNet-50 on
# 2 000 images in five epochs, so we use SGD with momentum=0.9 and a single
# uniform learning rate (no head/backbone split) for the from-scratch run.
train_fine_tuning(scratch_net, 1e-3, param_group=False, momentum=0.9)
```

可以看到，微调后的模型在更少的轮次内就达到了较高的精度，因为它的初始参数值已经编码了有用的视觉特征。


## 小结

* 迁移学习将知识从源数据集迁移到目标数据集。微调是迁移学习的常用技术。
* 目标模型复制了源模型除输出层外的所有模型设计及其参数，并基于目标数据集对这些参数进行微调。相比之下，目标模型的输出层需要从头开始训练。
* 一般来说，微调参数使用较小的学习率，而从头训练输出层可以使用较大的学习率。


## 练习

1. 不断增大 `finetune_net` 的学习率，模型的精度会如何变化？
2. 在对比实验中进一步调整 `finetune_net` 和 `scratch_net` 的超参数，两者的精度还会有差异吗？
3. 将 `finetune_net` 输出层之前的参数设置为源模型的参数，并在训练中*不*更新它们，模型的精度会如何变化？你可以使用下面的代码。

```{.python .input #fine-tuning-exercises-1}
#@tab mxnet
for p in finetune_net.features.collect_params().values():
    p.grad_req = 'null'
```

```{.python .input #fine-tuning-exercises-1}
#@tab pytorch
for param in finetune_net.parameters():
    param.requires_grad = False
```

```{.python .input #fine-tuning-exercises-1}
#@tab jax
# Freeze the pretrained ResNet-50 backbone; only the new `fc` head
# is updated by setting the optimizer learning rate of every other parameter
# to zero. For example, modify `train_fine_tuning` to use:
#   optax.multi_transform(
#       {'head': optax.sgd(lr * 10, momentum=0.9),
#        'base': optax.set_to_zero()},
#       labels)
```

```{.python .input #fine-tuning-exercises-1}
#@tab tensorflow
# Freeze the ResNet50 backbone (layer 0 of the Sequential); only head trains.
finetune_net.layers[0].trainable = False
```

4. 事实上，`ImageNet` 数据集中有一个"hotdog"类。它在输出层中对应的权重参数可以通过下面的代码获得。我们应该如何利用这个权重参数？

```{.python .input #fine-tuning-exercises-2}
#@tab mxnet
weight = pretrained_net.output.weight
hotdog_w = mnp.split(weight.data(), 1000, axis=0)[713]
hotdog_w.shape
```

```{.python .input #fine-tuning-exercises-2}
#@tab pytorch
weight = pretrained_net.fc.weight
hotdog_w = torch.split(weight.data, 1, dim=0)[934]
hotdog_w.shape
```

```{.python .input #fine-tuning-exercises-2}
#@tab jax
# The pretrained classifier maps 2048-dimensional features to 1000 classes.
weight = pretrained_net.fc.kernel[...]  # Shape: (2048, 1000)
hotdog_w = weight[:, 934]
hotdog_w.shape
```

```{.python .input #fine-tuning-exercises-2}
#@tab tensorflow
weight = pretrained_net.layers[-1].get_weights()[0]  # Shape: (2048, 1000)
hotdog_w = weight[:, 934]
hotdog_w.shape
```

:begin_tab:`mxnet,pytorch`
5. `train_augs` 应用 `RandomResizedCrop(224)`，其默认行为是从 $[0.08, 1]$ 中均匀抽取裁剪区域占图像面积的比例 $s$，并将裁剪区域缩放为 $224 \times 224$ 像素；而 `test_augs` 将图像缩放为 $256 \times 256$ 像素并保留中央的 $224 \times 224$ 像素。忽略裁剪的随机纵横比，设图像是边长为 $L$ 的正方形。
    1. 证明：原图中边长为 $\ell$ 的物体，在训练时呈现的边长为 $224\ell/(\sqrt{s}L)$，在测试时呈现的边长为 $256\ell/L$。
    1. 计算训练时物体尺寸与测试时物体尺寸之比的期望 $\mathbb{E}_s[224/(256\sqrt{s})]$。对网络而言，训练时物体看起来更大还是更小？倍数是多少？
    1. 应将测试图像缩放到多大的边长 $R$，才能在平均意义上消除这种不匹配？解释为什么 ResNet 无需对网络做任何改动即可接受更大的输入。
    1. 假设 `train_augs` 改为从缩放到 $256 \times 256$ 像素的图像中随机裁剪 $224 \times 224$ 的窗口，还会有同样的不匹配吗？它会为此付出什么代价？
:end_tab:

:begin_tab:`jax,tensorflow`
5. `train_augs` 从缩放到 $256 \times 256$ 像素的图像中随机裁剪一个 $224 \times 224$ 的窗口，而 `test_augs` 保留同一缩放后图像中央的 $224 \times 224$ 像素。一种常见的替代做法——torchvision 中的 `RandomResizedCrop(224)`——是从 $[0.08, 1]$ 中均匀抽取裁剪区域占图像面积的比例 $s$，并将裁剪区域缩放为 $224 \times 224$ 像素。忽略裁剪的随机纵横比，设图像是边长为 $L$ 的正方形。
    1. 证明：使用 `RandomResizedCrop(224)` 时，原图中边长为 $\ell$ 的物体，在训练时呈现的边长为 $224\ell/(\sqrt{s}L)$，在测试时呈现的边长为 $256\ell/L$。
    1. 计算训练时物体尺寸与测试时物体尺寸之比的期望 $\mathbb{E}_s[224/(256\sqrt{s})]$。对网络而言，训练时物体看起来更大还是更小？倍数是多少？
    1. 应将测试图像缩放到多大的边长 $R$，才能在平均意义上消除这种不匹配？解释为什么 ResNet 无需对网络做任何改动即可接受更大的输入。
    1. 本节采用的裁剪方式有同样的不匹配吗？它会为此付出什么代价？
:end_tab:

6. 当目标数据集很小时，微调的收益最大。在每类 100、250、500、1000 张训练图像的类别均衡随机子集上（测试集保持不变）分别重新训练一份新的 `finetune_net` 和 `scratch_net`。对于较小的子集，增大 `num_epochs`，使每次运行产生的 minibatch 更新次数与在完整训练集上的运行大致相同。在对数坐标轴上绘制两个模型的测试精度随训练图像数量的变化曲线。`scratch_net` 每类需要多少张图像，才能达到（如果能达到的话）`finetune_net` 用每类 100 张图像达到的精度？

:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/368)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/1439)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/1439)
:end_tab:

:begin_tab:`tensorflow`
[Discussions](https://d2l.discourse.group/t/1439)
:end_tab:

<!-- slides -->

::: {.slide title="微调（Fine-Tuning）"}
你很少会从零开始训练一个视觉模型。
**迁移学习**（transfer learning）——从在一个大数据集
（ImageNet）上预训练的权重出发，再适配到你的小数据集上——
是默认的做法。

![微调：预训练的主干 + 针对新任务的头部。](../img/finetune.svg){width=82%}
:::

::: {.slide title="标准流程"}
1. 取一个预训练网络（ResNet、ViT 等）。
2. 把输出层换成适合你任务的头部。
3. 可选择冻结前面的层；训练其余部分。
4. 预训练部分用小学习率，新的
   头部用较大学习率。
:::

::: {.slide title="实验设置"}
@fine-tuning-hot-dog-recognition
:::

::: {.slide title="热狗数据集" except="jax,tensorflow"}
一个很小的二分类数据集（热狗 / 不是热
狗）——规模太小，不足以从头训练 CNN，
却非常适合迁移学习：

@fine-tuning-reading-the-dataset-1

. . .

@fine-tuning-reading-the-dataset-2
:::

::: {.slide title="热狗数据集" only="jax,tensorflow"}
一个很小的二分类数据集（热狗 / 不是热
狗）——规模太小，不足以从头训练 CNN，
却非常适合迁移学习：

@fine-tuning-reading-the-dataset-1
:::

::: {.slide title="热狗数据集（续）" only="jax,tensorflow"}
@-fine-tuning-reading-the-dataset-2
:::

::: {.slide title="热狗与非热狗"}
前 8 张正类和最后 8 张负类训练图像；
尺寸和纵横比各不相同：

@fine-tuning-reading-the-dataset-3
:::

::: {.slide title="数据增广流水线"}
训练用随机大小裁剪 + 翻转，评估用中心裁剪，
并使用预训练模型所期望的预处理：

@fine-tuning-reading-the-dataset-4
:::

::: {.slide title="查看预训练头部"}
源模型是为 1000 个 ImageNet 类别训练的。
它的卷积主体可以复用；最后的分类器是任务相关的，
将被替换：

@fine-tuning-defining-and-initializing-the-model-1
:::

::: {.slide title="替换任务头部"}
创建一个目标模型，具有相同的预训练主干和
一个随机初始化的 2 类分类器，用于区分热狗与非热狗：

@fine-tuning-defining-and-initializing-the-model-2
:::

::: {.slide title="判别式学习率"}
设 $\theta_b$ 为预训练主干参数，
$\theta_h$ 为新的头部。对 $\theta_b$ 使用较小的步长，
对 $\theta_h$ 使用较大的步长：

$$\eta_b = \eta,\qquad \eta_h = 10\eta.$$

@fine-tuning-defining-and-initializing-the-model-3
:::

::: {.slide title="训练辅助函数"}
这个辅助函数隐藏了框架细节：参数分组、
优化器构建、指标记录，以及
从头训练/微调的开关。其四步模式是：

- 构建预训练主干和新头部；
- 为主干参数分配较小的学习率；
- 为随机初始化的头部分配较大的学习率；
- 训练并与从头训练的基线比较。
:::

::: {.slide title="运行微调"}
使用匹配的 ImageNet 预处理和较小的基础学习率，
预训练模型应该能很快达到可用的精度。
重点不只是更高的最终分数；它所耗费的数据和算力
远少于冷启动训练同一个网络。

@fine-tuning-fine-tuning-the-model-2
:::

::: {.slide title="从头训练的基线"}
相同的架构，没有预训练。在这个小数据集上
差得多——这说明了为什么迁移学习是默认做法：

@fine-tuning-fine-tuning-the-model-3
:::

::: {.slide title="可以尝试的变化"}
自然的消融实验：冻结更多或更少的层，
改变主干/头部的学习率之比，并与源 ImageNet
"hotdog" 类的权重进行比较。

@fine-tuning-exercises-1

. . .

@fine-tuning-exercises-2
:::

::: {.slide title="回顾"}
- 迁移学习：预训练主干 + 新头部；
  在小/中型数据集上几乎总是胜过从头训练。
- 主干使用小学习率（比头部学习率小 10×–100×）
  ——预训练特征只需轻微调整。
- 让输入预处理（均值/标准差标准化、输入尺寸，或
  模型专属的 `preprocess_input`）与预训练模型的
  期望保持一致。
- 现代变体：特征提取器模式（冻结除头部外的
  一切）、全量微调（所有参数都训练）、
  参数高效方法（LoRA、适配器）。
:::
