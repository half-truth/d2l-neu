# 图像增强
:label:`sec_image_augmentation`

在 :numref:`sec_alexnet` 中，我们提到大型数据集是深度神经网络在各类应用中取得成功的前提条件。*图像增强*（image augmentation）通过对训练图像进行一系列随机改变，生成相似但不相同的训练样本，从而扩充训练集的规模。另一种理解图像增强的出发点是：对训练样本的随机调整可以让模型不再过度依赖某些特定属性，从而提升其泛化能力。例如，我们可以用不同方式裁剪图像，使感兴趣的对象出现在不同的位置，以此降低模型对对象位置的依赖。我们还可以调整亮度和颜色等因素，降低模型对颜色的敏感度。可以认为，图像增强对当时 AlexNet 的成功功不可没。本节我们将讨论这种在计算机视觉中被广泛使用的技术。

```{.python .input #image-augmentation-setup}
#@tab jax
# Disable XLA's convolution autotuning. For this ResNet-18 / batch-256 training
# step the autotuner selects algorithms whose scratch reserves ~8.1 GiB of GPU
# memory; the default (non-tuned) algorithm computes exactly the same result
# with far less workspace (~3 GiB true footprint). JAX reads XLA_FLAGS once,
# when it starts, so this cell runs before the imports.
import os
os.environ['XLA_FLAGS'] = (os.environ.get('XLA_FLAGS', '') +
                           ' --xla_gpu_autotune_level=0').strip()
```

```{.python .input #image-augmentation-setup}
#@tab tensorflow
# cuDNN's convolution autotuner allocates large transient scratch buffers when
# the input's batch dimension is dynamic -- here the tf.data loader yields a
# variable-size final batch -- spiking the reserved footprint to ~8.6 GiB for
# this ResNet-18 / batch-256 training step. Disabling autotuning falls back to
# cuDNN's default low-memory algorithm (same result), and we cap the workspace
# as a backstop; the true footprint drops to ~4.5 GiB. TensorFlow reads these
# variables when it starts cuDNN, so this cell runs before the imports.
import os
os.environ['TF_CUDNN_USE_AUTOTUNE'] = '0'
os.environ['TF_CUDNN_WORKSPACE_LIMIT_IN_MB'] = '2048'
```

```{.python .input #image-augmentation}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #image-augmentation}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #image-augmentation}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #image-augmentation}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #image-augmentation-1}
#@tab jax
import tensorflow as tf
```

```{.python .input #image-augmentation-1}
#@tab tensorflow
import keras
from PIL import Image
```

```{.python .input #image-augmentation-1}
#@tab mxnet
from mxnet import image
```

```{.python .input #image-augmentation-1}
#@tab pytorch
import torchvision
import warnings
```

```{.python .input #image-augmentation-2}
#@tab pytorch
warnings.filterwarnings('ignore', message='.*dtype.*align.*',
                        category=np.exceptions.VisibleDeprecationWarning)
```

## 常用的图像增强方法

在研究常用的图像增强方法之前，我们以下面这张 $400\times 500$ 的图像为例。

```{.python .input #image-augmentation-common-image-augmentation-methods-1}
#@tab mxnet
d2l.set_figsize()
img = image.imread('../img/cat1.jpg')
d2l.plt.imshow(img.asnumpy());
```

```{.python .input #image-augmentation-common-image-augmentation-methods-1}
#@tab pytorch
d2l.set_figsize()
img = d2l.Image.open('../img/cat1.jpg')
d2l.plt.imshow(img);
```

```{.python .input #image-augmentation-common-image-augmentation-methods-1}
#@tab jax
from PIL import Image
d2l.set_figsize()
img = Image.open('../img/cat1.jpg')
d2l.plt.imshow(img);
```

```{.python .input #image-augmentation-common-image-augmentation-methods-1}
#@tab tensorflow
d2l.set_figsize()
img = Image.open('../img/cat1.jpg')
d2l.plt.imshow(img);
```

大多数图像增强方法都带有一定的随机性。为了便于观察图像增强的效果，接下来我们定义一个辅助函数 `apply`。该函数对输入图像 `img` 多次运行图像增强方法 `aug`，并展示所有结果。

```{.python .input #image-augmentation-common-image-augmentation-methods-2}
def apply(img, aug, num_rows=2, num_cols=4, scale=1.5):
    Y = [aug(img) for _ in range(num_rows * num_cols)]
    d2l.show_images(Y, num_rows, num_cols, scale=scale)
```

### 翻转和裁剪

:begin_tab:`mxnet`
左右翻转图像通常不改变对象的类别。这是最早且使用最广泛的图像增强方法之一。接下来，我们使用 `transforms` 模块创建 `RandomFlipLeftRight` 实例，它以 50% 的概率将图像左右翻转。
:end_tab:

:begin_tab:`pytorch`
左右翻转图像通常不改变对象的类别。这是最早且使用最广泛的图像增强方法之一。接下来，我们使用 `transforms` 模块创建 `RandomHorizontalFlip` 实例，它以 50% 的概率将图像左右翻转。
:end_tab:

:begin_tab:`jax`
左右翻转图像通常不改变对象的类别。这是最早且使用最广泛的图像增强方法之一。接下来，我们使用 `tf.image` 定义一个 `RandomHorizontalFlip` 函数，它以 50% 的概率将图像左右翻转。我们会根据需要在 PIL 图像和 TensorFlow 张量之间进行转换。
:end_tab:

:begin_tab:`tensorflow`
左右翻转图像通常不改变对象的类别。这是最早且使用最广泛的图像增强方法之一。接下来，我们使用 `tf.image` 定义一个 `RandomHorizontalFlip` 函数，它以 50% 的概率将图像左右翻转。我们会根据需要在 PIL 图像和 TensorFlow 张量之间进行转换。
:end_tab:

```{.python .input #image-augmentation-flipping-and-cropping-1}
#@tab mxnet
apply(img, gluon.data.vision.transforms.RandomFlipLeftRight())
```

```{.python .input #image-augmentation-flipping-and-cropping-1}
#@tab pytorch
apply(img, torchvision.transforms.RandomHorizontalFlip())
```

```{.python .input #image-augmentation-flipping-and-cropping-1}
#@tab jax
def RandomHorizontalFlip():
    def aug(img):
        img_tf = tf.constant(np.array(img))
        img_tf = tf.image.random_flip_left_right(img_tf)
        return Image.fromarray(img_tf.numpy())
    return aug

apply(img, RandomHorizontalFlip())
```

```{.python .input #image-augmentation-flipping-and-cropping-1}
#@tab tensorflow
def RandomHorizontalFlip():
    def aug(img):
        img_tf = tf.constant(np.array(img))
        img_tf = tf.image.random_flip_left_right(img_tf)
        return Image.fromarray(img_tf.numpy())
    return aug

apply(img, RandomHorizontalFlip())
```

:begin_tab:`mxnet`
上下翻转不如左右翻转常用。但至少对于这张示例图像而言，上下翻转并不会妨碍识别。接下来，我们创建一个 `RandomFlipTopBottom` 实例，它以 50% 的概率将图像上下翻转。
:end_tab:

:begin_tab:`pytorch`
上下翻转不如左右翻转常用。但至少对于这张示例图像而言，上下翻转并不会妨碍识别。接下来，我们创建一个 `RandomVerticalFlip` 实例，它以 50% 的概率将图像上下翻转。
:end_tab:

:begin_tab:`jax`
上下翻转不如左右翻转常用。但至少对于这张示例图像而言，上下翻转并不会妨碍识别。接下来，我们创建一个 `RandomVerticalFlip` 函数，它以 50% 的概率将图像上下翻转。
:end_tab:

:begin_tab:`tensorflow`
上下翻转不如左右翻转常用。但至少对于这张示例图像而言，上下翻转并不会妨碍识别。接下来，我们创建一个 `RandomVerticalFlip` 函数，它以 50% 的概率将图像上下翻转。
:end_tab:

```{.python .input #image-augmentation-flipping-and-cropping-2}
#@tab mxnet
apply(img, gluon.data.vision.transforms.RandomFlipTopBottom())
```

```{.python .input #image-augmentation-flipping-and-cropping-2}
#@tab pytorch
apply(img, torchvision.transforms.RandomVerticalFlip())
```

```{.python .input #image-augmentation-flipping-and-cropping-2}
#@tab jax
def RandomVerticalFlip():
    def aug(img):
        img_tf = tf.constant(np.array(img))
        img_tf = tf.image.random_flip_up_down(img_tf)
        return Image.fromarray(img_tf.numpy())
    return aug

apply(img, RandomVerticalFlip())
```

```{.python .input #image-augmentation-flipping-and-cropping-2}
#@tab tensorflow
def RandomVerticalFlip():
    def aug(img):
        img_tf = tf.constant(np.array(img))
        img_tf = tf.image.random_flip_up_down(img_tf)
        return Image.fromarray(img_tf.numpy())
    return aug

apply(img, RandomVerticalFlip())
```

在我们使用的示例图像中，猫位于图像的中央，但一般情况下未必如此。在 :numref:`sec_pooling` 中，我们曾解释过池化层可以降低卷积层对目标位置的敏感度。此外，我们还可以对图像进行随机裁剪，使对象以不同的尺度出现在图像的不同位置，这同样可以降低模型对目标位置的敏感度。

在下面的代码中，我们每次随机裁剪一块面积为原图面积 $10\% \sim 100\%$ 的区域，该区域宽高比随机取自 $0.5 \sim 2$。然后，该区域的宽和高均被缩放到 200 像素。除非特别说明，本节中 $a$ 和 $b$ 之间的随机数指从区间 $[a, b]$ 中随机均匀采样得到的连续值。

```{.python .input #image-augmentation-flipping-and-cropping-3}
#@tab mxnet
shape_aug = gluon.data.vision.transforms.RandomResizedCrop(
    (200, 200), scale=(0.1, 1), ratio=(0.5, 2))
apply(img, shape_aug)
```

```{.python .input #image-augmentation-flipping-and-cropping-3}
#@tab pytorch
shape_aug = torchvision.transforms.RandomResizedCrop(
    (200, 200), scale=(0.1, 1), ratio=(0.5, 2))
apply(img, shape_aug)
```

```{.python .input #image-augmentation-flipping-and-cropping-3}
#@tab jax
def RandomResizedCrop(size, scale=(0.1, 1), ratio=(0.5, 2)):
    target_h, target_w = size
    def aug(img):
        img_tf = tf.constant(np.array(img))
        h, w = tf.shape(img_tf)[0], tf.shape(img_tf)[1]
        area = tf.cast(h * w, tf.float32)
        log_ratio = (tf.math.log(float(ratio[0])), tf.math.log(float(ratio[1])))
        target_area = tf.random.uniform([], scale[0], scale[1]) * area
        aspect = tf.exp(tf.random.uniform([], log_ratio[0], log_ratio[1]))
        crop_h = tf.cast(tf.round(tf.sqrt(target_area / aspect)), tf.int32)
        crop_w = tf.cast(tf.round(tf.sqrt(target_area * aspect)), tf.int32)
        crop_h = tf.minimum(crop_h, h)
        crop_w = tf.minimum(crop_w, w)
        offset_h = tf.random.uniform([], 0, h - crop_h + 1, dtype=tf.int32)
        offset_w = tf.random.uniform([], 0, w - crop_w + 1, dtype=tf.int32)
        img_tf = tf.image.crop_to_bounding_box(img_tf, offset_h, offset_w,
                                                crop_h, crop_w)
        img_tf = tf.cast(img_tf, tf.float32)
        img_tf = tf.image.resize(img_tf, [target_h, target_w])
        img_tf = tf.cast(img_tf, tf.uint8)
        return Image.fromarray(img_tf.numpy())
    return aug

shape_aug = RandomResizedCrop((200, 200), scale=(0.1, 1), ratio=(0.5, 2))
apply(img, shape_aug)
```

```{.python .input #image-augmentation-flipping-and-cropping-3}
#@tab tensorflow
def RandomResizedCrop(size, scale=(0.1, 1), ratio=(0.5, 2)):
    target_h, target_w = size
    def aug(img):
        img_tf = tf.constant(np.array(img))
        h, w = tf.shape(img_tf)[0], tf.shape(img_tf)[1]
        area = tf.cast(h * w, tf.float32)
        log_ratio = (tf.math.log(float(ratio[0])), tf.math.log(float(ratio[1])))
        target_area = tf.random.uniform([], scale[0], scale[1]) * area
        aspect = tf.exp(tf.random.uniform([], log_ratio[0], log_ratio[1]))
        crop_h = tf.cast(tf.round(tf.sqrt(target_area / aspect)), tf.int32)
        crop_w = tf.cast(tf.round(tf.sqrt(target_area * aspect)), tf.int32)
        crop_h = tf.minimum(crop_h, h)
        crop_w = tf.minimum(crop_w, w)
        offset_h = tf.random.uniform([], 0, h - crop_h + 1, dtype=tf.int32)
        offset_w = tf.random.uniform([], 0, w - crop_w + 1, dtype=tf.int32)
        img_tf = tf.image.crop_to_bounding_box(img_tf, offset_h, offset_w,
                                                crop_h, crop_w)
        img_tf = tf.cast(img_tf, tf.float32)
        img_tf = tf.image.resize(img_tf, [target_h, target_w])
        img_tf = tf.cast(img_tf, tf.uint8)
        return Image.fromarray(img_tf.numpy())
    return aug

shape_aug = RandomResizedCrop((200, 200), scale=(0.1, 1), ratio=(0.5, 2))
apply(img, shape_aug)
```

### 改变颜色

另一种增强方法是改变颜色。我们可以改变图像颜色的四个方面：亮度（brightness）、对比度（contrast）、饱和度（saturation）和色调（hue）。在下面的示例中，我们将图像的亮度随机改变最多 0.5。

:begin_tab:`mxnet`
亮度被缩放为原图亮度的 50%（$1-0.5$）到 150%（$1+0.5$）之间的一个随机值。
:end_tab:

:begin_tab:`pytorch`
亮度被缩放为原图亮度的 50%（$1-0.5$）到 150%（$1+0.5$）之间的一个随机值。
:end_tab:

:begin_tab:`jax`
`tf.image.random_brightness` 会在 $[0, 1]$ 的像素值上加上 $[-0.5, 0.5]$ 内的一个随机偏移，因此这种改变是加法式的，而不是缩放。
:end_tab:

:begin_tab:`tensorflow`
`tf.image.random_brightness` 会在 $[0, 1]$ 的像素值上加上 $[-0.5, 0.5]$ 内的一个随机偏移，因此这种改变是加法式的，而不是缩放。
:end_tab:

```{.python .input #image-augmentation-changing-colors-1}
#@tab mxnet
apply(img, gluon.data.vision.transforms.RandomBrightness(0.5))
```

```{.python .input #image-augmentation-changing-colors-1}
#@tab pytorch
apply(img, torchvision.transforms.ColorJitter(
    brightness=0.5, contrast=0, saturation=0, hue=0))
```

```{.python .input #image-augmentation-changing-colors-1}
#@tab jax
def RandomBrightness(max_delta):
    def aug(img):
        img_tf = tf.cast(tf.constant(np.array(img)), tf.float32) / 255.0
        img_tf = tf.image.random_brightness(img_tf, max_delta)
        img_tf = tf.clip_by_value(img_tf, 0.0, 1.0)
        return Image.fromarray((img_tf.numpy() * 255).astype(np.uint8))
    return aug

apply(img, RandomBrightness(0.5))
```

```{.python .input #image-augmentation-changing-colors-1}
#@tab tensorflow
def RandomBrightness(max_delta):
    def aug(img):
        img_tf = tf.cast(tf.constant(np.array(img)), tf.float32) / 255.0
        img_tf = tf.image.random_brightness(img_tf, max_delta)
        img_tf = tf.clip_by_value(img_tf, 0.0, 1.0)
        return Image.fromarray((img_tf.numpy() * 255).astype(np.uint8))
    return aug

apply(img, RandomBrightness(0.5))
```

类似地，我们可以随机改变图像的色调。

```{.python .input #image-augmentation-changing-colors-2}
#@tab mxnet
apply(img, gluon.data.vision.transforms.RandomHue(0.5))
```

```{.python .input #image-augmentation-changing-colors-2}
#@tab pytorch
apply(img, torchvision.transforms.ColorJitter(
    brightness=0, contrast=0, saturation=0, hue=0.5))
```

```{.python .input #image-augmentation-changing-colors-2}
#@tab jax
def RandomHue(max_delta):
    def aug(img):
        img_tf = tf.cast(tf.constant(np.array(img)), tf.float32) / 255.0
        img_tf = tf.image.random_hue(img_tf, max_delta)
        img_tf = tf.clip_by_value(img_tf, 0.0, 1.0)
        return Image.fromarray((img_tf.numpy() * 255).astype(np.uint8))
    return aug

apply(img, RandomHue(0.5))
```

```{.python .input #image-augmentation-changing-colors-2}
#@tab tensorflow
def RandomHue(max_delta):
    def aug(img):
        img_tf = tf.cast(tf.constant(np.array(img)), tf.float32) / 255.0
        img_tf = tf.image.random_hue(img_tf, max_delta)
        img_tf = tf.clip_by_value(img_tf, 0.0, 1.0)
        return Image.fromarray((img_tf.numpy() * 255).astype(np.uint8))
    return aug

apply(img, RandomHue(0.5))
```

我们还可以创建一个颜色抖动（color jitter）变换，同时设置如何随机改变图像的 `brightness`（亮度）、`contrast`（对比度）、`saturation`（饱和度）和 `hue`（色调）。

```{.python .input #image-augmentation-changing-colors-3}
#@tab mxnet
color_aug = gluon.data.vision.transforms.RandomColorJitter(
    brightness=0.5, contrast=0.5, saturation=0.5, hue=0.5)
apply(img, color_aug)
```

```{.python .input #image-augmentation-changing-colors-3}
#@tab pytorch
color_aug = torchvision.transforms.ColorJitter(
    brightness=0.5, contrast=0.5, saturation=0.5, hue=0.5)
apply(img, color_aug)
```

```{.python .input #image-augmentation-changing-colors-3}
#@tab jax
def RandomColorJitter(brightness=0, contrast=0, saturation=0, hue=0):
    def aug(img):
        img_tf = tf.cast(tf.constant(np.array(img)), tf.float32) / 255.0
        if brightness > 0:
            img_tf = tf.image.random_brightness(img_tf, brightness)
        if contrast > 0:
            img_tf = tf.image.random_contrast(img_tf, 1 - contrast,
                                              1 + contrast)
        if saturation > 0:
            img_tf = tf.image.random_saturation(img_tf, 1 - saturation,
                                                1 + saturation)
        if hue > 0:
            img_tf = tf.image.random_hue(img_tf, hue)
        img_tf = tf.clip_by_value(img_tf, 0.0, 1.0)
        return Image.fromarray((img_tf.numpy() * 255).astype(np.uint8))
    return aug

color_aug = RandomColorJitter(brightness=0.5, contrast=0.5, saturation=0.5,
                              hue=0.5)
apply(img, color_aug)
```

```{.python .input #image-augmentation-changing-colors-3}
#@tab tensorflow
def RandomColorJitter(brightness=0, contrast=0, saturation=0, hue=0):
    def aug(img):
        img_tf = tf.cast(tf.constant(np.array(img)), tf.float32) / 255.0
        if brightness > 0:
            img_tf = tf.image.random_brightness(img_tf, brightness)
        if contrast > 0:
            img_tf = tf.image.random_contrast(img_tf, 1 - contrast,
                                              1 + contrast)
        if saturation > 0:
            img_tf = tf.image.random_saturation(img_tf, 1 - saturation,
                                                1 + saturation)
        if hue > 0:
            img_tf = tf.image.random_hue(img_tf, hue)
        img_tf = tf.clip_by_value(img_tf, 0.0, 1.0)
        return Image.fromarray((img_tf.numpy() * 255).astype(np.uint8))
    return aug

color_aug = RandomColorJitter(brightness=0.5, contrast=0.5, saturation=0.5,
                              hue=0.5)
apply(img, color_aug)
```

### 组合多种图像增强方法

在实践中，我们会组合多种图像增强方法。例如，我们可以将上面定义的各种图像增强方法组合起来，并通过一个 `Compose` 实例将它们应用到每张图像上。

```{.python .input #image-augmentation-combining-multiple-image-augmentation-methods}
#@tab mxnet
augs = gluon.data.vision.transforms.Compose([
    gluon.data.vision.transforms.RandomFlipLeftRight(), color_aug, shape_aug])
apply(img, augs)
```

```{.python .input #image-augmentation-combining-multiple-image-augmentation-methods}
#@tab pytorch
augs = torchvision.transforms.Compose([
    torchvision.transforms.RandomHorizontalFlip(), color_aug, shape_aug])
apply(img, augs)
```

```{.python .input #image-augmentation-combining-multiple-image-augmentation-methods}
#@tab jax
def Compose(transforms):
    def aug(img):
        for t in transforms:
            img = t(img)
        return img
    return aug

augs = Compose([RandomHorizontalFlip(), color_aug, shape_aug])
apply(img, augs)
```

```{.python .input #image-augmentation-combining-multiple-image-augmentation-methods}
#@tab tensorflow
def Compose(transforms):
    def aug(img):
        for t in transforms:
            img = t(img)
        return img
    return aug

augs = Compose([RandomHorizontalFlip(), color_aug, shape_aug])
apply(img, augs)
```

## 使用图像增强进行训练

让我们使用图像增强来训练一个模型。这里我们使用 CIFAR-10 数据集，而不是之前使用的 Fashion-MNIST 数据集。这是因为 Fashion-MNIST 数据集中对象的位置和尺寸都已被归一化，而 CIFAR-10 数据集中对象的颜色和尺寸差异更加显著。下面展示了 CIFAR-10 数据集中的前 32 张训练图像。

```{.python .input #image-augmentation-training-with-image-augmentation-1}
#@tab mxnet
d2l.show_images(gluon.data.vision.CIFAR10(
    train=True)[:32][0], 4, 8, scale=0.8);
```

```{.python .input #image-augmentation-training-with-image-augmentation-1}
#@tab pytorch
all_images = torchvision.datasets.CIFAR10(train=True, root="../data",
                                          download=True)
d2l.show_images([all_images[i][0] for i in range(32)], 4, 8, scale=0.8);
```

```{.python .input #image-augmentation-training-with-image-augmentation-1}
#@tab jax
(train_images, train_labels), _ = tf.keras.datasets.cifar10.load_data()
d2l.show_images([Image.fromarray(train_images[i]) for i in range(32)],
                4, 8, scale=0.8);
```

```{.python .input #image-augmentation-training-with-image-augmentation-1}
#@tab tensorflow
(train_images, train_labels), _ = keras.datasets.cifar10.load_data()
d2l.show_images([Image.fromarray(train_images[i]) for i in range(32)],
                4, 8, scale=0.8);
```

为了在预测时得到确定性的结果，我们通常只在训练样本上应用图像增强，而在预测时不使用带随机操作的图像增强。这里我们只使用最简单的随机左右翻转方法。此外，我们将一个小批量的图像转换为深度学习框架所要求的格式，即 0 到 1 之间的 32 位浮点数。

:begin_tab:`mxnet`
`ToTensor` 实例会完成这一转换，并将形状调整为（批量大小，通道数，高度，宽度）。
:end_tab:

:begin_tab:`pytorch`
`ToTensor` 实例会完成这一转换，并将形状调整为（批量大小，通道数，高度，宽度）。
:end_tab:

:begin_tab:`jax`
我们将图像转换为 32 位浮点数并除以 255；它们保持通道在后的形状（批量大小，高度，宽度，通道数）。
:end_tab:

:begin_tab:`tensorflow`
我们将图像转换为 32 位浮点数并除以 255；它们保持通道在后的形状（批量大小，高度，宽度，通道数）。
:end_tab:

```{.python .input #image-augmentation-training-with-image-augmentation-2}
#@tab mxnet
train_augs = gluon.data.vision.transforms.Compose([
    gluon.data.vision.transforms.RandomFlipLeftRight(),
    gluon.data.vision.transforms.ToTensor()])

test_augs = gluon.data.vision.transforms.Compose([
    gluon.data.vision.transforms.ToTensor()])
```

```{.python .input #image-augmentation-training-with-image-augmentation-2}
#@tab pytorch
train_augs = torchvision.transforms.Compose([
     torchvision.transforms.RandomHorizontalFlip(),
     torchvision.transforms.ToTensor()])

test_augs = torchvision.transforms.Compose([
     torchvision.transforms.ToTensor()])
```

```{.python .input #image-augmentation-training-with-image-augmentation-2}
#@tab jax
def train_augs(image, label):
    image = tf.cast(image, tf.float32) / 255.0
    image = tf.image.random_flip_left_right(image)
    return image, label

def test_augs(image, label):
    image = tf.cast(image, tf.float32) / 255.0
    return image, label
```

```{.python .input #image-augmentation-training-with-image-augmentation-2}
#@tab tensorflow
def train_augs(image, label):
    image = tf.cast(image, tf.float32) / 255.0
    image = tf.image.random_flip_left_right(image)
    return image, label

def test_augs(image, label):
    image = tf.cast(image, tf.float32) / 255.0
    return image, label
```

:begin_tab:`mxnet`
接下来，我们定义一个辅助函数，以便于读取图像并应用图像增强。Gluon 数据集提供的 `transform_first` 函数会将图像增强应用于每个训练样本（图像和标签）的第一个元素，即图像。关于 `DataLoader` 的详细介绍，请参阅 :numref:`sec_fashion_mnist`。
:end_tab:

:begin_tab:`pytorch`
接下来，我们定义一个辅助函数，以便于读取图像并应用图像增强。PyTorch 数据集提供的 `transform` 参数会将增强应用于变换图像。关于 `DataLoader` 的详细介绍，请参阅 :numref:`sec_fashion_mnist`。
:end_tab:

:begin_tab:`jax`
接下来，我们定义一个辅助函数，以便于读取图像并应用图像增强。我们使用 `tf.keras.datasets` 加载 CIFAR-10，用 `tf.data.Dataset` 进行分批，然后通过 `as_numpy_iterator()` 将每个批次转换为 NumPy 数组以供 JAX 使用。关于数据加载的详细介绍，请参阅 :numref:`sec_fashion_mnist`。
:end_tab:

:begin_tab:`tensorflow`
接下来，我们定义一个辅助函数，以便于读取图像并应用图像增强。我们使用 `keras.datasets` 加载 CIFAR-10，用 `tf.data.Dataset` 进行分批和预处理。关于数据加载的详细介绍，请参阅 :numref:`sec_fashion_mnist`。
:end_tab:

```{.python .input #image-augmentation-training-with-image-augmentation-3}
#@tab mxnet
def load_cifar10(is_train, augs, batch_size):
    return gluon.data.DataLoader(
        gluon.data.vision.CIFAR10(train=is_train).transform_first(augs),
        batch_size=batch_size, shuffle=is_train,
        num_workers=d2l.get_dataloader_workers())
```

```{.python .input #image-augmentation-training-with-image-augmentation-3}
#@tab pytorch
def load_cifar10(is_train, augs, batch_size):
    dataset = torchvision.datasets.CIFAR10(root="../data", train=is_train,
                                           transform=augs, download=True)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size,
                    shuffle=is_train, num_workers=d2l.get_dataloader_workers())
    return dataloader
```

```{.python .input #image-augmentation-training-with-image-augmentation-3}
#@tab jax
def load_cifar10(is_train, aug_fn, batch_size):
    (train_imgs, train_lbls), (test_imgs, test_lbls) = (
        tf.keras.datasets.cifar10.load_data())
    if is_train:
        images, labels = train_imgs, train_lbls.squeeze()
    else:
        images, labels = test_imgs, test_lbls.squeeze()
    ds = tf.data.Dataset.from_tensor_slices((images, labels))
    if is_train:
        ds = ds.shuffle(10000)
    ds = ds.map(aug_fn, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds
```

```{.python .input #image-augmentation-training-with-image-augmentation-3}
#@tab tensorflow
def load_cifar10(is_train, aug_fn, batch_size):
    (train_imgs, train_lbls), (test_imgs, test_lbls) = (
        keras.datasets.cifar10.load_data())
    if is_train:
        images, labels = train_imgs, train_lbls.squeeze()
    else:
        images, labels = test_imgs, test_lbls.squeeze()
    ds = tf.data.Dataset.from_tensor_slices((images, labels))
    if is_train:
        ds = ds.shuffle(10000)
    ds = ds.map(aug_fn, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds
```

### 在可用设备上训练

我们在 CIFAR-10 数据集上训练 :numref:`sec_resnet` 中定义的 ResNet-18 模型。请回顾 :numref:`sec_multi_gpu_concise` 中对多 GPU 训练的介绍。下面我们定义一个函数，在可用设备上训练并评估模型。

:begin_tab:`mxnet`
每个小批量都会通过 `split_batch` 分配到所有可用的 GPU 上。
:end_tab:

:begin_tab:`pytorch`
网络被封装在 `nn.DataParallel` 中，它会将每个小批量分配到所有可用的 GPU 上。
:end_tab:

:begin_tab:`jax`
训练在单个设备上进行。
:end_tab:

:begin_tab:`tensorflow`
训练在单个设备上进行。
:end_tab:

```{.python .input #image-augmentation-multi-gpu-training-1}
#@tab mxnet
#@save
def train_batch_ch13(net, features, labels, loss, trainer, devices,
                     split_f=d2l.split_batch):
    """Train for a minibatch with multiple GPUs (defined in Chapter 13)."""
    X_shards, y_shards = split_f(features, labels, devices)
    with autograd.record():
        pred_shards = [net(X_shard) for X_shard in X_shards]
        ls = [loss(pred_shard, y_shard) for pred_shard, y_shard
              in zip(pred_shards, y_shards)]
    for l in ls:
        l.backward()
    # The `True` flag allows parameters with stale gradients, which is useful
    # later (e.g., in fine-tuning BERT). `1` (not `labels.shape[0]`) so that
    # the summed gradient is applied without rescaling.
    trainer.step(1, ignore_stale_grad=True)
    train_loss_sum = sum([float(l.sum()) for l in ls])
    train_acc_sum = sum(d2l.accuracy(pred_shard, y_shard)
                        for pred_shard, y_shard in zip(pred_shards, y_shards))
    return train_loss_sum, train_acc_sum
```

```{.python .input #image-augmentation-multi-gpu-training-1}
#@tab pytorch
#@save
def train_batch_ch13(net, X, y, loss, trainer, devices):
    """Train for a minibatch with multiple GPUs (defined in Chapter 13)."""
    if isinstance(X, list):
        # Required for BERT fine-tuning (to be covered later)
        X = [x.to(devices[0]) for x in X]
    else:
        X = X.to(devices[0])
    y = y.to(devices[0])
    net.train()
    trainer.zero_grad()
    pred = net(X)
    l = loss(pred, y)
    l.sum().backward()
    trainer.step()
    train_loss_sum = l.sum() if l.numel() > 1 else l * y.numel()
    train_acc_sum = d2l.accuracy(pred, y)
    return train_loss_sum, train_acc_sum
```

```{.python .input #image-augmentation-multi-gpu-training-1}
#@tab jax
#@save
@nnx.jit
def train_batch_ch13(net, optimizer, X, y):
    """Train for a minibatch with JAX (defined in Chapter 13)."""
    def compute_loss(model):
        logits = model(X)
        loss = optax.softmax_cross_entropy_with_integer_labels(
            logits, y).mean()
        return loss, logits
    (loss, logits), grads = nnx.value_and_grad(
        compute_loss, has_aux=True)(net)
    optimizer.update(net, grads)
    train_loss_sum = loss * X.shape[0]
    train_acc_sum = (logits.argmax(axis=-1) == y).sum()
    return train_loss_sum, train_acc_sum
```

```{.python .input #image-augmentation-multi-gpu-training-1}
#@tab tensorflow
#@save
def train_batch_ch13(net, X, y, loss, optimizer):
    """Train for a minibatch with Keras (defined in Chapter 13)."""
    with tf.GradientTape() as tape:
        pred = net(X, training=True)
        l = loss(y, pred)
    grads = tape.gradient(l, net.trainable_variables)
    optimizer.apply_gradients(zip(grads, net.trainable_variables))
    train_loss_sum = tf.reduce_sum(l)
    train_acc_sum = tf.reduce_sum(
        tf.cast(tf.argmax(pred, axis=1) == tf.cast(y, tf.int64), tf.float32))
    return train_loss_sum, train_acc_sum
```

```{.python .input #image-augmentation-multi-gpu-training-2}
#@tab mxnet
#@save
def train_ch13(net, train_iter, test_iter, loss, trainer, num_epochs,
               devices=d2l.try_all_gpus(), split_f=d2l.split_batch):
    """Train a model with multiple GPUs (defined in Chapter 13)."""
    timer, num_batches = d2l.Timer(), len(train_iter)
    animator = d2l.Animator(xlabel='epoch', xlim=[1, num_epochs], ylim=[0, 1],
                            legend=['train loss', 'train acc', 'test acc'])
    for epoch in range(num_epochs):
        # Sum of training loss, sum of training accuracy, no. of examples,
        # no. of examples
        metric = d2l.Accumulator(4)
        for i, (features, labels) in enumerate(train_iter):
            timer.start()
            l, acc = train_batch_ch13(
                net, features, labels, loss, trainer, devices, split_f)
            metric.add(l, acc, labels.shape[0], labels.size)
            timer.stop()
            if (i + 1) % (num_batches // 5) == 0 or i == num_batches - 1:
                animator.add(epoch + (i + 1) / num_batches,
                             (metric[0] / metric[2], metric[1] / metric[3],
                              None))
        test_acc = d2l.evaluate_accuracy_gpus(net, test_iter, split_f)
        animator.add(epoch + 1, (None, None, test_acc))
    print(f'loss {metric[0] / metric[2]:.3f}, train acc '
          f'{metric[1] / metric[3]:.3f}, test acc {test_acc:.3f}')
    print(f'{metric[2] * num_epochs / timer.sum():.1f} examples/sec on '
          f'{str(devices)}')
```

```{.python .input #image-augmentation-multi-gpu-training-2}
#@tab pytorch
#@save
def train_ch13(net, train_iter, test_iter, loss, trainer, num_epochs,
               devices=d2l.try_all_gpus()):
    """Train a model with multiple GPUs (defined in Chapter 13)."""
    timer, num_batches = d2l.Timer(), len(train_iter)
    animator = d2l.Animator(xlabel='epoch', xlim=[1, num_epochs], ylim=[0, 1],
                            legend=['train loss', 'train acc', 'test acc'])
    net = nn.DataParallel(net, device_ids=devices).to(devices[0])
    for epoch in range(num_epochs):
        # Sum of training loss, sum of training accuracy, no. of examples,
        # no. of examples
        metric = d2l.Accumulator(4)
        for i, (features, labels) in enumerate(train_iter):
            timer.start()
            l, acc = train_batch_ch13(
                net, features, labels, loss, trainer, devices)
            metric.add(l, acc, labels.shape[0], labels.numel())
            timer.stop()
            if (i + 1) % (num_batches // 5) == 0 or i == num_batches - 1:
                animator.add(epoch + (i + 1) / num_batches,
                             (metric[0] / metric[2], metric[1] / metric[3],
                              None))
        test_acc = d2l.evaluate_accuracy_gpu(net, test_iter)
        animator.add(epoch + 1, (None, None, test_acc))
    print(f'loss {metric[0] / metric[2]:.3f}, train acc '
          f'{metric[1] / metric[3]:.3f}, test acc {test_acc:.3f}')
    print(f'{metric[2] * num_epochs / timer.sum():.1f} examples/sec on '
          f'{str(devices)}')
```

```{.python .input #image-augmentation-multi-gpu-training-2}
#@tab jax
#@save
def train_ch13(net, train_iter, test_iter, optimizer, num_epochs):
    """Train a model with JAX (defined in Chapter 13)."""
    num_batches = int(train_iter.cardinality().numpy())
    animator = d2l.Animator(xlabel='epoch', xlim=[1, num_epochs], ylim=[0, 1],
                            legend=['train loss', 'train acc', 'test acc'])
    timer = d2l.Timer()

    train_net = nnx.view(net, use_running_average=False,
                         raise_if_not_found=False)
    eval_net = nnx.view(net, use_running_average=True,
                        raise_if_not_found=False)

    @nnx.jit
    def eval_step(model, X):
        return model(X)

    for epoch in range(num_epochs):
        # Sum of training loss, sum of training accuracy, no. of examples,
        # no. of examples
        loss_sum = jnp.array(0.0)
        train_correct = jnp.array(0.0)
        num_examples = 0
        timer.start()
        for i, (features, labels) in enumerate(
                train_iter.as_numpy_iterator()):
            l, acc = train_batch_ch13(
                train_net, optimizer, jnp.array(features), jnp.array(labels))
            n = features.shape[0]
            loss_sum += l
            train_correct += acc
            num_examples += n
        # One transfer per epoch also waits for all dispatched training work,
        # keeping the throughput measurement meaningful without synchronizing
        # every minibatch.
        loss_sum, train_correct = jax.device_get((loss_sum, train_correct))
        timer.stop()
        # Evaluate on test set
        correct, total = jnp.array(0), 0
        for X, y in test_iter.as_numpy_iterator():
            logits = eval_step(eval_net, jnp.array(X))
            correct += (logits.argmax(axis=-1) == y).sum()
            total += y.shape[0]
        correct = int(jax.device_get(correct))
        train_loss = float(loss_sum) / num_examples
        train_acc = float(train_correct) / num_examples
        test_acc = correct / total
        animator.add(epoch + 1, (train_loss, train_acc, test_acc))
    print(f'loss {train_loss:.3f}, train acc '
          f'{train_acc:.3f}, test acc {test_acc:.3f}')
    print(f'{num_examples * num_epochs / timer.sum():.1f} examples/sec')
    return net
```

```{.python .input #image-augmentation-multi-gpu-training-2}
#@tab tensorflow
#@save
def train_ch13(net, train_iter, test_iter, loss, optimizer, num_epochs):
    """Train a model with Keras (defined in Chapter 13)."""
    num_batches = sum(1 for _ in train_iter)
    animator = d2l.Animator(xlabel='epoch', xlim=[1, num_epochs], ylim=[0, 1],
                            legend=['train loss', 'train acc', 'test acc'])
    timer = d2l.Timer()
    for epoch in range(num_epochs):
        # Sum of training loss, sum of training accuracy, no. of examples,
        # no. of examples
        metric = d2l.Accumulator(4)
        for i, (features, labels) in enumerate(train_iter):
            timer.start()
            l, acc = train_batch_ch13(net, features, labels, loss, optimizer)
            n = features.shape[0]
            metric.add(float(l), float(acc), n, n)
            timer.stop()
            if (i + 1) % (num_batches // 5) == 0 or i == num_batches - 1:
                animator.add(epoch + (i + 1) / num_batches,
                             (metric[0] / metric[2], metric[1] / metric[3],
                              None))
        # Evaluate on test set
        correct, total = 0, 0
        for X, y in test_iter:
            logits = net(X, training=False)
            correct += int(tf.reduce_sum(tf.cast(
                tf.argmax(logits, axis=1) == tf.cast(y, tf.int64),
                tf.float32)))
            total += y.shape[0]
        test_acc = correct / total
        animator.add(epoch + 1, (None, None, test_acc))
    print(f'loss {metric[0] / metric[2]:.3f}, train acc '
          f'{metric[1] / metric[3]:.3f}, test acc {test_acc:.3f}')
    print(f'{metric[2] * num_epochs / timer.sum():.1f} examples/sec')
```

现在我们可以定义 `train_with_data_aug` 函数，使用图像增强来训练模型。该函数使用 Adam 作为优化算法，将图像增强应用于训练数据集，最后调用刚刚定义的 `train_ch13` 函数来训练并评估模型。

:begin_tab:`mxnet`
该单元还会通过 `d2l.try_all_gpus()` 收集所有可用的 GPU，并将它们传给 `train_ch13`。
:end_tab:

:begin_tab:`pytorch`
该单元还会通过 `d2l.try_all_gpus()` 收集所有可用的 GPU，并将它们传给 `train_ch13`。
:end_tab:

```{.python .input #image-augmentation-multi-gpu-training-3}
#@tab mxnet
batch_size, devices, net = 256, d2l.try_all_gpus(), d2l.resnet18(10)
net.initialize(init=init.MSRAPrelu('in', 0), device=devices)  # He initialization

def train_with_data_aug(train_augs, test_augs, net, lr=0.001):
    train_iter = load_cifar10(True, train_augs, batch_size)
    test_iter = load_cifar10(False, test_augs, batch_size)
    loss = gluon.loss.SoftmaxCrossEntropyLoss()
    trainer = gluon.Trainer(net.collect_params(), 'adam',
                            {'learning_rate': lr})
    train_ch13(net, train_iter, test_iter, loss, trainer, 10, devices)
```

```{.python .input #image-augmentation-multi-gpu-training-3}
#@tab pytorch
batch_size, devices, net = 256, d2l.try_all_gpus(), d2l.resnet18(10, 3)

def train_with_data_aug(train_augs, test_augs, net, lr=0.001):
    train_iter = load_cifar10(True, train_augs, batch_size)
    test_iter = load_cifar10(False, test_augs, batch_size)
    loss = nn.CrossEntropyLoss(reduction="none")
    trainer = torch.optim.Adam(net.parameters(), lr=lr)
    train_ch13(net, train_iter, test_iter, loss, trainer, 10, devices)
```

```{.python .input #image-augmentation-multi-gpu-training-3}
#@tab jax
batch_size = 256
net = d2l.resnet18(10, 3, rngs=nnx.Rngs(d2l.get_key()))

def train_with_data_aug(train_aug_fn, test_aug_fn, net, lr=0.001):
    train_iter = load_cifar10(True, train_aug_fn, batch_size)
    test_iter = load_cifar10(False, test_aug_fn, batch_size)
    optimizer = nnx.Optimizer(net, optax.adam(lr), wrt=nnx.Param)
    train_ch13(net, train_iter, test_iter, optimizer, 10)
```

```{.python .input #image-augmentation-multi-gpu-training-3}
#@tab tensorflow
batch_size = 256

def get_net_tf():
    return d2l.resnet18(10, 3)

def train_with_data_aug(train_aug_fn, test_aug_fn, net, lr=0.001):
    train_iter = load_cifar10(True, train_aug_fn, batch_size)
    test_iter = load_cifar10(False, test_aug_fn, batch_size)
    loss = keras.losses.SparseCategoricalCrossentropy(
        from_logits=True, reduction='none')
    optimizer = keras.optimizers.Adam(learning_rate=lr)
    train_ch13(net, train_iter, test_iter, loss, optimizer, 10)

net = get_net_tf()
```

让我们使用基于随机左右翻转的图像增强来训练模型。

```{.python .input #image-augmentation-multi-gpu-training-4}
train_with_data_aug(train_augs, test_augs, net)
```

## 小结

* 图像增强基于现有训练数据生成随机图像，从而提升模型的泛化能力。
* 为了在预测时得到确定性的结果，我们通常只在训练样本上应用图像增强，而在预测时不使用带随机操作的图像增强。
* 深度学习框架提供了许多不同的图像增强方法，这些方法可以同时应用。


## 练习

1. 不使用图像增强训练模型：`train_with_data_aug(test_augs, test_augs, net)`。比较使用与不使用图像增强时的训练精度和测试精度。这个对比实验能否支持"图像增强可以缓解过拟合"的论点？为什么？
1. 在 CIFAR-10 数据集上的模型训练中组合多种不同的图像增强方法。这能提高测试精度吗？
1. 查阅深度学习框架的在线文档，它还提供了哪些其他的图像增强方法？
1. 增强改变了训练所最小化的目标。考虑一个在增强后的输入上训练的线性模型 $f(\mathbf{x}) = \mathbf{w}^\top \mathbf{x} + b$。
    1. 对于加性噪声 $\mathbf{x}' = \mathbf{x} + \boldsymbol{\epsilon}$（其中 $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \sigma^2 \mathbf{I})$）和平方损失，证明 $\mathbb{E}_{\boldsymbol{\epsilon}}[(f(\mathbf{x}') - y)^2] = (f(\mathbf{x}) - y)^2 + \sigma^2 \|\mathbf{w}\|^2$。因此，带噪声的训练等价于系数为 $\sigma^2$ 的权重衰减（weight decay）(:numref:`sec_weight_decay`) :cite:`Bishop.1995`。
    1. 设 $\mathbf{P}$ 为将图像左右翻转的置换矩阵，并设 $L(\mathbf{w})$ 为在每张训练图像及其镜像图像上取平均的损失，它关于 $\mathbf{w}$ 是凸的。证明：若 $\mathbf{w}^*$ 最小化 $L$，则 $\mathbf{P}\mathbf{w}^*$ 与 $(\mathbf{w}^* + \mathbf{P}\mathbf{w}^*)/2$ 同样最小化 $L$。最后一个最小化器对一张图像及其镜像图像会给出什么预测？
1. 增强只会教会网络它所展示出的那些不变性。使用上面用随机左右翻转训练的网络，以及第 1 题中不用增强训练的网络。
    1. 在以下情形下评估这两个网络在 CIFAR-10 测试集上的表现：每张图像左右翻转、每张图像上下翻转、随机亮度改变（`brightness=0.5`）、随机色调改变（`hue=0.5`）。给出每个网络五项测试精度的表格，包括未修改的测试集。翻转增强降低了哪些精度下降，又对哪些没有影响？
    1. 对于用翻转训练的网络，将每张测试图像及其镜像图像的 softmax 输出取平均（*测试时增强*，test-time augmentation），并给出测试精度。解释为什么这个分类器在构造上就对左右翻转不变。

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/367)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/1404)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/1404)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/1404)
:end_tab:

<!-- slides -->

::: {.slide title="Image Augmentation"}
**图像增强**免费地放大了数据集的有效规模：在训练过程中即时施加
微小的、不改变标签的扰动（翻转、裁剪、颜色抖动）。
每个样本会被看到很多次，但从不以*完全*相同的方式出现。

两个效果：

- 更多数据 = 更少过拟合。
- 模型学会对你所施加的变换保持不变性。

现代流水线：随机擦除、mixup、cutmix、
RandAugment——同一个思想，更激进。
:::

::: {.slide title="Setup"}
加载一张示例图像和一个用于展示增强样本网格的辅助函数：

- 从一张图像出发；
- 多次采样一个随机变换；
- 将网格可视化，从而看到的是变换的分布，
  而不是某一次幸运的抽样。

重要的对象是增强的分布，而不是用来绘图的辅助函数。
:::

::: {.slide title="Reference image"}
所有增强示例都从这一张图像出发。假设标签在每次变换后
仍然有效；正是这种不改变标签的假设使增强变得有用。

@!image-augmentation-common-image-augmentation-methods-1
:::

::: {.slide title="Flips and crops"}
随机水平翻转——最廉价、最常用的增强。当左右朝向不是
标签的一部分时，它是安全的：

@image-augmentation-flipping-and-cropping-1
:::

::: {.slide title="Flips and crops (cont.)"}
垂直翻转——选择性使用。它对某些纹理或航拍图像有效，
但对人脸、街景和文字通常是错误的：

@image-augmentation-flipping-and-cropping-2
:::

::: {.slide title="Random resized crop" except="jax,tensorflow"}
裁剪一个随机矩形，再缩放回输入尺寸。这是视觉中
最有效的单项增强：一个技巧同时获得尺度不变性和
平移不变性：

@image-augmentation-flipping-and-cropping-3
:::

::: {.slide title="Random resized crop" only="jax,tensorflow"}
裁剪一个随机矩形，再缩放回输入尺寸。这是视觉中
最有效的单项增强：一个技巧同时获得尺度不变性和
平移不变性：

@-image-augmentation-flipping-and-cropping-3[1-17]
:::

::: {.slide title="Random resized crop (cont.)" only="jax,tensorflow"}
将裁剪结果缩放回目标尺寸并应用到图像上：

@image-augmentation-flipping-and-cropping-3[18-]
:::

::: {.slide title="Color jitter — brightness"}
亮度抖动改变光照而不移动对象的几何形状。
在整个样本网格中，对象应当依然可辨认：

@image-augmentation-changing-colors-1
:::

::: {.slide title="Color jitter — hue"}
色调抖动改变颜色统计特性。只有当颜色本身不是标签信号时才使用它：

@image-augmentation-changing-colors-2
:::

::: {.slide title="Combined color jitter" except="jax,tensorflow"}
亮度、对比度、饱和度、色调——全部同时施加。要控制幅度；
过大的抖动会破坏语义内容：

@image-augmentation-changing-colors-3
:::

::: {.slide title="Combined color jitter" only="jax,tensorflow"}
亮度、对比度、饱和度、色调——全部同时施加。要控制幅度；
过大的抖动会破坏语义内容：

@-image-augmentation-changing-colors-3[1-16]
:::

::: {.slide title="Combined color jitter (cont.)" only="jax,tensorflow"}
四种抖动的强度均为 0.5：

@image-augmentation-changing-colors-3[18-]
:::

::: {.slide title="Composing augmentations"}
`Compose([flip, crop, color, ToTensor])`——按顺序应用的
变换流水线。标准配方：

@image-augmentation-combining-multiple-image-augmentation-methods
:::

::: {.slide title="Training with augmentation"}
在有无增强的情况下训练 CIFAR-10 ResNet18。相同的模型、
相同的超参数——增强只是变换数据加载器的输出：

- 训练加载器：随机裁剪 + 随机水平翻转；
- 测试加载器：仅确定性的归一化；
- 模型和优化器保持不变。

这种分离很重要：评估应当衡量训练出的分类器，
而不是增强流水线中的随机性。
:::

::: {.slide title="CIFAR-10 samples"}
这个批次看起来仍应像有效的 CIFAR-10 样本，只是被平移、
裁剪和翻转过。如果很多对象被裁掉了，说明增强过于激进。

@!image-augmentation-training-with-image-augmentation-1
:::

::: {.slide title="Training helper"}
训练辅助函数中没有任何增强专用的逻辑。

它从数据加载器接收已经变换好的小批量，然后执行常规的
监督更新：

$$
\mathbf{x}' \sim a(\mathbf{x}), \qquad
\min_\theta \ell(f_\theta(\mathbf{x}'), y).
$$

这就是干净的抽象：在输入流水线中增强，在优化循环中训练。
:::

::: {.slide title="Train it"}
增强常常一开始会减慢训练损失的下降，因为问题变得更难了。
回报是过拟合减少带来的更低验证误差。

@!image-augmentation-multi-gpu-training-4
:::

::: {.slide title="Recap"}
- 增强 = 每个轮次施加的不改变标签的随机扰动——
  有效地放大了数据集规模。
- 标准配方：随机水平翻转 + 随机裁剪缩放 + 轻度颜色抖动。
- 现代更激进的变体（RandAugment、mixup、cutmix、
  AutoAugment）用同样的数据进一步推高精度。
- 只在训练时施加；评估使用中心裁剪，无抖动。
:::
