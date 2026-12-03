# 在 Kaggle 上识别狗的品种（ImageNet Dogs）
:label:`sec_kaggle_dog`

在本节中，我们将在 Kaggle 上实践狗品种识别（dog breed identification）问题。该竞赛的网址是 https://www.kaggle.com/c/dog-breed-identification

在这场竞赛中，需要识别 120 种不同品种的狗。事实上，该竞赛的数据集是 ImageNet 数据集的一个子集。与 :numref:`sec_kaggle_cifar10` 中 CIFAR-10 数据集的图像不同，ImageNet 数据集的图像在各个维度上更大、差异也更大。:numref:`fig_kaggle_dog` 展示了竞赛网页的信息。你需要一个 Kaggle 账户才能提交结果。


![狗品种识别竞赛网页。单击“Data”选项卡可以获取竞赛数据集。](../img/kaggle-dog.jpg)
:width:`400px`
:label:`fig_kaggle_dog`

```{.python .input #kaggle-dog-dog-breed-identification-imagenet-dogs-on-kaggle}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #kaggle-dog-dog-breed-identification-imagenet-dogs-on-kaggle}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #kaggle-dog-dog-breed-identification-imagenet-dogs-on-kaggle}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #kaggle-dog-dog-breed-identification-imagenet-dogs-on-kaggle}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #kaggle-dog-dog-breed-identification-imagenet-dogs-on-kaggle-1}
#@tab mxnet
import os
```

```{.python .input #kaggle-dog-dog-breed-identification-imagenet-dogs-on-kaggle-1}
#@tab pytorch
import os
import torchvision
```

```{.python .input #kaggle-dog-dog-breed-identification-imagenet-dogs-on-kaggle-1}
#@tab jax
import os
import tensorflow as tf
from d2l.nnx_resnet import ResNet50
```

```{.python .input #kaggle-dog-dog-breed-identification-imagenet-dogs-on-kaggle-1}
#@tab tensorflow
import keras
import os
```

## 获取并整理数据集

竞赛数据集分为训练集和测试集，分别包含 10222 张和 10357 张三通道（彩色）的 JPEG 图像。训练数据集中有 120 种狗，例如拉布拉多犬、贵宾犬、腊肠犬、萨摩耶犬、哈士奇犬、吉娃娃犬和约克夏犬。


### 下载数据集

登录 Kaggle 后，你可以点击 :numref:`fig_kaggle_dog` 所示竞赛网页上的“Data”选项卡，然后点击“Download All”按钮下载数据集。将下载的压缩文件解压到 `../data` 中，你会在以下路径找到完整的数据集：

* ../data/dog-breed-identification/labels.csv
* ../data/dog-breed-identification/sample_submission.csv
* ../data/dog-breed-identification/train
* ../data/dog-breed-identification/test

你可能已经注意到，上述目录结构与 :numref:`sec_kaggle_cifar10` 中 CIFAR-10 竞赛的结构类似：`train/` 和 `test/` 文件夹分别存放训练用和测试用的狗图像，`labels.csv` 存放训练图像的标签。同样地，为了便于上手，我们提供了上述数据集的一个小样本：`train_valid_test_tiny.zip`。如果你要使用 Kaggle 竞赛的完整数据集，需要把下面的 `demo` 变量改为 `False`。

```{.python .input #kaggle-dog-downloading-the-dataset}
#@save
d2l.DATA_HUB['dog_tiny'] = (d2l.DATA_URL + 'kaggle_dog_tiny.zip',
                            '0cb91d09b814ecdc07b50f31f8dcad3e81d6a86d')

# If you use the full dataset downloaded for the Kaggle competition, change
# the variable below to `False`
demo = True
if demo:
    data_dir = d2l.download_extract('dog_tiny')
else:
    data_dir = os.path.join('..', 'data', 'dog-breed-identification')
```

### 整理数据集

我们可以按照 :numref:`sec_kaggle_cifar10` 中的做法整理数据集，即从原始训练集中划分出验证集，并将图像移动到按标签分组的子文件夹中。

下面的 `reorg_dog_data` 函数读取训练数据标签、划分验证集并整理训练集。

```{.python .input #kaggle-dog-organizing-the-dataset}
def reorg_dog_data(data_dir, valid_ratio):
    labels = d2l.read_csv_labels(os.path.join(data_dir, 'labels.csv'))
    d2l.reorg_train_valid(data_dir, labels, valid_ratio)
    d2l.reorg_test(data_dir)


batch_size = 32 if demo else 128
valid_ratio = 0.1
reorg_dog_data(data_dir, valid_ratio)
```

## 图像增广

回想一下，这个狗品种数据集是 ImageNet 数据集的子集，其图像比 :numref:`sec_kaggle_cifar10` 中 CIFAR-10 数据集的图像更大。下面列出了几项对较大的图像可能有用的图像增广（image augmentation）操作。

```{.python .input #kaggle-dog-image-augmentation-1}
#@tab mxnet
transform_train = gluon.data.vision.transforms.Compose([
    # Randomly crop the image to obtain an image with an area of 0.08 to 1 of
    # the original area and height-to-width ratio between 3/4 and 4/3. Then,
    # scale the image to create a new 224 x 224 image
    gluon.data.vision.transforms.RandomResizedCrop(224, scale=(0.08, 1.0),
                                                   ratio=(3.0/4.0, 4.0/3.0)),
    gluon.data.vision.transforms.RandomFlipLeftRight(),
    # Randomly change the brightness, contrast, and saturation
    gluon.data.vision.transforms.RandomColorJitter(brightness=0.4,
                                                   contrast=0.4,
                                                   saturation=0.4),
    # Add random noise
    gluon.data.vision.transforms.RandomLighting(0.1),
    gluon.data.vision.transforms.ToTensor(),
    # Standardize each channel of the image
    gluon.data.vision.transforms.Normalize([0.485, 0.456, 0.406],
                                           [0.229, 0.224, 0.225])])
```

```{.python .input #kaggle-dog-image-augmentation-1}
#@tab pytorch
transform_train = torchvision.transforms.Compose([
    # Randomly crop the image to obtain an image with an area of 0.08 to 1 of
    # the original area and height-to-width ratio between 3/4 and 4/3. Then,
    # scale the image to create a new 224 x 224 image
    torchvision.transforms.RandomResizedCrop(224, scale=(0.08, 1.0),
                                             ratio=(3.0/4.0, 4.0/3.0)),
    torchvision.transforms.RandomHorizontalFlip(),
    # Randomly change the brightness, contrast, and saturation
    torchvision.transforms.ColorJitter(brightness=0.4,
                                       contrast=0.4,
                                       saturation=0.4),
    # Add random noise
    torchvision.transforms.ToTensor(),
    # Standardize each channel of the image
    torchvision.transforms.Normalize([0.485, 0.456, 0.406],
                                     [0.229, 0.224, 0.225])])
```

```{.python .input #kaggle-dog-image-augmentation-1}
#@tab jax
IMAGENET_MEAN = tf.constant([0.485, 0.456, 0.406], tf.float32)
IMAGENET_STD = tf.constant([0.229, 0.224, 0.225], tf.float32)

def transform_train_fn(image, label):
    """Training augmentation followed by ImageNet normalization."""
    image = tf.cast(image, tf.float32)
    # Random resized crop to 224x224
    image = tf.image.resize(image, [256, 256])
    image = tf.image.random_crop(image, size=[224, 224, 3])
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_brightness(image, max_delta=0.4 * 255)
    image = tf.image.random_contrast(image, lower=0.6, upper=1.4)
    image = tf.image.random_saturation(image, lower=0.6, upper=1.4)
    image = tf.clip_by_value(image, 0.0, 255.0)
    image = image / 255.0
    return (image - IMAGENET_MEAN) / IMAGENET_STD, label
```

```{.python .input #kaggle-dog-image-augmentation-1}
#@tab tensorflow
def transform_train_fn(image, label):
    """Training augmentation: random crop, flip, color jitter, normalize."""
    image = tf.cast(image, tf.float32)
    # Random resized crop to 224x224
    image = tf.image.resize(image, [256, 256])
    image = tf.image.random_crop(image, size=[224, 224, 3])
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_brightness(image, max_delta=0.4 * 255)
    image = tf.image.random_contrast(image, lower=0.6, upper=1.4)
    image = tf.image.random_saturation(image, lower=0.6, upper=1.4)
    image = tf.clip_by_value(image, 0.0, 255.0)
    return tf.keras.applications.resnet50.preprocess_input(image), label
```

在预测时，我们只使用不含随机性的图像预处理操作。

```{.python .input #kaggle-dog-image-augmentation-2}
#@tab mxnet
transform_test = gluon.data.vision.transforms.Compose([
    gluon.data.vision.transforms.Resize(256),
    # Crop a 224 x 224 square area from the center of the image
    gluon.data.vision.transforms.CenterCrop(224),
    gluon.data.vision.transforms.ToTensor(),
    gluon.data.vision.transforms.Normalize([0.485, 0.456, 0.406],
                                           [0.229, 0.224, 0.225])])
```

```{.python .input #kaggle-dog-image-augmentation-2}
#@tab pytorch
transform_test = torchvision.transforms.Compose([
    torchvision.transforms.Resize(256),
    # Crop a 224 x 224 square area from the center of the image
    torchvision.transforms.CenterCrop(224),
    torchvision.transforms.ToTensor(),
    torchvision.transforms.Normalize([0.485, 0.456, 0.406],
                                     [0.229, 0.224, 0.225])])
```

```{.python .input #kaggle-dog-image-augmentation-2}
#@tab jax
def transform_test_fn(image, label):
    """Test preprocessing: resize, center crop, and normalize."""
    image = tf.cast(image, tf.float32)
    image = tf.image.resize(image, [256, 256])
    # Center crop to 224x224
    image = tf.image.resize_with_crop_or_pad(image, 224, 224)
    image = image / 255.0
    return (image - IMAGENET_MEAN) / IMAGENET_STD, label
```

```{.python .input #kaggle-dog-image-augmentation-2}
#@tab tensorflow
def transform_test_fn(image, label):
    """Test preprocessing: resize, center crop, normalize."""
    image = tf.cast(image, tf.float32)
    image = tf.image.resize(image, [256, 256])
    # Center crop to 224x224
    image = tf.image.resize_with_crop_or_pad(image, 224, 224)
    return tf.keras.applications.resnet50.preprocess_input(image), label
```

## 读取数据集

与 :numref:`sec_kaggle_cifar10` 中一样，我们可以读取由原始图像文件组成的、整理好的数据集。

```{.python .input #kaggle-dog-reading-the-dataset-1}
#@tab mxnet
train_ds, valid_ds, train_valid_ds, test_ds = [
    gluon.data.vision.ImageFolderDataset(
        os.path.join(data_dir, 'train_valid_test', folder))
    for folder in ('train', 'valid', 'train_valid', 'test')]
```

```{.python .input #kaggle-dog-reading-the-dataset-1}
#@tab pytorch
train_ds, train_valid_ds = [torchvision.datasets.ImageFolder(
    os.path.join(data_dir, 'train_valid_test', folder),
    transform=transform_train) for folder in ['train', 'train_valid']]

valid_ds, test_ds = [torchvision.datasets.ImageFolder(
    os.path.join(data_dir, 'train_valid_test', folder),
    transform=transform_test) for folder in ['valid', 'test']]
```

```{.python .input #kaggle-dog-reading-the-dataset-1}
#@tab jax
def _load_image_folder_tf(folder_path):
    """Load images from a class-subfolder directory into a tf.data.Dataset."""
    ds = tf.keras.utils.image_dataset_from_directory(
        folder_path, label_mode='int', image_size=(256, 256),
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

```{.python .input #kaggle-dog-reading-the-dataset-1}
#@tab tensorflow
def _load_image_folder_tf(folder_path):
    """Load images from a class-subfolder directory into a tf.data.Dataset."""
    ds = keras.utils.image_dataset_from_directory(
        folder_path, label_mode='int', image_size=(256, 256),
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

下面我们按照与 :numref:`sec_kaggle_cifar10` 相同的方式创建数据迭代器实例。

```{.python .input #kaggle-dog-reading-the-dataset-2}
#@tab mxnet
train_iter, train_valid_iter = [gluon.data.DataLoader(
    dataset.transform_first(transform_train), batch_size, shuffle=True,
    last_batch='discard') for dataset in (train_ds, train_valid_ds)]

valid_iter = gluon.data.DataLoader(
    valid_ds.transform_first(transform_test), batch_size, shuffle=False,
    last_batch='discard')

test_iter = gluon.data.DataLoader(
    test_ds.transform_first(transform_test), batch_size, shuffle=False,
    last_batch='keep')
```

```{.python .input #kaggle-dog-reading-the-dataset-2}
#@tab pytorch
train_iter, train_valid_iter = [torch.utils.data.DataLoader(
    dataset, batch_size, shuffle=True, drop_last=True)
    for dataset in (train_ds, train_valid_ds)]

valid_iter = torch.utils.data.DataLoader(valid_ds, batch_size, shuffle=False,
                                         drop_last=True)

test_iter = torch.utils.data.DataLoader(test_ds, batch_size, shuffle=False,
                                        drop_last=False)
```

```{.python .input #kaggle-dog-reading-the-dataset-2}
#@tab jax
train_iter = (train_ds.map(transform_train_fn, num_parallel_calls=tf.data.AUTOTUNE)
              .shuffle(10000).batch(batch_size, drop_remainder=True)
              .prefetch(tf.data.AUTOTUNE))
train_valid_iter = (train_valid_ds.map(transform_train_fn,
                    num_parallel_calls=tf.data.AUTOTUNE)
                    .shuffle(10000).batch(batch_size, drop_remainder=True)
                    .prefetch(tf.data.AUTOTUNE))
valid_iter = (valid_ds.map(transform_test_fn, num_parallel_calls=tf.data.AUTOTUNE)
              .batch(batch_size, drop_remainder=True)
              .prefetch(tf.data.AUTOTUNE))
test_iter = (test_ds.map(transform_test_fn, num_parallel_calls=tf.data.AUTOTUNE)
             .batch(batch_size, drop_remainder=False)
             .prefetch(tf.data.AUTOTUNE))
```

```{.python .input #kaggle-dog-reading-the-dataset-2}
#@tab tensorflow
train_iter = (train_ds.map(transform_train_fn, num_parallel_calls=tf.data.AUTOTUNE)
              .shuffle(10000).batch(batch_size, drop_remainder=True)
              .prefetch(tf.data.AUTOTUNE))
train_valid_iter = (train_valid_ds.map(transform_train_fn,
                    num_parallel_calls=tf.data.AUTOTUNE)
                    .shuffle(10000).batch(batch_size, drop_remainder=True)
                    .prefetch(tf.data.AUTOTUNE))
valid_iter = (valid_ds.map(transform_test_fn, num_parallel_calls=tf.data.AUTOTUNE)
              .batch(batch_size, drop_remainder=True)
              .prefetch(tf.data.AUTOTUNE))
test_iter = (test_ds.map(transform_test_fn, num_parallel_calls=tf.data.AUTOTUNE)
             .batch(batch_size, drop_remainder=False)
             .prefetch(tf.data.AUTOTUNE))
```

## 微调预训练模型

再强调一次，该竞赛的数据集是 ImageNet 数据集的子集。因此，我们可以使用 :numref:`sec_fine_tuning` 中讨论的方法，选取一个在完整 ImageNet 数据集上预训练的模型，用它来提取图像特征，并将其输入到自定义的小规模输出网络中。深度学习框架的高级 API 提供了大量在 ImageNet 数据集上预训练的模型。这里，我们选择一个预训练的 ResNet-34 模型，简单地复用该模型输出层的输入（即提取到的特征）。然后，我们可以把原来的输出层替换成一个可以训练的小型自定义输出网络，例如堆叠两个全连接层。与 :numref:`sec_fine_tuning` 中的实验不同，下面并不重新训练用于特征提取的预训练模型。这减少了训练时间以及存储梯度所需的内存。

:begin_tab:`jax`
JAX 代码使用预训练的 ResNet-50，其池化后的特征维度为 2048。
:end_tab:

:begin_tab:`tensorflow`
TensorFlow 代码使用预训练的 ResNet-50，其池化后的特征维度为 2048。
:end_tab:

回想一下，我们使用完整 ImageNet 数据集三个 RGB 通道的均值和标准差对图像做了标准化。事实上，这也与预训练模型在 ImageNet 上使用的标准化操作一致。

```{.python .input #kaggle-dog-fine-tuning-a-pretrained-model-1}
#@tab mxnet
def get_net(devices):
    finetune_net = gluon.model_zoo.vision.resnet34_v2(pretrained=True)
    # Define a new output network
    finetune_net.output_new = nn.HybridSequential()
    finetune_net.output_new.add(nn.Dense(256, activation='relu'))
    # There are 120 output categories
    finetune_net.output_new.add(nn.Dense(120))
    # Initialize the output network
    finetune_net.output_new.initialize(init.Xavier(), device=devices)
    # Distribute the model parameters to the CPUs or GPUs used for computation
    finetune_net.reset_device(devices)
    return finetune_net
```

```{.python .input #kaggle-dog-fine-tuning-a-pretrained-model-1}
#@tab pytorch
def get_net(devices):
    finetune_net = nn.Sequential()
    finetune_net.features = torchvision.models.resnet34(
        weights=torchvision.models.ResNet34_Weights.DEFAULT)
    # Remove the ImageNet output layer to expose the 512 pooled features
    finetune_net.features.fc = nn.Identity()
    # Define a new output network (there are 120 output categories)
    finetune_net.output_new = nn.Sequential(nn.Linear(512, 256),
                                            nn.ReLU(),
                                            nn.Linear(256, 120))
    # Move the model to devices
    finetune_net = finetune_net.to(devices[0])
    # Freeze parameters of feature layers
    for param in finetune_net.features.parameters():
        param.requires_grad = False
    # Keep the pretrained batch normalization statistics frozen as well
    finetune_net.features.eval()
    return finetune_net
```

```{.python .input #kaggle-dog-fine-tuning-a-pretrained-model-1}
#@tab jax
# Frozen ImageNet-pretrained NNX ResNet-50. We train a small dog-breed head on
# its pooled 2048-dimensional features.
class OutputNet(nnx.Module):
    """Small output network for fine-tuning."""
    def __init__(self, num_classes=120, *, rngs):
        self.layers = nnx.Sequential(
            nnx.Linear(2048, 256, rngs=rngs), nnx.relu,
            nnx.Linear(256, num_classes, rngs=rngs))

    def __call__(self, x):
        return self.layers(x)

def get_net():
    backbone = ResNet50.from_pretrained()
    output_net = OutputNet(num_classes=120, rngs=nnx.Rngs(1))
    return backbone, output_net
```

```{.python .input #kaggle-dog-fine-tuning-a-pretrained-model-1}
#@tab tensorflow
# Frozen ImageNet ResNet-50 feature extractor plus a small trainable 120-way
# head. We keep them as SEPARATE models (not one Keras `Model`) so the frozen
# backbone can run OUTSIDE the GradientTape and in micro-batches: a batch-32
# ResNet-50 forward at 224x224 otherwise reserves ~8.6 GiB (its activations are
# held for the head's backprop). Micro-batching caps the peak activation
# working set.
BACKBONE_MICROBATCH = 16

def get_net():
    # Remove the ImageNet output layer and keep the 2048 pooled features
    backbone = keras.applications.ResNet50(
        weights='imagenet', include_top=False, pooling='avg',
        input_shape=(224, 224, 3))
    backbone.trainable = False
    head = keras.Sequential([keras.layers.Input(shape=(2048,)),
                             keras.layers.Dense(256, activation='relu'),
                             keras.layers.Dense(120)])
    return backbone, head

def backbone_features(backbone, X):
    """Run the frozen backbone in micro-batches. The concatenated result is
    identical to a single forward pass, but only one micro-batch's activations
    are live at a time, so the peak footprint stays small."""
    outs = [backbone(X[i:i + BACKBONE_MICROBATCH], training=False)
            for i in range(0, X.shape[0], BACKBONE_MICROBATCH)]
    return tf.concat(outs, axis=0)
```

在计算损失之前，我们先获得预训练模型输出层的输入，即提取到的特征。然后将该特征作为我们小型自定义输出网络的输入来计算损失。

```{.python .input #kaggle-dog-fine-tuning-a-pretrained-model-2}
#@tab mxnet
loss = gluon.loss.SoftmaxCrossEntropyLoss()

def evaluate_loss(data_iter, net, devices):
    l_sum, n = 0.0, 0
    for features, labels in data_iter:
        X_shards, y_shards = d2l.split_batch(features, labels, devices)
        output_features = [net.features(X_shard) for X_shard in X_shards]
        outputs = [net.output_new(feature) for feature in output_features]
        ls = [loss(output, y_shard).sum() for output, y_shard
              in zip(outputs, y_shards)]
        l_sum += sum([float(l.sum()) for l in ls])
        n += labels.size
    return l_sum / n
```

```{.python .input #kaggle-dog-fine-tuning-a-pretrained-model-2}
#@tab pytorch
loss = nn.CrossEntropyLoss(reduction='none')

def evaluate_loss(data_iter, net, devices):
    l_sum, n = 0.0, 0
    for features, labels in data_iter:
        features, labels = features.to(devices[0]), labels.to(devices[0])
        outputs = net(features)
        l = loss(outputs, labels)
        l_sum += l.sum()
        n += labels.numel()
    return l_sum / n
```

```{.python .input #kaggle-dog-fine-tuning-a-pretrained-model-2}
#@tab jax
def loss_fn(logits, labels):
    return optax.softmax_cross_entropy_with_integer_labels(logits, labels)

@nnx.jit
def extract_features(backbone, X_batch):
    """Frozen ResNet-50 forward (on GPU) -> pooled 2048-d features."""
    return backbone.features(jnp.asarray(X_batch))

def precompute_features(backbone, data_iter):
    """Run the frozen backbone (on GPU) over the whole dataset and cache the
    (features, labels) tensors as JAX arrays. Subsequent training only
    iterates the small classifier head over these cached features."""
    feats_list, labels_list = [], []
    for features, labels in data_iter:
        f = extract_features(backbone, features.numpy())
        feats_list.append(np.asarray(f))
        labels_list.append(labels.numpy())
    feats = jnp.array(np.concatenate(feats_list, axis=0))
    labels = jnp.array(np.concatenate(labels_list, axis=0))
    return feats, labels

def evaluate_loss_from_feats(feats, labels, output_net, batch_size):
    l_sum, n = 0.0, 0
    for i in range(0, feats.shape[0], batch_size):
        fb = feats[i:i + batch_size]
        yb = labels[i:i + batch_size]
        logits = output_net(fb)
        l = loss_fn(logits, yb)
        l_sum += float(l.sum())
        n += int(yb.shape[0])
    return l_sum / n
```

```{.python .input #kaggle-dog-fine-tuning-a-pretrained-model-2}
#@tab tensorflow
loss = keras.losses.SparseCategoricalCrossentropy(
    from_logits=True, reduction='none')

def evaluate_loss(data_iter, backbone, head):
    l_sum, n = 0.0, 0
    for features, labels in data_iter:
        logits = head(backbone_features(backbone, features), training=False)
        l = loss(labels, logits)
        l_sum += float(tf.reduce_sum(l))
        n += len(labels)
    return l_sum / n
```

## 定义训练函数

我们将根据模型在验证集上的表现来选择模型并调节超参数。模型训练函数 `train` 只迭代小型自定义输出网络的参数。

```{.python .input #kaggle-dog-defining-the-training-function}
#@tab mxnet
def train(net, train_iter, valid_iter, num_epochs, lr, wd, devices, lr_period,
          lr_decay):
    # Only train the small custom output network
    trainer = gluon.Trainer(net.output_new.collect_params(), 'sgd',
                            {'learning_rate': lr, 'momentum': 0.9, 'wd': wd})
    num_batches, timer = len(train_iter), d2l.Timer()
    legend = ['train loss']
    if valid_iter is not None:
        legend.append('valid loss')
    animator = d2l.Animator(xlabel='epoch', xlim=[1, num_epochs],
                            legend=legend)
    for epoch in range(num_epochs):
        metric = d2l.Accumulator(2)
        if epoch > 0 and epoch % lr_period == 0:
            trainer.set_learning_rate(trainer.learning_rate * lr_decay)
        for i, (features, labels) in enumerate(train_iter):
            timer.start()
            X_shards, y_shards = d2l.split_batch(features, labels, devices)
            output_features = [net.features(X_shard) for X_shard in X_shards]
            with autograd.record():
                outputs = [net.output_new(feature)
                           for feature in output_features]
                ls = [loss(output, y_shard).sum() for output, y_shard
                      in zip(outputs, y_shards)]
            for l in ls:
                l.backward()
            trainer.step(batch_size)
            metric.add(sum([float(l.sum()) for l in ls]), labels.shape[0])
            timer.stop()
            if (i + 1) % (num_batches // 5) == 0 or i == num_batches - 1:
                animator.add(epoch + (i + 1) / num_batches,
                             (metric[0] / metric[1], None))
        if valid_iter is not None:
            valid_loss = evaluate_loss(valid_iter, net, devices)
            animator.add(epoch + 1, (None, valid_loss))
    measures = f'train loss {metric[0] / metric[1]:.3f}'
    if valid_iter is not None:
        measures += f', valid loss {valid_loss:.3f}'
    print(measures + f'\n{metric[1] * num_epochs / timer.sum():.1f}'
          f' examples/sec on {str(devices)}')
```

```{.python .input #kaggle-dog-defining-the-training-function}
#@tab pytorch
def train(net, train_iter, valid_iter, num_epochs, lr, wd, devices, lr_period,
          lr_decay):
    # Only train the small custom output network
    net = nn.DataParallel(net, device_ids=devices).to(devices[0])
    trainer = torch.optim.SGD((param for param in net.parameters()
                               if param.requires_grad), lr=lr,
                              momentum=0.9, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.StepLR(trainer, lr_period, lr_decay)
    num_batches, timer = len(train_iter), d2l.Timer()
    legend = ['train loss']
    if valid_iter is not None:
        legend.append('valid loss')
    animator = d2l.Animator(xlabel='epoch', xlim=[1, num_epochs],
                            legend=legend)
    for epoch in range(num_epochs):
        metric = d2l.Accumulator(2)
        for i, (features, labels) in enumerate(train_iter):
            timer.start()
            features, labels = features.to(devices[0]), labels.to(devices[0])
            trainer.zero_grad()
            output = net(features)
            l = loss(output, labels).sum()
            l.backward()
            trainer.step()
            metric.add(l, labels.shape[0])
            timer.stop()
            if (i + 1) % (num_batches // 5) == 0 or i == num_batches - 1:
                animator.add(epoch + (i + 1) / num_batches,
                             (metric[0] / metric[1], None))
        measures = f'train loss {metric[0] / metric[1]:.3f}'
        if valid_iter is not None:
            valid_loss = evaluate_loss(valid_iter, net, devices)
            animator.add(epoch + 1, (None, valid_loss.detach().cpu()))
        scheduler.step()
    if valid_iter is not None:
        measures += f', valid loss {valid_loss:.3f}'
    print(measures + f'\n{metric[1] * num_epochs / timer.sum():.1f}'
          f' examples/sec on {str(devices)}')
```

```{.python .input #kaggle-dog-defining-the-training-function}
#@tab jax
def train(backbone, output_net, train_iter, valid_iter,
          num_epochs, lr, wd, lr_period, lr_decay):
    # Only train the small custom output network
    timer = d2l.Timer()
    legend = ['train loss']
    if valid_iter is not None:
        legend.append('valid loss')
    animator = d2l.Animator(xlabel='epoch', xlim=[1, num_epochs],
                            legend=legend)

    # Run the frozen backbone over the training set once to determine
    # n_train and num_batches, which are needed to configure the LR schedule
    # before the epoch loop starts.
    print('Pre-extracting train features...')
    train_feats, train_labels = precompute_features(backbone, train_iter)
    if valid_iter is not None:
        print('Pre-extracting valid features...')
        valid_feats, valid_labels = precompute_features(backbone, valid_iter)
    # Use the same batch size as the data loader (defined globally).
    bs = batch_size
    n_train = int(train_feats.shape[0])
    num_batches = (n_train + bs - 1) // bs

    # `optax.exponential_decay.transition_steps` counts *gradient-update
    # steps*, not epochs. Scale by `num_batches` so the LR decays every
    # `lr_period` *epochs*.
    schedule = optax.exponential_decay(
        init_value=lr, transition_steps=lr_period * num_batches,
        decay_rate=lr_decay, staircase=True)
    tx = optax.chain(optax.add_decayed_weights(wd),
                     optax.sgd(schedule, momentum=0.9))
    optimizer = nnx.Optimizer(output_net, tx, wrt=nnx.Param)

    @nnx.jit
    def train_step(output_net, optimizer, feats, y):
        def compute_loss(output_net):
            logits = output_net(feats)
            l = loss_fn(logits, y)
            # Backprop on the per-batch *sum* (not mean). Otherwise the
            # effective learning rate here is 1/batch_size smaller and the
            # head barely moves.
            s = l.sum()
            return s
        l_sum, grads = nnx.value_and_grad(compute_loss)(output_net)
        optimizer.update(output_net, grads)
        return l_sum

    rng = np.random.default_rng(0)
    for epoch in range(num_epochs):
        metric = d2l.Accumulator(2)
        # Re-extract train features each epoch so each epoch sees freshly
        # augmented images (random crop/flip/jitter from the tf.data pipeline).
        train_feats, train_labels = precompute_features(backbone, train_iter)
        # Shuffle indices each epoch
        perm = rng.permutation(n_train)
        for i in range(num_batches):
            timer.start()
            idx = perm[i * bs:(i + 1) * bs]
            feats = train_feats[idx]
            y = train_labels[idx]
            l = train_step(output_net, optimizer, feats, y)
            metric.add(float(l), int(y.shape[0]))
            timer.stop()
            if (i + 1) % max(num_batches // 5, 1) == 0 or i == num_batches - 1:
                animator.add(epoch + (i + 1) / num_batches,
                             (metric[0] / metric[1], None))
        measures = f'train loss {metric[0] / metric[1]:.3f}'
        if valid_iter is not None:
            valid_loss = evaluate_loss_from_feats(
                valid_feats, valid_labels, output_net, bs)
            animator.add(epoch + 1, (None, valid_loss))
    if valid_iter is not None:
        measures += f', valid loss {valid_loss:.3f}'
    print(measures + f'\n{metric[1] * num_epochs / timer.sum():.1f}'
          f' examples/sec')
    return output_net
```

```{.python .input #kaggle-dog-defining-the-training-function}
#@tab tensorflow
def train(backbone, head, train_iter, valid_iter, num_epochs, lr, wd,
          lr_period, lr_decay):
    # Only train the custom head; the backbone is frozen (see get_net()) and is
    # run outside the tape.
    # Keras's `ExponentialDecay.decay_steps` counts *gradient-update
    # steps*, not epochs. Scale by `num_batches` so the LR decays every
    # `lr_period` *epochs*.
    num_batches = sum(1 for _ in train_iter)
    lr_schedule = keras.optimizers.schedules.ExponentialDecay(
        initial_learning_rate=lr,
        decay_steps=lr_period * num_batches,
        decay_rate=lr_decay,
        staircase=True)
    optimizer = keras.optimizers.SGD(learning_rate=lr_schedule, momentum=0.9,
                                     weight_decay=wd)
    timer = d2l.Timer()
    legend = ['train loss']
    if valid_iter is not None:
        legend.append('valid loss')
    animator = d2l.Animator(xlabel='epoch', xlim=[1, num_epochs],
                            legend=legend)
    for epoch in range(num_epochs):
        metric = d2l.Accumulator(2)
        for i, (features, labels) in enumerate(train_iter):
            timer.start()
            # Frozen backbone forward runs outside the tape (its activations are
            # freed immediately); only the small head is taped for backprop.
            feats = backbone_features(backbone, features)
            with tf.GradientTape() as tape:
                logits = head(feats, training=True)
                l = loss(labels, logits)
            grads = tape.gradient(l, head.trainable_variables)
            optimizer.apply_gradients(zip(grads, head.trainable_variables))
            metric.add(float(tf.reduce_sum(l)), len(labels))
            timer.stop()
            if (i + 1) % (num_batches // 5) == 0 or i == num_batches - 1:
                animator.add(epoch + (i + 1) / num_batches,
                             (metric[0] / metric[1], None))
        measures = f'train loss {metric[0] / metric[1]:.3f}'
        if valid_iter is not None:
            valid_loss = evaluate_loss(valid_iter, backbone, head)
            animator.add(epoch + 1, (None, valid_loss))
    if valid_iter is not None:
        measures += f', valid loss {valid_loss:.3f}'
    print(measures + f'\n{metric[1] * num_epochs / timer.sum():.1f}'
          f' examples/sec')
    return head
```

## 训练与验证模型

现在我们可以训练和验证模型了。下面的超参数都是可调的。例如，可以增加轮数（epoch）。由于 `lr_period` 和 `lr_decay` 分别被设为 2 和 0.9，优化算法的学习率将在每 2 个轮后乘以 0.9。

```{.python .input #kaggle-dog-training-and-validating-the-model}
#@tab mxnet
devices, num_epochs, lr, wd = d2l.try_all_gpus(), 10, 5e-3, 1e-4
lr_period, lr_decay, net = 2, 0.9, get_net(devices)
net.hybridize()
train(net, train_iter, valid_iter, num_epochs, lr, wd, devices, lr_period,
      lr_decay)
```

```{.python .input #kaggle-dog-training-and-validating-the-model}
#@tab pytorch
devices, num_epochs, lr, wd = d2l.try_all_gpus(), 10, 1e-3, 1e-4
lr_period, lr_decay, net = 2, 0.9, get_net(devices)
train(net, train_iter, valid_iter, num_epochs, lr, wd, devices, lr_period,
      lr_decay)
```

```{.python .input #kaggle-dog-training-and-validating-the-model}
#@tab jax
# The pooled features of this ResNet-50 are small (about 0.04 on average per
# coordinate), so the output network needs a learning rate of 1e-3 to train
num_epochs, lr, wd = 10, 1e-3, 1e-4
lr_period, lr_decay = 2, 0.9
backbone, output_net = get_net()
output_net = train(backbone, output_net, train_iter, valid_iter, num_epochs,
                   lr, wd, lr_period, lr_decay)
```

```{.python .input #kaggle-dog-training-and-validating-the-model}
#@tab tensorflow
num_epochs, lr, wd = 10, 3e-4, 1e-4
lr_period, lr_decay = 2, 0.9
backbone, head = get_net()
head = train(backbone, head, train_iter, valid_iter, num_epochs, lr, wd,
             lr_period, lr_decay)
```

## 对测试集分类并在 Kaggle 上提交结果


与 :numref:`sec_kaggle_cifar10` 中的最后一步类似，最终所有带标签的数据（包括验证集）都将用于训练模型并对测试集进行分类。我们将使用训练好的自定义输出网络进行分类。

```{.python .input #kaggle-dog-classifying-the-testing-set-and-submitting-results-on-kaggle}
#@tab mxnet
net = get_net(devices)
net.hybridize()
train(net, train_valid_iter, None, num_epochs, lr, wd, devices, lr_period,
      lr_decay)

preds = []
for data, label in test_iter:
    output_features = net.features(data.to_device(devices[0]))
    output = npx.softmax(net.output_new(output_features))
    preds.extend(output.asnumpy())
ids = sorted(os.listdir(
    os.path.join(data_dir, 'train_valid_test', 'test', 'unknown')))
with open('submission.csv', 'w') as f:
    f.write('id,' + ','.join(train_valid_ds.synsets) + '\n')
    for i, output in zip(ids, preds):
        f.write(i.split('.')[0] + ',' + ','.join(
            [str(num) for num in output]) + '\n')
```

```{.python .input #kaggle-dog-classifying-the-testing-set-and-submitting-results-on-kaggle}
#@tab pytorch
net = get_net(devices)
train(net, train_valid_iter, None, num_epochs, lr, wd, devices, lr_period,
      lr_decay)

preds = []
for data, label in test_iter:
    output = torch.nn.functional.softmax(net(data.to(devices[0])), dim=1)
    preds.extend(output.cpu().detach().numpy())
ids = sorted(os.listdir(
    os.path.join(data_dir, 'train_valid_test', 'test', 'unknown')))
with open('submission.csv', 'w') as f:
    f.write('id,' + ','.join(train_valid_ds.classes) + '\n')
    for i, output in zip(ids, preds):
        f.write(i.split('.')[0] + ',' + ','.join(
            [str(num) for num in output]) + '\n')
```

```{.python .input #kaggle-dog-classifying-the-testing-set-and-submitting-results-on-kaggle}
#@tab jax
backbone, output_net = get_net()
output_net = train(backbone, output_net, train_valid_iter, None, num_epochs,
                   lr, wd, lr_period, lr_decay)

preds = []
for data, label in test_iter:
    feats = extract_features(backbone, data.numpy())
    logits = output_net(feats)
    output = jax.nn.softmax(logits, axis=-1)
    preds.extend(np.array(output))
# Get class names from the train_valid dataset directory
class_names = sorted(os.listdir(
    os.path.join(data_dir, 'train_valid_test', 'train_valid')))
ids = sorted(os.listdir(
    os.path.join(data_dir, 'train_valid_test', 'test', 'unknown')))
with open('submission.csv', 'w') as f:
    f.write('id,' + ','.join(class_names) + '\n')
    for i, output in zip(ids, preds):
        f.write(i.split('.')[0] + ',' + ','.join(
            [str(num) for num in output]) + '\n')
```

```{.python .input #kaggle-dog-classifying-the-testing-set-and-submitting-results-on-kaggle}
#@tab tensorflow
backbone, head = get_net()
head = train(backbone, head, train_valid_iter, None, num_epochs, lr, wd,
             lr_period, lr_decay)
preds = []
for data, label in test_iter:
    logits = head(backbone_features(backbone, data), training=False)
    output = tf.nn.softmax(logits, axis=-1)
    preds.extend(output.numpy())
# Get class names from the train_valid dataset directory
class_names = sorted(os.listdir(
    os.path.join(data_dir, 'train_valid_test', 'train_valid')))
ids = sorted(os.listdir(
    os.path.join(data_dir, 'train_valid_test', 'test', 'unknown')))
with open('submission.csv', 'w') as f:
    f.write('id,' + ','.join(class_names) + '\n')
    for i, output in zip(ids, preds):
        f.write(i.split('.')[0] + ',' + ','.join(
            [str(num) for num in output]) + '\n')
```

上面的代码将生成一个 `submission.csv` 文件，按照 :numref:`sec_kaggle_house` 中描述的方式提交到 Kaggle。


## 小结


* ImageNet 数据集中的图像比 CIFAR-10 图像更大（且维度不一）。针对不同数据集的任务，我们可以相应调整图像增广操作。
* 要对 ImageNet 数据集的一个子集进行分类，我们可以利用在完整 ImageNet 数据集上预训练的模型来提取特征，并只训练一个自定义的小型输出网络。这样可以减少计算时间和内存开销。


## 练习

1. 竞赛以真实品种的预测概率的平均交叉熵给提交结果打分，因此代码提交的是 softmax 输出，并报告验证损失而非准确率。
    1. 计算对每个品种都赋概率 $1/120$ 的提交的得分。
    1. 某个提交将其预测品种的概率置为 1、其他品种置为 0，而评分程序会把每个概率截断到区间 $[10^{-15}, 1 - 10^{-15}]$ 内。计算当其 10% 的预测错误时的得分，并与均匀分布的提交进行比较。
    1. 将训练好的输出网络的 logits 除以温度 $T > 0$，并在一组取值网格上通过最小化验证损失来选择 $T$。报告最优的 $T$ 以及改动前后的验证损失，并解释为什么验证准确率不会变化。
1. 使用完整的 Kaggle 竞赛数据集时，如果增大 `batch_size`（批量大小）和 `num_epochs`（轮数），并将其他一些超参数设为 `lr = 0.01`、`lr_period = 10`、`lr_decay = 0.1`，你能得到什么结果？
1. 如果使用更深的预训练模型，你会得到更好的结果吗？你如何调节超参数？还能进一步改进结果吗？
1. 输出网络接收的是进入预训练模型输出层的池化特征。改为向它输入该层产生的 1000 个 ImageNet 类别得分，并在完整数据集上比较同样 10 个轮次后的验证损失。结合“1000 个 ImageNet 类别中包含一百多个狗的品种”这一事实解释结果。
1. 预训练网络是冻结的，因此训练图像的特征本可以只计算一次并缓存，但这会排除随机增广。统计本节的训练在 10 个轮次中对预训练网络的前向传播次数（分别按有缓存和无缓存两种情况）。在测试变换（缩放和中心裁剪）下，基于缓存的特征实现训练，并在完整数据集上比较每个轮次的耗时和验证损失。说明当只训练输出网络时，增广是否仍能降低验证损失。

:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/380)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/1481)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/1481)
:end_tab:

:begin_tab:`tensorflow`
[Discussions](https://d2l.discourse.group/t/1481)
:end_tab:

<!-- slides -->

::: {.slide title="Kaggle 狗品种识别"}
第二个 Kaggle 实战：ImageNet Dogs（120 个细粒度品种）。与 CIFAR-10 的最大区别在于：这是 ImageNet 的一个*子集*，因此一个预训练的 ResNet 已经*几乎知道*这些类别的全部信息。微调（fine-tuning）是正确的打法。

![Kaggle“Dog Breed Identification”竞赛页面。](../img/kaggle-dog.jpg){width=72%}

@kaggle-dog-dog-breed-identification-imagenet-dogs-on-kaggle
:::

::: {.slide title="下载数据集"}
@kaggle-dog-downloading-the-dataset
:::

::: {.slide title="整理数据集"}
与 CIFAR-10 相同的思路——把 Kaggle 的目录结构重排成 `train/<class>/img.jpg`，以便标准的 ImageFolder 加载器使用：

@kaggle-dog-organizing-the-dataset
:::

::: {.slide title="图像增广"}
ImageNet 规模的增广：随机裁剪缩放、随机水平翻转、颜色抖动，以及预训练骨干网络所期望的相同输入预处理约定：

@kaggle-dog-image-augmentation-1
:::

::: {.slide title="图像增广（续）"}
测试时没有随机性：缩放、取中心 224×224 裁剪，并应用相同的标准化：

@kaggle-dog-image-augmentation-2
:::

::: {.slide title="数据加载" except="jax,tensorflow"}
@kaggle-dog-reading-the-dataset-1

. . .

@kaggle-dog-reading-the-dataset-2
:::

::: {.slide title="数据加载" only="jax,tensorflow"}
四个数据划分基于目录的数据集：

@kaggle-dog-reading-the-dataset-1
:::

::: {.slide title="数据加载（续）" only="jax,tensorflow"}
分批并挂上增广流水线：

@kaggle-dog-reading-the-dataset-2
:::

::: {.slide title="冻结的 ImageNet 特征"}
贴近 ImageNet：复用一个预训练的 ResNet 作为冻结的特征提取器，只训练一个小的 120 类分类头：

@kaggle-dog-fine-tuning-a-pretrained-model-1
:::

::: {.slide title="分类头损失与验证" except="jax"}
只有新的分类头接收梯度；验证损失也经由同样的冻结特征计算，因此它衡量的是这个头：

@kaggle-dog-fine-tuning-a-pretrained-model-2
:::

::: {.slide title="分类头损失与验证" only="jax"}
只有新的分类头接收梯度；验证损失也经由同样的冻结特征计算，因此它衡量的是这个头：

@-kaggle-dog-fine-tuning-a-pretrained-model-2[1-7]
:::

::: {.slide title="分类头损失与验证（续）" only="jax"}
让冻结的骨干网络对数据过一遍并缓存特征：

@-kaggle-dog-fine-tuning-a-pretrained-model-2[9-20]
:::

::: {.slide title="缓存特征上的验证损失" only="jax"}
验证损失只在缓存特征上运行小分类头：

@-kaggle-dog-fine-tuning-a-pretrained-model-2[22-31]
:::

::: {.slide title="训练函数"}
这个辅助函数大多是框架层面的簿记。训练的结构是：

- 预计算冻结的 ImageNet 特征；
- 用交叉熵训练 120 类分类头；
- 在保留品种上报告验证损失；
- 在写入提交文件前，用全部训练数据重复训练。

这就是实践中迁移学习的取舍：内存和时间都大幅减少，同时保留了大部分 ImageNet 的视觉知识。
:::

::: {.slide title="训练" except="jax"}
关注验证损失；在这个只有 120 个品种的小子集上，准确率噪声很大：

@kaggle-dog-training-and-validating-the-model
:::

::: {.slide title="训练" only="jax"}
关注验证损失；在这个只有 120 个品种的小子集上，准确率噪声很大：

@-kaggle-dog-training-and-validating-the-model
:::

::: {.slide title="训练（结果）" only="jax"}
@!kaggle-dog-training-and-validating-the-model
:::

::: {.slide title="提交预测"}
用全部带标签数据重新训练，然后为每张测试图像写出一个概率向量：

@-kaggle-dog-classifying-the-testing-set-and-submitting-results-on-kaggle
:::

::: {.slide title="提交预测（续）"}
CSV 文件包含图像 id 加 120 个品种概率，因此最后一层必须与竞赛的类别顺序保持一致。在完整的竞赛数据上，要训练更久，并调节分类头与增广强度。

@!kaggle-dog-classifying-the-testing-set-and-submitting-results-on-kaggle
:::

::: {.slide title="回顾"}
- ImageNet Dogs ⊂ ImageNet → 对预训练 CNN 做微调，远胜从头训练。
- 标准配方：预训练骨干网络、新的 120 类分类头、ImageNet 规模的增广、与 ImageNet 兼容的预处理。
- 与 CIFAR-10 那一章的结构相同；不同的只是数据集以及“从头训练还是微调”的选择。
- 一般性结论：当你的任务接近预训练领域时，迁移学习胜过一切。
:::
