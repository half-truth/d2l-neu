# 全卷积网络
:label:`sec_fcn`

如 :numref:`sec_semantic_segmentation` 中所述，
语义分割（semantic segmentation）
在像素级对图像进行分类。
全卷积网络（fully convolutional network，FCN）
使用卷积神经网络将图像像素变换为像素类别 :cite:`Long.Shelhamer.Darrell.2015`。
与之前遇到过的用于图像分类
或目标检测的卷积神经网络不同，
全卷积网络将中间特征图的
高度和宽度
变换回输入图像的高度和宽度：
这是通过 :numref:`sec_transposed_conv` 中
介绍的转置卷积层（transposed convolutional layer）实现的。
因此，
分类输出与输入图像
在像素级
具有一一对应关系：
输出像素的通道维
保存着相同空间位置处
输入像素的分类结果。

```{.python .input #fcn-fully-convolutional-networks}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #fcn-fully-convolutional-networks}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #fcn-fully-convolutional-networks}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #fcn-fully-convolutional-networks}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #fcn-fully-convolutional-networks-1}
#@tab mxnet
from mxnet import image
```

```{.python .input #fcn-fully-convolutional-networks-1}
#@tab pytorch
import torchvision
```

```{.python .input #fcn-fully-convolutional-networks-1}
#@tab jax
from PIL import Image
from d2l.nnx_resnet import ResNet50
```

```{.python .input #fcn-fully-convolutional-networks-1}
#@tab tensorflow
import keras
from PIL import Image
from safetensors.numpy import load_file
```

## 模型

这里我们描述全卷积网络模型的基本设计。
如 :numref:`fig_fcn` 所示，
该模型首先使用卷积神经网络提取图像特征，
然后通过 $1\times 1$ 卷积层将通道数
变换为类别数，
最后通过 :numref:`sec_transposed_conv` 中介绍的
转置卷积将特征图的
高度和宽度
变换回
输入图像的高度和宽度。
因此，
模型输出的高度和宽度与输入图像相同，
其中输出通道包含
相同空间位置处输入像素的
预测类别。


![全卷积网络。](../img/fcn.svg)
:label:`fig_fcn`

下面，我们使用一个在 ImageNet 数据集上预训练的 ResNet 模型来提取图像特征，
并将该模型实例记为 `pretrained_net`。
该模型的最后几层
包括一个全局平均池化层
和一个全连接层：
它们在全卷积网络中
并不需要。

```{.python .input #fcn-the-model-1}
#@tab mxnet
pretrained_net = gluon.model_zoo.vision.resnet18_v2(pretrained=True)
pretrained_net.features[-3:], pretrained_net.output
```

```{.python .input #fcn-the-model-1}
#@tab pytorch
pretrained_net = torchvision.models.resnet18(
    weights=torchvision.models.ResNet18_Weights.DEFAULT)
list(pretrained_net.children())[-3:]
```

```{.python .input #fcn-the-model-1}
#@tab jax
pretrained_net = ResNet50.from_pretrained()
dummy = jnp.ones((1, 320, 480, 3))
print('Feature extractor output shape:',
      pretrained_net.feature_map(dummy).shape)
```

```{.python .input #fcn-the-model-1}
#@tab tensorflow
# keras.applications ships no ResNet-18, so we build one as a Functional
# model and load ImageNet weights from the Hugging Face checkpoint
# microsoft/resnet-18. `hf` maps each checkpoint prefix to its (conv, bn).
hf = {}

def _conv_bn(x, prefix, num_channels, kernel_size, strides=1):
    # Pad k//2 on every side: 'same' pads only right and bottom when the
    # stride is 2 and the sizes are even
    if kernel_size > 1:
        x = keras.layers.ZeroPadding2D(kernel_size // 2)(x)
    conv = keras.layers.Conv2D(num_channels, kernel_size, strides=strides,
                               use_bias=False)
    # Running averages decay 0.9, epsilon 1e-5
    bn = keras.layers.BatchNormalization(momentum=0.9, epsilon=1e-5)
    hf[prefix] = (conv, bn)
    return bn(conv(x))

def _resnet_block(x, prefix, num_channels, strides=1, use_1x1conv=False):
    y = keras.layers.ReLU()(_conv_bn(x, prefix + '.layer.0', num_channels, 3,
                                     strides))
    y = _conv_bn(y, prefix + '.layer.1', num_channels, 3)
    if use_1x1conv:
        x = _conv_bn(x, prefix + '.shortcut', num_channels, 1, strides)
    return keras.layers.ReLU()(y + x)

inputs = keras.Input(shape=(None, None, 3))
x = _conv_bn(inputs, 'resnet.embedder.embedder', 64, 7, strides=2)
x = keras.layers.ReLU()(x)
x = keras.layers.ZeroPadding2D(1)(x)  # Zeros are safe after a ReLU
x = keras.layers.MaxPool2D(pool_size=3, strides=2)(x)
for i, (num_channels, strides) in enumerate(
        [(64, 1), (128, 2), (256, 2), (512, 2)]):
    stage = f'resnet.encoder.stages.{i}.layers'
    x = _resnet_block(x, f'{stage}.0', num_channels, strides,
                      use_1x1conv=strides > 1)
    x = _resnet_block(x, f'{stage}.1', num_channels)
features = x
pooled = keras.layers.GlobalAveragePooling2D()(features)
dense = keras.layers.Dense(1000)
pretrained_net = keras.Model(inputs=inputs, outputs=dense(pooled))

weights = load_file(d2l.download(
    'https://huggingface.co/microsoft/resnet-18/resolve/'
    '65a5785d9156231087c481e0c7dd33a5ff6f7e3e/model.safetensors',
    '../data/resnet-18', 'd905ba97ebcd156c13e528cd1731bd23406979e3'))
for prefix, (conv, bn) in hf.items():
    # Checkpoint kernels are (out, in, h, w); Keras expects (h, w, in, out)
    conv.set_weights([weights[f'{prefix}.convolution.weight'].transpose(
        2, 3, 1, 0)])
    bn.set_weights([weights[f'{prefix}.normalization.{name}'] for name in
                    ('weight', 'bias', 'running_mean', 'running_var')])
dense.set_weights([weights['classifier.1.weight'].T,
                   weights['classifier.1.bias']])
# Show the last few layers
pretrained_net.layers[-3:]
```

接下来，我们创建全卷积网络实例 `net`。
它复制了 ResNet 中所有预训练的卷积层，
但最靠近输出的
最终全局平均池化层
和全连接层除外。

```{.python .input #fcn-the-model-2}
#@tab mxnet
net = nn.HybridSequential()
for layer in pretrained_net.features[:-2]:
    net.add(layer)
```

```{.python .input #fcn-the-model-2}
#@tab pytorch
net = nn.Sequential(*list(pretrained_net.children())[:-2])
```

```{.python .input #fcn-the-model-2}
#@tab jax
# `feature_map` omits the global average pooling and classification head.
```

```{.python .input #fcn-the-model-2}
#@tab tensorflow
# Build the FCN feature extractor: all layers up to (but not including)
# the global average pooling and dense head — i.e., the full conv body.
# The last conv-block output (`features`) is the 1/32-resolution feature
# map; we use it as the new model output, dropping GAP + Dense.
net = keras.Model(inputs=pretrained_net.input, outputs=features)
```

给定高度和宽度分别为 320 和 480 的输入，
`net` 的前向传播会将输入的
高度和宽度缩小到原来的 $1/32$，即 10 和 15。

```{.python .input #fcn-the-model-3}
#@tab mxnet
X = mnp.random.uniform(size=(1, 3, 320, 480))
net(X).shape
```

```{.python .input #fcn-the-model-3}
#@tab pytorch
X = torch.rand(size=(1, 3, 320, 480))
net(X).shape
```

```{.python .input #fcn-the-model-3}
#@tab jax
X = jnp.ones((1, 320, 480, 3))
pretrained_net.feature_map(X).shape
```

```{.python .input #fcn-the-model-3}
#@tab tensorflow
X = tf.random.uniform(shape=(1, 320, 480, 3))
net(X).shape
```

接下来，我们使用一个 $1\times 1$ 卷积层，将输出通道数变换为 Pascal VOC2012 数据集的类别数（21）。
最后，我们需要将特征图的高度和宽度增大 32 倍，从而将其变回输入图像的高度和宽度。
回顾一下 :numref:`sec_padding` 中
卷积层输出形状的计算方法。
由于 $(320-64+16\times2+32)/32=10$ 且 $(480-64+16\times2+32)/32=15$，我们构造一个步幅为 $32$ 的转置卷积层，
并将卷积核的
高度和宽度
设置为 $64$，填充设置为 $16$。
一般而言，
我们可以看出，
对于步幅 $s$、
填充 $s/2$（假设 $s/2$ 为整数）、
以及卷积核的高度和宽度 $2s$，
转置卷积会将输入的
高度和宽度增大 $s$ 倍。

:begin_tab:`jax`
这里 `nnx.ConvTranspose` 使用 `padding='SAME'` 而不是 $16$ 的填充；它使输出恰好是输入高度和宽度的 $32$ 倍。
:end_tab:

:begin_tab:`tensorflow`
这里 Keras 的 `Conv2DTranspose` 使用 `padding='same'` 而不是 $16$ 的填充；它使输出恰好是输入高度和宽度的 $32$ 倍。
:end_tab:

```{.python .input #fcn-the-model-4}
#@tab mxnet
num_classes = 21
net.add(nn.Conv2D(num_classes, kernel_size=1),
        nn.Conv2DTranspose(
            num_classes, kernel_size=64, padding=16, strides=32))
```

```{.python .input #fcn-the-model-4}
#@tab pytorch
num_classes = 21
net.add_module('final_conv', nn.Conv2d(512, num_classes, kernel_size=1))
net.add_module('transpose_conv', nn.ConvTranspose2d(num_classes, num_classes,
                                    kernel_size=64, padding=16, stride=32))
```

```{.python .input #fcn-the-model-4}
#@tab jax
num_classes = 21

class FCN(nnx.Module):
    """Fully Convolutional Network for semantic segmentation."""
    def __init__(self, backbone, num_classes, *, rngs):
        self.backbone = backbone
        self.classifier = nnx.Conv(2048, num_classes, (1, 1), rngs=rngs)
        self.upsample = nnx.ConvTranspose(
            num_classes, num_classes, (64, 64), strides=32, padding='SAME',
            use_bias=False, rngs=rngs)

    def __call__(self, X):
        X = self.backbone.feature_map(X)
        return self.upsample(self.classifier(X))

net = FCN(pretrained_net, num_classes, rngs=nnx.Rngs(0))
print('FCN output shape:',
      net(jnp.ones((1, 320, 480, 3))).shape)
```

```{.python .input #fcn-the-model-4}
#@tab tensorflow
num_classes = 21
# 1x1 conv to reduce channels to num_classes
final_conv = keras.layers.Conv2D(num_classes, kernel_size=1,
                                 kernel_initializer='glorot_uniform')
# Transposed conv: stride=32, kernel=64, padding='same' upsamples 32x
# (for input height/width divisible by 32, output equals input spatial size)
transpose_conv = keras.layers.Conv2DTranspose(
    num_classes, kernel_size=64, strides=32, padding='same', use_bias=False)

inputs = net.input
x = net.output
x = final_conv(x)
x = transpose_conv(x)
fcn_net = keras.Model(inputs=inputs, outputs=x)
print('FCN output shape:', fcn_net(tf.random.uniform((1, 320, 480, 3))).shape)
```

## 初始化转置卷积层


我们已经知道，
转置卷积层可以增大
特征图的高度和宽度。
在图像处理中，我们可能需要
放大图像，即*上采样*（upsampling）。
*双线性插值*（bilinear interpolation）
是常用的上采样技术之一。
它也常用于初始化转置卷积层。

为了解释双线性插值，
假设给定一张输入图像，
我们想计算
上采样后的输出图像的每个像素。
为了计算输出图像在坐标 $(x, y)$ 处的像素，
首先将 $(x, y)$ 映射为输入图像上的坐标 $(x', y')$，例如根据输入尺寸与输出尺寸之比来映射。
注意，映射后的 $x'$ 和 $y'$ 是实数。
然后，找出输入图像上距离坐标
$(x', y')$ 最近的四个像素。
最后，输出图像在坐标 $(x, y)$ 处的像素，
根据输入图像上这四个最近的像素
以及它们与 $(x', y')$ 的相对距离来计算。

双线性插值的上采样
可以由转置卷积层实现，
其卷积核由下面的 `bilinear_kernel` 函数构造。
由于篇幅所限，下面我们只给出 `bilinear_kernel` 函数的实现，
而不讨论其算法设计。

```{.python .input #fcn-initializing-transposed-convolutional-layers-1}
#@tab mxnet
def bilinear_kernel(in_channels, out_channels, kernel_size):
    factor = (kernel_size + 1) // 2
    if kernel_size % 2 == 1:
        center = factor - 1
    else:
        center = factor - 0.5
    og = (mnp.arange(kernel_size).reshape(-1, 1),
          mnp.arange(kernel_size).reshape(1, -1))
    filt = (1 - mnp.abs(og[0] - center) / factor) * \
           (1 - mnp.abs(og[1] - center) / factor)
    weight = mnp.zeros((in_channels, out_channels, kernel_size, kernel_size))
    weight[range(in_channels), range(out_channels), :, :] = filt
    return mnp.array(weight)
```

```{.python .input #fcn-initializing-transposed-convolutional-layers-1}
#@tab pytorch
def bilinear_kernel(in_channels, out_channels, kernel_size):
    factor = (kernel_size + 1) // 2
    if kernel_size % 2 == 1:
        center = factor - 1
    else:
        center = factor - 0.5
    og = (torch.arange(kernel_size).reshape(-1, 1),
          torch.arange(kernel_size).reshape(1, -1))
    filt = (1 - torch.abs(og[0] - center) / factor) * \
           (1 - torch.abs(og[1] - center) / factor)
    weight = torch.zeros((in_channels, out_channels,
                          kernel_size, kernel_size))
    weight[range(in_channels), range(out_channels), :, :] = filt
    return weight
```

```{.python .input #fcn-initializing-transposed-convolutional-layers-1}
#@tab jax
def bilinear_kernel(in_channels, out_channels, kernel_size):
    factor = (kernel_size + 1) // 2
    if kernel_size % 2 == 1:
        center = factor - 1
    else:
        center = factor - 0.5
    og = (np.arange(kernel_size).reshape(-1, 1),
          np.arange(kernel_size).reshape(1, -1))
    filt = (1 - np.abs(og[0] - center) / factor) * \
           (1 - np.abs(og[1] - center) / factor)
    # Flax uses HWIO format for ConvTranspose kernels
    weight = np.zeros((kernel_size, kernel_size, in_channels, out_channels))
    for i in range(min(in_channels, out_channels)):
        weight[:, :, i, i] = filt
    return jnp.array(weight)
```

```{.python .input #fcn-initializing-transposed-convolutional-layers-1}
#@tab tensorflow
def bilinear_kernel(in_channels, out_channels, kernel_size):
    factor = (kernel_size + 1) // 2
    if kernel_size % 2 == 1:
        center = factor - 1
    else:
        center = factor - 0.5
    og = (np.arange(kernel_size).reshape(-1, 1),
          np.arange(kernel_size).reshape(1, -1))
    filt = (1 - np.abs(og[0] - center) / factor) * \
           (1 - np.abs(og[1] - center) / factor)
    # Keras Conv2DTranspose uses HWIO kernel format (height, width, out, in)
    weight = np.zeros((kernel_size, kernel_size, out_channels, in_channels),
                      dtype=np.float32)
    for i in range(min(in_channels, out_channels)):
        weight[:, :, i, i] = filt
    return weight
```

让我们来实验一下由转置卷积层实现的双线性插值上采样。
我们构造一个将高度和宽度
加倍的转置卷积层，
并用 `bilinear_kernel` 函数初始化其卷积核。

```{.python .input #fcn-initializing-transposed-convolutional-layers-2}
#@tab mxnet
conv_trans = nn.Conv2DTranspose(3, kernel_size=4, padding=1, strides=2)
conv_trans.initialize(init.Constant(bilinear_kernel(3, 3, 4)))
```

```{.python .input #fcn-initializing-transposed-convolutional-layers-2}
#@tab pytorch
conv_trans = nn.ConvTranspose2d(3, 3, kernel_size=4, padding=1, stride=2,
                                bias=False)
with torch.no_grad():
    conv_trans.weight.copy_(bilinear_kernel(3, 3, 4));
```

```{.python .input #fcn-initializing-transposed-convolutional-layers-2}
#@tab jax
class BilinearConvTranspose(nnx.Module):
    """A transposed conv layer initialized with bilinear interpolation."""
    def __init__(self, channels, kernel_size, strides, *, rngs):
        self.layer = nnx.ConvTranspose(
            channels, channels, (kernel_size, kernel_size), strides=strides,
            padding='SAME', use_bias=False, rngs=rngs)
        self.layer.kernel[...] = bilinear_kernel(
            channels, channels, kernel_size)

    def __call__(self, X):
        return self.layer(X)

conv_trans = BilinearConvTranspose(3, 4, (2, 2), rngs=nnx.Rngs(0))
```

```{.python .input #fcn-initializing-transposed-convolutional-layers-2}
#@tab tensorflow
# Build a transposed conv layer with bilinear initialization to double H and W
bilinear_w = bilinear_kernel(3, 3, 4)
conv_trans = keras.layers.Conv2DTranspose(
    3, kernel_size=4, strides=2, padding='same', use_bias=False,
    kernel_initializer=tf.constant_initializer(bilinear_w))
# Build the layer by passing a dummy input
_ = conv_trans(tf.zeros((1, 1, 1, 3)))
```

读取图像 `X`，并将上采样输出赋给 `Y`。

:begin_tab:`mxnet`
为了打印图像，我们需要调整通道维的位置。
:end_tab:

:begin_tab:`pytorch`
为了打印图像，我们需要调整通道维的位置。
:end_tab:

```{.python .input #fcn-initializing-transposed-convolutional-layers-3}
#@tab mxnet
img = image.imread('../img/catdog.jpg')
X = mnp.expand_dims(img.astype('float32').transpose(2, 0, 1), axis=0) / 255
Y = conv_trans(X)
out_img = Y[0].transpose(1, 2, 0)
```

```{.python .input #fcn-initializing-transposed-convolutional-layers-3}
#@tab pytorch
img = torchvision.transforms.ToTensor()(d2l.Image.open('../img/catdog.jpg'))
X = img.unsqueeze(0)
Y = conv_trans(X)
out_img = Y[0].permute(1, 2, 0).detach()
```

```{.python .input #fcn-initializing-transposed-convolutional-layers-3}
#@tab jax
img = np.array(Image.open('../img/catdog.jpg')).astype(np.float32) / 255
X = jnp.expand_dims(jnp.array(img), axis=0)  # NHWC
Y = conv_trans(X)
out_img = np.array(Y[0])
```

```{.python .input #fcn-initializing-transposed-convolutional-layers-3}
#@tab tensorflow
img = np.array(Image.open('../img/catdog.jpg')).astype(np.float32) / 255
X = tf.expand_dims(tf.constant(img), axis=0)  # NHWC
Y = conv_trans(X)
out_img = Y[0].numpy()
```

正如我们所见，转置卷积层将图像的高度和宽度都增大了两倍。
除了坐标尺度不同之外，
由双线性插值放大后的图像
与 :numref:`sec_bbox` 中打印的原始图像看起来是一样的。

```{.python .input #fcn-initializing-transposed-convolutional-layers-4}
#@tab mxnet
d2l.set_figsize()
print('input image shape:', img.shape)
d2l.plt.imshow(img.asnumpy());
print('output image shape:', out_img.shape)
d2l.plt.imshow(out_img.asnumpy());
```

```{.python .input #fcn-initializing-transposed-convolutional-layers-4}
#@tab pytorch
d2l.set_figsize()
print('input image shape:', img.permute(1, 2, 0).shape)
d2l.plt.imshow(img.permute(1, 2, 0));
print('output image shape:', out_img.shape)
d2l.plt.imshow(out_img);
```

```{.python .input #fcn-initializing-transposed-convolutional-layers-4}
#@tab jax
d2l.set_figsize()
print('input image shape:', img.shape)
d2l.plt.imshow(img);
print('output image shape:', out_img.shape)
d2l.plt.imshow(out_img);
```

```{.python .input #fcn-initializing-transposed-convolutional-layers-4}
#@tab tensorflow
d2l.set_figsize()
print('input image shape:', img.shape)
d2l.plt.imshow(img);
print('output image shape:', out_img.shape)
d2l.plt.imshow(np.clip(out_img, 0, 1));
```

在全卷积网络中，我们使用双线性插值的上采样来初始化转置卷积层。对于 $1\times 1$ 卷积层，我们使用 Xavier 初始化。

```{.python .input #fcn-initializing-transposed-convolutional-layers-5}
#@tab mxnet
W = bilinear_kernel(num_classes, num_classes, 64)
net[-1].initialize(init.Constant(W))
net[-2].initialize(init=init.Xavier())
```

```{.python .input #fcn-initializing-transposed-convolutional-layers-5}
#@tab pytorch
W = bilinear_kernel(num_classes, num_classes, 64)
net.transpose_conv.weight.data.copy_(W);
```

```{.python .input #fcn-initializing-transposed-convolutional-layers-5}
#@tab jax
# Initialize the FCN with bilinear weights for the transposed conv layer
# and Xavier initialization for the 1x1 conv layer
W = bilinear_kernel(num_classes, num_classes, 64)
net.upsample.kernel[...] = W
```

```{.python .input #fcn-initializing-transposed-convolutional-layers-5}
#@tab tensorflow
# Initialize the transpose conv kernel with bilinear upsampling weights.
# The 1x1 conv was already initialized with Glorot (Xavier) uniform above.
W = bilinear_kernel(num_classes, num_classes, 64)
# Find the Conv2DTranspose layer in fcn_net and set its weights
for layer in fcn_net.layers:
    if isinstance(layer, keras.layers.Conv2DTranspose):
        layer.set_weights([W])
        break
```

## 读取数据集

我们读取 :numref:`sec_semantic_segmentation` 中
介绍的语义分割数据集。
随机裁剪的输出图像形状
被指定为 $320\times 480$：高度和宽度
都可以被 $32$ 整除。

```{.python .input #fcn-reading-the-dataset}
#@tab mxnet,pytorch,tensorflow
batch_size, crop_size = 32, (320, 480)
train_iter, test_iter = d2l.load_data_voc(batch_size, crop_size)
```

```{.python .input #fcn-reading-the-dataset}
#@tab jax
# The NNX ResNet-50 is deeper than the ResNet-18 used in the PyTorch tab, so
# use a smaller minibatch while keeping the same crops and number of epochs.
batch_size, crop_size = 4, (320, 480)
train_iter, test_iter = d2l.load_data_voc(batch_size, crop_size)
```

## 训练


现在我们可以训练构造好的
全卷积网络了。
这里的损失函数和准确率计算
与前面章节图像分类中的
没有本质区别。
由于我们使用
转置卷积层的输出通道
来预测每个像素的类别，
所以在损失计算中指定了通道维。
此外，准确率是基于
所有像素预测类别的正确性
来计算的。

```{.python .input #fcn-training}
#@tab mxnet
num_epochs, lr, wd, devices = 5, 0.001, 1e-3, d2l.try_all_gpus()
loss = gluon.loss.SoftmaxCrossEntropyLoss(axis=1)
net.reset_device(devices)
trainer = gluon.Trainer(net.collect_params(), 'sgd',
                        {'learning_rate': lr, 'wd': wd})
d2l.train_ch13(net, train_iter, test_iter, loss, trainer, num_epochs, devices)
```

```{.python .input #fcn-training}
#@tab pytorch
def loss(inputs, targets):
    return F.cross_entropy(inputs, targets, reduction='none').mean(1).mean(1)

num_epochs, lr, wd, devices = 5, 0.001, 1e-3, d2l.try_all_gpus()
trainer = torch.optim.SGD(net.parameters(), lr=lr, weight_decay=wd)
d2l.train_ch13(net, train_iter, test_iter, loss, trainer, num_epochs, devices)
```

```{.python .input #fcn-training}
#@tab jax
num_epochs, lr, wd = 5, 0.001, 1e-3
def parameter_labels(params):
    return jax.tree_util.tree_map_with_path(
        lambda path, _: ('head' if any(
            getattr(p, 'key', None) in ('classifier', 'upsample')
            for p in path) else 'backbone'), params)

optimizer = nnx.Optimizer(
    net, optax.multi_transform(
        {'head': optax.chain(optax.add_decayed_weights(wd),
                             optax.sgd(lr * 10)),
         'backbone': optax.chain(optax.add_decayed_weights(wd),
                                 optax.sgd(lr))},
        parameter_labels),
    wrt=nnx.Param)
eval_net = nnx.view(net, use_running_average=True, raise_if_not_found=False)

@nnx.jit
def train_step(model, optimizer, X, Y):
    def loss_fn(model):
        logits = model(X)
        loss = optax.softmax_cross_entropy_with_integer_labels(logits, Y)
        return loss.mean(), logits
    (loss, logits), grads = nnx.value_and_grad(loss_fn, has_aux=True)(model)
    optimizer.update(model, grads)
    correct = (jnp.argmax(logits, axis=-1) == Y).sum()
    return loss, correct

@nnx.jit
def eval_step(model, X, Y):
    logits = model(X)
    losses = optax.softmax_cross_entropy_with_integer_labels(logits, Y)
    correct = (jnp.argmax(logits, axis=-1) == Y).sum()
    return losses.sum(), correct

for epoch in range(num_epochs):
    loss_terms, correct_terms, num_pixels = [], [], 0
    for X, Y in train_iter:
        X = jnp.transpose(jnp.array(X), (0, 2, 3, 1))
        Y = jnp.array(Y)
        loss, correct = train_step(net, optimizer, X, Y)
        loss_terms.append(loss * Y.size)
        correct_terms.append(correct)
        num_pixels += Y.size
    val_loss_terms, val_correct_terms, val_pixels = [], [], 0
    for X, Y in test_iter:
        X = jnp.transpose(jnp.array(X), (0, 2, 3, 1))
        Y = jnp.array(Y)
        val_loss, val_correct = eval_step(eval_net, X, Y)
        val_loss_terms.append(val_loss)
        val_correct_terms.append(val_correct)
        val_pixels += Y.size
    loss_sum = float(jnp.stack(loss_terms).sum())
    correct = int(jnp.stack(correct_terms).sum())
    val_loss_sum = float(jnp.stack(val_loss_terms).sum())
    val_correct = int(jnp.stack(val_correct_terms).sum())
    print(f'epoch {epoch + 1}, loss {loss_sum / num_pixels:.3f}, '
          f'pixel acc {correct / num_pixels:.3f}, '
          f'val loss {val_loss_sum / val_pixels:.3f}, '
          f'val pixel acc {val_correct / val_pixels:.3f}')
```

```{.python .input #fcn-training}
#@tab tensorflow
# Each image's loss is the mean of its per-pixel cross-entropies, and an SGD
# step follows the gradient of the minibatch SUM of these image losses. Keras
# therefore logs `loss` per minibatch; the per-pixel cross-entropy is
# reported as a metric. The whole network (backbone + head) is fine-tuned.
class PixelLoss(keras.losses.Loss):
    def call(self, y, logits):
        return tf.reduce_mean(keras.losses.sparse_categorical_crossentropy(
            y, logits, from_logits=True), axis=(1, 2))

num_epochs, lr, wd = 5, 0.001, 1e-3
fcn_net.compile(
    optimizer=keras.optimizers.SGD(learning_rate=lr, weight_decay=wd),
    loss=PixelLoss(reduction='sum'),
    metrics=['accuracy', keras.metrics.SparseCategoricalCrossentropy(
        name='pixel_ce', from_logits=True)],
    # Keras may otherwise select XLA automatically. For this unusually large
    # transposed convolution, XLA's cuDNN autotuning can take tens of minutes
    # before the first training step and offers no benefit to this example.
    jit_compile=False)
fcn_net.fit(train_iter, epochs=num_epochs, validation_data=test_iter,
            verbose=2)
```

## 预测


在预测时，我们需要将输入图像
在每个通道上标准化，
并将图像变换为卷积神经网络所需的四维输入格式。

```{.python .input #fcn-prediction-1}
#@tab mxnet
def predict(img):
    X = test_iter._dataset.normalize_image(img)
    X = mnp.expand_dims(X.transpose(2, 0, 1), axis=0)
    pred = net(X.to_device(devices[0])).argmax(axis=1)
    return pred.reshape(pred.shape[1], pred.shape[2])
```

```{.python .input #fcn-prediction-1}
#@tab pytorch
def predict(img):
    net.eval()
    X = test_iter.dataset.normalize_image(img).unsqueeze(0)
    with torch.no_grad():
        pred = net(X.to(devices[0])).argmax(dim=1)
    return pred.reshape(pred.shape[1], pred.shape[2])
```

```{.python .input #fcn-prediction-1}
#@tab jax
def predict(img):
    rgb_mean = np.array([0.485, 0.456, 0.406])
    rgb_std = np.array([0.229, 0.224, 0.225])
    X = (img.astype(np.float32) / 255 - rgb_mean) / rgb_std
    X = jnp.expand_dims(jnp.array(X), axis=0)  # NHWC
    pred = nnx.view(net, use_running_average=True,
                    raise_if_not_found=False)(X)
    return jnp.argmax(pred, axis=-1).reshape(pred.shape[1], pred.shape[2])
```

```{.python .input #fcn-prediction-1}
#@tab tensorflow
def predict(img):
    rgb_mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    rgb_std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    X = (img.astype(np.float32) / 255 - rgb_mean) / rgb_std
    X = tf.expand_dims(tf.constant(X), axis=0)  # NHWC
    pred = fcn_net(X, training=False)  # (1, H, W, num_classes)
    return tf.reshape(tf.argmax(pred, axis=-1), pred.shape[1:3])
```

为了可视化每个像素的预测类别，我们将预测类别映射回其在数据集中的标签颜色。

```{.python .input #fcn-prediction-2}
#@tab mxnet
def label2image(pred):
    colormap = mnp.array(d2l.VOC_COLORMAP, device=devices[0], dtype='uint8')
    X = pred.astype('int32')
    return colormap[X, :]
```

```{.python .input #fcn-prediction-2}
#@tab pytorch
def label2image(pred):
    colormap = torch.tensor(d2l.VOC_COLORMAP, device=devices[0])
    X = pred.long()
    return colormap[X, :]
```

```{.python .input #fcn-prediction-2}
#@tab jax
def label2image(pred):
    colormap = jnp.array(d2l.VOC_COLORMAP, dtype=jnp.uint8)
    X = pred.astype(jnp.int32)
    return colormap[X, :]
```

```{.python .input #fcn-prediction-2}
#@tab tensorflow
def label2image(pred):
    colormap = tf.constant(d2l.VOC_COLORMAP, dtype=tf.uint8)
    X = tf.cast(pred, tf.int32)
    return tf.gather(colormap, X)
```

测试数据集中的图像大小和形状各不相同。
由于模型使用的是步幅为 32 的转置卷积层，
当输入图像的高度或宽度不能被 32 整除时，
转置卷积层输出的高度或宽度
会偏离输入图像的形状。
为了解决这个问题，
我们可以在图像中裁剪出多块高度和宽度
为 32 的整数倍的矩形区域，
并分别对这些区域中的像素
进行前向传播。
注意，
这些矩形区域的并集需要完全覆盖输入图像。
当某个像素被多个矩形区域覆盖时，
同一像素在这些区域中的转置卷积输出的平均值
可以被输入
softmax 操作
来预测类别。


为简单起见，我们只读取几张较大的测试图像，
并从图像的左上角开始裁剪出一个 $320\times480$ 的区域来进行预测。
对于这些测试图像，我们
逐行打印它们的裁剪区域、
预测结果
和真实标签。

```{.python .input #fcn-prediction-3}
#@tab mxnet
voc_dir = d2l.download_extract('voc2012', 'VOCdevkit/VOC2012')
test_images, test_labels = d2l.read_voc_images(voc_dir, False)
n, imgs = 4, []
for i in range(n):
    crop_rect = (0, 0, 480, 320)
    X = image.fixed_crop(test_images[i], *crop_rect)
    pred = label2image(predict(X))
    imgs += [X, pred, image.fixed_crop(test_labels[i], *crop_rect)]
d2l.show_images(imgs[::3] + imgs[1::3] + imgs[2::3], 3, n, scale=2);
```

```{.python .input #fcn-prediction-3}
#@tab pytorch
voc_dir = d2l.download_extract('voc2012', 'VOCdevkit/VOC2012')
test_images, test_labels = d2l.read_voc_images(voc_dir, False)
n, imgs = 4, []
for i in range(n):
    crop_rect = (0, 0, 320, 480)
    X = torchvision.transforms.functional.crop(test_images[i], *crop_rect)
    pred = label2image(predict(X))
    imgs += [X.permute(1,2,0), pred.cpu(),
             torchvision.transforms.functional.crop(
                 test_labels[i], *crop_rect).permute(1,2,0)]
d2l.show_images(imgs[::3] + imgs[1::3] + imgs[2::3], 3, n, scale=2);
```

```{.python .input #fcn-prediction-3}
#@tab jax
voc_dir = d2l.download_extract('voc2012', 'VOCdevkit/VOC2012')
test_images, test_labels = d2l.read_voc_images(voc_dir, False)
n, imgs = 4, []
for i in range(n):
    # Crop HWC arrays: top=0, left=0, height=320, width=480
    X = test_images[i][:320, :480, :]
    pred = label2image(predict(X))
    label_crop = test_labels[i][:320, :480, :]
    imgs += [X, np.array(pred), label_crop]
d2l.show_images(imgs[::3] + imgs[1::3] + imgs[2::3], 3, n, scale=2);
```

```{.python .input #fcn-prediction-3}
#@tab tensorflow
voc_dir = d2l.download_extract('voc2012', 'VOCdevkit/VOC2012')
test_images, test_labels = d2l.read_voc_images(voc_dir, False)
n, imgs = 4, []
for i in range(n):
    # Crop HWC arrays: top=0, left=0, height=320, width=480
    X = test_images[i][:320, :480, :]
    pred = label2image(predict(X))
    label_crop = test_labels[i][:320, :480, :]
    imgs += [X, pred.numpy(), label_crop]
d2l.show_images(imgs[::3] + imgs[1::3] + imgs[2::3], 3, n, scale=2);
```

## 小结

* 全卷积网络先使用卷积神经网络提取图像特征，然后通过 $1\times 1$ 卷积层将通道数变换为类别数，最后通过转置卷积将特征图的高度和宽度变换回输入图像的高度和宽度。
* 在全卷积网络中，我们可以使用双线性插值的上采样来初始化转置卷积层。


## 练习

1. 如果我们在实验中为转置卷积层使用 Xavier 初始化，结果会如何变化？
1. 正文在没有推导的情况下直接使用了 `bilinear_kernel`。请为 `bilinear_kernel(1, 1, 4)` 推导一遍，这是步幅为 2、输出为输入两倍大小的 `conv_trans` 层的卷积核。
    1. 证明这个 $4\times 4$ 卷积核是一个向量与其自身的外积，并给出这个向量。
    1. 在一维情形下，计算该转置卷积对输入 $(a, b, c)$ 的六个输出。证明其中四个内部输出是输入在相邻输入像素之间 $1/4$ 和 $3/4$ 处的线性插值，并求出第一个和最后一个输出与相邻输入像素相差的因子。
    1. 预测二维输出左上角像素与输入左上角像素之比，并通过将 `conv_trans` 应用于本节的猫狗图像，对三个颜色通道逐一验证。
1. 你能通过调整超参数进一步提高模型的准确率吗？
1. 预测测试图像中所有像素的类别。
1. 像素准确率被背景类主导。对于训练好的网络，请计算 `test_iter` 的测试裁剪区域上每个类别的交并比（intersection over union，IoU）：即同时被预测为类别 $c$ 且被标注为类别 $c$ 的像素数，除以被预测为 $c$ 或被标注为 $c$ 的像素数，两个计数都在整个测试集上累计。在测试像素准确率旁报告这 21 个类别的平均 IoU，列出 IoU 最低的五个类别，并描述这些类别的共同点。
1. 原始的全卷积网络论文还使用了一些中间卷积神经网络层的输出 :cite:`Long.Shelhamer.Darrell.2015`。请尝试实现这一想法。

:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/377)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/1582)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/1582)
:end_tab:

:begin_tab:`tensorflow`
[Discussions](https://d2l.discourse.group/t/1582)
:end_tab:

<!-- slides -->

::: {.slide title="全卷积网络"}
**全卷积网络**（fully convolutional network，Long、Shelhamer、
Darrell 2015）是实现逐像素预测的最简路径：

1. 从一个预训练的分类卷积神经网络（ResNet）出发。
2. 去掉全局平均池化层和最终的全连接层。
3. 用一个映射到 `num_classes` 的 1×1 卷积替换。
4. 通过转置卷积上采样回输入分辨率。

全程没有全连接层 — 可作用于任意输入尺寸，在输入
分辨率下输出类别得分图。
:::

::: {.slide title="架构"}
![FCN：预训练 CNN 主干 + 1×1 卷积 → 类别得分 → 转置卷积上采样。](../img/fcn.svg){width=82%}
:::

::: {.slide title="Setup"}
@fcn-fully-convolutional-networks
:::

::: {.slide title="预训练主干" except="pytorch,tensorflow"}
在 ImageNet 上预训练的 ResNet-18。去掉头部（平均池化 +
全连接）；保留生成 $\frac{H}{32} \times \frac{W}{32}$
特征图的卷积主干：

@fcn-the-model-1
:::

::: {.slide title="预训练主干" only="pytorch"}
在 ImageNet 上预训练的 ResNet-18。去掉头部（平均池化 +
全连接）；保留生成 $\frac{H}{32} \times \frac{W}{32}$
特征图的卷积主干：

@-fcn-the-model-1

最后三个子模块是最后一个残差阶段 `layer4`、
全局平均池化和 1000 类的 `fc` 层；FCN
去掉后两个。
:::

::: {.slide title="预训练主干" only="tensorflow"}
在 ImageNet 上预训练的 ResNet-18。去掉头部（平均池化 +
全连接）；保留生成 $\frac{H}{32} \times \frac{W}{32}$
特征图的卷积主干：

@-fcn-the-model-1[1-16]
:::

::: {.slide title="预训练主干：ResNet-18 主体" only="tensorflow"}
@-fcn-the-model-1[18-24]

@-fcn-the-model-1[26-37]
:::

::: {.slide title="预训练主干：头部与权重" only="tensorflow"}
@fcn-the-model-1[38-]
:::

::: {.slide title="构建 FCN"}
去掉分类头后，主干生成的是低分辨率特征图。
新的 FCN 头必须在把通道变换为类别 logits 的同时
恢复原始空间分辨率。

@fcn-the-model-2

. . .

@fcn-the-model-3
:::

::: {.slide title="分类与上采样头"}
$1 \times 1$ 卷积将特征映射到 21 个 VOC 类别；随后的
转置卷积上采样 32× 回输入分辨率：

@fcn-the-model-4
:::

::: {.slide title="转置卷积的双线性初始化"}
随机初始化的 32× 上采样器难以训练。
将其初始化为双线性插值 — 一个合理的
起点，再从中微调：

@fcn-initializing-transposed-convolutional-layers-1
:::

::: {.slide title="上采样正确性检查"}
将初始化好的转置卷积应用到一张图像上。
输出应该更大但视觉上相似，因为
卷积核的初始值是双线性插值而非
随机噪声：

@fcn-initializing-transposed-convolutional-layers-2

. . .

@fcn-initializing-transposed-convolutional-layers-3
:::

::: {.slide title="双线性初始化（续）"}
打印出的形状应确认空间上的放大：

@fcn-initializing-transposed-convolutional-layers-4
:::

::: {.slide title="FCN 头的双线性初始化"}
同样的双线性卷积核用于初始化 FCN 的最终
上采样层：

@fcn-initializing-transposed-convolutional-layers-5
:::

::: {.slide title="加载数据"}
@fcn-reading-the-dataset
:::

::: {.slide title="训练" except="jax"}
逐像素交叉熵，对所有输出像素取平均：

@-fcn-training
:::

::: {.slide title="训练：优化器与单步" only="jax"}
逐像素交叉熵，对所有输出像素取平均：

@-fcn-training[1-27]
:::

::: {.slide title="训练：epoch 循环" only="jax"}
@-fcn-training[29-]
:::

::: {.slide title="训练（结果）"}
常用技巧：冻结主干，只训练新的头部 —
几个 epoch 内即可得到合理结果：

@!fcn-training
:::

::: {.slide title="预测"}
在测试图像上运行网络，在类别维上取 argmax，
将类别索引映射回 RGB：

@fcn-prediction-1
:::

::: {.slide title="可视化分割掩码"}
输出网格为：图像、预测、真实标签。预期边界
较粗糙：这个朴素的 FCN 从 32× 下采样的
特征图上采样，没有跳跃连接。

@fcn-prediction-2

. . .

@-fcn-prediction-3
:::

::: {.slide title="可视化分割掩码（结果）"}
@!fcn-prediction-3
:::

::: {.slide title="回顾"}
- FCN = 预训练分类 CNN + 1×1 卷积 +
  转置卷积上采样器。
- 全卷积 → 输入尺寸无关紧要。
- 双线性初始化的转置卷积是可行的起点；
  再从中微调。
- 这是 U-Net（跳跃连接修复模糊）、
  DeepLab（空洞卷积避免繁重的上采样）
  以及现代分割网络背后的蓝图。
:::
