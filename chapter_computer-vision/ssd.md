# 单发多框检测（Single Shot Multibox Detection）
:label:`sec_ssd`

在 :numref:`sec_bbox`--:numref:`sec_object-detection-dataset` 中，
我们介绍了边界框（bounding box）、锚框（anchor box）、
多尺度目标检测，以及目标检测数据集。
现在，我们准备好利用这些背景知识
来设计一个目标检测模型：
单发多框检测（single shot multibox detection，
SSD）:cite:`Liu.Anguelov.Erhan.ea.2016`。
这个模型简单、快速且被广泛使用。
虽然它只是众多目标检测模型中的一种，
但本节中的一些设计原则和实现细节
同样适用于其他模型。


## 模型

:numref:`fig_ssd` 概述了
单发多框检测的设计。
该模型主要由
一个基础网络
和随后的
若干多尺度特征图块组成。
基础网络用于
从输入图像中提取特征，
因此它可以采用较深的 CNN。
例如，
原始的单发多框检测论文
采用了在分类层之前截断的 VGG
网络 :cite:`Liu.Anguelov.Erhan.ea.2016`，
而 ResNet 也被广泛使用。
通过我们的设计，
我们可以让基础网络输出
更大的特征图，
从而生成更多的锚框
来检测较小的目标。
随后，
每个多尺度特征图块
将上一个块的
特征图的高度和宽度
缩小（例如减半），
并使特征图的每个单元
在输入图像上的感受野（receptive field）增大。


回想一下 :numref:`sec_multiscale-object-detection` 中
通过深度神经网络对图像的分层表示
进行多尺度目标检测的设计。
由于 :numref:`fig_ssd` 中
越靠近顶部的多尺度特征图
越小但感受野越大，
因此它们适合检测
数量较少但较大的目标。

简而言之，
单发多框检测
通过其基础网络和若干多尺度特征图块，
生成数量不等、大小各异的锚框，
并通过预测这些锚框（进而预测边界框）的类别和偏移量
来检测大小各异的目标；
因此这是一个多尺度目标检测模型。


![作为多尺度目标检测模型，单发多框检测主要由一个基础网络和随后的若干多尺度特征图块组成。](../img/ssd.svg)
:label:`fig_ssd`


接下来，
我们将描述 :numref:`fig_ssd` 中
不同块的实现细节。首先，我们讨论如何实现
类别和边界框预测。



### 类别预测层

设目标类别的数量为 $q$。
那么锚框有 $q+1$ 个类别，
其中类别 0 是背景。
在某个尺度上，
假设特征图的高度和宽度
分别为 $h$ 和 $w$。
当以这些特征图的
每个空间位置为中心
生成 $a$ 个锚框时，
总共需要对 $hwa$ 个锚框进行分类。
由于参数化开销可能很大，
这往往使得用全连接层进行分类不可行。
回想一下 :numref:`sec_nin` 中
我们如何使用卷积层的通道
来预测类别。
单发多框检测使用相同的技术
来降低模型复杂度。

具体而言，
类别预测层使用一个不改变特征图
宽度或高度的卷积层。
这样，
在特征图的相同空间维度（宽度和高度）上，
输出与输入可以
一一对应。
更具体地说，
输出特征图中任意空间位置
($x$, $y$) 处的通道
表示输入特征图中以
($x$, $y$) 为中心的所有锚框的
类别预测。
为了产生有效的预测，
必须有 $a(q+1)$ 个输出通道，
其中在相同空间位置上，
索引为 $i(q+1) + j$ 的输出通道
表示锚框 $i$（$0 \leq i < a$）
的类别 $j$（$0 \leq j \leq q$）的预测。

下面我们定义这样一个类别预测层，
分别通过参数 `num_anchors` 和 `num_classes` 指定 $a$ 和 $q$。
该层使用一个填充为 1 的
$3\times3$ 卷积层。
该卷积层的输入和输出的
宽度与高度保持不变。

```{.python .input #ssd-class-prediction-layer}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #ssd-class-prediction-layer}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #ssd-class-prediction-layer}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #ssd-class-prediction-layer}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #ssd-class-prediction-layer-1}
#@tab mxnet
from mxnet import image
```

```{.python .input #ssd-class-prediction-layer-1}
#@tab pytorch
import torchvision
```

```{.python .input #ssd-class-prediction-layer-1}
#@tab jax
from PIL import Image
```

```{.python .input #ssd-class-prediction-layer-1}
#@tab tensorflow
from tensorflow import keras
```

```{.python .input #ssd-class-prediction-layer-2}
#@tab mxnet
def cls_predictor(num_anchors, num_classes):
    return nn.Conv2D(num_anchors * (num_classes + 1), kernel_size=3,
                     padding=1)
```

```{.python .input #ssd-class-prediction-layer-2}
#@tab pytorch
def cls_predictor(num_inputs, num_anchors, num_classes):
    return nn.Conv2d(num_inputs, num_anchors * (num_classes + 1),
                     kernel_size=3, padding=1)
```

```{.python .input #ssd-class-prediction-layer-2}
#@tab jax
def cls_predictor(num_inputs, num_anchors, num_classes, rngs=None):
    rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
    return nnx.Conv(num_inputs, num_anchors * (num_classes + 1),
                    kernel_size=(3, 3), padding='same', rngs=rngs)
```

```{.python .input #ssd-class-prediction-layer-2}
#@tab tensorflow
def cls_predictor(num_anchors, num_classes):
    return keras.layers.Conv2D(num_anchors * (num_classes + 1),
                               kernel_size=3, padding='same')
```

### 边界框预测层

边界框预测层的设计与类别预测层类似。
唯一的区别在于每个锚框的输出数量：
这里我们需要预测 4 个偏移量，而不是 $q+1$ 个类别。

```{.python .input #ssd-bounding-box-prediction-layer}
#@tab mxnet
def bbox_predictor(num_anchors):
    return nn.Conv2D(num_anchors * 4, kernel_size=3, padding=1)
```

```{.python .input #ssd-bounding-box-prediction-layer}
#@tab pytorch
def bbox_predictor(num_inputs, num_anchors):
    return nn.Conv2d(num_inputs, num_anchors * 4, kernel_size=3, padding=1)
```

```{.python .input #ssd-bounding-box-prediction-layer}
#@tab jax
def bbox_predictor(num_inputs, num_anchors, rngs=None):
    rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
    return nnx.Conv(num_inputs, num_anchors * 4, kernel_size=(3, 3),
                    padding='same', rngs=rngs)
```

```{.python .input #ssd-bounding-box-prediction-layer}
#@tab tensorflow
def bbox_predictor(num_anchors):
    return keras.layers.Conv2D(num_anchors * 4, kernel_size=3, padding='same')
```

### 多尺度下的预测拼接

如前所述，单发多框检测
使用多尺度特征图来生成锚框，
并预测它们的类别和偏移量。
在不同尺度上，
特征图的形状
或以同一单元为中心的锚框数量
可能各不相同。
因此，
不同尺度上的预测输出的
形状也可能不同。

在下面的例子中，
我们为同一小批量
构造两个不同尺度的特征图
`Y1` 和 `Y2`，
其中 `Y2` 的高度和宽度
是 `Y1` 的一半。
我们以类别预测为例。
假设在 `Y1` 和 `Y2` 中，
每个单元分别生成
5 个和 3 个锚框。
进一步假设
目标类别的数量为 10。
对于特征图 `Y1` 和 `Y2`，
类别预测输出的通道数
分别为 $5\times(10+1)=55$ 和 $3\times(10+1)=33$。

:begin_tab:`mxnet`
两种输出形状都是（批量大小，通道数，高度，宽度）。
:end_tab:

:begin_tab:`pytorch`
两种输出形状都是（批量大小，通道数，高度，宽度）。
:end_tab:

:begin_tab:`jax`
两种输出形状都是（批量大小，高度，宽度，通道数），因为 NNX 卷积采用通道在后的布局。
:end_tab:

:begin_tab:`tensorflow`
两种输出形状都是（批量大小，高度，宽度，通道数），因为 Keras 卷积采用通道在后的布局。
:end_tab:

```{.python .input #ssd-concatenating-predictions-for-multiple-scales-1}
#@tab mxnet
def forward(x, block):
    block.initialize()
    return block(x)

Y1 = forward(mnp.zeros((2, 8, 20, 20)), cls_predictor(5, 10))
Y2 = forward(mnp.zeros((2, 16, 10, 10)), cls_predictor(3, 10))
Y1.shape, Y2.shape
```

```{.python .input #ssd-concatenating-predictions-for-multiple-scales-1}
#@tab pytorch
def forward(x, block):
    return block(x)

Y1 = forward(torch.zeros((2, 8, 20, 20)), cls_predictor(8, 5, 10))
Y2 = forward(torch.zeros((2, 16, 10, 10)), cls_predictor(16, 3, 10))
Y1.shape, Y2.shape
```

```{.python .input #ssd-concatenating-predictions-for-multiple-scales-1}
#@tab jax
def forward(x, block):
    # NNX convolutions use NHWC format; input shape: (N, H, W, C)
    return block(x)

Y1 = forward(jnp.zeros((2, 20, 20, 8)), cls_predictor(8, 5, 10))
Y2 = forward(jnp.zeros((2, 10, 10, 16)), cls_predictor(16, 3, 10))
Y1.shape, Y2.shape
```

```{.python .input #ssd-concatenating-predictions-for-multiple-scales-1}
#@tab tensorflow
def forward(x, block):
    # Keras uses NHWC format; input shape: (N, H, W, C)
    return block(x)

Y1 = forward(tf.zeros((2, 20, 20, 8)), cls_predictor(5, 10))
Y2 = forward(tf.zeros((2, 10, 10, 16)), cls_predictor(3, 10))
Y1.shape, Y2.shape
```

如上所示，除了批量大小维度之外，
其余三个维度的尺寸都不同。
为了将这两个预测输出拼接起来以便更高效地计算，
我们将把这些张量变换成更统一的格式。

请注意，
通道维度保存着
以相同位置为中心的锚框的预测。

:begin_tab:`mxnet`
我们首先将这个维度移到最内层。
:end_tab:

:begin_tab:`pytorch`
我们首先将这个维度移到最内层。
:end_tab:

:begin_tab:`jax`
这个维度已经是最内层了。
:end_tab:

:begin_tab:`tensorflow`
这个维度已经是最内层了。
:end_tab:

由于不同尺度的批量大小保持不变，
我们可以将预测输出
变换为形状为
（批量大小，高度 $\times$ 宽度 $\times$ 通道数）
的二维张量。
然后我们就可以沿维度 1
拼接不同尺度上的
这些输出。

```{.python .input #ssd-concatenating-predictions-for-multiple-scales-2}
#@tab mxnet
def flatten_pred(pred):
    return npx.batch_flatten(pred.transpose(0, 2, 3, 1))

def concat_preds(preds):
    return mnp.concatenate([flatten_pred(p) for p in preds], axis=1)
```

```{.python .input #ssd-concatenating-predictions-for-multiple-scales-2}
#@tab pytorch
def flatten_pred(pred):
    return torch.flatten(pred.permute(0, 2, 3, 1), start_dim=1)

def concat_preds(preds):
    return torch.cat([flatten_pred(p) for p in preds], dim=1)
```

```{.python .input #ssd-concatenating-predictions-for-multiple-scales-2}
#@tab jax
def flatten_pred(pred):
    # Flax output is NHWC, flatten H*W*C
    return pred.reshape(pred.shape[0], -1)

def concat_preds(preds):
    return jnp.concatenate([flatten_pred(p) for p in preds], axis=1)
```

```{.python .input #ssd-concatenating-predictions-for-multiple-scales-2}
#@tab tensorflow
def flatten_pred(pred):
    # pred is (N, H, W, C); flatten H*W*C with channel innermost so that
    # the resulting layout matches multibox_prior's anchor ordering
    return tf.reshape(pred, (tf.shape(pred)[0], -1))

def concat_preds(preds):
    return tf.concat([flatten_pred(p) for p in preds], axis=1)
```

这样一来，
尽管 `Y1` 和 `Y2` 在通道、高度和宽度上
尺寸各不相同，
我们仍然可以拼接同一小批量在这两个不同尺度上的预测输出。

```{.python .input #ssd-concatenating-predictions-for-multiple-scales-3}
concat_preds([Y1, Y2]).shape
```

### 下采样块

为了检测多个尺度上的目标，
我们定义如下的下采样块，
它将输入特征图的高度和宽度减半。
实际上，
这个块沿用了 :numref:`subsec_vgg-blocks` 中
VGG 块的设计。
更具体地说，
每个下采样块由
两个填充为 1 的 $3\times3$ 卷积层
和一个步幅为 2 的 $2\times2$ 最大池化层组成。
我们知道，填充为 1 的 $3\times3$ 卷积层不会改变特征图的形状。
但是，随后的 $2\times2$ 最大池化会将输入特征图的高度和宽度减半。
对于这个下采样块的输入和输出特征图，
由于 $1\times 2+(3-1)+(3-1)=6$，
输出中的每个单元
在输入上都有一个 $6\times6$ 的感受野。
因此，下采样块扩大了其输出特征图中每个单元的感受野。

```{.python .input #ssd-downsampling-block-1}
#@tab mxnet
def down_sample_blk(num_channels):
    blk = nn.Sequential()
    for _ in range(2):
        blk.add(nn.Conv2D(num_channels, kernel_size=3, padding=1),
                nn.BatchNorm(in_channels=num_channels),
                nn.Activation('relu'))
    blk.add(nn.MaxPool2D(2))
    return blk
```

```{.python .input #ssd-downsampling-block-1}
#@tab pytorch
def down_sample_blk(in_channels, out_channels):
    blk = []
    for _ in range(2):
        blk.append(nn.Conv2d(in_channels, out_channels,
                             kernel_size=3, padding=1))
        blk.append(nn.BatchNorm2d(out_channels))
        blk.append(nn.ReLU())
        in_channels = out_channels
    blk.append(nn.MaxPool2d(2))
    return nn.Sequential(*blk)
```

```{.python .input #ssd-downsampling-block-1}
#@tab jax
class DownSampleBlk(nnx.Module):
    def __init__(self, in_channels, out_channels, rngs=None):
        rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
        # Running averages decay 0.9; the variance is computed in two passes
        bn = lambda: nnx.BatchNorm(out_channels, momentum=0.9,
                                   use_fast_variance=False, rngs=rngs)
        self.layers = nnx.List([
            nnx.Conv(in_channels, out_channels, (3, 3), padding='same',
                     rngs=rngs),
            bn(), nnx.relu,
            nnx.Conv(out_channels, out_channels, (3, 3), padding='same',
                     rngs=rngs),
            bn(), nnx.relu])

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        x = nnx.max_pool(x, window_shape=(2, 2), strides=(2, 2))
        return x
```

```{.python .input #ssd-downsampling-block-1}
#@tab tensorflow
def down_sample_blk(num_channels):
    blk = keras.Sequential()
    for _ in range(2):
        blk.add(keras.layers.Conv2D(num_channels, kernel_size=3,
                                    padding='same'))
        # Running averages decay 0.9 and epsilon is 1e-5
        blk.add(keras.layers.BatchNormalization(momentum=0.9, epsilon=1e-5))
        blk.add(keras.layers.ReLU())
    blk.add(keras.layers.MaxPool2D(pool_size=2, strides=2))
    return blk
```

在下面的例子中，我们构造的下采样块会改变输入通道的数量，并将输入特征图的高度和宽度减半。

```{.python .input #ssd-downsampling-block-2}
#@tab mxnet
forward(mnp.zeros((2, 3, 20, 20)), down_sample_blk(10)).shape
```

```{.python .input #ssd-downsampling-block-2}
#@tab pytorch
forward(torch.zeros((2, 3, 20, 20)), down_sample_blk(3, 10)).shape
```

```{.python .input #ssd-downsampling-block-2}
#@tab jax
forward(jnp.zeros((2, 20, 20, 3)), DownSampleBlk(3, 10)).shape
```

```{.python .input #ssd-downsampling-block-2}
#@tab tensorflow
forward(tf.zeros((2, 20, 20, 3)), down_sample_blk(10)).shape
```

### 基础网络块

基础网络块用于从输入图像中提取特征。
为了简单起见，
我们构造一个由三个下采样块组成的
小型基础网络，
每个块将通道数翻倍。
给定 $256\times256$ 的输入图像，
这个基础网络块输出 $32 \times 32$ 的特征图
（$256/2^3=32$）。

```{.python .input #ssd-base-network-block}
#@tab mxnet
def base_net():
    blk = nn.Sequential()
    for num_filters in [16, 32, 64]:
        blk.add(down_sample_blk(num_filters))
    return blk

forward(mnp.zeros((2, 3, 256, 256)), base_net()).shape
```

```{.python .input #ssd-base-network-block}
#@tab pytorch
def base_net():
    blk = []
    num_filters = [3, 16, 32, 64]
    for i in range(len(num_filters) - 1):
        blk.append(down_sample_blk(num_filters[i], num_filters[i+1]))
    return nn.Sequential(*blk)

forward(torch.zeros((2, 3, 256, 256)), base_net()).shape
```

```{.python .input #ssd-base-network-block}
#@tab jax
class BaseNet(nnx.Module):
    def __init__(self, rngs=None):
        rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
        self.blks = nnx.List([DownSampleBlk(3, 16, rngs),
                              DownSampleBlk(16, 32, rngs),
                              DownSampleBlk(32, 64, rngs)])

    def __call__(self, x):
        for blk in self.blks:
            x = blk(x)
        return x

forward(jnp.zeros((2, 256, 256, 3)), BaseNet()).shape
```

```{.python .input #ssd-base-network-block}
#@tab tensorflow
def base_net():
    blk = keras.Sequential()
    for num_filters in [16, 32, 64]:
        blk.add(down_sample_blk(num_filters))
    return blk

forward(tf.zeros((2, 256, 256, 3)), base_net()).shape
```

### 完整的模型


完整的
单发多框检测模型
由五个块组成。
每个块产生的特征图
既用于
(i) 生成锚框，
也用于 (ii) 预测这些锚框的类别和偏移量。
在这五个块中，
第一个块
是基础网络块，
第二个到第四个块是
下采样块，
最后一个块
使用全局最大池化
将高度和宽度都降到 1。
严格来说，
第二个到第五个块
都是 :numref:`fig_ssd` 中的
那些
多尺度特征图块。

```{.python .input #ssd-the-complete-model-1}
#@tab mxnet
def get_blk(i):
    if i == 0:
        blk = base_net()
    elif i == 4:
        blk = nn.GlobalMaxPool2D()
    else:
        blk = down_sample_blk(128)
    return blk
```

```{.python .input #ssd-the-complete-model-1}
#@tab pytorch
def get_blk(i):
    if i == 0:
        blk = base_net()
    elif i == 1:
        blk = down_sample_blk(64, 128)
    elif i == 4:
        blk = nn.AdaptiveMaxPool2d((1,1))
    else:
        blk = down_sample_blk(128, 128)
    return blk
```

```{.python .input #ssd-the-complete-model-1}
#@tab jax
def get_blk(i):
    if i == 0:
        return BaseNet()
    elif i == 1:
        return DownSampleBlk(64, 128)
    elif i == 4:
        return None  # Global max pooling handled in TinySSD
    else:
        return DownSampleBlk(128, 128)
```

```{.python .input #ssd-the-complete-model-1}
#@tab tensorflow
def get_blk(i):
    if i == 0:
        return base_net()
    elif i == 4:
        return keras.layers.GlobalMaxPool2D(keepdims=True)
    else:
        return down_sample_blk(128)
```

现在我们为每个块定义前向传播。
与图像分类任务不同，
这里的输出包括
(i) CNN 特征图 `Y`，
(ii) 使用当前尺度下的 `Y` 生成的锚框，
以及 (iii)（基于 `Y`）为这些锚框
预测的类别和偏移量。

```{.python .input #ssd-the-complete-model-2}
#@tab mxnet
def blk_forward(X, blk, size, ratio, cls_predictor, bbox_predictor):
    Y = blk(X)
    anchors = d2l.multibox_prior(Y, sizes=size, ratios=ratio)
    cls_preds = cls_predictor(Y)
    bbox_preds = bbox_predictor(Y)
    return (Y, anchors, cls_preds, bbox_preds)
```

```{.python .input #ssd-the-complete-model-2}
#@tab pytorch
def blk_forward(X, blk, size, ratio, cls_predictor, bbox_predictor):
    Y = blk(X)
    anchors = d2l.multibox_prior(Y, sizes=size, ratios=ratio)
    cls_preds = cls_predictor(Y)
    bbox_preds = bbox_predictor(Y)
    return (Y, anchors, cls_preds, bbox_preds)
```

```{.python .input #ssd-the-complete-model-2}
#@tab jax
def blk_forward(X, blk, size, ratio, cls_predictor, bbox_predictor):
    Y = (blk(X) if blk is not None else
         X.max(axis=(1, 2), keepdims=True))
    # Convert NHWC to NCHW for multibox_prior
    Y_nchw = jnp.transpose(Y, (0, 3, 1, 2))
    anchors = d2l.multibox_prior(Y_nchw, sizes=size, ratios=ratio)
    # Keep predictions in NHWC; flatten_pred relies on channel-last layout
    # to align each anchor's class and box predictions with multibox_prior.
    cls_preds = cls_predictor(Y)
    bbox_preds = bbox_predictor(Y)
    return Y, anchors, cls_preds, bbox_preds
```

```{.python .input #ssd-the-complete-model-2}
#@tab tensorflow
def blk_forward(X, blk, size, ratio, cls_predictor, bbox_predictor,
                training=False):
    Y = blk(X, training=training)
    # Keras uses NHWC; multibox_prior expects NCHW (shape[-2:] = H, W)
    Y_nchw = tf.transpose(Y, (0, 3, 1, 2))
    anchors = d2l.multibox_prior(Y_nchw, sizes=size, ratios=ratio)
    # Keep cls_preds and bbox_preds in NHWC; flatten_pred relies on the
    # channel-last memory layout to align with multibox_prior's anchor order
    cls_preds = cls_predictor(Y, training=training)
    bbox_preds = bbox_predictor(Y, training=training)
    return (Y, anchors, cls_preds, bbox_preds)
```

回想 :numref:`fig_ssd` 中
越靠近顶部的多尺度特征图块
用于检测越大的目标；
因此它需要生成更大的锚框。
在上述前向传播中，
在每个多尺度特征图块上，
我们通过所调用的 `multibox_prior` 函数的
`sizes` 参数（在 :numref:`sec_anchor` 中描述）
传入一个包含两个尺度值的列表。
在下文中，
将 0.2 到 1.05 的区间
平均分成五份，
以确定这五个块上较小的尺度值：0.2、0.37、0.54、0.71 和 0.88。
然后，较大的尺度值
由
$\sqrt{0.2 \times 0.37} = 0.272$、$\sqrt{0.37 \times 0.54} = 0.447$ 等给出。



```{.python .input #ssd-the-complete-model-3}
sizes = [[0.2, 0.272], [0.37, 0.447], [0.54, 0.619], [0.71, 0.79],
         [0.88, 0.961]]
ratios = [[1, 2, 0.5]] * 5
num_anchors = len(sizes[0]) + len(ratios[0]) - 1
```

```{.python .input #ssd-the-complete-model-4}
#@tab mxnet
class TinySSD(nn.Block):
    def __init__(self, num_classes):
        super(TinySSD, self).__init__()
        self.num_classes = num_classes
        for i in range(5):
            # Equivalent to the assignment statement `self.blk_i = get_blk(i)`
            setattr(self, f'blk_{i}', get_blk(i))
            setattr(self, f'cls_{i}', cls_predictor(num_anchors, num_classes))
            setattr(self, f'bbox_{i}', bbox_predictor(num_anchors))

    def forward(self, X):
        anchors, cls_preds, bbox_preds = [None] * 5, [None] * 5, [None] * 5
        for i in range(5):
            # Here `getattr(self, 'blk_%d' % i)` accesses `self.blk_i`
            X, anchors[i], cls_preds[i], bbox_preds[i] = blk_forward(
                X, getattr(self, f'blk_{i}'), sizes[i], ratios[i],
                getattr(self, f'cls_{i}'), getattr(self, f'bbox_{i}'))
        anchors = mnp.concatenate(anchors, axis=1)
        cls_preds = concat_preds(cls_preds)
        cls_preds = cls_preds.reshape(
            cls_preds.shape[0], -1, self.num_classes + 1)
        bbox_preds = concat_preds(bbox_preds)
        return anchors, cls_preds, bbox_preds
```

```{.python .input #ssd-the-complete-model-4}
#@tab pytorch
class TinySSD(nn.Module):
    def __init__(self, num_classes, **kwargs):
        super(TinySSD, self).__init__(**kwargs)
        self.num_classes = num_classes
        idx_to_in_channels = [64, 128, 128, 128, 128]
        for i in range(5):
            # Equivalent to the assignment statement `self.blk_i = get_blk(i)`
            setattr(self, f'blk_{i}', get_blk(i))
            setattr(self, f'cls_{i}', cls_predictor(idx_to_in_channels[i],
                                                    num_anchors, num_classes))
            setattr(self, f'bbox_{i}', bbox_predictor(idx_to_in_channels[i],
                                                      num_anchors))

    def forward(self, X):
        anchors, cls_preds, bbox_preds = [None] * 5, [None] * 5, [None] * 5
        for i in range(5):
            # Here `getattr(self, 'blk_%d' % i)` accesses `self.blk_i`
            X, anchors[i], cls_preds[i], bbox_preds[i] = blk_forward(
                X, getattr(self, f'blk_{i}'), sizes[i], ratios[i],
                getattr(self, f'cls_{i}'), getattr(self, f'bbox_{i}'))
        anchors = torch.cat(anchors, dim=1)
        cls_preds = concat_preds(cls_preds)
        cls_preds = cls_preds.reshape(
            cls_preds.shape[0], -1, self.num_classes + 1)
        bbox_preds = concat_preds(bbox_preds)
        return anchors, cls_preds, bbox_preds
```

```{.python .input #ssd-the-complete-model-4}
#@tab jax
class TinySSD(nnx.Module):
    def __init__(self, num_classes, rngs=None):
        rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
        self.num_classes = num_classes
        self.blks = nnx.List([BaseNet(rngs), DownSampleBlk(64, 128, rngs),
                              DownSampleBlk(128, 128, rngs),
                              DownSampleBlk(128, 128, rngs)])
        channels = [64, 128, 128, 128, 128]
        self.cls_layers = nnx.List([
            cls_predictor(c, num_anchors, num_classes, rngs)
            for c in channels])
        self.bbox_layers = nnx.List([
            bbox_predictor(c, num_anchors, rngs) for c in channels])

    def __call__(self, X):
        anchors, cls_preds, bbox_preds = [None] * 5, [None] * 5, [None] * 5
        # Convert NCHW input to NHWC for Flax
        X = jnp.transpose(X, (0, 2, 3, 1))
        for i in range(5):
            X = (self.blks[i](X) if i < 4 else
                 X.max(axis=(1, 2), keepdims=True))
            # Convert NHWC to NCHW for multibox_prior
            X_nchw = jnp.transpose(X, (0, 3, 1, 2))
            anchors[i] = d2l.multibox_prior(X_nchw, sizes=sizes[i],
                                            ratios=ratios[i])
            cls_out = self.cls_layers[i](X)
            bbox_out = self.bbox_layers[i](X)
            cls_preds[i] = cls_out
            bbox_preds[i] = bbox_out
        anchors = jnp.concatenate(anchors, axis=1)
        cls_preds = concat_preds(cls_preds)
        cls_preds = cls_preds.reshape(
            cls_preds.shape[0], -1, self.num_classes + 1)
        bbox_preds = concat_preds(bbox_preds)
        return anchors, cls_preds, bbox_preds
```

```{.python .input #ssd-the-complete-model-4}
#@tab tensorflow
#@save
class TinySSD(keras.Model):
    def __init__(self, num_classes, **kwargs):
        super().__init__(**kwargs)
        self.num_classes = num_classes
        self.cls_loss = keras.losses.SparseCategoricalCrossentropy(
            from_logits=True)
        for i in range(5):
            # Equivalent to: self.blk_i, self.cls_i, self.bbox_i
            setattr(self, f'blk_{i}', get_blk(i))
            setattr(self, f'cls_{i}', cls_predictor(num_anchors, num_classes))
            setattr(self, f'bbox_{i}', bbox_predictor(num_anchors))

    def call(self, X, training=False):
        anchors_list = [None] * 5
        cls_preds_list = [None] * 5
        bbox_preds_list = [None] * 5
        # X is expected in NHWC layout (the Keras default)
        for i in range(5):
            blk = getattr(self, f'blk_{i}')
            cls_pred = getattr(self, f'cls_{i}')
            bbox_pred = getattr(self, f'bbox_{i}')
            X, anchors_list[i], cls_preds_list[i], bbox_preds_list[i] = \
                blk_forward(X, blk, sizes[i], ratios[i],
                            cls_pred, bbox_pred, training=training)
        anchors = tf.concat(anchors_list, axis=1)
        cls_preds = concat_preds(cls_preds_list)
        cls_preds = tf.reshape(cls_preds,
                               (tf.shape(cls_preds)[0], -1,
                                self.num_classes + 1))
        bbox_preds = concat_preds(bbox_preds_list)
        return anchors, cls_preds, bbox_preds

    def _compute_ssd_loss(self, cls_preds, cls_labels, bbox_preds,
                          bbox_labels, bbox_masks):
        num_classes = self.num_classes + 1
        cls = self.cls_loss(
            tf.reshape(cls_labels, [-1]),
            tf.reshape(cls_preds, [-1, num_classes]))
        bbox = tf.reduce_mean(
            tf.abs((bbox_preds * bbox_masks) -
                   (bbox_labels * bbox_masks)))
        return cls + bbox

    def train_step(self, data):
        features, target = data
        with tf.GradientTape() as tape:
            anchors, cls_preds, bbox_preds = self(features, training=True)
            bbox_labels, bbox_masks, cls_labels = d2l.multibox_target(
                anchors, target)
            loss = self._compute_ssd_loss(cls_preds, cls_labels,
                                          bbox_preds, bbox_labels, bbox_masks)
        grads = tape.gradient(loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.trainable_variables))
        # Accumulate metrics without syncing large tensors to host
        cls_correct = tf.reduce_sum(
            tf.cast(tf.argmax(cls_preds, axis=-1) ==
                    tf.cast(cls_labels, tf.int64), tf.int64))
        cls_total = tf.cast(tf.size(cls_labels), tf.int64)
        bbox_abs = tf.reduce_sum(
            tf.abs((bbox_preds * bbox_masks) - (bbox_labels * bbox_masks)))
        bbox_total = tf.cast(tf.size(bbox_labels), tf.float32)
        return {'loss': loss,
                'cls_correct': cls_correct, 'cls_total': cls_total,
                'bbox_abs': bbox_abs, 'bbox_total': bbox_total}
```

我们创建一个模型实例，
然后用它对一个小批量的 $256 \times 256$ 图像 `X`
执行前向传播。

如本节前面所示，
第一个块输出 $32 \times 32$ 的特征图。
回想一下，
第二个到第四个下采样块
将高度和宽度减半，
第五个块使用全局池化。
由于特征图空间维度上的
每个单元都会生成 4 个锚框，
在全部五个尺度上，
每张图像总共生成
$(32^2 + 16^2 + 8^2 + 4^2 + 1)\times 4 = 5444$ 个锚框。

```{.python .input #ssd-the-complete-model-5}
#@tab mxnet
net = TinySSD(num_classes=1)
net.initialize()
X = mnp.zeros((32, 3, 256, 256))
anchors, cls_preds, bbox_preds = net(X)

print('output anchors:', anchors.shape)
print('output class preds:', cls_preds.shape)
print('output bbox preds:', bbox_preds.shape)
```

```{.python .input #ssd-the-complete-model-5}
#@tab pytorch
net = TinySSD(num_classes=1)
X = torch.zeros((32, 3, 256, 256))
anchors, cls_preds, bbox_preds = net(X)

print('output anchors:', anchors.shape)
print('output class preds:', cls_preds.shape)
print('output bbox preds:', bbox_preds.shape)
```

```{.python .input #ssd-the-complete-model-5}
#@tab jax
net = TinySSD(num_classes=1)
X = jnp.zeros((32, 3, 256, 256))
anchors, cls_preds, bbox_preds = net(X)

print('output anchors:', anchors.shape)
print('output class preds:', cls_preds.shape)
print('output bbox preds:', bbox_preds.shape)
```

```{.python .input #ssd-the-complete-model-5}
#@tab tensorflow
net = TinySSD(num_classes=1)
X = tf.zeros((32, 256, 256, 3))  # NHWC for Keras
anchors, cls_preds, bbox_preds = net(X)

print('output anchors:', anchors.shape)
print('output class preds:', cls_preds.shape)
print('output bbox preds:', bbox_preds.shape)
```

## 训练

现在我们将解释
如何训练用于目标检测的
单发多框检测模型。


### 读取数据集并初始化模型

首先，
让我们读取 :numref:`sec_object-detection-dataset` 中
描述的
香蕉检测数据集。

```{.python .input #ssd-reading-the-dataset-and-initializing-the-model-1}
batch_size = 32
train_iter, _ = d2l.load_data_bananas(batch_size)
```

香蕉检测数据集中只有一个类别。定义好模型后，
我们需要初始化其参数并定义
优化算法。

```{.python .input #ssd-reading-the-dataset-and-initializing-the-model-2}
#@tab mxnet
device, net = d2l.try_gpu(), TinySSD(num_classes=1)
net.initialize(init=init.Xavier(), device=device)
trainer = gluon.Trainer(net.collect_params(), 'sgd',
                        {'learning_rate': 0.2, 'wd': 5e-4})
```

```{.python .input #ssd-reading-the-dataset-and-initializing-the-model-2}
#@tab pytorch
device, net = d2l.try_gpu(), TinySSD(num_classes=1)
trainer = torch.optim.SGD(net.parameters(), lr=0.2, weight_decay=5e-4)
```

```{.python .input #ssd-reading-the-dataset-and-initializing-the-model-2}
#@tab jax
net = TinySSD(num_classes=1)
optimizer = nnx.Optimizer(net, optax.chain(optax.add_decayed_weights(5e-4),
                                           optax.sgd(learning_rate=0.2)),
                          wrt=nnx.Param)
train_net = nnx.view(net, use_running_average=False)
eval_net = nnx.view(net, use_running_average=True)
```

```{.python .input #ssd-reading-the-dataset-and-initializing-the-model-2}
#@tab tensorflow
net = TinySSD(num_classes=1)
net.compile(optimizer=keras.optimizers.SGD(learning_rate=0.2,
                                           weight_decay=5e-4))
```

### 定义损失函数和评价函数

目标检测有两种类型的损失。
第一种损失涉及锚框的类别：
其计算可以直接复用我们用于图像分类的
交叉熵损失函数。
第二种损失
涉及正类（非背景）锚框的偏移量：
这是一个回归问题。
不过对于这个回归问题，
这里我们不使用
:numref:`subsec_normal_distribution_and_squared_loss` 中描述的
平方损失。
相反，
我们使用 $\ell_1$ 范数损失，
即预测值与真实值之间
差值的绝对值。
掩码变量 `bbox_masks` 在损失计算中
过滤掉负类锚框和非法（填充）锚框。
最后，我们将
锚框类别损失
与锚框偏移量损失相加，
得到模型的损失函数。

```{.python .input #ssd-defining-loss-and-evaluation-functions-1}
#@tab mxnet
cls_loss = gluon.loss.SoftmaxCrossEntropyLoss()
bbox_loss = gluon.loss.L1Loss()

def calc_loss(cls_preds, cls_labels, bbox_preds, bbox_labels, bbox_masks):
    cls = cls_loss(cls_preds, cls_labels)
    bbox = bbox_loss(bbox_preds * bbox_masks, bbox_labels * bbox_masks)
    return cls + bbox
```

```{.python .input #ssd-defining-loss-and-evaluation-functions-1}
#@tab pytorch
cls_loss = nn.CrossEntropyLoss(reduction='none')
bbox_loss = nn.L1Loss(reduction='none')

def calc_loss(cls_preds, cls_labels, bbox_preds, bbox_labels, bbox_masks):
    batch_size, num_classes = cls_preds.shape[0], cls_preds.shape[2]
    cls = cls_loss(cls_preds.reshape(-1, num_classes),
                   cls_labels.reshape(-1)).reshape(batch_size, -1).mean(dim=1)
    bbox = bbox_loss(bbox_preds * bbox_masks,
                     bbox_labels * bbox_masks).mean(dim=1)
    return cls + bbox
```

```{.python .input #ssd-defining-loss-and-evaluation-functions-1}
#@tab jax
def calc_loss(cls_preds, cls_labels, bbox_preds, bbox_labels, bbox_masks):
    batch_size, num_classes = cls_preds.shape[0], cls_preds.shape[2]
    cls = optax.softmax_cross_entropy_with_integer_labels(
        cls_preds.reshape(-1, num_classes),
        cls_labels.reshape(-1)).reshape(batch_size, -1).mean(axis=1)
    bbox = jnp.abs(
        (bbox_preds * bbox_masks) -
        (bbox_labels * bbox_masks)).mean(axis=1)
    return cls + bbox
```

```{.python .input #ssd-defining-loss-and-evaluation-functions-1}
#@tab tensorflow
# Loss functions are encapsulated in TinySSD._compute_ssd_loss and
# train_step; these module-level helpers mirror the other frameworks for
# use in evaluation after training.
_cls_loss = keras.losses.SparseCategoricalCrossentropy(
    from_logits=True, reduction='none')

def calc_loss(cls_preds, cls_labels, bbox_preds, bbox_labels, bbox_masks):
    batch_size = cls_preds.shape[0]
    num_classes = cls_preds.shape[2]
    # Per-example mean cross-entropy over anchors (shape: (batch_size,))
    cls = tf.reduce_mean(
        tf.reshape(_cls_loss(tf.reshape(cls_labels, [-1]),
                             tf.reshape(cls_preds, [-1, num_classes])),
                   [batch_size, -1]),
        axis=1)
    # Per-example mean L1 bbox loss (shape: (batch_size,)) to match PT/JAX
    bbox = tf.reduce_mean(
        tf.abs((bbox_preds - bbox_labels) * bbox_masks), axis=1)
    return cls + bbox
```

我们可以使用准确率来评价分类结果。
由于偏移量使用了 $\ell_1$ 范数损失，
我们使用*平均绝对误差*来评价
预测的边界框。
这些预测结果
是根据生成的锚框
以及为它们预测的偏移量得到的。

```{.python .input #ssd-defining-loss-and-evaluation-functions-2}
#@tab mxnet
def cls_eval(cls_preds, cls_labels):
    # Because the class prediction results are on the final dimension,
    # `argmax` needs to specify this dimension
    return float((cls_preds.argmax(axis=-1).astype(
        cls_labels.dtype) == cls_labels).sum())

def bbox_eval(bbox_preds, bbox_labels, bbox_masks):
    return float((mnp.abs((bbox_labels - bbox_preds) * bbox_masks)).sum())
```

```{.python .input #ssd-defining-loss-and-evaluation-functions-2}
#@tab pytorch
def cls_eval(cls_preds, cls_labels):
    # Because the class prediction results are on the final dimension,
    # `argmax` needs to specify this dimension
    return float((cls_preds.argmax(dim=-1).type(
        cls_labels.dtype) == cls_labels).sum())

def bbox_eval(bbox_preds, bbox_labels, bbox_masks):
    return float((torch.abs((bbox_labels - bbox_preds) * bbox_masks)).sum())
```

```{.python .input #ssd-defining-loss-and-evaluation-functions-2}
#@tab jax
def cls_eval(cls_preds, cls_labels):
    # Because the class prediction results are on the final dimension,
    # `argmax` needs to specify this dimension
    return float((cls_preds.argmax(axis=-1).astype(
        cls_labels.dtype) == cls_labels).sum())

def bbox_eval(bbox_preds, bbox_labels, bbox_masks):
    return float((jnp.abs((bbox_labels - bbox_preds) * bbox_masks)).sum())
```

```{.python .input #ssd-defining-loss-and-evaluation-functions-2}
#@tab tensorflow
def cls_eval(cls_preds, cls_labels):
    # Because the class prediction results are on the final dimension,
    # `argmax` needs to specify this dimension
    return float(tf.reduce_sum(
        tf.cast(tf.argmax(cls_preds, axis=-1) ==
                tf.cast(cls_labels, tf.int64), tf.int64)))

def bbox_eval(bbox_preds, bbox_labels, bbox_masks):
    return float(tf.reduce_sum(
        tf.abs((bbox_labels - bbox_preds) * bbox_masks)))
```

### 训练模型

在训练模型时，
我们需要在前向传播中生成多尺度锚框（`anchors`），
并预测它们的类别（`cls_preds`）和偏移量（`bbox_preds`）。
然后，我们基于标签信息 `Y`
为这样生成的锚框标注类别（`cls_labels`）和偏移量（`bbox_labels`）。
最后，我们用类别和偏移量的
预测值与标注值
来计算损失函数。
为了简洁起见，
这里省略了对测试数据集的评价。

```{.python .input #ssd-training-the-model}
#@tab mxnet
num_epochs, timer = 20, d2l.Timer()
animator = d2l.Animator(xlabel='epoch', xlim=[1, num_epochs],
                        legend=['class error', 'bbox mae'])
for epoch in range(num_epochs):
    # Sum of training accuracy, no. of examples in sum of training accuracy,
    # Sum of absolute error, no. of examples in sum of absolute error
    metric = d2l.Accumulator(4)
    for features, target in train_iter:
        timer.start()
        X = features.to_device(device)
        Y = target.to_device(device)
        with autograd.record():
            # Generate multiscale anchor boxes and predict their classes and
            # offsets
            anchors, cls_preds, bbox_preds = net(X)
            # Label the classes and offsets of these anchor boxes
            bbox_labels, bbox_masks, cls_labels = d2l.multibox_target(anchors,
                                                                      Y)
            # Calculate the loss function using the predicted and labeled
            # values of the classes and offsets
            l = calc_loss(cls_preds, cls_labels, bbox_preds, bbox_labels,
                          bbox_masks)
        l.backward()
        trainer.step(batch_size)
        metric.add(cls_eval(cls_preds, cls_labels), cls_labels.size,
                   bbox_eval(bbox_preds, bbox_labels, bbox_masks),
                   bbox_labels.size)
    cls_err, bbox_mae = 1 - metric[0] / metric[1], metric[2] / metric[3]
    animator.add(epoch + 1, (cls_err, bbox_mae))
print(f'class err {cls_err:.2e}, bbox mae {bbox_mae:.2e}')
print(f'{len(train_iter._dataset) / timer.stop():.1f} examples/sec on '
      f'{str(device)}')
```

```{.python .input #ssd-training-the-model}
#@tab pytorch
num_epochs, timer = 20, d2l.Timer()
animator = d2l.Animator(xlabel='epoch', xlim=[1, num_epochs],
                        legend=['class error', 'bbox mae'])
net = net.to(device)
for epoch in range(num_epochs):
    # Sum of training accuracy, no. of examples in sum of training accuracy,
    # Sum of absolute error, no. of examples in sum of absolute error
    metric = d2l.Accumulator(4)
    net.train()
    for features, target in train_iter:
        timer.start()
        trainer.zero_grad()
        X, Y = features.to(device), target.to(device)
        # Generate multiscale anchor boxes and predict their classes and
        # offsets
        anchors, cls_preds, bbox_preds = net(X)
        # Label the classes and offsets of these anchor boxes
        bbox_labels, bbox_masks, cls_labels = d2l.multibox_target(anchors, Y)
        # Calculate the loss function using the predicted and labeled values
        # of the classes and offsets
        l = calc_loss(cls_preds, cls_labels, bbox_preds, bbox_labels,
                      bbox_masks)
        l.mean().backward()
        trainer.step()
        metric.add(cls_eval(cls_preds, cls_labels), cls_labels.numel(),
                   bbox_eval(bbox_preds, bbox_labels, bbox_masks),
                   bbox_labels.numel())
    cls_err, bbox_mae = 1 - metric[0] / metric[1], metric[2] / metric[3]
    animator.add(epoch + 1, (cls_err, bbox_mae))
print(f'class err {cls_err:.2e}, bbox mae {bbox_mae:.2e}')
print(f'{len(train_iter.dataset) / timer.stop():.1f} examples/sec on '
      f'{str(device)}')
```

```{.python .input #ssd-training-the-model}
#@tab jax
@nnx.jit
def train_step(net, optimizer, X, Y):
    def loss_fn(net):
        anchors, cls_preds, bbox_preds = net(X)
        bbox_labels, bbox_masks, cls_labels = d2l.multibox_target(anchors, Y)
        l = calc_loss(cls_preds, cls_labels, bbox_preds, bbox_labels,
                      bbox_masks)
        return l.mean(), (cls_preds, bbox_preds, bbox_labels, bbox_masks,
                          cls_labels)

    (loss, aux), grads = nnx.value_and_grad(loss_fn, has_aux=True)(net)
    optimizer.update(net, grads)
    cls_preds, bbox_preds, bbox_labels, bbox_masks, cls_labels = aux
    # Compute scalar metrics inside the jit so we don't ship large tensors
    # back to the host every step.
    cls_correct = (cls_preds.argmax(axis=-1).astype(cls_labels.dtype)
                   == cls_labels).sum()
    cls_count = jnp.array(cls_labels.size, dtype=cls_correct.dtype)
    bbox_abs_sum = jnp.abs((bbox_labels - bbox_preds) * bbox_masks).sum()
    bbox_count = jnp.array(bbox_labels.size, dtype=bbox_abs_sum.dtype)
    return loss, cls_correct, cls_count, bbox_abs_sum, bbox_count

num_epochs, timer = 20, d2l.Timer()
animator = d2l.Animator(xlabel='epoch', xlim=[1, num_epochs],
                        legend=['class error', 'bbox mae'])
for epoch in range(num_epochs):
    # Sum of training accuracy, no. of examples in sum of training accuracy,
    # Sum of absolute error, no. of examples in sum of absolute error
    cls_correct_sum = 0.0
    cls_total = 0.0
    bbox_abs_total = 0.0
    bbox_total = 0.0
    for features, target in train_iter:
        timer.start()
        X, Y = jnp.asarray(features), jnp.asarray(target)
        loss, cls_correct, cls_count, bbox_abs_sum, bbox_count = train_step(
            train_net, optimizer, X, Y)
        cls_correct_sum += cls_correct
        cls_total += cls_count
        bbox_abs_total += bbox_abs_sum
        bbox_total += bbox_count
    cls_err = float(1 - cls_correct_sum / cls_total)
    bbox_mae = float(bbox_abs_total / bbox_total)
    animator.add(epoch + 1, (cls_err, bbox_mae))
print(f'class err {cls_err:.2e}, bbox mae {bbox_mae:.2e}')
print(f'{len(train_iter.arrays[0]) / timer.stop():.1f} examples/sec on '
      f'{str(jax.devices()[0])}')
```

```{.python .input #ssd-training-the-model}
#@tab tensorflow
num_epochs, timer = 20, d2l.Timer()
animator = d2l.Animator(xlabel='epoch', xlim=[1, num_epochs],
                        legend=['class error', 'bbox mae'])
# Anchors depend only on the input *shape*, so for a fixed input size
# they're constant across the epoch. Grab them once here and reuse
# them in every batch's multibox_target call — saves one forward pass
# per step.
sample_features, _ = next(iter(train_iter))
sample_features = tf.cast(sample_features, tf.float32)
anchors_static, _, _ = net(sample_features, training=False)
# `multibox_target` mixes TF ops with NumPy / `.numpy()` calls, which
# can't run inside `@tf.function`. We keep it eager and only put the
# pure-TF gradient step under @tf.function. The wrapper closes over
# `net` so its trainable variables aren't @tf.function arguments
# (which would re-trace each call) — same pattern that worked for
# gan / dcgan.
@tf.function(reduce_retracing=True)
def _grad_step(features, bbox_labels, bbox_masks, cls_labels):
    with tf.GradientTape() as tape:
        _, cls_preds, bbox_preds = net(features, training=True)
        loss = net._compute_ssd_loss(cls_preds, cls_labels, bbox_preds,
                                     bbox_labels, bbox_masks)
    grads = tape.gradient(loss, net.trainable_variables)
    net.optimizer.apply_gradients(zip(grads, net.trainable_variables))
    cls_correct = tf.reduce_sum(
        tf.cast(tf.argmax(cls_preds, axis=-1) ==
                tf.cast(cls_labels, tf.int64), tf.int64))
    cls_total = tf.cast(tf.size(cls_labels), tf.int64)
    bbox_abs = tf.reduce_sum(
        tf.abs((bbox_preds * bbox_masks) - (bbox_labels * bbox_masks)))
    bbox_total = tf.cast(tf.size(bbox_labels), tf.float32)
    return loss, cls_correct, cls_total, bbox_abs, bbox_total
for epoch in range(num_epochs):
    # Accumulate metrics as TF tensors so the inner loop never forces
    # a host sync (the per-batch `int(logs['cls_correct'])` was a
    # significant bottleneck before).
    cls_correct_sum = tf.zeros((), dtype=tf.int64)
    cls_total = tf.zeros((), dtype=tf.int64)
    bbox_abs_total = tf.zeros((), dtype=tf.float32)
    bbox_total = tf.zeros((), dtype=tf.float32)
    for features, target in train_iter:
        timer.start()
        features = tf.cast(features, tf.float32)
        target = tf.cast(target, tf.float32)
        bbox_labels, bbox_masks, cls_labels = d2l.multibox_target(
            anchors_static, target)
        _, cc, ct, ba, bt = _grad_step(features, bbox_labels,
                                       bbox_masks, cls_labels)
        cls_correct_sum += cc
        cls_total += ct
        bbox_abs_total += ba
        bbox_total += bt
    cls_err = float(1 - cls_correct_sum / cls_total)
    bbox_mae = float(bbox_abs_total / bbox_total)
    animator.add(epoch + 1, (cls_err, bbox_mae))
print(f'class err {cls_err:.2e}, bbox mae {bbox_mae:.2e}')
print(f'{len(train_iter) * batch_size / timer.stop():.1f} examples/sec')
```

## 预测

在预测阶段，
目标是检测图像上所有感兴趣的目标。
下面
我们读取并缩放一幅测试图像，
将其转换为
卷积层所需的四维张量。

```{.python .input #ssd-prediction-1}
#@tab mxnet
img = image.imread('../img/banana.jpg')
feature = image.imresize(img, 256, 256).astype('float32')
X = mnp.expand_dims(feature.transpose(2, 0, 1), axis=0)
```

```{.python .input #ssd-prediction-1}
#@tab pytorch
X = torchvision.io.read_image('../img/banana.jpg').unsqueeze(0).float()
img = X.squeeze(0).permute(1, 2, 0).long()
```

```{.python .input #ssd-prediction-1}
#@tab jax
from PIL import Image as PILImage
img_pil = PILImage.open('../img/banana.jpg')
img = jnp.array(img_pil)
X = jnp.transpose(img, (2, 0, 1)).astype(jnp.float32)
X = jnp.expand_dims(X, axis=0)
```

```{.python .input #ssd-prediction-1}
#@tab tensorflow
from PIL import Image as PILImage
img_pil = PILImage.open('../img/banana.jpg')
img = np.array(img_pil)
# img is (H, W, C); add batch dim for NHWC input
X = tf.expand_dims(tf.cast(img, tf.float32), axis=0)
```

使用下面的 `multibox_detection` 函数，
可以根据锚框及其预测的偏移量
得到预测的边界框。
然后使用非极大值抑制（non-maximum suppression）
来移除相似的预测边界框。

```{.python .input #ssd-prediction-2}
#@tab mxnet
def predict(X):
    anchors, cls_preds, bbox_preds = net(X.to_device(device))
    cls_probs = npx.softmax(cls_preds).transpose(0, 2, 1)
    output = d2l.multibox_detection(cls_probs, bbox_preds, anchors)
    idx = [i for i, row in enumerate(output[0]) if row[0] != -1]
    return output[0, idx]

output = predict(X)
```

```{.python .input #ssd-prediction-2}
#@tab pytorch
def predict(X):
    net.eval()
    anchors, cls_preds, bbox_preds = net(X.to(device))
    cls_probs = F.softmax(cls_preds, dim=2).permute(0, 2, 1)
    output = d2l.multibox_detection(cls_probs, bbox_preds, anchors)
    idx = [i for i, row in enumerate(output[0]) if row[0] != -1]
    return output[0, idx]

output = predict(X)
```

```{.python .input #ssd-prediction-2}
#@tab jax
def predict(X):
    anchors, cls_preds, bbox_preds = eval_net(X)
    cls_probs = jax.nn.softmax(cls_preds, axis=2).transpose(0, 2, 1)
    output = d2l.multibox_detection(cls_probs, bbox_preds, anchors)
    idx = [i for i, row in enumerate(output[0]) if row[0] != -1]
    return output[0, idx]

output = predict(X)
```

```{.python .input #ssd-prediction-2}
#@tab tensorflow
def predict(X):
    anchors, cls_preds, bbox_preds = net(X, training=False)
    # cls_preds: (batch, num_anchors, num_classes+1) -> softmax -> transpose
    # to (batch, num_classes+1, num_anchors) for multibox_detection
    cls_probs = tf.transpose(tf.nn.softmax(cls_preds, axis=-1), (0, 2, 1))
    output = d2l.multibox_detection(cls_probs, bbox_preds, anchors)
    # Drop padding rows (class index -1).
    mask = output[0, :, 0] != -1
    idx = tf.where(mask)[:, 0]
    return tf.gather(output[0], idx)

output = predict(X)
```

最后，我们显示
所有置信度不低于 0.9 的
预测边界框作为输出。

```{.python .input #ssd-prediction-3}
#@tab mxnet
def display(img, output, threshold):
    d2l.set_figsize((5, 5))
    fig = d2l.plt.imshow(img.asnumpy())
    for row in output:
        score = float(row[1])
        if score < threshold:
            continue
        h, w = img.shape[:2]
        bbox = [row[2:6] * mnp.array((w, h, w, h), device=row.device)]
        d2l.show_bboxes(fig.axes, bbox, '%.2f' % score, 'w')

display(img, output, threshold=0.9)
```

```{.python .input #ssd-prediction-3}
#@tab pytorch
def display(img, output, threshold):
    d2l.set_figsize((5, 5))
    fig = d2l.plt.imshow(img)
    for row in output:
        score = float(row[1])
        if score < threshold:
            continue
        h, w = img.shape[:2]
        bbox = [row[2:6] * torch.tensor((w, h, w, h), device=row.device)]
        d2l.show_bboxes(fig.axes, bbox, '%.2f' % score, 'w')

display(img, output.cpu(), threshold=0.9)
```

```{.python .input #ssd-prediction-3}
#@tab jax
def display(img, output, threshold):
    d2l.set_figsize((5, 5))
    fig = d2l.plt.imshow(img)
    for row in output:
        score = float(row[1])
        if score < threshold:
            continue
        h, w = img.shape[:2]
        bbox = [row[2:6] * jnp.array((w, h, w, h))]
        d2l.show_bboxes(fig.axes, bbox, '%.2f' % score, 'w')

display(img, output, threshold=0.9)
```

```{.python .input #ssd-prediction-3}
#@tab tensorflow
def display(img, output, threshold):
    d2l.set_figsize((5, 5))
    fig = d2l.plt.imshow(img)
    for row in output:
        score = float(row[1])
        if score < threshold:
            continue
        h, w = img.shape[:2]
        bbox = [row[2:6] * np.array((w, h, w, h), dtype=np.float32)]
        d2l.show_bboxes(fig.axes, bbox, '%.2f' % score, 'w')

display(img, output, threshold=0.9)
```

## 小结

* 单发多框检测是一种多尺度目标检测模型。它通过基础网络和若干多尺度特征图块，生成数量不等、大小各异的锚框，并通过预测这些锚框（进而预测边界框）的类别和偏移量来检测大小各异的目标。
* 训练单发多框检测模型时，损失函数根据锚框类别和偏移量的预测值与标注值来计算。



## 练习

1. 你能否通过改进损失函数来改进单发多框检测？例如，将预测偏移量的 $\ell_1$ 范数损失替换为 smooth $\ell_1$ 范数损失。该损失函数在零点附近使用平方函数以保持平滑，平滑程度由超参数 $\sigma$ 控制：

$$
f(x) =
    \begin{cases}
    (\sigma x)^2/2,& \textrm{if }|x| < 1/\sigma^2\\
    |x|-0.5/\sigma^2,& \textrm{otherwise}
    \end{cases}
$$

当 $\sigma$ 很大时，该损失类似于 $\ell_1$ 范数损失。当它的值较小时，损失函数更加平滑。

```{.python .input #ssd-exercises-1}
#@tab mxnet
sigmas = [10, 1, 0.5]
lines = ['-', '--', '-.']
x = mnp.arange(-2, 2, 0.1)
d2l.set_figsize()

for l, s in zip(lines, sigmas):
    y = npx.smooth_l1(x, scalar=s)
    d2l.plt.plot(x.asnumpy(), y.asnumpy(), l, label='sigma=%.1f' % s)
d2l.plt.legend();
```

```{.python .input #ssd-exercises-1}
#@tab pytorch
def smooth_l1(data, scalar):
    out = []
    for i in data:
        if abs(i) < 1 / (scalar ** 2):
            out.append(((scalar * i) ** 2) / 2)
        else:
            out.append(abs(i) - 0.5 / (scalar ** 2))
    return torch.tensor(out)

sigmas = [10, 1, 0.5]
lines = ['-', '--', '-.']
x = torch.arange(-2, 2, 0.1)
d2l.set_figsize()

for l, s in zip(lines, sigmas):
    y = smooth_l1(x, scalar=s)
    d2l.plt.plot(x, y, l, label='sigma=%.1f' % s)
d2l.plt.legend();
```

```{.python .input #ssd-exercises-1}
#@tab jax
def smooth_l1(data, scalar):
    out = []
    for i in data:
        if abs(i) < 1 / (scalar ** 2):
            out.append(((scalar * i) ** 2) / 2)
        else:
            out.append(abs(i) - 0.5 / (scalar ** 2))
    return jnp.array(out)

sigmas = [10, 1, 0.5]
lines = ['-', '--', '-.']
x = jnp.arange(-2, 2, 0.1)
d2l.set_figsize()

for l, s in zip(lines, sigmas):
    y = smooth_l1(x, scalar=s)
    d2l.plt.plot(x, y, l, label='sigma=%.1f' % s)
d2l.plt.legend();
```

```{.python .input #ssd-exercises-1}
#@tab tensorflow
def smooth_l1(data, scalar):
    cond = tf.abs(data) < 1 / (scalar ** 2)
    quad = (scalar * data) ** 2 / 2
    lin = tf.abs(data) - 0.5 / (scalar ** 2)
    return tf.where(cond, quad, lin)

sigmas = [10, 1, 0.5]
lines = ['-', '--', '-.']
x = tf.range(-2.0, 2.0, 0.1)
d2l.set_figsize()

for l, s in zip(lines, sigmas):
    y = smooth_l1(x, scalar=s)
    d2l.plt.plot(x, y, l, label='sigma=%.1f' % s)
d2l.plt.legend();
```

此外，在实验中我们对类别预测使用了交叉熵损失：
记 $p_j$ 为真实类别 $j$ 的预测概率，则交叉熵损失为 $-\log p_j$。我们也可以使用焦点损失（focal loss）
:cite:`Lin.Goyal.Girshick.ea.2017`：给定超参数 $\gamma > 0$
和 $\alpha > 0$，该损失定义为：

$$ - \alpha (1-p_j)^{\gamma} \log p_j.$$

可以看到，增大 $\gamma$
可以有效降低分类良好的样本
（例如 $p_j > 0.5$）的相对损失，
从而使训练更加专注于那些被误分类的困难样本。

```{.python .input #ssd-exercises-2}
#@tab mxnet
def focal_loss(gamma, x):
    return -(1 - x) ** gamma * mnp.log(x)

x = mnp.arange(0.01, 1, 0.01)
for l, gamma in zip(lines, [0, 1, 5]):
    y = d2l.plt.plot(x.asnumpy(), focal_loss(gamma, x).asnumpy(), l,
                     label='gamma=%.1f' % gamma)
d2l.plt.legend();
```

```{.python .input #ssd-exercises-2}
#@tab pytorch
def focal_loss(gamma, x):
    return -(1 - x) ** gamma * torch.log(x)

x = torch.arange(0.01, 1, 0.01)
for l, gamma in zip(lines, [0, 1, 5]):
    y = d2l.plt.plot(x, focal_loss(gamma, x), l, label='gamma=%.1f' % gamma)
d2l.plt.legend();
```

```{.python .input #ssd-exercises-2}
#@tab jax
def focal_loss(gamma, x):
    return -(1 - x) ** gamma * jnp.log(x)

x = jnp.arange(0.01, 1, 0.01)
for l, gamma in zip(lines, [0, 1, 5]):
    y = d2l.plt.plot(x, focal_loss(gamma, x), l, label='gamma=%.1f' % gamma)
d2l.plt.legend();
```

```{.python .input #ssd-exercises-2}
#@tab tensorflow
def focal_loss(gamma, x):
    return -(1 - x) ** gamma * tf.math.log(x)

x = tf.range(0.01, 1.0, 0.01)
for l, gamma in zip(lines, [0, 1, 5]):
    y = d2l.plt.plot(x, focal_loss(gamma, x), l, label='gamma=%.1f' % gamma)
d2l.plt.legend();
```

2. 由于篇幅限制，本节省略了单发多框检测模型的一些实现细节。你能否在以下几个方面进一步改进模型：
    1. 当目标相对于图像小得多时，模型可以将输入图像放大。
    1. 通常存在大量的负类锚框。为了使类别分布更加均衡，可以对负类锚框进行下采样。
    1. 在损失函数中，为类别损失和偏移量损失分配不同的权重超参数。
    1. 使用其他方法来评价目标检测模型，例如单发多框检测论文 :cite:`Liu.Anguelov.Erhan.ea.2016` 中的方法。
1. 将 `d2l.multibox_target` 应用于 `net` 返回的锚框以及来自 `train_iter` 的一个小批量标签，并统计每张图像中正类（非背景）锚框的数量。在 5444 个锚框中，正类锚框占多少比例？计算一个把每个锚框都标为背景的平凡模型的类别误差，并将其与训练后打印的类别误差进行比较。这一比较对"类别误差作为检测质量度量"有何启示？
1. 正文指出，一个下采样块使每个输出单元拥有 $6 \times 6$ 的感受野。请将这一计算扩展到输入为 $256 \times 256$ 的 `TinySSD`，其中 `blk_0` 由三个下采样块组成。一个卷积核大小为 $k$、步幅为 $s$ 的层会使感受野增大 $k-1$ 倍的其输入的累积步幅 $j$，并将 $j$ 乘以 $s$。对于 `blk_0` 到 `blk_3` 的输出，计算以输入像素为单位的步幅 $j$，以及施加于其上的 $3 \times 3$ 预测层中单个单元的感受野。将每个感受野与该尺度下的锚框大小（`sizes` 中的条目乘以 $256$）进行比较。在哪些尺度上，感受野小于它必须分类的最大锚框？为什么 `blk_4` 无需进行这样的计算？
1. 训练循环省略了评价环节。`d2l.load_data_bananas` 还会返回一个针对 100 张验证图像的迭代器，每张图像各含一根香蕉。对每张验证图像，取 `predict` 输出中置信度最高的框，并用 `d2l.box_iou` 计算它与真实框的 IoU。报告平均 IoU 以及 IoU 不低于 0.5 的图像比例，并绘出 IoU 最低的三幅图像及其两个框。这些失败案例有什么共同点？



:begin_tab:`mxnet`
[讨论区](https://d2l.discourse.group/t/373)
:end_tab:

:begin_tab:`pytorch`
[讨论区](https://d2l.discourse.group/t/1604)
:end_tab:

:begin_tab:`jax`
[讨论区](https://d2l.discourse.group/t/1604)
:end_tab:

:begin_tab:`tensorflow`
[讨论区](https://d2l.discourse.group/t/1604)
:end_tab:

<!-- slides -->

::: {.slide title="单发检测（Single Shot Detection）"}
**单发多框检测器（Single Shot MultiBox Detector）**（Liu 等，2016）是
单阶段检测器的原型。一次前向传播即可为每个尺度上的每个锚框
产生类别分数和框偏移量；NMS 保留幸存者。

其架构是：一个 CNN 主干，然后是分辨率递减的特征图
*金字塔*。每一层都有自己的一对 1×1 风格的预测头——
一个用于类别分数，一个用于框偏移量。所有层级的预测
会被拼接起来。

![SSD = 基础网络 + 若干多尺度特征块；每个块有自己的锚框预测器。](../img/ssd.svg){width=68%}
:::

::: {.slide title="适配图像中的不同目标尺寸"}
目标以不同的像素尺寸出现。SSD 通过同时从多张特征图
预测来应对这一点：

- 浅层特征图：空间单元多、感受野小、
  锚框小；
- 深层特征图：空间单元少、感受野大、
  锚框大。

模型不会缩放每个候选区域。它在每个尺度上学习
分类头和偏移量头，然后把所有锚框汇集成
一个检测集合，再做 NMS。
:::

::: {.slide title="类别与框预测头"}
对于每像素 $a$ 个锚框、$q$ 个类别的特征图，
类别预测头是一个有 $a(q+1)$ 个输出通道的 3×3 卷积；
框预测头输出 $4a$ 个值：

@ssd-class-prediction-layer
@ssd-class-prediction-layer-2

. . .

@ssd-bounding-box-prediction-layer
:::

::: {.slide title="跨尺度拼接"}
两个层级给出的预测形状不同：

@ssd-concatenating-predictions-for-multiple-scales-1
:::

::: {.slide title="跨尺度拼接（续）"}
将每个层级的预测展平并拼接成一个张量：

@ssd-concatenating-predictions-for-multiple-scales-2

. . .

@ssd-concatenating-predictions-for-multiple-scales-3
:::

::: {.slide title="下采样块" except="jax"}
在尺度之间将特征图分辨率减半——
两个 3×3 卷积-BN-ReLU 层 + 2×2 最大池化：

@ssd-downsampling-block-1

. . .

@ssd-downsampling-block-2
:::

::: {.slide title="下采样块" only="jax"}
两个 3×3 卷积-BN-ReLU 层 + 2×2 最大池化将分辨率减半：

@-ssd-downsampling-block-1[1-13]
:::

::: {.slide title="下采样块（续）" only="jax"}
前向传播先依次通过各层，然后池化；形状检查
显示了减半后的分辨率：

@-ssd-downsampling-block-1[15-19]

. . .

@ssd-downsampling-block-2
:::

::: {.slide title="基础网络"}
一个小型 CNN，将输入图像降到第一个
可用的分辨率：

@ssd-base-network-block
:::

::: {.slide title="五块金字塔"}
金字塔的每一层都将其特征图暴露出来用于锚框预测：

@ssd-the-complete-model-1
:::

::: {.slide title="五块金字塔（续）"}
每个块的前向传播返回其特征图、锚框以及
两组预测：

@ssd-the-complete-model-2
:::

::: {.slide title="逐层尺度"}
越深的层级使用越大的锚框尺度（特征图小 →
感受野大 → 锚框大）：

- 五个特征层级使用逐步增大的锚框；
- 每个层级预测类别 logits 和框偏移量；
- 在计算损失或解码之前，各层级的预测先被拼接起来。

@!ssd-the-complete-model-3
:::

::: {.slide title="TinySSD 模型"}
完整模型是一个特征金字塔，外加每层级两个轻量级
预测头：

$$
\text{image} \rightarrow
\{(\text{anchors}_\ell, \text{class}_\ell, \text{box}_\ell)\}_{\ell=1}^{5}.
$$

在幻灯片上展示整个类定义会掩盖思想；重要的
是输出形状和锚框顺序这一约定。每个锚框都需要
一个类别向量和一个四分量的偏移量向量。
:::

::: {.slide title="TinySSD 输出形状"}
对于 $256 \times 256$ 的图像，五张特征图共产生
$(32^2 + 16^2 + 8^2 + 4^2 + 1) \times 4 = 5444$ 个锚框。
只有一个前景类时，预期：

- 锚框：`(batch, 5444, 4)`；
- 类别 logits：`(batch, 5444, 2)`，对应背景/香蕉；
- 偏移量：`(batch, 5444 * 4)`。

@!ssd-the-complete-model-5
:::

::: {.slide title="加载数据与初始化"}
@ssd-reading-the-dataset-and-initializing-the-model-1

. . .

@ssd-reading-the-dataset-and-initializing-the-model-2
:::

::: {.slide title="多任务损失"}
两个损失项：

- **分类** — 类别分数上的交叉熵。
- **定位** — 框偏移量上的 $L_1$，只对
  正类锚框计算（忽略其余）。

$$
\mathcal{L}
= \text{CE}(\hat{\mathbf{c}}, \mathbf{c})
+ \frac{1}{N_+}\sum_i m_i
  \lVert \hat{\mathbf{t}}_i - \mathbf{t}_i\rVert_1,
$$

其中 $m_i=1$ 仅对与目标匹配的锚框成立。
:::

::: {.slide title="多任务损失（续）"}
逐锚框交叉熵加上掩码的 $L_1$ 偏移量损失，
各自按样本取平均：

@ssd-defining-loss-and-evaluation-functions-1
:::

::: {.slide title="评价指标"}
需要监测的两个量：类别预测正确的数量
和掩码后的偏移量绝对误差：

@ssd-defining-loss-and-evaluation-functions-2
:::

::: {.slide title="训练" except="jax,tensorflow"}
标准的 SGD 循环，配两个评价指标：类别误差
和框平均绝对误差。

@-ssd-training-the-model
:::

::: {.slide title="训练：单步" only="jax"}
标准的 SGD 循环，配两个评价指标：类别误差
和框平均绝对误差。

@-ssd-training-the-model[1-21]
:::

::: {.slide title="训练：epoch 循环" only="jax"}
@-ssd-training-the-model[23-]
:::

::: {.slide title="训练：单步" only="tensorflow"}
标准的 SGD 循环，配两个评价指标：类别误差
和框平均绝对误差。

@-ssd-training-the-model[1-32]
:::

::: {.slide title="训练：epoch 循环" only="tensorflow"}
@-ssd-training-the-model[33-]
:::

::: {.slide title="训练（结果）"}
把两条曲线放在一起看：类别误差被大量的
背景锚框主导，而框误差只统计匹配上的正类锚框。

@!ssd-training-the-model
:::

::: {.slide title="推理"}
前向传播 → 锚框 + 类别分数 + 偏移量 → 逆变换
偏移量 → NMS → 保留高于置信度阈值的框：

@ssd-prediction-1

. . .

@ssd-prediction-2
:::

::: {.slide title="检测香蕉"}
将置信度 ≥ 0.9 的所有预测可视化。值得注意的
不是原始张量长度，而是 NMS 是否为每根香蕉
留下一个紧凑的高置信度框：

@-ssd-prediction-3
:::

::: {.slide title="检测香蕉（结果）"}
@!ssd-prediction-3
:::

::: {.slide title="练习：smooth L1 损失" except="mxnet"}
::: {.cols .vc}
::: {.col}
Smooth $L_1$ 在零点附近是二次的，之外是线性的；
$\sigma$ 决定二次区的宽度：

@-ssd-exercises-1
:::

::: {.col .fig .narrow}
@!ssd-exercises-1
:::
:::
:::

::: {.slide title="练习：smooth L1 损失" only="mxnet"}
Smooth $L_1$ 在零点附近是二次的，之外是线性的；
$\sigma$ 决定二次区的宽度：

@ssd-exercises-1
:::

::: {.slide title="练习：焦点损失"}
焦点损失 $-(1-p)^\gamma \log p$ 会降低已被
良好分类的样本的权重：

@ssd-exercises-2
:::

::: {.slide title="回顾"}
- SSD = 基础 CNN + 多尺度特征金字塔 +
  逐层级的类别与偏移量头。
- 一次前向传播 → 所有锚框的预测；最后做
  NMS。没有区域提议步骤。
- 损失 = 类别交叉熵 + 偏移量 $L_1$，只对
  正类锚框计算。
- SSD 和 RetinaNet 是基于锚框的密集单阶段
  检测器。YOLO 是相关的单阶段家族，而现代的
  无锚框（anchor-free）检测器去掉了显式锚框，
  但仍保留特征图上的密集分类/定位。
:::

现在我们可以如下定义完整的模型 `TinySSD`。
