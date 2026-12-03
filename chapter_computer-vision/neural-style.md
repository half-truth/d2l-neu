# 神经风格迁移
:label:`sec_neural_style`

如果你是一名摄影爱好者，
你可能对滤镜并不陌生。
滤镜通常只能改变照片的一个方面：
比如让风景照色彩更浓艳，或者让人像皮肤更白皙。
要想给一张照片套上理想的风格，
你很可能需要尝试许多不同的滤镜组合，
这个过程就像调节模型的超参数一样复杂。



在本节中，我们将利用卷积神经网络（CNN）的逐层表示，
自动地把一张图像的风格应用到另一张图像上，
即*风格迁移*（style transfer）:cite:`Gatys.Ecker.Bethge.2016`。
这项任务需要两张输入图像：
一张是*内容图像*（content image），
另一张是*风格图像*（style image）。
我们将使用神经网络
修改内容图像，
使其在风格上接近风格图像。
例如，
:numref:`fig_style_transfer` 中的内容图像是我们在西雅图郊外的雷尼尔山国家公园
拍摄的一张风景照，
而风格图像则是一幅以秋日橡树为主题的油画。
在输出的合成图像中，
保留了内容图像中物体的主体形状，
同时应用了风格图像的油画笔触，
使色彩更加鲜明。

![给定内容图像和风格图像，风格迁移输出一张合成图像。](../img/style-transfer.svg)
:label:`fig_style_transfer`

## 方法

:numref:`fig_style_transfer_model` 通过一个简化的例子展示了
基于 CNN 的风格迁移方法。
首先，我们初始化合成图像（synthesized image），
例如将其初始化为内容图像。
这张合成图像是风格迁移过程中唯一需要更新的变量，
也就是训练过程中需要更新的模型参数。
接着，我们选择一个预训练的 CNN
来提取图像特征，并在训练过程中冻结其
模型参数。
这个深度 CNN 使用多个层
来提取图像的
层次化特征。
我们可以选择其中某些层的输出作为内容特征或风格特征。
以 :numref:`fig_style_transfer_model` 为例。
这里的预训练神经网络有 3 个卷积层，
其中第二层输出内容特征，
第一层和第三层输出风格特征。

![基于 CNN 的风格迁移过程。实线表示前向传播的方向，虚线表示反向传播的方向。](../img/neural-style.svg)
:label:`fig_style_transfer_model`

接下来，我们通过前向传播（实线箭头方向）计算风格迁移的损失函数，并通过反向传播（虚线箭头方向）更新模型参数（用于输出的合成图像）。
风格迁移中常用的损失函数由三部分组成：
(i) *内容损失*（content loss）使合成图像与内容图像在内容特征上接近；
(ii) *风格损失*（style loss）使合成图像与风格图像在风格特征上接近；
(iii) *总变差损失*（total variation loss）有助于减少合成图像中的噪声。
最后，当模型训练结束时，我们输出风格迁移的模型参数，
生成最终的合成图像。



在接下来的内容中，
我们将通过一个具体的实验来讲解风格迁移的技术细节。


## 读取内容图像和风格图像

首先，我们读取内容图像和风格图像。
从打印出的坐标轴可以看出，
这两张图像的尺寸并不相同。

```{.python .input #neural-style-setup}
#@tab tensorflow
# Cap cuDNN's convolution workspace. At 300x450 the default algorithm picker
# reserves ~9 GiB for a single VGG-19 forward pass; a 2 GiB cap keeps the true
# footprint near 1.4 GiB with the same result. TensorFlow reads the variable
# when it starts cuDNN, so this cell runs before the imports.
import os
os.environ['TF_CUDNN_WORKSPACE_LIMIT_IN_MB'] = '2048'
```

```{.python .input #neural-style-reading-the-content-and-style-images-1}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #neural-style-reading-the-content-and-style-images-1}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #neural-style-reading-the-content-and-style-images-1}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #neural-style-reading-the-content-and-style-images-1}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #neural-style-reading-the-content-and-style-images-3}
#@tab tensorflow
import keras
from PIL import Image
```

```{.python .input #neural-style-reading-the-content-and-style-images-3}
#@tab mxnet
from mxnet import image
```

```{.python .input #neural-style-reading-the-content-and-style-images-3}
#@tab pytorch
import torchvision
```

```{.python .input #neural-style-reading-the-content-and-style-images-3}
#@tab jax
from PIL import Image
from d2l.nnx_resnet import ResNet50
```

```{.python .input #neural-style-reading-the-content-and-style-images-4}
#@tab mxnet
d2l.set_figsize()
content_img = image.imread('../img/rainier.jpg')
d2l.plt.imshow(content_img.asnumpy());
```

```{.python .input #neural-style-reading-the-content-and-style-images-4}
#@tab pytorch
d2l.set_figsize()
content_img = d2l.Image.open('../img/rainier.jpg')
d2l.plt.imshow(content_img);
```

```{.python .input #neural-style-reading-the-content-and-style-images-4}
#@tab jax, tensorflow
d2l.set_figsize()
content_img = Image.open('../img/rainier.jpg')
d2l.plt.imshow(content_img);
```

```{.python .input #neural-style-reading-the-content-and-style-images-2}
#@tab mxnet
style_img = image.imread('../img/autumn-oak.jpg')
d2l.plt.imshow(style_img.asnumpy());
```

```{.python .input #neural-style-reading-the-content-and-style-images-2}
#@tab pytorch
style_img = d2l.Image.open('../img/autumn-oak.jpg')
d2l.plt.imshow(style_img);
```

```{.python .input #neural-style-reading-the-content-and-style-images-2}
#@tab jax
style_img = Image.open('../img/autumn-oak.jpg')
d2l.plt.imshow(style_img);
```

```{.python .input #neural-style-reading-the-content-and-style-images-2}
#@tab tensorflow
style_img = Image.open('../img/autumn-oak.jpg')
d2l.plt.imshow(style_img);
```

## 预处理和后处理

下面我们定义两个用于图像预处理和后处理的函数。
`preprocess` 函数对输入图像的三个 RGB 通道分别做标准化，并将结果变换为 CNN 输入的格式。
`postprocess` 函数则将输出图像中的像素值还原回标准化之前的原始数值。
由于图像打印函数要求每个像素的浮点数值在 0 到 1 之间，
我们将任何小于 0 的值替换为 0，将任何大于 1 的值替换为 1。

```{.python .input #neural-style-preprocessing-and-postprocessing}
#@tab mxnet
rgb_mean = mnp.array([0.485, 0.456, 0.406])
rgb_std = mnp.array([0.229, 0.224, 0.225])

def preprocess(img, image_shape):
    img = image.imresize(img, *image_shape)
    img = (img.astype('float32') / 255 - rgb_mean) / rgb_std
    return mnp.expand_dims(img.transpose(2, 0, 1), axis=0)

def postprocess(img):
    img = img[0].to_device(rgb_std.device)
    return (img.transpose(1, 2, 0) * rgb_std + rgb_mean).clip(0, 1)
```

```{.python .input #neural-style-preprocessing-and-postprocessing}
#@tab pytorch
rgb_mean = torch.tensor([0.485, 0.456, 0.406])
rgb_std = torch.tensor([0.229, 0.224, 0.225])

def preprocess(img, image_shape):
    transforms = torchvision.transforms.Compose([
        torchvision.transforms.Resize(image_shape),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize(mean=rgb_mean, std=rgb_std)])
    return transforms(img).unsqueeze(0)

def postprocess(img):
    img = img[0].to(rgb_std.device)
    img = torch.clamp(img.permute(1, 2, 0) * rgb_std + rgb_mean, 0, 1)
    return torchvision.transforms.ToPILImage()(img.permute(2, 0, 1))
```

```{.python .input #neural-style-preprocessing-and-postprocessing}
#@tab jax
rgb_mean = jnp.array([0.485, 0.456, 0.406])
rgb_std = jnp.array([0.229, 0.224, 0.225])

def preprocess(img, image_shape):
    img = img.resize((image_shape[1], image_shape[0]))  # PIL resize is (w, h)
    img = np.array(img, dtype=np.float32) / 255.0  # (H, W, C)
    img = img.transpose(2, 0, 1)  # (C, H, W)
    img = (img - np.array(rgb_mean).reshape(3, 1, 1)) / np.array(
        rgb_std).reshape(3, 1, 1)
    return jnp.expand_dims(jnp.array(img), axis=0)

def postprocess(img):
    img = np.array(img[0])  # (C, H, W)
    img = np.clip(img.transpose(1, 2, 0) * np.array(rgb_std) +
                  np.array(rgb_mean), 0, 1)
    return img
```

```{.python .input #neural-style-preprocessing-and-postprocessing}
#@tab tensorflow
# We keep the synthesized image in NCHW layout internally (matching PT/JAX
# so the #@tab-all gram/tv_loss/compute_loss cells work unchanged).
# VGG-19 expects NHWC, so we transpose when calling the feature extractor.
rgb_mean = tf.constant([0.485, 0.456, 0.406], dtype=tf.float32)
rgb_std  = tf.constant([0.229, 0.224, 0.225], dtype=tf.float32)

def preprocess(img, image_shape):
    img = img.resize((image_shape[1], image_shape[0]))  # PIL: (w, h)
    img = np.array(img, dtype=np.float32) / 255.0       # (H, W, C)
    img = img.transpose(2, 0, 1)                        # (C, H, W)
    img = (img - rgb_mean.numpy().reshape(3, 1, 1)) / rgb_std.numpy().reshape(
        3, 1, 1)
    return tf.expand_dims(tf.constant(img, dtype=tf.float32), axis=0)

def postprocess(img):
    img = img[0].numpy()                                # (C, H, W)
    img = np.clip(img.transpose(1, 2, 0) * rgb_std.numpy() +
                  rgb_mean.numpy(), 0, 1)
    return img
```

## 抽取特征

我们使用在 ImageNet 数据集上预训练的 VGG-19 模型来抽取图像特征 :cite:`Gatys.Ecker.Bethge.2016`。

:begin_tab:`jax`
原始实验使用 VGG-19。这里我们使用一个预训练的 ResNet-50，
它为我们提供了原生的 NNX 模型，同时保留了核心思想：来自冻结的
ImageNet 网络的浅层特征和深层特征分别刻画风格和内容。
:end_tab:

```{.python .input #neural-style-extracting-features-1}
#@tab mxnet
pretrained_net = gluon.model_zoo.vision.vgg19(pretrained=True)
```

```{.python .input #neural-style-extracting-features-1}
#@tab pytorch
pretrained_net = torchvision.models.vgg19(
    weights=torchvision.models.VGG19_Weights.DEFAULT)
```

```{.python .input #neural-style-extracting-features-1}
#@tab jax
pretrained_net = ResNet50.from_pretrained()
```

```{.python .input #neural-style-extracting-features-1}
#@tab tensorflow
pretrained_net = keras.applications.VGG19(weights='imagenet', include_top=False)
```

为了抽取图像的内容特征和风格特征，我们可以选取 VGG 网络中某些层的输出。
总体而言，越靠近输入层，越容易抽取图像的细节信息；反之，越容易抽取图像的全局信息。为了避免合成图像过度
保留内容图像的细节，
我们选择一个较为靠近输出的 VGG 层作为*内容层*（content layer）来输出图像的内容特征。
我们还为抽取局部与全局风格特征选择了不同 VGG 层的输出。
这些层也被称为*风格层*（style layers）。
如 :numref:`sec_vgg` 中所述，
VGG 网络使用了 5 个卷积块。
在实验中，我们选择第四个卷积块的最后一个卷积层作为内容层，同时选择每个卷积块的第一个卷积层作为风格层。
通过打印 `pretrained_net` 实例可以获得这些层的索引。

:begin_tab:`jax`
对于 ResNet-50，我们改用池化的主干（stem）输出和四个残差阶段（stage）各自的输出作为风格层（索引 0 到 4），并使用第三个阶段的输出作为内容层（索引 3）。
:end_tab:

```{.python .input #neural-style-extracting-features-2}
style_layers, content_layers = [0, 5, 10, 19, 28], [25]
```

在使用 VGG 层抽取特征时，
我们只需要用到从输入层到最靠近输出层的内容层或风格层之间的所有层。
让我们构建一个新的网络实例 `net`，它只保留特征抽取所需的
所有 VGG 层。

:begin_tab:`jax`
对于 ResNet-50，`net` 就是整个预训练网络；下文的 `extract_features` 会运行它的主干和四个残差阶段。
:end_tab:

```{.python .input #neural-style-extracting-features-3}
#@tab mxnet
net = nn.Sequential()
for i in range(max(content_layers + style_layers) + 1):
    net.add(pretrained_net.features[i])
```

```{.python .input #neural-style-extracting-features-3}
#@tab pytorch
net = nn.Sequential(*[pretrained_net.features[i] for i in
                      range(max(content_layers + style_layers) + 1)])
```

```{.python .input #neural-style-extracting-features-3}
#@tab jax
# Layer 0 is the pooled stem; layers 1--4 are the four residual stages.
# Matching all five scales transfers both fine texture and broad structure.
style_layers, content_layers = [0, 1, 2, 3, 4], [3]
net = pretrained_net
```

```{.python .input #neural-style-extracting-features-3}
#@tab tensorflow
# The #@tab-all indices match torchvision's VGG-19 `features` numbering.
# Keras VGG-19 has a different layer order, so we remap.
_torch_to_tf = {0: 1, 5: 4, 10: 7, 19: 12, 25: 15, 28: 17}
style_layers  = [_torch_to_tf[i] for i in style_layers]
content_layers = [_torch_to_tf[i] for i in content_layers]
# Build a multi-output feature-extraction model (skips InputLayer at index 0)
_vgg_layers = pretrained_net.layers
net = keras.Model(
    inputs=pretrained_net.input,
    outputs=[_vgg_layers[i].output
             for i in sorted(set(content_layers + style_layers))])
```

给定输入 `X`，如果只是简单地调用
前向传播 `net(X)`，我们只能得到最后一层的输出。
由于我们还需要中间层的输出，
所以我们需要逐层计算，并保留
内容层和风格层的输出。

```{.python .input #neural-style-extracting-features-4}
#@tab mxnet, pytorch
def extract_features(X, content_layers, style_layers):
    contents = []
    styles = []
    for i in range(len(net)):
        X = net[i](X)
        if i in style_layers:
            styles.append(X)
        if i in content_layers:
            contents.append(X)
    return contents, styles
```

```{.python .input #neural-style-extracting-features-4}
#@tab jax
def extract_features(X, content_layers, style_layers, model=None):
    """Return selected ResNet features in NCHW layout."""
    model = net if model is None else model
    contents = []
    styles = []
    X = jnp.transpose(X, (0, 2, 3, 1))
    X = nnx.relu(model.stem_bn(model.stem_conv(X)))
    X = nnx.max_pool(X, (3, 3), (2, 2),
                     padding=((1, 1), (1, 1)))
    features = [X]
    for stage in model.stages:
        X = stage(X)
        features.append(X)
    for i, feature in enumerate(features):
        feature = jnp.transpose(feature, (0, 3, 1, 2))
        if i in style_layers:
            styles.append(feature)
        if i in content_layers:
            contents.append(feature)
    return contents, styles
```

```{.python .input #neural-style-extracting-features-4}
#@tab tensorflow
def _to_vgg_input(X_nchw):
    """Convert NCHW tensor (ImageNet-normalised) to VGG-19 NHWC input."""
    X_nhwc = tf.transpose(X_nchw, (0, 2, 3, 1))
    X_raw = (X_nhwc * tf.reshape(rgb_std, (1, 1, 1, 3))
             + tf.reshape(rgb_mean, (1, 1, 1, 3))) * 255.0
    return keras.applications.vgg19.preprocess_input(X_raw)

# _sorted_layers maps the sorted output index → original layer index
_sorted_layer_ids = sorted(set(content_layers + style_layers))

def extract_features(X, content_layers, style_layers):
    """Run VGG-19 and return (contents, styles) as NCHW tensors."""
    X_vgg = _to_vgg_input(X)
    all_outputs = net(X_vgg, training=False)  # list of NHWC tensors
    # all_outputs[i] corresponds to _sorted_layer_ids[i]
    layer_map = {lid: out for lid, out in zip(_sorted_layer_ids, all_outputs)}
    contents = [tf.transpose(layer_map[i], (0, 3, 1, 2)) for i in content_layers]
    styles   = [tf.transpose(layer_map[i], (0, 3, 1, 2)) for i in style_layers]
    return contents, styles
```

下面定义了两个函数：
`get_contents` 函数从内容图像中抽取内容特征，
`get_styles` 函数从风格图像中抽取风格特征。
由于在训练过程中不需要更新预训练网络的模型参数，
所以即使在训练开始之前，
我们就可以抽取内容特征和风格特征。
由于合成图像是风格迁移中
需要更新的一组模型参数，
所以在训练期间，我们只能通过调用 `extract_features` 函数来抽取合成图像的内容特征和风格特征。

```{.python .input #neural-style-extracting-features-5}
#@tab mxnet
def get_contents(image_shape, device):
    content_X = preprocess(content_img, image_shape).copyto(device)
    contents_Y, _ = extract_features(content_X, content_layers, style_layers)
    return content_X, contents_Y

def get_styles(image_shape, device):
    style_X = preprocess(style_img, image_shape).copyto(device)
    _, styles_Y = extract_features(style_X, content_layers, style_layers)
    return style_X, styles_Y
```

```{.python .input #neural-style-extracting-features-5}
#@tab pytorch
def get_contents(image_shape, device):
    content_X = preprocess(content_img, image_shape).to(device)
    contents_Y, _ = extract_features(content_X, content_layers, style_layers)
    return content_X, contents_Y

def get_styles(image_shape, device):
    style_X = preprocess(style_img, image_shape).to(device)
    _, styles_Y = extract_features(style_X, content_layers, style_layers)
    return style_X, styles_Y
```

```{.python .input #neural-style-extracting-features-5}
#@tab jax
def get_contents(image_shape):
    content_X = preprocess(content_img, image_shape)
    contents_Y, _ = extract_features(content_X, content_layers, style_layers)
    return content_X, contents_Y

def get_styles(image_shape):
    style_X = preprocess(style_img, image_shape)
    _, styles_Y = extract_features(style_X, content_layers, style_layers)
    return style_X, styles_Y
```

```{.python .input #neural-style-extracting-features-5}
#@tab tensorflow
def get_contents(image_shape):
    content_X = preprocess(content_img, image_shape)
    contents_Y, _ = extract_features(content_X, content_layers, style_layers)
    return content_X, contents_Y

def get_styles(image_shape):
    style_X = preprocess(style_img, image_shape)
    _, styles_Y = extract_features(style_X, content_layers, style_layers)
    return style_X, styles_Y
```

## 定义损失函数

现在我们来描述风格迁移的损失函数。该损失函数由
内容损失、风格损失和总变差损失组成。

### 内容损失

与线性回归中的损失函数类似，
内容损失通过平方损失函数
来度量合成图像与内容图像
在内容特征上的差异。
平方损失函数的两个输入
都是 `extract_features` 函数计算得到的内容层的输出。

```{.python .input #neural-style-content-loss}
#@tab mxnet
def content_loss(Y_hat, Y):
    return mnp.square(Y_hat - Y).mean()
```

```{.python .input #neural-style-content-loss}
#@tab pytorch
def content_loss(Y_hat, Y):
    # We detach the target content from the tree used to dynamically compute
    # the gradient: this is a stated value, not a variable. Otherwise the loss
    # will throw an error.
    return torch.square(Y_hat - Y.detach()).mean()
```

```{.python .input #neural-style-content-loss}
#@tab jax
def content_loss(Y_hat, Y):
    return jnp.square(Y_hat - jax.lax.stop_gradient(Y)).mean()
```

```{.python .input #neural-style-content-loss}
#@tab tensorflow
def content_loss(Y_hat, Y):
    return tf.reduce_mean(tf.square(Y_hat - tf.stop_gradient(Y)))
```

### 风格损失

风格损失与内容损失类似，
同样使用平方损失函数来度量合成图像与风格图像在风格上的差异。
为了表达任意风格层的风格输出，
我们首先使用 `extract_features` 函数
计算风格层的输出。
假设该输出有
1 个样本、$c$ 个通道、
高度 $h$、宽度 $w$，
我们可以将这个输出变换为
具有 $c$ 行、$hw$ 列的矩阵 $\mathbf{X}$。
这个矩阵可以被看作
$c$ 个向量 $\mathbf{x}_1, \ldots, \mathbf{x}_c$ 的拼接，
每个向量的长度为 $hw$。
这里，向量 $\mathbf{x}_i$ 表示第 $i$ 个通道的风格特征。

在这些向量的*格拉姆矩阵*（Gram matrix）$\mathbf{X}\mathbf{X}^\top \in \mathbb{R}^{c \times c}$ 中，第 $i$ 行第 $j$ 列的元素 $x_{ij}$ 是向量 $\mathbf{x}_i$ 与 $\mathbf{x}_j$ 的内积。
它表示通道 $i$ 与通道 $j$ 的风格特征之间的相关性。
我们使用这个格拉姆矩阵来表示任意风格层的风格输出。
需要注意的是，当 $hw$ 的值较大时，
格拉姆矩阵中的元素往往也会较大。
还要注意的是，格拉姆矩阵的高和宽都是通道数 $c$。
为了让风格损失不受这些数值的影响，
下面的 `gram` 函数将格拉姆矩阵除以它的元素数量，即 $chw$。

```{.python .input #neural-style-style-loss-1}
def gram(X):
    num_channels, n = X.shape[1], d2l.size(X) // X.shape[1]
    X = d2l.reshape(X, (num_channels, n))
    return d2l.matmul(X, d2l.transpose(X)) / (num_channels * n)
```

显然，
风格损失的平方损失函数的两个格拉姆矩阵输入，分别基于
合成图像和风格图像的
风格层输出。
这里假设基于风格图像的格拉姆矩阵 `gram_Y` 已经预先计算好了。

```{.python .input #neural-style-style-loss-2}
#@tab mxnet
def style_loss(Y_hat, gram_Y):
    return mnp.square(gram(Y_hat) - gram_Y).mean()
```

```{.python .input #neural-style-style-loss-2}
#@tab pytorch
def style_loss(Y_hat, gram_Y):
    return torch.square(gram(Y_hat) - gram_Y.detach()).mean()
```

```{.python .input #neural-style-style-loss-2}
#@tab jax
def style_loss(Y_hat, gram_Y):
    return jnp.square(gram(Y_hat) - jax.lax.stop_gradient(gram_Y)).mean()
```

```{.python .input #neural-style-style-loss-2}
#@tab tensorflow
def style_loss(Y_hat, gram_Y):
    return tf.reduce_mean(tf.square(gram(Y_hat) - tf.stop_gradient(gram_Y)))
```

### 总变差损失

有时，学到的合成图像
会带有大量高频噪声，
即特别亮或特别暗的像素。
一种常用的降噪方法是
*总变差去噪*（total variation denoising）。
记 $x_{i, j}$ 为坐标 $(i, j)$ 处的像素值。
降低总变差损失

$$\sum_{i, j} \left|x_{i, j} - x_{i+1, j}\right| + \left|x_{i, j} - x_{i, j+1}\right|$$

会使合成图像上相邻像素的取值更加接近。

```{.python .input #neural-style-total-variation-loss}
def tv_loss(Y_hat):
    return 0.5 * (d2l.reduce_mean(
        d2l.abs(Y_hat[:, :, 1:, :] - Y_hat[:, :, :-1, :])) +
                  d2l.reduce_mean(
        d2l.abs(Y_hat[:, :, :, 1:] - Y_hat[:, :, :, :-1])))
```

### 损失函数

风格迁移的损失函数是内容损失、风格损失和总变差损失的加权和。
通过调节这些权重超参数，
我们可以在合成图像的
内容保留、
风格迁移
和降噪之间取得平衡。

```{.python .input #neural-style-loss-function}
content_weight, style_weight, tv_weight = 1, 1e4, 10

def compute_loss(X, contents_Y_hat, styles_Y_hat, contents_Y, styles_Y_gram):
    # Calculate the content, style, and total variance losses respectively
    contents_l = [content_loss(Y_hat, Y) * content_weight for Y_hat, Y in zip(
        contents_Y_hat, contents_Y)]
    styles_l = [style_loss(Y_hat, Y) * style_weight for Y_hat, Y in zip(
        styles_Y_hat, styles_Y_gram)]
    tv_l = tv_loss(X) * tv_weight
    # Add up all the losses
    l = sum(styles_l + contents_l + [tv_l])
    return contents_l, styles_l, tv_l, l
```

## 初始化合成图像

在风格迁移中，
合成图像是训练中唯一需要更新的变量。
因此，我们可以将合成图像视为模型参数。

:begin_tab:`mxnet`
我们定义一个简单的模型 `SynthesizedImage`，其前向传播只返回模型参数。
:end_tab:

:begin_tab:`pytorch`
我们定义一个简单的模型 `SynthesizedImage`，其前向传播只返回模型参数。
:end_tab:

:begin_tab:`jax`
不需要模型类：我们直接对合成图像数组进行优化。
:end_tab:

:begin_tab:`tensorflow`
不需要模型类：我们直接将合成图像作为 `tf.Variable` 进行优化。
:end_tab:

```{.python .input #neural-style-initializing-the-synthesized-image-1}
#@tab mxnet
class SynthesizedImage(nn.Block):
    def __init__(self, img_shape):
        super(SynthesizedImage, self).__init__()
        self.weight = gluon.Parameter('weight', shape=img_shape)

    def forward(self):
        return self.weight.data()
```

```{.python .input #neural-style-initializing-the-synthesized-image-1}
#@tab pytorch
class SynthesizedImage(nn.Module):
    def __init__(self, img_shape, **kwargs):
        super(SynthesizedImage, self).__init__(**kwargs)
        self.weight = nn.Parameter(torch.rand(*img_shape))

    def forward(self):
        return self.weight
```

```{.python .input #neural-style-initializing-the-synthesized-image-1}
#@tab jax
# In JAX, we optimize the synthesized image array directly (no Module needed)
```

```{.python .input #neural-style-initializing-the-synthesized-image-1}
#@tab tensorflow
# In TF, we optimize the synthesized image as a tf.Variable directly
```

接下来，我们定义 `get_inits` 函数。
该函数创建合成图像并将其初始化为图像 `X`。
风格图像在各风格层上的格拉姆矩阵 `styles_Y_gram` 在训练开始前预先计算。

```{.python .input #neural-style-initializing-the-synthesized-image-2}
#@tab mxnet
def get_inits(X, device, lr, styles_Y):
    gen_img = SynthesizedImage(X.shape)
    gen_img.initialize(init.Constant(X), device=device, force_reinit=True)
    trainer = gluon.Trainer(gen_img.collect_params(), 'adam',
                            {'learning_rate': lr})
    styles_Y_gram = [gram(Y) for Y in styles_Y]
    return gen_img(), styles_Y_gram, trainer
```

```{.python .input #neural-style-initializing-the-synthesized-image-2}
#@tab pytorch
def get_inits(X, device, lr, styles_Y):
    gen_img = SynthesizedImage(X.shape).to(device)
    gen_img.weight.data.copy_(X.data)
    trainer = torch.optim.Adam(gen_img.parameters(), lr=lr)
    styles_Y_gram = [gram(Y) for Y in styles_Y]
    return gen_img(), styles_Y_gram, trainer
```

```{.python .input #neural-style-initializing-the-synthesized-image-2}
#@tab jax
def get_inits(X, lr, styles_Y):
    # Initialize synthesized image to the content image
    gen_img = jnp.array(X, dtype=jnp.float32)
    styles_Y_gram = [gram(Y) for Y in styles_Y]
    return gen_img, styles_Y_gram
```

```{.python .input #neural-style-initializing-the-synthesized-image-2}
#@tab tensorflow
def get_inits(X, lr, styles_Y):
    # Initialize synthesized image to the content image (NCHW tf.Variable)
    gen_img = tf.Variable(tf.cast(X, tf.float32))
    lr_schedule = keras.optimizers.schedules.ExponentialDecay(
        initial_learning_rate=lr, decay_steps=50, decay_rate=0.8)
    trainer = keras.optimizers.Adam(learning_rate=lr_schedule)
    styles_Y_gram = [gram(Y) for Y in styles_Y]
    return gen_img, styles_Y_gram, trainer
```

## 训练


训练风格迁移模型时，
我们会不断地抽取
合成图像的内容特征和风格特征，并计算损失函数。
下面定义训练循环。

```{.python .input #neural-style-training-1}
#@tab mxnet
def train(X, contents_Y, styles_Y, device, lr, num_epochs, lr_decay_epoch):
    X, styles_Y_gram, trainer = get_inits(X, device, lr, styles_Y)
    animator = d2l.Animator(xlabel='epoch', ylabel='loss',
                            xlim=[10, num_epochs], ylim=[0, 20],
                            legend=['content', 'style', 'TV'],
                            ncols=2, figsize=(7, 2.5))
    for epoch in range(num_epochs):
        with autograd.record():
            contents_Y_hat, styles_Y_hat = extract_features(
                X, content_layers, style_layers)
            contents_l, styles_l, tv_l, l = compute_loss(
                X, contents_Y_hat, styles_Y_hat, contents_Y, styles_Y_gram)
        l.backward()
        trainer.step(1)
        if (epoch + 1) % lr_decay_epoch == 0:
            trainer.set_learning_rate(trainer.learning_rate * 0.8)
        if (epoch + 1) % 10 == 0:
            animator.axes[1].imshow(postprocess(X).asnumpy())
            animator.add(epoch + 1, [float(sum(contents_l)),
                                     float(sum(styles_l)), float(tv_l)])
    return X
```

```{.python .input #neural-style-training-1}
#@tab pytorch
def train(X, contents_Y, styles_Y, device, lr, num_epochs, lr_decay_epoch):
    X, styles_Y_gram, trainer = get_inits(X, device, lr, styles_Y)
    scheduler = torch.optim.lr_scheduler.StepLR(trainer, lr_decay_epoch, 0.8)
    animator = d2l.Animator(xlabel='epoch', ylabel='loss',
                            xlim=[10, num_epochs],
                            legend=['content', 'style', 'TV'],
                            ncols=2, figsize=(7, 2.5))
    for epoch in range(num_epochs):
        trainer.zero_grad()
        contents_Y_hat, styles_Y_hat = extract_features(
            X, content_layers, style_layers)
        contents_l, styles_l, tv_l, l = compute_loss(
            X, contents_Y_hat, styles_Y_hat, contents_Y, styles_Y_gram)
        l.backward()
        trainer.step()
        scheduler.step()
        if (epoch + 1) % 10 == 0:
            animator.axes[1].imshow(postprocess(X))
            animator.add(epoch + 1, [float(sum(contents_l)),
                                     float(sum(styles_l)), float(tv_l)])
    return X
```

```{.python .input #neural-style-training-1}
#@tab jax
def train(X, contents_Y, styles_Y, lr, num_epochs, lr_decay_epoch):
    X, styles_Y_gram = get_inits(X, lr, styles_Y)
    schedule = optax.exponential_decay(
        lr, transition_steps=lr_decay_epoch, decay_rate=0.8,
        staircase=True)
    optimizer = optax.adam(schedule)
    opt_state = optimizer.init(X)
    animator = d2l.Animator(xlabel='epoch', ylabel='loss',
                            xlim=[10, num_epochs],
                            legend=['content', 'style', 'TV'],
                            ncols=2, figsize=(7, 2.5))

    @nnx.jit
    def train_step(model, X, opt_state):
        def loss_fn(X):
            contents_Y_hat, styles_Y_hat = extract_features(
                X, content_layers, style_layers, model)
            contents_l, styles_l, tv_l, total = compute_loss(
                X, contents_Y_hat, styles_Y_hat, contents_Y,
                styles_Y_gram)
            return total, (jnp.stack(contents_l), jnp.stack(styles_l), tv_l)
        (_, losses), grads = jax.value_and_grad(
            loss_fn, has_aux=True)(X)
        updates, opt_state = optimizer.update(grads, opt_state, X)
        return optax.apply_updates(X, updates), opt_state, losses

    history = []
    for epoch in range(num_epochs):
        X, opt_state, (contents_l, styles_l, tv_l) = train_step(
            net, X, opt_state)
        if (epoch + 1) % 10 == 0:
            animator.axes[1].imshow(postprocess(X))
            animator.add(epoch + 1,
                         [float(jnp.sum(contents_l)),
                          float(jnp.sum(styles_l)),
                          float(tv_l)])
        if (epoch + 1) % 50 == 0:
            history.append((epoch + 1, float(jnp.sum(contents_l)),
                            float(jnp.sum(styles_l)), float(tv_l)))
    for epoch, content_l, style_l, variation_l in history:
        print(f'epoch {epoch}, content {content_l:.3f}, '
              f'style {style_l:.3f}, TV {variation_l:.3f}, '
              f'total {content_l + style_l + variation_l:.3f}')
    return X
```

```{.python .input #neural-style-training-1}
#@tab tensorflow
def train(X, contents_Y, styles_Y, lr, num_epochs, lr_decay_epoch):
    X, styles_Y_gram, trainer = get_inits(X, lr, styles_Y)
    animator = d2l.Animator(xlabel='epoch', ylabel='loss',
                            xlim=[10, num_epochs],
                            legend=['content', 'style', 'TV'],
                            ncols=2, figsize=(7, 2.5))
    for epoch in range(num_epochs):
        with tf.GradientTape() as tape:
            contents_Y_hat, styles_Y_hat = extract_features(
                X, content_layers, style_layers)
            contents_l, styles_l, tv_l, l = compute_loss(
                X, contents_Y_hat, styles_Y_hat, contents_Y, styles_Y_gram)
        grads = tape.gradient(l, [X])
        trainer.apply_gradients(zip(grads, [X]))
        if (epoch + 1) % 10 == 0:
            animator.axes[1].imshow(postprocess(X))
            animator.add(epoch + 1, [float(sum(contents_l)),
                                     float(sum(styles_l)), float(tv_l)])
    return X
```

现在我们开始训练模型。
我们将内容图像和风格图像的高度和宽度分别调整为 300 和 450 像素。
我们使用内容图像来初始化合成图像。

```{.python .input #neural-style-training-2}
#@tab mxnet
device, image_shape = d2l.try_gpu(), (450, 300)
net.reset_device(device)
content_X, contents_Y = get_contents(image_shape, device)
_, styles_Y = get_styles(image_shape, device)
output = train(content_X, contents_Y, styles_Y, device, 0.9, 500, 50)
```

```{.python .input #neural-style-training-2}
#@tab pytorch
device, image_shape = d2l.try_gpu(), (300, 450)  # PIL Image (h, w)
net = net.to(device)
content_X, contents_Y = get_contents(image_shape, device)
_, styles_Y = get_styles(image_shape, device)
output = train(content_X, contents_Y, styles_Y, device, 0.3, 500, 50)
```

```{.python .input #neural-style-training-2}
#@tab jax
image_shape = (300, 450)  # PIL Image (h, w)
content_X, contents_Y = get_contents(image_shape)
_, styles_Y = get_styles(image_shape)
output = train(content_X, contents_Y, styles_Y, 0.3, 500, 50)
```

```{.python .input #neural-style-training-2}
#@tab tensorflow
image_shape = (300, 450)  # (h, w)
content_X, contents_Y = get_contents(image_shape)
_, styles_Y = get_styles(image_shape)
output = train(content_X, contents_Y, styles_Y, 0.3, 500, 50)
```

可以看到，合成图像
保留了内容图像的景物和物体，
同时迁移了风格图像的色彩。
例如，
合成图像具有与风格图像类似的色块。
其中一些色块甚至带有笔触的细微纹理。



## 小结

* 风格迁移常用的损失函数由三部分组成：(i) 内容损失使合成图像与内容图像在内容特征上接近；(ii) 风格损失使合成图像与风格图像在风格特征上接近；(iii) 总变差损失有助于减少合成图像中的噪声。
* 我们可以使用预训练的 CNN 抽取图像特征，并通过最小化损失函数在训练中不断将合成图像作为模型参数进行更新。
* 我们使用格拉姆矩阵来表示风格层输出的风格。


## 练习

1. 选择不同的内容层和风格层，输出会发生什么变化？
1. 调整损失函数中的权重超参数。输出是保留了更多内容，还是噪声更少？
1. 使用不同的内容图像和风格图像。你能生成更有趣的合成图像吗？
1. 手工计算三张单通道 $h\times w$ 图像的 `tv_loss`：一张常值图像、一张取值为 $\pm 1$ 的棋盘格图像，以及一张在相邻两列之间从 0 跳变到 1 的图像。然后取一张在 $m$ 列上从 0 线性增长到 1 的图像。证明对于阶跃图像和任意 $m$ 的斜坡图像，`tv_loss` 取相同值，而基于相邻像素平方差的惩罚对斜坡图像按 $1/m$ 递减。基于这些结果，说明两种惩罚中哪一种能在保留锐利边缘的同时去除孤立的噪声像素，并解释原因。
1. 风格损失比较的是格拉姆矩阵。
    1. 证明当特征图 `Y` 的 $hw$ 个空间位置被置换时，`gram(Y)` 不变，并针对某一个风格层的风格特征 `styles_Y` 数值验证这一点。
    1. 将 `content_weight` 设为 0，用随机噪声（而非内容图像）初始化合成图像并训练。描述输出。利用第一小问的结论，解释输出复现了风格图像的哪些性质、没有复现哪些性质。
1. 我们能对文本应用风格迁移吗？提示：可以参考 :citet:`10.1145/3544903.3544906` 的综述论文。

:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/378)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/1476)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/1476)
:end_tab:

:begin_tab:`tensorflow`
[Discussions](https://d2l.discourse.group/t/1476)
:end_tab:

<!-- slides -->

::: {.slide title="Neural Style Transfer"}
**神经风格迁移**（Gatys、Ecker、Bethge，2015）：
将一张图像的*内容*与另一张图像的*风格*相结合。
无需训练模型——只需对像素值进行迭代优化，
最小化一个定义在冻结的
预训练 CNN 之上的损失。

![内容图像 + 风格图像 → 合成图像。](../img/style-transfer.svg){width=82%}
:::

::: {.slide title="The key insight"}
在一个预训练的 ImageNet CNN 中：

- **更深层的激活**刻画*内容*。
- **激活的格拉姆矩阵**刻画*风格*
  （纹理、笔触、配色）。

定义一个同时匹配两者的损失；对合成图像的
像素进行优化。

![流水线：前向传播抽取内容 + 风格特征；反向传播到像素。](../img/neural-style.svg){width=82%}
:::

::: {.slide title="Loading content and style"}
内容图像，结果保留它的布局：

@neural-style-reading-the-content-and-style-images-1
@neural-style-reading-the-content-and-style-images-4
:::

::: {.slide title="Loading content and style (cont.)"}
风格图像，我们迁移它的色彩与纹理：

@neural-style-reading-the-content-and-style-images-2
:::

::: {.slide title="Preprocessing"}
输入做 ImageNet 均值/标准差标准化，输出再做逆变换：

@neural-style-preprocessing-and-postprocessing
:::

::: {.slide title="Pretrained VGG-19 feature extractor"}
风格是一种多尺度现象——需要在多个 VGG-19 层上
进行匹配（Conv1_1、2_1、3_1、4_1、5_1）。
内容则在一个较深的层（Conv4_2）上匹配：

@neural-style-extracting-features-1

. . .

@neural-style-extracting-features-2

. . .

@neural-style-extracting-features-3
:::

::: {.slide title="Feature extractor (cont.)" except="jax,tensorflow"}
@neural-style-extracting-features-4

. . .

@neural-style-extracting-features-5
:::

::: {.slide title="Feature extractor (cont.)" only="jax,tensorflow"}
@neural-style-extracting-features-4
:::

::: {.slide title="Content and style targets" only="jax,tensorflow"}
在优化开始之前，一次性抽取内容图像的内容特征
和风格图像的风格特征：

@neural-style-extracting-features-5
:::

::: {.slide title="Content loss"}
内容层上，内容特征与合成特征之间的平方误差：

@neural-style-content-loss
:::

::: {.slide title="Style loss"}
每个风格层上，特征的*格拉姆矩阵*之间的平方误差。
格拉姆矩阵 $G = F F^\top$ 刻画通道间的两两相关性，
同时丢弃空间位置信息：

@neural-style-style-loss-1

. . .

@neural-style-style-loss-2
:::

::: {.slide title="Total variation loss"}
惩罚高频噪声；使合成图像保持平滑：

@neural-style-total-variation-loss
:::

::: {.slide title="Combined loss"}
$$\mathcal{L} = \alpha\, \mathcal{L}_\text{content} + \beta\, \mathcal{L}_\text{style} + \gamma\, \mathcal{L}_\text{tv}.$$

相对权重决定了视觉效果——$\beta$ 越高越趋向
绘画感，$\beta$ 越低越保持照片般的真实感。

@neural-style-loss-function
:::

::: {.slide title="Initializing the synthesized image"}
从内容图像出发（或从噪声出发——收敛更慢
但同样可行）。合成图像本身就是
优化变量；网络参数是冻结的：

@neural-style-initializing-the-synthesized-image-1

. . .

@neural-style-initializing-the-synthesized-image-2
:::

::: {.slide title="Optimization loop" except="jax"}
Adam 更新的是图像像素；VGG 的权重保持冻结：

@neural-style-training-1
:::

::: {.slide title="Optimization Loop: The Step" only="jax"}
Adam 更新的是图像像素；VGG 的权重保持冻结：

@-neural-style-training-1[1-25]
:::

::: {.slide title="Optimization Loop: Iterating" only="jax"}
@neural-style-training-1[27-]
:::

::: {.slide title="Optimization result" except="jax"}
经过几百次迭代后，内容的布局应当
仍然可以辨认，而色彩和局部纹理则逐渐
向风格图像靠拢。三条损失曲线的
权重不同，因此请比较它们的趋势
而不是绝对数值：

@neural-style-training-2
:::

::: {.slide title="Optimization result" only="jax"}
经过几百次迭代后，内容的布局应当
仍然可以辨认，而色彩和局部纹理则逐渐
向风格图像靠拢。三条损失曲线的
权重不同，因此请比较它们的趋势
而不是绝对数值：

@neural-style-training-2[out=2]
:::

::: {.slide title="Recap"}
- 风格迁移 = 优化像素，以最小化内容损失 +
  格拉姆矩阵风格损失 + TV 平滑损失。
- CNN 是*冻结*的；我们反向传播到图像，
  而不是权重。
- 多层风格匹配正是“内容之上覆着纹理”这一
  标志性效果的来源。
- 现代变体：前馈风格网络（每张图像一次前向）、
  AdaIN、基于扩散模型的神经风格迁移——
  同样的思想，更快的推理。
:::
