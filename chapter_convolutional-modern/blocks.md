```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# Blocks, Bottlenecks, and Branches: VGG, NiN, GoogLeNet
:label:`sec_blocks`

AlexNet（:numref:`sec_alexnet`）是逐层手工打造的：这里一个 $11 \times 11` 卷积核，那里 384 个通道，在第 1、2、5 个卷积之后各接一次最大池化。对一个八层模型而言，手工调优每一层尚可管理，但扩展到二十层或更多层就需要系统性的设计规则。同样醒目的是，AlexNet 把 4700 万参数中的 92% 集中在全连接分类头部——它们只贡献 5% 的算术，还要依赖重度 dropout 才能避免记住训练集。2013 到 2014 年间，三个里程碑式的架构相继 tackling 了这些瓶颈。尽管如今从业者很少部署这些确切的模型，它们引入的结构思想几乎出现在每一个现代卷积网络中。

首先，*VGG* :cite:`Simonyan.Zisserman.2014` 把设计从单个层转移到可重复的*块*——小 $3 \times 3` 卷积后接池化——把整个架构变成一份紧凑的块规格清单。其次，*Network in Network*（NiN）:cite:`Lin.Chen.Yan.2013` 干脆废除了臃肿的全连接头部：通过 `$1 \times 1$ 卷积在每个像素上混合通道，并用全局平均池化把最终的特征图直接归约为类别得分。第三，*GoogLeNet* :cite:`Szegedy.Liu.Jia.ea.2015` 不押注单一的卷积核大小，而是在每个块内并行运行多种滤波器尺寸，并通过 $1 \times 1$ 通道缩减瓶颈让较大的卷积变得可负担。下面我们构建这三种架构，像对 AlexNet 那样清点它们的参数与乘加，并在同一余弦调度下在 Fashion-MNIST 上训练它们，以便并排比较。

```{.python .input #blocks-imports}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #blocks-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #blocks-imports}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #blocks-imports}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## VGG: Blocks as the Unit of Design
:label:`sec_vgg`

### Stacks of $3 \times 3$ Convolutions
:label:`subsec_vgg-blocks`

如果每个卷积层之后都跟一个步幅为 2 的池化，宽度为 $d$ 的输入在坍缩到 $1 \times 1$ 之前最多支持 $\lfloor\log_2 d\rfloor$ 层（$224 \to 112 \to 56 \to 28 \to 14 \to 7 \to 3 \to 1$）。要更深，就需要在每个空间分辨率上、在下采样之前堆叠若干个步幅为 1 且保持形状的卷积。

VGG :cite:`Simonyan.Zisserman.2014` 统一采用 $3 \times 3` 卷积核——能同时捕捉左右与上下邻居的最小对称滤波器。两个堆叠的 `$3 \times 3` 层覆盖与一个 `$5 \times 5$ 层相同的 $5 \times 5$ 感受野，但只用 $2 \cdot 9c^2 = 18c^2$ 个权重而非 $25c^2$；三个堆叠的 $3 \times 3$ 层以 $27c^2$ 个权重覆盖 $7 \times 7$ 的窗口而非 $49c^2$，并且插入三次而非一次 ReLU 非线性。一个 *VGG 块*堆叠 `num_convs` 个带 ReLU 的带填充 $3 \times 3$ 卷积，后接 $2 \times 2$ 步幅 2 的最大池化：

```{.python .input #vgg-vgg-blocks  n=2}
%%tab mxnet
def vgg_block(num_convs, num_channels):
    blk = nn.HybridSequential()
    for _ in range(num_convs):
        blk.add(nn.Conv2D(num_channels, kernel_size=3, padding=1,
                          activation='relu'))
    blk.add(nn.MaxPool2D(pool_size=2, strides=2))
    return blk
```

```{.python .input #vgg-vgg-blocks  n=3}
%%tab pytorch
def vgg_block(num_convs, out_channels):
    layers = []
    for _ in range(num_convs):
        layers.append(nn.LazyConv2d(out_channels, kernel_size=3, padding=1))
        layers.append(nn.ReLU())
    layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
    return nn.Sequential(*layers)
```

```{.python .input #vgg-vgg-blocks  n=4}
%%tab tensorflow
def he():  # A new He-normal initializer for each layer
    return dict(kernel_initializer=tf.keras.initializers.VarianceScaling(
        2.0, 'fan_in', 'untruncated_normal'))

def vgg_block(num_convs, num_channels):
    blk = tf.keras.models.Sequential()
    for _ in range(num_convs):
        blk.add(tf.keras.layers.Conv2D(num_channels, kernel_size=3,
                                       padding='same', activation='relu',
                                       **he()))
    blk.add(tf.keras.layers.MaxPool2D(pool_size=2, strides=2))
    return blk
```

```{.python .input #vgg-vgg-blocks}
%%tab jax
def vgg_block(num_convs, in_channels, out_channels, init):
    layers = []
    for _ in range(num_convs):
        layers.append(nnx.Conv(in_channels, out_channels, kernel_size=(3, 3),
                               padding=(1, 1), **init))
        layers.append(nnx.relu)
        in_channels = out_channels
    layers.append(max_pool)
    return nnx.Sequential(*layers)

def max_pool(x):  # 2x2 windows, stride 2
    return nnx.max_pool(x, window_shape=(2, 2), strides=(2, 2))
```

### The VGG Network
:label:`subsec_vgg-network`

一个完整的 VGG 网络把这一序列的块串联起来，并附上 AlexNet 的稠密分类头——两个带 dropout 的 4096 单元隐藏层加输出层。:numref:`fig_vgg` 对比了 VGG-11 与 AlexNet。五个池化阶段把 $224 \times 224$ 的输入逐级减半到 $7 \times 7$，而通道宽度逐阶段翻倍，直到 512。

![面向单通道 $224 \times 224$ 图像与十个类别的 AlexNet（左）与 VGG-11（右）；输入在底部。AlexNet 的层逐一选定；VGG 则在逐级增长的通道数上重复同一个块——若干 $3 \times 3$ 卷积后接最大池化。](../img/arch-vgg.svg)
:label:`fig_vgg`

由于每个 VGG 块完全由两个整数确定（卷积数与输出通道数），整个卷积主干可以作为 `(num_convs, out_channels)` 元组的列表（`arch`）传入。VGG 定义的不是一个僵硬的架构，而是一个*参数化的家族*：VGG-11、VGG-16 与 VGG-19 共享完全相同的类，仅在 `arch` 上不同。把网络拓扑当作模块化数据而非手工接线的代码，是 VGG 最持久的遗产。与 :numref:`sec_alexnet` 一样，本节所有网络都以 He 正态权重与零偏置初始化。

:begin_tab:`mxnet`
As for AlexNet, the networks are built from `HybridSequential` containers
and `HybridBlock`s and compiled into one graph by `hybridize()`. Gluon's
`Dense` layer flattens its input, so the head needs no flattening layer.
:end_tab:

:begin_tab:`pytorch`
As for AlexNet, the `Trainer` calls `weight_init` on every layer once the
first minibatch has fixed the shapes of the lazy layers.
:end_tab:

:begin_tab:`tensorflow`
`he()` gives every layer its own initializer, since an unseeded Keras
initializer returns the same values on every call.
:end_tab:

:begin_tab:`jax`
The dictionary `init` carries the weight initializer and the random number
streams to every layer.
:end_tab:

```{.python .input #vgg-vgg-network-1  n=5}
%%tab mxnet
class VGG(d2l.Classifier):
    def __init__(self, arch, lr=0.1, num_steps=4690, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.HybridSequential()
        for (num_convs, num_channels) in arch:
            self.net.add(vgg_block(num_convs, num_channels))
        self.net.add(*self.head())
        self.net.initialize(init.MSRAPrelu('in', 0))
        self.net.hybridize()

    def head(self):  # AlexNet's fully connected head
        return [nn.Dense(4096, activation='relu'), nn.Dropout(0.5),
                nn.Dense(4096, activation='relu'), nn.Dropout(0.5),
                nn.Dense(self.num_classes)]
```

```{.python .input #vgg-vgg-network-1  n=5}
%%tab pytorch
class VGG(d2l.Classifier):
    def __init__(self, arch, lr=0.1, num_steps=4690, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        conv_blks = [vgg_block(num_convs, out_channels)
                     for (num_convs, out_channels) in arch]
        self.net = nn.Sequential(*conv_blks, *self.head())

    def head(self):  # AlexNet's fully connected head
        return [nn.Flatten(),
                nn.LazyLinear(4096), nn.ReLU(), nn.Dropout(0.5),
                nn.LazyLinear(4096), nn.ReLU(), nn.Dropout(0.5),
                nn.LazyLinear(self.num_classes)]

    def weight_init(self, module):  # He-normal weights, zero biases
        if type(module) in (nn.Linear, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
            nn.init.zeros_(module.bias)
```

```{.python .input #vgg-vgg-network-1  n=5}
%%tab tensorflow
class VGG(d2l.Classifier):
    def __init__(self, arch, lr=0.1, num_steps=4690, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        self.net = tf.keras.models.Sequential(
            [vgg_block(num_convs, num_channels)
             for (num_convs, num_channels) in arch] + self.head())

    def head(self):  # AlexNet's fully connected head
        layers = tf.keras.layers
        return [layers.Flatten(),
                layers.Dense(4096, activation='relu', **he()),
                layers.Dropout(0.5),
                layers.Dense(4096, activation='relu', **he()),
                layers.Dropout(0.5),
                layers.Dense(self.num_classes, **he())]
```

```{.python .input #vgg-vgg-network-1  n=5}
%%tab jax
class VGG(d2l.Classifier):
    def __init__(self, arch, lr=0.1, num_steps=4690, num_classes=10,
                 input_shape=(224, 224, 1), rngs=None):
        super().__init__()
        self.save_hyperparameters(ignore=['rngs'])
        rngs = (nnx.Rngs(params=d2l.get_key(), dropout=d2l.get_key())
                if rngs is None else rngs)
        he = nnx.initializers.variance_scaling(2.0, 'fan_in', 'normal')
        init = dict(kernel_init=he, rngs=rngs)
        conv_blks, in_channels = [], input_shape[-1]
        for num_convs, out_channels in arch:
            conv_blks.append(vgg_block(num_convs, in_channels, out_channels,
                                       init))
            in_channels = out_channels
        # Each block halves the height and the width
        height, width = (n // 2 ** len(arch) for n in input_shape[:2])
        self.net = nnx.Sequential(
            *conv_blks, *self.head((height, width, in_channels), init))

    def head(self, shape, init):  # AlexNet's fully connected head
        return [flatten,
                nnx.Linear(math.prod(shape), 4096, **init), nnx.relu,
                nnx.Dropout(0.5, rngs=init['rngs']),
                nnx.Linear(4096, 4096, **init), nnx.relu,
                nnx.Dropout(0.5, rngs=init['rngs']),
                nnx.Linear(4096, self.num_classes, **init)]

def flatten(x):  # One vector per example
    return x.reshape((x.shape[0], -1))
```

:begin_tab:`jax`
`VGG` takes the image size as `input_shape`, since NNX layers need their
input sizes when they are built: the first fully connected layer reads
$h w c$ numbers for a final feature map of $h \times w$ pixels and $c$
channels.
:end_tab:

VGG-11 是原论文中最小的变体，堆叠五个块，卷积层数为 (1, 1, 2, 2, 2)，通道为 (64, 128, 256, 512, 512)——八个卷积层加三个稠密层，共计 11 个参数化层。让我们在单张 $224 \times 224$ 图像上检查中间张量的形状。

```{.python .input #vgg-vgg-network-2  n=6}
%%tab mxnet, pytorch
VGG(arch=((1, 64), (1, 128), (2, 256), (2, 512), (2, 512))).layer_summary(
    (1, 1, 224, 224))
```

```{.python .input #vgg-vgg-network-2  n=7}
%%tab tensorflow, jax
VGG(arch=((1, 64), (1, 128), (2, 256), (2, 512), (2, 512))).layer_summary(
    (1, 224, 224, 1))
```

The final convolutional block outputs a $512 \times 7 \times 7$ tensor,
flattening to 25,088 features entering the dense head. Tallying the layers as
in AlexNet shows that VGG-11 contains 128.8 million parameters and performs
7.5 billion multiply-adds per image—eight times AlexNet's compute. Once again,
parameters and computation live in completely different places: the dense head
holds 93% of all weights, with its first $25{,}088 \times 4096$ matrix alone
accounting for 103 million parameters.

最后的卷积块输出 $512 \times 7 \times 7$ 的张量，展平为 25,088 个特征送入稠密头部。像对 AlexNet 那样清点各层可知：VGG-11 含有 1.288 亿参数，每图执行 75 亿次乘加——是 AlexNet 计算量的八倍。参数与计算再次位于完全不同的地方：稠密头部握有全部权重的 93%，仅其第一个 $25{,}088 \times 4096$ 矩阵就占 1.03 亿参数。

### Training

由于在 Fashion-MNIST 演示中运行八倍于 AlexNet 的计算量并无必要，我们训练一个四分之一宽度的 VGG-11，通道数为 16、32、64、128、128，每图执行 5.12 亿次乘加——约为 AlexNet 的 9.38 亿次的一半。其余训练设置与 :numref:`sec_alexnet` 一致：$224 \times 224$ 上采样图像、批次 128，以及按 :numref:`sec_alexnet` 预热加余弦调度的 10 个周期 SGD，复用 AlexNet 的 `configure_optimizers`。

本节各网络之间唯一变化的超参数是峰值学习率。在峰值 0.1 下，下文若干未归一化的架构危险地逼近失稳边缘，偶尔发散或停滞在随机水平；这些模型改用 0.03 训练。我们的四分之一宽度 VGG 在 0.1 下训练平稳，比 0.03 高出 1.5 到 2 个百分点，因此我们以 0.1 运行它。

```{.python .input #blocks-training-1}
%%tab mxnet
@d2l.add_to_class(VGG)
def configure_optimizers(self):
    schedule = lambda t: self.lr * d2l.cosine_warmup(  # MXNet counts from 1
        t - 1, self.num_steps, self.num_steps // 10)
    return gluon.Trainer(self.collect_params(), 'sgd', {
        'learning_rate': None, 'lr_scheduler': schedule})
```

```{.python .input #blocks-training-1}
%%tab pytorch
@d2l.add_to_class(VGG)
def configure_optimizers(self):
    optim = torch.optim.SGD(self.parameters(), lr=self.lr)
    schedule = torch.optim.lr_scheduler.LambdaLR(optim, lambda t: (
        d2l.cosine_warmup(t, self.num_steps, self.num_steps // 10)))
    return optim, schedule  # The Trainer steps it after every minibatch
```

```{.python .input #blocks-training-1}
%%tab tensorflow
@d2l.add_to_class(VGG)
def configure_optimizers(self):
    schedule = lambda: self.lr * d2l.cosine_warmup(
        optim.iterations, self.num_steps, self.num_steps // 10)
    optim = tf.keras.optimizers.SGD(schedule)
    return optim
```

```{.python .input #blocks-training-1}
%%tab jax
@d2l.add_to_class(VGG)
def configure_optimizers(self):
    return optax.sgd(lambda t: self.lr * d2l.cosine_warmup(
        t, self.num_steps, self.num_steps // 10))
```

With the cosine warmup schedule attached, we train our quarter-width `VGG` on
$224 \times 224$ Fashion-MNIST for 10 epochs and store its validation trajectory
in `val_acc['VGG']`.

```{.python .input #vgg-training  n=8}
data = d2l.FashionMNIST(batch_size=128, resize=(224, 224))
model = VGG(arch=((1, 16), (1, 32), (2, 64), (2, 128), (2, 128)), lr=0.1,
            num_steps=10 * len(data.train_dataloader()))
trainer = d2l.Trainer(max_epochs=10, num_gpus=1)
trainer.fit(model, data)
val_acc = {'VGG': trainer.history['val_acc']}  # for the comparison below
```

Our quarter-width VGG reaches roughly 93% validation accuracy, two percentage
points ahead of AlexNet with roughly half the arithmetic. To be fair, much of
that lead reflects the higher learning rate: at AlexNet's peak of 0.03, the
same VGG finishes just under 92%, as we verify shortly. Notice, however, what
narrowing the convolutional trunk failed to fix: although the convolutions
shrank to just 0.6 million parameters, the dense head still maps
$128 \times 7 \times 7 = 6272$ activations to 4096 hidden units, accounting
for 42.5 million of the model's 43.1 million parameters—an astonishing 99%.
Blocks regularized the body of the network, leaving the head as bloated as
ever.

## NiN: $1 \times 1$ Convolutions and Global Average Pooling
:label:`sec_nin`

A dense classification head consumes tens of millions of parameters because it
assigns a separate weight linking every spatial coordinate of every channel to
every hidden unit. All of that capacity serves a single task: summarizing the
final feature maps into class logits. *Network in Network* (NiN) asks whether
we can dispense with that dense head entirely, while simultaneously enriching
the nonlinearity within each convolutional block. Recall that a standard
convolution followed by a ReLU applies only a thresholded linear filter to
each local patch. To compute a richer nonlinear function of the same spatial
window without enlarging the kernel, we can stack per-pixel channel-mixing
layers—precisely the $1 \times 1$ convolutions introduced in
:numref:`subsec_1x1`.

### NiN Blocks

Because a $1 \times 1$ convolution applies the same fully connected layer
independently at every pixel, following a spatial convolution with two
$1 \times 1$ convolutions (each paired with ReLU) places a miniature
one-hidden-layer MLP at every spatial location—hence the name *network in
network*. :numref:`fig_nin` contrasts VGG's dense head with the end of NiN.

### NiN Blocks

由于 $1 \times 1$ 卷积在每个像素上独立应用同一个全连接层，在一个空间卷积之后接两个 $1 \times 1$ 卷积（各配一个 ReLU）相当于在每个空间位置放置一个迷你的单隐层 MLP——这正是 *network in network*（网络中的网络）名字的由来。:numref:`fig_nin` 对比了 VGG 的稠密头部与 NiN 的结尾。

![面向十个类别的 VGG 头部（左）与 NiN 结尾（右）；输入在底部。VGG 把最后的特征图展平成全连接层。dropout 之后，NiN 的最后一个块——一个 $3 \times 3$ 卷积与两个 $1 \times 1$ 卷积（最后一个之后无 ReLU）——为每个类别输出一张通道图，全局平均池化把每张通道图变成一个得分。](../img/arch-nin.svg)
:label:`fig_nin`

```{.python .input #nin-nin-blocks}
%%tab mxnet
def nin_block(num_channels, kernel_size, strides, padding, num_classes=None):
    blk = nn.HybridSequential()
    blk.add(nn.Conv2D(num_channels, kernel_size, strides, padding,
                      activation='relu'),
            nn.Conv2D(num_channels, kernel_size=1, activation='relu'))
    if num_classes is None:
        blk.add(nn.Conv2D(num_channels, kernel_size=1, activation='relu'))
    else:  # Last block: one map of scores per class, no ReLU
        blk.add(nn.Conv2D(num_classes, kernel_size=1))
    return blk
```

```{.python .input #nin-nin-blocks}
%%tab pytorch
def nin_block(out_channels, kernel_size, strides, padding, num_classes=None):
    layers = [
        nn.LazyConv2d(out_channels, kernel_size, strides, padding), nn.ReLU(),
        nn.LazyConv2d(out_channels, kernel_size=1), nn.ReLU()]
    if num_classes is None:
        layers += [nn.LazyConv2d(out_channels, kernel_size=1), nn.ReLU()]
    else:  # Last block: one map of scores per class, no ReLU
        layers.append(nn.LazyConv2d(num_classes, kernel_size=1))
    return nn.Sequential(*layers)
```

```{.python .input #nin-nin-blocks}
%%tab tensorflow
def nin_block(out_channels, kernel_size, strides, padding, num_classes=None):
    Conv2D = tf.keras.layers.Conv2D
    layers = [Conv2D(out_channels, kernel_size, strides=strides,
                     padding=padding, activation='relu', **he()),
              Conv2D(out_channels, 1, activation='relu', **he())]
    if num_classes is None:
        layers.append(Conv2D(out_channels, 1, activation='relu', **he()))
    else:  # Last block: one map of scores per class, no ReLU
        layers.append(Conv2D(num_classes, 1, **he()))
    return tf.keras.models.Sequential(layers)
```

```{.python .input #nin-nin-blocks}
%%tab jax
def nin_block(in_channels, out_channels, kernel_size, strides, padding,
              init, num_classes=None):
    layers = [
        nnx.Conv(in_channels, out_channels, kernel_size, strides=strides,
                 padding=padding, **init), nnx.relu,
        nnx.Conv(out_channels, out_channels, kernel_size=(1, 1), **init),
        nnx.relu]
    if num_classes is None:
        layers += [nnx.Conv(out_channels, out_channels, kernel_size=(1, 1),
                            **init), nnx.relu]
    else:  # Last block: one map of scores per class, no ReLU
        layers.append(nnx.Conv(out_channels, num_classes, kernel_size=(1, 1),
                               **init))
    return nnx.Sequential(*layers)
```

### Global Average Pooling

就主干而言，NiN 沿用 AlexNet 早期的卷积核尺寸与通道数：以 $11 \times 11`、`$5 \times 5`、`$3 \times 3$ 卷积开头的块，宽度分别为 96、256、384，每个块后接 $3 \times 3$ 步幅 2 的最大池化。但在网络顶部，NiN 与 AlexNet、VGG 决裂。dropout 之后，第四个 384 通道的 NiN 块终止于一个 $1 \times 1$ 卷积，其输出通道数等于类别数（Fashion-MNIST 为 10），而*全局平均池化*把这十张特征图在所有空间坐标上取平均，直接产生十个类别 logits。池化头部没有任何参数，最后的块本身必须学会在真实类别对应的通道中产生较高的平均空间响应。

注意一个重要的实现细节：当把 `num_classes` 传给 `nin_block` 时，最后的那个 $1 \times 1$ 卷积省去了 ReLU 激活，因为它的输出是原始的类别 logits。在 logits 上施加 ReLU 有永久杀死某个类别的风险：如果某个类别通道的每个空间位置在整个数据集上都变成负值，其 logit 与梯度将恒为零，SGD �远无法将其复活。

全局平均池化在节省参数之外还带来第二个概念性优势。由于卷积是平移等变的，而对所有空间坐标取平均对置换不变，得到的类别得分不依赖于物体出现在图像的*何处*（边界与步幅效应除外）。相比之下，展平的稠密头部给每个空间格指派不同的权重，必须在每个位置上重新学习每个物体。

```{.python .input #nin-nin-model-1}
%%tab mxnet
class NiN(d2l.Classifier):
    def __init__(self, lr=0.1, num_steps=4690, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.HybridSequential()
        self.net.add(
            nin_block(96, kernel_size=11, strides=4, padding=0),
            nn.MaxPool2D(pool_size=3, strides=2),
            nin_block(256, kernel_size=5, strides=1, padding=2),
            nn.MaxPool2D(pool_size=3, strides=2),
            nin_block(384, kernel_size=3, strides=1, padding=1),
            nn.MaxPool2D(pool_size=3, strides=2),
            nn.Dropout(0.5),
            nin_block(384, kernel_size=3, strides=1, padding=1,
                      num_classes=num_classes),
            nn.GlobalAvgPool2D(),
            nn.Flatten())
        self.net.initialize(init.MSRAPrelu('in', 0))
        self.net.hybridize()
```

```{.python .input #nin-nin-model-1}
%%tab pytorch
class NiN(d2l.Classifier):
    def __init__(self, lr=0.1, num_steps=4690, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.Sequential(
            nin_block(96, kernel_size=11, strides=4, padding=0),
            nn.MaxPool2d(3, stride=2),
            nin_block(256, kernel_size=5, strides=1, padding=2),
            nn.MaxPool2d(3, stride=2),
            nin_block(384, kernel_size=3, strides=1, padding=1),
            nn.MaxPool2d(3, stride=2),
            nn.Dropout(0.5),
            nin_block(384, kernel_size=3, strides=1, padding=1,
                      num_classes=num_classes),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten())

    weight_init = VGG.weight_init  # He-normal weights, zero biases
```

```{.python .input #nin-nin-model-1}
%%tab tensorflow
class NiN(d2l.Classifier):
    def __init__(self, lr=0.1, num_steps=4690, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        self.net = tf.keras.models.Sequential([
            nin_block(96, kernel_size=11, strides=4, padding='valid'),
            tf.keras.layers.MaxPool2D(pool_size=3, strides=2),
            nin_block(256, kernel_size=5, strides=1, padding='same'),
            tf.keras.layers.MaxPool2D(pool_size=3, strides=2),
            nin_block(384, kernel_size=3, strides=1, padding='same'),
            tf.keras.layers.MaxPool2D(pool_size=3, strides=2),
            tf.keras.layers.Dropout(0.5),
            nin_block(384, kernel_size=3, strides=1, padding='same',
                      num_classes=num_classes),
            tf.keras.layers.GlobalAvgPool2D()])
```

```{.python .input #nin-nin-model-1}
%%tab jax
class NiN(d2l.Classifier):
    def __init__(self, lr=0.1, num_steps=4690, num_classes=10, rngs=None):
        super().__init__()
        self.save_hyperparameters(ignore=['rngs'])
        rngs = (nnx.Rngs(params=d2l.get_key(), dropout=d2l.get_key())
                if rngs is None else rngs)
        he = nnx.initializers.variance_scaling(2.0, 'fan_in', 'normal')
        init = dict(kernel_init=he, rngs=rngs)

        def max_pool(x):  # 3x3 windows, stride 2
            return nnx.max_pool(x, (3, 3), strides=(2, 2))

        self.net = nnx.Sequential(
            nin_block(1, 96, (11, 11), (4, 4), (0, 0), init), max_pool,
            nin_block(96, 256, (5, 5), (1, 1), (2, 2), init), max_pool,
            nin_block(256, 384, (3, 3), (1, 1), (1, 1), init), max_pool,
            nnx.Dropout(0.5, rngs=rngs),
            nin_block(384, 384, (3, 3), (1, 1), (1, 1), init,
                      num_classes=num_classes),
            global_avg_pool)

def global_avg_pool(x):  # Average over height and width (NHWC)
    return x.mean(axis=(1, 2))
```

Let us trace the tensor shapes on a single $224 \times 224$ input.

```{.python .input #nin-nin-model-2}
%%tab mxnet, pytorch
NiN().layer_summary((1, 1, 224, 224))
```

```{.python .input #nin-nin-model-2}
%%tab tensorflow, jax
NiN().layer_summary((1, 224, 224, 1))
```

与 AlexNet 中一样，空间维度从 224 依次降到 54、26、12、5，随后最后的 NiN 块输出十张 $5 \times 5$ 得分图，由全局平均池化压缩为十个 logits。取消稠密头部把参数量骤减到仅 340 万（只有 AlexNet 占地的 7%），而总算术量仍大致相当：每图 7.98 亿次乘加（AlexNet 为 9.38 亿），因为新增的 $1 \times 1$ 卷积把计算搬进了卷积主体。

### Training NiN

我们用与 VGG 相同的优化器调度训练 NiN，峰值学习率取 0.03，因为 0.1 下的运行偶尔发散。

```{.python .input #nin-training}
NiN.configure_optimizers = VGG.configure_optimizers  # AlexNet's schedule
data = d2l.FashionMNIST(batch_size=128, resize=(224, 224))
model = NiN(lr=0.03, num_steps=10 * len(data.train_dataloader()))
trainer = d2l.Trainer(max_epochs=10, num_gpus=1)
trainer.fit(model, data)
val_acc['NiN'] = trainer.history['val_acc']
```

10 个周期后，NiN 达到约 89% 的验证准确率——比 AlexNet 低约两个点，比我们的四分之一宽度 VGG 低四个点。其训练损失收在 0.30 附近（AlexNet 约 0.22），验证损失紧随其后，表明 10 个周期内 NiN 轻微欠拟合而未过拟合。作为架构本身，NiN 相对其算术开销表现平平；它持久的影响来自它推广的两个可复用原语：$1 \times 1$ 通道混合卷积与全局平均池化头部。

### A Pooled Head for VGG

由于 NiN 同时改动卷积主体与分类头，仅凭它的得分无法判断稠密头部的实际贡献。为了干净地隔离头部，我们保留完全相同的四分之一宽度 VGG 主体，只覆盖 `VGG.head`。在 `PooledVGG` 中，全局平均池化汇总最后一块的 128 个输出通道，单个线性层把这 128 个特征直接映射到十个类别——砍掉网络 4310 万参数中的 4250 万（以及同样数量的乘加）。

```{.python .input #nin-training-2}
%%tab mxnet
class PooledVGG(VGG):
    def head(self):  # Global average pooling and one fully connected layer
        return [nn.GlobalAvgPool2D(), nn.Dense(self.num_classes)]
```

```{.python .input #nin-training-2}
%%tab pytorch
class PooledVGG(VGG):
    def head(self):  # Global average pooling and one fully connected layer
        return [nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(),
                nn.LazyLinear(self.num_classes)]
```

```{.python .input #nin-training-2}
%%tab tensorflow
class PooledVGG(VGG):
    def head(self):  # Global average pooling and one fully connected layer
        return [tf.keras.layers.GlobalAvgPool2D(),
                tf.keras.layers.Dense(self.num_classes, **he())]
```

```{.python .input #nin-training-2}
%%tab jax
class PooledVGG(VGG):
    def head(self, shape, init):  # Global average pooling, one linear layer
        return [global_avg_pool,
                nnx.Linear(shape[-1], self.num_classes, **init)]
```

Because `PooledVGG`, like `NiN`, can diverge or collapse at 0.1, we train both
`VGG` and `PooledVGG` at the matched peak learning rate `lr=0.03` and store
their final validation accuracies in `heads`.

```{.python .input #nin-training-3}
heads = {}  # Both heads at peak 0.03, the rate the pooled head tolerates
for net in (VGG, PooledVGG):
    model = net(arch=((1, 16), (1, 32), (2, 64), (2, 128), (2, 128)),
                lr=0.03, num_steps=10 * len(data.train_dataloader()))
    trainer = d2l.Trainer(max_epochs=10, num_gpus=1)
    trainer.fit(model, data)
    heads[net.__name__] = round(trainer.history['val_acc'][-1], 3)
val_acc['PooledVGG'] = trainer.history['val_acc']
heads
```

`PooledVGG` 以 89--90% 的验证准确率收尾，比稠密头部的 `VGG`（同样的 0.03 峰值下为 91--92%）落后约两个百分点，训练损失更高（约 0.25 对 0.20）。因此，对这个在 Fashion-MNIST 上训练 10 个周期的窄卷积主体而言，稠密头部的额外容量值约两个准确率点——代价是模型 99% 的参数。

## GoogLeNet: Multi-Branch Blocks
:label:`sec_googlenet`

到目前为止的每个架构都迫使设计者在每层选定单一卷积核尺寸：$1 \times 1$ 在局部混合通道，$3 \times 3` 捕捉精细纹理，`$5 \times 5$ 跨越更宽的邻域，但真实照片中的物体出现在每个尺度上。GoogLeNet 完全绕开了这一选择：它的 *Inception 块*让同一输入并行经过多种卷积核尺寸，并把它们的输出沿通道轴拼接。同时运行多种滤波器尺寸会天真地使参数与计算爆炸，因此 GoogLeNet 借用 NiN 的 $1 \times 1$ 卷积，作为每个昂贵空间滤波器之前的降维瓶颈。

### The Inception Block

如 :numref:`fig_inception` 所示，每个 Inception 块把输入分给四条并行分支：(1) 一个 $1 \times 1$ 卷积；(2) 一个 $1 \times 1$ 通道缩减后接一个 $3 \times 3$ 卷积；(3) 一个 $1 \times 1$ 通道缩减后接一个 $5 \times 5$ 卷积；(4) 一个 $3 \times 3$ 步幅 1 的最大池化层后接一个 $1 \times 1$ 卷积。每条分支都填充其输入以保持空间高度与宽度，使四个输出能沿通道维度干净地拼接。各分支的通道数充当把容量分配到不同空间尺度的调节旋钮。（块的名字俏皮地致敬电影《盗梦空间》与深度学习梗"we need to go deeper"。）

![Inception 块；输入在底部。四条并行分支以不同的卷积核尺寸读取同一输入；$1 \times 1$ 卷积在 $3 \times 3$ 与 $5 \times 5$ 卷积之前缩减通道数；分支输出沿通道维度拼接。形状取自 GoogLeNet 的第一个 Inception 块在 $224 \times 224$ 输入上的尺寸。](../img/arch-inception-block.svg)
:label:`fig_inception`

```{.python .input #googlenet-inception-blocks}
%%tab mxnet
class Inception(nn.HybridBlock):
    # c1--c4 are the numbers of output channels of the four branches
    def __init__(self, c1, c2, c3, c4):
        super().__init__()
        self.b1_1 = nn.Conv2D(c1, kernel_size=1, activation='relu')
        self.b2_1 = nn.Conv2D(c2[0], kernel_size=1, activation='relu')
        self.b2_2 = nn.Conv2D(c2[1], kernel_size=3, padding=1,
                              activation='relu')
        self.b3_1 = nn.Conv2D(c3[0], kernel_size=1, activation='relu')
        self.b3_2 = nn.Conv2D(c3[1], kernel_size=5, padding=2,
                              activation='relu')
        self.b4_1 = nn.MaxPool2D(pool_size=3, strides=1, padding=1)
        self.b4_2 = nn.Conv2D(c4, kernel_size=1, activation='relu')

    def forward(self, x):
        b1 = self.b1_1(x)
        b2 = self.b2_2(self.b2_1(x))
        b3 = self.b3_2(self.b3_1(x))
        b4 = self.b4_2(self.b4_1(x))
        return mnp.concatenate((b1, b2, b3, b4), axis=1)
```

```{.python .input #googlenet-inception-blocks}
%%tab pytorch
class Inception(nn.Module):
    # c1--c4 are the numbers of output channels of the four branches
    def __init__(self, c1, c2, c3, c4):
        super().__init__()
        self.b1_1 = nn.LazyConv2d(c1, kernel_size=1)
        self.b2_1 = nn.LazyConv2d(c2[0], kernel_size=1)
        self.b2_2 = nn.LazyConv2d(c2[1], kernel_size=3, padding=1)
        self.b3_1 = nn.LazyConv2d(c3[0], kernel_size=1)
        self.b3_2 = nn.LazyConv2d(c3[1], kernel_size=5, padding=2)
        self.b4_1 = nn.MaxPool2d(kernel_size=3, stride=1, padding=1)
        self.b4_2 = nn.LazyConv2d(c4, kernel_size=1)

    def forward(self, x):
        b1 = F.relu(self.b1_1(x))
        b2 = F.relu(self.b2_2(F.relu(self.b2_1(x))))
        b3 = F.relu(self.b3_2(F.relu(self.b3_1(x))))
        b4 = F.relu(self.b4_2(self.b4_1(x)))
        return torch.cat((b1, b2, b3, b4), dim=1)
```

```{.python .input #googlenet-inception-blocks}
%%tab tensorflow
class Inception(tf.keras.Model):
    # c1--c4 are the numbers of output channels of the four branches
    def __init__(self, c1, c2, c3, c4):
        super().__init__()
        def Conv2D(*args, **kwargs):  # ReLU, He-normal initializer
            return tf.keras.layers.Conv2D(*args, activation='relu',
                                          **kwargs, **he())
        self.b1_1 = Conv2D(c1, 1)
        self.b2_1 = Conv2D(c2[0], 1)
        self.b2_2 = Conv2D(c2[1], 3, padding='same')
        self.b3_1 = Conv2D(c3[0], 1)
        self.b3_2 = Conv2D(c3[1], 5, padding='same')
        self.b4_1 = tf.keras.layers.MaxPool2D(3, 1, padding='same')
        self.b4_2 = Conv2D(c4, 1)

    def call(self, x):
        b1 = self.b1_1(x)
        b2 = self.b2_2(self.b2_1(x))
        b3 = self.b3_2(self.b3_1(x))
        b4 = self.b4_2(self.b4_1(x))
        return tf.concat((b1, b2, b3, b4), axis=-1)
```

```{.python .input #googlenet-inception-blocks}
%%tab jax
class Inception(nnx.Module):
    # c1--c4 are the numbers of output channels of the four branches
    def __init__(self, in_channels, c1, c2, c3, c4, init):
        self.b1_1 = nnx.Conv(in_channels, c1, kernel_size=(1, 1), **init)
        self.b2_1 = nnx.Conv(in_channels, c2[0], kernel_size=(1, 1), **init)
        self.b2_2 = nnx.Conv(c2[0], c2[1], kernel_size=(3, 3),
                             padding='SAME', **init)
        self.b3_1 = nnx.Conv(in_channels, c3[0], kernel_size=(1, 1), **init)
        self.b3_2 = nnx.Conv(c3[0], c3[1], kernel_size=(5, 5),
                             padding='SAME', **init)
        self.b4_2 = nnx.Conv(in_channels, c4, kernel_size=(1, 1), **init)

    def __call__(self, x):
        b1 = nnx.relu(self.b1_1(x))
        b2 = nnx.relu(self.b2_2(nnx.relu(self.b2_1(x))))
        b3 = nnx.relu(self.b3_2(nnx.relu(self.b3_1(x))))
        pooled = nnx.max_pool(x, window_shape=(3, 3), strides=(1, 1),
                              padding='SAME')
        b4 = nnx.relu(self.b4_2(pooled))
        return jnp.concatenate((b1, b2, b3, b4), axis=-1)
```

GoogLeNet's first Inception block vividly illustrates the savings of $1 \times 1$
channel reduction. On a $224 \times 224$ input, it receives 192 channels at
$28 \times 28$ resolution (:numref:`fig_inception`). With branch widths
$c_1 = 64$, $c_2 = (96, 128)$, $c_3 = (16, 32)$, and $c_4 = 32$, it outputs
$64 + 128 + 32 + 32 = 256$ channels at the same $28 \times 28$ resolution.
Applying a $5 \times 5$ convolution directly from 192 channels to 32 would
require $25 \cdot 192 \cdot 32 = 153{,}600$ weights. Projecting 192 channels
down to 16 first costs only $192 \cdot 16 = 3{,}072$ weights for the
$1 \times 1$ reduction plus $25 \cdot 16 \cdot 32 = 12{,}800$ for the
$5 \times 5$ filter—15,872 weights in all, a nearly tenfold reduction in both
parameters and multiply-adds. Placing a narrow $1 \times 1$ projection ahead
of an expensive spatial convolution is called a *bottleneck*, and it became
one of the most widely adopted primitives in deep vision, reappearing in
:numref:`subsec_resnext` and :numref:`sec_efficient_cnns`.

GoogLeNet 的第一个 Inception 块生动地展示了 $1 \times 1$ 通道缩减的节省。在 $224 \times 224` 输入上，它接收 `$28 \times 28` 分辨率下的 192 个通道（:numref:`fig_inception`）。在分支宽度 `$c_1 = 64`、`$c_2 = (96, 128)`、`$c_3 = (16, 32)$、$c_4 = 32$ 下，它在同样的 $28 \times 28$ 分辨率上输出
$64 + 128 + 32 + 32 = 256$ 个通道。直接把 192 个通道用 $5 \times 5$ 卷积映射到 32 需要 $25 \cdot 192 \cdot 32 = 153{,}600$ 个权重。先把 192 个通道投影到 16 个，$1 \times 1$ 缩减只花 $192 \cdot 16 = 3{,}072` 个权重，加上 `$5 \times 5` 滤波器的 `$25 \cdot 16 \cdot 32 = 12{,}800$，共 15,872 个权重——参数与乘加都近乎十倍的削减。把窄的 $1 \times 1$ 投影放在昂贵的空间卷积之前称为*瓶颈*，它成为深度视觉中被最广泛采用的原语之一，在 :numref:`subsec_resnext` 与 :numref:`sec_efficient_cnns` 中再次出现。

### Stem, Body, and Head

在宏观层面，GoogLeNet 确立了几乎所有现代视觉主干共享的三段式 *stem--body--head*（起始层–主体–头部）蓝图。*起始层*（stem）经由一小摞标准卷积与池化层摄入原始像素（这里三个卷积与两个最大池化），在扩展到 192 个通道的同时把空间分辨率迅速降低八倍。*主体*（body）串联九个 Inception 块，按 2、5、2 个块分为三个阶段，阶段之间由步幅 2 的最大池化分隔。最后，*头部*（head）采用 NiN 的紧凑设计：全局平均池化后接单个线性分类层。

九个 Inception 块的各分支宽度在原论文中是手工调优的，而非由简单公式推导。与 VGG 一样，我们把整个日程编码为结构化数据——一个阶段的元组，每个阶段为每个 Inception 块持有一个配置元组：

```{.python .input #blocks-stem-body-and-head-1}
googlenet_arch = (
    ((64, (96, 128), (16, 32), 32), (128, (128, 192), (32, 96), 64)),
    ((192, (96, 208), (16, 48), 64), (160, (112, 224), (24, 64), 64),
     (128, (128, 256), (24, 64), 64), (112, (144, 288), (32, 64), 64),
     (256, (160, 320), (32, 128), 128)),
    ((256, (160, 320), (32, 128), 128), (384, (192, 384), (48, 128), 128)))
```

Passing `arch` into `GoogLeNet` assembles the stem, the three Inception stages
separated by max-pooling, and the global-pooling head.

```{.python .input #blocks-stem-body-and-head-2}
%%tab mxnet
class GoogLeNet(d2l.Classifier):
    def __init__(self, arch=googlenet_arch, lr=0.1, num_steps=4690,
                 num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        pool = lambda: nn.MaxPool2D(pool_size=3, strides=2, padding=1)
        stem = nn.HybridSequential()
        stem.add(nn.Conv2D(64, kernel_size=7, strides=2, padding=3,
                           activation='relu'), pool(),
                 nn.Conv2D(64, kernel_size=1, activation='relu'),
                 nn.Conv2D(192, kernel_size=3, padding=1, activation='relu'),
                 pool())
        body = []
        for group in arch:
            blk = nn.HybridSequential()
            blk.add(*[Inception(*c) for c in group])
            body.append(blk)
        self.net = nn.HybridSequential()
        self.net.add(stem, body[0], pool(), body[1], pool(), body[2],
                     nn.GlobalAvgPool2D(), nn.Dense(num_classes))
        self.net.initialize(init.MSRAPrelu('in', 0))
        self.net.hybridize()
```

```{.python .input #blocks-stem-body-and-head-2}
%%tab pytorch
class GoogLeNet(d2l.Classifier):
    def __init__(self, arch=googlenet_arch, lr=0.1, num_steps=4690,
                 num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        pool = lambda: nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        stem = nn.Sequential(
            nn.LazyConv2d(64, kernel_size=7, stride=2, padding=3), nn.ReLU(),
            pool(),
            nn.LazyConv2d(64, kernel_size=1), nn.ReLU(),
            nn.LazyConv2d(192, kernel_size=3, padding=1), nn.ReLU(), pool())
        body = [nn.Sequential(*[Inception(*c) for c in group])
                for group in arch]
        head = nn.Sequential(nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(),
                             nn.LazyLinear(num_classes))
        self.net = nn.Sequential(stem, body[0], pool(), body[1], pool(),
                                 body[2], head)

    weight_init = VGG.weight_init  # He-normal weights, zero biases
```

```{.python .input #blocks-stem-body-and-head-2}
%%tab tensorflow
class GoogLeNet(d2l.Classifier):
    def __init__(self, arch=googlenet_arch, lr=0.1, num_steps=4690,
                 num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        layers = tf.keras.layers
        # Pad 1 on every side: 'same' pads unevenly at stride 2
        pool = lambda: tf.keras.Sequential([layers.ZeroPadding2D(1),
                                            layers.MaxPool2D(3, strides=2)])
        stem = tf.keras.Sequential([
            layers.ZeroPadding2D(3),
            layers.Conv2D(64, 7, strides=2, activation='relu', **he()),
            pool(),
            layers.Conv2D(64, 1, activation='relu', **he()),
            layers.Conv2D(192, 3, padding='same', activation='relu', **he()),
            pool()])
        body = [tf.keras.Sequential([Inception(*c) for c in group])
                for group in arch]
        head = tf.keras.Sequential([layers.GlobalAvgPool2D(),
                                    layers.Dense(num_classes, **he())])
        self.net = tf.keras.Sequential([stem, body[0], pool(), body[1],
                                        pool(), body[2], head])
```

```{.python .input #blocks-stem-body-and-head-2}
%%tab jax
class GoogLeNet(d2l.Classifier):
    def __init__(self, arch=googlenet_arch, lr=0.1, num_steps=4690,
                 num_classes=10, rngs=None):
        super().__init__()
        self.save_hyperparameters(ignore=['rngs'])
        rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
        he = nnx.initializers.variance_scaling(2.0, 'fan_in', 'normal')
        init = dict(kernel_init=he, rngs=rngs)

        def pool(x):  # 3x3 windows, stride 2; 'SAME' would pad unevenly
            return nnx.max_pool(x, window_shape=(3, 3), strides=(2, 2),
                                padding=((1, 1), (1, 1)))

        stem = nnx.Sequential(
            nnx.Conv(1, 64, kernel_size=(7, 7), strides=(2, 2), padding=3,
                     **init), nnx.relu, pool,
            nnx.Conv(64, 64, kernel_size=(1, 1), **init), nnx.relu,
            nnx.Conv(64, 192, kernel_size=(3, 3), padding='SAME', **init),
            nnx.relu, pool)
        body, in_channels = [], 192
        for group in arch:
            blocks = []
            for c1, c2, c3, c4 in group:
                blocks.append(Inception(in_channels, c1, c2, c3, c4, init))
                in_channels = c1 + c2[1] + c3[1] + c4
            body.append(nnx.Sequential(*blocks))
        head = nnx.Sequential(global_avg_pool,
                              nnx.Linear(in_channels, num_classes, **init))
        self.net = nnx.Sequential(stem, body[0], pool, body[1], pool,
                                  body[2], head)
```

With five stride-2 downsampling operations in total, three inside the stem
(the initial $7 \times 7$ convolution plus two max-poolings) and two between
the Inception stages, GoogLeNet shrinks spatial resolution by a factor of 32.
To keep Fashion-MNIST training brisk, we resize inputs to $96 \times 96$, so
the three Inception stages operate at $12 \times 12$, $6 \times 6$, and
$3 \times 3$ while channel depth climbs from 192 after the stem to 480, 832,
and 1024.

```{.python .input #googlenet-googlenet-model-7}
%%tab mxnet, pytorch
GoogLeNet().layer_summary((1, 1, 96, 96))
```

```{.python .input #googlenet-googlenet-model-7}
%%tab tensorflow, jax
GoogLeNet().layer_summary((1, 96, 96, 1))
```

GoogLeNet 是本节迄今最深的架构，最长路径上跨越 22 个参数化层（起始层三个、九个 Inception 块各两个，以及线性头部）。与 NiN 一样，我们以峰值学习率 0.03 训练它，因为 0.1 下偶尔有运行停滞在随机水平。为下面的比较请记住一个实验细节：由于我们在 $96 \times 96$ 而非 $224 \times 224$ 的输入上训练，GoogLeNet 的 600 万参数只需每图 2.76 亿次乘加。

```{.python .input #blocks-stem-body-and-head-3}
GoogLeNet.configure_optimizers = VGG.configure_optimizers
data = d2l.FashionMNIST(batch_size=128, resize=(96, 96))
model = GoogLeNet(lr=0.03, num_steps=10 * len(data.train_dataloader()))
trainer = d2l.Trainer(max_epochs=10, num_gpus=1)
trainer.fit(model, data)
val_acc['GoogLeNet'] = trainer.history['val_acc']
```

10 个周期后，GoogLeNet 以约 91% 的验证准确率收尾，在同样的峰值学习率下追平 AlexNet，训练损失略低（刚低于 0.20），验证损失相当（约 0.25）。

## Comparing the Networks

由于余弦调度把学习率平滑地衰减到零，最终周期的验证准确率在全部四个模型上都是稳定的，让我们可以直接比较：

```{.python .input #blocks-comparing-the-networks}
{name: round(acc[-1], 3) for name, acc in val_acc.items()}  # After 10 epochs
```

:numref:`tab_blocks_scoreboard` 把 LeNet、AlexNet 与本节的全部四个架构放在一起，列出输入分辨率、参数量、每图乘加次数、峰值学习率与 Fashion-MNIST 验证准确率。

:各网络的参数、乘加与 Fashion-MNIST 验证准确率，涵盖 :numref:`sec_lenet`、:numref:`sec_alexnet` 与本节。乘加按训练输入尺寸的每图计。准确率为在给定峰值学习率下训练 10 个周期后、跨重复运行的范围；单个值表示各次运行相差不足半点。LeNet 为恒定学习率下 30 个周期的结果。
:label:`tab_blocks_scoreboard`

| 网络 | 输入 | 参数 | 乘加 | 峰值学习率 | 验证准确率 |
|:--|:--|--:|--:|--:|:--|
| LeNet | $28 \times 28$ | 0.06M | 0.4M | 2.0 | 88–90%（30 个周期） |
| AlexNet | $224 \times 224$ | 46.8M | 938M | 0.03 | 91% |
| VGG，四分之一宽度 | $224 \times 224$ | 43.1M | 512M | 0.1 | 93% |
| VGG，四分之一宽度 | $224 \times 224$ | 43.1M | 512M | 0.03 | 91–92% |
| VGG，四分之一宽度，池化头部 | $224 \times 224$ | 0.6M | 470M | 0.03 | 89–90% |
| NiN | $224 \times 224$ | 3.4M | 798M | 0.03 | 89% |
| GoogLeNet | $96 \times 96$ | 6.0M | 276M | 0.03 | 91% |

从 :numref:`tab_blocks_scoreboard` 中有三条经验尤为突出：

1. **原始算术并不决定准确率：** 四分之一宽度 VGG 用 AlexNet 一半的乘加取得最高准确率，而 NiN 花费的算术与 AlexNet 相近，却低两个点收尾。
2. **瓶颈与起始层下采样大幅削减参数与像素预算：** GoogLeNet 以 $8\times$ 更少的参数（600 万对 4680 万）与 $96 \times 96$ 输入（2.76 亿次乘加；在 $224 \times 224$ 下 GoogLeNet 约执行 15 亿次乘加）追平 AlexNet 的 91%。
3. **全局平均池化在窄主干上以小幅准确率换取海量参数节省：** 把 `VGG` 的稠密头部换成全局平均池化（`PooledVGG`）砍掉 99% 的参数（4310 万 $\to$ 60 万），在 Fashion-MNIST 上代价约 2 个百分点；而在 ImageNet 上，GoogLeNet 更深的主体配池化头部决定性地击败了 1.44 亿参数的 VGG 模型。

还要注意四个网络共同的天花板：没有一个归一化中间激活，没有一个借助辅助头部或分阶段预训练就超过约 22 层，而且当峰值学习率从 0.03 升到 0.1 时，NiN、`PooledVGG` 与 GoogLeNet 都变得不稳定。在 :numref:`sec_batch_norm` 中，我们将直接修复这种尺度脆弱性。

## Summary

在 AlexNet 之后，深度视觉从逐层手工设计转向组合模块化的块。VGG 引入了带填充 $3 \times 3$ 卷积与池化的可重复堆叠，表明小的堆叠卷积核能用更少权重与更多非线性捕获宽感受野，同时把网络拓扑变成数据。NiN 引入 $1 \times 1$ 的逐像素通道混合，并用无参数的全局平均池化取代庞大的稠密分类头部（它握有 AlexNet 与 VGG 中超过 90% 的权重）。GoogLeNet 在干净的 stem--body--head 布局中把多尺度并行分支与 $1 \times 1$ 瓶颈相结合。在共享余弦预热调度下的 Fashion-MNIST 上，四分之一宽度 VGG 在准确率上领先，GoogLeNet 用八分之一的参数追平 AlexNet，而把 VGG 的稠密头部换成全局平均池化能节省 99% 的参数，代价约两个百分点。

## Exercises

1. **VGG-16 from its configuration.** VGG-16 在五个块中堆叠 13 个卷积层，`arch=((2, 64), (2, 128), (3, 256), (3, 512), (3, 512))`，另有三个全连接层（4096、4096、1000 个单元），输入为 $224 \times 224$ RGB 图像。
    1. 手工清点其参数与乘加，分别对卷积主体与全连接头部，并把总数与 :citet:`Simonyan.Zisserman.2014` 报告的 1.38 亿参数核对。
    1. 哪个单层握有最多的参数？哪些层执行最多的乘加？为何若干卷积层持平？

1. [code] **Native resolution.** Fashion-MNIST 图像是 $28 \times 28$ 的，因此上采样到 $224 \times 224$ 只是花费计算而不增加信息。
    1. 在重采样为 $56 \times 56$ 与 $84 \times 84$ 的图像上训练四分之一宽度 `VGG`（`arch=((1, 16), (1, 32), (2, 64), (2, 128), (2, 128))`，`lr=0.1`）。给出每种分辨率下进入稠密头部的特征图空间尺寸，并把验证准确率与每周期耗时与 $224 \times 224$ 的运行比较。
    1. 按现在的写法，`GoogLeNet` 可以接受 $28 \times 28$ 输入，因为每个步幅 2 的步骤都填充以使分辨率减半（向上取整）。计算 $28 \times 28$ 输入下三个 Inception 阶段各自工作的空间分辨率。最后阶段中 $3 \times 3$ 与 $5 \times 5$ 分支计算的是什么？

1. **Where the savings come from.** ● 使用本节的层数与 :numref:`tab_alexnet_cost`：
    1. 对单通道 $224 \times 224$、10 类的 VGG-11、`NiN` 与 `GoogLeNet`，把参数与乘加在卷积层与分类头之间分摊。
    1. 相对 VGG-11，`NiN` 在主体还是头部节省更多参数？`GoogLeNet` 呢？对乘加回答同样的问题，并指出每次节省对应的设计选择。

1. [code] **Single-branch Inception ablation.** ● 构建一个 `GoogLeNet` 变体，其 Inception 块只保留 $3 \times 3$ 分支及其 $1 \times 1$ 缩减：让 $3 \times 3$ 卷积输出与完整四分支块同样多的通道，并选择 $1 \times 1$ 缩减宽度使每个块的参数量与原始相差在 10% 以内。在 $96 \times 96` 的 Fashion-MNIST 上训练两个网络并比较验证准确率。结果对块内混合卷积核尺寸说明了什么？

:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/77)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/78)
:end_tab:

:begin_tab:`tensorflow`
[Discussions](https://d2l.discourse.group/t/277)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/18002)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §7.2]{.kicker}

Blocks, Bottlenecks, and Branches: VGG, NiN, GoogLeNet<br>**可重复的 $3\times 3$ 块 · $1\times 1$ 通道混合 · 全局平均池化 · 多分支 Inception**
:::
:::

::: {.slide title="Two Structural Flaws in AlexNet's Layer-by-Layer Design"}
[动机与设计瓶颈]{.kicker}

::: {.cols .vc}
::: {.col}
- **临时拼凑的层清单：** 逐层挑选 $11 \times 11$、$5 \times 5$、$3 \times 3$ 卷积核，对 20 层以上的网络没有系统性模板。
- **4300 万参数的稠密头部：** 握有 AlexNet 92% 的权重，却只贡献其 5% 的乘加。
- **三种解法：** **VGG**（$3 \times 3$ 块）、**NiN**（$1 \times 1$ 卷积 + 全局平均池化）与 **GoogLeNet**（stem–body–head 布局中的多分支 $1 \times 1$ 瓶颈）。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-blocks-three-solutions
:::
:::
:::

::: {.slide title="Why Stack Narrow 3×3 Convolutions Over Large Kernels?"}
[VGG：每 FLOP 的感受野]{.kicker}

::: {.cols .vc}
::: {.col}
- **匹配的感受野：** 两个 $3 \times 3$ 层跨越 $5 \times 5$；三个 $3 \times 3$ 层跨越 $7 \times 7$（$r = 2k+1$）。
- **更少权重与乘加：** 两个 $3 \times 3$ 用 $18c^2$ 对 $25c^2$（**少 28%**）；三个 $3 \times 3$ 用 $27c^2$ 对 $49c^2$（**少 45%**）。
- **更丰富的非线性：** 插入 $k$ 次而非 1 次 ReLU 激活。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-vgg-rf-efficiency
:::
:::
:::

::: {.slide title="Implementing a Reusable VGG Block" except="tensorflow"}
[VGG：模块化的块代码]{.kicker}

一个 VGG 块重复 `num_convs` 个带填充的 $3\times 3` 卷积（`$p=1`，保持高度与宽度），后接使空间维度减半的 `$2\times 2$ 步幅 2 最大池化：

@vgg-vgg-blocks
:::

::: {.slide title="Implementing a Reusable VGG Block" only="tensorflow"}
[VGG：模块化的块代码]{.kicker}

一个 VGG 块重复 `num_convs` 个带填充的 $3\times 3` 卷积（`padding='same'`，保持高度与宽度），后接使空间维度减半的 `$2\times 2$ 步幅 2 最大池化：

```{.python #blocks-exercises}
def vgg_block(num_convs, num_channels):
    blk = tf.keras.models.Sequential()
    for _ in range(num_convs):
        blk.add(tf.keras.layers.Conv2D(num_channels, kernel_size=3,
                                       padding='same', activation='relu'))
    blk.add(tf.keras.layers.MaxPool2D(pool_size=2, strides=2))
    return blk
```
:::

::: {.slide title="Network Topology as Data: The VGG Family"}
[VGG：参数化的架构]{.kicker}

由于每个 VGG 块由一个 `(num_convs, out_channels)` 元组定义，整个架构家族只需向一个类传入 `arch` 列表即可确定：

::: {.cols .vc}
::: {.col}
- **VGG-11 规格：** `arch = ((1, 64), (1, 128), (2, 256), (2, 512), (2, 512))`（8 个卷积 + 3 个稠密层 = 11 层）。
- **分辨率与宽度不变：** 五个步幅 2 的池化把 $224` 逐级减半到 `$112$ $\to$ $56$ $\to$ $28$ $\to$ $14$ $\to$ $7$，通道翻倍 $64$ $\to$ $128$ $\to$ $256$ $\to$ $512$，使每层计算 $h w c^2$ 在各阶段大致恒定。
- **VGG-16 与 VGG-19：** 只需把 `arch` 改成 `(2, 2, 3, 3, 3)` 或 `(2, 2, 4, 4, 4)` 块，无需改动类的代码。
:::

::: {.col .fig}
![](../img/arch-vgg.svg){.nostretch width=56%}
:::
:::
:::

::: {.slide title="VGG-11 Shapes and the 103M-Parameter Dense Bottleneck" layout="tall-output"}
[VGG: Resource Ledger]{.kicker}

Inspecting VGG-11 on a $224\times 224$ input shows that modularizing the convolutional trunk left the classifier head even more bloated than AlexNet's:

::: {.cols}
::: {.col}
- **Convolutional trunk:** 8 layers hold $9.2\text{M}$ parameters (7%) and execute $7.43\text{G}$ multiply-adds (98% of compute—$8\times$ AlexNet).
- **Flattened dense head:** The final $512 \times 7 \times 7$ map flattens to $25{,}088$ features, making the first dense matrix $25{,}088 \times 4096 = 102.8\text{M}$ weights ($119.6\text{M}$ across all three dense layers, or **93% of VGG-11's 128.8M parameters**).
:::

::: {.col .fig}
@!vgg-vgg-network-2
:::
:::
:::

::: {.slide title="Training Quarter-Width VGG-11 on Fashion-MNIST"}
[VGG: Experimental Evidence]{.kicker}

Halving channel widths fourfold to `(16, 32, 64, 128, 128)` cuts compute to $512\text{M}$ multiply-adds (half of AlexNet) and trains cleanly at peak learning rate $\eta_0 = 0.1$:

::: {.cols .vc}
::: {.col}
- **Accuracy vs. compute:** Quarter-width VGG reaches **$\approx 93\%$** validation accuracy in 10 epochs—2 points ahead of AlexNet at half the arithmetic (and $91\text{--}92\%$ at AlexNet's $\eta_0 = 0.03$).
- **The head problem persists:** Shrinking the trunk cuts convolutional weights to $0.6\text{M}$, yet the dense head ($6272$ $\to$ $4096$ $\to$ $4096$ $\to$ $10$) still holds **$42.5\text{M}$ of the $43.1\text{M}$ parameters (99%)**.
:::

::: {.col .fig}
@!vgg-training
:::
:::
:::

::: {.slide title="NiN: Per-Pixel Channel Mixing with 1×1 Convolutions"}
[Network in Network (NiN)]{.kicker}

::: {.cols .vc}
::: {.col}
@nin-nin-blocks

- **Shared per-pixel MLP:** Follows each $k \times k$ spatial conv with two $1 \times 1$ convs + ReLU across channels at every $(x, y)$.
:::

::: {.col .fig}
@fig:ch07-mcnn-nin-per-pixel-mlp
:::
:::
:::

::: {.slide title="Global Average Pooling Eliminates the 43M-Parameter Head"}
[NiN：无参数的分类头部]{.kicker}

NiN 不把特征图展平成庞大的稠密层，而是把最后的块直接投影到 $K` 个类别通道，并对每个通道做空间平均：

::: {.cols .vc}
::: {.col}
- **零参数的空间聚合：** 最后的 NiN 块为每个类别输出一张 $h \times w$ 特征图（$K=10$），*全局平均池化*计算每张 $5\times 5$ 图的均值，得到 $10$ 个类别 logits：
  $$z_k = \frac{1}{h w} \sum_{x=1}^h \sum_{y=1}^w X_{k, x, y}$$
- **内建的平移不变性：** 对全部 $(x,y)$ 坐标取平均，使类别得分不依赖于物体出现的位置。
- **参数削减 $14\times$：** 总参数从 AlexNet 的 $46.8\text{M}$ 降到 **$3.4\text{M}$**（$798\text{M}$ 次乘加）。
:::

::: {.col .fig}
![](../img/arch-nin.svg){.nostretch width=82%}
:::
:::
:::

::: {.slide title="Critical Pitfall: Never Put a ReLU on Final Logit Maps"}
[NiN：训练与实现陷阱]{.kicker}

当把 `num_classes` 传给最后的 `nin_block` 时，在最后的 $1\times 1$ 卷积之后省去 ReLU 对可训练性至关重要：

::: {.cols .vc}
::: {.col}
- **死类别失效模式：** 如果最后的 $1\times 1$ 层之后接了 ReLU，任何其 $5\times 5$ 空间条目全变为负值的类别通道都会被处处钳为 $0`，恒等地产生 logit `$z_k = 0$ 与梯度 $\partial L / \partial W = 0$——永久杀死该类别。
- **在 Fashion-MNIST 上训练 NiN：** 峰值学习率 $\eta_0 = 0.03` 时，NiN 达到约 `$89\%` 的验证准确率（训练损失约 `$0.30$，10 个周期内轻微欠拟合而未过拟合）。
:::

::: {.col .fig}
@!nin-training
:::
:::
:::

::: {.slide title="Controlled Ablation: Global Average Pooling on VGG"}
[Head Ablation: VGG vs. PooledVGG]{.kicker}

::: {.cols .vc}
::: {.col}
@-nin-training-2
:::

::: {.col .fig}
@fig:ch07-mcnn-vgg-vs-pooled-vgg
:::
:::
:::

::: {.slide title="Controlled Ablation: Global Average Pooling on VGG (cont.)"}
[Head Ablation: VGG vs. PooledVGG]{.kicker}

Training the dense-headed `VGG` at peak rate 0.03:

@!nin-training-3[out=1]
:::

::: {.slide title="Controlled Ablation: Global Average Pooling on VGG (result)"}
[Head Ablation: VGG vs. PooledVGG]{.kicker}

Training `PooledVGG` at the same rate, then both final validation accuracies:

@!nin-training-3[out=2-]
:::

::: {.slide title="GoogLeNet: Multi-Scale Parallel Branches and Bottlenecks"}
[GoogLeNet 与 Inception 块]{.kicker}

自然图像中的物体出现在差异巨大的空间尺度上。GoogLeNet 的 *Inception 块*不为每层押注单一卷积核尺寸，而是并行运行四条分支并沿通道轴拼接其输出：

::: {.cols .vc}
::: {.col}
- **四条并行的空间尺度：**
  1. $1\times 1$ 卷积（$c_1$ 通道）：逐像素的通道特征。
  2. $1\times 1$ 缩减 $\to$ $3\times 3$ 卷积（$c_{2,1} \to c_{2,2}$ 通道）。
  3. $1\times 1$ 缩减 $\to$ $5\times 5$ 卷积（$c_{3,1} \to c_{3,2}$ 通道）。
  4. $3\times 3$ 步幅 1 最大池化 $\to$ $1\times 1$ 卷积（$c_4$ 通道）。
- **$1\times 1$ 降维瓶颈：** 在昂贵的 $3\times 3$ 与 $5\times 5$ 滤波器之前，把输入通道 $c_{\textrm{i}}$ 压缩到狭窄的中间子空间。
:::

::: {.col .fig}
![](../img/arch-inception-block.svg){.nostretch width=88%}
:::
:::
:::

::: {.slide title="Implementing the Four-Branch Inception Block"}
[GoogLeNet: Block Code]{.kicker}

"Same" padding keeps all four branch outputs the same size for channel concatenation:

@googlenet-inception-blocks
:::

::: {.slide title="Why 1×1 Bottlenecks Cut Spatial Filter Cost Tenfold"}
[GoogLeNet：瓶颈算术]{.kicker}

::: {.cols .vc}
::: {.col}
- **直接的 $5 \times 5$ 分支（$192 \to 32$）：** 耗费 $25 \cdot 192 \cdot 32 = 153{,}600$ 个权重（$28 \times 28$ 下 $120.4\textrm{M}$ 次乘加）。
- **带 $1 \times 1$ 瓶颈（$192 \to 16 \to 32$）：** 耗费 $3{,}072 + 12{,}800 = 15{,}872$ 个权重（$12.4\textrm{M}$ 次乘加）——参数与计算都**削减 $9.7\times$**。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-inception-bottleneck-math
:::
:::
:::

::: {.slide title="The Stem–Body–Head Macro Blueprint"}
[GoogLeNet: Macro Architecture]{.kicker}

GoogLeNet established the three-part macro template inherited by ResNet, MobileNet, ConvNeXt, and RegNet:

::: {.cols}
::: {.col}
- **Rapidly downsampling stem:** A $7\times 7$ stride-2 conv, stride-2 max-pool, $1\times 1$ conv, $3\times 3$ conv, and second stride-2 max-pool reduce spatial resolution $8\times$ while expanding to 192 channels.
- **Three-stage Inception body:** Stacks 2, 5, and 2 Inception blocks separated by stride-2 max-pooling ($192$ $\to$ $480$ $\to$ $832$ $\to$ $1024$ channels across 22 total weight layers).
- **Global average pooling head:** Averages the $1024$ final channels into a 1024-vector feeding one $1024 \to 10$ linear layer.
:::

::: {.col .fig}
@!googlenet-googlenet-model-7
:::
:::
:::

::: {.slide title="Training GoogLeNet and Comparing All Five Architectures"}
[Empirical Comparison]{.kicker}

Trained on $96\times 96$ Fashion-MNIST at $\eta_0 = 0.03$, GoogLeNet matches AlexNet's 91% validation accuracy with $8\times$ fewer parameters ($6.0\text{M}$ vs. $46.8\text{M}$):

::: {.cols .vc}
::: {.col}
| Model | Input | Params | MACs | Peak $\eta_0$ | Val Acc |
|:--|:--|--:|--:|--:|--:|
| LeNet (30 ep) | $28^2$ | 0.06M | 0.4M | 2.0 | 88–90% |
| AlexNet | $224^2$ | 46.8M | 938M | 0.03 | 91% |
| Quarter-VGG | $224^2$ | 43.1M | 512M | 0.1 / 0.03 | 93% / 91–92% |
| PooledVGG | $224^2$ | 0.6M | 470M | 0.03 | 89–90% |
| NiN | $224^2$ | 3.4M | 798M | 0.03 | 89% |
| GoogLeNet | $96^2$ | 6.0M | 276M | 0.03 | 91% |
:::

::: {.col .fig}
@!blocks-stem-body-and-head-3
:::
:::
:::

::: {.slide title="Concept Check: Block Design & Bottleneck Arithmetic"}
[Concept Check]{.kicker}

Test your understanding of blocks, bottlenecks, and pooling heads:

1. **Stacked $3\times 3$ vs. $7\times 7$:** A stage operates at $c = 256$ channels. How many parameters does a stack of three $3\times 3$ convolutions require compared with a single $7\times 7$ convolution (ignoring biases), and what receptive field do both span?
2. **Inception $3\times 3$ bottleneck:** In GoogLeNet's first Inception block ($c_{\textrm{i}} = 192$), branch 2 reduces $192 \to 96$ with a $1\times 1$ conv before a $3\times 3$ conv emitting $128$ channels. By what factor does the $1\times 1$ reduction shrink the branch's weight count compared with a direct $192 \to 128$ $3\times 3$ conv?

::: {.d2l-note .fragment .fade-up}
**Answers:**

1. Both span a **$7\times 7$ receptive field**. Three $3\times 3$ layers use $3 \cdot 9 \cdot 256^2 = 1{,}769{,}472$ weights versus $49 \cdot 256^2 = 3{,}211{,}264$ for one $7\times 7$ layer—saving $1.44\text{M}$ weights ($45\%$) while adding two extra ReLU nonlinearities.
2. Direct $3\times 3$: $9 \cdot 192 \cdot 128 = 221{,}184$ weights. With the $1\times 1$ bottleneck: $192 \cdot 96 + 9 \cdot 96 \cdot 128 = 18{,}432 + 110{,}592 = 129{,}024$ weights (a **$1.71\times$ reduction**).
:::
:::

::: {.slide title="Summary: Key Takeaways from VGG, NiN, and GoogLeNet"}
[Summary]{.kicker}

::: {.cols .vc}
::: {.col}
- **VGG ($3 \times 3$ blocks):** Parameterizes network topology via `(num_convs, c)` stage tuples.
- **NiN ($1 \times 1$ + GAP):** Mixes channels per pixel and eliminates $>90\%$ of weights by replacing dense heads with Global Average Pooling.
- **GoogLeNet (Stem–Body–Head):** Multi-scale Inception branches with $1 \times 1$ bottlenecks inside the universal 3-part backbone layout.
:::

::: {.col .fig .big}
@fig:ch07-mcnn-stem-body-head-template
:::
:::
:::

