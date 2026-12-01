```{.python .input  n=1}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# AlexNet and Learned Image Representations
:label:`sec_alexnet`

在 :numref:`sec_lenet` 中，LeNet 的流水线——从卷积滤波器到最终分类器——都从原始像素出发端到端地训练。然而在 LeCun 1989 年的结果之后的二十年间，主流计算机视觉把特征提取与分类分离开来：SIFT :cite:`Lowe.2004`、SURF :cite:`Bay.Tuytelaars.Van-Gool.2006`、HOG :cite:`Dalal.Triggs.2005` 以及视觉词袋 :cite:`Sivic.Zisserman.2003` 等手工设计的描述子把像素映射成固定的特征向量，再喂给线性或核分类器。由于训练损失只更新分类器而从不更新特征，进步依赖于人类特征工程。

分水岭出现在 2012 年的 ImageNet 竞赛（1,000 个物体类别，以 *top-5 错误率*——真实标签不在模型前五个预测中的验证图像比例——评估）。*AlexNet* :cite:`Krizhevsky.Sutskever.Hinton.2012` 在原始像素上端到端地训练了一个八层卷积网络。它的参赛作品——七个这样的网络的集成——一步把 top-5 错误率从 26.2%（最好的手工流水线）砍到 15.3%，而单个网络也已达到约 18%。在架构上，AlexNet 就是放大版的 LeNet，因此它的突然胜利直接指向 2012 年汇聚的三种催化剂：百万级图像的带标注数据集（ImageNet）、快到能在数天而非数月内训练数千万权重的 GPU，以及使深度网络可训练且抗记忆化的关键建模实践（ReLU 激活、dropout 与数据增强）。

```{.python .input #alexnet-deep-convolutional-neural-networks-alexnet  n=2}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #alexnet-deep-convolutional-neural-networks-alexnet  n=3}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #alexnet-deep-convolutional-neural-networks-alexnet  n=4}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #alexnet-deep-convolutional-neural-networks-alexnet}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## Learned Features, Data, and Hardware

反向传播在 ImageNet 上发现了手工描述子错过了什么？:numref:`fig_filters` 展示了 AlexNet 第一个卷积层学到的 96 个 $11 \times 11$ 卷积核：定向边缘与频率检测器，以及颜色对立的色块——它们纯粹通过最小化分类损失而得，并被更深的层组合成纹理、部件与物体类别。

![AlexNet 第一个卷积层在 ImageNet上学到的 96 个卷积核。复现经 :citet:`Krizhevsky.Sutskever.Hinton.2012` 授权。](../img/filters.png)
:width:`400px`
:label:`fig_filters`

### Data and Hardware

带 6000 万参数的模型很快就会记住 PASCAL VOC（约 $10^4$ 张图像）这类小型基准。2012 年的 ImageNet 训练划分 :cite:`Deng.Dong.Socher.ea.2009,russakovsky2015imagenet` 提供了横跨 1,000 个类别的 120 万张带标注照片，而 AlexNet 通过数据增广放大有效样本多样性——从 $256 \times 256$ 图像中抽取随机的 $224 \times 224$ 裁剪与水平反射（每张照片最多 $32 \cdot 32 \cdot 2 = 2{,}048$ 个视图）。

硬件供应了突破的另一半。把一个滤波器卷过每个空间位置与通道会执行数百万次独立的乘加——这正是图形处理器（GPU）为跨数百个并行核心、连接高带宽内存而生的那类工作负载。用于 AlexNet 的两块 NVIDIA GTX 580 各提供约 1.6 TFLOPS 与 192 GB/s 的内存带宽，而同时代的四核 CPU 只有约 0.2 TFLOPS 与 20 GB/s。AlexNet 在一张 $224 \times 224$ RGB 图像上的一次前向传播耗费约 $10^9$ 次乘加；把一次反向传播算作前向的两倍、每次乘加算 2 个 FLOP，则在 120 万张图像上跑 90 个周期需要

$$10^9 \cdot 3 \cdot 2 \cdot 1.2 \times 10^6 \cdot 90 \approx 6.5 \times 10^{17} \text{ FLOPs}$$

——用 Krizhevsky 的定制 CUDA 内核（[cuda-convnet](https://code.google.com/archive/p/cuda-convnet/)）在两块 GTX 580 上需要五到六天，而在 CPU 上则远超一个月。

## The AlexNet Architecture

:numref:`fig_alexnet` 把 LeNet（:numref:`sec_lenet`）与下文我们在 Fashion-MNIST 上训练的 AlexNet 变体并排比较。二者遵循同一高层设计——一摞卷积阶段馈入稠密分类头——但 AlexNet 把每个维度都放大，并现代化了三个关键组件：激活函数、池化与正则化。

![:numref:`sec_lenet` 中构建的 LeNet（左）与本节构建的 AlexNet（右），都面向单通道 Fashion-MNIST 图像与十个类别；输入在底部。AlexNet更深更宽，使用 ReLU 激活与最大池化，并用 dropout 正则化其稠密层。](../img/arch-alexnet.svg)
:label:`fig_alexnet`

### Depth, Width, ReLU, and Dropout

AlexNet 把 LeNet 从五个参数化层扩展到八层——五个卷积层与三个稠密层（:numref:`fig_alexnet`）。由于 $224 \times 224$ 的输入比 $28 \times 28` 的缩略图宽八倍，第 1 层使用步幅为 4 的 `$11 \times 11` 卷积核，第 2 层使用 `$5 \times 5` 卷积核，第 3--5 层使用 `$3 \times 3` 卷积核，并在第 1、2、5 个卷积之后配以重叠的 `$3 \times 3$ 步幅 2 最大池化。通道宽度从 96 增长到 384（LeNet 为 6 和 16），两个隐藏稠密层各自加宽到 4096 个单元（LeNet 为 120 和 84）。我们的实现省去了 2012 年的两个历史产物：把层拆分到两块 3 GB GPU 上，以及局部响应归一化（已被 :numref:`sec_batch_norm` 的批归一化取代）。

三个建模选择使这个更大的网络有效。前两个是 AlexNet 自己的；第三个是我们在其基础上的更新：

1. **ReLU 激活：** 用 $\textrm{ReLU}(x) = \max(x, 0)$ 取代饱和的 sigmoid（其导数 $\le 1/4`，使深层梯度衰减 `$4^{-K}$ 倍），让活跃单元上的导数保持为 1，以快六倍的速度达到 25% 的 CIFAR-10 训练错误率 :cite:`Krizhevsky.Sutskever.Hinton.2012`。
2. **Dropout：** 在两个 4096 单元的稠密层之后应用 dropout（$p = 0.5$，:numref:`sec_dropout`），防止分类头记住训练集。
3. **He 初始化：** AlexNet 的权重抽自固定标准差 0.01 的高斯分布。我们改用三年后 :citet:`He.Zhang.Ren.ea.2015` 为 ReLU 网络推导的初始化。由于 ReLU 会把约一半输入置零，我们从 $\mathcal{N}(0, 2/n_{\textrm{in}})$ 中抽取权重（:numref:`subsec_he_init`，对卷积 $n_{\textrm{in}} = c_{\textrm{i}} k^2$），并把偏置初始化为零。

:begin_tab:`mxnet`
`init.MSRAPrelu('in', 0)` draws normal weights with variance
$2/n_\textrm{in}$, He initialization for a ReLU (a PReLU with slope 0).
The network is a `HybridSequential`, and `hybridize()` compiles it into a
single graph.
:end_tab:

:begin_tab:`pytorch`
The lazy layers have no weights until the first minibatch fixes their shapes.
As for LeNet, the `Trainer` then calls the model's `weight_init` on every
layer.
:end_tab:

:begin_tab:`tensorflow`
Every layer receives its own initializer, since an unseeded Keras initializer
returns the same values on every call.
:end_tab:

:begin_tab:`jax`
NNX layers draw their weights in the constructor, so every layer receives the
initializer.
:end_tab:

```{.python .input #alexnet-capacity-control-and-preprocessing-1  n=5}
%%tab mxnet
class AlexNet(d2l.Classifier):
    def __init__(self, lr=0.1, num_steps=4690, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.HybridSequential()
        self.net.add(
            nn.Conv2D(96, kernel_size=11, strides=4, activation='relu'),
            nn.MaxPool2D(pool_size=3, strides=2),
            nn.Conv2D(256, kernel_size=5, padding=2, activation='relu'),
            nn.MaxPool2D(pool_size=3, strides=2),
            nn.Conv2D(384, kernel_size=3, padding=1, activation='relu'),
            nn.Conv2D(384, kernel_size=3, padding=1, activation='relu'),
            nn.Conv2D(256, kernel_size=3, padding=1, activation='relu'),
            nn.MaxPool2D(pool_size=3, strides=2),
            nn.Dense(4096, activation='relu'), nn.Dropout(0.5),
            nn.Dense(4096, activation='relu'), nn.Dropout(0.5),
            nn.Dense(num_classes))
        self.net.initialize(init.MSRAPrelu('in', 0))
        self.net.hybridize()  # Compile the network into one graph
```

```{.python .input #alexnet-capacity-control-and-preprocessing-1  n=5}
%%tab pytorch
class AlexNet(d2l.Classifier):
    def __init__(self, lr=0.1, num_steps=4690, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.Sequential(
            nn.LazyConv2d(96, kernel_size=11, stride=4), nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.LazyConv2d(256, kernel_size=5, padding=2), nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.LazyConv2d(384, kernel_size=3, padding=1), nn.ReLU(),
            nn.LazyConv2d(384, kernel_size=3, padding=1), nn.ReLU(),
            nn.LazyConv2d(256, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2), nn.Flatten(),
            nn.LazyLinear(4096), nn.ReLU(), nn.Dropout(p=0.5),
            nn.LazyLinear(4096), nn.ReLU(), nn.Dropout(p=0.5),
            nn.LazyLinear(num_classes))

    def weight_init(self, module):
        # The Trainer calls this after the first minibatch fixed the shapes
        if type(module) in (nn.Linear, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
            nn.init.zeros_(module.bias)
```

```{.python .input #alexnet-capacity-control-and-preprocessing-1  n=5}
%%tab tensorflow
class AlexNet(d2l.Classifier):
    def __init__(self, lr=0.1, num_steps=4690, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        layers = tf.keras.layers

        def he():  # A new He-normal initializer for each layer
            init = tf.keras.initializers.VarianceScaling(
                2.0, 'fan_in', 'untruncated_normal')
            return dict(kernel_initializer=init)

        self.net = tf.keras.models.Sequential([
            layers.Conv2D(96, kernel_size=11, strides=4, activation='relu',
                          **he()),
            layers.MaxPool2D(pool_size=3, strides=2),
            layers.Conv2D(256, kernel_size=5, padding='same',
                          activation='relu', **he()),
            layers.MaxPool2D(pool_size=3, strides=2),
            layers.Conv2D(384, kernel_size=3, padding='same',
                          activation='relu', **he()),
            layers.Conv2D(384, kernel_size=3, padding='same',
                          activation='relu', **he()),
            layers.Conv2D(256, kernel_size=3, padding='same',
                          activation='relu', **he()),
            layers.MaxPool2D(pool_size=3, strides=2), layers.Flatten(),
            layers.Dense(4096, activation='relu', **he()), layers.Dropout(0.5),
            layers.Dense(4096, activation='relu', **he()), layers.Dropout(0.5),
            layers.Dense(num_classes, **he())])
```

```{.python .input #alexnet-capacity-control-and-preprocessing-1}
%%tab jax
class AlexNet(d2l.Classifier):
    def __init__(self, lr=0.1, num_steps=4690, num_classes=10,
                 rngs=None):
        super().__init__()
        self.save_hyperparameters(ignore=['rngs'])
        rngs = (nnx.Rngs(params=d2l.get_key(), dropout=d2l.get_key())
                if rngs is None else rngs)
        he = nnx.initializers.variance_scaling(2.0, 'fan_in', 'normal')
        init = dict(kernel_init=he, rngs=rngs)

        def max_pool(x):  # 3x3 windows, stride 2
            return nnx.max_pool(x, window_shape=(3, 3), strides=(2, 2))

        def flatten(x):  # One vector per example
            return x.reshape((x.shape[0], -1))

        self.net = nnx.Sequential(
            nnx.Conv(1, 96, kernel_size=(11, 11), strides=4, padding='VALID',
                     **init), nnx.relu, max_pool,
            nnx.Conv(96, 256, kernel_size=(5, 5), **init), nnx.relu,
            max_pool,
            nnx.Conv(256, 384, kernel_size=(3, 3), **init), nnx.relu,
            nnx.Conv(384, 384, kernel_size=(3, 3), **init), nnx.relu,
            nnx.Conv(384, 256, kernel_size=(3, 3), **init), nnx.relu,
            max_pool,
            flatten,  # 5 x 5 x 256 values per image
            nnx.Linear(5 * 5 * 256, 4096, **init), nnx.relu,
            nnx.Dropout(0.5, rngs=rngs),
            nnx.Linear(4096, 4096, **init), nnx.relu,
            nnx.Dropout(0.5, rngs=rngs),
            nnx.Linear(4096, num_classes, **init))
```

To verify that our code matches :numref:`fig_alexnet`, we feed a single-channel
$224 \times 224$ dummy image through `layer_summary` and inspect each output
tensor shape.

```{.python .input #alexnet-capacity-control-and-preprocessing-2  n=6}
%%tab mxnet, pytorch
AlexNet().layer_summary((1, 1, 224, 224))
```

```{.python .input #alexnet-capacity-control-and-preprocessing-2  n=7}
%%tab tensorflow, jax
AlexNet().layer_summary((1, 224, 224, 1))
```

Every dimension matches the formulas of :numref:`sec_padding`. The initial
stride-4 convolution maps 224 to $\lfloor (224 - 11)/4 \rfloor + 1 = 54$, and
each overlapping $3 \times 3$ max-pooling layer with stride 2 maps $n$ to
$\lfloor (n - 3)/2 \rfloor + 1$ ($54 \to 26 \to 12 \to 5$). Because the
intermediate padded convolutions preserve spatial dimensions, the final
convolutional stage flattens into a $256 \times 5 \times 5 = 6400$-element
vector for the dense classifier head.

### Parameters and Multiply-Adds

With the layer shapes confirmed, we can tally parameters and arithmetic cost
just as we did for LeNet (:numref:`sec_lenet`): a convolutional layer reuses
each of its $c_\textrm{i} c_\textrm{o} k^2$ weights at every spatial output
position, whereas a fully connected layer multiplies each weight once per
example. :numref:`tab_alexnet_cost` summarizes the results for our
single-channel, ten-class AlexNet.

:AlexNet 各层每示例的参数与乘加次数，针对单通道 $224 \times 224$ 图像与十个类别。池化、激活与 dropout 层没有参数。
:label:`tab_alexnet_cost`

| layer | output | parameters | multiply-adds |
|:--|:--|--:|--:|
| $11\times11$ 卷积，1 到 96，步幅 4 | 96@54×54 | $11{,}712$ | $33.9$M |
| $5\times5$ 卷积，96 到 256 | 256@26×26 | $614{,}656$ | $415.3$M |
| $3\times3$ 卷积，256 到 384 | 384@12×12 | $885{,}120$ | $127.4$M |
| $3\times3$ 卷积，384 到 384 | 384@12×12 | $1{,}327{,}488$ | $191.1$M |
| $3\times3$ 卷积，384 到 256 | 256@12×12 | $884{,}992$ | $127.4$M |
| 全连接，6400 到 4096 | 4096 | $26{,}218{,}496$ | $26.2$M |
| 全连接，4096 到 4096 | 4096 | $16{,}781{,}312$ | $16.8$M |
| 全连接，4096 到 10 | 10 | $40{,}970$ | $0.04$M |
| 合计 | | $46{,}764{,}746$ | $938.1$M |

参数与计算的分配比 LeNet 中更加失衡。五个卷积层只占 AlexNet 4700 万参数的 8%，却执行其 95% 的乘加。与此同时，三个全连接层消耗 92% 的参数（32 位浮点下约 170 MB），却只执行 5% 的算术。与 LeNet 的 61,706 个参数和每图 416,520 次乘加相比，AlexNet 把参数放大约 $760\times$，算术放大约 $2{,}250\times$。在 ImageNet 上（3 个 RGB 通道与 1000 个类别），完整模型达到约 6000 万参数，仍然高度集中于同样的稠密层。

## Training on Fashion-MNIST

在 ImageNet 上训练 AlexNet 在现代 GPU 上需要数小时，而且需要约 150 GB 的数据集与快速的输入流水线来喂饱 GPU。因此我们在 Fashion-MNIST 上训练它，以保持实验的交互性。由于 Fashion-MNIST 原生的 $28 \times 28$ 图像太小，经不起 $11 \times 11` 步幅 4 的第一层与三个池化阶段，我们经由 `d2l.FashionMNIST` 的 `resize` 参数把它们上采样到 `$224 \times 224`。在实际应用中，64 倍的上采样在放大计算的同时不增加任何视觉信息；这里我们接受这一开销，纯粹是为了能够不加修改地运行 AlexNet 架构。

我们用小批次 SGD 训练 10 个周期（LeNet 30 个的三分之一），批次大小为 128。多亏 ReLU 激活，梯度流动不再受 sigmoid 衰减，因此远小于 LeNet 的 2.0 的学习率即可顺利工作。

### Learning-Rate Schedule

固定学习率在训练的两端都很少是最优的。训练早期权重还是随机的，过于激进的步长会破坏优化的稳定性；临近结束时，大步长会让参数围绕极小值弹跳而无法安顿下来。AlexNet 的原作者手工处理衰减：每当验证错误率停滞就把学习率除以 10。我们改为采用一个平滑、无需看管的调度——它已成为现代标准，并且本章余下部分复用这同一调度，以便干净地比较所有模型。具体而言，线性*预热*（warmup）在前 $t_\textrm{w}$ 步内把学习率从 0 提升到峰值 $\eta_0`，随后以半余弦衰减到在最后一步 `$T$ 处为 0：

$$
\eta_t = \frac{\eta_0}{2} \left(1 + \cos \frac{\pi (t - t_{\textrm{w}})}{T - t_{\textrm{w}}}\right)
\quad \textrm{for } t \geq t_{\textrm{w}}.
$$
:eqlabel:`eq_cosine_warmup`

在 $t = t_\textrm{w}$ 处，余弦项等于 1，$\eta_t = \eta_0$；衰减进行到一半时它降到 $\eta_0/2$；在 $t = T` 处到达 0。温和的预热让我们得以使用从第 1 步起就直接用会不安全的最高的学习率。这里我们以峰值学习率 `$\eta_0 = 0.03` 训练 AlexNet（:numref:`sec_blocks` 中的每个架构同样使用它能可靠训练的最高峰值学习率）。下面，`cosine_warmup` 在第 `$t$ 步计算乘法调度因子；我们把它存入 `d2l` 以便全章复用，并在 :numref:`sec_scheduler` 中系统研究学习率调度。:numref:`fig_cosine_warmup` 展示了该调度的形状。

![The learning-rate schedule used throughout this chapter. A linear warmup raises the rate from 0 to its peak $\eta_0$ over the first $t_\textrm{w}$ steps, here a tenth of training. The half-cosine of :eqref:`eq_cosine_warmup` then lowers it to 0 at the final step $T$, passing $\eta_0/2$ halfway through the decay.](../img/arch-cosine-warmup.svg)
:label:`fig_cosine_warmup`

```{.python .input #alexnet-training-on-fashion-mnist-1}
%%tab mxnet, pytorch
def cosine_warmup(t, num_steps, warmup_steps):  #@save
    """Learning-rate factor: linear warmup from 0, then a half-cosine to 0."""
    if t < warmup_steps:
        return t / warmup_steps
    progress = min((t - warmup_steps) / (num_steps - warmup_steps), 1)
    return 0.5 * (1 + math.cos(math.pi * progress))
```

```{.python .input #alexnet-training-on-fashion-mnist-1}
%%tab tensorflow
def cosine_warmup(t, num_steps, warmup_steps):  #@save
    """Learning-rate factor: linear warmup from 0, then a half-cosine to 0."""
    t = tf.cast(t, tf.float32)  # Also works on the step counter of a graph
    warmup = tf.where(t < warmup_steps, t / warmup_steps, 1.0)
    progress = tf.clip_by_value(
        (t - warmup_steps) / (num_steps - warmup_steps), 0.0, 1.0)
    return warmup * 0.5 * (1 + tf.cos(math.pi * progress))
```

```{.python .input #alexnet-training-on-fashion-mnist-1}
%%tab jax
def cosine_warmup(t, num_steps, warmup_steps):  #@save
    """Learning-rate factor: linear warmup from 0, then a half-cosine to 0."""
    t = jnp.asarray(t, jnp.float32)  # Arguments may be traced arrays
    warmup = jnp.where(t < warmup_steps, t / warmup_steps, 1.0)
    progress = jnp.clip((t - warmup_steps) / (num_steps - warmup_steps), 0, 1)
    return warmup * 0.5 * (1 + jnp.cos(jnp.pi * progress))
```

`AlexNet` updates this schedule after every minibatch: `num_steps` specifies
the total step count $T$ across the run, and warmup spans the first tenth of
training (one epoch out of ten).

```{.python .input #alexnet-training-on-fashion-mnist-2}
%%tab mxnet
@d2l.add_to_class(AlexNet)
def configure_optimizers(self):
    schedule = lambda t: self.lr * cosine_warmup(  # MXNet counts from 1
        t - 1, self.num_steps, self.num_steps // 10)
    return gluon.Trainer(self.collect_params(), 'sgd', {
        'learning_rate': None, 'lr_scheduler': schedule})
```

```{.python .input #alexnet-training-on-fashion-mnist-2}
%%tab pytorch
@d2l.add_to_class(AlexNet)
def configure_optimizers(self):
    optim = torch.optim.SGD(self.parameters(), lr=self.lr)
    schedule = torch.optim.lr_scheduler.LambdaLR(optim, lambda t: (
        cosine_warmup(t, self.num_steps, self.num_steps // 10)))
    return optim, schedule  # The Trainer steps it after every minibatch
```

```{.python .input #alexnet-training-on-fashion-mnist-2}
%%tab tensorflow
@d2l.add_to_class(AlexNet)
def configure_optimizers(self):
    schedule = lambda: self.lr * cosine_warmup(
        optim.iterations, self.num_steps, self.num_steps // 10)
    optim = tf.keras.optimizers.SGD(schedule)
    return optim
```

```{.python .input #alexnet-training-on-fashion-mnist-2}
%%tab jax
@d2l.add_to_class(AlexNet)
def configure_optimizers(self):
    return optax.sgd(lambda t: self.lr * cosine_warmup(
        t, self.num_steps, self.num_steps // 10))
```

### Comparison with LeNet

在运行训练循环之前，先校准期望是有帮助的。Fashion-MNIST 既没有让 AlexNet 的 4700 万参数施展的数据规模，也没有相应的视觉复杂度，因此我们应当预期相对 LeNet 只有适度的准确率提升——这里的意义在于验证实现、检查其计算概况，并考察第一层学到了什么。为了让这种考察成为可能，我们在训练开始前对最初的 96 个第一层卷积核做快照，以便精确度量优化如何修改它们。

```{.python .input #alexnet-comparison-with-lenet-1}
%%tab mxnet
def first_kernels(model):
    """The 96 kernels of 11 x 11 weights of the first layer, as NumPy."""
    return d2l.numpy(model.net[0].weight.data())[:, 0]

data = d2l.FashionMNIST(batch_size=128, resize=(224, 224))
model = AlexNet(lr=0.03, num_steps=10 * len(data.train_dataloader()))
model(next(iter(data.train_dataloader()))[0][:1])  # Create the weights now
K0 = first_kernels(model)
```

```{.python .input #alexnet-comparison-with-lenet-1}
%%tab pytorch
def first_kernels(model):
    """The 96 kernels of 11 x 11 weights of the first layer, as NumPy."""
    return d2l.numpy(model.net[0].weight)[:, 0]

data = d2l.FashionMNIST(batch_size=128, resize=(224, 224))
model = AlexNet(lr=0.03, num_steps=10 * len(data.train_dataloader()))
model.apply_init([next(iter(data.train_dataloader()))[0][:1]],
                 model.weight_init)  # Create the weights now
K0 = first_kernels(model)
```

```{.python .input #alexnet-comparison-with-lenet-1}
%%tab tensorflow
def first_kernels(model):
    """The 96 kernels of 11 x 11 weights of the first layer, as NumPy."""
    kernel = d2l.numpy(model.net.layers[0].kernel)  # (11, 11, 1, 96)
    return kernel[:, :, 0].transpose(2, 0, 1)

data = d2l.FashionMNIST(batch_size=128, resize=(224, 224))
model = AlexNet(lr=0.03, num_steps=10 * len(data.train_dataloader()))
model(next(iter(data.train_dataloader()))[0][:1])  # Create the weights now
K0 = first_kernels(model)
```

```{.python .input #alexnet-comparison-with-lenet-1}
%%tab jax
def first_kernels(model):
    """The 96 kernels of 11 x 11 weights of the first layer, as NumPy."""
    kernel = d2l.numpy(model.net.layers[0].kernel[...])  # (11, 11, 1, 96)
    return kernel[:, :, 0].transpose(2, 0, 1)

data = d2l.FashionMNIST(batch_size=128, resize=(224, 224))
model = AlexNet(lr=0.03, num_steps=10 * len(data.train_dataloader()))
K0 = first_kernels(model)
```

把最初的 $11 \times 11$ 卷积核记录在 `K0` 中之后，我们现在在重采样后的 Fashion-MNIST 数据集 `data` 上拟合 `AlexNet` 共 10 个周期。

```{.python .input #alexnet-training  n=8}
trainer = d2l.Trainer(max_epochs=10, num_gpus=1)
trainer.fit(model, data)
```

10 个周期后，AlexNet 达到约 91% 的验证准确率，训练损失接近 0.22，验证损失接近 0.25。由于余弦调度在最后几个周期把学习率退火到零，准确率在结尾的波动不足一个百分点，使最后一个周期能可靠地概括整个运行。与 LeNet 30 个周期后的约 88--90% 相比，AlexNet 用三分之一的周期数领先一两个百分点，代价是每图约 $2{,}250\times$ 的算术——而且即便这点增益，也与其说来自更大的容量，不如说同样来自它的 ReLU 激活、He 初始化与学习率调度。

### The Learned First Layer

LeNet 的 $5 \times 5$ 卷积核太小，难以用肉眼解读（:numref:`sec_lenet`），而 AlexNet 的 96 个 $11 \times 11$ 卷积核则大到可以直接当作小图像来解读，正如我们在 :numref:`fig_filters` 的 ImageNet 上看到的。为了看清我们的模型在 Fashion-MNIST 上学到了什么，我们用训练好的第一层卷积核减去初始随机权重 `K0`，并把每个权重差画在各自的灰度范围上。

```{.python .input #alexnet-what-the-first-layer-learned-1}
change = first_kernels(model) - K0
d2l.show_images(change, 6, 16, scale=0.6, cmap='gray')
print(f'mean size of the change: {np.abs(change).mean() / np.abs(K0).mean():.3f}'
      ' of the mean size of the initial weights')
```

Ten epochs shift the first-layer weights by only about 4% of their initial
magnitude, so plotting the raw trained kernels would still look mostly like
initial random noise. The *weight updates* themselves, however, are distinctly
structured: smooth brightness gradients and broad oriented bars—low-frequency
counterparts of the crisp ImageNet edge filters in :numref:`fig_filters`. Both
missing ingredients (fine high-frequency edges and color blobs) follow
directly from the input data: our images are grayscale, and eightfold
upsampling leaves no genuine detail finer than roughly eight pixels, which an
$11 \times 11$ kernel perceives as a gentle gradient. In short, the first
layer adapts faithfully to the spatial statistics of its dataset.

10 个周期只把第一层权重挪动了其初始幅值的大约 4%，因此直接画训练后的卷积核看起来多半仍是初始的随机噪声。但*权重更新量*本身结构分明：平滑的亮度梯度和宽阔的定向条带——它们是 :numref:`fig_filters` 中清晰的 ImageNet 边缘滤波器的低频对应物。缺失的两样东西（精细的高频边缘与颜色色块）都直接源于输入数据：我们的图像是灰度的，而且八倍上采样之后不存在比约八个像素更细的真实细节，$11 \times 11$ 卷积核只能把它感知为平缓的梯度。简言之，第一层忠实地适应了其数据集的空间统计特性。

最后，回想 :numref:`tab_alexnet_cost`：AlexNet 92% 的参数位于其庞大的全连接头部中——它贡献的算术很少，却需要重度 dropout 来抑制记忆。下一节中，我们将追问如何用可复用的块系统性地构建深层架构——以及那个巨大的稠密头部究竟是否必要。

## Summary

端到端学习的视觉表示在 2012 年三个因素汇聚时超越了手工特征流水线：大规模带标注数据集（ImageNet）、能在数天内训练数千万参数的大规模并行 GPU，以及现代训练组件（ReLU 激活、dropout 与数据增强）。用这些工具放大 LeNet 的基本模板后，AlexNet 的参赛作品把 ImageNet top-5 错误率从 26.2% 砍到 15.3%。清点其各层揭示出显著的不对称性：卷积主干执行 95% 的算术，而稠密头部握有 92% 的参数。在无法利用如此巨大容量的 Fashion-MNIST 上，AlexNet 用三分之一的周期数领先 LeNet 一到两个百分点，代价是每图约 $2{,}250\times$ 的算术。

## Exercises

1. **Memory and compute ledger.** 把 :numref:`tab_alexnet_cost` 扩展到 `AlexNet` 以 32 位浮点所需的内存。
    1. 逐层计算一张 $224 \times 224$ 图像的前向传播所存储的激活数量，计入每个卷积层、池化层与全连接层的输出。激活内存集中在哪里，参数内存又集中在哪里？
    1. 训练期间，参数、其梯度以及整个小批次的缓存激活必须同时装进内存。在什么批次大小下激活内存会超过参数与梯度的内存？
    1. 对 ImageNet 版本（3 个输入通道、1000 个类别、$227 \times 227$ 输入，使最后的卷积阶段为 $6 \times 6$ 而非 $5 \times 5$）重复 :numref:`tab_alexnet_cost` 的参数清点，并把你的总数与 :citet:`Krizhevsky.Sutskever.Hinton.2012` 报告的 6000 万参数比较。
   :exlabel:`ex_alexnet-memory-compute-ledger`

1. **Receptive fields of the early layers.** 一摞核大小为 $k_i$、步幅为 $s_i$ 的层，其顶部单元的感受野边长为 $r = 1 + \sum_{i} (k_i - 1) \prod_{j<i} s_j$（:numref:`sec_padding`）。把每个最大池化层按其自身的核大小与步幅计入，计算 `AlexNet` 五个卷积层各自之后单个单元的感受野。每个感受野占 $224 \times 224$ 输入边长的多大比例？有没有哪个卷积层的单元能看到整幅图像？

1. **Arithmetic intensity.** ● 一层的*算术强度*是其每从内存读取一字节参数所执行的乘加次数。使用 :numref:`tab_alexnet_cost`：
    1. 计算 `AlexNet` 每一层的算术强度，分别在批次为 1 张图像与批次为 128 张图像时（假设每个参数每批次读取一次）。
    1. 考虑一个加速器：读取一字节内存的时间里能执行 10 次乘加，每层的耗时取其计算时间与参数读取时间的较大者。把计算吞吐翻倍与把内存带宽翻倍，哪个更能加速单图推理（$B = 1$）？哪个更能加速 $B = 128$ 的训练？

1. [code] **Batch size, throughput, and memory.** ● 只改变批次大小，按本节方式训练 `AlexNet`。
    1. 利用 :exref:`ex_alexnet-memory-compute-ledger`，预测你的 GPU 显存能容纳的最大训练批次大小。
    1. 从批次 32 出发逐次翻倍，找出不耗尽显存即可训练的最大批次大小，并解释与预测之间差距的主要原因。
    1. 在直至该上限的至少四个批次大小上度量训练吞吐（图像/秒）。从哪个批次大小起吞吐趋于平稳，为什么？

:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/75)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/76)
:end_tab:

:begin_tab:`tensorflow`
[Discussions](https://d2l.discourse.group/t/276)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/18001)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §7.1]{.kicker}

AlexNet and Learned Image Representations<br>**end-to-end features · data & GPUs · ReLU & dropout · parameter vs. compute ledger · cosine warmup**
:::
:::

::: {.slide title="Hand-Crafted Vision Pipelines Stalled on ImageNet"}
[Motivation & Historical Bottleneck]{.kicker}

::: {.cols .vc}
::: {.col}
- **Static descriptors (1990s–2011):** SIFT/HOG + SVM updated only the linear classifier, freezing features and plateauing at **26.2% top-5 error** on ImageNet.
- **2012 AlexNet breakthrough:** Trained 8 layers end-to-end from pixels across 1.2M images, cutting top-5 error to **15.3%** (seven-network ensemble; one network $\approx 18\%$).
- **Three catalysts:** Million-image data, GPU parallelism, and non-saturating ReLU optimization.
:::

::: {.col .fig .big}
@fig:ch07-mcnn-handcrafted-vs-e2e
:::
:::
:::

::: {.slide title="Backpropagation Discovers Oriented Edges and Color Blobs"}
[Learned Representations]{.kicker}

Minimizing cross-entropy loss alone forces early convolutional layers to learn spatial filters that mirror biological vision and classical wavelets:

::: {.cols .vc}
::: {.col}
- **First-layer filters ($11\times 11$):** The 96 learned kernels split naturally into oriented Gabor-like edge/frequency detectors and color-opponent blobs.
- **Hierarchical composition:** Deeper layers compose these local primitives into textures (layer 2), object parts (layers 3–4), and whole category templates (layer 5).
- **Task-adaptive features:** Unlike SIFT, every filter weight adapts jointly with the classifier to separate the dataset's specific class boundaries.
:::

::: {.col .fig}
![](../img/filters.png){.nostretch width=85%}
:::
:::
:::

::: {.slide title="Catalyst 1: ImageNet Scale and On-the-Fly Augmentation"}
[Data vs. Capacity]{.kicker}

::: {.cols .vc}
::: {.col}
- **ILSVRC-2012 规模：** $1.2 \times 10^6$ 张训练图像，横跨 $1{,}000$ 个类别（每类约 $1{,}200$ 张）。
- **几何增强：** 从 $256 \times 256$ 图像中随机抽取 $224 \times 224$ 裁剪与水平翻转，每图生成 $32^2 \times 2 = 2{,}048$ 个视图。
- **光度 PCA 抖动：** 沿数据集特征向量扰动 RGB 强度，以获得光照不变性。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-imagenet-augmentation
:::
:::
:::

::: {.slide title="Catalyst 2: GPU Throughput and Arithmetic Budget"}
[硬件扩展]{.kicker}

::: {.cols .vc}
::: {.col}
- **每图开销：** 一次 $224 \times 224$ 前向传播执行约 $10^9$ 次乘加（$2 \times 10^9$ FLOPs）。
- **90 周期训练预算：** 计入反向传播（前向的 $3\times$），跨 $1.2\textrm{M}$ 张图像合计约 $6.5 \times 10^{17}$ FLOPs。
- **CPU vs. GPU：** 两块 GTX 580（各 $1.6\textrm{ TFLOPS}$、$192\textrm{ GB/s}$）把 CPU 上远超一个月的运行（峰值速率下约 38 天）压缩到 **5–6 天**。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-gpu-vs-cpu-budget
:::
:::
:::

::: {.slide title="Comparing LeNet and AlexNet Side by Side"}
[宏观架构]{.kicker}

AlexNet 保留了 LeNet 的宏观模板——卷积特征主干馈入全连接分类头——同时放大深度、宽度与输入分辨率：

::: {.cols .vc}
::: {.col}
- **激进的早期下采样：** 由于 $224\times 224$ 输入的像素是 $28\times 28` 缩略图的 `$64\times$ 倍，第 1 层使用步幅为 4 的 $11\times 11` 卷积核，随后是 `$3\times 3` 步幅 2 的最大池化。
- **三个卷积的主体：** 一个 `$5\times 5` 卷积与第二个最大池化之后，是三个相继的带填充 `$3\times 3` 卷积（384 $\to$ 384 $\to$ 256 通道），再接最后的最大池化。
- **宽的分类头：** 展平的 `$256\times 5\times 5$ 特征馈入两个带 dropout（$p=0.5$）的 4096 单元稠密层。
:::

::: {.col .fig}
![](../img/arch-alexnet.svg){.nostretch width=58%}
:::
:::
:::

::: {.slide title="LeNet vs. AlexNet: Architectural Comparison"}
[结构升级]{.kicker}

::: {.cols .vc}
::: {.col}
- **规模跃升：** 输入分辨率增长 $64\times$（$28^2 \to 224^2$），参数增长 $760\times$（$61.7\textrm{K} \to 46.8\textrm{M}$），乘加增长 $2{,}250\times$（$0.42\textrm{M} \to 938\textrm{M}$）。
- **现代化的原语：** 重叠的 $3 \times 3$ 步幅 2 MaxPool 取代 AvgPool；非饱和的 **ReLU** 取代 Sigmoid；**Dropout（$p=0.5$）** 正则化两个 4096 单元的稠密层。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-lenet-vs-alexnet-scale
:::
:::
:::

::: {.slide title="Catalyst 3: ReLU and Dropout, with He Initialization"}
[优化与正则化]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 非饱和 ReLU：** $x>0$ 时活跃斜率 $\textrm{ReLU}'(x) = 1`，消除 `$4^{-K}$ 的 sigmoid 衰减（收敛快 $6\times$）。
- **2. He 方差缩放（2015，我们的更新）：** $W \sim \mathcal{N}(0, 2/(c_\textrm{i} k^2))$ 补偿 ReLU 把约一半激活置零的事实；AlexNet 本身用的是 $\mathcal{N}(0, 0.01^2)$。
- **3. Dropout（$p=0.5$）：** 训练期间把 4096 个稠密单元的一半置零（幸存者放大 $2\times$）。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-relu-he-dropout-triad
:::
:::
:::

::: {.slide title="Implementing AlexNet in Code"}
[Model Definition]{.kicker}

Five conv layers, three overlapping max-pools, and two dropout-regularized dense layers:

@alexnet-capacity-control-and-preprocessing-1
:::

::: {.slide title="Tracing Spatial Shapes Through the Encoder" layout="tall-output"}
[Shape Verification]{.kicker}

Passing a dummy $(1, 1, 224, 224)$ tensor through `layer_summary` confirms how spatial dimensions contract while channels expand:

::: {.cols}
::: {.col}
- **Stride-4 stem:** Maps $224 \to \lfloor(224 - 11)/4\rfloor + 1 = 54$, producing $96 \times 54 \times 54$.
- **Overlapping $3\times 3$ stride-2 pools:** Each pool maps side $n \to \lfloor(n - 3)/2\rfloor + 1$, stepping resolution down via $54$ $\to$ $26$ $\to$ $12$ $\to$ $5$.
- **Padded convolutions:** Padding $p = (k-1)/2$ ($p=2$ for $5\times 5$, $p=1$ for $3\times 3$) preserves spatial dimensions between pools.
- **Flatten boundary:** The final $256 \times 5 \times 5$ map flattens into $6{,}400$ features per image.
:::

::: {.col .fig}
@!alexnet-capacity-control-and-preprocessing-2
:::
:::
:::

::: {.slide title="Layer-by-Layer Parameter and Compute Ledger"}
[Resource Accounting]{.kicker}

一个卷积层把它的 $c_{\textrm{i}} c_{\textrm{o}} k^2$ 个权重在全部 $h_{\textrm{o}} w_{\textrm{o}}$ 个输出像素上复用，而稠密层的每个权重每张图像只用一次：

| Layer | Output Shape | Parameters ($c_{\textrm{i}} c_{\textrm{o}} k^2 + c_{\textrm{o}}$) | Multiply-Adds ($h_{\textrm{o}} w_{\textrm{o}} c_{\textrm{i}} c_{\textrm{o}} k^2$) |
|:--|:--|--:|--:|
| Conv1 ($11\times 11$, $1\to 96$, $s=4$) | $96 \times 54 \times 54$ | $11{,}712$ | $33.9\text{M}$ |
| Conv2 ($5\times 5$, $96\to 256$, $p=2$) | $256 \times 26 \times 26$ | $614{,}656$ | $415.3\text{M}$ |
| Conv3 ($3\times 3$, $256\to 384$, $p=1$) | $384 \times 12 \times 12$ | $885{,}120$ | $127.4\text{M}$ |
| Conv4 ($3\times 3$, $384\to 384$, $p=1$) | $384 \times 12 \times 12$ | $1{,}327{,}488$ | $191.1\text{M}$ |
| Conv5 ($3\times 3$, $384\to 256$, $p=1$) | $256 \times 12 \times 12$ | $884{,}992$ | $127.4\text{M}$ |
| Dense1 ($6400 \to 4096$) + Dense2 ($4096 \to 4096$) | $4096 \to 4096$ | $26.22\text{M} + 16.78\text{M}$ | $26.2\text{M} + 16.8\text{M}$ |
| Dense3 ($4096 \to 10$) | $10$ | $40{,}970$ | $0.04\text{M}$ |
| **Total** | | **$46{,}764{,}746$** | **$938.1\text{M}$** |
:::

::: {.slide title="The Stark Parameter vs. Compute Asymmetry"}
[系统瓶颈]{.kicker}

::: {.cols .vc}
::: {.col}
- **卷积（8% 参数，95.4% 乘加）：** 五个卷积层握有 $3.72\textrm{M}$ 个权重（$15\textrm{ MB}$），却执行 $895.1\textrm{M}$ 次乘加。
- **稠密头部（92% 参数，4.6% 乘加）：** 握有 $43.04\textrm{M}$ 个权重（$172\textrm{ MB}$），却只有 $43.0\textrm{M}$ 次乘加（$B=1$ 时 0.25 乘加/字节，严重受内存带宽限制）。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-alexnet-param-mac-split
:::
:::
:::

::: {.slide title="Cosine Learning-Rate Schedule with Linear Warmup"}
[优化调度]{.kicker}

::: {.cols .vc}
::: {.col}
@alexnet-training-on-fashion-mnist-1

- **预热（$t < t_\textrm{w}$）：** 在 $T/10$ 步内把学习率线性地从 $0$ 提升到 $\eta_0$。
- **半余弦衰减：** 在第 $T$ 步把 $\eta_t` 平滑退火到 0。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-alexnet-param-mac-split
:::
:::
:::

::: {.slide title="Cosine Learning-Rate Schedule with Linear Warmup"}
[Optimization Schedule]{.kicker}

::: {.cols .vc}
::: {.col}
@alexnet-training-on-fashion-mnist-1

- **Warmup ($t < t_\textrm{w}$):** Linearly ramps $0 \to \eta_0$ over $T/10$ steps.
- **Half-cosine decay:** Smoothly anneals $\eta_t \to 0$ at step $T$.
:::

::: {.col .fig}
@fig:ch07-mcnn-cosine-warmup-curve
:::
:::
:::

::: {.slide title="Stepping the Schedule per Minibatch"}
[优化器配置]{.kicker}

我们在每个小批次步之后更新 $\eta_t$（批次 128、10 个周期共 $T = 10 \times 469 = 4{,}690$ 步），峰值学习率 $\eta_0 = 0.03$：

@alexnet-training-on-fashion-mnist-2

::: {.d2l-note}
由于 ReLU 避免了 LeNet 的 sigmoid 的 $4^{-K}$ 梯度衰减，AlexNet 在峰值学习率 $\eta_0 = 0.03$ 下即可平稳训练，而不需要 LeNet 激进的 $\eta = 2.0$。
:::
:::

::: {.slide title="Training AlexNet on Upsampled Fashion-MNIST"}
[实验证据]{.kicker}

我们把 $28\times 28$ 的 Fashion-MNIST 图像上采样到 $224\times 224`，使其经得起步幅 4 的起始层与三个池化阶段，然后训练 10 个周期：

::: {.cols .vc}
::: {.col}
- **比 LeNet 更快收敛：** AlexNet 在 10 个周期内达到约 $91\%` 的验证准确率（LeNet 的 30 个周期的三分之一），训练损失约 `$0.22`、验证损失约 `$0.25`。
- **为何上采样只是诊断便利：** `$64\times` 的上采样在不增加任何视觉信息的同时把计算放大为 LeNet 的 `$2{,}250\times`；在这个简单的 10 类数据集上，1–2 个点的准确率优势同样来自 ReLU、He 初始化与余弦衰减，而不只是模型容量。
:::

::: {.col .fig}
@!alexnet-training
:::
:::
:::

::: {.slide title="What the First Layer Learned on Fashion-MNIST"}
[检查权重更新]{.kicker}

用训练好的 $11\times 11` 第一层滤波器减去初始随机权重 `$\text{K0}`，可以揭示表示如何适应数据集的统计特性：

::: {.cols .vc}
::: {.col}
- **相对位移很小：** 10 个周期只把第一层权重挪动其初始 He 正态幅值的约 $4\%`，因此直接画权重图看起来仍有噪声。
- **结构化的低频更新：** 差值 `$\mathbf{K}_{\text{trained}} - \mathbf{K}_0$ 构成平滑的亮度坡面与宽阔的定向条带。
- **分辨率与数据匹配：** 由于 $28\times 28` 灰度图像的 `$8\times$ 上采样不包含比 8 像素更细的真实细节，$11\times 11$ 滤波器学到的是平缓的梯度而非清晰的 ImageNet 边缘。
:::

::: {.col .fig}
@!alexnet-what-the-first-layer-learned-1
:::
:::
:::

::: {.slide title="Concept Check: Receptive Fields & Memory Ledger"}
[概念检测]{.kicker}

Work out these two systems and architectural questions:

1. **First-layer arithmetic intensity:** Conv1 has $11{,}712$ float32 parameters ($46.8\text{ KB}$) and performs $33.9\text{M}$ multiply-adds per image; Dense1 has $26.22\text{M}$ float32 parameters ($104.9\text{ MB}$) and performs $26.22\text{M}$ multiply-adds. What is the ratio of multiply-adds per byte of weights read for Conv1 vs. Dense1 at batch size $B=1$?
2. **Spatial output calculation:** If we fed a $227\times 227$ RGB image (as in full ImageNet AlexNet) into Conv1 ($11\times 11$, stride 4, padding 0), what spatial grid enters the first max-pooling layer, and what is the flattened vector size after the third max-pooling layer?

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **Conv1：** $33.9\text{M} / 46.8\text{ KB} \approx 724` 乘加/字节（严重受计算限制）。**Dense1：** `$26.22\text{M} / 104.9\text{ MB} = 0.25` 乘加/字节（算术强度低近 `$2{,}900\times$，严重受内存带宽限制）。
2. Conv1 把 $227 \mapsto \lfloor(227 - 11)/4\rfloor + 1 = 55`。后续步幅 2 的 `$3\times 3$ 池化依次映射 $55$ $\to$ $27$ $\to$ $13$ $\to$ $6`，因此最后的 `$256\times 6\times 6$ 特征图展平为 $9{,}216` 个单元（使 Dense1 有 `$9216 \times 4096 = 37.7\text{M}$ 个权重）。
:::
:::

::: {.slide title="Summary: Key Takeaways from AlexNet"}
[小结]{.kicker}

| 概念 / 组件 | 数学 / 结构形式 | 作用与系统启示 |
|:--|:--|:--|
| **端到端表示学习** | 反向传播把 Conv1–Conv5 与 Dense1–3 联合更新 | AlexNet 的参赛作品把 ImageNet top-5 错误率从 26.2% 砍到 15.3%，取代 SIFT/HOG |
| **ReLU，配 He 初始化（2015）** | $\max(x, 0)$，$W \sim \mathcal{N}(0, 2/(c_{\textrm{i}}k^2))$ | 活跃单元上的导数为 1，防止 $4^{-K}$ 的 sigmoid 梯度衰减 |
| **重叠最大池化** | $3\times 3` 窗口、步幅 `$2`：`$n \mapsto \lfloor(n-3)/2\rfloor + 1$ | 在保留最强激活的同时把 $224$ 下采样到 $54$ $\to$ $26$ $\to$ $12$ $\to$ $5$ |
| **计算 vs. 参数分布** | 卷积：3.7M 参数（8%），895M 乘加（95%）<br>稠密头部：43.0M 参数（92%），43M 乘加（5%） | 卷积在空间上复用权重；稠密头部膨胀内存且需要 Dropout($0.5$) |
| **余弦预热调度** | 在 $t_{\textrm{w}}$ 内线性爬升到 $\eta_0$，随后 $\frac{\eta_0}{2}(1 + \cos\frac{\pi(t-t_{\textrm{w}})}{T-t_{\textrm{w}}})$ | 稳定早期的随机权重，并让最终的迭代干净地安顿下来 |
:::

