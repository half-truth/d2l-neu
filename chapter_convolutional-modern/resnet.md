```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 残差网络
:label:`sec_resnet`

迄今为止在 ImageNet 上，更深的网络始终意味着更高的精度——从 AlexNet 的 8 层到
GoogLeNet 的 22 层，而批归一化（:numref:`sec_batch_norm`）似乎扫清了继续加深的最
后障碍。按理说，人们会期待堆叠更多层能持续降低训练误差，最坏也不过到过拟合出现
为止。然而当 :citet:`He.Zhang.Ren.ea.2016` 通过训练*朴素*（plain）的 VGG 风格卷
积堆叠（带批归一化和 ReLU）在递增深度下检验这一直觉时，他们发现了截然相反的结
果。在 CIFAR-10 上，56 层的朴素网络最终的*训练*误差远高于 20 层的网络。因为它连
训练集都拟合得更差，这个*退化问题*（degradation problem）并非过拟合，而是优化失
败。谜题相当尖锐：原则上，56 层网络只需照抄 20 层网络的解，并让剩下的 36 层充当恒
等映射，就能保证训练损失不高于后者。为什么 SGD 找不到这样的解？我们该如何重新设
计构建块，使它能够找到？

*残差网络*（ResNet）用一个看似简单的重参数化解开了这个悖论。它不再要求每个块从
零开始学习完整的输出变换，而是让残差块在其输入上叠加一个可学习的修正量——只要
把修正量驱动到零，就立即恢复恒等映射。这一条捷径解锁了前所未有的深度：在
ImageNet 上，34 层朴素网络落后于 18 层网络，而 34 层 ResNet 却比它的 18 层对手高
出近三个百分点；152 层的 ResNet 赢得了 2015 年的 ImageNet 竞赛。

在本节中，我们首先通过嵌套的函数类来审视深度，并设计残差块。接着，我们在
Fashion-MNIST 上并排训练 20 层和 56 层的朴素网络与残差网络，直接复现退化现象，
亲眼看着退化出现又消失。然后我们组装并训练 ResNet-18，最后以两个有影响力的后裔
收尾：用分组卷积在匹配的代价下加宽块的 *ResNeXt*，以及拼接（而非相加）特征图的
*DenseNet*。

```{.python .input #resnet-residual-networks-resnet-and-resnext}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #resnet-residual-networks-resnet-and-resnext}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #resnet-residual-networks-resnet-and-resnext}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #resnet-residual-networks-resnet-and-resnext}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 函数类与深度

考虑一个架构的*函数类* $\mathcal{F}$——其参数所能实现的全部输入--输出映射的集
合。什么时候更大的架构 $\mathcal{F}'$ 才能保证含有训练损失不高于 $\mathcal{F}$ 中
最优解的解？只要这些类是*嵌套的*，即 $\mathcal{F} \subseteq \mathcal{F}'$
（:numref:`fig_functionclasses`）。若 $\mathcal{F} \not\subseteq \mathcal{F}'$，
更大的类就可能漂离目标 $f^*$。

![尺寸递增的函数类。左图中类与类之间不嵌套：更大的类不一定包含较小类的函数，也
不一定更接近目标 $f^*$。右图中每个类都包含之前的类，因此随着类增大，可用的最优
函数只会变好。](../img/functionclasses.svg)
:label:`fig_functionclasses`

只要新加的层能够表示恒等映射 $f(\mathbf{x}) = \mathbf{x}$，加层就会使函数类嵌
套。朴素块 $\mathbf{x} \mapsto \textrm{ReLU}(\textrm{BN}(\mathbf{W}\mathbf{x} +
\mathbf{b}))$ 在非负输入上*能够*表示恒等，所以朴素网络本身已经落在
:numref:`fig_functionclasses` 右边嵌套的面板里——它们的退化不是容量不足，而是优
化失败：SGD 很难在几十个非线性层上逼近恒等映射。残差块对层做了重新参数化，使恒
等映射位于原点 $g(\mathbf{x}) = 0$，即残差分支权重为零之处。

## 残差块
:label:`subsec_residual-blks`

残差块（:numref:`fig_residual_block`）不直接学习目标映射 $f(\mathbf{x})$，而是
学习*残差* $g(\mathbf{x}) = f(\mathbf{x}) - \mathbf{x}$，并通过*捷径*
（shortcut，或*跳远* / skip）连接把输入加回来，输出
$\mathbf{x} + g(\mathbf{x})$。要把块化为恒等映射，只需把 $g$ 的最后一层置零。

![普通块（左）必须直接学习映射 $f(\mathbf{x})$。残差块（右）学习残差映射
$g(\mathbf{x}) = f(\mathbf{x}) - \mathbf{x}$ 并把输入加回来，因此恒等映射
$f(\mathbf{x}) = \mathbf{x}$ 对应于 $g(\mathbf{x}) = 0$。](../img/arch-residual-concept.svg)
:label:`fig_residual_block`

捷径也改变了梯度的传播方式。对两个堆叠的块
$\mathbf{x}_1 = \mathbf{x}_0 + g_1(\mathbf{x}_0)$ 和
$\mathbf{x}_2 = \mathbf{x}_1 + g_2(\mathbf{x}_1)$，雅可比矩阵
$\partial \mathbf{x}_2 / \partial \mathbf{x}_0 = (\mathbf{I} + \partial g_2 /
\partial \mathbf{x}_1)(\mathbf{I} + \partial g_1 / \partial \mathbf{x}_0)$ 展开为
单位矩阵 $\mathbf{I}$ 加上分支项，因此损失的梯度无需穿过每个中间权重矩阵相乘，就
能到达早期块。（从连续时间的角度看，$\mathbf{x}_{l+1} = \mathbf{x}_l +
g_l(\mathbf{x}_l)$ 是 ODE $\dot{\mathbf{x}} = g(\mathbf{x}, t)$ 的单位步长欧拉离
散化，:numref:`sec_mdl-neural-odes-cnf`。）

很容易得出结论：朴素网络退化是因为梯度消失了。其实不然：:citet:`He.Zhang.Ren.ea.2016`
验证过，带批归一化的朴素网络在任何深度都保持健康的梯度范数。真正的失败更为微妙，
后来的研究给出了两种互补的解释。在深的朴素网络中，邻近输入处的梯度随深度增长而
去相关，直到形似白噪声，SGD 因此失去了一致的方向；而有捷径时，这种相关性衰减得
慢得多 :cite:`Balduzzi.Frean.Leary.ea.2017`。从权重的角度看，深的朴素网络的损失
面粗糙而混乱，而捷径使其在最优点附近保持平滑
:cite:`Li.Xu.Taylor.ea.2018`。上面的雅可比矩阵提示了原因：展开到 $L$ 个块，因子
$\mathbf{I} + \partial g_l / \partial \mathbf{x}_{l-1}$ 的乘积是对 $2^L$ 条路径
求和，而大部分梯度沿着短的路径流动，所以 ResNet 的训练表现得像一小组相当浅的网
络的集成 :cite:`Veit.Wilber.Belongie.2016`。从这样的集成中移除单个块危害很小，
:numref:`sec_training_recipes` 的随机深度（stochastic depth）正是把这一点变成了
正则化手段。

具体来说，ResNet 的基础 `Residual` 块堆叠两个不带偏置的 $3 \times 3$ 卷积（配批
归一化和中间一个 ReLU），把捷径输入 $\mathbf{x}$ 加到第二个批归一化的输出上，再
施加一个最终的 ReLU。把第二个批归一化的 $\gamma = \beta = 0$ 会将分支置零，在非
负输入上恢复 $\textrm{ReLU}(\mathbf{x}) = \mathbf{x}$。大规模训练配方把这一点用
作初始化：把每个残差分支最后的 $\gamma$ 初始化为 0，使每个块在第一步都是恒等映
射，深网络便像一个浅网络那样开始训练，分支随训练逐渐长出来
:cite:`Goyal.Dollar.Girshick.ea.2017,He.Zhang.Zhang.ea.2019`。我们的网络足够浅，
用默认的 $\gamma = 1$ 就能训练，我们保持这一设置。每当 `use_1x1conv=True` 或
`strides != 1` 改变通道宽度或空间分辨率时，捷径会施加一个步幅匹配的 $1 \times 1$
卷积和批归一化，使加法良定义。

```{.python .input #resnet-residual-blocks-1}
%%tab mxnet
class Residual(nn.HybridBlock):  #@save
    """The Residual block of ResNet models."""
    def __init__(self, num_channels, use_1x1conv=False, strides=1):
        super().__init__()
        # No conv biases: the batch normalization after each conv removes them
        self.conv1 = nn.Conv2D(num_channels, kernel_size=3, padding=1,
                               strides=strides, use_bias=False)
        self.conv2 = nn.Conv2D(num_channels, kernel_size=3, padding=1,
                               use_bias=False)
        # Auto-enable 1x1 conv when downsampling so the residual shape matches.
        if use_1x1conv or strides != 1:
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

```{.python .input #resnet-residual-blocks-1}
%%tab pytorch
class Residual(nn.Module):  #@save
    """The Residual block of ResNet models."""
    def __init__(self, num_channels, use_1x1conv=False, strides=1):
        super().__init__()
        # No conv biases: the batch normalization after each conv removes them
        self.conv1 = nn.LazyConv2d(num_channels, kernel_size=3, padding=1,
                                   stride=strides, bias=False)
        self.conv2 = nn.LazyConv2d(num_channels, kernel_size=3, padding=1,
                                   bias=False)
        # Auto-enable 1x1 conv when downsampling so the residual shape matches.
        if use_1x1conv or strides != 1:
            self.conv3 = nn.LazyConv2d(num_channels, kernel_size=1,
                                       stride=strides, bias=False)
            self.bn3 = nn.LazyBatchNorm2d()
        else:
            self.conv3 = None
        self.bn1 = nn.LazyBatchNorm2d()
        self.bn2 = nn.LazyBatchNorm2d()

    def forward(self, X):
        Y = F.relu(self.bn1(self.conv1(X)))
        Y = self.bn2(self.conv2(Y))
        if self.conv3:
            X = self.bn3(self.conv3(X))
        Y += X
        return F.relu(Y)
```

```{.python .input #resnet-residual-blocks-1}
%%tab tensorflow
class Residual(tf.keras.Model):  #@save
    """The Residual block of ResNet models."""
    def __init__(self, num_channels, use_1x1conv=False, strides=1):
        super().__init__()
        # He initialization, one initializer instance per layer
        he = lambda: tf.keras.initializers.VarianceScaling(
            2.0, 'fan_in', 'untruncated_normal')
        # No conv biases: the batch normalization after each conv removes
        # them. conv1 pads 1 on every side: 'same' pads only right and bottom
        # when the stride is 2 and the sizes are even
        self.conv1 = tf.keras.Sequential([
            tf.keras.layers.ZeroPadding2D(1),
            tf.keras.layers.Conv2D(num_channels, kernel_size=3,
                                   strides=strides, use_bias=False,
                                   kernel_initializer=he())])
        self.conv2 = tf.keras.layers.Conv2D(num_channels, kernel_size=3,
            padding='same', use_bias=False, kernel_initializer=he())
        # Running averages decay 0.9 and epsilon 1e-5 (the Keras defaults are
        # 0.99 and 1e-3)
        bn = lambda: tf.keras.layers.BatchNormalization(momentum=0.9,
                                                        epsilon=1e-5)
        self.conv3 = None
        # Auto-enable 1x1 conv when downsampling so the residual shape matches.
        if use_1x1conv or strides != 1:
            self.conv3 = tf.keras.layers.Conv2D(num_channels, kernel_size=1,
                strides=strides, use_bias=False, kernel_initializer=he())
            self.bn3 = bn()
        self.bn1, self.bn2 = bn(), bn()

    def call(self, X):
        Y = tf.keras.activations.relu(self.bn1(self.conv1(X)))
        Y = self.bn2(self.conv2(Y))
        if self.conv3 is not None:
            X = self.bn3(self.conv3(X))
        Y += X
        return tf.keras.activations.relu(Y)
```

```{.python .input #resnet-residual-blocks-1}
%%tab jax
class Residual(nnx.Module):  #@save
    """The Residual block of ResNet models."""
    def __init__(self, num_channels, use_1x1conv=False, strides=(1, 1),
                 in_channels=None, rngs=None):
        in_channels = num_channels if in_channels is None else in_channels
        strides = (strides, strides) if isinstance(strides, int) else strides
        rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
        # He initialization; no conv biases, since the batch normalization
        # after each conv removes them
        he = nnx.initializers.variance_scaling(2.0, 'fan_in', 'normal')
        # padding=1 on every side: 'SAME' pads only right and bottom when the
        # stride is 2 and the sizes are even
        self.conv1 = nnx.Conv(in_channels, num_channels, kernel_size=(3, 3),
                              padding=1, strides=strides, use_bias=False,
                              kernel_init=he, rngs=rngs)
        self.conv2 = nnx.Conv(num_channels, num_channels, kernel_size=(3, 3),
                              padding='same', use_bias=False,
                              kernel_init=he, rngs=rngs)
        # Running averages decay 0.9 and a two-pass variance (the Flax
        # defaults are 0.99 and a one-pass variance)
        bn = lambda: nnx.BatchNorm(num_channels, momentum=0.9,
                                   use_fast_variance=False, rngs=rngs)
        # Auto-enable 1x1 conv when downsampling so the residual shape matches.
        if use_1x1conv or any(s != 1 for s in strides):
            self.conv3 = nnx.Conv(in_channels, num_channels,
                                  kernel_size=(1, 1), strides=strides,
                                  use_bias=False, kernel_init=he, rngs=rngs)
            self.bn3 = bn()
        else:
            self.conv3 = None
        self.bn1, self.bn2 = bn(), bn()

    def __call__(self, X):
        Y = nnx.relu(self.bn1(self.conv1(X)))
        Y = self.bn2(self.conv2(Y))
        if self.conv3:
            X = self.bn3(self.conv3(X))
        Y += X
        return nnx.relu(Y)
```

:begin_tab:`jax`
NNX 层在构造时就需要输入通道数，所以 JAX 的 `Residual` 接受 `in_channels`，默认为 `num_channels`。
:end_tab:

:numref:`fig_resnet_block` 图示了这两种配置；传入 `use_1x1conv=True` 或设置大于 1 的步幅，会启用右侧的投影捷径。

![ResNet 块的两种变体：当输入与输出形状一致时使用恒等捷径（左）；当捷径上用 $1 \times 1$ 卷积和批归一化调整通道数与分辨率、使加法有定义时（右）。](../img/arch-resnet-block.svg)
:label:`fig_resnet_block`

让我们验证输出形状。在输入输出通道数一致、步幅为 1 时，块保持 `(4, 3, 6, 6)` 的张量形状。

```{.python .input #resnet-residual-blocks-2}
%%tab mxnet
blk = Residual(3)
blk.initialize()
X = d2l.randn(4, 3, 6, 6)
blk(X).shape
```

```{.python .input #resnet-residual-blocks-2}
%%tab pytorch
blk = Residual(3)
X = d2l.randn(4, 3, 6, 6)
blk(X).shape
```

```{.python .input #resnet-residual-blocks-2}
%%tab tensorflow
blk = Residual(3)
X = d2l.normal((4, 6, 6, 3))
blk(X).shape
```

```{.python .input #resnet-residual-blocks-2}
%%tab jax
blk = Residual(3)
X = jax.random.normal(d2l.get_key(), (4, 6, 6, 3))
blk(X).shape
```

设置 `num_channels=6`、`use_1x1conv=True` 和 `strides=2` 会使通道数翻倍、高宽减半——这正是下面 ResNet 第 2、3、4 个 stage 开头所用的下采样块。

```{.python .input #resnet-residual-blocks-3}
%%tab mxnet
blk = Residual(6, use_1x1conv=True, strides=2)
blk.initialize()
blk(X).shape
```

```{.python .input #resnet-residual-blocks-3}
%%tab pytorch
blk = Residual(6, use_1x1conv=True, strides=2)
blk(X).shape
```

```{.python .input #resnet-residual-blocks-3}
%%tab tensorflow
blk = Residual(6, use_1x1conv=True, strides=2)
blk(X).shape
```

```{.python .input #resnet-residual-blocks-3}
%%tab jax
blk = Residual(6, use_1x1conv=True, strides=(2, 2), in_channels=3)
blk(X).shape
```

## 朴素网络与残差网络的对比
:label:`subsec_plain_residual`

我们能在 Fashion-MNIST 上直接复现退化问题，并看着残差捷径消除它吗？为了进行干净的对照实验，我们构造两个网络家族，它们*仅仅*在有无捷径连接上不同。把 :citet:`He.Zhang.Ren.ea.2016` 的 CIFAR-10 设计适配到 Fashion-MNIST 原生的 $28 \times 28$ 图像，可以让深度训练保持快速。*朴素块*（plain block）逐层镜像 `Residual`，但没有旁路加法：两个 $3 \times 3$ 卷积，每个后面接批归一化和 ReLU。

```{.python .input #resnet-plain-and-residual-networks-compared-1}
%%tab mxnet
def plain_block(num_channels, strides=1):
    """The layers of `Residual` without the shortcut."""
    blk = nn.HybridSequential()
    blk.add(nn.Conv2D(num_channels, kernel_size=3, padding=1,
                      strides=strides, use_bias=False),
            nn.BatchNorm(), nn.Activation('relu'),
            nn.Conv2D(num_channels, kernel_size=3, padding=1, use_bias=False),
            nn.BatchNorm(), nn.Activation('relu'))
    return blk
```

```{.python .input #resnet-plain-and-residual-networks-compared-1}
%%tab pytorch
def plain_block(num_channels, strides=1):
    """The layers of `Residual` without the shortcut."""
    return nn.Sequential(
        nn.LazyConv2d(num_channels, kernel_size=3, padding=1, stride=strides,
                      bias=False), nn.LazyBatchNorm2d(), nn.ReLU(),
        nn.LazyConv2d(num_channels, kernel_size=3, padding=1, bias=False),
        nn.LazyBatchNorm2d(), nn.ReLU())
```

```{.python .input #resnet-plain-and-residual-networks-compared-1}
%%tab tensorflow
def he_init():  # He initialization; Keras needs one instance per layer
    return tf.keras.initializers.VarianceScaling(2.0, 'fan_in',
                                                 'untruncated_normal')

def plain_block(num_channels, strides=1):
    """The layers of `Residual` without the shortcut."""
    bn = lambda: tf.keras.layers.BatchNormalization(momentum=0.9,
                                                    epsilon=1e-5)
    return tf.keras.Sequential([
        tf.keras.layers.ZeroPadding2D(1),  # Pad every side, as in Residual
        tf.keras.layers.Conv2D(num_channels, kernel_size=3, strides=strides,
                               use_bias=False, kernel_initializer=he_init()),
        bn(), tf.keras.layers.ReLU(),
        tf.keras.layers.Conv2D(num_channels, kernel_size=3, padding='same',
                               use_bias=False, kernel_initializer=he_init()),
        bn(), tf.keras.layers.ReLU()])
```

```{.python .input #resnet-plain-and-residual-networks-compared-1}
%%tab jax
def plain_block(num_channels, strides, in_channels, rngs):
    """The layers of `Residual` without the shortcut."""
    he = nnx.initializers.variance_scaling(2.0, 'fan_in', 'normal')
    bn = lambda: nnx.BatchNorm(num_channels, momentum=0.9,
                               use_fast_variance=False, rngs=rngs)
    return nnx.Sequential(
        nnx.Conv(in_channels, num_channels, kernel_size=(3, 3), padding=1,
                 strides=strides, use_bias=False, kernel_init=he, rngs=rngs),
        bn(), nnx.relu,
        nnx.Conv(num_channels, num_channels, kernel_size=(3, 3), padding=1,
                 use_bias=False, kernel_init=he, rngs=rngs),
        bn(), nnx.relu)
```

每个网络都以一个 16 通道的 $3 \times 3$ 卷积、批归一化和 ReLU 开头，随后是三个
stage、各含 $n$ 个块、通道数分别为 16、32、64（stage 2 和 3 的第一个块用步幅 2 下
采样），最后以全局平均池化和一个线性分类器收尾。算上开头的卷积、每块两个卷积和
线性头，总共 $6n + 2$ 层：$n = 3$ 时 20 层，$n = 9$ 时 56 层。把 `plain_block` 或
`Residual` 作为 `block` 传入，即可构建出匹配的网络对。与之前一样，我们用 He 初始
化（:numref:`subsec_he_init`）初始化所有权重，并使用 `d2l.cosine_warmup`
（:numref:`sec_alexnet`）以峰值学习率 0.1 训练——在 :numref:`sec_blocks` 中这一
学习率曾让未归一化的网络失去稳定，而这里由于每个卷积后都有批归一化
（:numref:`sec_batch_norm`），训练得以平稳进行。

```{.python .input #resnet-plain-and-residual-networks-compared-2}
%%tab mxnet
class DeepNet(d2l.Classifier):
    """6n + 2 layers: a 3x3 stem, three stages of n blocks, a linear head."""
    def __init__(self, block, n, lr=0.1, num_steps=2345, num_classes=10):
        super().__init__()
        self.save_hyperparameters(ignore=['block'])
        self.net = nn.HybridSequential()
        self.net.add(nn.Conv2D(16, kernel_size=3, padding=1, use_bias=False),
                     nn.BatchNorm(), nn.Activation('relu'))
        for i, num_channels in enumerate((16, 32, 64)):
            for j in range(n):  # The first block of stages 2 and 3 downsamples
                strides = 2 if i > 0 and j == 0 else 1
                self.net.add(block(num_channels, strides=strides))
        self.net.add(nn.GlobalAvgPool2D(), nn.Dense(num_classes))
        self.net.initialize(init.MSRAPrelu('in', 0))  # He initialization
        self.net.hybridize()  # Compile the network into one graph

    def configure_optimizers(self):
        # MXNet counts the steps from 1
        schedule = lambda t: self.lr * d2l.cosine_warmup(
            t - 1, self.num_steps, self.num_steps // 10)
        return gluon.Trainer(self.collect_params(), 'sgd', {
            'learning_rate': None, 'lr_scheduler': schedule})
```

```{.python .input #resnet-plain-and-residual-networks-compared-2}
%%tab pytorch
class DeepNet(d2l.Classifier):
    """6n + 2 layers: a 3x3 stem, three stages of n blocks, a linear head."""
    def __init__(self, block, n, lr=0.1, num_steps=2345, num_classes=10):
        super().__init__()
        self.save_hyperparameters(ignore=['block'])
        layers = [nn.LazyConv2d(16, kernel_size=3, padding=1, bias=False),
                  nn.LazyBatchNorm2d(), nn.ReLU()]
        for i, num_channels in enumerate((16, 32, 64)):
            for j in range(n):  # The first block of stages 2 and 3 downsamples
                strides = 2 if i > 0 and j == 0 else 1
                layers.append(block(num_channels, strides=strides))
        layers += [nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(),
                   nn.LazyLinear(num_classes)]
        self.net = nn.Sequential(*layers)

    def weight_init(self, module):
        # The Trainer calls this after the first minibatch fixed the shapes
        if type(module) in (nn.Linear, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, nonlinearity='relu')  # He
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def configure_optimizers(self):
        optim = torch.optim.SGD(self.parameters(), lr=self.lr)
        schedule = torch.optim.lr_scheduler.LambdaLR(optim, lambda t: (
            d2l.cosine_warmup(t, self.num_steps, self.num_steps // 10)))
        return optim, schedule  # The Trainer steps it after every minibatch
```

```{.python .input #resnet-plain-and-residual-networks-compared-2}
%%tab tensorflow
class DeepNet(d2l.Classifier):
    """6n + 2 layers: a 3x3 stem, three stages of n blocks, a linear head."""
    def __init__(self, block, n, lr=0.1, num_steps=2345, num_classes=10):
        super().__init__()
        self.save_hyperparameters(ignore=['block'])
        self.net = tf.keras.Sequential([
            tf.keras.layers.Conv2D(16, kernel_size=3, padding='same',
                use_bias=False, kernel_initializer=he_init()),
            tf.keras.layers.BatchNormalization(momentum=0.9, epsilon=1e-5),
            tf.keras.layers.ReLU()])
        for i, num_channels in enumerate((16, 32, 64)):
            for j in range(n):  # The first block of stages 2 and 3 downsamples
                strides = 2 if i > 0 and j == 0 else 1
                self.net.add(block(num_channels, strides=strides))
        self.net.add(tf.keras.layers.GlobalAvgPool2D())
        self.net.add(tf.keras.layers.Dense(num_classes,
                                           kernel_initializer=he_init()))

    def configure_optimizers(self):
        schedule = lambda: self.lr * d2l.cosine_warmup(
            optim.iterations, self.num_steps, self.num_steps // 10)
        optim = tf.keras.optimizers.SGD(schedule)
        return optim
```

```{.python .input #resnet-plain-and-residual-networks-compared-2}
%%tab jax
class DeepNet(d2l.Classifier):
    """6n + 2 layers: a 3x3 stem, three stages of n blocks, a linear head."""
    def __init__(self, block, n, lr=0.1, num_steps=2345, num_classes=10,
                 rngs=None):
        super().__init__()
        self.save_hyperparameters(ignore=['block', 'rngs'])
        rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
        he = nnx.initializers.variance_scaling(2.0, 'fan_in', 'normal')
        # Fashion-MNIST images have one channel
        layers = [nnx.Conv(1, 16, kernel_size=(3, 3), padding=1,
                           use_bias=False, kernel_init=he, rngs=rngs),
                  nnx.BatchNorm(16, momentum=0.9, use_fast_variance=False,
                                rngs=rngs), nnx.relu]
        in_channels = 16
        for i, num_channels in enumerate((16, 32, 64)):
            for j in range(n):  # The first block of stages 2 and 3 downsamples
                strides = 2 if i > 0 and j == 0 else 1
                layers.append(block(num_channels, strides=strides,
                                         in_channels=in_channels, rngs=rngs))
                in_channels = num_channels
        layers += [global_avg_pool,
                   nnx.Linear(64, num_classes, kernel_init=he, rngs=rngs)]
        self.net = nnx.Sequential(*layers)

    def configure_optimizers(self):
        return optax.sgd(lambda t: self.lr * d2l.cosine_warmup(
            t, self.num_steps, self.num_steps // 10))

def global_avg_pool(X):  # Average over height and width (NHWC)
    return X.mean(axis=(1, 2))
```

:begin_tab:`mxnet`
`init.MSRAPrelu('in', 0)` 是 MXNet 对 He 初始化的叫法。该网络由 `HybridBlock` 构建，`hybridize()` 把它编译成单一计算图，MXNet 执行它比逐算子执行快数倍。
:end_tab:

:begin_tab:`pytorch`
与 :numref:`sec_lenet` 中的 LeNet 一样，Trainer 在第一个小批量固定了惰性层的形状之后调用模型的 `weight_init`。它对每个卷积层和全连接层（包括 `Residual` 块内部的层）应用 He 初始化（`kaiming_normal_`）。
:end_tab:

:begin_tab:`tensorflow`
`VarianceScaling(2.0, 'fan_in', 'untruncated_normal')` 就是 He 初始化。不带种子的 Keras 初始化器在共享同一实例时会重复取值，所以每层都有自己的实例；`Residual` 内部也如此。
:end_tab:

:begin_tab:`jax`
NNX 层在构造时就抽取权重，因此每一层（包括 `Residual` 内部的层）都以 He 初始化（`variance_scaling(2.0, 'fan_in', 'normal')`）作为其 `kernel_init`。
:end_tab:

我们以批量大小 128 训练全部四种配置（20 层和 56 层的朴素与残差网络）五个 epoch，并记录完整的训练历史。

```{.python .input #resnet-plain-and-residual-networks-compared-3}
data = d2l.FashionMNIST(batch_size=128)
num_steps = 5 * len(data.train_dataloader())
history = {}
for name, block in (('plain', plain_block), ('residual', Residual)):
    for n in (3, 9):
        model = DeepNet(block, n, lr=0.1, num_steps=num_steps)
        trainer = d2l.Trainer(max_epochs=5, num_gpus=1)
        trainer.board.display = False  # We plot the losses ourselves
        trainer.fit(model, data)
        history[f'{name}, {6 * n + 2} layers'] = trainer.history
```

让我们把四条训练损失曲线叠加到对数纵轴上（蓝色为 20 层，红色为 56 层；虚线为朴素网络，实线为残差网络）。

```{.python .input #resnet-plain-and-residual-networks-compared-4}
d2l.plot(list(range(1, 6)), [h['train_loss'] for h in history.values()],
         'epoch', 'training loss', legend=list(history), yscale='log',
         fmts=('b--', 'r--', 'b-', 'r-'))
```

我们还检查 `history` 中记录的全部四个 20 层和 56 层配置在最后一个 epoch 的 `train_loss` 和 `val_acc`。

```{.python .input #resnet-plain-and-residual-networks-compared-5}
{name: (round(h['train_loss'][-1], 3), round(h['val_acc'][-1], 3))
 for name, h in history.items()}  # Training loss, validation accuracy
```

退化现象在朴素网络身上毫无歧义地出现了。56 层朴素网络的最终训练损失约为
0.25--0.30，高于 20 层朴素网络的约 0.20，并且在每一个 epoch 都严格*高于*较浅的曲
线。由于它的训练损失更差，过拟合被排除。打开残差捷径后，排序完全反转：56 层残差
网络降到大约 0.15--0.17，胜过两个 20 层网络（无论有无捷径，它们都止于 0.19 附近）。
在 20 层时捷径几乎不起作用；在 56 层时，它们决定了额外 36 层是阻碍优化还是改善优
化。由于这四次运行只改变深度和捷径连接，捷径的作用无可争议。验证精度更温和地映
照出同样的格局：五个 epoch 后，56 层朴素网络落在 88--90%，而其他三个紧紧聚在
90.5--91.5% 附近。

## ResNet-18

### Stem、Stage 与 Head

在全 ImageNet 规模下，ResNet 采用了 GoogLeNet（:numref:`sec_googlenet`）确立的
stem--body--head 架构。它的 *stem* 以一个 64 通道、步幅 2 的 $7 \times 7$ 卷积开
场，接批归一化、ReLU 和步幅 2 的 $3 \times 3$ 最大池化，一下子把空间维度缩减到四
分之一。下面的 `ResNet.stem` 构建这个入口模块。

```{.python .input #resnet-resnet-model-1}
%%tab mxnet
class ResNet(d2l.Classifier):
    def stem(self):
        net = nn.HybridSequential()
        net.add(nn.Conv2D(64, kernel_size=7, strides=2, padding=3,
                          use_bias=False),
                nn.BatchNorm(), nn.Activation('relu'),
                nn.MaxPool2D(pool_size=3, strides=2, padding=1))
        return net
```

```{.python .input #resnet-resnet-model-1}
%%tab pytorch
class ResNet(d2l.Classifier):
    def stem(self):
        return nn.Sequential(
            nn.LazyConv2d(64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.LazyBatchNorm2d(), nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1))

    weight_init = DeepNet.weight_init  # He initialization
```

```{.python .input #resnet-resnet-model-1}
%%tab tensorflow
class ResNet(d2l.Classifier):
    def stem(self):
        return tf.keras.models.Sequential([
            tf.keras.layers.ZeroPadding2D(3),  # Pad every side
            tf.keras.layers.Conv2D(64, kernel_size=7, strides=2,
                                   use_bias=False,
                                   kernel_initializer=he_init()),
            tf.keras.layers.BatchNormalization(momentum=0.9, epsilon=1e-5),
            tf.keras.layers.Activation('relu'),
            tf.keras.layers.ZeroPadding2D(1),  # Zeros are safe after a ReLU
            tf.keras.layers.MaxPool2D(pool_size=3, strides=2)])
```

```{.python .input #resnet-resnet-model-1}
%%tab jax
class ResNet(d2l.Classifier):
    def __init__(self, arch, lr=0.1, num_steps=4690, num_classes=10,
                 in_channels=1, rngs=None):
        super().__init__()
        self.save_hyperparameters(ignore=['rngs'])
        rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
        self.net = self.create_net(in_channels, rngs)

    def stem(self, in_channels, rngs):
        he = nnx.initializers.variance_scaling(2.0, 'fan_in', 'normal')
        return nnx.Sequential(
            nnx.Conv(in_channels, 64, kernel_size=(7, 7), strides=(2, 2),
                     padding=3, use_bias=False, kernel_init=he, rngs=rngs),
            nnx.BatchNorm(64, momentum=0.9, use_fast_variance=False,
                          rngs=rngs), nnx.relu, max_pool)

def max_pool(X):  # 3x3 windows, stride 2, padding 1 on every side
    return nnx.max_pool(X, window_shape=(3, 3), strides=(2, 2),
                        padding=((1, 1), (1, 1)))
```

*body* 由四个 *stage* 组成，每个 stage 在固定的通道宽度上堆叠 `num_residuals` 个
残差块。由于 stem 已经把输入下采样到四分之一，stage 1 保持其分辨率和 64 个通道不
变；随后的每个 stage 都以一个步幅 2 的投影块开场，把高宽减半、通道数翻倍。`stage`
方法构建这样一个 stage。

```{.python .input #resnet-resnet-model-2}
%%tab mxnet
@d2l.add_to_class(ResNet)
def stage(self, num_residuals, num_channels, first_block=False):
    blk = nn.HybridSequential()
    for i in range(num_residuals):
        if i == 0 and not first_block:
            blk.add(Residual(num_channels, use_1x1conv=True, strides=2))
        else:
            blk.add(Residual(num_channels))
    return blk
```

```{.python .input #resnet-resnet-model-2}
%%tab pytorch
@d2l.add_to_class(ResNet)
def stage(self, num_residuals, num_channels, first_block=False):
    blk = []
    for i in range(num_residuals):
        if i == 0 and not first_block:
            blk.append(Residual(num_channels, use_1x1conv=True, strides=2))
        else:
            blk.append(Residual(num_channels))
    return nn.Sequential(*blk)
```

```{.python .input #resnet-resnet-model-2}
%%tab tensorflow
@d2l.add_to_class(ResNet)
def stage(self, num_residuals, num_channels, first_block=False):
    blk = tf.keras.models.Sequential()
    for i in range(num_residuals):
        if i == 0 and not first_block:
            blk.add(Residual(num_channels, use_1x1conv=True, strides=2))
        else:
            blk.add(Residual(num_channels))
    return blk
```

```{.python .input #resnet-resnet-model-2}
%%tab jax
@d2l.add_to_class(ResNet)
def stage(self, num_residuals, num_channels, in_channels,
          first_block=False, rngs=None):
    blk = []
    for i in range(num_residuals):
        if i == 0 and not first_block:
            blk.append(Residual(num_channels, use_1x1conv=True,
                                strides=(2, 2), in_channels=in_channels,
                                rngs=rngs))
        else:
            blk.append(Residual(num_channels, in_channels=in_channels,
                                rngs=rngs))
        in_channels = num_channels
    return nnx.Sequential(*blk)
```

完成整个模型的是 *head*：沿用 NiN 和 GoogLeNet 的做法，全局平均池化之后接一个线性分类器层。与 `VGG` 一样，`arch` 参数为每个 stage 指定 `(num_residuals, num_channels)`，所有卷积和线性权重使用 He 初始化，输出层中唯一的偏置从零开始。

```{.python .input #resnet-resnet-model-3}
%%tab mxnet
@d2l.add_to_class(ResNet)
def __init__(self, arch, lr=0.1, num_steps=4690, num_classes=10):
    super(ResNet, self).__init__()
    self.save_hyperparameters()
    self.net = nn.HybridSequential()
    self.net.add(self.stem())
    for i, b in enumerate(arch):
        self.net.add(self.stage(*b, first_block=(i==0)))
    self.net.add(nn.GlobalAvgPool2D(), nn.Dense(num_classes))
    self.net.initialize(init.MSRAPrelu('in', 0))  # He initialization
    self.net.hybridize()  # Compile the network into one graph
```

```{.python .input #resnet-resnet-model-3}
%%tab pytorch
@d2l.add_to_class(ResNet)
def __init__(self, arch, lr=0.1, num_steps=4690, num_classes=10):
    super(ResNet, self).__init__()
    self.save_hyperparameters()
    self.net = nn.Sequential(self.stem())
    for i, b in enumerate(arch):
        self.net.add_module(f'stage{i+1}', self.stage(*b, first_block=(i==0)))
    self.net.add_module('head', nn.Sequential(
        nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(),
        nn.LazyLinear(num_classes)))
```

```{.python .input #resnet-resnet-model-3}
%%tab tensorflow
@d2l.add_to_class(ResNet)
def __init__(self, arch, lr=0.1, num_steps=4690, num_classes=10):
    super(ResNet, self).__init__()
    self.save_hyperparameters()
    self.net = self.stem()
    for i, b in enumerate(arch):
        self.net.add(self.stage(*b, first_block=(i==0)))
    self.net.add(tf.keras.models.Sequential([
        tf.keras.layers.GlobalAvgPool2D(),
        tf.keras.layers.Dense(num_classes, kernel_initializer=he_init())]))
```

```{.python .input #resnet-resnet-model-3}
%%tab jax
@d2l.add_to_class(ResNet)
def create_net(self, in_channels, rngs):
    layers = [self.stem(in_channels, rngs)]
    stage_channels = 64
    for i, (num_residuals, num_channels) in enumerate(self.arch):
        layers.append(self.stage(num_residuals, num_channels, stage_channels,
                                 first_block=(i == 0), rngs=rngs))
        stage_channels = num_channels
    layers.append(nnx.Sequential(
        global_avg_pool,
        nnx.Linear(stage_channels, self.num_classes, rngs=rngs,
                   kernel_init=nnx.initializers.variance_scaling(
                       2.0, 'fan_in', 'normal'))))
    return nnx.Sequential(*layers)
```

四个 stage 各放两个残差块便得到 *ResNet-18*：四个 stage $\times$ 每块四个 $3 \times 3$ 卷积（不算 $1 \times 1$ 的捷径投影），加上 $7 \times 7$ 的 stem 卷积和最后的线性层，共 18 个参数化层。ResNet-34 在每个 stage 使用 `(3, 4, 6, 3)` 个块，而更深的成员（ResNet-50、-101、-152）换用三层*bottleneck* 块（$1 \times 1 \to 3 \times 3 \to 1 \times 1$），后者恰好是下面介绍的 ResNeXt 块的单组特例。:numref:`fig_resnet18` 从头到尾图示了 ResNet-18。

![ResNet-18：一个 $7\times 7$ 卷积 stem，四个 stage 各两个残差块（stage 2、3、4 的第一个块把分辨率减半、通道数翻倍），以及一个由全局平均池化和一个全连接层组成的 head。形状对应 $96 \times 96$ 的输入。](../img/arch-resnet18.svg)
:label:`fig_resnet18`

```{.python .input #resnet-resnet-model-4}
%%tab mxnet, pytorch, tensorflow
class ResNet18(ResNet):
    def __init__(self, lr=0.1, num_steps=4690, num_classes=10):
        super().__init__(((2, 64), (2, 128), (2, 256), (2, 512)),
                         lr, num_steps, num_classes)
```

```{.python .input #resnet-resnet-model-4}
%%tab jax
class ResNet18(ResNet):
    def __init__(self, lr=0.1, num_steps=4690, num_classes=10, in_channels=1,
                 rngs=None):
        super().__init__(((2, 64), (2, 128), (2, 256), (2, 512)),
                         lr, num_steps, num_classes, in_channels, rngs)
```

让我们追踪一张单通道 $96 \times 96$ 图像在 ResNet-18 中的张量形状，看分辨率逐级下降、通道宽度向全局平均池化逐级扩张。

```{.python .input #resnet-resnet-model-5}
%%tab mxnet, pytorch
ResNet18().layer_summary((1, 1, 96, 96))
```

```{.python .input #resnet-resnet-model-5}
%%tab tensorflow
ResNet18().layer_summary((1, 96, 96, 1))
```

```{.python .input #resnet-resnet-model-5}
%%tab jax
ResNet18().layer_summary((1, 96, 96, 1))
```

### 训练

要训练 `ResNet18`，我们先通过 `configure_optimizers` 挂上 `DeepNet` 的余弦预热 SGD 调度。

```{.python .input #resnet-training-schedule}
ResNet.configure_optimizers = DeepNet.configure_optimizers  # Same schedule
```

我们把 `ResNet18` 拟合到调整为 $96 \times 96$ 的 Fashion-MNIST 上，训练 10 个 epoch，批量大小 128、峰值学习率 `lr=0.1`。

```{.python .input #resnet-training}
data = d2l.FashionMNIST(batch_size=128, resize=(96, 96))
model = ResNet18(lr=0.1, num_steps=10 * len(data.train_dataloader()))
trainer = d2l.Trainer(max_epochs=10, num_gpus=1)
trainer.fit(model, data)
```

读取 `trainer.history['val_acc']` 的最后一项，即得到 10 个 epoch 余弦调度结束时的验证精度。

```{.python .input #resnet-training-readout}
round(trainer.history['val_acc'][-1], 3)  # Validation accuracy after 10 epochs
```

10 个 epoch 后，ResNet-18 达到约 93% 的验证精度（最后三个 epoch 波动不到一个百分
点）——与 :numref:`sec_blocks` 中的四分之一宽度 VGG 相当，而参数量只有它的四分之
一，且输入是 $96 \times 96$ 而非 $224 \times 224$ 像素。和往常一样，对这种架构、
归一化和输入分辨率同时改变的单次跨家族比较，我们应当小心、不要过度解读；残差连
接价值的干净证明，仍在于 :numref:`subsec_plain_residual` 中 20 层与 56 层的成对
实验。

还要注意一个经典的过拟合迹象：ResNet-18 把训练损失压到 0.01 以下，而验证损失在
头几个 epoch 之后便停在 0.27 附近。用 1120 万个参数去拟合 60000 张灰度服饰图像，
记住训练集很容易；要缩小这一泛化差距需要更强的数据增强和正则化，我们将在
:numref:`sec_training_recipes` 中系统地解决。

## ResNeXt 与 DenseNet

残差连接规定了块*如何*前传它的输入——把它加到块的可学习变换上。两个著名的后继
者保留了捷径接线的精髓，同时修改了块本身：*ResNeXt* 重新设计块的内部卷积，在不
增加计算的情况下增加通道宽度；*DenseNet* 则用通道拼接取代相加式捷径。在
:numref:`sec_cnn-design` 中探索系统化的网络设计空间时，我们会再次讨论 ResNeXt
块。

### ResNeXt
:label:`subsec_resnext`

更宽的层能学到更丰富的表示，但把 $c_\textrm{i}$ 个通道映射到 $c_\textrm{o}$ 个通
道的标准卷积，其代价随 $c_\textrm{i} c_\textrm{o}$ �长（:numref:`sec_channels`），
所以宽度加倍会使权重和算术量都变成四倍。*ResNeXt*
:cite:`Xie.Girshick.Dollar.ea.2017` 把 GoogLeNet 的多分支 Inception 思想
（:numref:`sec_googlenet`）改造成完全统一的结构：每个分支都具有完全相同的拓扑。

具体来说，*分组卷积*把 $c_\textrm{i}$ 个输入通道分成 $g$ 个不相交的组、每组
$c_\textrm{i}/g$ 个通道，并把每组独立地卷积成 $c_\textrm{o}/g$ 个输出通道（假设
$g$ 同时整除 $c_\textrm{i}$ 和 $c_\textrm{o}$）。每组需要一个大小为
$(c_\textrm{i}/g) \times (c_\textrm{o}/g) \times k \times k$ 的核，使全部 $g$ 组
的总参数量和乘加次数都缩减为 $1/g$：从 $c_\textrm{i} c_\textrm{o} k^2$ 降到
$c_\textrm{i} c_\textrm{o} k^2 / g$。（实践中，实际运行速度的提升通常小于 $g$，
因为内存流量不会像算术量那样同比例缩减；我们将在
:numref:`sec_efficient_cnns` 中考察这一区别。）历史上，分组卷积首次出现在
AlexNet :cite:`Krizhevsky.Sutskever.Hinton.2012` 中：它把五个卷积层中的三个分成
两组，以适配两块 GPU。

由于独立的组无法自行交换信息，ResNeXt 块（:numref:`fig_resnext_block`）把一个分
组的 $3 \times 3$ 卷积夹在两个稠密的 $1 \times 1$ 卷积之间：第一个把 $c$ 个输入
通道投影到 $b$ 个*bottleneck*通道，第二个再投影回 $c$ 个通道，从而在所有组之间混
合信息。两个 $1 \times 1$ 层使用 $2cb$ 个权重，分组的 $3 \times 3$ 层使用
$9b^2/g$ 个。下采样时，步幅 2 的那一步放在 $3 \times 3$ 卷积上而非第一个 $1 \times
1$ 投影上，捷径则与 `Residual` 一致。

要看看"匹配代价下更宽"在数字上是什么样子，把标准的 ResNet-50 bottleneck 块（$c
= 256$、$b = 64$、$g = 1$，使用 $2 \cdot 256 \cdot 64 + 9 \cdot 64^2 = 69{,}632$
个权重）与 :numref:`fig_resnext_block` 的 ResNeXt 块（$b = 128$、$g = 32$，使用
$2 \cdot 256 \cdot 128 + 9 \cdot 128^2/32 = 70{,}144$ 个权重）作比较：bottleneck
内部宽度翻倍，权重却只多不到 1%。在 ImageNet 上，这一简单的改变把 ResNet-50 的
top-1 错误率从 23.9% 降到 22.2% :cite:`Xie.Girshick.Dollar.ea.2017`。

![ResNeXt 块：一个带 $\mathit{g}$ 组的分组 $3 \times 3$ 卷积，夹在两个跨组混合信息的 $1 \times 1$ 卷积之间。图中块的 $\mathit{c} = 256$ 个通道、$\mathit{b} = 128$ 个 bottleneck 通道、$\mathit{g} = 32$ 组每组四通道。](../img/arch-resnext-block.svg)
:label:`fig_resnext_block`

下面的 `ResNeXtBlock` 接受输出宽度 `num_channels`（$c$）、组数 `groups`（$g$）和
bottleneck 比例 `bot_mul`（$b/c$）。与 `Residual` 一样，传入 `strides=2` 会把高
宽减半，并自动启用 $1 \times 1$ 的捷径投影。

```{.python .input #resnet-resnext-1}
%%tab mxnet
class ResNeXtBlock(nn.HybridBlock):  #@save
    """The ResNeXt block."""
    def __init__(self, num_channels, groups, bot_mul,
                 use_1x1conv=False, strides=1):
        super().__init__()
        bot_channels = int(round(num_channels * bot_mul))
        # No conv biases: the batch normalization after each conv removes them
        self.conv1 = nn.Conv2D(bot_channels, kernel_size=1, padding=0,
                               strides=1, use_bias=False)
        self.conv2 = nn.Conv2D(bot_channels, kernel_size=3, padding=1,
                               strides=strides, groups=groups, use_bias=False)
        self.conv3 = nn.Conv2D(num_channels, kernel_size=1, padding=0,
                               strides=1, use_bias=False)
        self.bn1 = nn.BatchNorm()
        self.bn2 = nn.BatchNorm()
        self.bn3 = nn.BatchNorm()
        # Auto-enable 1x1 conv when downsampling so the residual shape matches.
        if use_1x1conv or strides != 1:
            self.conv4 = nn.Conv2D(num_channels, kernel_size=1,
                                   strides=strides, use_bias=False)
            self.bn4 = nn.BatchNorm()
        else:
            self.conv4 = None

    def forward(self, X):
        Y = npx.relu(self.bn1(self.conv1(X)))
        Y = npx.relu(self.bn2(self.conv2(Y)))
        Y = self.bn3(self.conv3(Y))
        if self.conv4:
            X = self.bn4(self.conv4(X))
        return npx.relu(Y + X)
```

```{.python .input #resnet-resnext-1}
%%tab pytorch
class ResNeXtBlock(nn.Module):  #@save
    """The ResNeXt block."""
    def __init__(self, num_channels, groups, bot_mul, use_1x1conv=False,
                 strides=1):
        super().__init__()
        bot_channels = int(round(num_channels * bot_mul))
        # No conv biases: the batch normalization after each conv removes them
        self.conv1 = nn.LazyConv2d(bot_channels, kernel_size=1, stride=1,
                                   bias=False)
        self.conv2 = nn.LazyConv2d(bot_channels, kernel_size=3,
                                   stride=strides, padding=1,
                                   groups=groups, bias=False)
        self.conv3 = nn.LazyConv2d(num_channels, kernel_size=1, stride=1,
                                   bias=False)
        self.bn1 = nn.LazyBatchNorm2d()
        self.bn2 = nn.LazyBatchNorm2d()
        self.bn3 = nn.LazyBatchNorm2d()
        # Auto-enable 1x1 conv when downsampling so the residual shape matches.
        if use_1x1conv or strides != 1:
            self.conv4 = nn.LazyConv2d(num_channels, kernel_size=1,
                                       stride=strides, bias=False)
            self.bn4 = nn.LazyBatchNorm2d()
        else:
            self.conv4 = None

    def forward(self, X):
        Y = F.relu(self.bn1(self.conv1(X)))
        Y = F.relu(self.bn2(self.conv2(Y)))
        Y = self.bn3(self.conv3(Y))
        if self.conv4:
            X = self.bn4(self.conv4(X))
        return F.relu(Y + X)
```

```{.python .input #resnet-resnext-1}
%%tab tensorflow
class ResNeXtBlock(tf.keras.Model):  #@save
    """The ResNeXt block."""
    def __init__(self, num_channels, groups, bot_mul, use_1x1conv=False,
                 strides=1):
        super().__init__()
        bot_channels = int(round(num_channels * bot_mul))
        # He initialization, one initializer instance per layer; no conv
        # biases, since the batch normalization after each conv removes them
        he = lambda: tf.keras.initializers.VarianceScaling(
            2.0, 'fan_in', 'untruncated_normal')
        self.conv1 = tf.keras.layers.Conv2D(bot_channels, 1, strides=1,
            use_bias=False, kernel_initializer=he())
        self.conv2 = tf.keras.Sequential([  # Pad 1 on every side
            tf.keras.layers.ZeroPadding2D(1),
            tf.keras.layers.Conv2D(bot_channels, 3, strides=strides,
                                   groups=groups, use_bias=False,
                                   kernel_initializer=he())])
        self.conv3 = tf.keras.layers.Conv2D(num_channels, 1, strides=1,
            use_bias=False, kernel_initializer=he())
        # Running averages decay 0.9 and epsilon 1e-5 (the Keras defaults are
        # 0.99 and 1e-3)
        bn = lambda: tf.keras.layers.BatchNormalization(momentum=0.9,
                                                        epsilon=1e-5)
        self.bn1, self.bn2, self.bn3 = bn(), bn(), bn()
        # Auto-enable 1x1 conv when downsampling so the residual shape matches.
        if use_1x1conv or strides != 1:
            self.conv4 = tf.keras.layers.Conv2D(num_channels, 1,
                strides=strides, use_bias=False, kernel_initializer=he())
            self.bn4 = bn()
        else:
            self.conv4 = None

    def call(self, X):
        Y = tf.keras.activations.relu(self.bn1(self.conv1(X)))
        Y = tf.keras.activations.relu(self.bn2(self.conv2(Y)))
        Y = self.bn3(self.conv3(Y))
        if self.conv4:
            X = self.bn4(self.conv4(X))
        return tf.keras.activations.relu(Y + X)
```

```{.python .input #resnet-resnext-1}
%%tab jax
class ResNeXtBlock(nnx.Module):  #@save
    """The ResNeXt block."""
    def __init__(self, num_channels, groups, bot_mul, use_1x1conv=False,
                 strides=(1, 1), in_channels=None, rngs=None):
        in_channels = num_channels if in_channels is None else in_channels
        strides = (strides, strides) if isinstance(strides, int) else strides
        rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
        bot_channels = int(round(num_channels * bot_mul))
        # He initialization; no conv biases, since the batch normalization
        # after each conv removes them
        he = nnx.initializers.variance_scaling(2.0, 'fan_in', 'normal')
        self.conv1 = nnx.Conv(in_channels, bot_channels, kernel_size=(1, 1),
                              strides=(1, 1), use_bias=False,
                              kernel_init=he, rngs=rngs)
        self.conv2 = nnx.Conv(bot_channels, bot_channels,
                              kernel_size=(3, 3), strides=strides,
                              padding=1, feature_group_count=groups,
                              use_bias=False, kernel_init=he, rngs=rngs)
        self.conv3 = nnx.Conv(bot_channels, num_channels, kernel_size=(1, 1),
                              strides=(1, 1), use_bias=False,
                              kernel_init=he, rngs=rngs)
        # Running averages decay 0.9 and a two-pass variance (the Flax
        # defaults are 0.99 and a one-pass variance)
        bn = lambda n: nnx.BatchNorm(n, momentum=0.9, use_fast_variance=False,
                                     rngs=rngs)
        self.bn1, self.bn2 = bn(bot_channels), bn(bot_channels)
        self.bn3 = bn(num_channels)
        # Auto-enable 1x1 conv when downsampling so the residual shape matches.
        if use_1x1conv or any(s != 1 for s in strides):
            self.conv4 = nnx.Conv(in_channels, num_channels,
                                  kernel_size=(1, 1), strides=strides,
                                  use_bias=False, kernel_init=he, rngs=rngs)
            self.bn4 = bn(num_channels)
        else:
            self.conv4 = None

    def __call__(self, X):
        Y = nnx.relu(self.bn1(self.conv1(X)))
        Y = nnx.relu(self.bn2(self.conv2(Y)))
        Y = self.bn3(self.conv3(Y))
        if self.conv4:
            X = self.bn4(self.conv4(X))
        return nnx.relu(Y + X)
```

让我们检验一个 32 通道、16 组、`bot_mul=1` 的块是否保持输入张量的形状。

```{.python .input #resnet-resnext-2}
%%tab mxnet
blk = ResNeXtBlock(32, 16, 1)
blk.initialize()
X = d2l.randn(4, 32, 96, 96)
blk(X).shape
```

```{.python .input #resnet-resnext-2}
%%tab pytorch
blk = ResNeXtBlock(32, 16, 1)
X = d2l.randn(4, 32, 96, 96)
blk(X).shape
```

```{.python .input #resnet-resnext-2}
%%tab tensorflow
blk = ResNeXtBlock(32, 16, 1)
X = d2l.normal((4, 96, 96, 32))
blk(X).shape
```

```{.python .input #resnet-resnext-2}
%%tab jax
blk = ResNeXtBlock(32, 16, 1)
X = jax.random.normal(d2l.get_key(), (4, 96, 96, 32))
blk(X).shape
```

### DenseNet
:label:`sec_densenet`

残差块把输出求和回输入（$\mathbf{x}_k = \mathbf{x}_{k-1} +
g_k(\mathbf{x}_{k-1})$），保持通道宽度不变并把新旧特征融合在一起；*DenseNet*（密
集卷积网络）:cite:`Huang.Liu.Van-Der-Maaten.ea.2017` 则把每一层的输出沿通道维度
*拼接*到输入上：

$$
\mathbf{x}_k = \left[\mathbf{x}_{k-1}, f_k(\mathbf{x}_{k-1})\right],
$$

其中 $[\cdot, \cdot]$ 表示按通道拼接。任何东西都不会被覆盖：$\mathbf{x}_k$ 同时保
留了块的原始输入和之前所有 $k$ 层的输出，把块中的每一层直接连接到每一个更早的
层。:numref:`fig_densenet_block` 图示了一个两层的密集块。

![一个两层、增长率为 32 的密集块。每层把自己的 32 个输出通道追加到其输入上，因此 64 通道的输入增长到 96 再到 128，且每层都能看到之前所有层的输出。](../img/arch-densenet-block.svg)
:label:`fig_densenet_block`

在密集块内部，每个卷积采用预激活顺序（批归一化 $\to$ ReLU $\to$ 无偏置卷积），
这在下面的习题中针对 ResNet 探讨过。每层追加的新通道数（
:numref:`fig_densenet_block` 中为 32）称为*增长率*（growth rate）。由于通道宽度
在每个密集块内部线性增长，DenseNet 在相邻块之间插入一个*过渡层*——用 $1 \times
1$ 卷积压缩通道数，用步幅 2 的平均池化把高宽减半。一个完整的 DenseNet 堆叠四个由
过渡层分隔的密集块，与 ResNet-18 的四个 stage 相呼应（习题
:exref:`ex_resnet-densenet` 将带你构建并训练一个）。

DenseNet 用更少的参数达到了 ResNet 的 ImageNet 精度，其作者把这一优势归功于大量
的特征复用。然而它的实际缺点是激活内存。尽管*不同*特征图的数量随块深线性增长，
直接的实现却在每一层都分配一个新的、更宽的拼接张量（及其归一化副本）并为反向传播
缓存它们，使内存使用随深度*二次方*增长——除非专门的实现在反向传播时重算中间张
量 :cite:`pleiss2017memory`。相加式残差捷径则完全避免了这种内存开销——这是相加
式跳连成为深度学习通用默认选择的一个关键原因。

尽管如此，拼接式跳连在一个主要架构家族中依然居于核心地位：用于图像分割的
*U-Net* :cite:`Ronneberger.Fischer.Brox.2015`，它逐级下采样图像，再上采样回全分
辨率，并把每个上采样后的特征图与编码器路径中匹配的高分辨率图拼接。由于拼接只在
每个空间尺度上发生一次而非每层都发生，内存保持适中；同一 U-Net 骨干后来又支撑起
了现代图像扩散模型（:numref:`sec_diffusion-images`）。

## 小结

令人惊讶的是，在一个朴素的批归一化网络中堆叠更多层，可能反而*增加*训练损失——尽
管更深架构的函数类严格包含较浅的那个。残差块通过学习一个相加的修正量
$\mathbf{x} + g(\mathbf{x})$ 解决了这个退化问题：恒等映射现在位于 $g = 0$ 处，随
着深度增长，捷径让梯度保持连贯、损失面保持平滑。在 Fashion-MNIST 上，56 层朴素网
络训练得比 20 层的更差，而有了残差捷径后，56 层模型训练得更好。把残差块与批归一
化一起排成四个 stage，便得到 ResNet-18（10 个 epoch 后在 Fashion-MNIST 上约 93%
的验证精度），并能平稳地扩展到 150 层以上。ResNeXt 通过分组卷积在匹配的代价下加
宽 bottleneck 块，而 DenseNet 以更高的内存代价用特征拼接取代相加式捷径。此后，残
差连接已成为几乎所有现代架构不可或缺的骨干，包括 :numref:`chap_transformers` 的
Transformer。

## Exercises

1. **Inception 块对比残差块。** 在 GoogLeNet 的 `arch`（:numref:`sec_googlenet`）中，中间 stage 的第二个块各分支宽度为 $c_1 = 160$、$c_2 = (112, 224)$、$c_3 = (24, 64)$、$c_4 = 64$，把 512 个输入通道映射到 512 个输出通道。将它与一个带恒等捷径的 512 通道 `Residual` 块作比较：
    1. 数一数两个块各自每个输出像素的卷积权重数和乘加次数（忽略偏置和批归一化参数）。
    1. 分支输出为零的 `Residual` 块在非负输入上计算恒等映射（只要块紧跟 ReLU，输入就是非负的）；检查当 `conv2` 置零时 `bn2` 在训练和预测模式下的输出，并指出哪些 `bn2` 参数能使该块在两种模式下都是严格的恒等映射。是否存在任何参数取值能使四分支的 Inception 块在非负输入上计算恒等映射？

1. **预激活顺序。** :citet:`He.Zhang.Ren.ea.2016*1` 把批归一化和 ReLU 移到每个卷积*之前*（$\textrm{BN} \to \textrm{ReLU} \to \textrm{Conv}$），并去掉了相加后的 ReLU，于是每个块计算 $\mathbf{x}_k = \mathbf{x}_{k-1} + g_k(\mathbf{x}_{k-1})$ 时保留了一条未被触碰的恒等高速路（与 :numref:`sec_densenet` 中 DenseNet 块内部使用的顺序相同）。
    1. 对 $K$ 个堆叠的预激活块，用 $\mathbf{x}_0$ 和各分支输出表示 $\mathbf{x}_K$，并证明雅可比矩阵 $\partial \mathbf{x}_K / \partial \mathbf{x}_0$ 作为加项含有精确的单位矩阵 $\mathbf{I}$。
    1. 对 $K$ 个标准的后激活 `Residual` 块（每个在相加后再施加 ReLU），$\partial \mathbf{x}_K / \partial \mathbf{x}_0$ 中的 $\mathbf{I}$ 被什么因子取代？

1. [code] **朴素网络的梯度。** ● :citet:`He.Zhang.Ren.ea.2016` 指出，带批归一化的朴素网络尽管随深度退化，却不受梯度消失之苦。在 :numref:`subsec_plain_residual` 的四个 20 层和 56 层网络上验证这一点：
    1. 在初始化时和训练 1 个 epoch 后，在一个小批量上计算损失梯度，并对全部四个网络绘制每个卷积层权重梯度的 Frobenius 范数随层号的变化。56 层朴素网络的梯度是否朝输入方向消失？
    1. 把 56 层朴素网络训练 20 个 epoch 而非 5 个。它的训练损失能追上 20 层朴素网络吗？

1. [code] **ResNet-34 与 ResNet-50 的 bottleneck。** ● :citet:`He.Zhang.Ren.ea.2016` 的表 1 按 stage 深度和块类型定义了从 ResNet-18 到 ResNet-152。
    1. 用 `ResNet` 构建 ResNet-34（`arch=((3, 64), (4, 128), (6, 256), (3, 512))`），并把它的参数量与 `ResNet18` 比较。
    1. ResNet-50 把两层的 `Residual` 块换成了三层 bottleneck 块（$1 \times 1$ 把宽度缩减 $4\times$、$3 \times 3$、再 $1 \times 1$ 恢复宽度——用 `groups=1, bot_mul=0.25` 的 `ResNeXtBlock` 即可实现），stage 输出宽 $4\times$，为 `(256, 512, 1024, 2048)`。比较宽度为 $4c$ 的一个 ResNet-50 bottleneck 块与宽度为 $c$ 的一个 ResNet-34 `Residual` 块的参数量和乘加次数，然后在 `ResNet` 的子类中覆写 `stage` 以构建 ResNet-50，并验证其总参数量。

1. [code] **ResNet-D 下采样捷径。** 在步幅 2 的 `Residual` 块中，$1 \times 1$ 步幅 2 的捷径卷积每四个空间位置只采样一个，丢弃另外三个。:citet:`He.Zhang.Zhang.ea.2019` 用 $2 \times 2$ 步幅 2 平均池化加一个步幅 1 的 $1 \times 1$ 卷积和批归一化取代了它。在 `Residual` 的子类中实现这个 ResNet-D 捷径，确认它不改变输出形状和参数量，并在多次运行中比较其 10-epoch Fashion-MNIST 验证精度与 `ResNet18` 的差异。

1. [code] **预激活 ResNet-18。** ● 把 :citet:`He.Zhang.Ren.ea.2016*1` 的预激活块实现为 `Residual` 的一个变体，在 `ResNet` 的子类中覆写 `stage` 来堆叠它，并将其训练曲线与 `ResNet18` 比较。

1. [code] **DenseNet。** ● 构建并训练 :numref:`sec_densenet` 的 DenseNet，然后核算它的参数量和激活内存。
    1. 实现一个 `DenseBlock`：施加 `num_convs` 个 $(\textrm{BN} \to \textrm{ReLU} \to \text{无偏置的 } \textrm{Conv}_{3\times 3})$ 单元，并把每层 `growth_rate` 个通道的输出沿通道轴拼接到其输入上；再配上过渡层 $(\textrm{BN} \to \textrm{ReLU} \to \text{无偏置的 } \textrm{Conv}_{1\times 1} \to \textrm{AvgPool}_{2\times 2, s=2})$。在 3 通道输入上检查：有 2 个卷积、增长率 10 的密集块返回 $3 + 10 + 10 = 23$ 个通道，而 10 通道的过渡层把通道数降到 10、高宽减半。
    1. 用 `ResNet` 的 stem、四个各含 4 个卷积且增长率 32 的密集块、在相邻密集块之间把通道减半的过渡层，以及 `ResNet` head 之前的 $\textrm{BN} \to \textrm{ReLU}$，组装出一个 DenseNet。在 $96 \times 96$ Fashion-MNIST 上训练它，并把它的参数量、验证精度和每 epoch 耗时与 `ResNet18` 比较。
    1. 考虑一个密集块：$c$ 通道输入上 $n$ 个卷积各输出 $r$ 个通道；对比 $n$ 个宽度恒为 $c$ 的 `Residual` 块。在一个为反向传播保留所有拼接输入张量的朴素实现中，第 $i$ 个卷积要消耗多少个通道？它们在 $i = 1, \ldots, n$ 上的总和是多少？把这一总和与 $n$ 个残差块保留的 $2nc$ 个通道、以及 :citet:`pleiss2017memory` 为 $c = 64, r = 32, n = 6$ 存储的 $c + nr$ 个不同通道作比较。
   :exlabel:`ex_resnet-densenet`

:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/85)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/86)
:end_tab:

:begin_tab:`tensorflow`
[Discussions](https://d2l.discourse.group/t/8737)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/18006)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §7.4]{.kicker}

Residual Networks: ResNet, ResNeXt, and DenseNet<br>**退化悖论 · 嵌套函数类 · 相加式捷径 · ResNet-18 · 分组卷积与拼接**
:::
:::

::: {.slide title="深朴素网络中的退化悖论"}
[动机与优化谜题]{.kicker}

::: {.cols .vc}
::: {.col}
- **更深的朴素网络把训练数据拟合得更差：** 56 层朴素卷积网络的*训练*损失（约 $0.28$）高于 20 层朴素卷积网络（$0.20$），过拟合被排除。
- **构造性的存在性证明：** 照抄 20 层网络并把剩余 36 层设为恒等 $f(\mathbf{x}) = \mathbf{x}$，即证明存在 $\le 0.20$ 的更深解——SGD 只是无法在朴素的非线性层上逼近 $f(\mathbf{x}) = \mathbf{x}$。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-degradation-paradox
:::
:::
:::

::: {.slide title="嵌套函数类保证单调改进"}
[理论框架]{.kicker}

考虑一列试图逼近目标映射 $f^*$ 的模型家族 $\mathcal{F}_1, \mathcal{F}_2, \ldots, \mathcal{F}_K$：

::: {.cols .vc}
::: {.col}
- **不嵌套的类（$\mathcal{F} \not\subseteq \mathcal{F}'$）：** 扩大一层而不保留既有映射，会使整个类漂离 $f^*$。
- **嵌套的类（$\mathcal{F} \subseteq \mathcal{F}'$）：** 保证可达到的最优损失不随深度变差：
  $$\mathcal{F} \subseteq \mathcal{F}' \implies \min_{f \in \mathcal{F}'} L(f) \le \min_{f \in \mathcal{F}} L(f)$$
- **优化鸿沟：** 朴素层 $\textrm{ReLU}(\textrm{BN}(\mathbf{W}\mathbf{x}))$ 在 $\mathbf{x} \ge 0$ 上*能够*表示 $\mathbf{x}$，所以朴素类在理论上嵌套——但恒等映射落在了一个难以企及的内部权重构型上，SGD 到达不了。
:::

::: {.col .fig}
![](../img/functionclasses.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="残差块：学习相对恒等的修正"}
[残差块]{.kicker}

残差块不强迫堆叠的块直接参数化目标映射 $f(\mathbf{x})$，而是学习*残差*修正 $g(\mathbf{x}) = f(\mathbf{x}) - \mathbf{x}$，并通过捷径连接把输入加回来：

::: {.cols .vc}
::: {.col}
- **恒等映射位于原点（$g(\mathbf{x}) = \mathbf{0}$）：**
  $$f(\mathbf{x}) = \mathbf{x} + g(\mathbf{x})$$
- **把块化为恒等轻而易举：** 把块的变换驱动到 $\mathbf{x}$，只需把残差分支 $g$ 的权重（或最后的 BatchNorm 缩放 $\gamma_2, \beta_2$）推向零。
- **围绕恒等的预条件化：** 即使 $g(\mathbf{x}) \neq \mathbf{0}$，在 $\mathbf{x}$ 附近学习小的微扰修正，也比从零开始学习一个近似恒等的完整坐标变换好调理得多。
:::

::: {.col .fig}
![](../img/arch-residual-concept.svg){.nostretch width=82%}
:::
:::
:::

::: {.slide title="跨越深度的恒等梯度高速路"}
[反向雅可比分析]{.kicker}

::: {.cols .vc}
::: {.col}
$$\frac{\partial L}{\partial \mathbf{x}_\ell} = \frac{\partial L}{\partial \mathbf{x}_L} \left(\mathbf{I} + \frac{\partial}{\partial \mathbf{x}_\ell} \sum_{k=\ell+1}^L g_k(\mathbf{x}_{k-1})\right)$$

- **相加的单位矩阵 $\mathbf{I}$：** 展开 $\mathbf{x}_L = \mathbf{x}_\ell + \sum g_k$，把上游梯度 $\partial L / \partial \mathbf{x}_L$ 直接送回早期层 $\mathbf{x}_\ell$，而无需穿过中间权重矩阵相乘。
:::

::: {.col .fig}
@fig:ch07-mcnn-residual-gradient-highway
:::
:::
:::

::: {.slide title="恒等捷径对比 1×1 投影捷径"}
[块拓扑]{.kicker}

ResNet 基础的 `Residual` 块堆叠两个不带偏置的 $3\times 3$ 卷积（配批归一化），在第二个 ReLU 之前加上捷径，并在维度变化时使用 $1\times 1$ 投影：

::: {.cols .vc}
::: {.col}
- **恒等捷径（左，形状相同）：** 当 $c_{\textrm{o}} = c_{\textrm{i}}$ 且步幅 $s = 1$ 时，$\mathbf{x}$ 直接相加，**零额外参数**。
- **投影捷径（右，下采样）：** 当 $c_{\textrm{o}} \neq c_{\textrm{i}}$ 或步幅 $s = 2$ 时，一个步幅 $s$ 的 $1\times 1$ 卷积 + BatchNorm 把 $\mathbf{x}$ 投影到匹配的空间大小和通道宽度。
- **零分支条件：** 把第二个 BatchNorm 的 $\gamma_2 = \beta_2 = 0$，即可在训练和评估模式下都把残差分支置零，在 $\mathbf{x} \ge 0$ 时恢复 $\textrm{ReLU}(\mathbf{x}) = \mathbf{x}$。
:::

::: {.col .fig}
![](../img/arch-resnet-block.svg){.nostretch width=92%}
:::
:::
:::

::: {.slide title="实现残差块" except="jax"}
[代码实现]{.kicker}

设置 `use_1x1conv` 或 `strides != 1` 即启用 $1\times 1$ 投影捷径 `conv3` + `bn3`：

@resnet-residual-blocks-1
:::

::: {.slide title="实现残差块：卷积" only="jax"}
[代码实现]{.kicker}

设置 `use_1x1conv` 或 `strides != 1` 即启用 $1\times 1$ 投影捷径 `conv3` + `bn3`：

@-resnet-residual-blocks-1[1-18]
:::

::: {.slide title="Implementing the Residual Block: Shortcut and Forward Pass" only="jax"}
@resnet-residual-blocks-1[19-]
:::

::: {.slide title="Verifying Shape Preservation and Stride-2 Downsampling"}
[Block Shape Checks]{.kicker}

::: {.cols .vc}
::: {.col}
@resnet-residual-blocks-2

@resnet-residual-blocks-3
:::

::: {.col .fig}
@fig:ch07-mcnn-residual-shape-transition
:::
:::
:::

::: {.slide title="对照实验：20 层与 56 层的朴素网络与 ResNet"}
[复现退化]{.kicker}

为了在 $28\times 28$ Fashion-MNIST 上干净地检验退化，我们构建 `DeepNet`（$6n+2$ 层：16 通道的 $3\times 3$ stem、三个 stage 各 $n$ 个块（宽度 16、32、64），以及池化线性 head），并在 $n=3$（20 层）和 $n=9$（56 层）下比较 `plain_block` 与 `Residual`：

::: {.cols .vc}
::: {.col}
- **朴素网络退化（$56 > 20$ 的损失）：** 56 层朴素网络（红色虚线）在每一个 epoch 都严格*高于* 20 层朴素网络（蓝色虚线），最终训练损失为 **$0.25\text{--}0.30$ 对 $0.20$**。
- **残差捷径逆转排序（$56 < 20$ 的损失）：** 不增加任何主干参数，仅加入捷径就把 56 层 ResNet（红色实线）降到 **$0.15\text{--}0.17$**，胜过两个 20 层模型（约 $0.19$）。
:::

::: {.col .fig}
@!resnet-plain-and-residual-networks-compared-4
:::
:::
:::

::: {.slide title="ResNet-18 架构：Stem、四个 Stage 与池化 Head"}
[ResNet-18 架构]{.kicker}

在全规模下，ResNet 把四个残差 stage 包进 GoogLeNet 的 stem–body–head 模板：

::: {.cols .vc}
::: {.col}
- **4× 下采样的 stem（1 个权重层）：** 64 通道的 $7\times 7$ 步幅 2 卷积（$p=3$）+ BatchNorm + ReLU + $3\times 3$ 步幅 2 最大池化（$p=1$），把 $96\times 96 \to 24\times 24$。
- **四个残差 stage（16 个权重层）：** 每个 stage 在宽度 $(64, 128, 256, 512)$ 上堆叠 2 个 `Residual` 块。Stage 1 保持 $24\times 24$；stage 2–4 以步幅 2 的投影块开场（$24$ $\to$ $12$ $\to$ $6$ $\to$ $3$）。
- **池化 head（1 个权重层）：** 全局平均池化 + $512 \to 10$ 线性层（$1 + 16 + 1 = 18$ 层，**11.18M 参数**）。
:::

::: {.col .fig}
![](../img/arch-resnet18.svg){.nostretch width=48%}
:::
:::
:::

::: {.slide title="ResNet-18 的 stage 构建与形状追踪" layout="tall-output"}
[stage 模板与形状]{.kicker}

在 `ResNet.stage` 中，stage 2、3、4 的第一个块（`not first_block`）把高宽减半、通道翻倍：

::: {.cols}
::: {.col}
@resnet-resnet-model-2
:::

::: {.col .fig}
@!resnet-resnet-model-5
:::
:::
:::

::: {.slide title="在 Fashion-MNIST 上训练 ResNet-18"}
[实验证据]{.kicker}

由于每个卷积后都有批归一化，ResNet-18 在 $96\times 96$ Fashion-MNIST 上以峰值学习率 $\eta_0 = 0.1$ 可靠地训练 10 个 epoch：

::: {.cols .vc}
::: {.col}
- **权重比 VGG 少 4× 的高精度：** 以 $11.2\text{M}$ 参数（$96\times 96$ 下 $319\text{M}$ 次乘加）达到 **$\approx 93\%$** 的验证精度，追平四分之一宽度的 VGG（$224\times 224$ 下 $43.1\text{M}$ 参数）。
- **缺乏现代正则化时的记忆差距：** ResNet-18 把训练损失压到 $0.01$ 以下，而验证损失停在 $0.27$ 附近——这正是 §{sec_training_recipes} 的数据增强与正则化配方的动机。
:::

::: {.col .fig}
@!resnet-training
:::
:::
:::

::: {.slide title="ResNeXt：用分组卷积加宽 bottleneck"}
[ResNeXt 与基数]{.kicker}

通道宽度加倍会使稠密卷积的代价变成四倍（$c_{\textrm{i}} c_{\textrm{o}} k^2$）。*ResNeXt*（Xie 等，2017）通过把 $3\times 3$ 卷积分成 $g$ 个独立的组（*基数* cardinality），在匹配的代价下加宽内部 bottleneck：

::: {.cols .vc}
::: {.col}
- **分组 $3\times 3$ 的节省：** 把 $b$ 个 bottleneck 通道分成 $g$ 组、每组 $b/g$ 个通道，使 $3\times 3$ 权重缩减为 $1/g$：从 $9b^2$ 到 $9(b/g)^2 \cdot g = 9b^2/g$。
- **全连通的 $1\times 1$ 混合：** 把分组的 $3\times 3$ 层夹在两个稠密的 $1\times 1$ 卷积之间（$c \to b$ 和 $b \to c$，耗费 $2cb$ 个权重），使各组每个块都交换信息。
- **匹配代价下更宽：** ResNet-50（$c=256, b=64, g=1$）使用 $2(256)(64) + 9(64^2) = 69{,}632$ 个权重；ResNeXt-50（$b=128, g=32$）用 $2(256)(128) + 9(128^2)/32 = 70{,}144$ 个权重（+0.7%）把 bottleneck 宽度翻倍到 $128$，把 ImageNet top-1 错误率从 **23.9% 降到 22.2%**。
:::

::: {.col .fig .narrow}
![](../img/arch-resnext-block.svg){.nostretch width=60%}
:::
:::
:::

::: {.slide title="实现 ResNeXt 块" except="jax,tensorflow"}
[ResNeXt 代码]{.kicker}

`ResNeXtBlock` 把 `Residual` 和 ResNet-50 的 bottleneck 推广为一个可复用的模块：

@resnet-resnext-1
:::

::: {.slide title="实现 ResNeXt 块：卷积" only="jax"}
[ResNeXt 代码]{.kicker}

`ResNeXtBlock` 把 `Residual` 和 ResNet-50 的 bottleneck 推广为一个可复用的模块：

@-resnet-resnext-1[1-21]
:::

::: {.slide title="Implementing the ResNeXt Block: Shortcut and Forward Pass" only="jax"}
@resnet-resnext-1[22-]
:::

::: {.slide title="实现 ResNeXt 块：卷积" only="tensorflow"}
[ResNeXt 代码]{.kicker}

`ResNeXtBlock` 把 `Residual` 和 ResNet-50 的 bottleneck 推广为一个可复用的模块：

@-resnet-resnext-1[1-19]
:::

::: {.slide title="Implementing the ResNeXt Block: Shortcut and Forward Pass" only="tensorflow"}
@resnet-resnext-1[20-]
:::

::: {.slide title="DenseNet：拼接与二次方激活内存"}
[DenseNet 与跳连拓扑]{.kicker}

*DenseNet*（Huang 等，2017）不求和 $\mathbf{x}_k = \mathbf{x}_{k-1} + g_k(\mathbf{x}_{k-1})$，而是把每层*增长率*为 $r$ 个通道的输出拼接到所有此前的特征图上：

::: {.cols .vc}
::: {.col}
- **显式的特征复用：**
  $$\mathbf{x}_k = [\mathbf{x}_{k-1},\; f_k(\mathbf{x}_{k-1})]$$
  在 $c$ 通道输入上经过 $n$ 层后，张量有 $c + n r$ 个通道；过渡层（$1\times 1$ 卷积 + $2\times 2$ 平均池化）在密集块之间压缩宽度。
- **为什么实践中相加式捷径胜出（内存陷阱）：** 朴素的 DenseNet 在每层 $i=1,\ldots,n$ 都为反向传播分配一个宽度 $c + (i-1)r$ 的新拼接缓冲区，耗费 $\sum_{i=1}^n (c + (i-1)r) = nc + \frac{n(n-1)}{2}r = \Theta(n^2 r)$ 的激活内存（例如 $n=24, c=64, r=32$ 时为 $10{,}368$ 个通道，而 ResNet 只有 $3{,}072$）。
:::

::: {.col .fig}
![](../img/arch-densenet-block.svg){.nostretch width=82%}
:::
:::
:::

::: {.slide title="预激活 ResNet 与 U-Net 跳连"}
[变体与扩展]{.kicker}

::: {.cols .vc}
::: {.col}
- **预激活 ResNet（He 等，2016b）：** 在 $g(\mathbf{x})$ 内部调整为 $\textrm{BN} \to \textrm{ReLU} \to \textrm{Conv}$，并去掉相加后的 ReLU，使任意深度下的雅可比都是精确的 $\mathbf{I}$。
- **ResNet-D 捷径（He 等，2019）：** 在步幅 1 的 $1 \times 1$ 卷积前加一个 $2 \times 2$ 步幅 2 的平均池化，使 100% 的像素被采样，而非 25%。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-post-vs-preactivation
:::
:::
:::

::: {.slide title="概念检验：捷径、ResNeXt 代价与 DenseNet 内存"}
[概念检验]{.kicker}

解出这三个设计计算题：

1. **步幅 2 捷径的陷阱（ResNet-D）：** 在 $24\times 24$ 特征图上的步幅 2 `Residual` 块中，`conv3` 是步幅 2 的 $1\times 1$ 卷积。`conv3` 实际读取了 $24\times 24$ 个输入空间位置的几分之几？ResNet-D 如何修复它？
2. **ResNet-50 对比 ResNeXt-50 块的 FLOPs：** 对 $c = 512$，验证 ResNet-50 bottleneck（$b = 128, g = 1$）与 ResNeXt-50 块（$b = 256, g = 32$）的参数量几乎相同。
3. **DenseNet 通道增长：** 某密集块接收 $c = 64$ 个通道，运行 $n = 4$ 层、增长率 $r = 32$。输出有多少个通道？全部 4 个卷积读取的输入通道总数是多少？

::: {.d2l-note .fragment .fade-up}
**Answers:**

1. 步幅 2 的 $1\times 1$ 核只采样偶数行和偶数列——**$1/4$（25%）的空间像素**，丢弃其余 $75\%$。ResNet-D 在步幅 1 的 $1\times 1$ 卷积前加一个无参数的 $2\times 2$ 步幅 2 平均池化层，使所有像素都有贡献。
2. **ResNet-50：** $2(512)(128) + 9(128^2) = 131{,}072 + 147{,}456 = 278{,}528$ 个权重。**ResNeXt-50：** $2(512)(256) + 9(256^2)/32 = 262{,}144 + 18{,}432 = 280{,}576$ 个权重（差距 $<0.8\%$，bottleneck 宽度却翻倍）。
3. 输出宽度为 $64 + 4(32) = 192$ 个通道。4 层共读取 $64 + 96 + 128 + 160 = 448$ 个拼接输入通道。
:::
:::

::: {.slide title="小结：残差网络的要点"}
[小结]{.kicker}

::: {.cols .vc}
::: {.col}
- **ResNet（$\mathbf{x} + g(\mathbf{x})$）：** 把恒等映射放在 $g=0$ 处（$\mathcal{F} \subseteq \mathcal{F}'$），以 $O(n \cdot c)$ 的激活内存治愈深的朴素网络的退化。
- **ResNeXt（$g$ 组）：** 把 $3 \times 3$ 权重削减到 $9b^2/g$，在匹配的 FLOPs 下把 bottleneck 宽度 $b$ 翻倍。
- **DenseNet（$[\mathbf{x}, f(\mathbf{x})]$）：** 以增长率 $r$ 拼接特征，朴素实现需 $O(n^2 r)$ 的激活内存。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-skip-topology-comparison
:::
:::
:::

