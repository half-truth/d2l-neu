```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 高效卷积网络
:label:`sec_efficient_cnns`

我们迄今研究的架构都是为了用数据中心 GPU 登顶学术精度榜单而设计的。然而在真实
部署中，大量卷积网络运行在智能手机、智能摄像头、自动驾驶车辆和嵌入式板上，那里
的延迟、内存占用和电池消耗都是硬性预算：超出预算的模型根本无法上线，无论其基准
精度多高。设想一部手机在实时分类相机画面。VGG-16 处理一帧 $224 \times 224$ 图像
需要 153 亿次乘加，按每秒 30 帧计算就是每秒 4600 亿次乘加，而它 1.38 亿个单精度
参数要占用 550 MB 内存——这还是与设备上所有其他应用共享的内存。我们如何把卷积
网络的成本缩减一个数量级？这又会带来什么样的精度代价？

在本节中，我们探讨高效卷积网络设计背后的三大思想。*分解*（factorization）把每个
稠密卷积分解为一个逐通道的空间滤波器和一个 $1 \times 1$ 通道混合器的组合。*缩放
与搜索*（scaling and search）固定一个强大的构建块，然后系统地优化 stage 深度、
宽度和输入分辨率。*结构重参数化*（structural re-parameterization）先训练一个易
于优化的多分支架构，再把那些分支代数式地合并成单个快速卷积用于部署。在此过程
中，我们直接在精度和实际运行时间上对分解进行基准测试——并得到一个发人深省的教
训：理论乘加次数很少能说明完整的速度故事，分解是否胜过简单地收窄稠密模型，强烈
取决于任务的规模。

```{.python .input #efficient-convnets-imports}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #efficient-convnets-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #efficient-convnets-imports}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #efficient-convnets-imports}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #efficient-convnets-1}
%%tab mxnet
import mxnet as mx
import time
```

```{.python .input #efficient-convnets-1}
%%tab pytorch, tensorflow, jax
import time
```

## 深度可分网络

由于稠密空间卷积消耗了卷积网络算术量的大头，走向效率的最直接路径就是对卷积层本
身做分解。

### 深度可分卷积
:label:`sec_depthwise_separable`

标准稠密卷积的代价随 $c_\textrm{i} c_\textrm{o}$ 增长，因为每个输出通道都要通过自
己的空间滤波器读取每个输入通道。在 :numref:`subsec_resnext` 中，ResNeXt 的分组卷
积打破了这种全连通耦合：它把通道分成 $g$ 个不相交的组，限制每个输出组只读取与之
匹配的输入组，使权重和乘加都除以 $g$。如图 :numref:`fig_conv_groups` 所示，分组
把稠密的通道连接矩阵变成了块对角模式。

![各输出通道读取的输入通道（8 个输入通道、8 个输出通道）。每个带阴影的格子是一个 $k_\textrm{h}\times k_\textrm{w}$ 核；$g$ 组只保留其中的 $1/g$。](../img/conv-groups.svg)
:label:`fig_conv_groups`

现在把分组推到极限：$g = c_\textrm{i} = c_\textrm{o}$，于是每组只含一个通道。这
种*逐通道卷积*（depthwise convolution）对每个输入通道独立地施加一个 $k\times k$
空间滤波器，通道之间零混合——它恰好是 $1\times 1$ 卷积（:numref:`subsec_1x1`）
的互补：后者在每个像素上混合所有通道而空间交互为零。把逐通道的 $k\times k$ 卷积
与逐点的 $1\times 1$ 卷积链接起来，就以两个廉价的步骤同时实现了空间滤波和通道混
合，得到*深度可分卷积* :cite:`chollet2017xception,howard2017mobilenet`。
:numref:`fig_conv_depthwise` 把这种两步分解与它所取代的稠密卷积加以对比。

![三个输入通道和三个输出通道，核为 $3\times 3$。上：稠密卷积，每个输出通道通过自己的核堆读取每个输入通道。下：逐通道卷积对每个通道单独滤波（对所有输出通道一次），逐点卷积用每个输出通道一个 $1\times 1$ 核堆来混合通道。](../img/arch-conv-depthwise.svg)
:label:`fig_conv_depthwise`

让我们量化这些节省。对 $h\times w$ 的输出和 $k\times k$ 的核，稠密卷积需要
$hw\cdot c_\textrm{i} c_\textrm{o} k^2$ 次乘加，而深度可分对需要
$hw\cdot c_\textrm{i} k^2$ 次空间滤波加上
$hw\cdot c_\textrm{i} c_\textrm{o}$ 次逐点混合。两者的比值为

$$
\frac{h w \cdot c_\textrm{i} k^2 + h w \cdot c_\textrm{i} c_\textrm{o}}{h w \cdot c_\textrm{i} c_\textrm{o} k^2}
= \frac{1}{c_\textrm{o}} + \frac{1}{k^2},
$$
:eqlabel:`eq_depthwise_sep_ratio`

参数量也服从完全相同的比值。在 :numref:`fig_conv_depthwise` 中
（$c_\textrm{i} = c_\textrm{o} = k = 3$），稠密层使用 $3 \cdot 27 = 81$ 个权重，
而可分对只需 $27 + 9 = 36$ 个（比值 $1/3 + 1/9 = 4/9$）。多加一个输出通道，稠密层
要花 27 个新权重，可分层只花 3 个。一旦 $c_\textrm{o}$ 很大且 $k = 3$，比值便趋近
$1/9$：权重和算术量都几乎缩减九倍。

当然，这些节省并非免费——它们来自对有效滤波器张量的一个结构性约束。由于可分对把
单个空间滤波器 $\mathbf{D}_c$ 施加于输入通道 $c$，再用标量逐点权重 $P_{o,c}$ 线性
组合这些滤波后的图，它等价于一个核被强制成因子化形式
$\mathbf{K}_{o,c} = P_{o,c}\,\mathbf{D}_c$ 的稠密卷积。每个输出通道在输入通道 $c$
上必须共享同一个空间滤波器（至多差一个标量倍数），而稠密卷积可以为每个 $(o, c)$
对学习任意独立的 $k\times k$ 滤波器。高效网络接受这一秩 1 限制，并把省下的预算再
投资到更深或更宽的 stage 上。

让我们在代码中验证参数比：对一个从 128 通道到 128 通道、无偏置的 $3\times 3$ 层，
:eqref:`eq_depthwise_sep_ratio` 预测约 $(1/128 + 1/9)^{-1} \approx 8.4$ 的缩减因
子。

:begin_tab:`tensorflow`
Keras 层接受 channels-last 输入，所以下面的 `X` 形状为 $(1, 32, 32, c_\textrm{i})$。
:end_tab:

:begin_tab:`jax`
Flax 层接受 channels-last 输入，所以下面的 `X` 形状为 $(1, 32, 32, c_\textrm{i})$。
:end_tab:

```{.python .input #channels-grouped-depthwise-and-depthwise-separable-convolutions}
%%tab mxnet
c_i, c_o, k = 128, 128, 3
X = d2l.normal(0, 1, (1, c_i, 32, 32))
dense = nn.Conv2D(c_o, kernel_size=k, padding=1, use_bias=False)
depthwise = nn.Conv2D(c_i, kernel_size=k, padding=1, groups=c_i,
                      use_bias=False)
pointwise = nn.Conv2D(c_o, kernel_size=1, use_bias=False)
for layer in (dense, depthwise, pointwise):
    layer.initialize()
assert dense(X).shape == pointwise(depthwise(X)).shape
p_dense = dense.weight.data().size
p_sep = depthwise.weight.data().size + pointwise.weight.data().size
p_dense, p_sep, p_dense / p_sep
```

```{.python .input #channels-grouped-depthwise-and-depthwise-separable-convolutions}
%%tab pytorch
c_i, c_o, k = 128, 128, 3
X = d2l.normal(0, 1, (1, c_i, 32, 32))
dense = nn.LazyConv2d(c_o, kernel_size=k, padding=1, bias=False)
depthwise = nn.LazyConv2d(c_i, kernel_size=k, padding=1, groups=c_i,
                          bias=False)
pointwise = nn.LazyConv2d(c_o, kernel_size=1, bias=False)
assert dense(X).shape == pointwise(depthwise(X)).shape
p_dense = dense.weight.numel()
p_sep = depthwise.weight.numel() + pointwise.weight.numel()
p_dense, p_sep, p_dense / p_sep
```

```{.python .input #channels-grouped-depthwise-and-depthwise-separable-convolutions}
%%tab tensorflow
c_i, c_o, k = 128, 128, 3
X = d2l.normal((1, 32, 32, c_i), 0, 1)
dense = tf.keras.layers.Conv2D(c_o, kernel_size=k, padding='same',
                               use_bias=False)
depthwise = tf.keras.layers.DepthwiseConv2D(kernel_size=k, padding='same',
                                            use_bias=False)
pointwise = tf.keras.layers.Conv2D(c_o, kernel_size=1, use_bias=False)
assert dense(X).shape == pointwise(depthwise(X)).shape
p_dense = dense.count_params()
p_sep = depthwise.count_params() + pointwise.count_params()
p_dense, p_sep, p_dense / p_sep
```

```{.python .input #channels-grouped-depthwise-and-depthwise-separable-convolutions}
%%tab jax
c_i, c_o, k = 128, 128, 3
X = jax.random.normal(d2l.get_key(), (1, 32, 32, c_i))
dense = nnx.Conv(c_i, c_o, kernel_size=(k, k), padding='SAME',
                 use_bias=False, rngs=nnx.Rngs(d2l.get_key()))
depthwise = nnx.Conv(c_i, c_i, kernel_size=(k, k), padding='SAME',
                     feature_group_count=c_i, use_bias=False,
                     rngs=nnx.Rngs(d2l.get_key()))
pointwise = nnx.Conv(c_i, c_o, kernel_size=(1, 1), use_bias=False,
                     rngs=nnx.Rngs(d2l.get_key()))
assert dense(X).shape == pointwise(depthwise(X)).shape
p_dense = dense.kernel[...].size
p_sep = depthwise.kernel[...].size + pointwise.kernel[...].size
p_dense, p_sep, p_dense / p_sep
```

稠密层使用 147,456 个权重，而可分对只用 17,536 个——正好缩减 $8.4\times$。

:begin_tab:`mxnet`
在 Gluon 中，`groups=c_i` 把 `nn.Conv2D` 变成逐通道卷积。
:end_tab:

:begin_tab:`pytorch`
在 PyTorch 中，`groups=c_i` 把 `nn.Conv2d` 变成逐通道卷积；任何同时整除两个通道数的 `groups` 都给出分组卷积。
:end_tab:

:begin_tab:`tensorflow`
Keras 有单独的 `DepthwiseConv2D` 层；分组卷积用 `Conv2D` 的 `groups` 参数。
:end_tab:

:begin_tab:`jax`
在 Flax 中，`feature_group_count=c_i` 把 `nnx.Conv` 变成逐通道卷积；它就是组数 $g$。
:end_tab:

### MobileNet

*MobileNet* :cite:`howard2017mobilenet` 把深度可分卷积扩展成一个完整的移动级骨干。在单个稠密的 stem 卷积之后，每一层都使用 :numref:`fig_dws_block` 中的块：一个逐通道 $3 \times 3$ 卷积接一个逐点 $1 \times 1$ 卷积，各自配上批归一化和 ReLU。空间下采样直接由步幅 2 的逐通道卷积完成（避免单独的池化层），模型以 NiN 式的全局平均池化和单个线性层收尾（:numref:`sec_nin`）。它在 ImageNet 上的回报令人瞩目：MobileNet 与 VGG-16 的 top-1 精度只差一个百分点（70.6% 对 71.5%），却只用 5.7 亿次乘加和 420 万参数——算术量少 $27\times$，参数少 $33\times$。

![从 $c_\textrm{i}$ 通道到 $c_\textrm{o}$ 通道的深度可分块。逐通道 $3 \times 3$ 卷积分别滤波每个输入通道；逐点 $1 \times 1$ 卷积在每个位置混合通道；每个卷积之后接批归一化和 ReLU。](../img/arch-dws-block.svg)
:label:`fig_dws_block`

### 倒置瓶颈

回想一下，经典的 ResNet 或 ResNeXt bottleneck（:numref:`subsec_resnext`）在空间滤波器之前*压缩*通道：一个 $1 \times 1$ 层把宽表示挤进窄子空间，使昂贵的稠密 $3 \times 3$ 卷积变得可负担，然后第二个 $1 \times 1$ 层再扩展回去。然而当 $3 \times 3$ 层是*逐通道*时，这一逻辑完全反转。即使输入很宽，逐通道卷积也是廉价的，而且它每个通道只学一个空间滤波器，因此在高宽度下运行反而更有利。

*MobileNetV2* :cite:`sandler2018mobilenetv2` 因此把瓶颈*倒置*过来。残差主干保持狭窄（比如 24 个通道）；在块内部，$1 \times 1$ 扩展层把它提升六倍到 144 个通道，一个逐通道 $3 \times 3$ 卷积对扩展后的空间滤波，最后一个线性的 $1 \times 1$ 投影压缩回 24 个通道。关键在于，最后的投影省去了 ReLU：对非常窄的 bottleneck施加 ReLU 会把负坐标置零，永久丢弃后续层无法恢复的信息。:numref:`fig_inverted_bottleneck` 把标准 bottleneck 与倒置 bottleneck并排展示。

![ResNet bottleneck块（左）与 MobileNetV2 倒置 bottleneck（右）；输入在底部。bottleneck把 256 个通道收窄到 64 以进行稠密的 $3 \times 3$ 卷积，然后再放宽回去。倒置 bottleneck把 24 个通道拓宽到 144 以进行逐通道 $3 \times 3$ 卷积（每通道学习一个滤波器），再投影回 24 且不加 ReLU；残差连接连接的是细的一端。](../img/arch-inverted-bottleneck.svg)
:label:`fig_inverted_bottleneck`

由于残差捷径连接的是细的一端而非宽的内部，块与块之间只有紧凑的张量驻留内存——这在激活内存往往比存放权重的闪存更紧张的移动处理器上是一大胜利。我们将在 ConvNeXt（:numref:`sec_convnext`）中再次遇到这个完全相同的倒置 bottleneck几何结构（把 $7 \times 7$ 的逐通道核挪到最前面）。

### 迷你 MobileNet

为了在 Fashion-MNIST 上亲手检验深度可分分解，我们用 :numref:`fig_dws_block` 中干净的块构建一个紧凑的 MobileNetV1 风格网络，让分解本身始终处于舞台中央。由于每个卷积后都跟批归一化，所有卷积都省去偏置，所有卷积和线性权重都用 He 初始化（:numref:`sec_numerical_stability`）。

```{.python .input #efficient-convnets-a-mini-mobilenet-1}
%%tab mxnet
def dws_block(in_channels, out_channels, strides=1):
    """Depthwise 3x3 and pointwise 1x1 convolutions, each with BN and ReLU."""
    blk = nn.HybridSequential()
    blk.add(nn.Conv2D(in_channels, kernel_size=3, strides=strides, padding=1,
                      groups=in_channels, use_bias=False),
            nn.BatchNorm(), nn.Activation('relu'),
            nn.Conv2D(out_channels, kernel_size=1, use_bias=False),
            nn.BatchNorm(), nn.Activation('relu'))
    return blk

he_init = init.MSRAPrelu('in', 0)  # Normal with variance 2/n_in
```

```{.python .input #efficient-convnets-a-mini-mobilenet-1}
%%tab pytorch
def dws_block(in_channels, out_channels, stride=1):
    """Depthwise 3x3 and pointwise 1x1 convolutions, each with BN and ReLU."""
    return nn.Sequential(
        nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=stride,
                  padding=1, groups=in_channels, bias=False),
        nn.BatchNorm2d(in_channels), nn.ReLU(),
        nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
        nn.BatchNorm2d(out_channels), nn.ReLU())

def he_init(module):
    """Normal weights with variance 2/n_in and zero biases."""
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        nn.init.kaiming_normal_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
```

```{.python .input #efficient-convnets-a-mini-mobilenet-1}
%%tab tensorflow
def he_init():
    """Normal weights with variance 2/n_in; one instance per layer."""
    return tf.keras.initializers.VarianceScaling(2.0, 'fan_in',
                                                 'untruncated_normal')

def dws_block(out_channels, strides=1):
    """Depthwise 3x3 and pointwise 1x1 convolutions, each with BN and ReLU."""
    return tf.keras.Sequential([
        tf.keras.layers.ZeroPadding2D(1),  # Pad 1 on every side
        tf.keras.layers.DepthwiseConv2D(  # Each unit sees n_in = 3 x 3 inputs
            3, strides, use_bias=False,
            depthwise_initializer=tf.keras.initializers.RandomNormal(
                stddev=math.sqrt(2 / 9))),
        tf.keras.layers.BatchNormalization(momentum=0.9, epsilon=1e-5),
        tf.keras.layers.ReLU(),
        tf.keras.layers.Conv2D(out_channels, 1, use_bias=False,
                               kernel_initializer=he_init()),
        tf.keras.layers.BatchNormalization(momentum=0.9, epsilon=1e-5),
        tf.keras.layers.ReLU()])
```

```{.python .input #efficient-convnets-a-mini-mobilenet-1}
%%tab jax
he_init = nnx.initializers.variance_scaling(2.0, 'fan_in', 'normal')

def global_avg_pool(X):  # Average over height and width (NHWC)
    return X.mean(axis=(1, 2))

class DWSBlock(nnx.Module):
    """Depthwise 3x3 and pointwise 1x1 convolutions, each with BN and ReLU."""
    def __init__(self, in_channels, out_channels, strides=1, *, rngs):
        self.depthwise = nnx.Conv(
            in_channels, in_channels, (3, 3), strides=strides,
            padding=1, feature_group_count=in_channels, use_bias=False,
            kernel_init=he_init, rngs=rngs)
        self.bn1 = nnx.BatchNorm(in_channels, momentum=0.9,
                                 use_fast_variance=False, rngs=rngs)
        self.pointwise = nnx.Conv(in_channels, out_channels, (1, 1),
                                  use_bias=False, kernel_init=he_init,
                                  rngs=rngs)
        self.bn2 = nnx.BatchNorm(out_channels, momentum=0.9,
                                 use_fast_variance=False, rngs=rngs)

    def __call__(self, X):
        X = nnx.relu(self.bn1(self.depthwise(X)))
        return nnx.relu(self.bn2(self.pointwise(X)))
```

与 VGG（:numref:`sec_vgg`）一样，整个架构被干净地指定为 `(out_channels, stride)` 对的列表。一个步幅 2 的 $3 \times 3$ stem 把单通道输入提升到 32 通道、分辨率减半；随后七个深度可分块三次使通道翻倍、空间分辨率减半；最后全局平均池化加线性 head 输出十个类别的 logits。

这里我们还把优化器升级为动量 0.9 的 SGD：它累积历史梯度的指数加权滑动平均，使有效步长在学习率相同时可达普通 SGD 的十倍（:numref:`sec_momentum`）。由于优化器改变了，不要把这里的原始精度与 :numref:`sec_resnet` 中普通 SGD 的 ResNet-18 运行直接比较。和之前一样，学习率沿半余弦（:numref:`sec_alexnet`）在 `num_steps` 个训练步（10 个 epoch 共 4,690 个小批量）内平滑退火到零，这里使用各框架内置的余弦调度器、不带预热。

```{.python .input #efficient-convnets-a-mini-mobilenet-2}
%%tab mxnet
class MiniMobileNet(d2l.Classifier):
    def __init__(self, arch=((64, 1), (128, 2), (128, 1), (256, 2), (256, 1),
                             (512, 2), (512, 1)),
                 lr=0.05, num_steps=4690, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.HybridSequential()
        self.net.add(nn.Conv2D(32, kernel_size=3, strides=2, padding=1,
                               use_bias=False),
                     nn.BatchNorm(), nn.Activation('relu'))
        c = 32
        for c_out, strides in arch:
            self.net.add(dws_block(c, c_out, strides))
            c = c_out
        self.net.add(nn.GlobalAvgPool2D(), nn.Dense(num_classes))
        self.net.initialize(he_init)
        self.net.hybridize()

    def configure_optimizers(self):
        schedule = mx.lr_scheduler.CosineScheduler(self.num_steps, self.lr)
        return gluon.Trainer(self.collect_params(), 'sgd', {
            'learning_rate': self.lr, 'momentum': 0.9,
            'lr_scheduler': schedule})
```

```{.python .input #efficient-convnets-a-mini-mobilenet-2}
%%tab pytorch
class MiniMobileNet(d2l.Classifier):
    def __init__(self, arch=((64, 1), (128, 2), (128, 1), (256, 2), (256, 1),
                             (512, 2), (512, 1)),
                 lr=0.05, num_steps=4690, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        layers = [nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1,
                            bias=False),
                  nn.BatchNorm2d(32), nn.ReLU()]
        c = 32
        for c_out, stride in arch:
            layers.append(dws_block(c, c_out, stride))
            c = c_out
        layers += [nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(),
                   nn.Linear(c, num_classes)]
        self.net = nn.Sequential(*layers)
        self.net.apply(he_init)

    def configure_optimizers(self):
        optim = torch.optim.SGD(self.parameters(), lr=self.lr, momentum=0.9)
        return optim, torch.optim.lr_scheduler.CosineAnnealingLR(
            optim, self.num_steps)  # Stepped after every minibatch
```

```{.python .input #efficient-convnets-a-mini-mobilenet-2}
%%tab tensorflow
class MiniMobileNet(d2l.Classifier):
    def __init__(self, arch=((64, 1), (128, 2), (128, 1), (256, 2), (256, 1),
                             (512, 2), (512, 1)),
                 lr=0.05, num_steps=4690, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        self.net = tf.keras.Sequential([
            tf.keras.layers.ZeroPadding2D(1),
            tf.keras.layers.Conv2D(32, 3, 2, use_bias=False,
                                   kernel_initializer=he_init()),
            tf.keras.layers.BatchNormalization(momentum=0.9, epsilon=1e-5),
            tf.keras.layers.ReLU()])
        for c_out, strides in arch:
            self.net.add(dws_block(c_out, strides))
        self.net.add(tf.keras.layers.GlobalAvgPool2D())
        self.net.add(tf.keras.layers.Dense(num_classes,
                                           kernel_initializer=he_init()))

    def configure_optimizers(self):
        schedule = tf.keras.optimizers.schedules.CosineDecay(self.lr,
                                                             self.num_steps)
        return tf.keras.optimizers.SGD(schedule, momentum=0.9)
```

```{.python .input #efficient-convnets-a-mini-mobilenet-2}
%%tab jax
class MiniMobileNet(d2l.Classifier):
    def __init__(self, arch=((64, 1), (128, 2), (128, 1), (256, 2),
                             (256, 1), (512, 2), (512, 1)),
                 lr=0.05, num_steps=4690, num_classes=10, rngs=None):
        super().__init__()
        self.save_hyperparameters(ignore=['rngs'])
        rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
        layers = [nnx.Conv(1, 32, (3, 3), strides=2, padding=1,
                           use_bias=False, kernel_init=he_init, rngs=rngs),
                  nnx.BatchNorm(32, momentum=0.9, use_fast_variance=False,
                                rngs=rngs),
                  nnx.relu]
        c = 32
        for c_out, strides in arch:
            layers.append(DWSBlock(c, c_out, strides, rngs=rngs))
            c = c_out
        layers += [global_avg_pool,
                   nnx.Linear(c, num_classes, kernel_init=he_init,
                              rngs=rngs)]
        self.net = nnx.Sequential(*layers)

    def configure_optimizers(self):
        schedule = optax.cosine_decay_schedule(self.lr, self.num_steps)
        return optax.sgd(schedule, momentum=0.9)
```

我们来统计 `MiniMobileNet` 的可训练参数，并与稠密对应网络比较；我们把 `num_params` 保存进 `d2l`，供后续小节复用。

```{.python .input #efficient-convnets-a-mini-mobilenet-3}
%%tab mxnet
def num_params(model):  #@save
    """The number of trainable parameters."""
    return sum(p.data().size for p in model.collect_params().values()
               if p.grad_req != 'null')

model = MiniMobileNet()
assert model(mnp.zeros((1, 1, 96, 96))).shape == (1, 10)
num_params(model)
```

```{.python .input #efficient-convnets-a-mini-mobilenet-3}
%%tab pytorch
def num_params(model):  #@save
    """The number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

model = MiniMobileNet()
assert model(torch.zeros(1, 1, 96, 96)).shape == (1, 10)
num_params(model)
```

```{.python .input #efficient-convnets-a-mini-mobilenet-3}
%%tab tensorflow
def num_params(model):  #@save
    """The number of trainable parameters."""
    return sum(int(tf.size(w)) for w in model.trainable_variables)

model = MiniMobileNet()
assert model(tf.zeros((1, 96, 96, 1))).shape == (1, 10)
num_params(model)
```

```{.python .input #efficient-convnets-a-mini-mobilenet-3}
%%tab jax
def num_params(model):  #@save
    """The number of trainable parameters."""
    return sum(p.size for _, p in nnx.state(model, nnx.Param).flat_state())

model = MiniMobileNet()
assert model(jnp.zeros((1, 96, 96, 1))).shape == (1, 10)
num_params(model)
```

`MiniMobileNet` 含有 542,474 个可训练参数。如果把每个可分块换成相同宽度之间的普通稠密 $3 \times 3$ 卷积，仅这七个块就需要
$9 \sum_l c_{\textrm{i},l}\, c_{\textrm{o},l} = 4{,}663{,}296$ 个权重——是我们可分层 530,528 个权重的 $8.8\times$，随着通道宽度达到 512，逐渐逼近 $9\times$ 的渐近上限。

### 算术量、精度与时间

分解要付出多少精度代价？又能换来多少实际加速？为弄清这一点，我们先构建 `VGGSmall`——一个与 `MiniMobileNet` *参数量*匹配的稠密 VGG 风格网络（:numref:`sec_vgg`）。由于每个稠密 $3 \times 3$ 层使用的权重约为可分块的九倍，匹配参数预算把 `VGGSmall` 限制在 128 通道，而 `MiniMobileNet` 达到 512。两个模型共享批归一化、He 初始化、全局平均池化 head 和完全相同的训练调度。请记住，匹配参数意味着层类型和通道宽度是一起变化的。

```{.python .input #efficient-convnets-training-and-comparison-1}
%%tab mxnet
class VGGSmall(d2l.Classifier):
    """A dense VGG-style network with the same parameter budget."""
    def __init__(self, arch=((2, 32), (2, 64), (2, 128), (2, 128)),
                 lr=0.05, num_steps=4690, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.HybridSequential()
        for num_convs, c_out in arch:
            for _ in range(num_convs):
                self.net.add(nn.Conv2D(c_out, kernel_size=3, padding=1,
                                       use_bias=False),
                             nn.BatchNorm(), nn.Activation('relu'))
            self.net.add(nn.MaxPool2D(2))
        self.net.add(nn.GlobalAvgPool2D(), nn.Dense(num_classes))
        self.net.initialize(he_init)
        self.net.hybridize()

    def configure_optimizers(self):
        schedule = mx.lr_scheduler.CosineScheduler(self.num_steps, self.lr)
        return gluon.Trainer(self.collect_params(), 'sgd', {
            'learning_rate': self.lr, 'momentum': 0.9,
            'lr_scheduler': schedule})
```

```{.python .input #efficient-convnets-training-and-comparison-1}
%%tab pytorch
class VGGSmall(d2l.Classifier):
    """A dense VGG-style network with the same parameter budget."""
    def __init__(self, arch=((2, 32), (2, 64), (2, 128), (2, 128)),
                 lr=0.05, num_steps=4690, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        layers, c = [], 1
        for num_convs, c_out in arch:
            for _ in range(num_convs):
                layers += [nn.Conv2d(c, c_out, kernel_size=3, padding=1,
                                     bias=False),
                           nn.BatchNorm2d(c_out), nn.ReLU()]
                c = c_out
            layers.append(nn.MaxPool2d(2))
        layers += [nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(),
                   nn.Linear(c, num_classes)]
        self.net = nn.Sequential(*layers)
        self.net.apply(he_init)

    def configure_optimizers(self):
        optim = torch.optim.SGD(self.parameters(), lr=self.lr, momentum=0.9)
        return optim, torch.optim.lr_scheduler.CosineAnnealingLR(
            optim, self.num_steps)  # Stepped after every minibatch
```

```{.python .input #efficient-convnets-training-and-comparison-1}
%%tab tensorflow
class VGGSmall(d2l.Classifier):
    """A dense VGG-style network with the same parameter budget."""
    def __init__(self, arch=((2, 32), (2, 64), (2, 128), (2, 128)),
                 lr=0.05, num_steps=4690, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        self.net = tf.keras.Sequential()
        for num_convs, c_out in arch:
            for _ in range(num_convs):
                self.net.add(tf.keras.layers.Conv2D(
                    c_out, 3, padding='same', use_bias=False,
                    kernel_initializer=he_init()))
                self.net.add(tf.keras.layers.BatchNormalization(
                    momentum=0.9, epsilon=1e-5))
                self.net.add(tf.keras.layers.ReLU())
            self.net.add(tf.keras.layers.MaxPool2D(2))
        self.net.add(tf.keras.layers.GlobalAvgPool2D())
        self.net.add(tf.keras.layers.Dense(num_classes,
                                           kernel_initializer=he_init()))

    def configure_optimizers(self):
        schedule = tf.keras.optimizers.schedules.CosineDecay(self.lr,
                                                             self.num_steps)
        return tf.keras.optimizers.SGD(schedule, momentum=0.9)
```

```{.python .input #efficient-convnets-training-and-comparison-1}
%%tab jax
class VGGSmall(d2l.Classifier):
    """A dense VGG-style network with the same parameter budget."""
    def __init__(self, arch=((2, 32), (2, 64), (2, 128), (2, 128)),
                 lr=0.05, num_steps=4690, num_classes=10, rngs=None):
        super().__init__()
        self.save_hyperparameters(ignore=['rngs'])
        rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
        layers, c = [], 1
        for num_convs, c_out in arch:
            for _ in range(num_convs):
                layers += [nnx.Conv(c, c_out, (3, 3), padding='same',
                                    use_bias=False, kernel_init=he_init,
                                    rngs=rngs),
                           nnx.BatchNorm(c_out, momentum=0.9,
                                         use_fast_variance=False, rngs=rngs),
                           nnx.relu]
                c = c_out
            layers.append(max_pool)
        layers += [global_avg_pool,
                   nnx.Linear(c, num_classes, kernel_init=he_init,
                              rngs=rngs)]
        self.net = nnx.Sequential(*layers)

    def configure_optimizers(self):
        schedule = optax.cosine_decay_schedule(self.lr, self.num_steps)
        return optax.sgd(schedule, momentum=0.9)

def max_pool(X):  # 2x2 windows, stride 2
    return nnx.max_pool(X, (2, 2), (2, 2))
```

在开始训练之前，我们先核算 $96 \times 96$ 输入上的精确乘加数。使用"same"填充和步幅 $s$ 时，$h \times h$ 的输入映射到边长 $\lceil h/s \rceil$；带 $g$ 组的分组 $k \times k$ 卷积每个输出元素耗费 $k^2 c_\textrm{i} / g$ 次乘加。

```{.python .input #efficient-convnets-arithmetic-accuracy-and-time-1}
def conv_macs(h, c_in, c_out, k=3, stride=1, groups=1):
    """Output side and multiply-adds of a k x k convolution, 'same' padding."""
    h = -(-h // stride)  # ceil(h / stride)
    return h, h * h * k * k * c_in * c_out // groups

def mobilenet_macs(arch, h=96, num_classes=10):
    h, total = conv_macs(h, 1, 32, stride=2)  # The stem
    c = 32
    for c_out, stride in arch:
        h, depthwise = conv_macs(h, c, c, stride=stride, groups=c)
        h, pointwise = conv_macs(h, c, c_out, k=1)
        total, c = total + depthwise + pointwise, c_out
    return total + c * num_classes

def vgg_macs(arch, h=96, num_classes=10):
    total, c = 0, 1
    for num_convs, c_out in arch:
        for _ in range(num_convs):
            h, macs = conv_macs(h, c, c_out)
            total, c = total + macs, c_out
        h //= 2  # 2 x 2 max-pooling
    return total + c * num_classes

narrow = ((2, 11), (2, 23), (2, 46), (2, 46))  # VGGSmall's widths / 2.8
macs = {'Mini-MobileNet': mobilenet_macs(MiniMobileNet().arch),
        'VGG-style': vgg_macs(VGGSmall().arch),
        'VGG-style, narrow': vgg_macs(narrow)}
macs, macs['VGG-style'] / macs['Mini-MobileNet']
```

尽管参数量相同，`VGGSmall` 每张图像要执行 3.85 亿次乘加，而 `MiniMobileNet` 只需 5000 万——算术量少 $7.7\times$。这一差距反映了每个模型把权重放在*哪里*：`VGGSmall` 把稠密滤波器施加在高分辨率的 $96 \times 96$ 到 $24 \times 24$ 特征图上，而 `MiniMobileNet` 近四分之三的权重都落在作用于微小 $6 \times 6$ 网格的最后两个逐点层上。

然而在边缘硬件上，决定性的比较发生在*等算术量*之下。为了把 `VGGSmall` 降到 `MiniMobileNet` 的 5000 万次乘加，我们把每个通道数缩小约 2.8 倍到 `(11, 23, 46, 46)`（上面的 `narrow`），只剩 76,000 个参数——是 `MiniMobileNet` 权重量的七分之一。让我们在 $96 \times 96$ Fashion-MNIST 上训练这三个模型各 10 个 epoch。

```{.python .input #efficient-convnets-training-and-comparison-2}
data = d2l.FashionMNIST(batch_size=128, resize=(96, 96))
num_steps = 10 * len(data.train_dataloader())  # 10 epochs of 469 steps
models = {'Mini-MobileNet': MiniMobileNet(lr=0.05, num_steps=num_steps),
          'VGG-style': VGGSmall(lr=0.05, num_steps=num_steps),
          'VGG-style, narrow': VGGSmall(narrow, lr=0.05, num_steps=num_steps)}
accuracy = {}
for name, model in models.items():
    trainer = d2l.Trainer(max_epochs=10, num_gpus=1)
    trainer.fit(model, data)
    accuracy[name] = trainer.history['val_acc'][-1]
```

运算次数衡量的是算术量，而非流逝时间。要了解乘加次数如何转化为真实延迟，我们在 GPU 上对 128 张图像的批次做推理前向的基准测试——先预热一次并在读时钟前同步设备（:numref:`subsec_async_dispatch`）。

```{.python .input #efficient-convnets-training-and-comparison-4}
%%tab mxnet
def forward_ms(model, num_reps=50):
    """Milliseconds per forward pass of a batch of 128 images."""
    X = mnp.random.normal(size=(128, 1, 96, 96), device=d2l.try_gpu())
    model(X)
    npx.waitall()  # Warm up and wait
    start = time.perf_counter()
    for _ in range(num_reps):
        model(X)
    npx.waitall()
    return 1000 * (time.perf_counter() - start) / num_reps

for name, model in models.items():
    print(f'{name}: {num_params(model):,} parameters, '
          f'{macs[name] / 1e6:.1f}M multiply-adds, '
          f'accuracy {accuracy[name]:.3f}, '
          f'{forward_ms(model):.1f} ms/batch')
```

```{.python .input #efficient-convnets-training-and-comparison-4}
%%tab pytorch
def forward_ms(model, num_reps=50):
    """Milliseconds per forward pass of a batch of 128 images."""
    X = torch.randn(128, 1, 96, 96, device=d2l.try_gpu())
    model.eval()
    with torch.inference_mode():
        sync = torch.cuda.synchronize if X.is_cuda else lambda: None
        model(X)
        sync()  # Warm up and wait
        start = time.perf_counter()
        for _ in range(num_reps):
            model(X)
        sync()
    return 1000 * (time.perf_counter() - start) / num_reps

for name, model in models.items():
    print(f'{name}: {num_params(model):,} parameters, '
          f'{macs[name] / 1e6:.1f}M multiply-adds, '
          f'accuracy {accuracy[name]:.3f}, '
          f'{forward_ms(model):.1f} ms/batch')
```

```{.python .input #efficient-convnets-training-and-comparison-4}
%%tab tensorflow
def forward_ms(model, num_reps=50):
    """Milliseconds per forward pass of a batch of 128 images."""
    X = tf.random.normal((128, 96, 96, 1))
    @tf.function
    def forward(X):
        return model(X, training=False)
    forward(X).numpy()  # Trace, warm up, and wait
    start = time.perf_counter()
    for _ in range(num_reps):
        Y = forward(X)
    Y.numpy()  # Wait for the GPU
    return 1000 * (time.perf_counter() - start) / num_reps

for name, model in models.items():
    print(f'{name}: {num_params(model):,} parameters, '
          f'{macs[name] / 1e6:.1f}M multiply-adds, '
          f'accuracy {accuracy[name]:.3f}, '
          f'{forward_ms(model):.1f} ms/batch')
```

```{.python .input #efficient-convnets-training-and-comparison-4}
%%tab jax
def forward_ms(model, num_reps=50):
    """Milliseconds per forward pass of a batch of 128 images."""
    X = jax.random.normal(d2l.get_key(), (128, 96, 96, 1))
    graphdef, state = nnx.split(nnx.view(model, use_running_average=True))
    forward = jax.jit(lambda state, X: nnx.merge(graphdef, state)(X))
    forward(state, X).block_until_ready()  # Compile, warm up, and wait
    start = time.perf_counter()
    for _ in range(num_reps):
        Y = forward(state, X)
    Y.block_until_ready()
    return 1000 * (time.perf_counter() - start) / num_reps

for name, model in models.items():
    print(f'{name}: {num_params(model):,} parameters, '
          f'{macs[name] / 1e6:.1f}M multiply-adds, '
          f'accuracy {accuracy[name]:.3f}, '
          f'{forward_ms(model):.1f} ms/batch')
```

:numref:`tab_dws_vs_dense` 汇总了多次运行中三个模型的表现，给出验证精度以及以 `MiniMobileNet` 为基准归一化的前向延迟。

:迷你 MobileNet 对比参数量大致相同的稠密 VGG 风格网络，以及乘加量大致相同的收窄版（Fashion-MNIST，$96 \times 96$，10 个 epoch；多次运行下的验证精度与前向时间比）。
:label:`tab_dws_vs_dense`

| 模型 | 参数 | 乘加 | 验证精度 | 前向时间 |
|---|---:|---:|---:|---:|
| Mini-MobileNet | 542,474 | 5030 万 | 91–92% | 1 |
| VGG 风格 | 583,594 | 3.849 亿 | 93.5–94% | 2–3.5 |
| VGG 风格（收窄） | 75,854 | 4910 万 | 93% | 0.5–0.8 |

从 :numref:`tab_dws_vs_dense` 中可以得出三条教训：

1. **匹配参数不等于匹配算力：** 在约 55 万参数下，`VGGSmall` 比 `MiniMobileNet` 高约 2 个百分点，同时执行 $7.7\times$ 的乘加（它的开头 stage 保持完整的 $96 \times 96$ 分辨率，并学习不受限的稠密核）。
2. **在小数据集上等算术量时，收窄胜过分解：** 把 `VGGSmall` 缩到 5000 万次乘加（`VGG-style, narrow`，76K 参数）后，比 `MiniMobileNet` 高约 1 个百分点*而且*运行更快。由 :eqref:`eq_depthwise_sep_ratio`，逐通道分解在宽通道数下收益最大（$c = 11$ 时节省 $5\times$，$c = 512$ 时接近 $9\times$）；10 类 Fashion-MNIST 可以轻松装进狭窄的稠密层，而 1000 类的 ImageNet 需要宽的 stage——在那里收窄稠密卷积网络会饿死容量。
3. **乘加次数是 GPU 实际延迟的弱代理：** $7.7\times$ 的算术缩减只换来 $2\text{--}3.5\times$ 的加速，因为稠密 $3 \times 3$ 层每次输入读取执行 $9c_\textrm{o}$ 次乘加（算术强度高），而逐通道 $3 \times 3$ 层每次输入读取只执行 9 次乘加，使 GPU 受内存带宽限制。

## 缩放与搜索

MobileNet 固定了一个高效的构建块，并手工选择 stage 宽度。接下来有两个自然的问题：当算力变得更充裕时，我们该如何把一个基础架构放大？自动优化能否比人工试错更好地选择 stage 宽度、深度和分辨率？

### 复合缩放

数清算力立刻澄清了缩放问题：卷积网络的算术量随深度线性增长，随通道宽度二次增长（通过 $c_\textrm{i} c_\textrm{o}$），也随输入分辨率二次增长（通过 $hw$）。单独推进任何一个维度都会很快遇到边际收益递减——在极小的缩略图上跑非常深的模型没有精细细节可分析，而高分辨率图像需要更多层才能让感受野覆盖大物体。*复合缩放* :cite:`tan2019efficientnet` 让三个维度步调一致地缩放：每个缩放步把深度乘 1.2、宽度乘 1.1、分辨率乘 1.15，总算力大约翻倍（$1.2 \cdot 1.1^2 \cdot 1.15^2 \approx 1.92$）。一个整数旋钮即可生成整个家族：三步之后，网络深 $1.7\times$、宽 $1.3\times$、图像大 $1.5\times$，算力约为 $7\times$。

### 架构搜索

为了设计基础网络本身，EfficientNet 对倒置 bottleneck块的堆叠使用了*神经架构搜索*（NAS），优化一个在精度与乘加数之间权衡的目标。正如刚才的 GPU 计时基准所示，优化理论乘加数可能误导真实硬件。*EfficientNetV2* :cite:`tan2021efficientnetv2` 在其搜索目标中用实测训练速度和参数量取代了乘加数；值得注意的是，搜索自动把早期高分辨率 stage 中的逐通道块换成了标准稠密 $3 \times 3$ 卷积——后者尽管算术量更大，在加速器上却跑得更快。在两代设计中，人类工程负责设计核心原语，自动搜索负责在各 stage 之间分配宽度、深度和分辨率。

### Squeeze-and-Excitation 门
:label:`subsec_se`

EfficientNet 搜索到的倒置 bottleneck块在逐通道卷积之后还包含一个额外的轻量模块：*squeeze-and-excitation*（SE）门 :cite:`Hu.Shen.Sun.2018`。卷积只在局部空间窗口上聚合信息，而 SE 门让网络能够利用全局图像上下文动态地重新加权整个特征通道。它通过全局平均池化把 $c$ 个通道中的每一个*压缩*（squeeze）成单个标量，把这个 $c$ 维摘要送入一个微小的两层 bottleneck MLP（隐藏宽度 $c/r$ 配 ReLU，输出宽度 $c$ 配 sigmoid，即*激发* excitation），并用其预测的 $(0, 1)$ 之间的门值缩放特征图的每个通道。在缩减率 $r$ 下，这个 MLP 只增加约 $2c^2/r$ 个参数，并且作用于每张图像的一个向量而非每个像素，算术成本可忽略。在概念上，SE 充当一个简单的逐通道注意力机制——预示了 :numref:`chap_attention` 中的一般注意力层。

由于 SE 门以几乎为零的计算成本带来一致的精度提升，它们出现在 MobileNetV3 和 RegNetY（:numref:`sec_cnn-design`，其中习题 :exref:`ex_cnn-design-regnety` 把 SE 加到 RegNet）的各处。实现一个 SE 块只需要几行代码：全局池化、两个线性层和逐通道缩放。

```{.python .input #cnn-design-squeeze-and-excitation-gates}
%%tab mxnet
class SE(nn.HybridBlock):
    def __init__(self, num_channels, ratio=4):
        super().__init__()
        self.fc = nn.HybridSequential()
        self.fc.add(nn.Dense(num_channels // ratio, activation='relu'),
                    nn.Dense(num_channels, activation='sigmoid'))

    def forward(self, X):
        s = self.fc(X.mean(axis=(2, 3)))
        return X * npx.reshape(s, (-2, -2, 1, 1))  # Keep any batch size

se = SE(32)
se.initialize()
se(d2l.randn(2, 32, 16, 16)).shape
```

```{.python .input #cnn-design-squeeze-and-excitation-gates}
%%tab pytorch
class SE(nn.Module):
    def __init__(self, num_channels, ratio=4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.LazyLinear(num_channels // ratio), nn.ReLU(),
            nn.LazyLinear(num_channels), nn.Sigmoid())

    def forward(self, X):
        s = self.fc(X.mean(dim=(2, 3)))
        return X * s[:, :, None, None]

SE(32)(d2l.randn(2, 32, 16, 16)).shape
```

```{.python .input #cnn-design-squeeze-and-excitation-gates}
%%tab tensorflow
class SE(tf.keras.Model):
    def __init__(self, num_channels, ratio=4):
        super().__init__()
        self.fc = tf.keras.Sequential([
            tf.keras.layers.Dense(num_channels // ratio, activation='relu',
                                  kernel_initializer=he_init()),
            tf.keras.layers.Dense(num_channels, activation='sigmoid',
                                  kernel_initializer=he_init())])

    def call(self, X):
        s = self.fc(tf.reduce_mean(X, axis=(1, 2)))
        return X * s[:, None, None, :]

SE(32)(tf.random.normal((2, 16, 16, 32))).shape
```

```{.python .input #cnn-design-squeeze-and-excitation-gates}
%%tab jax
class SE(nnx.Module):
    def __init__(self, num_channels, ratio=4, rngs=None):
        rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
        self.squeeze = nnx.Linear(num_channels, num_channels // ratio,
                                  kernel_init=he_init, rngs=rngs)
        self.excite = nnx.Linear(num_channels // ratio, num_channels,
                                 kernel_init=he_init, rngs=rngs)

    def __call__(self, X):
        s = X.mean(axis=(1, 2))
        s = nnx.relu(self.squeeze(s))
        s = nnx.sigmoid(self.excite(s))
        return X * s[:, None, None, :]

X = jax.random.normal(d2l.get_key(), (2, 16, 16, 32))
SE(32)(X).shape
```

在 $c = 32$、$r = 4$ 时，SE 模块只增加 $2 \cdot 32^2 / 4 = 512$ 个权重和 40 个偏置，同时保持张量形状完全不变，使它能无缝地嵌入任何块。

## 结构重参数化

### RepVGG 块

ResNet（:numref:`sec_resnet`）确立了这样一个事实：带捷径路径的多分支块远比朴素的顺序堆叠易于优化。然而在推断时，并行分支带来实际的系统开销：每个分支都必须单独启动，并一直保活到求和点，降低了硬件利用率。相比之下，朴素的 $3 \times 3$ 卷积顺序堆叠是加速器的理想形态——每层一个稠密且高度优化的核，外加单个活跃的激活缓冲区。*RepVGG* :cite:`ding2021repvgg` 通过把训练拓扑与推断拓扑解耦，兼得两者之长。训练时，每一层在 ReLU 之前对三个并行分支求和：一个 $3 \times 3$ 卷积、一个 $1 \times 1$ 卷积和一条恒等路径，各自带自己的批归一化（:numref:`fig_repvgg_reparam`）。训练结束后，每个分支对其输入都是纯线性的，因此三者可以在代数上*融合成单个 $3 \times 3$ 卷积*，计算出完全相同的函数。我们训练一个多分支残差网络，部署的却是一个快速的朴素 VGG 堆叠。

![结构重参数化。训练时每个 RepVGG 层对三个分支求和：一个 $3 \times 3$ 卷积、一个 $1 \times 1$ 卷积和一条恒等路径，各自带批归一化。推断时这些分支被折叠成一个带偏置的 $3 \times 3$ 卷积；两个网络计算的是同一个函数。](../img/arch-repvgg-reparam.svg)
:label:`fig_repvgg_reparam`

```{.python .input #efficient-convnets-the-repvgg-block}
%%tab mxnet
class RepVGGBlock(nn.Block):
    """Train-time block: 3x3, 1x1, and identity branches, each with BN."""
    def __init__(self, num_channels):
        super().__init__()
        self.conv3 = nn.Conv2D(num_channels, kernel_size=3, padding=1,
                               use_bias=False)
        self.conv1 = nn.Conv2D(num_channels, kernel_size=1, use_bias=False)
        self.bn3, self.bn1, self.bn0 = (nn.BatchNorm() for _ in range(3))

    def forward(self, X):
        return npx.relu(self.bn3(self.conv3(X)) + self.bn1(self.conv1(X))
                        + self.bn0(X))
```

```{.python .input #efficient-convnets-the-repvgg-block}
%%tab pytorch
class RepVGGBlock(nn.Module):
    """Train-time block: 3x3, 1x1, and identity branches, each with BN."""
    def __init__(self, num_channels):
        super().__init__()
        self.conv3 = nn.Conv2d(num_channels, num_channels, kernel_size=3,
                               padding=1, bias=False)
        self.conv1 = nn.Conv2d(num_channels, num_channels, kernel_size=1,
                               bias=False)
        self.bn3, self.bn1, self.bn0 = (nn.BatchNorm2d(num_channels)
                                        for _ in range(3))

    def forward(self, X):
        return F.relu(self.bn3(self.conv3(X)) + self.bn1(self.conv1(X))
                      + self.bn0(X))
```

```{.python .input #efficient-convnets-the-repvgg-block}
%%tab tensorflow
class RepVGGBlock(tf.keras.Model):
    """Train-time block: 3x3, 1x1, and identity branches, each with BN."""
    def __init__(self, num_channels):
        super().__init__()
        self.conv3 = tf.keras.layers.Conv2D(num_channels, 3, padding='same',
                                            use_bias=False)
        self.conv1 = tf.keras.layers.Conv2D(num_channels, 1, use_bias=False)
        self.bn3, self.bn1, self.bn0 = (
            tf.keras.layers.BatchNormalization(momentum=0.9, epsilon=1e-5)
            for _ in range(3))

    def call(self, X, training=False):
        return tf.nn.relu(self.bn3(self.conv3(X), training=training)
                          + self.bn1(self.conv1(X), training=training)
                          + self.bn0(X, training=training))
```

```{.python .input #efficient-convnets-the-repvgg-block}
%%tab jax
class RepVGGBlock(nnx.Module):
    """Train-time block: 3x3, 1x1, and identity branches, each with BN."""
    def __init__(self, num_channels, rngs=None):
        rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
        self.conv3 = nnx.Conv(num_channels, num_channels, (3, 3),
                              padding='same', use_bias=False, rngs=rngs)
        self.conv1 = nnx.Conv(num_channels, num_channels, (1, 1),
                              use_bias=False, rngs=rngs)
        self.bn3, self.bn1, self.bn0 = (
            nnx.BatchNorm(num_channels, momentum=0.9,
                          use_fast_variance=False, rngs=rngs)
            for _ in range(3))

    def __call__(self, X):
        return nnx.relu(self.bn3(self.conv3(X)) + self.bn1(self.conv1(X))
                        + self.bn0(X))
```

### 融合分支

把三个分支折叠成一个卷积只需要三步简单的线性代数。第一步，推断模式下批归一化是一个固定的逐通道仿射映射——减去滑动均值 $\mu_o$，除以 $\sqrt{\sigma_o^2 + \epsilon}$，乘以 $\gamma_o$，再加上 $\beta_o$。把这个仿射映射直接吸收进前面一个核为 $\mathbf{W}$、偏置为 $b_o$（按输出通道 $o$ 索引）的卷积，就得到等价的融合核与偏置：

$$
\begin{aligned}
\hat{\mathbf{W}}_o &= \frac{\gamma_o}{\sqrt{\sigma_o^2 + \epsilon}}\, \mathbf{W}_o, \\
\hat{b}_o &= \beta_o + \frac{\gamma_o(b_o-\mu_o)}{\sqrt{\sigma_o^2 + \epsilon}}.
\end{aligned}
$$
:eqlabel:`eq_bn_fold`

每个输出通道的核只需按其归一化因子缩放，而融合偏置吸收了所有与输入无关的偏移
（例如 $\gamma_o = 2$、$\sigma_o^2 + \epsilon = 16$、$\mu_o = 1$、$\beta_o = 1$、
$b_o = 0$ 给出 $\hat{\mathbf{W}}_o = \mathbf{W}_o / 2$ 和 $\hat{b}_o = 1 - 0.5 = 0.5$）。由于 `RepVGGBlock` 的卷积不带偏置，下面的 `fuse_bn` 实现的是 $b_o = 0$ 的情形。注意 BN 折叠是完全通用的，推断编译器通常会把它应用到任何 `Conv + BN` 对上。

第二步，我们把其余两个分支表示成 $3 \times 3$ 卷积：$1 \times 1$ 核就是在中心周围补了一圈零的 $3 \times 3$ 核，而恒等映射是一个当 $i = o$ 时中心抽头为 1、其余处为 0 的 $3 \times 3$ 卷积核。第三，由卷积的线性性，对同一输入求三个并行卷积的输出之和，等价于单个卷积，其核是三个折叠后核之和、偏置是三个折叠后偏置之和（:numref:`fig_repvgg_kernels`）。

![批量归一化被折叠进每个分支后，作用于输入通道 $i = o$ 的输出通道 $o$ 的核（示例数值；折叠后恒等分支的中心项是 $\gamma_o/\sqrt{\sigma_o^2+\epsilon}$ 而非 1）。补零的 $1 \times 1$ 核与恒等核只在中心非零，因此融合核与 $3 \times 3$ 分支只在中心不同。对 $i \neq o$，恒等核为零。](../img/arch-repvgg-kernels.svg)
:label:`fig_repvgg_kernels`

```{.python .input #efficient-convnets-fusing-the-branches-1}
%%tab mxnet
def fuse_bn(W, bn, eps=1e-5):
    """Fold inference-mode batch normalization into a bias-free conv."""
    scale = bn.gamma.data() / mnp.sqrt(bn.running_var.data() + eps)
    return (W * scale.reshape(-1, 1, 1, 1),
            bn.beta.data() - bn.running_mean.data() * scale)

def fuse_block(blk):
    c = blk.conv3.weight.shape[0]
    device = blk.conv3.weight.data().device  # Build the fused layer there
    W1 = mnp.zeros((c, c, 3, 3), device=device)
    W1[:, :, 1, 1] = blk.conv1.weight.data().reshape(c, c)
    I = mnp.zeros((c, c, 3, 3), device=device)
    I[:, :, 1, 1] = mnp.eye(c, device=device)
    W3, b3 = fuse_bn(blk.conv3.weight.data(), blk.bn3)
    W1, b1 = fuse_bn(W1, blk.bn1)
    W0, b0 = fuse_bn(I, blk.bn0)
    fused = nn.Conv2D(c, kernel_size=3, padding=1, in_channels=c)
    fused.initialize(device=device)
    fused.weight.set_data(W3 + W1 + W0)
    fused.bias.set_data(b3 + b1 + b0)
    return fused
```

```{.python .input #efficient-convnets-fusing-the-branches-1}
%%tab pytorch
def fuse_bn(W, bn):
    """Fold inference-mode batch normalization into a bias-free conv."""
    scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    return W * scale.reshape(-1, 1, 1, 1), bn.bias - bn.running_mean * scale

@torch.no_grad()
def fuse_block(blk):
    c = blk.conv3.weight.shape[0]
    W3, b3 = fuse_bn(blk.conv3.weight, blk.bn3)
    W1, b1 = fuse_bn(F.pad(blk.conv1.weight, (1, 1, 1, 1)), blk.bn1)
    I = torch.zeros_like(W3)  # On the device of the block
    I[torch.arange(c), torch.arange(c), 1, 1] = 1.0
    W0, b0 = fuse_bn(I, blk.bn0)
    fused = nn.Conv2d(c, c, kernel_size=3, padding=1, device=W3.device)
    fused.weight.copy_(W3 + W1 + W0)
    fused.bias.copy_(b3 + b1 + b0)
    return fused
```

```{.python .input #efficient-convnets-fusing-the-branches-1}
%%tab tensorflow
def fuse_bn(W, bn):
    """Fold inference-mode batch normalization into a bias-free conv."""
    scale = bn.gamma / tf.sqrt(bn.moving_variance + bn.epsilon)
    return W * scale, bn.beta - bn.moving_mean * scale

def fuse_block(blk):
    c = blk.conv3.kernel.shape[-1]
    pad = [[1, 1], [1, 1], [0, 0], [0, 0]]
    W3, b3 = fuse_bn(blk.conv3.kernel, blk.bn3)
    W1, b1 = fuse_bn(tf.pad(blk.conv1.kernel, pad), blk.bn1)
    I = tf.pad(tf.reshape(tf.eye(c), (1, 1, c, c)), pad)
    W0, b0 = fuse_bn(I, blk.bn0)
    fused = tf.keras.layers.Conv2D(c, 3, padding='same')
    fused.build((None, None, None, c))
    fused.set_weights([W3 + W1 + W0, b3 + b1 + b0])
    return fused
```

```{.python .input #efficient-convnets-fusing-the-branches-1}
%%tab jax
def fuse_bn(W, bn):
    """Fold inference-mode batch normalization into a bias-free conv."""
    scale = bn.scale[...] / jnp.sqrt(bn.var[...] + bn.epsilon)
    return W * scale, bn.bias[...] - bn.mean[...] * scale

def fuse_block(blk):
    c = blk.conv3.kernel.shape[-1]
    pad = ((1, 1), (1, 1), (0, 0), (0, 0))
    W3, b3 = fuse_bn(blk.conv3.kernel[...], blk.bn3)
    W1, b1 = fuse_bn(jnp.pad(blk.conv1.kernel[...], pad), blk.bn1)
    I = jnp.pad(jnp.eye(c).reshape(1, 1, c, c), pad)
    W0, b0 = fuse_bn(I, blk.bn0)
    fused = nnx.Conv(c, c, (3, 3), padding='same',
                     rngs=nnx.Rngs(d2l.get_key()))
    fused.kernel[...], fused.bias[...] = W3 + W1 + W0, b3 + b1 + b0
    return fused
```

由于融合依赖推断模式的滑动统计量，我们严格测试 `fuse_block`：先让若干训练批次（均值 1、标准差 2）通过 `RepVGGBlock`，使其滑动统计量偏离 0 和 1；再随机化 $\gamma_o$ 和 $\beta_o$，使 :eqref:`eq_bn_fold` 中的每一项都被用到；最后在新鲜数据上比较推断模式下多分支块与单个融合卷积之间的最大绝对差异。

:begin_tab:`tensorflow`
TensorFlow 在近年的 NVIDIA GPU 上默认以低精度的 TF32 格式运行 float32 卷积（:numref:`sec_numerics`）。我们关闭 TF32，使这一检验度量的是融合本身，而非卷积的舍入。
:end_tab:

```{.python .input #efficient-convnets-fusing-the-branches-2}
%%tab mxnet
blk = RepVGGBlock(8)
blk.initialize()
for _ in range(4):  # Move the BN running statistics
    with autograd.train_mode():
        blk(mnp.random.normal(1, 2, size=(32, 8, 16, 16)))
for bn in (blk.bn3, blk.bn1, blk.bn0):  # Nontrivial scales and shifts
    bn.gamma.set_data(mnp.random.uniform(0.5, 1.5, size=(8,)))
    bn.beta.set_data(mnp.random.normal(size=(8,)))
fused = fuse_block(blk)
X = mnp.random.normal(1, 2, size=(32, 8, 16, 16))
float(mnp.abs(blk(X) - npx.relu(fused(X))).max())
```

```{.python .input #efficient-convnets-fusing-the-branches-2}
%%tab pytorch
blk = RepVGGBlock(8)
for _ in range(4):  # Move the BN running statistics
    blk(2 * torch.randn(32, 8, 16, 16) + 1)
with torch.no_grad():  # Nontrivial scales and shifts
    for bn in (blk.bn3, blk.bn1, blk.bn0):
        bn.weight.uniform_(0.5, 1.5)
        bn.bias.normal_()
blk.eval()
fused = fuse_block(blk)
X = 2 * torch.randn(32, 8, 16, 16) + 1
with torch.no_grad():
    error = (blk(X) - F.relu(fused(X))).abs().max()
float(error)
```

```{.python .input #efficient-convnets-fusing-the-branches-2}
%%tab tensorflow
tf.config.experimental.enable_tensor_float_32_execution(False)
blk = RepVGGBlock(8)
for _ in range(4):  # Move the BN running statistics
    blk(tf.random.normal((32, 16, 16, 8), 1, 2), training=True)
for bn in (blk.bn3, blk.bn1, blk.bn0):  # Nontrivial scales and shifts
    bn.gamma.assign(tf.random.uniform((8,), 0.5, 1.5))
    bn.beta.assign(tf.random.normal((8,)))
fused = fuse_block(blk)
X = tf.random.normal((32, 16, 16, 8), 1, 2)
float(tf.reduce_max(tf.abs(blk(X, training=False) - tf.nn.relu(fused(X)))))
```

```{.python .input #efficient-convnets-fusing-the-branches-2}
%%tab jax
blk = RepVGGBlock(8)
for _ in range(4):  # Move the BN running statistics
    nnx.view(blk, use_running_average=False)(
        1 + 2 * jax.random.normal(d2l.get_key(), (32, 16, 16, 8)))
for bn in (blk.bn3, blk.bn1, blk.bn0):  # Nontrivial scales and shifts
    bn.scale[...] = jax.random.uniform(d2l.get_key(), (8,), minval=0.5,
                                       maxval=1.5)
    bn.bias[...] = jax.random.normal(d2l.get_key(), (8,))
fused = fuse_block(blk)
X = 1 + 2 * jax.random.normal(d2l.get_key(), (32, 16, 16, 8))
Y = nnx.view(blk, use_running_average=True)(X)
float(jnp.abs(Y - nnx.relu(fused(X))).max())
```

最大差异在 $10^{-6}$ 量级（纯单精度浮点舍入），确认了功能上的严格等价。虽然权重数只降了十分之一（从 $10c^2$ 到 $9c^2$），运行时的执行却大幅简化：一个稠密卷积和一个活跃激活张量取代了两个卷积、三个归一化、两次加法和三个并存的特征缓冲区。

### 融合之后的量化

现实部署引入了一个精确浮点代数未曾覆盖的微妙问题。为了节省能耗和内存带宽，边缘加速器广泛地把权重和激活量化为 8 位整数，把每个张量的动态范围映射到仅 256 个均匀间隔的档位。由于 RepVGG 的融合核是三个独立批归一化的分支之和，折叠后的尺度可能相差数个数量级，融合后的权重和激活往往出现重尾的动态范围，256 个离散档位难以表示。影响可能是灾难性的：朴素训练后 8 位量化把融合后的 RepVGG-B0 从 75.1% 的 ImageNet top-1 精度跌到 40.2%，而标准 ResNet 只损失不到一个百分点 :cite:`chu2024qarepvgg`。在训练期间对分支尺度做正则化可以解决这个问题——这留下一条重要的工程教训：FP32 中精确的代数等价并不保证低精度量化下的等价。

## 小结

高效卷积网络把延迟、内存和能耗提升为与精度并列的一等设计目标。深度可分卷积把空间滤波与通道混合分解开，把每层代价裁剪到稠密卷积的 $1/c_\textrm{o} + 1/k^2$；MobileNetV2 的倒置 bottleneck保持残差主干狭窄，使峰值激活内存最小化。在 Fashion-MNIST 上，`MiniMobileNet` 落后参数匹配的稠密网络约两个百分点，同时执行少 $7.7\times$ 的乘加，却只快 $2\text{--}3.5\times$，因为低强度的逐通道层受内存带宽限制；而且，把稠密网络收窄到相同算术预算后，在这个小任务上精度和速度都胜过 `MiniMobileNet`。除了层分解之外，复合缩放和时延感知的架构搜索在各 stage 之间分配深度、宽度和分辨率，squeeze-and-excitation 门以可忽略的算术代价增加全局通道重加权，而结构重参数化训练多分支块、在推断时折叠成快速的朴素卷积（融合后的量化需要额外小心）。在手工考察了效率、也用单模型搜索考察了效率之后，我们接下来转向训练配方、系统化的 ResNet 现代化改造以及族群级的架构设计空间。

## Exercises

1. **组间的通道置换（ShuffleNet）。** ● 分组卷积可以不用稠密的 $1 \times 1$ 权重就实现混合 :cite:`Zhang.Zhou.Lin.ea.2018`。在一个分组的 $k \times k$ 卷积（$c_\textrm{i} \to c_\textrm{o}$ 通道，$g$ 组）之后，接一个对 $c_\textrm{o}$ 个中间通道的固定置换，再接第二个分组卷积（$c_\textrm{o} \to c_\textrm{o}$，$g$ 组）。找出使置换能让第二层的每个输出通道都依赖全部 $c_\textrm{i}$ 个输入通道的 $g$ 与 $c_\textrm{o}$ 之间的条件，并显式构造出该置换。

1. [code] **宽度乘数。** 给 `MiniMobileNet` 加一个宽度乘数 $m$，把每个 stage 的通道数乘以 $m$ :cite:`howard2017mobilenet`。预测参数量和乘加数如何随 $m$ 缩放，并在 $m = 0.5$ 下用 `num_params` 和 `mobilenet_macs` 验证你的预测。
   :exlabel:`ex_efficient-convnets-width-multiplier`

1. [code] **折叠带偏置的批归一化。** 用 :eqref:`eq_bn_fold` 把 `fuse_bn` 扩展到前面带非零偏置 $b_o$ 的卷积，并数值验证推断模式下的 `Conv + BN` 对与单个折叠卷积在 $10^{-6}$ 以内一致。为什么当批归一化运行在*训练*模式下时，任何固定的核和偏置都无法复现 `Conv + BN` 的输出？

1. [code] **MobileNetV2 的倒置瓶颈。** ● MobileNetV2 :cite:`sandler2018mobilenetv2` 把 :numref:`fig_dws_block` 的块换成了倒置瓶颈：因子 $t = 6$ 的 $1 \times 1$ 扩展、一个逐通道 $3 \times 3$ 卷积、一个*线性* $1 \times 1$ 投影（无 ReLU），以及输入输出形状一致时的残差捷径。
    1. 以 $t = 6$ 实现倒置瓶颈块，并用它替换 `MiniMobileNet` 的块，适当选择 stage 宽度使总参数量保持在 542,474 附近。按 :numref:`tab_dws_vs_dense` 的设置训练它，并把验证精度和前向延迟与 `MiniMobileNet` 比较。
    1. 在最后的 $1 \times 1$ 投影后加上 ReLU，把线性与 ReLU 两个变体各训练三次，检验在这个尺度上线性投影是否优于 ReLU 投影。
    1. 对 $96 \times 96$ 的输入，列表给出每个块的输入、输出和扩展后内部张量的元素数。解释为什么逐通道融合或分块执行扩展与逐通道滤波的推理引擎从不需要在内存中完整生成扩展后的张量。

1. [code] **算术强度与批量大小。** ● `MiniMobileNet` 的乘加数比 `VGGSmall` 少 $7.7\times$，但它在 :numref:`tab_dws_vs_dense` 中的 GPU 前向只快 $2\text{--}3.5\times$。
    1. 把一层的算术强度定义为其乘加数除以它读取和写入的张量元素总数（权重 + 输入激活 + 输出激活）。对 `MiniMobileNet` 的每个 stage，计算逐通道卷积、逐点卷积和等价稠密 $3 \times 3$ 卷积的算术强度。哪些 stage 的逐通道算术强度最低？这如何解释 EfficientNetV2 :cite:`tan2021efficientnetv2` 用稠密卷积替换早期逐通道 stage 的做法？
    1. 在批量 $B \in \{1, 16, 128, 512\}$ 下测量 `MiniMobileNet` 和 `VGGSmall` 的 `forward_ms`，并绘制每张图像的延迟对 $B$ 的曲线。两者的速度比随 $B$ 如何变化，为什么？

1. [code] **训练并量化 RepVGG 块。** ● 如果 `RepVGGBlock` 在推断时会融合成单个 $3 \times 3$ 卷积，为什么还要训练三分支的它？
    1. 扩展 `RepVGGBlock` 和 `fuse_block` 以支持改变通道宽度的步幅 2 下采样块（当输入输出形状不同时只保留 $3 \times 3$ 和 $1 \times 1$ 分支 :cite:`ding2021repvgg`）。用 `RepVGGBlock` 构建一个小型卷积网络，并构建一个匹配的、训练时只保留单个 $3 \times 3$ 分支的朴素卷积网络。在 Fashion-MNIST 上训练两者，比较其收敛情况，并验证融合训练好的 RepVGG 网络后其验证精度不变。
    1. 用 `fuse_bn` 折叠朴素网络的批归一化，然后用对称的逐张量缩放（$\hat{w} = s \cdot \mathrm{round}(w / s)$，$s = \max |w| / 127$）把两个部署网络的权重量化为 8 位整数。比较融合后的 RepVGG 网络与朴素网络的精度下降，并把它与 :citet:`chu2024qarepvgg` 的权重分布分析联系起来。

[Discussions](https://d2l.discourse.group/t/36760)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §7.5]{.kicker}

Efficient Convnets<br>**深度可分分解 · 倒置瓶颈 · FLOPs 对比延迟 · 复合缩放 · RepVGG 融合**
:::
:::

::: {.slide title="严苛的边缘预算：为什么 150 亿次乘加无法上线"}
[动机与部署约束]{.kicker}

::: {.cols .vc}
::: {.col}
- **数据中心对比边缘：** VGG-16 每帧需要 $15.3\textrm{B}$ 次乘加和 $550\textrm{ MB}$ 的 fp32 权重；MobileNetV1 以**少 $27\times$ 的乘加**（$0.57\textrm{B}$）和**少 $33\times$ 的权重**（$4.2\textrm{M}$）达到 $70.6\%$ 的 ImageNet top-1（$-0.9\%$）。
- **三大支柱：** 深度可分分解、复合缩放 + SE 门、RepVGG 的训练-评估分支融合。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-edge-budget-gap
:::
:::
:::

::: {.slide title="从分组卷积到逐通道极限"}
[通道连接矩阵]{.kicker}

标准的 $k \times k$ 卷积随宽度二次增长（$c_{\textrm{i}} c_{\textrm{o}} k^2$），因为每个输出通道都用一个独立的空间滤波器卷积每个输入通道：

::: {.cols .vc}
::: {.col}
- **分组卷积（$g$ 组）：** 把通道分成 $g$ 个不相交的 $c_{\textrm{i}}/g \to c_{\textrm{o}}/g$ 块，使连接矩阵呈块对角，把权重和乘加削减到 $c_{\textrm{i}} c_{\textrm{o}} k^2 / g$。
- **逐通道极限（$g = c_{\textrm{i}} = c_{\textrm{o}}$）：** 每组只有**单个通道**。$c_{\textrm{i}}$ 个通道各由自己专用的 $k \times k$ 核滤波（$c_{\textrm{i}} k^2$ 个权重），通道之间零混合。
:::

::: {.col .fig}
![](../img/conv-groups.svg){.nostretch width=95%}
:::
:::
:::

::: {.slide title="深度可分卷积：分解空间与通道"}
[两步分解]{.kicker}

把逐通道 $k \times k$ 空间滤波器与逐点 $1 \times 1$ 通道混合器链接起来，把一个稠密卷积分解为两个轻量步骤：

::: {.cols .vc}
::: {.col}
- **第 1 步——逐通道（$k \times k$，$g = c_{\textrm{i}}$）：** 在每个输入通道内独立滤波空间邻域：$h w c_{\textrm{i}} k^2$ 次乘加。
- **第 2 步——逐点（$1 \times 1$，$c_{\textrm{i}} \to c_{\textrm{o}}$）：** 在每个像素上线性组合 $c_{\textrm{i}}$ 个滤波后的通道：$h w c_{\textrm{i}} c_{\textrm{o}}$ 次乘加。
- **表达力限制（秩 1 核分解）：** 等价于把每个 $(o, c)$ 的稠密 $k\times k$ 滤波器限制为因子化形式 $\mathbf{K}_{o,c} = P_{o,c}\,\mathbf{D}_c$。
:::

::: {.col .fig}
![](../img/arch-conv-depthwise.svg){.nostretch width=82%}
:::
:::
:::

::: {.slide title="深度可分的 FLOP 与参数比"}
[定量节省]{.kicker}

把两步可分的代价除以标准稠密代价，即得到对参数和乘加都成立的精确缩减比：

$$\frac{\text{Depthwise} + \text{Pointwise}}{\text{Dense}} = \frac{h w \cdot c_{\textrm{i}} k^2 + h w \cdot c_{\textrm{i}} c_{\textrm{o}}}{h w \cdot c_{\textrm{i}} c_{\textrm{o}} k^2} = \frac{1}{c_{\textrm{o}}} + \frac{1}{k^2}$$

- **渐近的 $k^2$ 加速：** 当 $c_{\textrm{o}} \gg k^2$ 时，$1/c_{\textrm{o}}$ 项可忽略，$3\times 3$ 可分层的代价只有稠密 $3\times 3$ 层的 **$\approx 1/9$**（便宜 $8\text{--}9\times$）；$7\times 7$ 可分层（ConvNeXt）的代价约为 $\approx 1/49$。
- **在 $c_{\textrm{i}} = c_{\textrm{o}} = 128, k = 3$ 下验证：** $(1/128 + 1/9)^{-1} = 147{,}456 / 17{,}536 \approx \mathbf{8.41\times}$ 的权重缩减：

@!channels-grouped-depthwise-and-depthwise-separable-convolutions
:::

::: {.slide title="MobileNetV1 与深度可分块"}
[MobileNet 架构]{.kicker}

MobileNetV1 把 stem 之后每个标准卷积层都换成 `逐通道 3×3 -> BN -> ReLU -> 逐点 1×1 -> BN -> ReLU` 块：

::: {.cols .vc}
::: {.col}
- **带步幅的逐通道下采样：** 在逐通道 $3\times 3$ 卷积上设置 `stride=2`，即可减半分辨率而无需单独的池化层。
- **$96\times 96$ Fashion-MNIST 上的迷你 MobileNet：** 一个步幅 2 的 32 通道 $3\times 3$ stem，接 7 个可分块一路爬升到 512 通道，使用 **$542{,}474$ 个参数**（若这 7 个块是稠密 $3\times 3$ 卷积则需 $4.66\text{M}$ 个权重——缩减 $8.8\times$）。
:::

::: {.col .fig}
![](../img/arch-dws-block.svg){.nostretch width=75%}
:::
:::
:::

::: {.slide title="用代码实现深度可分块"}
[迷你 MobileNet 块]{.kicker}

一个逐通道 $3\times 3$ 卷积（每通道一个滤波器），接一个 $1\times 1$ 逐点通道混合器：

@efficient-convnets-a-mini-mobilenet-1
:::

::: {.slide title="组装迷你 MobileNet 并统计参数"}
[迷你 MobileNet 骨干]{.kicker}

::: {.cols .vc}
::: {.col}
@efficient-convnets-a-mini-mobilenet-3
:::

::: {.col .fig}
@fig:ch07-mcnn-mini-mobilenet-pipeline
:::
:::
:::

::: {.slide title="MobileNetV2：倒置瓶颈与线性投影"}
[倒置瓶颈]{.kicker}

当 $3\times 3$ 滤波器是逐通道而非稠密时，它本来就很便宜——而且由于它每通道只学一个滤波器，需要*宽*的通道空间才有表达能力：

::: {.cols .vc}
::: {.col}
- **经典 ResNet bottleneck（左）：** 压缩 $256 \xrightarrow{1\times 1} 64$ $\to$ $\text{稠密 } 3\times 3$ $\to$ $64 \xrightarrow{1\times 1} 256$，让昂贵的稠密 $3\times 3$ 以狭窄宽度运行。
- **倒置瓶颈（右，MobileNetV2）：** 保持残差流细窄（24 通道），用 $1\times 1$ *扩展* $6\times$（$24 \to 144$），在 144 通道上运行逐通道 $3\times 3$，再投影 $144 \to 24$。
- **为什么最后的 $1\times 1$ 投影省去 ReLU：** 对低维的 24 通道 bottleneck施加 ReLU 会破坏负坐标；保持狭窄投影*线性*可保留信息，而细捷径最小化块间 SRAM 流量。
:::

::: {.col .fig}
![](../img/arch-inverted-bottleneck.svg){.nostretch width=78%}
:::
:::
:::

::: {.slide title="对照基准：参数匹配对比 FLOP 匹配"}
[三方比较]{.kicker}

我们在 $96\times 96$ Fashion-MNIST 上把 `MiniMobileNet`（$542\text{K}$ 参数，$50.3\text{M}$ 乘加）与两个稠密 VGG 风格基线比较：*参数*匹配的 `VGGSmall`（$584\text{K}$ 参数，宽度至 128）和*乘加*匹配的 `VGG-style, narrow`（$49.1\text{M}$ 乘加，宽度 ÷ 2.8，$76\text{K}$ 参数）：

@!efficient-convnets-arithmetic-accuracy-and-time-1

@!efficient-convnets-training-and-comparison-4
:::

::: {.slide title="为什么 7.7× 的 FLOP 优势只换来 2–3.5× 的 GPU 提速"}
[系统分析：算术强度]{.kicker}

::: {.cols .vc}
::: {.col}
- **参数匹配（`VGGSmall`，385M 乘加）：** 乘加比 `MiniMobileNet`（$50.3\textrm{M}$）多 $7.7\times$，但在 GPU 上只慢 $2\text{--}3.5\times$（精度 $93.8\%$ 对 $91.5\%$）。
- **FLOP 匹配（`VGG-style, narrow`，49.1M 乘加）：** 精度更高（$93\%$）*且*运行更快（时间 $0.5\text{--}0.8\times$）。
- **Roofline 瓶颈：** 逐通道 $3 \times 3$ 每次读取只做 $9$ 次乘加，而稠密 $3 \times 3$ 为 $9c_\textrm{o}$ 次。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-arithmetic-intensity-roofline
:::
:::
:::

::: {.slide title="复合缩放与时延感知的架构搜索"}
[EfficientNet 与 EfficientNetV2]{.kicker}

::: {.cols .vc}
::: {.col}
$$\text{MACs} \propto d \cdot w^2 \cdot r^2$$

- **复合缩放（Tan & Le, 2019）：** 每一步 $\phi$ 把 $(d, w, r)$ 按 $(1.2^\phi, 1.1^\phi, 1.15^\phi)$ 缩放，算力乘上 $\approx 1.92^\phi$。
- **时延感知 NAS（EfficientNetV2）：** 用融合的稠密 $3 \times 3$ 卷积替换早期高分辨率的逐通道 stage，以获得更高的 GPU 算术强度。
:::

::: {.col .fig}
@fig:ch07-mcnn-compound-scaling-cube
:::
:::
:::

::: {.slide title="Squeeze-and-Excitation（SE）：全局通道注意力"}
[SE 门]{.kicker}

::: {.cols .vc}
::: {.col}
@cnn-design-squeeze-and-excitation-gates
:::

::: {.col .fig}
@fig:ch07-mcnn-se-channel-gating

- **压缩 $\to$ 激发 $\to$ 重缩放：** 池化 $(C, H, W) \to (C, 1, 1)$，运行 $C \to C/r \to C$ 的门控 MLP（$\sigma$），额外乘加 $<0.03\%$。
:::
:::
:::

::: {.slide title="RepVGG：多分支训练、单路径推断"}
[结构重参数化]{.kicker}

多分支残差拓扑在训练时易于优化，而朴素的 $3\times 3$ 单路径堆叠在推断时达到内存与计算效率的峰值。*RepVGG*（Ding 等，2021）通过代数融合连接两个世界：

::: {.cols .vc}
::: {.col}
- **训练时块：** 在 ReLU 之前对三个并行的批归一化分支求和：
  $$\mathbf{Y} = \textrm{ReLU}\bigl(\textrm{BN}_3(\textrm{Conv}_{3\times 3}(\mathbf{X})) + \textrm{BN}_1(\textrm{Conv}_{1\times 1}(\mathbf{X})) + \textrm{BN}_0(\mathbf{X})\bigr)$$
- **部署时融合：** 由于 $\textrm{ReLU}(\cdot)$ 内的三个分支在推断时都是线性算子，它们在代数上折叠成**单个带偏置的 $3\times 3$ 卷积**，省去两个分支和两个活跃激活缓冲区。
:::

::: {.col .fig}
![](../img/arch-repvgg-reparam.svg){.nostretch width=85%}
:::
:::
:::

::: {.slide title="分支融合的三步线性代数"}
[代数 BN 折叠与核相加]{.kicker}

把训练好的 `RepVGGBlock` 折叠成一个 $3\times 3$ 层 $(\hat{\mathbf{W}}, \hat{\mathbf{b}})$，需要对每个输出通道 $o$ 做三次精确变换：

::: {.cols .vc}
::: {.col}
- **1. 把推断模式的 BatchNorm 折叠进每个分支：** 用冻结的滑动统计量 $(\mu_o, \sigma_o^2)$ 和参数 $(\gamma_o, \beta_o)$：
  $$\hat{\mathbf{W}}_o = \frac{\gamma_o}{\sqrt{\sigma_o^2 + \epsilon}}\,\mathbf{W}_o, \qquad \hat{b}_o = \beta_o + \frac{\gamma_o(b_o - \mu_o)}{\sqrt{\sigma_o^2 + \epsilon}}$$
- **2. 把 $1\times 1$ 与恒等嵌入为 $3\times 3$ 核：** 把 $1\times 1$ 核四周补一圈零；把通道 $o$ 上的恒等写成一个中心抽头 $(i=o, 1, 1)$ 为 $1$、其余为 $0$ 的 $3\times 3$ 核。
- **3. 由线性性求和：** $\hat{\mathbf{W}}_{\text{fused}} = \hat{\mathbf{W}}^{(3)} + \hat{\mathbf{W}}^{(1)} + \hat{\mathbf{W}}^{(0)}$，$\hat{\mathbf{b}}_{\text{fused}} = \hat{\mathbf{b}}^{(3)} + \hat{\mathbf{b}}^{(1)} + \hat{\mathbf{b}}^{(0)}$。
:::

::: {.col .fig}
![](../img/arch-repvgg-kernels.svg){.nostretch width=86%}
:::
:::
:::

::: {.slide title="实现分支融合（`fuse_bn` 与 `fuse_block`）"}
[RepVGG 融合代码]{.kicker}

把每个分支的 BatchNorm 折叠进 $3\times 3$ 核，再把三者求和成一个卷积：

@efficient-convnets-fusing-the-branches-1
:::

::: {.slide title="严格的 FP32 等价对比 INT8 量化陷阱"}
[代码验证与部署陷阱]{.kicker}

我们实现 `fuse_bn` 和 `fuse_block`，在 `float32` 中验证严格等价，并重点指出一个训练后量化的关键危险：

::: {.cols .vc}
::: {.col}
- **精确到 FP32 舍入（$\sim 10^{-6}$）：** 更新滑动统计量并随机化 $(\gamma, \beta)$ 后，融合的 $3\times 3$ 层与三分支块在 $10^{-6}$ 以内一致。
- **陷阱——FP32 等价 ≠ INT8 等价（Chu 等，2024）：** 由于 $\hat{\mathbf{W}}_{\text{fused}}$ 的中心抽头是三个尺度悬殊、各自独立归一化的分支之和（$\gamma_o / \sqrt{\sigma_o^2 + \epsilon}$），融合后的权重出现重尾离群值。朴素的 8 位均匀量化（256 档）使融合后的 RepVGG-B0 在 ImageNet 上从 **$75.1\%$ 崩到 $40.2\%$**（可通过 QAT 或分支尺度正则化恢复）。
:::

::: {.col .fig}
@!efficient-convnets-fusing-the-branches-2
:::
:::
:::

::: {.slide title="概念检验：可分节省、SE 开销与 BN 折叠"}
[概念检验]{.kicker}

解出这三道定量效率检验题：

1. **可分 $7\times 7$ 的节省：** 在 ConvNeXt（§{sec_convnext}）中，一个块使用 $7\times 7$ 逐通道卷积接 $1\times 1$ 卷积，宽度 $c_{\textrm{i}} = c_{\textrm{o}} = 96$。这个深度可分对比 $c = 96$ 的稠密 $7\times 7$ 卷积便宜多少倍？
2. **Squeeze-and-Excitation 开销：** 在 $14\times 14$ 分辨率、$c = 256$ 通道的 stage 上，比较 SE 门（$r = 4$）与一个稠密 $3\times 3$ 卷积（$256 \to 256$）的乘加数。
3. **手工 BN 折叠：** 某无偏置卷积通道（$b_o = 0$）的核为 $\mathbf{W}_o$，后接 BatchNorm：滑动均值 $\mu_o = 0.5$、滑动方差 $\sigma_o^2 + \epsilon = 0.25$、缩放 $\gamma_o = 1$、平移 $\beta_o = 0$。折叠后的核 $\hat{\mathbf{W}}_o$ 和偏置 $\hat{b}_o$ 是多少？

::: {.d2l-note .fragment .fade-up}
**Answers:**

1. 缩减比：$1/c_{\textrm{o}} + 1/k^2 = 1/96 + 1/49 \approx 0.0308$，即**便宜 $32.4\times$**（随 $c_{\textrm{o}}$ 增大逼近 $49\times$）。
2. **SE 门：** $2 c^2 / r = 2(256^2)/4 = 32{,}768$ 次乘加（作用于 $1\times 1$ 池化后的向量）。**稠密 $3\times 3$ 卷积：** $14^2 \cdot 9 \cdot 256^2 \approx 115.6\text{M}$ 次乘加。SE 门只增加 **$0.028\%$** 的算术开销。
3. 缩放因子 $\gamma_o / \sqrt{\sigma_o^2 + \epsilon} = 1 / \sqrt{0.25} = 2$。因此 $\hat{\mathbf{W}}_o = 2\mathbf{W}_o$，$\hat{b}_o = 0 + 2(0 - 0.5) = -1$。
:::
:::

::: {.slide title="小结：高效卷积网络的要点"}
[小结]{.kicker}

| 技术 | 数学/结构形式 | 效率收益与实践告诫 |
|:--|:--|:--|
| **深度可分卷积** | 逐通道 $k\times k$（$g=c_{\textrm{i}}$）+ 逐点 $1\times 1$（$c_{\textrm{i}}\to c_{\textrm{o}}$） | 把权重和乘加削减到 $1/c_{\textrm{o}} + 1/k^2$（$3\times 3$ 时约 $1/9$），但逐通道步的算术强度低（每次读取仅 $9$ 次乘加） |
| **倒置瓶颈（MBConv）** | 细残差（$c$）$\to$ $1\times 1$（$tc$）$\to$ 逐通道 $3\times 3$（$tc$）$\to$ 线性 $1\times 1$（$c$） | 使块间张量在 SRAM 中保持细窄；省去最后的 ReLU 以防止窄 bottleneck中的秩坍塌 |
| **复合缩放** | 按 $(d, w, r) \leftarrow (\alpha^\phi d, \beta^\phi w, \gamma^\phi r)$ 缩放，$\alpha\beta^2\gamma^2 \approx 2$ | 同时平衡感受野、特征容量与图像细节（EfficientNet） |
| **Squeeze-and-Excitation（SE）** | $\mathbf{X} \odot \sigma(\mathbf{W}_2\,\textrm{ReLU}(\mathbf{W}_1\,\textrm{GAP}(\mathbf{X})))$ | 仅用 $2c^2/r$ 个权重和 $<0.1\%$ 的 FLOPs 实现全局通道注意力 |
| **RepVGG 重参数化** | 把 $\textrm{BN}$ 折叠进 $3\times 3$、$1\times 1$、$\mathbf{I}$ 分支并求和为一个 $3\times 3$ 卷积 | 多分支可训练性 + 单路径 FP32 推断速度；INT8 量化需要控制分支尺度 |
:::

