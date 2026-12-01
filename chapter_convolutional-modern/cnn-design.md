```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 卷积网络设计空间
:label:`sec_cnn-design`

我们在本章构建的大多数网络都是手工设计的：在每个 stage 固定一小组结构超参数——
堆叠多少个块、每个 stage 输出多少通道、用哪种块拓扑。这些数字从何而来？是否有普
适的原理支配它们？回顾我们的模型，能得到的指引出奇地少：ResNet-18 每个 stage 用
$(2, 2, 2, 2)$ 个块，ResNet-50 用 $(3, 4, 6, 3)$，ConvNeXt-T 用 $(3, 3, 9, 3)$——
借自 Swin 并只验证过一次。更糟的是，这些参数紧密互动：在固定算力预算下，把一个
stage 加深就迫使它变窄，而分组卷积又为更宽的通道腾出算力。穷举搜索根本不可行：
四个 stage、每 stage 四个数字，即使每个数字只有两种选择，也会产生
$2^{16} = 65{,}536$ 个不同的网络，每个都需要单独的训练运行。即便暴力搜索挖出了一个
获胜网络，单点估计也无法揭示*哪些*设计选择起了作用，以及如何把它们适配到新的算
力预算或构建块上。

*神经架构搜索*（NAS）:cite:`zoph2016neural,liu2018darts` 产生了 EfficientNet
（:numref:`sec_efficient_cnns`），它把单模型选择自动化了，但与手工设计一样，它
返回的仍是一个单点解，而非可复用的科学规律。:citet:`Radosavovic.Kosaraju.Girshick.ea.2020`
走上了一条根本不同的路：比较整个*设计空间*——即由共享模板和一小组约束生成的网络
族群。通过从设计空间中采样网络、短暂训练它们、并检验某个提议的约束能否改善整个
族群的*误差分布*，他们提炼出了定义 *RegNet* 家族的简单、可泛化的设计规则。下面
我们实现他们的 AnyNet 模板，走完他们的 ImageNet 族群证据（每个空间 500 个模型），
在两个小型 Fashion-MNIST 族群上亲自检验他们最强的规则，并让一个紧凑的 RegNet 与
ResNet-18 正面对决。

```{.python .input #cnn-design-designing-convolutional-network-architectures}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #cnn-design-designing-convolutional-network-architectures}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #cnn-design-designing-convolutional-network-architectures}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #cnn-design-designing-convolutional-network-architectures}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## AnyNet 设计空间
:label:`subsec_the-anynet-design-space`

纵观本章，现代卷积网络都收敛到了 :numref:`sec_googlenet` 引入的三段式
stem--body--head 模板上。*stem* 用一个或少数几个卷积处理原始像素，通常立即下采
样；*body* 通过一列 *stage* 完成大部分计算，每个 stage 在固定分辨率上重复同一
种*块*，同时在每个 stage 边界上把空间维度减半、通道加宽；*head* 通过全局平均池
化和线性层把最终特征张量映射为类别 logits。ResNet 的四个 stage 分别以输入分辨
率的 $1/4$、$1/8$、$1/16$ 和 $1/32$ 输出特征——这一多尺度金字塔一路沿用到
ConvNeXt，主要因为下游的目标检测和分割头会同时使用全部四个尺度
（:numref:`sec_multiscale-object-detection`）。

### 手工设计网络的 stage 参数

:numref:`tab_hand_designed_stages` 并排比较了本章四个里程碑式的架构。注意，虽然
每一行中通道宽度都从一个 stage 到下一个干净地翻倍，但 stage 深度却看不出明显的
规律。

:四个手工设计网络（ImageNet 版本）的 stage 深度与宽度。
:label:`tab_hand_designed_stages`

| 网络 | 每个 stage 的块数 | 每个 stage 的输出通道 | 块 |
|:--|:--|:--|:--|
| ResNet-18（:numref:`sec_resnet`） | 2, 2, 2, 2 | 64, 128, 256, 512 | 两个 $3 \times 3$ 卷积 |
| ResNet-50 :cite:`He.Zhang.Ren.ea.2016` | 3, 4, 6, 3 | 256, 512, 1024, 2048 | $1 \times 1$、$3 \times 3$、$1 \times 1$ bottleneck |
| ResNeXt-50（:numref:`subsec_resnext`） | 3, 4, 6, 3 | 256, 512, 1024, 2048 | 32 组的 bottleneck |
| ConvNeXt-T（:numref:`sec_convnext`） | 3, 3, 9, 3 | 96, 192, 384, 768 | $7 \times 7$ 逐通道、倒置瓶颈 |

:citet:`Radosavovic.Kosaraju.Girshick.ea.2020` 的 *AnyNet* 设计空间锁定了这一宏观
模板，而让 stage 超参数保持自由（:numref:`fig_anynet_full`）。它的 stem 是单个步幅
2 的 $3 \times 3$ 卷积，输出 $c_0 = 32$ 个通道，后接批归一化和 ReLU（在 ImageNet
上读 RGB 图像，在 Fashion-MNIST 上读单张灰度通道）。它的 body 包含四个 stage，第
$i$ 个 stage 堆叠 $d_i$ 个 ResNeXt 块（:numref:`fig_resnext_block`）：一个 $1 \times
1$ 卷积把 $c_i$ 个通道投影到 $c_i / b_i$，一个分组的 $3 \times 3$ 卷积处理 $g_i$ 大
小的组，第二个 $1 \times 1$ 卷积恢复 $c_i$ 个通道，每个卷积后都有批归一化，并带残
差捷径。（注意论文的记号：$b_i$ 是*bottleneck比例*，因此 :numref:`subsec_resnext`
中记作 $b$ 的 bottleneck宽度在这里是 $c_i / b_i$。）每个 stage 的开头块以步幅 2
把空间分辨率减半，并通过步幅 2 的 $1 \times 1$ 卷积投影捷径。全局平均池化和线性
分类器构成 head。

![AnyNet 设计空间：一个 stem、四个 stage 的 body 和一个 head。stage $\mathit{i}$ 把 ResNeXt 块重复 $\mathit{d_i}$ 次；每个 stage 的第一个块把分辨率减半。标注给出 $\mathit{r} \times \mathit{r}$ 输入下每个部分之后的通道数和分辨率；head 输出 $\mathit{n}$ 个类别得分。每个 stage 的自由选择是深度 $\mathit{d_i}$、宽度 $\mathit{c_i}$、组宽 $\mathit{g_i}$ 和 bottleneck比例 $\mathit{b_i}$。](../img/arch-anynet.svg)
:label:`fig_anynet_full`

因此每个 stage 暴露出四个自由度：深度 $d_i$、输出宽度 $c_i$、bottleneck比例 $b_i
\geq 1$ 和*组宽* $g_i$（每组内的通道数；不要与 :numref:`subsec_resnext` 中的*组
数* $g$ 混淆——`d2l.ResNeXtBlock` 的 `groups` 参数的含义仍是后者）。跨越四个
stage，这 16 个自由数字（深度采样到 16、宽度按 8 的步长采样到 1024、bottleneck比
例取 $\{1, 2, 4\}$、组宽取到 32 的 2 的幂）张成约
$(16 \cdot 128 \cdot 3 \cdot 6)^4 \approx 2 \times 10^{18}$ 个候选架构：无法枚
举，却可以轻而易举地随机采样。在 $224 \times 224$ 的 ImageNet 输入上，stem 和四
个 stage 共执行五次空间减半，终点为 $224 / 2^5 = 7 \times 7$。

### 实现 AnyNet

为了在代码中探索这个空间，我们构建一个由 stage 元组驱动的通用 `AnyNet` 构造器，
从它的三层 stem 开始。

```{.python .input #cnn-design-the-anynet-design-space-1}
%%tab mxnet
class AnyNet(d2l.Classifier):
    def stem(self, num_channels):
        net = nn.HybridSequential()
        net.add(nn.Conv2D(num_channels, kernel_size=3, padding=1, strides=2,
                          use_bias=False),
                nn.BatchNorm(), nn.Activation('relu'))
        return net
```

```{.python .input #cnn-design-the-anynet-design-space-1}
%%tab pytorch
class AnyNet(d2l.Classifier):
    def stem(self, num_channels):
        return nn.Sequential(
            nn.LazyConv2d(num_channels, kernel_size=3, stride=2, padding=1,
                          bias=False),
            nn.LazyBatchNorm2d(), nn.ReLU())
```

```{.python .input #cnn-design-the-anynet-design-space-1}
%%tab tensorflow
def he_init():  # He initialization; Keras needs one instance per layer
    return tf.keras.initializers.VarianceScaling(2.0, 'fan_in',
                                                 'untruncated_normal')

class AnyNet(d2l.Classifier):
    def stem(self, num_channels):
        return tf.keras.models.Sequential([
            tf.keras.layers.ZeroPadding2D(1),  # Pad every side
            tf.keras.layers.Conv2D(num_channels, kernel_size=3, strides=2,
                                   use_bias=False,
                                   kernel_initializer=he_init()),
            tf.keras.layers.BatchNormalization(momentum=0.9, epsilon=1e-5),
            tf.keras.layers.Activation('relu')])
```

```{.python .input #cnn-design-the-anynet-design-space-1}
%%tab jax
he = nnx.initializers.variance_scaling(2.0, 'fan_in', 'normal')

class AnyNet(d2l.Classifier):
    def __init__(self, arch, stem_channels, lr=0.1, num_classes=10,
                 in_channels=1, rngs=None):
        super().__init__()
        self.save_hyperparameters(ignore=['rngs'])
        rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
        self.net = self.create_net(in_channels, rngs)

    def stem(self, in_channels, num_channels, rngs):
        return nnx.Sequential(
            nnx.Conv(in_channels, num_channels, kernel_size=(3, 3),
                     strides=(2, 2), padding=(1, 1), use_bias=False,
                     kernel_init=he, rngs=rngs),
            nnx.BatchNorm(num_channels, momentum=0.9,
                          use_fast_variance=False, rngs=rngs), nnx.relu)
```

每个 stage 堆叠 `depth` 个 `d2l.ResNeXtBlock`（:numref:`subsec_resnext`）实例，按
输出宽度 $c_i$、组数和 `bot_mul` $= 1/b_i$ 参数化（因此组宽等于
$(c_i/b_i)/\text{groups}$），步幅 2 只施加在开头块上。

```{.python .input #cnn-design-the-anynet-design-space-2}
%%tab mxnet
@d2l.add_to_class(AnyNet)
def stage(self, depth, num_channels, groups, bot_mul):
    net = nn.HybridSequential()
    for i in range(depth):
        if i == 0:
            net.add(d2l.ResNeXtBlock(
                num_channels, groups, bot_mul, use_1x1conv=True, strides=2))
        else:
            net.add(d2l.ResNeXtBlock(
                num_channels, groups, bot_mul))
    return net
```

```{.python .input #cnn-design-the-anynet-design-space-2}
%%tab pytorch
@d2l.add_to_class(AnyNet)
def stage(self, depth, num_channels, groups, bot_mul):
    blk = []
    for i in range(depth):
        if i == 0:
            blk.append(d2l.ResNeXtBlock(num_channels, groups, bot_mul,
                use_1x1conv=True, strides=2))
        else:
            blk.append(d2l.ResNeXtBlock(num_channels, groups, bot_mul))
    return nn.Sequential(*blk)
```

```{.python .input #cnn-design-the-anynet-design-space-2}
%%tab tensorflow
@d2l.add_to_class(AnyNet)
def stage(self, depth, num_channels, groups, bot_mul):
    net = tf.keras.models.Sequential()
    for i in range(depth):
        if i == 0:
            net.add(d2l.ResNeXtBlock(num_channels, groups, bot_mul,
                use_1x1conv=True, strides=2))
        else:
            net.add(d2l.ResNeXtBlock(num_channels, groups, bot_mul))
    return net
```

```{.python .input #cnn-design-the-anynet-design-space-2}
%%tab jax
@d2l.add_to_class(AnyNet)
def stage(self, depth, num_channels, groups, bot_mul, in_channels, rngs):
    blk = []
    for i in range(depth):
        if i == 0:
            blk.append(d2l.ResNeXtBlock(num_channels, groups, bot_mul,
                use_1x1conv=True, strides=(2, 2), in_channels=in_channels,
                rngs=rngs))
        else:
            blk.append(d2l.ResNeXtBlock(num_channels, groups, bot_mul,
                                        in_channels=num_channels, rngs=rngs))
    return nnx.Sequential(*blk)
```

把 stem、`arch` 中每个 `(depth, num_channels, groups, bot_mul)` 条目对应的一个
stage，以及全局池化的 head 组装起来，`AnyNet` 便告完成。与 :numref:`sec_resnet`
一样，所有卷积和线性权重使用 He 初始化（:numref:`subsec_he_init`），卷积在批归一
化之前省去偏置。

```{.python .input #cnn-design-the-anynet-design-space-3}
%%tab mxnet
@d2l.add_to_class(AnyNet)
def __init__(self, arch, stem_channels, lr=0.1, num_classes=10):
    super(AnyNet, self).__init__()
    self.save_hyperparameters()
    self.net = nn.HybridSequential()
    self.net.add(self.stem(stem_channels))
    for s in arch:
        self.net.add(self.stage(*s))
    self.net.add(nn.GlobalAvgPool2D(), nn.Dense(num_classes))
    self.net.initialize(init.MSRAPrelu('in', 0))  # He initialization
    self.net.hybridize()  # Compile the network into one graph
```

```{.python .input #cnn-design-the-anynet-design-space-3}
%%tab pytorch
@d2l.add_to_class(AnyNet)
def __init__(self, arch, stem_channels, lr=0.1, num_classes=10):
    super(AnyNet, self).__init__()
    self.save_hyperparameters()
    self.net = nn.Sequential(self.stem(stem_channels))
    for i, s in enumerate(arch):
        self.net.add_module(f'stage{i+1}', self.stage(*s))
    self.net.add_module('head', nn.Sequential(
        nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(),
        nn.LazyLinear(num_classes)))

@d2l.add_to_class(AnyNet)
def weight_init(self, module):
    # The Trainer calls this after the first minibatch fixed the shapes
    if type(module) in (nn.Linear, nn.Conv2d):
        nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
        if module.bias is not None:
            nn.init.zeros_(module.bias)
```

```{.python .input #cnn-design-the-anynet-design-space-3}
%%tab tensorflow
@d2l.add_to_class(AnyNet)
def __init__(self, arch, stem_channels, lr=0.1, num_classes=10):
    super(AnyNet, self).__init__()
    self.save_hyperparameters()
    self.net = tf.keras.models.Sequential([self.stem(stem_channels)])
    for s in arch:
        self.net.add(self.stage(*s))
    self.net.add(tf.keras.models.Sequential([
        tf.keras.layers.GlobalAvgPool2D(),
        tf.keras.layers.Dense(num_classes, kernel_initializer=he_init())]))
```

```{.python .input #cnn-design-the-anynet-design-space-3}
%%tab jax
@d2l.add_to_class(AnyNet)
def create_net(self, in_channels, rngs):
    layers = [self.stem(in_channels, self.stem_channels, rngs)]
    stage_channels = self.stem_channels
    for s in self.arch:
        layers.append(self.stage(*s, stage_channels, rngs))
        stage_channels = s[1]
    layers.append(nnx.Sequential(
        global_avg_pool,
        nnx.Linear(stage_channels, self.num_classes, kernel_init=he,
                   rngs=rngs)))
    return nnx.Sequential(*layers)

def global_avg_pool(X):  # Average over height and width (NHWC)
    return X.mean(axis=(1, 2))
```

由于设计空间中每个被采样的模型都必须在完全相同的训练协议下评判，我们把优化器直接
挂在 `AnyNet` 上——对齐 :citet:`Radosavovic.Kosaraju.Girshick.ea.2020` 使用的协议
（即 :numref:`sec_training_recipes` 中的配方 A）：动量 0.9 的 SGD
（:numref:`sec_efficient_cnns`、:numref:`chap_optimization`）、耦合权重衰减
（:numref:`sec_weight_decay`），以及贯穿本章的 `d2l.cosine_warmup` 调度
（:numref:`sec_alexnet`，在 `num_steps` 的前 10% 内预热到 `lr`，再沿半余弦衰减到
零）。论文为 100 个 ImageNet epoch 设置的权重衰减为 $5 \times 10^{-5}$；对我们的
较短 Fashion-MNIST 运行，我们使用 $10^{-3}$——它对 `RegNetX32`
（:numref:`subsec_regnet`）调参效果最好，对 `ResNet18` 也同样表现良好。

```{.python .input #cnn-design-training-1}
%%tab mxnet
@d2l.add_to_class(AnyNet)
def configure_optimizers(self):
    warmup = self.num_steps // 10
    schedule = lambda t: self.lr * d2l.cosine_warmup(  # MXNet counts
        t - 1, self.num_steps, warmup)  # updates from 1
    return gluon.Trainer(self.collect_params(), 'sgd', {
        'learning_rate': None, 'lr_scheduler': schedule,
        'momentum': 0.9, 'wd': 1e-3})  # wd: weight decay in the gradient
```

```{.python .input #cnn-design-training-1}
%%tab pytorch
@d2l.add_to_class(AnyNet)
def configure_optimizers(self):
    optim = torch.optim.SGD(self.parameters(), lr=self.lr, momentum=0.9,
                            weight_decay=1e-3)  # Decay added to the gradient
    warmup = self.num_steps // 10
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optim, lambda t: d2l.cosine_warmup(t, self.num_steps, warmup))
    return optim, schedule  # The Trainer steps it after every minibatch
```

```{.python .input #cnn-design-training-1}
%%tab tensorflow
class CoupledSGD(tf.keras.optimizers.SGD):
    """SGD that adds weight decay to the gradient (L2 regularization)."""
    def __init__(self, weight_decay, **kwargs):
        super().__init__(**kwargs)
        self.l2 = weight_decay

    def apply_gradients(self, grads_and_vars):
        return super().apply_gradients(
            [(g + self.l2 * v, v) for g, v in grads_and_vars])

@d2l.add_to_class(AnyNet)
def configure_optimizers(self):
    warmup = self.num_steps // 10
    schedule = lambda: self.lr * d2l.cosine_warmup(
        optim.iterations, self.num_steps, warmup)
    optim = CoupledSGD(1e-3, learning_rate=schedule, momentum=0.9)
    return optim
```

```{.python .input #cnn-design-training-1}
%%tab jax
@d2l.add_to_class(AnyNet)
def configure_optimizers(self):
    warmup = self.num_steps // 10
    schedule = lambda t: self.lr * d2l.cosine_warmup(
        t, self.num_steps, warmup)
    return optax.chain(optax.add_decayed_weights(1e-3),  # In the gradient
                       optax.sgd(schedule, momentum=0.9))
```

:begin_tab:`tensorflow`
Keras 优化器的 `weight_decay` 参数会直接缩小权重，绕过动量缓冲区。与
:numref:`sec_training_recipes` 中一样，`CoupledSGD` 把衰减加到梯度上。
:end_tab:

## 比较设计空间
:label:`subsec_design_space_distributions`

如果从不在任一空间中找出单一最优架构，我们该如何比较两个庞大的设计空间？
:citet:`radosavovic2019network` 依赖四个工作假设，使一个规模适中的短暂训练模型样
本能忠实地代表整个空间：

1. **好的原则大量存在。** 满足合理设计规则的网络中有许多表现良好（干草堆里有许多
   好针），因此优化架构上的一个*分布*是有意义的。
1. **短程训练的排名可迁移。** 短暂训练后的验证精度与最终收敛精度高度相关（这使论
   文能做 10-epoch 的 ImageNet 运行，下文做 1-epoch 的 Fashion-MNIST 运行）。
1. **小尺度的发现可外推。** 在低算力预算下发现的规律在放大到大模型后继续成立（文
   末给出了规模上的验证）。
1. **设计因素大致解耦。** 单个结构约束可以依次评估，而没有严重的隐藏互动。

这四个假设没有一个可以先验保证（第二和第三条尤其强），下面的习题将在小尺度上直
接检验它们。

接受这些假设后，我们从空间中抽取 $n$ 个随机网络，各自短暂训练，并记录它们的验证
误差 $e_1, \ldots, e_n$。*经验累积分布函数*（CDF）在每 个误差阈值 $e$ 处给出误差
不超过 $e$ 的被采样模型比例：

$$\hat{F}(e) = \frac{1}{n}\sum_{j=1}^n \mathbf{1}(e_j \leq e).$$
:eqlabel:`eq_edf`

CDF 曲线升得越高、越靠左，空间中精确的网络就越丰富。当一个空间的 CDF 均匀地位于
另一个之上时，从前一个空间随机抽取的模型胜过任何误差阈值的概率都更高——即使两个
空间中最好的那个模型恰好相同。

借助这一视角，:citet:`Radosavovic.Kosaraju.Girshick.ea.2020` 在约 4 亿次乘加
（400 MFLOPs）下为每个空间采样 500 个网络，各自训练 10 个 ImageNet epoch，并把
得到的 CDF 画在 :numref:`fig_regnet-fig` 中，一次一条规则地收紧无约束的
AnyNetX$_A$ 空间。让全部四个 stage 共享单个 bottleneck比例 $b$（AnyNetX$_B$），
再共享单个组宽 $g$（AnyNetX$_C$），误差分布纹丝不动（平均误差约 49%）——这本身
就是一大收获：在不损失精度的情况下消除了 16 个自由超参数中的 6 个。戏剧性的突破
来自对 *stage 宽度*的约束：要求宽度非递减（$c_{i+1} \geq c_i$）把族群平均误差整
整砍掉六个百分点至约 43%，而恒定或递减的宽度则使平均误差恶化到 56% 和 63%。要求
深度非递减（$d_{i+1} \geq d_i$）再修掉半个百分点，而恒定或递减的深度则落于其后。

![设计空间的误差 CDF，复现自 :citet:`Radosavovic.Kosaraju.Girshick.ea.2020`：每个空间采样 500 个网络，各自在约 4 亿次乘加下于 ImageNet 上训练 10 个 epoch。图例给出最小和平均 top-1 误差（%）；$w_i$ 是论文中宽度 $c_i$ 的记号。上：所有 stage 共享一个 bottleneck比例（AnyNetX$_B$）对比不共享（AnyNetX$_A$），随后再加一个共享组宽（AnyNetX$_C$）。下：跨 stage 递增、恒定或递减的宽度；以及在宽度递增的空间（AnyNetX$_D$）中同样变化的深度。](../img/regnet-fig.png)
:label:`fig_regnet-fig`

由于经验规则依赖于数据集、算力预算和块类型，针对唯一最强的规则——宽度增长对
比宽度收缩——把完全相同的族群方法应用到 Fashion-MNIST 上是富有启发性的。我们用
32 通道的 stem 和 ResNeXt 块（$b = 1$、组宽 16）定义两个两 stage 空间，抽取
stage 深度 $d_i \in \{1, \ldots, 8\}$ 和宽度 $c_i \in \{16, 32, \ldots, 256\}$，
在一个空间中约束 $c_1 < c_2$，在另一个中约束 $c_1 > c_2$。与论文一样，我们通过
汇总 stem、每个块和所有投影捷径的乘加数来匹配算力预算（:numref:`sec_alexnet`）。

```{.python .input #cnn-design-comparing-design-spaces-1}
def mult_adds(arch, r, stem_channels=32, group_width=16, num_classes=10):
    """Multiply-adds of an AnyNet with k = 1 for one r x r image; arch holds
    (depth, width) for each stage."""
    r //= 2  # The stem halves the resolution
    total, c_in = r * r * 9 * stem_channels, stem_channels  # Grayscale input
    for d, c in arch:
        total += r * r * c_in * c  # First 1 x 1 convolution, before the stride
        r //= 2
        total += r * r * c_in * c  # 1 x 1 convolution of the shortcut
        total += r * r * c * c * (2 * d - 1)  # The other 1 x 1 convolutions
        total += r * r * 9 * group_width * c * d  # Grouped 3 x 3 convolutions
        c_in = c
    return total + c_in * num_classes  # Linear head
```

为了抽取候选模型，我们采样两个深度和两个互不相同的宽度，按该空间的约束对宽度排
序，并且只有当乘加数落在我们每张 $96 \times 96$ 图像 112M 预算的 20% 以内时才接受
这次抽取（与我们在 :numref:`subsec_regnet` 中训练的 `RegNetX32` 模型匹配）。

```{.python .input #cnn-design-comparing-design-spaces-2}
def sample_arch(rng, increasing, r=96, budget=112e6):
    """Depths and widths of two stages at about `budget` multiply-adds."""
    while True:
        depths = rng.integers(1, 9, size=2).tolist()
        widths = sorted(rng.choice(np.arange(16, 257, 16), 2, replace=False)
                        .tolist(), reverse=not increasing)
        arch = tuple(zip(depths, widths))
        if abs(mult_adds(arch, r) / budget - 1) <= 0.2:
            return arch

rng = np.random.default_rng()
for increasing in (True, False):
    arch = sample_arch(rng, increasing)
    print(arch, f'{mult_adds(arch, 96) / 1e6:.0f} million multiply-adds')
```

在算力匹配的条件下，宽度递减的模型把通道花在高分辨率的早期特征图上，而在顶部收
窄。下面我们用 `AnyNet` 的优化器把每个采样的架构训练一个 epoch（是
:numref:`subsec_regnet` 完整运行时长的十分之一），并记录其验证误差。

```{.python .input #cnn-design-comparing-design-spaces-3}
%%tab mxnet, pytorch, jax
def population_errors(rng, increasing, data, n, num_epochs=1):
    """Validation errors of n networks sampled from one design space."""
    errors = []
    for _ in range(n):
        arch = sample_arch(rng, increasing)
        model = AnyNet(tuple((d, c, c // 16, 1) for d, c in arch), 32)
        model.num_steps = num_epochs * len(data.train_dataloader())
        trainer = d2l.Trainer(max_epochs=num_epochs, num_gpus=1)
        trainer.board.display = False  # We plot the errors ourselves
        trainer.fit(model, data)
        errors.append(1 - float(trainer.history['val_acc'][-1]))
    return np.array(errors)
```

```{.python .input #cnn-design-comparing-design-spaces-3}
%%tab tensorflow
def population_errors(rng, increasing, data, n, num_epochs=1):
    """Validation errors of n networks sampled from one design space."""
    errors = []
    for _ in range(n):
        arch = sample_arch(rng, increasing)
        trainer = d2l.Trainer(max_epochs=num_epochs)
        trainer.board.display = False  # We plot the errors ourselves
        with d2l.try_gpu():
            model = AnyNet(tuple((d, c, c // 16, 1) for d, c in arch), 32)
            model.num_steps = num_epochs * len(data.train_dataloader())
            trainer.fit(model, data)
        errors.append(1 - float(trainer.history['val_acc'][-1]))
    return np.array(errors)
```

每个空间我们抽取并训练 12 个模型（共 24 次单 epoch 运行）。

```{.python .input #cnn-design-comparing-design-spaces-4}
data = d2l.FashionMNIST(batch_size=128, resize=(96, 96))
spaces = {'increasing widths': True, 'decreasing widths': False}
errors = {name: population_errors(rng, increasing, data, 12)
          for name, increasing in spaces.items()}
```

绘制经验 CDF :eqref:`eq_edf` 会得到一个阶梯函数，在每个排序后的验证误差处跳升
$1/n$。

```{.python .input #cnn-design-comparing-design-spaces-5}
def ecdf(e):
    """Corners of the step function of the empirical CDF of e."""
    e = np.sort(e)
    return np.repeat(e, 2), np.repeat(np.arange(len(e) + 1) / len(e), 2)[1:-1]

X, Y = zip(*(ecdf(e) for e in errors.values()))
d2l.plot(list(X), list(Y), xlabel='validation error',
         ylabel='fraction of networks', legend=list(errors),
         legend_loc='outside', figsize=(5, 2.5))
for name, e in errors.items():
    print(f'{name}: mean error {e.mean():.3f}, minimum {e.min():.3f}')
```

这里两条 CDF 大量重叠：在反复抽取中，平均误差徘徊在 12% 附近、相差不足一个百分点
（通常略微偏向宽度递增），而两个空间中最优的模型都落在 11% 左右。在 ImageNet 上
值二十个百分点的平均误差约束，在 Fashion-MNIST 上缩水到不足一个百分点——小到每
个空间 12 个样本无法把它干净地分开。这是一个发人深省却又极具启发性的发现：在一
个几乎任何合理的卷积网络都能在一个 epoch 内达到约 88% 的简单十类数据集上，架构约
束几乎没有区分族群的空间。设计规律从来不是普适定律；它们的量级直接取决于发现它
们的任务的复杂度。

## RegNet
:label:`subsec_regnet`

### 设计原则

把 ImageNet 上存活的约束合并起来，定义了紧凑的 AnyNetX$_E$ 设计空间：

* 所有 stage 共享单个 bottleneck比例 $b$；
* 所有 stage 共享单个组宽 $g$；
* stage 宽度非递减，$c_{i} \leq c_{i+1}$；
* stage 深度非递减，$d_{i} \leq d_{i+1}$。

检查 AnyNetX$_E$ 中表现最好的网络，会揭示一个更惊人的模式。把块自下而上依次编号
为 $j = 0, 1, \ldots$，最优的块宽度遵循一条简单的线性斜坡

$$u_j = u_0 + a j,$$

由初始宽度 $u_0$ 和斜率 $a > 0$ 参数化。由于一个 stage 内的每个块共享同一个宽度，
RegNet 把每个 $u_j$ 量化到一张几何网格上——很似 :numref:`tab_hand_designed_stages`
中手工网络的倍增宽度——并把落在同一量化宽度上的连续块归入同一个 stage，形成干净
的阶梯。:numref:`fig_regnet_staircase` 展示了一个 RegNet 的阶梯，习题
:exref:`ex_cnn-design-quantized-widths` 请你算出另一个。出人意料的是，作者还发现
$b = 1$（完全不做内部瓶颈压缩）始终优于 ResNet-50 和 ResNeXt-50 的 $b = 4$
bottleneck。把量化的线性宽度与 $b = 1$ 相结合，定义了 *RegNetX* 家族：把 16 个任
意的 stage 数字坍缩为每个算力预算下仅几个可解释的参数。

![RegNetX-200MF（一个 13 块的网络）的量化线性宽度。线性斜坡 $u_j = u_0 + a j$ 上每块的宽度（圆点）吸附到几何网格 $u_0, u_0 m, u_0 m^2, \ldots$（虚线）最近的档位；同一档位上的连续块构成一个 stage。取 $u_0 = 24$、$a = 36.44$、$m = 2.49$，得到深度为 1、1、4、7 的四个 stage，宽度在取 8 的倍数取整后为 24、56、152、368 个通道。](../img/arch-regnet-staircase.svg)
:label:`fig_regnet_staircase`

### Fashion-MNIST 上的 RegNetX32

现在让我们构建一个遵守这些规则的紧凑 RegNet 风格网络，并与 ResNet-18 直接比较。
由于上采样的 $96 \times 96$ Fashion-MNIST 图像源自 $28 \times 28$ 的小图，运行四个
stage（五次减半）会把最后的 stage 缩到微小的 $6 \times 6$ 和 $3 \times 3$ 网格；
因此我们使用工作在 $24 \times 24$ 和 $12 \times 12$ 的两个 stage（习题
:exref:`ex_cnn-design-four-stages` 检验四个 stage 的情况）。在 32 通道的 stem 之后，
我们手工挑选递增的深度和宽度（stage 1 取 $d_1 = 4$、$c_1 = 64$，stage 2 取
$d_2 = 6$、$c_2 = 160$），配合 $b = 1$ 和共享组宽 $g = 16$（给出 $64/16 = 4$ 和
$160/16 = 10$ 个组）。一个 stem 卷积、十个三层块和一个线性分类器共 32 层，得名
`RegNetX32`。

```{.python .input #cnn-design-regnet-1}
%%tab mxnet, pytorch, tensorflow
class RegNetX32(AnyNet):
    def __init__(self, lr=0.1, num_classes=10, num_steps=None):
        stem_channels, group_width, bot_mul = 32, 16, 1
        depths, channels = (4, 6), (64, 160)
        super().__init__(  # The number of groups is c_i / g
            tuple((d, c, c // group_width, bot_mul)
                  for d, c in zip(depths, channels)),
            stem_channels, lr, num_classes)
        self.num_steps = num_steps  # Length of the learning-rate schedule
```

```{.python .input #cnn-design-regnet-1}
%%tab jax
class RegNetX32(AnyNet):
    def __init__(self, lr=0.1, num_classes=10, num_steps=None,
                 in_channels=1, rngs=None):
        stem_channels, group_width, bot_mul = 32, 16, 1
        depths, channels = (4, 6), (64, 160)
        super().__init__(  # The number of groups is c_i / g
            tuple((d, c, c // group_width, bot_mul)
                  for d, c in zip(depths, channels)),
            stem_channels, lr, num_classes, in_channels, rngs)
        self.num_steps = num_steps  # Length of the learning-rate schedule
```

检查 `layer_summary` 可以确认空间分辨率随通道加深干净地从 $96 \to 48 \to 24 \to 12$
逐级下降。

```{.python .input #cnn-design-regnet-2}
%%tab mxnet, pytorch
RegNetX32().layer_summary((1, 1, 96, 96))
```

```{.python .input #cnn-design-regnet-2}
%%tab tensorflow
RegNetX32().layer_summary((1, 96, 96, 1))
```

```{.python .input #cnn-design-regnet-2}
%%tab jax
RegNetX32().layer_summary((1, 96, 96, 1))
```

按 :numref:`sec_alexnet` 的方式核算算术量，`RegNetX32` 每张 $96 \times 96$ 图像执
行 1.12 亿次乘加——比 ResNet-18 的 3.19 亿次少了近三分之二。

让我们在 $96 \times 96$ Fashion-MNIST 上用 `AnyNet` 的动量 SGD 优化器、以峰值学习
率 0.1（带一个 epoch 的预热）、批量大小 128 训练 `RegNetX32` 10 个 epoch。


```{.python .input #cnn-design-training}
%%tab mxnet, pytorch, jax
data = d2l.FashionMNIST(batch_size=128, resize=(96, 96))
model = RegNetX32(lr=0.1, num_steps=10 * len(data.train_dataloader()))
trainer = d2l.Trainer(max_epochs=10, num_gpus=1)
trainer.fit(model, data)
```

```{.python .input #cnn-design-training}
%%tab tensorflow
data = d2l.FashionMNIST(batch_size=128, resize=(96, 96))
trainer = d2l.Trainer(max_epochs=10)
with d2l.try_gpu():
    model = RegNetX32(lr=0.1, num_steps=10 * len(data.train_dataloader()))
    trainer.fit(model, data)
```

10-epoch 训练运行结束后，我们调用 `d2l.num_params(model)` 报告 `RegNetX32` 的总参
数量，连同其最终验证精度 `trainer.history["val_acc"][-1]`。

```{.python .input #cnn-design-training-2}
print(f'{d2l.num_params(model):,} parameters, validation accuracy '
      f'{trainer.history["val_acc"][-1]:.3f}')
```

为了使比较严格受控，我们在完全相同的 `AnyNet` 优化器下训练 ResNet-18。由于
ResNet-18共享相同的 stem--body--head 结构，我们只需子类化 `AnyNet`，用
`d2l.Residual`（:numref:`sec_resnet`）覆写 `stem` 和 `stage`，并为每个 stage 传入
`(depth, width, stride)`。

```{.python .input #cnn-design-regnetx32-on-fashion-mnist-1}
%%tab mxnet
class ResNet18(AnyNet):
    def __init__(self, lr=0.1, num_classes=10, num_steps=None):
        super().__init__(((2, 64, 1), (2, 128, 2), (2, 256, 2), (2, 512, 2)),
                         64, lr, num_classes)
        self.num_steps = num_steps

    def stem(self, num_channels):
        net = nn.HybridSequential()
        net.add(nn.Conv2D(num_channels, kernel_size=7, strides=2, padding=3,
                          use_bias=False),
                nn.BatchNorm(), nn.Activation('relu'),
                nn.MaxPool2D(pool_size=3, strides=2, padding=1))
        return net

    def stage(self, depth, num_channels, stride):
        net = nn.HybridSequential()
        net.add(d2l.Residual(num_channels, use_1x1conv=stride > 1,
                             strides=stride))
        for _ in range(depth - 1):
            net.add(d2l.Residual(num_channels))
        return net
```

```{.python .input #cnn-design-regnetx32-on-fashion-mnist-1}
%%tab pytorch
class ResNet18(AnyNet):
    def __init__(self, lr=0.1, num_classes=10, num_steps=None):
        super().__init__(((2, 64, 1), (2, 128, 2), (2, 256, 2), (2, 512, 2)),
                         64, lr, num_classes)
        self.num_steps = num_steps

    def stem(self, num_channels):
        return nn.Sequential(
            nn.LazyConv2d(num_channels, kernel_size=7, stride=2, padding=3,
                          bias=False),
            nn.LazyBatchNorm2d(), nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1))

    def stage(self, depth, num_channels, stride):
        blk = [d2l.Residual(num_channels, use_1x1conv=stride > 1,
                            strides=stride)]
        blk += [d2l.Residual(num_channels) for _ in range(depth - 1)]
        return nn.Sequential(*blk)
```

```{.python .input #cnn-design-regnetx32-on-fashion-mnist-1}
%%tab tensorflow
class ResNet18(AnyNet):
    def __init__(self, lr=0.1, num_classes=10, num_steps=None):
        super().__init__(((2, 64, 1), (2, 128, 2), (2, 256, 2), (2, 512, 2)),
                         64, lr, num_classes)
        self.num_steps = num_steps

    def stem(self, num_channels):
        return tf.keras.models.Sequential([
            tf.keras.layers.ZeroPadding2D(3),  # Pad every side
            tf.keras.layers.Conv2D(num_channels, kernel_size=7, strides=2,
                                   use_bias=False,
                                   kernel_initializer=he_init()),
            tf.keras.layers.BatchNormalization(momentum=0.9, epsilon=1e-5),
            tf.keras.layers.Activation('relu'),
            tf.keras.layers.ZeroPadding2D(1),  # Zeros are safe after a ReLU
            tf.keras.layers.MaxPool2D(pool_size=3, strides=2)])

    def stage(self, depth, num_channels, stride):
        net = tf.keras.models.Sequential()
        net.add(d2l.Residual(num_channels, use_1x1conv=stride > 1,
                             strides=stride))
        for _ in range(depth - 1):
            net.add(d2l.Residual(num_channels))
        return net
```

```{.python .input #cnn-design-regnetx32-on-fashion-mnist-1}
%%tab jax
class ResNet18(AnyNet):
    def __init__(self, lr=0.1, num_classes=10, num_steps=None,
                 in_channels=1, rngs=None):
        super().__init__(((2, 64, 1), (2, 128, 2), (2, 256, 2), (2, 512, 2)),
                         64, lr, num_classes, in_channels, rngs)
        self.num_steps = num_steps

    def stem(self, in_channels, num_channels, rngs):
        return nnx.Sequential(
            nnx.Conv(in_channels, num_channels, kernel_size=(7, 7),
                     strides=(2, 2), padding=3, use_bias=False,
                     kernel_init=he, rngs=rngs),
            nnx.BatchNorm(num_channels, momentum=0.9,
                          use_fast_variance=False, rngs=rngs), nnx.relu,
            max_pool)

    def stage(self, depth, num_channels, stride, in_channels, rngs):
        blk = [d2l.Residual(num_channels, use_1x1conv=stride > 1,
                            strides=(stride, stride), in_channels=in_channels,
                            rngs=rngs)]
        blk += [d2l.Residual(num_channels, in_channels=num_channels,
                             rngs=rngs) for _ in range(depth - 1)]
        return nnx.Sequential(*blk)

def max_pool(X):  # 3x3 windows, stride 2, padding 1 on every side
    return nnx.max_pool(X, window_shape=(3, 3), strides=(2, 2),
                        padding=((1, 1), (1, 1)))
```

现在我们在完全相同的数据上训练 `ResNet18` 10 个 epoch。

```{.python .input #cnn-design-regnetx32-on-fashion-mnist-2}
%%tab mxnet, pytorch, jax
model = ResNet18(lr=0.1, num_steps=10 * len(data.train_dataloader()))
trainer = d2l.Trainer(max_epochs=10, num_gpus=1)
trainer.fit(model, data)
```

```{.python .input #cnn-design-regnetx32-on-fashion-mnist-2}
%%tab tensorflow
trainer = d2l.Trainer(max_epochs=10)
with d2l.try_gpu():
    model = ResNet18(lr=0.1, num_steps=10 * len(data.train_dataloader()))
    trainer.fit(model, data)
```

与之前一样，我们打印 `d2l.num_params(model)` 和最终验证精度
`trainer.history["val_acc"][-1]`，以便把 `ResNet18` 与 `RegNetX32` 直接比较。

```{.python .input #cnn-design-regnetx32-on-fashion-mnist-3}
print(f'{d2l.num_params(model):,} parameters, validation accuracy '
      f'{trainer.history["val_acc"][-1]:.3f}')
```


两种架构都在约 94% 的验证精度处收尾（多次运行为 93.7--94.2%），但 `RegNetX32` 只用
519,658 个参数，而 ResNet-18 用了 11,175,370 个——权重不足 5%，乘加只有三分之一
（112M 对 319M）。这一结果有三点细微之处：

1. **架构--优化器耦合：** 在无动量、无权重衰减的朴素 SGD（:numref:`sec_resnet`）
   下，`RegNetX32` 降到约 91%，而 ResNet-18 达到约 93%；只有在 RegNet 空间校准所
   用的动量加权重衰减协议下，`RegNetX32` 才追平。
1. **数据集天花板：** 放大到四 stage 的 RegNet（RegNetX-400MF、-800MF、-1.6GF；
   480 万--830 万参数）在 Fashion-MNIST 上同样停在 93--94% 的天花板。
1. **算术量对比 GPU 延迟：** `RegNetX32` 的一个 epoch 耗时约为 ResNet-18 的
   $1.5\times$，尽管乘加只有三分之一。乘加衡量的是算术量而非时间
   （:numref:`sec_efficient_cnns`）：`RegNetX32` 几乎深一倍，其众多狭窄的分组层每
   张图像写入约 $2.5\times$ 的激活，因此是内存流量而非算术量决定了节奏。RegNet 的
   作者在 ImageNet 上发现了同样的现象 :cite:`Radosavovic.Kosaraju.Girshick.ea.2020`：
   GPU 运行时间与激活数的相关性高于乘加数，激活数相同的 RegNetX 模型训练和运行
   速度与 ResNet 相当，而在乘加相近时，RegNet 比 EfficientNet 快至多 $5\times$——
   后者的激活随乘加线性增长。

## 小结

比较*设计空间*把架构分析从单点估计转向从参数化模板（`AnyNet`）采样的族群误差分
布。在每个空间 500 个短暂训练的 ImageNet 样本上，让所有 stage 共享单个 bottleneck
比例 $b$ 和组宽 $g$ 不费分毫，而强制 stage 宽度（$u_j = u_0 + a j$ 量化为阶梯）与
深度非递减，则把族群平均误差从 49% 削到 43%，由此产生 RegNetX 家族。在
Fashion-MNIST 上，`RegNetX32` 以不足 5% 的参数和三分之一的乘加追平 ResNet-18 约
94% 的精度。纵观全章，一小组结构原语（可重复的块、激活归一化、残差捷径）加上把
架构收益与训练配方收益分开的纪律，构成了现代视觉骨干的基础。

## 习题

1. [code] **匹配预算下的四个 stage。** `RegNetX32` 在 $96 \times 96$ Fashion-MNIST 上使用两个 stage。把它扩展成 :numref:`fig_anynet_full` 的四个 stage，保持宽度和深度跨 stage 非递减、总参数量在 `RegNetX32` 的 10% 以内。与 `RegNetX32` 比较验证精度和每 epoch 耗时，并给出四个 stage 各自工作的空间特征图分辨率。
   :exlabel:`ex_cnn-design-four-stages`

1. **量化的线性宽度。** :citet:`Radosavovic.Kosaraju.Girshick.ea.2020` 通过 :numref:`subsec_regnet` 的线性斜坡 $u_j = u_0 + a\, j$（$j = 0, \ldots, d-1$）参数化一个 $d$ 块网络的块宽度，然后把每个块吸附到比率为 $m$ 的几何网格上：
   $$s_j = \operatorname{round}\left(\frac{\log(u_j / u_0)}{\log m}\right), \qquad \tilde{u}_j = u_0\, m^{s_j},$$
   把 $\tilde{u}_j$ 相同的块归入同一个 stage。
    1. :numref:`fig_regnet_staircase` 展示了 RegNetX-200MF 的结果。对 RegNetX-400MF（$d = 22$、$u_0 = 24$、$a = 24.48$、$m = 2.54$，即论文的 $w_0, w_a, w_m$）重复这一计算：算出 stage 数量、每个 stage 的深度 $d_i$，以及取整到最近 8 的倍数的 stage 宽度。
    1. 当 $m \to 1$ 以及 $m$ 变大时，stage 数量和阶梯近似 $\tilde{u}_j \approx u_j$ 如何变化？
    1. 你在 (a) 中得到的取整 stage 宽度里，哪些不能被共享组宽 $g = 16$ 整除？应当如何调整？
   :exlabel:`ex_cnn-design-quantized-widths`

1. [code] **RegNetY（加入 Squeeze-and-Excitation）。** RegNetY 在每个 `ResNeXtBlock` 的分组 $3 \times 3$ 卷积之后插入 squeeze-and-excitation 门 `SE`（:numref:`subsec_se`，缩减比 $r = 4$）:cite:`Radosavovic.Kosaraju.Girshick.ea.2020`。
    1. 用 `RegNetX32` 的 stage 配置构建 `RegNetY32`。用 $2c^2/r$ 公式预测新增的参数量，并用 `d2l.num_params` 验证。
    1. 在 $96 \times 96$ Fashion-MNIST 上训练 `RegNetY32`，并把它的验证精度和每 epoch 耗时与 `RegNetX32` 比较。为什么 `SE` 几乎不增加乘加数，却增加了可测的挂钟时间？
   :exlabel:`ex_cnn-design-regnety`

1. [code] **打破 RegNet 规则。** ● 在参数量大致匹配的条件下实现 `RegNetX32` 的三个变体，每个各违反一条 AnyNetX$_E$ 规则（:numref:`subsec_regnet`）：(i) stage 深度递减（$d_1 > d_2$）；(ii) 各 stage 组宽不等；(iii) 各 stage 不同的 bottleneck压缩 $b_i > 1$。在 Fashion-MNIST 上把每个变体训练三次，与 `RegNetX32` 比较，并把你的发现与 :numref:`fig_regnet-fig` 中的族群 CDF 对照。为什么对每次违规只测一个手工挑选的网络，比比较两条经验 CDF 的证据要弱？
   :exlabel:`ex_cnn-design-vionet`

1. [extended] **一个 ConvNeXt 设计空间。** ● 用 `ConvNeXtBlock`（:numref:`sec_convnext`，把扩展比 $t \in \{2, 4\}$ 作为参数加入）配合 `ConvNeXt` 的 stem 和下采样层，构建一个两 stage 的 AnyNet 设计空间，采样 stage 深度 $d_i \in \{1, 2, 4\}$ 和宽度 $c_i \in \{32, 64, 128\}$。
    1. AnyNet 的四个逐 stage 自由度（$d_i, c_i, g_i, b_i$）中，哪些在 `ConvNeXtBlock` 中有直接对应物？哪些被深度可分性固定住了？
    1. 从无约束空间中采样 16 个网络，从共享扩展比 $t_1 = t_2$ 的空间采样 16 个，再从强制 $c_1 \le c_2$ 与 $d_1 \le d_2$ 的空间采样 16 个。各自在 $96 \times 96$ Fashion-MNIST 上训练 2 个 epoch，绘制三条经验误差 CDF :eqref:`eq_edf`，并检验哪些 RegNet 原则能迁移到 ConvNeXt 块上。
   :exlabel:`ex_cnn-design-convnext-space`

:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/7462)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/7463)
:end_tab:

:begin_tab:`tensorflow`
[Discussions](https://d2l.discourse.group/t/8738)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/18009)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §7.8]{.kicker}

Convolutional Network Design Spaces (RegNet)<br>**AnyNet 模板 · 族群误差 CDF · 渐进式空间收紧 · 量化线性宽度 · RegNetX32**
:::
:::

::: {.slide title="从手工模型到族群设计空间"}
[动机与单模型搜索的局限]{.kicker}

::: {.cols .vc}
::: {.col}
- **单点搜索的局限：** 手工调参和 NAS 在 $1.8 \times 10^{18}$ 的干草堆中为一个预算搜索单个模型，得到的是 $(3,4,6,3)$ 或 $(3,3,9,3)$ 这样不透明的 stage 深度。
- **设计空间蒸馏（RegNet，Radosavovic 等，2020）：** 从每个参数化空间采样 $n=500$ 个模型，比较经验误差 CDF $\hat{F}(e)$，发现能在所有 FLOP 量级上泛化的简单结构规则。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-point-search-vs-design-space
:::
:::
:::

::: {.slide title="AnyNet 设计空间：16 个自由度"}
[无约束模板]{.kicker}

*AnyNet* 模板固定 stem–body–head 的宏观布局，而让四个 stage（$i = 1, 2, 3, 4$）各自留出四个自由超参数：

::: {.cols .vc}
::: {.col}
- **固定的 stem 与 head：** 步幅 2 的 $3\times 3$ stem（$c_0 = 32$ 通道、BN、ReLU）和全局平均池化 + 线性 head。
- **每 stage 四个自由数字（$d_i, c_i, b_i, g_i$）：** stage $i$ 堆叠 $d_i$ 个 ResNeXt 块（§{sec_resnet}），输出通道为 $c_i$，bottleneck压缩比 $b_i \in \{1, 2, 4\}$（因此 bottleneck宽度为 $c_i / b_i$），*组宽* $g_i \in \{1, 2, \ldots, 32\}$（因此组数为 $(c_i / b_i)/g_i$）。
- **$1.8 \times 10^{18}$ 个候选模型：** 采样 $d_i \le 16$、$c_i \le 1024$（8 的倍数）得到 $(16 \cdot 128 \cdot 3 \cdot 6)^4 \approx 1.8 \times 10^{18}$ 个不同的架构。
:::

::: {.col .fig}
![](../img/arch-anynet.svg){.nostretch width=58%}
:::
:::
:::

::: {.slide title="实现参数化的 AnyNet 骨干"}
[模块化代码模板]{.kicker}

在 `AnyNet` 中，每个 stage 由一个 4 元组 `(depth, num_channels, groups, bot_mul)` 指定，其中 `bot_mul` $= 1/b_i$，且每个 stage 的开头块以 `strides=2` 下采样：

@cnn-design-the-anynet-design-space-2
:::

::: {.slide title="用经验误差 CDF 比较设计空间"}
[统计方法论]{.kicker}

::: {.cols .vc}
::: {.col}
$$\hat{F}(e) = \frac{1}{n} \sum_{j=1}^n \mathbf{1}(e_j \le e)$$

- **随机占优：** 若 $\hat{F}_1(e)$ 位于 $\hat{F}_2(e)$ 的上方和左侧，则来自空间 1 的随机网络胜过任何误差阈值 $e$ 的概率更高。
- **族群视角：** 评估全部有效架构的分布，而非带噪声的单点最优。
:::

::: {.col .fig}
@fig:ch07-mcnn-empirical-cdf-dominance
:::
:::
:::

::: {.slide title="设计空间收紧：AnyNetXA 到 AnyNetXE"}
[ImageNet 族群证据]{.kicker}

在每个空间以 $\approx 400\text{M}$ 乘加（10 个 ImageNet epoch）采样 $n = 500$ 个模型，提炼出四条结构规则：

::: {.cols .vc}
::: {.col}
- **$\text{AnyNetX}_A \to \text{AnyNetX}_B$（共享 $b_i = b$）：** 让所有 stage 共用一个 bottleneck比例，CDF 不变（平均误差 $49.0\% \to 49.2\%$），减少 3 个旋钮。
- **$\text{AnyNetX}_B \to \text{AnyNetX}_C$（共享 $g_i = g$）：** 让所有 stage 共用一个组宽，CDF 同样不变（$49.4\%$），再减少 3 个旋钮。
- **$\text{AnyNetX}_C \to \text{AnyNetX}_D$（宽度增长 $c_{i+1} \ge c_i$）：** 平均误差**砍掉 6 个百分点至 $43.2\%$**（宽度收缩 $c_{i+1} < c_i$ 恶化到 $63.2\%$）。
- **$\text{AnyNetX}_D \to \text{AnyNetX}_E$（深度增长 $d_{i+1} \ge d_i$）：** 平均误差修至 **$42.7\%$**（受约束的 stage 旋钮从 $16 \to 10$）。
:::

::: {.col .fig .narrow}
![](../img/regnet-fig.png){.nostretch width=100%}
:::
:::
:::

::: {.slide title="核算一个 AnyNet 实例的乘加数"}
[FLOP 预算记账]{.kicker}

::: {.cols .vc}
::: {.col}
@cnn-design-comparing-design-spaces-1

- **线性的分组 $3 \times 3$ 代价：** 取 $b=1$ 和组宽 $g$，组数为 $c/g$，因此分组 $3 \times 3$ 的乘加为每块 $9 r^2 g c$。
:::

::: {.col .fig}
@fig:ch07-mcnn-anynet-stage-mac-breakdown
:::
:::
:::

::: {.slide title="采样算力匹配的候选架构"}
[112M 乘加下的拒绝采样]{.kicker}

`sample_arch` 抽取随机深度 $d_i \in \{1,\ldots,8\}$ 和互不相同的宽度 $c_i \in \{16, 32, \ldots, 256\}$，对宽度排序以强制 $c_1 < c_2$（`increasing=True`）或 $c_1 > c_2$（`increasing=False`），并接受乘加落在我们 $112\text{M}$ 预算 $\pm 20\%$ 内的模型：

@cnn-design-comparing-design-spaces-2
:::

::: {.slide title="在 Fashion-MNIST 上检验宽度增长对比收缩"}
[小尺度族群实验]{.kicker}

我们采样 $n = 12$ 个宽度增长（$c_1 < c_2$）和 $12$ 个宽度收缩（$c_1 > c_2$）的两 stage 网络，乘加为 $112\text{M} \pm 20\%$，各自在 $96\times 96$ Fashion-MNIST 上训练 1 个 epoch：

::: {.cols .vc}
::: {.col}
- **对任务复杂度的敏感性：** $c_{i+1} \ge c_i$ 在 ImageNet 上把族群平均误差拉开了 **20 个百分点**（$43\%$ 对 $63\%$），而在 10 类 Fashion-MNIST 上两条 CDF 只相差 **不足 1 个百分点**（平均误差 $\approx 12\%$，最优 $\approx 11\%$）。
- **科学启示：** 在一个几乎任何合理的卷积网络都能一个 epoch 内达到约 $88\%$ 的简单灰度数据集上，早期的高分辨率 stage 并不会饿死顶层 stage 的语义容量。设计规律从来不是与数据集无关的定律。
:::

::: {.col .fig}
@!cnn-design-comparing-design-spaces-5
:::
:::
:::

::: {.slide title="RegNetX 家族：量化的线性宽度阶梯"}
[从 AnyNetXE 到 RegNetX]{.kicker}

::: {.cols .vc}
::: {.col}
$$u_j = u_0 + a \cdot j \implies \tilde{u}_j = u_0\,m^{s_j}$$

- **量化的线性阶梯：** 块宽度沿线性斜坡 $(u_0, a)$，吸附到几何 stage $s_j = \operatorname{round}(\log(u_j/u_0)/\log m)$。
- **无瓶颈（$b = 1$）：** 把 16 个 stage 超参数坍缩为 $(d, u_0, a, m, g)$。
:::

::: {.col .fig}
@fig:ch07-mcnn-regnet-linear-staircase
:::
:::
:::

::: {.slide title="为 Fashion-MNIST 构建 RegNetX32"}
[RegNetX32 实现]{.kicker}

遵循 RegNetX 规则（$b = 1$、共享组宽 $g = 16$、深度增长 $d_1 < d_2$、宽度增长 $c_1 < c_2$），我们构建一个 32 层、两 stage 的 `RegNetX32`（$1\text{ 个 stem} + (4 + 6) \times 3\text{ 个块卷积} + 1\text{ 个 head} = 32\text{ 层}$）：

::: {.cols}
::: {.col}
@cnn-design-regnet-1
:::

::: {.col .fig}
@!cnn-design-regnet-2
:::
:::
:::

::: {.slide title="对照基准：RegNetX32 对比 ResNet-18"}
[实验证据]{.kicker}

我们在 $96\times 96$ Fashion-MNIST 上用完全相同的 `AnyNet` 优化器（动量 $0.9$ 的 SGD、耦合权重衰减 $10^{-3}$、1-epoch 线性预热到 $\eta_0 = 0.1$ + 余弦衰减）把 `RegNetX32` 和 `ResNet18` 各训练 10 个 epoch：

::: {.cols .vc}
::: {.col}
| 模型（$96^2$，10 ep） | 参数 | 乘加 | 验证精度 |
|:--|--:|--:|--:|
| **ResNet-18**（4 stage） | $11.18\text{M}$ | $319\text{M}$ | $\approx 94.0\%$ |
| **RegNetX32**（2 stage） | **$0.52\text{M}$** | **$112\text{M}$** | **$\approx 94.0\%$** |
| **RegNetX-400MF..1.6GF** | $4.8\text{--}8.3\text{M}$ | $70\text{--}290\text{M}$ | $93\text{--}94\%$ |

- **权重少 $21\times$，乘加少 $3\times$：** `RegNetX32` 用 $<5\%$ 的参数追平 ResNet-18 约 $94\%$ 的精度。
:::

::: {.col .fig}
@!cnn-design-training
:::
:::
:::

::: {.slide title="子类化 AnyNet 以公平比较 ResNet-18"}
[协议匹配的基线]{.kicker}

由于 ResNet-18 共享 stem–body–head 模板，我们子类化 `AnyNet`，用 `d2l.Residual` 覆写 `stem` 和 `stage`，使两个模型继承完全相同的动量 SGD + 权重衰减优化器：

@!cnn-design-training-2

@!cnn-design-regnetx32-on-fashion-mnist-3
:::

::: {.slide title="三点细微之处：优化器耦合、天花板与延迟"}
[系统与实验陷阱]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 架构--优化器耦合：** 没有动量 + 权重衰减时，`RegNetX32` 降到约 $91\%$，而 ResNet-18 为约 $93\%$。
- **2. 数据集天花板：** 更大的 4-stage RegNet 停在同样的约 $94\%$ Fashion-MNIST 天花板。
- **3. GPU 延迟：** `RegNetX32`（32 层、分组）在乘加只有三分之一的情况下，每 epoch 耗时约为 ResNet-18（18 层、稠密）的 $1.5\times$：运行时间跟随激活而非 FLOPs。在 FLOPs 相当时，RegNet 比 EfficientNet **快至多 $5\times$**。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-regnet-vs-resnet-tradeoffs
:::
:::
:::

::: {.slide title="概念检验：量化阶梯、组数与 EDF"}
[概念检验]{.kicker}

检验你对设计空间与 RegNet 参数化的理解：

1. **组数对比组宽：** 在 `RegNetX32` 中，stage 1 宽 $c_1 = 64$，stage 2 宽 $c_2 = 160$，两者 bottleneck比 $b = 1$、共享*组宽* $g = 16$。$3\times 3$ 卷积在 stage 1 和 stage 2 中各用多少组（`groups = (c_i / b) // g`）？
2. **量化的线性阶梯：** 设某 RegNet 的初始宽度 $u_0 = 24$、斜率 $a = 36$、几何步长比 $m = 2.5$。对块 $j = 2$，未量化的线性宽度 $u_2$ 是多少？它吸附到的 stage 序号 $s_2 = \operatorname{round}(\log(u_2/u_0)/\log m)$ 是多少？$\tilde{u}_2 = u_0 m^{s_2}$ 是多少？
3. **解读经验 CDF：** 设空间 $\mathcal{A}$ 有一个误差 $18\%$ 的离群模型，平均误差 $52\%$；空间 $\mathcal{B}$ 最小误差 $19\%$、平均误差 $42\%$，且对所有 $e > 20\%$ 有 $\hat{F}_\mathcal{B}(e) > \hat{F}_\mathcal{A}(e)$。为什么设计空间方法更偏好 $\mathcal{B}$？

:::

::: {.slide title="概念检验：量化阶梯、组数与 EDF（答案）"}
[概念检验]{.kicker}

::: {.d2l-note}
**答案：**

1. **Stage 1：** $64 / 16 = \mathbf{4\text{ 组}}$。**Stage 2：** $160 / 16 = \mathbf{10\text{ 组}}$。保持组宽 $g = 16$ 恒定，迫使并行组数（基数）随 stage 宽度成比例增长。
2. $u_2 = 24 + 36(2) = 96$。由于 $\log(96/24) / \log(2.5) = \log(4) / \log(2.5) \approx 1.386 / 0.916 \approx 1.513$，取整得 stage 序号 $s_2 = \mathbf{2}$，量化宽度 $\tilde{u}_2 = 24 \times 2.5^2 = \mathbf{150}$（取 8 的倍数后为 $152$）。
3. 单个幸运的点样本有噪声，且无法跨算力预算迁移；均匀的随机占优（$\hat{F}_\mathcal{B} > \hat{F}_\mathcal{A}$）证明结构约束系统性地丰富了全部有效网络的分布。
:::
:::

::: {.slide title="小结：网络设计空间的要点"}
[小结]{.kicker}

| 设计空间/概念 | 约束/数学规则 | 族群效应与启示 |
|:--|:--|:--|
| **AnyNet（$\text{AnyNetX}_A$）** | 4 stage $\times$ 4 个自由数字 $(d_i, c_i, b_i, g_i) \implies 16$ 个旋钮 | 张成约 $1.8 \times 10^{18}$ 个 ResNeXt 风格网络；ImageNet 10-epoch 平均误差 $49.0\%$ |
| **经验误差 CDF** | $\hat{F}(e) = \frac{1}{n}\sum_{j=1}^n \mathbf{1}(e_j \le e)$，$n=500$ 个 FLOP 匹配的模型 | 评估整个架构分布，而非带噪声的单模型点最优 |
| **共享 $b$ 与 $g$（$\text{AnyNetX}_C$）** | 全部 4 个 stage 上 $b_i = b$、$g_i = g$（$16 \to 10$ 个旋钮） | **零精度损失**（平均误差 $49.4\%$）；超参数搜索复杂度减半 |
| **单调 stage（$\text{AnyNetX}_E$）** | 宽度 $c_{i+1} \ge c_i$ 与深度 $d_{i+1} \ge d_i$ 非递减 | ImageNet 平均误差**削减约 6 个百分点**（$49\% \to 43\%$）；在简单的 Fashion-MNIST 上不足 1 个百分点 |
| **RegNetX 家族** | $b = 1$（无瓶颈）+ 量化的线性斜坡 $u_j = u_0 + a j$ | 把 16 个 stage 数字坍缩为 $(d, u_0, a, m, g)$；`RegNetX32` 以 $21\times$ 更少的权重追平 ResNet-18（约 $94\%$） |
:::

