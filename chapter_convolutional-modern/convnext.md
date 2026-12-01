```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# ConvNeXt：逐步现代化一个 ResNet
:label:`sec_convnext`

本章到目前为止的每个架构都是卷积的，而且在 2020 年之前，卷积网络一直占据所有主要
图像分类榜单的榜首。随后，围绕*注意力*构建、不含任何重叠空间卷积的架构取得了领
先。第一个视觉 transformer 在 2020 年底做到了这一点，但借助了远大于 ImageNet 的
预训练集。2021 年，*Swin Transformer* :cite:`liu2021swin` 无需任何这类帮助：仅在
ImageNet 上训练，就达到 81.3% 的 top-1 精度，而规模相近的 ResNet-50 为 76.1%。是
注意力本身造成了这五个百分点的跃升吗？若是，卷积网络是否已经过时？

这里只需简述视觉 transformer（我们在 :numref:`chap_transformers` 中完整展开）。
*视觉 transformer* :cite:`Dosovitskiy.Beyer.Kolesnikov.ea.2021` 把图像划分为网
格状的 patch，把每个 patch 嵌入为特征向量，然后通过一堆相同的块处理该序列。每个
块有两个子层：一个*注意力*层让每个 patch 计算其他 patch 的数据相关加权平均，随后
是一个逐点 MLP，独立作用于每个 patch 向量。Swin 通过在局部 $7 \times 7$ 窗口内计
算注意力、在 stage 之间下采样，恢复了卷积网络的层级结构。

读过 :numref:`sec_training_recipes` 之后，我们应当立即对把五点差距归功于注意力
本身一事保持怀疑。Swin 与 2015 年的 ResNet 在注意力之外至少有十几个不同之处：它
用 300 个 epoch 的现代配方训练，用 patch stem 切分图像，在各 stage 间以不同方式
分配深度，并采用了不同的激活和归一化。为了剥离这些因素，:citet:`liu2022convnet`
进行了一个里程碑式的对照实验：从一个标准 ResNet-50 出发，他们一次引入一个受 Swin
启发的现代化改动，并在每次改动后测量 ImageNet top-1 精度，始终没有加入注意力。得
到的纯卷积网络 *ConvNeXt* 达到 82.0%——用我们在本章已经构建好的原语
（现代训练配方 :numref:`sec_training_recipes`、逐通道卷积与倒置瓶颈
:numref:`sec_efficient_cnns`、层归一化 :numref:`sec_batch_norm`）险胜 Swin-T。
由于他们消融表中的每一行都需要一次完整的 ImageNet 运行，我们逐步走完他们发表的
路线图，从零实现 ConvNeXt，然后从参数匹配的 ResNet-18 出发，在 Fashion-MNIST 上
进行我们自己的紧凑三步现代化路线。

```{.python .input #convnext-imports}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #convnext-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #convnext-imports}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #convnext-imports}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #convnext-convnext-a-convnet-for-the-2020s-1}
%%tab mxnet
import mxnet as mx
```

## The Modernization Roadmap

## 现代化路线图

:numref:`tab_convnext_roadmap` 走完了 :citet:`liu2022convnet` 检验过的确切改动顺序。
每一行都累积其上方的所有修改，同时把计算量锚定在 Swin-T 每张图约 45 亿次乘加的预算
附近（论文中记作 4.5 GFLOPs）。

:ConvNeXt 现代化路线图 :cite:`liu2022convnet`。随设计改动累积的 ResNet-50 ImageNet top-1 精度；每行包含其上方所有行，代价大致恒定。同量级的 transformer Swin-T 达到 81.3%。
:label:`tab_convnext_roadmap`

| 改动 | 含义 | Top-1 |
|:--|:--|:--|
| （起点） | ResNet-50 及其 2015 配方 | 76.1% |
| 现代训练配方 | 300 个 epoch、AdamW、Mixup、标签平滑、随机深度（:numref:`sec_training_recipes`） | 78.8% |
| stage 比例 | 各 stage 块数 $(3, 4, 6, 3) \to (3, 3, 9, 3)$ | 79.4% |
| patch 化 stem | $7 \times 7$ 步幅 2 卷积加池化 $\to$ 一个 $4 \times 4$ 步幅 4 卷积 | 79.5% |
| 逐通道卷积 | $3 \times 3$ 卷积改为逐通道；宽度从 64 增至 96 通道 | 80.5% |
| 倒置瓶颈 | 块内部扩展 $4\times$ 而非压缩 | 80.6% |
| 大核 | 逐通道卷积挪到最前并扩大到 $7 \times 7$ | 80.6% |
| ReLU $\to$ GELU | 平滑激活，如 transformer 中那样 | 80.6% |
| 更少的激活 | 每块一个激活而非三个 | 81.3% |
| 更少的归一化 | 每块一个归一化而非三个 | 81.4% |
| BN $\to$ LN | 在每个位置上跨通道做层归一化 | 81.5% |
| 独立下采样 | stage 之间一个 LN 加 $2 \times 2$ 步幅 2 卷积 | 82.0% |

首先映入眼帘的是，第一行就带来了最大的单项跃升——而网络的一层都没动。呼应
:numref:`sec_training_recipes`，仅升级训练配方就让一个未动的 ResNet-50 提升 2.7
个百分点。在分隔 2015 年 ResNet-50 与 ConvNeXt 的 5.9 个百分点总增益中，2.7 点来
自训练、3.2 点来自架构（按此顺序），证实了让现代 transformer 与 2015 配方的
ResNet 对决混淆了配方与架构。

### 宏观设计

接下来两行重塑网络的宏观结构。Swin-T 以 $1{:}1{:}3{:}1$ 的比例把块分配到四个
stage，把深度集中在特征图紧凑、计算便宜的第 3 个 stage；把 ResNet-50 的
$(3, 4, 6, 3)$ 布局改为 $(3, 3, 9, 3)$ 带来 0.6 个百分点。接下来是 stem。ResNet
以一个重叠的 $7 \times 7$ 步幅 2 卷积开场，再接最大池化实现四倍下采样；而视觉
transformer 把图像切成不相交的 patch，把每个 patch 通过一个共享线性层投影——这
在代数上等价于一个不重叠的 $4 \times 4$ 步幅 4 卷积（:numref:`sec_padding`）。换
上这个 *patch 化* stem 在保持精度（79.5%）的同时，为每个 $4 \times 4$ patch 产生
一个 token 向量，恰如 transformer。

### 逐通道卷积与倒置瓶颈

transformer 块干净地把计算分解为两个阶段：注意力在*空间位置之间*混合信息，MLP
在每个位置*跨通道*混合信息。正如 :numref:`sec_depthwise_separable` 中所见，卷积
网络可以完成完全相同的分解：*逐通道*卷积在每个通道内跨空间混合，$1 \times 1$ 卷
积在每个像素跨通道混合。把 ResNet bottleneck中的稠密 $3 \times 3$ 层换成逐通道卷
积，把计算削减到足以把 stage 1 从 64 加宽到 96 通道（对齐 Swin-T），精度跃升到
80.5%。

一旦空间卷积是逐通道而非稠密的，其代价随宽度线性而非二次增长，压缩通道再滤波的
理由随之消失。因此 ConvNeXt 采用了 MobileNetV2 的*倒置瓶颈*
（:numref:`sec_efficient_cnns`），维持细窄的残差流并在块内扩展 $4\times$（与
transformer MLP 相同的 $1\times \to 4\times \to 1\times$ 几何结构），把精度推进到
80.6%。

空间滤波如今轻量化之后，核的大小也变得容易加大。首先，把逐通道卷积挪到块的最前
面，使其作用于 $c$ 个通道而非 $4c$ 个，会让精度下降 0.7 个百分点（降到 79.9%——
路线图上唯一的回落）；把它的核从 $3 \times 3$ 扩大到 $7 \times 7$ 则立即收复失地。
$7 \times 7$ 滤波器与三个堆叠的 $3 \times 3$ 层感受野相同（:numref:`sec_padding`）。
如果两者覆盖同样的窗口，为什么单个大核会有帮助？堆叠对窗口的覆盖并不均匀：从中心
像素通向输出的路径远多于从边缘像素出发的路径，因此堆叠的*有效*感受野大致是高斯的，
且远小于名义感受野 :cite:`Luo.Li.Urtasun.ea.2016`。单个 $7 \times 7$ 核可以让窗
口中的每个位置获得它学到的任何权重，一步到位。回到 VGG（:numref:`sec_vgg`）的年
代，稠密的 $7 \times 7$ 核昂贵得难以承受（$k^2 c_\textrm{i} c_\textrm{o}$）；而对
于逐通道核（$k^2 c$），从 $3 \times 3$ 长到 $7 \times 7$ 只把块计算的一小部分放
大 $49/9 \approx 5$ 倍。精度恰在 $7 \times 7$ 处饱和，与 Swin 局部注意力的窗口大
小完全一致。

### 微观设计

最后一组改动精修块内的各个层。把 ReLU 换成 transformer 偏爱的平滑激活 *GELU*
:cite:`Hendrycks.Gimpel.2016`，其本身不改变精度（80.6%）。真正起作用的是削减激活
和归一化的*数量*。经典的 ResNet bottleneck在全部三个卷积之后各放一个归一化和一个
激活，而 transformer 块在其 MLP 内只用单个激活，归一化也更少。把三个 GELU 去掉
两个、只保留两个 $1 \times 1$ 层之间的那一个，使精度跳升 0.7 个百分点，是桌面
上最大的微观设计收益。（对于为什么去掉两个非线性会提升精度，目前仍没有清晰的
理论证明；最好把它视为一条干净的实证发现。）把三个归一化裁剪到一个，再增加 0.1
个百分点；把仅剩的那个归一化从批归一化换成在每个位置跨通道的*层归一化*
（:numref:`subsec_layer-normalization-in-bn`），又增加 0.1 个百分点（81.5%）。
:numref:`fig_resnet_vs_convnext_block` 对比了原始 ResNet bottleneck与由此得到的
ConvNeXt 块（包括下文描述的可学习逐通道层缩放 $\boldsymbol{\gamma}$）。

![路线图把 ResNet-50 bottleneck块改造成的 ConvNeXt 块。三个归一化和三个激活各变为一个；压缩-处理-扩展的 bottleneck变为由 $7 \times 7$ 逐通道卷积领衔的倒置瓶颈，一个可学习的逐通道层缩放 $\boldsymbol{\gamma}$ 在相加之前乘在分支上。](../img/arch-resnet-vs-convnext-block.svg)
:label:`fig_resnet_vs_convnext_block`

最后，ResNet 在每个 stage 的开头块内用步幅 2 卷积下采样，而 Swin 在 stage 之间插入专门的 patch 合并层。采用独立的下采样层（stage 之间一个层归一化加 $2 \times 2$ 步幅 2 卷积，并在 stem 之后、线性头之前各加归一化以稳定训练），路线图以 82.0% 收官。:numref:`fig_convnext` 展示了组装好的 ConvNeXt-T 骨干：以经典的 stem--body--head 布局（:numref:`sec_googlenet`）堆叠 $(3, 3, 9, 3)$ 个宽度为 $(96, 192, 384, 768)$ 的块。

![ConvNeXt-T。patch 化的 stem 取代卷积加池化；3、3、9、3 个块的各 stage 由独立的 LN 加 $2 \times 2$ 步幅 2 下采样层连接；body 中没有任何池化。](../img/arch-convnext.svg)
:label:`fig_convnext`

在算力匹配的情况下，ConvNeXt-T 在没有一个注意力层的情况下胜过 Swin-T。结论不是卷积天生优于注意力，而是 2021 年的精度差距来自训练配方和架构设计卫生，而非注意力本身——在调参匹配的条件下，两种范式的扩展性相当。

## 实现

由于现代化路线图删去的层比新增的多，ConvNeXt 块实现起来非常干净。

### ConvNeXt 块

每个块施加一个 $7 \times 7$ 逐通道卷积、逐位置层归一化、一个 $1 \times 1$ 扩展（$c \to 4c$）、GELU 和一个 $1 \times 1$ 投影（$4c \to c$），然后加上残差输入。块还带有论文中的两个训练稳定器。*层缩放* :cite:`touvron2021cait` 把残差分支乘以一个初始化为 $10^{-6}$ 的可学习逐通道向量 $\boldsymbol{\gamma}$（与批归一化缩放不同），确保每个块起初都近似恒等映射，使深度优化平稳起步。它对层归一化块的作用，相当于把残差分支最后一个批归一化缩放初始化为零对 ResNet 的作用（:numref:`subsec_residual-blks`）。*随机深度*在训练期间通过 `d2l.drop_path` 随机丢弃整个残差分支（:numref:`sec_training_recipes`）。

由于层归一化在每个空间位置上沿通道向量操作，在 channels-last 张量 `(batch, height, width, channels)` 中，它就是对最后一个轴的标准 `LayerNorm`，而两个 $1 \times 1$ 卷积就是同一轴上的普通线性层。遵循 :citet:`liu2022convnet`，我们把所有卷积和线性权重初始化为 $\mathcal{N}(0, 0.02^2)$、偏置为零。

:begin_tab:`mxnet`
图像按 channels-first 存储，因此块沿 `axis=1` 归一化，并把它的 $1 \times 1$ 卷积保持为卷积。
:end_tab:

:begin_tab:`pytorch`
图像按 channels-first 存储，因此 `LayerNorm2d` 在归一化时置换成 channels-last 再换回来，块在其两个线性层周围做同样的操作。
:end_tab:

:begin_tab:`tensorflow, jax`
图像按 channels-last 存储，因此块直接使用库的层归一化和稠密层。
:end_tab:

```{.python .input #convnext-block}
%%tab mxnet
def gelu(X):  # MXNet's GPU GELU gradient is NaN at 0, smolix/mxnet#103
    return 0.5 * X * (1 + npx.erf(X / math.sqrt(2)))

def layer_norm():  # Over the channel axis of an NCHW tensor
    return nn.LayerNorm(axis=1, epsilon=1e-6)

class ConvNeXtBlock(nn.HybridBlock):
    """Depthwise 7x7, norm, 1x1 expand, GELU, 1x1 project, scaled residual."""
    def __init__(self, dim, drop_prob=0.0, layer_scale=1e-6,
                 norm=layer_norm):
        super().__init__()
        self.dwconv = nn.Conv2D(dim, kernel_size=7, padding=3, groups=dim)
        self.norm = norm()
        self.pwconv1 = nn.Conv2D(4 * dim, kernel_size=1)
        self.pwconv2 = nn.Conv2D(dim, kernel_size=1)
        self.gamma = gluon.Parameter('gamma', shape=(1, dim, 1, 1),
                                     init=init.Constant(layer_scale))
        self.drop_prob = drop_prob

    def forward(self, X):
        Y = self.pwconv2(gelu(self.pwconv1(self.norm(self.dwconv(X)))))
        return X + d2l.drop_path(self.gamma.data() * Y, self.drop_prob)
```

```{.python .input #convnext-block}
%%tab pytorch
class LayerNorm2d(nn.LayerNorm):
    """LayerNorm over the channel axis of an NCHW tensor."""
    def __init__(self, num_channels, eps=1e-6):
        super().__init__(num_channels, eps=eps)

    def forward(self, X):
        return super().forward(X.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

class ConvNeXtBlock(nn.Module):
    """Depthwise 7x7, norm, 1x1 expand, GELU, 1x1 project, scaled residual."""
    def __init__(self, dim, drop_prob=0.0, layer_scale=1e-6,
                 norm=LayerNorm2d):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3,
                                groups=dim)
        self.norm = norm(dim)
        self.pwconv1 = nn.Linear(dim, 4 * dim)  # 1x1 conv in channels-last
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(layer_scale * torch.ones(dim))
        self.drop_prob = drop_prob

    def forward(self, X):
        Y = self.norm(self.dwconv(X)).permute(0, 2, 3, 1)  # to channels-last
        Y = self.pwconv2(F.gelu(self.pwconv1(Y)))
        Y = (self.gamma * Y).permute(0, 3, 1, 2)  # back to channels-first
        return X + d2l.drop_path(Y, self.drop_prob, self.training)
```

```{.python .input #convnext-block}
%%tab tensorflow
def normal_002():  # Keras needs a fresh initializer object per layer
    return tf.keras.initializers.RandomNormal(stddev=0.02)

def layer_norm():
    return tf.keras.layers.LayerNormalization(epsilon=1e-6)

class ConvNeXtBlock(tf.keras.layers.Layer):
    """Depthwise 7x7, norm, 1x1 expand, GELU, 1x1 project, scaled residual."""
    def __init__(self, dim, drop_prob=0.0, layer_scale=1e-6,
                 norm=layer_norm):
        super().__init__()
        self.dwconv = tf.keras.layers.DepthwiseConv2D(
            kernel_size=7, padding='same',
            depthwise_initializer=normal_002())
        self.norm = norm()
        self.pwconv1 = tf.keras.layers.Dense(
            4 * dim, kernel_initializer=normal_002())
        self.pwconv2 = tf.keras.layers.Dense(
            dim, kernel_initializer=normal_002())
        self.gamma = self.add_weight(
            shape=(dim,),
            initializer=tf.keras.initializers.Constant(layer_scale))
        self.drop_prob = drop_prob

    def call(self, X, training=False):
        Y = self.norm(self.dwconv(X), training=training)
        Y = self.pwconv2(tf.keras.activations.gelu(self.pwconv1(Y)))
        return X + d2l.drop_path(self.gamma * Y, self.drop_prob, training)
```

```{.python .input #convnext-block}
%%tab jax
def layer_norm(dim, rngs):
    return nnx.LayerNorm(dim, epsilon=1e-6, rngs=rngs)

class ConvNeXtBlock(nnx.Module):
    """Depthwise 7x7, norm, 1x1 expand, GELU, 1x1 project, scaled residual."""
    def __init__(self, dim, drop_prob=0.0, layer_scale=1e-6, norm=layer_norm,
                 rngs=None):
        rngs = (nnx.Rngs(params=d2l.get_key(), dropout=d2l.get_key())
                if rngs is None else rngs)
        w_init = nnx.initializers.normal(0.02)
        self.dwconv = nnx.Conv(dim, dim, kernel_size=(7, 7), padding='same',
                               feature_group_count=dim, kernel_init=w_init,
                               rngs=rngs)
        self.norm = norm(dim, rngs)
        self.pwconv1 = nnx.Linear(dim, 4 * dim, kernel_init=w_init,
                                  rngs=rngs)
        self.pwconv2 = nnx.Linear(4 * dim, dim, kernel_init=w_init,
                                  rngs=rngs)
        self.gamma = nnx.Param(layer_scale * jnp.ones(dim))
        self.drop_prob, self.rngs = drop_prob, rngs
        self.deterministic = False

    def set_view(self, *, deterministic):
        self.deterministic = deterministic

    def __call__(self, X):
        Y = self.norm(self.dwconv(X))
        Y = self.pwconv2(nnx.gelu(self.pwconv1(Y), approximate=False))
        return X + d2l.drop_path(self.rngs.dropout(), self.gamma * Y,
                                 self.drop_prob, not self.deterministic)
```

### The Full Network

与 VGG（:numref:`sec_vgg`）一样，完整架构遍历一个 `(depth, channels)` 的 stage 规
格元组，以 patch 化 stem 加层归一化开场，在 stage 之间插入独立的下采样层，body 中
没有任何空间池化。随机深度的丢弃概率从第一个块的 0 线性爬升到最后一个块的
`drop_path_max`。对 Fashion-MNIST，我们采用紧凑的 *ConvNeXt-atto* 配置：宽度
$(40, 80, 160, 320)$、stage 深度 $(2, 2, 6, 2)$，与 ConvNeXt-T 一样让第三个 stage
最深。把 `norm` 暴露为参数、`stem` 暴露为方法，使下面消融实验中替换它们轻而易举。

```{.python .input #convnext-model}
%%tab mxnet
class ConvNeXt(d2l.Classifier):
    def __init__(self, arch=((2, 40), (2, 80), (6, 160), (2, 320)),
                 lr=2e-3, num_classes=10, drop_path_max=0.1,
                 norm=layer_norm):
        super().__init__()
        self.save_hyperparameters()
        depths = [d for d, c in arch]
        rates = mnp.linspace(0, drop_path_max, sum(depths)).tolist()
        self.net = nn.HybridSequential()
        self.net.add(*self.stem(arch[0][1], norm))
        b = 0
        for i, (depth, c) in enumerate(arch):
            if i > 0:  # Separate downsampling layer between stages
                self.net.add(norm(), nn.Conv2D(c, kernel_size=2, strides=2))
            for _ in range(depth):
                self.net.add(ConvNeXtBlock(c, rates[b], norm=norm))
                b += 1
        self.net.add(nn.GlobalAvgPool2D(), norm(), nn.Flatten(),
                     nn.Dense(num_classes))
        self.net.initialize(init.Normal(0.02))

    def stem(self, c, norm):  # Patchify: a 4x4 convolution with stride 4
        return [nn.Conv2D(c, kernel_size=4, strides=4), norm()]
```

```{.python .input #convnext-model}
%%tab pytorch
class ConvNeXt(d2l.Classifier):
    def __init__(self, arch=((2, 40), (2, 80), (6, 160), (2, 320)),
                 lr=2e-3, num_classes=10, drop_path_max=0.1,
                 norm=LayerNorm2d):
        super().__init__()
        self.save_hyperparameters()
        depths = [d for d, c in arch]
        rates = torch.linspace(0, drop_path_max, sum(depths)).tolist()
        layers = self.stem(arch[0][1], norm)
        c_prev, b = arch[0][1], 0
        for i, (depth, c) in enumerate(arch):
            if i > 0:  # Separate downsampling layer between stages
                layers += [norm(c_prev),
                           nn.Conv2d(c_prev, c, kernel_size=2, stride=2)]
            for _ in range(depth):
                layers.append(ConvNeXtBlock(c, rates[b], norm=norm))
                b += 1
            c_prev = c
        layers += [nn.AdaptiveAvgPool2d((1, 1)), norm(c_prev), nn.Flatten(),
                   nn.Linear(c_prev, num_classes)]
        self.net = nn.Sequential(*layers)
        self.net.apply(self.weight_init)

    def stem(self, c, norm):  # Patchify: a 4x4 convolution with stride 4
        return [nn.Conv2d(1, c, kernel_size=4, stride=4), norm(c)]

    def weight_init(self, module):
        if type(module) in (nn.Conv2d, nn.Linear):
            nn.init.normal_(module.weight, std=0.02)
            nn.init.zeros_(module.bias)
```

```{.python .input #convnext-model}
%%tab tensorflow
class ConvNeXt(d2l.Classifier):
    def __init__(self, arch=((2, 40), (2, 80), (6, 160), (2, 320)),
                 lr=2e-3, num_classes=10, drop_path_max=0.1,
                 norm=layer_norm):
        super().__init__()
        self.save_hyperparameters()
        depths = [d for d, c in arch]
        rates = tf.linspace(0.0, drop_path_max, sum(depths)).numpy().tolist()
        self.net = tf.keras.models.Sequential(self.stem(arch[0][1], norm))
        b = 0
        for i, (depth, c) in enumerate(arch):
            if i > 0:  # Separate downsampling layer between stages
                self.net.add(norm())
                self.net.add(tf.keras.layers.Conv2D(
                    c, kernel_size=2, strides=2,
                    kernel_initializer=normal_002()))
            for _ in range(depth):
                self.net.add(ConvNeXtBlock(c, rates[b], norm=norm))
                b += 1
        self.net.add(tf.keras.layers.GlobalAvgPool2D())
        self.net.add(norm())
        self.net.add(tf.keras.layers.Dense(num_classes,
                                           kernel_initializer=normal_002()))

    def stem(self, c, norm):  # Patchify: a 4x4 convolution with stride 4
        return [tf.keras.layers.Conv2D(c, kernel_size=4, strides=4,
                                       kernel_initializer=normal_002()),
                norm()]
```

```{.python .input #convnext-model}
%%tab jax
class ConvNeXt(d2l.Classifier):
    def __init__(self, arch=((2, 40), (2, 80), (6, 160), (2, 320)),
                 lr=2e-3, num_classes=10, drop_path_max=0.1, norm=layer_norm,
                 rngs=None):
        super().__init__()
        self.save_hyperparameters(ignore=['rngs'])
        rngs = (nnx.Rngs(params=d2l.get_key(), dropout=d2l.get_key(),
                         mixup=d2l.get_key()) if rngs is None else rngs)
        self.rngs = rngs
        w_init = nnx.initializers.normal(0.02)
        depths = [d for d, c in arch]
        rates = jnp.linspace(0, drop_path_max, sum(depths)).tolist()
        layers = self.stem(arch[0][1], norm, rngs)
        c_prev, b = arch[0][1], 0
        for i, (depth, c) in enumerate(arch):
            if i > 0:  # Separate downsampling layer between stages
                layers += [norm(c_prev, rngs),
                           nnx.Conv(c_prev, c, kernel_size=(2, 2),
                                    strides=(2, 2), kernel_init=w_init,
                                    rngs=rngs)]
            for _ in range(depth):
                layers.append(ConvNeXtBlock(c, rates[b], norm=norm, rngs=rngs))
                b += 1
            c_prev = c
        layers += [global_avg_pool, norm(c_prev, rngs),
                   nnx.Linear(c_prev, num_classes, kernel_init=w_init,
                              rngs=rngs)]
        self.net = nnx.Sequential(*layers)

    def stem(self, c, norm, rngs):  # Patchify: a 4x4 convolution, stride 4
        return [nnx.Conv(1, c, kernel_size=(4, 4), strides=(4, 4),
                         kernel_init=nnx.initializers.normal(0.02),
                         rngs=rngs),
                norm(c, rngs)]

def global_avg_pool(X):  # Average over height and width (NHWC)
    return X.mean(axis=(1, 2))
```

在 $64 \times 64$ 的 Fashion-MNIST 输入上，patch 化 stem 产生 $16 \times 16$ 的网
格，三个下采样层把分辨率逐步降到 $8 \times 8$、$4 \times 4$ 和 $2 \times 2$，然后
进入全局平均池化。让我们检查输出形状并统计可训练参数。

```{.python .input #convnext-params}
%%tab mxnet
model = ConvNeXt()
assert model(mnp.random.normal(size=(1, 1, 64, 64))).shape == (1, 10)
d2l.num_params(model)
```

```{.python .input #convnext-params}
%%tab pytorch
model = ConvNeXt()
assert model(torch.randn(1, 1, 64, 64)).shape == (1, 10)
d2l.num_params(model)
```

```{.python .input #convnext-params}
%%tab tensorflow
model = ConvNeXt()
assert model(tf.random.normal((1, 64, 64, 1))).shape == (1, 10)
d2l.num_params(model)
```

```{.python .input #convnext-params}
%%tab jax
model = ConvNeXt()
assert model(jnp.zeros((1, 64, 64, 1))).shape == (1, 10)
d2l.num_params(model)
```

我们的 ConvNeXt-atto 模型恰好包含 3,376,450 个参数——约为 ResNet-18 的 1120 万
（:numref:`sec_resnet`）的三分之一。由于任何宽度或核大小的配置错误都会立刻改变这
个精确数字，核对参数量对任何重新实现来说都是可靠的健全性检查。

## Fashion-MNIST 上的小型路线图

:numref:`tab_convnext_roadmap` 中的每个选择都在 130 万张 $224 \times 224$ 的
ImageNet 照片上得到过验证。同样的架构决定是否适用于 $64 \times 64$ 的小型灰度服
饰图像？为了弄清这一点，我们运行一个自己的紧凑累积路线图：从一个参数匹配的对照
组出发——一个从基础宽度 64 收窄到 35 通道（335 万参数）的 ResNet-18——分三个累
积步骤施加 ConvNeXt 的修改。每个模型都在完整 Fashion-MNIST 上按
:numref:`sec_training_recipes` 的紧凑现代配方（带解耦权重衰减的 AdamW、10% 线性
预热加余弦衰减、标签平滑和 Mixup；:numref:`chap_optimization` 详细介绍 AdamW）训
练 20 个 epoch。为了干净地隔离架构，我们把 ConvNeXt 的随机深度率设为 0，使两个
家族共享完全相同的正则化。

把训练过程打包成一个 `ModernRecipe` mixin，使路线图中的每个模型都继承完全相同的
优化器、调度和混合训练步，同时保持验证损失为普通交叉熵。

```{.python .input #convnext-recipe}
%%tab mxnet
class ModernRecipe:
    """AdamW, linear warmup then cosine decay, label smoothing, Mixup."""
    def configure_optimizers(self):
        warmup = self.num_steps // 10
        schedule = lambda t: self.lr * d2l.cosine_warmup(  # MXNet counts
            t - 1, self.num_steps, warmup)  # updates from 1
        return gluon.Trainer(self.collect_params(), 'adamw', {
            'learning_rate': None, 'lr_scheduler': schedule, 'wd': 0.05,
            'epsilon': 1e-8})

    def training_step(self, batch):
        X, y_a, y_b, lam = d2l.mixup(*batch, alpha=0.2)
        Y_hat = self(X)
        n, label_smoothing = Y_hat.shape[1], 0.1
        smooth = lambda y: ((1 - label_smoothing) * npx.one_hot(y, n)
                            + label_smoothing / n)
        loss = gluon.loss.SoftmaxCrossEntropyLoss(sparse_label=False)
        return (lam * loss(Y_hat, smooth(y_a))
                + (1 - lam) * loss(Y_hat, smooth(y_b))).mean()

class ModernConvNeXt(ModernRecipe, ConvNeXt):
    def __init__(self, num_steps, lr=2e-3, norm=layer_norm):
        super().__init__(lr=lr, drop_path_max=0.0, norm=norm)
        self.num_steps = num_steps
        # Compile into one graph here, not in ConvNeXt: a hybridized net with
        # its own Parameter breaks after a CPU run (smolix/mxnet#104)
        self.net.hybridize()
```

```{.python .input #convnext-recipe}
%%tab pytorch
class ModernRecipe:
    """AdamW, linear warmup then cosine decay, label smoothing, Mixup."""
    def configure_optimizers(self):
        optim = torch.optim.AdamW(self.parameters(), lr=self.lr,
                                  weight_decay=0.05)
        warmup = self.num_steps // 10
        schedule = torch.optim.lr_scheduler.LambdaLR(
            optim, lambda t: d2l.cosine_warmup(t, self.num_steps, warmup))
        return optim, schedule  # The Trainer steps it after every minibatch

    def training_step(self, batch):
        X, y_a, y_b, lam = d2l.mixup(*batch, alpha=0.2)
        Y_hat = self(X)
        loss = lambda y: F.cross_entropy(Y_hat, y, label_smoothing=0.1)
        return lam * loss(y_a) + (1 - lam) * loss(y_b)

class ModernConvNeXt(ModernRecipe, ConvNeXt):
    def __init__(self, num_steps, lr=2e-3, norm=LayerNorm2d):
        super().__init__(lr=lr, drop_path_max=0.0, norm=norm)
        self.num_steps = num_steps
```

```{.python .input #convnext-recipe}
%%tab tensorflow
class ModernRecipe:
    """AdamW, linear warmup then cosine decay, label smoothing, Mixup."""
    def configure_optimizers(self):
        warmup = self.num_steps // 10
        schedule = lambda: self.lr * d2l.cosine_warmup(
            optim.iterations, self.num_steps, warmup)
        optim = tf.keras.optimizers.AdamW(schedule, weight_decay=0.05,
                                          epsilon=1e-8)
        return optim

    def training_step(self, batch):
        X, y_a, y_b, lam = d2l.mixup(*batch, alpha=0.2)
        Y_hat = self(X, training=True)
        loss = tf.keras.losses.CategoricalCrossentropy(
            from_logits=True, label_smoothing=0.1)
        one_hot = lambda y: tf.one_hot(y, Y_hat.shape[1])
        return (lam * loss(one_hot(y_a), Y_hat)
                + (1 - lam) * loss(one_hot(y_b), Y_hat))

class ModernConvNeXt(ModernRecipe, ConvNeXt):
    def __init__(self, num_steps, lr=2e-3, norm=layer_norm):
        super().__init__(lr=lr, drop_path_max=0.0, norm=norm)
        self.num_steps = num_steps
```

```{.python .input #convnext-recipe}
%%tab jax
class ModernRecipe:
    """AdamW, linear warmup then cosine decay, label smoothing, Mixup."""
    def configure_optimizers(self):
        warmup = self.num_steps // 10
        schedule = lambda t: self.lr * d2l.cosine_warmup(t, self.num_steps,
                                                         warmup)
        return optax.adamw(schedule, weight_decay=0.05)

    def training_step(self, batch):
        X, y_a, y_b, lam = d2l.mixup(self.rngs.mixup(), *batch, alpha=0.2)
        Y_hat = self(X)
        smooth = lambda y: optax.smooth_labels(
            jax.nn.one_hot(y, Y_hat.shape[1]), 0.1)
        loss = lambda y: optax.softmax_cross_entropy(Y_hat, smooth(y)).mean()
        return lam * loss(y_a) + (1 - lam) * loss(y_b)

class ModernConvNeXt(ModernRecipe, ConvNeXt):
    def __init__(self, num_steps, lr=2e-3, norm=layer_norm):
        super().__init__(lr=lr, drop_path_max=0.0, norm=norm)
        self.num_steps = num_steps
```

我们的基线 `CompactResNet18` 在 ResNet 标准的 $7 \times 7$ 步幅 2 stem 和最大池化
之后，以 35、70、140、280 的宽度堆叠 `d2l.Residual` 块（:numref:`sec_resnet`）。

```{.python .input #convnext-recipe-2}
%%tab mxnet
class CompactResNet18(ModernRecipe, d2l.Classifier):
    """ResNet-18 with base width 35 instead of 64, trained by the recipe."""
    def __init__(self, num_steps, lr=2e-3, num_classes=10, base=35):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.HybridSequential()
        self.net.add(nn.Conv2D(base, kernel_size=7, strides=2, padding=3,
                               use_bias=False),
                     nn.BatchNorm(), nn.Activation('relu'),
                     nn.MaxPool2D(pool_size=3, strides=2, padding=1))
        for i, c in enumerate((base, 2 * base, 4 * base, 8 * base)):
            for j in range(2):
                down = i > 0 and j == 0
                self.net.add(d2l.Residual(c, use_1x1conv=down,
                                          strides=2 if down else 1))
        self.net.add(nn.GlobalAvgPool2D(), nn.Dense(num_classes))
        self.net.initialize(init.MSRAPrelu('in', 0))  # He initialization
        self.net.hybridize()
```

```{.python .input #convnext-recipe-2}
%%tab pytorch
class CompactResNet18(ModernRecipe, d2l.Classifier):
    """ResNet-18 with base width 35 instead of 64, trained by the recipe."""
    def __init__(self, num_steps, lr=2e-3, num_classes=10, base=35):
        super().__init__()
        self.save_hyperparameters()
        layers = [nn.LazyConv2d(base, kernel_size=7, stride=2, padding=3,
                                bias=False),
                  nn.LazyBatchNorm2d(), nn.ReLU(),
                  nn.MaxPool2d(kernel_size=3, stride=2, padding=1)]
        for i, c in enumerate((base, 2 * base, 4 * base, 8 * base)):
            for j in range(2):
                down = i > 0 and j == 0
                layers.append(d2l.Residual(c, use_1x1conv=down,
                                           strides=2 if down else 1))
        layers += [nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(),
                   nn.LazyLinear(num_classes)]
        self.net = nn.Sequential(*layers)

    def weight_init(self, module):
        # The Trainer calls this after the first minibatch fixed the shapes
        if type(module) in (nn.Conv2d, nn.Linear):
            nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
            if module.bias is not None:
                nn.init.zeros_(module.bias)
```

```{.python .input #convnext-recipe-2}
%%tab tensorflow
def he_init():  # He initialization; Keras needs one instance per layer
    return tf.keras.initializers.VarianceScaling(2.0, 'fan_in',
                                                 'untruncated_normal')

class CompactResNet18(ModernRecipe, d2l.Classifier):
    """ResNet-18 with base width 35 instead of 64, trained by the recipe."""
    def __init__(self, num_steps, lr=2e-3, num_classes=10, base=35):
        super().__init__()
        self.save_hyperparameters()
        self.net = tf.keras.models.Sequential([
            tf.keras.layers.ZeroPadding2D(3),  # Pad every side
            tf.keras.layers.Conv2D(base, kernel_size=7, strides=2,
                                   use_bias=False,
                                   kernel_initializer=he_init()),
            tf.keras.layers.BatchNormalization(momentum=0.9, epsilon=1e-5),
            tf.keras.layers.Activation('relu'),
            tf.keras.layers.ZeroPadding2D(1),  # Inputs are >= 0 after ReLU
            tf.keras.layers.MaxPool2D(pool_size=3, strides=2)])
        for i, c in enumerate((base, 2 * base, 4 * base, 8 * base)):
            for j in range(2):
                down = i > 0 and j == 0
                self.net.add(d2l.Residual(c, use_1x1conv=down,
                                          strides=2 if down else 1))
        self.net.add(tf.keras.layers.GlobalAvgPool2D())
        self.net.add(tf.keras.layers.Dense(num_classes,
                                           kernel_initializer=he_init()))
```

```{.python .input #convnext-recipe-2}
%%tab jax
class CompactResNet18(ModernRecipe, d2l.Classifier):
    """ResNet-18 with base width 35 instead of 64, trained by the recipe."""
    def __init__(self, num_steps, lr=2e-3, num_classes=10, base=35,
                 rngs=None):
        super().__init__()
        self.save_hyperparameters(ignore=['rngs'])
        rngs = (nnx.Rngs(params=d2l.get_key(), mixup=d2l.get_key())
                if rngs is None else rngs)
        self.rngs = rngs
        w_init = nnx.initializers.variance_scaling(2.0, 'fan_in', 'normal')
        layers = [nnx.Conv(1, base, (7, 7), strides=(2, 2), padding=3,
                           use_bias=False, kernel_init=w_init, rngs=rngs),
                  nnx.BatchNorm(base, momentum=0.9, use_fast_variance=False,
                                rngs=rngs), nnx.relu, max_pool]
        c_prev = base
        for i, c in enumerate((base, 2 * base, 4 * base, 8 * base)):
            for j in range(2):
                down = i > 0 and j == 0
                layers.append(d2l.Residual(
                    c, use_1x1conv=down, strides=(2, 2) if down else (1, 1),
                    in_channels=c_prev, rngs=rngs))
                c_prev = c
        layers += [global_avg_pool,
                   nnx.Linear(c_prev, num_classes, kernel_init=w_init,
                              rngs=rngs)]
        self.net = nnx.Sequential(*layers)

def max_pool(X):  # 3x3 windows, stride 2, padding 1
    return nnx.max_pool(X, (3, 3), (2, 2), padding=((1, 1), (1, 1)))
```

我们按架构区域把论文的改动打包成干净的三个步骤：(1) 用 ConvNeXt 的 $7 \times 7$
倒置瓶颈、$(2, 2, 6, 2)$ 的 stage 比例、单个 GELU/归一化、层缩放和独立下采样替换
ResNet 的块和 stage，同时保留 ResNet 的 stem 和批归一化（覆盖
:numref:`tab_convnext_roadmap` 的八行）；(2) 把批归一化换成层归一化；(3) 把 ResNet
的 stem 换成 $4 \times 4$ patch 化 stem，抵达完整的 ConvNeXt。（虽然原论文更早换
掉了 stem，但最终架构与顺序无关，只是单步的归因可能略有出入。）在
`ResNetStemConvNeXt` 中覆写 `stem`、切换 `norm`，即可干净地实现全部四个模型。

```{.python .input #convnext-roadmap-1}
%%tab mxnet
class ResNetStemConvNeXt(ModernConvNeXt):
    """ConvNeXt with the stem of ResNet-18 instead of the patchify stem."""
    def stem(self, c, norm):  # 7x7 convolution with stride 2, max-pooling
        return [nn.Conv2D(c, kernel_size=7, strides=2, padding=3), norm(),
                nn.Activation('relu'),
                nn.MaxPool2D(pool_size=3, strides=2, padding=1)]

roadmap = {'compact ResNet-18': CompactResNet18,
           'ConvNeXt blocks and stages, BN': (
               lambda num_steps: ResNetStemConvNeXt(num_steps,
                                                    norm=nn.BatchNorm)),
           '+ BN -> LN': ResNetStemConvNeXt,
           '+ patchify stem = ConvNeXt': ModernConvNeXt}
```

```{.python .input #convnext-roadmap-1}
%%tab pytorch
class ResNetStemConvNeXt(ModernConvNeXt):
    """ConvNeXt with the stem of ResNet-18 instead of the patchify stem."""
    def stem(self, c, norm):  # 7x7 convolution with stride 2, max-pooling
        return [nn.Conv2d(1, c, kernel_size=7, stride=2, padding=3), norm(c),
                nn.ReLU(), nn.MaxPool2d(kernel_size=3, stride=2, padding=1)]

roadmap = {'compact ResNet-18': CompactResNet18,
           'ConvNeXt blocks and stages, BN': (
               lambda num_steps: ResNetStemConvNeXt(num_steps,
                                                    norm=nn.BatchNorm2d)),
           '+ BN -> LN': ResNetStemConvNeXt,
           '+ patchify stem = ConvNeXt': ModernConvNeXt}
```

```{.python .input #convnext-roadmap-1}
%%tab tensorflow
def batch_norm():  # Decay 0.9 and epsilon 1e-5, as in the ResNet
    return tf.keras.layers.BatchNormalization(momentum=0.9, epsilon=1e-5)

class ResNetStemConvNeXt(ModernConvNeXt):
    """ConvNeXt with the stem of ResNet-18 instead of the patchify stem."""
    def stem(self, c, norm):  # 7x7 convolution with stride 2, max-pooling
        return [tf.keras.layers.ZeroPadding2D(3),  # Pad every side
                tf.keras.layers.Conv2D(c, kernel_size=7, strides=2,
                                       kernel_initializer=normal_002()),
                norm(), tf.keras.layers.Activation('relu'),
                tf.keras.layers.ZeroPadding2D(1),  # Inputs >= 0 after ReLU
                tf.keras.layers.MaxPool2D(pool_size=3, strides=2)]

roadmap = {'compact ResNet-18': CompactResNet18,
           'ConvNeXt blocks and stages, BN': (
               lambda num_steps: ResNetStemConvNeXt(num_steps,
                                                    norm=batch_norm)),
           '+ BN -> LN': ResNetStemConvNeXt,
           '+ patchify stem = ConvNeXt': ModernConvNeXt}
```

```{.python .input #convnext-roadmap-1}
%%tab jax
def batch_norm(dim, rngs):  # Decay 0.9 and a two-pass variance, as in ResNet
    return nnx.BatchNorm(dim, momentum=0.9, use_fast_variance=False,
                         rngs=rngs)

class ResNetStemConvNeXt(ModernConvNeXt):
    """ConvNeXt with the stem of ResNet-18 instead of the patchify stem."""
    def stem(self, c, norm, rngs):  # 7x7 convolution, stride 2, max-pooling
        return [nnx.Conv(1, c, kernel_size=(7, 7), strides=(2, 2), padding=3,
                         kernel_init=nnx.initializers.normal(0.02),
                         rngs=rngs),
                norm(c, rngs), nnx.relu, max_pool]

roadmap = {'compact ResNet-18': CompactResNet18,
           'ConvNeXt blocks and stages, BN': (
               lambda num_steps: ResNetStemConvNeXt(num_steps,
                                                    norm=batch_norm)),
           '+ BN -> LN': ResNetStemConvNeXt,
           '+ patchify stem = ConvNeXt': ModernConvNeXt}
```

让我们依次训练全部四个模型，并记录它们的参数量和最终验证精度。

```{.python .input #convnext-train}
%%tab mxnet, pytorch, jax
data = d2l.FashionMNIST(batch_size=128, resize=(64, 64))
num_steps = 20 * len(data.train_dataloader())
results = {}
for name, make_model in roadmap.items():
    model = make_model(num_steps)
    trainer = d2l.Trainer(max_epochs=20, num_gpus=1)
    trainer.board.display = False  # Four runs; we tabulate the results
    trainer.fit(model, data)
    results[name] = (d2l.num_params(model), trainer.history['val_acc'][-1])
```

```{.python .input #convnext-train}
%%tab tensorflow
data = d2l.FashionMNIST(batch_size=128, resize=(64, 64))
num_steps = 20 * len(data.train_dataloader())
results = {}
for name, make_model in roadmap.items():
    trainer = d2l.Trainer(max_epochs=20)
    trainer.board.display = False  # Four runs; we tabulate the results
    with d2l.try_gpu():
        model = make_model(num_steps)
        trainer.fit(model, data)
    results[name] = (d2l.num_params(model), trainer.history['val_acc'][-1])
```

我们现在遍历 `results`，展示 `roadmap` 中每一步的参数量和 20-epoch 验证精度。

```{.python .input #convnext-eval}
for name, (params, accuracy) in results.items():
    print(f'{name:34s} {params:>9,} parameters, '
          f'validation accuracy {accuracy:.3f}')
```

:我们在 Fashion-MNIST 上的路线图与论文的对照。最后一列是现代配方在 $64 \times 64$ 下训练 20 个 epoch 后的验证精度，按重复运行的稳定性取整；论文一列把每一步所覆盖的 :numref:`tab_convnext_roadmap` 各行的 ImageNet top-1 增益相加。
:label:`tab_convnext_local`

| 步骤 | 论文的行 | ImageNet 上的增益 | 参数 | 验证精度 |
|:--|:--|--:|--:|--:|
| 紧凑 ResNet-18 | （现代配方的 ResNet-50） | | 3.35M | ≈ 94% |
| ConvNeXt 块与 stage，BN | stage 比例到更少归一化、独立下采样 | +3.0 | 3.38M | ≈ 94% |
| BN $\to$ LN | BN $\to$ LN | +0.1 | 3.38M | ≈ 94% |
| patch 化 stem（我们的 ConvNeXt） | patch 化 stem | +0.1 | 3.38M | ≈ 92% |

:numref:`tab_convnext_local` 中的结果精确地指出了哪些做法能迁移到 $64 \times 64$ 的
Fashion-MNIST、哪些不能。在保留 ResNet 重叠 stem 的情况下，ConvNeXt 现代化的块、
stage 比例和层归一化与参数匹配的 `CompactResNet18` 打成平手（约 94%，每张图约
43--46M 次乘加）。全部约 2 个百分点的下滑都来自在 $224 \times 224$ ImageNet 上本
属中性的那一步：不重叠的 $4 \times 4$ 步幅 4 patch 化 stem——它用一个线性投影直接
跳到粗糙的 $16 \times 16$ 网格。在 ImageNet 分辨率下调好的架构选择不会盲目迁移到
低分辨率领域，而累积消融能立刻指明该调整哪个组件。

## 局限与开放问题

ConvNeXt 虽然表明纯卷积网络在配方匹配的监督分类中能匹敌层级式视觉 Transformer，
但仍有两条活跃的前沿：

1. **掩码自监督预训练：** 像掩码自编码器那样丢弃随机图像 patch :cite:`he2022masked` 对 patch token 序列来说很自然，而稠密的滑动卷积会越过掩码空洞造成信息渗漏。*ConvNeXt V2* :cite:`woo2023convnextv2` 用稀疏卷积和全局响应归一化弥合了这一差距（习题 :exref:`ex_convnext-global-response-normalization`）。
2. **全局上下文：** 即使 $7 \times 7$ 的逐通道滤波器也是局部的，超大逐通道核 :cite:`ding2022replknet`、可变形卷积以及卷积--注意力混合堆叠在前沿规模下的比较仍是开放问题。

## 小结

从标准 ResNet-50 出发，ConvNeXt 一次施加一个受 Swin 启发的升级：300-epoch 现代配方（+2.7 个百分点）、$1{:}1{:}3{:}1$ 的 stage 比例、$4 \times 4$ 步幅 4 的 patch 化 stem、领衔 $4\times$ 倒置瓶颈的 $7 \times 7$ 逐通道卷积、每块单个 GELU 和 LayerNorm、层缩放，以及独立的 $2 \times 2$ 步幅 2 下采样层。这些改动合在一起，在不用注意力的情况下达到 ImageNet 82.0%。在 $64 \times 64$ 的 Fashion-MNIST 上，ConvNeXt 的 body 与 LayerNorm 追平参数匹配的 ResNet-18（约 94%），而粗糙的 $4 \times 4$ patch 化 stem 损失约 2 个百分点。

## Exercises

1. **逐通道前移与核扩大的算术。** 在 :numref:`tab_convnext_roadmap` 中，紧邻"大核"一行之前，每个块先用 $1 \times 1$ 卷积扩展 $c \to 4c$，再用 $3 \times 3$ 逐通道卷积滤波这 $4c$ 个通道，最后用第二个 $1 \times 1$ 卷积投影 $4c \to c$。"大核"一步先把这个逐通道卷积挪到块的*最前面*（使它作用于 $c$ 个通道而非 $4c$ 个），再把核扩大到 $7 \times 7$。
    1. 分别数一数移动前（$4c$ 上的 $3 \times 3$）、移动后（$c$ 上的 $3 \times 3$）以及扩大到 $7 \times 7$ 后（$c$ 上）逐通道层在每个空间像素上的乘加数。把净变化与*原地*在 $4c$ 通道上扩大到 $7 \times 7$ 的代价相比。
    1. 在 $c = 96$ 和 $c = 384$ 时，$7 \times 7$ 逐通道卷积占完整 `ConvNeXtBlock` 每像素乘加数（$49c + 8c^2$）的多大比例？

1. **ConvNeXt 的参数都住在哪里。**
    1. 对本节的 `ConvNeXt` 模型（$3{,}376{,}450$ 个参数），计算以下各部分参数的精确比例：(i) $7 \times 7$ 逐通道卷积；(ii) $1 \times 1$ 扩展和投影层；(iii) 块内的归一化和层缩放向量；(iv) 下采样层；(v) stem 和 head。
    1. 把一个 `ConvNeXtBlock` 和一个两层 `Residual` 块（:numref:`sec_resnet`，不带 $1 \times 1$ 捷径）的参数量表示为宽度 $c$ 的函数。对大的 $c$，`ConvNeXtBlock` 的参数效率高多少渐近倍数？哪个设计选择解释了这一倍数？

1. [code] **层缩放对比随机深度。** 在 :numref:`tab_convnext_local` 的路线图配方下，分别以层缩放初始化 $\gamma_0 = 10^{-6}$（默认）、$\gamma_0 = 1$ 以及完全去掉层缩放来训练 `ConvNeXt`，并比较它们的训练曲线。$10^{-6}$ 的层缩放与随机深度（:numref:`sec_training_recipes`）都让深网络在训练开始时实际更浅：对比两种机制各自的原理、在训练期间何时起作用，以及是否改变评估时的网络。

1. [code] **全局响应归一化（ConvNeXt V2）。** ConvNeXt V2 :cite:`woo2023convnextv2` 去掉层缩放，在每个块内 GELU 之后插入全局响应归一化（GRN）。对具有 $C$ 个通道的特征图 $\mathbf{X}$，令 $g_c = \|\mathbf{X}_c\|_2$ 为通道 $c$ 的空间 $\ell_2$ 范数，$\bar{g} = \frac{1}{C}\sum_{c=1}^C g_c$。GRN 用一个可学习仿射变换和残差按每个通道的相对响应重新缩放：
   $$\mathrm{GRN}(\mathbf{X})_c = \gamma_c \frac{g_c}{\bar{g} + \epsilon} \mathbf{X}_c + \beta_c + \mathbf{X}_c,$$
   其中 $\epsilon = 10^{-6}$，$\boldsymbol{\gamma}, \boldsymbol{\beta}$ 初始化为零，使 GRN 起初为恒等映射。用几行代码实现 GRN，把它插入 `ConvNeXtBlock` 取代层缩放，并比较 :numref:`tab_convnext_local` 路线图配方下的验证精度。
   :exlabel:`ex_convnext-global-response-normalization`

1. [code] **逐通道核大小扫描。** ● 在 :numref:`tab_convnext_local` 的配方下，用 $3 \times 3$、$7 \times 7$ 和 $11 \times 11$ 的逐通道核（填充 1、3、5）训练 `ConvNeXt`，比较参数量、乘加数、每 epoch 实际耗时和验证精度。为什么从 $7 \times 7$ 到 $11 \times 11$ 时每 epoch 实际耗时的增长远快于总乘加数所暗示的？

1. [code] **架构×配方的 2×2 消融。** ● :numref:`tab_convnext_local` 的第一行和最后一行在现代 AdamW/Mixup/平滑配方下比较了 `CompactResNet18` 和 `ModernConvNeXt`。把两种架构都在 :numref:`sec_training_recipes` 的配方 A（动量 SGD、阶梯衰减、无 Mixup 或标签平滑、重调峰值学习率）下训练，补全这个 $2 \times 2$ 消融方阵。现代训练配方对两种架构的提升是否相同？

[Discussions](https://d2l.discourse.group/t/36762)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §7.7]{.kicker}

ConvNeXt: Modernizing a ResNet Step by Step<br>**controlled ablation vs. Swin-T · $7\times 7$ depthwise + $4\times$ inverted bottleneck · single GELU/LayerNorm · patchify stem pitfall**
:::
:::

::: {.slide title="2021 年，自注意力让卷积网络过时了吗？"}
[动机与 Swin-T 挑战]{.kicker}

::: {.cols .vc}
::: {.col}
- **2021 年的 Swin-T 挑战：** Swin-T（$4.5\textrm{G}$ 乘加）达到 **$81.3\%$** 的 ImageNet top-1，而 2015 年的 ResNet-50 只有 **$76.1\%$**。
- **被混淆的变量：** Swin-T 同时改变了 300-epoch AdamW 配方、stage 比例、stem、瓶颈几何结构和归一化器。
- **ConvNeXt（Liu 等，2022）：** 逐步现代化 ResNet-50，在*零注意力层*下达到 **$82.0\%$**。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-resnet-vs-swin-gap
:::
:::
:::

::: {.slide title="ConvNeXt 十一步现代化路线图"}
[累积的 ImageNet 消融]{.kicker}

::: {.cols .vc}
::: {.col}
- **第 1 步——300-ep 现代配方（+2.7%）：** 使未动的 ResNet-50 从 $76.1\% \to 78.8\%$（占总增益的 46%）。
- **第 2–6 步——宏观与 $7 \times 7$ 倒置瓶颈（+1.8%）：** $(3,3,9,3)$ stage、$4 \times 4_{s4}$ patch 化 stem、领衔 $4\times$ 倒置瓶颈的逐通道 $7 \times 7$（$80.6\%$）。
- **第 7–11 步——微观卫生（+1.4%）：** 1 个 GELU、1 个 LayerNorm、层缩放和独立的 $2 \times 2_{s2}$ 下采样器（**$82.0\%$**）。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-convnext-waterfall
:::
:::
:::

::: {.slide title="宏观设计：配方、1:1:3:1 stage 与 patch 化 stem"}
[第 1–3 步：宏观结构]{.kicker}

::: {.cols .vc}
::: {.col}
- **stage 比例 $(3,4,6,3) \to (3,3,9,3)$（+0.6%）：** 把 50% 的块集中在 Stage 3（$14 \times 14$ 分辨率）。
- **patch 化 stem（$224^2$ 上 +0.1%）：** 用不重叠的 $4 \times 4$ 步幅 4 卷积取代重叠的 $7 \times 7_{s2}$ + MaxPool（与 ViT patch 嵌入相同，但对 $64 \times 64$ 的小图而言过于粗糙）。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-resnet-vs-patchify-stem
:::
:::
:::

::: {.slide title="块几何：逐通道 + 1×1 映射 transformer 的分解"}
[第 4–6 步：分解与 7×7 核]{.kicker}

::: {.cols .vc}
::: {.col}
- **把逐通道卷积挪到最前：** 把 $\textrm{DWConv}_{7\times 7}$ 放在 $c \to 4c$ 扩展*之前*，滤波 $c$ 个通道而非 $4c$ 个（每像素 $49c$ 对 $196c$ 次乘加）。
- **大空间核只占块乘加的 $<6\%$：** 块的总算力为每像素 $49c + 8c^2$；在 $c=96$ 时，$7 \times 7$ 空间滤波器只占块乘加的 **$6.0\%$**（$c=384$ 时为 $1.6\%$）。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-convnext-block-reorder
:::
:::
:::

::: {.slide title="微观设计：为什么更少的激活和归一化能赢"}
[第 7–11 步：块内卫生]{.kicker}

把 ResNet-50 bottleneck与由此得到的 ConvNeXt 块对比，凸显了剥离冗余激活和归一化如何带来 $+1.4$ 个百分点的提升：

::: {.cols .vc}
::: {.col}
- **每块一个 GELU（$+0.7\%$）：** 经典 ResNet 在每个卷积后放一个 ReLU（每块 3 个）。只保留两个 $1\times 1$ 层之间的*单个* GELU（正如 Transformer MLP），带来路线图上最大的微观设计跃升。
- **每块一个 LayerNorm（$+0.2\%$）：** 在 $7\times 7$ 逐通道卷积之后紧跟单个逐像素通道 `LayerNorm`。
- **层缩放 $\boldsymbol{\gamma} \in \mathbb{R}^c$（初始 $10^{-6}$）：** 在相加之前乘在残差分支上，使深层块起初接近恒等映射。
:::

::: {.col .fig}
![](../img/arch-resnet-vs-convnext-block.svg){.nostretch width=84%}
:::
:::
:::

::: {.slide title="独立下采样层与完整的 ConvNeXt-T"}
[完整骨干拓扑]{.kicker}

ResNet 在每个 stage 的第一个残差块*内部*用步幅 2 卷积下采样，而 ConvNeXt 把专门的 $\textrm{LayerNorm} + 2\times 2\text{ 步幅 2 卷积}$ patch 合并层放在 stage *之间*（$+0.5\%$）：

::: {.cols .vc}
::: {.col}
- **body 中零池化：** 下采样完全由不重叠的步幅 4（$4\times 4$ stem）和步幅 2（stage 间 $2\times 2$）卷积完成。
- **稳定化的归一化：** 在每个 $2\times 2$ 步幅 2 下采样卷积之前、stem 之后以及全局平均池化之后各加 `LayerNorm`，防止空间 token 合并时激活尺度骤增。
- **最终 ImageNet 成绩：** **82.0%**（调好 EMA 为 82.1%），以同等 FLOPs 和更高吞吐击败 Swin-T 的 81.3%。
:::

::: {.col .fig}
![](../img/arch-convnext.svg){.nostretch width=60%}
:::
:::
:::

::: {.slide title="实现 ConvNeXt 块"}
[代码实现]{.kicker}

::: {.cols .vc}
::: {.col}
@convnext-block
:::

::: {.col .fig}
@fig:ch07-mcnn-convnext-block-dataflow
:::
:::
:::

::: {.slide title="组装完整的 ConvNeXt 类"}
[骨干实现]{.kicker}

`ConvNeXt` 在 stage 之间下采样，并使 drop-path 跨块线性爬升：

@convnext-model
:::

::: {.slide title="验证 ConvNeXt-Atto 的形状与参数量"}
[健全性检查：3,376,450 个参数]{.kicker}

::: {.cols .vc}
::: {.col}
@convnext-params

- **紧凑的 Atto 金字塔：** 深度 $(2, 2, 6, 2)$、宽度 $(40, 80, 160, 320)$，共 $3.38\textrm{M}$ 参数（ResNet-18 的 $1/3$）。
:::

::: {.col .fig}
@fig:ch07-mcnn-convnext-atto-pyramid
:::
:::
:::

::: {.slide title="用于公平消融的共享 ModernRecipe Mixin"}
[受控训练协议]{.kicker}

`ModernRecipe` 为路线图的每一步固定优化器与正则化：

@convnext-recipe
:::

::: {.slide title="64×64 Fashion-MNIST 上的受控三步消融"}
[本地现代化路线图]{.kicker}

在 `ModernRecipe` 固定的情况下，三个步骤把参数匹配的 `CompactResNet18` 变成 `ConvNeXt`：

@convnext-roadmap-1
:::

::: {.slide title="当 ImageNet 的设计选择伤害小图任务时"}
[消融结果与分辨率陷阱]{.kicker}

::: {.cols .vc}
::: {.col}
@!convnext-eval

- **body + LN 打平在 $\approx 94.0\%$：** 保留重叠 stem 时与 `CompactResNet18` 相当。
- **patch 化陷阱（$\approx -2$ 个百分点）：** 不重叠的 $4 \times 4_{s4}$ stem 在 $64 \times 64$ 的小图上过于粗糙。
:::

::: {.col .fig}
@fig:ch07-mcnn-local-ablation-steps
:::
:::
:::

::: {.slide title="前沿：掩码预训练与全局响应归一化"}
[ConvNeXt V2 与开放问题]{.kicker}

::: {.cols .vc}
::: {.col}
$$\textrm{GRN}(\mathbf{X})_c = \gamma_c \frac{g_c}{\bar{g} + \epsilon}\mathbf{X}_c + \beta_c + \mathbf{X}_c$$

- **稀疏 MAE 预训练：** 子流形稀疏卷积防止掩码零值渗漏。
- **全局响应归一化（GRN）：** 用层均值 $\bar{g}$ 归一化通道 L2 范数 $g_c = \|\mathbf{X}_c\|_2$，防止通道死亡或坍塌。
:::

::: {.col .fig}
@fig:ch07-mcnn-convnextv2-grn
:::
:::
:::

::: {.slide title="概念检验：块 FLOPs、参数与层缩放"}
[概念检验]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 块乘加拆分（$c=96$）：** $7 \times 7$ 逐通道花费 $49c = 4{,}704$ 次乘加/像素（**仅 6.0%**），而两个 $1 \times 1$ 层为 $8c^2 = 73{,}728$。
- **2. 为什么把逐通道挪到最前：** 滤波 $c$ 个通道而非 $4c$ 个，节省 $4\times$（$49c$ 对 $196c$）。
- **3. LayerScale 对 DropPath：** LayerScale（$\gamma_0 = 10^{-6}$）是评估时保留的确定性乘子；DropPath 是评估时关闭（$b \equiv 1$）的随机门。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-layerscale-vs-droppath
:::
:::
:::

::: {.slide title="小结：ConvNeXt 的要点"}
[小结]{.kicker}

| 设计维度 | 经典 ResNet-50（2015） | 现代化的 ConvNeXt-T（2022） | ImageNet 影响与原理 |
|:--|:--|:--|:--|
| **训练配方** | 90 ep、SGD + 阶梯衰减、裁剪/翻转 | 300 ep、AdamW、Mixup/CutMix、平滑、EMA | **$+2.7\%$**（$76.1\% \to 78.8\%$）；占 ViT 差距的近一半 |
| **stage 比例与 stem** | $(3, 4, 6, 3)$ stage；$7\times 7_{s2}$ + 最大池化 | $(3, 3, 9, 3)$ stage；$4\times 4_{s4}$ patch 化卷积 | $224^2$ ImageNet 上 **$+0.7\%$**（但 $4\times 4_{s4}$ 在 $64^2$ 小图上损失约 $2\%$） |
| **空间对比通道混合** | $4\times$ 压缩 bottleneck内的稠密 $3\times 3$ | 前置 $7\times 7$ 逐通道卷积 + $4\times$ 倒置瓶颈 | **$+1.1\%$**；$c=96$ 时 $49c$ 的逐通道代价约为块 $49c + 8c^2$ 乘加的 6% |
| **激活与归一化** | 每块 3 个 ReLU 和 3 个 BatchNorm | 每块 **1 个 GELU** 和 **1 个逐像素 LayerNorm** | **$+0.9\%$**；每块去掉 2 个非线性单独带来 $+0.7\%$ |
| **下采样与缩放** | stage 第 1 块内的步幅 2 卷积 | 独立的 $\textrm{LN} + 2\times 2_{s2}$ 卷积；层缩放 $\boldsymbol{\gamma}=10^{-6}$ | **$+0.5\%$**（无注意力达到 **$82.0\%$**，超过 Swin-T 的 $81.3\%$） |
:::

