```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# LeNet
:label:`sec_lenet`

我们现已掌握卷积神经网络的全部构件：卷积层（:numref:`sec_conv_layer`）、填充与步幅（:numref:`sec_padding`）、多通道（:numref:`sec_channels`），以及池化（:numref:`sec_pooling`）。是时候把它们组装成一个完整的图像分类器，并检验我们先前的论点：尊重二维空间结构是否真的优于标准 MLP？

我们的基线是 :numref:`sec_mlp-implementation` 的 MLP，它在 Fashion-MNIST 上经过 30 个周期后达到约 87% 的验证准确率。MLP 把每张图像展平成 784 个无序数字（:numref:`sec_why-conv`），而 CNN 保留像素网格，并在每个空间位置上应用共享的局部卷积核。为了公平比较两种架构，我们用相同的交叉熵损失、SGD 优化器与 30 个周期的预算训练 CNN。由于单个准确率数字永远讲不完整个故事，我们还将检查第一个卷积层学到的滤波器，并在像素打乱的图像上做一个受控实验，以验证 CNN 的优势源自何处。

我们实现的架构是 *LeNet*，以 Yann LeCun 命名——他与 AT&T 贝尔实验室的同事开发了它来识别手写数字
:cite:`LeCun.Bottou.Bengio.ea.1998`。它标志着十年研究的顶点，这段研究始于最早一批用反向传播端到端训练的卷积网络
:cite:`LeCun.Boser.Denker.ea.1989`。到 1998 年，LeNet-5 在手写数字上的错误率低于 1%，足以与当时主导机器学习的支持向量机抗衡，其变体被商业部署用于读取银行支票和 ATM 存款上的手写金额。LeNet 提供了早期而有力的证据：端到端学习的网络可以取代精心手工设计的视觉流水线。

```{.python .input #lenet-convolutional-neural-networks-lenet}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #lenet-convolutional-neural-networks-lenet}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #lenet-convolutional-neural-networks-lenet}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #lenet-convolutional-neural-networks-lenet}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## The LeNet Architecture

概括地说，LeNet 干净地分为两个阶段，如 :numref:`img_lenet` 所示：一个由两个卷积块组成的*卷积编码器*，后接由三个全连接层组成的*稠密分类头*。

![LeNet 在一张 $28\times28$ Fashion-MNIST 图像上的数据流，特征图按比例绘制。每个带阴影的窗口产生它指向的下一层的深色单元。三个全连接层分别有 120、84 和 10 个输出。](../img/lenet.svg)
:label:`img_lenet`

每个卷积块把一个 $5\times5$ 卷积层加 sigmoid 激活与一个步幅为 2 的 $2\times2$ 平均池化层配对。第一个卷积层输出 6 个通道，第二个输出 16 个。

:begin_tab:`mxnet, pytorch`
编码器输出的形状为通道在前的 `(batch_size, channels, height, width)`。
:end_tab:

:begin_tab:`tensorflow, jax`
编码器输出的形状为通道在后的 `(batch_size, height, width, channels)`。
:end_tab:

为了把卷积编码器接到稠密块上，我们把每个示例的空间特征图展平成单个向量，得到一个每个小批次示例一行的二维矩阵。三个全连接层随后把这个向量经由 120 与 84 个隐藏单元投影到 10 个输出 logits（每类一个），与 softmax 回归一样。

注意，这是 LeNet-5 的标准教学版，而非逐位复刻的历史版本。它保留了 1998 年网络的卷积与池化交替结构以及层宽（6、16、120、84），同时简化了今天已很少使用的遗留细节（如缩放的 $\tanh$ 激活、可学习的池化缩放与偏置、两个卷积之间的稀疏通道连线，以及径向基函数输出单元）。有一个历史细节在我们的代码中仍然可见：最初的 LeNet-5 接收 $32\times32$ 的输入。MNIST 数字是 $28\times28$ 的，1998 年的论文在每侧加了两个背景像素，使靠近数字边缘的笔画落入顶层特征检测器的感受野。我们第一个卷积层的两个填充像素起同样的作用，于是第一个 $5\times5$ 卷积再次产生 $28\times28$ 的输出。

:begin_tab:`pytorch`
在定义网络之前，我们先写 `init_cnn`，用 Xavier 均匀初始化（:numref:`subsec_xavier`）初始化全部卷积与线性权重。
:end_tab:

```{.python .input #lenet-1}
%%tab pytorch
def init_cnn(module):  #@save
    """Initialize weights for CNNs."""
    if type(module) == nn.Linear or type(module) == nn.Conv2d:
        nn.init.xavier_uniform_(module.weight)
```

借助现代深度学习框架，组装 `LeNet` 只需单个 `Sequential` 块 `self.net`：把两个"卷积–池化"阶段与三个全连接层串联起来，并把所有偏置置零。

```{.python .input #lenet-2}
%%tab mxnet
class LeNet(d2l.Classifier):  #@save
    """The layout of LeNet-5, with sigmoid activations and average pooling."""
    def __init__(self, lr=0.1, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.Sequential()
        self.net.add(
            nn.Conv2D(6, kernel_size=5, padding=2), nn.Activation('sigmoid'),
            nn.AvgPool2D(pool_size=2, strides=2),
            nn.Conv2D(16, kernel_size=5), nn.Activation('sigmoid'),
            nn.AvgPool2D(pool_size=2, strides=2),
            nn.Flatten(),
            nn.Dense(120), nn.Activation('sigmoid'),
            nn.Dense(84), nn.Activation('sigmoid'),
            nn.Dense(num_classes))
        self.net.initialize(init.Xavier())
```

```{.python .input #lenet-2}
%%tab pytorch
class LeNet(d2l.Classifier):  #@save
    """The layout of LeNet-5, with sigmoid activations and average pooling."""
    def __init__(self, lr=0.1, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.Sequential(
            nn.LazyConv2d(6, kernel_size=5, padding=2), nn.Sigmoid(),
            nn.AvgPool2d(kernel_size=2, stride=2),
            nn.LazyConv2d(16, kernel_size=5), nn.Sigmoid(),
            nn.AvgPool2d(kernel_size=2, stride=2),
            nn.Flatten(),
            nn.LazyLinear(120), nn.Sigmoid(),
            nn.LazyLinear(84), nn.Sigmoid(),
            nn.LazyLinear(num_classes))

    def weight_init(self, module):
        # The Trainer calls this after the first minibatch fixed the shapes
        init_cnn(module)  # Xavier-uniform weights
        if type(module) in (nn.Linear, nn.Conv2d) and module.bias is not None:
            nn.init.zeros_(module.bias)
```

```{.python .input #lenet-2}
%%tab tensorflow
class LeNet(d2l.Classifier):  #@save
    """The layout of LeNet-5, with sigmoid activations and average pooling."""
    def __init__(self, lr=0.1, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        self.net = tf.keras.models.Sequential([
            tf.keras.layers.Conv2D(6, kernel_size=5, padding='same'),
            tf.keras.layers.Activation('sigmoid'),
            tf.keras.layers.AvgPool2D(pool_size=2, strides=2),
            tf.keras.layers.Conv2D(16, kernel_size=5),
            tf.keras.layers.Activation('sigmoid'),
            tf.keras.layers.AvgPool2D(pool_size=2, strides=2),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(120), tf.keras.layers.Activation('sigmoid'),
            tf.keras.layers.Dense(84), tf.keras.layers.Activation('sigmoid'),
            tf.keras.layers.Dense(num_classes)])
```

```{.python .input #lenet-2}
%%tab jax
class LeNet(d2l.Classifier):  #@save
    """The layout of LeNet-5, with sigmoid activations and average pooling."""
    def __init__(self, lr=0.1, num_classes=10, kernel_init=None, rngs=None):
        super().__init__()
        self.save_hyperparameters(ignore=['rngs', 'kernel_init'])
        rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
        kernel_init = (nnx.initializers.xavier_uniform() if kernel_init is None
                       else kernel_init)

        def avg_pool(x):  # 2x2 windows, stride 2
            return nnx.avg_pool(x, window_shape=(2, 2), strides=(2, 2))

        def flatten(x):
            return x.reshape((x.shape[0], -1))

        self.net = nnx.Sequential(
            nnx.Conv(1, 6, kernel_size=(5, 5), padding=2,
                     kernel_init=kernel_init, rngs=rngs), nnx.sigmoid,
            avg_pool,
            nnx.Conv(6, 16, kernel_size=(5, 5), padding='VALID',
                     kernel_init=kernel_init, rngs=rngs), nnx.sigmoid,
            avg_pool,
            flatten,
            nnx.Linear(400, 120, kernel_init=kernel_init, rngs=rngs),
            nnx.sigmoid,
            nnx.Linear(120, 84, kernel_init=kernel_init, rngs=rngs),
            nnx.sigmoid,
            nnx.Linear(84, num_classes, kernel_init=kernel_init, rngs=rngs))
```

## Layer Shapes

由于一个填错的填充值或一个被遗忘的展平层会改变所有下游张量的形状，在开始训练之前先验证中间形状是良好的实践。:numref:`img_lenet_vert` 以压缩记法绘制了 LeNet，并标出每个边界处预期的张量形状。为了检查实现与该图一致，我们把一个单通道 $28 \times 28$ 的哑张量传入模型，并打印每层之后的输出形状。我们把这一诊断打包为 `d2l.Classifier` 上的 `layer_summary` 方法，以便下一章在更深的架构中复用。

![LeNet 的压缩记法。每个箭头旁是它所携带张量的形状，记作 通道数@高×宽。](../img/lenet-vert.svg)
:label:`img_lenet_vert`

```{.python .input #lenet-3}
%%tab mxnet, pytorch
@d2l.add_to_class(d2l.Classifier)  #@save
def layer_summary(self, X_shape):
    X = d2l.randn(*X_shape)
    for layer in self.net:
        X = layer(X)
        name = getattr(layer, '__name__', type(layer).__name__)
        print(f'{name:<22} {tuple(X.shape)}')

model = LeNet()
model.layer_summary((1, 1, 28, 28))
```

```{.python .input #lenet-3}
%%tab tensorflow
@d2l.add_to_class(d2l.Classifier)  #@save
def layer_summary(self, X_shape):
    X = d2l.normal(X_shape)
    for layer in self.net.layers:
        X = layer(X)
        name = getattr(layer, '__name__', type(layer).__name__)
        print(f'{name:<22} {tuple(X.shape)}')

model = LeNet()
model.layer_summary((1, 28, 28, 1))
```

```{.python .input #lenet-3}
%%tab jax
@d2l.add_to_class(d2l.Classifier)  #@save
def layer_summary(self, X_shape):
    X = jnp.zeros(X_shape)
    for layer in self.net.layers:
        X = layer(X)
        # Activations and pooling are plain functions: print their names
        name = getattr(layer, '__name__', type(layer).__name__)
        print(f'{name:<22} {tuple(X.shape)}')

model = LeNet()
model.layer_summary((1, 28, 28, 1))
```

打印出的形状与 :numref:`img_lenet_vert` 完全一致，并遵循 :numref:`sec_padding` 的输出形状规则。无填充的 $5\times5$ 卷积核会把高度和宽度各减 4：我们的第一个卷积层每侧加 2 像素填充以保持 $28\times28$ 的分辨率，而第二个不用填充，把 $14\times14` 缩到 `$10\times10$。每个 $2\times2$ 平均池化层把两个空间维度都减半（$28 \to 14$ 与 $10 \to 5$）。与此同时，通道深度从 1 到 6 再到 16 逐层扩展——编码器以空间分辨率换取更丰富的特征表示。展平最后的 $16 \times 5 \times 5$ 张量得到 400 维向量，稠密块把它逐步压缩到 10 个类别 logits。

## Parameters and Multiply-Adds

在验证了每层的输出形状之后，我们可以把参数内存与算术开销一并清点。回想 :numref:`subsec_multi-output-channels`：有 $c_\textrm{i}$ 个输入通道、$c_\textrm{o}$ 个输出通道、$k\times k$ 卷积核的卷积层存储 $c_\textrm{i} c_\textrm{o} k^2$
个权重外加 $c_\textrm{o}$ 个偏置，并且每个权重在每个输出空间位置上被复用一次。相比之下，全连接层的每个权重在每个示例上只用一次。:numref:`tab_lenet_cost` 在 LeNet 上分解了这些数字。

:LeNet 各层每示例的参数与乘加次数。池化层与激活层没有参数。
:label:`tab_lenet_cost`

| 层 | 输出 | 参数 | 乘加 |
|:--|:--|--:|--:|
| $5\times5$ 卷积，1 到 6 通道 | 6@28×28 | $150 + 6 = 156$ | $150 \times 784 = 117{,}600$ |
| $5\times5$ 卷积，6 到 16 通道 | 16@10×10 | $2{,}400 + 16 = 2{,}416$ | $2{,}400 \times 100 = 240{,}000$ |
| 全连接，400 到 120 | 120 | $48{,}000 + 120 = 48{,}120$ | $48{,}000$ |
| 全连接，120 到 84 | 84 | $10{,}080 + 84 = 10{,}164$ | $10{,}080$ |
| 全连接，84 到 10 | 10 | $840 + 10 = 850$ | $840$ |
| 合计 | | $61{,}706$ | $416{,}520$ |

这份分解凸显了贯穿 CNN 设计的内存与计算的显著分工。两个卷积层只占 LeNet 参数的 4%，却执行了 86% 的乘加，因为每个核权重都要在整张空间网格上求值。反过来，仅第一个全连接层就握有 78% 的参数，却只贡献 12% 的算术。与我们先前的 Fashion-MNIST MLP（203,530 个参数、每图约 203,000 次乘加）相比，LeNet 用的参数不到其三分之一，而计算量约为其两倍。

## Training

与 MLP 一样，我们用小批次 SGD 最小化交叉熵损失来训练 LeNet，共 30 个周期，小批次大小为 128（MLP 的 256 的一半）。但有一个超参数必须大幅调整：学习率。由于 sigmoid 激活的导数从不超过 $1/4$（:numref:`subsec_activation-functions`），流向第一个卷积层的梯度会被四个相继的 sigmoid 衰减。在 MLP 的 0.1 学习率下，训练步履维艰：验证准确率在头两到四个周期里徘徊在随机水平附近，10 个周期后也只爬升到约 73%。因此我们把学习率提高到 2.0（经验调节的二十倍系数，反映了更小的梯度量级）。

如 :numref:`subsec_device_aware_trainer` 所述，`d2l.Trainer` 在有 GPU 时自动把训练派发到 GPU 上。

```{.python .input #lenet-training}
trainer = d2l.Trainer(max_epochs=30, num_gpus=1)
data = d2l.FashionMNIST(batch_size=128)
model = LeNet(lr=2.0)
trainer.fit(model, data)
```

30 个周期后，LeNet 达到约 88--90% 的验证准确率，在参数不到三分之一的情况下胜过 MLP 的约 87%。

请也仔细观察训练曲线的起始段。完全取决于随机初始化，准确率有时立即攀升，而在另一些运行中，它会停留在随机水平（10%），损失钉在 $\ln 10 \approx 2.3$ 附近几个周期后才突然起飞。在那段初始平台期，网络对每张图像都预测几乎相同的均匀概率：经过四层 sigmoid 之后，logits 中依赖输入的变化起初太小，无法区分类别。我们将在下面的习题中量化这种信号消失效应，并将在像素打乱实验中看到同样的平台再次出现。

### The Learned Features

对 softmax 回归，我们可以把每个类别的权重直接可视化为 $28\times28$ 的模板图像（:numref:`sec_softmax_scratch`）；类似地，MLP 的每个隐藏单元加权固定的像素位置（:numref:`sec_mlp-implementation`）。相比之下，卷积核不绑定任何特定像素：它只是 $5\times5$ 的一小片权重，孤立地看很难解读。要理解第一个卷积层发现了什么，我们先从验证小批次中取出一只运动鞋（类别 7）和一件衬衫（类别 6），组成两张图像的张量 `X`。

```{.python .input #lenet-the-learned-features-1}
X, y = trainer.prepare_batch(next(iter(data.val_dataloader())))
labels = d2l.numpy(y)
X = d2l.stack([X[int(np.argmax(labels == c))] for c in (7, 6)], 0)
```

接下来，我们把 `X` 通过第一个卷积层及其 sigmoid 激活，提取六张 $28 \times 28$ 的特征 `maps` 以及学到的 $5 \times 5$ `kernels`。

```{.python .input #lenet-the-learned-features-2}
%%tab mxnet
maps = model.net[1](model.net[0](X))  # The first convolution and its sigmoid
images, maps = d2l.numpy(X[:, 0]), d2l.numpy(maps)
kernels = d2l.numpy(model.net[0].weight.data()[:, 0])  # Six 5x5 kernels
```

```{.python .input #lenet-the-learned-features-2}
%%tab pytorch
maps = model.net[1](model.net[0](X))  # The first convolution and its sigmoid
images, maps = d2l.numpy(X[:, 0]), d2l.numpy(maps)
kernels = d2l.numpy(model.net[0].weight[:, 0])  # Six 5x5 kernels
```

```{.python .input #lenet-the-learned-features-2}
%%tab tensorflow
layers = model.net.layers
maps = layers[1](layers[0](X))  # The first convolution and its sigmoid
# Channels-last to channels-first, so that maps[k, c] is one 28x28 map
images, maps = d2l.numpy(X[..., 0]), d2l.numpy(maps).transpose(0, 3, 1, 2)
kernels = d2l.numpy(layers[0].kernel)[:, :, 0].transpose(2, 0, 1)
```

```{.python .input #lenet-the-learned-features-2}
%%tab jax
layers = model.net.layers
maps = layers[1](layers[0](X))  # The first convolution and its sigmoid
# Channels-last to channels-first, so that maps[k, c] is one 28x28 map
images, maps = d2l.numpy(X[..., 0]), d2l.numpy(maps).transpose(0, 3, 1, 2)
kernels = d2l.numpy(layers[0].kernel[...])[:, :, 0].transpose(2, 0, 1)
```

现在，我们可以在输入 `images` 上方一排显示六个 `kernels`，以及它们的六个 sigmoid 后特征 `maps`，每个面板独立地从其最小值（黑）缩放到最大值（白）。

```{.python .input #lenet-the-learned-features-3}
names = data.text_labels([7, 6])
axes = d2l.show_images(
    [kernels[0], *kernels, images[0], *maps[0], images[1], *maps[1]], 3, 7,
    titles=['', *[f'channel {c}' for c in range(1, 7)],
            names[0], *[''] * 6, names[1], *[''] * 6], cmap='gray')
axes[0].set_visible(False)  # No kernel above the input images
```

在多次训练运行中，稳定地出现两类特征图。一些通道充当局部亮度或前景检测器，复现服装的填充剪影（或亮底暗形，或其反转）。其余通道则沿服装轮廓选择性地亮起，尤其是其左右边界。检查它们的 $5\times5$ 卷积核可以揭示其原理：明列与暗列并列，构成了 :numref:`subsec_edge_detection` 中手工设计的 $(1, -1)$ 竖直边缘核的、学出来的多行亲戚。此前，我们必须提供显式的目标边缘图，梯度下降才能学出边缘滤波器；而在这里，只给定原始服装像素和类别标签，LeNet 就自己发现边缘与剪影是视觉分类的有用构件。（六个通道之间的具体角色分配随运行而异。）

### Shuffled Pixels

我们应该给"比 MLP 高 1--3 个百分点"的增益多大权重？单看这个差距可能有噪声：MLP 的验证准确率逐周期波动约一个点（:numref:`sec_mlp-implementation`），而 LeNet 在深度、激活函数与学习率上也不同。一个更干净的受控实验是剥除只有卷积才能利用的那一条信息：空间邻接。回到本章引言的思想实验，我们抽取 784 个像素位置的一个固定随机置换，并把这一完全相同的重排应用到每一张训练与验证图像上。

```{.python .input #lenet-shuffled-pixels-1}
perm = np.random.permutation(28 * 28)  # One fixed order for every image

def shuffle_pixels(images):
    """Rearrange the 784 pixels of every image into the order perm."""
    return images.reshape(len(images), -1)[:, perm].reshape(images.shape)
```

我们现在把这个共享置换 `perm` 通过 `shuffle_pixels` 应用于 `data_shuffled` 训练与验证划分中的每一张图像。

```{.python .input #lenet-shuffled-pixels-2}
%%tab mxnet
data_shuffled = d2l.FashionMNIST(batch_size=128)
data_shuffled.train, data_shuffled.val = [
    data_shuffled.to_dataset(shuffle_pixels(images), labels)
    for images, labels in (data_shuffled.read(train=True),
                           data_shuffled.read(train=False))]
```

```{.python .input #lenet-shuffled-pixels-2}
%%tab pytorch
data_shuffled = d2l.FashionMNIST(batch_size=128)
for split in (data_shuffled.train, data_shuffled.val):
    split.data = shuffle_pixels(split.data)  # The stored 8-bit images
```

```{.python .input #lenet-shuffled-pixels-2}
%%tab tensorflow, jax
data_shuffled = d2l.FashionMNIST(batch_size=128)
data_shuffled.train, data_shuffled.val = [
    (shuffle_pixels(images), labels)
    for images, labels in (data_shuffled.train, data_shuffled.val)]
```

把 `data_shuffled` 的一个验证小批次可视化即可确认：置换 784 个像素坐标摧毁了所有可辨认的服装轮廓，留下的图案在人眼看来是纯粹的雪花噪声。

```{.python .input #lenet-shuffled-pixels-3}
data_shuffled.visualize(next(iter(data_shuffled.val_dataloader())))
```

MLP 对这种置换完全盲视，我们甚至无需重新训练它就能证明原因：置换输入坐标只是重排其第一个权重矩阵 $\mathbf{W}^{(1)}$ 的行。由于每个权重都以相同且独立的方式初始化，在打乱像素上训练与在原图像上训练在统计上完全相同，得到同样的约 87% 准确率。但对 LeNet 而言，打乱摧毁了空间局部性：每个 $5\times5$ 卷积核现在读到的是散布在原始服装各处的 25 个随机像素。让我们用完全相同的设置在打乱后的数据集上重训 LeNet，并把两条验证曲线并排画出。

```{.python .input #lenet-shuffled-pixels-4}
curves = {'pixels in place': trainer.history['val_acc']}
trainer.board.display = False
trainer.fit(LeNet(lr=2.0), data_shuffled)
curves['pixels shuffled'] = trainer.history['val_acc']
d2l.plot(list(range(1, trainer.max_epochs + 1)), list(curves.values()),
         'epoch', 'validation accuracy', legend=list(curves))
for name, acc in curves.items():  # A single epoch can land a point low
    print(f'{name}: {sum(acc[-5:]) / 5:.3f} averaged over the last 5 epochs')
```

在打乱的像素上，LeNet 在典型运行中下降几个百分点到约 85--86%，与 MLP 持平或略低于它。一旦空间邻域结构被摧毁，LeNet 的优势便消失了，这证实它对 MLP 的优势直接来自其卷积归纳偏置。

注意，初始的随机水平平台在这里也可能再次出现，且同样难以预料。虽然在有序图像上它很少超过几个周期，但在打乱图像上，一次不走运的初始化偶尔会让模型在整整 30 个周期的大部分时间里困在随机水平附近，进一步压低最终准确率。这种不稳定源于堆叠四个 sigmoid 激活，而非像素排序本身；即使在立即逃出平台的运行中，打乱像素上的 LeNet 也从未超过 MLP。

最后，让我们把 LeNet 与 :numref:`sec_why-conv` 的对称性原则联系起来。理想化的图像分类器应当具有严格平移等变的特征层与严格平移不变的输出，但 LeNet 两者都未完全达到：带填充的卷积在边界附近破坏等变性，池化只吸收停留在池化块内的平移（:numref:`sec_pooling`），而展平最后的 $5\times5$ 映射则给每个空间格指派了不同的稠密权重。因此，LeNet 的平移容忍只是部分的：对每件服装都整齐居中的 Fashion-MNIST 而言足够，但对无约束的场景则不足。

综合来看，我们的两个实验表明：CNN 能够以不到三分之一的参数追平并超越 MLP，这恰恰是因为权重共享让每个卷积核只需学一次局部视觉模式，就能在网格的任何位置检测它。在微小的 $28\times28$ 图像上，这种效率只是适度的好处；而在 :numref:`sec_why-conv` 讨论的百万像素照片上——单个稠密层就要十亿个权重——同一原则决定了一个模型究竟能不能建出来。让深度卷积网络在规模上*易于训练*是下一个挑战，而 LeNet 的四层 sigmoid 收敛之缓慢与反复无常已经暗示了为什么现代架构必须远远超越 1998 年。

## Summary

LeNet 把卷积编码器（以空间分辨率逐层换取更深的通道表示）与三层的全连接分类头配对。它的卷积层只占参数的 4%，却执行 86% 的乘加，而仅第一个稠密层就占参数的 78%。在与 :numref:`sec_mlp-implementation` 的 MLP 相同的 30 周期 SGD 设置下训练，LeNet 在 Fashion-MNIST 上达到约 88--90% 的验证准确率（MLP 约 87%），而参数不到其三分之一，仅凭类别标签就自动学出剪影与竖直边缘滤波器。打乱像素位置会抹掉这一增益，从而把空间局部性分离为其来源。与此同时，让梯度穿过四层 sigmoid 迫使学习率大幅提高（2.0 而非 0.1），并造成不可预测的早期训练平台。

虽然"编码器加头部"的整体蓝图仍是基础，但 LeNet 的几乎每个组件此后都已被现代化：ReLU 取代了 sigmoid，最大池化与带步幅卷积取代了平均池化，全局平均池化加单个线性层取代了沉重的稠密头部，归一化层稳定了深层训练。下一章从 AlexNet（:numref:`sec_alexnet`）开始，我们将随着网络在深度、宽度与分辨率上的扩展逐一追踪这些架构进步。

## Exercises

1. [code] **Modern components.** 按以下改动重训 `LeNet`（使用本节的训练设置），并在 30 个周期后比较各变体与 `LeNet` 的验证准确率。
    1. 把平均池化换成最大池化。
    1. 把 sigmoid 激活换成 ReLU。若损失发散或准确率停在随机水平，调低学习率直至训练成功，并报告你使用的学习率。
    1. 同时做这两个改动，并称结果为现代化 LeNet。哪一项改动贡献了准确率差异的大部分？
    1. ● 用模型在训练开始时的权重，分别对 `LeNet` 与现代化 LeNet 度量损失关于第一个卷积核的梯度的范数，以及一个小批次上 logits 的标准差。:numref:`subsec_xavier` 中 Xavier 初始化的推导假设输入均值为零且无非线性。用 sigmoid 输出的均值与其斜率
       $\sigma'(0) = 1/4` 解释你的测量结果、`$LeNet` 所需的学习率，以及其训练开始时停留在随机水平的周期数。
   :exlabel:`ex_lenet-modern-components`

2. [code] **Original MNIST.** 通过改造 `d2l.FashionMNIST` 编写一个 `MNIST` 数据类，并以各自用于 Fashion-MNIST 的设置在其上训练 `LeNet` 与 :numref:`sec_mlp-implementation` 的 MLP。:citet:`LeCun.Bottou.Bengio.ea.1998` 报告 LeNet-5 在 MNIST 上测试错误率低于 1%。
    1. 把 `LeNet` 的验证错误率与该数字比较。二者在同一批图像上度量：与 Fashion-MNIST 一样，我们的验证集就是数据集的官方测试集。
    1. 对每个数据集，计算两个网络验证错误率之差与比。:numref:`sec_fashion_mnist` 指出 MNIST 使模型类之间的差异更不明显。这两项度量是否都支持这一说法？

3. [code] **Deeper feature maps.** 正文画出了第一个卷积层的特征图。
    1. 显示训练好的 `LeNet` 第二个卷积层（sigmoid 之后）的 16 张特征图，对象是两个容易混淆的类别的验证图像，例如套头衫与大衣。你还能说清某个通道在响应什么吗？哪些通道在两个类别之间差异最大？
    1. 训练 :exref:`ex_lenet-modern-components` 的现代化 LeNet，并度量其两个卷积层（ReLU 之后）各自的最大激活，对象为 Fashion-MNIST 验证图像、分布外照片（如猫或汽车）以及均匀随机噪声。把每张照片转成 $28 \times 28$ 灰度图像，并保持每个输入都在 `d2l.FashionMNIST` 的像素范围 $[0, 1]$ 内。照片与噪声的最大值落在验证图像观测到的范围之内，还是明显在其外？

4. [code] **Shifted garments.** 正文论证了 `LeNet` 对平移只有部分容忍度。
    1. 把每张验证图像向右平移一、二、四个像素，空出的列填零，并度量训练好的 `LeNet` 在每个平移集合上的验证准确率。网络容忍哪些平移？把你发现的现象与两个池化层及稠密头部联系起来。
    1. 解释为什么在训练图像的平移副本上训练 `LeNet` 能提高其在平移验证图像上的准确率，即使其卷积层在所有位置上共享权重。

    *Adapted from Michael Nielsen,
    [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/chap6.html),
    Chapter 6.*

5. [code] **The dense head.** ● :numref:`tab_lenet_cost` 表明第一个全连接层握有 LeNet 78% 的参数。
    1. 把从展平到输出层的整个稠密头部替换为全局平均池化加一个从 16 到 10 个单元的线性层。网络现在有多少参数？训练之前，先预测验证准确率相对 `LeNet` 的变化是否超过一个百分点；然后重训并比较。
    1. 或者，把展平后的 400 维卷积输出直接接到一个十路线性输出层。这个网络有多少参数？重训，并把两个精简头部的准确率相互比较、与你的预测比较。这一比较对 LeNet 的容量用在哪里有何启示？

    *Adapted from Michael Nielsen,
    [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/chap6.html),
    Chapter 6.*

:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/73)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/74)
:end_tab:

:begin_tab:`tensorflow`
[Discussions](https://d2l.discourse.group/t/275)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/18000)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §6.6]{.kicker}

Convolutional Neural Networks (LeNet)<br>**卷积编码器 · 稠密头部 · 参数与 FLOP 分布 · 学到的滤波器 · 像素打乱测试**
:::
:::

::: {.slide title="Pitting a Spatial CNN Against Our Flattened MLP"}
[动机与 Fashion-MNIST 基准]{.kicker}

::: {.cols .vc}
::: {.col}
- **章节 §{num:chap_perceptrons} 的 MLP（$784 \to 256 \to 10$）：** 展平 $28 \times 28$ 图像，用 **$203{,}530$ 个参数**达到约 $87\%$ 的验证准确率。
- **LeNet-5 空间 CNN：** 保留二维局部性并在空间上共享 $5 \times 5$ 卷积核，以**少 $3.3\times$ 的参数**（$61{,}706$）达到**约 $88\text{--}90\%$**。
- **受控测试：** 我们还将打乱全部 784 个像素，以分离空间归纳偏置。
:::

::: {.col .fig .big}
@fig:ch06-cnn-mlp-vs-lenet-paradigm
:::
:::
:::

::: {.slide title="The LeNet Architecture: Encoder Plus Dense Head"}
[两个卷积块后接三个稠密层]{.kicker}

LeNet 分为**卷积编码器**（以空间分辨率 $28 \to 14 \to 10 \to 5$ 换取通道深度 $1 \to 6 \to 16$）与**稠密分类头**（$400 \to 120 \to 84 \to 10$）：

![](../img/lenet.svg){.nostretch width=92% fig-align="center"}

- **卷积块 1：** $5 \times 5$ 卷积（$1 \to 6$ 通道，$p=2, s=1$）$\to$ Sigmoid $\to$ $2 \times 2$ AvgPool（$s=2$）。
- **卷积块 2：** $5 \times 5$ 卷积（$6 \to 16$ 通道，$p=0, s=1$）$\to$ Sigmoid $\to$ $2 \times 2$ AvgPool（$s=2$）。
- **稠密头部：** Flatten（$16 \times 5 \times 5 = 400$）$\to$ Dense（$120$）$\to$ Sigmoid $\to$ Dense（$84$）$\to$ Sigmoid $\to$ Dense（$10$）。
:::

::: {.slide title="Historical LeNet-5 (1998) vs. Our Pedagogical LeNet"}
[为什么第一层在 28×28 图像上用填充 p = 2]{.kicker}

::: {.cols .vc}
::: {.col}
- **Conv1 上的填充 $p = 2$：** 把 $28 \times 28$ 的 Fashion-MNIST 图像填充为 $32 \times 32$，以匹配 1998 年论文的 $32 \times 32$ 输入网格。
- **简化的原语：** 使用标准 sigmoid $\sigma(x)$、无参数的 $2 \times 2$ AvgPool、全连接的 $6 \to 16$ Conv2 连线，以及线性 softmax 交叉熵（取代欧氏 RBF 单元）。
:::

::: {.col .fig .big}
@fig:ch06-cnn-lenet5-1998-vs-modern
:::
:::
:::

::: {.slide title="Implementing LeNet as a Sequential Module"}
[Xavier Uniform Weight Initialization and Sequential Layer Stack]{.kicker}

We Xavier-initialize all weights and stack the encoder and dense head in one `Sequential`:

@lenet-2
:::

::: {.slide title="Tracing Tensor Shapes Through LeNet" layout="tall-output"}
[Spatial Shrinkage and Channel Expansion, Layer by Layer]{.kicker}

::: {.cols .vc}
::: {.col}
@lenet-3
:::

::: {.col .fig .narrow}
![](../img/lenet-vert.svg){.nostretch width=42% fig-align="center"}
:::
:::
:::

::: {.slide title="Where Parameters Live vs. Where FLOPs Happen"}
[The Fundamental Memory–Compute Asymmetry of CNNs]{.kicker}

::: {.cols .vc}
::: {.col}
- **Convolutions ($4.2\%$ params, $85.9\%$ MACs):** Conv1 ($156$ params) and Conv2 ($2{,}416$ params) reuse each weight across $784$ and $100$ spatial positions ($357{,}600$ MACs).
- **Dense head ($95.8\%$ params, $14.1\%$ MACs):** `Dense1` ($400 \to 120$) holds **$78\%$ of all weights** ($48{,}120$) but executes only once per image.
:::

::: {.col .fig .big}
@fig:ch06-cnn-lenet-param-flop-asymmetry
:::
:::
:::

::: {.slide title="Pitfall: Four Sigmoids and Vanishing Gradients"}
[Why LeNet Needs Learning Rate 2.0 Instead of the MLP's 0.1]{.kicker}

::: {.cols .vc}
::: {.col}
- **Derivative ceiling $\sigma'(x) \le \tfrac{1}{4}$:** The Conv1 gradient carries four $\sigma'$ factors, whose product is at most $(1/4)^4 = 1/256$.
- **Initial $\ln 10 \approx 2.30$ plateau:** Sigmoids cluster near $0.5$, crushing logit variance at start of training.
- **Compensation:** Classical LeNet requires $\eta = 2.0$ ($20\times$ higher than the ReLU MLP's $\eta = 0.1$).
:::

::: {.col .fig .big}
@fig:ch06-cnn-sigmoid-gradient-attenuation
:::
:::
:::

::: {.slide title="Training LeNet on Fashion-MNIST"}
[30 Epochs of Minibatch SGD (Batch Size 128, lr = 2.0)]{.kicker}

::: {.cols .vc}
::: {.col}
@lenet-training

- **Trajectory:** After an initialization-dependent plateau at $\mathcal{L} \approx 2.30$ (none to a few epochs), validation accuracy reaches **$\approx 88\text{--}90\%$** ($3.3\times$ fewer parameters than the MLP).
:::

::: {.col .fig}
@fig:ch06-cnn-lenet-training-trajectory
:::
:::
:::

::: {.slide title="Extracting First-Layer Kernels and Feature Maps"}
[在验证集的运动鞋与衬衫上探查 Conv1]{.kicker}

与稠密层的 $28 \times 28$ 全局模板不同，Conv1 学到六个 $5 \times 5$ 的局部卷积核。为看清每个通道检测什么，我们在一张运动鞋与一件衬衫上提取 $6` 个学到的 `$5 \times 5$ 卷积核，以及它们 sigmoid 后的 $28 \times 28$ 特征图：

@lenet-the-learned-features-1

@lenet-the-learned-features-2
:::

::: {.slide title="Visualizing LeNet's Learned Edge & Silhouette Filters"}
[仅凭类别标签涌现的定向边缘检测器]{.kicker}

::: {.cols .vc}
::: {.col}
@lenet-the-learned-features-3
:::

::: {.col .fig}
@fig:ch06-cnn-lenet-filter-families
:::
:::
:::

::: {.slide title="Controlled Experiment: The Pixel-Shuffling Test"}
[用一个固定随机置换摧毁空间邻接]{.kicker}

::: {.cols .vc}
::: {.col}
@lenet-shuffled-pixels-1

@lenet-shuffled-pixels-2

- **MLP 不变性：** $(\mathbf{X}\mathbf{P})\mathbf{W}^{(1)} = \mathbf{X}(\mathbf{P}\mathbf{W}^{(1)})$ 只是对 i.i.d. 初始行做置换（约 $87\%$）。
- **CNN 局部性被破坏：** 每个 $5 \times 5$ 窗口读到 25 个散乱的像素。
:::

::: {.col .fig}
@fig:ch06-cnn-pixel-shuffle-invariance
:::
:::
:::

::: {.slide title="Visualizing Pixel-Shuffled Fashion-MNIST Garments"}
[相同的信息量，零局部几何]{.kicker}

每张置换后的图像仍以一致的坐标顺序包含完全相同的 784 个像素强度，但在人类视觉看来如同纯白噪声：

@lenet-shuffled-pixels-3
:::

::: {.slide title="Ordered vs. Shuffled Pixels: The Spatial Prior"}
[在打乱的 Fashion-MNIST 上重训 LeNet]{.kicker}

@-lenet-shuffled-pixels-4
:::

::: {.slide title="Ordered vs. Shuffled Pixels: The Spatial Prior (cont.)"}
[在打乱的 Fashion-MNIST 上重训 LeNet]{.kicker}

::: {.cols .vc}
::: {.col}
@!lenet-shuffled-pixels-4

- **归纳偏置被分离：** 摧毁二维空间局部性使 LeNet 下降 $3\text{--}4$ 个点（约 $85\text{--}86\%$），抹掉其对 MLP 的增益。
:::

::: {.col .fig}
@fig:ch06-cnn-ordered-vs-shuffled-acc
:::
:::
:::

::: {.slide title="Where LeNet Falls Short of Shift Invariance"}
[边界效应、局部池化块与稠密展平头部]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 填充边框：** 在帧附近平移会改变 Conv1 中零的个数（$p=2$）。
- **2. 局部池化块：** 只要峰值跨越块边界，$2 \times 2$ AvgPool 就会跳变。
- **3. 展平的稠密头部（$400 \to 120$）：** 给 $5 \times 5$ 的每个空间格指派各自的权重。
:::

::: {.col .fig .big}
@fig:ch06-cnn-lenet-shift-breakers
:::
:::
:::

::: {.slide title="Thirty Years of Evolution: LeNet to Modern CNNs"}
[同一"编码器加头部"蓝图，现代化的组件]{.kicker}

::: {.cols .vc}
::: {.col}
- **信号传播：** 现代 CNN 用 **ReLU/GELU + He 初始化 + BatchNorm/LayerNorm + 残差跳连**取代 Sigmoid + Xavier，消除 $(1/4)^L$ 的梯度衰减。
- **下采样与头部：** 步幅为 2 的卷积与**全局平均池化**取代平均池化与 3 层稠密头部。
:::

::: {.col .fig .big}
@fig:ch06-cnn-lenet-to-modern-evolution
:::
:::
:::

::: {.slide title="Concept Check: LeNet Architecture & Cost"}
[概念检测]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 全局平均池化头部：** 把 `Flatten + 3 Dense`（$59{,}134` 个参数）替换为 GAP（`$16 \times 5 \times 5 \to 16$）加一个 $16 \to 10` 的线性层（`$170$ 个参数），把 LeNet 总参数削减 $22.5\times$（$61{,}706 \to 2{,}742$）。
- **2. ReLU 下为何要更低的学习率：** ReLU 的斜率为 1（$x>0$ 时 $\sigma' = 1$），去掉了四个 $\sigma' \le \tfrac{1}{4}$ 的因子，因此 $\eta = 2.0$ 会发散。
:::

::: {.col .fig .big}
@fig:ch06-cnn-lenet-vs-gap-head
:::
:::
:::

::: {.slide title="Summary & Key Takeaways: MLP vs. LeNet"}
[小节与本章综合]{.kicker}

| 指标 / 组件 | 章节 §{num:chap_perceptrons} 的 MLP（$784 \to 256 \to 10$） | 经典 LeNet（1998 布局） | 现代 CNN（章节 §{num:chap_modern_cnn} 预览） |
|---|---|---|---|
| **参数** | $203{,}530$（98.6% 在第 1 层） | **$61{,}706$**（卷积 4.2%，稠密 95.8%） | 瓶颈 + 全局平均池化头部 |
| **每图乘加** | 约 $203{,}000$ | **$416{,}520$**（卷积层占 85.9%） | 由空间卷积层主导 |
| **激活与学习率** | ReLU，$\eta = 0.1$ | Sigmoid（$\sigma' \le 1/4$），$\eta = 2.0$ | ReLU / GELU + BatchNorm / LayerNorm |
| **下采样与头部** | 无（起始即展平输入） | $2 \times 2$ AvgPool + 3 层稠密头部 | 步幅卷积 / MaxPool + 全局平均池化 |
| **Fashion-MNIST（有序）** | 约 $87\%$ | **约 $88\text{--}90\%$**（参数少 $3.3\times$） | 更深的残差阶段 $> 92\%$ |
| **Fashion-MNIST（打乱）** | 约 $87\%$（置换不变） | **约 $85\text{--}86\%$**（局部性被摧毁） | 无空间网格时骤降 |
:::
