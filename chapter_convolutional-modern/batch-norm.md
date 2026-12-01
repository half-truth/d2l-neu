```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 归一化层
:label:`sec_batch_norm`

当我们在 :numref:`sec_lenet` 中训练 LeNet 时，一个对 MLP 而言运行顺畅的学习率却失
效了：学习率为 0.1 时，验证精度在几个 epoch 内一直停留在随机水平，十个 epoch 后也
只达到约 73%，这迫使我们把学习率提高二十倍到 2.0，并训练 30 个 epoch 才达到约
89%。在 :numref:`sec_blocks` 中我们遇到了同样的脆弱性：峰值学习率为 0.1 时 VGG 训
练顺利，却让 NiN 和 GoogLeNet 停滞或发散。一个五层网络本不该对步长如此敏感。为什
么可用的学习率如此微妙地依赖于架构？我们能否在网络内部插入一个层来消除这种脆弱
性？

根本原因在于信号和梯度的尺度会随着在网络中的传播而漂移。LeNet 的四个 sigmoid 层
每层都把反向传播的梯度至少缩小到原来的 $1/4$，使得早期层得到的更新远小于后面的
层，没有任何单一学习率能适配整个网络。加深网络会加剧这一问题，因为每一层都会重
新缩放进入下一层的激活值。虽然 ReLU 激活和精心的初始化
（:numref:`subsec_he_init`）在第零步平衡了激活方差，但一旦梯度更新开始移动权重，
就没有什么能保持这些尺度对齐了。

*批归一化*（batch normalization）:cite:`Ioffe.Szegedy.2015` 在整个训练过程中动
态地解决这个问题。它被放置在层的非线性激活之前，使用当前小批量的均值和方差对每
个特征进行标准化，然后应用一个可学习的缩放和平移。这个简单的变换同时稳定了前向
激活和反向梯度，并使每个归一化层对权重的重新缩放保持不变。正如下面将看到的，加
入批归一化后，LeNet 不仅能在 MLP 的学习率下顺利训练，还能在相差 300 倍的步长范
围内顺利训练。与下一节的残差连接一起，批归一化解锁了上百层深的网络——尽管研究者
对其完整经验威力的确切机制仍有争论。然而，由于批归一化在小批量内部的样本之间产
生耦合，当小批量非常小时它会退化；在本节的后半部分，我们介绍*层归一化*
（layer normalization）和*组归一化*（group normalization），它们对每个样本独立
进行归一化。

```{.python .input #batch-norm-batch-normalization}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #batch-norm-batch-normalization}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #batch-norm-batch-normalization}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #batch-norm-batch-normalization}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 批归一化

### 在小批量上标准化

考虑由一个全连接层在 $m$ 个样本组成的小批量 $\mathcal{B}$ 上计算的某个预激活特
征，产生标量值 $x_1, \ldots, x_m$。批归一化计算它们在小批量上的样本均值和样本
方差，

$$
\begin{aligned}
\hat{\mu}_\mathcal{B} &= \frac{1}{m} \sum_{i=1}^m x_i, \\
\hat{\sigma}^2_\mathcal{B} &= \frac{1}{m} \sum_{i=1}^m (x_i - \hat{\mu}_\mathcal{B})^2,
\end{aligned}
$$

并通过下式变换每个值

$$
\textrm{BN}(x_i) = \gamma \, \frac{x_i - \hat{\mu}_\mathcal{B}}
{\sqrt{\hat{\sigma}^2_\mathcal{B} + \epsilon}} + \beta.
$$
:eqlabel:`eq_batchnorm`

这个分式把该特征在小批量上标准化为零均值、方差
$\hat{\sigma}^2_\mathcal{B} / (\hat{\sigma}^2_\mathcal{B} +
\epsilon)$（略小于 1）。微小的常数 $\epsilon > 0$（通常为 $10^{-5}$）用于防止当
小批量中所有条目恰好相同时出现除零。在具有多个特征的层中，每个特征都使用自己的
小批量均值和方差独立归一化。

作为一个具体检验，四个值 $(2, 4, 6, 8)$ 的均值为 5、方差为
$(9 + 1 + 1 + 9)/4 = 5$，标准化后（相差一个 $\epsilon$）为
$(x_i - 5)/\sqrt{5} \approx (-1.34, -0.45, 0.45, 1.34)$。注意
$(20, 40, 60, 80)$ 和 $(102, 104, 106, 108)$ 映射到完全相同的四个数：标准化同时
剥离了输入特征的任意尺度和偏移。

然而，零均值和单位方差对每个下游激活函数来说未必都理想——例如 sigmoid 在单位方
差的输入上表现得近乎线性。为了恢复完整的表示自由度，:eqref:`eq_batchnorm` 为每
个特征引入了可学习的*缩放* $\gamma$ 和*平移* $\beta$，初始化为 $\gamma = 1$、
$\beta = 0$，并与网络权重一起训练。因为把 $\gamma$ 和 $\beta$ 设为数据集的真实
标准差和均值即可恢复原始的未归一化特征（相差小批量的抽样涨落），批归一化并不会
降低网络的表示能力。

### 尺度不变性

剥离特征尺度会给优化带来两个强大的效应。第一个效应立竿见影，直接解释了批归一化
如何拯救 LeNet：当某个特征在小批量内变化很小时（例如经过在 $1/2$ 附近聚集的饱和
sigmoid 之后），除以其微小的标准差 $\hat{\sigma}_\mathcal{B}$ 会在前向传播中恢复
单位方差，并根据链式法则将反向传播的梯度放大同样的因子
$1/\hat{\sigma}_\mathcal{B}$。消失的信号和消失的梯度都被自动地重新缩放。

第二个效应更微妙，作用于层的权重本身。设 $x_i = \mathbf{w}^\top \mathbf{h}_i + b$
为样本 $i$ 的预激活值。把 $\mathbf{w}$ 和 $b$ 乘以任意正常数 $a > 0$，会将每个
$x_i$、它们的均值和标准差都放大 $a$ 倍，而归一化输出不变（忽略 $\epsilon$）：

$$\textrm{BN}(a \mathbf{w}^\top \mathbf{h}_i + a b) =
\textrm{BN}(\mathbf{w}^\top \mathbf{h}_i + b).$$

因此，损失只依赖于 $\mathbf{w}$ 的*方向*，而不依赖于它的欧几里得范数。对两边关于
$\mathbf{w}$ 求导可以发现，在 $a \mathbf{w}$ 处的梯度等于 $\mathbf{w}$ 处梯度的
$1/a$ 倍 :cite:`Ioffe.Szegedy.2015`：小权重获得较大的梯度，而大权重获得较小的梯
度。

考虑一下如果我们选择了一个过于激进的学习率 $\eta$ 会发生什么。由于损失沿
$\mathbf{w}$ 的径向射线是常数，梯度 $\mathbf{g}$ 与 $\mathbf{w}$ 正交，因此每个
SGD 步都严格增大权重范数：
$\|\mathbf{w} - \eta \mathbf{g}\|^2 = \|\mathbf{w}\|^2 + \eta^2 \|\mathbf{g}\|^2$。
过大的步长会迅速膨胀 $\|\mathbf{w}\|$，进而把后续所有梯度按同样的因子缩小——这为
大学习率构建了一个内建的自稳定反馈回路 :cite:`Arora.Li.Lyu.2019`。

请记住这一分析的注意事项。严格来说，它假设不带权重衰减的普通 SGD（在权重衰减
下，权重范数会达到一个外向的梯度增长与内向的衰减相平衡的均衡点）；它只适用于紧
接着进行归一化的层（不适用于分类器的最终输出层）；并且在权重范数尚未增长的头几
步里，它无法阻止发散。即便有这些限制，尺度不变性仍然为我们提供了最清晰的解释：
为什么归一化后的网络能容忍远更宽的学习率范围。

### 全连接层与卷积层

对于权重为 $\mathbf{W}$、偏置为 $\mathbf{b}$、非线性为 $\phi$ 的全连接层，如
:citet:`Ioffe.Szegedy.2015` 所提出的那样，批归一化被放在仿射变换与激活函数之间：

$$\mathbf{h} = \phi(\textrm{BN}(\mathbf{W}\mathbf{x} + \mathbf{b})).$$

这里每个输出单元都被视为一个独立的特征，拥有自己的小批量均值、方差、$\gamma_j$
和 $\beta_j$。

对于卷积层，批归一化通过把每个输出*通道*视为一个特征来保持平移等变性：在 $m$
个小批量样本*和*所有 $p \times q$ 个空间位置上（每通道 $m \cdot p \cdot q$ 个
值）计算单一的均值和方差。在 LeNet 的第一个卷积层中（$28 \times 28$ 的 6 个通
道，批量为 128），每个通道的统计量汇集了
$128 \cdot 28 \cdot 28 = 100{,}352$ 个条目——远比全连接层中每单元 128 个条目稳
定。同样，每个通道在所有空间坐标上共享一个标量 $\gamma$ 和 $\beta$，从而保持归
一化层的平移等变性。

### 训练与预测

在推断阶段，部署的模型往往一次只给一张图像打分，且它对给定输入的预测必须是确定
的，而不能取决于恰好共用同一小批次的其他图像。因此批归一化以两种不同的模式运
行。在*训练模式*下，它按 :eqref:`eq_batchnorm` 使用当前小批量的统计量进行归一
化，同时在每一步之后更新指数滑动平均 $\hat{\mu}$ 和 $\hat{\sigma}^2$（初始化为
0 和 1）：

$$
\begin{aligned}
\hat{\mu} &\leftarrow \rho \, \hat{\mu} + (1 - \rho) \, \hat{\mu}_\mathcal{B}, \\
\hat{\sigma}^2 &\leftarrow \rho \, \hat{\sigma}^2 + (1 - \rho) \, \hat{\sigma}^2_\mathcal{B}.
\end{aligned}
$$
:eqlabel:`eq_bn_running`

*衰减率* $\rho$ 决定了这些滑动统计量的有效窗口：$k$ 步之前的小批量权重为
$(1 - \rho)\rho^k$。在 $\rho = 0.9$ 时，权重大约每七步减半，相当于平均了最近约
$1/(1 - \rho) = 10$ 个小批量（Fashion-MNIST 每个 epoch 有 469 个大小为 128 的小
批量）。在*预测模式*下，层会冻结这些滑动估计值并用它们归一化每个输入，使批归一
化退化为一个固定、确定的仿射变换。与 dropout（:numref:`sec_dropout`）一样，批归
一化在训练和评估时的行为因此有所不同。

要当心各库之间一个臭名昭著的 API 不一致：一些框架把参数 $\rho$ 命名为
`momentum`，而另一些把 $1 - \rho$ 命名为 `momentum`——两者都与优化中的动量无关。
在本章中我们统一使用 $\rho = 0.9$ 和 $\epsilon = 10^{-5}$，凡框架默认值不同的地
方都显式传入。

## 从零开始实现

下面的 `batch_norm` 在训练和预测两种模式下，为全连接（2D）和卷积（4D）输入实现
了 :eqref:`eq_batchnorm` 和 :eqref:`eq_bn_running`。

:begin_tab:`mxnet, pytorch`
图像按 (样本, 通道, 高, 宽) 存储，因此通道轴是 1。
:end_tab:

:begin_tab:`tensorflow, jax`
图像按 (样本, 高, 宽, 通道) 存储，因此通道轴是最后一个。
:end_tab:

```{.python .input #batch-norm-implementation-from-scratch-1}
%%tab mxnet
def batch_norm(X, gamma, beta, moving_mean, moving_var, eps, momentum):
    if not autograd.is_training():
        # Prediction mode: normalize with the running estimates
        X_hat = (X - moving_mean) / mnp.sqrt(moving_var + eps)
    else:
        assert len(X.shape) in (2, 4)
        # Fully connected: average over examples. Convolutional: over
        # examples and positions, one mean and variance per channel
        axes = 0 if len(X.shape) == 2 else (0, 2, 3)
        mean = X.mean(axis=axes, keepdims=True)
        var = ((X - mean) ** 2).mean(axis=axes, keepdims=True)
        X_hat = (X - mean) / mnp.sqrt(var + eps)
        # Update the running estimates; `momentum` is the decay rho
        moving_mean = momentum * moving_mean + (1.0 - momentum) * mean
        moving_var = momentum * moving_var + (1.0 - momentum) * var
    Y = gamma * X_hat + beta  # Scale and shift
    return Y, moving_mean, moving_var
```

```{.python .input #batch-norm-implementation-from-scratch-1}
%%tab pytorch
def batch_norm(X, gamma, beta, moving_mean, moving_var, eps, momentum,
               training):
    if not training:
        # Prediction mode: normalize with the running estimates
        X_hat = (X - moving_mean) / torch.sqrt(moving_var + eps)
    else:
        assert len(X.shape) in (2, 4)
        # Fully connected: average over examples. Convolutional: over
        # examples and positions, one mean and variance per channel
        dims = 0 if len(X.shape) == 2 else (0, 2, 3)
        mean = X.mean(dim=dims, keepdim=True)
        var = ((X - mean) ** 2).mean(dim=dims, keepdim=True)
        X_hat = (X - mean) / torch.sqrt(var + eps)
        # Update the running estimates; `momentum` is the decay rho
        moving_mean = momentum * moving_mean + (1.0 - momentum) * mean
        moving_var = momentum * moving_var + (1.0 - momentum) * var
    Y = gamma * X_hat + beta  # Scale and shift
    return Y, moving_mean.detach(), moving_var.detach()
```

```{.python .input #batch-norm-implementation-from-scratch-1}
%%tab tensorflow
def batch_norm(X, gamma, beta, moving_mean, moving_var, eps, momentum,
               training):
    if not training:
        # Prediction mode: normalize with the running estimates
        X_hat = (X - moving_mean) / tf.sqrt(moving_var + eps)
    else:
        assert len(X.shape) in (2, 4)
        # Channels last: average over every axis except the last one
        axes = list(range(len(X.shape) - 1))
        mean = tf.reduce_mean(X, axes)
        var = tf.reduce_mean((X - mean) ** 2, axes)
        X_hat = (X - mean) / tf.sqrt(var + eps)
        # Update the running estimates in place; `momentum` is the decay rho
        moving_mean.assign(momentum * moving_mean + (1.0 - momentum) * mean)
        moving_var.assign(momentum * moving_var + (1.0 - momentum) * var)
    return gamma * X_hat + beta  # Scale and shift
```

```{.python .input #batch-norm-implementation-from-scratch-1}
%%tab jax
def batch_norm(X, gamma, beta, moving_mean, moving_var, eps, momentum,
               training):
    if not training:
        # Prediction mode: normalize with the running estimates
        X_hat = (X - moving_mean[...]) / jnp.sqrt(moving_var[...] + eps)
    else:
        assert X.ndim in (2, 4)
        # Channels last: average over every axis except the last one
        axes = tuple(range(X.ndim - 1))
        mean = X.mean(axis=axes, keepdims=True)
        var = ((X - mean) ** 2).mean(axis=axes, keepdims=True)
        X_hat = (X - mean) / jnp.sqrt(var + eps)
        # Update the running estimates in place; `momentum` is the decay rho
        moving_mean[...] = momentum * moving_mean[...] + (1.0 - momentum) * mean
        moving_var[...] = momentum * moving_var[...] + (1.0 - momentum) * var
    return gamma * X_hat + beta  # Scale and shift
```

把 `batch_norm` 封装进一个 `BatchNorm` 层需要跟踪两类不同的状态：由优化器更新的
可学习参数（`gamma` 和 `beta`），以及优化器不处理、但模块仍会随权重一起保存到磁
盘并转移到 GPU 上的不可训练缓冲区（`moving_mean` 和 `moving_var`）。

```{.python .input #batch-norm-implementation-from-scratch-2}
%%tab mxnet
class BatchNorm(nn.Block):
    # `num_features`: outputs of a fully connected layer or channels of a
    # convolutional layer. `num_dims`: 2 or 4, the number of input axes
    def __init__(self, num_features, num_dims):
        super().__init__()
        shape = (1, num_features) if num_dims == 2 else (1, num_features, 1, 1)
        # Scale and shift, learned, start at 1 and 0
        self.gamma = gluon.Parameter('gamma', shape=shape, init=init.One())
        self.beta = gluon.Parameter('beta', shape=shape, init=init.Zero())
        # Running estimates, not learned (no gradient), start at 0 and 1
        self.moving_mean = gluon.Parameter('moving_mean', shape=shape,
                                           init=init.Zero(), grad_req='null')
        self.moving_var = gluon.Parameter('moving_var', shape=shape,
                                          init=init.One(), grad_req='null')

    def forward(self, X):
        Y, moving_mean, moving_var = batch_norm(
            X, self.gamma.data(), self.beta.data(), self.moving_mean.data(),
            self.moving_var.data(), eps=1e-5, momentum=0.9)
        self.moving_mean.set_data(moving_mean)
        self.moving_var.set_data(moving_var)
        return Y
```

```{.python .input #batch-norm-implementation-from-scratch-2}
%%tab pytorch
class BatchNorm(nn.Module):
    # `num_features`: outputs of a fully connected layer or channels of a
    # convolutional layer. `num_dims`: 2 or 4, the number of input axes
    def __init__(self, num_features, num_dims):
        super().__init__()
        shape = (1, num_features) if num_dims == 2 else (1, num_features, 1, 1)
        # Scale and shift, learned, start at 1 and 0
        self.gamma = nn.Parameter(torch.ones(shape))
        self.beta = nn.Parameter(torch.zeros(shape))
        # Running estimates, not learned, start at 0 and 1
        self.register_buffer('moving_mean', torch.zeros(shape))
        self.register_buffer('moving_var', torch.ones(shape))

    def forward(self, X):
        Y, moving_mean, moving_var = batch_norm(
            X, self.gamma, self.beta, self.moving_mean, self.moving_var,
            eps=1e-5, momentum=0.9, training=self.training)
        self.moving_mean.copy_(moving_mean)
        self.moving_var.copy_(moving_var)
        return Y
```

```{.python .input #batch-norm-implementation-from-scratch-2}
%%tab tensorflow
class BatchNorm(tf.keras.layers.Layer):
    def build(self, input_shape):
        shape = [input_shape[-1]]  # One entry per feature or channel
        # Scale and shift, learned, start at 1 and 0
        self.gamma = self.add_weight(name='gamma', shape=shape,
                                     initializer='ones')
        self.beta = self.add_weight(name='beta', shape=shape,
                                    initializer='zeros')
        # Running estimates, not learned, start at 0 and 1
        self.moving_mean = self.add_weight(name='moving_mean', shape=shape,
            initializer='zeros', trainable=False)
        self.moving_var = self.add_weight(name='moving_var', shape=shape,
            initializer='ones', trainable=False)

    def call(self, X, training=False):
        return batch_norm(X, self.gamma, self.beta, self.moving_mean,
                          self.moving_var, eps=1e-5, momentum=0.9,
                          training=training)
```

```{.python .input #batch-norm-implementation-from-scratch-2}
%%tab jax
class BatchNorm(nnx.Module):
    # `num_features`: outputs of a fully connected layer or channels of a
    # convolutional layer. `num_dims`: 2 or 4, the number of input axes
    def __init__(self, num_features, num_dims, deterministic=False):
        self.deterministic = deterministic  # True in prediction mode
        shape = (1, num_features) if num_dims == 2 else (1, 1, 1, num_features)
        # Scale and shift, learned, start at 1 and 0
        self.gamma = nnx.Param(jnp.ones(shape))
        self.beta = nnx.Param(jnp.zeros(shape))
        # Running estimates, not learned, start at 0 and 1
        self.moving_mean = nnx.BatchStat(jnp.zeros(shape))
        self.moving_var = nnx.BatchStat(jnp.ones(shape))

    def set_view(self, *, deterministic):
        self.deterministic = deterministic

    def __call__(self, X):
        return batch_norm(X, self.gamma, self.beta, self.moving_mean,
                          self.moving_var, eps=1e-5, momentum=0.9,
                          training=not self.deterministic)
```

:begin_tab:`mxnet`
`autograd.is_training()` 在 `autograd.record()` 内为真（Trainer 记录每个训练步），所以该模式不需要自己的标志。滑动估计值是带 `grad_req='null'` 的参数，不会接收梯度。
:end_tab:

:begin_tab:`pytorch`
`register_buffer` 注册的张量会被 `model.to(device)` 移动、被 `state_dict()` 保存，但不会由 `parameters()` 返回。属性 `self.training` 由 `model.train()` 和 `model.eval()` 设置，Trainer 在训练和验证前会调用它们。
:end_tab:

:begin_tab:`tensorflow`
`add_weight(..., trainable=False)` 创建的变量会被层保存，但被优化器忽略。Keras 在训练步会向 `call` 传入 `training=True`。
:end_tab:

:begin_tab:`jax`
NNX 把滑动估计值保存在 `BatchStat` 变量中，优化器只更新 `Param`，因此会忽略它们。Trainer 用 `deterministic=False` 创建模型的训练视图，用 `deterministic=True` 创建预测视图；`set_view` 接收这个标志。
:end_tab:

为了验证我们的从零实现，我们在同一个由 128 张 6 通道、均值 2、标准差 3 的
$28 \times 28$ 特征图组成的小批量上，运行 `BatchNorm` 和框架的内置层（各自使用
$\rho = 0.9$ 和 $\epsilon = 10^{-5}$）。下面我们检查每个输出通道的均值为 0、方差
为 1，我们的输出与框架内置层一致，以及滑动均值在一步之后正确更新。

```{.python .input #batch-norm-implementation-from-scratch-3}
%%tab mxnet
X = mnp.random.normal(2, 3, size=(128, 6, 28, 28))
bn, bn_ref = BatchNorm(6, num_dims=4), nn.BatchNorm()  # rho 0.9, eps 1e-5
bn.initialize()
bn_ref.initialize()
with autograd.record():  # Training mode
    Y, Y_ref = bn(X), bn_ref(X)
{'largest channel mean': float(mnp.abs(Y.mean(axis=(0, 2, 3))).max()),
 'average channel variance': float(Y.var(axis=(0, 2, 3)).mean()),
 'largest difference': float(mnp.abs(Y - Y_ref).max()),
 'running means': bn.moving_mean.data().reshape(-1)}
```

```{.python .input #batch-norm-implementation-from-scratch-3}
%%tab pytorch
X = 2 + 3 * torch.randn(128, 6, 28, 28)
bn, bn_ref = BatchNorm(6, num_dims=4), nn.BatchNorm2d(6)  # rho 0.9, eps 1e-5
with torch.no_grad():
    Y, Y_ref = bn(X), bn_ref(X)  # New layers are in training mode
{'largest channel mean': float(Y.mean(dim=(0, 2, 3)).abs().max()),
 'average channel variance': float(Y.var(dim=(0, 2, 3),
                                         unbiased=False).mean()),
 'largest difference': float((Y - Y_ref).abs().max()),
 'running means': bn.moving_mean.reshape(-1)}
```

```{.python .input #batch-norm-implementation-from-scratch-3}
%%tab tensorflow
X = 2 + 3 * tf.random.normal((128, 28, 28, 6))
bn = BatchNorm()
bn_ref = tf.keras.layers.BatchNormalization(momentum=0.9, epsilon=1e-5)
Y, Y_ref = bn(X, training=True), bn_ref(X, training=True)
{'largest channel mean': float(
     tf.reduce_max(tf.abs(tf.reduce_mean(Y, axis=(0, 1, 2))))),
 'average channel variance': float(
     tf.reduce_mean(tf.math.reduce_variance(Y, axis=(0, 1, 2)))),
 'largest difference': float(tf.reduce_max(tf.abs(Y - Y_ref))),
 'running means': bn.moving_mean.numpy()}
```

```{.python .input #batch-norm-implementation-from-scratch-3}
%%tab jax
X = 2 + 3 * jax.random.normal(d2l.get_key(), (128, 28, 28, 6))
bn = BatchNorm(6, num_dims=4)  # Training mode
bn_ref = nnx.BatchNorm(6, momentum=0.9, epsilon=1e-5, use_fast_variance=False,
                       use_running_average=False,
                       rngs=nnx.Rngs(d2l.get_key()))
Y, Y_ref = bn(X), bn_ref(X)
{'largest channel mean': float(jnp.abs(Y.mean(axis=(0, 1, 2))).max()),
 'average channel variance': float(Y.var(axis=(0, 1, 2)).mean()),
 'largest difference': float(jnp.abs(Y - Y_ref).max()),
 'running means': bn.moving_mean[...].reshape(-1)}
```

现在每个通道的均值都为 0、方差都为 1（误差在单精度舍入范围内），且我们的实现与内
置层一致到 $10^{-6}$ 以内。在一个小批量之后，滑动均值已从 0 向小批量均值 2 移动
了 $1 - \rho = 0.1$ 的比例。

:begin_tab:`pytorch`
`nn.BatchNorm2d(6)` 使用 PyTorch 默认的 `momentum=0.1`，对应我们的 $\rho = 0.9$。
:end_tab:

## 带批归一化的 LeNet

现在让我们回到 LeNet（:numref:`sec_lenet`），对批归一化进行实测。保持完全相同的
Xavier 初始化，`BNLeNet` 在 LeNet 的四个隐藏层（6 通道和 16 通道的卷积层，以及
120 和 84 个单元的全连接层）之后、每个 sigmoid 激活之前，插入一个内置的批归一化
层。注意我们禁用了这四层的偏置：减去小批量均值会完全抵消紧邻批归一化之前的任何
加性偏置，而 $\beta$ 接替了它的角色。在全部 $6 + 16 + 120 + 84 = 226$ 个被归一化
的特征上，用 226 对 $(\gamma, \beta)$ 换掉 226 个偏置，只给 LeNet 的 61,706 个参
数增加了 226 个可训练参数。

```{.python .input #batch-norm-concise-implementation-1}
%%tab mxnet
class BNLeNet(d2l.Classifier):
    """LeNet with batch normalization before each hidden sigmoid."""
    def __init__(self, lr=0.1, num_steps=4690, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.HybridSequential()
        self.net.add(  # No biases before batch normalization
            nn.Conv2D(6, kernel_size=5, padding=2, use_bias=False),
            nn.BatchNorm(), nn.Activation('sigmoid'),
            nn.AvgPool2D(pool_size=2, strides=2),
            nn.Conv2D(16, kernel_size=5, use_bias=False), nn.BatchNorm(),
            nn.Activation('sigmoid'), nn.AvgPool2D(pool_size=2, strides=2),
            nn.Flatten(),
            nn.Dense(120, use_bias=False), nn.BatchNorm(),
            nn.Activation('sigmoid'),
            nn.Dense(84, use_bias=False), nn.BatchNorm(),
            nn.Activation('sigmoid'),
            nn.Dense(num_classes))
        self.net.initialize(init.Xavier())
        self.net.hybridize()  # Compile the network into one graph
```

```{.python .input #batch-norm-concise-implementation-1}
%%tab pytorch
class BNLeNet(d2l.Classifier):
    """LeNet with batch normalization before each hidden sigmoid."""
    def __init__(self, lr=0.1, num_steps=4690, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.Sequential(  # No biases before batch normalization
            nn.LazyConv2d(6, kernel_size=5, padding=2, bias=False),
            nn.LazyBatchNorm2d(), nn.Sigmoid(),
            nn.AvgPool2d(kernel_size=2, stride=2),
            nn.LazyConv2d(16, kernel_size=5, bias=False),
            nn.LazyBatchNorm2d(), nn.Sigmoid(),
            nn.AvgPool2d(kernel_size=2, stride=2),
            nn.Flatten(),
            nn.LazyLinear(120, bias=False), nn.LazyBatchNorm1d(), nn.Sigmoid(),
            nn.LazyLinear(84, bias=False), nn.LazyBatchNorm1d(), nn.Sigmoid(),
            nn.LazyLinear(num_classes))

    weight_init = d2l.LeNet.weight_init  # Xavier weights, zero biases
```

```{.python .input #batch-norm-concise-implementation-1}
%%tab tensorflow
class BNLeNet(d2l.Classifier):
    """LeNet with batch normalization before each hidden sigmoid."""
    def __init__(self, lr=0.1, num_steps=4690, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        layers = tf.keras.layers
        def bn():  # rho = 0.9 and epsilon = 1e-5
            return layers.BatchNormalization(momentum=0.9, epsilon=1e-5)
        self.net = tf.keras.models.Sequential([  # No biases before BN
            layers.Conv2D(6, kernel_size=5, padding='same', use_bias=False),
            bn(), layers.Activation('sigmoid'), layers.AvgPool2D(2, strides=2),
            layers.Conv2D(16, kernel_size=5, use_bias=False), bn(),
            layers.Activation('sigmoid'), layers.AvgPool2D(2, strides=2),
            layers.Flatten(),
            layers.Dense(120, use_bias=False), bn(),
            layers.Activation('sigmoid'),
            layers.Dense(84, use_bias=False), bn(),
            layers.Activation('sigmoid'),
            layers.Dense(num_classes)])
```

```{.python .input #batch-norm-concise-implementation-1}
%%tab jax
class BNLeNet(d2l.Classifier):
    """LeNet with batch normalization before each hidden sigmoid."""
    def __init__(self, lr=0.1, num_steps=4690, num_classes=10, rngs=None):
        super().__init__()
        self.save_hyperparameters(ignore=['rngs'])
        rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
        init = dict(kernel_init=nnx.initializers.xavier_uniform(), rngs=rngs)
        bn = lambda n: nnx.BatchNorm(n, momentum=0.9,  # rho = 0.9
                                     use_fast_variance=False, rngs=rngs)
        nb = dict(use_bias=False, **init)  # No biases before BN

        def avg_pool(x):  # 2x2 windows, stride 2
            return nnx.avg_pool(x, window_shape=(2, 2), strides=(2, 2))

        def flatten(x):  # One vector per example
            return x.reshape((x.shape[0], -1))

        self.net = nnx.Sequential(
            nnx.Conv(1, 6, kernel_size=(5, 5), padding=2, **nb), bn(6),
            nnx.sigmoid, avg_pool,
            nnx.Conv(6, 16, kernel_size=(5, 5), padding='VALID', **nb),
            bn(16), nnx.sigmoid, avg_pool, flatten,
            nnx.Linear(400, 120, **nb), bn(120), nnx.sigmoid,
            nnx.Linear(120, 84, **nb), bn(84), nnx.sigmoid,
            nnx.Linear(84, num_classes, **init))
```

:begin_tab:`mxnet`
Gluon 的 `BatchNorm` 默认 `momentum=0.9`（即 $\rho$）和 `epsilon=1e-5`。`init.Xavier()` 从 Xavier 均匀分布中抽取卷积层和全连接层的权重，并把每个批归一化层的缩放和平移保持在 1 和 0。
:end_tab:

:begin_tab:`pytorch`
`LazyBatchNorm2d` 对四轴输入的每个通道归一化，`LazyBatchNorm1d` 对二轴输入的每个特征归一化。它们的默认值 `momentum=0.1` 和 `eps=1e-5` 对应我们的 $\rho = 0.9$ 和 $\epsilon$。`BNLeNet` 复用 LeNet 的 `weight_init`；只有输出层带偏置，供其置零。
:end_tab:

:begin_tab:`tensorflow`
Keras 的 `BatchNormalization` 默认 `momentum=0.99`、`epsilon=1e-3`，因此我们传入 $\rho = 0.9$ 和 $\epsilon = 10^{-5}$。它的 `momentum` 就是 $\rho$，与我们的实现一致。Xavier 初始化（`glorot_uniform`）和输出层的零偏置都是 Keras 的默认值。
:end_tab:

:begin_tab:`jax`
Flax 的 `nnx.BatchNorm` 默认 `momentum=0.99`，因此我们传入 $\rho = 0.9$；其 `epsilon` 默认为 $10^{-5}$。它默认还把方差计算为平方的均值减去均值的平方，当均值相对于标准差很大时会损失精度；`use_fast_variance=False` 会像我们的实现那样先减去均值再平方。Flax 默认填充到 `'SAME'`，所以第二个卷积要求 `'VALID'`，展平后的输出有 $16 \cdot 5 \cdot 5 = 400$ 个条目。
:end_tab:

在训练之前，注意预测模式与学习率之间的一个微妙互动。由于滑动平均落后大约十个小
批量，只要网络权重仍在快速变化，这些平均值描述的就是网络略微过时的一份快照。这
不只是理论上的问题：在恒定学习率 0.1 下，`BNLeNet` 的预测模式验证精度可能在个别
epoch（包括最后一个）上突然下降 10 个百分点或更多。把学习率平滑地衰减到零可以干
净地解决这个问题：随着步长缩小，权重安定下来，滑动平均也锁定到最终网络上。因此
我们复用 :numref:`sec_alexnet` 的预热加余弦调度（在 :numref:`chap_optimization`
中进一步研究），在 `num_steps` 的前十分之一内预热，并把 `d2l.LeNet` 包进一个子类
`CosineLeNet`，使两个模型共享完全相同的调度。

```{.python .input #batch-norm-cosine-sgd}
%%tab mxnet
@d2l.add_to_class(BNLeNet)
def configure_optimizers(self):
    schedule = lambda t: self.lr * d2l.cosine_warmup(  # MXNet counts from 1
        t - 1, self.num_steps, self.num_steps // 10)
    return gluon.Trainer(self.collect_params(), 'sgd', {
        'learning_rate': None, 'lr_scheduler': schedule})

class CosineLeNet(d2l.LeNet):
    def __init__(self, lr=0.1, num_steps=4690, num_classes=10):
        super().__init__(lr, num_classes)
        self.num_steps = num_steps

    configure_optimizers = BNLeNet.configure_optimizers
```

```{.python .input #batch-norm-cosine-sgd}
%%tab pytorch
@d2l.add_to_class(BNLeNet)
def configure_optimizers(self):
    optim = torch.optim.SGD(self.parameters(), lr=self.lr)
    schedule = torch.optim.lr_scheduler.LambdaLR(optim, lambda t: (
        d2l.cosine_warmup(t, self.num_steps, self.num_steps // 10)))
    return optim, schedule  # The Trainer steps it after every minibatch

class CosineLeNet(d2l.LeNet):
    def __init__(self, lr=0.1, num_steps=4690, num_classes=10):
        super().__init__(lr, num_classes)
        self.num_steps = num_steps

    configure_optimizers = BNLeNet.configure_optimizers
```

```{.python .input #batch-norm-cosine-sgd}
%%tab tensorflow
@d2l.add_to_class(BNLeNet)
def configure_optimizers(self):
    schedule = lambda: self.lr * d2l.cosine_warmup(
        optim.iterations, self.num_steps, self.num_steps // 10)
    optim = tf.keras.optimizers.SGD(schedule)
    return optim

class CosineLeNet(d2l.LeNet):
    def __init__(self, lr=0.1, num_steps=4690, num_classes=10):
        super().__init__(lr, num_classes)
        self.num_steps = num_steps

    configure_optimizers = BNLeNet.configure_optimizers
```

```{.python .input #batch-norm-cosine-sgd}
%%tab jax
@d2l.add_to_class(BNLeNet)
def configure_optimizers(self):
    return optax.sgd(lambda t: self.lr * d2l.cosine_warmup(
        t, self.num_steps, self.num_steps // 10))

class CosineLeNet(d2l.LeNet):
    def __init__(self, lr=0.1, num_steps=4690, num_classes=10, rngs=None):
        super().__init__(lr, num_classes, rngs=rngs)
        self.num_steps = num_steps

    configure_optimizers = BNLeNet.configure_optimizers
```

让我们在完全相同的设置下（峰值学习率 0.1、批量大小 128、10 个 epoch）训练
`CosineLeNet` 和 `BNLeNet`，并逐 epoch 跟踪验证精度。

```{.python .input #batch-norm-concise-implementation-2}
data = d2l.FashionMNIST(batch_size=128)
num_steps = 10 * len(data.train_dataloader())
curves = {}
for model in (CosineLeNet(0.1, num_steps), BNLeNet(0.1, num_steps)):
    trainer = d2l.Trainer(max_epochs=10, num_gpus=1)
    trainer.board.display = False  # We plot the accuracies ourselves
    trainer.fit(model, data)
    curves[type(model).__name__] = trainer.history['val_acc']
```

绘制保存在 `curves` 中的逐 epoch 验证精度轨迹，可以直接对比 `CosineLeNet` 和
`BNLeNet` 的收敛速度。

```{.python .input #batch-norm-lenet-with-batch-normalization-5}
d2l.plot(list(range(1, 11)), list(curves.values()), 'epoch',
         'validation accuracy', legend=list(curves))
```

我们还从 `curves` 中打印两个模型在 10 个 epoch 后的最终验证精度 `acc[-1]`，以比较
它们的终点表现。

```{.python .input #batch-norm-lenet-with-batch-normalization-6}
{name: round(acc[-1], 3) for name, acc in curves.items()}  # After 10 epochs
```

没有批归一化时，LeNet 在前两到五个 epoch 停留在随机水平（10%），十个 epoch 后也只
达到约 60%（低于 :numref:`sec_lenet` 中的 73%，可能是因为余弦衰减把平均步长减半
了）。有了批归一化，完全相同的架构在第一个 epoch 就越过 70%，十个 epoch 后攀升到
约 88%——几乎追平了未归一化的 LeNet 需要二十倍学习率和三倍 epoch 数才达到的
88--90%。还要注意随着学习率退火到零，曲线在最后几个 epoch 中是如何平滑地趋于平
缓的。仅增加 226 个参数并没有扩大网络的表示能力；它只是把每一层的激活和梯度都调
到了健康的尺度。

然而，只在一个学习率下比较还留下一个重要问题：批归一化只是把甜点位移动到了另一
个步长，还是真正拓宽了可用学习率的范围？为了弄清这一点，我们在 0.03 到 10 这
300 倍的跨度上扫描峰值学习率，并绘制两个模型的 10-epoch 最终验证精度。

```{.python .input #batch-norm-lenet-with-batch-normalization-7}
lrs = (0.03, 0.1, 0.3, 1, 3, 10)
final = {'CosineLeNet': [], 'BNLeNet': []}
for lr in lrs:
    for cls in (CosineLeNet, BNLeNet):
        trainer = d2l.Trainer(max_epochs=10, num_gpus=1)
        trainer.board.display = False
        trainer.fit(cls(lr, num_steps), data)
        final[cls.__name__].append(trainer.history['val_acc'][-1])
d2l.plot(list(lrs), list(final.values()), 'peak learning rate',
         'validation accuracy', legend=list(final), xscale='log')
```

扫描结果给出了决定性的答案。朴素的 LeNet 只在 1 到 3 附近的狭窄区间内成功（达到
84--87%）：低于这个窗口它在 10 个 epoch 内学得太慢，而在 10 时表现不稳定，有时
停在随机水平。相比之下，`BNLeNet` 在从 0.03 到 10 的*每一个*学习率下都超过约
85%，并在 1 及以上的学习率下达到约 91%（比 0.1 时高出整整三个百分点）。未归一化
的网络必须在一个三倍的范围内调参，而归一化后的网络在 300 倍的范围内都能平稳工作
——正如我们的尺度不变性分析所预测的那样（尽管这个上限无法无限延伸，因为最终的输
出层仍未归一化）。

批归一化为何对深层网络有如此显著的助益，已经超出了内部协变量偏移的解释
:cite:`Ioffe.Szegedy.2015`：后续研究表明，它平滑了损失面和梯度
:cite:`Santurkar.Tsipras.Ilyas.ea.2018`，让激活和梯度尺度在整个深度上保持平衡，
使隐藏权重具有尺度不变性从而让大学习率自我稳定，并注入温和的小批量噪声像
dropout 一样起到正则化作用 :cite:`Luo.Wang.Shao.ea.2018,brock2021nfnet`。

## 不依赖批统计量的归一化
:label:`subsec_beyond_bn`

把一个样本的输出与小批量中的其他样本耦合，对神经网络层来说是一个不寻常的性质，
它带来两个实践上的弱点。首先，随着批量缩小，小批量统计量会恶化。在全连接层小批
量只有一个样本的极端情况下，每个条目都等于其自身的均值，迫使每个标准化后的激活
值变为 0，于是无论输入是什么，层都输出常数 $\beta$。目标检测和语义分割等内存密
集型任务常常在每个 GPU 上只能装下一两张高分辨率图像，而这恰恰是批统计量噪声最大
的场景。其次，批归一化在训练和预测两种模式下计算的是两个不同的函数；只要滑动估
计值与测试时输入不同步（例如跨域微调之后），精度就可能以出了名难以调试的方式静
默退化。

如果我们*在每个样本内部独立地*计算归一化统计量，这两个局限都会消失。
:numref:`fig_norm_axes` 在一个具有批量轴 $N$、通道轴 $C$ 和空间轴 $H \cdot W$ 的
卷积激活张量上，比较了由此得到的归一化层家族：每个变体都使用完全相同的标准化公
式，唯一的区别在于哪些条目被分为一组、共享同一个均值和方差。

![针对具有样本 $N$、通道 $C$ 和空间位置 $H\cdot W$ 的激活值的归一化方法。带阴影的数字共享一个均值和一个方差。批归一化在小批量和所有位置上对每个通道求平均；层归一化对所有通道和位置上的每个样本求平均；组归一化在一组通道和所有位置上求平均；实例归一化在单个通道上求平均。Transformer 和 ConvNeXt 的层归一化在一个位置的所有通道上求平均。](../img/arch-norm-axes.svg)
:label:`fig_norm_axes`

### 层归一化
:label:`subsec_layer-normalization-in-bn`

*层归一化* :cite:`Ba.Kiros.Hinton.2016` 独立地对单个样本的全部 $n$ 个特征
$\mathbf{x} = (x_1, \ldots, x_n)$ 进行标准化：

$$
\begin{aligned}
\textrm{LN}(\mathbf{x})_j &= \gamma_j \, \frac{x_j - \hat{\mu}}{\sqrt{\hat{\sigma}^2 + \epsilon}} + \beta_j, \\
\textrm{with} \quad \hat{\mu} &= \frac{1}{n} \sum_{j=1}^n x_j \quad \textrm{and} \quad \hat{\sigma}^2 = \frac{1}{n} \sum_{j=1}^n (x_j - \hat{\mu})^2.
\end{aligned}
$$

这是转置后的 :eqref:`eq_batchnorm`：不是在一个特征上跨样本求平均，而是在一个样
本的特征上求平均，同时保留逐特征的可学习缩放 $\gamma_j$ 和平移 $\beta_j$。因为
没有其他样本进入计算，层归一化在任何批量大小、训练和预测模式下行为都完全相同，
完全不需要滑动统计量。注意在实践中，"层归一化"所汇集的确切轴取决于架构：在卷积
张量中它可能汇集一个样本的所有通道和空间位置（:numref:`fig_norm_axes` 第二个面
板），而 Transformer 独立归一化每个 token 的特征向量，ConvNeXt
（:numref:`sec_convnext`）同样在每个像素上归一化其通道向量而不跨空间汇集（最右
边的面板）。

### 组归一化与实例归一化

*组归一化* :cite:`wu2018groupnorm` 专为卷积层量身定制，它把 $c$ 个通道划分为 $G$
组、每组 $c/G$ 个通道，并对每个样本在每个组的 $(c/G) \cdot p \cdot q$ 个条目上
进行标准化，然后施加逐通道的可学习缩放和平移。它在两个极端之间平滑插值：$G = 1$
在所有通道和位置上汇集（:numref:`fig_norm_axes` 中的空间层归一化），而 $G = c$
对每个样本的每个通道单独归一化，即*实例归一化*。中间的取值（通常 $G = 32$）为
每组提供足够多的元素以获得可靠的统计量，又不强迫不相关的特征通道共享同一个均值
和方差。下面我们在一批 32 个张量（16 通道，4 组）上验证：每个 `(样本, 组)` 切片
都被标准化到零均值和单位方差，并且只归一化第一个样本得到的结果与在完整批量中归
一化它得到的结果完全相同。

```{.python .input #batch-norm-group-normalization}
%%tab mxnet
X = mnp.random.normal(size=(32, 16, 8, 8))
gn = nn.GroupNorm(num_groups=4)  # 4 groups of 4 channels each
gn.initialize()
Y = gn(X)
G = Y.reshape(32, 4, -1)  # Collect each (example, group) pair's numbers
(mnp.abs(G.mean(axis=2)).max(), G.var(axis=2).mean(),
 mnp.abs(gn(X[:1]) - Y[:1]).max())
```

```{.python .input #batch-norm-group-normalization}
%%tab pytorch
X = torch.randn(32, 16, 8, 8)
gn = nn.GroupNorm(4, 16).requires_grad_(False)  # 4 groups of 4 channels
Y = gn(X)
G = Y.reshape(32, 4, -1)  # Collect each (example, group) pair's numbers
(G.mean(dim=2).abs().max(), G.var(dim=2, unbiased=False).mean(),
 (gn(X[:1]) - Y[:1]).abs().max())
```

```{.python .input #batch-norm-group-normalization}
%%tab tensorflow
X = tf.random.normal((32, 8, 8, 16))  # Channels last, as Keras expects
gn = tf.keras.layers.GroupNormalization(groups=4, epsilon=1e-5)
Y = gn(X)
# Collect each (example, group) pair's numbers
G = tf.reshape(tf.transpose(Y, (0, 3, 1, 2)), (32, 4, -1))
(tf.reduce_max(tf.abs(tf.reduce_mean(G, axis=2))),
 tf.reduce_mean(tf.math.reduce_variance(G, axis=2)),
 tf.reduce_max(tf.abs(gn(X[:1]) - Y[:1])))
```

```{.python .input #batch-norm-group-normalization}
%%tab jax
X = jax.random.normal(d2l.get_key(), (32, 8, 8, 16))  # Channels last
gn = nnx.GroupNorm(16, num_groups=4, epsilon=1e-5,
                   rngs=nnx.Rngs(d2l.get_key()))
Y = gn(X)
# Collect each (example, group) pair's numbers
G = jnp.transpose(Y, (0, 3, 1, 2)).reshape(32, 4, -1)
(jnp.abs(G.mean(axis=2)).max(), G.var(axis=2).mean(),
 jnp.abs(gn(X[:1]) - Y[:1]).max())
```

正如所料，每个组都达到了舍入误差范围内的零均值和单位方差，并且第一个样本的输出
严格独立于批量的其余部分。这种独立性是否带来精度上的代价？在大批量下，代价微乎
其微：在 ImageNet 上使用 ResNet-50、每 GPU 32 张图像时，:citet:`wu2018groupnorm`
报告批归一化的 top-1 错误率为 23.6%，组归一化为 24.1%。然而当每 GPU 只有 2 张图
像时，批归一化的错误率飙升至 34.7%，而组归一化稳定在 24.1%——这使组归一化成为
以小批量训练的检测和分割模型的标准选择。

### 无归一化网络

激活值归一化并不是让深度卷积网络中信号尺度保持良好的唯一方法。*无归一化网络*
（NFNets）:cite:`brock2021nfnet` 在不使用任何归一化层的情况下，把深层的
ResNet 风格架构训练到了（仅在 ImageNet 上训练的模型中的）最先进 ImageNet 精度。
NFNets 不归一化激活值，而是直接标准化每个卷积核的权重，在整个训练过程中保持初
始化（:numref:`subsec_he_init`）只在第零步建立起来的方差平衡，并配以相对于每个
权重张量范数的自适应梯度裁剪。虽然我们不会在这里实现 NFNets，但它们的成功提供了
富有启发性的证据：当信号尺度通过权重而不是激活值来控制时，深度卷积网络同样训练
良好——这有力地支持了这样一种观点，即尺度控制才是归一化层的核心职责。

## Summary

批归一化使用当前小批量的均值和方差，对全连接层的每个特征或卷积层的每个通道进行
标准化，然后施加可学习的缩放和平移。通过让前向信号和反向梯度保持恰当的尺度，并
使归一化层对权重范数保持不变，它让 LeNet 在从 0.03 到 10 的峰值学习率范围内（
300 倍的区间，而没有它时只有 3 倍）都能平滑训练，尽管对其深层网络收益的完整理论
解释仍未有定论。在推断阶段，批归一化切换到训练统计量的冻结指数滑动平均。由于样
本间的耦合在极小批量下会失效，层归一化和组归一化严格在每个样本内部计算统计量，
同时消除了批量大小敏感性和训练--测试模式的分裂。在下一节中，我们将把批归一化与
残差连接结合起来，把网络深度推过一百层。

## Exercises

1. **批归一化之前的偏置。** `BNLeNet` 构建它的四个归一化层时不带偏置。从
    :eqref:`eq_batchnorm` 出发证明：在批归一化之前加入偏置 $\mathbf{b}$ 既不改变
    训练模式的输出，也不改变权重梯度，并且 $\partial L / \partial \mathbf{b} =
    \mathbf{0}$。这样的偏置在预测模式下会怎样？

1. [code] **学习率上限。** 在本节的扫描中，`BNLeNet` 在直到 10 的每个峰值学习率
   下都训练顺利。
    1. 把 `BNLeNet` 的扫描扩展到峰值学习率 30、100 和 300。训练在何处崩溃？
    1. 输出线性层是唯一没有紧跟批归一化的权重层。通过把输出层的学习率固定为 0.1，
       同时把归一化层的峰值学习率扫过 30、100 和 300，检验是否是它设定了上限。
    1. 把 `CosineLeNet` 和 `BNLeNet` 中的 sigmoid 换成 ReLU（使用 He 初始化），
       重复学习率扫描。未归一化网络的可用区间如何变化，为什么？

1. [code] **滑动平均与重新计算的统计量。** :eqref:`eq_bn_running` 中的衰减率
   $\rho$ 决定了滑动统计量平均最近多少个小批量。
    1. 对 $\rho = 0.9$ 和 $\rho = 0.99$，一个历史小批量在滑动均值中的权重经过多
       少步会降到最新小批量权重的 1% 以下？把两个时间尺度与一个 Fashion-MNIST
       epoch 的 469 步作比较。
    1. 以恒定学习率 0.1 训练 `BNLeNet` 10 个 epoch
       （`d2l.Classifier.configure_optimizers`）。每个 epoch 后，对模型评估两
       次：一次在预测模式下使用滑动平均，一次在权重冻结的情况下、在 100 个训练
       小批量上重新计算新鲜统计量之后。把两条验证曲线与余弦调度曲线画在一起，并
       解释它们之间的差距。

1. [code] **小批量耦合。** 由于批归一化会在小批量内的样本之间产生耦合，用三种方
   式在验证集上评估一个训练好的 `BNLeNet`（先测预测模式，以免训练模式的批覆盖滑
   动统计量）：(i) 预测模式；(ii) 验证批量为 128 的训练模式；(iii) 验证批量为 2
   （或 1）的训练模式。解释三种得到的精度。

1. [code] **小批量训练：BatchNorm 对 GroupNorm/LayerNorm。** ● 构建 `BNLeNet`
   的一个变体：在两个卷积层之后用组归一化（2 组）替换 `BatchNorm`，在两个隐藏全
   连接层之后用层归一化（:numref:`subsec_layer-normalization-in-bn`）。在批量为
   4 和批量为 128 下分别把 `BNLeNet` 和这个变体训练 2 个 epoch。当批量从 128 降
   到 4 时，每个模型的验证精度如何变化，为什么？

1. [code] **批归一化的反向传播。** ● 因为 :eqref:`eq_batchnorm` 中的
   $\hat{\mu}_\mathcal{B}$ 和 $\hat{\sigma}^2_\mathcal{B}$ 依赖于小批量的每个元
   素，批归一化的反向传播把全部 $m$ 个样本耦合在一起。
    1. 手工推导一维批归一化层中标量损失 $L$ 关于每个输入 $x_i$ 的梯度
       $\partial L / \partial x_i$，并从公式中证明
       $\sum_{i=1}^m \partial L / \partial x_i = 0$ 恒成立。
    1. 实现你的反向传播公式，并验证它与自动微分在机器精度内一致。

:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/83)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/84)
:end_tab:

:begin_tab:`tensorflow`
[Discussions](https://d2l.discourse.group/t/330)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/18005)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §7.3]{.kicker}

Normalization Layers<br>**小批量标准化 · 尺度不变性与自稳定学习率 · 训练与评估模式 · LayerNorm 与 GroupNorm**
:::
:::

::: {.slide title="为什么未归一化网络的学习率很脆弱"}
[动机与尺度漂移]{.kicker}

::: {.cols .vc}
::: {.col}
- **Sigmoid 与 ReLU 的尺度漂移：** LeNet 在 $\eta = 0.1$ 时停滞（约 $60\%$），只在狭窄的 $3\times$ 区间（$\eta_0 \in [1, 3]$）内能训练；NiN 和 GoogLeNet 在 $\eta_0 = 0.1$ 时发散。
- **初始化只在第零步成立：** 一旦梯度步开始更新权重，各层的激活和梯度尺度就会漂移分离，除非主动归一化。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-unnormalized-scale-drift
:::
:::
:::

::: {.slide title="批归一化：在小批量上标准化"}
[数学表述]{.kicker}

::: {.cols .vc}
::: {.col}
$$\textrm{BN}(x_i) = \gamma \, \frac{x_i - \hat{\mu}_\mathcal{B}}{\sqrt{\hat{\sigma}^2_\mathcal{B} + \epsilon}} + \beta$$

- **小批量矩：** $\hat{\mu}_\mathcal{B} = \frac{1}{m}\sum_{i=1}^m x_i$ 与 $\hat{\sigma}^2_\mathcal{B} = \frac{1}{m}\sum_{i=1}^m (x_i - \hat{\mu}_\mathcal{B})^2$（$\epsilon = 10^{-5}$）。
- **仿射还原（$\gamma, \beta$）：** 逐特征的可学习缩放（初始 $1$）和平移（初始 $0$）保持表达能力。
:::

::: {.col .fig}
@fig:ch07-mcnn-bn-forward-pipeline
:::
:::
:::

::: {.slide title="具体的标准化与为什么 BN 前的偏置会消失"}
[对仿射偏移的不变性]{.kicker}

::: {.cols .vc}
::: {.col}
- **平移与缩放不变性：** $(2, 4, 6, 8)$、$(20, 40, 60, 80)$ 和 $(102, 104, 106, 108)$ 都标准化为 $(-1.34, -0.45, 0.45, 1.34)$。
- **为什么在 BN 前设 `bias=False`：** 在 $x_i = \mathbf{w}^\top \mathbf{h}_i + b$ 中，偏置 $b$ 把 $\hat{\mu}_\mathcal{B}$ 平移 $+b$，并在 $x_i - \hat{\mu}_\mathcal{B}$ 中完全抵消（$\partial L / \partial b = 0$）。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-bn-bias-cancellation
:::
:::
:::

::: {.slide title="尺度不变性与自稳定学习率"}
[优化理论]{.kicker}

::: {.cols .vc}
::: {.col}
$$\textrm{BN}(a\mathbf{w}^\top \mathbf{h}_i) = \textrm{BN}(\mathbf{w}^\top \mathbf{h}_i) \implies \nabla_{\mathbf{w}} L(a\mathbf{w}) = \frac{1}{a} \nabla_{\mathbf{w}} L(\mathbf{w})$$

- **正交梯度（$\mathbf{w}^\top \mathbf{g} = 0$）：** 由勾股定理，$\|\mathbf{w} - \eta \mathbf{g}\|^2 = \|\mathbf{w}\|^2 + \eta^2 \|\mathbf{g}\|^2$。
- **自稳定学习率：** 大的 $\eta$ 增大 $\|\mathbf{w}\|$，后者自动按 $1/\|\mathbf{w}\|$ 阻尼后续梯度。
:::

::: {.col .fig}
@fig:ch07-mcnn-bn-orthogonal-gradient
:::
:::
:::

::: {.slide title="全连接层与卷积层中的批归一化"}
[空间等变性]{.kicker}

::: {.cols .vc}
::: {.col}
- **全连接层（$m \times d$）：** 沿轴 `0` 汇集（每个特征 $m$ 个样本，形状 $1 \times d$）。
- **卷积层（$m$ 个样本、$c$ 个通道、$p \times q$ 个像素）：** 沿批量和两个空间轴汇集（每通道 $m \cdot p \cdot q$ 个值，每通道一份统计量），以保持空间平移等变性（LeNet Conv1 中每通道 $100{,}352$ 个值）。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-bn-dense-vs-conv
:::
:::
:::

::: {.slide title="训练模式对比预测模式与滑动平均"}
[两种执行模式]{.kicker}

::: {.cols .vc}
::: {.col}
$$\hat{\mu} \leftarrow \rho\,\hat{\mu} + (1 - \rho)\,\hat{\mu}_\mathcal{B}, \qquad \hat{\sigma}^2 \leftarrow \rho\,\hat{\sigma}^2 + (1 - \rho)\,\hat{\sigma}^2_\mathcal{B}$$

- **训练对比评估：** 训练使用实时的批量统计量 $(\hat{\mu}_\mathcal{B}, \hat{\sigma}^2_\mathcal{B})$ 并更新滑动缓冲区；评估冻结 $(\hat{\mu}, \hat{\sigma}^2)$，以便在 $N=1$ 时进行确定性打分。
- **陷阱：** 各框架的 BatchNorm 层都把这个混合权重叫 `momentum`，但有的定义为 $1-\rho$（如 $0.1$），有的定义为 $\rho$（如 $0.9$），因此凡默认值不同处我们都显式传值。
:::

::: {.col .fig}
@fig:ch07-mcnn-bn-train-vs-eval-mode
:::
:::
:::

::: {.slide title="从零实现批归一化"}
[从零实现]{.kicker}

我们的 `batch_norm` 函数按 `training` 分支：全连接层沿轴 `0` 汇集，卷积层沿轴 `(0, 2, 3)`（channels-last 时为 `(0, 1, 2)`）汇集：

@batch-norm-implementation-from-scratch-1
:::

::: {.slide title="实现带状态的 BatchNorm 层"}
[可训练参数对比滑动缓冲区]{.kicker}

`BatchNorm` 把可学习的 `gamma`、`beta` 与滑动缓冲区 `moving_mean`、`moving_var` 分开：

@batch-norm-implementation-from-scratch-2
:::

::: {.slide title="与框架内置层的数值对比验证"}
[数值验证]{.kicker}

::: {.cols .vc}
::: {.col}
@batch-norm-implementation-from-scratch-3
:::

::: {.col .fig}
@fig:ch07-mcnn-bn-distribution-shift
:::
:::
:::

::: {.slide title="给 LeNet 添加批归一化（BNLeNet）"}
[简洁实现]{.kicker}

在 LeNet 的四个隐藏 sigmoid 之前加入 BatchNorm，只给 $61{,}706$ 个参数增加 $226$ 个：

@batch-norm-concise-implementation-1
:::

::: {.slide title="为什么余弦衰减能稳定滑动统计量"}
[调度与滑动统计量的互动]{.kicker}

在峰值学习率 $\eta_0 = 0.1$ 下对 `CosineLeNet` 和 `BNLeNet` 进行 10 个 epoch 的对比，既展示了更快的收敛，也说明了学习率衰减为何对批归一化至关重要：

::: {.cols .vc}
::: {.col}
- **在 $\eta_0 = 0.1$ 下立即收敛：** 朴素的 LeNet 停留在随机水平（10%）数个 epoch，最终约 $\approx 60\%$；而 `BNLeNet` 在第 1 个 epoch 就越过 $70\%$，并达到 **$\approx 88\%$**。
- **消除滑动统计量滞后：** 在恒定 $\eta = 0.1$ 下，权重持续跳动而滑动平均落后约 10 步，导致验证精度骤降 10 个百分点。让 $\eta_t \to 0$ 退火使权重安定下来，$(\hat{\mu}, \hat{\sigma}^2)$ 便锁定到最终网络上。
:::

::: {.col .fig}
@!batch-norm-lenet-with-batch-normalization-5
:::
:::
:::

::: {.slide title="300 倍的可用学习率区间"}
[经验性的尺度不变性]{.kicker}

在 10 个 epoch 上扫描峰值学习率 $\eta_0 \in \{0.03, 0.1, 0.3, 1, 3, 10\}$，证实了自稳定尺度不变性的预测：

::: {.cols .vc}
::: {.col}
- **未归一化的 LeNet（$3\times$ 区间）：** 只在 $\eta_0 \in [1, 3]$ 附近的狭窄窗口内成功（$84\text{--}87\%$）；低于 $1$ 时梯度太弱，在 $10$ 时训练变得不稳定或停在随机水平。
- **归一化的 `BNLeNet`（$300\times$ 区间）：** 在 $0.03$ 到 $10$ 的**每一个**峰值学习率下都超过 $\approx 85\%$，在 $\eta_0 \ge 1$ 时达到 $\approx 91\%$（更高学习率下受限仅因为最终的线性输出层未归一化）。
:::

::: {.col .fig}
@!batch-norm-lenet-with-batch-normalization-7
:::
:::
:::

::: {.slide title="批量统计量失效时：小批量与序列"}
[小批量耦合的局限]{.kicker}

::: {.cols .vc}
::: {.col}
- **微型批量坍塌（$m \le 2$）：** 在全连接层 $m=1$ 时，$x_1 = \hat{\mu}_\mathcal{B}$ $\implies$ $\textrm{BN}(x_1) \equiv \beta$（零梯度）。在 ImageNet 上每 GPU 2 张图像时，BN ResNet-50 的错误率从 $23.6\%$ 飙升至 **$34.7\%$**。
- **训练--测试漂移与序列：** 跨域微调期间滑动统计量会漂移，而因果自回归序列无法跨 token 或跨样本汇集。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-bn-small-batch-collapse
:::
:::
:::

::: {.slide title="层归一化、组归一化与实例归一化"}
[单样本归一化器]{.kicker}

每个替代的归一化器都应用完全相同的公式 $\gamma (x - \hat{\mu})/\sqrt{\hat{\sigma}^2 + \epsilon} + \beta$，但*严格在每个单独样本内部*计算 $(\hat{\mu}, \hat{\sigma}^2)$（不沿 $N$ 轴汇集）：

::: {.cols .vc}
::: {.col}
- **层归一化（LN）：** 在一个样本内部跨所有通道/特征归一化（在 Transformer 和 ConvNeXt 中，是在每个单独的 token 或像素位置上跨 $C$ 个通道归一化）。
- **组归一化（GN）：** 把 $C$ 个通道分成 $G$ 组（通常 $G=32$），对每个样本在 $(C/G) \times H \times W$ 上汇集。
- **实例归一化（IN）：** $G = C$ 的极限，对每个单独的 $(N, C)$ 空间图在 $H \times W$ 上归一化。
:::

::: {.col .fig}
![](../img/arch-norm-axes.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="组归一化在每 GPU 2 张图像时保持稳定"}
[与批量大小无关]{.kicker}

在代码中和 ImageNet 上验证 `GroupNorm`，可以说明为什么单样本归一化器不需要滑动平均，且在小批量下从不退化：

::: {.cols .vc}
::: {.col}
- **严格的单样本不变性：** 计算 `gn(X[:1])` 得到的张量与 `gn(X)[:1]` 完全相同（零训练/评估分裂）。
- **ResNet-50 ImageNet top-1 错误率（Wu & He, 2018）：**
  - **32 张/GPU 时：** BatchNorm $23.6\%$ 对 GroupNorm $24.1\%$（BN 的小批量噪声带来 $0.5\%$ 的优势）。
  - **2 张/GPU 时：** BatchNorm 飙升至 **$34.7\%$**，而 GroupNorm 保持 **$24.1\%$** 不变。
:::

::: {.col .fig}
@batch-norm-group-normalization
:::
:::
:::

::: {.slide title="无归一化网络与直接权重缩放"}
[替代的尺度控制]{.kicker}

::: {.cols .vc}
::: {.col}
$$\hat{W}_{o,i,k} = \gamma \cdot \frac{W_{o,i,k} - \mu_{W_o}}{\sqrt{N_{\text{in}}}\,\sigma_{W_o} + \epsilon}$$

- **NFNets（Brock 等，2021）：** 直接标准化滤波器权重，并应用自适应梯度裁剪（$\|\mathbf{G}_l\|_F / \|\mathbf{W}_l\|_F \le \lambda$）。
- **要点：** 证实了在深度上保持信号尺度才是归一化的核心职责。
:::

::: {.col .fig}
@fig:ch07-mcnn-nfnet-weight-std
:::
:::
:::

::: {.slide title="概念检验：归一化轴、缓冲区与评估 bug"}
[概念检验]{.kicker}

解出这三个具体的归一化问题：

1. **每个均值聚合的元素数：** 某卷积层有 $N = 16$ 个样本、$C = 64$ 个通道、$H \times W = 32 \times 32$ 个空间位置。在 (a) 2D 批归一化、(b) 组归一化（$G = 16$）、(c) 逐像素的通道层归一化（如 ConvNeXt）中，计算单个均值 $\hat{\mu}$ 各要平均多少个标量激活？
2. **可训练参数对比缓冲区：** 一个 64 通道的 2D 批归一化层增加多少个可训练参数和多少个不可训练的滑动缓冲区？
3. **$N=1$ 时的训练模式：** 如果不小心以批量 $N=1$ 在训练模式下评估一个 1D 批归一化的全连接网络，会发生什么？

::: {.d2l-note .fragment .fade-up}
**Answers:**

1. **(a) BatchNorm：** 沿 $(N, H, W)$ 汇集 $\implies 16 \cdot 32 \cdot 32 = 16{,}384$ 个元素。**(b) GroupNorm($G=16$)：** 沿 $(C/G, H, W) = (4, 32, 32)$ 汇集 $\implies 4{,}096$ 个元素。**(c) 逐像素 LayerNorm：** 沿 $C$ 汇集 $\implies 64$ 个元素。
2. **128 个可训练参数**（$\gamma, \beta \in \mathbb{R}^{64}$）和 **128 个不可训练缓冲区**（`moving_mean`、`moving_var` $\in \mathbb{R}^{64}$）。
3. 每个特征都等于其自身的均值（$x_1 - \hat{\mu}_\mathcal{B} = 0$），因此无论输入图像如何，每个归一化层都输出常数 $\beta$（或抛出框架的 `ValueError`）。
:::
:::

::: {.slide title="Summary: Key Takeaways on Normalization Layers"}
[Summary]{.kicker}

::: {.cols .vc}
::: {.col}
- **BatchNorm (BN):** Pools $(N, H, W)$ per channel $C$; uses running stats $(\hat{\mu}, \hat{\sigma}^2)$ at eval and folds into conv weights ($N \ge 16$).
- **GroupNorm (GN, $G=32$):** Pools $(C/G, H, W)$ per example $N$; batch-size independent for detection/segmentation ($N=1\text{--}2$).
- **Per-Pixel LN & InstanceNorm:** LN pools $(C,)$ per token/pixel (ViT, ConvNeXt); IN pools $(H, W)$ per channel (style transfer).
:::

::: {.col .fig .big}
@fig:ch07-mcnn-normalizer-decision-tree
:::
:::
:::
