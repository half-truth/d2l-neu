```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 自定义层与函数
:label:`sec_custom_layer`

深度学习框架的内置库覆盖的是大家昨天就需要的主流层：线性投影、激活函数、dropout。然而研究比发布周期更快，一个新提出的层可能要过好几年才进入官方库。*RMSNorm* 就是一个例子——一种把每个激活向量重缩放到单位均方根量级的归一化层：它发表于 2019 年 :cite:`Zhang.Sennrich.2019`，却花了多年才进入标准层库。在那之前，每个想要 RMSNorm 的代码库要么手工实现，要么引入第三方版本。要表现得像一等公民的内建层，我们写的任何自定义层都必须无缝接入框架：其参数必须到达优化器，其状态必须序列化进检查点并迁移到 GPU 上，它必须能插进顺序容器与自定义容器、与内建层并肩。

有时障碍根本不在前向运算，而在它的导数。为把 80 亿参数的模型（:numref:`sec_model_construction`）塞进紧张的内存，实践者常把权重量化到 4 位整数，把存储砍到 4 GB（16 位浮点的四分之一）。量化一个已完成的模型不需要梯度；而*训练*时在前向传播中使用量化权重就需要梯度了——这时舍入成了拦路虎：它几乎处处导数为零，于是任何在前向传播中被量化的权重都收到零梯度、停止学习。

本节构建这两类扩展。由于框架的每个操作（优化、检查点、设备迁移）都遍历模块树中已注册的状态（:numref:`sec_model_construction`），只要子类化基类模块并注册我们的张量，自定义层就能自动参与其中。我们依次做四个具体例子：一个无状态层、带可学习参数的 `RMSNorm`、一个持有固定不可训练缓冲的随机特征层，以及一个让梯度穿过舍入的自定义反向传播（*直通估计器*）。

```{.python .input #custom-layers-custom-layers-and-functions}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #custom-layers-custom-layers-and-functions}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #custom-layers-custom-layers-and-functions}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #custom-layers-custom-layers-and-functions}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #custom-layers-custom-layers-and-functions-1}
%%tab mxnet
import os
import tempfile
```

```{.python .input #custom-layers-custom-layers-and-functions-1}
%%tab jax
from flax import serialization
from jax.test_util import check_grads
```

## 无参数的层

我们从最简单的自定义层开始：完全不持有状态的层。`CenteredLayer` 从输入张量中减去全局均值。构建它只需子类化框架的基类模块并实现前向传播。

```{.python .input #custom-layers-layers-without-parameters-1}
%%tab mxnet
class CenteredLayer(nn.Block):
    def __init__(self):
        super().__init__()

    def forward(self, X):
        return X - X.mean()
```

```{.python .input #custom-layers-layers-without-parameters-1}
%%tab pytorch
class CenteredLayer(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, X):
        return X - X.mean()
```

```{.python .input #custom-layers-layers-without-parameters-1}
%%tab tensorflow
class CenteredLayer(tf.keras.layers.Layer):
    def __init__(self):
        super().__init__()

    def call(self, X):
        return X - tf.reduce_mean(X)
```

```{.python .input #custom-layers-layers-without-parameters-1}
%%tab jax
class CenteredLayer(nnx.Module):
    def __call__(self, X):
        return X - X.mean()
```

向量 `[1, 2, 3, 4, 5]` 的均值为 3，因此 `CenteredLayer` 把它平移到 $-2$ 到 $2$：

```{.python .input #custom-layers-layers-without-parameters-2}
%%tab mxnet
layer = CenteredLayer()
layer(mnp.array([1.0, 2, 3, 4, 5]))
```

```{.python .input #custom-layers-layers-without-parameters-2}
%%tab pytorch
layer = CenteredLayer()
layer(torch.tensor([1.0, 2, 3, 4, 5]))
```

```{.python .input #custom-layers-layers-without-parameters-2}
%%tab tensorflow
layer = CenteredLayer()
layer(tf.constant([1.0, 2, 3, 4, 5]))
```

```{.python .input #custom-layers-layers-without-parameters-2}
%%tab jax
layer = CenteredLayer()
layer(jnp.array([1.0, 2, 3, 4, 5]))
```

由于 `CenteredLayer` 与内建层共享完全相同的模块接口，我们可以把它直接放进顺序容器、接在线性层之后来居中其输出。所得均值应消失；在浮点算术里，看到 $10^{-8}$ 或更小的微小残差属于正常的舍入误差，而非 bug。

:begin_tab:`mxnet`
与我们相邻的 `Dense` 层有参数，因此容器在首次调用前需要 `initialize()`。
:end_tab:

:begin_tab:`jax`
NNX 在构造器中创建 `Linear` 的参数，因此我们在那里给出两个宽度。
:end_tab:

```{.python .input #custom-layers-layers-without-parameters-3}
%%tab mxnet
net = nn.Sequential()
net.add(nn.Dense(128, in_units=8), CenteredLayer())
net.initialize()
Y = net(mnp.random.uniform(size=(4, 8)))
Y.mean()
```

```{.python .input #custom-layers-layers-without-parameters-3}
%%tab pytorch
net = nn.Sequential(nn.Linear(8, 128), CenteredLayer())
Y = net(torch.rand(4, 8))
Y.mean()
```

```{.python .input #custom-layers-layers-without-parameters-3}
%%tab tensorflow
net = tf.keras.Sequential([tf.keras.layers.Dense(128), CenteredLayer()])
Y = net(tf.random.uniform((4, 8)))
tf.reduce_mean(Y)
```

```{.python .input #custom-layers-layers-without-parameters-3}
%%tab jax
net = nnx.Sequential(nnx.Linear(8, 128, rngs=nnx.Rngs(d2l.get_key())),
                     CenteredLayer())
Y = net(jax.random.uniform(d2l.get_key(), (4, 8)))
Y.mean()
```

## 带参数的层

:numref:`sec_numerical_stability` 中我们看到，激活的尺度会随深度漂移，取决于各层的权重。*归一化层*消除这种敏感性：把每个激活向量重缩放到受控的量级，并把调节它的工作交给网络学习的一个尺度参数。从 :numref:`sec_batch_norm` 开始我们深入这一家族；这里实现其中最干净的成员——*RMSNorm*。

### RMSNorm

给定根均方为 $\sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2}$ 的输入向量 $\mathbf{x} \in \mathbb{R}^d$，RMSNorm 把 $\mathbf{x}$ 除以其 RMS，并逐元素地乘上一个可学习的*增益*（gain）向量 $\mathbf{g} \in \mathbb{R}^d$：

$$
\textrm{RMSNorm}(\mathbf{x}) = \frac{\mathbf{x}}{\sqrt{\frac{1}{d} \sum_{i=1}^{d} x_i^2 + \epsilon}} \odot \mathbf{g}.
$$

一个小的常数 $\epsilon$（如 $10^{-6}$）防止除以零。$\mathbf{g}$ 初始化为 $\mathbf{1}$ 时，无论输入尺度如何，输出的均方根总接近 1。例如对 $\mathbf{x} = (3, 4)$，均方为 $(9 + 16)/2 = 12.5$，RMS 为 $3.536$，输出 $(0.849, 1.131)$；把输入重缩放到 $(300, 400)$ 得到完全相同的输出。几何上（:numref:`fig_bg_rmsnorm`），RMSNorm 保持 $\mathbf{x}$ 的方向、把它投影到半径 $\sqrt{d}$ 的球面上，此后 $\mathbf{g}$ 沿各坐标轴拉伸。

![二维中的 RMSNorm。左：增益为 1 时，每个输入（蓝）沿其从原点出发的射线移到半径 $\sqrt{2}$ 的圆（橙）上；同一射线上长度为 0.6 与 2.9 的两个输入落在同一点。右：增益 $\mathbf{g} = (1.5, 0.5)$ 把圆拉伸成半轴为 $1.5\sqrt{2}$ 与 $0.5\sqrt{2}$ 的椭圆。](../img/bg-rmsnorm.svg)
:label:`fig_bg_rmsnorm`

RMSNorm 是*层归一化*（layer normalization）:cite:`Ba.Kiros.Hinton.2016` 的精简版——后者还会减去每个样本的均值（类似逐行的 `CenteredLayer`）并在重缩放后加一个可学习的偏置。Zhang 与 Sennrich 证明：去掉均值中心化很少损害性能，却能削减计算；这正是包括 Llama 3 8B :cite:`Grattafiori.Dubey.Jauhri.ea.2024`（:numref:`sec_model_construction`）在内的众多现代语言模型全程采用 RMSNorm 的原因。

由于 $\mathbf{g}$ 必须被训练，该层把它注册为参数（:numref:`sec_parameters`）；实现的其余部分直接照公式来。

:begin_tab:`mxnet`
在 Gluon 中，把 `gluon.Parameter` 赋给属性即完成注册。参数以名字、形状与初始化器声明；其数组在 `initialize()` 运行时创建，前向传播用 `data(X.device)` 取输入所在设备上的副本。
:end_tab:

:begin_tab:`pytorch`
在 PyTorch 中，把包在 `nn.Parameter` 里的张量赋给属性即完成注册。
:end_tab:

:begin_tab:`tensorflow`
在 Keras 中，`add_weight` 创建并注册一个变量。我们在 `build` 方法中调用它——该方法在输入形状已知后的首次调用时运行，因此我们的层不必被告知自己的宽度。
:end_tab:

:begin_tab:`jax`
在 NNX 中，把包在 `nnx.Param` 里的数组赋给属性即成为模块的参数。
:end_tab:

```{.python .input #custom-layers-layers-with-parameters-rmsnorm-1}
%%tab mxnet
class RMSNorm(nn.Block):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.gain = gluon.Parameter('gain', shape=(d,), init=init.One())
        self.eps = eps

    def forward(self, X):
        rms = mnp.sqrt((X ** 2).mean(-1, keepdims=True) + self.eps)
        return self.gain.data(X.device) * X / rms
```

```{.python .input #custom-layers-layers-with-parameters-rmsnorm-1}
%%tab pytorch
class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.gain = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, X):
        rms = X.pow(2).mean(-1, keepdim=True).add(self.eps).sqrt()
        return self.gain * X / rms
```

```{.python .input #custom-layers-layers-with-parameters-rmsnorm-1}
%%tab tensorflow
class RMSNorm(tf.keras.layers.Layer):
    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps

    def build(self, X_shape):
        self.gain = self.add_weight(name='gain', shape=[X_shape[-1]],
                                    initializer='ones')

    def call(self, X):
        rms = tf.sqrt(
            tf.reduce_mean(X ** 2, axis=-1, keepdims=True) + self.eps)
        return self.gain * X / rms
```

```{.python .input #custom-layers-layers-with-parameters-rmsnorm-1}
%%tab jax
class RMSNorm(nnx.Module):
    def __init__(self, d, eps=1e-6):
        self.gain = nnx.Param(jnp.ones(d))
        self.eps = eps

    def __call__(self, X):
        rms = jnp.sqrt((X ** 2).mean(-1, keepdims=True) + self.eps)
        return self.gain * X / rms
```

我们在 $(3, 4)$ 与重缩放 100 倍的向量 $(300, 400)$ 上测试 `RMSNorm`；两行都应映射到 $(0.849, 1.131)$：

```{.python .input #custom-layers-layers-with-parameters-rmsnorm-2}
%%tab mxnet
norm = RMSNorm(2)
norm.initialize()
norm(mnp.array([[3.0, 4.0], [300.0, 400.0]]))
```

```{.python .input #custom-layers-layers-with-parameters-rmsnorm-2}
%%tab pytorch
norm = RMSNorm(2)
norm(torch.tensor([[3.0, 4.0], [300.0, 400.0]]))
```

```{.python .input #custom-layers-layers-with-parameters-rmsnorm-2}
%%tab tensorflow
norm = RMSNorm()
norm(tf.constant([[3.0, 4.0], [300.0, 400.0]]))
```

```{.python .input #custom-layers-layers-with-parameters-rmsnorm-2}
%%tab jax
norm = RMSNorm(2)
norm(jnp.array([[3.0, 4.0], [300.0, 400.0]]))
```

### 注册

为什么要把 RMSNorm 包进模块子类，而不是用一个独立的增益张量调用普通函数？因为模块注册自动赋予我们的自定义层内建层的全部四种能力：优化器的参数发现、容器内的可组合性、检查点序列化与设备迁移（:numref:`sec_model_construction`、:numref:`sec_parameters`）。我们端到端地验证：把 `RMSNorm` 夹在两个线性层之间，走一步梯度让增益离开全 1，再把完整状态复制进一个新建的克隆，此后两个模型应产生完全相同的输出（:numref:`sec_read_write` 把这一点扩展到磁盘检查点）。

```{.python .input #custom-layers-the-composability-guarantee-3}
%%tab mxnet
net = nn.Sequential()
net.add(nn.Dense(8, in_units=20), RMSNorm(8), nn.Dense(2, in_units=8))
net.initialize()
X = mnp.random.randn(4, 20)
trainer = gluon.Trainer(net.collect_params(), 'sgd', {'learning_rate': 0.1})
with autograd.record():
    loss = (net(X) ** 2).sum()
loss.backward()
trainer.step(1)
with tempfile.TemporaryDirectory() as tmp:
    path = os.path.join(tmp, 'net.params')
    net.save_parameters(path)
    clone = nn.Sequential()
    clone.add(nn.Dense(8, in_units=20), RMSNorm(8), nn.Dense(2, in_units=8))
    clone.load_parameters(path)
net[1].gain.data(), bool((net(X) == clone(X)).all())
```

```{.python .input #custom-layers-the-composability-guarantee-3}
%%tab pytorch
net = nn.Sequential(nn.Linear(20, 8), RMSNorm(8), nn.Linear(8, 2))
X = torch.randn(4, 20)
optimizer = torch.optim.SGD(net.parameters(), lr=0.1)
net(X).pow(2).sum().backward()
optimizer.step()
clone = nn.Sequential(nn.Linear(20, 8), RMSNorm(8), nn.Linear(8, 2))
clone.load_state_dict(net.state_dict())
net[1].gain.data, torch.equal(net(X), clone(X))
```

```{.python .input #custom-layers-the-composability-guarantee-3}
%%tab tensorflow
net = tf.keras.Sequential([tf.keras.layers.Dense(8), RMSNorm(),
                           tf.keras.layers.Dense(2)])
X = tf.random.normal((4, 20))
with tf.GradientTape() as tape:
    loss = tf.reduce_sum(net(X) ** 2)
grads = tape.gradient(loss, net.trainable_variables)
tf.keras.optimizers.SGD(0.1).apply_gradients(
    zip(grads, net.trainable_variables))
clone = tf.keras.Sequential([tf.keras.layers.Dense(8), RMSNorm(),
                             tf.keras.layers.Dense(2)])
clone(X)  # A first call builds the clone so its weights exist
clone.set_weights(net.get_weights())
net.layers[1].gain.numpy(), bool(tf.reduce_all(net(X) == clone(X)))
```

```{.python .input #custom-layers-the-composability-guarantee-3}
%%tab jax
rngs = nnx.Rngs(d2l.get_key())
net = nnx.Sequential(nnx.Linear(20, 8, rngs=rngs), RMSNorm(8),
                     nnx.Linear(8, 2, rngs=rngs))
X = jax.random.normal(d2l.get_key(), (4, 20))
optimizer = nnx.Optimizer(net, optax.sgd(0.1), wrt=nnx.Param)
optimizer.update(net, nnx.grad(lambda net: (net(X) ** 2).sum())(net))
raw = serialization.to_bytes(nnx.to_pure_dict(nnx.state(net)))
clone = nnx.Sequential(nnx.Linear(20, 8, rngs=rngs), RMSNorm(8),
                       nnx.Linear(8, 2, rngs=rngs))
state = nnx.state(clone)
nnx.replace_by_pure_dict(
    state, serialization.from_bytes(nnx.to_pure_dict(state), raw))
nnx.update(clone, state)
net.layers[1].gain[...], bool(jnp.array_equal(net(X), clone(X)))
```

不出所料，增益更新离开了全 1，克隆与训练后的模型逐位一致——而 `RMSNorm` 内部除注册 `self.gain` 外没有任何样板代码。

### 与框架实现的比较

通过集成检查证明的是我们的层正确接入了框架，而不是它的数学没有 bug。只要某个库提供了原生的等价物，就用非平凡的权重对我们的自定义实现与它做对比测试，这能立即提供数值上的健全性检查。

:begin_tab:`mxnet`
Gluon 提供 `nn.LayerNorm` 但没有内置 RMSNorm，因此我们的自定义 `RMSNorm` 就是要用的实现。
:end_tab:

:begin_tab:`pytorch`
我们给自定义的 `RMSNorm` 与原生的 `nn.RMSNorm` 都设一个非平凡增益（`linspace(0.5, 1.5, 8)`），验证两者输出一致：
:end_tab:

:begin_tab:`tensorflow`
我们给自定义的 `RMSNorm` 与原生的 `tf.keras.layers.RMSNormalization` 都设一个非平凡增益（`linspace(0.5, 1.5, 8)`），验证两者输出一致：
:end_tab:

:begin_tab:`jax`
我们给自定义的 `RMSNorm` 与原生的 `nnx.RMSNorm` 都设一个非平凡增益（`linspace(0.5, 1.5, 8)`），验证两者输出一致：
:end_tab:
```{.python .input #custom-layers-checking-against-the-built-in}
%%tab pytorch
ours, native = RMSNorm(8), nn.RMSNorm(8, eps=1e-6)
with torch.no_grad():
    ours.gain.copy_(torch.linspace(0.5, 1.5, 8))
    native.weight.copy_(ours.gain)
X = torch.randn(16, 8)
torch.allclose(ours(X), native(X))
```

```{.python .input #custom-layers-checking-against-the-built-in}
%%tab tensorflow
ours, native = RMSNorm(), tf.keras.layers.RMSNormalization(epsilon=1e-6)
X = tf.random.normal((16, 8))
ours(X)  # Build both so the weights exist
native.build(X.shape)
ours.gain.assign(tf.linspace(0.5, 1.5, 8))
native.set_weights(ours.get_weights())
bool(tf.experimental.numpy.allclose(ours(X), native(X)))
```

```{.python .input #custom-layers-checking-against-the-built-in}
%%tab jax
ours = RMSNorm(8)
native = nnx.RMSNorm(8, epsilon=1e-6, rngs=nnx.Rngs(d2l.get_key()))
gain = jnp.linspace(0.5, 1.5, 8)
X = jax.random.normal(d2l.get_key(), (16, 8))
ours.gain[...] = gain
native.scale[...] = gain
bool(jnp.allclose(ours(X), native(X)))
```

只要某个内建库层符合你的规格，生产中优先用它——为了可维护性与融合内核的速度；库没有的新运算或修改，才写自定义层。

## 带固定状态的层

有些层依赖的数组既不由梯度下降学习、也不在每次调用时从头重算：它们在构造时生成一次，且必须在整个模型生命周期内保持固定。经典例子是*随机特征*层 :cite:`Rahimi.Recht.2007`：把小批量 $\mathbf{X}$ 投影过一个固定的标准正态矩阵 $\mathbf{W} \in \mathbb{R}^{d \times D}$，加上从 $[0, 2\pi]$ 均匀抽取的随机相位 $\mathbf{b} \in \mathbb{R}^D$，再逐元素施加余弦：

$$\mathbf{Z} = \sqrt{2/D}\, \cos(\mathbf{X}\mathbf{W} + \mathbf{b}).$$

$\mathbf{Z}$ 的每一行提供 $D$ 个固定的非线性特征——了不起的是，即便从不更新 $\mathbf{W}$ 与 $\mathbf{b}$，在其上放一个可训练的线性层就能逼近丰富的非线性函数。

与 `Standardizer` 的滚动统计量（:numref:`subsec_params_buffers`）一样，$\mathbf{W}$ 与 $\mathbf{b}$ 在优化期间必须保持固定，却要随模型出现在检查点中、跨设备迁移。因此我们把它们注册为缓冲：
```{.python .input #custom-layers-precomputed-state-buffers-1}
%%tab mxnet
class RandomFeatures(nn.Block):
    def __init__(self, d, num_features):
        super().__init__()
        self.W = gluon.Constant(mnp.random.normal(size=(d, num_features)))
        self.b = gluon.Constant(
            2 * math.pi * mnp.random.uniform(size=num_features))

    def forward(self, X):
        W, b = self.W.data(X.device), self.b.data(X.device)
        return math.sqrt(2 / b.shape[0]) * mnp.cos(X @ W + b)
```

```{.python .input #custom-layers-precomputed-state-buffers-1}
%%tab pytorch
class RandomFeatures(nn.Module):
    def __init__(self, d, num_features):
        super().__init__()
        self.register_buffer('W', torch.randn(d, num_features))
        self.register_buffer('b', 2 * torch.pi * torch.rand(num_features))

    def forward(self, X):
        return (2 / self.b.numel()) ** 0.5 * torch.cos(X @ self.W + self.b)
```

```{.python .input #custom-layers-precomputed-state-buffers-1}
%%tab tensorflow
class RandomFeatures(tf.keras.layers.Layer):
    def __init__(self, d, num_features):
        super().__init__()
        normal = tf.keras.initializers.RandomNormal(stddev=1.0)
        uniform = tf.keras.initializers.RandomUniform(0, 2 * math.pi)
        self.W = self.add_weight(name='W', shape=(d, num_features),
                                 initializer=normal, trainable=False)
        self.b = self.add_weight(name='b', shape=(num_features,),
                                 initializer=uniform, trainable=False)

    def call(self, X):
        return math.sqrt(2 / self.b.shape[0]) * tf.cos(X @ self.W + self.b)
```

```{.python .input #custom-layers-precomputed-state-buffers-1}
%%tab jax
class Buffer(nnx.Variable):
    pass

class RandomFeatures(nnx.Module):
    def __init__(self, d, num_features, *, rngs):
        self.W = Buffer(jax.random.normal(rngs.params(), (d, num_features)))
        self.b = Buffer(
            2 * jnp.pi * jax.random.uniform(rngs.params(), (num_features,)))

    def __call__(self, X):
        return jnp.sqrt(2 / self.b.shape[0]) * jnp.cos(X @ self.W + self.b)
```

现在让 `RandomFeatures` 干活：在 $[-2, 2]$ 上 100 个均匀分布的点上拟合 $y = \sin(3x)$，用 500 个随机特征喂给一个由 Adam 训练的线性层。由于 $\mathbf{W}$ 与 $\mathbf{b}$ 注册为缓冲而非参数，把整个模型交给优化器只会更新线性头：

```{.python .input #custom-layers-layers-with-fixed-state-1}
%%tab mxnet
x = mnp.linspace(-2, 2, 100)
X, y = x.reshape(-1, 1), mnp.sin(3 * x)

def mse(net, X, y):
    return ((net(X)[:, 0] - y) ** 2).mean()

net = nn.Sequential()
net.add(RandomFeatures(1, 500), nn.Dense(1, in_units=500))
net.initialize()
trainer = gluon.Trainer(net.collect_params(), 'adam', {'learning_rate': 0.05})
for _ in range(500):
    with autograd.record():
        loss = mse(net, X, y)
    loss.backward()
    trainer.step(1)
print(f'mean squared error {float(mse(net, X, y)):.2g}')
d2l.plot(x.asnumpy(), [y.asnumpy(), net(X)[:, 0].asnumpy()], 'x', 'y',
         legend=['sin(3x)', 'fit'], figsize=(4.5, 2.5))
```

```{.python .input #custom-layers-layers-with-fixed-state-1}
%%tab pytorch
x = torch.linspace(-2, 2, 100)
X, y = x.reshape(-1, 1), torch.sin(3 * x)

def mse(net, X, y):
    return ((net(X)[:, 0] - y) ** 2).mean()

net = nn.Sequential(RandomFeatures(1, 500), nn.Linear(500, 1))
optimizer = torch.optim.Adam(net.parameters(), lr=0.05)
for _ in range(500):
    optimizer.zero_grad()
    mse(net, X, y).backward()
    optimizer.step()
print(f'mean squared error {mse(net, X, y):.2g}')
d2l.plot(x, [y, net(X)[:, 0].detach()], 'x', 'y',
         legend=['sin(3x)', 'fit'], figsize=(4.5, 2.5))
```

```{.python .input #custom-layers-layers-with-fixed-state-1}
%%tab tensorflow
x = tf.linspace(-2.0, 2.0, 100)
X, y = tf.reshape(x, (-1, 1)), tf.sin(3 * x)

def mse(net, X, y):
    return tf.reduce_mean((net(X)[:, 0] - y) ** 2)

net = tf.keras.Sequential([RandomFeatures(1, 500), tf.keras.layers.Dense(1)])
optimizer = tf.keras.optimizers.Adam(0.05)
for _ in range(500):
    with tf.GradientTape() as tape:
        loss = mse(net, X, y)
    grads = tape.gradient(loss, net.trainable_variables)
    optimizer.apply_gradients(zip(grads, net.trainable_variables))
print(f'mean squared error {float(mse(net, X, y)):.2g}')
d2l.plot(x, [y, net(X)[:, 0]], 'x', 'y',
         legend=['sin(3x)', 'fit'], figsize=(4.5, 2.5))
```

```{.python .input #custom-layers-layers-with-fixed-state-1}
%%tab jax
x = jnp.linspace(-2, 2, 100)
X, y = x.reshape(-1, 1), jnp.sin(3 * x)

def mse(net, X, y):
    return ((net(X)[:, 0] - y) ** 2).mean()

@nnx.jit
def train_step(net, optimizer, X, y):
    optimizer.update(net, nnx.grad(mse)(net, X, y))

rngs = nnx.Rngs(d2l.get_key())
net = nnx.Sequential(RandomFeatures(1, 500, rngs=rngs),
                     nnx.Linear(500, 1, rngs=rngs))
optimizer = nnx.Optimizer(net, optax.adam(0.05), wrt=nnx.Param)
for _ in range(500):
    train_step(net, optimizer, X, y)
print(f'mean squared error {mse(net, X, y):.2g}')
d2l.plot(x, [y, net(X)[:, 0]], 'x', 'y',
         legend=['sin(3x)', 'fit'], figsize=(4.5, 2.5))
```

学到的组合紧贴 $\sin(3x)$，把均方误差压到 0.01 以下（常数零基线为 0.5）。

现在看如果检查点只保存训练过的线性头会发生什么：新实例化的模型抽取完全不同的 $\mathbf{W}$ 与 $\mathbf{b}$，喂给线性层的将是它从未见过的特征。下面比较只恢复线性头与恢复完整状态（含缓冲）两种做法：

```{.python .input #custom-layers-precomputed-state-buffers-2}
%%tab mxnet
fresh = nn.Sequential()
fresh.add(RandomFeatures(1, 500), nn.Dense(1, in_units=500))
fresh.initialize()
with tempfile.TemporaryDirectory() as tmp:
    net[1].save_parameters(os.path.join(tmp, 'linear.params'))
    net.save_parameters(os.path.join(tmp, 'net.params'))
    fresh[1].load_parameters(os.path.join(tmp, 'linear.params'))
    print(f'linear layer only: mean squared error '
          f'{float(mse(fresh, X, y)):.2g}')
    fresh.load_parameters(os.path.join(tmp, 'net.params'))
    print(f'full state:        mean squared error '
          f'{float(mse(fresh, X, y)):.2g}')
```

```{.python .input #custom-layers-precomputed-state-buffers-2}
%%tab pytorch
fresh = nn.Sequential(RandomFeatures(1, 500), nn.Linear(500, 1))
fresh[1].load_state_dict(net[1].state_dict())
print(f'linear layer only: mean squared error {mse(fresh, X, y):.2g}')
fresh.load_state_dict(net.state_dict())
print(f'full state:        mean squared error {mse(fresh, X, y):.2g}')
```

```{.python .input #custom-layers-precomputed-state-buffers-2}
%%tab tensorflow
fresh = tf.keras.Sequential([RandomFeatures(1, 500),
                             tf.keras.layers.Dense(1)])
fresh(X)  # A first call builds the linear layer so its weights exist
fresh.layers[1].set_weights(net.layers[1].get_weights())
print(f'linear layer only: mean squared error '
      f'{float(mse(fresh, X, y)):.2g}')
fresh.set_weights(net.get_weights())
print(f'full state:        mean squared error '
      f'{float(mse(fresh, X, y)):.2g}')
```

```{.python .input #custom-layers-precomputed-state-buffers-2}
%%tab jax
fresh = nnx.Sequential(RandomFeatures(1, 500, rngs=rngs),
                       nnx.Linear(500, 1, rngs=rngs))
nnx.update(fresh.layers[1], nnx.state(net.layers[1]))
print(f'linear layer only: mean squared error {mse(fresh, X, y):.2g}')
nnx.update(fresh, nnx.state(net))
print(f'full state:        mean squared error {mse(fresh, X, y):.2g}')
```

只加载线性权重会让 MSE 爆炸两个数量级以上（不比预测零好），而恢复包括缓冲在内的完整状态则精确还原训练好的拟合。

后面各章中，同一个缓冲机制存储不可训练的表与滚动统计量，例如批归一化的滚动均值与方差（:numref:`sec_batch_norm`）。

## 带自定义梯度的函数

到目前为止我们只写前向传播，把反向传播交给自动微分。autograd 忠实地对每个运算求导，而这偶尔恰恰是碍事的地方。回到开头的 4 位量化例子：前向传播中把权重舍入成整数是分段常数，其真实导数几乎处处为零——于是每个舍入背后的权重都拿到零梯度：

```{.python .input #custom-layers-custom-gradients-1}
%%tab mxnet
w = mnp.array([0.9, 1.4, 2.6])
w.attach_grad()
with autograd.record():
    y = mnp.round(w).sum()
y.backward()
w.grad
```

```{.python .input #custom-layers-custom-gradients-1}
%%tab pytorch
w = torch.tensor([0.9, 1.4, 2.6], requires_grad=True)
w.round().sum().backward()
w.grad
```

```{.python .input #custom-layers-custom-gradients-1}
%%tab tensorflow
w = tf.Variable([0.9, 1.4, 2.6])
with tf.GradientTape() as tape:
    y = tf.reduce_sum(tf.round(w))
tape.gradient(y, w, unconnected_gradients=tf.UnconnectedGradients.ZERO)
```

```{.python .input #custom-layers-custom-gradients-1}
%%tab jax
w = jnp.array([0.9, 1.4, 2.6])
jax.grad(lambda w: jnp.round(w).sum())(w)
```

:begin_tab:`tensorflow`
TensorFlow 声明舍入不可微，因此没有 `unconnected_gradients` 这个参数时 tape 返回 `None`；该参数要的是微积分给出的零。
:end_tab:

数学上，零梯度是精确的；实践中，它让学习当场死亡。*直通估计器*（straight-through estimator，STE）:cite:`Bengio.Leonard.Courville.2013` 把两个方向解耦来绕开这一点：前向传播仍舍入到整数，而反向传播假装舍入是恒等函数，把上游梯度原样传过（导数 1）。它虽刻意*不是*真导数，实践中却效果良好，因为阶梯状的 $\textrm{round}(x)$ 与恒等的偏差从不超过 $1/2$（:numref:`fig_bg_ste`）。由于 autograd 无法自己发明一个与前向函数不同的替代导数，我们显式给出反向规则。

![直通估计器。前向：阶梯状的 round(x) 贴近恒等（虚线）。反向：舍入的真实导数几乎处处为零；估计器改用恒等的导数 1。](../img/bg-ste.svg)
:label:`fig_bg_ste`

:begin_tab:`mxnet`
在 Gluon 中，工具是 `autograd.Function` 的子类，两个方向各为一个方法：
:end_tab:

:begin_tab:`pytorch`
在 PyTorch 中，工具是 `torch.autograd.Function` 的子类，两个方向各为一个静态方法：
:end_tab:

:begin_tab:`tensorflow`
在 TensorFlow 中，工具是装饰器 `@tf.custom_gradient`：被装饰的函数返回其输出连同其反向规则：
:end_tab:

:begin_tab:`jax`
在 JAX 中，工具是 `jax.custom_vjp`：它把一个手写的反向规则——向量—雅可比积——挂到普通函数上：
:end_tab:

```{.python .input #custom-layers-custom-gradients-2}
%%tab mxnet
class RoundSTE(autograd.Function):
    def forward(self, X):
        return mnp.round(X)

    def backward(self, grad_output):
        # Treat the forward pass as the identity: pass the gradient on
        return grad_output
```

```{.python .input #custom-layers-custom-gradients-2}
%%tab pytorch
class RoundSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, X):
        return X.round()

    @staticmethod
    def backward(ctx, grad_output):
        # Treat the forward pass as the identity: pass the gradient on
        return grad_output
```

```{.python .input #custom-layers-custom-gradients-2}
%%tab tensorflow
@tf.custom_gradient
def round_ste(X):
    def grad(upstream):
        # Treat the forward pass as the identity: pass the gradient on
        return upstream
    return tf.round(X), grad
```

```{.python .input #custom-layers-custom-gradients-2}
%%tab jax
@jax.custom_vjp
def round_ste(X):
    return jnp.round(X)

def round_ste_fwd(X):
    return jnp.round(X), None  # (output, residuals); we need no residuals

def round_ste_bwd(residuals, grad_output):
    # Treat the forward pass as the identity: pass the gradient on
    return (grad_output,)

round_ste.defvjp(round_ste_fwd, round_ste_bwd)
```

:begin_tab:`mxnet`
每次调用实例化一个新的 `RoundSTE()`（`Function` 实例是一次性的）；若 `backward` 需要前向张量，用 `self.save_for_backward` 保存。
:end_tab:

:begin_tab:`pytorch`
始终以 `RoundSTE.apply(X)` 调用（直接调用 `forward` 会绕过 autograd 的注册）；若 `backward` 需要前向张量，经 `ctx.save_for_backward` 保存。
:end_tab:

:begin_tab:`tensorflow`
`@tf.custom_gradient` 返回 `(output, grad_fn)`，内层的 `grad(upstream)` 闭包可以从其外层作用域捕获任意前向张量。
:end_tab:

:begin_tab:`jax`
`round_ste_fwd` 返回 `(output, residuals)`（无需前向值时为 `None`），`round_ste_bwd(residuals, grad_output)` 返回与输入参数个数匹配的单元素元组 `(grad_output,)`。
:end_tab:
我们验证自定义的反向规则：把舍入后的权重乘 $(1, 2, 3)$ 后求和——直通估计器应把 $(1, 2, 3)$ 直接作为对 $\mathbf{w}$ 的梯度给出：

```{.python .input #custom-layers-custom-gradients-3}
%%tab mxnet
with autograd.record():
    y = (RoundSTE()(w) * mnp.array([1.0, 2.0, 3.0])).sum()
y.backward()
w.grad
```

```{.python .input #custom-layers-custom-gradients-3}
%%tab pytorch
w.grad = None
y = (RoundSTE.apply(w) * torch.tensor([1.0, 2.0, 3.0])).sum()
y.backward()
w.grad
```

```{.python .input #custom-layers-custom-gradients-3}
%%tab tensorflow
with tf.GradientTape() as tape:
    y = tf.reduce_sum(round_ste(w) * tf.constant([1.0, 2.0, 3.0]))
tape.gradient(y, w)
```

```{.python .input #custom-layers-custom-gradients-3}
%%tab jax
jax.grad(lambda w: (round_ste(w) * jnp.array([1.0, 2.0, 3.0])).sum())(w)
```

梯度直接传回 $\mathbf{w}$，仿佛舍入就是恒等；而前向传播仍在整数舍入的权重上运算。梯度下降真能穿过这个替身学到东西吗？下面我们在合成数据上拟合一个八权重的线性模型，其权重在每次前向传播中被舍入为整数；真权重从 $[-7, 7]$（4 位有符号区间 $[-8, 7]$ 的对称部分）均匀抽取。从 $\mathbf{w} = \mathbf{0}$ 出发，我们对比普通舍入与直通估计器，并列出初始损失与舍入后的真权重的损失（参考点；逐权重独立舍入并非最优的整数拟合）：

```{.python .input #custom-layers-custom-gradients-5}
%%tab mxnet
X = mnp.random.normal(size=(256, 8))
w_true = mnp.random.uniform(-7, 7, size=8)
y = X @ w_true

def fit(rnd, X, y, num_steps=100, lr=0.05):
    w = mnp.zeros(8)
    w.attach_grad()
    for _ in range(num_steps):
        with autograd.record():
            loss = ((X @ rnd(w) - y) ** 2).mean()
        loss.backward()
        w -= lr * w.grad
    return float(loss)

print(f'start {float((y ** 2).mean()):.3g}, '
      f'rounding {fit(mnp.round, X, y):.3g}, '
      f'straight-through {fit(lambda w: RoundSTE()(w), X, y):.3g}, '
      f'rounded target {float(((X @ mnp.round(w_true) - y) ** 2).mean()):.3g}')
```

```{.python .input #custom-layers-custom-gradients-5}
%%tab pytorch
X = torch.randn(256, 8)
w_true = torch.empty(8).uniform_(-7, 7)
y = X @ w_true

def fit(rnd, X, y, num_steps=100, lr=0.05):
    w = torch.zeros(8, requires_grad=True)
    optimizer = torch.optim.SGD([w], lr=lr)
    for _ in range(num_steps):
        loss = ((X @ rnd(w) - y) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return loss.item()

print(f'start {(y ** 2).mean():.3g}, '
      f'rounding {fit(torch.round, X, y):.3g}, '
      f'straight-through {fit(RoundSTE.apply, X, y):.3g}, '
      f'rounded target {((X @ w_true.round() - y) ** 2).mean():.3g}')
```

```{.python .input #custom-layers-custom-gradients-5}
%%tab tensorflow
X = tf.random.normal((256, 8))
w_true = tf.random.uniform((8,), -7, 7)
y = tf.linalg.matvec(X, w_true)

def fit(rnd, X, y, num_steps=100, lr=0.05):
    w = tf.Variable(tf.zeros(8))
    for _ in range(num_steps):
        with tf.GradientTape() as tape:
            loss = tf.reduce_mean((tf.linalg.matvec(X, rnd(w)) - y) ** 2)
        w.assign_sub(lr * tape.gradient(
            loss, w, unconnected_gradients=tf.UnconnectedGradients.ZERO))
    return float(loss)

rounded_loss = tf.reduce_mean((tf.linalg.matvec(X, tf.round(w_true)) - y) ** 2)
print(f'start {float(tf.reduce_mean(y ** 2)):.3g}, '
      f'rounding {fit(tf.round, X, y):.3g}, '
      f'straight-through {fit(round_ste, X, y):.3g}, '
      f'rounded target {float(rounded_loss):.3g}')
```

```{.python .input #custom-layers-custom-gradients-5}
%%tab jax
key_X, key_w = jax.random.split(d2l.get_key())
X = jax.random.normal(key_X, (256, 8))
w_true = jax.random.uniform(key_w, (8,), minval=-7, maxval=7)
y = X @ w_true

def fit(rnd, X, y, num_steps=100, lr=0.05):
    loss = lambda w: ((X @ rnd(w) - y) ** 2).mean()
    step = lambda _, w: w - lr * jax.grad(loss)(w)
    return loss(jax.lax.fori_loop(0, num_steps, step, jnp.zeros(8)))

print(f'start {(y ** 2).mean():.3g}, '
      f'rounding {fit(jnp.round, X, y):.3g}, '
      f'straight-through {fit(round_ste, X, y):.3g}, '
      f'rounded target {((X @ jnp.round(w_true) - y) ** 2).mean():.3g}')
```

普通舍入下，每个梯度都是零，损失在起点纹丝不动。直通估计器下，损失从几十上百骤降到 1 或 2，与舍入后真权重的损失只差一个小倍数。一个刻意近似的替代梯度成功训练了量化模型。

恒等只是替代函数的一种。完整的 4 位量化器还会把输入截断到 $[-8, 7]$，因此实用的实现常只在可表示范围内传递梯度、在饱和的外部清零（见练习）。选择合适的替代函数是与其所近似的运算相匹配的建模决策。

当替代函数*就是*恒等时，有一个优雅的一行技巧，完全免去编写自定义 autograd 函数——这也是你在生产代码中最常见的写法。利用*停止梯度*（stop-gradient）算子（前向表现为恒等、反向导数为零），写 $X + \textrm{stop}(\textrm{round}(X) - X)$ 前向求值为 $\textrm{round}(X)$，反向则只经开头的 $X$ 求导。对截断量化器这类非恒等的替代函数，我们仍需要完整的自定义反向机制；但对普通的直通舍入，两种定义在值与梯度上完全一致：

:begin_tab:`mxnet`
MXNet 的停止梯度运算是 `npx.stop_gradient`。
:end_tab:

:begin_tab:`pytorch`
PyTorch 的停止梯度运算是方法 `detach()`：它返回一个值相同的张量，autograd 视之为常数。
:end_tab:

:begin_tab:`tensorflow`
TensorFlow 的停止梯度运算是 `tf.stop_gradient`。
:end_tab:

:begin_tab:`jax`
JAX 的停止梯度运算是 `jax.lax.stop_gradient`。
:end_tab:

```{.python .input #custom-layers-custom-gradients-4}
%%tab mxnet
def round_ste2(X):
    return X + npx.stop_gradient(mnp.round(X) - X)

def grad_of(f):
    with autograd.record():
        y = (f(w) * mnp.array([1.0, 2.0, 3.0])).sum()
    y.backward()
    return w.grad.copy()

def close(a, b):  # mnp.allclose would fall back to NumPy with a warning
    return bool(mnp.abs(a - b).max() < 1e-6)

(close(RoundSTE()(w), round_ste2(w)),
 close(grad_of(lambda X: RoundSTE()(X)), grad_of(round_ste2)))
```

```{.python .input #custom-layers-custom-gradients-4}
%%tab pytorch
def round_ste2(X):
    return X + (X.round() - X).detach()

def grad_of(f):
    w.grad = None
    (f(w) * torch.tensor([1.0, 2.0, 3.0])).sum().backward()
    return w.grad

(torch.allclose(RoundSTE.apply(w), round_ste2(w)),
 torch.allclose(grad_of(RoundSTE.apply), grad_of(round_ste2)))
```

```{.python .input #custom-layers-custom-gradients-4}
%%tab tensorflow
def round_ste2(X):
    return X + tf.stop_gradient(tf.round(X) - X)

def grad_of(f):
    with tf.GradientTape() as tape:
        y = tf.reduce_sum(f(w) * tf.constant([1.0, 2.0, 3.0]))
    return tape.gradient(y, w)

allclose = tf.experimental.numpy.allclose
(bool(allclose(round_ste(w), round_ste2(w))),
 bool(allclose(grad_of(round_ste), grad_of(round_ste2))))
```

```{.python .input #custom-layers-custom-gradients-4}
%%tab jax
def round_ste2(X):
    return X + jax.lax.stop_gradient(jnp.round(X) - X)

def loss(f, w):
    return (f(w) * jnp.array([1.0, 2.0, 3.0])).sum()

(bool(jnp.allclose(round_ste(w), round_ste2(w))),
 bool(jnp.allclose(jax.grad(loss, 1)(round_ste, w),
                   jax.grad(loss, 1)(round_ste2, w))))
```

手写的反向规则可能是错的，而前向传播里什么迹象都没有。标准检验是*梯度检查*（gradient check）：对每个输入做小扰动，测量输出的变化量，把这一有限差分斜率与规则返回的梯度比较。下面检查一个光滑的内建函数与我们的直通规则：

```{.python .input #custom-layers-functions-with-custom-gradients-1}
%%tab mxnet
def check(f, eps=1e-6):  # f must act elementwise
    x = mnp.array([0.9, 1.4, 2.6], dtype='float64')
    x.attach_grad()
    with autograd.record():
        y = f(x).sum()
    y.backward()
    numeric = (f(x + eps) - f(x - eps)) / (2 * eps)
    return bool(mnp.abs(x.grad - numeric).max() < 1e-6)

check(mnp.tanh), check(lambda X: RoundSTE()(X))
```

```{.python .input #custom-layers-functions-with-custom-gradients-1}
%%tab pytorch
def check(f):
    x = torch.tensor([0.9, 1.4, 2.6], dtype=torch.float64, requires_grad=True)
    return torch.autograd.gradcheck(f, (x,), raise_exception=False)

check(torch.tanh), check(RoundSTE.apply)
```

```{.python .input #custom-layers-functions-with-custom-gradients-1}
%%tab tensorflow
def check(f):
    x = tf.constant([0.9, 1.4, 2.6], tf.float64)
    analytic, numeric = tf.test.compute_gradient(f, [x])
    return bool(np.allclose(analytic[0], numeric[0]))

check(tf.tanh), check(round_ste)
```

```{.python .input #custom-layers-functions-with-custom-gradients-1}
%%tab jax
def check(f):
    try:
        check_grads(f, (jnp.array([0.9, 1.4, 2.6]),), order=1, modes=['rev'])
        return True
    except AssertionError:
        return False

check(jnp.tanh), check(round_ste)
```

The built-in function passes and the straight-through estimator fails. This
failure is by design. The forward pass is a staircase, whose slope is zero
wherever a finite difference can measure it, while our backward rule reports a
slope of one. A gradient check therefore tells us whether a rule is the
derivative of its forward pass, not whether the rule is useful. Run it on every
rule that is meant to be exact, such as the clamp in the exercises.

内建函数通过，直通估计器失败。这一失败是设计使然：前向传播是阶梯，在有限差分能量到的地方斜率都是零，而我们的反向规则报告的斜率是 1。因此梯度检查告诉我们的是：一条规则是不是其前向传播的导数，而不是这条规则有没有用。对每条本意精确的规则都要跑它，例如练习中的截断函数。

请记住，自定义梯度覆写的是由既有张量原语构成的表达式的导数；从零编写自定义 GPU 内核是另一门系统学科，超出我们的范围，不过 :numref:`chap_performance` 会讲如何用框架已提供的原语把速度拉满。

关于 `RMSNorm` 这类层还有一个至关重要的问题：它们的浮点算术真的安全吗？把激活平方再求和，在 16 位格式下很容易溢出。:numref:`sec_numerics` 中我们直接考察数值格式与混合精度训练。

## 小结

自定义层就是实现了前向传播的框架基类模块子类；注册其张量即可自动获得优化、容器、检查点与设备放置。可学习的权重注册为参数（如 `RMSNorm` 的增益），而固定的不可训练张量（如 `RandomFeatures` 的随机投影）注册为缓冲，使检查点保存它们而不让优化器碰它们。当运算的真实导数没有信息量（如舍入）时，自定义反向规则（如直通估计器，或其停止梯度捷径）让训练得以推进。只要内建库层符合你的规格，为了可维护性与融合内核速度，优先用它。

## 练习

1. [code] **RMSNorm 的尺度不变性。** ● 设 $\epsilon = 0$。
    1. 证明对每个 $c > 0$ 有 $\textrm{RMSNorm}(c\mathbf{x}) = \textrm{RMSNorm}(\mathbf{x})$。
    1. 在 $c = 1$ 处对两边关于 $c$ 求导，得出 RMSNorm 在 $\mathbf{x}$ 处的雅可比 $\mathbf{J}$ 满足 $\mathbf{J}\mathbf{x} = \mathbf{0}$。
    1. 得出结论：任何损失对 RMSNorm 输入 $\mathbf{x}$ 的梯度都与 $\mathbf{x}$ 正交，并用自动微分对随机的 $\mathbf{x}$ 与随机的线性损失检验之。一个小的梯度步会对 $\mathbf{x}$ 的长度做什么？

:begin_tab:`mxnet`
2. [code] **RMSNorm 偏置。** 给 `RMSNorm` 加一个可选的可学习偏置 $\mathbf{b}$（增益之后施加的平移，找回层归一化的一部分），并验证包含它的模型的 `save_parameters` 所写文件按预期增长一项。然后把它直接放在权重 $\mathbf{W}$、偏置 $\mathbf{c}$ 的线性层之前，证明 $\mathbf{b}$ 可以折叠进 $\mathbf{c}$ 而不改变输出。折叠后的偏置是什么？
:end_tab:

:begin_tab:`pytorch`
2. [code] **RMSNorm 偏置。** 给 `RMSNorm` 加一个可选的可学习偏置 $\mathbf{b}$（增益之后施加的平移，找回层归一化的一部分），并验证包含它的模型的 state dict 按预期增长一项。然后把它直接放在权重 $\mathbf{W}$、偏置 $\mathbf{c}$ 的线性层之前，证明 $\mathbf{b}$ 可以折叠进 $\mathbf{c}$ 而不改变输出。折叠后的偏置是什么？
:end_tab:

:begin_tab:`tensorflow`
2. [code] **RMSNorm 偏置。** 给 `RMSNorm` 加一个可选的可学习偏置 $\mathbf{b}$（增益之后施加的平移，找回层归一化的一部分），并验证包含它的模型的 `get_weights` 按预期增长一项。然后把它直接放在权重 $\mathbf{W}$、偏置 $\mathbf{c}$ 的线性层之前，证明 $\mathbf{b}$ 可以折叠进 $\mathbf{c}$ 而不改变输出。折叠后的偏置是什么？
:end_tab:

:begin_tab:`jax`
2. [code] **RMSNorm 偏置。** 给 `RMSNorm` 加一个可选的可学习偏置 $\mathbf{b}$（增益之后施加的平移，找回层归一化的一部分），并验证包含它的模型的参数状态按预期增长一项。然后把它直接放在权重 $\mathbf{W}$、偏置 $\mathbf{c}$ 的线性层之前，证明 $\mathbf{b}$ 可以折叠进 $\mathbf{c}$ 而不改变输出。折叠后的偏置是什么？
:end_tab:

3. [code] **随机特征逼近核。** 设 $\mathbf{w}$ 具有独立的标准正态条目，$b$ 均匀分布于 $[0, 2\pi]$。
    1. 利用 $\cos\alpha\cos\beta = \frac{1}{2}(\cos(\alpha - \beta) + \cos(\alpha + \beta))$ 与 $\mathbb{E}[\cos(\mathbf{w}^\top\mathbf{u})] = \exp(-\|\mathbf{u}\|^2/2)$，证明 `RandomFeatures` 的特征 $\mathbf{z}(\mathbf{x})$ 对每个特征数 $D$ 都满足 $\mathbb{E}[\mathbf{z}(\mathbf{x})^\top \mathbf{z}(\mathbf{x}')] = \exp(-\|\mathbf{x} - \mathbf{x}'\|^2/2)$。
    1. 对相距 1 的两个输入、$D = 10$、100、1,000 与 10,000 数值检验，每个 $D$ 在若干层上平均误差。$D$ 增大时误差如何收缩？
    1. 用 $D = 5$ 与 $D = 50$ 个特征重复本节的 $\sin(3x)$ 拟合，并单独用 $x$ 上的线性模型替代随机特征。各自到达什么误差，为什么？

    *改编自 :cite:`Rahimi.Recht.2007`。*

:begin_tab:`mxnet`
4. [code] **带自定义梯度的截断。** 实现一个 `autograd.Function`：前向为 `mnp.clip(X, lo, hi)`，反向只在输入严格位于截断范围内时传递梯度；`forward` 必须用 `save_for_backward` 保存 `X`。对在范围内、范围外与恰在边界上的输入，把它的梯度与原生 `mnp.clip` 比较。原生运算在边界处采用哪种约定？

    *改编自 PyTorch 教程
    [Learning PyTorch with Examples](https://docs.pytorch.org/tutorials/beginner/pytorch_with_examples.html)
    与 JAX 笔记本
    [Custom derivative rules](https://docs.jax.dev/en/latest/notebooks/Custom_derivative_rules_for_Python_code.html)。*
:end_tab:

:begin_tab:`pytorch`
4. [code] **带自定义梯度的截断。** 实现一个 `autograd.Function`：前向为 `X.clamp(lo, hi)`，反向只在输入严格位于截断范围内时传递梯度。对在范围内、范围外与恰在边界上的输入，把它的梯度与原生 `torch.clamp` 比较。原生运算在边界处采用哪种约定？

    *改编自 PyTorch 教程
    [Learning PyTorch with Examples](https://docs.pytorch.org/tutorials/beginner/pytorch_with_examples.html)
    与 JAX 笔记本
    [Custom derivative rules](https://docs.jax.dev/en/latest/notebooks/Custom_derivative_rules_for_Python_code.html)。*
:end_tab:

:begin_tab:`tensorflow`
4. [code] **带自定义梯度的截断。** 实现一个 `@tf.custom_gradient` 函数：前向为 `tf.clip_by_value(X, lo, hi)`，反向只在输入严格位于截断范围内时传递梯度；梯度闭包必须捕获 `X`。对在范围内、范围外与恰在边界上的输入，把它的梯度与原生 `tf.clip_by_value` 比较。原生运算在边界处采用哪种约定？

    *改编自 PyTorch 教程
    [Learning PyTorch with Examples](https://docs.pytorch.org/tutorials/beginner/pytorch_with_examples.html)
    与 JAX 笔记本
    [Custom derivative rules](https://docs.jax.dev/en/latest/notebooks/Custom_derivative_rules_for_Python_code.html)。*
:end_tab:

:begin_tab:`jax`
4. [code] **带自定义梯度的截断。** 实现一个 `custom_vjp` 函数：前向为 `jnp.clip(X, lo, hi)`，反向只在输入严格位于截断范围内时传递梯度；前向规则必须把 `X` 存为残差。对在范围内、范围外与恰在边界上的输入，把它的梯度与原生 `jnp.clip` 比较。原生运算在边界处采用哪种约定？

    *改编自 PyTorch 教程
    [Learning PyTorch with Examples](https://docs.pytorch.org/tutorials/beginner/pytorch_with_examples.html)
    与 JAX 笔记本
    [Custom derivative rules](https://docs.jax.dev/en/latest/notebooks/Custom_derivative_rules_for_Python_code.html)。*
:end_tab:

[Discussions](https://d2l.discourse.group/t/36755)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §5.4]{.kicker}

自定义层与函数<br>**无状态模块 · RMSNorm · 固定缓冲的 RandomFeatures · 自定义反向与直通估计器**
:::
:::

::: {.slide title="为什么每个实践者都必须扩展库"}
[超越内建原语]{.kicker}

::: {.cols .vc}
::: {.col}
- **研究与库之间的时差：** *RMSNorm* 发表于 2019 年、被 Llama 与 Gopher 广泛使用，却到多年后才进入一些主流库。
- **一等公民的可组合性：** 自定义层必须把可学习权重暴露给优化器、把缓冲序列化进检查点、并自动跨设备迁移。
- **不可微的前向运算：** 4 位权重量化 $\text{round}(w)$ 几乎处处导数为零，需要自定义的替代反向传播。
:::

::: {.col .fig .big}
@fig:ch05-bg-custom-layer-needs
:::
:::
:::

::: {.slide title="无状态自定义层：子类化基类模块"}
[无参数的层]{.kicker}

::: {.cols .vc}
::: {.col}
- 不持有持久状态的层（`CenteredLayer`）只需子类化基类模块并定义其前向传播：

@custom-layers-layers-without-parameters-1

@custom-layers-layers-without-parameters-2
:::

::: {.col .fig}
@fig:ch05-bg-stateless-centered
:::
:::
:::

::: {.slide title="无状态层在 Sequential 容器中组合"}
[容器集成]{.kicker}

::: {.cols .vc}
::: {.col}
- 由于 `CenteredLayer` 继承了模块接口，它直接插进顺序流水线（`|output.mean()| ≲ 10⁻⁸`）：

@custom-layers-layers-without-parameters-3
:::

::: {.col .fig}
@fig:ch05-bg-stateless-centered
:::
:::
:::

::: {.slide title="RMSNorm：均方根层归一化"}
[参数化的自定义层]{.kicker}

::: {.cols .vc}
::: {.col}
$$\text{RMSNorm}(\mathbf{x}) = \frac{\mathbf{x}}{\sqrt{\frac{1}{d} \sum_{i=1}^{d} x_i^2 + \epsilon}} \odot \mathbf{g}$$

- **尺度不变性：** $\mathbf{g} = \mathbf{1}$ 时把 $(3, 4)$ 与 $(300, 400)$ 都映射到 $(0.849, 1.131)$。
- **精简的 LayerNorm：** 在 Llama 3 8B 的全部 65 个归一化位点上省去均值中心化与偏置平移。
:::

::: {.col .fig}
@fig:ch05-bg-rmsnorm-formula
:::
:::
:::

::: {.slide title="二维中 RMSNorm 的几何视角"}
[方向保持与轴向缩放]{.kicker}

![](../img/bg-rmsnorm.svg){.nostretch width=80%}

- **投影到球面：** 除以 $\text{RMS}(\mathbf{x}) = \|\mathbf{x}\|_2 / \sqrt{d}$ 把每条从原点出发的射线投影到半径 $\sqrt{d}$ 的球面上（左），此后 $\mathbf{g}$ 把球面拉伸成轴对齐的椭球（右）。
:::

::: {.slide title="注册增益参数实现 RMSNorm"}
[代码中的 RMSNorm]{.kicker}

::: {.cols .vc}
::: {.col}
@custom-layers-layers-with-parameters-rmsnorm-1

@custom-layers-layers-with-parameters-rmsnorm-2
:::

::: {.col .fig}
@fig:ch05-bg-rmsnorm-composable
:::
:::
:::

::: {.slide title="注册保证端到端的可组合性"}
[验证优化与序列化]{.kicker}

::: {.cols .vc}
::: {.col}
@-custom-layers-the-composability-guarantee-3
:::

::: {.col .narrow}
- 一步 SGD 让 `gain` 离开全 1；从保存的状态载入的克隆逐位复现输出：

@!custom-layers-the-composability-guarantee-3
:::
:::
:::

::: {.slide title="对照原生实现验证自定义层" except="mxnet"}
[数值健全性检查]{.kicker}

::: {.cols .vc}
::: {.col}
- 用非平凡权重（`linspace(0.5, 1.5, 8)`）把自定义层与框架的原生版本对照测试：

@custom-layers-checking-against-the-built-in
:::

::: {.col .fig}
@fig:ch05-bg-custom-layer-checks
:::
:::
:::

::: {.slide title="无原生等价物时测试自定义层" only="mxnet"}
[数值健全性检查]{.kicker}

::: {.cols .vc}
::: {.col}
- **任何新层的三重验证：**
  1. **解析手检：** 单位增益下验证 $(3, 4)$ 与 $(300, 400) \mapsto (0.849, 1.131)$ 的尺度不变性。
  2. **梯度流动：** 确认一步优化器把每个已注册参数更新得离开初始值。
  3. **序列化往返：** 保存后重载进新克隆，验证输出完全相等。
:::

::: {.col .fig .big}
@fig:ch05-bg-custom-layer-checks
:::
:::
:::

::: {.slide title="带固定状态的层：随机傅里叶特征"}
[自定义层中的不可训练缓冲]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{Z} = \sqrt{\frac{2}{D}}\, \cos(\mathbf{X}\mathbf{W} + \mathbf{b})$$

- **核的逼近（Rahimi & Recht, 2007）：** 固定的 $\mathbf{W} \sim \mathcal{N}(0, 1)$ 与 $\mathbf{b} \sim \mathcal{U}(0, 2\pi)$ 逼近高斯 RBF 核，使线性头能拟合非线性目标。
- **为什么 $\mathbf{W}, \mathbf{b}$ 必须是缓冲：** 优化器绝不能改动它们，检查点却必须保存它们。
:::

::: {.col .fig}
@fig:ch05-bg-random-fourier-features
:::
:::
:::

::: {.slide title="用已注册的缓冲实现 RandomFeatures"}
[代码中的缓冲]{.kicker}

我们把 `W` 与 `b` 注册为不可训练的缓冲：

@custom-layers-precomputed-state-buffers-1
:::

::: {.slide title="用 500 个固定随机特征拟合 sin(3x)"}
[非线性特征上的线性回归]{.kicker}

在 `RandomFeatures(1, 500)` 之上叠一个可训练的线性层（`500 -> 1`）即可拟合 $y = \sin(3x)$ 至低于 $0.01$ 的 MSE，而 Adam 不动随机投影缓冲：

@!custom-layers-layers-with-fixed-state-1
:::

::: {.slide title="陷阱：只保存线性头会毁掉拟合"}
[缓冲为何必须进检查点]{.kicker}

::: {.cols .vc}
::: {.col}
- 只把线性头重载进一个新实例化的 `RandomFeatures`（其 $\mathbf{W}', \mathbf{b}'$ 不同）比完整状态差 $100\times$ 以上，而加载完整状态则恢复训练好的拟合：

@custom-layers-precomputed-state-buffers-2
:::

::: {.col .fig}
@fig:ch05-bg-missing-buffer-disaster
:::
:::
:::

::: {.slide title="当真实导数失效：量化与舍入"}
[零梯度障碍]{.kicker}

::: {.cols .vc}
::: {.col}
- 由于 $\text{round}(w)$ 是阶梯函数，其真实导数除半整数处外处处为零，舍入背后的权重全部冻结：

@custom-layers-custom-gradients-1
:::

::: {.col .fig}
@fig:ch05-bg-quantization-zero-grad
:::
:::
:::

::: {.slide title="直通估计器（STE）"}
[替代的反向传播]{.kicker}

**直通估计器**（Bengio 等, 2013）把前向与反向解耦：

::: {.cols .vc}
::: {.col}
- **前向传播（离散）：** 求值精确的量化阶梯 $y = \text{round}(x)$。
- **反向传播（恒等替身）：** 用恒等映射的导数替换零导数（$\frac{\partial y}{\partial x} \gets 1$），把上游梯度原样传过：
  $$\nabla_{\mathbf{x}} L \gets \nabla_{\mathbf{y}} L$$
:::

::: {.col .fig}
![](../img/bg-ste.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="定义自定义的反向函数"}
[自定义 autograd 原语]{.kicker}

当反向规则有别于前向传播的导数时，我们显式定义两个方向：

@custom-layers-custom-gradients-2

@custom-layers-custom-gradients-3
:::

::: {.slide title="用 STE 训练量化的权重"}
[量化感知的优化]{.kicker}

拟合一个 8 权重的线性模型（每次前向传播把权重舍入为整数，`w_true` 均匀于 $[-7, 7]$）表明：STE 把损失压到接近舍入后真权重的损失，而普通舍入卡死在第 0 步：

@!custom-layers-custom-gradients-5

- **停止梯度的一行写法：** 对恒等替身，`X + stop_gradient(round(X) - X)` 前向求值为 `round(X)`、反向只经 `X` 求导，无需自定义类。
:::

::: {.slide title="恒等替身的停止梯度捷径"}
[一行的 STE 实现]{.kicker}

::: {.cols .vc}
::: {.col}
- 我们验证 `X + stop_gradient(round(X) - X)` 在前向输出与反向梯度上都与自定义的 `RoundSTE` 函数一致：

@custom-layers-custom-gradients-4
:::

::: {.col .fig}
@fig:ch05-bg-stop-gradient-trick
:::
:::
:::

::: {.slide title="概念自查：自定义层与替代梯度"}
[概念自查]{.kicker}

回答这三个设计问题：

1. 在 Llama 3 8B（32 个块、隐藏宽度 $d = 4096$）中，每块有两个 `RMSNorm` 层，输出头前还有一个最终 `RMSNorm`。`RMSNorm` 增益共多少参数？占 8B 模型的比例是多少？
2. 若把随机矩阵 `W` 存成 `RandomFeatures` 的普通属性而非注册为缓冲，保存检查点并把模型搬到 GPU 时会发生哪两种故障？
3. 在直通舍入 `round_ste` 下，$L(\mathbf{w}) = \sum_i (\text{round\_ste}(w_i))^2$ 在 $\mathbf{w} = (0.9, 1.4, 2.6)$ 处的梯度是什么？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **$65 \times 4096 = 266{,}240$ 个参数（约占 8B 的 $0.0033\%$）：** 内存占用极小，却对稳定每条残差分支至关重要。
2. **检查点损坏与 GPU 崩溃：** `W` 被排除在保存的状态之外（重载的模型抽到不匹配的基）且在模型搬到 GPU 时留在 CPU 上。
3. **$\nabla_{\mathbf{w}} L = 2\,\text{round}(\mathbf{w}) = (2, 2, 6)$：** 外层平方用的是前向舍入值 $(1, 1, 3)$，而 STE 把 $\text{round}'(w_i) = 0$ 换成 $1$。
:::
:::

::: {.slide title="小结：自定义层与函数"}
[要点]{.kicker}

::: {.cols .vc}
::: {.col}
- **无状态与参数化层：** 子类化 `Module`（`CenteredLayer`），把可学习权重注册为 `Parameter`（`RMSNorm`）。
- **固定状态的缓冲：** 把不可训练张量注册为缓冲（`RandomFeatures`），使其存进检查点并搬到 GPU。
- **替代梯度：** 实现自定义 VJP（`RoundSTE`）或一行写法 `X + stop_gradient(f(X) - X)`，训练即可穿过离散运算。
:::

::: {.col .fig .big}
@fig:ch05-bg-custom-layers-summary
:::
:::
:::
