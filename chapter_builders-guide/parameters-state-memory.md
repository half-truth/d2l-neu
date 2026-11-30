```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 参数、状态与内存
:label:`sec_parameters`

上一节把模型组织成模块树，使框架能自动找到每个参数。在此之前，我们可以让框架在幕后管理这些张量，而不去问模型还持有其他什么、训练需要多少内存。小规模下这些细节很少咬人；大规模下它们主导每一个工程决策。考虑一个 80 亿参数的模型，如 :numref:`sec_model_construction` 的 Llama 3 模型。用 32 位浮点存储其权重要 32 GB，而*训练*它在处理任何一个样本之前就需要四倍（128 GB）：每个参数需要一个配套的梯度，Adam 优化器（:numref:`sec_adam`）还要为梯度与平方梯度的滚动平均维护两个同尺寸的额外张量。这已经超过了一块 80 GB GPU 的内存。

准确核算这样的预算，需要知道模型拥有的每一个张量及其扮演的角色。日常的工作流依赖同一份清单：检查点必须捕捉前向传播依赖的每个持久张量，GPU 迁移必须把它们一起搬走，微调必须清晰地指明优化器可以更新哪些张量。

框架经*注册*（:numref:`sec_model_construction`）统一了所有这些操作：每层把它的张量以结构化的名字注册进模块树，使优化器、检查点保存器与设备迁移程序都能遍历这一棵树。本节分三部分盘点这棵状态树。第一，我们区分可训练的*参数*与不可训练的*缓冲*。第二，我们按每参数的字节数核算训练内存，并展示如何在不分配存储的情况下计数参数。第三，我们覆盖两种反复出现的参数模式——权重共享与参数冻结，它们贯穿语言建模与迁移学习。

```{.python .input #parameters-state-memory-parameters-state-and-memory}
%%tab mxnet
import math
import os
from mxnet import autograd, gluon, np as mnp, npx
from mxnet.gluon import nn
npx.set_np()
```

```{.python .input #parameters-state-memory-parameters-state-and-memory}
%%tab pytorch
import torch
from torch import nn
```

```{.python .input #parameters-state-memory-parameters-state-and-memory}
%%tab tensorflow
import tensorflow as tf
```

```{.python .input #parameters-state-memory-parameters-state-and-memory}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 状态树

### 按路径访问
:label:`subsec_param-access`

贯穿本节的示例是一个紧凑的残差 MLP：把 20 个特征投影到 64 个隐藏单元的输入层、两个宽 64 的残差块，以及一个 10 单元的输出层。我们在此重新定义 :numref:`sec_model_construction` 的 `ResidualBlock`，让笔记本自成一体：每个块把两层*主体*（body）的输出直接加到输入上。

```{.python .input #parameters-state-memory-accessing-parameters-1}
%%tab mxnet
class ResidualBlock(nn.Block):
    def __init__(self, num_hiddens):
        super().__init__()
        self.body = nn.Sequential()
        self.body.add(nn.Dense(num_hiddens, activation='relu',
                               in_units=num_hiddens),
                      nn.Dense(num_hiddens, in_units=num_hiddens))

    def forward(self, X):
        return X + self.body(X)

net = nn.Sequential()
net.add(nn.Dense(64), ResidualBlock(64), ResidualBlock(64), nn.Dense(10))
net.initialize()
X = mnp.random.normal(size=(2, 20))
net(X).shape
```

```{.python .input #parameters-state-memory-accessing-parameters-1}
%%tab pytorch
class ResidualBlock(nn.Module):
    def __init__(self, num_hiddens):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(num_hiddens, num_hiddens), nn.ReLU(),
            nn.Linear(num_hiddens, num_hiddens))

    def forward(self, X):
        return X + self.body(X)

net = nn.Sequential(nn.Linear(20, 64), ResidualBlock(64),
                    ResidualBlock(64), nn.Linear(64, 10))
X = torch.randn(2, 20)
net(X).shape
```

```{.python .input #parameters-state-memory-accessing-parameters-1}
%%tab tensorflow
class ResidualBlock(tf.keras.layers.Layer):
    def __init__(self, num_hiddens, **kwargs):
        super().__init__(**kwargs)
        self.body = tf.keras.Sequential([
            tf.keras.layers.Dense(num_hiddens, activation='relu'),
            tf.keras.layers.Dense(num_hiddens)])

    def call(self, X):
        return X + self.body(X)

net = tf.keras.Sequential([tf.keras.layers.Dense(64), ResidualBlock(64),
                           ResidualBlock(64), tf.keras.layers.Dense(10)])
X = tf.random.normal((2, 20))
net(X).shape
```

```{.python .input #parameters-state-memory-accessing-parameters-1}
%%tab jax
class ResidualBlock(nnx.Module):
    def __init__(self, num_hiddens, *, rngs):
        self.body = nnx.Sequential(
            nnx.Linear(num_hiddens, num_hiddens, rngs=rngs), nnx.relu,
            nnx.Linear(num_hiddens, num_hiddens, rngs=rngs))

    def __call__(self, X):
        return X + self.body(X)

rngs = nnx.Rngs(d2l.get_key())
net = nnx.Sequential(nnx.Linear(20, 64, rngs=rngs),
                     ResidualBlock(64, rngs=rngs),
                     ResidualBlock(64, rngs=rngs),
                     nnx.Linear(64, 10, rngs=rngs))
X = jax.random.normal(rngs(), (2, 20))
net(X).shape
```

参数位于模块树的叶子。到任一叶子的点分路径（:numref:`fig_blocks`）与我们在 Python 中索引它的方式互为镜像，这对调试时检查单个层很方便。然而优化器与检查点写入器需要*一次性*拿到全部叶子，因此每个框架都提供一次整树遍历，把所有参数连同其路径一起给出。

:begin_tab:`mxnet`
在 Gluon 中是 `collect_params()`，一个以路径为键的字典。每个值是一个 `Parameter` 对象，它把数组 `.data()` 与梯度 `.grad()` 打包在一起——梯度在反向传播写入之前一直是零。
:end_tab:

:begin_tab:`pytorch`
在 PyTorch 中是 `named_parameters()`。每个参数是一个 `nn.Parameter`——一个向模块系统注册自己为可训练的张量——其梯度 `.grad` 在反向传播填充之前保持 `None`。
:end_tab:

:begin_tab:`tensorflow`
在 Keras 中是 `net.weights`，一个各自携带路径的变量列表。变量不存储自己的梯度：`tf.GradientTape` 以第二个列表返回它们，与变量一一平行。
:end_tab:

:begin_tab:`jax`
在 NNX 中是 `nnx.state(net, nnx.Param)`，其扁平视图把每个数组连同其路径一起给出。参数不存储自己的梯度：`nnx.grad` 以一棵同路径的第二状态树返回它们。
:end_tab:

这个残差 MLP 总共含 12 个参数张量。下面检查总数，以及属于第一个残差块的四个张量：

```{.python .input #parameters-state-memory-accessing-parameters-5}
%%tab mxnet
named = list(net.collect_params().items())
len(named), [(name, p.shape) for name, p in named[2:6]]
```

```{.python .input #parameters-state-memory-accessing-parameters-5}
%%tab pytorch
named = list(net.named_parameters())
len(named), [(name, p.shape) for name, p in named[2:6]]
```

```{.python .input #parameters-state-memory-accessing-parameters-5}
%%tab tensorflow
len(net.weights), [(v.path, v.shape) for v in net.weights[2:6]]
```

```{.python .input #parameters-state-memory-accessing-parameters-5}
%%tab jax
params = nnx.state(net, nnx.Param)
flat = list(params.flat_state())
len(flat), [(path, leaf.shape) for path, leaf in flat[2:6]]
```

:begin_tab:`mxnet, pytorch`
像 `1.body.0.weight` 这样的名字刻画了从 `net` 的子模块 `1`（第一个残差块）经 `body` 及其第一层 `0` 到 `weight` 的路径（`net[1].body[0].weight`）。在 Gluon 中，`grad_req == 'write'` 标记可训练参数；在 PyTorch 中，只要模型没有缓冲，`state_dict()` 的键就与 `named_parameters()` 一致：
:end_tab:

:begin_tab:`tensorflow`
像 `sequential_2/residual_block/sequential/dense_1/kernel` 这样的路径刻画了层名直至 `kernel` 的路径（`net.layers[1].body.layers[0].kernel`）。由于默认层名带创建计数器，当路径必须跨脚本一致时，请传入显式的 `name=` 参数。没有缓冲时，`net.weights` 等于 `net.trainable_weights`：
:end_tab:

:begin_tab:`jax`
像 `('layers', 1, 'body', 'layers', 0, 'kernel')` 这样的路径元组与 `net.layers[1].body.layers[0].kernel` 互为镜像。只有可训练参数时，`nnx.state(net)` 与 `nnx.state(net, nnx.Param)` 一致：
:end_tab:
```{.python .input #parameters-state-memory-accessing-parameters-6}
%%tab mxnet
params = net.collect_params()
[name for name, p in params.items() if p.grad_req == 'write'] == list(params)
```

```{.python .input #parameters-state-memory-accessing-parameters-6}
%%tab pytorch
list(net.state_dict()) == [name for name, _ in net.named_parameters()]
```

```{.python .input #parameters-state-memory-accessing-parameters-6}
%%tab tensorflow
[v.path for v in net.weights] == [v.path for v in net.trainable_weights]
```

```{.python .input #parameters-state-memory-accessing-parameters-6}
%%tab jax
([path for path, _ in nnx.state(net).flat_state()]
 == [path for path, _ in params.flat_state()])
```

每个框架工具都在这些路径下遍历同一棵状态树。上面的等式之所以成立，只因为我们的残差 MLP 中每个张量碰巧都可训练——并非所有层都是如此。

### 参数与缓冲
:label:`subsec_params_buffers`

假设一个模型用从训练集一次性算出的逐特征均值与标准差来标准化输入。这些统计量必须存进检查点（否则推理时的预测就是错的）、随权重一起搬到 GPU，但优化器*绝*不能用梯度下降更新它们——它们是数据的统计量，不是学到的权重。把它们存成普通 Python 属性不行，因为模块遍历会忽略普通属性（:numref:`sec_model_construction`）。批归一化（:numref:`sec_batch_norm`、:cite:`Ioffe.Szegedy.2015`）依赖的正是同一类状态：训练前向传播时更新的滚动均值与方差，推理时施加。

这类持久的、不可训练的张量通常称为*缓冲*（buffer），每个框架都允许我们注册它们，使检查点与设备迁移包含它们，而优化器跳过它们。由此得到层内每个张量的三分法规则：若优化器应更新它，注册为*参数*；若检查点与设备迁移需要它而不需要梯度，注册为*缓冲*；若它只活一次前向/反向传播（如 :numref:`sec_backprop` 中反向传播缓存的中间激活），就留作普通局部变量。层宽之类的架构常数仍是普通 Python 属性。:numref:`tab_bg_tensor_kinds` 汇总了这些规则以备后查。

:The four kinds of value in a layer, and what the optimizer, a checkpoint and a device move do with each.
:label:`tab_bg_tensor_kinds`

| Kind | Example | Updated by the optimizer | Saved in checkpoints | Moved with the model |
|---|---|---|---|---|
| parameter | weights, biases | yes | yes | yes |
| buffer | input statistics, BatchNorm running means | no | yes | yes |
| plain attribute | layer widths | no | no | no |
| local variable | intermediate activations | no | no | no |

为作说明，我们构建一个 `Standardizer` 模块：先用预计算的逐特征均值与标准差把输入归一化，再施加一个线性层。

:begin_tab:`mxnet`
`gluon.Constant` 注册一个 `grad_req='null'` 的 `Parameter`。
:end_tab:

:begin_tab:`pytorch`
`self.register_buffer(name, tensor)` 注册一个不可训练的缓冲。
:end_tab:

:begin_tab:`tensorflow`
`self.add_weight(..., trainable=False)` 注册一个不可训练的变量。
:end_tab:

:begin_tab:`jax`
子类化 `nnx.Variable`（此处 `class Buffer(nnx.Variable)`）把缓冲与 `nnx.Param` 区分开。
:end_tab:
```{.python .input #parameters-state-memory-parameters-and-buffers-1}
%%tab mxnet
class Standardizer(nn.Block):
    def __init__(self, mean, std):
        super().__init__()
        self.mean = gluon.Constant(mean)
        self.std = gluon.Constant(std)
        self.out = nn.Dense(2)

    def forward(self, X):
        return self.out((X - self.mean.data()) / self.std.data())

sample = mnp.random.normal(0, 1, (100, 4)) * mnp.arange(1., 5.)
standardizer = Standardizer(sample.mean(axis=0), sample.std(axis=0))
standardizer.initialize()
standardizer(sample[:2])   # build the deferred Dense layer
list(standardizer.collect_params())
```

```{.python .input #parameters-state-memory-parameters-and-buffers-1}
%%tab pytorch
class Standardizer(nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer('mean', mean)
        self.register_buffer('std', std)
        self.out = nn.Linear(4, 2)

    def forward(self, X):
        return self.out((X - self.mean) / self.std)

sample = torch.randn(100, 4) * torch.arange(1., 5.)
standardizer = Standardizer(sample.mean(0), sample.std(0, correction=0))
list(standardizer.state_dict())
```

```{.python .input #parameters-state-memory-parameters-and-buffers-1}
%%tab tensorflow
class Standardizer(tf.keras.layers.Layer):
    def __init__(self, mean, std, **kwargs):
        super().__init__(**kwargs)
        self.mean = self.add_weight(
            shape=mean.shape, trainable=False, name='mean',
            initializer=tf.keras.initializers.Constant(mean))
        self.std = self.add_weight(
            shape=std.shape, trainable=False, name='std',
            initializer=tf.keras.initializers.Constant(std))
        self.out = tf.keras.layers.Dense(2)

    def call(self, X):
        return self.out((X - self.mean) / self.std)

sample = tf.random.normal((100, 4)) * tf.range(1., 5.)
standardizer = Standardizer(tf.reduce_mean(sample, 0),
                            tf.math.reduce_std(sample, 0))
_ = standardizer(sample[:2])   # build the Dense layer
[v.path for v in standardizer.weights]
```

```{.python .input #parameters-state-memory-parameters-and-buffers-1}
%%tab jax
class Buffer(nnx.Variable):
    pass

class Standardizer(nnx.Module):
    def __init__(self, mean, std, *, rngs):
        self.mean = Buffer(mean)
        self.std = Buffer(std)
        self.out = nnx.Linear(4, 2, rngs=rngs)

    def __call__(self, X):
        return self.out((X - self.mean) / self.std)

sample = jax.random.normal(rngs(), (100, 4)) * jnp.arange(1., 5.)
standardizer = Standardizer(sample.mean(0), sample.std(0), rngs=rngs)
[(path, value.shape) for path, value in nnx.state(standardizer).flat_state()]
```

检查可训练与不可训练的状态，确认检查点看到全部四个张量，而优化器只见线性层的权重与偏置：
```{.python .input #parameters-state-memory-parameters-and-buffers-2}
%%tab mxnet
{name: p.grad_req for name, p in standardizer.collect_params().items()}
```

```{.python .input #parameters-state-memory-parameters-and-buffers-2}
%%tab pytorch
[name for name, _ in standardizer.named_parameters()]
```

```{.python .input #parameters-state-memory-parameters-and-buffers-2}
%%tab tensorflow
([v.path for v in standardizer.trainable_weights],
 [v.path for v in standardizer.non_trainable_weights])
```

```{.python .input #parameters-state-memory-parameters-and-buffers-2}
%%tab jax
{'params': list(nnx.state(standardizer, nnx.Param)),
 'buffers': list(nnx.state(standardizer, Buffer))}
```


注册统治的不只是检查点与优化：dtype 转换（:numref:`sec_numerics`）与 GPU 迁移（:numref:`sec_use_gpu`）等整体模型操作遍历的是同一棵状态树，一并搬动参数与缓冲，而把未注册的普通属性留在原地。

## 训练内存

### 每参数的字节数

训练我们的残差 MLP 要多少内存？只看模型与优化器状态，内存随三个逐参数分量伸缩：参数本身、它的梯度、以及任何逐参数的优化器状态。普通的小批量 SGD 不保留状态，因此在 32 位浮点（fp32，每数 4 字节）下它每参数消耗 8 字节。Adam 为每个参数增加两个 fp32 张量：梯度与平方梯度的指数滑动平均。由于几乎所有大规模训练都跑 Adam 或其近亲，16 字节这个数字就是实际的基线：

| Training state                       | Precision | Bytes per parameter |
|--------------------------------------|-----------|---------------------|
| Weights                              | fp32      | 4                   |
| Gradients                            | fp32      | 4                   |
| Adam's average of the gradients      | fp32      | 4                   |
| Adam's average of their squares      | fp32      | 4                   |
| Total                                |           | 16                  |

这每参数 16 字节是一条严格的下限。它不包含前向传播为反向传播而保存的中间*激活*（随批量与序列长度增长）、临时的内核工作区，以及分配器的碎片——这些都在 :numref:`sec_use_gpu` 中直接在 GPU 上测量。对我们的残差 MLP，该基线算出来是：

```{.python .input #parameters-state-memory-counting-parameters-counting-bytes-1}
%%tab mxnet
params = net.collect_params()
n = sum(p.data().size for p in params.values())
weights = sum(p.data().size * p.data().dtype.itemsize
              for p in params.values())   # fp32: 4 bytes
grads, adam_state = weights, 2 * weights
print(f'{n} parameters: {(weights + grads + adam_state) / 2**20:.2f} MiB '
      'for weights + gradients + Adam state')
```

```{.python .input #parameters-state-memory-counting-parameters-counting-bytes-1}
%%tab pytorch
n = sum(p.numel() for p in net.parameters())
weights, grads, adam_state = 4 * n, 4 * n, 8 * n   # bytes, all fp32
print(f'{n} parameters: {(weights + grads + adam_state) / 2**20:.2f} MiB '
      'for weights + gradients + Adam state')
```

```{.python .input #parameters-state-memory-counting-parameters-counting-bytes-1}
%%tab tensorflow
n = net.count_params()
weights = sum(int(tf.size(v)) * tf.as_dtype(v.dtype).size
              for v in net.weights)   # fp32: 4 bytes
grads, adam_state = weights, 2 * weights
print(f'{n} parameters: {(weights + grads + adam_state) / 2**20:.2f} MiB '
      'for weights + gradients + Adam state')
```

```{.python .input #parameters-state-memory-counting-parameters-counting-bytes-1}
%%tab jax
leaves = jax.tree_util.tree_leaves(nnx.state(net, nnx.Param))
n = sum(x.size for x in leaves)
weights = sum(x.size * x.dtype.itemsize for x in leaves)   # fp32: 4 bytes
grads, adam_state = weights, 2 * weights
print(f'{n} parameters: {(weights + grads + adam_state) / 2**20:.2f} MiB '
      'for weights + gradients + Adam state')
```

手工复核这个计数：输入层贡献 $20 \times 64 + 64 = 1344$ 个参数，每个残差块贡献 $2 \times (64 \times 64 + 64) = 8320$，输出层再加 $64 \times 10 + 10 = 650$，总计 18,634 个参数。Adam 的优化器状态不只是一个表格里的理论条目：它是逐张量分配的真实内存，相当于再添两份完整模型：

```{.python .input #parameters-state-memory-counting-parameters-counting-bytes-2}
%%tab mxnet
trainer = gluon.Trainer(net.collect_params(), 'adam')
with autograd.record():
    loss = net(X).sum()
loss.backward()
trainer.step(batch_size=1)   # the updater allocates the moments here
trainer.save_states('adam.states')
state_bytes = os.path.getsize('adam.states')
os.remove('adam.states')
state_bytes, 8 * n
```

```{.python .input #parameters-state-memory-counting-parameters-counting-bytes-2}
%%tab pytorch
adam = torch.optim.Adam(net.parameters())
net(X).sum().backward()
adam.step()
moments = sum(t.numel() for state in adam.state.values()
              for t in state.values() if t.ndim > 0)
moments == 2 * n
```

```{.python .input #parameters-state-memory-counting-parameters-counting-bytes-2}
%%tab tensorflow
adam = tf.keras.optimizers.Adam()
with tf.GradientTape() as tape:
    loss = tf.reduce_sum(net(X))
grads = tape.gradient(loss, net.trainable_weights)
# the first step allocates the moments
adam.apply_gradients(zip(grads, net.trainable_weights))
moments = sum(int(tf.size(v)) for v in adam.variables
              if v.ndim > 0)   # skip step count and learning rate
moments == 2 * n
```

```{.python .input #parameters-state-memory-counting-parameters-counting-bytes-2}
%%tab jax
optimizer = nnx.Optimizer(net, optax.adam(1e-3), wrt=nnx.Param)
grads = nnx.grad(lambda model: model(X).sum())(net)
optimizer.update(net, grads)
moments = sum(x.size for x in jax.tree.leaves(optimizer.opt_state)
              if hasattr(x, 'ndim') and x.ndim > 0)
moments == 2 * n
```

:begin_tab:`mxnet`
Gluon 的 `Trainer` 拥有这份状态且不提供公开的遍历：在每个参数第一次更新时，其更新器创建两个与权重同形状的零数组。它提供 `save_states` 来序列化该状态，所以除少量打包开销外，文件里装的就是 Adam 的两个滚动平均：每参数 8 字节，再添两份模型。
:end_tab:

:begin_tab:`pytorch`
`Adam` 在第一次 `step()` 时为每个参数分配两个动量。
:end_tab:

:begin_tab:`tensorflow`
Keras 的 `Adam` 在第一次 `apply_gradients` 调用时为每个权重分配两个动量。
:end_tab:

:begin_tab:`jax`
`nnx.Optimizer` 在构造时、任何更新之前分配两个动量。
:end_tab:

对我们的微型 MLP，这一基线是可忽略的 0.28 MiB——这也是前几章我们几乎没想过内存的原因。然而把完全相同的算术放大到 80 亿参数的模型，无论批量多大，都会立刻撞上 128 GB。你或许指望 16 位*混合精度*训练（:numref:`sec_numerics`）把这个静态下限砍半。出人意料，它砍不掉：混合精度保留权重的 fp32 主副本与 fp32 的 Adam 动量，以免微小的更新在舍入中消失 :cite:`Micikevicius.Narang.Alben.ea.2018`，前向传播使用的 16 位值由它们转换而来。

### 不分配存储地计数
:label:`subsec_count_without_alloc`

上文的每个参数计数检视的都是已经分配好的张量。对 8B 模型，这个次序是反的：检查 32 GB 的权重能否装进 RAM，不应该要求先分配 32 GB。幸运的是，计数参数只需要形状与 dtype，而两者都纯粹由构造参数决定。考虑 Llama 3 8B 的输出投影：把 4,096 维的隐状态映射到 128,256 个词元（token）的 logits。其权重矩阵有 $4096 \times 128{,}256 = 525{,}336{,}576$ 个条目（fp32 下 2.1 GB）。下面我们在不分配其存储的情况下实例化并计数这一层。

:begin_tab:`mxnet`
带 `in_units` 构造的 `Dense` 层立即记录参数形状，但在 `initialize()` 运行之前不分配内存：
:end_tab:

:begin_tab:`pytorch`
在 `with torch.device('meta'):` 内构造模块会创建只携带形状与 dtype、不分配存储的 *meta* 张量：
:end_tab:

:begin_tab:`tensorflow`
未构建的 `Dense` 层不分配任何变量；其核形状 `(inputs, units)` 直接由输入宽度与 `head.units` 决定：
:end_tab:

:begin_tab:`jax`
`nnx.eval_shape` 抽象地追踪构造器，返回携带形状与 dtype、但零分配数组的 `jax.ShapeDtypeStruct` 叶子：
:end_tab:
```{.python .input #parameters-state-memory-counting-without-allocating-1}
%%tab mxnet
head = nn.Dense(128256, in_units=4096, use_bias=False)   # not initialized
n_head = sum(math.prod(p.shape) for p in head.collect_params().values())
print(head.weight, f'{n_head:,} parameters, '
      f'{4 * n_head / 1e9:.1f} GB in fp32')
```

```{.python .input #parameters-state-memory-counting-without-allocating-1}
%%tab pytorch
with torch.device('meta'):
    head = nn.Linear(4096, 128256, bias=False)   # shapes, no data
n_head = sum(p.numel() for p in head.parameters())
print(head.weight.device, f'{n_head:,} parameters, '
      f'{4 * n_head / 1e9:.1f} GB in fp32')
```

```{.python .input #parameters-state-memory-counting-without-allocating-1}
%%tab tensorflow
head = tf.keras.layers.Dense(128256, use_bias=False)   # not built
n_head = 4096 * head.units   # kernel shape: (inputs, units)
print(head.weights, f'{n_head:,} parameters, '
      f'{4 * n_head / 1e9:.1f} GB in fp32')
```

```{.python .input #parameters-state-memory-counting-without-allocating-1}
%%tab jax
key = d2l.get_key()   # drawn outside the abstract trace
head = nnx.eval_shape(lambda: nnx.Linear(
    4096, 128256, use_bias=False, rngs=nnx.Rngs(key)))
leaves = jax.tree.leaves(nnx.state(head, nnx.Param))
n_head = sum(x.size for x in leaves)
print(leaves, f'{n_head:,} params, {4 * n_head / 1e9:.1f} GB in fp32')
```

:begin_tab:`pytorch`
要在加载检查点前物化一个 meta 设备模型、而不把时间浪费在随机初始化上，调用 `to_empty(device=...)` 再 `load_state_dict`：
:end_tab:
```{.python .input #parameters-state-memory-counting-without-allocating-2}
%%tab pytorch
with torch.device('meta'):
    clone = nn.Sequential(nn.Linear(20, 64), ResidualBlock(64),
                          ResidualBlock(64), nn.Linear(64, 10))
clone = clone.to_empty(device='cpu')   # memory, no values yet
clone.load_state_dict(net.state_dict())
torch.equal(clone(X), net(X))
```

对 8B 模型的每一层运行同样的抽象检视，即可得到它精确的 80 亿参数量与 128 GB 的训练下限，而一个字节的张量内存都不必分配。

## 共享与冻结的参数

### 绑定的参数

一个参数张量可以在网络中扮演多个角色。经典例子来自语言建模（:numref:`sec_language-model`）：模型从词表 $V$ 读取词元并预测下一个词元。其输入*嵌入*（embedding）是一张 $|V| \times d$ 的查找表，第 $v$ 行是词元 $v$ 的 $d$ 维表示；其输出头把 $d$ 维隐状态投影回 $|V|$ 个词元 logits——另一张几何完全相同、语义也对应的 $|V| \times d$ 表。把两层*绑定*（tie）到同一个共享权重矩阵，可省去 $|V| \times d$ 个参数，且常能改善泛化 :cite:`Press.Wolf.2017,Inan.Khosravi.Socher.2017`：作为输入可互换的词元，自然应当作为输出获得相近的分数，而权重绑定强制了单一的统一词元几何。内存节省可以非常可观：在 GPT-2 small :cite:`Radford.Wu.Child.ea.2019` 中，绑定的 $50257 \times 768$ 表占该模型 1.24 亿参数中的约 3,860 万，几乎是全网络的三分之一。

![一个权重矩阵 W、两个调用点：嵌入按词元 id 查找一行，输出头乘以它的转置以产生 logits。绑定意味着两者指向同一个张量，因此两处使用的梯度都累加到同一处。](../img/bg-weight-tying.svg)
:label:`fig_bg_weight-tying`

:numref:`fig_bg_weight-tying` 画出了两个调用点。我们在一个迷你语言模型 `ToyLM`（100 词元词表、隐藏宽度 $d = 16$）上验证这些机制。

:begin_tab:`mxnet`
Gluon 把 `Dense` 的权重存为 `(outputs, inputs)`，因此 `head` 与 `emb` 形状恰为 $(|V|, d)$，`share_parameters` 把它们别名到同一个 `Parameter`：
:end_tab:

:begin_tab:`pytorch`
赋值 `self.head.weight = self.emb.weight` 把两层别名到同一个 `nn.Parameter` 张量：
:end_tab:

:begin_tab:`tensorflow`
一个轻量的 `TiedHead` 层用 `tf.transpose(self.emb.embeddings)` 乘以隐状态，不创建第二个变量：
:end_tab:

:begin_tab:`jax`
`nnx.Embed.attend(h)` 直接用 `self.emb` 嵌入表的转置投影隐状态：
:end_tab:
```{.python .input #parameters-state-memory-tied-parameters-1}
%%tab mxnet
class ToyLM(nn.Block):
    def __init__(self, vocab_size, d):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d)
        self.body = nn.Dense(d, flatten=False)
        self.head = nn.Dense(vocab_size, use_bias=False, flatten=False)

    def forward(self, tokens):
        return self.head(npx.relu(self.body(self.emb(tokens))))

lm = ToyLM(vocab_size=100, d=16)
lm.initialize()
lm.head.share_parameters(lm.emb.collect_params())   # one tensor, two roles
tokens = mnp.random.randint(0, 100, (2, 8))
lm(tokens)
lm.head.weight is lm.emb.weight
```

```{.python .input #parameters-state-memory-tied-parameters-1}
%%tab pytorch
class ToyLM(nn.Module):
    def __init__(self, vocab_size, d, tied=True):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d)
        self.body = nn.Linear(d, d)
        self.head = nn.Linear(d, vocab_size, bias=False)
        if tied:
            self.head.weight = self.emb.weight   # one tensor, two roles

    def forward(self, tokens):
        return self.head(torch.relu(self.body(self.emb(tokens))))

lm = ToyLM(vocab_size=100, d=16)
lm.head.weight is lm.emb.weight
```

```{.python .input #parameters-state-memory-tied-parameters-1}
%%tab tensorflow
class TiedHead(tf.keras.layers.Layer):
    def __init__(self, emb, **kwargs):
        super().__init__(**kwargs)
        self.emb = emb   # reuse the embedding layer; create nothing

    def call(self, h):
        return tf.matmul(h, self.emb.embeddings, transpose_b=True)

class ToyLM(tf.keras.Model):
    def __init__(self, vocab_size, d, tied=True, **kwargs):
        super().__init__(**kwargs)
        self.emb = tf.keras.layers.Embedding(vocab_size, d)
        self.body = tf.keras.layers.Dense(d)
        self.head = (TiedHead(self.emb) if tied else
                     tf.keras.layers.Dense(vocab_size, use_bias=False))

    def call(self, tokens):
        return self.head(tf.nn.relu(self.body(self.emb(tokens))))

lm = ToyLM(vocab_size=100, d=16)
tokens = tf.random.uniform((2, 8), 0, 100, dtype=tf.int32)
_ = lm(tokens)   # build
[(v.path, tuple(v.shape)) for v in lm.weights]
```

```{.python .input #parameters-state-memory-tied-parameters-1}
%%tab jax
class ToyLM(nnx.Module):
    def __init__(self, vocab_size, d, tied=True, *, rngs):
        self.tied = tied
        self.emb = nnx.Embed(vocab_size, d, rngs=rngs)
        self.body = nnx.Linear(d, d, rngs=rngs)
        self.head = None if tied else nnx.Linear(
            d, vocab_size, use_bias=False, rngs=rngs)

    def __call__(self, tokens):
        h = nnx.relu(self.body(self.emb(tokens)))
        if self.tied:
            return self.emb.attend(h)   # the embedding table, used as the head
        return self.head(h)

lm = ToyLM(vocab_size=100, d=16, rngs=rngs)
tokens = jax.random.randint(rngs(), (2, 8), 0, 100)
[(path, value.shape)
 for path, value in nnx.state(lm, nnx.Param).flat_state()]
```

共享矩阵会被数一次还是两次？我们把绑定模型与未绑定版本对比。

:begin_tab:`mxnet`
`collect_params()` 列出的两个名字指向同一个 `Parameter` 对象，因此按 `id(p)` 去重（`Trainer` 内部正是这样做的）会把该表只数一次：
:end_tab:
```{.python .input #parameters-state-memory-tied-parameters-2}
%%tab mxnet
untied = ToyLM(vocab_size=100, d=16)   # no share_parameters: its own head
untied.initialize()
untied(tokens)

def n_unique(net):
    unique = {id(p): p for p in net.collect_params().values()}
    return sum(p.data().size for p in unique.values())

(n_unique(lm), n_unique(untied))
```

```{.python .input #parameters-state-memory-tied-parameters-2}
%%tab pytorch
untied = ToyLM(vocab_size=100, d=16, tied=False)
(sum(p.numel() for p in lm.parameters()),
 sum(p.numel() for p in untied.parameters()))
```

```{.python .input #parameters-state-memory-tied-parameters-2}
%%tab tensorflow
untied = ToyLM(vocab_size=100, d=16, tied=False)
_ = untied(tokens)
(lm.count_params(), untied.count_params())
```

```{.python .input #parameters-state-memory-tied-parameters-2}
%%tab jax
untied = ToyLM(vocab_size=100, d=16, tied=False, rngs=rngs)
(sum(x.size for x in jax.tree.leaves(nnx.state(lm, nnx.Param))),
 sum(x.size for x in jax.tree.leaves(nnx.state(untied, nnx.Param))))
```

绑定模型含 $1600 + 272 = 1872$ 个参数（一张嵌入表加主体层），而未绑定版本多出第二张 $100 \times 16$ 表，共 3,472 个参数。

:begin_tab:`mxnet, pytorch`
`collect_params()` 与 `state_dict()` 都保留两个键（`emb.weight` 与 `head.weight`）指向共享存储（下方打印的 PyTorch `named_parameters()` 只列出共享张量一次）：
:end_tab:
```{.python .input #parameters-state-memory-tied-parameters-3}
%%tab mxnet
cp = lm.collect_params()
(cp['emb.weight'] is cp['head.weight'], list(cp))
```

```{.python .input #parameters-state-memory-tied-parameters-3}
%%tab pytorch
sd = lm.state_dict()
(sd['emb.weight'].data_ptr() == sd['head.weight'].data_ptr(),
 [name for name, _ in lm.named_parameters()])
```

反向传播中一个张量被使用两次时会发生什么？由多元链式法则，每个调用点贡献自己的梯度项，两笔贡献相加成共享张量的梯度。记 $\mathbf{W}_\textrm{emb}$ 与 $\mathbf{W}_\textrm{head}$ 为未绑定模型中初始化为与绑定矩阵 $\mathbf{W}$ 相同值的两个表，两个模型计算完全相同的函数，且满足

$$\frac{\partial L}{\partial \mathbf{W}} =
\frac{\partial L}{\partial \mathbf{W}_\textrm{emb}} +
\frac{\partial L}{\partial \mathbf{W}_\textrm{head}}.$$

我们把绑定的权重复制进未绑定模型，在同一批上比较梯度，以数值验证这一恒等式：

```{.python .input #parameters-state-memory-tied-parameters-4}
%%tab mxnet
up = untied.collect_params()
for name, p in lm.collect_params().items():
    up[name].set_data(p.data())   # same values, separate tensors
with autograd.record():
    lm(tokens).sum().backward()
with autograd.record():
    untied(tokens).sum().backward()
bool(mnp.abs(lm.emb.weight.grad()
             - (untied.emb.weight.grad()
                + untied.head.weight.grad())).max() < 1e-6)
```

```{.python .input #parameters-state-memory-tied-parameters-4}
%%tab pytorch
untied.load_state_dict(lm.state_dict())   # same values, separate tensors
tokens = torch.randint(0, 100, (2, 8))
lm(tokens).sum().backward()
untied(tokens).sum().backward()
torch.allclose(lm.emb.weight.grad,
               untied.emb.weight.grad + untied.head.weight.grad)
```

```{.python .input #parameters-state-memory-tied-parameters-4}
%%tab tensorflow
untied.set_weights(lm.get_weights()   # tied values, head kernel materialized
                   + [tf.transpose(lm.emb.embeddings)])
with tf.GradientTape() as tape:
    loss = tf.reduce_sum(lm(tokens))
g_tied = tape.gradient(loss, lm.emb.embeddings)
with tf.GradientTape() as tape:
    loss = tf.reduce_sum(untied(tokens))
g_emb, g_head = tape.gradient(
    loss, [untied.emb.embeddings, untied.head.kernel])
g_emb = tf.convert_to_tensor(g_emb)   # densify the embedding-lookup gradient
bool(tf.reduce_max(tf.abs(g_tied - (g_emb + tf.transpose(g_head)))) < 1e-5)
```

```{.python .input #parameters-state-memory-tied-parameters-4}
%%tab jax
untied.emb.embedding[...] = lm.emb.embedding
untied.body.kernel[...] = lm.body.kernel
untied.body.bias[...] = lm.body.bias
untied.head.kernel[...] = lm.emb.embedding.T
g_tied = nnx.grad(lambda model: model(tokens).sum())(lm)
g_untied = nnx.grad(lambda model: model(tokens).sum())(untied)
jnp.allclose(g_tied['emb']['embedding'],
             g_untied['emb']['embedding'] + g_untied['head']['kernel'].T)
```

### 冻结的参数
:label:`subsec_freezing`

在新任务上微调预训练网络（:numref:`sec_fine_tuning`）时，常见策略是保持预训练骨干不动、只训练一个全新的输出头，从而同时大幅削减数据需求与优化器内存。把参数锁住、挡住梯度更新称为*冻结*（freezing）。下面我们冻结一个新建残差 MLP 除输出头外的所有层，只留下 18,634 个参数中的 650 个可训练。

:begin_tab:`mxnet`
`finetune[:-1].setattr('grad_req', 'null')` 在整个骨干子树上禁用梯度计算：
:end_tab:

:begin_tab:`pytorch`
对骨干参数设 `p.requires_grad = False` 把它们排除出梯度累加：
:end_tab:

:begin_tab:`tensorflow`
设 `layer.trainable = False` 把该层的变量从 `trainable_weights` 移到 `non_trainable_weights`：
:end_tab:

:begin_tab:`jax`
在 NNX 中，一个 `trainable` 过滤器选出输出头（`layers[3]`），并传给 `nnx.grad` 与 `nnx.Optimizer(..., wrt=trainable)`：
:end_tab:
```{.python .input #parameters-state-memory-freezing-parameters-1}
%%tab mxnet
finetune = nn.Sequential()
finetune.add(nn.Dense(64), ResidualBlock(64),
             ResidualBlock(64), nn.Dense(10))
finetune.initialize()
finetune(X)
finetune[:-1].setattr('grad_req', 'null')

(sum(p.data().size for p in finetune.collect_params().values()
     if p.grad_req == 'write'),
 sum(p.data().size for p in finetune.collect_params().values()))
```

```{.python .input #parameters-state-memory-freezing-parameters-1}
%%tab pytorch
finetune = nn.Sequential(nn.Linear(20, 64), ResidualBlock(64),
                         ResidualBlock(64), nn.Linear(64, 10))
for p in finetune[:-1].parameters():
    p.requires_grad = False

(sum(p.numel() for p in finetune.parameters() if p.requires_grad),
 sum(p.numel() for p in finetune.parameters()))
```

```{.python .input #parameters-state-memory-freezing-parameters-1}
%%tab tensorflow
finetune = tf.keras.Sequential([tf.keras.layers.Dense(64), ResidualBlock(64),
                                ResidualBlock(64), tf.keras.layers.Dense(10)])
_ = finetune(X)   # build
for layer in finetune.layers[:-1]:
    layer.trainable = False

(sum(int(tf.size(v)) for v in finetune.trainable_weights),
 finetune.count_params())
```

```{.python .input #parameters-state-memory-freezing-parameters-1}
%%tab jax
finetune = nnx.Sequential(nnx.Linear(20, 64, rngs=rngs),
                          ResidualBlock(64, rngs=rngs),
                          ResidualBlock(64, rngs=rngs),
                          nnx.Linear(64, 10, rngs=rngs))

trainable = nnx.All(nnx.Param, lambda path, _: path[:2] == ('layers', 3))

def count(state):
    return sum(x.size for x in jax.tree.leaves(state))

n_train = count(nnx.state(finetune, trainable))
(n_train, count(nnx.state(finetune, nnx.Param)))
```

走一步 Adam 现在应只更新输出头，而其余各层保持不动。我们在该步前后检查每一个参数。

```{.python .input #parameters-state-memory-freezing-parameters-2}
%%tab mxnet
head_trainer = gluon.Trainer(finetune.collect_params(), 'adam',
                             {'learning_rate': 0.1})
before = {name: p.data().copy()
          for name, p in finetune.collect_params().items()}
with autograd.record():
    loss = finetune(X).sum()
loss.backward()
head_trainer.step(batch_size=1)
{name: bool((p.data() != before[name]).any())
 for name, p in finetune.collect_params().items()}
```

```{.python .input #parameters-state-memory-freezing-parameters-2}
%%tab pytorch
head_opt = torch.optim.Adam(
    (p for p in finetune.parameters() if p.requires_grad), lr=0.1)
before = [p.clone() for p in finetune.parameters()]
finetune(X).sum().backward()
head_opt.step()
[not torch.equal(b, p) for b, p in zip(before, finetune.parameters())]
```

```{.python .input #parameters-state-memory-freezing-parameters-2}
%%tab tensorflow
head_opt = tf.keras.optimizers.Adam(learning_rate=0.1)
before = [tf.identity(v) for v in finetune.weights]
with tf.GradientTape() as tape:
    loss = tf.reduce_sum(finetune(X))
head_opt.apply_gradients(zip(tape.gradient(loss, finetune.trainable_weights),
                             finetune.trainable_weights))
[not bool(tf.reduce_all(b == v)) for b, v in zip(before, finetune.weights)]
```

```{.python .input #parameters-state-memory-freezing-parameters-2}
%%tab jax
head_opt = nnx.Optimizer(finetune, optax.adam(0.1), wrt=trainable)
before = nnx.to_pure_dict(nnx.state(finetune, nnx.Param))
grads = nnx.grad(lambda model: model(X).sum(),
                 argnums=nnx.DiffState(0, trainable))(finetune)
head_opt.update(finetune, grads)
stepped = nnx.to_pure_dict(nnx.state(finetune, nnx.Param))
jax.tree_util.tree_map(lambda a, b: bool((a != b).any()), before, stepped)
```

只有输出头的权重与偏置改变了，且优化器只为这 650 个可训练参数分配了 Adam 动量。
冻结带有两个不易察觉的陷阱，两者都不报错。第一，冻结参数*不会*收回已经分配的优化器状态。如果一个 Adam 优化器是对全部参数构建的、并且已经走过步，那么即使某层之后才被冻结，它仍继续为每个参数持有 8 字节的滚动动量：对 18,634 个参数无伤大雅，但在 80 亿参数的规模上代价高昂（练习中会探讨）。

第二个陷阱更容易被忽视：冻结挡住的是梯度，但有些层状态会*不经过*梯度而自行变化。具体而言，批归一化（:numref:`sec_batch_norm`）在训练模式下于*前向传播*中更新其滚动均值与方差，完全绕开优化器。因此，冻结 BatchNorm 层的可训练权重是否也锁住其滚动统计量，取决于框架。下面我们把一个偏移过的批次送进训练模式下的冻结 BatchNorm 层，完全不做优化器步，然后检查其滚动均值是否漂移。

```{.python .input #parameters-state-memory-freezing-parameters-4}
%%tab mxnet
bn = nn.BatchNorm()
bn.initialize()
bn(mnp.zeros((8, 4)))           # the first call builds the deferred shapes
bn.gamma.grad_req = 'null'
bn.beta.grad_req = 'null'
before = bn.running_mean.data().copy()
x = mnp.random.normal(0, 1, (8, 4)) + 3
x.attach_grad()   # autograd needs a leaf; all Parameters are frozen
with autograd.record():
    bn(x).sum().backward()      # training mode: the statistics update
bool((bn.running_mean.data() == before).all())
```

```{.python .input #parameters-state-memory-freezing-parameters-4}
%%tab pytorch
bn = nn.BatchNorm1d(4)
for p in bn.parameters():
    p.requires_grad = False
before = bn.running_mean.clone()
bn(torch.randn(8, 4) + 3)          # training mode: the statistics update
torch.allclose(bn.running_mean, before)
```

```{.python .input #parameters-state-memory-freezing-parameters-4}
%%tab tensorflow
bn = tf.keras.layers.BatchNormalization(momentum=0.9, epsilon=1e-5)
_ = bn(tf.zeros((8, 4)), training=True)   # build, then freeze
bn.trainable = False
before = tf.identity(bn.moving_mean)
_ = bn(tf.random.normal((8, 4)) + 3, training=True)
bool(tf.reduce_all(bn.moving_mean == before))
```

```{.python .input #parameters-state-memory-freezing-parameters-4}
%%tab jax
bn = nnx.BatchNorm(4, use_running_average=False, momentum=0.9,
                   use_fast_variance=False, rngs=rngs)
before = bn.mean[...]
bn(jax.random.normal(rngs(), (8, 4)) + 3)   # training mode
bool(jnp.allclose(bn.mean, before))
```

:begin_tab:`mxnet`
滚动均值动了。冻结参数梯度（`grad_req='null'`）与把层切到评估模式（`use_global_stats=True`）是两回事。微调时锁定 BatchNorm 层需要两者都设。
:end_tab:

:begin_tab:`pytorch`
滚动均值动了。冻结参数梯度（`requires_grad=False`）与把层切到评估模式（`bn.eval()`）是两回事。微调时锁定 BatchNorm 层需要两者都设。
:end_tab:

:begin_tab:`jax`
滚动均值动了。冻结参数梯度（一个 `nnx.Param` 过滤器）与把层切到评估模式（`use_running_average=True`）是两回事。微调时锁定 BatchNorm 层需要两者都设。
:end_tab:

:begin_tab:`tensorflow`
Keras 把 `BatchNormalization` 当作特例：`bn.trainable = False` 会同时强制其滚动统计量进入推理模式；但对其他有状态层（如 dropout），`trainable` 与 `training=False` 仍是相互独立的开关。
:end_tab:
本节检视过的每个参数（绑定的、冻结的、或求平均的）都始于框架提供的初始值。下一节我们考察这些初始值如何选取，以及如何在整个模块树上控制初始化。

## 小结

模型的持久状态构成一棵命名的张量树，注册决定了哪些框架操作能看到每个张量：优化器更新*参数*，而检查点与设备迁移还包含*缓冲*（无梯度的持久张量，如滚动统计量），未注册的属性被静默跳过。用 Adam 以 fp32 训练需要每参数 16 字节的基线（权重、梯度与两个 Adam 动量；8B 模型即 128 GB），之后才计入激活；抽象的形状检视让我们无需分配内存即可算出这类预算。权重绑定把一个张量别名到多个角色，因此只被数一次，并收到所有调用点梯度的和；冻结停止梯度更新，但不释放既有的优化器状态，也不必然阻止前向传播对 BatchNorm 滚动统计量的更新。

## 练习

1. [code] **滚动统计量。** 本题只需要关于 :numref:`sec_batch_norm` 批归一化层的一个事实，即下面的更新。训练模式下该层用小批量均值 $\hat{\boldsymbol{\mu}}_\mathcal{B}$ 与方差归一化，每个训练步把滚动均值 $\bar{\boldsymbol{\mu}}$ 更新为

   $$\bar{\boldsymbol{\mu}} \leftarrow \rho\, \bar{\boldsymbol{\mu}} + (1 - \rho)\, \hat{\boldsymbol{\mu}}_\mathcal{B}.$$

    1. 新建的层从 $\bar{\boldsymbol{\mu}} = \mathbf{0}$ 出发。预测该层在训练模式下处理 $k$ 个批次（每个批次在每个特征上的小批量均值均为 3）之后的 $\bar{\boldsymbol{\mu}}$。在 4 个特征的新建层上、不做任何优化器步，检验 $k = 1, 5, 20$ 的预测，并读出该层默认使用的 $\rho$。
    1. 假设你把 $\bar{\boldsymbol{\mu}}$ 注册成可训练参数并移除了上面的更新。训练损失发给 $\bar{\boldsymbol{\mu}}$ 的梯度是什么？此时训练损失与评估准确率相对未改动的模型如何？
    1. 找出一个只含 $\bar{\boldsymbol{\mu}}$ 的损失，使其以学习率 $\eta$ 在每个小批量上的梯度步重现被移除的更新，并给出与 $\rho$ 匹配的 $\eta$。

2. [code] **内存占用。** 写一个辅助函数，对 `net` 的每个顶层块报告其状态条目数，以及在训练全部参数、fp32 Adam 下的字节数。
    1. 哪个块占大头？输出宽度达到多少时输出层会超过一个残差块？
    1. 在两个残差块之间插入一个作用于 64 个隐藏特征的批归一化层。扩展辅助函数，使其正确计入该层的滚动统计量，并报告每个块每条目的字节数。对哪些块，字节占比高于条目占比？对哪些块更低？解释两个方向。

:begin_tab:`mxnet`
3. [code] **绑定与冻结。** 考虑本节绑定的 `ToyLM`。
    1. 设 `lm.emb.weight.grad_req = 'null'`。头怎么了？还剩多少可训练参数？这说明绑定与冻结之间的相互作用是什么？
    1. 从 `lm` 的值出发，构建一个嵌入保持不动、头部自适应的模型，并在一步优化器之后验证这两个性质。与完全可训练的 `lm` 相比，它存储与训练各多少参数？
:end_tab:

:begin_tab:`pytorch`
3. [code] **绑定与冻结。** 考虑本节绑定的 `ToyLM`。
    1. 冻结 `lm.emb.weight` 但不动 `lm.head`。还剩多少可训练参数？这说明绑定与冻结之间的相互作用是什么？
    1. 从 `lm` 的值出发，构建一个嵌入保持不动、头部自适应的模型，并在一步优化器之后验证这两个性质。与完全可训练的 `lm` 相比，它存储与训练各多少参数？
:end_tab:

:begin_tab:`tensorflow`
3. [code] **绑定与冻结。** 考虑本节绑定的 `ToyLM`。
    1. 设 `lm.emb.trainable = False` 但不动 `lm.head`。还剩多少可训练参数？头还能自适应吗？这说明绑定与冻结之间的相互作用是什么？
    1. 从 `lm` 的值出发，构建一个嵌入保持不动、头部自适应的模型，并在一步优化器之后验证这两个性质。与完全可训练的 `lm` 相比，它存储与训练各多少参数？
:end_tab:

:begin_tab:`jax`
3. [code] **绑定与冻结。** 考虑本节绑定的 `ToyLM`。
    1. 把嵌入表排除在可训练过滤器之外，例如用 `nnx.All(nnx.Param, nnx.Not(nnx.PathContains('emb')))`，并把过滤器传给 `nnx.grad` 与 `nnx.Optimizer`。训练了多少参数？头还能自适应吗？这说明绑定与冻结之间的相互作用是什么？
    1. 从 `lm` 的值出发，构建一个嵌入保持不动、头部自适应的模型，并在一次更新之后验证这两个性质。与完全可训练的 `lm` 相比，它存储与训练各多少参数？
:end_tab:

4. **微调内存。** 某语言模型有 80 亿参数。其输出层是一个 $4096 \times 128{,}256$ 的矩阵，不与嵌入绑定。所有状态为 fp32，优化器为 Adam。
    1. 训练全部参数时，权重、梯度与 Adam 的滚动平均共占多少字节？仅这份状态就要占满多少块 80 GB GPU？
    1. 冻结除输出层外的一切，并只对输出层构建优化器。现在持久状态占多少字节？能装进一块 80 GB GPU 吗？
    1. 假如换一种做法：对全部参数构建的优化器在冻结前走了一步、之后保留。还剩多少字节被占用？状态还装得下吗？

[Discussions](https://d2l.discourse.group/t/36753)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §5.2]{.kicker}

参数、状态与内存<br>**状态树 · 可训练参数 vs. 缓冲 · 每参数 16 B 的 Adam 下限 · 权重绑定 · 冻结**
:::
:::

::: {.slide title="为什么 8B 模型在批量 1 之前就需要 128 GB"}
[系统内存预算]{.kicker}

::: {.cols .vc}
::: {.col}
- **四份全精度副本（$16\text{ B/参数}$）：** `fp32` Adam 存储权重 $\mathbf{w}$（$4\text{ B}$）、梯度 $\mathbf{g}$（$4\text{ B}$）、一阶动量 $\mathbf{m}$（$4\text{ B}$）与二阶动量 $\mathbf{v}$（$4\text{ B}$）。
- **8B 参数的静态下限：** $8 \times 10^9 \times 16\text{ B} = 128\text{ GB}$，在载入任何输入批次之前就已超过 `80 GB` GPU。
- **为什么必须通晓状态树：** 内存预算、保存检查点与冻结层，都要求跟踪状态树中的每个张量。
:::

::: {.col .fig .big}
@fig:ch05-bg-adam-16b-floor
:::
:::
:::

::: {.slide title="运行示例：双块残差 MLP"}
[构建状态树]{.kicker}

::: {.cols .vc}
::: {.col}
- 在一个紧凑的残差 MLP（$20 \to 64 \to$ 两个 $64$ 宽的残差块 $\to 10$，含 6 个线性层与 12 个参数张量）上检视状态遍历：

@-parameters-state-memory-accessing-parameters-1
:::

::: {.col .fig}
@fig:ch05-bg-state-tree-paths
:::
:::
:::

::: {.slide title="按状态树中的路径访问参数" except="tensorflow"}
[树遍历]{.kicker}

::: {.cols .vc}
::: {.col}
- 整树迭代器把每个叶子连同其在树中的路径一起给出：

@parameters-state-memory-accessing-parameters-5

@parameters-state-memory-accessing-parameters-6
:::

::: {.col .fig}
@fig:ch05-bg-state-tree-paths
:::
:::
:::

::: {.slide title="按状态树中的路径访问参数" only="tensorflow"}
[树遍历]{.kicker}

- 整树迭代器把每个叶子连同其在树中的路径一起给出：

@parameters-state-memory-accessing-parameters-5

::: {.cols .vc}
::: {.col}
@parameters-state-memory-accessing-parameters-6
:::

::: {.col .fig}
@fig:ch05-bg-state-tree-paths
:::
:::
:::

::: {.slide title="层内张量的三分类"}
[参数 vs. 缓冲]{.kicker}

::: {.cols .vc}
::: {.col}
- **参数：** 由优化器更新、存入检查点、搬到 GPU（$\mathbf{W}, \mathbf{b}, \mathbf{g}$）。
- **已注册的缓冲：** 被优化器跳过，但存入检查点并随模型迁移/转换（特征 $\boldsymbol{\mu}, \boldsymbol{\sigma}$、BatchNorm 滚动统计量）。
- **普通属性：** 对检查点与设备迁移不可见；绝不要把持久张量存成普通 Python 属性。
:::

::: {.col .fig .big}
@fig:ch05-bg-four-tensor-kinds
:::
:::
:::

::: {.slide title="在 Standardizer 中注册不可训练的缓冲"}
[代码中的缓冲]{.kicker}

::: {.cols .vc}
::: {.col}
- `Standardizer` 层把训练集统计量 $\boldsymbol{\mu}$ 与 $\boldsymbol{\sigma}$ 注册为不可训练的缓冲。
:::

::: {.col .fig}
@fig:ch05-bg-standardizer-buffer
:::
:::
:::

::: {.slide title="带两个缓冲的 Standardizer 层"}
[代码中的缓冲]{.kicker}

::: {.cols .vc}
::: {.col}
@-parameters-state-memory-parameters-and-buffers-1
:::

::: {.col .narrow}
@!parameters-state-memory-parameters-and-buffers-1
:::
:::
:::

::: {.slide title="检查点包含缓冲；优化器跳过缓冲"}
[过滤状态树]{.kicker}

::: {.cols .vc}
::: {.col}
- 把完整状态树与可训练参数对照，确认 `mean` 与 `std` 会上磁盘、上 GPU，而优化器只更新 `weight` 与 `bias`：

@parameters-state-memory-parameters-and-buffers-2
:::

::: {.col .fig}
@fig:ch05-bg-standardizer-buffer
:::
:::
:::

::: {.slide title="核算残差 MLP 的参数与字节数"}
[内存算术]{.kicker}

可以在纸面上解析地核算残差 MLP 的参数量，并按每参数 16 字节的 `fp32` Adam 法则换算成字节：

| 层组 | 参数公式（$W + b$） | 参数量 | `fp32` Adam 状态（$16\text{ B/参数}$） |
|:---|:---|---:|---:|
| **输入层（`0`）** | $20 \times 64 + 64$ | $1{,}344$ | $21{,}504\text{ B}$ |
| **残差块（`1`、`2`）** | $2 \times [2 \times (64 \times 64 + 64)]$ | $16{,}640$ | $266{,}240\text{ B}$ |
| **输出头（`3`）** | $64 \times 10 + 10$ | $650$ | $10{,}400\text{ B}$ |
| **整网合计** | **12 个参数张量** | **$18{,}634$** | **$298{,}144\text{ B}$（$0.28\text{ MiB}$）** |

@!parameters-state-memory-counting-parameters-counting-bytes-1
:::

::: {.slide title="验证 Adam 分配两份完整模型副本" except="jax"}
[优化器状态的分配]{.kicker}

::: {.cols .vc}
::: {.col}
- Adam 为每个参数保留一阶与二阶滚动动量（$\mathbf{m}$ 与 $\mathbf{v}$），额外增加 $2 \times 18{,}634 = 37{,}268$ 个浮点数（$8\text{ B/参数}$）：

@parameters-state-memory-counting-parameters-counting-bytes-2
:::

::: {.col .fig}
@fig:ch05-bg-lazy-adam-moments
:::
:::
:::

::: {.slide title="验证 Adam 分配两份完整模型副本" only="jax"}
[优化器状态的分配]{.kicker}

::: {.cols .vc}
::: {.col}
- Adam 为每个参数保留一阶与二阶滚动动量（$\mathbf{m}$ 与 $\mathbf{v}$），额外增加 $2 \times 18{,}634 = 37{,}268$ 个浮点数（$8\text{ B/参数}$）：

@parameters-state-memory-counting-parameters-counting-bytes-2
:::

::: {.col .fig}
@fig:ch05-bg-lazy-adam-moments@jax
:::
:::
:::

::: {.slide title="零分配地抽象计数参数"}
[Meta 设备与形状追踪]{.kicker}

::: {.cols .vc}
::: {.col}
- 框架仅凭形状与 dtype 抽象地追踪构造器——审计 Llama 3 8B 的 $525.3\text{M}$ 参数（`2.1 GB`）输出头时**零字节**分配：

@parameters-state-memory-counting-without-allocating-1
:::

::: {.col .fig}
@fig:ch05-bg-meta-shape-trace
:::
:::
:::

::: {.slide title="在目标硬件上物化 meta 设备模型" only="pytorch"}
[零浪费的检查点加载]{.kicker}

::: {.cols .vc}
::: {.col}
- 在 `torch.device('meta')` 上构造、并在 `load_state_dict` 前调用 `to_empty(device=...)`，跳过被浪费的 CPU 随机初始化：

@parameters-state-memory-counting-without-allocating-2
:::

::: {.col .fig}
@fig:ch05-bg-meta-shape-trace
:::
:::
:::

::: {.slide title="权重绑定：一个参数张量、多个角色"}
[共享参数]{.kicker}

语言模型经一张 $|V| \times d$ 嵌入表把输入词元 id 映到 $d$ 维向量，再经一个 $|V| \times d$ 输出头把最终的 $d$ 维向量投影回 $|V|$ 个词元 logits：

::: {.cols .vc}
::: {.col}
- **共享的语义几何：** 把两层绑定到**完全相同**的 $|V| \times d$ 张量，强制统一的词元表示并省去 $|V| \times d$ 个参数。
- **巨大的内存节省：** GPT-2 small（$|V|=50{,}257, d=768$）中，绑定的表占 $124\text{M}$ 参数中的 $38.6\text{M}$（整网的 $31\%$）。
:::

::: {.col .fig}
![](../img/bg-weight-tying.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="在迷你语言模型中实现权重绑定"}
[代码中的绑定]{.kicker}

::: {.cols .vc}
::: {.col}
@-parameters-state-memory-tied-parameters-1
:::

::: {.col .narrow}
- 在 `ToyLM`（$|V| = 100, d = 16$）中，输出投影是输入嵌入表的别名，因此表只存一份：

@!parameters-state-memory-tied-parameters-1
:::
:::
:::

::: {.slide title="绑定的张量被去重、只数一次"}
[参数去重]{.kicker}

::: {.cols .vc}
::: {.col}
- 树遍历器对共享存储去重，$100 \times 16 = 1{,}600$ 的嵌入表只被数一次（绑定 $1{,}872$ vs. 未绑定 $3{,}472$）：

@parameters-state-memory-tied-parameters-2
:::

::: {.col .fig}
@fig:ch05-bg-tied-dedup-grad
:::
:::
:::

::: {.slide title="所有调用点的梯度求和进绑定的张量"}
[多元链式法则]{.kicker}

::: {.cols .vc}
::: {.col}
$$\frac{\partial L}{\partial \mathbf{W}} = \frac{\partial L}{\partial \mathbf{W}_{\text{emb}}} + \frac{\partial L}{\partial \mathbf{W}_{\text{head}}}$$

@parameters-state-memory-tied-parameters-4
:::

::: {.col .fig}
@fig:ch05-bg-tied-dedup-grad
:::
:::
:::

::: {.slide title="为迁移学习冻结参数"}
[选择性优化]{.kicker}

在小数据集上微调预训练骨干时，我们**冻结**骨干权重、只训练输出头（残差 MLP 中 $18{,}634$ 个参数里的 $650$ 个）：

@parameters-state-memory-freezing-parameters-1
:::

::: {.slide title="冻结之后只有头部在训练" layout="tall-output"}
[选择性优化]{.kicker}

::: {.cols .vc}
::: {.col}
@-parameters-state-memory-freezing-parameters-2
:::

::: {.col .narrow}
@!parameters-state-memory-freezing-parameters-2
:::
:::
:::

::: {.slide title="冻结参数的两个静默陷阱"}
[冻结的系统隐患]{.kicker}

::: {.cols .vc}
::: {.col}
@parameters-state-memory-freezing-parameters-4

- **陷阱 1：** 除非优化器只覆盖未冻结的参数，Adam 动量（$8\text{ B/参数}$）会一直留在内存里。
- **陷阱 2：** 训练模式下，BatchNorm 层在前向传播中仍可更新滚动均值/方差缓冲，除非切到评估模式。
:::

::: {.col .fig}
@fig:ch05-bg-freezing-pitfalls
:::
:::
:::

::: {.slide title="概念自查：内存预算与参数共享"}
[概念自查]{.kicker}

就 80 亿参数的语言模型（`fp32`、Adam、输出头 $4096 \times 128{,}256 \approx 525\text{M}$ 参数）检验你的理解：

1. 假设你冻结整个 8B 骨干、只留 $525\text{M}$ 参数的输出头，并只对头部构建 Adam。`fp32` 下需要多少持久状态内存？能装进单块 `80 GB` GPU 吗？
2. 若改为对全部 8B 参数构建 Adam、跑 1 个热身步、*然后*在不重建优化器的情况下冻结骨干呢？
3. 若两层共享一个权重矩阵 $\mathbf{W}$，而你经嵌入层冻结了 $\mathbf{W}$，`self.head` 还能自适应吗？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **约 $38.3\text{ GB}$（装进一块 80 GB GPU）：** 全部 8B 权重需 $32\text{ GB}$，而 $525\text{M}$ 头部的梯度与 Adam 动量只需 $12 \times 0.525\text{B} = 6.3\text{ GB}$。
2. **约 $98.1\text{ GB}$（80 GB 上 OOM）：** Adam 保留第 1 步分配的 $64\text{ GB}$ 动量（$32\text{ GB 权重} + 64\text{ GB 动量} + 2.1\text{ GB 头部梯度}$）。
3. **不能：** `self.emb.weight` 与 `self.head.weight` 别名到同一个参数张量，冻结一者即冻结两个角色。
:::
:::

::: {.slide title="小结：参数、状态与内存"}
[要点]{.kicker}

::: {.cols .vc}
::: {.col}
- **参数 vs. 缓冲：** 两者都会上检查点、上 GPU，而优化器只更新可训练参数。
- **静态内存与 meta 计数：** `fp32` Adam 每参数 $16\text{ B}$（8B 即 `128 GB`）；meta 设备以零物理分配审计精确的字节预算。
- **权重绑定与冻结：** 共享张量只数一次、各调用点梯度求和；冻结需要过滤优化器并把 BatchNorm 切到评估模式。
:::

::: {.col .fig .big}
@fig:ch05-bg-state-summary
:::
:::
:::
