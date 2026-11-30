```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 模块与模型构建
:label:`sec_model_construction`

:numref:`sec_mlp-implementation` 中的多层感知机只有四个参数数组，小到可以手工管理。真实世界的架构要复杂得多。一个现代的计算机视觉残差网络堆叠几十上百层，而像 Llama 3 8B 这样的语言模型 :cite:`Grattafiori.Dubey.Jauhri.ea.2024` 在 32 个相同的 transformer 块中容纳 80 亿参数，把权重摊在 291 个独立的数组上。每一个数组都必须到达优化器、被写进检查点、并搬到 GPU 上。更糟的是，漏掉一个数组不会引发任何语法错误：它只是沉默地停留在未训练或未保存的状态。

深度学习框架用一个递归抽象解决这一簿记问题：*模块*（module）。一个模块可以表示单个层、一组层或整个模型。它拥有参数、拥有子模块，并定义一个从输入映射到输出的前向计算。由于模块可以嵌套在其他模块内，任何架构都构成一棵模块树（:numref:`fig_blocks`）。只要每个子模块都被正确地*注册*（register）到其父模块，每个框架都会通过遍历这棵树发现所有参数。

本节是动手实践，已经构建过自定义模块的读者可以略读基础部分。但不要跳过注册的工作原理以及它如何静默失败——那种 bug 出了名地容易踩到。我们还将展示如何编写自定义前向计算（如残差连接）、惰性初始化如何即时推断形状，以及如何把架构超参数分离进一个紧凑的配置对象。后续小节复用同一棵树的遍历来计数参数（:numref:`sec_parameters`）、初始化权重（:numref:`sec_init_param`）、保存检查点（:numref:`sec_read_write`）与把模型放上 GPU（:numref:`sec_use_gpu`）。

![本节末尾将构建的残差 MLP 的模块树。每条边携带父模块注册子模块时所用的名字，从根到某参数的路径即该参数的名字，此处为 `1.body.0.weight`。块 2 到 4 与块 1 相同。](../img/bg-module-names.svg)
:label:`fig_blocks`

```{.python .input #model-construction-modules-and-model-construction}
%%tab mxnet
from dataclasses import dataclass
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
npx.set_np()
```

```{.python .input #model-construction-modules-and-model-construction}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #model-construction-modules-and-model-construction}
%%tab tensorflow
from dataclasses import dataclass
import tensorflow as tf
```

```{.python .input #model-construction-modules-and-model-construction}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #model-construction-modules-and-model-construction-1}
%%tab pytorch, jax
from dataclasses import dataclass
```

## 模块抽象

### Sequential 容器与注册表

自 :numref:`sec_oo-design` 以来我们写的每个模型都是模块：`d2l.Module` 子类化各框架的基类模块。组装层流水线最快的方式是*顺序容器*（sequential container），它把子模块按先后链在一起。下面构建一个带 256 个 ReLU 单元隐藏层、10 个输出的 MLP，与 :numref:`sec_mlp-implementation` 一致，并传入每例 20 个特征、含两个样本的小批量。

:begin_tab:`mxnet`
在 Gluon 中基类是 `nn.Block`，`nn.Sequential` 经 `add` 添加层，`initialize()` 在首次调用前准备参数（:numref:`sec_lazy_init`）。
:end_tab:

:begin_tab:`pytorch`
在 PyTorch 中基类是 `nn.Module`，`nn.Sequential` 把作为参数传入的层链在一起。
:end_tab:

:begin_tab:`tensorflow`
在 Keras 中基类是 `tf.keras.layers.Layer`（训练方法在 `tf.keras.Model` 上），`tf.keras.Sequential` 把层的列表链在一起。
:end_tab:

:begin_tab:`jax`
在 Flax NNX 中基类是 `nnx.Module`，`nnx.Sequential` 链起其参数，层在构造时用 `rngs` 分配参数。
:end_tab:
```{.python .input #model-construction-the-module-abstraction-1}
%%tab mxnet
net = nn.Sequential()
net.add(nn.Dense(256, activation='relu', in_units=20))
net.add(nn.Dense(10, in_units=256))
net.initialize()

X = mnp.random.uniform(size=(2, 20))
net(X).shape
```

```{.python .input #model-construction-the-module-abstraction-1}
%%tab pytorch
net = nn.Sequential(nn.Linear(20, 256), nn.ReLU(), nn.Linear(256, 10))

X = torch.rand(2, 20)
net(X).shape
```

```{.python .input #model-construction-the-module-abstraction-1}
%%tab tensorflow
net = tf.keras.Sequential([tf.keras.layers.Dense(256, activation='relu'),
                           tf.keras.layers.Dense(10)])

X = tf.random.uniform((2, 20))
net(X).shape
```

```{.python .input #model-construction-the-module-abstraction-1}
%%tab jax
rngs = nnx.Rngs(d2l.get_key())
net = nnx.Sequential(nnx.Linear(20, 256, rngs=rngs), nnx.relu,
                     nnx.Linear(256, 10, rngs=rngs))

X = jax.random.uniform(d2l.get_key(), (2, 20))
net(X).shape
```

在幕后，容器把子模块存进一个有序的*注册表*（registry），把名字映射到子模块，其前向传播按插入顺序遍历这张表。

:begin_tab:`mxnet`
打印该块会显示以索引（`0`、`1`）为键的子模块。
:end_tab:

:begin_tab:`pytorch`
`named_children` 产出 `(名字, 模块)` 对（`'0'`、`'1'`、`'2'`）。
:end_tab:

:begin_tab:`tensorflow`
Keras 把子模块存进 `net.layers`，并自动生成名字。
:end_tab:

:begin_tab:`jax`
`nnx.state(net, nnx.Param)` 按 `layers` 中的路径列出每个参数。
:end_tab:
```{.python .input #model-construction-the-module-abstraction-2}
%%tab mxnet
net
```

```{.python .input #model-construction-the-module-abstraction-2}
%%tab pytorch
dict(net.named_children())
```

```{.python .input #model-construction-the-module-abstraction-2}
%%tab tensorflow
net.layers
```

```{.python .input #model-construction-the-module-abstraction-2}
%%tab jax
[(path, value.shape)
 for path, value in nnx.state(net, nnx.Param).flat_state()]
```

对模型的每次树遍历都从这张注册表出发。为优化器收集参数、把权重序列化到磁盘、把张量搬到 GPU，全都递归穿过已注册的子模块，直达每个叶子参数。对这些操作而言，一个未注册的层形同不存在。

### 模块类的子类

顺序容器能干净地处理线性链，但许多架构会分支、合并或复用组件。对超出直链的一切，我们子类化框架的基类模块并实现两个方法：创建子模块的构造器，以及指定数据如何流经它们的前向方法。

:begin_tab:`mxnet`
在 Gluon 中前向方法是 `forward`。
:end_tab:

:begin_tab:`pytorch`
在 PyTorch 中前向方法是 `forward`。
:end_tab:

:begin_tab:`tensorflow`
在 Keras 中前向方法是 `call`。
:end_tab:

:begin_tab:`jax`
在 Flax NNX 中前向方法是 `__call__`。
:end_tab:

还是同一个 MLP：

```{.python .input #model-construction-the-module-abstraction-3}
%%tab mxnet
class MLP(nn.Block):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Dense(256, activation='relu', in_units=20)
        self.out = nn.Dense(10, in_units=256)

    def forward(self, X):
        return self.out(self.hidden(X))
```

```{.python .input #model-construction-the-module-abstraction-3}
%%tab pytorch
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(20, 256)
        self.out = nn.Linear(256, 10)

    def forward(self, X):
        return self.out(F.relu(self.hidden(X)))
```

```{.python .input #model-construction-the-module-abstraction-3}
%%tab tensorflow
class MLP(tf.keras.Model):
    def __init__(self):
        super().__init__()
        self.hidden = tf.keras.layers.Dense(256, activation='relu')
        self.out = tf.keras.layers.Dense(10)

    def call(self, X):
        return self.out(self.hidden(X))
```

```{.python .input #model-construction-the-module-abstraction-3}
%%tab jax
class MLP(nnx.Module):
    def __init__(self, rngs):
        self.hidden = nnx.Linear(20, 256, rngs=rngs)
        self.out = nnx.Linear(256, 10, rngs=rngs)

    def __call__(self, X):
        return self.out(nnx.relu(self.hidden(X)))
```

实例化 `MLP` 并调用 `net(X)` 会分派到我们自定义的前向方法，把 $2 \times 20$ 的输入批 `X` 映射成形状 `(2, 10)` 的输出张量：

:begin_tab:`mxnet`
在 MXNet 中，先调用 `net.initialize()` 创建参数。
:end_tab:

:begin_tab:`jax`
在 JAX 中，构造器需要一个显式的 `nnx.Rngs`。
:end_tab:

```{.python .input #model-construction-the-module-abstraction-4}
%%tab mxnet
net = MLP()
net.initialize()
net(X).shape
```

```{.python .input #model-construction-the-module-abstraction-4}
%%tab pytorch
net = MLP()
net(X).shape
```

```{.python .input #model-construction-the-module-abstraction-4}
%%tab tensorflow
net = MLP()
net(X).shape
```

```{.python .input #model-construction-the-module-abstraction-4}
%%tab jax
net = MLP(nnx.Rngs(d2l.get_key()))
net(X).shape
```

幕后有两个机制在承担重活。第一，`self.hidden = ...` 并非普通的 Python 属性存储：基类模块经 `__setattr__` 拦截赋值，发现值是一个模块，就以属性名（`hidden` 与 `out`）注册它。正是这一自动注册，让两个层的参数得以到达优化器。第二，我们从不需写 backward 方法：自动微分（:numref:`sec_autograd`）直接从前向传播执行的运算推导梯度。

始终以 `net(X)` 的方式调用模块。

:begin_tab:`mxnet, pytorch`
直接调用 `forward` 会跳过 `__call__` 运行的钩子（:numref:`sec_repro`）。
:end_tab:

:begin_tab:`tensorflow`
直接调用 `call` 会跳过 `__call__`，后者在首次调用时构建延迟变量（:numref:`sec_lazy_init`）。
:end_tab:

## 模块容器
:label:`subsec_model-construction-sequential`

### 编写一个容器

顺序容器只有两个职责：添加每个子模块时注册它，并按顺序把输入传递给它们。自己实现一个最小版本，能弄清注册究竟如何工作——以及会在哪里出错。

```{.python .input #model-construction-sequential-and-friends-containers-1}
%%tab mxnet
class MySequential(nn.Block):
    def __init__(self):
        super().__init__()
        self._layers = []  # The registry holds weak references

    def add(self, block):
        self._layers.append(block)
        self.register_child(block)

    def forward(self, X):
        for block in self._layers:
            X = block(X)
        return X
```

```{.python .input #model-construction-sequential-and-friends-containers-1}
%%tab pytorch
class MySequential(nn.Module):
    def __init__(self, *args):
        super().__init__()
        for idx, module in enumerate(args):
            self.add_module(str(idx), module)

    def forward(self, X):
        for module in self.children():
            X = module(X)
        return X
```

```{.python .input #model-construction-sequential-and-friends-containers-1}
%%tab tensorflow
class MySequential(tf.keras.Model):
    def __init__(self, *args):
        super().__init__()
        self.modules = args

    def call(self, X):
        for module in self.modules:
            X = module(X)
        return X
```

```{.python .input #model-construction-sequential-and-friends-containers-1}
%%tab jax
class MySequential(nnx.Module):
    def __init__(self, *modules):
        self.modules = nnx.List(modules)

    def __call__(self, X):
        for module in self.modules:
            X = module(X)
        return X
```

:begin_tab:`mxnet`
`register_child` 把块加入注册表（其中存弱引用，所以 `self._layers` 让块保持存活）。
:end_tab:

:begin_tab:`pytorch`
`add_module` 以字符串索引注册每个子模块，`children()` 按插入顺序遍历注册表。
:end_tab:

:begin_tab:`tensorflow`
Keras 的 `__setattr__` 自动扫描 Python 列表、元组与字典内部，跟踪 `self.modules` 中的每个层。
:end_tab:

:begin_tab:`jax`
`nnx.List` 把模块序列包装成 `modules` 之下受图跟踪的容器。
:end_tab:
我们自定义的 `MySequential` 行为与内置容器完全一致：

```{.python .input #model-construction-sequential-and-friends-containers-2}
%%tab mxnet
net = MySequential()
net.add(nn.Dense(256, activation='relu', in_units=20))
net.add(nn.Dense(10, in_units=256))
net.initialize()
net(X).shape
```

```{.python .input #model-construction-sequential-and-friends-containers-2}
%%tab pytorch
net = MySequential(nn.Linear(20, 256), nn.ReLU(), nn.Linear(256, 10))
net(X).shape
```

```{.python .input #model-construction-sequential-and-friends-containers-2}
%%tab tensorflow
net = MySequential(tf.keras.layers.Dense(256, activation='relu'),
                   tf.keras.layers.Dense(10))
net(X).shape
```

```{.python .input #model-construction-sequential-and-friends-containers-2}
%%tab jax
rngs = nnx.Rngs(d2l.get_key())
net = MySequential(nnx.Linear(20, 256, rngs=rngs), nnx.relu,
                   nnx.Linear(256, 10, rngs=rngs))
net(X).shape
```

### 普通列表里的层

如果不熟悉模块注册的人那样，把层存进普通的 Python `list` 会发生什么？前向传播仍能遍历这个列表，但普通 `list` 不是模块。框架还会发现其中的层吗？

:begin_tab:`mxnet`
下面的块把层保存在普通列表里。`net.initialize()` 遍历注册表，够不到它们，因此我们只能手动初始化每一层，前向传播才跑得起来：
:end_tab:

:begin_tab:`tensorflow`
在 Keras 中，普通列表正是持有层堆叠的常规方式，因为属性扫描会深入列表内部：
:end_tab:

```{.python .input #model-construction-sequential-and-friends-containers-3}
%%tab mxnet
class PlainListMLP(nn.Block):
    def __init__(self):
        super().__init__()
        self.layers = [nn.Dense(256, activation='relu', in_units=20),
                       nn.Dense(10, in_units=256)]
        for layer in self.layers:
            layer.initialize()  # By hand: net.initialize() cannot see them

    def forward(self, X):
        for layer in self.layers:
            X = layer(X)
        return X

net = PlainListMLP()
net(X).shape, len(net.collect_params())
```

```{.python .input #model-construction-sequential-and-friends-containers-3}
%%tab pytorch
class PlainListMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = [nn.Linear(20, 256), nn.ReLU(), nn.Linear(256, 10)]

    def forward(self, X):
        for layer in self.layers:
            X = layer(X)
        return X

net = PlainListMLP()
net(X).shape, sum(p.numel() for p in net.parameters())
```

```{.python .input #model-construction-sequential-and-friends-containers-3}
%%tab tensorflow
class ListMLP(tf.keras.Model):
    def __init__(self):
        super().__init__()
        self.blocks = [tf.keras.layers.Dense(256, activation='relu'),
                       tf.keras.layers.Dense(10)]

    def call(self, X):
        for block in self.blocks:
            X = block(X)
        return X

net = ListMLP()
net(X).shape, sum(int(tf.size(v)) for v in net.trainable_variables)
```

```{.python .input #model-construction-sequential-and-friends-containers-3}
%%tab jax
class PlainListMLP(nnx.Module):
    def __init__(self, rngs):
        self.layers = [nnx.Linear(20, 256, rngs=rngs),
                       nnx.Linear(256, 10, rngs=rngs)]  # Plain list

    def __call__(self, X):
        return self.layers[1](nnx.relu(self.layers[0](X)))

try:
    net = PlainListMLP(nnx.Rngs(d2l.get_key()))
except ValueError as e:
    print(str(e).split(' of Pytree')[0])  # The rest lists the repairs
```

:begin_tab:`mxnet`
前向传播成功，可 `collect_params()` 是空的。完全空的参数字典会让 `Trainer` 立刻失败，而*部分*注册的模型（外层是属性、内层藏在普通列表里）则在训练中静默失败。我们在这样的模型上走一步 SGD，检查哪些权重动了：
:end_tab:

:begin_tab:`pytorch`
前向传播成功，可 `net.parameters()` 是空的，因为 `__setattr__` 把普通 Python `list` 当作普通属性而非模块容器。比完全空的模型（`torch.optim.SGD` 会拒绝它）更糟的是*部分*注册的模型：外层是属性、内层藏在普通列表里。我们走一步 SGD，检查哪些权重动了：
:end_tab:

:begin_tab:`tensorflow`
由于 Keras 会扫描赋给属性的 Python 列表内部，全部 $7{,}946$ 个参数（$20 \cdot 256 + 256 + 256 \cdot 10 + 10$）都被自动跟踪。相反，Keras 禁止的结构性错误是模型*已经构建之后*再附加新层：
:end_tab:

:begin_tab:`jax`
当普通 Python 列表持有模块时，NNX 在构造处立即抛出 `ValueError`，并点名 `nnx.List` 是修法，因此部分注册的模型根本无法被静默构造出来：
:end_tab:
```{.python .input #model-construction-layers-in-a-plain-list-1}
%%tab mxnet
class PartlyRegisteredMLP(nn.Block):
    def __init__(self):
        super().__init__()
        self.first = nn.Dense(256, activation='relu', in_units=20)
        self.blocks = [nn.Dense(256, activation='relu', in_units=256)
                       for _ in range(2)]  # Plain list
        for block in self.blocks:
            block.initialize()  # By hand, as before
        self.last = nn.Dense(10, in_units=256)

    def forward(self, X):
        X = self.first(X)
        for block in self.blocks:
            X = block(X)
        return self.last(X)
```

```{.python .input #model-construction-layers-in-a-plain-list-1}
%%tab pytorch
class PartlyRegisteredMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Linear(20, 256)
        self.blocks = [nn.Linear(256, 256), nn.Linear(256, 256)]  # Plain list
        self.last = nn.Linear(256, 10)

    def forward(self, X):
        X = F.relu(self.first(X))
        for block in self.blocks:
            X = F.relu(block(X))
        return self.last(X)
```

:begin_tab:`mxnet, pytorch`
要看训练中哪些层真正在动，把 `PartlyRegisteredMLP` 的全部四个权重矩阵快照进 `before`，对 `net(X).sum()` 做一次反向传播加一步 SGD，再把每层的权重与 `before` 比较：
:end_tab:

```{.python .input #model-construction-layers-in-a-plain-list-2}
%%tab mxnet
net = PartlyRegisteredMLP()
net.initialize()
layers = [net.first, *net.blocks, net.last]
before = [layer.weight.data().copy() for layer in layers]
trainer = gluon.Trainer(net.collect_params(), 'sgd', {'learning_rate': 0.1})
with autograd.record():
    loss = net(X).sum()
loss.backward()
trainer.step(batch_size=1)
[bool((b != layer.weight.data()).any()) for b, layer in zip(before, layers)]
```

```{.python .input #model-construction-layers-in-a-plain-list-2}
%%tab pytorch
net = PartlyRegisteredMLP()
layers = [net.first, *net.blocks, net.last]
before = [layer.weight.clone() for layer in layers]
optimizer = torch.optim.SGD(net.parameters(), lr=0.1)
net(X).sum().backward()
optimizer.step()
[not torch.equal(b, layer.weight) for b, layer in zip(before, layers)]
```

:begin_tab:`mxnet`
只有外层的权重更新了。反向传播穿过 `self.blocks` 到达了 `self.first`，但 `Trainer` 从未收到列表里的参数（尽管 `collect_params()` 会打印警告）。用 `register_child` 注册每个子模块即可修复该 bug：
:end_tab:

:begin_tab:`pytorch`
只有外层的权重更新了，而且没有一个警告或错误。反向传播穿过 `self.blocks` 到达了 `self.first`，但优化器从未见到中间各层。把列表包进 `nn.ModuleList`（字典用 `nn.ModuleDict`）即可正确注册每个子模块：
:end_tab:
```{.python .input #model-construction-sequential-and-friends-containers-4}
%%tab mxnet
class RegisteredListMLP(PlainListMLP):
    def __init__(self):
        super().__init__()
        for layer in self.layers:
            self.register_child(layer)

net = RegisteredListMLP()
net(X).shape, sum(p.data().size for p in net.collect_params().values())
```

```{.python .input #model-construction-sequential-and-friends-containers-4}
%%tab pytorch
class ModuleListMLP(PlainListMLP):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(self.layers)

net = ModuleListMLP()
net(X).shape, sum(p.numel() for p in net.parameters())
```

```{.python .input #model-construction-sequential-and-friends-containers-4}
%%tab tensorflow
try:
    net.head = tf.keras.layers.Dense(2)  # net is built: too late
except ValueError as e:
    print(str(e)[:70].rsplit(' ', 1)[0], '...')
```

```{.python .input #model-construction-sequential-and-friends-containers-4}
%%tab jax
class ListMLP(PlainListMLP):
    def __init__(self, rngs):
        self.layers = nnx.List([nnx.Linear(20, 256, rngs=rngs),
                                nnx.Linear(256, 10, rngs=rngs)])

net = ListMLP(nnx.Rngs(d2l.get_key()))
state = nnx.state(net, nnx.Param)
net(X).shape, sum(x.size for _, x in state.flat_state())
```

:begin_tab:`mxnet`
现在全部 $7{,}946$ 个参数都已注册。在 Gluon 中，经属性赋值、`nn.Sequential` 或 `register_child` 注册子模块。
:end_tab:

:begin_tab:`pytorch`
现在全部 $7{,}946$ 个参数都已注册。直链用 `nn.Sequential`；只要 `forward` 方法手动循环或索引子模块，就用 `nn.ModuleList` 或 `nn.ModuleDict`。
:end_tab:

:begin_tab:`tensorflow`
Keras 要求所有层在 `__init__` 或 `build` 中挂载；从属性可达的任何层（包括列表或字典内部的）都会被自动跟踪。
:end_tab:

:begin_tab:`jax`
用 `nnx.List`（映射用 `nnx.Dict`），全部 $7{,}946$ 个参数干净地完成注册。
:end_tab:
## 前向计算

由于模块的前向方法就是普通的 Python 代码，它可以调用任意的张量运算、循环、条件与跳转路径。我们用这种灵活性实现一个残差连接，然后看看框架编译训练步时会带来哪些约束。

### 残差连接

最简单的、广泛使用的非直链架构是*残差连接*（residual connection），它把块的输入直接加到输出上 :cite:`He.Zhang.Ren.ea.2016*1`。记 $f$ 为块的*主体*（body，这里是两层全连接层中间夹一个 ReLU），块计算

$$\mathbf{y} = \mathbf{x} + f(\mathbf{x}).$$

只要 $f(\mathbf{x}) = \mathbf{0}$，块就退化为恒等映射，让信号干净地穿过深层堆叠，而每个块只学一个精修量 $f(\mathbf{x})$，而非从零重建表示。:numref:`sec_resnet` 的 ResNet 架构依赖的正是这一模式。任何框架都不需要为残差连接内置特殊层：在自定义模块里，它就是一行 `X + self.body(X)`：

```{.python .input #model-construction-forward-is-just-python-1}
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
```

```{.python .input #model-construction-forward-is-just-python-1}
%%tab pytorch
class ResidualBlock(nn.Module):
    def __init__(self, num_hiddens):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(num_hiddens, num_hiddens), nn.ReLU(),
            nn.Linear(num_hiddens, num_hiddens))

    def forward(self, X):
        return X + self.body(X)
```

```{.python .input #model-construction-forward-is-just-python-1}
%%tab tensorflow
class ResidualBlock(tf.keras.layers.Layer):
    def __init__(self, num_hiddens, **kwargs):
        super().__init__(**kwargs)
        self.body = tf.keras.Sequential([
            tf.keras.layers.Dense(num_hiddens, activation='relu'),
            tf.keras.layers.Dense(num_hiddens)])

    def call(self, X):
        return X + self.body(X)
```

```{.python .input #model-construction-forward-is-just-python-1}
%%tab jax
class ResidualBlock(nnx.Module):
    def __init__(self, num_hiddens, *, rngs):
        self.body = nnx.Sequential(
            nnx.Linear(num_hiddens, num_hiddens, rngs=rngs), nnx.relu,
            nnx.Linear(num_hiddens, num_hiddens, rngs=rngs))

    def __call__(self, X):
        return X + self.body(X)
```

![一个残差块。输入分成两路：主体 Linear、ReLU、Linear 与恒等路径，两路经相加汇合。](../img/bg-residual-block.svg)
:label:`fig_bg_residual-block`

:numref:`fig_bg_residual-block` 画出了接线方式。把 $\mathbf{x}$ 与 $f(\mathbf{x})$ 相加要求两者形状一致，因此残差块只取单一的隐藏宽度 `num_hiddens`。

:begin_tab:`tensorflow`
Keras 在层被构建时才推断输入宽度，因此约束落在调用者身上：列数不是 `num_hiddens` 的输入会让相加失败。
:end_tab:

```{.python .input #model-construction-forward-is-just-python-2}
%%tab mxnet
block = ResidualBlock(24)
block.initialize()
block(mnp.random.normal(size=(2, 24))).shape
```

```{.python .input #model-construction-forward-is-just-python-2}
%%tab pytorch
block = ResidualBlock(24)
block(torch.randn(2, 24)).shape
```

```{.python .input #model-construction-forward-is-just-python-2}
%%tab tensorflow
block = ResidualBlock(24)
block(tf.random.normal((2, 24))).shape
```

```{.python .input #model-construction-forward-is-just-python-2}
%%tab jax
block = ResidualBlock(24, rngs=nnx.Rngs(d2l.get_key()))
X24 = jax.random.normal(d2l.get_key(), (2, 24))
block(X24).shape
```

前向方法还可以依赖既非输入也非可训练参数的值。标量常数可以作为普通的 Python 属性存放；而从数据跟踪而来的张量（如输入的滚动统计量）则必须存入检查点、随模型跨设备迁移，但不被优化器更新。:numref:`subsec_params_buffers` 讲述如何注册这类不可训练的*缓冲*（buffer）。

### 急切执行与编译执行

到目前为止，我们的前向传播像普通 Python 一样逐条执行运算。为了消除 Python 开销并融合运算，框架可以只对计算做一次追踪，之后的调用重放编译好的图。这种加速是有代价的：编译执行限制了前向传播中依赖数据的 Python 控制流。

:begin_tab:`mxnet, pytorch`
Gluon 的 `Block` 与 PyTorch 的 `nn.Module` 默认都是*急切*（eager）执行，逐条运行 Python 语句，因此依赖数据的控制流用起来与 NumPy 相同（图编译在 :numref:`chap_performance` 中讲）。
:end_tab:

:begin_tab:`tensorflow`
直接调用是急切执行的，但 `d2l.Trainer` 用 `tf.function` 编译训练步：在无具体值的符号张量上对 `call` 追踪一次。由于 Keras 不在 `Layer.call` 内应用 AutoGraph，以张量值为条件的 Python `while` 循环会在追踪时失败：
:end_tab:

:begin_tab:`jax`
直接调用是急切执行的，但 `d2l.Trainer` 用 `nnx.jit` 编译训练步：在只携带形状与 dtype、不携带值的抽象*追踪器*（tracer）上对 `__call__` 追踪一次。在 Python `while` 循环里对追踪器做分支会报错：
:end_tab:
```{.python .input #model-construction-forward-is-just-python-4}
%%tab tensorflow
class HalvingNet(tf.keras.Model):
    def __init__(self):
        super().__init__()
        self.proj = tf.keras.layers.Dense(24)

    def call(self, X):
        X = self.proj(X)
        while tf.reduce_sum(tf.abs(X)) > 1:  # Depends on the values of X
            X = X / 2
        return tf.reduce_sum(X)

net = HalvingNet()
print(net(X))
try:
    tf.function(net)(X)
except tf.errors.OperatorNotAllowedInGraphError as e:
    print(type(e).__name__)
```

```{.python .input #model-construction-forward-is-just-python-4}
%%tab jax
class HalvingNet(nnx.Module):
    def __init__(self, rngs):
        self.proj = nnx.Linear(20, 24, rngs=rngs)

    def __call__(self, X):
        X = self.proj(X)
        while jnp.abs(X).sum() > 1:  # Depends on the values of X
            X = X / 2
        return X.sum()

net = HalvingNet(nnx.Rngs(d2l.get_key()))
print(net(X))
try:
    nnx.jit(lambda net, X: net(X))(net, X)
except jax.errors.TracerBoolConversionError as e:
    print(type(e).__name__)
```

:begin_tab:`tensorflow, jax`
急切执行能运行依赖数据的循环，而追踪会拒绝把符号张量或追踪器转成 Python `bool`（需要 `tf.while_loop` 或 `jax.lax.while_loop`）。对静态模型结构的循环，比如遍历 `self.modules`，则在追踪时干净地展开。
:end_tab:
## 惰性初始化
:label:`sec_lazy_init`

### 来自数据的形状

许多层的库允许层在构造时只指定输出维度，而从第一个小批量推断输入宽度。

:begin_tab:`mxnet`
首次前向传播之前，`nn.Dense(256)` 创建输入维度未知的参数占位符 `-1`：
:end_tab:

:begin_tab:`pytorch`
首次前向传播之前，`nn.LazyLinear(256)` 持有一个尚无形状的 `UninitializedParameter`：
:end_tab:

:begin_tab:`tensorflow`
首次调用之前，`Dense(256)` 根本没有分配任何变量：
:end_tab:

:begin_tab:`jax`
NNX 的层要求显式的输入与输出宽度，并在 `__init__` 中立即分配参数。
:end_tab:
```{.python .input #model-construction-lazy-initialization-shapes-from-data-1}
%%tab mxnet
net = nn.Sequential()
net.add(nn.Dense(256, activation='relu'))
net.add(nn.Dense(10))
{name: p.shape for name, p in net.collect_params().items()}
```

```{.python .input #model-construction-lazy-initialization-shapes-from-data-1}
%%tab pytorch
net = nn.Sequential(nn.LazyLinear(256), nn.ReLU(), nn.LazyLinear(10))
net[0].weight
```

```{.python .input #model-construction-lazy-initialization-shapes-from-data-1}
%%tab tensorflow
net = tf.keras.Sequential([tf.keras.layers.Dense(256, activation='relu'),
                           tf.keras.layers.Dense(10)])
net.weights
```

:begin_tab:`mxnet, pytorch, tensorflow`
把第一个小批量 `X` 送进网络，形状便逐层级联，物化每个权重张量：
:end_tab:
```{.python .input #model-construction-lazy-initialization-shapes-from-data-2}
%%tab mxnet
net.initialize()
net(X)
{name: p.shape for name, p in net.collect_params().items()}
```

```{.python .input #model-construction-lazy-initialization-shapes-from-data-2}
%%tab pytorch
net(X)
net[0].weight.shape
```

```{.python .input #model-construction-lazy-initialization-shapes-from-data-2}
%%tab tensorflow
net(X)
[w.shape for w in net.weights]
```

```{.python .input #model-construction-lazy-initialization-shapes-from-data-2}
%%tab jax
rngs = nnx.Rngs(d2l.get_key())
net = nnx.Sequential(nnx.Linear(20, 256, rngs=rngs), nnx.relu,
                     nnx.Linear(256, 10, rngs=rngs))
[(path, value.shape)
 for path, value in nnx.state(net, nnx.Param).flat_state()]
```

### 试运行之后再初始化

惰性层免去了从层到层手动传递输入维度的功夫——这在深模型中很快就会出错。代价是：参数在数据流过网络之前并不存在；在那第一次传播之前，我们无法检查参数数量，也无法运行依赖形状的初始化器（如 Xavier 初始化，:numref:`subsec_xavier`）。因此惰性模型需要把初始化器提前记录，或在一次*试运行*（dry run，对哑小批量做一次前向传播、丢弃其输出，从而物化全部形状）之后再施加。

:begin_tab:`mxnet`
`net.initialize(init.Xavier())` 提前记录初始化器，并在首次前向传播时自动应用。
:end_tab:

:begin_tab:`pytorch`
`d2l.Module.apply_init` 先做一次不跟踪梯度的前向传播以物化惰性形状，再经 `self.apply` 把初始化器回调施加到整棵模块树上：
:end_tab:

:begin_tab:`tensorflow`
Keras 的层在构造时接收 `kernel_initializer`，并在 `build` 运行时应用（或在首次数据调用时，或经 `net.build((None, 20))`）。
:end_tab:

:begin_tab:`jax`
`nnx.Linear` 接收 `kernel_init`，并在构造器中立即抽取权重。
:end_tab:
```{.python .input #model-construction-lazy-initialization-shapes-from-data-3}
%%tab pytorch
@d2l.add_to_class(d2l.Module)  #@save
def apply_init(self, inputs, init=None):
    """Run a dry pass to fix lazy shapes, then apply `init`."""
    with torch.no_grad():
        self(*inputs)
    if init is not None:
        self.apply(init)
```

:begin_tab:`pytorch`
`nn.Module.apply(fn)` 对树上的每个模块调用 `fn`，子模块先于父模块：这是又一例"遍历树"的任务。下面是搭配 Xavier 均匀初始化器的 `apply_init`：
:end_tab:

```{.python .input #model-construction-lazy-initialization-shapes-from-data-4}
%%tab mxnet
net = nn.Sequential()
net.add(nn.Dense(256, activation='relu'))
net.add(nn.Dense(10))
net.initialize(init.Xavier())
net(X)
net[0].weight.data().shape
```

```{.python .input #model-construction-lazy-initialization-shapes-from-data-4}
%%tab pytorch
class TinyMLP(d2l.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.LazyLinear(256), nn.ReLU(),
                                 nn.LazyLinear(10))

def init_xavier(module):
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)

model = TinyMLP()
model.apply_init([X], init_xavier)
model.net[0].weight.shape
```

```{.python .input #model-construction-lazy-initialization-shapes-from-data-4}
%%tab tensorflow
net = tf.keras.Sequential([
    tf.keras.layers.Dense(
        256, activation='relu',
        kernel_initializer=tf.keras.initializers.GlorotUniform()),
    tf.keras.layers.Dense(10)])
net.build((None, 20))
net.layers[0].kernel.shape
```

```{.python .input #model-construction-lazy-initialization-shapes-from-data-4}
%%tab jax
class TinyMLP(d2l.Module):
    def __init__(self, rngs):
        super().__init__()
        self.net = nnx.Sequential(
            nnx.Linear(20, 256,
                       kernel_init=nnx.initializers.xavier_uniform(),
                       rngs=rngs), nnx.relu,
            nnx.Linear(256, 10, rngs=rngs))

model = TinyMLP(nnx.Rngs(d2l.get_key()))
[(path, value.shape)
 for path, value in nnx.state(model, nnx.Param).flat_state()]
```

什么时候该用惰性层、什么时候用显式维度？在不熟悉的数据集上快速原型时，惰性层很方便。对生产模型——我们要计数参数、以编程方式初始化、或在不依赖哑数据的情况下从配置文件实例化——声明显式的输入与输出宽度更清爽；这也是本章其余部分采用的约定。

## 从配置构建模型

### 配置与构建器

仅凭保存的权重张量，能否还原一个训练好的模型？不能完全还原。训练好的模型既包括数值数组，也包括解释这些数组的代码。前文写下的每个宽度和深度都硬编码在构造器调用里；权重文件只能间接反映这些选择（张量形状能揭示层的宽度，但数组无法揭示无参数的选择，如 ReLU vs. tanh）。

因此，随实验而变的架构超参数应放进专门的*配置*（configuration，*config*）对象，它可以与指标一起记录、与检查点一起保存；而拓扑本身（每个块计算什么、块之间如何接线）留在代码中。下面用一个 Python `dataclass` 捕捉四个架构字段，一个 `build` 工厂函数把任意配置变成完整的模块树：

```{.python .input #model-construction-building-from-a-config-1}
%%tab mxnet
@dataclass
class MLPConfig:
    num_inputs: int = 784
    num_hiddens: int = 256
    num_blocks: int = 4
    num_outputs: int = 10

def build(cfg: MLPConfig) -> nn.Block:
    net = nn.Sequential()
    net.add(nn.Dense(cfg.num_hiddens, in_units=cfg.num_inputs))
    for _ in range(cfg.num_blocks):
        net.add(ResidualBlock(cfg.num_hiddens))
    net.add(nn.Dense(cfg.num_outputs, in_units=cfg.num_hiddens))
    return net
```

```{.python .input #model-construction-building-from-a-config-1}
%%tab pytorch
@dataclass
class MLPConfig:
    num_inputs: int = 784
    num_hiddens: int = 256
    num_blocks: int = 4
    num_outputs: int = 10

def build(cfg: MLPConfig) -> nn.Module:
    blocks = [ResidualBlock(cfg.num_hiddens) for _ in range(cfg.num_blocks)]
    return nn.Sequential(nn.Linear(cfg.num_inputs, cfg.num_hiddens),
                         *blocks, nn.Linear(cfg.num_hiddens, cfg.num_outputs))
```

```{.python .input #model-construction-building-from-a-config-1}
%%tab tensorflow
@dataclass
class MLPConfig:
    num_inputs: int = 784
    num_hiddens: int = 256
    num_blocks: int = 4
    num_outputs: int = 10

def build(cfg: MLPConfig) -> tf.keras.Model:
    blocks = [ResidualBlock(cfg.num_hiddens) for _ in range(cfg.num_blocks)]
    return tf.keras.Sequential([tf.keras.Input((cfg.num_inputs,)),
                                tf.keras.layers.Dense(cfg.num_hiddens),
                                *blocks,
                                tf.keras.layers.Dense(cfg.num_outputs)])
```

```{.python .input #model-construction-building-from-a-config-1}
%%tab jax
@dataclass
class MLPConfig:
    num_inputs: int = 784
    num_hiddens: int = 256
    num_blocks: int = 4
    num_outputs: int = 10

def build(cfg: MLPConfig, rngs=None) -> nnx.Module:
    rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
    blocks = [ResidualBlock(cfg.num_hiddens, rngs=rngs)
              for _ in range(cfg.num_blocks)]
    return nnx.Sequential(
        nnx.Linear(cfg.num_inputs, cfg.num_hiddens, rngs=rngs), *blocks,
        nnx.Linear(cfg.num_hiddens, cfg.num_outputs, rngs=rngs))
```

一份配置完全确定了该架构的一个实例：从 `num_inputs` 到 `num_hiddens` 的输入投影、`num_blocks` 个残差块、以及一个输出头。注意 `blocks` 起初是一个临时的 Python 列表，这里完全安全，因为把它解包进顺序容器的那一刻，每个块就都被注册了。由于每个层都同时指定输入与输出宽度，我们可以立即检查并计数参数，无需试运行。

```{.python .input #model-construction-building-from-a-config-2}
%%tab mxnet
net = build(MLPConfig())
net.initialize()
[(name, p.shape) for name, p in net.collect_params().items()][:4]
```

```{.python .input #model-construction-building-from-a-config-2}
%%tab pytorch
net = build(MLPConfig())
[(name, tuple(p.shape)) for name, p in net.named_parameters()][:4]
```

```{.python .input #model-construction-building-from-a-config-2}
%%tab tensorflow
net = build(MLPConfig())
[(w.path, tuple(w.shape)) for w in net.weights][:4]
```

```{.python .input #model-construction-building-from-a-config-2}
%%tab jax
net = build(MLPConfig())
[(path, value.shape)
 for path, value in nnx.state(net, nnx.Param).flat_state()][:4]
```

The resulting model maps a minibatch of 784-dimensional vectors (such as
flattened Fashion-MNIST images) to 10 output logits:

```{.python .input #model-construction-building-from-a-config-3}
%%tab mxnet
net(mnp.random.uniform(size=(2, 784))).shape
```

```{.python .input #model-construction-building-from-a-config-3}
%%tab pytorch
net(torch.rand(2, 784)).shape
```

```{.python .input #model-construction-building-from-a-config-3}
%%tab tensorflow
net(tf.random.uniform((2, 784))).shape
```

```{.python .input #model-construction-building-from-a-config-3}
%%tab jax
net(jax.random.uniform(d2l.get_key(), (2, 784))).shape
```

### Counting Parameters

### 参数计数

配置还让我们在分配任何内存之前，就在纸面上算出模型精确的参数量。输入投影有 $784 \cdot 256 + 256 = 200{,}960$ 个参数，每个残差块含两个稠密层共 $2 \cdot (256 \cdot 256 + 256) = 131{,}584$ 个参数，输出层再加 $256 \cdot 10 + 10 = 2{,}570$，总计

$$200{,}960 + 4 \cdot 131{,}584 + 2{,}570 = 729{,}866$$

个参数——大头是残差块。此后放大模型只需改两个配置字段，而不必编辑模型代码；遍历参数树即可验证计算：

```{.python .input #model-construction-building-from-a-config-4}
%%tab mxnet
for cfg in (MLPConfig(), MLPConfig(num_hiddens=512, num_blocks=8)):
    net = build(cfg)
    net.initialize()
    n = sum(p.data().size for p in net.collect_params().values())
    print(f'num_hiddens={cfg.num_hiddens}, num_blocks={cfg.num_blocks}: '
          f'{n:,} parameters')
```

```{.python .input #model-construction-building-from-a-config-4}
%%tab pytorch
for cfg in (MLPConfig(), MLPConfig(num_hiddens=512, num_blocks=8)):
    n = sum(p.numel() for p in build(cfg).parameters())
    print(f'num_hiddens={cfg.num_hiddens}, num_blocks={cfg.num_blocks}: '
          f'{n:,} parameters')
```

```{.python .input #model-construction-building-from-a-config-4}
%%tab tensorflow
for cfg in (MLPConfig(), MLPConfig(num_hiddens=512, num_blocks=8)):
    print(f'num_hiddens={cfg.num_hiddens}, num_blocks={cfg.num_blocks}: '
          f'{build(cfg).count_params():,} parameters')
```

```{.python .input #model-construction-building-from-a-config-4}
%%tab jax
for cfg in (MLPConfig(), MLPConfig(num_hiddens=512, num_blocks=8)):
    n = sum(x.size for _, x in nnx.state(build(cfg), nnx.Param).flat_state())
    print(f'num_hiddens={cfg.num_hiddens}, num_blocks={cfg.num_blocks}: '
          f'{n:,} parameters')
```

隐藏宽度翻倍使每个块内的参数量变为四倍，块数翻倍使总量再翻倍，因此更大的配置含有六倍以上的参数。真实世界的基础模型遵循完全相同的模式：我们的 8B 语言模型由一份紧凑的配置（如 32 个块、隐藏宽度 4,096）加上物化模块树的构建器代码来定义。

请记住，配置存储的是超参数，而非实现代码。从检查点恢复模型需要三样东西齐全：权重、配置，以及配套的 `build` 函数与块定义。:numref:`sec_read_write` 中，我们把权重与配置保存在一起，代码则交给版本控制。

到目前为止，我们只是定位并计数了参数，没有查看它们的内部。:numref:`sec_parameters` 中，我们将打开模型拥有的张量，核算训练消耗的内存，并了解如何共享或冻结权重。

## 小结

模型构建锚定在三个核心思想上。第一，每个神经网络都是一棵模块树，每个参数由其从根出发的路径唯一寻址。第二，优化器、检查点与设备迁移都通过遍历已注册的子模块运作，因此把层藏进未注册的容器会静默地把它们排除在训练与保存之外。第三，把可变的维度分解进一份轻量配置并搭配 `build` 函数，使架构易于记录、缩放与复现。在这些基础之上，自定义前向方法给予我们完整的 Python 灵活性（受编译执行下的追踪约束限制），而惰性层以推迟到试运行才创建形状为代价，换来快速实验的便利。

## 练习

:begin_tab:`mxnet`
1. [code] **未注册的模块。** `PlainListMLP` 的普通列表把它的层挡在 `collect_params()`、`initialize()` 与 `save_parameters` 之外，`collect_params()` 对此会发出警告。预测并验证以下两个操作对模型的影响。
    1. 把一个批次送进新建的 `PlainListMLP`，调用 `net.cast('float64')`，检查 `net.layers[0].weight.data()` 的 dtype，再把一个 `float64` 批次送进模型。
    1. `load_parameters` 方法是 `save_parameters` 的逆操作：它把保存的参数文件读进模型。对 `RegisteredListMLP` 跑一次前向传播，用 `save_parameters` 保存，再把文件经 `load_parameters` 载入一个新建的 `PlainListMLP`。
    1. 哪些失败是静默的、哪些会报错？从同一个缺失的注册解释两者。
:end_tab:

:begin_tab:`pytorch`
1. [code] **未注册的模块。** `PlainListMLP` 的普通列表把它的层挡在 `net.parameters()`、`net.to(device)` 与 `net.state_dict()` 之外。预测并验证以下三个操作对模型的影响。
    1. 调用 `net.apply(init_xavier)`，检查 `net.layers[0]` 的权重是否变化。
    1. 在列表中 `nn.ReLU()` 之后加入 `nn.Dropout(0.5)`，调用 `net.eval()`，把同一输入送进模型两次。
    1. `load_state_dict` 方法是 `state_dict` 的逆操作：它把保存的张量字典复制进模型。调用 `net.load_state_dict(ModuleListMLP().state_dict())`。
    1. 哪些失败是静默的、哪些会报错？从同一个缺失的注册解释全部三者。
:end_tab:

:begin_tab:`tensorflow`
1. [code] **未注册的模块。** Keras 跟踪构造器赋给属性的层，但不跟踪在 `call` *内部*创建的 `Dense` 层。这样的模型照常运行。写一个这样的模型，调用后检查 `len(net.trainable_variables)`，解释优化器会训练什么，并解释两次调用之间该层的权重如何变化。
:end_tab:

:begin_tab:`jax`
1. [code] **未注册的容器。** NNX 拒绝持有模块的普通 Python 列表，并点名 `nnx.List` 与 `nnx.data` 是修法。
    1. 重写 `ListMLP` 两次：一次把两个层放进以 `'hidden'` 与 `'out'` 为键的 `nnx.Dict`，一次把普通列表包进 `nnx.data`。验证两个版本的全部 $7{,}946$ 个参数都出现在 `nnx.state(net, nnx.Param)` 中。
    1. 把两个版本的参数路径与 `ListMLP` 的比较。检查点把状态存为路径到数组的映射。哪一种重写能恢复从 `ListMLP` 保存的检查点，为什么？
:end_tab:

2. **加宽残差块。** `ResidualBlock` 要求输入与输出宽度一致。假设一个块把宽度 $d$ 映到更大的宽度 $d'$，其主体以一个宽 $d'$ 的层结尾，跳连路径也必须产生宽度 $d'$。给出带参数与不带参数的两种跳连路径构建方式。对每一种，数出额外参数量，并说明哪些输出坐标仍接收恒等路径。

3. [code] **从零实现一个模块。** ● 在纯 Python 与 NumPy 中、不用任何框架基类，写一个包装数组的 `Parameter` 类，以及一个最小的 `Module` 类——其 `__setattr__` 注册每个被赋值的 `Parameter` 或 `Module`。给 `Module` 一个递归进入已注册子模块的 `parameters()` 方法。写一个持有权重与偏置的 `Linear` 子类，用它的两个实例构建一个两层 MLP，验证 `parameters()` 返回全部四个数组。然后把两层存进普通列表，检查 `parameters()` 返回什么，并扩展 `Module` 使列表版本也能找到全部四个数组。

    *改编自 CMU 10-714，
    [Homework 2](https://github.com/dlsyscourse/hw2)，问题 2。*

:begin_tab:`mxnet`
4. [code] **惰性的输入宽度。** 构建一个装有 `nn.Dense(256, activation='relu')` 与 `nn.Dense(10)` 的 `nn.Sequential`，调用 `initialize()`，把 20 个特征的批次送进去，再送一个 30 个特征的批次。从首次前向传播对每层做了什么来解释结果。然后描述一个接受两种宽度输入、同时共享第一层之后所有层的模型。
:end_tab:

:begin_tab:`pytorch`
4. [code] **惰性的输入宽度。** 构建 `net = nn.Sequential(nn.LazyLinear(256), nn.ReLU(), nn.LazyLinear(10))`，把 20 个特征的批次送进去，再送一个 30 个特征的批次。从首次前向传播对每层做了什么来解释结果。然后描述一个接受两种宽度输入、同时共享第一层之后所有层的模型。
:end_tab:

:begin_tab:`tensorflow`
4. [code] **惰性的输入宽度。** 构建一个装有 `tf.keras.layers.Dense(256, activation='relu')` 与 `tf.keras.layers.Dense(10)` 的 `tf.keras.Sequential`，把 20 个特征的批次送进去，再送一个 30 个特征的批次。从首次前向传播对每层做了什么来解释结果。然后描述一个接受两种宽度输入、同时共享第一层之后所有层的模型。
:end_tab:

:begin_tab:`jax`
4. [code] **共享的子模块。** 在多个位置复用同一个子模块，会把 :numref:`fig_blocks` 的模块树变成图。构建一个在两个位置使用同一个子模块的小网络。预测并验证：共享子模块的参数集在 `nnx.state(net, nnx.Param)` 中出现一次还是两次？`nnx.split(net)` 把模块分成静态图定义与其状态，`nnx.merge` 从两者重建模块。经过这样一次往返后，两个位置还是同一个对象吗（用 `is` 检查）？
:end_tab:

[Discussions](https://d2l.discourse.group/t/36752)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §5.1]{.kicker}

模块与模型构建<br>**模块树 · 子模块注册 · 容器 · 残差块 · 惰性形状 · 配置**
:::
:::

::: {.slide title="为什么模型需要一个递归的簿记抽象"}
[动机与规模]{.kicker}

::: {.cols .vc}
::: {.col}
- **数以百计的分布式权重张量：** Llama 3 8B 堆叠 32 个 transformer 块（每块 9 个参数数组）外加 3 个外层数组，共 $32 \times 9 + 3 = 291$ 个独立张量。
- **要么全有要么全无的生命周期：** 每个张量都必须被优化器发现、被序列化进检查点、被初始化，并被转移到 GPU 内存。
- **静默失败的隐患：** 从模块注册表中漏掉一个权重数组，在 CPU 前向传播中不会报任何错——那些权重只是冻结在初始值上。
:::

::: {.col .fig .big}
@fig:ch05-bg-scale-bookkeeping
:::
:::
:::

::: {.slide title="模型是一棵按路径寻址的模块树"}
[模块树]{.kicker}

::: {.cols .vc}
::: {.col}
- **层层皆是模块：** 每个层、复合块与完整网络都是一个**模块**：拥有参数、注册子模块、定义前向传播。
- **层级路径：** 每条边携带父模块注册子模块时的属性名或索引名，因此每个叶子参数都由它从根出发的路径唯一命名（如第 1 块、第 0 层、权重）。
:::

::: {.col .fig}
![](../img/bg-module-names.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="Sequential 容器链接已注册的子模块"}
[模块抽象]{.kicker}

当层构成一条直流水线时，顺序容器以整数索引注册每个子模块，并按插入顺序把激活传递下去：

@model-construction-the-module-abstraction-1

@!model-construction-the-module-abstraction-2
:::

::: {.slide title="自定义模块子类经属性赋值完成注册"}
[子类化基类模块]{.kicker}

::: {.cols .vc}
::: {.col}
@-model-construction-the-module-abstraction-3

@model-construction-the-module-abstraction-4

- **经 `__setattr__` 的自动注册：** 赋值 `self.hidden = ...` 会把子模块插入模块的子模块注册表；始终用 `net(X)` 调用，以运行钩子与构建器。
:::

::: {.col .fig}
@fig:ch05-bg-setattr-registry
:::
:::
:::

::: {.slide title="每个整体模型操作都遍历模块注册表"}
[注册为何重要]{.kicker}

::: {.cols .vc}
::: {.col}
- **五次递归的树遍历：** 优化器设置、检查点、设备迁移、初始化与模式/钩子切换，全都遍历已注册的子模块。
- **未注册层的后果：** 其权重永不更新、被排除在检查点之外、模型搬到 GPU 时被落下、评估时仍处于训练模式的 Dropout/BatchNorm。
:::

::: {.col .fig .big}
@fig:ch05-bg-tree-walk-ops
:::
:::
:::

::: {.slide title="顺序容器内部：注册 + 循环" except="mxnet"}
[构建容器]{.kicker}

::: {.cols .vc}
::: {.col}
- 顺序容器只在 `__init__` 中注册子模块，并在 `forward` 中循环遍历它们：

@-model-construction-sequential-and-friends-containers-1

@model-construction-sequential-and-friends-containers-2
:::

::: {.col .fig}
@fig:ch05-bg-sequential-loop
:::
:::
:::

::: {.slide title="顺序容器内部：注册 + 循环" only="mxnet"}
[构建容器]{.kicker}

::: {.cols .vc}
::: {.col}
- 顺序容器只在 `add` 中注册子模块，并在 `forward` 中循环遍历它们。
:::

::: {.col .fig}
@fig:ch05-bg-sequential-loop
:::
:::
:::

::: {.slide title="代码中的顺序容器" only="mxnet"}
[构建容器]{.kicker}

@-model-construction-sequential-and-friends-containers-1

@model-construction-sequential-and-friends-containers-2
:::

::: {.slide title="陷阱：普通 Python 列表对 PyTorch 隐藏层" only="pytorch"}
[普通列表的陷阱]{.kicker}

::: {.cols .vc}
::: {.col}
- 把层存进普通的 Python `list`（`self.layers = [...]`）后 `forward` 照常运行，但 `net.parameters()` 是空的（`0` 个参数而非 `7,946` 个）：

@model-construction-sequential-and-friends-containers-3
:::

::: {.col .fig}
@fig:ch05-bg-plain-list-trap@pytorch
:::
:::
:::

::: {.slide title="陷阱：普通 Python 列表对 Gluon 隐藏层" only="mxnet"}
[普通列表的陷阱]{.kicker}

::: {.cols .vc}
::: {.col}
- 普通 Python `list` 中的层对 `net.initialize()` 与 `net.collect_params()` 不可见（`0` 个参数而非 `7,946` 个）：

@model-construction-sequential-and-friends-containers-3
:::

::: {.col .fig}
@fig:ch05-bg-plain-list-trap@mxnet
:::
:::
:::

::: {.slide title="部分注册的模型静默冻结内层" only="pytorch,mxnet"}
[静默的训练 bug]{.kicker}

外层是属性、中间层在普通列表里：优化器静默地接受了这个模型。

@-model-construction-layers-in-a-plain-list-1

@!model-construction-layers-in-a-plain-list-2

- **梯度在流、权重冻结：** `self.first` 更新了（`True`），但优化器从未收到 `self.blocks`，它们的权重从不改变（`False, False`）。
:::

::: {.slide title="Keras 会扫描赋给属性的 Python 列表" only="tensorflow"}
[Keras 中的容器注册]{.kicker}

::: {.cols .vc}
::: {.col}
- Keras 的 `__setattr__` 自动检视赋给模型属性的 Python 列表、元组与字典，跟踪全部 $7{,}946$ 个参数：

@model-construction-sequential-and-friends-containers-3
:::

::: {.col .fig}
@fig:ch05-bg-plain-list-trap@tensorflow
:::
:::
:::

::: {.slide title="Flax NNX 在构造时拒绝持有模块的普通列表" only="jax"}
[NNX 中的容器注册]{.kicker}

::: {.cols .vc}
::: {.col}
- Flax NNX 在 `__init__` 期间扫描属性，若普通 Python 列表含 `nnx.Module` 则立即抛出 `ValueError`：

@model-construction-sequential-and-friends-containers-3
:::

::: {.col .fig}
@fig:ch05-bg-plain-list-trap@jax
:::
:::
:::

::: {.slide title="用模块容器修复列表注册" only="pytorch"}
[已注册的集合容器]{.kicker}

::: {.cols .vc}
::: {.col}
- 把动态的层集合包进 `nn.ModuleList`（或 `nn.ModuleDict`），全部 $7{,}946$ 个参数即可注册进模块树：

@model-construction-sequential-and-friends-containers-4
:::

::: {.col .fig}
@fig:ch05-bg-plain-list-trap@pytorch
:::
:::
:::

::: {.slide title="用 register_child 修复列表注册" only="mxnet"}
[已注册的集合容器]{.kicker}

::: {.cols .vc}
::: {.col}
- 经 `self.register_child(layer)` 注册 Python 列表中的每个块，全部 $7{,}946$ 个参数即出现在 `net.collect_params()` 中：

@model-construction-sequential-and-friends-containers-4
:::

::: {.col .fig}
@fig:ch05-bg-plain-list-trap@mxnet
:::
:::
:::

::: {.slide title="Keras 禁止在构建之后附加层" only="tensorflow"}
[Keras 的结构完整性]{.kicker}

::: {.cols .vc}
::: {.col}
- 变量一旦构建，Keras 便锁定模块树——之后再附加新层会立即抛出 `ValueError`：

@model-construction-sequential-and-friends-containers-4
:::

::: {.col .fig}
@fig:ch05-bg-plain-list-trap@tensorflow
:::
:::
:::

::: {.slide title="用 nnx.List 修复列表注册" only="jax"}
[已注册的集合容器]{.kicker}

::: {.cols .vc}
::: {.col}
- 把层序列包进 `nnx.List`（或 `nnx.Dict`），把每个子模块注册进 `nnx.state(net, nnx.Param)`：

@model-construction-sequential-and-friends-containers-4
:::

::: {.col .fig}
@fig:ch05-bg-plain-list-trap@jax
:::
:::
:::

::: {.slide title="自定义前向传播：残差连接"}
[非顺序的接线]{.kicker}

模块的前向方法可以表达任意的分支与跳转路径，例如把输入直接加到两层变换 $f(\mathbf{x})$ 上的**残差块**：

::: {.cols .vc}
::: {.col}
$$\mathbf{y} = \mathbf{x} + f(\mathbf{x})$$

- **恒等基线：** 当 $f(\mathbf{x}) = \mathbf{0}$ 时，块表现为恒等映射 $\mathbf{y} = \mathbf{x}$，让深层堆叠学习增量式的精修。
- **形状不变量：** 逐元素相加要求 $\mathbf{x}$ 与 $f(\mathbf{x})$ 具有完全相同的特征宽度 `num_hiddens`。
:::

::: {.col .fig}
![](../img/bg-residual-block.svg){.nostretch width=60%}
:::
:::
:::

::: {.slide title="实现可复用的 ResidualBlock 模块"}
[前向传播只是 Python]{.kicker}

跳连不需要任何特殊的框架原语——前向方法只需返回 `X + self.body(X)`：

@model-construction-forward-is-just-python-1

@model-construction-forward-is-just-python-2
:::

::: {.slide title="急切 vs. 编译执行：追踪约束" only="tensorflow,jax"}
[图编译的局限]{.kicker}

::: {.cols .vc}
::: {.col}
- `d2l.Trainer` 通过在符号张量上对 `forward` 追踪一次来编译训练步：

@model-construction-forward-is-just-python-4
:::

::: {.col .fig}
@fig:ch05-bg-eager-vs-trace
:::
:::
:::

::: {.slide title="急切执行 vs. 图追踪" only="pytorch,mxnet"}
[前向执行模式]{.kicker}

::: {.cols .vc}
::: {.col}
- **急切执行（默认）：** 在具体值上逐行运行，依赖数据的 `if`/`while` 循环与 `print` 调试直接可用。
- **编译图追踪：** 对已注册模块的静态循环（`for block in self.blocks:`）干净展开，而依赖数据的分支需要符号控制流。
:::

::: {.col .fig .big}
@fig:ch05-bg-eager-vs-trace
:::
:::
:::

::: {.slide title="惰性层在第一个批次上推断输入形状" except="jax"}
[推迟的形状推断]{.kicker}

::: {.cols .vc}
::: {.col}
- 惰性层在构造时只指定输出宽度，并在首次前向传播时物化权重矩阵：

@model-construction-lazy-initialization-shapes-from-data-1

@model-construction-lazy-initialization-shapes-from-data-2
:::

::: {.col .fig}
@fig:ch05-bg-lazy-dry-run
:::
:::
:::

::: {.slide title="Flax NNX 在构造时分配显式形状" only="jax"}
[急切的参数分配]{.kicker}

::: {.cols .vc}
::: {.col}
- Flax NNX 的层要求输入与输出宽度（`nnx.Linear(20, 256, rngs=rngs)`），并在 `__init__` 中立即分配权重：

@model-construction-lazy-initialization-shapes-from-data-2
:::

::: {.col .fig}
@fig:ch05-bg-lazy-dry-run@jax
:::
:::
:::

::: {.slide title="试运行之后初始化惰性模型" except="jax"}
[训练前物化形状]{.kicker}

::: {.cols .vc}
::: {.col}
- 由于方差缩放初始化器依赖 $n_{\text{in}}$ 与 $n_{\text{out}}$，惰性层必须先做一次哑前向传播（**试运行**）再施加自定义初始化：

@model-construction-lazy-initialization-shapes-from-data-4
:::

::: {.col .fig}
@fig:ch05-bg-lazy-dry-run
:::
:::
:::

::: {.slide title="把架构配置与构建器代码分离"}
[dataclass 配置]{.kicker}

::: {.cols .vc}
::: {.col}
- 生产代码把超参数分解进可序列化的 `@dataclass`，并搭配一个 `build` 函数。
:::

::: {.col .fig}
@fig:ch05-bg-config-builder
:::
:::
:::

::: {.slide title="从配置构建模型"}
[dataclass 配置]{.kicker}

::: {.cols .vc}
::: {.col}
@-model-construction-building-from-a-config-1
:::

::: {.col}
@model-construction-building-from-a-config-2
:::
:::
:::

::: {.slide title="从配置精确核算参数"}
[解析计数 vs. 树遍历计数]{.kicker}

在 `MLPConfig(num_inputs=784, num_hiddens=256, num_blocks=4, num_outputs=10)` 的显式宽度下，可以在纸面上算出精确的参数量，并在模块树上验证：

| 模块组件 | 形状公式（$W + b$） | 参数量 |
|:---|:---|---:|
| **输入投影（`0`）** | $784 \times 256 + 256$ | $200{,}960$ |
| **4 个残差块（`1..4`）** | $4 \times 2 \times (256 \times 256 + 256)$ | $526{,}336$ |
| **输出头（`5`）** | $256 \times 10 + 10$ | $2{,}570$ |
| **整网合计** | **10 个线性层（20 个参数张量）** | **$729{,}866$** |

@!model-construction-building-from-a-config-4
:::

::: {.slide title="概念自查：模块树与参数缩放"}
[概念自查]{.kicker}

就 `MLPConfig` 架构（$d_{\text{in}}=784$、$K$ 个宽 $d$ 的残差块、$d_{\text{out}}=10$）回答两问：

1. 设程序员把 4 个残差块（$d = 256$）存进普通 Python `list`（在不扫描列表的框架中），同时把输入与输出层赋给 `self.first` 与 `self.last`。优化器收到多少参数？在 GPU 上会发生什么？
2. 为什么把 `num_hiddens`（$256 \to 512$）与 `num_blocks`（$4 \to 8$）同时翻倍，总参数量的增幅超过 $6\times$（$729{,}866 \to 4{,}609{,}546$）？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **只有 $200{,}960 + 2{,}570 = 203{,}530$ 个参数**到达优化器；$526{,}336$ 个块参数保持冻结。调用 `.to(gpu)` 只搬动外层，首次前向传播会因 CPU/GPU 设备不匹配而崩溃。
2. 每个残差块的权重随宽度**二次**增长（$2 d^2$）、随深度线性增长（$K$），块参数相乘 $2^2 \times 2 = 8\times$（$526{,}336 \to 4{,}202{,}496$）。
:::
:::

::: {.slide title="小结：模块与模型构建"}
[要点]{.kicker}

| 概念 | 机制 / 规则 | 实际的系统含义 |
|:---|:---|:---|
| **模块树** | 层/块的递归层级；叶子持有参数 | 每个参数由其点分的根到叶路径唯一寻址 |
| **注册** | `__setattr__` 与已注册的模块容器 | 未注册的普通列表对优化器、检查点与 GPU 隐藏层 |
| **自定义 `forward`** | 任意的 Python 张量代码（如 $\mathbf{x} + f(\mathbf{x})$）；以 `net(X)` 调用 | 编译后的训练步禁止对张量值做分支 |
| **惰性层** | 在第一个小批量上推断 $n_{\text{in}}$；试运行后初始化 | 快速原型很方便；生产环境首选显式宽度 |
| **配置 + 构建器** | 可序列化的 `@dataclass` 超参数 + `build(cfg)` 工厂 | 重建模型需要权重 + 配置 + 构建器代码三者齐全 |
:::
