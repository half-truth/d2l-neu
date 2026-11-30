```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 面向对象的实现设计
:label:`sec_oo-design`

在 :numref:`sec_linear_scratch` 中，我们用原始张量实现了线性回归，并用一个独立的十二行 `train` 函数训练它——直接绑定到一个模型和一个数据集。接下来要走向多层感知机、卷积网络、循环网络和 Transformer，如果在每一节都重写数据加载器、epoch 循环、指标平均器和实时绘图，新的思想就会被淹没在重复的水管工活里。

为了让每行训练框架代码都透明可改、同时把注意力保持在建模上，我们受 PyTorch Lightning :cite:`Falcon.ea.2019` 等框架启发，把 `d2l` 库组织成三个干净的面向对象抽象（:numref:`fig_oo_design`）：

1. **`Module`（模型）：** 持有可训练参数，定义 `forward` 前向计算，计算 `loss`，规定 `training_step` 与 `validation_step`，并通过 `configure_optimizers` 返回其优化器。
2. **`DataModule`（数据）：** 封装数据集的下载、预处理与切分，暴露 `train_dataloader()` 和 `val_dataloader()` 两个可迭代对象。
3. **`Trainer`（训练循环）：** 把任意 `Module` 接到任意 `DataModule` 上，逐 epoch 执行小批量训练与验证，跨批平均指标，并在 `ProgressBoard` 上绘制实时学习曲线。

![`d2l` 训练框架的三个核心类：`DataModule` 供给训练与验证小批量，`Module` 定义模型、损失与优化器，`Trainer` 驱动训练与验证循环。](../img/mdl-linreg-oo-classes.svg)
:label:`fig_oo_design`

```{.python .input #oo-design-object-oriented-design-for-implementation}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #oo-design-object-oriented-design-for-implementation}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #oo-design-object-oriented-design-for-implementation}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #oo-design-object-oriented-design-for-implementation}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #oo-design-object-oriented-design-for-implementation-1}
import collections
```

## 工具函数
:label:`oo-design-utilities`

在构建三个核心类之前，先介绍两个让笔记本定义保持可读、自包含的小工具：

1. **`@add_to_class(Class)`：** 在教材或笔记本里，把一个 60 行的类塞进一整块巨型代码里展示，很难逐个方法讲解。装饰器 `@add_to_class(Class)` 让我们先定义类的骨架，再在后续代码单元中增量地为其添加新方法。
2. **`HyperParameters`（`save_hyperparameters()`）：** 在每个 `__init__` 开头写 `self.a = a; self.b = b; ...` 是纯粹的样板。继承 `HyperParameters` 并调用 `self.save_hyperparameters()`，即可检查调用者栈帧，把每个 `__init__` 参数（除 `ignore` 中列出的之外）自动绑定为 `self` 的属性。

```{.python .input #oo-design-utilities-1}
def add_to_class(Class):  #@save
    """Register functions as methods in created class."""
    def wrapper(obj):
        setattr(Class, obj.__name__, obj)
        return obj
    return wrapper
```

让我们在一个玩具类 `A`和一个已实例化的对象 `a` 上试一试：

```{.python .input #oo-design-utilities-2}
class A:
    def __init__(self):
        self.b = 1

a = A()
```

现在我们在单独的单元里附加一个新方法 `do`。因为 Python 在调用时才在类上解析方法，已有的实例 `a` 立刻就能访问 `do`：

```{.python .input #oo-design-utilities-3}
@add_to_class(A)
def do(self):
    print('Instance attribute "b" is', self.b)

a.do()
```

第二个帮手消除构造函数里的样板，否则它们会被 `self.lr = lr`、`self.batch_size = batch_size` 这类重复赋值填满。由于深度学习的构造函数参数大多是超参数，我们继承 `d2l.HyperParameters` 并调用 `self.save_hyperparameters()`，它会自动把每个构造函数参数（除 `ignore` 中列出的之外）绑定为 `self` 的属性。其内部用 Python 的 `inspect` 模块检查调用栈帧；实现在 :numref:`sec_utils`。

```{.python .input #oo-design-utilities-5}
class B(d2l.HyperParameters):
    def __init__(self, a, b, c):
        self.save_hyperparameters(ignore=['c'])
        print('self.a =', self.a, 'self.b =', self.b)
        print('self.c exists:', hasattr(self, 'c'))

b = B(a=1, b=2, c=3)
```

本节余下构建的每个类都继承自 `HyperParameters`。

## 模型
:label:`subsec_oo-design-models`

`Module` 类是我们实现的每个模型的基类。它继承自框架原生的神经网络容器以及 `d2l.HyperParameters`。默认情况下：

- 调用 `model(X)` 会调用 `model.forward(X)`。
- `training_step(batch)` 把特征 `batch[:-1]` 送入模型，将预测与标签 `batch[-1]` 比较，返回该小批量的平均损失（后续模型可能返回一个包含 `'loss'` 的指标字典）。
- `validation_step(batch)` 在一个验证数据小批量上计算同样的损失（在 :numref:`sec_softmax_scratch` 中，`Classifier` 将覆写 `validation_step` 以同时报告 `'loss'` 和 `'acc'`）。
- 辅助方法 `as_metrics` 把单个标量或字典返回值统一成指标字典，让 `Trainer` 能一致地记录任意命名的量。

:begin_tab:`mxnet`
在 MXNet 中，容器是 `nn.Block`。
:end_tab:

:begin_tab:`pytorch`
在 PyTorch 中，容器是 `nn.Module`。
:end_tab:

:begin_tab:`tensorflow`
在 TensorFlow 中，容器是 `tf.keras.Model`。
:end_tab:

:begin_tab:`jax`
在 JAX 中，容器是 Flax 的 `nnx.Module`。
:end_tab:

```{.python .input #oo-design-models}
%%tab pytorch
class Module(nn.Module, d2l.HyperParameters):  #@save
    """The base class of models."""
    def loss(self, y_hat, y):
        raise NotImplementedError

    def forward(self, X):
        assert hasattr(self, 'net'), 'Neural network is not defined'
        return self.net(X)

    def training_step(self, batch):
        """The mean loss on one minibatch, or a dict of batch-mean metrics
        with key 'loss'."""
        return self.loss(self(*batch[:-1]), batch[-1])

    def validation_step(self, batch):
        """The mean loss on one minibatch of validation data, or a dict of
        batch-mean metrics with key 'loss'."""
        return self.loss(self(*batch[:-1]), batch[-1])

    def configure_optimizers(self):
        raise NotImplementedError
```

```{.python .input #oo-design-models}
%%tab mxnet
class Module(nn.Block, d2l.HyperParameters):  #@save
    """The base class of models."""
    def loss(self, y_hat, y):
        raise NotImplementedError

    def forward(self, X):
        assert hasattr(self, 'net'), 'Neural network is not defined'
        return self.net(X)

    def training_step(self, batch):
        """The mean loss on one minibatch, or a dict of batch-mean metrics
        with key 'loss'."""
        return self.loss(self(*batch[:-1]), batch[-1])

    def validation_step(self, batch):
        """The mean loss on one minibatch of validation data, or a dict of
        batch-mean metrics with key 'loss'."""
        return self.loss(self(*batch[:-1]), batch[-1])

    def configure_optimizers(self):
        raise NotImplementedError
```

```{.python .input #oo-design-models}
%%tab tensorflow
class Module(tf.keras.Model, d2l.HyperParameters):  #@save
    """The base class of models."""
    def __init__(self):
        super().__init__()
        self.training = None
        self.__dict__.pop('loss', None)

    def loss(self, y_hat, y):
        raise NotImplementedError

    def forward(self, X):
        assert hasattr(self, 'net'), 'Neural network is not defined'
        return self.net(X)

    def call(self, X, *args, training=None, **kwargs):
        if training is not None:
            self.training = training
        return self.forward(X, *args, **kwargs)

    def training_step(self, batch):
        """The mean loss on one minibatch, or a dict of batch-mean metrics
        with key 'loss'."""
        return self.loss(self(*batch[:-1], training=True), batch[-1])

    def validation_step(self, batch):
        """The mean loss on one minibatch of validation data, or a dict of
        batch-mean metrics with key 'loss'."""
        return self.loss(self(*batch[:-1], training=False), batch[-1])

    def configure_optimizers(self):
        raise NotImplementedError
```

```{.python .input #oo-design-models}
%%tab jax
class Module(nnx.Module, d2l.HyperParameters):  #@save
    """The base class of models."""
    def loss(self, y_hat, y):
        raise NotImplementedError

    def forward(self, X, *args, **kwargs):
        assert hasattr(self, 'net'), 'Neural network is not defined'
        return self.net(X, *args, **kwargs)

    def __call__(self, X, *args, **kwargs):
        return self.forward(X, *args, **kwargs)

    def training_step(self, batch):
        """The mean loss on one minibatch, or a dict of batch-mean metrics
        with key 'loss'."""
        return self.loss(self(*batch[:-1]), batch[-1])

    def validation_step(self, batch):
        """The mean loss on one minibatch of validation data, or a dict of
        batch-mean metrics with key 'loss'."""
        return self.loss(self(*batch[:-1]), batch[-1])

    def configure_optimizers(self):
        raise NotImplementedError
```

按约定，每个小批量是一个元组：末位元素是标签张量，前面的元素是模型输入。`training_step` 和 `validation_step` 都把 `*batch[:-1]` 解包进 `self(...)`，对 `batch[-1]` 计算损失，然后简单地*返回*结果——不做任何打印、绘图或日志。让模型对训练器完全无感是刻意的设计选择：任何自定义循环都能训练或评估一个 `Module`，而不带来隐藏的副作用。

本章中每步返回单个标量——小批量平均损失。从 :numref:`sec_softmax_scratch` 起，各步可以改为返回一个把指标名映射到小批量均值的字典（总是包含 `'loss'`，以及诸如 `'acc'` 的量）。我们的小帮手 `as_metrics` 把裸标量损失归一成 `{'loss': out}`，训练器便能用同一方式处理两者。

```{.python .input #oo-design-models-1}
def as_metrics(out):  #@save
    """A step returns a loss or a dict of metrics; return a dict."""
    return out if isinstance(out, dict) else {'loss': out}
```

### 作为 Module 的线性回归

在动用内置框架层之前，先看看 `Module` 在实践中如何工作：把从零实现的线性回归参数 $(\mathbf{w}, b)$、前向计算、平方损失和从零的 `SGD` 更新器包装进 `LinearRegressionScratch(d2l.Module)`：

```{.python .input #linear-regression-scratch-defining-the-model-1  n=6}
%%tab pytorch
class LinearRegressionScratch(d2l.Module):  #@save
    """The linear regression model implemented from scratch."""
    def __init__(self, num_inputs, lr, sigma=0.01):
        super().__init__()
        self.save_hyperparameters()
        self.w = nn.Parameter(d2l.normal(0, sigma, (num_inputs, 1)))
        self.b = nn.Parameter(d2l.zeros(1))
```

```{.python .input #linear-regression-scratch-defining-the-model-1  n=6}
%%tab mxnet
class LinearRegressionScratch(d2l.Module):  #@save
    """The linear regression model implemented from scratch."""
    def __init__(self, num_inputs, lr, sigma=0.01):
        super().__init__()
        self.save_hyperparameters()
        self.w = gluon.Parameter('w', shape=(num_inputs, 1),
                                 init=init.Normal(sigma))
        self.b = gluon.Parameter('b', shape=(1,), init=init.Zero())
        self.initialize()
```

```{.python .input #linear-regression-scratch-defining-the-model-1  n=6}
%%tab tensorflow
class LinearRegressionScratch(d2l.Module):  #@save
    """The linear regression model implemented from scratch."""
    def __init__(self, num_inputs, lr, sigma=0.01):
        super().__init__()
        self.save_hyperparameters()
        normal = tf.keras.initializers.RandomNormal(mean=0, stddev=sigma)
        self.w = self.add_weight(name='w', shape=(num_inputs, 1),
                                 initializer=normal)
        self.b = self.add_weight(name='b', shape=(1,), initializer='zeros')
```

```{.python .input #linear-regression-scratch-defining-the-model-1  n=7}
%%tab jax
class LinearRegressionScratch(d2l.Module):  #@save
    """The linear regression model implemented from scratch."""
    def __init__(self, num_inputs, lr, sigma=0.01, rngs=None):
        super().__init__()
        self.save_hyperparameters(ignore=['rngs'])
        rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
        self.w = nnx.Param(
            rngs.params.normal((num_inputs, 1)) * sigma)
        self.b = nnx.Param(jnp.zeros(1))
```

接着挂上 `forward` 和 `loss`——与 :numref:`sec_linear_scratch` 的 `linreg` 和 `squared_loss` 相同，只是从模型实例上读取 `self.w` 和 `self.b`。

```{.python .input #linear-regression-scratch-defining-the-model-2  n=8}
%%tab pytorch, tensorflow, jax
@d2l.add_to_class(LinearRegressionScratch)  #@save
def forward(self, X):
    return d2l.matmul(X, self.w) + self.b
```

```{.python .input #linear-regression-scratch-defining-the-model-2}
%%tab mxnet
@d2l.add_to_class(LinearRegressionScratch)  #@save
def forward(self, X):
    return d2l.matmul(X, self.w.data()) + self.b.data()
```

```{.python .input #linear-regression-scratch-defining-the-loss-function  n=9}
@d2l.add_to_class(LinearRegressionScratch)  #@save
def loss(self, y_hat, y):
    l = (y_hat - d2l.reshape(y, (-1, 1))) ** 2 / 2
    return d2l.reduce_mean(l)
```

接下来，把从零实现的小批量 SGD 更新规则包装成可复用的 `SGD(d2l.HyperParameters)` 类，并从 `LinearRegressionScratch.configure_optimizers` 返回它：

```{.python .input #linear-regression-scratch-defining-the-optimization-algorithm-1  n=11}
%%tab mxnet
class SGD(d2l.HyperParameters):  #@save
    """Minibatch stochastic gradient descent."""
    def __init__(self, params, lr):
        self.save_hyperparameters()

    def step(self, _):
        for param in self.params:
            param -= self.lr * param.grad
```

```{.python .input #linear-regression-scratch-defining-the-optimization-algorithm-1  n=11}
%%tab pytorch
class SGD(d2l.HyperParameters):  #@save
    """Minibatch stochastic gradient descent."""
    def __init__(self, params, lr):
        self.save_hyperparameters()

    def step(self):
        for param in self.params:
            param -= self.lr * param.grad

    def zero_grad(self):
        for param in self.params:
            if param.grad is not None:
                param.grad.zero_()
```

```{.python .input #linear-regression-scratch-defining-the-optimization-algorithm-1  n=12}
%%tab tensorflow
class SGD(d2l.HyperParameters):  #@save
    """Minibatch stochastic gradient descent."""
    def __init__(self, lr):
        self.save_hyperparameters()

    def apply_gradients(self, grads_and_vars):
        for grad, param in grads_and_vars:
            param.assign_sub(self.lr * grad)
```

```{.python .input #linear-regression-scratch-defining-the-optimization-algorithm-1  n=13}
%%tab jax
class SGD(d2l.HyperParameters):  #@save
    """Minibatch stochastic gradient descent."""
    # An optax optimizer is a pair of pure functions: `init` creates the
    # optimizer state, and `update` turns gradients into parameter updates.
    def __init__(self, lr):
        self.save_hyperparameters()

    def init(self, params):
        del params  # SGD keeps no state
        return optax.EmptyState()

    def update(self, updates, state, params=None):
        del params
        updates = jax.tree_util.tree_map(lambda g: -self.lr * g, updates)
        return updates, state
```

最后，`configure_optimizers` 把模型接到我们的 `SGD` 优化器上：

:begin_tab:`mxnet`
我们传给 `SGD` 的是 `.data()` 返回的底层数组，反向传播时梯度会写入它们的 `.grad` 属性。
:end_tab:

```{.python .input #linear-regression-scratch-defining-the-optimization-algorithm-2  n=14}
%%tab pytorch
@d2l.add_to_class(LinearRegressionScratch)  #@save
def configure_optimizers(self):
    return SGD([self.w, self.b], self.lr)
```

```{.python .input #linear-regression-scratch-defining-the-optimization-algorithm-2  n=14}
%%tab tensorflow
@d2l.add_to_class(LinearRegressionScratch)  #@save
def configure_optimizers(self):
    return SGD(self.lr)
```

```{.python .input #linear-regression-scratch-defining-the-optimization-algorithm-2  n=14}
%%tab jax
@d2l.add_to_class(LinearRegressionScratch)  #@save
def configure_optimizers(self):
    return SGD(self.lr)
```

```{.python .input #linear-regression-scratch-defining-the-optimization-algorithm-2  n=14}
%%tab mxnet
@d2l.add_to_class(LinearRegressionScratch)  #@save
def configure_optimizers(self):
    return SGD([self.w.data(), self.b.data()], self.lr)
```

## 数据
:label:`oo-design-data`

`DataModule` 基类是 `Module` 在数据侧的对等物。每个具体的数据集子类实现 `train_dataloader()` 和 `val_dataloader()`（通常都委托给 `get_dataloader(train=True/False)`）：

```{.python .input #oo-design-data}
class DataModule(d2l.HyperParameters):  #@save
    """The base class of data."""
    def __init__(self, root='../data', num_workers=4):
        self.save_hyperparameters()

    def get_dataloader(self, train):
        raise NotImplementedError

    def train_dataloader(self):
        return self.get_dataloader(train=True)

    def val_dataloader(self):
        return self.get_dataloader(train=False)
```

我们把 :numref:`sec_synthetic-regression-data` 的合成回归生成器打包进 `SyntheticRegressionData(d2l.DataModule)`。它一次性生成 `num_train + num_val` 个样本（默认 1,000 个训练样本和 1,000 个验证样本），让 `Trainer` 能在每个 epoch 后同时跟踪训练损失和留出的验证损失：

```{.python .input #synthetic-regression-data-generating-the-dataset-1}
%%tab pytorch, tensorflow, mxnet
class SyntheticRegressionData(d2l.DataModule):  #@save
    """Synthetic data for linear regression."""
    def __init__(self, w, b, noise=0.01, num_train=1000, num_val=1000,
                 batch_size=32):
        super().__init__()
        self.save_hyperparameters()
        self.X, self.y = d2l.synthetic_data(w, b, noise, num_train + num_val)
```

```{.python .input #synthetic-regression-data-generating-the-dataset-1}
%%tab jax
class SyntheticRegressionData(d2l.DataModule):  #@save
    """Synthetic data for linear regression."""
    def __init__(self, w, b, noise=0.01, num_train=1000, num_val=1000,
                 batch_size=32, key=None):
        super().__init__()
        self.save_hyperparameters()
        key = d2l.get_key() if key is None else key  # A new dataset per run
        self.X, self.y = d2l.synthetic_data(w, b, noise, num_train + num_val,
                                            key)
```

### 每个 Epoch 一个加载器


在 `get_dataloader` 内部，我们想要一个每个 epoch 可迭代一次的对象——每个 epoch 开始时重新洗牌训练切分，而按确定顺序读取验证切分。`get_tensorloader` 方法用切分的张量构建它。

:begin_tab:`jax, mxnet`
我们从零写一个 `ArrayLoader` 类，包装 :numref:`sec_linear_scratch` 中逐切片的索引重排逻辑：
:end_tab:

```{.python .input #synthetic-regression-data-reusable-data-loaders-1}
%%tab jax
class ArrayLoader:  #@save
    """Minibatches of in-memory arrays, reshuffled each pass if shuffle."""
    def __init__(self, arrays, batch_size, shuffle=False, drop_last=False,
                 key=None):
        self.arrays = tuple(np.asarray(a) for a in arrays)  # On the host
        self.batch_size, self.shuffle = batch_size, shuffle
        self.drop_last = drop_last
        if shuffle and key is None:  # A new order on each run
            key = d2l.get_key()
        self.key = key

    def __len__(self):
        n = len(self.arrays[0])
        if self.drop_last:
            return n // self.batch_size
        return (n + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        n = len(self.arrays[0])
        if self.shuffle:  # A new key, and hence a new order, on every pass
            self.key, key = jax.random.split(self.key)
            order = np.asarray(jax.random.permutation(key, n))
        else:
            order = np.arange(n)
        for i in range(len(self)):
            start = i * self.batch_size
            batch_indices = order[start : start + self.batch_size]
            yield tuple(a[batch_indices] for a in self.arrays)
```

```{.python .input #synthetic-regression-data-reusable-data-loaders-1}
%%tab mxnet
class ArrayLoader:  #@save
    """Minibatches of in-memory arrays, reshuffled each pass if shuffle."""
    def __init__(self, arrays, batch_size, shuffle=False, drop_last=False):
        self.arrays = tuple(arrays)
        self.batch_size, self.shuffle = batch_size, shuffle
        self.drop_last = drop_last

    def __len__(self):
        n = len(self.arrays[0])
        if self.drop_last:
            return n // self.batch_size
        return (n + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        order = mnp.arange(len(self.arrays[0]), dtype='int32')
        if self.shuffle:  # A new random order on every pass
            mnp.random.shuffle(order)
        for i in range(len(self)):
            start = i * self.batch_size
            batch_indices = order[start : start + self.batch_size]
            yield tuple(a[batch_indices] for a in self.arrays)
```

:begin_tab:`pytorch`
`TensorDataset` 沿首样本轴对齐张量，`DataLoader` 把它们切成小批量，且只要 `shuffle=True`，每轮都会自动重新洗牌。
:end_tab:

:begin_tab:`tensorflow`
`from_tensor_slices` 跨张量配对样本，`shuffle` 从缓冲区抽样（训练用整个切分大小以保证均匀洗牌，验证用 `1` 以保持顺序），`batch` 把它们组成小批量。
:end_tab:

:begin_tab:`jax`
`get_tensorloader` 切出所请求的切分，并把张量包进 `ArrayLoader`。
:end_tab:

:begin_tab:`mxnet`
`get_tensorloader` 切出所请求的切分，并把张量包进 `ArrayLoader`（与 Gluon 的 `DataLoader` 逐样本组装小批量不同，`ArrayLoader` 每个张量只用一次向量化切片就取回整批）。
:end_tab:

```{.python .input #synthetic-regression-data-concise-implementation-of-the-data-loader-1}
%%tab pytorch
@d2l.add_to_class(d2l.DataModule)  #@save
def get_tensorloader(self, tensors, train, indices=slice(0, None)):
    tensors = tuple(a[indices] for a in tensors)
    dataset = torch.utils.data.TensorDataset(*tensors)
    return torch.utils.data.DataLoader(dataset, self.batch_size,
                                       shuffle=train)
```

```{.python .input #synthetic-regression-data-concise-implementation-of-the-data-loader-1}
%%tab tensorflow
@d2l.add_to_class(d2l.DataModule)  #@save
def get_tensorloader(self, tensors, train, indices=slice(0, None)):
    tensors = tuple(a[indices] for a in tensors)
    shuffle_buffer = tensors[0].shape[0] if train else 1
    return tf.data.Dataset.from_tensor_slices(tensors).shuffle(
        buffer_size=shuffle_buffer).batch(self.batch_size)
```

```{.python .input #synthetic-regression-data-concise-implementation-of-the-data-loader-1}
%%tab jax
@d2l.add_to_class(d2l.DataModule)  #@save
def get_tensorloader(self, tensors, train, indices=slice(0, None)):
    tensors = tuple(a[indices] for a in tensors)
    return ArrayLoader(tensors, self.batch_size, shuffle=train)
```

```{.python .input #synthetic-regression-data-concise-implementation-of-the-data-loader-1}
%%tab mxnet
@d2l.add_to_class(d2l.DataModule)  #@save
def get_tensorloader(self, tensors, train, indices=slice(0, None)):
    tensors = tuple(a[indices] for a in tensors)
    return ArrayLoader(tensors, self.batch_size, shuffle=train)
```

现在 `SyntheticRegressionData.get_dataloader` 只有两行——切出训练切分或验证切分，并委托给 `get_tensorloader`：

```{.python .input #synthetic-regression-data-concise-implementation-of-the-data-loader-2}
@d2l.add_to_class(SyntheticRegressionData)  #@save
def get_dataloader(self, train):
    i = slice(0, self.num_train) if train else slice(self.num_train, None)
    return self.get_tensorloader((self.X, self.y), train, i)
```

让我们实例化合成数据集，重做刚才让裸生成器栽跟头的两轮遍历测试：

```{.python .input #oo-design-a-loader-for-every-epoch-1}
data = SyntheticRegressionData(w=d2l.tensor([2, -3.4]), b=4.2)
```

```{.python .input #synthetic-regression-data-concise-implementation-of-the-data-loader-3  n=4}
loader = data.train_dataloader()
sizes = [len(y) for X, y in loader]
print(f'{len(sizes)} minibatches, the last of size {sizes[-1]}')
print(f'second pass: {len([y for X, y in loader])} minibatches')
for _ in range(2):  # Each new pass starts in a new random order
    X, y = next(iter(loader))
    print('a new pass starts with labels', d2l.numpy(y[:3, 0]).round(2))
```

这一次，两轮遍历都产出全部 $32$ 个小批量（以 $8$ 个样本的余数批收尾），而且每轮都以新的随机顺序开始。更好的是，不遍历数据集也能直接查询 `len(loader)`：

```{.python .input #synthetic-regression-data-concise-implementation-of-the-data-loader-4}
len(loader)
```

## 训练
:label:`oo-design-training`

### 训练循环与历史记录

现在构建 `Trainer`——把 `Module` 和 `DataModule` 接在一起的引擎。调用 `trainer.fit(model, data)` 会准备数据加载器，挂上模型及其优化器，并运行 `max_epochs` 轮。每个 epoch 中，`fit_epoch` 扫过训练小批量（更新参数并平均训练指标），然后对验证小批量调用 `validate`，把各 epoch 的均值记录进 `self.history`，并更新一块实时的 `ProgressBoard` 图：

```{.python .input #oo-design-training}
class Trainer(d2l.HyperParameters):  #@save
    """Fit a Module to a DataModule, keeping a per-epoch history."""
    def __init__(self, max_epochs, num_gpus=0, gradient_clip_val=0):
        self.save_hyperparameters()
        self.board = ProgressBoard(xlabel='epoch', ylabel='loss')

    def prepare_data(self, data):
        self.train_dataloader = data.train_dataloader()
        self.val_dataloader = data.val_dataloader()

    def prepare_model(self, model):
        self.model = model

    def prepare_optimizer(self, model):
        self.optim = model.configure_optimizers()
```

:begin_tab:`pytorch`
为了支持 :numref:`sec_scheduler` 中的学习率调度，若 `configure_optimizers` 返回可选的 `(optimizer, scheduler)` 元组，`prepare_optimizer` 也会将其解包。
:end_tab:

:begin_tab:`jax`
`prepare_model` 创建两个共享参数的模型视图——一个用于训练、一个用于评估——让 dropout 和批量归一化之类的层在各模式下行为得当。`prepare_optimizer` 把 Optax 的梯度变换包进 `nnx.Optimizer`，并缓存变换结构，让重复的拟合能复用编译好的 JIT 内核。
:end_tab:

```{.python .input #oo-design-training-3}
%%tab pytorch
@d2l.add_to_class(Trainer)  #@save
def prepare_optimizer(self, model):
    """`configure_optimizers` may also return a learning-rate scheduler."""
    # PyTorch steps a schedule with a separate object (sec_scheduler)
    optim = model.configure_optimizers()
    self.optim, self.scheduler = (optim if isinstance(optim, tuple)
                                  else (optim, None))
```

```{.python .input #oo-design-training-3}
%%tab jax
@d2l.add_to_class(Trainer)  #@save
def prepare_model(self, model):
    # Two views that share the parameters: layers such as dropout behave
    # differently in training and in evaluation
    self.model = model
    self.train_model = nnx.view(model, deterministic=False,
                                use_running_average=False,
                                raise_if_not_found=False)
    self.val_model = nnx.view(model, deterministic=True,
                              use_running_average=True,
                              raise_if_not_found=False)

#@save
optimizer_cache = {}  # The most recent optax transformation, by its key

# Reusing the transformation lets a later fit of a model with the same
# structure reuse the compiled training step

@d2l.add_to_class(Trainer)  #@save
def prepare_optimizer(self, model):
    key = (jax.tree.structure(model), type(model).configure_optimizers)
    if key not in optimizer_cache:
        optimizer_cache.clear()  # One entry: it may refer to a model
        optimizer_cache[key] = model.configure_optimizers()
    self.optim = nnx.Optimizer(model, optimizer_cache[key], wrt=nnx.Param)
```

`fit(model, data)` 方法实现的外层循环与 :numref:`sec_linear_scratch` 的 `train` 函数相同。在运行三个准备钩子之后，它循环 `max_epochs` 个 epoch：每个 epoch 中，`fit_epoch()` 扫过训练加载器并返回训练指标均值，`validate()` 评估验证加载器（若存在），`record()` 则记录并绘制两者。

```{.python .input #oo-design-training-1}
@d2l.add_to_class(Trainer)  #@save
def fit(self, model, data):
    self.prepare_data(data)
    self.prepare_model(model)
    self.prepare_optimizer(model)
    self.history = collections.defaultdict(list)
    self.board.clear()
    self.board.xlim = [0, self.max_epochs]
    for self.epoch in range(self.max_epochs):
        # The training mean averages over the epoch, so it sits mid-epoch
        self.record('train', self.fit_epoch(), x=self.epoch + 0.5)
        if self.val_dataloader is not None:
            self.record('val', self.validate(), x=self.epoch + 1)
        self.board.show(final=False)
    self.board.show()

@d2l.add_to_class(Trainer)  #@save
def record(self, split, metrics, x):
    for name in sorted(metrics, key=lambda name: (name != 'loss', name)):
        self.history[f'{split}_{name}'].append(metrics[name])
        self.board.draw(x, metrics[name], f'{split}_{name}')
```

注意，`fit` 把当前 epoch 编号暴露在 `self.epoch` 上，本身不返回任何东西——所有被记录的曲线都住在 `trainer.history` 里，那是一个按切分与指标名索引的列表字典（`'train_loss'`、`'val_loss'`，以及日后的 `'val_acc'`）。于是 `trainer.history['val_loss'][-1]` 立即取到最终验证损失。把 `'loss'` 排在最前，保证了进度板上各模型曲线颜色的一致性。

两条曲线并不画在同一位置，:numref:`fig_oo_epoch_timeline` 说明了原因。epoch $e$ 的训练损失是该 epoch 全部小批量步的均值，每步用的参数都不同，所以 `fit` 把它画在 epoch 的中点 $e + \frac{1}{2}$ 处。验证损失只计算一次，用的是该 epoch 结束时的参数，画在 $e + 1$ 处。

![进度板上的一个 epoch。各小批量的损失（灰）随参数改进而下降；其均值即训练损失，画在 $e + \frac{1}{2}$ 处。验证损失用 epoch 结束时的参数计算，画在 $e + 1$ 处。](../img/mdl-linreg-epoch-timeline.svg)
:label:`fig_oo_epoch_timeline`

### Epoch 均值

由于一个 epoch 的最后一个小批量常常小于 `batch_size`（例如 $1{,}000 = 31 \times 32 + 8$），对逐批均值做不加权平均，会让末批的 8 个样本与此前每批的 32 个样本持有完全相同的一票。我们的 `Averager` 辅助类按各批的批大小 `n` 加权累加指标，因此 `avg.mean()` 返回的总是整个切分上精确的逐样本平均：

```{.python .input #linear-regression-scratch-training-5}
class Averager:  #@save
    """Example-weighted means of batch metrics, summed on the device."""
    def __init__(self):
        self.sums, self.n = {}, 0

    def add(self, metrics, n):
        for name, value in metrics.items():
            self.sums[name] = self.sums.get(name, 0) + value * n
        self.n += n

    def mean(self):
        """One host synchronization per metric; the loss comes first."""
        names = sorted(self.sums, key=lambda name: (name != 'loss', name))
        return {name: float(self.sums[name]) / self.n for name in names}
```

### 训练与验证循环

接着，`validate` 和 `fit_epoch` 在四个框架上执行逐批的验证与训练循环（并备有可选的梯度裁剪 `gradient_clip_val`，供 :numref:`chap_rnn` 的循环网络使用）：

```{.python .input #linear-regression-scratch-training-1  n=15}
@d2l.add_to_class(d2l.Trainer)  #@save
def prepare_batch(self, batch):
    return batch
```

因为这个训练器将原样运行本书余下每个模型，它比裸的线性回归所需的略长——但其算法核心仍是 :numref:`fig_linreg_sgd_cycle` 的精确四步 SGD 循环（前向计算、损失、反向传播、参数更新），外加几个面向后续章节、目前处于休眠的钩子。

:begin_tab:`pytorch`
两个 `if` 块是梯度裁剪和学习率调度器的钩子。在把指标传给 `Averager` 前调用 `.detach()`，可防止滚动累加的损失把每个小批量的计算图都留在内存中；`model.train()`/`model.eval()` 则在我们引入 dropout 和批量归一化后切换这些层的行为。
:end_tab:

:begin_tab:`mxnet`
`self.optim.step(1)` 传入批大小 `1`，因为我们的损失已经是小批量均值。对上一批损失调用 `wait_to_read()`，让 Python 最多比 MXNet 的异步后端领先一个小批量，从而约束内存占用。
:end_tab:

:begin_tab:`tensorflow`
由于从 Python 逐个急切执行 TensorFlow 开销很大，这个 `prepare_model` 覆写会先跑一次哑前向（让 Keras 具现所有层变量），再用 `tf.function` 包装 `train_step` 和 `val_step`，把它们编译成快速的融合计算图。
:end_tab:

:begin_tab:`jax`
用 `@nnx.jit` 装饰 `_trainer_train_step` 和 `_trainer_validation_step`，把前向、损失、梯度和优化器更新编译成单个融合的 XLA 计算。传 `has_aux=True` 让 `nnx.grad` 对 `out['loss']` 求导，同时把完整的指标字典与梯度一起返回。
:end_tab:

```{.python .input #linear-regression-scratch-training-2  n=16}
%%tab pytorch
@d2l.add_to_class(d2l.Trainer)  #@save
def fit_epoch(self):
    self.model.train()
    metrics = d2l.Averager()
    for batch in map(self.prepare_batch, self.train_dataloader):
        out = d2l.as_metrics(self.model.training_step(batch))
        self.optim.zero_grad()
        out['loss'].backward()
        if self.gradient_clip_val > 0:  # To be discussed later
            self.clip_gradients(self.gradient_clip_val, self.model)
        with torch.no_grad():
            self.optim.step()
        if self.scheduler is not None:
            self.scheduler.step()
        metrics.add({k: v.detach() for k, v in out.items()}, len(batch[-1]))
    return metrics.mean()

@d2l.add_to_class(d2l.Trainer)  #@save
def validate(self):
    self.model.eval()
    metrics = d2l.Averager()
    with torch.no_grad():
        for batch in map(self.prepare_batch, self.val_dataloader):
            metrics.add(d2l.as_metrics(self.model.validation_step(batch)),
                        len(batch[-1]))
    return metrics.mean()
```

```{.python .input #linear-regression-scratch-training-2  n=17}
%%tab mxnet
@d2l.add_to_class(d2l.Trainer)  #@save
def fit_epoch(self):
    metrics, previous = d2l.Averager(), None
    for batch in map(self.prepare_batch, self.train_dataloader):
        with autograd.record():
            out = d2l.as_metrics(self.model.training_step(batch))
        out['loss'].backward()
        if self.gradient_clip_val > 0:
            self.clip_gradients(self.gradient_clip_val, self.model)
        self.optim.step(1)
        metrics.add(out, len(batch[-1]))
        if previous is not None:  # Python stays one step ahead at most
            previous.wait_to_read()
        previous = out['loss']
    return metrics.mean()

@d2l.add_to_class(d2l.Trainer)  #@save
def validate(self):
    metrics = d2l.Averager()
    for batch in map(self.prepare_batch, self.val_dataloader):
        metrics.add(d2l.as_metrics(self.model.validation_step(batch)),
                    len(batch[-1]))
    return metrics.mean()
```

```{.python .input #linear-regression-scratch-training-2  n=18}
%%tab tensorflow
@d2l.add_to_class(d2l.Trainer)  #@save
def prepare_model(self, model):
    self.model = model
    loader = (self.train_dataloader if self.train_dataloader is not None
              else self.val_dataloader)  # `evaluate` has no training data
    batch = self.prepare_batch(next(iter(loader)))
    model(*batch[:-1], training=False)  # Keras creates the variables here
    self._train_step = tf.function(self.train_step, reduce_retracing=True)
    self._val_step = tf.function(self.val_step, reduce_retracing=True)

@d2l.add_to_class(d2l.Trainer)  #@save
def train_step(self, batch):
    with tf.GradientTape() as tape:
        out = d2l.as_metrics(self.model.training_step(batch))
    params = self.model.trainable_variables
    grads = tape.gradient(out['loss'], params)
    if self.gradient_clip_val > 0:
        grads = self.clip_gradients(self.gradient_clip_val, grads)
    self.optim.apply_gradients(zip(grads, params))
    return out

@d2l.add_to_class(d2l.Trainer)  #@save
def val_step(self, batch):
    return d2l.as_metrics(self.model.validation_step(batch))

@d2l.add_to_class(d2l.Trainer)  #@save
def fit_epoch(self):
    metrics = d2l.Averager()
    for batch in map(self.prepare_batch, self.train_dataloader):
        metrics.add(self._train_step(batch), len(batch[-1]))
    return metrics.mean()

@d2l.add_to_class(d2l.Trainer)  #@save
def validate(self):
    metrics = d2l.Averager()
    for batch in map(self.prepare_batch, self.val_dataloader):
        metrics.add(self._val_step(batch), len(batch[-1]))
    return metrics.mean()
```

```{.python .input #linear-regression-scratch-training-2  n=19}
%%tab jax
@nnx.jit  #@save
def _trainer_train_step(model, optimizer, batch):
    def loss_fn(model):
        out = d2l.as_metrics(model.training_step(batch))
        return out['loss'], out
    grads, out = nnx.grad(loss_fn, has_aux=True)(model)
    optimizer.update(model, grads)
    return out

@nnx.jit  #@save
def _trainer_validation_step(model, batch):
    return d2l.as_metrics(model.validation_step(batch))

@d2l.add_to_class(d2l.Trainer)  #@save
def fit_epoch(self):
    metrics = d2l.Averager()
    for batch in map(self.prepare_batch, self.train_dataloader):
        metrics.add(_trainer_train_step(self.train_model, self.optim, batch),
                    len(batch[-1]))
    return metrics.mean()

@d2l.add_to_class(d2l.Trainer)  #@save
def validate(self):
    metrics = d2l.Averager()
    for batch in map(self.prepare_batch, self.val_dataloader):
        metrics.add(_trainer_validation_step(self.val_model, batch),
                    len(batch[-1]))
    return metrics.mean()
```

### 进度板

最后，`ProgressBoard` 在笔记本执行时实时渲染逐 epoch 的学习曲线（静默批量运行时可通过 `trainer.board.display = False` 关闭显示）：

```{.python .input #oo-design-utilities-6}
class ProgressBoard(d2l.HyperParameters):  #@save
    """Curves that grow during training; `show` redraws them."""
    def __init__(self, xlabel=None, ylabel=None, xlim=None, ylim=None,
                 xscale='linear', yscale='linear', figsize=(3.5, 2.5),
                 display=True):
        self.save_hyperparameters()
        self.clear()

    def clear(self):
        """Forget all curves; the next `show` starts a new figure."""
        self.data, self.handle = {}, None

    def draw(self, x, y, label):
        """Append the point (x, y) to the curve called `label`."""
        xs, ys = self.data.setdefault(label, ([], []))
        xs.append(x)
        ys.append(y)

    def show(self, final=True):
        raise NotImplementedError
```

## 再次训练线性回归

让我们端到端地测试新组装的 `Module`、`DataModule` 和 `Trainer` 类：在 `SyntheticRegressionData` 上训练 `LinearRegressionScratch` 共 10 个 epoch，并检查恢复的参数：

```{.python .input #oo-design-training-linear-regression-again-1}
model = LinearRegressionScratch(2, lr=0.03)
trainer = d2l.Trainer(max_epochs=10)
trainer.board.yscale = 'log'
trainer.fit(model, data)
```

验证损失走出与 :numref:`sec_linear_scratch` 完全相同的轨迹：每个 epoch 约缩小 $7\times$，直到在 $5 \times 10^{-5}$ 附近的噪声底走平，而训练曲线就压在它上面（只有 $3$ 个参数、$1{,}000$ 个样本，模型几乎记不住任何标签噪声）。让我们数值地核验最终验证损失与参数恢复误差：

```{.python .input #oo-design-training-linear-regression-again-2}
%%tab pytorch, tensorflow
w_error = d2l.numpy(d2l.reshape(model.w, data.w.shape) - data.w)
b_error = d2l.numpy(model.b - data.b)
print(f"validation loss: {trainer.history['val_loss'][-1]:.1e}")
print('error in w:', ', '.join(f'{e:.1e}' for e in w_error))
print('error in b:', ', '.join(f'{e:.1e}' for e in b_error))
```

```{.python .input #oo-design-training-linear-regression-again-2}
%%tab mxnet
w_error = d2l.numpy(d2l.reshape(model.w.data(), data.w.shape) - data.w)
b_error = d2l.numpy(model.b.data() - data.b)
print(f"validation loss: {trainer.history['val_loss'][-1]:.1e}")
print('error in w:', ', '.join(f'{e:.1e}' for e in w_error))
print('error in b:', ', '.join(f'{e:.1e}' for e in b_error))
```

```{.python .input #oo-design-training-linear-regression-again-2}
%%tab jax
w_error = d2l.numpy(d2l.reshape(model.w[...], data.w.shape) - data.w)
b_error = d2l.numpy(model.b[...] - data.b)
print(f"validation loss: {trainer.history['val_loss'][-1]:.1e}")
print('error in w:', ', '.join(f'{e:.1e}' for e in w_error))
print('error in b:', ', '.join(f'{e:.1e}' for e in b_error))
```

训练与验证损失都平滑地降到 $0.00005$ 的噪声底，恢复的参数在千分之一左右吻合 $(\mathbf{w}^*, b^*)$——这确认了面向对象的框架复现了独立的从零循环，同时把未来的章节从样板中解放出来。在 :numref:`sec_linear_concise` 中，我们再进一步，用手写的张量、平方损失和 `SGD` 类换成各框架内置的层、损失与优化器。

## 小结

为了让后续章节专注于建模而非重复的训练样板，`d2l` 库把模型（`Module`）、数据集（`DataModule`）和优化循环（`Trainer`）分开，并辅以 `@add_to_class`、`HyperParameters`、`Averager` 和 `ProgressBoard`。`DataModule` 返回可跨多轮使用的加载器，每轮重新洗牌训练样本而不会在一轮后耗尽；`Averager` 按样本数加权每个小批量指标，使不完整的末批永远不会扭曲 epoch 级的均值。由于 `Module` 暴露了干净的返回值契约（`training_step`、`validation_step` 和 `configure_optimizers`），任何模型——无论是像 `LinearRegressionScratch` 那样由原始张量构建，还是由框架层构建——都通过同一个 `trainer.fit(model, data)` 调用来训练和验证。

## 练习

1. **读懂训练曲线。** 训练器把每个 epoch 的平均训练损失画在 epoch 中点，把验证损失画在 epoch 末尾。
    1. 训练早期，训练曲线常常位于验证曲线之上，尽管两组样本来自同一分布。从两个均值的计算方式解释原因。
    1. 假设 `fit` 像验证损失那样计算训练损失——用每个 epoch 结束时的参数。这会让每个 epoch 付出什么代价？此后两条曲线之间的差距又度量什么？

1. [code] **早停。** 固定 epoch 数的训练可能停得太早或太晚。编写一个 `d2l.Trainer` 的子类：一旦验证损失连续 `patience` 个 epoch 没有下降，其 `fit` 就结束训练，且只从 `self.history` 判断。解释为什么任何模型类或数据集类都不必改动。在合成回归数据上用较大的 `max_epochs` 测试你的训练器。


1. [code] **普朗克定律。** ● 同一套 `Module` 和 `Trainer` 能拟合任何损失可微的模型，不止是线性模型。用[普朗克定律](https://en.wikipedia.org/wiki/Planck%27s_law)，从黑体在若干波长上光谱辐亮度的测量值确定其温度。光谱辐亮度为

    $$B(\lambda, T) = \frac{2 hc^2}{\lambda^5} \cdot \left(\exp \frac{h c}{\lambda k T} - 1\right)^{-1},$$

    其中 $\lambda$ 是波长，$T$ 是温度，$c$ 是光速，$h$ 是普朗克常数，$k$ 是玻尔兹曼常数。在已知 $T$ 下生成测量值，然后编写一个 `d2l.Module` 子类：其 `forward` 以 $T$ 为唯一参数计算 $B(\lambda, T)$，并用 `d2l.Trainer` 拟合。拟合前先选择让 $B$ 与 $T$ 都在一个数量级上的单位。

:begin_tab:`mxnet`
1. **不完整的末批小批量。** 每个切分 1,000 个样本、`batch_size=32` 时，每个加载器都以一个 8 样本的不完整小批量收尾。给定 `drop_last=True` 时 `ArrayLoader` 会丢弃它。训练加载器每个 epoch 重新洗牌，验证加载器则按固定顺序读取。对每个加载器，说明多次 epoch 之下被丢弃的不完整小批量会漏掉哪些样本，并判断对哪个加载器而言丢弃是可以接受的。
:end_tab:

:begin_tab:`pytorch`
1. **不完整的末批小批量。** 每个切分 1,000 个样本、`batch_size=32` 时，每个加载器都以一个 8 样本的不完整小批量收尾。给定 `drop_last=True` 时 `DataLoader` 会丢弃它。训练加载器每个 epoch 重新洗牌，验证加载器则按固定顺序读取。对每个加载器，说明多次 epoch 之下被丢弃的不完整小批量会漏掉哪些样本，并判断对哪个加载器而言丢弃是可以接受的。
:end_tab:

:begin_tab:`tensorflow`
1. **不完整的末批小批量。** 每个切分 1,000 个样本、`batch_size=32` 时，每个加载器都以一个 8 样本的不完整小批量收尾。给定 `drop_remainder=True` 时 `Dataset.batch` 会丢弃它。训练加载器每个 epoch 重新洗牌，验证加载器则按固定顺序读取。对每个加载器，说明多次 epoch 之下被丢弃的不完整小批量会漏掉哪些样本，并判断对哪个加载器而言丢弃是可以接受的。
:end_tab:

:begin_tab:`jax`
1. **不完整的末批小批量。** 每个切分 1,000 个样本、`batch_size=32` 时，每个加载器都以一个 8 样本的不完整小批量收尾。给定 `drop_last=True` 时 `ArrayLoader` 会丢弃它。
    1. 训练加载器每个 epoch 重新洗牌，验证加载器则按固定顺序读取。对每个加载器，说明多次 epoch 之下被丢弃的不完整小批量会漏掉哪些样本，并判断对哪个加载器而言丢弃是可以接受的。
    1. 编译的步骤对每个新的输入形状都要编译一次。数一数保留不完整小批量会让训练步和验证步在十个 epoch 内各编译多少次，并与每个 epoch 丢弃 8 个样本的代价比较。
:end_tab:

1. [code] **即时生成。** 编写一个不存储任何 $\mathbf{X}$ 或 $\mathbf{y}$ 的 `DataModule` 子类。它的训练加载器改为在每次被请求小批量时，从数据生成过程即时抽出一个新小批量。
    1. 新小批量组成的流没有天然的终点，但 `Trainer` 只在扫完一遍训练加载器时才结束一个 epoch。决定一个 epoch 产出多少个小批量，让每轮都停在那里，并让 `len` 返回该数。
    1. 决定验证加载器是否也应在每轮即时抽取新样本，并实现你的选择。用验证损失的用途来论证。

:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/6645)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/6646)
:end_tab:

:begin_tab:`tensorflow`
[Discussions](https://d2l.discourse.group/t/6647)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/17974)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §2.4]{.kicker}

面向对象的深度学习设计<br>
**Module · DataModule · Trainer · 可复用数据加载器 · 按样本数加权的 epoch 均值**
:::
:::

::: {.slide title="为什么解耦模型、数据集与训练循环？"}
[软件架构动机]{.kicker}

::: {.cols .vc}
::: {.col}
```{.python #oo-design-exercises-3}
for epoch in range(num_epochs):
    for X, y in train_data:                     # owned by DataModule
        loss = loss_fn(net(X), y)               # owned by Module
        update(params, gradient(loss, params))  # owned by Module + Trainer
    val_loss = mean_loss(net, val_data)         # owned by Module + DataModule
    record(epoch, val_loss)                     # owned by Trainer
```

- **关注点分离：** 把每个实验分解到 `DataModule`、`Module` 和 `Trainer`，用一套可复用的框架取代 $N \times M$ 份重复的循环。
:::

::: {.col .fig}
@fig:ch02-lr-oo-decouple
:::
:::
:::

::: {.slide title="d2l 框架的三个核心抽象"}
[类的职责与接口]{.kicker}

::: {.cols .vc}
::: {.col}
- **`DataModule`（数据）：** 持有原始数组/文件与切分索引，暴露 `train_dataloader()` 和 `val_dataloader()`。
- **`Module`（模型）：** 持有可训练参数与层，定义 `forward(X)`、`loss(y_hat, y)`、`training_step(batch)` 和 `configure_optimizers()`。
- **`Trainer`（训练循环）：** 经 `fit(model, data)` 把任意 `Module` 接到任意 `DataModule`，驱动 `fit_epoch()`、`validate()` 和 `ProgressBoard`。
:::

::: {.col .fig .big}
![](../img/mdl-linreg-oo-classes.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="笔记本工具：add_to_class 与 HyperParameters"}
[干净的文学化代码]{.kicker}

::: {.cols .vc}
::: {.col}
@oo-design-utilities-2

@oo-design-utilities-3

- **增量方法与自动绑定：** `@add_to_class(Class)` 跨笔记本单元附加方法，`self.save_hyperparameters()` 自动把 `__init__` 参数绑到 `self` 上。
:::

::: {.col .fig}
@fig:ch02-lr-oo-utilities
:::
:::
:::

::: {.slide title="Module 基类的契约"}
[模型抽象]{.kicker}

::: {.cols .vc}
::: {.col}
- **前向与损失（`forward`、`loss`）：** `forward(X)` 默认委托给 `self.net(X)`；`loss(y_hat, y)` 计算逐小批量的标量目标。
- **步骤钩子（`training_step`、`validation_step`）：** 解包 `*batch[:-1]` 与 `batch[-1]`，返回标量损失或指标字典（经 `as_metrics` 归一）。
- **与训练器零耦合：** 模型绝不直接打印、绘图或改动训练器状态。
:::

::: {.col .fig .big}
@fig:ch02-lr-module-contract
:::
:::
:::

::: {.slide title="把从零实现的线性回归打包进 Module"}
[LinearRegressionScratch]{.kicker}

::: {.cols .vc}
::: {.col}
@linear-regression-scratch-defining-the-model-1

@linear-regression-scratch-defining-the-model-2

- **参数注册：** 把原始张量注册为模块参数，使其可被梯度计算和设备迁移发现。
:::

::: {.col .fig}
@fig:ch02-lr-scratch-module
:::
:::
:::

::: {.slide title="把从零的 SGD 更新包装成优化器"}
[优化器接口]{.kicker}

::: {.cols .vc}
::: {.col}
@linear-regression-scratch-defining-the-optimization-algorithm-1

@linear-regression-scratch-defining-the-optimization-algorithm-2
:::

::: {.col .fig}
@fig:ch02-lr-sgd-class
:::
:::
:::

::: {.slide title="DataModule 与可复用的多轮数据加载器"}
[数据流水线抽象]{.kicker}

::: {.cols .vc}
::: {.col}
@synthetic-regression-data-concise-implementation-of-the-data-loader-2

- **可复用加载器为何胜过裸生成器：** Python 的 `yield` 生成器在第 1 轮后就耗尽，而 `get_tensorloader` 返回的加载器在每个 epoch 都创建一个新洗牌的迭代器，并以 $O(1)$ 支持 `len(loader)`。
:::

::: {.col .fig}
@fig:ch02-lr-reusable-loader
:::
:::
:::

::: {.slide title="在合成数据上验证多轮重洗牌"}
[加载器行为]{.kicker}

调用 `data.train_dataloader()` 返回可复用的加载器：每轮产出 $32$ 个小批量（以 $8$ 样本余数批收尾），每个 epoch 以新的随机排列开始：

@!synthetic-regression-data-concise-implementation-of-the-data-loader-3

@synthetic-regression-data-concise-implementation-of-the-data-loader-4
:::

::: {.slide title="陷阱：不加权的批均值会扭曲 epoch 均值"}
[按样本数加权的 epoch 均值]{.kicker}

::: {.cols .vc}
::: {.col}
@linear-regression-scratch-training-5

- **精确的样本加权：** 由于 $1{,}000 = 31 \times 32 + 8$，不加权平均把末尾 8 个样本的权重放大 $4\times$；`Averager` 按每批大小 $n_b$ 加权。
:::

::: {.col .fig}
@fig:ch02-lr-averager-weights
:::
:::
:::

::: {.slide title="Trainer 外层循环与逐 epoch 历史"}
[驱动训练循环]{.kicker}

@oo-design-training-1
:::

::: {.slide title="训练点与验证点落在哪里"}
[驱动训练循环]{.kicker}

::: {.cols .vc}
::: {.col}
- **epoch 中点 vs. epoch 末尾坐标：** `fit_epoch()` 跨更新平均训练损失并画在 $x = \text{epoch} + 0.5$，而 `validate()` 评估 epoch 末尾的权重并画在 $x = \text{epoch} + 1.0$。
:::

::: {.col .fig}
@fig:ch02-lr-trainer-timeline
:::
:::
:::

::: {.slide title="fit_epoch 与 validate 内部：四步核心" only="pytorch"}
[逐小批量执行]{.kicker}

::: {.cols .vc}
::: {.col}
```{.python #oo-design-exercises-1}
for batch in map(self.prepare_batch, self.train_dataloader):
    out = d2l.as_metrics(self.model.training_step(batch))
    self.optim.zero_grad()
    out['loss'].backward()
    with torch.no_grad():
        self.optim.step()
    metrics.add({k: v.detach() for k, v in out.items()}, len(batch[-1]))
return metrics.mean()
```

- **计算图脱钩：** 对要记录的指标调用 `.detach()`，立即释放每个批的 autograd 图。
:::

::: {.col .fig}
@fig:ch02-lr-detach-graph
:::
:::
:::

::: {.slide title="fit_epoch 与 validate 内部：四步核心" only="tensorflow"}
[逐小批量执行]{.kicker}

- **编译的步骤：** `train_step` 在 `tf.GradientTape` 下记录前向、算梯度并施加更新；`prepare_model` 用 `tf.function` 包装它，使整个步骤以单个编译图运行。
- **薄的外层循环：** `fit_epoch` 只把小批量喂给编译的步骤，并把每个返回的指标加进按样本数加权的 `Averager`。
:::

::: {.slide title="fit_epoch 与 validate 内部：四步核心" only="jax"}
[逐小批量执行]{.kicker}

- **编译的步骤：** `_trainer_train_step` 用 `nnx.grad(..., has_aux=True)` 计算损失与梯度并更新优化器，全部在一个 `@nnx.jit` 编译的 XLA 计算内完成。
- **薄的外层循环：** `fit_epoch` 只把小批量喂给编译的步骤，并把每个返回的指标加进按样本数加权的 `Averager`。
:::

::: {.slide title="fit_epoch 与 validate 内部：四步核心" only="mxnet"}
[逐小批量执行]{.kicker}

- **每批四步：** `fit_epoch` 在 `autograd.record()` 下记录前向与损失，调用 `backward()`，并施加 `self.optim.step(1)`（我们的损失已是小批量均值）。
- **有界的异步：** 等待上一批的损失（`wait_to_read()`）让 Python 最多比 MXNet 的异步后端领先一个小批量。
:::

::: {.slide title="ProgressBoard 实时绘图接口"}
[可视化训练进度]{.kicker}

`ProgressBoard` 原位重绘实时的训练与验证曲线：

@oo-design-utilities-6
:::

::: {.slide title="ProgressBoard：绘图坐标与无头模式"}
[可视化训练进度]{.kicker}

- **epoch 中点的训练 vs. epoch 末尾的验证：** 把 `'train_loss'` 画在 $x = \text{epoch} + 0.5$、`'val_loss'` 画在 $x = \text{epoch} + 1.0$，使每条曲线与其参数被评估的平均时刻对齐。
- **无头 / 批量模式：** 设 `trainer.board.display = False` 关闭图形渲染，同时仍为超参数扫描填充 `trainer.history`。
:::

::: {.slide title="端到端检查：训练 LinearRegressionScratch"}
[复现从零实现的基准]{.kicker}

在 `LinearRegressionScratch(2, lr=0.03)` 上运行 `Trainer(max_epochs=10)`，复现每轮 $7\times$ 的收敛与 $10^{-3}$ 左右的参数恢复：

::: {.cols .vc}
::: {.col}
@-oo-design-training-linear-regression-again-1

@!oo-design-training-linear-regression-again-2

- **重合的训练与验证曲线：** 只有 $3$ 个参数、$1{,}000$ 个样本，记忆无从谈起，验证损失与训练损失一起降到 $\sigma^2/2 = 5 \times 10^{-5}$。
- **为简洁实现做好准备：** 下一节换入内置层、损失与优化器，不触碰 `SyntheticRegressionData` 或 `Trainer`。
:::

::: {.col .fig}
@!oo-design-training-linear-regression-again-1
:::
:::
:::

::: {.slide title="概念自查：Averager 算术、曲线时序与设计"}
[检验你的理解]{.kicker}

用这三道题检验你对面向对象训练框架的掌握：

1. **按样本数加权的 `Averager` 计算：** $1{,}000$ 个验证样本、小批量为 $32$（$31$ 个满批与 $1$ 个 $8$ 样本批），设 $31$ 个满批的平均损失都是 $0.010$，而末批 $8$ 样本的平均损失为 $0.050`。`Averager` 报告的 epoch 均值是多少？$32$ 个批均值的不加权平均又是多少？
2. **为何训练损失早期高于验证损失：** 第 1 个 epoch 中，即便两个切分来自完全相同的分布，画出的训练损失为何常常*高于*验证损失？
3. **扩展点：** 要 (a) 在损失之外报告分类准确率、(b) 从 SGD 换成 Adam、(c) 在验证损失走平时加入早停，分别应修改哪个类、哪个方法？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. `Averager` 报告 $(992 \times 0.010 + 8 \times 0.050) / 1000 = 0.01032$。不加权的批平均报告 $(31 \times 0.010 + 1 \times 0.050) / 32 = 0.01125$——高估 $9\%$，因为 8 个含噪样本获得了 $4\times$ 于真实的权重。
2. `fit_epoch()` 对整个 epoch 过程中的训练损失取平均（从第 1 步的高初始损失起算，画在 $x = 0.5$），而 `validate()` 在该 epoch 全部 $32$ 次梯度步已把损失降低*之后*才评估模型（画在 $x = 1.0$）。
3. (a) 覆写 `Module.validation_step` 返回 `{'loss': ..., 'acc': ...}`；(b) 改 `Module.configure_optimizers`；(c) 子类化 `Trainer.fit` 一次以检查 `self.history['val_loss']`——模型类与数据集类都不必改动。
:::
:::

::: {.slide title="小结与要点"}
[小结]{.kicker}

| 类 / 工具 | 核心职责 | 防住的陷阱 | 与全书其余部分的契约 |
|---|---|---|---|
| **`@add_to_class` 与 `HyperParameters`** | 增量方法绑定；自动 `self.<arg>` 赋值 | 消除 60 行的巨型单元与构造函数样板 | 每个 `Module`、`DataModule`、`Trainer` 都继承 |
| **`d2l.Module`** | 持有参数、`forward`、`loss`、`training_step`、优化器 | 纯返回值契约（`as_metrics`）使模型与日志解耦 | 书中所有神经网络的基类 |
| **`d2l.DataModule`** | 封装切分并返回可复用的多轮加载器 | 防止生成器在第 1 轮后无声耗尽 | 合成、表格、视觉与序列数据集的基类 |
| **`d2l.Averager`** | 在设备上累加 $\sum_b n_b \bar{L}_b / \sum_b n_b$ | 防止不完整的末批（$n_B < \|\mathcal{B}\|$）扭曲 epoch 均值 | 在所有任务的 `fit_epoch` 与 `validate` 内使用 |
| **`d2l.Trainer`** | 运行 epoch 循环，记录 `history` 与 `ProgressBoard` | 防止记录的指标扣住每批的梯度图 | 经 `trainer.fit(model, data)` 把任意 `Module` 拟合到任意 `DataModule` |
:::
