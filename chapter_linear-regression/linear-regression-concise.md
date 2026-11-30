```{.python .input  n=1}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 线性回归的简洁实现
:label:`sec_linear_concise`

在 :numref:`sec_linear_scratch` 中，我们用原始张量构建了线性回归的每一块拼图：参数分配、仿射前向计算、平方损失、反向模式微分、小批量生成器和 SGD 更新步。在 :numref:`sec_oo-design` 中，我们把这些组件组织成可复用的基类（`d2l.Module`、`d2l.DataModule` 和 `d2l.Trainer`），并验证了经 `trainer.fit(model, data)` 训练的 `LinearRegressionScratch` 复现了我们的基准结果。

对只有 3 个参数的线性模型，手写并测试原始参数张量和更新规则还算直接；但 ResNet-50（:numref:`sec_resnet`）或 GPT（:numref:`sec_gpt`）这样的现代架构要管理数十层中数百万到数十亿的参数，并使用有状态的自适应优化器训练。因此，深度学习框架——PyTorch :cite:`Paszke.Gross.Massa.ea.2019`、JAX :cite:`Frostig.Johnson.Leary.2018`（连同 Flax 与 Optax）、TensorFlow :cite:`Abadi.Barham.Chen.ea.2016` 和 MXNet :cite:`Chen.Li.Li.ea.2015`——都开箱提供了针对硬件调优的层、经过数值检验的损失原语和标准优化器。本节我们将看到：把这些高层构件插进 `d2l.Module` 和 `d2l.Trainer`，线性回归可以表达得多简洁。

```{.python .input #linear-regression-concise-concise-implementation-of-linear-regression}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #linear-regression-concise-concise-implementation-of-linear-regression}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #linear-regression-concise-concise-implementation-of-linear-regression}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #linear-regression-concise-concise-implementation-of-linear-regression}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 全连接层

在简洁实现中，子类 `LinearRegression(d2l.Module)` 包装一个内置的、只有一个输出单元的全连接层，权重从 $\mathcal{N}(0, 0.01^2)$ 初始化、偏置置零。

:begin_tab:`pytorch`
PyTorch 的 `nn.LazyLinear(1)` 构造时只需输出维度，输入特征数 $d$ 在第一次前向计算时自动推断。
:end_tab:

:begin_tab:`mxnet`
Gluon 的 `nn.Dense(1)` 同样在第一批数据通过时才惰性推断输入维度。
:end_tab:

:begin_tab:`tensorflow`
Keras 的 `layers.Dense(1)` 也在第一次调用时才惰性推断输入宽度。
:end_tab:

:begin_tab:`jax`
Flax NNX 层在构造时就急切地分配参数，因此 `nnx.Linear` 同时需要输入维度（`num_inputs`，我们设为 `2`）和输出维度（`1`）。
:end_tab:

```{.python .input #linear-regression-concise-defining-the-model-1}
%%tab pytorch
class LinearRegression(d2l.Module):  #@save
    """Linear regression built from framework components."""
    def __init__(self, lr):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.LazyLinear(1)

    def weight_init(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=0.01)
            nn.init.zeros_(module.bias)
```

```{.python .input #linear-regression-concise-defining-the-model-1}
%%tab mxnet
class LinearRegression(d2l.Module):  #@save
    """Linear regression built from framework components."""
    def __init__(self, lr):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.Dense(1)
        self.net.initialize(init.Normal(sigma=0.01))
```

```{.python .input #linear-regression-concise-defining-the-model-1}
%%tab tensorflow
class LinearRegression(d2l.Module):  #@save
    """Linear regression built from framework components."""
    def __init__(self, lr):
        super().__init__()
        self.save_hyperparameters()
        init = tf.initializers.RandomNormal(stddev=0.01)
        self.net = tf.keras.layers.Dense(1, kernel_initializer=init)
```

```{.python .input #linear-regression-concise-defining-the-model-1}
%%tab jax
class LinearRegression(d2l.Module):  #@save
    """Linear regression built from framework components."""
    def __init__(self, num_inputs, lr, rngs=None):
        super().__init__()
        self.save_hyperparameters(ignore=['rngs'])
        rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
        self.net = nnx.Linear(
            num_inputs, 1, kernel_init=nnx.initializers.normal(0.01),
            rngs=rngs)
```

注意，`LinearRegression` 甚至不需要定义 `forward`：它从 :numref:`sec_oo-design` 继承 `Module.forward`，后者直接委托给 `self.net(X)`。

## 损失函数

我们不手写 $(\hat{y} - y)^2 / 2$，而是把 `loss` 委托给框架内置的均方误差原语。标准均方误差省去了从零实现损失中的 $\frac{1}{2}$ 因子，所以它是从零实现的两倍，走平时停在 $\sigma^2 = 10^{-4}$ 而非 $\sigma^2 / 2$。

:begin_tab:`mxnet`
MXNet 的 `gluon.loss.L2Loss` 已包含 $\frac{1}{2}$ 因子，因此我们把它乘以 $2$，以对齐标准均方误差。
:end_tab:

```{.python .input #linear-regression-concise-defining-the-loss-function}
%%tab pytorch
@d2l.add_to_class(LinearRegression)  #@save
def loss(self, y_hat, y):
    fn = nn.MSELoss()
    return fn(y_hat, y)
```

```{.python .input #linear-regression-concise-defining-the-loss-function}
%%tab mxnet
@d2l.add_to_class(LinearRegression)  #@save
def loss(self, y_hat, y):
    fn = gluon.loss.L2Loss()
    return 2 * fn(y_hat, y).mean()  # L2Loss includes the 1/2
```

```{.python .input #linear-regression-concise-defining-the-loss-function}
%%tab tensorflow
@d2l.add_to_class(LinearRegression)  #@save
def loss(self, y_hat, y):
    fn = tf.keras.losses.MeanSquaredError()
    return fn(y, y_hat)
```

```{.python .input #linear-regression-concise-defining-the-loss-function}
%%tab jax
@d2l.add_to_class(LinearRegression)  #@save
def loss(self, y_hat, y):
    return optax.squared_error(y_hat, y).mean()
```

## 优化器

同样，`configure_optimizers` 返回框架内置的小批量 SGD 优化器，接到模块注册的参数和学习率 `self.lr` 上：

```{.python .input #linear-regression-concise-defining-the-optimization-algorithm}
%%tab pytorch
@d2l.add_to_class(LinearRegression)  #@save
def configure_optimizers(self):
    return torch.optim.SGD(self.parameters(), self.lr)
```

```{.python .input #linear-regression-concise-defining-the-optimization-algorithm}
%%tab tensorflow
@d2l.add_to_class(LinearRegression)  #@save
def configure_optimizers(self):
    return tf.keras.optimizers.SGD(self.lr)
```

```{.python .input #linear-regression-concise-defining-the-optimization-algorithm}
%%tab jax
@d2l.add_to_class(LinearRegression)  #@save
def configure_optimizers(self):
    return optax.sgd(self.lr)
```

```{.python .input #linear-regression-concise-defining-the-optimization-algorithm}
%%tab mxnet
@d2l.add_to_class(LinearRegression)  #@save
def configure_optimizers(self):
    return gluon.Trainer(self.collect_params(),
                         'sgd', {'learning_rate': self.lr})
```

## 用框架组件训练

`LinearRegression` 定义好后，训练就只剩下实例化数据模块、模型（学习率 $\eta = 0.015$，是从零实现 $\eta = 0.03$ 的一半，以补偿 MSE 翻倍的梯度）和 `d2l.Trainer(max_epochs=10)`，然后调用 `trainer.fit(model, data)`：

```{.python .input #linear-regression-concise-training-1}
%%tab pytorch
data = d2l.SyntheticRegressionData(w=d2l.tensor([2, -3.4]), b=4.2)
model = LinearRegression(lr=0.015)
model(data.X[:1])  # Creates the parameters of the lazy layer
model.net.apply(model.weight_init)
trainer = d2l.Trainer(max_epochs=10)
trainer.board.yscale = 'log'
trainer.fit(model, data)
```

```{.python .input #linear-regression-concise-training-1}
%%tab mxnet, tensorflow
data = d2l.SyntheticRegressionData(w=d2l.tensor([2, -3.4]), b=4.2)
model = LinearRegression(lr=0.015)
trainer = d2l.Trainer(max_epochs=10)
trainer.board.yscale = 'log'
trainer.fit(model, data)
```

```{.python .input #linear-regression-concise-training-1}
%%tab jax
data = d2l.SyntheticRegressionData(w=d2l.tensor([2, -3.4]), b=4.2)
model = LinearRegression(2, lr=0.015)
trainer = d2l.Trainer(max_epochs=10)
trainer.board.yscale = 'log'
trainer.fit(model, data)
```

```{.python .input #linear-regression-concise-training-4}
print(f"validation loss: {trainer.history['val_loss'][-1]:.2e}")
```

最终验证损失落在理论噪声底 $\sigma^2 = 10^{-4}$ 的约 $3\%$ 之内，与从零实现如出一辙。我们添加一个小的辅助方法 `get_w_b`，从框架层中取出学到的权重张量与偏置，并与 $(\mathbf{w}^*, b^*)$ 对比：

```{.python .input #linear-regression-concise-training-2}
%%tab pytorch
@d2l.add_to_class(LinearRegression)  #@save
def get_w_b(self):
    return self.net.weight.detach(), self.net.bias.detach()
```

```{.python .input #linear-regression-concise-training-2}
%%tab mxnet
@d2l.add_to_class(LinearRegression)  #@save
def get_w_b(self):
    return self.net.weight.data(), self.net.bias.data()
```

```{.python .input #linear-regression-concise-training-2}
%%tab tensorflow
@d2l.add_to_class(LinearRegression)  #@save
def get_w_b(self):
    return self.net.kernel, self.net.bias
```

```{.python .input #linear-regression-concise-training-2}
%%tab jax
@d2l.add_to_class(LinearRegression)  #@save
def get_w_b(self):
    return self.net.kernel[...], self.net.bias[...]
```

```{.python .input #linear-regression-concise-training-3}
w, b = model.get_w_b()
w_error = d2l.numpy(d2l.reshape(w, data.w.shape) - data.w)
b_error = d2l.numpy(b - data.b)
print('error in w:', ', '.join(f'{e:.1e}' for e in w_error))
print('error in b:', ', '.join(f'{e:.1e}' for e in b_error))
```

再一次，$\hat{\mathbf{w}}$ 和 $\hat{b}$ 的误差都保持在千分之一以内，与从零实现的结果一致——因为占主导的误差来源（$1{,}000$ 个样本上的标签噪声，以及 $10$ 个 epoch 后剩余的距离）与是谁写的层毫无关系。

过去三节里我们检查的一切，都仰仗于知道真值参数——这是真实数据集上永远没有的奢侈。在 :numref:`sec_generalization_basics` 中，我们来解决如何仅凭留出数据评判模型。

## 小结

借助高层框架 API，线性回归化简为 `d2l.Module` 子类里的单个稠密层：`loss` 委托给内置均方误差，`configure_optimizers` 委托给内置 SGD。由于标准均方误差省去了从零实现目标中的 $\frac{1}{2}$ 因子，损失（走平于 $\sigma^2 = 10^{-4}$）与梯度都翻倍，因此把学习率减半为 $\eta = 0.015$ 即可复现从零实现的参数更新。`LinearRegression` 满足 `d2l.Module` 的契约，`d2l.Trainer` 便无需改动一行数据流水线或训练循环就能拟合它。

## 练习

1. [code] **没有偏置的层。** 构建一个不带偏置的层的 `LinearRegression`（每个框架的稠密层都有关闭偏置的参数），并像本节那样训练它。
    1. 训练前，预测验证损失走平的位置：使用 :numref:`sec_linear_scratch` 的期望平方误差公式（计入均方误差多出的因子 $2$）。然后核验预测。
    1. 预测权重会收敛到哪里、离 $\mathbf{w}^*$ 多远。由于特征均值为零，缺失的偏置对权重的作用如同标准差 $b^* = 4.2$ 的标签噪声；它同时进入 :numref:`subsec_synthetic-regression-data-recovery` 的估计误差和小批量 SGD 的噪声球（:numref:`sec_linear_regression`）。把预测与训练后权重的误差比较。
   :exlabel:`ex_linear-regression-concise-no-bias`

1. [code] **多个输出。** 把 `LinearRegression` 中层的输出宽度从 1 改为 2。构造 `data` 后，向 `data.y` 追加第二个标签列 $y_2 = \mathbf{x}^\top \mathbf{w}_2^* + b_2^* + \epsilon_2$：由 `data.X` 计算，生成参数自选、噪声取相同大小。
    1. 证明对两个输出求和的平方损失会分解为两个相互独立的线性回归（每个输出一个）。由此得出：为一个输出学到的参数不依赖另一个输出的标签。
    1. 框架损失对一个小批量 $\mathcal{B}$ 的 $|\mathcal{B}| \times 2$ 误差矩阵的**每个元素**取平均，而不只是对样本。说明每个输出参数的梯度相对单输出模型缩小了多少倍，以及哪个学习率能复现单输出的训练运行。用相同初始参数、相同小批量训练两个模型来确认。

1. [code] **特征尺度与步长。** 构造 `data` 后，把 `data.X` 的第一列乘以 100（`data.y` 不变），使该特征的生成权重变为 $0.02$。回忆练习 :exref:`ex_linear-regression-scratch-stability`：一旦 $\eta$ 超过 $2/\mu_{\max}$（$\mu_{\max}$ 为损失 Hessian $\mathbf{H}$ 的最大特征值），梯度下降就会发散。
    1. 对 `LinearRegression.loss` 计算 $\mathbf{H}$，估计缩放前后的特征值。
    1. 预测缩放前后训练不发散的最大学习率，并在其附近的学习率上训练，核验两个预测。
    1. 在略低于新极限的学习率下，预测第二个权重把误差缩小 100 倍需要多少次更新，并把预测与实测比较。然后按 :numref:`sec_pandas` 对重缩放的特征做标准化，证明 `lr=0.015` 又能正常工作。

1. [code] **优化误差与估计误差。** ● 在 `SyntheticRegressionData` 上以 `lr=0.015`、`max_epochs=10` 训练 `LinearRegression`，`num_train` 依次取 $5, 50, 500, 5{,}000$，`batch_size=min(32, num_train)`。对每次运行，把训练权重与生成权重 `data.w` 的距离 $\|\hat{\mathbf{w}} - \mathbf{w}^*\|_2$，与同一训练数据上最小二乘解的同款距离比较（计算方式同恢复小节，:numref:`subsec_synthetic-regression-data-recovery`）。
    1. 数出每次运行的参数更新次数，并解释每个 `num_train` 下两个误差之比。
    1. 找出 `num_train=5` 的运行在第几个 epoch 后误差进入其最小二乘误差的两倍以内。

:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/44)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/45)
:end_tab:

:begin_tab:`tensorflow`
[Discussions](https://d2l.discourse.group/t/204)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/17977)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §2.5]{.kicker}

线性回归的简洁实现<br>
**框架层 · 惰性形状推断 · MSE 损失缩放 · 内置优化器 · Trainer 复用**
:::
:::

::: {.slide title="为什么从从零代码转向简洁的框架 API？"}
[向深度网络扩展]{.kicker}

::: {.cols .vc}
::: {.col}
- **硬件调优的层：** 用框架的单个稠密层取代手动的 `w, b` 分配与 `matmul(X, w) + b`。
- **经过测试的损失与优化器：** 用框架内置的 MSE 与 `SGD` 取代手写的 `squared_loss` 和参数循环。
- **Trainer 零改动：** 原样复用面向对象设计一节中的 `SyntheticRegressionData` 与 `d2l.Trainer`。
:::

::: {.col .fig .big}
@fig:ch02-lr-scratch-to-concise
:::
:::
:::

::: {.slide title="简洁模型：单个全连接层" except="jax"}
[框架层 API]{.kicker}

::: {.cols .vc}
::: {.col}
@linear-regression-concise-defining-the-model-1

- **继承的 `forward` 与惰性形状推断：** `d2l.Module.forward(X)` 直接委托给 `self.net(X)`；框架的稠密层在第一个小批量上自动推断输入维度 $d = 2$。
:::

::: {.col .fig}
@fig:ch02-lr-lazy-linear
:::
:::
:::

::: {.slide title="简洁模型：单个全连接层" only="jax"}
[框架层 API]{.kicker}

@linear-regression-concise-defining-the-model-1

- **继承的 `forward` 与急切形状：** `d2l.Module.forward(X)` 直接委托给 `self.net(X)`；`nnx.Linear` 在构造时分配参数，因此我们显式传入输入维度 $d = 2$。
:::

::: {.slide title="参数初始化：小高斯权重、零偏置" only="pytorch"}
[权重与偏置初始化]{.kicker}

::: {.cols .vc}
::: {.col}
- **惰性层（`LazyLinear`）：** 用一次哑调用 `model(data.X[:1])` 具现形状，再对权重施加 `normal_(0, 0.01)`、对偏置施加 `zeros_`。

@-linear-regression-concise-training-1
:::

::: {.col .fig .big}
@fig:ch02-lr-lazy-vs-eager@pytorch
:::
:::
:::

::: {.slide title="参数初始化：小高斯权重、零偏置" only="tensorflow"}
[权重与偏置初始化]{.kicker}

::: {.cols .vc}
::: {.col}
- **延迟初始化器（`Dense`）：** 构造时挂上 `RandomNormal(stddev=0.01)`；权重在第一个小批量上具现，偏置从零开始。
:::

::: {.col .fig .big}
@fig:ch02-lr-lazy-vs-eager@tensorflow
:::
:::
:::

::: {.slide title="参数初始化：小高斯权重、零偏置" only="mxnet"}
[权重与偏置初始化]{.kicker}

::: {.cols .vc}
::: {.col}
- **延迟初始化器（`Dense`）：** 构造时挂上 `init.Normal(0.01)`；权重在第一个小批量上具现，偏置从零开始。
:::

::: {.col .fig .big}
@fig:ch02-lr-lazy-vs-eager@mxnet
:::
:::
:::

::: {.slide title="参数初始化：小高斯权重、零偏置" only="jax"}
[权重与偏置初始化]{.kicker}

::: {.cols .vc}
::: {.col}
- **急切层（`nnx.Linear`）：** 构造时用 `num_inputs=2`、`kernel_init=normal(0.01)` 与 `rngs` 分配数组；偏置从零开始。
:::

::: {.col .fig .big}
@fig:ch02-lr-lazy-vs-eager@jax
:::
:::
:::

::: {.slide title="框架 MSE 损失与学习率减半"}
[损失缩放与超参数耦合]{.kicker}

::: {.cols .vc}
::: {.col}
@linear-regression-concise-defining-the-loss-function

- **为何把 $\eta$ 从 $0.03$ 减半为 $0.015$：** 标准框架 MSE 省去了我们的 $\frac{1}{2}$ 因子，使损失值（底线 $\sigma^2 = 10^{-4}$）与其梯度（$2\mathbf{g}$）都翻倍；取 $\eta = 0.015$ 使 $-\eta(2\mathbf{g}) = -0.03\mathbf{g}$ 与从零实现的步子完全一致。
:::

::: {.col .fig}
@fig:ch02-lr-mse-halving
:::
:::
:::

::: {.slide title="配置内置的框架优化器"}
[优化器抽象]{.kicker}

::: {.cols .vc}
::: {.col}
@linear-regression-concise-defining-the-optimization-algorithm

- **自动发现参数：** 框架遍历模块树收集所有已注册的参数，优化器无需手工列张量清单。
:::

::: {.col .fig}
@fig:ch02-lr-param-discovery
:::
:::
:::

::: {.slide title="用框架组件训练与恢复参数"}
[端到端的简洁执行]{.kicker}

用 `d2l.Trainer(max_epochs=10)` 拟合 `LinearRegression(lr=0.015)`，精确复现每轮 $7\times$ 的收敛，参数恢复到 $10^{-3}$ 左右：

::: {.cols .vc}
::: {.col}
@-linear-regression-concise-training-1

@!linear-regression-concise-training-4

- **底线在 $\sigma^2 = 10^{-4}$：** 框架 MSE 省去 $\frac{1}{2}$ 因子，损失止步于 $\sigma^2 = 10^{-4}$（其平方根 $\sqrt{10^{-4}} = 0.01 = \sigma$ 即以标签为单位的均方根预测误差）。
:::

::: {.col .fig}
@!linear-regression-concise-training-1
:::
:::
:::

::: {.slide title="提取并验证学到的层参数"}
[检视框架层权重]{.kicker}

::: {.cols .vc}
::: {.col}
@linear-regression-concise-training-2

@!linear-regression-concise-training-3

- **吻合真值：** 权重与偏置都在几个 $\sigma / \sqrt{n} \approx 3 \times 10^{-4}$ 内吻合 $(\mathbf{w}^*, b^*)$。
:::

::: {.col .fig}
@fig:ch02-lr-get-wb
:::
:::
:::

::: {.slide title="三个抽象层级：从零 → OO 从零 → 简洁"}
[本章的教学递进]{.kicker}

::: {.cols .vc}
::: {.col}
- **裸函数：** 原始张量 `w, b`、手写 `linreg` 与 `squared_loss`、手写反向传播、一次性的 `minibatches` 生成器。
- **OO 从零（`LinearRegressionScratch`）：** 把原始张量与自定义 `SGD(lr=0.03)` 包装进 `d2l.Module`，经 `SyntheticRegressionData` 与 `d2l.Trainer` 训练。
- **简洁（`LinearRegression`）：** 换入框架稠密层、内置 MSE 与内置 `SGD(lr=0.015)`，`DataModule` 与 `Trainer` 原样复用。
:::

::: {.col .fig .big}
@fig:ch02-lr-three-tiers
:::
:::
:::

::: {.slide title="概念自查：损失缩放、缺失偏置与多输出"}
[检验你的理解]{.kicker}

用这三道题检验你对框架层与损失约定的理解：

1. **简洁损失为何走平在两倍高处：** 在完全相同的合成生成器上，为什么简洁实现走平在 $10^{-4}$ 附近，而从零实现走平在 $5 \times 10^{-5}$ 附近？
2. **省略偏置（`bias=False`）：** 若在我们的数据集上（$b^* = 4.2$，零均值特征 $\mathbf{x} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_2)$）禁用 `LinearRegression` 的偏置，验证 MSE 会走平在什么值？
3. **双输出的 MSE 缩放：** 若 `LinearRegression` 预测 $2$ 个输出而非 $1$ 个，框架 MSE 会对残差矩阵的全部 $2|\mathcal{B}|$ 个元素取平均。这对每个输出的梯度与等效学习率有何影响？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 框架 MSE 计算 $\frac{1}{|\mathcal{B}|}\|\hat{\mathbf{y}} - \mathbf{y}\|_2^2$，没有我们的 $\frac{1}{2}$ 因子，故在真值参数处其期望为 $\mathbb{E}[\epsilon^2] = \sigma^2 = (0.01)^2 = 10^{-4}$ 而非 $\frac{1}{2}\sigma^2 = 5 \times 10^{-5}$。
2. 因为 $\mathbb{E}[\mathbf{x}] = \mathbf{0}$，权重仍收敛到 $\mathbf{w}^* = (2, -3.4)^\top$ 附近，而未被建模的截距 $b^* = 4.2$ 留在每一个残差中，把 MSE 底线抬高到 $(b^*)^2 + \sigma^2 = 4.2^2 + 10^{-4} \approx 17.64$。
3. 除以 $2|\mathcal{B}|$ 而非 $|\mathcal{B}|$ 使每个输出参数的梯度减半，因此把学习率加倍到 $\eta = 0.03$ 即恢复单输出的步长。
:::
:::

::: {.slide title="小结与要点"}
[小结]{.kicker}

| 组件 | 从零实现 | 简洁框架 | 关键不变量 / 要点 |
|---|---|---|---|
| **模型与参数** | `LinearRegressionScratch`（`self.w`、`self.b`） | `LinearRegression`（框架的稠密层） | 继承 `Module.forward(X) -> self.net(X)` |
| **损失函数** | $\frac{1}{2|\mathcal{B}|}\|\hat{\mathbf{y}} - \mathbf{y}\|_2^2$ | 内置 MSE | 省去 $1/2$ ⟹ 损失与梯度都大 $2\times$ |
| **优化器与步长** | 自定义 `SGD`，$\eta = 0.03$ | 内置 `SGD`，$\eta = 0.015$ | $\eta$ 减半保住精确的参数更新 $-\eta\nabla L$ |
| **噪声底与恢复** | 底线 $\sigma^2/2 = 5 \times 10^{-5}$ | 底线 $\sigma^2 = 10^{-4}$（$\sqrt{\text{MSE}} = \sigma = 0.01$） | 两者都在 $\sim 3\sigma/\sqrt{n} \approx 10^{-3}$ 内恢复 $(\mathbf{w}^*, b^*)$ |
:::
