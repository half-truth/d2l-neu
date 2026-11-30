```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 丢弃法
:label:`sec_dropout`

当过参数化的网络在稀缺或带噪的数据上训练很多轮之后，它终会记住训练中的怪癖与被污染的标签（:numref:`sec_generalization_deep`）。权重衰减（:numref:`sec_weight_decay`）惩罚大权重，早停（:numref:`subsec_early_stopping`）在晚期记忆开始前中止训练，而*丢弃法*（dropout）:cite:`Hinton.Srivastava.Krizhevsky.ea.2012,Srivastava.Hinton.Krizhevsky.ea.2014`则在训练期间把乘性噪声直接注入隐藏层来正则化网络：每次前向传播，每个隐藏单元都以概率 $p$ 独立地被清零，迫使每个单元学到不依赖特定伙伴单元也能可靠工作的特征（*共同适应*（co-adaptation））。测试时丢弃法被禁用，整个网络确定性运行。

本节中，我们给出反转丢弃法（inverted dropout）的掩码与重缩放公式，在 Fashion-MNIST 的双隐藏层 MLP 上从零实现与简洁实现，并在一个重度污染的标签噪声实验中展示丢弃法如何放缓记忆、能挽回多少验证准确率。

```{.python .input #dropout}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #dropout}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #dropout}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #dropout}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```


## 隐藏层中的噪声

### 掩码与重缩放（反转丢弃法）

训练时向输入注入随机噪声鼓励光滑、抗扰动的函数 :cite:`Bishop.1995`；事实上，对平方误差下的线性模型 $\mathbf{w}^\top\mathbf{x} + b$，给输入加上均值为零、方差 $s^2$ 的独立噪声，会把期望损失抬高 $s^2\|\mathbf{w}\|_2^2$——这正是 $\ell_2$ 权重衰减。丢弃法经由随机二值掩码把噪声注入扩展到隐藏层。

对隐藏激活 $h_j$ 与*丢弃概率*（dropout probability）$p \in [0, 1)$，每个训练步抽取独立的 Bernoulli 掩码 $\xi_j \in \{0, 1\}$，其中 $P(\xi_j = 0) = p$、$P(\xi_j = 1) = 1 - p$，并把 $h_j$ 替换为

$$
h_j' = \frac{\xi_j h_j}{1 - p} =
\begin{cases}
0 & \textrm{with probability } p,\\
\dfrac{h_j}{1 - p} & \textrm{with probability } 1 - p.
\end{cases}
$$
:eqlabel:`eq_dropout`

训练时把存活的激活除以 $1 - p$（*反转丢弃法*）保持期望无偏：

$$\mathbb{E}[h_j'] = p \cdot 0 + (1 - p)\,\frac{h_j}{1 - p} = h_j, \qquad \mathrm{Var}[h_j'] = \frac{p}{1 - p}\,h_j^2.$$

因为训练期间保持了 $\mathbb{E}[h_j'] = h_j$，**推理时我们直接关掉丢弃法（$h_j' = h_j$），无需任何权重重缩放**。（注意对输入丢弃的线性回归模型，方差公式 $\mathrm{Var}[x_j'] = \frac{p}{1-p}x_j^2$ 相当于在平方损失上添加自适应的岭惩罚 $\mathbb{E}[(\mathbf{w}^\top\mathbf{x}' + b - y)^2] = (\mathbf{w}^\top\mathbf{x} + b - y)^2 + \frac{p}{1-p}\sum_j x_j^2 w_j^2$；在深度非线性网络中，由于 $\mathbb{E}[\mathrm{ReLU}(z)] \neq \mathrm{ReLU}(\mathbb{E}[z])$，确定性的测试时网络是 $2^h$ 个稀疏化子网络集成的有效近似——见练习 :exref:`ex_dropout-monte-carlo-dropout` 与 :exref:`ex_dropout-geometric-mean`。）

## 实现

### 丢弃层

我们从零实现的 `dropout_layer(X, dropout)` 抽取 $[0, 1)$ 上的均匀张量，保留 $\geq$ `dropout` 的条目并除以 `1.0 - dropout`（`dropout == 1` 时返回零）：

```{.python .input #dropout-implementation-from-scratch-1}
%%tab mxnet
def dropout_layer(X, dropout):
    assert 0 <= dropout <= 1
    if dropout == 1: return mnp.zeros_like(X)
    mask = mnp.random.uniform(0, 1, X.shape, device=X.device) >= dropout
    return mask.astype(X.dtype) * X / (1.0 - dropout)
```

```{.python .input #dropout-implementation-from-scratch-1}
%%tab pytorch
def dropout_layer(X, dropout):
    assert 0 <= dropout <= 1
    if dropout == 1: return torch.zeros_like(X)
    mask = torch.rand_like(X) >= dropout
    return mask.to(X.dtype) * X / (1.0 - dropout)
```

```{.python .input #dropout-implementation-from-scratch-1}
%%tab tensorflow
def dropout_layer(X, dropout):
    assert 0 <= dropout <= 1
    if dropout == 1: return tf.zeros_like(X)
    mask = tf.random.uniform(tf.shape(X)) >= dropout
    return tf.cast(mask, X.dtype) * X / (1.0 - dropout)
```

```{.python .input #dropout-implementation-from-scratch-1}
%%tab jax
def dropout_layer(X, dropout, key):
    assert 0 <= dropout <= 1
    if dropout == 1: return jnp.zeros_like(X)
    mask = jax.random.uniform(key, X.shape) >= dropout
    return mask.astype(X.dtype) * X / (1.0 - dropout)
```

在 $2 \times 8$ 的张量上用丢弃概率 $0$、$0.5$、$1$ 测试 `dropout_layer`。再把 $p = 0.2$ 施加到一百万个 1 组成的向量上，验证其经验均值与方差匹配理论值 $1$ 与 $p/(1 - p) = 0.25$。

```{.python .input #dropout-implementation-from-scratch-2}
%%tab pytorch, tensorflow, mxnet
X = d2l.reshape(d2l.arange(16, dtype=d2l.float32), (2, 8))
for p in (0, 0.5, 1):
    print(f'p = {p}:', dropout_layer(X, p))
Y = dropout_layer(d2l.ones(10**6), 0.2)
print(f'mean {float(d2l.reduce_mean(Y)):.3f}, '
      f'variance {float(d2l.reduce_mean((Y - 1) ** 2)):.3f}')
```

```{.python .input #dropout-implementation-from-scratch-2}
%%tab jax
X = jnp.arange(16, dtype=jnp.float32).reshape(2, 8)
for p in (0, 0.5, 1):
    print(f'p = {p}:', dropout_layer(X, p, d2l.get_key()))
Y = dropout_layer(jnp.ones(10**6), 0.2, d2l.get_key())
print(f'mean {float(Y.mean()):.3f}, '
      f'variance {float(((Y - 1) ** 2).mean()):.3f}')
```


### 从零定义并训练模型

我们在每个隐藏层的 ReLU 激活之后、*只在训练期间*对其输出施加丢弃（:numref:`fig_dropout2`）。下面定义带 He 初始化的双隐藏层分类器 `DropoutMLPScratch`（$784 \to 256 \to 256 \to 10$），两个隐藏层分别有独立的丢弃概率 `dropout_1` 与 `dropout_2`：

![丢弃法在每个训练步使随机的一部分隐藏单元（图中为 $h_2$ 与 $h_5$）及其相连的边沉默。](../img/dropout2.svg)
:label:`fig_dropout2`

:begin_tab:`mxnet`
这些层检查 `autograd.is_training()`，它只在 `autograd.record()` 内为真。
:end_tab:

:begin_tab:`pytorch`
这些层检查 `self.training`，训练器的 `model.eval()` 会把它设为 `False`。
:end_tab:

:begin_tab:`tensorflow`
这些层检查 `self.training`，我们的 `Module.call` 从 Keras 传入的 `training` 参数设置它。
:end_tab:

:begin_tab:`jax`
这些层检查 `self.deterministic`，训练器的评估视图会把它设为 `True`。
:end_tab:

```{.python .input #dropout-defining-the-model}
%%tab mxnet
class DropoutMLPScratch(d2l.Classifier):
    def __init__(self, num_outputs, num_hiddens_1, num_hiddens_2,
                 dropout_1, dropout_2, lr, num_inputs=784):
        super().__init__()
        self.save_hyperparameters()
        he = lambda name, n_in, n_out: gluon.Parameter(  # Variance 2 / n_in
            name, shape=(n_in, n_out), init=init.Normal((2 / n_in) ** 0.5))
        zero = lambda name, n: gluon.Parameter(name, shape=(n,),
                                               init=init.Zero())
        self.W1 = he('W1', num_inputs, num_hiddens_1)
        self.W2 = he('W2', num_hiddens_1, num_hiddens_2)
        self.W3 = he('W3', num_hiddens_2, num_outputs)
        self.b1 = zero('b1', num_hiddens_1)
        self.b2 = zero('b2', num_hiddens_2)
        self.b3 = zero('b3', num_outputs)
        self.initialize()

    def forward(self, X):
        X = X.reshape(-1, self.num_inputs)
        H1 = npx.relu(mnp.dot(X, self.W1.data()) + self.b1.data())
        if autograd.is_training():
            H1 = dropout_layer(H1, self.dropout_1)
        H2 = npx.relu(mnp.dot(H1, self.W2.data()) + self.b2.data())
        if autograd.is_training():
            H2 = dropout_layer(H2, self.dropout_2)
        return mnp.dot(H2, self.W3.data()) + self.b3.data()
```

```{.python .input #dropout-defining-the-model}
%%tab pytorch
class DropoutMLPScratch(d2l.Classifier):
    def __init__(self, num_outputs, num_hiddens_1, num_hiddens_2,
                 dropout_1, dropout_2, lr, num_inputs=784):
        super().__init__()
        self.save_hyperparameters()
        he = lambda n_in, n_out: nn.Parameter(  # Variance 2 / n_in
            d2l.normal(0, (2 / n_in) ** 0.5, (n_in, n_out)))
        self.W1 = he(num_inputs, num_hiddens_1)
        self.W2 = he(num_hiddens_1, num_hiddens_2)
        self.W3 = he(num_hiddens_2, num_outputs)
        self.b1 = nn.Parameter(d2l.zeros(num_hiddens_1))
        self.b2 = nn.Parameter(d2l.zeros(num_hiddens_2))
        self.b3 = nn.Parameter(d2l.zeros(num_outputs))

    def forward(self, X):
        X = X.reshape(-1, self.num_inputs)
        H1 = torch.relu(X @ self.W1 + self.b1)
        if self.training:
            H1 = dropout_layer(H1, self.dropout_1)
        H2 = torch.relu(H1 @ self.W2 + self.b2)
        if self.training:
            H2 = dropout_layer(H2, self.dropout_2)
        return H2 @ self.W3 + self.b3
```

```{.python .input #dropout-defining-the-model}
%%tab tensorflow
class DropoutMLPScratch(d2l.Classifier):
    def __init__(self, num_outputs, num_hiddens_1, num_hiddens_2,
                 dropout_1, dropout_2, lr, num_inputs=784):
        super().__init__()
        self.save_hyperparameters()
        def he(name, n_in, n_out):  # Normal weights with variance 2 / n_in
            normal = tf.random_normal_initializer(stddev=(2 / n_in) ** 0.5)
            return self.add_weight(name=name, shape=(n_in, n_out),
                                   initializer=normal)
        zero = lambda name, n: self.add_weight(name=name, shape=(n,),
                                               initializer='zeros')
        self.W1 = he('W1', num_inputs, num_hiddens_1)
        self.W2 = he('W2', num_hiddens_1, num_hiddens_2)
        self.W3 = he('W3', num_hiddens_2, num_outputs)
        self.b1 = zero('b1', num_hiddens_1)
        self.b2 = zero('b2', num_hiddens_2)
        self.b3 = zero('b3', num_outputs)

    def forward(self, X):
        X = tf.reshape(X, (-1, self.num_inputs))
        H1 = tf.nn.relu(X @ self.W1 + self.b1)
        if self.training:
            H1 = dropout_layer(H1, self.dropout_1)
        H2 = tf.nn.relu(H1 @ self.W2 + self.b2)
        if self.training:
            H2 = dropout_layer(H2, self.dropout_2)
        return H2 @ self.W3 + self.b3
```

```{.python .input #dropout-defining-the-model}
%%tab jax
class DropoutMLPScratch(d2l.Classifier):
    def __init__(self, num_outputs, num_hiddens_1, num_hiddens_2,
                 dropout_1, dropout_2, lr, num_inputs=784, rngs=None):
        super().__init__()
        self.save_hyperparameters(ignore=['rngs'])
        self.rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
        he = lambda n_in, n_out: nnx.Param(  # Variance 2 / n_in
            self.rngs.params.normal((n_in, n_out)) * (2 / n_in) ** 0.5)
        self.W1 = he(num_inputs, num_hiddens_1)
        self.W2 = he(num_hiddens_1, num_hiddens_2)
        self.W3 = he(num_hiddens_2, num_outputs)
        self.b1 = nnx.Param(jnp.zeros(num_hiddens_1))
        self.b2 = nnx.Param(jnp.zeros(num_hiddens_2))
        self.b3 = nnx.Param(jnp.zeros(num_outputs))
        self.deterministic = False

    def set_view(self, *, deterministic):
        self.deterministic = deterministic

    def forward(self, X):
        X = X.reshape(-1, self.num_inputs)
        H1 = nnx.relu(X @ self.W1 + self.b1)
        if not self.deterministic:
            H1 = dropout_layer(H1, self.dropout_1, self.rngs.dropout())
        H2 = nnx.relu(H1 @ self.W2 + self.b2)
        if not self.deterministic:
            H2 = dropout_layer(H2, self.dropout_2, self.rngs.dropout())
        return H2 @ self.W3 + self.b3
```

现在实例化 `DropoutMLPScratch`：第一个隐藏层后 `dropout_1 = 0.2`，第二个隐藏层后 `dropout_2 = 0.5`，学习率 `lr = 0.1`（把超参数打包进 `hparams` 以便下文复用），并在 Fashion-MNIST 上训练 $20$ 个 epoch：

```{.python .input #dropout-training}
hparams = {'num_outputs': 10, 'num_hiddens_1': 256, 'num_hiddens_2': 256,
           'dropout_1': 0.2, 'dropout_2': 0.5, 'lr': 0.1}
model = DropoutMLPScratch(**hparams)
data = d2l.FashionMNIST(batch_size=256)
trainer = d2l.Trainer(max_epochs=20, num_gpus=1)
trainer.fit(model, data)
```


注意在开头的几个 epoch 里，训练损失*高于*验证损失：因为训练损失是在噪声丢弃掩码开启时评估的，而验证损失跑的是完整的确定性网络。

### 简洁实现

用框架的 `Dropout` 层放进 `Sequential`，几行代码即可表达完全相同的双隐藏层架构：

```{.python .input #dropout-concise-implementation-1}
%%tab mxnet
class DropoutMLP(d2l.Classifier):
    def __init__(self, num_outputs, num_hiddens_1, num_hiddens_2,
                 dropout_1, dropout_2, lr):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.Sequential()
        self.net.add(nn.Dense(num_hiddens_1, activation='relu'),
                     nn.Dropout(dropout_1),
                     nn.Dense(num_hiddens_2, activation='relu'),
                     nn.Dropout(dropout_2),
                     nn.Dense(num_outputs))
        self.net.initialize(init.Xavier(rnd_type='gaussian', factor_type='in',
                                        magnitude=2))
```

```{.python .input #dropout-concise-implementation-1}
%%tab pytorch
class DropoutMLP(d2l.Classifier):
    def __init__(self, num_outputs, num_hiddens_1, num_hiddens_2,
                 dropout_1, dropout_2, lr):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.Sequential(
            nn.Flatten(), nn.LazyLinear(num_hiddens_1), nn.ReLU(),
            nn.Dropout(dropout_1), nn.LazyLinear(num_hiddens_2), nn.ReLU(),
            nn.Dropout(dropout_2), nn.LazyLinear(num_outputs))

    def weight_init(self, module):
        if isinstance(module, nn.Linear):
            nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
            nn.init.zeros_(module.bias)
```

```{.python .input #dropout-concise-implementation-1}
%%tab tensorflow
class DropoutMLP(d2l.Classifier):
    def __init__(self, num_outputs, num_hiddens_1, num_hiddens_2,
                 dropout_1, dropout_2, lr):
        super().__init__()
        self.save_hyperparameters()
        # One initializer per layer: an instance repeats its random values
        he = lambda: tf.keras.initializers.VarianceScaling(
            2.0, 'fan_in', 'untruncated_normal')
        self.net = tf.keras.models.Sequential([
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(num_hiddens_1, activation='relu',
                                  kernel_initializer=he()),
            tf.keras.layers.Dropout(dropout_1),
            tf.keras.layers.Dense(num_hiddens_2, activation='relu',
                                  kernel_initializer=he()),
            tf.keras.layers.Dropout(dropout_2),
            tf.keras.layers.Dense(num_outputs, kernel_initializer=he())])
```

```{.python .input #dropout-concise-implementation-1}
%%tab jax
class DropoutMLP(d2l.Classifier):
    def __init__(self, num_outputs, num_hiddens_1, num_hiddens_2,
                 dropout_1, dropout_2, lr, num_inputs=784, rngs=None):
        super().__init__()
        self.save_hyperparameters(ignore=['rngs'])
        rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
        he = nnx.initializers.variance_scaling(2.0, 'fan_in', 'normal')
        self.net = nnx.Sequential(
            nnx.Linear(num_inputs, num_hiddens_1, kernel_init=he, rngs=rngs),
            nnx.relu, nnx.Dropout(dropout_1, rngs=rngs),
            nnx.Linear(num_hiddens_1, num_hiddens_2, kernel_init=he,
                       rngs=rngs),
            nnx.relu, nnx.Dropout(dropout_2, rngs=rngs),
            nnx.Linear(num_hiddens_2, num_outputs, kernel_init=he, rngs=rngs))

    def forward(self, X):
        return self.net(X.reshape((X.shape[0], -1)))  # Flatten each image
```


## 标签噪声下丢弃法的效果

在完整的 $60{,}000$ 张图像 Fashion-MNIST 数据集上训 20 个 epoch，未正则化的 MLP 几乎不过拟合，留给丢弃法的发挥空间很小。为观察丢弃法对抗重度记忆的表现，回到 :numref:`subsec_early_stopping` 的 $1{,}000$ 张图像带噪标签基准，用 `d2l.corrupt` 随机污染 $40\%$ 的训练标签（约 $36\%$ 错标，由布尔掩码 `wrong = labels != y` 索引）：

```{.python .input #dropout-noisy-labels-1}
images = d2l.FashionMNIST(batch_size=2000)
X, y = (d2l.numpy(a) for a in next(iter(images.train_dataloader())))
X_val, y_val = (d2l.numpy(a) for a in next(iter(images.val_dataloader())))
X, y, X_val = X[:1000].reshape(1000, -1), y[:1000], X_val.reshape(2000, -1)
labels = d2l.corrupt(y, 0.4, np.random.default_rng())
wrong = labels != y  # The training labels that are now wrong
```

在 `(X, labels)` 上以两个隐藏层 `p = 0`（无丢弃）对 `p = 0.5` 训练 `DropoutMLP` 共 $200$ 个 epoch，用 `d2l.Tracker` 记录被污染训练子集 `X[wrong]` 上的准确率与 `X_val` 上的留出验证准确率：

```{.python .input #dropout-noisy-labels-2}
acc = {}
for p in (0, 0.5):
    trainer = d2l.Tracker(max_epochs=200, datasets={
        'wrong labels': d2l.ArrayData(X[wrong], labels[wrong], 1000),
        'validation': d2l.ArrayData(X_val, y_val, 1000)})
    trainer.fit(DropoutMLP(**{**hparams, 'dropout_1': p, 'dropout_2': p}),
                d2l.ArrayData(X, labels))
    acc[p] = trainer.accuracy
    print(f'dropout {p}: wrong labels reproduced '
          f'{acc[p]["wrong labels"][-1]:.2f}, validation accuracy over the '
          f'last 10 epochs {np.mean(acc[p]["validation"][-10:]):.3f}')
d2l.plot(list(range(1, 201)), [acc[0]['wrong labels'], acc[0.5]['wrong labels'],
                               acc[0]['validation'], acc[0.5]['validation']],
         'epoch', 'accuracy', fmts=('C0--', 'C1--', 'C0-', 'C1-'),
         legend=['wrong labels, p = 0', 'wrong labels, p = 0.5',
                 'validation, p = 0', 'validation, p = 0.5'],
         legend_loc='outside', figsize=(4.5, 3))
```


看两条轨迹：

- **无丢弃法（$p = 0$）：** 到第 100 个 epoch，MLP 记住了 $100\%$ 的被污染训练标签，验证准确率从早期峰值回撤约 10 个百分点。
- **有丢弃法（$p = 0.5$）：** 错标记忆被放缓。第 200 个 epoch 时 MLP 复现约 $70$–$85\%$ 的错标而非全部，且最后 10 个 epoch 的验证准确率比未正则化的网络**高 3 到 6 个百分点**。不过错标曲线仍在上升：丢弃法延迟而非消除损害，这正是它与早停配合使用的原因。

实践中，丢弃法最有价值的场景恰恰是参数量远超数据集规模、且训练跑很多轮的场合（如 2010 年代早期的视觉分类器 AlexNet，:numref:`sec_alexnet`）；而在单遍的基础模型预训练中，或直接位于批归一化层之前时（:numref:`sec_batch_norm`，丢弃法 $1/(1-p)$ 的训练方差膨胀会造成训练—测试的方差偏移 :cite:`Li.Chen.Hu.ea.2019`），通常会减少或省去丢弃法。

## 小结

反转丢弃法以概率 $p$ 独立地把每个隐藏激活清零，并在训练期间把存活的激活按 $1/(1 - p)$ 重缩放。由于这种重缩放保持了 $\mathbb{E}[h_j'] = h_j$、同时注入方差 $\frac{p}{1 - p}h_j^2$，测试时完整的未掩码网络无需任何权重重缩放即可确定性运行。在参数量远超样本量的小型或带噪数据集上，丢弃法抑制隐藏单元之间脆弱的共同适应，放缓对被污染标签的记忆，并把留出准确率抬高几个百分点。因为它只是延迟而非阻止最终的记忆，丢弃法与早停和权重衰减配合使用效果最好。

## 练习

1. [code] **丢弃概率。** 本节的模型在第一个隐藏层后以概率 0.2 丢弃单元、第二个隐藏层后以 0.5 丢弃。
    1. 把两个概率对调、都设为 0.5、都设为 0.8 分别训练。每次运行报告最佳验证准确率。哪一层能容忍更高的概率？
    1. `Trainer` 绘制训练损失时掩码是开启的。训练结束后在掩码关闭下评估训练图像上的损失，比较开与不开丢弃训练的两个网络的训练—验证损失差距。
1. **丢弃法与 He 初始化。** :numref:`subsec_he_init` 的 He 初始化选择权重的方差，使预激活的均方逐层保持不变。
    1. 训练期间，概率 $p$ 的丢弃法把下一层预激活的均方改变多少倍？给出本节模型两个丢弃层各自的倍数。
    1. 在 $K - 1$ 个隐藏层、每层后接概率 $p$ 丢弃的网络中，该倍数如何随 $K$ 增长？考虑到测试时网络不带丢弃运行，初始化应当为此修正吗？把你的回答与丢弃法在批归一化层之前造成的训练—测试失配联系起来。

1. [code] **蒙特卡洛丢弃法。** 测试时不关掉丢弃法，让训练好的 `DropoutMLPScratch` 保持开启，对每张验证图像跑 $T = 20$ 次前向传播，再对 softmax 输出取平均 :cite:`Gal.Ghahramani.2016`。把准确率与校准（最大 softmax 概率的均值对照准确率）与完整网络的单次传播比较。$T$ 从 1 增到 20 时准确率如何变化？
   :exlabel:`ex_dropout-monte-carlo-dropout`
1. [code] **丢弃法与权重衰减。** 权重衰减与丢弃法以不同机制正则化本节的模型。以各自的最佳验证准确率、以及掩码关闭下评估的训练—验证损失差距来衡量每次运行。
    1. 把两个丢弃概率都设为零，按 :numref:`sec_weight_decay` 加强度 $\lambda \in \{10^{-4}, 10^{-3}, 10^{-2}\}$ 的权重衰减。把这些运行与本节开与不开丢弃的运行比较。
    1. 保持丢弃概率 0.2 与 0.5，再加同样强度的权重衰减。两个正则化器的效果是可加的、收益递减，还是相互抵消？
1. **测试时的丢弃法。** ● 设 `dropout_1` 为零，于是只有第二个隐藏层被掩码，令 $\boldsymbol{\xi}$ 遍历其掩码。设 $\mathbf{o}(\boldsymbol{\xi})$ 与 $\hat{\mathbf{y}}(\boldsymbol{\xi})$ 为掩码 $\boldsymbol{\xi}$（出现概率 $P(\boldsymbol{\xi})$）下的 logits 与 softmax 输出。证明完整网络的 logits 等于 $\sum_{\boldsymbol{\xi}} P(\boldsymbol{\xi})\, \mathbf{o}(\boldsymbol{\xi})$。进一步证明其 softmax 输出等于归一化的加权几何平均

    $$\tilde{y}_j = \frac{\prod_{\boldsymbol{\xi}} \hat{y}_j(\boldsymbol{\xi})^{P(\boldsymbol{\xi})}}{\sum_k \prod_{\boldsymbol{\xi}} \hat{y}_k(\boldsymbol{\xi})^{P(\boldsymbol{\xi})}}.$$

    解释为什么一旦 `dropout_1` 非零，这两个等式一般都不再成立。
   :exlabel:`ex_dropout-geometric-mean`

:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/100)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/101)
:end_tab:

:begin_tab:`tensorflow`
[Discussions](https://d2l.discourse.group/t/261)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/17987)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §4.6]{.kicker}

丢弃法：经乘性隐藏噪声的正则化<br>**共同适应 · 反转丢弃法 $1/(1-p)$ · 训练 vs. 测试语义 · 放缓带噪标签的记忆**
:::
:::

::: {.slide title="为什么向隐藏单元注入随机噪声？"}
[动机与共同适应]{.kicker}

::: {.cols .vc}
::: {.col}
- **三个互补的正则化器：** 权重衰减惩罚大的权重范数 $\|\mathbf{W}\|_{\textrm{F}}^2$；早停在晚期噪声记忆之前中止；**丢弃法**（Srivastava 等, 2014）在每个训练步以概率 $p$ 随机清零每个隐藏单元。
- **阻止隐藏单元的共同适应：** 当单元总是同时在场，成组的神经元可能合谋修正孤立的训练错误。随机掩码迫使每个单元提取与随机伙伴子集搭配都有用的特征。
:::

::: {.col .fig .big}
@fig:ch04-mlp-coadaptation
:::
:::
:::

::: {.slide title="热身：输入噪声等于 L2 权重衰减"}
[作为正则化的噪声]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbb{E}_{\boldsymbol{\epsilon}}\!\left[\bigl(\mathbf{w}^\top(\mathbf{x} + \boldsymbol{\epsilon}) + b - y\bigr)^2\right] = (\mathbf{w}^\top\mathbf{x} + b - y)^2 + s^2\|\mathbf{w}\|_2^2$$

- **Bishop 等价（1995）：** 以均值为零、方差 $s^2$ 的噪声 $\boldsymbol{\epsilon}$ 扰动输入，交叉项为零（$\mathbb{E}[\boldsymbol{\epsilon}] = \mathbf{0}$），恰好增加 $\ell_2$ 岭惩罚 $s^2\|\mathbf{w}\|_2^2$。
- **从加性噪声到乘性噪声：** 丢弃法把噪声注入扩展为跨每个隐藏层的二值乘性掩码。
:::

::: {.col .fig}
@fig:ch04-mlp-input-noise-ridge
:::
:::
:::

::: {.slide title="反转丢弃法：掩码与 1/(1 − p) 重缩放"}
[数学表述]{.kicker}

::: {.cols .vc}
::: {.col}
$$h_j' = \frac{\xi_j\, h_j}{1 - p}, \qquad \xi_j \sim \mathrm{Bernoulli}(1 - p)$$

- **无偏的训练期望（$\mathbb{E}[h_j'] = h_j$）：** 训练时把存活的单元除以 $1 - p$，保证 $\mathbb{E}[h_j'] = p \cdot 0 + (1 - p)\frac{h_j}{1 - p} = h_j$。
- **零测试时开销：** 推理时直接禁用丢弃法（$h_j' = h_j$），无需任何权重重缩放。
:::

::: {.col .fig}
@fig:ch04-mlp-inverted-dropout
:::
:::
:::

::: {.slide title="反转丢弃法下的方差膨胀"}
[二阶矩缩放]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbb{E}\bigl[(h_j')^2\bigr] = \frac{h_j^2}{1 - p}, \qquad \mathrm{Var}[h_j'] = \frac{p}{1 - p}\,h_j^2$$

- **乘性噪声的尺度：** $p = 0.5$ 时，存活者翻倍（$2\times$），注入的标准差等于 $|h_j|$ 的 $100\%$；$p = 0.8$ 时，存活者放 $5\times$（$\textrm{std} = 2|h_j|$）。
- **二阶矩的偏移：** 由于训练把 $\mathbb{E}[(h_j')^2]$ 膨胀 $\frac{1}{1-p}$ 倍，把丢弃法直接放在 BatchNorm 之前会使它的滚动方差在训练与推理之间偏移。
:::

::: {.col .fig}
@fig:ch04-mlp-dropout-variance
:::
:::
:::

::: {.slide title="自适应岭惩罚 vs. 非线性的测试时失配"}
[线性下的精确 vs. ReLU 下的近似]{.kicker}

确定性的测试时网络（$h_j' = h_j$）与训练时采样的 $2^h$ 个随机子网络是什么关系？

::: {.cols}
::: {.col}
**1. 线性层上精确的自适应岭：**

$$\mathbb{E}_{\boldsymbol{\xi}}\!\left[(\mathbf{w}^\top\mathbf{x}' + b - y)^2\right] = (\mathbf{w}^\top\mathbf{x} + b - y)^2 + \frac{p}{1 - p}\sum_{j=1}^d x_j^2 w_j^2$$

- 按特征能量 $x_j^2$ 成比例地惩罚每个权重 $w_j^2$（高频特征受到更强的正则化）。
:::

::: {.col}
**2. 非线性的期望失配（$\mathbb{E}[\mathrm{ReLU}(z)] \neq \mathrm{ReLU}(\mathbb{E}[z])$）：**

| $p = 0.5$ 时的 $(h_1', h_2')$ | $(0, 0)$ | $(2, 0)$ | $(0, 2)$ | $(2, 2)$ |
|:--|--:|--:|--:|--:|
| 预激活 $z = h_1' - h_2'$ | $0$ | $+2$ | $-2$ | $0$ |
| $\mathrm{ReLU}(z) = \max(z, 0)$ | $0$ | $2$ | $0$ | $0$ |

- 稀疏化 ReLU 的平均是 $\mathbb{E}[\mathrm{ReLU}(z)] = 0.5$，而确定性测试网络给出 $\mathrm{ReLU}(\mathbb{E}[z]) = \mathrm{ReLU}(0) = 0$。
:::
:::
:::

::: {.slide title="三行代码实现反转丢弃法"}
[从零实现的层]{.kicker}

我们的 `dropout_layer(X, dropout)` 抽取 $[0, 1)$ 上的均匀随机数，保留 $\ge p$ 的条目，并按 $1 / (1 - p)$ 重缩放：

@dropout-implementation-from-scratch-1

@!dropout-implementation-from-scratch-2
:::

::: {.slide title="丢弃法在多层 MLP 中的位置"}
[架构与模式切换]{.kicker}

我们把丢弃法插在每个隐藏层的 ReLU 激活之后——**只在训练期间**活跃，验证/推理时被绕过：

::: {.cols .vc}
::: {.col}
- **双隐藏层 Fashion-MNIST MLP：** $784 \to 256 \to 256 \to 10$（$269{,}322$ 个参数，He 初始化）。
- **逐层的丢弃调度：** 靠近输入处用较低的丢弃（`dropout_1 = 0.2`）以保留原始特征信号；更深处用更强的丢弃（`dropout_2 = 0.5`），那里共同适应的风险最高。
- **反向传播自动被掩码：** 由 $h_j' = \frac{\xi_j}{1 - p}h_j$，自动微分把被丢弃单元的梯度乘 $0$、存活单元的梯度乘 $\frac{1}{1 - p}$。
:::

::: {.col .fig .big}
![](../img/dropout2.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="定义并训练 DropoutMLPScratch"}
[从零实现的模型]{.kicker}

在 `DropoutMLPScratch` 中，我们用框架的训练模式标志守护每次 `dropout_layer` 调用：

@dropout-defining-the-model
:::

::: {.slide title="完整 Fashion-MNIST 上 20 个 epoch 的训练曲线"}
[全数据集基准]{.kicker}

`DropoutMLPScratch` 在全部 $60{,}000$ 张图像上训练 $20$ 个 epoch，达到约 $87\%$ 的验证准确率：

::: {.cols .vc}
::: {.col}
- **为什么早期训练损失*高于*验证损失：** `train_loss` 是在带噪的稀疏化网络（$p_1 = 0.2, p_2 = 0.5$）上评估的，而 `val_loss` 用的是干净的未掩码集成近似。
- **在 $60{,}000$ 张干净图像上几乎不过拟合：** 20 个 epoch 里，即便是未正则化的 MLP 也几乎不过拟合完整数据集——要看丢弃法的真正威力，接下来在标签噪声下测试。
:::

::: {.col .fig .big}
@!dropout-training
:::
:::
:::

::: {.slide title="用框架 Dropout 层的简洁实现"}
[高层 API]{.kicker}

框架的 `Sequential` 容器在每个 `ReLU` 之后交错放置 `Dropout(p)` 模块，`Trainer` 内部自动在 `train` 与 `eval` 模式间切换掩码：

@dropout-concise-implementation-1
:::

::: {.slide title="对抗 40% 标签污染下的记忆"}
[标签噪声压力测试]{.kicker}

在 $1{,}000$ 张图像、$40\%$ 标签重抽（约 $36\%$ 错标）的基准上，以 $p = 0$ 对 $p = 0.5$ 训练 `DropoutMLP` 共 $200$ 个 epoch：

::: {.cols .vc}
::: {.col}
- **无丢弃法（$p = 0$，蓝）：** 第 100 个 epoch 前记住 $100\%$ 的错标（`C0--`），把验证准确率（`C0-`）从早期峰值拉低约 10 个百分点。
- **有丢弃法（$p = 0.5$，橙）：** 放缓错标记忆（`C1--`，第 200 个 epoch 复现 $70$–$85\%$ 且仍在上升），最终验证准确率**高 3 到 6 个百分点**（`C1-`）。
:::

::: {.col .fig .big}
@!dropout-noisy-labels-2
:::
:::
:::

::: {.slide title="丢弃法的三种互补解读"}
[理论视角]{.kicker}

::: {.cols .vc}
::: {.col}
- **自适应的噪声正则化：** 注入乘性方差 $\mathrm{Var}[h_j'] = \frac{p}{1-p}h_j^2$，按 $\propto \frac{p}{1-p}x_j^2 w_j^2$ 惩罚高能量的特征权重。
- **反共同适应（Hinton 等）：** 任意一对单元同时存活的概率为 $(1 - p)^2$（$p = 0.5$ 时 $25\%$），打破带噪标签上脆弱的多单元合谋。
- **隐性的子网络集成：** 在 $2^h$ 个稀疏化子网络间共享权重（我们的 2 层 MLP 中有 $2^{512} \approx 10^{154}$ 个掩码）。
:::

::: {.col .fig .big}
@fig:ch04-mlp-dropout-three-views
:::
:::
:::

::: {.slide title="何时用丢弃法——何时避免"}
[现代工程指南]{.kicker}

::: {.cols .vc}
::: {.col}
- **小型/带噪数据上的稠密层（$p \in [0.2, 0.5]$）：** 多轮训练下 $p/n$ 高比率的共同适应风险大。
- **多 epoch 的 Transformer（$p \approx 0.1$）vs. 单 epoch 的 LLM（$p = 0.0$）：** 单遍预训练在数万亿词元上每步都见新数据，逐 epoch 的记忆无从积累。
- **避免直接放在 BatchNorm 之前（$p = 0.0$）：** 训练时的二阶矩膨胀 $\frac{1}{1-p}$ 会使 BatchNorm 的滚动统计出现训练/测试方差偏移（Li 等, 2019）。
:::

::: {.col .fig .big}
@fig:ch04-mlp-dropout-guidelines
:::
:::
:::

::: {.slide title="概念自查：反转丢弃法、伙伴与方差"}
[检查]{.kicker}

检验你对丢弃法数学与系统行为的掌握：

1. **极端丢弃（$p = 0.8$）：** 若某隐藏单元激活 $h_j = 1.0$，施加 $p = 0.8$ 的反转丢弃法，存活的单元取什么值？$\mathbb{E}[h_j']$ 与 $\mathrm{Var}[h_j']$ 各是多少？
2. **成对的共同适应概率：** 在 $p = 0.5$ 的 256 单元隐藏层中，每个样本平均有多少单元存活？三个特定伙伴单元 $(j_1, j_2, j_3)$ *同时*活跃的训练步占多大比例？
3. **测试时忘记关掉丢弃法：** 若验证时模型意外留在训练模式，会出现什么症状？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **$p = 0.8$ 时：** 存活者被缩放到 $1 / (1 - 0.8) = 5.0$（出现概率 $20\%$）。均值 $\mathbb{E}[h_j'] = 0.2 \times 5.0 = 1.0$，方差 $\mathrm{Var}[h_j'] = \frac{0.8}{0.2}(1.0)^2 = 4.0$（标准差 $2.0 = 2|h_j|$）。
2. **伙伴存活：** 平均 $256 \times 0.5 = 128$ 个单元存活；任一三元组 $(j_1, j_2, j_3)$ 只在 $(1 - 0.5)^3 = 1/8 = 12.5\%$ 的步上共同出现。
3. **测试时的 bug：** 验证预测在多次调用间不确定，且单次传播准确率更低（除非在 $T \ge 20$ 次蒙特卡洛传播上平均）。
:::
:::

::: {.slide title="小结：丢弃法正则化"}
[要点]{.kicker}

::: {.cols .vc}
::: {.col}
- **无偏的反转掩码：** $h_j' = \frac{\xi_j h_j}{1 - p}$ 在训练期间保持 $\mathbb{E}[h_j'] = h_j$，测试时网络完全无缩放地运行（$h_j' = h_j$）。
- **自适应的正则化：** 注入乘性方差 $\mathrm{Var}[h_j'] = \frac{p}{1-p}h_j^2$，在线性层上相当于按能量加权的 $\ell_2$ 惩罚。
- **经验影响：** 在 $40\%$ 污染的 Fashion-MNIST（$n = 1{,}000$）上，$p = 0.5$ 放缓错标记忆，把验证准确率抬高 $3$–$6$ 个百分点。
:::

::: {.col .fig .big}
@fig:ch04-mlp-dropout-summary
:::
:::
:::

