```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 实现
:label:`sec_mlp-implementation`

在 :numref:`sec_mlp` 中，我们手工设计了双单元 ReLU 网络的权重来解 XOR。现在让小批量 SGD 直接从 Fashion-MNIST 图像中学习隐藏特征。在 $d = 784$ 个输入像素与 $q = 10$ 个类别 logits 之间插入单个 $h = 256$ 个 ReLU 单元的隐藏层，把参数量与逐图像 FLOPs 放大 26 倍（$203{,}530$ 个参数对 softmax 回归的 $7{,}850$）。

本节中，我们既从零实现（`MLPScratch`）也用框架的 `Sequential` 容器简洁实现（`MLP`）这个两层 MLP，用三个快速的预训练健全性检查验证未训练的网络，把它的学习曲线与 GPU 单轮耗时同 softmax 回归正面对比，并检视隐藏单元在 $\mathbf{W}^{(1)}$ 中学到的权重模式。

```{.python .input #mlp-implementation-implementation-of-multilayer-perceptrons}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #mlp-implementation-implementation-of-multilayer-perceptrons}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #mlp-implementation-implementation-of-multilayer-perceptrons}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #mlp-implementation-implementation-of-multilayer-perceptrons}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #mlp-implementation-implementation-1}
import time
```

## 从零实现

### 参数与前向计算

把每张 $28 \times 28$ 图像展平为 $d = 784$ 个特征后，一个 $h = 256$ 个隐藏单元、$q = 10$ 个输出的单隐藏层 MLP（:numref:`fig_mdl-mlp-arch`）分配四个参数张量：

$$\mathbf{W}^{(1)} \in \mathbb{R}^{784 \times 256}, \quad \mathbf{b}^{(1)} \in \mathbb{R}^{256}, \quad \mathbf{W}^{(2)} \in \mathbb{R}^{256 \times 10}, \quad \mathbf{b}^{(2)} \in \mathbb{R}^{10}.$$

![我们的 Fashion-MNIST MLP 架构：$n$ 张图像的小批量被展平为 $n \times 784$，经一个仿射层与 ReLU 映到 $n \times 256$ 的隐藏表征 $\mathbf{H}$，再投影为 $n \times 10$ 的类别 logits $\mathbf{O}$。](../img/mdl-mlp-arch.svg)
:label:`fig_mdl-mlp-arch`

为了让我们与 softmax 回归的正面对比保持可控，两个权重矩阵都从 $\mathcal{N}(0, 0.01^2)$ 初始化、两个偏置都初始化为 $0$（在 :numref:`sec_numerical_stability` 中我们会看到，为什么打破隐藏单元间的对称性必须随机初始化，以及 He 初始化如何改进 `std=0.01`）：

```{.python .input #mlp-implementation-initializing-model-parameters}
%%tab mxnet
class MLPScratch(d2l.Classifier):
    """An MLP with one hidden layer, implemented from scratch."""
    def __init__(self, num_inputs, num_outputs, num_hiddens, lr, std=0.01):
        super().__init__()
        self.save_hyperparameters()
        normal, zero = init.Normal(std), init.Zero()
        self.W1 = gluon.Parameter('W1', shape=(num_inputs, num_hiddens),
                                  init=normal)
        self.b1 = gluon.Parameter('b1', shape=(num_hiddens,), init=zero)
        self.W2 = gluon.Parameter('W2', shape=(num_hiddens, num_outputs),
                                  init=normal)
        self.b2 = gluon.Parameter('b2', shape=(num_outputs,), init=zero)
        self.initialize()
```

```{.python .input #mlp-implementation-initializing-model-parameters}
%%tab pytorch
class MLPScratch(d2l.Classifier):
    """An MLP with one hidden layer, implemented from scratch."""
    def __init__(self, num_inputs, num_outputs, num_hiddens, lr, std=0.01):
        super().__init__()
        self.save_hyperparameters()
        self.W1 = nn.Parameter(d2l.normal(0, std, (num_inputs, num_hiddens)))
        self.b1 = nn.Parameter(d2l.zeros(num_hiddens))
        self.W2 = nn.Parameter(d2l.normal(0, std, (num_hiddens, num_outputs)))
        self.b2 = nn.Parameter(d2l.zeros(num_outputs))
```

```{.python .input #mlp-implementation-initializing-model-parameters}
%%tab tensorflow
class MLPScratch(d2l.Classifier):
    """An MLP with one hidden layer, implemented from scratch."""
    def __init__(self, num_inputs, num_outputs, num_hiddens, lr, std=0.01):
        super().__init__()
        self.save_hyperparameters()
        self.W1 = self.add_weight(name='W1', shape=(num_inputs, num_hiddens),
                                  initializer=self.normal())
        self.b1 = self.add_weight(name='b1', shape=(num_hiddens,),
                                  initializer='zeros')
        self.W2 = self.add_weight(name='W2', shape=(num_hiddens, num_outputs),
                                  initializer=self.normal())
        self.b2 = self.add_weight(name='b2', shape=(num_outputs,),
                                  initializer='zeros')

    def normal(self):
        # A new initializer for each weight matrix: one initializer object
        # returns the same values every time it is called
        return tf.keras.initializers.RandomNormal(stddev=self.std)
```

```{.python .input #mlp-implementation-initializing-model-parameters}
%%tab jax
class MLPScratch(d2l.Classifier):
    """An MLP with one hidden layer, implemented from scratch."""
    def __init__(self, num_inputs, num_outputs, num_hiddens, lr, std=0.01,
                 rngs=None):
        super().__init__()
        self.save_hyperparameters(ignore=['rngs'])
        rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
        self.W1 = nnx.Param(
            rngs.params.normal((num_inputs, num_hiddens)) * std)
        self.b1 = nnx.Param(jnp.zeros(num_hiddens))
        self.W2 = nnx.Param(
            rngs.params.normal((num_hiddens, num_outputs)) * std)
        self.b2 = nnx.Param(jnp.zeros(num_outputs))
```

接着，我们从零实现逐元素激活 `relu(X)`：把 `X` 与布尔掩码 `X > 0` 相乘，正元素原样通过、负元素归零：

:begin_tab:`tensorflow`
TensorFlow 不允许浮点张量与布尔张量相乘，所以先把掩码转成 `X.dtype`。
:end_tab:

```{.python .input #mlp-implementation-model-1}
%%tab mxnet
def relu(X):
    return X * (X > 0)
```

```{.python .input #mlp-implementation-model-1}
%%tab pytorch
def relu(X):
    return X * (X > 0)
```

```{.python .input #mlp-implementation-model-1}
%%tab tensorflow
def relu(X):
    return X * tf.cast(X > 0, X.dtype)
```

```{.python .input #mlp-implementation-model-1}
%%tab jax
def relu(X):
    return X * (X > 0)
```

然后把隐藏层分解为 `hidden(self, X)`：把每个图像小批量展平为 `(-1, self.num_inputs)` 并计算 $\mathbf{H} = \mathrm{relu}(\mathbf{X}\mathbf{W}^{(1)} + \mathbf{b}^{(1)})$，于是 `forward(self, X)` 只需返回原始类别 logits $\mathbf{O} = \mathbf{H}\mathbf{W}^{(2)} + \mathbf{b}^{(2)}$（由 `Classifier.loss` 直接消费）：

```{.python .input #mlp-implementation-model-2}
%%tab mxnet
@d2l.add_to_class(MLPScratch)
def hidden(self, X):
    X = d2l.reshape(X, (-1, self.num_inputs))  # One flattened image per row
    return relu(d2l.matmul(X, self.W1.data()) + self.b1.data())

@d2l.add_to_class(MLPScratch)
def forward(self, X):
    return d2l.matmul(self.hidden(X), self.W2.data()) + self.b2.data()
```

```{.python .input #mlp-implementation-model-2}
%%tab pytorch, tensorflow, jax
@d2l.add_to_class(MLPScratch)
def hidden(self, X):
    X = d2l.reshape(X, (-1, self.num_inputs))  # One flattened image per row
    return relu(d2l.matmul(X, self.W1) + self.b1)

@d2l.add_to_class(MLPScratch)
def forward(self, X):
    return d2l.matmul(self.hidden(X), self.W2) + self.b2  # The logits
```


### 训练前的检查

在启动漫长的训练之前，把一个仅 8 张图像的小切片送入*未训练*的网络，几毫秒内即可验证三条不变量：

1. **形状：** `H` 的形状为 `(8, 256)`，`O` 的形状为 `(8, 10)`。
2. **初始损失：** 近零的权重产生近零的 logits（$\hat{y}_j \approx 1/10$），初始交叉熵损失正好落在 $\log 10 \approx 2.303$ 附近。
3. **活跃 ReLU 比例：** 零偏置与对称权重下，约 $50\%$ 的隐藏预激活为正。

```{.python .input #mlp-implementation-checks-before-training}
data = d2l.FashionMNIST(batch_size=256)
model = MLPScratch(num_inputs=784, num_outputs=10, num_hiddens=256, lr=0.1)
X, y = next(iter(data.train_dataloader()))
X, y = X[:8], y[:8]  # Eight images suffice for the checks
H, O = model.hidden(X), model(X)
active = d2l.reduce_mean(d2l.astype(H > 0, d2l.float32))
print('H:', H.shape, 'O:', O.shape)
print(f'loss {d2l.numpy(model.loss(O, y)):.3f}, '
      f'fraction of active units {d2l.numpy(active):.2f}')
```

### 训练

现在在 Fashion-MNIST 上以小批量 $256$、学习率 $\eta = 0.1$ 训练 `MLPScratch` 共 $30$ 个 epoch（传 `num_gpus=1` 让 `Trainer` 在有 GPU 时使用 GPU）：

```{.python .input #mlp-implementation-training}
trainer = d2l.Trainer(max_epochs=30, num_gpus=1)
trainer.fit(model, data)
```

## 简洁实现

用各框架的 `Sequential` 容器与内置的线性层和 ReLU 层，几行代码就能表达完全相同的架构，无需手动管理参数数组（权重从 $\mathcal{N}(0, 0.01^2)$ 初始化、偏置为 $0$，与 `MLPScratch` 一致）：

```{.python .input #mlp-implementation-model-2-2}
%%tab mxnet
class MLP(d2l.Classifier):
    """An MLP with one hidden layer, built from framework layers."""
    def __init__(self, num_outputs, num_hiddens, lr):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.Sequential()
        self.net.add(nn.Dense(num_hiddens, activation='relu'),
                     nn.Dense(num_outputs))
        self.net.initialize(init.Normal(sigma=0.01))
```

```{.python .input #mlp-implementation-model-2-2}
%%tab pytorch
class MLP(d2l.Classifier):
    """An MLP with one hidden layer, built from framework layers."""
    def __init__(self, num_outputs, num_hiddens, lr):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.Sequential(nn.Flatten(), nn.LazyLinear(num_hiddens),
                                 nn.ReLU(), nn.LazyLinear(num_outputs))

    def weight_init(self, module):
        # The Trainer calls this once the lazy layers know their shapes
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=0.01)
            nn.init.zeros_(module.bias)
```

```{.python .input #mlp-implementation-model-2-2}
%%tab tensorflow
class MLP(d2l.Classifier):
    """An MLP with one hidden layer, built from framework layers."""
    def __init__(self, num_outputs, num_hiddens, lr):
        super().__init__()
        self.save_hyperparameters()
        normal = tf.keras.initializers.RandomNormal
        self.net = tf.keras.models.Sequential([
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(num_hiddens, activation='relu',
                                  kernel_initializer=normal(stddev=0.01)),
            tf.keras.layers.Dense(num_outputs,
                                  kernel_initializer=normal(stddev=0.01))])
```

```{.python .input #mlp-implementation-model-2-2}
%%tab jax
class MLP(d2l.Classifier):
    """An MLP with one hidden layer, built from framework layers."""
    def __init__(self, num_outputs, num_hiddens, lr, num_inputs=784,
                 rngs=None):
        super().__init__()
        self.save_hyperparameters(ignore=['rngs'])
        rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
        normal = nnx.initializers.normal(0.01)
        self.net = nnx.Sequential(
            nnx.Linear(num_inputs, num_hiddens, kernel_init=normal,
                       rngs=rngs),
            nnx.relu,
            nnx.Linear(num_hiddens, num_outputs, kernel_init=normal,
                       rngs=rngs))

    def forward(self, X):
        return self.net(X.reshape((X.shape[0], -1)))  # Flatten each image
```


## 与 softmax 回归的比较

### 准确率

在完全相同的设置下把简洁版 `MLP` 与 `d2l.SoftmaxRegression` 各训练 $30$ 个 epoch，在 `seconds` 中记录每个模型的每轮平均墙钟时间，在 `curves` 中记录其验证准确率轨迹：

```{.python .input #mlp-implementation-accuracy-1}
curves, seconds = {'MLP from scratch': trainer.history['val_acc']}, {}
trainer.board.display = False
models = {'concise MLP': MLP(num_outputs=10, num_hiddens=256, lr=0.1),
          'softmax regression': d2l.SoftmaxRegression(num_outputs=10, lr=0.1)}
for name, net in models.items():
    start = time.perf_counter()
    trainer.fit(net, data)
    seconds[name] = (time.perf_counter() - start) / trainer.max_epochs
    curves[name] = trainer.history['val_acc']
```

把 `curves` 中三条验证准确率轨迹画过第 1 到 30 个 epoch，直接比较我们的从零与简洁 MLP 和线性 softmax 基线：

```{.python .input #mlp-implementation-accuracy-2}
d2l.plot(list(range(1, trainer.max_epochs + 1)), list(curves.values()),
         'epoch', 'validation accuracy', legend=list(curves))
```

为抹平单轮验证波动，打印每个模型最后五个 epoch（`acc[-5:]`）的平均验证准确率，并附上 `MLPScratch` 的训练集准确率：

```{.python .input #mlp-implementation-accuracy-3}
print('validation accuracy averaged over the last 5 epochs')
for name, acc in curves.items():  # A single epoch can land a few points low
    print(f'  {name}: {sum(acc[-5:]) / 5:.3f}')
train_acc = trainer.evaluate(model, data, train=True)['acc']
print(f'training accuracy of the MLP from scratch: {train_acc:.3f}')
```

学习曲线里有两种富于启发的模式：

1. **`std=0.01` 导致的慢热身：** 在第 1 个 epoch，两个 MLP 其实都落后于 softmax 回归。因为 $\mathbf{W}^{(1)}$ 与 $\mathbf{W}^{(2)}$ 都以约 $0.01$ 的元素起步，隐藏激活 $\mathbf{H}$ 与反向传到 $\mathbf{W}^{(1)}$ 的梯度都被 $0.01$ 压制，直到 $\mathbf{W}^{(2)}$ 长大——这一瓶颈我们将在 :numref:`sec_numerical_stability` 用 He 初始化消除。
2. **砍掉五分之一的分类错误：** 到第 26–30 个 epoch，softmax 回归停在约 $84\%$ 的验证准确率（错误率 $16\%$），而两个 MLP 达到约 $87\%$（错误率约 $13\%$，训练准确率 $87$–$90\%$），消除了 softmax 回归约 $20\%$ 的错误。

剩下的是哪些错误？:numref:`sec_fashion_mnist` 中我们看到四件上装（T 恤、套头衫、外套、衬衫）长得很像，它们自然是头号嫌疑。对我们刚训练的两个模型，数一数验证错误中有多少把一件上装误认成另一件：

```{.python .input #mlp-implementation-accuracy-4}
tops = [0, 2, 4, 6]  # T-shirt/top, pullover, coat, shirt
for name, net in models.items():
    errors = among_tops = 0
    for batch in data.val_dataloader():
        X, y = trainer.prepare_batch(batch)
        pred, y = d2l.numpy(net(X)).argmax(axis=1), d2l.numpy(y)
        errors += (pred != y).sum()
        among_tops += ((pred != y) & np.isin(y, tops) & np.isin(pred, tops)).sum()
    print(f'{name}: {errors} errors, {among_tops} of them between two tops')
```

两个模型中，超过半数的错误都把两件上装混为一谈。MLP 的这类错误比 softmax 回归少，但上装仍是 Fashion-MNIST 最难的部分。

### 学到的特征

在 :numref:`sec_softmax_scratch` 中，softmax 回归权重矩阵 $\mathbf{W}$ 的 10 个列不得不充当整件服装的模板。为检视我们的 MLP 的 256 个隐藏单元学到了什么，把训练好的权重矩阵 $\mathbf{W}^{(1)}$ 与 $\mathbf{W}^{(2)}$ 提取为 NumPy 数组：

```{.python .input #mlp-implementation-what-the-hidden-units-compute-1}
%%tab pytorch, tensorflow
W1, W2 = d2l.numpy(model.W1), d2l.numpy(model.W2)
```

```{.python .input #mlp-implementation-what-the-hidden-units-compute-1}
%%tab mxnet
W1, W2 = d2l.numpy(model.W1.data()), d2l.numpy(model.W2.data())
```

```{.python .input #mlp-implementation-what-the-hidden-units-compute-1}
%%tab jax
W1, W2 = d2l.numpy(model.W1[...]), d2l.numpy(model.W2[...])
```

我们展示欧氏权重范数最大的 10 个隐藏单元的 $28 \times 28$ 图像，并用该单元的最大正出边权重所属的服装类别为其标注：

```{.python .input #mlp-implementation-what-the-hidden-units-compute-2}
names = data.text_labels(range(10))
units = np.argsort(np.linalg.norm(W1, axis=0))[::-1][:10]  # Largest weights
images = W1[:, units].T.reshape(10, 28, 28)
images /= np.abs(images).max(axis=(1, 2), keepdims=True)  # Own color scale
d2l.show_images(images, 2, 5, titles=[names[k] for k in W2[units].argmax(1)],
                cmap='RdBu_r', vmin=-1, vmax=1);
```


这些图像看起来不像整件服装的模板。每个高范数隐藏单元对图像的某些区域赋正权重（红）、对相邻区域赋负权重（蓝），因此它响应的是一种**对比**：一个区域里的亮像素连同其旁边的暗像素，例如沿肩部或躯干两侧。多数模式仍延伸到服装的很大范围，所以我们不应把它们读作小的边缘检测器。输出层把 $256$ 个这样的对比组合成它的十个分数。

### 参数、计算与时间

| 模型 | 参数 | 每图像乘加 | 验证准确率（第 26–30 轮） |
|:--|--:|--:|--:|
| Softmax 回归 | $7{,}850$ | $7{,}840$ | $\sim 84\%$ |
| MLP（$h = 256$ 个 ReLU 单元） | $203{,}530$ | $203{,}264$ | $\sim 87\%$ |

尽管我们的 MLP 每张图像的乘加次数是 softmax 回归的 26 倍，还是来比较一下两者的每轮墙钟时间：

```{.python .input #mlp-implementation-parameters-computation-and-time}
for name, s in seconds.items():
    print(f'{name}: {s:.1f} s per epoch')
```

在现代硬件（尤其 GPU）上，两个模型的每轮墙钟时间几乎相同。在宽度 $h = 256$ 处，数据加载与 Python 或内核启动的开销主导了运行时间，稠密矩阵运算 26 倍的增长几乎不增加墙钟成本（练习 :exref:`ex_mlp-implementation-width` 探讨矩阵运算最终在哪个宽度上反超数据加载开销）。

## 小结

启动训练之前，对小批量做一次前向传播即可验证中间与输出张量的形状，确认初始交叉熵损失落在 $\log q \approx 2.30$ 附近，并检查约一半的 ReLU 隐藏单元处于活跃状态。在 Fashion-MNIST 上，插入一个 256 单元的 ReLU 隐藏层把验证准确率从约 $84\%$ 提到约 $87\%$，在几乎相同的每轮 GPU 墙钟时间下把错误率砍掉近五分之一。隐藏单元学到的不是模糊的整件服装模板，而是对相邻区域赋相反符号权重的对比模式，并在输出层中组合。

## 练习

1. [code] **没有激活的隐藏层。** 把 `MLPScratch` 中的 `relu` 换成恒等函数，按本节方式训练所得模型。
    1. 把它 30 个 epoch 后的验证准确率与 MLP 及 softmax 回归比较。
    1. 训练后计算 $\mathbf{W} = \mathbf{W}^{(1)}\mathbf{W}^{(2)}$ 与 $\mathbf{b} = \mathbf{W}^{(2)\top}\mathbf{b}^{(1)} + \mathbf{b}^{(2)}$，并在一个小批量上验证 $\mathbf{X}\mathbf{W} + \mathbf{b}$ 复现模型的 logits。
    1. 练习 :exref:`ex_mlp-linear-networks` 证明过这类网络计算的恰是权重矩阵秩至多等于隐藏宽度的仿射映射。解释为什么这一限制在这里不付任何代价，并指出隐藏宽度低于多少时它会削弱模型在 Fashion-MNIST 上能表示的东西。

1. [code] **单个隐藏单元。** 在 `MLPScratch` 中设 `num_hiddens=1`，隐藏层便只有单个 ReLU 单元，权重 $\mathbf{w}^{(1)} \in \mathbb{R}^{784 \times 1}$、偏置 $b^{(1)} \in \mathbb{R}$。每个输入 $\mathbf{x} \in \mathbb{R}^{1 \times 784}$ 被压缩成标量 $t = \operatorname{ReLU}(\mathbf{x}\mathbf{w}^{(1)} + b^{(1)}) \geq 0$，logits 为 $\mathbf{o} = t\, \mathbf{w}^{(2)} + \mathbf{b}^{(2)}$，其中 $\mathbf{w}^{(2)} \in \mathbb{R}^{1 \times 10}$、$\mathbf{b}^{(2)} \in \mathbb{R}^{10}$。
    1. 证明每个类别至多在 $t$ 的一个区间上被预测，且这些区间沿 $t$ 轴的次序由 $\mathbf{w}^{(2)}$ 的元素固定。描述模型分配给各类别的输入空间区域，并说明这对分开 Fashion-MNIST 的十个类别意味着什么。
    1. 设某次更新之后每个训练样本都满足 $\mathbf{x}\mathbf{w}^{(1)} + b^{(1)} < 0$。从那时起哪些参数还能收到非零梯度？网络会预测什么？为什么同一事件落到本节的 256 个隐藏单元之一上时几乎无害？
    1. 训练该模型五次，报告每次的验证准确率以及 $t > 0$ 的验证样本比例（`model.hidden` 会给你）。把该比例为零的任何一次运行与你在 (b) 中的答案对照。
1. [code] **宽度。** 按本节方式训练 `MLP`：学习率 0.1、30 个 epoch，隐藏宽度 $h \in \{16, 64, 256, 1024, 4096\}$，记录最终验证准确率与每轮时间。
    1. 把两者对 $h$ 画在对数轴上。超过哪个宽度后，准确率的提升不再超过其逐轮波动？
    1. 乘加次数与 $h$ 成正比。对训练数据做一次只读小批量、不含任何模型的计时，用它解释时间曲线中不随 $h$ 增长的部分。从哪个宽度起算术在你的硬件上占主导？
    1. 在宽度 64 与 1024 下以学习率 $\{0.03, 0.1, 0.3\}$ 重复训练。最优学习率依赖宽度吗？
   :exlabel:`ex_mlp-implementation-width`

:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/92)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/93)
:end_tab:

:begin_tab:`tensorflow`
[Discussions](https://d2l.discourse.group/t/227)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/17985)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §4.2]{.kicker}

在 Fashion-MNIST 上实现多层感知机<br>**参数注册 · 预训练检查 · 框架 Sequential · 准确率与学到的特征**
:::
:::

::: {.slide title="从手工 XOR 到学到的图像特征"}
[经验问题]{.kicker}

::: {.cols .vc}
::: {.col}
- **线性基线：** Softmax 回归用 $784 \times 10 + 10 = 7{,}850$ 个参数，验证准确率停在约 $84\%$，把轮廓相似的上装混为一谈。
- **256 单元的 ReLU MLP：** 插入一个宽度 $h = 256$ 的隐藏层，把容量提高到 $203{,}530$ 个参数（$26\times$），并砍掉约 $20\%$ 的分类错误（准确率约 $87\%$）。
- **四个工程目标：** 从零实现与经 `Sequential` 实现、验证预训练不变量、对 GPU 速度做基准、可视化学到的 $\mathbf{W}^{(1)}$ 滤波器。
:::

::: {.col .fig .big}
@fig:ch04-mlp-impl-goals
:::
:::
:::

::: {.slide title="我们 MLP 的架构与参数预算"}
[架构]{.kicker}

把大小为 $n$ 的小批量中每张 $28 \times 28$ 图像展平为 $\mathbf{X} \in \mathbb{R}^{n \times 784}$ 的一行后，我们的两层 MLP 分配四个参数张量：

::: {.cols .vc}
::: {.col}
- **隐藏层（$d = 784 \to h = 256$）：** $\mathbf{W}^{(1)} \in \mathbb{R}^{784 \times 256}$（$200{,}704$ 个权重）与 $\mathbf{b}^{(1)} \in \mathbb{R}^{256}$，占全部参数的 $98.7\%$。
- **输出层（$h = 256 \to q = 10$）：** $\mathbf{W}^{(2)} \in \mathbb{R}^{256 \times 10}$（$2{,}560$ 个权重）与 $\mathbf{b}^{(2)} \in \mathbb{R}^{10}$。
- **总计数：** $785 \times 256 + 257 \times 10 = 203{,}530$ 个可训练浮点数（`float32` 下约 $0.81\textrm{ MB}$）。
:::

::: {.col .fig}
![](../img/mdl-mlp-arch.svg){.nostretch width=62%}
:::
:::
:::

::: {.slide title="为什么权重必须从小的随机值出发"}
[初始化不变量]{.kicker}

::: {.cols .vc}
::: {.col}
- **打破对称性需要随机性：** 若 $\mathbf{W}^{(1)}$ 的所有列初始相同，每个隐藏单元将永远计算完全相同的激活、收到完全相同的梯度——$256$ 个单元坍缩成 $1$ 个。
- **小的初始尺度（$\sigma = 0.01$）：** 保持初始 logits 接近 $0$，使 softmax 从近似均匀的概率出发（$\hat{y}_j \approx 1/10$，损失 $\approx \log 10 \approx 2.303$）。
- **新鲜的随机抽样：** 每一层的权重都需要自己的抽样，层间才不会重放同样的随机值。
:::

::: {.col .fig .big}
@fig:ch04-mlp-symmetry-breaking
:::
:::
:::

::: {.slide title="从零分配并注册参数"}
[从零实现]{.kicker}

把每个数组包进框架的参数类即完成注册，`Trainer` 的 SGD 优化器便自动发现并更新全部四个张量：

@mlp-implementation-initializing-model-parameters
:::

::: {.slide title="逐元素 ReLU 与两行前向计算"}
[前向传播]{.kicker}

::: {.cols .vc}
::: {.col}
- 我们用布尔掩码 `X * (X > 0)` 实现 `relu(X)`，并返回原始类别 logits $\mathbf{O} = \mathbf{H}\mathbf{W}^{(2)} + \mathbf{b}^{(2)}$。

@mlp-implementation-model-1

@mlp-implementation-model-2
:::

::: {.col .fig}
@fig:ch04-mlp-forward-dataflow
:::
:::
:::

::: {.slide title="八张图像上的三个预训练健全性检查"}
[训练前的验证]{.kicker}

在启动耗时数分钟的训练任务之前，把 $8$ 张图像的切片送入*未训练*的网络，几毫秒内即可验证三条不变量：

@!mlp-implementation-checks-before-training

1. **张量形状：** `H` 形状 `(8, 256)`、`O` 形状 `(8, 10)`——立刻抓到转置的权重矩阵或漏掉的 `Flatten` 调用。
2. **初始损失接近 $\log 10 \approx 2.303$：** 确认 logits 从近 $0$ 出发，且交叉熵损失收到的是未归一化的 logits 而非概率。
3. **活跃 ReLU 比例接近 $0.50$：** 零偏置与对称高斯权重下，第 $0$ 步约半数隐藏预激活 $z_{ij}$ 为正。
:::

::: {.slide title="在 Fashion-MNIST 上训练 MLPScratch 30 个 epoch"}
[训练曲线]{.kicker}

以小批量 $n = 256$、学习率 $\eta = 0.1$ 训练 `MLPScratch` 共 $30$ 个 epoch：

::: {.cols .vc}
::: {.col}
- **平滑收敛：** 训练损失从 $2.30$ 稳步降到 $0.35$ 以下，训练准确率爬到 $87\text{--}90\%$。
- **验证平台：** 留出准确率达到约 $87\%$（softmax 回归为约 $84\%$），尽管单个 epoch 可能低出几个百分点。
:::

::: {.col .fig .big}
@!mlp-implementation-training
:::
:::
:::

::: {.slide title="用框架 Sequential 层的简洁实现"}
[高层 API]{.kicker}

用各框架的 `Sequential` 容器与内置的线性层和 ReLU 层，几行代码即可表达完全相同的架构，无需手动管理参数数组：

@mlp-implementation-model-2-2
:::

::: {.slide title="覆写默认的权重初始化"}
[框架默认 vs. 显式初始化]{.kicker}

::: {.cols .vc}
::: {.col}
- **内置默认：** 框架稠密层默认抽取按扇入缩放的均匀或正态权重，此处 $\sigma \approx 0.02$–$0.04$。
- **受控比较：** 显式设 $\mathcal{N}(0, 0.01^2)$ 与零偏置，确保 `MLP` 与 `MLPScratch` 逐轨迹一致。
- **数值稳定性预告：** 对深的 ReLU 堆叠，我们将把 $\sigma = 0.01$ 换成保方差的 He 初始化（$\sigma = \sqrt{2/n_{\textrm{in}}}$）。
:::

::: {.col .fig .big}
@fig:ch04-mlp-framework-inits
:::
:::
:::

::: {.slide title="正面对比准确率：MLP vs. Softmax 回归"}
[经验比较]{.kicker}

在完全相同的设置下把两个 MLP 与 softmax 回归各训练 $30$ 个 epoch：

::: {.cols .vc}
::: {.col}
- **$\sigma = 0.01$ 带来的第 1 轮滞后：** 第 1 个 epoch 上两个 MLP 都落后于 softmax 回归（训练损失约 $1.04$ 对约 $0.79$），因为反向传到 $\mathbf{W}^{(1)}$ 的梯度要乘上约 $0.01$ 的 $\mathbf{W}^{(2)}$，直到 $\mathbf{W}^{(2)}$ 长大。
- **第 30 轮砍掉 $20\%$ 的错误：** 两个 MLP 收敛到约 $87\%$ 的验证准确率（softmax 回归约 $84\%$），消除了近五分之一的分类错误。
:::

::: {.col .fig .big}
@!mlp-implementation-accuracy-2
:::
:::
:::

::: {.slide title="最后五个 epoch 的平均验证准确率"}
[定量小结]{.kicker}

对第 26–30 轮取平均抹平了单轮的 SGD 波动，并确认从零与简洁实现相互吻合：

@!mlp-implementation-accuracy-3

::: {.d2l-note}
在 $60{,}000$ 张图像上，$87\text{--}90\%$ 的训练准确率与约 $87\%$ 的验证准确率说明：$203{,}530$ 参数的 MLP 在 30 个 epoch 后只有几个百分点的轻微泛化差距。
:::
:::

::: {.slide title="26× 的 FLOPs，近乎零的额外 GPU 轮时"}
[系统性能]{.kicker}

比较参数量、逐图像乘加与实测的每轮墙钟秒数，暴露出一条关键的硬件教训：

| 模型 | 参数 | 每图像乘加 | 验证准确率（第 26–30 轮） |
|:--|--:|--:|--:|
| Softmax 回归（$784 \to 10$） | $7{,}850$ | $7{,}840$ | $\sim 84\%$ |
| MLP（$784 \to 256 \to 10$） | $203{,}530$ | $203{,}264$ | $\sim 87\%$ |

@!mlp-implementation-parameters-computation-and-time

::: {.d2l-note}
为什么 $26\times$ 的矩阵运算在 GPU 上几乎不花额外墙钟时间？在宽度 $h = 256$ 处，小批量数据加载、Python 迭代与 CUDA 内核启动延迟主导了执行——GPU 的张量核在微秒内就完成 $(256 \times 784) \times (784 \times 256)$ 的矩阵乘法。
:::
:::

::: {.slide title="学到的特征：对比模式"}
[第一层权重的可视化]{.kicker}

在 softmax 回归中，$10$ 个权重列不得不充当模糊的整件服装模板。把 $\mathbf{W}^{(1)} \in \mathbb{R}^{784 \times 256}$ 中范数最高的 $10$ 列重塑为 $28 \times 28$ 图像，揭示隐藏单元如何协作：

@!mlp-implementation-what-the-hidden-units-compute-2

- **对比模式：** 相邻的红（正/兴奋）与蓝（负/抑制）区域使单元对一个位置的亮度连同其旁边的暗度做出响应，例如沿肩部或躯干两侧。
- **输出层中的组合：** 许多高范数隐藏单元都服务于四件相像的上装（衬衫、T 恤、套头衫、外套）；输出层把 $256$ 个这样的对比组合成十个分数。
:::

::: {.slide title="概念自查：预训练诊断与缩放"}
[检查]{.kicker}

检验你对 MLP 实现与诊断的理解：

1. **初始化坏了的诊断：** 设你在 $8$ 张图像上的预训练检查报告初始交叉熵损失为 $14.8$ 而非 $2.30$，活跃 ReLU 比例为 $0.50$。应首先怀疑什么 bug？
2. **死层诊断：** 若初始损失是 $2.30$，但整个批次的活跃 ReLU 比例为 $0.00$ 呢？
3. **缩放到 $h = 1{,}024$：** 若在 Fashion-MNIST 上把隐藏层从 $256$ 加宽到 $1{,}024$ 个单元，MLP 有多少参数与逐图像乘加？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **初始权重的 $\sigma$ 过大**（或把 $[0, 255]$ 的未缩放 `uint8` 像素当成了 $[0, 1]$ 浮点数传入），产生巨大的初始 logits，给真类分配近零的概率。
2. **负的初始偏置**（例如 $\mathbf{b}^{(1)}$ 初始化为 $-5$ 而非 $0$），使每个预激活 $z_{ij} < 0$，所有 ReLU 单元从第 $0$ 步起就是死的。
3. **$4\times$ 缩放：** $785 \times 1024 + 1025 \times 10 = 814{,}090$ 个参数，$784 \times 1024 + 1024 \times 10 = 813{,}056$ 次乘加（256 单元 MLP 的 $4\times$，softmax 回归的约 $104\times$）。
:::
:::

::: {.slide title="小结：实现多层感知机"}
[要点]{.kicker}

::: {.cols .vc}
::: {.col}
- **从零实现与简洁 API：** 注册 $\mathbf{W}^{(k)} \sim \mathcal{N}(0, 0.01^2)$ 与 $\mathbf{b}^{(k)} = \mathbf{0}$ 打破隐藏单元对称性，并与 `Sequential(Flatten, Linear(256), ReLU, Linear(10))` 相符。
- **预训练验证：** 在 $8$ 张图像上检查 `(8, 256)` 与 `(8, 10)` 形状、$\text{loss} \approx \log 10 \approx 2.303$ 以及 $50\%$ 的活跃 ReLU，$<1\textrm{ ms}$ 即抓出 bug。
- **性能与特征：** $26\times$ 的 FLOPs 只花约 $1\times$ 的 GPU 轮时，而 $\mathbf{W}^{(1)}$ 中学到的对比模式把准确率从 $84\%$ 提到 $87\%$。
:::

::: {.col .fig .big}
@fig:ch04-mlp-impl-summary
:::
:::
:::

