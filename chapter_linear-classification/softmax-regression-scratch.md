```{.python .input  n=1}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# Softmax 回归的实现
:label:`sec_softmax_scratch`

正如在 :numref:`chap_regression` 中我们同时用从零实现与简洁实现实现了线性回归，现在我们对 Fashion-MNIST 上的 softmax 回归也做这两种实现。我们从原始张量出发——实现逐行的 softmax、向量化的交叉熵损失和 `SoftmaxRegressionScratch` 的参数（$\mathbf{W} \in \mathbb{R}^{784 \times 10}, \mathbf{b} \in \mathbb{R}^{10}$），以及可复用的 `Classifier(d2l.Module)` 基类——训练到约 $83\%$ 的验证准确率，并透过 $10 \times 10$ 的混淆矩阵与 $28 \times 28$ 的权重模板检视线性模型学到了什么。在 :numref:`sec_softmax_concise` 中，我们再用手写张量与概率钳位换成内置线性层，以及直接从原始 logits 计算的带平移的 *log-sum-exp* 交叉熵损失，一举消除浮点溢出与下溢。

```{.python .input #softmax-regression-scratch-softmax-regression-implementation-from-scratch}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #softmax-regression-scratch-softmax-regression-implementation-from-scratch}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #softmax-regression-scratch-softmax-regression-implementation-from-scratch}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #softmax-regression-scratch-softmax-regression-implementation-from-scratch}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```


## Softmax

### 逐行归一化

对含 $n$ 个样本的小批量，logits 构成 $n \times q$ 矩阵 $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$（:numref:`subsec_softmax_vectorization`）。softmax 独立地归一化每一行：

$$\mathrm{softmax}(\mathbf{O})_{ij} = \frac{\exp(O_{ij})}{\sum_{k=1}^q \exp(O_{ik})}.$$

在代码中，我们对 `O` 取指数，沿列求和（`axis=1`）并加 `keepdims=True` 使行和保持 `(n, 1)` 的形状，再经广播相除：

```{.python .input #softmax-regression-scratch-the-softmax-2}
def softmax(O):
    O_exp = d2l.exp(O)
    return O_exp / d2l.reduce_sum(O_exp, 1, keepdims=True)  # Broadcast
```

在两行上对 `softmax` 做一次健全性检查：一行是 :numref:`sec_softmax` 的猫/鸡/狗 logits $(1.0, 2.2, 0.3)$，另一行是三个相同的零。

```{.python .input #softmax-regression-scratch-the-softmax-3}
O = d2l.tensor([[1.0, 2.2, 0.3], [0.0, 0.0, 0.0]])
Y_hat = softmax(O)
Y_hat, d2l.reduce_sum(Y_hat, 1)
```


### 溢出

为什么绝不该把这个三行的 `softmax` 公式部署到生产环境？因为在 32 位浮点数（`float32`）中，数值上限接近 $3.4 \times 10^{38}$，只要 $o > 88.7$，$\exp(o)$ 就会溢出为 `inf`。把 logits $(1000, 0, 0)$ 喂给 `softmax`，$\infty / \infty$ 求值为 `NaN`，尽管真实的概率分布 $(1, 0, 0)$ 在机器精度下明明可以表示。

正如 :numref:`sec_softmax` 所证明的，softmax 对同一行内所有 logit 加同一常数不变。取指数前先减去行最大值 $o_{\max} = \max_k o_k$，保证每个指数 $o_j - o_{\max} \leq 0$（最大者为 $0$），溢出便无从发生。每个框架的内置 softmax 都在内部施加这一平移：

```{.python .input #softmax-regression-scratch-the-softmax-overflow}
%%tab pytorch
O = d2l.tensor([[1000.0, 0.0, 0.0]])
O_max = O.amax(dim=1, keepdim=True)
softmax(O), softmax(O - O_max), torch.softmax(O, dim=1)
```

```{.python .input #softmax-regression-scratch-the-softmax-overflow}
%%tab mxnet
O = d2l.tensor([[1000.0, 0.0, 0.0]])
O_max = O.max(axis=1, keepdims=True)
softmax(O), softmax(O - O_max), npx.softmax(O, axis=1)
```

```{.python .input #softmax-regression-scratch-the-softmax-overflow}
%%tab tensorflow
O = d2l.tensor([[1000.0, 0.0, 0.0]])
O_max = tf.reduce_max(O, axis=1, keepdims=True)
softmax(O), softmax(O - O_max), tf.nn.softmax(O, axis=1)
```

```{.python .input #softmax-regression-scratch-the-softmax-overflow}
%%tab jax
O = d2l.tensor([[1000.0, 0.0, 0.0]])
O_max = O.max(axis=1, keepdims=True)
softmax(O), softmax(O - O_max), jax.nn.softmax(O, axis=1)
```


在下面的 Fashion-MNIST 从零运行中，像素值位于 $[0, 1]$、权重保持很小，训练期间 `softmax` 不会溢出；然而单靠平移，非常负的 logits 仍易受*下溢*攻击（float32 中 $\exp(-200) = 0.0$，把 $\log 0$ 变成 $-\infty$）。在本节下文（:numref:`sec_softmax_concise`）中，我们通过在 log 空间中融合 softmax 与对数，永久消除这两重隐患。

## 损失与准确率

### Logits 的两种用途

梯度下降优化的是光滑的交叉熵损失，而人类判断分类器靠的是*准确率*（accuracy）——得分最高的类别与真实标签 $y^{(i)}$ 相符的样本比例：

$$\textrm{accuracy} = \frac{1}{n} \sum_{i=1}^n \mathbf{1}\!\Big(\mathop{\mathrm{argmax}}_j o^{(i)}_j = y^{(i)}\Big).$$
:eqlabel:`eq_accuracy`

两项指标都源自同一个 logit 向量（:numref:`fig_mdl-clf-loss-accuracy`），验证期间同时跟踪两者至关重要：如果模型对少数几个错误变得过度自信，其验证交叉熵损失可能在验证准确率仍在攀升时就已上涨。

![训练（上）把 logits 经 softmax 映射到光滑的交叉熵损失；评估（下）把 $\operatorname{argmax}_j o_j$ 与标签 $y$ 比较以计算离散的准确率。](../img/mdl-clf-loss-accuracy.svg)
:label:`fig_mdl-clf-loss-accuracy`

### `Classifier` 类
:label:`subsec_classifier-class`

我们把这种双指标验证行为打包进 `Classifier(d2l.Module)`——本书每个分类模型的基类——先让 `validation_step` 在每个验证小批量上同时返回 `'loss'` 与 `'acc'`：

```{.python .input #classification-the-classifier-class-1}
%%tab pytorch, mxnet, jax
class Classifier(d2l.Module):  #@save
    """The base class of classification models."""
    def validation_step(self, batch):
        Y_hat = self(*batch[:-1])
        return {'loss': self.loss(Y_hat, batch[-1]),
                'acc': self.accuracy(Y_hat, batch[-1])}
```

```{.python .input #classification-the-classifier-class-1}
%%tab tensorflow
class Classifier(d2l.Module):  #@save
    """The base class of classification models."""
    def validation_step(self, batch):
        Y_hat = self(*batch[:-1], training=False)
        return {'loss': self.loss(Y_hat, batch[-1]),
                'acc': self.accuracy(Y_hat, batch[-1])}
```

接着给 `Classifier` 挂上 `accuracy(self, Y_hat, Y, averaged=True)`：它把 `Y_hat` 展平为每行一个样本的类别分数，沿 `axis=1` 用 `argmax` 找到预测的类别下标，把它转换成 `Y.dtype`，然后返回均值或逐样本的 float32 相等掩码 `preds == Y`：

```{.python .input #classification-accuracy-1  n=9}
@d2l.add_to_class(Classifier)  #@save
def accuracy(self, Y_hat, Y, averaged=True):
    """Compute the fraction of correct predictions."""
    Y_hat = d2l.reshape(Y_hat, (-1, Y_hat.shape[-1]))
    preds = d2l.astype(d2l.argmax(Y_hat, axis=1), Y.dtype)
    compare = d2l.astype(preds == d2l.reshape(Y, (-1,)), d2l.float32)
    return d2l.reduce_mean(compare) if averaged else compare
```

最后，在 `d2l.Module` 上安装学习率为 `self.lr` 的普通小批量 SGD 作为默认的 `configure_optimizers` 方法，让每个分类器开箱即得一个可用的优化器：

```{.python .input #classification-the-classifier-class-2}
%%tab mxnet
@d2l.add_to_class(d2l.Module)  #@save
def configure_optimizers(self):
    return gluon.Trainer(self.collect_params(), 'sgd',
                         {'learning_rate': self.lr})
```

```{.python .input #classification-the-classifier-class-2}
%%tab pytorch
@d2l.add_to_class(d2l.Module)  #@save
def configure_optimizers(self):
    return torch.optim.SGD(self.parameters(), lr=self.lr)
```

```{.python .input #classification-the-classifier-class-2}
%%tab tensorflow
@d2l.add_to_class(d2l.Module)  #@save
def configure_optimizers(self):
    return tf.keras.optimizers.SGD(float(self.lr))
```

```{.python .input #classification-the-classifier-class-2}
%%tab jax
@d2l.add_to_class(d2l.Module)  #@save
def configure_optimizers(self):
    return optax.sgd(self.lr)
```


## 模型与损失

### 参数与前向计算

把每张 $28 \times 28$ 的 Fashion-MNIST 图像展平，得到 $q = 10$ 个类别、$d = 784$ 个输入特征，因此 `SoftmaxRegressionScratch` 分配 $\mathbf{W} \in \mathbb{R}^{784 \times 10}$（从 $\mathcal{N}(0, 0.01^2)$ 初始化）与 $\mathbf{b} \in \mathbb{R}^{10}$（初始化为 $0$），共 $7{,}850$ 个参数。注意一个快速健全性检查：近零的初始权重产生近零的 logits，于是未训练的模型初始接近均匀预测（$\hat{y}_j \approx 0.1$），初始交叉熵损失接近 $-\log(0.1) = \log 10 \approx 2.30$：

```{.python .input #softmax-regression-scratch-the-model-1}
%%tab pytorch
class SoftmaxRegressionScratch(Classifier):
    """Softmax regression implemented from scratch."""
    def __init__(self, num_inputs, num_outputs, lr, std=0.01):
        super().__init__()
        self.save_hyperparameters()
        self.W = nn.Parameter(d2l.normal(0, std, (num_inputs, num_outputs)))
        self.b = nn.Parameter(d2l.zeros(num_outputs))
```

```{.python .input #softmax-regression-scratch-the-model-1}
%%tab mxnet
class SoftmaxRegressionScratch(Classifier):
    """Softmax regression implemented from scratch."""
    def __init__(self, num_inputs, num_outputs, lr, std=0.01):
        super().__init__()
        self.save_hyperparameters()
        self.W = gluon.Parameter('W', shape=(num_inputs, num_outputs),
                                 init=init.Normal(std))
        self.b = gluon.Parameter('b', shape=(num_outputs,), init=init.Zero())
        self.initialize()
```

```{.python .input #softmax-regression-scratch-the-model-1}
%%tab tensorflow
class SoftmaxRegressionScratch(Classifier):
    """Softmax regression implemented from scratch."""
    def __init__(self, num_inputs, num_outputs, lr, std=0.01):
        super().__init__()
        self.save_hyperparameters()
        normal = tf.keras.initializers.RandomNormal(mean=0, stddev=std)
        self.W = self.add_weight(name='W', shape=(num_inputs, num_outputs),
                                 initializer=normal)
        self.b = self.add_weight(name='b', shape=(num_outputs,),
                                 initializer='zeros')
```

```{.python .input #softmax-regression-scratch-the-model-1}
%%tab jax
class SoftmaxRegressionScratch(Classifier):
    """Softmax regression implemented from scratch."""
    def __init__(self, num_inputs, num_outputs, lr, std=0.01, rngs=None):
        super().__init__()
        self.save_hyperparameters(ignore=['rngs'])
        rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
        self.W = nnx.Param(
            rngs.params.normal((num_inputs, num_outputs)) * std)
        self.b = nnx.Param(jnp.zeros(num_outputs))
```

在 `forward(self, X)` 中，我们用 `d2l.reshape(X, (-1, self.num_inputs))` 把小批量中的每张图像展平为长度 `self.num_inputs`（$784$）的行向量，并把仿射 logits $\mathbf{X}\mathbf{W} + \mathbf{b}$ 送入 `softmax`：

```{.python .input #softmax-regression-scratch-the-model-2}
%%tab pytorch, tensorflow, jax
@d2l.add_to_class(SoftmaxRegressionScratch)
def forward(self, X):
    X = d2l.reshape(X, (-1, self.num_inputs))  # One flattened image per row
    return softmax(d2l.matmul(X, self.W) + self.b)
```

```{.python .input #softmax-regression-scratch-the-model-2}
%%tab mxnet
@d2l.add_to_class(SoftmaxRegressionScratch)
def forward(self, X):
    X = d2l.reshape(X, (-1, self.num_inputs))  # One flattened image per row
    return softmax(d2l.matmul(X, self.W.data()) + self.b.data())
```

### 交叉熵损失

回忆 :numref:`subsec_softmax-regression-loss-func`：$l(\mathbf{y}, \hat{\mathbf{y}}) = -\log \hat{y}_y$。我们不构造独热矩阵再取内积，而是用一个向量化的索引步骤为每一行 $i$ 取出真类概率 $\hat{y}^{(i)}_{y^{(i)}}$：

:begin_tab:`tensorflow`
TensorFlow 用 `tf.gather(y_hat, y, batch_dims=1)` 取出它们。
:end_tab:

```{.python .input #softmax-regression-scratch-the-cross-entropy-loss-1}
%%tab mxnet, pytorch, jax
y = d2l.tensor([0, 2])
y_hat = d2l.tensor([[0.1, 0.3, 0.6], [0.3, 0.2, 0.5]])
y_hat[[0, 1], y]
```

```{.python .input #softmax-regression-scratch-the-cross-entropy-loss-1}
%%tab tensorflow
y_hat = tf.constant([[0.1, 0.3, 0.6], [0.3, 0.2, 0.5]])
y = tf.constant([0, 2])
tf.gather(y_hat, y, batch_dims=1)
```

这会取出第一个样本的 0.1 和第二个样本的 0.5。把它包进 `cross_entropy`，在小批量上对负对数取平均。注意取对数前有一处防御性的 $10^{-12}$ 钳位：它防止下溢为零的概率把损失变成 $-\infty$，把逐样本损失封顶在 $27.6$；不过钳位一旦触发，也会把梯度清零。本节后面（:numref:`sec_softmax_concise`）我们会用一个直接从 logits 计算的融合损失取代这个权宜之计。

```{.python .input #softmax-regression-scratch-the-cross-entropy-loss-2}
%%tab pytorch
def cross_entropy(y_hat, y):  #@save
    # Tiny clip to keep log finite when softmax outputs underflow to 0.
    p = y_hat[list(range(len(y_hat))), y].clamp(min=1e-12)
    return -d2l.reduce_mean(d2l.log(p))

cross_entropy(y_hat, y)
```

```{.python .input #softmax-regression-scratch-the-cross-entropy-loss-2}
%%tab mxnet
def cross_entropy(y_hat, y):  #@save
    # Tiny clip to keep log finite when softmax outputs underflow to 0.
    p = y_hat[list(range(len(y_hat))), y].clip(min=1e-12)
    return -d2l.reduce_mean(d2l.log(p))

cross_entropy(y_hat, y)
```

```{.python .input #softmax-regression-scratch-the-cross-entropy-loss-2}
%%tab jax
def cross_entropy(y_hat, y):  #@save
    # Tiny clip to keep log finite when softmax outputs underflow to 0.
    p = jnp.clip(y_hat[jnp.arange(len(y_hat)), y], min=1e-12)
    return -d2l.reduce_mean(d2l.log(p))

cross_entropy(y_hat, y)
```

```{.python .input #softmax-regression-scratch-the-cross-entropy-loss-2}
%%tab tensorflow
def cross_entropy(y_hat, y):  #@save
    p = tf.gather(y_hat, y, batch_dims=1)
    # Tiny clip to keep log finite when softmax outputs underflow to 0.
    return -tf.reduce_mean(tf.math.log(tf.maximum(p, 1e-12)))

cross_entropy(y_hat, y)
```

结果是 $-\log 0.1 \approx 2.30$ 与 $-\log 0.5 \approx 0.69$ 的平均，约 1.50。把它挂为模型的 `loss` 方法：

```{.python .input #softmax-regression-scratch-the-cross-entropy-loss-3}
@d2l.add_to_class(SoftmaxRegressionScratch)
def loss(self, y_hat, y):
    return cross_entropy(y_hat, y)
```


## 训练与评估

### 训练运行

在 Fashion-MNIST 上以小批量 $256$、学习率 $\eta = 0.1$ 训练 `SoftmaxRegressionScratch` 共 $10$ 个 epoch：

```{.python .input #softmax-regression-scratch-training}
data = d2l.FashionMNIST(batch_size=256)
model = SoftmaxRegressionScratch(num_inputs=784, num_outputs=10, lr=0.1)
trainer = d2l.Trainer(max_epochs=10)
trainer.fit(model, data)
```

为了随时在整份数据切分上为训练好的模型打分，我们给 `d2l.Trainer` 挂一个 `evaluate(self, model, data, train=False)` 帮助方法：把 `self.val_dataloader` 绑定到验证或训练加载器，然后运行 `self.validate()`：

```{.python .input #softmax-regression-scratch-the-training-run-1}
@d2l.add_to_class(d2l.Trainer)  #@save
def evaluate(self, model, data, train=False):
    """Metrics of `model` on the validation data of `data` (on its training
    data if `train`), averaged over examples."""
    self.train_dataloader = None
    self.val_dataloader = (data.train_dataloader() if train
                           else data.val_dataloader())
    self.prepare_model(model)
    return self.validate()
```

在全部 10,000 张验证图像上取平均，这些指标与记录在 `trainer.history['val_loss'][-1]` 和 `trainer.history['val_acc'][-1]` 中的最终值一致。

```{.python .input #softmax-regression-scratch-prediction-accuracy}
trainer.evaluate(model, data)
```

我们的分类器把约 $83\%$ 的验证图像分对；传 `train=True` 则用完全相同的权重在全部 $60{,}000$ 张训练图像上评估：

```{.python .input #softmax-regression-scratch-the-training-run-2}
trainer.evaluate(model, data, train=True)
```

10 个 epoch 后，验证准确率稳定在 $83\%$ 附近（随机种子间波动 $\pm 1\%$），训练准确率在 $84\%$ 附近。那 $1\%$ 的微小泛化差距反映了线性分类器受限的容量：$7{,}850$ 个参数记不住 $60{,}000$ 张图像（:numref:`chap_classification_generalization`）。

### 被误分类的图像

为了看清模型*如何*犯错，取出第一个含 $256$ 张图像的验证小批量并数一数错误：

```{.python .input #softmax-regression-scratch-prediction-1}
X, y = next(iter(data.val_dataloader()))
preds = d2l.astype(d2l.argmax(model(X), axis=1), y.dtype)
wrong = preds != y
print(f'{int(d2l.reduce_sum(d2l.astype(wrong, d2l.int32)))} of {len(y)} wrong')
```

显示前八张被误分类的图像，把真实标签标在模型预测的上方（`true → pred`）：

```{.python .input #softmax-regression-scratch-prediction-2}
labels = [f'{true}\n→ {pred}' for true, pred in zip(
    data.text_labels(y[wrong]), data.text_labels(preds[wrong]))]
data.visualize([X[wrong], y[wrong]], labels=labels)
```


### 混淆矩阵

为了汇总全部 $10{,}000$ 张验证图像上的错误模式，我们统计 $10 \times 10$ 的*混淆矩阵*（confusion matrix）$\mathbf{N} \in \mathbb{R}^{q \times q}$，其中行索引预测类 $\hat{c}^{(m)} = \operatorname{argmax}_j o^{(m)}_j$、列索引真类 $y^{(m)}$：

$$N_{ij} = \sum_{m=1}^n \mathbf{1}\big(\hat{c}^{(m)} = i\big)\, \mathbf{1}\big(y^{(m)} = j\big).$$
:eqlabel:`eq_confusion-matrix`

（把真类放在列、预测类放在行，是为了在 :numref:`sec_environment-and-distribution-shift` 研究标签偏移时，按列归一化的条件概率能干净地相乘为 $\boldsymbol{\mu} = \mathbf{C}\mathbf{p}$。）用独热矩阵 $\mathbf{P}, \mathbf{Y} \in \{0, 1\}^{n \times q}$ 表示一个小批量的预测类与真类，乘积 $\mathbf{P}^\top\mathbf{Y}$ 用一次矩阵乘法就把全部 $100$ 个计数累加起来：

```{.python .input #softmax-regression-scratch-the-confusion-matrix-1}
def one_hot(y, q):
    """Rows of the q x q identity matrix, one per class index in y."""
    return d2l.astype(d2l.reshape(y, (-1, 1)) == d2l.arange(q, dtype=y.dtype),
                      d2l.float32)

N = d2l.zeros((10, 10))
for X, y in data.val_dataloader():
    P = one_hot(d2l.argmax(model(X), axis=1), 10)
    N += d2l.matmul(d2l.transpose(P), one_hot(y, 10))
int(d2l.reduce_sum(N))
```

10,000 张验证图像全部计入。由于原始计数依赖类别频率，我们把 $\mathbf{N}$ 的每列除以其列和，得 $C_{ij} = N_{ij} / \sum_{i'} N_{i'j}$，作为条件概率 $P(\hat{c} = i \mid y = j)$ 的经验估计。每一列显示真类 $j$ 的样本落在了哪里，对角线给出各类的识别率。我们用 `d2l.show_heatmaps` 把 $\mathbf{C}$ 渲染成热图。

```{.python .input #softmax-regression-scratch-prediction-confusion}
C = N / d2l.reduce_sum(N, 0, keepdims=True)  # Each column sums to 1
names = data.text_labels(range(10))
d2l.show_heatmaps(d2l.reshape(C, (1, 1, 10, 10)), xlabel='true class',
                  ylabel='predicted class', figsize=(4, 4), cmap='Blues',
                  xticklabels=names, yticklabels=names)
```

再打印五个最大的非对角元素，聚焦最常见的混淆：

```{.python .input #softmax-regression-scratch-the-confusion-matrix-2}
mistakes = d2l.numpy(N) * (1 - np.eye(10))  # Zero the diagonal
for k in np.argsort(mistakes, axis=None)[::-1][:5]:
    i, j = divmod(int(k), 10)
    print(f'{names[j]} taken for {names[i]}: {int(mistakes[i, j])}')
```


混淆矩阵印证了 :numref:`sec_fashion_mnist` 中目视检查的预言：长裤、包和鞋类约 $90\%$ 或更高地被正确识别，而五个最大的非对角混淆全部发生在四件相似的上装之间（T 恤、套头衫、外套、衬衫）——衬衫只有约一半或更低的识别率，因为它的轮廓正好落在另外三者的正中间。

### 学到的模板

由于每个 logit $o_j = \mathbf{w}_j^\top\mathbf{x} + b_j$ 是展平图像 $\mathbf{x}$ 与 $\mathbf{W}$ 第 $j$ 列的内积，把每个 784 元素的列 $\mathbf{w}_j$ 重塑回 $28 \times 28$，就能把整个分类器看作十张视觉*模板*（红 = 正权重，蓝 = 负权重）：

```{.python .input #softmax-regression-scratch-what-the-model-learned}
%%tab pytorch, tensorflow
W = d2l.numpy(model.W)
templates = W.T.reshape(10, 28, 28)  # Column j of W as an image
v = np.abs(templates).max()
d2l.show_images(templates, 2, 5, titles=names, cmap='RdBu_r', vmin=-v, vmax=v);
```

```{.python .input #softmax-regression-scratch-what-the-model-learned}
%%tab mxnet
W = d2l.numpy(model.W.data())
templates = W.T.reshape(10, 28, 28)  # Column j of W as an image
v = np.abs(templates).max()
d2l.show_images(templates, 2, 5, titles=names, cmap='RdBu_r', vmin=-v, vmax=v);
```

```{.python .input #softmax-regression-scratch-what-the-model-learned}
%%tab jax
W = d2l.numpy(model.W[...])
templates = W.T.reshape(10, 28, 28)  # Column j of W as an image
v = np.abs(templates).max()
d2l.show_images(templates, 2, 5, titles=names, cmap='RdBu_r', vmin=-v, vmax=v);
```


每个模板都是一件可辨认的服装幽灵剪影——注意裤腿之间惩罚连衣裙的蓝色负通道，以及四件上装几乎相同的躯干形状、只在衣领与衣袖附近有别。由于线性层对每个类别只能做一次固定的全局点积，衣领或纽扣之类的局部细节无法战胜整体轮廓的重叠；要突破约 $83\%$，需要非线性的隐藏层（:numref:`chap_perceptrons`）与空间卷积（:numref:`chap_cnn`）。

## 简洁实现
:label:`sec_softmax_concise`

现在来看深度学习框架如何简化 softmax 回归，并永久治愈我们朴素的 `softmax` 与带钳位的 `cross_entropy` 的溢出与下溢隐患。

### 定义模型

在 `SoftmaxRegression(d2l.Classifier)` 中，一个展平步骤与一个 $10$ 输出的内置全连接层计算 logits $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$（以 $\mathcal{N}(0, 0.01^2)$ 权重与零偏置初始化，与从零基线一致）。关键在于，**`forward` 直接返回原始 logits $\mathbf{O}$，不施加 softmax**：

```{.python .input #softmax-regression-concise-defining-the-model}
%%tab pytorch
class SoftmaxRegression(d2l.Classifier):  #@save
    """The softmax regression model."""
    def __init__(self, num_outputs, lr):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.Sequential(nn.Flatten(),
                                 nn.LazyLinear(num_outputs))

    def weight_init(self, module):
        # The Trainer calls this after the lazy layer has learned its shape
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=0.01)
            nn.init.zeros_(module.bias)

    def forward(self, X):
        return self.net(X)
```

```{.python .input #softmax-regression-concise-defining-the-model}
%%tab mxnet
class SoftmaxRegression(d2l.Classifier):  #@save
    """The softmax regression model."""
    def __init__(self, num_outputs, lr):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.Dense(num_outputs)
        self.net.initialize(init.Normal(sigma=0.01))

    def forward(self, X):
        return self.net(X)
```

```{.python .input #softmax-regression-concise-defining-the-model}
%%tab tensorflow
class SoftmaxRegression(d2l.Classifier):  #@save
    """The softmax regression model."""
    def __init__(self, num_outputs, lr):
        super().__init__()
        self.save_hyperparameters()
        self.net = tf.keras.models.Sequential()
        self.net.add(tf.keras.layers.Flatten())
        self.net.add(tf.keras.layers.Dense(
            num_outputs,
            kernel_initializer=tf.initializers.RandomNormal(stddev=0.01)))

    def forward(self, X):
        return self.net(X)
```

```{.python .input #softmax-regression-concise-defining-the-model}
%%tab jax
class SoftmaxRegression(d2l.Classifier):  #@save
    """The softmax regression model."""
    def __init__(self, num_outputs, lr, num_inputs=784, rngs=None):
        super().__init__()
        self.save_hyperparameters(ignore=['rngs'])
        rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
        self.net = nnx.Linear(num_inputs, num_outputs,
                              kernel_init=nnx.initializers.normal(0.01),
                              rngs=rngs)

    def forward(self, X):
        X = X.reshape((X.shape[0], -1))  # Flatten
        return self.net(X)
```


### 数值稳定的交叉熵损失
:label:`subsec_softmax-implementation-revisited`

为什么 `SoftmaxRegression.forward` 停在 logits 而不返回概率？回想在 `float32` 中先算 $\hat{\mathbf{y}} = \mathrm{softmax}(\mathbf{o})$、再取 $-\log \hat{y}_y$ 的两大浮点隐患：

1. **溢出：** $o > 88.7$ 时 $\exp(o)$ 溢出为 `inf`。从每个 logit 减去 $o_{\max} = \max_k o_k$ 能治溢出，因为每个平移后的指数 $o_k - o_{\max}$ 都 $\leq 0$。
2. **下溢：** 即便平移了 $o_{\max}$，任何 logit 比 $o_{\max}$ 低 $104$ 以上的类别（比如 $\mathbf{o} = (0, -200, 0)$ 中的第二个类，代码中的标签 1）都会使 $\exp(o_y - o_{\max})$ 下溢为精确的 `0.0`。取 $\log(0.0)$ 得 `-inf`（或用我们从零实现的 `1e-12` 钳位，把损失封顶在 $27.6$ 并**把梯度清零**，模型无法从自信的大错中学习）。

我们通过*完全不构造中间概率*来同时避免溢出与下溢。用 *LogSumExp 技巧*把对数与平移后的 softmax 在代数上合并，除法变成了减法：

$$l(y, \mathbf{o}) = \log \sum_{k=1}^q \exp(o_k) - o_y = o_{\max} + \log \sum_{k=1}^q \exp(o_k - o_{\max}) - o_y.$$
:eqlabel:`eq_softmax-concise-lse-loss`

由于每个平移后的指数 $o_k - o_{\max} \leq 0$ 且至少一个等于 $0$，对数内的和落在 $[1, q]$，其对数落在 $[0, \log q]$。溢出与 $\log 0$ 都不会发生，自动微分给出有限的梯度 $\mathrm{softmax}(\mathbf{o}) - \mathbf{y}$。

每个框架都提供这种融合的 log-sum-exp 交叉熵。我们把它一次性装在 `d2l.Classifier.loss` 上，让本书余下的每个分类器都继承它：

```{.python .input #softmax-regression-concise-softmax-revisited}
%%tab pytorch
@d2l.add_to_class(d2l.Classifier)  #@save
def loss(self, Y_hat, Y, averaged=True):
    Y_hat = d2l.reshape(Y_hat, (-1, Y_hat.shape[-1]))
    Y = d2l.reshape(Y, (-1,))
    return F.cross_entropy(
        Y_hat, Y, reduction='mean' if averaged else 'none')
```

```{.python .input #softmax-regression-concise-softmax-revisited}
%%tab mxnet
@d2l.add_to_class(d2l.Classifier)  #@save
def loss(self, Y_hat, Y, averaged=True):
    Y_hat = d2l.reshape(Y_hat, (-1, Y_hat.shape[-1]))
    Y = d2l.reshape(Y, (-1,))
    fn = gluon.loss.SoftmaxCrossEntropyLoss()
    l = fn(Y_hat, Y)
    return l.mean() if averaged else l
```

```{.python .input #softmax-regression-concise-softmax-revisited}
%%tab tensorflow
@d2l.add_to_class(d2l.Classifier)  #@save
def loss(self, Y_hat, Y, averaged=True):
    Y_hat = d2l.reshape(Y_hat, (-1, Y_hat.shape[-1]))
    Y = d2l.reshape(Y, (-1,))
    reduction = (tf.keras.losses.Reduction.SUM_OVER_BATCH_SIZE
                 if averaged else tf.keras.losses.Reduction.NONE)
    fn = tf.keras.losses.SparseCategoricalCrossentropy(
        from_logits=True, reduction=reduction)
    return fn(Y, Y_hat)
```

```{.python .input #softmax-regression-concise-softmax-revisited}
%%tab jax
@d2l.add_to_class(d2l.Classifier)  #@save
def loss(self, Y_hat, Y, averaged=True):
    Y_hat = d2l.reshape(Y_hat, (-1, Y_hat.shape[-1]))
    Y = d2l.reshape(Y, (-1,))
    fn = optax.softmax_cross_entropy_with_integer_labels
    return fn(Y_hat, Y).mean() if averaged else fn(Y_hat, Y)
```

在极端 logits `O = [[1000.0, 0.0, 0.0], [1000.0, 0.0, 0.0]]` 与真实标签 `y = [0, 1]` 上测试 `SoftmaxRegression.loss`，确认融合的 LogSumExp 实现返回精确的逐样本损失 `[0., 1000.]`，无溢出也无下溢：

```{.python .input #softmax-regression-concise-the-framework-loss}
O = d2l.tensor([[1000.0, 0.0, 0.0], [1000.0, 0.0, 0.0]])
y = d2l.tensor([0, 1])
SoftmaxRegression(num_outputs=3, lr=0.1).loss(O, y, averaged=False)
```


（当心一个经典陷阱：由于 `Classifier.loss` 期望原始 logits 并在内部施加 log-softmax，若不小心在 `forward` 末尾放了一个 softmax，就会对 softmax **作用两次**，把训练损失困在一个正的下限之上；见下方练习 :exref:`ex_softmax-double-softmax`。）

### 训练

用 `d2l.Trainer` 训练 `SoftmaxRegression` 只需四行代码，并以坚如磐石的数值稳定性复现我们约 $83\%$ 的验证准确率：

```{.python .input #softmax-regression-concise-training}
data = d2l.FashionMNIST(batch_size=256)
model = SoftmaxRegression(num_outputs=10, lr=0.1)
trainer = d2l.Trainer(max_epochs=10)
trainer.fit(model, data)
```


## 小结

从零实现 softmax 回归引出了可复用的 `Classifier` 基类：它在训练期间配对光滑的交叉熵优化、在验证期间配对离散的 $\operatorname{argmax}$ 准确率，十个 epoch 在 Fashion-MNIST 上达到约 $83\%$ 的验证准确率。累加独热乘积 $\mathbf{P}^\top\mathbf{Y}$ 得到 $10 \times 10$ 混淆矩阵，显示线性模型的错误集中在四件学到的 $28 \times 28$ 权重模板高度重叠的上装上。因为分开计算 `softmax` 与 `log` 在大正 logit 上溢出、在大负 logit 上下溢为 $\log 0$，我们的简洁实现让 `forward` 返回原始 logits，并计算带平移的 log-sum-exp 交叉熵 $o_{\max} + \log\sum_k \exp(o_k - o_{\max}) - o_y$，保证在任何 logit 量级下数值有限、梯度完好。

## 练习

1. [code] **从独热标签计算交叉熵。** 本节的 `cross_entropy` 用索引挑出正确类别的概率。请实现一个字面上遵循定义 $-\sum_j y_j \log \hat{y}_j$ 的替代版本：把 `y` 转成独热矩阵，再做逐行的内积。
    1. 把它作为 `SoftmaxRegressionScratch` 的 `loss`，确认训练结果不变。
    1. 在 $256$ 行、$q \in \{10, 10^3, 10^5\}$ 列的随机概率矩阵上为两个版本计时，并说明各自的内存占用如何随 $q$ 增长。
    1. 描述一种内积形式适用而索引形式不适用的场景。

1. **大词表。** 设 softmax 回归从维度 $d = 1024$ 的特征向量预测下一个词。词表有 $V = 10^6$ 个词，每个小批量 $n = 256$ 个样本。列出 `forward` 与 `cross_entropy` 中代价随 $V$ 增长的运算。计算矩阵乘法的乘加次数、`W` 的 float32 内存，以及 $n \times V$ 概率矩阵的 float32 内存，并把每个数字与本节的 Fashion-MNIST 模型比较。


1. [code] **模板与类别均值。** 模板就是小批量 SGD 用它见过的像素做出的东西。
    1. 以 `std=0` 重新训练 `SoftmaxRegressionScratch`，使每个权重从 0 出发、每个类别从相同的 logit 出发。解释为什么训练照样有效，并把准确率与模板与正文的比较。
    1. 证明从零权重出发走一步 SGD 后，$\mathbf{W}$ 的第 $j$ 列正比于第一个小批量上的 $\sum_i \big(y^{(i)}_j - \tfrac{1}{10}\big)\, \mathbf{x}^{(i)}$：类别 $j$ 的图像之和减去全部图像之和的十分之一。
    1. 计算训练集上每个类别的平均图像，与该类别训练后的模板比较——用眼睛，也用它们像素的相关系数。哪里一致？模板在哪里偏离均值？解释为什么一个只照抄类别均值的模板会让上装混淆得更厉害。


1. [code] **双重 softmax。** 本节的 `loss` 期望 logits。假设某模型的 `forward` 错误地在结尾放了 softmax。损失收到的便是概率向量 $\mathbf{p}$ 而非 logits，求值的是 $-\log \mathrm{softmax}(\mathbf{p})_y$。
    1. 求该损失在所有概率向量 $\mathbf{p}$ 与标签 $y$ 上能取到的最小值，表示为类别数 $q$ 的函数。对 $q = 10$ 求值。
    1. 使用本节前面定义的、不属于 `d2l` 包的从零版 `softmax`。子类化 `SoftmaxRegression`，让 `forward` 对 logits 施加这个 `softmax`。以 `lr=0.1`、`d2l.FashionMNIST(batch_size=256)` 与 `d2l.Trainer(max_epochs=10)` 训练。把它的训练损失与验证准确率同 `SoftmaxRegression` 比较，并把最终训练损失与上一小问的值联系起来。
   :exlabel:`ex_softmax-double-softmax`


1. [code] **稳定的 softplus。** 对 logits 为 $(x, 0)$ 的两类情形，损失的第一项是 $\log(1 + e^x)$，即 $x$ 的 *softplus*。
    1. 在 $[-5, 5]$ 上画出 $\log(1 + e^x)$ 与 $\max(x, 0)$。证明前者至多比后者大 $\log 2$（在 $x = 0$ 处），并用一句话解释为什么 log-sum-exp 被称为光滑最大值。
    1. 证明 $\log(1 + e^x) = \max(x, 0) + \log(1 + e^{-|x|})$。
    1. 在单精度下，对 $x \in \{-100, -20, -5, 0, 5, 20, 100\}$ 分别求值朴素表达式 `log(1 + exp(x))`、改写后的表达式，以及把 `log(1 + ...)` 换成 `log1p` 的改写式。与双精度参考值比较，并报告各版本在哪里溢出、在哪里丢失全部相对精度。
    1. 用自动微分计算朴素表达式在 $x = -20$ 处的导数。解释为什么导数是精确的而表达式的值不是，以及这对训练与"报告被自信分类样本的损失"意味着什么。


1. [code] **梯度存活了。** 对 logits $(0, -200, 0)$ 与真标签 1，平移后的 softmax 给类别 1 的概率在 float32 中下溢为 $0$，因此带钳位的从零损失 `cross_entropy(softmax(O - O_max), y)` 触及 `1e-12` 下限、对 logits 的梯度为零。把同样的 logits 与标签交给 `SoftmaxRegression` 的融合 `loss`，用自动微分计算对 logits 的梯度。与 :numref:`sec_softmax` 的 $\hat{\mathbf{y}} - \mathbf{y}$ 比较，并解释为什么融合损失能移动类别 1 的 logit 而带钳位的从零损失不能。

1. **数字格式。** 半精度格式用 16 位存储一个数：FP16 有 5 位指数与 10 位尾数，BFLOAT16 有 8 位与 7 位，FP32 有 8 位与 23 位。对每种格式求出 $\exp(o)$ 不溢出的最大 logit $o$。然后解释为什么 logits 达到 20 的网络可以在 BFLOAT16 下训练，而在 FP16 下不行——除非其 softmax 用 FP32 计算。最后考虑 :eqref:`eq_softmax-concise-lse-loss` 中 $q = 10^5$ 个类别的平移和（每项至多为 1）在 FP16 中累加：一旦滚动和超过 2,048 会出什么问题？10 位尾数与此有何关系？

:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/52)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/53)
:end_tab:

:begin_tab:`tensorflow`
[Discussions](https://d2l.discourse.group/t/260)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/17983)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §3.3]{.kicker}

Softmax 回归的实现：从零到 LogSumExp<br>**逐行 softmax · float32 溢出与下溢 · `Classifier` 基类 · 混淆矩阵 · 模板 · 融合的 LogSumExp 损失**
:::
:::

::: {.slide title="为什么朴素的 softmax 与交叉熵在 float32 中会崩坏"}
[数值与系统层面的动机]{.kicker}

::: {.cols .vc}
::: {.col}
在 Fashion-MNIST（$d = 784$、$q = 10$、$7{,}850$ 个参数）上构建 softmax 回归，需要先解决两个眼前的问题：

- **Float32 溢出与下溢：** `float32` 在 $\exp(88.7) \approx 3.4 \times 10^{38}$ 之上溢出为 `inf`（$\infty / \infty = \texttt{NaN}$），在 $\exp(-104)$ 之下下溢为 $0.0$（$-\log 0 = +\infty$）。
- **双指标的模型抽象：** 每个分类器在反向传播时优化光滑的交叉熵，同时在大小可变的验证小批量上记录离散的 $\operatorname{argmax}$ 准确率。
:::

::: {.col .fig .big}
@fig:ch03-cls-fp32-hazards
:::
:::
:::

::: {.slide title="经广播实现的逐行 softmax"}
[从零实现 softmax]{.kicker}

::: {.cols .vc}
::: {.col}
给定小批量的 logits $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b} \in \mathbb{R}^{n \times q}$，softmax 独立归一化每一行：

$$\mathrm{softmax}(\mathbf{O})_{ij} = \frac{\exp(O_{ij})}{\sum_{k=1}^q \exp(O_{ik})}$$

@softmax-regression-scratch-the-softmax-2

- **保留被约简的轴（`keepdims=True`）：** 保持 `(n, 1)` 的形状，使除法把每行的行和广播到全部 $q$ 列。
:::

::: {.col .fig}
@fig:ch03-cls-rowwise-broadcast
:::
:::
:::

::: {.slide title="在测试 logits 上验证逐行 softmax"}
[健全性检查]{.kicker}

在 §{sec_softmax} 的猫/鸡/狗 logits $(1.0, 2.2, 0.3)$ 与一行三个相同零上测试 `softmax`，确认逐行归一化：

@softmax-regression-scratch-the-softmax-3

- **预期输出：** 第一行复现 $(0.21, 0.69, 0.10)$，第二行给出均匀分布 $(1/3, 1/3, 1/3)$，且每个行和都等于 $1.0$。
:::

::: {.slide title="减去行最大值以防溢出"}
[溢出保护]{.kicker}

::: {.cols .vc}
::: {.col}
减去行最大值 $o_{\max} = \max_k o_k$，保证每个平移后的 logit $o_j - o_{\max} \le 0$（最大者为 $0$）：

@softmax-regression-scratch-the-softmax-overflow

- **为什么单靠平移对损失还不够：** 减去 $o_{\max}$ 治好了 `exp` 溢出；但若 $o_y - o_{\max} < -104$，$\exp(o_y - o_{\max})$ 仍会下溢为 $0.0$，令 $-\log \hat{y}_y = +\infty$。
:::

::: {.col .fig}
@fig:ch03-cls-max-shift-range
:::
:::
:::

::: {.slide title="一个 logit 向量的两个分支：损失 vs. 准确率"}
[训练 vs. 评估指标]{.kicker}

训练与评估消费完全相同的 logit 矩阵 $\mathbf{O} \in \mathbb{R}^{n \times q}$，但走不同的分支：

::: {.cols .vc}
::: {.col}
- **训练分支（上）：** 把 logits 送过 softmax，计算光滑可微的交叉熵损失 $l(\mathbf{y}, \hat{\mathbf{y}})$。
- **评估分支（下）：** 直接取 $\operatorname{argmax}_j o_j$ 计算离散的**准确率**：
  $$\mathrm{accuracy} = \frac{1}{n}\sum_{i=1}^n \mathbf{1}\!\Big(\operatorname*{argmax}_j o^{(i)}_j = y^{(i)}\Big)$$
- **为何两者都跟踪？** 若模型对少数几个难的验证样本变得过度自信，验证损失可能在验证准确率仍在改善时就已上涨。
:::

::: {.col .fig}
![](../img/mdl-clf-loss-accuracy.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="Classifier 基类与向量化准确率"}
[可复用的面向对象抽象]{.kicker}

::: {.cols .vc}
::: {.col}
我们把双指标验证打包进 `Classifier(d2l.Module)`——本书每个分类网络的基类：

@classification-the-classifier-class-1

@classification-accuracy-1

- **类型安全的比较：** `accuracy` 把批轴展平为 `(-1, q)`，把 `argmax(axis=1)` 转成 `Y.dtype`，再对指示张量取均值。
:::

::: {.col .fig}
@fig:ch03-cls-classifier-arch
:::
:::
:::

::: {.slide title="Module 上的默认小批量 SGD 优化器"}
[优化器配置]{.kicker}

几乎每个基线模型都用学习率 `self.lr` 的小批量随机梯度下降训练，因此我们把默认的 `configure_optimizers` 方法直接挂在 `d2l.Module` 上：

@classification-the-classifier-class-2

- **自动的参数发现：** 框架优化器自动收集模型注册的全部可学习参数。
:::

::: {.slide title="注册从零参数与前向计算"}
[7,850 个可学习参数]{.kicker}

展平 $28 \times 28$ 的 Fashion-MNIST 图像得到 $q = 10$ 个服装类别、$d = 784$ 个特征（$\mathbf{W} \in \mathbb{R}^{784 \times 10}$ 来自 $\mathcal{N}(0, 0.01^2)$，$\mathbf{b} = \mathbf{0} \in \mathbb{R}^{10}$）：

@softmax-regression-scratch-the-model-1

@softmax-regression-scratch-the-model-2
:::

::: {.slide title="参数形状与初始损失检查"}
[7,850 个可学习参数]{.kicker}

::: {.cols .vc}
::: {.col}
- **参数量：** $784 \times 10$ 个权重加 $10$ 个偏置，共 $7{,}850$ 个可学习参数。
- **初始损失健全性检查：** $\mathbf{W} \approx \mathbf{0}$ 时 $\hat{y}_j \approx 0.1$，初始交叉熵接近 $-\log(0.1) = \log 10 \approx 2.30\text{ nats}$。
:::

::: {.col .fig}
@fig:ch03-cls-scratch-params
:::
:::
:::

::: {.slide title="整数索引的向量化交叉熵"}
[O(n) 索引 vs. O(nq) 独热乘积]{.kicker}

不用 $n \times q$ 的独热矩阵，一次 $O(n)$ 的整数索引直接取出每行的 $\hat{Y}_{i, y_i}$：

@softmax-regression-scratch-the-cross-entropy-loss-1

@softmax-regression-scratch-the-cross-entropy-loss-2
:::

::: {.slide title="gather vs. 独热，以及钳位的盲点"}
[O(n) 索引 vs. O(nq) 独热乘积]{.kicker}

::: {.cols .vc}
::: {.col}
- **线性代价：** gather 只碰 $n$ 个元素，独热乘积则要乘全部 $nq$ 个元素——几乎全为零。
- **为什么 `1e-12` 钳位只是权宜：** 只要 $\max(\hat{y}_y, 10^{-12})$ 触发，导数便为**零**，在最严重的错误上杀死了梯度。
:::

::: {.col .fig}
@fig:ch03-cls-gather-vs-onehot
:::
:::
:::

::: {.slide title="从零训练 softmax 回归"}
[10 个 epoch 的小批量 SGD]{.kicker}

以小批量 $n = 256$、学习率 $\eta = 0.1$ 在 Fashion-MNIST 上训练 `SoftmaxRegressionScratch` 共 $10$ 个 epoch：

::: {.cols .vc}
::: {.col}
- **快速收敛：** 验证准确率第 1 个 epoch 就爬过 $75\%$，第 $10$ 个 epoch 稳定在 $83\%$ 附近；验证交叉熵损失从 $\approx 2.30$ 降到 $\approx 0.50$（训练损失约 $\approx 0.46$）。
- **在完整切分上评估：** 在全部 $10{,}000$ 张验证图像与 $60{,}000$ 张训练图像上评估，显示约 $1\%$ 的微小泛化差距：

@!softmax-regression-scratch-prediction-accuracy

@!softmax-regression-scratch-the-training-run-2
:::

::: {.col .fig}
@!softmax-regression-scratch-training
:::
:::
:::

::: {.slide title="检视被误分类的单件服装"}
[定性的错误分析]{.kicker}

第一个含 $256$ 张图像的验证小批量中，约有 $35$ 到 $40$ 件服装被误分类。画出前八个错误（`true → predicted`）揭示出清晰的视觉模式：

@!softmax-regression-scratch-prediction-1

@!softmax-regression-scratch-prediction-2

- **轮廓混淆：** 几乎每个错误都发生在两件上装（衬衫、套头衫、外套、T 恤）或两件鞋类之间——它们共享相似的全局像素轮廓。
:::

::: {.slide title="累加 10 × 10 混淆矩阵"}
[定量的错误分解]{.kicker}

::: {.cols .vc}
::: {.col}
独热矩阵 $\mathbf{P}, \mathbf{Y} \in \{0, 1\}^{n \times 10}$ 经 $\mathbf{N} \mathrel{+}= \mathbf{P}^\top\mathbf{Y}$ 统计全部预测：

@-softmax-regression-scratch-the-confusion-matrix-1

@!softmax-regression-scratch-the-confusion-matrix-2

- **列 = 真类：** 按列归一化得 $C_{ij} = P(\hat{c} = i \mid y = j)$。
:::

::: {.col .fig}
@fig:ch03-cls-confusion-accum
:::
:::
:::

::: {.slide title="可视化按列归一化的混淆矩阵"}
[线性模型在哪里挣扎]{.kicker}

把 $C_{ij} = N_{ij} / \sum_{i'} N_{i'j}$ 画成 $10 \times 10$ 热图，精确显示每个真实服装类别落在了哪里：

::: {.cols .vc}
::: {.col}
- **高准确率类别（$\ge 90\%$）：** 长裤（`1`）、包（`8`）、凉鞋（`5`）、运动鞋（`7`）、短靴（`9`）轮廓分明，对角线格子明亮。
- **上装瓶颈：** 五个最大的非对角混淆全部发生在 **T 恤（`0`）、套头衫（`2`）、外套（`4`）、衬衫（`6`）**之间。
- **衬衫只有约一半或更低的识别率：** 它方正的躯干与全部三个对手上装都重叠。
:::

::: {.col .fig}
@!softmax-regression-scratch-prediction-confusion
:::
:::
:::

::: {.slide title="把 W 的列可视化成模板"}
[线性分类器学到了什么]{.kicker}

由于 $o_j = \mathbf{w}_j^\top\mathbf{x} + b_j$ 是图像 $\mathbf{x}$ 与 $\mathbf{W}$ 第 $j$ 列的内积，把每个 784 元素的列 $\mathbf{w}_j$ 重塑为 $28 \times 28$，便显露出十张空间**模板**（红 $> 0$，蓝 $< 0$）：

@!softmax-regression-scratch-what-the-model-learned

::: {.d2l-note}
**全局模板匹配：** 注意裤腿之间惩罚连衣裙的蓝色负通道，以及四件上装几乎相同的红色躯干团块。由于线性层对每个类别只做*一次全局点积*，局部的衣领或纽扣细节无法战胜整体轮廓的重叠。
:::
:::

::: {.slide title="简洁模型：返回原始 logits"}
[简洁的框架实现]{.kicker}

在 `SoftmaxRegression(d2l.Classifier)` 中，一个展平层与单个内置线性层取代了手动的参数管理：

@softmax-regression-concise-defining-the-model
:::

::: {.slide title="为什么 forward 停在 logits"}
[简洁的框架实现]{.kicker}

::: {.cols .vc}
::: {.col}
- **关键不变量——`forward` 返回原始 logits $\mathbf{O}$：** `Classifier.accuracy`（$\operatorname{argmax}_j O_{ij}$）与融合的交叉熵都直接消费未归一化的 logits。若在 `forward` 里放 softmax，就会**双重** softmax。
:::

::: {.col .fig}
@fig:ch03-cls-raw-logits-contract
:::
:::
:::

::: {.slide title="LogSumExp 技巧：融合 softmax 与对数"}
[同时消除溢出与下溢]{.kicker}

::: {.cols .vc}
::: {.col}
在 log 空间中代数地融合 $\mathrm{softmax}(\mathbf{o})_y$ 与 $-\log(\cdot)$，并平移 $o_{\max} = \max_k o_k$：

$$l(y, \mathbf{o}) = o_{\max} + \log \sum_{k=1}^q \exp(o_k - o_{\max}) - o_y$$

- **溢出不可能：** 每个 $o_k - o_{\max} \le 0$，故 $\exp(o_k - o_{\max}) \in (0, 1]$。
- **下溢 $\log(0)$ 不可能：** 在 $k = \operatorname{argmax} o_k$ 处 $\exp(0) = 1$，把和困在 $[1, q]$、其对数困在 $[0, \log q]$，并给出精确梯度 $\mathrm{softmax}(\mathbf{o}) - \mathbf{y}$。
:::

::: {.col .fig}
@fig:ch03-cls-logsumexp-fusion
:::
:::
:::

::: {.slide title="在 Classifier 上安装融合的交叉熵"}
[框架的 logit 损失]{.kicker}

把框架融合的 LogSumExp 交叉熵装在 `d2l.Classifier.loss` 上，并在极端 logits $(1000, 0, 0)$ 上测试：

@softmax-regression-concise-softmax-revisited

@softmax-regression-concise-the-framework-loss
:::

::: {.slide title="Fashion-MNIST 上的简洁训练运行"}
[端到端验证]{.kicker}

用 `d2l.Trainer` 训练 `SoftmaxRegression` 只需四行代码，并在全部 logit 量级上以完全的数值稳定性复现约 $83\%$ 的验证准确率：

::: {.cols .vc}
::: {.col}
- **完全相同的数学轨迹：** 由于权重从 $\mathcal{N}(0, 0.01^2)$ 出发、偏置从 $0$ 出发，简洁模型与 `SoftmaxRegressionScratch` 走出完全相同的优化动力学。
- **第 §{num:chap_perceptrons}–§{num:chap_rnn} 章的地基：** 把 `self.net` 里的单个线性层换成多层感知机或卷积网络，`Classifier`、`loss`、`Trainer` 零改动。
:::

::: {.col .fig}
@!softmax-regression-concise-training
:::
:::
:::

::: {.slide title="概念自查：下溢、双重 softmax 与缩放"}
[概念自查]{.kicker}

检验你对数值稳定性与实现陷阱的理解：

1. **极端负的 logits：** 在 `float32` 中，我们未平移的从零版 `softmax` 对 $\mathbf{o} = (-1000, -1000, -1000)$ 返回什么？平移后的公式呢？
2. **双重 softmax bug：** 设开发者不小心在 `forward` 末尾放了 `softmax`，再把输出交给框架的交叉熵损失。$q = 10$ 个类别时，即便模型预测确定性的独热向量 $\mathbf{p} = (1, 0, \ldots, 0)$，它能达到的最低损失是多少？
3. **词表缩放：** 在隐藏维度 $d = 1024$、批量 $n = 256$、词表 $q = 10^6$ 的语言模型中，输出权重矩阵 $\mathbf{W} \in \mathbb{R}^{d \times q}$ 与 logit 矩阵 $\mathbf{O} \in \mathbb{R}^{n \times q}$ 各占多少 float32 内存？

::: {.d2l-note .fragment .fade-up}
**答案：** **(1)** 未平移：三个位置都是 $\exp(-1000) = 0.0$，得 $0.0 / 0.0 = \texttt{NaN}$；按 $o_{\max} = -1000$ 平移：$\mathrm{softmax}(0, 0, 0) = (1/3, 1/3, 1/3)$。**(2)** 把 $\mathbf{p} = (1, 0, \ldots, 0)$ 代入 $-\log\mathrm{softmax}(\mathbf{p})_1$ 得 $-\log(e^1 / (e^1 + 9e^0)) = \log(e + 9) - 1 \approx 1.46\text{ nats}$，训练损失被困在 $1.46$ 之上。**(3)** $\mathbf{W}$ 占 $1024 \times 10^6 \times 4\text{ B} \approx 4.10\text{ GB}$，单批 logits $\mathbf{O}$ 占 $256 \times 10^6 \times 4\text{ B} \approx 1.02\text{ GB}$。
:::
:::

::: {.slide title="小结：从零实现 vs. 简洁实现的 softmax 回归"}
[本节小结]{.kicker}

| 组件 | 从零实现 | 简洁框架实现 |
|:--|:--|:--|
| **参数** | 手动 $\mathbf{W} \in \mathbb{R}^{784\times 10},\; \mathbf{b} \in \mathbb{R}^{10}$（$7{,}850$ 个） | 带 $10$ 个输出的内置线性层 |
| **前向输出** | 概率矩阵 $\hat{\mathbf{Y}} = \mathrm{softmax}(\mathbf{X}\mathbf{W}+\mathbf{b})$ | 原始 logit 矩阵 $\mathbf{O} = \mathbf{X}\mathbf{W}+\mathbf{b}$（无 softmax） |
| **交叉熵损失** | $-\log \max(\hat{Y}_{i, y_i}, 10^{-12})$（带钳位的索引） | 融合 LogSumExp：$o_{\max} + \log\sum_k \exp(o_k - o_{\max}) - o_y$ |
| **数值稳定性** | $o > 88.7$ 溢出；下溢时钳位清零梯度 | 免疫溢出与下溢；精确梯度 $\mathrm{softmax}(\mathbf{o}) - \mathbf{y}$ |
| **`Classifier` 基类** | 记录验证 `'loss'` 与 `'acc'`；默认 SGD 优化器 | 全书所有分类器原样继承 |
| **诊断（$83\%$ 验证）** | $10\times 10$ 混淆矩阵 $\mathbf{N} = \sum \mathbf{P}^\top\mathbf{Y}$ 与 $28\times 28$ 模板 | 混淆集中在 $4$ 件相互重叠的上装之间 |
:::
