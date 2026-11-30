```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 深度学习中的泛化
:label:`sec_generalization_deep`

在 :numref:`sec_generalization_basics` 中，一个 $20$ 个参数的 19 次多项式插值了 $20$ 个带噪数据点，并在测试数据上彻底失控。按那种经典直觉，我们在 :numref:`sec_mlp-implementation` 中有 $203{,}530$ 个参数、只有 $60{,}000$ 张训练图像（每张图像摊 $3.4$ 个参数）的 Fashion-MNIST MLP 本应严重过拟合——尤其当训练到插值每一张训练图像为止。可它却达到了约 $87\%$ 的未见图像准确率。而且如下文所示，同一架构只给 $1{,}000$ 张训练图像、被训练到 $100\%$ 训练准确率后，仍能正确分类约 $80\%$ 的未见图像。

理解严重过参数化的网络为何能泛化，是现代机器学习的核心未解问题之一。本节把受控实验与可解模型上的精确结果结合起来，揭开谜题的四块关键拼图：

1. **随机标签的记忆：** 标准的 MLP 在完全随机的标签上轻松达到 $100\%$ 训练准确率 :cite:`zhang2021understanding`，证明经典的免分布容量界（如 VC 维）无法解释它们在真实标签上的泛化。
2. **双下降：** 把模型宽度扫过插值阈值 $h = n$，会在 $h = n$ 处（特征矩阵近奇异）看到测试误差的尖峰，随后随额外参数允许更小范数的插值器而出现*第二次下降* :cite:`Belkin.Hsu.Ma.ea.2019`。
3. **梯度下降的隐性偏置：** 在无穷多零损失解之中，梯度下降在平方损失下自动选出最小范数的插值器，在逻辑损失下选出最大间隔的分离器 :cite:`Soudry.Hoffer.Nacson.ea.2018`。
4. **先学干净样本与早停：** 在带噪数据集上，梯度下降远在记忆被污染的标签之前就拟合了干净的结构化模式 :cite:`Arpit.Jastrzebski.Ballas.ea.2017`，使*早停*（early stopping）成为有力的正则化器。

```{.python .input #generalization-deep-fitting-random-labels-1}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #generalization-deep-fitting-random-labels-1}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #generalization-deep-fitting-random-labels-1}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #generalization-deep-fitting-random-labels-1}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 记忆与容量

### 随机标签
:label:`subsec_random_labels`

跟随 :citet:`zhang2021understanding` 检验纯粹的记忆容量：抽取 $2{,}000$ 张 Fashion-MNIST 训练图像（$1{,}000$ 张训练、$1{,}000$ 张验证）与 $2{,}000$ 张测试图像，定义 `ArrayData` 与 `Tracker` 辅助类以及一个 He 初始化的 256 单元 `MLP`，分别训练 200 个 epoch——一次用真实标签（`fraction=0`），一次用完全随机的标签（`fraction=1`）：

```{.python .input #generalization-deep-fitting-random-labels-2}
data = d2l.FashionMNIST(batch_size=2000)
X, y = next(iter(data.train_dataloader()))          # 2,000 random images
X_test, y_test = next(iter(data.val_dataloader()))  # the first 2,000
X, y, X_test, y_test = (d2l.numpy(a) for a in (X, y, X_test, y_test))
X, X_test = X.reshape(2000, -1), X_test.reshape(2000, -1)
X_train, y_train, X_val, y_val = X[:1000], y[:1000], X[1000:], y[1000:]
```

两个轻量辅助类为后续实验铺路：`ArrayData` 把 NumPy 数组包装成打乱的小批量，`Tracker` 子类化 `Trainer`，逐 epoch 记录一组任意命名的数据集上的准确率。

```{.python .input #generalization-deep-fitting-random-labels-3}
class ArrayData(d2l.DataModule):  #@save
    """Minibatches of the arrays X and y; training batches are shuffled."""
    def __init__(self, X, y, batch_size=64):
        super().__init__()
        self.save_hyperparameters()

    def get_dataloader(self, train):
        return self.get_tensorloader(
            (d2l.tensor(self.X), d2l.tensor(self.y)), train)

class Tracker(d2l.Trainer):  #@save
    """A Trainer that records the accuracy on named datasets every epoch."""
    def __init__(self, max_epochs, datasets):
        super().__init__(max_epochs, num_gpus=1)
        self.datasets = datasets
        self.accuracy = {name: [] for name in datasets}
        self.board.display = False  # We plot the accuracies ourselves

    def validate(self):
        for name, dataset in self.datasets.items():
            self.val_dataloader = dataset.val_dataloader()
            self.accuracy[name].append(super().validate()['acc'])
        return {}
```

我们的模型就是 :numref:`sec_mlp-implementation` 中同一个 256 单元 ReLU MLP，只是把 `std=0.01` 换成 He 初始化（:numref:`subsec_he_init`），让训练从第 1 个 epoch 起步（偏置为零、输入预先展平）。

```{.python .input #generalization-deep-fitting-random-labels-4}
%%tab mxnet
class MLP(d2l.Classifier):
    def __init__(self, num_hiddens, lr):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.Sequential()
        self.net.add(nn.Dense(num_hiddens, activation='relu'), nn.Dense(10))
        # Normal weights with variance 2 / fan_in; biases stay zero
        self.net.initialize(init.Xavier(rnd_type='gaussian', factor_type='in',
                                        magnitude=2))
```

```{.python .input #generalization-deep-fitting-random-labels-4}
%%tab pytorch
class MLP(d2l.Classifier):
    def __init__(self, num_hiddens, lr):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.Sequential(nn.LazyLinear(num_hiddens), nn.ReLU(),
                                 nn.LazyLinear(10))

    def weight_init(self, module):
        if isinstance(module, nn.Linear):
            nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
            nn.init.zeros_(module.bias)
```

```{.python .input #generalization-deep-fitting-random-labels-4}
%%tab tensorflow
class MLP(d2l.Classifier):
    def __init__(self, num_hiddens, lr):
        super().__init__()
        self.save_hyperparameters()
        # One initializer per layer: an unseeded Keras initializer returns
        # the same values on every call
        he = lambda: tf.keras.initializers.VarianceScaling(
            2.0, 'fan_in', 'untruncated_normal')
        self.net = tf.keras.models.Sequential([
            tf.keras.layers.Dense(num_hiddens, activation='relu',
                                  kernel_initializer=he()),
            tf.keras.layers.Dense(10, kernel_initializer=he())])
```

```{.python .input #generalization-deep-fitting-random-labels-4}
%%tab jax
class MLP(d2l.Classifier):
    def __init__(self, num_hiddens, lr, num_inputs=784, rngs=None):
        super().__init__()
        self.save_hyperparameters(ignore=['rngs'])
        rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
        he = nnx.initializers.variance_scaling(2.0, 'fan_in', 'normal')
        self.net = nnx.Sequential(
            nnx.Linear(num_inputs, num_hiddens, kernel_init=he, rngs=rngs),
            nnx.relu,
            nnx.Linear(num_hiddens, 10, kernel_init=he, rngs=rngs))
```

现在定义 `corrupt(y, fraction, rng)`：以概率 `fraction` 把每个训练标签替换成 $\{0, \ldots, 9\}$ 中的均匀随机类别；分别以 `fraction = 0`（真实标签）与 `fraction = 1`（纯随机标签）训练 `MLP(num_hiddens=256, lr=0.1)` 共 $200$ 个 epoch，并画出训练与测试准确率轨迹：

```{.python .input #generalization-deep-fitting-random-labels-5}
def corrupt(y, fraction, rng):  #@save
    """Replace each label, with probability fraction, by a random class."""
    redraw = rng.random(len(y)) < fraction
    y = y.copy()
    y[redraw] = rng.integers(0, 10, redraw.sum())
    return y

rng = np.random.default_rng()
curves = []
for fraction in (0, 1):
    labels = corrupt(y_train, fraction, rng)
    trainer = Tracker(max_epochs=200, datasets={
        'train': ArrayData(X_train, labels, 1000),
        'test': ArrayData(X_test, y_test, 1000)})
    trainer.fit(MLP(num_hiddens=256, lr=0.1), ArrayData(X_train, labels))
    curves += [trainer.accuracy['train'], trainer.accuracy['test']]
d2l.plot(list(range(1, 201)), curves, 'epoch', 'accuracy',
         fmts=('C0-', 'C1-', 'C0--', 'C1--'), figsize=(5, 3))
d2l.plt.legend(['train, true labels', 'test, true labels',
                'train, random labels', 'test, random labels'],
               loc='center right', bbox_to_anchor=(1, 0.4));
```


看两次运行各证明了什么：

- 在**真实标签**上，训练准确率在 60–90 个 epoch 内达到 $100\%$，而测试准确率停在 $80\%$ 以上（即便只有 $1{,}000$ 张训练图像）。
- 在**完全随机的标签**上，完全相同的架构与优化器依然达到 $100\%$ 训练准确率（略慢，约 $120$–$150$ 个 epoch），而测试准确率停在 $10\%$ 的随机水平。

### 容量界与归纳偏置的极限

我们的 MLP 在真实总体误差 $\epsilon(f) = 0.90$ 的随机标签上取得零训练误差（$\epsilon_{\mathcal{S}}(f) = 0$），因此*任何*只依赖假设类 $\mathcal{F}$ 的免分布界 $\epsilon(f) \leq \epsilon_{\mathcal{S}}(f) + B(\mathcal{F}, n, \delta)$ 都必须满足 $B(\mathcal{F}, n, \delta) \geq 0.90$，从而在真实标签上同样空洞（练习 :exref:`ex_generalization-deep-complexity`）。

由*没有免费午餐定理*（no free lunch theorem）:cite:`Wolpert.1996`，没有任何学习器能在所有分布上泛化；泛化取决于学习器的*归纳偏置*——在无穷多个插值函数中它更偏好哪一个——是否匹配真实数据的结构。正如 1-最近邻分类器插值 $100\%$ 的训练数据，却在邻近输入共享标签时泛化良好 :cite:`Cover.Hart.1967`。

## 双下降
:label:`subsec_double_descent`

### 插值阈值与条件数

把模型宽度 $h$ 恰好增大到越过样本量 $n$ 会发生什么？让我们测试一个可解的*随机特征*模型 :cite:`Rahimi.Recht.2007`：在 $n = 1{,}000$ 张中心化的训练图像上冻结一个 He 初始化的第一层 $\mathbf{W}^{(1)} \in \mathbb{R}^{784 \times 10000}$，预计算 $10{,}000$ 个随机 ReLU 特征 `H` 与 `H_test`，把标签编码成独热矩阵 `Y`，并定义 `error(H, W2, y)`：

```{.python .input #generalization-deep-beyond-the-interpolation-threshold-1}
W1 = rng.normal(0, np.sqrt(2 / 784), (784, 10000))  # He-initialized, frozen
mean = X_train.mean(axis=0)                         # The mean training image
H = np.maximum((X_train - mean) @ W1, 0)
H_test = np.maximum((X_test - mean) @ W1, 0)
Y = np.eye(10)[y_train]                             # One-hot labels

def error(H, W2, y):
    """Fraction of examples whose largest output is not their label."""
    return (np.argmax(H @ W2, axis=1) != y).mean()
```

把隐藏宽度 `h` 从 $50$ 到 $10{,}000$ 扫过 15 个值，在前 `h` 个特征列 `H[:, :h]` 上用最小范数最小二乘（`np.linalg.lstsq`）拟合输出权重 $\mathbf{W}^{(2)} \in \mathbb{R}^{h \times 10}$，同时记录最小奇异值 `s_min[h]` 与 Frobenius 范数 `norm[h]`：

```{.python .input #generalization-deep-beyond-the-interpolation-threshold-2}
widths = [50, 100, 200, 400, 600, 800, 900, 1000, 1100, 1200, 1500, 2000,
          3000, 5000, 10000]
train_err, test_err, s_min, norm = [], [], {}, {}
for h in widths:
    W2, _, _, s = np.linalg.lstsq(H[:, :h], Y, rcond=None)
    train_err.append(error(H[:, :h], W2, y_train))
    test_err.append(error(H_test[:, :h], W2, y_test))
    s_min[h], norm[h] = s.min(), np.linalg.norm(W2)
d2l.plot([widths, widths, [1000, 1000]], [train_err, test_err, [0, 1]],
         'hidden units h', 'error', legend=['train', 'test', 'h = n'],
         xscale='log', fmts=('C0-', 'C1-', 'k:'), figsize=(5, 3))
```


这就是著名的*双下降*（double descent）曲线 :cite:`Belkin.Hsu.Ma.ea.2019`：

1. **经典 U 形曲线（$h < n$）：** 测试误差从 $h = 50$ 处的约 $30\%$ 降到 $h = 200$ 附近的约 $23\%$，随后在*插值阈值*（interpolation threshold）$h = n = 1{,}000$ 处蹿升到约 $90\%$。
2. **第二次下降（$h > n$）：** 当 $h$ 从 $n = 1{,}000$ 长到 $10{,}000$，每个模型都插值了训练集，而测试误差又骤降回约 $20\%$，胜过最好的欠参数化模型。

为什么测试误差在 $h = n$ 处如此剧烈地飙升，又在 $h \gg n$ 时痊愈？检视 $\mathbf{H}_{:, :h}$ 的最小奇异值 $s_{\min}$ 与 Frobenius 范数 $\|\mathbf{W}^{(2)}\|_{\textrm{F}}$：

```{.python .input #generalization-deep-conditioning-at-the-threshold-1}
for h in (200, 900, 1000, 1100, 10000):
    print(f'h = {h:5d}: smallest singular value {s_min[h]:.1e}, '
          f'norm of W2 {norm[h]:6.1f}')
```


在 $h = n = 1{,}000$ 处，$\mathbf{H}$ 是一个 $1000 \times 1000$ 的方阵、最小奇异值 $s_{\min}$ 极小，于是唯一精确的逆 $\mathbf{H}^{-1}\mathbf{Y}$ 把标签噪声除以 $s_{\min}$，$\|\mathbf{W}^{(2)}\|_{\textrm{F}}$ 爆炸到数百以上。对 $h \gg n$，多出的列打开了一个 $(h - n)$ 维的精确插值子空间，让*最小范数*解得以避开病态方向，把 $\|\mathbf{W}^{(2)}\|_{\textrm{F}}$ 一路缩到约 $2$。事实上，固定 $h = 1{,}000$，把训练集从 $n = 500$ 翻倍到 $n = 1{,}000$，无正则的拟合正好落在 $h = n$ 的悬崖上，把测试误差从约 $30\%$ 推高到 $85\text{--}90\%$：

```{.python .input #generalization-deep-conditioning-at-the-threshold-2}
for n in (500, 1000):
    W2 = np.linalg.lstsq(H[:n, :1000], Y[:n], rcond=None)[0]
    test_error = error(H_test[:, :1000], W2, y_test)
    print(f'{n} training images: test error {test_error:.2f}')
```


## 梯度下降的隐性偏置
:label:`subsec_implicit_regularization`

上面第二次下降依赖 `lstsq` 在无穷多零损失解中挑出*最小范数*的插值器。值得玩味的是，梯度下降恰好内置了这种偏好——一种*隐性偏置*（implicit bias，或*隐式正则化*（implicit regularization）），即便没有任何显式的惩罚项也在起作用。

### 平方损失下的最小范数插值

对过参数化的线性方程组 $\mathbf{H}\mathbf{w} = \mathbf{y}$（$h > n$，行满秩），唯一的最小范数插值器是 $\mathbf{w}^\star = \mathbf{H}^\top(\mathbf{H}\mathbf{H}^\top)^{-1}\mathbf{y}$。

**命题.** 对 $L(\mathbf{w}) = \frac{1}{2}\|\mathbf{H}\mathbf{w} - \mathbf{y}\|_2^2$ 做梯度下降，从 $\mathbf{w}_0 = \mathbf{0}$ 出发（步长收敛），收敛到最小范数插值器 $\mathbf{w}^\star$。

**证明.** 每个梯度 $\nabla L(\mathbf{w}) = \mathbf{H}^\top(\mathbf{H}\mathbf{w} - \mathbf{y})$ 都落在 $\mathbf{H}$ 的行空间中。从 $\mathbf{w}_0 = \mathbf{0}$ 出发，每个迭代 $\mathbf{w}_t$（从而极限 $\mathbf{w}_{\infty} = \mathbf{H}^\top\mathbf{a}$）都保持在 $\mathbf{H}$ 的行空间中（:numref:`fig_mdl-mlp-min-norm`）。由 $\mathbf{H}\mathbf{w}_{\infty} = \mathbf{H}\mathbf{H}^\top\mathbf{a} = \mathbf{y}$ 得 $\mathbf{a} = (\mathbf{H}\mathbf{H}^\top)^{-1}\mathbf{y}$，即 $\mathbf{w}_{\infty} = \mathbf{w}^\star$。任何其他插值器 $\mathbf{w}^\star + \mathbf{v}$ 满足 $\mathbf{H}\mathbf{v} = \mathbf{0}$（故 $\mathbf{v} \perp \mathbf{w}^\star$），范数严格更大：$\|\mathbf{w}^\star\|_2^2 + \|\mathbf{v}\|_2^2$。$\blacksquare$

![欠定线性方程 $\mathbf{h}^\top\mathbf{w} = y$ 上的梯度下降严格沿垂直于解超平面的方向移动，故从 $\mathbf{0}$（蓝）出发落在最小范数解 $\mathbf{w}^\star$；而从 $\mathbf{w}_0 \neq \mathbf{0}$（橙）出发则保持 $\mathbf{w}_0$ 的零空间分量。](../img/mdl-mlp-min-norm.svg)
:label:`fig_mdl-mlp-min-norm`

在 $20$ 个方程、$100$ 个未知数的系统上数值验证该命题，比较 $\mathbf{w}_0 = \mathbf{0}$ 与随机初始化：

```{.python .input #generalization-deep-minimum-norm-interpolation}
H_small = rng.normal(size=(20, 100))
y_small = rng.normal(size=20)
w_star = np.linalg.lstsq(H_small, y_small, rcond=None)[0]
lr = 1 / np.linalg.norm(H_small, 2) ** 2  # Below 2 / largest curvature
for name, w in (('zero', np.zeros(100)), ('random', rng.normal(size=100))):
    for _ in range(2000):
        w = w - lr * H_small.T @ (H_small @ w - y_small)
    residual = np.linalg.norm(H_small @ w - y_small)
    print(f'start {name:6s}: residual {residual:.0e}, norm '
          f'{np.linalg.norm(w):5.2f}, distance to w* '
          f'{np.linalg.norm(w - w_star):.1f}')
```


### 逻辑损失下的最大间隔分类

在线性可分的二元分类数据（$y_i \in \{-1, +1\}$）上、在逻辑（交叉熵）损失 $\sum_i \log(1 + \exp(-y_i \mathbf{w}^\top\mathbf{x}_i))$ 下，$\|\mathbf{w}_t\|_2 \to \infty$（$t \to \infty$），而 :citet:`Soudry.Hoffer.Nacson.ea.2018` 证明*方向* $\mathbf{w}_t / \|\mathbf{w}_t\|_2$ 以 $1/\log t$ 的速率收敛到硬间隔 SVM 的*最大间隔分离器*（maximum-margin separator）（:numref:`fig_mdl-mlp-max-margin`），因为间隔最小的支持向量主导了 $\log(1 + e^{-m})$ 指数衰减的尾巴（多层 ReLU 网络中层缩放如何使参数范数间隔复杂化，见练习 :exref:`ex_generalization-deep-implicit-bias`）。

![线性可分逻辑回归上的梯度下降把 $\mathbf{w}_t / \|\mathbf{w}_t\|_2$ 以对数速率转向最大间隔超平面（左）；这一过程在训练准确率到 $100\%$ 之后仍长期继续（右）。](../img/mdl-mlp-max-margin.svg)
:label:`fig_mdl-mlp-max-margin`

## 早停
:label:`subsec_early_stopping`

即便 MLP 的容量足以记忆被污染的标签，梯度下降也会*先学干净的结构化模式*、*很晚才记标签噪声* :cite:`Arpit.Jastrzebski.Ballas.ea.2017`。把 $1{,}000$ 张训练图像的 $20\%$ 标签打乱，跨 200 个 epoch 分别跟踪在干净训练样本、被错标训练样本（按其污染标签计分）与 $1{,}000$ 张干净验证图像上的准确率：

```{.python .input #generalization-deep-clean-labels-first}
labels = corrupt(y_train, 0.2, rng)
wrong = labels != y_train
trainer = Tracker(max_epochs=200, datasets={
    'clean': ArrayData(X_train[~wrong], labels[~wrong], 1000),
    'mislabeled': ArrayData(X_train[wrong], labels[wrong], 1000),
    'validation': ArrayData(X_val, y_val, 1000),
    'test': ArrayData(X_test, y_test, 1000)})
trainer.fit(MLP(num_hiddens=256, lr=0.1), ArrayData(X_train, labels))
acc = trainer.accuracy
d2l.plot(list(range(1, 201)), [acc['clean'], acc['mislabeled'],
                               acc['validation']], 'epoch', 'accuracy',
         legend=['clean training labels', 'wrong training labels',
                 'validation'], figsize=(5, 3))
```


到第 20 个 epoch，MLP 已把 $80\%$ 以上的干净训练图像分对，而记住的被污染标签不足 $20\%$；验证准确率恰在这一早期窗口达到峰值，随后晚期的噪声记忆把它拖下来。*早停*（early stopping）——一旦验证表现连续一个指定的*耐心*（patience）窗口不再改善就停止训练（练习 :exref:`ex_generalization-deep-patience`），并恢复验证最佳的检查点——在省下算力的同时挽回几个百分点的测试准确率（在线性最小二乘中它起到类似 $\ell_2$ 权重衰减的作用；见练习 :exref:`ex_generalization-deep-early-stopping-ridge`）：

```{.python .input #generalization-deep-stopping-rule}
best = int(np.argmax(acc['validation']))
print(f'best validation accuracy after epoch {best + 1}: '
      f'test accuracy {acc["test"][best]:.3f}')
print(f'after all 200 epochs: test accuracy {acc["test"][-1]:.3f}')
```


早停有个著名的例外：*突现*（grokking）:cite:`Power.Burda.Edwards.ea.2022`（:numref:`fig_grokking`，练习 :exref:`ex_generalization-deep-grokking`）——在小算法任务（如模加法）上配权重衰减训练的网络，快速记忆训练表，而验证准确率在长达 $100\times$ 的时间里停在随机水平，然后突然跳到 $100\%$。

![突现（:citet:`Power.Burda.Edwards.ea.2022`）：在模算术上，训练准确率在约 $10^3$ 步内饱和，而验证准确率直到约 $10^5$ 步才跳到泛化。](../img/mdl-mlp-grokking.svg)
:label:`fig_grokking`

## 小结

过参数化的神经网络能记住完全随机的标签、同时在结构化数据上泛化良好，这使免分布的容量界变得空洞，把解释的担子移交给归纳偏置。在随机特征最小二乘中，测试误差在插值阈值 $h = n$ 处飙升——那里极小的最小奇异值 $s_{\min}(\mathbf{H})$ 放大 $\|\mathbf{W}^{(2)}\|$——并在 $h \gg n$ 时第二次下降，因为最小范数插值把权重摊到冗余特征上。值得注意的是，从零出发的梯度下降在平方损失下自动找到这个最小范数插值器，在逻辑损失下方向收敛到最大间隔分离器。由于梯度下降也会先拟合连贯的模式、后记忆被污染的标签，在验证集上早停便是一个简单而有效的正则化器。

## 练习

1. **复杂度度量的极限。** 考虑对每个数据分布都成立的泛化界：在 $n$ 个训练样本的抽取上以至少 $1 - \delta$ 的概率，类 $\mathcal{F}$ 中的每个分类器 $f$ 满足

    $$\epsilon(f) \leq \epsilon_\mathcal{S}(f) + B(\mathcal{F}, n, \delta).$$

    其中 $\epsilon(f)$ 是总体误差，$\epsilon_\mathcal{S}(f)$ 是训练误差，项 $B$ 只依赖 $\mathcal{F}$、$n$ 与 $\delta$，正如 VC 界的项 $c\sqrt{(v + \log(1/\delta))/n}$。正文针对 1,000 张图像对这样的界做了随机标签论证。
    1. 设训练在 60,000 张 Fashion-MNIST 训练图像的标签均匀随机抽取时也能找到 $\mathcal{F}$ 中零训练误差的成员，如 :citet:`zhang2021understanding` 在图像分类器上观察到的那样。由此 $B(\mathcal{F}, 60{,}000, \delta)$ 的下界是多少？该界于是对在真实标签上训练的网络保证了什么？
    1. 许多后来的界让第二项依赖训练返回的分类器，例如通过其权重的范数或其在训练样本上的间隔。论证的哪一步不再成立？若这个界要在真实标签上说明点什么，这样的量在随机标签运行上必须怎样？
   :exlabel:`ex_generalization-deep-complexity`
1. [code] **基于耐心的停止。** `FashionMNIST` 把 Fashion-MNIST 测试集当作验证数据，因此改为留出 10,000 张训练图像作验证集。如 :numref:`sec_mlp-implementation` 那样，在其余图像上训练一个 256 单元单隐藏层的 MLP，直到足以过拟合的固定 epoch 数，并逐 epoch 记录验证损失与测试准确率。带容差 $\theta$ 与耐心 $k$ 的耐心规则：一旦验证损失连续 $k$ 个 epoch 未比其最佳值改善超过 $\theta$ 就停止，并保留至今验证损失最低的那个 epoch 的参数。
    1. 固定 $\theta$，把该规则用于 $k \in \{1, 5, 20\}$ 的记录曲线。对每个 $k$，报告停止的 epoch、保留的 epoch，以及两处的测试准确率。
    1. 保留 epoch 处的测试准确率如何依赖 $k$？把这种依赖与验证损失的逐轮波动联系起来。

    *改编自 Michael Nielsen，
    [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/chap3.html)，第 3 章。*
   :exlabel:`ex_generalization-deep-patience`

1. [code] **阈值处的权重衰减。** 把双下降实验的最小范数拟合换成 :numref:`sec_weight_decay` 的岭解 $\mathbf{W}^{(2)} = (\frac{1}{n}\mathbf{H}^\top\mathbf{H} + \lambda \mathbf{I})^{-1}\frac{1}{n}\mathbf{H}^\top\mathbf{Y}$，与那里一样对 $n$ 个样本的平方误差取平均。
    1. 对 $\lambda \in \{10^{-5}, 10^{-3}, 10^{-1}\}$ 把测试误差对宽度作图。$h = n$ 处的尖峰怎么了？
    1. 证明 $h > n$ 时岭解随 $\lambda \to 0$ 趋于最小范数解。提示：写 $(\frac{1}{n}\mathbf{H}^\top\mathbf{H} + \lambda \mathbf{I})^{-1}\frac{1}{n}\mathbf{H}^\top = \mathbf{H}^\top(\mathbf{H}\mathbf{H}^\top + n\lambda \mathbf{I})^{-1}$。
    1. 对每个宽度在 1,000 张验证图像上选 $\lambda$。调参后的曲线还会双下降吗？
1. **早停与权重衰减。** ● 早停限制训练的 epoch 数，权重衰减限制权重本身。线性最小二乘把这一点说精确。设 $\mathbf{X}^\top\mathbf{X}/n$ 的特征值为 $\mu_i > 0$，$\mathbf{w}^*$ 最小化 $L(\mathbf{w}) = \frac{1}{2n}\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$，从 $\mathbf{w}_0 = \mathbf{0}$ 出发以学习率 $\eta < 1/\max_i \mu_i$ 对 $L$ 做梯度下降。
    1. 证明 $t$ 步之后 $\mathbf{w}_t$ 沿第 $i$ 个特征向量的坐标等于 $1 - (1 - \eta\mu_i)^t$ 乘以 $\mathbf{w}^*$ 的该坐标。
    1. $L(\mathbf{w}) + \frac{\lambda}{2}\|\mathbf{w}\|^2$ 的最小化子把同一坐标缩放 $\mu_i/(\mu_i + \lambda)$（:numref:`subsec_wd-shrinkage`）。作为 $\eta$ 与 $t$ 的函数，取什么 $\lambda$ 能让两个因子在 $\eta\mu_i t \ll 1$ 与 $\eta\mu_i t \gg 1$ 的方向上都近似一致？

    *改编自 Ian Goodfellow, Yoshua Bengio, and Aaron Courville，
    [Deep Learning](https://www.deeplearningbook.org/contents/regularization.html)，7.8 节。*
   :exlabel:`ex_generalization-deep-early-stopping-ridge`
1. **逻辑损失的隐性偏置。** ● 对线性可分数据，逻辑损失上的梯度下降方向收敛到最大间隔分离器 :cite:`Soudry.Hoffer.Nacson.ea.2018`。取标签 $y_i \in \{-1, +1\}$。
    1. 对线性预测器 $f(\mathbf{x}) = \mathbf{w}^\top\mathbf{x}$，证明在可分数据上损失 $\sum_i \log\left(1 + \exp(-y_i \mathbf{w}^\top\mathbf{x}_i)\right)$ 对每个 $\mathbf{w}$ 都为正、但下确界为零。得出结论：当梯度下降把损失推向零时 $\|\mathbf{w}_t\|$ 无界增长，从而只有方向 $\mathbf{w}_t/\|\mathbf{w}_t\|$ 可能收敛。
    1. 对两层 ReLU 网络 $f(\mathbf{x}) = \sum_j v_j \max(0, \mathbf{w}_j^\top\mathbf{x})$，证明把 $(\mathbf{w}_j, v_j)$ 换成 $(c_j\mathbf{w}_j, v_j/c_j)$（$c_j > 0$）不改变 $f$。求这些缩放下 $\sum_j (\|\mathbf{w}_j\|^2 + v_j^2)$ 的最小值。解释为什么用网络参数范数度量的间隔——不同于线性预测器用 $\|\mathbf{w}\|$ 度量的间隔——不是函数 $f$ 单独的性质。
   :exlabel:`ex_generalization-deep-implicit-bias`

1. [extended] **突现。** ●● 复现 :citet:`Power.Burda.Edwards.ea.2022` 的设置：训练一个小网络（他们用两层 transformer，但独热对上的宽 MLP 也可行）从对 $(a, b)$ 预测 $c = (a + b) \bmod 97$，随机取全部对的 50% 做训练，带权重衰减，训 $10^5$ 步以上。把训练与验证准确率对步数的对数作图，与 :numref:`fig_grokking` 比较。泛化之前的延迟如何随训练比例与权重衰减强度变化？
   :exlabel:`ex_generalization-deep-grokking`

[Discussions](https://d2l.discourse.group/t/7473)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §4.5]{.kicker}

深度学习中的泛化<br>**随机标签记忆 · 双下降 · 最小范数与最大间隔的隐性偏置 · 早停与突现**
:::
:::

::: {.slide title="深度学习中的过参数化悖论"}
[经典 vs. 现代直觉]{.kicker}

::: {.cols .vc}
::: {.col}
- **经典阈值（$p / n = 1.0$）：** 19 次多项式（$p = 20$）插值 $n = 20$ 个带噪点会疯狂振荡（测试 MSE $\geq 10^5$，真三次函数只有 $0.01$）。
- **过参数化的 MLP（$p \gg n$）：** 我们的 256 单元 MLP（$p = 203{,}530$）在 $n = 60{,}000$ 张图像（$p/n = 3.4$）上达到约 $87\%$ 的测试准确率；在 $n = 1{,}000$ 张图像（$p/n = 203.5$）上、$100\%$ 训练准确率下仍有约 $80\%$ 的测试准确率。
- **谜题：** 要解释 $p/n = 203.5$ 为何能泛化，需要检验容量、$h = n$ 处的条件数与 SGD 的隐性偏置。
:::

::: {.col .fig .big}
@fig:ch04-mlp-overparam-paradox
:::
:::
:::

::: {.slide title="实验 1：记忆随机标签 vs. 真实标签"}
[记忆与容量]{.kicker}

跟随 Zhang 等（2017），我们在 $n = 1{,}000$ 张 Fashion-MNIST 图像上把 He 初始化的 256 单元 MLP（$203{,}530$ 参数）训练 $200$ 个 epoch——一次用真实标签，一次用均匀随机标签：

::: {.cols .vc}
::: {.col}
- **真实标签（`fraction = 0`）：** 60–90 个 epoch 内训练准确率达 $100\%$，测试准确率停在 $80\%$ 以上。
- **随机标签（`fraction = 1`）：** 完全相同的网络与 SGD 学习率仍达**$100\%$ 训练准确率**（约 $120$–$150$ 个 epoch），测试准确率停在 $10\%$ 的随机水平。
:::

::: {.col .fig .big}
@!generalization-deep-fitting-random-labels-5
:::
:::
:::

::: {.slide title="为什么免分布的容量界是空洞的"}
[记忆与容量 · 理论]{.kicker}

::: {.cols .vc}
::: {.col}
$$\epsilon(f) \le \epsilon_{\mathcal{S}}(f) + B(\mathcal{F}, n, \delta)$$

- **朴素参数计数失败：** 在 $n = 60{,}000$ 上近似 VC 维 $v \approx p = 203{,}530$，得 $\sqrt{p/n} \approx 1.84 > 1$。
- **随机标签打破*每一个*标签盲的类界：** 因为 $B(\mathcal{F}, n, \delta)$ 只依赖函数类 $\mathcal{F}$ 与样本量 $n$，在随机标签（$\epsilon(f) = 0.90$）上取得 $\epsilon_{\mathcal{S}}(f) = 0$ 便迫使 $B(\mathcal{F}, n, \delta) \ge 0.90$ 在真实标签上也成立。
:::

::: {.col .fig}
@fig:ch04-mlp-vacuous-vc-bound
:::
:::
:::

::: {.slide title="没有免费午餐与归纳偏置的角色"}
[归纳偏置]{.kicker}

::: {.cols .vc}
::: {.col}
- **没有免费午餐（Wolpert, 1996）：** 对未见输入的所有可能标注均匀取平均，每个学习算法的期望测试误差完全相同。
- **插值 $\neq$ 过拟合：** 1-最近邻训练准确率 $100\%$，却经局部 Voronoi 平滑性有渐近测试误差 $\le 2\epsilon^\star$。
- **深度学习的归纳偏置：** 过参数化的 MLP + SGD 选出最小范数 / 最大间隔的插值器，先拟合连贯信号、后拟合噪声。
:::

::: {.col .fig .big}
@fig:ch04-mlp-inductive-bias-map
:::
:::
:::

::: {.slide title="经典的偏倚—方差 U 形曲线 vs. 过参数化"}
[从经典形态到现代形态]{.kicker}

在经典的欠参数化形态（$h < n$）中，增大容量降低训练误差，而测试误差走出 U 形曲线：

::: {.cols .vc}
::: {.col}
- **欠拟合（U 的左半）：** 特征太少，抓不住真实信号。
- **逼近 $h = n$ 的过拟合（U 的右半）：** 恰好够插值全部 $n$ 个带噪点的参数量，迫使训练样本之间疯狂振荡。
- **图表之外的问题：** 当宽度 $h$ 长过 $n$（$h \gg n$）会怎样？那里存在无穷多零误差插值器，而我们选的是**最小范数**的那个。
:::

::: {.col .fig .big}
![](../img/mdl-gen-capacity-error.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="随机特征最小二乘中的双下降"}
[双下降 · 实验]{.kicker}

在 $n = 1{,}000$ 张图像上冻结 He 初始化的随机 ReLU 层 $\mathbf{H} = \mathrm{ReLU}((\mathbf{X} - \bar{\mathbf{x}})\mathbf{W}^{(1)}) \in \mathbb{R}^{n \times h}$，跨宽度 $h \in [50, 10{,}000]$ 用最小范数最小二乘（`np.linalg.lstsq`）拟合 $\mathbf{W}^{(2)} \in \mathbb{R}^{h \times 10}$：

::: {.cols .vc}
::: {.col}
- **经典 U 形曲线（$h < 1{,}000$）：** 测试误差在 $h = 200$ 处降到约 $23\%$，随后在**插值阈值** $h = n = 1{,}000$ 处蹿升到约 $90\%$。
- **第二次下降（$h > 1{,}000$）：** 过了 $h = n$，训练误差保持 $0$，而测试误差在 $h = 10{,}000$ 处骤降到约 $20\%$，胜过最好的 $h < n$ 模型。
:::

::: {.col .fig .big}
@!generalization-deep-beyond-the-interpolation-threshold-2
:::
:::
:::

::: {.slide title="测试误差为何在 h = n 处飙升：奇异的病态"}
[双下降 · 条件数]{.kicker}

检视最小奇异值 $s_{\min}(\mathbf{H})$ 与权重范数 $\|\mathbf{W}^{(2)}\|_{\textrm{F}}$，同时解释 $h = n$ 处的尖峰与 $h \gg n$ 处的痊愈：

@!generalization-deep-conditioning-at-the-threshold-1

- **在 $h = n = 1{,}000$：** $\mathbf{H}$ 是 $1000 \times 1000$ 的方阵，精确逆唯一 $\mathbf{W}^{(2)} = \mathbf{H}^{-1}\mathbf{Y}$。由于随机特征的方向近共线（$s_{\min} \sim 10^{-4}\text{--}10^{-2}$），求逆把标签噪声除以 $s_{\min}$，$\|\mathbf{W}^{(2)}\|_{\textrm{F}}$ 爆炸。
- **在 $h = 10{,}000 \gg n$：** 多出的特征提供了 $9{,}000$ 维的精确插值子空间，最小范数拟合把权重摊到良态方向上（$\|\mathbf{W}^{(2)}\|_{\textrm{F}} \approx 2.2\text{--}2.4$）。
:::

::: {.slide title="加更多训练数据何时反而伤害测试准确率"}
[双下降 · 样本维度]{.kicker}

因为病态的悬崖沿着对角线 $h = n$，在*固定*模型宽度 $h = 1{,}000$ 下增大样本量 $n$ 可能恰好把过参数化的模型推上插值阈值：

@!generalization-deep-conditioning-at-the-threshold-2

::: {.d2l-note .warn}
宽度固定 $h = 1{,}000$ 时，$n = 500$ 张图像的训练安全地处于过参数化形态（$h = 2n$，测试误差约 $28\text{--}30\%$）；把数据集翻倍到 $n = 1{,}000$ 正好落在 $h = n$ 上，测试误差恶化到 $85\text{--}89\%$。正则化（$\ell_2$ 岭惩罚）阻尼 $1/s_{\min}$，消除这个尖峰。
:::
:::

::: {.slide title="隐性偏置 1：最小二乘中的最小范数拟合"}
[隐性偏置 · 平方损失]{.kicker}

`lstsq` 的最小范数偏好在 $h \gg n$ 时为何能泛化？因为**从 $\mathbf{w}_0 = \mathbf{0}$ 出发的梯度下降自动找到最小范数插值器**，无需任何显式正则化器：

::: {.cols .vc}
::: {.col}
$$\nabla_{\mathbf{w}} \tfrac{1}{2}\|\mathbf{H}\mathbf{w} - \mathbf{y}\|_2^2 = \mathbf{H}^\top(\mathbf{H}\mathbf{w} - \mathbf{y}) \in \mathrm{row}(\mathbf{H})$$

- **行空间不变性：** 每个梯度步都是 $\mathbf{H}$ 各行的线性组合。从 $\mathbf{w}_0 = \mathbf{0}$ 出发，每个迭代 $\mathbf{w}_t = \mathbf{H}^\top\mathbf{a}_t$ 都与 $\mathrm{null}(\mathbf{H})$ 正交。
- **勾股最优性：** 收敛处（$\mathbf{H}\mathbf{w}^\star = \mathbf{y}$），$\mathbf{w}^\star = \mathbf{H}^\top(\mathbf{H}\mathbf{H}^\top)^{-1}\mathbf{y}$。任何其他插值器 $\mathbf{w}^\star + \mathbf{v}$（$\mathbf{H}\mathbf{v} = \mathbf{0}$）范数严格更大：$\|\mathbf{w}^\star\|_2^2 + \|\mathbf{v}\|_2^2$。
:::

::: {.col .fig}
![](../img/mdl-mlp-min-norm.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="最小范数隐性偏置的数值验证"}
[隐性偏置 · 验证]{.kicker}

在欠定的 $20 \times 100$ 系统上跑 $2{,}000$ 步无正则的梯度下降，确认初始化 $\mathbf{w}_0$ 的角色：

@!generalization-deep-minimum-norm-interpolation

- **从 $\mathbf{w}_0 = \mathbf{0}$ 出发：** 收敛到精确的最小范数解 $\mathbf{w}^\star$（`distance to w* = 0.0`，范数低于 $1$）。
- **从随机 $\mathbf{w}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ 出发：** 仍然插值数据（`residual` 在舍入误差级），但保留了初始的零空间分量 $\mathbf{v}_0 \in \mathrm{null}(\mathbf{H})$，最终权重范数大 $10\times$ 以上。
:::

::: {.slide title="隐性偏置 2：分类中的最大间隔方向"}
[隐性偏置 · 分类]{.kicker}

线性可分分类（$y_i \in \{-1, +1\}$）在逻辑（交叉熵）损失 $\sum_i \log(1 + e^{-y_i \mathbf{w}^\top\mathbf{x}_i})$ 下，梯度下降的隐性偏置是什么？

::: {.cols .vc}
::: {.col}
- **范数发散、方向收敛：** 因为对一切有限间隔 $\log(1 + e^{-m}) > 0$，$\|\mathbf{w}_t\|_2 \to \infty$，而 $\mathbf{w}_t / \|\mathbf{w}_t\|_2$ 转向硬间隔 SVM 的**最大间隔分离器**（Soudry 等, 2018）。
- **为什么 $100\%$ 训练准确率之后间隔还在改善：** 间隔最小的边界样本主导梯度 $\propto e^{-y_i\mathbf{w}^\top\mathbf{x}_i}$，在训练误差到 $0$ 之后长期压低测试误差。
:::

::: {.col .fig}
![](../img/mdl-mlp-max-margin.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="时间维度的偏置：SGD 先拟合干净结构后拟合噪声"}
[早停 · 动力学]{.kicker}

在带噪数据集上，梯度下降呈现惊人的时间次序（Arpit 等, 2017）。把 $1{,}000$ 个 Fashion-MNIST 标签的 $20\%$ 打乱（约 $18\%$ 错标），分别跟踪干净训练样本、错标训练样本与干净验证图像上的准确率：

::: {.cols .vc}
::: {.col}
- **第 1–20 个 epoch（先干净的窗口）：** 干净图像上的连贯梯度把干净训练准确率推过 $80\%$，而错标被记住的不足 $20\%$；验证准确率恰在此达峰。
- **第 20–200 个 epoch（记忆阶段）：** 随干净残差缩小，SGD 把冲突的错标拟合到约 $100\%$，把验证准确率拉低几个百分点。
:::

::: {.col .fig .big}
@!generalization-deep-clean-labels-first
:::
:::
:::

::: {.slide title="早停及其例外：突现"}
[早停 vs. 突现]{.kicker}

在最佳验证检查点停止训练（*早停*）防止晚期的噪声记忆；不过带权重衰减的算法任务可能呈现相反的现象（*突现*，Power 等, 2022）：

::: {.cols .vc}
::: {.col}
@!generalization-deep-stopping-rule

- **早停即隐性的岭回归：** 在线性最小二乘中，速率 $\eta$ 下 $t$ 步后停止，效果类似 $\lambda \approx 1/(\eta t)$ 的 $\ell_2$ 权重衰减。
- **突现例外（右图）：** 带权重衰减的模加法 $(a + b) \bmod 97$ 上，训练准确率在 $10^3$ 步达 $100\%$，验证准确率停在随机水平直到 $10^5$ 步跳到 $100\%$。
:::

::: {.col .fig}
![](../img/mdl-mlp-grokking.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="概念自查：容量、条件数与隐性偏置"}
[检查]{.kicker}

检验你对现代泛化现象的理解：

1. **污染标签的算术：** 当 10 个类别的 $1{,}000$ 个标签有 $20\%$ 被均匀重抽、且网络在第 200 个 epoch 记住了 $100\%$ 的污染训练集时，按*真实*未污染的训练标签测量它的准确率是多少？
2. **从非零点出发的梯度下降：** 对单个线性方程 $w_1 + 2w_2 = 4$（$\mathbf{h} = (1, 2)^\top$），从 $\mathbf{w}_0 = (0, 0)$ 与 $\mathbf{w}_0 = (1, 1)$ 出发，梯度下降各收敛到哪里？
3. **消除双下降尖峰：** 为什么加 $\ell_2$ 岭惩罚 $\lambda\mathbf{I}$ 能消除插值阈值 $h = n$ 处的测试误差尖峰？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **$82\%$ 的真标签准确率：** 重抽的标签有 $1/10$ 的概率碰巧等于真类，故 $0.20 \times (9/10) = 18\%$ 的训练标签真的错了并被记住。
2. **投影到 $w_1 + 2w_2 = 4$：** 从 $(0, 0)$ 落在最小范数点 $\mathbf{w}^\star = \frac{4}{5}(1, 2) = (0.8, 1.6)$（范数 $1.79$）；从 $(1, 1)$ 沿 $\mathbf{h}$ 走到 $(1, 1) + \frac{4 - 3}{5}(1, 2) = (1.2, 1.4)$（范数 $1.84$）。
3. **阻尼 $s_{\min}$：** 岭回归把奇异值求逆 $1/s_i$ 换成 $s_i / (s_i^2 + n\lambda)$，把 $h = n$ 处 $s_{\min} \approx 0$ 的放大封顶。
:::
:::

::: {.slide title="小结：深度学习中的泛化"}
[要点]{.kicker}

::: {.cols .vc}
::: {.col}
- **容量与双下降：** 随机标签记忆使标签盲的 VC 界变空洞；测试误差在 $h = n$（$s_{\min}(\mathbf{H}) \approx 0$）飙升，在 $h \gg n$ 下降。
- **空间维度的隐性偏置：** 从 $\mathbf{w}_0 = \mathbf{0}$ 出发的梯度下降在平方损失下找最小 $\ell_2$ 范数插值器，在逻辑损失下转向最大间隔 SVM 分离器。
- **时间维度的隐性偏置：** SGD 在记住噪声之前约 $20$ 个 epoch 内先拟合连贯的干净标签，使早停像 $\lambda \approx 1/(\eta t)$ 的岭正则化。
:::

::: {.col .fig .big}
@fig:ch04-mlp-gen-summary
:::
:::
:::

