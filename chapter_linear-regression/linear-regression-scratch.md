```{.python .input  n=1}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 线性回归的从零实现
:label:`sec_linear_scratch`

有了线性回归的理论（:numref:`sec_linear_regression`）和已知真值参数的合成数据集（:numref:`sec_synthetic-regression-data`），我们可以把两者变成代码了。本节从零构建训练流水线的每个组件——参数初始化、线性前向计算、平方损失、自动微分、小批量迭代器和 SGD 更新循环——只依赖基本的张量运算与自动微分。亲手写下每一步，剥开了隐藏的机器，让我们看清梯度如何流动、学习率等超参数如何塑造收敛。等每个活动部件都清楚了，:numref:`sec_oo-design` 会把这些组件组织成可复用的类（`Module`、`DataModule` 和 `Trainer`），:numref:`sec_linear_concise` 则用框架层、内置损失函数和优化器在寥寥数行里重新表达同一个模型。

```{.python .input #linear-regression-scratch-linear-regression-implementation-from-scratch  n=2}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #linear-regression-scratch-linear-regression-implementation-from-scratch  n=3}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #linear-regression-scratch-linear-regression-implementation-from-scratch  n=4}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #linear-regression-scratch-linear-regression-implementation-from-scratch  n=5}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 模型、损失与梯度

先来生成 $2{,}000$ 个合成样本（$1{,}000$ 个训练、$1{,}000$ 个验证），真值参数为 $\mathbf{w}^* = (2, -3.4)^\top$、$b^* = 4.2$、噪声 $\sigma = 0.01$：

```{.python .input #linear-regression-scratch-model-loss-and-gradient}
%%tab pytorch, tensorflow, mxnet
w_star, b_star, noise = d2l.tensor([2, -3.4]), 4.2, 0.01
X, y = d2l.synthetic_data(w_star, b_star, noise, 2000)
X_train, y_train, X_val, y_val = X[:1000], y[:1000], X[1000:], y[1000:]
```

```{.python .input #linear-regression-scratch-model-loss-and-gradient}
%%tab jax
w_star, b_star, noise = d2l.tensor([2, -3.4]), 4.2, 0.01
X, y = d2l.synthetic_data(w_star, b_star, noise, 2000, d2l.get_key())
X_train, y_train, X_val, y_val = X[:1000], y[:1000], X[1000:], y[1000:]
```

### 参数

我们的模型有一个权重向量 $\mathbf{w} \in \mathbb{R}^2$ 和一个标量偏置 $b \in \mathbb{R}$。权重用 $\mathcal{N}(0, 0.01^2)$ 的小随机数初始化，偏置设为 $0$（对线性回归，从全零开始同样可行——见练习 :exref:`ex_linear-regression-scratch-initialization`——不过等我们在 :numref:`chap_perceptrons` 堆叠隐藏层后，用随机权重打破对称性就变得必不可少）。

:begin_tab:`pytorch`
我们给两个张量设置 `requires_grad=True`，让 PyTorch 的 autograd 引擎记录所有涉及它们的运算。
:end_tab:

:begin_tab:`mxnet`
我们对两个参数调用 `attach_grad()` 来分配梯度缓冲区，并让 MXNet 在 `autograd.record()` 内跟踪运算。
:end_tab:

:begin_tab:`tensorflow`
我们把两个张量包在 `tf.Variable` 中，TensorFlow 的 `GradientTape` 会自动监视它们。
:end_tab:

:begin_tab:`jax`
JAX 数组是不可变的值；`jax.grad` 直接对纯函数的参数求导，不需要在数组上改动任何标志。
:end_tab:

```{.python .input #linear-regression-scratch-the-parameters}
%%tab pytorch
def init_params(sigma=0.01):
    w = torch.normal(0, sigma, (2, 1), requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    return w, b
```

```{.python .input #linear-regression-scratch-the-parameters}
%%tab mxnet
def init_params(sigma=0.01):
    w, b = mnp.random.normal(0, sigma, (2, 1)), mnp.zeros(1)
    w.attach_grad()
    b.attach_grad()
    return w, b
```

```{.python .input #linear-regression-scratch-the-parameters}
%%tab tensorflow
def init_params(sigma=0.01):
    w = tf.Variable(tf.random.normal((2, 1), stddev=sigma))
    b = tf.Variable(tf.zeros(1))
    return w, b
```

```{.python .input #linear-regression-scratch-the-parameters}
%%tab jax
def init_params(sigma=0.01):
    return jax.random.normal(d2l.get_key(), (2, 1)) * sigma, jnp.zeros(1)
```

### 前向计算

给定小批量设计矩阵 $\mathbf{X} \in \mathbb{R}^{|\mathcal{B}| \times d}$、参数 $\mathbf{w} \in \mathbb{R}^{d \times 1}$ 和标量偏置 $b$，线性预测 $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b$ 就是一次矩阵-向量乘法加一次广播加法：

```{.python .input #linear-regression-scratch-the-forward-pass}
def linreg(X, w, b):
    """The linear regression model."""
    return d2l.matmul(X, w) + b
```

### 损失

接下来实现均方误差 $L(\mathbf{w}, b) = \frac{1}{2|\mathcal{B}|}\sum_{i \in \mathcal{B}} (\hat{y}^{(i)} - y^{(i)})^2$。我们把 `y` 重塑成列向量 `(-1, 1)` 以匹配 `y_hat`：若一个张量形状为 `(n, 1)`、另一个为 `(n,)`，相减会无声地广播成一个装满两两之差的 `(n, n)` 矩阵。这个 bug 的狡猾之处在于训练不会失败。对全部 $n^2$ 个平方差取平均，在所有预测都等于标签均值时最小，于是 SGD 把 $\mathbf{w}$ 推向 $\mathbf{0}$、把 $b$ 推向 $\bar{y}$，损失则平滑地降到标签方差的一半——对我们的数据是 $\frac{1}{2}(2^2 + 3.4^2) \approx 7.8$。因此，一条下降的损失曲线只是代码正确的弱证据。本节稍后我们会把损失对照应达的值来检验，把参数对照真值来检验。

```{.python .input #linear-regression-scratch-the-loss}
def squared_loss(y_hat, y):
    """Half the squared error, averaged over the minibatch."""
    return d2l.reduce_mean((y_hat - d2l.reshape(y, (-1, 1))) ** 2 / 2)
```

### 梯度

在放手让自动微分接管之前，先在一个 32 个样本的小批量上验证：自动微分得到的梯度与 :numref:`subsec_linear-regression-minibatch-sgd` 中手推的公式相同：

$$\frac{\partial L}{\partial \mathbf{w}} = \frac{1}{|\mathcal{B}|} \mathbf{X}^\top (\hat{\mathbf{y}} - \mathbf{y}), \qquad \frac{\partial L}{\partial b} = \frac{1}{|\mathcal{B}|} \sum_{i \in \mathcal{B}} (\hat{y}^{(i)} - y^{(i)}).$$
:eqlabel:`eq_linreg_grad_by_hand`

取出前 32 个训练样本 `(Xb, yb)`，把解析梯度与自动微分对比：

```{.python .input #linear-regression-scratch-the-gradient-1}
Xb, yb = X_train[:32], y_train[:32]
w, b = init_params()
```

```{.python .input #linear-regression-scratch-the-gradient-2}
%%tab pytorch
squared_loss(linreg(Xb, w, b), yb).backward()
with torch.no_grad():
    r = linreg(Xb, w, b) - yb                # One error per example
    by_hand = torch.cat([Xb.T @ r, r.sum(0, keepdim=True)]) / len(yb)
    by_autograd = torch.cat([w.grad, b.grad[None]])
print('gradient:', d2l.numpy(by_autograd).reshape(-1).round(4))
print(f'largest difference: {float(abs(by_hand - by_autograd).max()):.1g}')
```

```{.python .input #linear-regression-scratch-the-gradient-2}
%%tab mxnet
with autograd.record():
    loss = squared_loss(linreg(Xb, w, b), yb)
loss.backward()
r = linreg(Xb, w, b) - yb                    # One error per example
by_hand = mnp.concatenate([Xb.T @ r, r.sum(0, keepdims=True)]) / len(yb)
by_autograd = mnp.concatenate([w.grad, b.grad[None]])
print('gradient:', d2l.numpy(by_autograd).reshape(-1).round(4))
print(f'largest difference: {float(abs(by_hand - by_autograd).max()):.1g}')
```

```{.python .input #linear-regression-scratch-the-gradient-2}
%%tab tensorflow
with tf.GradientTape() as tape:
    loss = squared_loss(linreg(Xb, w, b), yb)
grad_w, grad_b = tape.gradient(loss, [w, b])
r = linreg(Xb, w, b) - yb                    # One error per example
by_hand = tf.concat([tf.transpose(Xb) @ r,
                     tf.reduce_sum(r, 0, keepdims=True)], 0) / len(yb)
by_autograd = tf.concat([grad_w, grad_b[None]], 0)
difference = tf.reduce_max(abs(by_hand - by_autograd))
print('gradient:', d2l.numpy(by_autograd).reshape(-1).round(4))
print(f'largest difference: {float(difference):.1g}')
```

```{.python .input #linear-regression-scratch-the-gradient-2}
%%tab jax
loss_wb = lambda w, b: squared_loss(linreg(Xb, w, b), yb)
grad_w, grad_b = jax.grad(loss_wb, argnums=(0, 1))(w, b)
r = linreg(Xb, w, b) - yb                    # One error per example
by_hand = jnp.concatenate([Xb.T @ r, r.sum(0, keepdims=True)]) / len(yb)
by_autograd = jnp.concatenate([grad_w, grad_b[None]])
print('gradient:', d2l.numpy(by_autograd).reshape(-1).round(4))
print(f'largest difference: {float(abs(by_hand - by_autograd).max()):.1g}')
```

逐元素的最大差异为零（至多是 `float32` 的舍入精度 $\sim 10^{-7}$），确认 autograd 算出的正是我们期望的小批量梯度。从此往后，我们让框架自动对前向计算和损失求导。

## 从零开始训练

### 更新

每一步我们都沿梯度的反方向更新参数：$(\mathbf{w}, b) \leftarrow (\mathbf{w}, b) - \eta\,(\nabla_{\mathbf{w}} L, \nabla_b L)$，注意不要把参数更新本身记入计算图。

### 小批量

为了以大小为 $|\mathcal{B}|$ 的随机小批量扫过数据集，生成器 `minibatches` 在每个 epoch 开始时抽取索引 $0, \ldots, n - 1$ 的新随机排列，并按 `batch_size` 依次产出切片（练习 :exref:`ex_linear-regression-scratch-why-reshuffle`）：

```{.python .input #linear-regression-scratch-minibatches-1}
%%tab pytorch, mxnet, jax
def minibatches(X, y, batch_size):
    """Minibatches of (X, y), in a new random order on every call."""
    indices = np.random.permutation(len(X))
    for i in range(0, len(indices), batch_size):
        batch = indices[i : i + batch_size]
        yield X[batch], y[batch]
```

```{.python .input #linear-regression-scratch-minibatches-1}
%%tab tensorflow
def minibatches(X, y, batch_size):
    """Minibatches of (X, y), in a new random order on every call."""
    indices = np.random.permutation(len(X))
    for i in range(0, len(indices), batch_size):
        batch = indices[i : i + batch_size]
        yield tf.gather(X, batch), tf.gather(y, batch)
```

有 $1{,}000$ 个训练样本、`batch_size=32` 时，一个 epoch 产出 $\lceil 1000 / 32 \rceil = 32$ 个小批量：$31$ 个完整的 $32$ 样本批，加上一个 $8$ 个样本的余数批。让我们检视生成器的一轮遍历，再看看如果不小心对*同一个*生成器第二次迭代会发生什么。

```{.python .input #synthetic-regression-data-reading-the-data-in-minibatches-1}
loader = minibatches(X_train, y_train, 32)
sizes = [len(y) for X, y in loader]
print(f'{len(sizes)} minibatches, the last of size {sizes[-1]}')
print(f'second pass: {len([y for X, y in loader])} minibatches')
```

每次产出的 `(Xb, yb)` 形状为 `(32, 2)` 和 `(32, 1)`。第一轮（一个 *epoch*）如预期产出全部 $32$ 个小批量，而第二轮产出为零。Python 生成器是一次性的，消费完毕便无声耗尽——这就是为什么我们的训练循环在每个 epoch 开始时都重新调用 `minibatches(...)`。

### 训练循环

现在把完整的训练循环组装进 `train(lr, num_epochs, batch_size)`。每个 epoch 中，我们遍历 `minibatches(X, y, batch_size)`，计算小批量损失，对 `w` 和 `b` 求导，然后执行 SGD 更新：

```{.python .input #linear-regression-scratch-the-training-loop}
%%tab pytorch
def train(lr, num_epochs=10, batch_size=32):
    w, b = init_params()
    val_losses = []
    for epoch in range(num_epochs):
        for Xb, yb in minibatches(X_train, y_train, batch_size):
            loss = squared_loss(linreg(Xb, w, b), yb)  # forward pass, loss
            loss.backward()                            # backward pass
            with torch.no_grad():                      # not recorded:
                for param in (w, b):
                    param -= lr * param.grad           # update
                    param.grad.zero_()                 # clear
        with torch.no_grad():
            val_losses.append(squared_loss(linreg(X_val, w, b), y_val).item())
    return w, b, val_losses
```

```{.python .input #linear-regression-scratch-the-training-loop}
%%tab mxnet
def train(lr, num_epochs=10, batch_size=32):
    w, b = init_params()
    val_losses = []
    for epoch in range(num_epochs):
        for Xb, yb in minibatches(X_train, y_train, batch_size):
            with autograd.record():                    # forward pass, loss
                loss = squared_loss(linreg(Xb, w, b), yb)
            loss.backward()                            # backward pass
            for param in (w, b):
                param -= lr * param.grad               # update
        val_losses.append(float(squared_loss(linreg(X_val, w, b), y_val)))
    return w, b, val_losses
```

```{.python .input #linear-regression-scratch-the-training-loop}
%%tab tensorflow
def train(lr, num_epochs=10, batch_size=32):
    w, b = init_params()
    val_losses = []
    for epoch in range(num_epochs):
        for Xb, yb in minibatches(X_train, y_train, batch_size):
            with tf.GradientTape() as tape:            # forward pass, loss
                loss = squared_loss(linreg(Xb, w, b), yb)
            grads = tape.gradient(loss, [w, b])        # backward pass
            for param, grad in zip((w, b), grads):
                param.assign_sub(lr * grad)            # update
        val_losses.append(float(squared_loss(linreg(X_val, w, b), y_val)))
    return w, b, val_losses
```

```{.python .input #linear-regression-scratch-the-training-loop}
%%tab jax
@jax.jit
def sgd_step(w, b, X, y, lr):
    loss_wb = lambda w, b: squared_loss(linreg(X, w, b), y)  # forward, loss
    grad_w, grad_b = jax.grad(loss_wb, argnums=(0, 1))(w, b)  # backward
    return w - lr * grad_w, b - lr * grad_b                   # update

def train(lr, num_epochs=10, batch_size=32):
    w, b = init_params()
    val_losses = []
    for epoch in range(num_epochs):
        for Xb, yb in minibatches(X_train, y_train, batch_size):
            w, b = sgd_step(w, b, Xb, yb, lr)
        val_losses.append(float(squared_loss(linreg(X_val, w, b), y_val)))
    return w, b, val_losses
```

:begin_tab:`pytorch`
循环最后清空每个梯度，因为 PyTorch 是把新梯度累加到已存梯度上而非替换它（:numref:`sec_autograd`）。
:end_tab:

注意，核心训练循环只有十几行代码，而这同样的四步（前向计算 $\rightarrow$ 损失 $\rightarrow$ 反向传播 $\rightarrow$ 参数更新，见图 :numref:`fig_linreg_sgd_cycle`）训练着本书余下的每一个深度网络。

![小批量 SGD 的一步。前向计算为小批量算出预测，损失把预测约成一个数，反向传播对该数关于参数求导，更新把参数沿负梯度方向移动。随后用下一个小批量重复这个循环。](../img/mdl-linreg-sgd-cycle.svg)
:label:`fig_linreg_sgd_cycle`

## 检查实现

### 期望损失

训练成功时，损失应当变得多小？即便取到真值参数 $(\mathbf{w}^*, b^*)$，残差也等于高斯噪声 $\hat{y}^{(i)} - y^{(i)} = -\epsilon^{(i)} \sim \mathcal{N}(0, \sigma^2)$，因此期望损失是*不可约噪声底*：

$$\mathbb{E}\left[L(\mathbf{w}^*, b^*)\right] = \frac{1}{2}\,\mathbb{E}\left[\epsilon^2\right] = \frac{1}{2}\sigma^2 = \frac{1}{2}(0.01)^2 = 0.00005.$$

相比之下，在初始化时（$\mathbf{w} \approx \mathbf{0}, b = 0$），残差为 $-y = -(\mathbf{x}^\top\mathbf{w}^* + b^* + \epsilon)$，其均值为 $-b^* = -4.2$，方差为 $\|\mathbf{w}^*\|_2^2 + \sigma^2 = 2^2 + (-3.4)^2 + 0.01^2 = 15.5601$。于是期望的初始损失为

$$\mathbb{E}\left[L(\mathbf{0}, 0)\right] = \frac{1}{2}\left((b^*)^2 + \|\mathbf{w}^*\|_2^2 + \sigma^2\right) = \frac{1}{2}(17.64 + 15.5601) \approx 16.6.$$

因此我们预期，训练过程中损失会下坠五个数量级，从约 $16.6$ 直落到噪声底 $0.00005$。

同样的计算还预测损失下降得有多*快*。在任意参数处，残差为 $r = \mathbf{x}^\top(\mathbf{w} - \mathbf{w}^*) + (b - b^*) - \epsilon$。由于两个特征是独立的标准正态变量、噪声与二者独立，每个交叉项的期望都为零，故

$$\mathbb{E}\left[L(\mathbf{w}, b)\right] = \tfrac{1}{2}\|\mathbf{w} - \mathbf{w}^*\|_2^2 + \tfrac{1}{2}(b - b^*)^2 + \tfrac{1}{2}\sigma^2.$$
:eqlabel:`eq_linreg-scratch-expected-loss`

这一期望损失关于 $(\mathbf{w}, b)$ 的梯度恰是*参数误差* $(\mathbf{w} - \mathbf{w}^*, b - b^*)$，因此大小为 $\eta$ 的一步梯度把参数误差缩小为 $1 - \eta$ 倍，把超出底线的*超额损失*缩小为 $(1 - \eta)^2$ 倍。小批量梯度只在平均意义上等于期望梯度，所以这给出的是近似轨迹而非精确等式。取 $\eta = 0.03$，一个 epoch 的 $32$ 次小批量更新应把超额损失大致缩小 $1 / (1 - 0.03)^{64} \approx 7$ 倍。

### 训练运行

让我们以学习率 $\eta = 0.03$、小批量大小 $|\mathcal{B}| = 32$ 运行 `train` 共 10 个 epoch，把每个 epoch 后的验证损失画在对数坐标上：

```{.python .input #linear-regression-scratch-training-3  n=20}
w, b, val_losses = train(lr=0.03)
d2l.plot(list(range(1, 11)), val_losses, xlabel='epoch',
         ylabel='validation loss', yscale='log')
```

果然，验证损失沿一条直线陡降，每个 epoch 约缩小 $7\times$，在第 7、8 个 epoch 前后于预测的 $5 \times 10^{-5}$ 底线附近走平。让我们把前七个 epoch 的实测超额损失与闭式预测逐 epoch 对比。

```{.python .input #linear-regression-scratch-the-training-run-1}
floor = noise ** 2 / 2                              # sigma^2 / 2
excess = (float(d2l.reduce_sum(w_star ** 2)) + b_star ** 2) / 2  # 16.6
for epoch, loss in enumerate(val_losses[:7], start=1):
    excess *= (1 - 0.03) ** (2 * 32)                # 32 steps per epoch
    print(f'epoch {epoch}: measured {loss - floor:.1e}, '
          f'predicted {excess:.1e}')
```

实测与预测的超额损失在前期紧贴在一起，随后逐渐分道扬镳，到第 7 个 epoch 至多相差 3、4 倍这个不大的因子。为什么会有轻微漂移？我们的理想化预测假设样本协方差矩阵 $\mathbf{H} = \frac{1}{n}\sum_i \tilde{\mathbf{x}}^{(i)}(\tilde{\mathbf{x}}^{(i)})^\top$（见练习 :exref:`ex_linear-regression-scratch-stability`）恰为单位矩阵。在 $1{,}000$ 个样本的有限样本上，其特征值大致落在 $1$ 的 $\pm 10\%$ 之内，几个 epoch 积累下来这些小偏差会复利放大，于是实证运行相对理想化预测略有超前或滞后。但衰减速率与噪声底都吻合理论。

### 恢复的参数

因为数据集是合成的，我们还可以把学到的 $(\mathbf{w}, b)$ 直接与真值 $\mathbf{w}^* = (2, -3.4)^\top$、$b^* = 4.2$ 对比：

```{.python .input #linear-regression-scratch-training-4  n=21}
w_error = d2l.numpy(d2l.reshape(w, w_star.shape) - w_star)
b_error = d2l.numpy(b - b_star)
print('error in w:', ', '.join(f'{e:.1e}' for e in w_error))
print('error in b:', ', '.join(f'{e:.1e}' for e in b_error))
```

权重与偏置都恢复到千分之一以内，与 :numref:`sec_synthetic-regression-data` 中用最小二乘求解器得到的统计估计底线 $\sigma / \sqrt{n} \approx 3 \times 10^{-4}$ 相符。

### 学习率

如果学习率选得不好会怎样？让我们在跨越三个数量级的四个学习率 $\eta \in \{0.003, 0.03, 0.3, 3\}$ 上运行完全相同的 10-epoch 循环，并打印每次运行的最终验证损失（练习 :exref:`ex_linear-regression-scratch-stability`）：

```{.python .input #linear-regression-scratch-the-learning-rate}
for lr in [0.003, 0.03, 0.3, 3]:
    val_loss = train(lr)[2][-1]
    print(f'lr = {lr:<6} validation loss: {val_loss:.1e}')
```

The results match our theory across the board. At $\eta = 0.003$, the error
contracts by only $0.997$ per step, leaving the loss around $2$ to $3$ after ten
epochs (right near $16.6 \times 0.997^{640} \approx 2.4$). At $\eta = 0.3$, the
model rockets down to the noise floor within the very first epoch. And at
$\eta = 3$, every update roughly doubles the error with alternating sign, quickly
overflowing to `nan`. Keep in mind that the stability ceiling of $2$ is a property
of our *data scaling*, not a universal constant of SGD: it arises because our
features have unit variance. Scaling a feature by $s > 1$ increases the loss
curvature along that weight by $s^2$ and shrinks the maximum stable learning rate
to roughly $2 / s^2$—a major practical reason why we standardize input features
before training (:numref:`sec_pandas`).

结果与我们的理论全面吻合。$\eta = 0.003$ 时，误差每步只收缩 $0.997$，十个 epoch 后损失仍在 $2$ 到 $3$ 之间（恰如 $16.6 \times 0.997^{640} \approx 2.4$）。$\eta = 0.3$ 时，模型在第一个 epoch 内就直落噪声底。而 $\eta = 3$ 时，每次更新都把误差以交替符号约放大一倍，迅速溢出为 `nan`。请记住，稳定性上限 $2$ 是我们*数据缩放*的性质，不是 SGD 的普适常数：它源于我们的特征具有单位方差。把某个特征乘以 $s > 1$，沿该权重的损失曲率就增大 $s^2$ 倍，最大稳定学习率缩到约 $2 / s^2$——这正是我们训练前对输入特征做标准化的一个重要实际原因（:numref:`sec_pandas`）。

接下来，:numref:`sec_oo-design` 把我们刚搭好的训练机器打包成可复用的面向对象类（`Module`、`DataModule` 和 `Trainer`），:numref:`sec_linear_concise` 则展示如何把手写的张量、损失和更新器换成现成的框架组件。

## 小结

完整的训练循环只需要四个原语：参数化的前向计算 $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b$、标量损失 $\frac{1}{2|\mathcal{B}|}\|\hat{\mathbf{y}} - \mathbf{y}\|_2^2$、反向模式自动微分，以及在梯度记录之外执行的小批量 SGD 更新。因为单凭一条下降的损失曲线并不能证明代码无 bug（一个无声的形状不匹配仍能让损失降到标签方差之半），我们在合成数据上定量验证实现：验证损失以每 epoch $(1 - \eta)^{64}$ 的预测速率指数衰减到噪声底 $\frac{1}{2}\sigma^2 = 5 \times 10^{-5}$，学到的参数在 $O(\sigma/\sqrt{n})$ 内吻合 $(\mathbf{w}^*, b^*)$。跨学习率看：步长太小则爬行缓慢，适中则迅速到达噪声底，超过 $2/\mu_{\max}$ 则冲过二次碗形而发散。

## 练习

1. [code] **极端初始化。** `init_params` 以标准差 `sigma=0.01` 抽取权重。预测当权重初始化为恰好零、以及 `sigma=1000` 时，训练能否到达噪声底。用 :eqref:`eq_linreg-scratch-expected-loss` 估计第二种情形在学习率 0.03 下需要多多少个 epoch，然后核验你的估计。
   :exlabel:`ex_linear-regression-scratch-initialization`

:begin_tab:`pytorch`
2. [code] **二阶导数。** 手工计算小批量损失关于 $\boldsymbol{\theta} = (\mathbf{w}, b)$ 的 $3 \times 3$ Hessian 矩阵，并说明它依赖哪些量。然后用自动微分（`torch.func.hessian`，:numref:`sec_autograd`）对合成数据的一个固定小批量计算它，一次在初始化时、一次在训练后。把两个结果都与你的公式以及 :eqref:`eq_linreg-scratch-expected-loss` 的曲率比较。
:end_tab:

:begin_tab:`jax`
2. [code] **二阶导数。** 手工计算小批量损失关于 $\boldsymbol{\theta} = (\mathbf{w}, b)$ 的 $3 \times 3$ Hessian 矩阵，并说明它依赖哪些量。然后用自动微分（`jax.hessian` 或 `jax.jacrev(jax.grad(...))`，:numref:`sec_autograd`）对合成数据的一个固定小批量计算它，一次在初始化时、一次在训练后。把两个结果都与你的公式以及 :eqref:`eq_linreg-scratch-expected-loss` 的曲率比较。
:end_tab:

:begin_tab:`tensorflow`
2. [code] **二阶导数。** 手工计算小批量损失关于 $\boldsymbol{\theta} = (\mathbf{w}, b)$ 的 $3 \times 3$ Hessian 矩阵，并说明它依赖哪些量。然后用自动微分计算：在一个外层 `tf.GradientTape` 中记录梯度，并对合成数据的一个固定小批量调用 `jacobian`（:numref:`sec_autograd`），一次在初始化时、一次在训练后。把两个结果都与你的公式以及 :eqref:`eq_linreg-scratch-expected-loss` 的曲率比较。
:end_tab:

:begin_tab:`mxnet`
2. [code] **二阶导数。** 手工计算小批量损失关于 $\boldsymbol{\theta} = (\mathbf{w}, b)$ 的 $3 \times 3$ Hessian 矩阵，并说明它依赖哪些量。由于 MXNet 的 `autograd` 只支持一阶反向模式微分（:numref:`sec_autograd`），用 autograd 梯度的中心差分 $(\nabla L(\boldsymbol{\theta} + h\mathbf{e}_j) - \nabla L(\boldsymbol{\theta} - h\mathbf{e}_j)) / (2h)$ 组装 Hessian 的三列，对合成数据的一个固定小批量各算一次：初始化时与训练后。把两个结果都与你的公式以及 :eqref:`eq_linreg-scratch-expected-loss` 的曲率比较。
:end_tab:

1. [code] **稳定性与小批量大小。** ● 期望损失预示沿其梯度的步子在 $\eta > 2$ 时发散。设 $\tilde{\mathbf{x}} = (\mathbf{x}, 1)$ 是为偏置追加了 $1$ 的输入。
    1. 对全批梯度下降，证明每一步都把参数与最小二乘解之差乘以矩阵 $\mathbf{I} - \eta \mathbf{H}$，其中 $\mathbf{H}$ 是 $\tilde{\mathbf{x}}\tilde{\mathbf{x}}^\top$ 在训练集上的平均。计算 $\mathbf{H}$ 的特征值，并预测最大稳定学习率。
    1. 分别以 1,000、32、1 的小批量训练，给每次运行相同数量的更新，比如 320 次。对每种小批量大小，在你选定的网格中找出最终训练损失低于 $10^{-3}$ 的最大学习率。
    1. 证明对单个样本的一步更新会把参数误差沿 $\tilde{\mathbf{x}}$ 的分量乘以 $1 - \eta \|\tilde{\mathbf{x}}\|^2$，并用 $\mathbb{E}\|\tilde{\mathbf{x}}\|^2 = 3$ 解释你对单样本小批量找到的极限。
   :exlabel:`ex_linear-regression-scratch-stability`

1. **为何重新洗牌。** `minibatches` 在每个 epoch 抽取新的随机顺序。解释这保住了小批量梯度的哪条性质。然后构造训练集的一个固定排序（如按标签排序），使不重新洗牌的小批量 SGD 表现出不同行为，并描述 $(\mathbf{w}, b)$ 在一个 epoch 内与跨 epoch 的轨迹。
   :exlabel:`ex_linear-regression-scratch-why-reshuffle`

1. [code] **稳健损失。** ● 把 `squared_loss` 换成平均绝对误差 `d2l.reduce_mean(d2l.abs(y_hat - d2l.reshape(y, (-1, 1))))`。
    1. 在合成数据上训练，把恢复的参数和损失曲线与平方损失的结果对比。
    1. 把一个训练标签设为 $y^{(5)} = 10{,}000$（:numref:`subsec_linear-regression-loss-function` 中用过的破坏方式），用两种损失分别训练。每次小批量更新后记录 $b$，把两种运行的 $b$ 对迭代次数作图，并解释平方损失曲线的形态，包括其最终值由什么决定。
    1. 在被破坏的数据上，把损失换成 Huber 损失的小批量平均

        $$l_\delta(y, y') = \begin{cases}\frac{1}{2}(y-y')^2 & \textrm{ if } |y-y'| \leq \delta \\ \delta \left(|y-y'| - \frac{\delta}{2}\right) & \textrm{ otherwise,}\end{cases}$$

        其二次部分与本节的平方损失一致。取 $\delta \in \{1, 10, 10^2, 10^3, 10^4\}$ 训练，把学到的偏置与生 成偏置 $b^* = 4.2$ 的距离 $|\hat{b} - b^*|$ 对 $\delta$ 在对数坐标上作图。从 $l_\delta$ 关于 $y'$ 的导数解释曲线形状，并把结果与 :numref:`fig_linreg-loss-menu` 的惩罚曲线联系起来。
   :exlabel:`ex_linear-regression-scratch-robust-losses`

:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/42)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/43)
:end_tab:

:begin_tab:`tensorflow`
[Discussions](https://d2l.discourse.group/t/201)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/17976)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §2.3]{.kicker}

线性回归的从零实现<br>
**张量参数 · 广播防护 · autograd 验证 · 小批量 SGD 循环 · 收敛底线**
:::
:::

::: {.slide title="为什么下降的损失曲线永远证明不了正确性"}
[系统调试的暗礁]{.kicker}

::: {.cols .vc}
::: {.col}
- **无声的广播 bug：** 形状 `(32, 1)` 的 `y_hat` 减去形状 `(32,)` 的一维标签张量 `y`，会广播成装满全部 $1{,}024$ 个两两之差的 `(32, 32)` 矩阵。
- **有欺骗性的损失曲线：** 最小化 $32 \times 32$ 的均值会把预测拉向 $\bar{y}$，损失平滑下降，而 $\mathbf{w} \to \mathbf{0}$ 而非 $\mathbf{w}^* = (2, -3.4)^\top$。
- **双重验证：** 永远同时检查验证损失底线（$\frac{1}{2}\sigma^2 = 5 \times 10^{-5}$）与参数恢复（$\|\hat{\mathbf{w}} - \mathbf{w}^*\|_\infty \lesssim 10^{-3}$）。
:::

::: {.col .fig .big}
@fig:ch02-lr-broadcast-trap
:::
:::
:::

::: {.slide title="带梯度追踪的参数初始化"}
[从零搭建的配置]{.kicker}

::: {.cols .vc}
::: {.col}
@linear-regression-scratch-the-parameters

- **梯度追踪：** 参数的创建方式使框架能对它们求损失的低数。
:::

::: {.col .fig}
@fig:ch02-lr-param-init
:::
:::
:::

::: {.slide title="前向计算与平方损失中的防御性重塑"}
[模型与损失原语]{.kicker}

::: {.cols .vc}
::: {.col}
@linear-regression-scratch-the-forward-pass

@linear-regression-scratch-the-loss

- **防御性的形状对齐：** `squared_loss` 在相减前调用 `d2l.reshape(y, (-1, 1))`，保证得到逐元素的 `(32, 1)` 残差向量。
:::

::: {.col .fig}
@fig:ch02-lr-defensive-reshape
:::
:::
:::

::: {.slide title="用解析梯度验证 autograd"}
[梯度检查]{.kicker}

::: {.cols .vc}
::: {.col}
@linear-regression-scratch-the-gradient-2

- **精确一致：** 把反向模式的 `autograd` 与 $\nabla_{\mathbf{w}} L_{\mathcal{B}} = \frac{1}{|\mathcal{B}|}\mathbf{X}^\top\mathbf{r}$、$\partial_b L_{\mathcal{B}} = \frac{1}{|\mathcal{B}|}\mathbf{1}^\top\mathbf{r}$ 对比，确认一致到 `float32` 机器精度（$\sim 10^{-7}$）。
:::

::: {.col .fig}
@fig:ch02-lr-grad-verify
:::
:::
:::

::: {.slide title="为什么每个 epoch 重新洗牌对 SGD 至关重要"}
[随机采样不变量]{.kicker}

::: {.cols .vc}
::: {.col}
- **无偏性要求随机抽样：** 均匀抽样的小批量满足 $\mathbb{E}[\nabla L_{\mathcal{B}}] = \nabla L$，批均值 $\bar{y}_{\mathcal{B}} \approx 4.2 \pm 0.7$ 稳步把 $b$ 推向 $b^* = 4.2$。
- **排序数据的病态：** 若样本按标签排序，第 1 批装着 32 个最负的标签（$\bar{y}_{\mathcal{B}} \approx -4.6$），把 $b$ 向*远离* $4.2$ 的方向推，参数每个 epoch 都剧烈打转。
:::

::: {.col .fig .big}
@fig:ch02-lr-reshuffle-bias
:::
:::
:::

::: {.slide title="小批量生成器与一次性耗尽"}
[数据迭代的陷阱]{.kicker}

::: {.cols .vc}
::: {.col}
@linear-regression-scratch-minibatches-1

@synthetic-regression-data-reading-the-data-in-minibatches-1

- **一次性生成器的耗尽：** Python 生成器对象一轮之后就用尽，第二个 `for` 循环产出 $0$ 个批；每个 epoch 内都重新调用 `minibatches(...)`。
:::

::: {.col .fig}
@fig:ch02-lr-gen-exhaustion
:::
:::
:::

::: {.slide title="四步更新与十几行的训练循环"}
[完整的从零循环]{.kicker}

::: {.cols .vc}
::: {.col}
@linear-regression-scratch-the-training-loop

- **autograd 防护：** 参数更新在梯度记录之外执行，每步只用当前小批量的梯度。
:::

::: {.col .fig}
@fig:ch02-lr-four-step-loop
:::
:::
:::

::: {.slide title="在运行代码之前预测收敛速率"}
[损失曲线的定量理论]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbb{E}\bigl[L(\mathbf{w}, b)\bigr] = \frac{1}{2}\|\mathbf{w} - \mathbf{w}^*\|_2^2 + \frac{1}{2}(b - b^*)^2 + \frac{1}{2}\sigma^2$$

- **初始超额损失：** 从 $(\mathbf{0}, 0)$ 附近出发，初始损失为 $\frac{1}{2}(2^2 + (-3.4)^2 + 4.2^2) \approx 16.6$，比底线 $\frac{1}{2}\sigma^2 = 5 \times 10^{-5}$ 高出 $5$ 个数量级。
- **每轮收缩（$\eta = 0.03$ 下 $32$ 步）：** 每步把参数误差乘 $(1 - \eta) = 0.97$、把超额损失乘 $0.97^2$，故一个 epoch 把超额损失缩小 $0.97^{64} \approx 1/7$（**每轮 $7\times$**）。
:::

::: {.col .fig}
@fig:ch02-lr-contraction-rate
:::
:::
:::

::: {.slide title="训练运行：指数衰减到噪声底"}
[实证验证]{.kicker}

运行 `train(lr=0.03)` 共 10 个 epoch，同时确认了每轮 $7\times$ 的指数斜率与理论噪声底处的走平：

::: {.cols .vc}
::: {.col}
@!linear-regression-scratch-the-training-run-1
:::

::: {.col .fig}
@!linear-regression-scratch-training-3
:::
:::

::: {.d2l-note}
在对数坐标图上，指数收敛 $(1 - \eta)^{64k}$ 呈现为一条向下的直线，持续 7 个 epoch，直到超额损失降到不可约噪声底 $\sigma^2/2 = 5 \times 10^{-5}$ 之下。
:::
:::

::: {.slide title="验证参数向 (2, −3.4) 与 4.2 的恢复"}
[参数精度检查]{.kicker}

::: {.cols .vc}
::: {.col}
@!linear-regression-scratch-training-4

- **统计误差 vs. 数值误差：** 学到的权重在 $\sim \sigma / \sqrt{n} \approx 3.2 \times 10^{-4}$ 内吻合 $(\mathbf{w}^*, b^*)$。
- **为何单看损失对 $10^{-3}$ 的漂移是盲的：** $5 \times 10^{-4}$ 的参数漂移只把验证损失抬高约 $4 \times 10^{-7}$（不足 $5 \times 10^{-5}$ 噪声底的 1%）。
:::

::: {.col .fig}
@fig:ch02-lr-param-recovery
:::
:::
:::

::: {.slide title="学习率稳定性：爬行 vs. 发散"}
[步长的界限]{.kicker}

::: {.cols .vc}
::: {.col}
@linear-regression-scratch-the-learning-rate

- **稳定性边界（$0 < \eta < 2/\mu_{\max}$）：** $\eta = 0.003$ 爬行（损失约 $2$–$3$）；$\eta \in \{0.03, 0.3\}$ 到达 $5 \times 10^{-5}$ 的底线；$\eta = 3 > 2$ 每步把误差乘 $1 - 3 = -2$，溢出为 `nan`。
:::

::: {.col .fig}
@fig:ch02-lr-lr-regimes
:::
:::
:::

::: {.slide title="概念自查：梯度、损失缩放与稳定性" only="pytorch"}
[检验你的理解]{.kicker}

用这三个场景检验你对训练循环机制的理解：

1. **忘了 `zero_grad()`：** 如果训练循环里漏掉 `param.grad.zero_()`，第 $t$ 步会从 `param` 中减去什么向量？迭代点在二次碗形上如何表现？
2. **求和损失 vs. 平均损失：** 设一个损失函数在 $|\mathcal{B}| = 32$ 的小批量上计算*和* $\sum_{i \in \mathcal{B}} (\hat{y}^{(i)} - y^{(i)})^2$ 而不除以 $2|\mathcal{B}|$。哪个学习率 $\eta$ 能复现我们 $\eta_{\textrm{scratch}} = 0.03$ 的从零实现的步子？
3. **重缩放特征后的稳定性：** 若把特征 $x_1$ 乘以 $10$（方差变为 $100$ 而非 $1$），最大稳定学习率 $\eta_{\max}$ 会怎样？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 不清零时，第 $t$ 步减去 $\eta \sum_{s=1}^t \mathbf{g}_s$（所有历史梯度的滚动和），相当于无折扣的动量，会冲过最小值并振荡不收敛。
2. 求和损失是从零实现损失的 $2|\mathcal{B}| = 64$ 倍，其梯度为 $64\mathbf{g}$；必须把学习率除以 $64$，得 $\eta = 0.03 / 64 \approx 4.69 \times 10^{-4}$。
3. $x_1$ 乘以 $10$ 使 Hessian $\mathbf{H} = \frac{1}{n}\mathbf{X}^\top\mathbf{X}$ 的最大特征值增大 $10^2 = 100$ 倍，稳定性上限 $\eta_{\max} = 2 / \mu_{\max}$ 缩小 $100\times$（从约 $2$ 降到约 $0.02$）。
:::
:::

::: {.slide title="概念自查：梯度、损失缩放与稳定性" except="pytorch"}
[检验你的理解]{.kicker}

用这两个场景检验你对训练循环机制的理解：

1. **求和损失 vs. 平均损失：** 设一个损失函数在 $|\mathcal{B}| = 32$ 的小批量上计算*和* $\sum_{i \in \mathcal{B}} (\hat{y}^{(i)} - y^{(i)})^2$ 而不除以 $2|\mathcal{B}|$。哪个学习率 $\eta$ 能复现我们 $\eta_{\textrm{scratch}} = 0.03$ 的从零实现的步子？
2. **重缩放特征后的稳定性：** 若把特征 $x_1$ 乘以 $10$（方差变为 $100$ 而非 $1$），最大稳定学习率 $\eta_{\max}$ 会怎样？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 求和损失是从零实现损失的 $2|\mathcal{B}| = 64$ 倍，其梯度为 $64\mathbf{g}$；必须把学习率除以 $64$，得 $\eta = 0.03 / 64 \approx 4.69 \times 10^{-4}$。
2. $x_1$ 乘以 $10$ 使 Hessian $\mathbf{H} = \frac{1}{n}\mathbf{X}^\top\mathbf{X}$ 的最大特征值增大 $10^2 = 100$ 倍，稳定性上限 $\eta_{\max} = 2 / \mu_{\max}$ 缩小 $100\times$（从约 $2$ 降到约 $0.02$）。
:::
:::

::: {.slide title="小结与要点"}
[小结]{.kicker}

| 训练阶段 | 数学操作 | 系统 / 实现防护 | 定量检查（$\sigma = 0.01, n = 1000$） |
|---|---|---|---|
| **1. 前向与损失** | $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b$，$L_{\mathcal{B}} = \frac{1}{2|\mathcal{B}|}\|\hat{\mathbf{y}} - \mathbf{y}\|_2^2$ | 把 `y` 重塑为 `(-1, 1)`，防止 `(B,) - (B, 1) -> (B, B)` 广播 | 初始损失 $\mathbb{E}[L(\mathbf{0}, 0)] \approx 16.6$ |
| **2. 反向传播** | $\nabla_{\mathbf{w}} L_{\mathcal{B}} = \frac{1}{|\mathcal{B}|}\mathbf{X}^\top(\hat{\mathbf{y}} - \mathbf{y})$ | 在 1 个批上把手算公式与 `autograd` 对照 | 最大差异 $\lesssim 10^{-7}$（`float32` 精度） |
| **3. SGD 更新** | $(\mathbf{w}, b) \leftarrow (\mathbf{w}, b) - \eta \nabla L_{\mathcal{B}}$ | 更新在 autograd 记录之外执行；只用当前梯度 | $0 < \eta < 2/\mu_{\max}$ 稳定；$\eta=0.03$ 每轮降损 $7\times$ |
| **4. 每轮重洗牌** | $\{0, \ldots, n-1\}$ 的均匀排列 | 每个 epoch 重建生成器，避免第 1 轮后耗尽 | 损失走平于 $\sigma^2/2 = 5 \times 10^{-5}$；$\|\hat{\mathbf{w}} - \mathbf{w}^*\|_\infty \lesssim 10^{-3}$ |

::: {.d2l-note}
**接下来（面向对象设计与简洁实现）：** 我们先把这个裸循环打包成可复用的 `Module`、`DataModule` 与 `Trainer` 类（`LinearRegressionScratch`），再换成高层框架层、MSE 损失与优化器（`LinearRegression`）。
:::
:::
