```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 数值稳定性与初始化
:label:`sec_numerical_stability`

在 :numref:`sec_mlp-implementation` 中，用 $\mathcal{N}(0, 0.01^2)$ 的权重初始化单隐藏层 MLP 曾造成第一个 epoch 的迟缓，但网络最终恢复并达到 $87\%$ 的准确率。如果我们用同样的 $\mathcal{N}(0, 0.01^2)$ 初始化堆叠*十*个宽度 $256$ 的隐藏层会怎样？十个 epoch 后，损失纹丝不动地停在 $\log 10 \approx 2.30$，准确率停在 $10\%$ 的随机猜测。反过来，若用 $\mathcal{N}(0, 1)$ 初始化权重，激活与梯度会大得天文数字，一次 SGD 更新就把权重抛得过远，下一次前向传播溢出为 `inf` 与 `NaN`。

正如 :numref:`sec_backprop` 所见，前向激活与反向梯度要穿过 $K$ 层网络中 $K$ 个权重与斜率矩阵的乘积。除非每层保持信号方差、把它的乘性因子保持在 $1$ 附近，信号要么指数*消失*为零，要么指数*爆炸*为无穷。本节中，我们量化逐层的方差传播，推导 *Xavier* 与 *He* 初始化，在 Fashion-MNIST 的 10 层 MLP 上验证它们，并证明初始权重为何必须*随机*才能打破隐藏单元之间的置换对称性。

```{.python .input #numerical-stability-and-init-numerical-stability-and-initialization}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #numerical-stability-and-init-numerical-stability-and-initialization}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #numerical-stability-and-init-numerical-stability-and-initialization}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #numerical-stability-and-init-numerical-stability-and-initialization}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```


## 消失与爆炸的梯度

### 跨层的乘积

在宽度 $h$、隐藏层 $\mathbf{Z}^{(k)} = \mathbf{H}^{(k-1)}\mathbf{W}^{(k)} + \mathbf{b}^{(k)}$、$\mathbf{H}^{(k)} = \phi(\mathbf{Z}^{(k)})$ 的 $K$ 层 MLP 中，:numref:`sec_backprop` 的反向递推把激活梯度向下传播一层：

$$
\frac{\partial L}{\partial \mathbf{H}^{(k-1)}} = \Bigl(\frac{\partial L}{\partial \mathbf{H}^{(k)}} \odot \phi'\bigl(\mathbf{Z}^{(k)}\bigr)\Bigr)\, \mathbf{W}^{(k)\top}.
$$
:eqlabel:`eq_grad-step`

把 :eqref:`eq_grad-step` 从顶层 $K - 1$ 展开到第 $k$ 层，把第 $k$ 层的梯度表示为 $K - 1 - k$ 个"矩阵—斜率"因子的乘积：

$$
\begin{aligned}
\frac{\partial L}{\partial \mathbf{H}^{(k)}} &= \frac{\partial L}{\partial \mathbf{H}^{(K-1)}}\;
\underbrace{\odot\, \phi'\bigl(\mathbf{Z}^{(K-1)}\bigr)\, \mathbf{W}^{(K-1)\top}}_{\textrm{layer } K-1} \\
&\quad \cdots\;
\underbrace{\odot\, \phi'\bigl(\mathbf{Z}^{(k+1)}\bigr)\, \mathbf{W}^{(k+1)\top}}_{\textrm{layer } k+1}.
\end{aligned}
$$
:eqlabel:`eq_grad-product`

对单个样本，设上游梯度行为 $\mathbf{g}'$、下游梯度行为 $\mathbf{g}$，跨过一个宽度 $h$ 的层、权重 $w_{ij}$ 独立同分布、均值 $0$ 方差 $\tau^2$，则每个坐标 $g_i = \sum_{j=1}^h w_{ij}\,\phi'(z_j)\,g'_j$ 的期望平方为（初始化处把权重、斜率与上游梯度近似视为独立）

$$
\begin{aligned}
\mathbb{E}[g_i^2] &= \sum_{j=1}^h \mathbb{E}[w_{ij}^2]\,\mathbb{E}[\phi'(z_j)^2]\,\mathbb{E}[(g'_j)^2] \\
&= \underbrace{h\, \tau^2\, \mathbb{E}\bigl[\phi'(z)^2\bigr]}_{\textrm{per-layer factor}}\, \mathbb{E}[(g'_j)^2].
\end{aligned}
$$
:eqlabel:`eq_grad-factor`

跨 $t$ 层，梯度的均方被乘上 $\big(h\,\tau^2\,\mathbb{E}[\phi'(z)^2]\big)^t$。对对称的预激活与 ReLU，$\phi'(z) \in \{0, 1\}$ 有一半时间为 $1$，故 $\mathbb{E}[\phi'(z)^2] = 1/2$，逐层乘子为 $\frac{1}{2}h\tau^2$。在宽度 $h = 256$ 处：

- 取 $\tau = 0.01$：乘子为 $256 \times 10^{-4} / 2 = 0.0128$，$9$ 跳之后梯度均方缩小 $0.0128^9 \approx 10^{-17}$ 倍（**梯度消失**）。
- 取 $\tau = 1$：乘子为 $256 \times 1 / 2 = 128$，$9$ 跳之后梯度均方膨胀 $128^9 \approx 10^{19}$ 倍（**梯度爆炸**）。
- 取 sigmoid 激活（$\sigma'(z) \leq 1/4$，故 $\mathbb{E}[\sigma'(z)^2] \leq 1/16$）：即便 $h\tau^2 = 1$，每层也至少把梯度均方缩小 $16$ 倍（:cite:`bengio1994learning`）。

让我们在初始化处、用 `moments` 在 10 层宽 256 的网络上直接验证这三个预测：

```{.python .input #numerical-stability-and-init-vanishing-gradients}
%%tab mxnet
def moments(phi, dphi, scale, depth=10, width=256, n=256):
    """Mean squares of the activations and of their gradients, per layer."""
    Ws = [scale * mnp.random.normal(size=(width, width))
          for _ in range(depth)]
    H, Zs, acts = mnp.random.normal(size=(n, width)), [], []
    for W in Ws:  # forward pass, keeping the pre-activations
        Zs.append(H @ W)
        H = phi(Zs[-1])
        acts.append(float((H ** 2).mean()))
    G, grads = mnp.random.normal(size=(n, width)), []  # dL/dH at the top
    for W, Z in zip(reversed(Ws), reversed(Zs)):  # backward pass
        grads.insert(0, float((G ** 2).mean()))
        G = (G * dphi(Z)) @ W.T  # dL/dH one layer down
    return acts, grads

relu = (npx.relu, lambda Z: (Z > 0).astype('float32'))
sigmoid = (npx.sigmoid, lambda Z: npx.sigmoid(Z) * (1 - npx.sigmoid(Z)))
```

```{.python .input #numerical-stability-and-init-vanishing-gradients}
%%tab pytorch
def moments(phi, dphi, scale, depth=10, width=256, n=256):
    """Mean squares of the activations and of their gradients, per layer."""
    Ws = [scale * torch.randn(width, width) for _ in range(depth)]
    H, Zs, acts = torch.randn(n, width), [], []
    for W in Ws:  # forward pass, keeping the pre-activations
        Zs.append(H @ W)
        H = phi(Zs[-1])
        acts.append(float((H ** 2).mean()))
    G, grads = torch.randn(n, width), []  # dL/dH at the top layer
    for W, Z in zip(reversed(Ws), reversed(Zs)):  # backward pass
        grads.insert(0, float((G ** 2).mean()))
        G = (G * dphi(Z)) @ W.T  # dL/dH one layer down
    return acts, grads

relu = (torch.relu, lambda Z: (Z > 0).float())
sigmoid = (torch.sigmoid, lambda Z: torch.sigmoid(Z) * (1 - torch.sigmoid(Z)))
```

```{.python .input #numerical-stability-and-init-vanishing-gradients}
%%tab tensorflow
def moments(phi, dphi, scale, depth=10, width=256, n=256):
    """Mean squares of the activations and of their gradients, per layer."""
    Ws = [scale * tf.random.normal((width, width)) for _ in range(depth)]
    H, Zs, acts = tf.random.normal((n, width)), [], []
    for W in Ws:  # forward pass, keeping the pre-activations
        Zs.append(H @ W)
        H = phi(Zs[-1])
        acts.append(float(tf.reduce_mean(H ** 2)))
    G, grads = tf.random.normal((n, width)), []  # dL/dH at the top layer
    for W, Z in zip(reversed(Ws), reversed(Zs)):  # backward pass
        grads.insert(0, float(tf.reduce_mean(G ** 2)))
        G = (G * dphi(Z)) @ tf.transpose(W)  # dL/dH one layer down
    return acts, grads

relu = (tf.nn.relu, lambda Z: tf.cast(Z > 0, tf.float32))
sigmoid = (tf.sigmoid, lambda Z: tf.sigmoid(Z) * (1 - tf.sigmoid(Z)))
```

```{.python .input #numerical-stability-and-init-vanishing-gradients}
%%tab jax
def moments(phi, dphi, scale, depth=10, width=256, n=256):
    """Mean squares of the activations and of their gradients, per layer."""
    Ws = [scale * jax.random.normal(d2l.get_key(), (width, width))
          for _ in range(depth)]
    H, Zs, acts = jax.random.normal(d2l.get_key(), (n, width)), [], []
    for W in Ws:  # forward pass, keeping the pre-activations
        Zs.append(H @ W)
        H = phi(Zs[-1])
        acts.append(float((H ** 2).mean()))
    G, grads = jax.random.normal(d2l.get_key(), (n, width)), []  # dL/dH
    for W, Z in zip(reversed(Ws), reversed(Zs)):  # backward pass
        grads.insert(0, float((G ** 2).mean()))
        G = (G * dphi(Z)) @ W.T  # dL/dH one layer down
    return acts, grads

relu = (jax.nn.relu, lambda Z: (Z > 0).astype(jnp.float32))
sigmoid = (jax.nn.sigmoid,
           lambda Z: jax.nn.sigmoid(Z) * (1 - jax.nn.sigmoid(Z)))
```

比较三种设置：$\tau = 0.01$ 的 ReLU（如 :numref:`sec_mlp-implementation`）、$\tau = 1$ 的 ReLU，以及 $\tau^2 = 1/256$ 的 sigmoid（故 $h\tau^2 = 1$，隔离出纯粹的激活衰减）。

```{.python .input #numerical-stability-and-init-exploding-gradients}
runs = {'ReLU, N(0, 0.01²)': moments(*relu, 0.01),
        'ReLU, N(0, 1)': moments(*relu, 1.0),
        'sigmoid, N(0, 1/256)': moments(*sigmoid, 1 / 16)}
for name, (acts, grads) in runs.items():
    print(f'{name}: gradient mean square at layer 1: {grads[0]:.1e}')
d2l.plot(list(range(1, 11)), [grads for acts, grads in runs.values()],
         'layer', 'mean square of gradient', legend=list(runs),
         yscale='log', figsize=(4.5, 3))
```


在对数竖轴上，三条曲线都是直线，斜率与分析乘子 :eqref:`eq_grad-factor` 相符（第 1 层处分别为 $10^{-17}$、$10^{19}$ 与 $5 \times 10^{-12}$）。

## 参数初始化

### Xavier 初始化
:label:`subsec_xavier`

如何选初始权重方差 $\tau^2$，使每层的乘子都等于 $1$？考虑线性层 $o_j = \sum_{i=1}^{n_{\textrm{in}}} x_i w_{ij}$，有 $n_{\textrm{in}}$ 个输入（层的*扇入*（fan-in））与 $n_{\textrm{out}}$ 个输出（*扇出*（fan-out）），权重 $w_{ij}$ 独立同分布、均值 $0$ 方差 $\tau^2$，输入 $x_i$ 不相关、均值 $0$ 方差 $\gamma^2$。前向传播中 $\mathbb{E}[o_j] = 0$，且

$$\mathrm{Var}[o_j] = \mathbb{E}[o_j^2] = \sum_{i=1}^{n_{\textrm{in}}} \mathbb{E}[x_i^2]\,\mathbb{E}[w_{ij}^2] = n_{\textrm{in}}\, \tau^2 \gamma^2.$$

要保持该层的前向方差，需要 $n_{\textrm{in}}\tau^2 = 1$。由 :eqref:`eq_grad-factor`（单位斜率），要保持反向梯度方差需要 $n_{\textrm{out}}\tau^2 = 1$。当 $n_{\textrm{in}} \neq n_{\textrm{out}}$ 时，*Xavier 初始化*（或 *Glorot 初始化*，:cite:`Glorot.Bengio.2010`）对两个扇数取平均：

$$\frac{1}{2}(n_{\textrm{in}} + n_{\textrm{out}})\,\tau^2 = 1 \quad \Longleftrightarrow \quad \tau^2 = \frac{2}{n_{\textrm{in}} + n_{\textrm{out}}},$$

权重既可从 $\mathcal{N}\!\left(0, \frac{2}{n_{\textrm{in}} + n_{\textrm{out}}}\right)$ 抽取，也可从方差匹配的均匀区间 $U\!\left(-\sqrt{\frac{6}{n_{\textrm{in}} + n_{\textrm{out}}}},\, \sqrt{\frac{6}{n_{\textrm{in}} + n_{\textrm{out}}}}\right)$ 抽取。Xavier 初始化是线性层与零中心单位斜率激活（如 $\tanh$）的标准选择。

### He 初始化
:label:`subsec_he_init`

对 ReLU 层，把对称零均值预激活 $z$ 的负半部分清零会把均方减半：$\mathbb{E}[\mathrm{ReLU}(z)^2] = \frac{1}{2}\mathbb{E}[z^2]$。由于 $\mathbb{E}[o_j^2] = n_{\textrm{in}}\tau^2\,\mathbb{E}[x_i^2]$ 对零均值独立权重成立、即便输入 $x_i = \mathrm{ReLU}(z_i)$ 均值为正，激活均方 $v^{(k)} = \mathbb{E}[(h_i^{(k)})^2]$ 跨 ReLU 层的演化是

$$v^{(k)} = \frac{1}{2}\, n_{\textrm{in}}\, \tau^2\, v^{(k-1)}.$$

要让 $v^{(k)} = v^{(k-1)}$ 跨深度不变，需把方差翻倍：

$$\tau^2 = \frac{2}{n_{\textrm{in}}}.$$

这就是 *He 初始化*（或 *Kaiming 初始化*，:cite:`He.Zhang.Ren.ea.2015`），ReLU 网络的默认选择（注意标准框架层常默认 $1/(3n_{\textrm{in}})$、$1/n_{\textrm{in}}$ 或 Xavier，除非显式要求 He）。

### 跨深度的激活、梯度与训练
:label:`subsec_variance_propagation`

先在 10 层的合成 ReLU 探针 `moments(*relu, ...)` 上比较 $\mathcal{N}(0, 0.01^2)$、Xavier（$\tau^2 = 1/256$）与 He（$\tau^2 = 2/256$）：

```{.python .input #numerical-stability-and-init-depth-sweep}
runs = {'N(0, 0.01²)': moments(*relu, 0.01),
        'Xavier': moments(*relu, (1 / 256) ** 0.5),
        'He': moments(*relu, (2 / 256) ** 0.5)}
for name, (acts, grads) in runs.items():
    print(f'{name}: activations at layer 10: {acts[-1]:.1e}, '
          f'gradient at layer 1: {grads[0]:.1e}')
d2l.plot(list(range(1, 11)), [acts for acts, grads in runs.values()],
         'layer', 'mean square of activations', legend=list(runs),
         yscale='log', figsize=(4.5, 3))
```

注意 $\mathcal{N}(0, 0.01^2)$ 把第 10 层激活压到约 $10^{-19}$，Xavier 在每个 ReLU 层把激活均方减半（到第 10 层约 $2^{-10} \approx 10^{-3}$），而 He 初始化让激活与梯度都保持在 $O(1)$ 附近。为看清这种方差传播如何支配真实训练，定义一个由逐层标准差规则 `std(n_in, n_out)` 参数化的 10 隐藏层 ReLU 分类器 `DeepMLP`：

```{.python .input #numerical-stability-and-init-training-a-deep-network-1}
%%tab mxnet
class DeepMLP(d2l.Classifier):
    """A deep MLP whose weights have the standard deviation std(n_in, n_out)."""
    def __init__(self, std, lr, depth=10, width=256):
        super().__init__()
        self.save_hyperparameters(ignore=['std'])
        sizes = [784] + [width] * depth + [10]
        self.net = nn.Sequential()
        for k, (n_in, n_out) in enumerate(zip(sizes[:-1], sizes[1:])):
            self.net.add(nn.Dense(
                n_out, activation='relu' if k < depth else None,
                weight_initializer=init.Normal(std(n_in, n_out))))
        self.net.initialize()
```

```{.python .input #numerical-stability-and-init-training-a-deep-network-1}
%%tab pytorch
class DeepMLP(d2l.Classifier):
    """A deep MLP whose weights have the standard deviation std(n_in, n_out)."""
    def __init__(self, std, lr, depth=10, width=256):
        super().__init__()
        self.save_hyperparameters(ignore=['std'])
        sizes = [784] + [width] * depth + [10]
        layers = [nn.Flatten()]
        for n_in, n_out in zip(sizes[:-1], sizes[1:]):
            layer = nn.Linear(n_in, n_out)
            nn.init.normal_(layer.weight, std=std(n_in, n_out))
            nn.init.zeros_(layer.bias)
            layers += [layer, nn.ReLU()]
        self.net = nn.Sequential(*layers[:-1])  # No ReLU after the logits
```

```{.python .input #numerical-stability-and-init-training-a-deep-network-1}
%%tab tensorflow
class DeepMLP(d2l.Classifier):
    """A deep MLP whose weights have the standard deviation std(n_in, n_out)."""
    def __init__(self, std, lr, depth=10, width=256):
        super().__init__()
        self.save_hyperparameters(ignore=['std'])
        sizes = [784] + [width] * depth + [10]
        self.net = tf.keras.models.Sequential([tf.keras.layers.Flatten()])
        for k, (n_in, n_out) in enumerate(zip(sizes[:-1], sizes[1:])):
            normal = tf.keras.initializers.RandomNormal(stddev=std(n_in, n_out))
            self.net.add(tf.keras.layers.Dense(
                n_out, activation='relu' if k < depth else None,
                kernel_initializer=normal))
```

```{.python .input #numerical-stability-and-init-training-a-deep-network-1}
%%tab jax
class DeepMLP(d2l.Classifier):
    """A deep MLP whose weights have the standard deviation std(n_in, n_out)."""
    def __init__(self, std, lr, depth=10, width=256, rngs=None):
        super().__init__()
        self.save_hyperparameters(ignore=['std', 'rngs'])
        rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
        sizes = [784] + [width] * depth + [10]
        layers = []
        for n_in, n_out in zip(sizes[:-1], sizes[1:]):
            normal = nnx.initializers.normal(std(n_in, n_out))
            layers += [nnx.Linear(n_in, n_out, kernel_init=normal, rngs=rngs),
                       nnx.relu]
        self.net = nnx.Sequential(*layers[:-1])  # No ReLU after the logits

    def forward(self, X):
        return self.net(X.reshape((X.shape[0], -1)))  # Flatten each image
```

三次运行共享完全相同的架构与超参数，只变 `std(n_in, n_out)`。比较它们的训练曲线与最终验证准确率。

```{.python .input #numerical-stability-and-init-training-a-deep-network-2}
inits = {'N(0, 0.01²)': lambda n_in, n_out: 0.01,
         'Xavier': lambda n_in, n_out: (2 / (n_in + n_out)) ** 0.5,
         'He': lambda n_in, n_out: (2 / n_in) ** 0.5}
data = d2l.FashionMNIST(batch_size=256)
losses = {}
for name, std in inits.items():
    trainer = d2l.Trainer(max_epochs=10, num_gpus=1)
    trainer.board.display = False
    trainer.fit(DeepMLP(std, lr=0.05), data)
    losses[name] = trainer.history['train_loss']
    print(f'{name}: validation accuracy {trainer.history["val_acc"][-1]:.2f}')
d2l.plot(list(range(1, 11)), list(losses.values()), 'epoch', 'training loss',
         legend=list(losses), figsize=(4.5, 3))
```


看 10 个 epoch 的训练曲线与我们的方差分析多么吻合：

- 在 $\mathcal{N}(0, 0.01^2)$ 下，第 10 层激活（约 $10^{-19}$）与第 1 层梯度（约 $10^{-17}$）彻底消失，训练损失冻在 $\log 10 \approx 2.30$，验证准确率停在 $10\%$。
- 在 Xavier 下，每个 ReLU 层损失一个 2 倍因子，信号缩小 $2^{-10} \approx 10^{-3}$，造成缓慢的第一轮，之后训练恢复到 $80\%$ 以上的准确率。
- 在 He 初始化下，激活与梯度在全部 10 层都保持在 1 的量级附近，训练从第一个 epoch 起平滑下降。

不过，初始化并不是深度的全部答案。方差论证只描述第 $0$ 步的网络：一旦 SGD 移动了权重，什么也保证不了 :eqref:`eq_grad-factor` 的逐层因子仍接近 $1$。因此几十上百层的网络依赖贯穿训练全程起作用的机制：归一化层（:numref:`sec_batch_norm`）在每一步重新缩放激活，残差连接（:numref:`sec_resnet`)给信号与梯度一条绕过每层的通路，梯度裁剪（:numref:`sec_rnn`）给偶发的爆炸梯度设上限。好的初始化让训练起步，这些机制让信号此后保持良好缩放。

## 隐藏单元间的对称性

为什么初始权重必须*随机*，而不是把 $\mathbf{W}^{(1)}$ 的每个元素都设成确定常数 $c = \sqrt{2 / n_{\textrm{in}}}$？因为同一层内的隐藏单元是置换对称的：若 $\mathbf{W}^{(1)}$ 的所有列初始相同（$\mathbf{W}^{(2)}$ 的所有行也初始相同），则每个隐藏单元计算相同的前向激活、收到相同的反向梯度、永远走相同的 SGD 更新步，把 256 单元的一层坍缩成一个有效神经元。在 16 单元的层上验证：常数 He 尺度的权重给出完全相同的梯度列（单元间差异 `0.00`），而随机 He 尺度的权重给每个单元不同的梯度方向：

```{.python .input #numerical-stability-and-init-symmetry-among-hidden-units}
%%tab mxnet
def hidden_grad(W1, W2, X, y):
    """Gradient of the squared loss with respect to the hidden weights."""
    W1 = W1.copy()
    W1.attach_grad()
    with autograd.record():
        L = ((npx.relu(X @ W1) @ W2 - y) ** 2).mean() / 2
    L.backward()
    return W1.grad

d, h = 20, 16
X, y = mnp.random.normal(size=(64, d)), mnp.random.normal(size=(64, 1))
c, c_out = (2 / d) ** 0.5, (1 / h) ** 0.5
inits = {'constant': (mnp.full((d, h), c), mnp.full((h, 1), c_out)),
         'random': (c * mnp.random.normal(size=(d, h)),
                    c_out * mnp.random.normal(size=(h, 1)))}
for name, (W1, W2) in inits.items():
    G = hidden_grad(W1, W2, X, y)
    print(f'{name}: largest difference between two hidden units '
          f'{float(mnp.abs(G - G[:, :1]).max()):.2f}')
```

```{.python .input #numerical-stability-and-init-symmetry-among-hidden-units}
%%tab pytorch
def hidden_grad(W1, W2, X, y):
    """Gradient of the squared loss with respect to the hidden weights."""
    W1 = W1.clone().requires_grad_(True)
    L = ((torch.relu(X @ W1) @ W2 - y) ** 2).mean() / 2
    L.backward()
    return W1.grad

d, h = 20, 16
X, y = torch.randn(64, d), torch.randn(64, 1)
c, c_out = (2 / d) ** 0.5, (1 / h) ** 0.5
inits = {'constant': (torch.full((d, h), c), torch.full((h, 1), c_out)),
         'random': (c * torch.randn(d, h), c_out * torch.randn(h, 1))}
for name, (W1, W2) in inits.items():
    G = hidden_grad(W1, W2, X, y)
    print(f'{name}: largest difference between two hidden units '
          f'{float((G - G[:, :1]).abs().max()):.2f}')
```

```{.python .input #numerical-stability-and-init-symmetry-among-hidden-units}
%%tab tensorflow
def hidden_grad(W1, W2, X, y):
    """Gradient of the squared loss with respect to the hidden weights."""
    W1 = tf.Variable(W1)
    with tf.GradientTape() as tape:
        L = tf.reduce_mean((tf.nn.relu(X @ W1) @ W2 - y) ** 2) / 2
    return tape.gradient(L, W1)

d, h = 20, 16
X, y = tf.random.normal((64, d)), tf.random.normal((64, 1))
c, c_out = (2 / d) ** 0.5, (1 / h) ** 0.5
inits = {'constant': (tf.fill((d, h), c), tf.fill((h, 1), c_out)),
         'random': (c * tf.random.normal((d, h)),
                    c_out * tf.random.normal((h, 1)))}
for name, (W1, W2) in inits.items():
    G = hidden_grad(W1, W2, X, y)
    print(f'{name}: largest difference between two hidden units '
          f'{float(tf.reduce_max(tf.abs(G - G[:, :1]))):.2f}')
```

```{.python .input #numerical-stability-and-init-symmetry-among-hidden-units}
%%tab jax
def hidden_grad(W1, W2, X, y):
    """Gradient of the squared loss with respect to the hidden weights."""
    L = lambda W1: ((jax.nn.relu(X @ W1) @ W2 - y) ** 2).mean() / 2
    return jax.grad(L)(W1)

d, h = 20, 16
X = jax.random.normal(d2l.get_key(), (64, d))
y = jax.random.normal(d2l.get_key(), (64, 1))
c, c_out = (2 / d) ** 0.5, (1 / h) ** 0.5
inits = {'constant': (jnp.full((d, h), c), jnp.full((h, 1), c_out)),
         'random': (c * jax.random.normal(d2l.get_key(), (d, h)),
                    c_out * jax.random.normal(d2l.get_key(), (h, 1)))}
for name, (W1, W2) in inits.items():
    G = hidden_grad(W1, W2, X, y)
    print(f'{name}: largest difference between two hidden units '
          f'{float(jnp.abs(G - G[:, :1]).max()):.2f}')
```


## 小结

在宽度 $h$、初始权重方差 $\tau^2$ 的 $K$ 层 MLP 中，每层把激活与梯度的均方大约乘上 $h\tau^2\,\mathbb{E}[\phi'(z)^2]$；除非该因子接近 $1$，信号随深度指数消失或爆炸。Xavier 初始化取 $\tau^2 = 2/(n_{\textrm{in}} + n_{\textrm{out}})$ 以在协变量偏移下平衡前向与后向方差，适用于线性与 $\tanh$ 层；He 初始化把方差翻倍到 $\tau^2 = 2/n_{\textrm{in}}$，抵消 ReLU 清零负半轴的效应，使深层 ReLU 堆叠从第一个 epoch 起就能干净训练。由于同层隐藏单元置换对称，权重还必须独立随机抽取而不能设成常数；否则每个单元收到完全相同的梯度与更新。第 $0$ 步之外，更深的架构需要配上方差保持初始化的归一化层与残差连接，让信号在权重演化中保持良好缩放。

## 练习

1. **谱范数界。** 对单个样本（写成列向量），:eqref:`eq_grad-step` 把第 $k$ 层之上的梯度 $\mathbf{g}'$ 乘以矩阵 $\mathbf{M}^{(k)} = \mathbf{W}^{(k)} \operatorname{diag}\bigl(\phi'(\mathbf{z}^{(k)})\bigr)$，其中 $\operatorname{diag}(\cdot)$ 把向量的元素放到其余为零的矩阵的对角上，故 :eqref:`eq_grad-product` 的梯度是 $K - 1 - k$ 个这样的矩阵之积再乘以顶层的梯度。谱范数（最大奇异值）是次乘性的：$\|\mathbf{A}\mathbf{B}\|_2 \le \|\mathbf{A}\|_2 \|\mathbf{B}\|_2$。
    1. 从定义 $\|\mathbf{A}\|_2 = \max_{\mathbf{x} \neq 0} \|\mathbf{A}\mathbf{x}\| / \|\mathbf{x}\|$ 出发证明次乘性。
    1. 用它把梯度的范数用各因子范数 $\|\mathbf{M}^{(k)}\|_2$ 界住。对这些范数加什么条件能让界不随深度几何增长？
    1. 这只是上界。解释为什么上一问的条件能排除爆炸梯度却排除不了消失梯度，并给出两个满足该条件且取等号、但乘积谱范数严格小于 1 的 $2 \times 2$ 矩阵。
1. **其他对称性。** 置换隐藏单元并非唯一让 MLP 函数不变的参数改动。考虑单隐藏层 MLP，隐藏单元 $j$ 有入边权重 $\mathbf{w}_j$、偏置 $b_j$、出边权重 $\mathbf{v}_j$。
    1. 证明对 $\alpha > 0$ 有 $\textrm{ReLU}(\alpha z) = \alpha\, \textrm{ReLU}(z)$。用该恒等式说明：把 $(\mathbf{w}_j, b_j, \mathbf{v}_j)$ 换成 $(\alpha \mathbf{w}_j, \alpha b_j, \mathbf{v}_j / \alpha)$ 不改变 ReLU 网络的函数。
    1. 找出单个隐藏单元参数的一种变换，使 $\tanh$ 网络的函数不变。
    1. 相同的隐藏单元是置换的不动点，从该不动点出发的梯度下降永远停在原地。找出被上一问变换保持不变的单元参数。然后证明：若 $\tanh$ 网络的全部权重与偏置都初始化为零，则每一步梯度下降都只改变输出偏置。

    *改编自 Simon Prince，
    [Understanding Deep Learning](https://udlbook.github.io/udlbook/)，习题 3.5、4.3 与 7.15。*
1. **扇入对平均扇数。** 跟随 :citet:`He.Zhang.Ren.ea.2015`，考虑 $K$ 层的线性网络：层 $k$ 把 $n_{k-1}$ 个输入映到 $n_k$ 个输出，权重方差 $\tau_k^2$。由 :numref:`subsec_xavier` 的计算，层 $k$ 把前向信号的方差乘 $n_{k-1}\tau_k^2$、把反向信号的方差乘 $n_k\tau_k^2$。
    1. 每层取 $\tau_k^2 = 1/n_{k-1}$。证明前向方差保持，且反向方差在任意深度处总共变化 $n_K / n_0$ 倍。
    1. 设宽度按 $100, 400, 100, 400, \ldots$ 交替，每层用 Xavier 初始化。算出 $100 \to 400 \to 100$ 的一对层把前向方差乘多少倍，50 对之后又是多少倍。
    1. 对每一种宽度序列，哪条规则能把两个方差都保持在初值的与深度无关的倍数之内？

1. **ReLU 下的方差。** ● :numref:`subsec_he_init` 的推导追踪的是均方 $\mathbb{E}[\textrm{ReLU}(z)^2]$ 而非方差，因为下一层的预激活 $o = \sum_i x_i w_i$（输入 $x_i = \textrm{ReLU}(z_i)$、权重独立零均值）满足 $\textrm{Var}[o] = n_\textrm{in}\tau^2 \mathbb{E}[x_i^2]$，与 $x_i$ 的均值无关。
    1. 对 $z \sim \mathcal{N}(0, \nu^2)$，计算 $\mathbb{E}[\textrm{ReLU}(z)]$ 与 $\textrm{Var}[\textrm{ReLU}(z)]$，并证明方差是 $\left(\tfrac{1}{2} - \tfrac{1}{2\pi}\right)\nu^2$ 而非 $\tfrac{1}{2}\nu^2$。
    1. 一个诱人的捷径是在 Xavier 的计算中把 $\mathbb{E}[x_i^2]$ 换成 $\textrm{Var}[x_i]$。证明该捷径给出的不是 $2/n_\textrm{in}$，而是 $\tau^2 = 2 / \bigl(n_\textrm{in}(1 - 1/\pi)\bigr)$。算出这样初始化的每个 ReLU 层实际把均方乘多少倍，以及五十层后的总倍数。
1. [code] **Tanh 网络。** ● 用 $\tanh$ 替代 ReLU、Xavier 初始化、五十层，重复 :numref:`subsec_variance_propagation` 的测量。此时每层把输入均方 $m$ 映到 $m' = \mathbb{E}[\tanh(z)^2]$，其中 $z$ 近似 $\mathcal{N}(0, m)$。
    1. 用小 $z$ 时的 $\tanh(z)^2 \approx z^2 - \tfrac{2}{3}z^4$ 证明 $m' \approx m - 2m^2$。跨许多层，均方是保持不变、几何衰减，还是更慢地衰减？证明 $k$ 大时第 $k$ 层的均方约为 $1/(2k)$。
    1. 把测得的均方对层数画在对数轴上检验该预测。梯度怎么样？

:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/103)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/104)
:end_tab:

:begin_tab:`tensorflow`
[Discussions](https://d2l.discourse.group/t/235)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/17986)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §4.4]{.kicker}

数值稳定性与保方差的初始化<br>**消失与爆炸的乘积 · 逐层方差缩放 · Xavier 与 He 初始化 · 对称性破缺**
:::
:::

::: {.slide title="为何 10 层 MLP 用 N(0, 0.01²) 或 N(0, 1) 都会失败"}
[深度瓶颈]{.kicker}

::: {.cols .vc}
::: {.col}
- **太小（$\mathcal{N}(0, 0.01^2)$）：** 跨 $9$ 跳宽度 $h = 256$ 的隐藏层，梯度均方缩小 $10^{-17}$，损失冻在 $\log 10 \approx 2.30$（$10\%$ 的随机猜测）。
- **太大（$\mathcal{N}(0, 1)$）：** 跨 $9$ 跳，梯度均方爆炸 $10^{19}$；更深的堆叠超过 $3.4 \times 10^{38}$ 便溢出 `float32` 为 `inf`/`NaN`，第 $1$ 步就完。
- **保方差原则：** 前向激活与反向梯度都必须从第 $0$ 步起在每层维持 $O(1)$ 的方差。
:::

::: {.col .fig .big}
@fig:ch04-mlp-depth-regimes
:::
:::
:::

::: {.slide title="反向梯度是层矩阵的乘积"}
[消失与爆炸的乘积]{.kicker}

::: {.cols .vc}
::: {.col}
$$\frac{\partial L}{\partial \mathbf{H}^{(k-1)}} = \Bigl(\frac{\partial L}{\partial \mathbf{H}^{(k)}} \odot \phi'\bigl(\mathbf{Z}^{(k)}\bigr)\Bigr)\, \mathbf{W}^{(k)\top}$$

- **跨深度的矩阵乘积：** 从第 $K-1$ 层展开到第 $k$ 层，要乘 $t = K - 1 - k$ 个"矩阵—斜率"算子 $\odot\,\phi'(\mathbf{Z}^{(l)})\mathbf{W}^{(l)\top}$。
- **指数级敏感：** 每层哪怕 $10\%$ 的漂移，跨 $50$ 层也复合成 $0.9^{50} \approx 0.005$（消失）或 $1.1^{50} \approx 117$（爆炸）。
:::

::: {.col .fig}
@fig:ch04-mlp-product-chain
:::
:::
:::

::: {.slide title="逐层梯度方差乘子：hτ²𝔼[φ′(z)²]"}
[解析的方差缩放]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbb{E}[g_i^2] = \underbrace{h\, \tau^2\, \mathbb{E}\bigl[\phi'(z)^2\bigr]}_{\textrm{per-layer multiplier}}\, \mathbb{E}[(g'_j)^2]$$

- **ReLU（$\mathbb{E}[\phi'(z)^2] = 1/2$）：** $h = 256$ 时，$\tau = 0.01$ 每层把方差乘 $0.0128\times$（$9$ 跳后 $10^{-17}$），$\tau = 1$ 每层乘 $128\times$（$9$ 跳后 $10^{19}$）。
- **Sigmoid（$\mathbb{E}[\sigma'(z)^2] \le 1/16$）：** 即便 $h\tau^2 = 1$，方差每层也至少缩 $16\times$（$9$ 跳后 $\le 1.5 \times 10^{-11}$）。
:::

::: {.col .fig}
@fig:ch04-mlp-variance-multiplier
:::
:::
:::

::: {.slide title="跨 10 层的实测验证"}
[测量消失与爆炸的梯度]{.kicker}

::: {.cols .vc}
::: {.col}
- **设置：** 初始化处、10 层宽 256 网络的激活与梯度均方，对应我们的三种形态。
- **对数轴上精确的指数直线：** 每层把均方乘一个常数因子，在半对数图上成直线。
- **第 1 层的预测 vs. 实测：**
  - ReLU，$\tau = 0.01$：约 $10^{-17}$（消失）
  - ReLU，$\tau = 1$：约 $10^{19}$（爆炸）
  - Sigmoid，$\tau = 1/16$：约 $5 \times 10^{-12}$
:::

::: {.col .fig}
@!numerical-stability-and-init-exploding-gradients
:::
:::
:::

::: {.slide title="为什么即便缩放了权重，sigmoid 仍会消失"}
[消失与爆炸的机制]{.kicker}

::: {.cols .vc}
::: {.col}
- **Sigmoid 的两难：** 由 $\sigma'(z) \le 1/4$，取 $h\tau^2 = 1$ 每层把梯度方差除以 $\ge 16$；而放大权重（$h\tau^2 \ge 16$）又把预激活 $z$ 推进饱和尾部（$|z| \gg 3$），那里 $\sigma'(z) \to 0$ 得更快。
- **爆炸梯度毁掉步长条件：** 当第 1 层的梯度比第 10 层大 $10^9\times$，没有任何单个学习率 $\eta$ 能同时训练这两层。
:::

::: {.col .fig .big}
@fig:ch04-mlp-sigmoid-dilemma
:::
:::
:::

::: {.slide title="前向与后方差的平衡：Xavier 初始化"}
[Xavier（Glorot）初始化]{.kicker}

::: {.cols .vc}
::: {.col}
$$\begin{aligned}\mathrm{Var}[o_j] &= \bigl(n_{\textrm{in}}\,\tau^2\bigr)\,\gamma^2, \\ \mathrm{Var}[g_i] &= \bigl(n_{\textrm{out}}\,\tau^2\bigr)\,\mathrm{Var}[g'_j]\end{aligned}$$

- **双重保持判据：** 前向方差保持要求 $n_{\textrm{in}}\tau^2 = 1$；反向梯度保持要求 $n_{\textrm{out}}\tau^2 = 1$。
- **Xavier 折中（Glorot & Bengio, 2010）：** 对两个扇数取平均 $\frac{1}{2}(n_{\textrm{in}} + n_{\textrm{out}})\tau^2 = 1 \implies \tau^2 = \frac{2}{n_{\textrm{in}} + n_{\textrm{out}}}$。
:::

::: {.col .fig}
@fig:ch04-mlp-xavier-balance
:::
:::
:::

::: {.slide title="ReLU 网络的 He（Kaiming）初始化"}
[He 初始化]{.kicker}

::: {.cols .vc}
::: {.col}
$$v^{(k)} = \frac{1}{2}\, n_{\textrm{in}}\, \tau^2\, v^{(k-1)} \quad \Longrightarrow \quad \tau^2 = \frac{2}{n_{\textrm{in}}}$$

- **ReLU 把二阶矩减半：** 把对称零均值预激活 $z$ 的负半部分清零，得 $\mathbb{E}[\mathrm{ReLU}(z)^2] = \frac{1}{2}\mathbb{E}[z^2]$。
- **He / Kaiming 法则（He 等, 2015）：** 把权重方差翻倍到 $\tau^2 = 2 / n_{\textrm{in}}$，使 $\frac{1}{2}n_{\textrm{in}}\tau^2 = 1$ 在任意深的 ReLU 堆叠上成立。
:::

::: {.col .fig}
@fig:ch04-mlp-he-relu-halving
:::
:::
:::

::: {.slide title="跨 10 个 ReLU 层的实测激活方差"}
[深度中的 Xavier vs. He]{.kicker}

::: {.cols .vc}
::: {.col}
- **设置：** 三种初始化下、10 个宽度 $h = 256$ 的 ReLU 层；Xavier 与 He 每层相差 2 倍。
- **$\mathcal{N}(0, 0.01^2)$：** 到第 10 层坍缩到约 $10^{-19}$。
- **Xavier（$\tau^2 = 1/h$）：** 每个 ReLU 层损失 $1/2$ 倍，跨 10 层衰减 $2^{-10} \approx 10^{-3}$。
- **He（$\tau^2 = 2/h$）：** 激活均方与反向梯度均方在全部 10 层都保持在 $1$ 附近、约 2 倍以内。
:::

::: {.col .fig}
@!numerical-stability-and-init-depth-sweep
:::
:::
:::

::: {.slide title="构建 10 层参数化的 DeepMLP"}
[深网络构建]{.kicker}

为检验初始权重的尺度如何决定可训练性，`DeepMLP(std, lr, depth=10, width=256)` 堆叠 $10$ 个隐藏 ReLU 层（$784 \to 256 \times 10 \to 10$），每层以标准差 `std(n_in, n_out)` 初始化：

@-numerical-stability-and-init-training-a-deep-network-1
:::

::: {.slide title="在 Fashion-MNIST 上训练 10 层 MLP"}
[对真实训练的冲击]{.kicker}

::: {.cols .vc}
::: {.col}
- **设置：** 10 隐藏层 ReLU 的 `DeepMLP`（$784 \to 256 \times 10 \to 10$），Fashion-MNIST 上 $\eta = 0.05$ 训 10 个 epoch。
- **$\mathcal{N}(0, 0.01^2)$：** 完全训不动——损失平躺在 $\log 10 \approx 2.30$（准确率 $10\%$）。
- **Xavier：** 第 1 个 epoch 起步慢（因 $2^{-10}$ 的信号衰减），之后恢复到 $80\%$ 以上的准确率。
- **He 初始化：** 训练损失从第 1 个 epoch 起陡降，干净地达到 $85$–$87\%$ 的验证准确率。
:::

::: {.col .fig}
@!numerical-stability-and-init-training-a-deep-network-2
:::
:::
:::

::: {.slide title="当心：框架默认初始化器很少是 He" only="pytorch"}
[框架默认陷阱]{.kicker}

标准框架线性层*并不*默认 He 初始化——在深层的朴素 ReLU 堆叠中放任默认值会导致信号的渐进衰减：

| 框架层 | 内置默认分布 | 权重方差 $\tau^2$ | ReLU 乘子 $\frac{1}{2}h\tau^2$（$h = 256$） |
|:--|:--|--:|--:|
| **PyTorch** `nn.Linear` | $U(-1/\sqrt{n_{\textrm{in}}}, 1/\sqrt{n_{\textrm{in}}})$ | $\frac{1}{3 n_{\textrm{in}}}$ | 每层 $\frac{1}{6} \approx 0.167$ |
| **显式 He 正态** | $\mathcal{N}(0, 2/n_{\textrm{in}})$ | $\frac{2}{n_{\textrm{in}}}$ | **每层 $1.000$** |
:::

::: {.slide title="当心：框架默认初始化器很少是 He" only="tensorflow"}
[框架默认陷阱]{.kicker}

标准框架线性层*并不*默认 He 初始化——在深层的朴素 ReLU 堆叠中放任默认值会导致信号的渐进衰减：

| 框架层 | 内置默认分布 | 权重方差 $\tau^2$ | ReLU 乘子 $\frac{1}{2}h\tau^2$（$h = 256$） |
|:--|:--|--:|--:|
| **TensorFlow** `Dense` | Glorot 均匀（$n_{\textrm{in}} = n_{\textrm{out}} = h$） | $\frac{1}{n_{\textrm{in}}}$ | 每层 $\frac{1}{2} = 0.500$ |
| **显式 He 正态** | $\mathcal{N}(0, 2/n_{\textrm{in}})$ | $\frac{2}{n_{\textrm{in}}}$ | **每层 $1.000$** |
:::

::: {.slide title="当心：框架默认初始化器很少是 He" only="jax"}
[框架默认陷阱]{.kicker}

标准框架线性层*并不*默认 He 初始化——在深层的朴素 ReLU 堆叠中放任默认值会导致信号的渐进衰减：

| 框架层 | 内置默认分布 | 权重方差 $\tau^2$ | ReLU 乘子 $\frac{1}{2}h\tau^2$（$h = 256$） |
|:--|:--|--:|--:|
| **JAX / Flax** `nnx.Linear` | LeCun 正态 $\mathcal{N}(0, 1/n_{\textrm{in}})$ | $\frac{1}{n_{\textrm{in}}}$ | 每层 $\frac{1}{2} = 0.500$ |
| **显式 He 正态** | $\mathcal{N}(0, 2/n_{\textrm{in}})$ | $\frac{2}{n_{\textrm{in}}}$ | **每层 $1.000$** |
:::

::: {.slide title="当心：框架默认初始化器很少是 He" only="mxnet"}
[框架默认陷阱]{.kicker}

标准框架线性层*并不*默认 He 初始化——在深层的朴素 ReLU 堆叠中放任默认值会导致信号的渐进衰减：

| 框架层 | 内置默认分布 | 权重方差 $\tau^2$ | ReLU 乘子 $\frac{1}{2}h\tau^2$（$h = 256$） |
|:--|:--|--:|--:|
| **MXNet** `nn.Dense` | 均匀 $U(-0.07, 0.07)$ | $\frac{0.07^2}{3} \approx 0.00163$ | 每层约 $0.209$ |
| **显式 He 正态** | $\mathcal{N}(0, 2/n_{\textrm{in}})$ | $\frac{2}{n_{\textrm{in}}}$ | **每层 $1.000$** |
:::

::: {.slide title="对称性破缺：权重为何不能是常数"}
[置换对称性]{.kicker}

为什么不把 $\mathbf{W}^{(1)}$ 的每个元素确定性地设为常数 $c = \sqrt{2/n_{\textrm{in}}}$——它恰有 He 的均方 $c^2 = 2/n_{\textrm{in}}$？

@!numerical-stability-and-init-symmetry-among-hidden-units

- **置换不变性：** 置换 $\mathbf{W}^{(1)}$ 的列与 $\mathbf{W}^{(2)}$ 的对应行，MLP 的输出不变。
- **SGD 的确定不动点：** 若 $\mathbf{W}^{(1)}$ 所有列初始相同（$c$）、$\mathbf{W}^{(2)}$ 所有行初始相同（$c_{\textrm{out}}$），每个隐藏单元收到相同的梯度（上文差异 `0.00`）并永远保持相同，宽度 $h$ 退化为 $1$ 个有效单元。
:::

::: {.slide title="训练中仅靠初始化治不了的事"}
[初始化的局限]{.kicker}

::: {.cols .vc}
::: {.col}
- **第 1 步之后的相关性漂移：** $\mathrm{Var}[o_j] = n_{\textrm{in}}\tau^2\gamma^2$ 假设第 $0$ 步的权重与输入独立；SGD 一更新 $\mathbf{W}^{(k)}$，各层增益便会漂离 $1$。
- **ReLU 的缩放对称性：** 由 $\mathrm{ReLU}(\alpha z) = \alpha\,\mathrm{ReLU}(z)$（$\alpha > 0$），把入边权重乘 $\alpha$、出边权重乘 $1/\alpha$ 保持函数不变，却扭曲梯度范数。
- **深层架构的稳定器（$K \ge 50$）：** 把 He/Xavier 初始化与 **BatchNorm / LayerNorm** 及**残差跳连**结合。
:::

::: {.col .fig .big}
@fig:ch04-mlp-init-limits
:::
:::
:::

::: {.slide title="概念自查：初始化尺度与对称性"}
[检查]{.kicker}

检验你对方差传播与对称性破缺的理解：

1. **He 尺度计算：** 对我们 Fashion-MNIST ReLU MLP 的第一层（$n_{\textrm{in}} = 784 \to n_{\textrm{out}} = 256$），Xavier 与 He 各规定多大的权重标准差 $\tau$？
2. **Leaky ReLU 初始化：** 设某隐藏层用 Leaky ReLU $\phi(z) = \max(z, \alpha z)$（$\alpha = 0.1$）。对对称零均值 $z$，$\mathbb{E}[\phi'(z)^2]$ 是多少？保均方的权重方差 $\tau^2$ 是多少？
3. **偏置的对称性破缺：** 若所有权重从零出发（$\mathbf{W}^{(1)} = \mathbf{0}, \mathbf{W}^{(2)} = \mathbf{0}$），把 $\mathbf{b}^{(1)}$ 初始化成互不相同的随机数能在第 1 步打破隐藏单元对称性吗？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **第一层 $\tau$：** Xavier 给 $\tau = \sqrt{2/(784 + 256)} = \sqrt{2/1040} \approx 0.0439$；He 给 $\tau = \sqrt{2/784} = 1/19.8 \approx 0.0505$（比 $0.01$ 大 $5\times$）。
2. **Leaky ReLU：** $z > 0$（概率 $1/2$）时 $\phi'(z)^2 = 1$，$z < 0$（概率 $1/2$）时为 $\alpha^2$，故 $\mathbb{E}[\phi'(z)^2] = \frac{1 + \alpha^2}{2}$，$\tau^2 = \frac{2}{(1 + \alpha^2)n_{\textrm{in}}}$。
3. **零权重：** 若 $\mathbf{W}^{(2)} = \mathbf{0}$，则 $\partial L / \partial \mathbf{H} = (\partial L / \partial \mathbf{O})\mathbf{W}^{(2)\top} = \mathbf{0}$，于是第 1 步上*所有*隐藏单元的 $\partial L / \partial \mathbf{W}^{(1)} = \mathbf{0}$，与 $\mathbf{b}^{(1)}$ 无关。随机权重不可或缺。
:::
:::

::: {.slide title="小结：数值稳定性与初始化"}
[要点]{.kicker}

| 初始化 / 形态 | 权重方差 $\tau^2$ | 逐层乘子（ReLU） | 10 层信号缩放 | 深度学习角色与行为 |
|:--|:--|--:|--:|:--|
| **小常数 $\mathcal{N}(0, 0.01^2)$** | $10^{-4}$ | $\frac{1}{2}h(10^{-4}) = 0.0128$ | 约 $10^{-17}$（消失） | 冻死早期层；10 层 MLP 卡在 $\log 10$ |
| **大常数 $\mathcal{N}(0, 1)$** | $1$ | $\frac{1}{2}h(1) = 128$ | 约 $10^{19}$（爆炸） | `float32` 溢出为 `inf`/`NaN` 或使 SGD 失稳 |
| **Sigmoid（$\sigma(z)$）** | $1/n_{\textrm{in}}$ | $\mathbb{E}[\sigma'(z)^2] \le 1/16$ | $\le 16^{-9} \approx 10^{-11}$ | 斜率 $\le 1/4$ 加尾部饱和导致梯度消失 |
| **Xavier / Glorot** | $\frac{2}{n_{\textrm{in}} + n_{\textrm{out}}}$ | ReLU 上 $\frac{1}{2}$；$\tanh$ 上 $1$ | ReLU 上 $2^{-10} \approx 10^{-3}$ | 线性层、$\tanh$ 与注意力投影层的标准选择 |
| **He / Kaiming** | $\frac{2}{n_{\textrm{in}}}$ | $\frac{1}{2}n_{\textrm{in}}\bigl(\frac{2}{n_{\textrm{in}}}\bigr) = 1$ | 全层约 $1.0$ | ReLU/GELU 网络的标准；深层即刻可训练 |
| **常数权重（$w_{ij} = c$）** | $c^2 = 2/n_{\textrm{in}}$ | 保范数，秩 $1$ | 所有列相同 | 无法打破置换对称；$h$ 个单元只当一个用 |
:::

