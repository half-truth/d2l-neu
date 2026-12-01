```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 卷积网络的现代训练配方
:label:`sec_training_recipes`

贯穿本章，我们一直努力在每个小节内保持训练过程不变，以便把精度差异归因于架构。
即便在这些受控条件下，仅仅改变峰值学习率就能使 VGG 的精度波动 1.5 个百分点
（:numref:`sec_blocks`）。已发表的基准往往远没有这么受控：一个新提出的网络用最新
的优化和正则化技巧训练，然后与一个多年前的论文中抄来精度的经典基线比较。一个报
道的突破中，究竟有多少来自*训练配方*（优化器、学习率调度、数据增强、正则化和训
练时长），而不是架构本身？

ResNet-50——我们在 :numref:`sec_resnet` 中构建的 ResNet-18 的更深的兄弟——给出
了一个惊人的答案。:citet:`wightman2021resnet` 没有改动 2015 年架构的任何一层，
只用 2020 年代早期的训练实践重新训练 ResNet-50，就把它的 ImageNet top-1 精度从
76.1% 提升到 80.4%——一个纯粹由训练配方驱动的 4.3 个百分点的跃升。这一增益可与
这些年发表的许多新架构声称的改进相媲美甚至超越。因此，每当一篇论文声称以两点优
势超过一个用过时配方训练的基线时，我们无法判断功劳属于架构还是配方。

在本节中，我们考察 2015 到 2022 年间发生了什么变化，用几行代码实现每个核心要素，
并以经典和现代两种配方训练同一个 ResNet-18，直接观察差别。这些技术没有一个与卷
积绑定：完全相同的工具箱支撑着现代 Transformer 训练，使其成为现代深度学习实践的
通用基础。

```{.python .input #training-recipes-training-recipes-matter}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #training-recipes-training-recipes-matter}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #training-recipes-training-recipes-matter}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #training-recipes-training-recipes-matter}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #training-recipes-modern-training-recipes-for-convnets-1}
%%tab mxnet
import mxnet as mx
import random
```

```{.python .input #training-recipes-modern-training-recipes-for-convnets-1}
%%tab pytorch
import random
```

## 2015 到 2022 年的训练配方

2015 年最初的 ResNet 配方已经过精心调校：带动量的 SGD（:numref:`sec_efficient_cnns`）、权重衰减、阶梯式学习率衰减（除以 10 两次）以及带水平翻转的随机裁剪 :cite:`He.Zhang.Ren.ea.2016`。在随后几年里，研究者把这条流水线的每一个环节都重新审视了一遍——先逐个研究，再做大规模的系统化组合 :cite:`He.Zhang.Zhang.ea.2019,wightman2021resnet`。:numref:`tab_recipe_2015_2022` 把 2015 年的基线与一个有代表性的 2020 年代早期配方相对照；我们紧接着在下面逐一拆解并实现每个新组件。

:2015 年的 ImageNet 配方与一个有代表性的 2020 年代早期高精度配方。后一列并非通用标准；强大的配方仍因模型和算力预算而异。
:label:`tab_recipe_2015_2022`

| 要素 | 2015 配方 | 2022 配方 |
|:--|:--|:--|
| 优化器 | 带动量的 SGD | AdamW 或 LAMB；调好参的 SGD 仍有竞争力 |
| 调度 | 阶梯衰减（除以 10 两次） | 带线性预热的余弦衰减 |
| 增强 | 随机裁剪、水平翻转 | RandAugment、Mixup、CutMix、随机擦除 |
| 正则化 | 权重衰减 | + 标签平滑、随机深度 |
| 时长 | 90 个 epoch | 300 到 600 个 epoch |
| 评估权重 | 最终权重 | 权重的指数滑动平均 |

阅读 :numref:`tab_recipe_2015_2022` 时有两点观察至关重要。第一，各行之间紧密互
动，而非孤立起作用。更强的数据增强和正则化使训练目标更难拟合，这反过来要求多得
多的训练 epoch——解释了训练调度为何从 90 个 epoch 增长到 300--600。正则化强度与
训练时长必须同步缩放：把重量级增强堆到一个短程训练上，与更轻的配方相比常常反而
*损害*精度。

第二，优化器一行反映的是扩充了的选项集，而不是一刀切的规定。自适应优化器（如
Adam，在 :numref:`chap_optimization` 中完整介绍）用梯度大小的滑动估计来归一化每
个参数的梯度，使每个坐标的更新都大致处于学习率的尺度。经典实现把权重衰减折叠进
这次重缩放之前的梯度中，无意间扭曲了惩罚项。*AdamW* :cite:`Loshchilov.Hutter.2019`
把权重衰减与自适应梯度步解耦，直接把每个权重缩小学习率乘衰减率的比例——一个干
净的修复，使自适应优化器在视觉基准上与调好参的 SGD不相上下。（LAMB 是 AdamW 的
大批量表亲。上面的 80.4% ResNet-50 就是用它训练的，600 个 epoch，二值交叉熵损失，
且不做权重平均。这里我们用不到它。）

## 实现各要素

每个现代要素都只需几行代码。下面我们实现标签平滑、余弦预热调度、Mixup、随机深度
和指数权重平均。（我们省略 RandAugment :cite:`cubuk2020randaugment`——它以调好的
强度施加随机序列的标准图像变换——因为在实践中它是作为预处理库调用来使用的，其价
值在于调参而非实现。）

### 标签平滑

在使用 one-hot 目标的标准交叉熵下，只要真实类别的 logit 向 $+\infty$ 增长，正确分类样本的损失就会无界地下降。由于没有有限的 logit 能最小化该目标，网络会被不断推向极端且校准不佳的置信度。*标签平滑* :cite:`Szegedy.Vanhoucke.Ioffe.ea.2016` 通过把生硬的 one-hot 目标替换为一个软化分布来抑制这一点：给真实类别 $y$ 赋予权重 $1-\epsilon$，并把 $\epsilon$ 均匀摊到全部 $K$ 个类上。记 $p_k$ 为预测的 softmax 概率，每个样本的损失变为

$$
l_\epsilon = -(1-\epsilon) \log p_y - \frac{\epsilon}{K} \sum_{k=1}^K \log p_k.
$$
:eqlabel:`eq_label_smoothing`

第一项是缩放了 $1-\epsilon$ 的普通交叉熵，第二项则惩罚把任何类别概率推向零。损失在 $p_y = 1-\epsilon+\epsilon/K$ 且 $p_k = \epsilon/K$（$k \neq y$）处取得最小值，这对应于 logit 之间一个干净、有限的间隔。看看在未平滑与平滑的交叉熵下，一个已经自信且正确的预测会发生什么：

```{.python .input #training-recipes-label-smoothing}
%%tab mxnet
def smoothed_ce(Y_hat, y, epsilon):
    """Label-smoothed cross-entropy of each example."""
    log_p = npx.log_softmax(Y_hat)
    return -(1 - epsilon) * npx.pick(log_p, y) - epsilon * log_p.mean(axis=1)

logits, y = mnp.array([[10.0, 0.0, 0.0]]), mnp.array([0])
for epsilon in (0.0, 0.1):
    loss = float(smoothed_ce(logits, y, epsilon))
    print(f'epsilon={epsilon}: loss={loss:.4f}')
```

```{.python .input #training-recipes-label-smoothing}
%%tab pytorch
logits, y = d2l.tensor([[10.0, 0.0, 0.0]]), d2l.tensor([0])
for epsilon in (0.0, 0.1):
    loss = F.cross_entropy(logits, y, label_smoothing=epsilon)
    print(f'epsilon={epsilon}: loss={float(loss):.4f}')
```

```{.python .input #training-recipes-label-smoothing}
%%tab tensorflow
logits, Y = tf.constant([[10.0, 0.0, 0.0]]), tf.one_hot([0], 3)
for epsilon in (0.0, 0.1):
    loss = tf.keras.losses.categorical_crossentropy(
        Y, logits, from_logits=True, label_smoothing=epsilon)
    print(f'epsilon={epsilon}: loss={float(loss[0]):.4f}')
```

```{.python .input #training-recipes-label-smoothing}
%%tab jax
logits, Y = jnp.array([[10.0, 0.0, 0.0]]), jax.nn.one_hot(jnp.array([0]), 3)
for epsilon in (0.0, 0.1):
    loss = optax.softmax_cross_entropy(logits,
                                       optax.smooth_labels(Y, epsilon))
    print(f'epsilon={epsilon}: loss={float(loss[0]):.4f}')
```

在 $\epsilon = 0.1$ 时，损失从 0.0001 跳到 0.67。对三个类别而言，平滑损失的最小可能值约为 0.29，此时获胜 logit 领先其他约 3.3。因此 10 的间隔会被视为过度自信而受到惩罚，梯度被反转，把极端的 logit 拉回适度的差距，而不是把它们推得更远。

### 带预热的余弦调度

传统的阶梯调度让学习率在几十个 epoch 内保持恒定，然后突然下降 10 倍——把下降的时点引入为额外的超参数。现代默认 :cite:`Loshchilov.Hutter.2016` 从 AlexNet 起我们已见过（:numref:`sec_alexnet`）：在 $t_\textrm{w}$ 步内从 0 线性*预热*到峰值 $\eta_0$，然后在 $T$ 步内沿半余弦平滑*衰减*到 0。预热除了防止早期发散外，还给滑动批归一化统计量和自适应优化器的动量留出了安定的时间，再开始全尺寸的步长；余弦衰减则彻底消除了突兀的下降阈值。下面我们以每个 epoch 79 个小批量，绘制 `step_decay`（30 个 epoch，两个 epoch 预热）与 `d2l.cosine_warmup`（45 个 epoch，三个 epoch 预热），与本章稍后实验所用的精确时间范围一致。

```{.python .input #training-recipes-cosine-schedules-with-warmup}
def step_decay(t, num_steps, warmup_steps):
    """Recipe A: linear warmup, then divide by 10 at 60% and 85% of steps."""
    warmup = min((t + 1) / warmup_steps, 1)
    return warmup * 0.1 ** sum(t >= int(f * num_steps) for f in (0.6, 0.85))

steps_per_epoch = 79
steps_a = list(range(30 * steps_per_epoch))  # Recipe A: 30 epochs
steps_b = list(range(45 * steps_per_epoch))  # Recipe B: 45 epochs
d2l.plot([[t / steps_per_epoch for t in steps_a],
          [t / steps_per_epoch for t in steps_b]],
         [[step_decay(t, len(steps_a), 2 * steps_per_epoch) for t in steps_a],
          [float(d2l.cosine_warmup(t, len(steps_b), 3 * steps_per_epoch))
           for t in steps_b]],
         xlabel='epoch', ylabel='learning rate / base rate',
         legend=['step decay (30 epochs)', 'cosine decay (45 epochs)'])
```

### Mixup

*Mixup* :cite:`zhang2018mixup` 通过在成对训练样本的凸组合上训练来正则化分类器。对每个小批量，它采样一个混合系数 $\lambda \sim \mathrm{Beta}(\alpha, \alpha)$，把每个样本 $i$ 与一个随机打乱的搭档 $j$ 配对，构造

$$
\begin{aligned}
\tilde{\mathbf{x}} &= \lambda \mathbf{x}_i + (1-\lambda) \mathbf{x}_j, \\
\tilde{\mathbf{y}} &= \lambda \mathbf{y}_i + (1-\lambda) \mathbf{y}_j,
\end{aligned}
$$
:eqlabel:`eq_mixup`

其中 $\mathbf{y}_i$ 和 $\mathbf{y}_j$ 是 one-hot 类别向量，因此 $\tilde{\mathbf{y}}$ 是一个软目标分布。由于交叉熵对目标分布是线性的，$\tilde{\mathbf{y}}$ 上的损失等于对 $y_i$ 和 $y_j$ 的交叉熵的 $\lambda$ 加权和，计算起来更简单也更快。鼓励预测在训练对之间线性插值，会抑制对个别样本点周围的生硬记忆。典型的较小取值（$\alpha \in [0.1, 0.2]$）使 Beta 分布集中在 0 和 1 附近，让多数小批量只受轻微扰动，而少数被强烈混合。下面我们实现 `mixup`，每个小批量共享一个 $\lambda$，并将其保存到 `d2l` 以便在 :numref:`sec_convnext` 中复用。

```{.python .input #training-recipes-mixup-1}
%%tab mxnet
def mixup(X, y, alpha):  #@save
    """Mix a minibatch with a shuffled copy; return both label sets."""
    lam = random.betavariate(alpha, alpha)
    perm = d2l.tensor(random.sample(range(X.shape[0]), X.shape[0]),
                      dtype='int32', device=X.device)
    return lam * X + (1 - lam) * X[perm], y, y[perm], lam
```

```{.python .input #training-recipes-mixup-1}
%%tab pytorch
def mixup(X, y, alpha):  #@save
    """Mix a minibatch with a shuffled copy; return both label sets."""
    lam = random.betavariate(alpha, alpha)
    perm = torch.randperm(X.shape[0], device=X.device)
    return lam * X + (1 - lam) * X[perm], y, y[perm], lam
```

```{.python .input #training-recipes-mixup-1}
%%tab tensorflow
def mixup(X, y, alpha):  #@save
    """Mix a minibatch with a shuffled copy; return both label sets."""
    g1, g2 = tf.random.gamma([], alpha), tf.random.gamma([], alpha)
    lam = g1 / (g1 + g2)  # Beta(alpha, alpha) as a ratio of Gammas
    perm = tf.random.shuffle(tf.range(tf.shape(X)[0]))
    return (lam * X + (1 - lam) * tf.gather(X, perm),
            y, tf.gather(y, perm), lam)
```

```{.python .input #training-recipes-mixup-1}
%%tab jax
def mixup(key, X, y, alpha):  #@save
    """Mix a minibatch with a shuffled copy; return both label sets."""
    key_lam, key_perm = jax.random.split(key)
    lam = jax.random.beta(key_lam, alpha, alpha)
    perm = jax.random.permutation(key_perm, X.shape[0])
    return lam * X + (1 - lam) * X[perm], y, y[perm], lam
```

为了清晰地展示效果，我们把一个 Fashion-MNIST 服饰的小批量以 $\alpha = 2$ 混合（这会使 $\lambda$ 集中在 0.5 附近；实际训练用的是小得多的 $\alpha$）。上行显示原始图像，下行显示它们的叠加混合。

```{.python .input #training-recipes-mixup-2}
%%tab mxnet
data = d2l.FashionMNIST(batch_size=8)
X, y = next(iter(data.train_dataloader()))
X_mix, y_a, y_b, lam = mixup(X, y, alpha=2.0)
d2l.show_images(mnp.concatenate([X, X_mix]).squeeze(axis=1), 2, 8)
print(f'lambda = {lam:.2f}')
```

```{.python .input #training-recipes-mixup-2}
%%tab pytorch
data = d2l.FashionMNIST(batch_size=8)
X, y = next(iter(data.train_dataloader()))
X_mix, y_a, y_b, lam = mixup(X, y, alpha=2.0)
d2l.show_images(torch.cat([X, X_mix]).squeeze(1), 2, 8)
print(f'lambda = {lam:.2f}')
```

```{.python .input #training-recipes-mixup-2}
%%tab tensorflow
data = d2l.FashionMNIST(batch_size=8)
X, y = next(iter(data.train_dataloader()))
X_mix, y_a, y_b, lam = mixup(X, y, alpha=2.0)
d2l.show_images(tf.squeeze(tf.concat([X, X_mix], axis=0), -1), 2, 8)
print(f'lambda = {float(lam):.2f}')
```

```{.python .input #training-recipes-mixup-2}
%%tab jax
data = d2l.FashionMNIST(batch_size=8)
X, y = map(jnp.asarray, next(iter(data.train_dataloader())))
X_mix, y_a, y_b, lam = mixup(d2l.get_key(), X, y, alpha=2.0)
d2l.show_images(jnp.concatenate([X, X_mix]).squeeze(-1), 2, 8)
print(f'lambda = {float(lam):.2f}')
```

由于 Mixup 会制造真实照片中从不出现的鬼影式双重曝光，*CutMix* :cite:`yun2019cutmix` 改为在空间上混合：它从一张图上裁下一个矩形块，贴到另一张图上，并按块的面积比例混合标签，使每个像素在局部都保持真实。许多现代视觉配方会在小批量之间随机交替使用 Mixup 和 CutMix（见下方习题）。

### 随机深度

dropout（:numref:`sec_dropout`）在训练时随机把单个激活置零，而*随机深度* :cite:`huang2016stochasticdepth` 随机丢弃整个残差分支：以概率 $p$，一个块的残差分支被旁路，块把输入直接透传过去，实际上是在训练一个由浅层子网络组成的集成。残差连接让这一切变得安全，因为恒等捷径始终保证信号流通。对一个计算 $\mathbf{x} + f(\mathbf{x})$ 的块，随机深度把分支替换为

$$
\mathbf{x} + \frac{b}{1 - p} f(\mathbf{x}), \qquad b \sim \mathrm{Bernoulli}(1-p).
$$
:eqlabel:`eq_stochastic_depth`

与倒置 dropout 中一样，乘以 $1/(1-p)$ 使训练时期望的分支输出不变，因此评估时无需再缩放。现代实现为小批量中的每个样本独立采样 $b$（下面的 `drop_path`，保存到 `d2l` 供 ConvNeXt 使用）。通过子类化 `d2l.Residual`（:numref:`sec_resnet`），我们在加入捷径之前丢弃残差分支；在训练模式下以 $p = 0.5$ 把 1000 个随机输入传入该块，大约一半的输出应当与 $\mathrm{ReLU}(\mathbf{x})$ 完全一致。

:begin_tab:`mxnet`
MXNet 把训练模式保存在一个全局标志中，网络运行时 `npx.dropout` 会读取它，包括在 hybridize 过的网络内。MXNet 的 `drop_path` 就是每样本一次抽取的 dropout，因此不接受 `training` 参数。
:end_tab:

```{.python .input #training-recipes-stochastic-depth}
%%tab mxnet
def drop_path(Y, p):  #@save
    """Zero each example of Y with probability p, rescale the rest."""
    if p == 0:
        return Y
    # Dropout with one draw per example (shared along all other axes); it
    # reads the training mode at run time, also when hybridized
    return npx.dropout(Y, p=p, axes=tuple(range(1, Y.ndim)))

class StochasticResidual(d2l.Residual):
    """A residual block whose branch is dropped with probability p."""
    def __init__(self, num_channels, p):
        super().__init__(num_channels)
        self.p = p

    def forward(self, X):
        Y = self.bn2(self.conv2(npx.relu(self.bn1(self.conv1(X)))))
        return npx.relu(X + drop_path(Y, self.p))

blk, X = StochasticResidual(3, p=0.5), mnp.random.normal(size=(1000, 3, 8, 8))
blk.initialize()
with autograd.train_mode():
    Y = blk(X)
dropped = (Y == npx.relu(X)).reshape(1000, -1).all(axis=1).mean()
print(f'fraction of examples with a dropped branch: {float(dropped):.3f}')
```

```{.python .input #training-recipes-stochastic-depth}
%%tab pytorch
def drop_path(Y, p, training):  #@save
    """Zero each example of Y with probability p, rescale the rest."""
    if not training or p == 0:
        return Y
    shape = (Y.shape[0],) + (1,) * (Y.ndim - 1)  # One draw per example
    keep = torch.rand(shape, device=Y.device) > p
    return Y * keep / (1 - p)

class StochasticResidual(d2l.Residual):
    """A residual block whose branch is dropped with probability p."""
    def __init__(self, num_channels, p):
        super().__init__(num_channels)
        self.p = p

    def forward(self, X):
        Y = self.bn2(self.conv2(F.relu(self.bn1(self.conv1(X)))))
        return F.relu(X + drop_path(Y, self.p, self.training))

blk, X = StochasticResidual(3, p=0.5), torch.randn(1000, 3, 8, 8)
Y = blk(X)  # A module is in training mode until .eval() is called
dropped = (Y == F.relu(X)).flatten(1).all(1).float().mean()
print(f'fraction of examples with a dropped branch: {float(dropped):.3f}')
```

```{.python .input #training-recipes-stochastic-depth}
%%tab tensorflow
def drop_path(Y, p, training):  #@save
    """Zero each example of Y with probability p, rescale the rest."""
    if not training or p == 0:
        return Y
    shape = [tf.shape(Y)[0]] + [1] * (len(Y.shape) - 1)
    keep = tf.random.uniform(shape) > p
    return Y * tf.cast(keep, Y.dtype) / (1 - p)

class StochasticResidual(d2l.Residual):
    """A residual block whose branch is dropped with probability p."""
    def __init__(self, num_channels, p):
        super().__init__(num_channels)
        self.p = p

    def call(self, X, training=False):
        Y = tf.nn.relu(self.bn1(self.conv1(X), training=training))
        Y = self.bn2(self.conv2(Y), training=training)
        return tf.nn.relu(X + drop_path(Y, self.p, training))

blk, X = StochasticResidual(3, p=0.5), tf.random.normal((1000, 8, 8, 3))
Y = blk(X, training=True)
same = tf.reduce_all(tf.reshape(Y == tf.nn.relu(X), (1000, -1)), axis=1)
dropped = tf.reduce_mean(tf.cast(same, tf.float32))
print(f'fraction of examples with a dropped branch: {float(dropped):.3f}')
```

```{.python .input #training-recipes-stochastic-depth}
%%tab jax
def drop_path(key, Y, p, training):  #@save
    """Zero each example of Y with probability p, rescale the rest."""
    if not training or p == 0:
        return Y
    shape = (Y.shape[0],) + (1,) * (Y.ndim - 1)  # One draw per example
    keep = jax.random.bernoulli(key, 1 - p, shape)
    return Y * keep / (1 - p)

class StochasticResidual(d2l.Residual):
    """A residual block whose branch is dropped with probability p."""
    deterministic: bool

    def __init__(self, num_channels, p, rngs=None):
        rngs = (nnx.Rngs(params=d2l.get_key(), drop_path=d2l.get_key())
                if rngs is None else rngs)
        super().__init__(num_channels, rngs=rngs)
        self.p, self.deterministic, self.rngs = p, False, rngs

    def set_view(self, *, deterministic):  # The Trainer switches this
        self.deterministic = deterministic

    def __call__(self, X):
        Y = self.bn2(self.conv2(nnx.relu(self.bn1(self.conv1(X)))))
        Y = drop_path(self.rngs.drop_path(), Y, self.p,
                      not self.deterministic)
        return nnx.relu(X + Y)

blk = StochasticResidual(3, p=0.5)
X = jax.random.normal(d2l.get_key(), (1000, 8, 8, 3))
Y = blk(X)
dropped = jnp.all(Y == nnx.relu(X), axis=(1, 2, 3)).mean()
print(f'fraction of examples with a dropped branch: {float(dropped):.3f}')
```

在深的架构中，丢弃概率 $p$ 通常从最早的块的 0 线性爬升到最深块的 0.1--0.5 的峰
值。注意逐样本掩蔽仍会在把被丢弃样本置零之前评估每个分支，因此它起正则化作用但
不会加速训练；最初的按小批量表述每个块只抽一个 $b$，可以完全跳过被丢弃的分支以
节省算力。

### 权重平均

:numref:`tab_recipe_2015_2022` 的最后一行以几乎为零的额外成本带来更干净的泛化。在训练接近尾声时，小批量噪声使参数在低损失盆地的底部附近来回跳动，因此对最近的迭代值取平均会落得比任何单一检查点都更靠近盆地的中心。*随机权重平均*（SWA）:cite:`Izmailov.Podoprikhin.Garipov.ea.2018` 在训练后期均匀地平均快照，而现代视觉配方通常维护一个*指数滑动平均*（EMA）——与批归一化更新滑动统计量所用的递归完全相同（:numref:`sec_batch_norm`）。每次优化器步之后，可训练参数的*影子副本* $\bar{\theta}$ 以衰减率 $\rho$ 混入最新权重 $\theta$：

$$
\bar{\theta} \leftarrow \rho \bar{\theta} + (1-\rho) \theta.
$$
:eqlabel:`eq_ema`

$k$ 步之前的参数携带权重 $(1-\rho)\rho^k$，给出大约 $1/(1-\rho)$ 步的有效平均窗口（$\rho = 0.99$ 时为 100 步）。优化照常更新 $\theta$，而评估时换入 $\bar{\theta}$。（由于批归一化的滑动统计量是缓冲区而非可训练权重，下面的一个习题将探讨如何把它们与 EMA 权重最好地配合。）为了看清 $\rho$ 的权衡，让我们追踪一个合成的单一权重：它在 50 步内从 0 爬升到 1，然后在 1 附近带噪声地振荡。

```{.python .input #training-recipes-averaging-weights}
%%tab mxnet
class EMA:
    """A shadow copy of a model's parameters, updated after each step."""
    def __init__(self, model, decay=0.99):
        self.decay = decay
        self.shadow = {k: p.data().copy()
                       for k, p in model.collect_params().items()
                       if p.grad_req != 'null'}  # Trainable parameters only

    def update(self, model):
        for k, p in model.collect_params().items():
            if k in self.shadow:
                self.shadow[k] = (self.decay * self.shadow[k]
                                  + (1 - self.decay) * p.data())

net = nn.Dense(1, in_units=1, use_bias=False)
net.initialize(init.Zero())  # Training starts at 0
emas = {decay: EMA(net, decay) for decay in (0.9, 0.99)}
raw, avg = [], {decay: [] for decay in emas}
for t in range(200):  # Iterates rise to 1 over 50 steps, then stay noisy
    net.weight.set_data(min(t / 50, 1) + 0.3 * mnp.random.normal(size=(1, 1)))
    raw.append(float(net.weight.data()))
    for decay, ema in emas.items():
        ema.update(net)
        avg[decay].append(float(ema.shadow['weight']))
d2l.plot(list(range(200)), [raw, *avg.values()], xlabel='step',
         ylabel='weight', legend=['raw iterates', 'EMA, 0.9', 'EMA, 0.99'])
```

```{.python .input #training-recipes-averaging-weights}
%%tab pytorch
class EMA:
    """A shadow copy of a model's parameters, updated after each step."""
    def __init__(self, model, decay=0.99):
        self.decay = decay
        self.shadow = {k: p.detach().clone()
                       for k, p in model.named_parameters()}

    @torch.no_grad()
    def update(self, model):
        for k, p in model.named_parameters():
            self.shadow[k].lerp_(p, 1 - self.decay)  # beta*avg + (1-beta)*p

net = nn.Linear(1, 1, bias=False)
nn.init.zeros_(net.weight)  # Training starts at 0
emas = {decay: EMA(net, decay) for decay in (0.9, 0.99)}
raw, avg = [], {decay: [] for decay in emas}
for t in range(200):  # Iterates rise to 1 over 50 steps, then stay noisy
    with torch.no_grad():
        net.weight.copy_(min(t / 50, 1) + 0.3 * torch.randn(1, 1))
    raw.append(float(net.weight.detach()))
    for decay, ema in emas.items():
        ema.update(net)
        avg[decay].append(float(ema.shadow['weight']))
d2l.plot(list(range(200)), [raw, *avg.values()], xlabel='step',
         ylabel='weight', legend=['raw iterates', 'EMA, 0.9', 'EMA, 0.99'])
```

```{.python .input #training-recipes-averaging-weights}
%%tab tensorflow
class EMA:
    """A shadow copy of a model's parameters, updated after each step."""
    def __init__(self, model, decay=0.99):
        self.decay = decay
        self.shadow = [tf.Variable(v) for v in model.trainable_variables]

    def update(self, model):
        for s, v in zip(self.shadow, model.trainable_variables):
            s.assign(self.decay * s + (1 - self.decay) * v)

net = tf.keras.layers.Dense(1, use_bias=False, kernel_initializer='zeros')
net.build((None, 1))  # Training starts at 0
emas = {decay: EMA(net, decay) for decay in (0.9, 0.99)}
raw, avg = [], {decay: [] for decay in emas}
for t in range(200):  # Iterates rise to 1 over 50 steps, then stay noisy
    net.kernel.assign(min(t / 50, 1) + 0.3 * tf.random.normal((1, 1)))
    raw.append(float(net.kernel[0, 0]))
    for decay, ema in emas.items():
        ema.update(net)
        avg[decay].append(float(ema.shadow[0][0, 0]))
d2l.plot(list(range(200)), [raw, *avg.values()], xlabel='step',
         ylabel='weight', legend=['raw iterates', 'EMA, 0.9', 'EMA, 0.99'])
```

```{.python .input #training-recipes-averaging-weights}
%%tab jax
class EMA:
    """A shadow copy of a model's parameters, updated after each step."""
    def __init__(self, model, decay=0.99):
        self.decay = decay
        # A copy: nnx.state returns references to the model's arrays
        self.shadow = jax.tree.map(jnp.copy, nnx.state(model, nnx.Param))

    def update(self, model):  # beta * avg + (1 - beta) * current
        self.shadow = optax.incremental_update(
            nnx.state(model, nnx.Param), self.shadow, 1 - self.decay)

net = nnx.Linear(1, 1, use_bias=False, kernel_init=nnx.initializers.zeros,
                 rngs=nnx.Rngs(d2l.get_key()))  # Training starts at 0
emas = {decay: EMA(net, decay) for decay in (0.9, 0.99)}
raw, avg = [], {decay: [] for decay in emas}
for t in range(200):  # Iterates rise to 1 over 50 steps, then stay noisy
    net.kernel[...] = (min(t / 50, 1)
                       + 0.3 * jax.random.normal(d2l.get_key(), (1, 1)))
    raw.append(float(net.kernel[0, 0]))
    for decay, ema in emas.items():
        ema.update(net)
        avg[decay].append(float(ema.shadow['kernel'][...][0, 0]))
d2l.plot(list(range(200)), [raw, *avg.values()], xlabel='step',
         ylabel='weight', legend=['raw iterates', 'EMA, 0.9', 'EMA, 0.99'])
```

在 $\rho = 0.9$（窗口约 10 步）时，影子权重落后爬升约 10 步，随后显著地把噪声阻尼掉。在 $\rho = 0.99$（窗口约 100 步）时，它更加平滑，但滞后太远——200 步之后仍比 1 低约 20%。这说明了 EMA 的主要陷阱：每当 $1/(1-\rho)$ 相对于训练长度而言很大时，影子副本就会落后于不断改进的权重，表现不如最终权重。因此像 0.999 或 0.9999 这样极大的衰减率只适用于很长的训练运行。

## 一个网络上的两种配方

现在让我们把这些要素组装起来，在单个固定架构上做一次正面交锋的测试：即 :numref:`sec_resnet` 的 ResNet-18，用 `d2l.Residual` 加 He 初始化（:numref:`sec_numerical_stability`）重建。我们在调整为 $96 \times 96$ 的 10,000 张 Fashion-MNIST 图像的随机子集上训练（每次运行中两种配方共用同一子集）：更少的训练样本会放大正则化的作用，同时让重复实验保持快速。两种配方的步调度都直接由 `lr` 和 `num_steps` 计算。

```{.python .input #training-recipes-one-network-two-recipes-1}
%%tab mxnet
class FashionMNIST10k(d2l.FashionMNIST):
    """Fashion-MNIST with a random subset of num_train training images."""
    def __init__(self, batch_size=128, resize=(96, 96), num_train=10000):
        super().__init__(batch_size, resize)
        full = self.train
        idx = random.sample(range(len(full)), num_train)
        self.train = gluon.data.SimpleDataset(idx).transform(lambda i: full[i])

class ResNet18(d2l.Classifier):
    """The ResNet-18 of the residual-networks section, from d2l.Residual."""
    def __init__(self, lr, num_steps, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.HybridSequential()
        self.net.add(nn.Conv2D(64, kernel_size=7, strides=2, padding=3,
                               use_bias=False),
                     nn.BatchNorm(), nn.Activation('relu'),
                     nn.MaxPool2D(pool_size=3, strides=2, padding=1))
        for i, c in enumerate((64, 128, 256, 512)):
            for j in range(2):
                down = i > 0 and j == 0
                self.net.add(d2l.Residual(c, use_1x1conv=down,
                                          strides=2 if down else 1))
        self.net.add(nn.GlobalAvgPool2D(), nn.Dense(num_classes))
        self.net.initialize(init.MSRAPrelu('in', 0))  # Variance 2/n_in
        self.net.hybridize()
```

```{.python .input #training-recipes-one-network-two-recipes-1}
%%tab pytorch
class FashionMNIST10k(d2l.FashionMNIST):
    """Fashion-MNIST with a random subset of num_train training images."""
    def __init__(self, batch_size=128, resize=(96, 96), num_train=10000):
        super().__init__(batch_size, resize)
        idx = torch.randperm(len(self.train))[:num_train]
        self.train.data = self.train.data[idx]  # get_dataloader reads these
        self.train.targets = self.train.targets[idx]

class ResNet18(d2l.Classifier):
    """The ResNet-18 of the residual-networks section, from d2l.Residual."""
    def __init__(self, lr, num_steps, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        layers = [nn.LazyConv2d(64, kernel_size=7, stride=2, padding=3,
                                bias=False),
                  nn.LazyBatchNorm2d(), nn.ReLU(),
                  nn.MaxPool2d(kernel_size=3, stride=2, padding=1)]
        for i, c in enumerate((64, 128, 256, 512)):
            for j in range(2):
                down = i > 0 and j == 0
                layers.append(d2l.Residual(c, use_1x1conv=down,
                                           strides=2 if down else 1))
        layers += [nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(),
                   nn.LazyLinear(num_classes)]
        self.net = nn.Sequential(*layers)

    def weight_init(self, module):  # The Trainer applies it after a dry run
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(module.weight)  # Variance 2/n_in
            if module.bias is not None:
                nn.init.zeros_(module.bias)
```

```{.python .input #training-recipes-one-network-two-recipes-1}
%%tab tensorflow
class FashionMNIST10k(d2l.FashionMNIST):
    """Fashion-MNIST with a random subset of num_train training images."""
    def __init__(self, batch_size=128, resize=(96, 96), num_train=10000):
        super().__init__(batch_size, resize)
        idx = tf.random.shuffle(tf.range(len(self.train[1])))[:num_train]
        self.train = tuple(tf.gather(a, idx).numpy() for a in self.train)

class ResNet18(d2l.Classifier):
    """The ResNet-18 of the residual-networks section, from d2l.Residual."""
    def __init__(self, lr, num_steps, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        he_init = lambda: tf.keras.initializers.VarianceScaling(
            2.0, 'fan_in', 'untruncated_normal')  # One instance per layer
        self.net = tf.keras.Sequential([
            tf.keras.layers.ZeroPadding2D(3),  # Pad every side
            tf.keras.layers.Conv2D(64, 7, strides=2, use_bias=False,
                                   kernel_initializer=he_init()),
            tf.keras.layers.BatchNormalization(momentum=0.9, epsilon=1e-5),
            tf.keras.layers.ReLU(),
            tf.keras.layers.ZeroPadding2D(1),  # After the ReLU, 0 = -inf
            tf.keras.layers.MaxPool2D(pool_size=3, strides=2)])
        for i, c in enumerate((64, 128, 256, 512)):
            for j in range(2):
                down = i > 0 and j == 0
                self.net.add(d2l.Residual(c, use_1x1conv=down,
                                          strides=2 if down else 1))
        self.net.add(tf.keras.layers.GlobalAvgPool2D())
        self.net.add(tf.keras.layers.Dense(num_classes,
                                           kernel_initializer=he_init()))
```

```{.python .input #training-recipes-one-network-two-recipes-1}
%%tab jax
class FashionMNIST10k(d2l.FashionMNIST):
    """Fashion-MNIST with a random subset of num_train training images."""
    def __init__(self, batch_size=128, resize=(96, 96), num_train=10000):
        super().__init__(batch_size, resize)
        idx = jax.random.permutation(d2l.get_key(), len(self.train[1]))
        self.train = tuple(a[idx[:num_train]] for a in self.train)

class ResNet18(d2l.Classifier):
    """The ResNet-18 of the residual-networks section, from d2l.Residual."""
    def __init__(self, lr, num_steps, num_classes=10, rngs=None):
        super().__init__()
        self.save_hyperparameters(ignore=['rngs'])
        self.rngs = (nnx.Rngs(params=d2l.get_key(), mixup=d2l.get_key())
                     if rngs is None else rngs)
        he_init = nnx.initializers.variance_scaling(2.0, 'fan_in', 'normal')
        layers = [nnx.Conv(1, 64, (7, 7), strides=2, padding=3,
                           use_bias=False, kernel_init=he_init,
                           rngs=self.rngs),
                  nnx.BatchNorm(64, momentum=0.9, use_fast_variance=False,
                                rngs=self.rngs),
                  nnx.relu, max_pool]
        in_channels = 64
        for i, c in enumerate((64, 128, 256, 512)):
            for j in range(2):
                down = i > 0 and j == 0
                layers.append(d2l.Residual(
                    c, use_1x1conv=down, strides=(2, 2) if down else (1, 1),
                    in_channels=in_channels, rngs=self.rngs))
                in_channels = c
        layers += [global_avg_pool,
                   nnx.Linear(512, num_classes, kernel_init=he_init,
                              rngs=self.rngs)]
        self.net = nnx.Sequential(*layers)

def max_pool(X):  # 3x3 windows, stride 2, padding 1
    return nnx.max_pool(X, (3, 3), (2, 2), padding=((1, 1), (1, 1)))

def global_avg_pool(X):  # Average over height and width (NHWC)
    return X.mean(axis=(1, 2))
```

两个模型共享完全相同的架构与训练划分，而把优化与正则化配方彻底改变。*配方 A* 镜像 2015 年的做法：动量 0.9 的 SGD、耦合权重衰减 $5 \times 10^{-4}$、峰值学习率 0.05 配两个 epoch 的线性预热，随后在训练的 60% 和 85% 处各降 10 倍、普通交叉熵损失，以及 30 个 epoch。（这两个 epoch 的短预热是现代的一点小稳定化，由 :citet:`Goyal.Dollar.Girshick.ea.2017` 为大小批量的 SGD 引入：没有它，学习率 0.05 的批归一化 SGD 在我们大约三分之一的运行中于第 1 个 epoch 发散。）我们的*紧凑现代配方*使用 AdamW，权重衰减 0.05，峰值学习率 0.002 配三个 epoch 的预热和余弦衰减、标签平滑（$\epsilon = 0.1$）、Mixup（$\alpha = 0.2$），以及 45 个 epoch（反映现代正则化所需的更长周期）。为控制运行时间，它省去了 RandAugment、CutMix、随机深度和 EMA，只测试完整菜单中一个精简的子集。

不要被两个权重衰减数字之间 100 倍的差距（0.05 对 $5 \times 10^{-4}$）迷惑。每步实际的比例缩减是学习率乘以权重衰减：在峰值学习率下，AdamW 为 $0.002 \times 0.05 = 10^{-4}$，SGD 为 $0.05 \times 5 \times 10^{-4} = 2.5 \times 10^{-5}$——动量还会把它放大大约十倍，使 SGD 的有效衰减其实更强。最后，两种配方都用普通交叉熵在未混合的验证图像上评估验证损失；标签平滑和 Mixup 只修改训练目标。

```{.python .input #training-recipes-one-network-two-recipes-2}
%%tab mxnet
class Schedule(mx.lr_scheduler.LRScheduler):
    """The rate base_lr * factor(t), with t counted from 0."""
    def __init__(self, factor, base_lr=0.01):
        super().__init__(base_lr)
        self.factor = factor

    def __call__(self, num_update):  # MXNet counts updates from 1
        return self.base_lr * self.factor(num_update - 1)

class ClassicRecipe(ResNet18):
    """Recipe A: SGD with momentum, weight decay, warmup, step decay."""
    def configure_optimizers(self):
        warmup = 2 * self.num_steps // 30  # Two of the 30 epochs
        schedule = Schedule(
            lambda t: step_decay(t, self.num_steps, warmup), self.lr)
        return gluon.Trainer(self.collect_params(), 'sgd', {
            'learning_rate': self.lr, 'momentum': 0.9, 'wd': 5e-4,
            'lr_scheduler': schedule})

class ModernRecipe(ResNet18):
    """Compact modern recipe: AdamW, warmup and cosine, smoothing, Mixup."""
    def configure_optimizers(self):
        warmup = 3 * self.num_steps // 45  # Three of the 45 epochs
        schedule = Schedule(
            lambda t: d2l.cosine_warmup(t, self.num_steps, warmup), self.lr)
        # MXNet scales the decay by the bias-corrected rate, which is smaller
        # early on: over 3,555 steps the weights shrink about a quarter less
        return gluon.Trainer(self.collect_params(), 'adamw', {
            'learning_rate': self.lr, 'wd': 0.05, 'epsilon': 1e-8,
            'lr_scheduler': schedule})

    def training_step(self, batch):
        X, y_a, y_b, lam = mixup(*batch, alpha=0.2)
        Y_hat = self(X)
        return (lam * smoothed_ce(Y_hat, y_a, 0.1)
                + (1 - lam) * smoothed_ce(Y_hat, y_b, 0.1)).mean()
```

```{.python .input #training-recipes-one-network-two-recipes-2}
%%tab pytorch
class ClassicRecipe(ResNet18):
    """Recipe A: SGD with momentum, weight decay, warmup, step decay."""
    def configure_optimizers(self):
        optim = torch.optim.SGD(self.parameters(), lr=self.lr, momentum=0.9,
                                weight_decay=5e-4)
        warmup = 2 * self.num_steps // 30  # Two of the 30 epochs
        return optim, torch.optim.lr_scheduler.LambdaLR(
            optim, lambda t: step_decay(t, self.num_steps, warmup))

class ModernRecipe(ResNet18):
    """Compact modern recipe: AdamW, warmup and cosine, smoothing, Mixup."""
    def configure_optimizers(self):
        warmup = 3 * self.num_steps // 45  # Three of the 45 epochs
        optim = torch.optim.AdamW(self.parameters(), lr=self.lr,
                                  weight_decay=0.05)
        return optim, torch.optim.lr_scheduler.LambdaLR(
            optim, lambda t: d2l.cosine_warmup(t, self.num_steps, warmup))

    def training_step(self, batch):
        X, y_a, y_b, lam = mixup(*batch, alpha=0.2)
        Y_hat = self(X)
        smooth = lambda y: F.cross_entropy(Y_hat, y, label_smoothing=0.1)
        return lam * smooth(y_a) + (1 - lam) * smooth(y_b)
```

```{.python .input #training-recipes-one-network-two-recipes-2}
%%tab tensorflow
class Schedule(tf.keras.optimizers.schedules.LearningRateSchedule):
    """The rate base_lr * factor(step)."""
    def __init__(self, factor, base_lr):
        self.factor, self.base_lr = factor, base_lr

    def __call__(self, step):
        return self.base_lr * self.factor(step)

class CoupledSGD(tf.keras.optimizers.SGD):
    """SGD that adds weight decay to the gradient (L2 regularization)."""
    # The weight_decay of a Keras optimizer would shrink the weights directly
    def __init__(self, weight_decay, **kwargs):
        super().__init__(**kwargs)
        self.l2 = weight_decay

    def apply_gradients(self, grads_and_vars):
        return super().apply_gradients(
            [(g + self.l2 * v, v) for g, v in grads_and_vars])

class ClassicRecipe(ResNet18):
    """Recipe A: SGD with momentum, weight decay, warmup, step decay."""
    def configure_optimizers(self):
        # PiecewiseConstantDecay switches after a boundary, step_decay at it
        drops = [int(f * self.num_steps) - 1 for f in (0.6, 0.85)]
        decay = tf.keras.optimizers.schedules.PiecewiseConstantDecay(
            drops, [1.0, 0.1, 0.01])
        warmup = 2 * self.num_steps // 30  # Two of the 30 epochs
        schedule = Schedule(lambda t: decay(t) * tf.minimum(
            tf.cast(t + 1, tf.float32) / warmup, 1.0), self.lr)
        return CoupledSGD(5e-4, learning_rate=schedule, momentum=0.9)

class ModernRecipe(ResNet18):
    """Compact modern recipe: AdamW, warmup and cosine, smoothing, Mixup."""
    def configure_optimizers(self):
        warmup = 3 * self.num_steps // 45  # Three of the 45 epochs
        schedule = Schedule(
            lambda t: d2l.cosine_warmup(t, self.num_steps, warmup), self.lr)
        return tf.keras.optimizers.AdamW(schedule, weight_decay=0.05,
                                         epsilon=1e-8)

    def training_step(self, batch):
        X, y_a, y_b, lam = mixup(*batch, alpha=0.2)
        Y_hat = self(X, training=True)
        smooth = lambda y: tf.reduce_mean(
            tf.keras.losses.categorical_crossentropy(
                tf.one_hot(y, self.num_classes), Y_hat, from_logits=True,
                label_smoothing=0.1))
        return lam * smooth(y_a) + (1 - lam) * smooth(y_b)
```

```{.python .input #training-recipes-one-network-two-recipes-2}
%%tab jax
class ClassicRecipe(ResNet18):
    """Recipe A: SGD with momentum, weight decay, warmup, step decay."""
    def configure_optimizers(self):
        decay = optax.piecewise_constant_schedule(self.lr, {
            int(0.6 * self.num_steps): 0.1, int(0.85 * self.num_steps): 0.1})
        warmup = 2 * self.num_steps // 30  # Two of the 30 epochs
        schedule = lambda t: decay(t) * jnp.minimum((t + 1) / warmup, 1.0)
        return optax.chain(optax.add_decayed_weights(5e-4),  # In the gradient
                           optax.sgd(schedule, momentum=0.9))

class ModernRecipe(ResNet18):
    """Compact modern recipe: AdamW, warmup and cosine, smoothing, Mixup."""
    def configure_optimizers(self):
        warmup = 3 * self.num_steps // 45  # Three of the 45 epochs
        schedule = lambda t: self.lr * d2l.cosine_warmup(
            t, self.num_steps, warmup)
        return optax.adamw(schedule, weight_decay=0.05)

    def training_step(self, batch):
        X, y_a, y_b, lam = mixup(self.rngs.mixup(), *batch, alpha=0.2)
        Y_hat = self(X)
        targets = lambda y: optax.smooth_labels(
            jax.nn.one_hot(y, self.num_classes), 0.1)
        smooth = lambda y: optax.softmax_cross_entropy(
            Y_hat, targets(y)).mean()
        return lam * smooth(y_a) + (1 - lam) * smooth(y_b)
```

我们先用配方 A 训练 30 个 epoch，并在完整的 10,000 张验证集上评估。

```{.python .input #training-recipes-one-network-two-recipes-4}
data = FashionMNIST10k()
steps_per_epoch = len(data.train_dataloader())  # 79 minibatches of <= 128
model = ClassicRecipe(lr=0.05, num_steps=30 * steps_per_epoch)
trainer = d2l.Trainer(max_epochs=30, num_gpus=1)
trainer.fit(model, data)
trainer.history['val_acc'][-1]
```

接下来用紧凑现代配方在完全相同的训练子集上训练完全相同的架构 45 个 epoch。

```{.python .input #training-recipes-one-network-two-recipes-5}
model = ModernRecipe(lr=2e-3, num_steps=45 * steps_per_epoch)
trainer = d2l.Trainer(max_epochs=45, num_gpus=1)
trainer.fit(model, data)
trainer.history['val_acc'][-1]
```

:numref:`tab_recipe_results` 给出多次运行中的验证精度范围（每次运行各抽取新的 10,000 张子集、新的初始化和小批量顺序）。

:同一 ResNet-18 在两种配方下的表现（10,000 张 $96 \times 96$ Fashion-MNIST 训练图像；验证精度，多次运行的范围）。
:label:`tab_recipe_results`

| 配方 | Epoch | 验证精度 |
|:--|--:|--:|
| A（2015）：SGD、预热、阶梯衰减 | 30 | 89–90.5% |
| 紧凑现代：AdamW、余弦、平滑、Mixup | 45 | 90.5–91% |

在同一 10,000 张子集上的每一次成对运行中，`ModernRecipe` 都比 `ClassicRecipe` 高 0.5--1.5 个百分点（即便省去了 RandAugment、CutMix、随机深度和 EMA）。伴随这一比较，有三点实践教训：

1. **打包比较对比消融：** 由于优化器、调度、损失、增强和 epoch 预算是一起改变的，只有逐项消融（习题 :exref:`ex_training-recipes-ablation`）才能隔离出哪个要素贡献最大——而且由于 AdamW（$0.002$）与 SGD（$0.05$）的最优学习率相差 $25\times$，任何优化器替换都必须重新调学习率。
2. **绝不要跨配方比较原始训练损失：** 在 `ClassicRecipe` 下，训练损失猛降到零附近，而验证损失随 logit 变得过度自信而回升到 0.4--0.5；在 `ModernRecipe` 下，验证损失降到 0.4 以下而训练损失保持*高于*验证损失，因为 Mixup 和标签平滑评估的是一个软性的、混合的训练目标。
3. **阅读已发布的榜单：** 由于仅训练配方就能让固定的 ResNet-50 移动超过 4 个 ImageNet 百分点 :cite:`wightman2021resnet`，一个对从旧论文抄来的基线领先 1 个百分点的声明，把配方与架构混为一谈。即便在配方匹配的情况下，ImageNet 上的测试集噪声与多目标歧义 :cite:`Recht.Roelofs.Schmidt.ea.2019,beyer2020imagenetreal` 也意味着，迁移到检测或分割往往比零点几个百分点的 ImageNet top-1 差异更能检验骨干网络的质量。

## 小结

从 2015 年到 2020 年代早期，卷积网络的训练配方在每个维度上都发生了演化：带解耦权重衰减的自适应优化器（AdamW、LAMB）、余弦预热调度、RandAugment/Mixup/CutMix、标签平滑、随机深度、更长的训练周期，以及 EMA 权重平均。其中一个配方（LAMB、余弦调度、带 Mixup 与 CutMix 的 RandAugment、随机深度、600 个 epoch、无权重平均）把一个未改动的 ResNet-50 从 ImageNet 上的 76.1% 提升到 80.4%。每个要素都只需几行代码，而一个精简的子集就能稳定地改进 `FashionMNIST10k` 上的 ResNet-18。接下来，:numref:`sec_convnext` 将固定现代配方，一步一步地对 ResNet 架构本身进行现代化改造。

## Exercises

1. **二值交叉熵与 Mixup。** :citet:`wightman2021resnet` 用二值交叉熵（把 $K$ 个类别各自当作独立的 sigmoid 二分类任务）而非 $K$ 路 softmax 交叉熵来训练 ImageNet 分类器。解释当一张混合图像同时包含两个不同类别的物体时，为什么独立的 sigmoid 输出与 Mixup 和 CutMix 天然契合。

1. [code] **CutMix.** CutMix :cite:`yun2019cutmix` samples $\lambda \sim \mathrm{Beta}(1, 1) = \mathrm{Uniform}(0, 1)$ and pastes a random rectangular patch from a shuffled partner image covering a target area fraction $1 - \lambda$. Implement `cutmix` as a drop-in variant of `mixup`, mixing the one-hot labels using the *exact* fraction of pixels kept after clipping the rectangle to the image borders. Train `ModernRecipe` on `FashionMNIST10k` once with CutMix in place of Mixup and once alternating randomly between Mixup and CutMix each minibatch, and compare validation accuracy against :numref:`tab_recipe_results`.

1. [code] **Weight averaging horizon (EMA).** Integrate the `EMA` class into `ModernRecipe` by updating the shadow weights after every optimizer step and evaluating validation accuracy with the shadow parameters. Sweep the decay $\rho \in \{0.9, 0.99, 0.999\}$ in :eqref:`eq_ema`. Relate the best-performing $\rho$ to the effective horizon $1/(1-\rho)$ and the total number of steps ($45 \times 79 = 3{,}555$), and explain how batch-normalization running statistics should be handled when evaluating EMA weights.

1. [code] **逐项配方消融。** ● 在 :numref:`tab_recipe_results` 中，`ModernRecipe` 在五个要素同时改变时比 `ClassicRecipe` 高 0.5--1.5 个百分点。
    1. 把 `ClassicRecipe` 和 `ModernRecipe` 各在 `FashionMNIST10k` 上运行五次，估计验证精度的运行间标准差。
    1. 从 `ModernRecipe` 出发，每次把一个要素退回 `ClassicRecipe` 的对应项：(i) 去掉 Mixup；(ii) 去掉标签平滑；(iii) 把余弦预热换成 `step_decay`；(iv) 把 AdamW 换成动量 SGD（把峰值学习率重调到 $0.05$）；(v) 把训练从 45 个 epoch 缩短到 30 个。哪些单项改变超出了运行间噪声底线？
    1. 在启用 Mixup 和标签平滑的条件下，补全优化器（SGD 对 AdamW）$\times$ 调度（`step_decay` 对 `cosine_warmup`）的 $2 \times 2$ 表格。优化器与调度是否互动？
   :exlabel:`ex_training-recipes-ablation`

1. [code] **配方中的随机深度。** ● 我们的紧凑现代配方省去了随机深度。把它加回 `ResNet18`：
    1. 扩展 `StochasticResidual` 以支持带 $1 \times 1$ 捷径的步幅 2 下采样块，并构建 `ResNet18`，丢弃概率从第 1 块的 $0$ 线性增长到第 8 块的 $p_{\max}$。每次前向传播中活跃残差分支的期望数量作为 $p_{\max}$ 的函数是多少？
    1. 在 `ModernRecipe` 下于 `FashionMNIST10k` 上扫描 $p_{\max} \in \{0.1, 0.2, 0.5\}$（与 $p_{\max} = 0$ 比较）。为什么浅的 8 块网络从大 $p_{\max}$ 中获益不如 50 或 100 块的网络？
    1. 实现 :citet:`huang2016stochasticdepth` 的按小批量变体：每个块只抽一个 Bernoulli 变量 $b$，当 $b = 0$ 时完全跳过残差分支的评估。在 $p_{\max} = 0.5$ 时，把跳过分支的理论比例与实测的实际训练时间缩减进行比较。

[Discussions](https://d2l.discourse.group/t/36761)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §7.6]{.kicker}

Modern Training Recipes for Convnets<br>**AdamW · 余弦预热 · 标签平滑 · Mixup 与 CutMix · 随机深度 · EMA 权重平均**
:::
:::

::: {.slide title="为什么报道的架构提升往往其实是配方的提升"}
[动机与基准混淆]{.kicker}

::: {.cols .vc}
::: {.col}
- **ResNet-50 的反击（Wightman 等，2021）：** 升级训练配方，使一个*未改动*的 2015 年 ResNet-50 在 ImageNet 上从 **$76.1\%$ 提升到 $80.4\%$**（+4.3 个百分点），使用 LAMB、BCE 损失、RandAugment/Mixup/CutMix 和 600 个 epoch。
- **科学法则：** 永远在配方匹配的条件下比较架构；对未重训基线的 1--2 个百分点优势混淆了配方与架构。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-resnet50-strikes-back
:::
:::
:::

::: {.slide title="视觉训练配方的演化（2015 对 2022）"}
[现代配方菜单]{.kicker}

::: {.cols .vc}
::: {.col}
- **数据与前向：** RandAugment + Mixup + CutMix + 随机深度（`drop_path`）。
- **目标与优化器：** 标签平滑（$\epsilon = 0.1$）+ AdamW 或 LAMB（解耦权重衰减）+ 线性预热与半余弦衰减，300–600 个 epoch。
- **检查点：** 常用影子指数滑动平均（EMA）$\bar{\boldsymbol{\theta}}_T$；$80.4\%$ 的 ResNet-50 运行没有用它。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-recipe-pipeline-2015-2022
:::
:::
:::

::: {.slide title="AdamW 的解耦权重衰减对比耦合的 SGD"}
[优化器机制]{.kicker}

::: {.cols .vc}
::: {.col}
$$\boldsymbol{\theta}_{t+1} = (1 - \eta_t \lambda)\,\boldsymbol{\theta}_t - \eta_t \frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon}$$

- **为什么 L2 在 Adam 中失效：** 把 $\lambda \boldsymbol{\theta}_t$ 除以 $\sqrt{\hat{\mathbf{v}}_t}$ 反而*更少*地收缩高梯度权重。
- **跨优化器比较：** 比较每步的比例衰减 $\eta_0 \lambda$（AdamW 为 $0.002 \times 0.05 = 10^{-4}$）。
:::

::: {.col .fig}
@fig:ch07-mcnn-adamw-decoupled-decay
:::
:::
:::

::: {.slide title="标签平滑：为最优 logit 间隔设界"}
[损失正则化]{.kicker}

在标准的 one-hot 交叉熵（$-\log p_y$）下，把损失推向零会迫使真实类别 logit $z_y \to +\infty$，产生过度自信、校准不佳的预测：

- **软化后的目标分布：** *标签平滑*（Szegedy 等，2016）把概率 $1 - \epsilon$ 放在真实类别 $y$ 上，把 $\epsilon$ 均匀摊到全部 $K$ 个类（各 $\epsilon / K$）：
  $$l_\epsilon(\mathbf{p}, y) = -(1 - \epsilon)\log p_y - \frac{\epsilon}{K} \sum_{k=1}^K \log p_k$$
- **有限的最优 logit 间隔：** 在 $p_y^* = 1 - \epsilon + \epsilon/K$ 与 $p_k^* = \epsilon/K$（$k \neq y$）处取得最小值，此时 logit 间隔恰为有限值 $z_y^* - z_k^* = \log\bigl(1 + \frac{K(1-\epsilon)}{\epsilon}\bigr)$（例如 $K=3, \epsilon=0.1$ 时约 $3.33$）。
- **惩罚过度自信：** 对 logit $(10, 0, 0)$，$\epsilon=0.1$ 把损失从 $0.0001$ 提高到 $0.67$，把极端 logit 拉回来：

@!training-recipes-label-smoothing
:::

::: {.slide title="阶梯衰减对比带线性预热的余弦衰减"}
[学习率调度]{.kicker}

把我们的 30-epoch 阶梯调度与 45-epoch 余弦预热调度画在一起，可以说明现代配方为何抛弃了离散的阶梯下降：

::: {.cols .vc}
::: {.col}
- **预热（$0 \le t < t_{\textrm{w}}$）：** 线性爬升 $\eta_t = \eta_0 \cdot (t / t_{\textrm{w}})$，让 BatchNorm 滑动统计量和 AdamW 的二阶矩 $\hat{\mathbf{v}}_t$ 在全尺寸步长开始前达到平衡。
- **半余弦衰减（$t_{\textrm{w}} \le t \le T$）：**
  $$\eta_t = \frac{\eta_0}{2}\left(1 + \cos\frac{\pi(t - t_{\textrm{w}})}{T - t_{\textrm{w}}}\right)$$
  消除了下降时点的调参，并在第 $T$ 步平滑退火到 $0$。
:::

::: {.col .fig}
@!training-recipes-cosine-schedules-with-warmup
:::
:::
:::

::: {.slide title="Mixup 与 CutMix：混合样本与标签"}
[数据增强]{.kicker}

::: {.cols .vc}
::: {.col}
@training-recipes-mixup-1

- **凸组合（$\lambda \sim \mathrm{Beta}(\alpha, \alpha)$）：** Mixup 混合整张图像；CutMix 粘贴一块面积为 $1-\lambda$ 的矩形块，并按面积混合标签。
:::

::: {.col .fig}
@fig:ch07-mcnn-mixup-vs-cutmix
:::
:::
:::

::: {.slide title="可视化 Mixup 并与 CutMix 对比"}
[增强几何]{.kicker}

训练时 $\alpha = 0.2$ 使 $\lambda$ 集中在 $0$ 和 $1$ 附近；下面绘制 $\alpha = 2.0$（$\lambda \approx 0.5$），使叠加的服饰混合清晰可见：

::: {.cols .vc}
::: {.col}
- **线性决策边界：** 迫使网络预测在类别之间线性过渡，而不是在训练流形之外急剧振荡。
- **CutMix（Yun 等，2019）：** 由于全局 alpha 混合会制造鬼影式双重曝光，CutMix 从 $\mathbf{x}_j$ 裁一块面积占比 $1 - \lambda$ 的矩形贴到 $\mathbf{x}_i$ 上，并按精确的块面积混合标签，保持局部像素统计。
:::

::: {.col .fig}
@!training-recipes-mixup-2
:::
:::
:::

::: {.slide title="随机深度：丢弃整个残差分支"}
[结构正则化]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{x}_{\ell+1} = \mathbf{x}_\ell + \frac{b}{1 - p_\ell}\,f(\mathbf{x}_\ell), \qquad b \sim \mathrm{Bernoulli}(1 - p_\ell)$$

- **隐式的深度集成：** 逐样本丢弃整个残差分支，调度线性增长 $p_\ell = (\ell/L)p_{\max}$。
- **期望保持：** 乘以 $1/(1-p_\ell)$ 保持 $\mathbb{E}[\mathbf{x}_{\ell+1}] = \mathbf{x}_\ell + f(\mathbf{x}_\ell)$，评估时 $b \equiv 1$。
:::

::: {.col .fig}
@fig:ch07-mcnn-stochastic-depth-gate
:::
:::
:::

::: {.slide title="实现并验证 `drop_path`"}
[随机深度代码]{.kicker}

@-training-recipes-stochastic-depth
:::

::: {.slide title="实现并验证 `drop_path`（续）"}
[随机深度代码]{.kicker}

每样本采样一个 Bernoulli 掩码（`shape = (B, 1, 1, 1)`），把 1,000 个输入传入 `StochasticResidual(p=0.5)`，可确认约一半样本旁路了分支、与 $\textrm{ReLU}(\mathbf{X})$ 完全一致：

@!training-recipes-stochastic-depth
:::

::: {.slide title="模型权重的指数滑动平均（EMA）"}
[迭代平均]{.kicker}

接近收敛时，小批量噪声使 SGD/AdamW 的迭代值 $\boldsymbol{\theta}_t$ 在平坦损失谷的两壁间来回跳动。维护一个不可训练的影子副本 $\bar{\boldsymbol{\theta}}_t$ 可以平均掉这种振荡：

::: {.cols .vc}
::: {.col}
- **每次优化器步之后的 EMA 更新：**
  $$\bar{\boldsymbol{\theta}}_t \leftarrow \rho\,\bar{\boldsymbol{\theta}}_{t-1} + (1 - \rho)\,\boldsymbol{\theta}_t$$
- **有效记忆窗口 $1/(1-\rho)$：** 迭代值 $\boldsymbol{\theta}_{t-k}$ 携带权重 $(1-\rho)\rho^k$。
- **陷阱（窗口对训练长度）：** 在 $\rho = 0.99$（窗口 $100$ 步）下，即使到第 200 步，影子轨迹仍比 50 步的爬升低 $20\%$。务必选择 $1/(1-\rho) \ll T$（例如 $\rho = 0.9999$ 只适用于 $>50{,}000$ 步的运行）。
:::

::: {.col .fig}
@!training-recipes-averaging-weights
:::
:::
:::

::: {.slide title="对照实验：一个 ResNet-18 上的两种配方"}
[正面交锋]{.kicker}

::: {.cols .vc}
::: {.col}
- **`FashionMNIST10k` 上同一个 11.2M 的 ResNet-18：** 比较 `ClassicRecipe`（30 ep，SGD $\eta_0=0.05$，阶梯下降，one-hot 交叉熵）与 `ModernRecipe`（45 ep，AdamW $\eta_0=0.002$，余弦预热，Mixup $0.2$，标签平滑 $0.1$）。
- **结果：** `ModernRecipe` 在每次成对运行中都胜出 **+0.5 到 +1.5 个百分点**（$90.5\text{--}91.0\%$ 对 $89.0\text{--}90.5\%$）。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-classic-vs-modern-setup
:::
:::
:::

::: {.slide title="实现经典与现代训练步" except="tensorflow"}
[配方实现]{.kicker}

`ClassicRecipe` 和 `ModernRecipe` 共享 `ResNet18`，仅在两个方法上不同：

@training-recipes-one-network-two-recipes-2
:::

::: {.slide title="实现配方：调度与耦合权重衰减" only="tensorflow"}
[配方实现]{.kicker}

`ClassicRecipe` 和 `ModernRecipe` 共享 `ResNet18`，仅在两个方法上不同：

@-training-recipes-one-network-two-recipes-2[1-18]
:::

::: {.slide title="实现经典与现代训练步" only="tensorflow"}
@training-recipes-one-network-two-recipes-2[20-]
:::

::: {.slide title="基线轨迹：30 个 epoch 的经典配方 A"}
[经典配方训练曲线]{.kicker}

在 `ClassicRecipe`（30 个 epoch，无平滑交叉熵、无 Mixup）下，训练损失猛降到零附近，而验证损失随 logit 变得过度自信而回升到 $0.4\text{--}0.5$：

@!training-recipes-one-network-two-recipes-4
:::

::: {.slide title="诊断陷阱：绝不要比较原始训练损失"}
[解读配方曲线]{.kicker}

检查 `ModernRecipe` 的训练与验证曲线，会揭示一个让许多实践者中招的诊断陷阱：

::: {.cols .vc}
::: {.col}
- **为什么 `ModernRecipe` 下 `train_loss > val_loss`：** `train_loss` 在 Mixup 混合的图像上、以标签平滑的目标评估（其理论最小值远高于 $0$），而 `val_loss` 是在干净的未混合验证图像上的普通交叉熵。
- **更好的校准：** `ClassicRecipe` 下训练损失降到约 $0$，而过度自信的验证损失回升到 $0.4\text{--}0.5$；`ModernRecipe` 把验证损失保持在 $0.4$ 以下。
:::

::: {.col .fig}
@!training-recipes-one-network-two-recipes-5
:::
:::
:::

::: {.slide title="解读榜单：消融与分布漂移"}
[基准方法论]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 换优化器必重调学习率：** AdamW（$\eta_0 = 0.002$）与 SGD（$\eta_0 = 0.05$）相差 $25\times$。
- **2. ImageNet-V2 分布漂移（Recht 等，2019）：** 所有模型下降 $11\text{--}14\%$，但模型间的相对排序线性保持。
- **3. 下游迁移：** 一旦 ImageNet top-1 逼近其多标签上限，就应在 COCO 检测和分割上测试骨干网络。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-leaderboard-methodology
:::
:::
:::

::: {.slide title="概念检验：平滑后的 logit、EMA 与权重衰减"}
[概念检验]{.kicker}

用这三道计算题检验你对现代配方机制的理解：

1. **标签平滑下的最优 logit 差距：** 对 $K = 10$ 个类别、$\epsilon = 0.1$，标签平滑赋予真实类别的概率 $p_y^*$ 是多少？赋予 9 个错误类别各多少概率？最优 logit 差 $z_y^* - z_k^* = \log(p_y^* / p_k^*)$ 是多少？
2. **EMA 窗口对 epoch 数：** 在我们的 45-epoch `FashionMNIST10k` 运行中（每 epoch $79$ 步，共 $T = 3{,}555$ 步），$\rho = 0.999$ 的 EMA 平均了多少个 epoch？为什么这可能损害最终验证精度？
3. **EMA + BatchNorm 陷阱：** 评估时换入 EMA 影子权重 $\bar{\boldsymbol{\theta}}$ 后，为什么 BatchNorm 的滑动统计量 $(\hat{\mu}, \hat{\sigma}^2)$ 可能轻微失配？如何修复？

::: {.d2l-note .fragment .fade-up}
**Answers:**

1. $p_y^* = 1 - 0.1 + 0.1/10 = 0.91$，其余 9 个类各 $p_k^* = 0.1/10 = 0.01$。最优 logit 差为 $\log(0.91 / 0.01) = \log(91) \approx \mathbf{4.51}$（无平滑时为 $\infty$）。
2. 有效窗口为 $1/(1 - 0.999) = 1{,}000$ 步 $\approx \mathbf{12.7\text{ 个 epoch}}$（超过整个 45-epoch 运行的三分之一），会把平均拉回训练不足的早期权重。
3. BatchNorm 的 `moving_mean` 和 `moving_var` 是用实时权重 $\boldsymbol{\theta}_t$、以 $\rho_{\text{BN}} = 0.9$（10 步窗口）累积的，而不是用平滑后的权重 $\bar{\boldsymbol{\theta}}_t$。要么为 BN 缓冲区维护 EMA 影子副本，要么在 $\bar{\boldsymbol{\theta}}$ 冻结时对若干训练批跑一遍前向来重算新的 BN 统计量。
:::
:::

::: {.slide title="小结：现代训练配方的要点"}
[小结]{.kicker}

| 要素 | 数学表述 | 实践作用与调参法则 |
|:--|:--|:--|
| **AdamW** | $\boldsymbol{\theta}_{t+1} = (1 - \eta_t \lambda)\boldsymbol{\theta}_t - \eta_t \hat{\mathbf{m}}_t / (\sqrt{\hat{\mathbf{v}}_t} + \epsilon)$ | 把权重缩减 $\eta_t \lambda$ 与自适应梯度归一化解耦；基础学习率比 SGD 小约 $25\times$ |
| **余弦预热** | 在 $t_{\textrm{w}}$ 内线性爬升 $0 \to \eta_0$，随后 $\frac{\eta_0}{2}(1 + \cos\frac{\pi(t-t_{\textrm{w}})}{T-t_{\textrm{w}}})$ | 防止早期 BN/Adam 发散，免去阶梯下降时点的调参 |
| **标签平滑** | $l_\epsilon = -(1-\epsilon)\log p_y - \frac{\epsilon}{K}\sum_k \log p_k$ | 把最优 logit 差限定在 $\log(1 + K(1-\epsilon)/\epsilon)$，改善校准 |
| **Mixup / CutMix** | $\tilde{\mathbf{x}} = \lambda \mathbf{x}_i + (1-\lambda)\mathbf{x}_j$，$\tilde{\mathbf{y}} = \lambda \mathbf{y}_i + (1-\lambda)\mathbf{y}_j$ | 正则化类间路径；需要更长的训练周期（ImageNet 上 300–600 epoch） |
| **随机深度** | $\mathbf{x} + \frac{b}{1-p}f(\mathbf{x})$，逐样本 $b \sim \mathrm{Bernoulli}(1-p)$ | 训练时丢弃整个残差分支；$p_\ell$ 随深度从 $0$ 线性升到 $p_{\max}$ |
| **权重 EMA** | $\bar{\boldsymbol{\theta}}_t \leftarrow \rho \bar{\boldsymbol{\theta}}_{t-1} + (1-\rho)\boldsymbol{\theta}_t$ | 以零推断成本阻尼训练后期的振荡；保持窗口 $1/(1-\rho) \ll T$ |
:::

