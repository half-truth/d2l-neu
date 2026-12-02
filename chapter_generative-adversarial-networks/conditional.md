# 条件生成
:label:`sec_gan_conditional`

:numref:`sec_basic_gan` 和 :numref:`sec_dcgan` 中的生成器是*无条件*的：它们从边际数据分布 $p(x)$ 中抽取随机样本，却没有任何途径指定想要的类别、文本提示或输入图像。在原始 GAN 论文发表后不久，:citet:`Mirza.Osindero.2014` 便通过向生成器 $G(z, c)$ 和判别器 $D(x, c)$ 同时输入条件变量 $c$，提出了*条件 GAN*（conditional GAN，cGAN）。

在本节中，我们回答三个问题：

1. 条件化形式优化的目标是什么？它的最优评论者（critic）估计的是什么？
2. 条件变量 $c$ 应该如何融入生成器和判别器的架构？
3. 我们应当如何在条件对齐、样本保真度和类内多样性三方面分别评估一个条件生成器？

我们在 CIFAR-10 的 10 个类别上训练并评估一个类条件生成器，以此说明这些概念。

```{.python .input #conditional-conditional-generation}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #conditional-conditional-generation}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 条件化目标

### 最优条件评论者

设数据–条件对 $(x, c) \sim p(x, c)$ 取自联合数据分布，其中 $c$ 可以是离散的类别标签、文本嵌入或图像。为了匹配条件边际分布 $p(c)$，我们从真实数据中采样 $c \sim p(c)$，并生成 $x' = G(z, c) \sim q(\cdot \mid c)$，从而诱导出生成的联合分布 $q(x, c) = p(c)\,q(x \mid c)$。条件化对数损失目标就是把经典的二元对数损失形式（:numref:`sec_basic_gan`）应用于对 $(x, c)$：

$$
\begin{aligned}
V(D) &= \mathbb{E}_{(x, c) \sim p}\big[\log \sigma(D(x, c))\big] \\
&\quad + \mathbb{E}_{c \sim p(c),\; x' \sim q(\cdot \mid c)}\big[\log \sigma(-D(x', c))\big].
\end{aligned}
$$
:eqlabel:`eq_gan_cond_V`

由于对 $D(x, c)$ 的逐点优化与乘积空间 $\mathcal{X} \times \mathcal{C}$ 上无条件情形的推导完全相同，最优条件评论者就是联合密度的对数比值，其中共享的边际分布 $p(c)$ 相互抵消：

$$
\begin{aligned}
D^\star(x, c)
&= \log \frac{p(x, c)}{q(x, c)}
= \log \frac{p(c)\, p(x \mid c)}{p(c)\, q(x \mid c)}
= \log \frac{p(x \mid c)}{q(x \mid c)} .
\end{aligned}
$$
:eqlabel:`eq_gan_cond_dstar`

因此，对每个条件 $c$，最优评论者计算的是条件分布 $p(\cdot \mid c)$ 与 $q(\cdot \mid c)$ 之间的对数密度比。将 $D^\star(x, c)$ 代回 :eqref:`eq_gan_cond_V`，便得到期望条件 Jensen–Shannon 散度：

$$
\begin{aligned}
\max_D V(D)
&= \mathbb{E}_{c \sim p(c)}\Big[\, 2\, \mathrm{JS}\big(p(\cdot \mid c),\, q(\cdot \mid c)\big) \Big] - 2 \log 2 .
\end{aligned}
$$
:eqlabel:`eq_gan_cond_value`

当且仅当对每个满足 $p(c) > 0$ 的条件 $c$ 都有 $q(\cdot \mid c) = p(\cdot \mid c)$ 时，它才取得全局最小值 $-2\log 2$。

### 条件匹配与边际匹配

让每个条件切片都满足 $q(\cdot \mid c) = p(\cdot \mid c)$，严格强于匹配边际图像分布 $q(x) = p(x)$。例如，假设某个 CIFAR-10 生成器能产生逼真的图像，却把所有类别标签循环移位（$q(\cdot \mid c) = p(\cdot \mid c + 1)$）。由于 10 个类别的先验概率相等，均为 $p(c) = 1/10$，它的边际图像分布 $q(x)$ 与 $p(x)$ 完全吻合，达到了无条件散度的最小值 $\mathrm{JS}(p(x), q(x)) = 0$。然而在条件化目标 :eqref:`eq_gan_cond_value` 中，每个切片都在与错误的类别比较（$\mathrm{JS}(p(\cdot \mid c), p(\cdot \mid c+1)) \approx \log 2$），从而产生接近最大值的条件散度（练习 :exref:`ex_conditional-verify-decomposition-eqref-eq`）。

反过来，值得注意的是，在 :eqref:`eq_gan_cond_value` 中每个条件 $c$ 都按其先验频率 $p(c)$ 加权：概率为 $p(c) = \epsilon$ 的稀有条件对目标的贡献至多为 $2\epsilon \log 2$，因此类别不平衡的数据集往往需要类别均衡的采样，以防止生成器忽略稀有类别。

## 条件化架构

### 三种条件化机制

:numref:`fig_gan_conditioning` 展示了将条件 $c$ 输入生成器或判别器的三种主要方式：

1. *拼接*：:cite:`Mirza.Osindero.2014` 将 $c$ 嵌入为向量 $e_c$，并与隐向量 $z$ 拼接（或在空间特征图上广播后拼接）。
2. *特征调制*：通过 $c$ 的可学习函数对中间特征图 $h$ 的每个通道进行缩放和平移：$a(c) \odot h + b(c)$。当 $h$ 先经过归一化时，这就是*条件批量归一化* :cite:`De-Vries.Strub.Mary.ea.2017,Brock.Donahue.Simonyan.2019`（或 AdaIN / FiLM），在生成器的每个分辨率上注入条件。
3. *投影判别器头部*：:cite:`Miyato.Koyama.2018` 取类别嵌入 $e_c$ 与判别器池化特征向量 $\phi(x)$ 的内积，再加上一个无条件分数 $\psi_0(x)$。

![GAN 的三种条件化机制。左：拼接把嵌入 $e_c$ 附加到输入或特征图上。中：特征调制施加依赖于条件的逐通道缩放和平移 $a(c) \odot h + b(c)$。右：投影判别器头部计算 $e_c^\top \phi(x) + \psi_0(x)$。](../img/mdl-gan-conditioning.svg)
:label:`fig_gan_conditioning`

下面我们实现 `Modulate`，它使用初始化为 $a(c) = 1$、$b(c) = 0$（即恒等映射）的逐类别缩放和平移嵌入表，并验证对类别 3 的一次梯度更新只修改嵌入表的第 3 行。

```{.python .input #conditional-three-ways-in-1}
%%tab pytorch
class Modulate(nn.Module):
    """Scale and shift each channel of h by a(c) and b(c), one row per class."""
    def __init__(self, num_classes, channels):
        super().__init__()
        self.a = nn.Embedding(num_classes, channels)
        self.b = nn.Embedding(num_classes, channels)
        nn.init.ones_(self.a.weight)   # a(c) = 1, b(c) = 0: the identity
        nn.init.zeros_(self.b.weight)

    def forward(self, h, c):
        return self.a(c)[:, :, None, None] * h + self.b(c)[:, :, None, None]
```

```{.python .input #conditional-three-ways-in-1}
%%tab jax
class Modulate(nnx.Module):
    """Scale and shift each channel of h by a(c) and b(c), one row per class."""
    def __init__(self, num_classes, channels, *, rngs):
        # a(c) = 1, b(c) = 0: the identity
        self.a = nnx.Embed(num_classes, channels, rngs=rngs,
                           embedding_init=nnx.initializers.ones)
        self.b = nnx.Embed(num_classes, channels, rngs=rngs,
                           embedding_init=nnx.initializers.zeros)

    def __call__(self, h, c):
        return self.a(c)[:, None, None, :] * h + self.b(c)[:, None, None, :]
```

在运行该层之前，我们可以预测两件事。初始化时，无论类别是什么，输出都必须等于输入。而对一个只请求类别 3（按下文使用的 CIFAR-10 顺序为 cat）的批次做一次梯度更新，必须且只会改变每张表的第 3 行，因为嵌入查找只把梯度传给它读取过的行。这个检查朝着玩具目标 $2h + 1$ 做一步。

```{.python .input #conditional-three-ways-in-2}
%%tab pytorch
torch.manual_seed(0)
mod = Modulate(10, 8)
h = torch.randn(10, 8, 4, 4)  # one feature map per class
with torch.no_grad():
    print('at initialization: max |out - h| =',
          float((mod(h, torch.arange(10)) - h).abs().max()))
a0, b0 = mod.a.weight.detach().clone(), mod.b.weight.detach().clone()
c3 = torch.full((10,), 3)  # a batch that requests class 3 only
loss = ((mod(h, c3) - (2 * h + 1)) ** 2).mean()
loss.backward()
torch.optim.SGD(mod.parameters(), lr=0.1).step()
rows = lambda w, w0: (w != w0).any(1).nonzero().flatten().tolist()
print('after one step on class 3: rows changed in a', rows(mod.a.weight, a0),
      'and in b', rows(mod.b.weight, b0))
```

```{.python .input #conditional-three-ways-in-2}
%%tab jax
mod = Modulate(10, 8, rngs=nnx.Rngs(0))
h = jax.random.normal(jax.random.key(0), (10, 4, 4, 8))  # one map per class
print('at initialization: max |out - h| =',
      float(jnp.abs(mod(h, jnp.arange(10)) - h).max()))
a0, b0 = mod.a.embedding[...], mod.b.embedding[...]
c3 = jnp.full(10, 3)  # a batch that requests class 3 only
grads = nnx.grad(lambda m: ((m(h, c3) - (2 * h + 1)) ** 2).mean())(mod)
nnx.Optimizer(mod, optax.sgd(0.1), wrt=nnx.Param).update(mod, grads)
rows = lambda w, w0: np.nonzero(np.any(w != w0, axis=1))[0].tolist()
print('after one step on class 3: rows changed in a',
      rows(mod.a.embedding[...], a0), 'and in b',
      rows(mod.b.embedding[...], b0))
```

### 用贝叶斯法则推导投影头部

将贝叶斯法则 $p(x \mid c) = p(c \mid x)p(x)/p(c)$ 应用于 :eqref:`eq_gan_cond_dstar` 的分子和分母（共享先验 $p(c)$），可以把最优条件评论者分解为两项：

$$
\log \frac{p(x \mid c)}{q(x \mid c)}
\;=\; \log \frac{p(c \mid x)}{q(c \mid x)} + \log \frac{p(x)}{q(x)} .
$$
:eqlabel:`eq_gan_cond_bayes`

第一项度量*类别对齐*（即 $x$ 处真实类别后验与生成类别后验的对数比），第二项度量*无条件样本真实性*。如果我们把两个类别后验都建模为共享特征表示 $\phi(x)$ 上的 softmax 分类器，即 $p(c \mid x) \propto \exp(u_c^\top \phi(x))$、$q(c \mid x) \propto \exp(w_c^\top \phi(x))$，那么它们的对数比就是 $(u_c - w_c)^\top \phi(x)$ 加上一个与 $c$ 无关的对数配分函数差。把对数配分函数差和 $\log(p(x)/q(x))$ 吸收进单个标量头部 $\psi_0(x)$，并令 $e_c = u_c - w_c$，就得到 :citet:`Miyato.Koyama.2018` 的*投影判别器*（练习 :exref:`ex_conditional-projection-derivation-modeled-both`；并与练习 :exref:`ex_conditional-auxiliary-classifier-bias` 中的辅助分类器 GAN 比较）：

$$
D(x, c) \;=\; e_c^\top \phi(x) + \psi_0(x).
$$
:eqlabel:`eq_gan_cond_projection`

## 在 CIFAR-10 上进行类条件生成

我们现在在 CIFAR-10 的 50,000 张带标签 $32 \times 32$ 训练图像（每类 5,000 张，通过 `d2l.load_cifar10_arrays` 加载）上训练一个类条件生成器。

```{.python .input #conditional-class-conditional-cifar-10}
%%tab pytorch
classes = ['airplane', 'automobile', 'bird', 'cat', 'deer',
           'dog', 'frog', 'horse', 'ship', 'truck']
device = d2l.try_gpu()
train_X, train_y, test_X, test_y = d2l.load_cifar10_arrays()
first = [int((train_y == c).nonzero()[0]) for c in range(10)]
d2l.show_images(train_X[first].cpu().permute(0, 2, 3, 1) / 2 + 0.5,
                num_rows=2, num_cols=5, titles=classes);
```

```{.python .input #conditional-class-conditional-cifar-10}
%%tab jax
classes = ['airplane', 'automobile', 'bird', 'cat', 'deer',
           'dog', 'frog', 'horse', 'ship', 'truck']
train_X, train_y, test_X, test_y = d2l.load_cifar10_arrays()
first = [int(np.nonzero(np.asarray(train_y) == c)[0][0]) for c in range(10)]
d2l.show_images(np.asarray(train_X[np.array(first)]) / 2 + 0.5,
                num_rows=2, num_cols=5, titles=classes);
```

### 条件生成器与投影评论者

我们在 $32 \times 32$ 分辨率下扩展 `d2l.Generator` 和 `d2l.Discriminator`（:numref:`sec_dcgan`）：

- `CondGenerator` 把一个广播到 $4 \times 4 \times 64$ 的 64 维单位方差类别嵌入传入生成器的 `extra` 输入槽（练习 :exref:`ex_conditional-modulated-generator` 将这种输入拼接方式与逐块的 `Modulate` 层进行比较）。
- `ProjectionCritic` 将 $4 \times 4$ 特征图 `self.phi(x)` 沿空间求和得到 $\phi(x)$，并计算 $e_c^\top \phi(x) + \psi_0(\phi(x))$（:eqref:`eq_gan_cond_projection`），同时把 $e_c$ 初始化为 0，使评论者起步时是一个无条件判别器。

```{.python .input #conditional-a-conditional-backbone-at-32-by-32-1}
%%tab pytorch
class CondGenerator(d2l.Generator):
    """The backbone generator with a class embedding as extra 4x4 maps."""
    def __init__(self, latent_dim, resolution, base_ch, embed_dim=64,
                 num_classes=10):
        super().__init__(latent_dim, resolution, base_ch, extra_ch=embed_dim)
        self.embed = nn.Embedding(num_classes, embed_dim)  # unit variance

    def forward(self, z, y):
        ec = self.embed(y)[:, :, None, None].expand(-1, -1, 4, 4)
        return super().forward(z, ec)
```

```{.python .input #conditional-a-conditional-backbone-at-32-by-32-1}
%%tab jax
class CondGenerator(d2l.Generator):
    """The backbone generator with a class embedding as extra 4x4 maps."""
    def __init__(self, latent_dim, resolution, base_ch, embed_dim=64,
                 num_classes=10, *, rngs):
        super().__init__(latent_dim, resolution, base_ch, extra_ch=embed_dim,
                         rngs=rngs)
        self.embed = nnx.Embed(num_classes, embed_dim, rngs=rngs,
                               embedding_init=nnx.initializers.normal(1.0))

    def __call__(self, z, y):
        e = self.embed(y)[:, None, None, :]
        ec = jnp.broadcast_to(e, (z.shape[0], 4, 4, e.shape[-1]))
        return super().__call__(z, ec)
```

:begin_tab:`jax`
`nnx.Embed` 的默认初始化器以嵌入宽度的平方根的倒数（此处为八分之一）为标准差抽取条目，因此代码显式要求单位方差。
:end_tab:

`ProjectionCritic` 实现了 :eqref:`eq_gan_cond_projection`。基类的 `phi` 返回混合卷积之后的 $4 \times 4$ 特征图；沿空间位置求和便得到 $\phi(x)$。在 $\phi(x)$ 上的线性头部给出 $\psi_0(x)$，它替换了读取展平特征图的基类头部；另有一张表为每个类别保存一个嵌入 $e_c$。该表从零开始，因此评论者起步时是一个无条件评论者，并从数据中学习标签项。

```{.python .input #conditional-a-conditional-backbone-at-32-by-32-2}
%%tab pytorch
class ProjectionCritic(d2l.Discriminator):
    """The backbone critic with a projection head: e_c . phi(x) + psi_0(x)."""
    def __init__(self, resolution, base_ch, num_classes=10):
        super().__init__(resolution, base_ch)
        width = self.mix.out_channels
        self.head = nn.Linear(width, 1)  # psi_0 on the pooled features
        d2l.fan_in_init(self.head)
        self.embed = nn.Embedding(num_classes, width)
        nn.init.zeros_(self.embed.weight)  # start as an unconditional critic

    def forward(self, x, y):
        phi = self.phi(x).sum(dim=(2, 3))  # sum over the 4x4 positions
        return (self.embed(y) * phi).sum(dim=1) + self.head(phi).squeeze(-1)

net_G, net_D = CondGenerator(100, 32, 256), ProjectionCritic(32, 64)
print(net_G(torch.zeros(2, 100), torch.zeros(2, dtype=torch.long)).shape)
print(net_D(torch.zeros(2, 3, 32, 32),
            torch.zeros(2, dtype=torch.long)).shape)
```

```{.python .input #conditional-a-conditional-backbone-at-32-by-32-2}
%%tab jax
class ProjectionCritic(d2l.Discriminator):
    """The backbone critic with a projection head: e_c . phi(x) + psi_0(x)."""
    def __init__(self, resolution, base_ch, num_classes=10, *, rngs):
        super().__init__(resolution, base_ch, rngs=rngs)
        width = self.mix.out_features
        self.head = nnx.Linear(width, 1, kernel_init=d2l.fan_in_init,
                               rngs=rngs)  # psi_0 on the pooled features
        self.embed = nnx.Embed(num_classes, width, rngs=rngs,
                               embedding_init=nnx.initializers.zeros)

    def __call__(self, x, y):
        phi = self.phi(x).sum(axis=(1, 2))  # sum over the 4x4 positions
        return (self.embed(y) * phi).sum(axis=1) + self.head(phi).squeeze(-1)

net_G = CondGenerator(100, 32, 256, rngs=nnx.Rngs(0))
net_D = ProjectionCritic(32, 64, rngs=nnx.Rngs(0))
print(net_G(jnp.zeros((2, 100)), jnp.zeros(2, dtype=jnp.int32)).shape)
print(net_D(jnp.zeros((2, 32, 32, 3)), jnp.zeros(2, dtype=jnp.int32)).shape)
```

### 使用同类配对训练

我们使用 `d2l.train_r3gan`（:numref:`sec_dcgan`）训练 15,000 步，批大小为 128，梯度惩罚权重 $\gamma = 0.5$。在每个小批量中，生成图像都以真实小批量的精确类别标签 $y$ 为条件，因此相对论配对损失 $\log \sigma(D(x, c) - D(x', c))$ 总是在比较*同*一类别 $c$ 的真实图像和生成图像。值得注意的是，由于比较完全发生在类别内部，$D(x, c)$ 在每个类别独立附加常数 $\zeta_c$ 的意义下是平移不变的（练习 :exref:`ex_conditional-critic-classifier`）；在 512 个测试对上记录的留出配对排序准确率 $\hat P(D(x, c) > D(x', c))$ 对这些逐类别平移不敏感。

```{.python .input #conditional-training-with-the-chapter-s-loss-2}
%%tab pytorch
torch.manual_seed(0)  # the initialization
net_G = CondGenerator(100, 32, 256).to(device)
net_D = ProjectionCritic(32, 64).to(device)
gamma = 0.5
ema_G, history = d2l.train_r3gan(
    net_G, net_D, d2l.rpgan_loss_D, d2l.rpgan_loss_G, gamma, 15000, train_X,
    train_y, eval_images=test_X, eval_labels=test_y, eval_size=512,
    batch_size=128, seed=1)
```

```{.python .input #conditional-training-with-the-chapter-s-loss-2}
%%tab jax
rngs = nnx.Rngs(0)  # the initialization
net_G = CondGenerator(100, 32, 256, rngs=rngs)
net_D = ProjectionCritic(32, 64, rngs=rngs)
gamma = 0.5
ema_G, history = d2l.train_r3gan(
    net_G, net_D, d2l.rpgan_loss_D, d2l.rpgan_loss_G, gamma, 15000, train_X,
    train_y, eval_images=test_X, eval_labels=test_y, eval_size=512,
    batch_size=128, seed=1)
```

我们对最后 5,000 步的日志取平均，配对准确率还对最初 2,000 步取平均。

```{.python .input #conditional-training-with-the-chapter-s-loss-3}
%%tab pytorch, jax
loss_D, loss_G, pen, acc = (np.mean(v[-5000 // 250:]) for v in (
    history['loss_D'], history['loss_G'], history['R1'] + history['R2'],
    history['accuracy']))
acc_early = history['accuracy'][history['step'] <= 2000].mean()
print(f'last 5,000 steps: critic loss {loss_D:.2f} (+ penalty '
      f'{gamma / 2 * pen:.3f}), generator loss {loss_G:.2f}, '
      f'pair accuracy {acc:.2f}')
print(f'first 2,000 steps: pair accuracy {acc_early:.2f}')
```

绘制 `loss_D`、`loss_G` 和留出 `accuracy` 在全部
15,000 步上的完整轨迹，可以看出投影评论者和条件
生成器多快就进入了一个稳定的博弈：

```{.python .input #conditional-training-with-the-chapter-s-loss-4}
%%tab pytorch, jax
steps = history['step']
fig, axes = d2l.plt.subplots(1, 2, figsize=(9, 3.2))
d2l.plot(steps, [history['loss_D'], history['loss_G'],
                 np.full_like(steps, np.log(2))], 'step', 'loss',
         legend=['critic (pairing part)', 'generator', 'log 2'],
         fmts=('-', '--', 'k:'), yscale='log', axes=axes[0])
d2l.plot(steps, [history['accuracy'], np.full_like(steps, 0.5)], 'step',
         'held-out pair accuracy', ylim=[0.3, 1], fmts=('-', 'k:'),
         axes=axes[1]);
```

经历最初的暂态之后，评论者的配对损失稳定在 $0.52$ 附近（低于 $\log 2 \approx 0.69$），留出同类配对排序准确率则稳定在 $0.80$ 左右。

### 类条件样本

下面我们从 `ema_G` 为 CIFAR-10 的 10 个类别各生成 9 个样本。

```{.python .input #conditional-training-with-the-chapter-s-loss-5}
%%tab pytorch
torch.manual_seed(42)
z = torch.randn(90, 100, device=device)
y = torch.arange(10, device=device).repeat_interleave(9)  # nine per class
with torch.no_grad():
    imgs = ema_G(z, y)
panels = [d2l.tile_images(imgs[9 * c:9 * (c + 1)], 3) for c in range(10)]
d2l.show_images(panels, 2, 5, titles=classes, scale=2);
```

```{.python .input #conditional-training-with-the-chapter-s-loss-5}
%%tab jax
z = jax.random.normal(jax.random.key(42), (90, 100))
y = jnp.repeat(jnp.arange(10), 9)  # nine per class
imgs = ema_G(z, y)
panels = [d2l.tile_images(imgs[9 * c:9 * (c + 1)], 3) for c in range(10)]
d2l.show_images(panels, 2, 5, titles=classes, scale=2);
```

每个 $3 \times 3$ 面板都体现了其请求类别的视觉特征（例如飞机和轮船有蓝天与水面，青蛙和鹿有绿色枝叶，汽车和卡车有道路背景），同时在 9 个隐变量采样之间姿态和颜色各不相同。

## 评估条件生成器

一个条件生成器可能在三个不同的维度上失败：

1. *类别错误*（条件对齐差），
2. *图像不真实*（样本保真度差），或
3. *缺乏类内多样性*（每个类别内部的模式丢失）。

如 :numref:`tab_gan_cond_failures` 所总结，没有任何单一指标能覆盖全部三种失败模式。因此我们组合使用一个*裁判分类器*（度量类别对齐）、边际特征距离（FD 和 $\mathrm{MMD}^2$）以及*逐类别*的 $K$-NN 精确率和召回率。

:评估指标对条件生成失败模式的敏感性。
:label:`tab_gan_cond_failures`

| 失败模式 | 类别对齐 | 边际 FD、$\mathrm{MMD}^2$ | 逐类别精确率 | 逐类别召回率 |
|:--|:--|:--|:--|:--|
| 类别错误 | 能检测 | 盲区 | 能检测 | 能检测 |
| 图像保真度差 | 部分检测 | 能检测 | 能检测 | 部分检测 |
| 类内多样性低 | 盲区（可能奖励） | 能检测 | 盲区（可能奖励） | 能检测 |

### 裁判分类器与类别对齐

我们训练 3 块结构的 CIFAR-10 分类器 `d2l.FeatureCNN`（:numref:`sec_dcgan`）15 轮，作为独立的裁判（测试准确率约 $78\%$），并同时使用它的类别预测和 128 维倒数第二层特征。

```{.python .input #conditional-measuring-condition-alignment-1}
%%tab pytorch
torch.manual_seed(0)
cnn = d2l.FeatureCNN(resolution=32).to(device)
d2l.train_feature_cnn(cnn, train_X, train_y, shift=4)
pred = d2l.batched(cnn, test_X).argmax(1)
cls_acc = [float((pred[test_y == c] == c).float().mean())
           for c in range(10)]
print(f'CIFAR-10 test accuracy: {float((pred == test_y).float().mean()):.3f}')
```

```{.python .input #conditional-measuring-condition-alignment-1}
%%tab jax
cnn = d2l.FeatureCNN(resolution=32, rngs=nnx.Rngs(1))
d2l.train_feature_cnn(cnn, train_X, train_y, shift=4)
pred = d2l.batched(cnn, test_X).argmax(1)
cls_acc = [float((pred[test_y == c] == c).mean()) for c in range(10)]
print(f'CIFAR-10 test accuracy: {float((pred == test_y).mean()):.3f}')
```

我们从 `ema_G` 为每个类别生成 500 张图像，把裁判在生成图像上的分类准确率（*对齐度*）与它在每个类别的真实测试图像上的准确率进行比较。

```{.python .input #conditional-alignment-per-class-1}
%%tab pytorch
def generate(seed, n=500):
    """n images of each class from the EMA generator, in class order."""
    torch.manual_seed(seed)
    z = torch.randn(10 * n, 100, device=device)
    y = torch.arange(10, device=device).repeat_interleave(n)
    with torch.no_grad():
        return torch.cat([ema_G(z_k, y_k) for z_k, y_k in
                          zip(z.split(1000), y.split(1000))])

raw = generate(7)
gen = raw.clamp(-1, 1)
yg = np.repeat(np.arange(10), 500)  # the requested classes
pred_gen = d2l.batched(cnn, gen).argmax(1).cpu().numpy()
align = [float((pred_gen[yg == c] == c).mean()) for c in range(10)]
```

```{.python .input #conditional-alignment-per-class-1}
%%tab jax
def generate(seed, n=500):
    """n images of each class from the EMA generator, in class order."""
    z = jax.random.normal(jax.random.key(seed), (10 * n, 100))
    y = jnp.repeat(jnp.arange(10), n)
    return jnp.concatenate([ema_G(z[i:i + 1000], y[i:i + 1000])
                            for i in range(0, 10 * n, 1000)])

raw = generate(7)
gen = jnp.clip(raw, -1, 1)
yg = np.repeat(np.arange(10), 500)  # the requested classes
pred_gen = np.asarray(d2l.batched(cnn, gen).argmax(1))
align = [float((pred_gen[yg == c] == c).mean()) for c in range(10)]
```

把 `align` 与裁判在 10 个类别真实测试
图像上的准确率 `cls_acc` 并排列表，可以看出
`ema_G` 对请求的类别标签遵循得如何：

```{.python .input #conditional-measuring-condition-alignment-2}
%%tab pytorch, jax
print(f'{"class":12s}{"alignment":>11s}{"real":>7s}{"gap":>7s}')
for name, a, r in zip(classes + ['mean'], align + [np.mean(align)],
                      cls_acc + [np.mean(cls_acc)]):
    print(f'{name:12s}{a:11.2f}{r:7.2f}{a - r:+7.2f}')
```

10 个类别上的平均类别对齐度为 $0.72\text{--}0.74$，只比裁判在真实 CIFAR-10 测试图像上的准确率（$0.78$）低 $4\text{--}6$ 个百分点。

### 保真度与类内多样性

接下来，我们把每个类别的 1,000 张测试图像划分为 500 张图像的参考集（`f_real`）和 500 张图像的真实底线集（`f_real2`），计算边际 FD 和 $\mathrm{MMD}^2$（`d2l.fid_score`、`d2l.kid_score`），以及逐类别的 $K$-NN 精确率和召回率（$K = 3$ 时的 `d2l.precision_recall`）。

```{.python .input #conditional-fidelity-and-within-class-diversity-1}
%%tab pytorch
features = lambda imgs: d2l.batched(cnn.features, imgs).cpu().numpy()
out_of_range = float((raw.abs() > 1).float().mean())
idx = test_y.argsort(stable=True).reshape(10, 1000)  # row c: class c
f_real = features(test_X[idx[:, :500].flatten()])    # the reference
f_real2 = features(test_X[idx[:, 500:].flatten()])   # the floor
f_gen = features(gen)
f_gen2 = features(generate(8).clamp(-1, 1))          # a second draw
idx, pred_real = idx.cpu().numpy(), pred.cpu().numpy()
```

```{.python .input #conditional-fidelity-and-within-class-diversity-1}
%%tab jax
features = lambda imgs: np.asarray(d2l.batched(cnn.features, imgs))
out_of_range = float((jnp.abs(raw) > 1).mean())
idx = jnp.argsort(test_y, stable=True).reshape(10, 1000)  # row c: class c
f_real = features(test_X[idx[:, :500].flatten()])    # the reference
f_real2 = features(test_X[idx[:, 500:].flatten()])   # the floor
f_gen = features(gen)
f_gen2 = features(jnp.clip(generate(8), -1, 1))      # a second draw
idx, pred_real = np.asarray(idx), np.asarray(pred)
```

现在我们针对参考集 `f_real`，比较真实测试底线 `f_real2` 与两组生成样本
（`f_gen`、`f_gen2`）的边际特征距离（`d2l.fid_score`）和 MMD
平方（`d2l.kid_score`），并检查原始像素值越界比例
`out_of_range`：

```{.python .input #conditional-measuring-condition-alignment-4}
%%tab pytorch, jax
draws = {'real (the floor)': f_real2, 'generated': f_gen,
         'generated, second draw': f_gen2}
print(f'{"against the reference":24s}{"FD (CIFAR-CNN)":>16s}'
      f'{"MMD^2 (CIFAR-CNN)":>19s}')
for name, f in draws.items():
    print(f'{name:24s}{d2l.fid_score(f, f_real):16.2f}'
          f'{d2l.kid_score(f, f_real):19.3f}')
print(f'generated values outside [-1, 1]: {out_of_range:.3f}')
```

在 FD 上，生成集离参考集的距离是底线集的十到十二倍，且第二次采样对 FD 的改变不足十分之一，因此这个距离属于生成器本身，而非某一次采样。在 $\mathrm{MMD}^2$ 上，底线集在其噪声范围内位于零点，生成集约为 0.11。在截断之前，约百分之一的原始值落在 $[-1, 1]$ 之外，因此截断只改变很少的像素，也掩盖不了什么。

这些距离把所有差异压缩成一个数字。逐类别的精确率和召回率则区分两类差异：与该类别任何真实图像都不像的生成图像，以及与任何生成图像都不像的真实图像。围绕每个特征向量，画一个延伸到其所在集合中第三近邻的球（:numref:`subsec_gan_precision_recall`）。*精确率*是落入某个类别 $c$ 的真实球内的类别 $c$ 生成图像的比例，*召回率*是落入某个生成球内的类别 $c$ 真实图像的比例。代码单元针对参考集为每个类别计算这两者，打印它们在各类别上的均值和最差类别，最后给出类内特征方差——每个类别内部特征方差在特征和类别上的平均。

```{.python .input #conditional-fidelity-and-within-class-diversity-2}
%%tab pytorch, jax
by_class = lambda f: np.asarray(f).reshape(10, -1, f.shape[-1])

def pr_by_class(f):
    """Precision and recall of each class of f against the reference."""
    return np.array([d2l.precision_recall(r, g) for r, g in
                     zip(by_class(f_real), by_class(f))])

print(f'{"per class, k = 3":24s}{"precision":>10s}{"worst class":>17s}'
      f'{"recall":>8s}{"worst class":>17s}')
for name, f in draws.items():
    pr = pr_by_class(f)
    lo = pr.argmin(0)
    print(f'{name:24s}{pr[:, 0].mean():10.2f}{classes[lo[0]]:>12s}'
          f'{pr[lo[0], 0]:5.2f}{pr[:, 1].mean():8.2f}'
          f'{classes[lo[1]]:>12s}{pr[lo[1], 1]:5.2f}')
# Variance within each class, averaged over features and classes
cvar = lambda f: float(by_class(f).astype(np.float64).var(1).mean())
print(f'within-class feature variance: generated {cvar(f_gen):.3f}, '
      f'real {cvar(f_real):.3f}, the floor {cvar(f_real2):.3f}')
```

逐类别精确率对生成图像（$0.90$）实际上*高于*真实底线集（$0.85$），说明生成特征很好地落在真实类别簇内部；而逐类别召回率则明显更低（$0.58$ 对 $0.83$，并伴有约低 20% 的类内特征方差），表明生成器集中在每个类别的众数附近，而没有覆盖它们的全部多样性。

### 质心–原型基线

为了看清高对齐度和高精确率为何能掩盖多样性的缺失，我们构造一个*原型基线*：选取特征离各自类别质心最近的每类 100 张真实底线图像，并把它们与每类 100 张随机选取的真实底线图像和 100 张生成图像进行比较。

```{.python .input #conditional-a-prototype-baseline}
%%tab pytorch, jax
floor = by_class(f_real2)  # test images 500-999 of each class
dist = ((floor - floor.mean(1, keepdims=True)) ** 2).sum(-1)
near = np.argsort(dist, axis=1)[:, :100]  # 100 distinct images per class
rows = np.arange(10)[:, None]
sets = {  # 100 images per class: features and the referee's predictions
    'real, random': (floor[:, :100], pred_real[idx[:, 500:600]]),
    'real, nearest centroid': (floor[rows, near],
                               pred_real[idx[:, 500:][rows, near]]),
    'generated': (by_class(f_gen)[:, :100],
                  pred_gen.reshape(10, 500)[:, :100])}
print(f'{"100 per class":24s}{"alignment":>10s}{"FD":>7s}{"MMD^2":>8s}'
      f'{"precision":>10s}{"recall":>8s}')
for name, (f, p) in sets.items():
    f = f.reshape(1000, -1)
    prec, rec = pr_by_class(f).mean(0)
    print(f'{name:24s}{(p == rows).mean():10.2f}'
          f'{d2l.fid_score(f, f_real):7.2f}{d2l.kid_score(f, f_real):8.3f}'
          f'{prec:10.2f}{rec:8.2f}')
```

正如 :numref:`tab_gan_cond_failures` 所预测的，最近质心原型获得了近乎完美的对齐度（约 $0.9$，高于随机真实图像）和精确率（约 $0.97$），但召回率严重退化（不足 $0.4$，对约 $0.85$），FD 也更差（约 $3$ 对 $0.43$），因为它们的特征协方差被人为收缩了。BigGAN 的*截断技巧*正是通过把隐分布 $z$ 向零截断，故意用召回率换取更高的精确率和对齐度（练习 :exref:`ex_conditional-biggan-s-truncation-trick`）。

## 小结

以 $c \sim p(c)$ 同时条件化生成器 $G(z, c)$ 和评论者 $D(x, c)$，得到最优的逐切片评论者 $D^\star(x, c) = \log(p(x \mid c)/q(x \mid c))$，并把期望条件散度最小化到 $\mathbb{E}_{c \sim p(c)}[2\,\mathrm{JS}(p(\cdot \mid c), q(\cdot \mid c))] - 2\log 2$。应用贝叶斯法则可把 $D^\star(x, c)$ 分解为类别对齐项 $\log(p(c \mid x)/q(c \mid x))$ 与无条件真实性项 $\log(p(x)/q(x))$，由此引出投影判别器头部 $D(x, c) = e_c^\top \phi(x) + \psi_0(x)$ :cite:`Miyato.Koyama.2018`。评估条件生成器需要把条件对齐（通过独立的裁判分类器）、样本保真度（逐类别精确率）和类内多样性（逐类别召回率与特征距离）分开衡量。缺少召回率指标时，一个只输出经典类别原型的生成器也能获得很高的分类器对齐度和精确率，同时却让类内多样性坍缩。

## 练习

1. [code] **密度已知的高斯切片。** 设 $c \in \{1, 2\}$ 等概率，$p(\cdot \mid 1) = \mathcal{N}(-2, 1)$，$p(\cdot \mid 2) = \mathcal{N}(2, 1)$，且 $q(\cdot \mid 1) = \mathcal{N}(0, 1)$，$q(\cdot \mid 2) = \mathcal{N}(2, 1)$。
    1. 用一维数值积分计算 :eqref:`eq_gan_cond_value` 的理论值。
    1. 在 $(x, \text{one\_hot}(c))$ 上训练一个小的 MLP 评论者以最大化 :eqref:`eq_gan_cond_V`，验证其收敛后的目标值与 (a) 吻合，并对两个切片分别绘制 $D(x, c)$ 与精确对数密度比 :eqref:`eq_gan_cond_dstar` 的对比。
    1. 现在假设生成器把两个类别调换了：$q(\cdot \mid 1) = \mathcal{N}(2, 1)$，$q(\cdot \mid 2) = \mathcal{N}(-2, 1)$。同时计算条件化的值 :eqref:`eq_gan_cond_value` 与边际无条件值（忽略 $c$），并通过训练加以验证。
   :exlabel:`ex_conditional-verify-decomposition-eqref-eq`

1. **投影判别器头部的表达能力。** :eqref:`eq_gan_cond_projection` 的推导假设了 $p(c \mid x)$ 与 $q(c \mid x)$ 共享同一个特征映射 $\phi(x)$。
    1. 若 $p(c \mid x) \propto \exp(u_c^\top \phi_p(x))$ 与 $q(c \mid x) \propto \exp(w_c^\top \phi_q(x))$ 使用不同的特征映射，证明所得的最优评论者在拼接特征向量 $(\phi_p(x), \phi_q(x))$ 上仍具有 :eqref:`eq_gan_cond_projection` 的投影形式。
    1. 对 $K$ 个离散类别，证明只要 $\dim(\phi(x)) \geq K$，*任意*函数 $D(x, c)$ 都可以写成 $e_c^\top \phi(x) + \psi_0(x)$ 的形式。
   :exlabel:`ex_conditional-projection-derivation-modeled-both`

1. [short-code] **把投影评论者当作分类器使用。** 训练好的投影评论者 `net_D` 为每张图像 $x_i$ 给出十个分数 $S_{ic} = D(x_i, c)$。
    1. 利用 :eqref:`eq_gan_cond_bayes` 把 $D^\star(x, c) - D^\star(x, c')$ 用 $p(c \mid x)$ 和 $q(c \mid x)$ 表示。为什么 $\arg\max_c D^\star(x, c)$ 不同于贝叶斯分类器 $\arg\max_c p(c \mid x)$？
    1. 由于同类配对会在 $D(x, c)$ 中留下任意逐类别平移 $\zeta_c$，将 $\hat\zeta_c$ 估计为类别 $c$ 的生成图像上的平均评论者分数，并比较原始 $\arg\max_c S_{ic}$ 与平移校正后的 $\arg\max_c (S_{ic} - \hat\zeta_c)$ 在 `test_X` 上的分类准确率。
    1. 为什么随着 $q(\cdot \mid c) \to p(\cdot \mid c)$，平移校正后的评论者准确率必须趋近随机猜测水平（$1/10$）？
   :exlabel:`ex_conditional-critic-classifier`

1. [code] **调制生成器与输入拼接的比较。** ● 构建一个条件生成器，让类别信息通过每个卷积块之后的 `Modulate` 层进入，而不是通过输入拼接。
    1. 在初始化时（$a(c) = 1, b(c) = 0$），调制生成器的输出与 $c$ 无关。追踪第一次生成器更新中，来自投影评论者的关于 $a(c)$ 和 $b(c)$ 的非零梯度是如何产生的。
    1. 将调制生成器与 `CondGenerator` 各在两个随机种子下训练 4,000 步，并比较它们的平均类别对齐度和逐类别召回率。
   :exlabel:`ex_conditional-modulated-generator`

1. [code] **截断技巧与精确率–召回率权衡。** 截断技巧 :cite:`Brock.Donahue.Simonyan.2019` 让每个隐坐标从截断到 $[-\tau, \tau]$ 的标准正态分布中采样。
    1. 对 100 维隐向量和 $\tau \in \{0.5, 1, 2\}$，计算截断采样下的期望平方范数 $\mathbb{E}[\|z\|^2]$，并与训练时的 $\mathbb{E}[\|z\|^2] = 100$ 比较。
    1. 在截断采样 $\tau \in \{0.5, 1, 2, \infty\}$ 下评估 `ema_G`，报告类别对齐度、逐类别精确率和召回率，以及相对 `f_real` 的 FD。验证减小 $\tau$ 会以召回率换取更高的对齐度和精确率，使生成器移向质心–原型状态。

   *改编自 Simon Prince, [Understanding Deep Learning](https://udlbook.github.io/udlbook/), Problem 15.6。*
   :exlabel:`ex_conditional-biggan-s-truncation-trick`

1. **辅助分类器 GAN（AC-GAN）的偏差。** ● AC-GAN :cite:`Odena.Olah.Shlens.2017` 训练一个辅助分类器 $C(c \mid x)$，并把交叉熵 $-\mathbb{E}_{c \sim p(c), x \sim q(\cdot \mid c)}[\log C(c \mid x)]$ 加入生成器损失。
    1. 证明这个辅助生成器损失等于

       $$\mathbb{E}_{x \sim q}\Big[H\big(q(\cdot \mid x)\big) + D_{\textrm{KL}}\big(q(\cdot \mid x) \,\|\, C(\cdot \mid x)\big)\Big].$$

    1. 当 $C(c \mid x) = p(c \mid x)$ 且类别相互重叠（$H(p(\cdot \mid x)) > 0$）时，解释为什么最小化这一项会促使生成器避开数据分布中类别重叠的区域，从而相对投影判别器（:eqref:`eq_gan_cond_bayes`）降低类内多样性。
   :exlabel:`ex_conditional-auxiliary-classifier-bias`

[Discussions](https://d2l.discourse.group/t/36813)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §16.6]{.kicker}

条件生成与投影判别器<br>**条件极小极大博弈 · 逐切片 JS 散度 · 特征调制 · Miyato–Koyama 投影头部 · 对齐 vs 多样性评估**
:::
:::

::: {.slide title="为什么无条件 GAN 无法服从类别请求"}
[动机]{.kicker}

无条件生成器从边际图像分布 $p(x)$ 中抽取随机样本，没有任何机制来请求特定类别 $c$（例如*“鸟”*或*“轮船”*）、文本说明或源图像：

::: {.cols .vc}
::: {.col}
- **边际匹配 $\neq$ 条件对齐：** 假设一个 10 类 CIFAR-10 生成器能产生逼真图像，却把每个标签循环移位：$q(x \mid c) = p(x \mid c + 1 \bmod 10)$。
- 由于所有 $10$ 个类别的先验相等，均为 $p(c) = \frac{1}{10}$，其边际分布 $q(x) = \sum_c p(c)q(x \mid c) = p(x)$ **完美**匹配数据（$\mathrm{JS}(p(x), q(x)) = 0$），尽管每次类别请求返回的都是错误的对象。
- **解决方案（Mirza & Osindero，2014）：** 把条件 $c$ 同时输入生成器 $G(z, c)$ **和**判别器 $D(x, c)$。
:::

::: {.col .fig}
@!conditional-class-conditional-cifar-10
:::
:::
:::

::: {.slide title="(x, c) 对上的条件极小极大博弈"}
[形式化与最优评论者]{.kicker}

::: {.cols .vc}
::: {.col}
$$D^\star(x, c) = \log \frac{p(x, c)}{q(x, c)} = \log \frac{p(c)\,p(x \mid c)}{p(c)\,q(x \mid c)} = \log \frac{p(x \mid c)}{q(x \mid c)}$$

- **真实的联合对 vs 生成的对：** 把真实对 $(x, c) \sim p(x, c)$ 与生成对进行比较，后者中 $c \sim p(c)$ 取自真实边际分布，$x' = G(z, c) \sim q(\cdot \mid c)$。
- **共享先验 $p(c)$ 的抵消：** 在 $\mathcal{X} \times \mathcal{C}$ 上逐点优化会在分子和分母中同时消去 $p(c)$，从而恢复出精确的逐切片对数密度比。
:::

::: {.col .fig}
@fig:ch16-gan-cond-game
:::
:::
:::

::: {.slide title="期望条件 JS 散度与稀有类别"}
[总体值与类别不平衡]{.kicker}

::: {.cols .vc}
::: {.col}
$$\max_D V(D) = \mathbb{E}_{c \sim p(c)}\Big[2\,\mathrm{JS}\big(p(\cdot \mid c),\; q(\cdot \mid c)\big)\Big] - 2\log 2$$

- **每个条件切片 $c$ 上的独立博弈：** 当且仅当对每个 $p(c) > 0$ 的 $c$ 都有 $q(\cdot \mid c) = p(\cdot \mid c)$ 时取得全局最小值 $-2\log 2$（会立即检测出循环标签移位）。
- **稀有类别的陷阱：** 由于切片 $c$ 按 $p(c)$ 加权，$p(c) = 10^{-3}$ 的稀有类别贡献至多 $0.0014$ nats——这促使我们使用类别均衡的小批量采样。
:::

::: {.col .fig}
@fig:ch16-gan-slice-js
:::
:::
:::

::: {.slide title="三种条件化的架构机制"}
[生成器与评论者的条件化]{.kicker}

![](../img/mdl-gan-conditioning.svg){.nostretch width=88%}

1. **拼接（Mirza & Osindero，2014）：** 将 $c \mapsto e_c$ 嵌入，并与隐向量 $z$ 拼接，或在空间特征图上广播（例如 $4 \times 4 \times d_e$）。
2. **特征调制（Conditional BatchNorm / AdaIN / FiLM）：** 在生成器各处的卷积之后施加依赖于条件的逐通道缩放和平移 $a(c) \odot h + b(c)$。
3. **投影判别器头部（Miyato & Koyama，2018）：** 计算类别嵌入 $e_c$ 与评论者池化特征向量 $\phi(x)$ 的内积 $e_c^\top \phi(x) + \psi_0(x)$。
:::

::: {.slide title="逐通道特征调制层"}
[恒等初始化与稀疏梯度]{.kicker}

`Modulate` 保存逐类别的缩放 $a(c)$ 和平移 $b(c)$ 嵌入表，并初始化为恒等变换 $a(c) = \mathbf{1}, b(c) = \mathbf{0}$。由于嵌入查找只把梯度反向传播到小批量中读取过的行，对类别 $3$ 的一次更新只会修改第 $3$ 行：

::: {.cols}
::: {.col}
@conditional-three-ways-in-1
:::

::: {.col}
@!conditional-three-ways-in-2
:::
:::
:::

::: {.slide title="用贝叶斯法则推导投影头部"}
[Miyato & Koyama 分解]{.kicker}

::: {.cols .vc}
::: {.col}
$$\log \frac{p(x \mid c)}{q(x \mid c)} = \log \frac{p(c \mid x)}{q(c \mid x)} + \log \frac{p(x)}{q(x)} \implies D(x, c) = e_c^\top \phi(x) + \psi_0(x)$$

- **加性分解：** 贝叶斯法则把条件对数比拆分为**类别对齐** $\log(p(c \mid x)/q(c \mid x))$ 加上**无条件真实性** $\log(p(x)/q(x))$。
- **内积头部（Miyato & Koyama，2018）：** 把 $p(c \mid x)$ 和 $q(c \mid x)$ 建模为评论者特征 $\phi(x)$ 上的 softmax 分类器，使它们的对数比对 $\phi(x)$ 呈线性，类别嵌入为 $e_c = u_c - w_c$。
:::

::: {.col .fig}
@fig:ch16-gan-projection-head
:::
:::
:::

::: {.slide title="投影判别器 vs 辅助分类器"}
[为什么要强压类别熵？]{.kicker}

::: {.cols .vc}
::: {.col}
$$-\mathbb{E}_{c, x'}\big[\log C(c \mid x')\big] = \mathbb{E}_{x' \sim q}\Big[H\big(q(\cdot \mid x')\big) + D_{\textrm{KL}}\big(q(\cdot \mid x') \,\|\, C(\cdot \mid x')\big)\Big]$$

- **AC-GAN 的熵压缩偏差（Odena et al.，2017）：** 最小化 $H(q(\cdot \mid x'))$ 会惩罚把样本放在真实类别重叠处的生成器（$H(p(\cdot \mid x)) > 0$），使类内多样性坍缩为夸张的经典原型。
- **无偏的投影评论者：** 估计 $\log(p(c \mid x)/q(c \mid x))$，它在 $q(\cdot \mid c) = p(\cdot \mid c)$ 处为零，而不强迫条件熵归零。
:::

::: {.col .fig}
@fig:ch16-gan-acgan-bias
:::
:::
:::

::: {.slide title="实现 CondGenerator 与 ProjectionCritic"}
[32×32 CIFAR-10 骨干]{.kicker}

::: {.cols}
::: {.col}
@conditional-a-conditional-backbone-at-32-by-32-1
:::

::: {.col}
@-conditional-a-conditional-backbone-at-32-by-32-2[1-13]
:::
:::
:::

::: {.slide title="实现 CondGenerator 与 ProjectionCritic（续）"}
[32×32 CIFAR-10 骨干]{.kicker}

一次形状检查：生成器把 100 维隐变量和标签映射为 $32 \times 32$ 的 RGB 图像，评论者对每张图像返回一个分数：

@conditional-a-conditional-backbone-at-32-by-32-2[15-]
:::

::: {.slide title="CIFAR-10 上的同类相对论配对"}
[训练协议与平移不变性]{.kicker}

我们在 $50{,}000$ 张 CIFAR-10 图像（$32 \times 32$）上通过 `train_r3gan`（批大小 $128$，$\gamma = 0.5$）训练 `CondGenerator` 和 `ProjectionCritic` $15{,}000$ 步，把每张真实图像与**同一类别 $c$** 的生成图像配对：

::: {.cols .vc}
::: {.col}
@!conditional-training-with-the-chapter-s-loss-3

- **同类配对损失：** $-\mathbb{E}_{c}[\log \sigma(D(x, c) - D(x', c))]$ 稳定在 $0.52$ 附近（低于 $\log 2 \approx 0.69$），留出同类排序准确率稳定在 $0.80$ 左右。
- **逐类别平移不变性：** 由于比较只发生在每个类别 $c$ 内部，把 $D(x, c) \mapsto D(x, c) + \zeta_c$ 平移任意依赖类别的常数 $\zeta_c$ 不会改变配对损失。
:::

::: {.col .fig}
@!conditional-training-with-the-chapter-s-loss-4
:::
:::
:::

::: {.slide title="类条件的 CIFAR-10 样本"}
[可视化 10 个请求类别]{.kicker}

从 EMA 生成器 `ema_G` 为 $10$ 个请求的 CIFAR-10 类别各生成 $9$ 个随机隐变量采样：

@!conditional-training-with-the-chapter-s-loss-5
:::

::: {.slide title="评估中的三个正交失败维度"}
[评估分类体系]{.kicker}

::: {.cols .vc}
::: {.col}
- **维度 1：类别错误（$q(\cdot \mid c) = p(\cdot \mid c')$）：** 会被独立的**裁判分类器**立即检测出来，而只要边际混合分布吻合，边际 FD 和 $\mathrm{MMD}^2$ 就会完全失明。
- **维度 2：样本保真度差（模糊/伪影）：** 由**边际 FD** 和**逐类别 $K$-NN 精确率**检测。
- **维度 3：类内多样性低（原型坍缩）：** 裁判准确率和精确率反而会*奖励*经典原型；必须依靠**逐类别 $K$-NN 召回率**来捕捉类别 $c$ 内部的模式丢失。
:::

::: {.col .fig .big}
@fig:ch16-gan-three-eval-axes
:::
:::
:::

::: {.slide title="用裁判 CNN 度量类别对齐" layout="tall-output"}
[维度 1：条件对齐]{.kicker}

我们训练 3 块结构的 CIFAR-10 分类器 `FeatureCNN`（带水平翻转和 4 像素平移）$15$ 轮作为独立裁判（测试准确率 $78\%$），并评估它在每类 $500$ 张生成图像上的准确率：

::: {.cols .vc}
::: {.col}
@!conditional-measuring-condition-alignment-1

- **与真实照片非常接近：** $10$ 个类别上的平均类别对齐度为 **$0.72\text{--}0.74$**，只比裁判在真实 CIFAR-10 测试图像上的准确率（$0.78$）低 $4\text{--}6$ 个百分点。
- 真实图像和生成图像都认为 *cat*（$0.51\text{--}0.58$）最难，*automobile/ship/truck*（$\ge 0.79$）最容易。
:::

::: {.col}
@!conditional-measuring-condition-alignment-2
:::
:::
:::

::: {.slide title="边际特征距离 vs 真实测试底线"}
[维度 2：边际分布匹配]{.kicker}

把 $10{,}000$ 张 CIFAR-10 测试图像划分为 $5{,}000$ 张图像的参考集（`f_real`，每类 $500$ 张）和 $5{,}000$ 张图像的真实底线（`f_real2`，每类 $500$ 张），在裁判的 128 维特征空间中对我们的 $5{,}000$ 张生成图像进行基准测试：

@!conditional-measuring-condition-alignment-4

- 生成集的 $\mathrm{FD} \approx 1.6\text{--}2.0$（是有限样本真实底线 $\approx 0.15$ 的 $10\text{--}12\times$），$\mathrm{MMD}^2 \approx 0.11$，而第二次隐变量采样对 FD 的改变 $< 0.1$。截断前不足 $1\%$ 的生成器原始输出落在 $[-1, 1]$ 之外。
:::

::: {.slide title="CIFAR-10 上的逐类别精确率与召回率"}
[维度 3：类内覆盖]{.kicker}

针对类别 $c$ 的 $500$ 张参考测试图像，**在每个类别 $c$ 内部分别**计算 3-NN 精确率和召回率，从而把样本真实性与类内多样性区分开来：

@!conditional-fidelity-and-within-class-diversity-2

- **精确率高于真实底线（$0.90$ vs. $0.85$）：** 生成特征很好地落在每个真实类别簇的高密度核心内部。
- **召回率更低（$0.58$ vs. $0.83$）且类内方差低 $20\%$：** 约有 $42\%$ 的真实测试图像在其 3-NN 球内没有任何生成近邻——表明生成器集中在经典类别众数附近，而没有覆盖每个类别的全部多样性。
:::

::: {.slide title="原型陷阱：对齐会奖励坍缩"}
[质心–原型基线]{.kicker}

为了证明高分类器对齐度和高精确率能够掩盖多样性的坍缩，我们构造一个**原型基线**：选取每个类别中特征最接近其类别特征质心的 $100$ 张真实底线图像：

@!conditional-a-prototype-baseline

::: {.d2l-note .warn}
**原型悖论：** 只选取每类 $100$ 张最经典的真实图像，会把**类别对齐度**推高到 $\approx 0.9$（超过随机真实图像的 $\approx 0.8$），**精确率**推高到 $\approx 0.97$，却让**召回率**从 $\approx 0.85 \to \approx 0.37$ 坍缩，并使 **FD** 恶化七倍（$0.43 \to \approx 3$）。BigGAN 的*截断技巧*正是通过截断 $z \in [-\tau, \tau]$ 蓄意利用这种权衡。
:::
:::

::: {.slide title="概念自测：条件评论者与指标"}
[检验你的理解]{.kicker}

测试你对条件 GAN 架构与评估的理解：

1. **跨类别比较评论者分数：** 在 CIFAR-10 上完成同类 RpGAN 训练后，你的投影评论者对真实 cat 的平均分数为 $+4.2$，对真实 truck 为 $-1.5$。这是否意味着评论者认为 cat 比 truck 更真实？
2. **隐变量截断的影响（$\tau \downarrow$）：** BigGAN 的截断技巧让每个隐坐标从截断到 $[-\tau, \tau]$ 的标准正态分布中采样。当 $\tau$ 从 $\infty$ 降到 $0.5$ 时，类别对齐度、逐类别精确率、逐类别召回率和 FD 会分别朝哪个方向移动？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **不是。** 由于同类配对只在同一类别 $c$ 内部求差 $D(x, c) - D(x', c)$，加上任意逐类别偏移 $\zeta_c$ 不会改变目标。不同类别的分数不在同一把标尺上。
2. 截断 $z$ 会把生成样本拉向每个类别的高密度质心，模仿**最近质心原型基线**：**类别对齐度和精确率上升**，而**逐类别召回率下降**、**FD 恶化（增大）**。
:::
:::

::: {.slide title="概念自测：条件评论者与指标（续）"}
[检验你的理解]{.kicker}

3. **把评论者用作事后分类器：** 为什么随着生成器收敛（$q(\cdot \mid c) \to p(\cdot \mid c)$），平移校正后的最优条件评论者 $D^\star(x, c) = \log(p(x \mid c)/q(x \mid c))$ 的分类准确率必须降到随机猜测水平（$1/10$）？

::: {.d2l-note .fragment .fade-up}
**答案：**

3. 由贝叶斯法则，$D^\star(x, c) - D^\star(x, c')$ $= \log \frac{p(c \mid x)}{p(c' \mid x)} - \log \frac{q(c \mid x)}{q(c' \mid x)}$。当 $q(\cdot \mid c) \to p(\cdot \mid c)$ 时，生成的后验与真实后验一致，$D^\star(x, c) \to 0$ 对每个类别 $c$ 成立。
:::
:::

::: {.slide title="总结：条件 GAN 与评估"}
[要点回顾]{.kicker}

| 组件 / 指标 | 数学形式 | 关键不变量或盲区 | 在条件 GAN 中的作用 |
| :--- | :--- | :--- | :--- |
| **条件对数损失博弈** | $\max_D V = \mathbb{E}_c[2\,\mathrm{JS}(p(\cdot \mid c), q(\cdot \mid c))] - 2\log 2$ | 最优评论者 $D^\star(x, c) = \log \frac{p(x \mid c)}{q(x \mid c)}$ | 匹配每个条件切片 $q(\cdot \mid c) = p(\cdot \mid c)$ |
| **特征调制层** | $\mathrm{Modulate}(h, c) = a(c) \odot h + b(c)$ | 初始化 $a = \mathbf{1}, b = \mathbf{0}$（恒等）；行梯度稀疏 | 在生成器的每个块中注入类别/说明/时间步 |
| **投影评论者头部** | $D(x, c) = e_c^\top \phi(x) + \psi_0(x)$，$\;e_c = u_c - w_c$ | 由 $\log\frac{p(c \mid x)}{q(c \mid x)} + \log\frac{p(x)}{q(x)}$ 推出 | 无偏的条件评论者（避免 AC-GAN 熵偏差） |
| **同类 RpGAN 配对** | $-\mathbb{E}_c[\log\sigma(D(x, c) - D(x', c))]$ | 对逐类别平移 $D(x, c) + \zeta_c$ 不变 | 监控留出的类内配对准确率 $\hat{P}(D(x,c) > D(x',c))$ |
| **裁判对齐与精确率** | $\hat{P}(\text{referee}(G(z, c)) = c)$ 与 3-NN 真实球覆盖率 | 对类内坍缩失明（会奖励原型） | 度量类别服从度与逐样本真实性 |
| **逐类别 3-NN 召回率与 FD** | 真实类别-$c$ 测试集落入生成球的比例 | 对样本集大小 $n$ 敏感 | 检测类内模式丢失与原型坍缩 |
:::
