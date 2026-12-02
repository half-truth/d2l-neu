# 图像扩散
:label:`sec_diffusion-images`

:numref:`sec_diffusion-gaussian-paths` 与 :numref:`sec_diffusion-integration` 中的速度回归、概率流 ODE 和祖先链适用于任意维度 $d$。从平面（$d = 2$）扩展到 $28 \times 28$ 的 Fashion-MNIST 图像（$d = 784$）会引入四个实际组件：

1. **架构：** 一个多分辨率 U-Net :cite:`Ronneberger.Fischer.Brox.2015,ho2020denoising`，它将用于全局图像结构的粗糙 $7 \times 7$ 瓶颈与用于精细空间细节的全分辨率跳跃连接结合起来，并在每个残差块中以时间和类别嵌入为条件。
2. **训练配方：** 对模型参数做指数移动平均（EMA），并在训练时进行随机*标签丢弃*（label dropout），从而让单个网络同时学习条件速度场和无条件速度场。
3. **评估：** 由领域分类器提取的真实与生成特征分布之间的 Fréchet 距离（FD）:cite:`Heusel.Ramsauer.Unterthiner.ea.2017`，并以其有限样本参考下限进行校准。
4. **引导：** *无分类器引导*（classifier-free guidance，CFG）:cite:`Dhariwal.Nichol.2021,Ho.Salimans.2022`，它沿着条件预测与无条件预测之差进行外推，从而在样本多样性与类别典型性之间做权衡。

我们在 Fashion-MNIST 上实现并度量所有这四个组件，使用的是一个可在单块 GPU 上训练的 120 万参数 U-Net。

```{.python .input #image-diffusion-diffusion-models-for-images}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #image-diffusion-diffusion-models-for-images}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #image-diffusion-diffusion-for-images-1}
%%tab pytorch
torch.set_float32_matmul_precision('high')  # tf32 matmuls on tensor cores
```

## 去噪 U-Net

### 跳跃连接、分辨率与时间嵌入

:numref:`sec_diffusion-gaussian-paths` 中的网络 `TimeMLP` 接收一个
点和一个时间，并返回同样大小的一个点。图像网络保持这一契约：输入
带噪图像 $\mathbf{x}_t$ 和时间 $t$，输出同样形状的预测，在这里是速度。卷积适合
图像，但在全分辨率下一叠 $3 \times 3$ 卷积会使
每个输出像素只依赖于输入的一个小窗口，而在高噪声下
网络必须根据整张图像来判断一个模糊的斑块是一只
鞋还是一个包。

U-Net 在多个分辨率上工作。编码器将分辨率
减半两次，从 $28 \times 28$ 到 $14 \times 14$ 再到 $7 \times 7$，并将
通道数翻倍一次，从 64 到 128，从而使底部的一个 $3 \times 3$ 卷积
能够看到图像的大部分；解码器再上采样回 $28 \times 28$。
仅有瓶颈会丢失精细细节，例如袖子的边缘或运动鞋上的
条纹，因此每个分辨率上的解码器还会接收
编码器在该分辨率上的特征，并与自己的特征拼接。这些*跳跃
连接*（skip connections）赋予了网络 U 形结构（:numref:`fig_diffusion-unet`）。
Ronneberger 等人设计它是为了分割显微镜图像中的结构，
这项任务要求为每个像素给出一个标签：输出与输入大小相同，
并且既依赖于整张图像，也依赖于每个像素处的细节。去噪器
所要求的正是同一件事。

![本节的 U-Net。两个下采样阶段、一个 $7 \times 7$ 的瓶颈，以及两个上采样阶段，其中跳跃连接将编码器特征与相同分辨率的解码器特征拼接。时间和类别标签被嵌入，通过一个小型 MLP，再加到每个块中。](../img/mdl-diffusion-unet.svg)
:label:`fig_diffusion-unet`

同一个网络要在每个噪声水平上去噪，而最优预测会随
水平变化：在 $t = 0$ 附近，干净图像几乎就是输入；在 $t = 1$
时，它只能被猜测为许多图像的平均。因此时间
进入每个块。:numref:`sec_diffusion-denoising` 中的 `d2l.time_embedding`
将 $t$ 映射为 64 个频率的正弦和余弦，这些频率从 1
到每单位时间 64 弧度按几何级数分布。这与 :numref:`sec_positional-information` 中位置
编码的构造相同，只是频率是为 0 到 1 之间的时间选择的，
而不是为上千个位置选择的，从而使
相近的噪声水平获得明显不同的特征。一个两层 MLP 将
它们变成一个向量，每个块再把该
向量的一个可学习投影加到它的特征图上，即每个通道一个偏置。

每个块应用两次带组归一化的 $3 \times 3$ 卷积，
在它们之间加入条件嵌入的一个投影，并在两者周围保留一个
残差连接。组归一化在单张图像内按通道组计算统计量，
因此与批量归一化不同，它不会混合不同噪声水平图像的统计量。

:begin_tab:`jax`
`d2l.Conv` 是 `nnx.Conv`，其权重和偏置取自 $U(-a, a)$，$a = 1/\sqrt{\textrm{fan-in}}$，与 `d2l.Linear` 对稠密层所做的相同，取代了 Flax 默认的 LeCun 正态权重和零偏置。
:end_tab:

```{.python .input #image-diffusion-skips-resolutions-and-the-time-embedding-1}
%%tab pytorch
class UNetBlock(nn.Module):  #@save
    """Two 3x3 convolutions with group norm, a residual, and an embedding."""
    def __init__(self, c_in, c_out, emb_dim=None):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, c_in)
        self.conv1 = nn.Conv2d(c_in, c_out, 3, padding=1)
        self.emb = nn.Linear(emb_dim, c_out) if emb_dim else None
        self.norm2 = nn.GroupNorm(8, c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1)
        self.skip = (nn.Conv2d(c_in, c_out, 1) if c_in != c_out
                     else nn.Identity())

    def forward(self, x, emb=None):
        h = self.conv1(F.silu(self.norm1(x)))
        if self.emb is not None:
            h = h + self.emb(emb)[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)
```

```{.python .input #image-diffusion-skips-resolutions-and-the-time-embedding-1}
%%tab jax
class Conv(nnx.Conv):  #@save
    """nnx.Conv (kernel_size a tuple), all weights from U(+-1/sqrt(fan_in))."""
    def __init__(self, in_features, out_features, kernel_size, *, rngs,
                 **kwargs):
        a = (in_features * math.prod(kernel_size)) ** -0.5
        init = lambda key, shape, dtype=jnp.float32: jax.random.uniform(
            key, shape, dtype, -a, a)
        super().__init__(in_features, out_features, kernel_size,
                         kernel_init=init, bias_init=init, rngs=rngs,
                         **kwargs)

class UNetBlock(nnx.Module):  #@save
    """Two 3x3 convolutions with group norm, a residual, and an embedding."""
    def __init__(self, c_in, c_out, emb_dim=None, *, rngs):
        norm = lambda c: nnx.GroupNorm(c, num_groups=8, epsilon=1e-5,
                                       use_fast_variance=False, rngs=rngs)
        self.norm1, self.norm2 = norm(c_in), norm(c_out)
        self.conv1 = d2l.Conv(c_in, c_out, (3, 3), rngs=rngs)
        self.emb = d2l.Linear(emb_dim, c_out, rngs=rngs) if emb_dim else None
        self.conv2 = d2l.Conv(c_out, c_out, (3, 3), rngs=rngs)
        self.skip = (d2l.Conv(c_in, c_out, (1, 1), rngs=rngs)
                     if c_in != c_out else None)

    def __call__(self, x, emb=None):
        h = self.conv1(nnx.silu(self.norm1(x)))
        if self.emb is not None:
            h = h + self.emb(emb)[:, None, None, :]
        h = self.conv2(nnx.silu(self.norm2(h)))
        return h + (x if self.skip is None else self.skip(x))
```

U-Net 通过两次步幅为 2 的卷积下采样到 $7 \times 7$，再通过
最近邻上采样回到每个跳跃连接的大小。

```{.python .input #image-diffusion-skips-resolutions-and-the-time-embedding-2}
%%tab pytorch
class UNet(nn.Module):  #@save
    """A small U-Net on an image x (n, c, h, w), times t (n,) and labels y.

    y = num_classes is the null label. cond (n, emb_dim), if given, is added
    to the time features; the flow map of the few-step section passes the
    embedding of its step size there. time_freqs: see time_embedding."""
    def __init__(self, ch=64, num_classes=None, in_channels=1,
                 out_channels=1, emb_dim=128, time_freqs=(1.0, 64.0)):
        super().__init__()
        self.emb_dim, self.num_classes = emb_dim, num_classes
        self.time_freqs = time_freqs
        self.label_emb = (nn.Embedding(num_classes + 1, emb_dim)
                          if num_classes else None)
        self.emb_mlp = d2l.make_mlp([emb_dim] * 3, nn.SiLU())
        self.inc = nn.Conv2d(in_channels, ch, 3, padding=1)
        self.down1 = UNetBlock(ch, ch, emb_dim)                   # 28 x 28
        self.pool1 = nn.Conv2d(ch, ch, 3, stride=2, padding=1)    # 14 x 14
        self.down2 = UNetBlock(ch, 2 * ch, emb_dim)
        self.pool2 = nn.Conv2d(2 * ch, 2 * ch, 3, stride=2, padding=1)  # 7 x 7
        self.mid = UNetBlock(2 * ch, 2 * ch, emb_dim)
        self.up1 = UNetBlock(4 * ch, ch, emb_dim)                 # 14 x 14
        self.up0 = UNetBlock(2 * ch, ch, emb_dim)                 # 28 x 28
        self.outc = nn.Sequential(nn.GroupNorm(8, ch), nn.SiLU(),
                                  nn.Conv2d(ch, out_channels, 3, padding=1))

    def forward(self, x, t, y=None, cond=None):
        emb = d2l.time_embedding(t, self.emb_dim, self.time_freqs)
        if y is not None:
            emb = emb + self.label_emb(y)
        if cond is not None:
            emb = emb + cond
        emb = self.emb_mlp(emb)
        up = lambda h, skip: torch.cat([F.interpolate(
            h, size=skip.shape[-2:], mode='nearest-exact'), skip], 1)
        h1 = self.down1(self.inc(x), emb)
        h2 = self.down2(self.pool1(h1), emb)
        h = self.mid(self.pool2(h2), emb)
        h = self.up1(up(h, h2), emb)  # skip connection
        h = self.up0(up(h, h1), emb)  # skip connection
        return self.outc(h)
```

```{.python .input #image-diffusion-skips-resolutions-and-the-time-embedding-2}
%%tab jax
class UNet(nnx.Module):  #@save
    """A small U-Net on an image x (n, h, w, c), times t (n,) and labels y.

    y = num_classes is the null label. cond (n, emb_dim), if given, is added
    to the time features; the flow map of the few-step section passes the
    embedding of its step size there. time_freqs: see time_embedding."""
    def __init__(self, ch=64, num_classes=None, in_channels=1,
                 out_channels=1, emb_dim=128, time_freqs=(1.0, 64.0), *,
                 rngs):
        self.emb_dim, self.num_classes = emb_dim, num_classes
        self.time_freqs = time_freqs
        init = nnx.initializers.normal(1.0)  # N(0, 1), as in PyTorch
        self.label_emb = (nnx.Embed(num_classes + 1, emb_dim, rngs=rngs,
                                    embedding_init=init)
                          if num_classes else None)
        self.emb_mlp = d2l.make_mlp([emb_dim] * 3, nnx.silu, rngs=rngs)
        conv = lambda a, b, **kw: d2l.Conv(a, b, (3, 3), rngs=rngs, **kw)
        self.inc = conv(in_channels, ch)
        self.down1 = UNetBlock(ch, ch, emb_dim, rngs=rngs)        # 28 x 28
        self.pool1 = conv(ch, ch, strides=2, padding=1)           # 14 x 14
        self.down2 = UNetBlock(ch, 2 * ch, emb_dim, rngs=rngs)
        self.pool2 = conv(2 * ch, 2 * ch, strides=2, padding=1)   # 7 x 7
        self.mid = UNetBlock(2 * ch, 2 * ch, emb_dim, rngs=rngs)
        self.up1 = UNetBlock(4 * ch, ch, emb_dim, rngs=rngs)      # 14 x 14
        self.up0 = UNetBlock(2 * ch, ch, emb_dim, rngs=rngs)      # 28 x 28
        self.norm = nnx.GroupNorm(ch, num_groups=8, epsilon=1e-5,
                                  use_fast_variance=False, rngs=rngs)
        self.outc = conv(ch, out_channels)

    def __call__(self, x, t, y=None, cond=None):
        emb = d2l.time_embedding(t, self.emb_dim, self.time_freqs)
        if y is not None:
            emb = emb + self.label_emb(y)
        if cond is not None:
            emb = emb + cond
        emb = self.emb_mlp(emb)
        up = lambda h, skip: jnp.concatenate([jax.image.resize(
            h, h.shape[:1] + skip.shape[1:3] + h.shape[3:], 'nearest'),
            skip], -1)
        h1 = self.down1(self.inc(x), emb)
        h2 = self.down2(self.pool1(h1), emb)
        h = self.mid(self.pool2(h2), emb)
        h = self.up1(up(h, h2), emb)  # skip connection
        h = self.up0(up(h, h1), emb)  # skip connection
        return self.outc(nnx.silu(self.norm(h)))
```

这样一个网络把参数存在哪里，又把计算花在哪里？
$3 \times 3$ 卷积在任何分辨率下都有相同的权重，但会
在每个像素上运行一次，因此同一层在
$28 \times 28$ 上的代价是在 $7 \times 7$ 上的十六倍。我们构建一个在全分辨率下有 64 个通道、
十个类别的网络，并在每个分辨率上统计参数量和计算量。

```{.python .input #image-diffusion-skips-resolutions-and-the-time-embedding-3}
%%tab pytorch
torch.manual_seed(0)
dev = d2l.try_gpu()
net = UNet(ch=64, num_classes=10).to(dev)
levels = {28: ['inc', 'down1', 'up0', 'outc'], 14: ['pool1', 'down2', 'up1'],
          7: ['pool2', 'mid']}  # the blocks whose output has each size
for side, names in levels.items():
    params = [p for n in names for p in getattr(net, n).parameters()]
    kernels = sum(p.numel() for p in params if p.dim() == 4)  # convolutions
    print(f'{side} x {side}: {sum(p.numel() for p in params):,} parameters, '
          f'{kernels * side ** 2 / 1e6:.0f}M multiply-adds per image')
print(f'total: {d2l.num_params(net):,} parameters')
```

```{.python .input #image-diffusion-skips-resolutions-and-the-time-embedding-3}
%%tab jax
net = UNet(ch=64, num_classes=10, rngs=nnx.Rngs(0))
levels = {28: ['inc', 'down1', 'up0', 'norm', 'outc'],
          14: ['pool1', 'down2', 'up1'], 7: ['pool2', 'mid']}
for side, names in levels.items():  # the blocks whose output has each size
    params = [p for n in names
              for p in jax.tree.leaves(nnx.state(getattr(net, n), nnx.Param))]
    kernels = sum(p.size for p in params if p.ndim == 4)  # convolutions
    print(f'{side} x {side}: {sum(p.size for p in params):,} parameters, '
          f'{kernels * side ** 2 / 1e6:.0f}M multiply-adds per image')
print(f'total: {d2l.num_params(net):,} parameters')
```

较低的两个层级拥有五分之四的参数，却只花费五分之二的
算术运算；全分辨率层级拥有六分之一的参数，
却花费了一半以上的算术运算。在 $7 \times 7$ 处，瓶颈以 8% 的
乘加运算占用了 38% 的权重。低分辨率下的深度是廉价的，这
也是 U-Net 把最宽的层放在底部的原因。对网络进行一次求值
大约花费四分之一个十亿次乘加运算，在统计生成一个样本需要多少次求值时，
这个数字值得记住。

这是一个刻意做得很简洁的 U-Net。它的 120 万参数只有
:citet:`ho2020denoising` 的 CIFAR-10 模型 3570 万参数的
三十分之一。那个模型在四个分辨率上工作，每个分辨率有两个
残差块，并在 $16 \times 16$ 处加入自注意力和
dropout；其发布的代码还在初始化时把每个块的最后一个卷积
设为零，使每个块从其跳跃路径开始。我们
这些都没有使用，但下面的样本仍然是可辨认的服装。自
2024 年以来，大多数新的大型图像生成器已将 U-Net 替换为在压缩图像的图块上工作的
Transformer，并以文本提示而不是类别为条件
（:numref:`sec_diffusion-latent`）；本节的其余部分
保持不变。

### 以类别为条件

类别标签是又一个输入，而 U-Net 已经为这类
输入留好了位置：每个块加到其特征上的那个嵌入。一个
每个类别对应一个可学习向量的表提供标签的向量，它在 MLP 之前被加到
时间特征上。这个表多了一行，即*空
标签* $\varnothing$（这里索引为 10），它表示“未给定类别”。

在训练期间，我们以
$0.1$ 的概率将每个标签替换为空标签，这一步称为*标签丢弃*。这样同一个网络就学会了两个
预测：$\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}_t, t, c)$，即
类别 $c$ 图像的速度，以及
$\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}_t, t, \varnothing)$，即
整个 Fashion-MNIST 的速度，它在十分之一的样本上训练。为什么要教
网络忽略给它的标签？本节末尾的引导
（:numref:`subsec_diffusion-images-guided`）需要无标签的预测作为有标签预测的基线，而标签丢弃
几乎不费代价地在同一个网络中提供了它。
:citet:`Ho.Salimans.2022` 发现 $0.1$ 和 $0.2$ 的丢弃率比 $0.5$ 更
有效：基线所需的数据比它所服务的预测
更少。

采样器只对 $(\mathbf{x}, t)$ 的场进行积分。`conditional` 固定
一个批次的标签 $c$，并将网络变成场
$(\mathbf{x}, t) \mapsto \mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t, c)$。

```{.python .input #image-diffusion-conditioning-on-a-class}
%%tab pytorch, jax
def conditional(net, c):  #@save
    """The field (x, t) -> net(x, t, c) with the labels c fixed."""
    return lambda x, t: net(x, t, c)
```

## 训练与采样

### 损失与代价

损失与 :numref:`sec_diffusion-gaussian-paths` 中的相同，只是把点换成了图像。
我们抽取 $[-1, 1]$ 中带有标签的干净图像 $\mathbf{x}_0$、在 $[0, 1]$ 上均匀分布的
时间 $t$ 以及噪声 $\boldsymbol{\epsilon}$，
并在线性路径上构造 $\mathbf{x}_t = (1 - t)\, \mathbf{x}_0 + t\, \boldsymbol{\epsilon}$。
网络的输出被回归到条件
速度 $\boldsymbol{\epsilon} - \mathbf{x}_0$ 上，平方误差
在像素上取平均。唯一新增的是标签丢弃，由
`batch_fn` 对每个 128 张图像的批次施加。

```{.python .input #image-diffusion-one-trainer-1}
%%tab pytorch
X, y, X_test, y_test = d2l.load_fashion_mnist_pm1()
path = d2l.GaussianPath.linear()

def batch_fn():
    i = torch.randint(0, len(X), (128,), device=X.device)
    drop = torch.rand(128, device=X.device) < 0.1   # label dropout
    return X[i], torch.where(drop, 10, y[i])        # 10 is the null label

def loss_fn(net, batch):
    x0, c = batch
    t, eps = torch.rand(len(x0), device=x0.device), torch.randn_like(x0)
    x_t = path.sample(x0, t, eps)
    return ((net(x_t, t, c) - path.target('velocity', x0, eps, t)) ** 2).mean()
```

```{.python .input #image-diffusion-one-trainer-1}
%%tab jax
X, y, X_test, y_test = d2l.load_fashion_mnist_pm1()
path = d2l.GaussianPath.linear()

def batch_fn(key):
    k1, k2 = jax.random.split(key)
    i = jax.random.randint(k1, (128,), 0, len(X))
    drop = jax.random.uniform(k2, (128,)) < 0.1     # label dropout
    return X[i], jnp.where(drop, 10, y[i])          # 10 is the null label

def loss_fn(net, batch, key):
    x0, c = batch
    k1, k2 = jax.random.split(key)
    t, eps = jax.random.uniform(k1, (len(x0),)), jax.random.normal(k2, x0.shape)
    x_t = path.sample(x0, t, eps)
    return ((net(x_t, t, c) - path.target('velocity', x0, eps, t)) ** 2).mean()
```

:numref:`sec_diffusion-denoising` 中的 `d2l.train_regression` 在
这个损失上运行 Adam，并返回训练好的网络、其权重的移动平均
以及损失。我们使用 $10^{-3}$ 的恒定学习率进行 15,000 次
更新；:citet:`ho2020denoising` 使用 $2 \cdot 10^{-4}$ 训练了 800,000 次
更新，是这里的五十多倍。

训练是本节中较便宜的部分。它将 $15{,}000 \times 128
\approx 1.9$ 百万张图像在网络中前向和反向传播。我们
下面抽取的样本，其中一些每个有一千步，大约需要 2000 万次
求值：如果把一次反向传播算作两次前向传播，这相当于训练算术量的三倍半。从扩散模型中抽取样本的代价可能
比教会它生成样本还要高，而本章其余的大部分内容
都在讨论如何降低这一代价。在 RTX 4090 上，本节运行不到一
小时；在 CPU 上则需要很多小时。没有 GPU 的读者可以只评估
1,000 个样本而不是 5,000 个，并将结果与我们下面计算的
1,000 张图像时的参考值进行对照。

```{.python .input #image-diffusion-one-trainer-2}
%%tab pytorch
num_steps = 15_000
net, ema, losses = d2l.train_regression(net, loss_fn, batch_fn, num_steps)
d2l.plot(torch.arange(100, num_steps + 1, 100),
         losses.reshape(-1, 100).mean(1).cpu(), 'update', 'loss', yscale='log')
```

```{.python .input #image-diffusion-one-trainer-2}
%%tab jax
num_steps = 15_000
net, ema, losses = d2l.train_regression(net, loss_fn, batch_fn, num_steps,
                                        jax.random.key(0))
d2l.plot(jnp.arange(100, num_steps + 1, 100),
         losses.reshape(-1, 100).mean(1), 'update', 'loss', yscale='log')
```

每像素损失在 100 次更新的块上取平均后，从大约
0.5 降到大约 0.2，其中大部分下降发生在前一千次更新内。它
稳定在远高于零的位置，因为它的下限是
速度目标的条件方差（:numref:`sec_diffusion-gaussian-paths`）：在较大的 $t$
处，许多干净图像都与同一张带噪图像相容。

### 样本与预测

为了采样，:numref:`sec_diffusion-integration` 中的 `d2l.make_pred` 将一个
场转化为干净图像和噪声的预测器，而
`d2l.ode_sample` 将概率流 ODE 从 $t = 1$ 积分到 $t = 0$，
这里使用 50 个欧拉步。`generate` 将场作为参数，
默认是 `conditional`；引导稍后会传入另一个场。它分块抽取 $n$ 张图像，
第 $i$ 张属于类别 $i \bmod 10$。它的初始噪声来自一个
种子，除非另有说明否则为 0，因此使用相同种子的两次调用只会在
我们在其间改变的部分上有所不同。

```{.python .input #image-diffusion-one-trainer-3}
%%tab pytorch
euler50 = lambda pred, x: d2l.ode_sample(pred, x, path.sigma_bars(50))

def generate(model, field=conditional, sampler=euler50, n=5000, chunk=500,
             seed=0):
    """n samples of field(model, c) from the noise of a seed; the i-th
    requests class i % 10."""
    gen = torch.Generator(dev).manual_seed(seed)
    z = torch.randn(n, 1, 28, 28, device=dev, generator=gen)
    c = torch.arange(n, device=z.device) % 10
    out = [sampler(d2l.make_pred(field(model, c_k), path, 'velocity'), z_k)
           for z_k, c_k in zip(z.split(chunk), c.split(chunk))]
    return torch.cat(out).clamp(-1, 1)

names = d2l.FashionMNIST().text_labels(range(10))
d2l.show_gray(generate(ema, n=40), 4, 10, titles=names + [''] * 30);
```

```{.python .input #image-diffusion-one-trainer-3}
%%tab jax
euler50 = lambda pred, x, key: d2l.ode_sample(pred, x, path.sigma_bars(50))

@nnx.jit(static_argnums=(1, 5))  # Python functions: one trace for each
def sample_chunk(model, field, c, z, key, sampler):
    return sampler(d2l.make_pred(field(model, c), path, 'velocity'), z, key)

def generate(model, field=conditional, sampler=euler50, n=5000, chunk=500,
             seed=0):
    """n samples of field(model, c) from the noise of a seed; the i-th
    requests class i % 10."""
    kz, ks = jax.random.split(jax.random.key(seed))
    z, c = jax.random.normal(kz, (n, 28, 28, 1)), jnp.arange(n) % 10
    out = [sample_chunk(model, field, c[i:i + chunk], z[i:i + chunk],
                        jax.random.fold_in(ks, i), sampler)
           for i in range(0, n, chunk)]
    return jnp.concatenate(out).clip(-1, 1)

names = d2l.FashionMNIST().text_labels(range(10))
d2l.show_gray(generate(ema, n=40), 4, 10, titles=names + [''] * 30);
```

每一列包含同一类别的四个样本。大多数都是所请求类别的可辨认成员，
具有不同的形状、图案和深浅；有些样本是畸形的，而衬衫、套头衫和外套很难区分，
真实图像中也是如此。

采样器在每个噪声水平上都向网络提出同一个问题：这张图像背后
是哪张干净图像？为了看看它在每个水平上还能回答什么，
下面第一行将一张测试图像（一只短靴）在线性路径上的六个
时间点加噪。第二行显示网络在给定标签的情况下，
在每个时间点所隐含的干净图像
$\hat{\mathbf{x}}_0 = \mathbf{x}_t - t\, \mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}_t, t, c)$。
我们可以预测第二行的两端。在 $t = 0$ 时，输入就是图像本身。在 $t = 1$
时，它是纯噪声，而用平方误差训练的网络会预测
在剩余信息（即标签）条件下的后验均值（:numref:`sec_diffusion-denoising`）：
该类别的平均训练图像。前两行打印输出给出了每个 $\hat{\mathbf{x}}_0$
与原图像以及与该平均图像之间的逐像素均方根距离。

第三行转向采样器本身。它从新鲜噪声出发，
沿着 `euler50` 的 50 个欧拉步朝一只短靴前进，并在
$t = 1, 0.8, \ldots, 0.2$ 处记录网络
沿途所隐含的干净图像。$t = 0$ 列包含完成的样本，而
最后一行打印输出给出了每个预测与它的距离。

```{.python .input #image-diffusion-one-trainer-4}
%%tab pytorch
torch.manual_seed(0)
ts = torch.linspace(0, 1, 6, device=dev)
x0, c = X_test[:1].expand(6, -1, -1, -1), y_test[:1].expand(6)
x_t = path.sample(x0, ts, torch.randn_like(x0[:1]).expand_as(x0))
with torch.no_grad():
    x0_hat = path.x0_eps('velocity', ema(x_t, ts, c), x_t, ts)[0]
rms = lambda a, b: ((a - b) ** 2).mean((1, 2, 3)).sqrt().tolist()
for name, ref in (('image', x0), ('class mean', X[y == c[0]].mean(0))):
    print(f'RMS from the {name}:', ' '.join(f'{e:.2f}' for e in rms(x0_hat, ref)))
x, grid, traj = torch.randn_like(x0[:1]), torch.linspace(1, 0, 51), []
with torch.no_grad():  # one sample of the class: 50 Euler steps from noise
    for i in range(50):
        t = grid[i].item()
        u = ema(x, torch.full((1,), t, device=dev), c[:1])
        if i % 10 == 0:                        # t = 1.0, 0.8, ..., 0.2
            traj.append(x - t * u)             # its predicted clean image
        x = x + (grid[i + 1].item() - t) * u
traj = torch.cat([x] + traj[::-1])             # from t = 0 (the sample) to 1
print('RMS from the sample:', ' '.join(f'{e:.2f}' for e in rms(traj, x)))
d2l.show_gray(torch.cat([x_t, x0_hat, traj]), 3, 6,
              titles=[f't = {t:.1f}' for t in ts.tolist()] + [''] * 12);
```

```{.python .input #image-diffusion-one-trainer-4}
%%tab jax
ts = jnp.linspace(0, 1, 6)
x0, c = jnp.repeat(X_test[:1], 6, 0), jnp.repeat(y_test[:1], 6)
eps = jax.random.normal(jax.random.key(1), x0[:1].shape)
x_t = path.sample(x0, ts, jnp.repeat(eps, 6, 0))
x0_hat = path.x0_eps('velocity', ema(x_t, ts, c), x_t, ts)[0]
rms = lambda a, b: jnp.sqrt(((a - b) ** 2).mean((1, 2, 3))).tolist()
for name, ref in (('image', x0), ('class mean', X[y == c[0]].mean(0))):
    print(f'RMS from the {name}:', ' '.join(f'{e:.2f}' for e in rms(x0_hat, ref)))
x = jax.random.normal(jax.random.key(2), x0[:1].shape)
grid, traj = jnp.linspace(1, 0, 51), []
for i in range(50):  # one sample of the class: 50 Euler steps from noise
    t = float(grid[i])
    u = ema(x, jnp.full((1,), t), c[:1])
    if i % 10 == 0:                            # t = 1.0, 0.8, ..., 0.2
        traj.append(x - t * u)                 # its predicted clean image
    x = x + (float(grid[i + 1]) - t) * u
traj = jnp.concatenate([x] + traj[::-1])       # from t = 0 (the sample) to 1
print('RMS from the sample:', ' '.join(f'{e:.2f}' for e in rms(traj, x)))
d2l.show_gray(jnp.concatenate([x_t, x0_hat, traj]), 3, 6,
              titles=[f't = {t:.1f}' for t in ts.tolist()] + [''] * 12);
```

两端都如预期所示：在 $t = 1$ 时，预测距离平均短靴在 0.07
以内，而距离原图像超过 0.4。在两者之间，
网络看得比我们的眼睛更好。在 $t = 0.6$ 时，靴子在
噪声中很难找到，但预测仍然保有它的轮廓，并且距离这只靴子不到 0.2，
而距离平均靴子超过 0.4。细节
最先消失，轮廓最后消失。

采样器以相反的顺序访问这些水平，第三行展示了
这一顺序带来的效果。在 $t = 1$ 时，预测是模糊的平均靴子，
距离它最终将成为的样本 0.3 到 0.4。到 $t = 0.6$ 时，它距离那个样本已经在
0.12 到 0.14 以内，并且已经有了最终轮廓，而
用于计算它的图像仍然是六成噪声、四成靴子。
剩余的步骤会锐化边缘，并加入明暗和纹理。一个样本
很早就确定形状，很晚才确定表面；练习
:exref:`ex_image-diffusion-guidance-interval` 将利用这一点。

### 移动平均

我们从 `ema`（即权重的移动平均）中采样，而不是从
最后一次更新的权重中采样。在恒定学习率下，Adam 的迭代不会
稳定下来：每次更新都带着其小批量的噪声，因此迭代
会在一个好区域周围的云中游走，而近期迭代的平均值
更靠近其中心 :cite:`Polyak.Juditsky.1992`。:numref:`sec_dcgan` 中的 `d2l.EMA`
维护一个指数移动平均。在每次更新后，
它将平均值向当前权重移动一小步，

$$\bar{\boldsymbol{\theta}} \leftarrow \bar{\boldsymbol{\theta}} + \big(1 - 2^{-1/n_{1/2}}\big)\, (\boldsymbol{\theta} - \bar{\boldsymbol{\theta}}),$$

使得 $n_{1/2}$ 次更新之前的权重的权重只有
当前权重的一半；$n_{1/2}$ 是*半衰期*。我们使用 $n_{1/2} = 1000$，这
会在每次更新时缩小 0.07% 的差距。论文和库通常指定
*衰减率* $2^{-1/n_{1/2}}$，这里是 0.9993，因此做一下换算会有帮助。

半衰期必须与训练过程相匹配。太短，平均值会保留
最后几步的噪声；太长，它又会回溯到仍然远离
好区域的早期权重。:citet:`ho2020denoising` 使用 0.9999 的衰减率，
在 800,000 次更新的训练中对应大约 7,000 次更新的半衰期。一旦我们有了度量标准，
平均值究竟有多大帮助就是我们要测量的第一件事。

## 衡量样本质量

### 学习特征中的 Fréchet 距离

四十个样本组成的网格可以显示样本看起来是否合理。它无法判断
其中 5,000 个样本是否具有正确的多样性，是否包太多而
凉鞋太少，也无法判断两个看起来都不错的模型哪个
更好。为此，我们需要一个数值来比较
样本分布与真实图像分布。

像素是进行这种比较的错误空间：将一只运动鞋移动两个
像素会使图像在欧氏距离上相距甚远，却没有改变它所
显示的内容。因此，我们在分类器的特征空间中比较图像，
在这个空间里，内容相似的图像彼此靠近。:citet:`Heusel.Ramsauer.Unterthiner.ea.2017` 提出的 *Fréchet 距离*
（FD）将高斯分布
$\mathcal{N}(\boldsymbol{\mu}_p, \boldsymbol{\Sigma}_p)$ 和
$\mathcal{N}(\boldsymbol{\mu}_q, \boldsymbol{\Sigma}_q)$ 拟合到
真实图像和生成图像的特征上，并报告它们之间的平方 Wasserstein-2 距离，
如 :numref:`sec_dcgan` 中所给出：

$$\mathrm{FD} = \|\boldsymbol{\mu}_p - \boldsymbol{\mu}_q\|^2 + \mathrm{tr}\Big(\boldsymbol{\Sigma}_p + \boldsymbol{\Sigma}_q - 2\big(\boldsymbol{\Sigma}_p^{1/2} \boldsymbol{\Sigma}_q \boldsymbol{\Sigma}_p^{1/2}\big)^{1/2}\Big).$$
:eqlabel:`eq_diffusion-fd`

当平均样本与平均真实图像不同时，第一项会增大，
例如当某个类别生成得过多时；当分布的散布不同时，第二项会增大，
例如当所有生成的外套看起来都一样时。只有当两个高斯分布重合时，
两项才会都消失。

已发表的分数称为 FID，使用的是在 ImageNet 上训练的 Inception 网络的
特征。与 :numref:`sec_dcgan` 中一样，我们转而训练自己的网络：
`d2l.FeatureCNN`（:numref:`subsec_utils_feature_cnn`），一个带有 128 个特征的小型卷积
分类器，在 Fashion-MNIST 上训练 15 个轮次，并将
灰度通道重复三次。因为特征网络是我们
自己的，所以我们把这个分数称为 FD，并且绝不将它与已发表的数值比较。
`fashion_feature_cnn` 训练它，而 `fd_features` 计算
图像的特征，每次 1,000 张；网络的头部为每张图像分配一个类别。

```{.python .input #image-diffusion-fr-chet-distance-in-learned-features-1}
%%tab pytorch
def fashion_feature_cnn(X, y):  #@save
    """The feature network that judges Fashion-MNIST samples in this chapter."""
    cnn = d2l.FeatureCNN(resolution=28).to(X.device)
    d2l.train_feature_cnn(cnn, X.expand(-1, 3, -1, -1), y)
    return cnn

def fd_features(cnn, imgs):  #@save
    """Features of gray images (n, 1, 28, 28) in [-1, 1], on the CPU."""
    rgb = lambda x: x.clamp(-1, 1).expand(-1, 3, -1, -1)
    return d2l.batched(lambda x: cnn.features(rgb(x)), imgs).cpu()

cnn = fashion_feature_cnn(X, y)
f_test = fd_features(cnn, X_test)
c_test = cnn.head(f_test.to(dev)).argmax(1)
print(f'test accuracy {(c_test == y_test).float().mean():.3f}')
```

```{.python .input #image-diffusion-fr-chet-distance-in-learned-features-1}
%%tab jax
def fashion_feature_cnn(X, y):  #@save
    """The feature network that judges Fashion-MNIST samples in this chapter."""
    cnn = d2l.FeatureCNN(resolution=28, rngs=nnx.Rngs(0))
    d2l.train_feature_cnn(cnn, jnp.repeat(X, 3, -1), y)
    return cnn

@nnx.jit  #@save
def gray_features(cnn, x):
    """Features of gray images (n, 28, 28, 1), clipped to [-1, 1]."""
    return cnn.features(jnp.repeat(jnp.clip(x, -1, 1), 3, -1))

def fd_features(cnn, imgs):  #@save
    """Features of gray images (n, 28, 28, 1) in [-1, 1]."""
    return d2l.batched(lambda x: gray_features(cnn, x), imgs)

cnn = fashion_feature_cnn(X, y)
f_test = fd_features(cnn, X_test)
c_test = cnn.head(f_test).argmax(1)
print(f'test accuracy {(c_test == y_test).mean():.3f}')
```

该特征网络能正确分类大约 93% 的测试图像，因此
它的特征能够区分各个类别。`fd_and_agreement` 计算一组
样本相对于参考特征的 FD，以及它们的*类别
一致率*，即特征网络将样本分配给
所请求类别的比例。我们用 5,000 个样本对前 5,000 张测试
图像进行评分。

```{.python .input #image-diffusion-fr-chet-distance-in-learned-features-2}
%%tab pytorch
def fd_and_agreement(cnn, imgs, f_ref):
    """FD to the reference features, and the fraction of samples that the
    feature network assigns to the requested class i % 10."""
    f = fd_features(cnn, imgs)
    cls = cnn.head(f.to(imgs.device)).argmax(1)
    agree = (cls == torch.arange(len(imgs), device=cls.device) % 10)
    return d2l.fid_score(f, f_ref), agree.float().mean().item()

fd_ema, agree_ema = fd_and_agreement(cnn, generate(ema), f_test[:5000])
print(f'5,000 samples: FD {fd_ema:.2f}, class agreement {agree_ema:.3f}')
```

```{.python .input #image-diffusion-fr-chet-distance-in-learned-features-2}
%%tab jax
def fd_and_agreement(cnn, imgs, f_ref):
    """FD to the reference features, and the fraction of samples that the
    feature network assigns to the requested class i % 10."""
    f = fd_features(cnn, imgs)
    agree = (cnn.head(f).argmax(1) == jnp.arange(len(imgs)) % 10).mean()
    return d2l.fid_score(f, f_ref), float(agree)

fd_ema, agree_ema = fd_and_agreement(cnn, generate(ema), f_test[:5000])
print(f'5,000 samples: FD {fd_ema:.2f}, class agreement {agree_ema:.3f}')
```

这些样本的 FD 大约为 0.8，特征网络将其中
近 90% 分配给了它们所请求的类别。FD 为 0.8 好吗？这个
数值取决于特征网络和图像数量，
它本身说明不了什么；下一小节将提供一个尺度。

### Fréchet 距离的参考值
:label:`subsec_diffusion-fd-reference`

两组真实图像之间也有正的 FD。它们的样本均值和
协方差会因偶然而不同，并且
:eqref:`eq_diffusion-fd` 的插件估计是向上有偏的，主要体现在迹项中，偏差大小
对于每组 $n$ 张图像大致与 $1/n$ 成正比。为了看看这
有多大，我们在 $n = 1{,}000$ 和 $n = 5{,}000$ 时，将五组互不相交的真实训练图像与
前 $n$ 张测试图像（即样本的参考集）进行评分。我们把结果称为该大小下 FD 的*参考值*。
如果偏差按 $1/n$ 变化，那么 5,000 张图像时的值
应该大约是 1,000 张时的五分之一。在它旁边，我们打印 :citet:`Binkowski.Sutherland.Arbel.ea.2018` 提出的核
Inception 距离（KID），
它是在相同特征上使用三次核的平方最大均值差异的无偏估计（:numref:`sec_dcgan`），对于
两组真实图像，它在每个 $n$ 下的期望值都为零。

```{.python .input #image-diffusion-reading-the-number-1}
%%tab pytorch, jax
f_real = fd_features(cnn, X[:25_000])  # five disjoint sets of 5,000
for n in (1000, 5000):
    sets = [f_real[i * n:(i + 1) * n] for i in range(5)]
    fd = np.array([float(d2l.fid_score(f, f_test[:n])) for f in sets])
    kid = np.array([float(d2l.kid_score(f, f_test[:n])) for f in sets])
    print(f'{n:,} real images, five sets: FD {fd.mean():.2f} '
          f'({fd.min():.2f} to {fd.max():.2f}), KID {kid.mean():.4f} '
          f'({kid.min():.4f} to {kid.max():.4f})')
```

预测成立：参考值在 1,000 张
图像时略低于 0.9，在 5,000 张时约为 0.17，小了五倍。KID 没有这样的偏差，
但它有噪声：在 1,000 张图像时，它的五个值分布在零的两侧相差几个
百分点，因此单个值说明不了什么；而在
5,000 张时则分布在几个千分点之内。论文报告的是 FD，因此本章也
如此，并通过比较而不是公式来校正其偏差。

本章其余部分只在相同图像数量和
相同特征网络下比较 FD。它将 5,000 张图像的两个相差
不到约 0.05（即五组真实集合的散布）的 FD 视为相等；在
1,000 张图像时，这一散布是 0.15 到 0.2。后面的章节会在分数旁边打印参考
值，称为*下限*，即完美生成器
平均能达到的分数。

我们的样本约为 0.8，在 5,000 张图像时大约比参考值高出
五倍；这个差距就是我们模型的误差。然而两组 1,000 张
真实图像彼此评分也差不多这么高。没有图像数量的 Fréchet 距离
毫无意义。

有了尺度，我们就可以问移动平均有多大帮助，以及
一千步采样器是否胜过五十个欧拉步。这个一千步
采样器是 :numref:`sec_diffusion-integration` 中的祖先链，运行在
:citet:`ho2020denoising` 的方差保持路径上。我们的网络
在线性路径上训练，但这并不重要：`make_pred` 会在网络自己的路径上找到
具有相同信噪比的时间并进行重缩放，因此任何训练好的网络都可以服务于任何路径。这个比较是配对的：
三个采样器都从相同的初始噪声出发，因此不同噪声抽取之间的
差异不会进入比较，我们将其重复三次抽取。

```{.python .input #image-diffusion-reading-the-number-2}
%%tab pytorch
vp = d2l.GaussianPath.vp()
ancestral1000 = lambda pred, x: d2l.ancestral_sample(pred, x, vp, 1000)
```

```{.python .input #image-diffusion-reading-the-number-2}
%%tab jax
vp = d2l.GaussianPath.vp()
ancestral1000 = lambda pred, x, key: d2l.ancestral_sample(pred, x, vp, 1000,
                                                          key)
```

在三个共享的初始噪声种子上，我们现在分别从
EMA 权重用 `euler50`、从原始最终权重 `net` 用 `euler50`，以及从
EMA 权重用 `ancestral1000` 生成 5,000 张图像，并将它们的 Fréchet 距离与
`f_test[:5000]` 进行比较：

```{.python .input #image-diffusion-reading-the-number-3}
%%tab pytorch, jax
for seed in range(3):  # three draws of the initial noise
    fd = [fd_and_agreement(cnn, generate(model, sampler=sampler, seed=seed),
                           f_test[:5000])[0]
          for model, sampler in ((ema, euler50), (net, euler50),
                                 (ema, ancestral1000))]
    print(f'noise {seed}: Euler 50 average {fd[0]:.2f}, last weights '
          f'{fd[1]:.2f} ({fd[1] - fd[0]:+.2f}); chain with 1,000 steps '
          f'{fd[2]:.2f} ({fd[2] - fd[0]:+.2f})')
```

在这个网络上，最后一次更新的权重在
每次抽取中都比它们的平均值差 0.4 到 0.6，而平均值的 FD 在不同抽取之间只移动几个
百分点。差多少取决于最后一次更新
恰好落在其云中的什么位置，而另一次训练运行会落在别处。
对最近几千次更新取平均则远不那么依赖这种运气，
这也是从它采样的原因。一千步链的得分比五十个欧拉步低 0.1 到
0.2，同样是在每次抽取中。它同时改变了路径、
采样器和步数，因此它衡量的是这个组合，
而不是三者中的任何一个。对于二十倍的求值来说，这是一个适度的收益，
从这里开始我们用五十个欧拉步进行度量。

## 引导

### 分数上的贝叶斯法则

我们的条件样本已经有近 90% 的时间属于它们的类别。
有些则不然：衬衫、套头衫和外套很难区分。引言中的
滑块要求更多：一个比训练好的网络更紧密地遵循标签的采样器。要看这样的采样器从何而来，
让我们先看看标签对分数做了什么。时间
$t$ 处的贝叶斯法则写作 $p_t(\mathbf{x} \mid c) = p_t(\mathbf{x})\, p_t(c \mid \mathbf{x})
/ p(c)$，其中 $p_t(c \mid \mathbf{x})$ 是时间 $t$ 处的带噪图像
$\mathbf{x}$ 来自类别 $c$ 的干净图像的概率，而 $p(c)$
在对数的梯度中消掉了：

$$\nabla_{\mathbf{x}} \log p_t(\mathbf{x} \mid c) = \nabla_{\mathbf{x}} \log p_t(\mathbf{x}) + \nabla_{\mathbf{x}} \log p_t(c \mid \mathbf{x}).$$
:eqlabel:`eq_diffusion-bayes-score`

类别的分数是全部数据的分数加上
分类器对数概率的梯度。*分类器引导*
:cite:`Dhariwal.Nichol.2021` 用一个单独的
分类器 $p_{\boldsymbol{\phi}}(c \mid \mathbf{x}, t)$ 提供第二项，并将其乘以
一个*引导尺度* $\gamma$：

$$\tilde{\mathbf{s}}(\mathbf{x}, t) = \nabla_{\mathbf{x}} \log p_t(\mathbf{x}) + \gamma\, \nabla_{\mathbf{x}} \log p_{\boldsymbol{\phi}}(c \mid \mathbf{x}, t).$$
:eqlabel:`eq_diffusion-classifier-guidance`

当 $\gamma = 1$ 时，这就是贝叶斯法则；:citet:`Dhariwal.Nichol.2021` 发现
当 $\gamma > 1$ 时，样本与其类别的匹配程度要好得多。
分类器必须在带噪图像上训练，因为采样器在 $\mathbf{x}_t$ 处评估它的
梯度，而干净图像分类器在此处给出的梯度
毫无意义。附录在一个一维混合上处理了这条规则
（:numref:`sec_mdl-ddim-guidance`）；练习
:exref:`ex_image-diffusion-clean-classifier-guide` 在我们的图像上运行它。

### 无分类器引导
:label:`subsec_diffusion-images-guided`

分类器引导需要第二个在带噪图像上训练的网络，它有
自己的误差。:citet:`Ho.Salimans.2022` 转而从右到左阅读
:eqref:`eq_diffusion-bayes-score`：

$$\nabla_{\mathbf{x}} \log p_t(c \mid \mathbf{x}) = \nabla_{\mathbf{x}} \log p_t(\mathbf{x} \mid c) - \nabla_{\mathbf{x}} \log p_t(\mathbf{x}).$$

分类器的梯度是条件分数与
无条件分数之差，而用标签丢弃训练的网络同时提供两者。
将它的两个分数 $\mathbf{s}_c$ 和 $\mathbf{s}_\varnothing$ 代入
:eqref:`eq_diffusion-classifier-guidance`，得到引导后的分数
$\tilde{\mathbf{s}} = \mathbf{s}_\varnothing + \gamma(\mathbf{s}_c -
\mathbf{s}_\varnothing)$：这就是分类器隐含在网络中的
分类器引导。

我们的网络预测的是速度而不是分数，但在固定点
$(\mathbf{x}, t)$ 处，速度是分数的仿射函数。在
线性路径上，:numref:`sec_diffusion-gaussian-paths` 的词典给出

$$\mathbf{u}_t(\mathbf{x}) = -\frac{\mathbf{x} + t\, \nabla_{\mathbf{x}} \log p_t(\mathbf{x})}{1 - t}.$$

项 $-\mathbf{x}/(1-t)$ 不依赖于标签，并且权重
$1 - \gamma$ 和 $\gamma$ 之和为一，因此它在组合中
不变地通过，于是引导后的速度就是两个
速度的同一组合：

$$\tilde{\mathbf{u}}(\mathbf{x}, t) = \mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t, \varnothing) + \gamma \big(\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t, c) - \mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t, \varnothing)\big).$$
:eqlabel:`eq_diffusion-cfg`

`cfg` 计算这条规则。它在一个加倍的批次上评估网络，
即同一批图像一次带标签、一次带空标签，因此一个引导
样本每步花费两次求值。在 $\gamma = 1$ 时，该规则退化为
条件场，`cfg` 返回 `conditional(net, c)`，而不计算
批次的后半部分。

```{.python .input #image-diffusion-classifier-free-guidance}
%%tab pytorch
def cfg(net, c, gamma):  #@save
    """Classifier-free guidance: (x, t) -> u + gamma (u_c - u), u unlabeled.

    gamma is a Python number; at gamma = 1 this is conditional(net, c)."""
    if gamma == 1:
        return d2l.conditional(net, c)
    null = torch.full_like(c, net.num_classes)
    def guided(x, t):  # one doubled batch: labeled, then unlabeled
        out_c, out = net(torch.cat([x, x]), torch.cat([t, t]),
                         torch.cat([c, null])).chunk(2)
        return out + gamma * (out_c - out)
    return guided
```

```{.python .input #image-diffusion-classifier-free-guidance}
%%tab jax
def cfg(net, c, gamma):  #@save
    """Classifier-free guidance: (x, t) -> u + gamma (u_c - u), u unlabeled.

    gamma is a Python number; at gamma = 1 this is conditional(net, c)."""
    if gamma == 1:
        return d2l.conditional(net, c)
    null = jnp.full_like(c, net.num_classes)
    def guided(x, t):  # one doubled batch: labeled, then unlabeled
        out_c, out = jnp.split(net(jnp.concatenate([x, x]),
                                   jnp.concatenate([t, t]),
                                   jnp.concatenate([c, null])), 2)
        return out + gamma * (out_c - out)
    return guided
```

仿射论证对词典中的每个目标都成立（练习
:exref:`ex_image-diffusion-equivalent-guidance`）。:citet:`Ho.Salimans.2022`
将这条规则写为 $(1 + w)\, \mathbf{u}_c - w\, \mathbf{u}_\varnothing$，因此
他们的 $w$ 就是我们的 $\gamma - 1$。:numref:`fig_diffusion-guidance` 在贯穿例子上画出了这条
规则：对于 $\gamma > 1$，引导后的预测位于穿过无条件预测和条件预测的直线上，
且在条件预测的更远处。

![一个噪声水平下三模态混合上的无分类器引导。从带噪点 $\mathbf{x}_t$ 出发，箭头分别指向全部数据的后验均值 $\hat{\mathbf{x}}_0^{\varnothing}$、给定顶部模态时的后验均值 $\hat{\mathbf{x}}_0^{c}$，以及 $\gamma = 2$ 时的引导预测 $\hat{\mathbf{x}}_0^{\varnothing} + \gamma(\hat{\mathbf{x}}_0^{c} - \hat{\mathbf{x}}_0^{\varnothing})$，它位于 $\hat{\mathbf{x}}_0^{c}$ 的更远处。等高线显示了加噪后的密度以及顶部模态加噪后的密度。](../img/mdl-diffusion-guidance.svg)
:label:`fig_diffusion-guidance`

为了看看 $\gamma$ 对样本做了什么，我们从相同的噪声在七个尺度上各生成 5,000 个样本。FD 衡量它们覆盖
真实图像分布的程度，类别一致率衡量它们遵循
标签的程度。

```{.python .input #image-diffusion-classifier-free-guidance-1}
%%tab pytorch, jax
guided = lambda gamma: lambda net, c: cfg(net, c, gamma)
samples = {gamma: generate(ema, guided(gamma))
           for gamma in (0.0, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0)}
for gamma, imgs in samples.items():
    fd, agree = fd_and_agreement(cnn, imgs, f_test[:5000])
    print(f'gamma {gamma:.2f}: FD {fd:5.2f}, class agreement {agree:.3f}')
```

没有类别条件（$\gamma = 0$）时，类别一致率为 $10\%$（随机水平），FD 上升到 $2.7$–$2.8$，是 $\gamma = 1$ 时条件 FD（$\approx 0.8$，类别一致率接近 $90\%$）的三倍多。为了分离 $\gamma = 0$ 时 FD 增加中有多少来自偏斜的类别比例，又有多少来自每个类别内部图像质量的下降，下一个单元比较 :eqref:`eq_diffusion-fd` 的均值项 $\|\boldsymbol{\mu}_p - \boldsymbol{\mu}_q\|^2$，检查生成的类别直方图，并计算按 $\gamma = 0$ 类别比例重采样的 5,000 张真实训练图像的 FD。

```{.python .input #image-diffusion-classifier-free-guidance-3}
%%tab pytorch
for gamma in (0.0, 1.0):
    f = fd_features(cnn, samples[gamma])
    mean_term = ((f.mean(0) - f_test[:5000].mean(0)) ** 2).sum()
    print(f'gamma {gamma:.1f}: mean term {mean_term:.2f} of FD '
          f'{d2l.fid_score(f, f_test[:5000]):.2f}')
share = lambda cls: torch.bincount(cls, minlength=10) / len(cls)
cls = cnn.head(fd_features(cnn, samples[0.0]).to(dev)).argmax(1)
for name, s_test, s_0 in zip(names, share(c_test), share(cls)):
    print(f'{name:>11}: test images {s_test:.3f}, gamma 0 {s_0:.3f}')
# real training images, 5,000 in the class mix of the gamma = 0 samples
counts, y_real = torch.bincount(cls, minlength=10).tolist(), y[:25_000].cpu()
mixed = torch.cat([torch.nonzero(y_real == k)[:n, 0]
                   for k, n in enumerate(counts)])
for name, f in (('uniform', f_real[:5000]), ('gamma 0', f_real[mixed])):
    mean_term = ((f.mean(0) - f_test[:5000].mean(0)) ** 2).sum()
    print(f'real images, {name} class mix: mean term {mean_term:.2f} of FD '
          f'{d2l.fid_score(f, f_test[:5000]):.2f}')
```

```{.python .input #image-diffusion-classifier-free-guidance-3}
%%tab jax
for gamma in (0.0, 1.0):
    f = fd_features(cnn, samples[gamma])
    mean_term = ((f.mean(0) - f_test[:5000].mean(0)) ** 2).sum()
    print(f'gamma {gamma:.1f}: mean term {mean_term:.2f} of FD '
          f'{d2l.fid_score(f, f_test[:5000]):.2f}')
share = lambda cls: jnp.bincount(cls, length=10) / len(cls)
cls = cnn.head(fd_features(cnn, samples[0.0])).argmax(1)
for name, s_test, s_0 in zip(names, share(c_test), share(cls)):
    print(f'{name:>11}: test images {s_test:.3f}, gamma 0 {s_0:.3f}')
# real training images, 5,000 in the class mix of the gamma = 0 samples
counts, y_real = jnp.bincount(cls, length=10).tolist(), np.asarray(y[:25_000])
mixed = np.concatenate([np.flatnonzero(y_real == k)[:n]
                        for k, n in enumerate(counts)])
for name, f in (('uniform', f_real[:5000]), ('gamma 0', f_real[mixed])):
    mean_term = ((f.mean(0) - f_test[:5000].mean(0)) ** 2).sum()
    print(f'real images, {name} class mix: mean term {mean_term:.2f} of FD '
          f'{d2l.fid_score(f, f_test[:5000]):.2f}')
```

尽管无条件采样器多生产了套头衫（$13\%$–$14\%$）而少生产了凉鞋（$6\%$–$7\%$），但把同样的类别偏斜施加到真实图像上，FD 仅上升 $0.2$–$0.3$（从 $0.19$ 到 $0.4$–$0.5$），只占 $\gamma = 1$ 与 $\gamma = 0$ 之间 $1.9$ 的 FD 差距不到六分之一。剩余的差距来自这样一个事实：在十个类别同时训练时，无条件场 $\mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t, \varnothing)$ 只在 $10\%$ 的小批次上训练，因而产生了更多畸形或模糊的服装。由于 :eqref:`eq_diffusion-cfg` 可以写成 $\mathbf{u}_c + (\gamma - 1)(\mathbf{u}_c - \mathbf{u}_\varnothing)$，无条件基线 $\mathbf{u}_\varnothing$ 中的任何误差都会以权重 $1 - \gamma$ 进入引导样本。

$\gamma$ 超过 $1$ 体现了多样性与典型性之间的权衡。温和的引导（$\gamma = 1.25$）将类别一致率提高约五个百分点（到 $93\%$–$94\%$），而不使 FD 超出运行到运行的噪声。对于 $\gamma \ge 1.5$，类别一致率攀升超过 $96\%$（在 $\gamma = 3$ 和 $4$ 时超过 $99\%$，高于分类器在真实测试图像上的准确率），同时 FD 稳步上升到 $5.5$–$6$，类内多样性坍缩到高对比度的规范原型：

```{.python .input #image-diffusion-classifier-free-guidance-2}
%%tab pytorch, jax
for gamma in (0.0, 4.0):
    d2l.show_gray(generate(ema, guided(gamma), n=40), 4, 10,
                  titles=names + [''] * 30)
```

在实践中，文本到图像系统使用强引导尺度，因为人类用户评估的是单张图像对提示词的遵循程度和视觉清晰度，而不是评估 5,000 张样本批次的协方差。

### 引导采样器所遵循的分布

在 $\gamma = 1$ 时采样器从类别中抽取，在 $\gamma = 0$ 时从全部图像中抽取；在任何其他尺度上，:eqref:`eq_diffusion-cfg` 的规则从未从某个分布推导而来。让我们仍然去找一个。引导分数 $\nabla \log p_t(\mathbf{x}) + \gamma\, \nabla \log p_t(c \mid \mathbf{x})$ 是 *倾斜* 密度的对数梯度：

$$\tilde{p}_t(\mathbf{x}) \propto p_t(\mathbf{x})\, p_t(c \mid \mathbf{x})^{\gamma} \propto p_t(\mathbf{x})^{1 - \gamma}\, p_t(\mathbf{x} \mid c)^{\gamma}.$$

对于 $\gamma > 1$，分类器的概率被提升到一个幂，从而把质量移向分类器最有把握的图像；等价地说，一部分无条件密度被除掉了，从而把样本推离该类别与其他类别共享的区域。

这个效应有多大？最小的情形用闭式给出答案。设类别 $c$ 的图像服从
$\mathcal{N}(\boldsymbol{\mu}_c, s^2\mathbf{I})$，并用一个更宽的高斯 $\mathcal{N}(\mathbf{0}, S^2\mathbf{I})$ 来概括所有图像，
$S^2 > s^2$。这是本节最大胆的假设，因为十个类别的混合并非高斯分布；但它也是唯一能让每个答案都精确成立的一个假设。高斯的对数是二次型，因此干净图像的倾斜，$\gamma \log p(\mathbf{x} \mid c) + (1 - \gamma) \log p(\mathbf{x})$ 忽略常数项，又是高斯的对数。收集其二次项和线性项得到逆方差 $1/v$ 和均值，

$$\frac{1}{v} = \frac{\gamma}{s^2} - \frac{\gamma - 1}{S^2}, \qquad \textrm{mean} = \frac{\gamma v}{s^2}\, \boldsymbol{\mu}_c.$$

类别的逆方差被计入 $\gamma$ 次，而所有图像的逆方差被减去 $\gamma - 1$ 次。对于 $\gamma > 1$，结果比 $1/s^2$ 多出
$(\gamma - 1)(1/s^2 - 1/S^2) > 0$，而 $\boldsymbol{\mu}_c$ 前的因子大于一：引导使类别变窄，并把它推离所有图像的均值。在一维情形，$\mu_c = 1$、$s = 0.5$、$S^2 = 2$，尺度 $\gamma = 4$ 把类标准差从 0.5 缩小到 0.26，并把均值从 1 移到 1.10。这就是以公式表达的多样性换典型性。

引导采样器至少会终止于这个更窄的高斯吗？不会，而且差异很大。在一维情形，本例的引导速度在每个 $t$ 处都是 $x$ 的仿射函数，因此概率流 ODE 把高斯映成高斯，其均值和方差可以精确积分。结果采样器甚至越过了倾斜本身本身：在 $\gamma = 4$ 下从纯噪声出发，它结束于均值 1.23、标准差 0.02——一个缩小二十多倍的类，宽度不到倾斜高斯宽度的十分之一。

$t = 0$ 处的倾斜不是采样器所遵循的分布，因为 $t > 0$ 处的倾斜密度既不是它的加噪版本，也不是任何其他干净分布的加噪版本。加了方差为 $\sigma_t^2$ 的高斯噪声得到的密度不可能比噪声本身弯得更陡：$-\nabla^2 \log p_t$ 的任何特征值都不超过 $1/\sigma_t^2$（证明见 :numref:`sec_mdl-denoising-score-matching`）。在线性路径上 $\sigma_t = t$，两个高斯保持高斯，方差为 $(1 - t)^2 s^2 + t^2$ 和 $(1 - t)^2 S^2 + t^2$。与 $t = 0$ 处相同的计算显示，只要 $\gamma > S^2/(S^2 - s^2)$，倾斜在 $t = 1$ 附近就会破坏这一界限，在我们的例子中是 $8/7$。在 $\gamma = 1.5$ 时它在每个高于 0.47 的 $t$ 上都如此，在 $\gamma = 4$ 时在每个高于 0.24 的 $t$ 上都如此（练习 :exref:`ex_image-diffusion-gaussian-guidance`）。在其路径的很大一部分上，引导采样器所遵循的场比任何加噪分布都拉得更紧，且这种拉力逐步累积。附录在一维两类别情形中发现了同样的事（:numref:`sec_mdl-ddim-guidance`）。

由于问题出现在高噪声处，
:citet:`Kynkaanniemi.Aittala.Karras.ea.2024` 在那里关闭引导，只在一个中间的噪声范围上引导，从而在多样性损失较小的情况下保留大部分一致率的增益；练习 :exref:`ex_image-diffusion-guidance-interval` 在我们的模型上尝试它。:citet:`Karras.Aittala.Kynkaanniemi.ea.2024` 改变基线：他们用条件模型更小或训练更少的版本替代无条件预测，其误差类似于被引导模型的误差，从而外推远离它时消除的是误差而非多样性。

这一切代价不菲。上面的每个引导样本都花费一百次网络求值——五十步加倍批次——而一千步链只比五十步好一点点。多少次求值才够用，这是 :numref:`sec_diffusion-samplers` 的问题。

## Summary

去噪 U-Net 把低分辨率瓶颈层（以大部分参数和一小部分算术捕获全局上下文）与保留锐利空间边缘的全分辨率跳跃连接配对，并把时间和类别嵌入注入每个残差块。从权重的指数移动平均（EMA）中采样，与使用最后的 Adam 迭代相比大幅降低了 Fréchet 距离，而 Fréchet 距离本身带有正的 $O(1/n)$ 有限样本偏差，必须始终与同等大小 $n$ 的不相交真实集合之间的参考下限对照阅读。最后，随机标签丢弃在一个网络内部同时训练条件场和无条件场，使无分类器引导 $\tilde{\mathbf{u}} = \mathbf{u}_\varnothing + \gamma(\mathbf{u}_c - \mathbf{u}_\varnothing)$ 可以操控生成：温和的尺度（$\gamma \approx 1.25$）在不损害 FD 的情况下提高类别一致率，而更大的尺度（$\gamma > 1.5$）则以样本多样性换典型性，因为高噪声下的倾斜分数收缩方差比任何高斯卷积密度都更陡。

## Exercises

1. **等价的引导规则。** 设网络的两个速度都是精确的，从而由
   :numref:`sec_diffusion-gaussian-paths` 的词典，它们是分数
   $\nabla \log p_t(\mathbf{x} \mid c)$ 和
   $\nabla \log p_t(\mathbf{x})$ 的仿射函数，并且分类器是带噪图像的精确类别
   后验 $p_t(c \mid \mathbf{x})$。
    1. 证明分类器引导 :eqref:`eq_diffusion-classifier-guidance` 在尺度 $\gamma$ 下，与无分类器引导 :eqref:`eq_diffusion-cfg` 在相同 $\gamma$ 下产生相同的引导速度。
    1. 词典中的每个目标（噪声、干净图像、分数、
   $\mathbf{v}$ 和速度）在固定的 $(\mathbf{x}, t)$ 处都是后验均值 $\hat{\mathbf{x}}_0$ 的仿射函数 $a(\mathbf{x}, t) + b(t)\, \hat{\mathbf{x}}_0$。证明把规则应用于任何一个目标并换算，与把它应用于任何其他目标得到相同的引导预测。该论证用到了权重 $1 - \gamma$ 和 $\gamma$ 的什么性质？
    1. 如果网络预测的是被裁剪到 $[-1, 1]$ 的 $\hat{\mathbf{x}}_0$，该规则对每个目标仍然相同吗？
   :exlabel:`ex_image-diffusion-equivalent-guidance`
1. [code] **用干净图像分类器做引导。** ● 分类器引导需要一个带噪图像分类器，但也可以用一个作用于网络对干净图像估计的干净图像分类器来操控。
    1. 报告特征网络 `cnn` 在线性路径上 $t \in \{0.25, 0.5, 0.75\}$ 加噪到 $\mathbf{x}_t$ 的测试图像上的准确率。这些准确率如何解释为什么正文要求一个在带噪图像上训练的分类器？
    1. 改用无条件预测（`cfg(ema, c, 0.0)`）的后验均值 $\hat{\mathbf{x}}_0(\mathbf{x}_t)$ 作为分类器的输入，并加上
       $\gamma\, \nabla_{\mathbf{x}_t} \log p_{\textrm{cnn}}(c \mid \hat{\mathbf{x}}_0(\mathbf{x}_t))$
       到无条件分数上，用词典换算成速度。在 $\gamma \in \{1, 3, 10\}$ 下用 50 个欧拉步采样 1,000 张图像。
    1. 用 `fd_and_agreement` 给样本评分。类别一致率现在由引导采样器的同一个网络来衡量。用另一个种子再训练一个 `d2l.FeatureCNN`，并用它给样本评分也做一次。两者的比较说明了什么：用同一个分类器既引导又评估？
   :exlabel:`ex_image-diffusion-clean-classifier-guide`
1. [code] **在有限区间内引导。**
   :citet:`Kynkaanniemi.Aittala.Karras.ea.2024` 只在一个噪声水平的区间内施加引导，在其他地方使用 $\gamma = 1$。他们用 $\bar\sigma_t = \sigma_t / \alpha_t$ 度量噪声水平，并发现对其中一个 ImageNet 模型 $0.28 < \bar\sigma_t \leq 2.9$ 最好。
    1. 求线性路径上 $\bar\sigma_t$ 等于 $0.28$ 和 $2.9$ 的时刻 $t$。
    1. 写一个只对给定区间内的 $t$ 施加尺度 $\gamma$ 的 `cfg` 版本。在 $\gamma = 4$ 下，计算高噪声区间、中区间和低噪声区间内 5,000 个样本的 FD 和类别一致率，并与每步引导及 $\gamma = 1$ 比较。
    1. 哪个区间贡献了一致率的大部分增益，哪个区间贡献了 FD 的大部分上升？把答案与样本确定其类别的时刻联系起来——:numref:`sec_diffusion-integration` 中的练习 :exref:`ex_gaussian-paths-commitment-time`——以及与本节预测条带的第三行。:numref:`sec_mdl-score-matching-diffusion-flow` 中的练习 :exref:`ex_mdl-score-matching-diffusion-flow-guidance-levels` 对一维两类别情形问同样的问题。
   :exlabel:`ex_image-diffusion-guidance-interval`
1. [code] **跳跃连接。** 写一个没有两个跳跃连接的 `UNet` 变体，其中 `up1` 和 `up0` 只接收上采样特征，使其输入宽度缩小到 `2 * ch` 和 `ch`。
    1. 训练之前，预测在哪些时刻 $t$ 跳跃连接最重要，在哪些时刻几乎不重要。
    1. 对两个网络各训练 5,000 次更新。对 1,000 张测试图像，计算每个网络速度隐含的干净图像的平方误差，$\hat{\mathbf{x}}_0 = \mathbf{x}_t - t\, \hat{\mathbf{u}}$，在 $t \in \{0.1, 0.3, 0.5, 0.7, 0.9\}$ 处，并画出两条曲线。
    1. 比较每个网络 5,000 个样本的 FD。(b) 的误差曲线能预测这个差异吗？
   :exlabel:`ex_image-diffusion-skip-connections`
1. [code] **对预测图像做阈值处理。** ● 引导速度在线性路径上隐含一个干净图像 $\hat{\mathbf{x}}_0 = \mathbf{x}_t - t\, \tilde{\mathbf{u}}$。:citet:`saharia2022photorealistic` 把大引导尺度下的饱和样本追溯到数据范围之外的预测 $\hat{\mathbf{x}}_0$。
    1. 对 $\gamma \in \{1, 4, 16\}$，记录每个欧拉步上 $\hat{\mathbf{x}}_0$ 落在 $[-1, 1]$ 之外的像素比例，并把它对 $t$ 作图。预测在哪里离开范围，$\gamma$ 如何改变这一点？
    1. *静态阈值处理*在步之前把 $\hat{\mathbf{x}}_0$ 裁剪到 $[-1, 1]$；*动态阈值处理*对每个图像把 $m$ 取为 $1$ 和 $|\hat{\mathbf{x}}_0|$ 的 99.5 百分位中较大者，裁剪到 $[-m, m]$ 并除以 $m$。改写欧拉步以从阈值处理过的 $\hat{\mathbf{x}}_0$ 形成速度，并实现两者。
    1. 把一组图像的 *饱和度* 定义为裁剪后等于其 $1$ 的像素比例。比较 $\gamma \in \{4, 8, 16\}$ 下三个采样器的饱和度、FD 和类别一致率。
   :exlabel:`ex_image-diffusion-thresholding`
1. **高斯类别上的引导。** ● 取本节的高斯类别：类别 $c$ 服从
   $\mathcal{N}(\boldsymbol{\mu}_c, s^2 \mathbf{I})$，所有图像服从
   $\mathcal{N}(\mathbf{0}, S^2 \mathbf{I})$ 且 $S^2 > s^2$，在线性路径上加噪。
    1. 推导正文中 $t = 0$ 处倾斜高斯的逆方差和均值。然后证明在每个 $t$ 处引导分数
       $\gamma \nabla \log p_t(\mathbf{x} \mid c) + (1 - \gamma) \nabla \log p_t(\mathbf{x})$
       是某个高斯的分数，求出其方差，并证明它恰好在 $\gamma > S^2/(S^2 - s^2)$ 时在 $t = 1$ 附近降到 $t^2$ 以下。
    1. 在一维情形，$\mu_c = 1$、$s^2 = 0.25$、$S^2 = 2$，引导速度在每个 $t$ 处都是 $x$ 的仿射函数。写出均值和方差的 ODE，从 $t = 0.999$ 处的 $\mathcal{N}(0, 1)$ 积分到 $t = 0$，$\gamma \in \{1, 2, 4\}$，并核对正文在 $\gamma = 4$ 处的端点（均值 1.23，标准差 0.02）。把每个端点与 $t = 0$ 处的倾斜高斯比较，并用正文中的界限解释差异。
    1. :numref:`sec_gan_conditional` 中练习 :exref:`ex_conditional-biggan-s-truncation-trick` 的截断技巧，应用于生成器 $\boldsymbol{\mu}_c + s \mathbf{z}$，以及在温度 $T < 1$ 下从 $p(\mathbf{x} \mid c)^{1/T}$ 采样，也会使类别变窄。三个方法中哪个同样移动了类别均值，为什么？
   :exlabel:`ex_image-diffusion-gaussian-guidance`

[Discussions](https://d2l.discourse.group/t/36822)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §17.4]{.kicker}

图像扩散：架构、评估与引导<br>**多尺度 U-Net · 时间与类别条件 · EMA 权重 · Fréchet 距离与 1/n 下限 · 无分类器引导（CFG)**
:::
:::

::: {.slide title="把扩散从二维平面缩放到 784 维图像"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 多分辨率 U-Net：** 高噪声（$t \to 1$）下的全局 $28 \times 28$ 感受野，低噪声（$t \to 0$）下的全分辨率跳跃连接。
- **2. 权重 EMA 与标签丢弃：** EMA 抑制小批量 SGD 噪声；$10\%$ 随机标签丢弃在一个网络中同时训练条件场和无条件场。
- **3. 校准的 FD 与无分类器引导（CFG）：** 把 $5{,}000$ 个样本与 $1/n$ 的真实对真实下限对照，并在尺度 $\gamma$ 下从 $\mathbf{u}_\varnothing$ 外推到 $\mathbf{u}_c$。
:::

::: {.col .fig .big}
@fig:ch17-diff-scaling-4pillars
:::
:::
:::

::: {.slide title="以时间和类别为条件的去噪 U-Net"}
[多分辨率骨干]{.kicker}

一叠全分辨率 $3 \times 3$ 卷积需要 $14$ 层才能让一个像素的感受野覆盖 $28$ 像素。**U-Net**（Ronneberger 等人，2015；Ho 等人，2020）把粗糙的全局上下文与精细的空间跳跃连接结合起来：

::: {.cols .vc}
::: {.col}
- **编码器–解码器层次结构：** 两个步幅为 2 的卷积把分辨率减半两次（$28 \times 28 \to 14 \times 14 \to 7 \times 7$），同时把通道数翻倍（$64 \to 128$），从而使瓶颈处的 $3 \times 3$ 核能看到图像的大部分。
- **全分辨率跳跃连接：** 把编码器特征图拼接给解码器各阶段，保留 $7 \times 7$ 瓶颈会模糊的锐利边缘。
- **逐块条件（`UNetBlock`）：** GroupNorm（8 组，避免跨噪声水平批混合）+ SiLU + $3 \times 3$ 卷积，把时间加标签嵌入的线性投影作为每通道偏置加入。
:::

::: {.col .fig}
![](../img/mdl-diffusion-unet.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="参数在哪里 vs 计算花在哪里" layout="tight"}
[U-Net 的系统画像]{.kicker}

::: {.cols .vc}
::: {.col}

- **低分辨率承载容量：** $14 \times 14$ 和 $7 \times 7$ 阶段持有 **$1.20\text{M}$ 参数的 $80\%$**（$7 \times 7$ 瓶颈占 $38\%$，却只占 $8\%$ 的计算量）。
- **全分辨率主导算术：** $28 \times 28$ 块持有 $18\%$ 的权重，却消耗 **$266\text{M}$ MACs 的 $57\%$**（每单位权重的计算量约为 $7 \times 7$ 的 $15$ 倍）。
:::

::: {.col .fig}
@fig:ch17-diff-unet-profile
:::
:::
:::

::: {.slide title="参数在哪里 vs 计算花在哪里（代码）" layout="tight"}
[U-Net 的系统画像]{.kicker}

@image-diffusion-skips-resolutions-and-the-time-embedding-3

:::

::: {.slide title="经随机标签丢弃的联合条件化"}
[一个网络，两个向量场]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathcal{L}(\boldsymbol\theta) = \mathbb{E}_{\mathbf{x}_0, c, t, \boldsymbol\epsilon}\Big[\big\|\mathbf{u}_{\boldsymbol\theta}\big((1-t)\mathbf{x}_0 + t\boldsymbol\epsilon,\; t,\; \tilde{c}\big) - (\boldsymbol\epsilon - \mathbf{x}_0)\big\|^2\Big]$$

- **空标签记号（$\varnothing = 10$）：** 在每批 $128$ 张图像中，$10\%$ 的类别标签被随机替换为 $\varnothing = 10$，即 $11 \times$ `emb_dim` 标签嵌入表的第 11 行。
- **共享表示：** 一个 U-Net 同时学习类别条件速度 $\mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t, c)$（$90\%$）和无条件速度 $\mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t, \varnothing)$（$10\%$），零参数开销。
:::

::: {.col .fig}
@fig:ch17-diff-label-dropout
:::
:::
:::

::: {.slide title="图像扩散中的训练代价 vs 采样代价"}
[训练动态与计算预算]{.kicker}

我们用 Adam 训练 $1.2\text{M}$ 参数的 U-Net（$\text{lr} = 10^{-3}$，批量 $128$，EMA 半衰期 $1{,}000$），共 $15{,}000$ 次更新：

::: {.cols .vc}
::: {.col}
- **快速收敛到速度下限：** 每像素速度 MSE 在前 $1{,}000$ 步内从 $\approx 0.50$ 降到 $\approx 0.20$，并在条件方差下限处平台化。
- **为什么采样可能比训练更贵：** $15{,}000$ 次更新处理 $1.92\text{M}$ 张训练图像（$\approx 5.8\text{M}$ 次前向等价传播），而生成本节 $5{,}000$ 张图像的评估集需要 **$\approx 20\text{M}$ 次 U-Net 求值**（约为训练算术量的 $3.5$ 倍）。
:::

::: {.col .fig}
@!image-diffusion-one-trainer-2
:::
:::
:::

::: {.slide title="50 步生成类别条件的服装"}
[欧拉 ODE 采样]{.kicker}

用 $50$ 个欧拉步（线性路径上的 `ode_sample`）积分 EMA U-Net 速度场，生成 $40$ 张类别条件的服装（每列一个类别）：

@!image-diffusion-one-trainer-3
:::

::: {.slide title="由粗到细的轨迹：形状早、细节晚"}
[沿时间检查隐含的干净图像]{.kicker}

速度隐含一个干净图像的后验均值 $\hat{\mathbf{x}}_0(\mathbf{x}_t) = \mathbf{x}_t - t\,\mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t, c)$；前向加噪（第 1–2 行）与 50 步反向轨迹（第 3 行）的对比显示了结构何时形成：

::: {.cols .vc}
::: {.col}
- **在纯噪声（$t = 1.0$）：** 只知标签 *"Ankle boot"* 时，MSE 最优的预测 $\hat{\mathbf{x}}_0$ 是模糊的类别均值短靴（$\textrm{RMS} = 0.07$，相对类别均值）。
- **轮廓在 $t = 0.6$ 前定形：** 即使状态 $\mathbf{x}_{0.6}$ 有 $60\%$ 高斯噪声，$\hat{\mathbf{x}}_0$ 已经锁定最终样本的轮廓（$\textrm{RMS} \le 0.14$，相对完成的 $t = 0$ 样本）。
- **后段步（$t < 0.4$）：** 精修高频边缘、明暗和纹理。
:::

::: {.col .fig}
@!image-diffusion-one-trainer-4
:::
:::
:::

::: {.slide title="模型权重的指数移动平均（EMA）"}
[稳定随机梯度迭代]{.kicker}

::: {.cols .vc}
::: {.col}
$$\bar{\boldsymbol\theta}_k = \beta_{\textrm{EMA}}\,\bar{\boldsymbol\theta}_{k-1} + (1 - \beta_{\textrm{EMA}})\,\boldsymbol\theta_k, \qquad \beta_{\textrm{EMA}} = 2^{-1 / n_{1/2}}$$

- **半衰期参数化（$n_{1/2} = 1{,}000$）：** $1{,}000$ 次更新之前的权重只带当前迭代一半权重（$\beta_{\textrm{EMA}} \approx 0.9993$），从而抑制随机小批次 $(t, \boldsymbol\epsilon)$ 的抖动。
- **把 $n_{1/2}$ 与预算匹配：** 太短保留 SGD 噪声；太长则拖入欠拟合的早期权重。
:::

::: {.col .fig}
@fig:ch17-diff-ema-smoothing
:::
:::
:::

::: {.slide title="评估样本分布：Fréchet 距离"}
[分类器特征中的 Wasserstein-2 距离]{.kicker}

像素空间的欧氏距离无法度量感知质量（把一只运动鞋移动 2 像素就产生巨大的 $L_2$ 误差）。**Fréchet 距离（FD）**（Heusel 等人，2017）把高斯分布 $\mathcal{N}(\boldsymbol\mu_p, \boldsymbol\Sigma_p)$ 和 $\mathcal{N}(\boldsymbol\mu_q, \boldsymbol\Sigma_q)$ 拟合到领域分类器（`FeatureCNN`，约 $93\%$ 测试准确率）提取的 $128$ 维特征上：

$$\mathrm{FD}(p, q) = \underbrace{\|\boldsymbol\mu_p - \boldsymbol\mu_q\|^2}_{\text{mean shift (e.g., class skew)}} + \underbrace{\operatorname{tr}\!\Big(\boldsymbol\Sigma_p + \boldsymbol\Sigma_q - 2\big(\boldsymbol\Sigma_p^{1/2}\boldsymbol\Sigma_q\boldsymbol\Sigma_p^{1/2}\big)^{1/2}\Big)}_{\text{covariance mismatch (e.g., mode collapse or blur)}}$$

@image-diffusion-fr-chet-distance-in-learned-features-2
:::

::: {.slide title="校准 FD：1/n 有限样本下限" layout="tight"}
[为什么原始 FD 数值需要参考尺度]{.kicker}

::: {.cols .vc}
::: {.col}

- **为什么不相交的真实集合得分 $> 0$：** 样本协方差波动 $O(1/\sqrt{n})$，通过 $(\boldsymbol\Sigma_p^{1/2}\boldsymbol\Sigma_q\boldsymbol\Sigma_p^{1/2})^{1/2}$ 产生向上的 $+O(1/n)$ 偏差。
- **两条铁律：** (1) 绝不在不同样本数 $n$ 之间比较 FD（真实下限从 $n = 1{,}000$ 的 $0.87$ 降到 $n = 5{,}000$ 的 $0.17$，下降 $5$ 倍）；(2) 忽略小于多随机种子噪声下限（$\pm 0.05$，$n = 5{,}000$）的差异。
:::

::: {.col .fig}
@fig:ch17-diff-fd-floor
:::
:::
:::

::: {.slide title="校准 FD：1/n 有限样本下限（代码）" layout="tight"}
[为什么原始 FD 数值需要参考尺度]{.kicker}

@image-diffusion-reading-the-number-1

:::

::: {.slide title="配对消融：EMA 权重 vs 1,000 步链"}
[在共享噪声上度量 EMA 与步数]{.kicker}

在三次共享抽取的 $5{,}000$ 个噪声张量上：EMA 权重（`ema`）和原始最终迭代（`net`）各用 50 个欧拉步，以及 1,000 步祖先 VP 步（经 `make_pred`）：

@image-diffusion-reading-the-number-3

- **EMA 提供约 $+0.5$ FD 的巨大增益：** 每次抽取中，原始最终权重得分约 $1.3$–$1.5$，而 EMA 约 $0.8$；EMA 在不同噪声种子间仅变动 $\pm 0.02$。
- **1,000 步祖先链增益约 $0.15$ FD：** 以 **50 个欧拉步计算量的 $20$ 倍** 达到约 $0.65$ FD（由此引出 §{sec_diffusion-samplers} 中的快速高阶求解器）。
:::

::: {.slide title="分数上的贝叶斯法则与分类器引导"}
[把生成推向某个类别]{.kicker}

我们如何比标准条件分布 $p_t(\mathbf{x} \mid c)$ 更强地把样本推向类别 $c$？在噪声水平 $t$ 处写出贝叶斯法则，$p_t(\mathbf{x} \mid c) = p_t(\mathbf{x})\,p_t(c \mid \mathbf{x}) / p(c)$，再取 $\nabla_{\mathbf{x}} \log(\cdot)$，先验 $p(c)$ 就被消掉了：

$$\nabla_{\mathbf{x}} \log p_t(\mathbf{x} \mid c) = \nabla_{\mathbf{x}} \log p_t(\mathbf{x}) + \nabla_{\mathbf{x}} \log p_t(c \mid \mathbf{x})$$

- **分类器引导（Dhariwal & Nichol, 2021）：** 用一个**引导尺度** $\gamma \ge 0$ 放大外部噪声感知分类器 $p_{\boldsymbol\phi}(c \mid \mathbf{x}, t)$ 的对数似然梯度：
  $$\tilde{\mathbf{s}}(\mathbf{x}, t, c) = \nabla_{\mathbf{x}} \log p_t(\mathbf{x}) + \gamma\,\nabla_{\mathbf{x}} \log p_{\boldsymbol\phi}(c \mid \mathbf{x}, t)$$
- **外部分类器引导的缺点：** 需要在所有 $t \in [0, 1]$ 上训练一个单独的条件于噪声的分类器 $p_{\boldsymbol\phi}(c \mid \mathbf{x}_t, t)$，且上升 $\nabla_{\mathbf{x}} \log p_{\boldsymbol\phi}$ 可能利用对抗性分类器方向。
:::

::: {.slide title="无分类器引导（CFG）：隐式操控"}
[消除外部分类器]{.kicker}

::: {.cols .vc}
::: {.col}
$$\tilde{\mathbf{u}}(\mathbf{x}, t, c) = \mathbf{u}_{\boldsymbol\theta}(\mathbf{x}, t, \varnothing) + \gamma\,\big(\mathbf{u}_{\boldsymbol\theta}(\mathbf{x}, t, c) - \mathbf{u}_{\boldsymbol\theta}(\mathbf{x}, t, \varnothing)\big)$$

- **隐式的贝叶斯分类器梯度（Ho & Salimans, 2022）：** 逆转贝叶斯法则，使 $\nabla_{\mathbf{x}}\log p_t(c \mid \mathbf{x}) = \mathbf{s}_c(\mathbf{x}, t) - \mathbf{s}_\varnothing(\mathbf{x}, t)$。
- **普适的词典不变性：** 因为 $(1 - \gamma) + \gamma = 1$，完全相同的线性外推到 $\hat{\mathbf{x}}_0$、$\hat{\boldsymbol\epsilon}$、$\hat{\mathbf{v}}$、分数和速度预测。
:::

::: {.col .fig}
@fig:ch17-diff-cfg-derivation
:::
:::
:::

::: {.slide title="CFG 的几何与批量实现"}
[外推到条件均值之外]{.kicker}

对于 $\gamma > 1$，$\hat{\mathbf{x}}_0^\gamma = \hat{\mathbf{x}}_0^\varnothing + \gamma(\hat{\mathbf{x}}_0^c - \hat{\mathbf{x}}_0^\varnothing)$ 外推到类别后验均值之外：

::: {.cols .vc}
::: {.col}
@image-diffusion-classifier-free-guidance

- **每步加倍批次：** 对于 $\gamma \neq 1$，`cfg` 把 $[\mathbf{x}, \mathbf{x}]$ 与标签 $[c, \varnothing]$ 拼接，使每步计算量加倍（50 个欧拉步共 $100$ 次 U-Net 前向）。
:::

::: {.col .narrow}
![](../img/mdl-diffusion-guidance.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="引导的权衡：多样性 vs 典型性"}
[每个引导尺度 γ 5,000 个样本，共享噪声]{.kicker}

引导以覆盖（FD）换类别遵循：

::: {.cols .vc}
::: {.col}
@!image-diffusion-classifier-free-guidance-1
:::

::: {.col}
- **$\gamma = 0$：** 一致率在随机水平（10%），FD 接近 $2.7$。
- **$\gamma \approx 1$：** FD 最低（约 $0.8$）；一致率接近 $90\%$，接近特征网络在真实测试图像上的 $93\%$。
- **$\gamma \ge 3$：** 一致率超过 $99\%$，但 FD 升到 $4$–$6$，样本坍缩到类别原型上。
:::
:::
:::

::: {.slide title="可视化无条件（γ = 0）与引导（γ = 4）" layout="tight"}
[规范原型与模糊样本]{.kicker}

$\gamma = 0$（左）与 $\gamma = 4$（右）下相同的 $40$ 个初始噪声，说明了为什么人们尽管 FD 更差仍常偏好高 $\gamma$：

::: {.cols}
::: {.col .fig}
@!image-diffusion-classifier-free-guidance-2[out=1]
:::

::: {.col .fig}
@!image-diffusion-classifier-free-guidance-2[out=2]
:::
:::
:::

::: {.slide title="诊断无条件（γ = 0）FD 恶化" layout="code"}
[类别偏斜与类内样本质量]{.kicker}

为什么无条件 FD（$\gamma = 0$，$\mathrm{FD} \approx 2.75$）比条件 FD（$\gamma = 1$，$\mathrm{FD} \approx 0.82$）高三倍多？我们检验偏斜的类别比例能否解释这一差距：

@!image-diffusion-classifier-free-guidance-3

- **类别偏斜只占差距不到六分之一：** 尽管 $\gamma = 0$ 多生产套头衫（$13\%$–$14\%$）而少生产凉鞋（$6\%$–$7\%$），把 $5{,}000$ 张真实图像按该偏斜直方图重采样，真实 FD 只上升 $0.2$–$0.3$（从 $0.19$ 到 $0.4$–$0.5$）。
- **真正的原因（差距的六分之五以上）：** 只在 $10\%$ 的小批次上训练、没有类别提示的 $\mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t, \varnothing)$ 产生更多模糊、混合的服装——且其误差以权重 $(1 - \gamma)$ 进入每个引导步。
:::

::: {.slide title="理论：为什么引导 ODE 轨迹越过倾斜"}
[高斯类别上的精确分析]{.kicker}

::: {.cols .vc}
::: {.col}
$$\frac{1}{v} = \frac{\gamma}{s^2} - \frac{\gamma - 1}{S^2} > \frac{1}{s^2}, \qquad \boldsymbol\mu_{\textrm{tilt}} = \frac{\gamma v}{s^2}\,\boldsymbol\mu_c$$

- **静态倾斜与动态 ODE 越冲（$\mu_c = 1, s = 0.5, S^2 = 2, \gamma = 4$）：**
  - 静态 $t = 0$ 倾斜密度 $\tilde{p}_0 \propto p_0^{1-\gamma}p_0(\cdot \mid c)^\gamma$ 把宽度缩小 $2\times$（$0.50 \to 0.26$），均值移到 $1.10$。
  - 从 $t = 1 \to 0$ 积分引导 ODE 把宽度缩小 **约 $23\times$ 到 $0.02$**，均值移到 $1.23$。
:::

::: {.col .fig}
@fig:ch17-diff-guided-overshoot
:::
:::
:::

::: {.slide title="为什么高噪声引导破坏曲率界限"}
[路径不一致与现代补救]{.kicker}

::: {.cols .vc}
::: {.col}
- **高斯卷积曲率上限：** 任何有效的边际密度 $p_t = p_0 * \mathcal{N}(\mathbf{0}, \sigma_t^2\mathbf{I})$ 都满足 $-\nabla^2\log p_t(\mathbf{x}) \preceq (1/\sigma_t^2)\mathbf{I}$。
- **高噪声处的违反：** 当 $\gamma > S^2/(S^2 - s^2) = 8/7$ 时，引导精度 $1/v_t$ 在 $t = 1$ 附近超过 $1/t^2$（在 $\gamma = 4$ 时于 $t \in (0.24, 1]$ 上违反界限）。
- **现代补救：** 只在中间 **引导区间** 内施加 $\gamma > 1$（Kynkäänniemi 等人，2024），或对一个更弱的条件模型使用 **autoguidance**（Karras 等人，2024）。
:::

::: {.col .fig .big}
@fig:ch17-diff-curvature-ceiling
:::
:::
:::

::: {.slide title="概念检查：感受野、FD 下限与 CFG"}
[检查你的理解]{.kicker}

检验你对 U-Net 设计、Fréchet 距离校准和无分类器引导的掌握：

1. **U-Net 下采样与感受野：** 每个 $3 \times 3$ 卷积把像素的感受野扩大 $2$ 像素（$k$ 层后为 $1 + 2k$）。全分辨率覆盖 $28$ 像素、以及在 $7 \times 7$ 瓶颈处，各需要多少层 $k$？
2. **跨样本数的 FD 比较：** 模型 A 在 $n = 1{,}000$ 张图像上得 $\mathrm{FD} = 0.85$；模型 B 在 $n = 5{,}000$ 张图像上得 $\mathrm{FD} = 0.80$（使用同一个 `FeatureCNN`）。哪个模型更接近真实分布？
3. **高斯引导计算：** 在引导尺度 $\gamma = 2$ 下，类别 $\mathcal{N}(1, 0.5^2)$ 位于 $\mathcal{N}(0, 2)$ 内，静态倾斜方差 $v$、标准差 $\sqrt{v}$ 和均值各是多少？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 在 $28 \times 28$ 处，$1 + 2k \ge 28 \implies \mathbf{k = 14}$ 层。在 $7 \times 7$ 处（每站点覆盖一个 $4 \times 4$ 块），$1 + 2k \ge 7 \implies \mathbf{k = 3}$ 层。
2. **模型 A 好得多：** 在 $n = 1{,}000$ 时，真实对真实的参考下限约 $0.87$，故模型 A（$0.85$）与真实数据无异。在 $n = 5{,}000$ 时，真实下限约 $0.17$，故模型 B（$0.80$）几乎高出下限 $5$ 倍。
3. $1/v = \gamma/s^2 - (\gamma - 1)/S^2 = 2/0.25 - 1/2 = 7.5 \implies v = 2/15 \approx 0.133$（**宽度 $\sqrt{v} \approx \mathbf{0.37} < 0.5$**），且 **$\text{mean} = \gamma v / s^2 = 2(2/15)/0.25 \approx \mathbf{1.07} > 1$**。
:::
:::

::: {.slide title="小结：图像扩散、评估与引导"}
[要点]{.kicker}

| 组件 | 机制 / 公式 | 在 Fashion-MNIST 上的量化发现 | 最佳实践准则 |
| :--- | :--- | :--- | :--- |
| **去噪 U-Net** | $28 \to 14 \to 7$ 编码器–解码器 + 跳跃连接 | 低分辨率占 $80\%$ 参数；$28 \times 28$ 占 $57\%$ MACs | 把通道容量放在低分辨率；使用 GroupNorm |
| **权重 EMA** | $\bar{\boldsymbol\theta} \leftarrow \bar{\boldsymbol\theta} + (1 - 2^{-1/n_{1/2}})(\boldsymbol\theta - \bar{\boldsymbol\theta})$ | 相对最终迭代 **降低 FD $0.4$–$0.6$** | 始终从 EMA 权重采样（$n_{1/2} \approx 10^3$–$10^4$） |
| **Fréchet 距离（FD）** | $\|\boldsymbol\mu_p - \boldsymbol\mu_q\|^2 + \operatorname{tr}(\boldsymbol\Sigma_p + \boldsymbol\Sigma_q - 2(\boldsymbol\Sigma_p^{1/2}\boldsymbol\Sigma_q\boldsymbol\Sigma_p^{1/2})^{1/2})$ | 真实下限从 $0.87$（$1\text{k}$）降到 $0.17$（$5\text{k}$），降 $5$ 倍 | 始终报告样本数 $n$ 与真实对真实下限 |
| **标签丢弃** | 把标签 $c \leftarrow \varnothing$，概率 $p_{\textrm{drop}} = 0.1$ | 联合训练 $\mathbf{u}_c$（$90\%$）与 $\mathbf{u}_\varnothing$（$10\%$） | $p_{\textrm{drop}} \in [0.1, 0.2]$ 即可提供无条件基线 |
| **无分类器引导** | $\tilde{\mathbf{u}} = \mathbf{u}_\varnothing + \gamma(\mathbf{u}_c - \mathbf{u}_\varnothing)$ | $\gamma = 1.25$ 在 FD 持平下把一致率 $89\% \to 94\%$ | 分布 FD 用温和 $\gamma \approx 1.25$；典型性用 $\gamma > 2$ |
:::
