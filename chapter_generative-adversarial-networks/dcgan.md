# 对抗式图像生成
:label:`sec_dcgan`

:numref:`sec_basic_gan` 中的多层感知机生成了可辨认的 $28 \times 28$ Fashion-MNIST 剪影，但由于全连接层忽略空间局部性，其纹理较为粗糙。生成一幅 $64 \times 64$ 的 RGB 图像需要从 100 维潜向量产生 $12{,}288$ 个像素值。由此产生两个问题：

1. 什么样的卷积架构能在对抗式图像生成中稳定训练？
2. 在没有似然可用的情况下，如何定量地评估和比较图像生成器？

卷积生成器与判别器借助 :citet:`Radford.Metz.Chintala.2015` 提出的深度卷积 GAN（DCGAN）首次将 GAN 扩展到自然图像。虽然扩散模型（:numref:`chap_diffusion`）此后已成为通用图像合成的主流方法，但卷积判别器和特征空间评估指标仍然是现代图像分词器与一步蒸馏生成器的核心（:numref:`sec_gan_beyond`）。

在本节中，我们在包含 40,597 个 $64 \times 64$ 宝可梦精灵图的数据集上训练。我们首先实现经典的 2015 年 DCGAN 架构，然后构建一个受 R3GAN :cite:`Huang.Gokaslan.Kuleshov.ea.2024` 启发的极简无归一化卷积骨干网络。通过在三种目标下训练该无归一化骨干网络（无惩罚的经典 logistic 损失、带 $R_1 + R_2$ 惩罚的经典 logistic 损失，以及带 $R_1 + R_2$ 惩罚的相对论配对损失），我们检验零中心梯度惩罚（:numref:`sec_gan_convergence`）能否取代批量归一化和其他架构性启发式方法。随后我们实现标准的特征空间评估指标，即 Fréchet 距离（FID）、Kernel Inception 距离（KID）以及 $k$-NN 精确率与召回率，并考察潜空间插值与判别器过拟合。

```{.python .input #dcgan-setup}
%%tab jax
# Deterministic GPU kernels; JAX reads XLA_FLAGS once, before the imports
import os
os.environ['XLA_FLAGS'] = (os.environ.get('XLA_FLAGS', '') +
                           ' --xla_gpu_deterministic_ops=true').strip()
```

```{.python .input #dcgan-adversarial-image-generation}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #dcgan-adversarial-image-generation}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #dcgan-adversarial-image-generation-1}
%%tab pytorch
import torchvision
```

## DCGAN 架构

DCGAN :cite:`Radford.Metz.Chintala.2015` 保留了 :numref:`sec_basic_gan` 中经典的非饱和 logistic 目标，并通过一组架构约定来稳定卷积训练：

- 生成器中的空间上采样使用*转置卷积*（分数步幅卷积），而判别器中的下采样使用带步幅的卷积而非汇聚层。
- 除生成器输出层和判别器输入层之外，每次卷积之后都应用*批量归一化*。
- 生成器使用 ReLU 隐藏激活和 $\tanh$ 输出激活（对应 $[-1, 1]$ 中的像素值），而判别器全程使用 leaky ReLU（$\text{slope} = 0.2$）以避免零梯度死区。
- 权重从 $\mathcal{N}(0, 0.02^2)$ 初始化，Adam 使用减小的动量 $\beta_1 = 0.5$。

### 宝可梦精灵图数据集

我们的数据集包含来自 [pokemondb.net](https://pokemondb.net/sprites) 的 721 种宝可梦共 40,597 张 RGB 精灵图，缩放到 $64 \times 64$ 并缩放至 $[-1, 1]$。由于整个数据集可以放入内存，`load_pokemon` 会将其解码为单个张量。

```{.python .input #dcgan-the-pokemon-sprites-1}
%%tab pytorch
#@save
d2l.DATA_HUB['pokemon'] = (d2l.DATA_URL + 'pokemon.zip',
                           'c065c0e2593b8b161a2d7873e42418bf6a21106c')

#@save
def load_pokemon(resolution=64):
    """All Pokemon sprites as one (n, 3, h, w) tensor in [-1, 1]."""
    import warnings
    transform = torchvision.transforms.Compose([
        torchvision.transforms.Resize((resolution, resolution)),
        torchvision.transforms.PILToTensor()])
    dataset = torchvision.datasets.ImageFolder(
        d2l.download_extract('pokemon'), transform=transform)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=512, num_workers=d2l.get_dataloader_workers())
    with warnings.catch_warnings():  # palette sprites with transparency
        warnings.filterwarnings('ignore', message='Palette images')
        return torch.cat([X for X, _ in loader]).float() / 127.5 - 1

images = load_pokemon()
images.shape
```

```{.python .input #dcgan-the-pokemon-sprites-1}
%%tab jax
#@save
d2l.DATA_HUB['pokemon'] = (d2l.DATA_URL + 'pokemon.zip',
                           'c065c0e2593b8b161a2d7873e42418bf6a21106c')

#@save
def load_pokemon(resolution=64):
    """All Pokemon sprites as one (n, h, w, 3) array in [-1, 1]."""
    import warnings
    from PIL import Image
    data_dir = d2l.download_extract('pokemon')
    files = sorted(os.path.join(root, f)
                   for root, _, names in os.walk(data_dir) for f in names
                   if f.lower().endswith(('.png', '.jpg', '.jpeg')))
    def load(path):
        img = Image.open(path).convert('RGB')
        return np.asarray(img.resize((resolution, resolution), Image.BILINEAR),
                          dtype=np.float32)
    with warnings.catch_warnings():  # palette sprites with transparency
        warnings.filterwarnings('ignore', message='Palette images')
        return np.stack([load(f) for f in files]) / 127.5 - 1

images = load_pokemon()
images.shape
```

一个固定的排列将十分之一的图像留出，它们从不用于训练。它们是给生成图像打分所用的真实样本，并能显示评价器对其训练图像的评分是否高于未见过的图像。划分按图像进行而非按物种进行，因此同一物种的不同形态可能分处两侧，而复制训练精灵图的生成器也可能恰好落在其某个保留形态附近。

```{.python .input #dcgan-the-pokemon-sprites-2}
%%tab pytorch
device = d2l.try_gpu()
perm = np.random.default_rng(12345).permutation(len(images))
n_holdout = len(images) // 10
train_imgs = images[perm[n_holdout:]].to(device)
holdout_imgs = images[perm[:n_holdout]].to(device)
print(f'{len(train_imgs)} training and {len(holdout_imgs)} held-out images')
d2l.show_images(train_imgs[:20].cpu().permute(0, 2, 3, 1) / 2 + 0.5,
                num_rows=4, num_cols=5);
```

```{.python .input #dcgan-the-pokemon-sprites-2}
%%tab jax
perm = np.random.default_rng(12345).permutation(len(images))
n_holdout = len(images) // 10
train_imgs = jnp.asarray(images[perm[n_holdout:]])
holdout_imgs = jnp.asarray(images[perm[:n_holdout]])
print(f'{len(train_imgs)} training and {len(holdout_imgs)} held-out images')
d2l.show_images(np.asarray(train_imgs[:20]) / 2 + 0.5,
                num_rows=4, num_cols=5);
```

### 转置卷积与批量归一化

为了将 100 通道的 $1 \times 1$ 特征图上采样为 $64 \times 64$ 的图像，DCGAN 使用*转置卷积*（:numref:`sec_transposed_conv`）。卷积核大小为 $k$、步幅为 $s$、填充为 $p$ 的转置卷积将 $n \times n$ 的空间网格映射为边长如下的输出

$$s(n - 1) + k - 2p.$$

当 $k = 4, s = 2, p = 1$ 时，每层将空间分辨率加倍（$n \to 2n$）；对于初始层（$k = 4, s = 1, p = 0$），$1 \times 1$ 的输入扩展为 $4 \times 4$。反过来，$k = 4, s = 2, p = 1$ 的带步幅卷积将空间分辨率减半。

如 :numref:`fig_gan_dcgan` 所示，DCGAN 生成器在 $1 \to 4 \to 8 \to 16 \to 32 \to 64$ 的分辨率上串联五个转置卷积，在每个阶段将通道宽度减半，最后输出 3 个 RGB 通道。判别器用带步幅的卷积镜像这一层级结构，直至单个 $1 \times 1$ 的 logit。

![DCGAN 架构 :cite:`Radford.Metz.Chintala.2015`（基准通道宽度 512，$4 \times 4$ 卷积核）。生成器通过转置卷积将 100 维潜向量映射为 $64 \times 64$ 的 RGB 图像；评价器用带步幅的卷积逆转这一层级。除生成器输出层和评价器输入块外，每个块都使用批量归一化。](../img/mdl-gan-dcgan.svg)
:label:`fig_gan_dcgan`

```{.python .input #dcgan-generator-1}
%%tab pytorch
def G_block(c_in, c_out, stride=2, padding=1):
    """Transposed convolution (kernel 4), batch norm, ReLU."""
    return nn.Sequential(
        nn.ConvTranspose2d(c_in, c_out, 4, stride, padding, bias=False),
        nn.BatchNorm2d(c_out), nn.ReLU())

def D_block(c_in, c_out, norm=True):
    """Strided convolution (kernel 4), batch norm, leaky ReLU."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 4, 2, 1, bias=False),
        nn.BatchNorm2d(c_out) if norm else nn.Identity(), nn.LeakyReLU(0.2))
```

```{.python .input #dcgan-generator-1}
%%tab jax
conv_init = nnx.initializers.normal(0.02)  # DCGAN: kernels from N(0, 0.02^2)

def bn_scale_init(key, shape, dtype=jnp.float32):
    return 1 + 0.02 * jax.random.normal(key, shape, dtype)  # N(1, 0.02^2)

def batch_norm(c, rngs):
    # Running averages decay 0.9; the variance is computed in two passes
    return nnx.BatchNorm(c, momentum=0.9, use_fast_variance=False,
                         scale_init=bn_scale_init, rngs=rngs)

def G_block(c_in, c_out, rngs, stride=2, padding='SAME'):
    """Transposed convolution (kernel 4), batch norm, ReLU."""
    return nnx.Sequential(
        nnx.ConvTranspose(c_in, c_out, (4, 4), strides=(stride, stride),
                          padding=padding, use_bias=False,
                          kernel_init=conv_init, rngs=rngs),
        batch_norm(c_out, rngs), nnx.relu)

def D_block(c_in, c_out, rngs, norm=True):
    """Strided convolution (kernel 4), batch norm, leaky ReLU."""
    return nnx.Sequential(
        nnx.Conv(c_in, c_out, (4, 4), strides=(2, 2), padding='SAME',
                 use_bias=False, kernel_init=conv_init, rngs=rngs),
        batch_norm(c_out, rngs) if norm else (lambda x: x),
        lambda x: nnx.leaky_relu(x, 0.2))
```

堆叠四个 `G_block` 阶段，再加上一个转置卷积和 `tanh`，
便构成 `net_G`；而四个 `D_block` 阶段（第一个块省略批量归一化）
加一个 $4 \times 4$ 卷积构成 `net_D`；在两个 100 维潜向量上执行
一次前向传播即可验证它们的输出形状：

```{.python .input #dcgan-generator-3}
%%tab pytorch
torch.manual_seed(0)
net_G = nn.Sequential(                                   # (100,)
    nn.Unflatten(1, (100, 1, 1)),                        # (100, 1, 1)
    G_block(100, 512, stride=1, padding=0),              # (512, 4, 4)
    G_block(512, 256), G_block(256, 128), G_block(128, 64),  # (64, 32, 32)
    nn.ConvTranspose2d(64, 3, 4, 2, 1, bias=False), nn.Tanh()).to(device)
net_D = nn.Sequential(                                   # (3, 64, 64)
    D_block(3, 64, norm=False),                          # (64, 32, 32)
    D_block(64, 128), D_block(128, 256), D_block(256, 512),  # (512, 4, 4)
    nn.Conv2d(512, 1, 4, bias=False)).to(device)         # (1, 1, 1)
X = net_G(torch.zeros(2, 100, device=device))
print(X.shape, net_D(X).shape)
```

```{.python .input #dcgan-generator-3}
%%tab jax
rngs = nnx.Rngs(0)
net_G = nnx.Sequential(                                  # (100,)
    lambda z: z.reshape(-1, 1, 1, 100),                  # (1, 1, 100)
    G_block(100, 512, rngs, stride=1, padding='VALID'),  # (4, 4, 512)
    G_block(512, 256, rngs), G_block(256, 128, rngs),
    G_block(128, 64, rngs),                              # (32, 32, 64)
    nnx.ConvTranspose(64, 3, (4, 4), strides=(2, 2), padding='SAME',
                      use_bias=False, kernel_init=conv_init, rngs=rngs),
    nnx.tanh)                                            # (64, 64, 3)
net_D = nnx.Sequential(                                  # (64, 64, 3)
    D_block(3, 64, rngs, norm=False),                    # (32, 32, 64)
    D_block(64, 128, rngs), D_block(128, 256, rngs),
    D_block(256, 512, rngs),                             # (4, 4, 512)
    nnx.Conv(512, 1, (4, 4), padding='VALID', use_bias=False,
             kernel_init=conv_init, rngs=rngs))          # (1, 1, 1)
X = net_G(jnp.zeros((2, 100)))
print(X.shape, net_D(X).shape)
```

### Training with the Classic Loss

:numref:`sec_basic_gan` 中的循环 `d2l.train_gan` 交替进行评价器的 logistic 回归步骤与生成器的非饱和步骤，可直接用于图像而无须改动。我们采用 DCGAN 设置，但使用更大的小批量，即 256 张图像而非论文中的 128 张：学习率 $2 \cdot 10^{-4}$，$\beta_1 = 0.5$，卷积核从 $\mathcal{N}(0, 0.02^2)$ 中抽取。批量归一化的缩放从 $\mathcal{N}(1, 0.02^2)$ 开始，偏置从零开始，与作者发布的代码一致。

```{.python .input #dcgan-training-with-the-classic-loss-1}
%%tab pytorch
def dcgan_init(module):
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(module.weight, 0, 0.02)
    elif isinstance(module, nn.BatchNorm2d):
        nn.init.normal_(module.weight, 1, 0.02)
        nn.init.zeros_(module.bias)

for net in (net_D, net_G):
    net.apply(dcgan_init)
dataset = torch.utils.data.TensorDataset(train_imgs)
# Sample whole minibatches of indices, so that the GPU tensor is indexed
# once per minibatch rather than once per image
sampler = torch.utils.data.BatchSampler(
    torch.utils.data.RandomSampler(dataset), 256, drop_last=True)
data_iter = torch.utils.data.DataLoader(dataset, sampler=sampler,
                                        batch_size=None)
```

```{.python .input #dcgan-training-with-the-classic-loss-1}
%%tab jax
# The training images from the host array: the loader keeps them there
data_iter = d2l.ArrayLoader((images[perm[n_holdout:]],), 256, shuffle=True,
                            drop_last=True, key=jax.random.key(3))
```

我们从生成器近期权重的平均值而非其最终权重进行采样。`EMA` 维护参数的指数加权移动平均，每一步之后按如下方式更新

$$\bar\theta \leftarrow \beta\, \bar\theta + (1 - \beta)\, \theta, \qquad \beta = 2^{-1/n_{1/2}},$$

从而每隔 $n_{1/2}$ 步，过去某一步的权重就减半，这就是*半衰期*。博弈的迭代点围绕均衡点旋转（:numref:`sec_gan_convergence`），因此它们的平均值比迭代点本身更接近均衡点。批量归一化统计量不是参数，平均值会从在线网络复制它们。这些副本属于在线权重而非平均权重，所以训练结束后我们要重新估计它们。

```{.python .input #dcgan-training-with-the-classic-loss-4}
%%tab pytorch
#@save
class EMA:
    """Exponential moving average of a model's parameters, given as a
    half-life in steps. Buffers such as batch-norm statistics are copied;
    the average is kept in evaluation mode."""
    def __init__(self, model, half_life):
        import copy  # the d2l library preamble does not import it
        self.model = copy.deepcopy(model).requires_grad_(False).eval()
        self.decay = 0.5 ** (1 / half_life)

    def update(self, model):
        with torch.no_grad():
            for avg, p in zip(self.model.parameters(), model.parameters()):
                avg.lerp_(p, 1 - self.decay)
            for avg, b in zip(self.model.buffers(), model.buffers()):
                avg.copy_(b)
```

```{.python .input #dcgan-training-with-the-classic-loss-4}
%%tab jax
#@save
class EMA:
    """Exponential moving average of a model's parameters, given as a
    half-life in steps. Other state such as batch-norm statistics is copied;
    the average is kept in evaluation mode."""
    def __init__(self, model, half_life):
        self.model = nnx.clone(model)
        self.model.eval()
        self.decay = 0.5 ** (1 / half_life)

    def update(self, model):
        self.average(self.model, model, self.decay)

    @staticmethod
    @nnx.jit
    def average(avg, model, decay):
        """Move the parameters of avg toward those of model, in place."""
        params = jax.tree.map(lambda a, p: decay * a + (1 - decay) * p,
                              nnx.state(avg, nnx.Param),
                              nnx.state(model, nnx.Param))
        nnx.update(avg, params, nnx.state(model, nnx.Not(nnx.Param)))
```

本节后面的运行对 32,000 张图像求平均，在批量大小 64 下对应 500 步的半衰期。在批量大小 256 下，同样的 32,000 张图像只需 125 步，不足本次运行 2,840 步（20 轮、每轮 142 步）的二十分之一。

打印出的评价器损失是 :numref:`sec_basic_gan` 中两个批量均值之和，在均衡点等于 $2 \log 2 \approx 1.39$；此时生成器的损失应为 $\log 2 \approx 0.69$。

```{.python .input #dcgan-training-with-the-classic-loss-2}
%%tab pytorch
ema = EMA(net_G, half_life=125)  # 32,000 images, as in the later runs
history = d2l.train_gan(net_D, net_G, data_iter, num_epochs=20,
                        latent_dim=100, lr_D=0.0002, lr_G=0.0002, seed=1,
                        ema=ema)
loss_D, loss_G = history[-1]
print(f'last epoch: loss_D {loss_D:.3f}, loss_G {loss_G:.3f}')
```

```{.python .input #dcgan-training-with-the-classic-loss-2}
%%tab jax
ema = EMA(net_G, half_life=125)  # 32,000 images, as in the later runs
history = d2l.train_gan(net_D, net_G, data_iter, num_epochs=20,
                        latent_dim=100, lr_D=0.0002, lr_G=0.0002, seed=1,
                        ema=ema)
loss_D, loss_G = history[-1]
print(f'last epoch: loss_D {loss_D:.3f}, loss_G {loss_G:.3f}')
```

下一个单元在训练模式下用 100 个新采样的潜码批次运行平均后的生成器，重新估计其批量归一化统计量。运行平均值每个批次以 0.1 的速率遗忘，因此复制的值只保留 $0.9^{100} \approx 3 \cdot 10^{-5}$ 的权重，也就是说几乎为零。

```{.python .input #dcgan-training-with-the-classic-loss-5}
%%tab pytorch
ema.model.train()  # batch-norm statistics for the averaged weights
with torch.no_grad():  # 100 batches; running averages forget at rate 0.1
    for _ in range(100):
        ema.model(torch.randn(256, 100, device=device))
ema.model.eval();
```

```{.python .input #dcgan-training-with-the-classic-loss-5}
%%tab jax
ema.model.train()  # batch-norm statistics for the averaged weights
# 100 batches; running averages forget at rate 0.1
for key in jax.random.split(jax.random.key(4), 100):
    ema.model(jax.random.normal(key, (256, 100)))
ema.model.eval()
```

我们在评估模式下采样，使每张图像只取决于其自身的潜码。

```{.python .input #dcgan-training-with-the-classic-loss-3}
%%tab pytorch
with torch.no_grad():
    fake = ema.model(torch.randn(20, 100, device=device))
d2l.show_images(fake.cpu().permute(0, 2, 3, 1) / 2 + 0.5,
                num_rows=4, num_cols=5);
```

```{.python .input #dcgan-training-with-the-classic-loss-3}
%%tab jax
fake = ema.model(jax.random.normal(jax.random.key(2), (20, 100)))
d2l.show_images(np.asarray(fake) / 2 + 0.5, num_rows=4, num_cols=5);
```

生成的精灵图在白色背景上展现出多样的轮廓和配色，不过纹理略显斑驳。值得注意的是，判别器损失（$\sim 0.25\text{--}0.45$）始终远低于 $2\log 2 \approx 1.39$，而没有引发模式塌缩。

## 无归一化骨干网络
:label:`subsec_gan_r3gan_principles`

在 DCGAN 之后的岁月里，大规模图像 GAN 积累了众多架构性稳定器（StyleGAN2 :cite:`Karras.Laine.Aittala.ea.2020` 组合了十种不同的技术）。R3GAN :cite:`Huang.Gokaslan.Kuleshov.ea.2024` 证明，一旦目标用 $R_1 + R_2$ 梯度惩罚和相对论配对损失加以正则化，那些特设的架构手段便可以去除。尤其是，使用 $R_1$ 和 $R_2$ 时省略判别器中的批量归一化至关重要，因为批量归一化会在小批量内耦合样本，使逐样本的输入梯度计算失效。

### 架构与扇入初始化

我们构建一个极简的卷积骨干网络（:numref:`fig_gan_backbone`），不使用归一化层，也没有输出 $\tanh$：

- 生成器将一个可学习的 $4 \times 4 \times 128$ 常量张量与 $z$ 的线性投影（$4 \times 4 \times 100$，外加在 :numref:`sec_gan_conditional` 中用于类别条件生成的可选额外通道）拼接，并通过双线性插值后接 $3 \times 3$ 卷积和 leaky ReLU（$\text{slope} = 0.2$）进行四次上采样（$4 \to 8 \to 16 \to 32 \to 64$）。双线性上采样后接 $3 \times 3$ 卷积可避免转置卷积重叠不均导致的棋盘伪影（:numref:`fig_gan_transposed_overlap`）:cite:`Odena.Dumoulin.Olah.2016`。
- 评价器用 $3 \times 3$ 卷积、leaky ReLU 和双线性下采样镜像这一结构，降至 $4 \times 4$ 的特征图 $\phi(x)$，后接一个线性头。
- 为了在不使用批量归一化的情况下在各层间保持激活方差，所有权重采用针对斜率 $0.2$ 的 leaky ReLU 缩放的 He 扇入初始化 :cite:`He.Zhang.Ren.ea.2015`：方差为 $2 / ((1 + 0.2^2)\,n_{\mathrm{in}})$。

![无归一化卷积骨干网络。生成器将可学习的 $4 \times 4 \times 128$ 常量与投影后的潜向量组合，然后经过四个阶段的双线性上采样、$3 \times 3$ 卷积和 leaky ReLU。评价器用双线性下采样镜像这一层级，最后接线性头。](../img/mdl-gan-backbone.svg)
:label:`fig_gan_backbone`

![步幅为 2 的转置卷积的重叠计数。每个输入像素在输出上盖下一份卷积核，每个数字统计覆盖该输出像素的印记份数（远离边界处）。图中勾出了两个相邻的印记。使用 $3 \times 3$ 卷积核（左）时，计数在 4、2 和 1 之间交替，因此即使是常量权重也会画出棋盘。使用 $4 \times 4$ 卷积核（右）时，其大小是步幅的倍数，每个像素恰好被覆盖四次。](../img/mdl-gan-transposed-overlap.svg)
:label:`fig_gan_transposed_overlap`

```{.python .input #dcgan-a-modern-minimal-backbone-1}
%%tab pytorch
#@save
def fan_in_init(module):
    """Fan-in normal weights with the leaky-ReLU gain, zero offsets."""
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        nn.init.kaiming_normal_(module.weight, a=0.2)
        nn.init.zeros_(module.bias)

#@save
class Generator(nn.Module):
    """Learned 4x4 constant + projected latent (+ extra 4x4 input maps),
    bilinearly upsampled to resolution x resolution; no normalization."""
    def __init__(self, latent_dim, resolution, base_ch, *, extra_ch=0,
                 const_ch=128):
        super().__init__()
        self.latent_dim = latent_dim
        self.const = nn.Parameter(torch.randn(1, const_ch, 4, 4))
        self.z_proj = nn.Linear(latent_dim, 16 * latent_dim)
        self.mix = nn.Conv2d(const_ch + latent_dim + extra_ch, base_ch, 3,
                             padding=1)
        num_stages = int(np.log2(resolution / 4))       # 64: four doublings
        chans = [base_ch // 2 ** i for i in range(num_stages + 1)]
        self.stages = nn.ModuleList(
            [nn.Conv2d(c_in, c_out, 3, padding=1)
             for c_in, c_out in zip(chans[:-1], chans[1:])])
        self.to_rgb = nn.Conv2d(chans[-1], 3, 3, padding=1)
        self.act = nn.LeakyReLU(0.2)
        self.apply(fan_in_init)

    def forward(self, z, extra=None):
        zc = self.z_proj(z).reshape(-1, self.latent_dim, 4, 4)
        const = self.const.expand(z.shape[0], -1, -1, -1)
        maps = [const, zc] + ([] if extra is None else [extra])
        x = self.act(self.mix(torch.cat(maps, dim=1)))
        for conv in self.stages:                     # 4 -> 8 -> ... -> 64
            x = F.interpolate(x, scale_factor=2, mode='bilinear')
            x = self.act(conv(x))
        return self.to_rgb(x)                        # no tanh: raw output
```

```{.python .input #dcgan-a-modern-minimal-backbone-1}
%%tab jax
#@save
# Fan-in initialization with the leaky-ReLU gain (normal, not truncated)
fan_in_init = nnx.initializers.variance_scaling(2 / (1 + 0.2 ** 2),
                                                'fan_in', 'normal')

#@save
class Generator(nnx.Module):
    """Learned 4x4 constant + projected latent (+ extra 4x4 input maps),
    bilinearly upsampled to resolution x resolution; no normalization."""
    def __init__(self, latent_dim, resolution, base_ch, *, extra_ch=0,
                 const_ch=128, rngs):
        self.latent_dim = latent_dim
        self.const = nnx.Param(
            jax.random.normal(rngs.params(), (1, 4, 4, const_ch)))
        self.z_proj = nnx.Linear(latent_dim, 16 * latent_dim,
                                 kernel_init=fan_in_init, rngs=rngs)
        self.mix = nnx.Conv(const_ch + latent_dim + extra_ch, base_ch,
                            (3, 3), padding='SAME', kernel_init=fan_in_init,
                            rngs=rngs)
        num_stages = int(np.log2(resolution / 4))       # 64: four doublings
        chans = [base_ch // 2 ** i for i in range(num_stages + 1)]
        self.stages = nnx.List(
            [nnx.Conv(c_in, c_out, (3, 3), padding='SAME',
                      kernel_init=fan_in_init, rngs=rngs)
             for c_in, c_out in zip(chans[:-1], chans[1:])])
        self.to_rgb = nnx.Conv(chans[-1], 3, (3, 3), padding='SAME',
                               kernel_init=fan_in_init, rngs=rngs)

    def __call__(self, z, extra=None):
        zc = self.z_proj(z).reshape(-1, 4, 4, self.latent_dim)
        const = jnp.broadcast_to(self.const[...],
                                 (z.shape[0],) + self.const.shape[1:])
        maps = [const, zc] + ([] if extra is None else [extra])
        x = nnx.leaky_relu(self.mix(jnp.concatenate(maps, axis=-1)), 0.2)
        for conv in self.stages:                     # 4 -> 8 -> ... -> 64
            b, h, w, c = x.shape
            x = jax.image.resize(x, (b, 2 * h, 2 * w, c), method='bilinear')
            x = nnx.leaky_relu(conv(x), 0.2)
        return self.to_rgb(x)                        # no tanh: raw output
```

评价器与生成器互为镜像。四个阶段的卷积、leaky ReLU 和双线性下采样将 $64 \times 64$ 的图像降至 $4 \times 4$，再由一个混合卷积和一个线性头返回单个分数。

```{.python .input #dcgan-a-modern-minimal-backbone-2}
%%tab pytorch
#@save
class Discriminator(nn.Module):
    """Critic that mirrors the generator: conv + leaky ReLU + bilinear
    downsampling to a 4x4 feature map phi(x), then a linear head on the
    flattened map."""
    def __init__(self, resolution, base_ch):
        super().__init__()
        num_stages = int(np.log2(resolution / 4))
        chans = [3] + [base_ch * 2 ** i for i in range(num_stages)]
        self.stages = nn.ModuleList(
            [nn.Conv2d(c_in, c_out, 3, padding=1)
             for c_in, c_out in zip(chans[:-1], chans[1:])])
        self.mix = nn.Conv2d(chans[-1], 2 * chans[-1], 3, padding=1)
        self.head = nn.Linear(2 * chans[-1] * 4 * 4, 1)
        self.act = nn.LeakyReLU(0.2)
        self.apply(fan_in_init)

    def phi(self, x):
        for conv in self.stages:                     # 64 -> 32 -> ... -> 4
            x = F.interpolate(self.act(conv(x)), scale_factor=0.5,
                              mode='bilinear', antialias=True)
        return self.act(self.mix(x))

    def forward(self, x):
        return self.head(self.phi(x).flatten(1))

for net in (Generator(latent_dim=100, resolution=64, base_ch=512),
            Discriminator(resolution=64, base_ch=32)):
    print(f'{type(net).__name__}: {d2l.num_params(net)} parameters')
```

```{.python .input #dcgan-a-modern-minimal-backbone-2}
%%tab jax
#@save
class Discriminator(nnx.Module):
    """Critic that mirrors the generator: conv + leaky ReLU + bilinear
    downsampling to a 4x4 feature map phi(x), then a linear head on the
    flattened map."""
    def __init__(self, resolution, base_ch, *, rngs):
        num_stages = int(np.log2(resolution / 4))
        chans = [3] + [base_ch * 2 ** i for i in range(num_stages)]
        self.stages = nnx.List(
            [nnx.Conv(c_in, c_out, (3, 3), padding='SAME',
                      kernel_init=fan_in_init, rngs=rngs)
             for c_in, c_out in zip(chans[:-1], chans[1:])])
        self.mix = nnx.Conv(chans[-1], 2 * chans[-1], (3, 3),
                            padding='SAME', kernel_init=fan_in_init,
                            rngs=rngs)
        self.head = nnx.Linear(2 * chans[-1] * 4 * 4, 1,
                               kernel_init=fan_in_init, rngs=rngs)

    def phi(self, x):
        for conv in self.stages:                     # 64 -> 32 -> ... -> 4
            x = nnx.leaky_relu(conv(x), 0.2)
            b, h, w, c = x.shape
            x = jax.image.resize(x, (b, h // 2, w // 2, c),
                                 method='bilinear')
        return nnx.leaky_relu(self.mix(x), 0.2)

    def __call__(self, x):
        return self.head(self.phi(x).reshape(x.shape[0], -1))

for net in (Generator(100, 64, 512, rngs=nnx.Rngs(0)),
            Discriminator(64, 32, rngs=nnx.Rngs(0))):
    print(f'{type(net).__name__}: {d2l.num_params(net)} parameters')
```

生成器有 $\sim 2.8\text{M}$ 个参数，评价器有 $\sim 1.6\text{M}$ 个参数。

## 受控的损失对比

### 三组实验分支

我们用相同的初始权重将无归一化骨干网络训练三次，采用 Adam（$\beta_1 = 0, \beta_2 = 0.99, \text{lr} = 2 \times 10^{-4}$）、批量大小 64、随机水平翻转以及 EMA（$\text{half-life} = 500$ 步），仅改变训练目标：

$$L(D) + \frac{\gamma}{2}\Big(\mathbb{E}_x\big[\|\nabla_x D(x)\|^2\big] + \mathbb{E}_{x'}\big[\|\nabla_{x'} D(x')\|^2\big]\Big),$$

其中 $L(D)$ 为经典 logistic 损失（`d2l.gan_loss_D`）或相对论配对损失（`d2l.rpgan_loss_D`），生成器使用相应的非饱和损失：

| 分支 | 评价器损失 | 梯度惩罚 | 步数 |
|:--|:--|:--|--:|
| `NS` | 经典 logistic | $\gamma = 0$（无） | 6,000 |
| `NS + R1 + R2` | 经典 logistic | $\gamma = 10$ | 12,000 |
| `RpGAN + R1 + R2` | 相对论配对 | $\gamma = 10$ | 12,000 |

对比前两个分支可以分离出 $R_1 + R_2$ 梯度惩罚的作用（无惩罚分支在 6,000 步停止，因为它在此之前早已塌缩）；对比第二、三个分支可以分离出成对排序的作用（练习 :exref:`ex_dcgan-penalty-weight-resolution` 分析了 $\gamma$ 如何随图像分辨率缩放）。两个已保存的辅助函数支撑训练循环：`sample_real` 抽取带水平翻转的随机小批量，`pair_stats` 计算成对排序准确率 $\hat P(D(x) > D(x'))$ 和平均相对论排序权重 $w_{\mathrm{Rp}} = \mathbb{E}[\sigma(D(x') - D(x))]$。

```{.python .input #dcgan-a-modern-minimal-backbone-3}
%%tab pytorch
#@save
def sample_real(images, n, labels=None):
    """Draw a training batch with random horizontal flips; return it with
    its labels (None without labels)."""
    idx = torch.randint(0, len(images), (n,), device=images.device)
    batch = images[idx]
    flip = torch.rand(n, device=images.device) < 0.5
    batch = torch.where(flip.view(-1, 1, 1, 1), batch.flip(-1), batch)
    return batch, (None if labels is None else labels[idx])

#@save
def pair_stats(net_D, real, fake, y=None):
    """Ranking accuracy P(D(x) > D(x')) and mean rank weight
    E[sigma(D(x') - D(x))] over aligned (real, generated) pairs; given
    labels y, the critic is D(., y)."""
    critic = net_D if y is None else lambda x: net_D(x, y)
    with torch.no_grad():
        diff = critic(fake) - critic(real)
    return float((diff < 0).float().mean()), float(torch.sigmoid(diff).mean())
```

```{.python .input #dcgan-a-modern-minimal-backbone-3}
%%tab jax
#@save
def sample_real(key, images, n, labels=None):
    """Draw a training batch with random horizontal flips; return it with
    its labels (None without labels)."""
    k1, k2 = jax.random.split(key)
    idx = jax.random.randint(k1, (n,), 0, len(images))
    batch = images[idx]
    flip = jax.random.bernoulli(k2, 0.5, (n,))
    batch = jnp.where(flip[:, None, None, None], batch[:, :, ::-1, :], batch)
    return batch, (None if labels is None else labels[idx])

#@save
def pair_stats(net_D, real, fake, y=None):
    """Ranking accuracy P(D(x) > D(x')) and mean rank weight
    E[sigma(D(x') - D(x))] over aligned (real, generated) pairs; given
    labels y, the critic is D(., y)."""
    critic = net_D if y is None else lambda x: net_D(x, y)
    diff = critic(fake) - critic(real)
    return float((diff < 0).mean()), float(jax.nn.sigmoid(diff).mean())
```

:begin_tab:`jax`
在 JAX 中，我们先编译 `r3gan_step`，把 `d2l.critic_step` 与
`d2l.generator_step` 合并为每次训练迭代中的单次 jit 调用：
:end_tab:

```{.python .input #dcgan-three-arms}
%%tab jax
#@save
@nnx.jit(static_argnums=(4, 5))
def r3gan_step(net_G, net_D, opt_G, opt_D, loss_D, loss_G, gamma,
               X, z, y, X2, z2, y2):
    """One critic step on X against G(z), one generator step on (X2, z2);
    generated images take the labels y, y2 (None: unconditional). Return
    the critic loss, R1, R2 and the generator loss."""
    fake = net_G(z) if y is None else net_G(z, y)
    loss_d, r1, r2 = d2l.critic_step(net_D, opt_D, loss_D, X, fake, gamma, y)
    loss_g = d2l.generator_step(net_G, opt_G, loss_G, net_D, X2, z2, y2)
    return loss_d, r1, r2, loss_g
```

已保存的循环 `train_r3gan` 在翻转后的真实批次上交替调用 :numref:`sec_gan_convergence` 中的 `d2l.critic_step` 和 `d2l.generator_step`，并在每一步之后更新 EMA 生成器。评价器步骤返回 $R_1$ 和 $R_2$ 的批量均值，因此评价器在真实图像上的陡峭程度 $\mathbb{E}_x\|\nabla_x D(x)\|^2$ 在每个分支中都会被记录（第一个分支权重为 $\gamma = 0$）。循环每 250 步还会对 256 个新样本对应用 `pair_stats`：

```{.python .input #dcgan-loss-a-b-on-one-backbone-1}
%%tab pytorch
#@save
def train_r3gan(net_G, net_D, loss_D, loss_G, gamma, num_steps, images,
                labels=None, *, eval_images=None, eval_labels=None,
                eval_size=256, batch_size=64, lr=2e-4, half_life=500,
                log_every=250, seed=None):
    """Train with Adam (beta_1 = 0), alternating critic_step and
    generator_step on flipped real batches; a generated batch takes the
    labels of its real batch, if any. Every log_every steps, log the losses,
    R1, R2 and pair_stats on fresh pairs from eval_images (default: images).
    Return the EMA of the generator and the history, a dict of arrays."""
    if seed is not None:
        torch.manual_seed(seed)
    if eval_images is None:
        eval_images, eval_labels = images, labels
    opt_G, opt_D = [torch.optim.Adam(net.parameters(), lr, betas=(0.0, 0.99))
                    for net in (net_G, net_D)]
    noise = lambda n: torch.randn(n, net_G.latent_dim, device=images.device)
    generate = lambda z, y: net_G(z) if y is None else net_G(z, y)
    ema = EMA(net_G, half_life)
    history = {k: [] for k in ('step', 'loss_D', 'loss_G', 'R1', 'R2',
                               'accuracy', 'rank_weight')}
    for step in range(1, num_steps + 1):
        X, y = sample_real(images, batch_size, labels)
        with torch.no_grad():
            fake = generate(noise(batch_size), y)
        loss_d, r1, r2 = d2l.critic_step(net_D, opt_D, loss_D, X, fake,
                                         gamma, y)
        X, y = sample_real(images, batch_size, labels)
        loss_g = d2l.generator_step(net_G, opt_G, loss_G, net_D, X,
                                    noise(batch_size), y)
        ema.update(net_G)
        if step % log_every == 0:  # fresh pairs of real and generated images
            X, y = sample_real(eval_images, eval_size, eval_labels)
            with torch.no_grad():
                fake = generate(noise(eval_size), y)
            acc, weight = pair_stats(net_D, X, fake, y)
            logs = (step, loss_d, loss_g, r1, r2, acc, weight)
            for k, v in zip(history, logs):
                history[k].append(float(v))
    return ema.model, {k: np.array(v) for k, v in history.items()}
```

```{.python .input #dcgan-loss-a-b-on-one-backbone-1}
%%tab jax
#@save
def train_r3gan(net_G, net_D, loss_D, loss_G, gamma, num_steps, images,
                labels=None, *, eval_images=None, eval_labels=None,
                eval_size=256, batch_size=64, lr=2e-4, half_life=500,
                log_every=250, seed=None):
    """Train with Adam (beta_1 = 0), alternating critic_step and
    generator_step on flipped real batches; a generated batch takes the
    labels of its real batch, if any. Every log_every steps, log the losses,
    R1, R2 and pair_stats on fresh pairs from eval_images (default: images).
    Return the EMA of the generator and the history, a dict of arrays."""
    key = d2l.get_key() if seed is None else jax.random.key(seed)
    if eval_images is None:
        eval_images, eval_labels = images, labels
    opt_G, opt_D = [nnx.Optimizer(net, optax.adam(lr, b1=0.0, b2=0.99),
                                  wrt=nnx.Param) for net in (net_G, net_D)]
    noise = lambda key, n: jax.random.normal(key, (n, net_G.latent_dim))
    generate = lambda z, y: net_G(z) if y is None else net_G(z, y)
    ema = EMA(net_G, half_life)
    history = {k: [] for k in ('step', 'loss_D', 'loss_G', 'R1', 'R2',
                               'accuracy', 'rank_weight')}
    for step in range(1, num_steps + 1):
        key, kx, kz, kx2, kz2 = jax.random.split(key, 5)
        X, y = sample_real(kx, images, batch_size, labels)
        X2, y2 = sample_real(kx2, images, batch_size, labels)
        loss_d, r1, r2, loss_g = r3gan_step(
            net_G, net_D, opt_G, opt_D, loss_D, loss_G, gamma,
            X, noise(kz, batch_size), y, X2, noise(kz2, batch_size), y2)
        ema.update(net_G)
        if step % log_every == 0:  # fresh pairs of real and generated images
            key, kx, kz = jax.random.split(key, 3)
            X, y = sample_real(kx, eval_images, eval_size, eval_labels)
            fake = generate(noise(kz, eval_size), y)
            acc, weight = pair_stats(net_D, X, fake, y)
            logs = (step, loss_d, loss_g, r1, r2, acc, weight)
            for k, v in zip(history, logs):
                history[k].append(float(v))
    return ema.model, {k: np.array(v) for k, v in history.items()}
```

`train_arm` 在每个分支中用相同种子构建两个网络，训练它们，并返回评价器的训练--保留差距：其在 1,024 张训练图像上的平均得分与在 1,024 张保留图像上的平均得分之差。

```{.python .input #dcgan-three-arms-1}
%%tab pytorch
def train_arm(loss_D, loss_G, gamma, num_steps):
    torch.manual_seed(0)  # the same initialization in every arm
    net_G = Generator(100, 64, 512).to(device)
    net_D = Discriminator(64, 32).to(device)
    ema_G, history = train_r3gan(net_G, net_D, loss_D, loss_G, gamma,
                                 num_steps, train_imgs, seed=1)
    with torch.no_grad():
        gap = (net_D(train_imgs[:1024]).mean()
               - net_D(holdout_imgs[:1024]).mean())
    return ema_G, history, float(gap)
```

```{.python .input #dcgan-three-arms-1}
%%tab jax
def train_arm(loss_D, loss_G, gamma, num_steps):
    rngs = nnx.Rngs(0)  # the same initialization in every arm
    net_G = Generator(100, 64, 512, rngs=rngs)
    net_D = Discriminator(64, 32, rngs=rngs)
    ema_G, history = train_r3gan(net_G, net_D, loss_D, loss_G, gamma,
                                 num_steps, train_imgs, seed=1)
    gap = (net_D(train_imgs[:1024]).mean()
           - net_D(holdout_imgs[:1024]).mean())
    return ema_G, history, float(gap)
```

带惩罚的步骤比无惩罚的步骤开销更大，因为惩罚要对评价器的输入梯度再求一次导。每次运行结束后，我们打印评价器的损失与惩罚（取最后 2,000 步中八次检查的平均值）以及训练--保留差距。

```{.python .input #dcgan-loss-a-b-on-one-backbone-2}
%%tab pytorch, jax
arms = {'NS': (d2l.gan_loss_D, d2l.gan_loss_G, 0, 6000),
        'NS + R1 + R2': (d2l.gan_loss_D, d2l.gan_loss_G, 10, 12000),
        'RpGAN + R1 + R2': (d2l.rpgan_loss_D, d2l.rpgan_loss_G, 10, 12000)}
runs = {}
for name, (loss_D, loss_G, gamma, num_steps) in arms.items():
    ema_G, hist, gap = train_arm(loss_D, loss_G, gamma, num_steps)
    runs[name] = (ema_G, hist)
    loss, r1, r2 = (hist[k][-2000 // 250:].mean()  # the last 2,000 steps
                    for k in ('loss_D', 'R1', 'R2'))
    print(f'{name:16s} critic loss {loss:.2f}, '
          f'penalty {gamma / 2 * (r1 + r2):.3f}, train-holdout gap {gap:+.2f}')
```

两个带惩罚的评价器都稳定在略低于其均衡值的位置（经典 logistic 为 $1.04$，而均衡值为 $2\log 2 \approx 1.39$；配对损失为 $0.47\text{--}0.51$，而均衡值为 $\log 2 \approx 0.69$），而无惩罚的评价器则降至 $0.57\text{--}0.58$。

### 训练轨迹与生成样本

每 250 步绘制评价器的平方输入梯度 $\mathbb{E}_x[\|\nabla_x D(x)\|^2]$、成对排序准确率 $\hat P(D(x) > D(x'))$ 以及相对论排序权重 $w_{\mathrm{Rp}} = \mathbb{E}[\sigma(D(x') - D(x))]$，可以展示梯度惩罚如何稳定训练：

```{.python .input #dcgan-loss-a-b-on-one-backbone-4}
%%tab pytorch, jax
fig, axes = d2l.plt.subplots(1, 3, figsize=(12, 3.2))
hists = [hist for _, hist in runs.values()]
for ax, key, ylabel, yscale in zip(
        axes, ('R1', 'accuracy', 'rank_weight'),
        (r'$E\,\|\nabla_x D(x)\|^2$', 'ranking accuracy',
         r'rank weight $w_{\mathrm{Rp}}$'),
        ('log', 'linear', 'linear')):
    d2l.plot([h['step'] for h in hists], [h[key] for h in hists], 'step',
             ylabel, yscale=yscale, axes=ax)
axes[0].legend(list(runs), loc='center right')
fig.tight_layout()
```

没有 $R_1 + R_2$ 时，评价器的平方梯度范数攀升两个数量级（达到 $1\text{--}8$，而带惩罚的评价器约为 $\sim 0.01$）。虽然三个评价器都能正确排序 $> 90\%$ 的样本对，但带惩罚的评价器维持较小的分差（$w_{\mathrm{Rp}} \in [0.25, 0.40]$，对应约 $0.7$ 的中位 logit 差），而无惩罚的评价器则把 $w_{\mathrm{Rp}}$ 压到 $0.15$ 以下。

为了直观比较样本质量，我们首先定义辅助函数 `tile_images`，将
$[-1, 1]$ 中的一批图像排成单个 $[0, 1]$ 的网格：

```{.python .input #dcgan-samples-of-the-three-arms-1}
%%tab pytorch
#@save
def tile_images(imgs, num_rows):
    """Tile images (n, 3, h, w) in [-1, 1] into one (rows * h, cols * w, 3)
    array in [0, 1]."""
    n, c, h, w = imgs.shape
    grid = (imgs.clamp(-1, 1) + 1) / 2
    grid = grid.reshape(num_rows, n // num_rows, c, h, w)
    grid = grid.permute(0, 3, 1, 4, 2)  # (rows, h, cols, w, c)
    return grid.reshape(num_rows * h, -1, c).cpu().numpy()
```

```{.python .input #dcgan-samples-of-the-three-arms-1}
%%tab jax
#@save
def tile_images(imgs, num_rows):
    """Tile images (n, h, w, 3) in [-1, 1] into one (rows * h, cols * w, 3)
    array in [0, 1]."""
    n, h, w, c = imgs.shape
    grid = (jnp.clip(imgs, -1, 1) + 1) / 2
    grid = grid.reshape(num_rows, n // num_rows, h, w, c)
    grid = grid.transpose(0, 2, 1, 3, 4)  # (rows, h, cols, w, c)
    return np.asarray(grid.reshape(num_rows * h, -1, c))
```

现在我们在相同的 64 个潜向量 `z_show` 上评估全部四个 EMA 生成器——
DCGAN 和三个无归一化分支——并把它们的输出拼成
$8 \times 8$ 的网格：

```{.python .input #dcgan-loss-a-b-on-one-backbone-3}
%%tab pytorch
torch.manual_seed(42)
z_show = torch.randn(64, 100, device=device)
gens = {'DCGAN': ema.model,
        **{name: ema_G for name, (ema_G, _) in runs.items()}}
with torch.no_grad():
    grids = [tile_images(G(z_show), 8) for G in gens.values()]
d2l.show_images(grids, 1, 4, titles=list(gens), scale=3.4);
```

```{.python .input #dcgan-loss-a-b-on-one-backbone-3}
%%tab jax
z_show = jax.random.normal(jax.random.key(42), (64, 100))
gens = {'DCGAN': ema.model,
        **{name: ema_G for name, (ema_G, _) in runs.items()}}
grids = [tile_images(G(z_show), 8) for G in gens.values()]
d2l.show_images(grids, 1, 4, titles=list(gens), scale=3.4);
```

没有批量归一化或梯度惩罚时，`NS` 分支发生完全的模式塌缩（在全部 64 个潜码上产生均匀的灰色纹理；参见练习 :exref:`ex_dcgan-rerun-arm-classic-loss`）。加入 $R_1 + R_2$（`NS + R1 + R2` 和 `RpGAN + R1 + R2`）可以防止塌缩，在干净的白色背景上生成多样且居中的精灵图轮廓。

## 定量评估指标

目视检查容易发现灾难性的塌缩，但要比较两个正常工作的生成器则需要定量指标。标准的 GAN 评估将 $n$ 张真实图像和 $n$ 张生成图像通过预训练的特征提取器 $\phi(x) \in \mathbb{R}^d$ 嵌入，并使用 :numref:`sec_gan_objectives` 中的闭式距离来度量两个经验特征分布之间的差异。

### FID 与 KID

1. **Fréchet Inception 距离（FID）** :cite:`Heusel.Ramsauer.Unterthiner.ea.2017` 对真实与生成特征云分别拟合多元高斯分布 $\mathcal{N}(\mu_p, \Sigma_p)$ 和 $\mathcal{N}(\mu_q, \Sigma_q)$，并计算它们之间的 Wasserstein-2 平方距离 :cite:`Dowson.Landau.1982,Givens.Shortt.1984`：

   $$
   \begin{aligned}
   \mathrm{FID}
   &= \big\| \mu_p - \mu_q \big\|^2 \\
   &\quad + \operatorname{tr}\!\Big( \Sigma_p + \Sigma_q
   - 2 \big( \Sigma_p^{1/2}\, \Sigma_q\, \Sigma_p^{1/2} \big)^{1/2} \Big).
   \end{aligned}
   $$
   :eqlabel:`eq_gan_fid`

   FID 只取决于特征分布的前两阶矩，其代入式样本协方差估计量在有限样本量下具有 $O(1/n)$ 的正偏差（练习 :exref:`ex_dcgan-measure-finite-sample-bias`）。

2. **Kernel Inception 距离（KID）** :cite:`Binkowski.Sutherland.Arbel.ea.2018` 使用三次多项式核 $k(u, v) = (u^\top v / d + 1)^3$ 计算无偏的最大均值差异平方（`d2l.mmd2_unbiased`，:numref:`sec_gan_objectives`），比较至三阶的特征矩（练习 :exref:`ex_dcgan-moments-fid-kid`）：

   $$
   \begin{aligned}
   \widehat{\mathrm{MMD}}^2
   &= \frac{1}{n_p(n_p-1)} \sum_{i \neq i'} k\big(\phi(x_i), \phi(x_{i'})\big) \\
   &\quad + \frac{1}{n_q(n_q-1)} \sum_{j \neq j'} k\big(\phi(x'_j), \phi(x'_{j'})\big) \\
   &\quad - \frac{2}{n_p n_q} \sum_{i,j} k\big(\phi(x_i), \phi(x'_j)\big).
   \end{aligned}
   $$
   :eqlabel:`eq_gan_kid`

```{.python .input #dcgan-measuring-sample-quality}
%%tab pytorch, jax
#@save
def fid_score(feat_p, feat_q):
    """Frechet distance between Gaussians fitted to two feature sets."""
    feat_p = np.asarray(feat_p, np.float64)
    feat_q = np.asarray(feat_q, np.float64)
    mu_p, mu_q = feat_p.mean(0), feat_q.mean(0)
    C_p = np.cov(feat_p, rowvar=False)
    C_q = np.cov(feat_q, rowvar=False)
    lam, U = np.linalg.eigh(C_p)
    sqrt_C_p = (U * np.sqrt(np.maximum(lam, 0))) @ U.T
    M = sqrt_C_p @ C_q @ sqrt_C_p
    cross = np.linalg.eigvalsh((M + M.T) / 2)   # symmetric up to rounding
    return (((mu_p - mu_q) ** 2).sum() + np.trace(C_p) + np.trace(C_q)
            - 2 * np.sqrt(np.maximum(cross, 0)).sum())

#@save
def kid_score(feat_p, feat_q):
    """Unbiased MMD^2 between two feature sets, cubic polynomial kernel."""
    d = feat_p.shape[1]
    kernel = lambda a, b: (a @ b.T / d + 1) ** 3
    return d2l.mmd2_unbiased(kernel(feat_p, feat_p), kernel(feat_q, feat_q),
                             kernel(feat_p, feat_q))
```

### 特征网络

标准基准使用 ImageNet 预训练 Inception-v3 网络的 2,048 维特征或自监督 DINOv2 特征 :cite:`Stein.Cresswell.Hosseinzadeh.ea.2023,Oquab.Darcet.Moutakanni.ea.2024` 来计算 FID 和 KID。为了保持本 notebook 的自包含性，我们在 $32 \times 32$ 分辨率下训练一个轻量的 3 块 CIFAR-10 分类器 `d2l.FeatureCNN`（:numref:`subsec_utils_feature_cnn`）15 轮，并将其 128 维的倒数第二层作为 $\phi$（通过 $2 \times 2$ 平均汇聚将 $64 \times 64$ 的精灵图下采样到 $32 \times 32$）。

```{.python .input #dcgan-a-feature-network-1}
%%tab pytorch
#@save
def batched(f, X, batch_size=1000):
    """Apply f to X in batches, without gradients, and concatenate."""
    with torch.no_grad():
        return torch.cat([f(X_k) for X_k in X.split(batch_size)])
```

```{.python .input #dcgan-a-feature-network-1}
%%tab jax
#@save
def batched(f, X, batch_size=1000):
    """Apply f to X in batches and concatenate."""
    return jnp.concatenate([f(X[i:i + batch_size])
                            for i in range(0, len(X), batch_size)])
```

使用 `batched` 进行内存安全的评估，我们加载 CIFAR-10，在 $32 \times 32$ 分辨率下
以随机 4 像素平移训练 `d2l.FeatureCNN`，并验证其
测试集分类准确率：

```{.python .input #dcgan-a-feature-network-trained-in-the-notebook-2}
%%tab pytorch
cifar_X, cifar_y, test_X, test_y = d2l.load_cifar10_arrays()
torch.manual_seed(0)
cnn = d2l.FeatureCNN(resolution=32).to(device)
d2l.train_feature_cnn(cnn, cifar_X, cifar_y, shift=4)
pred = batched(cnn, test_X).argmax(1)
print(f'CIFAR-10 test accuracy: {float((pred == test_y).float().mean()):.3f}')
```

```{.python .input #dcgan-a-feature-network-trained-in-the-notebook-2}
%%tab jax
cifar_X, cifar_y, test_X, test_y = d2l.load_cifar10_arrays()
cnn = d2l.FeatureCNN(resolution=32, rngs=nnx.Rngs(1))
d2l.train_feature_cnn(cnn, cifar_X, cifar_y, shift=4)
pred = batched(cnn, test_X).argmax(1)
print(f'CIFAR-10 test accuracy: {float((pred == test_y).mean()):.3f}')
```

### 精确率与召回率
:label:`subsec_gan_precision_recall`

FID 或 KID 这样的单一距离混淆了两种不同的失败模式：*保真度差*（在 $p$ 的支撑之外生成不真实的图像）和*覆盖差*（模式丢失，未能覆盖 $p$ 的某些部分）。:citet:`Kynkaanniemi.Karras.Laine.ea.2019` 用特征空间中的 $K$ 近邻球将二者分开。在每个真实特征 $\phi(x_i)$ 周围，令 $B(\phi(x_i), r_i)$ 为到达其第 $K$ 个最近真实邻居的欧氏球；并在生成特征中类似地定义 $B(\phi(x'_j), r'_j)$（我们取 $K = 3$）。于是：

$$
\begin{aligned}
\mathrm{precision} &= \frac{1}{n_q} \sum_{j=1}^{n_q} \mathbb{1}\Big[\phi(x'_j) \in \textstyle\bigcup_i B\big(\phi(x_i), r_i\big)\Big], \\
\mathrm{recall} &= \frac{1}{n_p} \sum_{i=1}^{n_p} \mathbb{1}\Big[\phi(x_i) \in \textstyle\bigcup_j B\big(\phi(x'_j), r'_j\big)\Big].
\end{aligned}
$$

*精确率*是落在估计的真实特征支撑内的生成样本比例，而*召回率*是被估计的生成特征支撑覆盖的真实样本比例。当生成器塌缩到单一输出时，其 $K$-NN 半径 $r'_j$ 收缩为零，使召回率趋于 $0$。

```{.python .input #dcgan-precision-and-recall}
%%tab pytorch, jax
#@save
def precision_recall(feat_real, feat_gen, k=3, chunk=1000):
    """k-NN precision and recall of two feature sets: the fraction of each
    set inside the union of the other set's balls, each ball reaching to its
    center's k-th nearest neighbor; return (precision, recall)."""
    P = np.asarray(feat_real, np.float64)
    Q = np.asarray(feat_gen, np.float64)
    def dists(A, B):  # (len(A), len(B)) Euclidean distances
        sq = (A ** 2).sum(1)[:, None] - 2 * A @ B.T + (B ** 2).sum(1)
        return np.sqrt(np.maximum(sq, 0))
    def chunks(A):
        return (A[i:i + chunk] for i in range(0, len(A), chunk))
    def radii(A):  # sorted distances start with the point itself, at 0
        return np.concatenate([np.partition(dists(a, A), k, axis=1)[:, k]
                               for a in chunks(A)])
    def covered(A, B, r_B):  # is each row of A inside some ball of B?
        return np.concatenate([(dists(a, B) <= r_B).any(1)
                               for a in chunks(A)])
    return (float(covered(Q, P, radii(P)).mean()),
            float(covered(P, Q, radii(Q)).mean()))
```

### 为各次运行打分

我们从每个生成器的移动平均中取 $n = 4{,}059$ 个样本，与全部 4,059 张保留精灵图对比打分。每个生成器在两批抽样的潜码上打分，因此第二行显示当只有样本变化时分数会移动多少。作为下界，我们将两个互不相交的 4,059 张训练图像集合相互对比打分：它们之间的任何距离都是估计量噪声，对 FD 而言还包括有限样本偏差。由于特征网络是我们自己的，我们把分数称为 FD 和 $\mathrm{MMD}^2$ 而非 FID 和 KID；它们无法与已发表的数值比较，后者使用的样本量还是我们的十二倍。骨干网络没有 tanh，因此打分前我们对其输出做截断；最后两列报告原始像素值高于 $+1$ 和低于 $-1$ 的比例。

```{.python .input #dcgan-scoring-the-runs-1}
%%tab pytorch
features = lambda imgs: batched(  # 2 x 2 averages: 64 x 64 -> 32 x 32
    cnn.features, F.avg_pool2d(imgs, 2)).cpu().numpy()
n = len(holdout_imgs)
zs = []
for seed in (7, 8):  # a second latent draw gives the sampling range
    torch.manual_seed(seed)
    zs.append(torch.randn(n, 100, device=device))
z_score = zs[0]
feat_gen, out_of_range = {}, {}  # out_of_range: fractions above +1, below -1
for name, G in gens.items():
    for row, z in zip((name, '  second draw'), zs):
        x = batched(G, z)
        out_of_range[(name, row)] = (float((x > 1).float().mean()),
                                     float((x < -1).float().mean()))
        feat_gen[(name, row)] = features(x.clamp(-1, 1))
feat_real = features(holdout_imgs)
feat_a, feat_b = features(train_imgs[:n]), features(train_imgs[n:2 * n])
white = float((holdout_imgs == 1).float().mean())
```

```{.python .input #dcgan-scoring-the-runs-1}
%%tab jax
features = lambda imgs: np.asarray(batched(  # 2 x 2 averages: 64 -> 32
    cnn.features, nnx.avg_pool(imgs, (2, 2), strides=(2, 2))))
n = len(holdout_imgs)
zs = [jax.random.normal(jax.random.key(seed), (n, 100))
      for seed in (7, 8)]  # a second latent draw gives the sampling range
z_score = zs[0]
feat_gen, out_of_range = {}, {}  # out_of_range: fractions above +1, below -1
for name, G in gens.items():
    for row, z in zip((name, '  second draw'), zs):
        x = batched(G, z)
        out_of_range[(name, row)] = (float((x > 1).mean()),
                                     float((x < -1).mean()))
        feat_gen[(name, row)] = features(jnp.clip(x, -1, 1))
feat_real = features(holdout_imgs)
feat_a, feat_b = features(train_imgs[:n]), features(train_imgs[n:2 * n])
white = float((holdout_imgs == 1).mean())
```

每个特征集都与保留精灵图的特征集比较；第一行是下界。

```{.python .input #dcgan-scoring-the-two-runs}
%%tab pytorch, jax
print(f'{"run":17s}{"FD":>7s}{"MMD^2":>8s}{"precision":>11s}{"recall":>8s}'
      f'{"> +1":>7s}{"< -1":>7s}')
scored = {(None, 'real vs. real'): (feat_a, feat_b),
          **{key: (feat_real, feat) for key, feat in feat_gen.items()}}
for key, (ref, feat) in scored.items():
    precision, recall = precision_recall(ref, feat)
    oor = ''.join(f'{v:7.3f}' for v in out_of_range.get(key, ()))
    print(f'{key[1]:17s}{fid_score(ref, feat):7.2f}{kid_score(ref, feat):8.3f}'
          f'{precision:11.2f}{recall:8.2f}{oor}')
print(f'real pixel values equal to +1: {white:.0%}')
```

表格凸显了几个关键结论：

1. **真实对真实的基线下界：** 两个互不相交的 $4{,}059$ 张真实精灵图集合得分为 $\text{FD} \approx 0.2$（由有限样本协方差偏差导致）、$\widehat{\mathrm{MMD}}^2 \approx 0.000$、精确率/召回率 $0.95$。换用第二批潜码评估会使 FD 变化 $\leq 0.2$。
2. **塌缩与带惩罚训练的对比：** 塌缩的无惩罚 `NS` 分支得分为 $\text{FD} \approx 64\text{--}72$、$\text{recall} = 0.00$、$\text{precision} \leq 0.07$。加入 $R_1 + R_2$ 使 FD 降低一个数量级（$\sim 3.5\text{--}5.5$），精确率升至 $\sim 0.35\text{--}0.4$，召回率升至 $\sim 0.4$。
3. **特征空间敏感性（DCGAN 与带惩罚骨干网络的对比）：** 尽管带惩罚的骨干网络在 $64 \times 64$ 下产生更干净的视觉轮廓和白色背景，但在我们 $32 \times 32$ 的 CIFAR-10 分类器特征下，2015 年的 DCGAN 取得了更低的 FD（$\sim 2$）和 $\widehat{\mathrm{MMD}}^2$，因为 $2 \times 2$ 下采样抹平了 DCGAN 的高频斑块。特征空间指标始终反映其底层特征网络的不变性与分辨率。

## 潜空间插值与评价器过拟合

### 潜空间插值

为了检验生成器学到的是从潜码到图像的平滑映射而非记忆离散模板，我们在 64 对潜向量之间线性插值，即 $t \in [0, 1]$ 时的 $z_t = (1 - t)z_0 + t z_1$，并将生成的图像 $G(z_t)$ 与逐像素交叉淡入 $(1 - t)G(z_0) + t G(z_1)$ 比较。

```{.python .input #dcgan-latent-interpolation}
%%tab pytorch
G = runs['RpGAN + R1 + R2'][0]
torch.manual_seed(0)
z0, z1 = torch.randn(2, 64, 1, 100, device=device)  # 64 pairs of codes
t = torch.linspace(0, 1, 8, device=device).view(1, 8, 1)
path = batched(G, ((1 - t) * z0 + t * z1).reshape(-1, 100)).clamp(-1, 1)
path = path.reshape(64, 8, 3, 64, 64)               # (pair, step, image)
t = t.view(1, 8, 1, 1, 1)
fade = (1 - t) * path[:, :1] + t * path[:, -1:]     # pixel cross-fades
inner = lambda x: features(x[:, 1:-1].flatten(0, 1))
print(f'precision of the inner steps: latent walk '
      f'{precision_recall(feat_real, inner(path))[0]:.2f}, '
      f'cross-fade {precision_recall(feat_real, inner(fade))[0]:.2f}')
d2l.show_images([tile_images(x[:8].flatten(0, 1), 8) for x in (path, fade)],
                1, 2, titles=['latent walk', 'pixel cross-fade'], scale=4.5);
```

```{.python .input #dcgan-latent-interpolation}
%%tab jax
G = runs['RpGAN + R1 + R2'][0]
z0, z1 = jax.random.normal(jax.random.key(0), (2, 64, 1, 100))  # 64 pairs
t = jnp.linspace(0, 1, 8).reshape(1, 8, 1)
path = jnp.clip(batched(G, ((1 - t) * z0 + t * z1).reshape(-1, 100)), -1, 1)
path = path.reshape(64, 8, 64, 64, 3)               # (pair, step, image)
t = t.reshape(1, 8, 1, 1, 1)
fade = (1 - t) * path[:, :1] + t * path[:, -1:]     # pixel cross-fades
inner = lambda x: features(x[:, 1:-1].reshape(-1, 64, 64, 3))
print(f'precision of the inner steps: latent walk '
      f'{precision_recall(feat_real, inner(path))[0]:.2f}, '
      f'cross-fade {precision_recall(feat_real, inner(fade))[0]:.2f}')
d2l.show_images([tile_images(x[:8].reshape(-1, 64, 64, 3), 8)
                 for x in (path, fade)],
                1, 2, titles=['latent walk', 'pixel cross-fade'], scale=4.5);
```

中间的潜空间插值保持与随机生成抽样相同的特征精确率（$\sim 0.35\text{--}0.38$），并在形状和颜色上平滑过渡；而逐像素交叉淡入产生重影式的双重曝光，其精确率减半（$\sim 0.18\text{--}0.21$）。

### 评价器过拟合与无泄漏增广

评价器有 $1.6\text{M}$ 个参数，训练精灵图有 $36{,}538$ 张，在 12,000 步中它大约把每张训练图像看 20 遍。带惩罚的评价器表现出非常小的训练–保留分数差距（$+0.02$ 到 $+0.05$，而真实对生成的分差约为 $\sim 0.7$；练习 :exref:`ex_dcgan-scale-free-overfitting-statistic`）。然而在更小的数据集或更长的训练中，判别器的记忆化会使 FID 变差 :cite:`Karras.Aittala.Hellsten.ea.2020`。标准补救措施——自适应判别器增广（ADA，:citet:`Karras.Aittala.Hellsten.ea.2020`）与 DiffAugment :cite:`Zhao.Liu.Lin.ea.2020`——在梯度路径内对真实和生成图像同时施加可逆的*无泄漏*增广（而只增广真实图像——如我们的水平翻转——会训练生成器去匹配增广后的分布；练习 :exref:`ex_dcgan-augmentation-leaks`）。

## 小结

DCGAN 通过转置卷积和带步幅的卷积、批量归一化、小方差权重初始化（$\sigma = 0.02$）以及 $\beta_1 = 0.5$ 的 Adam，在经典 logistic 损失下稳定了卷积对抗训练。去掉批量归一化和架构性稳定器会使无惩罚的 logistic 损失完全塌缩，而加入零中心梯度惩罚（$R_1 + R_2$）可将评价器梯度抑制两个数量级，使极简的双线性重采样骨干网络能够可靠训练。对生成器权重做指数加权移动平均可进一步抑制极小极大振荡，前提是在存在批量归一化时重新校准其运行统计量。最后，定量图像评估通过 Fréchet 距离（:eqref:`eq_gan_fid`）、Kernel Inception 距离（:eqref:`eq_gan_kid`）和 $K$-NN 精确率与召回率比较真实与生成的特征云，并始终以真实对真实的有限样本下界进行校准。

## 练习题

1. **梯度惩罚权重与图像分辨率。** 由于 $\nabla_x D(x)$ 的量纲是长度的倒数，惩罚权重 $\gamma$ 取决于图像分辨率和像素缩放。
    1. 设 $U$ 通过把每个像素复制成 $2 \times 2$ 块，将 $64 \times 64$ 图像 $x$ 上采样到 $128 \times 128$，并设 $A$ 对每个 $2 \times 2$ 块取平均，使 $D' = D \circ A$ 满足 $D'(Ux) = D(x)$。用 $\|\nabla D(x)\|^2$ 表示 $\|\nabla D'(Ux)\|^2$，并求使 $128 \times 128$ 惩罚等于 $64 \times 64$ 惩罚的惩罚权重 $\gamma'$。
    1. 如果像素值归一化到 $[0, 1]$ 而非 $[-1, 1]$，$\gamma$ 应如何重新缩放？
    1. 将你在 (a) 中得到的结果与 StyleGAN2-ADA :cite:`Karras.Aittala.Hellsten.ea.2020` 中使用的启发式 $\gamma \propto r^2 / B$（分辨率 $r$、批量大小 $B$）联系起来。
   :exlabel:`ex_dcgan-penalty-weight-resolution`

1. [code] **无尺度评价器过拟合统计量。** 为了在不同分数尺度的目标之间比较评价器的记忆化程度，:citet:`Karras.Aittala.Hellsten.ea.2020` 定义

   $$
   \begin{aligned}
   r_v &= \frac{\mathbb{E}[D_{\textrm{train}}] - \mathbb{E}[D_{\textrm{holdout}}]}{\mathbb{E}[D_{\textrm{train}}] - \mathbb{E}[D_{\textrm{generated}}]}, \\
   r_t &= \mathbb{E}\big[\operatorname{sign}(D_{\textrm{train}})\big].
   \end{aligned}
   $$

    1. 证明 $r_v$ 对正仿射变换 $D \mapsto aD + c$（$a > 0$）不变，而原始差距 $\mathbb{E}[D_{\textrm{train}}] - \mathbb{E}[D_{\textrm{holdout}}]$ 随 $a$ 缩放，$r_t$ 依赖于平移量 $c$。
    1. 对于平移不变的配对评价器，$\mathbb{E}[\operatorname{sign}(D_{\textrm{train}} - D_{\textrm{holdout}})]$ 在 $D$ 的哪些变换下不变？当训练分数与保留分数具有完全相同的分布时它取什么值？
    1. 修改 `train_arm` 使其返回 `net_D`，并在 1,024 张图像上为三个分支分别计算 $r_v$ 和 $\mathbb{E}[\operatorname{sign}(D_{\textrm{train}} - D_{\textrm{holdout}})]$。
   :exlabel:`ex_dcgan-scale-free-overfitting-statistic`

1. [code] **FID 与 KID 的有限样本偏差。**
    1. 对 $n \in \{250, 500, 1000, 2000, 4059\}$，在五个随机划分上分别计算两个互不相交的 $n$ 张训练精灵图集合之间的真实对真实 FD 和 $\widehat{\mathrm{MMD}}^2$。
    1. 将 FD 对 $1/n$ 做线性回归并外推到 $1/n \to 0$（:citet:`Chong.Forsyth.2020`）。$n = 500$ 和 $n = 4{,}059$ 时的有限样本偏差有多大？
    1. 对 `RpGAN + R1 + R2` 生成器相对保留精灵图重复 $1/n$ 线性拟合。由于 $1/n$ 斜率取决于生成器的特征协方差，解释小 $n$ 时的有限样本偏差如何逆转两个生成器的排序。
   :exlabel:`ex_dcgan-measure-finite-sample-bias`

1. [code] **权重初始化与模式塌缩。** ● 将样本多样性定义为 `z_show` 上生成图像的平均成对特征距离除以 64 张保留精灵图的平均成对特征距离。
    1. 对无惩罚 `NS` 分支，在 He 扇入初始化以及 $\sigma \in \{0.01, 0.02, 0.05\}$ 的 $\mathcal{N}(0, \sigma^2)$ 初始化下，在 5,000 步内每 500 步记录一次样本多样性和 $\mathbb{E}_x[\|\nabla_x D(x)\|^2]$。评价器梯度范数的尖峰是否先于多样性的下降出现？
    1. 在三个种子上重复扇入初始化的运行，测量塌缩发生的步数在种子之间变化多大。
   :exlabel:`ex_dcgan-rerun-arm-classic-loss`

1. **FID 与 KID 捕获的矩。** ●
    1. 用二项式定理展开 KID 的三次核 $k(u, v) = (u^\top v / d + 1)^3$，证明总体 $\mathrm{MMD}^2(p, q)$ 等于

       $$\sum_{j=1}^{3} \binom{3}{j} d^{-j}\, \big\| \mathbb{E}_p[u^{\otimes j}] - \mathbb{E}_q[u^{\otimes j}] \big\|_F^2,$$

       从而比较了特征分布的前三阶矩。
    1. 在一维（$d = 1$）情形下，计算 $p = \mathcal{N}(0, 1)$ 与以下分布之间的总体 FID 和三次核 $\mathrm{MMD}^2$：(i) 平移指数分布 $X - 1$，其中 $X \sim \textrm{Exp}(1)$（均值 $0$、方差 $1$、偏度 $2$）；(ii) 对称混合分布 $\tfrac12\mathcal{N}(-a, 1 - a^2) + \tfrac12\mathcal{N}(a, 1 - a^2)$（$0 < a < 1$）。
   :exlabel:`ex_dcgan-moments-fid-kid`

1. **无泄漏数据增广。** ● 设 $F$ 为水平翻转算子，$T_\rho r = (1 - \rho)r + \rho\,F_\# r$ 为以概率 $\rho$ 翻转 $r$ 中样本所得到的分布。
    1. 当只以 $\rho = \tfrac12$ 翻转真实图像时（如 `sample_real` 中那样），生成器会朝 $T_{1/2} p$ 训练。如果比例为 $\alpha$ 的真实精灵图朝左且没有朝右的对应图，那么最优生成器的样本中朝右的比例是多少？
    1. 当 $T_\rho$ 在评价器内部同时作用于真实和生成图像时，利用 $F^2 = I$ 证明：只要 $\rho \neq \tfrac12$，就有 $T_\rho q = T_\rho p \implies q = p$（*无泄漏*，:citet:`Karras.Aittala.Hellsten.ea.2020`）；而在 $\rho = \tfrac12$ 时，任何共享 $p$ 的翻转对称化密度的分布都与 $p$ 不可区分。
   :exlabel:`ex_dcgan-augmentation-leaks`

[Discussions](https://d2l.discourse.group/t/36812)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §16.5]{.kicker}

Deep Convolutional GANs and Architectural Stabilization<br>**转置卷积 · DCGAN 约定 · EMA 与批量归一化重校准 · 无归一化 R3GAN 骨干网络 · FID、KID 与精确率/召回率**
:::
:::

::: {.slide title="从扁平向量到 64×64 RGB 图像的扩展"}
[动机]{.kicker}

稠密 MLP 生成器（§{sec_basic_gan}）忽略二维局部性，给出了粗糙的 $28 \times 28$ 剪影；$64 \times 64$ RGB 更难：

::: {.cols .vc}
::: {.col}
- **高维空间合成：** 一幅 $64 \times 64$ RGB 图像包含由 $100$ 维潜抽样 $z \sim \mathcal{N}(0, I_{100})$ 生成的 $3 \times 64 \times 64 = 12{,}288$ 个相关像素值。
- **基准数据集（$40{,}597$ 张宝可梦精灵图）：** 缩放到 $64 \times 64$ 并归一化到 $[-1, 1]$，划分为 $36{,}538$ 张训练精灵图和 $4{,}059$ 张保留测试精灵图，用于定量评估。
- **两个引导性问题：** (1) 零中心梯度惩罚（$R_1 + R_2$）能否取代批量归一化和架构性稳定器？(2) 在没有似然的情况下，如何为图像保真度和模式覆盖率打分？
:::

::: {.col .fig}
@!dcgan-the-pokemon-sprites-2
:::
:::
:::

::: {.slide title="用转置卷积进行空间上采样"}
[分辨率加倍]{.kicker}

::: {.cols .vc}
::: {.col}
$$n_{\textrm{out}} = s(n - 1) + k - 2p$$

- **分辨率加倍层级：** 阶段 1（$k = 4, s = 1, p = 0$）将 $1 \times 1$ 投影为 $4 \times 4$；阶段 2–5（$k = 4, s = 2, p = 1$）在 $4 \to 8 \to 16 \to 32 \to 64$ 上将空间宽度加倍。
- **棋盘重叠陷阱（Odena 等，2016）：** 当卷积核大小 $k$ 不被步幅 $s$ 整除时（如 $k = 3, s = 2$），相邻输出像素获得交替的重叠计数（$2, 1, 2, 1$），留下棋盘状伪影。
:::

::: {.col .fig}
@fig:ch16-gan-transposed-conv
:::
:::
:::

::: {.slide title="2015 年 DCGAN 架构与稳定器"}
[架构约定]{.kicker}

Radford、Metz 和 Chintala（2015）通过五条架构约定稳定了无惩罚的非饱和 logistic 损失：

::: {.cols .vc}
::: {.col}
1. **全卷积层级：** 在 $G$ 中用转置卷积（$512 \to 256 \to 128 \to 64 \to 3$）、在 $D$ 中用带步幅的卷积取代所有汇聚层和全连接层。
2. **批量归一化：** 在每次卷积之后归一化激活，*但*生成器输出层和判别器输入块除外。
3. **激活、初始化与 Adam：** $G$ 中用 ReLU + 输出 $\tanh$；$D$ 中全程用 leaky ReLU（$\text{slope} = 0.2$）；权重取自 $\mathcal{N}(0, 0.02^2)$；Adam 使用减小的动量 $\beta_1 = 0.5$。
:::

::: {.col .fig .big}
![](../img/mdl-gan-dcgan.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="实现 DCGAN 生成器与评价器块" only="pytorch"}
[代码构建]{.kicker}

::: {.cols}
::: {.col}
@dcgan-generator-1
:::

::: {.col}
@dcgan-generator-3
:::
:::
:::

::: {.slide title="实现 DCGAN 生成器与评价器块" only="jax"}
[代码构建]{.kicker}

DCGAN 的初始化：卷积核取自 $\mathcal{N}(0, 0.02^2)$，批量归一化缩放取自 $\mathcal{N}(1, 0.02^2)$，运行平均以 $0.9$ 衰减：

@-dcgan-generator-1[1-9]
:::

::: {.slide title="实现 DCGAN 生成器与评价器块（续）" only="jax"}
[代码构建]{.kicker}

生成器块用转置卷积上采样；评价器块用带步幅的卷积下采样：

@-dcgan-generator-1[11-]
:::

::: {.slide title="实现 DCGAN 生成器与评价器块（网络）" only="jax"}
[代码构建]{.kicker}

堆叠这些块将 100 维潜向量映射为 $64 \times 64$ 的 RGB 图像，并映射回单个分数：

@dcgan-generator-3
:::

::: {.slide title="EMA 权重平均与批量归一化重校准" only="pytorch"}
[阻尼旋转轨道]{.kicker}

由于极小极大梯度迭代围绕均衡点旋转（§{sec_gan_convergence}），它们的质心比最后一次迭代更靠近解。因此我们从生成器参数的**指数加权移动平均（EMA）**中采样：

::: {.cols .vc}
::: {.col}
- **半衰期参数化（$n_{1/2}$ 步，$\beta = 2^{-1/n_{1/2}}$）：**
  $$\bar{\theta} \leftarrow \beta\,\bar{\theta} + (1 - \beta)\,\theta$$
  我们将半衰期设为 $32{,}000$ 张图像（批量大小 $256$ 时为 $n_{1/2} = 125$ 步；批量大小 $64$ 时为 $500$ 步）。
- **陷阱：陈旧的批量归一化统计量：** 从在线网络复制运行均值/方差缓冲区会与平均后的权重 $\bar{\theta}$ 不匹配。训练结束后，我们在 `train()` 模式下运行 $100$ 个新的前向批次（$0.9^{100} \approx 3 \times 10^{-5}$），为 $\bar{\theta}$ 重校准批量归一化缓冲区。
:::

::: {.col .fig}
@dcgan-training-with-the-classic-loss-4
:::
:::
:::

::: {.slide title="EMA 权重平均与批量归一化重校准" only="jax"}
[阻尼旋转轨道]{.kicker}

由于极小极大梯度迭代围绕均衡点旋转（§{sec_gan_convergence}），它们的质心比最后一次迭代更靠近解。因此我们从生成器参数的**指数加权移动平均（EMA）**中采样：

::: {.cols .vc}
::: {.col}
- **半衰期参数化（$n_{1/2}$ 步，$\beta = 2^{-1/n_{1/2}}$）：**
  $$\bar{\theta} \leftarrow \beta\,\bar{\theta} + (1 - \beta)\,\theta$$
  我们将半衰期设为 $32{,}000$ 张图像（批量大小 $256$ 时为 $n_{1/2} = 125$ 步；批量大小 $64$ 时为 $500$ 步）。
- **陷阱：陈旧的批量归一化统计量：** 从在线网络复制运行均值/方差缓冲区会与平均后的权重 $\bar{\theta}$ 不匹配。训练结束后，我们在 `train()` 模式下运行 $100$ 个新的前向批次（$0.9^{100} \approx 3 \times 10^{-5}$），为 $\bar{\theta}$ 重校准批量归一化缓冲区。
:::

::: {.col .fig}
@-dcgan-training-with-the-classic-loss-4[1-12]
:::
:::
:::

::: {.slide title="EMA 权重平均与批量归一化重校准（续）" only="jax"}
[阻尼旋转轨道]{.kicker}

`average` 是一次编译后的更新：它把副本的每个参数移向在线模型，并复制其他状态，例如批量归一化统计量：

@dcgan-training-with-the-classic-loss-4[13-]
:::

::: {.slide title="DCGAN 在宝可梦精灵图上的训练结果"}
[20 轮基线]{.kicker}

用经典非饱和 logistic 损失将 DCGAN 训练 $20$ 轮（批量大小 $256$ 下共 $2{,}840$ 步，$\text{lr} = 2 \times 10^{-4}, \beta_1 = 0.5$）得到可辨认、多样的精灵图：

::: {.cols .vc}
::: {.col}
@!dcgan-training-with-the-classic-loss-2

- **目视检查：** 生成的精灵图在白色背景上呈现多样的轮廓与配色，不过纹理带有高频斑块。
- **低于均衡的评价器损失：** 尽管 `loss_D`（$\sim 0.25\text{--}0.45$）始终远低于随机猜测水平 $2\log 2 \approx 1.39$，批量归一化和 $\mathcal{N}(0, 0.02^2)$ 初始化防止了模式塌缩。
:::

::: {.col .fig}
@!dcgan-training-with-the-classic-loss-3
:::
:::
:::

::: {.slide title="为什么去掉批量归一化？R3GAN 极简骨干网络"}
[从启发式到带惩罚的目标]{.kicker}

::: {.cols .vc}
::: {.col}
- **为什么 $R_1 + R_2$ 要移除批量归一化？** 批量归一化耦合小批量中的所有样本，使 $R_1$ 和 $R_2$ 惩罚的独立逐样本输入梯度 $\nabla_{x_i} D(x_i)$ 失效。
- **极简无归一化架构（受 R3GAN 启发，Huang 等，2024）：**
  - **双线性重采样 + $3 \times 3$ 卷积：** 取代 $4 \times 4$ 转置/带步幅卷积，避免棋盘伪影。
  - **无归一化层且无输出 $\tanh$：** $G$（$2.8\text{M}$ 参数，从可学习的 $4 \times 4 \times 128$ 常量 + 投影后的 $z$ 出发）和 $D$（$1.6\text{M}$ 参数）均使用斜率 $0.2$ 的 leaky ReLU，配合 He 扇入初始化 $\mathrm{Var}(w) = \frac{2}{(1 + 0.2^2)\,n_{\mathrm{in}}}$。
:::

::: {.col .fig}
![](../img/mdl-gan-backbone.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="实现无归一化生成器" layout="tight"}
[代码架构]{.kicker}

::: {.cols .vc}
::: {.col}
- **4×4 主干 + 4 个双线性阶段：** 将可学习的 $4 \times 4 \times 128$ 常量张量与投影后的潜向量拼接，并通过双线性重采样 + $3 \times 3$ 卷积 + leaky ReLU 进行上采样：

:::

::: {.col .fig}
@fig:ch16-gan-normfree-gen
:::
:::
:::

::: {.slide title="实现无归一化生成器（代码）" layout="tight"}
[代码架构]{.kicker}

@dcgan-a-modern-minimal-backbone-1

:::

::: {.slide title="实现无归一化评价器" layout="tight"}
[代码架构]{.kicker}

::: {.cols .vc}
::: {.col}
- **独立的批量行：** 镜像 $G$ 的结构，使用四个 $3 \times 3$ 卷积、leaky ReLU 与双线性下采样阶段，在不使用 BatchNorm 的情况下降到 $4 \times 4$ 特征图 $\phi(x)$：

:::

::: {.col .fig}
@fig:ch16-gan-normfree-critic
:::
:::
:::

::: {.slide title="实现无归一化评价器（代码）" layout="tight"}
[代码架构]{.kicker}

@-dcgan-a-modern-minimal-backbone-2

:::

::: {.slide title="受控的三臂目标消融"}
[实验设计]{.kicker}

我们从相同的初始权重出发，将无归一化骨干网络训练三次（Adam $\beta_1 = 0$、$\beta_2 = 0.99$、$\text{lr} = 2 \times 10^{-4}$、批量大小 $64$、水平翻转、EMA 半衰期 $500$ 步），每次只改变一个目标函数成分：

| 实验臂 | 评价器损失 $L(D)$ | 梯度惩罚 $\frac{\gamma}{2}(R_1 + R_2)$ | 训练步数 | 检验的假设 |
| :--- | :--- | :--- | :--- | :--- |
| **`NS`** | 经典 logistic（`gan_loss_D`） | $\gamma = 0$（无） | $6{,}000$ | 普通骨干网络能否在没有 BatchNorm 或惩罚的情况下训练？ |
| **`NS + R1 + R2`** | 经典 logistic（`gan_loss_D`） | $\gamma = 10$ | $12{,}000$ | 零中心惩罚 $R_1 + R_2$ 能否取代 BatchNorm？ |
| **`RpGAN + R1 + R2`** | 相对配对（`rpgan_loss_D`） | $\gamma = 10$ | $12{,}000$ | 成对排序能否优于带惩罚的经典 log 损失？ |

@!dcgan-loss-a-b-on-one-backbone-2
:::

::: {.slide title="评价器陡峭度、成对准确率与排序权重" layout="tight"}
[训练动态轨迹]{.kicker}

每隔 $250$ 步记录 $\mathbb{E}_x[\|\nabla_x D(x)\|^2]$、成对排序准确率 $\hat{P}(D(x) > D(x'))$ 以及相对排序权重 $w_{\mathrm{Rp}} = \mathbb{E}[\sigma(D(x') - D(x))]$，可以解释无惩罚训练为何塌缩：

::: {.cols .vc}
::: {.col}
- **评价器陡峭度（$\mathbb{E}_x\|\nabla_x D\|^2$，左）：** 没有 $R_1 + R_2$ 时，评价器梯度范数高出 $100\times$（$1\text{--}8$，而两个带惩罚实验臂均约为 $\sim 0.01$）。
- **准确率与排序权重（中、右）：** 三个评价器都能正确排序超过 $90\%$ 的样本对，因此单看排序准确率无法预警塌缩。然而，无惩罚评价器把 $w_{\mathrm{Rp}}$ 压到 $0.15$ 以下，而带惩罚评价器维持较小的 logit 间隔（$w_{\mathrm{Rp}} \in [0.25, 0.40]$，中位差 $\approx 0.7$）。
:::

::: {.col}
@!dcgan-loss-a-b-on-one-backbone-4
:::
:::
:::

::: {.slide title="视觉对比：惩罚防止塌缩"}
[生成的精灵图网格]{.kicker}

在相同的 $64$ 个潜向量 `z_show` 上评估全部四个 EMA 生成器：

@!dcgan-loss-a-b-on-one-backbone-3

- 没有 BatchNorm 或 $R_1 + R_2$ 时，无惩罚的 `NS` 实验臂完全塌缩为均匀的灰色纹理，而两个带惩罚实验臂（`NS + R1 + R2` 与 `RpGAN + R1 + R2`）在干净的白色背景上生成清晰、多样的精灵轮廓。
:::

::: {.slide title="特征空间评估：FID 与 KID" layout="tight"}
[定量质量指标]{.kicker}

为了定量比较生成器，我们通过预训练特征提取器 $\phi(x) \in \mathbb{R}^d$ 嵌入真实图像与生成图像，并计算特征分布之间的闭式距离：

- **Fréchet Inception Distance（FID；Heusel 等，2017）：** 对真实特征与生成特征分别拟合高斯 $\mathcal{N}(\mu_p, \Sigma_p)$ 与 $\mathcal{N}(\mu_q, \Sigma_q)$，并计算其平方 $W_2$ 距离：
  $$\mathrm{FID} = \|\mu_p - \mu_q\|^2 + \operatorname{tr}\!\Big(\Sigma_p + \Sigma_q - 2\big(\Sigma_p^{1/2}\Sigma_q\Sigma_p^{1/2}\big)^{1/2}\Big)$$
  捕获前两阶矩；存在正的 $O(1/n)$ 有限样本协方差偏差。
- **Kernel Inception Distance（KID；Bińkowski 等，2018）：** 使用三次多项式核 $k(u, v) = (u^\top v / d + 1)^3$ 的无偏 $\widehat{\mathrm{MMD}}^2$（比较至三阶矩；对任意样本量 $n$ 均无偏）。
:::

::: {.slide title="特征空间评估：FID 与 KID（代码）" layout="tight"}
[定量质量指标]{.kicker}

@dcgan-measuring-sample-quality

:::

::: {.slide title="保真度与覆盖度：k-NN 精确率与召回率" layout="tight"}
[k-NN 支撑集估计]{.kicker}

诸如 FID 或 KID 的单一距离会把**样本保真度差**（不真实的伪影）与**模式覆盖度差**（模式丢弃）混为一谈。Kynkäänniemi 等（2019）在特征空间中使用 $K$ 近邻球（$K = 3$）将两者分开：

- 对每个真实特征 $\phi(x_i)$，画出到达其 $K$ 个最近真实邻居的欧氏球 $B(\phi(x_i), r_i)$；在生成特征中类似地定义 $B(\phi(x'_j), r'_j)$：
  $$\mathrm{precision} = \frac{1}{n_q}\sum_{j=1}^{n_q}\mathbb{1}\!\left[\phi(x'_j) \in \bigcup_i B\big(\phi(x_i), r_i\big)\right]$$
  $$\mathrm{recall} = \frac{1}{n_p}\sum_{i=1}^{n_p}\mathbb{1}\!\left[\phi(x_i) \in \bigcup_j B\big(\phi(x'_j), r'_j\big)\right]$$
- 当生成器塌缩为单一输出时，其半径 $r'_j \to 0$，导致 **$\mathrm{recall} \to 0$**。
:::

::: {.slide title="保真度与覆盖度：k-NN 精确率与召回率（代码）" layout="tight"}
[k-NN 支撑集估计]{.kicker}

@dcgan-precision-and-recall

:::

::: {.slide title="以真-真基线为参照评分训练结果" layout="tall-output"}
[为 4,059 张精灵图评分]{.kicker}

使用 3 块 CIFAR-10 分类器 `FeatureCNN` 的 128 维特征（$64 \times 64$ 精灵图平均池化到 $32 \times 32$），我们在两次独立的潜抽样中，用 $n = 4{,}059$ 个生成样本对 $4{,}059$ 张保留精灵图评分：

@!dcgan-scoring-the-two-runs

- **1. 真-真基线：** 两个不相交的真实集合评分为 $\mathrm{FD} \approx 0.18$（有限样本协方差偏差）、$\widehat{\mathrm{MMD}}^2 \approx 0.000$，精确率/召回率为 $0.95$。
:::

::: {.slide title="以真-真基线为参照评分训练结果（续）"}
[为 4,059 张精灵图评分]{.kicker}

- **2. 塌缩与带惩罚实验臂：** 无惩罚的 `NS` 评分为 $\mathrm{FD} \approx 64\text{--}72$，$\mathrm{recall} = 0.00$；加入 $R_1 + R_2$ 后 FD 降低十倍（$\sim 3.5\text{--}5.5$），精确率恢复到 $\sim 0.35\text{--}0.4$，召回率恢复到 $\sim 0.4$。
- **3. 特征网络不变性：** 由于 $2 \times 2$ 池化到 $32 \times 32$ 的 `FeatureCNN` 抹平了 DCGAN 的高频斑块，DCGAN 尽管在 $64 \times 64$ 下看起来斑块更多，却取得最低的 FD（$\sim 2.0$）。
:::

::: {.slide title="潜空间插值与像素交叉渐变"}
[检验流形平滑性]{.kicker}

为检验 `RpGAN + R1 + R2` 学到的是平滑的图像流形而非记忆离散模板，我们在 $64$ 对潜编码之间线性插值，$z_t = (1 - t)z_0 + t z_1$（$t \in [0, 1]$），并将 $G(z_t)$ 与逐像素交叉渐变 $(1 - t)G(z_0) + t G(z_1)$ 比较：

::: {.cols .vc}
::: {.col}
- **流形内过渡：** 中间潜步保持生成器的完整 3-NN 特征精确率（$\sim 0.35\text{--}0.38$），并在形状与颜色上平滑过渡，没有离散跳变。
- **流形外交叉渐变：** 逐像素混合会产生重影式双重曝光，其特征精确率减半（$\sim 0.18\text{--}0.21$）。
:::

::: {.col .fig .big}
@!dcgan-latent-interpolation
:::
:::
:::

::: {.slide title="评价器过拟合与非泄漏增强"}
[小数据泛化陷阱]{.kicker}

::: {.cols .vc}
::: {.col}
- **小数据集过拟合风险：** 在 $R_1 + R_2$ 下，$36{,}538$ 张精灵图上的训练-保留评价器差距保持很小（$+0.02\text{--}0.05$），但更小的数据集需要数据增强来防止评价器记忆。
- **为何只增强真实图像会泄漏：** 仅对真实图像施加随机翻转 $T_\rho$，会训练 $G$ 去匹配 $T_\rho p$（生成严格朝左精灵图的朝右副本）。
- **非泄漏增强（ADA / DiffAugment）：** 在 $D$ 内部对**真实与生成**图像都施加可逆的 $T_\rho$（$\rho \neq \frac{1}{2}$），使得 $T_\rho q = T_\rho p \implies q = p$。
:::

::: {.col .fig .big}
@fig:ch16-gan-nonleaking-aug
:::
:::
:::

::: {.slide title="概念检查：卷积、指标与翻转"}
[检验你的理解]{.kicker}

检验你对卷积 GAN 架构与评估指标的理解：

1. **$\gamma$ 的分辨率缩放：** 假设把 $64 \times 64$ 图像 $x$ 通过将每个像素复制为 $2 \times 2$ 块的方式上采样到 $128 \times 128$（$Ux$），且 $128 \times 128$ 评价器 $D'(Ux) = D(x)$ 将每个 $2 \times 2$ 块平均回原样。$\|\nabla D'(Ux)\|^2$ 与 $\|\nabla D(x)\|^2$ 相比如何？为保持惩罚不变，$\gamma'$ 必须如何随分辨率 $r$ 缩放？
2. **从精确率与召回率诊断失败模式：** 生成器 A 的 $(\text{precision}, \text{recall}) = (0.78, 0.01)$，而生成器 B 的 $(\text{precision}, \text{recall}) = (0.12, 0.68)$。两个生成器各自表现出哪种失败模式？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 由于 $x$ 的每个像素以各 $\frac{1}{4}$ 的权重分散到 $Ux$ 的 $4$ 个像素中，$\|\nabla D'(Ux)\|^2 = 4 \cdot \frac{1}{16}\|\nabla D(x)\|^2$ $= \mathbf{\frac{1}{4}\|\nabla D(x)\|^2}$。当分辨率翻倍时，为保持惩罚不变，权重必须变为四倍：**$\gamma' = 4\gamma \propto r^2$**。
2. **生成器 A** 精确率高但召回率接近零：它遭受**模式塌缩**（只从一个或少数几个模式中生成逼真样本）。**生成器 B** 精确率低但召回率高：它广泛覆盖数据支撑集，但产生许多**低保真 / 含噪离群图像**。
:::
:::

::: {.slide title="概念检查：卷积、指标与翻转（续）"}
[检验你的理解]{.kicker}

3. **水平翻转泄漏：** 假设比例为 $\alpha$ 的真实精灵图朝左且没有朝右的对应物，而其他所有精灵图都是镜像对称的。如果仅对真实训练图像以概率 $\frac{1}{2}$ 翻转，那么最优生成器生成的样本中有多大比例会朝右？

::: {.d2l-note .fragment .fade-up}
**答案：**

3. 生成器匹配翻转对称化后的分布 $T_{1/2}p$，其中朝左的非对称质量 $\alpha$ 有一半被翻转为朝右——因此生成样本中有 **$\alpha / 2$** 的比例朝右。
:::
:::

::: {.slide title="小结：卷积 GAN 与图像评估"}
[核心要点]{.kicker}

::: {.cols .vc}
::: {.col}
- **从 DCGAN 启发式到 R3GAN：** 双线性重采样 + $3 \times 3$ 卷积消除了转置卷积棋盘伪影，而去掉 BatchNorm 使批量行保持独立，从而实现精确的逐样本 $R_1 + R_2$ 梯度惩罚。
- **EMA 权重平均：** 平滑旋转式极小极大轨道（$\bar{\theta} \leftarrow \beta\bar{\theta} + (1-\beta)\theta$）；存在 BatchNorm 时，需要 $100$ 个新的 `train()` 前向批次来重校准 BatchNorm 缓冲区。
- **互补的特征指标：** 以 $+O(1/n)$ 的真-真基线校准 **FID**，使用 **KID** 进行无偏的有限 $n$ 比较，并报告 **$K$-NN 精确率与召回率**，以区分保真度与模式覆盖度。
:::

::: {.col .fig}
@fig:ch16-gan-eval-summary
:::
:::
:::
