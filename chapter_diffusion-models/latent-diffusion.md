# 潜扩散与 Transformer
:label:`sec_diffusion-latent`

直接在像素空间运行扩散模型，意味着去噪网络在每个采样步骤都要对每个像素求值。虽然 $28 \times 28$ 的灰度图像只包含 $784$ 个值，但一张 $512 \times 512$ 的 RGB 照片包含 $786{,}432$ 个值，而且如 :numref:`subsec_diffusion-design-space-scales` 所示，这些高频维度中的大多数只承载了难以察觉的细微纹理。*潜扩散*（latent diffusion） :cite:`Rombach.Blattmann.Lorenz.ea.2022` 将感知压缩与语义生成分离开来：先用一个变分自动编码器（VAE）把每张图像压缩成一个较低维的*潜变量*空间网格，再让扩散模型在这个潜空间中训练和采样，每步的 FLOPs 只需原来的很小一部分，而解码器只在每个生成样本上运行一次。

第二个架构转变是用*扩散 Transformer*（DiT） :cite:`Peebles.Xie.2023` 取代卷积 U-Net，它将图像或潜变量网格处理为由自适应层归一化（`adaLN-Zero`）调制的分块词元序列。在本节中，我们将在 Fashion-MNIST 上训练一个 KL 正则化的卷积自动编码器，在其 $7 \times 7 \times 4$ 潜变量上运行速度流匹配，诊断解码器失真与潜变量可建模性之间的权衡 :cite:`Dieleman.2025`，并在不同计算规模下比较 U-Net 与 DiT 主干。

```{.python .input #latent-diffusion-latent-diffusion-and-transformers}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #latent-diffusion-latent-diffusion-and-transformers}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #latent-diffusion-latent-diffusion-and-transformers-1}
%%tab pytorch
torch.set_float32_matmul_precision('high')  # tf32 matmuls on tensor cores
```

## 感知压缩

### 像素的代价

每个采样步骤都会在整张图像上对网络求值。卷积会在
每个像素位置施加其卷积核，因此 U-Net 的代价随像素数量
增长；注意力会将每个位置与所有其他位置比较，因此
其代价随位置数量的平方增长。一张 $512 \times 512$ 的彩色图像包含
$512 \cdot 512 \cdot 3 = 786{,}432$ 个数值，而一个五十步的采样器
会把每个数值都触及五十次。这些数值中的大多数描述的是细节。
将图像写在傅里叶基下：每张图像中频率不超过 $k$
个周期的频率数量按 $k^2$ 增长，因此大多数坐标属于精细
频率，而在 :numref:`subsec_diffusion-design-space-scales` 中，
Fashion-MNIST 图像的功率从每张图像 1 个周期到
14 个周期下降了三个数量级。大量精细坐标所携带的
图像功率很少。

率失真理论为我们提供了“该丢弃什么”的词汇：对于
每个失真水平，率失真函数是编码每张图像所需的最少比特数
（:numref:`subsec_mdl-rate-distortion`）。观众会忽略哪些
比特是关于人的问题，而不是关于平方误差的问题，
:citet:`Rombach.Blattmann.Lorenz.ea.2022` 通过观察给出了答案：
自然图像的似然模型把大部分比特花在曲线的
低失真端，也就是没人能察觉的细节上。他们把这种*感知压缩*
交给自动编码器，把*语义压缩*
——也就是对图像内容建模——交给扩散模型。
Stable Diffusion 的自动编码器将一张 $512 \times 512 \times 3$ 的图像
映射为一个 $64 \times 64 \times 4$ 的潜变量，数值少了 48 倍。每个扩散
步骤都在潜变量上工作，而解码器只在每个样本上运行一次。

什么样的潜变量才算好？它必须保留足够的信息让解码器恢复
图像，同时又要容易让扩散模型学习，而这两者是相互拉扯的：
一个存下每个像素的潜变量可以完美重建，
但也会像像素本身一样难以建模。:citet:`Dieleman.2025` 为这一权衡命名了三个
量。*率*（rate）是潜变量包含多少个数值，
*失真*（distortion）是解码器损失了多少信息，而*可建模性*（modelability）是
潜变量上的生成模型表现得有多好。我们的自动编码器将 784
个数值映射到一个具有四个通道的 $7 \times 7$ 网格，率为 196 个数值
（:numref:`fig_diffusion-latent-pipeline`）。

![潜扩散。编码器将图像映射到更小的潜变量，扩散模型在潜变量上训练和采样，解码器将采样得到的潜变量映射回图像。上：我们的自动编码器，从 $28 \times 28 \times 1$（784 个数值）到 $7 \times 7 \times 4$（196 个）。下：Stable Diffusion 的自动编码器，从 $512 \times 512 \times 3$（786,432 个）到 $64 \times 64 \times 4$（16,384 个）。](../img/mdl-diffusion-latent-pipeline.svg)
:label:`fig_diffusion-latent-pipeline`

### 自动编码器

可建模性是三者中最不直观的，所以我们先说明
扩散模型需要从潜变量中得到什么。它需要一个已知的尺度，
以便高斯路径的噪声可以据此校准；不能有孤立的离群值；
而且相邻的潜变量应当解码出相似的图像，这样稍有偏差的
潜变量仍然能给出合理的图像。只为重建而训练的
自动编码器无法保证其中任何一点。没有什么能阻止它把编码
存储在一千的尺度上，或者把两个相邻编码分别解码成一只鞋
和一件衬衫。

变分自动编码器（VAE）:cite:`Kingma.Welling.2014` 为这三点提供了补救。
编码器为 196 个潜变量数值中的每一个输出一个均值 $\boldsymbol\mu$
和一个标准差 $\mathbf{s}$，潜变量通过 $\mathbf{z} = \boldsymbol\mu + \mathbf{s} \odot \boldsymbol\xi$
抽取，其中 $\boldsymbol\xi$ 为标准正态噪声，解码器再将 $\mathbf{z}$ 映射为
重建结果 $\hat{\mathbf{x}}$。
损失在重建误差之上加入一项，
将每个潜变量数值拉向标准正态分布：

$$\mathcal{L}(\mathbf{x}) = \frac{1}{784}\,\|\mathbf{x} - \hat{\mathbf{x}}\|^2 + \frac{\beta}{196} \sum_{j=1}^{196} \tfrac{1}{2}\left(\mu_j^2 + s_j^2 - 1 - \log s_j^2\right).$$

这个求和项是 Kullback–Leibler 散度
$D_{\mathrm{KL}}\big(\mathcal{N}(\boldsymbol\mu, \mathrm{diag}(\mathbf{s}^2))
\,\|\, \mathcal{N}(\mathbf{0}, \mathbf{I})\big)$，也就是证据下界中的那一项
（:numref:`sec_mdl-latent-em-elbo`），而 $\beta$ 是它的权重
（不是调度中的 $\beta_k$）。对照这三个需求来看，这个损失做了
两件事。把每个 $\mu_j$ 拉向零、把每个 $s_j$ 拉向一，可以固定
尺度并惩罚离群值。在训练时用大小为 $\mathbf{s}$ 的噪声抽取
$\mathbf{z}$，会让解码器看到那些大约游走了 $\mathbf{s}$ 的编码，
因此它学会把它们解码得相似，这就满足了第三个需求。

这一切发生到什么程度取决于 $\beta$。在我们选择的 $\beta = 10^{-4}$ 下，
重建仍然占主导。在这个权重下，KL 项固定了
尺度，并防止编码器的噪声坍缩到零，但它
远不足以让相邻潜变量解码得相似。这是否重要
并不明显，我们将在下文对此进行测量。

大型系统的自动编码器还会加入更多内容。它们通常会配合一个
对图像块打分的判别器以及感知损失一起训练，因为
平方误差会把合理的纹理平均成模糊
（:numref:`sec_gan_beyond`）；近期一个大型自动编码器 ViTok-v2 在扩展规模时
放弃了判别器，改用固定的感知损失
:cite:`Hansen-Estruch.Chen.Ramanujan.ea.2026`。我们的自动编码器两者都不需要，因为
它在黑色背景的小灰度图像上保留了四分之一的数值，而
Stable Diffusion 的自动编码器只保留了照片的四十八分之一。
其他自动编码器会将潜变量量化为离散词元
:cite:`Esser.Rombach.Ommer.2021,Chang.Zhang.Jiang.ea.2022`，这会给出一个
有界的编码，无需校准尺度，并且正是掩码扩散
（:numref:`sec_diffusion-discrete`）所适用的输入类型。

我们的自动编码器堆叠了 U-Net 的残差块（不含
嵌入），宽度为 64 和 128；其编码器将分辨率减半两次，得到
一个 $7 \times 7$ 网格，每个潜变量通道对应一个均值和一个对数方差，
解码器则与之镜像对称。

```{.python .input #latent-diffusion-the-autoencoder}
%%tab pytorch
class Autoencoder(nn.Module):  #@save
    """Residual convolutional autoencoder from 28x28x1 images to a 7x7
    Gaussian latent and back; returns the reconstruction and the KL term."""
    def __init__(self, latent_channels=4, ch=64, num_blocks=2):
        super().__init__()
        blocks = lambda a, b: [d2l.UNetBlock(a, b)] + [
            d2l.UNetBlock(b, b) for _ in range(num_blocks - 1)]
        down = lambda c: nn.Conv2d(c, c, 3, stride=2, padding=1)
        head = lambda a, b: [nn.GroupNorm(8, a), nn.SiLU(),
                             nn.Conv2d(a, b, 3, padding=1)]
        self.encoder = nn.Sequential(
            nn.Conv2d(1, ch, 3, padding=1), *blocks(ch, ch),
            down(ch), *blocks(ch, 2 * ch),                       # 14 x 14
            down(2 * ch), *blocks(2 * ch, 2 * ch),               # 7 x 7
            *head(2 * ch, 2 * latent_channels))  # mean and log variance
        self.decoder = nn.Sequential(
            nn.Conv2d(latent_channels, 2 * ch, 3, padding=1),
            *blocks(2 * ch, 2 * ch),
            nn.Upsample(scale_factor=2), *blocks(2 * ch, ch),    # 14 x 14
            nn.Upsample(scale_factor=2), *blocks(ch, ch),        # 28 x 28
            *head(ch, 1))

    def encode(self, x):
        mean, log_var = self.encoder(x).chunk(2, dim=1)
        return mean, log_var.clamp(-30, 20)

    def forward(self, x):
        mean, log_var = self.encode(x)
        z = mean + (0.5 * log_var).exp() * torch.randn_like(mean)
        kl = 0.5 * (mean ** 2 + log_var.exp() - 1 - log_var).mean()
        return self.decoder(z), kl
```

```{.python .input #latent-diffusion-the-autoencoder}
%%tab jax
class Autoencoder(nnx.Module):  #@save
    """Residual convolutional autoencoder from 28x28x1 images to a 7x7
    Gaussian latent and back; returns the reconstruction and the KL term."""
    def __init__(self, latent_channels=4, ch=64, num_blocks=2, *, rngs):
        blocks = lambda a, b: [d2l.UNetBlock(a, b, rngs=rngs)] + [
            d2l.UNetBlock(b, b, rngs=rngs) for _ in range(num_blocks - 1)]
        conv = lambda a, b, **kw: d2l.Conv(a, b, (3, 3), rngs=rngs, **kw)
        down = lambda c: conv(c, c, strides=2, padding=1)
        up = lambda x: jnp.repeat(jnp.repeat(x, 2, axis=1), 2, axis=2)
        head = lambda a, b: [nnx.GroupNorm(a, num_groups=8, epsilon=1e-5,
                                           use_fast_variance=False,
                                           rngs=rngs), nnx.silu, conv(a, b)]
        self.encoder = nnx.Sequential(
            conv(1, ch), *blocks(ch, ch),
            down(ch), *blocks(ch, 2 * ch),                       # 14 x 14
            down(2 * ch), *blocks(2 * ch, 2 * ch),               # 7 x 7
            *head(2 * ch, 2 * latent_channels))  # mean and log variance
        self.decoder = nnx.Sequential(
            conv(latent_channels, 2 * ch), *blocks(2 * ch, 2 * ch),
            up, *blocks(2 * ch, ch),                             # 14 x 14
            up, *blocks(ch, ch),                                 # 28 x 28
            *head(ch, 1))

    def encode(self, x):
        mean, log_var = jnp.split(self.encoder(x), 2, axis=-1)
        return mean, jnp.clip(log_var, -30, 20)

    def __call__(self, x, key):
        mean, log_var = self.encode(x)
        z = mean + jnp.exp(0.5 * log_var) * jax.random.normal(key, mean.shape)
        kl = 0.5 * (mean ** 2 + jnp.exp(log_var) - 1 - log_var).mean()
        return self.decoder(z), kl
```

我们使用 :numref:`sec_diffusion-denoising` 中的 `d2l.train_regression` 对其训练 20,000 次更新，
它会在损失上运行 Adam，并返回
训练后的模型、其权重的移动平均以及损失值。学习率
沿余弦衰减到零，因此最终权重不需要
再做平均。在开始之前先说一句成本：本节训练两个
自动编码器和十四个扩散模型，每个都训练 20,000 次更新，在
一块 RTX 4090 上整个 notebook 大约运行一个半小时，在 CPU 上则
要长得多。

```{.python .input #latent-diffusion-the-autoencoder-1}
%%tab pytorch
X, y, X_test, y_test = d2l.load_fashion_mnist_pm1()
dev = X.device

def batch_fn():
    return X[torch.randint(0, len(X), (128,), device=dev)]

def ae_loss(ae, x, beta=1e-4):
    x_hat, kl = ae(x)
    return ((x_hat - x) ** 2).mean() + beta * kl

torch.manual_seed(1)
ae, _, _ = d2l.train_regression(d2l.Autoencoder().to(dev), ae_loss, batch_fn,
                                20_000, cosine=True)
print(f'{d2l.num_params(ae) / 1e6:.2f}M parameters')
```

```{.python .input #latent-diffusion-the-autoencoder-1}
%%tab jax
X, y, X_test, y_test = d2l.load_fashion_mnist_pm1()

def batch_fn(key):
    return X[jax.random.randint(key, (128,), 0, len(X))]

def ae_loss(ae, x, key, beta=1e-4):
    x_hat, kl = ae(x, key)
    return ((x_hat - x) ** 2).mean() + beta * kl

ae, _, _ = d2l.train_regression(d2l.Autoencoder(rngs=nnx.Rngs(1)), ae_loss,
                                batch_fn, 20_000, jax.random.key(1),
                                cosine=True)
print(f'{d2l.num_params(ae) / 1e6:.2f}M parameters')
```

第一行显示八张测试图像，第二行显示解码器对它们
潜变量均值的输出。

```{.python .input #latent-diffusion-the-autoencoder-2}
%%tab pytorch
with torch.no_grad():
    x_hat = ae.decoder(ae.encode(X_test[:8])[0])
d2l.show_gray(torch.cat([X_test[:8], x_hat]), 2, 8);
```

```{.python .input #latent-diffusion-the-autoencoder-2}
%%tab jax
encode = nnx.jit(lambda ae, x: ae.encode(x))      # mean and log variance
decoder = nnx.jit(lambda ae, z: ae.decoder(z))
x_hat = decoder(ae, encode(ae, X_test[:8])[0])
d2l.show_gray(jnp.concatenate([X_test[:8], x_hat]), 2, 8);
```

这些重建结果很难与原图区分。为了度量它们，我们
使用 :numref:`sec_diffusion-images` 中的 Fréchet 距离（FD），即
对一个小型分类器 `d2l.FeatureCNN` 从两组图像中提取的特征
所拟合的高斯分布之间的距离。两组真实图像
也会因偶然性而有所不同，因此我们把两组互不相交的 5,000 张
测试图像之间的 FD 打印出来作为*下限*（floor）。本节所有 FD 都使用 5,000 张图像；在
1,000 张时，下限大约高出五倍
（:numref:`subsec_diffusion-fd-reference`）。

```{.python .input #latent-diffusion-the-autoencoder-3}
%%tab pytorch
cnn = d2l.fashion_feature_cnn(X, y)
f_ref = d2l.fd_features(cnn, X_test[:5000])

def fd(imgs):
    """FD of images against the first 5,000 test images."""
    return d2l.fid_score(d2l.fd_features(cnn, imgs), f_ref)

print(f'floor, the other 5,000 test images: FD {fd(X_test[5000:]):.2f}')
```

```{.python .input #latent-diffusion-the-autoencoder-3}
%%tab jax
cnn = d2l.fashion_feature_cnn(X, y)
f_ref = d2l.fd_features(cnn, X_test[:5000])

def fd(imgs):
    """FD of images against the first 5,000 test images."""
    return d2l.fid_score(d2l.fd_features(cnn, imgs), f_ref)

print(f'floor, the other 5,000 test images: FD {fd(X_test[5000:]):.2f}')
```

现在我们使用 `fd`，将剩余的 5,000 张测试图像
`X_test[5000:]` 分批编码再解码，以同时度量逐像素平方重建
误差和重建 Fréchet 距离 `fd_rec`：

```{.python .input #latent-diffusion-the-autoencoder-4}
%%tab pytorch
x_hat = d2l.batched(lambda x: ae.decoder(ae.encode(x)[0]), X_test[5000:])
fd_rec = fd(x_hat)
print(f'reconstructions: squared error {((x_hat - X_test[5000:]) ** 2).mean():.4f}'
      f' per pixel, FD {fd_rec:.2f}')
```

```{.python .input #latent-diffusion-the-autoencoder-4}
%%tab jax
x_hat = d2l.batched(lambda x: decoder(ae, encode(ae, x)[0]), X_test[5000:])
fd_rec = fd(x_hat)
print(f'reconstructions: squared error {((x_hat - X_test[5000:]) ** 2).mean():.4f}'
      f' per pixel, FD {fd_rec:.2f}')
```

这些重建的 FD 为 0.6 到 0.8，而下限为 0.17，
逐像素平方误差约为 0.004。这就是自动编码器的
失真，也是一个完美潜变量模型的得分：如果
扩散模型抽取的潜变量与编码器产生的完全一致，
解码器就会把它们变成重建结果，
最多只相差编码器的少量噪声。
下面的每个潜变量模型都要对照这个数字来阅读。
它是一个参考值而不是下界，原因将在下面的扰动测试中说明。

我们将训练集编码一次，并打印潜变量的标准差、
编码器 $\mathbf{s}$ 的平均值，以及所有潜变量值的超额峰度；
对于正态分布，超额峰度为零，而当少数值远离中心时，
它会变得很大。

```{.python .input #latent-diffusion-the-autoencoder-5}
%%tab pytorch
encoded = d2l.batched(lambda x: torch.cat(ae.encode(x), 1), X)
mu, log_var = encoded.chunk(2, dim=1)       # mean and log variance
s = (0.5 * log_var).exp()
z = mu + s * torch.randn_like(mu)
scale = 1 / z.std().item()
kurtosis = (((z - z.mean()) * scale) ** 4).mean() - 3
print(f'latent std {z.std():.2f} (scale factor {scale:.2f}), encoder std '
      f'{s.mean():.3f}, excess kurtosis {kurtosis:.2f}')
```

```{.python .input #latent-diffusion-the-autoencoder-5}
%%tab jax
encoded = d2l.batched(lambda x: jnp.concatenate(encode(ae, x), -1), X)
mu, log_var = jnp.split(encoded, 2, axis=-1)  # mean and log variance
s = jnp.exp(0.5 * log_var)
z = mu + s * jax.random.normal(jax.random.key(2), mu.shape)
scale = 1 / float(z.std())
kurtosis = (((z - z.mean()) * scale) ** 4).mean() - 3
print(f'latent std {z.std():.2f} (scale factor {scale:.2f}), encoder std '
      f'{s.mean():.3f}, excess kurtosis {kurtosis:.2f}')
```

这些潜变量的标准差略低于 1，因此我们将它们乘以
一个约为 1.05 的因子 $c$，使其达到路径噪声的单位方差，
而超额峰度接近零或为负：
不存在重尾。三个需求中有两个已经满足。编码器的
标准差为 0.02 到 0.03，因此在训练期间，解码器看到的每个
编码都被大约 3% 的潜变量分布范围所模糊，几乎从不会超过
十分之一。第三个需求——略有偏差的潜变量应当解码成
合理的图像——正是这个较弱的 KL 项无法提供的。

## 潜空间中的扩散

### 同样的回归，只是换了潜变量

在自动编码器固定之后，变化的只有数据，这正是该方案的
吸引力所在：前面几节构建的一切都可以直接
沿用。每个批次从编码器的分布中重新抽取 128 张训练图像的潜变量，
$\mathbf{z}_0 =
c\,(\boldsymbol\mu + \mathbf{s} \odot \boldsymbol\xi)$，正如 :citet:`Rombach.Blattmann.Lorenz.ea.2022` 所做的那样。我们
在 :numref:`sec_diffusion-gaussian-paths` 的线性路径上训练：构造
$\mathbf{z}_t = (1 - t)\,\mathbf{z}_0 + t\,\boldsymbol\epsilon$，并将
网络输出回归到速度 $\boldsymbol\epsilon - \mathbf{z}_0$ 上。

尺度因子很重要，因为该路径将数据与单位方差的噪声混合。
标准差为 5 的潜变量会在每个时刻把
log-SNR 平移 $\log 25$（练习
:exref:`ex_latent-scale-factor`），Stable Diffusion 正是因此将其
潜变量乘以 0.18215。网络是 :numref:`sec_diffusion-images` 中的 U-Net，
只是输入和输出通道数改为四个，同一个
`loss_fn` 同时适用于图像和潜变量。

```{.python .input #latent-diffusion-the-same-regression-on-latents-1}
%%tab pytorch
path = d2l.GaussianPath.linear()
loss_fn = d2l.regression_loss(path, 'velocity')  # for images or latents

def latent_batch_fn():
    i = torch.randint(0, len(mu), (128,), device=dev)
    return (mu[i] + s[i] * torch.randn_like(mu[i])) * scale

torch.manual_seed(3)
_, unet_latent, _ = d2l.train_regression(
    d2l.UNet(ch=64, in_channels=4, out_channels=4).to(dev), loss_fn,
    latent_batch_fn, 20_000)
```

```{.python .input #latent-diffusion-the-same-regression-on-latents-1}
%%tab jax
path = d2l.GaussianPath.linear()
loss_fn = d2l.regression_loss(path, 'velocity')  # for images or latents

def latent_batch_fn(key):
    k1, k2 = jax.random.split(key)
    i = jax.random.randint(k1, (128,), 0, len(mu))
    return (mu[i] + s[i] * jax.random.normal(k2, mu[i].shape)) * scale

_, unet_latent, _ = d2l.train_regression(
    d2l.UNet(ch=64, in_channels=4, out_channels=4, rngs=nnx.Rngs(3)),
    loss_fn, latent_batch_fn, 20_000, jax.random.key(3))
```

作为参考，我们在像素上训练同一个 U-Net。两次运行都进行 20,000 次
更新，是 :numref:`sec_diffusion-samplers` 预算的两倍，因为
下面的 Transformer 需要更长的训练，而这个像素模型也是它们的
参考。

```{.python .input #latent-diffusion-the-same-regression-on-latents-2}
%%tab pytorch
torch.manual_seed(4)
_, unet_pixel, _ = d2l.train_regression(d2l.UNet(ch=64).to(dev), loss_fn,
                                        batch_fn, 20_000)
```

```{.python .input #latent-diffusion-the-same-regression-on-latents-2}
%%tab jax
_, unet_pixel, _ = d2l.train_regression(d2l.UNet(ch=64, rngs=nnx.Rngs(4)),
                                        loss_fn, batch_fn, 20_000,
                                        jax.random.key(4))
```

`sample` 使用 `d2l.ode_sample`（:numref:`sec_diffusion-integration`）的 50 个 Euler 步骤，
从固定噪声中抽取 5,000 个样本，而 `decode`
则撤销尺度因子并解码潜变量。下面第一行是
像素模型的样本，第二行是潜变量模型解码后的样本。

```{.python .input #latent-diffusion-the-same-regression-on-latents-3}
%%tab pytorch
def sample(net, shape, n=5000):
    """n samples by 50 Euler steps from fixed noise, 1,000 at a time."""
    gen = torch.Generator(dev).manual_seed(0)
    noise = torch.randn(n, *shape, device=dev, generator=gen)
    pred = d2l.make_pred(net, path, 'velocity')
    return d2l.batched(lambda x: d2l.ode_sample(pred, x, path.sigma_bars(50)),
                       noise)

def decode(z):
    return d2l.batched(lambda z_k: ae.decoder(z_k / scale), z)

latent_shape, image_shape = (4, 7, 7), (1, 28, 28)
x_pixel = sample(unet_pixel, image_shape)
x_latent = decode(sample(unet_latent, latent_shape))
fd_pixel, fd_latent = fd(x_pixel), fd(x_latent)
print(f'FD: pixel U-Net {fd_pixel:.2f}, latent U-Net {fd_latent:.2f}')
d2l.show_gray(torch.cat([x_pixel[:8], x_latent[:8]]), 2, 8);
```

```{.python .input #latent-diffusion-the-same-regression-on-latents-3}
%%tab jax
@nnx.jit
def euler50(net, noise):
    pred = d2l.make_pred(net, path, 'velocity')
    return d2l.ode_sample(pred, noise, path.sigma_bars(50))

def sample(net, shape, n=5000):
    """n samples by 50 Euler steps from fixed noise, 1,000 at a time."""
    noise = jax.random.normal(jax.random.key(0), (n, *shape))
    return d2l.batched(lambda x: euler50(net, x), noise)

def decode(z):
    return d2l.batched(lambda z_k: decoder(ae, z_k / scale), z)

latent_shape, image_shape = (7, 7, 4), (28, 28, 1)
x_pixel = sample(unet_pixel, image_shape)
x_latent = decode(sample(unet_latent, latent_shape))
fd_pixel, fd_latent = fd(x_pixel), fd(x_latent)
print(f'FD: pixel U-Net {fd_pixel:.2f}, latent U-Net {fd_latent:.2f}')
d2l.show_gray(jnp.concatenate([x_pixel[:8], x_latent[:8]]), 2, 8);
```

两行都显示出可辨认的服饰。潜变量模型的 FD
约为 2（2.0 到 2.2），像素模型约为 1.5。两者都是无条件的，
本节所有模型也都是如此，因此都不能与
:numref:`sec_diffusion-images` 中类别条件模型的 0.8 相比较。

潜变量模型节省了什么？`train_step_gflops` 统计
一个训练步骤在 128 个输入上的浮点运算次数（包括前向和反向），
单位为十亿次（GFLOP）。

```{.python .input #latent-diffusion-the-same-regression-on-latents-5}
%%tab pytorch
def train_step_gflops(net, loss_fn, shape, batch_size=128):  #@save
    """GFLOP of one training step, forward and backward, on a batch of zeros
    of the given shape."""
    # A local import, so that d2l needs nothing beyond its header's imports
    from torch.utils.flop_counter import FlopCounterMode
    x = torch.zeros(batch_size, *shape, device=next(net.parameters()).device)
    with FlopCounterMode(display=False) as counter:
        loss_fn(net, x).backward()
    return counter.get_total_flops() / 1e9
```

```{.python .input #latent-diffusion-the-same-regression-on-latents-5}
%%tab jax
def train_step_gflops(net, loss_fn, shape, batch_size=128):  #@save
    """GFLOP of one training step, forward and backward, on a batch of zeros
    of the given shape: XLA's estimate for the step lowered for the CPU (for
    a GPU it leaves out the convolutions)."""
    graphdef, params, rest = nnx.split(net, nnx.Param, ...)
    grad = jax.grad(lambda p, r, x, key: loss_fn(nnx.merge(graphdef, p, r),
                                                 x, key))
    args = jax.device_put((params, rest, jnp.zeros((batch_size, *shape)),
                           jax.random.key(0)), jax.devices('cpu')[0])
    return jax.jit(grad).lower(*args).cost_analysis()['flops'] / 1e9
```

在四通道潜变量 U-Net（`latent_shape`）和单通道像素 U-Net（`image_shape`）上
评估 `train_step_gflops`，可以直接比较
它们每一步的算术代价：

```{.python .input #latent-diffusion-the-same-regression-on-latents-4}
%%tab pytorch
gflops_latent = d2l.train_step_gflops(
    d2l.UNet(ch=64, in_channels=4, out_channels=4).to(dev), loss_fn,
    latent_shape)
gflops_pixel = d2l.train_step_gflops(d2l.UNet(ch=64).to(dev), loss_fn,
                                     image_shape)
print(f'GFLOP per training step: latent U-Net {gflops_latent:.0f}, '
      f'pixel U-Net {gflops_pixel:.0f}')
```

```{.python .input #latent-diffusion-the-same-regression-on-latents-4}
%%tab jax
gflops_latent = d2l.train_step_gflops(
    d2l.UNet(ch=64, in_channels=4, out_channels=4, rngs=nnx.Rngs(0)), loss_fn,
    latent_shape)
gflops_pixel = d2l.train_step_gflops(d2l.UNet(ch=64, rngs=nnx.Rngs(0)),
                                     loss_fn, image_shape)
print(f'GFLOP per training step: latent U-Net {gflops_latent:.0f}, '
      f'pixel U-Net {gflops_pixel:.0f}')
```

潜变量 U-Net 每步大约需要十几个 GFLOP，
像素 U-Net 大约需要 200 GFLOP。
无论是在训练中还是在每个采样步骤中，
对潜变量网络的每次求值所需算术量都不到十分之一。

### 解码器容忍度与模型误差

因此，潜变量模型便宜得多，但也差了一些：它的 FD 大约是
像素模型的 1.4 倍，是重建结果的三倍左右。
用 Dieleman 的术语来说，196 个数值的率带来了 0.6 到
0.8 的失真，而从那里到样本的距离衡量的是可建模性。
这个差距从何而来？有两个原因值得怀疑。
潜变量模型抽取的潜变量可能与编码器的不同，这是它自身的误差。或者它
抽取的潜变量可能只是略有偏差，而一个在仅移动了约 3% 分布范围的
编码上训练的解码器，可能会把它们变成很差的图像。
较弱的 KL 项让第二个原因显得很有可能。

为了区分这两者，我们构建一个能容忍错误编码的解码器，检验
它确实如此，然后在它的潜变量上训练潜变量模型。如果不容忍
导致了这个差距，那么它们的样本应该会向重建结果靠近。
候选者是第二个自动编码器，用十倍的 KL 权重训练。
检验方法是解码故意出错的潜变量：取另外 5,000 张测试图像的
潜变量均值，加上 $\sigma$ 倍潜变量标准差的高斯噪声。
我们先来预测结果：第二个编码器应该会把编码模糊得更多，因此它的
解码器应该能容忍更大的误差，但重建效果会更差。

```{.python .input #latent-diffusion-reading-the-result-1}
%%tab pytorch
torch.manual_seed(9)
ae_10, _, _ = d2l.train_regression(
    d2l.Autoencoder().to(dev), lambda ae, x: ae_loss(ae, x, beta=1e-3),
    batch_fn, 20_000, cosine=True)
```

```{.python .input #latent-diffusion-reading-the-result-1}
%%tab jax
ae_10, _, _ = d2l.train_regression(
    d2l.Autoencoder(rngs=nnx.Rngs(9)),
    lambda ae, x, key: ae_loss(ae, x, key, beta=1e-3), batch_fn, 20_000,
    jax.random.key(9), cosine=True)
```

`perturbed_decodes` 打印编码器标准差与潜变量标准差之比、
重建误差和 FD，以及对于每个 $\sigma$，
解码图像的均方变化及其 FD。

```{.python .input #latent-diffusion-reading-the-result-2}
%%tab pytorch
def perturbed_decodes(ae, x, sigmas=(0.1, 0.3, 0.5)):
    """Decode the latent means of x, and the means plus Gaussian noise of
    sigma times their standard deviation."""
    mu, log_var = d2l.batched(lambda x: torch.cat(ae.encode(x), 1),
                              x).chunk(2, dim=1)
    x_rec = d2l.batched(ae.decoder, mu)
    print(f'  encoder std {(0.5 * log_var).exp().mean() / mu.std():.3f}, '
          f'reconstructions: error {((x_rec - x) ** 2).mean():.4f}, '
          f'FD {fd(x_rec):.2f}')
    gen = torch.Generator(dev).manual_seed(0)
    eps = torch.randn(mu.shape, device=dev, generator=gen)
    for sigma in sigmas:
        x_noisy = d2l.batched(ae.decoder, mu + sigma * mu.std() * eps)
        print(f'  sigma {sigma}: change {((x_noisy - x_rec) ** 2).mean():.4f} '
              f'per pixel, FD {fd(x_noisy):.2f}')

for beta, model in ((1e-4, ae), (1e-3, ae_10)):
    print(f'beta {beta:g}')
    perturbed_decodes(model, X_test[5000:])
```

```{.python .input #latent-diffusion-reading-the-result-2}
%%tab jax
def perturbed_decodes(ae, x, sigmas=(0.1, 0.3, 0.5)):
    """Decode the latent means of x, and the means plus Gaussian noise of
    sigma times their standard deviation."""
    mu, log_var = jnp.split(
        d2l.batched(lambda x: jnp.concatenate(encode(ae, x), -1), x), 2,
        axis=-1)
    x_rec = d2l.batched(lambda z: decoder(ae, z), mu)
    print(f'  encoder std {jnp.exp(0.5 * log_var).mean() / mu.std():.3f}, '
          f'reconstructions: error {((x_rec - x) ** 2).mean():.4f}, '
          f'FD {fd(x_rec):.2f}')
    eps = jax.random.normal(jax.random.key(0), mu.shape)
    for sigma in sigmas:
        x_noisy = d2l.batched(lambda z: decoder(ae, z),
                              mu + sigma * mu.std() * eps)
        print(f'  sigma {sigma}: change {((x_noisy - x_rec) ** 2).mean():.4f} '
              f'per pixel, FD {fd(x_noisy):.2f}')

for beta, model in ((1e-4, ae), (1e-3, ae_10)):
    print(f'beta {beta:g}')
    perturbed_decodes(model, X_test[5000:])
```

两个预测都成立。十倍权重使编码器把每个编码模糊了
约五分之一的潜变量分布范围，是之前的七倍，
而它的重建结果 FD 大约差了 0.3。在半个分布范围处，弱
解码器的 FD 跃升到 3 以上，而容忍型解码器则保持在 1.3 附近。然而
两者解码图像的变化量大致相同，每像素 0.053 到 0.055，
而另一者为 0.061 到 0.062。
更强的 KL 项并没有教会解码器忽略错误编码。
它教会的是把错误编码解码成一件不同但合理的服饰，而这正是 Fréchet 距离所奖励的。

打印结果中还有一个小小的意外。对于两个自动编码器，少量
噪声都会把 FD 降到重建结果以下（两者都在 $\sigma = 0.1$ 时如此，
容忍型解码器在 $\sigma = 0.3$ 时进一步下降），尽管
解码图像离原图更远了。一个可能的原因是，
对每个编码的均值进行解码得到的图像略微过于平滑，
是解码器在训练中见过的编码的平均，而少量
噪声恢复了真实图像的一部分多样性；
这里没有任何单元格对此进行测试。
无论如何，打印出的数字已经澄清了关键的一点：
重建 FD 是一个参考值，而不是任何潜变量模型都无法
超越的下界。

更容忍的解码器能给出更好的样本吗？`latent_unet_fd` 在给定自动编码器的潜变量上运行
上面的流程：一个潜变量 U-Net 训练 20,000 次更新，并用 50 个 Euler 步骤采样，然后返回
解码样本的 FD。我们为每个自动编码器训练两个，使用两个种子。

```{.python .input #latent-diffusion-reading-the-result-3}
%%tab pytorch
def latent_unet_fd(ae, seed):
    """FD of a latent U-Net trained on the latents of ae as above."""
    mu, log_var = d2l.batched(lambda x: torch.cat(ae.encode(x), 1),
                              X).chunk(2, dim=1)
    s = (0.5 * log_var).exp()
    c = 1 / (mu + s * torch.randn_like(mu)).std()   # the scale factor

    def latent_batch():
        i = torch.randint(0, len(mu), (128,), device=dev)
        return (mu[i] + s[i] * torch.randn_like(mu[i])) * c

    torch.manual_seed(seed)
    _, net, _ = d2l.train_regression(
        d2l.UNet(ch=64, in_channels=4, out_channels=4).to(dev), loss_fn,
        latent_batch, 20_000)
    z = sample(net, latent_shape)
    return fd(d2l.batched(lambda z_k: ae.decoder(z_k / c), z))

for beta, model in ((1e-4, ae), (1e-3, ae_10)):
    fds = [latent_unet_fd(model, seed) for seed in (10, 11)]
    print(f'beta {beta:g}: latent U-Net FD {fds[0]:.2f} and {fds[1]:.2f}')
```

```{.python .input #latent-diffusion-reading-the-result-3}
%%tab jax
def latent_unet_fd(ae, seed):
    """FD of a latent U-Net trained on the latents of ae as above."""
    mu, log_var = jnp.split(
        d2l.batched(lambda x: jnp.concatenate(encode(ae, x), -1), X), 2,
        axis=-1)
    s = jnp.exp(0.5 * log_var)
    key_z, key_train = jax.random.split(jax.random.key(seed))
    c = 1 / (mu + s * jax.random.normal(key_z, mu.shape)).std()  # scale

    def latent_batch(key):
        k1, k2 = jax.random.split(key)
        i = jax.random.randint(k1, (128,), 0, len(mu))
        return (mu[i] + s[i] * jax.random.normal(k2, mu[i].shape)) * c

    _, net, _ = d2l.train_regression(
        d2l.UNet(ch=64, in_channels=4, out_channels=4, rngs=nnx.Rngs(seed)),
        loss_fn, latent_batch, 20_000, key_train)
    z = sample(net, latent_shape)
    return fd(d2l.batched(lambda z_k: decoder(ae, z_k / c), z))

for beta, model in ((1e-4, ae), (1e-3, ae_10)):
    fds = [latent_unet_fd(model, seed) for seed in (10, 11)]
    print(f'beta {beta:g}: latent U-Net FD {fds[0]:.2f} and {fds[1]:.2f}')
```

并没有。十倍权重上的每个潜变量 U-Net 都比
弱权重上的每一个差大约半个点（0.4 到 0.8）。这至少是
任一组两个种子之间差距的两倍半，
而十倍权重自动编码器的样本也比它自己的
重建结果差得更远。如果不容忍是原因，那么容忍型解码器应该
缩小这个差距；但没有一次实验如此。扰动测试给出了第二条
线索。半个潜变量分布范围的噪声只让容忍型解码器的 FD 上升到
约 1.3，然而它的潜变量上训练的潜变量模型却得分 2.6 到 2.8。
因此无论这些模型错在哪里，都不是在正确潜变量上的一个小随机误差：
它们的误差比这更大，或者性质不同。
在我们的规模下，这个差距是潜变量模型自身的误差。

这并不能让自动编码器脱身。同一个 U-Net，用
同样的流程训练，在一个编码器的潜变量上表现得明显差于
另一个，所以编码器决定了潜变量模型任务的难度。
这就是 Dieleman 所说的可建模性，是自动编码器的一种属性，
只有训练好的扩散模型才能度量它。因此 KL 权重是一个
真正的选择，而在这里，小权重才是正确的：
更强的 KL 项让重建和样本都变差了。练习
:exref:`ex_latent-bottleneck` 将权重向两个方向进一步推进。

那么，究竟是什么让潜变量容易建模？
2024 年以来的工作更多指向潜变量所表示的内容，而不是 KL 权重。REPA
:cite:`Yu.Kwak.Jang.ea.2025` 增加了一个损失，将扩散模型的隐藏状态
与预训练图像编码器（如 DINOv2）的特征对齐，
训练达到给定样本质量的速度快了数倍。
表征自动编码器 :cite:`Zheng.Ma.Tong.ea.2026` 更进一步，
完全去掉了 KL 正则化的编码器：一个冻结的预训练编码器
提供潜变量，只训练一个解码器来反转它。这样的
潜变量通道数远多于压缩型潜变量，按照上面的推理
这本应是不利的，但扩散模型反而更容易学习它。
在这些潜变量中，相邻的点代表相似的对象，而不是
相似的像素。
看来，一个按语义组织的潜变量，比一个仅仅小而平滑的潜变量更重要。

在 $28 \times 28$ 下，这种权衡并不划算。像素模型本来就
很便宜，自动编码器还需要自己的一轮训练，
而潜变量样本的得分更差。

## Transformer 主干

U-Net 内建了卷积网络的假设：邻近像素最重要，
而且相同的特征可以出现在任何地方。
:numref:`sec_vision-transformer` 中的视觉 Transformer 做出的假设更少，
在图像分类上，它在少量数据训练时落后于卷积网络，
而在大量预训练后超越它们。
:citet:`Peebles.Xie.2023` 提出了同样的问题：
扩散是否也是如此？

### 分块与词元

DiT 像视觉 Transformer 一样读取输入。它把图像
切成 $p \times p$ 的分块，通过一个线性映射（核大小和步幅均为 $p$ 的卷积）
把每个分块映射为宽度为 $d$ 的向量，加上可学习的位置
嵌入，然后把这些词元送入预归一化的 Transformer 块
（:numref:`sec_transformer-block`）。当 $p = 4$ 时，一张 $28 \times 28$ 的图像
变成 49 个词元，每个词元对应 16 个像素；在我们的潜变量上，当 $p = 1$ 时，
49 个网格位置中的每一个都是一个包含四个数值的词元。

输出与分类器不同。去噪器返回与
输入形状相同的预测，因此 DiT 通过最后一个线性层
把每个词元映射为其分块的值，并重新组装这些分块。
每个词元预测自己分块的速度，并通过注意力获得所有其他词元的信息。
如果每个像素一个词元，图像的词元数将是 16 倍，
而注意力代价将是 256 倍。

### 自适应层归一化

Transformer 还需要时间 $t$，可能还需要一个标签。
:numref:`sec_diffusion-images` 中的 U-Net 通过将嵌入后的时间和标签的可学习投影
加到每个块的特征图上来解决这个问题，每个通道一个平移。
自适应层归一化保留了平移，并增加了缩放和门控。

层归一化会对每个词元进行标准化，并应用一个可学习的缩放和平移。
在*自适应层归一化*中，缩放 $\mathbf{a}$ 和平移 $\mathbf{b}$
由条件 $\mathbf{c}$ 计算得到，$\mathbf{c}$ 是时间嵌入
和标签嵌入之和，
条件还会为每个子层的输出设置一个*门控* $\mathbf{g}$。一个块的计算为

$$
\begin{aligned}
\mathbf{X} &\leftarrow \mathbf{X} + \mathbf{g}_1 \odot \mathrm{Attention}\big(\mathrm{LN}(\mathbf{X}) \odot (1 + \mathbf{a}_1) + \mathbf{b}_1\big),\\
\mathbf{X} &\leftarrow \mathbf{X} + \mathbf{g}_2 \odot \mathrm{MLP}\big(\mathrm{LN}(\mathbf{X}) \odot (1 + \mathbf{a}_2) + \mathbf{b}_2\big),
\end{aligned}
$$

其中 $\mathrm{LN}$ 本身没有缩放或平移，而六个向量
来自对 $\mathrm{SiLU}(\mathbf{c})$ 应用的一个线性层，由
图像的所有词元共享。因此，每张图像只需一个小矩阵乘法，就能在每个噪声水平下
以不同方式调高或调低每个子层的每个特征。

这个线性层从零开始初始化，因此得名 *adaLN-Zero*。此时所有门控都为
零，每个块计算的是恒等映射，最后一层同样
为零，输出也为零。训练从一个在所有位置都预测零
速度的网络开始，每个块随着其门控增长而逐渐发挥作用
（:numref:`fig_diffusion-dit-block`）。在整个块中，最值得记住的细节就是
从零开始的门控。:citet:`Peebles.Xie.2023`
将这一设计与把条件作为额外词元拼接、与对条件做
交叉注意力、以及与不带门控的自适应层归一化进行了比较，
adaLN-Zero 在四者中给出了最好的样本。练习
:exref:`ex_latent-zero-gate` 展示了零初始化对前两千次
更新的影响。

时间或标签是每张图像一个向量，这很适合自适应层
归一化。标题（caption）是一串向量，来自冻结文本编码器的
每个词元一个，而对于它，交叉注意力是自然的选择。在
*交叉注意力*中，$m$ 个图像词元提供查询，$n$ 个
标题词元提供键和值，因此输出每个图像词元对应一行，
保持图像的形状 :cite:`Rombach.Blattmann.Lorenz.ea.2022`；而
:citet:`Esser.Kulal.Blattmann.ea.2024` 的多模态 DiT 则将图像
和标题词元放入同一个序列中。在训练期间随机丢弃标题，
就使空标题成为无分类器引导的空标签
（:numref:`subsec_diffusion-images-guided`）。

![扩散 Transformer。左：$4 \times 4$ 分块变成 49 个带有可学习位置的词元。中：一个 DiT 块；条件 $\mathbf{c}$，即时间嵌入和标签嵌入之和，为每个子层设置一个平移、一个缩放和一个门控，且门控从零开始。右：最后的自适应层归一化和一个零初始化的线性层将每个词元映射到其分块。](../img/mdl-diffusion-dit-block.svg)
:label:`fig_diffusion-dit-block`

`DiTBlock` 在 :numref:`sec_vision-transformer` 的 `ViTBlock` 基础上构建该块，
其中 `ada` 为线性映射。

```{.python .input #latent-diffusion-adaptive-layer-norm-1}
%%tab pytorch
class DiTBlock(d2l.ViTBlock):  #@save
    """ViTBlock with adaLN-Zero: the condition c sets a shift, a scale and a
    gate for each sublayer; the gates start at zero."""
    def __init__(self, num_hiddens, mlp_num_hiddens, num_heads):
        super().__init__(num_hiddens, mlp_num_hiddens, num_heads, dropout=0.0,
                         use_bias=True)
        ln = lambda: nn.LayerNorm(num_hiddens, elementwise_affine=False,
                                  eps=1e-6)
        self.norm1, self.norm2 = ln(), ln()
        self.ada = nn.Sequential(nn.SiLU(),
                                 nn.Linear(num_hiddens, 6 * num_hiddens))
        nn.init.zeros_(self.ada[1].weight), nn.init.zeros_(self.ada[1].bias)

    def forward(self, X, c):
        shift1, scale1, gate1, shift2, scale2, gate2 = (
            self.ada(c)[:, None].chunk(6, dim=-1))
        X_mod = self.norm1(X) * (1 + scale1) + shift1
        X = X + gate1 * self.attention(X_mod, X_mod, X_mod)
        return X + gate2 * self.ffn(self.norm2(X) * (1 + scale2) + shift2)
```

```{.python .input #latent-diffusion-adaptive-layer-norm-1}
%%tab jax
class DiTBlock(d2l.ViTBlock):  #@save
    """ViTBlock with adaLN-Zero: the condition c sets a shift, a scale and a
    gate for each sublayer; the gates start at zero."""
    def __init__(self, num_hiddens, mlp_num_hiddens, num_heads, *, rngs):
        super().__init__(num_hiddens, mlp_num_hiddens, num_heads, 0.0,
                         use_bias=True, rngs=rngs)
        ln = lambda: nnx.LayerNorm(num_hiddens, epsilon=1e-6, use_scale=False,
                                   use_bias=False, rngs=rngs)
        self.norm1, self.norm2 = ln(), ln()
        zeros = nnx.initializers.zeros
        self.ada = nnx.Linear(num_hiddens, 6 * num_hiddens, kernel_init=zeros,
                              bias_init=zeros, rngs=rngs)

    def __call__(self, X, c):
        shift1, scale1, gate1, shift2, scale2, gate2 = jnp.split(
            self.ada(nnx.silu(c))[:, None], 6, axis=-1)
        X_mod = self.norm1(X) * (1 + scale1) + shift1
        X = X + gate1 * self.attention(X_mod, X_mod, X_mod)
        return X + gate2 * self.ffn(self.norm2(X) * (1 + scale2) + shift2)
```

`DiT` 加入了分块嵌入、可学习位置、时间和标签
嵌入，以及最后的自适应层归一化和线性层。

```{.python .input #latent-diffusion-adaptive-layer-norm-2}
%%tab pytorch
class DiT(nn.Module):  #@save
    """Diffusion transformer conditioned on a time t in [0, 1] and, with
    num_classes, on a label y; label num_classes means no label."""
    def __init__(self, img_size=28, patch_size=4, num_channels=1, width=256,
                 depth=6, num_heads=4, num_classes=None):
        super().__init__()
        self.width, self.num_classes = width, num_classes
        self.p, self.g = patch_size, img_size // patch_size
        self.patch = d2l.PatchEmbedding(img_size, patch_size, width,
                                        num_channels)
        self.pos = nn.Parameter(0.02 * torch.randn(1, self.g ** 2, width))
        self.time_mlp = d2l.make_mlp([width] * 3, nn.SiLU())
        self.label_emb = (nn.Embedding(num_classes + 1, width)
                          if num_classes else None)
        self.blks = nn.ModuleList([DiTBlock(width, 4 * width, num_heads)
                                   for _ in range(depth)])
        self.ln = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(width, 2 * width))
        self.out = nn.Linear(width, patch_size ** 2 * num_channels)
        for m in (self.ada[1], self.out):
            nn.init.zeros_(m.weight), nn.init.zeros_(m.bias)

    def forward(self, x, t, y=None):
        c = self.time_mlp(d2l.time_embedding(t, self.width))
        if y is not None:
            c = c + self.label_emb(y)
        X = self.patch(x) + self.pos
        for blk in self.blks:
            X = blk(X, c)
        shift, scale = self.ada(c)[:, None].chunk(2, dim=-1)
        X = self.out(self.ln(X) * (1 + scale) + shift)  # (n, g*g, p*p*c)
        n, g, p = len(x), self.g, self.p  # tokens back to pixels
        X = X.reshape(n, g, g, p, p, -1).permute(0, 5, 1, 3, 2, 4)
        return X.reshape(n, -1, g * p, g * p)
```

```{.python .input #latent-diffusion-adaptive-layer-norm-2}
%%tab jax
class DiT(nnx.Module):  #@save
    """Diffusion transformer (NHWC) conditioned on a time t in [0, 1] and,
    with num_classes, on a label y; label num_classes means no label."""
    def __init__(self, img_size=28, patch_size=4, num_channels=1, width=256,
                 depth=6, num_heads=4, num_classes=None, *, rngs):
        self.width, self.num_classes = width, num_classes
        self.p, self.g = patch_size, img_size // patch_size
        self.patch = d2l.PatchEmbedding(img_size, patch_size, width,
                                        num_channels, rngs=rngs)
        self.pos = nnx.Param(
            0.02 * rngs.params.normal((1, self.g ** 2, width)))
        self.time_mlp = d2l.make_mlp([width] * 3, nnx.silu, rngs=rngs)
        init = nnx.initializers.normal(1.0)  # N(0, 1), as in PyTorch
        self.label_emb = (nnx.Embed(num_classes + 1, width, rngs=rngs,
                                    embedding_init=init)
                          if num_classes else None)
        self.blks = nnx.List([DiTBlock(width, 4 * width, num_heads, rngs=rngs)
                              for _ in range(depth)])
        self.ln = nnx.LayerNorm(width, epsilon=1e-6, use_scale=False,
                                use_bias=False, rngs=rngs)
        zeros = nnx.initializers.zeros
        self.ada = nnx.Linear(width, 2 * width, kernel_init=zeros,
                              bias_init=zeros, rngs=rngs)
        self.out = nnx.Linear(width, patch_size ** 2 * num_channels,
                              kernel_init=zeros, bias_init=zeros, rngs=rngs)

    def __call__(self, x, t, y=None):
        c = self.time_mlp(d2l.time_embedding(t, self.width))
        if y is not None:
            c = c + self.label_emb(y)
        X = self.patch(x) + self.pos[...]
        for blk in self.blks:
            X = blk(X, c)
        shift, scale = jnp.split(self.ada(nnx.silu(c))[:, None], 2, axis=-1)
        X = self.out(self.ln(X) * (1 + scale) + shift)  # (n, g*g, p*p*c)
        n, g, p = x.shape[0], self.g, self.p  # tokens back to pixels
        X = X.reshape(n, g, g, p, p, -1).transpose(0, 1, 3, 2, 4, 5)
        return X.reshape(n, g * p, g * p, -1)
```

我们构建一个宽度为 256、深度为 6、具有四个头的 DiT，并将八张
图像和时间传入其中。

```{.python .input #latent-diffusion-adaptive-layer-norm-3}
%%tab pytorch
dit = d2l.DiT().to(dev)       # width 256, depth 6, 4 heads, 4 x 4 patches
x, t = X[:8], torch.rand(8, device=dev)
with torch.no_grad():
    tokens, out = dit.patch(x), dit(x, t)
print('images', tuple(x.shape), '-> tokens', tuple(tokens.shape),
      '-> output', tuple(out.shape))
print(f'parameters: DiT {d2l.num_params(dit) / 1e6:.2f}M, '
      f'U-Net {d2l.num_params(d2l.UNet(ch=64)) / 1e6:.2f}M')
print('output at initialization all zero:', bool((out == 0).all()))
```

```{.python .input #latent-diffusion-adaptive-layer-norm-3}
%%tab jax
dit = d2l.DiT(rngs=nnx.Rngs(0))  # width 256, depth 6, 4 heads, 4 x 4 patches
x, t = X[:8], jax.random.uniform(jax.random.key(5), (8,))
tokens, out = dit.patch(x), dit(x, t)
print('images', x.shape, '-> tokens', tokens.shape, '-> output', out.shape)
print(f'parameters: DiT {d2l.num_params(dit) / 1e6:.2f}M, U-Net '
      f'{d2l.num_params(d2l.UNet(ch=64, rngs=nnx.Rngs(0))) / 1e6:.2f}M')
print('output at initialization all zero:', bool((out == 0).all()))
```

未训练的输出恰好为零，正如所承诺的那样。DiT 有 739 万
个参数，是 U-Net 的六倍，但下面的扩展实验
发现两者每步的算术量大致相当。差异在于
各自如何使用权重：卷积在许多位置中的每一个上
应用少量权重，
而 DiT 只在 49 个词元上应用大量权重。

### 随计算量扩展

Transformer 比 U-Net 更好吗？在单一尺寸下，这个问题没有
普遍答案，因为任一种更大的网络都会击败更小的网络。
重要的是它们各自如何随着规模增长而改进。:citet:`Peebles.Xie.2023`
训练了四种尺寸的 DiT，每种都有三种分块大小。
在固定的训练步数下，随着网络每次前向传播的算术量增长，FID 稳步下降，
无论这种增长来自更大的网络还是更小的分块。
他们最大的模型训练了七百万步，在 $256 \times 256$ 的类别条件 ImageNet 上
创下了新的最佳 FID。

我们在自己的规模上对两种主干重复这一测量。两个 DiT 的
宽度和深度一起增长，每个头 64 维，与论文中大多数
模型一致：DiT-S（宽度 128，深度 4，两个头）和 DiT-M，也就是上面的模型。
两个 U-Net 将通道数翻倍，从 `ch=32` 到上面像素模型的 `ch=64`。
每个模型都在像素上用相同的损失和流程训练
20,000 次更新，使用不同种子训练两次，我们用
一个训练步骤的 FLOPs 来衡量其规模。

```{.python .input #latent-diffusion-scaling-with-compute-1}
%%tab pytorch
sizes = {'DiT-S': dict(width=128, depth=4, num_heads=2),
         'DiT-M': dict(width=256, depth=6, num_heads=4)}
nets = {'DiT-S': lambda: d2l.DiT(**sizes['DiT-S']),
        'DiT-M': lambda: d2l.DiT(**sizes['DiT-M']),
        'U-Net 32': lambda: d2l.UNet(ch=32),
        'U-Net 64': lambda: d2l.UNet(ch=64)}
seeds = {'DiT-S': (5, 12), 'DiT-M': (6, 13), 'U-Net 32': (7, 14),
         'U-Net 64': (15,)}  # the first U-Net 64 is the pixel model above
runs = {name: dict(fd=[]) for name in nets}
runs['U-Net 64'].update(fd=[fd_pixel], imgs=x_pixel[:8])
for name, make_net in nets.items():
    for seed in seeds[name]:
        torch.manual_seed(seed)
        net = make_net().to(dev)
        _, ema, _ = d2l.train_regression(net, loss_fn, batch_fn, 20_000)
        imgs = sample(ema, image_shape)
        runs[name]['fd'].append(fd(imgs))
        runs[name].setdefault('imgs', imgs[:8])
    runs[name].update(params=d2l.num_params(net), gflops=d2l.train_step_gflops(
        net, loss_fn, image_shape))
for name, run in runs.items():
    print(f'{name:8} {run["params"] / 1e6:5.2f}M parameters '
          f'{run["gflops"]:4.0f} GFLOP per step   FD '
          + ', '.join(f'{v:.2f}' for v in run['fd']))
```

```{.python .input #latent-diffusion-scaling-with-compute-1}
%%tab jax
sizes = {'DiT-S': dict(width=128, depth=4, num_heads=2),
         'DiT-M': dict(width=256, depth=6, num_heads=4)}
nets = {'DiT-S': lambda rngs: d2l.DiT(**sizes['DiT-S'], rngs=rngs),
        'DiT-M': lambda rngs: d2l.DiT(**sizes['DiT-M'], rngs=rngs),
        'U-Net 32': lambda rngs: d2l.UNet(ch=32, rngs=rngs),
        'U-Net 64': lambda rngs: d2l.UNet(ch=64, rngs=rngs)}
seeds = {'DiT-S': (5, 12), 'DiT-M': (6, 13), 'U-Net 32': (7, 14),
         'U-Net 64': (15,)}  # the first U-Net 64 is the pixel model above
runs = {name: dict(fd=[]) for name in nets}
runs['U-Net 64'].update(fd=[fd_pixel], imgs=x_pixel[:8])
for name, make_net in nets.items():
    for seed in seeds[name]:
        net = make_net(nnx.Rngs(seed))
        _, ema, _ = d2l.train_regression(net, loss_fn, batch_fn, 20_000,
                                         jax.random.key(seed))
        imgs = sample(ema, image_shape)
        runs[name]['fd'].append(fd(imgs))
        runs[name].setdefault('imgs', imgs[:8])
    runs[name].update(params=d2l.num_params(net), gflops=d2l.train_step_gflops(
        net, loss_fn, image_shape))
for name, run in runs.items():
    print(f'{name:8} {run["params"] / 1e6:5.2f}M parameters '
          f'{run["gflops"]:4.0f} GFLOP per step   FD '
          + ', '.join(f'{v:.2f}' for v in run['fd']))
```

我们将每个模型两次运行的平均 FD 与其每步 FLOPs
绘制在对数坐标轴上。

```{.python .input #latent-diffusion-scaling-with-compute-2}
%%tab pytorch, jax
curves = [[runs['DiT-S'], runs['DiT-M']], [runs['U-Net 32'], runs['U-Net 64']]]
d2l.plot([[run['gflops'] for run in curve] for curve in curves],
         [[sum(run['fd']) / 2 for run in curve] for curve in curves],
         'GFLOP per training step', 'FD (5,000 samples)',
         legend=['DiT-S, DiT-M', 'U-Net ch=32, 64'], xscale='log',
         yscale='log', fmts=('o-', 'D-'))
```

下面的每个差异都至少是其所涉及的两个模型
各自两次运行差距的两倍，因此三个结论是可靠的。
第一个是意外之处。DiT-S 的参数量与 `ch=64` 的 U-Net 一样多，126 万
对 120 万，但 FD 却是三倍；DiT-M 的参数量是六倍，
仍然落后。在 $28 \times 28$ 的服饰上，卷积内建的假设
比六倍的参数增长更有价值。

按计算量衡量，U-Net 在两个层级上仍然领先，只是差距更小。
在小规模端，`ch=32` 的 U-Net 每步约 50 GFLOP，得分
约 2.5，而 DiT-S 的算术量少三分之一，得分 4.5 到 4.9。在 200 GFLOP 附近，
U-Net 得分约 1.5，DiT-M 为 1.7 到 1.9。然而 Transformer 随规模增长
获益更多：5.8 倍的计算量将 DiT 的 FD 除以 2.5 到 2.8，
而四倍的计算量将 U-Net 的 FD 除以约 1.65。
它在图上的线更陡。

下面的行展示了 DiT-S、DiT-M 和两个
U-Net 的前八个样本，
它们从相同的噪声中抽取。

```{.python .input #latent-diffusion-scaling-with-compute-3}
%%tab pytorch
d2l.show_gray(torch.cat([run['imgs'] for run in runs.values()]), 4, 8);
```

```{.python .input #latent-diffusion-scaling-with-compute-3}
%%tab jax
d2l.show_gray(jnp.concatenate([run['imgs'] for run in runs.values()]), 4, 8);
```

四个模型在每一列中大多画出同一件服饰，因为每个模型
都在积分一个把噪声图像送到一张图像的 ODE；在一两列中
服饰本身发生了变化。仅凭这八列，很难看出
第一行的 FD 是最后一行的三倍。Fréchet
距离通过分类器特征比较数千个样本；我们的
眼睛只比较八个。

我们的四个点无法证明那个让 Transformer 在大规模成为主干的主张：
它能在跨越多个数量级的计算量上持续改进，而方法
只是简单地把它做得更宽、更深。这个趋势是 Peebles 和 Xie 的，不是
我们的。我们的图显示了更陡的斜率，但没有交叉。除了这个趋势之外，
Transformer 的吸引力还在于它的算术运算以大型矩阵乘积的形式运行，因此
训练大规模语言模型的方法可以直接迁移过来。

## 表示与主干的选择

本节的两半在最后一个实验中汇合。Transformer 在
潜空间中有帮助吗？我们在潜变量上训练 DiT-M，
分块大小为 1，这样它看到 49 个词元，与在像素上时一样，
每步花费相同的算术量，
是潜变量 U-Net 的十二到十七倍。

```{.python .input #latent-diffusion-scaling-with-compute-4}
%%tab pytorch
torch.manual_seed(8)
net = d2l.DiT(img_size=7, patch_size=1, num_channels=4,
              **sizes['DiT-M']).to(dev)
_, dit_latent, _ = d2l.train_regression(net, loss_fn, latent_batch_fn, 20_000)
gflops = d2l.train_step_gflops(net, loss_fn, latent_shape)
print(f'latent DiT-M, {gflops:.0f} GFLOP per step: FD '
      f'{fd(decode(sample(dit_latent, latent_shape))):.2f}; latent U-Net '
      f'{fd_latent:.2f}; reconstructions {fd_rec:.2f}')
```

```{.python .input #latent-diffusion-scaling-with-compute-4}
%%tab jax
net = d2l.DiT(img_size=7, patch_size=1, num_channels=4, **sizes['DiT-M'],
              rngs=nnx.Rngs(8))
_, dit_latent, _ = d2l.train_regression(net, loss_fn, latent_batch_fn, 20_000,
                                        jax.random.key(8))
gflops = d2l.train_step_gflops(net, loss_fn, latent_shape)
print(f'latent DiT-M, {gflops:.0f} GFLOP per step: FD '
      f'{fd(decode(sample(dit_latent, latent_shape))):.2f}; latent U-Net '
      f'{fd_latent:.2f}; reconstructions {fd_rec:.2f}')
```

潜变量 DiT-M 的 FD 约为 2（1.8 到 2.2），与
潜变量 U-Net（1.9 到 2.2）大致相同，并且和它们一样，落在
重建 FD 的三倍左右。
潜变量在这里也没有帮助 Transformer，因为在相同计算量下，
潜变量 DiT-M 并不比像素版本更好，而最好的像素模型击败了本节所有的潜变量模型。

那么，潜变量什么时候才值得配上一个自动编码器？它的节省随
像素数量增长，而它的代价——自动编码器的失真和更难的
建模问题——则不会。
在 $512 \times 512$ 下，Stable Diffusion 潜变量上的 U-Net
处理的位置少 64 倍，算术量也大约下降同样的倍数：
我们的像素 U-Net 处理的位置是潜变量版本的十六倍，所需算术量是其 13 到 18 倍。
这种节省适用于每一次训练更新和五十个采样步骤中的每一步，
在那个规模下它超过了自动编码器的代价。

对于 Transformer，算术量则不同。在
$64 \times 64 \times 4$ 潜变量上使用大小为 2 的分块时，DiT 看到 1,024 个词元；在像素上使用大小为 16
的分块时，它看到同样的 1,024 个词元，代价几乎相同（练习
:exref:`ex_latent-compression-arithmetic`）。自动编码器并没有为
Transformer 节省词元。它只是把 $16 \cdot 16 \cdot 3 =
768$ 个原始像素值的线性嵌入替换成了一个学习得到的非线性嵌入。
如此多值的线性嵌入很难应对噪声，因为噪声充满全部 768 个维度，而
图像却位于一个低得多的维度集合附近。
最近的两个设计围绕这个问题构建像素 Transformer。:citet:`Li.He.2026` 保留大分块，
预测干净图像而不是噪声或速度（练习
:exref:`ex_latent-large-patches`），而沙漏 Transformer
:cite:`Crowson.Baumann.Birch.ea.2024` 采用 U-Net 的多分辨率形状，
只在精细层级做局部注意力，因此其代价只与
像素数成线性关系。

总而言之：对于像素空间扩散在计算预算内可行的低分辨率图像，直接用 U-Net 在像素上扩散。
对于高分辨率图像，在轻度 KL 正则化自动编码器得到的潜变量上扩散，把自动编码器视为生成流水线的核心部分——它同时决定重建失真和潜变量可建模性——并在跨越大计算预算扩展时使用 DiT 主干。

## 小结

潜扩散通过一个 KL 正则化的自动编码器将图像压缩到较低维的空间网格中，将潜变量重新缩放到单位标准差，然后在潜空间中运行标准扩散或流匹配回归。
自动编码器在率（潜变量维度）、失真（重建 FD）和可建模性（扩散模型学习潜变量分布的难易程度）之间取得平衡：提高 KL 权重 $\beta$ 会让解码器对随机潜变量扰动更容忍，但会同时降低重建质量和生成样本的 FD。
对于去噪主干本身，扩散 Transformer（DiT）将图像或潜变量网格分块为词元，并通过 `adaLN-Zero`（带零初始化残差门控的自适应层归一化）注入条件。在 $28 \times 28$ 图像的小计算预算下，卷积 U-Net 在相同 FLOPs 下优于 DiT，而随着每步计算量的扩展，DiT 展现出更陡的改进斜率。

## 练习

1. **潜变量的尺度。** 线性路径将数据与单位方差的噪声混合。
    1. 假设每个潜变量值的标准差为 $\varsigma$ 而不是 1。
       证明它在时刻 $t$ 的信噪比为
       $\varsigma^2 (1 - t)^2 / t^2$，因此 log-SNR 在每个时刻都平移了
       $\log \varsigma^2$。
    1. $\varsigma = 5$ 的潜变量在什么时刻具有
       $\varsigma = 1$ 的潜变量在 $t = \tfrac12$ 时的信噪比？
       那么在均匀抽取的训练时间中，有多少比例落在信号仍然主导噪声的区间？
    1. [code] 在乘以 $5c$ 而不是 $c$ 的潜变量上训练潜变量 U-Net，
       并比较解码后的 FD。将结果与调度如何随分辨率变化联系起来
       （:numref:`subsec_diffusion-design-space-scales`）。
   :exlabel:`ex_latent-scale-factor`
1. **高分辨率下的词元。** Stable Diffusion 的自动编码器将
   一张 $512 \times 512 \times 3$ 的图像映射为 $64 \times 64 \times 4$。
    1. 在潜变量上使用大小为 2 的分块时，DiT 看到多少个词元？
       在像素上使用大小为 16 的分块时又看到多少个？两种情况下每个
       词元分别携带多少个数值？
    1. 宽度为 $d$ 的 DiT 块大约有 $12 d^2$ 个权重，一次训练
       步骤每个权重和每个词元大约花费六次 FLOPs，外加注意力。
       估计一个宽度 1,152、深度 28 的 DiT 在潜变量上使用分块 2、批量为 256 时，
       一次训练步骤的 FLOPs。
       其中注意力部分有多大？
    1. 对像素上分块 16 的情况重复该估计。自动编码器为 Transformer
       节省了这一步代价的多少，又为代价随位置数量增长的 U-Net
       节省了多少？
   :exlabel:`ex_latent-compression-arithmetic`
1. [code] **自动编码器的宽度与权重。** 率和 KL
   权重是自动编码器的两个设置。
    1. 训练潜变量通道数为 2、4 和 8 的自动编码器，报告
       每个的重建 FD，以及在每个上训练的潜变量 U-Net 的解码 FD。
       这两个数字中哪一个变化更大？随着潜变量变大，它们之间的差距会缩小吗？
       这对 Stable Diffusion 自动编码器的四个通道，
       以及后来模型的 16 个或更多通道意味着什么？
    1. 将本节的潜变量扰动测试扩展到
       $\beta \in \{0, 10^{-2}\}$，并同时打印潜变量标准差、
       编码器标准差和超额峰度。
       当 $\beta = 0$ 时，
       没有任何东西把潜变量的尺度约束到 1。
       为什么尺度因子 $c$ 仍然能让它们可用？
    1. 在两个新自动编码器上训练潜变量 U-Net。
       正文中的结论——更小的 KL 权重给出更好的样本——
       在 $\beta = 0$ 时是否仍然成立？
   :exlabel:`ex_latent-bottleneck`
1. [code] **为什么从零开始。** 将 `d2l.DiTBlock` 和 `d2l.DiT` 中 `ada` 层的
   零初始化替换为框架的默认初始化。
    1. 打印两种初始化下
       未训练网络输出的大小。
    1. 将两个 DiT-M 模型都训练 2,000 次更新，
       并绘制它们的损失曲线。
       通过初始化时的恒等映射来解释差异。
   :exlabel:`ex_latent-zero-gate`
1. **作为查找的交叉注意力。** 图像词元
   $\mathbf{Y} \in \mathbb{R}^{m \times d}$ 查询标题词元
   $\mathbf{X} \in \mathbb{R}^{n \times d}$：查询为
   $\mathbf{Q} = \mathbf{Y}\mathbf{W}_q$，键为
   $\mathbf{K} = \mathbf{X}\mathbf{W}_k$，值为
   $\mathbf{V} = \mathbf{X}\mathbf{W}_v$，该层输出为
   $\mathrm{softmax}(\mathbf{Q}\mathbf{K}^\top / \sqrt{d})\,\mathbf{V}$。
    1. 证明每个图像位置接收的是标题值向量的一个凸组合。
       当空标题只有一个词元时，
       证明每个位置都接收到相同的向量，
       因此引导中的无条件预测把交叉注意力看作一个
       学习得到的常数平移。
    1. 假设值改为从图像计算，
       $\mathbf{V} = \mathbf{Y}\mathbf{W}_v$。当 $m \neq n$ 时形状会出什么问题？
       当 $m = n$ 时，
       这样一层会计算什么？
    1. 在交叉注意力中，标题的键和值不依赖于
       $\mathbf{x}_t$；在多模态 DiT 中，标题词元在每个块中都会被
       图像词元更新。对于 77 个词元的标题、1,024 个图像词元和 50 步带引导的采样，
       交叉注意力模型可以对哪些标题侧计算只做一次（每个样本），
       而多模态 DiT 的词元计算中
       有多大比例属于标题？

    *第 (b) 部分改编自 CMU 10-423/623，
    [Generative AI](https://www.cs.cmu.edu/~mgormley/courses/10423/)，
    Homework 4，Question 2.3（2026 年春）。*
   :exlabel:`ex_latent-cross-attention`
1. [code] **大分块与干净图像目标。** ● 在像素上用 `patch_size=7` 训练 `DiT`，
   使其 16 个词元中的每一个都携带 49 个像素值，
   分别在宽度 32、单头和宽度 256 下训练，各 10,000 次更新。
   在相同的速度损失下，为每个宽度给出两种输出参数化：
   网络直接输出速度，或者输出 $\hat{\mathbf{x}}_0$，并将速度构造为
   $(\mathbf{x}_t - \hat{\mathbf{x}}_0)/t$，其中 $t$ 的下限截断为
   $0.05$。
    1. 将四个模型的 FD 报告在一个 $2 \times 2$ 的表格中。
    1. 在宽度 32 时，
       一个词元携带的值多于网络的通道数，
       此时干净图像输出有帮助吗？
       在宽度 256 时差距会缩小吗？
    1. 用 :numref:`sec_diffusion-design-space` 的论证解释这一结果：
       图像位于一个维度远低于其像素数量的集合附近，而噪声填满
       每一个维度。
       与 :citet:`Li.He.2026` 的发现进行比较。
   :exlabel:`ex_latent-large-patches`

[Discussions](https://d2l.discourse.group/t/36892)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §17.7]{.kicker}

潜扩散与扩散 Transformer（DiT）<br>**感知压缩（VAE）· 率-失真-可建模性 · 潜变量重缩放 · 分块词元与 adaLN-Zero · U-Net 与 DiT 的扩展性**
:::
:::

::: {.slide title="为什么像素空间扩散会撞上计算墙"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **二次与四次的空间扩展：** 一张 $512 \times 512 \times 3$ 的图像有 $786{,}432$ 个值（是 $28 \times 28$ 的 $1{,}000\times$）；自注意力在全部 $50$ 个采样步骤中按 $(HW)^2$ 扩展。
- **难以察觉的高频比特：** 大多数像素维度承载的是人类观察者几乎注意不到的细微纹理。
- **两个突破：** 通过感知自动编码器压缩到潜变量（Rombach et al., 2022），并用分块词元扩散 Transformer 取代 U-Net（Peebles & Xie, 2023）。
:::

::: {.col .fig .big}
@fig:ch17-diff-pixel-compute-wall
:::
:::
:::

::: {.slide title="感知压缩与语义压缩"}
[潜扩散流水线]{.kicker}

潜扩散将图像生成分解为一个冻结的**感知自动编码器** $(\mathcal{E}, \mathcal{D})$ 和一个在 $\mathbf{z}_0 = \mathcal{E}(\mathbf{x}_0)$ 上训练的**潜扩散模型**：

::: {.cols .vc}
::: {.col}
- **空间压缩比：**
  - *我们的 Fashion-MNIST 基准：* $28 \times 28 \times 1$（$784$ 个像素）$\to$ $7 \times 7 \times 4$（$196$ 个潜变量，$4\times$ 压缩，空间位置少 $16\times$）。
  - *Stable Diffusion：* $512 \times 512 \times 3$（$786{,}432$ 个值）$\to$ $64 \times 64 \times 4$（$16{,}384$ 个潜变量，**$48\times$ 压缩**，空间位置少 $64\times$）。
- **三方权衡（Dieleman, 2025）：**
  - **率：** 潜变量维度的数量（$196$）。
  - **失真：** 解码器 $\mathcal{D}(\mathcal{E}(\mathbf{x}_0))$ 相对于 $\mathbf{x}_0$ 的重建损失。
  - **可建模性：** 扩散模型学习潜变量分布的难易程度。
:::

::: {.col .fig}
![](../img/mdl-diffusion-latent-pipeline.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="正则化自动编码器的潜空间"}
[为什么普通自动编码器不适合扩散]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathcal{L}_{\textrm{AE}}(\mathbf{x}) = \frac{1}{784}\|\mathbf{x} - \mathcal{D}(\mathbf{z})\|^2 + \frac{\beta}{196}\sum_{j=1}^{196} \frac{1}{2}\big(\mu_j^2 + s_j^2 - 1 - \log s_j^2\big)$$

- **可扩散潜变量的三个要求：** (1) 与 $\boldsymbol\epsilon \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ 匹配的单位尺度，(2) 没有重尾离群值，以及 (3) 通过 $\mathbf{z} = \boldsymbol\mu + \mathbf{s} \odot \boldsymbol\xi$ 得到平滑的解码流形。
- **轻度 KL 权重（$\beta = 10^{-4}$）：** 将尺度锚定在 $1$ 附近，并防止编码器噪声坍缩到零（$s_j \to 0$），同时保留清晰的重建。
:::

::: {.col .fig}
@fig:ch17-diff-kl-vae-reg
:::
:::
:::

::: {.slide title="实现 KL 正则化自动编码器" only="pytorch"}
[残差卷积编码器与解码器]{.kicker}

我们的 `Autoencoder` 将 $28 \times 28 \times 1$ 下采样为 $14 \times 14 \to 7 \times 7 \times 8$（拆分为 $4$ 个均值通道和 $4$ 个截断的对数方差通道），并在解码器中镜像这一层级结构：

```{.python #latent-diffusion-exercises}
class Autoencoder(nn.Module):
    def encode(self, x):
        mean, log_var = self.encoder(x).chunk(2, dim=1)
        return mean, log_var.clamp(-30, 20)

    def forward(self, x):
        mean, log_var = self.encode(x)
        z = mean + (0.5 * log_var).exp() * torch.randn_like(mean)
        kl = 0.5 * (mean ** 2 + log_var.exp() - 1 - log_var).mean()
        return self.decoder(z), kl
```
:::

::: {.slide title="实现 KL 正则化自动编码器" only="jax"}
[残差卷积编码器与解码器]{.kicker}

我们的 `Autoencoder` 将 $28 \times 28 \times 1$ 下采样为 $14 \times 14 \to 7 \times 7 \times 8$（拆分为 $4$ 个均值通道和 $4$ 个截断的对数方差通道），并在解码器中镜像这一层级结构：

```py
class Autoencoder(nnx.Module):
    def encode(self, x):
        mean, log_var = jnp.split(self.encoder(x), 2, axis=-1)
        return mean, jnp.clip(log_var, -30, 20)

    def __call__(self, x, key):
        mean, log_var = self.encode(x)
        z = mean + jnp.exp(0.5 * log_var) * jax.random.normal(key, mean.shape)
        kl = 0.5 * (mean ** 2 + jnp.exp(log_var) - 1 - log_var).mean()
        return self.decoder(z), kl
```
:::

::: {.slide title="自动编码器重建与失真参考"}
[在 Fashion-MNIST 上度量重建质量]{.kicker}

我们用余弦衰减的 Adam 在 $\beta = 10^{-4}$ 下训练残差卷积 `Autoencoder`（$2.4\text{M}$ 个参数）$20{,}000$ 次更新，并将 $5{,}000$ 张测试重建结果与 $5{,}000$ 张图像的真实对真实 FD 下限（$0.17$）进行比较：

@!latent-diffusion-the-autoencoder-2

@latent-diffusion-the-autoencoder-4

::: {.d2l-note}
**重建参考值（$\mathrm{FD} \approx 0.65$–$0.80$）：** 如果一个潜扩散模型生成了与编码器完全一致的潜变量分布，那么解码其样本将得到这个重建 FD。
:::
:::

::: {.slide title="校准潜变量尺度与尾部峰度"}
[匹配单位方差噪声调度]{.kicker}

::: {.cols .vc}
::: {.col}
@latent-diffusion-the-autoencoder-5

- **必须使用的尺度因子 $c = 1/\mathrm{std}(\mathbf{z})$：** 未缩放的潜变量若标准差为 $\varsigma$，会将 log-SNR 平移 $+\log \varsigma^2$（Stable Diffusion 的 $\varsigma \approx 5.5$ 使用 $c = 0.18215$ 来避免 $+3.4\text{ nat}$ 的平移）。
- **亚高斯尾部：** 超额峰度 $\le 0$ 证实 KL 惩罚消除了重尾离群值。
:::

::: {.col .fig}
@fig:ch17-diff-latent-scale-factor
:::
:::
:::

::: {.slide title="像素 U-Net 与潜变量 U-Net：质量与 FLOPs"}
[在潜空间中运行相同的流匹配]{.kicker}

使用重缩放后的潜变量 $\mathbf{z}_0 = c\,(\boldsymbol\mu + \mathbf{s} \odot \boldsymbol\xi) \in \mathbb{R}^{4 \times 7 \times 7}$，速度回归损失 $\mathbb{E}\|\mathbf{u}_{\boldsymbol\theta}(\mathbf{z}_t, t) - (\boldsymbol\epsilon - \mathbf{z}_0)\|^2$ 和 50 步 Euler ODE 采样器保持不变：

::: {.cols .vc}
::: {.col}
@!latent-diffusion-the-same-regression-on-latents-4

- **每步计算量降低 $>13\times$：** 潜变量 U-Net（$7 \times 7$ 输入）每个训练步骤只需 **$\approx 12$–$15\text{ GFLOP}$**，而像素 U-Net（$28 \times 28$ 输入）需要 **$\approx 200\text{ GFLOP}$**。
- **$28 \times 28$ 下的可建模性差距：** 解码后的潜变量样本得分为 $\mathrm{FD} \approx 2.0$–$2.2$，而像素 U-Net 为 $\approx 1.5$，自动编码器重建为 $\approx 0.7$。
:::

::: {.col .fig}
@!latent-diffusion-the-same-regression-on-latents-3
:::
:::
:::

::: {.slide title="诊断潜变量差距：解码器误差还是扩散误差"}
[测试 10× 更强的 KL 权重（β = 10⁻³）]{.kicker}

为什么解码后的潜扩散样本得分为 $\mathrm{FD} \approx 2.0$，而重建结果只有 $\approx 0.7$？我们通过训练第二个自动编码器 `ae_10`（KL 权重提高 $10\times$，$\beta = 10^{-3}$）来检验两个相互竞争的假设：

- **假设 A：解码器不容忍。** 在 $\beta = 10^{-4}$ 时，编码器只把编码模糊了 $\mathbf{s}/\mathrm{std}(\boldsymbol\mu) \approx 3\%$，因此解码器可能会把扩散模型产生的略微偏离流形的潜变量破坏掉。
- **假设 B：潜扩散建模误差。** 扩散 U-Net 本身在压缩的 $7 \times 7 \times 4$ 潜变量编码上产生了较大的分布误差。

@!latent-diffusion-reading-the-result-2
:::

::: {.slide title="扰动容忍度与端到端样本质量"}
[Dieleman 的可建模性权衡实证]{.kicker}

在每个自动编码器的潜变量上训练两个潜变量 U-Net（种子 10、11），可以判定究竟是哪一个假设导致了差距：

@!latent-diffusion-reading-the-result-3

- **$\beta = 10^{-3}$ 让解码器能容忍随机噪声：** 向真实测试潜变量加入 $\sigma = 0.5$ 的高斯噪声，只会让 `ae_10` 退化到 $\mathrm{FD} \approx 1.3$（而 $\beta = 10^{-4}$ 的解码器则跃升到 $\mathrm{FD} > 3.0$）。
- **但 $\beta = 10^{-3}$ 产生的端到端扩散样本却*更差*（$\mathrm{FD} \approx 2.7$ 对比 $2.1$）：** 因为在 `ae_10` 上 $50\%$ 的随机潜变量扰动只带来 $1.3$ 的 FD 代价，而训练好的潜变量 U-Net 却得分约 $2.7$，所以差距来自**潜扩散建模误差**，而不是解码器脆弱。
- **要点：** 保持自动编码器 KL 权重较轻（$\beta = 10^{-4}$），这样重建才能保持清晰，潜变量通道也更容易建模。
:::

::: {.slide title="扩散 Transformer（DiT）：将图像分块"}
[用序列注意力取代卷积]{.kicker}

::: {.cols .vc}
::: {.col}
- **分块词元化（`PatchEmbedding`）：** 一个步幅为 $p$ 的 $p \times p$ 卷积将 $H \times W \times C$ 划分为 $L = (H/p)(W/p)$ 个维度为 $d$ 的词元（$28 \times 28$ 像素在 $p = 4$ 时 $L = 49$，或 $7 \times 7$ 潜变量在 $p = 1$ 时 $L = 49$）。
- **由 $p$ 决定的二次注意力：** 自注意力按 $L^2 = (HW/p^2)^2$ 扩展（$28 \times 28$ 像素上 $p = 1$ 的注意力 FLOPs 是 $p = 4$ 的 $256\times$）。
- **线性反分块头：** 将每个词元 $\mathbb{R}^d \to \mathbb{R}^{p^2 C}$ 投影，并重塑回 $(H, W, C)$。
:::

::: {.col .fig .big}
@fig:ch17-diff-dit-patchify
:::
:::
:::

::: {.slide title="通过 adaLN-Zero 为 Transformer 注入条件"}
[带零初始化门控的自适应层归一化]{.kicker}

时间 $t$ 和类别标签 $y$ 应该如何引导每个 Transformer 块？Peebles & Xie (2023) 发现，**带零初始化门控的自适应层归一化（`adaLN-Zero`）** 优于交叉注意力和词元拼接：

::: {.cols .vc}
::: {.col}
$$\mathbf{X} \leftarrow \mathbf{X} + \mathbf{g}_1 \odot \mathrm{Attn}\!\Big(\mathrm{LN}(\mathbf{X}) \odot (\mathbf{1} + \mathbf{a}_1) + \mathbf{b}_1\Big)$$

$$\mathbf{X} \leftarrow \mathbf{X} + \mathbf{g}_2 \odot \mathrm{MLP}\!\Big(\mathrm{LN}(\mathbf{X}) \odot (\mathbf{1} + \mathbf{a}_2) + \mathbf{b}_2\Big)$$

- **每个块六个调制向量：** 对 $\mathrm{SiLU}(\mathbf{c})$ 应用的一个线性层输出 $(\mathbf{b}_1, \mathbf{a}_1, \mathbf{g}_1, \mathbf{b}_2, \mathbf{a}_2, \mathbf{g}_2) \in \mathbb{R}^{6d}$，由全部 $L$ 个词元共享。
- **恒等初始化（`Zero`）：** 将 `ada` 线性层和最终输出投影初始化为**零**，会使 $\mathbf{g}_1 = \mathbf{g}_2 = \mathbf{0}$，因此每个块都从精确的恒等映射开始，未训练的网络在所有位置输出 $\mathbf{0}$。
:::

::: {.col .fig}
![](../img/mdl-diffusion-dit-block.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="用 adaLN-Zero 实现 DiTBlock"}
[用零初始化调制扩展 ViTBlock]{.kicker}

`DiTBlock` 禁用了 `LayerNorm` 内置的仿射参数，并从条件向量 `c` 预测六个调制向量 `(shift1, scale1, gate1, shift2, scale2, gate2)`：

@latent-diffusion-adaptive-layer-norm-1
:::

::: {.slide title="文本条件：交叉注意力与多模态 DiT"}
[对变长词元序列进行条件控制]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathrm{CrossAttn}(\mathbf{Y}, \mathbf{X}_{\textrm{text}}) = \mathrm{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d}}\right)\mathbf{V} \in \mathbb{R}^{m \times d}$$

- **交叉注意力查找（Rombach et al., 2022）：** 图像词元提供查询 $\mathbf{Q}$；冻结的文本嵌入提供键/值 $\mathbf{K}, \mathbf{V}$（在 50 步采样循环之外，每个提示词预计算一次）。
- **联合多模态 DiT（MM-DiT；Esser et al., 2024）：** 将 $m$ 个图像词元和 $n$ 个文本词元拼接成长度为 $m + n$ 的一个序列，在每个块中进行双向自注意力。
:::

::: {.col .fig}
@fig:ch17-diff-cross-vs-mmdit
:::
:::
:::

::: {.slide title="验证 DiT 的形状、参数量与零初始化"}
[卷积与 Transformer 中的权重复用]{.kicker}

将一批 $8$ 张图像送入我们 6 块、宽度 256 的 `DiT`（`patch_size = 4`，$4$ 个头），可以验证词元形状和精确的零初始化：

@latent-diffusion-adaptive-layer-norm-3

- **为什么 DiT-M 在相近 FLOPs 下参数量是 U-Net（$1.20\text{M}$）的 $6\times$（$7.39\text{M}$）：** 全分辨率 U-Net 卷积在 $28 \times 28 = 784$ 个空间位置上复用一个很小的 $3 \times 3$ 卷积核，而 DiT 只在 $L = 49$ 个分块词元上应用大型的 $d \times 4d$ 稠密矩阵。
:::

::: {.slide title="扩展性比较：像素扩散上的 U-Net 与 DiT"}
[Fashion-MNIST 上的参数量与每步 GFLOPs]{.kicker}

我们在像素上训练两种 Transformer 尺寸（`DiT-S`：宽度 128，深度 4；`DiT-M`：宽度 256，深度 6）和两种 U-Net 宽度（`ch = 32` 和 `ch = 64`），各训练 $20{,}000$ 次更新、两个种子：

::: {.cols .vc}
::: {.col}
@!latent-diffusion-scaling-with-compute-1

- **在小规模下，卷积归纳偏置获胜：** `DiT-S`（$1.26\text{M}$ 个参数）在参数量上与 `U-Net 64`（$1.20\text{M}$ 个参数）相当，但 FD **高出 $3\times$**（$\approx 4.7$ 对比 $1.5$）。
- **DiT 的计算扩展斜率更陡：** 将 DiT 计算量扩大 $5.8\times$ 会把 FD 降低 **$2.7\times$**（$4.7 \to 1.8$），而将 U-Net 计算量扩大 $4\times$ 只把 FD 降低 **$1.65\times$**（$2.5 \to 1.5$）。
:::

::: {.col .fig}
@!latent-diffusion-scaling-with-compute-2
:::
:::
:::

::: {.slide title="跨主干与规模的样本可视化"}
[比较 DiT-S、DiT-M、U-Net 32 和 U-Net 64]{.kicker}

四个像素模型从相同初始噪声生成的八个样本表明，它们的 ODE 轨迹是对齐的：

@!latent-diffusion-scaling-with-compute-3

- **共享的 ODE 映射：** 几乎在每一列中，两个 DiT 和两个 U-Net 都把相同的初始噪声映射到相同的服饰和姿态：四者都在近似同一个概率流 ODE。
- **为什么人眼需要 FD：** 虽然第 1 行（`DiT-S`，$\mathrm{FD} \approx 4.7$）和第 4 行（`U-Net 64`，$\mathrm{FD} \approx 1.5$）的 8 张缩略图看起来差别不大，但对 $5{,}000$ 个样本计算的 FD 能检测到细微的边缘失真和协方差漂移。
:::

::: {.slide title="结合潜变量与 Transformer：各自何时占优" layout="tight"}
[架构决策矩阵]{.kicker}

::: {.cols .vc}
::: {.col}

- **低分辨率（$\le 64^2$）：** 使用**像素 U-Net**；像素 FLOPs 很便宜，并且避免了自动编码器的可建模性差距（$\mathrm{FD} \approx 1.5$ 对比 $2.0$）。
- **大规模高分辨率（$512^2+$）：** 使用**潜变量 DiT（$p=2$）**；将空间位置减少 $64\times$，同时 Transformer 词元随 GFLOPs 干净地扩展。
- **大分块像素 DiT（Li & He, 2026）：** 预测干净的 $\hat{\mathbf{x}}_0$，以投影掉高维正交噪声。
:::

::: {.col .fig}
@fig:ch17-diff-backbone-matrix
:::
:::
:::

::: {.slide title="结合潜变量与 Transformer：各自何时占优（代码）" layout="tight"}
[架构决策矩阵]{.kicker}

@latent-diffusion-scaling-with-compute-4

:::

::: {.slide title="概念检查：潜变量缩放、adaLN-Zero 与词元"}
[检查你的理解]{.kicker}

检验你对潜扩散自动编码器和扩散 Transformer 的理解：

1. **Stable Diffusion 的 $0.18215$ 缩放因子：** Stable Diffusion 在加入单位方差高斯噪声之前，将其自动编码器潜变量乘以 $c = 0.18215$。原始潜变量的标准差 $\varsigma$ 是多少？如果跳过 $c$，log-SNR $\lambda_t$ 会平移多少纳特？
2. **DiT 中的部分零初始化：** 假设每个 `DiTBlock` 的 `ada` 门控从零开始，最后的归一化调制也从零开始，*但*最终线性输出层 `self.out` 使用标准随机初始化。未训练的 DiT 在时刻 $t$ 输出什么？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 原始潜变量标准差为 $\varsigma = 1 / 0.18215 \approx \mathbf{5.49}$（方差 $\varsigma^2 \approx 30.1$）。跳过 $c$ 会在每个 $t$ 把信号方差放大 $30\times$，将 $\lambda_t$ 向上平移 $+\log(30.1) \approx \mathbf{+3.4\text{ nats}}$。
2. 每个 `DiTBlock` 都计算精确的恒等映射（$\mathbf{g}_1 = \mathbf{g}_2 = \mathbf{0}$），因此网络输出 `self.out(self.ln(patch(x) + pos))`——这是归一化输入分块的一个**非零**线性投影，并且完全**与时间 $t$ 无关**。
:::
:::

::: {.slide title="概念检查：潜变量缩放、adaLN-Zero 与词元（续）"}
[检查你的理解]{.kicker}

3. **$1024 \times 1024$ 下的词元数量与注意力扩展：** 使用一个 $8\times$ 下采样自动编码器和 $2 \times 2$ 潜变量分块（$p = 2$），DiT 在 $1024 \times 1024$ 图像上处理多少个词元 $L$，与 $512 \times 512$ 相比如何？自注意力代价增加多少倍？

::: {.d2l-note .fragment .fade-up}
**答案：**

3. 潜变量网格为 $128 \times 128 \times 4$，因此 $p = 2$ 得到 $L = 64^2 = \mathbf{4{,}096\text{ 个词元}}$（是 $512^2$ 时 $1{,}024$ 个词元的 $4\times$），使二次自注意力代价 $O(L^2)$ 增加 **$16\times$**。
:::
:::

::: {.slide title="小结：潜扩散与 Transformer 主干"}
[关键要点]{.kicker}

| 组件 / 概念 | 数学 / 架构形式 | §{sec_diffusion-latent} 中的实证发现 | 设计建议 |
| :--- | :--- | :--- | :--- |
| **感知自动编码器** | $\frac{1}{d}\|\mathbf{x} - \hat{\mathbf{x}}\|^2 + \frac{\beta}{d_z}D_{\mathrm{KL}}(\mathcal{N}(\boldsymbol\mu, \mathbf{s}^2) \,\|\, \mathcal{N}(\mathbf{0}, \mathbf{I}))$ | $\beta = 10^{-4}$ 给出 $\mathrm{FD}_{\textrm{rec}} \approx 0.7$，峰度 $\le 0$ | 保持较轻的 KL 权重（$\beta \approx 10^{-4}$）以保留可建模性 |
| **潜变量重缩放** | $\mathbf{z}_0 = c\,(\boldsymbol\mu + \mathbf{s} \odot \boldsymbol\xi), \quad c = 1 / \mathrm{std}(\mathbf{z})$ | 此处 $c \approx 1.05$（Stable Diffusion 中为 $c = 0.18215$） | 必须使用，使潜变量信号方差与单位噪声 $\boldsymbol\epsilon$ 匹配 |
| **潜变量 U-Net（$7 \times 7 \times 4$）** | 在 $\mathbf{z}_t$ 上的标准速度流匹配 | 将每步计算量降低 **$13\text{--}17\times$**（$200 \to 12\text{ GFLOP}$） | 对高分辨率（$512^2+$）卷积模型至关重要 |
| **DiT 分块** | 步幅为 $p$ 的卷积 $\to L = (H/p)(W/p)$ 个词元 | $p = 4$ 将 $28 \times 28$ 映射为 $L = 49$ 个词元（每个 16 像素） | 选择 $p$ 以平衡二次 $O(L^2)$ 注意力与分块维度 |
| **`adaLN-Zero` 调制** | $\mathbf{X} + \mathbf{g} \odot f\big(\mathrm{LN}(\mathbf{X}) \odot (\mathbf{1} + \mathbf{a}) + \mathbf{b}\big)$ | 未训练输出恒为 $\mathbf{0}$；稳定深层 DiT | 将所有条件门控和最终输出层零初始化 |
| **U-Net 与 DiT 的扩展性** | 卷积层级结构 vs. 各向同性词元 | U-Net 在 $\le 200\text{ GFLOP}$ 时获胜；DiT 斜率更陡 | 小预算用 U-Net；扩展计算量时用 DiT |
:::
