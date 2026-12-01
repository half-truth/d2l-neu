# 视觉 Transformer（ViT）
:label:`sec_vision-transformer`

卷积神经网络（:numref:`chap_cnn`、:numref:`chap_modern_cnn`）把两个关于图像的几何先验直接烘进了架构：**空间局部性**（一个 $k \times k$ 卷积核只耦合相邻的像素）与**平移等变性**（同一组卷积核权重滑过每一个 $(r, c)$ 位置）。一个标准的双向 Transformer 编码器（:numref:`sec_transformer`）完全没有对 2D 网格邻域或平移等变性的内建概念，它能否有竞争力地完成图像分类？

把自注意力直接施加在单个像素上，其计算量随像素数二次增长：即便是 $96 \times 96$ 的图像也有 $9{,}216$ 个像素（每个头 $9216^2 \approx 8.5 \times 10^7$ 个注意力对）。:citet:`Dosovitskiy.Beyer.Kolesnikov.ea.2021` 把图像词元化为互不重叠的 $p \times p$ **图像块**组成的网格，提出了**视觉 Transformer（ViT）**（:numref:`fig_vit`）：$96 \times 96$ 的图像在图像块大小 $p = 16$ 下变成一条由 $m = (96 / 16)^2 = 36$ 个图像块词元组成的短序列。每个图像块被投影到宽度 $d$，在最前面拼接一个可学习的 `<cls>` 词元，再加上可学习的一维位置嵌入，37 个词元随后通过 $L$ 个双向的预归一化 Transformer 块。

```{.python .input #vision-transformer}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #vision-transformer}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 图像块即词元（`PatchEmbedding`）

把形状为 $(B, C, H, W)$ 的图像张量划分为互不重叠的 $p \times p$ 图像块，并对每个图像块施加同一个线性投影 $\mathbb{R}^{C p^2} \to \mathbb{R}^d$，这等价于一次**卷积核大小为 $p \times p$、步幅为 $p$、输出通道数为 $d$ 的 2D 卷积**，再把高度 $H/p$、宽度 $W/p$ 的 2D 空间网格展平成 $m = (H/p)(W/p)$ 个词元向量组成的序列：

```{.python .input #vision-transformer-patches-as-tokens-1}
%%tab pytorch
class PatchEmbedding(nn.Module):  #@save
    """Image-to-sequence stem of the vision transformer."""
    def __init__(self, img_size=96, patch_size=16, num_hiddens=512,
                 num_channels=3):
        super().__init__()
        # A partial trailing patch would silently shrink the token grid
        assert img_size % patch_size == 0, 'patches must tile the image'
        self.num_patches = (img_size // patch_size) ** 2
        self.conv = nn.Conv2d(num_channels, num_hiddens,
                              kernel_size=patch_size, stride=patch_size)

    def forward(self, X):  # (batch, c, h, w) -> (batch, patches, d)
        return self.conv(X).flatten(2).transpose(1, 2)
```

```{.python .input #vision-transformer-patches-as-tokens-1}
%%tab jax
class PatchEmbedding(nnx.Module):  #@save
    """Image-to-sequence stem of the vision transformer."""
    def __init__(self, img_size=96, patch_size=16, num_hiddens=512,
                 num_channels=3, *, rngs):
        # A partial trailing patch would silently shrink the token grid
        assert img_size % patch_size == 0, 'patches must tile the image'
        self.num_patches = (img_size // patch_size) ** 2
        # PyTorch's default initialization: U(-a, a), a = 1/sqrt(fan_in)
        a = (num_channels * patch_size ** 2) ** -0.5
        init = lambda key, shape, dtype=jnp.float32: jax.random.uniform(
            key, shape, dtype, -a, a)
        self.conv = nnx.Conv(num_channels, num_hiddens,
                             kernel_size=(patch_size, patch_size),
                             strides=patch_size, padding='VALID',
                             kernel_init=init, bias_init=init, rngs=rngs)

    def __call__(self, X):  # (batch, h, w, c) -> (batch, patches, d)
        X = self.conv(X)
        return X.reshape(X.shape[0], -1, X.shape[-1])
```

对一个由四幅 $96 \times 96$ 单通道图像组成的小批量、图像块大小 $p = 16$，`PatchEmbedding` 输出宽度 $d = 512$ 的 $(96 / 16)^2 = 36$ 个图像块词元：

```{.python .input #vision-transformer-patches-as-tokens-2}
%%tab pytorch
img_size, patch_size, num_hiddens, batch_size = 96, 16, 512, 4
patch_emb = PatchEmbedding(img_size, patch_size, num_hiddens, num_channels=1)
X = torch.zeros(batch_size, 1, img_size, img_size)
d2l.check_shape(patch_emb(X),
                (batch_size, (img_size//patch_size)**2, num_hiddens))
```

```{.python .input #vision-transformer-patches-as-tokens-2}
%%tab jax
img_size, patch_size, num_hiddens, batch_size = 96, 16, 512, 4
patch_emb = PatchEmbedding(img_size, patch_size, num_hiddens, num_channels=1,
                           rngs=nnx.Rngs(d2l.get_key()))
X = jnp.zeros((batch_size, img_size, img_size, 1))
d2l.check_shape(patch_emb(X),
                (batch_size, (img_size//patch_size)**2, num_hiddens))
```

## 视觉 Transformer 的架构

![$96 \times 96$ 图像上的视觉 Transformer。一次带步幅的卷积把 $6 \times 6$ 个 $16 \times 16$ 的图像块变成 36 个词元。在最前面拼接一个可学习的 “&lt;cls&gt;” 词元并加上可学习的位置嵌入；$L$ 个预归一化 Transformer 块处理全部 37 个词元，再由一个线性头对 “&lt;cls&gt;” 词元的最终表示进行分类。](../img/mdl-transformers-vit.svg)
:label:`fig_vit`

### 编码器块（`ViTBlock`）

仿照 :citet:`Dosovitskiy.Beyer.Kolesnikov.ea.2021`，`ViTBlock` 继承我们可配置的 `d2l.TransformerBlock`（:numref:`sec_transformer-block`），使用预归一化 `LayerNorm` 以及隐藏宽度 `mlp_num_hiddens` 可调的两层 `GELU` MLP。注意力投影默认不带偏置（`use_bias=False`），而 MLP 的两个线性层和 `LayerNorm` 保留各自的偏置：

```{.python .input #vision-transformer-the-vision-transformer-block-1}
%%tab pytorch
class ViTBlock(d2l.TransformerBlock):  #@save
    """Pre-norm block with LayerNorm and an exact-GELU MLP."""
    def __init__(self, num_hiddens, mlp_num_hiddens, num_heads, dropout,
                 use_bias=False):
        super().__init__(
            num_hiddens, num_heads, dropout=dropout, norm='layer',
            bias=use_bias, ffn_factory=lambda: nn.Sequential(
                nn.Linear(num_hiddens, mlp_num_hiddens),
                nn.GELU(),  # Exact GELU
                nn.Dropout(dropout),
                nn.Linear(mlp_num_hiddens, num_hiddens)))
```

```{.python .input #vision-transformer-the-vision-transformer-block-1}
%%tab jax
class ViTBlock(d2l.TransformerBlock):  #@save
    """Pre-norm block with LayerNorm and an exact-GELU MLP."""
    def __init__(self, num_hiddens, mlp_num_hiddens, num_heads, dropout,
                 use_bias=False, *, rngs):
        super().__init__(
            num_hiddens, num_heads, dropout=dropout, norm='layer',
            bias=use_bias, rngs=rngs, ffn_factory=lambda rngs: nnx.Sequential(
                d2l.Linear(num_hiddens, mlp_num_hiddens, rngs=rngs),
                lambda X: jax.nn.gelu(X, approximate=False),  # Exact GELU
                nnx.Dropout(dropout, rngs=rngs),
                d2l.Linear(mlp_num_hiddens, num_hiddens, rngs=rngs)))
```

### `<cls>` 词元、位置嵌入与 `ViT`

为了把 $m$ 个图像块表示汇聚成一个图像级的向量，同时不偏向任何空间位置，`ViT` 在索引 $0$ 处拼接一个形状为 $(1, 1, d)$ 的可学习参数向量 `cls_token`，为 $m + 1$ 个位置加上形状为 $(1, m + 1, d)$ 的可学习位置嵌入表 `pos_embedding`，运行 $L$ 层 `ViTBlock`，用 `LayerNorm` 归一化，并把索引 $0$（`X[:, 0]`）送入一个线性分类头：

```{.python .input #vision-transformer-the-full-model}
%%tab pytorch
class ViT(d2l.Classifier):  #@save
    """Vision transformer."""
    def __init__(self, *, img_size, patch_size, num_hiddens, mlp_num_hiddens,
                 num_heads, num_blks, num_steps, emb_dropout=0.0,
                 blk_dropout=0.0, lr=1e-3, use_bias=False, num_classes=10,
                 num_channels=1):
        super().__init__()
        self.save_hyperparameters()
        self.patch_embedding = PatchEmbedding(
            img_size, patch_size, num_hiddens, num_channels)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, num_hiddens))
        num_tokens = self.patch_embedding.num_patches + 1  # Add the cls token
        # Positional embeddings are learnable, initialized to small noise
        self.pos_embedding = nn.Parameter(
            torch.randn(1, num_tokens, num_hiddens) * 0.02)
        self.dropout = nn.Dropout(emb_dropout)
        self.blks = nn.ModuleList([
            ViTBlock(num_hiddens, mlp_num_hiddens, num_heads, blk_dropout,
                     use_bias=use_bias) for _ in range(num_blks)])
        self.head = nn.Sequential(nn.LayerNorm(num_hiddens, eps=1e-5),
                                  nn.Linear(num_hiddens, num_classes))

    def forward(self, X):
        X = self.patch_embedding(X)  # (batch, patches, d)
        cls = self.cls_token.expand(X.shape[0], -1, -1)
        X = self.dropout(torch.cat((cls, X), 1) + self.pos_embedding)
        for blk in self.blks:
            X = blk(X)
        return self.head(X[:, 0])

    def configure_optimizers(self):
        # AdamW decays weight matrices and kernels; it exempts biases, norm
        # parameters, the class token, and the position embeddings
        named = list(self.named_parameters())
        decay = lambda n, p: p.ndim >= 2 and n not in ('cls_token',
                                                        'pos_embedding')
        optim = torch.optim.AdamW(
            [{'params': [p for n, p in named if decay(n, p)]},
             {'params': [p for n, p in named if not decay(n, p)],
              'weight_decay': 0.0}], lr=self.lr, weight_decay=0.05)
        # Linear warmup over the first tenth of the steps, then cosine
        return optim, torch.optim.lr_scheduler.LambdaLR(optim, lambda t: (
            d2l.cosine_warmup(t, self.num_steps, self.num_steps // 10)))
```

```{.python .input #vision-transformer-the-full-model}
%%tab jax
class ViT(d2l.Classifier):  #@save
    """Vision transformer."""
    def __init__(self, *, img_size, patch_size, num_hiddens, mlp_num_hiddens,
                 num_heads, num_blks, num_steps, emb_dropout=0.0,
                 blk_dropout=0.0, lr=1e-3, use_bias=False, num_classes=10,
                 num_channels=1, rngs):
        super().__init__()
        self.save_hyperparameters(ignore=['rngs'])
        self.patch_embedding = PatchEmbedding(
            img_size, patch_size, num_hiddens, num_channels, rngs=rngs)
        self.cls_token = nnx.Param(jnp.zeros((1, 1, num_hiddens)))
        num_tokens = self.patch_embedding.num_patches + 1  # Add the cls token
        # Positional embeddings are learnable, initialized to small noise
        self.pos_embedding = nnx.Param(
            rngs.params.normal((1, num_tokens, num_hiddens)) * 0.02)
        self.dropout = nnx.Dropout(emb_dropout, rngs=rngs)
        self.blks = nnx.List([
            ViTBlock(num_hiddens, mlp_num_hiddens, num_heads, blk_dropout,
                     use_bias=use_bias, rngs=rngs) for _ in range(num_blks)])
        self.head = nnx.Sequential(
            nnx.LayerNorm(num_hiddens, epsilon=1e-5, rngs=rngs),
            d2l.Linear(num_hiddens, num_classes, rngs=rngs))

    def forward(self, X):
        X = self.patch_embedding(X)  # (batch, patches, d)
        cls = jnp.broadcast_to(self.cls_token[...], (len(X), 1, X.shape[2]))
        X = self.dropout(jnp.concatenate((cls, X), 1) + self.pos_embedding)
        for blk in self.blks:
            X = blk(X)
        return self.head(X[:, 0])

    def configure_optimizers(self):
        # AdamW decays weight matrices and kernels; it exempts biases, norm
        # parameters, the class token, and the position embeddings
        decay = lambda params: jax.tree_util.tree_map_with_path(
            lambda path, p: p.ndim >= 2 and path[0].key not in (
                'cls_token', 'pos_embedding'), params)
        # Linear warmup over the first tenth of the steps, then cosine
        return optax.adamw(lambda t: self.lr * d2l.cosine_warmup(
            t, self.num_steps, self.num_steps // 10), weight_decay=0.05,
            mask=decay)
```

## 在 Fashion-MNIST 上训练

### 第一次运行
:label:`subsec_vit-first-run`

我们在 $96 \times 96$ 的 Fashion-MNIST 上训练一个含 2 个块的 `ViT`（$d = 512, d_{\textrm{mlp}} = 2048, H = 8, L = 2, p = 16$，约 $6.5\textrm{M}$ 个参数），使用 AdamW（$\lambda = 0.05$）并配合线性预热与余弦学习率衰减，训练 10 轮：

```{.python .input #vision-transformer-a-first-run-1}
%%tab pytorch, jax
data = d2l.FashionMNIST(batch_size=128, resize=(96, 96))
num_steps = 10 * len(data.train_dataloader())  # Ten epochs of minibatches
hparams = dict(img_size=96, patch_size=16, num_hiddens=512,
               mlp_num_hiddens=2048, num_heads=8, num_blks=2,
               emb_dropout=0.1, blk_dropout=0.1, num_steps=num_steps)
```

在训练之前，我们实例化 `model = vit()`，并保存其初始随机图像块位置嵌入的一份副本 `pos_init`，以便之后度量训练在初始化之外增加了多少空间结构：

```{.python .input #vision-transformer-a-first-run-3}
%%tab pytorch
vit = lambda: ViT(**hparams, lr=3e-4)  # A fresh model at the tuned rate
model = vit()
pos_init = model.pos_embedding[0, 1:].detach().clone()  # The initial noise
```

```{.python .input #vision-transformer-a-first-run-3}
%%tab jax
vit = lambda: ViT(**hparams, lr=3e-4, rngs=nnx.Rngs(d2l.get_key()))
model = vit()  # A fresh model at the tuned rate
pos_init = model.pos_embedding[0, 1:]  # The initial noise, a new array
```

用 `d2l.Trainer` 对 `model` 拟合 10 轮，在上采样到 $96 \times 96$ 的 Fashion-MNIST 图像上达到约 $89\%$ 的验证准确率：

```{.python .input #vision-transformer-a-first-run-2}
%%tab pytorch, jax
trainer = d2l.Trainer(max_epochs=10, num_gpus=1)
trainer.fit(model, data)
vit_history = trainer.history
vit_params, vit_acc = d2l.num_params(model), vit_history['val_acc'][-1]
print(f'ViT: {vit_params/1e6:.1f}M parameters, '
      f'validation accuracy {vit_acc:.2f}')
```

### 空间位置的作用与学习到的 2D 网格拓扑
:label:`subsec_vit-pos-grid`

没有 `pos_embedding` 时，`ViT` 对 $m = 36$ 个图像块是**置换不变的**：对这 36 个图像块的任何置换只是置换每个注意力矩阵的第 $1 \dots 36$ 行，第 $0$ 行（`<cls>`）原封不动。有了可学习的 `pos_embedding`，图像块 $k$ 会按照它落入的槽位 $k$ 获得位置向量 $\mathbf{p}_k$。我们可以通过在测试时用 5 个随机置换打乱每幅验证图像的 36 个图像块（`shuffled_accuracy`），检验训练好的 `ViT` 在多大程度上依赖空间布局：

```{.python .input #vision-transformer-does-the-vit-use-position-1}
%%tab pytorch
def shuffle_patches(X, perm, p=16):
    """Move the p x p blocks of images X: block perm[k] goes to grid cell k."""
    n, c, h, w = X.shape
    B = X.reshape(n, c, h // p, p, w // p, p).transpose(3, 4)  # Grid of blocks
    B = B.reshape(n, c, -1, p, p)[:, :, perm]  # Blocks in raster order, moved
    B = B.reshape(n, c, h // p, w // p, p, p).transpose(3, 4)
    return B.reshape(X.shape)

def shuffled_accuracy(model, data, perm):
    """Validation accuracy on images whose blocks are moved by perm."""
    return d2l.evaluate_accuracy(model, ((shuffle_patches(X, perm), y)
                                         for X, y in data.val_dataloader()))
```

```{.python .input #vision-transformer-does-the-vit-use-position-1}
%%tab jax
def shuffle_patches(X, perm, p=16):
    """Move the p x p blocks of images X: block perm[k] goes to grid cell k."""
    n, h, w, c = X.shape
    B = X.reshape(n, h // p, p, w // p, p, c).swapaxes(2, 3)  # Grid of blocks
    B = B.reshape(n, -1, p, p, c)[:, perm]  # Blocks in raster order, moved
    B = B.reshape(n, h // p, w // p, p, p, c).swapaxes(2, 3)
    return B.reshape(X.shape)

def shuffled_accuracy(model, data, perm):
    """Validation accuracy on images whose blocks are moved by perm."""
    return d2l.evaluate_accuracy(model, ((shuffle_patches(X, perm), y)
                                         for X, y in data.val_dataloader()))
```

在 $36$ 个图像块的五个固定随机置换上求值 `shuffled_accuracy`，可以度量测试时空间布局被打乱后准确率下降得多剧烈：

```{.python .input #vision-transformer-does-the-vit-use-position-2}
%%tab pytorch, jax
rng = np.random.default_rng(0)
perms = [rng.permutation(36) for _ in range(5)]  # Five fixed shuffles
accs = [shuffled_accuracy(model, data, perm) for perm in perms]
print(f'trained ViT: {vit_acc:.3f} as is, '
      f'{min(accs):.2f} to {max(accs):.2f} with its patches shuffled')
```

打乱 $6 \times 6$ 的图像块排布会使验证准确率从约 0.89 降到大约 0.25–0.45（取决于具体置换），可见训练好的 `ViT` 在很大程度上依赖每个图像块所处的位置。但它仍远高于 0.1 的随机猜测，因为局部的 $16 \times 16$ 图像块纹理（例如鞋跟或领口形状）已经能像“图像块袋”一样辨认出许多粗粒度的服装类别。

不受约束的一维位置表 `pos_embedding`（$36 \times d$）是否真的能发现 $6 \times 6$ 图像网格的 2D 几何？以图像块位置向量之间的平均余弦相似度作为它们在 $6 \times 6$ 网格上 2D 网格距离 $\max(|r - r'|, |c - c'|)$ 的函数来计算（`grid_similarity`），就可以回答这个问题；作为参照，我们对 2D 正弦编码（这本身就按构造编码了网格）和随机向量（并不编码）计算同一条曲线：

```{.python .input #vision-transformer-do-the-position-embeddings-discover-the-grid}
%%tab pytorch
def grid_similarity(P):
    """Mean cosine similarity of 36 position embeddings, by grid distance."""
    P = P - P.mean(0)                    # Drop the part shared by all
    P = P / torch.linalg.vector_norm(P, dim=1, keepdim=True)
    sim = P @ P.T                        # (36, 36) cosine similarities
    rows, cols = torch.meshgrid(torch.arange(6), torch.arange(6),
                                indexing='ij')
    ij = torch.stack((rows.flatten(), cols.flatten()), 1)  # Grid cells
    dist = (ij[:, None] - ij[None]).abs().amax(-1)  # Max of the two offsets
    return [float(sim[dist == k].mean()) for k in range(1, 6)]

S = d2l.sinusoidal_encoding(6, 256)      # 1-D codes of the 6 rows/columns
rows, cols = torch.meshgrid(torch.arange(6), torch.arange(6), indexing='ij')
fixed = torch.cat((S[rows.flatten()], S[cols.flatten()]), 1)  # (36, 512)
learned = model.pos_embedding[0, 1:].detach().cpu()  # Drop the cls slot
noise = torch.randn(36, 512)
curves = {'learned': grid_similarity(learned),
          'learned - initial': grid_similarity(learned - pos_init),
          '2-D sinusoidal': grid_similarity(fixed),
          'random': grid_similarity(noise)}
for name, curve in curves.items():
    print(f'{name:>17}:', '  '.join(f'{c:+.2f}' for c in curve))
d2l.plot(list(range(1, 6)), list(curves.values())[:3], 'grid distance',
         'mean cosine similarity', legend=list(curves)[:3])
```

```{.python .input #vision-transformer-do-the-position-embeddings-discover-the-grid}
%%tab jax
def grid_similarity(P):
    """Mean cosine similarity of 36 position embeddings, by grid distance."""
    P = P - P.mean(0)                    # Drop the part shared by all
    P = P / jnp.linalg.norm(P, axis=1, keepdims=True)
    sim = P @ P.T                        # (36, 36) cosine similarities
    rows, cols = jnp.meshgrid(jnp.arange(6), jnp.arange(6), indexing='ij')
    ij = jnp.stack((rows.flatten(), cols.flatten()), 1)  # Grid cells
    dist = jnp.abs(ij[:, None] - ij[None]).max(-1)  # Max of the two offsets
    return [float(sim[dist == k].mean()) for k in range(1, 6)]

S = d2l.sinusoidal_encoding(6, 256)      # 1-D codes of the 6 rows/columns
rows, cols = jnp.meshgrid(jnp.arange(6), jnp.arange(6), indexing='ij')
fixed = jnp.concatenate((S[rows.flatten()], S[cols.flatten()]), 1)  # (36, 512)
learned = model.pos_embedding[0, 1:]     # Drop the cls slot
noise = jax.random.normal(d2l.get_key(), (36, 512))
curves = {'learned': grid_similarity(learned),
          'learned - initial': grid_similarity(learned - pos_init),
          '2-D sinusoidal': grid_similarity(fixed),
          'random': grid_similarity(noise)}
for name, curve in curves.items():
    print(f'{name:>17}:', '  '.join(f'{c:+.2f}' for c in curve))
d2l.plot(list(range(1, 6)), list(curves.values())[:3], 'grid distance',
         'mean cosine similarity', legend=list(curves)[:3])
```

十轮之后答案是：几乎没有。相邻图像块（距离 1）与位于相对两侧边界上的图像块（距离 5）比随机向量略为相似（约 $+0.05$，而随机向量为 $-0.03$）；在两者之间，学到的曲线略低于零，而训练在初始噪声之上增加的部分在距离 5 处最大。相比之下，2D 正弦编码从距离 1 处的约 $0.75$ 一路降到远低于零。:citet:`Dosovitskiy.Beyer.Kolesnikov.ea.2021` 在 ViT 位置嵌入中找到的那种清晰的 2D 结构，源自规模大得多的数据集上长得多得多的训练。

## 与参数量匹配的卷积网络对比
:label:`subsec_vit-cnn-baseline`

在这个 60,000 幅图像的数据集上，我们那个 6.5M 参数的 `ViT` 与一个参数量匹配的 ResNet 风格卷积基线（`CompactResNet`，约 $6.5\textrm{M}$ 个参数，用完全相同的余弦 AdamW 学习率调度训练 10 轮）相比表现如何？

```{.python .input #vision-transformer-a-convolutional-baseline-at-the-same-budget-1}
%%tab pytorch
class CompactResNet(d2l.Classifier):
    """A ResNet-style CNN parameter-matched to the ViT above."""
    configure_optimizers = ViT.configure_optimizers  # The same recipe

    def __init__(self, num_steps, lr=1e-3, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.Sequential(
            nn.LazyConv2d(64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.LazyBatchNorm2d(), nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            d2l.Residual(64), d2l.Residual(64),
            d2l.Residual(128, strides=2), d2l.Residual(128),
            d2l.Residual(256, strides=2), d2l.Residual(256),
            d2l.Residual(512, strides=2),
            nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(),
            nn.LazyLinear(num_classes))

    def forward(self, X):
        return self.net(X)

    def weight_init(self, module):
        # The Trainer calls this after the first minibatch fixed the shapes
        if type(module) in (nn.Linear, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, nonlinearity='relu')  # He
            if module.bias is not None:
                nn.init.zeros_(module.bias)
```

```{.python .input #vision-transformer-a-convolutional-baseline-at-the-same-budget-1}
%%tab jax
class CompactResNet(d2l.Classifier):
    """A ResNet-style CNN parameter-matched to the ViT above."""
    configure_optimizers = ViT.configure_optimizers  # The same recipe

    def __init__(self, num_steps, lr=1e-3, num_classes=10, *, rngs):
        super().__init__()
        self.save_hyperparameters(ignore=['rngs'])
        he = nnx.initializers.variance_scaling(2.0, 'fan_in', 'normal')
        self.net = nnx.Sequential(
            # Pad 3 on every side: with stride 2 on even sizes, 'same' pads
            # one more row and column at the bottom and right
            nnx.Conv(1, 64, kernel_size=(7, 7), strides=(2, 2), padding=3,
                     use_bias=False, kernel_init=he, rngs=rngs),
            nnx.BatchNorm(64, momentum=0.9, use_fast_variance=False,
                          rngs=rngs), nnx.relu,
            lambda x: nnx.max_pool(x, window_shape=(3, 3), strides=(2, 2),
                                   padding=((1, 1), (1, 1))),
            d2l.Residual(64, in_channels=64, rngs=rngs),
            d2l.Residual(64, in_channels=64, rngs=rngs),
            d2l.Residual(128, strides=(2, 2), in_channels=64, rngs=rngs),
            d2l.Residual(128, in_channels=128, rngs=rngs),
            d2l.Residual(256, strides=(2, 2), in_channels=128, rngs=rngs),
            d2l.Residual(256, in_channels=256, rngs=rngs),
            d2l.Residual(512, strides=(2, 2), in_channels=256, rngs=rngs),
            lambda x: x.mean(axis=(1, 2)),
            nnx.Linear(512, num_classes, kernel_init=he, rngs=rngs))

    def forward(self, X):
        return self.net(X)
```

我们创建一个工厂函数 `compact_cnn`，并以峰值学习率 $10^{-3}$ 实例化 `cnn`：

```{.python .input #vision-transformer-a-convolutional-baseline-at-the-same-budget-4}
%%tab pytorch
compact_cnn = lambda: CompactResNet(num_steps, lr=1e-3)  # A fresh CNN
cnn = compact_cnn()
```

```{.python .input #vision-transformer-a-convolutional-baseline-at-the-same-budget-4}
%%tab jax
compact_cnn = lambda: CompactResNet(num_steps, lr=1e-3,
                                    rngs=nnx.Rngs(d2l.get_key()))
cnn = compact_cnn()  # A fresh CNN
```

把 `CompactResNet` 训练 10 轮（外加 `CompactResNet` 与 `ViT` 各再跑一个随机种子以检验运行间稳定性），就在完全相同的 $6.5\textrm{M}$ 参数预算下比较这两种架构：

```{.python .input #vision-transformer-a-convolutional-baseline-at-the-same-budget-2}
%%tab pytorch, jax
def final_accuracy(model, data):
    """Validation accuracy after the ten epochs of the first run."""
    trainer = d2l.Trainer(max_epochs=10, num_gpus=1)
    trainer.board.display = False  # No progress plot for the repeats
    trainer.fit(model, data)
    return trainer.history['val_acc'][-1]

trainer = d2l.Trainer(max_epochs=10, num_gpus=1)
trainer.fit(cnn, data)
cnn_history = trainer.history
cnn_params, cnn_acc = d2l.num_params(cnn), cnn_history['val_acc'][-1]
cnn_runs = [cnn_acc, final_accuracy(compact_cnn(), data)]  # Run-to-run range
learned_runs = [vit_acc, final_accuracy(vit(), data)]  # A second ViT run
print(f'CNN: {cnn_params/1e6:.1f}M parameters, validation accuracy',
      ', '.join(f'{a:.3f}' for a in cnn_runs))
print(f'ViT: {vit_params/1e6:.1f}M parameters, validation accuracy',
      ', '.join(f'{a:.3f}' for a in learned_runs))
```

把 `ViT` 与 `CompactResNet` 的 10 轮验证准确率轨迹叠加在一起，可以突显贯穿整个训练过程的样本效率差距：

```{.python .input #vision-transformer-a-convolutional-baseline-at-the-same-budget-3}
%%tab pytorch, jax
d2l.plot(list(range(1, 11)), [vit_history['val_acc'], cnn_history['val_acc']],
         'epoch', 'validation accuracy', legend=['ViT', 'CNN'])
```

在一个没有数据增广、也没有大规模预训练的 60,000 幅图像的小数据集上，`CompactResNet` 收敛更快，最终领先 `ViT` 约 5 个百分点。这体现了 :citet:`Dosovitskiy.Beyer.Kolesnikov.ea.2021` 指出的根本权衡：卷积神经网络硬编码的 2D 局部性与平移等变性在小数据区间提供了很强的**归纳偏置**，而视觉 Transformer 则从数据中灵活地学习空间关系——在小规模无增广数据集上落后于卷积神经网络，但在数千万幅图像上预训练（或用强数据增广、蒸馏 :cite:`touvron2021training`、掩码图像块重建 :cite:`he2022masked` 训练）时能与之持平甚至超越。

## 小结

**视觉 Transformer（ViT）**通过一次步幅为 $p$ 的卷积（`PatchEmbedding`）把形状为 $(C, H, W)$ 的图像转换成 $m = (H/p)(W/p)$ 个词元组成的序列，在最前面拼接一个 `<cls>` 词元，加上可学习的一维位置嵌入，然后送入一个双向的预归一化 Transformer 编码器（:numref:`fig_vit`）。没有位置嵌入时，ViT 对图像块是严格置换不变的；加上可学习的一维位置嵌入后，训练好的模型在很大程度上依赖图像块布局，尽管在 Fashion-MNIST 上训练十轮也只是把 2D 网格极其微弱地印在它的位置表上。由于 ViT 缺少卷积内建的 2D 局部性与平移等变性，参数量匹配的 ResNet 在小型无增广数据集上从头训练时会胜过它，而 ViT 在大的预训练规模下反超卷积神经网络，并为多模态模型提供了统一的词元接口。

## 练习

1. **图像块大小 $p$、参数数量与注意力 FLOPs。** 在我们这个 $96 \times 96$ 的 `ViT` 中，图像块大小是 $p = 16$（$m = 36$ 个图像块）。
   1. 当你把图像块大小减半到 $p = 8$（$m = 144$）或减为四分之一到 $p = 4$（$m = 576$）时，`PatchEmbedding` 的参数量、`pos_embedding` 的参数量以及 $L$ 个 `ViTBlock` 层的参数量分别如何变化？
   2. 从 $p = 16$ 到 $p = 8$ 再到 $p = 4$，每层的注意力分数矩阵大小 $(m + 1)^2$ 按什么倍率增长？训练 $p = 8$ 的 `ViT` 10 轮，并把它的墙钟时间与验证准确率同 $p = 16$ 作比较。
   :exlabel:`ex_vision-transformer-parameters-compute`

2. **`<cls>` 读出 vs. 全局平均汇聚。** 把 `ViT` 中的 `<cls>` 词元读出换成对 $m = 36$ 个图像块词元做全局平均汇聚（`self.head(X[:, 1:].mean(1))`，或者干脆去掉 `cls_token` 并对全部 36 个词元求平均）。在 Fashion-MNIST 上训练 10 轮，并与 `<cls>` 读出比较验证准确率。

3. **无位置嵌入时的精确置换不变性。** 把 `model.pos_embedding` 置为零，并把 `model` 切换到评估模式（关闭暂退法）。证明（代数上），并在一个验证批次上数值验证（误差在 $10^{-6}$ 以内）：对 $\{0, \dots, 35\}$ 的任意置换 `perm` 施加 `shuffle_patches(X, perm)`，输出 logits `model(X)` 完全不变。
   :exlabel:`ex_vision-transformer-position-information`

4. **2D 网格发现的统计置换检验。** 对训练好的 `model.pos_embedding`，令 $\Delta$ 为相邻图像块（网格距离 1）与网格距离 $\ge 4$ 的图像块在 `grid_similarity` 上的差值。在 `pos_embedding` 的 36 行的 1,000 个随机置换上计算 $\Delta$ 的零分布，并报告经验 $p$ 值。学到的位置嵌入中那点微弱的网格结构能否与随机性区分开？
   :exlabel:`ex_vision-transformer-grid-test`

5. **子图像块与整图像块平移的敏感度。** 在卷积神经网络中，把输入图像平移 $s$ 个像素会使内部特征图也平移 $s$ 个像素（至多相差汇聚步幅）。在 `ViT`（$p = 16$）中，把图像平移 $s = 16$ 个像素（恰好一个图像块宽度）只是把每个图像块挪到相邻的图像块槽位，而平移 $s = 8$ 个像素（半个图像块）则会横切每一个 $16 \times 16$ 图像块的边界。在向右平移 $s \in \{0, 2, 4, 8, 12, 16\}$ 个像素（左边界补零）的验证图像上，评估我们训练好的 `ViT` 与 `CompactResNet` 的验证准确率。为什么 `ViT` 在 $s = 8$ 处相对于 $s = 16$ 出现非单调的下凹？

6. **随深度变化的平均注意力距离。** :citet:`Dosovitskiy.Beyer.Kolesnikov.ea.2021` 把一个头的**平均注意力距离**定义为查询图像块 $i$ 与键图像块 $j$ 之间按注意力加权的 2D 欧几里得像素距离平均值 $\sum_{i,j=1}^{36} \alpha_{ij} \, d_{\textrm{pixel}}(i, j) / 36$。计算我们训练好的 `ViT` 第 1、2 块中 8 个头各自的平均注意力距离。浅层注意力是否比深层更局部，类似于卷积神经网络感受野的逐渐扩大？

[Discussions](https://d2l.discourse.group/t/36778)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §11.5]{.kicker}

视觉 Transformer（ViT）<br>**图像块即词元 · 带步幅的卷积主干 · `<cls>` 与位置嵌入 · 2D 网格探测 · 参数匹配的 CNN 对比**
:::
:::

::: {.slide title="为什么像素级自注意力会二次爆炸"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **像素词元（$96 \times 96$）：** $m = 9{,}216$ 个词元 $\to$ 每个头每层 $m^2 = 84.9\text{M}$ 个注意力对（$224 \times 224$ 的 ImageNet 上有 $2.52\text{B}$ 对）。
- **$16 \times 16$ 图像块词元（`ViT`）：** 把图像划分为互不重叠的 $p \times p$ 图像块，使序列长度缩减 $p^2$（$256\times$），注意力分数缩减 $p^4$（**少 $65{,}536\times$ 个对**）。
:::

::: {.col .fig .big}
@fig:ch11-tf-vit-pixel-vs-patch
:::
:::
:::

::: {.slide title="归纳偏置：CNN 的局部性 vs. 全局图像块混合"}
[架构权衡]{.kicker}

::: {.cols .vc}
::: {.col}
- **卷积神经网络（CNN）：** 内建 2D 空间局部性（$k \times k$ 滑动滤波器）与平移等变性；感受野随深度逐步扩大。
- **视觉 Transformer（ViT）：** 从第 1 层起就是全局的全对感受野（$m \times m$ 注意力），但没有位置嵌入时零内建 2D 网格先验。
:::

::: {.col .fig .big}
@fig:ch11-tf-vit-cnn-vs-vit-bias
:::
:::
:::

::: {.slide title="视觉 Transformer（ViT）剖析"}
[架构概览]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 图像块化主干（`PatchEmbedding`）：** 把 $96 \times 96$、图像块大小 $p = 16$ 的图像映射为 $\mathbb{R}^d$ 中 $m = 36$ 个图像块向量组成的 $6 \times 6$ 网格。
- **2. `<cls>` 词元与位置表：** 在最前面拼接 1 个可学习的 `<cls>` 向量，并在全部 $m + 1 = 37$ 个槽位上加上可学习的一维位置嵌入。
- **3. 双向编码器 + 分类头：** 让 37 个词元通过 $L$ 个不加掩码的预归一化 `ViTBlock` 层，并对最终的 `<cls>` 向量 `X[:, 0]` 进行分类。
:::

::: {.col .fig}
@fig:mdl-transformers-vit
:::
:::
:::

::: {.slide title="用一次带步幅的卷积完成图像块化与投影"}
[图像块嵌入 Stem]{.kicker}

::: {.cols .vc}
::: {.col}
- 把 $(H, W, C)$ 的图像切成 $m = (H/p)(W/p)$ 个互不重叠的 $p \times p$ 图像块，并分别乘以 $\mathbf{W}_E \in \mathbb{R}^{C p^2 \times d}$，等价于一次 **`kernel_size=p, stride=p` 的 2D 卷积**。
- 把 $(B, d, H/p, W/p)$ 的卷积输出重排为 $(B, m, d)$，就能在一个融合的 GPU 核里得到词元序列。
:::

::: {.col .fig .big}
@fig:ch11-tf-vit-strided-conv-stem
:::
:::
:::

::: {.slide title="实现并验证 PatchEmbedding"}
[Stem 实现]{.kicker}

`PatchEmbedding` 检查 `96 % 16 == 0`，并把四幅 $96 \times 96$ 图像映射为 `(4, 36, 512)`：

@vision-transformer-patches-as-tokens-1
:::

::: {.slide title="在四幅图像上验证 PatchEmbedding"}
[Stem 实现]{.kicker}

@vision-transformer-patches-as-tokens-2
:::

::: {.slide title="ViT 编码器块（ViTBlock）"}
[编码器模块]{.kicker}

仿照 Dosovitskiy et al. (2021)，`ViTBlock` 为我们的 `d2l.TransformerBlock`（§{sec_transformer-block}）配置预归一化 `LayerNorm`、不加掩码的多头自注意力以及一个两层精确 `GELU` MLP：

$$\mathbf{H} = \mathbf{X} + \mathrm{MHA}\bigl(\mathrm{LN}_1(\mathbf{X})\bigr), \qquad \mathbf{Y} = \mathbf{H} + \mathrm{MLP}\bigl(\mathrm{LN}_2(\mathbf{H})\bigr)$$

@vision-transformer-the-vision-transformer-block-1

::: {.d2l-note}
为什么 ViT 用 `LayerNorm` 和 `GELU`，而不是 `RMSNorm` 和 `SwiGLU`？只是为了忠实于 2020 年的 ViT 论文——现代视觉骨干网络已经采用 LLM 的组件：AIMv2 使用 `RMSNorm` 和 `SwiGLU`，DINOv3 使用 2D `RoPE`。
:::
:::

::: {.slide title="`<cls>` 读出词元与 ViT 前向传播" only="pytorch"}
[读出与前向传播]{.kicker}

为了把 $m = 36$ 个图像块词元汇聚成一个图像表示，同时不偏向任何特定的图像块位置，`ViT` 在索引 $0$ 处拼接 `self.cls_token`，并在 $L$ 个块之后读取 `X[:, 0]`：

```{.python #vision-transformer-exercises-1}
def forward(self, X):                  # X: (batch, 1, 96, 96) images
    X = self.patch_embedding(X)        # (batch, 36, 512) patch tokens
    cls = self.cls_token.expand(X.shape[0], -1, -1)
    X = self.dropout(torch.cat((cls, X), 1) + self.pos_embedding)
    for blk in self.blks:              # L blocks over (batch, 37, 512)
        X = blk(X)
    return self.head(X[:, 0])          # LayerNorm + Linear on <cls> slot 0
```

::: {.d2l-note}
对 $m$ 个图像块输出做全局平均汇聚（`X[:, 1:].mean(dim=1)`）在实践中效果相当；`<cls>` 是从 BERT 继承来的一个干净的约定。
:::
:::

::: {.slide title="`<cls>` 读出词元与 ViT 前向传播" only="jax"}
[读出与前向传播]{.kicker}

为了把 $m = 36$ 个图像块词元汇聚成一个图像表示，同时不偏向任何特定的图像块位置，`ViT` 在索引 $0$ 处拼接 `self.cls_token`，并在 $L$ 个块之后读取 `X[:, 0]`：

```{.python #vision-transformer-exercises-2}
def forward(self, X):                  # X: (batch, 96, 96, 1) images
    X = self.patch_embedding(X)        # (batch, 36, 512) patch tokens
    cls = jnp.broadcast_to(self.cls_token[...], (len(X), 1, X.shape[2]))
    X = self.dropout(jnp.concatenate((cls, X), 1) + self.pos_embedding)
    for blk in self.blks:              # L blocks over (batch, 37, 512)
        X = blk(X)
    return self.head(X[:, 0])          # LayerNorm + Linear on <cls> slot 0
```

::: {.d2l-note}
对 $m$ 个图像块输出做全局平均汇聚（`X[:, 1:].mean(axis=1)`）在实践中效果相当；`<cls>` 是从 BERT 继承来的一个干净的约定。
:::
:::

::: {.slide title="在一维序列中编码 2D 空间位置"}
[网格位置编码]{.kicker}

::: {.cols .vc}
::: {.col}
- **学习的一维表（原始 ViT）：** 为每个栅格索引 $k \in \{0, \dots, m\}$ 分配自由向量 $\mathbf{p}_k \in \mathbb{R}^d$；必须从数据中发现 2D 网格拓扑。
- **2D 正弦编码：** 拼接 $d/2$ 维的行编码 $\mathbf{s}_r$ 与 $d/2$ 维的列编码 $\mathbf{s}_c$。
- **2D 轴向 RoPE：** 对查询/键通道的一半按行 $r$、另一半按列 $c$ 做旋转（用于 DINOv3）。
:::

::: {.col .fig .big}
@fig:ch11-tf-vit-2d-pos-schemes
:::
:::
:::

::: {.slide title="优化器敏感性：为什么 ViT 需要 AdamW"}
[优化配方]{.kicker}

::: {.cols .vc}
::: {.col}
- 与 ResNet 不同（后者在 SGD + 动量下能稳定训练），ViT 在 SGD 下训练效果明显更差，因为注意力投影（$\mathbf{W}_q, \mathbf{W}_k$）与 MLP 的梯度尺度相差悬殊。
- **ViT 的配方：** AdamW（$\eta_{\max} = 3 \times 10^{-4}$）、选择性权重衰减（只对 2D/4D 权重施加 $\lambda = 0.05$），以及 1 轮线性预热 + 余弦衰减。
:::

::: {.col .fig .big}
@fig:ch11-tf-vit-adamw-recipe
:::
:::
:::

::: {.slide title="在 Fashion-MNIST 上训练我们 6.5M 参数的 ViT"}
[首次训练运行]{.kicker}

::: {.cols .vc}
::: {.col}
- **模型配置：** $96 \times 96$ 图像、图像块大小 $p = 16$（$m = 36$ 个图像块）、宽度 $d = 512$、MLP 宽度 $d_{\text{mlp}} = 2{,}048$、$H = 8$ 个头、$L = 2$ 个块（$\mathbf{6.46\text{M}}$ 个参数）。
- **10 轮轨迹：** 在 $128$ 幅图像的小批量上训练 $10$ 轮，验证准确率平滑攀升到 **$\approx 89\%$**（不同随机种子间为 $0.888\text{--}0.892$）。
:::

::: {.col .fig}
@!vision-transformer-a-first-run-2
:::
:::
:::

::: {.slide title="训练好的 ViT 是否依赖图像块布局？"}
[空间置换探测]{.kicker}

我们在测试时用五个随机置换打乱每幅验证图像的 $36$ 个图像块（`shuffle_patches`），以检验训练好的 `ViT` 在多大程度上依赖 2D 空间布局：

@!vision-transformer-does-the-vit-use-position-2

- **强烈的空间依赖（$89\% \to 25\%\text{--}45\%$）：** 打乱图像块落点会使准确率下降约 **45–65 个百分点**，说明分类器严重依赖图像块的位置。
- **“图像块袋”下限（$\gg 10\%$ 随机猜测）：** 即使打乱后，准确率仍是 $10\%$ 随机下限的 $2.5\text{--}4.5\times$，因为局部 $16 \times 16$ 纹理（鞋底、领口开口）在没有全局几何信息时也能辨认出若干服装类别。
:::

::: {.slide title="学习到的位置嵌入能发现 2D 网格吗？"}
[探测位置几何]{.kicker}

- **按切比雪夫网格距离 $k = \max(|r - r'|, |c - c'|)$ 的余弦相似度：** 我们把训练好的 $36 \times 512$ 位置表与硬编码的 2D 正弦网格以及随机向量作比较。
- **10 轮后仅有微弱的局部结构：** 只有 $k = 1$ 与 $k = 5$（相对的两条边界）显示出正的超额相似度（约 $+0.05$，而随机噪声为 $-0.03$），而 2D 正弦编码则从 $+0.76$ 陡降至 $-0.46$。
- **为什么？** 要从一维栅格 ID 中发现完整的 2D 网格拓扑，需要大规模数据集和数百轮训练（Dosovitskiy et al., 2021）。
:::

::: {.slide title="按网格距离的位置相似度"}
[探测位置几何]{.kicker}

@!vision-transformer-do-the-position-embeddings-discover-the-grid
:::

::: {.slide title="受控对比：ViT vs. 匹配的 ResNet"}
[实验设计]{.kicker}

::: {.cols .vc}
::: {.col}
- 为了公平地隔离卷积归纳偏置，`CompactResNet`（7 个残差块）在全部四个实验维度上与 `ViT`（$L = 2, d = 512, p = 16$）相匹配：
- **预算完全相同：** 参数为 $6.46\text{M}$ vs. $6.45\text{M}$，每幅图像 $0.48$ vs. $0.55\text{ GFLOPs}$，在 $96 \times 96$ Fashion-MNIST 上训练 10 轮，并采用带预热 + 余弦衰减的 AdamW（$\lambda = 0.05$）。
:::

::: {.col .fig .big}
@fig:ch11-tf-vit-matched-budget
:::
:::
:::

::: {.slide title="在小数据区间，CNN 领先 5 个点"}
[ViT 与 CNN 结果对比]{.kicker}

::: {.cols .vc}
::: {.col}
- **CNN 一致领先 5 个点：** 各运行两次（种子间差异至多约半个点），`CompactResNet` 达到 **$\approx 94\%$** 验证准确率，而 `ViT` 为 **$\approx 89\%$**。
- **早期收敛更快：** 内建的 2D 局部性与平移等变性使 CNN 在第 1 轮就领先几个点，并一直保持到第 10 轮。
:::

::: {.col .fig}
@!vision-transformer-a-convolutional-baseline-at-the-same-budget-3
:::
:::
:::

::: {.slide title="ViT 何时反超 CNN？规模与预训练"}
[视觉缩放律]{.kicker}

::: {.cols .vc}
::: {.col}
- **数据集规模的交叉点（Dosovitskiy et al. 2021）：** 在 $10\text{M}$ 幅图像以下 ResNet 领先，但在 $30\text{M}\text{--}300\text{M}$ 幅图像时 ViT 反超 ResNet，因为全局注意力在那里胜过了固定的局部滤波器。
- **统一的多模态接口：** 由于 ViT 把图像变成标准的词元向量，把视觉图像块送入 LLM 或 Perceiver resampler 只需**零架构改动**。
:::

::: {.col .fig .big}
@fig:ch11-tf-vit-scale-crossover
:::
:::
:::

::: {.slide title="概念检查：图像块尺寸、FLOPs 与不变性"}
[检验你的理解]{.kicker}

请推演下面三个定量问题：

1. **图像块减半：** 在我们 $96 \times 96$ 的 `ViT`（$d = 512, L = 2$）中，假设把图像块大小从 $p = 16$ 减半到 $p = 8$。以下各项会发生什么变化：(a) 图像块词元数 $m$，(b) $L$ 个 `ViTBlock` 层的参数量，(c) 每幅图像的前向 FLOPs？
2. **ImageNet 的词元数：** 一幅 $224 \times 224$ 的 ImageNet 图像在 $p = 16$ 与 $p = 8$ 时分别产生多少个图像块词元 $m$，以及每个头多少个注意力分数 $m^2$？
3. **位置嵌入置零：** 如果在测试时执行 `model.pos_embedding.zero_()`，并在 5 个不同的随机置换 `perm` 上求值 `shuffled_accuracy(model, data, perm)`，这 5 个准确率彼此相差多少？
:::

::: {.slide title="概念检查：图像块尺寸、FLOPs 与不变性（答案）"}
[检验你的理解]{.kicker}

::: {.d2l-note}
**答案：**

1. (a) 图像块词元变为四倍：**$m = 36 \to 144$**（$12 \times 12$ 网格）。(b) `ViTBlock` 的参数量（$12 L d^2$）**完全不变**（并且由于 $16 \times 16$ 的卷积主干缩小为 $8 \times 8$，总参数量下降 $<1\%$）。(c) 前向 FLOPs **变为四倍**（$0.48 \to 1.92\text{ GFLOPs}$）。
2. 在 $p = 16$ 时：**$m = 14^2 = 196$ 个词元**（每头 $38{,}416$ 个分数）。在 $p = 8$ 时：**$m = 28^2 = 784$ 个词元**（每头 $614{,}656$ 个分数，**注意力分数多 $16\times$**）。
3. **零差异（在浮点舍入范围内完全相同）：** 没有位置嵌入时，自注意力严格是置换等变的，`<cls>` 读出严格是置换不变的。
:::
:::

::: {.slide title="小结：视觉 Transformer vs. 卷积网络"}
[核心要点]{.kicker}

::: {.cols .vc}
::: {.col}
- **步幅为 $p$ 的图像块主干：** 在一个卷积层内把 $(C, H, W) \to m = HW / p^2$ 个词元，同时让块参数（$12 L d^2$）与 $m$ 无关。
- **空间归纳偏置：** 没有位置嵌入时，ViT 对图像块是置换不变的；在测试时打乱图像块会使准确率从 $89\%$ 降到 $25\%\text{--}45\%$。
- **小数据 vs. 规模：** 匹配的 ResNet 在小数据上从头训练领先 $5\%$，而预训练的 ViT 在基础模型规模下占据主导。
:::

::: {.col .fig .big}
@fig:ch11-tf-vit-summary
:::
:::
:::
