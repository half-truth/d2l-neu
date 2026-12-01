# 两个测试模型
:label:`sec_test_models`

诸如二维二次谷这类解析模型可以解释曲率与梯度噪声如何支配简单的更新规则，但要评估现代优化器，就必须在真实的神经网络上进行实证测量。为何 AdamW 在 Transformer 上以明显优势胜过 SGD，而在卷积网络上优势却小得多？要回答这类问题，就需要在受控的实验协议下训练真实的模型。

由于随机训练结果会因随机初始化和小批量抽样而不同，两个优化器配置之间的差异只有在超过单一配置的运行间波动时才有意义。本节定义了本章其余部分所使用的两个基准架构：字节级 Transformer 语言模型 `TinyLM`（$470{,}784$ 个参数）与卷积分类器 `FashionCNN`（$421{,}642$ 个参数），以及我们共用的训练循环、学习率扫描框架、基线 SGD 测量和显著性阈值。

```{.python .input #test-models-two-test-models-1}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #test-models-two-test-models-1}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #test-models-two-test-models-2}
%%tab pytorch
import os
import pandas as pd
import random
import textwrap
```

```{.python .input #test-models-two-test-models-2}
%%tab jax
import os
import pandas as pd
import textwrap
```

## 语言模型 TinyLM
:label:`subsec_tinylm`

`TinyLM` 是一个自回归的字节级语言模型，它在给定 $64$ 个连续字节的上下文窗口 (:numref:`sec_text-sequence`) 时预测下一个 UTF-8 字节（$V = 256$）。一个标准的 $2{,}000$ 步运行、每步 $64$ 个窗口的小批量，会处理 $2{,}000 \times 64 \times 64 \approx 8.2 \times 10^6$ 个目标字节。为避免重复训练样本（那会把优化速度与记忆混淆），我们在 WikiText-103 :cite:`Merity.Xiong.Bradbury.ea.2016` 的第一个分片（约 $2.7 \times 10^8$ 个维基百科文章的 UTF-8 字节）上进行训练。每个训练小批量在随机字节偏移处抽取 $64$ 个窗口，因此 $2{,}000$ 步的运行只看到语料的 $\sim 3\%$，而每个训练步骤都在评估新文本。验证困惑度在 $1.1 \times 10^6$ 字节验证集的连续不重叠窗口上测量。

```{.python .input #adam-the-language-model-1}
%%tab pytorch
class WikiText103(d2l.DataModule):  #@save
    """WikiText-103 as UTF-8 bytes, cut into windows of num_steps bytes."""
    def __init__(self, batch_size, num_steps, num_train=None, num_val=None):
        super().__init__()
        self.save_hyperparameters()
        self.vocab = d2l.BPETokenizer(vocab_size=256, specials=())  # Bytes
        self.train = self._read('train-00000-of-00002',
                                '3cbc792dfc0eeedf8d7333acdc15a9f536032d9a')
        self.val = self._read('validation-00000-of-00001',
                              '49d15019b0476afc752bd5f010b5a2aab2de89ca')
        self.train, self.val = self.train[:num_train], self.val[:num_val]

    def _read(self, split, sha1):
        url = ('https://huggingface.co/datasets/Salesforce/wikitext/resolve/'
               f'main/wikitext-103-raw-v1/{split}.parquet')
        fname = d2l.download(url, os.path.join(self.root, 'wikitext-103'),
                             sha1)
        lines = pd.read_parquet(fname)['text']  # Each line ends with '\n'
        return np.frombuffer(b''.join(s.encode() for s in lines), np.uint8)

    def windows(self, corpus, starts):
        """Inputs and next-byte targets of the windows at `starts`."""
        idx = np.asarray(starts)[:, None] + np.arange(self.num_steps + 1)
        array = torch.from_numpy(corpus[idx].astype(np.int64))
        return array[:, :-1], array[:, 1:]

    def train_dataloader(self):  # A pass of minibatches at random offsets
        n = len(self.train) - self.num_steps
        for _ in range(n // (self.batch_size * self.num_steps)):
            yield self.windows(self.train,
                               torch.randint(n, (self.batch_size,)).numpy())

    def val_dataloader(self):  # Consecutive, non-overlapping windows
        starts = np.arange(0, len(self.val) - self.num_steps, self.num_steps)
        for i in range(0, len(starts), self.batch_size):
            yield self.windows(self.val, starts[i:i + self.batch_size])
```

```{.python .input #adam-the-language-model-1}
%%tab jax
class WikiText103(d2l.DataModule):  #@save
    """WikiText-103 as UTF-8 bytes, cut into windows of num_steps bytes."""
    def __init__(self, batch_size, num_steps, num_train=None, num_val=None):
        super().__init__()
        self.save_hyperparameters()
        self.vocab = d2l.BPETokenizer(vocab_size=256, specials=())  # Bytes
        self.train = self._read('train-00000-of-00002',
                                '3cbc792dfc0eeedf8d7333acdc15a9f536032d9a')
        self.val = self._read('validation-00000-of-00001',
                              '49d15019b0476afc752bd5f010b5a2aab2de89ca')
        self.train, self.val = self.train[:num_train], self.val[:num_val]

    def _read(self, split, sha1):
        url = ('https://huggingface.co/datasets/Salesforce/wikitext/resolve/'
               f'main/wikitext-103-raw-v1/{split}.parquet')
        fname = d2l.download(url, os.path.join(self.root, 'wikitext-103'),
                             sha1)
        lines = pd.read_parquet(fname)['text']  # Each line ends with '\n'
        return np.frombuffer(b''.join(s.encode() for s in lines), np.uint8)

    def windows(self, corpus, starts):
        """Inputs and next-byte targets of the windows at `starts`."""
        idx = np.asarray(starts)[:, None] + np.arange(self.num_steps + 1)
        array = corpus[idx].astype(np.int32)
        return array[:, :-1], array[:, 1:]

    def train_dataloader(self):  # A pass of minibatches at random offsets
        n = len(self.train) - self.num_steps
        rng = np.random.default_rng(d2l.get_seed())
        for _ in range(n // (self.batch_size * self.num_steps)):
            yield self.windows(self.train,
                               rng.integers(n, size=self.batch_size))

    def val_dataloader(self):  # Consecutive, non-overlapping windows
        starts = np.arange(0, len(self.val) - self.num_steps, self.num_steps)
        for i in range(0, len(starts), self.batch_size):
            yield self.windows(self.val, starts[i:i + self.batch_size])
```

实例化 `WikiText103(batch_size=64, num_steps=64)` 会下载训练与验证分片，并解码语料开头的 $300$ 个字节：

```{.python .input #adam-a-tiny-language-model-1}
%%tab pytorch, jax
data = WikiText103(batch_size=64, num_steps=64)
print(f'{len(data.train):,} training bytes, '
      f'{len(data.val):,} validation bytes')
text = data.vocab.decode(data.train[:300])
print('\n'.join(textwrap.fill(line, 72) for line in text.splitlines()))
```

### 架构与参数分组

`TinyLM` 是一个两块仅解码器（decoder-only）Transformer (:numref:`chap_transformers`)，嵌入宽度为 $d_{\text{model}} = 128$，有 $2$ 个因果注意力头，每个块内是一个隐藏宽度为 $4 d_{\text{model}} = 512$ 的两层 GELU MLP。每个子层之前都接 LayerNorm (:numref:`subsec_layer-normalization-in-bn`)，并包在残差连接中，之后是最终的 LayerNorm 和线性输出头，投射到 $256$ 个字节 logits。嵌入行从 $\mathcal{N}(0, 1)$ 初始化，所有线性权重和偏置均匀地取自 $[-1/\sqrt{\text{fan-in}}, 1/\sqrt{\text{fan-in}}]$。

```{.python .input #adam-a-tiny-language-model-2}
%%tab pytorch
class TinyLM(nn.Module):  #@save
    """A small decoder-only transformer language model."""
    def __init__(self, vocab_size, d_model=128, num_heads=2, num_blks=2,
                 max_len=64):
        super().__init__()
        self.num_heads = num_heads
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.blks = nn.ModuleList([nn.ModuleDict(dict(
            norm1=nn.LayerNorm(d_model),
            qkv=nn.Linear(d_model, 3 * d_model),
            proj=nn.Linear(d_model, d_model),
            norm2=nn.LayerNorm(d_model),
            mlp=nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(),
                              nn.Linear(4 * d_model, d_model))))
            for _ in range(num_blks)])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def attention(self, blk, X):
        B, T, D = X.shape
        q, k, v = blk['qkv'](X).chunk(3, dim=-1)
        q, k, v = (u.reshape(B, T, self.num_heads, -1).transpose(1, 2)
                   for u in (q, k, v))
        Y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return blk['proj'](Y.transpose(1, 2).reshape(B, T, D))

    def forward(self, X):
        H = self.token_emb(X) + self.pos_emb(torch.arange(X.shape[1],
                                                          device=X.device))
        for blk in self.blks:
            H = H + self.attention(blk, blk['norm1'](H))
            H = H + blk['mlp'](blk['norm2'](H))
        return self.head(self.norm(H))
```

```{.python .input #adam-a-tiny-language-model-2}
%%tab jax
class TinyLM(nnx.Module):  #@save
    """A small decoder-only transformer language model."""
    def __init__(self, vocab_size, d_model=128, num_heads=2, num_blks=2,
                 max_len=64, *, rngs):
        self.num_heads = num_heads
        def linear(d_in, d_out):
            a = 1 / math.sqrt(d_in)  # Weights and biases ~ U(-a, a)
            init = lambda key, shape, dtype: jax.random.uniform(
                key, shape, dtype, -a, a)
            return nnx.Linear(d_in, d_out, kernel_init=init, bias_init=init,
                              rngs=rngs)
        def embed(n):  # Embedding rows ~ N(0, I)
            return d2l.Embed(n, d_model, rngs=rngs,
                             embedding_init=nnx.initializers.normal(1.0))
        def norm():
            return nnx.LayerNorm(d_model, epsilon=1e-5, rngs=rngs)
        self.token_emb, self.pos_emb = embed(vocab_size), embed(max_len)
        self.blks = nnx.List([nnx.Dict(
            norm1=norm(), qkv=linear(d_model, 3 * d_model),
            proj=linear(d_model, d_model), norm2=norm(),
            mlp1=linear(d_model, 4 * d_model),
            mlp2=linear(4 * d_model, d_model))
            for _ in range(num_blks)])
        self.norm = norm()
        self.head = linear(d_model, vocab_size)

    def attention(self, blk, X):
        B, T, D = X.shape
        q, k, v = jnp.split(blk['qkv'](X), 3, axis=-1)
        q, k, v = (u.reshape(B, T, self.num_heads, -1) for u in (q, k, v))
        Y = jax.nn.dot_product_attention(q, k, v, is_causal=True)
        return blk['proj'](Y.reshape(B, T, D))

    def __call__(self, X):
        H = self.token_emb(X) + self.pos_emb(jnp.arange(X.shape[1]))
        for blk in self.blks:
            H = H + self.attention(blk, blk['norm1'](H))
            H = H + blk['mlp2'](jax.nn.gelu(blk['mlp1'](blk['norm2'](H)),
                                            approximate=False))
        return self.head(self.norm(H))
```

对优化器而言，`TinyLM` 的 $470{,}784$ 个参数分成三个不同的结构组，后续章节会以不同方式处理它们（例如 :numref:`sec_adamw` 的解耦权重衰减和 :numref:`sec_muon` 的矩阵正交化）：

* **嵌入（$9\%$）：** 查找表（`token_emb`、`pos_emb`），其行接收与词频成正比的稀疏梯度。
* **权重矩阵（$90\%$）：** 稠密的二维投影矩阵（`qkv`、`proj`、每个块的两个 MLP 层以及 `head`）。
* **一维向量（$<1\%$）：** 线性偏置和 LayerNorm 缩放/平移向量。

```{.python .input #adam-a-tiny-language-model-3}
%%tab pytorch
# nn.Linear and nn.Embedding initialize as described above by default;
# nn.GELU is the exact GELU
model = TinyLM(vocab_size=len(data.vocab))
kinds = {'embeddings': 0, 'matrices': 0, 'vectors': 0}
print(f'{"parameter":<22} {"shape":<14} {"count":>7}')
for name, p in model.named_parameters():
    kind = ('embeddings' if 'emb' in name else
            'matrices' if p.ndim == 2 else 'vectors')
    kinds[kind] += p.numel()
    print(f'{name:<22} {str(tuple(p.shape)):<14} {p.numel():>7}')
for kind, count in kinds.items():
    print(f'{kind:>37} {count:>7}')
print(f'{"total":>37} {sum(kinds.values()):>7}')
```

```{.python .input #adam-a-tiny-language-model-3}
%%tab jax
# Flax's default initializers differ, so TinyLM passes the ones described
# above (and approximate=False for the exact GELU); d2l.Embed computes
# the embedding gradient as one matrix product, far faster than XLA's
# default on frequent bytes such as the space
model = TinyLM(vocab_size=len(data.vocab), rngs=nnx.Rngs(d2l.get_key()))
kinds = {'embeddings': 0, 'matrices': 0, 'vectors': 0}
print(f'{"parameter":<22} {"shape":<14} {"count":>7}')
for path, p in nnx.to_flat_state(nnx.state(model, nnx.Param)):
    name = '.'.join(str(k) for k in path)
    kind = ('embeddings' if 'emb' in name else
            'matrices' if p.ndim == 2 else 'vectors')
    kinds[kind] += p.size
    print(f'{name:<22} {str(tuple(p.shape)):<14} {p.size:>7}')
for kind, count in kinds.items():
    print(f'{kind:>37} {count:>7}')
print(f'{"total":>37} {sum(kinds.values()):>7}')
```

## 图像分类器 FashionCNN
:label:`subsec_fashioncnn`

由于优化器在 Transformer 上的排名与在卷积网络上的排名差异显著，我们的第二个基准是 `FashionCNN`，一个针对 $28 \times 28$ Fashion-MNIST 图像 (:numref:`sec_fashion_mnist`) 的分类器。两个 $3 \times 3$ 卷积 + ReLU + $2 \times 2$ 最大池化阶段（$32$ 和 $64$ 通道）将空间分辨率降到 $64 \times 7 \times 7$，其后是两个线性层（$3{,}136 \to 128 \to 10$）。所有层都采用均匀的 $\pm 1/\sqrt{\text{fan-in}}$ 初始化，共计 $421{,}642$ 个参数。

```{.python .input #adam-the-same-race-on-a-cnn-1}
%%tab pytorch
class FashionCNN(nn.Module):  #@save
    """A compact CNN for Fashion-MNIST: two conv-pool stages, two linear."""
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, X):
        X = F.max_pool2d(F.relu(self.conv1(X)), 2)
        X = F.max_pool2d(F.relu(self.conv2(X)), 2)
        return self.fc2(F.relu(self.fc1(X.flatten(1))))
```

```{.python .input #adam-the-same-race-on-a-cnn-1}
%%tab jax
class FashionCNN(nnx.Module):  #@save
    """A compact CNN for Fashion-MNIST: two conv-pool stages, two linear."""
    def __init__(self, *, rngs):
        def init(fan_in):  # Weights and biases ~ U(-a, a), a = 1/sqrt(fan_in)
            a = 1 / math.sqrt(fan_in)
            f = lambda key, shape, dtype: jax.random.uniform(
                key, shape, dtype, -a, a)
            return dict(kernel_init=f, bias_init=f, rngs=rngs)
        self.conv1 = nnx.Conv(1, 32, kernel_size=(3, 3), **init(9))
        self.conv2 = nnx.Conv(32, 64, kernel_size=(3, 3), **init(9 * 32))
        self.fc1 = nnx.Linear(64 * 7 * 7, 128, **init(64 * 7 * 7))
        self.fc2 = nnx.Linear(128, 10, **init(128))

    def __call__(self, X):
        X = nnx.max_pool(nnx.relu(self.conv1(X)), window_shape=(2, 2),
                         strides=(2, 2))
        X = nnx.max_pool(nnx.relu(self.conv2(X)), window_shape=(2, 2),
                         strides=(2, 2))
        return self.fc2(nnx.relu(self.fc1(X.reshape(X.shape[0], -1))))
```

我们用 `d2l.num_params` 验证 `FashionCNN` 的 $421{,}642$ 个可训练参数：

```{.python .input #test-models-the-image-classifier-1}
%%tab pytorch
# nn.Conv2d and nn.Linear draw from U(-a, a), a = 1/sqrt(fan-in), by default;
# images arrive as (batch, channel, height, width)
print(f'{d2l.num_params(FashionCNN()):,} parameters')
```

```{.python .input #test-models-the-image-classifier-1}
%%tab jax
# Flax's default initializers differ, so FashionCNN passes U(-a, a)
# explicitly; images arrive as (batch, height, width, channel)
print(f'{d2l.num_params(FashionCNN(rngs=nnx.Rngs(d2l.get_key()))):,} '
      'parameters')
```

在批大小 $256$ 下，$2{,}000$ 步的运行大约要遍历 $60{,}000$ 张 Fashion-MNIST 训练图像 $8.5$ 次，因此我们通过 `evaluate_accuracy` 在报告训练损失的同时报告留出测试准确率：

```{.python .input #adam-the-image-classifier-1}
%%tab pytorch
fashion = d2l.FashionMNIST(batch_size=256)

def evaluate_accuracy(model, batches):  #@save
    """Fraction of the examples in batches that model classifies correctly."""
    device = next(model.parameters()).device
    training, correct, total = model.training, 0, 0
    model.eval()  # Dropout off, batch norm on running statistics
    with torch.inference_mode():
        for X, y in batches:
            y_hat = model(X.to(device)).argmax(dim=1)
            correct += (y_hat == y.to(device)).sum()
            total += len(y)
    model.train(training)
    return float(correct) / total
```

```{.python .input #adam-the-image-classifier-1}
%%tab jax
fashion = d2l.FashionMNIST(batch_size=256)

@nnx.jit  #@save
def num_correct(model, X, y):
    """Number of examples in (X, y) that model classifies correctly."""
    return (model(X).argmax(axis=1) == y).sum()

def evaluate_accuracy(model, batches):  #@save
    """Fraction of the examples in batches that model classifies correctly."""
    # A view with dropout off and batch norm on running statistics
    model = nnx.view(model, deterministic=True, use_running_average=True,
                     raise_if_not_found=False)
    correct, total = 0, 0
    for X, y in batches:
        correct += num_correct(model, jnp.asarray(X), jnp.asarray(y))
        total += len(y)
    return float(correct) / total
```

## 训练框架与评估辅助函数

两个模型都将一个小批量映射为 logits，并在固定的步数预算内最小化平均交叉熵损失。:numref:`tab_test-models-helpers` 汇总了保存在 `d2l` 中的训练循环与评估工具。

:保存在 `d2l` 中的共享训练与评估函数。
:label:`tab_test-models-helpers`

| 函数 | 用途 |
|:--|:--|
| `train_steps` | 训练 `num_steps` 步（或直到 `stop(step)` 成立）并返回每步的交叉熵损失 |
| `lm_perplexity` | 在批的迭代器上计算词元困惑度 $\exp(\text{平均交叉熵})$ (:numref:`sec_language-model`) |
| `evaluate_accuracy` | 在批的迭代器上计算分类准确率 |
| `final_loss` | 最后 $k=100$ 步损失的均值（发散则为 `inf`） |
| `smooth` | 对连续的 $k=25$ 步损失窗口做块平均，用于绘图 |
| `steps_to_reach` | $25$ 步平滑损失降至 `target` 的首个步数（否则为 `None`） |
| `lr_sweep` | 从相同的初始权重出发，依次以一组学习率训练，并返回损失曲线与评估得分 |

我们先实现 `train_steps`，它在 `num_steps` 个小批量上最小化平均交叉熵（忽略填充标签 `-100`），或直到可选谓词 `stop(step)` 成立：

```{.python .input #adam-a-tiny-language-model-4}
%%tab pytorch
def train_steps(model, data, optimizer, num_steps, *, stop=None):  #@save
    """Minimize the mean cross-entropy of the logits model(X) for the labels
    Y over the minibatches (X, Y) of data, leaving out the labels -100, for
    num_steps steps or until stop(step) is true; return every step's loss."""
    device = d2l.try_gpu()
    model.to(device)
    losses, step = [], 0
    while step < num_steps:
        for X, Y in data.train_dataloader():
            X, Y = X.to(device), Y.to(device)
            logits = model(X)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                   Y.reshape(-1), ignore_index=-100)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
            step += 1
            if step >= num_steps or (stop is not None and stop(step)):
                return torch.stack(losses).tolist()
```

```{.python .input #adam-a-tiny-language-model-4}
%%tab jax
@nnx.jit  #@save
def _cross_entropy_step(model, optimizer, X, Y):
    """One optimizer step on the mean cross-entropy of the logits model(X)
    for the labels Y; negative labels, such as -100, add no loss."""
    def loss_fn(model):
        logits = model(X)
        logits, y = logits.reshape(-1, logits.shape[-1]), Y.reshape(-1)
        valid = y >= 0
        losses = optax.softmax_cross_entropy_with_integer_labels(
            logits, jnp.where(valid, y, 0))
        return (losses * valid).sum() / valid.sum()
    loss, grads = nnx.value_and_grad(loss_fn)(model)
    optimizer.update(model, grads)
    return loss

def train_steps(model, data, optimizer, num_steps, *, stop=None):  #@save
    """Minimize the mean cross-entropy of the logits model(X) for the labels
    Y over the minibatches (X, Y) of data, leaving out the labels -100, for
    num_steps steps or until stop(step) is true; return every step's loss."""
    losses, pending, step = [], [], 0
    while step < num_steps:
        for X, Y in data.train_dataloader():
            pending.append(_cross_entropy_step(
                model, optimizer, jnp.asarray(X), jnp.asarray(Y)))
            step += 1
            done = step >= num_steps or (stop is not None and stop(step))
            if len(pending) == 50 or done:  # Sync now and then
                losses.extend(float(l) for l in jax.device_get(pending))
                pending = []
            if done:
                return losses
```

接下来，`lm_perplexity` 以推理模式在若干小批量的迭代器上评估语言模型，并按词元返回 $\exp(\text{平均交叉熵})$：

```{.python .input #adam-training-for-a-fixed-number-of-steps-1}
%%tab pytorch
def lm_perplexity(model, batches):  #@save
    """Perplexity of a language model on the minibatches (X, Y) of batches."""
    device = next(model.parameters()).device
    modes = {m: m.training for m in model.modules()}  # Restored at the end
    model.eval()  # Dropout off while we measure
    total, count = 0, 0
    with torch.inference_mode():
        for X, Y in batches:
            logits = model(X.to(device))
            total += F.cross_entropy(logits.flatten(0, 1),
                                     Y.to(device).flatten(), reduction='sum')
            count += Y.numel()
    for m, training in modes.items():
        m.training = training
    return math.exp(float(total) / count)
```

```{.python .input #adam-training-for-a-fixed-number-of-steps-1}
%%tab jax
@jax.jit(static_argnums=0)  #@save
def lm_loss_sum(graphdef, state, X, Y):
    """Summed next-token cross-entropy of a batch, and the model's state."""
    model = nnx.merge(graphdef, state)
    loss = optax.softmax_cross_entropy_with_integer_labels(model(X), Y).sum()
    return loss, nnx.state(model)

def lm_perplexity(model, batches):  #@save
    """Perplexity of a language model on the minibatches (X, Y) of batches."""
    # A view with dropout off, sharing the weights; one walk through it
    graphdef, state = nnx.split(nnx.view(model, deterministic=True,
                                         raise_if_not_found=False))
    total, count = 0, 0
    for X, Y in batches:
        loss, state = lm_loss_sum(graphdef, state, X, Y)
        total, count = total + loss, count + Y.size
    nnx.update(model, state)  # Keep statistics the model records, if any
    return math.exp(float(total) / count)
```

为汇总并绘制噪声较大的步损失历史，`final_loss` 对最后 $k = 100$ 步损失取平均，`smooth` 计算 $25$ 步的块平均，`steps_to_reach` 则找到平滑损失首次达到 `target` 的步数：

```{.python .input #adam-a-tiny-language-model-5}
%%tab pytorch, jax
def final_loss(losses, k=100):  #@save
    """Mean of the last k losses; infinity if the run diverged."""
    v = sum(losses[-k:]) / k
    return v if math.isfinite(v) else float('inf')

def smooth(losses, k=25):  #@save
    """Means over consecutive blocks of k losses, for plotting."""
    return [sum(losses[i:i + k]) / k
            for i in range(0, len(losses) - k + 1, k)]

def steps_to_reach(losses, target, k=25):  #@save
    """First step at which the smoothed losses reach target; None if they
    never do."""
    for i, v in enumerate(smooth(losses, k)):
        if v <= target:
            return k * (i + 1)
    return None
```

最后，`lr_sweep` 对 `lrs` 中的每个学习率都用同一个随机 `seed` 从头训练一个新模型，并可选择每 `every` 步运行一次 `evaluate(model)`：

```{.python .input #adam-the-race-on-the-language-model-1}
%%tab pytorch
def lr_sweep(make_model, make_optimizer, data, lrs, seed,  #@save
             num_steps=2000, *, evaluate=None, metric='score', every=None,
             verbose=True):
    """Train make_model() with make_optimizer(model, lr) for each lr, from
    one initialization; return the loss curves and the evaluations."""
    every = every or num_steps
    curves, scores = {}, {}
    for lr in lrs:
        torch.manual_seed(seed)  # The same initialization for every lr
        model = make_model()
        optimizer = make_optimizer(model, lr)
        curves[lr], scores[lr] = [], []
        for _ in range(num_steps // every):
            curves[lr] += train_steps(model, data, optimizer, every)
            if evaluate is not None:
                scores[lr].append(evaluate(model))
        line = f'lr {lr:g}: final loss {final_loss(curves[lr]):.3f}'
        if scores[lr]:
            line += f', {metric} {scores[lr][-1]:.3f}'
        if verbose:
            print(line)
    return curves, scores
```

```{.python .input #adam-the-race-on-the-language-model-1}
%%tab jax
def lr_sweep(make_model, make_tx, data, lrs, seed,  #@save
             num_steps=2000, *, evaluate=None, metric='score', every=None,
             verbose=True):
    """Train make_model(rngs=...) with the optax transformation make_tx(lr)
    for each lr, from one initialization; return the loss curves and the
    evaluations."""
    every = every or num_steps
    curves, scores = {}, {}
    for lr in lrs:  # The same initialization for every lr
        model = make_model(rngs=nnx.Rngs(seed))
        optimizer = nnx.Optimizer(model, make_tx(lr), wrt=nnx.Param)
        curves[lr], scores[lr] = [], []
        for _ in range(num_steps // every):
            curves[lr] += train_steps(model, data, optimizer, every)
            if evaluate is not None:
                scores[lr].append(evaluate(model))
        line = f'lr {lr:g}: final loss {final_loss(curves[lr]):.3f}'
        if scores[lr]:
            line += f', {metric} {scores[lr][-1]:.3f}'
        if verbose:
            print(line)
    return curves, scores
```

## 基线小批量 SGD 运行与实验协议

我们现在以恒定速率的小批量 SGD（$2{,}000$ 步，无动量、无权重衰减）建立基线。在 `TinyLM` 上，未训练模型的损失起初略高于均匀分布的交叉熵 $\ln 256 \approx 5.55$ nats/字节（由于初始 logits 方差，实际约为 $5.71$ nats/字节；练习 :exref:`ex_test-models-initial-loss`）。作为 WikiText-103 上的参照地标，一元字节频率表达到 $\sim 3.2$ nats/字节，二元字节对表达到 $\sim 2.5$ nats/字节（练习 :exref:`ex_test-models-landmarks`）。:numref:`fig_opt_loss_landmarks` 将这些地标放在同一刻度上；本章中的每个损失都可以对照它来解读。

![WikiText-103 上字节级语言建模的损失地标。灰色：未训练的 `TinyLM` 与均匀猜测。蓝色：一元和二元字节表。橙色：`TinyLM` 经过 $2{,}000$ 步 SGD（下方测量）以及本章后文最佳调优运行后的表现。](../img/mdl-opt-loss-landmarks.svg)
:label:`fig_opt_loss_landmarks`

我们首先定义模型与普通 SGD 的工厂闭包 `make_lm`、`sgd` 和 `new_seed`：

```{.python .input #test-models-a-first-run-with-minibatch-sgd-1}
%%tab pytorch
make_lm = lambda: TinyLM(len(data.vocab))
sgd = lambda model, lr: torch.optim.SGD(model.parameters(), lr)
new_seed = lambda: random.getrandbits(31)
```

```{.python .input #test-models-a-first-run-with-minibatch-sgd-1}
%%tab jax
make_lm = lambda rngs: TinyLM(len(data.vocab), rngs=rngs)
sgd = optax.sgd
new_seed = d2l.get_seed
```

在 `TinyLM` 上对 $\eta \in \{0.1, 0.5, 2.5\}$ 运行 `lr_sweep`，并将步损失与均匀猜测基线 $\ln 256$ 一起绘图，会呈现出三种典型的学习率区间：

```{.python .input #test-models-a-first-run-with-minibatch-sgd-2}
%%tab pytorch, jax
lm_sgd, _ = lr_sweep(make_lm, sgd, data, lrs=[0.1, 0.5, 2.5], seed=new_seed())
d2l.plot(list(range(1, 2001)),
         list(lm_sgd.values()) + [[math.log(256)] * 2000],
         'step', 'training loss', xscale='log', ylim=[1.5, 6],
         legend=[f'lr {lr:g}' for lr in lm_sgd] + ['uniform guess'],
         legend_loc='outside', figsize=(5, 2.5))
```

* **过高（$\eta = 2.5$）：** 第一步之后超过局部稳定性阈值 $2/L$，在十步内发散到 `inf`。
* **过低（$\eta = 0.1$）：** 平滑但缓慢地下降，到第 $2{,}000$ 步仅达到 $\sim 2.5$ nats/字节（二元水平）。
* **调优得当（$\eta = 0.5$）：** 网络在初始高曲率区域中穿行时经历短暂的早期瞬态尖峰，随后恢复并达到约 $2.1$ nats/字节。

在 `FashionCNN` 上，$\eta = 0.3$ 的普通 SGD 达到约 $0.22$ 的训练损失和约 $90\%$ 的留出测试准确率：

```{.python .input #test-models-a-first-run-with-minibatch-sgd-3}
%%tab pytorch, jax
test_acc = lambda model: evaluate_accuracy(model, fashion.val_dataloader())
cnn_sgd, _ = lr_sweep(FashionCNN, sgd, fashion, lrs=[0.3], seed=new_seed(),
                      evaluate=test_acc, metric='test accuracy')
```

### 比较协议与显著性阈值

按照 Deep Learning Tuning Playbook :cite:`Godbole.Dahl.Gilmer.ea.2023`，公平地比较两个优化器要求把学习率 $\eta$ 视为一个必须独立处理的**nuisance 超参数**：为每种方法单独扫一遍（在共享初始权重上做对数间隔网格的 `lr_sweep`），而不是在两个优化器之间任意共享一个学习率来比较 :cite:`Schmidt.Schneider.Hennig.2021`。除了每种优化器在其最佳学习率处达到的最小损失外，我们还追踪其**可用学习率范围**（在网格中落在最优值 $0.15$ nats 以内的网格点）。

在调优得当的学习率下跨 $5$ 个独立随机种子，`TinyLM` 的最后 $100$ 步训练损失（`final_loss`）与验证损失在约 $0.01\text{--}0.015$ nats 的范围内波动，而 `FashionCNN` 的训练损失波动约 $0.02$，测试准确率波动约 $1\%$。采用保守的 $3\times$ 范围裕度，我们将单次运行的差异视为统计上有意义，仅当它在 `TinyLM` 上超过 **$0.05$ nats**，或在 `FashionCNN` 上超过 **$0.06$ 训练损失（$3\%$ 测试准确率）**；更小的差异被视为平局，除非在多个种子上得到确认。

## 小结

我们的实证比较将两个互补的神经网络基准配对：`TinyLM`（$470{,}784$ 个参数：$90\%$ 二维投影矩阵、$9\%$ 嵌入、$<1\%$ 一维向量），它在 WikiText-103 的随机 $64$ 字节窗口上以单遍流式方式训练，使得 $2{,}000$ 步的运行在每一步都评估新文本；以及 `FashionCNN`（$421{,}642$ 个参数），它在 Fashion-MNIST 的 $256$ 图小批量上训练约 $8.5$ 个 epoch，并以训练损失和留出测试准确率双重评估。在任何训练开始之前，均匀、一元和二元的字节熵闭式解为 `TinyLM` 的损失刻度提供了锚点。为了把真正的算法改进与超参数和种子敏感性区分开，每次比较都从相同的初始权重出发，为每个优化器独立地扫一遍学习率 $\eta$，并对照多种子显著性阈值（`TinyLM` 为 $0.05$ nats，`FashionCNN` 为 $0.06$ 损失或 $3\%$ 准确率）报告最优损失与可用学习率范围。

## 练习

1. **训练前的初始损失。**
   :exlabel:`ex_test-models-initial-loss`
    1. 若 logits $z_1, \ldots, z_V$ 独立同分布地取自 $\mathcal{N}(0, s^2)$ 且与目标无关，利用 $\sum_{i=1}^V e^{z_i} \approx V \mathbb{E}[e^{z_i}] = V e^{s^2/2}$ 证明期望初始交叉熵近似为 $\ln V + s^2 / 2$。
    1. 给定均值为 $0$、方差为 $1$ 的 LayerNorm 输出，以及取自 $\mathcal{U}(-1/\sqrt{128}, 1/\sqrt{128})$ 的头权重/偏置，证明 $s^2 = 129/384 \approx 1/3$ 且 $\ln 256 + 1/6 \approx 5.71$ nats，与 `TinyLM` 的第 $1$ 步损失相符。若头权重和偏置初始化为零，初始损失是多少？

1. [code] **诊断 `FashionCNN` 上的损失曲线。** 用普通 SGD 在 $\eta \in \{0.003, 0.03, 0.3, 1.0\}$ 上训练 `FashionCNN`，并在对数步数轴上绘制步损失，与均匀基线 $\ln 10 \approx 2.3026$ 对照。对于停滞在 $\ln 10$ 附近的运行，检查一个小批量中死亡 ReLU 激活的比例，以解释梯度为何消失。
   :exlabel:`ex_test-models-diagnosis`

1. [code] **`TinyLM` 上的发散边缘。** 在 $5$ 个种子上对 `TinyLM` 用普通 SGD 扫 $\eta \in \{0.7, 1.0, 1.4, 2.0\}$（`lr_sweep(..., verbose=False)`）。记录存活率、发散运行失败的步数，以及存活运行的最低损失。
   :exlabel:`ex_test-models-edge`

1. [code] **多种子离散度与标准误。** ● 在 $\eta = 3 \times 10^{-3}$（`weight_decay=0`）下用 AdamW (:numref:`sec_adam`) 运行 `TinyLM` 的 $20$ 个种子，将 `final_loss` 的样本标准差 $\sigma$ 与正态范围估计器 $\text{range}/3.7$ 对比，并计算在 $2$ 个标准误（$\sigma\sqrt{2/k}$）下检出 $0.005$-nat 差异所需种子的个数 $k$。
   :exlabel:`ex_test-models-range`

1. [code] **训练损失 vs. 验证损失与小语料上的过拟合。**
   :exlabel:`ex_test-models-held-out`
    1. 解释为何 `TinyLM` 上 `final_loss`（最后 $100$ 个训练步的平均）通常比第 $2{,}000$ 步之后的验证损失略高（$0.02\text{--}0.03$ nats），并通过在留出训练窗口上评估最终检查点来验证。
    1. 通过 `WikiText103(batch_size=64, num_steps=64, num_train=100000)` 将语料限制在 $100{,}000$ 字节（$2{,}000$ 步约 $80$ 个 epoch），并每 $250$ 步（`every=250`）绘制一次训练损失与验证损失。

1. [code] **基于计数的 $n$-gram 地标。** 从 `WikiText103` 的前 $10^7$ 个训练字节计算经验字节一元熵（$\sim 3.2$ nats）以及加一平滑的二元（$\sim 2.5$ nats）和三元交叉熵，并在验证集上评估，将它们与 `TinyLM` 的 $2{,}000$ 步 SGD（约 $2.1$ nats）和 AdamW（$1.59$ nats，:numref:`sec_adam`）损失对比。
   :exlabel:`ex_test-models-landmarks`

[Discussions](https://d2l.discourse.group/t/36884)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §9.3]{.kicker}

两个测试模型：TinyLM 与 FashionCNN<br>**字节级 Transformer · 卷积分类器 · 计数地标 · LR 扫描协议 · 多种子显著性**
:::
:::

::: {.slide title="从可解的二次函数到神经网络基准"}
[Motivation]{.kicker}

::: {.cols .vc}
::: {.col}
- **为何二次函数不够用：** 神经网络具有不断演化的锐度 $\lambda_{\max}(\mathbf{x}_t)$、跨层梯度差异达 $40\times$，以及随机种子方差。
- **三大实验支柱：**
  1. **两个互补的模型：** `TinyLM`（单遍字节 Transformer）与 `FashionCNN`（多 epoch 图像 CNN）。
  2. **未训练的损失地标：** 均匀、一元与二元字节熵的闭式解。
  3. **公平的调优协议：** 从共享种子出发，对每个臂独立扫 LR，并以 $3\times$ 多种子显著性阈值判定。
:::

::: {.col .fig .big}
@fig:ch09-opt-test-quad-vs-net
:::
:::
:::

::: {.slide title="基准 1：在单遍 WikiText-103 字节上训练 TinyLM"}
[Language Modeling Benchmark]{.kicker}

::: {.cols .vc}
::: {.col}
- **自回归字节预测（$V = 256$）：** 在给定 $64$ 个连续字节的上下文窗口时预测下一个 UTF-8 字节。
- **单遍流式设定：**
  - 语料：WikiText-103 的第一个分片（约 $2.7 \times 10^8$ 个维基百科文章的 UTF-8 字节）。
  - 小批量：$b = 64$ 个 $64$ 字节的窗口（每步 $4{,}096$ 个目标字节），在随机字节偏移处采样。
  - $2{,}000$ 步的运行处理 $8.2 \times 10^6$ 个字节（语料的 $\sim 3\%$），因此每个训练步骤都在评估全新的、未见过的文本，而不会发生记忆。
:::

::: {.col .fig}
@!adam-a-tiny-language-model-1
:::
:::
:::

::: {.slide title="深入 TinyLM：仅解码器 Transformer 架构"}
[Transformer Structure]{.kicker}

::: {.cols .vc}
::: {.col}
- **嵌入：** $\mathbf{H}_0 = \mathbf{E}_{\text{tok}}(\mathbf{X}) + \mathbf{E}_{\text{pos}}(0..63) \in \mathbb{R}^{B \times 64 \times 128}$，从 $\mathcal{N}(\mathbf{0}, \mathbf{I})$ 初始化。
- **两个预归一化残差块（$d_{\text{model}} = 128$，$2$ 个头）：**
  $$\mathbf{H} \leftarrow \mathbf{H} + \text{CausalMHA}(\text{LN}_1(\mathbf{H}))$$
  $$\mathbf{H} \leftarrow \mathbf{H} + \text{MLP}_{\text{GELU}}(\text{LN}_2(\mathbf{H}))$$
- **读出头：** $\text{Linear}_{128 \to 256}(\text{LN}(\mathbf{H}))$，从 $\mathcal{U}(-1/\sqrt{\text{fan-in}}, 1/\sqrt{\text{fan-in}})$ 初始化。
:::

::: {.col .fig}
@fig:ch09-opt-test-tinylm-arch
:::
:::
:::

::: {.slide title="TinyLM 的参数普查：三个结构组"}
[Where the Parameters Live]{.kicker}

对优化器而言，`TinyLM` 的 $470{,}784$ 个参数分成三个不同的结构组：

- **1. 稠密二维权重矩阵（$425{,}984$ 个参数，$90.5\%$）：** 每层四个块矩阵（`qkv` $128 \to 384$，`proj` $128 \to 128$，`mlp` $128 \to 512 \to 128$）加上输出 `head`（$128 \to 256$）。在 AdamW（§{sec_adam}）中衰减，在 Muon（§{sec_muon}）中正交化内部矩阵。
- **2. 嵌入查找表（$40{,}960$ 个参数，$8.7\%$）：** `token_emb`（$256 \times 128$）和 `pos_emb`（$64 \times 128$）；接收与字节频率成正比的稀疏行梯度。
- **3. 一维向量（$3{,}840$ 个参数，$0.8\%$）：** 线性偏置与 LayerNorm 缩放/平移。
:::

::: {.slide title="TinyLM 的参数普查：三个结构组（续）" layout="tall-output"}
[Where the Parameters Live]{.kicker}

普查列出每个参数张量的形状与大小，然后给出三个分组的合计：

@!adam-a-tiny-language-model-3
:::

::: {.slide title="基准 2：在 Fashion-MNIST 图像上训练 FashionCNN"}
[Convolutional Classifier]{.kicker}

::: {.cols .vc}
::: {.col}
- **为何需要第二个架构？** 在 Transformer 上很大的优化器差距，在卷积网络上往往缩小。
- **架构（$421{,}642$ 个参数）：**
  - `conv1`（$1 \to 32$，$3 \times 3$，ReLU，$2 \times 2$ 最大池化 $\to 32 \times 14 \times 14$）：$320$ 个参数。
  - `conv2`（$32 \to 64$，$3 \times 3$，ReLU，$2 \times 2$ 最大池化 $\to 64 \times 7 \times 7$）：$18{,}496$ 个参数。
  - `fc1`（$3{,}136 \to 128$，ReLU）：$401{,}536$ 个参数（**占总参数的 $95\%$**）。
  - `fc2`（$128 \to 10$ 个 logits）：$1{,}290$ 个参数。
:::

::: {.col .fig}
@-adam-the-same-race-on-a-cnn-1
:::
:::
:::

::: {.slide title="并排比较我们的两个神经网络基准"}
[Complementary Regimes]{.kicker}

::: {.cols .vc}
::: {.col}
- **单遍 vs. 多遍暴露（$2{,}000$ 步）：**
  - `TinyLM` 看到 $0.03$ 个 epoch（$270\text{M}$ 字节的 $3\%$）——每一步都是全新未见的文本，无记忆。
  - `FashionCNN` 看到 $8.5$ 个 epoch（对 $60\text{K}$ 张图像共 $512\text{K}$ 次评估），需要留出测试准确率来追踪过拟合。
- **互补的参数几何：**
  - `TinyLM` 把 $90.5\%$ 的权重分散在 $9$ 个 Transformer 矩阵加上稀疏嵌入中；`FashionCNN` 把 $95\%$ 的权重集中在 `fc1`。
:::

::: {.col .fig .big}
@fig:ch09-opt-test-regime-comparison
:::
:::
:::

::: {.slide title="共享的训练框架与评估工具"}
[Experimental Infrastructure]{.kicker}

::: {.cols .vc}
::: {.col}
- **受控扫描与循环（`lr_sweep`、`train_steps`）：** 在对数间隔的 $\eta$ 网格上克隆同一个共享随机初始化，并运行 $T = 2{,}000$ 个小批量。
- **平滑轨迹指标（`final_loss`、`steps_to_reach`）：** 对最后 $k = 100$ 步损失取平均，并找到首个达到目标阈值的 $25$ 步块。
- **留出评估（`lm_perplexity`、`evaluate_accuracy`）：** 在评估模式下对 $1.1\text{M}$ 验证字节或 $10{,}000$ 张测试图像打分。
:::

::: {.col .fig .big}
@fig:ch09-opt-test-harness-flow
:::
:::
:::

::: {.slide title="任何训练之前的信息论地标"}
[Calibrating the Loss Scale]{.kicker}

::: {.cols .vc}
::: {.col}
- **未训练的第 1 步（$\approx 5.71$ nats）：** 随机头 logits $z_i \sim \mathcal{N}(0, s^2)$，$s^2 \approx 1/3$，在均匀猜测之上附加方差惩罚 $s^2/2 \approx 0.17$。
- **均匀随机猜测（$5.55$ nats）：** $\ln 256$（在 `FashionCNN` 上为 $\ln 10 \approx 2.30$）。
- **一元字节频率（$\approx 3.18$ nats）：** 无上下文的边缘 UTF-8 计数。
- **二元表（$\approx 2.50$ nats）：** 条件 $p(b_t \mid b_{t-1})$；击败 $2.50$ nats 表明学会了多字节上下文。
:::

::: {.col .fig .big}
@fig:ch09-opt-test-loss-landmarks
:::
:::
:::

::: {.slide title="TinyLM 上跨三种速率的基线小批量 SGD"}
[Three Canonical Regimes]{.kicker}

::: {.cols .vc}
::: {.col}
- 在相同的初始权重上，对 $\eta \in \{0.1, 0.5, 2.5\}$ 扫普通小批量 SGD（无动量、无权重衰减、$2{,}000$ 步），会呈现出三条截然不同的轨迹：
  - **$\eta = 0.1$（蓝色）：** 平滑单调下降，最终停在**约 $2.5$ nats**——勉强达到二元表地标（$2.5$）。
  - **$\eta = 0.5$（橙色）：** 前 $30$ 步内上升超过 $1$ nat，随后恢复并达到**约 $2.1$ nats**。
  - **$\eta = 2.5$（绿色）：** 第 1 步下降，第 2 步爆炸超过 $6$ nats，并在 $10$ 步内发散到 **`inf`**。
:::

::: {.col .fig}
@!test-models-a-first-run-with-minibatch-sgd-2
:::
:::
:::

::: {.slide title="从损失曲线诊断学习率的失效模式"}
[Reading Training Logs]{.kicker}

::: {.cols .vc}
::: {.col}
- **$\eta = 0.1$（预算不足的行程）：** 平滑下降且到第 $2{,}000$ 步仍在下降；累计行程 $B_T = \eta T = 200$ 太小 $\to$ **提高 $\eta$**。
- **$\eta = 0.5$（接近初始锐度边缘 $2/L$）：** 第 $1\text{--}30$ 步出现早期 $>1$-nat 尖峰，随后快速下降到约 $2.1$ nats $\to$ **加 warmup（§{sec_scheduler}）或裁剪（§{sec_practice}）**。
- **$\eta = 2.5$（超过 $2/\lambda_{\max}$）：** 第 1 步就越过初始锐度进入更陡的盆地并发散到 `inf` $\to$ **降低 $\eta$**。
:::

::: {.col .fig .big}
@fig:ch09-opt-test-lr-diagnosis
:::
:::
:::

::: {.slide title="FashionCNN 上的基线小批量 SGD"}
[Classification Baseline]{.kicker}

::: {.cols .vc}
::: {.col}
- 在 `FashionCNN`（$b = 256$ 张图像）上用完全相同的 $2{,}000$ 步 `train_steps` 循环、以 $\eta = 0.3$ 的普通 SGD，建立我们的图像分类基线：
  - **最终训练损失：** $\approx 0.22\text{--}0.23$ nats（从均匀的 $\ln 10 \approx 2.30$ 下降）。
  - **留出测试准确率：** $\approx 89.5\%\text{--}90.5\%$。
- 由此，**`TinyLM`（普通 SGD 下约 $2.1$ nats）**与 **`FashionCNN`（$0.22$ 损失 / $90\%$ 测试准确率）**一起，成为 §{sec_momentum}–§{sec_practice} 的参照基线。
:::

::: {.col .fig}
@!test-models-a-first-run-with-minibatch-sgd-3
:::
:::
:::

::: {.slide title="公平比较：nuisance 参数协议"}
[Experimental Design]{.kicker}

::: {.cols .vc}
::: {.col}
- **为何固定 $\eta$ 的比较会失败：** 普通 SGD 直接缩放原始梯度（$\eta^\star \approx 0.5$），而 AdamW 归一化步长（$\eta^\star \approx 3 \times 10^{-3}$）。
- **nuisance 超参数调优（Godbole et al., 2023）：** 对每个优化器臂，从共享初始权重出发，在对数间隔网格上独立扫 $\eta$。
- **同时报告峰值与宽度：** 提取 $\eta^\star$ 处的调优得分*以及*落在 $\eta^\star$ 的 $+0.15$ nats 以内、可用的 LR 范围。
:::

::: {.col .fig .big}
@fig:ch09-opt-test-nuisance-protocol
:::
:::
:::

::: {.slide title="同时报告峰值性能与可用 LR 范围"}
[Robustness vs. Peak Score]{.kicker}

在对对数间隔网格（例如约 $3\times$ 的因子）上评估学习率扫描 `lr_sweep` 时，我们为每个优化器提取两个不同的指标：

- **1. 网格最优 $\eta^\star$ 处的调优得分：** 在从相同初始权重出发所测试的各网格点上取得的最低 `final_loss`（或验证损失）。
- **2. 可用学习率范围：** 落在最优值 **$+0.15$ nats** 以内完成的所有网格学习率跨度（$>10\times$ 的多种子离散度）。
  - *`TinyLM` 上的例子：* 在 $\{0.1, 0.5, 2.5\}$ 上用普通 SGD，只有一个网格点可用（$\eta = 0.5$ 处约 $2.1$ nats；$\eta = 0.1$ 约差 $0.35$ nats；$\eta = 2.5$ 发散到 `inf`）。
  - 正如我们将在 §{sec_adam}–§{sec_muon} 中看到的，自适应与正交化优化器把这一可用窗口拓宽了一个数量级（$10^{-3}$ 到 $10^{-2}$ 或 $3 \times 10^{-2}$）。
:::

::: {.slide title="多种子离散度与 $3\times$ 显著性阈值"}
[Statistical Rigor]{.kicker}

::: {.cols .vc}
::: {.col}
- **运行间种子波动：** 不同的初始权重与小批量抽样，使 `TinyLM` 上 5 种子范围在 $0.010\text{--}0.015$ nats、`FashionCNN` 上准确率波动 $0.8\%\text{--}1.0\%$。
- **单次运行的 $3\times$ 决策阈值：**
  - **`TinyLM`：** 要求 **$\ge 0.05$ nats/字节** 的改进。
  - **`FashionCNN`：** 要求 **$\ge 0.06$ 损失**或 **$\ge 3.0\%$ 准确率** 的改进。
- 更小的单次运行差距被视为**统计平局**，除非跨多个种子取平均。
:::

::: {.col .fig .big}
@fig:ch09-opt-test-seed-threshold
:::
:::
:::

::: {.slide title="概念检查：地标、曲线诊断与种子"}
[Check Your Understanding]{.kicker}

把本节的实验协议应用到三个具体问题上：

1. **零初始化的头：** 在练习 1 中，未训练的 `TinyLM` 采用默认随机头权重（$s^2 \approx 1/3$）时从 $\ln 256 + s^2/2 \approx 5.71$ nats 开始。若输出头的权重与偏置精确初始化为零，它的第 1 步损失是多少？
2. **是结果还是统计平局？** 在从共享初始权重出发的单次 $2{,}000$ 步运行中，优化器 A 在 `TinyLM` 上停在 $1.57$ nats、在 `FashionCNN` 上停在 $90.4\%$ 准确率，而优化器 B 停在 $1.59$ nats 和 $89.6\%$ 准确率。哪个优化器胜出？
3. **`TinyLM` 上的训练损失与验证损失：** 为何 `TinyLM` 第 $2{,}000$ 步之后的验证损失通常比 `final_loss` 低 $0.02\text{--}0.03$ nats？
:::

::: {.slide title="概念检查：地标、曲线诊断与种子（答案）"}
[Check Your Understanding]{.kicker}

::: {.d2l-note}
**答案：**

1. 零头权重与偏置产生零 logits（$\mathbf{z} = \mathbf{0}$），给出精确的均匀分布 $p_i = 1/256$，初始损失为 **$\ln 256 \approx 5.545$ nats**（从第 1 步起低 $0.17$ nats）。
2. **两者都是平局。** 在 `TinyLM` 上，$|1.57 - 1.59| = 0.02 < 0.05$ nats；在 `FashionCNN` 上，$|90.4\% - 89.6\%| = 0.8\% < 3.0\%$。要分辨 $0.02$-nat 的差距，需要跨多个种子取平均。
3. 因为 `TinyLM` 每一步都看到新文本（无过拟合），且在第 $1{,}900$ 与 $2{,}000$ 步之间仍在改进，`final_loss` 平均的是第 $1{,}901\text{--}2{,}000$ 步，而验证评估的是第 $2{,}000$ 步的权重。
:::
:::

::: {.slide title="小结：测试模型、地标与调优协议"}
[Key Takeaways]{.kicker}

| 组件 | 规格 | 需要记住的关键数字 | 教学作用 |
| :--- | :--- | :--- | :--- |
| **WikiText-103 上的 `TinyLM`** | 2 块 Transformer，$d=128$，$2$ 个头，$64 \times 64$ 字节批 | $470{,}784$ 个参数（$90\%$ 矩阵，$9\%$ 嵌入，$1\%$ 向量）；$2{,}000$ 步覆盖 $3\%$ 语料 | 无记忆的单遍预训练基准 |
| **Fashion-MNIST 上的 `FashionCNN`** | 2 个 Conv-ReLU-Pool 阶段 + 2 个 FC 层，$b = 256$ 张图像 | $421{,}642$ 个参数（$95\%$ 在 `fc1`）；$2{,}000$ 步即 $8.5$ 个 epoch | 带留出准确率的多遍分类基准 |
| **未训练的损失地标** | 闭式解 / 基于计数的字节预测器 | 未训练 $5.71 \to$ 均匀 $5.55 \to$ 一元 $3.2 \to$ 二元 $2.5$ nats | 锚定某个 nats/字节取值在语义上意味着什么 |
| **普通 SGD 基线** | $2{,}000$ 步，恒定 $\eta$，网格上调优 | `TinyLM` 在 $\eta=0.5$：**$\approx 2.1$ nats**；`FashionCNN` 在 $\eta=0.3$：**$0.22$ 损失 / $90\%$ 准确率** | 动量、AdamW 与 Muon 必须超越的参照标尺 |
| **比较与显著性** | 每个臂从共享种子独立扫 LR | 单次运行阈值：**$0.05$ nats**（`TinyLM`），**$0.06$ 损失 / $3\%$ 准确率**（`FashionCNN`） | 把算法收益与 nuisance 调优及种子噪声区分开 |
:::

