```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 图像分类数据
:label:`sec_fashion_mnist`

要训练和测试 softmax 回归，我们需要一个图像分类基准：它足够丰富，能区分弱模型与强模型；又足够紧凑，能在交互式笔记本里几秒钟内训练完。经典的 [MNIST](https://en.wikipedia.org/wiki/MNIST_database) 手写数字 :cite:`LeCun.Bottou.Bengio.ea.1998`（$70{,}000$ 张 $28 \times 28$ 灰度图，10 个数字类）是 1990 年代的里程碑基准，但今天连平凡的模型都能超过 $97\%$ 的准确率，卷积网络更超过 $99\%$，几乎没有观察架构改进效果的余量。另一个极端是 ImageNet :cite:`Deng.Dong.Socher.ea.2009`（$1.2$ 百万张彩色照片、$1{,}000$ 个类别），每次运行要数小时的 GPU 算力。

*Fashion-MNIST* :cite:`Xiao.Rasul.Vollgraf.2017` 恰好落在甜点上：它保留 MNIST 的体量（$60{,}000$ 训练、$10{,}000$ 测试张 $28 \times 28$ 灰度图，$10$ 个均衡类别），把数字换成服装（T 恤、长裤、套头衫、连衣裙、外套、凉鞋、衬衫、运动鞋、包和短靴）。在 Fashion-MNIST 上，线性 softmax 回归约达 $83\%$ 准确率，卷积网络则超过 $90\%$。本节我们构建 `FashionMNIST(d2l.DataModule)` 类，为接下来几章的图像分类器供给数据。

```{.python .input #image-classification-dataset-the-image-classification-dataset}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #image-classification-dataset-the-image-classification-dataset}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #image-classification-dataset-the-image-classification-dataset}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #image-classification-dataset-the-image-classification-dataset}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #image-classification-dataset-image-classification-data-1}
%%tab mxnet
import gzip
import os
import time
```

```{.python .input #image-classification-dataset-image-classification-data-1}
%%tab pytorch
import time
import torchvision
from torchvision import transforms
```

```{.python .input #image-classification-dataset-image-classification-data-1}
%%tab tensorflow
import time
```

```{.python .input #image-classification-dataset-image-classification-data-1}
%%tab jax
import tensorflow as tf
import time
```

```{.python .input #image-classification-dataset-image-classification-data-2}
d2l.use_svg_display()
```

## 加载数据集

Fashion-MNIST 的 $10$ 个服装类别各有 $6{,}000$ 张训练图像和 $1{,}000$ 张测试图像（合计 $60{,}000$ 与 $10{,}000$ 张），以 $[0, 255]$ 中的 8 位无符号整数存储（$0$ 为深色背景）。按照面向对象设计（:numref:`sec_oo-design`），`FashionMNIST` 继承 `d2l.DataModule`，接受 `batch_size` 和可选的空间 `resize` 元组（默认 $(28, 28)$）：

:begin_tab:`pytorch`
`torchvision.datasets.FashionMNIST` 下载该数据集，把一个切分的全部图像保存在一个 `uint8` 张量里。我们在下文定义的数据加载器读取这个张量，一次转换整个小批量。`transforms.Compose` 流水线缩放单张图像并把像素强度归一到 $[0, 1]$ 的 float32 张量；每当我们直接索引数据集（如 `data.train[i]`）或把 `data.train` 传给自己的加载器时都会应用。
:end_tab:

:begin_tab:`mxnet`
Gluon 内置的 Fashion-MNIST 帮助类使用非标准的训练/测试切分，因此 `FashionMNIST.read` 直接下载并解析官方的 gzip IDX 字节文件（跳过 16 字节的图像头和 8 字节的标签头），`to_dataset` 把像素缩放到 $[0, 1]$ 的 float32。
:end_tab:

:begin_tab:`tensorflow, jax`
`tf.keras.datasets.fashion_mnist.load_data()` 以 `(images, labels)` 的 NumPy 数组返回官方的训练与测试切分。
:end_tab:

```{.python .input #image-classification-dataset-loading-the-dataset-1}
%%tab mxnet
class FashionMNIST(d2l.DataModule):  #@save
    """The Fashion-MNIST dataset."""
    def __init__(self, batch_size=64, resize=(28, 28)):
        super().__init__()
        self.save_hyperparameters()
        self.train = self.to_dataset(*self.read(train=True))
        self.val = self.to_dataset(*self.read(train=False))

    def read(self, train):
        """Images and labels of one split, read from the published files."""
        url = 'http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/'
        folder = os.path.join(self.root, 'FashionMNIST', 'raw')
        arrays = []
        for kind, header in (('images-idx3', 16), ('labels-idx1', 8)):
            fname = f"{'train' if train else 't10k'}-{kind}-ubyte.gz"
            if not os.path.exists(os.path.join(folder, fname)):
                d2l.download(url + fname, folder)
            with gzip.open(os.path.join(folder, fname)) as f:
                data = bytearray(f.read())[header:]  # One byte per value
            arrays.append(d2l.tensor(data, dtype='uint8'))
        images, labels = arrays
        return images.reshape(-1, 28, 28, 1), labels.astype('int32')

    def to_dataset(self, images, labels):
        """Convert all images at once: channel axis first, values in [0, 1]."""
        X = images.asnumpy().transpose(0, 3, 1, 2).astype('float32') / 255
        return gluon.data.ArrayDataset(X, labels.asnumpy())
```

```{.python .input #image-classification-dataset-loading-the-dataset-1}
%%tab pytorch
class FashionMNIST(d2l.DataModule):  #@save
    """The Fashion-MNIST dataset."""
    def __init__(self, batch_size=64, resize=(28, 28)):
        super().__init__()
        self.save_hyperparameters()
        trans = transforms.Compose([transforms.Resize(resize),
                                    transforms.ToTensor()])
        self.train = torchvision.datasets.FashionMNIST(
            root=self.root, train=True, transform=trans, download=True)
        self.val = torchvision.datasets.FashionMNIST(
            root=self.root, train=False, transform=trans, download=True)
```

```{.python .input #image-classification-dataset-loading-the-dataset-1}
%%tab tensorflow, jax
class FashionMNIST(d2l.DataModule):  #@save
    """The Fashion-MNIST dataset."""
    def __init__(self, batch_size=64, resize=(28, 28)):
        super().__init__()
        self.save_hyperparameters()
        self.train, self.val = tf.keras.datasets.fashion_mnist.load_data()
```

让我们实例化数据集，并核对每个切分的大小。

```{.python .input #image-classification-dataset-loading-the-dataset-2}
%%tab mxnet, pytorch
data = FashionMNIST()
len(data.train), len(data.val)
```

```{.python .input #image-classification-dataset-loading-the-dataset-2}
%%tab tensorflow, jax
data = FashionMNIST()
len(data.train[0]), len(data.val[0])
```


由于 Fashion-MNIST 只附带两个切分，训练期间我们把 $10{,}000$ 张图像的测试切分当作验证集使用（:numref:`chap_classification_generalization` 会分析反复在测试集上评估的统计效应）。再给类挂上 `text_labels`，把整数类别下标 $0, \ldots, 9$ 翻译成可读的服装名称：

```{.python .input #image-classification-dataset-loading-the-dataset-4}
@d2l.add_to_class(FashionMNIST)  #@save
def text_labels(self, indices):
    """Return text labels."""
    labels = ['T-shirt', 'trouser', 'pullover', 'dress', 'coat',
              'sandal', 'shirt', 'sneaker', 'bag', 'ankle boot']
    return [labels[int(i)] for i in indices]
```

## 读取小批量

在深度学习框架中，大小为 $n$、通道数为 $c$（灰度 $c = 1$，RGB 彩色 $c = 3$）、高 $h$、宽 $w$ 的小批量中，每张图像既可按*通道在前*（channel-first）布局 $(n, c, h, w)$ 存储，也可按*通道在后*（channel-last）布局 $(n, h, w, c)$ 存储，取决于框架。

:begin_tab:`mxnet`
MXNet 以通道在前布局 $(n, c, h, w)$ 存储图像。
:end_tab:

:begin_tab:`pytorch`
PyTorch 以通道在前布局 $(n, c, h, w)$ 存储图像。
:end_tab:

:begin_tab:`tensorflow`
TensorFlow 以通道在后布局 $(n, h, w, c)$ 存储图像。
:end_tab:

:begin_tab:`jax`
JAX 以通道在后布局 $(n, h, w, c)$ 存储图像。我们把 `tf.data.Dataset` 包在一个轻量的 `TensorFlowDataLoader` 帮助类里，暴露 `.as_numpy_iterator()` 与 `__len__`，让每个 epoch 直接产出 NumPy 小批量：
:end_tab:

```{.python .input #image-classification-dataset-reading-minibatches-1}
%%tab jax
class TensorFlowDataLoader:  #@save
    """Expose a tf.data.Dataset as re-iterable NumPy batches."""
    def __init__(self, dataset):
        self.dataset = dataset

    def __iter__(self):
        return self.dataset.as_numpy_iterator()

    def __len__(self):
        return len(self.dataset)
```

现在把 `get_dataloader(self, train)` 挂到 `FashionMNIST` 上：包装框架原生的数据加载器，使其每个 epoch 重新洗牌训练切分，并保留末尾不完整的小批量（$60{,}000 = 937 \times 64 + 32$），让每张图像每个 epoch 恰好被访问一次：

:begin_tab:`mxnet`
`batchify` 帮助函数在加载器读取时调整每个小批量的尺寸。
:end_tab:

:begin_tab:`pytorch`
`batchify` 帮助函数在加载器读取时把每个小批量缩放到 $[0, 1]$ 的 float32 并调整尺寸。对整个小批量做一次操作远比对每张图像各做一次便宜，这正是加载器不走逐图像变换的原因。
:end_tab:

```{.python .input #image-classification-dataset-reading-a-minibatch-1}
%%tab mxnet
@d2l.add_to_class(FashionMNIST)  #@save
def get_dataloader(self, train):
    data = self.train if train else self.val
    return gluon.data.DataLoader(data, self.batch_size, shuffle=train,
                                 batchify_fn=self.batchify)

@d2l.add_to_class(FashionMNIST)  #@save
def batchify(self, examples):
    """Stack examples into a minibatch and resize it if asked to."""
    X, y = gluon.data.batchify.Stack()(examples)
    if X.shape[2:] != tuple(self.resize):  # Resizing wants channels last
        X = npx.image.resize(X.transpose(0, 2, 3, 1), self.resize[::-1])
        X = X.transpose(0, 3, 1, 2)
    return X, y
```

```{.python .input #image-classification-dataset-reading-a-minibatch-1}
%%tab pytorch
@d2l.add_to_class(FashionMNIST)  #@save
def get_dataloader(self, train):
    data = self.train if train else self.val
    # Serve the 8-bit image tensor directly, not one PIL image at a time
    X = data.data.unsqueeze(1)  # Add the channel axis
    return torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(X, data.targets), self.batch_size,
        shuffle=train, collate_fn=self.batchify)

@d2l.add_to_class(FashionMNIST)  #@save
def batchify(self, examples):
    """Stack examples into a minibatch, scale to [0, 1], resize if asked."""
    X, y = torch.utils.data.default_collate(examples)
    X = X.float() / 255
    if X.shape[2:] != tuple(self.resize):
        X = F.interpolate(X, size=self.resize, mode='bilinear', antialias=True)
    return X, y
```

```{.python .input #image-classification-dataset-reading-a-minibatch-1}
%%tab tensorflow
@d2l.add_to_class(FashionMNIST)  #@save
def get_dataloader(self, train):
    X, y = self.train if train else self.val
    X = tf.expand_dims(X, axis=3) / 255  # Channel axis last; values in [0, 1]
    resize = lambda X, y: (tf.image.resize(X, self.resize), y)
    return tf.data.Dataset.from_tensor_slices(
        (X, tf.cast(y, tf.int32))).shuffle(len(y) if train else 1).batch(
            self.batch_size).map(resize)
```

```{.python .input #image-classification-dataset-reading-a-minibatch-1}
%%tab jax
@d2l.add_to_class(FashionMNIST)  #@save
def get_dataloader(self, train):
    X, y = self.train if train else self.val
    X = tf.expand_dims(X, axis=3) / 255  # Channel axis last; values in [0, 1]
    resize = lambda X, y: (tf.image.resize(X, self.resize), y)
    return TensorFlowDataLoader(tf.data.Dataset.from_tensor_slices(
        (X, tf.cast(y, tf.int32))).shuffle(len(y) if train else 1).batch(
            self.batch_size).map(resize))
```


让我们从 `train_dataloader()` 取一个小批量 `(X, y)`，检查单张图像的布局以及整个小批量张量的形状与 dtype：

```{.python .input #image-classification-dataset-loading-the-dataset-3}
%%tab mxnet, pytorch
X, y = next(iter(data.train_dataloader()))
X[0].shape  # Channel-first: (channels, height, width)
```

```{.python .input #image-classification-dataset-loading-the-dataset-3}
%%tab tensorflow, jax
X, y = next(iter(data.train_dataloader()))
X[0].shape  # Channel-last: (height, width, channels)
```

把样本堆成小批量，会为图像加上一个前导的批轴，而标签则作为一维向量到达，每张图像一个元素。


每个小批量 $64 \times 28 \times 28 \times 4 \approx 200\textrm{ KB}$（全部 $60{,}000$ 张 float32 训练图像约 $190\textrm{ MB}$），整个数据集轻松装进内存。尽管如此，单独为数据加载器做基准——不带模型，给 `train_dataloader()` 的一整轮计时——是极为重要的习惯，因为训练 epoch 再快也快不过它的数据流水线。

```{.python .input #image-classification-dataset-reading-a-minibatch-2}
print(X.shape, X.dtype, y.shape, y.dtype)
```


At $64 \times 28 \times 28 \times 4 \approx 200\textrm{ KB}$ per minibatch (and $\sim 190\textrm{ MB}$ for all $60{,}000$ float32 training images), the entire dataset fits comfortably in RAM. Still, benchmarking the data loader by itself—timing one complete pass over `train_dataloader()` with no model attached—is a vital habit, because no training epoch can run faster than its data pipeline.

```{.python .input #image-classification-dataset-reading-a-minibatch-3}
tic = time.time()
for X, y in data.train_dataloader():
    continue
f'{time.time() - tic:.2f} sec'
```


## 检查图像

训练任何模型之前，务必用肉眼检查一批带标签的图像：标签错位、强度反转或 reshape 错乱都会毁掉训练，却不抛出任何运行时错误。给 `FashionMNIST` 挂一个 `visualize` 方法：去掉单一通道轴，绘制以文本标签为标题的灰度图像网格：

```{.python .input #image-classification-dataset-visualization-2}
@d2l.add_to_class(FashionMNIST)  #@save
def visualize(self, batch, nrows=1, ncols=8, labels=None):
    """Show the images of a batch in grayscale, titled by their labels."""
    X, y = batch
    if labels is None:
        labels = self.text_labels(y)
    X = d2l.reshape(X, (-1, *self.resize))  # Drop the channel axis
    d2l.show_images(X, nrows, ncols, titles=labels, cmap='gray')
```

利用验证加载器总是按确定顺序返回图像这一点，我们把每个类别的前三张验证图像各显示出来——每个类别一列：

```{.python .input #image-classification-dataset-inspecting-the-images-1}
X, y = next(iter(data.val_dataloader()))
labels = d2l.numpy(y)
idx = [int(np.flatnonzero(labels == c)[r]) for r in range(3) for c in range(10)]
titles = data.text_labels(range(10)) + [''] * 20
data.visualize([d2l.stack([X[i] for i in idx]), None], nrows=3, ncols=10,
               labels=titles)
```


哪怕快速扫上一眼，也能预见到线性分类器要面对什么：长裤和包的轮廓独一无二，凉鞋/运动鞋/短靴构成一个明显的鞋类簇，而四件上装（T 恤、套头衫、外套、衬衫）几乎共享同一个方正的躯干轮廓，只在衣领、衣袖和纽扣的细微细节上有别——$28 \times 28$ 的分辨率勉强能分辨。

## 小结

Fashion-MNIST 提供 $60{,}000$ 张训练与 $10{,}000$ 张测试的 $28 \times 28$ 灰度图像，横跨 $10$ 个均衡的服装类别，既足以区分线性模型（约 $83\%$）与卷积网络（$>90\%$），又小到几秒即可训练。我们的 `FashionMNIST(d2l.DataModule)` 流水线把原始 `uint8` 像素缩放到 $[0, 1]$ 的 `float32`，支持可选的空间缩放，并按各框架原生的通道布局交付重洗牌的小批量与整数标签。给独立运行的加载器做基准给出 epoch 时间的下界；检查带标签的图像集则能在训练开始前抓住无声的形状或标签错配。

## 练习

1. [code] **类别均值。** 计算训练集上每个类别的平均图像，并把十个均值显示为图像网格。
    1. 计算每对类别均值之间的欧氏距离，把距离呈现为 $10 \times 10$ 的表格。哪些对最接近？哪个类别离所有其他类别都最远？
    1. 从表格预测线性分类器最常混淆哪些类别、几乎从不混淆哪些类别。记住你的预测；:numref:`sec_softmax_scratch` 会算出答案。
    1. 举一对人类容易区分、但均值很接近的类别，并说出哪些像素承载了差别。


:begin_tab:`jax`
2. [code] **加载器吞吐。** 扫一遍训练集的时间取决于小批量大小以及流水线中多少环节并行运行。
    1. 为 `batch_size` 取 1、16、64、256、1024 的 `FashionMNIST` 各计一次 `train_dataloader` 的完整耗时，把吞吐（张/秒）对 `batch_size` 作图。从每批开销与每张图像的工作量解释曲线的形状。
    1. `get_dataloader` 中的 `tf.data` 流水线不使用 `DataModule` 的 `num_workers` 属性；其并行度按阶段设置。先按原样计一次耗时，再在 `map` 调用中加 `num_parallel_calls=tf.data.AUTOTUNE`、末尾加 `.prefetch(tf.data.AUTOTUNE)` 计时。说明在什么条件下更多并行不再有帮助。
:end_tab:

:begin_tab:`tensorflow`
2. [code] **加载器吞吐。** 扫一遍训练集的时间取决于小批量大小以及流水线中多少环节并行运行。
    1. 为 `batch_size` 取 1、16、64、256、1024 的 `FashionMNIST` 各计一次 `train_dataloader` 的完整耗时，把吞吐（张/秒）对 `batch_size` 作图。从每批开销与每张图像的工作量解释曲线的形状。
    1. `get_dataloader` 中的 `tf.data` 流水线不使用 `DataModule` 的 `num_workers` 属性；其并行度按阶段设置。先按原样计一次耗时，再在 `map` 调用中加 `num_parallel_calls=tf.data.AUTOTUNE`、末尾加 `.prefetch(tf.data.AUTOTUNE)` 计时。说明在什么条件下更多并行不再有帮助。
:end_tab:

:begin_tab:`mxnet, pytorch`
2. [code] **加载器吞吐。** 扫一遍训练集的时间取决于小批量大小以及加载器交付的图像尺寸。
    1. 为 `batch_size` 取 1、16、64、256、1024 的 `FashionMNIST` 各计一次 `train_dataloader` 的完整耗时，把吞吐（张/秒）对 `batch_size` 作图。从每批开销与每张图像的工作量解释曲线的形状。
    1. `batchify` 在加载器读取时调整每个小批量的尺寸。对 `FashionMNIST(resize=(s, s))`、$s$ = 28、56、112、224 各计一次 `train_dataloader` 的耗时，把时间对每张图像的像素数作图。时间的哪一部分随像素数增长，哪一部分不随？
:end_tab:

3. [code] **上采样与线性模型。** ● 把从 $28 \times 28$ 到 $32 \times 32$ 的缩放视为从 784 个原始像素到 1024 个缩放像素的线性映射 $\mathbf{x}' = \mathbf{A}\mathbf{x}$，其中 $\mathbf{A} \in \mathbb{R}^{1024 \times 784}$ 的列线性无关。
    1. 证明在 $\mathbf{x}'$ 上的 softmax 回归能表示的分类器，恰好就是在 $\mathbf{x}$ 上的 softmax 回归所能表示的那些。
    1. 在 :numref:`sec_softmax_scratch` 之后，分别在 `FashionMNIST()` 与 `FashionMNIST(resize=(32, 32))` 的数据上训练 `SoftmaxRegressionScratch`（`num_inputs` 设为每张图像的像素数）。比较验证准确率，并结合上一小题解释任何差别。

:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/48)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/49)
:end_tab:

:begin_tab:`tensorflow`
[Discussions](https://d2l.discourse.group/t/224)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/17980)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §3.2]{.kicker}

图像分类数据集：Fashion-MNIST 与数据流水线<br>**Fashion-MNIST 基准 · `DataModule` API · 张量布局 · 小批量加载器 · 流水线吞吐 · 可视化调试**
:::
:::

::: {.slide title="为什么 Fashion-MNIST 是我们的常驻视觉基准"}
[基准选择]{.kicker}

::: {.cols .vc}
::: {.col}
一个有效的开发基准必须能区分弱模型与强架构，同时装得进内存、几秒钟即可训练：

- **MNIST（1998）太简单：** 线性模型约 $92\%$，小 CNN 超过 $99\%$，几乎没有检验新想法的余量。
- **ImageNet-1K（ILSVRC-2012）太重：** $1{,}000$ 类的 $1.2\text{M}$ 张彩色照片，每个实验要数小时的多 GPU 算力。
- **Fashion-MNIST（2017）恰在甜点：** 即插即用的 $70{,}000$ 张（$28\times 28$）图像，线性 softmax 约 $83\%$，CNN 超过 $90\%$。
:::

::: {.col .fig .big}
@fig:ch03-cls-benchmark-sweetspot
:::
:::
:::

::: {.slide title="十个均衡的服装类别"}
[类别分类学]{.kicker}

::: {.cols .vc}
::: {.col}
Fashion-MNIST 的 $q = 10$ 个服装类别各有 $6{,}000$ 张训练与 $1{,}000$ 张测试图像（$0$ 起始下标 $0, \ldots, 9$）：

@image-classification-dataset-loading-the-dataset-4

- **轮廓簇：** $4$ 件方正的上装（`0, 2, 4, 6`）、$3$ 件鞋类（`5, 7, 9`），以及 $3$ 个独立形状（`1` 长裤、`3` 连衣裙、`8` 包）。
:::

::: {.col .fig}
@fig:ch03-cls-garment-taxonomy
:::
:::
:::

::: {.slide title="把 Fashion-MNIST 封装进 DataModule"}
[面向对象的数据流水线]{.kicker}

`FashionMNIST` 继承 `d2l.DataModule`；`resize=(h, w)` 改变分辨率而无需新的训练代码：

@-image-classification-dataset-loading-the-dataset-1
:::

::: {.slide title="在数据模块中缩放像素"}
[面向对象的数据流水线]{.kicker}

::: {.cols .vc}
::: {.col}
- **在模型之前归一化：** 原始 8 位像素（$[0, 255]$ 的 `uint8`，深色背景 $= 0$）在小批量离开加载器之前缩放到 $[0, 1]$ 的 `float32`。
- **只改一处：** 因为缩放活在 `DataModule` 里，每个加载 Fashion-MNIST 的模型看到的都是同样的 $[0, 1]$ 输入。
:::

::: {.col .fig}
@fig:ch03-cls-pixel-rescale
:::
:::
:::

::: {.slide title="核对官方的训练与验证切分"}
[数据集切分与陷阱]{.kicker}

::: {.cols .vc}
::: {.col}
实例化 `FashionMNIST()` 把官方的 $60{,}000$ 张训练切分与 $10{,}000$ 张评估切分载入内存：

@image-classification-dataset-loading-the-dataset-2

- **紧凑的内存占用：** 每张 784 像素，$60{,}000$ 张训练图像在 `uint8` 下约 $47\text{ MB}$，`float32` 下约 $188\text{ MB}$。
- **测试集复用警示：** Fashion-MNIST 只附带两个切分，故 `data.val` 使用 $10\text{k}$ 的测试切分（§{chap_classification_generalization} 量化了复用造成的高估）。
:::

::: {.col .fig}
@fig:ch03-cls-dataset-splits
:::
:::
:::

::: {.slide title="MXNet 为何直接读取原始 IDX 字节文件" only="mxnet"}
[跨框架的可复现性]{.kicker}

::: {.cols .vc}
::: {.col}
MXNet 为什么直接解析官方的 `*-ubyte.gz` 文件，而不调用 `gluon.data.vision.FashionMNIST`？

- **Gluon 帮助类的非标准切分：** Gluon 内置帮助类的 $10{,}000$ 张"测试"图像中约 $80\%$ 取自公布的**训练**切分。
- **跨框架可比性：** 直接解析官方 IDX 二进制文件（跳过 $16$ 字节图像头与 $8$ 字节标签头）保证所有框架的 $60\text{k} + 10\text{k}$ 切分完全一致。
:::

::: {.col .fig .big}
@fig:ch03-cls-idx-header
:::
:::
:::

::: {.slide title="构建小批量加载器"}
[洗牌与分批]{.kicker}

`get_dataloader(train)` 方法把数据集包装成可迭代的小批量加载器：

@image-classification-dataset-reading-a-minibatch-1
:::

::: {.slide title="Epoch 重洗牌与较短的末批"}
[洗牌与分批]{.kicker}

::: {.cols .vc}
::: {.col}
- **Epoch 重洗牌（`shuffle=train`）：** 训练时每个 epoch 对全部 $60{,}000$ 个索引重新洗牌；验证按确定顺序迭代。
- **保留较短的末批：** `batch_size=64` 时 $60{,}000 = 937 \times 64 + 32$，每个 epoch $938$ 批，不丢任何样本。
:::

::: {.col .fig}
@fig:ch03-cls-epoch-batches
:::
:::
:::

::: {.slide title="单张图像布局：通道在前 vs. 通道在后" only="pytorch,mxnet"}
[框架张量约定]{.kicker}

::: {.cols .vc}
::: {.col}
单张灰度图（$c = 1$、$h = 28$、$w = 28$）存为三维张量，其通道轴位置取决于框架：

@image-classification-dataset-loading-the-dataset-3

- **通道在前 $(c, h, w) = (1, 28, 28)$：** 本框架把通道轴放在最前（小批量即 `NCHW`）。
- **另一种约定：** 通道在后 $(h, w, c)$（`NHWC`）把每个像素的通道放在一起；两者展平后都是同样的 $784$ 个特征。
:::

::: {.col .fig}
@fig:ch03-cls-nchw-vs-nhwc
:::
:::
:::

::: {.slide title="单张图像布局：通道在前 vs. 通道在后" only="tensorflow,jax"}
[框架张量约定]{.kicker}

::: {.cols .vc}
::: {.col}
单张灰度图（$c = 1$、$h = 28$、$w = 28$）存为三维张量，其通道轴位置取决于框架：

@image-classification-dataset-loading-the-dataset-3

- **通道在后 $(h, w, c) = (28, 28, 1)$：** 本框架把通道轴放在最后（小批量即 `NHWC`）。
- **另一种约定：** 通道在前 $(c, h, w)$（`NCHW`）把每个通道存为一块连续平面；两者展平后都是同样的 $784$ 个特征。
:::

::: {.col .fig}
@fig:ch03-cls-nchw-vs-nhwc
:::
:::
:::

::: {.slide title="检视完整的图像与标签小批量"}
[4D 图像张量与 1D 标签向量]{.kicker}

::: {.cols .vc}
::: {.col}
堆叠 $n = 64$ 张图像，给 `X` 加上前导批轴，并配上 1D 整数向量 `y`：

@image-classification-dataset-reading-a-minibatch-2

- **小批量占用：** $64 \times 1 \times 28 \times 28 \times 4\text{ B} \approx 200\text{ KB}$（$n = 256$ 时约 $803\text{ KB}$）。
- **为线性模型展平：** 把 `X` 重塑为 `(-1, 784)`，`NCHW` 与 `NHWC` 都得 $\mathbf{X} \in \mathbb{R}^{n \times 784}$。
:::

::: {.col .fig}
@fig:ch03-cls-minibatch-flatten
:::
:::
:::

::: {.slide title="单独为加载器吞吐做基准"}
[系统瓶颈分析]{.kicker}

在挂上任何神经网络之前，总是先单独给 `train_dataloader()` 的一整轮计时：

@image-classification-dataset-reading-a-minibatch-3

- **epoch 时间的硬下界：** 数据加载与模型执行构成生产者—消费者流水线，任何训练 epoch 都不会比单独的数据加载器更快。
:::

::: {.slide title="诊断数据流水线瓶颈"}
[生产者—消费者重叠]{.kicker}

::: {.cols .vc}
::: {.col}
当后台 CPU 工作线程预取批 $b + 1$、GPU 在批 $b$ 上计算时，epoch 的墙钟时间满足：

$$T_{\text{epoch}} \;\ge\; \max\!\big(T_{\text{load}},\; T_{\text{compute}}\big)$$

- **小批量（$n = 1$ 或 $16$）：** 每批的 Python 分发开销占主导（`T_load >> T_compute`），GPU 挨饿。
- **工作线程伸缩：** `num_workers=0` 时在步骤间串行阻塞；一旦 $T_{\text{load}} < T_{\text{compute}}$，额外的工作线程加速为零。
:::

::: {.col .fig}
@fig:ch03-cls-producer-consumer
:::
:::
:::

::: {.slide title="训练前可视化带标签的小批量"}
[防御性的数据检查]{.kicker}

::: {.cols .vc}
::: {.col}
无声的数据 bug——标签映射错位、空间轴转置、通道打乱——从不抛出语法错误。总是先画一张带标签的图像集：

@-image-classification-dataset-visualization-2

- **去掉单一通道：** 把 `X` 重塑为 `(-1, *self.resize)`，从 `(n, 1, h, w)` 或 `(n, h, w, 1)` 中剥掉长度为 $1$ 的通道轴。
:::

::: {.col .fig}
@fig:ch03-cls-visual-debug
:::
:::
:::

::: {.slide title="服装轮廓预示着模型的错误"}
[视觉上的错误预览]{.kicker}

显示每个类别的前三张验证图像（每类一列），立刻可以看出线性模板分类器会在哪里挣扎：

@!image-classification-dataset-inspecting-the-images-1

::: {.d2l-note}
**轮廓簇：** 长裤（`1`）和包（`8`）的轮廓独一无二；凉鞋（`5`）、运动鞋（`7`）、短靴（`9`）构成鞋类簇；而四件上装（**T 恤 `0`、套头衫 `2`、外套 `4`、衬衫 `6`**）在 $28 \times 28$ 分辨率下轮廓几乎一模一样。
:::
:::

::: {.slide title="概念自查：形状、批次与可视化调试"}
[概念自查]{.kicker}

用三个实操问题检验你对 `FashionMNIST` 流水线的理解：

1. **小批量数量：** 在 §{sec_softmax_scratch} 中换成 `batch_size=256` 后，一个训练 epoch（$60{,}000$ 张）产出多少个小批量？末批有多少张？
2. **视觉 bug vs. 数值 bug：** 以下四个 bug 中，哪些能被 `data.visualize` 的图像集一眼识破，哪些不能：*(a)* 标签偏移 $+1$；*(b)* 图像转置 $(h \leftrightarrow w)$；*(c)* 像素未归一化、留在 $[0, 255.0]$；*(d)* 每张图像每个 epoch 重复两次？
3. **上采样不变性：** 若设 `resize=(32, 32)`（经双线性插值得 $1{,}024$ 像素，$\mathbf{x}' = \mathbf{A}\mathbf{x}$），线性 softmax 分类器会获得新的表达能力吗？

::: {.d2l-note .fragment .fade-up}
**答案：** **(1)** $60{,}000 = 234 \times 256 + 96$，故每 epoch $235$ 批，末批 $96$ 张（验证集为 $39 \times 256 + 16 \to 40$ 批）。**(2)** *(a)* 与 *(b)* 一眼可见（标题错乱、衣服横躺）；*(c)* 藏得住，因为 `imshow` 会自动重缩放 `[vmin, vmax]`；*(d)* 需要检查 `len(dataloader)`。**(3)** 不能：任何线性分数 $\mathbf{w}'^\top(\mathbf{A}\mathbf{x}) + b = (\mathbf{A}^\top\mathbf{w}')^\top\mathbf{x} + b$ 已经是原始 $784$ 像素上的线性分数。
:::
:::

::: {.slide title="小结：Fashion-MNIST 数据流水线"}
[本节小结]{.kicker}

| 流水线环节 | 规格 / 形状 | 系统与建模要点 |
|:--|:--|:--|
| **数据集切分** | $60{,}000$ 训练 / $10{,}000$ 验证（每类 $6\text{k} / 1\text{k}$） | $10$ 个服装类别完全均衡；`float32` 下约 $188\text{ MB}$ |
| **像素编码** | 原始 `uint8` $\in [0, 255]$ $\to$ `float32` $\in [0, 1]$ | 深色背景 $= 0$；缩放使初始线性 logits $\mathbf{W}^\top\mathbf{x}$ 接近 $0$ |
| **小批量张量 `X`** | `(n, 1, 28, 28)`（通道在前）或 `(n, 28, 28, 1)`（通道在后），随框架而定 | $n = 64 \to 200\text{ KB}$；$n = 256 \to 803\text{ KB}$；线性层前展平为 `(n, 784)` |
| **标签向量 `y`** | 1D 整数张量 `(n,)`，取值 $\{0, \ldots, 9\}$ | 直接存 $0$ 起始的类别下标；`text_labels` 把下标映射为服装名称 |
| **Epoch 迭代** | $n=64$ 时 $938$ 批（$n=256$ 时 $235$ 批） | 每个epoch重洗牌训练切分；保留不完整的末批，不丢数据 |
| **吞吐下界** | $T_{\text{epoch}} \ge \max(T_{\text{load}}, T_{\text{compute}})$ | 总要给独立运行的加载器做基准；调好 `batch_size` 与工作线程并行度 |
:::
