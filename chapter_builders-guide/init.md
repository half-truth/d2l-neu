```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 初始化
:label:`sec_init_param`

到目前为止，我们训练的每个神经网络都从随机权重出发，通常由框架的默认初始化器抽取。然而 :numref:`sec_numerical_stability` 表明这个起点可以多么不容情面：若每层轻微放大或衰减激活，深层堆叠会把该因子指数级复合，训练还没开始就已停滞。

那一节也推导了单层的补救：以标准差 $g/\sqrt{n_\textrm{in}}$ 抽取权重，其中 $n_\textrm{in}$ 是层的输入宽度，*增益*（gain）$g$ 补偿紧随其后的激活函数：ReLU 之前取 $g = \sqrt{2}$（He 初始化，:numref:`subsec_he_init`），线性输出取 $g = 1$。在该法则下，每层保持其输入的均方。

你或许以为把这条规则施加到每一层就一劳永逸地解决了初始化。出人意料，并非如此。在残差网络中，即便每一层都遵守 He 初始化，激活仍会随深度爆炸。每个残差块把其主体 $f$ 的输出（:numref:`sec_model_construction`）加到输入上。若主体保持输入均方、且产生与输入不相关的输出，则两者之和的均方*翻倍*。跨 32 个残差块，还没走一步梯度，激活标准差就已膨胀 $2^{16} \approx 65{,}000$ 倍。

因此，健全的初始化取决于*架构的接线方式*，而不只是单个层的类型；我们需要干净的机制把自定义规则施加到整棵模块树上。本节前半部分讲机制：在整个模块树上施加初始化器、用截断正态约束极端抽样、编写自定义初始化器、以及就地编辑权重。后半部分请放慢速度：我们分析残差块之间的方差增长，并通过缩小或清零每个块的输出投影来修复它。

```{.python .input #init-initialization}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #init-initialization}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #init-initialization}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #init-initialization}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```


## 施加初始化器

如 :numref:`sec_numerical_stability` 所见，默认的线性层初始化器并不做 He 初始化（:numref:`subsec_he_init`）。要把 He 初始化（或我们稍后推导的随深度变化的残差缩放）施加到整个模型上，需要遍历模块树（:numref:`sec_model_construction`）。下面在宽 256 的 10 层 ReLU 堆叠（无偏置）上、喂入 1,024 个标准正态输入，比较默认初始化与 He 初始化。

:begin_tab:`mxnet`
Gluon 默认从 $U(-0.07, 0.07)$ 抽取。`net.initialize(init.MSRAPrelu(factor_type='in', slope=0), force_reinit=True)` 在整棵块树上施加 He 初始化（$g = \sqrt{2}$），覆盖既有权重：
:end_tab:

:begin_tab:`pytorch`
PyTorch 默认从 $U(-1/\sqrt{n_\textrm{in}}, 1/\sqrt{n_\textrm{in}})$ 抽取（He 方差的六分之一）。`net.apply(init_he)` 对每个子模块调用 `init_he`，使用就地的 `nn.init.kaiming_normal_`（尾随下划线），使既有的 `nn.Parameter` 引用保持不变：
:end_tab:

:begin_tab:`tensorflow`
Keras 默认 Glorot 均匀。要重新初始化既有的 Keras 模型，我们遍历 `model.layers` 并就地 `assign` 一次新抽取——每层实例化一个新的 `initializer_class()`，因为未播种的 Keras 初始化器实例被复用时会重放同样的数：
:end_tab:

:begin_tab:`jax`
NNX 默认 LeCun 正态（He 方差的一半）。我们遍历 `nnx.iter_modules(model)`，为每个 `nnx.Linear` 层切分一个新随机键，并用 `nnx.initializers.he_normal()` 就地更新 `layer.kernel[...]`：
:end_tab:
```{.python .input #init-applying-initializers-1}
%%tab mxnet
net = nn.Sequential()
for _ in range(10):
    net.add(nn.Dense(256, activation='relu', use_bias=False, in_units=256))
net.initialize()
X = mnp.random.normal(size=(1024, 256))
print(f'default: mean square of the output {float((net(X) ** 2).mean()):.2g}')

net.initialize(init.MSRAPrelu(factor_type='in', slope=0), force_reinit=True)
print(f'He:      mean square of the output {float((net(X) ** 2).mean()):.2g}')
```

```{.python .input #init-applying-initializers-1}
%%tab pytorch
net = nn.Sequential(*[module for _ in range(10) for module in
                      (nn.Linear(256, 256, bias=False), nn.ReLU())])
X = torch.randn(1024, 256)
print(f'default: mean square of the output {net(X).pow(2).mean():.2g}')

def init_he(module):
    if isinstance(module, nn.Linear):
        nn.init.kaiming_normal_(module.weight, nonlinearity='relu')

net.apply(init_he)
print(f'He:      mean square of the output {net(X).pow(2).mean():.2g}')
```

```{.python .input #init-applying-initializers-1}
%%tab tensorflow
net = tf.keras.Sequential([
    tf.keras.layers.Dense(256, activation='relu', use_bias=False)
    for _ in range(10)])
X = tf.random.normal((1024, 256))
print(f'default: mean square of the output '
      f'{float(tf.reduce_mean(net(X) ** 2)):.2g}')

def reinit(model, initializer_class):
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.Dense):
            init = initializer_class()   # one object per layer
            layer.kernel.assign(init(layer.kernel.shape))

reinit(net, tf.keras.initializers.HeNormal)
print(f'He:      mean square of the output '
      f'{float(tf.reduce_mean(net(X) ** 2)):.2g}')
```

```{.python .input #init-applying-initializers-1}
%%tab jax
rngs = nnx.Rngs(d2l.get_key())
net = nnx.Sequential(*[module for _ in range(10) for module in
                       (nnx.Linear(256, 256, use_bias=False, rngs=rngs),
                        nnx.relu)])
X = jax.random.normal(d2l.get_key(), (1024, 256))
print(f'default: mean square of the output {(net(X) ** 2).mean():.2g}')

def reinit(model, key, init_fn):
    layers = [m for _, m in nnx.iter_modules(model)
              if isinstance(m, nnx.Linear)]
    for layer, subkey in zip(layers, jax.random.split(key, len(layers))):
        layer.kernel[...] = init_fn(
            subkey, layer.kernel.shape, layer.kernel.dtype)

reinit(net, d2l.get_key(), nnx.initializers.he_normal())
print(f'He:      mean square of the output {(net(X) ** 2).mean():.2g}')
```

在默认初始化器下，输出均方坍缩了几个数量级，因为每层都把方差乘上一个严格小于 1 的因子。换用 He 初始化后，输出均方回到约 1（输入均方）的两倍以内，余下的散布只是随机的有限宽度涨落跨十层的复合。

:begin_tab:`pytorch`
这一模式就是全部接口。后续章节把它包装成辅助函数，如卷积网络的 `init_cnn`，但每一个都只是交给 `apply` 的一个 `init_he` 式函数。
:end_tab:

### 截断正态
:label:`subsec_truncated_normals`

标准高斯把方差做对了，但尾部延伸到无穷。对微型层这无关紧要；可在大模型 $10^8$ 个权重中，几乎必然有几十个条目落在五个标准差之外。为避免极端的初始离群值，BERT 与 Vision Transformer 等现代语言与视觉模型从*截断正态*（truncated normal）中抽取：拒绝并重抽 $\sigma$ 的固定倍数之外的样本 :cite:`Devlin.Chang.Lee.ea.2018,Dosovitskiy.Beyer.Kolesnikov.ea.2021`。裁剪尾部也会略微削减方差，有的框架实现靠重缩放补偿，有的则保持原样。

:begin_tab:`mxnet`
由于 `mxnet.init` 没有内置的截断正态，我们在循环中重抽 $\pm 2\sigma$ 之外的条目：
:end_tab:

:begin_tab:`pytorch`
`nn.init.trunc_normal_` 接收*绝对*截断点 `a` 与 `b`（默认 $\pm 2$），因此在 `std=0.02` 下于 $\pm 2\sigma$ 截断需要传 `a=-0.04, b=0.04`：
:end_tab:

:begin_tab:`tensorflow`
`tf.keras.initializers.TruncatedNormal` 在 $\pm 2\sigma$ 截断但不重缩放（而 `HeNormal` 截断并重缩放以达到目标方差）：
:end_tab:

:begin_tab:`jax`
`nnx.initializers.truncated_normal` 以 $\sigma$ 的倍数接收截断点（默认 `lower=-2.0, upper=2.0`）：
:end_tab:
```{.python .input #init-truncated-normals}
%%tab mxnet
def trunc_normal(sigma, shape):
    w = mnp.random.normal(0, sigma, shape)
    tails = mnp.abs(w) > 2 * sigma
    while bool(tails.any()):
        w = mnp.where(tails, mnp.random.normal(0, sigma, shape), w)
        tails = mnp.abs(w) > 2 * sigma
    return w

w = mnp.random.normal(0, 0.02, (1000, 1000))
print(f'normal:    std {float(w.std()):.4f}, '
      f'max weight {float(mnp.abs(w).max()):.4f}')
w = trunc_normal(0.02, (1000, 1000))
print(f'truncated: std {float(w.std()):.4f}, '
      f'max weight {float(mnp.abs(w).max()):.4f}')
```

```{.python .input #init-truncated-normals}
%%tab pytorch
w = torch.empty(1000, 1000)
nn.init.normal_(w, std=0.02)
print(f'normal:    std {w.std():.4f}, max weight {w.abs().max():.4f}')
nn.init.trunc_normal_(w, std=0.02, a=-0.04, b=0.04)
print(f'truncated: std {w.std():.4f}, max weight {w.abs().max():.4f}')
```

```{.python .input #init-truncated-normals}
%%tab tensorflow
w = tf.keras.initializers.RandomNormal(stddev=0.02)((1000, 1000)).numpy()
print(f'normal:    std {w.std():.4f}, max weight {abs(w).max():.4f}')
w = tf.keras.initializers.TruncatedNormal(stddev=0.02)((1000, 1000)).numpy()
print(f'truncated: std {w.std():.4f}, max weight {abs(w).max():.4f}')
```

```{.python .input #init-truncated-normals}
%%tab jax
w = nnx.initializers.normal(stddev=0.02)(d2l.get_key(), (1000, 1000))
print(f'normal:    std {w.std():.4f}, max weight {jnp.abs(w).max():.4f}')
w = nnx.initializers.truncated_normal(stddev=0.02)(d2l.get_key(), (1000, 1000))
print(f'truncated: std {w.std():.4f}, max weight {jnp.abs(w).max():.4f}')
```

在 $\sigma = 0.02$ 的一百万次标准正态抽样中，极端权重接近 $5\sigma = 0.1$；而截断正态保证 $|w| \leq 0.04$。裁剪尾部把经验标准差从 $0.02$ 降到约 $0.0176$。BERT 这类固定 $\sigma$ 的配方干脆接受这一轻微降低，而保方差的方案在截断后重缩放以精确命中目标方差。

## 自定义初始化器与直接编辑

每当内置初始化器与论文或架构的要求不匹配时，我们可以自己写初始化器，或直接编辑参数张量。两者都建立在各框架的初始化器接口上：

:begin_tab:`mxnet`
在 Gluon 中，初始化器是 `init.Initializer` 的子类，其 `_init_weight` 方法就地填充交给它的数组。
:end_tab:

:begin_tab:`pytorch`
在 PyTorch 中，初始化器是一个就地覆写参数的函数。
:end_tab:

:begin_tab:`tensorflow`
在 Keras 中，初始化器是把 `(shape, dtype)` 映射到张量的对象：子类化 `tf.keras.initializers.Initializer` 并实现 `__call__`。层随后经其初始化器参数接收一个实例。
:end_tab:

:begin_tab:`jax`
在 NNX 中，初始化器是任何签名为 `(key, shape, dtype) -> array` 的函数。
:end_tab:

### 自选增益的规则

现在实现引言中带增益参数化的正态规则：以标准差 $g/\sqrt{n_\textrm{in}}$ 抽取权重，$g$ 任选。He 初始化对应 $g = \sqrt{2}$，下文的残差网络实验还将测试 $g = 1$、$g = 1/\sqrt{N}$（$N$ 为块数）以及每个块输出投影上的 $g = 0$。写一个可复用的初始化器即可干净地覆盖全部四种情形。

:begin_tab:`mxnet`
子类存储增益。Gluon 的权重形状为 $(n_\textrm{out}, n_\textrm{in})$：
:end_tab:

:begin_tab:`pytorch`
该函数遵循 `torch.nn.init` 的约定：覆写传入的张量，名字以 underscore 结尾。PyTorch 的权重形状为 $(n_\textrm{out}, n_\textrm{in})$：
:end_tab:

:begin_tab:`tensorflow`
子类存储增益。Keras 的核形状为 $(n_\textrm{in}, n_\textrm{out})$：
:end_tab:

:begin_tab:`jax`
一个以增益为参数的函数返回该初始化器。NNX 的核形状为 $(n_\textrm{in}, n_\textrm{out})$：
:end_tab:

```{.python .input #init-custom-initializers-1}
%%tab mxnet
class ScaledNormal(init.Initializer):
    def __init__(self, gain):
        super().__init__()
        self.gain = gain

    def _init_weight(self, name, data):
        std = self.gain / math.sqrt(data.shape[1])
        data[:] = std * mnp.random.normal(size=data.shape)
```

```{.python .input #init-custom-initializers-1}
%%tab pytorch
def scaled_normal_(weight, gain):
    nn.init.normal_(weight, std=gain / math.sqrt(weight.shape[1]))
```

```{.python .input #init-custom-initializers-1}
%%tab tensorflow
class ScaledNormal(tf.keras.initializers.Initializer):
    def __init__(self, gain):
        self.gain = gain

    def __call__(self, shape, dtype=None):
        std = self.gain / math.sqrt(shape[0])
        return std * tf.random.normal(shape, dtype=dtype or tf.float32)
```

```{.python .input #init-custom-initializers-1}
%%tab jax
def scaled_normal(gain):
    def init(key, shape, dtype=jnp.float32):
        std = gain / math.sqrt(shape[0])
        return std * jax.random.normal(key, shape, dtype)
    return init
```

### 直接编辑

偶尔我们想直接修改参数值，比如初始化之后或加载权重之后。由于 ReLU 是正齐次的，把十层堆叠中最后一层的权重减半，会把每个输出激活减半，因此应把输出均方缩小为四分之一。

:begin_tab:`mxnet`
`weight.data()[:] *= 0.5` 在 `autograd.record()` 之外就地编辑底层数组。
:end_tab:

:begin_tab:`pytorch`
把对叶子 `nn.Parameter` 张量的就地编辑包在 `with torch.no_grad():` 里，以免 autograd 拒绝。
:end_tab:

:begin_tab:`tensorflow`
`w.assign(0.5 * w)` 在任何 `GradientTape` 之外就地更新 `tf.Variable`。
:end_tab:

:begin_tab:`jax`
`kernel[...] *= 0.5` 修改被跟踪的 `nnx.Param` 变量内部的数组。
:end_tab:
```{.python .input #init-custom-initializers-2}
%%tab mxnet
before = float((net(X) ** 2).mean())
net[-1].weight.data()[:] *= 0.5
print(f'{before:.2g} before, {float((net(X) ** 2).mean()):.2g} after')
```

```{.python .input #init-custom-initializers-2}
%%tab pytorch
before = net(X).pow(2).mean()
with torch.no_grad():
    net[-2].weight *= 0.5
print(f'{before:.2g} before, {net(X).pow(2).mean():.2g} after')
```

```{.python .input #init-custom-initializers-2}
%%tab tensorflow
before = float(tf.reduce_mean(net(X) ** 2))
w = net.layers[-1].kernel
w.assign(0.5 * w)
print(f'{before:.2g} before, {float(tf.reduce_mean(net(X) ** 2)):.2g} after')
```

```{.python .input #init-custom-initializers-2}
%%tab jax
before = (net(X) ** 2).mean()
net.layers[-2].kernel[...] *= 0.5
print(f'{before:.2g} before, {(net(X) ** 2).mean():.2g} after')
```

不出所料，输出均方恰好降到先前值的四分之一。

## 残差网络的初始化

### 跨块的方差增长

前文断言：即便每一层都遵守 He 法则，深层残差堆叠在初始化时也会爆炸。为证明它，注意残差块计算 $\mathbf{x}_{k+1} = \mathbf{x}_k + f_k(\mathbf{x}_k)$。取 :numref:`sec_model_construction` 的两层主体，并像许多现代残差块与 transformer 那样把中间扩为四倍：一层从宽 $d$ 到 $4d$ 的线性层、一个 ReLU、以及一层从 $4d$ 回到 $d$ 的线性*输出投影*。所有偏置从零开始。第一层用 He 初始化（$g = \sqrt{2}$），因为其后是 ReLU；输出投影用标准差 $g/\sqrt{4d}$，增益 $g$ 保持自由（$g = 1$ 即 :numref:`sec_numerical_stability` 的标准线性层法则）。

![一个残差块各点上信号的均方。He 层把 $m_k$ 翻倍，ReLU 再把它减半，输出投影把它乘以 $g^2$。恒等路径把 $m_k$ 绕过主体，两个均方在求和处相加。](../img/bg-res-variance.svg)
:label:`fig_bg_res-variance`

记 $m_k$ 为 $\mathbf{x}_k$ 各条目的均方；:numref:`fig_bg_res-variance` 跟踪它穿过整个块。经过第一个线性层把 $m_k$ 翻倍，ReLU 再把它减回 $m_k$（:numref:`subsec_he_init`）。输出投影随后把均方缩放 $4d \cdot g^2/(4d) = g^2$，故主体输出 $f_k(\mathbf{x}_k)$ 的均方为 $g^2 m_k$。关键的来了：由于输出投影的权重零均值且与 $\mathbf{x}_k$ 独立，主体输出 $f_k(\mathbf{x}_k)$ 与跳连信号 $\mathbf{x}_k$ 不相关。两者的均方因此相加：

$$m_{k+1} = m_k + g^2 m_k = (1 + g^2)\, m_k.$$

只要 $g \neq 0$，每个块都把激活均方放大 $1 + g^2 > 1$ 倍。取 $g = 1$，每块把方差翻倍，跨 $N$ 个块激活标准差增长 $2^{N/2}$ 倍：2 块后 $2\times$，8 块后 $16\times$，32 块后 $65{,}536\times$。每一层都遵守了单层方差法则，网络整体却爆炸了——因为那条局部法则对每个块把输入重新加回来的跳连视而不见。

### 缩小输出投影

跨 $N$ 个块，逐块因子复合成 $(1 + g^2)^N$。要让激活在任意深度保持良好缩放，必须随 $N$ 增大而收缩 $g$。取 $g^2 = 1/N$，把每个主体的输出投影缩放 $1/\sqrt{N}$，复合被干净地封住：

$$m_N = \left(1 + \frac{1}{N}\right)^N m_0 \leq e\, m_0,$$

因为 $(1 + 1/N)^N$ 单调递增到 $e$。激活标准差的增长至多 $\sqrt{e} \approx 1.65$ 倍，与深度无关（2 块后 $1.5$，8 块后 $1.60$，32 块后 $1.64$）。同样的 $1/\sqrt{N}$ 缩放在实践中广泛使用：例如 GPT-2 :cite:`Radford.Wu.Child.ea.2019` 把每条残差*分支*输出投影的初始标准差缩小 $1/\sqrt{N}$，$N$ 是网络中残差分支的总数。它的块对输入做归一化，增长是加性而非乘性的（见练习），同一缩放仍把和封住。Fixup :cite:`Zhang.Dauphin.Ma.2019` 为完全没有归一化层的残差网络推导了这类随深度变化的缩放。

### 零输出投影

若把这一思路推到极限、取 $g = 0$ 呢？乍看之下，零初始化很危险：把*所有*权重清零会让全部隐藏单元永远困在相同的对称性里（:numref:`sec_numerical_stability`）。只清零每个残差主体的输出投影则完全不同。在第 0 步，每个主体输出零，于是每个块恰为恒等映射，整个网络起步时行为干净，而深度在训练中逐渐被激活。对称性从不会冻死学习，因为主体的第一层保留了随机权重：第一次反向传播时，输出投影收到非零梯度（其 ReLU 输入非零），立即离开零点；从第二步起，梯度也自由流入第一层。:numref:`fig_bg_zero-out-proj` 展示这三个阶段，并与全零的陷阱对比。

![只清零残差主体的输出投影 $W_{\mathrm{out}}$。首次前向传播中主体输出 $f = 0$，块即恒等，但隐藏激活 $\mathbf{h}$ 非零。因此第一次反向传播给 $W_{\mathrm{out}}$ 非零梯度 $\boldsymbol{\delta}\mathbf{h}^\top$（$\boldsymbol{\delta}$ 是到达主体输出的梯度），而 $W_{\mathrm{in}}$ 收不到。从下一步起两层都开始训练。底行：两层都清零时 $\mathbf{h} = 0$，任何一层都收不到梯度。](../img/bg-zero-out-proj.svg)
:label:`fig_bg_zero-out-proj`

零初始化的分支有清晰的传承。:citet:`Goyal.Dollar.Girshick.ea.2017` 把每个残差块最后的缩放因子清零，以大 mini批训练 ResNet。Fixup 把零输出投影与其随深度的缩放结合。后续工作把零矩阵换成分支上单个从零开始的可学习标量 :cite:`De.Smith.2020,Bachlechner.Majumder.Mao.ea.2021`。

### 测量跨深度的方差
:label:`subsec_variance_across_depth`

现在对全部三个预测做实证检验。`WideResidualBlock` 用我们自定义的增益缩放正态初始化器实现 $d \to 4d \to d$ 残差块：扩展层取增益 $\sqrt{2}$，输出投影取可配置的 `out_gain`：

```{.python .input #init-watching-the-variance-compound-1}
%%tab mxnet
class WideResidualBlock(nn.Block):
    def __init__(self, d, out_gain):
        super().__init__()
        self.body = nn.Sequential()
        self.body.add(
            nn.Dense(4 * d, activation='relu',
                     weight_initializer=ScaledNormal(math.sqrt(2))),
            nn.Dense(d, weight_initializer=ScaledNormal(out_gain)))

    def forward(self, X):
        return X + self.body(X)
```

```{.python .input #init-watching-the-variance-compound-1}
%%tab pytorch
class WideResidualBlock(nn.Module):
    def __init__(self, d, out_gain):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(d, 4 * d), nn.ReLU(),
                                  nn.Linear(4 * d, d))
        for layer, gain in ((self.body[0], math.sqrt(2)),
                            (self.body[2], out_gain)):
            scaled_normal_(layer.weight, gain)
            nn.init.zeros_(layer.bias)

    def forward(self, X):
        return X + self.body(X)
```

```{.python .input #init-watching-the-variance-compound-1}
%%tab tensorflow
class WideResidualBlock(tf.keras.layers.Layer):
    def __init__(self, d, out_gain, **kwargs):
        super().__init__(**kwargs)
        self.body = tf.keras.Sequential([
            tf.keras.layers.Dense(
                4 * d, activation='relu',
                kernel_initializer=ScaledNormal(math.sqrt(2))),
            tf.keras.layers.Dense(
                d, kernel_initializer=ScaledNormal(out_gain))])

    def call(self, X):
        return X + self.body(X)
```

```{.python .input #init-watching-the-variance-compound-1}
%%tab jax
class WideResidualBlock(nnx.Module):
    def __init__(self, d, out_gain, *, rngs):
        self.body = nnx.Sequential(
            nnx.Linear(d, 4 * d, kernel_init=scaled_normal(math.sqrt(2)),
                       rngs=rngs),
            nnx.relu,
            nnx.Linear(4 * d, d, kernel_init=scaled_normal(out_gain),
                       rngs=rngs))

    def __call__(self, X):
        return X + self.body(X)
```

接着，`std_across_depth` 构建一个 `num_blocks` 个宽 64 块的堆叠，喂入 256 个 $\mathcal{N}(0, 1)$ 输入，并跟踪输入处与每个块之后的激活标准差：

```{.python .input #init-watching-the-variance-compound-2}
%%tab mxnet
def std_across_depth(num_blocks, out_gain):
    net = nn.Sequential()
    net.add(*[WideResidualBlock(64, out_gain) for _ in range(num_blocks)])
    net.initialize()  # deferred: the draws happen at the forward pass
    X = mnp.random.normal(0, 1, (256, 64))
    stds = [float(X.std())]
    for block in net:
        X = block(X)
        stds.append(float(X.std()))
    return stds
```

```{.python .input #init-watching-the-variance-compound-2}
%%tab pytorch
def std_across_depth(num_blocks, out_gain):
    net = nn.Sequential(*[WideResidualBlock(64, out_gain)
                          for _ in range(num_blocks)])
    X = torch.randn(256, 64)
    stds = [X.std().item()]
    with torch.no_grad():
        for block in net:
            X = block(X)
            stds.append(X.std().item())
    return stds
```

```{.python .input #init-watching-the-variance-compound-2}
%%tab tensorflow
def std_across_depth(num_blocks, out_gain):
    net = tf.keras.Sequential([WideResidualBlock(64, out_gain)
                               for _ in range(num_blocks)])
    X = tf.random.normal((256, 64))
    stds = [float(tf.math.reduce_std(X))]
    for block in net.layers:
        X = block(X)
        stds.append(float(tf.math.reduce_std(X)))
    return stds
```

```{.python .input #init-watching-the-variance-compound-2}
%%tab jax
def std_across_depth(num_blocks, out_gain):
    rngs = nnx.Rngs(d2l.get_key())
    net = nnx.Sequential(*[WideResidualBlock(64, out_gain, rngs=rngs)
                           for _ in range(num_blocks)])
    X = jax.random.normal(rngs(), (256, 64))
    stds = [float(X.std())]
    for block in net.layers:
        X = block(X)
        stds.append(float(X.std()))
    return stds
```

比较三种增益调度：未缩放（$g = 1$）、缩放（$g = 1/\sqrt{N}$）与零（$g = 0$），打印 $N = 2, 8, 32$ 的最终标准差，并画出 $N = 32$ 的完整深度剖面：

```{.python .input #init-watching-the-variance-compound-3}
gains = {'unscaled': lambda n: 1.0, 'scaled': lambda n: n ** -0.5,
         'zero': lambda n: 0.0}
profiles = {n: [std_across_depth(n, gain(n)) for gain in gains.values()]
            for n in (2, 8, 32)}
print(f'{"N":>3}' + ''.join(f'{name:>10}' for name in gains))
for n, stds in profiles.items():
    print(f'{n:>3}' + ''.join(f'{s[-1]:>10.3g}' for s in stds))
d2l.plot(list(range(33)), profiles[32], 'blocks', 'std of activations',
         legend=list(gains), yscale='log', figsize=(4.5, 3))
```

实证曲线证实了我们的分析。未缩放的堆叠每块大约增长 $\sqrt{2}$ 倍（对数尺度上是条直线），32 个块后达到约两万到二十万之间的某个值（多数单次运行略低于理论的 $\sqrt{\mathbb{E}[m_{32}]} = 65{,}536$，因为连乘随机正因子产生右偏分布，其中位数低于其均值的平方根）。初始激活已达数万量级，再去尝试训练未缩放的堆叠几乎没有意义。相比之下，$1/\sqrt{N}$ 缩放的堆叠在每一深度都安然处于 1.4 到 1.9 之间，与我们的 1.5–1.65 预测吻合；而把输出投影清零则让标准差在全部 32 个块上平躺在 1。

像这样跑一个快速的前向诊断，能在浪费 GPU 时间训练之前立即抓住坏掉的初始化。不过注意，它无法告诉你训练开始之后 $1/\sqrt{N}$ 缩放与零初始化哪个优化得更快：两者都在第 0 步保持信号尺度，区别只在于残差分支是一开始就活跃，还是在前几次更新中苏醒。

最后记住，初始化只控制第 0 步。随着梯度步更新权重，仅靠初始化并不能保证激活保持良好缩放——这正是归一化层（:numref:`sec_batch_norm`）登场的时刻。

## 小结

框架默认初始化器不使用 He 初始化，因此没有归一化层的深网络需要显式初始化（经构造参数、整树回调或直接就地编辑施加），而截断正态防止大模型中罕见的极端离群值。关键的是，逐层方差规则（:numref:`sec_numerical_stability`)对残差架构并不够：把每个块的主体加回其输入会把激活均方乘 $1 + g^2$，使 $g = 1$ 每块爆炸 $\sqrt{2}$ 倍。把每个块的输出投影缩放 $1/\sqrt{N}$，对任意深度 $N$ 都把激活增长封在 $\sqrt{e}$；而清零输出投影让每个块从恒等映射起步，且不把网络困进对称性。

## 练习

1. **截断正态。** 对在 $\pm 2\sigma$ 截断的正态分布：截断丢弃了多大比例的抽样？它把标准差缩小多少？两个量都没有初等闭式；用标准正态密度与分布函数表达它们，并借助表值求值。对照 :numref:`subsec_truncated_normals` 演示的打印输出验证标准差，并统计其普通正态抽取中落在 $\pm 2\sigma$ 之外的条目数来验证丢弃比例。

2. [code] **归一化的输入。** 许多残差网络对每个主体的输入做归一化：主体读取 $\mathbf{x}_k / r_k$ 而非 $\mathbf{x}_k$，其中 $r_k$ 是每个样本 $\mathbf{x}_k$ 各条目的均方根。
    1. 证明此时主体输出的均方为 $g^2$，无论 $\mathbf{x}_k$ 的尺度如何；且取 $m_0 = 1$ 时 $N$ 个块后的均方为 $1 + N g^2$。与未归一化的块相比，随深度的增长如何？
    1. 哪个增益使堆叠末端的均方对每个 $N$ 都等于 2？与 GPT-2 的缩放比较。
    1. 给 `WideResidualBlock` 加上归一化，测 $N = 32$ 时 $g = 1$ 与 $g = 1/\sqrt{N}$ 跨深度的标准差，并与你的预测及 :numref:`subsec_variance_across_depth` 的实测图比较。

3. [code] **Kaiming 初始化。** 实现 :numref:`subsec_he_init` 的 Kaiming（He）初始化器（均匀与正态），带显式的 `nonlinearity` 参数在 `'relu'` 与 `'linear'` 之间切换增益。
    1. 在 512 输入、256 输出的层的权重上，用均值、标准差与范围检查两者：正态初始化器对照本节的缩放正态初始化器，均匀初始化器对照其预测界与标准差。解释范围内任何差异。
    1. 把你的正态初始化器施加到 :numref:`subsec_variance_across_depth` 的堆叠上，每个块的两层都用 `'relu'` 增益。预测每个块把均方乘多少倍，并把实测曲线加进 :numref:`subsec_variance_across_depth` 的图中对照。

    *改编自 CMU 10-714，[Homework 2](https://github.com/dlsyscourse/hw2)
    与 [Homework 4](https://github.com/dlsyscourse/hw4)。*

4. [code] **跨深度的梯度。** ● 穿过一个块的反向传播把梯度乘以 $\mathbf{x} \mapsto \mathbf{x} + f(\mathbf{x})$ 转置后的雅可比。
    1. 对反向传播重复本节的论证。证明主体把梯度的均方乘 $g^2$——尽管反向传播对各层的输出而非输入求和——于是每个块再把它乘 $1 + g^2$。
    1. 在 $N = 32$ 时对三种增益选择验证该预测：计算堆叠输出之和对输入的梯度，并把其均方与输出处梯度的均方比较。

5. [code] **数据驱动的校准。** ● 用未缩放的增益初始化 :numref:`subsec_variance_across_depth` 的堆叠，然后在单位方差输入的一个小批量上逐块校准。依次对每个块：把小批量前向传播到该块，测量其主体输出 $f_k(\mathbf{x}_k)$ 的标准差，并重缩放该块的输出投影，使该标准差变为 $1/\sqrt{N}$。这把 :citet:`Mishkin.Matas.2016` 的逐层单位方差初始化适配到残差堆叠上。
    1. 解释为什么各块必须按顺序校准，而不能用一次前向传播同时完成。
    1. 解释为什么校准瞄准主体输出而非块输出 $\mathbf{x}_k + f_k(\mathbf{x}_k)$。
    1. 预测校准后堆叠末端的标准差。把校准后的深度—标准差曲线与缩放增益的曲线并排画出，并解释差异。

[Discussions](https://d2l.discourse.group/t/36754)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §5.3]{.kicker}

参数初始化<br>**框架默认 · 整树初始化器 · 截断正态 · 残差方差 $(1 + g^2)^N$ · $1/\sqrt{N}$ 与零缩放**
:::
:::

::: {.slide title="为什么逐层 He 初始化在 ResNet 中仍会爆炸"}
[残差初始化悖论]{.kicker}

::: {.cols .vc}
::: {.col}
- **加性的跳连：** 每个残差块计算 $\mathbf{x}_{k+1} = \mathbf{x}_k + f_k(\mathbf{x}_k)$。
- **不相关的方差相加：** 当 $\mathbf{x}_k$ 与 $f_k(\mathbf{x}_k)$ 都有单位均方且不相关时，其和的均方**翻倍**（每块 $2\times$ 方差）。
- **随深度指数爆炸：** 跨 $N = 32$ 个残差块，第 $0$ 步激活标准差复合 $2^{32/2} = 2^{16} = 65{,}536\times$。
:::

::: {.col .fig .big}
@fig:ch05-bg-res-explosion
:::
:::
:::

::: {.slide title="默认初始化器不使用 He 初始化" only="pytorch"}
[默认值为何压垮深层 ReLU 堆叠]{.kicker}

::: {.cols .vc}
::: {.col}
- **每个 ReLU 层的默认方差乘子（$\frac{1}{2}n_{\text{in}}\sigma^2$）：** `nn.Linear` 抽 $U(\pm 1/\sqrt{n_{\text{in}}})$，故 $\sigma^2 = \frac{1}{3n_{\text{in}}}$，每层把均方乘 $\frac{1}{6}$（10 层后 $6^{-10} \approx 1.7 \times 10^{-8}$）。
- **He 初始化**（$\sigma^2 = 2/n_{\text{in}}$）把乘子恰好保持在 $1$。
:::

::: {.col .fig .big}
@fig:ch05-bg-default-init-decay
:::
:::
:::

::: {.slide title="默认初始化器不使用 He 初始化" only="tensorflow"}
[默认值为何压垮深层 ReLU 堆叠]{.kicker}

::: {.cols .vc}
::: {.col}
- **每个 ReLU 层的默认方差乘子（$\frac{1}{2}n_{\text{in}}\sigma^2$）：** `Dense` 用 Glorot 均匀；$n_{\text{in}} = n_{\text{out}}$ 时 $\sigma^2 = \frac{1}{n_{\text{in}}}$，乘子 $\frac{1}{2}$（10 层后 $2^{-10} \approx 9.8 \times 10^{-4}$）。
- **He 初始化**（$\sigma^2 = 2/n_{\text{in}}$）把乘子恰好保持在 $1$。
:::

::: {.col .fig .big}
@fig:ch05-bg-default-init-decay
:::
:::
:::

::: {.slide title="默认初始化器不使用 He 初始化" only="jax"}
[默认值为何压垮深层 ReLU 堆叠]{.kicker}

::: {.cols .vc}
::: {.col}
- **每个 ReLU 层的默认方差乘子（$\frac{1}{2}n_{\text{in}}\sigma^2$）：** `nnx.Linear` 用 LeCun 正态，$\sigma^2 = \frac{1}{n_{\text{in}}}$，每层把均方乘 $\frac{1}{2}$（10 层后 $2^{-10} \approx 9.8 \times 10^{-4}$）。
- **He 初始化**（$\sigma^2 = 2/n_{\text{in}}$）把乘子恰好保持在 $1$。
:::

::: {.col .fig .big}
@fig:ch05-bg-default-init-decay
:::
:::
:::

::: {.slide title="默认初始化器不使用 He 初始化" only="mxnet"}
[默认值为何压垮深层 ReLU 堆叠]{.kicker}

::: {.cols .vc}
::: {.col}
- **每个 ReLU 层的默认方差乘子（$\frac{1}{2}n_{\text{in}}\sigma^2$）：** `nn.Dense` 抽 $U(-0.07, 0.07)$，宽 256 处乘子 $0.21$（10 层后约 $1.6 \times 10^{-7}$）。
- **He 初始化**（$\sigma^2 = 2/n_{\text{in}}$）把乘子恰好保持在 $1$。
:::

::: {.col .fig .big}
@fig:ch05-bg-default-init-decay
:::
:::
:::

::: {.slide title="在 10 层模块树上施加 He 初始化"}
[整树初始化]{.kicker}

::: {.cols .vc}
::: {.col}
- 遍历模块树施加 He 初始化（$\sigma = \sqrt{2 / n_{\text{in}}}$），把 10 层 ReLU 堆叠的输出均方恢复到 1 的量级。
:::

::: {.col .fig}
@fig:ch05-bg-tree-apply-init
:::
:::
:::

::: {.slide title="遍历树以施加 He 初始化"}
[整树初始化]{.kicker}

@init-applying-initializers-1
:::

::: {.slide title="截断正态消除极端的初始离群值"}
[大规模下约束尾部抽样]{.kicker}

::: {.cols .vc}
::: {.col}
- 跨 $10^8$ 个权重，高斯会产生几十个 $>5\sigma$ 的离群值。BERT 与 ViT 使用**截断正态**：重抽 $\pm 2\sigma$ 之外的样本（std 约 $0.88\times$）：

@init-truncated-normals
:::

::: {.col .fig}
@fig:ch05-bg-truncated-normal
:::
:::
:::

::: {.slide title="编写增益参数化的自定义初始化器" only="pytorch,mxnet"}
[自定义初始化器接口]{.kicker}

::: {.cols .vc}
::: {.col}
- 我们实现一个可复用的正态初始化器，标准差 $\sigma = g / \sqrt{n_{\text{in}}}$（权重存为 `(n_out, n_in)`）：

@init-custom-initializers-1
:::

::: {.col .fig}
@fig:ch05-bg-weight-shape-conventions
:::
:::
:::

::: {.slide title="编写增益参数化的自定义初始化器" only="tensorflow,jax"}
[自定义初始化器接口]{.kicker}

::: {.cols .vc}
::: {.col}
- 我们实现一个可复用的正态初始化器，标准差 $\sigma = g / \sqrt{n_{\text{in}}}$（核存为 `(n_in, n_out)`）：

@init-custom-initializers-1
:::

::: {.col .fig}
@fig:ch05-bg-weight-shape-conventions-in-out
:::
:::
:::

::: {.slide title="就地直接编辑参数张量"}
[直接的权重操作]{.kicker}

我们还可以直接就地重缩放或编辑参数张量。由于 ReLU 是正齐次的，把最后一层的权重减半会把输出均方变为四分之一：

@init-custom-initializers-2
:::

::: {.slide title="推导残差块内外的方差增长"}
[残差块方差分析]{.kicker}

::: {.cols .vc}
::: {.col}
$$m_{k+1} = m_k + g^2 m_k = (1 + g^2)\, m_k$$

1. **扩展 + ReLU 保持输入尺度：** $d \to 4d$ 的 He 层（$\text{Var} = 2/d$）把均方翻倍为 $2m_k$，ReLU 再把它减回 $m_k$。
2. **输出投影缩放 $g^2$：** $4d \to d$ 的投影（$\text{Var} = g^2/(4d)$）给出主体均方 $g^2 m_k$。
3. **不相关的跳连与主体相加：** $\mathbb{E}[\mathbf{x}_k^\top f_k(\mathbf{x}_k)] = 0 \implies m_N = (1 + g^2)^N m_0$。
:::

::: {.col .fig}
@fig:ch05-bg-res-variance-derivation
:::
:::
:::

::: {.slide title="深度为 N 的残差堆叠的三种增益调度"}
[控制跨深度的复合]{.kicker}

::: {.cols .vc}
::: {.col}
- **未缩放（$g = 1$）：** 每块方差翻倍（$m_N = 2^N m_0$），$N = 32$ 时激活 std 爆炸 $2^{16} = 65{,}536\times$。
- **随深度缩放（$g = 1/\sqrt{N}$，GPT-2）：** 每块把方差乘 $1 + 1/N$，封住 $m_N \le e\,m_0$（$\text{std} \le \sqrt{e} \approx 1.65\times$）。
- **零初始化（$g = 0$，Fixup）：** 每个残差块从精确的恒等映射起步（$m_N = m_0$，$\text{std} = 1.00\times$）。
:::

::: {.col .fig .big}
@fig:ch05-bg-three-gain-schedules
:::
:::
:::

::: {.slide title="为什么 1/√N 缩放对任意深度都把增长封在 √e"}
[GPT-2 残差缩放法则]{.kicker}

::: {.cols .vc}
::: {.col}
$$m_N = \left(1 + \frac{1}{N}\right)^N m_0 \le e \, m_0 \approx 2.718 \, m_0$$

- **与深度无关的界：** 由于 $(1 + 1/N)^N \nearrow e$，激活标准差永不超过输入尺度的 $\sqrt{e} \approx 1.65\times$——无论模型有 8、32 还是 1,000 个块。
- **实践中的使用：** GPT-2 把每条残差分支输出投影的初始标准差缩小 $1/\sqrt{N}$。
:::

::: {.col .fig}
@fig:ch05-bg-gpt2-sqrt-n-bound
:::
:::
:::

::: {.slide title="为什么清零输出投影能避开对称性陷阱"}
[零输出投影（g = 0）]{.kicker}

::: {.cols .vc}
::: {.col}
- **第 0 步（恒等网络）：** 只清零输出投影（$\mathbf{W}_{\text{out}} = \mathbf{0}$）使 $f_k(\mathbf{x}_k) = \mathbf{0}$，故 $\mathbf{x}_{k+1} = \mathbf{x}_k$，方差保持单位。
- **第 1 步反向传播（打破零）：** 由于扩展层（$d \to 4d$）持有随机的 He 权重，其 ReLU 后激活 $\mathbf{h}_k$ 非零且互不相同。
- **立即苏醒：** $\nabla_{\mathbf{W}_{\text{out}}} L = (\nabla_{\mathbf{x}_{k+1}} L)\mathbf{h}_k^\top \neq \mathbf{0}$ 在第 1 步更新 $\mathbf{W}_{\text{out}}$，从第 2 步起梯度自由流入主体。
:::

::: {.col .fig .big}
@fig:ch05-bg-zero-out-proj-wakeup
:::
:::
:::

::: {.slide title="带可配置输出增益的 WideResidualBlock"}
[实验设置]{.kicker}

我们在 $d \to 4d \to d$ 的残差块（`WideResidualBlock`，宽 $d = 64$）上检验全部三种调度：扩展层用 He 初始化（$g = \sqrt{2}$），输出投影用 `out_gain`：

@init-watching-the-variance-compound-1
:::

::: {.slide title="测量跨深度的激活标准差"}
[前向传播诊断]{.kicker}

`std_across_depth` 堆叠 `num_blocks` 个宽 $d = 64$ 的块，喂入 256 个 $\mathcal{N}(0, 1)$ 向量的小批量，并记录每个块之后的经验标准差：

@init-watching-the-variance-compound-2
:::

::: {.slide title="跨 32 个残差块的实证验证"}
[理论与实践相遇]{.kicker}

在 $N \in \{2, 8, 32\}$ 个块上测量 $g = 1$、$1/\sqrt{N}$ 与 $0$，确认 $(1+g^2)^N$：

@!init-watching-the-variance-compound-3

- **始终跑一个第 0 步前向检查：** 让一个单位方差的批次穿过新架构，几毫秒内即可抓住方差爆炸。
:::

::: {.slide title="概念自查：初始化与残差缩放"}
[概念自查]{.kicker}

算出以下三种初始化场景的方差乘子：

1. 一个 10 层 ReLU MLP（$256 \to 256$，无偏置）使用 $\mathcal{U}(-1/\sqrt{n_{\text{in}}}, 1/\sqrt{n_{\text{in}}})$ 初始化器。每层把激活均方乘多少？10 层后怎样？
2. 某初始化器从 $\mathcal{N}(0, \sigma^2)$ 抽取、在 $\pm 2\sigma$ 截断（std 缩为 $0.88$）、再重缩放使最终 std 为 $\sigma = 0.02$。重缩放后 $|w|$ 的最大可能值是多少？
3. 要让 $N = 100$ 个残差块后的均方保持在输入均方的 $3\times$ 以内，输出投影增益 $g$ 最大是多少？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **每层 $\frac{1}{6}$（10 层后 $6^{-10} \approx 1.7 \times 10^{-8}$）：** $\text{Var}(w) = \frac{1}{3 n_{\text{in}}}$ 把方差缩为 $\frac{1}{3}$，ReLU 再减半为 $\frac{1}{6}$。
2. **$|w|_{\max} = \frac{2\sigma}{0.88} \approx 2.27\sigma = 0.0455$：** 重缩放把 $\pm 0.04$ 的截断点除以 $0.88$。
3. **$g \le \sqrt{3^{1/100} - 1} \approx \sqrt{\ln(3)/100} \approx 0.105$**（接近 $1/\sqrt{100} = 0.10$，后者给出 $1.01^{100} \approx 2.70$）。
:::
:::

::: {.slide title="小结：参数初始化"}
[要点]{.kicker}

::: {.cols .vc}
::: {.col}
- **单层与整树初始化：** 在模块树上施加 $\sigma = g/\sqrt{n_{\text{in}}}$（ReLU 取 $g = \sqrt{2}$）防止深层信号衰减；截断正态裁掉 $>2\sigma$ 的离群值。
- **残差方差复合：** $m_{k+1} = (1 + g^2)m_k \implies m_N = (1 + g^2)^N m_0$，$g = 1$ 时以 $2^N$ 爆炸。
- **残差分支缩放：** 把输出投影增益设为 $g = 1/\sqrt{N}$ 把 std 增长封在 $\sqrt{e} \approx 1.65\times$；$g = 0$ 则从精确的恒等映射起步。
:::

::: {.col .fig .big}
@fig:ch05-bg-init-summary
:::
:::
:::
