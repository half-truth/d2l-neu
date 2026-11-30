```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 数值格式
:label:`sec_numerics`

到目前为止，我们模型中的每个张量都用 32 位浮点（fp32），从未质疑神经网络是否真的需要这么多位。把位宽砍半，内存与吞吐立即受益：贯穿本章的 80 亿参数模型，其权重 32 位精度要 32 GB，16 位只要 16 GB，而且现代 GPU 执行 16 位矩阵乘法至少比 32 位快一倍。我们能否用 16 位训练，还复原出同样的模型？

天真地做不行。16 位格式明显更粗糙，打开了两种静默失效模式的门，它们不报任何运行时错误。fp16 里 $300^2$ 已经溢出为 `inf`，让训练被 `inf` 与 NaN 值淹没。bf16 里给权重 1 加 $0.001$ 又舍回 1，学习在梯度看似健康的情况下静默停滞。

本节展示如何可靠地用 16 位训练、同时避开这两个陷阱。每个张量携带一个 *dtype*（其数值格式），每种格式在*动态范围*（可表示的数能多大或多小）与*精度*（相邻数分得多细）之间权衡。*混合精度训练*保留权重的 fp32 主副本，让微小的梯度更新忠实地累积，同时把昂贵的矩阵乘法与激活存储放到 16 位，并用 fp16 时配合*损失缩放*，防止小梯度下溢为零。:numref:`sec_parameters` 数的是每参数的字节，这里我们控制的是每数字节的字节数。第二个小节（dtype 提升与模型转换）是可快速浏览的实用参考材料。所有例子在 CPU 或 GPU 上运行；真正的 16 位加速需要 GPU 矩阵单元，我们在 :numref:`sec_use_gpu` 中测量。

```{.python .input #numerics-numerics-dtypes-and-mixed-precision}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #numerics-numerics-dtypes-and-mixed-precision}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #numerics-numerics-dtypes-and-mixed-precision}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #numerics-numerics-dtypes-and-mixed-precision}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #numerics-numerical-formats-1}
%%tab mxnet, pytorch
import random
```

```{.python .input #numerics-numerical-formats-1}
%%tab tensorflow
import ml_dtypes
import random
```

## 浮点格式

### 范围与精度

在两种 16 位格式里对 300 平方，就能看到低精度咬人的两种不同方式（在神经网络内部 300 并不稀奇——未归一化的 logits 或中间的方差和很容易达到这个量级）：

```{.python .input #numerics-the-dtype-zoo-1}
%%tab mxnet
x = mnp.array(300.0)
x.astype('float16')**2
```

```{.python .input #numerics-the-dtype-zoo-1}
%%tab pytorch
x = torch.tensor(300.0)
x.to(torch.float16)**2, x.to(torch.bfloat16)**2
```

```{.python .input #numerics-the-dtype-zoo-1}
%%tab tensorflow
x = tf.constant(300.0)
tf.cast(x, tf.float16)**2, tf.cast(x, tf.bfloat16)**2
```

```{.python .input #numerics-the-dtype-zoo-1}
%%tab jax
x = jnp.array(300.0)
x.astype(jnp.float16)**2, x.astype(jnp.bfloat16)**2
```

:begin_tab:`mxnet`
MXNet 只部分支持 bf16、无法训练 bf16 权重，因此这里我们在 fp16 下工作、只对 300 在 fp16 中平方。在 bf16 中结果将是 90112。
:end_tab:

在 fp16（*半精度*）中，$300^2$ 直接溢出为 `inf`，因为其最大有限值只有 65504。在 bf16（*bfloat16*，脑浮点）中，结果保持有限（90112 而非 90000），却已在第三位有效数字上产生舍入误差。两种格式都装进 16 位，只是对位的划分不同。任何规格化浮点数存储一个符号位 $s$、一个指数 $e$、以及一个 $t$ 位尾数（编码区间 $[0, 1)$ 内的小数 $f$），表示为

$$x = (-1)^s \cdot 2^{e} \cdot (1 + f).$$

指数位决定动态范围（该格式能表示的最大与最小量级 $|x|$），尾数位决定相对精度：$1$ 与 $2$ 之间的相邻数相距 $2^{-t}$，$2^e$ 与 $2^{e+1}$ 之间相距 $2^{e-t}$，在各尺度上保持一致的相对间隔。我们使用的三种格式分配位的方式如下：

| 格式 | 符号 | 指数 | 尾数 |
|:-------|-----:|---------:|---------:|
| fp32   | 1    | 8        | 23       |
| bf16   | 1    | 8        | 7        |
| fp16   | 1    | 5        | 10       |

权衡一目了然。bf16 保留 fp32 的全部 8 个指数位、把尾数削到 7 位，以更粗的分辨率交付 fp32 的完整动态范围。fp16 反其道而行：保留 10 个尾数位、只留 5 个指数位——局部步长更细，范围却窄得多。上面的两个输出都可以手工复核：5 个指数位使 $e$ 覆盖 $[-14, 15]$，把 fp16 封顶在 $2^{15}(2 - 2^{-10}) = 65504$。7 个尾数位使 bf16 在 $2^{16}$ 与 $2^{17}$ 之间的取值间隔为 $2^9 = 512$，于是 90000 落在 $175 \cdot 512 = 89600$ 与 $176 \cdot 512 = 90112$ 之间，舍到更近的 90112。

:numref:`fig_bg_float-formats` 并排可视化了这些位预算（IEEE 浮点算术的更深入论述见 :numref:`sec_mdl-numerical-stability-conditioning`）。

![表中各格式的位布局，按符号位对齐，条越长位越多：bf16 保留 fp32 的 8 位指数，而 fp16 与 bf16 以相反方式划分同样的 16 位。](../img/bg-float-formats.svg)
:label:`fig_bg_float-formats`

我们可以用 `finfo` 查询每种格式的精确数值极限，聚焦三个字段：`max`（最大有限值）、`tiny`（最小的正*规格数*）、`eps`（紧邻 1 上方的间隔 $2^{-t}$）。低于 `tiny` 处指数触底，格式经等距的*次正规*数优雅退化到零：fp16 中它们是 $2^{-24}$ 的倍数，因此 $3 \times 10^{-5}$ 附近的值仍保留 9 个有效位，而 $10^{-7}$ 附近的值只剩 1 位。

```{.python .input #numerics-the-dtype-zoo-2}
%%tab mxnet
for dtype in ('float32', 'float16'):
    fi = mnp.finfo(dtype)
    print(f'{dtype:10} max {fi.max:10.3e}  tiny {fi.smallest_normal:9.3e}'
          f'  eps {fi.eps:8.3e}')
```

```{.python .input #numerics-the-dtype-zoo-2}
%%tab pytorch
for dtype in (torch.float32, torch.bfloat16, torch.float16):
    fi = torch.finfo(dtype)
    print(f'{str(dtype):15} max {fi.max:10.3e}  tiny {fi.tiny:9.3e}'
          f'  eps {fi.eps:8.3e}')
```

```{.python .input #numerics-the-dtype-zoo-2}
%%tab tensorflow
for dtype in (tf.float32, tf.bfloat16, tf.float16):
    fi = ml_dtypes.finfo(dtype.as_numpy_dtype)
    print(f'{dtype.name:10} max {float(fi.max):10.3e}'
          f'  tiny {float(fi.tiny):9.3e}  eps {float(fi.eps):8.3e}')
```

```{.python .input #numerics-the-dtype-zoo-2}
%%tab jax
for dtype in (jnp.float32, jnp.bfloat16, jnp.float16):
    fi = jnp.finfo(dtype)
    print(f'{fi.dtype.name:10} max {float(fi.max):10.3e}'
          f'  tiny {float(fi.tiny):9.3e}  eps {float(fi.eps):8.3e}')
```

:begin_tab:`mxnet`
`mnp.finfo` 把最小规格数称为 `smallest_normal` 而非 `tiny`。单元格未列出的 bf16，三个数分别是 `max` $3.39 \times 10^{38}$、`tiny` $1.18 \times 10^{-38}$、`eps` $2^{-7} \approx 0.0078$。
:end_tab:

:begin_tab:`tensorflow`
TensorFlow 自己没有 bf16 的 `finfo`。这些数来自 `ml_dtypes`——定义 TensorFlow 所用 bf16 类型的小包。
:end_tab:

由于 bf16 与 fp32 共享 8 位指数，它的 `tiny` 与 fp32 相同、`max` 接近 fp32，而其 $0.0078$ 的 `eps` 给出两到三位十进制精度。fp16 能分辨三到四位十进制数字，但超过 65504 就溢出、低于 $6.1 \times 10^{-5}$ 落入次正规、且无法表示任何低于 $2^{-24} \approx 6.0 \times 10^{-8}$ 的正值。哪种短缺对深度学习伤害更大？激活与梯度的量级动辄横跨多个数量级；范围耗尽会把数字灾难性地变成 `inf` 或零，而稍粗的精度只引入轻微的舍入噪声。这就是 bf16 成为现代硬件上默认 16 位训练格式、fp16 主要留给旧 GPU 与推理的原因。

### 小更新的舍入

bf16 的粗糙间隔*确实*伤害的是参数更新。一步梯度下降把权重移动 $\eta g$，往往只占权重量级的 $10^{-3}$ 或更少。在就近舍入下，任何小于局部间隔一半的步都会完全消失。下面在每个格式中给权重 1 加 $10^{-3}$ 与 $10^{-4}$：

```{.python .input #numerics-rounding-of-small-updates}
%%tab mxnet
w = mnp.array(1.0)
for dtype in ('float32', 'float16'):
    print(f'{dtype:8}: {float(w.astype(dtype) + 1e-3):.7f}, '
          f'{float(w.astype(dtype) + 1e-4):.7f}')
```

```{.python .input #numerics-rounding-of-small-updates}
%%tab pytorch
w = torch.tensor(1.0)
for dtype in (torch.float32, torch.bfloat16, torch.float16):
    print(f'{str(dtype):14}: {float(w.to(dtype) + 1e-3):.7f}, '
          f'{float(w.to(dtype) + 1e-4):.7f}')
```

```{.python .input #numerics-rounding-of-small-updates}
%%tab tensorflow
w = tf.constant(1.0)
for dtype in (tf.float32, tf.bfloat16, tf.float16):
    print(f'{dtype.name:8}: {float(tf.cast(w, dtype) + 1e-3):.7f}, '
          f'{float(tf.cast(w, dtype) + 1e-4):.7f}')
```

```{.python .input #numerics-rounding-of-small-updates}
%%tab jax
w = jnp.array(1.0)
for dtype in (jnp.float32, jnp.bfloat16, jnp.float16):
    print(f'{jnp.dtype(dtype).name:8}: {float(w.astype(dtype) + 1e-3):.7f}, '
          f'{float(w.astype(dtype) + 1e-4):.7f}')
```

:begin_tab:`mxnet`
单元格未列出的 bf16，两个和都等于 `1.0000000`。
:end_tab:

fp32 中两个增量都干净地生效。bf16（1 附近的间隔为 $2^{-7} \approx 0.0078$）中两个都舍回 1，权重完全冻结。fp16（间隔 $2^{-10} \approx 0.00098$）中 $10^{-3}$ 的步存活（舍到一个格点），$10^{-4}$ 消失。:numref:`fig_bg_update-swamping` 把两张网格画到同一尺度：只有把权重带离超过半个格距的更新才会生效。因此直接用 16 位存储权重，即便每个梯度都准确，也会让优化停滞——这正是训练要把主权重保持在 fp32 的原因。

![权重 1 附近的 bf16 网格（上）与 fp16 网格（下），画到同一尺度。阴影区间是舍回 1 的取值：向两侧各延伸半个格距，且 1 下方的间隔是 1 上方的一半。bf16 中更新 $1 + 10^{-3}$ 落在区间内而丢失；fp16 中它落在区间外、舍到下一个格点 $1 + 2^{-10}$。](../img/bg-update-swamping.svg)
:label:`fig_bg_update-swamping`

## Dtype 提升与模型转换

### 提升

表达式混合不匹配的操作数时会得到什么 dtype？我们测试 fp16 张量分别加 fp32 张量、Python 浮点数与整数张量：

```{.python .input #numerics-dtype-rules-promotion-parameters-and-casts-1}
%%tab mxnet
x16 = mnp.ones(3, dtype='float16')
x32 = mnp.ones(3, dtype='float32')
((x16 + x32).dtype, (x16 + 1.0).dtype,
 mnp.result_type(x16, mnp.ones(3, dtype='int32')))
```

```{.python .input #numerics-dtype-rules-promotion-parameters-and-casts-1}
%%tab pytorch
x16 = torch.ones(3, dtype=torch.float16)
x32 = torch.ones(3, dtype=torch.float32)
(x16 + x32).dtype, (x16 + 1.0).dtype, (x16 + torch.arange(3)).dtype
```

```{.python .input #numerics-dtype-rules-promotion-parameters-and-casts-1}
%%tab tensorflow
x16 = tf.ones(3, dtype=tf.float16)
x32 = tf.ones(3, dtype=tf.float32)
try:
    x16 + x32
except tf.errors.InvalidArgumentError as e:
    print(e.message.split(' but ')[0])
(x16 + 1.0).dtype
```

```{.python .input #numerics-dtype-rules-promotion-parameters-and-casts-1}
%%tab jax
x16 = jnp.ones(3, dtype=jnp.float16)
x32 = jnp.ones(3, dtype=jnp.float32)
(x16 + x32).dtype, (x16 + 1.0).dtype, (x16 + jnp.arange(3)).dtype
```

:begin_tab:`mxnet, pytorch, jax`
混合两个浮点张量会提升到更宽的格式（fp16 + bf16 提升为 fp32），因此一个走漏的 fp32 张量会把整段下游的 16 位计算静默提升为 fp32。Python 浮点字面量与整数张量不会提升浮点张量。
:end_tab:

:begin_tab:`tensorflow`
TensorFlow 从不跨张量 dtype 提升：混合 fp16 与 fp32 会抛出 `InvalidArgumentError`，除非用 `tf.cast` 显式转换。
:end_tab:

### 转换整个模型

参数不过是张量，我们可以把整个模型转换到 16 位。本节通篇使用 :numref:`sec_mlp-implementation` 的 Fashion-MNIST MLP：784 输入、256 单元 ReLU 隐藏层、10 输出，权重 $\mathcal{N}(0, 0.01^2)$、偏置为零（203,530 个参数，fp32 下占 814,120 字节）。

```{.python .input #numerics-dtype-rules-promotion-parameters-and-casts-2}
%%tab mxnet
def mlp():
    net = nn.Sequential()
    net.add(nn.Dense(256, activation='relu', in_units=784),
            nn.Dense(10, in_units=256))
    net.initialize(init.Normal(sigma=0.01))
    return net

def param_bytes(net):
    return sum(p.data().size * p.data().dtype.itemsize
               for p in net.collect_params().values())

net = mlp()
param_bytes(net)
```

```{.python .input #numerics-dtype-rules-promotion-parameters-and-casts-2}
%%tab pytorch
def mlp():
    net = nn.Sequential(nn.Flatten(), nn.Linear(784, 256), nn.ReLU(),
                        nn.Linear(256, 10))
    for layer in net[1], net[3]:
        nn.init.normal_(layer.weight, std=0.01)
        nn.init.zeros_(layer.bias)
    return net

def param_bytes(net):
    return sum(p.numel() * p.element_size() for p in net.parameters())

net = mlp()
param_bytes(net)
```

```{.python .input #numerics-dtype-rules-promotion-parameters-and-casts-2}
%%tab tensorflow
def mlp(dtype=None):
    normal = tf.keras.initializers.RandomNormal  # one instance per layer
    return tf.keras.Sequential([
        tf.keras.layers.Flatten(dtype=dtype),
        tf.keras.layers.Dense(256, activation='relu', dtype=dtype,
                              kernel_initializer=normal(stddev=0.01)),
        tf.keras.layers.Dense(10, dtype=dtype,
                              kernel_initializer=normal(stddev=0.01))])

def param_bytes(net):
    return sum(w.shape.num_elements() * tf.as_dtype(w.dtype).size
               for w in net.weights)

net = mlp()
net(tf.zeros((1, 28, 28, 1)))  # The first call creates the weights
param_bytes(net)
```

```{.python .input #numerics-dtype-rules-promotion-parameters-and-casts-2}
%%tab jax
def mlp(rngs, dtype=None):
    normal = nnx.initializers.normal(0.01)
    return nnx.Sequential(
        lambda x: x.reshape((x.shape[0], -1)),
        nnx.Linear(784, 256, kernel_init=normal, dtype=dtype, rngs=rngs),
        nnx.relu,
        nnx.Linear(256, 10, kernel_init=normal, dtype=dtype, rngs=rngs))

def param_bytes(model):
    return sum(p.size * p.dtype.itemsize
               for _, p in nnx.state(model, nnx.Param).flat_state())

net = mlp(nnx.Rngs(d2l.get_key()))
param_bytes(net)
```

:begin_tab:`mxnet`
`net.cast('float16')` 转换块树中的全部参数；输入须一并转换以匹配。
:end_tab:

:begin_tab:`pytorch`
`net.to(dtype)`（或 `net.bfloat16()`）转换全部参数与缓冲；层会拒绝 dtype 与其权重不匹配的输入。
:end_tab:

:begin_tab:`tensorflow`
构造时传 `dtype='bfloat16'` 会同时设置每个 Keras 层的 `variable_dtype` 与 `compute_dtype`，并在调用时自动转换输入。
:end_tab:

:begin_tab:`jax`
Flax NNX 层把存储（`param_dtype`，默认 fp32）与计算（`dtype`）分开。对 `nnx.Param` 映射 `.astype(jnp.bfloat16)` 即转换存储的权重。
:end_tab:
```{.python .input #numerics-dtype-rules-promotion-parameters-and-casts-3}
%%tab mxnet
net.cast('float16')
X = mnp.random.normal(size=(8, 1, 28, 28))
print(net(X.astype('float16')).dtype, param_bytes(net))
```

```{.python .input #numerics-dtype-rules-promotion-parameters-and-casts-3}
%%tab pytorch
net = net.bfloat16()
X = torch.randn(8, 1, 28, 28)
try:
    net(X)
except RuntimeError as e:
    print(e)
print(net(X.bfloat16()).dtype, param_bytes(net))
```

```{.python .input #numerics-dtype-rules-promotion-parameters-and-casts-3}
%%tab tensorflow
net16 = mlp(dtype='bfloat16')
X = tf.random.normal((8, 28, 28, 1))
print(net16(X).dtype, param_bytes(net16))
```

```{.python .input #numerics-dtype-rules-promotion-parameters-and-casts-3}
%%tab jax
def cast(model, dtype):
    """Return the model with its parameters stored in dtype."""
    graph, params = nnx.split(model, nnx.Param)
    return nnx.merge(graph, jax.tree.map(lambda p: p.astype(dtype), params))

net16 = cast(net, jnp.bfloat16)
X = jax.random.normal(d2l.get_key(), (8, 28, 28, 1))
print(net16(X).dtype, param_bytes(net16))
print(net16(X.astype(jnp.bfloat16)).dtype)
```

转换立即把参数内存砍半，不过各框架对 16 位模型是自动转换 fp32 输入还是拒绝 dtype 不匹配有所不同。

对*推理*而言，把训练好的模型转换到 16 位立即使权重足迹减半（前提是验证任务准确率保持得住）。而对*训练*而言，纯 16 位权重会径直撞上我们刚看到的小更新舍入陷阱，下文将实证确认这一点。

## 混合精度训练

### 主权重与 16 位计算

我们似乎陷入两难：可靠的权重更新要求 32 位存储，而硬件加速却在 16 位算术里。*混合精度训练* :cite:`Micikevicius.Narang.Alben.ea.2018` 把参数存储与计算解耦来化解这一矛盾：保留 fp32 的*主权重*（master weights），让每个小更新干净地累积；把它们转到 16 位去做前向与反向传播中计算密集的矩阵乘法与激活；并让损失等敏感的归约留在 fp32。:numref:`fig_bg_amp-loop` 总结了一个训练步。

![混合精度训练的一步：fp32 主权重转换成 bf16 做前向传播，产生 bf16 激活；损失以 fp32 计算；反向传播产生梯度，优化器把它们施加到 fp32 主权重上。使用 fp16 时，损失在反向传播前还要放大，梯度在更新前再缩回。](../img/bg-amp-loop.svg)
:label:`fig_bg_amp-loop`

:begin_tab:`mxnet`
我们把网络转到 fp16（`net.cast('float16')`），并给优化器传 `multi_precision=True`，使其在内部维护 fp32 主权重。
:end_tab:

:begin_tab:`pytorch`
`torch.autocast` 让参数留在 fp32，自动把合适的运算（矩阵乘法、卷积）转到 16 位，同时把归约与损失保持在 fp32。
:end_tab:

:begin_tab:`tensorflow`
在 `'mixed_bfloat16'` 全局策略下构造模型，给每层 fp32 的 `variable_dtype` 与 bf16 的 `compute_dtype`。
:end_tab:

:begin_tab:`jax`
以 `dtype=jnp.bfloat16` 构造 NNX 层（`param_dtype` 保持 fp32 默认），以 fp32 存储主权重、以 bf16 计算前向传播。
:end_tab:
```{.python .input #numerics-mixed-precision-training-1}
%%tab mxnet
net = mlp()
net.cast('float16')
trainer = gluon.Trainer(net.collect_params(), 'sgd',
                        {'learning_rate': 0.1, 'multi_precision': True})
loss = gluon.loss.SoftmaxCrossEntropyLoss()
with autograd.record():
    l = loss(net(X.astype('float16')), mnp.zeros(8)).mean()
l.backward()
trainer.step(1)
master = trainer._updaters[0].states[0][0]  # The fp32 master copy
net[0].weight.data().dtype, master.dtype
```

```{.python .input #numerics-mixed-precision-training-1}
%%tab pytorch
net = mlp()
with torch.autocast('cpu', dtype=torch.bfloat16):
    Y = net(X)
Y.dtype, net[1].weight.dtype
```

```{.python .input #numerics-mixed-precision-training-1}
%%tab tensorflow
tf.keras.mixed_precision.set_global_policy('mixed_bfloat16')
net = mlp()
tf.keras.mixed_precision.set_global_policy('float32')
Y = net(X)
Y.dtype, net.layers[1].kernel.dtype
```

```{.python .input #numerics-mixed-precision-training-1}
%%tab jax
net = mlp(nnx.Rngs(d2l.get_key()), dtype=jnp.bfloat16)
net(X).dtype, jax.tree.leaves(nnx.state(net, nnx.Param))[0].dtype
```

### 以 fp32 与 16 位训练

16 位算术对优化的影响有多大？丢掉 fp32 主副本又会出什么问题？下面我们用普通 SGD 在 256 张图的 Fashion-MNIST 小批量上训练 MLP 三次：全 fp32、纯 bf16 权重（无 fp32 主副本）、以及混合精度。三次运行从完全相同的随机权重出发，按同样顺序消费完全相同的小批量。

注意学习率：我们取 $\eta = 0.01$（:numref:`sec_mlp-implementation` 所用的十分之一）并跑 1000 步（约四个 epoch）。我们的舍入分析解释了为什么 $\eta$ 影响如此剧烈：更新 $\eta g$ 一旦低于局部 bf16 格距的一半就会消失，所以学习率越小丢掉的更新越多。小学习率并非人为设定——每次真实训练在其学习率衰减后都会到达这一区域。训练开始前，我们先测量两种学习率下各丢失多少。

```{.python .input #numerics-mixed-precision-training-2}
%%tab mxnet
data = d2l.FashionMNIST(batch_size=256)
batches = list(gluon.data.DataLoader(data.train, batch_size=256,
                                     last_batch='discard'))  # One epoch
val_batch = next(iter(gluon.data.DataLoader(data.val, batch_size=1024)))
```

```{.python .input #numerics-mixed-precision-training-2}
%%tab pytorch
data = d2l.FashionMNIST(batch_size=256)
batches = list(torch.utils.data.DataLoader(data.train, batch_size=256,
                                           drop_last=True))  # One epoch
val_batch = next(iter(torch.utils.data.DataLoader(data.val, batch_size=1024)))
```

```{.python .input #numerics-mixed-precision-training-2}
%%tab tensorflow
data = d2l.FashionMNIST(batch_size=256)
images, labels = data.train
batches = [(tf.constant(images[k:k+256, :, :, None], tf.float32) / 255,
            tf.constant(labels[k:k+256], tf.int32))
           for k in range(0, len(images) - 255, 256)]  # One epoch
val_images, val_labels = data.val
val_batch = (tf.constant(val_images[:1024, :, :, None], tf.float32) / 255,
             tf.constant(val_labels[:1024], tf.int32))
```

```{.python .input #numerics-mixed-precision-training-2}
%%tab jax
data = d2l.FashionMNIST(batch_size=256)
images, labels = data.train
batches = [(jnp.asarray(images[k:k+256], jnp.float32) / 255,
            jnp.asarray(labels[k:k+256], jnp.int32))
           for k in range(0, len(images) - 255, 256)]  # One epoch
val_images, val_labels = data.val
val_batch = (jnp.asarray(val_images[:1024, :, :, None], jnp.float32) / 255,
             jnp.asarray(val_labels[:1024], jnp.int32))
```

训练小批量与 1,024 张图的验证切片预载进内存后，`train` 以 $\eta = 0.01$ 跑 $1{,}000$ 步 SGD，返回逐步损失与最终验证准确率：

```{.python .input #numerics-mixed-precision-training-3}
%%tab mxnet
def bf16_round(w):
    """Round to the 8 significant bits of bf16, computed in NumPy."""
    m, e = np.frexp(w.asnumpy())  # w = m * 2**e with 1/2 <= |m| < 1
    return mnp.array(np.ldexp(np.round(m * 2**8) / 2**8, e))

def train(net, store=None, num_steps=1000):
    dtype = net[0].weight.data().dtype
    trainer = gluon.Trainer(net.collect_params(), 'sgd', {
        'learning_rate': 0.01, 'multi_precision': dtype == np.float16})
    loss = gluon.loss.SoftmaxCrossEntropyLoss()
    losses = []
    for step in range(num_steps):
        X, y = batches[step % len(batches)]
        with autograd.record():
            logits = net(X.astype(dtype)).astype('float32')
            l = loss(logits, y).mean()
        l.backward()
        trainer.step(1)
        if store:  # Round every updated weight to the storage format
            for p in net.collect_params().values():
                p.set_data(store(p.data()))
        losses.append(l)
    Xv, yv = val_batch
    accuracy = float((net(Xv.astype(dtype)).argmax(axis=1) == yv).mean())
    return [float(l) for l in losses], accuracy
```

```{.python .input #numerics-mixed-precision-training-3}
%%tab pytorch
def train(net, mixed=False, num_steps=1000):
    dtype = next(net.parameters()).dtype  # The inputs follow the weights
    optimizer = torch.optim.SGD(net.parameters(), lr=0.01)
    losses = []
    for step in range(num_steps):
        X, y = batches[step % len(batches)]
        with torch.autocast('cpu', dtype=torch.bfloat16, enabled=mixed):
            loss = F.cross_entropy(net(X.to(dtype)).float(), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.detach())
    Xv, yv = val_batch
    with torch.no_grad():
        accuracy = (net(Xv.to(dtype)).argmax(1) == yv).float().mean().item()
    return torch.stack(losses).tolist(), accuracy
```

```{.python .input #numerics-mixed-precision-training-3}
%%tab tensorflow
def train(net, num_steps=1000):
    optimizer = tf.keras.optimizers.SGD(learning_rate=0.01)
    losses = []
    for step in range(num_steps):
        X, y = batches[step % len(batches)]
        with tf.GradientTape() as tape:
            logits = tf.cast(net(X), tf.float32)
            loss = tf.reduce_mean(
                tf.keras.losses.sparse_categorical_crossentropy(
                    y, logits, from_logits=True))
        grads = tape.gradient(loss, net.trainable_variables)
        optimizer.apply_gradients(zip(grads, net.trainable_variables))
        losses.append(loss)
    Xv, yv = val_batch
    y_hat = tf.argmax(net(Xv), axis=1, output_type=yv.dtype)
    accuracy = float(tf.reduce_mean(tf.cast(y_hat == yv, tf.float32)))
    return [float(l) for l in losses], accuracy
```

```{.python .input #numerics-mixed-precision-training-3}
%%tab jax
@nnx.jit
def train_step(model, optimizer, X, y):
    def loss_fn(model):
        logits = model(X).astype(jnp.float32)
        return optax.softmax_cross_entropy_with_integer_labels(
            logits, y).mean()
    loss, grads = nnx.value_and_grad(loss_fn)(model)
    optimizer.update(model, grads)
    return loss

def train(net, num_steps=1000):
    optimizer = nnx.Optimizer(net, optax.sgd(0.01), wrt=nnx.Param)
    losses = [train_step(net, optimizer, *batches[step % len(batches)])
              for step in range(num_steps)]
    Xv, yv = val_batch
    accuracy = float((net(Xv).argmax(1) == yv).mean())
    return [float(l) for l in losses], accuracy
```

`train` 里有一个与精度无关的好习惯：整个循环期间把每步损失张量留在设备上，最后一次性转成 Python 浮点数，避免每步都发生 CPU–GPU 同步停顿（:numref:`sec_use_gpu`）。

:begin_tab:`mxnet`
由于 MXNet 无法直接训练 bf16 权重，`bf16_round` 在每步之后把 fp32 权重舍到 bf16 的 7 位尾数，而混合精度运行用 fp16 加 `multi_precision=True`。
:end_tab:

训练之前，先在第一个小批量上验证舍入论证。初始化时非零的第一层更新 $\eta g$ 中，bf16 存储在 $\eta = 0.01$ 与 $\eta = 0.1$ 下各会舍掉多大比例？丢失的更新又占全部更新量级的多少？

```{.python .input #numerics-training-in-fp32-and-in-16-bits-1}
%%tab mxnet
net = mlp()
X, y = batches[0]
with autograd.record():
    l = gluon.loss.SoftmaxCrossEntropyLoss()(net(X), y).mean()
l.backward()
w, g = net[0].weight.data(), net[0].weight.grad()
w16, moved = bf16_round(w), g != 0  # Count only the nonzero updates
for lr in (0.01, 0.1):
    lost = (bf16_round(w16 - lr * g) == w16) & moved
    share = float(lost.sum() / moved.sum())
    mass = float(mnp.abs(g[lost]).sum() / mnp.abs(g).sum())
    print(f'lr {lr}: {share:.0%} of updates rounded away, '
          f'{mass:.0%} of the update mass')
```

```{.python .input #numerics-training-in-fp32-and-in-16-bits-1}
%%tab pytorch
net = mlp()
X, y = batches[0]
F.cross_entropy(net(X), y).backward()
w, g = net[1].weight.detach(), net[1].weight.grad
w16, moved = w.bfloat16(), g != 0  # Count only the nonzero updates
for lr in (0.01, 0.1):
    lost = ((w16.float() - lr * g).bfloat16() == w16) & moved
    share = lost.sum() / moved.sum()
    mass = g[lost].abs().sum() / g.abs().sum()
    print(f'lr {lr}: {share:.0%} of updates rounded away, '
          f'{mass:.0%} of the update mass')
```

```{.python .input #numerics-training-in-fp32-and-in-16-bits-1}
%%tab tensorflow
net = mlp()
X, y = batches[0]
with tf.GradientTape() as tape:
    loss = tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(
        y, net(X), from_logits=True))
g = tape.gradient(loss, net.layers[1].kernel)
w16 = tf.cast(net.layers[1].kernel, tf.bfloat16)
moved = g != 0  # Count only the nonzero updates
for lr in (0.01, 0.1):
    new = tf.cast(tf.cast(w16, tf.float32) - lr * g, tf.bfloat16)
    lost = (new == w16) & moved
    share = tf.reduce_sum(tf.cast(lost, tf.float32)) / tf.reduce_sum(
        tf.cast(moved, tf.float32))
    mass = tf.reduce_sum(tf.abs(g[lost])) / tf.reduce_sum(tf.abs(g))
    print(f'lr {lr}: {float(share):.0%} of updates rounded away, '
          f'{float(mass):.0%} of the update mass')
```

```{.python .input #numerics-training-in-fp32-and-in-16-bits-1}
%%tab jax
net = mlp(nnx.Rngs(d2l.get_key()))
X, y = batches[0]
def loss_fn(model):
    return optax.softmax_cross_entropy_with_integer_labels(
        model(X), y).mean()
g = nnx.grad(loss_fn)(net)['layers'][1]['kernel'][...]
w16 = net.layers[1].kernel[...].astype(jnp.bfloat16)
moved = g != 0  # Count only the nonzero updates
for lr in (0.01, 0.1):
    new = (w16.astype(jnp.float32) - lr * g).astype(jnp.bfloat16)
    lost = (new == w16) & moved
    share = float(lost.sum() / moved.sum())
    mass = float(jnp.abs(g[lost]).sum() / jnp.abs(g).sum())
    print(f'lr {lr}: {share:.0%} of updates rounded away, '
          f'{mass:.0%} of the update mass')
```

$\eta = 0.01$ 时约十分之九的更新被舍掉，它们携带约五分之四的总更新量级（打印输出中的“量级”）：大部分梯度步根本到不了权重。$\eta = 0.1$ 时仍有约一半更新丢失，但丢的是小的那些，只占约 15% 的量级——大部分步都能落地，失效要等学习率衰减后才会显形。现在以 $\eta = 0.01$ 训练全部三个变体。

```{.python .input #numerics-mixed-precision-training-4}
%%tab mxnet
def seeded_mlp(seed):
    npx.random.seed(seed)  # The same seed gives the same initial weights
    return mlp()

seed = random.randrange(2**31)  # One random draw, shared by all runs
loss32, acc32 = train(seeded_mlp(seed))
loss_bf16, acc_bf16 = train(seeded_mlp(seed), store=bf16_round)
net = seeded_mlp(seed)
net.cast('float16')
loss_mixed, acc_mixed = train(net)
print(f'validation accuracy: fp32 {acc32:.3f}, bf16 weights {acc_bf16:.3f}, '
      f'mixed {acc_mixed:.3f}')
d2l.plot(list(range(1, 1001)), [loss32, loss_bf16, loss_mixed], 'step',
         'loss', legend=['fp32', 'bf16 weights', 'mixed precision'])
```

```{.python .input #numerics-mixed-precision-training-4}
%%tab pytorch
def seeded_mlp(seed):
    torch.manual_seed(seed)  # The same seed gives the same initial weights
    return mlp()

seed = random.randrange(2**31)  # One random draw, shared by all runs
loss32, acc32 = train(seeded_mlp(seed))
loss_bf16, acc_bf16 = train(seeded_mlp(seed).bfloat16())
loss_mixed, acc_mixed = train(seeded_mlp(seed), mixed=True)
print(f'validation accuracy: fp32 {acc32:.3f}, bf16 weights {acc_bf16:.3f}, '
      f'mixed {acc_mixed:.3f}')
d2l.plot(list(range(1, 1001)), [loss32, loss_bf16, loss_mixed], 'step',
         'loss', legend=['fp32', 'bf16 weights', 'mixed precision'])
```

```{.python .input #numerics-mixed-precision-training-4}
%%tab tensorflow
def seeded_mlp(seed, policy):
    tf.keras.utils.set_random_seed(seed)  # The same initial weights
    tf.keras.mixed_precision.set_global_policy(policy)
    net = mlp()
    tf.keras.mixed_precision.set_global_policy('float32')
    return net

seed = random.randrange(2**31)  # One random draw, shared by all runs
loss32, acc32 = train(seeded_mlp(seed, 'float32'))
loss_bf16, acc_bf16 = train(seeded_mlp(seed, 'bfloat16'))
loss_mixed, acc_mixed = train(seeded_mlp(seed, 'mixed_bfloat16'))
print(f'validation accuracy: fp32 {acc32:.3f}, bf16 weights {acc_bf16:.3f}, '
      f'mixed {acc_mixed:.3f}')
d2l.plot(list(range(1, 1001)), [loss32, loss_bf16, loss_mixed], 'step',
         'loss', legend=['fp32', 'bf16 weights', 'mixed precision'])
```

```{.python .input #numerics-mixed-precision-training-4}
%%tab jax
key = d2l.get_key()  # One random key, shared by all runs
loss32, acc32 = train(mlp(nnx.Rngs(key)))
loss_bf16, acc_bf16 = train(cast(mlp(nnx.Rngs(key), jnp.bfloat16),
                                 jnp.bfloat16))
loss_mixed, acc_mixed = train(mlp(nnx.Rngs(key), jnp.bfloat16))
print(f'validation accuracy: fp32 {acc32:.3f}, bf16 weights {acc_bf16:.3f}, '
      f'mixed {acc_mixed:.3f}')
d2l.plot(list(range(1, 1001)), [loss32, loss_bf16, loss_mixed], 'step',
         'loss', legend=['fp32', 'bf16 weights', 'mixed precision'])
```

fp32 与混合精度的损失曲线几乎完全重叠，验证准确率相差约一个百分点以内。相比之下，纯 bf16 权重在头一百步内就落后：1000 步后其损失只降到约 1.15（对方为 0.85），验证准确率约 64%（对方约 68%）。正如标量实验所预测的，直接把权重存成 bf16 会舍掉大部分第一层更新，而混合精度把它们干净地施加到 fp32 主权重上。三次运行都没训练到收敛；重要的是在相同数据与步数上的同台对比。

关于混合精度能买到什么、买不到什么，注意两个要点。第一，在微小的 CPU MLP 上我们看不到挂钟时间加速；16 位加速来自专用 GPU 张量核心对大矩阵乘法的处理，我们在 :numref:`subsec_async_dispatch` 基准测试。第二，混合精度*不会*缩小 :numref:`sec_parameters` 的静态每参数内存下限，因为主权重与优化器动量仍是 fp32。开头那个 16 GB 的足迹适用于为*推理*而转换的 8B 模型；*训练*时混合精度节省的是激活内存（16 位激活减半）与矩阵乘法时间。

:begin_tab:`mxnet`
在 MXNet 中，上面的混合精度运行以 fp16 而非 bf16 计算，且未用损失缩放。下一小节测量 fp16 对该网络梯度的影响，并解释何时需要缩放。
:end_tab:

### fp16 的损失缩放
:label:`subsec_loss_scaling`

对 bf16，主权重补全了整个配方。对 fp16，其狭窄的指数范围在低端制造了第二个危险：小梯度*下溢*。低于 $2^{-14} \approx 6.1 \times 10^{-5}$ 的量级落入次正规并丢失有效位，低于最小次正规一半（约 $3 \times 10^{-8}$）的值直接舍为零。$10^{-8}$ 的梯度在 fp16 中消失，而乘以 $2^{16}$ 就把它安全地抬回规格范围：

```{.python .input #numerics-loss-scaling-for-fp16-1}
%%tab mxnet
g = mnp.array(1e-8)
g.astype('float16'), (g * 2**16).astype('float16')
```

```{.python .input #numerics-loss-scaling-for-fp16-1}
%%tab pytorch
g = torch.tensor(1e-8)
g.half(), (g * 2**16).half()
```

```{.python .input #numerics-loss-scaling-for-fp16-1}
%%tab tensorflow
g = tf.constant(1e-8)
tf.cast(g, tf.float16), tf.cast(g * 2**16, tf.float16)
```

```{.python .input #numerics-loss-scaling-for-fp16-1}
%%tab jax
g = jnp.array(1e-8)
g.astype(jnp.float16), (g * 2**16).astype(jnp.float16)
```

微小的梯度在实践中有多常见？下面我们在第一个小批量上计算 MLP 的第一层 fp32 梯度，测量非零条目落入 fp16 次正规或零区的比例——分别在未缩放与乘 $2^{16}$ 缩放下：

```{.python .input #numerics-loss-scaling-for-fp16-3}
%%tab mxnet
net = mlp()
X, y = batches[0]
with autograd.record():
    l = gluon.loss.SoftmaxCrossEntropyLoss()(net(X), y).mean()
l.backward()
g = net[0].weight.grad().reshape(-1)
g = g[g != 0]
for scale in (1, 2**16):
    print(f'scale {scale:5}: '
          f'{float((mnp.abs(g * scale) < 2**-14).mean()):.1%} subnormal, '
          f'{float(((g * scale).astype("float16") == 0).mean()):.2%} zero')
```

```{.python .input #numerics-loss-scaling-for-fp16-3}
%%tab pytorch
net = mlp()
X, y = batches[0]
F.cross_entropy(net(X), y).backward()
g = net[1].weight.grad.flatten()
g = g[g != 0]
for scale in (1, 2**16):
    print(f'scale {scale:5}: '
          f'{((g * scale).abs() < 2**-14).float().mean():.1%} subnormal, '
          f'{((g * scale).half() == 0).float().mean():.2%} zero')
```

```{.python .input #numerics-loss-scaling-for-fp16-3}
%%tab tensorflow
net = mlp()
X, y = batches[0]
with tf.GradientTape() as tape:
    loss = tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(
        y, net(X), from_logits=True))
g = tf.reshape(tape.gradient(loss, net.layers[1].kernel), -1)
g = g[g != 0]
for scale in (1, 2**16):
    subnormal = tf.reduce_mean(tf.cast(tf.abs(g * scale) < 2**-14, tf.float32))
    zero = tf.reduce_mean(tf.cast(tf.cast(g * scale, tf.float16) == 0,
                                  tf.float32))
    print(f'scale {scale:5}: {float(subnormal):.1%} subnormal, '
          f'{float(zero):.2%} zero')
```

```{.python .input #numerics-loss-scaling-for-fp16-3}
%%tab jax
net = mlp(nnx.Rngs(d2l.get_key()))
X, y = batches[0]
def loss_fn(model):
    return optax.softmax_cross_entropy_with_integer_labels(
        model(X), y).mean()
g = nnx.grad(loss_fn)(net)['layers'][1]['kernel'][...].reshape(-1)
g = g[g != 0]
for scale in (1, 2**16):
    print(f'scale {scale:5}: '
          f'{float((jnp.abs(g * scale) < 2**-14).mean()):.1%} subnormal, '
          f'{float(((g * scale).astype(jnp.float16) == 0).mean()):.2%} zero')
```

约三分之一的非零第一层梯度落在 fp16 的次正规区，约千分之二一路下溢为零。在这个小 MLP 上影响温和，因为消失的只是最微小的条目；事实上，很难造出一个 fp16 彻底失败、而损失缩放又能挽救的玩具模型。严重的下溢袭击的是大型深模型：损失对许多词元或像素取平均、梯度跨几十层逐级衰减。:citet:`Micikevicius.Narang.Alben.ea.2018` 发现，虽然几个 ImageNet 分类器在未缩放的 fp16 下训练得很好，一个目标检测器发散了，一个大型循环语言模型只有在启用损失缩放后才达到 fp32 的准确率。

把梯度乘以 $2^{16}$ 消除了每个次正规条目，同时仍远低于 fp16 的 65504 溢出上限。这正是*损失缩放*的本质：反向传播之前，把标量损失乘以一个大常数 $S$；由求导的线性性，反向传播期间每个中间梯度都上移 $S$ 倍；在优化器走步之前，再在 fp32 中把梯度除回 $S$——微小值在 fp32 中被忠实地表示。数学上的参数更新完全不变，而中间的 fp16 梯度避开了下溢区。

静态地选 $S$ 很脆弱：太小则梯度下溢，太大则大梯度溢出为 `inf`。*动态损失缩放*自动完成选择：从大 $S$ 出发，每步检查梯度，一旦出现 `inf` 或 NaN 就跳过优化器更新并把 $S$ 减半；连续多步干净之后，把 $S$ 翻倍以贴近 fp16 范围的上沿。:numref:`fig_bg_loss-scaling` 展示该循环的一步。

![动态损失缩放的一步。损失乘以 $S$，反向传播以 fp16 运行，梯度在 fp32 中除以 $S$。若全部有限，优化器走步，并在连续多步干净后把 $S$ 翻倍。若任一为 `inf` 或 NaN，跳过该步并把 $S$ 减半。](../img/bg-loss-scaling.svg)
:label:`fig_bg_loss-scaling`

:begin_tab:`mxnet`
Gluon 的 `Trainer` 不提供自动损失缩放器；若以 fp16 训练，需在反向传播前把损失乘 $S$、在优化器更新前把梯度除以 $S$。
:end_tab:

:begin_tab:`jax`
Optax 不提供自动损失缩放器（JAX 主要面向 TPU 与原生支持 bf16 的现代 GPU）；若以 fp16 训练，需在反向传播前把损失乘 $S$、在优化器更新前把梯度除以 $S$。
:end_tab:

:begin_tab:`pytorch`
`torch.amp.GradScaler` 与 fp16 `autocast` 配合，自动完成动态损失缩放：
:end_tab:

:begin_tab:`tensorflow`
`tf.keras.mixed_precision.LossScaleOptimizer` 包装一个优化器，在 `'mixed_float16'` 下缩放损失、检查并还原梯度：
:end_tab:
```{.python .input #numerics-loss-scaling-for-fp16-2}
%%tab pytorch
net = mlp()
optimizer = torch.optim.SGD(net.parameters(), lr=0.1)
scaler = torch.amp.GradScaler('cpu')
for X, y in batches[:20]:
    with torch.autocast('cpu', dtype=torch.float16):
        loss = F.cross_entropy(net(X), y)
    optimizer.zero_grad()
    scaler.scale(loss).backward()  # Gradients of S * loss
    scaler.step(optimizer)         # Divide by S, skip the step on inf/NaN
    scaler.update()                # Adjust S
print(f'loss {loss.item():.3f}, loss scale {scaler.get_scale():.0f}')
```

```{.python .input #numerics-loss-scaling-for-fp16-2}
%%tab tensorflow
tf.keras.mixed_precision.set_global_policy('mixed_float16')
net = mlp()
tf.keras.mixed_precision.set_global_policy('float32')
optimizer = tf.keras.mixed_precision.LossScaleOptimizer(
    tf.keras.optimizers.SGD(learning_rate=0.1))
for X, y in batches[:20]:
    with tf.GradientTape() as tape:
        loss = tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(
            y, tf.cast(net(X), tf.float32), from_logits=True))
        scaled_loss = optimizer.scale_loss(loss)  # S * loss
    grads = tape.gradient(scaled_loss, net.trainable_variables)
    # Divide by S, skip the step on inf/NaN, adjust S
    optimizer.apply_gradients(zip(grads, net.trainable_variables))
print(f'loss {float(loss):.3f}, '
      f'loss scale {float(optimizer.dynamic_scale):.0f}')
```

因此，在原生支持 bf16 的现代硬件（新式 GPU、TPU 与服务器 CPU）上，无需损失缩放的 bf16 混合精度是标准配方；带动态损失缩放的 fp16 在旧 GPU 上依然不可或缺。

最后一个硬件特性可以在完全不改变任何张量 dtype 的情况下加速 fp32 模型。自 NVIDIA Ampere 架构起，fp32 矩阵乘法可以在张量核心上以 *tf32* 模式运行：输入截断到 fp16 的 10 位尾数、同时保留 fp32 的 8 位指数，内积以完整 fp32 累积，在把严格 fp32 匹配到三到四位有效数字的同时带来可观加速。

:begin_tab:`mxnet`
MXNet 在支持的 GPU 上默认启用 tf32（可用 `NVIDIA_TF32_OVERRIDE=0` 控制）。
:end_tab:

:begin_tab:`tensorflow`
TensorFlow 在支持的 GPU 上默认启用 tf32（可用 `tf.config.experimental.enable_tensor_float_32_execution(False)` 控制）。
:end_tab:

:begin_tab:`jax`
JAX 在支持的 GPU 上默认启用 tf32（可用 `jax.default_matmul_precision('float32')` 控制）。
:end_tab:

:begin_tab:`pytorch`
PyTorch 默认严格 fp32 矩阵乘法；`torch.set_float32_matmul_precision('high')`（:numref:`sec_use_gpu`）启用 tf32。
:end_tab:
## 数值失效模式

三种具体的危险解释了 16 位代码中绝大多数数值 bug：上游溢出在下游以 NaN 显形、未平移的指数在最终的对数来得及收缩之前爆炸、以及长归约在各项低于累加器的舍入阈值后停止增长。

### 从溢出到 NaN

NaN 损失很少是根因：它通常是早前溢出为 `inf` 的余波，因为 `inf - inf`、`inf / inf` 这类不确定算术会产生 NaN：

```{.python .input #numerics-when-numerics-bite-1}
%%tab mxnet
s = mnp.array(60000., dtype='float16') * 2  # Overflows
s, s - s
```

```{.python .input #numerics-when-numerics-bite-1}
%%tab pytorch
s = torch.tensor(60000., dtype=torch.float16) * 2  # Overflows
s, s - s
```

```{.python .input #numerics-when-numerics-bite-1}
%%tab tensorflow
s = tf.constant(60000., dtype=tf.float16) * 2  # Overflows
s, s - s
```

```{.python .input #numerics-when-numerics-bite-1}
%%tab jax
s = jnp.array(60000., dtype=jnp.float16) * 2  # Overflows
s, s - s
```

这一初始溢出可能发生在离损失还有好几层的上游，而一旦某个参数更新带入 NaN，之后的每一步都被毒化。损失变成 NaN 时，先检查数值范围（是否有运算在 fp16 的 65504 上限附近运行？），再归咎于学习率或架构。

:begin_tab:`tensorflow`
调试时想在第一个产生 `inf` 或 NaN 的运算处立即中断，启用 `tf.debugging.enable_check_numerics()`。
:end_tab:

:begin_tab:`jax`
调试时想在第一个产生 `inf` 或 NaN 的运算处立即中断，启用 `jax.config.update('jax_debug_nans', True)`。
:end_tab:

### Log-Sum-Exp

softmax 交叉熵需要计算 $\log \sum_i \exp(x_i)$。即使最终答案很小，fp16 中按字面求值该表达式也会溢出：

```{.python .input #numerics-when-numerics-bite-2}
%%tab mxnet
x = mnp.array([12.0, 11.0, 10.0], dtype='float16')
m = x.max()
mnp.log(mnp.exp(x).sum()), m + mnp.log(mnp.exp(x - m).sum())
```

```{.python .input #numerics-when-numerics-bite-2}
%%tab pytorch
x = torch.tensor([12.0, 11.0, 10.0], dtype=torch.float16)
x.exp().sum().log(), torch.logsumexp(x, dim=0)
```

```{.python .input #numerics-when-numerics-bite-2}
%%tab tensorflow
x = tf.constant([12.0, 11.0, 10.0], dtype=tf.float16)
tf.math.log(tf.reduce_sum(tf.exp(x))), tf.math.reduce_logsumexp(x)
```

```{.python .input #numerics-when-numerics-bite-2}
%%tab jax
x = jnp.array([12.0, 11.0, 10.0], dtype=jnp.float16)
jnp.log(jnp.exp(x).sum()), jax.scipy.special.logsumexp(x)
```

真实答案不过 12.4，但中间量 $e^{12} \approx 163{,}000$ 轻易冲破 fp16 的 65504 上限。修法正是 :numref:`subsec_softmax-implementation-revisited` 引入的平移：先减去最大条目 $m = \max_i x_i$ 再求指数，之后再把它加回来，

$$\log \sum_i \exp(x_i) = m + \log \sum_i \exp(x_i - m).$$

右边的每个指数都非正，溢出不可能发生，最大的项恰为 $e^0 = 1$，防止下溢成 $\log 0$。实践中你几乎不必自己写这个平移：内建的 log-softmax 与交叉熵例程都自动应用它。

### fp32 累积

用 16 位累积的长和会静默停滞：一旦累计值变大，每个小的加数都低于局部格距的一半、舍为零。下面把 $2^{-10}$（fp16 中*精确*可表示）向 fp16 累加器与 fp32 累加器各加 4096 次：

```{.python .input #numerics-when-numerics-bite-3}
total16, total32 = np.float16(0), np.float32(0)
term = np.float16(2**-10)
for _ in range(4096):
    total16 += term  # fp16 accumulator
    total32 += term  # fp32 accumulator, same fp16 terms
total16, total32
```

精确总和是 4，fp32 累加器分毫不差地命中。fp16 累加器在 2048 步后冻结在 2：在 2 与 4 之间，相邻 fp16 值相距 $2^{-9}$，于是 $2 + 2^{-10}$ 恰落在中点，就近舍到偶永远把它拍回 2。批均值、epoch 损失总和、归一化层中的方差计算都共有这一危险——这正是混合精度策略把归约与归一化保持在 fp32 的原因，也是任何对 16 位张量的自定义归约都应以 fp32 累积的原因。

三种失效模式都回溯到同一个根：某个中间量超出了 16 位格式的范围或精度，即便最终答案绰绰有余。还要记住，混合精度与 tf32 按设计改变算术的最低位，因此它们永远不会与纯 fp32 逐位一致。运行何时*能够*逐位可复现、以及如何做到，是 :numref:`sec_repro` 的焦点。

## 小结

浮点格式在动态范围（指数位）与精度（尾数位）之间权衡：fp16 局部步长更细但范围窄（超过 65504 溢出、微小梯度下溢），bf16 保留 fp32 完整的 8 位指数而只有两到三位十进制精度。直接以 16 位存储权重会舍掉小的梯度更新、令训练停滞，因此混合精度训练保留 fp32 主权重、以 16 位做矩阵乘法与存储激活——在我们的 Fashion-MNIST MLP 上达到 fp32 的准确率，而纯 bf16 权重落后。用 fp16 时，动态损失缩放在反向传播期间把梯度抬出次正规/下溢区；bf16 则完全免去这一步。最后，用带平移的 log-sum-exp 运算与 fp32 累加器守卫长归约与归一化，防范低精度代码中溢出引发的 NaN。

## 练习

1. **混合精度的内存。** 以 fp32 用 Adam 训练时每参数存储 16 字节（:numref:`sec_parameters`）。假设 `train` 用 Adam 而非 SGD。
    1. 你框架的混合精度配方在步与步之间以什么 dtype 存储权重、梯度与 Adam 的滚动平均？混合精度会减少每参数的字节数吗？
    1. 把每个线性层的输入与 logits 计作存储的激活。对 `train` 的 MLP，把逐样本的数量换算成 fp32 与 `train` 所用 16 位格式下的字节数。批量多大时激活的节省等于该 MLP 的持久训练状态？

2. **溢出时的损失缩放。** 在动态损失缩放（:numref:`subsec_loss_scaling`）下，未缩放梯度含 `inf` 或 NaN 的一步会被跳过、缩放因子减半；连续 $N$ 步干净后翻倍。
    1. 被跳过的一步必须让 Adam 的滚动平均原封不动。解释：若该步改用非有限梯度更新它们会出什么问题；若把非有限条目换成零再更新又会出什么问题。
    1. 解释为什么缩放因子在一串干净步之后必须重新增长，而不是只收缩。
    1. 假设缩放因子超过某个固定阈值时每步都溢出、低于它则无一步溢出。缩放因子稳定后，被跳过的步占多大比例（$N$ 的函数）？若放弃固定阈值的假设，更大的 $N$ 代价是什么？ is halved. After $N$
   consecutive clean steps, the scale is doubled.
    1. A skipped step must leave Adam's running averages untouched. Explain
       what would go wrong if the step instead updated them with the
       non-finite gradient, and what would go wrong if it updated them with
       the non-finite entries replaced by zeros.
    1. Explain why the scale must grow again after a run of clean steps
       instead of only shrinking.
    1. Suppose that every step overflows when the scale is above a fixed
       threshold and that no step overflows below it. Once the scale has
       settled, what fraction of steps is skipped as a function of $N$?
       Without the assumption of a fixed threshold, what does a larger $N$
       cost?

3. [code] **fp16 中的归一化。** 混合精度配方让归一化层以 fp32 运行。为看清原因，考虑增益设为 1 的 RMSNorm（:numref:`sec_custom_layer` 以模块实现了它）。它把宽 $d$ 的输入行 $\mathbf{x}$ 按其均方根重缩放，

   $$\frac{\mathbf{x}}{\sqrt{\frac{1}{d} \sum_{i=1}^{d} x_i^2 + \epsilon}},$$

   其中小常数 $\epsilon$ 防止除以零。对一批 64 行、宽 $d = 1024$、条目标准差约 100 的输入，完全在 fp16 中计算它。
    1. 哪个中间量最先变成 `inf`？该层对受影响的行返回什么？
    1. 把平方视为精确值。输入标准差多大时，平方的均值超过 fp16 的最大值？标准差多大时，平方在 $d$ 个条目上的和超过它？

:begin_tab:`mxnet`
4. **e4m3fn 格式。** ● fp8 格式 `float8_e4m3fn` 有 1 个符号位、4 个指数位（偏置 7）与 3 个尾数位。推导它的 `tiny` 与 `eps`，并与 fp16、bf16 比较。解释名字 `e4m3fn`。同样位布局但遵循 IEEE 约定的格式会把全 1 指数保留给 `inf` 与 NaN。计算那种格式的最大有限值，并解释 `float8_e4m3fn` 如何把最大有限值做到 448。
:end_tab:

:begin_tab:`pytorch`
4. [code] **e4m3fn 格式。** ● 打印 `torch.finfo(torch.float8_e4m3fn)`，把它的 `max`、`tiny` 与 `eps` 与 fp16、bf16 比较。解释名字 `e4m3fn`。同样位布局但遵循 IEEE 约定的格式会把全 1 指数保留给 `inf` 与 NaN。计算那种格式的最大有限值，并解释 `e4m3fn` 如何把 `max` 做到 448。
:end_tab:

:begin_tab:`tensorflow`
4. [code] **e4m3fn 格式。** ● 打印 `ml_dtypes.finfo(ml_dtypes.float8_e4m3fn)`，把它的 `max`、`tiny` 与 `eps` 与 fp16、bf16 比较。解释名字 `e4m3fn`。同样位布局但遵循 IEEE 约定的格式会把全 1 指数保留给 `inf` 与 NaN。计算那种格式的最大有限值，并解释 `e4m3fn` 如何把 `max` 做到 448。
:end_tab:

:begin_tab:`jax`
4. [code] **e4m3fn 格式。** ● 打印 `jnp.finfo(jnp.float8_e4m3fn)`，把它的 `max`、`tiny` 与 `eps` 与 fp16、bf16 比较。解释名字 `e4m3fn`。同样位布局但遵循 IEEE 约定的格式会把全 1 指数保留给 `inf` 与 NaN。计算那种格式的最大有限值，并解释 `e4m3fn` 如何把 `max` 做到 448。
:end_tab:


[Discussions](https://d2l.discourse.group/t/36756)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §5.5]{.kicker}

数值精度与混合精度训练<br>**fp32 vs. bf16 vs. fp16 · 更新舍入 · fp32 主权重 · 动态损失缩放 · 数值危险**
:::
:::

::: {.slide title="16 位格式砍半内存，却带来两个危险"}
[低精度的权衡]{.kicker}

::: {.cols .vc}
::: {.col}
@numerics-the-dtype-zoo-1

- **`fp16` 的范围溢出：** $300.0$ 平方溢出为 `inf`（$\max = 65{,}504$）。
- **`bf16` 的精度舍入：** `bf16` 让 $300^2$ 保持有限（$90{,}112$），但 $1.0 + 10^{-3}$ 又舍回 $1.0$，直接的 16 位权重更新被冻结。
:::

::: {.col .fig}
@fig:ch05-bg-16bit-two-hazards
:::
:::
:::

::: {.slide title="浮点数的解剖：范围 vs. 精度"}
[指数位 vs. 尾数位]{.kicker}

::: {.cols .vc}
::: {.col}
$$x = (-1)^s \cdot 2^e \cdot (1 + f)$$

- **指数位决定动态范围：** 8 个指数位让 `fp32` 与 `bf16` 同享约 $10^{\pm 38}$ 的范围，而 5 个指数位把 `fp16` 封在 $65{,}504$。
- **尾数位（$t$）决定相对精度：** 在任何八度 $[2^e, 2^{e+1})$ 内，相邻数相距 $2^{e-t}$（$\text{eps} = 2^{-t}$）。
:::

::: {.col .fig}
@fig:ch05-bg-range-vs-precision
:::
:::
:::

::: {.slide title="fp32、bf16 与 fp16 的位布局对比"}
[相反的 16 位划分]{.kicker}

![](../img/bg-float-formats.svg){.nostretch width=84%}

- **`bf16` 截断 `fp32`：** 保留全部 8 个指数位，给 `bf16` 与 `fp32` 完全一致的动态范围，溢出与下溢几乎和 32 位训练一样罕见。
- **`fp16` 重尾数轻范围：** 10 个尾数位比 `bf16` 细 $8\times$，但 5 位指数在 $65{,}504$ 之上溢出、在 $6.1 \times 10^{-5}$ 之下落入次正规。
:::

::: {.slide title="用 finfo 查询机器极限"}
[精确的格式边界]{.kicker}

可以直接在代码里检视 `max`（最大有限值）、`tiny`（最小的正规格数）与 `eps`（$1.0$ 处的 $2^{-t}$ 间隔）：

@numerics-the-dtype-zoo-2

- **为什么深度学习中范围胜过精度：** 激活与梯度跨层横跨多个数量级；范围耗尽把值变成 `inf` 或 $0$，而更粗的尾数只增加轻微的量化噪声。
:::

::: {.slide title="为什么 16 位权重令训练停滞：小更新舍入"}
[参数更新被淹没的陷阱]{.kicker}

::: {.cols .vc}
::: {.col}
@numerics-rounding-of-small-updates

- **主权重法则：** 在 $w = 1.0$ 附近，`bf16` 在 1 上方的间隔是 $2^{-7} \approx 0.0078$（下方减半），任何低于 $0.0039$ 的增量（低于 $0.0020$ 的减量）都会弹回 $1.0$，除非在 `fp32` 中累积。
:::

::: {.col .fig}
@fig:ch05-bg-update-swamping
:::
:::
:::

::: {.slide title="混合操作数的 Dtype 提升规则" except="tensorflow"}
[混合操作数算术]{.kicker}

::: {.cols .vc}
::: {.col}
- 混合不同的浮点宽度会提升到更宽的格式（`fp16 + fp32 -> fp32`、`fp16 + bf16 -> fp32`），一个走漏的 `fp32` 缓冲就污染整段 16 位计算：

@numerics-dtype-rules-promotion-parameters-and-casts-1
:::

::: {.col .fig}
@fig:ch05-bg-dtype-promotion
:::
:::
:::

::: {.slide title="TensorFlow 中的显式 dtype 检查" only="tensorflow"}
[混合操作数算术]{.kicker}

::: {.cols .vc}
::: {.col}
- TensorFlow 拒绝隐式的跨 dtype 提升（`InvalidArgumentError`），要求显式 `tf.cast`：

@numerics-dtype-rules-promotion-parameters-and-casts-1
:::

::: {.col .fig}
@fig:ch05-bg-dtype-promotion@tensorflow
:::
:::
:::

::: {.slide title="把模型转换到 16 位使推理内存减半"}
[整模型 dtype 转换]{.kicker}

::: {.cols .vc}
::: {.col}
- 遍历状态树把参数转到 16 位，权重内存减半（`814,120 B -> 407,060 B`）。
:::

::: {.col .fig}
@fig:ch05-bg-model-cast-halving
:::
:::
:::

::: {.slide title="把每个参数转换到 16 位"}
[整模型 dtype 转换]{.kicker}

::: {.cols .vc}
::: {.col}
@-numerics-dtype-rules-promotion-parameters-and-casts-2
:::

::: {.col}
@numerics-dtype-rules-promotion-parameters-and-casts-3
:::
:::
:::

::: {.slide title="混合精度：fp32 主权重 + 16 位计算"}
[AMP 训练循环]{.kicker}

**混合精度训练**（Micikevicius 等, 2018）把计算精度与存储精度解耦：

![](../img/bg-amp-loop.svg){.nostretch width=82%}

1. **为计算而转换：** 把 `fp32` 主权重转成 `bf16`（或 `fp16`）用于前向与反向的矩阵乘法及激活存储。
2. **以 `fp32` 归约：** 损失函数、softmax 与层归一化都在 `fp32` 中计算。
3. **以 `fp32` 更新：** 梯度（及 Adam 的 `fp32` 动量 $\mathbf{m}, \mathbf{v}$）直接施加到 `fp32` 主权重上。
:::

::: {.slide title="四行代码启用混合精度"}
[框架的 autocast 与策略]{.kicker}

精度策略或上下文管理器让权重保持在 `fp32`、同时输出 16 位激活：

@numerics-mixed-precision-training-1
:::

::: {.slide title="纯 bf16 权重停滞；混合精度追平 fp32"}
[Fashion-MNIST 训练对比]{.kicker}

以 $\eta = 0.01$ 对相同的 Fashion-MNIST MLP 训练 $1{,}000$ 步 SGD、横跨三种精度模式，说明为什么 `fp32` 主权重不容妥协：

@!numerics-mixed-precision-training-4

- **90% 的 `bf16` 更新消失：** 纯 `bf16` 权重下，约 $90\%$ 的第一层更新低于局部 `bf16` 间隔的一半，$1{,}000$ 步后损失停在约 $1.15$，而混合精度与 `fp32`（约 $0.85$）几乎完全重叠。
:::

::: {.slide title="为什么混合精度保住 128 GB 的静态下限"}
[训练 vs. 推理内存]{.kicker}

::: {.cols .vc}
::: {.col}
- **静态训练下限仍是 `128 GB`：** 混合精度必须保留 `fp32` 主权重（`32 GB`）、`fp32` 梯度（`32 GB`）与 `fp32` Adam 动量 $\mathbf{m}, \mathbf{v}$（`64 GB`）；前向传播的 16 位值由它们转换而来。
- **混合精度的赢面：** 动态的**前向激活内存**减半，张量核心矩阵乘吞吐翻倍。
:::

::: {.col .fig .big}
@fig:ch05-bg-amp-memory-audit
:::
:::
:::

::: {.slide title="测量 fp16 中的梯度下溢"}
[fp16 为何需要损失缩放]{.kicker}

@-numerics-loss-scaling-for-fp16-3
:::

::: {.slide title="fp16 的梯度下溢与动态损失缩放"}
[fp16 为何需要损失缩放]{.kicker}

::: {.cols .vc}
::: {.col}
@!numerics-loss-scaling-for-fp16-3

- **三分之一的梯度落入次正规：** 未缩放（`scale 1`）时，约三分之一的非零第一层梯度低于 $2^{-14}$，约 $0.1\text{--}0.2\%$ 舍为零。
- **损失缩放（$S = 2^{16}$）：** 反向传播前把损失乘 $S$，把它们全部安全地抬回 `fp16` 规格范围。
:::

::: {.col .fig}
@fig:ch05-bg-fp16-loss-scaling
:::
:::
:::

::: {.slide title="实践中的自动动态损失缩放" only="pytorch,tensorflow"}
[GradScaler 与 LossScaleOptimizer]{.kicker}

::: {.cols .vc}
::: {.col}
@-numerics-loss-scaling-for-fp16-2
:::

::: {.col .narrow}
- **动态损失缩放**从大的缩放因子 $S$ 出发，一旦出现 `inf`/`NaN` 梯度就跳过优化器步并把 $S$ 减半，一串干净步之后把 $S$ 翻倍：

@!numerics-loss-scaling-for-fp16-2
:::
:::
:::

::: {.slide title="何时用 bf16 vs. fp16 vs. TF32"}
[硬件精度选择指南]{.kicker}

::: {.cols .vc}
::: {.col}
- **`bfloat16` 混合精度（Ampere/Hopper/TPU 默认）：** `fp32` 主权重 + `bf16` 计算，**无需损失缩放**。
- **`float16` 混合精度 + `GradScaler`（Volta/Turing GPU）：** 防止 5 位指数的梯度下溢。
- **TensorFloat-32（`TF32`）数学模式：** 对 `fp32` 张量运算，同时把内部 matmul 输入舍到 10 位尾数。
:::

::: {.col .fig .big}
@fig:ch05-bg-precision-selector
:::
:::
:::

::: {.slide title="数值危险：溢出成 NaN 与 Log-Sum-Exp"}
[守卫 16 位范围]{.kicker}

::: {.cols .vc}
::: {.col}
@numerics-when-numerics-bite-1

@numerics-when-numerics-bite-2

- **平移的 Log-Sum-Exp：** 求指数前减去 $m = \max_i x_i$，防止 $e^{12} \approx 163{,}000 > 65{,}504$ 溢出为 `inf` 与 `NaN`。
:::

::: {.col .fig}
@fig:ch05-bg-logsumexp-and-sums
:::
:::
:::

::: {.slide title="数值危险：累加和在 16 位中停滞"}
[以 fp32 累积归约]{.kicker}

::: {.cols .vc}
::: {.col}
@numerics-when-numerics-bite-3

- 在 $2$ 与 $4$ 之间，相邻 `fp16` 数相距 $2^{-9}$，$2 + 2^{-10}$ 永远舍回 $2.0$；求和与归一化始终以 `fp32` 累积。
:::

::: {.col .fig}
@fig:ch05-bg-logsumexp-and-sums
:::
:::
:::

::: {.slide title="概念自查：浮点格式与混合精度"}
[概念自查]{.kicker}

手工算出这三道数值精度问题：

1. 在 `bfloat16`（7 位尾数）中，区间 $[512, 1024)$ 内相邻可表示数的间隔是多少？`bf16(1000.0) + bf16(1.0)` 求值为什么？
2. 某梯度条目的量级为 $g = 2 \times 10^{-6}$。在未缩放的 `fp16`（`tiny` $= 6.1 \times 10^{-5}$、最小次正规 $= 6.0 \times 10^{-8}$）中，$g$ 是规格数、次正规还是零？乘以 $S = 2^{16}$ 后呢？
3. 动态损失缩放在第 $t$ 步遇到 `inf` 梯度时，为什么必须跳过对 Adam 动量 $\mathbf{m}$ 与 $\mathbf{v}$ 的更新，而不是把 `inf` 条目清零？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **间隔为 $2^{9 - 7} = 4.0$，故 $1000.0 + 1.0 = 1000.0$：** $512 = 2^9$，相邻 `bf16` 值相距 $4$；增量 $1$ 小于半个格步（$2.0$），消失。
2. **未缩放为次正规（约剩 5 位精度）；缩放后为规格数：** $S \cdot g = 65{,}536 \times 2 \times 10^{-6} \approx 0.131$，恢复完整的 10 位 `fp16` 精度。
3. **用 `inf` 更新 $\mathbf{m}, \mathbf{v}$ 会把 Adam 永久毒化成 `NaN`**，而把 `inf` 换成 $0$ 会损坏最大梯度参数的滚动动量历史。
:::
:::

::: {.slide title="小结：数值格式与混合精度"}
[要点]{.kicker}

::: {.cols .vc}
::: {.col}
- **格式权衡：** `fp32`（$1+8+23$）存放主权重、Adam 动量与归约；`bf16`（$1+8+7$）与 `fp32` 同范围、免损失缩放；`fp16`（$1+5+10$）需要动态损失缩放 $S \cdot L$。
- **混合精度（AMP）：** 把 `fp32` 主权重转成 16 位做 matmul 与激活，在激活内存减半的同时保持 `fp32` 的收敛。
- **稳定的归约：** 用平移的 `logsumexp` 与 `fp32` 累加器，防止溢出与累加和停滞。
:::

::: {.col .fig .big}
@fig:ch05-bg-numerics-summary
:::
:::
:::
