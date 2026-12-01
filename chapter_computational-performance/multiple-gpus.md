# 从第一性原理出发的多 GPU
:label:`sec_multi_gpu`

迄今为止的每次训练都只用到一个 GPU，而我们的构建工作站其实
有四块。用满全部 $k$ 块 GPU 的最简单方式是*数据并行*：给每块 GPU
一份完整的模型副本和每个小批量的 $1/k$，用*全归约*（allreduce）在
各 GPU 之间对所得的梯度求和，并在每块卡上施加相同的
参数更新。

在我们的工作站上，GPU 间通信经由 PCIe 4.0，并以主机 DRAM 作中转
（:numref:`subsec_hw-interconnects`），每条链路的标称带宽封顶在
32 GB/s——比一块卡 1 TB/s 的板载显存慢约 $30\times$。
第二块 GPU 只有在它接管的计算耗时超过其带来的梯度交换（以及主机分发
开销）时，才能缩短一个训练步。
在本节中，我们将亲手搭建数据并行，推导集体通信库所使用的
*环形全归约*（ring allreduce）算法，并构建一个成本模型，用单独测得的
常数来预测多 GPU 的训练步时间。
我们在 Fashion-MNIST 的 LeNet 上检验该模型，其极短的
训练步把固定的主机与通信开销暴露得淋漓尽致。

```{.python .input #multiple-gpus-multi-gpu-from-first-principles}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #multiple-gpus-multi-gpu-from-first-principles}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #multiple-gpus-multi-gpu-from-first-principles-1}
%%tab pytorch
import os
import time
# Detach PyTorch's profiler from the GPU when a profile ends; without this,
# every kernel launch after the first profile stays about 30% slower
os.environ['TEARDOWN_CUPTI'] = '1'
```

```{.python .input #multiple-gpus-multi-gpu-from-first-principles-1}
%%tab jax
import time
from functools import partial
from jax.flatten_util import ravel_pytree
from jax.sharding import NamedSharding, PartitionSpec as P
```

:begin_tab:`pytorch`
在 PyTorch 中，我们还启用 tf32 矩阵乘法与 cuDNN 卷积自动调优，
使固定形状的核函数以稳态速度运行：
:end_tab:

```{.python .input #multiple-gpus-multi-gpu-from-first-principles-2}
%%tab pytorch
torch.set_float32_matmul_precision('high')
torch.backends.cudnn.benchmark = True  # Time convolution algorithms per shape
```

## 三种切分方式
:label:`subsec_mg-splitting`

模型及其小批量可以按三种基本方式在设备之间划分
（:numref:`fig_splitting`）：

* **数据并行**在每台设备上复制模型，沿设备切分小批量，每步做一次
  梯度求和。它适用于任何能装进单块 GPU 的模型，不过每台设备仍要持有
  全部 $16N$ 字节的 fp32 Adam 训练状态
  （:numref:`sec_memory_precision`）。
* **流水线并行**沿设备切分层堆叠，在阶段边界上前向传递激活、
  反向传递梯度
  （练习 :exref:`ex_mg-pipeline`）。
* **张量并行**沿设备切分单个权重矩阵（如 2012 年 AlexNet 跨两块
  3 GB GPU 那样
  :cite:`Krizhevsky.Sutskever.Hinton.2012`），每层需要通信多次
  （练习 :exref:`ex_mgp-tensor`，见 :numref:`sec_sharding`）。

![将模型拆分到两台设备上的三种方式，每台设备的单元以
各自的颜色表示：复制模型并切分批（数据并行）；切分层堆叠
（流水线并行）；切分每层的宽度
（张量并行）。](../img/mdl-perf-splitting.svg)
:label:`fig_splitting`

## 亲手实现数据并行
:label:`subsec_mg-byhand`

在 $k$ 台设备上的一个数据并行步骤有四个阶段
（:numref:`fig_data_parallel`）：将小批量切分成 $k$ 个等大的分片；
在各自的设备上计算每个分片的梯度；通过一次全归约对 $k$ 份梯度
求和，使每台设备都持有总和；并在每台设备上施加完全相同的
参数更新。由于所有副本都从完全相同的参数出发、施加完全相同的
更新，它们始终保持同步，
从不需要重新复制权重。

![两块 GPU 上的一个数据并行步骤。切分小批量，在每个副本上
运行相同的前向与反向传播，用一次全归约对梯度求和，
然后在所有设备上施加相同的
更新。](../img/mdl-perf-data-parallel.svg)
:label:`fig_data_parallel`

### 模型与数据

我们把 LeNet（:numref:`sec_lenet`，使用 ReLU 激活与 He 初始化）写成以
显式参数张量列表为自变量的函数，使每一次跨设备复制都清晰可见。它的
61,706 个 fp32 参数占 247 KB，而 60,000 张 Fashion-MNIST 训练图像占
188 MB——小到足以在每个 GPU 上保留一份数据集副本，
从而主机数据加载
永远不会进入我们的计时。

```{.python .input #multiple-gpus-data-parallelism-by-hand-1}
%%tab pytorch
def new_params():
    """LeNet's parameters on the CPU: He-initialized weights, zero biases."""
    params = []
    for shape in [(6, 1, 5, 5), (16, 6, 5, 5), (120, 400), (84, 120),
                  (10, 84)]:
        fan_in = math.prod(shape[1:])
        params += [torch.randn(shape) * math.sqrt(2 / fan_in),
                   torch.zeros(shape[0])]
    return params

def lenet(params, X):
    W1, b1, W2, b2, W3, b3, W4, b4, W5, b5 = params
    H = F.avg_pool2d(F.relu(F.conv2d(X, W1, b1, padding=2)), 2)
    H = F.avg_pool2d(F.relu(F.conv2d(H, W2, b2)), 2).flatten(1)
    H = F.relu(F.linear(H, W3, b3))
    H = F.relu(F.linear(H, W4, b4))
    return F.linear(H, W5, b5)

def to_device(split, device):
    """A whole Fashion-MNIST split on `device`: images in [0, 1], labels."""
    return split.data.to(device).unsqueeze(1) / 255, split.targets.to(device)
```

```{.python .input #multiple-gpus-data-parallelism-by-hand-1}
%%tab jax
def new_params(key):
    """LeNet's parameters: He-initialized weights, zero biases."""
    shapes = [(5, 5, 1, 6), (5, 5, 6, 16), (400, 120), (120, 84), (84, 10)]
    params = []
    for key, shape in zip(jax.random.split(key, len(shapes)), shapes):
        fan_in = math.prod(shape[:-1])
        params += [jax.random.normal(key, shape) * math.sqrt(2 / fan_in),
                   jnp.zeros(shape[-1])]
    return params

def lenet(params, X):
    W1, b1, W2, b2, W3, b3, W4, b4, W5, b5 = params
    conv = lambda X, W, padding: jax.lax.conv_general_dilated(
        X, W, (1, 1), padding, dimension_numbers=('NHWC', 'HWIO', 'NHWC'))
    pool = lambda X: nnx.avg_pool(X, (2, 2), strides=(2, 2))
    H = pool(jax.nn.relu(conv(X, W1, ((2, 2), (2, 2))) + b1))
    H = pool(jax.nn.relu(conv(H, W2, 'VALID') + b2)).reshape(X.shape[0], -1)
    H = jax.nn.relu(H @ W3 + b3)
    H = jax.nn.relu(H @ W4 + b4)
    return H @ W5 + b5

def to_device(split, sharding):
    """A whole Fashion-MNIST split placed by `sharding`: images in [0, 1],
    labels."""
    X, y = split
    return jax.device_put((X[..., None] / np.float32(255),
                           y.astype(np.int32)), sharding)
```

我们验证至少有两块 GPU 可用，把 Fashion-MNIST 训练集复制到两台设备上
（`train_data`），并为下文所有实验抽取一个共享的参数初始化 `base`：

```{.python .input #multiple-gpus-the-model-and-the-data-1}
%%tab pytorch
assert d2l.num_gpus() >= 2, 'This section needs two GPUs'
data = d2l.FashionMNIST()
devices = [d2l.try_gpu(i) for i in range(2)]
train_data = [to_device(data.train, d) for d in devices]  # A copy each
test_data = to_device(data.val, devices[0])
base = new_params()          # One initialization for every run below
print(f'{sum(p.numel() for p in base)} parameters in {len(base)} tensors; '
      f'images {tuple(train_data[0][0].shape)} on each of 2 devices')
```

```{.python .input #multiple-gpus-the-model-and-the-data-1}
%%tab jax
assert jax.device_count() >= 2, 'This section needs two GPUs'
data = d2l.FashionMNIST()
meshes = [jax.make_mesh((k,), ('data',), devices=jax.devices()[:k])
          for k in (1, 2)]
train_data = [to_device(data.train, NamedSharding(mesh, P()))
              for mesh in meshes]  # A copy on every device of each mesh
test_data = (data.val[0][..., None] / np.float32(255),
             data.val[1].astype(np.int32))
base = new_params(d2l.get_key())  # One initialization for every run
print(f'{sum(p.size for p in base)} parameters in {len(base)} tensors; '
      f'images {train_data[1][0].shape} on each of 2 devices')
```

:begin_tab:`jax`
在 JAX 中，多设备数组通过 `NamedSharding` 与 `PartitionSpec`
（`P('data')` 沿 `'data'` 网格轴切分首轴；`P()` 在每台设备上复制
完整数组）放置在一个命名的设备
*网格*（mesh）上。
:end_tab:

### 广播与全归约

*广播*把初始参数一次性复制到每台设备；*全归约*对每台设备各一个张量
求和，并把总和留在每台设备上。

:begin_tab:`pytorch`
我们实现一个简单的*星形*全归约（设备 0 收集并求和所有张量，
再把总和复制回去）。
:end_tab:

:begin_tab:`jax`
我们使用 `jax.shard_map` 配合 `jax.lax.psum`（它委托给 NCCL）。
:end_tab:

```{.python .input #multiple-gpus-data-parallelism-by-hand-2}
%%tab pytorch
def broadcast(params, device):
    """A copy of every tensor in `params` on `device`, ready for autograd."""
    return [p.to(device, copy=True).requires_grad_() for p in params]

def allreduce(data):
    """Sum the tensors in `data`, one per device, onto every device."""
    for i in range(1, len(data)):    # Star: collect and add on device 0 ...
        data[0] += data[i].to(data[0].device)
    for i in range(1, len(data)):    # ... then copy the sum back
        data[i].copy_(data[0])
```

```{.python .input #multiple-gpus-data-parallelism-by-hand-2}
%%tab jax
def broadcast(params, mesh):
    """A copy of every array in `params` on every device of `mesh`."""
    return jax.device_put(params, NamedSharding(mesh, P()))

@partial(jax.jit, static_argnames='mesh')
def allreduce(x, mesh):
    """Sum the rows of `x` (row j on device j); every device gets the sum."""
    return jax.shard_map(lambda x_j: jax.lax.psum(x_j, 'data'), mesh=mesh,
                         in_specs=P('data'), out_specs=P('data'))(x)
```

我们可以把 `[1.0, 1.0]` 放到设备 0、把 `[2.0, 2.0]` 放到设备 1 上来测试
`allreduce`，并检查两台设备都收到逐元素和
`[3.0, 3.0]`：

```{.python .input #multiple-gpus-data-parallelism-by-hand-3}
%%tab pytorch
x = [torch.full((1, 2), i + 1.0, device=d) for i, d in enumerate(devices)]
print('before:', [x_j.tolist() for x_j in x])
allreduce(x)
print('after: ', [x_j.tolist() for x_j in x])
```

```{.python .input #multiple-gpus-data-parallelism-by-hand-3}
%%tab jax
x = jax.device_put(jnp.array([[1.0, 1.0], [2.0, 2.0]]),
                   NamedSharding(meshes[1], P('data')))
print('before:', x.tolist())
print('after: ', allreduce(x, meshes[1]).tolist())
```

### 数据并行步骤

对于 $k$ 个等大的分片，$k$ 个分片均损失梯度的平均值等于
整个小批量的梯度（练习 :exref:`ex_mg-normalization`）。由于每次
全归约调用无论消息大小都要付出固定的延迟，我们把 LeNet 的
10 个梯度张量拼接成一个扁平向量，每步只做一次全归约。传入
`communicate=False` 会跳过全归约，
以便我们为纯设备计算计时。

```{.python .input #multiple-gpus-data-parallelism-by-hand-4}
%%tab pytorch
def shard_grads(params, data, idx):
    """Gradient of the mean loss on each device's share of the minibatch
    `idx` (example indices), as one flat vector per device."""
    grads = []
    for ps, (X, y), i in zip(params, data, idx.chunk(len(params))):
        i = i.to(X.device, non_blocking=True)  # Don't wait for the device
        F.cross_entropy(lenet(ps, X[i]), y[i]).backward()
        grads.append(torch.cat([p.grad.flatten() for p in ps]))
        for p in ps:
            p.grad = None              # The next backward starts from zero
    return grads

def train_step(params, data, idx, lr, communicate=True):
    """One data-parallel SGD step on the minibatch `idx`; without
    communication, every device steps on its own shard's gradient."""
    grads = shard_grads(params, data, idx)
    if communicate:
        allreduce(grads)               # One message per device and step
    with torch.no_grad():
        for ps, g in zip(params, grads):
            for p, g_p in zip(ps, g.split([p.numel() for p in ps])):
                p -= lr / len(params) * g_p.view_as(p)  # Mean of k grads
```

```{.python .input #multiple-gpus-data-parallelism-by-hand-4}
%%tab jax
def shard_grad(params, X, y, i):
    """Inside shard_map: the gradient of the mean loss on this device's
    share `i` of the minibatch, as one flat vector."""
    def loss(p):
        return optax.softmax_cross_entropy_with_integer_labels(
            lenet(p, X[i]), y[i]).mean()
    own = jax.lax.pcast(params, 'data', to='varying')  # This device's copy
    return ravel_pytree(jax.grad(loss)(own))[0]

@partial(jax.jit, static_argnames=('mesh', 'communicate'))
def train_step(params, data, idx, lr, mesh, communicate=True):
    """One data-parallel SGD step on the minibatch `idx`; without
    communication, every device steps on its own shard's gradient."""
    unravel = ravel_pytree(params)[1]
    def step(params, X, y, i):
        g = shard_grad(params, X, y, i)
        if communicate:
            g = jax.lax.psum(g, 'data')              # Allreduce
        k = jax.lax.axis_size('data')
        return jax.tree.map(lambda p, g_p: p - lr / k * g_p, params,
                            unravel(g))
    out = P() if communicate else P('data')  # Copies differ without the sum
    return jax.shard_map(step, mesh=mesh, in_specs=(P(), P(), P(), P('data')),
                         out_specs=out)(params, *data, idx)
```

### 一步校验

在计时之前，我们先验证：在相同的 256 个样本上，两块 GPU 上的一次
数据并行步骤产生的参数更新，与单块 GPU 上的一次步骤相同
（使用严格的 fp32 运算，使 tf32 下卷积算法的差异不会掩盖诸如忘记除以
$k$ 之类的错误）。

```{.python .input #multiple-gpus-data-parallelism-by-hand-7}
%%tab pytorch
idx = torch.randperm(len(data.train))[:256]
updates = []
torch.set_float32_matmul_precision('highest')  # True fp32 in matmuls ...
with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):  # ... convs
    for k in (1, 2):
        params = [broadcast(base, d) for d in devices[:k]]
        train_step(params, train_data[:k], idx, lr=0.2)
        updates.append([p.detach().cpu() - b
                        for p, b in zip(params[0], base)])
torch.set_float32_matmul_precision('high')
largest = max(u.abs().max() for u in updates[0])
diff = max((u1 - u2).abs().max() for u1, u2 in zip(*updates))
print(f'largest update {largest:.1e}, largest difference {diff:.1e}')
```

```{.python .input #multiple-gpus-data-parallelism-by-hand-7}
%%tab jax
idx = np.random.default_rng().permutation(len(data.train[1]))[:256]
updates = []
with jax.default_matmul_precision('highest'):  # True fp32
    for mesh, data_k in zip(meshes, train_data):
        i = jax.device_put(idx, NamedSharding(mesh, P('data')))
        params = train_step(broadcast(base, mesh), data_k, i, 0.2, mesh)
        updates.append([np.asarray(p) - np.asarray(b)
                        for p, b in zip(params, base)])
largest = max(np.abs(u).max() for u in updates[0])
diff = max(np.abs(u1 - u2).max() for u1, u2 in zip(*updates))
print(f'largest update {largest:.1e}, largest difference {diff:.1e}')
```

单 GPU 与双 GPU 的更新在 fp32 舍入误差（约 $10^{-7}$）内一致。

## 环形全归约
:label:`subsec_mg-ring`

星形全归约把所有流量都经过设备 0，迫使中心节点为大小为 $S$ 的梯度
发送并接收 $(k-1)S$ 字节。中心节点的负载随我们每加入一台设备而增长，
而其余每台设备在每个方向上只需处理 $S$ 字节
（:numref:`fig_star_vs_ring`，左）。

![$k = 4$ 时星形与环形全归约的流量。星形的中心节点
发送并接收 $(k-1)S$ 字节；环形中每台设备发送并接收
$2(k-1)S/k$ 字节，对任何 $k$
都小于 $2S$。](../img/mdl-perf-star-vs-ring.svg)
:label:`fig_star_vs_ring`

*环形全归约* :cite:`Patarasuk.Yuan.2009,Sergeev.Del-Balso.2018` 去掉了
中心节点。它把 $k$ 台设备排成一个逻辑环，并在它们之间均匀分摊
流量：把每台设备 $S$ 字节的梯度切成 $k$ 个 $S/k$ 字节的分块，
然后运行两个阶段、每阶段 $k - 1$ 步
（:numref:`fig_ring_allreduce`）：

1. **归约散射（reduce-scatter）：**在 $k - 1$ 步的每一步中，每台设备把一个
   分块发送给它的后继，并把从前驱收到的分块累加进本地副本。在
   $k - 1$ 步之后，每台设备持有一个互不相同分块的完整和。
2. **全局聚合（all-gather）：**再经过 $k - 1$ 步，已完成的分块沿环
   流转，直到每台设备持有全部 $k$ 个求和后的分块。

每台设备每个阶段发送 $(k-1)S/k$ 字节，总计即

$$
\frac{2(k-1)}{k}\, S \quad\textrm{bytes per device.}
$$
:eqlabel:`eq_ring_traffic`

每台设备的流量在 $k = 2$ 时为 $S$，且无论多少台设备加入环形，
都严格低于 $2S$。此外，这两个阶段各自都有独立的用处：
分片训练（:numref:`sec_sharding`）用归约散射来划分求和后的
梯度，用全局聚合来组装分片后的权重。

![四块 GPU 上的环形全归约，逐步计算。归约散射沿环在
每台设备上累积一个分块；全局聚合随后分发已完成的分块。
每个格子记录一个分块已包含四个贡献中的几个，
持有 4 的分块即为完成。带框格子是该步中某块 GPU 收到的分块，
最后一幅图中的环展示了哪块 GPU 发送给
哪块。](../img/mdl-perf-ring-allreduce.svg)
:label:`fig_ring_allreduce`

我们用 NumPy 实现这个两阶段的环形算法，同时跟踪每台设备上累积的
分块以及每台设备发送的总字节数 `sent`：

```{.python .input #multiple-gpus-ring-allreduce-1}
%%tab pytorch, jax
def ring_allreduce(xs):
    """Ring allreduce of the vectors xs, one per device; returns every
    device's result and the bytes that each device sent."""
    k = len(xs)
    chunks = [np.array_split(x.copy(), k) for x in xs]  # chunks[j][c]
    sent = 0
    for s in range(k - 1):  # Reduce-scatter: add the received chunk
        msgs = [chunks[j][(j - s) % k].copy() for j in range(k)]
        for j, msg in enumerate(msgs):
            chunks[(j + 1) % k][(j - s) % k] += msg
        sent += msgs[0].nbytes
    for s in range(k - 1):  # All-gather: replace by the received chunk
        msgs = [chunks[j][(j + 1 - s) % k].copy() for j in range(k)]
        for j, msg in enumerate(msgs):
            chunks[(j + 1) % k][(j + 1 - s) % k] = msg
        sent += msgs[0].nbytes
    return [np.concatenate(c) for c in chunks], sent
```

在 $k \in \{2, 4, 8, 16\}$ 台设备上用随机的 1,024 维浮点向量测试
`ring_allreduce`，证实每台设备都收到精确的和，同时每台设备发送
$2(k-1)S/k$ 字节：

```{.python .input #multiple-gpus-ring-allreduce-2}
%%tab pytorch, jax
rng = np.random.default_rng()
for k in (2, 4, 8, 16):
    xs = [rng.standard_normal(1024, dtype=np.float32) for _ in range(k)]
    results, sent = ring_allreduce(xs)
    correct = all(np.allclose(r, sum(xs), atol=1e-5) for r in results)
    print(f'k = {k:2d}: every device holds the sum: {correct}; '
          f'sent per device: {sent / xs[0].nbytes:.2f} S')
```

虽然每台设备的字节数保持在 $2S$ 以内，但环形要执行 $2(k-1)$ 次
串行的跳步，每次都要付出每跳的启动延迟。对于多 GPU 上的小消息，
集体通信库会转用深度为 $\log_2 k$ 的树形算法
（练习 :exref:`ex_mg-latency`）。

## 通信成本与扩展性
:label:`subsec_mg-accounting`

### 单步成本模型

使用延迟–带宽模型 :cite:`Hockney.1994,Thakur.Rabenseifner.Gropp.2005`，
每次全归约调用要付出固定的启动延迟 $\alpha$，加上每台设备每发送一个
字节的时间 $\beta_{\textrm{link}}$（即全归约*总线带宽*的倒数）。在不重叠的
情况下，$k$ 台设备、全局批大小 $B$、$c$ 次全归约调用的一步耗时为

$$
t_{\textrm{step}}(k) \approx t_{\textrm{compute}}(B/k) + c\,\alpha +
\frac{2(k-1)}{k}\,S\,\beta_{\textrm{link}},
$$
:eqlabel:`eq_dp_cost`

其中 $k = 1$ 时 $c = 0$。只有当
$t_{\textrm{compute}}(B) - t_{\textrm{compute}}(B/2) > c\alpha + S\,\beta_{\textrm{link}}$ 时，第二台设备才能缩短该步。

### 全归约的延迟与带宽

我们用一次单浮点全归约测 $\alpha$，用一次 $2^{26}$ 浮点（268 MB）
全归约测 $\beta_{\textrm{link}}$，均在两块 GPU 上进行：

```{.python .input #multiple-gpus-the-accounting}
%%tab pytorch
def allreduce_time(n, devices, calls):
    """Seconds per allreduce of n floats per device."""
    x = [torch.zeros(n, device=d) for d in devices]
    return d2l.Benchmark(lambda: allreduce(x), warmup=10 * calls,
                         repeats=3 * calls, devices=devices).time

alpha = allreduce_time(1, devices, calls=100)  # Our star: two copies in turn
n = 2**26                                # 64M floats ...
S = 4 * n                                # ... 268 MB (256 MiB) per device
beta_link = (allreduce_time(n, devices, calls=3) - alpha) / S  # s per byte
print(f'alpha = {1e6 * alpha:.0f} us, beta_link = {1e9 * beta_link:.2f} '
      f'ns/byte (bus bandwidth {1e-9 / beta_link:.1f} GB/s)')
```

```{.python .input #multiple-gpus-the-accounting}
%%tab jax
def allreduce_time(n, mesh, calls):
    """Seconds per allreduce of n floats per device."""
    x = jnp.zeros((mesh.size, n), device=NamedSharding(mesh, P('data')))
    return d2l.Benchmark(lambda: allreduce(x, mesh), repeats=calls).time

def program_time(m, mesh, calls=300):
    """Seconds per call of one compiled program that makes m allreduces of
    one float, each on the result of the one before."""
    def chain(x):
        for _ in range(m):               # Each allreduce waits for the last
            x = jax.lax.pmean(x, 'data')
        return x
    f = jax.jit(jax.shard_map(chain, mesh=mesh, in_specs=P('data'),
                              out_specs=P('data')))
    x = jnp.zeros((mesh.size, 1), device=NamedSharding(mesh, P('data')))
    return d2l.Benchmark(lambda: f(x), warmup=10, repeats=calls).time

# The training step's psum runs inside a program that is dispatched anyway,
# so alpha is what each further allreduce adds to one program
alpha = (program_time(10, meshes[1]) - program_time(1, meshes[1])) / 9
n = 2**26                                # 64M floats ...
S = 4 * n                                # ... 268 MB (256 MiB) per device
# Both calls dispatch a program of their own; their difference is the bytes
beta_link = (allreduce_time(n, meshes[1], calls=3)
             - allreduce_time(1, meshes[1], calls=100)) / S  # s per byte
print(f'alpha = {1e6 * alpha:.0f} us, beta_link = {1e9 * beta_link:.2f} '
      f'ns/byte (bus bandwidth {1e-9 / beta_link:.1f} GB/s)')
```

为了检验 :eqref:`eq_dp_cost` 是否预测了梯度融合的收益，我们把 LeNet 的
10 个梯度张量（共 $S = 247$ KB）分开做全归约（$c = 10$）与拼接成
一个扁平向量后做（$c = 1$）相比，二者应相差 $9\alpha$：

```{.python .input #multiple-gpus-latency-and-bandwidth-of-the-allreduce-1}
%%tab pytorch
grads = [[torch.zeros_like(p, device=d) for p in base] for d in devices]
flat = [torch.cat([g.flatten() for g in G]) for G in grads]
def separately():
    for g in zip(*grads):              # One allreduce per tensor
        allreduce(list(g))
n_bytes, c = flat[0].nbytes, len(base)
for name, f, calls in (('separately', separately, c),
                       ('at once', lambda: allreduce(flat), 1)):
    t = d2l.Benchmark(f, warmup=1000, repeats=300, devices=devices).time
    print(f'{name:10s}: {1e6 * t:4.0f} us measured, '
          f'{1e6 * (calls * alpha + n_bytes * beta_link):4.0f} us predicted')
```

```{.python .input #multiple-gpus-latency-and-bandwidth-of-the-allreduce-1}
%%tab jax
mesh = meshes[1]
sizes = [p.size for p in base]
flat = jnp.zeros((mesh.size, sum(sizes)), device=NamedSharding(mesh, P('data')))
n_bytes, c = flat.nbytes // mesh.size, len(base)  # Bytes per device

def separately(g):
    """One psum per gradient tensor, each after the one before; without the
    barrier, XLA would merge the ten into one allreduce."""
    out = []
    for g_i in jnp.split(g, np.cumsum(sizes)[:-1], axis=1):
        if out:
            g_i, _ = jax.lax.optimization_barrier((g_i, out[-1]))
        out.append(jax.lax.psum(g_i, 'data'))
    return jnp.concatenate(out, axis=1)

t = {}
for name, f in (('separately', separately),
                ('at once', lambda g: jax.lax.psum(g, 'data'))):
    f = jax.jit(jax.shard_map(f, mesh=mesh, in_specs=P('data'),
                              out_specs=P('data')))
    t[name] = d2l.Benchmark(lambda: f(flat), warmup=10, repeats=300).time
    print(f'{name:10s}: {1e6 * t[name]:4.0f} us measured')
# Both programs are dispatched once and move the same bytes
print(f'difference: {1e6 * (t["separately"] - t["at once"]):4.0f} us '
      f'measured, {1e6 * (c - 1) * alpha:4.0f} us predicted by {c - 1} alpha')
```

对于 247 KB 的梯度，九个额外的消息信封（$9\alpha$）的代价超过了
其中所有字节的传输——这就是为什么生产级的数据并行库在通信前会把
小梯度打包进大桶（bucket）中
（:numref:`sec_multi_gpu_concise`）。

### 一块与两块 GPU 上的 LeNet

在两块 GPU 上运行 LeNet 之前，先在单块 GPU 上对 256 个样本的小批量
分析其本地计算的耗时：

```{.python .input #multiple-gpus-lenet-on-one-and-two-gpus-2}
%%tab pytorch
params = [broadcast(base, devices[0])]
step = lambda: train_step(params, train_data[:1], idx, 0.2, communicate=False)
t = d2l.Benchmark(step, warmup=500, repeats=150, devices=devices[:1]).time
d2l.show_profile(d2l.kernel_times(step, steps=100), 1e3 * t, rows=4)
```

```{.python .input #multiple-gpus-lenet-on-one-and-two-gpus-2}
%%tab jax
mesh, params = meshes[0], broadcast(base, meshes[0])
i = jax.device_put(idx, NamedSharding(mesh, P('data')))
step = lambda: train_step(params, train_data[0], i, 0.2, mesh,
                          communicate=False)
t = d2l.Benchmark(step, repeats=500).time
d2l.show_profile(d2l.kernel_times(step, steps=100), 1e3 * t, rows=4)
```

GPU 在一步的大部分时间里都是空闲的：批大小为 256 的 LeNet 受开销
支配，其步时间等于主机分发时间 $h_{\textrm{step}}$。因此，在单块 GPU 上
把批从 256 减半到 128 几乎不改变步时间，而用一个主机线程驱动两块
GPU 则大约需要 $2 h_{\textrm{step}}$
（:numref:`fig_one_launcher`）：

```{.python .input #multiple-gpus-lenet-on-one-and-two-gpus-1}
%%tab pytorch
params, t_local = [broadcast(base, d) for d in devices], {}
for k, b in ((1, 256), (1, 128), (2, 128)):
    t_local[k, b] = d2l.Benchmark(
        lambda: train_step(params[:k], train_data[:k], idx[:k * b], 0.2,
                           communicate=False),
        warmup=500, repeats=150, devices=devices[:k]).time
    print(f'{k} GPU(s), {b} examples each: {1e3 * t_local[k, b]:.2f} ms')
```

```{.python .input #multiple-gpus-lenet-on-one-and-two-gpus-1}
%%tab jax
t_local = {}
for k, b in ((1, 256), (1, 128), (2, 128)):
    mesh, data_k = meshes[k - 1], train_data[k - 1]
    params = broadcast(base, mesh)
    i = jax.device_put(idx[:k * b], NamedSharding(mesh, P('data')))
    t_local[k, b] = d2l.Benchmark(lambda: train_step(
        params, data_k, i, 0.2, mesh, communicate=False), repeats=500).time
    print(f'{k} GPU(s), {b} examples each: {1e3 * t_local[k, b]:.2f} ms')
```

把单主机分发下限 $k\,h_{\textrm{step}}$ 与设备计算时间
$t_{\textrm{dev}}(B/k)$ 一并纳入，就把 :eqref:`eq_dp_cost` 精化为

$$
t_{\textrm{step}}(k) \approx \max\bigl(k\,h_{\textrm{step}},\;
t_{\textrm{dev}}(B/k)\bigr) + c\,\alpha +
\frac{2(k-1)}{k}\,S\,\beta_{\textrm{link}}.
$$
:eqlabel:`eq_dp_one-launcher`

![两块 GPU 上受主机限制的一步，画作一台主机先发出 GPU 0 的
工作、再发出 GPU 1 的工作。主机服务于另一块时，每块 GPU 都在
空闲，因此核短暂的一步大约消耗 $2h_{\textrm{step}}$ 的主机时间
加上交换时间。](../img/mdl-perf-one-launcher.svg)
:label:`fig_one_launcher`

为了端到端地检验这两个预测，我们编写训练循环 `train`，它对
`orders` 中每个预生成的样本排列运行一个轮（epoch），并返回平均步时间
（不含第一轮）与验证准确率：

```{.python .input #multiple-gpus-data-parallelism-by-hand-5}
%%tab pytorch
def train(params, train_data, test_data, orders, batch_size=256, lr=0.2):
    """Data-parallel SGD on the devices that hold `params` and `train_data`,
    one epoch per example order; returns seconds per step, test accuracy."""
    devices = [X.device for X, _ in train_data]
    times = []
    for order in orders:
        t0 = time.perf_counter()
        for idx in order.split(batch_size):
            train_step(params, train_data, idx, lr)
        for d in devices:  # Wait until every device has finished
            torch.cuda.synchronize(d)
        times.append((time.perf_counter() - t0)
                     / math.ceil(len(order) / batch_size))
    X, y = test_data
    with torch.no_grad():
        acc = (lenet(params[0], X).argmax(1) == y).float().mean().item()
    return sum(times[1:]) / (len(times) - 1), acc
```

```{.python .input #multiple-gpus-data-parallelism-by-hand-5}
%%tab jax
def train(params, train_data, test_data, mesh, orders, batch_size=256,
          lr=0.2):
    """Data-parallel SGD on the devices of `mesh`, one epoch per example
    order; returns seconds per step, test accuracy."""
    times = []
    for order in orders:
        starts = range(0, len(order), batch_size)
        batches = jax.device_put(  # The epoch's minibatches, in one call
            [order[s:s + batch_size] for s in starts],
            NamedSharding(mesh, P('data')))
        t0 = time.perf_counter()
        for idx in batches:
            params = train_step(params, train_data, idx, lr, mesh)
        jax.block_until_ready(params)
        times.append((time.perf_counter() - t0) / len(batches))
    X, y = test_data
    acc = float((jax.jit(lenet)(params, X).argmax(1) == y).mean())
    return sum(times[1:]) / (len(times) - 1), acc
```

现在我们在 $k \in \{1, 2\}$ 块 GPU 上以全局批大小 256 运行 `train`
五个轮，并把测得的两 GPU 步时间 `t_step[2]` 与朴素预测
:eqref:`eq_dp_cost` 及单启动器模型 :eqref:`eq_dp_one-launcher`
相比较：

```{.python .input #multiple-gpus-data-parallelism-by-hand-6}
%%tab pytorch
orders, t_step = [torch.randperm(len(data.train)) for _ in range(5)], {}
for k in (1, 2):
    params = [broadcast(base, d) for d in devices[:k]]
    t_step[k], acc = train(params, train_data[:k], test_data, orders)
    print(f'{k} GPU(s): {1e3 * t_step[k]:.2f} ms per step, '
          f'test accuracy {acc:.2f}')
exchange = alpha + n_bytes * beta_link    # One allreduce of the gradient
print(f'2 GPUs predicted: {1e3 * (t_local[1, 128] + exchange):.2f} ms per '
      f'step by eq_dp_cost, {1e3 * (2 * t_step[1] + exchange):.2f} ms with '
      f'one launcher')
```

```{.python .input #multiple-gpus-data-parallelism-by-hand-6}
%%tab jax
rng = np.random.default_rng()
orders, t_step = [rng.permutation(len(data.train[1])) for _ in range(5)], {}
for k, mesh, data_k in zip((1, 2), meshes, train_data):
    t_step[k], acc = train(broadcast(base, mesh), data_k, test_data, mesh,
                           orders)
    print(f'{k} GPU(s): {1e3 * t_step[k]:.2f} ms per step, '
          f'test accuracy {acc:.2f}')
exchange = alpha + n_bytes * beta_link    # One allreduce of the gradient
print(f'2 GPUs predicted: {1e3 * (t_local[1, 128] + exchange):.2f} ms per '
      f'step by eq_dp_cost, {1e3 * (2 * t_step[1] + exchange):.2f} ms with '
      f'one launcher')
```

两次运行达到相同的测试准确率，且 :eqref:`eq_dp_one-launcher`
准确地预测了双 GPU 的变慢：在批 256 时，LeNet 的梯度交换很小
（约 0.1 ms），瓶颈在于用单个主机启动器喂饱
两块 GPU。

### 强扩展与弱扩展，以及更大的小批量

多 GPU 基准测试遵循两种约定之一：*强扩展*在 $k$ 增大时保持
全局批 $B$ 固定（目标是更快地完成同一步），而*弱扩展*保持
每 GPU 批 $b$ 固定，使全局批按 $kb$ 增长（目标是在 examples/s
意义上达到 $k\times$ 吞吐量，不过更大的全局批会改变优化动力学，
:numref:`sec_batch_size`）。
强扩展是*阿姆达尔定律*（Amdahl's law） :cite:`Amdahl.1967` 的领地：
步骤中不可并行的部分——这里指主机启动器与梯度交换——无论我们加
多少块 GPU，都限制了加速比。
弱扩展则是*古斯塔夫森定律*（Gustafson's law）
:cite:`Gustafson.1988` 的领地：当工作量随处理器数目增长时，串行部分
相对变小，吞吐量便可以持续增长。

根据 :eqref:`eq_dp_one-launcher`，当下列条件成立时，第二块 GPU 才能提升
弱扩展吞吐量（$2\,t(1)/t(2) > 1$）：

$$
\max\bigl(2h_{\textrm{step}},\; t_{\textrm{dev}}(b)\bigr) + \alpha +
S\,\beta_{\textrm{link}} \;<\;
2\max\bigl(h_{\textrm{step}},\; t_{\textrm{dev}}(b)\bigr).
$$

当 $t_{\textrm{dev}}(b) \le h_{\textrm{step}}$ 时，第二块 GPU 永远无济于事；
一旦 $t_{\textrm{dev}}(b)$ 超过 $2h_{\textrm{step}}$ 与交换时间，加速比便趋近 2。
我们在每 GPU $b \in \{256, 4096, 32768\}$ 个样本的范围内
检验这一点：

```{.python .input #multiple-gpus-larger-minibatches}
%%tab pytorch
for b in (256, 4096, 32768):                # Examples per GPU
    batch = torch.randint(len(data.train), (2 * b,))  # With replacement
    steps = [lambda k=k: train_step(params[:k], train_data[:k],
                                    batch[:k * b], 0.2) for k in (1, 2)]
    times = [[], []]                        # Three timed windows per k,
    for w in range(3):                      # taken in turn for k = 1 and 2
        for k in (1, 2):
            params = [broadcast(base, d) for d in devices]  # Equal replicas
            times[k - 1].append(d2l.Benchmark(
                steps[k - 1], warmup=10 if w == 0 else 0,
                repeats=max(20, 2**18 // b), devices=devices[:k]).time)
    t = np.median(times, axis=1)
    t_dev = sum(d2l.kernel_times(steps[0]).values()) / 1e3
    if b == 256:              # The host sets this step's time (profile above)
        h_step = t[0]
    predicted = 2 * t[0] / (max(2 * h_step, t_dev) + exchange)
    speedups = 2 * np.array(times[0]) / np.array(times[1])
    print(f'b = {b:5d}: 1 GPU {1e3 * t[0]:6.2f} ms (device busy '
          f'{1e3 * t_dev:5.2f} ms), 2 GPUs {1e3 * t[1]:6.2f} ms\n'
          f'           speedup {predicted:.2f} predicted, '
          f'{2 * t[0] / t[1]:.2f} measured '
          f'(windows {speedups.min():.2f} to {speedups.max():.2f})')
```

```{.python .input #multiple-gpus-larger-minibatches}
%%tab jax
rng = np.random.default_rng()
for b in (256, 4096, 32768):                # Examples per GPU
    batch = rng.integers(len(data.train[1]), size=2 * b)  # With replacement
    steps = []
    for k, mesh, data_k in zip((1, 2), meshes, train_data):
        params = broadcast(base, mesh)
        i = jax.device_put(batch[:k * b], NamedSharding(mesh, P('data')))
        steps.append(partial(train_step, params, data_k, i, 0.2, mesh))
    times = [[], []]                        # Three timed windows per k,
    for w in range(3):                      # taken in turn for k = 1 and 2
        for j, step in enumerate(steps):
            times[j].append(d2l.Benchmark(
                step, warmup=10 if w == 0 else 0,
                repeats=max(20, 2**18 // b)).time)
    t = np.median(times, axis=1)
    t_dev = sum(d2l.kernel_times(steps[0]).values()) / 1e3
    if b == 256:              # The host sets this step's time (profile above)
        h_step = t[0]
    predicted = 2 * t[0] / (max(2 * h_step, t_dev) + exchange)
    speedups = 2 * np.array(times[0]) / np.array(times[1])
    print(f'b = {b:5d}: 1 GPU {1e3 * t[0]:6.2f} ms (device busy '
          f'{1e3 * t_dev:5.2f} ms), 2 GPUs {1e3 * t[1]:6.2f} ms\n'
          f'           speedup {predicted:.2f} predicted, '
          f'{2 * t[0] / t[1]:.2f} measured '
          f'(windows {speedups.min():.2f} to {speedups.max():.2f})')
```

在 $b = 256$ 时第二块 GPU 带不来加速；在 $b = 32{,}768$ 时设备工作
远超 $2h_{\textrm{step}}$ 与 247 KB 的梯度交换，吞吐量如预期般
接近翻倍。

## 小结

数据并行在 $k$ 台设备上复制模型，在每台设备上对小批量的 $1/k$
计算梯度，并在更新之前通过一次全归约对梯度求和。
环形全归约把求和分解为一次归约散射加一次全局聚合，
跨 $2(k-1)$ 跳、每台设备发送 $2(k-1)S/k < 2S$ 字节。
我们的步成本模型 :eqref:`eq_dp_one-launcher` 综合了设备计算时间、
单主机分发开销 $k\,h_{\textrm{step}}$、每次调用的延迟 $c\alpha$，以及带宽成本
$2(k-1)S\beta_{\textrm{link}}/k$，
解释了为什么拼接小梯度张量能省下 $9\alpha$，
以及为什么只有当每 GPU 的设备计算超过主机分发与通信两者时，
第二块 GPU 才能加快训练。

## 练习

1. **数据并行与流水线并行。**考虑由 $L$ 个宽度为 $d$ 的无偏置
   线性层构成的堆叠，在两块 GPU 上以批大小 $B$ 用 fp32 训练。
   数据并行对所有权重梯度做全归约；两级流水线并行
   （:numref:`fig_splitting`）在每块 GPU 上放 $L/2$ 层，并跨切分点
   前向发送 $B \times d$ 的激活、反向发送梯度。
    1. 计算每种方案每步传输的字节数，对 $L = 32, d = 4096, B = 256$
       求值两者，并找出数据并行传输字节数更少时
       $(B, L, d)$ 应满足的条件。
    1. 当批被切分为 $m$ 个流水线微批次
       :cite:`Huang.Cheng.Bapna.ea.2019` 时，推导两级流水线中每块 GPU
       的气泡（空闲）占比，并对 $m = 1$ 与
       $m = 8$ 求值。
   :exlabel:`ex_mg-pipeline`

2. **梯度归一化。**比较批大小为 $B$、分成 $k$ 个分片时的两种数据并行
   梯度配方：配方 A 在每台设备上对各样本损失求和、跨设备求和梯度、
   再除以 $B$；配方 B 在每台设备上对各样本损失取平均，并对 $k$ 份
   设备梯度取平均。
    1. 证明当所有分片各持有 $B/k$ 个样本时，两者都给出精确的
       全批平均梯度。
    1. 对于按词元平均损失的语言模型，设两个分片分别持有 3,000 与
       1,000 个词元。求配方 B 赋予每个分片中词元的相对权重，并修改
       配方 B 使其在词元数不等时依然精确。
   :exlabel:`ex_mg-normalization`

3. **强扩展加速比。**把分片计算时间建模为
   $t_{\textrm{compute}}(s) = t_0 + s\,t_1$ 并忽略 $\alpha$，于是按
   :eqref:`eq_dp_cost`，在固定的全局批 $B$ 下：
   $$t_{\textrm{step}}(k) = t_0 + \frac{B\,t_1}{k} + \frac{2(k-1)}{k}\,S\,\beta_{\textrm{link}}.$$
    1. 证明强扩展加速比 $R(k) = t_{\textrm{step}}(1) /
       t_{\textrm{step}}(k) > 1$ 对某个 $k > 1$ 成立，当且仅当它对
       所有 $k > 1$ 都成立，并求 $\lim_{k \to \infty} R(k)$。
    1. 对 $N = 11.2$M 个 fp32 参数、$t_0 = 2$ ms、$t_1 = 0.2$ ms/样本、
       $B = 256$，在 20 GB/s 与 5 GB/s 的总线带宽下求值 $R(2)$、$R(4)$
       与 $\lim_{k \to \infty} R(k)$，并找出能带来任何加速的
       最小总线带宽。
    1. 当梯度以 bf16 通信（$S$ 减半）时，在 5 GB/s 下重算 $R(4)$ 与 $\lim_{k \to \infty} R(k)$。

:begin_tab:`pytorch`
4. [code] **亲手实现环形全归约。** ●
    1. 对各持有 $S$ 字节的 $k$ 台设备，比较星形与环形两种全归约
       所移动的总字节数，以及最繁忙的设备需要发送/接收的字节数。
       预测两种情形下二者耗时之比：其一，全部 $k$ 条双向链路
       并发工作；其二，所有传输都依次共享同一条
       总线。
    1. 用 `chunk` 与显式的 `.to()` 复制在 PyTorch 中实现
       `ring_allreduce(data)`，对 $k \in \{2, 3, 4\}$ 用 `allreduce` 验证其
       正确性，并在 $k = 2$ 与 $k = 4$ 时对每设备 64M 浮点数做基准测试。
:end_tab:

:begin_tab:`jax`
4. [code] **亲手实现环形全归约。** ●
    1. 对各持有 $S$ 字节的 $k$ 台设备，比较星形与环形两种全归约
       所移动的总字节数，以及最繁忙的设备需要发送/接收的字节数。
       预测两种情形下二者耗时之比：其一，全部 $k$ 条双向链路
       并发工作；其二，所有传输都依次共享同一条
       总线。
    1. 使用 `jax.lax.ppermute` 与 `jax.lax.axis_index` 在
       `jax.shard_map` 内实现 `ring_allreduce`，对 $k \in \{2, 4\}$ 用
       `jax.lax.psum` 验证其正确性，并在每设备 64M 浮点数上
       对其做基准测试。
:end_tab:

5. **全归约中的延迟。** ● 如果一次 $n$ 字节的跳步耗时
   $\alpha_{\textrm{hop}} + n\,\beta_{\textrm{link}}$，那么 $2(k-1)$ 步的环形全归约耗时
   $$t_{\textrm{ring}} = 2(k-1)\left(\alpha_{\textrm{hop}} + \frac{S}{k}\,\beta_{\textrm{link}}\right),$$
   而二叉树形全归约（先向上求和，再在 $2\log_2 k$ 步内以 $S$ 字节向下广播）耗时
   $$t_{\textrm{tree}} = 2\log_2 k \left(\alpha_{\textrm{hop}} + S\,\beta_{\textrm{link}}\right).$$
    1. 比较两种算法的延迟项与带宽项各自随 $k$ 的缩放方式。对
       $k = 8$、$\alpha_{\textrm{hop}} = 10$ µs、总线带宽 20 GB/s，求出
       树形算法更快时的交叉消息大小 $S$，
       即树形占优的 $S$ 上界。
    1. 在 $k = 2$ 时，把半性能消息大小 $S_{1/2}$（即固定延迟恰好等于
       传输时间之处）用 $\alpha$ 与 $\beta_{\textrm{link}}$ 表示，用你在
       :numref:`subsec_mg-accounting` 中的测量结果对其求值，并与
       :numref:`sec_multi_gpu_concise` 中的梯度桶大小
       进行比较。
   :exlabel:`ex_mg-latency`

[Discussions](https://d2l.discourse.group/t/36791)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §13.5]{.kicker}

从零构建分布式集体通信与数据并行<br>**并行性分类 · 广播与全归约 · 环形全归约 · 步成本模型 · 强扩展与弱扩展**
:::
:::

::: {.slide title="第二块 GPU 究竟何时才能缩短一步？"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **算力红利：**把 $B$ 个样本的小批量切分到 $k$ 块 GPU 上，把每块 GPU 的本地前向与反向工作削减到 $B/k$ 个样本。
- **通信与启动开销税：**全部 $k$ 块 GPU 必须经 PCIe 对它们 $S$ 字节的梯度求和（$\le 32\text{ GB/s}$，而板载 DRAM 为 $1\text{ TB/s}$），且单线程主机循环要付出 $k \cdot h_{\textrm{step}}$。
- **盈亏平衡法则：**当且仅当省下的计算时间超过跨 GPU 传输加上额外的分发开销时，第二块 GPU 才能加快一步。
:::

::: {.col .fig .big}
@fig:ch13-perf-second-gpu-tradeoff
:::
:::
:::

::: {.slide title="在设备间划分训练的三种方式"}
[并行性分类]{.kicker}

![](../img/mdl-perf-splitting.svg){width=88%}

- **数据并行（DP）：**在每块 GPU 上复制完整模型（`fp32` Adam 下为 $16N$ 字节），沿批维度切分小批量，每步通过一次**全归约**交换梯度。
- **流水线与张量并行（PP / TP）：**当模型大到一张卡装不下时，按深度（层阶段）或宽度（单个权重矩阵）在 GPU 间划分模型，并在层边界上通信激活。
:::

::: {.slide title="数据并行训练步骤的剖析"}
[数据并行]{.kicker}

![](../img/mdl-perf-data-parallel.svg){width=58%}

- **每步四个阶段：**(1) 把 $B$ 个样本的小批量切分成 $k$ 个互不相交的 $B/k$ 样本分片；(2) 在每块 GPU 上独立运行前向与反向传播；(3) 通过一次**全归约**对 $k$ 份本地梯度求和；(4) 在每块 GPU 上施加相同的优化器步骤。
- **锁步权重不变性：**由于所有副本都从相同的广播参数出发、施加相同的梯度更新，它们的权重永远保持一致，无需重新广播。
:::

::: {.slide title="广播与全归约原语"}
[集体通信原语]{.kicker}

数据并行依赖 $k$ 台设备间的两种集体通信操作：

- **`broadcast(params, devices)`：**在训练开始时，把初始模型参数从设备 $0$ 一次性复制到全部 $k$ 台设备。
- **`allreduce(grads)`：**对每台设备 $j \in \{0, \ldots, k-1\}$ 的一个张量 $x_j$ 求和，并把完整的和 $\sum_{j=0}^{k-1} x_j$ 留在**每台**设备上。

@!multiple-gpus-data-parallelism-by-hand-3
:::

::: {.slide title="k 个等大分片间的精确梯度平均"}
[数学不变量]{.kicker}

::: {.cols .vc}
::: {.col}
$$\frac{1}{k} \sum_{j=1}^{k} \mathbf{g}_j \;=\; \nabla_{\boldsymbol{\theta}} \left(\frac{1}{B} \sum_{i \in \mathcal{B}} \ell_i(\boldsymbol{\theta})\right)$$

- **除以 $k$ 是必需的：**由于每台设备在 $B/k$ 个样本上计算本地均损失梯度 $\mathbf{g}_j$，而 `allreduce` 计算的是它们的**和**，除以 $k$ 才能恢复精确的全局梯度。
- **遗漏则埋下隐性错误：**忘记 $1/k$ 会静默地把学习率放大 $k$ 倍（$k\eta$），在不崩溃的情况下劣化收敛。
:::

::: {.col .fig}
@fig:ch13-perf-shard-grad-averaging
:::
:::
:::

::: {.slide title="一步梯度校验：1 块 GPU 对 2 块 GPU"}
[验证纪律]{.kicker}

在为任何多 GPU 循环计时之前，我们从完全相同的初始权重出发，在 $1$ 块 GPU 与 $2$ 块 GPU 上（使用严格的 `float32`、不做 `tf32` 舍入）对 $B = 256$ 张 Fashion-MNIST 图像各运行一次 SGD 步骤：

@!multiple-gpus-data-parallelism-by-hand-7

::: {.d2l-note .rule}
单 GPU 与双 GPU 的参数更新在 `float32` 浮点舍入（$\sim 10^{-7}$，而更新幅度 $\sim 10^{-2}$）内一致，证明我们的分片切分、损失缩放、全归约与 $1/k$ 除法都是精确的。
:::
:::

::: {.slide title="为什么星形全归约在中心设备上形成瓶颈"}
[星形对环形拓扑]{.kicker}

::: {.cols .vc}
::: {.col}
- **星形全归约（中心为 $O(kS)$）：**设备 $0$ 收集 $(k-1)$ 个大小为 $S$ 的梯度张量，求和后再散射回 $(k-1)$ 份副本（$k=4$、$S=4\text{ GB}$ 时发送/接收 $12\text{ GB}$）。
- **环形全归约（每 GPU 不足 $2S$）：**全部 $k$ 块 GPU 在 $2(k-1)$ 步内沿逻辑环流转 $S/k$ 大小的分块，各发送 $\frac{2(k-1)}{k}S$ 字节（$k=4$ 时为 $6\text{ GB}$）。
- **带宽最优：**即使 $k \to \infty$，每 GPU 的环形流量也保持在 $2S$ 以下。
:::

::: {.col .fig .big}
@fig:ch13-perf-star-vs-ring
:::
:::
:::

::: {.slide title="环形全归约：归约散射之后全局聚合"}
[环形全归约]{.kicker}

![](../img/mdl-perf-ring-allreduce.svg){width=86%}

- **两个阶段，各 $k - 1$ 步，分块大小为 $S/k$：**
  1. **归约散射（$k-1$ 跳）：**每块 GPU 把一个 $S/k$ 分块发给环上的邻居，并把收到的分块累加进本地缓冲；$k-1$ 跳之后，每块 GPU 持有**某一个互异 $1/k$ 分片的完整和**。
  2. **全局聚合（$k-1$ 跳）：**已完成的 $S/k$ 分片沿环流转、不再相加，直到每块 GPU 持有全部 $k$ 个求和后的分片。
:::

::: {.slide title="验证环形流量（< 2S）与串行跳步数"}
[环形模拟]{.kicker}

环形的 $2(k-1)$ 步中，每一步为每块 GPU 传输一个 $S/k$ 字节的分块，因此每块 GPU 发送的总字节数为 $\frac{2(k-1)}{k} S < 2S$：

@!multiple-gpus-ring-allreduce-2

- **带宽与延迟的权衡：**环形全归约对大张量是带宽最优的（$k$ 增大时流量与 $k$ 无关），但要执行 $2(k-1)$ 次串行跳步（每次都付出启动延迟 $\alpha_{\textrm{hop}}$）。对于多 GPU 上的小消息，NCCL 会切换到 $2\log_2 k$ 跳的树形算法。
:::

::: {.slide title="并行一步的延迟-带宽成本模型"}
[单步成本模型]{.kicker}

利用 Hockney 的延迟-带宽模型，每次全归约调用都要付出固定的启动延迟 $\alpha$，加上每台设备每发送一字节的传输时间 $\beta_{\textrm{link}}$（即全归约*总线带宽*的倒数）：

$$t_{\textrm{step}}(k) \;\approx\; t_{\textrm{compute}}(B/k) \;+\; c\,\alpha \;+\; \frac{2(k-1)}{k}\,S\,\beta_{\textrm{link}}$$

- **$t_{\textrm{compute}}(B/k)$：**在 $B/k$ 个样本的分片上本地的前向、反向与优化器耗时。
- **$c\,\alpha$：**每步 $c$ 次独立全归约调用的固定启动开销（$k = 1$ 时 $c = 0$）。
- **$\frac{2(k-1)}{k} S \beta_{\textrm{link}}$：**每块 GPU $S$ 字节梯度总量的字节传输时间。
- **何时 $k = 2$ 胜过 $k = 1$：**只有当 $t_{\textrm{compute}}(B) - t_{\textrm{compute}}(B/2) > c\alpha + S\beta_{\textrm{link}}$ 时，第二块 GPU 才能缩短单步耗时。
:::

::: {.slide title="测量集体通信延迟 α 与带宽 β_link"}
[链路标定]{.kicker}

我们用一个 1 浮点数（$4\text{ B}$）的全归约标定 $\alpha$，用一个 $2^{26}$ 浮点数（$268\text{ MB}$）的全归约标定 $\beta_{\textrm{link}}$，均在两块 RTX 4090 之间进行：

@!multiple-gpus-the-accounting

- **为何总线带宽远低于 $32\text{ GB/s}$：**由于消费级 RTX 4090 没有 NVLink 和 PCIe 点对点访问，每个 GPU 间传输的字节都要经由 PCIe 进入主机 DRAM，再经 PCIe 送回目标 GPU。
:::

::: {.slide title="为什么小梯度张量必须拼接"}
[信封与字节]{.kicker}

LeNet 有 $10$ 个参数张量（5 个权重、5 个偏置），共 $61{,}706$ 个 `float32` 参数（$S = 247\text{ KB}$）。逐个对它们做全归约（$c = 10$）与拼接成单个扁平向量后一次归约（$c = 1$），搬运的字节数完全相同，都是 $247\text{ KB}$：

@!multiple-gpus-latency-and-bandwidth-of-the-allreduce-1

::: {.d2l-note .rule}
**代价在信封上（$9\alpha$）：**对 $247\text{ KB}$ 的梯度，$S\beta_{\textrm{link}} \lesssim 100\,\mu\text{s}$，因此额外启动 $9$ 次全归约在启动延迟上花的时间比传输全部梯度字节还多。通信前务必融合或分桶小梯度。
:::
:::

::: {.slide title="剖析 LeNet：受开销束缚的单 GPU 步"}
[本地步剖析]{.kicker}

在全局批量大小 $B = 256$ 下对两块 GPU 上的 LeNet 计时之前，我们先在一块 GPU 上剖析它的本地计算（`communicate=False`）：

@!multiple-gpus-lenet-on-one-and-two-gpus-2

- **主机分发占主导：**GPU 在一步中忙碌的时间只占很小一部分；$B = 256$ 的 LeNet 是**受开销束缚**的，因此其单 GPU 步时间由主机启动时间 $h_{\textrm{step}}$ 而非 GPU 运算决定。
:::

::: {.slide title="单一启动器瓶颈：主机工作翻倍"}
[主机分发上限]{.kicker}

::: {.cols .vc}
::: {.col .fig}
![](../img/mdl-perf-one-launcher.svg){width=100%}
:::

::: {.col}
- **减半受开销束缚的批量毫无收益：**在 $1$ 块 GPU 上，$b = 128$ 与 $b = 256$ 耗时几乎完全相同，都是 $h_{\textrm{step}}$。
- **一个主机线程驱动 $k$ 块 GPU：**当单个 Python 循环先向 GPU 0、再向 GPU 1 分发内核时，主机启动时间按 $k \cdot h_{\textrm{step}}$ 扩展。

@!multiple-gpus-lenet-on-one-and-two-gpus-1
:::
:::
:::

::: {.slide title="预测并实测双 GPU LeNet 的减速"}
[减速的核算]{.kicker}

把 $t_{\textrm{compute}}(B/k)$ 替换为 $\max(k\,h_{\textrm{step}},\, t_{\textrm{dev}}(B/k))$，即可同时计入单线程主机分发与设备执行：

$$t_{\textrm{step}}(k) \;\approx\; \max\!\bigl(k\,h_{\textrm{step}},\; t_{\textrm{dev}}(B/k)\bigr) \;+\; c\,\alpha \;+\; \frac{2(k-1)}{k}\,S\,\beta_{\textrm{link}}$$

@!multiple-gpus-data-parallelism-by-hand-6

::: {.d2l-note .warn}
在全局批量 $B = 256$ 下，两块 GPU 比一块 GPU **慢近 $2\times$**——不是因为 $247\text{ KB}$ 的梯度交换（$\sim 0.1\text{ ms}$），而是因为单一主机启动器向两块卡分发工作需要 $2h_{\textrm{step}}$。
:::
:::

::: {.slide title="强扩展与弱扩展的约定"}
[扩展定律]{.kicker}

::: {.cols .vc}
::: {.col}
- **强扩展（固定全局批量 $B$，$b = B/k$）：**保持精确的梯度统计，目标是把单步墙钟时间缩短 $k\times$，但随 $k$ 增大，每 GPU 的计算相对通信在缩小。
- **弱扩展（固定每 GPU 批量 $b$，$B = kb$）：**保持每 GPU 计算量不变以获得 $k\times$ 吞吐量（$\text{examples/s}$），前提是不超过临界批量 $b_{\textrm{noise}}$。
:::

::: {.col .fig .big}
@fig:ch13-perf-strong-vs-weak-scaling
:::
:::
:::

::: {.slide title="用更大的小批量越过扩展阈值"}
[摊销开销]{.kicker}

把每 GPU 批量大小 $b$ 从 $256 \to 4{,}096 \to 32{,}768$ 逐步增大，使设备执行时间 $t_{\textrm{dev}}(b)$ 越过 $2h_{\textrm{step}}$ 与梯度交换 $\alpha + S\beta_{\textrm{link}}$：

@!multiple-gpus-larger-minibatches

- **三个不同的区域：**$b = 256$ 时 $t_{\textrm{dev}} \ll h_{\textrm{step}}$（无收益）；$b = 4{,}096$ 时 $t_{\textrm{dev}}$ 开始超过 $h_{\textrm{step}}$；$b = 32{,}768$ 时设备计算压倒主机分发与 $247\text{ KB}$ 全归约，在两块 GPU 上取得 **$\sim 2\times$（$1.97\text{--}1.98\times$）的弱扩展加速**。
:::

::: {.slide title="概念检验：全归约流量与多 GPU 加速"}
[检验你的理解]{.kicker}

用我们的多 GPU 成本模型回答两个具体的扩展问题：

1. 一个 1B 参数的 GPT（$N = 10^9$，`float32` 梯度 $S = 4\text{ GB}$）在 $k = 8$ 块 GPU 上训练。在**星形全归约**与**环形全归约**下，最忙的 GPU 每步各发送多少字节？
2. 假设 1B GPT 的一步以每 GPU $35\text{ TFLOP/s}$ 的实测速率（`bfloat16`）在全局上处理 $32{,}768$ 个词元（$6N\text{ FLOPs/token}$）。在不重叠通信的情况下，当 GPU 间总线带宽为 (a) $10\text{ GB/s}$ 对 (b) $2.5\text{ GB/s}$ 时，$k = 2$ 块 GPU 相对 $1$ 块 GPU 的强扩展加速是多少？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **星形中枢发送 $(k-1)S = 7 \times 4 = \mathbf{28\text{ GB}}$**（并接收 $28\text{ GB}$）。**环形每块 GPU 发送 $\frac{2(k-1)}{k}S = \frac{14}{8} \times 4 = \mathbf{7\text{ GB}}$**（单设备峰值流量降低 $4\times$，严格 $< 2S = 8\text{ GB}$）。
2. **1 GPU 计算时间：**$\frac{6 \times 10^9 \times 32{,}768}{3.5 \times 10^{13}} \approx \mathbf{5.6\text{ s}}$。**2 GPU 计算时间：**$2.8\text{ s}$，加上 $S\beta_{\textrm{link}}$（$k=2$ 发送 $\frac{2(1)}{2}S = 4\text{ GB}$）：
   - **(a) $10\text{ GB/s}$ 时：**$t_{\textrm{comm}} = 0.4\text{ s} \implies t_{\textrm{step}}(2) = 3.2\text{ s} \implies \textrm{Speedup} = 5.6 / 3.2 = \mathbf{1.75\times}$。
   - **(b) $2.5\text{ GB/s}$ 时：**$t_{\textrm{comm}} = 1.6\text{ s} \implies t_{\textrm{step}}(2) = 4.4\text{ s} \implies \textrm{Speedup} = 5.6 / 4.4 = \mathbf{1.27\times}$。
:::
:::

::: {.slide title="小结：集体通信、环形全归约与成本模型"}
[要点回顾]{.kicker}

| 概念 / 机制 | 数学形式 / 规则 | 数值 / 行为 | 在多 GPU 训练中的作用 |
| :--- | :--- | :--- | :--- |
| **数据并行** | $\mathbf{g} = \frac{1}{k}\sum_{j=1}^k \mathbf{g}_j$ | 在 $k$ 块 GPU 上复制 $16N$ 状态 | 把批量 $B$ 切成 $k$ 份 $B/k$ 分片；每步求和梯度一次 |
| **单步校验** | $\|\Delta \boldsymbol{\theta}_{k=2} - \Delta \boldsymbol{\theta}_{k=1}\|_\infty$ | 真 `fp32` 下 $\le 10^{-7}$ | 捕捉遗漏的 $1/k$ 除法或分片切分错误 |
| **环形全归约** | 归约散射 + 全局聚合 | 每块 GPU $\frac{2(k-1)}{k}S < 2S$ 字节 | 在 $2(k-1)$ 跳内把流量均匀分布到 $k$ 块 GPU |
| **步成本模型** | $\max(kh_{\textrm{step}}, t_{\textrm{dev}}) + c\alpha + \frac{2(k-1)}{k}S\beta_{\textrm{link}}$ | $\beta_{\textrm{link}} = 1 / \textrm{bus BW}$ | 预测增加 GPU 何时加快或拖慢单步 |
| **梯度融合** | 把 $c$ 个张量拼接 $\to 1$ 个缓冲 | 节省 $(c - 1)\alpha$ 延迟 | 消除小梯度的逐张量启动开销 |
| **强扩展与弱扩展** | 固定 $B$ 对固定 $b = B/k$ | 加速比 $t(1)/t(k)$ 对 $k t(1)/t(k)$ | 区分更快的单步与更高的总吞吐量 |
:::
