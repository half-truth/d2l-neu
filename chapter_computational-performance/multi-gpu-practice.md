# 实践中的数据并行
:label:`sec_multi_gpu_concise`

在 :numref:`sec_multi_gpu` 中，我们手写的数据并行循环在两块 GPU 上
反而拖慢了 LeNet，原因有二：单个 Python 线程顺序地向
两块 GPU 分发内核，而 allreduce 要等到整个反向传播
结束才开始，尽管最后几层的梯度早已就绪。

生产级数据并行工具消除了这两个瓶颈：它们要么为每个 GPU 运行一个
宿主进程，
要么在所有 GPU 上编译单个分片程序，并把梯度分组放进*桶*（bucket），每个桶在反向传播过程中一经填满，其 allreduce 便立即
开始。为了测试有多少梯度交换可以隐藏在反向传播计算之后，我们把 LeNet 换成
在 $64 \times 64$ Fashion-MNIST 图像上的 ResNet-18（每幅图像 2.2G 乘加，其 45 MB
梯度的每一字节约合 300 次训练 FLOPs，让一块 RTX 4090 在 256 张图像的每一步上忙碌
约 100 ms）。我们通过一步检验验证并行步骤
所计算的内容，并在一、二、四块 GPU 上对照我们的代价
模型测量弱扩展与强扩展。

```{.python .input #multi-gpu-practice-setup}
%%tab jax
# JAX and NCCL read these settings once, when they start, so this cell runs
# before the imports. XLA overlaps a collective with computation only when
# its latency-hiding scheduler is on. The 'vmm' allocator reserves nothing
# up front and maps each array into one contiguous range, where JAX's
# default allocator reserves most of every GPU at start-up and carves every
# array out of that block: one step below needs about 10 GB in one piece
# after many smaller arrays have come and gone, and a later cell starts a
# second JAX process on the same GPUs.
# On GPUs without peer-to-peer access, such as ours, set
# NCCL_LOCAL_REGISTER=0 in the environment before starting: NCCL's buffer
# registration fails there and prints a warning at every collective.
import os
os.environ.setdefault('XLA_PYTHON_CLIENT_ALLOCATOR', 'vmm')
os.environ['XLA_FLAGS'] = (os.environ.get('XLA_FLAGS', '') +
                           ' --xla_gpu_enable_latency_hiding_scheduler=true')
```

```{.python .input #multi-gpu-practice-multi-gpu-in-practice}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #multi-gpu-practice-multi-gpu-in-practice}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #multi-gpu-practice-multi-gpu-in-practice-1}
%%tab jax
import json
import re
import subprocess
import sys
from jax.sharding import NamedSharding, PartitionSpec as P
```

```{.python .input #multi-gpu-practice-multi-gpu-in-practice-1}
%%tab pytorch
import json
import os
import random
import sys
```

## 生产级数据并行
:label:`subsec_mgp-production`

### 执行模型

每个现代框架都用以下两种*单程序、
多数据*（SPMD）设计之一来驱动 $k$ 块 GPU：

1. **多进程（$k$ 个副本 + 集合通信库）：** 启动器启动 $k$
   个独立的 Python 进程——每块 GPU 一个，各自在
   $\{0, \ldots, k-1\}$ 中有自己的*秩*（rank）和自己的
   CPU 线程——并通过 NCCL 同步梯度。任何
   Python 代码都可以在每个进程中运行。
2. **编译器划分的单程序：** 用户编写单设备
   的训练步骤，并在设备网格上标注其输入的分片方式；
   编译器对计算进行划分，并自动插入和调度
   集合通信操作 :cite:`Xu.Lee.Chen.ea.2021`。

:begin_tab:`pytorch`
PyTorch 采用多进程设计：`torchrun` 启动 $k$ 个进程，并由
`DistributedDataParallel`（DDP）包装模型。由于 notebook 是
单进程的，我们的辅助函数 `torchrun` 会把一个自包含的脚本写入
临时文件，运行 `torchrun --standalone --nproc-per-node=k`，
并解析每个秩的 JSON 输出。
:end_tab:

:begin_tab:`jax`
JAX 采用编译器划分的设计：`nnx.jit` 编译单设备的
训练步骤，而把复制的参数（`P()`）与按批分片的输入
（`P('data')`）并列放置，会使 Shardy/GSPMD 划分器自动
插入梯度 allreduce。
:end_tab:

```{.python .input #multi-gpu-practice-one-program-per-gpu}
%%tab pytorch
#@save
import glob
import subprocess
import tempfile

def torchrun(script, nproc, *args, env=None):  #@save
    """Run Python source in nproc processes; return their JSON lines."""
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'script.py')
        with open(path, 'w') as f:
            f.write(script)
        launcher = os.path.join(os.path.dirname(sys.executable), 'torchrun')
        # Each process prints to a file of its own (--redirects 1), so that
        # the lines of different processes cannot interleave
        run = subprocess.run(
            [launcher, '--standalone', f'--nproc-per-node={nproc}',
             '--log-dir', tmp, '--redirects', '1', path, *map(str, args)],
            capture_output=True, text=True, env={**os.environ, **(env or {})})
        if run.returncode != 0:
            raise RuntimeError(run.stderr[-3000:])
        logs = sorted(glob.glob(f'{tmp}/*/attempt_0/*/stdout.log'),
                      key=lambda log: int(log.split(os.sep)[-2]))  # By rank
        return [json.loads(line) for log in logs for line in open(log)
                if line.startswith('{')]

def init_distributed():  #@save
    """Join the process group of torchrun; return the rank, the number of
    processes, and the GPU of this process."""
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    torch.cuda.set_device(device)
    torch.distributed.init_process_group('nccl', device_id=device)
    return (torch.distributed.get_rank(), torch.distributed.get_world_size(),
            device)
```

### 反向传播与通信的重叠

生产级框架按逆层序（即反向传播产生它们的顺序）
把梯度打包成几十 MB 的*桶*，并在每个桶的最后一个梯度
一就绪时就启动该桶的异步 allreduce
:cite:`Li.Zhao.Varma.ea.2020`（:numref:`fig_ddp_overlap`）。

![上：allreduce 等待整个反向传播。下：
梯度被分组进桶中，反向传播一产生每个桶，
其 allreduce 就立即开始。
只有最后一个桶在反向传播结束后才运行，
而前面的桶只有在反向传播仍在进行时
各自的 allreduce 就能完成的情况下
才会被隐藏。](../img/mdl-perf-ddp-overlap.svg)
:label:`fig_ddp_overlap`

桶的大小是在每次调用的延迟 $\alpha$ 与重叠之间的权衡：小桶要
多次支付 $\alpha$，而单个大桶则要等到
反向传播结束才能开始。在理想的*桶模型*重叠下——即假设
GPU 间链路足够快，能在下一个桶填满前完成每个桶的 allreduce，
且通信不会拖慢并发的反向传播内核——那么除最后一个桶外，
所有桶都隐藏在反向传播之后。

:begin_tab:`pytorch`
DDP 在 1 MiB 时关闭第一个桶，其后每 25 MiB 关闭一个桶
（`bucket_cap_mb`）。对于 ResNet-18 的 45 MB 梯度，DDP 形成三个
约 9、26、9 MB 的桶（最后的 9 MB 桶存放最初的浅层，
其梯度最后算出）。
:end_tab:

:begin_tab:`jax`
XLA 将梯度 allreduce 合并到 30 MiB 的阈值
（`--xla_gpu_all_reduce_combine_threshold_bytes`），把 ResNet-18 的 45 MB
梯度打包成两对异步的 `all-reduce-start` / `all-reduce-done`，
与反向传播计算并发调度。
:end_tab

### 训练步骤

我们定义 :numref:`sec_resnet` 中的小图像
ResNet-18（供 :numref:`chap_cv` 使用，已 `#@save`），
并统计其梯度字节数 $S$（fp32 下为 45 MB）：

```{.python .input #multi-gpu-practice-ddp-really-run-1}
%%tab pytorch
def resnet18(num_classes, in_channels=1):  #@save
    """ResNet-18 for small images: a 3x3 stem without max-pooling, He
    initialization."""
    def stage(num_channels, first=False):
        return [d2l.Residual(num_channels, use_1x1conv=not first,
                             strides=1 if first else 2),
                d2l.Residual(num_channels)]
    net = nn.Sequential(
        # No stem bias: the batch normalization after the conv removes it
        nn.Conv2d(in_channels, 64, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(64), nn.ReLU(),
        *stage(64, first=True), *stage(128), *stage(256), *stage(512),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(512, num_classes))
    with torch.no_grad():  # Create the lazy parameters of the blocks
        net.eval()(torch.zeros(1, in_channels, 32, 32))
    for m in net.modules():  # He initialization, zero biases
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
            if m.bias is not None:
                nn.init.zeros_(m.bias)
    return net.train()
```

```{.python .input #multi-gpu-practice-ddp-really-run-1}
%%tab jax
def resnet18(num_classes, in_channels=1, *, rngs):  #@save
    """ResNet-18 for small images: a 3x3 stem without max-pooling, He
    initialization."""
    he = nnx.initializers.variance_scaling(2.0, 'fan_in', 'normal')
    def stage(num_channels, in_channels, first=False):
        return [d2l.Residual(num_channels, use_1x1conv=not first,
                             strides=1 if first else 2,
                             in_channels=in_channels, rngs=rngs),
                d2l.Residual(num_channels, in_channels=num_channels,
                             rngs=rngs)]
    return nnx.Sequential(
        # No stem bias: the batch normalization after the conv removes it.
        # Running averages decay 0.9, two-pass variance
        nnx.Conv(in_channels, 64, (3, 3), padding='same', use_bias=False,
                 kernel_init=he, rngs=rngs),
        nnx.BatchNorm(64, momentum=0.9, use_fast_variance=False, rngs=rngs),
        nnx.relu,
        *stage(64, 64, first=True), *stage(128, 64), *stage(256, 128),
        *stage(512, 256),
        lambda X: X.mean(axis=(1, 2)),  # Global average pooling
        nnx.Linear(512, num_classes, kernel_init=he, rngs=rngs))
```

接下来，我们加载 Fashion-MNIST，并计算 ResNet-18 的
参数量 `num_params` 与 fp32 梯度量 `S`：

:end_tab:
:begin_tab:`pytorch`
我们还计算 DDP 在启动 allreduce
前打包出的逆序 1 MiB 与 25 MiB 梯度 `buckets`。
:end_tab

```{.python .input #multi-gpu-practice-the-training-step-1}
%%tab pytorch
d2l.FashionMNIST()                   # Download once, before any process runs
net = resnet18(10)
num_params = d2l.num_params(net)
S = 4 * num_params                   # Gradient bytes in fp32
# DDP's buckets: the gradients in the order in which the backward pass
# produces them, the reverse of the parameters', the first bucket closed
# at 1 MiB and every later one at 25 MiB
buckets, size = [], 0
for p in reversed(list(net.parameters())):
    size += 4 * p.numel()
    if size >= (25 if buckets else 1) * 2**20:
        buckets, size = buckets + [size], 0
buckets += [size] if size else []
last_bucket = buckets[-1]            # Bytes of the bucket sent last
print(f'{num_params / 1e6:.1f}M parameters, S = {S / 1e6:.0f} MB in buckets '
      f'of {", ".join(f"{b / 1e6:.1f}" for b in buckets)} MB')
```

```{.python .input #multi-gpu-practice-the-training-step-1}
%%tab jax
data = d2l.FashionMNIST()
X_train = jax.image.resize(data.train[0][..., None] / np.float32(255),
                           (len(data.train[0]), 64, 64, 1), 'bilinear')
y_train = jnp.asarray(data.train[1], jnp.int32)
num_params = d2l.num_params(resnet18(10, rngs=nnx.Rngs(d2l.get_key())))
S = 4 * num_params                   # Gradient bytes in fp32
print(f'{num_params / 1e6:.1f}M parameters, S = {S / 1e6:.0f} MB')
```

现在我们在 $64 \times 64$ 的 Fashion-MNIST
图像上定义数据并行训练步骤：

:end_tab:
:begin_tab:`pytorch`
`TRAIN_DDP` 将 `resnet18` 包装进 `DDP`，并跨进程对 `train_step` 计时
（可选 `model.no_sync()` 与内核剖析）。
:end_tab

:end_tab:
:begin_tab:`jax`
`setup` 在 `'data'` 网格上复制模型与数据集，
`train_step` 在分片的小批量索引 `idx` 上运行经过 jit 的 SGD 更新。
:end_tab

```{.python .input #multi-gpu-practice-ddp-really-run-2}
%%tab pytorch
TRAIN_DDP = r'''
import contextlib, json, sys, torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from d2l import torch as d2l

rank, k, device = d2l.init_distributed()
torch.backends.cudnn.benchmark = True  # Tune convolutions for fixed shapes
# b examples per GPU and step; sync=0 skips the gradient allreduce, and
# profile=1 also reports the device time per step of NCCL and other kernels
b, num_steps, seed, sync, profile = map(int, sys.argv[1:])
torch.manual_seed(seed)                # The same permutations everywhere

data = d2l.FashionMNIST().train        # A copy on every GPU, at 64 x 64
X = F.interpolate(data.data.to(device)[:, None] / 255, 64, mode='bilinear')
y = data.targets.to(device)
model = DDP(d2l.resnet18(10).to(device), device_ids=[device])
opt = torch.optim.SGD(model.parameters(), lr=0.1)

def minibatches():
    """This process's b examples of every global minibatch of k * b."""
    while True:
        perm = torch.randperm(len(y), device=device)
        for s in range(len(y) // (k * b)):
            yield perm[(s * k + rank) * b:][:b]

def train_step(i):
    opt.zero_grad(set_to_none=True)
    # Under no_sync, which must enclose the forward pass as well, each GPU
    # keeps its own gradient
    with model.no_sync() if not sync else contextlib.nullcontext():
        F.cross_entropy(model(X[i]), y[i]).backward()
    opt.step()

batches = minibatches()
t = d2l.Benchmark(lambda: train_step(next(batches)), warmup=10,
                  repeats=num_steps).time
result = {'rank': rank, 'step_time': t}
if profile:
    kernels = d2l.kernel_times(lambda: train_step(next(batches)))
    result['comm'] = sum(ms for name, ms in kernels.items() if 'nccl' in name)
    result['compute'] = sum(kernels.values()) - result['comm']
print(json.dumps(result))
dist.destroy_process_group()
'''
```

```{.python .input #multi-gpu-practice-jax-annotate-the-layout-the-compiler-writes-the-collectives-1}
%%tab jax
def setup(k, key):
    """ResNet-18 with SGD and the training set, replicated on k GPUs."""
    mesh = jax.make_mesh((k,), ('data',), devices=jax.devices()[:k],
                         axis_types=(jax.sharding.AxisType.Auto,))
    replicated = NamedSharding(mesh, P())
    model = resnet18(10, rngs=nnx.Rngs(key))
    opt = nnx.Optimizer(model, optax.sgd(0.1), wrt=nnx.Param)
    for m in (model, opt):
        nnx.update(m, jax.device_put(nnx.state(m), replicated))
    return mesh, model, opt, jax.device_put((X_train, y_train), replicated)

def minibatches(mesh, batch_size):
    """Indices of random minibatches, split across the GPUs of the mesh."""
    rng, n = np.random.default_rng(), len(y_train)
    while True:
        perm = rng.permutation(n)
        for i in range(0, n - batch_size + 1, batch_size):
            yield jax.device_put(perm[i:i + batch_size],
                                 NamedSharding(mesh, P('data')))

@nnx.jit
def train_step(model, opt, X, y, idx):
    """One SGD step on the examples idx, written for a single device."""
    def loss_fn(model):
        return optax.softmax_cross_entropy_with_integer_labels(
            model(X[idx]), y[idx]).mean()
    loss, grads = nnx.value_and_grad(loss_fn)(model)
    opt.update(model, grads)
    return loss
```

### 一步检验

与 LeNet 不同，ResNet-18 包含批量归一化
（:numref:`sec_batch_norm`），
它用小批量的均值和方差对每个通道做归一化。当一个
256 个样本的小批量被分到两块 GPU 上时，每块 GPU 是按自己
128 个样本的分片统计量归一化（等价于在单块 GPU 上对两个
128 个样本的微批次做梯度累加），还是各 GPU 跨
显卡同步全局的 256 样本统计量？让我们把双 GPU 的更新与
这两个单 GPU 参照都对比一下。

```{.python .input #multi-gpu-practice-jax-annotate-the-layout-the-compiler-writes-the-collectives-5}
%%tab pytorch
CHECK_DDP = r'''
import copy, json, sys, torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from d2l import torch as d2l

rank, k, device = d2l.init_distributed()
torch.backends.cudnn.allow_tf32 = False  # Full fp32 convolutions
torch.manual_seed(int(sys.argv[1]))      # The same model and data everywhere
X = torch.rand(256, 1, 64, 64, device=device)
y = torch.randint(0, 10, (256,), device=device)
model = d2l.resnet18(10).to(device)
ref = copy.deepcopy(model)               # An unwrapped copy for one GPU

def update(net, shards):
    """Parameter change of one SGD step on the mean loss over the shards."""
    before = [p.detach().clone() for p in net.parameters()]
    for X_j, y_j in shards:
        (F.cross_entropy(net(X_j), y_j) / len(shards)).backward()
    with torch.no_grad():
        for p, b in zip(net.parameters(), before):
            p -= 0.1 * p.grad
    return [p.detach() - b for p, b in zip(net.parameters(), before)]

ddp = update(DDP(model, device_ids=[device]),
             [(X.chunk(k)[rank], y.chunk(k)[rank])])
if rank == 0:
    gap = lambda u: max((a - b).abs().max().item() for a, b in zip(ddp, u))
    halves = update(copy.deepcopy(ref), list(zip(X.chunk(k), y.chunk(k))))
    print(json.dumps({'largest': max(u.abs().max().item() for u in ddp),
                      'full': gap(update(ref, [(X, y)])),
                      'halves': gap(halves)}))
dist.destroy_process_group()
'''
if d2l.num_gpus() >= 2:
    r = d2l.torchrun(CHECK_DDP, 2, random.getrandbits(32))[0]
    print(f"largest update {r['largest']:.1e}\n"
          f"largest difference from one GPU on all 256: {r['full']:.1e}\n"
          f"largest difference from one GPU on two accumulated halves: "
          f"{r['halves']:.1e}")
```

```{.python .input #multi-gpu-practice-jax-annotate-the-layout-the-compiler-writes-the-collectives-5}
%%tab jax
key = d2l.get_key()                   # One initialization for every step
idx = np.random.default_rng().permutation(len(y_train))[:256]

def update(k, idx):
    """Parameter change of one step on k GPUs on the examples idx."""
    mesh, model, opt, (X, y) = setup(k, key)
    before = jax.tree.map(np.asarray, nnx.state(model, nnx.Param))
    train_step(model, opt, X, y,
               jax.device_put(idx, NamedSharding(mesh, P('data'))))
    return jax.tree.leaves(jax.tree.map(lambda p, b: np.asarray(p) - b,
                                        nnx.state(model, nnx.Param), before))

with jax.default_matmul_precision('highest'):  # Full fp32 convolutions
    two = update(min(2, jax.device_count()), idx)
    full = update(1, idx)
    # For SGD, the mean of the steps on the two halves is the step on
    # their accumulated gradients
    halves = [(a + b) / 2 for a, b in zip(*(update(1, half)
                                            for half in np.split(idx, 2)))]
gap = lambda u: max(np.abs(a - b).max() for a, b in zip(two, u))
print(f'largest update {max(np.abs(u).max() for u in two):.1e}\n'
      f'largest difference from one GPU on all 256: {gap(full):.1e}\n'
      f'largest difference from one GPU on two accumulated halves: '
      f'{gap(halves):.1e}')
```

:end_tab:
:begin_tab:`pytorch`
默认情况下，PyTorch DDP 用每个 GPU 自己的本地分片
统计量对其分片做归一化——与两个累加的半批匹配到约 $10^{-7}$，
而与全批统计量相差百分之几（转换成
`nn.SyncBatchNorm` 可以同步全局统计量，代价是额外的
集合通信；习题 :exref:`ex_mgp-syncbn`）。
:end_tab

:end_tab:
:begin_tab:`jax`
因为批维度在 `Auto`
模式下沿 `'data'` 网格轴分片，
XLA 的划分器会在整个小批量上全局计算批归一化的均值与方差
——与单 GPU 的 256 样本步骤相匹配，并在两个大梯度缓冲区之外，
为每通道的批归一化统计量
插入小的 allreduce：
:end_tab

```{.python .input #multi-gpu-practice-a-one-step-check-1}
%%tab jax
def allreduce_megabytes(compiled):  #@save
    """Megabytes of fp32 results of each allreduce in a compiled program,
    in the order in which the program runs them."""
    sizes = []
    for line in compiled.as_text().splitlines():
        # A synchronous all-reduce, or the -done half of an asynchronous
        # pair, whose result type lists the summed arrays only
        if re.search(r' all-reduce(-done)?\(', line):
            result = line.split(' = ')[1].split(' all-reduce')[0]
            sizes.append(sum(4 * math.prod(map(int, dims.split(',')))
                             for dims in re.findall(r'f32\[([\d,]+)\]',
                                                    result)) / 1e6)
    return sizes
```

:end_tab:
:begin_tab:`jax`
在多 GPU 网格上编译 `train_step` 并应用 `allreduce_megabytes`，
可以看到两个大的梯度 allreduce（`big`，最后一个缓冲区记录为
`last_bucket`），以及每通道批归一化的小 allreduce：
:end_tab

```{.python .input #multi-gpu-practice-jax-annotate-the-layout-the-compiler-writes-the-collectives-3}
%%tab jax
mesh, model, opt, (X, y) = setup(jax.device_count(), d2l.get_key())
idx = next(minibatches(mesh, 256 * mesh.size))
compiled = train_step.lower(model, opt, X, y, idx).compile()
sizes = allreduce_megabytes(compiled)  # One entry per allreduce
big = [m for m in sizes if m > 1]      # Gradient buffers, above 1 MB
last_bucket = 1e6 * big[-1]            # Bytes of the buffer sent last
print(f'{len(sizes)} allreduces: {len(big)} of '
      f'{" and ".join(f"{m:.1f}" for m in big)} MB, the other '
      f'{len(sizes) - len(big)} of {sum(sizes) - sum(big):.2f} MB together')
```

## 四块 GPU 上的扩展
:label:`subsec_mgp-scaling`

现在我们在 $k \in \{1, 2, 4\}$ 块 GPU 上测量弱扩展（每 GPU
256 个样本）与强扩展（全局
512 个样本）。

```{.python .input #multi-gpu-practice-jax-annotate-the-layout-the-compiler-writes-the-collectives-4}
%%tab pytorch
def step_time(k, b, num_steps=50):
    """Seconds per DDP step on k GPUs with b examples per GPU."""
    ranks = d2l.torchrun(TRAIN_DDP, k, b, num_steps, random.getrandbits(32),
                         1, 0)          # Allreduce the gradients, no profile
    return max(r['step_time'] for r in ranks)
```

```{.python .input #multi-gpu-practice-jax-annotate-the-layout-the-compiler-writes-the-collectives-4}
%%tab jax
def stepper(k, b):
    """One data-parallel step on k GPUs with b examples per GPU, as a
    function without arguments."""
    mesh, model, opt, (X, y) = setup(k, d2l.get_key())
    batches = minibatches(mesh, k * b)
    return lambda: train_step(model, opt, X, y, next(batches))

def step_time(k, b, num_steps=50):
    """Seconds per data-parallel step on k GPUs with b examples per GPU."""
    return d2l.Benchmark(stepper(k, b), warmup=10, repeats=num_steps).time
```

首先，我们通过 NCCL 在一次纯粹的 256 MB allreduce 上
测量 $\beta_\textrm{link}$，并比较弱扩展下
暴露通信时间
$t_{\textrm{step}}(k) - t_{\textrm{step}}(1)$ 的两种预测：

1. **无重叠：** $S = 45$ MB 的整个环形 allreduce 都暴露在外
   （$\frac{2(k-1)}{k} S \beta_\textrm{link}$）。
2. **完全桶重叠：** 反向传播结束后只有最后的桶/缓冲区
   （$last\_bucket$）暴露在外。

```{.python .input #multi-gpu-practice-communication-predicted-and-measured-1}
%%tab pytorch
ALLREDUCE = r'''
import json, torch
import torch.distributed as dist
from d2l import torch as d2l

_, _, device = d2l.init_distributed()
x = torch.zeros(2**26, device=device)   # 64M floats: 256 MB
t = d2l.Benchmark(lambda: dist.all_reduce(x), repeats=10).time
print(json.dumps({'beta_link': t / x.nbytes}))  # Each GPU sends S at k = 2
dist.destroy_process_group()
'''
def allreduce_beta(env=None):
    """beta_link of a bare 256 MB allreduce on two GPUs: the seconds
    per byte that each GPU sends."""
    return max(r['beta_link'] for r in d2l.torchrun(ALLREDUCE, 2, env=env))
```

```{.python .input #multi-gpu-practice-communication-predicted-and-measured-1}
%%tab jax
ALLREDUCE = r'''
import json, jax
from jax import numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
from d2l import jax as d2l

mesh = jax.make_mesh((2,), ('data',), devices=jax.devices()[:2])
x = jnp.zeros((2, 2**26), device=NamedSharding(mesh, P('data')))  # 256 MB
psum = jax.jit(jax.shard_map(lambda x: jax.lax.psum(x, 'data'), mesh=mesh,
                             in_specs=P('data'), out_specs=P('data')))
t = d2l.Benchmark(lambda: psum(x), repeats=10).time
print(json.dumps({'beta_link': t / (x.nbytes / mesh.size)}))  # S per GPU
'''
def allreduce_beta(env=None):
    """beta_link of a bare 256 MB allreduce on two GPUs: the seconds
    per byte that each GPU sends."""
    run = subprocess.run([sys.executable, '-c', ALLREDUCE], check=True,
                         capture_output=True, text=True,
                         env={**os.environ, **(env or {})})
    return json.loads(run.stdout.splitlines()[-1])['beta_link']
```

调用 `allreduce_beta()` 得到实测链路代价 `beta_link`，据此我们
在无重叠（$2(k-1)S\beta_\textrm{link}/k$）与完全重叠
（`last_bucket`）两种模型下，
计算 $k \in \{2, 4\}$ 块 GPU 的 `exposed[k]`：

```{.python .input #multi-gpu-practice-ddp-really-run-5}
%%tab pytorch, jax
if d2l.num_gpus() >= 2:
    beta_link = allreduce_beta()
    print(f'bus bandwidth = {1e-9 / beta_link:.2f} GB/s '
          f'(beta_link = {1e9 * beta_link:.2f} ns/byte)')
    exposed = {}                   # Predicted exposed seconds per step
    for k in (2, 4):
        ring = 2 * (k - 1) / k     # Bytes that each GPU sends, per byte of S
        exposed[k] = (ring * S * beta_link, ring * last_bucket * beta_link)
        print(f'k={k}: exposed {1e3 * exposed[k][0]:.0f} ms without overlap '
              f'({ring:.1f} S beta_link), {1e3 * exposed[k][1]:.0f} ms with '
              f'full overlap (last bucket)')
```

现在我们对每 GPU 256 个样本（`step_time(k, 256)`）
在 $k \in \{1, 2, 4\}$ 块 GPU 上做弱扩展基准测试，并将实测吞吐量、
扩展效率与暴露开销 `weak[k] - weak[1]` 与两种预测对比：

```{.python .input #multi-gpu-practice-ddp-really-run-3}
%%tab pytorch, jax
ks = [k for k in (1, 2, 4) if k <= d2l.num_gpus()]
weak = {k: step_time(k, 256) for k in ks}
for k in ks:
    print(f'{k} GPU(s): {k * 256 / weak[k]:5.0f} examples/s, speedup '
          f'{k * weak[1] / weak[k]:.2f}, efficiency {weak[1] / weak[k]:.0%}')
    if k > 1:  # Predicted: the one-GPU step plus the exposed communication
        none, full = (weak[1] / (weak[1] + e) for e in exposed[k])
        print(f'{"":10s}predicted {none:.0%} without overlap, {full:.0%} '
              f'with full overlap; exposed {1e3 * (weak[k] - weak[1]):.0f} ms')
```

在约 2.4 GB/s 的总线带宽下，45 MB 的无重叠 allreduce 在
两块 GPU 上约需 18 ms，四块约需 28 ms。在我们的弱扩展测量中，
四块 GPU 达到单 GPU 吞吐量的 $3.1\text{--}3.3\times$（77–83% 扩展
效率）——与*无重叠*预测十分相符，而远低于完全重叠的桶预测。

在强扩展下（固定的 512 样本全局批量，因此 $k$ 块 GPU 中的
每块处理 $512/k$ 个样本，而通信量保持不变），
效率在 $k = 4$ 时进一步下降：

```{.python .input #multi-gpu-practice-ddp-really-run-4}
%%tab pytorch, jax
strong = {k: step_time(k, 512 // k) for k in ks}
for k in ks:
    print(f'{k} GPU(s), {512 // k} examples each: speedup '
          f'{strong[1] / strong[k]:.2f}, efficiency '
          f'{strong[1] / strong[k] / k:.0%}')
d2l.plot(ks, [ks, [k * weak[1] / weak[k] for k in ks],
              [strong[1] / strong[k] for k in ks]], 'GPUs', 'speedup',
         legend=['linear', 'weak (256 per GPU)', 'strong (512 in all)'],
         fmts=('k:', '-o', '--s'))
```

### 桶模型的假设

为什么重叠隐藏的通信如此之少？桶模型假设：
(1) 每个桶的 allreduce 在反向传播期间启动；(2) NCCL 以
其纯基准测试的速率运行；以及 (3) 当 NCCL 与之并运行时，
反向传播计算内核不会变慢。对 GPU 0 在三种配置（1 块 GPU、
无通信的 2 块 GPU、有通信的 2 块 GPU）下进行剖析，
检验全部三个假设：

```{.python .input #multi-gpu-practice-predicted-and-measured-communication-2}
%%tab pytorch
def profile_step(k, b, communicate=True):
    """Seconds per DDP step on k GPUs with b examples per GPU, and device
    milliseconds per step on GPU 0 of computation and of NCCL's kernels;
    without communication, every GPU steps on its own shard's gradient."""
    ranks = d2l.torchrun(TRAIN_DDP, k, b, 50, random.getrandbits(32),
                         int(communicate), 1)
    return (max(r['step_time'] for r in ranks), ranks[0]['compute'],
            ranks[0]['comm'])
```

```{.python .input #multi-gpu-practice-predicted-and-measured-communication-2}
%%tab jax
def local_stepper(k, b):
    """The step of `stepper` without communication: inside shard_map every
    GPU sees only its shard, normalizes it with the shard's own batch
    statistics, and steps on its own shard's gradient."""
    mesh, model, opt, (X, y) = setup(k, d2l.get_key())
    batches = minibatches(mesh, k * b)
    graphdef, state = nnx.split((model, opt))
    def local(state, X, y, idx):
        model, opt = nnx.merge(graphdef, state)
        train_step(model, opt, X, y, idx)
        return nnx.state((model, opt))
    # With check_vma=False autodiff adds no sum over the GPUs, and the
    # copies, which then drift apart, are returned as if they were equal
    local = jax.jit(jax.shard_map(local, mesh=mesh, check_vma=False,
                                  in_specs=(P(), P(), P(), P('data')),
                                  out_specs=P()))
    def step():
        nonlocal state
        state = local(state, X, y, next(batches))
        return state
    return step

def profile_step(k, b, communicate=True):
    """Seconds per step on k GPUs with b examples per GPU, and device
    milliseconds per step on GPU 0 of computation and of NCCL's kernels:
    the two gradient allreduces and the small allreduces of the batch
    normalization statistics."""
    step = stepper(k, b) if communicate else local_stepper(k, b)
    t = d2l.Benchmark(step, warmup=10, repeats=50).time
    kernels = d2l.kernel_times(step)
    comm = sum(ms for name, ms in kernels.items() if 'nccl' in name.lower())
    return t, sum(kernels.values()) - comm, comm
```

在每 GPU $b = 256$ 个样本下、跨三种配置
（一块 GPU、无梯度同步的两块 GPU、有 allreduce 的
两块 GPU）运行 `profile_step`，把墙钟步时分解为设备计算与
NCCL 内核时间：

```{.python .input #multi-gpu-practice-predicted-and-measured-communication-1}
%%tab pytorch, jax
if d2l.num_gpus() >= 2:
    for k, communicate in ((1, True), (2, False), (2, True)):
        t, compute, comm = profile_step(k, 256, communicate)
        name = f'{k} GPU' + ('s' if k > 1 else '') + (
            '' if communicate else ' without communication')
        print(f'{name + ":":30s}{1e3 * t:6.1f} ms per step; GPU 0 computes '
              f'{compute:6.1f} ms, communicates {comm:5.1f} ms')
```

无通信的两块 GPU 与一块 GPU 以完全相同的速度运行，
NCCL 内核运行 20–22 ms（与 18 ms 的纯基准相符）。失败的是
第三个假设：**当 NCCL 与反向传播并发运行时，
计算内核本身会慢 8–13 ms**。在没有对等访问的 GPU 上，
NCCL 用自己的 GPU SM 内核通过主机内存复制数据，
这些内核占据流式多处理器与内存带宽，
而它们本可以被反向传播使用。

一个未写入文档的 NCCL 标志（`NCCL_SHM_USE_CUDA_MEMCPY=1`，
存在于 NCCL 2.28–2.30 中）在纯微基准测试中可以把这些经主机内存的复制
卸载到 GPU 的 DMA 复制引擎：

:end_tab:
:begin_tab:`pytorch`
当 DDP 的 allreduce 与反向传播计算重叠时，同一标志会使 DDP 死锁。
:end_tab

```{.python .input #multi-gpu-practice-ddp-really-run-6}
%%tab pytorch, jax
if d2l.num_gpus() >= 2:
    # An undocumented parameter of NCCL's transport through host memory. It
    # exists in NCCL 2.28.9 (bundled with PyTorch 2.11) and 2.30.4 (with
    # jaxlib 0.12); the library of NCCL 2.31.2 no longer contains it
    beta_ce = allreduce_beta({'NCCL_SHM_USE_CUDA_MEMCPY': '1'})
    print(f'bus bandwidth {1e-9 / beta_link:.2f} GB/s by default, '
          f'{1e-9 / beta_ce:.2f} GB/s with the copy engines '
          f'({beta_link / beta_ce:.1f}x)')
```

在由 NVLink 互连的数据中心 GPU 上（每方向 450–900 GB/s，
:numref:`subsec_hw-interconnects`），ResNet-18 的 45 MB allreduce 远低于
一毫秒，并获得近线性扩展。然而即使是理想扩展，
数据并行仍要在每张卡上复制全部 $16N$ 字节的参数与
优化器状态；:numref:`sec_sharding` 会把该状态
划分到各块 GPU 上。

## 小结

生产级数据并行要么通过 $k$ 个经 NCCL 同步的独立进程，
要么通过单个编译器划分的程序驱动 $k$ 块 GPU，并把梯度
分组进 25–30 MiB 的桶，使 allreduce 与反向传播重叠。
与单 GPU 参照的
一步检验可以揭示批归一化使用的是每分片统计量，
还是经额外集合通信的全局统计量。在我们的四块 RTX 4090 上
（经主机内存以 2.4 GB/s 总线带宽通信），弱扩展下四块 GPU
提供 $3.1\text{--}3.3\times$ 的单 GPU 吞吐量，内核剖析表明，
来自主机中转 NCCL 内核的 SM 争用
夺回了通信与反向传播计算重叠所节省的大部分时间。

## 习题

:end_tab:
:begin_tab:`pytorch`
1. [code] **切分数据。** 在 `TRAIN_DDP` 中，秩 $r$ 从共享的随机排列中取
   第 $s$ 步起始于 $(sk + r)b$ 的切片。
    1. 从该偏移中去掉 `rank`，使每个进程取相同的 $b$
       个样本。预测 $k = 2$ 时的 `step_time` 与平均梯度会
       如何变化，并通过在每个秩上打印小批量校验和来验证。
    1. 恢复该偏移，但给每个秩不同的随机种子。小批量切分的
       哪个性质丢失了？
    1. 提出一个轻量的运行时断言，在第一步就发现各秩之间
       完全相同的数据分片。
:end_tab

:end_tab:
:begin_tab:`jax`
1. [code] **切分数据。** 在 `minibatches` 中，索引用
   `P('data')` 放置。
    1. 改用 `P()` 放置，使每块 GPU 收到全部索引。
       预测编译后的 `train_step` 包含哪些集合通信、
       `step_time(2, 256)` 与
       `step_time(1, 256)` 相比如何，然后两者都验证一下。
    1. 恢复 `P('data')`，并在 `train_step` 内把 `X[idx]` 约束为
       `NamedSharding(mesh, P(None, 'data'))`，把图像高度划分到
       各 GPU。对一个 $3 \times 3$ 卷积，相邻 GPU 必须交换哪些边界值，
       编译后的 HLO 中又会出现哪种集合通信？
:end_tab

2. **弱扩展外推。** 假设 $k$ 块 GPU 上的一步耗时为单 GPU 时间 $t_1$ 加上与环形流量 $2(k-1)S/k$ 成正比的暴露通信。
    1. 用单个常数表示弱扩展效率 $E(k) = t_1 / t_{\textrm{step}}(k)$，用实测的 $E(2)$ 校准它，并将其对 $E(4)$ 的预测与 :numref:`subsec_mgp-scaling` 中的实测值比较。
    1. 若在每 GPU 256 个样本的 $a$ 个微批次上做梯度累加（只在最后一个微批次通信），求使 $E(4)$ 升到 95% 的最小 $a$，并说明全局批量如何变化。

:end_tab:
:begin_tab:`pytorch`
3. [code] **桶大小。** ● 对桶重叠建模（:numref:`fig_ddp_overlap`）
   ：假设时长为 $t_b$ 的反向传播在时刻 $i\,t_b/n$
   （$i = 1, \ldots, n$）释放 $n$ 个大小相等的桶，且每个桶的
   allreduce 依次耗时
   $\alpha + \tau/n$，其中 $\tau = S\,\beta_\textrm{link}$。
    1. 证明反向传播结束后的暴露通信为
       $$t_{\textrm{exposed}}(n) = \max\Bigl(\alpha + \frac{\tau}{n},\;
       n\alpha + \tau - \frac{n-1}{n}\,t_b\Bigr),$$
       并求 $\tau < t_b$ 与 $\tau > t_b$ 时的最优 $n$。
    1. 在 $k = 2$ 时把 `DDP` 的 `bucket_cap_mb` 从 1 MB 扫到 100 MB，
       并将实测的暴露通信与模型比较。
   :exlabel:`ex_mgp-buckets`

4. [code] **同步批归一化。** ● :numref:`subsec_mgp-production` 的一步检验
   表明，DDP 默认用本地统计量对每个分片归一化。
    1. 在包装进 `DDP` 之前，用
       `nn.SyncBatchNorm.convert_sync_batchnorm` 转换 `CHECK_DDP` 中的
       `model`，并重复该检验。现在它匹配哪个单 GPU 参照？
    1. 统计 `SyncBatchNorm` 每步新增的集合通信，测量 $k = 2$ 与
       $k = 4$ 时的 `step_time`，并解释为什么其时间超过
       其字节数乘以 $\beta_\textrm{link}$。
   :exlabel:`ex_mgp-syncbn`
:end_tab

:end_tab:
:begin_tab:`jax`
3. [code] **桶大小。** ● 对桶重叠建模（:numref:`fig_ddp_overlap`）
   ：假设时长为 $t_b$ 的反向传播在时刻 $i\,t_b/n$
   （$i = 1, \ldots, n$）释放 $n$ 个大小相等的桶，且每个桶的
   allreduce 依次耗时
   $\alpha + \tau/n$，其中 $\tau = S\,\beta_\textrm{link}$。
    1. 证明反向传播结束后的暴露通信为
       $$t_{\textrm{exposed}}(n) = \max\Bigl(\alpha + \frac{\tau}{n},\;
       n\alpha + \tau - \frac{n-1}{n}\,t_b\Bigr),$$
       并求 $\tau < t_b$ 与 $\tau > t_b$ 时的最优 $n$。
    1. 在全新进程中把 `--xla_gpu_all_reduce_combine_threshold_bytes` 从 1 MB
       扫到 100 MB，统计由此产生的梯度 allreduce，并
       将实测的暴露通信与模型比较。
   :exlabel:`ex_mgp-buckets`

4. [code] **批归一化统计量。** ● 在带 `Auto` 网格轴的 `nnx.jit` 下，
   批归一化会跨所有 GPU 计算全局统计量。
    1. 从 `resnet18` 中 `BatchNorm` 层的数量以及前向与
       反向传播出发，解释 `allreduce_megabytes(compiled)` 中
       74 个小 allreduce 的来源。
    1. 编译前调用 `model.eval()`，让 `BatchNorm` 使用运行平均而非
       批统计量，验证小 allreduce 消失，并
       测量它们在 $k = 1, 2, 4$ 时消耗的步时。
   :exlabel:`ex_mgp-syncbn`
:end_tab

[Discussions](https://d2l.discourse.group/t/36792)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §13.6]{.kicker}

实战中的分布式数据并行（DDP）：桶化与重叠<br>**多进程 vs. 编译器 SPMD · 梯度桶化 · 反向传播重叠 · BatchNorm 语义 · 扩展性与 SM 争用**
:::
:::

::: {.slide title="从玩具 LeNet 到计算密集的 ResNet-18" only="pytorch"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **LeNet 为何在 §{sec_multi_gpu} 中停滞：** 单个 Python 线程向两个 GPU 顺序派发计算（$k \cdot h_{\textrm{step}}$），而 allreduce 要一直等到 `backward()` 结束才开始。
- **生产级 DDP 的补救：** 生成**每 GPU 一个进程**（`torchrun`），并在 `backward()` *期间*发起分桶的 allreduce。
- **ResNet-18 基准测试（$64 \times 64$，$b=256$）：** 让每块 RTX 4090 在 $11.2\text{M}$ 参数（$S = 45\text{ MB}$）上每步保持约 $\sim 100\text{ ms}$ 的忙碌，从而暴露出真实的通信重叠。
:::

::: {.col .fig .big}
@fig:ch13-perf-lenet-vs-resnet18
:::
:::
:::

::: {.slide title="从玩具 LeNet 到计算密集的 ResNet-18" only="jax"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **LeNet 为何在 §{sec_multi_gpu} 中停滞：** 单个 Python 线程向两个 GPU 顺序派发计算（$k \cdot h_{\textrm{step}}$），而 allreduce 要一直等到 `backward()` 结束才开始。
- **编译式数据并行的补救：** 编译**一个多 GPU 程序**（`jax.jit`），由 XLA 插入的 allreduce 在反向传播*期间*运行。
- **ResNet-18 基准测试（$64 \times 64$，$b=256$）：** 让每块 RTX 4090 在 $11.2\text{M}$ 参数（$S = 45\text{ MB}$）上每步保持约 $\sim 100\text{ ms}$ 的忙碌，从而暴露出真实的通信重叠。
:::

::: {.col .fig .big}
@fig:ch13-perf-lenet-vs-resnet18
:::
:::
:::

::: {.slide title="多进程 SPMD：每 GPU 一个 Python 进程" only="pytorch"}
[执行模型]{.kicker}

::: {.cols .vc}
::: {.col}
- **多进程 SPMD（`torchrun` + `DDP`）：** 生成 $k$ 个独立的 Python 进程（每 GPU 一个）；autograd 钩子在 `backward()` 期间触发异步的 NCCL 分桶 allreduce。
:::

::: {.col .fig .big}
@fig:ch13-perf-spmd-models@pytorch
:::
:::
:::

::: {.slide title="编译器划分的 SPMD：k 个 GPU 一个程序" only="jax"}
[执行模型]{.kicker}

::: {.cols .vc}
::: {.col}
- **编译器划分的 SPMD（`jax.jit` + `Mesh`）：** 单个进程追踪一个以 `NamedSharding` 标注的单设备函数；XLA（GSPMD/Shardy）在 HLO 中插入并重叠 NCCL 集合通信。
:::

::: {.col .fig .big}
@fig:ch13-perf-spmd-models@jax
:::
:::
:::

::: {.slide title="生产级 DDP 如何修复手写循环" only="pytorch"}
[PyTorch DDP]{.kicker}

::: {.cols .vc}
::: {.col}
- **并行的主机派发（$1 \cdot h_{\textrm{step}}$）：** $k$ 个 `torchrun` 秩（rank）各自并发驱动自己的 GPU，消除了 $k \cdot h_{\textrm{step}}$ 的单线程瓶颈。
- **环形/树形 NCCL 集合通信：** 以带宽最优的 $\frac{2(k-1)}{k}S$ NCCL 集合通信取代 $O(kS)$ 的中心瓶颈式星形收集/分发。
- **流水线化的反向钩子：** 在前面的层仍在反向传播时，就对 $25\text{ MiB}$ 的逆序桶触发异步 allreduce。
:::

::: {.col .fig .big}
@fig:ch13-perf-torchrun-ddp
:::
:::
:::

::: {.slide title="编译器划分如何自动化数据并行" only="jax"}
[JAX 分片 JIT]{.kicker}

::: {.cols .vc}
::: {.col}
- **单设备的用户代码：** 你写一个标准的 `train_step(model, opt, X, y, idx)`，不需要手工的 `shard_map`、`ravel_pytree` 或 `lax.psum`。
- **自动综合集合通信：** 把权重标记为复制（`P()`）、把批索引标记为分片（`P('data')`），就告诉 XLA 自动插入梯度 allreduce。
- **30 MiB 异步合并：** XLA 将 allreduce 合并到最高 $30\text{ MiB}$，并把反向计算调度在 `all-reduce-start` 与 `all-reduce-done` 之间。
:::

::: {.col .fig .big}
@fig:ch13-perf-jax-mesh-sharding
:::
:::
:::

::: {.slide title="用 torchrun 和 DDP 实现每 GPU 一个进程" only="pytorch"}
[多进程工作流]{.kicker}

`torchrun --standalone --nproc-per-node=k` 生成 $k$ 个进程；每个进程通过 `LOCAL_RANK` 绑定到分配给它的 GPU，并把模型包装进 `DDP`：

```{.python #multi-gpu-practice-exercises-1}
rank, k, device = d2l.init_distributed()   # join the NCCL process group
model = d2l.resnet18(10).to(device)
model = DDP(model, device_ids=[device])    # broadcasts weights from rank 0
for s in range(len(y) // (k * b)):         # rank r takes slice (s*k + r)*b
    i = perm[(s * k + rank) * b:][:b]      # disjoint shard of global batch k*b
    F.cross_entropy(model(X[i]), y[i]).backward()  # hooks launch bucket allreduces
    opt.step(); opt.zero_grad(set_to_none=True)
```

::: {.d2l-note .rule}
DDP 在构造时从秩 $0$ 广播初始参数和缓冲区，并在每个参数上注册 autograd 钩子，以便在 `backward()` 期间触发分桶的 NCCL allreduce。
:::
:::

::: {.slide title="用 NamedSharding 声明式网格放置" only="jax"}
[网格分片工作流]{.kicker}

在 JAX 中，我们像为单个 GPU 编写那样写 `train_step`，复制模型（`P()`），并把小批量索引（`P('data')`）跨一个 `Auto` 网格分片：

```{.python #multi-gpu-practice-exercises-2}
replicated = NamedSharding(mesh, P())      # parameters & dataset: replicated
split = NamedSharding(mesh, P('data'))     # minibatch indices: sharded across GPUs

@nnx.jit
def train_step(model, opt, X, y, idx):     # written for a single logical device
    def loss_fn(model):
        return optax.softmax_cross_entropy_with_integer_labels(
            model(X[idx]), y[idx]).mean()
    loss, grads = nnx.value_and_grad(loss_fn)(model)
    opt.update(model, grads)               # XLA inserts gradient allreduces
```

::: {.d2l-note .rule}
由于 `model` 是复制的（`P()`）而 `idx` 是分片的（`P('data')`），对 `'data'` 上的平均损失求微分时，会自动要求跨 `'data'` 的 allreduce，以保持更新后的参数处于复制状态。
:::
:::

::: {.slide title="桶化 allreduce 与反向传播的重叠"}
[通信重叠]{.kicker}

![](../img/mdl-perf-ddp-overlap.svg){width=84%}

- **逆序的梯度产出：** 反向传播从最终的输出层向第一个输入层依次计算梯度。
- **通信与计算的流水线化：** 按逆参数顺序把梯度打包进 $25\text{--}30\text{ MiB}$ 的**桶**，使每个桶的 allreduce 在单独的通信流上运行，而此时更早的层仍在反向传播。
:::

::: {.slide title="桶大小的权衡与理想桶模型"}
[桶模型]{.kicker}

::: {.cols .vc}
::: {.col}
$$t_{\textrm{exposed (ideal)}} \;=\; \frac{2(k-1)}{k}\, S_{\textrm{last\_bucket}}\, \beta_{\textrm{link}}$$

- **微型桶（$c \gg 1$）vs. 一个巨型桶（$c = 1$）：** 微型桶要付出几十倍的延迟 $c\alpha$；一个巨型桶则要等到整个反向传播结束。
- **25–30 MiB 的最佳折中：** 在理想重叠（高速链路、零 SM 争用）下，除最后一个桶 $S_{\textrm{last}}$ 外，每个桶都隐藏在反向传播之后。
:::

::: {.col .fig}
@fig:ch13-perf-bucket-tradeoff
:::
:::
:::

::: {.slide title="PyTorch DDP 中的逆序桶化（1 与 25 MiB）" only="pytorch"}
[DDP 桶]{.kicker}

PyTorch DDP 在 $1\text{ MiB}$ 处关闭第一个桶（使通信几乎立即开始），后续桶则在 `bucket_cap_mb = 25`（$25\text{ MiB} = 26.2\text{ MB}$）处关闭：

- **ResNet-18 的桶布局（总计 $S = 44.7\text{ MB}$）：** 沿 `reversed(list(net.parameters()))` 遍历形成三个桶，分别为 **$9.5\text{ MB}$、$26.5\text{ MB}$ 和 $8.7\text{ MB}$**（一个 $9.4\text{ MB}$ 的后期 `Conv2d` 权重张量单独就超出了 $1\text{ MiB}$ 的首桶上限）。
- **理想重叠预测：** 如果前两个桶（$9.5$ 和 $26.5\text{ MB}$）在反向传播期间完成，就只有最后的 **$S_{\textrm{last}} = 8.7\text{ MB}$** 桶（承载最早的层、最后被计算）仍然暴露，把暴露的通信量削减 **$5\times$**。
:::

::: {.slide title="XLA 中的异步 allreduce 合并（30 MiB）" only="jax"}
[XLA 集合通信合并]{.kicker}

在 JAX 中，XLA 的 `all-reduce-combiner` pass 把梯度 allreduce 合并到 $30\text{ MiB}$ 的阈值内（`--xla_gpu_all_reduce_combine_threshold_bytes`）：

- **ResNet-18 的缓冲区布局（总计 $S = 44.7\text{ MB}$）：** XLA 把参数梯度打包进两个异步的 `all-reduce-start` / `all-reduce-done` 对，分别为 **$25.8\text{ MB}$** 和 **$18.9\text{ MB}$**，并把反向卷积调度在 `start` 与 `done` 之间。
- **理想重叠预测：** 如果第一个 $25.8\text{ MB}$ 缓冲区在更早的层反向传播期间完成，就只有最后的 **$S_{\textrm{last}} = 18.9\text{ MB}$** 缓冲区在反向计算结束后仍然暴露。
:::

::: {.slide title="单步检查：PyTorch DDP 中按分片的 BatchNorm" only="pytorch"}
[BatchNorm 语义]{.kicker}

与 LeNet 不同，ResNet-18 包含 `BatchNorm2d` 层。把一个 2-GPU DDP 步骤（$256$ 张图像）与 (a) 单 GPU 处理全部 $256$ 张图像、(b) 单 GPU 累加两个 $128$ 张图像的半批相对比，可以看出 `BatchNorm2d` 用的是哪些统计量：

@!multi-gpu-practice-jax-annotate-the-layout-the-compiler-writes-the-collectives-5

- **默认为本地按分片统计：** PyTorch DDP 用**各自的本地均值和方差**归一化每个 GPU 的 $128$ 张图像分片，与两个累加的半批吻合到 $10^{-7}$，而与全局 256 张图像的 BatchNorm 相差约 $\sim 6\%$ 的更新量。
:::

::: {.slide title="单步检查：JAX Auto 网格下的全局 BatchNorm" only="jax"}
[BatchNorm 语义]{.kicker}

把一个 2-GPU 的 `nnx.jit` 步骤（$256$ 张图像）与 (a) 单 GPU 处理全部 $256$ 张图像、(b) 单 GPU 累加两个 $128$ 张图像的半批相对比，可以看出 BatchNorm 用的是哪些统计量：

@!multi-gpu-practice-jax-annotate-the-layout-the-compiler-writes-the-collectives-5

- **`Auto` 分片下的全局批统计：** 由于批维度在 `AxisType.Auto` 模式下跨 `'data'` 分片，XLA 会**跨所有 GPU 全局地**切分 BatchNorm 均值和方差的归约，与单 GPU 256 张图像的更新高度吻合（$\sim 10^{-5}$，而与两个独立半批相比是 $1.7 \times 10^{-2}$）。
:::

::: {.slide title="本地 BatchNorm 与 SyncBatchNorm 的权衡" only="pytorch"}
[同步统计量]{.kicker}

按分片的 BatchNorm 何时重要？同步它又要付出什么代价？

- **本地 BatchNorm 何时够用：** 当每 GPU 分片大小 $b = B/k$ 较大时（$b \ge 32\text{--}64$ 张图像/GPU），按分片的均值和方差是低方差估计，并避免任何前向传播的通信屏障。
- **何时需要 `nn.SyncBatchNorm`：** 在目标检测或分割中每 GPU 批很小时（$b = 1\text{--}4$ 张高分辨率图像/GPU），本地统计量过于嘈杂；`nn.SyncBatchNorm.convert_sync_batchnorm(model)` 会在**每个 BatchNorm 层**插入 allreduce（在前向和反向传播中增加几十个受延迟 $\alpha$ 制约的同步点）。
:::

::: {.slide title="检查编译后 HLO 中生成的集合通信" only="jax"}
[编译器集合通信]{.kicker}

用 `allreduce_megabytes` 解析编译后的 HLO 文本（`compiled.as_text()`），可以同时确认两个合并的梯度缓冲区和全局 BatchNorm 归约：

@!multi-gpu-practice-jax-annotate-the-layout-the-compiler-writes-the-collectives-3

- **两个大缓冲区 + 74 次微小调用：** 两个大 allreduce（$25.8\text{ MB}$ 和 $18.9\text{ MB}$）承载 $44.7\text{ MB}$ 的参数梯度；$74$ 次小 allreduce（共 $0.10\text{ MB}$）在前向和反向传播中跨全部 20 个 BatchNorm 层同步每通道的均值、方差和激活梯度。
:::

::: {.slide title="分布式训练中静默的数据分片错误"}
[实践陷阱]{.kicker}

::: {.cols .vc}
::: {.col}
- **错误 1（各秩得到相同分片）：** 在切片偏移中遗漏 `rank`（或用 `P()` 分片索引）会让全部 $k$ 个 GPU 在完全相同的 $b$ 个样本上计算，浪费 $k-1$ 块 GPU。
- **错误 2（未设置种子的按秩打乱）：** 各秩独立进行随机置换，等于跨秩*有放回地*采样样本，而不是切分一个 epoch。
- **第一步防线：** 在共享 epoch 种子的同时，断言各秩的小批量校验和互不相同。
:::

::: {.col .fig .big}
@fig:ch13-perf-data-shard-bugs
:::
:::
:::

::: {.slide title="暴露通信的边界：无重叠 vs. 桶化"}
[论文预测]{.kicker}

首先，我们在一次裸的 $256\text{ MB}$ NCCL allreduce（$\sim 2.4\text{ GB/s}$ 总线带宽，即 $\beta_{\textrm{link}} \approx 0.42\text{ ns/B}$）上测量 $\beta_{\textrm{link}}$，并在弱扩展下计算暴露通信 $t_{\textrm{step}}(k) - t_{\textrm{step}}(1)$ 的两个理论界：

@!multi-gpu-practice-ddp-really-run-5

- **两个清晰的预测：** 无重叠时，暴露通信应为 **$\sim 18\text{ ms}$**（$k=2$）和 **$\sim 28\text{ ms}$**（$k=4$）；在理想的桶重叠下，只有最后一个桶/缓冲区暴露（$k=2$ 时 **$4\text{--}8\text{ ms}$**，$k=4$ 时 **$5\text{--}12\text{ ms}$**）。
:::

::: {.slide title="四 GPU 上的弱扩展：3.1–3.3× 吞吐量"}
[实测弱扩展]{.kicker}

把每 GPU 批大小固定为 $b = 256$ 张图像/GPU，跨 $k \in \{1, 2, 4\}$ 块 GPU 测量弱扩展吞吐量和暴露通信 $t_{\textrm{step}}(k) - t_{\textrm{step}}(1)$：

@!multi-gpu-practice-ddp-really-run-3

::: {.d2l-note .warn}
四块 GPU 达到**单 GPU 吞吐量的 $3.1\text{--}3.3\times$**（$77\text{--}83\%$ 扩展效率），且实测暴露通信与**无重叠预测**（$k=2$ 时 $\sim 18\text{ ms}$，$k=4$ 时 $\sim 28\text{ ms}$）吻合，而非理想桶模型。
:::
:::

::: {.slide title="四 GPU 上的强扩展：计算份额缩小"}
[实测强扩展]{.kicker}

在固定全局批 $B = 512$（每 GPU $b = 512/k$）、$k \in \{1, 2, 4\}$ 下的强扩展：

@!multi-gpu-practice-ddp-really-run-4

- **为什么强扩展在 $k = 4$ 时下降更快：** $k = 4$ 时每块 GPU 只处理 $128$ 张图像（本地反向计算时间相对 $b = 256$ 减半），而 $45\text{ MB}$ 的梯度 allreduce 体积 $\frac{2(k-1)}{k}S = 1.5\,S$ 仍是全尺寸。
:::

::: {.slide title="为何重叠隐藏得这么少？剖析 GPU 0"}
[检验桶模型假设]{.kicker}

为了弄清为什么即使桶在 `backward()` 期间启动，暴露通信仍与无重叠公式吻合，我们剖析 GPU 0 在三种运行下的表现：(1) 1 块 GPU；(2) 2 块 GPU、无通信（`no_sync` / `shard_map`）；(3) 2 块 GPU、全通信：

@!multi-gpu-practice-predicted-and-measured-communication-1

::: {.d2l-note .rule}
**桶模型的假设 3 失败了：** 虽然 NCCL 的通信内核在时间上与反向传播重叠，但**与 NCCL 并行运行的反向计算内核会放慢 $8\text{--}13\text{ ms}$**，把重叠省下的时间又夺回大半。
:::
:::

::: {.slide title="主机中转的 NCCL 拷贝内核带来的 SM 争用" only="pytorch"}
[传输瓶颈]{.kicker}

为什么运行一次 NCCL allreduce 会拖慢工作站上并发的卷积内核？

- **无点对点（P2P）时 NCCL 如何搬运数据：** 由于我们的消费级 RTX 4090 没有 NVLink 和 PCIe P2P，NCCL 通过运行**专用的 GPU SM 内核**、经 PCIe 读写并在 SM 上求和，把每个数据块都经共享主机 DRAM（`SHM`）中转。
- **资源争用：** 这些 NCCL SM 内核与反向卷积和 GEMM 内核直接竞争**流式多处理器（SM）**和 **DRAM 内存带宽**。

@!multi-gpu-practice-ddp-really-run-6

::: {.d2l-note .warn}
把主机中转的拷贝卸载到 DMA 拷贝引擎（`NCCL_SHM_USE_CUDA_MEMCPY=1`）能把裸 allreduce 带宽提升 $4\text{--}5\times$，但与反向计算重叠时会使 PyTorch DDP 死锁；务必在真实的训练循环上验证传输标志。
:::
:::

::: {.slide title="主机中转的 NCCL 拷贝内核带来的 SM 争用" only="jax"}
[传输瓶颈]{.kicker}

为什么运行一次 NCCL allreduce 会拖慢工作站上并发的卷积内核？

- **无点对点（P2P）时 NCCL 如何搬运数据：** 由于我们的消费级 RTX 4090 没有 NVLink 和 PCIe P2P，NCCL 通过运行**专用的 GPU SM 内核**、经 PCIe 读写并在 SM 上求和，把每个数据块都经共享主机 DRAM（`SHM`）中转。
- **资源争用：** 这些 NCCL SM 内核与反向卷积和 GEMM 内核直接竞争**流式多处理器（SM）**和 **DRAM 内存带宽**。

@!multi-gpu-practice-ddp-really-run-6

::: {.d2l-note .warn}
把主机中转的拷贝卸载到 DMA 拷贝引擎（`NCCL_SHM_USE_CUDA_MEMCPY=1`）能把裸 allreduce 带宽提升 $4\text{--}5\times$，而裸微基准测试对重叠后的训练循环说明不了任何问题；务必在真实的训练循环上验证传输标志。
:::
:::

::: {.slide title="PCIe 主机中转 vs. NVLink 互连"}
[互连的影响]{.kicker}

::: {.cols .vc}
::: {.col}
- **经主机 DRAM 的消费级 PCIe 4.0（$\sim 2.4\text{ GB/s}$ 总线）：** $k=4$ 时一次 $45\text{ MB}$ 的 allreduce 耗时 $\sim 28\text{ ms}$ 且争夺 SM，只得到 $77\text{--}83\%$ 的弱扩展效率（$3.1\text{--}3.3\times$）。
- **数据中心 NVLink 4/5（$450\text{--}900\text{ GB/s}$）：** 同样的 $45\text{ MB}$ allreduce 经专用互连引擎在 $< 0.2\text{ ms}$ 内完成，取得 $>99\%$ 的扩展效率（$\approx 4.0\times$）。
- **下一堵墙：** 即使在 NVLink 上，DDP 也要在每块 GPU 上复制全部 $16N$ 字节的状态（§{sec_sharding}）。
:::

::: {.col .fig .big}
@fig:ch13-perf-pcie-vs-nvlink-ddp
:::
:::
:::

::: {.slide title="概念检查：桶化、BatchNorm 与扩展性" only="pytorch"}
[检验你的理解]{.kicker}

用三个诊断问题检验你对生产级数据并行的掌握：

1. DDP 按什么参数顺序把梯度打包进桶？如果按前向的层顺序（$1, 2, \ldots, L$）打包，为什么会使通信重叠失效？
2. 在我们的四块 RTX 4090 上，$b = 256$ 张图像/GPU 的弱扩展给出 $E(4) = t_1 / t_{\textrm{step}}(4) \approx 80\%$ 的效率（$t_1 \approx 100\text{ ms}$ 计算 + $28\text{ ms}$ 暴露的 allreduce）。如果在运行 allreduce 之前，每 GPU 先对 $a = 5$ 个 $256$ 张图像的微批累积梯度（前 $4$ 个微批用 `model.no_sync()`），弱扩展效率 $E(4)$ 会变成多少？
3. 当你在带 `BatchNorm` 的网络上做单步检查、比较 2-GPU 训练与 1-GPU 训练时，默认的 `DDP` 匹配哪个单 GPU 参照？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **逆参数顺序（$L, L-1, \ldots, 1$）：** 因为 `backward()` 从层 $L$ 向层 $1$ 产出梯度。一个含层 $1$ 的前向顺序桶要到 `backward()` 的最后才能启动。
2. **$\mathbf{E(4) \approx 95\%}$：** 本地计算增长 $5\times$ 至 $5 \times 100 = 500\text{ ms}$，而单次 allreduce 保持 $28\text{ ms}$，得 $E(4) = \frac{500}{500 + 28} \approx 94.7\%$（代价是全局批 $B = 5 \times 4 \times 256 = 5{,}120$ 扩大 $5\times$）。
3. **`DDP`** 默认使用按分片的统计量（匹配**1 块 GPU 累加两个 $B/2$ 半批**）。
:::
:::

::: {.slide title="概念检查：桶化、BatchNorm 与扩展性" only="jax"}
[检验你的理解]{.kicker}

用三个诊断问题检验你对生产级数据并行的掌握：

1. 应该按什么参数顺序把梯度打包进桶？如果按前向的层顺序（$1, 2, \ldots, L$）打包，为什么会使通信重叠失效？
2. 在我们的四块 RTX 4090 上，$b = 256$ 张图像/GPU 的弱扩展给出 $E(4) = t_1 / t_{\textrm{step}}(4) \approx 80\%$ 的效率（$t_1 \approx 100\text{ ms}$ 计算 + $28\text{ ms}$ 暴露的 allreduce）。如果在运行 allreduce 之前，每 GPU 先对 $a = 5$ 个 $256$ 张图像的微批累积梯度，弱扩展效率 $E(4)$ 会变成多少？
3. 当你在带 `BatchNorm` 的网络上做单步检查、比较 2-GPU 训练与 1-GPU 训练时，`Auto` 分片匹配哪个单 GPU 参照？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **逆参数顺序（$L, L-1, \ldots, 1$）：** 因为 `backward()` 从层 $L$ 向层 $1$ 产出梯度。一个含层 $1$ 的前向顺序桶要到 `backward()` 的最后才能启动。
2. **$\mathbf{E(4) \approx 95\%}$：** 本地计算增长 $5\times$ 至 $5 \times 100 = 500\text{ ms}$，而单次 allreduce 保持 $28\text{ ms}$，得 $E(4) = \frac{500}{500 + 28} \approx 94.7\%$（代价是全局批 $B = 5 \times 4 \times 256 = 5{,}120$ 扩大 $5\times$）。
3. **`Auto` 分片**为 BatchNorm 统计量插入跨 GPU 归约（匹配**1 块 GPU 处理完整批 $B$**）。
:::
:::

::: {.slide title="小结：生产级数据并行与重叠" only="pytorch"}
[要点]{.kicker}

::: {.cols .vc}
::: {.col}
- **SPMD 执行：** `torchrun` + `DDP`（$k$ 个进程）消除了单线程的 $k \cdot h_{\textrm{step}}$ 瓶颈。
- **逆序桶化：** 把梯度打包进 $25\text{--}30\text{ MiB}$ 的逆序桶，使 NCCL allreduce 与反向传播流水线化。
- **验证与争用：** 始终做一次单步检查（抓住 BatchNorm 和分片错误），并在主机中转的 PCIe 链路上剖析 SM 争用。
:::

::: {.col .fig .big}
@fig:ch13-perf-ddp-summary@pytorch
:::
:::
:::

::: {.slide title="小结：生产级数据并行与重叠" only="jax"}
[要点]{.kicker}

::: {.cols .vc}
::: {.col}
- **SPMD 执行：** `jax.jit` + `NamedSharding`（1 个编译后的程序）消除了单线程的 $k \cdot h_{\textrm{step}}$ 瓶颈。
- **逆序桶化：** 把梯度打包进 $25\text{--}30\text{ MiB}$ 的逆序桶，使 NCCL allreduce 与反向传播流水线化。
- **验证与争用：** 始终做一次单步检查（抓住 BatchNorm 和分片错误），并在主机中转的 PCIe 链路上剖析 SM 争用。
:::

::: {.col .fig .big}
@fig:ch13-perf-ddp-summary@jax
:::
:::
:::

:end_tab: