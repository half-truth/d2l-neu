```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# GPU、设备与内存
:label:`sec_use_gpu`

自 :numref:`sec_oo-design` 起，我们的 `Trainer` 就接受一个 `num_gpus` 参数并礼貌地忽略它。对前几章的微型模型这无关紧要，因为 CPU 训练几秒就完成。可一旦模型扩大规模，设备放置就在秒与小时之间划出界限：一块现代桌面 GPU 两个 $4096 \times 4096$ 矩阵相乘不到 2 毫秒，而 CPU 需要十分之一秒或更久（我们在 :numref:`subsec_async_dispatch` 基准测量）。这份原始速度附带一条严格的硬件约束：GPU 拥有自己的专用内存（比如桌面卡上的 24 GB），它运算的每个张量都必须驻留其中。

目标模型装得下吗？贯穿本书的 80 亿参数模型以 bf16 存权重需 16 GB，推理时轻松装下。然而用 fp32 加 Adam 训练它，在存储任何激活之前就需要 128 GB 的静态状态（:numref:`sec_parameters`），远超任何单块 24 GB 或 80 GB 的卡。模型能否装进一个设备、GPU 是在忙于计算还是在空等数据，归根结底取决于每个张量住在哪里、消耗多少字节。

本节回答三个核心问题：张量与模型如何在 CPU 与 GPU 之间放置和拷贝；异步 GPU 执行如何工作（以及如何精确为 GPU 内核计时）；训练期间究竟是什么填满了 GPU 内存，包括*激活检查点*如何用额外的计算换取戏剧性的内存节省。然后我们把这一切接入贯穿全书其余部分的设备感知 `Trainer`。:numref:`sec_parameters` 与 :numref:`sec_numerics` 核算的是每参数与每数字节的字节，这里我们把那些字节放到真实硬件上（多 GPU 训练推迟到 :numref:`chap_performance`）。没有 GPU 时每个代码单元都优雅退化到 CPU，即便计时需要 GPU，正确性也能得到确认。

```{.python .input #gpus-devices-memory-setup}
%%tab tensorflow
# Silence TensorFlow's C++ info and warning messages. TensorFlow reads this
# variable when it is first imported, so this cell runs before the imports.
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
```

```{.python .input #gpus-devices-memory-gpus-devices-and-memory}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #gpus-devices-memory-gpus-devices-and-memory}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #gpus-devices-memory-gpus-devices-and-memory}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #gpus-devices-memory-gpus-devices-and-memory}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #gpus-devices-memory-gpus-devices-and-memory-1}
%%tab mxnet, tensorflow, jax
import time
```

```{.python .input #gpus-devices-memory-gpus-devices-and-memory-1}
%%tab pytorch
import time
from torch.utils.checkpoint import checkpoint
```

```{.python .input #gpus-devices-memory-gpus-devices-and-memory-2}
%%tab pytorch
torch.set_float32_matmul_precision('high')  # allow tf32 in fp32 matmuls
```

## 设备与放置

### 设备对象

每个张量都住在特定的*设备*上：要么是与主机内存配对的 CPU，要么是与显存配对的某块 GPU。在终端运行 `nvidia-smi` 会列出机器上的每块 NVIDIA GPU、其总内存与已占内存以及活跃进程。虽然各框架对设备的命名略有差异，四者都遵循同一条支配原则：一个运算在单一设备上执行，因此其全部操作数都必须住在该设备上。

:begin_tab:`mxnet`
`npx.cpu()` 与 `npx.gpu(i)` 表示 CPU 与 GPU $i$（MXNet 2.0 之前称为 `ctx`）。
:end_tab:

:begin_tab:`pytorch`
`torch.device('cpu')` 与 `torch.device(f'cuda:{i}')` 表示 CPU 与 GPU $i$。
:end_tab:

:begin_tab:`tensorflow`
`tf.device('/CPU:0')` 与 `tf.device(f'/GPU:{i}')` 创建设备放置作用域。
:end_tab:

:begin_tab:`jax`
`jax.devices('cpu')[0]` 与 `jax.devices('gpu')[i]` 返回硬件设备句柄。
:end_tab:
我们把设备查询封装成全书其余部分都会导入的三个小助手：一个查 CPU、一个查 GPU $i$、一个统计可用 GPU 数。

```{.python .input #gpus-devices-memory-devices-1}
%%tab mxnet
def cpu():  #@save
    """Get the CPU device."""
    return npx.cpu()

def gpu(i=0):  #@save
    """Get a GPU device."""
    return npx.gpu(i)

def num_gpus():  #@save
    """Get the number of available GPUs."""
    return npx.num_gpus()
```

```{.python .input #gpus-devices-memory-devices-1}
%%tab pytorch
def cpu():  #@save
    """Get the CPU device."""
    return torch.device('cpu')

def gpu(i=0):  #@save
    """Get a GPU device."""
    return torch.device(f'cuda:{i}')

def num_gpus():  #@save
    """Get the number of available GPUs."""
    return torch.cuda.device_count()
```

```{.python .input #gpus-devices-memory-devices-1}
%%tab tensorflow
def cpu():  #@save
    """Get the CPU device."""
    return tf.device('/CPU:0')

def gpu(i=0):  #@save
    """Get a GPU device."""
    return tf.device(f'/GPU:{i}')

def num_gpus():  #@save
    """Get the number of available GPUs."""
    return len(tf.config.experimental.list_physical_devices('GPU'))
```

```{.python .input #gpus-devices-memory-devices-1}
%%tab jax
def cpu():  #@save
    """Get the CPU device."""
    return jax.devices('cpu')[0]

def gpu(i=0):  #@save
    """Get a GPU device."""
    return jax.devices('gpu')[i]

def num_gpus():  #@save
    """Get the number of available GPUs."""
    try:
        return jax.device_count('gpu')
    except:
        return 0  # No GPU backend found
```

:begin_tab:`mxnet, pytorch`
构造设备对象总是成功；硬件是否存在，只在张量被放置其上时才检查。
:end_tab:

:begin_tab:`tensorflow`
默认情况下，TensorFlow 采用*软放置*：请求的 GPU 作用域不存在时静默退回 CPU。
:end_tab:

:begin_tab:`jax`
`jax.devices('gpu')` 立即查询真实硬件，无 GPU 时抛出错误。
:end_tab:
基于 `num_gpus`，我们定义两个回退助手：有 GPU 时选择 GPU、否则退回 CPU，使同一份笔记本代码在笔记本与 GPU 服务器上都能原样运行。

```{.python .input #gpus-devices-memory-devices-3}
def try_gpu(i=0):  #@save
    """Return gpu(i) if exists, otherwise return cpu()."""
    if num_gpus() >= i + 1:
        return gpu(i)
    return cpu()

def try_all_gpus():  #@save
    """Return all available GPUs, or [cpu(),] if no GPU exists."""
    devices = [gpu(i) for i in range(num_gpus())]
    return devices if devices else [cpu()]

try_gpu(), try_gpu(10), try_all_gpus()
```

其他加速器，如 Apple 芯片的 GPU（`mps`）与 Google TPU，各有自己的设备标识符，不过下文的放置原则对它们同样适用。本书通篇聚焦 CPU 与 CUDA GPU。

### 设备上的数组

每个张量经其 `device` 属性暴露自己的位置：

:begin_tab:`mxnet`
除非传入 `device=`，MXNet 张量默认在 CPU 上。
:end_tab:

:begin_tab:`pytorch`
除非传入 `device=`，PyTorch 张量默认在 CPU 上。
:end_tab:

:begin_tab:`tensorflow`
有 GPU 可用时，TensorFlow 张量默认在第一块 GPU 上（或经 `with tf.device(...):` 显式放置）。
:end_tab:

:begin_tab:`jax`
有 GPU 可用时，JAX 数组默认在第一块 GPU 上（或经 `jax.device_put` 显式放置）。
:end_tab:

直接在目标设备上分配可避免一次额外的 CPU 到 GPU 拷贝。下面把 `X` 放到第一块 GPU、`Y` 放到第二块（不足两块时退回 CPU），然后尝试相加：

```{.python .input #gpus-devices-memory-copying-between-devices-4}
%%tab mxnet
X = mnp.ones((2, 3), device=try_gpu())
Y = mnp.random.uniform(size=(2, 3), device=try_gpu(1))
try:
    print(X + Y)
except Exception as e:
    print(str(e).splitlines()[0])
```

```{.python .input #gpus-devices-memory-copying-between-devices-4}
%%tab pytorch
X = torch.ones(2, 3, device=try_gpu())
Y = torch.rand(2, 3, device=try_gpu(1))
try:
    print(X + Y)
except RuntimeError as e:
    print(str(e).split(', but')[0])
```

```{.python .input #gpus-devices-memory-copying-between-devices-4}
%%tab tensorflow
with try_gpu():
    X = tf.ones((2, 3))
with try_gpu(1):
    Y = tf.random.uniform((2, 3))
print((X + Y).device)
```

```{.python .input #gpus-devices-memory-copying-between-devices-4}
%%tab jax
X = jax.device_put(jnp.ones((2, 3)), try_gpu())
Y = jax.device_put(jax.random.uniform(d2l.get_key(), (2, 3)), try_gpu(1))
try:
    print(X + Y)
except ValueError as e:
    print(str(e).split('. ')[0])  # The first sentence names the problem
```

:begin_tab:`mxnet, pytorch, jax`
相加不同设备上的张量会立即报错，防止意外的跨设备传输。
:end_tab:

:begin_tab:`tensorflow`
在显式设备作用域之外，TensorFlow 会静默把不匹配的操作数拷到默认设备（除非启用 `tf.config.experimental.set_device_policy('explicit')`）。
:end_tab:

### 跨设备拷贝

跨设备搬动张量远慢于在其上计算（:numref:`subsec_async_dispatch` 量化了这一差距），因此静默拷贝不匹配的操作数会掩盖严重的性能 bug。正确做法是把 `X` 显式拷到 `Y` 的设备上（:numref:`fig_copyto`）再相加。

![X 住在 GPU 0，Y 住在 GPU 1。X 在 GPU 1 上的副本 Z（虚线）使 Y + Z 完全在 GPU 1 上运行。](../img/bg-copyto.svg)
:label:`fig_copyto`

```{.python .input #gpus-devices-memory-copying-between-devices-1}
%%tab mxnet
Z = X.copyto(try_gpu(1))
(Y + Z).device
```

```{.python .input #gpus-devices-memory-copying-between-devices-1}
%%tab pytorch
Z = X.to(try_gpu(1))
(Y + Z).device
```

```{.python .input #gpus-devices-memory-copying-between-devices-1}
%%tab tensorflow
with try_gpu(1):
    Z = tf.identity(X)  # The explicit copy: tf.identity in the target's scope
    print((Y + Z).device)  # The scope, not the operands, decides the device
```

```{.python .input #gpus-devices-memory-copying-between-devices-1}
%%tab jax
Z = jax.device_put(X, try_gpu(1))
(Y + Z).device
```

现在求和得以运行，并连同两个操作数一起落在第二块 GPU 上。实践规则很简单：在计算的边界处传输一次数据（把张量搬到它已在的设备上近似于无操作），并让内层循环的每个运算都留在该设备上。

:begin_tab:`mxnet`
这类搬动的方法是 `to_device`：数组已在目标设备时返回其自身；`copyto` 则总是拷贝。
:end_tab:

### 设备上的模型

前向传播把输入与模型参数结合在一起，因此整个模型必须与其小批量住在同一设备上。得益于 :numref:`sec_model_construction` 的模块树，每个框架都能在一次调用中搬动或初始化全部参数。

```{.python .input #gpus-devices-memory-models-on-a-device-1}
%%tab mxnet
net = nn.Sequential()
net.add(nn.Dense(1, in_units=3))
net.initialize(device=try_gpu())
net(X)
```

```{.python .input #gpus-devices-memory-models-on-a-device-1}
%%tab pytorch
net = nn.Sequential(nn.Linear(3, 1))
net = net.to(device=try_gpu())
net(X)
```

```{.python .input #gpus-devices-memory-models-on-a-device-1}
%%tab tensorflow
net = tf.keras.Sequential([tf.keras.layers.Dense(1)])
with try_gpu():
    Y_hat = net(X)  # The first call creates the variables inside the scope
Y_hat
```

```{.python .input #gpus-devices-memory-models-on-a-device-1}
%%tab jax
net = nnx.Sequential(nnx.Linear(3, 1, rngs=nnx.Rngs(d2l.get_key())))
nnx.update(net, jax.device_put(nnx.state(net), try_gpu()))
net(X)
```

输入与参数同居同一设备后，前向传播就在其上运行，输出也返回到该设备。

记住两条放置规则：在构建优化器*之前*就把模型搬到或初始化到目标设备（使优化器动量分配在同一设备上），并且让 `forward` 内部新建的任何张量在 `X.device` 上分配，而不是默认落回 CPU。

## 异步执行

### 执行队列
:label:`subsec_async_dispatch`

Python 调用 GPU 运算时，GPU 并不同步执行。相反，Python 把每次内核启动排进设备的命令队列后立即返回，让 CPU 在 GPU 依序消化队列的同时准备后续工作。这种流水线隐藏了 Python 开销，但附带着一个关键的计时陷阱：测量一个 Python 循环耗时，量到的是*入队*而非*执行*。下面入队 32 个 $4096 \times 4096$ 矩阵乘积，并两次读挂钟：一次在 Python 排完队之后，一次在设备算完之后。

```{.python .input #gpus-devices-memory-don-t-break-the-pipeline-1}
%%tab mxnet
A = mnp.random.normal(size=(4096, 4096), device=try_gpu())
mnp.dot(A, A)
npx.waitall()  # Warm up and wait
t = time.perf_counter()
for _ in range(32):
    B = mnp.dot(A, A)
print(f'time to queue 32 matrix products: {time.perf_counter() - t:.4f} sec')
npx.waitall()
print(f'time until they all finished:     {time.perf_counter() - t:.4f} sec')
```

```{.python .input #gpus-devices-memory-don-t-break-the-pipeline-1}
%%tab pytorch
if torch.cuda.is_available():
    A = torch.randn(4096, 4096, device=gpu())
    A @ A
    torch.cuda.synchronize()  # Warm up and wait
    t = time.perf_counter()
    for _ in range(32):
        B = A @ A
    print(f'time to queue 32 matrix products: {time.perf_counter() - t:.4f} sec')
    torch.cuda.synchronize()
    print(f'time until they all finished:     {time.perf_counter() - t:.4f} sec')
else:
    print('No CUDA device: operations on the CPU run synchronously.')
```

```{.python .input #gpus-devices-memory-don-t-break-the-pipeline-1}
%%tab tensorflow
if num_gpus() > 0:
    with gpu():
        A = tf.random.normal((4096, 4096))
        A @ A
    tf.test.experimental.sync_devices()  # Warm up and wait
    t = time.perf_counter()
    with gpu():
        for _ in range(32):
            B = A @ A
    print(f'time to queue 32 matrix products: {time.perf_counter() - t:.4f} sec')
    tf.test.experimental.sync_devices()
    print(f'time until they all finished:     {time.perf_counter() - t:.4f} sec')
else:
    print('No GPU: eager operations on the CPU run synchronously.')
```

```{.python .input #gpus-devices-memory-don-t-break-the-pipeline-1}
%%tab jax
A = jax.random.normal(d2l.get_key(), (4096, 4096))
(A @ A).block_until_ready()  # Warm up and wait
t = time.perf_counter()
for _ in range(32):
    B = A @ A
print(f'time to queue 32 matrix products: {time.perf_counter() - t:.4f} sec')
B.block_until_ready()  # The device runs the products in order
print(f'time until they all finished:     {time.perf_counter() - t:.4f} sec')
```

:begin_tab:`mxnet`
MXNet dispatches asynchronously on CPU and GPU alike; `npx.waitall()` blocks until computation completes.
:end_tab:

:begin_tab:`jax`
JAX dispatches asynchronously on CPU and GPU alike; `B.block_until_ready()` blocks until computation completes.
:end_tab:

:begin_tab:`pytorch`
GPU kernels run asynchronously while CPU operations run synchronously; `torch.cuda.synchronize()` waits for all queued GPU work to finish.
:end_tab:

:begin_tab:`tensorflow`
GPU kernels run asynchronously while CPU operations run synchronously; `tf.test.experimental.sync_devices()` waits for all queued GPU work to finish.
:end_tab:
Python 在远小于实际计算的时间里就把全部 32 次矩阵乘法排完了队。CPU 何时才真正阻塞等待？只在 Python 需要一个具体数值回到主机时——打印张量、把标量转成 Python 浮点、转换为 NumPy、或在 `if` 语句里依张量分支。每个这样的*同步点*都会卡住 Python，直到 GPU 把队列清空到该值为止，Python 跟上来时 GPU 在空转（:numref:`fig_bg_async_queue`）。每个小批量之后都用 Python 数字记录损失，会在每一步插入一个同步气泡——这正是我们的 `Trainer` 把损失留在设备内的 `d2l.Averager` 里、每 epoch 才转成 Python 浮点一次的原因（:numref:`sec_oo-design`）。

![Python 把 op1 到 op4 排队后继续运行，GPU 依序执行。以 Python 数字读取损失是一个同步点：CPU 阻塞到 GPU 清空队列；随后 Python 恢复，空转收到更多工作为止。](../img/bg-async-queue.svg)
:label:`fig_bg_async_queue`

异步分发也决定了可信 GPU 基准的四条规则：(1) 先跑热身调用，排除一次性分配、库初始化与 JIT 编译；(2) 在启动计时器*之前*与停止计时器*之前*各同步一次设备；(3) 多次重复取平均；(4) 用 `time.perf_counter` 获得亚毫秒分辨率。（上面的演示单元做了热身与同步，但报告的是 32 个乘积的总时；下面的 `Benchmark` 助手把四条规则自动化，供本节与后续章节使用。）

```{.python .input #gpus-devices-memory-the-execution-queue-1}
%%tab mxnet
class Benchmark:  #@save
    """Time a callable: warmup, then device-synchronized average seconds."""
    def __init__(self, f, warmup=3, repeats=10, desc='time'):
        self.desc = desc
        for _ in range(warmup):
            f()
        npx.waitall()
        t0 = time.perf_counter()
        for _ in range(repeats):
            f()
        npx.waitall()
        self.time = (time.perf_counter() - t0) / repeats

    def __repr__(self):
        return f'{self.desc}: {1000 * self.time:.2f} ms/call'
```

```{.python .input #gpus-devices-memory-the-execution-queue-1}
%%tab pytorch
class Benchmark:  #@save
    """Time a callable: warmup, then device-synchronized average seconds.
    `devices` lists the GPUs to wait for, by default the current one."""
    def __init__(self, f, warmup=3, repeats=10, desc='time', devices=None):
        def wait():  # CUDA runs asynchronously; the CPU does not
            if torch.cuda.is_available():
                for device in devices or [None]:
                    torch.cuda.synchronize(device)
        self.desc = desc
        for _ in range(warmup):
            f()
        wait()
        t0 = time.perf_counter()
        for _ in range(repeats):
            f()
        wait()
        self.time = (time.perf_counter() - t0) / repeats

    def __repr__(self):
        return f'{self.desc}: {1000 * self.time:.2f} ms/call'
```

```{.python .input #gpus-devices-memory-the-execution-queue-1}
%%tab tensorflow
class Benchmark:  #@save
    """Time a callable: warmup, then device-synchronized average seconds."""
    def __init__(self, f, warmup=3, repeats=10, desc='time'):
        self.desc = desc
        for _ in range(warmup):
            f()
        tf.test.experimental.sync_devices()
        t0 = time.perf_counter()
        for _ in range(repeats):
            f()
        tf.test.experimental.sync_devices()
        self.time = (time.perf_counter() - t0) / repeats

    def __repr__(self):
        return f'{self.desc}: {1000 * self.time:.2f} ms/call'
```

```{.python .input #gpus-devices-memory-the-execution-queue-1}
%%tab jax
class Benchmark:  #@save
    """Time a callable: warmup, then device-synchronized average seconds."""
    def __init__(self, f, warmup=3, repeats=10, desc='time'):
        self.desc, out = desc, None
        for _ in range(warmup):
            out = f()
        jax.block_until_ready(out)
        t0 = time.perf_counter()
        for _ in range(repeats):
            out = f()
        jax.block_until_ready(out)
        self.time = (time.perf_counter() - t0) / repeats

    def __repr__(self):
        return f'{self.desc}: {1000 * self.time:.2f} ms/call'
```

:begin_tab:`jax`
JAX 等待的是特定数组而非整个设备，因此被计时的函数必须返回它算出的东西，`Benchmark` 等待最后一次调用返回的值。
:end_tab:

我们立即把 `Benchmark` 用到前面的两个论断上：大矩阵乘法上 GPU 比 CPU 快多少，以及主机到设备的传输相对计算有多昂贵。下面给 CPU（fp32）上、GPU tf32（:numref:`sec_numerics`）与 16 位精度下的 $4096 \times 4096$ 乘积计时，并对照把一个 $4096 \times 4096$ 矩阵从 CPU 内存拷到 GPU。

```{.python .input #gpus-devices-memory-the-execution-queue-2}
%%tab mxnet
if num_gpus() > 0:
    A_cpu = A.copyto(cpu())  # The same matrix in main memory
    A16 = A.astype('float16')  # MXNet's matrix product rejects bf16
    print(Benchmark(lambda: mnp.dot(A_cpu, A_cpu), warmup=1, repeats=3,
                    desc='product on the CPU, fp32'))
    print(Benchmark(lambda: mnp.dot(A, A), desc='product on the GPU, tf32'))
    print(Benchmark(lambda: mnp.dot(A16, A16),
                    desc='product on the GPU, fp16'))
    print(Benchmark(lambda: A_cpu.copyto(gpu()),
                    desc='copy from CPU to the GPU'))
else:
    print('No GPU: there is nothing to compare the CPU with.')
```

```{.python .input #gpus-devices-memory-the-execution-queue-2}
%%tab pytorch
if torch.cuda.is_available():
    A_cpu = A.cpu()  # The same matrix in main memory
    A16 = A.bfloat16()
    print(Benchmark(lambda: A_cpu @ A_cpu, warmup=1, repeats=3,
                    desc='product on the CPU, fp32'))
    print(Benchmark(lambda: A @ A, desc='product on the GPU, tf32'))
    print(Benchmark(lambda: A16 @ A16, desc='product on the GPU, bf16'))
    print(Benchmark(lambda: A_cpu.to(gpu()),
                    desc='copy from CPU to the GPU'))
else:
    print('No CUDA device: there is nothing to compare the CPU with.')
```

```{.python .input #gpus-devices-memory-the-execution-queue-2}
%%tab tensorflow
if num_gpus() > 0:
    with cpu():
        A_cpu = tf.identity(A)  # The same matrix in main memory
    A16 = tf.cast(A, tf.bfloat16)
    def cpu_product():
        with cpu():
            return A_cpu @ A_cpu
    @tf.function  # Eager mode would reuse a cached copy of A_cpu on the GPU
    def copy_to_gpu():
        with gpu():
            return tf.identity(A_cpu)
    print(Benchmark(cpu_product, warmup=1, repeats=3,
                    desc='product on the CPU, fp32'))
    print(Benchmark(lambda: A @ A, desc='product on the GPU, tf32'))
    print(Benchmark(lambda: A16 @ A16, desc='product on the GPU, bf16'))
    print(Benchmark(copy_to_gpu, desc='copy from CPU to the GPU'))
else:
    print('No GPU: there is nothing to compare the CPU with.')
```

```{.python .input #gpus-devices-memory-the-execution-queue-2}
%%tab jax
if num_gpus() > 0:
    A_cpu = jax.device_put(A, cpu())  # The same matrix in main memory
    A16 = A.astype(jnp.bfloat16)
    print(Benchmark(lambda: A_cpu @ A_cpu, warmup=1, repeats=3,
                    desc='product on the CPU, fp32'))
    print(Benchmark(lambda: A @ A, desc='product on the GPU, tf32'))
    print(Benchmark(lambda: A16 @ A16, desc='product on the GPU, bf16'))
    # Wait for each copy, so that the copies are timed one at a time
    print(Benchmark(lambda: jax.device_put(A_cpu, gpu()).block_until_ready(),
                    desc='copy from CPU to the GPU'))
else:
    print('No GPU: there is nothing to compare the CPU with.')
```

:begin_tab:`mxnet`
MXNet uses tf32 for fp32 matrix products by default. Its matrix product does
not accept bf16, so the 16-bit product here is in fp16, which runs on the
same tensor cores at the same rate.
:end_tab:

:begin_tab:`tensorflow`
TensorFlow uses tf32 for fp32 matrix products by default.
:end_tab:

:begin_tab:`jax`
JAX's default matrix-product precision chooses tf32 on this GPU.
:end_tab:

在现代 GPU 上，$4096 \times 4096$ 乘积在 2 ms 内完成，而 CPU 需要约 100 ms 到 2 s（大约 $100\times$ 到 $1000\times$ 的加速，取决于 CPU 核心数）。降到 16 位精度又把 GPU 时间砍掉近半，兑现了 :numref:`sec_numerics` 承诺的张量核心加速。

特别注意最后一行：仅仅把矩阵从 CPU 内存*拷贝*到 GPU，就比它到达之后做一次乘法还慢三到六倍——尽管乘法对每个被拷贝的元素执行 4096 次乘加。标准的主机拷贝先把数据经由*固定*（页锁定）的主机内存中转，GPU 的 DMA 引擎才能直接拉取；预先固定批次可以省掉这次额外拷贝，并让传输与计算重叠（:numref:`sec_hardware`）。

## GPU 内存

### 内存的三个视图

问一个训练脚本用多少 GPU 内存，可能得到三个不同的数，取决于你查询的是栈的哪一层。直接向 CUDA 驱动请求内存很慢，所以框架内部运行一个*缓存分配器*：从驱动抓取大块内存板，再细分给各个张量，释放的板被保留以备复用、而非立即归还。这形成三个嵌套的内存视图（:numref:`fig_bg_allocator`）：活跃张量当前占用的字节、框架分配器保留的更大内存池、以及 CUDA 驱动分配给进程的总内存（`nvidia-smi` 显示的数字）。

![三个内存视图层层嵌套：驱动分配给进程的内存（nvidia-smi 所报告的）包含分配器保留的块，后者又包含活跃数组。](../img/bg-allocator.svg)
:label:`fig_bg_allocator`

:begin_tab:`mxnet`
`npx.gpu_memory_info(0)` 在 `gpu().empty_cache()` 之后从 CUDA 驱动查询设备级空闲/总字节数。
:end_tab:

:begin_tab:`pytorch`
`torch.cuda.memory_allocated()` 报告活跃张量字节数，`torch.cuda.memory_reserved()` 报告缓存分配器的内存池。
:end_tab:

:begin_tab:`tensorflow`
`tf.config.experimental.get_memory_info('GPU:0')` 报告 TensorFlow GPU 分配器内的 `'current'` 与 `'peak'` 活跃字节。
:end_tab:

:begin_tab:`jax`
`gpu().memory_stats()` 报告 JAX 预分配 GPU 池内的 `'bytes_in_use'` 与 `'peak_bytes_in_use'`。
:end_tab:
我们分配一个 1 GiB 的 float32 张量再立即删除，观察这些计数器的反应：

```{.python .input #gpus-devices-memory-gpu-memory}
%%tab mxnet
if num_gpus() > 0:
    gpu().empty_cache()
    npx.waitall()
    free_start, _ = npx.gpu_memory_info(0)
    def report(tag):
        npx.waitall()
        free, _ = npx.gpu_memory_info(0)
        print(f'{tag}: {(free_start - free) / 2**20:7.1f} MiB more used')
    big = mnp.zeros((256, 1024, 1024), device=gpu())  # 1 GiB of float32
    report('after creating big')
    del big
    report('after deleting it ')
    gpu().empty_cache()
    report('after empty_cache ')
else:
    print('No GPU: gpu_memory_info() queries the CUDA driver.')
```

```{.python .input #gpus-devices-memory-gpu-memory}
%%tab pytorch
if torch.cuda.is_available():
    def report(tag):
        print(f'{tag}: {torch.cuda.memory_allocated() / 2**20:7.1f} MiB '
              f'allocated, {torch.cuda.memory_reserved() / 2**20:7.1f} MiB '
              'reserved')
    big = torch.zeros(256, 1024, 1024, device=gpu())  # 1 GiB of float32
    report('after creating big')
    del big
    report('after deleting it ')
else:
    print('No CUDA device: both counters read 0 on the CPU.')
```

```{.python .input #gpus-devices-memory-gpu-memory}
%%tab tensorflow
if num_gpus() > 0:
    def report(tag):
        info = tf.config.experimental.get_memory_info('GPU:0')
        print(f'{tag}: {info["current"] / 2**20:7.1f} MiB in use, '
              f'{info["peak"] / 2**20:7.1f} MiB peak')
    with gpu():
        big = tf.zeros((256, 1024, 1024))  # 1 GiB of float32
    report('after creating big')
    del big
    report('after deleting it ')
else:
    print('No GPU: get_memory_info() tracks only GPU and TPU allocators.')
```

```{.python .input #gpus-devices-memory-gpu-memory}
%%tab jax
if num_gpus() > 0:
    def report(tag):
        s = gpu().memory_stats()
        print(f'{tag}: {s["bytes_in_use"] / 2**20:7.1f} MiB in use, '
              f'{s["peak_bytes_in_use"] / 2**20:7.1f} MiB peak')
    big = jnp.zeros((256, 1024, 1024))  # 1 GiB of float32
    big.block_until_ready()
    report('after creating big')
    del big
    report('after deleting it ')
else:
    print('No GPU: memory_stats() returns None on the CPU backend.')
```

:begin_tab:`mxnet`
MXNet 只报告驱动级用量，`empty_cache()` 归还内存板后即下降。
:end_tab:

删除 `big` 释放了 1 GiB 的活跃张量，但框架的缓存分配器把释放的 1 GiB 内存板留在保留池里，`nvidia-smi` 因此纹丝不动。（绝不要在训练循环内强行把内存板归还 CUDA 驱动——那会在每一步增加缓慢的驱动分配。）最外层的驱动视图划定硬性的内存耗尽上限，因为驱动发不出超过显卡物理容量的内存。要诊断内存究竟*去向何处*，需检视活跃字节计数器，尤其是单次调用达到的*峰值*内存——它决定一步是成功还是以内存耗尽（OOM）崩溃。

:begin_tab:`pytorch`
`torch.cuda.reset_peak_memory_stats()` 与 `torch.cuda.max_memory_allocated()` 度量任意调用的精确峰值活跃内存增量：
:end_tab:

:begin_tab:`jax`
由于 XLA 对编译函数静态规划内存，`compiled.memory_analysis().temp_size_in_bytes` 报告输入输出之外的临时工作区/激活字节：
:end_tab:

:begin_tab:`mxnet`
MXNet 的 C++ 缓存分配器不向 Python 暴露活跃张量或峰值字节计数器；请用 `nvidia-smi` 或框架级剖析器检视设备内存。
:end_tab:
```{.python .input #gpus-devices-memory-three-views-of-memory-1}
%%tab pytorch
def peak_memory(f, *args):  #@save
    """Extra peak GPU memory allocated by f(*args), in bytes."""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    f(*args)
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - base
```

```{.python .input #gpus-devices-memory-three-views-of-memory-1}
%%tab jax
def peak_memory(f, *args):  #@save
    """Temporary memory that XLA reserves to run jax.jit(f) on args, in
    bytes."""
    compiled = jax.jit(f).lower(*args).compile()
    return compiled.memory_analysis().temp_size_in_bytes
```

### 训练期间的内存
:label:`subsec_memory_during_training`

:numref:`sec_parameters` 确立了 fp32 Adam 训练的静态内存下限：$N$ 个参数需 $16N$ 字节（$4N$ 权重、$4N$ 梯度、$8N$ Adam 动量）。在实际训练步中，第四项加入其中：*激活*。反向传播必须保留中间的前向输出、直到反向传播消费它们，而且与静态的 $16N$ 不同，激活内存随小批量大小与层宽线性伸缩。我们可以在测量之前就把它算出来：考虑一个宽 4096、输入 1024 维的三隐藏层 MLP（$N \approx 3.8 \times 10^7$ 个参数，故 $4N \approx 144$ MiB），批量 4096。三个隐藏层输出各是 $4096 \times 4096$ 的 fp32 张量、64 MiB（共 192 MiB），已经比权重本身还大三分之一。

:begin_tab:`mxnet`
由于 MXNet 不在 Python 中暴露每步的活跃字节分配器计数器，本小节没有 MXNet 代码；下面的解析 $16N$ 加激活预算原样适用。
:end_tab:

```{.python .input #gpus-devices-memory-what-fills-memory-during-training}
%%tab pytorch
if torch.cuda.is_available():
    start = torch.cuda.memory_allocated()
    def allocated():  # Memory in use beyond that at the start of the cell
        return f'{(torch.cuda.memory_allocated() - start) / 2**20:7.1f} MiB'
    net = nn.Sequential(nn.Linear(1024, 4096), nn.ReLU(),
                        nn.Linear(4096, 4096), nn.ReLU(),
                        nn.Linear(4096, 4096), nn.ReLU(),
                        nn.Linear(4096, 10)).to(gpu())
    optimizer = torch.optim.Adam(net.parameters())
    X = torch.randn(4096, 1024, device=gpu())
    y = torch.randint(0, 10, (4096,), device=gpu())
    print('weights           ', allocated())
    loss = F.cross_entropy(net(X), y)
    print('+ activations     ', allocated())
    loss.backward()
    print('+ gradients       ', allocated())
    optimizer.step()
    print('+ optimizer state ', allocated())
else:
    print('No CUDA device: run this cell on a GPU to see the four readings.')
```

```{.python .input #gpus-devices-memory-what-fills-memory-during-training}
%%tab tensorflow
if num_gpus() > 0:
    start = tf.config.experimental.get_memory_info('GPU:0')['current']
    def in_use():  # Memory in use beyond that at the start of the cell
        info = tf.config.experimental.get_memory_info('GPU:0')
        return f'{(info["current"] - start) / 2**20:7.1f} MiB'
    with gpu():
        net = tf.keras.Sequential(
            [tf.keras.layers.Dense(4096, activation='relu'),
             tf.keras.layers.Dense(4096, activation='relu'),
             tf.keras.layers.Dense(4096, activation='relu'),
             tf.keras.layers.Dense(10)])
        X = tf.random.normal((4096, 1024))
        y = tf.random.uniform((4096,), 0, 10, dtype=tf.int32)
        net(X)  # The first call creates the variables
    optimizer = tf.keras.optimizers.Adam()
    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    print('weights           ', in_use())
    with tf.GradientTape() as tape:
        loss = loss_fn(y, net(X, training=True))
    print('+ activations     ', in_use())
    grads = tape.gradient(loss, net.trainable_variables)
    print('+ gradients       ', in_use())
    optimizer.apply_gradients(zip(grads, net.trainable_variables))
    print('+ optimizer state ', in_use())
else:
    print('No GPU: run this cell on a GPU to see the four readings.')
```

```{.python .input #gpus-devices-memory-what-fills-memory-during-training}
%%tab jax
if num_gpus() > 0:
    start = gpu().memory_stats()['bytes_in_use']
    def in_use():  # Memory in use beyond that at the start of the cell
        s = gpu().memory_stats()
        return f'{(s["bytes_in_use"] - start) / 2**20:7.1f} MiB'
    rngs = nnx.Rngs(d2l.get_key())
    net = nnx.Sequential(nnx.Linear(1024, 4096, rngs=rngs), nnx.relu,
                         nnx.Linear(4096, 4096, rngs=rngs), nnx.relu,
                         nnx.Linear(4096, 4096, rngs=rngs), nnx.relu,
                         nnx.Linear(4096, 10, rngs=rngs))
    key1, key2 = jax.random.split(d2l.get_key())
    X = jax.random.normal(key1, (4096, 1024))
    y = jax.random.randint(key2, (4096,), 0, 10)
    def loss(model):
        logits = model(X)
        return optax.softmax_cross_entropy_with_integer_labels(
            logits, y).mean()
    jax.block_until_ready(nnx.state(net))
    print('weights                ', in_use())
    grads = jax.block_until_ready(nnx.grad(loss)(net))
    print('+ gradients            ', in_use())
    optimizer = nnx.Optimizer(net, optax.adam(1e-3), wrt=nnx.Param)
    jax.block_until_ready(optimizer.opt_state)
    print('+ optimizer state      ', in_use())
    graphdef, params = nnx.split(net)
    grad_fn = jax.grad(lambda params: loss(nnx.merge(graphdef, params)))
    planned = peak_memory(grad_fn, params)
    print(f'activations (planned)  {planned / 2**20:7.1f} MiB')
else:
    print('No GPU: run this cell on a GPU to see the terms arrive.')
```

这些读数勾勒出一个训练步的完整生命周期：权重（$4N$ 字节）加输入先驻留内存；前向传播加入被存储的激活（约 192 MiB，超过权重）；反向传播消费并释放这些激活、同时具体化梯度（$4N$）；第一次优化器步分配 Adam 的两个动量（$8N$）。:numref:`fig_bg_step-memory` 画出不含 16 MiB 输入批的四个阶段。从第二步起，内存在每步之内涨落：前向传播把激活压到权重与 Adam 动量之上，反向传播用梯度替换它们。峰值至多是静态的 $16N$ 加激活；当循环在下次前向传播之前释放旧梯度时，峰值还要低至多 $4N$。
激活把内存推到临界点时，缩小批量是最快的杠杆，因为它削减激活足迹而不改架构。反之，若内存*逐步*稳步攀升，则要找让旧计算图存活的泄漏——经典元凶是把原始损失张量未经 detach 就追加进 Python 列表。

:begin_tab:`pytorch`
`optimizer.zero_grad()` 默认释放梯度（`set_to_none=True`），因此在前向传播之前调用它的循环在存储激活期间只持有 $12N$ 字节，而非 $16N$。
:end_tab:

![宽度 4096、批量 4096 的 MLP 在第一个训练步各阶段之后的内存占用。不计输入批。前向传播把三个被存储的激活加到权重（$4N$）之上。反向传播释放激活、留下梯度（$4N$）。优化器步加上 Adam 的两个动量（$8N$）。](../img/bg-step-memory.svg)
:label:`fig_bg_step-memory`

### 激活检查点
:label:`subsec_activation_checkpointing`

激活内存还有第二个架构层面的杠杆。标准的反向传播存储每层的中间输出，却只在反向扫过时读它一次。*激活检查点*（activation checkpointing，又称*梯度检查点*或*重物化*，:cite:`Chen.Xu.Zhang.ea.2016`）在前向传播中丢弃大部分中间激活、只保留所选段边界处的输入，并在反向传播期间即时重算每段内部的激活。（尽管共用一个词，这种内存内技术与 :numref:`sec_read_write` 的磁盘检查点无关。）

把 $K$ 个均匀的层划成每段 $s$ 层，只需存储 $K/s$ 个段边界，加上活跃段内的 $s$ 个活跃激活（约 $K/s + s$ 个张量，而非 $K$ 个）。取 $s = \sqrt{K}$ 把峰值激活内存从 $O(K)$ 降到 $O(\sqrt{K})$。代价是反向传播期间每段多做一次前向传播（:numref:`fig_bg_activation_checkpoint`）。由于线性层的反向传播算两次矩阵乘（输入梯度与权重梯度）、前向只算一次，加一次前向传播把整步计算从约 3 个前向等价量增至 4 个：约 33% 的粗略上界，取决于硬件与层构成。

![(a) 标准反向传播存储每一层的激活。(b) 检查点只存储段的输入（实心），并在反向传播期间重算段内的激活（空心）。$K$ 层按 $\sqrt{K}$ 层分段时，存储的激活从 $O(K)$ 降到 $O(\sqrt{K})$，代价是多一次前向传播。](../img/bg-activation-checkpoint.svg)
:label:`fig_bg_activation_checkpoint`

激活检查点在深层同构块堆叠上大放异彩，例如我们的残差 MLP（:numref:`sec_model_construction`）与现代 transformer。下面定义权重为 $\mathcal{N}(0, 0.01^2)$、偏置为零的 `ResidualBlock`，以及把块分段、支持可选检查点的 `run_stack` 助手。

```{.python .input #gpus-devices-memory-trading-compute-for-memory-activation-checkpointing-1}
%%tab pytorch
class ResidualBlock(nn.Module):
    def __init__(self, num_hiddens):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(num_hiddens, num_hiddens), nn.ReLU(),
            nn.Linear(num_hiddens, num_hiddens))
        for layer in self.body[0], self.body[2]:
            nn.init.normal_(layer.weight, std=0.01)
            nn.init.zeros_(layer.bias)

    def forward(self, X):
        return X + self.body(X)

def run_stack(blocks, X, use_checkpoint=False, segment_size=4):
    for start in range(0, len(blocks), segment_size):
        stop = min(start + segment_size, len(blocks))
        # Bind this segment's range now: the backward pass calls segment
        # again after the loop has moved on
        def segment(X, start=start, stop=stop):
            for i in range(start, stop):
                X = blocks[i](X)
            return X
        X = checkpoint(segment, X, use_reentrant=False) \
            if use_checkpoint else segment(X)
    return X
```

```{.python .input #gpus-devices-memory-trading-compute-for-memory-activation-checkpointing-1}
%%tab tensorflow
class ResidualBlock(tf.keras.layers.Layer):
    def __init__(self, num_hiddens, **kwargs):
        super().__init__(**kwargs)
        normal = tf.keras.initializers.RandomNormal  # One instance per layer
        self.body = tf.keras.Sequential([
            tf.keras.layers.Dense(num_hiddens, activation='relu',
                                  kernel_initializer=normal(stddev=0.01)),
            tf.keras.layers.Dense(num_hiddens,
                                  kernel_initializer=normal(stddev=0.01))])

    def call(self, X):
        return X + self.body(X)

def run_stack(blocks, X, use_checkpoint=False, segment_size=4):
    for start in range(0, len(blocks), segment_size):
        # Bind this segment's blocks now: the backward pass calls segment
        # again after the loop has moved on
        def segment(X, segment_blocks=blocks[start:start + segment_size]):
            for blk in segment_blocks:
                X = blk(X)
            return X
        f = tf.recompute_grad(segment) if use_checkpoint else segment
        X = f(X)
    return X
```

```{.python .input #gpus-devices-memory-trading-compute-for-memory-activation-checkpointing-1}
%%tab jax
class ResidualBlock(nnx.Module):
    def __init__(self, num_hiddens, *, rngs):
        normal = nnx.initializers.normal(0.01)
        self.body = nnx.Sequential(
            nnx.Linear(num_hiddens, num_hiddens, kernel_init=normal,
                       rngs=rngs), nnx.relu,
            nnx.Linear(num_hiddens, num_hiddens, kernel_init=normal,
                       rngs=rngs))

    def __call__(self, X):
        return X + self.body(X)

def run_stack(graphdef, states, X, use_checkpoint=False, segment_size=4):
    def segment(segment_states, X):
        for state in segment_states:
            X = nnx.merge(graphdef, state)(X)
        return X
    f = jax.checkpoint(segment) if use_checkpoint else segment
    for start in range(0, len(states), segment_size):
        X = f(states[start:start + segment_size], X)
    return X
```

:begin_tab:`mxnet`
MXNet 在 Python 中没有逐段检查点 API（只有面向混合图的进程级开关 `MXNET_BACKWARD_DO_MIRROR=1`），因此本小节没有 MXNet 代码。
:end_tab:

:begin_tab:`pytorch`
`torch.utils.checkpoint.checkpoint(segment, X, use_reentrant=False)` 丢弃 `segment` 内部的中间激活、保存并恢复 RNG 状态（保持 dropout 一致），并在 `backward()` 期间重跑 `segment`。
:end_tab:

:begin_tab:`tensorflow`
`tf.recompute_grad(segment)` 包装 `segment`，使 `GradientTape` 只保留其段边界输入，并在反向扫过时重算内部激活。
:end_tab:

:begin_tab:`jax`
`jax.checkpoint`（或 `jax.remat`）变换一个纯函数（经 `nnx.split` 获得），使 `jax.grad` 只保存段边界输入、并在反向传播期间重物化内部激活。
:end_tab:
先做一个正确性检查：重算激活绝不能改变数学。我们在一个八块堆叠、切成两个检查点段的设置上验证全部梯度与标准反向传播一致。

```{.python .input #gpus-devices-memory-trading-compute-for-memory-activation-checkpointing-2}
%%tab pytorch
blocks = nn.Sequential(*[ResidualBlock(64) for _ in range(8)])
X = torch.randn(32, 64)

def stack_grads(use_checkpoint):
    blocks.zero_grad(set_to_none=True)
    run_stack(blocks, X, use_checkpoint).sum().backward()
    return [p.grad.clone() for p in blocks.parameters()]

for g, g_ckpt in zip(stack_grads(False), stack_grads(True)):
    assert torch.allclose(g, g_ckpt)
print('checkpointed gradients match the ordinary ones')
```

```{.python .input #gpus-devices-memory-trading-compute-for-memory-activation-checkpointing-2}
%%tab tensorflow
blocks = [ResidualBlock(64) for _ in range(8)]
X = tf.random.normal((32, 64))

def stack_grads(use_checkpoint):
    with tf.GradientTape() as tape:
        loss = tf.reduce_sum(run_stack(blocks, X, use_checkpoint))
    params = [v for blk in blocks for v in blk.trainable_variables]
    return tape.gradient(loss, params)

for g, g_ckpt in zip(stack_grads(False), stack_grads(True)):
    assert np.allclose(g, g_ckpt)
print('checkpointed gradients match the ordinary ones')
```

```{.python .input #gpus-devices-memory-trading-compute-for-memory-activation-checkpointing-2}
%%tab jax
X = jax.random.normal(d2l.get_key(), (32, 64))
blocks = [ResidualBlock(64, rngs=nnx.Rngs(d2l.get_key())) for _ in range(8)]
split_blocks = [nnx.split(block) for block in blocks]
graphdef = split_blocks[0][0]
states = [state for _, state in split_blocks]

def stack_grads(use_checkpoint):
    loss = lambda states: run_stack(graphdef, states, X,
                                    use_checkpoint).sum()
    return jax.tree_util.tree_leaves(jax.grad(loss)(states))

for g, g_ckpt in zip(stack_grads(False), stack_grads(True)):
    assert jnp.allclose(g, g_ckpt)
print('checkpointed gradients match the ordinary ones')
```

正确性检查随处可跑；要度量内存—计算的权衡，我们换到 GPU 上、用更深的 16 块堆叠（宽 1024、批量 8192）、按四块分段，同时报告*步内存*（参数与输入之外的峰值内存）与经 `Benchmark` 测得的挂钟时间。

```{.python .input #gpus-devices-memory-trading-compute-for-memory-activation-checkpointing-3}
%%tab pytorch
if torch.cuda.is_available():
    blocks = nn.Sequential(*[ResidualBlock(1024) for _ in range(16)]).to(gpu())
    X = torch.randn(8192, 1024, device=gpu())
    def step(use_checkpoint):
        blocks.zero_grad(set_to_none=True)
        run_stack(blocks, X, use_checkpoint).sum().backward()
    for use_checkpoint in (False, True):
        timing = Benchmark(lambda: step(use_checkpoint))
        blocks.zero_grad(set_to_none=True)  # Gradients count as step memory
        peak = peak_memory(step, use_checkpoint)
        print(f'checkpointing={use_checkpoint!s:5}  step memory '
              f'{peak / 2**20:5.0f} MiB, {timing.time * 1e3:5.1f} ms per step')
else:
    print('No CUDA device: the peak-memory comparison needs a GPU.')
```

```{.python .input #gpus-devices-memory-trading-compute-for-memory-activation-checkpointing-3}
%%tab tensorflow
if num_gpus() > 0:
    with gpu():
        blocks = [ResidualBlock(1024) for _ in range(16)]
        X = tf.random.normal((8192, 1024))
        run_stack(blocks, X)  # Create the variables
    params = [v for blk in blocks for v in blk.trainable_variables]
    @tf.function  # One graph for each value of use_checkpoint
    def step(use_checkpoint):
        with tf.GradientTape() as tape:
            loss = tf.reduce_sum(run_stack(blocks, X, use_checkpoint))
        return tape.gradient(loss, params)
    for use_checkpoint in (False, True):
        step(use_checkpoint)  # Trace and warm up
        tf.test.experimental.sync_devices()
        start = tf.config.experimental.get_memory_info('GPU:0')['current']
        tf.config.experimental.reset_memory_stats('GPU:0')
        timing = Benchmark(lambda: step(use_checkpoint), warmup=0)
        peak = tf.config.experimental.get_memory_info('GPU:0')['peak'] - start
        print(f'checkpointing={use_checkpoint!s:5}  step memory '
              f'{peak / 2**20:5.0f} MiB, {timing.time * 1e3:5.1f} ms per step')
else:
    print('No GPU: the peak-memory comparison needs a GPU.')
```

```{.python .input #gpus-devices-memory-trading-compute-for-memory-activation-checkpointing-3}
%%tab jax
if num_gpus() > 0:
    X = jax.random.normal(d2l.get_key(), (8192, 1024))
    blocks = [ResidualBlock(1024, rngs=nnx.Rngs(d2l.get_key()))
              for _ in range(16)]
    split_blocks = [nnx.split(block) for block in blocks]
    graphdef = split_blocks[0][0]
    states = [state for _, state in split_blocks]
    for use_checkpoint in (False, True):
        step = jax.jit(jax.grad(lambda states: run_stack(
            graphdef, states, X, use_checkpoint).sum()))
        plan = step.lower(states).compile().memory_analysis()
        timing = Benchmark(lambda: step(states))
        peak = plan.temp_size_in_bytes + plan.output_size_in_bytes
        print(f'checkpointing={use_checkpoint!s:5}  step memory '
              f'{peak / 2**20:5.0f} MiB, {timing.time * 1e3:5.1f} ms per step')
else:
    print('No GPU: the peak-memory comparison needs a GPU.')
```

:begin_tab:`tensorflow`
与我们计时的所有 TensorFlow 代码一样，该步经 `tf.function` 编译。
:end_tab:

:begin_tab:`jax`
步内存是编译后的步计划在其输入之外使用的内存：临时数组（主要是激活）加上它的输出——梯度。`peak_bytes_in_use` 不行，因为 JAX 无法重置它，而前面的单元格已经抬高了它。
:end_tab:

不检查点时，反向传播要同时保存全部 16 块的激活；按四块分段只需保存四个段边界加一个活跃段，把步内存从约 1.1 GiB 削到 0.4–0.5 GiB，计算时间只多约四分之一（在我们的 33% 粗略界限之内）。如此划算的交换，让激活检查点成为训练大型 transformer 与深层视觉模型的标准做法。

## 设备感知的 Trainer
:label:`subsec_device_aware_trainer`

现在终于可以把 `num_gpus` 接进 `d2l.Trainer`。把规则付诸实践只需两步：训练开始前把模型参数放到目标设备上，并在每步开始时把小批量搬到该设备。

```{.python .input #gpus-devices-memory-the-trainer-now-with-devices-1}
%%tab mxnet
@d2l.add_to_class(d2l.Trainer)  #@save
def __init__(self, max_epochs, num_gpus=0, gradient_clip_val=0):
    self.save_hyperparameters()
    self.gpus = [d2l.gpu(i) for i in range(min(num_gpus, d2l.num_gpus()))]
    self.board = d2l.ProgressBoard(xlabel='epoch', ylabel='loss')

@d2l.add_to_class(d2l.Trainer)  #@save
def prepare_batch(self, batch):
    # Move to the CPU too: a DataLoader with worker processes delivers its
    # minibatches in shared memory, cpu_shared(0), and a hybridized model
    # refuses inputs that are not on the device of its parameters, cpu(0)
    device = self.gpus[0] if self.gpus else d2l.cpu()
    return [a.to_device(device) for a in batch]

@d2l.add_to_class(d2l.Trainer)  #@save
def prepare_model(self, model):
    self.model = model
    if self.gpus:
        # Works even while the parameters still wait for their shapes
        model.reset_device(self.gpus[0])
```

```{.python .input #gpus-devices-memory-the-trainer-now-with-devices-1}
%%tab pytorch
@d2l.add_to_class(d2l.Trainer)  #@save
def __init__(self, max_epochs, num_gpus=0, gradient_clip_val=0):
    self.save_hyperparameters()
    self.gpus = [d2l.gpu(i) for i in range(min(num_gpus, d2l.num_gpus()))]
    self.board = d2l.ProgressBoard(xlabel='epoch', ylabel='loss')

@d2l.add_to_class(d2l.Trainer)  #@save
def prepare_batch(self, batch):
    if self.gpus:
        batch = [d2l.to(a, self.gpus[0]) for a in batch]
    return batch

@d2l.add_to_class(d2l.Trainer)  #@save
def prepare_model(self, model):
    self.model = model
    if self.gpus:
        model.to(self.gpus[0])
        # Pick convolution algorithms by timing, unless determinism is wanted
        torch.backends.cudnn.benchmark = not (
            torch.are_deterministic_algorithms_enabled()
            or torch.backends.cudnn.deterministic)
    # Lazy parameters get their shapes from a dry pass on the device, then
    # the model's weight_init, if it has one, before the optimizer exists
    if any(isinstance(p, nn.parameter.UninitializedParameter)
           for p in model.parameters()):
        loader = (self.train_dataloader if self.train_dataloader is not None
                  else self.val_dataloader)  # `evaluate` has no training data
        batch = self.prepare_batch(next(iter(loader)))
        model.apply_init(batch[:-1], getattr(model, 'weight_init', None))
```

```{.python .input #gpus-devices-memory-the-trainer-now-with-devices-1}
%%tab tensorflow
@d2l.add_to_class(d2l.Trainer)  #@save
def __init__(self, max_epochs, num_gpus=0, gradient_clip_val=0):
    self.save_hyperparameters()
    self.gpus = [d2l.gpu(i) for i in range(min(num_gpus, d2l.num_gpus()))]
    self.board = d2l.ProgressBoard(xlabel='epoch', ylabel='loss')

@d2l.add_to_class(d2l.Trainer)  #@save
def prepare_batch(self, batch):
    if self.gpus:
        # tf.data.Dataset emits batches on CPU. Re-wrap them inside the
        # GPU device context so subsequent ops keep their inputs on-device
        # rather than incurring an implicit copy each step.
        with self.gpus[0]:
            batch = [tf.identity(a) for a in batch]
    return batch
```

```{.python .input #gpus-devices-memory-the-trainer-now-with-devices-1}
%%tab jax
@d2l.add_to_class(d2l.Trainer)  #@save
def __init__(self, max_epochs, num_gpus=0, gradient_clip_val=0):
    self.save_hyperparameters()
    self.gpus = [d2l.gpu(i) for i in range(min(num_gpus, d2l.num_gpus()))]
    self.board = d2l.ProgressBoard(xlabel='epoch', ylabel='loss')

@d2l.add_to_class(d2l.Trainer)  #@save
def prepare_batch(self, batch):
    if self.gpus:
        batch = [d2l.to(a, self.gpus[0]) for a in batch]
    return batch
```

`min(num_gpus, d2l.num_gpus())` 把 `num_gpus` 当作上限而非硬性要求：在没有 GPU 的机器上 `self.gpus` 为空、训练无缝运行在 CPU 上——这正是全书其余部分每次 `Trainer(num_gpus=1)` 调用背后的回退机制。

GPU 训练一个小模型究竟能快多少？虽然 $4096 \times 4096$ 矩阵乘法提速了约 $100\times$ 或更多，端到端的训练循环还包含数据加载、Python 分发与更小的层。下面测量一个由两个 256 宽残差块（:numref:`subsec_activation_checkpointing`）构成的 Fashion-MNIST 分类器，权重 $\mathcal{N}(0, 0.01^2)$、偏置为零。

```{.python .input #gpus-devices-memory-the-trainer-now-with-devices-3}
%%tab mxnet
class ResidualBlock(nn.Block):
    def __init__(self, num_hiddens):
        super().__init__()
        self.body = nn.Sequential()
        self.body.add(nn.Dense(num_hiddens, activation='relu',
                               in_units=num_hiddens),
                      nn.Dense(num_hiddens, in_units=num_hiddens))

    def forward(self, X):
        return X + self.body(X)

class ResMLPClassifier(d2l.Classifier):
    def __init__(self, num_hiddens=256, num_blocks=2, lr=0.1):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.Sequential()
        self.net.add(nn.Dense(num_hiddens, activation='relu', in_units=784),
                     *[ResidualBlock(num_hiddens) for _ in range(num_blocks)],
                     nn.Dense(10, in_units=num_hiddens))
        self.net.initialize(init.Normal(sigma=0.01))
```

```{.python .input #gpus-devices-memory-the-trainer-now-with-devices-2}
%%tab pytorch
class ResMLPClassifier(d2l.Classifier):
    def __init__(self, num_hiddens=256, num_blocks=2, lr=0.1):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.Sequential(
            nn.Flatten(), nn.Linear(784, num_hiddens), nn.ReLU(),
            *[ResidualBlock(num_hiddens) for _ in range(num_blocks)],
            nn.Linear(num_hiddens, 10))
        for layer in self.net[1], self.net[-1]:  # The blocks set their own
            nn.init.normal_(layer.weight, std=0.01)
            nn.init.zeros_(layer.bias)
```

```{.python .input #gpus-devices-memory-the-trainer-now-with-devices-2}
%%tab tensorflow
class ResMLPClassifier(d2l.Classifier):
    def __init__(self, num_hiddens=256, num_blocks=2, lr=0.1):
        super().__init__()
        self.save_hyperparameters()
        normal = tf.keras.initializers.RandomNormal  # One instance per layer
        self.net = tf.keras.Sequential([
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(num_hiddens, activation='relu',
                                  kernel_initializer=normal(stddev=0.01)),
            *[ResidualBlock(num_hiddens) for _ in range(num_blocks)],
            tf.keras.layers.Dense(10, kernel_initializer=normal(stddev=0.01))])
```

```{.python .input #gpus-devices-memory-the-trainer-now-with-devices-2}
%%tab jax
class ResMLPClassifier(d2l.Classifier):
    def __init__(self, num_hiddens=256, num_blocks=2, lr=0.1, rngs=None):
        super().__init__()
        self.save_hyperparameters(ignore=['rngs'])
        rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
        normal = nnx.initializers.normal(0.01)
        self.net = nnx.Sequential(
            lambda x: x.reshape((x.shape[0], -1)),
            nnx.Linear(784, num_hiddens, kernel_init=normal, rngs=rngs),
            nnx.relu,
            *[ResidualBlock(num_hiddens, rngs=rngs) for _ in range(num_blocks)],
            nnx.Linear(num_hiddens, 10, kernel_init=normal, rngs=rngs))
```

:begin_tab:`mxnet`
由于上文没有 MXNet 的检查点代码，此单元格定义 :numref:`sec_model_construction` 残差块的 Gluon 版本；模型的 `initialize` 从 $\mathcal{N}(0, 0.01^2)$ 抽取全部权重。
:end_tab:

我们比较 Fashion-MNIST 上热身之后的一个 epoch，`num_gpus=0` 对照 `num_gpus=1`：

```{.python .input #gpus-devices-memory-the-trainer-now-with-devices-4}
%%tab mxnet, pytorch
data = d2l.FashionMNIST(batch_size=256)

def epoch_time(num_gpus):
    model = ResMLPClassifier()
    trainer = d2l.Trainer(max_epochs=1, num_gpus=num_gpus)
    trainer.board.display = False
    trainer.fit(model, data)  # The first epoch warms up
    return Benchmark(trainer.fit_epoch, warmup=0, repeats=1).time

for gpus in (0, 1):
    print(f'num_gpus={gpus}: {epoch_time(num_gpus=gpus):.1f} sec per epoch')
```

```{.python .input #gpus-devices-memory-the-trainer-now-with-devices-4}
%%tab tensorflow
data = d2l.FashionMNIST(batch_size=256)

def epoch_time(num_gpus):
    model = ResMLPClassifier()
    trainer = d2l.Trainer(max_epochs=1, num_gpus=num_gpus)
    trainer.board.display = False
    # TensorFlow runs operations on a GPU whenever there is one, and
    # num_gpus=0 only keeps the minibatches where they are: the CPU scope
    # keeps the whole run on the CPU
    with try_gpu() if num_gpus else cpu():
        trainer.fit(model, data)  # The first epoch warms up and compiles
        return Benchmark(trainer.fit_epoch, warmup=0, repeats=1).time

for gpus in (0, 1):
    print(f'num_gpus={gpus}: {epoch_time(num_gpus=gpus):.1f} sec per epoch')
```

```{.python .input #gpus-devices-memory-the-trainer-now-with-devices-4}
%%tab jax
data = d2l.FashionMNIST(batch_size=256)

def epoch_time(num_gpus):
    # JAX creates the parameters, and runs on the minibatches, on the default
    # device, the GPU whenever there is one: num_gpus=0 alone would not move
    # the run to the CPU, so we set the default device
    with jax.default_device(try_gpu() if num_gpus else cpu()):
        model = ResMLPClassifier()
        trainer = d2l.Trainer(max_epochs=1, num_gpus=num_gpus)
        trainer.board.display = False
        trainer.fit(model, data)  # The first epoch warms up and compiles
        return Benchmark(trainer.fit_epoch, warmup=0, repeats=1).time

for gpus in (0, 1):
    print(f'num_gpus={gpus}: {epoch_time(num_gpus=gpus):.1f} sec per epoch')
```

这个加速比是一剂清醒剂：在这个微小的 Fashion-MNIST 网络上，一个 GPU epoch 至多比 CPU 快几倍，远不及 $4096 \times 4096$ 矩阵乘法上 $100\times$ 的增益。这里最大的矩阵只有 $784 \times 256$，GPU 大量闲置，时钟被数据加载与内核启动开销主导。只有当大卷积、注意力头与宽线性层主导负载时——下一章起正是如此——GPU 才开始兑现。

从内存角度看，这个小的 SGD 模型轻松装下、还剩数 GB。然而回到 80 亿参数的模型：缩小批量、启用激活检查点能驯服激活内存，但 fp32 权重、梯度与 Adam 动量那 128 GB 的静态下限纹丝不动，而且记住 `Trainer` 无法在 OOM 之前提前警告你。信封背面的内存预算始终不可或缺；而突破单设备内存的扩展引向 :numref:`chap_performance` 的多 GPU 并行。

## 小结

每个张量与模型参数都驻留在特定设备上，每个运算都要求其操作数在同一设备上。由于主机—设备传输远慢于 GPU 计算，应预先一次性放置模型、在步边界搬运批次、并把内层循环留在设备上。GPU 经命令队列异步执行，这意味着 Python 只在同步点（如把标量转成 Python 浮点、NumPy 转换）停顿，而可靠的基准需要热身、显式同步与多次重复。训练内存由静态的模型/优化器状态加随批量变化的激活组成；激活检查点以约一次额外前向传播为代价，把激活内存从 $O(K)$ 削到 $O(\sqrt{K})$。最后，我们的设备感知 `Trainer` 自动完成单 GPU 放置，并在没有 GPU 时干净地退回 CPU。

## 练习

1. [code] **峰值内存。** 取一个宽度为 1024、4096、4096、4096、输出 10 的四层 MLP，用 Adam 训练，如 :numref:`subsec_memory_during_training`。利用该小节的核算方法，预测批量 64、256、1024 下一个训练步的峰值内存，计入权重、梯度、优化器状态以及反向传播保留的激活。然后在 GPU 上测量峰值。预测在哪里失灵？它省略了什么？

2. **检查点算术。** 在纸上推演 :numref:`fig_bg_activation_checkpoint` 的调度：16 个宽 1024 的 `ResidualBlock`、批量 8192。
    1. 指出反向传播必须保留的一个块内的数组，并数清它们的条目数。
    1. 计算反向传播峰值时持有的激活内存：不检查点，以及段大小为 1、2、4、8 块时。说明每种调度重复了多少前向计算。
    1. 这里你会选多大的段？它与 :numref:`subsec_activation_checkpointing` 中约 $\sqrt{K}$ 层分段的规则有何关系？

3. [code] **异步分发。** ● 两小题都使用 :numref:`subsec_async_dispatch` 的计时规则。
    1. 对 $n$ 从 256 到 8192，为一个 $n \times n$ 矩阵从 CPU 到 GPU 再回来的往返计时，并在设备上为一次 $n \times n$ 矩阵乘积计时。找出两者相等的 $n$；若在本范围内不相交，则从各自随 $n$ 的增长外推。依据你 GPU 公布的主机到设备带宽与矩阵乘吞吐预测这一交叉点，并解释预测与测量之间的任何差距。
    1. 若有两块 GPU，为一块 GPU 上执行 1000 次两个 $4096 \times 4096$ 矩阵的乘积计时，再测同一循环向两块 GPU 各发 500 次的方案。测量扩展性，解释异步分发如何让 Python 同时向两个设备发工作，并指出偏离线性扩展的来源。实验请以 `num_gpus() >= 2` 设防。

4. [code] **同步点。** ● 考虑 :numref:`subsec_device_aware_trainer` 中 `ResMLPClassifier` 在 GPU 上的训练运行。
    1. 列出一个训练步中的每个同步点——阅读 `Trainer.fit_epoch`、`Trainer.prepare_batch`、`Averager` 以及模型代码。把每个点归类为正确循环不可避免的、或可避免的插桩产物，并说明理由。
    1. 假设循环每步都把损失读成 Python 浮点。依据你的清单预测这次读出对默认 `ResMLPClassifier` 与 `ResMLPClassifier(num_hiddens=2048, num_blocks=8)` 各拖慢多少。然后对两个模型各在有/无读出时计一个 epoch 的时间，并解释四个计时。

    *改编自 PyTorch 文档
    [CUDA semantics](https://docs.pytorch.org/docs/stable/notes/cuda.html)。*

[Discussions](https://d2l.discourse.group/t/36758)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §5.7]{.kicker}

GPU、设备与内存预算<br>**设备放置 · PCIe 拷贝瓶颈 · 异步命令队列 · 3 个内存视图 · $O(\sqrt{K})$ 激活检查点**
:::
:::

::: {.slide title="为什么设备放置与内存预算支配规模"}
[硬件吞吐 vs. HBM 容量]{.kicker}

::: {.cols .vc}
::: {.col}
- **专用显存（HBM）：** 8B 模型在 `24 GB` GPU 上做 `bf16` 推理放得下（`16 GB` 权重），而 `fp32` Adam 训练在存储任何一个激活之前就需要 `128 GB` 静态状态。
- **同址要求：** 跨设备 PCIe 传输比矩阵乘法慢 $3\text{--}6\times$；所有输入、权重与缓冲必须驻留同一设备。
- **异步命令队列：** Python 把 GPU 内核入队后立即返回；每步的主机标量读出会卡住流水线。
:::

::: {.col .fig .big}
@fig:ch05-bg-gpu-three-constraints
:::
:::
:::

::: {.slide title="查询硬件设备并优雅回退 CPU"}
[设备抽象]{.kicker}

每个张量都住在特定设备上（`cpu()`、`gpu(i)`）。我们的 `try_gpu(i)` 助手在可用时选择 GPU `i`、否则干净回退 CPU，使笔记本随处原样运行：

@gpus-devices-memory-devices-3
:::

::: {.slide title="运算拒绝不匹配设备上的操作数" except="tensorflow"}
[没有静默的跨设备拷贝]{.kicker}

::: {.cols .vc}
::: {.col}
- 把 `X` 放在 GPU 0、`Y` 放在 GPU 1（或 CPU）后求 `X + Y` 会立即抛出运行时错误，使隐式 PCIe 拷贝永远不会拖慢训练循环：

@gpus-devices-memory-copying-between-devices-4
:::

::: {.col .fig}
@fig:ch05-bg-device-mismatch-guard
:::
:::
:::

::: {.slide title="TensorFlow 中的设备作用域与隐式拷贝" only="tensorflow"}
[TensorFlow 的设备策略]{.kicker}

::: {.cols .vc}
::: {.col}
- 启用 `set_device_policy('explicit')` 拒绝不匹配的操作数，使隐式 PCIe 传输永远不会拖慢内层循环：

@gpus-devices-memory-copying-between-devices-4
:::

::: {.col .fig}
@fig:ch05-bg-device-mismatch-guard
:::
:::
:::

::: {.slide title="显式设备传输：在边界拷一次"}
[跨设备搬动张量]{.kicker}

要组合不同设备上的张量，把 `X` 显式拷到 `Y` 的设备上：

::: {.cols .vc}
::: {.col}
@gpus-devices-memory-copying-between-devices-1

- **传输纪律：** 在循环边界处搬一次数据，并让每个内层循环运算留在单一设备上。
:::

::: {.col .fig}
![](../img/bg-copyto.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="把整棵模型树放到目标设备上"}
[参数与输入的同址]{.kicker}

::: {.cols .vc}
::: {.col}
- 在构建优化器**之前**把模型搬到或初始化到目标 GPU（使 Adam 动量分配在 GPU 上），并让 `forward` 内新建的张量在 `X.device` 上分配：

@gpus-devices-memory-models-on-a-device-1
:::

::: {.col .fig}
@fig:ch05-bg-model-optimizer-placement
:::
:::
:::

::: {.slide title="异步 GPU 执行：命令队列"}
[Python 如何驱动 GPU]{.kicker}

Python 不等 `B = A @ A`：它把内核启动推进 GPU 的**执行队列**后继续运行：

@gpus-devices-memory-don-t-break-the-pipeline-1

- **排队 vs. 计算：** 在 CPU 上入队 32 个 $4096 \times 4096$ 矩阵乘积只需几毫秒，而 GPU 清空队列需要几十毫秒。
:::

::: {.slide title="同步点卡住 CPU–GPU 流水线"}
[别打断流水线]{.kicker}

![](../img/bg-async-queue.svg){.nostretch width=82%}

- **什么触发同步停顿：** 调用 `loss.item()`、`float(loss)`、`print(tensor)`、`.numpy()`，或依张量值分支（`if loss < best:`），都会迫使 CPU 阻塞到 GPU 完成全部排队工作，Python 跟上期间 GPU 空转。
- **系统最佳实践：** 把每步损失累积在设备内的张量里，只在 epoch 结束时转成 Python 浮点。
:::

::: {.slide title="精确 GPU 基准的四条规则"}
[为异步内核计时]{.kicker}

::: {.cols .vc}
::: {.col}
- **热身 + 双重同步：** 先跑热身迭代，在启动 `perf_counter()` 之前同步，在停表之前再同步。
:::

::: {.col .fig}
@fig:ch05-bg-benchmark-four-rules
:::
:::
:::

::: {.slide title="遵守规则的基准助手"}
[为异步内核计时]{.kicker}

@-gpus-devices-memory-the-execution-queue-1
:::

::: {.slide title="4096×4096 矩阵乘 vs. PCIe 主机到设备拷贝"}
[计算吞吐 vs. 内存带宽]{.kicker}

给 CPU（`fp32`）上、GPU（`tf32` 与 16 位）上的 $4096 \times 4096$ 矩阵乘法，以及一次 CPU 到 GPU 的拷贝计时，揭示深度学习的根本硬件瓶颈：

@!gpus-devices-memory-the-execution-queue-2

- **GPU 上计算快 $100\text{--}1000\times$：** 张量核心在 `2 ms` 内完成 $4096^3 \approx 6.9 \times 10^{10}$ 次乘加（16 位精度再减半）。
- **PCIe 拷贝比矩阵乘慢 $3\text{--}6\times$：** 经 PCIe 拷贝 $4096^2 \times 4\text{ B} = 64\text{ MiB}$ 所花的时间，超过 GPU 上对每个元素执行一次 $4096$ 次乘加。
:::

::: {.slide title="GPU 内存的三个嵌套视图"}
[活跃张量 vs. 缓存分配器 vs. CUDA 驱动]{.kicker}

问一个进程用多少 GPU 内存，依你查询的内存层级不同会得到三个不同答案：

::: {.cols .vc}
::: {.col}
@!gpus-devices-memory-gpu-memory

- **为什么 `del big` 后 `nvidia-smi` 不变：** 框架使用**缓存分配器**，把释放的 GPU 内存板留在保留池中即时复用，避免缓慢的 CUDA 驱动调用。
:::

::: {.col .fig}
![](../img/bg-allocator.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="解剖一个训练步的内存" except="mxnet"}
[权重 + 激活 + 梯度 + 优化器动量]{.kicker}

跟踪 3 隐藏层 MLP（$1024 \to 4096 \to 4096 \to 4096 \to 10$，权重 $4N \approx 144\text{ MiB}$，批量 $B = 4096$）一个训练步的活跃 GPU 内存，可见四个内存组件如何先后到达：

@!gpus-devices-memory-what-fills-memory-during-training

- **激活超过权重（$+192\text{ MiB}$）：** 三个 $4096 \times 4096$ 隐藏输出（$3 \times 64\text{ MiB} = 192\text{ MiB}$）在 `forward` 期间驻留内存，在 `backward` 期间随梯度（$+144\text{ MiB}$）与 Adam 动量（$+288\text{ MiB}$）具体化而被释放。
:::

::: {.slide title="解剖一个训练步的内存" only="mxnet"}
[权重 + 激活 + 梯度 + 优化器动量]{.kicker}

::: {.cols .vc}
::: {.col}
- **静态参数状态（$16N \approx 576\text{ MiB}$）：** 权重（$4N = 144\text{ MiB}$）、梯度（$4N = 144\text{ MiB}$）与 Adam 动量（$8N = 288\text{ MiB}$）。
- **动态的前向激活（约 $192\text{ MiB}$）：** 三个 $4096 \times 4096$ 的 `fp32` 隐藏输出（$3 \times 64\text{ MiB}$），在前向/反向交界处达到峰值。
:::

::: {.col .fig .big}
@fig:ch05-bg-step-memory-timeline
:::
:::
:::

::: {.slide title="8B 模型装得进 24 GB 或 80 GB GPU 吗？"}
[静态 vs. 动态内存预算]{.kicker}

::: {.cols .vc}
::: {.col}
- **推理（`bf16` 下 `16 GB` vs. `fp32` 下 `32 GB`）：** `bf16` 装进单块 `24 GB` GPU，还剩 `8 GB` 给 KV 缓存/激活。
- **训练（仅头 `38.3 GB` vs. 全量 `fp32` Adam `128 GB`）：** 仅头微调装进一块 `80 GB` GPU；全量 `fp32` Adam 需要 $\ge 2$ 块 GPU。
- **激活 OOM（$O(K \cdot B \cdot T \cdot d)$）：** 先把微批量 $B$ 减半，再启用**激活检查点**。
:::

::: {.col .fig .big}
@fig:ch05-bg-8b-gpu-fit-matrix
:::
:::
:::

::: {.slide title="激活检查点：一次额外传播换 O(√K) 内存"}
[以计算换激活内存]{.kicker}

**激活检查点**（Chen 等, 2016）只存储段边界、其余在 `backward` 期间重算：

![](../img/bg-activation-checkpoint.svg){.nostretch width=55%}

- **峰值激活 $O(K) \to O(\sqrt{K})$：** 把 $K$ 层划成大小 $s$ 的段，持有 $K/s$ 个边界张量加 $s$ 个活跃内部张量（共 $K/s + s$ 个，在 $s = \sqrt{K}$ 时最小为 $2\sqrt{K}$ 个）。
- **有界的计算开销：** 重算每段多加一次前向传播（约 $20\text{--}30\%$ 额外步时）。
:::

::: {.slide title="实现逐段激活检查点" except="mxnet"}
[检查点化残差块堆叠]{.kicker}

::: {.cols .vc}
::: {.col}
@-gpus-devices-memory-trading-compute-for-memory-activation-checkpointing-1
:::

::: {.col .narrow}
- 把 `ResidualBlock` 模块按 `segment_size = 4` 分段，每段套上框架的检查点包装器，即以 $O(\sqrt{K})$ 内存产生精确梯度。
:::
:::
:::

::: {.slide title="检查点化的梯度与普通反向传播一致" except="mxnet"}
[检查点化残差块堆叠]{.kicker}

::: {.cols .vc}
::: {.col}
- 重算激活绝不能改变数学：八块堆叠切成两段后，每个梯度都与标准反向传播一致：

@gpus-devices-memory-trading-compute-for-memory-activation-checkpointing-2
:::

::: {.col .fig}
@fig:ch05-bg-sqrt-k-segments
:::
:::
:::

::: {.slide title="实测：步内存省 >50%，时间多 ~25%" except="mxnet"}
[GPU 上的 16 个残差块]{.kicker}

在 16 块残差堆叠（$d = 1024$、批量 $B = 8192$、四块分段）上，激活检查点把峰值步内存从约 $1.1\text{ GiB}$ 削到约 $0.45\text{--}0.5\text{ GiB}$：

@!gpus-devices-memory-trading-compute-for-memory-activation-checkpointing-3
:::

::: {.slide title="无逐段 API 时控制激活内存" only="mxnet"}
[控制激活足迹]{.kicker}

::: {.cols .vc}
::: {.col}
- **线性批量缩放（累积梯度）：** 把物理小批量 $B$ 减半即把激活内存减半，而跨 2 个半批累积保持等效步。
- **解析的 $\sqrt{K}$ 检查点法则：** 把 $K = 16$ 块切成 $s = \sqrt{16} = 4$ 块的段，把存储的激活从 $16$ 个减到 $16/4 + 4 = 8$ 个。
:::

::: {.col .fig .big}
@fig:ch05-bg-sqrt-k-segments
:::
:::
:::

::: {.slide title="把自动设备放置接进 d2l.Trainer"}
[设备感知的 Trainer]{.kicker}

::: {.cols .vc}
::: {.col}
@-gpus-devices-memory-the-trainer-now-with-devices-1
:::

::: {.col .narrow}
- `d2l.Trainer` 在 `prepare_model` 中把模型搬到 `self.gpus[0]`、在 `prepare_batch` 中搬每个小批量，没有 GPU 时回退 CPU。
:::
:::
:::

::: {.slide title="在 CPU 与 GPU 上为设备感知 Trainer 计时"}
[设备感知的 Trainer]{.kicker}

@!gpus-devices-memory-the-trainer-now-with-devices-4

- **为什么微型模型的 GPU 加速有限：** 在 256 宽的 Fashion-MNIST MLP 上矩阵至多 $784 \times 256$，数据加载与 Python 内核启动延迟占主导；只有当宽层、卷积与注意力主导计算时，GPU 才给出 $100\times$ 加速。
:::

::: {.slide title="概念自查：异步队列与激活内存"}
[概念自查]{.kicker}

用你的系统直觉回答这三个场景：

1. 训练循环在每个小批量步执行 `if loss < best_loss: best_loss = loss`（GPU 上）。为什么这一句 `if` 损害 GPU 利用率？应如何改写？
2. 某深层 transformer 堆叠 $K = 36$ 个相同的块。反向传播峰值时保存的块输入激活张量各是多少：不检查点（$s = 36$）、逐块检查点（$s = 1$）、最优段大小 $s = \sqrt{36} = 6$？
3. 删除一个 `2 GiB` 的 GPU 张量后，框架的已分配内存计数器下降 `2 GiB`，但 `nvidia-smi` 毫无变化。为什么？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **求值 Python `bool`（`loss < best_loss`）迫使每步一次 CPU–GPU 同步**、清空命令队列。修法：在设备上更新 `best_loss = minimum(best_loss, loss)`，每 epoch 读回一次。
2. **峰值保存的块激活（$K/s + s$）：** 不检查点保存 $36$ 个；$s = 1$ 保存 $36/1 + 1 = 37$ 个；最优 $s = 6$ 只保存 $36/6 + 6 = 12$ 个（缩减 $3\times$）。
3. **缓存分配器把释放的内存板留在保留池**，供后续张量复用而不归还 CUDA 驱动（即 `nvidia-smi` 所见的层级）。
:::
:::

::: {.slide title="小结：GPU、设备与内存预算"}
[要点]{.kicker}

::: {.cols .vc}
::: {.col}
- **同址与异步队列：** 构建优化器之前把模型搬到 GPU，在边界处每批传输一次，避免每步的主机同步停顿。
- **基准与内存视图：** GPU 计时前后始终热身并同步；区分活跃分配字节、缓存分配器池与 `nvidia-smi`。
- **激活检查点：** 以 $s = \sqrt{K}$ 给 $K$ 层分段，以约 $25\text{--}33\%$ 额外计算把激活内存从 $O(K)$ 削到 $O(\sqrt{K})$。
:::

::: {.col .fig .big}
@fig:ch05-bg-gpu-summary
:::
:::
:::
