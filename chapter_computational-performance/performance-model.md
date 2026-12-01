# 性能模型
:label:`sec_perf_model`

我们到目前为止训练过的每个网络，都把大部分算术运算花在
矩阵乘积上，而我们一直隐式地假设 GPU 能以接近峰值的速率
计算它们。这一假设常常是错的。在运行本书
notebook 的这块 RTX 4090 上，两个 $8192 \times 8192$ 矩阵的 bf16 乘积
距 165 TFLOP/s 的硬件峰值只有百分之几，而一个
$256 \times 256$ 的乘积却达不到峰值的百分之二——同一种运算，
同一块芯片，且经过了恰当计时。一个训练步是许多运算构成的序列，
其中有些很小。当其中大多数运算只运行在峰值的一小部分时，换一块更快的 GPU
或再加一块卡都改变不了多少，因为时间都花在等待而非
计算上。

GPU 上的每个运算都受限于三种资源之一：算术
单元、为其供数的内存带宽，或是从 Python 发起
该运算的固定主机开销。两个纸面计数——一个运算执行的 FLOPs
和它搬运的字节数——决定前两者中的哪一个成为瓶颈。再加上一个测量得到的
常数——发起一次调用的主机时间 $h$——我们就能预测第三者。
本章的方法是：数清 FLOPs 和字节数，预测时间，
实测它，并解释两者的差异。

```{.python .input #performance-model-the-performance-model}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #performance-model-the-performance-model}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #performance-model-the-performance-model-1}
%%tab pytorch
import os
import re
import time
# Detach PyTorch's profiler from the GPU when a profile ends; without this,
# every kernel launch after the first profile stays about 30% slower
os.environ['TEARDOWN_CUPTI'] = '1'
```

```{.python .input #performance-model-the-performance-model-1}
%%tab jax
import collections
import re
import time
```

:begin_tab:`pytorch`
在 PyTorch 中，我们还把 float32 矩阵乘法的精度设为 `'high'`，
让 fp32 矩阵乘积使用 tf32 张量核心：
:end_tab:

:begin_tab:`jax`
在 NVIDIA GPU 上，JAX 默认就已让 fp32 矩阵乘积
运行在 tf32 张量核心上。
:end_tab:

```{.python .input #performance-model-the-performance-model-2}
%%tab pytorch
# Run fp32 matrix products on the tf32 tensor cores (PyTorch's default is
# full fp32). The bf16 products below are unaffected.
torch.set_float32_matmul_precision('high')
```

## 算术强度与屋顶线
:label:`subsec_perf-counting`

在动手计时之前，我们就可以从一个运算的形状预测出
哪种资源在限制它。我们曾在
:numref:`subsec_kv-cache-prefill-decode` 中简要用过这个想法，解释为什么预填充处理
词元的速度远快于自回归解码；这里我们将其完整展开。

### 数清 FLOPs 与字节数

每个张量运算都对 GPU 提出两项需求：它执行算术运算，
以*浮点运算*（FLOPs，每次加法或乘法各计
一次）计数；它还要在 GPU 主存与片上
处理器之间搬运字节。

GPU 对每一项都有独立的预算。RTX 4090 的主存
最多能提供 $\beta = 1.008 \times 10^{12}$ 字节/秒（约 1 TB/s）。其峰值
算术速率 $P$ 取决于数值格式和单元：张量核心上的 bf16 矩阵
乘积可达 $P = 165 \times 10^{12}$ FLOP/s，而 tf32
矩阵乘积和标准 fp32 算术在额定 2.52 GHz 加速时钟下
只以一半的速率运行（82.6 TFLOP/s）。额定时钟只是标称值：
一块卡实际快慢几个百分点，取决于其
温度和功耗。因此我们把落在 $P$ 上下约
5% 范围内的实测速率视为达到了屋顶。

哪项预算先耗尽取决于二者的比值，即*算术强度*

$$
I \;=\; \frac{\textrm{FLOPs performed}}{\textrm{bytes moved}}.
$$

考虑矩阵乘积 $\mathbf{X}\mathbf{W}$，其中
$\mathbf{X} \in \mathbb{R}^{B \times D}$，
$\mathbf{W} \in \mathbb{R}^{D \times F}$，它是应用于一个 $B$ 行批次上的
线性层。它执行 $2BDF$ 个 FLOPs（每个内积
项一次乘法和一次加法），最好情况下读取 $\mathbf{X}$ 和 $\mathbf{W}$ 各一次、写出
输出一次（$BD + DF + BF$ 个数）。设每个数占 $b$ 字节，其
强度为

$$
\begin{aligned}
\frac{2BDF}{b\,(BD + DF + BF)}
&\;=\; \frac{2}{b}\left(\frac{1}{F} + \frac{1}{B} + \frac{1}{D}\right)^{-1} \\
&\;\approx\; \frac{2B}{b} \quad \textrm{for } B \ll D, F.
\end{aligned}
$$
:eqlabel:`eq_matmul_intensity`

中间那个表达式表明 $(B, D, F)$ 中最小者决定了
强度。当批大小 $B$ 远小于层的维度时，
强度随 $B$ 线性增长，因为从内存取回的每个权重都会
在全部 $B$ 行上复用。

对于一个宽度 $D = F = 2048$ 的 bf16（$b = 2$）1B 参数 GPT，一个包含
8 条 1,024 词元序列的训练
小批量有 $B = 8192$ 行，根据 :eqref:`eq_matmul_intensity` 得到
$I \approx 910$ FLOP/byte（受限于
宽度 $D$）。在单序列自回归生成期间，$B = 1$，
$I \approx 1$ FLOP/byte。同一层在训练与解码之间的强度跨越近三个
数量级。处在最底端的是诸如 $y_i = x_i + 1$ 这样的逐元素运算，无论张量多大，它每搬运
$2b$ 字节只执行 1 FLOP（bf16 下 $I = 0.25$ FLOP/byte）。

### 屋顶线模型

*屋顶线模型*（roofline model）:cite:`Williams.Waterman.Patterson.2009` 把强度
转化为吞吐量的上界：一个运算不会快于
算术屋顶 $P$，也不会快于内存以速率 $I\beta$ 供给数据的速度：

$$
\textrm{performance} \;\leq\; \min(P,\; I \beta).
$$
:eqlabel:`eq_roofline`

在对数-对数坐标下，该上界是一条斜的带宽直线，与平坦的算术
屋顶相交于*脊点* $I^* = P/\beta$ 处（:numref:`fig_roofline`）。低于
$I^*$ 时运算*受内存带宽约束*：内存无法让算术
单元吃饱，因此对已在片上的数据多做算术是免费的。高于 $I^*$ 时它
*受算力约束*：算术单元已饱和，搬运更少的字节
也不会加快它。在本章中，$\beta$ 均指主存
（DRAM）带宽；小到足以驻留在 72 MB 片上 L2
缓存中的操作数可以超过这个屋顶。

![RTX 4090 的屋顶线。可达吞吐量取算术屋顶 $P$ 与算术强度乘以内存带宽 $\beta$ 二者中的较小者。图中各点标记了正文中的例子：bf16 的 $x + 1$、应用于单个词元的宽度 2048 线性层，以及应用于 8,192 词元小批量的同一层。脊点位于 164 FLOP/byte 附近。](../img/mdl-perf-roofline.svg)
:label:`fig_roofline`

### 脊点

对 RTX 4090 上的 bf16 张量核心乘积而言，脊点是
$I^* = 165.2 / 1.008 \approx 164$ FLOP/byte；对 tf32 乘积（$P = 82.6$
TFLOP/s）而言，脊点是 $I^* \approx 82$ FLOP/byte。现代数据中心的 GPU 脊点
更高（约 280–300 FLOP/byte），因为张量核心 FLOP/s 的增长
快于 HBM 带宽。只有大型矩阵乘积才能越过这些
门槛；逐元素运算、归一化和单词元解码都远远
低于脊点。

对于方形 bf16 矩阵乘积（$B = D = F = n$），$I = n / 3$，因此
屋顶线预测每个 $n \gtrsim 500$ 的乘积都是受算力约束的。
检验这一预测需要精确的 GPU 计时。

## GPU 代码计时
:label:`subsec_perf-measuring`

由于 GPU 派发是异步的（:numref:`subsec_async_dispatch`），Python
把内核排入队列后立即继续前进。在内核
调用前后读取墙上时钟而不做同步，量到的只是 Python 排入
这项工作所花的时间，而非 GPU 执行它所花的时间。精确的计时会预热
设备，在开始与停止计时前同步，并对
多次重复取平均，正如 `d2l.Benchmark` 所做的那样。

### 同步点

只有当 Python 请求一个驻留在设备上的值时，它才会阻塞在 GPU 上：
把张量转换为 Python 标量或 NumPy 数组、打印它、根据它
分支（`if loss < 0.1:`），或运行输出形状依赖于
张量值的运算（例如布尔掩码 `x[x > 0]`）。

若主机花时间 $h$ 发起一步、GPU 花时间 $t_\textrm{dev}$
执行它，则不同步的循环会让主机派发与设备
执行重叠，而每步读取一个标量会让二者串行，并增加一次
设备到主机的往返延迟 $\sigma$：

$$
t_\textrm{once} \;\approx\; \max(h,\, t_\textrm{dev}),
\qquad
t_\textrm{every} \;\lesssim\; h + t_\textrm{dev} + \sigma.
$$

我们比较两个 1,000 步的循环，它们都在 GPU 上把一个 $1024 \times 1024$ 矩阵
自乘并累加求和：一个每步把累加值转换为 Python `float`，
另一个只在最后读取一次。

```{.python .input #performance-model-measuring-without-lying-2}
%%tab pytorch
x = torch.ones(1024, 1024, device=d2l.try_gpu())
s = torch.zeros((), device=x.device)
s += (x @ x).sum()
float(s)                          # Warm up: load the kernels

torch.cuda.synchronize()
t0 = time.perf_counter()
for _ in range(1000):
    s += (x @ x).sum()
    total = float(s)              # Reads the value: a barrier every step
read_every = time.perf_counter() - t0

torch.cuda.synchronize()
t0 = time.perf_counter()
for _ in range(1000):
    s += (x @ x).sum()            # Stays on the device: no barrier
total = float(s)                  # One read at the end
read_once = time.perf_counter() - t0
print(f'read every step: {read_every:.3f} s   read once: {read_once:.3f} s')
```

```{.python .input #performance-model-measuring-without-lying-2}
%%tab jax
x = jnp.ones((1024, 1024))
step = jax.jit(lambda s, x: s + (x @ x).sum())
s = step(jnp.zeros(()), x)
float(s)                          # Warm up: compile the step

t0 = time.perf_counter()
for _ in range(1000):
    s = step(s, x)
    total = float(s)              # Reads the value: a barrier every step
read_every = time.perf_counter() - t0

t0 = time.perf_counter()
for _ in range(1000):
    s = step(s, x)                # Stays on the device: no barrier
total = float(s)                  # One read at the end
read_once = time.perf_counter() - t0
print(f'read every step: {read_every:.3f} s   read once: {read_once:.3f} s')
```

:begin_tab:`pytorch`
若无每步读取，每步的三个调用需要约 40 µs 的主机派发
时间（长于 tf32 设备工作的约 26 µs），因此 GPU 落在
主机后面运行。每步读取 `float(s)` 会迫使主机与设备轮流执行，
使循环慢约 1.6×。
:end_tab:

:begin_tab:`jax`
若无每步读取，每次 jit 调用需要约 0.1 ms 的主机派发时间。
每步读取 `float(s)` 会在每次迭代中增加设备到主机的往返 $\sigma$，
使循环慢了三倍以上。
:end_tab:

因此，训练循环应当在设备上累积指标，
只在记录日志的间隔时读取它们。

### 一个基准测试辅助工具

从现在起我们用 `d2l.Benchmark` 来为运算计时，它先运行预热调用
以吸收编译和内核加载的开销，然后在两个设备屏障之间为 `repeats` 次调用
计时。作为初步检验，一个 $4096 \times 4096$ 的 bf16
乘积强度为 $I \approx 1365$ FLOP/byte，远高于脊点，因此
屋顶线预测 $2 \cdot 4096^3 / P \approx 0.83$ ms。

```{.python .input #performance-model-measuring-without-lying-4}
%%tab pytorch
a = torch.randn(4096, 4096, device=d2l.try_gpu(), dtype=torch.bfloat16)
d2l.Benchmark(lambda: torch.mm(a, a), desc='4096 x 4096 product')
```

```{.python .input #performance-model-measuring-without-lying-4}
%%tab jax
matmul = jax.jit(jnp.dot)
a = jax.random.normal(d2l.get_key(), (4096, 4096), dtype=jnp.bfloat16)
d2l.Benchmark(lambda: matmul(a, a), desc='4096 x 4096 product')
```

实测时间与 0.83 ms 的预测相差约 10% 以内。

## 三种状态
:label:`subsec_perf-regimes`

一个 GPU 程序的墙上时钟时间可分为受算力约束的内核、
受内存带宽约束的内核，以及设备等待主机的空闲间隙
:cite:`He.2022`。三个实验分别隔离出每种状态。

### 带宽屋顶与算术屋顶
:label:`subsec_perf-roofline-test`

首先，我们把一个 $B$ 行的激活矩阵乘以一个 $d = 16{,}384$（512 MiB）的 $d \times d$ bf16
权重矩阵。根据 :eqref:`eq_matmul_intensity`，
其强度约为 $B$，在 $B = 164$ 附近越过脊点。低于
脊点时，每次调用都必须搬运 512 MiB 的权重（1.008 TB/s 下约
0.53 ms），与 $B$ 无关；高于脊点时，$2Bd^2$ 个 FLOPs 决定了
时间，随 $B$ 线性增长（$B = 256$ 时 0.83 ms，$B = 1024$ 时
3.32 ms）。

```{.python .input #hardware-batched-decoding}
%%tab pytorch
peak_tflops = 165.2    # RTX 4090: dense bf16 on the tensor cores
bandwidth_tbs = 1.008  # RTX 4090: GDDR6X memory
print(f'{torch.cuda.get_device_name()}: ridge point '
      f'{peak_tflops / bandwidth_tbs:.0f} FLOP/byte')
d, b = 16384, 2  # Width and bytes per bf16 number
W = torch.randn(d, d, dtype=torch.bfloat16, device=d2l.try_gpu())  # 0.54 GB
for B in (1, 4, 16, 64, 128, 256, 1024):
    X = torch.randn(B, d, dtype=torch.bfloat16, device=W.device)
    t = d2l.Benchmark(lambda: X @ W).time
    flops, nbytes = 2 * B * d * d, b * (B * d + d * d + B * d)
    t_mem, t_comp = nbytes / bandwidth_tbs / 1e12, flops / peak_tflops / 1e12
    roof = 'memory' if t_mem > t_comp else 'compute'
    print(f'B = {B:4d}: bound {1e3 * max(t_mem, t_comp):4.2f} ms ({roof:7s}), '
          f'measured {1e3 * t:4.2f} ms, {flops / t / 1e12:5.1f} TFLOP/s')
```

```{.python .input #hardware-batched-decoding}
%%tab jax
peak_tflops = 165.2    # RTX 4090: dense bf16 on the tensor cores
bandwidth_tbs = 1.008  # RTX 4090: GDDR6X memory
print(f'{jax.devices()[0].device_kind}: ridge point '
      f'{peak_tflops / bandwidth_tbs:.0f} FLOP/byte')
d, b = 16384, 2  # Width and bytes per bf16 number
W = jax.random.normal(d2l.get_key(), (d, d), dtype=jnp.bfloat16)  # 0.54 GB
for B in (1, 4, 16, 64, 128, 256, 1024):
    X = jax.random.normal(d2l.get_key(), (B, d), dtype=jnp.bfloat16)
    t = d2l.Benchmark(lambda: matmul(X, W)).time
    flops, nbytes = 2 * B * d * d, b * (B * d + d * d + B * d)
    t_mem, t_comp = nbytes / bandwidth_tbs / 1e12, flops / peak_tflops / 1e12
    roof = 'memory' if t_mem > t_comp else 'compute'
    print(f'B = {B:4d}: bound {1e3 * max(t_mem, t_comp):4.2f} ms ({roof:7s}), '
          f'measured {1e3 * t:4.2f} ms, {flops / t / 1e12:5.1f} TFLOP/s')
```

一个权重矩阵同时触及两个屋顶：从 $B = 1$ 到 $B = 128$，时间
在 0.6 ms 附近保持平坦，尽管算术量多了 $128\times$；从 $B = 256$
往上，它在算术屋顶附近随 $B$ 线性增长。一次服务 1,024 个
词元执行的算术是一次服务一个词元的 $1{,}024\times$，而耗时不到其
$6\times$。

### 逐元素运算

接下来，我们停留在远低于脊点的区间，在一个 $8192 \times 8192$ 的 fp32
张量（256 MiB）上改变每个元素的算术量：加法、乘法、正弦和
sigmoid。每个运算读取 256 MiB 并写出 256 MiB（共 512 MiB，或 1.008 TB/s 下
0.53 ms）。

```{.python .input #performance-model-three-regimes-1}
%%tab pytorch
x = torch.randn(8192, 8192, device=d2l.try_gpu())  # 256 MiB in fp32
for desc, f in [('add', lambda x: x + 1), ('mul', lambda x: x * 1.5),
                ('sin', torch.sin), ('sigmoid', torch.sigmoid)]:
    print(d2l.Benchmark(lambda: f(x), desc=desc))
```

```{.python .input #performance-model-three-regimes-1}
%%tab jax
x = jax.random.normal(d2l.get_key(), (8192, 8192))  # 256 MiB in fp32
for desc, f in [('add', lambda x: x + 1), ('mul', lambda x: x * 1.5),
                ('sin', jnp.sin), ('sigmoid', jax.nn.sigmoid)]:
    f = jax.jit(f)
    print(d2l.Benchmark(lambda: f(x), desc=desc))
```

这四个运算都耗时约 0.6 ms，达到约 0.9 TB/s 的有效内存带宽：
由于内存流量决定了时间，超越函数运算（`sin`、
`sigmoid`）耗费的时间不比 `x + 1` 多。

在急切执行中，把逐元素运算串联起来会加剧这种内存
流量。下面 GELU 的 tanh 近似（`gelu_ish`）串联了 8 个
逐元素运算。六个一元运算各读取并写出一个张量
（12 个张量），两个二元运算（`x + 0.04 * x**3` 和最后
乘以 `0.5 * x`）各读取两个张量并写出一个（6 个张量），共搬运 18
个 256 MiB 的张量——是单个加法字节数的 $9\times$。

```{.python .input #performance-model-three-regimes-2}
%%tab pytorch
def gelu_ish(x):  #@save
    """The tanh approximation of GELU with rounded constants: a chain of
    eight elementwise operations."""
    return 0.5 * x * (1 + torch.tanh(0.8 * (x + 0.04 * x**3)))

print(d2l.Benchmark(lambda: x + 1, desc='1 op'))
print(d2l.Benchmark(lambda: gelu_ish(x), desc='chain'))  # Eager: 8 kernels
```

```{.python .input #performance-model-three-regimes-2}
%%tab jax
def gelu_ish(x):  #@save
    """The tanh approximation of GELU with rounded constants: a chain of
    eight elementwise operations."""
    return 0.5 * x * (1 + jnp.tanh(0.8 * (x + 0.04 * x**3)))

print(d2l.Benchmark(lambda: x + 1, desc='1 op'))
print(d2l.Benchmark(lambda: gelu_ish(x), desc='chain'))  # No jit: 8 kernels
```

正如预测，未融合的链耗时是 `x + 1` 的 $8\times$ 到 $9\times$。
*内核融合*（:numref:`sec_compilation`）把这条链合并为单个
内核，它只读取 `x` 一次、写出输出一次。

### 不同规模的矩阵乘积
:label:`subsec_perf-sweep`

一旦 $I = n / 3$ 在 $n = 500$ 附近越过 164，方形 bf16 乘积就会达到算术屋顶吗？
让我们把 $n$ 从 256 扫到 8,192。

```{.python .input #performance-model-the-sweep-mapping-our-gpu}
%%tab pytorch
sizes = [256, 512, 1024, 2048, 4096, 8192]
times = []
for n in sizes:
    a = torch.randn(n, n, device=d2l.try_gpu(), dtype=torch.bfloat16)
    times.append(d2l.Benchmark(lambda: torch.mm(a, a), repeats=100).time)
```

```{.python .input #performance-model-the-sweep-mapping-our-gpu}
%%tab jax
sizes = [256, 512, 1024, 2048, 4096, 8192]
times = []
for n in sizes:
    a = jax.random.normal(d2l.get_key(), (n, n), dtype=jnp.bfloat16)
    times.append(d2l.Benchmark(lambda: matmul(a, a), repeats=100).time)
```

我们把达到的 TFLOP/s 对算术强度 $n / 3$ 作图，
并同时画出屋顶线上界 :eqref:`eq_roofline`。

```{.python .input #performance-model-matrix-products-across-sizes-1}
%%tab pytorch, jax
measured = [2 * n**3 / t / 1e12 for n, t in zip(sizes, times)]
intensity = [n / 3 for n in sizes]  # FLOP/byte of a square bf16 product
ridge = peak_tflops / bandwidth_tbs
roof_x = [intensity[0], ridge, intensity[-1]]
roof_y = [min(peak_tflops, bandwidth_tbs * i) for i in roof_x]
d2l.plot([roof_x, intensity], [roof_y, measured],
         'arithmetic intensity (FLOP/byte)', 'TFLOP/s',
         legend=['roofline bound', 'measured'],
         xscale='log', yscale='log', fmts=('-', 'o'))
```

打印每个矩阵尺寸 `n` 的精确单次调用延迟 `t`（微秒）和吞吐量 `tf`
可以清楚地看到小 $n$ 处平坦的时间下限：

```{.python .input #performance-model-matrix-products-across-sizes-2}
%%tab pytorch, jax
for n, t, tf in zip(sizes, times, measured):
    print(f'n = {n:4d}: {1e6 * t:7.1f} us per call, {tf:5.1f} TFLOP/s')
```

在 $n = 4096$ 和 $8192$ 处，乘积运行在 165 TFLOP/s 的屋顶上，相差
不超过时钟波动的 5%。然而在较小
规模处，各点远低于屋顶线，并以对数-对数
斜率 3 上升——这是每次调用时间恒定而工作量按 $n^3$ 增长的标志。从 $n = 256$ 到 $1024$，工作量增长 $64\times$，
但每次调用的
时间变化却不到 $2\times$。

为了弄清这段恒定时间花在主机还是设备上，我们把一个 $256 \times 256$ 乘积
与同形状的 `x + 1` 一起计时，并用
性能分析辅助函数 `d2l.kernel_times`（我们将在下面的 :numref:`subsec_perf-profiler` 中构造它）来测量
GPU 本身每次调用实际繁忙多久。

```{.python .input #performance-model-matrix-products-across-sizes-3}
%%tab pytorch
a = torch.randn(256, 256, device=d2l.try_gpu(), dtype=torch.bfloat16)
for desc, f in [('256 x 256 product', lambda: torch.mm(a, a)),
                ('x + 1 on 256 x 256', lambda: a + 1)]:
    wall = d2l.Benchmark(f, repeats=100).time
    busy = sum(d2l.kernel_times(f, steps=100).values()) / 1e3  # Seconds
    print(f'{desc:18s}: {1e6 * wall:5.1f} us per call, '
          f'device busy {1e6 * busy:4.1f} us')
```

```{.python .input #performance-model-matrix-products-across-sizes-3}
%%tab jax
add_one = jax.jit(lambda x: x + 1)
a = jax.random.normal(d2l.get_key(), (256, 256), dtype=jnp.bfloat16)
for desc, f in [('256 x 256 product', lambda: matmul(a, a)),
                ('x + 1 on 256 x 256', lambda: add_one(a))]:
    wall = d2l.Benchmark(f, repeats=100).time
    busy = sum(d2l.kernel_times(f, steps=100).values()) / 1e3  # Seconds
    print(f'{desc:18s}: {1e6 * wall:5.1f} us per call, '
          f'device busy {1e6 * busy:4.1f} us')
```

在这两种情况下，GPU 只工作几微秒；其余是主机
派发时间 $h$（Python、框架和驱动）。对一个 $256 \times 256$
的矩阵乘法来说，这个运算中最昂贵的部分是请求它的那行
Python 代码。当调用背靠背排队时，主机与设备
重叠，每次调用耗时 $\max(h, 2n^3/P)$。对小 $n$，设备
在主机发起下一次调用之前就已完成，程序便处于
*开销受限*状态。计算反超派发的拐点位于
$n \approx (hP/2)^{1/3}$。

:begin_tab:`pytorch`
在 $h \approx 13$ µs 时，拐点位于 $n = 1{,}000$ 附近。
:end_tab:

:begin_tab:`jax`
单运算派发需要 $h \approx 50\text{--}100$ µs（对整个 jit 编译的训练步只付
一次），因此拐点位于
$n = 1{,}600\text{--}2{,}000$ 附近。
:end_tab:

把这三个下限全部合并，便得到单个被派发运算的
基本时间下界：

$$
t \;\gtrsim\; \max\left(h,\; \frac{\textrm{FLOPs}}{P},\;
\frac{\textrm{bytes}}{\beta}\right).
$$
:eqlabel:`eq_perf-time`

在 $h = 10$ µs 时，任何 FLOPs 少于 $hP \approx 1.6 \times 10^9$
且搬运字节少于 $h\beta \approx 10$ MB 的运算，其耗时就是发起它
本身的时间。此外，拐点 $n \approx (hP/2)^{1/3}$ 随 $P$ 增长：更快的 GPU
需要更大的运算才能避免陷入开销受限。

### 诊断与修复

在一个完整的训练步中三种状态混合出现，占主导的份额指明了
这一步的状态（:numref:`fig_regimes`）。:numref:`tab_perf_regimes`
总结了每种状态的症状和标准疗法。

![三种状态的示意图。一个步骤的时间如何在
受算力约束的内核、受内存带宽约束的内核与空闲间隙之间分配，决定了
哪种修复适用；每根条形给出一种典型的
修复手段。](../img/mdl-perf-regimes.svg)
:label:`fig_regimes`

:三种状态的症状与标准修复。
:label:`tab_perf_regimes`

| 状态 | 症状 | 标准修复 |
|---|---|---|
| 受算力约束 | 设备繁忙；强度高于脊点；时间随 FLOPs 增长 | 更少的算术；张量核心更快的数值格式；更多设备 |
| 受内存带宽约束 | 设备繁忙；强度低于脊点；时间随搬运的字节数增长 | 更大的批次，以提高乘积的强度；更窄的数值格式；融合；以重算代替存储；能在片上复用数据的算法 |
| 开销受限 | 内核之间设备空闲；每次调用的时间与规模无关 | 更大的批次，即每个样本更少的调用；捕获整个程序并无 Python 地重放 |

## 对一个训练步做性能分析
:label:`subsec_perf-profiler`

*性能分析器*（profiler）记录每个 GPU 内核的时长，使我们能够比较设备
繁忙时间与墙上时钟时间，并按内核类型分解设备时间。
在做性能分析之前，让我们先预测一个 MLP
（$4096 \to 4096 \to 4096 \to 10$）在 1,024 个样本的小批量上、以 fp32
及 tf32 矩阵乘积（$P = 82.6$ TFLOP/s）执行一步 SGD 的时间。

### 预测这一步

两层 $4096 \times 4096$ 中的每一层，每次前向
乘积执行 $2 \cdot 1024 \cdot 4096^2 \approx 3.44 \times 10^{10}$ 个 FLOPs。一个训练步运行五个这样的乘积（两个前向、两个权重梯度，
以及第二个隐藏层的一个输入梯度）。在 $I \approx 340$
FLOP/byte（高于 tf32 脊点 82）下，每个乘积耗时
$3.44 \times 10^{10} / (82.6 \times 10^{12}) \approx 0.42$ ms。SGD 更新
要读取 33.6M 个 fp32 权重及其各自的梯度，并写入新的
权重（$12 \times 33.6 \times 10^6 \approx 0.40$ GB），
在 1 TB/s 下耗时约 0.40 ms。
忽略很小的最后层和 ReLU，这一步应当耗时

$$
5 \times 0.42 \textrm{ ms} + 0.40 \textrm{ ms} \;\approx\; 2.5 \textrm{ ms}.
$$

```{.python .input #performance-model-profiling-a-training-step-1}
%%tab pytorch
net = nn.Sequential(nn.Linear(4096, 4096), nn.ReLU(),
                    nn.Linear(4096, 4096), nn.ReLU(),
                    nn.Linear(4096, 10)).to(d2l.try_gpu())
X = torch.randn(1024, 4096, device=d2l.try_gpu())
opt = torch.optim.SGD(net.parameters(), lr=0.01)

def step():
    opt.zero_grad()
    net(X).mean().backward()
    opt.step()

wall = d2l.Benchmark(step).time
```

```{.python .input #performance-model-profiling-a-training-step-1}
%%tab jax
def mlp(params, X):
    for W, b in params[:-1]:
        X = jax.nn.relu(X @ W + b)
    W, b = params[-1]
    return X @ W + b

@jax.jit
def step(params, X):
    grads = jax.grad(lambda p: mlp(p, X).mean())(params)
    return jax.tree.map(lambda p, g: p - 0.01 * g, params, grads)

widths = [4096, 4096, 4096, 10]
params = [(jax.random.normal(d2l.get_key(), (m, n)) / m**0.5, jnp.zeros(n))
          for m, n in zip(widths[:-1], widths[1:])]
X = jax.random.normal(d2l.get_key(), (1024, 4096))
wall = d2l.Benchmark(lambda: step(params, X)).time
```

`kernel_times` 在框架性能分析器下把一个函数运行 `steps` 次，
并为启动的每个内核返回每次调用的平均设备毫秒数。

```{.python .input #performance-model-the-profiler}
%%tab pytorch
def kernel_times(f, steps=10):  #@save
    """Device milliseconds per call of f, for every kernel that f runs."""
    with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CUDA],
            acc_events=True) as prof:
        for _ in range(steps):
            f()
        torch.cuda.synchronize()
    return {e.key: e.device_time_total / 1e3 / steps
            for e in prof.key_averages()
            if e.device_type == torch.autograd.DeviceType.CUDA}
```

```{.python .input #performance-model-the-profiler}
%%tab jax
#@save
import glob
import tempfile

def kernel_times(f, steps=10):  #@save
    """Device milliseconds per call of f, for every kernel that f runs."""
    kernels = collections.Counter()
    with tempfile.TemporaryDirectory() as trace_dir:  # Removed afterwards
        with jax.profiler.trace(trace_dir):
            for _ in range(steps):
                out = f()
            jax.block_until_ready(out)
        xspace = glob.glob(f'{trace_dir}/**/*.xplane.pb', recursive=True)[0]
        gpu = jax.profiler.ProfileData.from_file(
            xspace).find_plane_with_name('/device:GPU:0')
        for line in gpu.lines:
            if line.name.startswith('Stream'):  # One line per CUDA stream
                for e in line.events:
                    kernels[e.name] += e.duration_ns / 1e6 / steps
    return kernels
```

框架性能分析器还可以导出时间线轨迹，可在
<https://ui.perfetto.dev> 查看。

:begin_tab:`pytorch`
`prof.export_chrome_trace` 会写出 `kernel_times` 中性能分析的轨迹。
:end_tab:

:begin_tab:`jax`
`jax.profiler.trace` 会把轨迹写入其轨迹目录。
:end_tab:

### 解读性能分析结果

`show_profile` 将设备繁忙时间与每步的墙上时钟时间相比较，计算出
矩阵乘积内核所占的份额，并列出耗时最高的内核。

```{.python .input #performance-model-reading-the-profile-1}
%%tab pytorch, jax
PRODUCT_KERNELS = 'gemm|xmma|cutlass|matmul|sdpa'  #@save
# Kernel names that mark a matrix product: cuBLAS and CUTLASS kernels (gemm,
# xmma, cutlass, which also names PyTorch's fused attention), XLA's fused
# products (gemm_fusion_dot), and matmul or sdpa kernels

def show_profile(kernels, step_ms, rows=6):  #@save
    """Busy device time against the wall-clock time step_ms of a step, the
    share of the matrix products, and the kernels with the most time."""
    busy = sum(kernels.values())
    products = sum(ms for name, ms in kernels.items()
                   if re.search(PRODUCT_KERNELS, name, re.I))
    print(f'wall clock {step_ms:.2f} ms per step, device busy {busy:.2f} ms '
          f'({busy / step_ms:.0%}), matrix products {products / busy:.0%}')
    for name, ms in sorted(kernels.items(), key=lambda kv: -kv[1])[:rows]:
        name = re.sub(r'^void |\(anonymous namespace\)::|\w+::|\(.*', '', name)
        print(f'{ms:6.2f} ms {ms / busy:4.0%}  {name[:52]}')
```

现在我们把 `show_profile` 应用于三层 MLP 步骤的内核计时
（`kernel_times(step)`），并将设备繁忙时间与实测的
墙上时钟时长 `1000 * wall` 相比较：

```{.python .input #performance-model-profiling-a-training-step-2}
%%tab pytorch
show_profile(kernel_times(step), 1000 * wall)
```

```{.python .input #performance-model-profiling-a-training-step-2}
%%tab jax
show_profile(kernel_times(lambda: step(params, X)), 1000 * wall)
```

实测的步骤与预测的 2.5 ms 相差约 10% 以内，GPU 在几乎
整步中都处于繁忙状态。矩阵乘积（*gemm* 内核）占设备时间的
四分之三以上。

:begin_tab:`pytorch`
三行 `gemm` 汇总了五个大型矩阵乘积，
`multi_tensor_apply_kernel` 是按预测耗时 0.4 ms 执行的批量 SGD 更新。

值得注意的是，未融合的优化器更新耗时固定，与
批大小无关：在批大小 128 时，五个乘积每个缩减到约 0.07 ms
（它们变为受内存带宽约束），使得 0.4 ms 的更新比五个乘积加起来还大。
:end_tab:

:begin_tab:`jax`
XLA 把 SGD 更新直接融合进权重梯度乘积
（`gemm_fusion_dot`）中，在写入更新后的权重之前减去按学习率缩放的梯度，
使梯度无须单独往返内存一次。
:end_tab:

## 小结

一个 GPU 运算受
$t \gtrsim \max(h,\, \textrm{FLOPs}/P,\, \textrm{bytes}/\beta)$ 约束，其中 $h$ 是
主机派发开销，$P$ 是峰值算术吞吐量，$\beta$ 是
内存带宽。算术强度 $I = \textrm{FLOPs}/\textrm{bytes}$
比较了后两者：低于脊点 $I^* = P/\beta$（RTX 4090 上 bf16 约为
164 FLOP/byte）时，运算受内存带宽约束；高于它时
受算力约束。对一个线性层，强度随批大小从单词元解码时的约
1 FLOP/byte 增长到训练时的数百
FLOP/byte。精确的基准测试需要在循环外做设备同步
并进行预热运行（`d2l.Benchmark`），而 `d2l.kernel_times` 和
`d2l.show_profile` 则逐内核地验证纸面预测。

## 练习

1. **最小的维度。** :eqref:`eq_matmul_intensity` 中乘积 $\mathbf{X}\mathbf{W}$ 强度的精确表达式，
   在 $B \ll D, F$ 近似之前，
   对所有形状都成立。设
   $m = \min(B, D, F)$。
    1. 证明强度介于 $2m/(3b)$ 与 $2m/b$ 之间。由此得出：在脊点为 164 FLOP/byte 的 GPU 上，
       bf16 中任何维度低于 164 的
       矩阵
       乘积在屋顶线
       模型下都受内存带宽约束。
    1. 把该下界应用于三个 bf16 乘积：:numref:`subsec_perf-profiler` 中 MLP
       的最后一层（批 4,096 上的 $4096 \to 10$）；
       一个头的注意力分数 $\mathbf{Q}\mathbf{K}^\top$，其中
       $\mathbf{Q}, \mathbf{K} \in \mathbb{R}^{T \times 64}$；以及一个
       $1 \times 1$ 卷积（:numref:`subsec_1x1`），从 64 通道到 64 通道，
       应用于 128 张 $32 \times 32$ 像素的图像组成的批次。对每一个，哪些维度
       必须增大才能达到脊点？
    1. 多头注意力层在一个批量化的内核中计算其所有头的分数。
       把多个头打包成批会改变这些分数的强度吗？

2. [code] **批大小与脊点。** 考虑乘积
   $\mathbf{X}\mathbf{W}$，其中 bf16 下 $\mathbf{X} \in \mathbb{R}^{B \times 8192}$，
   $\mathbf{W} \in \mathbb{R}^{8192 \times 8192}$。
    1. 使用 :eqref:`eq_matmul_intensity` 中的精确表达式，求出该乘积
       达到你 GPU 脊点时的批大小，
       并与小 $B$ 近似比较。
    1. 根据 :eqref:`eq_perf-time` 预测 $B = 1$
       和 $B = 64$ 条并发解码序列时该乘积的时间，用
       `d2l.Benchmark` 测量两者，并确定批大小到多少时，服务更多
       序列几乎不增加每步时间。

:begin_tab:`pytorch`
3. [code] **隐藏的屏障。** 下列每一行都会在训练循环的
    每一步运行一次，其中 `x` 和 `g` 是 GPU 张量，`c` 是一个
    Python 浮点数：`x[x > 0].sum()`、`print(x.shape)`、`x.argmax()`、
    `if g.norm() > c: g *= c / g.norm()`，以及
    `x * torch.tensor(0.5, device=x.device)`。
    1. 判断哪些行会让主机等待设备，并说明理由。
    1. 重写每个同步的行，使其在不产生主机屏障的情况下
       计算出相同的结果。
    1. 用 `torch.cuda.set_sync_debug_mode('warn')` 检查你的答案。
:end_tab:

:begin_tab:`jax`
3. [code] **隐藏的屏障。** 下列每一行都会在训练循环的
    每一步运行一次，其中 `x` 和 `g` 是 GPU 数组，`c` 是一个
    Python 浮点数：`x[x > 0].sum()`、`print(x.shape)`、`jnp.argmax(x)`、
    `if jnp.linalg.norm(g) > c: g = g * c / jnp.linalg.norm(g)`，以及
    `x * jnp.asarray(0.5)`。
    1. 判断哪些行会让主机等待设备，并说明理由。
    1. 重写每个同步的行，使其在不产生主机屏障的情况下
       计算出相同的结果。
    1. 在
       `with jax.transfer_guard_device_to_host('disallow'):` 中检查你的答案。
:end_tab:

4. **由计时做诊断。** 假设 `d2l.Benchmark` 对 RTX 4090（$P = 165$ TFLOP/s、
   $\beta = 1.008$ TB/s）上的四个 bf16 运算报告如下
   单次调用时间：运算 A 在 7.4 ms 内完成两个 $8192 \times 8192$
   矩阵的乘法；运算 B 在 0.30 ms 内对一个
   $8192 \times 8192$ 矩阵按行做 softmax（约 5 FLOPs/元素，一次读取一次
   写出）；运算 C 在 10 µs 内完成两个 $256 \times 256$
   矩阵的乘法；运算 D 在 0.10 ms 内完成两个 $1536 \times 1536$
   矩阵的乘法。
    1. 对每个运算，计算其算术强度以及它达到的 $P$ 与 $\beta$ 的
       比例。按强度相对脊点的位置和它逼近的屋顶对每个运算分类。
       这两种分类在哪里不一致？
    1. 对每个两个屋顶都不接近的运算，区分主机
       派发延迟 $h$ 与线程块分块不足以致无法占满所有
       流式多处理器这两种情况，并说明性能分析时间线对每种情况
       会显示什么。

5. [code] **派发的流水线模型。** ● 用三个时长对一次 GPU 调用建模：
   主机入队时间 $h$、设备执行时间 $t_\textrm{dev}$，
   以及最终屏障延迟 $\sigma$。
    1. 证明背靠背入队的 $R$ 次调用后跟一个屏障的耗时为
       $R \max(h, t_\textrm{dev}) + \min(h, t_\textrm{dev}) + \sigma$。当 $t_\textrm{dev} < h$ 时
       `d2l.Benchmark` 会报告什么？
    1. 对 :numref:`subsec_perf-measuring` 的循环，用 $h$、$t_\textrm{dev}$ 和 $\sigma$
       推导每步读取循环的时间与单次读取循环时间之比。
    1. 对矩阵边长 $256, 512, 1024, 2048, 4096$ 运行这两个循环，估计
       $h$、$\sigma$ 和 $t_\textrm{dev}$，并确定设备
       每步时间超过多少后，每步读取一个标量的额外开销低于
       10%。

6. [code] **分块与波次。** ● 一个 GPU 由 $n_\textrm{SM}$ 个流式
   多处理器组成（RTX 4090 上 $n_\textrm{SM} = 128$）。假设一个
   矩阵乘积内核把 $n \times n$ 的输出划分为 $128 \times 128$ 的分块，每个
   SM 一次以 $P / n_\textrm{SM}$ 的速率计算一个分块，且各分块
   以至多 $n_\textrm{SM}$ 个为一波运行。
    1. 推导该模型允许的峰值吞吐量比例关于 $n$ 和 $n_\textrm{SM}$ 的函数，
       并与你 :numref:`subsec_perf-sweep` 中的扫谱测量比较。
    1. 对 $n = 2048, 2176, 2304,
       2432, 2560$（128 的连续倍数），预测并测量
       峰值比例，并解释测量在何处
       偏离简单的波次模型。
    1. 描述内核把一个 $n = 512$ 乘积拆分为更多工作项以让所有 SM
       参与的两种方式，并说明每种方式各自增加的开销。

[Discussions](https://d2l.discourse.group/t/36787)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §13.1]{.kicker}

屋顶线模型：算力、带宽与开销状态<br>**算术强度 · 屋顶线上界 · 脊点 · 异步计时 · 内核性能分析**
:::
:::

::: {.slide title="为什么矩阵乘积只跑到峰值的 2% 或 100%？"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **大方阵乘积（$8192 \times 8192$）：** 在 RTX 4090 的 `bfloat16` 峰值 $165.2\text{ TFLOP/s}$ 下，可持续到接近 $100\%$。
- **小方阵乘积（$256 \times 256$）：** 仅达到**峰值的 $2\%$ 以下**——同一个原语上利用率低了 $50\times$ 以上。
- **为什么重要：** 只有先弄清是**算力（$P$）**、**内存带宽（$\beta$）**还是**主机派发（$h$）**在限制这一步，更快的 GPU 或第二块卡才有帮助。
:::

::: {.col .fig .big}
@fig:ch13-perf-matmul-utilization
:::
:::
:::

::: {.slide title="数清 FLOPs、字节与算术强度"}
[算术强度]{.kicker}

::: {.cols .vc}
::: {.col}
$$I \;=\; \frac{\textrm{FLOPs performed}}{\textrm{bytes moved (DRAM $\leftrightarrow$ on-chip)}}$$

- **硬件差距：** 从 DRAM 搬运 $1\text{ B}$ 需要 $1/\beta \approx 1\text{ ps}$，而张量核心在这 1 皮秒内可以执行 $P/\beta \approx 164\text{ FLOPs}$。
- **逐元素基准（$y_i = x_i + 1$）：** `bf16` 下每个元素执行 $1\text{ FLOP}$，读取 $2\text{ B}$ 并写出 $2\text{ B}$，任何尺寸下都是 $I = 0.25\text{ FLOP/B}$。
:::

::: {.col .fig}
@fig:ch13-perf-arithmetic-intensity
:::
:::
:::

::: {.slide title="线性层矩阵乘法的算术强度"}
[矩阵乘法]{.kicker}

::: {.cols .vc}
::: {.col}
$$I \;=\; \frac{2}{b}\left(\frac{1}{F} + \frac{1}{B} + \frac{1}{D}\right)^{-1} \;\approx\; \frac{2B}{b}$$

- **最小的维度决定瓶颈：** 批词元数 $B$、输入宽度 $D$、输出宽度 $F$ 中最小者制约数据复用。
- **批内权重复用：** 当 $B \ll D, F$ 时，取回 $\mathbf{W}$（$bDF$ 字节）主导 DRAM 流量，而每个权重在全部 $B$ 个批次行上复用。
:::

::: {.col .fig}
@fig:ch13-perf-linear-reuse
:::
:::
:::

::: {.slide title="一个 GPT 层的强度跨越 1,000 倍"}
[训练 vs. 解码]{.kicker}

::: {.cols .vc}
::: {.col}
- **单词元解码（$B = 1$）：** 为单次使用搬运 $8.4\text{ MB}$ 权重（$I \approx 1.0\text{ FLOP/B}$，深度受内存带宽约束）。
- **批量解码（$B = 64$）：** 权重在 $64$ 次搬运间复用（$I \approx 60\text{ FLOP/B}$），在相同步时间内把吞吐量提高 $\sim 60\times$。
- **训练（$B = 8{,}192$）：** 层宽 $D = 2048$ 成为最小维度（$I \approx 910 \gg I^* = 164$），张量核心被喂饱。
:::

::: {.col .fig .big}
@fig:ch13-perf-gpt-intensity-ladder
:::
:::
:::

::: {.slide title="屋顶线上界与脊点"}
[屋顶线模型]{.kicker}

::: {.cols .vc}
::: {.col}
- 强度为 $I$ 的运算不会快于内存供给操作数的速度（$I\beta$），也不会快于算术单元执行运算的速度（$P$）：
  $$\textrm{Throughput} \;\leq\; \min(P,\; I \beta)$$
- **低于脊点（$I < I^*$）：** 内核**受内存带宽约束**；算术单元等待 DRAM，因此把额外的数学运算融合到已加载的寄存器上几乎是免费的。
- **高于脊点（$I > I^*$）：** 内核**受算力约束**；算术单元已饱和，只有更快的数学格式或更少的 FLOPs 才有帮助。
:::

::: {.col .fig}
![](../img/mdl-perf-roofline.svg){width=100%}
:::
:::
:::

::: {.slide title="RTX 4090 上的脊点：bf16 下 164 FLOP/字节"}
[硬件门槛]{.kicker}

**脊点** $I^* = P/\beta$ 是达到峰值算术吞吐量所需的最小算术强度：

$$I^*_{\textrm{bf16}} \;=\; \frac{165.2\textrm{ TFLOP/s}}{1.008\textrm{ TB/s}} \;\approx\; 164\textrm{ FLOP/byte}, \qquad I^*_{\textrm{tf32}} \;=\; \frac{82.6\textrm{ TFLOP/s}}{1.008\textrm{ TB/s}} \;\approx\; 82\textrm{ FLOP/byte}$$

- **数据中心加速器的脊点更高：** 在 H100 上（$P = 989\text{ TFLOP/s}$，$\beta = 3.35\text{ TB/s}$），$I^* \approx 295\text{ FLOP/byte}$，因为张量核心 FLOP/s 的增长快于 HBM 带宽。
- **方阵乘法（`bf16` 下 $B = D = F = n$）：** 由于 $I = \frac{2n^3}{2(3n^2)} = \frac{n}{3}$，屋顶线模型预测一旦 $n \gtrsim 3 I^* \approx 500$，方阵乘积便受算力约束。
- **缓存注意事项：** 这里的 $\beta$ 是片外 DRAM 带宽；小到足以驻留在 $72\text{ MB}$ 片上 L2 缓存中的操作数可以超过 DRAM 带宽屋顶。
:::

::: {.slide title="异步派发与 GPU 计时陷阱"}
[精确基准测试]{.kicker}

![](../img/mdl-perf-async-timeline.svg){width=80%}

- **异步执行：** Python 把内核描述符排入 GPU 驱动队列后立即前进到下一条 Python 语句，而 GPU 在其身后工作。
- **朴素计时器为何撒谎：** 在未同步的内核调用前后启停 `time.perf_counter()`，量到的只是 CPU 入队时间 $h$（$\sim 10\,\mu\text{s}$），而非 GPU 执行时间 $t_{\textrm{dev}}$。
:::

::: {.slide title="隐藏的主机-设备屏障使执行串行化"}
[同步隐患]{.kicker}

当 Python 请求一个驻留在 GPU 上的张量值时，主机会阻塞到所有排队的内核结束为止，从而增加一次设备到主机的传输延迟 $\sigma$ 并破坏主机-设备重叠：

$$t_{\textrm{once}} \;\approx\; \max(h,\, t_{\textrm{dev}}), \qquad t_{\textrm{every}} \;\lesssim\; h + t_{\textrm{dev}} + \sigma$$

@!performance-model-measuring-without-lying-2

::: {.d2l-note .warn}
**训练循环中的隐藏屏障：** `float(loss)`、`loss.item()`、`print(x)`、主机分支 `if loss < 0.1:`，以及依赖数据的形状（`x[x > 0]`）。永远在 GPU 上累积指标，只在记录日志的间隔时同步。
:::
:::

::: {.slide title="用预热与屏障正确做基准测试"}
[基准测试守则]{.kicker}

::: {.cols .vc}
::: {.col}
- `d2l.Benchmark` 先运行**预热迭代**，以吸收 JIT 编译、cuBLAS 句柄创建和内核加载。
- 然后在开始计时前与结束计时前放置显式的**设备屏障**，横跨 `repeats` 次调用。
- **验证（$4096 \times 4096$ 的 `bf16` 矩阵乘法）：** 强度 $I = 4096/3 \approx 1365 \gg 164$，因此屋顶线预测 $2 \cdot 4096^3 / P \approx 0.83\text{ ms}$，与测量值相差 $\sim 10\%$ 以内。
:::

::: {.col .fig}
```{.python #performance-model-benchmark-rules}
for _ in range(warmup):       # load kernels, compile
    f()
wait_for_device()
t0 = time.perf_counter()
for _ in range(repeats):
    f()
wait_for_device()
seconds_per_call = (time.perf_counter() - t0) / repeats
```

@!performance-model-measuring-without-lying-4
:::
:::
:::

::: {.slide title="跨越脊点：一个权重矩阵触及两个屋顶"}
[带宽 vs. 算力屋顶]{.kicker}

把 $B$ 行激活乘以一个 $16384 \times 16384$ 的 `bfloat16` 权重矩阵（$512\text{ MiB}$），强度为 $I \approx B$，在 $B = 128$ 与 $B = 256$ 之间跨越脊点 $I^* = 164$：

@!hardware-batched-decoding

::: {.d2l-note}
从 $B = 1$ 到 $B = 128$，尽管算术量多了 $128\times$，执行时间仍在 $0.6\text{ ms}$ 附近保持平坦（以 $\sim 0.9\text{ TB/s}$ 搬运 $512\text{ MiB}$ 的时间）；高于 $B = 256$ 后，时间沿算术屋顶随 $B$ 线性增长。
:::
:::

::: {.slide title="逐元素内核运行在带宽屋顶上"}
[受内存带宽约束状态]{.kicker}

在一个 $8192 \times 8192$ 的 `float32` 矩阵（$256\text{ MiB}$）上，一元运算（`x + 1`、`x * 1.5`、`sin(x)`、`sigmoid(x)`）各自读取 $256\text{ MiB}$ 并写出 $256\text{ MiB}$（共 $512\text{ MiB}$，即 $1.008\text{ TB/s}$ 下的 $0.53\text{ ms}$）：

@!performance-model-three-regimes-1

- **带宽屋顶之下算术是免费的：** 由于 $I \le 1 \ll 82\text{ FLOP/byte}$，超越函数运算（`sin`、`sigmoid`）与简单加法耗时完全相同，都是 $\sim 0.6\text{ ms}$（$\sim 0.9\text{ TB/s}$）。
:::

::: {.slide title="急切执行的逐元素链成倍放大内存流量"}
[未融合的链]{.kicker}

在急切执行中，8 个运算的 GELU 近似 `gelu_ish` 里的每个运算都启动一个单独的内核，从 DRAM 读取输入并把输出写回 DRAM：

```{.python #performance-model-gelu-chain}
0.5 * x * (1 + tanh(0.8 * (x + 0.04 * x**3)))   # 6 unary + 2 binary = 8 ops
```

@!performance-model-three-regimes-2

::: {.d2l-note}
六个一元运算搬运 $6 \times 2 = 12$ 个张量，两个二元运算搬运 $2 \times 3 = 6$ 个张量（$18$ 次数组传输，而 `x + 1` 只有 $2$ 次），使急切执行的链**慢 $8\text{--}9\times$**，直到编译器把它融合成一个内核（§{sec_compilation}）。
:::
:::

::: {.slide title="小矩阵乘积远低于屋顶线"}
[尺寸扫谱]{.kicker}

::: {.cols .vc}
::: {.col}
- 把方形 `bfloat16` 乘积从 $n = 256$ 扫到 $8192$，检验算力饱和是否始于纸面门槛 $n \approx 500$（$I = n/3 = 164$）。
- 在 $n = 4096$ 和 $8192$ 处，实测吞吐量逼近 $165\text{ TFLOP/s}$ 的屋顶。
- 然而在小 $n$ 处，吞吐量远低于屋顶线，并以**对数-对数斜率 $3$** 上升——这是每次调用时间恒定而 FLOPs 按 $2n^3$ �长的标志。
:::

::: {.col .fig}
@!performance-model-matrix-products-across-sizes-1
:::
:::
:::

::: {.slide title="主机派发延迟主导小型运算"}
[开销受限状态]{.kicker}

把墙钟单次调用时间（`d2l.Benchmark`）与实际的 GPU 内核执行时间（`d2l.kernel_times`) 在一个 $256 \times 256$ 的 `bfloat16` 张量上比较，可以揭示这段恒定时间的去向：

@!performance-model-matrix-products-across-sizes-3

::: {.d2l-note}
GPU 在 $1\text{--}4\,\mu\text{s}$ 内完成其中任一运算；其余的 $10\text{--}100\,\mu\text{s}$ 是**主机派发延迟 $h$**（Python 解释器、框架派发器和 CUDA 驱动启动）。对一个 $256 \times 256$ 乘积而言，最昂贵的部分就是请求它的那行 Python。
:::
:::

::: {.slide title="三下限时间上界与交叉拐点" only="pytorch"}
[统一时间模型]{.kicker}

::: {.cols .vc}
::: {.col}
$$t \;\gtrsim\; \max\!\left(h,\; \frac{\textrm{FLOPs}}{P},\; \frac{\textrm{bytes}}{\beta}\right)$$

- **占主导的下限指明状态：** 开销受限（$h$）、受算力约束（$\textrm{FLOPs}/P$）或受内存带宽约束（$\textrm{bytes}/\beta$）。
- **开销拐点（$n^* \approx (hP/2)^{1/3}$）：** 当 $n^* \approx 1{,}000$（每个运算 $h \approx 13\,\mu\text{s}$）时，方阵乘法的计算反超主机启动。
- **更快的 GPU 需要更宽的矩阵：** GPU 快 $14\times$，$n^*$ 提高 $14^{1/3} \approx 2.4\times$。
:::

::: {.col .fig}
@fig:ch13-perf-overhead-knee@pytorch
:::
:::
:::

::: {.slide title="三下限时间上界与交叉拐点" only="jax"}
[统一时间模型]{.kicker}

::: {.cols .vc}
::: {.col}
$$t \;\gtrsim\; \max\!\left(h,\; \frac{\textrm{FLOPs}}{P},\; \frac{\textrm{bytes}}{\beta}\right)$$

- **占主导的下限指明状态：** 开销受限（$h$）、受算力约束（$\textrm{FLOPs}/P$）或受内存带宽约束（$\textrm{bytes}/\beta$）。
- **开销拐点（$n^* \approx (hP/2)^{1/3}$）：** 单运算派发时 $n^* \approx 1{,}800$（$h \approx 70\,\mu\text{s}$）。
- **更快的 GPU 需要更宽的矩阵：** GPU 快 $14\times$，$n^*$ 提高 $14^{1/3} \approx 2.4\times$。
:::

::: {.col .fig}
@fig:ch13-perf-overhead-knee@jax
:::
:::
:::

::: {.slide title="诊断并修复三种性能状态"}
[诊断与疗法]{.kicker}

![](../img/mdl-perf-regimes.svg){width=68%}

| 状态 | 性能分析与计时的症状 | 标准系统级疗法 |
| :--- | :--- | :--- |
| **受算力约束** | GPU 繁忙 $\approx 100\%$；$I > I^*$；时间 $\propto \textrm{FLOPs}$ | 更窄的精度（`bf16`/`fp8`）、更少的 FLOPs、更多 GPU |
| **受内存带宽约束** | GPU 繁忙 $\approx 100\%$；$I < I^*$；时间 $\propto \textrm{bytes}$ | 算子融合、更大的批次 $B$、更窄的类型、片上分块 |
| **开销受限** | 内核之间 GPU 空闲；时间 $\approx h$ 与规模无关 | 编译整步、CUDA graph 重放、更大的批次 |
:::

::: {.slide title="预测并分析一个完整的 MLP 训练步"}
[步骤核算]{.kicker}

考虑一个 3 层 MLP（$4096 \to 4096 \to 4096 \to 10$）在批 $B = 1024$、`float32` 使用 `tf32` 张量核心（$P = 82.6\text{ TFLOP/s}$，$I^* = 82\text{ FLOP/byte}$）下的一步 SGD：

- **纸面预测（$2.5\text{ ms}$）：** 五个大 $1024 \times 4096 \times 4096$ 矩阵乘法（2 前向、2 权重梯度、1 输入梯度）在 $I \approx 340 > 82$ 下耗时 $5 \times \frac{2 \cdot 1024 \cdot 4096^2}{82.6 \times 10^{12}} = 5 \times 0.42 = 2.1\text{ ms}$，加上 SGD 更新中搬运 $12\text{ B} \times 33.6\text{M} = 0.40\text{ GB}$ 的 $0.40\text{ ms}$。

@!performance-model-profiling-a-training-step-2

::: {.d2l-note}
性能分析结果与 $2.5\text{ ms}$ 的纸面预测相差 $10\%$ 以内：GPU 在整步中接近 $100\%$ 繁忙，`gemm` 内核占设备时间的 $> 75\%$。
:::
:::

::: {.slide title="概念自检：屋顶线上界与开销拐点"}
[检验你的理解]{.kicker}

在一块 RTX 4090（`bfloat16` 峰值 $P = 165\text{ TFLOP/s}$、带宽 $\beta = 1.0\text{ TB/s}$、脊点 $I^* = 164\text{ FLOP/byte}$、主机启动 $h = 10\,\mu\text{s}$）上，预测每个 `bfloat16` 运算的约束下限与最短时间：

1. 对 $10^8$ 个数（$200\text{ MB}$ 读 + $200\text{ MB}$ 写）做逐元素加法 `x + 1`。
2. 把一个 $2048 \times 2048$ 线性层（$8.4\text{ MB}$ 权重）应用于单个词元（$B = 1$）。
3. 两个 $4096 \times 4096$ 矩阵相乘（$1.37 \times 10^{11}\text{ FLOPs}$，总流量 $100\text{ MB}$）。

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **受内存带宽约束（$I = 0.25 < 164$）：** 以 $1.0\text{ TB/s}$ 搬运 $4 \times 10^8\text{ B}$ $\to$ **$t \ge 0.40\text{ ms}$**（$\gg h = 10\,\mu\text{s}$）。
2. **开销受限（$h > \textrm{bytes}/\beta > \textrm{FLOPs}/P$）：** 搬运 $8.4\text{ MB}$ 需 $8.4\,\mu\text{s}$，计算需 $0.05\,\mu\text{s}$，因此主机派发 $h$ 是瓶颈 $\to$ **$t \ge 10\,\mu\text{s}$**。
3. **受算力约束（$I = 1365 > 164$）：** $1.37 \times 10^{11}\text{ FLOPs}$ 以 $165\text{ TFLOP/s}$ 计 $\to$ **$t \ge 0.83\text{ ms}$**（相比之下内存下限为 $0.10\text{ ms}$）。
:::
:::

::: {.slide title="小结：屋顶线与三状态模型"}
[要点回顾]{.kicker}

| 概念 / 量 | 公式 / 定义 | RTX 4090 上的取值 | 深度学习中的系统角色 |
| :--- | :--- | :--- | :--- |
| **算术强度（$I$）** | $\textrm{FLOPs} / \textrm{bytes moved}$ | $0.25$（加法）到 $> 10^3$（GEMM） | 区分缺内存的运算与算术饱和的运算 |
| **矩阵乘法强度（$\mathbf{X}\mathbf{W}$）** | $B \ll D, F$ 时 $\approx 2B/b$ | $\sim 1$（$B=1$）到 $910$（$B=8192$） | 解释分批为什么能加速线性层 |
| **屋顶线上界** | $\textrm{Throughput} \le \min(P, I\beta)$ | $P = 165\text{ TF/s}$，$\beta = 1\text{ TB/s}$ | 强度 $I$ 下可达 FLOP/s 的上界 |
| **脊点（$I^*$）** | $P / \beta$ | $164\text{ FLOP/B}$（`bf16`）、$82$（`tf32`） | 喂饱张量核心所需的最小强度 |
| **三下限步时上界** | $t \gtrsim \max(h, \textrm{FLOPs}/P, \textrm{bytes}/\beta)$ | $h \approx 13\text{--}100\,\mu\text{s}$ | 诊断开销受限、受算力约束与受内存带宽约束的运算 |
| **同步规则** | 循环外预热 + 屏障 | `d2l.Benchmark`、`kernel_times` | 防止主机-设备串行化与只计入队时间的计时 |
:::
