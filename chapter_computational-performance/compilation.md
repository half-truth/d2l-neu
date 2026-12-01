# 计算图与编译
:label:`sec_compilation`

在 :numref:`sec_perf_model` 中，八个操作的激活链 `gelu_ish`
耗时是同一张量上一次加法的八到九倍：每个
操作都以独立 GPU 核的方式运行，从 DRAM 读取输入再把
输出写回（18 次数组传输而非 2 次）。在小张量上，
同一条链变慢还有第二个原因：每个操作都从 Python
分发，主机启动每个核所花的时间比 GPU
执行它的时间还长。

这两种开销都源于 *eager 执行*（eager execution），它随 Python
执行到每个操作时逐个运行它们。在执行前把整个程序交给编译器
可以同时解决二者：*算子融合*（operation fusion）把逐元素链合并为单个
核，只读一次输入、写一次输出（治愈带宽受限的开销）；
*核重放*（kernel replay）记录一串核启动序列，并用单次主机调用
重放它们（治愈开销受限的开销）。大型的计算受限矩阵乘积自身
从二者中都得不到好处，不过编译它周围的逐元素操作
仍然划算。

```{.python .input #compilation-compute-graphs-and-compilation}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #compilation-compute-graphs-and-compilation}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #compilation-compute-graphs-and-compilation-1}
%%tab pytorch
import os
torch.set_float32_matmul_precision('high')  # fp32 matmuls may use tf32
# Detach PyTorch's profiler from the GPU when a profile ends; without this,
# every kernel launch after the first profile stays about 30% slower
os.environ['TEARDOWN_CUPTI'] = '1'
```

## 图捕获
:label:`subsec_comp-capture`

### 计算图
:label:`subsec_comp-graph`

神经网络的运算构成一个有向的 *计算图*（computation graph），其
节点是原始操作，边则承载张量
（:numref:`fig_compute_graph`）。eager 自动微分（:numref:`sec_autograd`）在前向传播期间
记录一条反向磁带，但这条记录来得太晚，
无法用于优化前向传播本身：当磁带存在时，每个
操作都已经付出了主机分发时间 $h$，并且各自在 GPU 内存中
完成了一次往返。优化程序需要 *图捕获*（graph capture）——
在操作执行之前获取计算图。

![带损失的两层网络的计算图。自动
微分沿它反向遍历；而在前向传播之前就拿到整张图的编译器
可以改写它。](../img/mdl-perf-compute-graph.svg)
:label:`fig_compute_graph`

### 追踪

现代框架通过 *追踪*（tracing）捕获图：在只承载形状与 dtype、
不携带具体数值的符号 *占位符*（placeholder）上把
Python 函数
运行一次（:numref:`fig_compile_pipelines`）。对占位符的每个张量操作
都被记录为图中的一个节点，而只依赖静态形状或循环边界的普通
Python 控制流则在追踪期间展开。编译器随后把捕获的图
降低为融合的 GPU 核并缓存起来，供未来形状与 dtype 匹配的调用复用。

![图捕获。第一次调用在占位符上追踪函数；编译器把记录的图
变成核，后续以相同形状与 dtype 进行的调用复用它们。依赖张量
取值的分支无法被记录，而新的形状或 dtype 可能开始
一次新的
捕获。](../img/mdl-perf-compile-pipelines.svg)
:label:`fig_compile_pipelines`

:begin_tab:`pytorch`
在 PyTorch 中，`torch.compile` 通过 TorchDynamo 拦截 Python 字节码
:cite:`Ansel.Yang.He.ea.2024`，把张量操作追踪成图，用
AOTAutograd 提前捕获反向图，再通过 Inductor 把二者
编译为融合的 Triton 与 C++ 核。Dynamo 在
输入形状与 dtype 上附加 *守卫*（guard），当守卫通过时，后续调用直接跳到编译好的
核。
:end_tab:

:begin_tab:`jax`
在 JAX 中，`jax.jit` 使用抽象 tracer 对象把函数追踪成
带类型的中间表示（*jaxpr*，可通过 `jax.make_jaxpr` 查看）
:cite:`Frostig.Johnson.Leary.2018`，XLA 编译器再将其降低为
按输入形状与 dtype 缓存的融合 GPU 核。
:end_tab:

### 依赖取值的分支

由于占位符不携带数值，tracer 无法对 `if x.sum() > 0:` 这类
依赖数据的 Python 分支求值。捕获系统有三种可能的
响应：

1. **冻结**具体示例输入所走的分支——速度快，但当未来的输入本应走另一个
   分支时会静默出错。
2. **拒绝**并报错，要求程序员把分支表达为
   图原语：要么是 *select*（对两个分支都求值并
   挑选其一），要么是 *条件算子*（conditional op）。
3. 通过插入 *图断点*（graph break）**回退**到 Python：在条件处结束第一个图，
   让 Python 对物化后的值求值该分支，
   再在第二个编译图中继续。

依赖静态张量形状的分支（`if x.shape[0] > 4:`）在追踪时已知，
无需特殊处理。下面看看我们的框架如何处理
依赖数据的分支。

```{.python .input #compilation-capture-two-philosophies-1}
%%tab pytorch
def f(x):
    x = x * 2
    if x.sum() > 0:        # Python needs the value of this comparison
        return x + 1
    return x - 1

explanation = torch._dynamo.explain(f)(torch.randn(8, device=d2l.try_gpu()))
print(f'graphs: {explanation.graph_count}, '
      f'breaks: {explanation.graph_break_count}')
for graph in explanation.graphs:
    print(graph.code.strip())
```

```{.python .input #compilation-capture-two-philosophies-1}
%%tab jax
def f(x):
    x = x * 2
    if x.sum() > 0:        # Python needs the value of this comparison
        return x + 1
    return x - 1

try:
    jax.jit(f)(jnp.ones(8))
except jax.errors.TracerBoolConversionError as e:
    print(type(e).__name__)

def f_select(x):  # Both alternatives in the graph; select keeps one
    x = x * 2
    return jax.lax.select(x.sum() > 0, x + 1, x - 1)

print(jax.make_jaxpr(f_select)(jnp.ones(8)))
```

:begin_tab:`pytorch`
默认情况下，`torch.compile` 插入一个图断点：图 1 计算 `x * 2`
和 `x.sum() > 0`，把控制权交回 Python 以对 `if` 求值，再为所选
分支分发图 2。传入 `fullgraph=True`（或使用
`torch.export`）则改为拒绝图断点，而把分支改写为
`torch.where(x.sum() > 0, x + 1, x - 1)` 会捕获单个图。
较老的 `torch.jit.trace` 会冻结其示例输入所走的分支。
:end_tab:

:begin_tab:`jax`
`jax.jit` 通过抛出 `TracerBoolConversionError` 来拒绝。把 Python
`if` 换成 `jax.lax.select`（当只应求值一个分支时用 `jax.lax.cond`）
则产生单个
jaxpr。
:end_tab:

### 形状与重编译

由于编译器把核特化到张量形状（分块大小、循环边界、内存布局），改变输入形状——
例如一个 epoch 最后一个较短的小批量，或可变的序列长度——除非编译器
能泛化到符号维度，否则会触发重编译。实践中，我们要么把输入
填充到少数几种分桶形状，要么把变化的轴
标记为动态。

```{.python .input #compilation-capture-two-philosophies-2}
%%tab pytorch
compilations = []
def recording_backend(gm, example_inputs):  # Called once per compilation
    compilations.append(gm)
    return gm.forward                       # Run the captured graph as is

g = torch.compile(lambda x: torch.sin(x) + 1, backend=recording_backend)
for n in (8, 8, 16, 32):
    g(torch.ones(n, device=d2l.try_gpu()))
print(f'compilations: {len(compilations)}')
print(compilations[-1].code.strip())
```

```{.python .input #compilation-capture-two-philosophies-2}
%%tab jax
@jax.jit
def g(x):
    print(f'tracing g for shape {x.shape}')  # Python runs only while tracing
    return jnp.sin(x) + 1

for n in (8, 8, 16, 32):
    g(jnp.ones(n))
```

:begin_tab:`pytorch`
Dynamo 在第一次调用时编译（$n = 8$），第二次调用
（$n = 8$）时复用该图，而在看到 $n = 16$ 时以符号维度
（`SymInt` `s77`）重新编译，此后即可处理 $n = 32$
而无需再编译。
:end_tab:

:begin_tab:`jax`
`jax.jit` 严格特化到静态形状：Python 的 `print` 在追踪期间
对长度 8、16、32 各执行一次（四次调用三次追踪），而
长度为 8 的第二次调用
直接命中缓存。
:end_tab:

## 算子融合
:label:`subsec_comp-fusion`

### 统计内存流量

在 eager 执行中，`gelu_ish(x)` 运行八个逐元素核（六个一元
算子各读一个数组、写一个数组，外加两个二元
算子各读两个数组、写一个数组），搬动 $10 + 8 = 18$ 个大小为 $nb$ 字节的数组。一个
融合核只读一次 `x`，把全部七个中间值保存在寄存器中，
并只写一次输出（:numref:`fig_fusion`），把内存流量减少了

$$
\frac{\textrm{bytes moved, eager}}{\textrm{bytes moved, fused}} =
\frac{(10 + 8)\, n b}{(1 + 1)\, n b} = 9.
$$

由于即使是融合核，在 fp32 下每 8 字节也只执行约 12 个 FLOPs
（$I \approx 1.5 \ll 82$ FLOP/字节），两个版本都是带宽受限的，
融合应使 `gelu_ish` 提速约 $9\times$。

![`gelu_ish` 的内存流量。eager 执行运行八个核，
读十个数组、写八个；融合核只读一次输入，
把七个中间结果保存在寄存器中，并只写一次
结果。](../img/mdl-perf-fusion.svg)
:label:`fig_fusion`

```{.python .input #compilation-what-the-compiler-does-fusion}
%%tab pytorch
x = torch.randn(4000, 4000, device=d2l.try_gpu())
compiled = torch.compile(d2l.gelu_ish)
assert torch.allclose(d2l.gelu_ish(x), compiled(x), atol=1e-6)  # Same answer
arrays_moved = {'eager': 18, 'compiled': 2}  # In units of x.nbytes
for desc, fn in (('eager', d2l.gelu_ish), ('compiled', compiled)):
    b = d2l.Benchmark(lambda: fn(x), desc=desc)
    print(f'{b}, {arrays_moved[desc] * x.nbytes / b.time / 1e9:.0f} GB/s')
```

```{.python .input #compilation-what-the-compiler-does-fusion}
%%tab jax
x = jax.random.normal(d2l.get_key(), (4000, 4000))
compiled = jax.jit(d2l.gelu_ish)
assert jnp.allclose(d2l.gelu_ish(x), compiled(x), atol=1e-6)  # Same answer
arrays_moved = {'eager': 18, 'compiled': 2}  # In units of x.nbytes
for desc, fn in (('eager', d2l.gelu_ish), ('compiled', compiled)):
    b = d2l.Benchmark(lambda: fn(x), desc=desc)
    print(f'{b}, {arrays_moved[desc] * x.nbytes / b.time / 1e9:.0f} GB/s')
```

两个版本都以 0.6–0.9 TB/s 的速率流过内存，编译后的版本
快 $8\times$ 到 $11\times$——正好落在 $9\times$ 的字节数预测附近——
仅仅靠消除了 18 次 DRAM 传输中的 16 次。

在 Transformer 块内部，激活融合有多重要？在一个宽度 $d = 2048$、FFN 隐藏宽度
$4d = 8192$ 的 bf16 1B 参数 GPT 中，
在 $M$ 个 token 上运行的不融合 8 操作激活要搬动 $18 \cdot 4dM \cdot 2 = 144\,dM$
字节，而其前后两个 FFN 矩阵乘积执行
$2 \cdot 2 \cdot M \cdot d \cdot 4d = 16\,d^2M$ 个 FLOPs。二者的时间比
与 token 数 $M$ 无关：

$$
\frac{t_\textrm{activation}}{t_\textrm{products}} =
\frac{144\, dM/\beta}{16\, d^2 M/P} = \frac{9 I^*}{d} \approx 0.72
$$

取 $I^* = 164$ FLOP/字节、$d = 2048$。不融合时，激活所花时间接近两个矩阵
乘积的四分之三；融合后，不到十分之一。

### 融合模式

编译器通常融合两种模式：

* **逐元素链**（激活、残差加法、dropout 掩码、优化器
  更新）：每个线程在寄存器中计算输出的第 $i$ 个元素。
* **行归约**（softmax、LayerNorm、RMSNorm）：每行能放进
  片上 SRAM，核只读一次该行，在片上完成归约与
  归一化，并只写一次输出。

编译器不会发明新算法：它们无法加速计算受限的
矩阵乘积，也无法自行发现 FlashAttention 这类分块算法
（:numref:`sec_attention-at-scale`, :cite:`Dao.Fu.Ermon.ea.2022`）——它通过在线 softmax
重缩放避免物化 $T \times T$ 注意力矩阵
（用 CUDA 或 Triton 手写 :cite:`Tillet.Kung.Cox.2019`）。

## 编译一个训练步
:label:`subsec_comp-wholestep`

现在来编译一个完整的训练步——前向传播、平方损失、
反向传播与 SGD 更新——对象是一个宽度 1,024 的 4 层 MLP，
使用 `gelu_ish` 激活，批大小为 512 个样本。

```{.python .input #compilation-compiling-a-training-step-1}
%%tab pytorch
class MLP(nn.Module):
    """Linear layers with the gelu_ish chain between them."""
    def __init__(self, width=1024, depth=4):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(width, width)
                                    for _ in range(depth))

    def forward(self, X):
        for layer in self.layers[:-1]:
            X = d2l.gelu_ish(layer(X))
        return self.layers[-1](X)

def train_step(net, X, Y, lr=0.1):  # Forward, backward, SGD update
    loss = ((net(X) - Y) ** 2).mean()
    grads = torch.autograd.grad(loss, list(net.parameters()))
    with torch.no_grad():
        for p, g in zip(net.parameters(), grads):
            p -= lr * g
    return loss
```

```{.python .input #compilation-compiling-a-training-step-1}
%%tab jax
def init_mlp(key, width=1024, depth=4):
    """Weights and biases drawn uniformly from +-1/sqrt(width)."""
    bound = 1 / width**0.5
    keys = jax.random.split(key, (depth, 2))
    return [(jax.random.uniform(kW, (width, width), minval=-bound,
                                maxval=bound),
             jax.random.uniform(kb, (width,), minval=-bound, maxval=bound))
            for kW, kb in keys]

def mlp(params, X):  # Linear layers with the gelu_ish chain between them
    for W, b in params[:-1]:
        X = d2l.gelu_ish(X @ W + b)
    W, b = params[-1]
    return X @ W + b

def train_step(params, X, Y, lr=0.1):  # Forward, backward, SGD update
    loss_fn = lambda p: ((mlp(p, X) - Y) ** 2).mean()
    loss, grads = jax.value_and_grad(loss_fn)(params)
    return loss, jax.tree.map(lambda p, g: p - lr * g, params, grads)
```

我们来预测这一步的耗时。四个前向乘积与七个反向
乘积（第一层不需要输入梯度）执行约 $11 \times 2
\cdot 512 \cdot 1024^2 \approx 1.2 \times 10^{10}$ 个 FLOPs（tf32 下按 82.6
TFLOP/s 计为 0.14 ms），而读取并
更新 16 MiB 参数要搬动约 96 MiB（按 1 TB/s 计为 0.10 ms），共
**约 0.25 ms** 的实际设备工作。然而，eager 执行要发出 100 多个
独立操作，每个耗时 $h \ge 10$ µs（主机启动开销 > 1 ms），
使 eager 步是开销受限的。

由于编译要在第一次调用时付出 $t_\textrm{compile}$ 的代价，之后每步节省
$t_\textrm{eager} - t_\textrm{compiled}$，因此收支平衡发生在

$$
n^* = \frac{t_\textrm{compile}}{t_\textrm{eager} - t_\textrm{compiled}}
$$
:eqlabel:`eq_compile_break_even`

步。

```{.python .input #compilation-whole-step-compilation-measured}
%%tab pytorch
net = MLP().to(d2l.try_gpu())
X, Y = (torch.randn(512, 1024, device=d2l.try_gpu()) for _ in range(2))
compiled_step = torch.compile(train_step)
t_first = d2l.Benchmark(lambda: compiled_step(net, X, Y),
                        warmup=0, repeats=1).time  # Includes compilation
t_eager = d2l.Benchmark(lambda: train_step(net, X, Y)).time
t_compiled = d2l.Benchmark(lambda: compiled_step(net, X, Y)).time
saved = t_eager - t_compiled  # Per step; a difference of two short times
print(f'first call: {t_first:.1f} s\n'
      f'eager: {1000 * t_eager:.2f} ms, compiled: {1000 * t_compiled:.2f} ms\n'
      'break-even: ' + (f'about {float(f"{t_first / saved:.1g}"):,.0f} steps'
                        if saved > 0 else 'never, compiled is not faster'))
# explain is internal to torch; it clears the compile cache and recompiles
print('graphs:', torch._dynamo.explain(train_step)(net, X, Y).graph_count)
```

```{.python .input #compilation-whole-step-compilation-measured}
%%tab jax
params = init_mlp(d2l.get_key())
X, Y = (jax.random.normal(d2l.get_key(), (512, 1024)) for _ in range(2))
compiled_step = jax.jit(train_step)
t_first = d2l.Benchmark(lambda: compiled_step(params, X, Y),
                        warmup=0, repeats=1).time  # Includes compilation
t_eager = d2l.Benchmark(lambda: train_step(params, X, Y)).time
t_compiled = d2l.Benchmark(lambda: compiled_step(params, X, Y)).time
saved = t_eager - t_compiled  # Per step; a difference of two short times
print(f'first call: {t_first:.1f} s\n'
      f'eager: {1000 * t_eager:.2f} ms, compiled: {1000 * t_compiled:.2f} ms\n'
      'break-even: ' + (f'about {float(f"{t_first / saved:.1g}"):,.0f} steps'
                        if saved > 0 else 'never, compiled is not faster'))
```

:begin_tab:`pytorch`
默认的 `torch.compile` 对该步的加速不足 $2\times$，仍比
0.25 ms 的设备工作高 5–10×：`torch.autograd.grad` 在前向/反向
传播与参数更新之间造成一个图断点，且
Inductor 生成的包装器仍然从 Python 逐个启动每个
核。
:end_tab:

:begin_tab:`jax`
`jax.jit` 把前向传播、反向传播与更新编译成
一次调用即启动的单个 XLA 程序，运行约 0.25 ms——
与我们的纸面估计相符，比未 jit 的 JAX
快约 $100\times$。
:end_tab:

## 核重放
:label:`subsec_comp-overhead`

融合无法合并矩阵乘法，而当剩下的核很短时，
每个核的主机启动就成了步时耗时的主导。考虑一个由 60
个宽度 256、无偏置的线性层加 $\tanh$ 激活组成的堆栈，批大小为 64
个样本（每次调用 120 个操作）。每层只执行 $8.4 \times 10^6$
个 FLOPs，搬动 384 KiB（屋顶线上 < 0.5 µs，实际设备执行约
4–5 µs，每个核在硬件核启动下限之上约 1–3 µs），而 eager
执行为每个操作付出 $h$（合计 $120\,h$）。

为消除每个核的主机分发，NVIDIA GPU 支持 *CUDA 图*（CUDA graphs）：运行时
把核启动序列与其固定缓冲区地址记录一次，
然后用单次主机启动重放整个序列。
由于缓冲区地址与形状被固化进录制，输入会在重放前
被复制进固定缓冲区，输出会在下一次
重放时被覆盖。

![一叠短核的主机与设备时间线。若每个核一次启动，
GPU 在每个核之前都要等待主机，其间空转。
CUDA 图在单次启动后重放整个序列，
让核背靠背地运行。](../img/mdl-perf-kernel-replay.svg)
:label:`fig_kernel_replay`

:numref:`fig_kernel_replay` 对比了两条时间线。核本身
在两种情形下耗时相同；重放消除的是
它们之间的空闲时间。

```{.python .input #compilation-the-overhead-regime-capture-and-replay}
%%tab pytorch
deep = nn.Sequential(*[m for _ in range(60)  # 120 operations per call
                       for m in (nn.Linear(256, 256, bias=False), nn.Tanh())])
deep = deep.to(d2l.try_gpu())
x = torch.randn(64, 256, device=d2l.try_gpu())

fused = torch.compile(deep)  # Inductor kernels, launched one at a time
replayed = torch.compile(deep, mode='reduce-overhead')  # As a CUDA graph
with torch.no_grad():  # Inference: every call is a complete step
    fused(x)
    replayed(x)  # Compiles and warms up; the next call records
    times = {}
    for desc, f in (('eager', deep), ('compiled', fused),
                    ('reduce-overhead', replayed)):
        t = times[desc] = d2l.Benchmark(lambda: f(x), repeats=100).time
        print(f'{desc}: {1000 * t:.2f} ms/call, '
              f'{1e6 * t / 120:.1f} µs per operation')
    # The kernels of the compiled stack, against the time of a call
    d2l.show_profile(d2l.kernel_times(lambda: fused(x)),
                     1000 * times['compiled'], rows=3)
```

```{.python .input #compilation-the-overhead-regime-capture-and-replay}
%%tab jax
def init_deep(key, depth=60, width=256):  # 120 operations per call
    return list(jax.random.uniform(key, (depth, width, width),
                                   minval=-width**-0.5, maxval=width**-0.5))

def deep(params, x):
    for W in params:
        x = jnp.tanh(x @ W)
    return x

params = init_deep(d2l.get_key())
x = jax.random.normal(d2l.get_key(), (64, 256))
jitted = jax.jit(deep)
jitted(params, x)  # First call compiles
times = {}
for desc, f in (('eager', deep), ('jit', jitted)):
    t = times[desc] = d2l.Benchmark(lambda: f(params, x), repeats=100).time
    print(f'{desc}: {1000 * t:.2f} ms/call, '
          f'{1e6 * t / 120:.1f} µs per operation')
# The kernels of the jitted stack, against the time of a call
d2l.show_profile(d2l.kernel_times(lambda: jitted(params, x)),
                 1000 * times['jit'], rows=3)
```

:begin_tab:`pytorch`
默认的 `torch.compile`（`fused`）只比 eager 执行快一点点：
由于 Inductor 把矩阵乘积委托给 cuBLAS，它无法把
$\tanh$ 融合进去，而且仍从 Python 逐个启动所有核
（GPU 在整个调用中只有约 15% 的时间繁忙）。通过
`mode='reduce-overhead'` 启用 CUDA 图，一次启动重放整个序列，
把调用时间缩短约 $7\times$，降到约 0.3 ms 的实际 GPU 执行。

把 `mode='reduce-overhead'` 应用到 :numref:`subsec_comp-wholestep` 的
MLP 训练步，同样把步时间削减到一毫秒以下，
GPU 繁忙于预测的 0.25 ms，其余时间
花在 `autograd.grad` 图断点处的
Python 上。
:end_tab:

:begin_tab:`jax`
`jax.jit` 把每个 $\tanh$ 直接融合进后面的矩阵乘积，
并把编译后的序列作为 XLA 命令缓冲（CUDA 图）重放，
比 eager 分发快约 $30\times$，GPU 在整个约 0.25 ms 的调用中
几乎一直
繁忙。
:end_tab:

```{.python .input #compilation-replaying-the-training-step}
%%tab pytorch
replayed_step = torch.compile(train_step, mode='reduce-overhead')
t = d2l.Benchmark(lambda: replayed_step(net, X, Y)).time
busy = sum(d2l.kernel_times(lambda: replayed_step(net, X, Y)).values())
print(f'training step, reduce-overhead: {1000 * t:.2f} ms/call, '
      f'GPU busy {busy:.2f} ms')
```

## 编译的局限
:label:`subsec_comp-hurts`

只有当程序运行超过 $n^*$ 步，且把大量时间花在带宽受限的
链或主机启动开销上时，编译才划算。请记住三个实用
注意事项：

* **依赖张量取值的分支：**记录标量损失、测试
  `if loss < 0.1:`，或依赖数据的索引（`x[x > 0]`）会强制产生图
  断点或错误。把主机端的读取留在编译函数之外，图内分支用
  `where` / `select` 或 `cond` 表达。
* **形状变化：**可变的序列长度，或一个 epoch 中最后较短的小批量，
  可能触发反复重编译。丢弃或填充最后一个小批量，
  并对变长序列分桶。
* **调试：**编译后的核无法在 Python 中逐行执行。
  先在 eager 模式下验证和调试，然后再编译。

## 小结

eager 执行一次运行一个操作，为每个核付出主机分发延迟 $h$，
并为每个逐元素操作付出一次 DRAM 往返。追踪在执行前
于符号占位符上捕获计算图；依赖数据的
分支必须用 select/条件原语改写，否则会产生图
断点，而形状变化会触发重编译，除非维度是
符号的。算子融合把逐元素链与片上行
归约合并为单个核——把 `gelu_ish` 的内存流量与运行时间
削减为九分之一——而 CUDA 图重放则为小模型和小批量
消除了每个核的主机启动开销。

## 习题

:begin_tab:`pytorch`
1. [code] **依赖取值的分支。** :numref:`subsec_comp-capture` 中的函数 `f`
   在其 `if` 处打断图。
    1. 用 `fullgraph=True` 编译 `f` 并阅读错误信息。用 `torch.cond` 改写
       这个分支，用 `torch._dynamo.explain` 验证它捕获单个图，并比较
       `torch.cond` 与 `torch.where`。
    1. 用 `d2l.Benchmark` 对编译后的原版本与编译后的 `torch.where` 版本
       在 8 元素输入和 $4000 \times 4000$
       输入上计时，并解释每种规模下差异的原因。
    1. 描述一对分支，使得 `torch.where`（对两个分支都求值）
       比一个图断点代价更高。

2. [code] **形状变化。** `torch.compile` 以输入形状为守卫，
   守卫失败时重新编译（:numref:`subsec_comp-capture`）。
    1. 用 `recording_backend` 编译 `torch.tanh(x) * 2 + 1`，并在
       长度为 $8, 16, 32, \ldots, 8192$ 的向量上调用。统计编译次数，
       并用 `torch._logging.set_logs(recompiles=True)` 查看原因。
    1. 分别用 `dynamic=False`，以及在第一次调用前加
       `torch._dynamo.mark_dynamic(x, 0)` 重复实验。每种情况下发生
       多少次编译，什么时候 `mark_dynamic` 更可取？
:end_tab:

:begin_tab:`jax`
1. [code] **依赖取值的分支。** 追踪用符号占位符
   替换参数值（:numref:`subsec_comp-capture`）。
    1. 用 `jnp.where` 与 `jax.lax.cond` 改写 `f` 的分支，并用
       `jax.make_jaxpr` 检查两个 jaxpr。各自在运行时执行
       哪些操作？
    1. 把 `jax.vmap` 应用到 `jax.lax.cond` 版本上，处理一批向量，
       并检查其 jaxpr。条件变成了什么，为什么？
    1. 对一个依赖 `x.shape[0] > 4` 分支的函数做 jit，并在长度为
       3、5、6 的向量上调用。它为什么能成功，追踪了几次？

2. [code] **形状变化。** jit 后的函数会特化到其参数
   形状（:numref:`subsec_comp-capture`）。
    1. 对一个返回 `jnp.tanh(x).mean()` 并在追踪期间递增 Python
       计数器的函数做 jit。在长度为 100、200、
       300 的向量上调用（各三次），并比较首次调用与缓存调用的
       时间。
    1. 把每个输入都填充到长度 512，并传入掩码或长度，使单次追踪
       能对全部三种长度计算出精确的未填充均值。
    1. 比较把长度作为被追踪数组传入与用 `static_argnums`
       标记它两种方式。
:end_tab:

3. [code] **矩阵乘积背后的融合。** ● 编译会让一个大型
   矩阵乘积保持不变，但会融合它后面的逐元素链。
   在峰值算力 $P$、带宽 $\beta$、拐点 $I^* = P/\beta$ 的 GPU 上，考虑
   $n \times n$ bf16 矩阵 `a` 的 `gelu_ish(a @ a)`。把乘积
   建模为计算受限（$2n^3/P$ 秒），把链建模为
   带宽受限（eager 模式下为 $m = 18$ 个 $n^2$ 元素、每个 $b = 2$ 字节
   的数组，融合后为 2 个数组）。
    1. 用 $n, m, b, I^*$ 推导编译版相对 eager 执行的加速上界 $S(n)$，
       在 RTX 4090（$I^* \approx 164$）上取 $n = 1024, 4096, 16384$ 求值，
       并找出 $S(n) = 1.1$ 的 $n$。
    1. 对 $n = 256, 512, \ldots, 8192$ 测量 `gelu_ish(a @ a)` 的
       eager 与编译耗时，把测得的加速比与 $S(n)$
       画在一起，并解释它们在何处不同。

4. **融合一个归约。** ● 对 $R \times d$ fp32 矩阵，数值稳定的逐行 softmax
   可以写成五个 eager 操作：行最大值、减法、指数、行求和
   与除法。
    1. 统计五个 eager 核与一个把每行保存在 SRAM 中的单个融合核各自的
       DRAM 读写次数（保留与 $Rd$ 成比例的项），并给出
       带宽受限下的加速因子。
    1. 当一行超过 SRAM 容量时，分别求两种融合核的最少遍数：
       一种用独立的两遍计算最大值与求和，
       另一种是在线单遍归约，维护 $m_j = \max(m_{j-1}, x_j)$
       与 $s_j = s_{j-1} e^{m_{j-1} - m_j} + e^{x_j - m_j}$。
       验证 $s_d = \sum_{j=1}^d e^{x_j - m_d}$。

:begin_tab:`pytorch`
5. [code] **编译优化器。** ● 用 `torch.optim.Adam`（`zero_grad`、
    `backward`、`step`）改写 :numref:`subsec_comp-wholestep` 的
    训练步。
    1. 用 `torch._dynamo.explain` 检查该步：它捕获几个图，
       在何处打断？
    1. 统计一次 SGD 更新与一次 Adam 更新（:numref:`sec_adam`）各自至少读写的
       参数规模数组数，对两种优化器分别计时 eager 与编译后的步，并解释为什么
       编译更新对其中一种收益更大。
:end_tab:

:begin_tab:`jax`
5. [code] **追踪期常量。** jit 函数的 Python 体
    只在追踪期间运行（:numref:`subsec_comp-capture`）。
    1. 对一个返回 `x + np.random.randn()` 的函数做 jit，调用两次，
       检查其 jaxpr，并解释两个输出。
    1. 假设一个 jit 的 dropout 函数从 Python 全局变量读取 PRNG
       密钥。解释当该全局变量被重新赋值时跨步骤会发生什么，并改写该函数，
       使每次调用都抽取新的掩码。
:end_tab:

6. [code] **开销交叉点。** ● 利用 :numref:`subsec_comp-overhead` 的
   60 层堆栈，探究核重放在何处不再
   重要：
    1. 在宽度 256、深度 $L \in [10, 200]$ 下对 eager 与重放执行计时，
       拟合 $t(L) = c + sL$，并比较斜率。
    1. 由 $\max(\textrm{FLOPs}/P, \textrm{bytes}/\beta) = h$ 预测一层的矩阵乘积
       执行耗时与启动耗时相等的宽度。然后在深度 60、宽度
       从 64 到 4,096 的范围内测量 eager 与重放的耗时，并把交叉宽度
       与你的预测比较。
    1. 用 `d2l.kernel_times` 与 `d2l.show_profile` 分析 eager 堆栈，
       并把其设备繁忙占比与每次启动的墙钟时间
       与编译后的剖析结果比较。

[Discussions](https://d2l.discourse.group/t/36789)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §13.3]{.kicker}

编译器、算子融合与图捕获<br>**图捕获与追踪 · 取值分支与动态形状 · 算子融合 · 整步编译 · CUDA 图**
:::
:::

::: {.slide title="为什么一个八操作的激活要多搬 9× 的字节"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **冗余的 DRAM 往返：**eager 模式下，8 操作的 `gelu_ish(x)` 启动 8 个独立的核，读 10 个数组、写 8 个数组（$18 \times 61\text{ MiB} = 1.07\text{ GiB}$，而下限是 $122\text{ MiB}$）。
- **每核的主机分发：**在小张量上，Python 为 8 个核中的每一个付出启动延迟 $h$（$10\text{--}100\,\mu\text{s}$）。
- **编译器的解药：**算子融合把中间值留在寄存器中（DRAM 流量减少 $9\times$），CUDA 图重放把主机分发压缩为 1 次调用。
:::

::: {.col .fig .big}
@fig:ch13-perf-eager-penalties
:::
:::
:::

::: {.slide title="Eager 自动微分 vs. 提前的图捕获"}
[计算图]{.kicker}

![](../img/mdl-perf-compute-graph.svg){width=78%}

- **为什么 eager 自动微分来得太晚：**eager 模式在前向传播*期间*动态构建反向磁带——当磁带存在时，每个前向操作都已经付出了主机启动延迟 $h$，并把输出刷进了 GPU DRAM。
- **提前的图捕获：**要把 `add` 融合进 `relu` 或调度内存复用，编译器必须在执行核*之前*捕获前向与反向计算图。
:::

::: {.slide title="符号追踪与编译流水线" only="pytorch"}
[追踪占位符]{.kicker}

![](../img/mdl-perf-compile-pipelines.svg){width=88%}

- **追踪如何工作：**第一次调用时，框架使用携带 `shape` 与 `dtype` 但无数值的符号 **占位符**（tracer）执行 Python 函数，把每个张量原语记录进图，同时展开静态 Python 循环。
- **降低与缓存（`torch.compile`）：**TorchDynamo 拦截字节码，AOTAutograd 追踪反向传播，Inductor 生成由形状/dtype 检查守卫的融合 Triton/C++ 核。
:::

::: {.slide title="符号追踪与编译流水线" only="jax"}
[追踪占位符]{.kicker}

![](../img/mdl-perf-compile-pipelines.svg){width=88%}

- **追踪如何工作：**第一次调用时，框架使用携带 `shape` 与 `dtype` 但无数值的符号 **占位符**（tracer）执行 Python 函数，把每个张量原语记录进图，同时展开静态 Python 循环。
- **降低与缓存（`jax.jit`）：**`jax.jit` 追踪出带类型的 `jaxpr`，XLA 将其降低为按输入形状与 dtype 缓存的融合 GPU 核。
:::

::: {.slide title="tracer 处理数据依赖分支的三种方式" only="pytorch"}
[控制流]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 冻结（`torch.jit.trace`）：**只记录一个示例输入所走的分支——快，但当新输入走另一分支时**静默出错**。
- **2. 拒绝（`fullgraph=True`）：**抛出追踪期错误，要求在单个融合程序内使用图原语（`torch.where` 或 `torch.cond`）。
- **3. 回退（`torch.compile` 默认）：**插入**图断点**，让 GPU 与 Python 同步以求值 `if`，再启动图 2。
:::

::: {.col .fig .big}
@fig:ch13-perf-branch-strategies@pytorch
:::
:::
:::

::: {.slide title="tracer 处理数据依赖分支的三种方式" only="jax"}
[控制流]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 冻结：**只记录一个示例输入所走的分支——快，但当新输入走另一分支时**静默出错**。
- **2. 拒绝（`jax.jit`）：**抛出追踪期错误，要求在单个融合程序内使用图原语（`jnp.where`/`lax.select` 或 `lax.cond`）。
- **3. 回退：**插入**图断点**，让 GPU 与 Python 同步以求值 `if`，再启动图 2。
:::

::: {.col .fig .big}
@fig:ch13-perf-branch-strategies@jax
:::
:::
:::

::: {.slide title="torch.compile 中图断点 vs. torch.where" only="pytorch" layout="tall-output"}
[PyTorch 中的取值分支]{.kicker}

用 `torch._dynamo.explain` 检查一个含数据依赖 `if x.sum() > 0:` 的函数，可以看到 TorchDynamo 如何在分支处切分程序：

@!compilation-capture-two-philosophies-1

- **两个图、一个断点：**图 1 计算 `x * 2` 与布尔标量 `x.sum() > 0`；Python 阻塞在设备上读取该布尔值，并分发图 2（`x + 1` 或 `x - 1`）。
- **单图改写：**把 `if` 换成 `torch.where(x.sum() > 0, x + 1, x - 1)`（或 `torch.cond`）可消除主机同步屏障，捕获单个图（`fullgraph=True`）。
:::

::: {.slide title="jax.jit 中的 TracerBoolConversionError vs. lax.select" only="jax"}
[JAX 中的取值分支]{.kicker}

在 JAX 中，试图在 `jax.jit` 内部把被追踪的布尔数组 `x.sum() > 0` 转成 Python `bool` 会立即抛出 `TracerBoolConversionError`：

@!compilation-capture-two-philosophies-1

- **`jax.lax.select`（或 `jnp.where`）：**在单个 `jaxpr` 内对两个轻量逐元素分支都求值，并在设备上选择输出，无需任何主机同步。
- **`jax.lax.cond`：**当只应执行被走的分支时（例如跳过一次昂贵计算），编译为真正的条件原语。
:::

::: {.slide title="Dynamo 中的形状守卫与符号维度" only="pytorch"}
[动态形状]{.kicker}

由于编译后的核把分块大小与循环边界特化到张量形状，改变输入长度会触发守卫失败与重编译：

@!compilation-capture-two-philosophies-2

- **自动的符号泛化：**Dynamo 在 $n = 8$ 时编译一次，第二次 $n = 8$ 调用复用缓存的核，看到 $n = 16$ 时以符号整数维度（`SymInt` `s77`）重新编译，它无需再编译即可处理 $n = 32$。
:::

::: {.slide title="jax.jit 的静态形状特化与缓存" only="jax"}
[静态形状]{.kicker}

`jax.jit` 以每个参数的精确静态 `shape` 与 `dtype` 为键，缓存编译好的 XLA 可执行文件：

@compilation-capture-two-philosophies-2

- **副作用只在追踪时运行：**Python 的 `print` 在每个不同长度（$8, 16, 32$）的第一次调用时执行，而长度 $8$ 的第二次调用直接命中编译缓存，不再运行 Python。
:::

::: {.slide title="无需重编译地处理不规则序列"}
[分桶与填充]{.kicker}

::: {.cols .vc}
::: {.col}
- **未填充的不规则长度（$100, 128, 75$）：**每个新序列长度都触发一次数秒级的编译暂停，令训练循环反复颠簸。
- **2 的幂 / 64 的倍数分桶：**把长度 $100$ 和 $75$ 用掩码 token 填充到桶 $128$，只编译并缓存 **1 个核**。
- **epoch 尾批：**为静态形状编译或重放 CUDA 图时，总是传 `drop_last=True`（或填充最后一批）。
:::

::: {.col .fig .big}
@fig:ch13-perf-shape-bucketing
:::
:::
:::

::: {.slide title="算子融合消除片外的 DRAM 往返"}
[算子融合]{.kicker}

![](../img/mdl-perf-fusion.svg){width=78%}

- **寄存器驻留的中间值：**融合核把每个元素 $x_i$ 从 DRAM 只读一次，在片上寄存器内完成 `gelu_ish` 的全部 $8$ 个操作，并把最终结果只写一次到 DRAM：
  $$\textrm{Traffic Reduction} \;=\; \frac{\textrm{bytes moved (eager)}}{\textrm{bytes moved (fused)}} \;=\; \frac{(10\textrm{ reads} + 8\textrm{ writes})\, n b}{(1\textrm{ read} + 1\textrm{ write})\, n b} \;=\; 9\times$$
:::

::: {.slide title="融合后的 gelu_ish 如字节预测般快 9×"}
[融合实测]{.kicker}

即使融合之后，`gelu_ish` 在 `float32` 下每 $8\text{ B}$ 也只执行约 $\sim 12\text{ FLOPs}$（$I \approx 1.5 \ll 82\text{ FLOP/byte}$），因此 eager 与编译版本都仍是带宽受限的：

@!compilation-what-the-compiler-does-fusion

::: {.d2l-note}
务必先用 `allclose` 验证，因为编译器融合可能重排浮点加法的顺序。两个版本都以 $0.6\text{--}0.9\text{ TB/s}$ 的速率搬运数据，编译后的核运行快 **$8\text{--}11\times$**，与我们的 $9\times$ 字节数之比吻合。
:::
:::

::: {.slide title="1B GPT 块内激活融合的影响"}
[Transformer FFN 融合]{.kicker}

::: {.cols .vc}
::: {.col}
$$\frac{t_{\textrm{act (eager)}}}{t_{\textrm{FFN matmuls}}} \;=\; \frac{9 I^*}{d} \;\approx\; 0.72$$

- **与词元数 $M$ 无关：** 在 $M = 8{,}192$ 个词元（$d = 2048$，隐藏层 $4d = 8192$）下，两个 `bf16` FFN GEMM 在 $165\text{ TFLOP/s}$ 下耗时约 $\sim 3.3\text{ ms}$。
- **Eager 与融合后的激活：** 未融合的 8 操作 `gelu_ish` 搬运 $2.25\text{ GiB}$（$\sim 2.4\text{ ms}$，占 GEMM 时间的 **$72\%$**）；融合将流量削减 $9\times$ 到 $256\text{ MiB}$（$\sim 0.27\text{ ms}$，占 GEMM 时间 $< 8\%$）。
:::

::: {.col .fig}
@fig:ch13-perf-ffn-fusion-ratio
:::
:::
:::

::: {.slide title="编译器会融合什么，手写分块核算法又负责什么"}
[融合的边界]{.kicker}

::: {.cols .vc}
::: {.col}
- **自动融合：** 逐元素链（激活、残差相加、AdamW）与驻留 SRAM 的行归约（RMSNorm、行 softmax）合并为 1 次读 + 1 次写。
- **交给库 GEMM：** 稠密矩阵乘（$\mathbf{X}\mathbf{W}$）已经通过 cuBLAS/CUTLASS 分块运行在接近 $P$ 的吞吐上，并可选择融合偏置/激活的收尾操作。
- **需要自定义分块算法：** 要避免 $T \times T$ 注意力矩阵进 DRAM，就需要 FlashAttention 在 K/V 分块间做在线 softmax 重缩放。
:::

::: {.col .fig .big}
@fig:ch13-perf-fusion-scope
:::
:::
:::

::: {.slide title="对一个完整 4 层 MLP 训练步的核算"}
[整步预测]{.kicker}

考虑一个宽度 $1024$、激活函数为 `gelu_ish` 的 4 层 MLP 在批大小 $B = 512$、`float32` 精度（`tf32` Tensor Core，$P = 82.6\text{ TFLOP/s}$）下的完整训练步（前向、MSE 损失、反向与 SGD 更新）：

- **计算下限（$0.14\text{ ms}$）：** 四个前向与七个反向矩阵乘（第一层不需要输入梯度）共执行 $11 \times 2 \cdot 512 \cdot 1024^2 \approx 1.18 \times 10^{10}\text{ FLOPs}$，在 $82.6\text{ TFLOP/s}$ 下耗时 $0.14\text{ ms}$。
- **带宽下限（$0.10\text{ ms}$）：** 参数 $16\text{ MiB}$ 与激活 $2\text{ MiB}$ 经约 $\sim 6$ 次流经共搬运 $\sim 96\text{ MiB}$，在 $1\text{ TB/s}$ 下耗时 $0.10\text{ ms}$（设备端总工作约 $\sim \mathbf{0.25\text{ ms}}$）。
- **Eager 启动下限（$> 1.0\text{ ms}$）：** eager 执行要分发 $> 100$ 个小操作，每个 $h \ge 10\,\mu\text{s}$，使 eager 步骤以 $5\text{--}10\times$ 的倍率变为**开销受限**。
:::

::: {.slide title="编译训练步：图断点与核启动" only="pytorch"}
[整步编译]{.kicker}

对 4 层 MLP 训练步应用默认的 `torch.compile(train_step)`，相比 eager 执行加速不足 $2\times$，仍比 $0.25\text{ ms}$ 的设备下限慢 $5\text{--}10\times$：

@!compilation-whole-step-compilation-measured

- **默认 `torch.compile` 在这里仍受开销限制的原因：** 在 `train_step` 内调用 `torch.autograd.grad` 会造成图断点（`graphs: 2`），而 Inductor 的 Python 包装器仍从 CPU 逐一启动每个编译后的核。
:::

::: {.slide title="把训练步编译为单个 XLA 程序" only="jax"}
[整步编译]{.kicker}

对训练步应用 `jax.jit(train_step)`，把前向计算、`jax.value_and_grad` 与 `jax.tree.map` 的 SGD 更新一并捕获为单个 XLA 可执行体，用一次调用完成分发：

@!compilation-whole-step-compilation-measured

- **与 $0.25\text{ ms}$ 的纸面估计吻合：** 编译后的步骤运行在 $\sim 0.25\text{ ms}$——比未 jitting 的 eager JAX 分发快约 **$100\times$**，只需几百步即可收回编译成本。
:::

::: {.slide title="编译收支平衡步数 n*"}
[摊销编译时间]{.kicker}

由于图捕获、优化与核代码生成要在第一步付出一段墙钟时间 $t_{\textrm{compile}}$，编译只有在 $n^*$ 步之后才开始划算：

$$n^* \;=\; \frac{t_{\textrm{compile}}}{t_{\textrm{eager}} - t_{\textrm{compiled}}}$$

- **算例：** 若编译耗时 $t_{\textrm{compile}} = 30\text{ s}$，每步节省 $t_{\textrm{eager}} - t_{\textrm{compiled}} = 10\text{ ms/step}$，则运行在 $n^* = 3{,}000\text{ steps}$ 收支平衡——相对于 $100{,}000$ 步的训练微不足道，但对 $200$ 步的快速评估是净亏损。
- **持久编译缓存：** 编译器可以把编译产物缓存到磁盘，使后续进程运行中的 $t_{\textrm{compile}}$ 从几十秒降到一秒的一小部分。
:::

::: {.slide title="融合不够用时：薄层启动开销"}
[开销受限区间]{.kicker}

算子融合无法合并相邻的矩阵乘。考虑一个由 $256 \times 256$ 线性层与 $\tanh$ 激活构成的 60 层网络，批大小 $B = 64$（每次前向调用 $120$ 个操作）：

- **每层设备端工作（$\sim 4\text{--}5\,\mu\text{s}$）：** 每层执行 $2 \cdot 64 \cdot 256^2 = 8.4 \times 10^6\text{ FLOPs}$ 并搬运 $384\text{ KiB}$（按屋顶线 $< 0.5\,\mu\text{s}$，但每个核高于硬件核启动下限约 $\sim 1\text{--}3\,\mu\text{s}$，每层 $2\text{--}3$ 个核）。
- **主机启动成本（$120\,h$）：** 从 Python 逐一启动其 $120\text{--}180$ 个核要花 $\gtrsim 2\text{ ms}$ 主机时间，而 GPU 工作只有 $\sim 0.3\text{ ms}$，GPU 约有 $\sim 85\%$ 的时间在空闲。
:::

::: {.slide title="CUDA 图：一次录制，一次主机调用重放"}
[核重放]{.kicker}

::: {.cols .vc}
::: {.col}
- **捕获阶段：** 在专用流上的一次预热运行把每个核的描述符、网格形状和精确的 GPU 内存指针记录进一张静态图。
- **重放阶段（`cudaGraphLaunch`）：** 一次 CPU 调用把整张 60+ 核的图交给 GPU 硬件调度器，消除每核的 Python/驱动开销 $h$。
- **静态契约：** 形状与缓冲区地址已被固化——图内不允许动态形状或主机同步屏障（`item()`、`print`）。
:::

::: {.col .fig .big}
@fig:ch13-perf-cuda-graph-replay
:::
:::
:::

::: {.slide title="CUDA 图重放使 60 层堆叠加速 7×" only="pytorch"}
[测量重放]{.kicker}

在 60 层堆叠上比较 `eager`、默认 `torch.compile`（`fused`）与 `torch.compile(..., mode='reduce-overhead')`（`replayed`），把融合与启动重放的效果分开：

@!compilation-the-overhead-regime-capture-and-replay

::: {.d2l-note}
默认 `torch.compile` 只让 GPU 在调用期间保持约 $\sim 15\%$ 的占用，因为 Python 仍要逐个启动每层的 cuBLAS 与 Triton 核；`mode='reduce-overhead'` 在一次启动中重放所有核，把调用时间缩短 **$7\times$**，降到约 $\sim 0.3\text{ ms}$ 的设备占用时间。
:::
:::

::: {.slide title="XLA 命令缓冲使 60 层堆叠加速 30×" only="jax"}
[测量重放]{.kicker}

在 JAX 中，`jax.jit` 把每个 $\tanh$ 直接融合进后续的矩阵乘核，并通过 XLA 命令缓冲（CUDA 图）重放编译后的序列：

@!compilation-the-overhead-regime-capture-and-replay

::: {.d2l-note}
单次 Python 调用在 $0.25\text{ ms}$ 内分发全部 60 层（每个操作约 $\sim 2\,\mu\text{s}$，GPU 在调用期间保持 $95\%$ 的占用），比 eager 的逐层分发快约 **$30\times$**。
:::
:::

::: {.slide title="1 毫秒内重放 MLP 训练步" only="pytorch"}
[步骤重放]{.kicker}

对 4 层 MLP 训练步应用 `mode='reduce-overhead'`，为前向/反向图与更新图记录 CUDA 图，把步骤时间压到一毫秒以内：

@!compilation-replaying-the-training-step

- **剩余差距：** GPU 的占用时间正是预测的 $0.25\text{ ms}$，剩下的约 $\sim 0.5\text{ ms}$ 花在两个重放图之间 `autograd.grad` 的图断点处的 Python 上。
:::

::: {.slide title="何时不编译：实践中的失败模式"}
[实践陷阱]{.kicker}

在编译模型或训练步之前，先检查四种实践中的失败模式：

- **短运行（$N_{\textrm{steps}} < n^*$）：** 如果脚本只跑几十个评估批，编译时间 $t_{\textrm{compile}}$ 将超过省下的全部执行时间。
- **每步形状参差：** 对每步增长 $1$ 个词元的序列调用编译后的函数，会触发连续重编译，除非填充到固定的桶里。
- **图内主机读取与日志：** 在编译后的步骤里调用 `print(loss)` 或 `if loss.item() < 0.1:` 会强制产生图断点或追踪错误；把日志留在编译后的步骤函数之外。
- **逐行调试：** 融合核内部的栈回溯与断点无法逐行映射回 Python；调试数值正确性时务必先在 eager 模式下进行。
:::

::: {.slide title="概念检查：融合加速、重放与填充"}
[检验你的理解]{.kicker}

用三个编译器设计场景检验你的理解：

1. 对 $R \times d$ 的 `float32` 矩阵做逐行 softmax，在 eager 模式下运行为 $5$ 个核：`m = max(x)`（1 次读）、`y = x - m`（1 次读、1 次写）、`e = exp(y)`（1 次读、1 次写）、`s = sum(e)`（1 次读）、`p = e / s`（1 次读、1 次写）。假设每行都能放进片上 SRAM，把 softmax 融合为 1 个核后内存流量的加速比是多少？
2. 某一步启动 $400$ 个小核，每个的主机分发时间为 $h = 8\,\mu\text{s}$，而 GPU 核执行总时间为 $1.5\text{ ms}$。哪个区间是瓶颈，CUDA 图重放的最大加速比是多少？
3. 单个步骤只包含一个 $8192 \times 8192$ 的 `bfloat16` 矩阵乘。编译它能使它加速多少？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **$\mathbf{4\times}$ 加速：** 5 个 eager 核执行 $5\text{ reads} + 3\text{ writes} = 8 Rd$ 次传输（忽略 $O(R)$ 的行标量）；单个融合的 SRAM 归约执行 $1\text{ read} + 1\text{ write} = 2 Rd$ 次传输（$8/2 = 4\times$）。
2. **开销受限：** 主机分发耗时 $400 \times 8\,\mu\text{s} = 3.2\text{ ms} > 1.5\text{ ms}$。CUDA 图重放把主机分发坍缩为一次启动，把步骤时间从 $3.2\text{ ms}$ 缩到 $1.5\text{ ms}$（**$\approx 2.1\times$ 加速**）。
3. **$1.0\times$（无加速）：** $8192^2$ 的 GEMM 在单个 cuBLAS 核内已接近 $165\text{ TFLOP/s}$ 的计算受限状态；没有逐元素传输可融合，也没有启动间隙可隐藏。
:::
:::

::: {.slide title="总结：图捕获、算子融合与重放" only="pytorch"}
[要点回顾]{.kicker}

| 编译机制 | 针对区间 | 工作原理 | 本章具体基准 |
| :--- | :--- | :--- | :--- |
| **符号式追踪** | 前提条件 | 在形状/dtype 占位符上把 Python 跑一遍（`TorchDynamo`） | 能捕获静态循环；依赖取值的分支需要 `torch.where` 或 `torch.cond` |
| **形状特化** | 前提条件 | 针对输入形状特化分块大小（`SymInt` 守卫） | 形状参差的序列必须填充/分桶以避免重编译 |
| **算子融合** | **带宽受限** | 把逐元素链与 SRAM 行归约合并为 1 次 DRAM 读 + 1 次写 | 8 操作的 `gelu_ish` 流量从 $18 \to 2$ 个数组（**$9\times$ 加速**） |
| **CUDA 图重放** | **开销受限** | 记录核启动描述符与指针；一次主机调用重放全部 | 60 层宽 256 的堆叠加速 **$7\times$** |
| **收支平衡步数 $n^*$** | 成本检查 | $n^* = t_{\textrm{compile}} / (t_{\textrm{eager}} - t_{\textrm{compiled}})$ | 把数秒的编译成本摊销到 $> 10^3$ 个训练步之上 |
:::

::: {.slide title="总结：图捕获、算子融合与重放" only="jax"}
[要点回顾]{.kicker}

| 编译机制 | 针对区间 | 工作原理 | 本章具体基准 |
| :--- | :--- | :--- | :--- |
| **符号式追踪** | 前提条件 | 在形状/dtype 占位符上把 Python 跑一遍（`jaxpr`） | 能捕获静态循环；依赖取值的分支需要 `lax.select` 或 `lax.cond` |
| **形状特化** | 前提条件 | 针对输入形状特化分块大小（静态形状缓存） | 形状参差的序列必须填充/分桶以避免重编译 |
| **算子融合** | **带宽受限** | 把逐元素链与 SRAM 行归约合并为 1 次 DRAM 读 + 1 次写 | 8 操作的 `gelu_ish` 流量从 $18 \to 2$ 个数组（**$9\times$ 加速**） |
| **CUDA 图重放** | **开销受限** | 记录核启动描述符与指针；一次主机调用重放全部 | 60 层宽 256 的堆叠加速 **$30\times$** |
| **收支平衡步数 $n^*$** | 成本检查 | $n^* = t_{\textrm{compile}} / (t_{\textrm{eager}} - t_{\textrm{compiled}})$ | 把数秒的编译成本摊销到 $> 10^3$ 个训练步之上 |
:::
