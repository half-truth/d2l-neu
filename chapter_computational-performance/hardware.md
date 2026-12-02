# 硬件
:label:`sec_hardware`

上一节用两个常数刻画了一块 GPU——峰值算术速率 $P$ 与内存带宽 $\beta$——并表明，每字节执行
$I$ 个 FLOP 的运算至多运行在 $\min(P, I\beta)$。在
RTX 4090 上，bf16 矩阵乘法的 $P = 165$ TFLOP/s，而 $\beta \approx 1$
TB/s：显卡从内存读取一个字节的时间里，它能执行 165 次
浮点运算。这两个数字从何而来，为什么移动一个字节
比执行一次 FLOP 耗时长
这么多？

考虑用一个 10 亿参数的 GPT 逐个词元地生成文本
(:numref:`sec_kv-cache`)。以 bf16 存储时，其权重占用 2 GB，而每生成
一个词元都要读取全部权重。单个词元的算术（$2 \times 10^9$ FLOPs）
只需 Tensor Core 12 µs，而以实际达到的 0.9 TB/s 读取 2 GB 权重
需要 2.2 ms。因此单条流的解码速度至多约 450
词元/s，算术单元在 99% 的时间里处于空闲。

三个物理事实解释了这一差距：数据必须跨越芯片之间的边界；片外连线的扩展速度
远慢于片上晶体管；而且移动一个字节
消耗的能量比用它进行计算高出
若干个数量级。三者共同解释了为什么
脊点 $P/\beta$ 在数百的量级，并且随硬件世代不断上升。
我们的实例是运行本书 notebook 的工作站（四块 RTX 4090 GPU，2026 年末）；
:citet:`Hennessy.Patterson.2011` 深入讲解了计算机体系结构，
:numref:`sec_hardware_buyers` 则讨论硬件选购。

```{.python .input #hardware}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #hardware}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 内存层次
:label:`subsec_hw-bytes`

程序接触到的每一个字节都驻留在用容量换速度的内存层次之中
(:numref:`fig_memory_hierarchy`)。片上寄存器和
SRAM 缓存容量约 0.1 GB，可提供数十 TB/s 的带宽。GPU 的片外 DRAM——数据中心卡上的
*高带宽内存*（HBM）或消费级卡上的 GDDR——容量为数十到数百 GB，
带宽 1–8 TB/s。主机 DRAM 每个 CPU 插槽容量数百 GB，带宽约 0.5 TB/s，
NVMe 闪存容量达 TB 量级，带宽约 14 GB/s，网络存储则更远
一层。

![2026 年末的内存层次。每往下一层，容量按数量级增长，而
每秒能提供的字节数按数量级
减少。](../img/mdl-perf-memory-hierarchy.svg)
:label:`fig_memory_hierarchy`

### 带宽与延迟

:numref:`fig_bandwidth_ladder` 将一次训练任务用到的数据通路按近
三个数量级排序，从 14 GB/s（NVMe）到 8 TB/s（NVIDIA B200
HBM）。一条规律解释了每一级：**带宽等于数据连线的数量
乘以每条线的位速率**。RTX 4090 通过 384 条连线访问
其 GDDR6X 内存，每条 21 Gb/s（约 1 TB/s），而它的
PCIe 4.0 ×16 插槽每个方向 16 条通道，每条 16 Gb/s（32 GB/s）——每条线的速度
大致相同，但连线数少了 $24\times$。

距离决定了连线数量。HBM 堆栈位于 GPU 封装内部，
距芯片仅几毫米，由数千条短线连接；板级走线
可支持数百条连线，而插槽或线缆只有几十条通道。
**每远离芯片一步，连线数量以及随之而来的带宽
就大约减少一个数量级。**B200 以 8 TB/s 读取 HBM，
经 NVLink 5 以 0.9 TB/s 连接对等 GPU（约 36 条通道，每条 200 Gb/s），
并以 64 GB/s 经 PCIe 5.0 连接主机。

![训练任务用到的各数据通路的带宽，2026 年末。链路计数
只算单向。本机的内存与主机链路以
橙色标出。](../img/mdl-perf-bandwidth-ladder.svg)
:label:`fig_bandwidth_ladder`

带宽决定稳态流量；*延迟*则是第一个字节到达所需的
时间（:numref:`fig_latency_ladder`，其中 RTX 4090 微基准数据来自
:citet:`Luo.Fan.Li.ea.2024`）。从 Python 派发的一次急切执行算子
占用 10–100 µs 主机时间（其中硬件核启动占 1–5 µs）。在
10 µs 内 RTX 4090 可搬运 10 MB 数据，这正是小操作
由派发开销而非内存或计算主导的原因。

![对数尺度下的延迟。高亮条目是从 Python 派发的一次框架操作的
主机时间，核启动是其
一部分。](../img/mdl-perf-latency-ladder.svg)
:label:`fig_latency_ladder`

延迟与带宽通过*访问模式*相互作用。DRAM 只有在连续地址上才能达到其
标称带宽。让我们对 1 GiB 的 fp32
向量 `x[idx]` 做一次 gather：一次令 `idx` 为恒等排列，另一次
为随机排列。GPU 内存以 32 字节的*扇区*为单位传输数据，因此
每次随机的 4 字节读取会取回整个 32 字节扇区，而索引与
输出向量仍按顺序流式传输（总共约多搬运 $3\times$ 的字节）。

```{.python .input #hardware-bandwidth-and-latency}
%%tab pytorch
n = 256 * 1024 * 1024
x = torch.randn(n, device=d2l.try_gpu())  # 1 GiB fp32
times = {}
for desc in ('identity', 'random'):
    idx = (torch.arange(n, device=x.device) if desc == 'identity' else
           torch.randperm(n, device=x.device))
    # Bytes per element: the index and the output stream; x is read as
    # 4 bytes in order, or as a whole 32-byte sector at a random address
    nbytes = idx.dtype.itemsize + 4 + (4 if desc == 'identity' else 32)
    times[desc] = d2l.Benchmark(lambda: x[idx]).time
    print(f'{desc:8s}: {1e3 * times[desc]:5.1f} ms, '
          f'{nbytes * n / times[desc] / 1e12:.2f} TB/s at {nbytes} B/element')
    del idx  # Free the 2 GiB index before making the next one
print(f'random / identity: {times["random"] / times["identity"]:.1f}x')
```

```{.python .input #hardware-bandwidth-and-latency}
%%tab jax
n = 256 * 1024 * 1024
x = jax.random.normal(d2l.get_key(), (n,))  # 1 GiB fp32
gather = jax.jit(lambda x, idx: x[idx])
times = {}
for desc in ('identity', 'random'):
    idx = (jnp.arange(n) if desc == 'identity' else
           jax.random.permutation(d2l.get_key(), n))
    # Bytes per element: the index and the output stream; x is read as
    # 4 bytes in order, or as a whole 32-byte sector at a random address
    nbytes = idx.dtype.itemsize + 4 + (4 if desc == 'identity' else 32)
    times[desc] = d2l.Benchmark(lambda: gather(x, idx)).time
    print(f'{desc:8s}: {1e3 * times[desc]:5.1f} ms, '
          f'{nbytes * n / times[desc] / 1e12:.2f} TB/s at {nbytes} B/element')
print(f'random / identity: {times["random"] / times["identity"]:.1f}x')
```

恒等排列的 gather 以约 0.9 TB/s 流式传输，而随机 gather 耗时
约 37 ms（慢 $8\text{--}11\times$），即便把每次读取都记作完整的 32 字节扇区，
也只达到峰值带宽的三分之一。除 32 字节扇区之外，DRAM 还以数 KB 的
已打开*行*为单位提供数据；
连续地址共享一个已打开的行，而随机地址则反复
付出打开新行的延迟代价（并且会缺失地址转换缓存）。

稠密矩阵乘法和嵌入查找（每个词元读取数千字节的连续行）能高效流式传输。
相比之下，细粒度的随机访问（稀疏矩阵、图遍历、哈希表）只能运行在
$\beta$ 的一小部分。更一般地，传输一段以启动延迟 $\alpha$ 开头、共 $n$
字节的连续数据块需要 $t(n) = \alpha + n/\beta$ 时间，
并在 $n_{1/2} = \alpha\beta$ 处达到峰值带宽的一半 :cite:`Hockney.1994`。
对于 NVMe 驱动器（$\alpha \approx 50\text{--}100$ µs，$\beta = 14$ GB/s），
$n_{1/2} \approx 1$ MB，这就是磁盘上的数据集
要按 MB 量级的分片而非单个样本
进行混洗的原因。

## 计算与内存带宽
:label:`subsec_hw-shoreline`

### 面积与周长

算术单元填满硅片内部（按面积扩展，
$O(n^2)$），而 I/O 焊点沿周长即*海岸线*分布
（按边长扩展，$O(n)$，:numref:`fig_shoreline`）。缩小晶体管也有
同样的效果：特征尺寸减半时逻辑密度翻两番，而
芯片边缘的焊球间距收缩得慢得多。

![计算是面积，I/O 是周长。芯片边长翻倍使其算力
翻两番，但 I/O 的空间
只翻一番。](../img/mdl-perf-shoreline.svg)
:label:`fig_shoreline`

架构师用两种方式缓解海岸线瓶颈：

1. **硅中介层上的 HBM：** 将 DRAM 裸片垂直堆叠在
   GPU 裸片旁，用数千条短而致密的中介层连线取代几百条板级走线
   （使 B200 达到 8 TB/s，而 CPU 插槽只有约 0.5 TB/s）。
2. **多裸片封装：** 由于光刻将单裸片面积限制在
   *光罩极限*（约 $858\,\textrm{mm}^2$），B200 这类旗舰加速器
   将两块光罩极限的裸片封装在一起，使周长翻倍，
   得以容纳八个 HBM 堆栈。

### 世代趋势

从 V100（2017）经 A100、H100 到 B200（2024）的各代 NVIDIA 数据中心产品中，
稠密 16 位 FLOP/s 每代增长约 $2.6\times$，内存
带宽每代约 $2.0\times$，容量每代约 $1.8\times$
:cite:`Gholami.Yao.Kim.ea.2024`。因此，脊点从
V100 的 139 FLOP/byte 翻倍到 H100 的 295（B200 为 281）：一个
强度为 200 FLOP/byte 的运算在 V100 上是计算受限的，但在 H100 或 B200 上则是
带宽受限的。

### 每次操作的能耗
:label:`subsec_hw-energy`

功耗为带宽设置了第二道硬性上限。在 45 nm CMOS 工艺中
（:numref:`fig_energy_ladder`，:citet:`Horowitz.2014`），一次 fp32 乘法
耗能 3.7 pJ，一次 8 位整数加法耗能 0.03 pJ，而从片外
DRAM 读取 64 位耗能 1.3–2.6 nJ——大约相当于 **500 次 fp32 乘法**。
片上 SRAM 读取介于两者之间（10–100 pJ，取决于距离）。虽然
现代工艺节点把所有数字都缩小了，但这一层次结构依然未变：
移动数据的耗能远高于对数据进行计算。算子融合、
更窄的数值格式和激活重计算之所以省电，
与它们省时的原因完全相同。

![45 nm 工艺下每次操作的能耗。一次 64 位 DRAM 读取的代价
约相当于 500 次 fp32
乘法。](../img/mdl-perf-energy-ladder.svg)
:label:`fig_energy_ladder`

## GPU
:label:`subsec_hw-gpu`

### 流式多处理器

GPU 将其芯片面积用于安置数千个算术单元，它们组织为
*流式多处理器*（SM；RTX 4090 上有 128 个）。每个 SM 以称为
*线程束*（warp）的 32 线程同步组执行线程。SM 不是依靠大容量
缓存来隐藏 DRAM 延迟，而是在每个周期切换线程束，这样其他
线程束可以计算，而停顿的线程束在等待内存。

根据 Little 定律 :cite:`Little.1961`，要让带宽为
$\beta = 1.0$ TB/s 的内存管线在 250 ns 的延迟下保持满载，需要
随时有 $1.0\,\textrm{TB/s} \times 250\,\textrm{ns} \approx 250$ KB 的数据在途
（每个 SM 约 2 KB，即每个 SM 16 个线程束，每个线程束都在等待每
线程一次 4 字节的加载）。并行度不足以维持 250 KB 在途的核函数
将成为延迟受限而非带宽受限。

### Tensor Core 与数值格式

*Tensor Core* 在单条指令内对小矩阵块执行乘加运算，
把取指和译码的开销摊到整个矩阵块上，很像 TPU 的脉动阵列
:cite:`Kung.1988,Jouppi.Young.Patil.ea.2017`。在
H100 上，bf16 Tensor Core 可达 989 TFLOP/s，而标量 fp32 只有 67 TFLOP/s
（$15\times$）；在消费级 RTX 4090 上，这一比值为 $2\times$。

我们可以直接从规格参数推导出 RTX 4090 的峰值吞吐量：
128 个 SM $\times$ 128 个 fp32 单元 $= 16{,}384$ 个单元，每个单元在 2.52 GHz 加速频率
下每周期执行一次融合乘加（2 FLOPs）：

$$
P_\textrm{fp32} = 16{,}384 \times 2 \times 2.52 \times 10^{9}\ \textrm{s}^{-1}
\approx 82.6\ \textrm{TFLOP/s}.
$$

其 Tensor Core 以 tf32 运行时为同样的 82.6 TFLOP/s，bf16（fp32
累加）为 $2\times = 165.2$ TFLOP/s，fp8 标称为
$4\times = 330.4$ TFLOP/s。本章将实测 tf32 和 bf16 的速率；
fp8 速率只是一个标称值，我们的代码都没有用到它。

![逐位绘制的浮点格式。fp32、tf32 和 bf16 共享
8 位指数，因而共享同一量程。tf32 是 Tensor Core 的一种计算模式，
其值以 32 位存储；除此之外每往下一级，
每个值所占的字节数减半。](../img/mdl-perf-float-formats.svg)
:label:`fig_float_formats`

如 :numref:`fig_float_formats` 所示，收窄格式有两个
屋顶线效应：

1. **位宽减半，搬运的字节数减半**（让带宽受限的
   核函数最多加速 $2\times$，权重存储减半），tf32 除外，它
   在 Tensor Core 内部以 19 位数值（10 位尾数）计算，
   但在内存中仍存储 32 位浮点数。
2. **位宽减半通常使 Tensor Core 的计算屋顶 $P$ 翻倍。**

8 位及以下的格式需要显式的缩放因子。fp8 对前向激活/权重使用 E4M3，
对梯度使用 E5M2，并配合按张量或按分块的缩放
:cite:`Micikevicius.Stosic.Burgess.ea.2022`。在 4 位时（fp4 / E2M1，
只能编码 $-6$ 到 $6$ 的 15 个值），按张量缩放难以应对
离群值，因此硬件采用*微缩放*（microscaling）——每 16
（NVFP4）或 32（OCP MX）个元素共享一个缩放因子 :cite:`Rouhani.Zhao.More.ea.2023`。

### 加速器规格

:numref:`tab_gpu_specs` 比较了两块数据中心 GPU 和两张消费级显卡。

:四款广泛部署的 GPU。稠密 Tensor Core 吞吐量按加速频率下 fp32 累加计，单位 TFLOP/s（TF）。两张消费级卡的 fp8 和 fp4 条目为标称值：fp8 是 bf16 速率的两倍，RTX 5090 的 fp4 条目沿用厂商的宣传数字，并非实测。链路计数只算单向。
:label:`tab_gpu_specs`

| | H100 SXM | B200 | RTX 4090（本机） | RTX 5090 |
|---|---|---|---|---|
| 内存 $C$ | 80 GB HBM3 | 180 GB HBM3e | 24 GB GDDR6X | 32 GB GDDR7 |
| 内存带宽 $\beta$ | 3.35 TB/s | 8 TB/s | 1.0 TB/s | 1.8 TB/s |
| bf16 | 989 TF | 2,250 TF | 165 TF | 210 TF |
| fp8 | 1,979 TF | 4,500 TF | 330 TF | 419 TF |
| fp4 | — | 9,000 TF | — | 1,676 TF |
| 脊点（bf16） | 295 FLOP/B | 281 FLOP/B | 164 FLOP/B | 117 FLOP/B |
| 与其他 GPU 的链路 | NVLink 4, 450 GB/s | NVLink 5, 900 GB/s | 经主机 PCIe 4.0 ×16，$\le 32$ GB/s | 经主机 PCIe 5.0 ×16，$\le 64$ GB/s |
| 功耗 | 700 W | 1,000 W | 450 W | 575 W |

## GPU 之外的数据通路

### 主机
:label:`subsec_hw-cpu`

当 GPU 执行算术运算时，主机 CPU 仍要完成三项可能
成为训练瓶颈的任务：派发核函数（每次调用耗时 $h$）、
运行数据加载与预处理流水线，以及经由 PCIe 中转
主机到设备的传输。

GPU 的 DMA*拷贝引擎*只有在数据位于页锁定（*pinned*）主机内存时，
才能在 SM 计算的同时经 PCIe 传输数据。来自普通
*可分页*内存的传输必须先由 CPU 拷贝到内部
pinned 暂存缓冲区。让我们比较一下 256 MiB 数组的
可分页与 pinned 传输速率。

```{.python .input #hardware-the-cpu-s-role}
%%tab pytorch
x_pageable = torch.randn(64 * 1024 * 1024)  # 256 MiB on the host
x_pinned = x_pageable.pin_memory()
gpu = d2l.try_gpu()
for desc, src in [('pageable', x_pageable), ('pinned', x_pinned)]:
    t = d2l.Benchmark(lambda: src.to(gpu, non_blocking=True)).time
    print(f'{desc}: {src.nbytes / t / 1e9:.1f} GB/s')
```

```{.python .input #hardware-the-cpu-s-role}
%%tab jax
x_pageable = np.random.default_rng().standard_normal(
    64 * 1024 * 1024, dtype=np.float32)  # 256 MiB on the host
gpu = jax.devices()[0]
on_gpu = jax.sharding.SingleDeviceSharding(gpu, memory_kind='device')
x_pinned = jax.device_put(x_pageable, jax.sharding.SingleDeviceSharding(
    gpu, memory_kind='pinned_host'))
for desc, src in [('pageable', x_pageable), ('pinned', x_pinned)]:
    t = d2l.Benchmark(
        lambda: jax.device_put(src, on_gpu).block_until_ready()).time
    print(f'{desc}: {src.nbytes / t / 1e9:.1f} GB/s')
```

pinned 传输达到约 23 GB/s——约为 PCIe 4.0 ×16 的 32 GB/s 理论上限的四分之三，
比 GPU 内存慢 $40\times$——而
可分页传输因额外的主机内存拷贝而更慢。能放进
GPU 内存的数据集就应留在设备上；从
主机流式传输的小批量应使用与计算重叠的 pinned 主机内存。

:begin_tab:`pytorch`
设置了 `pin_memory=True` 的 `DataLoader` 会把小批量暂存在 pinned 内存中。
:end_tab:

:begin_tab:`jax`
以 `'pinned_host'` 内存类别放置的数组驻留在 pinned 内存中。
:end_tab:

### GPU 之间的链路
:label:`subsec_hw-interconnects`

数据中心 GPU 通过专用的 NVLink 互连网络通信（H100 每个方向
450 GB/s，B200 为 900 GB/s）。消费级 RTX 4090 卡既没有 NVLink
也没有 PCIe 点对点（P2P）访问：如 :numref:`fig_pcie_topology` 所示，
在我们的四 GPU 工作站上，每个 GPU 之间的字节都必须先上行一条 PCIe 4.0
链路，穿过主机 DRAM，再下行另一条，使 GPU 到 GPU 的传输上限
只有约 23 GB/s 的 pinned 拷贝速率（比 NVLink 5 慢 $40\times$）。

![本机，由 `nvidia-smi topo` 报告：四块 RTX 4090 两两成对
位于两个 PCIe 主机桥之后，既没有点对点访问也没有 NVLink。
高亮的路径是每个字节从一块 GPU
到另一块 GPU 的必经之路。](../img/mdl-perf-pcie-topology.svg)
:label:`fig_pcie_topology`

对于我们的 10 亿参数 GPT（$S = 4$ GB 的 fp32 梯度），在本机上以 23 GB/s
搬运一次梯度至少需要 0.17 s，而经 NVLink 5 只需 < 5 ms——
占了 8,192 词元步骤在峰值 bf16 吞吐率下 0.3 s 计算时间的
一半以上。

## 屋顶线上的工作负载
:label:`subsec_hw-two-workloads`

语言模型推断跨越两种状态
（:numref:`subsec_kv-cache-prefill-decode`）。*预填充*（prefill）并行处理
$n$ 个词元的提示，达到 $I \approx n$ 的强度（上限是层
宽度），运行在计算屋顶上。*解码*（decode）每步生成一个词元，
读取全部 $2N$ 字节的 bf16 权重外加 KV 缓存，强度只有
$I \approx 1$ FLOP/byte。

### 单流与批量解码

由于单流解码是带宽受限的，其词元速率的上界
为

$$
\textrm{tokens/s} \;\lesssim\;
\frac{\beta}{\textrm{bytes per token}} \;=\;
\frac{\beta}{2N + \textrm{KV bytes}}.
$$
:eqlabel:`eq_hw_decode_bound`

当模型权重填满一张卡的内存容量 $C$ 时，最大单流解码速率是
*内存扫过时间* $C/\beta$ 的倒数：
即把 GPU DRAM 的每个字节都读一遍所需的时间。在
:numref:`tab_gpu_specs` 的全部四款 GPU 中，容量和带宽相差 $7\text{--}8\times$，
但 $C/\beta$ 都保持在 **20 ms** 附近（H100 和 RTX 4090 为 24 ms，B200 为 22.5 ms，
RTX 5090 为 18 ms）。因此，任何填满其 GPU 的稠密模型
单流解码速率都约为 40–55 词元/s，无论在消费级卡还是
旗舰级数据中心 GPU 上。该上界假设每个词元都读取每个权重。
混合专家模型（:numref:`sec_moe`）只读取其路由器为某个词元选中的专家，
因此解码快于 $C/\beta$
所暗示的速度。

将 $B$ 条并发序列组成一批，可把权重读取摊到 $B$ 个词元上，
将权重强度提升到 $I \approx B$ FLOP/byte，直到 $B$ 达到
脊点（如 :numref:`subsec_perf-roofline-test` 所测），不过每条
序列仍要读取自己的 KV 缓存（:numref:`subsec_kv-cache-batching`）。

### 经验法则

:numref:`tab_rules_of_thumb` 总结了本章其余部分用到的
关键硬件常数。

:经验法则：:numref:`tab_gpu_specs` 中广泛部署 GPU 的特征量级（最新的数据中心产品超出上端）、它们在本机（四块无点对点访问的 RTX 4090）上的取值，以及各自为何重要。
:label:`tab_rules_of_thumb`

| 量 | 典型量级 | 本机 | 为何重要 |
|---|---|---|---|
| 每次调用的主机时间 $h$ | 10 µs 到 0.1 ms | 13–100 µs（:numref:`sec_perf_model`） | 小操作无法让 GPU 保持忙碌 |
| 峰值 bf16 速率 $P$ | 0.17–2.3 PFLOP/s | 165 TFLOP/s | 大矩阵乘法的速度上限 |
| GPU 内存带宽 $\beta$ | 1–8 TB/s | ~0.9 TB/s（标称 1.0） | 逐元素运算与解码的速度上限 |
| 脊点 $P/\beta$ | 120–300 FLOP/byte | 164 FLOP/byte | 低于它时，时间由内存带宽决定 |
| 扫过时间 $C/\beta$ | ~20 ms | 24 ms | 能放下的最大稠密模型以约 40–55 词元/s 解码 1 条流 |
| 主机到设备（pinned） | 32–64 GB/s（PCIe 4/5） | ~23 GB/s | 训练数据保留在设备上或 pinned 内存中 |
| GPU 到 GPU | 450–900 GB/s（NVLink） | 经主机 $\le 23$ GB/s（:numref:`sec_multi_gpu`） | 决定每次梯度交换的时间 |
| 每参数字节数（Adam） | 16（fp32）、18（混合） | 16–18 | 决定能放下的模型规模（:numref:`sec_memory_precision`） |
| 每词元字节数（解码） | $2N$ + KV 缓存（bf16） | | tokens/s $\lesssim \beta / \textrm{bytes per token}$ |

## 小结

带宽等于连线数乘以每条线的速率。由于连线只能沿芯片周长
引出而算术单元填满其面积——又由于片外数据搬运
耗能比算术高出数百倍——脊点
$P/\beta$ 位于数百 FLOP/byte，并随硬件
世代不断上升。内存以 32 字节扇区为单位从已打开的 DRAM 行中传输数据，
因此细粒度随机读取只能达到 $\beta$ 的一小部分，而要打满 $\beta$
就需要在线程束间保持 $\beta \times \textrm{latency}$ 字节在途。
更窄的数值格式将内存流量减半并通常使 $P$ 翻倍。最后，
单流解码的上界是 $\beta / (2N + \textrm{KV bytes})$，而且
由于现代 GPU 的内存扫过时间 $C/\beta$ 都约为 20 ms，
任何一张卡上能放下的最大稠密模型单流
解码速率约为 40–55 词元/s。

## 练习

1. [code] **实测延迟与带宽。** ● 分块传输模型 $t(n) = \alpha + n/\beta$（$n_{1/2} = \alpha\beta$）（:numref:`subsec_hw-bytes`）描述的是单次同步调用。
    1. 对 :numref:`subsec_perf-regimes` 中的逐元素乘法 `x * 1.5`，取 $\alpha = h$、$\beta$ 取自你在 :numref:`sec_perf_model` 中的测量，预测 $n_{1/2}$。
    1. 对从 1 MB 到 2 GB 的张量尺寸给 `x * 1.5` 计时，在双对数坐标上绘出实际带宽随尺寸的变化，并将状态转变与 :numref:`fig_latency_ladder` 以及 :numref:`fig_memory_hierarchy` 中片上 L2 缓存容量联系起来。
    1. 对 4 KB 到 256 MB 的传输重复 :numref:`subsec_hw-cpu` 的主机到设备测量，并拟合 $\alpha$ 与渐近带宽。

2. **连线与速率。** :numref:`subsec_hw-bytes` 将带宽写为连线数乘以每条线的速率。
    1. 一条 DDR5-6400 内存条有 64 条数据连线，每条 6.4 Gb/s。一个 HBM3e 堆栈有 1,024 条数据连线，而 B200 载有八个堆栈。计算一条内存条的带宽、支撑 0.5 TB/s 的 CPU 插槽所需的内存条数，以及 :numref:`tab_gpu_specs` 中 B200 的 8 TB/s 所蕴含的每线数据速率。哪个因素解释了 CPU 插槽与 B200 之间的差距？
    1. B200 的两块裸片各自紧邻八个 HBM 堆栈中的四个。若每块裸片上的 SM 以合计 8 TB/s 的速率等概率读取两半内存，封装内桥接每个方向必须承载多大带宽？

3. **吃不饱的输入流水线。** 假设某训练任务的 GPU 计算能
   以 2 GB/s 处理解码后的图像。每个 CPU worker 依次经过两个
   阶段：以 1 GB/s（压缩后）从 NVMe 读取压缩的 JPEG，并在一个 CPU 核上
   以 0.3 GB/s（解码输出，尺寸放大 $8\times$）解码它们。随后，
   训练循环在计算之前以 12 GB/s 把每个解码后的小批量从可分页主机内存
   同步拷贝到 GPU。
    1. 一个 worker 以多大速率（按解码后的字节/s）交付小批量，
       哪个阶段是瓶颈？
    1. 需要多少个并行的 worker 进程才能让 GPU 不挨饿？
    1. 同步的可分页拷贝会把每步拉长多少比例，
       改用 24 GB/s 的异步 pinned 内存拷贝后
       这一比例又如何变化？

4. **链路的脊点。** 脊点 $P/\beta$ 适用于任何带宽为 $\beta$ 的
   数据通路，计算的是一个字节穿过该通路期间设备
   能执行的 FLOP 数。
    1. 计算一个 RTX 4090 对其自身 DRAM 的 bf16 $P/\beta$，
       以及对 23 GB/s 经主机中转的 GPU 到 GPU 通路的 $P/\beta$；再计算
       一个 B200 对其 HBM 以及对 NVLink 5 单个方向（900 GB/s）的 $P/\beta$。
    1. 在数据并行训练中（:numref:`sec_multi_gpu`），每块 GPU 持有
       一个具有 $N$ 个参数的模型，每步处理 $T$ 个词元、每词元约
       $6N$ FLOPs，并通过 allreduce 对 bf16 梯度求和，
       每块 GPU 发送约 $4N$
       字节。在不重叠的情况下证明：通信耗时不超过计算耗时，当且仅当
       $T$ 超过一个与链路脊点成正比、与 $N$ 无关的阈值。
    1. 对 NVLink 5、23 GB/s 的 pinned 拷贝速率，以及本机默认经主机中转的
       NCCL 所达到的 2.4 GB/s
       （:numref:`sec_multi_gpu_concise`），计算这一词元阈值。

5. **启动受限的解码。** 在急切的单流解码中，CPU 逐个启动
   每个块的每个核函数，与此同时 GPU 读取该块的权重。假设
   宽度为 $d$ 的 $L$ 个块各持有 $12d^2$ 个 bf16 权重，每个词元启动
   $K = 12$ 个核函数，每个核函数 $h = 8$ µs 的主机时间。
    1. 证明是主机启动时间还是权重读取时间成为瓶颈
       与 $L$ 无关，并求出 RTX 4090
       和 B200 上的临界宽度 $d^*$。
    1. 在 RTX 4090 上计算 GPT-2 Small（$d = 768$，$L = 12$）的
       两个上界。哪个成为瓶颈？
    1. $d^*$ 从 RTX 4090 到 B200 的移动，对
       更快 GPU 上 CUDA 图捕获与重放（:numref:`sec_compilation`）的
       重要性意味着什么？

6. [code] **按块混洗的 gather。** ● 重复 :numref:`subsec_hw-bytes` 的 gather
   基准测试，但不打乱单个元素，而是对 $k \in \{1, 2, 4, \ldots, 1024\}$ 的
   $k$ 个元素的连续块做排列。绘出实际带宽随块大小（以字节计）
   的变化，并将临界大小与 32 字节扇区
   大小以及 DRAM 行的
   KB 量级相比较。

7. **延迟隐藏。** ● 将 Little 定律（:numref:`subsec_hw-gpu`）应用于
   内存延迟隐藏：
    1. 计算在 250 ns 延迟下打满 B200 的 8 TB/s HBM 所需的在途字节数，
       并与 RTX 4090 的 250 KB 比较。在 DRAM 延迟几乎不变的同时
       带宽按每代约 $2\times$ 增长，这对核函数必须暴露的
       并行度意味着什么？
    1. 在指针追踪中，每次加载的地址依赖上一次加载，
       每条链上只能有一个在途请求。对于具有 90 ns DDR5
       延迟和 64 字节缓存行的 CPU，计算单条链的带宽，
       以及打满 0.5 TB/s 插槽所需的
       独立链数。

[Discussions](https://d2l.discourse.group/t/36788)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §13.2]{.kicker}

硬件剖析：CPU、GPU、Tensor Core 与内存层次<br>**内存层次 · 连线数与海岸线 · 扇区访问 · SM 与 Tensor Core · PCIe 与 NVLink · 解码扫过时间**
:::
:::

::: {.slide title="为什么一块 165-TFLOP/s 的 GPU 每秒只能解码 450 个词元"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **算术时间（$12\,\mu\text{s}$）：** 在 1B GPT 上以 $165\text{ TFLOP/s}$ 执行每个词元 $2N = 2 \times 10^9\text{ FLOPs}$ 需 $12\,\mu\text{s}$。
- **内存传输时间（$2.2\text{ ms}$）：** 以 $0.9\text{ TB/s}$ 从 GDDR6X 流式读取全部 $2\text{ GB}$ 的 `bf16` 权重需 $2.2\text{ ms}$——几乎是 **$200\times$ 更长**。
- **吞吐上限（$\sim 450\text{ tok/s}$）：** 单流解码让 Tensor Core 在 $99\%$ 的时间里空闲。
:::

::: {.col .fig .big}
@fig:ch13-perf-decode-bottleneck
:::
:::
:::

::: {.slide title="内存层次：以容量换带宽"}
[内存层次]{.kicker}

![](../img/mdl-perf-memory-hierarchy.svg){height=400px}

- **片上寄存器与 SRAM（$L_1$/shared、$L_2$）：** 距 ALU 仅几毫米，容量 $\sim 0.1\text{ GB}$，可提供数十 $\text{TB/s}$。
- **片外 GPU DRAM（GDDR6X / HBM3e）及更远：** 容量按数量级增长（$24\text{--}180\text{ GB}$ DRAM $\to$ 数百 $\text{GB}$ 主机内存 $\to$ $\text{TB}$ 级 NVMe），而带宽在每个边界处都按数量级下降。
:::

::: {.slide title="带宽等于连线数乘以每条线的位速率"}
[物理带宽]{.kicker}

::: {.cols .vc}
::: {.col .fig}
![](../img/mdl-perf-bandwidth-ladder.svg){height=460px}
:::

::: {.col}
- **连线定律：** $\text{BW} = N_{\text{wires}} \times r_{\text{wire}}$（数据连线数乘以每条线的位速率）。
- **RTX 4090 GDDR6X 与 PCIe 4.0 $\times 16$ 对比：** 内存用 $384\text{ 条连线} \times 21\text{ Gb/s} \approx 1.0\text{ TB/s}$；PCIe 每个方向用 $16\text{ 条通道} \times 16\text{ Gb/s} = 32\text{ GB/s}$——每线速度相近，但连线数**少了 $24\times$**。
- **距离决定连线数：** 每远离硅片一步（HBM 中介层 $\to$ PCB 走线 $\to$ PCIe 插槽/线缆），连线密度和带宽就大约减少 $10\times$。
:::
:::
:::

::: {.slide title="延迟阶梯：从寄存器周期到 Python"}
[访问延迟]{.kicker}

::: {.cols .vc}
::: {.col .fig}
![](../img/mdl-perf-latency-ladder.svg){height=450px}
:::

::: {.col}
- **带宽与延迟：** 带宽决定稳态流量；延迟 $\alpha$ 是第一个字节到达前的等待时间。
- **片上与片外：** 寄存器/SRAM 读取只需纳秒（$10\text{--}30\text{ ns}$）；片外 GPU DRAM 则需 $\sim 250\text{ ns}$。
- **Python 派发（$10\text{--}100\,\mu\text{s}$）：** 从 Python 启动一次急切执行算子比一次 DRAM 读取慢 $40\text{--}400\times$——足够 RTX 4090 流式搬运 $10\text{ MB}$ 数据。
:::
:::
:::

::: {.slide title="顺序流式读取与随机的 32 字节扇区读取"}
[访问模式]{.kicker}

GPU DRAM 只有在连续、合并的地址上才能达到标称带宽 $\beta$。下面，我们分别用恒等排列与随机排列对 $1\text{ GiB}$ 的 `float32` 数组 `x[idx]` 做 gather：

@!hardware-bandwidth-and-latency

::: {.d2l-note .warn}
**为什么随机 gather 慢 $8\text{--}10\times$：** 内存事务以 **32 字节扇区** 为单位取数（每次随机的 4 字节读取浪费 $32\text{ B}$ 中的 $28$ 字节），且随机地址反复缺失已打开的 **KB 量级 DRAM 行**和地址转换缓存。
:::
:::

::: {.slide title="分块传输与半峰值带宽尺寸 n_1/2"}
[Hockney 传输模型]{.kicker}

::: {.cols .vc}
::: {.col}
$$t(n) \;=\; \alpha + \frac{n}{\beta}, \qquad \beta_{\textrm{eff}}(n) \;=\; \frac{\beta}{1 + \alpha\beta / n}$$

- **半性能尺寸（$n_{1/2} = \alpha\beta$）：** 传输时间 $n/\beta$ 等于启动延迟 $\alpha$ 时的负载大小，此时达到 $\frac{1}{2}\beta$。
- **NVMe 磁盘混洗（$\alpha \approx 70\,\mu\text{s}$，$\beta = 14\text{ GB/s}$）：** $n_{1/2} \approx \mathbf{1\text{ MB}}$；随机的 $4\text{ KB}$ 读取浪费 $>99\%$ 的驱动器带宽，因此数据集必须以 MB 量级的分片存储。
:::

::: {.col .fig}
@fig:ch13-perf-hockney-transfer
:::
:::
:::

::: {.slide title="海岸线瓶颈：计算是面积，I/O 是边缘"}
[硅片几何]{.kicker}

::: {.cols .vc}
::: {.col .fig}
![](../img/mdl-perf-shoreline.svg){height=420px}
:::

::: {.col}
- **面积与周长扩展：** 逻辑晶体管填满裸片内部（$O(L^2)$），而片外 I/O 焊点沿裸片周长即*海岸线*分布（$O(L)$）。
- **硅中介层上的 HBM：** 在 GPU 旁垂直堆叠 DRAM 裸片，经数千条微米级中介层连线，使 B200 达到 $8\text{ TB/s}$（而 CPU DDR5 通道只有 $\sim 0.5\text{ TB/s}$）。
- **多裸片封装：** 将两块光罩极限裸片（每块约 $858\text{ mm}^2$）封装在一起，使海岸线翻倍，得以容纳八个 HBM 堆栈。
:::
:::
:::

::: {.slide title="世代扩展：算力增速超过带宽"}
[硬件趋势]{.kicker}

::: {.cols .vc}
::: {.col}
- **不成比例的扩展（2017–2024）：** 从 V100 $\to$ A100 $\to$ H100 $\to$ B200，16 位 Tensor Core 峰值 $P$ 增长 $18\times$，而 HBM 带宽 $\beta$ 增长 $8.9\times$。
- **翻倍的脊点（$I^* = P/\beta$）：** 打满算力的强度阈值从 $139\text{ FLOP/B}$（V100）升至 $281\text{--}295\text{ FLOP/B}$（B200/H100）。
- **系统层面的后果：** 一个 $I = 200\text{ FLOP/B}$ 的运算在 V100 上是计算受限的，在 H100 和 B200 上则是**带宽受限**。
:::

::: {.col .fig .big}
@fig:ch13-perf-generational-ridge
:::
:::
:::

::: {.slide title="搬运字节与算术的能耗对比"}
[功耗与能量]{.kicker}

::: {.cols .vc}
::: {.col .fig}
![](../img/mdl-perf-energy-ladder.svg){height=380px}
:::

::: {.col}
- **片外内存主导功耗：** 在 $45\text{ nm}$ CMOS 中（Horowitz, 2014），一次 `fp32` 乘法耗能 $3.7\text{ pJ}$，而从片外 DRAM 读取 $64\text{ 位}$ 耗能 $1.3\text{--}2.6\text{ nJ}$——约相当于 **500 次 `fp32` 乘法**。
- **片上 SRAM 便宜 $20\text{--}100\times$**（$10\text{--}100\text{ pJ}$）。
- **功耗限制带宽：** 每一种节省内存流量的技术（算子融合、更窄格式、片上分块）之所以省瓦特，与其省毫秒的物理原因完全相同。
:::
:::
:::

::: {.slide title="流式多处理器与延迟隐藏"}
[GPU 执行模型]{.kicker}

::: {.cols .vc}
::: {.col}
$$\textrm{Bytes in flight} \;=\; \beta \times \textrm{latency} \;\approx\; 250\textrm{ KB}$$

- **零开销线程束切换：** $128$ 个 SM 各自以 32 线程的**线程束**执行线程，只要有线程束在 $250\text{ ns}$ 的 DRAM 加载上停顿，就每个周期切换驻留线程束。
- **Little 定律的占用率下限：** 维持 $1.0\text{ TB/s}$ 需要 $\ge 250\text{ KB}$ 在途（每 SM 约 $16$ 个活跃线程束发射 4 字节加载）；过小的网格无法隐藏 DRAM 延迟。
:::

::: {.col .fig}
@fig:ch13-perf-sm-latency-hiding
:::
:::
:::

::: {.slide title="从 SM、频率与 Tensor Core 推导峰值 FLOP/s"}
[张量核心（Tensor Core）]{.kicker}

::: {.cols .vc}
::: {.col}
$$P_{\textrm{fp32}} \;=\; 128 \times 128 \times 2 \times 2.52\textrm{ GHz} \;\approx\; 82.6\textrm{ TFLOP/s}$$

- **脉动式矩阵块乘法器：** Tensor Core 在单条指令内跨矩阵块摊销取指和寄存器访问，并采用 `fp32` 累加。
- **吞吐量随精度扩展：** `tf32` 达到 $82.6\text{ TFLOP/s}$（$1\times$），`bf16`/`fp16` 翻倍至 $165.2\text{ TFLOP/s}$（$2\times$），`fp8` 翻两番至 $330.4\text{ TFLOP/s}$（$4\times$）。
:::

::: {.col .fig}
@fig:ch13-perf-tensor-core-math
:::
:::
:::

::: {.slide title="浮点格式：指数量程与精度"}
[数值格式]{.kicker}

![](../img/mdl-perf-float-formats.svg){height=320px}

- **为什么训练改用 `bfloat16` 而弃 `float16`：** `fp32`、`tf32` 与 `bf16` 共享 **8 位指数**（动态范围 $\sim 10^{\pm 38}$），因此 `bf16` 无需损失缩放。
- **双重的屋顶线收益：** 位宽每往下一级（`tf32` 除外，它在 DRAM 中仍以 32 位 `fp32` 存储）既**将搬运的内存字节减半**，又**使 Tensor Core $P$ 翻倍**。8 位以下的格式（`fp8`、`fp4`）需要按张量或按分块（16–32 元素）的微缩放。
:::

::: {.slide title="数据中心与消费级 GPU 规格对比"}
[加速器对比]{.kicker}

将两块旗舰数据中心 GPU 与两张消费级卡对比，可以看出消费级卡在容量、带宽和多 GPU 互连上做了哪些取舍：

| 规格 | H100 SXM | B200 | RTX 4090（本机） | RTX 5090 |
| :--- | :---: | :---: | :---: | :---: |
| **内存容量（$C$）** | $80\text{ GB HBM3}$ | $180\text{ GB HBM3e}$ | $24\text{ GB GDDR6X}$ | $32\text{ GB GDDR7}$ |
| **内存带宽（$\beta$）** | $3.35\text{ TB/s}$ | $8.0\text{ TB/s}$ | $1.01\text{ TB/s}$ | $1.79\text{ TB/s}$ |
| **`bfloat16` Tensor Core（$P$）** | $989\text{ TFLOP/s}$ | $2{,}250\text{ TFLOP/s}$ | $165.2\text{ TFLOP/s}$ | $209.5\text{ TFLOP/s}$ |
| **`fp8` / `fp4` Tensor Core** | $1{,}979$ / — | $4{,}500$ / $9{,}000$ | $330.4$ / — | $419$ / $1{,}676$ |
| **脊点（$I^*$，`bf16`）** | $295\text{ FLOP/B}$ | $281\text{ FLOP/B}$ | $164\text{ FLOP/B}$ | $117\text{ FLOP/B}$ |
| **GPU 间链路（单向）** | NVLink 4（$450\text{ GB/s}$） | NVLink 5（$900\text{ GB/s}$） | PCIe 4.0（$\le 32\text{ GB/s}$） | PCIe 5.0（$\le 64\text{ GB/s}$） |
:::

::: {.slide title="主机到设备传输：可分页与 pinned 内存"}
[主机数据通路]{.kicker}

只有当源缓冲区位于页锁定（**pinned**）主机内存时，GPU 的 DMA 拷贝引擎才能在 SM 执行的同时经 PCIe 流式传输小批量：

@!hardware-the-cpu-s-role

- **为什么可分页内存更慢：** 操作系统随时可以换出可分页页框，迫使驱动在 DMA 开始前先在 CPU 上把可分页数组拷贝到私有的 pinned 暂存缓冲区。
- **系统准则：** 小数据集常驻 GPU DRAM；对流式数据集，在 pinned 内存（`pin_memory=True` / `'pinned_host'`）中分配主机端小批量，并异步拷贝（`non_blocking=True`）。
:::

::: {.slide title="GPU 间链路：NVLink 网络与经主机中转的 PCIe"}
[多 GPU 拓扑]{.kicker}

::: {.cols .vc}
::: {.col .fig}
![](../img/mdl-perf-pcie-topology.svg){height=390px}
:::

::: {.col}
- **没有 NVLink，也没有 PCIe 点对点（P2P）：** 如 `nvidia-smi topo` 所示，本机上 GPU 之间交换的每个字节都要上行一条 PCIe 4.0 $\times 16$ 链路、穿过主机 DRAM、再下行另一条（$\le 23\text{ GB/s}$，比 NVLink 5 的 $900\text{ GB/s}$ 慢近 **$40\times$**）。
- **对本机 1B GPT 的影响（$4\text{ GB}$ `fp32` 梯度）：** 一次梯度传输经主机中转的 PCIe 需 $\ge 0.17\text{ s}$，而经 NVLink 5 只需 $< 5\text{ ms}$。
:::
:::
:::

::: {.slide title="屋顶线上的 LLM 推断：预填充与解码"}
[工作负载分析]{.kicker}

对于以 `bfloat16`（$2N$ 字节）存储的 $N$ 参数模型，自回归语言模型的服务分为两个截然不同的屋顶线状态：

$$\textrm{Prefill ($n$ prompt tokens): } I \approx n \;\textrm{(compute-bound)}, \qquad \textrm{Decode ($1$ token): } I \approx 1 \;\textrm{(bandwidth-bound)}$$

- **单流解码上界：** 由于生成一个词元要在 $I \approx 1 \ll I^*$ 的强度下读取全部 $2N$ 字节权重外加 KV 缓存，词元生成速度严格由内存带宽 $\beta$ 决定：
  $$\textrm{tokens/s} \;\lesssim\; \frac{\beta}{\textrm{bytes moved per token}} \;=\; \frac{\beta}{2N + \textrm{KV bytes}}$$
- **RTX 4090 上的 1B GPT（$\beta \approx 0.9\text{ TB/s}$，$2N = 2\text{ GB}$）：** 在短上下文长度下，$\textrm{tokens/s} \lesssim \frac{900\text{ GB/s}}{2\text{ GB}} \approx \mathbf{450\text{ tokens/s}}$。
:::

::: {.slide title="20 ms 内存扫过时间与批量解码"}
[容量与扫过时间]{.kicker}

::: {.cols .vc}
::: {.col}
- **普遍的 $\sim 20\text{ ms}$ 扫过不变量（$C/\beta$）：** 把一块 GPU 的 DRAM 完整读一遍，在 RTX 4090、RTX 5090、H100 和 B200 上都需 $18\text{--}24\text{ ms}$。
- **单卡单流上限：** 任何权重填满其卡片的模型，单序列解码速率都是 $\beta/C \approx \mathbf{42\text{--}56\text{ tokens/s}}$。
- **批量解码（$B$ 条流）：** 将每次权重读取摊到 $B$ 个词元上（$I \approx B$），使总吞吐量线性增长，直到 $B \approx I^*$。
:::

::: {.col .fig .big}
@fig:ch13-perf-sweep-time-invariant
:::
:::
:::

::: {.slide title="概念检验：硬件带宽、格式与解码"}
[检验你的理解]{.kicker}

在 RTX 4090（$\beta_{\textrm{achieved}} \approx 0.9\text{ TB/s}$，`bf16` 峰值 $P = 165\text{ TFLOP/s}$，`fp8` 峰值 $330\text{ TFLOP/s}$，脊点 $I^* = 164\text{ FLOP/byte}$）上完成以下硬件估算：

1. 我们把 (a) $I = 0.25\text{ FLOP/B}$ 的逐元素核函数和 (b) $I = 1{,}000\text{ FLOP/B}$ 的大型矩阵乘法从 `bfloat16` 切换到 `fp8`。各自能获得多少加速，为什么都得不到 $4\times$？
2. 一个 8B 参数的 `bfloat16` 模型（$16\text{ GB}$ 权重，忽略 KV 缓存）运行在 RTX 4090 上。**1 条流**（$B = 1$）和 **64 条并发流**（$B = 64$）时的最大词元吞吐量各是多少？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **(a) 快 $2\times$**（带宽受限：搬运字节减半）；**(b) 快 $2\times$**（计算受限：Tensor Core $P$ 从 $165$ 翻倍至 $330\text{ TFLOP/s}$）。两者都得不到 $4\times$，因为同一时刻只有一道屋顶起约束作用。
2. **单流（$B = 1$）：** 以 $0.9\text{ TB/s}$ 流式读取 $16\text{ GB}$ 需 $17.8\text{ ms/step}$ $\to$ **$\approx 56\text{ tokens/s}$**。**批量 $B = 64$：** 仍是带宽受限（$I \approx 64 < 164$），每步仍需 $\sim 17.8\text{ ms}$ $\to$ 总计 **$64 \times 56 \approx 3{,}600\text{ tokens/s}$**。
:::
:::

::: {.slide title="小结：硬件规律与特征量级"}
[要点回顾]{.kicker}

| 硬件原理/指标 | 规律/公式 | RTX 4090 / 工作站 | 实际系统后果 |
| :--- | :--- | :--- | :--- |
| **连线带宽定律** | $\beta = \textrm{wires} \times \textrm{rate/wire}$ | $1.0\text{ TB/s}$ DRAM 对 $23\text{ GB/s}$ PCIe | 每离开芯片一跳，连线数和带宽就减少约 $\sim 10\text{--}40\times$ |
| **海岸线与能耗** | 计算 $\propto L^2$，I/O $\propto L$ | $1\text{ 次 DRAM 读取} \approx 500\text{ FLOPs}$ | 脊点（$117\text{--}295\text{ FLOP/B}$）随世代上升 |
| **扇区与行访问** | $t(n) = \alpha + n/\beta$，32 B 扇区 | 随机 gather 慢 $\sim 10\times$ | 合并内存读取；磁盘数据按 $\ge 1\text{ MB}$ 分块混洗 |
| **Little 定律（SM）** | $\textrm{In-flight} = \beta \times \textrm{latency}$ | $\approx 250\text{ KB}$（$128$ 个 SM） | 核函数必须暴露足够的线程束来隐藏 $250\text{ ns}$ 的 DRAM 延迟 |
| **精度收窄** | $\textrm{Bytes} \div 2$，Tensor Core $P \times 2$ | `tf32` $83\text{ TF/s} \to$ `bf16` $165\text{ TF/s}$ | 同时加速带宽受限与计算受限的核函数 |
| **解码与扫过时间** | $\textrm{tok/s} \lesssim \beta / (2N + \textrm{KV})$ | $C/\beta \approx 24\text{ ms}$（$\sim 42\text{ tok/s}$ 单流） | 单流解码是内存受限的；批量使 $I \approx B$ 提升 |
:::
