# 计算性能
:label:`chap_performance`

到目前为止，我们训练每一个模型的方式都是：写下网络、启动训练循环，
然后等待，把每一步的时间和内存当作既定事实。当一次训练
要花上好几天、模型装不进一张显卡，或者多加一块 GPU
反而让训练变慢时，这种做法就失效了。以 :numref:`sec_gpt` 中的
GPT 为例，把它的宽度加倍，让 GPU 有更多的活干。用一次训练步的
运算量除以 GPU 的峰值速率，得到这一步可能达到的最短时间，
然而实测的一步却要花上好几倍的时间。
剩下的时间都去哪儿了？

计算机体系结构研究者早在深度学习之前就遇到过这个问题。到 20 世纪
90 年代，处理器的速度已远远超过内存，以至于许多程序的
大部分时间都花在等待数据上。2009 年，Williams、Waterman 和
Patterson 在 *屋顶线*（roofline）模型
:cite:`Williams.Waterman.Patterson.2009` 中总结了这一后果：
程序的运行速度既不会快于其运算单元所允许的上限，也不会快于
内存交付其所需字节的速度。由 Python 驱动的 GPU 还会增加
第三个限制，即发起每个操作的主机开销。三者中哪一个
在拖慢这一步，决定了哪种改动能加速它。这一视角解释了
前几章中的诸多选择，例如大的小批量与 16 位数
（:numref:`sec_numerics`），并给出了一套方法：数出一步的运算量与
字节数，预测其耗时，进行测量，并解释二者之间的差异。

一切的基础是 :numref:`sec_perf_model`，它引入了*算术强度*
（arithmetic intensity，即一个操作每移动一字节所执行的 FLOPs）并让
这套方法落地。硬件一节（:numref:`sec_hardware`）解释峰值算力与
带宽从何而来。编译（:numref:`sec_compilation`）与
:numref:`sec_memory_precision` 中的内存技术是大多数从业者每天使用的
单 GPU 工具。随后三节加入多 GPU：从第一性原理出发的数据并行
（:numref:`sec_multi_gpu`）及其实践（:numref:`sec_multi_gpu_concise`），
再进而把权重、梯度和优化器状态分片到多张卡上
（:numref:`sec_sharding`），从而能够训练比任何单张 GPU
都大的模型。最后，案例研究（:numref:`sec_fast_transformer`）
回到上面的 GPT，在单卡与四卡上以毫秒为单位解释它
一步的耗时。

我们假设你会为 GPU 代码计时并读懂它的峰值内存
（:numref:`sec_use_gpu`），了解 bf16 与 tf32
（:numref:`sec_numerics`），并且已经见过那个 GPT 及其键值缓存
（:numref:`sec_gpt`、:numref:`sec_kv-cache`）。所有测量均来自一台装有四张
RTX 4090、PyTorch 2.11 和 JAX 0.12 的主机。在你的机器上，耗时
会不同；但 FLOPs 与字节数的计数不会变，
把它们变成预测的方法也不会变。

```toc
:maxdepth: 2

performance-model
hardware
compilation
memory-precision
multiple-gpus
multi-gpu-practice
sharding
fast-transformer
further-reading
```

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §13]{.kicker}

计算性能：屋顶线模型、硬件、编译器与多 GPU 扩展<br>**算术强度 · 屋顶线与派发边界 · 内存与精度 · 融合与 CUDA 图 · 集合通信与 FSDP**
:::
:::

::: {.slide title="四个瓶颈决定训练时间与容量"}
[核心问题]{.kicker}

::: {.cols .vc}
::: {.col}
- **算力（$P$）与带宽（$\beta$）：** 大的 $8192^2$ `bf16` GEMM 在约 $165\text{ TFLOP/s}$ 处打满 Tensor Core，而逐元素加法（$I = 0.25$）则卡在 $0.25\text{ TFLOP/s}$。
- **主机派发（$h$）：** 从 Python 发起 eager kernel 每个操作要花费 $10\text{--}100\,\mu\text{s}$，让 GPU 在微秒级的调用之间闲置。
- **内存容量（$C$）：** 一个 1B 的 GPT 使用 `fp32` Adam 时，尚未存储任何一个词元的激活，就已占用 $24\text{ GiB}$ 显卡中的 $16N \approx 15.1\text{ GiB}$。
:::

::: {.col .fig .big}
@fig:ch13-perf-four-bottlenecks
:::
:::
:::

::: {.slide title="三地板时间模型与屋顶线脊点"}
[统一分析模型]{.kicker}

::: {.cols .vc}
::: {.col}
$$t \;\gtrsim\; \max\!\left(h,\; \frac{\textrm{FLOPs}}{P},\; \frac{\textrm{bytes}}{\beta}\right)$$

- **算术强度（$I = \textrm{FLOPs}/\textrm{bytes}$）：** 统计在片外 DRAM 与片上寄存器/SRAM 之间每移动一字节所执行的运算数。
- **脊点（$I^* = P/\beta$）：** 带宽屋顶 $I\beta$ 与算力屋顶 $P$ 的交点（RTX 4090 的 `bf16` 下 $I^* \approx 164\text{ FLOP/B}$；H100 上 $\sim 295$）。
- **多 GPU 扩展：** 跨 $k$ 块 GPU 分配会引入集合通信延迟与传输时间 $\alpha + \frac{2(k-1)}{k}S\beta_{\textrm{link}}$。
:::

::: {.col .fig}
@fig:ch13-perf-three-floors
:::
:::
:::

::: {.slide title="五个硬件常数刻画我们的基准主机" only="pytorch"}
[基准机器]{.kicker}

::: {.cols .vc}
::: {.col}
- **算力与带宽（$P, \beta, I^*$）：** 四张 $24\text{ GiB}$ 的 RTX 4090 提供 $P = 165.2\text{ TFLOP/s}$（`bf16`）与 $\beta = 1.01\text{ TB/s}$ 的 DRAM 带宽（$I^* \approx 164\text{ FLOP/B}$）。
- **主机启动（$h$）：** 单操作派发耗时 $\sim 13\,\mu\text{s}$。
- **GPU 间链路（$\beta_{\textrm{link}}$）：** 经主机中转的 PCIe 4.0 allreduce 以 $\sim 2.4\text{ GB/s}$ 的总线带宽运行（$0.42\text{ ns/B}$）。
:::

::: {.col .fig .big}
@fig:ch13-perf-host-constants@pytorch
:::
:::
:::

::: {.slide title="五个硬件常数刻画我们的基准主机" only="jax"}
[基准机器]{.kicker}

::: {.cols .vc}
::: {.col}
- **算力与带宽（$P, \beta, I^*$）：** 四张 $24\text{ GiB}$ 的 RTX 4090 提供 $P = 165.2\text{ TFLOP/s}$（`bf16`）与 $\beta = 1.01\text{ TB/s}$ 的 DRAM 带宽（$I^* \approx 164\text{ FLOP/B}$）。
- **主机启动（$h$）：** 未做 JIT 的单操作派发耗时 $50\text{--}100\,\mu\text{s}$。
- **GPU 间链路（$\beta_{\textrm{link}}$）：** 经主机中转的 PCIe 4.0 allreduce 以 $\sim 2.4\text{ GB/s}$ 的总线带宽运行（$0.42\text{ ns/B}$）。
:::

::: {.col .fig .big}
@fig:ch13-perf-host-constants@jax
:::
:::
:::

::: {.slide title="第 §{num:chap_performance} 章的结构路线图"}
[本章结构]{.kicker}

::: {.cols .vc}
::: {.col}
- **§{sec_perf_model}–§{num:sec_hardware} 屋顶线与硬件：** 算术强度、同步计时、内存层次结构、SM、Tensor Core，以及 $20\text{ ms}$ 的扫描不变量。
- **§{sec_compilation}–§{num:sec_memory_precision} 编译器与内存：** 符号式追踪、算子融合（$9\times$）、CUDA 图、$16N$ Adam 状态、`bf16`、重算与累加。
- **§{sec_multi_gpu}–§{num:sec_fast_transformer} 多 GPU 与案例研究：** 环形 allreduce、DDP 分桶、ZeRO/FSDP 分片，以及 $6\times$ 的 GPT 逐步加速。
:::

::: {.col .fig .big}
@fig:ch13-perf-roadmap
:::
:::
:::

::: {.slide title="如何学习本章"}
[学习指南]{.kicker}

::: {.cols}
::: {.col}
- **测量前必先预测：** 在运行任何基准测试单元之前，先写下 FLOPs、移动的字节数以及预测的下界 $\max(h, \textrm{FLOPs}/P, \textrm{bytes}/\beta)$。当测量与纸面估计不符时，差异揭示的是一次未计入的内存传输、隐藏的主机屏障，或 SM 争用。
:::

::: {.col}
- **先验证数值等价：** 一个悄然改变梯度、批量归一化统计量或因果掩码的优化是一个 bug，而不是加速。每一节都把计时基准与单步梯度检查（`allclose`）以及端到端验证损失阈值配对。
:::
:::

::: {.d2l-note}
**下一节（§{sec_perf_model} 性能模型）：** 定义算术强度、构造屋顶线下界、避免异步计时陷阱，并剖析一次完整的 MLP 训练步。
:::
:::
