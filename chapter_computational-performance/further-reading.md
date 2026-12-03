# 延伸阅读
:label:`sec_performance-further-reading`

本章各节为每个思想各讲授一个代表：一条屋顶线对应一种内存带宽，
一块 GPU 及其互联，每个框架一种编译器，单卡上节省内存的三种
方法，一种集合通信算法，一种在 GPU 之间划分模型状态的方法，
以及一台机器上被加速的 Transformer。有两本开放获取的书是整章
的天然伴侣：[How to Scale Your Model](https://jax-ml.github.io/scaling-book/)
（Austin 等，2025）推演了 TPU 与 GPU 的屋顶线、
分片记法与
集合通信开销，[The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)
（Hugging Face，2025）则以实测数据综述了内存预算、数据并行、
ZeRO 与多节点并行。如需快速
了解 :numref:`sec_perf_model` 的三种区制，可参阅 Horace He
的文章 :cite:`He.2022`。

## 度量与建模

### 更精细的性能模型

:numref:`sec_perf_model` 的屋顶线
:cite:`Williams.Waterman.Patterson.2009` 在两个
方向上都会出偏差。一些 kernel 会跑到带宽屋顶线之上，因为能放进
72 MB L2 缓存或共享内存的张量到达速度快于 $\beta$。缓存感知的屋顶线
:cite:`Ilic.Pratas.Sousa.2014` 为内存层级的每一层各画一条带宽屋顶线，
:citet:`Yang.Wang.Farrell.ea.2020` 则从硬件计数器读取深度学习 kernel
的每层字节数。另一些 kernel 停留在屋顶线之下，因为它们在途的
字节数太少（Little 定律，:numref:`subsec_hw-gpu`）。
:citet:`Volkov.2016` 指出，单个线程内的独立指令可以
替代额外的 warp，而早期 GPU 性能模型因误用 Little 定律，对吞吐量的
预测误差高达 1.7 倍。

### 设备计时器与系统分析器

`d2l.Benchmark`（:numref:`sec_perf_model`）在读时钟前
会清空队列，这会拖慢
真实的训练循环。CUDA 事件（`torch.cuda.Event`）在 GPU 的流上取时间戳
而无需清空队列，不过其时间间隔包含了 GPU 等待主机的时间间隙。
:numref:`subsec_perf-profiler` 的分析器为单个进程区分忙碌与空闲时间，
并导出 Perfetto 轨迹。NVIDIA 的 Nsight Systems
把所有进程的 OS 线程、内存拷贝和 NCCL 调用放到同一条时间线上，而
Nsight Compute 则对照两条屋顶线度量单个 kernel。

### 输入流水线

在图像或音频上训练的读者，往往先遇到饥饿的数据加载器，然后才会
遇到 Python 开销：CPU 在解码和增广下一个小批量时，
GPU 在等待。
当主机空闲核数少于 GPU 的所需时（:numref:`subsec_hw-cpu`），解码可以移到
GPU 上（例如通过 NVIDIA DALI）。:citet:`Mohan.Phanishayee.Raniwala.ea.2021`
分析了多个训练作业中的数据停顿，并通过训练感知的缓存与
超参数扫描间的共享预处理消除了大部分停顿时间。

### 利用率与达到目标损失的时间

案例研究结尾的 kernel 分解（:numref:`subsec_ft-account`）由
:citet:`Ivanov.Dryden.Ben-Nun.ea.2021` 针对 BERT 完成，他们把矩阵乘之间的
带宽受限 kernel 融合起来，将一个编码器层加速了 $1.3\times$。
案例研究的 `MFU` 列是大型训练运行报告的标准指标
:cite:`chowdhery2022palm`。*硬件 FLOPs 利用率*（HFU）还会计入
重算的 FLOPs，因此在激活检查点机制下它会超过 MFU
:cite:`Korthikanti.Casper.Lym.ea.2022`；只有 MFU 才能公平地比较系统，
因为它只计入模型所需的工作。

以 token/秒计的吞吐量会奖励任何缩短一步时间的改动，哪怕这种改动
需要更多步才能收敛。modded-nanoGPT speedrun :cite:`Jordan.2024` 因此
按把 GPT 在八块 GPU 上训练到固定验证损失所需的墙钟时间来为改动
排名，将编译后的 kernel 与低精度格式同 Muon 优化器
（:numref:`sec_muon`）搭配使用。

## 硬件与数值格式

### 其他加速器

屋顶线分析原封不动地适用于 :numref:`tab_gpu_specs` 之外的加速器。
AMD 的 Instinct MI355X、Google 的 TPU7x、Intel 的 Gaudi 3 与
AWS 的 Trainium2 都将堆叠 HBM 与矩阵单元配对。它们的 bf16 脊点
约从 230 FLOP/字节（Trainium2）到超过 450（Gaudi 3），是我们
RTX 4090 的 164 FLOP/字节的 $1.4\times$ 到 $3\times$，这使得融合与
窄格式更为重要。

### 统一内存

单流解码的速度不会快于内存带宽除以权重字节数
（:numref:`subsec_hw-two-workloads`），前提是权重放得下。Apple 的 M3 Ultra
在 CPU 与 GPU 之间共享多达 512 GB 内存，
带宽 819 GB/s。
8 位的 70B 模型（约 70 GB）放不进 24 GB 显卡，而在 M3 Ultra 上，带宽下界
允许大约每秒十几个 token。这类统一内存的机器以较低的计算屋顶
换取大容量，更适合单流推断而非训练。

### 块缩放格式详解

:numref:`subsec_hw-gpu` 的块缩放增加了少量比特开销。在 OCP microscaling
格式 :cite:`Rouhani.Zhao.More.ea.2023` 中，由 32 个值共享的 8 位 2 的幂
缩放每值增加 0.25 比特。NVIDIA 的 NVFP4 在 16 个值之间共享一个 fp8
缩放（每值 0.5 比特），
外加每个张量一个 fp32 缩放，
使每个块的最大值可以映射到接近 6（fp4 范围的顶端），
而不只是在一个 2 倍因子之内。无论如何，一个 4 比特的权重或激活最多耗费 4.5 比特。

## 编译器与 kernel

### 编写融合 kernel

:numref:`sec_compilation` 的编译器会融合逐元素链与归约
（PyTorch 2 见 :cite:`Ansel.Yang.He.ea.2024`），
但它们发现不了
诸如 FlashAttention 之类的分块算法改写。Triton
:cite:`Tillet.Kung.Cox.2019`（以及 JAX 的 Pallas）把张量分块作为
编程单元：作者指定分块与片上缓冲，而编译器则管理线程、
向量指令与共享内存。FlashAttention-2 :cite:`Dao.2024` 沿查询
分块并行，FlashAttention-3 :cite:`Shah.Bikshandi.Zhang.ea.2024`
在 Hopper GPU 上让数据搬运与张量核乘法及指数运算重叠，
同时增加了 fp8 支持。

### 规模化下的编译时间

编译一个小步骤（:numref:`subsec_comp-wholestep`）只需数秒，
而编译一个大模型
每个进程每种形状可能需要数分钟。区域编译对重复的块（如
Transformer 层）只编译一次供所有副本使用
（`torch.compiler.nested_compile_region`），持久缓存则跨进程
共享编译产物（`torch.compiler.save_cache_artifacts`、`jax_compilation_cache_dir`）。
自动调优（PyTorch 中为 `mode='max-autotune'`；XLA 内置）在编译时对
多种矩阵乘分块进行基准测试，用更长的初始编译换取更快的步骤
（:numref:`subsec_comp-wholestep`）。

### 训练中的 kernel 重放

录制的 CUDA 图固定了形状与内存地址
（:numref:`subsec_comp-overhead`）。`mode='reduce-overhead'` 背后的
CUDA graph trees 在共享内存池中按形状各录制一次前向与反向传播。
跨步骤保留的张量（如记录日志的损失）
在下一次重放时会被覆写，
除非先克隆；当运行时无法自动检测步骤边界时，
`torch.compiler.cudagraph_mark_step_begin` 会显式标记。

### 导出与早期的计算图设计

捕获的图还可以在 Python 之外运行：`torch.export` 严格无图断点地捕获
完整计算图，经 JIT 编译的 JAX 函数则降级为 StableHLO，用于在
移动端、Web 和服务运行时上部署。Theano
:cite:`Bergstra.Breuleux.Bastien.ea.2010` 与 TensorFlow 1
:cite:`Abadi.Barham.Chen.ea.2016` 等早期框架要求用户显式构造静态符号图；
追踪编译器则从普通的命令式（eager）代码中恢复同样的整程序图
:cite:`Frostig.Johnson.Leary.2018`。

## 内存

### 更小的优化器状态

Adam 的两个矩估计占 :numref:`subsec_mp-anatomy` 中每参数
16 字节里的 8 字节。
8 位 Adam :cite:`Dettmers.Lewis.Shleifer.ea.2022` 不是把它们在 GPU 间分片
（:numref:`sec_sharding`），而是逐块量化这两个矩，压到每参数 2 字节而不
损失精度；Adafactor :cite:`Shazeer.Stern.2018` 则省略第一个矩，并把第二
个矩分解为行和与列和。

### 卸载到主机内存与磁盘

主存 DRAM 比 GPU 显存大一个数量级且更便宜。
ZeRO-Offload :cite:`Ren.Rajbhandari.Aminabadi.ea.2021` 把 fp32 主权重与
Adam 矩保存在主存中，并在 CPU 上运行优化器更新，GPU 上只留
16 位权重与梯度；ZeRO-Infinity :cite:`Rajbhandari.Ruwase.Rasley.ea.2021`
则将卸载扩展到 NVMe 驱动器。

### 选择重算什么

只存储块输入（:numref:`subsec_mp-checkpointing`、
:cite:`Chen.Xu.Zhang.ea.2016`）是权衡曲线上的一点。二项式检查点
:cite:`Griewank.Walther.2008` 在链中固定数量的存储状态下
最小化重计算，
Checkmate :cite:`Jain.Jain.Nrusimha.ea.2020` 则通过整数线性规划
求解一般计算图。现代编译器也会自动应用选择性重计算（PyTorch 中为
AOTAutograd 的最小割划分器），或通过显式策略实现（JAX 的
`jax.checkpoint_policies`）。

### 碎片与预分配

当张量形状在各步骤间变化时，PyTorch 的缓存分配器可能把空闲内存
分割成不连续的碎片（“已预留但未分配”）；设置
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 允许段原地增长。
JAX 中默认分配器在启动时预分配 75% 的 GPU 显存
（`XLA_PYTHON_CLIENT_PREALLOCATE=false` 可禁用预分配，
`XLA_PYTHON_CLIENT_ALLOCATOR=vmm` 则使用 CUDA 虚拟内存管理）。

## 通信与规模化

### 环形之外的集合通信算法

环形 allreduce（:numref:`subsec_mg-ring`）最小化了移动的总字节数，但
需要 $2(k-1)$ 个串行跳步。树形算法的跳步数随 $\log_2 k$ 增长，
NCCL
将两棵互补的二叉树配对，使每个设备在其中一棵中是叶节点，
在另一棵中是内部节点。当 $k$ 是 2 的幂时，递归的折半与倍增能以 $2\log_2 k$ 步
达到环形的字节量 :cite:`Thakur.Rabenseifner.Gropp.2005`。

### 参数服务器与异步更新

在集合通信库成为标准之前，分布式训练在参数服务器上
聚合梯度
:cite:`Dean.Corrado.Monga.ea.2012,Li.Andersen.Park.ea.2014`，支持异步更新
与局部 SGD :cite:`Stich.2019`。由于过期的梯度会改变优化动力学，同步的
allreduce/ZeRO（:cite:`Li.Zhao.Varma.ea.2020,Rajbhandari.Rasley.Ruwase.ea.2020`）
如今已是稠密模型的标准做法，而参数服务器在超大规模
稀疏推荐表（:numref:`chap_recsys`）中仍然常见。

### 并行接口与超越单机

PyTorch 通过可组合的 API 暴露每种并行策略
（`DistributedDataParallel`、`fully_shard`、`torch.distributed.tensor.parallel`、
`torch.distributed.pipelining`），它们作用于设备网格上；而 JAX 则通过命名网格
上的数组放置声明式地表达所有这些策略，并经 GSPMD
/ Shardy 编译 :cite:`Xu.Lee.Chen.ea.2021`。多节点张量、流水线与专家
并行
[(:numref:`chap_lm_parallelism`)]{.content-visible when-profile="staging"} :cite:`shoeybi2019megatron,Narayanan.Shoeybi.Casper.ea.2021,Lepikhin.Lee.Xu.ea.2021`、fp8 训练
[(:numref:`sec_lm_low_precision`)]{.content-visible when-profile="staging"}
:cite:`Micikevicius.Stosic.Burgess.ea.2022,Liu.Feng.Xue.ea.2024`、连续批处理与 PagedAttention
[(:numref:`chap_lm_serving`)]{.content-visible when-profile="staging"}
:cite:`Yu.Jeong.Kim.ea.2022,Kwon.Li.Zhuang.ea.2023`，以及权重量化
[(:numref:`chap_lm_compression`)]{.content-visible when-profile="staging"} 则是 [语言模型部分的主题，
正在编写中]{.content-hidden when-profile="staging"}[语言模型部分所探讨的内容]{.content-visible when-profile="staging"}。

[Discussions](https://d2l.discourse.group/t/36854)
