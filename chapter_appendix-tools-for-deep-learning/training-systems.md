# Distributed Model Training
:label:`sec_training_systems`

:numref:`chap_performance` 的多 GPU 小节在一台机器的四块 GPU 上训练了 ResNet 和 GPT，方法是让每块 GPU 持有一份模型副本，并研究了如何在 GPU 之间拆分训练状态，从而为单个 GPU 装不下的模型腾出空间。人们为实际工作微调的模型往往还要更大。一个 70 亿参数的语言模型用 Adam 训练，在存入任何激活值之前就需要约 112 GB 来存放权重、梯度和优化器状态。这已超过 H100 的 80 GB 显存，而在单块 GPU 上从零训练这样一个模型需要数年。

我们如何把一次训练的状态和工作量分散到多个加速器（可能分布在多台机器）上，使其在更短时间内计算出相同的结果？每一种方案都是对某样东西做划分：批次、训练状态、层，或序列。每种划分都增加通信，而每增加一个 worker，就多一个可能出故障的地方。因此我们从经过实测的单设备基线出发，逐个加入能消除当前显存或吞吐瓶颈的最简单技术。我们按每种技术所消除的瓶颈对其排序，将其映射到截至 2026 年 11 月实现它们的库，并以维持数周训练不中断的实践经验收尾。

## 并行化的形式

### 扩展阶梯

下述每种技术都消除了前一种技术的某个局限，同时增加了通信量，因此我们按顺序采用它们——它们是*扩展阶梯*（*scaling ladder*）的梯级（:numref:`fig_tools_training_ladder`）。

![一条实用的扩展阶梯从单个加速器出发，依次经过复制、分片与组合并行。](../img/tools-training-ladder.svg)
:label:`fig_tools_training_ladder`

1. **单加速器**建立参照基准：损失曲线、每秒 token 数或样本数、峰值显存，以及一个可信的检查点。
1. **数据并行（DDP）**在每个 GPU 上复制模型，给每个 GPU 喂批次的不同分片，并在每次反向传播后对梯度取平均。只要模型、梯度和优化器状态能放进单个设备，它就是正确的选择。
1. **全分片数据并行（FSDP）**是 ZeRO 家族的第 3 阶段，它把参数、梯度和优化器状态分片到各 GPU，并只在某层被使用时才将其聚合（:numref:`subsec_mgp-fsdp`）。它把每设备的模型状态显存除以 GPU 数量，通信量约为 DDP 的 1.5 倍。
1. **张量、流水线、上下文与专家并行**分别切分单个层、若干连续层组成的阶段、序列维度，以及混合专家中的专家（:numref:`sec_moe`）。大型系统会组合其中若干种，因为没有单一维度自己就能扩展得足够远。

在 PyTorch 中，DDP 和 FSDP 需要一个启动器和一个包装器：

```bash
torchrun --standalone --nproc-per-node=4 train.py
```

在 `train.py` 内部，`DistributedDataParallel(model)` 应用 DDP，`torch.distributed.fsdp` 中的 `fully_shard(model)` 应用 FSDP。这套 API 称为 FSDP2，它把每个分片参数存为 `DTensor`，PyTorch 也推荐用它替代较旧的 `FullyShardedDataParallel` 包装器。在 JAX 中，数组在设备网格（mesh）上携带 `NamedSharding`，`jax.jit` 会编译这些布局所隐含的集合通信（:numref:`sec_multi_gpu_concise`）。

张量并行在每一层内部交换激活值，而流水线并行只在阶段边界发送激活值。在 Hugging Face 的 *Ultra-Scale Playbook*（基于多至 512 GPU 上的 4000 余次运行）中，把张量并行从一个 8-GPU 节点扩展到两个节点通常损失约 43% 的吞吐量，而以同样方式扩展流水线并行，在每步微批次较少时损失 14%。把张量并行留在节点内，让 NVLink 承载它的流量，并把通信量最大的集合操作映射到最快的链路上。

有一条恒等式在每一级都成立。优化器看到的批次大小为

$$
B_{\textrm{global}} = B_{\textrm{device}} \cdot N_{\textrm{ranks}} \cdot N_{\textrm{accumulation}},
$$
:eqlabel:`eq_global_batch`

即每设备批次乘以数据并行秩（rank）数再乘以每个优化器步累积的微批次数。因此，在不调整每设备批次大小或学习率的情况下改变 GPU 数量，就改变了优化问题本身。还有两条规则与数据有关：分布式采样器不得重复样本，评估必须用正确的分母聚合指标。违反其中任何一条，都是多 GPU 运行报告出不同准确率的常见原因。

### 训练显存

大多数任务超出单块 GPU 是因为训练状态装不下，所以第一项计算是显存预算（:numref:`fig_tools_training_memory`）。

![分片、检查点、累积与卸载各自降低不同的显存项，并引入不同的代价。](../img/tools-training-memory.svg)
:label:`fig_tools_training_memory`

峰值训练显存是参数、梯度、优化器状态、激活值、通信缓冲区和分配器开销之和。对一个以 BF16 用 Adam 训练的 70 亿参数模型，参数和梯度各占 14 GB，Adam 的两个 FP32 矩共占 56 GB。混合精度训练保留的 FP32 参数主副本再加 28 GB，总计 112 GB，即每参数 16 字节。下面的玩具模型省略了这 28 GB 主副本（把 GB 数字当作 GiB 复用时，模型状态为 $14 + 14 + 56 = 84\text{ GiB}$），并加上 18 GiB 激活值和 5 GiB 临时缓冲区（合计 $107\text{ GiB}$）。它很粗糙，但能正确排列各策略的优劣，而且不需要 GPU 就能运行：

```{.python .input #training-systems-memory-model}
terms_gib = {"parameters": 14.0, "gradients": 14.0, "optimizer": 56.0,
             "activations": 18.0, "temporary": 5.0}

def per_device_gib(world_size=1, shard_state=False, ckpt_activations=False):
    divisor = world_size if shard_state else 1
    state = sum(terms_gib[k] / divisor
                for k in ("parameters", "gradients", "optimizer"))
    activations = terms_gib["activations"] * (0.35 if ckpt_activations else 1)
    return state + activations + terms_gib["temporary"]

for label, cfg in [("1 GPU, plain", (1, False, False)),
                   ("8 GPU DDP + ckpt", (8, False, True)),
                   ("8 GPU FSDP + ckpt", (8, True, True))]:
    print(f"{label:>20s}: {per_device_gib(*cfg):6.1f} GiB/device")
```

朴素训练需要 107 GiB，超过了 80 GB H100 的容量。带激活检查点的 DDP 在每块 GPU 上仍需 95 GiB：它复制了 84 GiB 的状态，只有激活值变小。八块 GPU 上带检查点的 FSDP 把状态除以八，每设备只需 22 GiB。

每种标准显存技术以不同代价改变求和中的不同项。**混合精度**减少所选张量和运算使用的字节数。**梯度累积**每步运行较小的微批次，同时保持 :eqref:`eq_global_batch` 的全局批次，这降低激活值显存但不降低模型状态。**激活检查点**在反向传播期间重算所选激活值；它的显存节省和计算开销取决于保留了哪些激活值。**CPU 或 NVMe 卸载**（如 DeepSpeed 的 ZeRO-Offload）把状态移出设备显存，并在每步增加主机—设备传输。**LoRA 与 QLoRA** 训练小型低秩适配器而非全部权重，从而去掉大部分梯度和优化器状态；QLoRA 还把冻结权重以 4 比特存储，因此 7B 模型可以在单张 16 GB 卡上微调。要审慎地组合这些技术：各自合理的优化可能彼此干扰编译、重叠执行或数值行为。

## 软件库

超出单节点之外，很少有人手写这些技术。库实现它们，而库的选择主要取决于任务的规模。下面这些项目截至 2026 年 11 月仍在维护且被广泛使用；这一层变化很快，采用前请查看项目近期的发布记录。

**PyTorch 内置功能。** 除 DDP 和 FSDP2 之外，PyTorch 还有基于 `DTensor` 的张量并行与上下文并行 API，以及流水线并行 API `torch.distributed.pipelining`。其文档仍将它们标记为实验性或 alpha。下面大多数更高层的工具最终都生成对这些原语的调用。

**Hugging Face 技术栈。** `accelerate` 通过配置文件（而非改代码）选择在 DDP、FSDP2 还是 DeepSpeed 上启动同一个脚本；`transformers.Trainer` 构建其上；`peft` 实现 LoRA 和 QLoRA；`trl` 为监督微调、DPO 和 GRPO 式强化学习提供训练器。这一技术栈覆盖了单节点或小集群上的大多数微调任务。

**DeepSpeed。** ZeRO 的 1–3 阶段（依次分片优化器状态、梯度和参数）加上 CPU 与 NVMe 卸载。ZeRO 率先引入了 FSDP2 现已原生提供的分片，而 FSDP2 也能把状态卸载到 CPU 内存。当任务需要卸载到 NVMe，或另一框架构建其上时，DeepSpeed 仍是常规之选。

**Megatron Core 与 TorchTitan。** 面向大规模预训练的库。NVIDIA 的 Megatron Core 实现张量、流水线、上下文与专家并行，支持 FP8 和 FP4 训练；Megatron-LM 是其参考训练栈。TorchTitan 是 PyTorch 原生的对应物：一个紧凑的参考栈，将 FSDP2 与张量、流水线、上下文和专家并行组合，其模型定义包括 Llama 3 405B 和 DeepSeek-V3，并公布了多至 512 GPU 的实测数据。两者都适合需要同时使用多种并行形式的模型。

**微调前端。** Unsloth 起初通过融合核实现快速的单 GPU LoRA 和 QLoRA，现在也支持全量微调、GRPO 和多 GPU；其收益取决于模型、序列长度和硬件。Axolotl 从一个 YAML 文件驱动单节点或多节点的全量与参数高效微调，后端为 FSDP2 和 DeepSpeed。LLaMA-Factory 以网页界面覆盖类似范围。PyTorch 团队的 `torchtune` 已于 2025 年停止积极开发。

**JAX。** MaxText 是 TPU 与 GPU 上预训练和后训练的参考栈。Marin 用 Levanter 训练，把从原始数据到最终模型的训练运行（包括失败的实验）都记录下来，并发布代码、数据管线和日志，供他人复现。

**强化学习后训练。** veRL 将 FSDP、FSDP2 或 Megatron 训练与 vLLM 或 SGLang 组合用于生成 rollout。OpenRLHF 构建在 Ray、DeepSpeed 和 vLLM 之上。

### 按规模选工具

:按规模划分的训练工具（截至 2026 年 11 月）
:label:`tab_training_tools`

| 规模 | 典型任务 | 选择 |
|---|---|---|
| 1 GPU，≥ 8 GB | ≤ 8B 的 LoRA/QLoRA 微调 | Unsloth，或 PEFT + Trainer |
| 1 节点，2–8 GPU | 最大约 30B 的全量微调，DDP/FSDP2 | Accelerate 或 Axolotl |
| 少数几个节点 | 大型微调、小型预训练 | FSDP2 + torchrun，DeepSpeed |
| 大量节点 | 大规模预训练、MoE | Megatron Core、TorchTitan、MaxText |
| RL 后训练 | GRPO/DPO 流水线 | TRL（小规模）、veRL/OpenRLHF（大规模） |

模型规模的界限来自全量微调每参数 16 字节：八块 80 GB GPU 大约装得下 30B 参数的状态并留出激活值的空间。使用满足实测约束的最简单一行即可，因为表中越靠下的行需要越多的配置。

## 长时间运行中的容错
:label:`subsec_training_long_run`

在第十天崩溃且无法恢复的运行什么也没有产出。随着 worker 数量和任务时长的增长，硬件、网络和软件的故障成为常态，因此恢复必须像训练的其他部分一样被设计和测试。

* **完整且原子地写检查点。** 一个可恢复的检查点保存模型与优化器状态、学习率调度与步数、数据加载器位置，以及 RNG 状态。先写入临时路径、完成后再重命名，这样训练进程在写入中途崩溃不会毁掉上一个检查点；在恢复流程被测试过之前，保留不止一个检查点。分片（每秩）检查点避免聚合出超过任何单台主机内存的模型。
* **演练恢复流程。** 故意杀死任务，在新 worker 上恢复，并检查损失、步数和数据位置是否照常继续，仿佛什么都没发生。在依赖竞价实例（:numref:`sec_cloud_instances`）之前先测试恢复——这类实例的省钱之道正是每次中断后的续跑。
* **让加速器不断粮。** 把数据加载与计算分开剖析：存储读取、解码与增强、分词、主机到设备的传输。等待输入的 GPU 吞吐低下，而给数据受限的任务加 GPU 只会加剧争用而不提升速度。
* **同时监控收敛与速度。** 高 token 速率对损失毫无说明。两者都要记录，外加花费在集合通信和检查点上的时间。调试分布式故障时先在单进程上复现，再到单节点，再到多节点，且每行日志都带上秩与主机名。

这些实践使一次运行可以重启，但每次检查点和重启都要付出时间；练习将算出在给定故障率下这一成本如何决定最佳检查点间隔。

## 小结

分布式训练把批次、训练状态、层或序列划分到多个 worker 上。从经过实测的单 GPU 基线出发：模型状态装得下时用 DDP，装不下时转向 FSDP 或 ZeRO，只有当模型规模需要时才增加张量、流水线、上下文或专家并行，并把通信密集的张量并行留在 NVLink 节点内。由于峰值显存是若干不同项之和，分片、激活检查点、梯度累积、主机卸载和 LoRA 各自以可预测的通信、重算或传输时代价收缩特定的项。截至 2026 年 11 月，常见的选择是：单 GPU 上用 Unsloth 或 PEFT，单节点上用带 FSDP2 的 Accelerate 或 Axolotl，多节点预训练用 Megatron Core、TorchTitan 或 MaxText，强化学习后训练用 TRL 或 veRL。当检查点完整且原子写入、恢复流程提前演练、数据管线跟得上计算、且收敛与吞吐一并记录时，数周的运行才能可靠地完成。

## 练习

1. **全局批次大小。** 一个预训练任务使用 4,096 token 的序列和 $2^{22} \approx 4.2$ 百万 token 的全局批次，即每个优化器步 1,024 条序列。每块 GPU 每个微批次最多容纳 4 条序列。
    1. 对 $N_{\textrm{ranks}} \in \{32, 64, 128, 256\}$，在 :eqref:`eq_global_batch` 中选择 $B_{\textrm{device}}$ 和 $N_{\textrm{accumulation}}$，使全局批次保持 1,024 条序列且累积步数尽可能少。仅用数据并行训练这一全局批次时，最大的世界规模（world size）是多少？
    1. 设 4 条序列的微批次耗时 $t_{\textrm{mb}}$，每个优化器步末尾的梯度 all-reduce 耗时 $t_{\textrm{ar}}$，二者不重叠。写出每优化器步耗时和每 GPU 每秒 token 数关于 $N_{\textrm{ranks}}$ 的函数。当 $t_{\textrm{ar}} = 2t_{\textrm{mb}}$ 时，训练固定数量 token 所需时间在世界规模从 32 翻倍到 64、从 128 翻倍到 256 时分别缩小多少倍？世界规模增大时是什么限制了加速比？
    1. 一位同事把任务从 64 块 GPU 移到 128 块，并保持 $B_{\textrm{device}}$ 和 $N_{\textrm{accumulation}}$ 不变。全局批次和固定 token 数对应的优化器步数如何变化？对于 Adam 这类自适应方法，:numref:`sec_batch_size` 让学习率随批次的平方根缩放，$\eta(b) = \sqrt{b/b_0}\,\eta_0$，其中 $\eta_0$ 在批次大小 $b_0$ 处调好。若保留更大的批次，这条规则建议用哪个学习率？以步数指定的 warmup 又会发生什么？
   :exlabel:`ex_training-systems-global-batch`

1. [code] **补齐式评估分片。** 一个 10,001 个样本的评估集在 8 个秩上评估，秩 $r$ 遍历 `DistributedSampler(dataset, num_replicas=8, rank=r, shuffle=False)`。由于 `num_replicas` 和 `rank` 是显式传入的，单个进程无需启动进程组就能构造所有秩的采样器。
    1. 对 `dataset = list(range(10001))` 收集全部 8 个采样器的索引。索引总共有多少个？哪些样本出现了两次？重复样本最多能把测得的准确率移动多少个百分点？
    1. 用 `drop_last=True` 重做。哪些样本永远不会被评估？
    1. 写一个精确的评估：各秩不补齐地划分 10,001 个样本，每个秩统计自己的正确预测数和样本数，再用 `torch.distributed.all_reduce` 合并计数。在单进程中用随机预测模拟 8 个秩、把 all-reduce 替换为对秩求和，来测试该归约。对这种分片，为什么 8 个秩各自准确率的平均并不精确？
   :exlabel:`ex_training-systems-padded-evaluation`

1. [code] **恢复一致性。** 当恢复的运行计算出的参数与不中断的运行完全相同时，它才是正确的。在 CPU 上搭建一个小实验：一个带 dropout 的两层 MLP，用 Adam 和 `LambdaLR` warmup 调度，在 1,024 个 20 特征的随机样本上训练。样本来自批量大小 32、`shuffle=True` 的 `DataLoader`，其洗牌按 epoch 由自己的 `torch.Generator` 设置种子。
    1. 不间断训练 64 步。在第二次运行中，先训练 40 步并保存检查点，用不同种子重建模型、优化器、调度器和数据加载器，恢复检查点，再训练剩下的 24 步。使两次运行的最终参数逐比特相同。这个实验的哪个对象保存着 :numref:`subsec_training_long_run` 列出的每一份状态？恢复时如何在 epoch 中途续上数据加载器？
    1. 逐一省略恢复时的每一份状态，报告 64 步后的最大参数差异。哪些省略会在损失曲线上显现，哪些不会被发现？
    1. 通过只把检查点字节的前一半写入最终路径来模拟 `torch.save` 期间的崩溃，然后加载该文件。接着把每个检查点写到同目录的临时文件，再用 `os.replace` 移入原位。为什么在第二种做法下，只要训练进程在写入期间崩溃，最终路径上的检查点（无论新旧）总是完整的？断电可能使重命名先于文件内容落盘。该流程还需要哪些调用才能在断电下也安然无恙？
   :exlabel:`ex_training-systems-resume-parity`

1. **优化器卸载。** ● ZeRO-Offload
   :cite:`Ren.Rajbhandari.Aminabadi.ea.2021` 在 GPU 上保留 16 比特参数用于前向和反向传播，并把 FP32 主参数和 Adam 的两个矩保存在主机内存中，由 CPU 执行更新。每一步把 16 比特梯度送往主机，再把更新后的 16 比特参数送回。论文使用 FP16，其大小与 BF16 相同。考虑单块 GPU 上的一个 7B 模型，可维持 400 TFLOP/s，经 PCIe 双向各 50 GB/s 连接到内存带宽 200 GB/s 的主机。
    1. 计算先后进行的两次传输各占每步多少时间。
    1. CPU 上的更新受内存流量限制。统计这种布局下一次 Adam 更新对每个参数读写多少字节，并估计更新耗时。
    1. 一个前向加反向传播对 $N$ 参数的模型约需每 token $6N$ FLOPs（:numref:`sec_scaling-laws`）。在没有任何重叠时，一步必须包含多少 token，才能使传输和更新占步时间不到 20%？
    1. ZeRO-Offload 的延迟一步参数更新在 CPU 上用第 $k$ 步的梯度计算更新，同时 GPU 用第 $k - 1$ 步梯度产生的参数运行第 $k + 1$ 步的前向和反向传播。在什么条件下更新不占用时间？这一延迟改变了优化的什么？
   :exlabel:`ex_training-systems-optimizer-offload`

1. **在更少 worker 上恢复。** ● 一个任务在 64 个秩上以 FSDP 训练，$B_{\textrm{device}} = 4$ 条序列、$N_{\textrm{accumulation}} = 4$，写分片检查点，并在失去两个节点后必须以 48 个秩恢复。
    1. 把 :numref:`subsec_training_long_run` 所列可恢复检查点的内容，分为每个秩上都相同的状态和各秩之间不同的状态。对每个每秩条目，说明秩数变化时恢复必须做什么。
    1. 证明在 48 个秩上无论怎样选择 $B_{\textrm{device}}$ 和 $N_{\textrm{accumulation}}$ 都无法复现 1,024 条序列的全局批次。比较两种补救措施——采用不同的全局批次，以及各秩之间微批次数量不等——分别说清各自改变了优化的什么，以及对损失归一化提出了什么要求。
    1. 设计一种数据顺序，使得对任意秩数，恢复的运行对 epoch 中每个剩余样本都恰好看到一次。为什么只存储每个秩在自己分片中的位置是不够的？
   :exlabel:`ex_training-systems-elastic-resume`

1. [extended] **流水线调度。** ●● 一个 $p$ 阶段的流水线以每个优化器步 $m$ 个微批次训练。一个微批次经过一个阶段的前向传播耗时 $t_f$，反向传播耗时 $t_b = 2t_f$。当前一阶段完成微批次 $j$ 的前向后，本阶段即可运行它的前向；当下一阶段完成 $j$ 的反向后，本阶段即可运行它的反向。一个阶段从其前向起直到其反向止，一直持有 $j$ 的激活值。GPipe
   :cite:`Huang.Cheng.Bapna.ea.2019` 先跑完所有前向再跑所有反向，而 :citet:`Narayanan.Shoeybi.Casper.ea.2021` 的 1F1B 调度先跑若干次 warmup 前向，然后交替一次前向、一次反向。一个调度的气泡占比是其步时减去理想时间 $m(t_f + t_b)$，再除以理想时间。
    1. 写一个模拟器：输入每个阶段上操作的顺序，在每个阶段空闲且输入就绪时立即运行各操作，返回步时，以及每个阶段同时持有的微批次激活的最大数目。
    1. 为任意 $p$ 和 $m$ 生成 GPipe 和 1F1B 的顺序，推导 1F1B 的每个阶段所需的 warmup 前向次数。对 $p \in \{2, 4, 8\}$、$m \in \{1, 4, 8, 32\}$ 运行它们。由结果推导每种调度的气泡占比和激活显存关于 $p$ 和 $m$ 的函数。
    1. 在 :citet:`Narayanan.Shoeybi.Casper.ea.2021` 的交错式划分中，每个设备持有 $v$ 个不连续的层块。于是微批次经过 $pv$ 个阶段，每个设备被访问 $v$ 次，每次代价为 $1/v$。对 $v \in \{1, 2, 4\}$ 以所有前向优先的方式模拟它。气泡占比和每步点对点传输次数如何随 $v$ 变化？
    1. 设流水线外围有度为 $d$ 的数据并行、微批次含 $b$ 条序列，练习 :exref:`ex_training-systems-global-batch` 中 1,024 条序列的全局批次给出 $m = 1024/(db)$。取 $p = 8$、$b = 1$，计算 $d = 8$、16、64 时 1F1B 的气泡占比。在固定全局批次下，是什么限制了流水线任务的数据并行度？
   :exlabel:`ex_training-systems-pipeline-schedules`

[Discussions](https://d2l.discourse.group/t/36846)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §39.6]{.kicker}

Distributed Model Training: DDP, FSDP/ZeRO, 3D Parallelism, and Fault Tolerance<br>**scaling ladder · DDP vs. FSDP2 · tensor & pipeline parallelism · global batch invariant · memory sharding · ZeRO-Offload · atomic checkpoints**
:::
:::

::: {.slide title="为什么单加速器训练会撞墙"}
[Motivation]{.kicker}

::: {.cols .vc}
::: {.col}
- **7B 单 GPU 显存之墙（$112\text{ GB}$）：** 混合精度 Adam 持有 BF16 权重（$14\text{ GB}$）、BF16 梯度（$14\text{ GB}$）、FP32 主权重（$28\text{ GB}$）和 FP32 Adam $m, v$（$56\text{ GB}$）——在任何激活值之前就已超过 $80\text{ GB}$ 的 H100。
- **四个划分轴：** 划分批次（DDP）、训练状态（FSDP/ZeRO）、层的矩阵/阶段（TP/PP），或序列/专家（CP/EP）。
- **黄金法则：** 从经过验证的单 GPU 基线出发，一次只爬一级。
:::

::: {.col .fig .big}
@fig:ch39-tools-7b-wall
:::
:::
:::

::: {.slide title="分布式扩展阶梯"}
[Progressive Scaling]{.kicker}

按通信量与工程复杂度递增的严格顺序攀登扩展阶梯：

::: {.cols .vc}
::: {.col}
1. **单加速器基线：** 验证损失收敛、tok/s 吞吐、峰值显存和检查点恢复。
2. **数据并行（DDP）：** 在每个 GPU 上复制模型，划分批次，每步用 `all_reduce` 对梯度求平均一次。只要状态装得下单块 GPU，就始终用 DDP。
3. **全分片数据并行（FSDP / ZeRO-3）：** 把参数、梯度和优化器状态分片到 $W$ 块 GPU；即时 `all_gather` 各层（$\sim 1.5\times$ DDP 流量）。
4. **组合式 3D/4D 并行（TP / PP / CP / EP）：** 当单层或激活超出设备容量时，切分单个层、层阶段、序列或专家。
:::

::: {.col .fig}
![](../img/tools-training-ladder.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="数据并行（DDP）对比 FSDP2 / NamedSharding"}
[Rungs 2 and 3]{.kicker}

::: {.cols .vc}
::: {.col}
- **第 2 级：DDP（`DistributedDataParallel`）：** 在每个 GPU 上复制全部 $16N$ 状态，用 `all_reduce` 对分桶梯度取平均（$\approx 2S$ 流量）；状态装得下时的最佳选择。
- **第 3 级：FSDP2（`fully_shard` / `DTensor` 与 JAX `NamedSharding`）：** 把参数、梯度和 Adam 矩除以 $W$（$16N/W$），重叠每层的 `all_gather` 和 `reduce_scatter`（$\approx 3S = 1.5\times$ DDP 流量）。
:::

::: {.col .fig .big}
@fig:ch39-tools-ddp-vs-fsdp2
:::
:::
:::

::: {.slide title="张量、流水线、上下文与专家并行"}
[Rung 4: Model & Sequence Axes]{.kicker}

::: {.cols .vc}
::: {.col}
- **层内切分 vs. 层间切分：** 张量并行（TP）切分每个块内部的矩阵（关键路径上每层 2 次集合通信），而流水线并行（PP）只在阶段边界点对点传递激活值。
- **硬件拓扑法则（*Ultra-Scale Playbook*）：** 把高频的 **TP 留在 8-GPU NVLink 节点内**（$450\text{--}900\text{ GB/s}$；把 TP 跨节点扩展损失 $-43\%$），让 **PP + FSDP/DDP 跨节点扩展**。
:::

::: {.col .fig .big}
@fig:ch39-tools-node-topology-mapping
:::
:::
:::

::: {.slide title="流水线调度：GPipe 与 1F1B 的气泡与显存"}
[Pipeline Mechanics]{.kicker}

::: {.cols .vc}
::: {.col}
$$\text{Bubble Fraction} = \frac{p - 1}{m}$$

- **GPipe（全部 $m$ 个前向，再全部 $m$ 个反向）：** 需要 $m \gg p$ 才能缩小气泡，迫使阶段 1 **同时持有全部 $m$ 个微批次的激活值**（$O(m)$ 显存）。
- **1F1B 调度：** warmup 之后交替 1 次前向和 1 次反向，达到相同的 $(p-1)/m$ 气泡，同时把活跃激活值上限控制在 **$\le p$ 个微批次**。
:::

::: {.col .fig}
@fig:ch39-tools-gpipe-vs-1f1b
:::
:::
:::

::: {.slide title="贯穿每一级的全局批次大小恒等式"}
[Optimization Semantics]{.kicker}

::: {.cols .vc}
::: {.col}
$$B_{\text{global}} = B_{\text{device}} \cdot N_{\text{ranks}} \cdot N_{\text{accumulation}}$$

- **保持优化动力学：** 把 $N_{\text{ranks}}$ 从 $64 \to 128$ 翻倍而不把 $N_{\text{accumulation}}$ 减半，会悄悄**把 $B_{\text{global}}$ 翻倍**并把优化器步数减半。
- **当 $B_{\text{global}}$ 增大时：** 按 $\sqrt{B/B_0}$ 缩放 Adam 学习率，并把 warmup 以 **token** 而非步数定义。
:::

::: {.col .fig}
@fig:ch39-tools-global-batch-invariant
:::
:::
:::

::: {.slide title="分布式采样器与精确的指标聚合"}
[Correctness Pitfalls]{.kicker}

::: {.cols .vc}
::: {.col}
$$\text{Acc}_{\text{exact}} = \frac{\sum_{r=0}^{W-1} c_r}{\sum_{r=0}^{W-1} n_r} \neq \frac{1}{W} \sum_{r=0}^{W-1} \frac{c_r}{n_r}$$

- **补齐式 `DistributedSampler` 的缺陷：** 默认补齐会重复开头的样本，使每个秩拿到 $\lceil N/W \rceil$ 个条目，从而歪曲验证指标。
- **精确的分布式评估：** 不补齐地划分样本，各自统计本地整数 `(correct_r, count_r)`，对分子与分母各做一次 `all_reduce(SUM)`。
:::

::: {.col .fig}
@fig:ch39-tools-eval-sampler-pitfalls
:::
:::
:::

::: {.slide title="峰值训练显存的解剖"}
[Memory Budget]{.kicker}

每 GPU 峰值显存是模型状态、已保存的激活值、临时通信缓冲区和分配器碎片之和：

::: {.cols .vc}
::: {.col}
- **7B 模型的混合精度 Adam 状态（$16\text{ B/param} = 112\text{ GB}$）：**
  - BF16 参数：$2N = 14\text{ GB}$
  - BF16 梯度：$2N = 14\text{ GB}$
  - FP32 主参数：$4N = 28\text{ GB}$
  - FP32 Adam 一阶与二阶矩（$m, v$）：$8N = 56\text{ GB}$
- **动态项：** 激活值随 $B_{\text{device}} \times T$ 线性增长，而集合通信中转缓冲区另加 $4\text{--}8\text{ GiB}$。
:::

::: {.col .fig}
![](../img/tools-training-memory.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="为每设备显存建模：DDP 对比 FSDP" layout="tight"}
[Executable Memory Model]{.kicker}

即使不计 $28\text{ GB}$ 的主权重副本（$84\text{ GiB}$ 状态 $+ 18\text{ GiB}$ 激活值 $+ 5\text{ GiB}$ 临时缓冲区），我们的估算脚本也说明了为什么 DDP 无法在 80 GB GPU 上完成 7B 全量微调：

::: {.cols .vc}
::: {.col}
- **1 GPU 朴素（$107.0\text{ GiB}$）：** 超过 $80\text{ GB}$ H100。
- **8-GPU DDP + 激活检查点（$95.3\text{ GiB/GPU}$）：** 检查点把激活值从 $18\text{ GiB}$ 缩到 $6.3\text{ GiB}$，但 DDP 在每块 GPU 上**复制全部 $84\text{ GiB}$ 模型状态**——仍然 OOM。
- **8-GPU FSDP + 激活检查点（$21.8\text{ GiB/GPU}$）：** 状态除以 $8$ 后每 GPU 状态降到 $10.5\text{ GiB}$，为更大的微批次留出近 $60\text{ GiB}$ 余量。
:::

::: {.col .fig}
@!training-systems-memory-model
:::
:::
:::

::: {.slide title="为每设备显存建模：DDP 对比 FSDP（代码）" layout="tight"}
[Executable Memory Model]{.kicker}

@-training-systems-memory-model

:::

::: {.slide title="五种正交的省显存技术"}
[Memory Optimization Trade-Offs]{.kicker}

::: {.cols .vc}
::: {.col}
- **分片与检查点：** FSDP2/ZeRO 把 $16N$ 状态除以 $W$（$\sim 1.5\times$ 通信），而激活检查点以 $+25\text{--}33\%$ FLOPs 为代价只保留每个块的输入（仍是 $O(L)$，但每 token 每块只有 $d$ 个值）。
- **累积、卸载与适配器：** 梯度累积缩小微批次 $B_{\text{device}}$，CPU 卸载把主权重/Adam 经 PCIe 搬到主机，LoRA/QLoRA 冻结基座权重，去掉 $>98\%$ 的梯度/优化器状态。
:::

::: {.col .fig .big}
@fig:ch39-tools-five-memory-knobs
:::
:::
:::

::: {.slide title="CPU 优化器卸载的算术（ZeRO-Offload）"}
[Host-Device Roofline]{.kicker}

::: {.cols .vc}
::: {.col}
- **每步卸载代价（7B 为 $1.54\text{ s}$）：** 经 $50\text{ GB/s}$ PCIe 发送 $14\text{ GB}$ BF16 梯度并接收 $14\text{ GB}$ BF16 权重需 $0.56\text{ s}$，另有 $0.98\text{ s}$ 用于把 $196\text{ GB}$（$28\text{ B/param}$）流经 $200\text{ GB/s}$ 的 CPU DDR。
- **摊销与延迟更新：** 在 $400\text{ TFLOP/s}$ 下让卸载占步时间 $< 20\%$ 需要 $\ge 58{,}700\text{ tok/step}$（或采用一步延迟的 CPU 更新）。
:::

::: {.col .fig .big}
@fig:ch39-tools-zero-offload-pipeline
:::
:::
:::

::: {.slide title="按规模选择最简单的工具（2026 年 11 月）"}
[Software Ecosystem]{.kicker}

::: {.cols .vc}
::: {.col}
- **1 GPU 到 1 节点（2–8 GPU）：** 单 GPU LoRA/QLoRA 用 **Unsloth** 或 **HF PEFT**；单节点 DDP/FSDP2 用 **HF Accelerate**、**Axolotl** 或 **LLaMA-Factory**。
- **多节点与 RL 后训练：** 少数几个节点用 **PyTorch FSDP2（`fully_shard`）** 或 **DeepSpeed**；64–512+ GPU 用 **TorchTitan / Megatron Core / MaxText**；DPO/GRPO 用 **TRL / veRL / OpenRLHF**。
:::

::: {.col .fig .big}
@fig:ch39-tools-scale-tool-selector
:::
:::
:::

::: {.slide title="容错：完整且原子的检查点"}
[Surviving Hardware Failures]{.kicker}

::: {.cols .vc}
::: {.col}
- **逐比特完整的检查点集合：** 保存分片模型权重、Adam 矩、**LR 调度器状态**、步数/token 计数、确定性的**数据游标**，以及每秩的 **PRNG 状态**。
- **崩溃安全的原子重命名：** 绝不原地覆盖 `ckpt`；先写 `ckpt.tmp`，调用 `f.flush()` + `os.fsync()`，用 **`os.replace("ckpt.tmp", "ckpt")`** 切换，并对目录 `fsync`。
:::

::: {.col .fig .big}
@fig:ch39-tools-atomic-checkpoint
:::
:::
:::

::: {.slide title="长时间分布式运行的运维纪律"}
[Production Operations]{.kicker}

四种运维习惯区分了能跑完的数周级训练与停滞或悄然发散的运行：

::: {.cols}
::: {.col}
- **1. 第一天之前就演练恢复：**
  - 在第 40 步故意杀死训练任务，在新 worker 上恢复，并验证第 41 步的损失、梯度范数和数据批次与不间断运行逐比特一致。
  - 按样本索引全局设计数据顺序，使得即使失去两个 8-GPU 节点、必须以 48 块 GPU 恢复，**弹性恢复**仍然可行。
:::

::: {.col}
- **2. 把输入管线与 GPU 计算分开剖析：**
  - 独立测量存储读取、图像/文本解码和主机到设备的拷贝速率；给 I/O 受限的任务加 GPU只会加剧存储争用。
- **3. 把收敛与系统吞吐一起监控：**
  - 每行日志都带**秩与主机名**记录 `(step, loss, grad_norm, tok/s, collective_ms, ckpt_ms)`；按 $1\text{ 进程}$ $\to$ $1\text{ 节点}$ $\to$ $N\text{ 个节点}$ 逐级隔离故障。
:::
:::
:::

::: {.slide title="概念自检：分片、批次恒等式与恢复"}
[Check Your Understanding]{.kicker}

思考以下三个分布式训练场景：

1. 一个预训练任务维持固定的全局批次 $B_{\text{global}} = 1{,}024$ 条序列（每条 4,096 token $\approx 4.2\text{M}$ token），每块 GPU 每个微批次最多容纳 $B_{\text{device}} = 4$ 条序列。在 $N_{\text{ranks}} = 64$ 块 GPU 上，最小梯度累积 $N_{\text{accumulation}}$ 是多少？仅用数据并行能训练这一全局批次的最大世界规模是多少？
2. 恢复检查点时，一位同事恢复了模型权重、Adam 矩和数据加载器位置，却忘记恢复 `LambdaLR` 调度器状态。训练会怎样？它会抛出异常吗？
3. 为什么 FSDP2 每步的通信量约为 DDP 的 $1.5\times$？
:::

::: {.slide title="概念自检：分片、批次恒等式与恢复（续）"}
[Check Your Understanding]{.kicker}

::: {.d2l-note}
**答案：**

1. 64 块 GPU 上 $B_{\text{device}} = 4$ 时，$N_{\text{accumulation}} = 1024 / (64 \times 4) = \mathbf{4}$。纯数据并行的最大世界规模（取 $B_{\text{device}} = 1, N_{\text{accumulation}} = 1$）为 **$N_{\text{ranks}} = 1{,}024$ 块 GPU**（若保持 $B_{\text{device}} = 4$ 则为 $256$ 块）。
2. **它从不抛出异常**，但学习率会重置到第 0 步（重新运行 warmup 或跳回峰值 $\eta_{\max}$），**造成突然的损失尖峰或悄然的质量退化**。
3. 对 $N$ 个参数、每个 $S = 2N$ 字节，DDP 对梯度做一次 `all_reduce`（每 GPU 收发 $\approx 2S$ 字节）。FSDP 在前向做一次权重 `all_gather`（$S$），在反向再做一次权重 `all_gather`（$S$），外加一次梯度的 `reduce_scatter`（$S$）——合计 **$3S$ 字节（$1.5\times$ DDP）**。
:::
:::

::: {.slide title="小结：多 GPU 与分布式训练系统"}
[Key Takeaways]{.kicker}

| 系统维度 | 核心规则/公式 | 实用工程指南 |
| :--- | :--- | :--- |
| **扩展阶梯** | 1 GPU $\to$ DDP $\to$ FSDP2 $\to$ TP + PP + CP/EP | 状态装得下就用 DDP；装不下用 FSDP2 分片；TP 留在 NVLink 节点内 |
| **全局批次大小** | $B_{\text{global}} = B_{\text{device}} \cdot N_{\text{ranks}} \cdot N_{\text{accumulation}}$ | 每次改变 GPU 数都要调整 $N_{\text{accumulation}}$ 或 $\eta(B)$，使优化动力学保持不变 |
| **显存核算** | $M_{\text{state}} = 16N\text{ B}$（BF16 权重/梯度 + FP32 主副本/Adam） | 审慎组合 FSDP（$\div W$）、激活检查点和 LoRA/QLoRA，以装进目标显存 |
| **流水线调度** | 气泡占比 $= (p - 1)/m$ | 用 **1F1B** 而非 GPipe，把在途激活显存限制在 $p$ 个微批次 |
| **分布式评估** | $\text{Acc} = (\sum_r c_r) / (\sum_r n_r)$ | 避免补齐式采样器在评估集上产生重复；分子分母分别 `all_reduce` |
| **容错** | 原子写入：`tmp` $\to$ `fsync` $\to$ `os.replace` | 保存模型、优化器、调度器、数据游标和 RNG 状态；长跑或竞价运行前先演练恢复 |
:::
