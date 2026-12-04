# 云计算
:label:`sec_cloud_instances`

大多数读者在笔记本电脑、台式机 GPU 或 Colab 等托管服务（:numref:`sec_hosted_notebooks`）上运行本书的 notebook。迟早有一个项目会超出这三者的能力范围：预处理运行的时间超过了托管会话的时长，模型需要 80 GB 的加速器内存，或者一项实验需要同时使用多块 GPU。通常的解决办法是按小时租用一台机器，这引出了两个问题。应该租哪种机器，一个完成的成果要花多少钱？以及如何在一台随时可能消失的机器上工作？

价格每月都在变动，因此下面的数字只是标注了日期的示例，而非一份目录。有两个观念比这些数字更长久。选择机器时看的是每个已完成成果的成本，而不是每小时的价格；租来的实例被当作一次性的，在删除实例之前，把所有重要的东西都复制到持久存储中。本书自带的 notebook 对硬件要求不高：它们在 24 GB 的 RTX 4090 上执行，大多数用量不足 8 GB，因此一台 24 GB 的租用机就能运行所有单 GPU notebook。只有 :numref:`chap_performance` 的多 GPU 小节才需要一块以上的卡。

## 租赁市场

### 三类提供商

GPU 租赁由三类公司出售，它们的差异与其说在硬件本身，不如说在硬件周边的配套以及由谁来运营（:numref:`fig_tools_cloud_spectrum`）。

![云上的选项以价格离散度和运维责任换取托管的集成与治理。](../img/tools-cloud-spectrum.svg)
:label:`fig_tools_cloud_spectrum`

* **超大规模云厂商**（hyperscaler），如 AWS、Google Cloud 和 Microsoft Azure，把 GPU 嵌入完整的云中出售：身份管理、虚拟网络、托管存储以及各种周边服务。它们的按需 GPU 价格最高，最大的实例往往还需要提交配额申请或联系销售人员。它们适合数据已存放在该云中的工作、受合规要求约束的工作，以及作为更大托管系统一部分的训练。Google 还出租 TPU，可以运行本书的 JAX 代码；截至 2026 年 11 月，一块 v5e 芯片的价格为每小时 \$1.20。
* **GPU 专业厂商**，如 Lambda、Nebius、Voltage Park 和 CoreWeave，出租带有快速互连和机器学习镜像的加速器，此外几乎没有别的。截至 2026 年 11 月，这一层级的 H100 价格约为每 GPU 小时 \$2–6，而且 Lambda、Nebius 和 Voltage Park 让新账户无需联系销售即可启动实例。这一层级适合不需要超大规模云其他服务的大型训练任务。
* **市场平台**，如 Vast.ai 和 RunPod，聚合了许多独立运营者的机器，包括大型云不提供的消费级 GPU。它们列出的小时价格最低：截至 2026 年 11 月，RTX 4090 为每小时 \$0.30–0.50，H100 起价约 \$1.80。质量因 listing 而异。主机的可靠性、磁盘速度和网络质量因主机而异，而且代码运行在陌生人的机器上。这对课程作业和公开数据来说没问题，但对任何敏感内容都不合适，除非任务运行在经过审查的数据中心层级上，例如 RunPod 的 Secure Cloud。

### 一份标注日期的价格快照

价格因地区、可用性、承诺期限和主机而异。:numref:`tab_cloud_prices` 展示了各层级之间的价差；购买前请查询当前报价。

:GPU 租赁价格快照，按需，每 GPU（2026 年 11 月）
:label:`tab_cloud_prices`

| 提供商（层级） | 廉价 GPU 选项 | ≈ \$/小时 | 1× H100 80 GB ≈ \$/小时 |
|---|---|---|---|
| Vast.ai（市场平台） | RTX 4090 24 GB | 0.30–0.50 | 1.80–2.40 |
| RunPod（市场平台） | RTX 4090 24 GB | 0.34–0.89 | 1.99–3.99 |
| Lambda（专业厂商） | A100 40 GB | 1.99 | 3.29–4.29 |
| Nebius（专业厂商） | RTX PRO 6000 96 GB | 1.80 | 4.50 |
| Voltage Park（专业厂商） | H100 80 GB（唯一列出的价格） | 1.99 | 1.99 |
| AWS（超大规模云） | L4 24 GB (g6.xlarge) | 0.80 | 6.88 (p5) |
| Azure（超大规模云） | T4 16 GB (NC4as T4 v3) | 0.53 | 6.98 (NC40ads H100 v5, 94 GB) |
| Google Cloud（超大规模云） | L4 24 GB (g2-standard-4) | 0.71 | ≈ 11 (8-GPU A3) |

RunPod 的价格区间从社区主机覆盖到其数据中心层级。Azure 的单 GPU H100 实例搭载的是 94 GB 的 H100 NVL。Google Cloud 的按需 H100 只以 8 GPU 整机的形式出售，报价按每块 GPU 计。

有两点需要说明。第一，多 GPU 节点大致按每块 GPU 线性定价，但互连不是：一台带 NVLink 的 8×H100 机器与八块 PCIe 卡是不同的工具，通信密集型训练（:numref:`sec_training_systems`）会显现出这种差别。第二，更新并不总是意味着单位工作量更便宜。截至 2026 年 11 月，B200 实例的价格约为每 GPU 小时 \$7–14，只有当任务用得上其更大的显存和 FP8/FP4 吞吐量时才划算。

### 每个已完成成果的成本

小时价格只是更大一笔账中最显眼的一项，其中还包括设置时间、调试时的闲置时间、运行结束后仍在计费的存储、数据流出费用以及工程师的时间。因此，一块更快、更贵的 GPU 反而可能降低一次*已完成*实验的成本。下面的模型提出了这样一个问题：当任务在最慢的 GPU 上需要八小时时，三块市场平台 GPU 中哪一块能以最低的成本完成任务？请用你自己的假设重新运行它：

```{.python .input #cloud-instances-cost-model}
import numpy as np

gpu = ["RTX 4090", "A100 80GB", "H100"]
gpu_per_hour = np.array([0.40, 1.20, 2.50])   # marketplace, November 2026
relative_speed = np.array([1.0, 1.6, 3.0])    # measure for your workload!
setup_hours = np.array([0.5, 0.5, 0.5])
storage_and_egress = np.array([2.0, 2.0, 2.0])
engineer_per_hour = 60.0

wall_hours = 8.0 / relative_speed
invoice = (wall_hours + setup_hours) * gpu_per_hour + storage_and_egress
complete = invoice + setup_hours * engineer_per_hour
for row in zip(gpu, np.round(wall_hours, 1), np.round(invoice, 2),
               np.round(complete, 2)):
    print(row)
```

三张账单分别为 \$5.40、\$8.60 和 \$9.92，仅看账单的话，便宜的卡占优。再加上半小时的工程师时间，总额变为 \$35.40、\$38.60 和 \$39.92，仍然保持同样的次序，但差距已经小得多。如果慢卡比快卡多出一轮半小时的调试，其总额将超过 \$65，次序随即反转，因此调试轮数与小时价格一样属于成本模型的一部分。工作负载的规模影响更大：对一个 7B 模型做 LoRA 微调可能在单块消费级 GPU 上花几个小时，而预训练一个小型语言模型可能需要数千 GPU 小时。在比较小时价格的微小差异之前，先估计工作负载。

有两项成本很容易被忽视：

* **现货与可中断容量**通常有五折甚至更低的折扣，适合能干净地做检查点并恢复的任务（:numref:`sec_training_systems`），不适合交互式会话或未做检查点的运行。AWS 提前两分钟发出警告，Google Cloud 默认最多允许 30 秒的关停期，而 Vast.ai 的可中断实例一旦被出价超过就会停止并杀死其进程。要在长任务开始之前测试恢复流程，而不是在运行中途。
* **流出费用（egress）。**截至 2026 年 11 月，AWS 和 Azure 对每月超出前 100 GB 之后发送到互联网的数据收取约 \$0.09/GB。一个月内每天下载一个 140 GB 的检查点大约要花 \$370，比全天候租一块市场平台的 RTX 4090 还贵（720 小时 × \$0.44，约 \$320）。把数据和计算放在同一区域；当工作流需要来回搬运大文件时，优先选择不收流出费的提供商，RunPod 就是其中之一。

## 在租来的机器上工作

### 实例设置与检查

一台新实例是一台未知的机器，在上面度过的最初几分钟决定了长任务能否被信任。从提供商当前的深度学习镜像起步，驱动、CUDA 和容器运行时都已预装；裸操作系统镜像所需的设置在之后还得重新做一遍。用 :numref:`sec_interactive_development` 的 SSH 隧道连接——它在每个提供商那里都以同样的方式工作——或者用 VS Code Remote SSH。把长任务放在 `tmux` 下运行，这样 SSH 断开不会杀死训练，并先检查这台机器：

```bash
nvidia-smi                 # driver ok? expected GPU? memory free?
df -h                      # scratch disk has room for data + checkpoints?
python -c "import torch; print(torch.cuda.get_device_name(0))"
```

一段简短的冒烟测试——一批数据过一遍模型、写一个检查点再读回——能发现提供商的健康指标漏掉的问题：损坏的驱动、写满的磁盘、只读挂载，以及数据流得太慢使 GPU 吃不饱的数据集。

### 一次性实例，持久的成果

租来的实例可能被抢占、崩溃或误删，其上的工作必须在三种情况下都能幸存。

![开通计算、安全连接、把检查点写入持久存储，然后删除虚拟机；在替换机上从该存储恢复。](../img/tools-cloud-lifecycle.svg)
:label:`fig_tools_cloud_lifecycle`

:numref:`fig_tools_cloud_lifecycle` 中的工作流把机器的生命周期与工作的生命周期分开。代码存放在 Git 中并克隆到实例上。数据与检查点按任务自己控制的节奏复制到持久对象存储（S3、GCS 或提供商的卷产品）。这样，丢失实例至多损失自上次检查点以来的工作，替换机从存储恢复即可继续。

实验结束后，删除一切在计费的东西：实例、它的磁盘和快照、保留的 IP 地址，以及陈旧的 bucket。在第一天就设置好账单告警。闲置的 GPU 与繁忙的 GPU 计费相同。告警总是滞后于用量，因此账户的 GPU 配额才是限定凭据泄露损失的那道闸。

现在我们可以按已完成成果的成本来选择租用的机器，并在机器故障时保住工作成果。一年里大部分时间都在忙的 GPU，最终租不如买，:numref:`sec_hardware_buyers` 将讨论该买什么硬件。

## 小结

本书的大多数 notebook 显存需求不足 8 GB，且每个单 GPU notebook 都能放进一张 24 GB 的卡，因此可观的租赁账单主要出现在语言模型规模上。云 GPU 市场横跨超大规模云、GPU 专业厂商和市场平台，同样的芯片有着数倍的价格差，以及截然不同的托管集成度、可靠性与运营信任度。要始终按每个已完成成果的总成本而非每小时标价来比较机器，把设置、调试轮数、持久存储、数据流出和工程师时间都算进去。现货容量能为做了检查点、可重启的任务降低计算账单，但不适合交互式或未做检查点的工作，而跨云流出费用会迅速惩罚反复传输大检查点的行为。把每台租来的实例都当作一次性的：从预构建镜像启动，经 SSH 隧道在 `tmux` 下连接，把检查点流式同步到持久存储，运行一结束就删除每一个计费资源。

## 练习

1. [code] **峰值显存与批量大小。** 本书的大多数 notebook 显存占用不足 8 GB，因此 :numref:`tab_cloud_prices` 中一块 24 GB 的卡还留有余量放大批量。在 GPU 上运行 [:numref:`sec_natural-language-inference-bert`]{.content-hidden when-profile="staging"}[:numref:`sec_lm_bert`]{.content-visible when-profile="staging"} 的编码器微调，例如在托管 notebook 中（:numref:`sec_hosted_notebooks`）运行，一次用其原有批量大小，一次用一半。记录两种运行中 :numref:`fig_bg_allocator` 三类 GPU 内存视图各自的峰值。
    1. 三类视图中的哪一类决定了任务能否放进一张卡？为什么？
    1. 把该视图的峰值拟合为批量大小的线性函数，预测 24 GB 卡和 80 GB 卡能放下的最大批量。截距代表显存的哪一部分？
    1. 在你前两次运行之间再取一个批量大小运行（如果手头有这样的卡，就用 24 GB 的预测值），并把实测峰值与线性预测比较。
   :exlabel:`ex_cloud-instances-peak-memory`

1. **信任边界。** 一个微调任务从对象存储读取训练数据，访问密钥存放在实例上，并把检查点写入实例的本地磁盘。
    1. 数据是公开数据集，任务运行在市场平台的主机上。除数据集之外，主机运营者在任务运行期间还能读取或更改哪些内容？其中哪一项尽管数据是公开的却依然重要？为什么加密实例的磁盘无法保护它们免受主机运营者的窥探？
    1. 数据是某家医院的医疗记录，任务迁到超大规模云。任务运行期间，哪些参与方仍然能读取数据和检查点？除技术管控之外，在上传这些记录之前还必须落实什么？

1. [code] **成本模型中的工程师时间。** 在
   `#cloud-instances-cost-model` 中，`complete` 一列在账单之上加了
   `setup_hours * engineer_per_hour`。
    1. 解释为什么无论 `engineer_per_hour` 取何值，只要三块 GPU 的 `setup_hours` 相同，这一项都无法改变哪块 GPU 最便宜。
    1. 一位等待结果或查看运行的工程师把 `wall_hours` 的一部分 $f$ 花在其上。把这段时间按 `engineer_per_hour` 计入 `complete`，并求出 H100 与 RTX 4090 成本相同时的 $f$ 值。这个值对应 8 小时运行期间多少分钟的注意力？
    1. 去掉两个工程项。仅就账单而言，H100 需要多大的 `relative_speed` 才能追平 RTX 4090？
    1. 从 :numref:`tab_cloud_prices` 的某个市场平台获取这三块 GPU 今天的按需价格，记下日期，重新计算盈亏平衡比例 $f$。它变动的幅度超过两倍吗？
   :exlabel:`ex_cloud-instances-engineering-time`

1. [code] **冒烟测试脚本。** 编写一个租用机在长任务之前必须通过的脚本。它在 `d2l.FashionMNIST` 上训练一个你选定的小模型，并在第一项检查失败时以清晰的报错信息退出。
    1. 实现四项检查：命令行指定的加速器可见；检查点目录拥有给定数量的空闲字节；在加速器上跑通一个训练步；以及用 `d2l.save_checkpoint` 写出、用 `d2l.load_checkpoint` 读回的检查点能逐位复现每个参数和优化器张量。
    1. 增加第五项检查，比较数据迭代器每秒送达的批数与模型在已在设备上的一个批上每秒能维持的训练步数。为什么这两个速率必须分开测量？
    1. 在自己的机器上逐一触发这些失败。请求超出磁盘容量的空闲空间，把检查点目录设为只读，并用每批一个 `time.sleep` 拖慢迭代器。以非 root 用户运行只读测试，因为 root 会忽略目录权限。如果没有这个脚本，在一个每小时写一次检查点的 8 小时运行中，每种失败会在什么时候才暴露出来？其中哪一种永远不会让运行停下来？
   :exlabel:`ex_cloud-instances-smoke-test`

1. **NVLink 还是 PCIe。** ● 两家提供商以相同的每 GPU 小时价格提供八块 H100。一个节点用 NVLink 连接 GPU，另一个只走 PCIe 5.0。一个数据并行任务训练一个带 $N$ 个参数、BF16 梯度的 transformer，因此有 $S = 2N$ 字节进入通信时间（:numref:`sec_multi_gpu`）。每块 GPU 每步处理 $b$ 个 token，花费 $6Nb$ FLOPs（:numref:`sec_scaling-laws`）。取总线带宽 $1/\beta_\textrm{link}$ 为标称单向速率——NVLink 为 450 GB/s，PCIe 为 64 GB/s——并让两个节点都能维持 H100 989 TFLOPS 稠密 BF16 算力的 40%。假设通信与计算不重叠。
    1. 取 $N = 1.3 \times 10^9$，分别计算 $b = 16{,}384$ 和 $b = 4{,}096$ 时每个节点的步时间。PCIe 的价格必须下降多少比例，才能在每 token 成本上与 NVLink 节点持平？
    1. 通信时间与计算时间之比不依赖于 $N$，因为两者都随它成比例增长（:numref:`sec_hardware`）。在每个节点上，求每 GPU 每步多少 token 时通信与计算耗时相等。
    1. 梯度累积（:numref:`subsec_mp-accumulation`）每 $N_{\textrm{accumulation}}$ 个微批次才通信一次。它如何改变你求出的阈值？它又改变了训练的什么？

1. **现货容量上的重启。** ● 一个任务需要 $T$ 小时的计算。在现货容量上，中断按泊松过程到达，平均间隔为 $M$。每次中断后，替换实例需要 $R$ 小时启动，任务从头再来。现货容量价格为按需价格的 $q$ 比例，重启时间同样计费。替换实例启动期间中断不会到来，完成的期望墙钟时间为

   $$\mathbb{E}[T_{\textrm{wall}}] = \left(e^{T/M} - 1\right)(M + R).$$

   问题 :exref:`ex_hosted-notebooks-checkpoint-interval`b 在 :numref:`sec_hosted_notebooks` 中推导了恢复点同样会被中断击中时的对应公式。那里因子 $M + R$ 变为 $M e^{R/M}$。
    1. 取 $T = 8$ h、$R = 0.25$ h 和 $q = 0.5$，分别对 $M = 24$、$8$ 和 $4$ h，计算现货成本占按需成本的比例。
    1. 令 $R \ll M$ 且 $q = 0.5$。证明：恰好当 $T$ 低于 $M$ 的某个固定倍数时，现货容量在期望上更便宜，并求出该倍数。
    1. 现在让任务每 $\tau = \sqrt{2 \delta
       M}$ 小时的计算写一个检查点，即 :citet:`Young.1974` 的间隔（问题
       :exref:`ex_hosted-notebooks-checkpoint-interval`a），每次写检查点耗时
       $\delta$ 小时。一次中断只损失自上次检查点以来的工作。把
       $\mathbb{E}[T_{\textrm{wall}}]$ 的公式应用于长度为
       $\tau + \delta$ 的一段，求在 $\delta = 2$ 分钟、$R = 0.25$ h 以及 $M = 24$、$8$、$4$、$2$ 和 $1$ h
       时，现货容量在期望上仍更便宜的最大 $q$。
   :exlabel:`ex_cloud-instances-spot-restart`

[讨论](https://d2l.discourse.group/t/36843)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §39.3]{.kicker}

云计算：GPU 租赁层级、每个已完成成果的成本与现货弹性<br>**hyperscalers vs. specialists vs. marketplaces · cost per result · NVLink vs. PCIe · spot restarts · egress fees · disposable VMs**
:::
:::

::: {.slide title="当项目超出本地与托管运行时之时"}
[Motivation]{.kicker}

::: {.cols .vc}
::: {.col}
- **逼出云租赁的三堵墙：**（1）训练超出 12 小时的托管会话/配额；（2）全量微调或长上下文需要 $80\text{--}96\text{ GB}$ HBM；（3）多 GPU 扩展需要 $450\text{--}900\text{ GB/s}$ NVLink。
- **两条持久的云上法则：**按**每个已完成成果的总成本**选择实例（绝不仅看每小时标价），并把每台租来的虚拟机当作**一次性**用品。
:::

::: {.col .fig .big}
@fig:ch39-tools-three-cloud-walls
:::
:::
:::

::: {.slide title="三类云加速器提供商"}
[The Rental Market]{.kicker}

GPU 租赁提供商的差别不在芯片本身，而在其周边的托管服务、价格离散度和运营信任边界：

::: {.cols .vc}
::: {.col}
- **超大规模云（AWS、GCP、Azure）：**完整的企业级云（IAM、VPC、合规、托管存储，GCP 的 v5e TPU 约 $\sim\$1.20/\text{hr}$）；按需 GPU 价格最高，且需配额审批。
- **GPU 专业厂商（Lambda、Nebius、Voltage Park、CoreWeave）：**快速多 GPU 互连与预置 ML 镜像，可自助开通（每 H100 约 $\sim\$2\text{--}6/\text{hr}$）。
- **市场平台（Vast.ai、RunPod）：**聚合数据中心与社区主机，包括消费级 RTX 4090（约 $\sim\$0.30\text{--}0.89/\text{hr}$）和起价约 $\sim\$1.80/\text{hr}$ 的 H100。
:::

::: {.col .fig}
![](../img/tools-cloud-spectrum.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="信任边界、合规与主机隔离"}
[Security Architecture]{.kicker}

::: {.cols .vc}
::: {.col}
- **社区市场平台主机：**第三方运营者拥有物理与 hypervisor 的 root 权限；磁盘加密无法隐藏执行期间必须以明文驻留在内存/显存中的密钥或权重。
- **经过审查的数据中心与超大规模云：**对专有权重使用经过审查的层级和短时效的受限令牌；在上传受监管数据（HIPAA）之前，要求签署具有法律效力的 **BAA**（外加 VPC/KMS 管控）。
:::

::: {.col .fig .big}
@fig:ch39-tools-trust-boundaries
:::
:::
:::

::: {.slide title="标注日期的按需 GPU 价格快照（2026 年 11 月）"}
[Market Spread]{.kicker}

::: {.cols .vc}
::: {.col}
- **相同芯片 $3\times\text{--}5\times$ 的价格离散：**一块 80 GB H100 在市场平台租金为 $\$1.80\text{--}3.99/\text{hr}$，在 GPU 专业厂商为 $\$1.99\text{--}4.50/\text{hr}$，在超大规模云为 $\$6.88\text{--}11.00/\text{hr}$。
- **入门 24 GB 层级：**市场平台的 RTX 4090（$\$0.30\text{--}0.89/\text{hr}$）与超大规模云的 L4（$\$0.71\text{--}0.80/\text{hr}$）以极低的账单成本覆盖单 GPU 微调与评测。
:::

::: {.col .fig .big}
@fig:ch39-tools-price-spread
:::
:::
:::

::: {.slide title="为什么多 GPU 互连不按线性定价"}
[Interconnect Arithmetic]{.kicker}

::: {.cols .vc}
::: {.col}
$$b_{\text{balance}} = \frac{2(W-1)}{W} \cdot \frac{F \cdot \beta_{\text{link}}}{3} \quad (N\text{ cancels})$$

- **NVLink（$450\text{ GB/s}$）对比 PCIe 5.0（$64\text{ GB/s}$），$8\times\text{H100}$ 上：**在 $395.6\text{ TFLOP/s}$ 的持续算力下，NVLink 上通信与计算在 $b_{\text{balance}} \approx 513$ tok/GPU 时持平，PCIe 上为 $3{,}606$ tok/GPU（$W = 8$）。
- **$b = 4{,}096$ tok/GPU 时的影响：**NVLink 只增加约 $13\%$ 的开销，而 PCIe 增加 **$88\%$ 的开销**，除非用梯度累积来摊薄。
:::

::: {.col .fig}
@fig:ch39-tools-nvlink-vs-pcie-cloud
:::
:::
:::

::: {.slide title="每个已完成成果的总成本对比小时价格"}
[Experiment Economics]{.kicker}

::: {.cols .vc}
::: {.col}
$$\text{Cost} = (T_{\text{wall}} + T_{\text{setup}})p_{\text{gpu}} + C_{\text{store}} + C_{\text{egress}} + (T_{\text{setup}} + f T_{\text{wall}})p_{\text{eng}}$$

- **直接的云账单：**包括执行的墙钟时间 $T_{\text{wall}}$、设置小时数 $T_{\text{setup}}$、持久存储 $C_{\text{store}}$（停机也计费）以及外发流出 $C_{\text{egress}}$。
- **工程师时间（$p_{\text{eng}}$）：**设置/调试轮数加上零散的等待注意力 $f \cdot T_{\text{wall}}$，常常超过裸 GPU 账单。
:::

::: {.col .fig}
@fig:ch39-tools-completed-result-cost
:::
:::
:::

::: {.slide title="跨 GPU 层级建模实验成本" layout="tight"}
[Executable Cost Model]{.kicker}

比较市场平台的 RTX 4090（$\$0.40/\text{hr}$）、A100 80 GB（$\$1.20/\text{hr}$）和 H100（$\$2.50/\text{hr}$），任务在 4090 上需要 8 小时：

::: {.cols .vc}
::: {.col}
- **只看账单：**4090 胜出（$\$5.40$ 对 $\$8.60$ 与 $\$9.92$），因为其低 $6.25\times$ 的小时价格压过了 H100 的 $3\times$ 加速。
- **计入 0.5 小时设置、$\$60/\text{hr}$：**总成本收敛到 **$\$35.40$ 对 $\$38.60$ 对 $\$39.92$**——固定的设置成本对三者一视同仁，差距不足 $\$5$。
:::

::: {.col .fig}
@!cloud-instances-cost-model
:::
:::
:::

::: {.slide title="跨 GPU 层级建模实验成本（代码）" layout="tight"}
[Executable Cost Model]{.kicker}

@-cloud-instances-cost-model

:::

::: {.slide title="什么时候更贵的 GPU 总体上更便宜"}
[Break-Even Analysis]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 多出一轮 30 分钟的调试（$\$30+$）：**把 8 小时的 RTX 4090 运行从 $\$35.40$ 推过 $\$65$，使 2.67 小时的 H100（$\$39.92$）便宜得多。
- **2. 7 分钟注意力阈值（$f \approx 1.4\%$）：**由于 H100 节省了 $5.33\text{ hours}$ 的墙钟时间、账单只多 $\$4.52$，只要等待 8 小时运行占用工程师 **$6.8\text{ minutes}$** 的注意力（$\$60/\text{hr}$），H100 就赢了。
:::

::: {.col .fig .big}
@fig:ch39-tools-breakeven-attention
:::
:::
:::

::: {.slide title="现货与可中断容量的经济学"}
[Preemptible Compute]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbb{E}[T_{\text{wall}}] = \left(e^{T/M} - 1\right)(M + R)$$

- **没有检查点时的指数式膨胀：**如果 $8\text{ h}$ 的运行在泊松中断后从零重启（$M = 4\text{ h}$，$R = 0.25\text{ h}$），期望墙钟时间达到 $27.2\text{ h}$——即便有 $50\%$ 的现货折扣，仍比按需**贵 $1.70\times$**。
- **绝不在现货虚拟机上运行未做检查点的任务或实时交互会话。**
:::

::: {.col .fig}
@fig:ch39-tools-spot-blowup
:::
:::
:::

::: {.slide title="检查点如何让现货容量变得划算"}
[Resilient Spot Runs]{.kicker}

当训练脚本每 $\tau^* = \sqrt{2\delta M}$ 小时写一个耗时 $\delta$ 的持久检查点时，每次中断至多损失 $\tau^*$ 的进度，而不是整个运行：

::: {.cols}
::: {.col}
- **单段墙钟时间期望：**长度为 $\tau^* + \delta$ 的每一段的期望墙钟时间为：
  $$\mathbb{E}[T_{\text{seg}}] = \left(e^{(\tau^* + \delta)/M} - 1\right)(M + R)$$
- 因为 $(\tau^* + \delta) / M \ll 1$，指数式膨胀消失（$e^x - 1 \approx x + x^2/2$）。
:::

::: {.col}
- **具体影响（$T = 8\text{ h}$，$\delta = 2\text{ min}$，$R = 15\text{ min}$）：**
  - 即便中断平均每 $M = 4\text{ hours}$ 来一次，每 $\tau^* \approx 31\text{ minutes}$ 写一次检查点就能把总开销压得足够小，使得对任何价格比 $q \lesssim 0.80$，现货实例都比按需便宜。
:::
:::
:::

::: {.slide title="隐藏的账单：数据流出与闲置存储"}
[Storage & Network Costs]{.kicker}

::: {.cols .vc}
::: {.col}
- **流出费的冲击（约 $\$0.09/\text{GB}$）：**30 天里每天下载一次 $140\text{ GB}$ 的检查点（$4.2\text{ TB}$）要花**约 $\$370$ 的流出费**——比整月全天候租一块市场平台的 RTX 4090 还贵。
- **三条防御性规则：**把计算与对象存储放在同一云区域；跨云工作流使用零流出存储（如 R2 / RunPod）；立即删除未挂载的 NVMe 卷。
:::

::: {.col .fig .big}
@fig:ch39-tools-egress-shock
:::
:::
:::

::: {.slide title="开机头一分钟的验证与冒烟测试"}
[Instance Onboarding]{.kicker}

::: {.cols .vc}
::: {.col}
- **启动与 shell 检查：**在 `tmux new -s train` 里开始，运行 `nvidia-smi` 和 `df -h`，并在开始长任务前确认框架能看到 CUDA。
- **60 秒自动化冒烟测试：**检查 (1) GPU 显存空闲；(2) 检查点挂载点可写（在第 1 小时之前抓住只读磁盘）；(3) 一次前向/反向 + 逐位的检查点往返；以及 (4) 数据加载器的批/秒 $>$ GPU 步/秒。
:::

::: {.col .fig .big}
@fig:ch39-tools-smoke-test-gates
:::
:::
:::

::: {.slide title="一次性的计算，持久的产物"}
[Operational Lifecycle]{.kicker}

把你的研究的生命周期与任何单台虚拟机的生命周期分开：

::: {.cols .vc}
::: {.col}
- **开通与克隆：**从标准 DL 镜像启动，经 SSH 隧道连接，`git clone` 你的仓库。
- **把检查点同步出去：**定期把检查点与日志推送到持久对象存储（S3、GCS、R2），这样丢掉虚拟机至多损失一个检查点间隔。
- **拆除与护栏：**完成后立即删除虚拟机、临时盘、快照和保留 IP。第一天就设好**账单告警**，并把**账户 GPU 配额**收紧，这样泄露的 API key 无法在一夜之间开起 100 块 GPU。
:::

::: {.col .fig}
![](../img/tools-cloud-lifecycle.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="概念检查：云经济学与可靠性"}
[Check Your Understanding]{.kicker}

用这三道题检验你的云系统推理：

1. 在跨批量大小的 BERT 微调内存剖析中，峰值活跃内存满足 $M(B) = 1.8\text{ GiB} + 0.15\text{ GiB} \cdot B$，而缓存分配器的预留池要高出 $10\%$。$1.8\text{ GiB}$ 的截距代表什么？哪个内存指标决定运行会不会在 24 GB 卡上 OOM？
2. 没有预运行的冒烟测试时，只读的检查点目录（`/mnt/ckpt`）会在每小时保存一次的 8 小时训练运行中的什么时候暴露出来？每秒只喂 2 个批、而 GPU 能跑 10 步/秒的慢速网络盘呢？
3. 不计工程师时间，H100（$\$2.50/\text{hr}$）在 `#cloud-instances-cost-model` 中需要多大的 `relative_speed` 才能在仅看云账单时追平 RTX 4090（$\$0.40/\text{hr}$）？
:::

::: {.slide title="概念检查：云经济学与可靠性（续）"}
[Check Your Understanding]{.kicker}

::: {.d2l-note}
**答案：**

1. **$1.8\text{ GiB}$ 的截距**是与批量无关的内存（参数、梯度、优化器状态和 CUDA 上下文）。**分配器预留/峰值分配内存与物理显存的对比**决定 OOM。
2. 只读目录在**运行 1 小时后的第一次保存**时崩溃（浪费一小时计算）。慢速数据加载器**永远不会报错**——它以 $20\%$ 的利用率悄悄饿着 GPU，代价是 $5\times$。
3. 追平 4090 的 $\$5.40$ 账单（扣除 $\$2.00$ 存储/流出后 GPU 计算为 $\$3.40$）需要 $(8.0 / s + 0.5) \times 2.50 = 3.40$ $\implies$ $8.0 / s = 0.86$ $\implies$ **`relative_speed` $\approx 9.3\times$**。
:::
:::

::: {.slide title="小结：云加速器工程"}
[Key Takeaways]{.kicker}

| 决策领域 | 朴素做法 | 系统级实践 |
| :--- | :--- | :--- |
| **提供商层级选择** | 总挑最低 $\$/\text{hr}$ 的 listing | 按信任边界匹配层级：公开数据用市场平台，私有/受监管数据用专业厂商/超大规模云 |
| **多 GPU 节点选择** | 以与 NVLink 相同的价格租 PCIe 上的 $8\times\text{H100}$ | 对照每步 token 批量 $b$ 核查互连带宽（$450\text{ GB/s}$ NVLink 对 $64\text{ GB/s}$ PCIe） |
| **成本比较** | 比较每小时 GPU 租金 $p_{\text{gpu}}$ | 比较**每个已完成成果的成本**，计入墙钟时间、设置/调试轮数、存储、流出与工程师时间 |
| **现货 / 可中断虚拟机** | 不做检查点就跑长任务或交互会话 | 只在自动检查点（$\tau^* = \sqrt{2\delta M}$）和经过测试的恢复脚本下使用现货 |
| **数据与检查点传输** | 跨云反复下载数百 GB 的检查点 | 把计算与存储放在同一区域，或使用零流出提供商 |
| **实例生命周期** | 代码与检查点全放在虚拟机的本地盘 | 把虚拟机当一次性用品：代码进 Git，开机 `tmux` + 冒烟测试，同步到对象存储，删除所有资源 |
:::


