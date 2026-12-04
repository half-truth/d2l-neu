# Colab 与 Kaggle
:label:`sec_hosted_notebooks`

上一节在你的自己的机器上搭建了本书的 notebook。许多读者手头并没有合适的机器：一台没有 GPU 的笔记本、一台禁止安装软件的学校电脑，或是一台平板电脑。[Google Colab](https://colab.research.google.com/) 和
[Kaggle](https://www.kaggle.com/code) 正是为这些读者服务的。它们在浏览器中打开一个 notebook，运行在为本次会话借出的虚拟机上，预装了 Python 和主要框架，并在使用限额内、有余量时提供免费 GPU。

一台借来的机器引出了本地机器不会有的问题：明天还有什么留在那里？假设你安装了一个软件包，下载了 Fashion-MNIST，并花一个小时训练了一个分类器。提供方在你连接时创建这台机器，并会在会话结束、空闲一段时间或达到用量上限时删除它。第二天早上，notebook 还在那里，你保存到持久存储中的所有文件也还在。但写到本地磁盘的软件包、数据集和检查点都不见了。

补救的办法是把运行时当作可替换的。一个记录了如何重建自身环境、并保存了必须保留内容的 notebook，可以在 Colab、Kaggle 和本地内核上同样运行，即使提供方更新了它的软件镜像也不受影响。下面我们来看本书的启动按钮如何到达这两个提供方、两者有何差异，以及如何编写能在新机器上存活的 setup 单元格。

![托管运行时是临时的；只有显式保存，notebook、数据和检查点才是持久的。](../img/tools-hosted-lifecycle.svg)
:label:`fig_tools_hosted_lifecycle`

:numref:`fig_tools_hosted_lifecycle` 展示了这一生命周期。运行时可能因闲置而停止、触发会话上限，或带着不同的软件镜像恢复。当 notebook 记录了重建运行时所需的一切时，重跑一个 setup 单元格的代价很小，而本书的 notebook 正是照此编写的。

## 启动本书的 Notebook

书中每个含代码的页面都会显示一个 **Run notebook** 控件，带有三个操作：**Colab**、**Kaggle** 和 **Download**。该控件跟随当前激活的框架选项卡，并提供该选项卡对应的 PyTorch、TensorFlow 或 JAX notebook。当选项卡没有托管的 notebook 时（如 MXNet），控件会显示 *Notebook unavailable*。代码不使用框架的页面则提供单个 NumPy notebook。这些 notebook 存放在一个公开 GitHub 分支的稳定路径上，并记录了构建它们时的源码版本。导入 `d2l` 的 notebook 以一个生成的 setup 单元格开头。它在兼容时保留提供方预装的软件包，不兼容时安装本书测试过的版本，并从 GitHub 下载该版本的 `d2l` 辅助模块。

![源页面、生成的 notebook 分支与提供方启动是彼此独立的阶段，页面到 notebook 的映射是稳定的。](../img/tools-notebook-pipeline.svg)
:label:`fig_tools_notebook_pipeline`

两个启动操作把你的工作保存在不同的地方：

* **Colab 打开一个指向 GitHub 的指针。** URL 的形式为
  `colab.research.google.com/github/<org>/<repo>/blob/<branch>/<path>.ipynb`，
  Colab 每次打开时都从 GitHub 获取该 notebook。你看到的总是当前已发布的版本，但你的修改不会被写回。要保留修改，请使用 **File → Save a copy in Drive**，或下载
  `.ipynb` 文件。
* **Kaggle 导入一个副本。** 本书把 notebook 的原始 URL 传给
  Kaggle 的导入器（`kaggle.com/kernels/welcome?src=...`），它会在你的 Kaggle 账户中创建一个新的私有 notebook，因此你需要一个账户才能使用。你的副本独立于本书：书更新时它不会更新，你要通过在 Kaggle 上保存版本来保留自己的修改。

在这两种情况下，启动指向的都是公开路径上一个可读的 notebook，你可以在运行之前先查看它。对互联网上任何"Open in Colab"徽章也应如此：检查它来自哪个仓库，并以你账户的权限执行他人代码之前先读一读 setup 单元格。

## Colab

### 免费档资源

Colab 的免费档提供 GPU 和 TPU，但其
[FAQ](https://research.google.com/colaboratory/faq.html) 既不保证硬件也不保证限额：截至 2026 年 11 月，其中说明加速器的类型会随时间变化，用量限额也会波动。一个 notebook 最多运行 12 小时，具体取决于资源可用性和你的使用情况，空闲的运行时会超时断开。免费用户通常拿到的是一块
16 GB 显存的 T4，但这并非服务保证。

菜单显示的是你请求的东西，而不是你实际得到的，所以我们要在代码中检查运行时：

```{.python .input #hosted-notebooks-resource-check}
import os
import sys
from pathlib import Path

resource = {
    "cpu_count_visible": os.cpu_count(),
    "colab": "google.colab" in sys.modules,
    "kaggle": Path("/kaggle/working").exists(),
}
resource
```

该单元格通过 Colab 在启动时加载的 `google.colab` 模块识别 Colab，通过其工作目录识别 Kaggle。至于加速器，PyTorch 报告
`torch.cuda.is_available()` 和 `torch.cuda.get_device_properties(0)`，
TensorFlow 用 `tf.config.list_physical_devices("GPU")`，JAX 用 `jax.devices()`。
报告了加速器仍然不能保证你的工作负载能装进它的显存。

在免费档之外，Colab 通过按量付费（Pay As You Go）以及 Pro 和 Pro+ 订阅出售*算力单位*（compute units）。余额可以提升访问加速器的机会，但不保证任何具体的加速器。单价和消耗率都会变化，估算成本之前请先阅读购买页面。

### 运行时版本与命令行

Colab 定期更新其软件镜像，这可能会让上个月还能运行的 notebook 失效。自 2025 年 9 月起，notebook 可以在 **Runtime → Change runtime type** 中固定一个带日期的*运行时版本*。截至 2026 年 11 月，过去的版本在发布后一年内仍然可用，连接到一个旧版本需要两到三分钟。Google 建议大多数工作使用带有固定库版本的最新运行时，而对与很多人共享的 notebook（例如课程材料）使用固定的运行时。

[Colab CLI](https://github.com/googlecolab/google-colab-cli) 于
2026 年 6 月发布，支持 Linux 和 macOS，可以从终端或编码代理驱动同样的运行时：`colab new` 分配一个运行时，`colab exec` 在其上运行脚本或 notebook，`colab stop` 释放它。

### 保存工作

Colab 把工作保存在 Google Drive 中。**Save a copy in Drive** 保存 notebook 本身，而挂载 Drive（`drive.mount`）是跨会话保留数据集和检查点的常用方式。从 GitHub 打开的 notebook 永远不会被自动保存回去。Colab 还可以连接到*本地运行时*，即由浏览器页面控制你自己机器上的一个 Jupyter 服务器。这会移动安全边界：此时 notebook 以你本地 Jupyter 进程的权限执行，且 Drive 挂载不再可用。只连接你信任的 notebook。

## Kaggle

### 输入、输出与版本

Kaggle 围绕数据集和竞赛构建，其 notebook 也由此而来。三类目录定义了 Kaggle notebook 如何处理文件：

* `/kaggle/input/` 存放已挂载的数据集、模型和其他 notebook 的输出，以**只读**方式挂载且带版本。挂载的数据集无需在 notebook 内下载。
* `/kaggle/working/` 是你可写的输出目录，截至 2026 年 11 月有 20 GB 空间。其内容只有保存进 notebook 的*已保存版本*后才会持久保留。
* 其他一切路径都是临时空间，随会话一起消失。

第二个标志性特性是版本管理。**Save & Run All** 在一个全新会话中自顶向下执行整个 notebook，并把结果与其输入、代码、输出和日志一起存储为一个不可变的版本。这是把"重启并运行所有单元格"的习惯（:numref:`sec_interactive_development`）内建到了平台之中。

### 配额与硬件

截至 2026 年 11 月，一个账户每周可获得 30 小时的 GPU 配额（需求允许时有时更多），可用一块 P100 或两块 T4，另有单独的每周 TPU 配额。一个会话在 CPU 或 GPU 上最多运行 12 小时，在 TPU 上最多 9 小时。notebook 界面会显示你的账户当前数值，规划运行之前请先核对。Kaggle 在启用加速器或联网之前可能要求手机验证。

联网是按 notebook 单独设置的，在某些竞赛中被禁用，因此一个规范的 notebook 会把数据作为输入挂载，而不是在运行中途下载。
[Kaggle CLI](https://github.com/Kaggle/kaggle-cli) 可以在终端推送、运行和拉取 notebook 与数据集。它的令牌应保存在提供方的密钥库里，绝不要放在单元格中。

## 可移植的 Notebook

### 选择提供方

两个提供方都能运行本书的 notebook。它们的差别在于你的文件和结果存放在哪里，以及限额的可预期程度，如 :numref:`tab_hosted_notebook_tradeoffs` 所总结。

:托管 notebook 的取舍（截至 2026 年 11 月）
:label:`tab_hosted_notebook_tradeoffs`

| 需求 | Colab | Kaggle |
|---|---|---|
| 直接打开 GitHub 上的 notebook | 可以，每次打开时重新获取 | 导入会创建你自己的副本 |
| 免费 GPU | 通常是 T4；限额未公布 | P100 或 2×T4；公布 30 小时/周 |
| 配额可预期 | 否 | 是 |
| 文件持久化 | Google Drive | 带版本的数据集与输出 |
| 可复现的运行 | 手动重启并全部运行；固定运行时版本 | Save & Run All 版本 |
| 竞赛工作流 | 外部 | 原生 |
| 付费升级 | 算力单位（按量付费、Pro、Pro+） | 公布的配额内不需要 |

为运行本书的一节内容，Colab 从 GitHub 直接打开是最短路径。对于围绕你想分享或重跑的数据集构建的实验，Kaggle 带版本的输入输出更合适。

### Setup 单元格

由于运行时是可替换的，notebook 必须自带 setup。一个好的 setup 单元格应简短、幂等且明确：它固定版本，只安装缺失的东西，且不包含任何秘密。

```{.python .input #hosted-notebooks-portable-setup}
import importlib.util
import platform

required = ["numpy", "matplotlib"]
missing = [name for name in required
           if importlib.util.find_spec(name) is None]
{
    "python": platform.python_version(),
    "missing": missing,
    "reconstructible": not missing,
}
```

避免在 notebook 顶部写无条件的 `pip install --upgrade ...`。
它会丢弃提供方经过测试的环境，拖慢每次启动，并让昨天的 notebook 今天解析出不同的软件包。应改为以固定版本安装缺失的那个具体软件包。由于提供方镜像可能在 notebook 未改动的情况下变化，打印一个小小的环境指纹能让结果可解释、让 bug 报告有用：

```{.python .input #hosted-notebooks-environment-fingerprint}
import json
import numpy as np

fingerprint = {
    "python": platform.python_version(),
    "numpy": np.__version__,
    "machine": platform.machine(),
}
print(json.dumps(fingerprint, indent=2))
```

### 路径与秘密

可移植的 notebook 还应避免硬编码提供方的路径。一个小小的适配器来选择工作目录，其余文件操作交给 `pathlib`：

```{.python .input #hosted-notebooks-work-directory}
from pathlib import Path

if Path("/kaggle/working").exists():
    work = Path("/kaggle/working")
elif Path("/content").exists():
    work = Path("/content")
else:
    work = Path.cwd()
work
```

两个提供方都为 API 令牌提供了密钥管理器，notebook 应从那里读取令牌。绝不要打印令牌、把它存在输出中，或提交进保存的副本。公开的 notebook 是一份可执行的出版物，其输出也是你发布内容的一部分。

这些习惯使 notebook 不依赖于它所运行的机器。它们不会延长会话，也不保证加速器。对于长时间的运行和有保障的硬件，:numref:`sec_cloud_instances` 会租用一台你控制的机器。

## 小结

Colab 和 Kaggle 提供免费的、临时的 notebook 运行时，对 GPU 和 TPU 的访问有限额，但硬件可用性从来不是保证，应始终在代码中核实。本书的两个启动按钮以不同方式保存你的工作：Colab 打开一个指向 GitHub 的活跃指针，除非你把 notebook 复制到 Drive，否则修改不会被保存回去；而 Kaggle 导入一个独立快照到你的账户。Colab 的免费限额随需求波动，付费算力单位可换取优先访问，还可选用固定运行时版本来冻结容器镜像；而 Kaggle 公布每周配额，并把每次 Save & Run All 执行记录为不可变的版本。由于任何托管机器都可能在空闲超时或会话上限时消失，幂等的 setup 单元格、向持久存储显式保存检查点，以及把凭证保存在提供方的密钥管理器中，能让一个 notebook 跨提供方、跨时间保持可移植。

## 练习

1. **Setup 单元格审计。** 通过"Open in Colab"
   徽章打开的 notebook 以一个四行的 setup 单元格开头。它先运行
   `!pip install git+https://github.com/someone/helpers`，然后
   `!curl -fsSL https://example.org/setup.sh | bash`，再
   `from google.colab import drive`，最后
   `drive.mount("/content/drive")`。
    1. 对每一行，说明它运行了什么代码，或它让你的哪些数据变得对该 notebook 可读。其中哪些代码在单元格运行之前是可以查看的？
    1. 重写前两行，使它们运行的代码在你读到它的那一刻就已确定。
    1. �在你把同一个 notebook 连接到本地运行时，即浏览器控制你自己机器上的一个 Jupyter 服务器。哪一行的后果变化最大，为什么？

1. [code] **安装后重启。** 在一个托管的 notebook 或一个全新本地虚拟环境的 Jupyter 内核中运行以下实验。先检查 `"tabulate" in sys.modules` 是否为 `False`。
   安装小型软件包 `tabulate` 的 0.8.10 版本并导入它。
   在同一内核会话的后面单元格中，不重启而安装 0.9.0 版本。
    1. 在第二次安装后打印 `tabulate.__version__` 和
       `importlib.metadata.version("tabulate")`。
       为什么两个值不同？其中哪个描述了实际运行的代码？
    1. 本节中计算 `missing` 的单元格依赖于
       `importlib.util.find_spec`。为什么这个检查会漏掉你刚才观察到的错配？
    1. 编写一个函数 `ensure(dist, module, version)`，仅当已安装的发行版版本不同时才安装
       `dist==version`，并返回内核是否必须重启，因为 `module` 在安装前已被导入。在 setup 单元格中连续调用它两次，确认第二次调用不安装任何东西。
   :exlabel:`ex_hosted-notebooks-restart-after-install`

1. [code] **指纹扩展。** 构建 `fingerprint` 的单元格记录了 Python 版本、NumPy 版本和机器架构。
    1. 该单元格还应记录本书用到的每个已安装深度学习框架的版本。为什么在这个单元格中导入每个框架来获取版本是一种糟糕的方式？
    1. 扩展该单元格，加入这些框架的版本、`nvidia-smi` 报告的每个可见 NVIDIA GPU 的名称和显存，以及提供方自己的环境变量，即名字以
       `COLAB_` 或 `KAGGLE_` 开头的变量。该单元格必须能在纯 CPU 运行时上运行，并且必须从软件包元数据读取框架版本。当某个框架已被导入时，还要记录它的 `__version__`；
       练习 :exref:`ex_hosted-notebooks-restart-after-install` 说明了为什么两个值可能不同。在一个提供方上运行该单元格。哪些被记录的变量会暴露出提供方更换了它的软件镜像？
    1. 一个首单元格运行
       `pip install --upgrade transformers` 的 notebook 在周一正常，却在周五因 `transformers` 内部的导入错误而失败。在第一种假设情形中，周五的指纹显示与周一相同的提供方镜像和 NumPy 版本，而 `transformers` 从
       4.56.1 升到了 4.57.0。在第二种情形中，提供方镜像变了，NumPy 从 2.0.2 升到 2.3.1，而 `transformers` 停留在
       4.56.1。每种情形中是哪个变化导致了失败？每种情形中对 notebook 的哪处修改能防止复发？
   :exlabel:`ex_hosted-notebooks-fingerprint-extension`

1. [code] **持久与临时路径。** 设置 `work` 的单元格在 Kaggle 上选择 `/kaggle/working`，在 Colab 上选择 `/content`，在其他地方选择当前目录。
    1. 在三种运行时的哪一种上，写入 `work` 的检查点会在会话结束后存活？以什么形式存活？
    1. 把该单元格替换为一个函数 `locations(root)`，它返回一个包含三个条目的字典：`inputs`，只读的输入目录；`durable`，存放能越过会话存活的检查点的目录；`scratch`，可能随会话一起消失的空间。
       参数 `root` 表示文件系统的根：托管的 notebook 调用 `locations(Path("/"))`，函数应测试
       `root / "kaggle" / "working"` 而不是 `/kaggle/working`。对运行时没有的每个位置返回
       `None`，例如 Colab 上的输入目录。在 Colab 上，持久目录只在 Google Drive 挂载到 `/content/drive` 时才存在，其他情况下返回
       `None` 可以让写检查点的代码拒绝保存进一个会随会话消失的目录。
    1. 在你自己的机器上用四个临时目录作为 `root` 测试该函数：一个包含 `kaggle/input` 和
       `kaggle/working`，一个只包含 `content`，一个包含
       `content/drive`，还有一个空的。
   :exlabel:`ex_hosted-notebooks-durable-paths`

1. **在免费配额上预训练。** ● BERT-base 约有 1.1 亿个
   参数。:citet:`Devlin.Chang.Lee.ea.2018` 以 256 条序列组成的批次对它预训练了
   1,000,000 步，其中 90% 的步骤用 128 个词元的序列，其余用 512 个词元。NVIDIA 列出 T4 在 FP16 下的峰值为 65 TFLOP/s。假设训练在单块 T4 上维持该峰值的 30%。
    1. 用 $N$ 个参数的模型在 $D$ 个词元上训练大约需要
       $C \approx 6ND$ 次浮点运算：前向传播中每个参数和词元两次，反向传播中四次
       （:numref:`sec_scaling-laws`）。以此估计 BERT-base 的训练开销。需要多少 T4 小时？折合多少个 12 小时的会话，以及每周 30 小时配额下的多少周？
    1. $6ND$ 漏掉了 BERT 预训练的哪些开销，又把什么算多了？考虑两种序列长度下的注意力分数
       （:numref:`sec_scaling-laws` 给出了修正）、只预测 15% 位置的掩码语言模型头，以及嵌入表。对每一项，修正它是让估计升高还是降低？大约多少？
    1. :citet:`hoffmann2022training` 发现了约每参数二十个训练词元的算力最优配比。在这种配比下，单个 12 小时的 T4 会话能训练多大的模型、多少词元？把 BERT-base 的每参数词元数与它比较。

1. [code] **检查点间隔。** ●● 把托管会话的中断，如空闲断开和机器回收，建模为平均间隔 $M$ 的泊松过程。训练每计算 $\tau$ 秒写一个检查点，写入需要 $\delta$ 秒。中断之后，重连并恢复最新检查点需要 $R$ 秒，该检查点之后的计算全部丢失。中断也可能在恢复期间发生。
    1. 假设 $\delta \ll \tau \ll M$。证明，在一阶近似下，花在检查点和丢失计算上的墙钟时间占比在

       $$\tau^* = \sqrt{2 \delta M},$$

       处最小，这就是 :citet:`Young.1974` 的间隔。
    1. 证明完成一段计算的期望墙钟时间——$\tau$ 秒的计算加上其检查点写入——为

       $$\mathbb{E}[T] = M e^{R/M} \left(e^{(\tau + \delta)/M} - 1\right).$$

       对 $\delta/M \in \{0.01, 0.05, 0.1, 0.25, 0.5\}$ 数值地最小化 $\mathbb{E}[T]/\tau$。
       $\tau^*$ 距精确最优差多少？$\tau^*$ 处的期望墙钟时间超出最小值多少？解释为什么两个差距在量级上相差如此之大。
    1. 为该过程写一个蒙特卡洛模拟，并在一组 $\delta/M$ 和 $R/M$ 取值下检验 $\mathbb{E}[T]$ 的公式。
    1. Kaggle 会话在固定的 12 小时上限处结束，而不是随机时刻。当中断时刻已知时，检查点计划应如何调整？当随机空闲断开也同时发生时，分析的哪部分仍然适用？
   :exlabel:`ex_hosted-notebooks-checkpoint-interval`

[讨论区](https://d2l.discourse.group/t/36842)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §39.2]{.kicker}

Colab 与 Kaggle：临时托管运行时、配额与可移植的 Setup<br>**临时 VM · GitHub 启动流水线 · Colab 算力单位 · Kaggle 版本化 I/O · 幂等 setup · Young 检查点定律**
:::
:::

::: {.slide title="借来的机器与临时运行时问题"}
[Motivation]{.kicker}

::: {.cols .vc}
::: {.col}
- **零安装的浏览器 GPU：** Colab 和 Kaggle 出借预配置的容器并提供免费 GPU，是在任何笔记本上运行 notebook 的理想方式。
- **超时后消失的是什么：** 空闲超时或 12 小时会话上限会**销毁 VM**，并清空本地临时磁盘（`/content`）、已安装的软件包和内核内存。
- **工程上的补救：** 把每台托管 VM 都当作一次性的——在第 1 个单元格中重建 setup，并把检查点直接写入持久存储。
:::

::: {.col .fig .big}
@fig:ch39-tools-ephemeral-vm
:::
:::
:::

::: {.slide title="托管运行时的生命周期"}
[Mental Model]{.kicker}

一个可移植的托管工作流在会话的每个阶段都把临时执行状态与持久存储分开：

::: {.cols .vc}
::: {.col}
- **1. 分配与重建：** 新的 VM 从提供方当前的容器镜像启动；幂等的 setup 单元格固定并只安装缺失的软件包。
- **2. 在临时磁盘上计算：** 本地快速的 SSD 空间（`/content` 或临时盘）在训练期间存放临时的中间文件。
- **3. 显式持久化：** 检查点、指标和编辑过的 notebook 必须在空闲超时或抢占回收 VM *之前*同步到持久存储。
:::

::: {.col .fig}
![](../img/tools-hosted-lifecycle.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="D2L 的 Run Notebook 启动流水线如何工作"}
[Book Infrastructure]{.kicker}

D2L 中每个含代码的页面都提供 **Run notebook** 菜单（**Colab**、**Kaggle**、**Download**），并与激活的框架选项卡同步：

::: {.cols .vc}
::: {.col}
- **生成的 `notebooks` 分支：** 构建过程发布自带 setup 单元格的独立 `.ipynb` 文件，该单元格核对框架版本并下载匹配的 `d2l` 辅助模块。
- **Colab 打开一个活跃的 GitHub 指针：** 每次打开时都从 GitHub 获取当前已发布的 notebook——除非你选择 **File $\to$ Save a copy in Drive**，否则编辑**不会**被保存回去。
- **Kaggle 导入一个独立副本：** 在你的 Kaggle 账户中创建一个私有快照，随你保存的版本一起持久保留。
:::

::: {.col .fig}
![](../img/tools-notebook-pipeline.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="运行任何托管徽章前的安全审计"}
[Supply-Chain Safety]{.kicker}

::: {.cols .vc}
::: {.col}
- **按下运行之前先审计 setup 单元格：** 未固定的 `pip install git+https://...` 或 `curl ... | bash` 会执行任意远程代码，而 `drive.mount` 会授予对你整个 Google Drive 的读写权限。
- **固定不可变的 commit SHA：** 把浮动的分支 URL 换成 40 字符的 Git 提交哈希，并在执行前检查脚本。
- **绝不把不受信任的 notebook 连接到本地运行时：** 本地运行时模式以你个人机器的完整用户权限执行。
:::

::: {.col .fig .big}
@fig:ch39-tools-badge-security
:::
:::
:::

::: {.slide title="Google Colab：浮动的配额与算力单位"}
[Colab Platform]{.kicker}

::: {.cols .vc}
::: {.col}
- **免费档（2026 年 11 月）：** 通常分配一块 NVIDIA **T4（16 GB 显存）**，会话最长 12 小时且空闲断开很激进；实际可用性随需求波动。
- **付费档（按量付费、Pro、Pro+）：** 出售**算力单位**以优先访问 L4 或 A100 GPU 以及后台执行，但分配仍是尽力而为。
:::

::: {.col .fig .big}
@fig:ch39-tools-colab-tiers
:::
:::
:::

::: {.slide title="在代码中核实分配到的运行时资源"}
[Runtime Inspection]{.kicker}

由于 notebook 菜单显示的是你*请求*的加速器，而不是调度器*分配*的，务必以程序化的方式核实环境：

::: {.cols .vc}
::: {.col}
- **检测宿主平台：**
  - Colab 在内核启动时预加载 `"google.colab" in sys.modules`。
  - Kaggle 把 `/kaggle/working` 挂载为可写的输出目录。
- **检查加速器：** 启动运行之前，查询 `torch.cuda.get_device_properties(0)`、`tf.config.list_physical_devices("GPU")` 或 `jax.devices()` 确认设备型号和总显存。
:::

::: {.col .fig}
@hosted-notebooks-resource-check
:::
:::
:::

::: {.slide title="固定 Colab 运行时版本与 Colab CLI"}
[Image Stability & Automation]{.kicker}

::: {.cols .vc}
::: {.col}
- **带日期的运行时版本：** 在 **Runtime $\to$ Change runtime type** 中固定一个带日期的容器镜像，可将 Python/CUDA/库版本冻结一年——非常适合课程作业。
- **终端自动化（Colab CLI）：** `colab new`、`colab exec` 和 `colab stop` 让本地脚本和编码代理驱动托管的 GPU，而不必让浏览器标签页一直开着。
:::

::: {.col .fig .big}
@fig:ch39-tools-colab-version-cli
:::
:::
:::

::: {.slide title="Kaggle Notebook：目录语义与版本管理"}
[Kaggle Platform]{.kicker}

::: {.cols .vc}
::: {.col}
- **三个文件系统区域：** 只读的 `/kaggle/input/` 即时挂载数据集/模型；`/kaggle/working/`（20 GB）持久保存进已保存的版本；其余所有路径都是临时空间。
- **不可变的批量运行（`Save & Run All`）：** 在全新的后台容器中自顶向下重放整个 notebook，并对代码、日志和 `/kaggle/working/` 输出做快照。
:::

::: {.col .fig .big}
@fig:ch39-tools-kaggle-fs-zones
:::
:::
:::

::: {.slide title="Kaggle 配额与免费档的预训练算术"}
[Quota Sizing]{.kicker}

::: {.cols .vc}
::: {.col}
$$C \approx 6 N D \approx 2.8 \times 10^{19}\text{ FLOPs (BERT-base)}$$

- **为什么完整预训练超出免费档：** 以 T4 的 $65\text{ TFLOP/s}$ 峰值的 $30\%$（$19.5\text{ TFLOP/s}$）计，BERT-base 约需 $\sim 400\text{ T4 hours}$——超过 **33 个 12 小时会话**，或 Kaggle 每周 30 小时配额下的 13 周以上。
- **一个 12 小时 T4 会话能装下什么（$8.4 \times 10^{17}\text{ FLOPs}$）：** 全部 D2L 章节的 notebook、7B–8B 的 QLoRA 微调，或训练一个 $\sim 85\text{M}$ 的模型。
:::

::: {.col .fig}
@fig:ch39-tools-bert-t4-budget
:::
:::
:::

::: {.slide title="Colab 对比 Kaggle：并排的取舍"}
[Choosing a Provider]{.kicker}

::: {.cols .vc}
::: {.col}
- **Google Colab：** 打开 GitHub 的活跃指针（必须 **Save a copy in Drive** 才能保留编辑），通过 `drive.mount` 持久化文件，并出售算力单位以访问 L4/A100。
- **Kaggle Notebook：** 导入一个独立副本，公布**每周 30 小时**配额（$1\times\text{P100}$ 或 $2\times\text{T4}$），在 `/kaggle/input` 挂载带版本的数据集，并捕获不可变的 **Save & Run All** 版本。
:::

::: {.col .fig .big}
@fig:ch39-tools-colab-vs-kaggle
:::
:::
:::

::: {.slide title="编写幂等的 setup 单元格"}
[Portable Notebooks]{.kicker}

由于托管 VM 是可替换的，notebook 必须自带 setup，同时不破坏提供方预先测试过的环境：

::: {.cols .vc}
::: {.col}
- **安装前先检查：** 使用 `importlib.util.find_spec`（或 `importlib.metadata.version`）只安装缺失的软件包，且以**固定版本**安装。
- **绝不运行无条件的 `pip install --upgrade`：** 它会覆盖提供方经过测试的 wheel、拖慢启动，并让周五的运行解析出与周一不同的依赖。
- **升级已导入的软件包后要重启内核：** 若模块已在 `sys.modules` 中，`pip install` 只更新磁盘元数据（`importlib.metadata.version`），而活跃内核继续运行内存中的旧代码（`module.__version__`），直到内核重启。
:::

::: {.col .fig}
@hosted-notebooks-portable-setup
:::
:::
:::

::: {.slide title="记录环境指纹"}
[Diagnosing Image Drift]{.kicker}

当上周还能运行的 notebook 在托管运行时上突然失败时，一条记录在案的环境指纹能区分代码 bug 与提供方镜像更新：

::: {.cols .vc}
::: {.col}
- **输出日志中应记录：**
  - Python 版本、CPU/机器架构，以及核心库版本（`numpy`、框架元数据版本）。
  - 分配到的 GPU 型号与显存（`nvidia-smi`），以及提供方镜像变量（`COLAB_*`、`KAGGLE_*`）。
- **不导入即可查询元数据：** 读取 `importlib.metadata.version("torch")` 能记录已安装的框架，而无需支付导入未用后端的多秒开销或 GPU 初始化副作用。
:::

::: {.col .fig}
@hosted-notebooks-environment-fingerprint
:::
:::
:::

::: {.slide title="可移植的路径、秘密与最优检查点"}
[Durability & Security]{.kicker}

::: {.cols .vc}
::: {.col}
- **路径适配器与秘密：** 自动把输出路由到 `/kaggle/working`、`/content/drive` 或 `Path.cwd()`，并把 API 令牌保存在提供方的密钥库里。
- **Young 检查点定律（$\tau^* = \sqrt{2\delta M}$）：** 若保存需要 $\delta = 30\text{ s}$，断开每 $M = 3\text{ h}$ 到来一次，则每 $\tau^* \approx 13.4\text{ min}$ 打一次检查点。
:::

::: {.col .narrow}
@fig:ch39-tools-young-checkpoint

@hosted-notebooks-work-directory
:::
:::
:::

::: {.slide title="概念自检：临时运行时与可移植性"}
[Check Your Understanding]{.kicker}

用三个实际的托管 notebook 场景检验你的直觉：

1. 你通过本书的启动按钮在 Colab 中打开一个 D2L notebook，花两个小时做练习，然后关闭了浏览器标签页。你的编辑在哪里？
2. 在 Colab 上，你每 15 分钟把模型检查点保存到 `/content/checkpoints/`，而没有挂载 Google Drive。会话触发了 12 小时上限。哪些检查点能存活？
3. 在一个已经运行过 `import transformers` 的内核中，某个单元格执行了 `!pip install transformers==4.57.0`。为什么 `transformers.__version__` 仍打印 `4.56.1`？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **哪儿都不在——已经丢失。** Colab 打开的是一个指向 GitHub 的只读指针。要保留编辑，你必须在会话过期之前显式执行 **File $\to$ Save a copy in Drive** 或下载 `.ipynb`。
2. **一个都活不下来。** `/content` 是临时性的 VM 临时磁盘，随容器一起删除。在 Colab 上，写检查点的代码应在开始长时间运行之前核实 `/content/drive` 已挂载（或同步到外部存储）。
3. Python 把已导入的模块缓存在 `sys.modules` 中；修改磁盘上 `site-packages` 里的文件不会重新加载已驻留在内核内存中的对象。软件包变更后必须重启内核。
:::
:::

::: {.slide title="小结：可移植的托管 notebook 工程"}
[Key Takeaways]{.kicker}

::: {.cols .vc}
::: {.col}
- **保存编辑并核实硬件：** 把从 GitHub 打开的 Colab notebook 立即复制到 Drive，并在代码中核实分配到的 GPU 属性。
- **幂等 setup 与漂移日志：** 安装固定版本的软件包之前先检查 `find_spec`（若已导入则重启内核），并记录 JSON 环境指纹。
- **持久检查点与秘密：** 以 $\tau^* = \sqrt{2\delta M}$ 的间隔把检查点写入挂载的 Drive 或 `/kaggle/working`，并把 API 密钥保存在提供方的密钥库里。
:::

::: {.col .fig .big}
@fig:ch39-tools-portable-summary
:::
:::
:::
