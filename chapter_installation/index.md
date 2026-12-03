# 安装
:label:`chap_installation`

要想从本书获得最大收益，你应当亲手运行代码、修改它、拿它做实验。每一章都可以作为可执行的 Jupyter 笔记本获取。为了让本地环境搭建尽可能顺畅，我们为每个受支持的框架分发一个自包含的 `.zip` 包（可从页面顶部的 **Notebooks** 菜单下载）。每个包都包含已填好保存的输出和图表的笔记本，打开即可浏览，还附有配套的 `d2l` 库源代码，以及针对 CPU 和 GPU 环境的锁定版 [uv](https://docs.astral.sh/uv/) lock 文件。

不安装任何深度学习库也能阅读笔记本中预先算好的输出；但执行和修改代码需要 Python、JupyterLab 和你选定的框架。附带的 `uv` lock 文件只需几条命令，就能装好一套完整、经过测试的环境。

## 选择框架

如果你还没有明确的偏好，我们建议从 **PyTorch** 开始，它是唯一覆盖本书所有章节的框架。基础部分（:numref:`chap_preliminaries` 至 :numref:`chap_rnn`）、图像模型（:numref:`chap_cv`）、深度学习数学（:numref:`chap_mdl-linear-algebra` 至 :numref:`chap_mdl-dynamics`）和深度学习工具（:numref:`chap_appendix_tools`）这些部分以全部四种框架实现（PyTorch、JAX、TensorFlow 和 MXNet）。进阶部分（:numref:`chap_optimization` 至 :numref:`chap_diffusion`）以 PyTorch 和 JAX 实现[, 语言模型部分（从 :numref:`chap_lm_pretrained` 开始）以 PyTorch 实现]{.content-visible when-profile="staging"}。

入门不需要专用硬件：前几章在任何现代笔记本 CPU 上都能流畅运行。等到我们训练更大的卷积网络、Transformer 和生成模型时，GPU 才会体现出价值。

可下载的笔记本包与本网站已发布的版本一致。如果你想探索最前沿的源文件、构建脚本或开发环境，也可以直接从 [GitHub](https://github.com/smolix/d2l-neu) 克隆仓库：

```bash
git clone https://github.com/smolix/d2l-neu.git
cd d2l-neu
```

不过，只是阅读和运行笔记本的话，按框架划分的 `.zip` 包要小得多，构建依赖也少得多。

## 安装 `uv`

我们用 [uv](https://docs.astral.sh/uv/getting-started/installation/) 来管理笔记本的 Python 解释器和包依赖，因此你不需要 Conda，也不需要预装 Python。在 macOS 或 Linux 上，用其独立安装脚本（或系统包管理器）安装 `uv`：

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

在 Windows PowerShell 中，运行：

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

如果安装脚本修改了你的 `PATH`，请打开一个新的终端窗口，确认 `uv` 可用：

```bash
uv --version
```

我们的笔记本环境面向 Python 3.12；如果你的机器上还没有 Python 3.12，`uv` 会自动下载并管理一个隔离的解释器。

## 下载并解包笔记本

从页面顶部的 **Notebooks** 菜单下载你选定框架的压缩包并解压。例如，在 macOS 或 Linux 上解包 PyTorch 版，在下载目录中运行以下命令：

```bash
unzip d2l-pytorch.zip
cd d2l-pytorch
```

在 Windows 上，可以用文件资源管理器或 PowerShell 解压 `.zip`。后续所有命令都在解压出的文件夹内执行，其中包含 `pyproject.toml`、`d2l/` 包源代码和 `uv` lock 文件。

## 搭建 CPU 环境

建议先用 CPU 环境快速验证安装。在解压出的笔记本目录内，创建一个隔离的 Python 3.12 虚拟环境，并与锁定版 CPU lock 文件同步：

```bash
uv venv --python 3.12
uv pip sync pylock.cpu.toml
```

如果你在 Apple Silicon 的 Mac 上运行 MXNet，请改用其专用的 macOS lock 文件同步：

```bash
uv pip sync pylock.cpu-macos.toml
```

Linux 上的 MXNet，`pylock.cpu.toml` 使用我们[持续维护的 MXNet 2.0 发布版](https://github.com/smolix/mxnet/releases/tag/mxnet-2.0.0.zombie.1)附带的 Linux `x86-64` wheel。注意：MXNet 构建只提供 Linux（`x86-64`）和 macOS（Apple Silicon）版本；在 Windows 上请使用 PyTorch、JAX 或 TensorFlow，或在托管的云环境中运行笔记本。对 PyTorch、JAX 和 TensorFlow，`pylock.cpu.toml` 会自动为你的操作系统和架构选择合适的包。

环境同步完成后，启动 JupyterLab：

```bash
uv run --no-sync jupyter lab
```

JupyterLab 通常会自动在默认浏览器中打开一个标签页；如果没有，请把终端里打印的本地 `http://localhost:...` URL 复制粘贴到浏览器。传 `--no-sync` 是告诉 `uv` 直接在你刚用 `uv pip sync` 同步好的那个 CPU 或 GPU 环境里运行。

::: {.content-visible when-profile="staging"}
对于语言模型部分（:numref:`chap_lm_pretrained` 及之后），PyTorch 依赖包（`d2l-pytorch.zip`）还包含 `pylock.lm-cpu.toml` 和 `pylock.lm-gpu.toml`，它们在 PyTorch 之上添加了 Hugging Face `transformers`、`accelerate`、OpenAI 客户端以及检索和数据整备库。请把这些额外的依赖放在单独的 `.venv-lm` 虚拟环境中，以保持主 `.venv` 轻量：

```bash
uv venv --python 3.12 .venv-lm
VIRTUAL_ENV=.venv-lm uv pip sync pylock.lm-cpu.toml
VIRTUAL_ENV=.venv-lm uv run --no-sync jupyter lab
```
:::

## 搭建 GPU 环境

附带的 GPU lock 文件复现了执行本书所用的硬件加速环境。它们面向配备 NVIDIA GPU 的 Linux（`x86-64`）机器。安装 GPU 环境之前，先确认你的 NVIDIA 驱动已启用且可见：

```bash
nvidia-smi
```

在解压出的笔记本目录中，创建虚拟环境（如果尚未创建）并与 GPU lock 文件同步：

```bash
uv venv --python 3.12
uv pip sync pylock.gpu.toml
uv run --no-sync jupyter lab
```

从 CPU 切换到 GPU 不需要单独的虚拟环境：在现有环境中运行 `uv pip sync pylock.gpu.toml`，即可干净地把 CPU 包替换为对应的 GPU 包（同理，`VIRTUAL_ENV=.venv-lm uv pip sync pylock.lm-gpu.toml` 会升级 PyTorch 包中的 Language Models 环境）。GPU lock 文件锁定以下加速器软件栈：

* **PyTorch：** CUDA 12.8 wheel。
* **JAX：** CUDA 12 的 pip 发行版。
* **TensorFlow：** 自带 CUDA 库的 `and-cuda` 发行版。
* **MXNet：** `smolix/mxnet` 持续维护的 CUDA 13.3 构建。

由于 GPU 软件栈取决于你的操作系统、内核驱动和 GPU 架构，锁定的 lock 文件偶尔可能与你的具体机器所需不符。如果 `pylock.gpu.toml` 与你的硬件或系统不匹配，请查阅 [PyTorch](https://pytorch.org/get-started/locally/)、[JAX](https://docs.jax.dev/en/latest/installation.html) 或 [TensorFlow](https://www.tensorflow.org/install/pip) 的官方安装指南。前几章总是可以用 CPU lock 文件；等读到计算密集的后续章节时，再切换到托管笔记本（:numref:`sec_hosted_notebooks`）或云 GPU 实例（:numref:`sec_cloud_instances`）。

## 验证安装

一行命令即可验证框架是否安装正确，并检查它是否识别到 GPU 加速器：

:begin_tab:`pytorch`

```bash
uv run --no-sync python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

纯 CPU 安装时，第二行打印 `False`；当有 NVIDIA GPU 可用时，打印 `True`。
:end_tab:

:begin_tab:`jax`

```bash
uv run --no-sync python -c "import jax; print(jax.__version__); print(jax.devices())"
```

纯 CPU 安装时，`jax.devices()` 只列出一个 CPU 设备；当有 NVIDIA GPU 可用时，列出的则是你的 GPU 设备。
:end_tab:

:begin_tab:`tensorflow`

```bash
uv run --no-sync python -c "import tensorflow as tf; print(tf.__version__); print(tf.config.list_physical_devices('GPU'))"
```

纯 CPU 安装时，`list_physical_devices('GPU')` 返回空列表 `[]`；当有 NVIDIA GPU 可用时，列出你的 GPU 设备。
:end_tab:

:begin_tab:`mxnet`

```bash
uv run --no-sync python -c "import mxnet as mx; print(mx.__version__); print(mx.context.num_gpus())"
```

纯 CPU 安装时，`num_gpus()` 打印 `0`；当有 NVIDIA GPU 可用时，打印检测到的 GPU 数量。
:end_tab:

## 标准导入
:label:`sec_preamble`

本书的每个笔记本都以一个标准的前导单元开始：导入 Python 内置的 `math` 模块（标量函数与常数）、以标准别名 `np` 导入 NumPy（CPU 数组）、深度学习框架本身，以及配套库的对应后端并命名为 `d2l`：

:begin_tab:`pytorch`

```py
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

这里 `torch` 是 PyTorch 的核心包。它的 `nn` 模块以有状态类的形式提供神经网络层和损失函数，而 `F`（`torch.nn.functional`）把对应的操作暴露为无状态函数，如 `F.relu` 和 `F.cross_entropy`。
:end_tab:

:begin_tab:`jax`

```py
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

这里 `jax` 提供函数变换（如 `jax.grad` 和 `jax.jit`）与显式的 PRNG 密钥管理，`jnp` 暴露其由加速器承载、与 NumPy 兼容的数组接口。我们用 Flax 的 `nnx` 模块构建神经网络层和模型，用 `optax` 的优化器与调度来训练它们。
:end_tab:

:begin_tab:`tensorflow`

```py
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

这里 TensorFlow 按惯例以别名 `tf` 导入，其高阶神经网络层和模型抽象位于 `tf.keras`。
:end_tab:

:begin_tab:`mxnet`

```py
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

由于 MXNet 的数组模块仿照 NumPy API，我们把它导入为 `mnp`，好让 `np` 明确地指代标准 NumPy。`npx` 模块加入深度学习扩展，`autograd` 为自动微分记录计算图，`gluon` 和 `nn` 提供神经网络层，`init` 提供参数初始化器。调用 `npx.set_np()` 会激活 MXNet 的 NumPy 兼容数组语义。
:end_tab:

最后一个导入把本书配套包的对应后端绑定到统一的名字 `d2l` 上。每当某一节定义并讲解一个标有 `#@save` 的可复用辅助函数或类时，它就会被导出到 `d2l` 中，后续章节即可干净地调用，而不必重复定义。

为保持行文简洁，这个标准导入单元只在本书此处打印一次。可下载与托管的 Jupyter 笔记本在每个文件顶部都带有它，使每个笔记本都能独立运行；而网页版和 PDF 版的每一节都直接从该主题特有的代码开始。每当某个笔记本需要额外的库（如强化学习章节中的 Gymnasium），或需要在初始化框架前配置编译器选项时，我们会显式展示这个额外的配置单元。作图不需要任何样板代码：Jupyter 默认就在行内渲染图表。

## 数据、模型与磁盘空间

笔记本 `.zip` 包虽然包含全部笔记本、预先算好的单元输出和图表，但并不捆绑大型的训练数据集或预训练模型权重。这些资源会在首次使用时由笔记本自动下载，存入本地缓存目录。因此，你可以完全离线阅读笔记本并查看其保存的输出；但执行依赖数据的笔记本需要联网，并占用额外的磁盘空间。

最后请记住，书末一些进阶章节对内存和算力的要求超出了典型笔记本电脑的配置。基础章节先从 CPU 环境开始，等工作负载需要时再迁移到本地 GPU 或云主机。如果你在考虑为深度学习购置专用硬件，:numref:`sec_hardware_buyers` 提供了选购要点方面的实用建议。
