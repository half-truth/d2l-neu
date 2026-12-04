# Notebook
:label:`sec_interactive_development`

到目前为止你读过的每一节，都把代码穿插在正文之中，每个代码单元的输出就显示在它下方。你可能早就想动手改一改这些单元：换个更小的学习率、加一层、或只保留一半训练数据，然后看看会发生什么。每一节其实都是一个 Jupyter notebook——一份同时容纳正文、数学、代码和结果的单一文档，你可以逐个单元地编辑和运行。

逐个单元地运行会引出一个脚本从来不会提出的问题：屏幕上的结果究竟是由哪段代码产生的？notebook 会按你运行的顺序记住你运行过的一切，而这个顺序未必与页面上的顺序一致。因此一个 notebook 完全可能展示一个谁也无法在重启之后复现的结果——连它的作者也不行。补救办法是：在信任或分享一个结果之前，重启 notebook 并从头到尾运行一遍。

下面我们解释 notebook 把状态存放在哪里、如何检查它，如何在自己的机器上搭建本书的 notebook，以及如何在编辑器中和远程 GPU 上使用它们。如果你什么都不想安装，:numref:`sec_hosted_notebooks` 可以让你在 Colab 或 Kaggle 上免费运行同样的 notebook。如果你的笔记本算力不够，参见 :numref:`sec_cloud_instances`。

## Notebook 的执行模型

普通的 Python 脚本每次都从顶部重新运行，所以一个耗时的步骤——比如加载并预处理数据集——会在每次实验中重复执行。notebook 则在两次执行之间保留一个存活的 Python 进程（即*内核*）：数据只加载一次，之后你就可以随心所欲地迭代模型，而数据一直留在内存里。内联绘图与穿插其间的解释，使这种执行模型对教学和研究都同样有用。

同一份内存的寿命还长于填充它的代码：即使你编辑或删除了给变量赋值的那个单元，变量仍保留其取值。因此我们需要知道这份*状态*存放在哪里、能存活多久。

### 文档与内核

notebook 由两部分组成。*文档*存储单元和已保存的输出：它是你阅读、分享和提交的东西。*内核*保存活的状态：已导入的模块、变量、随机数生成器、打开的文件、编译过的程序以及加速器内存。文档按从上到下的顺序排列单元；内核只知道你*执行*它们的顺序。混淆这两种顺序是许多 notebook bug 的根源。

![文档按从上到下的顺序排列单元；内核按执行顺序累积状态。重启并全部运行会重放文档顺序（读者唯一能复现的顺序），并暴露二者的错位。](../img/tools-kernel-state.svg)
:label:`fig_tools_kernel_state`

:numref:`fig_tools_kernel_state` 展示了经典的失败情形。在编辑过程中，你先运行了加载数据的单元，然后又在它*上方*插入了一个定义模型的单元，而一切看起来都正常，因为内核里早已有了 `data`。文档此刻讲述的是一个从未发生过的故事。按页面顺序运行这些单元的读者——或者明天重启之后的你自己——会撞上一个 `NameError`。

执行计数器（`In [3]`、`In [1]`、……）给内核启动以来的单元执行编号；它们是历史线索，不是依赖图。下面这对单元演示了良性的、符合文档顺序的状态：第二个单元之所以能运行，只因为第一个单元已经运行过。

```{.python .input #interactive-development-hidden-state-a}
import numpy as np

rng = np.random.default_rng(7)
samples = rng.normal(size=5)
```

```{.python .input #interactive-development-hidden-state-b}
float(samples.mean())
```

这种依赖没有问题，因为它与阅读顺序一致。而一个依赖于*其下方*赋值、或依赖于你已删除单元的单元，就不是这样了。请保持单元短小，把函数定义与实验分开，并显式地传递数据，而不是跨多个单元修改全局变量。

### 重启并全部运行

**重启内核并运行全部单元**会丢弃内核中积累的状态，从一张白纸开始按阅读顺序重放整个文档。它能在 notebook 被分享之前发现隐藏的内核状态和顺序依赖。在保存、分享或提交 notebook 之前请先运行它。本书的构建流程应用同样的检验：它在一个全新的内核中自顶向下执行每个 notebook，网站上的输出正是来自这些运行。

## 在本地运行本书

### 环境搭建

不同包版本之间的数值结果乃至 API 都可能变化，所以本书锁定了它的环境。每个框架的 notebook 压缩包（见 :numref:`chap_installation`）包含 notebook、`d2l` 包，以及面向 CPU 和 GPU 环境的 `uv` 锁文件。在解压出的目录中，创建一次环境并在其中启动 JupyterLab：

```bash
uv venv --python 3.12
uv pip sync pylock.cpu.toml
uv run --no-sync jupyter lab
```

在配备 NVIDIA GPU 的 Linux 上，改为同步 `pylock.gpu.toml`。`--no-sync` 选项阻止 uv 更动锁文件选定的环境。如果你克隆的是[GitHub 仓库](https://github.com/smolix/d2l-neu)，则改用 `make` 搭建环境（我们将在 :numref:`sec_developers_guide` 中设置）。

notebook 内选择的*内核*必须属于安装了这些包的环境。一个 Jupyter 服务器能同时看到许多内核；它自己的 Python 进程并不能决定由哪个内核来执行你的 notebook。

### 一个快速的自检

在修改代码之前，先记录一个简短的一致性检查：

```{.python .input #interactive-development-identity}
import os
import platform
import sys

{
    "python": sys.executable.replace(os.path.expanduser("~"), "~"),
    "version": platform.python_version(),
    "working_directory": os.path.basename(os.getcwd()),
}
```

这个单元用一次检查抓住两种常见的环境错误：来自错误环境的内核（`sys.executable` 指向意料之外的位置），以及从相对数据路径无法解析的目录中打开的 notebook。该单元把主目录缩写为 `~`，并且只打印工作目录的最后一个组成部分，因此它的保存输出不会泄露个人路径。

## 在编辑器中工作

### JupyterLab

[JupyterLab](https://jupyterlab.readthedocs.io/) 集文件浏览器、notebook 编辑器、终端、文本编辑器、调试器支持以及运行中内核的视图于一体。尽管界面不断演进，一些基本操作是稳定的：

* 用 `Shift+Enter` 运行单元；开一个终端标签页来做 `uv`、Git 和查看文件之类的事。
* 按环境名称选择内核，然后核实 `sys.executable`。
* 重启之前先中断长时间运行的计算。重启会释放 Python 状态，通常也会释放该进程占有的加速器内存。
* 在把结果保存给他人之前，使用**重启内核并运行全部单元**。
* 查看 **Running** 面板并停掉不再使用的内核：关闭浏览器标签页并不会停止它的内核，而一个被遗弃的内核可能占据数 GB 的 GPU 内存。

### VS Code

[Visual Studio Code](https://code.visualstudio.com/docs/datascience/jupyter-notebooks) 可以编辑和运行 `.ipynb` 文件，并带有内核选择、变量查看器、单元级调试和面向 notebook 的差异比较。把解压出的目录作为文件夹打开，选择上面创建的环境的解释器，并把该解释器选为 notebook 的内核。

当 notebook 成长为一个项目时，VS Code 可以导航定义、运行测试、格式化代码并查看 Git 差异。把可测试的逻辑放进 `.py` 模块，把 notebook 留给解释和实验记录。本仓库还包含一个面向本书创作工作流的 VS Code 扩展（切换框架视图、预览幻灯片、把编辑同步回源文件），见 :numref:`sec_developers_guide`。

### 调试与计时

异常会结束单元，但不会结束内核——内核连同每个变量一起保留着回溯信息。因此在下一个单元里运行 `%debug`，就会在抛出异常的那个帧中打开调试器。当内核支持时也可以用 notebook 调试器，或者把一个失败的小调用移进模块，在终端里调试。不要用那种只打印 "failed" 的大段 `try/except`：它们丢弃了诊断所需的异常类型和位置。要做快速测量，IPython 的魔法命令是内置的：

```{.python .input #interactive-development-timing}
values = np.arange(100_000, dtype=np.float64)
%timeit values @ values
```

给加速器计时有一个注意事项：GPU 操作是异步的，主机侧的计时器可能只测到了任务的派发，而不是它的完成。请显式地同步（或使用框架自带的基准测试工具），先预热已编译的内核，并在记录数字的同时记下形状、精度、设备和库版本。

## 远程机器

你的编辑器、notebook 服务器、内核和加速器不必在同一台机器上。一种常见的安排是把 JupyterLab 跑在 GPU 旁边，而你在笔记本上编辑。

![本地编辑器通过 SSH 隧道连接远程的 Jupyter 服务器和内核；加速器始终挂在远程内核上。](../img/tools-remote-layers.svg)
:label:`fig_tools_remote_layers`

把远程服务器绑定到回环地址并通过 SSH 转发：

```bash
# Remote machine
uv run --no-sync jupyter lab --no-browser --ip 127.0.0.1 --port 8888
```

```bash
# Local machine
ssh -N -L 8888:127.0.0.1:8888 myserver
```

然后在本地打开带 token 的 `http://127.0.0.1:8888/...` URL。绝不要把未认证的 Jupyter 服务器绑定到所有网络接口上：任何能访问该端口的人都能以你的身份执行代码。SSH 隧道提供了加密和访问控制；Jupyter 的 token 仍是有效的第二道边界。

VS Code 的 Remote SSH 会在服务器端安装一个小型组件，于是编辑器 UI 在本地运行，而终端、扩展、文件和内核都留在远程机器上。选择 Python 环境之前，请确认状态栏显示的是 **SSH**，因为本地内核无法使用远程 GPU。无论哪种设置，都请把远程算力当作易逝品来对待：在机器被重启、抢占或删除之前，把代码提交、把检查点复制到持久存储（:numref:`sec_cloud_instances`）。

在分享或提交一个 notebook 之前，做最后一轮可复现性与隐私检查：重启并全部运行；检查环境搭建不依赖个人路径或未记录的下载；从输出中清除密钥和私有数据；保留那些能教学或验证什么的输出，删除嘈杂的进度日志；并记下解读任何测量结果所需的环境和硬件。

## 小结

notebook 在多次实验之间把昂贵的状态保留在内存里，同时穿插正文、代码和结果，因此它们奖励的是主动编辑而非被动阅读。由于保存的文档与存活的内核以不同顺序记录状态，重启内核并从头运行全部单元，是检验二者一致的关键步骤。为了让本地运行可复现，请在从本书 `uv` 锁文件同步出的环境中启动 JupyterLab，并通过 `sys.executable` 核实当前内核。JupyterLab 把 notebook、终端和内核管理汇入同一个浏览器工作区；随着项目长大，VS Code 则补充了模块导航、测试、差异比较和远程开发能力。在远程加速器上工作时，请通过 SSH 隧道或 VS Code Remote SSH 连接，而不要把未认证的 notebook 服务器暴露给网络。

## 练习

1. [code] **乱序执行。** 在一个新的 notebook 中复现 :numref:`fig_tools_kernel_state` 的失败：运行一个定义 `data` 的单元，在它上方插入一个使用 `data` 的单元，并运行新单元。重启并全部运行会停在 `NameError` 上。
    1. 构造一对单元，其乱序执行不报错，而是改变某个值——例如一个学习率，被下方更远的单元在你重新运行训练单元之前重新设置。对这样的 notebook，重启并全部运行会报告什么？两种失败中哪一种更危险，为什么？
    1. 一个保存下来的 notebook，其 $n$ 个代码单元按文档顺序显示执行计数器 $1, 2, \ldots, n$。这对输出的产生方式保证了什么？:citet:`Pimentel.Murta.Braganholo.ea.2019` 区分了三种隐藏状态：被重新执行的单元、运行后被编辑的单元、被删除的单元。这样的 notebook 仍可能包含其中哪几种？内核重启会把计数器重置为 $1$；请把重启考虑进去。
    1. 另一个 notebook 的三个代码单元显示计数器 $3, 8, 9$。这些缺口说明了哪些文档中已不可见的执行？它们能证明输出依赖于隐藏状态吗？
   :exlabel:`ex_interactive-development-out-of-order`

1. **干净运行的局限。** 重启并全部运行会在一个全新的内核中重放文档，但仍是在同一台机器上。考虑五个在作者机器上通过此项检验的 notebook：
   (i) 一个单元在 `features.npy` 存在时加载它，否则计算它，而计算分支有一个 bug，且 `features.npy` 不在仓库中；
   (ii) 一个包是由某个后来被删除的单元安装的；
   (iii) 一个单元读取 `/home/alice/data/train.csv`；
   (iv) 一个单元读取一个由启动 JupyterLab 的 shell 设置的环境变量；
   (v) 一段正文引用了某个单元用未播种的随机生成器算出的精度。
    1. 对每个 notebook，描述一个下载它的读者会遇到什么。
    1. 假设改为在一台全新机器上、在由锁文件新建的环境中、从仓库的全新克隆开始自顶向下执行该 notebook。这能抓住五种失败中的哪几种？对仍然残留的失败，各给出一个能抓住它的检查。

1. [code] **先用后定义检测器。** ● 重启并全部运行只有通过执行 notebook 才能发现乱序依赖。而静态检查不必运行就能读出问题。
    1. 编写一个函数，读取一个 `.ipynb` 文件，报告每个满足如下条件的名字：某代码单元读取了它，更早的单元和内建名称都没有绑定它，而更晚的单元绑定了它。在用 `ast` 解析单元之前，先用 `IPython.core.inputtransformer2.TransformerManager` 把 `%timeit` 之类的魔法命令转换成 Python。在练习 :exref:`ex_interactive-development-out-of-order` 的 notebook 上测试该函数。
    1. 函数体在函数被调用时运行，而不是在它被定义时。构造一个 notebook，使你的检测器因此误报；再构造一个，使它漏报一次真实的失败。修复误报。
    1. 再加入两种警告：一个单元在更早的单元已读取某名字之后又绑定了它；以及一个单元读取并重新绑定同一个名字（例如 `pixels = pixels / 255`）。这两种警告各自针对练习 :exref:`ex_interactive-development-out-of-order`a 中的哪类失败、以及反复原地执行单元的哪类失败？
       任一种警告能区分无害情形与有害情形吗？
   :exlabel:`ex_interactive-development-use-before-define`

1. [code] **工作进程。** ● Python 的 `multiprocessing` 以三种方式之一启动工作进程：`fork` 复制父进程，`spawn` 在全新的解释器中启动每个工作进程，`forkserver` 则从一个本身全新启动的服务器进程为每个工作进程分叉。无论哪种方式，进程池都会用 `pickle` 把每个任务（包括要调用的函数）发送给工作进程。带工作进程的数据加载器依赖同一机制。
    1. 在 notebook 的一个单元里定义返回 `i * i` 的 `square(i)`。在另一个单元里，对你系统支持的每种方式，在 `with multiprocessing.get_context(method).Pool(2) as p:` 内运行 `p.map(square, range(4))`。如果某个单元迟迟不返回，中断内核。每种方式各发生什么？错误信息出现在哪里？
    1. 从 `pickle` 为函数保存了什么、以及 notebook 在哪个模块中定义函数这两个角度解释上述行为。
    1. 本书的构建：Python 3.12 在 Linux 上用 `fork` 启动工作进程，在 macOS 和 Windows 上用 `spawn`。Python 3.14 把 Linux 上的默认值改成了 `forkserver`。请重构 notebook，使进程池在每种启动方式下都能工作。

1. [code] **异步加速器计时。** ● 考虑在 GPU 上以 16 位格式计算两个 $8192 \times 8192$ 矩阵的乘积：GPU 支持时用 bf16；在免费 Colab 和 Kaggle 档位的 T4 与 P100 上用 fp16（见 :numref:`sec_hosted_notebooks`），它们没有 bf16 单元。如果你的机器上没有这样的 GPU，就使用其中一个免费 GPU。
    1. 按 GPU 数据表为该格式列出的稠密吞吐量，计算该乘积所需的时间；对 RTX 4090，则按 :numref:`tab_gpu_specs` 中它的条目计算。
    1. 用 `time.perf_counter()` 计时一次调用，一次在计时器停止前做设备同步，一次不做。两次测量都要在计时器启动前同步，并排除第一次调用。哪次测量与 (a) 一致？另一次意味着什么吞吐量？
    1. 单独对第一次调用计时，并解释它为什么与后续调用不同。
    1. 用 `%timeit` 对未同步的乘积计时，它会把该乘积连续运行多次。结果落在 (b) 中两次测量的何处，为什么？

1. **共享的 GPU 服务器。** ● 一台远程服务器上的多个用户各自以
   `uv run --no-sync jupyter lab --no-browser --ip 127.0.0.1 --port 8888` 启动 JupyterLab，并用 `ssh -N -L 8888:127.0.0.1:8888 myserver` 从各自的笔记本连接。
    1. 谁能连接到监听该机器 `127.0.0.1` 的服务器？是什么在保护你的内核？找到你的运行中服务器在磁盘上记录 token 的位置，以及哪些用户能读取该文件。
    1. 当第二个用户运行同样的命令时，你的服务器已占用端口 8888。Jupyter 默认会接着尝试附近的多达 50 个其他端口。第二个用户的隧道通向哪里？该用户在浏览器里会看到什么？第二个用户如何找到自己的服务器所监听的端口？
    1. 在你的笔记本上，你已在用的本地 JupyterLab 在你打开隧道时已监听端口 8888。默认情况下 `ssh` 在无法绑定本地端口时只给出警告并继续运行。浏览器在 `http://127.0.0.1:8888` 上到达的是什么？单元格 `#interactive-development-identity` 在笔记本上和服务器上都把主目录打印为 `~`。哪个检查能区分这两台机器？
    1. 编写一个连接流程，把 (b) 和 (c) 中的每次冲突都变成一个你能注意到的错误。

[讨论区](https://d2l.discourse.group/t/36841)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §39.1]{.kicker}

Notebooks: Local Interactive Development, Kernel State, and Remote GPUs<br>**document vs. kernel · out-of-order state · restart & run all · uv lock files · debugging & timing · SSH tunneling**
:::
:::

::: {.slide title="为什么交互式 notebook 创造了新的失败模式"}
[Motivation]{.kicker}

::: {.cols .vc}
::: {.col}
- **交互式状态为何强大：** 在逐单元迭代模型层与绘图的同时，让一个数 GB 的数据集常驻 RAM 或显存。
- **持久状态为何危险：** 变量绑定的寿命长于创建它们的单元——编辑或删除一个单元，并不会把它在内存中的副作用一并抹去。
- **核心纪律：** 逐单元交互式探索，但始终通过在全新内核中按阅读顺序重放整个文档来验证。
:::

::: {.col .fig .big}
@fig:ch39-tools-script-vs-notebook
:::
:::
:::

::: {.slide title="文档 vs. 内核：两种不同的顺序"}
[The Execution Model]{.kicker}

notebook 由两个截然不同的部分组成，它们的状态可能在编辑过程中发生分歧：

::: {.cols .vc}
::: {.col}
- **文档（`.ipynb` / `.md`）：** 按自上而下的顺序存储正文、代码单元和已保存的输出——这是你阅读、分享和提交到 Git 的东西。
- **内核（存活进程）：** 按执行历史（`In [1]`、`In [2]`、$\dots$）保存已导入的模块、张量、PRNG 状态、打开的文件和 GPU 分配。
- **经典的乱序 bug：** 先运行数据加载单元、之后在其*上方*插入模型单元，在存活内核中没问题（`data` 已存在），但在一次全新的自上而下运行中以 `NameError` 失败。
:::

::: {.col .fig}
![](../img/tools-kernel-state.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="文档顺序的状态与执行计数器"}
[State Dependencies]{.kicker}

当依赖严格沿阅读顺序向下流动时，跨单元状态是良性的：

::: {.cols}
::: {.col}
- **向下的数据流：** 第一个单元播种 NumPy 生成器并绑定 `samples`；第二个单元计算 `float(samples.mean())`。
- **执行计数器（`In [k]`）：** 记录内核启动以来的顺序编号——它们是历史 breadcrumbs，不是依赖图。
- **防御性的单元结构：** 保持单元聚焦，把纯函数定义与有状态的实验调用分开，并显式传递张量，而不是跨单元修改全局变量。
:::

::: {.col}
@interactive-development-hidden-state-a

@interactive-development-hidden-state-b
:::
:::
:::

::: {.slide title="隐藏内核状态的三种类型"}
[Reproducibility Hazards]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 乱序 / 重复执行的单元：** 运行下方单元（`lr = 1e-4`）后重新运行上方训练单元，会在全新的自上而下重放中造成静默的数值漂移（`lr = 1e-2`）。
- **2. 原地自改写：** 交互式地把 `pixels = pixels / 255` 运行两次，数据被缩放 $1/255^2$，而干净运行只是 $1/255$。
- **3. 删除或运行后编辑的单元：** 在内存中留下陈旧变量（重放时报 `NameError`），或显示与已保存输出不再匹配的代码。
:::

::: {.col .fig .big}
@fig:ch39-tools-hidden-state-types
:::
:::
:::

::: {.slide title="黄金法则：重启内核并运行全部单元"}
[Verification]{.kicker}

::: {.cols .vc}
::: {.col}
- **重启并全部运行能抓住什么：** 终止 Python 进程、释放全部 RAM/显存，并抓住先用后定义的 `NameError`、双重原地改写和陈旧的未执行编辑。
- **本地干净运行仍然漏掉的：** 未提交的本地缓存文件（`features.npy`）、硬编码的个人路径（`/home/alice/...`）和未播种的随机生成器。
:::

::: {.col .fig .big}
@fig:ch39-tools-restart-run-all
:::
:::
:::

::: {.slide title="用 uv 锁文件构建确定性的本地环境"}
[Local Setup]{.kicker}

::: {.cols .vc}
::: {.col}
- **精确锁同步（`uv pip sync pylock.*.toml`）：** 安装被固定的依赖，并移除可能遮蔽导入的多余包。
- **锁定启动（`uv run --no-sync jupyter lab`）：** 启动 JupyterLab 而不重新解析或更动已锁定的 `.venv`。
- **服务器 vs. 内核：** 始终核实 notebook 选中的内核确实指向 `.venv/bin/python`。
:::

::: {.col .fig .big}
@fig:ch39-tools-uv-lock-flow
:::
:::
:::

::: {.slide title="内核身份与工作目录自检"}
[Environment Audit]{.kicker}

在运行实验或调试导入错误之前，先在 notebook 顶部执行一个简短的一致性检查：

::: {.cols .vc}
::: {.col}
- **核实 `sys.executable`：** 确认当前 notebook 内核确实指向锁定虚拟环境内的 Python 解释器，而不是某个全局系统 Python。
- **核实 `os.getcwd()`：** 确认工作目录，使相对数据路径（`../data`）能正确解析。
- **保护隐私的输出：** 把主路径替换为 `~` 并只打印 `os.path.basename`，避免把个人用户名泄露进提交的 notebook 输出。
:::

::: {.col .fig}
@interactive-development-identity
:::
:::
:::

::: {.slide title="在 JupyterLab 中高效工作"}
[Editor Workflow]{.kicker}

::: {.cols .vc}
::: {.col}
- **中断（`I, I`）vs. 重启（`0, 0`）：** 中断停止卡死的循环并保留堆栈供检查；重启抹去 Python 状态并释放 GPU 显存。
- **当心被遗弃的 GPU 内核：** 关闭浏览器标签页**并不会杀死它的内核进程**——一个被遗忘的 notebook 标签页可以无限期占据 10–20 GB 显存。
- **Running 面板巡检：** 在 **Running Terminals and Kernels** 侧边栏中显式关闭空闲内核。
:::

::: {.col .fig .big}
@fig:ch39-tools-orphaned-kernels
:::
:::
:::

::: {.slide title="从 notebook 到模块：在 VS Code 中扩展"}
[Project Architecture]{.kicker}

::: {.cols .vc}
::: {.col}
- **把可复用逻辑与叙事分开：** 把经过测试的数据加载器、模型类和损失函数移入 `.py` 模块，把 notebook 留给叙事、绘图和消融实验。
- **为什么 `.py` 模块能修复 `DataLoader(num_workers > 0)`：** `spawn`（macOS/Windows）和 `forkserver`（Python 3.14+ Linux）下的工作进程按模块路径导入函数，遇到 notebook `__main__` 中的定义会失败。
:::

::: {.col .fig .big}
@fig:ch39-tools-notebook-to-module
:::
:::
:::

::: {.slide title="用 %debug 进行事后调试" only="pytorch"}
[Diagnosing Failures]{.kicker}

::: {.cols .vc}
::: {.col}
- **即时事后检查：** 当一个单元抛出异常时，在下一个单元里运行 `%debug`，`ipdb` 会直接在失败的栈帧中打开，所有局部张量仍在内存中。
- **可视化断点：** 直接在 JupyterLab 或 VS Code 单元内设置行断点，逐步检查张量形状和 `NaN`。
- **避免宽泛的 `try / except`：** 捕获并打印 "failed" 会销毁 `%debug` 所需的栈帧。
:::

::: {.col .fig .big}
@fig:ch39-tools-postmortem-debug@pytorch
:::
:::
:::

::: {.slide title="用 %debug 进行事后调试" only="jax"}
[Diagnosing Failures]{.kicker}

::: {.cols .vc}
::: {.col}
- **即时事后检查：** 当一个单元抛出异常时，在下一个单元里运行 `%debug`，`ipdb` 会直接在失败的栈帧中打开，所有局部张量仍在内存中。
- **可视化断点：** 直接在 JupyterLab 或 VS Code 单元内设置行断点，逐步检查张量形状和 `NaN`。
- **避免宽泛的 `try / except`：** 捕获并打印 "failed" 会销毁 `%debug` 所需的栈帧。
:::

::: {.col .fig .big}
@fig:ch39-tools-postmortem-debug@jax
:::
:::
:::

::: {.slide title="用 %debug 进行事后调试" only="tensorflow"}
[Diagnosing Failures]{.kicker}

::: {.cols .vc}
::: {.col}
- **即时事后检查：** 当一个单元抛出异常时，在下一个单元里运行 `%debug`，`ipdb` 会直接在失败的栈帧中打开，所有局部张量仍在内存中。
- **可视化断点：** 直接在 JupyterLab 或 VS Code 单元内设置行断点，逐步检查张量形状和 `NaN`。
- **避免宽泛的 `try / except`：** 捕获并打印 "failed" 会销毁 `%debug` 所需的栈帧。
:::

::: {.col .fig .big}
@fig:ch39-tools-postmortem-debug@tensorflow
:::
:::
:::

::: {.slide title="用 %debug 进行事后调试" only="mxnet"}
[Diagnosing Failures]{.kicker}

::: {.cols .vc}
::: {.col}
- **即时事后检查：** 当一个单元抛出异常时，在下一个单元里运行 `%debug`，`ipdb` 会直接在失败的栈帧中打开，所有局部张量仍在内存中。
- **可视化断点：** 直接在 JupyterLab 或 VS Code 单元内设置行断点，逐步检查张量形状和 `NaN`。
- **避免宽泛的 `try / except`：** 捕获并打印 "failed" 会销毁 `%debug` 所需的栈帧。
:::

::: {.col .fig .big}
@fig:ch39-tools-postmortem-debug@mxnet
:::
:::
:::

::: {.slide title="用 %timeit 做微基准测试与异步 GPU 陷阱"}
[Performance Measurement]{.kicker}

IPython 的 `%timeit` 魔法命令会自动预热并多次循环，以可靠地度量快速的主机端操作：

::: {.cols .vc}
::: {.col}
- **主机 vs. 加速器计时：** 对 CPU 数组（`values @ values`），`%timeit` 度量的是实际的算术完成时间。
- **异步 GPU 派发陷阱：** CUDA 和 XLA 的内核启动在把工作排入设备流后会*立即*把控制权交还 Python。
- **GPU 计时的三条规则：**
  1. 先预热，以排除 JIT/CUDA 编译。
  2. 在计时器停止前显式同步（`torch.cuda.synchronize()` 或 `.block_until_ready()`）。
  3. 每次基准测试都记下张量形状、dtype、设备名称和库版本。
:::

::: {.col .fig}
@interactive-development-timing
:::
:::
:::

::: {.slide title="跨进程层的远程 GPU 开发"}
[Remote Architecture]{.kicker}

你的浏览器或编辑器 UI、Jupyter 服务器、Python 内核和 GPU 不必位于同一台物理机器上：

::: {.cols .vc}
::: {.col}
- **解耦的架构：** 轻薄的笔记本只运行浏览器 UI 或 VS Code 客户端，而 notebook 服务器和内核直接执行在挂有 GPU 的远程工作站或云虚拟机上。
- **代码实际在哪里运行：** 张量和 GPU 内存属于**远程内核进程**。在 VS Code Remote SSH 中，选择 Python 解释器之前务必确认状态栏显示 **SSH**——本地笔记本内核看不到远程 GPU。
:::

::: {.col .fig}
![](../img/tools-remote-layers.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="通过 SSH 端口转发实现安全的远程访问"}
[Network & Multi-User Safety]{.kicker}

::: {.cols .vc}
::: {.col}
- **绝不绑定 `--ip 0.0.0.0`：** 任何能访问暴露出来的 Jupyter 端口的人都能以你的身份执行任意 shell 命令；始终绑定 `--ip 127.0.0.1` 并通过 SSH 隧道（`ssh -N -L`）访问。
- **远程与本地端口冲突：** 在共享服务器上，端口 `8888` 可能已属于某位同事（token 不匹配）或你自己笔记本上的本地服务器；使用独立的端口并加上 `-o ExitOnForwardFailure=yes`。
:::

::: {.col .fig .big}
@fig:ch39-tools-ssh-port-collisions
:::
:::
:::

::: {.slide title="概念检查：内核状态与远程计时"}
[Check Your Understanding]{.kicker}

思考这三个诊断性问题：

1. 一个保存下来的三单元 notebook 显示执行计数器 `In [3]`、`In [8]`、`In [9]`。这能证明输出不可复现吗？而计数器 `In [1]`、`In [2]`、`In [3]` 能保证可复现吗？
2. 你在 RTX 4090 上用 `time.perf_counter()` 计时一次 $8192 \times 8192$ 的 BF16 矩阵乘法，不做设备同步，观察到 $25\,\mu\text{s}$。为什么这在物理上不可能？
3. 把一份完成的 notebook 提交到 Git 之前，分享前检查清单上应该有哪五项检查？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 缺口（`3, 8, 9`）说明单元被重新运行或删除，这*提示*可能存在隐藏状态，但并不能证明输出有错；反过来，即使计数器是 `1, 2, 3`，若某单元在运行*之后*被编辑过，也**仍不保证可复现**。只有一次全新的**重启并全部运行**才能验证二者一致。
2. 一次 $8192^3$ 的矩阵乘法需要 $2 \times 8192^3 \approx 1.1 \times 10^{12}$ FLOPs。若只花 $25\,\mu\text{s}$，意味着 $44{,}000\text{ TFLOP/s}$（约为 4090 bf16 峰值 $165\text{ TFLOP/s}$ 的 $270$ 倍）——你测到的只是**主机侧的 CUDA 内核启动开销**，而不是 GPU 执行。
3. (i) 重启并全部运行；(ii) 无个人路径 / 未记录的下载；(iii) 清除输出中的密钥 / token；(iv) 削减嘈杂的进度日志；(v) 记录环境与硬件规格。
:::
:::

::: {.slide title="小结：可复现的交互式开发"}
[Key Takeaways]{.kicker}

::: {.cols .vc}
::: {.col}
- **可复现性与环境：** 始终执行**重启内核并运行全部单元**，用 `uv pip sync` 锁定依赖，并在第 1 个单元中核实 `sys.executable`。
- **资源与计时纪律：** 在 JupyterLab 的 **Running** 面板中关闭被遗弃的 GPU 内核，并在停止基准计时器之前同步 GPU 流。
- **远程安全：** 把 Jupyter 绑定到 `127.0.0.1`，并通过带 `ExitOnForwardFailure=yes` 的 SSH 隧道或 VS Code Remote SSH 连接。
:::

::: {.col .fig .big}
@fig:ch39-tools-notebook-checklist
:::
:::
:::
