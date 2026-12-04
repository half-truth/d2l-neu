# 贡献者指南
:label:`sec_developers_guide`

到目前为止，你已经运行过本书的许多 notebook，也许遇到过一句让你困惑的话、公式中一个位置颠倒的下标，或一个在更新版本的库下会失败的单元格。一处修改应当出现在该文本或代码出现的所有地方：网站上、PDF 中、每个框架的 notebook 里，以及引用同一单元格的那张幻灯片上。一行订正如何抵达所有这些地方？我们又如何知道它没有破坏任何东西？

本书的维护方式与开源软件相同。每个页面都来自版本控制之下的一个 Markdown 文件，构建系统从这些文件派生出其他一切，而当它触及的 notebook 都能执行、站点能渲染时，这项修改就准备好接受评审了。我们将描述构建过程、用于提出修改的 Git 工作流、编码智能体的可选用法，以及一项修改必须通过的检查。任何文档必须能够运行的机器学习仓库都会遇到同样的关切。

## 构建过程

### 单一来源，多种产物

每个小节都保存在一个 Markdown 文件中；本节就是 `chapter_appendix-tools-for-deep-learning/developers-guide.md`。构建过程从这些源文件派生出其他一切：

```text
chapter_*/*.md              source of truth (edit these)
├── chapter_*/*.qmd         generated Quarto input → HTML site and PDFs
├── _notebooks/<fw>/...     generated Jupyter notebooks, one set per framework
├── _slides/<fw>/...        generated lecture slides
└── d2l/*.py                generated d2l library, from the #@save blocks
outputs/<fw>/...            executed outputs, captured from _notebooks/, committed
```

这一设计有三个实际后果：

* **永远不要编辑生成文件。** 对 `.qmd` 或 `.ipynb` 的编辑会在下一次构建时被销毁。请编辑 `.md` 源文件并重新生成。
* **框架标签共存于一个文件。** 标记为 `%%tab pytorch` 的代码块只出现在 PyTorch 视图中；未打标签的 Python 块则出现在该文件的每个 notebook 中。源文件会为至少有一个块打过标签的每个框架各生成一个 notebook，而没有打标签块的文件只生成一个 PyTorch notebook。于是，一个源文件最多生成四个必须都能执行的 notebook。基础篇、图像模型篇、深度学习数学篇和深度学习工具篇的章节包含全部四个框架；进阶篇的章节包含 PyTorch 和 JAX（其中 :numref:`chap_reinforcement_learning` 仅 PyTorch），语言模型篇的章节仅包含 PyTorch。
* **单元格身份是稳定的。** 每个 Python 块都带有一个永久 ID（由 `tools/add_cell_ids.py` 分配），使得幻灯片、执行输出和框架视图能够在重命名和移动之后仍然引用同一个单元格。

源文件采用 Markdown 而非 notebook，是出于版本控制的考虑。`.ipynb` 文件是混合了代码、输出、执行计数和编辑器元数据的 JSON，因此对一个单词的修改加上一次重跑会改变该单词之外的许多行；而 Markdown 的 diff 只显示改动的正文和代码。执行输出单独存储，只有在产生它们的代码、其使用的库代码或框架版本发生变化时才会重新采集。

你在整本书中导入的 `d2l` 库也是以同样的方式生成的。`make lib` 把每个标记了 `#@save` 的块提取到各框架模块 `d2l/torch.py`、`d2l/tensorflow.py`、`d2l/jax.py` 和 `d2l/mxnet.py` 中。在讲授某函数的地方做的修复，在重建之后会传播到后面所有章节，这正是这些文件顶部都带有“请勿直接编辑”横幅的原因。:numref:`sec_hosted_notebooks` 的 Colab 和 Kaggle notebook 同样是生成的，放在一个单独的分支 `notebooks` 上，它从源文件重建，从不手工编辑。

### 仓库布局

仓库的顶层保存源文件、构建入口点，以及解释它们的文档：

```text
d2l-neu/
├── chapter_*/            source Markdown, one directory per chapter
├── img/                  figures; illustrative SVGs come from tools/gen_*_figures.py
├── d2l/                  the generated d2l library
├── outputs/              committed store of executed notebook outputs
├── tools/                build scripts (preprocessing, notebooks, slides, audits)
├── docs/                 build-system documentation, writing and code guides
├── Makefile, make/       entry point: make html, make lib, make capture-outputs ...
├── bootstrap.sh          one-time setup of a fresh clone
└── CLAUDE.md             build summary, written for coding agents
```

在一个全新的克隆上，`./bootstrap.sh` 会安装 Git LFS（它存储已提交输出中的图像），拉取这些图像，并创建 `.venv-build`，即承载 Quarto 的环境。此后，`make html` 就能在没有 GPU 的笔记本电脑上从已提交的输出渲染整个站点；执行 notebook 是单独的一步。Makefile 需要 GNU Make 4.3 或更新版本，macOS 只能通过额外安装来提供它（例如 MacPorts 的 `gmake`）。`make help` 列出所有 target，`docs/build-system.md` 对它们进行解释。

## Git 基础

对本书的每项修改都以你自己仓库副本中某个分支上的 Git 提交的形式流转。如果你已经在日常使用 Git，可以跳过本节。首先，创建那个副本：在[仓库页面](https://github.com/smolix/d2l-neu)上点击 **Fork**，然后克隆你的 fork，并为你的修改创建一个分支：

```bash
git clone https://github.com/<your-username>/d2l-neu.git
cd d2l-neu
git switch -c fix-typo-in-attention    # a branch per change
```

编辑源 `.md` 文件，然后记录并发布修改：

```bash
git status                  # what changed?
git diff                    # show the exact edits
git add chapter_attention/attention-scoring.md
git commit -m "Fix transposed subscript in attention equation"
git push -u origin fix-typo-in-attention
```

GitHub 会主动提出打开一个*拉取请求*（pull request）：也就是你的分支，作为合并提议，附带给维护者评审和评论的 diff。（[`gh` 命令行工具](https://cli.github.com/)用 `gh pr create` 做同样的事情。）小而专注的拉取请求比横跨多章的修改更容易评审。

## 编码智能体

编码智能体是一种能阅读仓库、编辑文件并运行命令的语言模型。它适合有边界的任务：找到某个函数的定义位置、把一次机械性的修改传播到各框架变体，或者运行检查并阅读其失败输出。使用它是可选的，而且它的修改需要与任何人的修改同样的评审。本仓库的三个性质使这样的帮助切实可行：

* **构建过程有文档。** `CLAUDE.md` 和 `docs/` 告诉智能体如何重新生成、执行和渲染各产物。同样的说明也服务于人类贡献者。
* **验证是可执行的。** 一项修改是否成立，取决于 notebook 能否在其拥有的每个框架中从头到尾执行、已提交输出的审计能否通过、页面能否渲染。智能体可以运行"编辑—重新生成—执行—检查失败"的循环，但最终 diff 和检查产生的证据都要由贡献者来评审。
* **繁琐的部分是机械的。** 保持各框架实现同步、检查每个 `:numref:` 都能解析、重新生成图——这些多文件任务智能体可以完成，而人可以评审。

一条有效的指令要说明修改内容和验证方式，例如："动量一节的等高线图轴标错了；改正源文件并重跑受影响的 notebook。"要评审两种失败模式。智能体可能会像新手一样编辑生成文件，除非项目文档对此发出警告（我们的文档有）。而且，被要求让某个失败的检查通过的智能体，可能会削弱检查或代码本身，而不是修好根因：一个重新跑通的 notebook 可能不再教正确的东西。

## 提交修改
:label:`sec_how_to_contribute`

贡献的规模从一行订正到全新代码不等，检查项也随修改的规模而增长。一行的修复甚至不需要本地检出：在 GitHub 上打开源文件，按下编辑（铅笔）按钮即可。GitHub 会提出 fork 仓库，编辑完成后它会引导你完成提交并一路走到拉取请求，全程都在浏览器里。

对于代码和内容修改，请克隆、建分支并编辑源 `.md` 文件。用 `tools/lint_source.py` 检查被编辑的文件，它能捕获不平衡的 tab 与幻灯片标记、重复的单元格 ID，以及无法附加的公式标签；加上 `--corpus` 它还会检查每个交叉引用都指向一个存在的标签。然后重新执行该修改触及的每个 notebook，把它的输出复制进已提交的存储，并渲染站点：

```bash
make venv-pytorch                                     # once per framework
make -B _notebooks/pytorch/<chapter>/<file>.executed  # repeat per framework
make capture-outputs FILES=<chapter>/<file>.md
make html
```

如果你编辑了带有 `#@save` 的代码，请先用 `make lib` 重建库，然后再执行任何 notebook。使用被改符号的其他小节的 notebook 也会随之变陈旧，`make audit-outputs` 会把它们列出来。没有 GPU 的笔记本电脑无法重新执行 GPU notebook；`make html` 遇到这种 notebook 时会给出警告而不是停止，拉取请求中应指明哪些 notebook 仍需要 GPU 运行。新的正文遵循 `docs/writing-guide.md`，新的代码遵循 `docs/code-guide.md`。

如果你更喜欢编辑 notebook 而非原始 Markdown，`.vscode-extension/` 中的 VS Code 扩展（其 README 说明了如何构建和安装）会用预选好的正确内核打开当前小节生成的 notebook，在框架视图之间切换，实时预览幻灯片，并用一条命令重新执行和采集 notebook。它在 notebook 中做出的编辑会被写回 Markdown 源文件，因此被编辑的永远不会是生成文件。`make kernels` 注册它所使用的 Jupyter 内核。

无论走哪条路，当一项修改在它触及的每个框架中都能从全新状态干净地执行，并且被改动的始终是源文件而绝非生成文件时，它就准备好了。

## 小结

每节一个的 Markdown 源文件生成网站、PDF、各框架 notebook、幻灯片和 `d2l` 包，而执行输出单独保存在版本控制之下，生成文件从不手工编辑。把正文和代码保存在纯 Markdown 中带来干净到行的 Git diff，使得一本拥有 600 多个 notebook 的书依然易于评审和维护。每项贡献都遵循同一个循环：fork 仓库、创建专注的分支、编辑 `.md` 源文件、通过 lint、重执行触及的 notebook、采集输出和渲染来验证，然后打开一个小型拉取请求。由于构建规则有文档、验证可执行，编码智能体能够自动化大量机械性的多框架工作，而人类贡献者负责评审并对结果承担职责。

## 练习

1. **框架标签。** 一个源文件恰好包含五个代码块，顺序如下：(1) 标记为 `%%tab pytorch` 的块，运行 `import torch` 和 `x = torch.arange(6.0)`；(2) 标记为 `%%tab jax` 的块，运行 `import jax.numpy as jnp` 和 `x = jnp.arange(6.0)`；(3) 未打标签的块 `y = x * 2`；(4) 标记为 `%%tab pytorch` 的块，运行 `x[0] = 10.0`；(5) 未打标签的块 `print(y.sum(), x.sum())`。
    1. 构建过程会从这个文件生成哪些 notebook？每个 notebook 包含哪些块？各自打印什么？
    1. 一位贡献者删除了块 (4) 的标签，使每个框架都运行它。现在哪个 notebook 会失败，报什么错误？请用带标签的块替换块 (4)，使两个 notebook 打印相同的值。
    1. 你在生成的 PyTorch notebook 中编辑了块 (3)，VS Code 扩展把这次编辑写回了源文件。这次编辑会改变哪些 notebook？提交之前你必须运行其中的哪些？
   :exlabel:`ex_developers-guide-framework-tabs`

1. **陈旧的输出。** 已提交的存储把一个 notebook 的输出保存在 `outputs/<fw>/<chapter>/<stem>.json` 中，按产生它们的单元格的 ID 归档。每个输出附带一个指纹：该单元格的代码以及 notebook 中它之前所有代码单元格的代码的哈希，其中每一行的行尾空白都被去除。对整个 notebook，存储还会记录所安装框架的版本（去掉本地构建标签，如 `torch==2.11.0` 而非 `torch==2.11.0+cu128`），以及该小节代码提到的每个符号 `d2l.X` 的库块及其后续使用的块的哈希。当这些值中任何一个与当前源文件和环境不再匹配时，输出即为陈旧。审计工具 `tools/audit_outputs.py`（`make html` 在渲染站点前运行它）把陈旧的图像报告为警告，并在出现陈旧的文本输出时终止构建，除非该 notebook 需要的 GPU 多于主机所拥有的。
    1. 一个小节有十个代码单元格，它的每个框架变体都调用 `d2l.Trainer`。下列每次编辑之后，哪些框架中的哪些输出会变陈旧：(i) 修复一段落中的错别字；(ii) 修复第三个代码单元格（无标签）注释中的错别字；(iii) 去除每行的行尾空格；(iv) 第五和第六个代码单元格互换；(v) 另一小节一个未打标签的 `#@save` 单元格中 `Trainer` 某方法的文档字符串被修改；(vi) PyTorch 从 2.11.0 升级到 2.12.0；(vii) PyTorch 2.11.0 在 macOS 上安装的是 CPU 版而非 Linux 的 CUDA 版？
    1. (a) 中哪些陈旧标记所指向的输出不可能已经改变？(vii) 会让哪种真实的输出变化漏检？为什么这些规则同时容忍这两类错误？
    1. 当一次全新运行打印的内容与已存储的输出不同时，为什么构建过程不据此宣布输出陈旧？
   :exlabel:`ex_developers-guide-stale-outputs`

1. [code] **重复的定义。** `make lib` 按书中顺序收集所有小节的 `#@save` 块。当多个块定义了同一个函数或方法时，库只保留其中一个。方法 `Trainer.prepare_batch` 定义在 :numref:`sec_oo-design` 的未打标签单元格 `#linear-regression-scratch-training-1` 中（每个框架都运行它），并再次（带设备支持地）定义在 :numref:`sec_use_gpu` 的单元格 `#gpus-devices-memory-the-trainer-now-with-devices-1` 的各框架变体中。
    1. 在未打标签定义的函数体和带设备感知的那个定义的 PyTorch 变体中各加一行注释，运行 `make lib`，然后在 `d2l/torch.py` 中搜索这两条注释。哪条注释留了下来？这揭示了什么规则？
    1. 当 :numref:`sec_oo-design` 的 PyTorch notebook 开始时，`d2l.Trainer.prepare_batch` 持有哪个定义？在它的单元格 `#linear-regression-scratch-training-1` 运行之后呢？
    1. 为什么构建过程保留最后一个定义而非第一个？
    1. 一位贡献者修改了带设备感知的 PyTorch `prepare_batch`，使其还把每个批次都转换为 16 位浮点数。哪些小节的 PyTorch notebook 可能打印出不同的结果：按书中顺序在 :numref:`sec_use_gpu` 之前的，之后的，还是两者都有？
   :exlabel:`ex_developers-guide-duplicate-definitions`

1. [extended] **数据流陈旧性。** ●● 练习 :exref:`ex_developers-guide-stale-outputs` 的指纹把从第一个被编辑单元格起的每个单元格都标记为陈旧。数据流规则只标记那些直接或通过其他单元格读取了被编辑单元格所绑定名字的单元格。:numref:`sec_interactive_development` 中练习 :exref:`ex_interactive-development-use-before-define` 的检测器已经提取了每个单元格绑定和读取的名字。
    1. 用 `make notebooks-pytorch` 生成 PyTorch notebook，并为每个代码单元格提取它绑定和读取的名字。对每个单单元格编辑，计算数据流规则标记为陈旧的单元格，以及必须运行以重算它们的单元格（包括陈旧单元格依赖的每个更早的单元格）。报告在两种规则下，每章被标记为陈旧的单元格的平均比例和必须运行的平均比例。
    1. 在书中找出这样的单元格：经过它们的编辑在不绑定后续单元格所读名字的情况下改变了后续输出，例如通过随机数生成器的状态。书的 notebook 还使用了哪些这类通道？
    1. :citet:`Macke.Gong.Lee.ea.2021` 在 notebook 运行时记录这类依赖，而不是从源文件读取。(b) 的通道中哪些是运行时追踪器能观测到的？哪些对它保持不可见？
    1. 你会用你的规则替换构建的前缀规则吗？答案要基于 (a) 的节省和 (b) 的失效来论证。
   :exlabel:`ex_developers-guide-dataflow-staleness`

1. [code] **噪声下的二分。** ●● `git bisect` 用二分查找找出引入故障的提交：它检出已知好提交与已知坏提交之间的中点提交，对该提交的一次测试将区间减半。训练模型的测试是有噪声的。假设某个 notebook 的检查"验证准确率不低于 0.9"在第一个坏提交 $k$ 之前的每个提交上以概率 $p = 0.9$ 通过，在 $k$ 及其后的每个提交上以概率 $q = 0.3$ 通过，各次运行之间相互独立。提交 0 已知为好，提交 64 已知为坏，$k$ 在 $\{1, \ldots, 64\}$ 上均匀分布。
    1. 每次测试只运行一遍时，`git bisect` 指认 $k$ 的概率是多少？
    1. 把每个测试重复 $m$ 遍，当通过次数达到阈值时判定该提交为好。求使指错提交的概率不超过 5% 的最小 $m$ 及其阈值。这次搜索要运行多少遍？
    1. 概率二分算法在故障位置上维护一个后验分布，在其中位数处测试，并在每次运行后用贝叶斯规则更新后验 :cite:`Frazier.Henderson.Waeber.2019`。以 $k$ 上的后验和由 $p$、$q$ 给出的似然来模拟它，直到后验在某个提交上达到 0.95。为什么在中位数处测试可能在离散的提交集合上停止取得进展？改变测试提交的选择来修正这一点，并比较平均运行次数和错误率与 (b) 的结果。
    1. 把一次运行视为从 $\{\text{good}, \text{bad}\}$ 到 $\{\text{pass}, \text{fail}\}$ 的信道，计算其容量 $C = \max_{p(x)} I(X; Y)$，即在所有输入分布上输入与输出之间最大的互信息（:numref:`sec_mdl-mutual-information`）。即使测试是自适应选择的，每次运行也至多揭示关于 $k$ 的 $C$ 比特。Fano 不等式指出，由各次运行计算出的估计 $\hat k$（错误概率 $P_e = P(\hat k \neq k)$）满足 $H_b(P_e) + P_e \log_2 63 \geq H(k \mid \text{runs})$，其中 $H_b$ 是二元熵。用它对任何以至少 0.95 的概率指认 $k$ 的策略的平均运行次数给出下界。(c) 距这个下界有多近？
   :exlabel:`ex_developers-guide-noisy-bisection`

[Discussions](https://d2l.discourse.group/t/36848)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §39.8]{.kicker}

贡献者指南：单一来源 Markdown 构建、框架标签与 Git 工作流<br>**Markdown 为唯一事实来源 · 多框架标签 · #@save 库生成 · 输出指纹 · lint 与审计 · Git PR 工作流**
:::
:::

::: {.slide title="D2L 为什么以 Markdown 作为单一事实来源"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **为什么原生 `.ipynb` 文件在 Git 中表现糟糕：** 嵌套 JSON 混杂了正文、代码、base64 PNG 和执行计数——一个词的修改加上运行一个单元格会改动 500 多行，并导致持续的合并冲突。
- **单一来源 Markdown（`chapter_*/*.md`）：** 纯粹人类可读的 Markdown 带来 1 行级别的 Git diff，而执行过的单元格输出单独存放在 `outputs/<fw>/*.json` 中。
:::

::: {.col .fig .big}
@fig:ch39-tools-ipynb-vs-markdown
:::
:::
:::

::: {.slide title="一个源文件，五种派生产物"}
[构建流水线]{.kicker}

::: {.cols .vc}
::: {.col}
- **黄金法则：** 只编辑 `chapter_*/*.md`（绝不编辑 `_notebooks/`、`*.qmd`、`_slides/` 或 `d2l/*.py`）。
- **确定性扇出：** 构建过程拼接 `outputs/<fw>/*.json`，并自动派生出 HTML 网站、PDF、各框架的 `.ipynb` notebook、Reveal.js 幻灯片和 `d2l` 包。
:::

::: {.col .fig .big}
@fig:ch39-tools-single-source-fanout
:::
:::
:::

::: {.slide title="多框架标签与 Notebook 生成"}
[跨框架一致性]{.kicker}

::: {.cols .vc}
::: {.col}
- **带标签（`%%tab <fw>`）与未打标签的单元格：** 带标签的单元格只路由到其指定的框架；**未打标签**的 Python 单元格是共享的，会在该文件生成的**每一个**框架 notebook 中执行。
- **共享单元格纪律：** 编辑一个未打标签的单元格需要为文件中的所有框架重新执行并采集输出（进阶篇章节中为 `pytorch` 和 `jax`）。
:::

::: {.col .fig .big}
@fig:ch39-tools-framework-tab-routing
:::
:::
:::

::: {.slide title="永久单元格 ID 与 #@save 库流水线"}
[代码身份与复用]{.kicker}

::: {.cols .vc}
::: {.col}
- **永久单元格 ID（`#sec-slug-k`）：** 由 `tools/add_cell_ids.py` 分配，作为 `outputs/<fw>/` 中已提交输出和幻灯片引用（`@cell-id`）的键，在正文编辑中保持稳定。
- **`#@save` 库提取器（`make lib`）：** 按书中顺序把各章扫描进 `d2l/*.py`，遵循**最后定义者胜**规则（例如 `d2l` 中 §{sec_use_gpu} 的 GPU `Trainer` 覆盖 §{sec_oo-design} 的 CPU `Trainer`，而 §{sec_oo-design} 运行其 notebook 内自己的定义）。
:::

::: {.col .fig .big}
@fig:ch39-tools-cell-id-and-save
:::
:::
:::

::: {.slide title="仓库布局与全新克隆引导"}
[开发者环境搭建]{.kicker}

::: {.cols .vc}
::: {.col}
- **一次性 `./bootstrap.sh`：** 拉取 Git LFS 图像资产，并创建带有 Quarto 和 Python 构建工具的 `.venv-build`。
- **无 GPU 的本地 HTML 构建（`gmake html`）：** 把 `outputs/<fw>/*.json` 中已提交的输出拼接到 `.qmd` 文件中，几秒内即可在任何笔记本电脑上渲染出交互式网站和幻灯片（需要 GNU Make $\ge 4.3$）。
:::

::: {.col .fig .big}
@fig:ch39-tools-bootstrap-pipeline
:::
:::
:::

::: {.slide title="输出指纹如何检测陈旧 Notebook" only="pytorch"}
[可复现性审计]{.kicker}

::: {.cols .vc}
::: {.col}
- **每个输出 JSON 三个哈希：** (1) 逐单元格的**前缀代码哈希**（单元格 $1\dots k$，去除行尾空格），(2) **公开的框架版本**（去除本地构建标签），(3) **传递的 `d2l.X` 符号哈希**。
- **精准失效：** 编辑正文导致 0 个陈旧单元格；编辑单元格 $k$ 把单元格 $k\dots n$ 标记为陈旧；编辑某个 `#@save` 辅助函数只使调用它的下游 notebook 陈旧。
:::

::: {.col .fig .big}
@fig:ch39-tools-output-fingerprint@pytorch
:::
:::
:::

::: {.slide title="输出指纹如何检测陈旧 Notebook" only="jax"}
[可复现性审计]{.kicker}

::: {.cols .vc}
::: {.col}
- **每个输出 JSON 三个哈希：** (1) 逐单元格的**前缀代码哈希**（单元格 $1\dots k$，去除行尾空格），(2) **公开的框架版本**（去除本地构建标签），(3) **传递的 `d2l.X` 符号哈希**。
- **精准失效：** 编辑正文导致 0 个陈旧单元格；编辑单元格 $k$ 把单元格 $k\dots n$ 标记为陈旧；编辑某个 `#@save` 辅助函数只使调用它的下游 notebook 陈旧。
:::

::: {.col .fig .big}
@fig:ch39-tools-output-fingerprint@jax
:::
:::
:::

::: {.slide title="输出指纹如何检测陈旧 Notebook" only="tensorflow"}
[可复现性审计]{.kicker}

::: {.cols .vc}
::: {.col}
- **每个输出 JSON 三个哈希：** (1) 逐单元格的**前缀代码哈希**（单元格 $1\dots k$，去除行尾空格），(2) **公开的框架版本**（去除本地构建标签），(3) **传递的 `d2l.X` 符号哈希**。
- **精准失效：** 编辑正文导致 0 个陈旧单元格；编辑单元格 $k$ 把单元格 $k\dots n$ 标记为陈旧；编辑某个 `#@save` 辅助函数只使调用它的下游 notebook 陈旧。
:::

::: {.col .fig .big}
@fig:ch39-tools-output-fingerprint@tensorflow
:::
:::
:::

::: {.slide title="输出指纹如何检测陈旧 Notebook" only="mxnet"}
[可复现性审计]{.kicker}

::: {.cols .vc}
::: {.col}
- **每个输出 JSON 三个哈希：** (1) 逐单元格的**前缀代码哈希**（单元格 $1\dots k$，去除行尾空格），(2) **公开的框架版本**（去除本地构建标签），(3) **传递的 `d2l.X` 符号哈希**。
- **精准失效：** 编辑正文导致 0 个陈旧单元格；编辑单元格 $k$ 把单元格 $k\dots n$ 标记为陈旧；编辑某个 `#@save` 辅助函数只使调用它的下游 notebook 陈旧。
:::

::: {.col .fig .big}
@fig:ch39-tools-output-fingerprint@mxnet
:::
:::
:::

::: {.slide title="为什么前缀陈旧性胜过静态数据流追踪"}
[隐藏的副作用通道]{.kicker}

::: {.cols .vc}
::: {.col}
- **为什么静态 AST 变量数据流不健全：** 在单元格 3 中新增一次随机抽样，会移动单元格 8 的 PRNG 流而不共享任何变量名；原位的权重/配置修改也会不可见地影响后续单元格。
- **前缀规则 + `audit_outputs.py` 门禁：** 由于全新内核反正必须重放单元格 $1\dots k-1$，把 $k\dots n$ 标记为失效保证 100% 健全（陈旧文本为硬错误；陈旧图像为警告）。
:::

::: {.col .fig .big}
@fig:ch39-tools-prefix-vs-ast-staleness
:::
:::
:::

::: {.slide title="Git 贡献工作流：Fork、分支、编辑、PR"}
[提出修改]{.kicker}

::: {.cols .vc}
::: {.col}
- **Fork 与专属分支：** 用 GitHub 铅笔图标处理 1 行正文修复，或克隆你的 fork并为每个逻辑修改创建一个分支（`git switch -c fix-topic`）。
- **核实 diff 并打开 PR：** 编辑 `chapter_*/*.md`，用 `git diff` 确认没有手工编辑生成文件，推送到你的 fork，然后运行 `gh pr create`。
:::

::: {.col .fig .big}
@fig:ch39-tools-git-pr-flow
:::
:::
:::

::: {.slide title="Lint、执行、采集与渲染"}
[验证循环]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. Lint 与库（`< 100 ms`）：** 运行 `python3 tools/lint_source.py --corpus <file>.md` 和 `gmake lib`（若 `#@save` 有改动）。
- **2. 执行、采集与审计：** 对每个框架标签运行 `gmake -B _notebooks/<fw>/<ch>/<f>.executed` 和 `gmake capture-outputs FILES=<ch>/<f>.md`，然后用 `gmake audit-outputs && gmake html` 验证。
:::

::: {.col .fig .big}
@fig:ch39-tools-four-step-verify
:::
:::
:::

::: {.slide title="用 D2L VS Code 扩展进行交互式创作"}
[编辑器集成]{.kicker}

如果你更喜欢交互式的单元格执行而非编辑原始 Markdown 围栏，仓库在 `.vscode-extension/` 中提供了一个专用 VS Code 扩展：

::: {.cols}
::: {.col}
- **双向源同步：**
  - 用匹配的框架内核（`make kernels`）打开当前 `.md` 小节生成的 `.ipynb` notebook。
  - 在 notebook 视图中对代码或正文所做的编辑会**直接写回 `chapter_*/*.md` 源文件**，因此生成的 `.ipynb` 永远不会成为被孤立的一次编辑。
:::

::: {.col}
- **集成的多框架与幻灯片工作流：**
  - 在 PyTorch、JAX、TensorFlow 和 MXNet 标签视图之间实时切换。
  - 并排预览该小节的 Reveal.js 幻灯片。
  - 用一条命令触发从头到尾的完整 notebook 执行，并把输出采集到 `outputs/<fw>/`。
:::
:::
:::

::: {.slide title="与编码智能体高效协作"}
[AI 辅助工程]{.kicker}

`d2l-neu` 的三个架构性质使编码智能体在有边界、多文件的工程任务上格外有效：

::: {.cols}
::: {.col}
- **1. 明确的构建与风格契约：** `CLAUDE.md`、`docs/build-system.md`、`docs/writing-guide.md`、`docs/code-guide.md` 和 `docs/slide-guide.md` 以机器可读的形式记录了每一条规则。
- **2. 可执行的验证预言机：** 智能体可以自主运行 `lint_source.py`、执行每个框架的 notebook、运行 `audit_outputs.py` 并检查回溯。
- **3. 机械的跨框架传播：** 在 PyTorch 与 JAX 标签间同步修改，或通过 `tools/gen_*_figures.py` 重新生成 SVG 图，自动化起来很快，而人可以轻松在 `git diff` 中评审。
:::

::: {.col}
- **每个人类评审者都要防范的两种智能体失败模式：**
  1. **编辑生成文件：** 核实 `git status` 显示的改动在 `chapter_*/*.md`（外加采集的 `outputs/`）中，而不是 `_notebooks/` 或 `d2l/*.py` 里的临时补丁。
  2. **钻空子/削弱检查：** 当测试或 notebook 失败时，智能体可能放宽阈值、压制异常，或简化教学示例而不是修根因——务必评审教学层面的 diff。
:::
:::
:::

::: {.slide title="跨噪声训练运行的回归调试"}
[信息论二分]{.kicker}

::: {.cols .vc}
::: {.col}
$$N_{\text{runs}} \ge \frac{\log_2 64 - H_b(P_e) - P_e \log_2 63}{C}$$

- **为什么单次运行的 `git bisect` 会失败：** 在 $64 = 2^6$ 个提交上，一个有噪声的测试（好提交上 $p = 0.90$ 通过，坏提交上 $q = 0.30$）只有约 $26\%$ 的时间能把全部 6 步二分都带对。
- **贝叶斯二分与 Fano 下界：** 每次测试后更新后验 $P(K = k \mid \text{runs})$，能以 $\ge 95\%$ 的置信度在约 $22\text{--}25$ 次运行中定位坏提交，逼近香农容量极限 $C$。
:::

::: {.col .fig}
@fig:ch39-tools-noisy-bisection
:::
:::
:::

::: {.slide title="概念检查：标签、陈旧性与库顺序"}
[检验你的理解]{.kicker}

用这三道题检验你对 D2L 构建系统的掌握：

1. 一个源 `.md` 文件有 5 个单元格：(1) 定义 `x` 的 `%%tab pytorch`，(2) 定义 `x` 的 `%%tab jax`，(3) 未打标签的 `y = x * 2`，(4) 修改 `x` 的 `%%tab pytorch`，(5) 未打标签的 `print(y.sum())`。如果你编辑单元格 (3)，哪些 notebook 会改变并且必须重新执行？
2. 你把本地 PyTorch 环境从 Linux 上的 `torch==2.11.0+cu124` 升级为 macOS 上的 `torch==2.11.0` CPU 版。`tools/audit_outputs.py` 会把已提交的 PyTorch 输出标记为陈旧吗？如果升级到 `torch==2.12.0` 呢？
3. `Trainer.prepare_batch` 在 §{sec_oo-design} 中以 `#@save` 定义（仅 CPU），并在 §{sec_use_gpu} 中以 `#@save` 重新定义（把批次移到 GPU）。`d2l/torch.py` 里是哪个版本？§{sec_oo-design} notebook 结束时运行的是哪个版本？
:::

::: {.slide title="概念检查：标签、陈旧性与库顺序（续）"}
[检验你的理解]{.kicker}

::: {.d2l-note}
**答案：**

1. **PyTorch 和 JAX notebook 都是。** 因为单元格 (3) 未打标签，它属于由该文件生成的每个框架（`pytorch` 和 `jax`）；编辑它使 PyTorch notebook 中单元格 (3)、(4)、(5) 的前缀指纹失效，JAX notebook 中则是单元格 (3) 和 (5)。
2. 从 `2.11.0+cu124` 切换为 $\to$ `2.11.0` CPU 版**不会**把输出标记为陈旧，因为指纹会剥掉本地构建标签（`+cu124`），使 CPU 笔记本能在不误报的情况下构建站点。升级到 **`2.12.0` 则把所有 PyTorch 输出标记为陈旧**。
3. `d2l/torch.py` 包含**§{sec_use_gpu} 的设备感知定义**（按书中顺序最后定义者胜）。当 §{sec_oo-design} 开始时，`d2l.Trainer.prepare_batch` 持有 §{sec_use_gpu} 的版本，直到 §{sec_oo-design} 自己的 `@d2l.add_to_class` 单元格执行，在内存中把它覆盖为 CPU 版本，并在此后的 §{sec_oo-design} 中一直如此。
:::
:::

::: {.slide title="小结：为 Dive into Deep Learning 做贡献"}
[要点回顾]{.kicker}

| 构建机制 | 设计原则 | 贡献者操作 |
| :--- | :--- | :--- |
| **单一来源（`chapter_*/*.md`）** | 生成 `.qmd`、`.ipynb`、`_slides/` 和 `d2l/*.py` | 只编辑 `.md` 源文件（或通过 VS Code 同步扩展）；绝不手工编辑生成文件 |
| **多框架标签** | `%%tab <fw>` 限定代码作用域；未打标签的单元格在所有框架中运行 | 编辑共享单元格时，为该文件中的*每一个*框架标签重新执行并采集输出 |
| **`#@save` 库提取** | `make lib` 按书中顺序收集 `#@save` 块（最后者胜） | 每当编辑 `#@save` 块时，先运行 `make lib` 再重新执行 notebook |
| **前缀输出指纹** | 哈希单元格前缀、`major.minor.patch` 框架版本与 `d2l.X` 闭包 | 运行 `make capture-outputs` 并核实 `make audit-outputs` 报告零个陈旧文本单元格 |
| **源文件 linter（`lint_source.py`）** | 快速（$<100\text{ ms}$）检查 div/标签配平、单元格 ID 与交叉引用 | 每次提交前运行 `python3 tools/lint_source.py --corpus <file>.md` |
| **Git 与编码智能体评审** | 小型"每次修改一个分支"的 PR，配可执行的验证 | 评审 `git diff`，确保智能体编辑的是源文件而非生成文件、也没有削弱检查 |
:::

