# 前言

## 第二版前言

回首往事，第一版仿佛写自一个不同的时代。当时的文本、代码与图示都由人工逐字打磨。当我们全员各奔前程后，本书在原地搁置了五年。但它的许多前提——可运行的代码、以示例教学、基于 notebook 的形式——经受了时间的考验，至今仍像 2020 年那样鲜活。大约一半的内容历久弥新，而其余部分则已被更激动人心的问题、技术和应用所取代。除了 D2L 库的形式之外，很少有代码经受住了岁月的洗礼，因为这些年硬件与配套软件工具链都取得了长足进步。

2026 年发生的两件事促使我重新拾起这个项目，看看 D2L 能否“翻新”。第一，一家希腊出版社来信，询问我是否同意将本书翻译成希腊语并付印。这告诉我，即使在我们上次改进它五年之后，这本书仍然有价值，价值到有人想要印一本真正的新书。第二，正如我们都在智能体 AI 的飞速进步中所看到的那样，Anthropic、OpenAI 和 Google 的工具让以往负担不起的大范围更新与修复变得异常容易。它们使我能够将代码更新到与现代框架相匹配的水平，处理积压的 GitHub issue 和 PR，审阅 Discourse 讨论串中的缺陷报告和评论，并检查、修复代码、文字、实验和数学的一致性。出版技术栈也完成了现代化：本书现在使用 [Quarto](https://quarto.org) 和 [uv](https://docs.astral.sh/uv/)，讨论区托管在 [Discourse](https://d2l.discourse.group) 自有的服务器上。借助智能体，我还得以确保所有框架在相同问题上的表现相近，也就是说，不再出现因糟糕的 JIT 编译用法、初始化差异、优化调度或“魔法”随机种子而导致的性能倒退。这是我们从前无力负担的奢侈，但我相信它显著提升了教学质量，因为它在全书各处展示了每个框架的最佳实践。

在这些基础设施更新的同时，内容本身也发生了巨大演变。PDF 版本已超过 3000 页，本书的体量超出了单卷所能承载的范围，如今被组织为模块化的多个部分。[Basics（基础）](../chapter_basics/index.qmd)介绍深度学习的核心基础，旨在作为一门导论课程自成一体配套教材。[Advanced（进阶）](../chapter_advanced/index.qmd)带你逼近诸多领域的前沿水平，包括[优化](../chapter_optimization/index.qmd)、[状态空间模型](../chapter_recurrent-modern/index.qmd)、[transformer](../chapter_transformers/index.qmd)、[强化学习](../chapter_reinforcement-learning/index.qmd)、[GAN](../chapter_generative-adversarial-networks/index.qmd)和[扩散模型](../chapter_diffusion-models/index.qmd)，但不深究其中任何一个领域。考虑到这些领域各自的信息爆炸，逐一深入是不可能的。[Mathematics for Deep Learning（深度学习数学）](../chapter_mathematics-for-deep-learning/index.qmd)大幅扩充，涵盖了更多关于[扩散与流](../chapter_mdl-dynamics/index.qmd)、[信息论](../chapter_mdl-information-theory/index.qmd)和[优化](../chapter_mdl-optimization/index.qmd)的内容。它可以很好地用作该领域导论数学课程的教材，并有助于补足阅读论文（或本书某些章节）时常被视为理所当然的背景知识。感谢 Rasool Fakoor 撰写了强化学习与扩散两章。

仍有许多工作有待完成。[Language Models（语言模型）](../chapter_language-models/index.qmd)部分尚未写就，本书也尚未涵盖现代计算机视觉（Image Models 部分沿用自第一版）、图形学、音频、语音或半监督学习，也没有对智能体展开详细论述。假以时日、充裕的 token 与大量的甄别校订，后者（智能体）将帮助我完成前者（本书）。这也应有助于在新的科学发现发生、新技术被发明之时，让本书保持与时俱进。

*Alex Smola，2026 年 11 月*

## 第一版前言

就在几年前，各大公司和初创公司里还没有大批深度学习科学家在开发智能产品和服务。我们进入这个领域时，机器学习还没有登上日报的头条。我们的父母不知道机器学习是什么，更不知道我们为什么宁愿从事它而不愿投身医学或法律。彼时的机器学习还是一门“蓝天”式的学院学科，其产业意义仅限于为数不多的现实应用，例如语音识别和计算机视觉。而且，这些应用中有许多需要深厚的领域知识，以至于它们常被视为完全独立的领域，机器学习只是其中一个小组件。那时，神经网络——也就是本书关注的深度学习方法的先驱——普遍被认为已经过时。

然而短短几年，深度学习便席卷世界，在计算机视觉、自然语言处理、自动语音识别、强化学习和生物医学信息学等迥异的领域驱动了飞速的进步。此外，深度学习在众多实际任务上的成功甚至推动了理论机器学习与统计学的发展。有了这些进展，我们如今可以制造出比以往任何时候都更加自主的自动驾驶汽车（尽管不如某些公司想让你相信的那样自主），构建能通过追问澄清问题来调试代码的对话系统，以及在世界顶级棋类游戏中战胜人类最佳选手的软件智能体——例如围棋，这在从前被认为是几十年后才会实现的壮举。这些工具已经对产业与社会产生着日益广泛的影响，改变着电影的制作方式与疾病的诊断方式，并在从天体物理、气候建模、天气预报到生物医学等基础科学中扮演着愈发重要的角色。

*Aston Zhang、Zach Lipton、Mu Li 和 Alex Smola，2021 年*


## 关于本书

本书是我们的尝试：把*概念*（concepts）、*背景*（context）与*代码*（code）放在一处，让深度学习变得触手可及。

### 一种媒介，融合代码、数学与 HTML

任何计算技术要充分发挥其影响力，都必须被充分理解、充分记录，并拥有成熟且维护良好的工具作支撑。关键思想应当被清晰地提炼出来，尽量缩短新手入门所需的时间。成熟的库应当将常见任务自动化，而典范代码应让从业者能够轻松修改、应用并扩展标准模型以满足自己的需求。

动态 Web 应用是一个清晰的类比。虽然 Amazon 等公司在 20 世纪 90 年代就开发出了成功的数据库驱动 Web 应用，但这项技术帮助创造性企业家的更大潜力，只有在随后十年出现强大且文档完善的 Web 框架之后才得以释放。

释放深度学习的潜力面临独特的挑战，因为任何一个应用都会汇聚多个学科。应用深度学习需要同时理解：(i) 以特定方式表述问题的动机；(ii) 给定模型的数学形式；(iii) 将模型拟合到数据的优化算法；(iv) 告诉我们何时应期待模型泛化到未见数据的统计原理，以及验证模型确实泛化了的实用方法；(v) 高效训练模型所需的工程技术，包括规避数值计算的陷阱并充分利用现有硬件。把提出问题所需的批判性思维、解决问题的数学，以及实现解决方案的软件工具放在一处来教授，是一项艰巨的挑战。本书的目标就是提供一个统一的资源，帮助有志成为从业者的人快速上手。

当着手这个图书项目时，还没有任何单一资源能够同时做到：(i) 保持与时俱进；(ii) 以足够的技术深度覆盖现代机器学习的广度；(iii) 把教科书所要求的严谨论述与实战教程所要求的干净可运行代码交织在一起。我们见到过大量代码示例，散落在博客文章和 GitHub 仓库中，展示如何使用某个深度学习框架（例如 TensorFlow 中的基础矩阵运算）或如何实现特定架构（例如 LeNet、AlexNet 或 ResNet）。然而，这些示例通常只展示*如何*实现一种方法，却略去了*为什么*做出某些算法设计选择。像发表在 [Distill](http://distill.pub) 或个人博客上的交互式文章，虽然以可视方式探索了部分主题，但只覆盖了这个领域零星的角落，且往往缺少配套代码。与此同时，已问世的深度学习教科书——例如全面综述深度学习基础的 :citet:`Goodfellow.Bengio.Courville.2016`——并没有把数学描述与可运行的实现联系起来，常使读者不知道如何跨越从理论到代码的鸿沟。此外，太多的学习资源仍被商业课程提供商的付费墙锁住。

我们立志打造一个这样的资源：(i) 对所有人免费开放；(ii) 具备足够的技术深度，能成为迈向应用机器学习科学家的跳板；(iii) 包含可运行的代码，展示读者*如何*在实践中解决问题；(iv) 无论是我们还是整个社区，都能对其进行快速更新；(v) 配有一个[讨论区](https://d2l.discourse.group/c/5)，用于就技术细节与开放问题进行互动交流。

这些目标常常彼此冲突。公式、定理和引用最适合用 LaTeX 排写。代码最自然的载体是 Python。而网页则原生地生活在 HTML 与 JavaScript 中。此外，我们还希望这些内容能以可执行 notebook、纸质书、可下载 PDF 和交互式网站等形式同样便于获取。由于没有现成的出版工作流能满足所有这些需求，我们自行搭建了一套（:numref:`sec_how_to_contribute`）。我们选定 GitHub 托管源码并协调社区贡献；选定 Markdown 作为混合正文、公式与代码的单一源格式，并由它自动生成 Jupyter notebook；选定 Quarto 作为渲染引擎；选定 Discourse 作为讨论平台。虽然没有完美的系统，但这些选择在相互冲突的需求之间取得了有效的平衡。我们相信，《Dive into Deep Learning》是第一本用这样一套一体化工作流出版的书。


### 边做边学

许多教科书按严格的先后顺序呈现概念，把每个主题讲得穷尽细致之后才继续前行。例如，:citet:`Bishop.2006` 的经典教科书对每个主题的处理都极为彻底，以至于仅仅到达线性回归那一章就需要付出不小的努力。专家们恰恰因其详尽而推崇那本书，但这种结构削弱了它作为初学者入门读物的可读性。

在本书中，我们以“按需即教”（just in time）的方式教授大多数概念。换言之，你将在完成某个具体实际目标恰好需要新思想的那一刻遇到它们。虽然我们用简短的开篇一章介绍线性代数和概率等必要的基础知识——并提供了一份供深入研读的详尽数学附录——但我们希望你先体验到训练出第一个能工作的模型的满足感，再去操心更抽象的理论。

除了几份提供数学背景速成的入门 notebook 之外，后续每章都会引入一组规模适中的新概念，并配上在真实数据集上自成一体、可运行的示例。这种做法带来了组织上的挑战：有些模型在逻辑上可以合并在同一个 notebook 中，而另一些思想则最好通过依次运行多个模型来教授。尽管如此，坚持“一个可运行示例，一个 notebook”的原则带来一个重要的实际优势：它让你能尽可能轻松地直接基于我们的代码开启自己的研究或工程项目。只需复制一个 notebook，然后开始修改。

在全书中，我们根据需要把可运行的代码与理论背景交织在一起。作为一条规则，我们宁可先把工具交到你手上，再解释它工作的每个细节，即在你看到它的实际效果之后补足更深的背景。例如，我们在远早于分析*随机梯度下降*为何如此有效之前，就用它来训练早期的模型。这种做法让从业者能迅速获得解决问题所需的工具，代价只是请你在这条路上先信任我们的若干教学选择。

我们还从零开始教授核心深度学习概念。我们常常掀开引擎盖，审视现代深度学习框架通常对用户隐藏的模型细节。这在基础章节中尤为常见，我们希望你理解层、损失函数或优化器内部发生的一切。在这些情况下，我们会并排给出两种实现：一种仅依赖基础张量运算和自动微分从零构建，另一种是使用深度学习框架高层 API 写成的简洁版本。一旦我们从底层解释了一个组件的原理，后续章节便会依赖其高层框架实现。


### 内容与结构

本书以三章简短的导论开篇：:numref:`chap_installation` 介绍如何搭建运行代码的环境，:numref:`chap_notation` 概述我们的数学记号约定，:numref:`chap_introduction` 综览深度学习的全貌。其余部分组织为七个部分，两个核心部分——Basics 与 Advanced——的布局见 :numref:`fig_book_org`。

::: {.content-hidden when-profile="staging"}
![本书的结构。从一个章节指向另一个章节的箭头表示后者建立在前者之上；从 Basics 指向 Advanced 部分的箭头表示每个 Advanced 章节都建立在 Basics 之上。图中未画出 Language Models、Image Models 和 Attic 部分。](../img/front-book-org.svg)
:label:`fig_book_org`
:::

::: {.content-visible when-profile="staging"}
![本书的结构。从一个章节指向另一个章节的箭头表示后者建立在前者之上；从 Basics 指向 Advanced 部分的箭头表示每个 Advanced 章节都建立在 Basics 之上。图中未画出 Language Models、Image Models 和 Attic 部分。](../img/front-book-org-staging.svg)
:label:`fig_book_org`
:::


* **Basics（基础）**。
:numref:`chap_preliminaries` 让你快速上手动手实践深度学习的先决条件：以张量存储和操作数据、自动计算导数，以及对概率与不确定性进行推理。接下来，:numref:`chap_regression` 和 :numref:`chap_classification` 将线性模型拟合到数据，并引入本书几乎所有方法的三个基本要素：参数化模型、度量其误差的损失函数，以及降低该损失的优化算法。:numref:`chap_perceptrons` 加入隐藏层以构建深层网络，并追问参数如此之多的模型为何仍能泛化到新数据。:numref:`chap_computation` 进而讨论深度学习软件的机制：模型如何由可复用的模块组装、初始化、保存，并在 GPU 上加速。该部分的最后三章把领域结构直接融入架构：:numref:`chap_cnn` 和 :numref:`chap_modern_cnn` 的卷积神经网络（CNN）利用图像的空间对称性，而 :numref:`chap_rnn` 的循环序列模型则捕捉文本和时间序列的先后顺序。前五章最好按顺序阅读；此后，图像与序列各章可以彼此独立地阅读。

* **Advanced（进阶）**。
这些章节建立在 Basics 部分的基础之上，讲述当今前沿所用的架构与训练方法。它们可以按多种顺序阅读，:numref:`fig_book_org` 中的箭头标明了章节之间的依赖关系。Basics 部分在很大程度上把优化器、学习率调度和批大小当作行之有效的配方来对待，而 :numref:`chap_optimization` 则考察它们为何有效，以及随着模型规模扩大它们必须如何调整。:numref:`chap_attention` 引入*注意力*（attention）机制，它使序列中的每个位置都能直接从任何其他位置检索信息；:numref:`chap_transformers` 把这些层堆叠成驱动现代大语言模型的 transformer 架构。:numref:`chap_modern_rnn` 通过状态空间模型重新审视循环结构，它维持一个固定大小的状态，同时仍能跨序列的所有位置并行训练。:numref:`chap_performance` 以 transformer 为贯穿示例，研究是什么限制了单个 GPU 上以及跨多块 GPU 的单步训练速度。:numref:`chap_reinforcement_learning` 和 :numref:`chap_deep_rl` 从监督学习转向通过与环境的交互从奖励中学习的智能体：先从规模小到可以精确求解的表格型问题入手，再借助神经网络进行扩展。最后，:numref:`chap_gans` 和 :numref:`chap_diffusion` 讨论生成式建模：或者通过生成器与判别器之间的极小极大博弈，或者通过学习迭代地逆转一个损坏过程，来合成新数据。

* **Language Models 与 Image Models**。
[Language Models 部分目前正在编写中，将把 Advanced 部分的方法扩展到现代大语言模型。在其各章就绪之前，该部分暂收第一版的两章自然语言处理内容：预训练词嵌入与 BERT（:numref:`chap_nlp_pretrain`），以及将其应用于情感分析与自然语言推断（:numref:`chap_nlp_app`）。]{.content-hidden when-profile="staging"}[Language Models 部分目前正在编写中，把 Advanced 部分的方法扩展到现代大语言模型：编码器、嵌入与检索（:numref:`chap_lm_encoders`）、预训练（:numref:`chap_lm_pretraining`）、微调（:numref:`chap_lm_finetuning`）、经由偏好与可验证奖励的对齐（:numref:`chap_lm_rl`）、智能体（:numref:`chap_lm_agents`）以及高效服务（:numref:`chap_lm_serving`）。]{.content-visible when-profile="staging"} Image Models 部分（:numref:`chap_cv`）涵盖目标检测、语义分割与神经风格迁移；它沿用自第一版，并计划在近期重写。

* **Mathematics for Deep Learning（深度学习数学）**。
本附录阐述支撑正文的数学基础。正文章节在陈述每个数学结果的同时给出其直观理解，而完整的证明、推导与更深的背景则指向这里。:numref:`chap_mdl-linear-algebra` 讲授几何投影、特征分解和奇异值分解；:numref:`chap_mdl-calculus` 阐述多元导数、梯度与自动微分的机制。:numref:`chap_mdl-optimization` 为 :numref:`chap_optimization` 中观察到的经验行为提供理论保证，例如曲率为何给学习率设置了上限。:numref:`chap_mdl-probability-statistics` 讲授统计估计、贝叶斯推断与泛化界；:numref:`chap_mdl-information-theory` 解释交叉熵度量了什么，以及如何通过散度和最优传输比较概率分布；:numref:`chap_mdl-dynamics` 则讲述扩散与基于流的生成模型背后的微分方程与随机过程。对某个主题已然熟悉的读者可以跳过相应章节，或将其用作参考；对所有其他读者而言，本附录旨在成为一本自成一体的导论教材。

* **Tools for Deep Learning（深度学习工具）**。
:numref:`chap_appendix_tools` 介绍实用的工程工作流：在本地或托管的云端环境中运行本书的 notebook、选择与配置 GPU 硬件、扩展分布式训练、在生产环境中部署模型，以及为本书做贡献。它还提供 `d2l` 库的 API 参考（:numref:`sec_d2l`）。

* **Attic（阁楼）**。
最后一部分收录第一版中本版不再积极扩展的章节，涵盖高斯过程、超参数优化与推荐系统（:numref:`chap_gp` 至 :numref:`chap_recsys`）。


### 代码
:label:`sec_code`

本书的大多数小节都带有可执行的代码。我们相信，深度学习中许多关键直觉最好通过动手实验来培养：小幅修改代码并观察结果如何变化。理想情况下，一个统摄全局的数学理论会提前告诉我们每一种架构或超参数调整的行为。然而在实践中，深度学习从业者常常必须在形式化理论之前行动。尽管进步飞快，但为许多技术的有效性给出完整的理论解释仍然难以企及：刻画高度非线性网络所需的数学颇具挑战性，泛化往往取决于难以简单形式化的真实数据结构性质，而针对现代架构的系统性理论研究仍落后于经验发现。随着深度学习理论走向成熟，我们期待在本书未来的版本中纳入更深的形式化洞见。

我们的代码以最多四个深度学习框架提供，每种都在各自的交互式标签页中呈现。Basics 部分与 Mathematics for Deep Learning 附录以 PyTorch、JAX、TensorFlow 和 MXNet 实现，而 Advanced 部分以 PyTorch 和 JAX 实现。:numref:`chap_installation` 帮助你选择框架并搭建可用的环境。每个 notebook 都以一个共享导入的标准单元格开始，见 :numref:`sec_preamble` 的说明。为了不在各章之间重复样板代码，我们把可复用的函数和类汇集到轻量的 `d2l` 库中。在全书中，标有 `#@save` 的代码块（例如辅助函数、基类或标准导入）会在正文中定义并解释一次，同时被保存进 `d2l` 包，以便后续章节可以直接通过 `d2l` 调用它们。这些函数和类的完整清单见 :numref:`sec_d2l`。`d2l` 库中与框架无关的核心只需以下标准 Python 导入：

```{.python .input #preface-code-1}
#@save
import inspect
import collections
from collections import defaultdict
from dataclasses import asdict
from IPython import display
import json
import math
from matplotlib import pyplot as plt
from matplotlib import ticker
from matplotlib_inline import backend_inline
import os
import pandas as pd
import random
import re
import shutil
import sys
import tarfile
import time
import requests
import zipfile
import gzip
import hashlib
d2l = sys.modules[__name__]
```

:begin_tab:`mxnet`
你正在阅读本书的 MXNet 版本。MXNet 实现适用于 Basics 部分与 Mathematics for Deep Learning 附录。以 :numref:`chap_optimization` 开始的 Advanced 部分以 PyTorch 和 JAX 实现，因此阅读进阶章节时你可以切换到这两个标签页中的任意一个。我们使用 :numref:`chap_installation` 环境配置中固定的 MXNet 2.0 构建来执行 MXNet 代码；如果遇到版本不兼容，请使用该固定环境。`d2l` 库的 MXNet 后端增加了以下导入：
:end_tab:

:begin_tab:`pytorch`
你正在阅读本书的 PyTorch 版本，它为每一章都提供实现。我们使用 :numref:`chap_installation` 环境配置中固定的 PyTorch 版本来执行代码。由于深度学习框架演化迅速，如果在较新的发布版上遇到任何不兼容，我们建议使用该固定环境。`d2l` 库的 PyTorch 后端增加了以下导入：
:end_tab:

:begin_tab:`tensorflow`
你正在阅读本书的 TensorFlow 版本。TensorFlow 实现适用于 Basics 部分与 Mathematics for Deep Learning 附录。以 :numref:`chap_optimization` 开始的 Advanced 部分以 PyTorch 和 JAX 实现，因此阅读进阶章节时你可以切换到这两个标签页中的任意一个。我们使用 :numref:`chap_installation` 环境配置中固定的 TensorFlow 版本来执行代码；由于深度学习框架演化迅速，如果在较新的发布版上遇到任何不兼容，我们建议使用该固定环境。`d2l` 库的 TensorFlow 后端增加了以下导入：
:end_tab:

:begin_tab:`jax`
你正在阅读本书的 JAX 版本，它为 Basics 部分、Advanced 部分和 Mathematics for Deep Learning 附录提供实现。JAX 通过变换纯数值 Python 函数来工作——自动对其求微分、编译并向量化。在全书中，我们使用 Flax 的 `nnx` 模块定义神经网络模型，并使用 Optax 的优化器进行训练。我们使用 :numref:`chap_installation` 环境配置中固定的 JAX 生态系统版本来执行代码；由于这些库演化迅速，如果在较新的发布版上遇到任何不兼容，我们建议使用该固定环境。`d2l` 库的 JAX 后端增加了以下导入：
:end_tab:

```{.python .input #preface-code-2}
#@tab mxnet
#@save
from mxnet import autograd, context, gluon, image, init, np, npx
from mxnet.gluon import nn, rnn
```

```{.python .input #preface-code-2}
#@tab pytorch
#@save
import numpy as np
import torch
import torchvision
from torch import nn
from torch.nn import functional as F
from torchvision import transforms
from PIL import Image
from scipy.spatial import distance_matrix
```

```{.python .input #preface-code-2}
#@tab tensorflow
#@save
import numpy as np
import tensorflow as tf
```

```{.python .input #preface-code-2}
#@tab jax
#@save
from functools import partial
from flax import nnx
import jax
from jax import numpy as jnp
from jax import grad, vmap
import numpy as np
import optax
import tensorflow as tf
from typing import Any, Callable
```

### 目标读者

本书面向希望扎实、动手地掌握现代深度学习的本科生与研究生、软件工程师和研究人员。由于我们从零开始阐述每一个概念，因此不需要任何深度学习或机器学习的先修背景。透彻讲解深度学习的方法既需要数学也需要编程，不过我们只假定读者具备线性代数、微积分、概率和 Python 方面的适度基础。如果你需要温习任何数学先修知识——或希望更深入地探究理论——[Mathematics for Deep Learning](../chapter_mathematics-for-deep-learning/index.qmd) 附录几乎覆盖了本书用到的全部数学。在正文章节中，我们始终把清晰的直觉与核心思想置于形式化的数学普适性之上。

如果你想在数学基础方面走得更远，我们热忱推荐几本经典著作：:citet:`Bollobas.1999` 的 *Linear Analysis* 深入讲授线性代数与泛函分析；*All of Statistics* :cite:`Wasserman.2013` 对统计推断给出了简洁而清晰的导引；Joe Blitzstein 的概率论[教科书](https://www.amazon.com/Introduction-Probability-Chapman-Statistical-Science/dp/1138369918)与[课程](https://projects.iq.harvard.edu/stat110/home)则是教学上的瑰宝。最后，如果你刚接触 Python，我们建议在深入代码之前先完成一个交互式 [Python 教程](http://learnpython.org/)。


### Notebook、网站、GitHub 与论坛

本书的全部可执行 notebook 都可以从 [D2L.ai 网站](https://d2l.ai)和我们的 [GitHub 仓库](https://github.com/smolix/d2l-neu)下载。我们还在 [d2l.discourse.group](https://d2l.discourse.group/c/5) 维护着一个活跃的社区讨论区；无论你何时对本书的任何一节有疑问，都能在 notebook 底部找到指向相应讨论串的直接链接。



## 致谢

我们感谢英文版与中文版的数百位贡献者。他们帮助改进了内容，并提出了宝贵的反馈。本书最初以 MXNet 作为主要框架实现。我们感谢 Anirudh Dagar 和 Yuan Tang 分别把早期的大部分 MXNet 代码移植为 PyTorch 和 TensorFlow 实现。自 2021 年 7 月起，我们用 PyTorch、MXNet 和 TensorFlow 重新设计并实现了本书，并选择 PyTorch 作为主要框架。我们感谢 Anirudh Dagar 将较新的大部分 PyTorch 代码移植为 JAX 实现。我们感谢百度的 Gaosheng Wu、Liujun Hu、Ge Zhang 和 Jiehang Xie 将较新的大部分 PyTorch 代码在中文版中移植为 PaddlePaddle 实现。我们感谢 Shuai Zhang 将出版社的 LaTeX 样式整合进 PDF 构建。

在 GitHub 上，我们感谢第一版的每一位贡献者让它对所有人变得更好。他们的 GitHub ID 或姓名如下（排名不分先后）：
alxnorden, avinashingit, bowen0701, brettkoonce, Chaitanya Prakash Bapat,
cryptonaut, Davide Fiocco, edgarroman, gkutiel, John Mitro, Liang Pu,
Rahul Agarwal, Mohamed Ali Jamaoui, Michael (Stu) Stewart, Mike Müller,
NRauschmayr, Prakhar Srivastav, sad-, sfermigier, Sheng Zha, sundeepteki,
topecongiro, tpdi, vermicelli, Vishaal Kapoor, Vishwesh Ravi Shrimali, YaYaB, Yuhong Chen,
Evgeniy Smirnov, lgov, Simon Corston-Oliver, Igor Dzreyev, Ha Nguyen, pmuens,
Andrei Lukovenko, senorcinco, vfdev-5, dsweet, Mohammad Mahdi Rahimi, Abhishek Gupta,
uwsd, DomKM, Lisa Oakley, Bowen Li, Aarush Ahuja, Prasanth Buddareddygari, brianhendee,
mani2106, mtn, lkevinzc, caojilin, Lakshya, Fiete Lüer, Surbhi Vijayvargeeya,
Muhyun Kim, dennismalmgren, adursun, Anirudh Dagar, liqingnz, Pedro Larroy,
lgov, ati-ozgur, Jun Wu, Matthias Blume, Lin Yuan, geogunow, Josh Gardner,
Maximilian Böther, Rakib Islam, Leonard Lausen, Abhinav Upadhyay, rongruosong,
Steve Sedlmeyer, Ruslan Baratov, Rafael Schlatter, liusy182, Giannis Pappas,
ati-ozgur, qbaza, dchoi77, Adam Gerson, Phuc Le, Mark Atwood, christabella, vn09,
Haibin Lin, jjangga0214, RichyChen, noelo, hansent, Giel Dops, dvincent1337, WhiteD3vil,
Peter Kulits, codypenta, joseppinilla, ahmaurya, karolszk, heytitle, Peter Goetz, rigtorp,
Tiep Vu, sfilip, mlxd, Kale-ab Tessera, Sanjar Adilov, MatteoFerrara, hsneto,
Katarzyna Biesialska, Gregory Bruss, Duy–Thanh Doan, paulaurel, graytowne, Duc Pham,
sl7423, Jaedong Hwang, Yida Wang, cys4, clhm, Jean Kaddour, austinmw, trebeljahr, tbaums,
Cuong V. Nguyen, pavelkomarov, vzlamal, NotAnotherSystem, J-Arun-Mani, jancio, eldarkurtic,
the-great-shazbot, doctorcolossus, gducharme, cclauss, Daniel-Mietchen, hoonose, biagiom,
abhinavsp0730, jonathanhrandall, ysraell, Nodar Okroshiashvili, UgurKap, Jiyang Kang,
StevenJokes, Tomer Kaftan, liweiwp, netyster, ypandya, NishantTharani, heiligerl, SportsTHU,
Hoa Nguyen, manuel-arno-korfmann-webentwicklung, aterzis-personal, nxby, Xiaoting He, Josiah Yoder,
mathresearch, mzz2017, jroberayalas, iluu, ghejc, BSharmi, vkramdev, simonwardjones, LakshKD,
TalNeoran, djliden, Nikhil95, Oren Barkan, guoweis, haozhu233, pratikhack, Yue Ying, tayfununal,
steinsag, charleybeller, Andrew Lumsdaine, Jiekui Zhang, Deepak Pathak, Florian Donhauser, Tim Gates,
Adriaan Tijsseling, Ron Medina, Gaurav Saha, Murat Semerci, Lei Mao, Levi McClenny, Joshua Broyde,
jake221, jonbally, zyhazwraith, Brian Pulfer, Nick Tomasino, Lefan Zhang, Hongshen Yang, Vinney Cavallo,
yuntai, Yuanxiang Zhu, amarazov, pasricha, Ben Greenawald, Shivam Upadhyay, Quanshangze Du, Biswajit Sahoo,
Parthe Pandit, Ishan Kumar, HomunculusK, Lane Schwartz, varadgunjal, Jason Wiener, Armin Gholampoor,
Shreshtha13, eigen-arnav, Hyeonggyu Kim, EmilyOng, Bálint Mucsányi, Chase DuBois, Juntian Tao,
Wenxiang Xu, Lifu Huang, filevich, quake2005, nils-werner, Yiming Li, Marsel Khisamutdinov,
Francesco "Fuma" Fumagalli, Peilin Sun, Vincent Gurgul, qingfengtommy, Janmey Shukla, Mo Shan,
Kaan Sancak, regob, AlexSauer, Gopalakrishna Ramachandra, Tobias Uelwer, Chao Wang, Tian Cao,
Nicolas Corthorn, akash5474, kxxt, zxydi1992, Jacob Britton, Shuangchi He, zhmou, krahets, Jie-Han Chen,
Atishay Garg, Marcel Flygare, adtygan, Nik Vaessen, bolded, Louis Schlessinger, Balaji Varatharajan,
atgctg, Kaixin Li, Victor Barbaros, Riccardo Musto, Elizabeth Ho, azimjonn, Guilherme Miotto, Alessandro Finamore,
Joji Joseph, Anthony Biel, Zeming Zhao, shjustinbaek, gab-chen, nantekoto, Yutaro Nishiyama, Oren Amsalem,
Tian-MaoMao, Amin Allahyar, Gijs van Tulder, Mikhail Berkov, iamorphen, Matthew Caseres, Andrew Walsh,
pggPL, RohanKarthikeyan, Ryan Choi, and Likun Lei.

我们感谢 Amazon Web Services，尤其是 Wen-Ming Ye、George Karypis、Swami Sivasubramanian、Peter DeSantis、Adam Selipsky
和 Andrew Jassy，感谢他们在本书写作过程中给予的慷慨支持。如果没有可供支配的时间、资源、与同事的讨论
以及持续的鼓励，本书不可能问世。在本书的出版准备过程中，
Cambridge University Press 给予了卓越的支持。
我们感谢约稿编辑 David Tranah 的帮助与专业精神。


### 第二版贡献者

我们同样感谢过去四年里通过 GitHub 与讨论区报告勘误、建议数学与教学法上的澄清、修复失效链接和代码缺陷或提交 pull request 的众多社区成员，其中包括 Abhishek Gupta (\@abhishek-gupta2707), Akshaya Bali (\@akshayabali), Alankrit (\@alankrit02), Alexhead (\@Alexhead), Amirhossein (\@amirhosein-mesbah), Andrey (\@v4lproik), Andrii Oriekhov (\@andriyor), Ankit Kumar Singh (\@ankitkumarsingh19091995), Ashwinpathak20 (\@ashwinpathak20), Avinash (\@avinashscs), Baptiste (\@baptiste-pasquier), Basti564 (\@Basti564), Berke (\@berkeoral), Bhavesh Laddagiri (\@bhaveshladdagiri), Bjoernenz (\@bjoernenz), Brian Bartoldson (\@bartoldson), Catalin (\@catalin-sipos), Chaitanya (\@chaitanyab2001), Cuong V. Nguyen (\@ncv), Daniel (\@dakenf), Daniel (\@dani2442), Danishjeet Singh (\@danishjeet), dark_master (\@Dark_Master), Dd3607 (\@Dd3607), Denis Kazakov (\@Denis-Kazakov), Dilip (\@DilipSCU), doc_karl (\@Doc_Karl), DomonkosNagy (\@DomonkosNagy), Dongryeol Lee (\@dongryeol-lee), Dr.rer.nat (\@Dr.rer.nat), Duc (\@nguyenduc1102), Ebad Sayed (\@ebadsayed), Elvis (\@elvisesp), Emmett (\@emmett9001), EnesBerkSak (\@EnesBerkSak), Eurus (\@Eurus-Holmes), Evan (\@evanmiller), Evgenii (\@kaiser179), Fardin (\@fardinabbasi), Fenilgandhi (\@fenilgandhi), Fredrick (\@FriskyFred), Fzyzcjy (\@fzyzcjy), Georgy (\@goshik92), Glenn (\@glennmatlin), GoodMan (\@GoodMan666), Hannes (\@hannesdornbusch), Haocong Wang (\@HaocongWang), HappyB1rd (\@HappyB1rd), Harsh (\@Harsh8604), HenryJia (\@HenryJia), Himanshu (\@himanshurawlani), HyeongjinKim (\@HyeongjinKim), Inaki (\@InakiLPP), James (\@james-Howard), Jayanth (\@jayanthjayanth), Jcbl1 (\@jcbl1), Jiawei He (\@h-jiawei), Jinyang (\@jinyangyuan), Joe (\@joekakone), Jon (\@jontonsoup4), Jonathan (\@JonathanRayner), Juanlu (\@Juanlu001), Juha (\@kamiju), kishan_kc (\@Kishan_KC), L. Jia (\@L.Jia), Legin (\@Legin2022), Lieven (\@lievengovaerts), Lin (\@Lin13579), Lockon (\@Lockon007), Lorenzoh (\@lorenzoh), Luohao (\@luohao-brian), Mahmood (\@mahmood-taghavi), Manimaran (\@Manimaran-T), Marc (\@MarcBresson), Mark (\@Mark1001), Martin (\@mjirik), Matthieu (\@matthieubulte), Mhamed (\@mhamedbenhadj), Michael (\@michael-fonder), Mieszko (\@Mieszko4), Minato (\@Minato-namikaze), Moises (\@moises-b2), MrDiver (\@MrDiver), Noam (\@noamgot), Notplus (\@notplus), OvO (\@OvO), Pan (\@pan-x-c), Phumtawan (\@Phumtawan), Piotrek (\@piotrek-k), prajwal_pitlehra (\@Prajwal_Pitlehra), Qaq (\@qaq), Ranis (\@ranisalt), Robert (\@robert-abc), Saketh (\@sakethram), Sam (\@SamFancher), Satvik (\@Satvik-Garg), Sepehr (\@sepehr-gh), Sepehr (\@sepehrnoey), Shichao (\@shichaoy), Shiva (\@shiva-sankaran), Smsxgz (\@smsxgz), Sravan (\@sravan-s), Stest2012 (\@stest2012), Tirth (\@Tirth27), Tushar (\@tusharmaurya), Verify (\@verify-code), Victor (\@victor-iyi), Wj (\@wj-Mcat), Xinyu (\@xinyu-dev), and Yibo (\@yibotongxue).

我们还感谢以下读者在论坛和仓库上的积极参与、反馈和技术讨论：

Amritansh (\@Amritansh), Angad (\@Angad_Sandhu), anh_tuan_bui (\@Anh_Tuan_Bui), arijit_das (\@Arijit_Das), Artyom (\@artyompal), carlos_arriaga (\@Carlos_Arriaga), Daniel, David (\@d_c), Fan (\@Fan_Gu), Hanker (\@Hanker), Igor (\@igormorgado), Jeet (\@Jeet), Jonathan (\@jonathan-code-r), mahmoud_taha (\@Mahmoud_Taha), Marios (\@marios_g), Mark (\@Mark_Hall), max_ah (\@Max_Ah), Maxe (\@Maxe), Mugen (\@Mugen), Nishant (\@Nishant_Thakur), Porter (\@Porter), Raj (\@Raj), Rling (\@Rling), and Sansui (\@Sansui).



:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/18)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/20)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/186)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/17963)
:end_tab:

<!-- slides -->

::: {.slide title="D2L 代码基座"}
D2L notebook 使用来自 `d2l` 包的共享导入与辅助函数。标有
`#@save` 的代码块被导出到该包中，使后续 notebook 能专注于
模型本身，而不必重复准备代码。库的头部文件不过是
一些导入，并把本模块绑定为名字 `d2l`：

~~~python
#@save
import math
import sys
from matplotlib import pyplot as plt
...
d2l = sys.modules[__name__]
~~~
:::

::: {.slide title="框架专属导入"}
每个后端标签页导入全书用到的张量库、神经网络层、
数据变换与实用工具。公共的 `d2l` 命名空间保持一致，
而实现则随标签页切换。

@preface-code-2

:::

::: {.slide title="如何阅读后续 Notebook"}
- `#@save` 表示该代码成为可复用 `d2l`
  库的一部分。
- `#@tab` 标记 MXNet、PyTorch、TensorFlow 或 JAX
  的后端专属代码。
- 大多数章节讲授算法；本前言则说明这些共享的名字
  和导入从何而来。
:::
