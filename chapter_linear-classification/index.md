# 线性分类
:label:`chap_classification`

在 :numref:`chap_regression` 中，我们的目标是预测一个连续量，比如一套房子的售价。许多任务要的却是一个离散类别：线上目录里的一张照片拍的是衬衫、外套或凉鞋，从来不是任何东西的"5.5"。简单地给类别编号 1 到 10 再跑线性回归会败得很惨：它强加了任意的顺序，仿佛套头衫正好落在长裤与连衣裙的中间，还让模型无法表达校准过的不确定性（"最像衬衫，也可能是套头衫"）。

令人高兴的是，回归训练的机器几乎全部——小批量数据加载器、向量化的前向计算、自动微分、小批量 SGD——可以原样搬进*分类*。只有三处配料变了：我们用*独热向量*表示无序类别，为每个类别计算一个线性分数（*logit*）并经 *softmax* 函数归一化成概率分布，再把平方误差换成*交叉熵损失*（在类别标签模型下由最大似然导出，正如平方误差源自高斯噪声）。本书几乎每个神经分类器，一直到大型语言模型，都以这个 softmax 层收尾、在这个损失下训练。

我们先建立 softmax 回归与交叉熵损失的公式，推导其残差梯度 $\hat{\mathbf{y}} - \mathbf{y}$，并把它与 Shannon 的信息论连接（:numref:`sec_softmax`）。然后构建可复用的 `FashionMNIST` 图像流水线（:numref:`sec_fashion_mnist`），从零实现与简洁实现 softmax 回归（:numref:`sec_softmax_scratch`），用混淆矩阵与学到的 $28 \times 28$ 模板诊断错误，同时用融合的 log-sum-exp 损失治愈浮点溢出与下溢。

分类与回归分道扬镳之处在于*评估*与*部署*，那是本章的下半场。凡正样本稀少或错误代价不等时，裸准确率都会误导，由此引出查准率、查全率、代价敏感的阈值与校准诊断（:numref:`sec_classification`）。即便类别均衡，有限的测试集也带着统计误差棒，且在反复复用下逐渐侵蚀，于是我们走向 Hoeffding 界、自适应过拟合与 Vapnik--Chervonenkis（VC）理论（:numref:`chap_classification_generalization`）。最后，:numref:`sec_environment-and-distribution-shift` 追问当部署数据漂离训练分布时会发生什么，发展出重要性加权的协变量偏移修正、基于混淆矩阵的标签偏移估计，以及对失控反馈回路的防御。

```toc
:maxdepth: 2

softmax-regression
image-classification-dataset
softmax-regression-scratch
classification
generalization-classification
environment-and-distribution-shift
```

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §3]{.kicker}

面向分类的线性神经网络：从 logits 到可信的决策<br>**独热标签 · softmax · 交叉熵 · Fashion-MNIST · 校准 · 泛化 · 分布偏移**
:::
:::

::: {.slide title="为什么分类需要自己的损失与诊断"}
[核心挑战]{.kicker}

::: {.cols .vc}
::: {.col}
预测无序的离散类别（$y \in \{1, \ldots, q\}$）在三个根本之处偏离连续回归：

- **任意的整数编码扭曲几何：** 在平方损失下给十件服装编号 $1$ 到 $10$，T 恤（$1$）$\to$ 靴子（$10$）所受的惩罚是 T 恤（$1$）$\to$ 长裤（$2$）的 $81\times$。
- **裸准确率掩盖不对称的失败：** 在 $1\%$ 患病率下，永远预测*健康*拿到 $99\%$ 准确率，却检出 $0\%$ 的病人。
- **测试集只为自己的分布作保：** 源准确率 $85\%$ 的线性模型，在部署偏移下可能跌到约 $50\%$。
:::

::: {.col .fig .big}
@fig:ch03-cls-why-classification
:::
:::
:::

::: {.slide title="从回归到分类：什么变了"}
[建模配方]{.kicker}

::: {.cols .vc}
::: {.col}
我们的回归训练流水线——小批量加载器、向量化的 GEMM、自动微分与 SGD——原样沿用，只做三项针对性升级：

- **独热目标与多 logit 输出头：** 把标量 $y \in \mathbb{R}$ 与 $\hat{y}$ 换成独热 $\mathbf{y} \in \{0, 1\}^q$ 与 $q$ 个仿射 logits $\mathbf{o} = \mathbf{W}^\top\mathbf{x} + \mathbf{b}$，经 $\hat{\mathbf{y}} = \mathrm{softmax}(\mathbf{o})$ 归一化。
- **交叉熵似然损失：** 把高斯平方误差换成类别负对数似然 $l(\mathbf{y}, \hat{\mathbf{y}}) = -\sum_{j=1}^q y_j \log \hat{y}_j = -\log \hat{y}_y$。
- **完全相同的残差梯度形式：** logit 梯度简化为 $\nabla_{\mathbf{o}}\, l = \hat{\mathbf{y}} - \mathbf{y}$（预测减目标）。
:::

::: {.col .fig .big}
@fig:ch03-cls-reg-vs-cls
:::
:::
:::

::: {.slide title="第 §{num:chap_classification} 章的架构与路线图"}
[章路线图]{.kicker}

::: {.cols .vc}
::: {.col}
六个小节从数学公式与基准数据推进到实现、决策指标、统计保证与部署稳健性：

- **模型与流水线（§{sec_softmax}–§{sec_softmax_scratch}）：** softmax 概率、交叉熵损失、Fashion-MNIST `DataModule`（$60\text{k} + 10\text{k}$ 件服装）、`Classifier` 基类、$10\times 10$ 混淆矩阵与融合的 LogSumExp 损失。
- **决策、界与偏移（§{sec_classification}–§{sec_environment-and-distribution-shift}）：** 查准率/查全率、贝叶斯代价阈值、ECE 校准、测试集误差棒（$\le 0.5/\sqrt{n}$）、自适应过拟合、VC 维与协变量/标签偏移修正。
:::

::: {.col .fig .big}
@fig:ch03-cls-roadmap
:::
:::
:::

::: {.slide title="贯穿每一小节的具体运行基准"}
[经验锚点]{.kicker}

::: {.cols .vc}
::: {.col}
本章的每个概念都锚定在具体数字与可复现的实验上：

- **核心模型（§{sec_softmax}–§{sec_softmax_scratch}）：** $2\times 2$ 的玩具 logits $(1.0, 2.2, 0.3) \to (0.21, 0.69, 0.10)$（$0.37\text{ nats}$）；$7{,}850$ 参数的 Fashion-MNIST 分类器 $10$ 个 epoch 达约 $83\%$ 验证准确率。
- **审计与偏移（§{sec_classification}–§{sec_environment-and-distribution-shift}）：** $1\%$ 患病率的筛查（$90\%$ 查全率 $\to 15.4\%$ 查准率，$100:1$ 代价下 $\tau^* \approx 1\%$）；$n=10\text{k}$ 时 $\pm 0.7\%$ 的正态半径对 $\pm 1.4\%$ 的 Hoeffding 半径；重要性加权（约 $55\% \to 95\%$）与 $\mathbf{C}^{-1}\boldsymbol{\mu}$ 的标签偏移恢复。
:::

::: {.col .fig .big}
@fig:ch03-cls-benchmarks
:::
:::
:::

::: {.slide title="概念自查与章学习指南"}
[自我评估]{.kicker}

在进入 §{sec_softmax} 之前，先用三个基础问题检验你的直觉——它们正是本章的动机：

1. **输出数量：** 为什么 $28 \times 28$ 图像上的十分类线性分类器需要 $7{,}850$ 个参数，而不是线性回归用的 $785$ 个？
2. **数值范围：** 在单精度浮点（`float32`）中，为什么计算 $\exp(1000) / (\exp(1000) + \exp(0) + \exp(0))$ 返回 `NaN`，尽管数学上该比值就是 $1$？
3. **评估精度：** 若两个模型在 $10{,}000$ 张图像的测试集、约 $83\%$ 准确率处相差 $0.3$ 个百分点，这个差距在统计上能和抽样噪声区分开吗？

::: {.d2l-note .fragment .fade-up}
**答案：** **(1)** $q = 10$ 个类别各自需要自己的 $784$ 像素权重向量 $\mathbf{w}_j$ 与偏置 $b_j$ 来为类别 $j$ 对其余类别打分（$784 \times 10 + 10 = 7{,}850$）。**(2)** `float32` 在 $\exp(88.7) \approx 3.4 \times 10^{38}$ 附近溢出为 `inf`，把比值变成 $\infty / \infty = \texttt{NaN}$；先减去 $\max_k o_k = 1000$ 便让所有指数 $\le 0$。**(3)** 不能：在 $\epsilon = 0.17$、$n = 10{,}000$ 处，单个模型的标准误差是 $\sqrt{0.17 \times 0.83 / 10{,}000} \approx 0.38$ 个百分点（$95\%$ 半径 $\pm 0.74$ 个百分点）。
:::
:::
