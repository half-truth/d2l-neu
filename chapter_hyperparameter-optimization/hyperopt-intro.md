```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('pytorch', 'tensorflow', 'jax')
```

# 什么是超参数优化？
:label:`sec_what_is_hpo`

在前面的章节中我们已经看到，深度神经网络带有大量需要在训练过程中学习的参数或权重。除此之外，每个神经网络还有额外的*超参数*需要用户来配置。例如，为了确保随机梯度下降收敛到训练损失的一个局部最优（见 :numref:`chap_optimization`），我们必须调整学习率和批量大小。为了避免在训练数据集上过拟合，我们可能需要设置正则化参数，比如权重衰减（weight decay，见 :numref:`sec_weight_decay`）或暂退法（dropout，见 :numref:`sec_dropout`）。我们可以通过设置层数以及每层的单元数或过滤器数（即有效权重数）来定义模型的容量与归纳偏置。

遗憾的是，我们不能简单地通过最小化训练损失来调整这些超参数，因为这会导致在训练数据上过拟合。例如，把 dropout 或权重衰减这样的正则化参数设为零会带来较小的训练损失，但可能损害泛化性能。

![典型的机器学习工作流：用不同的超参数多次训练模型。](../img/ml_workflow.svg)
:label:`ml_workflow`

如果没有其他形式的自动化，超参数就只能以试错的方式手动设定，这构成了机器学习工作流中耗时且困难的一部分。例如，考虑在 CIFAR-10 上训练一个 ResNet（见 :numref:`sec_resnet`），这在 Amazon Elastic Cloud Compute (EC2) 的 `g4dn.xlarge` 实例上需要两个多小时。哪怕只是依次尝试十种超参数配置，也要花费大约一天的时间。更糟的是，超参数通常无法在不同架构和数据集之间直接迁移 :cite:`feurer-arxiv22,wistuba-ml18,bardenet-icml13a`，需要针对每个新任务重新优化。此外，对大多数超参数而言并不存在经验法则，要找到合理的取值需要专家知识。

*超参数优化（hyperparameter optimization，HPO）*算法旨在以有原则的自动化方式解决这一问题 :cite:`feurer-automlbook18a`，它把这个问题表述为一个全局优化问题。默认的目标是留出验证集上的误差，但原则上也可以是任何其他业务指标。它可以与次要目标（如训练时间、推理时间或模型复杂度）相结合，或受其约束。

最近，超参数优化被扩展为*神经架构搜索（neural architecture search，NAS）* :cite:`elsken-arxiv18a,wistuba-arxiv19`，其目标是发现全新的神经网络架构。与经典 HPO 相比，NAS 的计算开销更大，需要额外的努力才能在实践中保持可行。HPO 和 NAS 都可以视为 AutoML :cite:`hutter-book19a` 的子领域，后者旨在自动化整个机器学习流水线。

在本节中，我们将介绍 HPO，并展示如何自动找到 :numref:`sec_softmax_concise` 中介绍的逻辑回归示例的最优超参数。

## 优化问题
:label:`sec_definition_hpo`

我们从一个简单的玩具问题开始：搜索 :numref:`sec_softmax_concise` 中多类逻辑回归模型 `SoftmaxRegression` 的学习率，使其在 Fashion MNIST 数据集上的验证误差最小。虽然批量大小或训练轮数等其他超参数也值得调节，但为了简单起见，我们只关注学习率。

```{.python .input #hyperopt-intro-the-optimization-problem}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #hyperopt-intro-the-optimization-problem}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #hyperopt-intro-the-optimization-problem}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #hyperopt-intro-the-optimization-problem-1}
%%tab pytorch, tensorflow, jax
from scipy import stats
```

在运行 HPO 之前，我们首先需要定义两个要素：目标函数和配置空间。

### 目标函数

学习算法的性能可以看作一个函数 $f: \mathcal{X} \rightarrow \mathbb{R}$，它把超参数空间 $\mathbf{x} \in \mathcal{X}$ 映射到验证损失。每评估一次 $f(\mathbf{x})$，我们都要训练并验证一次机器学习模型，对于在大型数据集上训练的深度神经网络来说，这可能非常耗费时间和算力。给定准则 $f(\mathbf{x})$，我们的目标是找到 $\mathbf{x}_{\star} \in \mathrm{argmin}_{\mathbf{x} \in \mathcal{X}} f(\mathbf{x})$。

没有简单的方法可以计算 $f$ 关于 $\mathbf{x}$ 的梯度，因为这需要把梯度传播穿过整个训练过程。虽然最近有一些工作 :cite:`maclaurin-icml15,franceschi-icml17a` 尝试用近似的“超梯度”来驱动 HPO，但现有方法都还无法与最先进的方法竞争，这里我们不再讨论。此外，评估 $f$ 的计算开销要求 HPO 算法用尽可能少的样本逼近全局最优。

神经网络的训练是随机的（例如，权重被随机初始化，小批量被随机采样），因此我们的观测带有噪声：$y \sim f(\mathbf{x}) + \epsilon$，其中我们通常假设观测噪声 $\epsilon \sim \mathcal{N}(0, \sigma^2)$服从高斯分布。

面对所有这些挑战，我们通常力求快速找出一小组表现良好的超参数配置，而不是精确命中全局最优。然而，由于大多数神经网络模型的计算需求巨大，即便如此也可能需要数天或数周的计算。我们将在 :numref:`sec_mf_hpo` 中探讨如何通过分布式搜索或使用评估代价更低的目标函数近似来加速优化过程。

我们从计算模型验证误差的方法开始。

```{.python .input #hyperopt-intro-the-objective-function-1  n=8}
%%tab pytorch, tensorflow, jax
class HPOTrainer(d2l.Trainer):  #@save
    def validation_error(self):
        return 1 - self.validate()['acc']
```

我们针对超参数配置 `config`（由 `learning_rate` 组成）优化验证误差。每次评估时，我们把模型训练 `max_epochs` 个轮次，然后计算并返回其验证误差：

```{.python .input #hyperopt-intro-the-objective-function-2  n=5}
%%tab pytorch
def hpo_objective_softmax_classification(config, max_epochs=8):
    learning_rate = config["learning_rate"]
    trainer = d2l.HPOTrainer(max_epochs=max_epochs)
    data = d2l.FashionMNIST(batch_size=256)
    model = d2l.SoftmaxRegression(num_outputs=10, lr=learning_rate)
    trainer.fit(model=model, data=data)
    return trainer.validation_error()
```

```{.python .input #hyperopt-intro-the-objective-function-2  n=5}
%%tab tensorflow
def hpo_objective_softmax_classification(config, max_epochs=8):
    learning_rate = config["learning_rate"]
    trainer = d2l.HPOTrainer(max_epochs=max_epochs)
    data = d2l.FashionMNIST(batch_size=16)
    model = d2l.SoftmaxRegression(num_outputs=10, lr=learning_rate)
    trainer.fit(model=model, data=data)
    return float(trainer.validation_error())
```

```{.python .input #hyperopt-intro-the-objective-function-2  n=5}
%%tab jax
def hpo_objective_softmax_classification(config, max_epochs=8):
    learning_rate = config["learning_rate"]
    trainer = d2l.HPOTrainer(max_epochs=max_epochs)
    data = d2l.FashionMNIST(batch_size=16)
    model = d2l.SoftmaxRegression(num_outputs=10, lr=learning_rate)
    trainer.fit(model=model, data=data)
    return float(trainer.validation_error())
```

### 配置空间
:label:`sec_intro_config_spaces`

除了目标函数 $f(\mathbf{x})$ 之外，我们还需要定义要优化的可行集 $\mathbf{x} \in \mathcal{X}$，即所谓的*配置空间*（configuration space）或*搜索空间*（search space）。对于我们的逻辑回归示例，我们将使用：

```{.python .input #hyperopt-intro-the-configuration-space  n=6}
config_space = {"learning_rate": stats.loguniform(1e-4, 1)}
```

这里我们使用了 SciPy 的 `loguniform` 对象，它表示 $\log_{10}$ 空间中 -4 到 0 之间的均匀分布（即 $10^{-4}$ 到 $10^{0}=1$ 之间的值）。这个对象允许我们从该分布中采样随机变量。

每个超参数都有一个数据类型，例如 `learning_rate` 的 `float`，以及一个封闭的有界范围（即下界和上界）。我们通常为每个超参数指定一个先验分布（如均匀分布或对数均匀分布）并从中采样。一些正的参数（如 `learning_rate`）最好用对数尺度表示，因为最优值之间可能相差几个数量级；而另一些参数（如动量）则适合线性尺度。

下面我们展示一个简单的配置空间示例，它由多层感知机的典型超参数组成，包括它们的类型和标准范围。


: 多层感知机的示例配置空间。
:label:`tab_example_configspace`

| 名称                | 类型        |超参数范围                      | log 尺度 |
|:-----------:|:---------:|:---------------------:|:-------:|
| 学习率              | float       |      $[10^{-6},10^{-1}]$       |    是    |
| 批量大小            | integer     |           $[8,256]$            |    是    |
| 动量                | float       |           $[0,0.99]$           |    否     |
| 激活函数             | categorical | $\{\textrm{tanh}, \textrm{relu}\}$ |     -     |
| 单元数              | integer     |          $[32, 1024]$          |    是    |
| 层数                | integer     |            $[1, 6]$            |    否     |



一般来说，配置空间 $\mathcal{X}$ 的结构可能很复杂，可能与 $\mathbb{R}^d$ 有很大不同。在实践中，一些超参数可能依赖于其他超参数的值。例如，假设我们尝试调节多层感知机的层数，以及每一层的单元数。第 $l\textrm{-th}$ 层的单元数只有在网络至少有 $l+1$ 层时才有意义。这些高级 HPO 问题超出了本章的范围，感兴趣的读者可以参阅 :cite:`hutter-lion11a,jenatton-icml17a,baptista-icml18a`。

配置空间在超参数优化中扮演着重要角色，因为任何算法都无法找到配置空间中不包含的东西。另一方面，如果范围过大，寻找性能良好配置的计算预算可能变得不可行。

## 随机搜索
:label:`sec_rs`

*随机搜索*（random search）:cite:`bergstra-jmlr12a` 是我们将要考虑的第一个超参数优化算法。随机搜索的主要思想是从配置空间中独立采样，直到预定义的预算（例如最大迭代次数）耗尽，然后返回观测到的最优配置。所有评估都可以独立并行执行（见 :numref:`sec_rs_async`），但为了简单起见，这里我们使用顺序循环。

```{.python .input #hyperopt-intro-random-search-1  n=7}
errors, values = [], []
num_iterations = 5

for i in range(num_iterations):
    learning_rate = config_space["learning_rate"].rvs()
    print(f"Trial {i}: learning_rate = {learning_rate}")
    y = hpo_objective_softmax_classification({"learning_rate": learning_rate})
    print(f"    validation_error = {y}")
    values.append(learning_rate)
    errors.append(y)
```

最优学习率就是验证误差最低的那个。

```{.python .input #hyperopt-intro-random-search-2  n=7}
best_idx = np.argmin(errors)
print(f"optimal learning rate = {values[best_idx]}")
```

由于其简单性和通用性，随机搜索是最常用的 HPO 算法之一。它不需要任何复杂的实现，只要能为每个超参数定义某种概率分布，就可以应用于任何配置空间。

遗憾的是，随机搜索也有一些缺点。首先，它不会根据迄今为止收集到的观测结果调整采样分布，因此它采样到一个性能较差的配置和一个性能较好的配置的概率是相同的。其次，所有配置花费的资源都相同，尽管有些配置可能初始表现很差，并且不太可能超越之前见过的配置。

在接下来的几节中，我们将研究更节省样本的超参数优化算法，它们通过使用模型来引导搜索，从而克服随机搜索的缺点。我们还将研究那些自动停止评估性能较差配置的算法，以加速优化过程。

## 小结

在本节中，我们介绍了超参数优化（HPO），以及如何通过定义配置空间和目标函数将其表述为一个全局优化问题。我们还实现了第一个 HPO 算法——随机搜索，并将其应用到一个简单的 softmax 分类问题上。

随机搜索虽然非常简单，但它比网格搜索（grid search）更好，后者只是评估一组固定的超参数。随机搜索在一定程度上缓解了维数灾难 :cite:`bellman-science66`，并且如果准则主要依赖于超参数的一个小子集，它可能比网格搜索高效得多 :cite:`bergstra-jmlr12a`。

## 练习

1. 在本章中，我们优化的是模型在不相交的训练集上训练之后的验证误差。为简单起见，我们的代码使用了 `Trainer.val_dataloader`，它映射到围绕 `FashionMNIST.val` 的一个加载器。
    1. 说服自己（通过查看代码）：这意味着我们使用原始的 FashionMNIST 训练集（60000 个样本）进行训练，并使用原始的*测试集*（10000 个样本）进行验证。
    2. 为什么这种做法可能有问题？提示：重读 :numref:`sec_generalization_basics`，特别是关于*模型选择*的部分。
    3. 我们本应该怎么做？
2. 随机搜索从配置空间中独立抽取 $n$ 个配置。设 $F$ 为单个随机配置的验证误差的累积分布函数，并假设 $F$ 是连续的。
    1. 证明：以概率 $1-(1-q)^n$，$n$ 个配置中最好的那个的误差低于 $F^{-1}(q)$，也就是说，按采样分布衡量，它位于配置空间中最好的比例为 $q$ 的部分之内。随机搜索需要多少次试验才能以 0.95 的概率在最好的 5% 中找到一个配置？
    2. 设 $y_1, \ldots, y_n$ 为 $n$ 个验证误差。证明 $F(\min_i y_i)$ 的期望为 $1/(n+1)$。需要多少次试验这个期望才会降到 0.01？
    3. 现在假设评估带有噪声，$y_i = f(\mathbf{x}_i) + \epsilon_i$，如 :numref:`sec_definition_hpo` 所述，并且假设所有 $n$ 个配置具有相同的值 $f(\mathbf{x}_i) = f_0$。证明当 $n \geq 2$ 时 $\mathbb{E}[\min_i y_i] < f_0$。这对随机搜索为其最优配置报告的验证误差意味着什么？你会如何获得该配置误差的无偏估计？
3. 在学习率 `np.logspace(-4, 0, 9)` 这九个取值处评估 `hpo_objective_softmax_classification`，并在对数坐标轴上绘制验证误差随学习率变化的曲线（`d2l.plot` 接受参数 `xscale='log'`）。
    1. 在你的网格分辨率下，报告验证误差落在你观测到的最小误差 0.01 之内的学习率范围。
    2. 计算从 `config_space["learning_rate"]` 中抽取一次落入该范围的概率，以及在 $[10^{-4}, 1]$ 上均匀分布时的相同概率。对于这两个分布，各需要多少次随机搜索的试验才能以 0.95 的概率至少采样到该范围内的一个学习率？
    3. 哪个分布更适合这个问题？在看到图之前你会选择哪一个，为什么？
4. 我们在上面说过，用梯度下降做超参数优化非常困难。考虑一个小问题，例如在 FashionMNIST 数据集上训练一个两层感知机（:numref:`sec_mlp-implementation`），批量大小为 256。我们想调节 SGD 的学习率，以最小化训练一个轮次后的某个验证指标。
    1. 为什么不能为此使用验证*误差*？你会使用验证集上的什么指标？
    2. （大致地）勾画训练一个轮次后该验证指标的计算图。你可以假设初始权重和超参数（如学习率）是该图的输入节点。提示：重读 :numref:`sec_backprop` 中关于计算图的内容。
    3. 粗略估计在该图上进行一次前向传播时你需要存储的浮点数值数量。提示：FashionMNIST 有 60000 个样本。假设所需的内存由每一层之后的激活值主导，并在 :numref:`sec_mlp-implementation` 中查找各层的宽度。
    4. 除了所需的巨大计算量和存储量之外，基于梯度的超参数优化还会遇到哪些其他问题？提示：重读 :numref:`sec_numerical_stability` 中关于梯度消失和梯度爆炸的内容。
    5. *进阶*：阅读 :cite:`maclaurin-icml15`，了解一种优雅（但仍有些不实用）的基于梯度的 HPO 方法。
5. 网格搜索是另一种 HPO 基线方法：我们为每个超参数定义一个等间距的网格，然后遍历（组合的）笛卡尔积来给出配置。
    1. 我们在上面说过，当准则主要依赖于一小部分超参数时，对于包含大量超参数的 HPO，随机搜索可能比网格搜索高效得多。为什么会这样？提示：阅读 :citet:`bergstra-jmlr12a`。


:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/12090)
:end_tab:

:begin_tab:`tensorflow`
[Discussions](https://d2l.discourse.group/t/12090)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/12090)
:end_tab:

<!-- slides -->

::: {.slide title="什么是超参数优化？"}
超参数是你在梯度下降*之外*调节的旋钮：学习率、批量大小、
深度、dropout 率。通常有 5–20 个；验证损失是非凸的、
带噪声的、代价高昂的——每种设置都需要一次完整的训练。

**超参数优化**（HPO）将调节自动化。最简单的变体是
**随机搜索**——从先验中采样配置，评估，保留最优。
:::

::: {.slide title="HPO 工作流"}
![用不同的超参数训练多个模型，挑出最好的。](../img/ml_workflow.svg){width=82%}

随机搜索优于网格搜索和大多数手工调节。
更聪明的算法（贝叶斯优化、Hyperband）将在后面介绍。
:::

::: {.slide title="形式化 HPO"}
求 $\mathbf{x}^* = \arg\min_{\mathbf{x} \in \mathcal{X}} f(\mathbf{x})$
其中 $f$ 是用超参数 $\mathbf{x}$ 训练之后的验证误差，
$\mathcal{X}$ 是
**配置空间**——离散与连续范围的结构化乘积。

@hyperopt-intro-the-optimization-problem
:::

::: {.slide title="目标函数：训练 + 评估"}
我们优化的“函数”就是“用该配置训练一个模型，
返回验证误差”。把它封装成一个整洁的可调用对象：

@hyperopt-intro-the-objective-function-1

. . .

@hyperopt-intro-the-objective-function-2
:::

::: {.slide title="配置空间"}
一个结构化的空间——学习率用对数均匀分布
（跨越多个数量级），层数用均匀整数，
激活函数用类别变量：

@hyperopt-intro-the-configuration-space
:::

::: {.slide title="随机搜索"}
迭代：抽取随机配置，评估，记录。保留目前
看到的最优者。极其简单，却出奇地有效：

@-hyperopt-intro-random-search-1

. . .

循环结束后，当前最优就是验证误差最低的那次试验：

@hyperopt-intro-random-search-2
:::

::: {.slide title="随机搜索（续）：试验日志"}
::: {.cols .vc}
::: {.col}
@!hyperopt-intro-random-search-1
:::

::: {.col .narrow}
- 图中显示的是**最后一次**试验的训练曲线。
- 日志列出了每次试验的学习率和验证误差。
:::
:::
:::

::: {.slide title="回顾"}
- HPO = 在结构化的配置空间上优化一个带噪声、
  代价高昂的黑盒函数。
- 在适度预算下，随机搜索 ≫ 网格搜索——Bergstra
  与 Bengio 2012 用实验证实了这一点。
- 随机搜索也是每个花哨的 HPO 算法都必须
  战胜的自然基线。
- 接下来：API 抽象、异步并行搜索、
  多保真度（Hyperband、ASHA）。
:::
