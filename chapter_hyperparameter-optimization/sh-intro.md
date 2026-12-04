```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('pytorch', 'tensorflow', 'jax')
```

# 多保真超参数优化
:label:`sec_mf_hpo`

即使在中等规模的数据集上，训练神经网络的代价也可能很高。根据配置空间的规模（:numref:`sec_intro_config_spaces`），超参数优化需要数十到数百次函数评估才能找到一个表现良好的超参数配置。正如我们在 :numref:`sec_rs_async` 中看到的，我们可以利用并行资源显著加快 HPO 的整体墙钟时间，但这并不能减少所需的计算总量。

在本节中，我们将展示如何加快超参数配置的评估速度。随机搜索等方法为每次超参数评估分配相同数量的资源（例如轮数、训练数据点数）。:numref:`img_samples_lc` 描绘了一组用不同超参数配置训练的神经网络的学习曲线。仅仅几个轮次之后，我们就能在视觉上区分出表现良好和表现欠佳的配置。然而，学习曲线是有噪声的，我们可能仍然需要完整的 100 个轮次才能确定表现最好的那一个。

![随机超参数配置的学习曲线](../img/samples_lc.svg)
:label:`img_samples_lc`

多保真超参数优化将更多资源分配给有前途的配置，并及早停止表现不佳的评估。这加快了优化过程，因为在相同的总资源量下，我们可以尝试更多的配置。

更正式地，我们扩展 :numref:`sec_definition_hpo` 中的定义，使目标函数 $f(\mathbf{x}, r)$ 获得一个额外的输入 $r \in [r_{\mathrm{min}}, r_{\mathrm{max}}]$，用以指定我们愿意为评估配置 $\mathbf{x}$ 而花费的资源量。我们假设误差 $f(\mathbf{x}, r)$ 随 $r$ 递减，而计算成本 $c(\mathbf{x}, r)$ 随 $r$ 递增。通常，$r$ 表示训练神经网络的轮数，但它也可以是训练子集的大小或交叉验证的折数。

```{.python .input #sh-intro-multi-fidelity-hyperparameter-optimization}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #sh-intro-multi-fidelity-hyperparameter-optimization}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #sh-intro-multi-fidelity-hyperparameter-optimization}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #sh-intro-multi-fidelity-hyperparameter-optimization-1}
%%tab pytorch, tensorflow, jax
from collections import defaultdict
from scipy import stats
```

```{.python .input #sh-intro-multi-fidelity-hyperparameter-optimization-2}
%%tab pytorch, tensorflow, jax
d2l.set_figsize()
```

## 连续减半
:label:`sec_mf_hpo_sh`

将随机搜索改造以适配多保真设置的最简单方法之一是*连续减半*（successive halving）:cite:`jamieson-aistats16,karnin-icml13`。其基本思想是：从 $N$ 个配置出发（例如从配置空间中随机采样得到），每个配置只训练 $r_{\mathrm{min}}$ 个轮次。然后，我们丢弃表现最差的一部分试验，让余下的试验训练更久。反复迭代这一过程，越少的试验运行得越久，直到至少有一个试验达到 $r_{\mathrm{max}}$ 个轮次。

更正式地，考虑最小预算 $r_{\mathrm{min}}$（例如 1 个轮次）、最大预算 $r_{\mathrm{max}}$（例如前文示例中的 `max_epochs`）以及减半常数 $\eta\in\{2, 3, \dots\}$。为简单起见，假设 $r_{\mathrm{max}} = r_{\mathrm{min}} \eta^K$，其中 $K \in \mathbb{N}$。那么初始配置的数量为 $N = \eta^K$。让我们定义级（rung）的集合 $\mathcal{R} = \{ r_{\mathrm{min}}, r_{\mathrm{min}}\eta, r_{\mathrm{min}}\eta^2, \dots, r_{\mathrm{max}} \}$。

一轮连续减半的进行方式如下。我们首先运行 $N$ 个试验直到第一级 $r_{\mathrm{min}}$。对验证误差排序后，我们保留最好的 $1 / \eta$ 比例（即 $\eta^{K-1}$ 个配置），并丢弃其余全部。存活下来的试验在下一级（$r_{\mathrm{min}}\eta$ 个轮次）继续训练，然后重复这一过程。在每一级，有 $1 / \eta$ 比例的试验存活，它们的训练预算则以 $\eta$ 倍扩大。由于 $N$ 取了这个特定的值，最终只有一个试验会被训练到完整预算 $r_{\mathrm{max}}$。一旦这样一轮连续减半结束，我们就用一组新的初始配置开始下一轮，如此迭代，直到总预算用完。

![随机超参数配置的学习曲线。](../img/sh.svg)
:label:`fig_sh_learning_curves`

我们继承 :numref:`sec_api_hpo` 中的 `HPOScheduler` 基类来实现连续减半，从而允许一个通用的 `HPOSearcher` 对象来采样配置（在下面的示例中，它将是一个 `RandomSearcher`）。此外，用户需要把最小资源 $r_{\mathrm{min}}$、最大资源 $r_{\mathrm{max}}$ 和 $\eta$ 作为输入传入。在我们的调度器内部，我们维护一个队列，存放当前级 $r_i$ 尚待评估的配置。每次跳到下一级时，我们都会更新这个队列。

```{.python .input #sh-intro-successive-halving-1  n=2}
%%tab pytorch, tensorflow, jax
class SuccessiveHalvingScheduler(d2l.HPOScheduler):  #@save
    def __init__(self, searcher, eta, r_min, r_max, prefact=1):
        self.save_hyperparameters()
        # Compute K, which is later used to determine the number of configurations
        self.K = int(np.log(r_max / r_min) / np.log(eta))
        # Define the rungs
        self.rung_levels = [r_min * eta ** k for k in range(self.K + 1)]
        if r_max not in self.rung_levels:
            # The final rung should be r_max
            self.rung_levels.append(r_max)
            self.K += 1
        # Bookkeeping
        self.observed_error_at_rungs = defaultdict(list)
        self.all_observed_error_at_rungs = defaultdict(list)
        # Our processing queue
        self.queue = []
```

一开始队列为空，我们用 $n = \textrm{prefact} \cdot \eta^{K}$ 个配置填充它，这些配置首先在最小的级 $r_{\mathrm{min}}$ 上被评估。在这里，$\textrm{prefact}$ 允许我们在不同的上下文中复用代码。就本节而言，我们固定 $\textrm{prefact} = 1$。每当有资源空闲、`HPOTuner` 对象调用 `suggest` 函数时，我们就从队列中返回一个元素。一旦我们完成一轮连续减半——即在最高资源级别 $r_{\mathrm{max}}$ 上评估完所有存活的配置并且队列为空——我们就用一组新的随机采样的配置重新开始整个过程。

```{.python .input #sh-intro-successive-halving-2  n=12}
%%tab pytorch, tensorflow, jax
@d2l.add_to_class(SuccessiveHalvingScheduler)  #@save
def suggest(self):
    if len(self.queue) == 0:
        # Start a new round of successive halving
        # Number of configurations for the first rung:
        n0 = int(self.prefact * self.eta ** self.K)
        for _ in range(n0):
            config = self.searcher.sample_configuration()
            config["max_epochs"] = self.r_min  # Set r = r_min
            self.queue.append(config)
    # Return an element from the queue
    return self.queue.pop()
```

当我们收集到一个新的数据点时，首先更新搜索器模块。然后我们检查是否已经收集齐当前级的全部数据点。如果是，我们就对所有配置排序，把最好的 $\frac{1}{\eta}$ 比例的配置推入队列。

```{.python .input #sh-intro-successive-halving-3  n=4}
%%tab pytorch, tensorflow, jax
@d2l.add_to_class(SuccessiveHalvingScheduler)  #@save
def update(self, config: dict, error: float, info=None):
    ri = int(config["max_epochs"])  # Rung r_i
    # Update our searcher, e.g if we use Bayesian optimization later
    self.searcher.update(config, error, additional_info=info)
    self.all_observed_error_at_rungs[ri].append((config, error))
    if ri < self.r_max:
        # Bookkeeping
        self.observed_error_at_rungs[ri].append((config, error))
        # Determine how many configurations should be evaluated on this rung
        ki = self.K - self.rung_levels.index(ri)
        ni = int(self.prefact * self.eta ** ki)
        # If we observed all configuration on this rung r_i, we estimate the
        # top 1 / eta configuration, add them to queue and promote them for
        # the next rung r_{i+1}
        if len(self.observed_error_at_rungs[ri]) >= ni:
            kiplus1 = ki - 1
            niplus1 = int(self.prefact * self.eta ** kiplus1)
            best_performing_configurations = self.get_top_n_configurations(
                rung_level=ri, n=niplus1
            )
            riplus1 = self.rung_levels[self.K - kiplus1]  # r_{i+1}
            # Queue may not be empty: insert new entries at the beginning
            self.queue = [
                dict(config, max_epochs=riplus1)
                for config in best_performing_configurations
            ] + self.queue
            self.observed_error_at_rungs[ri] = []  # Reset
```

配置根据其在当前级上观察到的性能来排序。

```{.python .input #sh-intro-successive-halving-4  n=4}
%%tab pytorch, tensorflow, jax

@d2l.add_to_class(SuccessiveHalvingScheduler)  #@save
def get_top_n_configurations(self, rung_level, n):
    rung = self.observed_error_at_rungs[rung_level]
    if not rung:
        return []
    sorted_rung = sorted(rung, key=lambda x: x[1])
    return [x[0] for x in sorted_rung[:n]]
```

让我们看看连续减半在我们的神经网络示例上表现如何。我们将使用 $r_{\mathrm{min}} = 2$、$\eta = 2$、$r_{\mathrm{max}} = 10$，这样各级为 $2, 4, 8, 10$。

```{.python .input #sh-intro-successive-halving-5  n=5}
min_number_of_epochs = 2
max_number_of_epochs = 10
eta = 2
num_gpus=1

config_space = {
    "learning_rate": stats.loguniform(1e-2, 1),
    "batch_size": stats.randint(32, 256),
}
initial_config = {
    "learning_rate": 0.1,
    "batch_size": 128,
}
```

我们只需把调度器替换为新的 `SuccessiveHalvingScheduler` 即可。

```{.python .input #sh-intro-successive-halving-6  n=14}
searcher = d2l.RandomSearcher(config_space, initial_config=initial_config)
scheduler = SuccessiveHalvingScheduler(
    searcher=searcher,
    eta=eta,
    r_min=min_number_of_epochs,
    r_max=max_number_of_epochs,
)
tuner = d2l.HPOTuner(
    scheduler=scheduler,
    objective=d2l.hpo_objective_lenet,
)
tuner.run(number_of_trials=30)
```

我们可以将评估过的所有配置的学习曲线可视化。大多数配置被及早停止，只有表现较好的配置才存活到 $r_{\mathrm{max}}$。将其与原始随机搜索相比，后者会把 $r_{\mathrm{max}}$ 分配给每个配置。

```{.python .input #sh-intro-successive-halving-7  n=19}
for rung_index, rung in scheduler.all_observed_error_at_rungs.items():
    errors = [xi[1] for xi in rung]
    d2l.plt.scatter([rung_index] * len(errors), errors)
d2l.plt.xlim(min_number_of_epochs - 0.5, max_number_of_epochs + 0.5)
d2l.plt.xticks(
    np.arange(min_number_of_epochs, max_number_of_epochs + 1),
    np.arange(min_number_of_epochs, max_number_of_epochs + 1)
)
d2l.plt.ylabel("validation error")
d2l.plt.xlabel("epochs")
```

最后，指出我们实现 `SuccessiveHalvingScheduler` 时的一些细微复杂之处。假设有一个 worker 空闲出来可以运行任务，而 `suggest` 被调用时当前级已几乎被填满，但另一个 worker 仍在忙于一次评估。由于我们缺少来自这个 worker 的指标值，我们无法确定最好的 $1 / \eta$ 比例来开放下一级。另一方面，我们想给空闲的 worker 分配任务，免得它闲置。我们的解决方案是开始新一轮连续减半，并把我们的 worker 分配给这一轮的第一个试验。不过，一旦 `update` 中某个级被填满，我们会确保把新配置插入队列的开头，使它们优先于下一轮的配置。

## 小结

在本节中，我们介绍了多保真超参数优化的概念，其中我们假定可以获得目标函数的廉价近似评估，例如以训练一定轮数后的验证误差作为完整轮数训练后验证误差的代理。多保真超参数优化能够降低 HPO 的整体计算量，而不仅仅是缩短墙钟时间。

我们实现并评估了连续减半——一个简单而高效的多保真 HPO 算法。

## 练习

1. 考虑一轮具有 $N = \eta^K$ 个配置、$r_{\mathrm{max}} = r_{\mathrm{min}}\eta^K$ 的连续减半，其中每个试验都从头开始训练，正如 `hpo_objective_lenet` 所做的那样。
    1. 证明每一级总共训练 $r_{\mathrm{max}}$ 个轮次，因此一轮共训练 $(K+1)r_{\mathrm{max}}$ 个轮次。用相同数量的轮次，随机搜索可以把多少个配置训练到 $r_{\mathrm{max}}$？
    2. 对于本节的实验，算出 `SuccessiveHalvingScheduler` 的构造函数在 $r_{\mathrm{min}} = 2$、$\eta = 2$、$r_{\mathrm{max}} = 10$ 时计算的 `rung_levels` 和 `K` 的值、每一级上的试验数量，以及一轮中的试验数和轮次数。`tuner.run(number_of_trials=30)` 会完成几轮？而使用 `max_epochs=10` 的随机搜索的 30 个试验会训练多少轮次？
2. :numref:`sec_mf_hpo_sh` 的最后一段描述了当某个级仍在等待一个结果时 `suggest` 被调用会发生什么，并指出被晋级的配置会插入 `self.queue` 的开头，从而优先于下一轮的配置。取本节实验的设置以及两个共享同一个 `SuccessiveHalvingScheduler` 的 worker。$r_{\mathrm{min}}$ 级上的八个结果已到达七个，第八个试验仍在运行，队列为空，空闲的 worker 调用了 `suggest`。
    1. 写出这次 `suggest` 调用之后、带第八个结果的 `update` 调用之后、以及接下来两次 `suggest` 调用之后 `self.queue` 的内容。接下来的两次调用分别返回哪些配置？
    2. 这与正文中的描述一致吗？如果不一致，修改 `suggest` 或 `update` 中的一行，使被晋级的配置被优先返回。用一个返回随机数而非训练模型的目标函数驱动该调度器模拟两个 worker，以检查你的修改。
3. 当噪声使最好的配置在低级上看起来比其他配置更差时，连续减半可能丢弃它。把配置 $i$ 在级 $r$ 上观察到的验证误差建模为 $f_i + \epsilon_i$，其中 $\epsilon_i \sim \mathcal{N}(0, \sigma_r^2)$ 相互独立，并假设最好的配置比该级上其他 $n - 1$ 个配置中的每一个至少好 $\Delta > 0$。
    1. 设 $M$ 为观察到的误差小于最好配置的其他配置的数量。证明 $\mathbb{E}[M] \leq (n-1)\,\Phi(-\Delta/(\sqrt{2}\sigma_r))$，其中 $\Phi$ 是标准正态分布的累积分布函数。
    2. 仅当 $M \geq n/\eta$ 时最好的配置才会被丢弃。使用马尔可夫不等式证明这一事件的概率至多为 $\eta\,\Phi(-\Delta/(\sqrt{2}\sigma_r))$。该论证沿用了 :citet:`karnin-icml13` 对连续减半的分析。
    3. 假设 $\sigma_r = \sigma/\sqrt{r}$。哪一级对一轮中丢失最好配置的概率贡献最大？这对 $r_{\mathrm{min}}$ 的选择意味着什么？
4. 连续减半需要选择 $r_{\mathrm{min}}$：取小值让我们能尝试许多配置，但按不可靠的早期误差对它们排序；取大值排序可靠，但尝试的配置少。*Hyperband* :cite:`li-iclr17` 在若干括段（bracket）中运行连续减半。设 $r_{\mathrm{max}} = r_{\mathrm{min}}\eta^K$，括段 $s \in \{K, K-1, \ldots, 0\}$ 在资源 $r_{\mathrm{max}}\eta^{-s}$ 上启动 $\lceil (K+1)\eta^s/(s+1) \rceil$ 个配置。
    1. 证明把 `r_min` 设为 $r_{\mathrm{max}}\eta^{-s}$、`prefact` 设为 $(K+1)/(s+1)$ 的 `SuccessiveHalvingScheduler` 启动括段 $s$ 时，配置数量在舍入误差范围内与之相符。
    2. 对于 $\eta = 3$、$r_{\mathrm{min}} = 1$、$r_{\mathrm{max}} = 27$，列出每个括段的起始资源、每一级上的配置数量，以及当每个试验都从头开始训练时它训练的总轮次数。关于这些总量你观察到什么？
    3. 当一个轮次之后的排序已经能预测 27 个轮次之后的排序时，你期望哪个括段返回最好的配置？而在不能预测时又是哪个？
5. 在相同轮次数下比较连续减半与随机搜索。取 $\eta = 3$、$r_{\mathrm{min}} = 1$、$r_{\mathrm{max}} = 9$，一轮连续减半评估 13 个试验并训练 27 个轮次，与使用 `max_epochs=9` 的三个随机搜索试验的训练量相同。
    1. 运行一轮 `SuccessiveHalvingScheduler`，以及使用 `BasicScheduler` 和目标函数 `functools.partial(d2l.hpo_objective_lenet, max_epochs=9)` 的三个随机搜索试验。两者各用不同的随机种子重复三次，报告每种方法返回的配置在 9 个轮次后的验证误差（在三次重复上取平均）。
    2. 连续减半在一个轮次后评估的配置中，有多大比例的误差高于 0.85（接近 0.9 的随机水平）？用这个比例解释比较的结果。对于这个模型，你会选择多大的 $r_{\mathrm{min}}$？


:begin_tab:`pytorch`
[讨论区](https://d2l.discourse.group/t/12094)
:end_tab:

:begin_tab:`tensorflow`
[讨论区](https://d2l.discourse.group/t/12094)
:end_tab:

:begin_tab:`jax`
[讨论区](https://d2l.discourse.group/t/12094)
:end_tab:

<!-- slides -->

::: {.slide title="多保真 HPO"}
::: {.cols .vc}
::: {.col}
随机搜索把大部分算力浪费在糟糕的配置上——
它把每个配置都训练到收敛才知道好坏。但你常常
*在几个轮次之后就知道* 某个配置已无希望：
训练损失曲线几乎不再下降。

**多保真 HPO** 利用廉价的低保真评估
（少量轮次、小规模数据子集）及早*剪除*
糟糕的配置，把节省下来的算力花在
有前途的配置上。
:::

::: {.col .fig .big}
![随机配置的学习曲线：大多数很快发散；少数上升到顶端。](../img/samples_lc.svg)
:::
:::
:::

::: {.slide title="连续减半"}
::: {.cols .vc}
::: {.col}
经典的多保真算法是**连续减半**。用小预算运行 $N$
个配置；保留最好的 $1/\eta$，把预算扩大
$\eta$ 倍继续训练；如此重复。
:::

::: {.col .fig .big}
![连续减半：在每一级剪除糟糕的配置，为存活者加倍预算。](../img/sh.svg)
:::
:::
:::

::: {.slide title="环境设置"}
@sh-intro-multi-fidelity-hyperparameter-optimization
:::

::: {.slide title="连续减半 — 算法"}
把预算离散化为各级 $r_1 < r_2 < \ldots$。在
第 $i$ 级：

1. 把所有存活的配置训练到预算 $r_i$ 个轮次。
2. 按验证误差排序。
3. 保留最好的 $1/\eta$，丢弃其余。

以 $\eta$ 倍预算、$1/\eta$ 的配置数量
进入下一级。每级的总算力
大致恒定。

若 $n_i \approx n_0/\eta^i$ 且 $r_i=r_0\eta^i$，则
$n_i r_i \approx n_0 r_0$：后面的级把同样的
预算花在更少、更好的配置上。
:::

::: {.slide title="实现：级与簿记"}
构造函数确定各级 $r_{\min}\eta^k$（以 $r_{\max}$ 为上限）和每级的记录：

@sh-intro-successive-halving-1
:::

::: {.slide title="实现：采样与排序"}
`suggest` 以 $r_{\min}$ 轮次上的 $n_0$ 个配置开始新一轮：

@sh-intro-successive-halving-2

. . .

一个辅助函数返回在某一级观察到的 $n$ 个最好的配置：

@sh-intro-successive-halving-4
:::

::: {.slide title="实现：晋级存活者"}
`update` 记录每个结果；一旦某一级完成，其最好的 $1/\eta$ 晋级到下一级：

@sh-intro-successive-halving-3
:::

::: {.slide title="运行它"}
@sh-intro-successive-halving-5

这次运行在递增的预算上评估 30 个试验。
课堂演示时保持代码可见但关闭中间动画帧；
下一张幻灯片展示最终的 incumbent 轨迹。
:::

::: {.slide title="与随机搜索比较"}
连续减半使用的*总算力*与
随机搜索相同，但把其中大得多的份额分配给
好的配置——在固定的
墙钟预算下得到更好的最优得分：

::: {.cols .vc}
::: {.col}
@-sh-intro-successive-halving-7
:::

::: {.col .fig}
@!sh-intro-successive-halving-7[out=2]
:::
:::
:::

::: {.slide title="回顾"}
- 连续减半 = 基于部分训练得分的
  激进早停。
- 超参数 $\eta$（典型值：3 或 4）控制
  减半的激进程度。
- 每级的总预算保持恒定；存活者获得
  指数级增长的算力。
- 异步变体（ASHA，下一讲）把这一思想
  推广到无空闲时间的并行 worker。
:::
