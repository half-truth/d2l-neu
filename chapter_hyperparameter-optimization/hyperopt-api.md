```{.python .input  n=1}
%load_ext d2lbook.tab
tab.interact_select('pytorch', 'tensorflow', 'jax')
```

# 超参数优化 API
:label:`sec_api_hpo`

在深入方法论之前，我们先讨论一个基本的代码结构，它使我们能够高效地实现各种 HPO 算法。总的来说，这里考虑的所有 HPO 算法都需要实现两个决策原语：*搜索*（searching）和*调度*（scheduling）。首先，它们需要采样新的超参数配置，这通常涉及对配置空间的某种搜索。其次，对于每个配置，HPO 算法需要调度它的评估，并决定为其分配多少资源。一旦我们开始评估某个配置，我们就将其称为一次*试验*（trial）。我们将这些决策映射到两个类：`HPOSearcher` 和 `HPOScheduler`。在此之上，我们还提供了一个 `HPOTuner` 类来执行优化过程。

调度器与搜索器的这一概念也在流行的 HPO 库中得到了实现，例如 Syne Tune :cite:`salinas-automl22`、Ray Tune :cite:`liaw-arxiv18` 或 Optuna :cite:`akiba-sigkdd19`。

```{.python .input #hyperopt-api-hyperparameter-optimization-api  n=2}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #hyperopt-api-hyperparameter-optimization-api  n=2}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #hyperopt-api-hyperparameter-optimization-api  n=2}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #hyperopt-api-hyperparameter-optimization-api-1}
%%tab pytorch, tensorflow, jax
import time
from scipy import stats
```

## 搜索器

下面我们定义一个搜索器的基类，它通过 `sample_configuration` 函数提供新的候选配置。实现这个函数的一种简单方式是均匀随机地采样配置，就像我们在 :numref:`sec_what_is_hpo` 中做随机搜索那样。更复杂的算法，例如贝叶斯优化，会根据先前试验的性能来做出这些决策。因此，随着时间推移，这些算法能够采样到更有希望的候选配置。我们添加 `update` 函数，以便更新先前试验的历史记录，进而利用这些历史来改进我们的采样分布。

```{.python .input #hyperopt-api-searcher-1  n=3}
%%tab pytorch, tensorflow, jax
class HPOSearcher(d2l.HyperParameters):  #@save
    def sample_configuration(self) -> dict:
        raise NotImplementedError

    def update(self, config: dict, error: float, additional_info=None):
        pass
```

下面的代码展示了如何用这个 API 实现上一节中的随机搜索优化器。作为一个小小的扩展，我们允许用户通过 `initial_config` 指定第一个要评估的配置，而后续配置则随机抽取。

```{.python .input #hyperopt-api-searcher-2  n=4}
%%tab pytorch, tensorflow, jax
class RandomSearcher(HPOSearcher):  #@save
    def __init__(self, config_space: dict, initial_config=None):
        self.save_hyperparameters()

    def sample_configuration(self) -> dict:
        if self.initial_config is not None:
            result = self.initial_config
            self.initial_config = None
        else:
            result = {
                name: domain.rvs()
                for name, domain in self.config_space.items()
            }
        return result
```

## 调度器

除了为新试验采样配置之外，我们还需要决定何时运行一次试验以及运行多久。在实践中，所有这些决策都由 `HPOScheduler` 完成，它将新配置的选择委托给一个 `HPOSearcher`。每当某些训练资源变得可用时，`suggest` 方法就会被调用。除了调用搜索器的 `sample_configuration` 之外，它还可以决定诸如 `max_epochs`（即模型训练多长时间）之类的参数。每当一次试验返回新的观测结果时，`update` 方法就会被调用。

```{.python .input #hyperopt-api-scheduler-1  n=5}
%%tab pytorch, tensorflow, jax
class HPOScheduler(d2l.HyperParameters):  #@save
    def suggest(self) -> dict:
        raise NotImplementedError
    
    def update(self, config: dict, error: float, info=None):
        raise NotImplementedError
```

为了实现随机搜索（以及其他的 HPO 算法），我们只需要一个基本的调度器：每当新资源变得可用时，它就调度一个新的配置。

```{.python .input #hyperopt-api-scheduler-2  n=6}
%%tab pytorch, tensorflow, jax
class BasicScheduler(HPOScheduler):  #@save
    def __init__(self, searcher: HPOSearcher):
        self.save_hyperparameters()

    def suggest(self) -> dict:
        return self.searcher.sample_configuration()

    def update(self, config: dict, error: float, info=None):
        self.searcher.update(config, error, additional_info=info)
```

## 调优器

最后，我们需要一个组件来运行调度器/搜索器，并对结果做一些记录。下面的代码实现了 HPO 试验的顺序执行：它一个接一个地评估训练作业，将作为一个基本示例。稍后我们将使用 *Syne Tune* 来处理更可扩展的分布式 HPO 场景。

```{.python .input #hyperopt-api-tuner  n=7}
%%tab pytorch
class HPOTuner(d2l.HyperParameters):  #@save
    def __init__(self, scheduler: HPOScheduler, objective: callable):
        self.save_hyperparameters()
        self.incumbent, self.incumbent_error = None, None  # Best so far
        self.incumbent_trajectory, self.records = [], []
        self.cumulative_runtime, self.current_runtime = [], 0

    def run(self, number_of_trials):
        for i in range(number_of_trials):
            start_time = time.time()
            config = self.scheduler.suggest()
            print(f"Trial {i}: " + ", ".join(  # Floats to 4 significant digits
                f"{k} = {v:.4g}" if isinstance(v, float) else f"{k} = {v}"
                for k, v in config.items()))
            error = float(self.objective(**config))
            self.scheduler.update(config, error)
            runtime = time.time() - start_time
            self.bookkeeping(config, error, runtime)
            print(f"    error = {error:.4f}, runtime = {runtime:.1f} s")
```

```{.python .input #hyperopt-api-tuner  n=7}
%%tab tensorflow
class HPOTuner(d2l.HyperParameters):  #@save
    def __init__(self, scheduler: HPOScheduler, objective: callable):
        self.save_hyperparameters()
        self.incumbent, self.incumbent_error = None, None  # Best so far
        self.incumbent_trajectory, self.records = [], []
        self.cumulative_runtime, self.current_runtime = [], 0

    def run(self, number_of_trials):
        for i in range(number_of_trials):
            start_time = time.time()
            config = self.scheduler.suggest()
            print(f"Trial {i}: " + ", ".join(  # Floats to 4 significant digits
                f"{k} = {v:.4g}" if isinstance(v, float) else f"{k} = {v}"
                for k, v in config.items()))
            error = float(self.objective(**config))
            self.scheduler.update(config, error)
            runtime = time.time() - start_time
            self.bookkeeping(config, error, runtime)
            print(f"    error = {error:.4f}, runtime = {runtime:.1f} s")
```

```{.python .input #hyperopt-api-tuner  n=7}
%%tab jax
class HPOTuner(d2l.HyperParameters):  #@save
    def __init__(self, scheduler: HPOScheduler, objective: callable):
        self.save_hyperparameters()
        self.incumbent, self.incumbent_error = None, None  # Best so far
        self.incumbent_trajectory, self.records = [], []
        self.cumulative_runtime, self.current_runtime = [], 0

    def run(self, number_of_trials):
        for i in range(number_of_trials):
            start_time = time.time()
            config = self.scheduler.suggest()
            print(f"Trial {i}: " + ", ".join(  # Floats to 4 significant digits
                f"{k} = {v:.4g}" if isinstance(v, float) else f"{k} = {v}"
                for k, v in config.items()))
            error = float(self.objective(**config))
            self.scheduler.update(config, error)
            runtime = time.time() - start_time
            self.bookkeeping(config, error, runtime)
            print(f"    error = {error:.4f}, runtime = {runtime:.1f} s")
```

## HPO 算法性能的记录

对于任何 HPO 算法，我们最关心的是表现最好的配置（称为*当前最优*（incumbent））以及它在给定运行时间之后的验证误差。这就是我们每次迭代都跟踪 `runtime` 的原因，它既包括运行一次评估（调用 `objective`）的时间，也包括做出一次决策（调用 `scheduler.suggest`）的时间。接下来，我们将绘制 `cumulative_runtime` 对 `incumbent_trajectory` 的曲线，以可视化由 `scheduler`（和 `searcher`）定义的 HPO 算法的*任意时刻性能*（any-time performance）。这使我们不仅能量化优化器找到的配置效果如何，还能量化优化器找到它有多快。

```{.python .input #hyperopt-api-bookkeeping-the-performance-of-hpo-algorithms  n=8}
%%tab pytorch, tensorflow, jax
@d2l.add_to_class(HPOTuner)  #@save
def bookkeeping(self, config: dict, error: float, runtime: float):
    self.records.append({"config": config, "error": error, "runtime": runtime})
    # Check if the last hyperparameter configuration performs better 
    # than the incumbent
    if self.incumbent is None or self.incumbent_error > error:
        self.incumbent = config
        self.incumbent_error = error
    # Add current best observed performance to the optimization trajectory
    self.incumbent_trajectory.append(self.incumbent_error)
    # Update runtime
    self.current_runtime += runtime
    self.cumulative_runtime.append(self.current_runtime)
```

## 示例：优化卷积神经网络的超参数

现在我们使用新实现的随机搜索来优化 :numref:`sec_lenet` 中 `LeNet` 卷积神经网络的*批量大小*和*学习率*。我们先定义目标函数，它仍将是验证误差。

```{.python .input #hyperopt-api-example-optimizing-the-hyperparameters-of-a-convolutional-neural-network-1  n=9}
%%tab pytorch
def hpo_objective_lenet(learning_rate, batch_size, max_epochs=10):  #@save
    model = d2l.LeNet(lr=learning_rate, num_classes=10)
    trainer = d2l.HPOTrainer(max_epochs=max_epochs, num_gpus=1)
    data = d2l.FashionMNIST(batch_size=batch_size)
    model.apply_init([next(iter(data.get_dataloader(True)))[0]], d2l.init_cnn)
    trainer.fit(model=model, data=data)
    validation_error = trainer.validation_error()
    return validation_error
```

```{.python .input #hyperopt-api-example-optimizing-the-hyperparameters-of-a-convolutional-neural-network-1  n=9}
%%tab tensorflow
def hpo_objective_lenet(learning_rate, batch_size, max_epochs=10):  #@save
    model = d2l.LeNet(lr=learning_rate, num_classes=10)
    trainer = d2l.HPOTrainer(max_epochs=max_epochs)
    data = d2l.FashionMNIST(batch_size=batch_size)
    trainer.fit(model=model, data=data)
    validation_error = trainer.validation_error()
    return float(validation_error)
```

```{.python .input #hyperopt-api-example-optimizing-the-hyperparameters-of-a-convolutional-neural-network-1  n=9}
%%tab jax
def hpo_objective_lenet(learning_rate, batch_size, max_epochs=10):  #@save
    model = d2l.LeNet(lr=learning_rate, num_classes=10)
    trainer = d2l.HPOTrainer(max_epochs=max_epochs, num_gpus=1)
    data = d2l.FashionMNIST(batch_size=batch_size)
    trainer.fit(model=model, data=data)
    validation_error = trainer.validation_error()
    return validation_error
```

我们还需要定义配置空间。第一个要评估的配置是 SGD 的一个常用默认值：学习率为 0.1，小批量大小为 128。

```{.python .input #hyperopt-api-example-optimizing-the-hyperparameters-of-a-convolutional-neural-network-2  n=10}
config_space = {
    "learning_rate": stats.loguniform(1e-2, 1),
    "batch_size": stats.randint(32, 256),
}
initial_config = {
    "learning_rate": 0.1,
    "batch_size": 128,
}
```

现在可以开始我们的随机搜索了：

```{.python .input #hyperopt-api-example-optimizing-the-hyperparameters-of-a-convolutional-neural-network-3}
searcher = RandomSearcher(config_space, initial_config=initial_config)
scheduler = BasicScheduler(searcher=searcher)
tuner = HPOTuner(scheduler=scheduler, objective=hpo_objective_lenet)
tuner.run(number_of_trials=5)
```

下面我们绘制当前最优的优化轨迹，以得到随机搜索的任意时刻性能：

```{.python .input #hyperopt-api-example-optimizing-the-hyperparameters-of-a-convolutional-neural-network-4  n=11}
board = d2l.ProgressBoard(xlabel="time", ylabel="error")
for time_stamp, error in zip(
    tuner.cumulative_runtime, tuner.incumbent_trajectory
):
    board.draw(time_stamp, error, "random search")
board.show()
```

## 比较 HPO 算法

正如训练算法或模型架构一样，理解如何最好地比较不同的 HPO 算法也很重要。每次 HPO 运行都依赖于两个主要的随机性来源：训练过程中的随机效应，例如随机权重初始化或小批量的排序；以及 HPO 算法本身的内在随机性，例如随机搜索中的随机采样。因此，在比较不同算法时，关键是把每个实验运行多次，并基于随机数生成器的不同种子，在算法多次重复的总体上报告诸如均值或中位数之类的统计量。

为了说明这一点，我们在调整前馈神经网络的超参数时，将随机搜索（见 :numref:`sec_rs`）与贝叶斯优化 :cite:`snoek-nips12` 进行比较。每种算法使用不同的随机种子评估了 $50$ 次。实线表示当前最优在这 $50$ 次重复中的平均性能，虚线表示标准差。可以看到，在大约 1000 秒之前，随机搜索和贝叶斯优化的表现大致相同，但贝叶斯优化能够利用过去的观测来识别更好的配置，因此在随后的时间里迅速胜过随机搜索。


![比较两个算法 A 与 B 的任意时刻性能示例图。](../img/example_anytime_performance.svg)
:label:`fig_example_anytime_performance`

## 小结

本节给出了一个简单而灵活的接口，用于实现本章将要讨论的各种 HPO 算法。类似的接口也可以在流行的开源 HPO 框架中找到。我们还讨论了如何比较 HPO 算法，以及需要注意的潜在陷阱。

## 练习

1. 本练习的目标是为一个稍具挑战性的 HPO 问题实现目标函数，并运行更贴近实际的实验。我们将使用 :numref:`sec_dropout` 中实现的两隐层 MLP `DropoutMLP`。
    1. 编写目标函数，它应依赖于模型的所有超参数以及 `batch_size`。使用 `max_epochs=50`。这里 GPU 并没有帮助，所以 `num_gpus=0`。提示：修改 `hpo_objective_lenet`。
    2. 选择一个合理的搜索空间，其中 `num_hiddens_1`、`num_hiddens_2` 是 $[8, 1024]$ 内的整数，dropout 值位于 $[0, 0.95]$，而 `batch_size` 位于 $[16, 384]$。使用 `scipy.stats` 中合理的分布为 `config_space` 提供代码。
    3. 在这个例子上运行 `number_of_trials=20` 的随机搜索并绘制结果。确保首先评估 :numref:`sec_dropout` 的默认配置，即 `initial_config = {'num_hiddens_1': 256, 'num_hiddens_2': 256, 'dropout_1': 0.5, 'dropout_2': 0.5, 'lr': 0.1, 'batch_size': 256}`。
2. 在本练习中，你将实现一个新的搜索器（`HPOSearcher` 的子类），它基于过去的数据做出决策。它依赖于参数 `probab_local`、`num_init_random`。其 `sample_configuration` 方法的工作方式如下。在前 `num_init_random` 次调用中，执行与 `RandomSearcher.sample_configuration` 相同的操作。否则，以概率 `1 - probab_local` 执行与 `RandomSearcher.sample_configuration` 相同的操作。否则，选取迄今为止取得最小验证误差的配置，随机选择它的一个超参数，并像 `RandomSearcher.sample_configuration` 那样随机采样该超参数的值，但保持所有其他值不变。返回这个配置——它与迄今为止最优的配置完全相同，只是这一个超参数不同。
    1. 编写这个新的 `LocalSearcher`。提示：你的搜索器在构造时需要 `config_space` 作为参数。可以随意使用一个类型为 `RandomSearcher` 的成员。你还需要实现 `update` 方法。
    2. 使用你的新搜索器代替 `RandomSearcher`，重新运行上一个练习中的实验。尝试不同的 `probab_local`、`num_init_random` 取值。但请注意，不同 HPO 方法之间的恰当比较需要多次重复实验，理想情况下还要考虑多个基准任务。
3. `HPOTuner` 将一个配置传递给 `objective`，并在训练结束后接收到单个验证误差。考虑*中位数停止规则*（median stopping rule）：如果某次试验在第 $r$ 个 epoch 的验证误差大于此前各次试验在第 $r$ 个 epoch 的误差的中位数，则在该 epoch 之后停止这次试验。
    1. 这条规则中的哪些决策属于搜索器，哪些属于调度器？
    2. 解释为什么这条规则无法按现有写法用 `HPOTuner`、`HPOScheduler` 和 `hpo_objective_lenet` 实现。列出使它成为可能所需的接口改动：目标函数必须报告什么、何时报告；调优器必须调用调度器的哪个方法、何时调用；以及调优器如何得知某次试验应当停止。
    3. 一条被停止的试验永远不会在 `max_epochs` 时报告误差。`bookkeeping` 是否应允许这样的试验成为当前最优？画出两条学习曲线，说明这一答案在何种情况下至关重要。
4. `HPOTuner` 将每次试验的运行时间记录在 `tuner.records` 中。以 `functools.partial(hpo_objective_lenet, max_epochs=3)` 为目标函数，运行 LeNet 示例 10 次试验。
    1. 绘制每次试验的运行时间与其批量大小 $B$ 的关系，用最小二乘拟合 $\textrm{runtime} \approx a + b/B$，并报告 $a$ 和 $b$。这两项分别对应一次试验的哪些部分？为什么第一次试验可能是离群点？
    2. :numref:`fig_example_anytime_performance` 用墙上时间而不是试验次数来度量成本。假设两个搜索器找到了质量相当的配置，但其中一个偏好较小的批量大小。它们的任意时刻曲线有何不同？在比较搜索器时，什么时候墙上时间是更好的成本度量，什么时候是试验次数？
5. 本节要求在比较 HPO 算法之前，使用不同的随机种子进行重复运行。为了让运行保持简短，使用 `functools.partial(hpo_objective_lenet, max_epochs=3)` 作为目标函数。
    1. 使用 `HPOTuner` 运行三次随机搜索，每次 5 个试验，每次以不同的方式为 NumPy 的全局随机数生成器设置种子（`scipy.stats` 的采样使用它）。三次运行在 `cumulative_runtime` 的不同取值处记录其当前最优误差。编写一个函数，将每条 `incumbent_trajectory` 在一个公共时间网格上评估为阶梯函数，并返回各次运行之间的均值和标准差，然后按 :numref:`fig_example_anytime_performance` 的方式将两者都绘制出来。
    2. 各次运行之间的差异有两个来源：搜索器采样的配置，以及训练本身的随机性。设计一个使用相同代码、只测量第二个来源的实验，运行它，并报告这两个来源中哪一个主导了最终当前最优误差的差异。
    3. 设 $\sigma$ 是你测得的最终当前最优误差的标准差。两个算法的最终误差均值之差为 0.005 时，每种算法需要运行多少次，才能使该差异达到其标准误差的两倍？


:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/12092)
:end_tab:

:begin_tab:`tensorflow`
[Discussions](https://d2l.discourse.group/t/12092)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/12092)
:end_tab:

<!-- slides -->

::: {.slide title="The HPO API Pattern"}
HPO 算法具有共同的结构。接下来两个幻灯片集将替换其中的部分组件（并行调度、多保真度）。
本幻灯片集抽出共同的骨架：

- **Searcher（搜索器）** — 提出下一个配置。随机、
  贝叶斯、进化……
- **Scheduler（调度器）** — 决定运行哪些试验、何时
  停止它们、如何分配算力。Async、Hyperband、
  ASHA……
- **Tuner（调优器）** — 运行循环：询问搜索器，询问调度器，
  评估，记录。

每一家现代 HPO 库（Optuna、
SyneTune、Vizier、Ray Tune）都采用同样的形态。

@hyperopt-api-hyperparameter-optimization-api
:::

::: {.slide title="Searcher base class and a concrete RandomSearcher"}
@hyperopt-api-searcher-1

. . .

@hyperopt-api-searcher-2
:::

::: {.slide title="Scheduler base class"}
@hyperopt-api-scheduler-1

. . .

具体的顺序 / FIFO 调度器：

@hyperopt-api-scheduler-2
:::

::: {.slide title="Tuner"}
将搜索器 + 调度器 + 目标函数组合成单个
循环：

@hyperopt-api-tuner
:::

::: {.slide title="Bookkeeping"}
跟踪墙上时间和迄今所见的最优目标值，以便稍后
绘制任意时刻性能曲线：

@hyperopt-api-bookkeeping-the-performance-of-hpo-algorithms
:::

::: {.slide title="Tuning a CNN"}
在一个真实模型上运行这套抽象——
Fashion-MNIST 上的一个小型 CNN。在学习率和批量大小上搜索：

@hyperopt-api-example-optimizing-the-hyperparameters-of-a-convolutional-neural-network-1

. . .

@hyperopt-api-example-optimizing-the-hyperparameters-of-a-convolutional-neural-network-2
:::

::: {.slide title="Run: five random-search trials"}
将随机搜索器接入基本调度器，让调优器
运行 LeNet 目标函数的五次试验：

@-hyperopt-api-example-optimizing-the-hyperparameters-of-a-convolutional-neural-network-3

下一张幻灯片展示这次运行打印的内容：每次试验采样的
配置、其验证误差及其运行时间。
:::

::: {.slide title="Run (cont.): the trial log"}
::: {.cols .vc}
::: {.col}
@!hyperopt-api-example-optimizing-the-hyperparameters-of-a-convolutional-neural-network-3
:::

::: {.col .narrow}
- 图中显示的是**最后**一次试验的训练曲线。
- 日志列出每次试验采样的配置、其验证误差及其运行时间。
:::
:::
:::

::: {.slide title="Results: the incumbent curve"}
当前最优曲线记录了随着调优器消耗更多墙上时间，
迄今找到的最优验证误差。向下跳变意味着一个新的
配置击败了此前最优；平坦区域意味着搜索仍在
评估但尚未改进当前最优。

@hyperopt-api-example-optimizing-the-hyperparameters-of-a-convolutional-neural-network-4
:::

::: {.slide title="Recap"}
- HPO 库的骨架：搜索器 + 调度器 + 调优器。
- 接下来的幻灯片集将加入：
  - **Async random search（异步随机搜索）** — 无需
    等待的并行工作进程。
  - **Successive halving / ASHA（逐次减半 / ASHA）** — 基于部分
    训练曲线对糟糕的试验提前停止。
- 在**任意时刻性能**图上比较算法：
  最优所见对墙上时间，而不仅仅是最终精度。
:::
