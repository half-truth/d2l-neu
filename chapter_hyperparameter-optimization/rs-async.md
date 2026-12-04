```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('pytorch')
#required_libs("syne-tune[gpsearchers]==0.3.2")
```

# 异步随机搜索
:label:`sec_rs_async`

正如我们在前面的 :numref:`sec_api_hpo` 中看到的，由于超参数配置的评估代价高昂，我们可能需要等待数小时甚至数天，随机搜索才能返回一个较好的超参数配置。在实践中，我们通常可以使用一个资源池，例如同一台机器上的多个 GPU，或多台各拥有一块 GPU 的机器。这就引出了一个问题：*如何高效地分布式执行随机搜索？*

总的来说，我们把并行超参数优化分为同步和异步两种方式（见 :numref:`distributed_scheduling`）。在同步方式下，我们要等所有并发运行的试验全部结束后，才开始下一批。考虑包含诸如深度神经网络卷积核数量或层数这类超参数的配置空间：包含较多层或卷积核的超参数配置自然会花费更多时间才能完成，同一批次中的所有其他试验都必须在同步点（:numref:`distributed_scheduling` 中的灰色区域）等待，然后我们才能继续优化过程。

在异步方式下，一旦资源可用，我们就立即调度一个新的试验。这能最优地利用我们的资源，因为可以避免任何同步开销。对于随机搜索而言，每个新的超参数配置都是独立于所有其他配置选取的，尤其是不利用任何先前评估的观测结果。这意味着我们可以平凡地将随机搜索异步并行化。而对于那些基于先前观测做决策的更复杂的方法，这并不直接可行（见 :numref:`sec_sh_async`）。虽然与串行方式相比我们需要访问更多资源，但异步随机搜索表现出线性加速：如果可以并行运行 $K$ 个试验，那么达到某个性能水平的速度会快 $K$ 倍。


![以同步或异步方式分布式执行超参数优化过程。与串行方式相比，在保持总计算量不变的同时，我们可以缩短总的墙钟时间。当存在拖后腿的试验时，同步调度可能导致 worker 空转。](../img/distributed_scheduling.svg)
:label:`distributed_scheduling`

在本节中，我们将研究异步随机搜索，其中试验在同一台机器的多个 Python 进程中执行。从零开始实现分布式作业的调度与执行并不容易。我们将使用 *Syne Tune* :cite:`salinas-automl22`，它为我们提供了一个简单的异步 HPO 接口。Syne Tune 被设计为可以使用不同的执行后端运行，有兴趣的读者可以研究它简单的 API，以进一步了解分布式 HPO。

```{.python .input #rs-async-asynchronous-random-search}
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #rs-async-asynchronous-random-search-1}
import contextlib
import io
import logging
```

```{.python .input #rs-async-asynchronous-random-search-2}
# Use INFO level so the periodic Syne Tune tuning-status table appears,
# but use a clean format that drops the "INFO:syne_tune.tuner:" prefix.
logging.basicConfig(level=logging.INFO, format="%(message)s", force=True)
# Silence Syne Tune's import-time chatter about optional AWS dependencies
# (sagemaker, s3fs) and Ray Tune. We use the local PythonBackend, so those
# are not needed. Suppress both print() and logging.info() during imports.
_root = logging.getLogger()
_prev_level = _root.level
_root.setLevel(logging.WARNING)
try:
    with contextlib.redirect_stdout(io.StringIO()):
        from syne_tune.config_space import loguniform, randint
        from syne_tune.backend.python_backend.python_backend import PythonBackend
        from syne_tune.optimizer.baselines import RandomSearch
        from syne_tune import Tuner, StoppingCriterion
        from syne_tune.experiments import load_experiment
finally:
    _root.setLevel(_prev_level)

# Silence the per-trial subprocess-command spam from local_backend and
# drop the per-trial scheduling / completion lines from the tuner logger.
# Keep the periodic "tuning status (last metric is reported)" updates so
# the reader can still see progress over time.
class _DropPerTrialNoise(logging.Filter):
    _DROP = (
        "results of trials will be saved",
        "scheduled ",
        "Trial trial_id ",
    )
    def filter(self, record):
        msg = record.getMessage()
        return not any(s in msg for s in self._DROP)

logging.getLogger("syne_tune.backend.local_backend").setLevel(logging.WARNING)
logging.getLogger("syne_tune.tuner").addFilter(_DropPerTrialNoise())
```

## 目标函数

首先，我们必须定义一个新的目标函数，使其现在通过 `report` 回调将性能返回给 Syne Tune。

```{.python .input #rs-async-objective-function  n=34}
def hpo_objective_lenet_synetune(learning_rate, batch_size, max_epochs):
    from d2l import torch as d2l    
    from syne_tune import Reporter

    model = d2l.LeNet(lr=learning_rate, num_classes=10)
    trainer = d2l.HPOTrainer(max_epochs=1, num_gpus=1)
    data = d2l.FashionMNIST(batch_size=batch_size)
    model.apply_init([next(iter(data.get_dataloader(True)))[0]], d2l.init_cnn)
    report = Reporter() 
    for epoch in range(1, max_epochs + 1):
        if epoch == 1:
            # Initialize the state of Trainer
            trainer.fit(model=model, data=data) 
        else:
            trainer.fit_epoch()
        validation_error = trainer.validation_error()
        report(epoch=epoch, validation_error=validation_error)
```

注意，Syne Tune 的 `PythonBackend` 要求在函数定义内部导入依赖项。

## 异步调度器

首先，我们定义并发评估试验的 worker 数量。我们还需要通过定义总墙钟时间的上限，来指定随机搜索的运行时长。

```{.python .input #rs-async-asynchronous-scheduler-1  n=37}
# Each LeNet trial fits in well under 7 GB of GPU memory, so we can pack
# multiple trials per device. `PythonBackend(rotate_gpus=True)` (the
# default) round-robins trials across detected GPUs and falls back to
# sharing when `n_workers > num_gpus`. Allocate 7 GB per slot — this
# yields 3 slots on a 24 GB card and 4 slots on a 32 GB card after
# driver overhead, e.g. 4×24 GB → 12 slots; 2×32 GB → 8.
import torch
_GB = 1024 ** 3
n_workers = sum(
    torch.cuda.get_device_properties(i).total_memory // (7 * _GB)
    for i in range(torch.cuda.device_count())
) or 1

max_wallclock_time = 15 * 60  # 15 minutes
```

接下来，我们声明要优化的指标，以及是要最小化还是最大化该指标。也就是说，`metric` 需要与传递给 `report` 回调的参数名相对应。

```{.python .input #rs-async-asynchronous-scheduler-2  n=38}
mode = "min"
metric = "validation_error"
```

我们使用与前一个例子相同的配置空间。在 Syne Tune 中，这个字典还可以用来向训练脚本传递常量属性。我们利用这一特性来传递 `max_epochs`。此外，我们在 `initial_config` 中指定第一个要评估的配置。

```{.python .input #rs-async-asynchronous-scheduler-3  n=39}
config_space = {
    "learning_rate": loguniform(1e-2, 1),
    "batch_size": randint(32, 256),
    "max_epochs": 10,
}
initial_config = {
    "learning_rate": 0.1,
    "batch_size": 128,
}
```

接下来，我们需要指定作业执行的后端。这里我们只考虑在本地机器上的分布式执行，其中并行作业以子进程的方式运行。不过，对于大规模 HPO，我们也可以在集群或云环境中运行，让每个试验占用一整个实例。

```{.python .input #rs-async-asynchronous-scheduler-4  n=40}
trial_backend = PythonBackend(
    tune_function=hpo_objective_lenet_synetune,
    config_space=config_space,
)
```

现在我们可以为异步随机搜索创建调度器了，其行为类似于 :numref:`sec_api_hpo` 中的 `BasicScheduler`。

```{.python .input #rs-async-asynchronous-scheduler-5  n=41}
scheduler = RandomSearch(
    config_space,
    metric=metric,
    mode=mode,
    points_to_evaluate=[initial_config],
)
```

Syne Tune 还提供了 `Tuner`，它将主要的实验循环和簿记工作集中起来，并居中协调调度器与后端之间的交互。

```{.python .input #rs-async-asynchronous-scheduler-6  n=42}
stop_criterion = StoppingCriterion(max_wallclock_time=max_wallclock_time)

tuner = Tuner(
    trial_backend=trial_backend,
    scheduler=scheduler, 
    stop_criterion=stop_criterion,
    n_workers=n_workers,
    print_update_interval=int(max_wallclock_time * 0.6),
)
```

让我们运行这个分布式 HPO 实验。根据我们的停止准则，它将运行大约 15 分钟。

```{.python .input #rs-async-asynchronous-scheduler-7  n=43}
tuner.run()
```

所有已评估超参数配置的日志都会被保存下来以供后续分析。在调优作业进行过程中的任意时刻，我们都可以方便地获取到目前为止的结果，并绘制最优值（incumbent）轨迹。

```{.python .input #rs-async-asynchronous-scheduler-8  n=46}
d2l.set_figsize()
tuning_experiment = load_experiment(tuner.name)
tuning_experiment.plot()
```

## 可视化异步优化过程

下面我们可视化在异步优化过程中每个试验的学习曲线（图中每种颜色代表一个试验）是如何演化的。在任意时刻，并发运行的试验数量都与 worker 数量相同。一旦某个试验结束，我们就立即开始下一个试验，而不必等待其他试验完成。异步调度将 worker 的空闲时间降到了最低。

```{.python .input #rs-async-visualize-the-asynchronous-optimization-process  n=45}
d2l.set_figsize([6, 2.5])
results = tuning_experiment.results

for trial_id in results.trial_id.unique():
    df = results[results["trial_id"] == trial_id]
    d2l.plt.plot(
        df["st_tuner_time"],
        df["validation_error"],
        marker="o"
    )
    
d2l.plt.xlabel("wall-clock time")
d2l.plt.ylabel("objective function")
```

## 小结

通过将试验分布到并行资源上，我们可以大幅减少随机搜索的等待时间。总的来说，我们区分同步调度和异步调度。同步调度是指在前一批结束后，才采样新的一批超参数配置。如果存在拖后腿者——即比其他试验花费更长时间的试验——我们的 worker 就必须在同步点等待。异步调度则在资源一可用时就评估新的超参数配置，从而确保所有 worker 在任意时刻都处于忙碌状态。虽然随机搜索很容易异步分布式执行，且不需要对实际算法做任何改动，但其他方法则需要一些额外的修改。

## 练习

1. 假设 $K$ 个 worker 运行若干试验，试验时长与配置相互独立、且彼此之间也相互独立。
    1. 同步调度将 $K$ 个试验一起启动，并等待最慢的那个。证明：如果试验时长服从均值为 $\mu$ 的指数分布，那么一批试验的期望耗时为 $\mu H_K$，其中 $H_K = 1 + 1/2 + \cdots + 1/K$，因此 worker 的忙碌时间占比为 $1/H_K$。计算 $K = 4$ 和 $K = 12$ 时该占比的值。
    2. 对在 $[T, 2T]$ 上均匀分布的试验时长重复上述计算。为什么第一种情况下同步调度的忙碌占比会随 $K$ 增大而趋于零，而第二种情况不会？
2. 使用 `tuning_experiment.results` 度量本节的运行对 worker 的利用程度。
    1. 对每个试验，取 `st_worker_time` 的最后一次报告值，即自该试验创建 `Reporter` 以来的秒数。将这些值之和除以 `n_workers * max_wallclock_time` 并报告结果。找出 `hpo_objective_lenet_synetune` 在创建 `Reporter` 之前所做的工作，并指出使该占比低于 1 的其他开销。
    2. 度量批量大小为 128 的单个 10 轮（epoch）试验在 :numref:`sec_api_hpo` 的串行 `HPOTuner` 下的运行时间，并将其与本次运行中批量大小相近的试验的 `st_worker_time` 比较。`n_workers` 个 worker 相对串行随机搜索取得了多大的加速？当多个 worker 共享一块 GPU 时，为什么该加速比小于 `n_workers`？
3. 一个从先前结果中学习的搜索器（例如贝叶斯优化）在异步调度下面临一个随机搜索不会遇到的问题：当某个 worker 空闲出来时，其他试验仍在运行。假设该搜索器对迄今为止观测到的验证误差拟合一个高斯过程回归模型（:numref:`chap_gp`），并提出使采集函数最小化的配置。
    1. 如果采集函数是后验均值 $\mu(\mathbf{x})$，解释为什么在任何新结果到来之前先后空闲出来的多个 worker 都会收到相同的配置。
    2. 一种常见的补救方法是把每个挂起中的配置 $\mathbf{x}_p$ 都视为已被观测到、其值为 $\mu(\mathbf{x}_p)$。利用增加一次观测的后验更新公式证明：这样做不会改变任何地方的后验均值，但会降低 $\mathbf{x}_p$ 附近的后验方差。
    3. 该补救方法对最小化 $\mu(\mathbf{x})$ 的搜索器有帮助吗？对最小化 $\mu(\mathbf{x}) - \kappa \sigma(\mathbf{x})$（$\kappa > 0$，其中 $\sigma(\mathbf{x})$ 为后验标准差）的搜索器呢？
4. 考虑 :numref:`sec_dropout` 中实现、并在 :numref:`sec_api_hpo` 的练习 1 中使用的 `DropoutMLP` 模型。
    1. 实现一个与 Syne Tune 配合使用的目标函数 `hpo_objective_dropoutmlp_synetune`。确保你的函数在每一轮（epoch）结束后都报告验证误差。
    2. 使用 :numref:`sec_api_hpo` 中练习 1 的设置，比较随机搜索与贝叶斯优化。如果你使用 SageMaker，可以放心使用 Syne Tune 的基准测试设施并行地运行实验。提示：贝叶斯优化可通过 `syne_tune.optimizer.baselines.BayesianOptimization` 获得。
    3. 本练习需要在至少有 4 个 CPU 核心的实例上运行。对上面使用的其中一种方法（随机搜索、贝叶斯优化），分别以 `n_workers=1`、`n_workers=2`、`n_workers=4` 运行实验，并比较结果（最优值轨迹）。至少对于随机搜索，你应该能观察到相对于 worker 数量的线性扩展。提示：为了得到稳健的结果，你可能需要对多次重复取平均。
5. *进阶*。本练习的目标是在 Syne Tune 中实现一个新的调度器。
    1. 创建一个同时包含 [d2lbook](https://github.com/d2l-ai/d2l-en/blob/master/INFO.md#installation-for-developers) 和 [syne-tune](https://syne-tune.readthedocs.io/en/latest/getting_started.html) 源码的虚拟环境。
    2. 将 :numref:`sec_api_hpo` 中练习 2 的 `LocalSearcher` 作为新的搜索器在 Syne Tune 中实现。提示：阅读[这个教程](https://syne-tune.readthedocs.io/en/latest/tutorials/developer/README.html)。或者，你也可以参考这个[例子](https://syne-tune.readthedocs.io/en/latest/examples.html#launch-hpo-experiment-with-home-made-scheduler)。
    3. 在 `DropoutMLP` 基准上将你新写的 `LocalSearcher` 与 `RandomSearch` 进行比较。


:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/12093)
:end_tab:

<!-- slides -->

::: {.slide title="异步随机搜索"}
随机搜索是*尴尬并行*（embarrassingly parallel）的——每个试验
相互独立。有 $K$ 台机器，你自然希望能获得 $K \times$
的加速。但同步并行会在拖后腿的试验上浪费时间：
每批 $K$ 个试验都要等待最慢的那个。

**异步随机搜索**让每个 worker 都保持忙碌：
一个试验一结束，就立即给它分配新的配置。
总墙钟时间的扩展性好得多。

![同步与异步并行 HPO：当各试验完成时间不一致时，异步方式避免了 worker 空转。](../img/distributed_scheduling.svg){width=72%}

本节讲稿围绕上一份讲稿的 API
抽象搭建一个异步调度器。
:::

::: {.slide title="设置"}
@rs-async-asynchronous-random-search
:::

::: {.slide title="带模拟墙时长的目标函数"}
一个玩具目标函数，其运行时长依赖于
超参数——清晰地暴露了拖后腿问题：

@rs-async-objective-function
:::

::: {.slide title="异步调度器"}
维护一个 worker 池；在每个时间步，将新试验
分派给空闲的 worker；异步地收集
已完成的试验结果：

@rs-async-asynchronous-scheduler-1

. . .

@rs-async-asynchronous-scheduler-2
:::

::: {.slide title="调度器（续）"}
@rs-async-asynchronous-scheduler-3

. . .

@rs-async-asynchronous-scheduler-4
:::

::: {.slide title="搭建主循环"}
@rs-async-asynchronous-scheduler-5

. . .

@rs-async-asynchronous-scheduler-6
:::

::: {.slide title="主循环（续）"}
运行调优器，然后加载实验结果。原始的
Syne Tune 日志包含本地路径和后端命令，因此
这张幻灯片保留了生成图形的分析单元格，
而不是控制台输出。
@rs-async-asynchronous-scheduler-8
:::

::: {.slide title="墙钟时间优势" except="pytorch"}
所有试验相对墙钟时间的学习曲线。空闲下来的
worker 立即开始下一个试验，因此没有 worker
会闲着等待拖后腿者：

@rs-async-visualize-the-asynchronous-optimization-process
:::

::: {.slide title="墙钟时间优势" only="pytorch"}
所有试验相对墙钟时间的学习曲线。空闲下来的
worker 立即开始下一个试验，因此没有 worker
会闲着等待拖后腿者：

::: {.cols .vc}
::: {.col}
@-rs-async-visualize-the-asynchronous-optimization-process
:::

::: {.col .fig}
@!rs-async-visualize-the-asynchronous-optimization-process[out=2]
:::
:::
:::

::: {.slide title="回顾"}
- 从统计上看，异步随机搜索与同步随机搜索相当，
  但墙钟时间上要好得多。
- 这一骨架（worker 池、有空闲即分派）可以推广到
  *任何* HPO 算法——而不仅是随机搜索。
- 生产级 HPO 库（SyneTune、Ray Tune）都把
  异步作为默认行为。
:::
