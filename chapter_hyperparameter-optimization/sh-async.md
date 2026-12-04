```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('pytorch')
#required_libs("syne-tune[gpsearchers]==0.3.2")
```

# 异步逐次减半

:label:`sec_sh_async`

正如 :numref:`sec_rs_async` 中所见，我们可以通过把超参数配置的评估分布到多个实例或
单个实例的多个 CPU/GPU 上来加速 HPO。然而，与随机搜索相比，在分布式环境中异步地运行
逐次减半（successive halving，SH）并不那么直接。在决定下一个要运行哪个配置之前，我们
首先必须收集当前 rung 层级上的所有观测结果。这就要求在每个 rung 层级上同步各个 worker。
例如，对于最低的 rung 层级 $r_{\mathrm{min}}$，我们必须先评估完全部 $N = \eta^K$ 个配置，
才能把其中 $\frac{1}{\eta}$ 晋升到下一个 rung 层级。

在任何分布式系统中，同步通常意味着 worker 的空闲时间。首先，我们经常观察到不同超参数
配置之间的训练时间差异很大。例如，假设每层的滤波器数量是一个超参数，那么滤波器较少的
网络会比滤波器较多的网络更快完成训练，这意味着掉队者（straggler）会导致 worker 空闲。
此外，一个 rung 层级的槽位数并不总是 worker 数量的整数倍，这种情况下某些 worker 甚至
可能整整一轮都闲置。

图 :numref:`synchronous_sh` 展示了 $\eta=2$ 时同步 SH 对四个不同试验、两个 worker 的
调度情况。我们先是每个试验评估一个 epoch 的 Trial-0 和 Trial-1，并在它们完成后立即
继续下两个试验。我们必须先等 Trial-2 完成——它所花的时间远多于其他试验——然后才能把
最好的两个试验（即 Trial-0 和 Trial-3）晋升到下一个 rung 层级。这导致 Worker-1 空闲。
接着，我们继续 Rung 1。同样在这里，Trial-3 比 Trial-0 花费更长时间，又导致 Worker-0
产生额外的空闲时间。到达 Rung-2 后，只剩最好的试验 Trial-0，它只占用一个 worker。为了
避免 Worker-1 在此期间闲置，大多数 SH 实现会提前进入下一轮，并在第一个 rung 上开始
评估新试验（例如 Trial-4）。

![两个 worker 的同步逐次减半。](../img/sync_sh.svg)
:label:`synchronous_sh`

异步逐次减半（ASHA）:cite:`li-arxiv18` 将 SH 改造为适应异步并行场景。ASHA 的核心思想
是：一旦在当前 rung 层级上收集到至少 $\eta$ 个观测结果，就立即把配置晋升到下一个 rung
层级。这一决策规则可能导致次优晋升：某些配置被晋升到下一层级后，事后看来并不比同一
层级的大多数其他配置更好。另一方面，这样做我们摆脱了所有同步点。实践中，这类次优的
初始晋升对性能只有有限的影响，这不仅因为超参数配置的排序在各 rung 层级之间往往相当
一致，还因为 rung 随时间增长，越来越能反映该层级上度量值分布的真实情况。如果一个
worker 空闲，但没有任何配置可晋升，我们就以 $r = r_{\mathrm{min}}$（即第一个 rung
层级）启动一个新配置。

:numref:`asha` 展示了 ASHA 对相同配置的调度。Trial-1 一完成，我们就收集两个试验的结果
（即 Trial-0 和 Trial-1），并立即把其中较好的一个（Trial-0）晋升到下一个 rung 层级。
Trial-0 在 rung 1 上完成后，那里的试验太少，不足以支持进一步的晋升。于是我们回到
rung 0，评估 Trial-3。Trial-3 完成时，Trial-2 仍在运行。此时我们在 rung 0 上已评估了
3 个试验，在 rung 1 上已评估了 1 个试验。由于 Trial-3 在 rung 0 上表现不如 Trial-0，
且 $\eta=2$，我们还不能晋升任何新试验，于是 Worker-1 转而从零开始 Trial-4。然而，
一旦 Trial-2 完成且得分比 Trial-3 更差，后者便被晋升到 rung 1。此后，我们在 rung 1 上
已收集到 2 次评估，这意味着现在可以把 Trial-0 晋升到 rung 2。与此同时，Worker-1 继续
在 rung 0 上评估新试验（即 Trial-5）。


![两个 worker 的异步逐次减半（ASHA）。](../img/asha.svg)
:label:`asha`

```{.python .input #sh-async-asynchronous-successive-halving}
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #sh-async-asynchronous-successive-halving-1}
import contextlib
import io
import logging
import matplotlib.pyplot as plt
```

```{.python .input #sh-async-asynchronous-successive-halving-2}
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
        from syne_tune.optimizer.baselines import ASHA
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

我们使用 *Syne Tune*，目标函数来自 :numref:`sec_rs_async`，只改了一处：每个 epoch 结束
后它同时报告验证损失和验证误差，而 ASHA 依据损失来决策。在每个 rung 上，Syne Tune 会
停止其度量值超过该处目前已记录值的某个分位数（第一个 rung 上是中位数）的试验，并让
其他所有试验继续，包括度量值恰好等于分位数的那个试验。误差不适合作为这条规则的依据，
因为它存在并列。两个 epoch 之后，学习率较小的 LeNet 往往尚未开始学习：它对每张图像都
预测同一个类别，而由于每个类别占验证集的十分之一，其误差恰好是 0.9。当第一个 rung 上
超过一半的试验都取这个值时，中位数也是 0.9，于是它们一个都不会被停止。交叉熵损失是
连续的，不会并列，因此这条规则会在每个 rung 上停掉预期比例的试验。

```{.python .input #sh-async-objective-function-1  n=54}
def hpo_objective_lenet_synetune(learning_rate, batch_size, max_epochs):
    from d2l import torch as d2l
    from syne_tune import Reporter

    model = d2l.LeNet(lr=learning_rate, num_classes=10)
    trainer = d2l.Trainer(max_epochs=1, num_gpus=1)
    data = d2l.FashionMNIST(batch_size=batch_size)
    model.apply_init([next(iter(data.get_dataloader(True)))[0]], d2l.init_cnn)
    report = Reporter()
    for epoch in range(1, max_epochs + 1):
        if epoch == 1:
            # Initialize the state of Trainer
            trainer.fit(model=model, data=data)
        else:
            trainer.fit_epoch()
        metrics = trainer.validate()
        report(epoch=epoch, validation_loss=metrics['loss'],
               validation_error=1 - metrics['acc'])
```

我们还将使用与之前相同的配置空间：

```{.python .input #sh-async-objective-function-2  n=55}
min_number_of_epochs = 2
max_number_of_epochs = 10
eta = 2

config_space = {
    "learning_rate": loguniform(1e-2, 1),
    "batch_size": randint(32, 256),
    "max_epochs": max_number_of_epochs,
}
initial_config = {
    "learning_rate": 0.1,
    "batch_size": 128,
}
```

## 异步调度器

首先，我们定义并发评估试验的 worker 数量。我们还需要通过设定总墙钟时间的上限，来指定
随机搜索要运行多久。

```{.python .input #sh-async-asynchronous-scheduler-1  n=56}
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

运行 ASHA 的代码只是异步随机搜索所用代码的一个简单变体。

```{.python .input #sh-async-asynchronous-scheduler-2  n=56}
mode = "min"
metric = "validation_loss"
resource_attr = "epoch"

scheduler = ASHA(
    config_space,
    metric=metric,
    mode=mode,
    points_to_evaluate=[initial_config],
    max_resource_attr="max_epochs",
    resource_attr=resource_attr,
    grace_period=min_number_of_epochs,
    reduction_factor=eta,
)
```

这里，`metric` 和 `resource_attr` 指定与 `report` 回调一起使用的键名，而
`max_resource_attr` 表示目标函数的哪个输入对应 $r_{\mathrm{max}}$。此外，`grace_period`
给出 $r_{\mathrm{min}}$，`reduction_factor` 则是 $\eta$。我们可以像之前一样运行
Syne Tune（这大约需要 15 分钟）：

```{.python .input #sh-async-asynchronous-scheduler-3  n=57}
trial_backend = PythonBackend(
    tune_function=hpo_objective_lenet_synetune,
    config_space=config_space,
)

stop_criterion = StoppingCriterion(max_wallclock_time=max_wallclock_time)
tuner = Tuner(
    trial_backend=trial_backend,
    scheduler=scheduler,
    stop_criterion=stop_criterion,
    n_workers=n_workers,
    print_update_interval=int(max_wallclock_time * 0.6),
)
tuner.run()
```

注意，我们运行的是 ASHA 的一个变体，其中表现不佳的试验会被提前停止。这与我们在
:numref:`sec_mf_hpo_sh` 中的实现不同：在那里，每个训练任务都以固定的 `max_epochs`
启动。在后一种情形下，一个表现良好、最终要跑满 10 个 epoch 的试验，需要先训练 1 个、
再训练 2 个、再 4 个、再 8 个 epoch，每次都从头开始。这种“暂停—恢复”式调度可以通过
在每个 epoch 后保存训练状态的检查点来高效实现，但我们在这里避免这种额外的复杂性。
实验结束后，我们可以取回结果，并把迄今为止找到的最佳验证损失随墙钟时间绘成曲线。

```{.python .input #sh-async-asynchronous-scheduler-4  n=59}
d2l.set_figsize()
e = load_experiment(tuner.name)
e.plot()
```

## 可视化优化过程

我们再次把每个试验的学习曲线（以验证误差计）可视化（图中每种颜色代表一个试验）。
将其与 :numref:`sec_rs_async` 中的异步随机搜索作比较。正如在 :numref:`sec_mf_hpo` 中
针对逐次减半所见，许多试验都被提前停止，停在一个 rung 层级处或其后不久
（$r_{\mathrm{min}}$、$\eta r_{\mathrm{min}}$、$\ldots$）。然而，各试验并不会停在同一
位置，因为它们每个 epoch 所需的时间不同。如果我们运行的是标准逐次减半而非 ASHA，
就需要先同步各个 worker，才能把配置晋升到下一个 rung 层级。

```{.python .input #sh-async-visualize-the-optimization-process  n=60}
d2l.set_figsize([6, 2.5])
results = e.results
for trial_id in results.trial_id.unique():
    df = results[results["trial_id"] == trial_id]
    d2l.plt.plot(
        df["st_tuner_time"],
        df["validation_error"],
        marker="o"
    )
d2l.plt.xlabel("wall-clock time")
d2l.plt.ylabel("validation error")
```

## 小结

与随机搜索相比，逐次减半在异步分布式环境中运行起来并不那么简单。为了避免同步点，
我们尽可能快地把配置晋升到下一个 rung 层级，即使这意味着会晋升一些错误的配置。实践中
这通常无伤大雅，而且异步调度相对同步调度的收益通常远高于次优决策带来的损失。

## 练习

1. 一轮具有 $N = \eta^K$ 个配置、$r_{\mathrm{max}} = r_{\mathrm{min}}\eta^K$ 的同步逐次减半，在每个被晋升的试验都从头重启的情况下，训练 $(K+1)r_{\mathrm{max}}$ 个 epoch，如 :numref:`sec_mf_hpo_sh` 所述。
    1. 证明：若被晋升的试验改为从检查点恢复，则这一轮训练 $r_{\mathrm{max}}(1 + K(1 - 1/\eta))$ 个 epoch，且重启最多多花费 $\eta/(\eta - 1)$ 倍。
    2. 在本节代码运行的停止式变体中，每个试验都以 `max_epochs` 等于 $r_{\mathrm{max}}$ 启动，在 rung $r_j$ 处 Syne Tune 让占比 $r_j/r_{j+1}$ 的最好的那些试验继续，其中 $r_{j+1}$ 是下一个 rung 层级或 $r_{\mathrm{max}}$。假设恰好按这些比例继续。证明全部试验中有 $r_{\mathrm{min}}/r_j$ 的比例到达 $r_j$，并对 rung 层级 2、4、8 以及 $r_{\mathrm{max}} = 10$ 计算每个试验的期望 epoch 数。
    3. 那么 ASHA 在 15 分钟内应该启动多少倍于 :numref:`sec_rs_async` 中异步随机搜索的试验数量？后者对每个试验训练 10 个 epoch。请与两次运行中的试验数量作比较，并指出一个被 epoch 计数所遗漏的成本。
2. 在本节开头描述的晋升式 ASHA 中，某 rung 上的试验一旦位于该 rung $m$ 个结果中最好的 $\lfloor m/\eta \rfloor$ 之列且此前未被晋升过，便被晋升。令 $r_{\mathrm{max}} = r_{\mathrm{min}}\eta^K$。
    1. 证明：与同步逐次减半一样，在任何试验到达 $r_{\mathrm{max}}$ 之前，至少必须有 $\eta^K$ 个试验在 rung $r_{\mathrm{min}}$ 上完成。
    2. 在代码所运行的停止式变体中，第一个到达某 rung 的试验总是继续，因为单个已记录的值无法确定截断线。在第一个试验能到达 $r_{\mathrm{max}}$ 之前，必须有多少个试验在 $r_{\mathrm{min}}$ 上完成？
    3. 这两个答案对运行早期的最优轨迹（incumbent trajectory）意味着什么？
3. 异步决策基于到目前为止已到达的结果。假设某个 rung 上各试验的度量值是来自一个连续分布的独立抽样（正如验证损失那样），并以随机顺序到达。
    1. 在晋升式变体中，从某 rung 的第一次晋升会把前 $\eta$ 个结果中最好的那个晋升。证明：对于足够大的 rung，该试验以概率 $1-(1-1/\eta)^\eta$ 属于该 rung 上全部试验中最好的 $1/\eta$ 比例。对 $\eta = 2, 3, 4$ 求出该概率的值，并求 $\eta \to \infty$ 时的极限。
    2. 在停止式变体中，第 $k$ 个到达 rung $r_j$ 的试验，若其验证损失至多为 `np.quantile(values, q)` 则继续，其中 `values` 保存该 rung 到此为止记录的 $k$ 个损失（含其自身），且 $q = r_j/r_{j+1}$。证明它以概率 $(\lfloor (k-1)q \rfloor + 1)/k$ 继续，并对 $q = 1/2$、$k = 1, \ldots, 5$ 求值。一轮中的哪些试验会从中受益？
    3. 由 `e.results` 出发，对 rung 层级 2、4、8 分别计算到达该 rung 且未在此处被停止的试验比例，略去在时间上限到达时仍在运行的试验。若某试验最后一次报告的 epoch 位于 $r_j$ 与下一个 rung 层级之间，则把它计作在 rung $r_j$ 处被停止，因为停止决策可能晚一个 epoch 才到达。将这些比例与 $r_j/r_{j+1}$ 作比较。
4. 正文认为 ASHA 的早期决策危害不大，因为配置的排序在各 rung 层级之间往往一致。请用 :numref:`sec_rs_async` 中异步随机搜索的学习曲线检验这一论断，其中每个试验都训练了 10 个 epoch 并在每个 epoch 后报告其验证误差。用 `load_experiment` 和那次调优运行的名称加载这些结果。
    1. 对于完成了 10 个 epoch 的试验，计算 2 epoch 后与 10 epoch 后的误差之间、以及 4 epoch 后与 10 epoch 后的误差之间的 Spearman 秩相关（`scipy.stats.spearmanr`）。
    2. 按各试验到达每个 rung 的顺序，将它们回放到本节那次运行所用的停止规则中，应用于验证误差——该运行记录的唯一度量：rung 层级 2、4、8，继续比例 $1/2$、$1/2$ 和 $4/5$，某 rung 上的第一个试验总是继续，且误差恰好等于截断线的试验继续。忽略“停止某试验本会改变后续试验的时序”这一点。在 10 epoch 后误差落在最佳值 0.02 之内的试验中，有多少会被停止？分别在哪些 rung 上？
    3. 用 `grace_period=4` 重复该回放，这给出 rung 层级 4 和 8，继续比例为 $1/2$ 和 $4/5$。报告每次回放训练的 epoch 数，以及最佳试验是否存活。
5. 在 :numref:`sec_api_hpo` 的 API 中实现晋升式 ASHA，作为 `d2l.HPOScheduler` 的子类 `ASHAScheduler`，参数为 `searcher`、`eta`、`r_min` 和 `r_max`，rung 层级与 `d2l.SuccessiveHalvingScheduler` 相同。其 `update` 把每个结果记录在相应的 rung 上。其 `suggest` 自顶向下扫描各 rung，返回第一个位于其 rung 上 $m$ 个结果中最好的 $\lfloor m/\eta \rfloor$ 之列且尚未被晋升过的配置，并把 `max_epochs` 设为下一个 rung 层级。若不存在这样的配置，则在 $r_{\mathrm{min}}$ 处返回一个新配置。
    1. 用 `d2l.HPOTuner`、`d2l.RandomSearcher` 和 :numref:`sec_mf_hpo_sh` 的配置空间，在一个立即返回的合成目标上测试该调度器：目标返回一个依赖于 `learning_rate`、随 `max_epochs` 递减、并带有一点噪声的误差。
    2. 在该目标上分别运行 `ASHAScheduler` 和 `d2l.SuccessiveHalvingScheduler` 各 60 个试验，取 $r_{\mathrm{min}} = 2$、$\eta = 2$、$r_{\mathrm{max}} = 10$。报告每个调度器在各 rung 上评估的试验数量、每个调度器首次在 $r_{\mathrm{max}}$ 上评估配置时的试验序号，以及各自在 $r_{\mathrm{max}}$ 上评估的最佳配置的无噪声误差。


:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/12101)
:end_tab:

<!-- slides -->

::: {.slide title="Asynchronous Successive Halving"}
同步逐次减半有一个问题：在每个 rung 上，你必须等*所有*存活的配置
完成才能晋升。有多个 worker 时，快的配置先完成，只能闲置等待
掉队者。

![同步 SH：worker 在 rung 边界处等待慢试验时闲置。](../img/sync_sh.svg){width=72%}
:::

::: {.slide title="ASHA: Promote Without Waiting"}
**ASHA**（Asynchronous Successive Halving）解决了这一问题：
配置一旦达标就立即晋升到下一个 rung，无需等待同批其余配置。
worker 总有事情可做。

![ASHA：空闲 worker、达标配置、立即晋升。](../img/asha.svg){width=72%}

一流水准的 HPO 性能，且只用一种并行机制就同时处理了
早停与并行分发。
:::

::: {.slide title="ASHA Setup"}
导入 Syne Tune 的 ASHA 调度器，并复用随机搜索一节中同一套目标
函数。唯一的新想法是让 `max_epochs` 成为资源预算：

@sh-async-asynchronous-successive-halving
:::

::: {.slide title="Objective with Epochs as Budget"}
目标函数在每个 epoch 后报告验证损失和误差，使调度器无需等待完整
训练即可停止、继续或晋升某个试验。ASHA 按损失排序：未训练的
LeNet 只预测一个类别（误差恰好为 0.9），而当多数试验在该处并列时，
中位数截断线一个也停不掉。

@sh-async-objective-function-1
:::

::: {.slide title="ASHA Configuration"}
rung 预算按几何级数增长：

$$r_i = r_{\min}\eta^i,\quad r_i \le r_{\max}.$$

在 $\eta=2$ 下，约一半试验在每个 rung 晋级，存活者获得
两倍的训练预算：

@sh-async-objective-function-2
:::

::: {.slide title="ASHA scheduler"}
按 rung 的“减半账本”：每本账保存已完成至多预算 $r_i$ 的配置。
当某个 worker 空闲时，跨所有 rung 查找是否有配置达到晋升条件
（位于其 rung 的前 $1/\eta$）；若没有，则采样新配置：

晋升规则：在 rung $i$ 上观测到至少 $\eta$ 个试验后，仅当某配置
位于该 rung 最好的 $\lfloor n_i/\eta \rfloor$ 个得分之中时才晋升它。

@sh-async-asynchronous-scheduler-1
:::

::: {.slide title="Configuring the ASHA scheduler"}
Syne Tune 的 `ASHA` 按验证损失对试验排序，让每个试验都从
`grace_period` 个 epoch 起步，并晋升前 $1/\eta$：

@sh-async-asynchronous-scheduler-2
:::

::: {.slide title="ASHA scheduler (cont.)"}
tuner 的启动代码有意从讲义幻灯片中省去：其控制台输出属于后端
簿记细节，而非概念性步骤。相关的结果是加载自已完结实验的最优
轨迹曲线。

@sh-async-asynchronous-scheduler-4
:::

::: {.slide title="Running ASHA" only="pytorch"}
@sh-async-visualize-the-optimization-process[out=2]
:::

::: {.slide title="Running ASHA" except="pytorch"}
@sh-async-visualize-the-optimization-process
:::

::: {.slide title="Recap"}
- ASHA = 无 rung 边界等待的 SH——配置一旦达标立即晋升。
- worker 始终忙碌；吞吐量随 worker 数量的扩展接近线性。
- 大规模 HPO 的实用默认选择。SyneTune / Ray Tune 均开箱即带
  ASHA。
:::
