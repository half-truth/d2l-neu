```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 实用函数与类
:label:`sec_utils`

本节包含本书所用实用函数与类的实现。标记为 `#@save` 的单元格会被复制进
`d2l` 包，以便任何一节都能以 `d2l.plot`、`d2l.set_figsize` 等方式调用其中
的函数。

```{.python .input #utils-utility-functions-and-classes-1}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #utils-utility-functions-and-classes-1  n=1}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #utils-utility-functions-and-classes-1}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #utils-utility-functions-and-classes-1}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #utils-utility-functions-and-classes-4}
%%tab mxnet
import collections
import inspect
import random
import sys
from IPython import display
from matplotlib import ticker
from matplotlib_inline import backend_inline
```

```{.python .input #utils-utility-functions-and-classes-4}
%%tab pytorch, tensorflow, jax
import collections
import inspect
from IPython import display
from matplotlib import ticker
from matplotlib_inline import backend_inline
```

## 超参数实用工具

```{.python .input #utils-utility-functions-and-classes-2}
@d2l.add_to_class(d2l.HyperParameters)  #@save
def save_hyperparameters(self, ignore=None):
    """Save function arguments into instance attributes."""
    ignore = [] if ignore is None else ignore
    frame = inspect.currentframe().f_back
    _, _, _, local_vars = inspect.getargvalues(frame)
    self.hparams = {k:v for k, v in local_vars.items()
                    if k not in set(ignore+['self']) and not k.startswith('_')}
    for k, v in self.hparams.items():
        setattr(self, k, v)
```

## 进度与绘图

本书中的大多数绘图都来自 `d2l.plot`，它在一组坐标轴中绘制一条或多条曲线。
第一个单元格设置图像的格式与尺寸（`use_svg_display`、`set_figsize`），以及
坐标轴的标签、范围和刻度类型（`set_axes`）。在对数坐标轴上，`set_log_ticks`
以统一的格式标注所有主刻度。

```{.python .input #calculus-visualization-utilities-1}
def use_svg_display():  #@save
    """Use the svg format to display a plot in Jupyter."""
    backend_inline.set_matplotlib_formats('svg')

def set_figsize(figsize=(3.5, 2.5)):  #@save
    """Set the figure size for matplotlib."""
    use_svg_display()
    d2l.plt.rcParams['figure.figsize'] = figsize

def set_log_ticks(axis):  #@save
    """Label all major ticks of a log axis in one format."""
    lo, hi = axis.get_view_interval()
    if 0 < lo and hi < 100 * lo:  # Under two decades: ticks at 1, 2, 5
        axis.set_major_locator(ticker.LogLocator(subs=(1, 2, 5)))
    ticks = axis.get_major_locator().tick_values(lo, hi)
    plain = all(1e-4 <= t < 1e5 for t in ticks if lo <= t <= hi)

    def label(v, _):
        if plain:  # 0.001, 0.01, ..., 10000
            return f'{v:g}'
        m, k = f'{v:.3e}'.split('e')  # 2.500e-05 -> '2.500', '-05'
        m, power = f'{float(m):g}', f'10^{{{int(k)}}}'  # '2.5', '10^{-5}'
        return f'${power}$' if m == '1' else f'${m}\\times{power}$'

    axis.set_major_formatter(ticker.FuncFormatter(label))
    axis.set_minor_formatter(ticker.NullFormatter())

#@save
def set_axes(axes, xlabel, ylabel, xlim, ylim, xscale, yscale, legend,
             legend_loc=None):
    """Set the axes for matplotlib. legend_loc is a matplotlib legend
    location, or 'outside' for beside the axes, clear of the curves."""
    axes.set_xlabel(xlabel), axes.set_ylabel(ylabel)
    axes.set_xscale(xscale), axes.set_yscale(yscale)
    axes.set_xlim(xlim),     axes.set_ylim(ylim)
    for axis, scale in ((axes.xaxis, xscale), (axes.yaxis, yscale)):
        if scale == 'log':
            set_log_ticks(axis)
    if legend and legend_loc == 'outside':
        axes.legend(legend, loc='center left', bbox_to_anchor=(1, 0.5))
    elif legend:
        axes.legend(legend, loc=legend_loc)  # None: matplotlib's best spot
    axes.grid()
```

`plot` 的大部分代码都是把输入整理成曲线列表的形式。

```{.python .input #calculus-visualization-utilities-4}
#@save
def plot(X, Y=None, xlabel=None, ylabel=None, legend=None, xlim=None,
         ylim=None, xscale='linear', yscale='linear',
         fmts=('-', 'm--', 'g-.', 'r:'), figsize=(3.5, 2.5), axes=None,
         legend_loc=None):
    """Plot data points."""
    legend = [] if legend is None else legend

    def has_one_axis(X):  # True if X (tensor or list) has 1 axis
        return (hasattr(X, "ndim") and X.ndim == 1 or isinstance(X, list)
                and not hasattr(X[0], "__len__"))
    
    if has_one_axis(X): X = [X]
    if Y is None:
        X, Y = [[]] * len(X), X
    elif has_one_axis(Y):
        Y = [Y]
    if len(X) != len(Y):
        X = X * len(Y)
        
    set_figsize(figsize)
    if axes is None:
        axes = d2l.plt.gca()
    axes.cla()
    # Extend the formats with new colors so that no curve is dropped
    fmts = list(fmts) + [f'C{i % 10}' + ('-', '--', '-.', ':')[i % 4]
                         for i in range(len(fmts), len(Y))]
    for x, y, fmt in zip(X, Y, fmts):
        axes.plot(x, y, fmt) if len(x) else axes.plot(y, fmt)
    set_axes(axes, xlabel, ylabel, xlim, ylim, xscale, yscale, legend,
             legend_loc)
```

:numref:`sec_oo-design` 中的 `ProgressBoard` 在调用线程上绘图。`show` 将
所有曲线渲染到一个新图像中，并替换 notebook 输出中同一看板的上一帧。在
无头（headless）图书构建中只有最后一次调用会渲染，因此执行后的 notebook
每个看板只记录一张图。损失画在左轴上，精度画在右侧的第二根轴上；此时
图例移到图的上方，以免遮挡任何一组曲线。验证集数据点以及任何只有一个点
的曲线都用圆点标记，从而即使只跑一个 epoch 也依然可见。

```{.python .input #utils-utility-functions-and-classes-3  n=22}
#@save
import os
from matplotlib.figure import Figure

@d2l.add_to_class(d2l.ProgressBoard)  #@save
def show(self, final=True):
    """Redraw all curves; the book build renders only the final call."""
    if not self.display or (
            not final and os.environ.get('D2L_NB_CAPTURE') == '1'):
        return
    d2l.use_svg_display()
    fig = Figure(figsize=self.figsize)
    self._plot(fig.add_subplot())
    if self.handle is None:
        self.handle = display.display(fig, display_id=True)
    else:
        self.handle.update(fig)

@d2l.add_to_class(d2l.ProgressBoard)  #@save
def _plot(self, ax):
    """Losses on the left axis, accuracies on a right one."""
    acc_ax = None
    for i, (label, (xs, ys)) in enumerate(self.data.items()):
        target = ax
        if label.endswith('acc'):
            acc_ax = acc_ax or ax.twinx()
            target = acc_ax
        # Mark validation points, and any curve that has a single point
        marked = label.startswith('val') or len(xs) == 1
        target.plot(xs, ys, ('-', '--', '-.', ':')[i % 4], color=f'C{i % 10}',
                    marker='o' if marked else None, markersize=3,
                    clip_on=not marked, label=label)
    ax.set_xlabel(self.xlabel), ax.set_ylabel(self.ylabel)
    ax.set_xscale(self.xscale), ax.set_yscale(self.yscale)
    if self.xlim: ax.set_xlim(self.xlim)
    if self.ylim: ax.set_ylim(self.ylim)
    if self.yscale == 'log': d2l.set_log_ticks(ax.yaxis)
    if acc_ax is not None: acc_ax.set_ylabel('accuracy')
    lines = list(ax.get_lines()) + list(acc_ax.get_lines() if acc_ax else [])
    labels = [line.get_label() for line in lines]
    if acc_ax is not None:  # Above the axes: no curve of either axis is hidden
        ax.legend(lines, labels, loc='lower center', ncol=len(lines),
                  bbox_to_anchor=(0.5, 1), frameon=False)
    elif lines:
        ax.legend(lines, labels)
    ax.grid()
```

:begin_tab:`pytorch, jax`
`show_trace_2d` 在目标函数 `f` 的等高线之上绘制二维更新规则的迭代轨迹，
即 :numref:`sec_gd` 中 `d2l.train_2d` 返回的结果。窗口覆盖起点 $(-5, -2)$
与原点处的极小值，并会加宽以容纳整条轨迹。除非轨迹沿某一轴发散，两轴
共用同一比例尺。
:end_tab:

```{.python .input #utils-progress-and-plotting-1}
%%tab pytorch, jax
def show_trace_2d(f, results):  #@save
    """Show the trace of 2D variables over the contours of f."""
    x1s, x2s = zip(*[(float(a), float(b)) for a, b in results])
    grids = []  # A window around start and minimum, widened to fit the trace
    for (lo, hi), xs in zip([(-5.5, 1.0), (-3.0, 3.0)], (x1s, x2s)):
        lo, hi = min(lo, min(xs) - 0.5), max(hi, max(xs) + 0.5)
        grids.append(d2l.arange(lo, hi, (hi - lo) / 100))
    x1, x2 = d2l.meshgrid(*grids, indexing='ij')
    width, height = (float(g[-1] - g[0]) for g in grids)
    equal = 0.25 < height / width < 4  # Equal scales unless the trace diverged
    d2l.set_figsize((3, 2.8) if equal else (3.5, 2.5))
    d2l.plt.contour(x1, x2, f(x1, x2), colors='0.6', linewidths=0.8)
    d2l.plt.plot(x1s, x2s, '-o', color='C1', markersize=4)
    d2l.plt.xlabel('$x_1$')
    d2l.plt.ylabel('$x_2$')
    if equal:
        d2l.plt.gca().set_aspect('equal')
```

:begin_tab:`pytorch`
`plot_intervals` 绘制带区间估计的图形，例如带 bootstrap 误差条的精度。
`series` 将一个标签映射到与 `x` 等长的三个序列：估计值及其区间的下端与
上端；`nan` 表示省略该点。`kind='errorbar'` 时每个估计值是一个带误差条的
标记，且各序列在同一 `x` 处并排摆放，使误差条互不遮挡；`kind='band'` 时
每个序列是一条带阴影带的线。`x` 可以是数字或类别名。`reference` 画一条
虚线水平线，例如随机猜测精度或零；`xscale` 可取 `'linear'`、`'log'` 或
`'log2'`。第 $i$ 个序列以颜色 `Ci` 绘制，函数返回坐标轴，以便调用者追加
相匹配的线条。`marks` 向序列中添加更多数据点，例如第二个估计器：它将一个
名字映射为 matplotlib 格式（`'--'`、`'D'`），并按序列标签给出点
`(xs, ys)`，以该序列的颜色绘制并在图例中以黑色列出一次。
:end_tab:

```{.python .input #utils-plot-intervals}
%%tab pytorch
#@save
def plot_intervals(x, series, xlabel, ylabel, *, kind='errorbar',
                   reference=None, xscale='linear', axes=None, marks=None):
    """Estimates with intervals: `series` maps a label to (mean, lo, hi);
    `marks` maps a name to (fmt, {label: (xs, ys)})."""
    if kind not in ('errorbar', 'band') or xscale not in ('linear', 'log',
                                                          'log2'):
        raise ValueError(f'unknown kind {kind!r} or xscale {xscale!r}')
    x = np.asarray(x)
    categorical = not np.issubdtype(x.dtype, np.number)
    pos = np.arange(len(x), dtype=float) if categorical else x.astype(float)
    logx = xscale != 'linear' and not categorical
    # Side-by-side offsets, in the units in which the x-axis is even
    to_axis, from_axis = (np.log, np.exp) if logx else (np.asarray,) * 2
    gaps = np.diff(np.unique(to_axis(pos)))
    width = 0.6 * (gaps.min() if len(gaps) else 1.0) / len(series)
    if axes is None:
        d2l.set_figsize()
        axes = d2l.plt.gca()
    for i, (label, (mean, lo, hi)) in enumerate(series.items()):
        mean, lo, hi = (np.asarray(v, dtype=float) for v in (mean, lo, hi))
        if not mean.shape == lo.shape == hi.shape == pos.shape:
            raise ValueError(f'{label}: mean, lo and hi need {len(pos)} '
                             'values each')
        err = np.stack([mean - lo, hi - mean])
        if np.any(err < -1e-9):  # nan (a missing point) passes
            raise ValueError(f'{label}: an interval misses its estimate')
        color = f'C{i % 10}'
        if kind == 'band':
            axes.plot(pos, mean, '-', color=color, label=label)
            axes.fill_between(pos, lo, hi, color=color, alpha=0.2,
                              linewidth=0)
        else:
            at = from_axis(to_axis(pos) + (i - (len(series) - 1) / 2) * width)
            axes.errorbar(at, mean, yerr=np.clip(err, 0, None), fmt='o',
                          color=color, markersize=4, capsize=3, label=label)
    for name, (fmt, points) in (marks or {}).items():
        for i, label in enumerate(series):
            if label in points:
                axes.plot(*points[label], fmt, color=f'C{i % 10}')
        axes.plot([], [], fmt, color='black', label=name)  # legend only
    if reference is not None:
        axes.axhline(reference, linestyle='--', color='black', linewidth=0.8)
    if logx:
        axes.set_xscale('log', base=2 if xscale == 'log2' else 10)
    if categorical or logx:  # One tick per x value
        axes.set_xticks(pos, [str(v) if categorical else f'{v:g}' for v in x])
        axes.xaxis.set_minor_locator(ticker.NullLocator())
    if categorical and len(x) > 3:  # Slanted names do not collide
        axes.set_xticklabels(axes.get_xticklabels(), rotation=30, ha='right')
    axes.set_xlabel(xlabel), axes.set_ylabel(ylabel)
    if len(series) > 1 or marks:
        axes.legend()
    axes.grid(axis='y' if categorical else 'both')  # No line through a bar
    return axes
```

## 强化学习实用工具

```{.python .input #utils-utility-functions-and-classes-18}
%%tab pytorch, jax

def plot_curves(curves, xlabel, ylabel, smooth=1, reference=None,  #@save
                ylim=None, x=None, xscale='linear', yscale='linear',
                band='range'):
    """One panel per call. `curves` maps a label to an array of shape
    [seed, step] (or [step] for a single seed); plots the seed median and a
    shaded band over the seeds: min to max (`band='range'`) or the
    interquartile range (`band='iqr'`, the better summary from five seeds
    on). `smooth`, if greater than 1, replaces each point by the mean of the
    `smooth` steps that end there, before the seed statistics; the first
    `smooth - 1` steps lack a full window and are dropped. `x` gives the
    position of each step (default 0, 1, 2, ...). `reference`, if given,
    draws a dashed horizontal line; `ylim` fixes the y-axis range; `xscale`
    and `yscale` take matplotlib's scale names, e.g. 'log'."""
    set_figsize((6, 4))
    for name, values in curves.items():
        values = np.atleast_2d(values)
        xs = np.arange(values.shape[1]) if x is None else np.asarray(x)
        if smooth > 1:
            kernel = np.ones(smooth) / smooth
            values = np.stack([np.convolve(v, kernel, 'valid')
                               for v in values])
            xs = xs[smooth - 1:]      # each window sits at its last step
        line, = plt.plot(xs, np.median(values, axis=0), label=name)
        if values.shape[0] > 1:
            lo, hi = ((values.min(axis=0), values.max(axis=0))
                      if band == 'range' else
                      np.percentile(values, [25, 75], axis=0))
            plt.fill_between(xs, lo, hi, alpha=0.2, color=line.get_color())
    if reference is not None:
        plt.axhline(reference, linestyle='--', color='gray')
    if ylim is not None:
        plt.ylim(ylim)
    plt.xscale(xscale)
    plt.yscale(yscale)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend()

def plot_hist(samples, xlabel, ylabel, bins=60, vlines=()):  #@save
    """Overlaid histograms of `samples` (label -> values), dashed at `vlines`."""
    set_figsize((6, 4))
    for name, x in samples.items():
        plt.hist(x, bins=bins, alpha=0.5, label=name)
    for v in vlines:
        plt.axvline(v, linestyle='--', color='black')
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend()

def show_grid(desc, values, policy=None, titles=None,  #@save
              diverging=False, fmt='{:.2f}'):
    """A gridworld in the style of the chapter's figures. Each cell is
    shaded by `values` (white to blue, or with `diverging=True` red to blue
    around zero, for differences) and shows its state index (top left), its
    value (bottom left) and an arrow for the action of `policy`, if given.
    Holes are grey and the goal green; S, H and G sit at the bottom right.
    The grid shape is read from `desc` (e.g. `env.unwrapped.desc`).
    `values` and `policy` may each be a single frame, shape (num_states,),
    or a sequence of frames, shape (num_frames, num_states); `titles`, if
    given, labels each frame."""
    h, w = desc.shape
    values = np.atleast_2d(values).reshape(-1, h * w)
    if policy is not None:
        policy = np.atleast_2d(policy).reshape(-1, h * w)
    if diverging:
        top = max(np.abs(values).max(), 1e-12)
        cmap, norm = plt.get_cmap('RdBu'), plt.Normalize(-top, top)
    else:
        cmap = plt.get_cmap('Blues')
        norm = plt.Normalize(min(0.0, values.min()),
                             max(values.max(), 1e-12))
    move = {0: (-1, 0), 1: (0, 1), 2: (1, 0), 3: (0, -1)}   # (dx, dy)
    fig, axes = plt.subplots(1, len(values), squeeze=False,
                             figsize=(3.6 * len(values), 3.6))
    for k, ax in enumerate(axes[0]):
        for s in range(h * w):
            y, x = divmod(s, w)
            cell, v = desc[y, x].decode(), values[k, s]
            fill = {'H': ('#565D66', 0.55), 'G': ('#2CA02C', 0.35)}.get(
                cell, (cmap(norm(v)), 1.0))
            ax.add_patch(plt.Rectangle((x, y), 1, 1, fc=fill[0],
                                       alpha=fill[1], ec='black', lw=1.0))
            shade = np.abs(norm(v) - 0.5) * 2 if diverging else norm(v)
            ink = 'white' if cell == 'H' or (cell != 'G' and shade > 0.6) \
                else 'black'
            ax.text(x + 0.07, y + 0.07, str(s), ha='left', va='top',
                    fontsize=9, color=ink)
            if cell not in 'HG' or np.abs(v) > 1e-9:   # terminal: 0
                ax.text(x + 0.07, y + 0.93, fmt.format(v), ha='left',
                        va='bottom', fontsize=10, color=ink)
            if cell in 'SHG':
                ax.text(x + 0.82, y + 0.80, cell, ha='center', va='center',
                        fontsize=13, fontweight='bold', color=ink)
            if policy is not None and cell not in 'HG':
                dx, dy = move[int(policy[k, s])]
                ax.annotate('', xy=(x + 0.5 + 0.22 * dx, y + 0.45 + 0.22 * dy),
                            xytext=(x + 0.5 - 0.22 * dx,
                                    y + 0.45 - 0.22 * dy),
                            arrowprops=dict(arrowstyle='-|>', color=ink,
                                            lw=1.6, mutation_scale=14))
        ax.set_xlim(0, w)
        ax.set_ylim(h, 0)
        ax.set_aspect('equal')
        ax.axis('off')
        if titles is not None:
            ax.set_title(titles[k])
    fig.tight_layout()

def run_seeds(train, num_seeds, **kwargs):  #@save
    """Run train(seed, **kwargs), a generator of curve points, per seed."""
    return np.array([list(train(seed, **kwargs)) for seed in range(num_seeds)])

def on_grid(runs, grid, col, smooth=1):  #@save
    """Resample per-episode rows (env step, value, ...) onto an env-step
    grid. For each run, drop the rows whose column `col` is NaN, average
    the column over the last `smooth` episodes, and interpolate linearly at
    the grid points; returns [run, grid point], the input of plot_curves."""
    out = []
    for r in runs:
        r = np.asarray(r, dtype=float)
        r = r[~np.isnan(r[:, col])]
        v = np.convolve(r[:, col], np.ones(smooth) / smooth, 'valid')
        out.append(np.interp(grid, r[smooth - 1:, 0], v))
    return np.stack(out)
```

:begin_tab:`pytorch, jax`
`run_seeds` 对每个随机种子运行一次训练生成器，并将其产出的曲线堆叠成
`plot_curves` 所期望的 (seed, step, ...) 形状数组。离策略（off-policy）
智能体每个 episode 只汇报一次，而各种子完成的 episode 数不同；`on_grid`
将这类按 episode 记录的数据放到以环境步数为单位的公共网格上，使它们也能
被堆叠和绘制。
:end_tab:

:begin_tab:`jax`
强化学习智能体的 JAX 实现一次只作用于一个状态，并在长度逐批变化的批次上
更新。编译后的代码以网络结构、输入形状和优化器为键，因此有三个辅助函数
用于减少编译次数。`forward_np` 为每种网络结构编译一次前向传播，并在每次
调用时读取网络的当前参数，因此优化器步进无需重新编译。`_pad` 与 `_bucket`
将批次填充到下一个 2 的幂（至少 64 行），使编译好的更新可在不同长度的批次
间复用；`padded` 将一个批次的若干数组一起填充并附加一个标记真实行的掩码，
使更新可以在计算均值时忽略填充行。`shared_adam` 为每个学习率保留一个
`optax.adam`，使相同学习率创建的智能体共享编译好的更新；`plain_sgd` 对
普通 SGD 做同样的事，某些实验用它替代 Adam。
:end_tab:

```{.python .input #utils-reinforcement-learning-utilities-1}
%%tab pytorch
def plain_sgd(net, lr):  #@save
    """A plain SGD optimizer over the parameters of `net`."""
    return torch.optim.SGD(net.parameters(), lr=lr)
```

```{.python .input #utils-reinforcement-learning-utilities-1}
%%tab jax
#@save
_forwards = {}                          # one compiled forward per net structure

#@save
import weakref
_splits = weakref.WeakKeyDictionary()  # per net: its forward and variables

def forward_np(net, x):  #@save
    """net(x) for numpy x, as numpy, through one compiled forward per net
    structure and input shape. The net is split once and its variables are
    kept, so each call reads their current values: optimizer steps show up
    without splitting again."""
    if net not in _splits:
        graph, state = nnx.split(net)
        tree = jax.tree.structure(state)
        if (graph, tree) not in _forwards:
            _forwards[graph, tree] = jax.jit(lambda leaves, x: nnx.merge(
                graph, jax.tree.unflatten(tree, leaves))(x))
        _splits[net] = _forwards[graph, tree], jax.tree.leaves(
            state, is_leaf=lambda v: isinstance(v, nnx.Variable))
    forward, variables = _splits[net]
    leaves = [v.get_raw_value() for v in variables]
    return jax.tree.map(np.asarray, forward(leaves, x))

def _pad(x, size):  #@save
    """Zero-pad axis 0 of an array to `size` rows."""
    x = np.asarray(x)
    return np.pad(x, ((0, size - len(x)),) + ((0, 0),) * (x.ndim - 1))

def _bucket(n):  #@save
    """Padded batch length: the next power of two, at least 64, so that a
    compiled pass is reused across batches of different lengths."""
    return 1 << max(6, (n - 1).bit_length())

def padded(*arrays):  #@save
    """The arrays zero-padded along axis 0 to a shared bucket length, plus a
    0/1 mask of the real rows, so that one compiled pass serves every batch
    length."""
    n = len(arrays[0])
    size = _bucket(n)
    mask = (np.arange(size) < n).astype(np.float32)
    return (*(_pad(x, size) for x in arrays), mask)

#@save
_adams = {}

def shared_adam(lr):  #@save
    """One optax.adam per learning rate, shared by all agents: compiled
    updates are keyed on the optimizer, so a new agent reuses the compiled
    code instead of compiling it again."""
    return _adams.setdefault(lr, optax.adam(lr))

#@save
_sgds = {}

def plain_sgd(net, lr):  #@save
    """A plain SGD optimizer over `net`, one optax.sgd per learning rate."""
    return nnx.Optimizer(net, _sgds.setdefault(lr, optax.sgd(lr)),
                         wrt=nnx.Param)
```

## 用于图像评分的特征网络
:label:`subsec_utils_feature_cnn`

:begin_tab:`pytorch, jax`
生成式各章用一个小型 CIFAR-10 分类器的特征来给图像打分
（:numref:`sec_dcgan`）。`load_cifar10_arrays` 返回缩放到 $[-1, 1]$ 的
CIFAR-10 训练与测试图像及其标签。`FeatureCNN` 是一个由三个卷积块组成的
分类器，每块包含批归一化、ReLU 和 $2 \times 2$ 最大池化，之后是全局平均
池化加一个线性头；其 `features` 方法返回池化后的特征，`resolution` 参数
设定它首先把输入缩放到的尺寸，缩小时会对输入做低通滤波。
`train_feature_cnn` 在随机水平翻转（以及可选的随机平移）上，以 one-cycle
学习率调度和 Adam 训练它。
:end_tab:

```{.python .input #utils-feature-networks-for-image-scores}
%%tab pytorch
#@save
def load_cifar10_arrays():
    """CIFAR-10 on the GPU if there is one, pixel values scaled to [-1, 1].
    Returns train_X, train_y, test_X, test_y."""
    import pickle, warnings  # not in the d2l library preamble
    d2l.DATA_HUB['cifar10'] = (
        'https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz',
        '874905e36347c8536514d0a26261acf3bff89bc7')
    cifar_dir = d2l.download_extract('cifar10', 'cifar-10-batches-py')
    def load_batch(name):
        with open(f'{cifar_dir}/{name}', 'rb') as f, warnings.catch_warnings():
            warnings.simplefilter('ignore')   # legacy NumPy pickle format
            batch = pickle.load(f, encoding='bytes')
        X = torch.tensor(batch[b'data'], dtype=torch.float32)
        return X.reshape(-1, 3, 32, 32) / 127.5 - 1, torch.tensor(
            batch[b'labels'])
    Xs, ys = zip(*[load_batch(f'data_batch_{i}') for i in range(1, 6)])
    test_X, test_y = load_batch('test_batch')
    device = d2l.try_gpu()
    return (torch.cat(Xs).to(device), torch.cat(ys).to(device),
            test_X.to(device), test_y.to(device))

#@save
class FeatureCNN(nn.Module):
    """Three conv blocks, global average pooling, and a linear head. Inputs
    are first resized bilinearly to resolution x resolution."""
    def __init__(self, feature_dim=128, resolution=32):
        super().__init__()
        self.resolution = resolution
        widths = [3, 32, 64, feature_dim]
        self.blocks = nn.ModuleList(
            [nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1),
                           nn.BatchNorm2d(c_out), nn.ReLU(),
                           nn.MaxPool2d(2))
             for c_in, c_out in zip(widths[:-1], widths[1:])])
        self.head = nn.Linear(feature_dim, 10)

    def features(self, x):
        if x.shape[-1] != self.resolution:
            x = F.interpolate(x, size=(self.resolution, self.resolution),
                              mode='bilinear', antialias=True)
        for block in self.blocks:
            x = block(x)
        return x.mean(dim=(2, 3))

    def forward(self, x):
        return self.head(self.features(x))

#@save
def train_feature_cnn(cnn, X, y, num_epochs=15, max_lr=0.003,
                      batch_size=256, shift=0, seed=0):
    """Train on random horizontal flips, plus random shifts of up to `shift`
    pixels, with a one-cycle learning rate; end in evaluation mode."""
    gen = torch.Generator(X.device).manual_seed(seed)  # local random streams
    gen_shift = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(cnn.parameters())
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr, total_steps=num_epochs * (len(X) // batch_size),
        cycle_momentum=False)
    h, w = X.shape[2:]
    cnn.train()
    for epoch in range(num_epochs):
        order = torch.randperm(len(X), device=X.device, generator=gen)
        for i in range(0, len(order) - batch_size + 1, batch_size):
            Xb, yb = X[order[i:i + batch_size]], y[order[i:i + batch_size]]
            flip = torch.rand(len(Xb), 1, 1, 1, device=X.device,
                              generator=gen) < 0.5
            Xb = torch.where(flip, Xb.flip(-1), Xb)
            a, b = torch.randint(0, 2 * shift + 1, (2,),
                                 generator=gen_shift).tolist()
            Xb = F.pad(Xb, (shift,) * 4, mode='reflect')[..., a:a + h, b:b + w]
            loss = F.cross_entropy(cnn(Xb), yb)
            opt.zero_grad(), loss.backward(), opt.step(), sched.step()
    cnn.eval()
```

```{.python .input #utils-feature-networks-for-image-scores}
%%tab jax
#@save
def load_cifar10_arrays():
    """CIFAR-10 on the default device, pixel values scaled to [-1, 1].
    Returns train_X, train_y, test_X, test_y."""
    import pickle, warnings  # not in the d2l library preamble
    d2l.DATA_HUB['cifar10'] = (
        'https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz',
        '874905e36347c8536514d0a26261acf3bff89bc7')
    cifar_dir = d2l.download_extract('cifar10', 'cifar-10-batches-py')
    def load_batch(name):
        with open(f'{cifar_dir}/{name}', 'rb') as f, warnings.catch_warnings():
            warnings.simplefilter('ignore')   # legacy NumPy pickle format
            batch = pickle.load(f, encoding='bytes')
        X = batch[b'data'].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
        return (jnp.asarray(X, dtype=jnp.float32) / 127.5 - 1,
                jnp.asarray(batch[b'labels']))
    Xs, ys = zip(*[load_batch(f'data_batch_{i}') for i in range(1, 6)])
    test_X, test_y = load_batch('test_batch')
    return jnp.concatenate(Xs), jnp.concatenate(ys), test_X, test_y

#@save
class FeatureCNN(nnx.Module):
    """Three conv blocks, global average pooling, and a linear head. Inputs
    are first resized bilinearly to resolution x resolution."""
    def __init__(self, feature_dim=128, resolution=32, rngs=None):
        rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
        self.resolution = resolution
        widths = [3, 32, 64, feature_dim]
        # Weights and biases from U(+-1/sqrt(fan_in)); with Flax's default
        # initialization the same images score FDs about 15% lower
        self.convs = nnx.List(
            [d2l.Conv(c_in, c_out, (3, 3), padding='SAME', rngs=rngs)
             for c_in, c_out in zip(widths[:-1], widths[1:])])
        # Running averages decay 0.9; the variance is computed in two passes
        self.norms = nnx.List([nnx.BatchNorm(c, momentum=0.9,
                                             use_fast_variance=False,
                                             rngs=rngs)
                               for c in widths[1:]])
        self.head = d2l.Linear(feature_dim, 10, rngs=rngs)

    def features(self, x):
        if x.shape[1] != self.resolution:
            x = jax.image.resize(
                x, (x.shape[0], self.resolution, self.resolution, x.shape[3]),
                method='bilinear')
        for conv, norm in zip(self.convs, self.norms):
            x = nnx.max_pool(nnx.relu(norm(conv(x))),
                             window_shape=(2, 2), strides=(2, 2))
        return x.mean(axis=(1, 2))

    def __call__(self, x):
        return self.head(self.features(x))

#@save
def train_feature_cnn(cnn, X, y, num_epochs=15, max_lr=0.003,
                      batch_size=256, shift=0, seed=0):
    """Train on random horizontal flips, plus random shifts of up to `shift`
    pixels, with a one-cycle learning rate; end in evaluation mode."""
    schedule = optax.cosine_onecycle_schedule(
        num_epochs * (len(X) // batch_size), max_lr)
    opt = nnx.Optimizer(cnn, optax.adam(schedule), wrt=nnx.Param)
    h, w = X.shape[1:3]

    @nnx.jit
    def step(cnn, opt, Xb, yb, key):
        k1, k2 = jax.random.split(key)
        flip = jax.random.bernoulli(k1, 0.5, (len(Xb), 1, 1, 1))
        Xb = jnp.where(flip, Xb[:, :, ::-1], Xb)
        a, b = jax.random.randint(k2, (2,), 0, 2 * shift + 1)
        Xb = jnp.pad(Xb, ((0, 0), (shift, shift), (shift, shift), (0, 0)),
                     mode='reflect')
        Xb = jax.lax.dynamic_slice(Xb, (0, a, b, 0), (len(Xb), h, w, 3))
        def loss_fn(cnn):
            return optax.softmax_cross_entropy_with_integer_labels(
                cnn(Xb), yb).mean()
        opt.update(cnn, nnx.grad(loss_fn)(cnn))

    cnn.train()
    key = jax.random.key(seed)
    for epoch in range(num_epochs):
        key, kp = jax.random.split(key)
        order = jax.random.permutation(kp, len(X))
        for i in range(0, len(order) - batch_size + 1, batch_size):
            key, ka = jax.random.split(key)
            idx = order[i:i + batch_size]
            step(cnn, opt, X[idx], y[idx], ka)
    cnn.eval()
```

## 训练实用工具

以下遗留的辅助函数为向后兼容而保留：

```{.python .input #utils-utility-functions-and-classes-8}
%%tab mxnet
def load_array(data_arrays, batch_size, is_train=True):  #@save
    """Construct a Gluon data iterator."""
    dataset = gluon.data.ArrayDataset(*data_arrays)
    return gluon.data.DataLoader(dataset, batch_size, shuffle=is_train)

def sgd(params, lr, batch_size):  #@save
    """Minibatch stochastic gradient descent."""
    for param in params:
        param[:] = param - lr * param.grad / batch_size

def get_dataloader_workers():  #@save
    """Use 4 processes to read the data except for Windows."""
    return 0 if sys.platform.startswith('win') else 4

def load_data_fashion_mnist(batch_size, resize=None):  #@save
    """Download the Fashion-MNIST dataset and then load it into memory."""
    dataset = gluon.data.vision
    trans = [dataset.transforms.ToTensor()]
    if resize:
        trans.insert(0, dataset.transforms.Resize(resize))
    trans = dataset.transforms.Compose(trans)
    mnist_train = dataset.FashionMNIST(train=True).transform_first(trans)
    mnist_test = dataset.FashionMNIST(train=False).transform_first(trans)
    return (gluon.data.DataLoader(mnist_train, batch_size, shuffle=True,
                                  num_workers=get_dataloader_workers()),
            gluon.data.DataLoader(mnist_test, batch_size, shuffle=False,
                                  num_workers=get_dataloader_workers()))

def evaluate_accuracy_gpu(net, data_iter, device=None):  #@save
    """Compute the accuracy for a model on a dataset using a GPU."""
    if not device:  # Query the first device where the first parameter is on
        device = list(net.collect_params().values())[0].list_device()[0]
    # No. of correct predictions, no. of predictions
    metric = d2l.Accumulator(2)
    for X, y in data_iter:
        X, y = X.to_device(device), y.to_device(device)
        metric.add(d2l.accuracy(net(X), y), d2l.size(y))
    return metric[0] / metric[1]

#@save
def train_ch6(net, train_iter, test_iter, num_epochs, lr, device):
    """Train a model with a GPU (defined in Chapter 6)."""
    net.initialize(force_reinit=True, device=device, init=init.Xavier())
    loss = gluon.loss.SoftmaxCrossEntropyLoss()
    trainer = gluon.Trainer(net.collect_params(),
                            'sgd', {'learning_rate': lr})
    animator = d2l.Animator(xlabel='epoch', xlim=[1, num_epochs],
                            legend=['train loss', 'train acc', 'test acc'])
    timer, num_batches = d2l.Timer(), len(train_iter)
    for epoch in range(num_epochs):
        # Sum of training loss, sum of training accuracy, no. of examples
        metric = d2l.Accumulator(3)
        for i, (X, y) in enumerate(train_iter):
            timer.start()
            # Here is the major difference from `d2l.train_epoch_ch3`
            X, y = X.to_device(device), y.to_device(device)
            with autograd.record():
                y_hat = net(X)
                l = loss(y_hat, y)
            l.backward()
            trainer.step(X.shape[0])
            metric.add(l.sum(), d2l.accuracy(y_hat, y), X.shape[0])
            timer.stop()
            train_l = metric[0] / metric[2]
            train_acc = metric[1] / metric[2]
            if (i + 1) % (num_batches // 5) == 0 or i == num_batches - 1:
                animator.add(epoch + (i + 1) / num_batches,
                             (train_l, train_acc, None))
        test_acc = evaluate_accuracy_gpu(net, test_iter)
        animator.add(epoch + 1, (None, None, test_acc))
    print(f'loss {train_l:.3f}, train acc {train_acc:.3f}, '
          f'test acc {test_acc:.3f}')
    print(f'{metric[2] * num_epochs / timer.sum():.1f} examples/sec '
          f'on {str(device)}')
    
def grad_clipping(net, theta):  #@save
    """Clip the gradient."""
    if isinstance(net, gluon.Block):
        params = [p.data() for p in net.collect_params().values()]
    else:
        params = net.params
    norm = math.sqrt(sum((p.grad ** 2).sum() for p in params))
    if norm > theta:
        for param in params:
            param.grad[:] *= theta / norm
```

```{.python .input #utils-utility-functions-and-classes-8}
%%tab pytorch

def load_array(data_arrays, batch_size, is_train=True):  #@save
    """Construct a PyTorch data iterator."""
    dataset = torch.utils.data.TensorDataset(*data_arrays)
    return torch.utils.data.DataLoader(dataset, batch_size, shuffle=is_train)

def sgd(params, lr, batch_size): #@save
    """Minibatch stochastic gradient descent."""
    with torch.no_grad():
        for param in params:
            param -= lr * param.grad / batch_size
            param.grad.zero_()

def get_dataloader_workers():  #@save
    """Use 4 processes to read the data."""
    return 4

def load_data_fashion_mnist(batch_size, resize=None):  #@save
    """Download the Fashion-MNIST dataset and then load it into memory."""
    trans = [transforms.ToTensor()]
    if resize:
        trans.insert(0, transforms.Resize(resize))
    trans = transforms.Compose(trans)
    mnist_train = torchvision.datasets.FashionMNIST(
        root="../data", train=True, transform=trans, download=True)
    mnist_test = torchvision.datasets.FashionMNIST(
        root="../data", train=False, transform=trans, download=True)
    return (torch.utils.data.DataLoader(mnist_train, batch_size, shuffle=True,
                                        num_workers=get_dataloader_workers()),
            torch.utils.data.DataLoader(mnist_test, batch_size, shuffle=False,
                                        num_workers=get_dataloader_workers()))

def evaluate_accuracy_gpu(net, data_iter, device=None): #@save
    """Compute the accuracy for a model on a dataset using a GPU."""
    if isinstance(net, nn.Module):
        net.eval()  # Set the model to evaluation mode
        if not device:
            device = next(iter(net.parameters())).device
    # No. of correct predictions, no. of predictions
    metric = d2l.Accumulator(2)

    with torch.no_grad():
        for X, y in data_iter:
            if isinstance(X, list):
                # Required for BERT Fine-tuning (to be covered later)
                X = [x.to(device) for x in X]
            else:
                X = X.to(device)
            y = y.to(device)
            metric.add(d2l.accuracy(net(X), y), d2l.size(y))
    return metric[0] / metric[1]


#@save
def train_ch6(net, train_iter, test_iter, num_epochs, lr, device):
    """Train a model with a GPU (defined in Chapter 6)."""
    def init_weights(m):
        if type(m) == nn.Linear or type(m) == nn.Conv2d:
            nn.init.xavier_uniform_(m.weight)
    net.apply(init_weights)
    print('training on', device)
    net.to(device)
    optimizer = torch.optim.SGD(net.parameters(), lr=lr)
    loss = nn.CrossEntropyLoss()
    animator = d2l.Animator(xlabel='epoch', xlim=[1, num_epochs],
                            legend=['train loss', 'train acc', 'test acc'])
    timer, num_batches = d2l.Timer(), len(train_iter)
    for epoch in range(num_epochs):
        # Sum of training loss, sum of training accuracy, no. of examples
        metric = d2l.Accumulator(3)
        net.train()
        for i, (X, y) in enumerate(train_iter):
            timer.start()
            optimizer.zero_grad()
            X, y = X.to(device), y.to(device)
            y_hat = net(X)
            l = loss(y_hat, y)
            l.backward()
            optimizer.step()
            with torch.no_grad():
                metric.add(l * X.shape[0], d2l.accuracy(y_hat, y), X.shape[0])
            timer.stop()
            train_l = metric[0] / metric[2]
            train_acc = metric[1] / metric[2]
            if (i + 1) % (num_batches // 5) == 0 or i == num_batches - 1:
                animator.add(epoch + (i + 1) / num_batches,
                             (train_l, train_acc, None))
        test_acc = evaluate_accuracy_gpu(net, test_iter)
        animator.add(epoch + 1, (None, None, test_acc))
    print(f'loss {train_l:.3f}, train acc {train_acc:.3f}, '
          f'test acc {test_acc:.3f}')
    print(f'{metric[2] * num_epochs / timer.sum():.1f} examples/sec '
          f'on {str(device)}')
```

```{.python .input #utils-utility-functions-and-classes-8}
%%tab tensorflow

def load_array(data_arrays, batch_size, is_train=True):  #@save
    """Construct a TensorFlow data iterator."""
    dataset = tf.data.Dataset.from_tensor_slices(data_arrays)
    if is_train:
        dataset = dataset.shuffle(buffer_size=1000)
    dataset = dataset.batch(batch_size)
    return dataset


def sgd(params, grads, lr, batch_size):  #@save
    """Minibatch stochastic gradient descent."""
    for param, grad in zip(params, grads):
        param.assign_sub(lr * grad / batch_size)

def load_data_fashion_mnist(batch_size, resize=None):   #@save
    """Download the Fashion-MNIST dataset and then load it into memory."""
    mnist_train, mnist_test = tf.keras.datasets.fashion_mnist.load_data()
    # Divide all numbers by 255 so that all pixel values are between
    # 0 and 1, add a batch dimension at the last. And cast label to int32
    process = lambda X, y: (tf.expand_dims(X, axis=3) / 255,
                            tf.cast(y, dtype='int32'))
    resize_fn = lambda X, y: (
        tf.image.resize_with_pad(X, resize, resize) if resize else X, y)
    return (
        tf.data.Dataset.from_tensor_slices(process(*mnist_train)).batch(
            batch_size).shuffle(len(mnist_train[0])).map(resize_fn),
        tf.data.Dataset.from_tensor_slices(process(*mnist_test)).batch(
            batch_size).map(resize_fn))

class TrainCallback(tf.keras.callbacks.Callback):  #@save
    """A callback to visualize the training progress."""
    def __init__(self, net, train_iter, test_iter, num_epochs, device_name):
        self.timer = d2l.Timer()
        self.animator = d2l.Animator(
            xlabel='epoch', xlim=[1, num_epochs], legend=[
                'train loss', 'train acc', 'test acc'])
        self.net = net
        self.train_iter = train_iter
        self.test_iter = test_iter
        self.num_epochs = num_epochs
        self.device_name = device_name
    def on_epoch_begin(self, epoch, logs=None):
        self.timer.start()
    def on_epoch_end(self, epoch, logs):
        self.timer.stop()
        test_acc = self.net.evaluate(
            self.test_iter, verbose=0, return_dict=True)['accuracy']
        metrics = (logs['loss'], logs['accuracy'], test_acc)
        self.animator.add(epoch + 1, metrics)
        if epoch == self.num_epochs - 1:
            batch_size = next(iter(self.train_iter))[0].shape[0]
            num_examples = batch_size * tf.data.experimental.cardinality(
                self.train_iter).numpy()
            print(f'loss {metrics[0]:.3f}, train acc {metrics[1]:.3f}, '
                  f'test acc {metrics[2]:.3f}')
            print(f'{num_examples / self.timer.avg():.1f} examples/sec on '
                  f'{str(self.device_name)}')

#@save
def train_ch6(net_fn, train_iter, test_iter, num_epochs, lr, device):
    """Train a model with a GPU (defined in Chapter 6)."""
    device_name = device._device_name
    strategy = tf.distribute.OneDeviceStrategy(device_name)
    with strategy.scope():
        optimizer = tf.keras.optimizers.SGD(learning_rate=lr)
        loss = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
        net = net_fn()
        net.compile(optimizer=optimizer, loss=loss, metrics=['accuracy'])
    callback = TrainCallback(net, train_iter, test_iter, num_epochs,
                             device_name)
    net.fit(train_iter, epochs=num_epochs, verbose=0, callbacks=[callback])
    return net
```

```{.python .input #utils-utility-functions-and-classes-8}
%%tab jax

def linreg(X, w, b):  #@save
    """The linear regression model."""
    return d2l.matmul(X, w) + b

def squared_loss(y_hat, y):  #@save
    """Squared loss."""
    return (y_hat - d2l.reshape(y, y_hat.shape)) ** 2 / 2

class ArrayDataLoader(d2l.ArrayLoader):  #@save
    """`d2l.ArrayLoader` that yields JAX arrays and also accepts a dataset.

    Pass the arrays as positional arguments, or one dataset object with
    `__len__` and `__getitem__` whose items are tuples of fields. Like
    `d2l.ArrayLoader`, it keeps the last, partial minibatch unless
    `drop_last=True`."""
    def __init__(self, *args, batch_size=32, shuffle=False, drop_last=False):
        if len(args) == 1 and not hasattr(args[0], 'shape'):  # A dataset
            items = [args[0][i] for i in range(len(args[0]))]
            if isinstance(items[0], (tuple, list)):
                args = tuple(np.array([item[j] for item in items])
                             for j in range(len(items[0])))
            else:
                args = (np.array(items),)
        super().__init__(args, batch_size, shuffle=shuffle,
                         drop_last=drop_last)

    def __iter__(self):
        for batch in super().__iter__():
            yield tuple(jnp.asarray(a) for a in batch)

def load_array(data_arrays, batch_size, is_train=True):  #@save
    """Minibatches of JAX arrays, reshuffled each pass if is_train."""
    return d2l.ArrayDataLoader(*data_arrays, batch_size=batch_size,
                               shuffle=is_train)

class Animator:  #@save
    """For plotting data in animation."""
    def __init__(self, xlabel=None, ylabel=None, legend=None, xlim=None,
                 ylim=None, xscale='linear', yscale='linear',
                 fmts=('-', 'm--', 'g-.', 'r:'), nrows=1, ncols=1,
                 figsize=(3.5, 2.5)):
        if legend is None:
            legend = []
        d2l.use_svg_display()
        self.fig, self.axes = d2l.plt.subplots(nrows, ncols, figsize=figsize)
        if nrows * ncols == 1:
            self.axes = [self.axes, ]
        self.config_axes = lambda: d2l.set_axes(
            self.axes[0], xlabel, ylabel, xlim, ylim, xscale, yscale, legend)
        self.X, self.Y, self.fmts = None, None, fmts

    def add(self, x, y):
        if not hasattr(y, "__len__"):
            y = [y]
        n = len(y)
        if not hasattr(x, "__len__"):
            x = [x] * n
        if not self.X:
            self.X = [[] for _ in range(n)]
        if not self.Y:
            self.Y = [[] for _ in range(n)]
        for i, (a, b) in enumerate(zip(x, y)):
            if a is not None and b is not None:
                self.X[i].append(a)
                self.Y[i].append(b)
        self.axes[0].cla()
        for x, y, fmt in zip(self.X, self.Y, self.fmts):
            self.axes[0].plot(x, y, fmt)
        self.config_axes()
        display.display(self.fig)
        display.clear_output(wait=True)

class Accumulator:  #@save
    """For accumulating sums over `n` variables."""
    def __init__(self, n):
        self.data = [0.0] * n

    def add(self, *args):
        self.data = [a + float(b) for a, b in zip(self.data, args)]

    def reset(self):
        self.data = [0.0] * len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

def tokenize(lines, token='word'):  #@save
    """Split text lines into word or character tokens."""
    assert token in ('word', 'char'), 'Unknown token type: ' + token
    return [line.split() if token == 'word' else list(line) for line in lines]

def truncate_pad(line, num_steps, padding_token):  #@save
    """Truncate or pad sequences."""
    if len(line) > num_steps:
        return line[:num_steps]
    return line + [padding_token] * (num_steps - len(line))

def download_extract(name, folder=None):  #@save
    """Download and extract a zip/tar file."""
    fname = download(name)
    base_dir = os.path.dirname(fname)
    data_dir, ext = os.path.splitext(fname)
    target = os.path.join(base_dir, folder) if folder else data_dir
    marker = fname + '.extracted'
    if os.path.exists(marker):
        return target
    if ext == '.zip':
        fp = zipfile.ZipFile(fname, 'r')
    elif ext in ('.tar', '.gz'):
        fp = tarfile.open(fname, 'r')
    else:
        assert False, 'Only zip/tar files can be extracted.'
    fp.extractall(base_dir)
    open(marker, 'w').close()
    return target

def evaluate_loss(net, data_iter, loss):  #@save
    """Evaluate the loss of a model on the given dataset."""
    metric = d2l.Accumulator(2)
    for X, y in data_iter:
        out = net(X)
        y = d2l.reshape(y, out.shape)
        l = loss(out, y)
        metric.add(d2l.reduce_sum(l), d2l.size(l))
    return metric[0] / metric[1]
```

```{.python .input #utils-utility-functions-and-classes-9}
%%tab mxnet, tensorflow
def evaluate_accuracy(net, data_iter):  #@save
    """Compute the accuracy for a model on a dataset."""
    metric = Accumulator(2)  # No. of correct predictions, no. of predictions
    for X, y in data_iter:
        metric.add(accuracy(net(X), y), d2l.size(y))
    return metric[0] / metric[1]
```

```{.python .input #utils-utility-functions-and-classes-10}
def show_images(imgs, num_rows, num_cols, titles=None, scale=1.5,  #@save
                cmap=None, vmin=None, vmax=None):
    """Plot a list of images (cmap colors single-channel images, on the
    color scale from vmin to vmax if given)."""
    figsize = (num_cols * scale, num_rows * scale)
    _, axes = d2l.plt.subplots(num_rows, num_cols, figsize=figsize)
    axes = axes.flatten()
    for i, (ax, img) in enumerate(zip(axes, imgs)):
        try:
            img = d2l.numpy(img)
        except:
            pass
        ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.axes.get_xaxis().set_visible(False)
        ax.axes.get_yaxis().set_visible(False)
        if titles:
            ax.set_title(titles[i])
    return axes
```

`show_heatmaps` 将矩阵画成彩色单元格的网格，每个矩阵一个面板。其参数
形状为（面板行数，面板列数，高，宽）。默认所有面板共享一个色标和一个
颜色条；`cbar='each'` 给每个面板单独的色标与颜色条，`cbar=False` 则不画。
刻度标记整数行列，`xticklabels` 与 `yticklabels` 为其命名，例如用词元
命名。它展示 :numref:`sec_softmax_scratch` 的混淆矩阵和
:numref:`chap_attention` 的注意力权重。

```{.python .input #utils-training-utilities-1}
def show_heatmaps(matrices, xlabel, ylabel, titles=None,  #@save
                  figsize=(2.5, 2.5), cmap='Reds', cbar=True,
                  xticklabels=None, yticklabels=None):
    """Show heatmaps of matrices; cbar is True (shared), 'each' or False."""
    d2l.use_svg_display()
    matrices = d2l.numpy(matrices)
    num_rows, num_cols, height, width = matrices.shape
    fig, axes = d2l.plt.subplots(num_rows, num_cols, figsize=figsize,
                                 sharex=True, sharey=True, squeeze=False)
    # All panels share one color scale (one norm) unless each gets its own
    lims = {} if cbar == 'each' else dict(norm=d2l.plt.Normalize(
        matrices.min(), matrices.max()))
    for i, (row_axes, row_matrices) in enumerate(zip(axes, matrices)):
        for j, (ax, matrix) in enumerate(zip(row_axes, row_matrices)):
            pcm = ax.imshow(matrix, cmap=cmap, **lims)
            if cbar == 'each':
                fig.colorbar(pcm, ax=ax, shrink=0.6)
            if i == num_rows - 1:
                ax.set_xlabel(xlabel)
            if j == 0:
                ax.set_ylabel(ylabel)
            if titles:
                ax.set_title(titles[j])
    # Shared axes: setting the ticks of one panel sets them for all
    for axis, n, labels in ((ax.xaxis, width, xticklabels),
                            (ax.yaxis, height, yticklabels)):
        if labels is None:
            axis.set_major_locator(d2l.plt.MaxNLocator(
                'auto', integer=True, steps=[1, 2, 2.5, 5, 10]))
        else:  # Named ticks; names along the x-axis read vertically
            axis.set_ticks(range(n), labels,
                           rotation=90 if axis is ax.xaxis else 0)
    if cbar is True:
        fig.colorbar(pcm, ax=axes, shrink=0.6);
```

```{.python .input #utils-utility-functions-and-classes-11}
%%tab pytorch, mxnet, tensorflow

def linreg(X, w, b):  #@save
    """The linear regression model."""
    return d2l.matmul(X, w) + b

def squared_loss(y_hat, y):  #@save
    """Squared loss."""
    return (y_hat - d2l.reshape(y, y_hat.shape)) ** 2 / 2

def get_fashion_mnist_labels(labels):  #@save
    """Return text labels for the Fashion-MNIST dataset."""
    text_labels = ['t-shirt', 'trouser', 'pullover', 'dress', 'coat',
                   'sandal', 'shirt', 'sneaker', 'bag', 'ankle boot']
    return [text_labels[int(i)] for i in labels]

#@tab pytorch, mxnet, tensorflow
class Animator:  #@save
    """For plotting data in animation."""
    def __init__(self, xlabel=None, ylabel=None, legend=None, xlim=None,
                 ylim=None, xscale='linear', yscale='linear',
                 fmts=('-', 'm--', 'g-.', 'r:'), nrows=1, ncols=1,
                 figsize=(3.5, 2.5)):
        # Incrementally plot multiple lines
        if legend is None:
            legend = []
        d2l.use_svg_display()
        self.fig, self.axes = d2l.plt.subplots(nrows, ncols, figsize=figsize)
        if nrows * ncols == 1:
            self.axes = [self.axes, ]
        # Use a lambda function to capture arguments
        self.config_axes = lambda: d2l.set_axes(
            self.axes[0], xlabel, ylabel, xlim, ylim, xscale, yscale, legend)
        self.X, self.Y, self.fmts = None, None, fmts

    def add(self, x, y):
        # Add multiple data points into the figure
        if not hasattr(y, "__len__"):
            y = [y]
        n = len(y)
        if not hasattr(x, "__len__"):
            x = [x] * n
        if not self.X:
            self.X = [[] for _ in range(n)]
        if not self.Y:
            self.Y = [[] for _ in range(n)]
        for i, (a, b) in enumerate(zip(x, y)):
            if a is not None and b is not None:
                self.X[i].append(a)
                self.Y[i].append(b)
        self.axes[0].cla()
        for x, y, fmt in zip(self.X, self.Y, self.fmts):
            self.axes[0].plot(x, y, fmt)
        self.config_axes()
        display.display(self.fig)
        display.clear_output(wait=True)

#@tab pytorch, mxnet, tensorflow
class Accumulator:  #@save
    """For accumulating sums over `n` variables."""
    def __init__(self, n):
        self.data = [0.0] * n

    def add(self, *args):
        self.data = [a + float(b) for a, b in zip(self.data, args)]

    def reset(self):
        self.data = [0.0] * len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


#@tab pytorch, mxnet, tensorflow
def accuracy(y_hat, y):  #@save
    """Compute the number of correct predictions."""
    if len(y_hat.shape) > 1 and y_hat.shape[1] > 1:
        y_hat = d2l.argmax(y_hat, axis=1)
    elif (len(y_hat.shape) > 1 and y_hat.shape[-1] == 1) or y_hat.dtype != y.dtype:
        # Binary classification with float scores (logits or probabilities):
        # threshold at 0 (logits) to get class labels, then reshape to match y.
        y_hat = d2l.astype(y_hat > 0, y.dtype).reshape(y.shape)
    cmp = d2l.astype(y_hat, y.dtype) == y
    return float(d2l.reduce_sum(d2l.astype(cmp, y.dtype)))
```

```{.python .input #utils-utility-functions-and-classes-12}

import os
import requests
import zipfile
import tarfile
import hashlib

def download(url, folder='../data', sha1_hash=None):  #@save
    """Download a file to folder and return the local filepath."""
    if not url.startswith('http'):
        # For back compatibility
        url, sha1_hash = DATA_HUB[url]
    os.makedirs(folder, exist_ok=True)
    fname = os.path.join(folder, url.split('/')[-1])
    # Check if hit cache
    if os.path.exists(fname) and sha1_hash:
        sha1 = hashlib.sha1()
        with open(fname, 'rb') as f:
            while True:
                data = f.read(1048576)
                if not data:
                    break
                sha1.update(data)
        if sha1.hexdigest() == sha1_hash:
            return fname
    # Download
    import tempfile
    print(f'Downloading {fname} from {url}...')
    r = requests.get(url, stream=True, verify=True)
    fd, tmp = tempfile.mkstemp(dir=folder)
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(r.content)
        os.replace(tmp, fname)
    except BaseException:
        os.unlink(tmp)
        raise
    return fname

def extract(filename, folder=None):  #@save
    """Extract a zip/tar file into folder."""
    import tempfile, shutil
    base_dir = os.path.dirname(filename)
    _, ext = os.path.splitext(filename)
    assert ext in ('.zip', '.tar', '.gz'), 'Only support zip/tar files.'
    opener = zipfile.ZipFile if ext == '.zip' else tarfile.open
    if folder is None:
        folder = base_dir
    tmp = tempfile.mkdtemp(dir=folder)
    try:
        with opener(filename, 'r') as fp:
            fp.extractall(tmp)
        for name in os.listdir(tmp):
            src = os.path.join(tmp, name)
            dst = os.path.join(folder, name)
            if os.path.isdir(dst):
                shutil.rmtree(dst)
            os.rename(src, dst)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
```

```{.python .input #utils-utility-functions-and-classes-13}
%%tab pytorch, mxnet, tensorflow

def download_extract(name, folder=None):  #@save
    """Download and extract a zip/tar file."""
    fname = download(name)
    base_dir = os.path.dirname(fname)
    data_dir, ext = os.path.splitext(fname)
    target = os.path.join(base_dir, folder) if folder else data_dir
    # Skip re-extraction if a completion marker exists (extracting many small
    # files is slow and unnecessary when the archive is already unpacked).
    marker = fname + '.extracted'
    if os.path.exists(marker):
        return target
    if ext == '.zip':
        fp = zipfile.ZipFile(fname, 'r')
    elif ext in ('.tar', '.gz'):
        fp = tarfile.open(fname, 'r')
    else:
        assert False, 'Only zip/tar files can be extracted.'
    fp.extractall(base_dir)
    open(marker, 'w').close()
    return target


def tokenize(lines, token='word'):  #@save
    """Split text lines into word or character tokens."""
    assert token in ('word', 'char'), 'Unknown token type: ' + token
    return [line.split() if token == 'word' else list(line) for line in lines]

```

```{.python .input #utils-utility-functions-and-classes-14}
%%tab pytorch

def evaluate_loss(net, data_iter, loss):  #@save
    """Evaluate the loss of a model on the given dataset."""
    metric = d2l.Accumulator(2)  # Sum of losses, no. of examples
    for X, y in data_iter:
        out = net(X)
        y = d2l.reshape(y, out.shape)
        l = loss(out, y)
        metric.add(d2l.reduce_sum(l), d2l.size(l))
    return metric[0] / metric[1]
```

```{.python .input #utils-utility-functions-and-classes-14}
%%tab mxnet, tensorflow
def evaluate_loss(net, data_iter, loss):  #@save
    """Evaluate the loss of a model on the given dataset."""
    metric = d2l.Accumulator(2)  # Sum of losses, no. of examples
    for X, y in data_iter:
        l = loss(net(X), y)
        metric.add(d2l.reduce_sum(l), d2l.size(l))
    return metric[0] / metric[1]
```

```{.python .input #utils-utility-functions-and-classes-15}
%%tab pytorch
def grad_clipping(net, theta):  #@save
    """Clip the gradient."""
    if isinstance(net, nn.Module):
        params = [p for p in net.parameters() if p.requires_grad]
    else:
        params = net.params
    norm = torch.sqrt(sum(torch.sum((p.grad ** 2)) for p in params))
    if norm > theta:
        for param in params:
            param.grad[:] *= theta / norm
```

```{.python .input #utils-utility-functions-and-classes-15}
%%tab tensorflow
def grad_clipping(grads, theta):  #@save
    """Clip the gradient."""
    theta = tf.constant(theta, dtype=tf.float32)
    new_grad = []
    for grad in grads:
        if isinstance(grad, tf.IndexedSlices):
            new_grad.append(tf.convert_to_tensor(grad))
        else:
            new_grad.append(grad)
    norm = tf.math.sqrt(sum((tf.reduce_sum(grad ** 2)).numpy()
                        for grad in new_grad))
    norm = tf.cast(norm, tf.float32)
    if tf.greater(norm, theta):
        for i, grad in enumerate(new_grad):
            new_grad[i] = grad * theta / norm
    else:
        new_grad = new_grad
    return new_grad
```

## 序列与注意力实用工具

```{.python .input #utils-utility-functions-and-classes-16}
%%tab pytorch, mxnet, tensorflow
#@save
d2l.DATA_HUB['fra-eng'] = (d2l.DATA_URL + 'fra-eng.zip',
                           '94646ad1522d915e7b0f9296181140edcf86a4f5')

#@save
def read_data_nmt():
    """Load the English-French dataset."""
    data_dir = d2l.download_extract('fra-eng')
    with open(os.path.join(data_dir, 'fra.txt'), 'r', encoding='utf-8') as f:
        return f.read()

#@save
def preprocess_nmt(text):
    """Preprocess the English-French dataset."""
    def no_space(char, prev_char):
        return char in set(',.!?') and prev_char != ' '

    # Replace non-breaking space with space, and convert uppercase letters to
    # lowercase ones
    text = text.replace('\u202f', ' ').replace('\xa0', ' ').lower()
    # Insert space between words and punctuation marks
    out = [' ' + char if i > 0 and no_space(char, text[i - 1]) else char
           for i, char in enumerate(text)]
    return ''.join(out)

#@save
def tokenize_nmt(text, num_examples=None):
    """Tokenize the English-French dataset."""
    source, target = [], []
    for i, line in enumerate(text.split('\n')):
        if num_examples and i > num_examples:
            break
        parts = line.split('\t')
        if len(parts) == 2:
            source.append(parts[0].split(' '))
            target.append(parts[1].split(' '))
    return source, target

    
#@save
def truncate_pad(line, num_steps, padding_token):
    """Truncate or pad sequences."""
    if len(line) > num_steps:
        return line[:num_steps]  # Truncate
    return line + [padding_token] * (num_steps - len(line))  # Pad


#@save
def build_array_nmt(lines, vocab, num_steps):
    """Transform text sequences of machine translation into minibatches."""
    lines = [vocab[l] for l in lines]
    lines = [l + [vocab['<eos>']] for l in lines]
    array = d2l.tensor([truncate_pad(
        l, num_steps, vocab['<pad>']) for l in lines])
    valid_len = d2l.reduce_sum(
        d2l.astype(array != vocab['<pad>'], d2l.int32), 1)
    return array, valid_len


#@save
def load_data_nmt(batch_size, num_steps, num_examples=600):
    """Return the iterator and the vocabularies of the translation dataset."""
    text = preprocess_nmt(read_data_nmt())
    source, target = tokenize_nmt(text, num_examples)
    src_vocab = d2l.Vocab(source, min_freq=2,
                          reserved_tokens=['<pad>', '<bos>', '<eos>'])
    tgt_vocab = d2l.Vocab(target, min_freq=2,
                          reserved_tokens=['<pad>', '<bos>', '<eos>'])
    src_array, src_valid_len = build_array_nmt(source, src_vocab, num_steps)
    tgt_array, tgt_valid_len = build_array_nmt(target, tgt_vocab, num_steps)
    data_arrays = (src_array, src_valid_len, tgt_array, tgt_valid_len)
    data_iter = d2l.load_array(data_arrays, batch_size)
    return data_iter, src_vocab, tgt_vocab
```

```{.python .input #utils-utility-functions-and-classes-17}
%%tab mxnet
    
#@save
class MaskedSoftmaxCELoss(gluon.loss.SoftmaxCELoss):
    """The softmax cross-entropy loss with masks."""
    # `pred` shape: (`batch_size`, `num_steps`, `vocab_size`)
    # `label` shape: (`batch_size`, `num_steps`)
    # `valid_len` shape: (`batch_size`,)
    def forward(self, pred, label, valid_len):
        # `weights` shape: (`batch_size`, `num_steps`, 1)
        weights = mnp.expand_dims(mnp.ones_like(label), axis=-1)
        weights = npx.sequence_mask(weights, valid_len, True, axis=1)
        return super(MaskedSoftmaxCELoss, self).forward(pred, label, weights)

#@save
def train_seq2seq(net, data_iter, lr, num_epochs, tgt_vocab, device):
    """Train a model for sequence to sequence."""
    net.initialize(init.Xavier(), force_reinit=True, device=device)
    trainer = gluon.Trainer(net.collect_params(), 'adam',
                            {'learning_rate': lr})
    loss = MaskedSoftmaxCELoss()
    animator = d2l.Animator(xlabel='epoch', ylabel='loss',
                            xlim=[10, num_epochs])
    for epoch in range(num_epochs):
        timer = d2l.Timer()
        metric = d2l.Accumulator(2)  # Sum of training loss, no. of tokens
        for batch in data_iter:
            X, X_valid_len, Y, Y_valid_len = [
                x.to_device(device) for x in batch]
            bos = mnp.array([tgt_vocab['<bos>']] * Y.shape[0],
                            device=device).reshape(-1, 1)
            dec_input = d2l.concat([bos, Y[:, :-1]], 1)  # Teacher forcing
            with autograd.record():
                Y_hat, _ = net(X, dec_input, X_valid_len)
                l = loss(Y_hat, Y, Y_valid_len)
            l.backward()
            d2l.grad_clipping(net, 1)
            num_tokens = Y_valid_len.sum()
            trainer.step(num_tokens)
            metric.add(l.sum(), num_tokens)
        if (epoch + 1) % 10 == 0:
            animator.add(epoch + 1, (metric[0] / metric[1],))
    print(f'loss {metric[0] / metric[1]:.3f}, {metric[1] / timer.stop():.1f} '
          f'tokens/sec on {str(device)}')

#@save
def predict_seq2seq(net, src_sentence, src_vocab, tgt_vocab, num_steps,
                    device, save_attention_weights=False):
    """Predict for sequence to sequence."""
    src_tokens = src_vocab[src_sentence.lower().split(' ')] + [
        src_vocab['<eos>']]
    enc_valid_len = mnp.array([len(src_tokens)], device=device)
    src_tokens = d2l.truncate_pad(src_tokens, num_steps, src_vocab['<pad>'])
    # Add the batch axis
    enc_X = mnp.expand_dims(mnp.array(src_tokens, device=device), axis=0)
    enc_outputs = net.encoder(enc_X, enc_valid_len)
    dec_state = net.decoder.init_state(enc_outputs, enc_valid_len)
    # Add the batch axis
    dec_X = mnp.expand_dims(
        mnp.array([tgt_vocab['<bos>']], device=device), axis=0)
    output_seq, attention_weight_seq = [], []
    for _ in range(num_steps):
        Y, dec_state = net.decoder(dec_X, dec_state)
        # We use the token with the highest prediction likelihood as input
        # of the decoder at the next time step
        dec_X = Y.argmax(axis=2)
        pred = dec_X.squeeze(axis=0).astype('int32').item()
        # Save attention weights (to be covered later)
        if save_attention_weights:
            attention_weight_seq.append(net.decoder.attention_weights)
        # Once the end-of-sequence token is predicted, the generation of the
        # output sequence is complete
        if pred == tgt_vocab['<eos>']:
            break
        output_seq.append(pred)
    return ' '.join(tgt_vocab.to_tokens(output_seq)), attention_weight_seq
```

```{.python .input #utils-utility-functions-and-classes-17}
%%tab pytorch
#@save
def sequence_mask(X, valid_len, value=0):
    """Mask irrelevant entries in sequences."""
    maxlen = X.size(1)
    mask = torch.arange((maxlen), dtype=torch.float32,
                        device=X.device)[None, :] < valid_len[:, None]
    X[~mask] = value
    return X

    
#@save
class MaskedSoftmaxCELoss(nn.CrossEntropyLoss):
    """The softmax cross-entropy loss with masks."""
    # `pred` shape: (`batch_size`, `num_steps`, `vocab_size`)
    # `label` shape: (`batch_size`, `num_steps`)
    # `valid_len` shape: (`batch_size`,)
    def __init__(self):
        super().__init__(reduction='none')

    def forward(self, pred, label, valid_len):
        weights = torch.ones_like(label)
        weights = sequence_mask(weights, valid_len)
        unweighted_loss = super().forward(pred.permute(0, 2, 1), label)
        weighted_loss = (unweighted_loss * weights).mean(dim=1)
        return weighted_loss
    
#@save
def train_seq2seq(net, data_iter, lr, num_epochs, tgt_vocab, device):
    """Train a model for sequence to sequence."""
    def xavier_init_weights(m):
        if type(m) == nn.Linear:
            nn.init.xavier_uniform_(m.weight)
        if type(m) == nn.GRU:
            for param in m._flat_weights_names:
                if "weight" in param:
                    nn.init.xavier_uniform_(m._parameters[param])
    net.apply(xavier_init_weights)
    net.to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    loss = MaskedSoftmaxCELoss()
    net.train()
    animator = d2l.Animator(xlabel='epoch', ylabel='loss',
                            xlim=[10, num_epochs])
    for epoch in range(num_epochs):
        timer = d2l.Timer()
        metric = d2l.Accumulator(2)  # Sum of training loss, no. of tokens
        for batch in data_iter:
            optimizer.zero_grad()
            X, X_valid_len, Y, Y_valid_len = [x.to(device) for x in batch]
            bos = torch.tensor([tgt_vocab['<bos>']] * Y.shape[0],
                               device=device).reshape(-1, 1)
            dec_input = d2l.concat([bos, Y[:, :-1]], 1)  # Teacher forcing
            Y_hat, _ = net(X, dec_input, X_valid_len)
            l = loss(Y_hat, Y, Y_valid_len)
            l.sum().backward()  # Make the loss scalar for `backward`
            d2l.grad_clipping(net, 1)
            num_tokens = Y_valid_len.sum()
            optimizer.step()
            with torch.no_grad():
                metric.add(l.sum(), num_tokens)
        if (epoch + 1) % 10 == 0:
            animator.add(epoch + 1, (metric[0] / metric[1],))
    print(f'loss {metric[0] / metric[1]:.3f}, {metric[1] / timer.stop():.1f} '
          f'tokens/sec on {str(device)}')
    

#@save
def predict_seq2seq(net, src_sentence, src_vocab, tgt_vocab, num_steps,
                    device, save_attention_weights=False):
    """Predict for sequence to sequence."""
    # Set `net` to eval mode for inference
    net.eval()
    src_tokens = src_vocab[src_sentence.lower().split(' ')] + [
        src_vocab['<eos>']]
    enc_valid_len = torch.tensor([len(src_tokens)], device=device)
    src_tokens = d2l.truncate_pad(src_tokens, num_steps, src_vocab['<pad>'])
    # Add the batch axis
    enc_X = torch.unsqueeze(
        torch.tensor(src_tokens, dtype=torch.long, device=device), dim=0)
    enc_outputs = net.encoder(enc_X, enc_valid_len)
    dec_state = net.decoder.init_state(enc_outputs, enc_valid_len)
    # Add the batch axis
    dec_X = torch.unsqueeze(torch.tensor(
        [tgt_vocab['<bos>']], dtype=torch.long, device=device), dim=0)
    output_seq, attention_weight_seq = [], []
    for _ in range(num_steps):
        Y, dec_state = net.decoder(dec_X, dec_state)
        # We use the token with the highest prediction likelihood as input
        # of the decoder at the next time step
        dec_X = Y.argmax(dim=2)
        pred = dec_X.squeeze(dim=0).type(torch.int32).item()
        # Save attention weights (to be covered later)
        if save_attention_weights:
            attention_weight_seq.append(net.decoder.attention_weights)
        # Once the end-of-sequence token is predicted, the generation of the
        # output sequence is complete
        if pred == tgt_vocab['<eos>']:
            break
        output_seq.append(pred)
    return ' '.join(tgt_vocab.to_tokens(output_seq)), attention_weight_seq
```

```{.python .input #utils-utility-functions-and-classes-17}
%%tab tensorflow
#@save
def sequence_mask(X, valid_len, value=0):
    """Mask irrelevant entries in sequences."""
    maxlen = X.shape[1]
    mask = tf.range(start=0, limit=maxlen, dtype=tf.float32)[
        None, :] < tf.cast(valid_len[:, None], dtype=tf.float32)
    
    if len(X.shape) == 3:
        return tf.where(tf.expand_dims(mask, axis=-1), X, value)
    else:
        return tf.where(mask, X, value)

    
#@save
class MaskedSoftmaxCELoss(tf.keras.losses.Loss):
    """The softmax cross-entropy loss with masks."""
    def __init__(self, valid_len):
        super().__init__(reduction='none')
        self.valid_len = valid_len
    
    # `pred` shape: (`batch_size`, `num_steps`, `vocab_size`)
    # `label` shape: (`batch_size`, `num_steps`)
    # `valid_len` shape: (`batch_size`,)
    def call(self, label, pred):
        weights = tf.ones_like(label, dtype=tf.float32)
        weights = sequence_mask(weights, self.valid_len)
        label_one_hot = tf.one_hot(label, depth=pred.shape[-1])
        unweighted_loss = tf.keras.losses.CategoricalCrossentropy(
            from_logits=True, reduction='none')(label_one_hot, pred)
        weighted_loss = tf.reduce_mean((unweighted_loss*weights), axis=1)
        return weighted_loss
    
#@save
def train_seq2seq(net, data_iter, lr, num_epochs, tgt_vocab, device):
    """Train a model for sequence to sequence."""
    optimizer = tf.keras.optimizers.Adam(learning_rate=lr)
    animator = d2l.Animator(xlabel="epoch", ylabel="loss",
                            xlim=[10, num_epochs])
    for epoch in range(num_epochs):
        timer = d2l.Timer()
        metric = d2l.Accumulator(2)  # Sum of training loss, no. of tokens
        for batch in data_iter:
            X, X_valid_len, Y, Y_valid_len = [x for x in batch]
            bos = tf.reshape(tf.constant([tgt_vocab['<bos>']] * Y.shape[0]),
                             shape=(-1, 1))
            dec_input = tf.concat([bos, Y[:, :-1]], 1)  # Teacher forcing
            with tf.GradientTape() as tape:
                Y_hat, _ = net(X, dec_input, X_valid_len, training=True)
                l = MaskedSoftmaxCELoss(Y_valid_len)(Y, Y_hat)
            gradients = tape.gradient(l, net.trainable_variables)
            gradients = d2l.grad_clipping(gradients, 1)
            optimizer.apply_gradients(zip(gradients, net.trainable_variables))
            num_tokens = tf.reduce_sum(Y_valid_len).numpy()
            metric.add(tf.reduce_sum(l), num_tokens)
        if (epoch + 1) % 10 == 0:
            animator.add(epoch + 1, (metric[0] / metric[1],))
    print(f'loss {metric[0] / metric[1]:.3f}, {metric[1] / timer.stop():.1f} '
          f'tokens/sec on {str(device._device_name)}')
    
#@save
def predict_seq2seq(net, src_sentence, src_vocab, tgt_vocab, num_steps,
                    save_attention_weights=False):
    """Predict for sequence to sequence."""
    src_tokens = src_vocab[src_sentence.lower().split(' ')] + [
        src_vocab['<eos>']]
    enc_valid_len = tf.constant([len(src_tokens)])
    src_tokens = d2l.truncate_pad(src_tokens, num_steps, src_vocab['<pad>'])
    # Add the batch axis
    enc_X = tf.expand_dims(src_tokens, axis=0)
    enc_outputs = net.encoder(enc_X, enc_valid_len, training=False)
    dec_state = net.decoder.init_state(enc_outputs, enc_valid_len)
    # Add the batch axis
    dec_X = tf.expand_dims(tf.constant([tgt_vocab['<bos>']]), axis=0)
    output_seq, attention_weight_seq = [], []
    for _ in range(num_steps):
        Y, dec_state = net.decoder(dec_X, dec_state, training=False)
        # We use the token with the highest prediction likelihood as input
        # of the decoder at the next time step
        dec_X = tf.argmax(Y, axis=2)
        pred = tf.squeeze(dec_X, axis=0)
        # Save attention weights
        if save_attention_weights:
            attention_weight_seq.append(net.decoder.attention_weights)
        # Once the end-of-sequence token is predicted, the generation of the
        # output sequence is complete
        if pred == tgt_vocab['<eos>']:
            break
        output_seq.append(pred.numpy())
    return ' '.join(tgt_vocab.to_tokens(tf.reshape(output_seq, shape = -1).numpy().tolist())), attention_weight_seq
```

### 小词表的嵌入梯度
:label:`subsec_utils_embed`

:begin_tab:`jax`
嵌入查表的梯度会把每个位置上的梯度加到该位置词元所对应的那一行上，XLA
用原子操作执行这些加法。在一个文本 minibatch 中，成千上万个位置持有相同的
少数高频词元，例如空格和 `e` 的字节。它们对同一行的加法彼此等待，在 GPU
上这一求和可能比随机词元慢几十倍。对于最多 1,024 个词元的词表，`Embed`
把同样的求和计算为词元 one-hot 行与梯度的矩阵乘积。除此之外它就是一个
`nnx.Embed`，本书的 JAX 模型用它作为词元表。
:end_tab:

```{.python .input #utils-embedding-gradients-for-small-vocabularies}
%%tab jax
@jax.custom_vjp  #@save
def embedding_rows(table, X):
    """The rows X of table."""
    return table[X]

def _embedding_rows_fwd(table, X):  #@save
    return table[X], (table, X)

def _embedding_rows_bwd(residuals, grad):  #@save
    """Gradient of the table: the one-hot rows of X times the gradients."""
    table, X = residuals
    one_hot = jax.nn.one_hot(X, len(table), dtype=grad.dtype)
    return jnp.einsum('...v,...d->vd', one_hot, grad,
                      precision='highest').astype(table.dtype), None

#@save
embedding_rows.defvjp(_embedding_rows_fwd, _embedding_rows_bwd)

class Embed(nnx.Embed):  #@save
    """nnx.Embed whose gradient is a matrix product for small vocabularies."""
    def __call__(self, X):
        table = self.embedding[...]
        if len(table) > 1024:  # A one-hot row would cost too much
            return super().__call__(X)
        return embedding_rows(table, X).astype(self.dtype or table.dtype)
```

## 关于框架覆盖范围的说明

本节中的遗留辅助函数（`train_ch6`、`train_seq2seq`、`predict_seq2seq`、
`MaskedSoftmaxCELoss`）为与原始 D2L 实现保持一致而保留——它们早于本版本
引入的统一 `d2l.Trainer` 类。这些函数不提供给 JAX。如果你在读 JAX 标签，
相应章节全程使用 `d2l.Trainer.fit(model, data)`；对应的逐批次逻辑实现于
`Trainer.fit_epoch` 及随之定义的 `@d2l.add_to_class` 扩展中。
`evaluate_accuracy` 在四个框架中都有：PyTorch 和 JAX 在
:numref:`sec_test_models` 中定义 `evaluate_accuracy(model, batches)`，而
MXNet 与 TensorFlow 标签保留上文的遗留
`evaluate_accuracy(net, data_iter)`。

[讨论](https://d2l.discourse.group/t/36849)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §39.9]{.kicker}

实用函数与类：`d2l` 包的内部管线<br>**HyperParameters · plot 与 ProgressBoard · 不确定度带 · RL 多种子聚合与 JAX JIT 分桶 · FeatureCNN · custom_vjp Embed**
:::
:::

::: {.slide title="d2l 库为何存在以及如何构建"}
[Motivation]{.kicker}

::: {.cols .vc}
::: {.col}
- **零隐藏魔法：**`d2l` 中的每个辅助函数（`plot`、`ProgressBoard`、`Trainer`、`FeatureCNN`、`Embed`）都定义在标有 `#@save` 的可执行 notebook 单元格中。
- **自动提取（`make lib`）：**直接从章节源文件生成 `d2l/torch.py`、`d2l/jax.py`、`d2l/tensorflow.py` 和 `d2l/mxnet.py`。
- **现役与遗留辅助函数：**§{sec_utils} 一方面容纳核心的 PyTorch/JAX 绘图、RL 与视觉实用工具，另一方面保留遗留的 MXNet/TF 训练循环（`train_ch6`）。
:::

::: {.col .fig .big}
@fig:ch39-tools-d2l-lib-extraction
:::
:::
:::

::: {.slide title="自动的构造器内省：HyperParameters"}
[Base Class Mechanics]{.kicker}

每个 `d2l.Module`、`d2l.DataModule` 和 `d2l.Trainer` 都继承自 `d2l.HyperParameters`，使子类无需重复 `self.x = x` 样板代码即可绑定构造函数参数：

::: {.cols .vc}
::: {.col}
- **栈帧检查（`inspect.currentframe().f_back`）：**
  - 通过 `inspect.getargvalues(frame)` 读取调用方 `__init__` 的局部变量字典。
  - 过滤掉 `'self'`、以 `'_'` 开头的私有名，以及 `ignore` 中列出的任何名字。
  - 将干净的字典存入 `self.hparams`，并通过 `setattr(self, k, v)` 将每个键绑定为实例属性。
:::

::: {.col .fig}
@utils-utility-functions-and-classes-2
:::
:::
:::

::: {.slide title="出版级绘图：d2l.plot 与对数轴刻度格式"}
[Visualization Primitives]{.kicker}

::: {.cols .vc}
::: {.col}
- **灵活的曲线规整（`d2l.plot`）：**将共享的 `X` 广播到多条 `Y` 曲线，`Y is None` 时推断索引型 x 轴，并在曲线超过 5 条时把 4 种默认线型自动扩展到 `C0`–`C9`。
- **窄范围对数刻度（`set_log_ticks`）：**当 $\text{hi} < 100 \cdot \text{lo}$ 时把主刻度放在**每个十进位内的 $1, 2, 5$**，使窄对数轴不至于只剩一个刻度标签。
:::

::: {.col .fig .big}
@fig:ch39-tools-plot-log-ticks
:::
:::
:::

::: {.slide title="实时流式曲线：ProgressBoard.show 与 _plot"}
[Training Telemetry]{.kicker}

::: {.cols .vc}
::: {.col}
- **双轴损失与精度（`_plot`）：**将损失画在左轴（`ax`），将以 `'acc'` 结尾的序列画在次右轴（`ax.twinx()`）上，并在顶部共享一个图例。
- **单点标记与构建门控（`show`）：**对单点或 `val_*` 序列绘制 `marker='o'`；当 `D2L_NB_CAPTURE=1` 时跳过中间重绘，使图书构建只保存最后一帧。
:::

::: {.col .fig .big}
@fig:ch39-tools-progressboard-axes
:::
:::
:::

::: {.slide title="二维优化轨迹与图像/热图网格" only="pytorch,jax"}
[Spatial Visualization]{.kicker}

::: {.cols .vc}
::: {.col}
- **`show_trace_2d(f, results)`：**在自动加宽、等纵横比（`set_aspect('equal')`）的 $100 \times 100$ 等高线网格上求值 `f`，使梯度看起来垂直于等值线。
- **`show_images` 与 `show_heatmaps`：**通过 `d2l.numpy` 转换张量，并将 4D 热图网格 `(rows, cols, H, W)` 锁定为**共享的 `Normalize(min, max)` 色标**和单一颜色条（`cbar=True`）。
:::

::: {.col .fig .big}
@fig:ch39-tools-spatial-visualizers
:::
:::
:::

::: {.slide title="统计不确定度图：plot_intervals" only="pytorch"}
[Confidence Bars & Bands]{.kicker}

::: {.cols .vc}
::: {.col}
- **包含性检查与两种模式（`kind`）：**断言 $\text{lo} \le \text{mean} \le \text{hi}$；渲染半透明的 `fill_between` 包络（`kind='band'`），或在线性/对数空间中水平错开的误差条（`kind='errorbar'`）。
- **基线与次级估计器：**支持虚线 `reference`、自动旋转的类别 x 轴标签，以及次级 `marks` 叠加。
:::

::: {.col .fig .big}
@fig:ch39-tools-plot-intervals-modes
:::
:::
:::

::: {.slide title="强化学习可视化与多种子聚合" only="pytorch,jax"}
[RL Chapter Utilities]{.kicker}

::: {.cols .vc}
::: {.col}
- **多种子流水线（`run_seeds` $\to$ `on_grid` $\to$ `plot_curves`）：**执行 $K$ 个带种子的运行，将长度不一的 episode 插值到公共步数网格并做因果平滑，然后绘制**种子中位数**及 **IQR（25–75%）**或**最小–最大**带。
- **分布与网格世界：**`plot_hist` 叠加回报直方图，`show_grid` 渲染 $V(s)$ 热图与贪心 $\pi(s)$ 动作箭头。
:::

::: {.col .fig .big}
@fig:ch39-tools-rl-seed-pipeline
:::
:::
:::

::: {.slide title="避免 JAX RL 中的 XLA 重编译风暴" only="jax"}
[JAX JIT Engineering]{.kicker}

::: {.cols .vc}
::: {.col}
$$\text{bucket}(n) = 2^{\max(6, \lceil \log_2 n \rceil)}$$

- **零重编译 NumPy 推理（`forward_np`）：**将 `nnx.Module` 拆分一次为 `(graph, tree)`，并在每步读取活的 `get_raw_value()` 叶子。
- **2 的幂批次分桶（`_bucket`、`padded`）：**将长度可变的 episode 批次零填充到 $\{64, 128, 256, 512, 1024\}$，并附带 float32 的 0/1 `mask`，使**至多 5 个 XLA 内核**即可服务 $1\dots 1{,}024$ 的所有批次长度。
:::

::: {.col .fig}
@fig:ch39-tools-jax-rl-bucketing
:::
:::
:::

::: {.slide title="FeatureCNN：在 CIFAR-10 上的感知图像评分" only="pytorch,jax"}
[Generative Model Evaluation]{.kicker}

::: {.cols .vc}
::: {.col}
- **经过校验的 GPU 数据集（`load_cifar10_arrays`）：**校验 SHA-1 校验和，将像素缩放到 $[-1, 1]$，并以框架原生的图像布局将 CIFAR-10 直接放入 GPU。
- **128 维感知特征（`FeatureCNN`）：**经 3 个 Conv-BN-ReLU-MaxPool 块（$[32, 64, 128]$）把输入缩放到 $32 \times 32$，使用隔离的本地 PRNG 流以 One-Cycle Adam 训练 15 个 epoch。
:::

::: {.col .fig .big}
@fig:ch39-tools-feature-cnn-arch
:::
:::
:::

::: {.slide title="小词表的自定义 VJP 嵌入梯度" only="jax"}
[GPU Kernel Contention Fix]{.kicker}

::: {.cols .vc}
::: {.col}
$$\nabla_{\text{table}} \mathcal{L} = \text{einsum}(\texttt{'...v,...d->vd'}, \mathbf{O}, \nabla Y)$$

- **原子 scatter-add 瓶颈：**在字节/字符模型（$V \le 1{,}024$）中，成千上万个 `' '` 或 `'e'` 词元在 `backward()` 期间原子地争用同一嵌入行，使梯度慢 $10\text{--}50\times$。
- **One-hot GEMM 自定义 VJP（`d2l.Embed`）：**当 $V \le 1{,}024$ 时，用并行的稠密 Tensor Core 收缩（`einsum`）取代原子 scatter-add；当 $V > 1{,}024$ 时回退到 `nnx.Embed`。
:::

::: {.col .fig}
@fig:ch39-tools-custom-vjp-embed
:::
:::
:::

::: {.slide title="数据缓存、序列掩码与遗留一致性"}
[I/O & Framework Coverage]{.kicker}

::: {.cols .vc}
::: {.col}
- **原子式 SHA-1 数据集缓存（`download_extract`）：**将下载流式写入 `tempfile.mkstemp`，按 1 MB 分块对照 `DATA_HUB` 校验 SHA-1，经 `os.replace` 原子替换，并写入 `.extracted` 标记。
- **掩码与遗留循环：**`sequence_mask` 与 `MaskedSoftmaxCELoss` 将填充词元置零，而遗留辅助函数（`train_ch6`、`train_seq2seq`）为较旧的 MXNet/TF 标签保持兼容。
:::

::: {.col .fig .big}
@fig:ch39-tools-atomic-data-cache
:::
:::
:::

::: {.slide title="概念自查：d2l 实用工具的内部机制" only="jax"}
[Check Your Understanding]{.kicker}

测试你对 `d2l` 内部机制与数值技巧的理解：

1. 在 `d2l.ProgressBoard.show()` 中，为什么该方法要检查 `os.environ.get('D2L_NB_CAPTURE') == '1'`，并在 `final=False` 时跳过渲染？
2. 在 JAX 强化学习中，智能体对三个长度分别为 $n = 19$、$n = 47$、$n = 58$ 的连续 episode 批次调用 `d2l.padded(states, actions, rewards)`。会产生多少种不同的填充后数组形状？为什么返回的 `mask` 必须传入损失函数？
3. 为什么 `d2l.Embed` 在词表规模超过 $1{,}024$ 时，会从 one-hot 矩阵乘积切换回标准 scatter-add 的 `nnx.Embed`？
:::

::: {.slide title="概念自查：d2l 实用工具的内部机制（续）" only="jax"}
[Check Your Understanding]{.kicker}

::: {.d2l-note}
**答案：**

1. 在交互式 notebook 运行中，`show(final=False)` 每隔几个 minibatch 就更新实时 SVG 图像。而在自动化图书构建中（`D2L_NB_CAPTURE=1`），跳过中间重绘可避免每个 epoch 运行数百次 matplotlib，并确保保存的 notebook 输出中每个看板只保留**一张干净的最终图像**。
2. **只有 1 种形状（`size = 64`）。**由于 `_bucket(n) = 1 << max(6, (n - 1).bit_length())` 把每个 $n \in [1, 64]$ 都舍入到 $64$，XLA 只需**编译一次**更新步。二值 `mask`（真实行 $0 \dots n-1$ 为 1，填充行 $n \dots 63$ 为 0）确保零填充的哑行不会污染批次均值或 TD 损失。
3. 物化形状为 `(B, T, V)` 的 one-hot 张量 $\mathbf{O}$ 需要 $O(BTV)$ 内存和 $O(BTVd)$ FLOPs：在 $V = 256\text{--}1024$ 时很便宜（原子争用最严重的区间），但在 $V = 32{,}000\text{--}128{,}000$ 时代价过高（此时词元频率在各行间也更分散）。
:::
:::

::: {.slide title="概念自查：d2l 实用工具的内部机制" except="jax"}
[Check Your Understanding]{.kicker}

测试你对 `d2l` 内部机制与数值技巧的理解：

在 `d2l.ProgressBoard.show()` 中，为什么该方法要检查 `os.environ.get('D2L_NB_CAPTURE') == '1'` 并在 `final=False` 时跳过渲染？

::: {.d2l-note .fragment .fade-up}
**答案：**在交互式 notebook 运行中，`show(final=False)` 每隔几个 minibatch 就更新实时 SVG 图像。而在自动化图书构建中（`D2L_NB_CAPTURE=1`），跳过中间重绘可避免每个 epoch 运行数百次 matplotlib，并确保保存的 notebook 输出中每个看板只保留**一张干净的最终图像**。
:::
:::

::: {.slide title="小结：§{num:sec_utils} 节的核心实用工具"}
[Key Takeaways]{.kicker}

| 类别 | 关键符号（`d2l.*`） | 主要工程机制 |
| :--- | :--- | :--- |
| **内省** | `HyperParameters.save_hyperparameters` | 检查调用方栈帧 `f_back`，将 `__init__` 参数绑定进 `self.hparams` |
| **绘图与坐标轴** | `plot`、`set_axes`、`set_log_ticks`、`ProgressBoard` | SVG 输出、$1,2,5$ 窄十进位对数刻度、双轴损失/精度布局、构建期帧门控 |
| **空间与区间** | `show_trace_2d`、`show_images`、`show_heatmaps`、`plot_intervals` | 共享热图色标、自适应等高线网格、并排的对数/线性误差条与带 |
| **RL 与 JAX JIT** | `run_seeds`、`on_grid`、`plot_curves`、`show_grid`、`forward_np`、`padded` | 多种子中位数/IQR 带、网格世界策略箭头、面向 XLA 复用的 2 的幂批次分桶 |
| **视觉与 NLP** | `FeatureCNN`、`Embed`、`sequence_mask`、`download_extract` | CIFAR-10 感知特征、`@jax.custom_vjp` one-hot 嵌入反向传播、原子式 SHA-1 缓存 |
:::
