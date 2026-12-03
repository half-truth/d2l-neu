# 随机微分方程
:label:`sec_mdl-sdes`

前几节中的每条轨道都由其起点决定，流从不会忘记自己来自哪里：两个起点总会到达两个不同的终点。:numref:`chap_diffusion` 的扩散模型则建立在一个会遗忘的过程之上。它的*前向过程*不断向自身状态混入新噪声，一次一点，直到起点的一切都消失无余；而将它倒着运行的生成过程，便有一个已知的地方可以出发。这样的过程同样求解一个微分方程，但它不是普通微积分所能处理的方程。

让我们从一个足以手算的小情形入手。取一个数，$x_0 = 2$。每一步保留它的 $99\%$，再加上一个标准差为 $\sqrt{0.02} \approx 0.14$ 的独立高斯抽样：

$$
x_{k+1} = 0.99\, x_k + \sqrt{0.02}\; \xi_k, \qquad \xi_k \sim \mathcal{N}(0, 1).
$$

$400$ 步之后，均值为 $2 \cdot 0.99^{400} \approx 0.036$，方差接近 $1$——每步移除的 $2\%$ 恰好与它加入的 $0.02$ 相抵。任何其他起点也都会终止在同一处，即一个近乎 $\mathcal{N}(0, 1)$ 的抽样。这条递推式有一个看起来很奇怪的特征。如果它描述的是一个时间步长为 $h = 0.01$ 的连续时间过程，那么衰减因子 $0.99 = 1 - h$ 对 $x$ 的改变量为 $h$ 阶，但噪声的大小是 $\sqrt{h}$ 而不是 $h$。这个选择是被逼出来的。大小为 $h$ 的噪声会随着 $h \to 0$ 消失，而大小为 $\sqrt{h}$ 的噪声却能存活下来，且它的平方是 $h$ 阶，与漂移同阶。普通微积分会丢弃小改变量的平方，所以单凭这一事实就需要一种新的微积分。

这种噪声的极限就是布朗运动，以植物学家 Robert Brown 命名，他在 1827 年观察到花粉颗粒中冒出的微粒在水中抖动。Norbert Wiener 在 1923 年将它变成了一个数学对象，而伊藤清（Kiyoshi Itô）在 20 世纪 40 年代建立了它的微积分 :cite:`Ito.1944`，其核心只有一条规则：短布朗增量的平方加起来等于流逝的时间，于是链式法则多出了一个二阶导数项。

我们先从抛硬币构造布朗运动，再由这条规则建立微积分。然后求解递推式背后的过程，即 :numref:`sec_diffusion-gaussian-paths` 的前向过程。给定起点，它在每个时刻的分布都是高斯的，因此扩散模型一次抽样就能把数据加噪到任意水平。数值模拟及其误差的度量可以留到重读时再说。只有"平方规则"难以置信，而它的证明只需六行。

```{.python .input #sdes-imports}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #sdes-imports}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #sdes-imports}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #sdes-imports}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 布朗运动

### 作为前向过程的噪声
:label:`sec_mdl-why-randomness`

在搭建任何机器之前，先检查前向过程必须做到什么。从分布为 $p_0 = p_{\textrm{data}}$ 的数据出发，它必须终止于某一个已知的分布，无论数据原本长什么样，

$$
p_0 = p_{\textrm{data}} \;\longrightarrow\; p_T \approx \mathcal{N}(\mathbf{0}, \mathbf{I}),
$$

这样生成过程总是知道从哪里开始。没有任何固定的流能同时对两个数据集做到这一点。流是一个可逆映射 $\Phi$（:numref:`sec_mdl-odes-solvers`），所以如果它把两个分布 $p$ 和 $q$ 送到同一个分布，那么应用 $\Phi^{-1}$ 就会得出 $p = q$。

我们在两个简单得不能再简单的"数据集"上试验三个过程：位于 $x_0 = 2$ 和 $x_0 = -2$ 的两个点质量。

- **只有漂移**，$\dot{x} = -x$。解 $x(t) = x_0 e^{-t}$ 在 $t = 3$ 时把两个起点放到 $\pm 2e^{-3} = \pm 0.0996$。它们趋近于点 $0$，这不是高斯分布，而且在每个有限时刻它们仍是两个不同的点。
- **只有噪声**，$dX = \sqrt{2}\, dW$，即 $X_t = x_0 + \sqrt{2}\, W_t$，其中 $W$ 是方差随时间线性增长的噪声（下一小节构造它）。$X_t$ 的分布，即它的*律*，是 $\mathcal{N}(x_0, 2t)$：每团云的中心保持在 $\pm 2$，而其标准差 $\sqrt{2t}$ 无限增长（$t = 3$ 时为 $2.45$）。起点只是相对于这个不断增长的宽度而被遗忘，并不存在极限律。
- **两者兼备**，$dX = -X\,dt + \sqrt{2}\, dW$。从任一起点出发，$t = 3$ 时的律都是 $\mathcal{N}(\pm 0.0996,\, 0.9975)$，正如 :numref:`sec_mdl-ornstein-uhlenbeck` 所证明的。这两条律彼此之间、以及与 $\mathcal{N}(0, 1)$ 之间都几乎无法区分。

![一次失败、一个可用过程与我们实际使用的过程，起点为 $x_0=\pm2$。只有漂移把每个起点送到点 $0$。只有噪声使每个起点保持为一团云的中心，其两倍标准差包络 $x_0\pm2\sqrt{2t}$（虚线）无限增长。两者兼备把每个起点送入同一极限律 $\mathcal N(0,1)$，在右侧以侧视画出。绿线是均值。](../img/mdl-dyn-sde-paths.svg)
:label:`fig_mdl-dyn-sde-paths`

:numref:`fig_mdl-dyn-sde-paths` 画出了这三个过程。只有第一个彻底失败。第二个可用，也确实在使用中。一旦它的方差 $2t$ 远大于数据的方差，起点就几乎无关紧要了。这类过程被称为*方差爆炸*（variance-exploding）型，因为缺少极限律，它们必须把最终方差做得很大。第三个是本节的贯穿示例，开篇的递推式模拟的正是它。它的漂移把每个起点拉向零，而噪声补回漂移移除的方差，二者在方差 $1$ 处达成平衡。

一般地，这类前向过程是一个确定性的向量场加上一个噪声项。对 $\mathbb{R}^d$ 中的数据，我们写成

$$
d\mathbf{X} \;=\; \underbrace{\mathbf{f}(\mathbf{X}, t)\,dt}_{\textrm{drift}}
\;+\; \underbrace{g(t)\,d\mathbf{W}}_{\textrm{diffusion}},
$$
:eqlabel:`eq_mdl-sde-template`

它读作：在短时间 $dt$ 内，状态按速度 $\mathbf{f}$ 移动 $dt$，并接受一次随机踢动，其大小由噪声幅度 $g$ 决定。漂移引导均值，扩散注入方差。到目前为止，踢动 $d\mathbf{W}$ 还只是一个符号。我们在一维坐标下赋予它含义，直到伊藤微积分的最后才回到 $\mathbb{R}^d$。

### 从随机游走到维纳过程
:label:`sec_mdl-wiener-process`

我们取最简单的随机过程——由抛硬币驱动的游走——的极限，来为这个符号配上实体。这个极限解释了我们递推式中的平方根。

固定步长时长 $\Delta t$，让行走者走大小为 $\pm\sqrt{\Delta t}$ 的独立步子，每个符号由一枚公平的硬币决定。走 $k$ 步之后，在时刻 $t = k\,\Delta t$，位置是 $k$ 个独立、均值为零、方差各为 $\Delta t$ 的步子之和。独立项的方差相加（:numref:`subsec_mdl-covariance`），于是

$$
\mathbb{E}\!\left[W^{(\Delta t)}_t\right] = 0,
\qquad
\textrm{Var}\!\left(W^{(\Delta t)}_t\right) = k\,\Delta t = t,
$$

与步子大小无关。例如取 $\Delta t = 0.01$，$100$ 个 $\pm 0.1$ 的步子在时刻 $1$ 给出方差 $100 \cdot 0.01 = 1$。在同一时间刻度上走 $\pm 0.01$ 的步子只会给出方差 $0.01$，而 $\pm 1$ 的步子会给出 $100$。一般地，大小为 $c\,\Delta t^{a}$ 的步子在时刻 $t$ 给出方差 $c^2\, t\, \Delta t^{2a - 1}$，当 $a > \tfrac12$ 时趋于 $0$，当 $a < \tfrac12$ 时趋于 $\infty$。只有平方根能让极限下方差有限且非零，这就是为什么它在下面每个数值格式中都出现在噪声项里。

当 $\Delta t \to 0$ 时，到达时刻 $t$ 之前的步数无界增长，中心极限定理（:numref:`subsec_mdl-gaussian-clt`）使位置成为高斯的：许多独立、均值为零、总方差为 $t$ 的项之和近似为 $\mathcal{N}(0, t)$。

这个极限过程称为**布朗运动**（Brownian motion）或**维纳过程**（Wiener process）:cite:`Wiener.1923`。它由四条性质定义：

1. $W_0 = 0$；
2. **独立增量**：对 $s < t$，增量 $W_t - W_s$ 独立于直到时刻 $s$ 的整条路径；
3. **高斯增量**：$W_t - W_s \sim \mathcal{N}(0,\, t - s)$；
4. 样本路径连续。

具有这些性质的过程确实存在，这是维纳定理；缩放后的游走收敛于它，这是 Donsker 定理；二者我们都直接引用。这个过程以标准差 $\sqrt{t}$ 永远扩散开来（:numref:`fig_mdl-dyn-brownian-paths`），其增量形如

$$
\Delta W \;=\; W_{t + \Delta t} - W_t \;=\; \sqrt{\Delta t}\;\xi,
\qquad \xi \sim \mathcal{N}(0, 1),
$$
:eqlabel:`eq_mdl-sde-increment`

即一个标准正态抽样按 $\sqrt{\Delta t}$ 缩放。

![一条 $1000$ 步、步长 $\pm\sqrt{0.001}$ 的抛硬币游走，分别在网格 $\Delta t=0.1$、$0.01$ 和 $0.001$ 上观察（淡灰色：完整路径）。每个视角本身都是步方差为 $\Delta t$ 的随机游走；细化网格只是在补足细节，而不改变大尺度路径。在每个固定时刻，散布遵循 $\pm\sqrt t$ 与 $\pm2\sqrt t$ 包络。](../img/mdl-dyn-brownian-paths.svg)
:label:`fig_mdl-dyn-brownian-paths`

独立增量还决定了 $W$ 在两个时刻的取值之间的关系。对 $s \le t$，写 $W_t = W_s + (W_t - W_s)$。该增量独立于 $W_s$ 且均值为零，于是 $\textrm{Cov}(W_s, W_t) = \mathbb{E}[W_s^2] = s = \min(s, t)$：游走把时刻 $s$ 的位置向前携带，并加上与之不相关的噪声。这个公式比它的一行证明所显示的更有分量。联合高斯的取值由均值和协方差完全决定，因此一个在任意有限时刻集合上取值联合高斯、均值为零、协方差为 $\min(s, t)$ 且路径连续的过程就是布朗运动。

同样的增量使路径粗糙。布朗路径连续但处处不可微，这是 Paley、Wiener 与 Zygmund 的定理 :cite:`Paley.Wiener.Zygmund.1933`。增量缩放式 :eqref:`eq_mdl-sde-increment` 给出了启发式理由：

$$
\left|\frac{\Delta W}{\Delta t}\right|
= \frac{|\xi|}{\sqrt{\Delta t}}
\;\longrightarrow\; \infty
\quad \textrm{in probability as } \Delta t \to 0,
$$

所以当步子缩小时，差商无界增长。这并不是证明（它排除了在每个固定时刻的导数，而"处处"说的是所有时刻同时成立），但它揭示了障碍所在。

把时间缩放 $c$ 倍、空间缩放 $\sqrt{c}$ 倍，得到的仍是布朗运动（习题 :exref:`ex_mdl-sdes-brownian-scaling-exit-times`），所以放大一条路径，在每个尺度上都会看到同样的粗糙，而可微曲线则会展平为切线。因此 $dW/dt$ 不存在，$dW$ 只能在积分内部被赋予含义。伊藤微积分提供了这种含义。

### 布朗路径的模拟

增量形式 :eqref:`eq_mdl-sde-increment` 同时也是一条模拟配方：对 $\sqrt{\Delta t}\,\xi$ 的步子取累积和。我们在 $[0, 1]$ 上以 $500$ 步生成 $20{,}000$ 条路径，并向它们提一个问题。在任一时刻 $W_t \sim \mathcal{N}(0, t)$，故 $95.4\%$ 的路径位于 $\pm 2\sqrt{t}$ 之内，即 :numref:`fig_mdl-dyn-brownian-paths` 的外包络。有多大比例的路径在所有时刻都保持在包络内？在运行这个单元之前，值得先猜一猜。

```{.python .input #sdes-brownian-paths}
rng = np.random.default_rng()
T_bm, n_bm, n_paths = 1.0, 500, 20000
dt_bm = T_bm / n_bm
dW_bm = np.sqrt(dt_bm) * rng.standard_normal((n_paths, n_bm))
W_bm = np.cumsum(dW_bm, axis=1)              # W at t = dt, 2 dt, ..., 1
band = 2 * np.sqrt(dt_bm * np.arange(1, n_bm + 1))  # 2 sqrt(t) on the grid
inside = np.abs(W_bm) < band
print(f'inside +-2 sqrt(t) at t = 1:   {inside[:, -1].mean():.3f}'
      '   (Gaussian: 0.954)')
for stride in (10, 1):                       # same paths, coarse then fine grid
    print(f'inside at all {n_bm // stride} grid times: '
          f'{inside[:, stride - 1::stride].all(axis=1).mean():.3f}')
```

在单一时刻 $t = 1$，这个比例约为 $95\%$，理应如此。但在 $50$ 个等间隔时刻上，每一步都在包络内的路径只有约七成，而在全部 $500$ 个时刻上都满足的只略过半。一个在每个时刻都成立的带，并不对整条路径成立：每一次观察都是又一次发现路径越界的机会。若在每个瞬间都盯着看，没有路径能始终待在带内，因为当 $t$ 接近 $0$ 时，布朗路径会一次又一次地穿越 $\pm 2\sqrt{t}$（重对数律，我们不证明）。关于某一时刻之律的陈述，远弱于关于整条路径的陈述，这两者将分别作为模拟的弱误差与强误差再次出现（:numref:`sec_mdl-sde-strong-weak`）。

## 伊藤微积分

### 二次变差
:label:`sec_mdl-quadratic-variation`

普通微积分把泰勒展开停在一阶，因为小改变量的平方可以忽略。对布朗运动来说这不再成立，本小节的结果说的正是差多少。这是全节赖以立足的一条结论。

取一个分割 $0 = t_0 < t_1 < \cdots < t_n = t$，增量 $\Delta t_i = t_{i+1} - t_i$，网格粗细 $h_{\max} = \max_i \Delta t_i$，沿一条路径把增量的平方加起来。对满足 $|x'| \le M$ 的可微路径 $x$，均值定理给出 $|\Delta x_i| \le M\, \Delta t_i$，于是

$$
\sum_{i} (\Delta x_i)^2
\;\le\; M^2 \sum_i \Delta t_i^2
\;\le\; M^2\, h_{\max}\, t
\;\longrightarrow\; 0
$$

当网格变细时：光滑增量的平方是 $\Delta t^2$ 阶。而布朗增量的平方是 $\Delta t$ 阶，因为 $\mathbb{E}[(\Delta W_i)^2] = \Delta t_i$，无论网格多细，这些平方加起来都是 $t$（:numref:`fig_mdl-dyn-qv-convergence`）。这个和是随机的，但它的涨落在极限中消失。

**命题（布朗运动的二次变差）。** *当网格 $h_{\max} \to 0$ 时，*

$$
Q_n \;=\; \sum_{i=0}^{n-1} \left(W_{t_{i+1}} - W_{t_i}\right)^2
\;\longrightarrow\; t
\quad \textrm{in mean square:} \quad
\mathbb{E}\!\left[(Q_n - t)^2\right] \to 0.
$$
:eqlabel:`eq_mdl-sde-qv`

**证明。** 每个增量是 $\mathcal{N}(0, \Delta t_i)$，故 $\mathbb{E}[(\Delta W_i)^2] = \Delta t_i$，且对每个分割都有 $\mathbb{E}[Q_n] = \sum_i \Delta t_i = t$。再看散布：高斯分布的四阶矩是 $3\,\Delta t_i^2$，故 $\textrm{Var}\!\left((\Delta W_i)^2\right) = 3\Delta t_i^2 - \Delta t_i^2
= 2\Delta t_i^2$；增量相互独立，方差相加：

$$
\mathbb{E}\!\left[(Q_n - t)^2\right] = \textrm{Var}(Q_n)
= \sum_i 2\,\Delta t_i^2
\;\le\; 2\,h_{\max} \sum_i \Delta t_i = 2\,h_{\max}\, t \;\longrightarrow\; 0,
$$

于是得到均方收敛。$\blacksquare$

这个命题值得再看一眼：每个增量都是随机的，而在极限中它们的平方之和却不是。在 $[0, 1]$ 上有 $n$ 个区间的均匀网格上，证明给出该和的标准差为 $\sqrt{2/n}$，即 $n = 16$ 时为 $0.35$，$n = 2^{18}$ 时为 $0.003$。

![沿一条布朗路径、网格为 $n = 16$、$256$、$4096$ 个区间时的平方增量累积和（颜色越深网格越细）。这些和逼近 $y = t$，而光滑路径 $\sin 2\pi t$ 的和则以 $2\pi^2/n$ 的速度缩小。](../img/mdl-dyn-qv-convergence.svg)
:label:`fig_mdl-dyn-qv-convergence`

这个命题通常写成**伊藤乘法表**，即微分乘积的实用规则：

$$
(dW)^2 = dt, \qquad dW\,dt = 0, \qquad (dt)^2 = 0.
$$
:eqlabel:`eq_mdl-sde-ito-table`

第一条规则是 :eqref:`eq_mdl-sde-qv` 的速记，它是关于和的陈述。单个增量的平方 $\Delta t\,\xi^2$ 很少恰好接近 $\Delta t$：大约四分之一的时间里它低于 $\Delta t$ 的十分之一，大约六分之一的时间里它超过 $\Delta t$ 的两倍。只有对许多步求和才会稳定下来，正如证明所展示的。（对抛硬币游走，每个步子的平方都等于 $\Delta t$，没有什么需要稳定的。）另外两条规则记录的是：大小为 $\Delta t^{3/2}$ 的 $dW\,dt$ 以及 $(dt)^2$ 比 $\Delta t$ 消失得更快，在极限中毫无贡献。

在细网格上，涨落小到单条路径就能显示这个极限。我们在 $[0, 1]$ 的 $2^{18}$ 个区间上采样一条路径，在较粗的子网格上观察它，并把它的平方和与预测的标准差并排打印。作为对照，我们把光滑路径 $x(t) = \sin 2\pi t$ 的同一个和打印在 $2\pi^2/n$ 旁边，后者是网格 $1/n$ 乘以 $\int_0^1 x'(t)^2\,dt = 2\pi^2$。

```{.python .input #sdes-quadratic-variation}
n_fine = 2**18
dW_qv = np.sqrt(1.0 / n_fine) * rng.standard_normal(n_fine)
W_qv = np.concatenate([[0.0], np.cumsum(dW_qv)])
print(f'{"n":>7} {"QV of W":>8} {"sqrt(2/n)":>10} {"QV of sin":>10}'
      f' {"2 pi^2/n":>9}')
for k in range(4, 19, 2):
    n = 2**k
    W_n = W_qv[::n_fine // n]                 # the same path on a coarser grid
    s_n = np.sin(2 * np.pi * np.linspace(0, 1, n + 1))
    print(f'{n:7d} {np.sum(np.diff(W_n)**2):8.4f} {np.sqrt(2 / n):10.4f} '
          f'{np.sum(np.diff(s_n)**2):10.6f} {2 * np.pi**2 / n:9.6f}')
```

布朗那一列围绕 $1$ 散布，其标准差正是证明预测的 $\sqrt{2/n}$。在 $16$ 个区间上它通常落在约 $0.5$ 到 $1.6$ 之间，而在 $n = 2^{18}$ 时它与 $1$ 的偏差在 $0.01$ 以内。光滑那一列在 $n = 16$ 时仍是 $1.22$，但它以 $2\pi^2/n$ 的速度缩小，从 $n = 256$ 起便与该预测吻合到三位数字。

### 伊藤积分
:label:`sec_mdl-ito-integral`

粗糙的路径迫使我们直接定义关于 $dW$ 的积分。我们从最简单的 $\int_0^t W\,dW$ 入手，并发现通常的黎曼和定义并不能唯一确定答案。

对光滑的被积对象，被积函数在区间左端点、右端点或中点取值的黎曼和都收敛到同一极限。这里则不然。取 $W$ 本身作为被积函数，右端点和比左端点和大出的量为

$$
\sum_i W_{t_{i+1}}\,\Delta W_i - \sum_i W_{t_i}\,\Delta W_i
= \sum_i \left(W_{t_{i+1}} - W_{t_i}\right)\Delta W_i = \sum_i (\Delta W_i)^2
\;\longrightarrow\; t,
$$

这正是刚才证明的命题。对"同一个"积分的两种离散化竟相差一个有限的、确定性的量。让我们用 $1000$ 步观察一条路径。

```{.python .input #sdes-left-right-sums}
n_lr = 1000
dt_lr = 1.0 / n_lr
t_lr = np.linspace(0, 1, n_lr + 1)
dW_lr = np.sqrt(dt_lr) * rng.standard_normal(n_lr)
W_lr = np.concatenate([[0.0], np.cumsum(dW_lr)])
left = np.sum(W_lr[:-1] * dW_lr)              # integrand at the left endpoint
right = np.sum(W_lr[1:] * dW_lr)              # integrand at the right endpoint
print(f'left sum {left:.4f}   right sum {right:.4f}')
print(f'right - left {right - left:.4f}   sum of (dW)^2 {np.sum(dW_lr**2):.4f}')
```

左和是一个随运行而变的随机数。右和在每一个打印出的数字上都恰好比它多出增量平方之和，正如上面的恒等式所要求的。这次运行额外告诉我们的是这个差距的大小。它通常在 $1$ 附近 $0.1$ 的范围内（其标准差为 $\sqrt{2/1000} \approx 0.045$），而且更细的网格也不会让它闭合。

两个和都有极限，而且用已有的工具就能求出来。它们的总和会伸缩（telescope），因为 $\left(W_{t_{i+1}} + W_{t_i}\right)\Delta W_i = W_{t_{i+1}}^2 - W_{t_i}^2$ 在任何分割上加起来都是 $W_t^2$；而它们的差趋于 $t$。于是左和趋于 $\tfrac12\left(W_t^2 - t\right)$，右和趋于 $\tfrac12\left(W_t^2 + t\right)$，均为均方收敛。普通微积分会回答 $\tfrac12 W_t^2$，它既不是这两个极限，而是它们的平均。我们必须选取一个取值点，而选择会改变答案。这两个和应该哪一个作为积分？

伊藤的选择是左端点，这样被积函数永远看不到即将到来的增量。一场公平的博弈解释了原因。把 $\Delta W_i$ 想成第 $i$ 次公平赌局的结果，把 $H_i$ 想成押上的赌注。赌徒必须在赌局结算之前、从时刻 $t_i$ 已知的信息中选择赌注，总赢利为 $\sum_i H_i\,\Delta W_i$。因为增量 $\Delta W_i$ 独立于 $t_i$ 时刻已知的一切，包括 $H_i$，所以每次赌局的期望赢利为 $\mathbb{E}[H_i\,\Delta W_i] = \mathbb{E}[H_i]\,\mathbb{E}[\Delta W_i] = 0$，没有任何下注策略能有正的期望赢利。一个能偷看结果的赌注才会平均赚钱。右端点和正是押了这样的赌注，其均值确实是 $t$ 而不是零。

定义把这条规则记了下来。如果一个被积函数在每个区间上的取值在该区间上的增量被抽出之前就已确定，就称它是*可预测的*（predictable）。一个**简单可预测过程** $H$ 在每个区间上为常数，$H_s = H_i$ 对 $s \in (t_i, t_{i+1}]$，其中 $H_i$ 由直到时刻 $t_i$ 的路径决定，且 $\mathbb{E}[H_i^2] < \infty$。它的**伊藤积分**就是赢利之和，

$$
\int_0^t H_s \, dW_s
\;=\; \sum_i H_i\left(W_{t_{i+1}}-W_{t_i}\right).
$$
:eqlabel:`eq_mdl-sde-ito-integral`

公平博弈的论证表明它均值为零，$\mathbb{E}\!\left[\int_0^t H\,dW\right] = 0$。它的方差也可以算出来。

**命题（伊藤等距）。** *对简单可预测的 $H$，*

$$
\mathbb{E}\!\left[\left(\int_0^t H_s\,dW_s\right)^{\!2}\,\right]
\;=\; \int_0^t \mathbb{E}\!\left[H_s^2\right] ds.
$$
:eqlabel:`eq_mdl-sde-ito-isometry`

**证明。** 把 :eqref:`eq_mdl-sde-ito-integral` 中和的平方展开。需要小心的是交叉项。带 $i < j$ 的交叉项含有因子 $\Delta W_j$，它独立于时刻 $t_j$ 已知的一切，包括乘积 $H_i\,\Delta W_i\,H_j$。所以期望可以分解：
$\mathbb{E}\!\left[H_i\,\Delta W_i\, H_j\, \Delta W_j\right] =
\mathbb{E}\!\left[H_i\,\Delta W_i\, H_j\right]\mathbb{E}[\Delta W_j] = 0$。
对角项同样分解为
$\mathbb{E}\!\left[H_i^2\right]\mathbb{E}\!\left[(\Delta W_i)^2\right] =
\mathbb{E}\!\left[H_i^2\right]\Delta t_i$。对角求和得
$\sum_i \mathbb{E}[H_i^2]\,\Delta t_i = \int_0^t \mathbb{E}[H_s^2]\,ds$。
$\blacksquare$

等距性还把这个定义推广到了阶梯过程之外，推广到像 $H = W$ 本身这样的被积函数。它说 $H \mapsto \int H\,dW$ 保持范数 $\|H\|^2 = \int_0^t \mathbb{E}[H_s^2]\,ds$。于是，若简单可预测过程在此范数下收敛到 $H$，则它们的积分均方收敛，该极限就取作 $\int_0^t H\,dW$ 的定义。零均值与等距性在极限中保留下来，并对每个范数有限的可预测 $H$ 成立，而此类连续被积函数的左端点和收敛到它的积分。我们不证明这些陈述；见 :citet:`Oksendal.2003` 第 3 章。

我们出发时的那个积分如今有了值，即其左端点和的极限：

$$
\int_0^t W_s\,dW_s = \tfrac12\left(W_t^2 - t\right).
$$
:eqlabel:`eq_mdl-sde-wdw`

这是普通微积分的答案再减去 $t/2$。$-t/2$ 赋予了它公平博弈应有的零均值，因为 $\mathbb{E}[W_t^2] = t$。等距性也可以在它身上检验。它把一个噪声积分的方差变成普通二阶矩积分，此处 $\int_0^1 \mathbb{E}[W_s^2]\,ds = \int_0^1 s\,ds = \tfrac12$（$t = 1$），闭式与此吻合：$W_1^2$ 是标准正态的平方，方差为 $2$，所以 $\textrm{Var}\big(\tfrac12(W_1^2 - 1)\big) = \tfrac14 \cdot 2 = \tfrac12$。

其他取值点定义其他积分。中点取法，或者说左右和的平均，定义了 *Stratonovich 积分* :cite:`Stratonovich.1966`。它满足普通的链式法则，正如上面的平均 $\tfrac12 W_t^2$ 所暗示的，但它放弃了零均值，因为它的被积函数看到了即将到来的增量的一半。本书采用伊藤的约定，理由有二：零均值使期望易于计算，而最简单的模拟步——在步首取值系数——正是一个伊藤和（习题 :exref:`ex_mdl-sdes-ito-versus-stratonovich`）。

### 漂移、扩散与解
:label:`sec_mdl-sde-definition`

有了积分，前向过程模板 :eqref:`eq_mdl-sde-template` 便有了含义。一个**随机微分方程**写作

$$
dX = f(X, t)\,dt + g(X, t)\,dW,
$$
:eqlabel:`eq_mdl-sde-general`

而这个微分形式是如下积分方程的速记

$$
X_t = X_0 + \int_0^t f(X_s, s)\,ds + \int_0^t g(X_s, s)\,dW_s,
$$

即一个普通积分加上一个伊藤积分。在一小步之内，把系数冻结在步首，$\mathbb{E}[dX] = f\,dt$，$\textrm{Var}(dX) = g^2\,dt$。所以**漂移** $f$ 是条件平均速度，**扩散**系数 $g$ 决定了方差被泵入的速率 $g^2$。取 $g \equiv 0$，方程就是 :numref:`sec_mdl-odes-solvers` 的 ODE；取 $f \equiv 0$ 且 $g$ 为常数，它就是 :numref:`fig_mdl-dyn-sde-paths` 中只有噪声的过程 $X_t = X_0 + g\,W_t$。

什么是解？对 ODE 来说，解是一条曲线。这里则是对每条布朗路径各有一条曲线。如果 $f$ 与 $g$ 对 $x$ Lipschitz 且增长至多线性，$|f(x, t)| + |g(x, t)| \le C(1 + |x|)$，而 $X_0$ 独立于 $W$ 且 $\mathbb{E}[X_0^2] < \infty$，那么起点与布朗路径唯一地确定解路径（:citet:`Oksendal.2003`，定理 5.2.1）。其证明是 :numref:`sec_mdl-ode-existence-uniqueness` 中 Picard 迭代的随机版本，用等距性代替积分界。于是所有随机性都集中在 $W$ 里。从同一起点、换用新噪声把方程运行多次，就得到像 :numref:`fig_mdl-dyn-sde-paths` 那样的一团路径云，而生成模型关心的正是这团云在每个时刻的律。

当我们开始模拟时，一个区分将变得重要。若噪声的幅度只依赖于时间，$g = g(t)$，如模板 :eqref:`eq_mdl-sde-template` 以及本章每个扩散模型 SDE（包括贯穿示例）那样，就称噪声是**加性的**（additive）。若幅度依赖于状态，$g = g(X, t)$，如股价那样其涨落正比于其水平，就称它是**乘性的**（multiplicative）。这个区别看似只是表面文章，但它决定了模拟路径能以多高的精度跟随真实路径（:numref:`sec_mdl-sde-strong-weak`）。

### 伊藤引理
:label:`sec_mdl-ito-lemma`

要用 SDE做计算，我们需要链式法则：若 $X$ 解一个 SDE，那么函数 $\phi(X_t, t)$ 解的是什么方程？普通链式法则会给出 $d(W^2) = 2W\,dW$，而我们知道这是错的，因为由 :eqref:`eq_mdl-sde-wdw`，$\int_0^t 2W\,dW = W_t^2 - t$。有什么东西缺失了。

游走的一步就能显示缺失项从何而来，以及它对其他函数是什么。取 $\phi(x) = x^2$，从 $x$ 出发走一步 $\pm\sqrt{\Delta t}$，每个符号概率各 $\tfrac12$。一步之后 $\phi$ 的平均是

$$
\tfrac12\left[(x + \sqrt{\Delta t})^2 + (x - \sqrt{\Delta t})^2\right]
= x^2 + \Delta t
= \phi(x) + \tfrac12\phi''(x)\,\Delta t ,
$$

因为 $\phi'' = 2$。这一上升来自步子的平方——对抛硬币游走它每一步都是 $\Delta t$——而普通链式法则把它丢掉了。

取 $x = 0.7$、$\Delta t = 0.25$，步子落到 $0.2$ 或 $1.2$，$\phi$ 的值分别是 $0.04$ 或 $1.44$。平均值 $0.74$ 比 $\phi(0.7) = 0.49$ 高出 $0.25 = \Delta t$（:numref:`fig_mdl-dyn-ito-jensen`）。凸函数从对称噪声中获益，而由于布朗增量的平方是 $dt$ 阶，单位时间的收益 $\tfrac12\phi''$ 在极限中不会消失。

![作为 Jensen 差距的伊藤修正。从 $x$ 出发的一步 $\pm\sqrt{\Delta t}$ 把凸函数 $\phi$ 送到一个平均值，它比 $\phi(x)$ 高出 $\tfrac12\phi''(x)\,\Delta t$；此处 $\phi=x^2$，$x=0.7$，$\Delta t=0.25$，差距为 $0.25$。](../img/mdl-dyn-ito-jensen.svg)
:label:`fig_mdl-dyn-ito-jensen`

一般公式来自同样的计算。设 $X$ 解 $dX = f\,dt + g\,dW$，$\phi(x, t)$ 光滑。把 $\phi$ 的小变化展开到二阶——一阶已不再够用——得

$$
d\phi = \phi_t\,dt + \phi_x\,dX + \tfrac12 \phi_{xx}\,(dX)^2 + \cdots.
$$

代入 $dX = f\,dt + g\,dW$，并用乘法表 :eqref:`eq_mdl-sde-ito-table` 展开 $(dX)^2$：

$$
(dX)^2 = f^2 (dt)^2 + 2 f g\, dt\, dW + g^2 (dW)^2 = g^2\,dt.
$$

漂移项与交叉项消失，噪声项在一阶下存活。合并各项即得随机微积分的链式法则。我们给出的是启发式推导，所以把结果作为定理陈述而不加证明。

**定理（伊藤引理）。** *设 $X$ 在上一小节的条件下解 $dX = f\,dt + g\,dW$，并设 $\phi \in C^{1,2}$，即对时间一次连续可微、对状态两次连续可微。则 $Y_t = \phi(X_t, t)$ 满足*

$$
d\phi \;=\; \left(\phi_t + f\,\phi_x + \tfrac12 g^2\,\phi_{xx}\right) dt
\;+\; g\,\phi_x \, dW.
$$
:eqlabel:`eq_mdl-sde-ito-lemma`

这是这个学科的实用公式：普通链式法则，再加上二阶导数的一半乘以方差到达的速率。新的一项 $\tfrac12 g^2 \phi_{xx}\,dt$ 称为**伊藤修正**。证明必须在均方意义下控制泰勒展开的余项（:citet:`Oksendal.2003`，第 4 章），而且需要在状态方向的两个导数：对于有折角的函数，比如 $\phi(x) = |x|$，引理并不按所述形式适用。

**例 1：$W^2$。** 取 $X = W$（于是 $f = 0$，$g = 1$）和 $\phi(x) = x^2$。引理给出 $d(W^2) = 2W\,dW + dt$，带着普通链式法则丢掉的那个 $dt$。写成积分形式即 $W_t^2 = \int_0^t 2W_s\,dW_s + t$，这又是 :eqref:`eq_mdl-sde-wdw`。引理的一行替代了那些伸缩求和。

这一修正可以被看着它逐渐累积。在任何网格上，$W_t^2$ 与 $\int_0^t 2W\,dW$ 的左端点和之间的差距都会伸缩：
$W_t^2 - \sum_{t_i < t} 2W_{t_i}\Delta W_i = \sum_{t_i < t} (\Delta W_i)^2$，
所以它就是运行中的二次变差，应当跟随直线 $t$。我们复用左右和的那条路径。

```{.python .input #sdes-ito-correction}
ito = np.concatenate([[0.0], np.cumsum(2 * W_lr[:-1] * dW_lr)])  # int 2W dW
gap = W_lr**2 - ito
print(f'final gap W_1^2 - int 2W dW = {gap[-1]:.4f}   (Ito correction: t = 1)')
print(f'max |gap_t - t| along the path = {np.abs(gap - t_lr).max():.4f}')
d2l.plot(t_lr, [W_lr**2, ito, ito + t_lr], 't', 'value',
         legend=['$W_t^2$', 'naive $\\int_0^t 2W\\,dW$',
                 '$\\int_0^t 2W\\,dW + t$'], figsize=(5, 3))
```

标记为 naive 的曲线是伊藤积分 $\int_0^t 2W\,dW$，普通链式法则会把它当作 $W_t^2$。它下垂在 $W_t^2$ 之下，加上 $t$ 后就回到了顶端。沿整条路径，差距通常保持在 $t$ 附近 $0.1$ 的范围内，因为按 :eqref:`eq_mdl-sde-qv` 的证明，它在时刻 $t$ 的标准差是 $\sqrt{2t\,\Delta t} \le 0.045$（在此网格上）。在 $t = 1$ 处，差距就是前面单元打印出的增量平方之和。

**例 2：几何布朗运动。** SDE $dX = \mu X\,dt + \nu X\,dW$（$X_0 > 0$）建模一个以平均速率 $\mu$ 增长、噪声正比于其大小的量。它是 Samuelson 的股价模型 :cite:`Samuelson.1965`，Black 与 Scholes 的期权定价公式正是建立在它之上 :cite:`Black.Scholes.1973`。它的噪声是乘性的。把引理应用到 $\phi(x) = \log x$，此时 $\phi' = 1/x$，$\phi'' = -1/x^2$，$g^2 = \nu^2 x^2$。对数仅在 $x > 0$ 时光滑，所以暂且假设 $X$ 保持为正：

$$
d\log X = \left(\mu - \tfrac12\nu^2\right) dt + \nu\, dW,
\qquad\textrm{so}\qquad
X_t = X_0 \exp\!\left(\left(\mu - \tfrac12\nu^2\right) t + \nu W_t\right).
$$
:eqlabel:`eq_mdl-sde-gbm`

我们得到的公式是正的，而把它作为 $W_t$ 与 $t$ 的函数再应用引理，可以确认它确实解这个方程，这就去掉了那个假设。$-\tfrac12\nu^2$ 正是 $\phi'' < 0$ 时的修正：凹函数从对称噪声中受损。因此噪声把典型增长率 $\mu - \tfrac12\nu^2$ 压到平均增长率 $\mu$ 之下，而习题 :exref:`ex_mdl-sdes-geometric-brownian-motion-correction` 展示了 $X_t$ 的均值与中位数会漂移得多远。我们将以这个精确解来度量模拟误差。

在多个维度上模式是一样的，我们把结果直接引用 :cite:`Oksendal.2003`。对 $d\mathbf{X} = \mathbf{f}\,dt + \mathbf{G}\,d\mathbf{W}$，其中 $\mathbf{X} \in \mathbb{R}^d$，$\mathbf{G}$ 是矩阵，$\mathbf{W}$ 是各坐标相互独立的标量布朗运动构成的向量，乘法表变为 $dW_i\, dW_j = \delta_{ij}\,dt$，而二次连续可微的 $\phi$ 满足

$$
d\phi(\mathbf{X}) \;=\; \nabla\phi \cdot d\mathbf{X}
\;+\; \tfrac12 \sum_{i,j} \left(\mathbf{G} \mathbf{G}^\top\right)_{ij}
\frac{\partial^2\phi}{\partial x_i\, \partial x_j} \; dt .
$$
:eqlabel:`eq_mdl-ito-multivariate`

修正项用噪声的协方差速率 $\mathbf{G}\mathbf{G}^\top$ 给每个二阶导数加权。本章的扩散模型 SDE 对每个坐标一视同仁，$\mathbf{G} = g(t)\,\mathbf{I}$，此时它化为
$\tfrac12 g(t)^2 \sum_i \partial^2\phi/\partial x_i^2\; dt$，
即 $\phi$ 的拉普拉斯算子的倍数。下一节需要的正是这一形式下的引理。

## Ornstein–Uhlenbeck 过程
:label:`sec_mdl-ornstein-uhlenbeck`

贯穿示例现在有了名字与解。Ornstein–Uhlenbeck（OU）过程 :cite:`Uhlenbeck.Ornstein.1930` 是

$$
dX = -\theta X \, dt + g\,dW, \qquad \theta > 0,
$$
:eqlabel:`eq_mdl-sde-ou`

即 :numref:`sec_mdl-linear-odes-stability` 的衰减 ODE $\dot{x} = -\theta x$ 加上幅度恒为 $g$ 的噪声。它的两位作者当初是为一个被分子踢动、又受摩擦减速的粒子的速度写下它的。漂移以速率 $\theta$ 把偏离拉回零，而噪声不断制造新的偏离（:numref:`fig_mdl-dyn-ou-mean-reversion`）。开篇的递推式就是这个过程在 $\theta = 1$、$g = \sqrt{2}$ 下的形式，通过在每一步上冻结漂移而在步长 $h = 0.01$ 的网格上推进：一步乘以 $1 - \theta h = 0.99$，并加上标准差为 $g\sqrt{h} = \sqrt{0.02}$ 的噪声。

![均值回归。漂移 $-\theta x$（箭头）以速率 $\theta=1$ 把每条路径拉向 $0$，而幅度 $g=\sqrt2$ 的噪声使其持续运动；来自三个起点的路径在几个 $1/\theta$ 之内便忘记起点，随后在极限律的两倍标准差带 $\pm2\sqrt{g^2/2\theta}=\pm2$ 内涨落（标注 stationary）。右图是其密度。](../img/mdl-dyn-ou-mean-reversion.svg)
:label:`fig_mdl-dyn-ou-mean-reversion`

### 转移核

OU 过程是少数几个在任意时刻的律都有闭式解的 SDE 之一，而扩散模型正是为此建立在它之上的。给定起点 $X_0 = x_0$ 时 $X_t$ 的律，作为起点的函数来读，称为*转移核*（transition kernel，与卷积的核无关）。对 OU 过程，它是高斯的。在本节的所有结果中，这是全书其余部分用得最多的一条。

**命题（OU 转移核）。** *对 OU 过程 :eqref:`eq_mdl-sde-ou`，*

$$
X_t \mid X_0 = x_0 \;\sim\; \mathcal{N}\!\left(
x_0\, e^{-\theta t},\;
\frac{g^2}{2\theta}\left(1 - e^{-2\theta t}\right)
\right).
$$
:eqlabel:`eq_mdl-sde-ou-kernel`

**证明。** 积分因子 $e^{\theta t}$ 曾在 :numref:`subsec_mdl-ode-driven-linear` 中解过带输入的衰减方程（由常数变易公式），当输入是噪声时它同样有效。把伊藤引理 :eqref:`eq_mdl-sde-ito-lemma` 应用于 $\phi(x, t) = e^{\theta t} x$，此时 $\phi_t = \theta e^{\theta t} x$，$\phi_x = e^{\theta t}$，$\phi_{xx} = 0$，故没有修正项：

$$
d\!\left(e^{\theta t} X_t\right)
= \left(\theta e^{\theta t} X_t - \theta e^{\theta t} X_t\right) dt
+ e^{\theta t} g\,dW_t
= g\, e^{\theta t}\,dW_t.
$$

漂移项抵消，从 $0$ 积分到 $t$ 再乘以 $e^{-\theta t}$ 得

$$
X_t = X_0\, e^{-\theta t} + g \int_0^t e^{-\theta (t - s)}\, dW_s .
$$
:eqlabel:`eq_mdl-sde-ou-solution`

剩下的积分具有确定性的被积函数，所以它是独立高斯增量加权和的极限，是均值为零的高斯（我们默认高斯的均方极限仍是高斯）。伊藤等距 :eqref:`eq_mdl-sde-ito-isometry` 给出其方差：

$$
\textrm{Var}(X_t \mid X_0)
= g^2 \int_0^t e^{-2\theta (t - s)}\, ds
= \frac{g^2}{2\theta}\left(1 - e^{-2\theta t}\right).
\qquad \blacksquare
$$

解 :eqref:`eq_mdl-sde-ou-solution` 读起来像一段消退的记忆。起点以速率 $\theta$ 衰减，而来自时刻 $s$ 的一次噪声踢动以权重 $e^{-\theta(t-s)}$ 存活：近处的噪声算数，久远的噪声被遗忘。在递推式中，$k$ 步之前的一次踢动以权重 $0.99^k \approx e^{-0.01k}$ 存活。后面的每一节，以及正文中的 :numref:`sec_diffusion-gaussian-paths`，都用两个系数——均值因子与标准差——来写这个核：

$$
\alpha_t = e^{-\theta t}, \qquad
\sigma_t^2 = \frac{g^2}{2\theta}\left(1 - e^{-2\theta t}\right),
\qquad\textrm{so that}\qquad
X_t \mid X_0 = x_0 \sim \mathcal{N}\!\left(\alpha_t x_0,\, \sigma_t^2\right).
$$
:eqlabel:`eq_mdl-sde-kernel-coefficients`

数据只通过均值 $\alpha_t x_0$ 进入，噪声只通过方差 $\sigma_t^2$ 进入。对贯穿示例（$\theta = 1$、$g = \sqrt{2}$、$\sigma_t^2 = 1 - e^{-2t}$）从 $x_0 = 2$ 出发，核在 $t = 0.5$ 时是 $\mathcal{N}(1.213,\, 0.795^2)$，在 $t = 1$ 时是 $\mathcal{N}(0.736,\, 0.930^2)$，在 $t = 4$ 时是 $\mathcal{N}(0.037,\, 1.000^2)$。因为核在每个时刻、对每个起点都是高斯的，加噪状态给定起点后的一切都有闭式表达，包括其对数密度的梯度 $-(x-\alpha_t x_0)/\sigma_t^2$。生成过程将证明依赖于这个梯度。

递推式只是该过程的一个离散化，所以它的路径云应当紧密跟随核，但不必精确跟随。我们把它作为一个普通循环在 $10{,}000$ 个 $x_0 = 2$ 的副本上运行，在五个时刻保存路径云，并把其均值和标准差与 $2\alpha_t$、$\sigma_t$ 并排打印，同时打印落在 $2\alpha_t \pm 2\sigma_t$ 内的比例。

```{.python .input #sdes-ou-cloud}
theta_ou, g_ou, h_ou = 1.0, np.sqrt(2.0), 0.01
X_ou = np.full(10000, 2.0)                    # 10,000 copies of x_0 = 2
snap_steps = {round(t / h_ou): t for t in (0.5, 1.0, 1.5, 2.0, 4.0)}
X_ou_snap = {}
for k in range(1, 401):
    xi = rng.standard_normal(X_ou.size)
    X_ou = (1 - theta_ou * h_ou) * X_ou + g_ou * np.sqrt(h_ou) * xi
    if k in snap_steps:
        X_ou_snap[snap_steps[k]] = X_ou.copy()
print(f'{"t":>4} {"mean":>6} {"2alpha_t":>8} {"std":>6} {"sigma_t":>7}'
      f' {"inside":>7}')
for t, X in X_ou_snap.items():
    alpha_t = np.exp(-theta_ou * t)
    sigma_t = np.sqrt(g_ou**2 / (2 * theta_ou) * (1 - alpha_t**2))
    inside = np.mean(np.abs(X - 2 * alpha_t) < 2 * sigma_t)
    print(f'{t:4.1f} {X.mean():6.3f} {2 * alpha_t:8.3f} {X.std():6.3f} '
          f'{sigma_t:7.3f} {inside:7.3f}')
```

均值与标准差在两三个标准误之内与核吻合（$10{,}000$ 个样本下，均值约 $0.01$，标准差约 $0.007$）。每个时刻都有约 $95\%$ 的路径云落在带内，正如任何高斯分布那样。从单个点 $2$ 出发的路径云迅速变宽，然后停止变宽。在这样的样本量下，离散化是看不出来的。

### 平稳分布

前向过程必须忘记起点，而核 :eqref:`eq_mdl-sde-ou-kernel` 表明 OU 过程确实如此。当 $t \to \infty$ 时，均值 $x_0 e^{-\theta t}$ 衰减到零，方差趋于 $g^2/(2\theta)$，于是

$$
X_t \mid X_0 = x_0 \;\longrightarrow\; \mathcal{N}\!\left(0, \, \frac{g^2}{2\theta}\right)
\quad \textrm{in distribution, for every } x_0 .
$$

这就是 :numref:`sec_mdl-why-randomness` 所要求的终点，对所有数据都相同。这个极限不只是一个终点。从它出发的过程会停留在其中，具有这种性质的律称为*平稳的*（stationary）。为了看到这一点，设 $X_0 \sim \mathcal{N}(0, g^2/2\theta)$ 独立于 $W$。由 :eqref:`eq_mdl-sde-ou-solution`，$X_t$ 便是 $X_0 e^{-\theta t}$ 与一个方差为 $\sigma_t^2$ 的独立高斯之和，因而是均值为零、方差为

$$
e^{-2\theta t}\,\frac{g^2}{2\theta}
+ \frac{g^2}{2\theta}\left(1 - e^{-2\theta t}\right)
= \frac{g^2}{2\theta}.
$$

的高斯。起点的衰减移除的方差恰好等于噪声加入的方差。遗忘需要多久？它的时间尺度是 $1/\theta$，即*弛豫时间*，过了它的几倍之后 $e^{-\theta t}$ 就可以忽略了。对贯穿示例，$g^2/2\theta = 1$，$1/\theta = 1$，所以平稳律是 $\mathcal{N}(0, 1)$，而到 $t = 4$ 时均值已从 $2$ 降到 $0.037$。

递推式自身也有一个平稳律，而且略有不同。一步把方差 $v$ 映到 $(1 - \theta h)^2 v + g^2 h$。从 $v = 1$ 出发，贯穿示例的一步给出 $0.9801 + 0.02 = 1.0001$，略大于 $1$，而这个映射的不动点是

$$
v_\infty = \frac{g^2 h}{1 - (1 - \theta h)^2} = \frac{0.02}{0.0199} = 1.005
\qquad (h = 0.01).
$$

因此递推式最终停在比精确方差 $1$ 高半个百分点的地方。$10{,}000$ 个点的路径云显示不出半个百分点，但纸笔可以。这是离散化误差的第一个迹象，而 :numref:`sec_mdl-sde-strong-weak` 将证明它按 $h$ 的比例缩小。

### 方差保持归一化

平稳方差 $g^2/2\theta$ 是一个自由参数，扩散模型通过选取

$$
g^2 = 2\theta
\qquad \Longrightarrow \qquad
X_t \mid X_0 = x_0 \;\longrightarrow\; \mathcal{N}(0, 1).
$$

把它固定为 $1$。贯穿示例正是做了这个选择。在此选择下 $\sigma_t^2 = 1 - \alpha_t^2$，于是单个系数就足以描述核。

到目前为止起点是单个数 $x_0$。现在让它成为从数据中抽出的一次抽样 $X_0$。依分布，解 :eqref:`eq_mdl-sde-ou-solution` 可写作 $X_t = \alpha_t X_0 + \sqrt{1 - \alpha_t^2}\,\epsilon$，其中 $\epsilon$ 是独立于 $X_0$ 的标准高斯。这个 $X_t$ 的律——即对数据取平均后的核——称为时刻 $t$ 的*边缘分布*（marginal）。大多数论文用另一个字母来写它。它们沿用去噪扩散概率模型（DDPM）:citet:`ho2020denoising`——:numref:`sec_diffusion-gaussian-paths` 的离散时间扩散模型——的记号，把我们的 $\alpha_t^2 = e^{-2\theta t}$ 写作 $\bar{\alpha}_t$。正文如此，我们亦然：

$$
X_t \;=\; \sqrt{\bar{\alpha}_t}\; X_0 \;+\; \sqrt{1 - \bar{\alpha}_t}\;
\epsilon, \qquad \epsilon \sim \mathcal{N}(0, 1)
\textrm{ independent of } X_0 .
$$
:eqlabel:`eq_mdl-sde-vp-marginal`

边缘分布是数据与新噪声的加权混合，权重平方和为一。设数据均值为零、方差为一。对两个独立项取方差得

$$
\textrm{Var}(X_t)
= \bar{\alpha}_t \textrm{Var}(X_0) + (1 - \bar{\alpha}_t)
= \bar{\alpha}_t + (1 - \bar{\alpha}_t) = 1
\qquad \textrm{for all } t.
$$

这就是**方差保持**（variance-preserving, VP）的含义。对方差为一的数据，边缘方差在每个时刻都等于 $1$，而不只在极限中。过程把方差从数据移向噪声——还有 $\bar{\alpha}_t$ 的一份由数据携带，$1 - \bar{\alpha}_t$ 已被噪声替换——而总量不变。这个名字只对方差为一的数据是准确的。对方差为 $s^2$ 的数据，边缘方差会从 $s^2$ 漂移到 $1$（习题 :exref:`ex_mdl-sdes-variance-preservation-exactly`），所以数据的尺度是有影响的。缩放到 $[-1, 1]$ 的图像，如 :numref:`sec_diffusion-denoising` 中那样，方差小于一，而潜在扩散模型则把它们的潜变量重新缩放到约单位方差 :cite:`Rombach.Blattmann.Lorenz.ea.2022`。

方差得到保持，分布的形状却不然。取以概率各 $\tfrac12$ 取 $\pm 1$ 的数据，即抛硬币的结果。它的四阶矩是 $1$，而标准高斯是 $3$；沿过程推进时它爬升为
$\mathbb{E}[X_t^4] = 3 - 2\bar{\alpha}_t^2$，对贯穿示例在 $t = 0.25$ 时为 $2.264$，在 $t = 1$ 时为 $2.963$（同一习题）。硬币变成了一条钟形曲线，而它的方差从未移动。

扩散模型通常让速率随时间变化。基于分数的扩散 :cite:`song2021score` 的 **VP-SDE**

$$
dX = -\tfrac12 \beta(t)\, X \, dt + \sqrt{\beta(t)}\; dW,
$$
:eqlabel:`eq_mdl-sde-vp-sde`

是一个速率为 $\theta(t) = \beta(t)/2$、噪声幅度为 $g(t)^2 = \beta(t)$ 的 OU 过程；贯穿示例就是恒定时间表 $\beta = 2$ 的情形。它在每个瞬间保持 $g^2 = 2\theta$，所以方差沿整个时间表维持在 $1$，其边缘就是 $\bar{\alpha}_t = e^{-\int_0^t \beta(s)\,ds}$ 的 :eqref:`eq_mdl-sde-vp-marginal`（习题 :exref:`ex_mdl-sdes-exact-vp-discretization` 证明其转移是精确高斯的）。这就是 :numref:`sec_diffusion-gaussian-paths` 的方差保持路径，即扩散模型学着去逆转的前向过程。

## 模拟

### Euler–Maruyama 格式
:label:`sec_mdl-euler-maruyama`

大多数 SDE 没有闭式解，所以我们需要模拟。我们的递推式已经展示了怎么做。要在网格 $t_n = n\,\Delta t$ 上模拟 :eqref:`eq_mdl-sde-general`，我们像前向 Euler 处理 ODE 那样（:numref:`sec_mdl-euler-runge-kutta`）把系数冻结在每一步上，再加上由增量形式 :eqref:`eq_mdl-sde-increment` 规定大小的高斯踢动。**Euler–Maruyama** 更新 :cite:`Maruyama.1955` 是

$$
\hat{X}_{n+1} = \hat{X}_n + f(\hat{X}_n, t_n)\,\Delta t
+ g(\hat{X}_n, t_n)\,\sqrt{\Delta t}\;\xi_n,
\qquad \xi_n \sim \mathcal{N}(0, 1) \textrm{ i.i.d.},
$$
:eqlabel:`eq_mdl-sde-em`

其中 $\hat{X}_n$ 近似 $X_{t_n}$，且 $\hat X_0 = X_0$。踢动按 $\sqrt{\Delta t}$ 缩放，因为任何其他指数都会让噪声在极限中消失或爆炸（:numref:`sec_mdl-wiener-process`）；取 $g = 0$ 时，该格式就是前向 Euler。

对 OU 过程，这一步读作

$$
\hat{X}_{n+1} = (1 - \theta\,\Delta t)\,\hat{X}_n + g\sqrt{\Delta t}\;\xi_n
= 0.99\,\hat{X}_n + 0.1414\,\xi_n ,
$$
:eqlabel:`eq_mdl-sde-em-ou`

其中第二种形式是 $\Delta t = h = 0.01$ 时的贯穿示例，也就是我们一直在运行的递推式。

对这个过程我们本可以做得更好。取 $g^2 = 2\theta$，一个区间上的核 :eqref:`eq_mdl-sde-ou-kernel` 是 $\mathcal{N}(e^{-\theta\Delta t}x, 1 - e^{-2\theta\Delta t})$，从中抽样正是 DDPM 的前向步（:numref:`sec_diffusion-gaussian-paths`）
$x_k = \sqrt{1 - \beta_k}\, x_{k-1} + \sqrt{\beta_k}\,\epsilon_k$，其中 $\beta_k = 1 - e^{-2\theta\Delta t}$。因此 DDPM 的步在任意步长下都是精确的，而 Euler–Maruyama 是它的一阶近似。在 $\theta = 1$、$\Delta t = 0.01$ 时，精确步乘以 $e^{-0.01} = 0.99005$，并加上方差为 $\beta_k = 1 - e^{-0.02} = 0.0198$ 的噪声，对照 $0.99$ 与 $0.02$。这两个 $\beta$ 不应混淆。步的 $\beta_k$ 是一步中由噪声替换的方差占比。对 :eqref:`eq_mdl-sde-vp-sde` 中速率 $\beta(t)$ 而言，它约为 $\beta(t)\,\Delta t$，此处是 $0.0198$ 对照 $2 \cdot 0.01$。精确步需要一个线性方程（习题 :exref:`ex_mdl-sdes-exact-vp-discretization`）。一般的漂移没有闭式的转移律，近似格式便是我们所有的一切。

下面的辅助函数为一整批路径实现 :eqref:`eq_mdl-sde-em`。它把增量 $\Delta W$ 作为参数传入，以便两次模拟由同一份噪声驱动。我们立刻就需要这一点：一旦打开噪声，"误差"本身就需要定义，而且有两种。

```{.python .input #sdes-euler-maruyama}
def euler_maruyama(f, g, x0, t, dW):
    """Simulate dX = f dt + g dW on the grid t for a batch of paths."""
    X = np.empty((len(x0), len(t)))
    X[:, 0] = x0
    for k in range(len(t) - 1):
        h = t[k + 1] - t[k]
        X[:, k + 1] = (X[:, k] + f(X[:, k], t[k]) * h
                       + g(X[:, k], t[k]) * dW[:, k])
    return X
```

### 强收敛与弱收敛
:label:`sec_mdl-sde-strong-weak`

模拟出的路径是随机的，真实路径也是。两种误差定义的区别在于比较的对象：路径还是律，正是带实验区分出的那两类陈述。

设 $N = T/\Delta t$ 为步数，使 $\hat{X}_N$ 近似 $X_T$。用同一批布朗增量驱动格式与精确解。**强误差** $\mathbb{E}\,|\hat{X}_N - X_T|$ 度量的是路径层面的跟随：模拟出的轨迹是否跟随由该噪声驱动的真实轨迹？**弱误差** $|\mathbb{E}\,\varphi(\hat{X}_N) - \mathbb{E}\,\varphi(X_T)|$（对光滑检验函数 $\varphi$）只度量时刻 $T$ 的律是否正确。生成模型需要弱精度，因为它只用最终时刻的样本。当路径要跨分辨率耦合时强精度才重要，比如多层蒙特卡洛，它用廉价粗糙路径完成估计的大部分，再用少数昂贵精细路径加以修正（习题 :exref:`ex_mdl-sdes-multilevel-monte-carlo`）。:numref:`fig_mdl-dyn-strong-weak` 把这两种概念并排展示。

![Euler–Maruyama 在贯穿示例上（$X_0=2$，$[0,1]$）的强收敛与弱收敛。左图：一条粗糙路径（$16$ 步，橙色）对照由同一批布朗增量驱动的精细参考路径（$4096$ 步，蓝色）；下方的条带放大了粗糙网格时刻上二者的差距，这正是强误差度量的对象。右图：$20{,}000$ 条路径在两种步长下的末端直方图几乎彼此重合，也与精确律（黑色）重合，尽管在 $16$ 步时方差偏大约 $4\%$。](../img/mdl-dyn-strong-weak.svg)
:label:`fig_mdl-dyn-strong-weak`

若一个格式的强误差至多为 $C\,\Delta t^{p}$，就称它有强阶 $p$；弱阶 $p$ 同理。Euler–Maruyama 的阶是经典的。

**定理（Euler–Maruyama 的阶；叙述而不证明）。** *设 $f$、$g$、$\varphi$ 光滑，满足 :citet:`Kloeden.Platen.1992` 所刻画的增长条件与 $X_0$ 的矩条件。*

1. *Euler–Maruyama 有强阶 $\tfrac12$：
   $\mathbb{E}\,|\hat{X}_N - X_T| \le C\,\Delta t^{1/2}$。*
2. *若噪声是加性的，$g = g(t)$，则强阶为 $1$：
   $\mathbb{E}\,|\hat{X}_N - X_T| \le C\,\Delta t$。*
3. *弱阶为 $1$，加性与乘性噪声皆然：
   $|\mathbb{E}\,\varphi(\hat{X}_N) - \mathbb{E}\,\varphi(X_T)| \le C\,\Delta t$。*

对单步误差的清点可以解释这些指数。这不是证明：它把各步的误差加起来，仿佛每个误差都停在原地，而证明还必须控制后续动力学如何把早期的误差向前传递。

Euler–Maruyama 在一步之内冻结 $g$，但 $g$ 会随路径移动。在步内的时刻 $s$ 处，路径已移动了约 $g\,(W_s - W_{t_n})$，所以那里的噪声系数约为 $g + g\,\partial_x g\,(W_s - W_{t_n})$。格式遗漏的最大项是第二部分关于 $dW$ 的积分，对从 $t_n$ 重新出发的布朗运动 $W_s - W_{t_n}$ 而言它就是 :eqref:`eq_mdl-sde-wdw`：

$$
g\,\partial_x g \int_{t_n}^{t_{n+1}} \left(W_s - W_{t_n}\right) dW_s
= \tfrac12\, g\,\partial_x g\left((\Delta W)^2 - \Delta t\right).
$$

Milstein 格式把这个项放回 :cite:`Milstein.1975`。它的随机因子就是一条一条地看时平方规则的样子：$(\Delta W)^2 = \Delta t$ 在求和中成立，而每一步都偏离一个均值为零、大小为 $\Delta t$ 的量。$N = T/\Delta t$ 步贡献出这类互不相关的项，它们像随机游走一样加成 $\sqrt{N}\,\Delta t = \sqrt{T\,\Delta t}$，也就是阶 $\tfrac12$。

对加性噪声，$\partial_x g = 0$ 移除了这一项。下一个被遗漏的随机项每步大小为 $\Delta t^{3/2}$，加总为 $\sqrt{N}\,\Delta t^{3/2} = O(\Delta t)$；确定性余项同理，$N\,\Delta t^2 = O(\Delta t)$，阶为 $1$。对弱误差，只有均值重要。每个被遗漏的随机项均值为零，一步的偏差是 $\Delta t^2$ 阶，$N$ 步给出 $O(\Delta t)$，与噪声无关。

我们在同一份噪声上测量两个强阶。几何布朗运动（$\mu = \nu = 1$，$X_0 = 1.5$）与其精确解 :eqref:`eq_mdl-sde-gbm` 比较；贯穿示例从 $X_0 = 2$ 出发与 $4096$ 步网格上的参考解比较，因为其精确解 :eqref:`eq_mdl-sde-ou-solution` 中的噪声积分本身也只能在网格上求值。粗糙增量是相邻精细增量之和，所以每个分辨率看到的都是同一条布朗路径。

```{.python .input #sdes-em-strong-order}
T, n_ref, n_em = 1.0, 2**12, 2000
mu_g, nu_g = 1.0, 1.0                        # GBM: multiplicative noise
ou_f, ou_g = lambda x, s: -theta_ou * x, lambda x, s: g_ou
gbm_f, gbm_g = lambda x, s: mu_g * x, lambda x, s: nu_g * x
x0_ou, x0_gbm = np.full(n_em, 2.0), np.full(n_em, 1.5)
dW_f = np.sqrt(T / n_ref) * rng.standard_normal((n_em, n_ref))
t_f = np.linspace(0, T, n_ref + 1)
ou_ref = euler_maruyama(ou_f, ou_g, x0_ou, t_f, dW_f)[:, -1]
gbm_exact = 1.5 * np.exp((mu_g - nu_g**2 / 2) * T + nu_g * dW_f.sum(axis=1))
dts, errs_ou, errs_gbm = [], [], []
for n in [2**k for k in range(3, 9)]:        # 8 to 256 steps
    dW = dW_f.reshape(n_em, n, n_ref // n).sum(axis=2)
    t = np.linspace(0, T, n + 1)
    ou = euler_maruyama(ou_f, ou_g, x0_ou, t, dW)[:, -1]
    gbm = euler_maruyama(gbm_f, gbm_g, x0_gbm, t, dW)[:, -1]
    dts.append(T / n)
    errs_ou.append(np.abs(ou - ou_ref).mean())
    errs_gbm.append(np.abs(gbm - gbm_exact).mean())
print('strong-order slopes:  OU (additive) '
      f'{np.polyfit(np.log(dts), np.log(errs_ou), 1)[0]:.2f},'
      '  GBM (multiplicative) '
      f'{np.polyfit(np.log(dts), np.log(errs_gbm), 1)[0]:.2f}')
d2l.plot(dts, [errs_ou, errs_gbm, np.array(dts), 0.5 * np.sqrt(dts)],
         'step size', 'strong error', xscale='log', yscale='log',
         legend=['OU (additive)', 'GBM (multiplicative)',
                 'slope 1', 'slope 1/2'], figsize=(5, 3))
```

测得的斜率对加性噪声的 OU 过程接近 $1$，对乘性噪声的几何布朗运动接近 $\tfrac12$，正是定理的两个强阶。两条曲线高度不同，因为两个过程的尺度不同。可比的是它们下降的方式：步长每减半，OU 的误差减半，而几何布朗运动的误差约除以 $\sqrt{2}$。

对弱阶，不需要任何抽样。应用于 OU 过程的 Euler–Maruyama 是一个线性高斯递推：若 $\hat{X}_n$ 是高斯的，则 $\hat{X}_{n+1}$ 也是。所以模拟出的边缘分布在每一步都是高斯的，均值与方差为

$$
m_{n+1} = (1 - \theta\,\Delta t)\,m_n,
\qquad
v_{n+1} = (1 - \theta\,\Delta t)^2\, v_n + g^2\,\Delta t .
$$

均值每步乘以 $1 - \theta\Delta t$，而精确解乘以 $e^{-\theta\Delta t}$（$\Delta t = 0.1$ 时是 $0.900$ 对照 $0.905$）。方差递推求和一个几何级数，$v_n = g^2\Delta t\,(1 - a^{2n})/(1 - a^2)$，其中 $a = 1 - \theta\Delta t$、$v_0 = 0$，其极限正是前面找到的不动点 $v_\infty$。从 $X_0 = 2$ 出发、在 $T = 1$ 处对六个步数求这些闭式的值，便得到模拟律的误差，没有任何抽样误差模糊它们的斜率。

```{.python .input #sdes-em-weak-order}
mean_T, var_T = 2 * np.exp(-1), 1 - np.exp(-2)  # exact OU kernel at T = 1
print(f'{"n":>4} {"EM mean":>8} {"EM var":>7}'
      f'   exact {mean_T:.4f}, {var_T:.4f}')
dts, errs = [], []
for n in [10, 20, 40, 80, 160, 320]:
    h = 1 / n
    a_h = 1 - theta_ou * h                   # one-step mean multiplier
    m = 2 * a_h**n                           # EM mean after n steps
    v = g_ou**2 * h * (1 - a_h**(2 * n)) / (1 - a_h**2)   # geometric series
    print(f'{n:4d} {m:8.4f} {v:7.4f}')
    dts.append(h)
    errs.append([abs(m - mean_T), abs(v - var_T)])
s_m, s_v = np.polyfit(np.log(dts), np.log(np.array(errs)), 1)[0]
print(f'weak-order slopes:  mean {s_m:.2f},  variance {s_v:.2f}')
```

在 $10$ 步时，模拟律的均值为 $0.697$、方差为 $0.925$，对照精确的 $0.736$ 与 $0.865$（即前面的核 $\mathcal{N}(0.736,\, 0.930^2)$）；在 $320$ 步时则为 $0.735$ 与 $0.866$。两条拟合斜率都是 $1.01$：步长减半，模拟律的误差减半，即弱阶 $1$。

对几何布朗运动做同样的计算同样得到弱阶 $1$，所以乘性噪声在路径上损失半个阶，在律上分毫无损。一个看起来更精确的格式甚至可能收敛到错误的方程。Heun 方法把噪声系数在一步内取平均，它收敛到的是 Stratonovich 解而不是伊藤解（习题 :exref:`ex_mdl-sdes-ito-versus-stratonovich`）。

模拟产生前向过程的样本，而核给出从单个起点出发的律。生成模型要求更多。数据不是一个点：加噪数据的边缘分布 $p_t$ 是核在所有起点上的平均，而对只能通过样本了解的真实数据，它没有闭式。可是把过程倒着运行将需要 $\log p_t$ 的梯度——对单个起点我们尚能写出这个量——而到目前为止，我们连 $p_t$ 所满足的方程都还没有。

## 小结

前向过程必须忘记起点，这是任何确定性流都做不到的，所以它由噪声驱动。在小步长的极限中存活的噪声大小为 $\sqrt{\Delta t}$，其增量的平方加起来等于流逝的时间，$(dW)^2 = dt$。于是关于 $dW$ 的积分依赖于被积函数的取值点，而伊藤的左端点取法赋予它零均值与等距性 $\mathbb{E}[(\int H\,dW)^2] = \int \mathbb{E}[H^2]\,ds$。出于同样的原因，链式法则多出了修正项 $\tfrac12 g^2 \phi_{xx}\,dt$。借助这些工具，Ornstein–Uhlenbeck 过程 $dX = -\theta X\,dt + g\,dW$ 得到求解：给定起点 $x_0$，它在每个时刻都是高斯的，均值为 $x_0 e^{-\theta t}$、方差为 $\tfrac{g^2}{2\theta}(1 - e^{-2\theta t})$；取 $g^2 = 2\theta$，它就是扩散模型的方差保持前向过程。没有闭式解的方程由 Euler–Maruyama 模拟——Euler 步加一个 $\sqrt{\Delta t}$ 踢动——它对加性噪声以阶 $1$、对乘性噪声以阶 $\tfrac12$ 跟随路径，而对两者都以阶 $1$ 复现律。

## 习题

1. **无穷总变差。** 路径 $x$ 沿分割 $0 = t_0 < t_1 < \cdots < t_n = t$ 的总变差为
   $V_n = \sum_i |x(t_{i+1}) - x(t_i)|$。逐路径积分 $\int H\,dx$ 定义为和 $\sum_i H(s_i)\,\Delta x_i$ 的极限，取值点 $s_i \in [t_i, t_{i+1}]$ 任意；当 $V_n$ 在网格变细时保持有界时，该积分对每个连续 $H$ 都存在。
    1. 令 $x = W$，取 $\Delta t_i = t/n$ 的均匀分割。利用 $\mathbb{E}|\xi| = \sqrt{2/\pi}$（$\xi \sim \mathcal{N}(0, 1)$）计算 $\mathbb{E}[V_n]$ 与 $\textrm{Var}(V_n)$，并得出结论：当 $n \to \infty$ 时 $V_n \to \infty$ 依概率成立。
    1. 设 $x$ 连续且对每个分割有 $V_n \le V$。证明当网格变细时 $\max_i |\Delta x_i| \to 0$，并推出 $\sum_i (\Delta x_i)^2 \le \max_i |\Delta x_i| \cdot V \to 0$：这样的路径二次变差为零。为什么 :eqref:`eq_mdl-sde-qv` 由此给出"布朗路径总变差无界"的第二个证明？
    1. 设 $x$ 连续且总变差有界。证明左端点和 $\sum_i x(t_i)\,\Delta x_i$ 与右端点和 $\sum_i x(t_{i+1})\,\Delta x_i$ 都收敛到 $\tfrac12\left(x(t)^2 - x(0)^2\right)$。与 :numref:`sec_mdl-ito-integral` 中 $x = W$ 的两个极限比较。你的论证中哪一步对布朗路径失效？
   :exlabel:`ex_mdl-sdes-infinite-total-variation`

1. [code] **布朗缩放与离开时刻。**
    1. 对 $c > 0$ 令 $\tilde{W}_t = W_{ct}/\sqrt{c}$。检验 :numref:`sec_mdl-wiener-process` 的性质 1–4，并得出结论：$\tilde{W}$ 是布朗运动。这使得 $\pm\sqrt{\Delta t}$ 游走的哪条性质变得精确？
    1. 设 $\tau_a$ 为 $|W_t|$ 首次达到水平 $a > 0$ 的时刻。利用 (a) 证明 $\tau_a$ 与 $a^2 \tau_1$ 同分布，从而 $\mathbb{E}[\tau_a] = a^2\, \mathbb{E}[\tau_1]$。
    1. 承认 $\mathbb{E}[\tau_1] = 1$（它由 $\mathbb{E}[W_{\tau}^2] = \mathbb{E}[\tau]$ 推出，后者是 :eqref:`eq_mdl-sde-wdw` 与伊藤积分直到停时零均值的推论），模拟 $4{,}000$ 条步方差 $\Delta t = 10^{-3}$ 的高斯步游走，估计 $a = 0.5, 1, 2$ 时的 $\mathbb{E}[\tau_a]$ 并给出蒙特卡洛标准误。这些估计往往略高于 $a^2$，对小的 $a$ 最明显。从离散游走穿越一个水平的方式解释偏差的符号，并说明它如何随 $a$ 与 $\Delta t$ 缩放。
    1. 在正文的实验中，略过半的路径在全部 $500$ 个网格时刻上保持在 $\pm 2\sqrt{t}$ 内。利用 (a) 证明这个比例只依赖于网格时刻的数目 $n$，而不依赖于区间长度。对 $n = 50$、$500$、$5000$ 测量它。$n$ 每增大十倍它按什么因子下降，这对极限 $n \to \infty$ 说明什么？
   :exlabel:`ex_mdl-sdes-brownian-scaling-exit-times`

1. **几何布朗运动与 $-\nu^2/2$ 修正。** 考虑 $dX = \mu X\,dt + \nu X\,dW$（$X_0 > 0$）及其解（由 :eqref:`eq_mdl-sde-gbm` 给出）。
    1. 利用 $\mathbb{E}\big[e^{\lambda Z}\big] = e^{\lambda^2 v/2}$（$Z \sim \mathcal{N}(0, v)$），证明 $\mathbb{E}[X_t] = X_0 e^{\mu t}$ 与 $\mathbb{E}[X_t^2] = X_0^2 e^{(2\mu + \nu^2) t}$。求 $X_t$ 的中位数。
    1. 取 $\mu = 0.1$、$\nu = 0.6$。当 $t \to \infty$ 时，均值、中位数与一条典型路径各发生什么？这些陈述怎么可能同时成立？
    1. 在固定 $\mu > 0$ 下，对哪些 $\nu$ 中位数停止增长？用 `euler_maruyama` 以 $\Delta t = 10^{-2}$ 模拟到 $t = 20$ 的 $100$ 条路径检验 (b) 中参数的条件：有多大比例的路径终点低于 $X_0$，而精确解 :eqref:`eq_mdl-sde-gbm` 预测的比例是多少？

   *改编自 Simo Särkkä 与 Arno Solin,
   [Applied Stochastic Differential Equations](https://users.aalto.fi/~asolin/sde-book/sde-book.pdf)，
   习题 4.3。*
   :exlabel:`ex_mdl-sdes-geometric-brownian-motion-correction`

1. [code] **强阶与 Milstein 修正。** 正如 :numref:`sec_mdl-sde-strong-weak` 所解释的，Euler–Maruyama 遗漏了 Milstein 项
   $\tfrac12 g\,\partial_x g\left((\Delta W)^2 - \Delta t\right)$，
   除非该项消失，否则其强阶为 $\tfrac12$。
    1. 由 :eqref:`eq_mdl-sde-gbm`，$Y = \log X$ 满足一个加性噪声的 SDE。把 `euler_maruyama` 应用于该 SDE，用强阶实验的增量 `dW_f` 与步长，对端点取指数，并对照 `gbm_exact` 度量强误差。解释结果。
    1. 用伊藤引理证明：对 $dX = f(X)\,dt + g(X)\,dW$（$g > 0$），变量 $Y = \psi(X)$（$\psi' = 1/g$）具有单位加性噪声，并求出它的漂移。
    1. Milstein 格式 :cite:`Milstein.1975` 把那一项加进 Euler–Maruyama 步，

       $$\hat X_{n+1} = \hat X_n + f\,\Delta t + g\,\Delta W_n + \tfrac12\, g\,\partial_x g\left((\Delta W_n)^2 - \Delta t\right),$$

       其中 $f$、$g$、$\partial_x g$ 在 $(\hat X_n, t_n)$ 处取值。对强阶实验的几何布朗运动实现它，在同样的增量与步长上度量其强阶斜率。在 $\Delta t = 2^{-8}$ 处它把强误差缩小了多少倍？
   :exlabel:`ex_mdl-sdes-milstein-correction`

1. **方差保持，精确版。** 设 $X_t$ 服从 :eqref:`eq_mdl-sde-vp-marginal`，数据 $X_0$ 均值为零。
    1. 假设数据方差为一，证明 $\mathbb{E}[X_t^4] = 3 + \bar{\alpha}_t^2\left(\mathbb{E}[X_0^4] - 3\right)$。对 Rademacher 数据 $X_0 = \pm 1$ 特化，得到正文的预测 $3 - 2\bar{\alpha}_t^2$。
    1. 超额峰度 $\mathbb{E}[X^4]/\textrm{Var}(X)^2 - 3$ 对每个高斯分布都为零。对 $X_t$ 它以什么速率随 $t$ 衰减？将此速率与条件均值 $\mathbb{E}[X_t \mid X_0]$ 遗忘数据的速率比较。
    1. 改设数据方差为 $s^2$。求 $\textrm{Var}(X_t)$。取 $s = 2$、$\theta = 1$，过程要运行多久 $\textrm{Var}(X_T)$ 才与参考分布 $\mathcal{N}(0, 1)$ 的方差相差不到 $1\%$？
   :exlabel:`ex_mdl-sdes-variance-preservation-exactly`

1. [code] **伊藤对阵 Stratonovich。** ● 关于 $\int_0^t W\,dW$ 的左端点与右端点之和在任何分割上都等于 $W_t^2$（:numref:`sec_mdl-ito-integral`），所以它们的平均为 $\tfrac12 W_t^2$。这类和定义了 Stratonovich 积分 :cite:`Stratonovich.1966`，它满足普通的链式法则。
    1. :numref:`sec_mdl-euler-runge-kutta` 的 Heun 方法可以推广到 SDE，只要把噪声项当作第二条斜率来处理。预估步就是 Euler–Maruyama 步
       $\tilde{X} = \hat X_n + f(\hat X_n)\,\Delta t + g(\hat X_n)\,\Delta W_n$，
       校正步对两个系数取平均：

       $$\hat X_{n+1} = \hat X_n + \tfrac12\left[f(\hat X_n) + f(\tilde{X})\right]\Delta t + \tfrac12\left[g(\hat X_n) + g(\tilde{X})\right]\Delta W_n.$$

       对强阶实验的几何布朗运动实现它，用其增量 `dW_f` 与步长。把它的端点与精确伊藤解 :eqref:`eq_mdl-sde-gbm` 以及 $X_0 \exp(\mu T + \nu W_T)$ 比较。该格式收敛到两者中的哪一个？
    1. 把校正步的噪声项对 $\tilde{X} - \hat X_n$ 展开到一阶，并利用 $(\Delta W_n)^2 \approx \Delta t$ 证明：该格式表现得像一个带有修正漂移的伊藤 SDE 的 Euler–Maruyama。求出那个漂移，并检验它解释了 (a) 中的极限。
    1. 为什么对形如 :eqref:`eq_mdl-sde-template` 的每个 SDE，两种约定给出相同的解？
   :exlabel:`ex_mdl-sdes-ito-versus-stratonovich`

1. **线性 SDE 的精确转移。** ● 考虑线性 SDE
   $dX = -\theta(t) X\,dt + g(t)\,dW$（$\theta$、$g$ 连续），并设 $\Theta(t) = \int_0^t \theta(u)\,du$。
    1. 把伊藤引理应用于 $\phi(x, t) = e^{\Theta(t)} x$，证明：给定 $X_s$，更晚时刻 $t$ 的状态 $X_t$ 是高斯的，均值为 $e^{-(\Theta(t) - \Theta(s))} X_s$，方差为 $\int_s^t e^{-2(\Theta(t) - \Theta(u))}\, g(u)^2\, du$。
    1. 把 (a) 特化到 VP-SDE :eqref:`eq_mdl-sde-vp-sde`，证明任意长度的转移都把单位方差的状态映到单位方差的状态。反过来，对 (a) 的线性 SDE 假设：只要 $\textrm{Var}(X_0) = 1$ 就有 $\textrm{Var}(X_t) = 1$ 对每个 $t \ge 0$ 成立，证明在每个 $t$ 处 $g(t)^2 = 2\,\theta(t)$。
    1. 考虑半线性 SDE
       $dX = \left(-\theta X + q(X)\right)dt + g\,dW$（$\theta, g > 0$ 为常数，$q$ 光滑）。指数 Euler–Maruyama 步在一步长 $\Delta t$ 内把 $q$ 固定在 $q(\hat X_n)$，并按 (a) 的方法精确求解剩下的线性 SDE。写出这一步。证明它与 Euler–Maruyama 步 :eqref:`eq_mdl-sde-em` 在 $\Delta t$ 的一阶下一致，且当 $q$ 为常数时它是精确的。对 $q \equiv 0$，Euler–Maruyama 仅在 $\Delta t < 2/\theta$ 时使均值衰减（:numref:`sec_mdl-stiffness-implicit`）。是什么限制了指数步的步长？
    1. 精确步在任意步长下弱误差为零。VP-SDE 的漂移与扩散的什么性质使精确步成为可能？扩散模型的生成采样器在时间上倒着模拟一个 SDE，其漂移为
       $-\tfrac12\beta(t)\,x - \beta(t)\,\nabla \log p_t(x)$：VP 漂移加上 $\nabla \log p_t$ 的一个倍数，后者是前向边缘分布的*分数*（score），对非高斯数据是 $x$ 的非线性函数。为什么它的步子无法做到精确？扩散采样器的指数积分器 :cite:`Zhang.Chen.2023` 把 (c) 的思想应用于该采样器的确定性对应物——一个漂移包含同样两部分但分数项减半的 ODE（:numref:`sec_mdl-fokker-planck-probability-flow`）。这样的漂移中哪一部分被这一步精确处理，哪一部分被近似？
   :exlabel:`ex_mdl-sdes-exact-vp-discretization`

1. [extended] **多层蒙特卡洛。** ●● 用 Euler–Maruyama 路径取平均来估计 $\mathbb{E}[\varphi(X_T)]$ 有两个误差来源：格式的弱偏差与抽样噪声。多层蒙特卡洛 :cite:`Giles.2008` 通过跨步长耦合路径来降低成本，这是 :numref:`sec_mdl-sde-strong-weak` 点名的强精度的一种用途。全文中，均方强误差 $\mathbb{E}\big[(\hat X_N - X_T)^2\big]^{1/2}$ 与该节的强误差同阶。
    1. 普通蒙特卡洛对 $M$ 条独立路径平均 $\varphi(\hat X_N)$，成本为 $MT/\Delta t$ 步。设弱偏差为 $c_1\,\Delta t$，$\varphi(\hat X_N)$ 的方差为 $v$。证明：在 $M$ 与 $\Delta t$ 的最优选择下，使均方误差低于 $\varepsilon^2$ 的成本是 $\varepsilon^{-3}$ 阶的步数。
    1. 设 $P_l$ 为步长 $h_l = T\,2^{-l}$ 的 Euler–Maruyama 端点的 $\varphi$，并写
       $\mathbb{E}[P_L] = \mathbb{E}[P_0] + \sum_{l=1}^{L}\mathbb{E}[P_l - P_{l-1}]$。
       每一项由 $M_l$ 个独立对估计，其中粗糙路径使用相邻精细增量对的和，如强阶实验中那样。对 Lipschitz 的 $\varphi$，用均方强误差给 $V_l = \textrm{Var}(P_l - P_{l-1})$ 定界。取 $\varphi(x) = x$，预测该实验中 OU 过程与几何布朗运动的 $V_l$ 如何随 $h_l$ 缩放（用其参数）。用 `euler_maruyama` 对 $l = 1, \ldots, 8$ 测量 $V_l$，并在较细的层级上拟合斜率。
    1. 在约束 $\sum_l V_l / M_l \le \varepsilon^2 / 2$ 下，用拉格朗日乘子最小化总成本 $\sum_l M_l / h_l$。选取最细层级 $L$ 使偏差低于 $\varepsilon / \sqrt{2}$。设 $V_l \propto h_l^{r}$，证明：$r = 2$ 时成本为 $\varepsilon^{-2}$ 阶，$r = 1$ 时成本为 $\varepsilon^{-2} (\log \varepsilon)^2$ 阶。
    1. 对强阶实验中几何布朗运动的 $\mathbb{E}[X_T] = X_0 e^{\mu T}$ 实现两个估计器，采用 (c) 的 $M_l$ 与你测得的 $V_l$。对 $\varepsilon \in \{0.2, 0.1, 0.05, 0.02\}$，记录每个估计器使用的总步数，并在若干次重复中检验其误差。把成本乘以 $\varepsilon^2$ 对 $\varepsilon$ 作图。再用习题 :exref:`ex_mdl-sdes-milstein-correction`c 的 Milstein 格式替换 Euler–Maruyama 重复一遍。`euler_maruyama` 会完整存储每条路径，所以要把大的 $M_l$ 分批模拟。
    1. 对不连续的 $\varphi(x) = \mathbf{1}(x > X_0)$ 重复 (b) 的测量。为什么 $V_l$ 衰减得更慢，更慢的衰减对成本有何影响？
   :exlabel:`ex_mdl-sdes-multilevel-monte-carlo`

[Discussions](https://d2l.discourse.group/t/36838)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §38.4]{.kicker}

随机微分方程、布朗运动与伊藤引理<br>**维纳过程 · 二次变差 (dW)² = dt · 伊藤积分与等距 · 伊藤引理 · Ornstein–Uhlenbeck**
:::
:::

::: {.slide title="把任意起点变为 N(0, 1) 的一条递推式"}
[Motivation]{.kicker}

从 $x_0 = 2$ 的 10,000 个副本出发，迭代 $x_{k+1} = 0.99\,x_k + \sqrt{0.02}\,\xi_k$（$\xi_k \sim \mathcal{N}(0, 1)$，$h = 0.01$，$t = kh$）。到 400 步时，$x_0 = 2$ 的一切痕迹都消失在 $\mathcal{N}(0, 1)$ 中：

@!sdes-ou-cloud

::: {.d2l-note .warn}
**为什么是 $\sqrt{h}$ 而不是 $h$？** 在一步 $h = 0.01$ 内，确定性衰减 $0.99 = 1 - h$ 对 $x$ 的改变量为 $O(h)$，但噪声踢动 $\sqrt{2h} = \sqrt{0.02} \approx 0.141$ 的大小是 $O(\sqrt{h})$。它的**平方**是 $O(h)$，这破坏了普通链式法则。
:::
:::

::: {.slide title="为什么确定性流无法忘记起点"}
[Forward Noising Processes]{.kicker}

生成式扩散模型需要一个把**每个**数据分布 $p_0 = p_{\text{data}}$ 都映到同一个可处理先验 $p_T \approx \mathcal{N}(\mathbf{0}, \mathbf{I})$ 的前向过程。可逆 ODE 流 $\Phi_T$ 做不到这一点（若 $\Phi_T$ 把两个律 $p \ne q$ 映到同一个律，应用 $\Phi_T^{-1}$ 就会迫使 $p = q$）：

![](../img/mdl-dyn-sde-paths.svg)

- **只有漂移（$\dot{x} = -x$）：** 把 $x_0 = \pm 2$ 塌缩到点质量 $0$（$t=3$ 时 $\pm 0.0996$），不是高斯。
- **只有噪声（$dX = \sqrt{2}\,dW$）：** 每个起点扩散为 $\mathcal{N}(x_0, 2t)$（**方差爆炸**）；一旦 $\sqrt{2t} \gg |x_0|$ 便可用，但没有平稳极限。
- **漂移加噪声（$dX = -X\,dt + \sqrt{2}\,dW$）：** 均值衰减与噪声注入在平稳律 $\mathcal{N}(0, 1)$ 处平衡（$t = 3$ 时 $\mathcal{N}(\pm 0.0996, 0.9975)$）。
:::

::: {.slide title="从随机游走到 √Δt 缩放律"}
[Constructing Brownian Motion]{.kicker}

::: {.cols .vc}
::: {.col}
经过 $k = t/\Delta t$ 个大小为 $\pm c(\Delta t)^a$ 的独立步子，时刻 $t$ 的总方差按以下方式缩放：

$$\operatorname{Var}\!\left(W_t^{(\Delta t)}\right) = \frac{t}{\Delta t} \cdot c^2 (\Delta t)^{2a} = c^2 t\,(\Delta t)^{2a - 1}$$

- **唯一的临界指数（$a = 1/2$）：** 若 $a > 1/2$，方差在 $\Delta t \to 0$ 时消失；若 $a < 1/2$，它爆炸到 $\infty$。只有 $\pm\sqrt{\Delta t}$ 的步子在极限 $W_t \sim \mathcal{N}(0, t)$ 中存活。
:::

::: {.col .fig}
@fig:ch38-dyn-sqrt-dt-scaling-window
:::
:::
:::

::: {.slide title="维纳过程：公理、协方差与粗糙性"}
[Brownian Motion]{.kicker}

连续时间极限 $W_t$（**布朗运动**或**维纳过程**）由四条公理刻画：(1) $W_0 = 0$；(2) **独立增量** $W_t - W_s$（$s < t$）；(3) **高斯增量** $W_t - W_s \sim \mathcal{N}(0, t - s)$；(4) **样本路径连续**。

::: {.cols .vc}
::: {.col}
- **精确增量配方：** 在任意区间 $\Delta t$ 上，
  $$\Delta W = W_{t + \Delta t} - W_t = \sqrt{\Delta t}\,\xi, \quad \xi \sim \mathcal{N}(0, 1)$$
- **两点协方差：** 对 $s \le t$，写 $W_t = W_s + (W_t - W_s)$ 给出 $\operatorname{Cov}(W_s, W_t) = \mathbb{E}[W_s^2] = \min(s, t)$。
- **处处不可微的路径：** 差商在 $\Delta t \to 0$ 时爆炸：
  $$\left|\frac{\Delta W}{\Delta t}\right| = \frac{|\xi|}{\sqrt{\Delta t}} \;\xrightarrow{\Delta t \to 0}\; \infty$$
:::

::: {.col .fig}
![](../img/mdl-dyn-brownian-paths.svg)
:::
:::
:::

::: {.slide title="逐点边缘分布对阵逐路径包络"}
[Simulating Brownian Paths]{.kicker}

在任一固定时刻 $t$，$W_t \sim \mathcal{N}(0, t)$ 以 $95.4\%$ 的概率落在 $\pm 2\sqrt{t}$ 的两倍标准差包络内。$20{,}000$ 条模拟路径中有多大比例在 $[0, 1]$ 上**所有**网格时刻都保持在 $\pm 2\sqrt{t}$ 内？

@!sdes-brownian-paths

::: {.d2l-note}
**逐点律对阵逐路径律：** 每多一个检查时刻，一条锯齿状路径就多一次越界的机会（50 个时刻有 $70\%$ 保持在内，500 个时刻 $54\%$，而连续时间下为 $0\%$，因为布朗路径在 $t = 0$ 附近无穷次穿越 $\pm 2\sqrt{t}$）。
:::
:::

::: {.slide title="布朗运动的二次变差：(dW)² = dt"}
[Foundation of Itô Calculus]{.kicker}

把 $[0, t]$ 分割为 $0 = t_0 < t_1 < \cdots < t_n = t$，网格粗细 $h_{\max} = \max_i \Delta t_i$。对光滑路径 $|x'(t)| \le M$，平方增量之和消失（$\sum_i (\Delta x_i)^2 \le M^2 h_{\max} t \to 0$）。对布朗运动，随机的和收敛到确定性的时间 $t$：

::: {.cols .vc}
::: {.col}
- **均值等于流逝时间：** 由 $\Delta W_i \sim \mathcal{N}(0, \Delta t_i)$，
  $$\mathbb{E}[Q_n] = \sum_{i=0}^{n-1} \mathbb{E}\!\left[(\Delta W_i)^2\right] = \sum_{i=0}^{n-1} \Delta t_i = t$$
- **方差按 $O(h_{\max})$ 消失：** 利用 $\mathbb{E}[\xi^4] = 3$，$\operatorname{Var}((\Delta W_i)^2) = 2\Delta t_i^2$，由独立性：
  $$\mathbb{E}\!\left[(Q_n - t)^2\right] = \operatorname{Var}(Q_n) = 2\sum_{i=0}^{n-1} \Delta t_i^2 \le 2h_{\max}t \to 0$$
:::

::: {.col .fig}
![](../img/mdl-dyn-qv-convergence.svg)
:::
:::
:::

::: {.slide title="在单条路径上度量二次变差"}
[Numerical Verification]{.kicker}

把 $[0, 1]$ 上的一条布朗实现放到 $n = 16$ 直至 $2^{18}$ 个区间的子网格上观察，确认 $\sum_{i=0}^{n-1} (\Delta W_i)^2 \to 1$（标准差 $\sqrt{2/n}$），而 $\sum (\Delta \sin 2\pi t_i)^2 \approx 2\pi^2 / n \to 0$：

@!sdes-quadratic-variation

::: {.d2l-note .rule}
**伊藤乘法表：** 在随机微分中，布朗增量的平方在一阶下存活，而更高的乘积消失：
$$(dW)^2 = dt, \qquad dW\,dt = 0, \qquad (dt)^2 = 0$$
:::
:::

::: {.slide title="黎曼和为何在随机积分上产生分歧"}
[The Evaluation-Point Dilemma]{.kicker}

对光滑曲线，左端点与右端点黎曼和收敛到同一个积分。对 $\int_0^t W_s\,dW_s$，二者的差正是二次变差：

$$\sum_{i=0}^{n-1} W_{t_{i+1}}\,\Delta W_i - \sum_{i=0}^{n-1} W_{t_i}\,\Delta W_i = \sum_{i=0}^{n-1} (\Delta W_i)^2 \;\xrightarrow{L^2}\; t$$

@!sdes-left-right-sums

- **两个不同的极限：** 因为左右近似之和会伸缩（$\sum_i (W_{t_{i+1}} + W_{t_i})\Delta W_i = \sum_i (W_{t_{i+1}}^2 - W_{t_i}^2) = W_t^2$），左端点和收敛到 $\frac{1}{2}(W_t^2 - t)$，而右端点和收敛到 $\frac{1}{2}(W_t^2 + t)$。
:::

::: {.slide title="伊藤积分与伊藤等距"}
[Stochastic Integration]{.kicker}

::: {.cols .vc}
::: {.col}
**伊藤积分**在**左端点** $t_i$ 取 $H_s$ 的值，所以 $H_i$ 独立于未来的踢动 $\Delta W_i = W_{t_{i+1}} - W_{t_i}$：

$$\mathbb{E}\!\left[\int_0^t H_s\,dW_s\right] = 0, \qquad \mathbb{E}\!\left[\left(\int_0^t H_s\,dW_s\right)^{\!2}\right] = \int_0^t \mathbb{E}\!\left[H_s^2\right]ds$$

- **鞅性质与伊藤等距：** 左端点取值保证零均值，并在平方展开时消去所有 $i < j$ 的交叉项。
:::

::: {.col .fig}
@fig:ch38-dyn-ito-isometry-martingale
:::
:::
:::

::: {.slide title="伊藤随机微分方程：漂移与噪声"}
[Anatomy of an SDE]{.kicker}

**伊藤随机微分方程（SDE）**把确定性的速度箭头与随机的布朗踢动结合起来：

$$dX = f(X, t)\,dt + g(X, t)\,dW \quad \Longleftrightarrow \quad X_t = X_0 + \int_0^t f(X_s, s)\,ds + \int_0^t g(X_s, s)\,dW_s$$

- **漂移 $f(X, t)$：** 短区间上的条件平均速度，$\mathbb{E}[dX \mid X_t] = f(X_t, t)\,dt$。
- **扩散 $g(X, t)$：** 决定局部方差注入速率的噪声幅度，$\operatorname{Var}(dX \mid X_t) = g(X_t, t)^2\,dt$。
- **加性对阵乘性噪声：**
  - **加性噪声（$g = g(t)$)：** 噪声幅度只依赖时间（所有标准扩散模型都采用）。
  - **乘性噪声（$g = g(X, t)$)：** 噪幅随状态缩放（如几何布朗运动 $g(X) = \nu X$）。
:::

::: {.slide title="普通链式法则为何失效：Jensen 差距"}
[Geometric Intuition for Itô's Lemma]{.kicker}

普通链式法则预测 $d(W_t^2) = 2W_t\,dW_t$，其积分为 $\int_0^t 2W_s\,dW_s = W_t^2 - t$，缺失了 $+t$ 项。抛硬币游走的一步说明为什么任何弯曲的函数 $\phi(x)$ 都会从对称噪声中获得一个确定性漂移：

::: {.cols .vc}
::: {.col}
- **凸曲线上的对称踢动：** 从 $x$ 出发，步子 $\pm\sqrt{\Delta t}$ 以各 $\frac{1}{2}$ 的概率落在 $x + \sqrt{\Delta t}$ 或 $x - \sqrt{\Delta t}$。
- **二阶 Jensen 差距：** 对 $\phi(x) = x^2$（$\phi''(x) = 2$），步后的平均值为：
  $$\frac{1}{2}\left[(x + \sqrt{\Delta t})^2 + (x - \sqrt{\Delta t})^2\right] = x^2 + \Delta t = \phi(x) + \frac{1}{2}\phi''(x)\,\Delta t$$
- **不消失的速率：** 由于 $(\Delta W)^2 \approx \Delta t$，曲率收益 $+\frac{1}{2}\phi''(x)$ 在单位时间内于 $\Delta t \to 0$ 极限中存活。
:::

::: {.col .fig}
![](../img/mdl-dyn-ito-jensen.svg)
:::
:::
:::

::: {.slide title="定理：伊藤引理（随机链式法则）"}
[Core Theorem]{.kicker}

::: {.cols .vc}
::: {.col}
把 $\phi(X_t, t)$ 对 $dX = f\,dt + g\,dW$ 展开到二阶，并应用 $(dX)^2 = g^2(dW)^2 = g^2\,dt$，得到**伊藤引理**：

$$d\phi(X_t, t) = \left(\phi_t + f\,\phi_x + \frac{1}{2}g^2\,\phi_{xx}\right)dt + g\,\phi_x\,dW_t$$

- **多维各向同性形式（$\mathbb{R}^d$）：** $d\phi = (\partial_t\phi + \nabla\phi\cdot\mathbf{f} + \tfrac12 g(t)^2\Delta\phi)\,dt + g(t)\nabla\phi\cdot d\mathbf{W}_t$，其中 $\tfrac12 g^2\Delta\phi$ 是伊藤曲率修正。
:::

::: {.col .fig}
@fig:ch38-dyn-ito-lemma-expansion
:::
:::
:::

::: {.slide title="看着伊藤修正沿一条路径累积"}
[Numerical Verification of Itô's Lemma]{.kicker}

取 $X_t = W_t$（$f = 0, g = 1$）与 $\phi(x) = x^2$，伊藤引理给出 $d(W_t^2) = 2W_t\,dW_t + dt$，所以沿每一条单独路径都有 $W_t^2 - \int_0^t 2W_s\,dW_s = t$ 确定性地成立：

::: {.cols .vc}
::: {.col}
@!sdes-ito-correction[out=1]

::: {.d2l-note}
朴素链式法则曲线 $\int_0^t 2W_s\,dW_s$ 下垂在 $W_t^2$ 之下，差距正是运行中的二次变差 $\sum (\Delta W_i)^2 \approx t$；加上 $+t$ 便恢复逐路径的精确吻合。
:::
:::

::: {.col .fig}
@!sdes-ito-correction[out=2]
:::
:::
:::

::: {.slide title="演练应用：几何布朗运动"}
[Multiplicative Noise & Concave Drift Shift]{.kicker}

SDE $dX_t = \mu X_t\,dt + \nu X_t\,dW_t$（$X_0 > 0$）建模一个正的量，其噪声幅度 $g(X) = \nu X$ 正比于当前水平（**乘性噪声**）：

- **经伊藤引理做对数变换：** 把伊藤引理应用于 $\phi(x) = \log x$（$\phi'(x) = \frac{1}{x}$，$\phi''(x) = -\frac{1}{x^2}$）：
  $$d\log X_t = \frac{1}{X_t}\,dX_t + \frac{1}{2}\left(-\frac{1}{X_t^2}\right)(\nu^2 X_t^2)\,dt = \left(\mu - \frac{1}{2}\nu^2\right)dt + \nu\,dW_t$$
- **精确闭式解：** 从 $0$ 积分到 $t$ 再取指数得：
  $$X_t = X_0 \exp\!\left(\left(\mu - \frac{1}{2}\nu^2\right)t + \nu W_t\right)$$
- **均值与中位数的分歧：** 因为 $\log x$ 严格凹（$\phi'' < 0$），对称噪声把中位数增长率拖慢到 $\mu - \frac{1}{2}\nu^2$，尽管期望仍按漂移速率增长：$\mathbb{E}[X_t] = X_0 e^{\mu t}$。
:::

::: {.slide title="Ornstein–Uhlenbeck 过程与均值回归"}
[The Canonical Diffusion Process]{.kicker}

给线性衰减方程 $\dot{x} = -\theta x$（$\theta > 0$）加上幅度恒定的布朗噪声 $g\,dW$，得到 **Ornstein–Uhlenbeck（OU）过程**：

$$dX_t = -\theta X_t\,dt + g\,dW_t$$

::: {.cols .vc}
::: {.col}
- **经积分因子求精确解：** 把伊藤引理应用于 $\phi(x, t) = e^{\theta t}x$。由于 $\phi$ 对 $x$ 线性（$\phi_{xx} = 0$），伊藤修正**为零**：
  $$d\!\left(e^{\theta t}X_t\right) = \theta e^{\theta t}X_t\,dt + e^{\theta t}(-\theta X_t\,dt + g\,dW_t) = g\,e^{\theta t}\,dW_t$$
- **消退记忆积分：** 从 $0$ 积分到 $t$ 得：
  $$X_t = X_0\,e^{-\theta t} + g\int_0^t e^{-\theta(t-s)}\,dW_s$$
:::

::: {.col .fig}
![](../img/mdl-dyn-ou-mean-reversion.svg)
:::
:::
:::

::: {.slide title="闭式 OU 高斯核与平稳律"}
[Transition Kernel]{.kicker}

由于被积函数 $e^{-\theta(t-s)}$ 是确定性的，$\int_0^t e^{-\theta(t-s)}\,dW_s$ 是一个高斯随机变量，其均值为 $0$、方差直接由**伊藤等距**给出：

$$\operatorname{Var}(X_t \mid X_0 = x_0) = g^2 \int_0^t e^{-2\theta(t-s)}\,ds = \frac{g^2}{2\theta}\left(1 - e^{-2\theta t}\right)$$

::: {.d2l-note .rule}
**命题（OU 转移核）：** 给定 $X_0 = x_0$，任意时刻 $t > 0$ 的状态都是精确高斯：
$$X_t \mid X_0 = x_0 \;\sim\; \mathcal{N}\!\left(\alpha_t x_0,\; \sigma_t^2\right), \qquad \alpha_t = e^{-\theta t}, \qquad \sigma_t^2 = \frac{g^2}{2\theta}\left(1 - e^{-2\theta t}\right)$$
:::

- **平稳分布（$t \to \infty$）：** 过了弛豫时间 $1/\theta$ 的几倍之后，均值 $x_0 e^{-\theta t} \to 0$，方差饱和于 $\sigma_\infty^2 = \frac{g^2}{2\theta}$，于是从每个起始状态 $x_0$ 都有 $X_t \to \mathcal{N}\!\left(0, \frac{g^2}{2\theta}\right)$。
:::

::: {.slide title="方差保持归一化与 VP-SDE"}
[Foundation of DDPM]{.kicker}

选取 $g^2 = 2\theta$ 把平稳方差固定为 $\frac{g^2}{2\theta} = 1$，并通过 $\sigma_t^2 = 1 - \alpha_t^2$ 把噪声方差直接与信号衰减绑定。记 $\bar{\alpha}_t = \alpha_t^2 = e^{-2\theta t}$（DDPM 记号）：

$$X_t = \sqrt{\bar{\alpha}_t}\,X_0 + \sqrt{1 - \bar{\alpha}_t}\,\epsilon, \qquad \epsilon \sim \mathcal{N}(0, 1) \text{ independent of } X_0$$

- **为什么叫方差保持（VP）：** 若数据分布 $X_0$ 均值为 $0$、方差为单位 $\operatorname{Var}(X_0) = 1$，则在**每个**时刻 $t \ge 0$：
  $$\operatorname{Var}(X_t) = \bar{\alpha}_t \operatorname{Var}(X_0) + (1 - \bar{\alpha}_t) = \bar{\alpha}_t + 1 - \bar{\alpha}_t = 1$$
- **形状的重塑：** 高阶矩仍演化为高斯——对 Rademacher 数据 $X_0 \in \{\pm 1\}$，四阶矩从 $\mathbb{E}[X_0^4] = 1$ 平滑爬升到 $\mathbb{E}[X_t^4] = 3 - 2\bar{\alpha}_t^2 \to 3$。
- **随时间变化的时间表（VP-SDE）：** 让速率 $\beta(t) = 2\theta(t) = g(t)^2$ 随时间增长，得 $dX = -\frac{1}{2}\beta(t)X\,dt + \sqrt{\beta(t)}\,dW$，其边缘的 $\bar{\alpha}_t = \exp\!\big(-\int_0^t \beta(s)\,ds\big)$。
:::

::: {.slide title="模拟 SDE：Euler–Maruyama 对阵精确转移"}
[Numerical SDE Schemes]{.kicker}

::: {.cols .vc}
::: {.col}
**Euler–Maruyama** 把 $f$ 与 $g$ 冻结在每步 $\Delta t$ 的起点，并注入一个 $\sqrt{\Delta t}$ 的高斯踢动：

$$\hat{X}_{n+1} = \hat{X}_n + f(\hat{X}_n, t_n)\,\Delta t + g(\hat{X}_n, t_n)\sqrt{\Delta t}\,\xi_n$$

- **精确 OU 对阵 Euler–Maruyama（$\theta = 1, g = \sqrt{2}, \Delta t = 0.01$）：** 精确 DDPM 步使用 $a = e^{-\theta\Delta t}$ 与 $b = 1 - e^{-2\theta\Delta t}$（$v_\infty = 1.000$），而 Euler–Maruyama 的 $1 - \theta\Delta t$ 使 $v_\infty = 1.005$ 膨胀（偏差 $+0.5\%$）。
:::

::: {.col .fig}
@fig:ch38-dyn-ou-em-vs-exact
:::
:::
:::

::: {.slide title="用共享噪声实现批量 Euler–Maruyama"}
[Clean SDE Simulator]{.kicker}

把布朗增量 `dW` 作为显式参数传入，可以在度量强路径收敛时用**完全相同的噪声实现**驱动粗糙与精细时间网格：

@sdes-euler-maruyama

- **Milstein 高阶修正（$p_{\text{strong}} = 1$）：** 把被遗漏的步内扩散积分 $\frac{1}{2}g(\hat{X}_n)\,\partial_x g(\hat{X}_n)\big((\Delta W_n)^2 - \Delta t\big)$ 加进 Euler–Maruyama 更新，即使对乘性噪声也能恢复强阶 $1$。
:::

::: {.slide title="强路径误差对阵弱分布误差"}
[Two Notions of Convergence]{.kicker}

由于 SDE 的解是随机变量，数值精度既可以按模拟路径对 $W_t$ 特定实现的跟随程度衡量，也可以按时刻 $T$ 的直方图与真实边缘律的吻合程度衡量：

![](../img/mdl-dyn-strong-weak.svg)

- **强误差（$\mathbb{E}\,|\hat{X}_N - X_T| \le C\,\Delta t^p$）：** 用**完全相同的布朗路径** $W_t$ 耦合粗糙与精细运行。多层蒙特卡洛所需。
- **弱误差（$|\mathbb{E}\,\varphi(\hat{X}_N) - \mathbb{E}\,\varphi(X_T)| \le C\,\Delta t^p$）：** 跨独立噪声抽样比较时刻 $T$ 的期望/直方图。**生成式扩散采样器只需要弱收敛。**
:::

::: {.slide title="强阶：加性对阵乘性噪声"}
[Pathwise Convergence]{.kicker}

为什么 Euler–Maruyama 在加性噪声的 OU 过程上达到强阶 $p = 1$，而在乘性噪声的几何布朗运动（$g(X) = \nu X$）上降到强阶 $p = 1/2$？

::: {.cols .vc}
::: {.col}
- **被遗漏的 Milstein 项：** 冻结 $g(X)$ 遗漏了它的步内变化 $g(X_s) - g(X_{t_n}) \approx g\,\partial_x g\,(W_s - W_{t_n})$，其在 $[t_n, t_{n+1}]$ 上的伊藤积分为：
  $$g\,\partial_x g \int_{t_n}^{t_{n+1}} (W_s - W_{t_n})\,dW_s = \frac{1}{2}g\,\partial_x g\left((\Delta W_n)^2 - \Delta t\right)$$
- **步误差的随机游走：** 每步遗漏一个大小为 $O(\Delta t)$ 的零均值误差；$N = T/\Delta t$ 个独立误差求和得 $\sqrt{N}\,\Delta t = O(\Delta t^{1/2})$，除非 $\partial_x g = 0$（加性噪声，此时强阶为 $O(\Delta t)$）。
:::

::: {.col .fig}
@!sdes-em-strong-order
:::
:::
:::

::: {.slide title="经精确矩递推度量弱阶 1"}
[Distributional Convergence]{.kicker}

由于每个被遗漏的随机项都**均值为零**，Euler–Maruyama 的单步分布偏差为 $O(\Delta t^2)$，在 $N = T/\Delta t$ 步上累积为**弱阶 $1$**（$O(\Delta t)$），对加性与乘性噪声皆然：

@!sdes-em-weak-order

::: {.d2l-note .warn}
**伊藤对阵 Stratonovich 的陷阱：** 朴素的高阶 ODE 求解器不能直接插入乘性 SDE——把 Heun 预估-校正法应用于 $g(X)$ 会对左右端点取平均，收敛到 **Stratonovich** 解 $X_0 e^{\mu T + \nu W_T}$ 而不是伊藤解 $X_0 e^{(\mu - \nu^2/2)T + \nu W_T}$。
:::
:::

::: {.slide title="概念自测：伊藤微积分与 Ornstein–Uhlenbeck"}
[Concept Check]{.kicker}

解出以下三道随机微积分题目：

1. **伊藤引理用于三次函数：** 对标准布朗运动 $W_t$，计算随机微分 $d(W_t^3)$，并求 $\mathbb{E}[W_t^3]$ 与 $\mathbb{E}[W_t^2]$。
2. **平稳方差：** 考虑从 $X_0 = 5$ 出发的 OU 过程 $dX_t = -3X_t\,dt + \sqrt{3}\,dW_t$。当 $t \to \infty$ 时它的极限分布是什么？
3. **强阶对阵弱阶：** 在乘性噪声的 SDE 上，若把 Euler–Maruyama 的步长缩为原来的四分之一 $\Delta t \to \Delta t / 4$，**强误差**按什么因子缩小，**弱误差**按什么因子缩小？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 由 $\phi(x) = x^3$，$\phi' = 3x^2$，$\phi'' = 6x$，故 $d(W_t^3) = 3W_t^2\,dW_t + \frac{1}{2}(1)^2(6W_t)\,dt = 3W_t^2\,dW_t + 3W_t\,dt$。由对称性 $\mathbb{E}[W_t^3] = 0$，而 $d(W_t^2) = 2W_t\,dW_t + dt \implies \mathbb{E}[W_t^2] = t$。
2. 由 $\theta = 3$ 与 $g^2 = 3$，平稳分布为 $\mathcal{N}\!\left(0, \frac{g^2}{2\theta}\right) = \mathcal{N}\!\left(0, \frac{1}{2}\right)$。
3. 强误差（阶 $1/2$）缩小 $4^{1/2} = 2$ 倍；弱误差（阶 $1$）缩小 $4^1 = 4$ 倍。
:::
:::

::: {.slide title="总结：布朗运动、伊藤微积分与 SDE"}
[Key Takeaways]{.kicker}

| 概念 | 数学公式 | 在扩散与随机建模中的作用 |
| :--- | :--- | :--- |
| **布朗增量** | $\Delta W = W_{t+\Delta t} - W_t = \sqrt{\Delta t}\,\xi$, $\xi \sim \mathcal{N}(0, 1)$ | 唯一具有有限、非零方差 $\operatorname{Var}(W_t) = t$ 的缩放 |
| **二次变差** | $\sum_i (\Delta W_i)^2 \to t$ in $L^2$ $\iff (dW)^2 = dt$ | 使二阶泰勒项在 $dt$ 阶上存活 |
| **伊藤积分与等距** | $\mathbb{E}\!\left[\int_0^t H_s\,dW_s\right] = 0$, $\mathbb{E}\!\left[\left(\int_0^t H_s\,dW_s\right)^2\right] = \int_0^t \mathbb{E}[H_s^2]\,ds$ | 左端点取值保持零均值并可计算方差 |
| **伊藤引理** | $d\phi = (\phi_t + f\phi_x + \frac{1}{2}g^2\phi_{xx})\,dt + g\phi_x\,dW$ | 随机链式法则；在 $\mathbb{R}^d$ 中生成拉普拉斯算子 $\frac{1}{2}g^2\Delta\phi$ |
| **OU / VP-SDE 核** | $X_t \mid X_0 \sim \mathcal{N}(\sqrt{\bar{\alpha}_t}X_0, (1-\bar{\alpha}_t)\mathbf{I})$（$g^2 = 2\theta$） | 一次高斯抽样即闭式加噪到 $\mathcal{N}(\mathbf{0}, \mathbf{I})$ |
| **Euler–Maruyama** | $\hat{X}_{n+1} = \hat{X}_n + f\Delta t + g\sqrt{\Delta t}\,\xi_n$ | 强阶 $1$（加性）或 $1/2$（乘性）；弱阶 $1$ |
:::
