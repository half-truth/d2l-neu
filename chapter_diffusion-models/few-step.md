# 少步生成
:label:`sec_diffusion-few-step`

扩散模型通过反复调用网络来绘制样本。
:numref:`sec_diffusion-samplers` 的采样器把祖先链的上千次调用
降到了约五十次，:numref:`sec_diffusion-latent` 的潜变量模型让每次调用更便宜，但
五十次仍然是五十次，而 GAN 的生成器（:numref:`chap_gans`）只需要一次。
为什么不迈一大步？它行不通，而且不是网络不够好：即便
有精确的速度场，概率流 ODE 的一步欧拉步也会
把每个起点送到数据的均值
（:numref:`sec_diffusion-integration`）。对三个团块的混合分布，
那个点落在团块之间，
而那里并没有数据。

速度告诉采样器往哪个方向走；而一步还需要知道
终点在哪。于是让网络学习 ODE 的解，
而不是它的右端项——把某一时刻的点映射到其轨迹
在更早时刻的位置。:citet:`Song.Dhariwal.Chen.ea.2023` 通过蒸馏
一个已训练的扩散模型（即*教师*）到新网络（即*学生*），学会了直达数据的跳跃，
并把学生称为*一致性模型*。:citet:`Geng.Deng.Bai.ea.2025` 仅从数据出发学习任意
区间上的跳跃，并把该方法称为 *MeanFlow*。训练仍然是
单个网络的回归，相同的噪声总是给出相同的
样本，因此可以把学生与教师逐张图像比较。
:numref:`sec_gan_beyond` 则转而用判别器训练一步生成器；
我们在本章末尾回到这条路线。首先看看一步与
少数几步欧拉步哪里出错，然后为两种方法推导同一个损失，并在
贯穿全章的示例和 Fashion-MNIST 上
训练学生。

```{.python .input #few-step-few-step-generation}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #few-step-few-step-generation}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #few-step-few-step-generation-2}
%%tab pytorch
import copy
```

```{.python .input #few-step-few-step-generation-1}
%%tab pytorch
torch.set_float32_matmul_precision('high')  # tf32 matmuls on tensor cores
```

## 长的欧拉步

在精确的速度场上，长欧拉步只犯一个错误：轨迹弯曲时它却沿着
切线走。在 $t = 1$ 处这个错误达到最大：
从每个起点出发，速度都指向数据均值，长度为 1 的一步
就落在那里（:numref:`sec_diffusion-integration`）。后续的步从已经开始选定某个团块的点出发，瞄准得更准，
但每一步仍然横切曲线。

### 精确速度场上的欧拉步

:numref:`sec_diffusion-integration` 展示了一步、十步和一百步；
两步和四步又如何？`mix.velocity` 计算混合分布的精确速度场，
`d2l.make_pred` 把它变成 `d2l.ode_sample` 所积分的预测器，
我们从同样的 20,000 个高斯起点出发，用 1、2、4 和 10 步运行欧拉法。
两步和四步这两行，是本节中学生必须超越的
基准。

```{.python .input #few-step-the-average-where-the-data-are-not}
%%tab pytorch
device = d2l.try_gpu()
mix = d2l.GaussianMixture.three_modes(device)
lin = d2l.GaussianPath.linear()
pred_exact = d2l.make_pred(mix.velocity, lin, 'velocity')
torch.manual_seed(0)
z = torch.randn(20_000, 2, device=device)
euler = {n: d2l.ode_sample(pred_exact, z, lin.sigma_bars(n))
         for n in (1, 2, 4, 10)}
for n, x in euler.items():
    s = mix.summary(x)
    print(f'{n:2d} Euler steps: weights {s["weights"]}, '
          f'stray {s["stray"]:.1%}')
d2l.scatter_panels([x[:2000] for x in euler.values()],
                   [f'{n} steps' for n in euler], data=mix.sample(2000),
                   size=2.4);
```

```{.python .input #few-step-the-average-where-the-data-are-not}
%%tab jax
mix = d2l.GaussianMixture.three_modes()
lin = d2l.GaussianPath.linear()
pred_exact = d2l.make_pred(mix.velocity, lin, 'velocity')
z = jax.random.normal(jax.random.key(0), (20_000, 2))
euler = {n: d2l.ode_sample(pred_exact, z, lin.sigma_bars(n))
         for n in (1, 2, 4, 10)}
for n, x in euler.items():
    s = mix.summary(x)
    print(f'{n:2d} Euler steps: weights {s["weights"]}, '
          f'stray {s["stray"]:.1%}')
d2l.scatter_panels([x[:2000] for x in euler.values()],
                   [f'{n} steps' for n in euler],
                   data=mix.sample(jax.random.key(1), 2000), size=2.4);
```

一步把所有样本都放在均值 $(-0.5, -0.7)$ 上，`summary`
将其计为游离样本并归入最近的团块，也就是最重的那个：
因此权重为 1/0/0。两步能到达各团块，但仍有约四分之一
的样本留在它们之间，权重约为 0.64/0.22/0.14，而非
0.5/0.3/0.2。前半步仍然瞄准均值，而均值
离最重的团块最近，于是那个团块得到增益。四步仍留下
约 6.5% 的游离样本，十步约 2%，相比之下数据本身约 1%。
在精确速度场上，多出来的这部分就是
步长造成的误差。

### 重流（Reflow）

轨迹究竟为什么会弯曲？每个训练样本用一条直线段把数据点
与独立采样的噪声向量连起来，但
不同样本的线段会相交。在交点处，速度场
平均它们的方向，而不可相交的轨迹只好
彼此绕行（:numref:`sec_mdl-rectified-flow`）。曲率来自
噪声与数据的配对方式，而不是损失函数。

*重流* :cite:`Liu.Gong.Liu.2022` 改变了配对方式：它把每个噪声
向量与已训练模型从它出发到达的样本配对，
然后在这些配对上重新训练网络。每条新线段
都是旧模型一条轨迹的弦；由于那些轨迹从不交叉，
它们的弦也很少交叉。:numref:`subsec_mdl-reflow` 证明，
精确速度场下的重流保持数据分布，且从不增加输运代价；
在双月数据上，重流后模型的一步欧拉步
与原模型的多步得分相当。

训练得到的速度场会削弱这一保证。新的配对终点是模型的
样本而不是数据，因此重流后的模型继承了原模型的
误差：在双月数据上它复现原模型的样本，连同其瑕疵
（:numref:`subsec_mdl-reflow`）；图像模型也会以同样方式
继承其样本的一切缺陷。每一轮还要付出一次
训练的代价，而 :citet:`Liu.Gong.Liu.2022` 最好的一步结果
仍来自对重流后模型的蒸馏。本节余下部分
改变的是网络的输出，而不是数据的配对方式。

## 流映射

速度模型描述轨迹指向何方；流映射则描述它
最终到达何处。

### 速度的时间积分

把概率流 ODE $d\mathbf{x}_\tau / d\tau =
\mathbf{u}_\tau(\mathbf{x}_\tau)$ 从时刻 $t$ 的点 $\mathbf{x}$
反向积分到更早的时刻 $s \leq t$。它到达的点就是
*流映射* $\Phi_{t \to s}(\mathbf{x})$。对关于 $\mathbf{x}$ 满足 Lipschitz 条件的
速度场，精确流映射是双射
（:numref:`sec_mdl-vector-fields-trajectories`），我们想要的采样器就是
$\Phi_{1 \to 0}$。

沿经过 $\mathbf{x}_t$ 的轨迹 $\mathbf{x}_\tau$ 对 ODE 积分，
可把流映射写成一段位移：

$$\Phi_{t \to s}(\mathbf{x}_t) = \mathbf{x}_t - \int_s^t \mathbf{u}_\tau(\mathbf{x}_\tau)\, d\tau = \mathbf{x}_t - (t - s)\, \bar{\mathbf{u}}(\mathbf{x}_t, s, t),$$
:eqlabel:`eq_diffusion-flow-map`

其中 $\bar{\mathbf{u}}(\mathbf{x}_t, s, t)$ 是两个时刻之间沿轨迹的*平均速度*。
欧拉法用起点的速度 $\mathbf{u}_t(\mathbf{x}_t)$ 代替它，其误差
随步长增大（:numref:`sec_mdl-euler-runge-kutta`）。在区间长度为零时
两者一致，$\bar{\mathbf{u}}(\mathbf{x}, t, t) =
\mathbf{u}_t(\mathbf{x})$，因此学习 $\bar{\mathbf{u}}$ 的网络就是
多了一个输入（终点时刻）的
速度模型。

最简单的情形能说明平均速度知道、而速度不知道的东西。
设数据是一维高斯分布，均值 $m$、标准差 $\varsigma$。
那么 $x_t$ 是均值 $(1 - t)\,
m$、标准差 $k_t = \sqrt{(1 - t)^2 \varsigma^2 + t^2}$ 的高斯分布。在一维中
轨迹不能互相超越，因此流保持每个
点的分位数，而对高斯分布而言，分位数由
标准化位置 $(x - (1 - t) m) / k_t$ 决定。于是流映射是
仿射的：

$$\Phi_{t \to s}(x) = (1 - s)\, m + \frac{k_s}{k_t} \big(x - (1 - t)\, m\big).$$

取 $m = 2$、$\varsigma = 0.5$，完整跳跃 $\Phi_{1 \to 0}(x) = 2 +
0.5\, x$ 把标准高斯噪声送到数据 $\mathcal{N}(2, 0.5^2)$，
其平均速度为 $\bar{u}(x, 0, 1) = 0.5\, x - 2$。起点的
速度为 $u_1(x) = x - 2$，它的欧拉步对每个 $x$ 都返回 2。
平均速度只去掉了一半噪声，因为噪声展宽的一半
必须保留为数据的展宽。

如果没人能告诉网络 $\Phi$ 的取值，它怎么学习？借助
一个只有真实流映射才满足的恒等式，把它变成损失。
沿轨迹移动两个时刻的每种方式都对应一个恒等式
（:numref:`fig_diffusion-flow-map`）。设 $\mathbf{x}_\tau$ 是经过时刻 $t$ 的
$\mathbf{x}$ 的轨迹，且 $s \leq r \leq t$。

*组合*恒等式说，两次跳跃合成一次，
$\Phi_{r \to s}(\Phi_{t \to r}(\mathbf{x})) = \Phi_{t \to s}(\mathbf{x})$。
基于它的损失不需要导数，只需要在中间时刻
调用模型，其目标与构成它的较短跳跃一样准确。
渐进蒸馏 :cite:`Salimans.Ho.2022` 与捷径模型
:cite:`Frans.Hafner.Levine.ea.2025` 使用的正是它。

*拉格朗日*恒等式固定起点、移动终点。被映射的点
于是像粒子一样随速度场运动，
$\partial_s \Phi_{t \to s}(\mathbf{x}) = \mathbf{u}_s(\Phi_{t \to s}(\mathbf{x}))$。
基于它的损失需要跳跃落点处的速度。而一个训练样本
只在它自己的 $\mathbf{x}_t$ 处给出条件速度，因此必须由教师
提供落点处的速度，或者提供流映射本身
（练习 :exref:`ex_few-step-lagrangian`）。

*欧拉*恒等式固定终点，让起点沿轨迹滑动：
同一条轨迹上的每一点都映射到同一位置，

$$\frac{d}{dt} \Phi_{t \to s}(\mathbf{x}_t) = \partial_t \Phi_{t \to s}(\mathbf{x}_t) + \nabla_{\mathbf{x}} \Phi_{t \to s}(\mathbf{x}_t)\, \mathbf{u}_t(\mathbf{x}_t) = \mathbf{0}.$$
:eqlabel:`eq_diffusion-eulerian`

基于它的损失需要一个雅可比--向量积以及起点处的速度——训练样本
在起点处恰好有速度——而且其目标只涉及一对
时刻，既没有中间时刻，也没有步长。

在高斯例子中，三者都可以手工验证：比值 $k_s / k_t$ 可以复合；
点 $\Phi_{t \to s}(x)$ 随 $s$ 变化时
保持其标准化位置，因而像流中的点一样运动；
而标准化位置沿轨迹保持不变。

![流映射。左：一维双高斯混合分布的概率流 ODE 轨迹，从 $t = 1$（上）的噪声到 $t = 0$（下）的数据；从 $(\mathbf{x}_t, t)$ 到 $(\mathbf{x}_s, s)$ 的弦就是流映射的一次跳跃。右：在同一条轨迹上，经过 $r$ 的两次跳跃合成一次（组合）；起点固定在 $t$、终点移动（拉格朗日）；终点固定在 $s$、起点移动（欧拉）。](../img/mdl-diffusion-flow-map.svg)
:label:`fig_diffusion-flow-map`

再加上 $s = t$ 处的条件——此时映射是恒等映射，它关于 $s$ 的
斜率就是速度——每个恒等式都能确定流映射。
它们的区别只在于损失需要计算什么。组合最简单；
欧拉恒等式是唯一既不需要中间时刻、也不需要跳跃落点处
速度的恒等式；它改而需要一个雅可比--向量积。
一致性模型和 MeanFlow 都使用
欧拉恒等式；:citet:`Boffi.Albergo.VandenEijnden.2025` 按所强制的恒等式
对少步方法做了分类。

### 一致性模型

最早的流映射方法只保留直达数据的跳跃。*一致性
模型* :cite:`Song.Dhariwal.Chen.ea.2023` 是一个网络 $f(\mathbf{x}, t)$，
被训练成在任意时刻都输出 $\Phi_{t \to 0}(\mathbf{x})$。它的训练
条件是：输入沿轨迹移动时输出不变，即
$\frac{d}{dt} f(\mathbf{x}_t, t) = \mathbf{0}$，且
$f(\mathbf{x}, 0) = \mathbf{x}$，也就是 $s = 0$ 处的
欧拉恒等式 :eqref:`eq_diffusion-eulerian`。

在*一致性蒸馏*中，Song 等人让教师在网格上相邻的两个时刻之间
走一步 ODE，并要求学生在两点的输出一致。
较早时刻的输出作为目标；它被固定住，并用学生权重的
移动平均来计算。随着网格加密，两点之差
除以步长就变成上面的导数，:citet:`Lu.Song.2025`
直接使用了它。*一致性训练*不需要
教师：它把教师的速度替换为每个训练样本直线段的
速度 $\boldsymbol\epsilon - \mathbf{x}_0$，也就是流匹配的
条件速度。

一致性模型的一次求值就给出一个样本。第二次求值无法从
$t = 1$ 跳到 $t = 0.5$，因为模型只知道轨迹的终点。
它改为*重新加噪*：用新噪声把样本移回 $t = 0.5$，
$\mathbf{x}_{0.5} = 0.5\, \mathbf{x}_0 + 0.5\,
\boldsymbol\epsilon'，再从一个轨迹弯曲较小的点
重新映射到数据。同时接受两个时刻的流映射不需要重新加噪：
两次求值就是沿同一条轨迹的两次跳跃，样本依然
只取决于起始噪声。

### 平均速度与 MeanFlow 恒等式

用平均速度来书写流映射
:eqref:`eq_diffusion-flow-map`，就把欧拉恒等式变成了
一个回归目标。把平均速度乘以区间长度，得到速度的积分，
然后在固定 $s$ 的情况下沿轨迹对
$t$ 求导：

$$\frac{d}{dt} \Big[(t - s)\, \bar{\mathbf{u}}(\mathbf{x}_t, s, t)\Big] = \frac{d}{dt} \int_s^t \mathbf{u}_\tau(\mathbf{x}_\tau)\, d\tau = \mathbf{u}_t(\mathbf{x}_t).$$

对左边使用乘积法则，就得到 :citet:`Geng.Deng.Bai.ea.2025` 提出的
*MeanFlow 恒等式*：

$$\bar{\mathbf{u}}(\mathbf{x}_t, s, t) = \mathbf{u}_t(\mathbf{x}_t) - (t - s)\, \frac{d}{dt} \bar{\mathbf{u}}(\mathbf{x}_t, s, t).$$
:eqlabel:`eq_diffusion-meanflow`

平均速度就是起点处的速度，再按起点沿轨迹滑动时
平均值变化的快慢加以修正。把
:eqref:`eq_diffusion-flow-map` 代入 :eqref:`eq_diffusion-eulerian` 可以看出，
两个恒等式其实是同一个。其全导数为
$\partial_t \bar{\mathbf{u}} + (\nabla_{\mathbf{x}} \bar{\mathbf{u}})\,
\mathbf{u}_t$，即网络 $(\mathbf{x}, t)
\mapsto \bar{\mathbf{u}}(\mathbf{x}, s, t)$ 与切向量
$(\mathbf{u}_t, 1)$ 的雅可比--向量积；前向模式微分在算出输出的
同时算出它，代价大约相当于一次反向传播。因此一个训练步
比速度模型的一步多花大约一次反向传播的代价，
若有教师，还要再加上教师的一次求值。

把网络回归到该恒等式的右端，就得到损失；
右端由网络自身计算并固定住。边缘速度 $\mathbf{u}_t$ 不可得，
但有两个替代物。教师给出它对 $\mathbf{u}_t(\mathbf{x}_t)$ 的
估计 $\hat{\mathbf{u}}$。没有教师时，就用训练样本的
条件速度 $\boldsymbol\epsilon - \mathbf{x}_0$，这正是流匹配
奏效的原因。目标关于速度是仿射的——既直接体现，
也通过雅可比--向量积的切向量体现。在所有
可能生成 $\mathbf{x}_t$ 的样本上取平均后，目标就相当于
把条件速度替换成 $\mathbf{u}_t(\mathbf{x}_t)$ 的目标，
而平方误差由这个平均值最小化。把所用的
速度记作 $\mathbf{u}_{\textrm{ref}}$，即*参考速度*，
则训练点处的
损失为

$$
\begin{aligned}
\Big\| \bar{\mathbf{u}}_{\boldsymbol\theta}(\mathbf{x}_t, s, t) - \mathrm{sg}\Big[\mathbf{u}_{\textrm{ref}} - (t - s)\, \frac{d}{dt} \bar{\mathbf{u}}_{\boldsymbol\theta}(\mathbf{x}_t, s, t)\Big] \Big\|^2,
\end{aligned}
$$
:eqlabel:`eq_diffusion-flow-map-loss`

其中 $\mathrm{sg}$（*停止梯度*）标记在损失求导时被视为常数的量。
它是上面取平均论证所必需的，该论证只有在网络
仅通过预测进入损失时才成立。若梯度穿过目标，
网络就能通过重塑目标内部的雅可比来降低损失，
改变目标在样本间的变化幅度，而不是
通过满足恒等式（练习 :exref:`ex_few-step-stop-gradient`）来降低。
在整个推导的所有步骤中，这是重新实现时最容易
出错的一步：加与不加它的代码
只相差一次
停止梯度调用。

:begin_tab:`pytorch`
调用是 `.detach()`。
:end_tab:

:begin_tab:`jax`
调用是 `jax.lax.stop_gradient`。
:end_tab:

这个损失留下两个选择：$\mathbf{u}_{\textrm{ref}}$ 从何而来，
以及终点时刻 $s$ 是自由的还是固定为零。主要方法
落在这四种组合中，尽管有些方法通过此损失之外的
手段来强制恒等式，而且每种方法还各有自己的细节，
详见 :numref:`sec_diffusion-further-reading`。

| 速度 $\mathbf{u}_{\textrm{ref}}$ | 单时刻，$s = 0$ | 双时刻，$s \leq t$ |
|---|---|---|
| 教师的 $\hat{\mathbf{u}}$ | 一致性蒸馏 | 流映射蒸馏 :cite:`Kim.Lai.Liao.ea.2024` |
| 样本的 $\boldsymbol\epsilon - \mathbf{x}_0$ | 一致性训练 | MeanFlow |
:label:`tab_diffusion-flow-map-methods`

当 $s = 0$ 时，:eqref:`eq_diffusion-flow-map` 写成 $f(\mathbf{x}, t) =
\mathbf{x} - t\, \bar{\mathbf{u}}(\mathbf{x}, 0, t)$，因此左上角的格子
就是 :citet:`Lu.Song.2025` 的连续时间形式的
一致性蒸馏。`flow_map_error` 在线性路径上逐样本实现
四种方法共用的 :eqref:`eq_diffusion-flow-map-loss`：
网络 `u` 计算 $\bar{\mathbf{u}}$，`teacher=None` 选择
条件速度，时刻的选择与平均由调用方完成。

```{.python .input #few-step-average-velocity-and-the-meanflow-identity}
%%tab pytorch
def flow_map_error(u, teacher, x0, eps, s, t):  #@save
    """Per-example squared error of the average velocity u(x_t, s, t) against
    the stop-gradient target v - (t - s) du/dt; v from teacher, or eps - x0."""
    x_t = d2l.GaussianPath.linear().sample(x0, t, eps)
    if teacher is None:
        v = eps - x0
    else:
        with torch.no_grad():
            v = teacher(x_t, t)
    u_t, du_dt = torch.func.jvp(lambda x, r: u(x, s, r), (x_t, t),
                                (v, torch.ones_like(t)))
    gap = (t - s).reshape(-1, *[1] * (x0.dim() - 1))
    target = (v - gap * du_dt).detach()
    return ((u_t - target) ** 2).flatten(1).sum(1)
```

```{.python .input #few-step-average-velocity-and-the-meanflow-identity}
%%tab jax
def flow_map_error(u, teacher, x0, eps, s, t):  #@save
    """Per-example squared error of the average velocity u(x_t, s, t) against
    the stop-gradient target v - (t - s) du/dt; v from teacher, or eps - x0."""
    x_t = d2l.GaussianPath.linear().sample(x0, t, eps)
    v = (eps - x0 if teacher is None
         else jax.lax.stop_gradient(teacher(x_t, t)))
    u_t, du_dt = jax.jvp(lambda x, r: u(x, s, r), (x_t, t),
                         (v, jnp.ones_like(t)))
    gap = (t - s).reshape(-1, *[1] * (x0.ndim - 1))
    target = jax.lax.stop_gradient(v - gap * du_dt)
    return ((u_t - target) ** 2).reshape(x0.shape[0], -1).sum(1)
```

对 $t$ 的导数会穿过网络的时间特征，
这就是流映射采用比本章其他网络更慢的时间特征的原因。
特征 $\sin(\omega t)$ 的导数是 $\omega \cos(\omega t)$，
因此每个特征进入目标时都乘以了自己的频率。其他网络
看到 $t$ 的频率最高到 64（:numref:`sec_diffusion-denoising`）；
流映射传入 `time_freqs=slow`，即频率从 $10^{-4}$ 到 1，
下面的代码将其定义为 `slow`。大频率会在导数中放入
很大的因子（嵌入 $1000\, t$ 的代码会把它放大至多一千倍），
:citet:`Lu.Song.2025` 报告这是一致性模型
不稳定的一个来源。

流映射一次跳跃就把 $\mathbf{x}_t$ 送到 $\mathbf{x}_s$，
$\mathbf{x}_s = \mathbf{x}_t - (t - s)\, \bar{\mathbf{u}}(\mathbf{x}_t, s,
t)$，因此少步采样器把 $[0, 1]$ 切成等长的区间，
逐个跳过。

```{.python .input #few-step-average-velocity-and-the-meanflow-identity-1}
%%tab pytorch
@torch.inference_mode()
def flow_map_sample(u, x, steps, t_start=1.0):  #@save
    """Jump from x at t_start (1 is noise) to data at t = 0 in equal steps."""
    ts = torch.linspace(t_start, 0, steps + 1, device=x.device)
    for t, s in zip(ts[:-1], ts[1:]):
        x = x - (t - s) * u(x, s.expand(len(x)), t.expand(len(x)))
    return x
```

```{.python .input #few-step-average-velocity-and-the-meanflow-identity-1}
%%tab jax
def flow_map_sample(u, x, steps, t_start=1.0):  #@save
    """Jump from x at t_start (1 is noise) to data at t = 0 in equal steps."""
    ts = jnp.linspace(t_start, 0, steps + 1)
    def jump(x, ts):
        t, s = ts
        n = x.shape[0]
        return x - (t - s) * u(x, jnp.full(n, s), jnp.full(n, t)), None
    return jax.lax.scan(jump, x, (ts[:-1], ts[1:]))[0]
```

把速度 $\mathbf{u}_t$ 放到 $\bar{\mathbf{u}}$ 的位置，同一个函数
就是欧拉法，因此一个采样器同时服务于教师和学生。
跳跃只能单向进行：本节每个损失都取
$s \leq t$，所以要像 :numref:`sec_diffusion-samplers` 反转 ODE 那样
反转样本，还需要训练反方向的映射。

在下一节末尾的图像实验中，学生以教师 U-Net 的一份拷贝
作为起点。间隔 $t - s$ 通过它自己的时间嵌入
和一个零初始化的线性映射进入，并加到 U-Net 的嵌入上，
使得一开始 $\bar{\mathbf{u}}(\mathbf{x}, s, t) =
\hat{\mathbf{u}}(\mathbf{x}, t)$，即教师的速度。

```{.python .input #few-step-average-velocity-and-the-meanflow-identity-2}
%%tab pytorch
class UNetFlowMap(nn.Module):  #@save
    """u(x, s, t): a velocity U-Net, plus a zero-initialized input for the
    gap t - s. The caller passes a copy of the teacher's U-Net."""
    def __init__(self, unet):
        super().__init__()
        # the teacher is an EMA copy with gradients off; the student trains
        self.unet = unet.requires_grad_(True)
        self.gap = nn.Linear(unet.emb_dim, unet.emb_dim)
        nn.init.zeros_(self.gap.weight), nn.init.zeros_(self.gap.bias)

    def forward(self, x, s, t):
        gap = self.gap(d2l.time_embedding(t - s, self.unet.emb_dim,
                                          self.unet.time_freqs))
        return self.unet(x, t, cond=gap)
```

```{.python .input #few-step-average-velocity-and-the-meanflow-identity-2}
%%tab jax
class UNetFlowMap(nnx.Module):  #@save
    """u(x, s, t): a velocity U-Net, plus a zero-initialized input for the
    gap t - s. The caller passes a copy of the teacher's U-Net."""
    def __init__(self, unet, *, rngs):
        self.unet = unet
        zeros = nnx.initializers.zeros
        self.gap = nnx.Linear(unet.emb_dim, unet.emb_dim, kernel_init=zeros,
                              bias_init=zeros, rngs=rngs)

    def __call__(self, x, s, t):
        gap = self.gap(d2l.time_embedding(t - s, self.unet.emb_dim,
                                          self.unet.time_freqs))
        return self.unet(x, t, cond=gap)
```

## 训练流映射

### 三团块混合分布

这个损失有效吗？参考速度的来源是否重要？
这个混合分布能回答这两个问题，因为它的精确速度场
告诉我们完美采样器会输出什么。教师是按
:numref:`sec_diffusion-gaussian-paths` 训练的速度模型：`TimeMLP`
把点和 $t$ 的正弦特征通过宽度为 256 的层，
这里训练了 20,000 步。

```{.python .input #few-step-on-the-running-example}
%%tab pytorch
torch.manual_seed(1)
_, teacher, _ = d2l.train_regression(
    d2l.TimeMLP(256, 3).to(device), d2l.regression_loss(lin, 'velocity'),
    lambda: mix.sample(512), 20_000, cosine=True)
```

```{.python .input #few-step-on-the-running-example}
%%tab jax
_, teacher, _ = d2l.train_regression(
    d2l.TimeMLP(256, 3, rngs=nnx.Rngs(1)),
    d2l.regression_loss(lin, 'velocity'), lambda k: mix.sample(k, 512),
    20_000, jax.random.key(1), cosine=True)
```

三个学生占据了 :numref:`tab_diffusion-flow-map-methods` 中的三个格子。
它们都是 `TimeMLP`，输入起点 $t$ 和区间 $t - s$，
像教师一样训练，每个各训练六次（随机种子 2 到 7），以便
把方法的固有性质与单次运行的偶然结果区分开。一致性
学生均匀采样 $t$，固定 $s = 0$，并使用教师的
速度。流映射蒸馏学生均匀采样两个时刻，取
较小者作为 $s$，同样使用教师的速度；MeanFlow
学生用同样的方式采样时刻，但不使用教师。第四个格子
一致性训练不需要专门的学生：它的两个选择——单时刻
和样本的速度——已分别由另外的学生检验。

我们应该期待什么样的损失？蒸馏学生的目标是关于点和时刻的函数，
因此其损失可以趋近于零。MeanFlow 的
目标两次包含每个样本自身的速度：一次作为
$\mathbf{u}_{\textrm{ref}}$，一次作为切向量的方向，
因此其损失不可能低于在相同点和时刻下
目标在样本之间的变化。

```{.python .input #few-step-on-the-running-example-1}
%%tab pytorch
class MLPFlowMap(d2l.TimeMLP):
    """u(x, s, t): a TimeMLP on the start t and the interval t - s."""
    def forward(self, x, s, t):
        return super().forward(x, t, t - s)

slow = (1e-4, 1.0)  # time features of a flow map, whose loss has a d/dt

def consistency_loss(u, x0):  # s = 0, the teacher's velocity
    t = torch.rand(len(x0), device=device)
    return d2l.flow_map_error(u, teacher, x0, torch.randn_like(x0),
                              torch.zeros_like(t), t).mean()

def distillation_loss(u, x0):  # s < t, the teacher's velocity
    a, b = torch.rand(2, len(x0), device=device)
    s, t = torch.minimum(a, b), torch.maximum(a, b)
    return d2l.flow_map_error(u, teacher, x0, torch.randn_like(x0), s,
                              t).mean()

def meanflow_loss(u, x0):  # s < t, no teacher
    a, b = torch.rand(2, len(x0), device=device)
    s, t = torch.minimum(a, b), torch.maximum(a, b)
    return d2l.flow_map_error(u, None, x0, torch.randn_like(x0), s, t).mean()

students = {}
for name, loss in (('consistency', consistency_loss),
                   ('distillation', distillation_loss),
                   ('MeanFlow', meanflow_loss)):
    final = []
    for seed in range(2, 8):
        torch.manual_seed(seed)
        _, students[name, seed], losses = d2l.train_regression(
            MLPFlowMap(256, 3, num_times=2, time_freqs=slow).to(device),
            loss, lambda: mix.sample(512), 20_000, cosine=True)
        final.append(float(losses[-1000:].mean()))
    print(f'{name:>12}, seeds 2 to 7: mean loss of the last 1,000 updates '
          f'{min(final):.3f} to {max(final):.3f}')
```

```{.python .input #few-step-on-the-running-example-1}
%%tab jax
class MLPFlowMap(d2l.TimeMLP):
    """u(x, s, t): a TimeMLP on the start t and the interval t - s."""
    def __call__(self, x, s, t):
        return super().__call__(x, t, t - s)

slow = (1e-4, 1.0)  # time features of a flow map, whose loss has a d/dt

def consistency_loss(u, x0, key):  # s = 0, the teacher's velocity
    k1, k2 = jax.random.split(key)
    t = jax.random.uniform(k1, (len(x0),))
    return d2l.flow_map_error(u, teacher, x0, jax.random.normal(k2, x0.shape),
                              jnp.zeros_like(t), t).mean()

def distillation_loss(u, x0, key):  # s < t, the teacher's velocity
    k1, k2 = jax.random.split(key)
    a, b = jax.random.uniform(k1, (2, len(x0)))
    s, t = jnp.minimum(a, b), jnp.maximum(a, b)
    return d2l.flow_map_error(u, teacher, x0, jax.random.normal(k2, x0.shape),
                              s, t).mean()

def meanflow_loss(u, x0, key):  # s < t, no teacher
    k1, k2 = jax.random.split(key)
    a, b = jax.random.uniform(k1, (2, len(x0)))
    s, t = jnp.minimum(a, b), jnp.maximum(a, b)
    return d2l.flow_map_error(u, None, x0, jax.random.normal(k2, x0.shape),
                              s, t).mean()

students = {}
for name, loss in (('consistency', consistency_loss),
                   ('distillation', distillation_loss),
                   ('MeanFlow', meanflow_loss)):
    final = []
    for seed in range(2, 8):
        _, students[name, seed], losses = d2l.train_regression(
            MLPFlowMap(256, 3, num_times=2, time_freqs=slow,
                       rngs=nnx.Rngs(seed)),
            loss, lambda k: mix.sample(k, 512), 20_000, jax.random.key(seed),
            cosine=True)
        final.append(float(losses[-1000:].mean()))
    print(f'{name:>12}, seeds 2 to 7: mean loss of the last 1,000 updates '
          f'{min(final):.3f} to {max(final):.3f}')
```

蒸馏学生最终接近零：双时刻学生约 0.03，
一致性学生约 0.06 到 0.08。MeanFlow 在六次运行中
最终为 76 到 85，约为一致性学生损失的一千倍。
其中大部分可能是下界——任何网络都无法消除的样本间
分歧；这个格子并没有测量下界，因此该数字
说明不了学生的优劣。MeanFlow 的运行要根据样本来评判，
而不是根据损失。

现在所有模型都从欧拉实验的 20,000 个点出发：
教师用五十步欧拉步，一致性学生用一次跳跃，
或在 $t = 0.5$ 处重新加噪后走两步，双时刻学生用一、二或
四次跳跃。从混合分布重新采样一次，显示完美采样器
会输出什么。表中的一行给出每次运行三个权重的最大误差：
学生有六行，按随机种子顺序排列，数据和教师各一行。
随后给出各次运行范围内的游离样本比例——即与每个团块中心
相距超过三个标准差的样本——以及展宽，即未游离样本
到其团块中心的均方距离
（:numref:`sec_diffusion-denoising`）。

```{.python .input #few-step-on-the-running-example-2}
%%tab pytorch
def renoised_sample(u, z):
    """Two evaluations of a one-time map: jump, re-noise to t = 0.5, jump."""
    x = d2l.flow_map_sample(u, z, 1)
    half = torch.full((len(z),), 0.5, device=device)
    return d2l.flow_map_sample(u, lin.sample(x, half, torch.randn_like(x)), 1,
                               t_start=0.5)

def span(values, fmt):
    """'lo-hi' over the runs, or the one value if they print alike."""
    lo, hi = format(min(values), fmt), format(max(values), fmt)
    return lo if lo == hi else f'{lo}-{hi}'

def report(name, xs):
    """Each run's largest weight error; the range of strays and spreads."""
    stats, w_true = [mix.summary(x) for x in xs], mix.weights.tolist()
    err = ' '.join(
        f'{max(abs(w - w0) for w, w0 in zip(s["weights"], w_true)):.3f}'
        for s in stats)
    print(f'{name:>24}  {err:35}  {span([s["stray"] for s in stats], ".1%"):9}'
          f'  {span([s["spread"] for s in stats], ".3f")}')

torch.manual_seed(4)
samples = {'data': [mix.sample(len(z))],
           'teacher, 50 steps': [d2l.flow_map_sample(
               lambda x, s, t: teacher(x, t), z, 50)]}
for (name, seed), u in students.items():
    if name == 'consistency':  # a one-time map re-noises for a second step
        new = {'1': d2l.flow_map_sample(u, z, 1),
               '2 re-noised': renoised_sample(u, z)}
    else:
        new = {str(k): d2l.flow_map_sample(u, z, k) for k in (1, 2, 4)}
    for k, x in new.items():
        samples.setdefault(f'{name}, {k}', []).append(x)
print(f'{"":24}  {"largest weight error, each run":35}  {"stray":9}  spread')
for name, xs in samples.items():
    report(name, xs)
names = ['teacher, 50 steps', 'consistency, 1', 'distillation, 1',
         'MeanFlow, 1']
d2l.scatter_panels([samples[k][0][:2000] for k in names], names,
                   data=mix.sample(2000), size=2.4);
```

```{.python .input #few-step-on-the-running-example-2}
%%tab jax
def renoised_sample(u, z, key):
    """Two evaluations of a one-time map: jump, re-noise to t = 0.5, jump."""
    x = d2l.flow_map_sample(u, z, 1)
    half = jnp.full((len(z),), 0.5)
    return d2l.flow_map_sample(u, lin.sample(x, half, jax.random.normal(
        key, x.shape)), 1, t_start=0.5)

def span(values, fmt):
    """'lo-hi' over the runs, or the one value if they print alike."""
    lo, hi = format(min(values), fmt), format(max(values), fmt)
    return lo if lo == hi else f'{lo}-{hi}'

def report(name, xs):
    """Each run's largest weight error; the range of strays and spreads."""
    stats, w_true = [mix.summary(x) for x in xs], mix.weights.tolist()
    err = ' '.join(
        f'{max(abs(w - w0) for w, w0 in zip(s["weights"], w_true)):.3f}'
        for s in stats)
    print(f'{name:>24}  {err:35}  {span([s["stray"] for s in stats], ".1%"):9}'
          f'  {span([s["spread"] for s in stats], ".3f")}')

samples = {'data': [mix.sample(jax.random.key(3), len(z))],
           'teacher, 50 steps': [d2l.flow_map_sample(
               lambda x, s, t: teacher(x, t), z, 50)]}
for (name, seed), u in students.items():
    if name == 'consistency':  # a one-time map re-noises for a second step
        key = jax.random.fold_in(jax.random.key(4), seed)
        new = {'1': d2l.flow_map_sample(u, z, 1),
               '2 re-noised': renoised_sample(u, z, key)}
    else:
        new = {str(k): d2l.flow_map_sample(u, z, k) for k in (1, 2, 4)}
    for k, x in new.items():
        samples.setdefault(f'{name}, {k}', []).append(x)
print(f'{"":24}  {"largest weight error, each run":35}  {"stray":9}  spread')
for name, xs in samples.items():
    report(name, xs)
names = ['teacher, 50 steps', 'consistency, 1', 'distillation, 1',
         'MeanFlow, 1']
d2l.scatter_panels([samples[k][0][:2000] for k in names], names,
                   data=mix.sample(jax.random.key(5), 2000), size=2.4);
```

一次求值之后，每个学生的每次运行都把样本放到三个团块上，
权重与 0.5/0.3/0.2 相差不超过 0.007。重新采样
20,000 个点的误差为 0.004 到 0.005，因此一次跳跃把权重
算准到了采样噪声的量级；蒸馏的双时刻学生在两次和四次跳跃时
也保持这样的精度。重新采样约有 1% 的游离样本，
即每个高斯分布超出三个标准差的尾部，
五十步的教师约 1.5%。两个蒸馏学生一次求值后
约有 2% 的游离样本，并保持数据的展宽，0.45 到 0.46
对 0.47。第二次求值把它们的游离比例降到教师的水平或更低，
无论是重新加噪（1.2% 到 1.5%）还是再跳一次（1.0% 到
1.1%）。在混合分布上，这些数字看不出重新加噪的代价；
第二次跳跃保留下来的是每个样本与其噪声的配对关系。
MeanFlow 一次跳跃后约有 4% 的游离样本，而且它的面板还显示
第二个缺陷：团块过于紧致，一次跳跃后的展宽为 0.31 到 0.34，
两次和四次跳跃后为 0.35 到 0.40。这也是它四次跳跃的
游离比例不高于数据本身的原因。

六次运行还表明单次运行会在哪里误导我们。蒸馏学生在每次运行的
两次和四次跳跃中，权重始终保持在 0.006 以内。
MeanFlow 则不然：四次跳跃后，六次运行中有一两次
偏离 0.013 到 0.023，是重新采样误差的二到六倍，其余则
保持在 0.010 以内。因此 MeanFlow 多次跳跃后的权重
取决于训练运行，单次运行无法说明问题；蒸馏学生的权重
则不是这样。

:begin_tab:`pytorch`
在这个标签页中，漂移的是随机种子 6 的那次运行，即表中
第五列：四次跳跃后偏离 0.023。
:end_tab:

:begin_tab:`jax`
在这个标签页中，漂移的是随机种子 3 和 6 的运行，分别是表中
第二列和第五列：四次跳跃后偏离 0.020 和 0.013。种子 3 的运行
在两次跳跃后就已经偏离 0.012。
:end_tab:

这个比较定位了缺陷所在。双时刻学生共享网络、时刻对
和更新，唯一的区别是目标中的速度。
它们的展宽从不重叠：一次跳跃后，每次蒸馏运行都比
每次 MeanFlow 运行高出 0.1 以上，两次和四次跳跃后
至少高出 0.06；而同一个学生的六次运行跨度最多为
0.013（蒸馏）和约 0.04（MeanFlow）。因此在这个实验中，
收缩来自用样本自身的速度进行训练。为什么带噪声的目标
最终得到的是过于紧致的映射而不是带噪声的映射，这些运行
并没有说明。一个只学到 :eqref:`eq_diffusion-meanflow` 修正项
一部分的学生，部分上就是一个欧拉步，而欧拉大步
正是这样收缩团块的（:numref:`sec_diffusion-samplers`）；但这只是
一种看似合理的解读，不是结论。在混合分布上，有教师是
值得的：仅从数据训练省去了教师的训练运行，但留给学生
一个噪声大得多的目标去平均。

### Fashion-MNIST

图像教师是一个无条件速度 U-Net，即 `UNet(ch=64)`，
约 120 万参数，用较慢的时间特征训练了 10,000 次更新，
因为学生最初是它的一份拷贝。
`train_regression` 除了返回训练好的网络，还返回权重的
移动平均，而那个平均后的网络就是教师。

```{.python .input #few-step-on-images}
%%tab pytorch
X, y, X_test, y_test = d2l.load_fashion_mnist_pm1()

def batch_fn():
    return X[torch.randint(0, len(X), (128,), device=X.device)]

torch.manual_seed(0)
_, teacher, _ = d2l.train_regression(  # the student copies these time features
    d2l.UNet(ch=64, time_freqs=slow).to(X.device),
    d2l.regression_loss(lin, 'velocity'), batch_fn, 10_000)
```

```{.python .input #few-step-on-images}
%%tab jax
X, y, X_test, y_test = d2l.load_fashion_mnist_pm1()

def batch_fn(key):
    return X[jax.random.randint(key, (128,), 0, len(X))]

_, teacher, _ = d2l.train_regression(  # the student copies these time features
    d2l.UNet(ch=64, time_freqs=slow, rngs=nnx.Rngs(0)),
    d2l.regression_loss(lin, 'velocity'), batch_fn, 10_000, jax.random.key(0))
```

我们用 :numref:`sec_diffusion-images` 中的弗雷歇距离（FD）
对 1,000 个样本和 1,000 张测试图像打分：
即分别拟合 Fashion-MNIST 分类器从两组图像中提取的特征所得
高斯分布之间的距离。解读时要对照两组互不相交的
各 1,000 张测试图像所给出的下界。

```{.python .input #few-step-on-images-1}
%%tab pytorch
cnn = d2l.fashion_feature_cnn(X, y)
features = lambda imgs: d2l.fd_features(cnn, imgs)
f_test = features(X_test[:1000])
floor = d2l.fid_score(features(X_test[1000:2000]), f_test)
print(f'floor, 1,000 real images against 1,000 others: FD {floor:.2f}')
```

```{.python .input #few-step-on-images-1}
%%tab jax
cnn = d2l.fashion_feature_cnn(X, y)
features = lambda imgs: d2l.fd_features(cnn, imgs)
f_test = features(X_test[:1000])
floor = d2l.fid_score(features(X_test[1000:2000]), f_test)
print(f'floor, 1,000 real images against 1,000 others: FD {floor:.2f}')
```

学生是上面定义的 `UNetFlowMap`，建在教师的一份拷贝上，
用教师的速度训练，两个时刻都自由。一半配对
满足 $s = t$，此时目标就是教师的速度本身：
学生从教师出发，这些配对旨在让它学习跳跃时
不至于忘记速度。另一半则像混合分布实验中那样取
$s < t$。学生从训练好的权重出发，以 $2 \cdot 10^{-4}$ 的
学习率训练 5,000 次更新、每次 128 张图像，
是教师 10,000 次的一半。我们从同一教师训练两个学生，
随机种子为 2 和 3，以考察结果中有多少取决于运行。

```{.python .input #few-step-on-images-2}
%%tab pytorch
def student_loss(u, x0):
    a, b = torch.rand(2, len(x0), device=x0.device)
    s, t = torch.minimum(a, b), torch.maximum(a, b)
    # half the pairs have s = t: the teacher's velocity as target
    s = torch.where(torch.rand(len(x0), device=x0.device) < 0.5, t, s)
    return d2l.flow_map_error(u, teacher, x0, torch.randn_like(x0), s,
                              t).mean()

image_students = {}
for seed in (2, 3):
    torch.manual_seed(seed)
    _, image_students[seed], _ = d2l.train_regression(
        d2l.UNetFlowMap(copy.deepcopy(teacher)).to(X.device), student_loss,
        batch_fn, 5_000, lr=2e-4, ema_half_life=500,
        compiled=False)  # jvp through GroupNorm won't compile
```

```{.python .input #few-step-on-images-2}
%%tab jax
def student_loss(u, x0, key):
    k1, k2, k3 = jax.random.split(key, 3)
    a, b = jax.random.uniform(k1, (2, len(x0)))
    s, t = jnp.minimum(a, b), jnp.maximum(a, b)
    # half the pairs have s = t: the teacher's velocity as target
    s = jnp.where(jax.random.uniform(k2, (len(x0),)) < 0.5, t, s)
    return d2l.flow_map_error(u, teacher, x0, jax.random.normal(k3, x0.shape),
                              s, t).mean()

image_students = {}
for seed in (2, 3):
    _, image_students[seed], _ = d2l.train_regression(
        d2l.UNetFlowMap(nnx.clone(teacher), rngs=nnx.Rngs(seed)),
        student_loss, batch_fn, 5_000, jax.random.key(seed), lr=2e-4,
        ema_half_life=500)
```

从同样的 1,000 张噪声图像出发，教师走 1 到 50 步欧拉步，
每个学生跳 1、2 或 4 次，我们画出 FD 关于网络求值次数的曲线。
教师的一步应当落在平均图像上，也就是混合分布失败情形的
像素版本，因此那一点的 FD 应远大于
其他所有点。

```{.python .input #few-step-on-images-3}
%%tab pytorch
torch.manual_seed(3)
noise = torch.randn(1000, 1, 28, 28, device=X.device)
velocity = lambda x, s, t: teacher(x, t)
ns_teacher, ns_student = (1, 2, 4, 10, 20, 50), (1, 2, 4)
images = {('teacher', n): d2l.flow_map_sample(velocity, noise, n)
          for n in ns_teacher}
images |= {(f'student {seed}', n): d2l.flow_map_sample(u, noise, n)
           for seed, u in image_students.items() for n in ns_student}
fd = {key: d2l.fid_score(features(x), f_test) for key, x in images.items()}
print('FD at evaluations' + ''.join(f'{n:8d}' for n in ns_teacher))
for name in ['teacher', *(f'student {seed}' for seed in image_students)]:
    print(f'{name:17}' + ''.join(f'{fd[name, n]:8.2f}' for n in ns_teacher
                                 if (name, n) in fd))
d2l.plot([ns_teacher, ns_student, ns_student, [1, 50]],
         [[fd['teacher', n] for n in ns_teacher],
          *[[fd[f'student {seed}', n] for n in ns_student]
            for seed in image_students], [floor, floor]],
         'network evaluations', 'FD', ylim=(0.5, 1e4), xscale='log',
         yscale='log', fmts=('o-', 's-', '^--', 'k:'),
         legend=['teacher, Euler', 'student, seed 2', 'student, seed 3',
                 'floor'], legend_loc='upper right')
```

```{.python .input #few-step-on-images-3}
%%tab jax
noise = jax.random.normal(jax.random.key(3), (1000, 28, 28, 1))
velocity = lambda x, s, t: teacher(x, t)
ns_teacher, ns_student = (1, 2, 4, 10, 20, 50), (1, 2, 4)
images = {('teacher', n): d2l.flow_map_sample(velocity, noise, n)
          for n in ns_teacher}
images |= {(f'student {seed}', n): d2l.flow_map_sample(u, noise, n)
           for seed, u in image_students.items() for n in ns_student}
fd = {key: d2l.fid_score(features(x), f_test) for key, x in images.items()}
print('FD at evaluations' + ''.join(f'{n:8d}' for n in ns_teacher))
for name in ['teacher', *(f'student {seed}' for seed in image_students)]:
    print(f'{name:17}' + ''.join(f'{fd[name, n]:8.2f}' for n in ns_teacher
                                 if (name, n) in fd))
d2l.plot([ns_teacher, ns_student, ns_student, [1, 50]],
         [[fd['teacher', n] for n in ns_teacher],
          *[[fd[f'student {seed}', n] for n in ns_student]
            for seed in image_students], [floor, floor]],
         'network evaluations', 'FD', ylim=(0.5, 1e4), xscale='log',
         yscale='log', fmts=('o-', 's-', '^--', 'k:'),
         legend=['teacher, Euler', 'student, seed 2', 'student, seed 3',
                 'floor'], legend_loc='upper right')
```

教师的 FD 从一步欧拉步时的约 145 到 170、两步时的约 80，
降到十步时的约 7 和五十步时的约 2.6，而下界约为 0.8。
在小预算下，学生远低于这条曲线：一次跳跃
得 11 到 12，是教师五十步 FD 的四到五倍，
两次跳跃接近它的两倍，四次跳跃为 1.4 到 1.5 倍，
接近教师二十步的水平。从图上看，学生的两次跳跃
落在教师十步与二十步欧拉步之间，一次跳跃
落在四步与十步之间。两个学生在每个预算下的 FD
相差不到 0.1，因此这些读数对两者都成立。

蒸馏学生充其量只能复现教师的 ODE，因此它的目标是
教师精确 ODE 的 FD——五十步欧拉步从上方逼近它——而不是下界。
剩余差距中有多少源于训练，我们的运行无法说明。
每个学生看过 640,000 张图像；已发表的学生用多得多的
数据训练，一步就能更接近教师
:cite:`Song.Dhariwal.Chen.ea.2023,Lu.Song.2025`。

下面的几行来自同样的八张噪声图像：教师分别走五十步和两步
欧拉步，随机种子为 2 的学生分别跳一次和
两次。

```{.python .input #few-step-on-images-4}
%%tab pytorch
rows = [('teacher', 50), ('teacher', 2), ('student 2', 1), ('student 2', 2)]
d2l.show_gray(torch.cat([images[r][:8].clamp(-1, 1) for r in rows]), 4, 8);
```

```{.python .input #few-step-on-images-4}
%%tab jax
rows = [('teacher', 50), ('teacher', 2), ('student 2', 1), ('student 2', 2)]
d2l.show_gray(jnp.concatenate([images[r][:8].clip(-1, 1) for r in rows]),
              4, 8);
```

各行逐列对应。教师的两步欧拉步画出衣物的灰色
平均像，也就是混合分布失败情形的像素版本；在某些列中，
甚至连五十步所画出的衣物种类都不是。学生从同样的噪声出发，
一次求值后几乎每一列都画出了教师的衣物。
一次跳跃丢失的是细节：印花和条纹变得模糊，
轮廓这里那里变得参差不齐，还出现一些斑块。
第二次跳跃让大多数列接近教师的五十步结果。

## 分布匹配

流映射受其学习所依据的轨迹的约束：蒸馏学生受
教师 ODE 的约束，仅从数据训练的学生
则受限于它对精确速度场的学习程度——在混合分布上，
这体现在展宽上的不足。

另一条路线训练一步生成器
$g_{\boldsymbol\theta}(\mathbf{z})$，让它匹配分布而不是轨迹。
若用平方误差拟合教师的样本，这样的生成器只会画平均像：
无法一次前向复现教师漫长计算的网络会把若干噪声向量
看成相似，而平方误差奖励它们的图像均值
（:numref:`sec_gan_beyond`）。那一节还给出两种补救办法：
用针对真实图像的判别器
:cite:`Sauer.Lorenz.Blattmann.ea.2023`，以及不需要判别器的
分布匹配蒸馏 :cite:`Yin.Gharbi.Zhang.ea.2024`。后者给生成器的样本
加噪，$\mathbf{x}_t = (1 - t)\,
g_{\boldsymbol\theta}(\mathbf{z}) + t\, \boldsymbol\epsilon$，并降低
其分布 $q_{\boldsymbol\theta, t}$ 与加噪数据 $p_t$ 之间的
Kullback--Leibler 散度。其梯度为

$$
\begin{aligned}
&\nabla_{\boldsymbol\theta} D_{\textrm{KL}}(q_{\boldsymbol\theta, t} \,\|\, p_t) \\
&\qquad = \mathbb{E}\Big[\big(\nabla \log q_{\boldsymbol\theta, t}(\mathbf{x}_t) - \nabla \log p_t(\mathbf{x}_t)\big)^\top \frac{\partial \mathbf{x}_t}{\partial \boldsymbol\theta}\Big].
\end{aligned}
$$
:eqlabel:`eq_diffusion-dmd-gradient`

梯度等于学生的分数减去教师的分数，因此一次下降步
会把每个加噪样本移向数据质量多于学生所放质量的地方。
教师提供 $\nabla \log p_t$，因为在线性路径上分数是速度的
仿射函数（:numref:`sec_diffusion-gaussian-paths`）；
另一个扩散模型与学生一起在学生的样本上训练，
提供 $\nabla \log q_{\boldsymbol\theta, t}$
（:numref:`fig_diffusion-dmd`）。这样的学生受教师
的分布而非轨迹所约束；只有包含真实图像的损失——
对抗蒸馏中的判别器，或加到分布匹配中的判别器
:cite:`Yin.Gharbi.Park.ea.2024`——才能让学生
超越教师（:numref:`sec_gan-further-reading`）。两种变体
都不沿 ODE 轨迹训练，因此给定噪声向量时，
生成器的样本不必是教师的样本，而通过 ODE
进行的反演和编辑
也不再适用。

![分布匹配蒸馏。学生一步就把噪声 $\mathbf{z}$ 映射成样本，再把样本加噪到时刻 $t$。冻结的教师给出加噪数据在 $\mathbf{x}_t$ 处的分数 $\nabla \log p_t$。另一个与学生并行、在其样本（橙色）上训练的扩散模型给出加噪样本的分数 $\nabla \log q_{\boldsymbol\theta, t}$。两个分数之差就是传到学生的梯度（红色）。](../img/mdl-diffusion-dmd.svg)
:label:`fig_diffusion-dmd`

选哪种方法取决于预算。五十次求值时，只要教师配上好的求解器，
就不需要第二次训练。当延迟重要时，从教师蒸馏一个
双时刻流映射：在 Fashion-MNIST 上，它的两次跳跃
落在教师十步与二十步欧拉步之间。没有教师时，
MeanFlow 仅从数据训练流映射，但在混合分布上，用我们
所用的普通平方误差，它画出的团块过于紧致；已发表的
配方会对损失重新加权
（练习 :exref:`ex_few-step-stop-gradient`）。无论有无判别器，分布匹配
也能做到一步，但放弃了反演和编辑所需的
从噪声到样本的映射。

两条路线都从同一个对象出发：一条连续路径，其上定义了速度或分数。
当 $\mathbf{x}$ 是词元序列时，两者都不存在——这正是
:numref:`sec_diffusion-discrete` 的主题。

## 小结

概率流 ODE 从 $t = 1$ 到 $t = 0$ 的单个欧拉步会把每个起点坍缩到数据均值 $\mathbb{E}[\mathbf{x}_0]$，因为它沿着弯曲轨迹的初始切线走。流映射 $\Phi_{t \to s}(\mathbf{x}_t) = \mathbf{x}_t - (t - s)\, \bar{\mathbf{u}}(\mathbf{x}_t, s, t)$ 则通过平均速度 $\bar{\mathbf{u}}$ 预测沿 ODE 轨迹的积分位移；对 $t$ 求导得到欧拉恒等式即 MeanFlow 恒等式 $\bar{\mathbf{u}} = \mathbf{u}_t - (t - s)\, \frac{d}{dt}\bar{\mathbf{u}}$，它可以只用一次前向模式的雅可比--向量积和一个停止梯度目标来训练。把参考速度 $\mathbf{u}_{\textrm{ref}}$ 的选择（预训练教师 $\hat{\mathbf{u}}$ 或条件速度 $\boldsymbol\epsilon - \mathbf{x}_0$）与时间域（$s = 0$ 或 $s \le t$）配对，就统一了一致性蒸馏、一致性训练、流映射蒸馏和 MeanFlow。在三团块混合分布和 Fashion-MNIST 上，从教师蒸馏的流映射保留了团块内的展宽，用 2 到 4 次学生跳跃即可达到教师 10 到 20 步欧拉步的水平；而无教师、用普通平方误差在带噪声的逐样本速度上训练的 MeanFlow 会收缩混合分布的团块。

## 练习

1. **一步与两步欧拉步。**
    1. 确定性采样器从纯噪声到 $t = 0$ 的单步
       无论什么路径，都从每个起点返回 $\mathbb{E}[\mathbf{x}_0]$，
       （:numref:`sec_diffusion-integration`）。$t$ 上的一步欧拉步
       $\mathbf{x} - \mathbf{u}_1(\mathbf{x})$，在余弦路径
       $\alpha_t = \cos\frac{\pi t}{2}$、$\sigma_t = \sin\frac{\pi t}{2}$ 上
       是否也是如此？那一步返回什么？为什么 $t$ 上的
       欧拉步依赖路径，而 $\bar\sigma$ 上的步
       不依赖？
    1. 设数据是一维的两个点 $\pm a$，等概率，取线性路径。
       证明
       $\mathbb{E}[x_0 \mid x_t = x] = a \tanh\big(a (1 - t) x / t^2\big)$，
       且长度为 $\tfrac12$ 的两步欧拉步把起点 $x$ 映射到
       $a \tanh(a x)$。:numref:`subsec_mdl-fm-two-point` 给出了这个例子的
       精确流。
    1. 当 $a = 2$ 时，两步样本中有多少比例落在数据点的 $0.1$ 以内？
       精确流映射 $\Phi_{1 \to 0}$ 把 $x$ 送到
       哪里？
   :exlabel:`ex_few-step-one-step-mean`
1. [代码] **混合分布上的重流。** ● 重流 :cite:`Liu.Gong.Liu.2022`
   在一个噪声向量与当前模型从它生成的样本所组成的配对上
   重新训练速度模型。
    1. 采样 20,000 个噪声向量，用五十步欧拉步积分本节的教师，
       然后在这些配对上用速度损失和教师的设置
       训练一个新的 `TimeMLP`。
    1. 报告新模型在 1、2、4 和 10 步欧拉步下的权重与游离比例，
       以及其五十步轨迹与弦之间的平均距离，
       并与教师的相同量并列。
    1. 重流消除了教师的哪些误差，继承了哪些，又引入了哪些？
       再做一轮对每个量会有什么影响？
   :exlabel:`ex_few-step-reflow`
1. **拉格朗日损失。** ● :citet:`Boffi.Albergo.VandenEijnden.2025`
   使用拉格朗日恒等式来训练流映射。
    1. 把 :eqref:`eq_diffusion-flow-map` 代入 $\partial_s
       \Phi_{t \to s}(\mathbf{x}) = \mathbf{u}_s(\Phi_{t \to s}(\mathbf{x}))$，
       推导出一个关于 $\bar{\mathbf{u}}$ 的恒等式，
       其中要涉及跳跃输出处的速度。
    1. 为什么条件速度 $\boldsymbol\epsilon - \mathbf{x}_0$ 不能
       用于这个恒等式，因而需要速度模型？证明流映射自身的
       速度 $\bar{\mathbf{u}}(\cdot, s, s)$ 可以使用，
       这样一个网络就能自我训练。
    1. [代码] 在混合分布上训练这样一个学生，并与
       MeanFlow 学生在游离比例和每步训练代价上进行比较。
   :exlabel:`ex_few-step-lagrangian`
1. [代码] **停止梯度与加权。** :eqref:`eq_diffusion-flow-map-loss`
   的两个细节决定了它的极小值是什么。
    1. 把 `flow_map_error` 复制到某个单元，去掉目标上的
       停止梯度。用这个损失在混合分布上训练 MeanFlow 学生，
       报告其一步的权重、游离比例和展宽。写出目标参与求导时
       损失的梯度，指出停止梯度去掉的那一项。网络可以改变什么，
       能在不满足 :eqref:`eq_diffusion-meanflow` 的情况下
       降低这个损失？
    1. Song 等人改用学生权重的移动平均来计算目标。
       用 `d2l.EMA` 实现并比较。
    1. MeanFlow 在 ImageNet 上的配方 :cite:`Geng.Deng.Bai.ea.2025` 把
       每个样本的平方误差 $e$ 除以固定的 $e + c$，其中 $c$ 很小，
       于是梯度就是 $\log(e + c)$ 的梯度。平方误差由目标的
       条件均值最小化；加权后的损失会把极小值放在哪个值附近？
       没有教师时，混合分布某个带噪点处的目标散布在三个团块上：
       先预测一次跳跃样本的团块权重，再用这个权重和
       $c = 10^{-3}$ 训练 MeanFlow 学生，
       并加以验证。
    1. 对于一张 $28 \times 28$ 图像，$e$ 是 784 个平方误差之和。
       请论证：在相同 $(s, t)$ 下，它在样本之间的变化
       比二维情形小得多，因此该权重主要起
       跨时刻加权的作用。混合分布上的实验对图像上的这个
       配方说明了什么，又没有说明什么？
   :exlabel:`ex_few-step-stop-gradient`
1. [代码] **受引导的学生。** ● 如 :numref:`subsec_diffusion-images-guided`
   中的无分类器引导，每步要对网络求值两次。
   :citet:`Meng.Rombach.Gao.ea.2023` 把引导后的速度蒸馏到
   一个网络中，在减少步数之前先让每步的代价减半。请训练
   :numref:`sec_diffusion-images` 中按本节图像教师的方式、
   用 `time_freqs=slow` 训练的类条件 U-Net，
   并把它蒸馏成一个双时刻学生，其参考速度
   $\mathbf{u}_{\textrm{ref}}$ 为引导速度
   $\tilde{\mathbf{u}}$，即 `d2l.cfg(teacher, c, 2.0)`，其中 $c$ 为随机标签，
   并把标签作为学生的一个输入。
    1. 比较教师五十步引导欧拉步与学生一次、两次和
       四次跳跃的 FD，以及预测类别与所要求类别的
       一致程度。
    1. 每种情况下每个样本需要多少次网络求值？
    1. Meng 等人还把引导强度作为学生的输入。
       训练时你会怎样采样引导强度？这样得到的学生
       能提供什么在 $\gamma = 2$ 下蒸馏的学生做不到的能力？
   :exlabel:`ex_few-step-guided-student`
1. **匹配加噪分布。** ● 分布匹配蒸馏
   :cite:`Yin.Gharbi.Zhang.ea.2024` 沿梯度
   :eqref:`eq_diffusion-dmd-gradient` 训练一步生成器
   $\mathbf{x} = g_{\boldsymbol\theta}(\mathbf{z})$，其中 $q_{\boldsymbol\theta, t}$ 是
   加噪样本 $\mathbf{x}_t$ 的分布。
    1. 推导 :eqref:`eq_diffusion-dmd-gradient`。为什么来自
       $q_{\boldsymbol\theta, t}$ 自身对 $\boldsymbol\theta$ 的依赖的那一项
       会消失？
    1. 在一维中，设生成器为 $m + b z$（$b > 0$），数据为
       $\mathcal{N}(\mu, v)$。写出线性路径上
       $D_{\textrm{KL}}(q_t \,\|\, p_t)$ 的闭式表达式，
       并证明对每个 $t < 1$，$m = \mu$、$b^2 = v$ 是其唯一
       极小值点。
    1. 设数据为 $\tfrac12 \mathcal{N}(-2, 0.25) + \tfrac12 \mathcal{N}(2, 0.25)$。
       在 $t \in \{0.1, 0.3, 0.5, 0.9\}$ 下，对 $(m, b)$ 网格
       用数值积分求 $D_{\textrm{KL}}(q_t \,\|\, p_t)$，
       并找出每个 $t$ 处的极小值点。为什么 $t$ 很小时极小值接近 $\log 2$？把这个
       结果与 GAN 中的模式坍塌（:numref:`subsec_gan_mode_dropping`）以及
       噪声下模式的合并（练习
       :exref:`ex_mdl-fokker-planck-probability-flow-mode-merging`，见 :numref:`sec_mdl-fokker-planck-probability-flow`）。
       对高斯生成器而言，把各层加权偏向较大的 $t$ 有什么好处？
       而不加权又无法获得什么？
   :exlabel:`ex_few-step-matching-noised`

[Discussions](https://d2l.discourse.group/t/36893)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §17.8]{.kicker}

少步生成：流映射、一致性与蒸馏<br>**弯曲的 ODE 轨迹 · 修正流与重流 · 流映射与平均速度 · MeanFlow 恒等式 · 一致性模型 · DMD**
:::
:::

::: {.slide title="为什么标准扩散模型不能只走一步？"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **速度 $\neq$ 位移：** 速度网络 $\mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t)$ 预测的是时刻 $t$ 的瞬时切线 $d\mathbf{x}_t/dt$，而不是通往 $t = 0$ 的弦。
- **弯曲轨迹导致切线过冲：** 即使有精确速度场 $\mathbf{u}_t$，从 $t = 1$ 出发的一步欧拉跳跃也沿着 $\mathbf{u}_1(\mathbf{x}_1) = \mathbf{x}_1 - \mathbb{E}[\mathbf{x}_0]$，把所有样本坍缩到全局均值 $\mathbb{E}[\mathbf{x}_0]$。
- **通往 1 到 4 步的两条路线：** 通过**重流 / 流映射**拉直或积分轨迹，或通过 **DMD / ADD** 直接匹配密度。
:::

::: {.col .fig .big}
@fig:ch17-diff-tangent-overshoot
:::
:::
:::

::: {.slide title="量化精确速度场上少步欧拉步的失败"}
[二维混合分布上的 1、2、4 和 10 步欧拉步]{.kicker}

从 $20{,}000$ 个高斯起点出发，对精确的混合速度 `mix.velocity` 运行欧拉法，给出少步生成器必须超越的基准：

::: {.cols .vc}
::: {.col}
- **1 步欧拉步：** 把 $100\%$ 的起点坍缩到团块之间空谷中的 $(-0.5, -0.7)$（`weights` 为 $[1, 0, 0]$，$100\%$ 游离）。
- **2 步欧拉步：** 分成三簇，但留下**约 $25\%$ 的游离样本**，并把团块权重严重扭曲为 **$[0.64, 0.22, 0.14]$**（对比 $[0.50, 0.30, 0.20]$），因为前半步把所有点拉向离团块 1 最近的 $(-0.5, -0.7)$。
- **4 步与 10 步欧拉步：** $4$ 步时游离比例仍约为 $6.5\%$，到 $10$ 步才降到约 $2\%$（真实数据约 $1\%$）。
:::

::: {.col .fig}
@!few-step-the-average-where-the-data-are-not
:::
:::
:::

::: {.slide title="修正流与重流：拉直轨迹"}
[沿 ODE 弦重新配对噪声与数据]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathcal{L}_{\textrm{Reflow}}(\boldsymbol\theta) = \mathbb{E}_{\mathbf{z}, t}\Big[\big\|\mathbf{u}_{\boldsymbol\theta}\big((1 - t)\hat{\mathbf{x}}_0 + t\mathbf{z},\; t\big) - (\mathbf{z} - \hat{\mathbf{x}}_0)\big\|^2\Big]$$

- **为什么独立的弦会让 ODE 弯曲：** 独立采样的线段 $(1-t)\mathbf{x}_0 + t\boldsymbol\epsilon$ 处处相交，迫使不能相交的边缘 ODE 轨迹绕过交点。
- **重流（Liu、Gong 与 Liu，2022）：** 把噪声 $\mathbf{z}$ 与教师 ODE 的终点 $\hat{\mathbf{x}}_0 = \Phi_{1 \to 0}(\mathbf{z})$ 配对，得到几乎不相交的弦，但需要生成完整的合成数据集，并继承教师的误差。
:::

::: {.col .fig}
@fig:ch17-diff-reflow-straightening
:::
:::
:::

::: {.slide title="流映射与平均速度场"}
[学习 ODE 的解而非其导数]{.kicker}

除了通过重新配对数据来拉直轨迹，我们还可以训练网络输出**流映射** $\Phi_{t \to s}(\mathbf{x}_t)$——即经过 $(\mathbf{x}_t, t)$ 的 ODE 轨迹在时刻 $s \le t$ 到达的确切位置：

::: {.cols .vc}
::: {.col}
$$\Phi_{t \to s}(\mathbf{x}_t) = \mathbf{x}_t - \int_s^t \mathbf{u}_\tau(\mathbf{x}_\tau)\,d\tau = \mathbf{x}_t - (t - s)\,\bar{\mathbf{u}}(\mathbf{x}_t, s, t)$$

- **平均速度 $\bar{\mathbf{u}}(\mathbf{x}_t, s, t)$：** 弯曲轨迹在 $[s, t]$ 上的时间平均速度。
- **零步长处的边界条件（$s \to t$）：** 当 $s \to t$ 时，平均速度退化为瞬时速度：
  $$\bar{\mathbf{u}}(\mathbf{x}_t, t, t) = \mathbf{u}_t(\mathbf{x}_t)$$
- **单步与多步采样：** 一次求值 $\mathbf{x}_1 - \bar{\mathbf{u}}(\mathbf{x}_1, 0, 1)$ 就从噪声直接跳到数据。
:::

::: {.col .fig}
![](../img/mdl-diffusion-flow-map.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="实例：一维高斯数据上的精确流映射"}
[为什么平均速度保留展宽而欧拉步会坍缩]{.kicker}

::: {.cols .vc}
::: {.col}
$$\Phi_{t \to s}(x) = (1 - s)\,m + \frac{k_s}{k_t}\big(x - (1 - t)\,m\big)$$

- **精确的分位数保持：** 对 $x_0 \sim \mathcal{N}(2, 0.5^2)$，$k_t = \sqrt{0.25(1-t)^2 + t^2}$，一维 ODE 把标准化的 z 分数从 $t=1$（$k_1 = 1$）保持到 $s=0$（$k_0 = 0.5$）。
- **一步欧拉跳跃（$u_1(x) = x - 2$）：** 落在 $x - (x - 2) = \mathbf{2}$，方差坍缩为零。
- **一步流映射跳跃（$\bar{u}(x, 0, 1) = 0.5x - 2$）：** 落在 $x - (0.5x - 2) = \mathbf{2 + 0.5x} \sim \mathcal{N}(2, 0.5^2)$。
:::

::: {.col .fig}
@fig:ch17-diff-1d-flow-map
:::
:::
:::

::: {.slide title="刻画流映射的三个微分恒等式"}
[组合、拉格朗日与欧拉形式]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 组合（半群）：** $\Phi_{r \to s}(\Phi_{t \to r}(\mathbf{x}_t)) = \Phi_{t \to s}(\mathbf{x}_t)$，使用在 $r$ 处的两次学生求值且不需要导数（渐进蒸馏、捷径模型）。
- **2. 拉格朗日（移动终点 $s$）：** $\partial_s \Phi_{t \to s}(\mathbf{x}_t) = \mathbf{u}_s(\Phi_{t \to s}(\mathbf{x}_t))$，在落点 $\Phi_{t \to s}(\mathbf{x}_t)$ 处求值速度 $\mathbf{u}_s$。
- **3. 欧拉（移动起点 $t$）：** $\partial_t \Phi_{t \to s} + (\nabla_{\mathbf{x}}\Phi_{t \to s})\mathbf{u}_t = \mathbf{0}$，通过一次前向模式 JVP 在起点 $\mathbf{x}_t$ 处求值速度 $\mathbf{u}_t$（一致性模型、MeanFlow）。
:::

::: {.col .fig .big}
@fig:ch17-diff-three-flowmap-ids
:::
:::
:::

::: {.slide title="一致性模型：学习直达 t = 0 的跳跃"}
[沿轨迹强制不变性]{.kicker}

::: {.cols .vc}
::: {.col}
$$\frac{d}{dt}f_{\boldsymbol\theta}(\mathbf{x}_t, t) = \partial_t f_{\boldsymbol\theta}(\mathbf{x}_t, t) + \big(\nabla_{\mathbf{x}} f_{\boldsymbol\theta}(\mathbf{x}_t, t)\big)\,\mathbf{u}_t(\mathbf{x}_t) = \mathbf{0}$$

- **固定终点 $s = 0$（Song 等人，2023）：** 在每条轨迹上强制 $f_{\boldsymbol\theta}(\mathbf{x}_t, t) = \Phi_{t \to 0}(\mathbf{x}_t)$，边界条件为 $f_{\boldsymbol\theta}(\mathbf{x}_0, 0) = \mathbf{x}_0$。
- **为什么多步采样需要随机重新加噪：** 因为 $f_{\boldsymbol\theta}$ 只跳到 $s = 0$，第二步必须用新噪声 $\boldsymbol\epsilon'$ 把 $\hat{\mathbf{x}}_0$ 重新破坏到 $t = 0.5$，从而失去 ODE 的确定性双射。
:::

::: {.col .fig}
@fig:ch17-diff-consistency-renoise
:::
:::
:::

::: {.slide title="推导双时刻 MeanFlow 恒等式"}
[平均速度的精确回归目标]{.kicker}

::: {.cols .vc}
::: {.col}
$$\bar{\mathbf{u}}(\mathbf{x}_t, s, t) = \mathbf{u}_t(\mathbf{x}_t) - (t - s)\,\frac{d}{dt}\bar{\mathbf{u}}(\mathbf{x}_t, s, t)$$

- **乘积法则推导（Geng 等人，2025）：** 在固定 $s$ 下对 $(t - s)\,\bar{\mathbf{u}}(\mathbf{x}_t, s, t) = \int_s^t \mathbf{u}_\tau(\mathbf{x}_\tau)\,d\tau$ 关于 $t$ 求导，得到 $\bar{\mathbf{u}}$ 的显式不动点目标。
- **一次前向模式 JVP：** 沿 $d\mathbf{x}_t/dt = \mathbf{u}_t$，全导数 $\frac{d}{dt}\bar{\mathbf{u}} = \partial_t\bar{\mathbf{u}} + (\nabla_{\mathbf{x}}\bar{\mathbf{u}})\mathbf{u}_t$ 就是沿切向量 $(\mathbf{u}_t, 1)$ 的一次 JVP。
:::

::: {.col .fig}
@fig:ch17-diff-meanflow-jvp
:::
:::
:::

::: {.slide title="统一的流映射损失与停止梯度规则"}
[一个方程统一四种少步方法]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathcal{L}_{\textrm{FM}}(\boldsymbol\theta) = \mathbb{E}\!\left[\Big\|\bar{\mathbf{u}}_{\boldsymbol\theta}(\mathbf{x}_t, s, t) - \mathrm{sg}\!\Big[\mathbf{u}_{\textrm{ref}} - (t - s)\,\big(\partial_t\bar{\mathbf{u}}_{\boldsymbol\theta} + (\nabla_{\mathbf{x}}\bar{\mathbf{u}}_{\boldsymbol\theta})\mathbf{u}_{\textrm{ref}}\big)\Big]\Big\|^2\right]$$

- **2×2 统一：** 在教师 $\hat{\mathbf{u}}_{\boldsymbol\phi}$ 与条件速度 $\boldsymbol\epsilon - \mathbf{x}_0$ 之间、以及 $s = 0$ 与 $s \le t$ 之间做出选择，就得到**一致性蒸馏**、**流映射蒸馏**、**一致性训练**和 **MeanFlow**。
- **必需的停止梯度 $\mathrm{sg}[\cdot]$：** 把目标内的 $\boldsymbol\theta$ 冻结住，可以防止学生通过坍缩 $\nabla_{\mathbf{x}}\bar{\mathbf{u}}_{\boldsymbol\theta}$ 来最小化方差。
:::

::: {.col .fig}
@fig:ch17-diff-unified-fm-loss
:::
:::
:::

::: {.slide title="实现流映射误差与慢时间嵌入" layout="tight"}
[避免时间特征中的 JVP 不稳定]{.kicker}

在代码中，`flow_map_error` 在一次 `jvp` 调用里同时求出 $\bar{\mathbf{u}}_{\boldsymbol\theta}$ 及其方向导数 $d\bar{\mathbf{u}}_{\boldsymbol\theta}/dt$：

@few-step-average-velocity-and-the-meanflow-identity

:::

::: {.slide title="实现流映射误差与慢时间嵌入（续）" layout="tight"}
[避免时间特征中的 JVP 不稳定]{.kicker}

- **为什么流映射使用较慢的正弦时间频率（`slow = (1e-4, 1.0)`）：**
  - 对 $\sin(\omega t)$ 关于 $t$ 求导，会把该特征乘上角频率：$\frac{d}{dt}\sin(\omega t) = \omega\cos(\omega t)$。
  - 标准扩散嵌入使用的 $\omega$ 最高到 $64$ 或 $1{,}000$，会把目标内的 JVP 梯度放大 $64\times$ 到 $1{,}000\times$，使一致性训练不稳定（Lu 与 Song，2025）。把 $\omega$ 限制在 $\le 1.0$ 可让时间导数保持为 $O(1)$。
:::

::: {.slide title="在二维混合分布上训练三种少步学生"}
[蒸馏与无教师 MeanFlow 的对比]{.kicker}

用一个训练了 20,000 步的教师 `TimeMLP`，我们为三种学生类型各训练六个随机种子（`seeds 2..7`）——`consistency`（$s = 0$，有教师）、`distillation`（$s \le t$，有教师）和 `MeanFlow`（$s \le t$，无教师）：

@!few-step-on-the-running-example-1

- **为什么蒸馏损失趋近 $0$，而 MeanFlow 停留在约 $80$：**
  - 蒸馏学生回归到教师给出的 $(\mathbf{x}_t, s, t)$ 的确定性函数，达到约 $0.03$ 到 $0.08$。
  - MeanFlow 把带噪声的逐样本条件速度 $\boldsymbol\epsilon - \mathbf{x}_0$ 同时代入 $\mathbf{u}_{\textrm{ref}}$ 和 JVP 切向量 $(\mathbf{u}_{\textrm{ref}}, 1)$，造成很大的不可约条件方差下界（约 $76$ 到 $85$）。
:::

::: {.slide title="在二维混合分布上对少步学生做基准测试"}
[六个训练种子下的 1、2 和 4 次求值]{.kicker}

我们在 $20{,}000$ 个高斯起点上评估全部 18 个训练好的学生网络，并与教师的 50 步欧拉步和真实数据对比：

@!few-step-on-the-running-example-2[out=2]
:::

::: {.slide title="在二维混合分布上对少步学生做基准测试（结果）" layout="tall-output"}
[六个训练种子下的 1、2 和 4 次求值]{.kicker}

六个种子各自的团块权重误差、团块之间游离样本的比例，以及团块内的展宽：

@!few-step-on-the-running-example-2[out=1]
:::

::: {.slide title="分析无教师情形下的团块收缩缺陷"}
[为什么预训练教师的速度值得拥有]{.kicker}

把双时刻 `distillation` 的六个独立种子与无教师的 `MeanFlow` 比较，可以分离出用 $\boldsymbol\epsilon - \mathbf{x}_0$ 替换教师边缘速度 $\hat{\mathbf{u}}_t(\mathbf{x}_t)$ 的确切影响：

| 方法与步数预算 | 团块权重最大误差（6 个种子） | 游离比例（$>3s$） | 团块内展宽 | 关键发现 |
| :--- | :--- | :--- | :--- | :--- |
| **真实混合数据** | $0.005$（采样噪声） | $1.1\%$ | **$0.474$** | *（真值目标）* |
| **教师（50 步欧拉步）** | $0.003$ | $1.5\%$ | **$0.46$** | 与数据分布高度吻合 |
| **一致性（$s=0$），1 次跳跃** | $0.002$–$0.006$ | $1.9\%$–$2.1\%$ | **$0.453$–$0.463$** | 一步的权重与展宽都很准确 |
| **蒸馏（$s \le t$），1 / 2 / 4 次跳跃** | $0.001$–$0.006$（全部种子） | $2.0\% \to \mathbf{1.0\%}$ | **$0.45$–$0.47$** | 保持展宽与确定性映射 |
| **MeanFlow（无教师），1 / 4 次跳跃** | $\le 0.007 \to$ 最高 $\mathbf{0.02}$ | $\approx 4\% \to \approx 1\%$ | **$0.31$–$0.34 \to 0.35$–$0.39$** | **团块展宽收缩约 $30\%$（1 次跳跃）、$15$–$25\%$（4 次跳跃）** |

::: {.d2l-note .warn}
**为什么带噪声的 JVP 切向量会收缩展宽：** 当 $\boldsymbol\epsilon - \mathbf{x}_0$ 驱动 JVP 切向量时，修正项 $(t - s)\,d\bar{\mathbf{u}}/dt$ 的高方差使学生拟合不足曲率修正——部分退回到会缩小团块方差的粗糙欧拉大步。
:::
:::

::: {.slide title="在 Fashion-MNIST 上蒸馏少步 U-Net 学生" layout="tight"}
[零初始化的间隔条件注入]{.kicker}

要把我们这个 $1.2\text{M}$ 参数的 Fashion-MNIST 速度 U-Net 蒸馏成双时刻流映射 `UNetFlowMap`，我们把学生初始化为教师的一份完全相同的拷贝，并通过一个**零初始化的线性层**注入步长间隔 $t - s$：

@few-step-average-velocity-and-the-meanflow-identity-2

:::

::: {.slide title="在 Fashion-MNIST 上蒸馏少步 U-Net 学生（续）" layout="tight"}
[零初始化的间隔条件注入]{.kicker}

- **以教师的速度作为热启动：** 因为 `self.gap` 初始化为零，在第 $0$ 步有 $\bar{\mathbf{u}}_{\boldsymbol\theta}(\mathbf{x}_t, s, t) = \hat{\mathbf{u}}_{\textrm{teacher}}(\mathbf{x}_t, t)$。

- **50% 的对角锚点（$s = t$）：** 每个小批量中有一半设 $s = t$（此时目标就是教师的瞬时速度 $\hat{\mathbf{u}}_{\textrm{teacher}}$），使学生在 $5{,}000$ 次更新中学习长跳跃 $s < t$ 时不会忘记切向量场。

:::

::: {.slide title="Fashion-MNIST 上教师欧拉步与学生跳跃的对比" layout="tight"}
[1 到 50 次求值的 FD 变化]{.kicker}

在 $1{,}000$ 张共享的噪声图像上评估教师（$1$ 到 $50$ 步欧拉步）和两个蒸馏学生（`seed 2, 3`，跳 $1, 2, 4$ 次），显示出巨大的少步收益：

::: {.cols .vc}
::: {.col}
- **1 次求值：** 教师的欧拉步坍缩到灰色数据集均值（$\mathrm{FD} \approx 160$），而学生 1 次跳跃得分 **$\mathrm{FD} \approx 11.5$**（低 $14\times$）。
- **2 次求值：** 教师的欧拉步得 $\mathrm{FD} \approx 80$，而学生 2 次跳跃达到 **$\mathrm{FD} \approx 4.5$ 到 $5$**（优于教师 10 步的约 $7$）。
- **4 次求值：** 学生达到 **$\mathrm{FD} \approx 3.7$**，与教师 20 步欧拉步（$3.5$ 到 $4$）相当，并在 50 步教师（$2.6$）的 $1.4\times$ 以内。
:::

::: {.col}
@!few-step-on-images-3
:::
:::
:::

::: {.slide title="轨迹保持：教师欧拉步与学生"}
[对比 50 步教师、2 步教师与 1 到 2 次学生跳跃]{.kicker}

`UNetFlowMap` 遵循教师的确定性 ODE，因此每一列都从相同的噪声 $\mathbf{z}_i$ 出发，得到**同一件衣物**：

@!few-step-on-images-4

- **第 1 行与第 2 行（教师 50 步与 2 步欧拉步）：** 两步欧拉步产生模糊、低对比度的重影，常常连衣物的类别都认不出来。
- **第 3 行与第 4 行（学生 1 次与 2 次跳跃）：** 即使**单次跳跃**（第 3 行）也在几乎每一列恢复了 50 步教师的衣物轮廓与色调；**两次跳跃**（第 4 行）让边缘和纹理接近教师的质量。
:::

::: {.slide title="分布匹配蒸馏（DMD）与判别器"}
[匹配边缘密度而非 ODE 轨迹]{.kicker}

::: {.cols .vc}
::: {.col}
$$\nabla_{\boldsymbol\theta} D_{\textrm{KL}}\big(q_{\boldsymbol\theta, t} \,\|\, p_t\big) = \mathbb{E}_{\mathbf{z}, \boldsymbol\epsilon}\!\left[\big(\underbrace{\nabla \log q_{\boldsymbol\theta, t}(\mathbf{x}_t)}_{\text{online fake score}} - \underbrace{\nabla \log p_t(\mathbf{x}_t)}_{\text{frozen teacher score}}\big)^\top \frac{\partial \mathbf{x}_t}{\partial \boldsymbol\theta}\right]$$

- **分布匹配蒸馏（DMD；Yin 等人，2024）：** 对一步生成的伪样本 $\mathbf{x}_t = (1-t)g_{\boldsymbol\theta}(\mathbf{z}) + t\boldsymbol\epsilon$ 重新加噪，并在各噪声水平 $t$ 上沿反向 KL 分数差下降。
- **与流映射的权衡：** 加入针对真实图像的对抗判别器（ADD / DMD2）可以在一步内超过教师的 FD，但放弃了 ODE 轨迹的确定性双射 $\mathbf{z} \leftrightarrow \mathbf{x}_0$。
:::

::: {.col .fig}
@fig:ch17-diff-dmd-two-scores
:::
:::
:::

::: {.slide title="概念检查：流映射、MeanFlow 与停止梯度"}
[检验你的理解]{.kicker}

检验你对流映射恒等式与少步蒸馏的理解：

1. **在一维高斯分布上验证 MeanFlow 恒等式：** 对 $x_0 \sim \mathcal{N}(2, 0.5^2)$，在 $s = 0, t = 1$ 时我们得到 $\bar{u}(x, 0, 1) = 0.5x - 2$ 与瞬时速度 $u_1(x) = x - 2$。根据 MeanFlow 恒等式 $\bar{u} = u_1 - (1 - 0)\frac{d}{dt}\bar{u}$，在 $t = 1$ 处全导数 $\frac{d}{dt}\bar{u}(x_t, 0, t)$ 必须等于多少？
2. **为什么两步的团块权重偏向最重的团块：** 在权重为 $(0.5, 0.3, 0.2)$ 的二维混合分布上，为什么在精确速度场上走两步欧拉步会把 $0.64$ 的权重分给团块 1，而不是 $0.50$？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 由 MeanFlow 恒等式，$\frac{d}{dt}\bar{u} = u_1(x) - \bar{u}(x, 0, 1) = (x - 2) - (0.5x - 2) = \mathbf{0.5\,x}$。（直接地：沿轨迹 $\bar{u}(x_t, 0, t) = (x_t - x_0)/t$，所以在 $t = 1$ 处 $\frac{d}{dt}\bar{u} = (u_t - \bar{u})/t = 0.5x$。）
2. 在 $t = 1$ 时，前半步把每个点都瞄准全局数据均值 $\mathbb{E}[\mathbf{x}_0] = (-0.5, -0.7)$，它在空间上离最重的团块 $(-2.5, -1.5)$ 最近，于是把更多质量推入 $t = 0.5$ 时团块 1 的吸引域。
:::
:::

::: {.slide title="概念检查：流映射、MeanFlow 与停止梯度（续）"}
[检验你的理解]{.kicker}

3. **在 2 次 NFE 下保持噪声到图像的配对：** 在一致性模型（$s = 0$）、双时刻流映射（$s \le t$）和对抗蒸馏的一步生成器中，哪种模型产生的两次求值样本仍是初始噪声 $\mathbf{z}$ 的纯确定性函数？

::: {.d2l-note .fragment .fade-up}
**答案：**

3. **只有双时刻流映射（$\bar{\mathbf{u}}(\mathbf{x}_t, s, t)$）：** 它沿同一条 ODE 轨迹把两次确定性跳跃 $\Phi_{0.5 \to 0}(\Phi_{1 \to 0.5}(\mathbf{z}))$ 复合起来，而一致性模型和一步生成器必须在 $t = 0.5$ 处注入新的随机噪声 $\boldsymbol\epsilon'$。
:::
:::

::: {.slide title="小结：少步生成的范式"}
[关键要点]{.kicker}

| 方法 | 网络输出与定义域 | 训练要求 | 多步机制 | 主要优势与局限 |
| :--- | :--- | :--- | :--- | :--- |
| **欧拉 ODE 求解器** | 瞬时速度 $\mathbf{u}_t(\mathbf{x}_t)$ | 标准 CFM 回归 | $K$ 次切线步 | $K = 1$ 时坍缩到 $\mathbb{E}[\mathbf{x}_0]$；需要 $20$ 到 $50$ 次 NFE |
| **重流（修正流）** | 瞬时速度 $\mathbf{u}_t(\mathbf{x}_t)$ | 在教师配对 $(\hat{\mathbf{x}}_0, \mathbf{z})$ 上重训 | 拉直后的欧拉步 | 拉直了弦，但继承教师样本误差 |
| **一致性蒸馏** | 终点 $\Phi_{t \to 0}(\mathbf{x}_t)$（$s = 0$） | 预训练教师 + 1 次 JVP | 在 $t'$ 处随机重新加噪 | 一步跳跃效果好；第二步需要新噪声 $\boldsymbol\epsilon'$ |
| **流映射蒸馏** | 平均速度 $\bar{\mathbf{u}}(\mathbf{x}_t, s, t)$ | 预训练教师 + 1 次 JVP | 确定性跳跃 $t \to r \to s$ | 保持团块展宽与噪声到样本的双射（$2$ 次跳跃 $\approx 15$ 步欧拉步） |
| **MeanFlow** | 平均速度 $\bar{\mathbf{u}}(\mathbf{x}_t, s, t)$ | 无教师（$\boldsymbol\epsilon - \mathbf{x}_0$）+ 1 次 JVP | 确定性跳跃 $t \to r \to s$ | 省去教师训练，但带噪声的切向量会收缩展宽 |
| **DMD / 对抗（ADD）** | 一步生成器 $g_{\boldsymbol\theta}(\mathbf{z})$ | 教师 + 伪分数 / 判别器 | 多于 1 步时重新加噪 | 一步即可匹配或超过教师的 FD；失去 ODE 可逆性 |
:::
