# 通过积分采样
:label:`sec_diffusion-integration`

沿高斯路径训练的网络，在每一个噪声水平 $t \in [0, 1]$ 上都预测边缘速度 $\mathbf{u}_t(\mathbf{x})$（等价地，得分 $\nabla \log p_t(\mathbf{x})$）。为什么把这个确定性向量场从 $t = 1$ 处的 $\mathbf{x}_1 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ 反向积分到 $t = 0$，就能得到服从 $p_0$ 分布的样本，并且模式权重恰为 $0.5, 0.3, 0.2$——而固定水平的 Langevin 链却错过了这些权重？

这一保证来自概率传输的*连续性方程*。由于每一朵条件高斯云 $p_t(\mathbf{x} \mid \mathbf{x}_0)$ 在其条件速度下都满足质量守恒，对 $p(\mathbf{x}_0)$ 取平均即可表明，边缘密度 $p_t$ 是由后验均值速度 $\mathbf{u}_t(\mathbf{x})$ 传输的。:citet:`song2021score` 通过这一*概率流 ODE* 表述了确定性采样，而 :citet:`ho2020denoising` 则通过随机的反向马尔可夫链采样；我们将说明，DDPM 的每个祖先步在一阶意义下都可分解为概率流 ODE 的一个 Euler 步，再加上当前噪声水平下的一个 Langevin 步。本节推导这两种采样器，用与路径无关的 $(\bar{\mathbf{x}}, \bar\sigma)$ 坐标表示 ODE，并在三模式混合上把训练好的网络与精确 oracle 作比较。

```{.python .input #integration-sampling-by-integration-1}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #integration-sampling-by-integration-1}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #integration-sampling-by-integration-2}
%%tab pytorch
torch.set_float32_matmul_precision('high')  # tf32 matmuls on tensor cores
```

每一节都作为独立的 notebook 运行，因此下面的单元重建了 :numref:`sec_diffusion-gaussian-paths` 中我们需要的东西：三模式混合，以及它的两条路径——方差保持（VP）路径与线性路径。它还定义了该混合在任意点和噪声水平下的精确后验均值 $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$，代码里称之为 `oracle`，与上一节相同。随后它重新训练两个网络，分别对应本节的两种采样器：用于流的线性路径上的速度模型，以及用于 DDPM 链的 VP 路径上的噪声模型。配方与上一节相同，只是步数减半，两万步就足够了。为说明这一点，该单元打印最后一千步的平均训练损失，可与上一节的下界作比较：速度约为 $4.9$，噪声约为 $0.54$。两次训练合在一块 GPU 上大约需要一分钟。

```{.python .input #integration-sampling-by-integration-3}
%%tab pytorch
device = d2l.try_gpu()
mix = d2l.GaussianMixture.three_modes(device)
vp, linear = d2l.GaussianPath.vp(), d2l.GaussianPath.linear()

def oracle(x, alpha, sigma):
    """The exact posterior means (x0_hat, eps_hat) of the mixture at x."""
    x0_hat = mix.posterior_mean(x, alpha, sigma)
    a, s = (torch.as_tensor(v, device=x.device).reshape(-1, 1)
            for v in (alpha, sigma))
    return x0_hat, (x - a * x0_hat) / s

num_steps = 20_000
torch.manual_seed(1)
_, ema_v, losses_v = d2l.train_regression(
    d2l.TimeMLP(256, 3).to(device), d2l.regression_loss(linear, 'velocity'),
    lambda: mix.sample(512), num_steps, cosine=True, ema_half_life=700)
torch.manual_seed(2)
_, ema_eps, losses_eps = d2l.train_regression(
    d2l.TimeMLP(256, 3).to(device), d2l.regression_loss(vp, 'eps'),
    lambda: mix.sample(512), num_steps, cosine=True, ema_half_life=700)
print(f'loss over the last 1,000 steps: velocity '
      f'{losses_v[-1000:].mean().item():.3f}, '
      f'noise {losses_eps[-1000:].mean().item():.3f}')
```

```{.python .input #integration-sampling-by-integration-3}
%%tab jax
key = jax.random.key(0)
mix = d2l.GaussianMixture.three_modes()
vp, linear = d2l.GaussianPath.vp(), d2l.GaussianPath.linear()

def oracle(x, alpha, sigma):
    """The exact posterior means (x0_hat, eps_hat) of the mixture at x."""
    x0_hat = mix.posterior_mean(x, alpha, sigma)
    a, s = (jnp.reshape(jnp.asarray(v), (-1, 1)) for v in (alpha, sigma))
    return x0_hat, (x - a * x0_hat) / s

num_steps = 20_000
_, ema_v, losses_v = d2l.train_regression(
    d2l.TimeMLP(256, 3, rngs=nnx.Rngs(1)),
    d2l.regression_loss(linear, 'velocity'), lambda k: mix.sample(k, 512),
    num_steps, jax.random.key(1), cosine=True, ema_half_life=700)
_, ema_eps, losses_eps = d2l.train_regression(
    d2l.TimeMLP(256, 3, rngs=nnx.Rngs(2)), d2l.regression_loss(vp, 'eps'),
    lambda k: mix.sample(k, 512), num_steps, jax.random.key(2), cosine=True,
    ema_half_life=700)
print(f'loss over the last 1,000 steps: velocity '
      f'{float(losses_v[-1000:].mean()):.3f}, '
      f'noise {float(losses_eps[-1000:].mean()):.3f}')
```

两项损失都已到达下界：从回归任务上看，两个网络都没什么可学的了。它们在真正要紧的地方——样本上——离 oracle 有多近，是本节最后一部分的主题。

## 概率质量的传输

先来看速度场对密度做了什么。取一团服从 $p_t$ 的点云，让每个点在短时间内按其所在位置的速度 $\mathbf{u}_t(\mathbf{x})$ 移动。没有点被创造或销毁，因此 $\mathbf{x}$ 处的密度只能因流入的质量减去流出的质量而改变。单位时间内穿过一个小窗口的质量是密度乘以速度，即 $p_t \mathbf{u}_t$。这一流动从 $\mathbf{x}$ 周围的小盒子中带出的净流量（按单位体积计）就是它的散度 $\nabla \cdot (p_t \mathbf{u}_t) = \sum_i \partial (p_t u_{t,i}) / \partial x_i$，该处的密度恰以此速率下降。这就是流体力学中的*连续性方程*：

$$
\frac{\partial p_t(\mathbf{x})}{\partial t} = -\nabla \cdot \big(p_t(\mathbf{x})\, \mathbf{u}_t(\mathbf{x})\big).
$$

当密度与场满足该方程时，顺着场运动的点在任意时刻都保持着路径上的密度，无论正向还是反向。:numref:`sec_diffusion-gaussian-paths` 中的边缘速度与 $p_t$ 是否满足它呢？

先看一个干净点 $\mathbf{x}_0$。它的含噪版本构成高斯云 $\mathcal{N}(\alpha_t \mathbf{x}_0, \sigma_t^2 \mathbf{I})$，云中每个点都以条件速度 $\dot\alpha_t \mathbf{x}_0 + \dot\sigma_t \boldsymbol\epsilon$ 运动，其中 $\boldsymbol\epsilon = (\mathbf{x} - \alpha_t \mathbf{x}_0)/\sigma_t$ 是把它送到 $\mathbf{x}$ 的噪声。把这个场记作 $\mathbf{u}_t(\mathbf{x} \mid \mathbf{x}_0)$，它能正确地移动这一朵云：一个保持噪声 $\boldsymbol\epsilon$ 不变的点在任意时刻都位于 $\alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$，正是从该云中抽出的一个样本，因此云与其场满足连续性方程。边缘密度 $p_t$ 是这些云在数据上的平均，而方程对密度是线性的，于是把这些云的方程取平均，就得到 $p_t$ 的方程，右端是平均后的质量流。由贝叶斯公式，$p(\mathbf{x}_0)\, p_t(\mathbf{x} \mid \mathbf{x}_0) = p_t(\mathbf{x})\, p(\mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x})$，因此这一质量流是

$$
\begin{aligned}
\mathbb{E}_{\mathbf{x}_0}\big[p_t(\mathbf{x} \mid \mathbf{x}_0)\, \mathbf{u}_t(\mathbf{x} \mid \mathbf{x}_0)\big]
&= p_t(\mathbf{x})\, \mathbb{E}\big[\dot\alpha_t \mathbf{x}_0 + \dot\sigma_t \boldsymbol\epsilon \,\big|\, \mathbf{x}_t = \mathbf{x}\big] \\
&= p_t(\mathbf{x})\, \mathbf{u}_t(\mathbf{x}).
\end{aligned}
$$

中间的后验平均正是边缘速度的定义。因此所有云合在一起穿过 $\mathbf{x}$ 的质量，就是该处的密度乘以边缘速度，$p_t$ 与 $\mathbf{u}_t$ 满足连续性方程。后面几节的采样器都建立在这一结果之上。:numref:`sec_mdl-flow-matching-transport` 给出了它所需的条件与证明。

读者可能会反对说，平均后的速度并不会产生平均后的轨迹，这个反对是对的。条件路径（在线性路径上是直线）在任意时刻经过每一点，并且到处彼此交叉，而同一个场的两条轨迹绝不会在同一时刻相遇，因为在给定时刻一个点只有一个速度。跟随 $\mathbf{u}_t$ 的样本根本不跟随任何一条条件路径。:numref:`fig_diffusion-crossing-paths` 对一维双高斯混合画出了这两类曲线：橙色画出的噪声属于右侧模式的一个干净点，但它的轨迹却终止于左侧模式。上面的论证对单条轨迹什么也没说；它说的是这个场在每一时刻都复现了*密度*，而采样器需要的正是密度。

![一维双高斯混合在线性路径上的条件路径与轨迹。时间从 $t = 0$（底部）的数据走到 $t = 1$（顶部）的噪声，阴影表示密度 $p_t$。(a) 九对干净点 $\mathbf{x}_0$（叉号）与噪声 $\boldsymbol\epsilon$（圆点）的条件路径是直线，并且彼此交叉。(b) 从同样九个噪声出发的边缘场 $\mathbf{u}_t$ 的轨迹从不相交。橙色噪声沿其条件路径终止于右侧模式，沿其轨迹则终止于左侧模式。](../img/mdl-diffusion-crossing-paths.svg)
:label:`fig_diffusion-crossing-paths`

这就回答了我们的疑问。若精确求解，流不可能搞错模式权重，因为它在每一瞬间都守恒质量：一半噪声必须落入权重为二分之一的模式。Langevin 链一旦到达数据分布就会把它保持住，但没有任何东西把它们越过谷地送过去。退火阶梯在其较粗的水平上越过了谷地——那里噪声把谷地填平了——但需要多少水平和多少步，只能由我们去猜。流则从一个已知的密度（标准高斯）出发，并有保证地把它搬运到数据上。仍可能出错的有两处：我们的步只近似了解，我们的网络只近似了场。本节余下的部分对二者逐一度量。

于是，采样器从 $p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$ 中抽取 $\mathbf{x}$，并求解常微分方程

$$
\frac{d\mathbf{x}}{dt} = \mathbf{u}_t(\mathbf{x}), \qquad \textrm{from } t = 1 \textrm{ down to } t = 0.
$$
:eqlabel:`eq_diffusion-flow-ode`

在任意时刻，它的解都是 $p_t$ 的一个样本，而在 $t = 0$ 时是数据的一个样本。:citet:`song2021score` 称其为*概率流 ODE*（:numref:`sec_mdl-probability-flow-ode`）。起点之后不再有任何随机性：一个样本的全部随机性都在它的起点里。

## 概率流 ODE 上的 Euler 法

ODE 的数值求解要走上许多小直线步。*Euler 法*（:numref:`sec_mdl-euler-runge-kutta`）把从 $1$ 到 $0$ 的时间切成 $K$ 个等长步，在每一步都逆着速度移动点：在 $t = 1, 1 - 1/K, \ldots, 1/K$ 处执行 $\mathbf{x} \leftarrow \mathbf{x} - \mathbf{u}_t(\mathbf{x})/K$。流需要多少步？一般数据难以推理，所以我们先从答案一目了然的数据出发，逐步加难，:citet:`Nakkiran.Bradley.Zhou.ea.2025` 也是这样做的。

### 从单点到数据均值

设数据只有一个点 $\mathbf{x}_0$。在线性路径上（$\alpha_t = 1 - t$、$\sigma_t = t$），时刻 $t$ 的点 $\mathbf{x}$ 携带噪声 $\boldsymbol\epsilon = (\mathbf{x} - (1 - t)\mathbf{x}_0)/t$，并以速度 $\boldsymbol\epsilon - \mathbf{x}_0 = (\mathbf{x} - \mathbf{x}_0)/t$ 运动。每条轨迹都是以恒定速度通向 $\mathbf{x}_0$ 的直线，而一个长度为 1 的 Euler 步 $\mathbf{x} \leftarrow \mathbf{x} - \mathbf{u}_1(\mathbf{x}) = \mathbf{x}_0$ 是精确的。有两个数据点时，场是这两个直线场按后验加权平均的结果，轨迹会在后验从一点切换到另一点的地方弯曲（:numref:`subsec_mdl-fm-two-point`）。

任何分布都是点质量的混合，其轨迹都会在后验犹豫不决的地方弯曲。在 $t = 1$ 时，后验完全犹豫不决。一个纯噪声点对它来自哪个干净点毫无说明，因此后验就是先验，于是

$$
\mathbf{u}_1(\mathbf{x}) = \mathbb{E}\big[\boldsymbol\epsilon - \mathbf{x}_0 \,\big|\, \mathbf{x}_1 = \mathbf{x}\big] = \mathbf{x} - \mathbb{E}[\mathbf{x}_0].
$$

因此一个长度为 1 的 Euler 步会把每个起点都送到数据的均值处。对我们的混合，在动手运行之前就能预测结果：$0.5\,(-2.5, -1.5) + 0.3\,(2.5, -1.5) + 0.2\,(0, 2.5) = (-0.5, -0.7)$，这是模式之间的一个点，离最近的模式超过四个标准差。为了看看更多步会怎样，我们在混合的线性路径精确场 `mix.velocity` 上运行 Euler 法，起点固定为五个：原点以及距它 $1.5$ 的四个点，分别用一步、十步和一百步。

```{.python .input #gaussian-paths-the-probability-flow-ode-and-euler-s-method}
%%tab pytorch
@torch.no_grad()
def euler(net, x, steps):
    """Euler's method on dx/dt = net(x, t), from t = 1 down to t = 0."""
    for k in range(steps, 0, -1):
        t = torch.full((len(x),), k / steps, device=x.device)
        x = x - net(x, t) / steps
    return x

starts = torch.tensor([[0.0, 0.0], [1.5, 0.0], [-1.5, 0.0], [0.0, 1.5],
                       [0.0, -1.5]], device=device)
ends = torch.stack([starts] + [euler(mix.velocity, starts, steps)
                               for steps in (1, 10, 100)], 1)
print('start          1 step          10 steps        100 steps')
for row in ends.tolist():
    print('  '.join(f'({x:5.2f}, {y:5.2f})' for x, y in row))
```

```{.python .input #gaussian-paths-the-probability-flow-ode-and-euler-s-method}
%%tab jax
def euler(net, x, steps):
    """Euler's method on dx/dt = net(x, t), from t = 1 down to t = 0."""
    for k in range(steps, 0, -1):
        t = jnp.full((len(x),), k / steps)
        x = x - net(x, t) / steps
    return x

starts = jnp.array([[0.0, 0.0], [1.5, 0.0], [-1.5, 0.0], [0.0, 1.5],
                    [0.0, -1.5]])
ends = jnp.stack([starts] + [euler(mix.velocity, starts, steps)
                             for steps in (1, 10, 100)], 1)
print('start          1 step          10 steps        100 steps')
for row in ends.tolist():
    print('  '.join(f'({x:5.2f}, {y:5.2f})' for x, y in row))
```

一步那一列正是预测的结果：五个起点全都落在 $(-0.50, -0.70)$，而那里没有任何数据。十步就已经把每个起点都送进某个模式，与一百步的终点相差约 $0.2$ 以内，而且总是落在靠近数据均值的一侧；较粗的步保留了一点一步的误差。现在看看每个起点到达的是*哪个*模式。原点、它下方的起点和它左侧的起点都终止于最重的模式，右侧的起点终止于右侧模式，上方的那个终止于顶部模式。这正是质量守恒在起作用：标准高斯的一半必须落入权重为二分之一的模式，因此该模式收集了最大一片起点区域，这里连高斯分布的中心也包含在内。终点也不在模式中心。原点终止于 $(-1.98, -1.30)$，距其中心约一个模式标准差。流是从噪声到数据的映射，每个起点都有自己的样本。

### 适用于所有路径的坐标

在 $t$ 上的 Euler 步依赖于路径。在 VP 路径上，噪声水平在 $t = 0.5$ 时仍为 $\sigma_t = 0.96$，到 $t = 0.1$ 才降到 $0.32$（:numref:`sec_diffusion-gaussian-paths`）：时间的前一半几乎不去除噪声，而其中三分之二集中在接下来的五分之二时间里。$t$ 上的一步按起点处的速率移动，在这样的曲线上，长步会错得很厉害（练习 :exref:`ex_integration-coordinates`）。因此库的采样器在一种坐标中迈步，在这种坐标下每条高斯路径看起来都一样。把路径除以 $\alpha_t$：

$$
\bar{\mathbf{x}} = \frac{\mathbf{x}_t}{\alpha_t} = \mathbf{x}_0 + \bar\sigma\, \boldsymbol\epsilon,
\qquad \bar\sigma = \frac{\sigma_t}{\alpha_t}.
$$

在这些坐标中，数据保持其尺度，只有噪声在增长：从数据处的 $\bar\sigma = 0$ 一直增长到纯噪声处的 $\bar\sigma = \infty$。每条路径都变成 :numref:`sec_diffusion-gaussian-paths` 中的方差爆炸（VE）路径，也就是退火阶梯向下走过的那条，而 $\bar\sigma$ 就是它的噪声水平。:citet:`Karras.Aittala.Aila.ea.2022` 用这种方式采样所有路径。这里上横线表示除以 $\alpha_t$，而不是 DDPM 的 $\bar\alpha_t = \alpha_t^2$ 中的平方（:numref:`tab_diffusion-notation`）。沿一条条件路径，$\bar{\mathbf{x}}$ 在 $\bar\sigma$ 中以斜率 $\boldsymbol\epsilon$ 作直线运动。边缘场就是这些斜率按后验平均的结果，即噪声预测：

$$
\frac{d\bar{\mathbf{x}}}{d\bar\sigma} = \hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}).
$$

对第一个式子取后验均值，得到 $\bar{\mathbf{x}}_t = \hat{\mathbf{x}}_0 + \bar\sigma_t \hat{\boldsymbol\epsilon}$，因此从 $\bar\sigma_t$ 下降到 $\bar\sigma_s$ 的一个 Euler 步为 $\bar{\mathbf{x}}_s = \bar{\mathbf{x}}_t + (\bar\sigma_s - \bar\sigma_t)\hat{\boldsymbol\epsilon} = \hat{\mathbf{x}}_0 + \bar\sigma_s \hat{\boldsymbol\epsilon}$，再乘以 $\alpha_s$，得到

$$
\mathbf{x}_s = \alpha_s\, \hat{\mathbf{x}}_0 + \sigma_s\, \hat{\boldsymbol\epsilon}.
$$

于是一步既预测了干净点也预测了噪声，并把它们放到下一个水平上。:numref:`sec_diffusion-samplers` 会以 DDIM 之名再次遇到这一更新。在线性路径上，它就是 $t$ 上的 Euler 步本身，把 $\mathbf{x}_t = (1 - t)\hat{\mathbf{x}}_0 + t\hat{\boldsymbol\epsilon}$ 代入 $\mathbf{x}_t - (t - s)(\hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}_0)$ 即可看出。在其他路径上它是另一种方法；对于由单个点构成的数据，它在任意步长下都是精确的，而上面 VP 路径上 $t$ 的 Euler 步则相去甚远（练习 :exref:`ex_integration-coordinates`）。

`ode_sample` 沿着一张 $\bar\sigma$ 水平列表迈出这些步，该列表由 `sigma_bars` 从路径在 $t$ 上的网格算出。在纯噪声处 $\bar\sigma$ 为无穷大，$\bar{\mathbf{x}}$ 没有定义，但这一步只需要 $\hat{\mathbf{x}}_0$ 和 $\hat{\boldsymbol\epsilon}$，而预测器直接从噪声本身算出它们，所以第一步从 $\mathbf{x}$ 开始。

```{.python .input #samplers-second-order-and-the-step-grid}
%%tab pytorch
@d2l.add_to_class(d2l.GaussianPath)  #@save
def sigma_bars(self, steps):
    """sigma_bar = sigma / alpha on the grid of steps; inf where alpha = 0."""
    a, s = self.grid(steps)
    return [s_k / a_k if a_k > 0 else math.inf for a_k, s_k in zip(a, s)]

def pred_bar(pred, xb, r):  #@save
    """pred at x = alpha x_bar, sigma_bar = r; at r = inf, x_bar is noise."""
    if math.isinf(r):
        return pred(xb, 0.0, 1.0)
    a = 1 / math.sqrt(1 + r ** 2)
    return pred(xb * a, a, r * a)

@torch.no_grad()  #@save
def ode_sample(pred, x, sigma_bars):
    """Euler (= DDIM) on d x_bar / d sigma_bar = eps, from x to data; x is the
    noisy point at the first level, unit-variance scale (noise if inf)."""
    r0 = sigma_bars[0]
    xb = x if math.isinf(r0) else x * math.sqrt(1 + r0 ** 2)  # x / alpha
    for r_t, r_s in zip(sigma_bars[:-1], sigma_bars[1:]):
        x0, eps = pred_bar(pred, xb, r_t)
        xb = x0 + r_s * eps                    # the Euler (= DDIM) step
    return xb
```

```{.python .input #samplers-second-order-and-the-step-grid}
%%tab jax
@d2l.add_to_class(d2l.GaussianPath)  #@save
def sigma_bars(self, steps):
    """sigma_bar = sigma / alpha on the grid of steps; inf where alpha = 0."""
    a, s = self.grid(steps)
    with jax.ensure_compile_time_eval():         # constants, even under jit
        return s / a

def pred_bar(pred, xb, r):  #@save
    """pred at x = alpha x_bar, sigma_bar = r; at r = inf, x_bar is noise."""
    finite = jnp.isfinite(r)
    a = jnp.where(finite, 1 / jnp.sqrt(1 + r ** 2), 0.0)
    return pred(xb * jnp.where(finite, a, 1.0), a,
                jnp.where(finite, r * a, 1.0))

def ode_sample(pred, x, sigma_bars):  #@save
    """Euler (= DDIM) on d x_bar / d sigma_bar = eps, from x to data; x is the
    noisy point at the first level, unit-variance scale (noise if inf)."""
    with jax.ensure_compile_time_eval():         # the grid is a constant
        r = jnp.asarray(sigma_bars)
        from_inf = bool(jnp.isinf(r[0]))
    def step(xb, r):
        r_t, r_s = r
        x0, eps = pred_bar(pred, xb, r_t)
        return x0 + r_s * eps, None              # the Euler (= DDIM) step
    xb = x if from_inf else x * jnp.sqrt(1 + r[0] ** 2)  # x / alpha
    return jax.lax.scan(step, xb, (r[:-1], r[1:]))[0]
```

采样器需要在任意 $(\alpha, \sigma)$ 处给出 $\hat{\mathbf{x}}_0$ 和 $\hat{\boldsymbol\epsilon}$，`make_pred` 把任意一种训练好的网络变成这样的预测器。本节中每个网络都在自己的路径上运行，`make_pred` 只是把它的预测转换成这一对量。后面的节会让一个网络在另一条路径的网格上运行；此时 `make_pred` 先在网络自身的路径上找到 log-SNR 相同的时刻（在 `time_at` 中用二分法），再把点重新缩放到那条路径。噪声模型有一个盲点。在纯噪声处 $\alpha = 0$，干净点 $\hat{\mathbf{x}}_0 = (\mathbf{x} - \sigma\hat{\boldsymbol\epsilon})/\alpha$ 没有定义，因此噪声模型无法在线性路径上启动采样器；在 VP 路径上 $\alpha$ 保持为正，在 $t = 1$ 时约为 $0.007$，我们正是在那里使用它。

```{.python .input #gaussian-paths-four-targets-one-oracle-1}
%%tab pytorch
@d2l.add_to_class(d2l.GaussianPath)  #@save
def time_at(self, log_snr):
    """The time with a given log-SNR, by bisection (lambda_t falls in t)."""
    lo, hi = torch.zeros_like(log_snr), torch.ones_like(log_snr)
    for _ in range(50):
        mid = (lo + hi) / 2
        later = self.log_snr(mid) > log_snr      # the answer lies after mid
        lo, hi = torch.where(later, mid, lo), torch.where(later, hi, mid)
    return (lo + hi) / 2

def make_pred(net, path, kind):  #@save
    """pred(x, alpha, sigma) -> (x0, eps) from net(x, t) of a kind on path."""
    def pred(x, alpha, sigma):
        log_snr = 2 * math.log(alpha / sigma) if alpha > 0 else -math.inf
        t = path.time_at(torch.tensor(log_snr, dtype=torch.float64))
        x = x * (path.sigma(t).item() / sigma)  # the same point on our path
        t = torch.full((len(x),), t.item(), device=x.device)
        return path.x0_eps(kind, net(x, t), x, t)
    return pred
```

```{.python .input #gaussian-paths-four-targets-one-oracle-1}
%%tab jax
@d2l.add_to_class(d2l.GaussianPath)  #@save
def time_at(self, log_snr):
    """The time with a given log-SNR, by bisection (lambda_t falls in t)."""
    def halve(_, interval):
        lo, hi = interval
        mid = (lo + hi) / 2
        later = self.log_snr(mid) > log_snr      # the answer lies after mid
        return jnp.where(later, mid, lo), jnp.where(later, hi, mid)
    lo, hi = jax.lax.fori_loop(0, 50, halve, (jnp.zeros_like(log_snr),
                                              jnp.ones_like(log_snr)))
    return (lo + hi) / 2

def make_pred(net, path, kind):  #@save
    """pred(x, alpha, sigma) -> (x0, eps) from net(x, t) of a kind on path."""
    def pred(x, alpha, sigma):
        log_snr = jnp.where(alpha > 0, 2 * jnp.log(alpha / sigma), -jnp.inf)
        t = path.time_at(jnp.asarray(log_snr, jnp.float32))
        x = x * (path.sigma(t) / sigma)         # the same point on our path
        t = jnp.full((len(x),), t)
        return path.x0_eps(kind, net(x, t), x, t)
    return pred
```

### 学出的场

训练好的速度网络是否表现得像精确场——一步后落在数据均值上、十步后落在模式里？我们让它从 $2{,}000$ 个标准高斯起点出发，用 `ode_sample` 分别走一步、十步和一百步。另有两行便于解读这些数字：直接从数据抽出的 $2{,}000$ 个点（图中的灰点），以及 oracle 从相同起点走同样的十步。最后，该单元把带 oracle 的 `ode_sample` 与直接使用 `mix.velocity` 的朴素的 Euler 循环作对照。在线性路径上两者迈出完全相同的步，因此应当一致到舍入误差之内。

```{.python .input #gaussian-paths-the-probability-flow-ode-and-euler-s-method-1}
%%tab pytorch
torch.manual_seed(3)
x_T = torch.randn(2000, 2, device=device)
pred_v = make_pred(ema_v, linear, 'velocity')
samples = [ode_sample(pred_v, x_T, linear.sigma_bars(steps))
           for steps in (1, 10, 100)]
data = mix.sample(2000)
print('one step: mean', [round(v, 3) for v in samples[0].mean(0).tolist()],
      'std', [round(v, 3) for v in samples[0].std(0).tolist()])
print(f'{"data":>18}:', mix.summary(data))
for steps, x in zip((10, 100), samples[1:]):
    print(f'{steps:>3} steps, network:', mix.summary(x))
print('  10 steps, oracle:',
      mix.summary(ode_sample(oracle, x_T, linear.sigma_bars(10))))
exact = (ode_sample(oracle, x_T, linear.sigma_bars(100))
         - euler(mix.velocity, x_T, 100)).abs().max().item()
print(f'ode_sample against the loop on the exact field: {exact:.0e}')
d2l.scatter_panels(samples, ['1 step', '10 steps', '100 steps'], data=data);
```

```{.python .input #gaussian-paths-the-probability-flow-ode-and-euler-s-method-1}
%%tab jax
key, k_T = jax.random.split(key)
x_T = jax.random.normal(k_T, (2000, 2))
pred_v = make_pred(ema_v, linear, 'velocity')
samples = [ode_sample(pred_v, x_T, linear.sigma_bars(steps))
           for steps in (1, 10, 100)]
key, k_data = jax.random.split(key)
data = mix.sample(k_data, 2000)
print('one step: mean', [round(v, 3) for v in samples[0].mean(0).tolist()],
      'std', [round(v, 3) for v in samples[0].std(0).tolist()])
print(f'{"data":>18}:', mix.summary(data))
for steps, x in zip((10, 100), samples[1:]):
    print(f'{steps:>3} steps, network:', mix.summary(x))
print('  10 steps, oracle:',
      mix.summary(ode_sample(oracle, x_T, linear.sigma_bars(10))))
exact = float(jnp.abs(ode_sample(oracle, x_T, linear.sigma_bars(100))
                      - euler(mix.velocity, x_T, 100)).max())
print(f'ode_sample against the loop on the exact field: {exact:.0e}')
d2l.scatter_panels(samples, ['1 step', '10 steps', '100 steps'], data=data);
```

单独一步把所有初始点都坍缩到数据均值 $\approx (-0.5, -0.7)$ 上（除 $t = 1$ 处几个百分点的微小网络逼近误差外）。十步 Euler 把三个模式分开，权重接近 $0.5, 0.3, 0.2$，但留下约 $3\%$ 的离群点（真实数据为 $1.1\%$–$1.5\%$），并略微收窄了模式内展布（$0.45$ 对 $0.48$–$0.49$）。用精确 `oracle` 跑十步 Euler，得到相同的模式权重（相差 $0.003$ 以内）和 $0.46$ 的展布。精确场对模式的收窄几乎与网络一样多，因此收窄来自求解器。离群点有两个来源：oracle 留下 $2\%$–$3\%$，比数据多但比网络少，所以求解器和网络都有份。用一百步 Euler 时，学出的网络在蒙特卡洛误差内与真实数据的离群点（$\approx 1.3\%$）、展布和模式权重相符，而在精确 oracle 上的 `ode_sample` 与显式 Euler 循环一致到单精度浮点精度（$10^{-4}$）。

## 祖先链与反向 SDE

DDPM 的采样方式不同。它运行 :numref:`fig_diffusion-forward-reverse` 中的反向链，从 $t = 1$ 到 $t = 0$，一次迈一个带噪声的步。由带噪声的步组成的链究竟为何可行？它又与流有什么关系？

### 祖先步

一个小的正向步的逆过程近似为高斯 :cite:`sohl2015deep`，而给定干净点时它恰为高斯。对 $s < t$，贝叶斯公式使 $q(\mathbf{x}_s \mid \mathbf{x}_t, \mathbf{x}_0)$ 正比于关于 $\mathbf{x}_s$ 的两个高斯之积——正向步 $q(\mathbf{x}_t \mid \mathbf{x}_s)$ 与加噪 $q(\mathbf{x}_s \mid \mathbf{x}_0)$——因此它是高斯的，其均值对 $\mathbf{x}_t$ 和 $\mathbf{x}_0$ 是线性的。Ho 等人的步在该均值中用 $\hat{\mathbf{x}}_0$ 代替 $\mathbf{x}_0$，并加入方差为 $\beta = 1 - \alpha_t^2/\alpha_s^2$ 的新噪声，这正是从 $s$ 到 $t$ 的正向步所增加的方差。它被称为*祖先*步，因为每个 $\mathbf{x}_s$ 都是在给定其父节点 $\mathbf{x}_t$ 的条件下抽取的，与图模型中的祖先采样一样。在 VP 路径上，把 $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sigma_t \hat{\boldsymbol\epsilon})/\alpha_t$ 和得分 $\nabla \log p_t = -\hat{\boldsymbol\epsilon}/\sigma_t$ 代入均值并化简，这一步写作

$$
\mathbf{x}_s = \frac{\mathbf{x}_t + \beta\, \nabla \log p_t(\mathbf{x}_t)}{\sqrt{1 - \beta}} + \sqrt{\beta}\, \mathbf{z},
\qquad \mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}).
$$
:eqlabel:`eq_diffusion-ancestral-score`

这是一种新的采样器，还是旧采样器加了噪声？把 $1/\sqrt{1 - \beta} \approx 1 + \beta/2$ 展开，只保留 $\beta$ 的一阶项，并连同噪声 $\sqrt\beta\, \mathbf{z}$ 一起看，很有启发。于是这一步分裂为两项：

$$
\begin{aligned}
\mathbf{x}_s &\approx \Big[ \mathbf{x}_t + \tfrac{\beta}{2} \nabla \log p_t(\mathbf{x}_t) + \sqrt{\beta}\, \mathbf{z} \Big] \\
&\quad + \tfrac{\beta}{2} \big( \mathbf{x}_t + \nabla \log p_t(\mathbf{x}_t) \big).
\end{aligned}
$$

方括号里是 :numref:`sec_diffusion-denoising` 中的 Langevin 步 $\mathbf{x} \leftarrow \mathbf{x} + \frac{h}{2} \nabla \log p + \sqrt{h}\, \boldsymbol\xi$，在密度 $p_t$ 上以步长 $h = \beta$ 执行：它保持 $p_t$ 不变，并把离群点拉回其中。第二项是从 $t$ 回到 $s$ 的概率流 ODE 的一个 Euler 步。在 VP 路径上，边缘速度为 $\mathbf{u}_t = -\tfrac12 \beta(t)\, (\mathbf{x} + \nabla \log p_t)$：这正是 :numref:`sec_diffusion-gaussian-paths` 中得分--速度恒等式在 $\dot\alpha_t/\alpha_t = -\beta(t)/2$ 与 $\alpha_t^2 + \sigma_t^2 = 1$ 下的形式。这里 $\beta(t) = 0.1 + 19.9\, t$ 是 VP 调度的速率，而一个短步有 $\beta \approx \beta(t)\, (t - s)$。因此从 $t$ 回到 $s$ 的 Euler 步把点移动 $-(t - s)\, \mathbf{u}_t = \tfrac12 \beta(t)\, (t - s)\, (\mathbf{x}_t + \nabla \log p_t) \approx \tfrac{\beta}{2} (\mathbf{x}_t + \nabla \log p_t)$，正是第二项。一个祖先步就是流步加上当前噪声水平下的 Langevin 修正。这条链做的事情与 ODE 相同，而它的 Langevin 那一半把点拉回 $p_t$，可以抵消早先误差的一部分；实践中是否如此，在 :numref:`sec_diffusion-samplers` 中加以度量，那里 :numref:`fig_diffusion-two-samplers` 从相同起点画出了确定性与带噪声的轨迹。

### 反向 SDE

在连续时间中，逆过程变得精确。本节的代码都不需要这个极限，但论文用它的记号来写采样器，所以值得引入一套记号。*随机微分方程*（SDE）$d\mathbf{x} = \mathbf{f}(\mathbf{x}, t)\, dt + g(t)\, d\mathbf{W}$ 是如下步骤在 $\Delta t \to 0$ 时极限的简写：

$$
\mathbf{x} \leftarrow \mathbf{x} + \mathbf{f}\, \Delta t + g \sqrt{\Delta t}\, \mathbf{z}, \qquad \mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}):
$$

一个确定性的*漂移* $\mathbf{f}$，加上方差与时间步成正比的 Gaussian 噪声。DDPM 的正向链就是这样的步，其中 $\Delta t = 1/T$、$\mathbf{f} = -\tfrac12 \beta(t)\, \mathbf{x}$、$g^2 = \beta(t)$，因为 $\sqrt{1 - \beta_k} \approx 1 - \beta_k/2$ 且 $\beta_k \approx \beta(t)\, \Delta t$。:citet:`Anderson.1982` 证明，这样的过程在 $\Delta t \to 0$ 的极限下，可由步骤 $\mathbf{x} \leftarrow \mathbf{x} - [\mathbf{f} - g^2 \nabla \log p_t(\mathbf{x})]\, \Delta t + g \sqrt{\Delta t}\, \mathbf{z}$ 从 $t = 1$ 反向到 $t = 0$：在该极限下，它们与正向过程具有相同的边缘分布 $p_t$。论文把逆过程写成时间倒流的 SDE，

$$
\begin{aligned}
d\mathbf{x} &= \big[ \mathbf{f} - g^2 \nabla \log p_t(\mathbf{x}) \big]\, dt + g\, d\bar{\mathbf{W}}, \\
\textrm{with the same marginals as}\quad
\frac{d\mathbf{x}}{dt} &= \mathbf{f} - \tfrac12 g^2 \nabla \log p_t(\mathbf{x}),
\end{aligned}
$$
:eqlabel:`eq_diffusion-reverse`

其中 $d\bar{\mathbf{W}}$ 表示每个反向步的新噪声。为什么两者具有相同的边缘分布？它们的反向步相差 $\tfrac12 g^2 \nabla \log p_t\, \Delta t + g \sqrt{\Delta t}\, \mathbf{z}$，这是在 $p_t$ 上以 $h = g^2 \Delta t$ 为步长的 Langevin 步，而 Langevin 步保持 $p_t$ 不变：这正是祖先步的分解在连续时间中的样子。对 VP 路径，右边的 ODE 是 $\mathbf{u}_t = -\tfrac12 \beta(t)\, (\mathbf{x} + \nabla \log p_t)$，即该路径的概率流 ODE :eqref:`eq_diffusion-flow-ode`。反向步写作 $\mathbf{x} + \tfrac12 \beta(t) \Delta t\, \mathbf{x} + \beta(t) \Delta t\, \nabla \log p_t + \sqrt{\beta(t) \Delta t}\, \mathbf{z}$，也就是取 $\beta = \beta(t)\, \Delta t$ 时展开后的祖先步：祖先链在一阶意义下就是反向 SDE 最简单的离散化，即 Euler--Maruyama 法（:numref:`sec_mdl-euler-maruyama`）。在不加噪声的 ODE 与 SDE 之间，还存在一整族具有相同边缘分布的采样器：采样器注入的噪声越多，其漂移中把额外展布拉回的得分项就越强（:numref:`sec_mdl-time-reversal`、:numref:`fig_mdl-dyn-lambda-family`）。

`ancestral_sample` 在任何路径上、对任意预测器 `pred(x, alpha, sigma) -> (x0, eps)` 都采用精确步，而非其一阶形式。它移动到给定 $\mathbf{x}_t$ 与 $\hat{\mathbf{x}}_0$ 后 $\mathbf{x}_s$ 的均值，并加上方差为 $\sigma_t^2 - (\alpha_t/\alpha_s)^2 \sigma_s^2$ 的噪声——这正是从 $s$ 到 $t$ 的正向步的方差，在 VP 路径上即为 $\beta$。

```{.python .input #gaussian-paths-the-reverse-sde-and-the-ancestral-chain}
%%tab pytorch
@torch.no_grad()  #@save
def ancestral_sample(pred, x, path, steps, *, t_start=1.0):
    """Ho et al.'s sampler from x at t_start (1 is noise) to data at t = 0."""
    a, s = path.grid(steps, t_start)
    for i in range(steps):
        x0, eps = pred(x, a[i], s[i])
        ratio = s[i + 1] * a[i] / (a[i + 1] * s[i])
        x = a[i + 1] * x0 + s[i + 1] * ratio * eps      # the posterior mean
        if s[i + 1] > 0:                                # no noise at t = 0
            var = s[i] ** 2 - (a[i] / a[i + 1] * s[i + 1]) ** 2  # forward step
            x = x + math.sqrt(var) * torch.randn_like(x)
    return x
```

```{.python .input #gaussian-paths-the-reverse-sde-and-the-ancestral-chain}
%%tab jax
def ancestral_sample(pred, x, path, steps, key, *, t_start=1.0):  #@save
    """Ho et al.'s sampler from x at t_start (1 is noise) to data at t = 0."""
    a, s = path.grid(steps, t_start)
    a_t, s_t, a_s, s_s = a[:-1], s[:-1], a[1:], s[1:]
    ratio = s_s * a_t / (a_s * s_t)
    var = jnp.maximum(s_t ** 2 - (a_t / a_s * s_s) ** 2, 0)  # forward step
    noise = jnp.where(s_s > 0, jnp.sqrt(var), 0)             # none at t = 0
    def step(x, inputs):
        a_t, s_t, a_s, c_eps, c_noise, key = inputs
        x0, eps = pred(x, a_t, s_t)
        x = a_s * x0 + c_eps * eps                      # the posterior mean
        return x + c_noise * jax.random.normal(key, x.shape), None
    return jax.lax.scan(step, x, (a_t, s_t, a_s, s_s * ratio, noise,
                                  jax.random.split(key, steps)))[0]
```

我们用噪声模型运行这条链的二百步，起点与流相同，都是那 $2{,}000$ 个点。Ho 等人对图像用了一千步；在平面上二百步就绰绰有余。

```{.python .input #gaussian-paths-the-reverse-sde-and-the-ancestral-chain-1}
%%tab pytorch
pred_eps = make_pred(ema_eps, vp, 'eps')
print(mix.summary(ancestral_sample(pred_eps, x_T, vp, 200)))
```

```{.python .input #gaussian-paths-the-reverse-sde-and-the-ancestral-chain-1}
%%tab jax
pred_eps = make_pred(ema_eps, vp, 'eps')
key, k_anc = jax.random.split(key)
print(mix.summary(ancestral_sample(pred_eps, x_T, vp, 200, k_anc)))
```

这条链在 $2{,}000$ 个点的抽样误差范围内，以正确的权重恢复了三个模式，其离群点保持在约百分之一或以下，与流在一百步时的表现相当。

## 两种采样器的样本

到目前为止，每种采样器都只在 $2{,}000$ 个点上运行了一次，这点样本不足以把网络的误差与抽样的运气区分开。现在我们在完全相同的条件下比较网络与 oracle：$20{,}000$ 个起点，噪声模型走二百个祖先步，速度模型走一百个 Euler 步，各自再用 `oracle` 替代网络、从相同起点重跑一遍；对链而言，注入的噪声也相同。于是网络那一行与其 oracle 行之间的每一处差异，都出自网络本身。在这个样本量下，模式权重的标准误约为 $0.0035$。该单元还统计了网络与 oracle 送入不同模式的起点数。

```{.python .input #gaussian-paths-samples-from-both-samplers}
%%tab pytorch
torch.manual_seed(5)
x_T = torch.randn(20_000, 2, device=device)
runs = {'data': mix.sample(20_000)}
for name, pred in (('network', pred_eps), ('oracle', oracle)):
    torch.manual_seed(6)                       # the same noise for both
    runs[f'ancestral, {name}'] = ancestral_sample(pred, x_T, vp, 200)
for name, pred in (('network', pred_v), ('oracle', oracle)):
    runs[f'Euler, {name}'] = ode_sample(pred, x_T, linear.sigma_bars(100))
for name, x in runs.items():
    print(f'{name:>18}:', mix.summary(x))
print('standard error of a weight:', [round(math.sqrt(w * (1 - w) / 20_000), 4)
                                      for w in mix.weights.tolist()])
mode = lambda x: ((x[:, None] - mix.means) ** 2).sum(-1).argmin(1)
for s in ('ancestral', 'Euler'):
    moved = mode(runs[s + ', network']) != mode(runs[s + ', oracle'])
    print(f'{s}: network and oracle end in different modes for '
          f'{moved.float().mean().item():.2%} of the starts')
d2l.scatter_panels([runs[k][:2000] for k in runs],
                   list(runs), lim=4.5, size=2.4);
```

```{.python .input #gaussian-paths-samples-from-both-samplers}
%%tab jax
key, k_T, k_data, k_noise = jax.random.split(key, 4)
x_T = jax.random.normal(k_T, (20_000, 2))
runs = {'data': mix.sample(k_data, 20_000)}
for name, pred in (('network', pred_eps), ('oracle', oracle)):
    runs[f'ancestral, {name}'] = ancestral_sample(  # the same noise for both
        pred, x_T, vp, 200, k_noise)
for name, pred in (('network', pred_v), ('oracle', oracle)):
    runs[f'Euler, {name}'] = ode_sample(pred, x_T, linear.sigma_bars(100))
for name, x in runs.items():
    print(f'{name:>18}:', mix.summary(x))
print('standard error of a weight:', [round(math.sqrt(w * (1 - w) / 20_000), 4)
                                      for w in mix.weights.tolist()])
mode = lambda x: ((x[:, None] - mix.means) ** 2).sum(-1).argmin(1)
for s in ('ancestral', 'Euler'):
    moved = mode(runs[s + ', network']) != mode(runs[s + ', oracle'])
    print(f'{s}: network and oracle end in different modes for '
          f'{float(moved.mean()):.2%} of the starts')
d2l.scatter_panels([runs[k][:2000] for k in runs],
                   list(runs), lim=4.5, size=2.4);
```

在两种采样器中，训练好的网络与精确 oracle 都只把 20,000 个初始点中的 $0.2\%$ 到 $0.5\%$ 送入了不同的模式，网络运行的每个模式权重与其配对的 oracle 运行相差都在 $0.004$ 以内（约为二项标准误 $\approx 0.0035$ 的量级）。两种采样器的模式内展布（相差 $0.01$ 以内）与离群点比例（$\approx 1.1\%$，即 $3s$ 之外的高斯尾部）也与真实数据相符。

在这个混合上取 100–200 步时，确定性 ODE 与随机祖先链的分布精度几乎相同。它们的结构性质不同：概率流 ODE 在噪声 $\mathbf{x}_1$ 与数据 $\mathbf{x}_0$ 之间定义了一个确定、可逆的双射，从而支持潜空间插值与精确似然评估；而祖先链注入 Langevin 噪声，可以抑制轨迹上的离散化误差或得分误差（:numref:`sec_diffusion-samplers`）。:numref:`tab_diffusion_models` 总结了本章各主要生成模型如何把路径、目标与采样器组合起来。

:本章的模型：训练网络所用的目标与路径，以及产生数据的采样器。
:label:`tab_diffusion_models`

| 模型 | 目标与路径 | 采样器 | 出处 |
|:--|:--|:--|:--|
| 去噪得分模型 | 单一水平上的得分 $-\boldsymbol\epsilon/\sigma$ | Langevin 动力学 | :numref:`sec_diffusion-denoising` |
| 噪声条件得分网络 | VE 路径上阶梯各水平的得分，以 $\tilde\sigma^2$ 加权 | 退火 Langevin 动力学 | :numref:`sec_diffusion-gaussian-paths` |
| DDPM | VP 路径上的 $\boldsymbol\epsilon$ | 祖先链或概率流 ODE | :numref:`sec_diffusion-gaussian-paths`、本节 |
| 流匹配、修正流 | 线性路径上的 $\boldsymbol\epsilon - \mathbf{x}_0$ | 概率流 ODE 上的 Euler 步 | :numref:`sec_diffusion-gaussian-paths`、本节 |
| $\mathbf{v}$ 预测 | 余弦路径上的 $\mathbf{v}$ | 两者皆可 | :numref:`sec_diffusion-gaussian-paths`、:numref:`sec_diffusion-design-space` |
| EDM | VE 路径上的干净点，按噪声水平重新缩放 | 概率流 ODE 的二阶求解器 | :numref:`sec_diffusion-samplers`、:numref:`sec_diffusion-design-space` |

在 :numref:`sec_diffusion-images` 中，我们从二维转到 $28 \times 28$ 图像，那里没有精确的 oracle，每次函数求值都要经过一个卷积 U-Net 的前向传播。

## 小结

边缘速度 $\mathbf{u}_t(\mathbf{x}) = \mathbb{E}[\dot\alpha_t \mathbf{x}_0 + \dot\sigma_t \boldsymbol\epsilon \mid \mathbf{x}_t = \mathbf{x}]$ 与边缘密度 $p_t$ 满足连续性方程 $\partial_t p_t + \nabla \cdot (p_t \mathbf{u}_t) = 0$，因此把概率流 ODE $d\mathbf{x}/dt = \mathbf{u}_t(\mathbf{x})$ 从 $t = 1$ 积分到 $t = 0$，就能在保持模式权重的同时把 $\mathcal{N}(\mathbf{0}, \mathbf{I})$ 搬运到 $p_0$ 上。尽管从 $t = 1$ 到 $t = 0$ 的单个 Euler 步会把每个起点都坍缩到数据均值 $\mathbb{E}[\mathbf{x}_0]$ 上，但在重缩放坐标 $\bar{\mathbf{x}} = \mathbf{x}/\alpha_t$ 与 $\bar\sigma = \sigma_t/\alpha_t$ 下工作，会把每条高斯路径都纳入同一个 ODE $d\bar{\mathbf{x}}/d\bar\sigma = \hat{\boldsymbol\epsilon}$，其 Euler 步写作 $\mathbf{x}_s = \alpha_s \hat{\mathbf{x}}_0 + \sigma_s \hat{\boldsymbol\epsilon}$。对步方差 $\beta$ 取一阶时，DDPM 的随机祖先步分解为这个概率流 Euler 步加上 $p_t$ 上的 Langevin 步，对应于 Anderson 反向时间 SDE 的 Euler--Maruyama 离散化。

## 练习

1. **两套坐标系中的一步。**
    1. 在线性路径上，证明步 $\mathbf{x}_s = \alpha_s \hat{\mathbf{x}}_0 + \sigma_s \hat{\boldsymbol\epsilon}$ 等于 $t$ 上的 Euler 步 $\mathbf{x}_t - (t - s)\, \mathbf{u}_t(\mathbf{x}_t)$。
    1. 设数据在任意高斯路径上只有单点 $\mathbf{x}_0 = \mathbf{0}$。证明 $\hat{\boldsymbol\epsilon} = \mathbf{x}/\sigma_t$，经过 $\mathbf{x}_t$ 的精确轨迹为 $\mathbf{x}_s = (\sigma_s/\sigma_t)\, \mathbf{x}_t$，并且对任意 $s < t$，第一问中的步都精确沿着它走。
    1. 在 VP 路径上，这些数据的边缘速度为 $\mathbf{u}_t(\mathbf{x}) = (\dot\sigma_t/\sigma_t)\, \mathbf{x}$，其中 $d\sigma_t^2/dt = \beta(t)\, \alpha_t^2$、$\beta(t) = 0.1 + 19.9\, t$。从 $t = 0.5$（此处 $\alpha_t \approx 0.28$、$\sigma_t \approx 0.96$）走一步到 $s = 0.1$（此处 $\sigma_s \approx 0.32$）。$t$ 上的 Euler 步把 $\mathbf{x}$ 乘以什么因子？本应乘以什么因子？这对少步采样器应当选用什么坐标有什么启示？
   :exlabel:`ex_integration-coordinates`
1. **高斯数据下祖先步的一阶形式。** ● 设数据为 $\mathcal{N}(\mathbf{0}, v_0 \mathbf{I})$，于是在 VP 路径上 $p_t = \mathcal{N}(\mathbf{0}, v_t \mathbf{I})$，其中 $v_t = \alpha_t^2 v_0 + \sigma_t^2$。
    1. 证明用精确得分与 $\beta = 1 - \alpha_t^2/\alpha_s^2$ 从 $t$ 走到 $s$ 的一个祖先步 :eqref:`eq_diffusion-ancestral-score`，把 $p_t$ 映射为 $\mathcal{N}\big(\mathbf{0}, (v_s + \delta)\mathbf{I}\big)$，其中 $\delta = \beta^2 (1/v_t - 1)/(1 - \beta)$。
    1. 对哪些数据这一步是精确的？对比标准高斯更窄的数据（例如混合的一个分量，$v_0 = 0.25$），方差是偏大还是偏小？
    1. 把网格加密到两倍的步数、每步的 $\beta$ 约减半时，链条上累积的误差如何变化？
   :exlabel:`ex_gaussian-paths-ancestral-first-order`
1. **步长与高斯逆过程。** ● 祖先链使用高斯转移，这只有在步长足够小时才有依据。本题要度量它该有多小。记 $\sigma_{t|s}^2 = \sigma_t^2 - (\alpha_t/\alpha_s)^2 \sigma_s^2$ 为从 $s$ 到 $t > s$ 的正向步的方差。
    1. 证明精确逆过程是混合分布 $q(\mathbf{x}_s \mid \mathbf{x}_t) = \mathbb{E}_{\mathbf{x}_0 \mid \mathbf{x}_t}\big[q(\mathbf{x}_s \mid \mathbf{x}_t, \mathbf{x}_0)\big]$，其协方差为 $\tau^2 \mathbf{I} + c^2\, \textrm{Cov}[\mathbf{x}_0 \mid \mathbf{x}_t]$，其中 $\tau^2 = \sigma_{t|s}^2 \sigma_s^2/\sigma_t^2$ 是 $q(\mathbf{x}_s \mid \mathbf{x}_t, \mathbf{x}_0)$ 的方差，$c = \alpha_s \sigma_{t|s}^2/\sigma_t^2$ 是其均值中 $\mathbf{x}_0$ 的系数。
    1. 设数据在一维中以等概率取 $\pm 1$，并令 $x_t = 0$。证明逆过程是 $\mathcal{N}(\pm c, \tau^2)$ 的等权混合，它恰在 $\zeta^2 = c^2/\tau^2$ 大于 1 时呈双峰，且 $\zeta^2 = \alpha_s^2 \sigma_{t|s}^2 / (\sigma_t^2 \sigma_s^2)$。随着步 $t - s$ 被加密，$\zeta$ 如何缩小？
    1. 在 VP 路径上计算从 $t = 0.5$ 到 $s = 0.495$、$0.45$、$0.3$ 的 $\zeta$，以及从 $t = 0.3$ 到 $s = 0$ 的一步的 $\zeta$。哪些逆过程是双峰的？在最后一种情形下，具有最优均值的高斯转移在 $x_t = 0$ 处会产生什么？又本应产生什么？
   :exlabel:`ex_gaussian-paths-gaussian-reversal`
1. [code] **承诺时刻。** ● 样本沿路径在何处决定自己的模式？:citet:`Biroli.Bonnaire.deBortoli.ea.2024` 用克隆来度量：从 $p_t$ 的一个点出发，用独立噪声运行两份反向链，记录它们是否终止于同一模式。
    1. 抽取 $2{,}000$ 个干净点，在 VP 路径上把它们加噪到 $t = 0.9, 0.7, 0.5, 0.4, 0.3, 0.2, 0.1$ 处的 $\mathbf{x}_t$，从每个点用约 $200\, t$ 步运行两份 `ancestral_sample(pred_eps, x_t, vp, steps, t_start=t)`。画出终点最近均值相同的配对所占比例 $\varphi(t)$。当 $t \to 1$ 时 $\varphi$ 趋近哪个值？为什么？
    1. 设 $\Lambda$ 为数据协方差的最大特征值。Biroli 等人用 $\alpha_t^2 \Lambda = 1$ 定义物种形成时刻，此时沿最大主方向的信号不再压倒噪声。对我们的混合算出该时刻，并与你的曲线以及 :numref:`sec_diffusion-gaussian-paths` 的退火阶梯（其较粗的水平决定了模式权重）作比较。:numref:`sec_mdl-flow-matching-transport` 的练习 :exref:`ex_mdl-flow-matching-transport-late-decisions` 与 :numref:`sec_mdl-fokker-planck-probability-flow` 的练习 :exref:`ex_mdl-fokker-planck-probability-flow-mode-merging` 在一维双模式下解答了同一问题。
   :exlabel:`ex_gaussian-paths-commitment-time`
1. **比值相同，流相同。** ● 设两条高斯路径的系数满足 $\alpha^B_t = c_t\, \alpha^A_t$、$\sigma^B_t = c_t\, \sigma^A_t$，其中 $c_t$ 是光滑的正函数，于是它们在每一时刻都有相同的 log-SNR。
    1. 证明 $p^B_t(\mathbf{y}) = c_t^{-d}\, p^A_t(\mathbf{y}/c_t)$。利用 :numref:`sec_diffusion-gaussian-paths` 的得分--速度恒等式 $\mathbf{u}_t(\mathbf{x}) = (\dot\alpha_t/\alpha_t)\, \mathbf{x} - \big(\sigma_t \dot\sigma_t - \sigma_t^2 \dot\alpha_t/\alpha_t\big) \nabla \log p_t(\mathbf{x})$，证明 $\mathbf{u}^B_t(\mathbf{y}) = (\dot c_t / c_t)\, \mathbf{y} + c_t\, \mathbf{u}^A_t(\mathbf{y}/c_t)$。由此得出概率流 ODE 的轨迹满足 $\mathbf{y}_t = c_t\, \mathbf{x}_t$。
    1. 设 $\tau(t)$ 单调递增。证明路径 $p_{\tau(t)}$ 由场 $\dot\tau(t)\, \mathbf{u}_{\tau(t)}$ 生成，且与 $\mathbf{u}$ 具有相同的轨迹。
    1. 求出时间变换 $\tau(t)$，使得余弦路径 $(\cos\frac{\pi\tau}{2}, \sin\frac{\pi\tau}{2})$ 在时刻 $\tau(t)$ 具有线性路径在时刻 $t$ 的 log-SNR，并证明 $c_t = 1/\sqrt{(1 - t)^2 + t^2}$。沿路径何处重缩放最大？
    1. 余弦路径的概率流 ODE 对服从 $\mathcal{N}(\mathbf{0}, \mathbf{I})$ 的数据做了什么？为什么？线性路径的概率流 ODE 对同一数据又做了什么？
   :exlabel:`ex_gaussian-paths-same-ratio-same-flow`

[Discussions](https://d2l.discourse.group/t/36889)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §17.3]{.kicker}

反向时间积分：ODE 与祖先链<br>**连续性方程 · 概率流 ODE · Euler 步与数据均值 · 与路径无关的坐标 · 祖先链与反向 SDE**
:::
:::

::: {.slide title="为何跟随速度场能恢复模式权重"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **固定水平 Langevin 的失败：** 局部得分 $\nabla\log p(\mathbf{x})$ 一旦到达 $p$ 就使其保持平稳，但在分隔模式的 $10\text{--}12$ nat 谷地上完全没有全局通量。
- **从已知先验出发的连续传输：** 反向时间积分把已知先验 $p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$ 沿 $p_t$ 连续地搬运到 $p_0$。
- **概率质量守恒：** 由于没有轨迹被创造或销毁，落入模式 $k$ 的高斯起点比例等于 $\pi_k$。
:::

::: {.col .fig .big}
@fig:ch17-diff-transport-weights
:::
:::
:::

::: {.slide title="我们的两个预测器与精确 oracle"}
[实验设置]{.kicker}

为了把离散化误差与神经网络逼近误差分开，我们把两个训练好的 `TimeMLP(256, 3)` 模型与精确混合 `oracle` 作基准比较：

@!integration-sampling-by-integration-3

- **线性路径速度网络（`ema_v`）：** 沿 $\mathbf{x}_t = (1 - t)\mathbf{x}_0 + t\boldsymbol\epsilon$ 在 $\boldsymbol\epsilon - \mathbf{x}_0$ 上训练；达到理论速度下界（$\approx 4.91$）。
- **VP 路径噪声网络（`ema_eps`）：** 沿方差保持调度在 $\boldsymbol\epsilon$ 上训练；达到理论噪声下界（$\approx 0.54$）。
- **精确后验 oracle（`oracle`）：** 在任意 $(\mathbf{x}, \alpha_t, \sigma_t)$ 处求出混合后验均值的闭式解 $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$。
:::

::: {.slide title="质量守恒与连续性方程"}
[概率传输]{.kicker}

::: {.cols .vc}
::: {.col}
$$\frac{\partial p_t(\mathbf{x})}{\partial t} = -\nabla \cdot \big(p_t(\mathbf{x})\,\mathbf{u}_t(\mathbf{x})\big)$$

- **质量通量向量 $\mathbf{J}_t = p_t(\mathbf{x})\mathbf{u}_t(\mathbf{x})$：** 度量单位时间内穿过单位曲面的概率质量；其散度的负值就是密度增加的速率。
- **精确的边缘传输定理：** 若 $(p_t, \mathbf{u}_t)$ 满足连续性方程，则从 $\mathbf{x}_1 \sim p_1$ 出发、按 $d\mathbf{x}/dt = \mathbf{u}_t(\mathbf{x})$ 演化的粒子，对所有 $t \in [0, 1]$ 都有精确的边缘密度 $\mathbf{x}_t \sim p_t$。
:::

::: {.col .fig}
@fig:ch17-diff-continuity-flux
:::
:::
:::

::: {.slide title="证明：边缘速度满足连续性方程"}
[从条件云到边缘密度]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbb{E}_{\mathbf{x}_0}\big[p_t(\mathbf{x} \mid \mathbf{x}_0)\,\mathbf{u}_t(\mathbf{x} \mid \mathbf{x}_0)\big] = p_t(\mathbf{x})\,\mathbf{u}_t(\mathbf{x})$$

- **第 1 步：条件守恒：** 对每个固定的 $\mathbf{x}_0$，高斯云 $p_t(\mathbf{x} \mid \mathbf{x}_0)$ 满足 $\partial_t p_t(\mathbf{x} \mid \mathbf{x}_0) = -\nabla \cdot \big(p_t(\mathbf{x} \mid \mathbf{x}_0)\mathbf{u}_t(\mathbf{x} \mid \mathbf{x}_0)\big)$。
- **第 2 步：贝叶斯公式取平均：** 利用 $p(\mathbf{x}_0)p_t(\mathbf{x} \mid \mathbf{x}_0) = p_t(\mathbf{x})p(\mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x})$ 把 $p_t(\mathbf{x})$ 提到期望之外，再由线性性得到 $\partial_t p_t = -\nabla \cdot (p_t\mathbf{u}_t)$。
:::

::: {.col .fig}
@fig:ch17-diff-continuity-proof
:::
:::
:::

::: {.slide title="为何 ODE 轨迹从不穿过条件直线"}
[概率流 ODE 的几何]{.kicker}

::: {.cols .vc}
::: {.col}
$$\frac{d\mathbf{x}}{dt} = \mathbf{u}_t(\mathbf{x}), \qquad t: 1 \to 0$$

- **条件直线处处交叉：** 来自不同模式的直弦 $\mathbf{x}_t = (1-t)\mathbf{x}_0 + t\boldsymbol\epsilon$ 在整个 $\mathbb{R}^d \times (0, 1)$ 中相交。
- **边缘 ODE 轨迹从不相交：** 由于 $\mathbf{u}_t(\mathbf{x})$ 为每个 $(\mathbf{x}, t)$ 指定唯一的速度向量，Picard--Lindelöf 唯一性使轨迹在交叉点处绕开，形成 $\mathcal{N}(\mathbf{0}, \mathbf{I}) \leftrightarrow p_0$ 之间的光滑双射。
:::

::: {.col .fig}
@fig:ch17-diff-noncrossing-ode
:::
:::
:::

::: {.slide title="Euler 法与单步均值坍缩"}
[概率流 ODE 的离散化]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{u}_1(\mathbf{x}_1) = \mathbf{x}_1 - \mathbb{E}[\mathbf{x}_0] \quad \Longrightarrow \quad \mathbf{x}_1 - \mathbf{u}_1(\mathbf{x}_1) = \mathbb{E}[\mathbf{x}_0]$$

- **Euler 离散化：** 跨 $K$ 步执行 $\mathbf{x}_{t_{k-1}} = \mathbf{x}_{t_k} - \frac{1}{K}\mathbf{u}_{t_k}(\mathbf{x}_{t_k})$。
- **为何 $K = 1$ 在一般数据上会坍缩：** 在 $t = 1$ 时，$\mathbf{x}_1 = \boldsymbol\epsilon$ 与 $\mathbf{x}_0$ 独立，因此后验均值就是全局数据均值 $\mathbb{E}[\mathbf{x}_0]$，单独一次 Euler 跳把**每个起点**都送到 $\mathbb{E}[\mathbf{x}_0] = (-0.50, -0.70)$。
:::

::: {.col .fig}
@fig:ch17-diff-euler-mean-collapse
:::
:::
:::

::: {.slide title="追踪五个起点在 1、10、100 步 Euler 下的轨迹"}
[精确速度场的轨迹]{.kicker}

从五个固定初始点——原点 $(0, 0)$ 以及 $(\pm 1.5, 0), (0, \pm 1.5)$——积分精确混合场 `mix.velocity`，可以展示多步的曲率如何划分先验：

@!gaussian-paths-the-probability-flow-ode-and-euler-s-method

- **1 步：** 五个起点全都同样坍缩到模式之间空谷里的 $\mathbb{E}[\mathbf{x}_0] = (-0.50, -0.70)$。
- **10 步与 100 步：** 到 10 步时，每条轨迹都已确定了一个模式（与其 100 步终点相差 $\approx 0.2$ 以内，并略微偏向全局均值）。
- **守恒质量的吸引域：** 五个起点中有三个（包括原点）流入最重的模式（$\pi_1 = 0.5$，位于 $(-2.5, -1.5)$），而 $(1.5, 0)$ 流入模式 2，$(0, 1.5)$ 流入模式 3。
:::

::: {.slide title="与路径无关的坐标：按 α_t 重缩放"}
[统一各种调度下的 ODE 积分]{.kicker}

::: {.cols .vc}
::: {.col}
$$\bar{\mathbf{x}}_t = \frac{\mathbf{x}_t}{\alpha_t} = \mathbf{x}_0 + \bar\sigma_t\,\boldsymbol\epsilon, \qquad \frac{d\bar{\mathbf{x}}}{d\bar\sigma} = \hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}, \bar\sigma)$$

- **通用 VE 坐标（Karras 等，2022）：** 把 $\mathbf{x}_t$ 除以 $\alpha_t$，并以 $\bar\sigma_t = \sigma_t/\alpha_t = e^{-\lambda_t/2}$ 作为噪声比，就吸收了线性漂移，使每条路径都满足 $d\bar{\mathbf{x}}/d\bar\sigma = \hat{\boldsymbol\epsilon}$。
- **与路径无关的 Euler 更新（即 $\eta = 0$ 的 DDIM）：** 从 $\bar\sigma_t$ 走到 $\bar\sigma_s$ 再乘以 $\alpha_s$，得到 $\mathbf{x}_s = \alpha_s\hat{\mathbf{x}}_0 + \sigma_s\hat{\boldsymbol\epsilon}$。
:::

::: {.col .fig}
@fig:ch17-diff-ve-coordinates
:::
:::
:::

::: {.slide title="实现与路径无关的 ODE 采样"}
[通用预测器与 Euler 循环]{.kicker}

把 `make_pred`（它在匹配的 log-SNR 处把任意网络输出映射为 $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$）与 `ode_sample` 配对，就能让任意求解器在任何调度上积分任意训练好的模型：

::: {.cols}
::: {.col}
- **处理纯噪声（$\alpha_1 = 0, \bar\sigma_1 = \infty$）：** 在线性路径的 $t = 1$ 处，$\bar{\mathbf{x}} = \mathbf{x}/\alpha_t$ 为无穷大，但更新式 $\mathbf{x}_s = \alpha_s\hat{\mathbf{x}}_0 + \sigma_s\hat{\boldsymbol\epsilon}$ 只需要在 $(\mathbf{x}_1, \alpha_1 = 0, \sigma_1 = 1)$ 处求出的 $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$。
- **为何噪声模型需要 $\alpha_1 > 0$：** 因为 `'eps'` 要由 $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sigma_t\hat{\boldsymbol\epsilon})/\alpha_t$ 恢复干净点，它无法从 $\alpha_1 = 0$ 启动；在 VP 路径上，$\alpha_1 \approx 0.007 > 0$。
:::

::: {.col}
- **线性路径上的等价性：** 代入 $\alpha_s = 1 - s$ 与 $\sigma_s = s$，得到 $\mathbf{x}_s = (1 - s)\hat{\mathbf{x}}_0 + s\hat{\boldsymbol\epsilon} = \mathbf{x}_t - (t - s)(\hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}_0)$，这与 $t$ 上的显式 Euler 完全相同。
- **单点数据上的精确性：** 与 VP 路径上 $t$ 的 Euler 不同，$\mathbf{x}_s = \alpha_s\hat{\mathbf{x}}_0 + \sigma_s\hat{\boldsymbol\epsilon}$ 对单点数据在任意步长下都能以零离散化误差完成积分。
:::
:::
:::

::: {.slide title="以 1、10、100 步采样学出的速度场"}
[ODE 收敛的实证]{.kicker}

从 $2{,}000$ 个高斯起点出发，在我们训练好的线性速度网络 `ema_v` 上运行 `ode_sample`，可以看到离散化误差如何随 $K$ 增大而消失：

@!gaussian-paths-the-probability-flow-ode-and-euler-s-method-1
:::

::: {.slide title="把离散化误差与网络误差分离"}
[分析 10 步与 100 步的运行]{.kicker}

::: {.cols .vc}
::: {.col}
- **10 步 Euler（训练 MLP 对精确 oracle）：** 两者都收窄了模式内展布（$0.45$ 与 $0.46$，数据为 $0.48\text{--}0.49$），因此收窄来自求解器离散化，而非网络误差。离群点从数据的 $1.1\text{--}1.5\%$ 升到 $\approx 3\%$（网络）和 $2\text{--}3\%$（oracle）。
- **100 步 Euler：** 在抽样误差内与数据的模式权重、展布（$0.48$）及离群点（$\approx 1.3\%$）相符。
:::

::: {.col .fig .big}
@fig:ch17-diff-disentangle-error
:::
:::
:::

::: {.slide title="DDPM 祖先采样：一阶分解"}
[随机反向马尔可夫链]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{x}_s \approx \underbrace{\Big[\mathbf{x}_t + \frac{\beta}{2}\nabla \log p_t + \sqrt{\beta}\,\mathbf{z}\Big]}_{\text{Langevin step } (h = \beta)} + \underbrace{\frac{\beta}{2}\big(\mathbf{x}_t + \nabla \log p_t\big)}_{\text{Flow ODE Euler step}}$$

- **一阶展开（$1/\sqrt{1-\beta} \approx 1 + \beta/2$）：** 分解 DDPM 反向步的漂移，可见其中同时发生了两种更新。
- **结构洞见：** 每个祖先步都是**概率流 ODE 的 1 个 Euler 步**（把 $p_t \to p_s$ 传输）加上 **1 个 Langevin MCMC 步**（抑制离群漂移误差）。
:::

::: {.col .fig}
@fig:ch17-diff-ancestral-split
:::
:::
:::

::: {.slide title="连续时间：反向 SDE 与概率流 ODE"}
[Anderson 时间反演定理（1982）]{.kicker}

::: {.cols .vc}
::: {.col}
$$d\mathbf{x} = \big[\mathbf{f}(\mathbf{x}, t) - g(t)^2\nabla_{\mathbf{x}} \log p_t(\mathbf{x})\big]\,dt + g(t)\,d\bar{\mathbf{W}}$$

- **反向时间 SDE（随机）：** 由 DDPM 的祖先链离散化；新注入的布朗噪声 $g(t)\,d\bar{\mathbf{W}}$ 持续混合轨迹并抑制得分误差。
- **概率流 ODE（确定性）：** 去掉 $g\,d\bar{\mathbf{W}}$ 并把得分项减半（$g^2 \to \frac{1}{2}g^2$），从而定义 $\mathbf{x}_1 \leftrightarrow \mathbf{x}_0$ 之间的可逆双射，且共享完全相同的边缘分布 $p_t(\mathbf{x})$。
:::

::: {.col .fig}
@fig:ch17-diff-sde-vs-ode
:::
:::
:::

::: {.slide title="配对基准：20,000 个起点对精确 oracle"}
[祖先链与概率流 ODE]{.kicker}

我们从 $20{,}000$ 个共享的高斯起点 $\mathbf{x}_1$ 出发，运行 $200$ 个祖先步（VP 上的 `ema_eps`）和 $100$ 个 Euler ODE 步（线性路径上的 `ema_v`），并用相同起点与相同注入噪声配对运行精确 `oracle`：

@!gaussian-paths-samples-from-both-samplers
:::

::: {.slide title="在混合上比较 ODE 与祖先采样器"}
[解读 20,000 样本实验]{.kicker}

在 $N = 20{,}000$ 个样本下，模式权重的二项标准误为 $\sqrt{w(1-w)/N} \approx 0.0035$，可以对分布精度作出严格的检验：

- **与精确 oracle 的模式分歧不足 1%：** 在 $20{,}000$ 个起点中的 $99.5\%$ 到 $99.8\%$ 上，训练好的神经网络与精确解析后验均值把轨迹送到了**完全相同的模式**。
- **模式权重落在抽样噪声内：** 200 步祖先链与 100 步 Euler ODE 的模式权重与 oracle 相差都在 $\le 0.004$（$\approx 1\,\mathrm{SE}$）以内，模式内展布相差在 $0.01$ 以内，离群点比例也相符（$\approx 1.1\%$）。
- **确定性映射与随机修正：** ODE 把每个初始 $\mathbf{x}_1$ 确定性地映射为唯一的 $\mathbf{x}_0$（从而在 §{sec_diffusion-samplers} 中支持求逆与潜空间插值），而祖先链在每一步都注入 Langevin 噪声。
:::

::: {.slide title="综合：第 §{num:chap_diffusion} 章的生成模型"}
[统一路径、目标与采样器]{.kicker}

文献中的每一种扩散与流匹配模型，都由三个可组合的选择确定——正向路径、回归目标与反向积分器：

| 模型族 | 正向路径 | 训练目标 | 反向采样器 | 章节 |
| :--- | :--- | :--- | :--- | :--- |
| **单水平 DSM** | 固定模糊 $\mathbf{x}_0 + \sigma\boldsymbol\epsilon$ | 得分 $-\boldsymbol\epsilon/\sigma$ | 固定 $\sigma$ 的 Langevin MCMC | §{sec_diffusion-denoising} |
| **NCSN**（Song & Ermon, 2019） | 几何 VE 阶梯 $\tilde\sigma_i$ | 得分 $-\boldsymbol\epsilon/\tilde\sigma_i$（权重 $\tilde\sigma_i^2$） | 退火 Langevin 阶梯 | §{sec_diffusion-gaussian-paths} |
| **DDPM**（Ho 等，2020） | 线性 $\beta$ 的 VP（$\alpha_t^2 + \sigma_t^2 = 1$） | 噪声 $\boldsymbol\epsilon$ | 祖先链（反向 SDE） | §{sec_diffusion-gaussian-paths}–§{num:sec_diffusion-integration} |
| **流匹配 / 修正流** | 线性 $(1 - t)\mathbf{x}_0 + t\boldsymbol\epsilon$ | 速度 $\boldsymbol\epsilon - \mathbf{x}_0$ | 流 ODE 上的 Euler 法 / Heun 法 | §{sec_diffusion-gaussian-paths}–§{num:sec_diffusion-samplers} |
| **$\mathbf{v}$ 预测**（Salimans & Ho） | 余弦 VP（$\cos\frac{\pi t}{2}, \sin\frac{\pi t}{2}$） | 角速度 $\mathbf{v} = \alpha_t\boldsymbol\epsilon - \sigma_t\mathbf{x}_0$ | ODE 或祖先采样器 | §{sec_diffusion-gaussian-paths}, §{sec_diffusion-design-space} |
| **EDM**（Karras 等，2022） | VE 坐标 $\bar{\mathbf{x}} = \mathbf{x}_0 + \bar\sigma\boldsymbol\epsilon$ | 预处理后的干净点 $\hat{\mathbf{x}}_0$ | 在 $\bar\sigma^{1/\rho}$ 网格上的二阶 Heun 法 | §{sec_diffusion-samplers}–§{num:sec_diffusion-design-space} |
:::

::: {.slide title="概念检查：传输、Euler 步与 SDE 分解"}
[检验你的理解]{.kicker}

检验你对反向时间积分与采样器机制的理解：

1. **从纯噪声出发的单步 Euler：** 对我们的三模式混合，其均值为 $(-2.5, -1.5)$、$(2.5, -1.5)$、$(0, 2.5)$，权重为 $(0.5, 0.3, 0.2)$，一个 Euler 步 $\mathbf{x}_0 = \mathbf{x}_1 - \mathbf{u}_1(\mathbf{x}_1)$ 把任意初始点 $\mathbf{x}_1$ 送到哪里？
2. **纯噪声附近的误差放大：** 在线性路径上，$\hat{\mathbf{x}}_0 = (\mathbf{x}_t - t\hat{\boldsymbol\epsilon})/(1 - t)$。若噪声预测器 $\hat{\boldsymbol\epsilon}$ 在 $t = 0.95$ 处有误差 $\boldsymbol\delta$，那么速度 $\mathbf{u}_t = \hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}_0$ 中由此产生的误差有多大？
3. **反向 SDE 与流 ODE 为何共享边缘分布：** 反向 SDE 与概率流 ODE 的反向步相差哪一项？为什么该项不改变 $p_t$？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 由于 $\mathbf{u}_1(\mathbf{x}_1) = \mathbf{x}_1 - \mathbb{E}[\mathbf{x}_0]$，每个起点 $\mathbf{x}_1$ 都坍缩到全局数据均值 $\mathbb{E}[\mathbf{x}_0] = 0.5(-2.5, -1.5) + 0.3(2.5, -1.5) + 0.2(0, 2.5) = \mathbf{(-0.50, -0.70)}$。
2. 由于 $\mathbf{u}_t = (\hat{\boldsymbol\epsilon} - \mathbf{x}_t)/(1 - t)$，$\hat{\boldsymbol\epsilon}$ 中的误差 $\boldsymbol\delta$ 被放大 $1/(1 - t) = 1/0.05 = \mathbf{20\times}$（即 $\mathbf{20\,\boldsymbol\delta}$），并在 $t = 1$（$\alpha_1 = 0$）处发散。
3. 它们的反向步相差 $\frac{1}{2}g(t)^2\nabla \log p_t(\mathbf{x})\,\Delta t + g(t)\sqrt{\Delta t}\,\mathbf{z}$，这是一个步长为 $h = g(t)^2\Delta t$ 的无穷小 **Langevin 步**，其平稳分布为 $p_t$。
:::
:::

::: {.slide title="小结：反向时间积分的机制"}
[要点]{.kicker}

| 概念 / 采样器 | 数学方程 | 结构性保证 | 实际表现 |
| :--- | :--- | :--- | :--- |
| **连续性方程** | $\partial_t p_t = -\nabla \cdot (p_t \mathbf{u}_t)$ | 守恒总概率质量 | 保证 $\mathbf{u}_t = \mathbb{E}[\dot{\mathbf{x}}_t \mid \mathbf{x}_t]$ 恢复精确模式权重 |
| **概率流 ODE** | $d\mathbf{x}/dt = \mathbf{u}_t(\mathbf{x})$（$t: 1 \to 0$） | 光滑的确定性双射 $\mathbf{x}_1 \leftrightarrow \mathbf{x}_0$ | 可复现的样本、潜编码、精确似然 |
| **单步 Euler 坍缩** | $\mathbf{x}_1 - \mathbf{u}_1(\mathbf{x}_1) = \mathbb{E}[\mathbf{x}_0]$ | $t = 1$ 处的切线指向先验均值 | 把所有起点坍缩到 $\mathbb{E}[\mathbf{x}_0]$；弯曲路径需要 $\ge 10$ 步 |
| **重缩放 VE 坐标** | $\bar{\mathbf{x}} = \mathbf{x}/\alpha_t, \;\bar\sigma = \sigma_t/\alpha_t$ | 任意路径上均有 $d\bar{\mathbf{x}}/d\bar\sigma = \hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}, \bar\sigma)$ | Euler 步 $\mathbf{x}_s = \alpha_s\hat{\mathbf{x}}_0 + \sigma_s\hat{\boldsymbol\epsilon}$（即 $\eta = 0$ 的 DDIM） |
| **DDPM 祖先步** | $\frac{\mathbf{x}_t + \beta\nabla \log p_t}{\sqrt{1-\beta}} + \sqrt{\beta}\mathbf{z}$ | $= \text{Flow ODE Euler step} + \text{Langevin step}$ | 离散化 Anderson 反向 SDE；抑制漂移误差 |
:::
