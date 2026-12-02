# 采样器、反演与编辑
:label:`sec_diffusion-samplers`

扩散采样器的每一步都要对得分网络或速度网络求值一次，因此生成一张图像的计算代价随步数线性增长。在 :numref:`sec_diffusion-images` 中，概率流 ODE 的 50 步 Euler 法以二十分之一的代价就接近了 1,000 步祖先链的 Fréchet 距离（FD）。由于 :numref:`sec_diffusion-gaussian-paths` 的训练回归只依赖单点时刻 $t$ 上 $\mathbf{x}_t$ 的边缘分布，而不依赖多步联合分布，单个训练好的网络就能支撑一整个连续的随机与确定性逆过程族 :cite:`Song.Meng.Ermon.2020`。

本节推导*去噪扩散隐式模型*（DDIM）族，证明其确定性成员（$\eta = 0$）与 $(\bar{\mathbf{x}}, \bar\sigma)$ 坐标下概率流 ODE 上的 Euler 法一致，并在不同步数预算与时间网格上比较一阶（Euler/DDIM）、二阶（Heun）和多步（Adams--Bashforth / DPM-Solver++）求解器。最后，我们利用确定性 ODE 的可逆性做图像到噪声的反演、潜变量插值、部分加噪编辑和零样本图像修复。

```{.python .input #samplers-samplers-inversion-and-editing}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #samplers-samplers-inversion-and-editing}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #samplers-samplers-inversion-and-editing-1}
%%tab pytorch
torch.set_float32_matmul_precision('high')  # tf32 matmuls on tensor cores
```

## 确定性与随机采样器

:numref:`sec_diffusion-integration` 中的两个采样器，即祖先链
与 Euler 法，读取网络的方式相同，尽管其中一个
每步都加入新的噪声，另一个则不加。在
高斯路径上形如 $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$ 的
一点，网络给出干净点 $\hat{\mathbf{x}}_0$ 的估计
以及噪声 $\hat{\boldsymbol\epsilon}$ 的估计，二者
可以互相确定：

$$\hat{\mathbf{x}}_0 = \frac{\mathbf{x}_t - \sigma_t \hat{\boldsymbol\epsilon}}{\alpha_t}.$$
:eqlabel:`eq_diffusion-x0-hat`

无论网络被训练来预测什么，:numref:`sec_diffusion-integration` 中的
`d2l.make_pred` 都会把它变成一个函数 `pred(x,
alpha, sigma)`，它能在任意噪声水平上返回这一对量；本节的采样器
只读取它。

### DDIM 族与 Euler 法

取一个时刻 $t$ 和更早的时刻 $s < t$。从 $t$ 到 $s$ 的采样步
必须把服从 $\mathbf{x}_t$ 分布的点变成服从
$\mathbf{x}_s$ 分布的点；回归并不施加其他约束。写成 $\mathbf{x}_t
= \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$，在 $0$ 与 $\sigma_s$ 之间选一个噪声
尺度 $\tilde\sigma$，并令

$$\mathbf{x}_s = \alpha_s \mathbf{x}_0 + \sqrt{\sigma_s^2 - \tilde\sigma^2}\, \boldsymbol\epsilon + \tilde\sigma\, \boldsymbol\xi, \qquad \boldsymbol\xi \sim \mathcal{N}(\mathbf{0}, \mathbf{I}),$$
:eqlabel:`eq_diffusion-ddim-family`

其中 $\boldsymbol\xi$ 与 $\boldsymbol\epsilon$ 独立。两项噪声
方差相加为 $\sigma_s^2$，因此给定 $\mathbf{x}_0$，对任意 $\tilde\sigma$，点
$\mathbf{x}_s$ 的分布都正确；又因为 $\boldsymbol\epsilon = (\mathbf{x}_t - \alpha_t \mathbf{x}_0) /
$\sigma_t$，每个 $\tilde\sigma$ 都定义了从 $\mathbf{x}_t$ 到
$\mathbf{x}_s$ 的一步。采样器用网络的估计代替
$\mathbf{x}_0$ 和 $\boldsymbol\epsilon$：
即

$$\mathbf{x}_s = \alpha_s \hat{\mathbf{x}}_0 + \sqrt{\sigma_s^2 - \tilde\sigma^2}\, \hat{\boldsymbol\epsilon} + \tilde\sigma\, \boldsymbol\xi.$$
:eqlabel:`eq_diffusion-ddim-step`

这一步把预测出的干净点连同预测噪声一起移到水平 $s$，
并用新的噪声替换其中一部分。
:citet:`Song.Meng.Ermon.2020` 用一个强度
$\eta \geq 0$ 来度量新加入的部分：

$$\tilde\sigma = \eta\, \sigma_s \sqrt{1 - \kappa^2}, \qquad \kappa = \frac{\sigma_s \alpha_t}{\alpha_s \sigma_t}.$$
:eqlabel:`eq_diffusion-ddim-eta`

这里 $\kappa^2 = \mathrm{SNR}_t / \mathrm{SNR}_s < 1$，其中 $\mathrm{SNR} =
\alpha^2 / \sigma^2$。在 $\eta = 1$ 时，$\tilde\sigma^2$ 是加噪链下
给定 $\mathbf{x}_t$ 和 $\mathbf{x}_0$ 时 $\mathbf{x}_s$ 的方差
（:numref:`sec_diffusion-gaussian-paths` 的加噪链，见练习
:exref:`ex_samplers-forward-step`）。此时该步从这条链的后验中采样，
只是用估计值代替真值。在 $\eta = 0$ 时没有新噪声进入，
这一步是确定性的。这就是*去噪扩散隐式模型*（DDIM）；
之所以称为隐式，是因为它用从噪声出发的映射，而非密度链
来定义它的样本。

`ddim_sample` 在 `path.grid` 的网格上运行 DDIM 族，接受任意预测器
`pred(x, alpha, sigma) -> (x0, eps)`，并在 `t_end`（默认为数据）处停止，
以便循环可以在各水平之间对样本进行操作。

```{.python .input #samplers-ddim-is-euler-s-method}
%%tab pytorch
@torch.no_grad()  #@save
def ddim_sample(pred, x, path, steps, eta=0.0, *, t_start=1.0, t_end=0.0):
    """DDIM from x at t_start (1 is noise) to t_end; eta = 0 is deterministic.
    eta = 1 draws the posterior variance: not the ancestral sampler's."""
    a, s = path.grid(steps, t_start, t_end)
    for i in range(steps):
        x0, eps = pred(x, a[i], s[i])
        ratio = s[i + 1] * a[i] / (a[i + 1] * s[i])     # kappa of the text
        var = (eta * s[i + 1]) ** 2 * (1 - ratio ** 2)   # fresh noise
        x = a[i + 1] * x0 + math.sqrt(s[i + 1] ** 2 - var) * eps
        if var > 0:
            x = x + math.sqrt(var) * torch.randn_like(x)
    return x
```

```{.python .input #samplers-ddim-is-euler-s-method}
%%tab jax
def ddim_sample(pred, x, path, steps, eta=0.0, key=None, *,  #@save
                t_start=1.0, t_end=0.0):
    """DDIM from x at t_start (1 is noise) to t_end; eta > 0 needs a key.
    eta = 1 draws the posterior variance: not the ancestral sampler's."""
    if eta > 0 and key is None:
        raise ValueError('ddim_sample with eta > 0 draws noise: pass a key')
    a, s = path.grid(steps, t_start, t_end)
    a_t, s_t, a_s, s_s = a[:-1], s[:-1], a[1:], s[1:]
    ratio = s_s * a_t / (a_s * s_t)                     # kappa of the text
    var = (eta * s_s) ** 2 * (1 - ratio ** 2)           # fresh noise
    def step(x, inputs):
        a_t, s_t, a_s, c_eps, c_noise, key = inputs
        x0, eps = pred(x, a_t, s_t)
        x = a_s * x0 + c_eps * eps
        if eta > 0:
            x = x + c_noise * jax.random.normal(key, x.shape)
        return x, None
    keys = (jax.random.split(key, steps) if eta > 0
            else jnp.zeros(steps))                      # unused at eta = 0
    return jax.lax.scan(step, x, (a_t, s_t, a_s, jnp.sqrt(s_s ** 2 - var),
                                  jnp.sqrt(var), keys))[0]
```

一个很长的确定性步长会造成多大误差？取数据本身
在方差保持路径上服从标准正态分布。此时 $\mathbf{x}_t$
在每一时刻都服从标准正态分布，因此精确采样器不应移动任何点。
精确估计为 $\hat{\mathbf{x}}_0 = \alpha_t
\mathbf{x}_t$ 和 $\hat{\boldsymbol\epsilon} = \sigma_t \mathbf{x}_t$；
而从 $t = 1$ 到 $t = 0$ 的一大步返回 $\hat{\mathbf{x}}_0
= \alpha_1 \mathbf{x}_1$：当 $\alpha_1 \approx 0.0066$ 时，整个点云
坍缩到它的均值上。这一步在整个步长内固定噪声估计，
而沿精确轨迹它会变化。

在 $\eta = 0$ 时，这一步是 $\mathbf{x}_s = \alpha_s \hat{\mathbf{x}}_0 +
\sigma_s \hat{\boldsymbol\epsilon}$，即 `ode_sample` 在
:numref:`sec_diffusion-integration` 中所取的步。在坐标 $\bar{\mathbf{x}} =
\mathbf{x} / \alpha_t$ 与 $\bar\sigma_t = \sigma_t / \alpha_t$ 下，
它写成

$$\bar{\mathbf{x}}_s = \bar{\mathbf{x}}_t + (\bar\sigma_s - \bar\sigma_t)\, \hat{\boldsymbol\epsilon},$$

即概率流 ODE $d\bar{\mathbf{x}} / d\bar\sigma =
\hat{\boldsymbol\epsilon}$ 的一步 Euler 更新，而上面的比值 $\kappa$
正是 $\bar\sigma_s / \bar\sigma_t$。因此在每条高斯路径上，DDIM 就是
Euler 法；在 $\eta = 0$ 时，同一水平上的 `ddim_sample` 与 `ode_sample`
只是在两套坐标系中计算同一个函数。
:numref:`sec_mdl-ddim-guidance` 证明了这一等价性以及两个极端情形：单个数据点
可被任意长度的步长无误差地积分，因为此时
$\hat{\boldsymbol\epsilon}$ 沿每条轨迹都是常数；而高斯数据
在每一步都会收缩（:numref:`fig_mdl-dyn-ddim-strides`）。

### 新噪声与长步长

如果一个网络服务于所有 $\eta$，该用哪个强度？令
$f = \tilde\sigma^2 / \sigma_s^2$，步 :eqref:`eq_diffusion-ddim-step`
写成：

$$\mathbf{x}_s = \alpha_s \hat{\mathbf{x}}_0 + \sigma_s \Big(\sqrt{1 - f}\, \hat{\boldsymbol\epsilon} + \sqrt{f}\, \boldsymbol\xi\Big), \qquad f = \eta^2 \Big(1 - \frac{\mathrm{SNR}_t}{\mathrm{SNR}_s}\Big).$$

每个成员都以相同方式把干净估计放到水平 $s$；
伴随噪声方差中有比例 $f$ 是新的。在细网格上，即使 $\eta = 1$，$f$
也很小；而在十步的网格上，$\eta = 1$ 的采样器
每一步都会替换掉大部分噪声。

支持加入新噪声有一个充分理由。:numref:`sec_diffusion-integration` 中的祖先步
在一阶近似下可分解为一步 Langevin 更新，它保持当前分布 $p_t$ 不变，
并把偏离的点拉回该分布，
再加上概率流 ODE 的一步 Euler 更新；每个注入噪声且保持
边缘分布的逆过程都可同样分解
（:numref:`sec_mdl-time-reversal`）。因此随机采样器会不断把状态
拉向模型的分布，某一步犯的误差可能在下一步
被部分遗忘；而确定性采样器会把每个误差
一路带到终点。

反对它也有同样充分的理由。Langevin 的拉力只对短步长成立。
在长步长上，精确的逆转移远非高斯
（:numref:`sec_diffusion-integration` 的练习
:exref:`ex_gaussian-paths-gaussian-reversal`），而长随机步
自身也会引入误差。确定性采样器应在小预算下占优；
当步数变短后随机采样器是否会反超，我们在
:numref:`subsec_diffusion-samplers-quality` 中用图像来测量。
:numref:`fig_diffusion-two-samplers` 展示了该族在混合分布上的
两个极端成员。

![在具有精确预测器的三模态混合分布上，DDIM 族的两个极端成员：在方差保持路径上从 $t = 1$ 的三个起点（圆圈）出发，经过 200 步到达 $t = 0$（叉号）；训练数据为灰色。(a) 在 $\eta = 0$ 时，每个起点沿一条光滑曲线进入某个模态。(b) 在 $\eta = 1$ 时路径呈锯齿状，这里三条中有两条的终点落在与 (a) 不同的模态；每条路径的前半段噪声占主导，因而画得较淡。两者在 $t = 0$ 都产生相同的分布。](../img/mdl-diffusion-two-samplers.svg)
:label:`fig_diffusion-two-samplers`

必须区分两种随机采样器。祖先链加入的是前向步的方差
$\sigma_t^2 - (\alpha_t / \alpha_s)^2
$\sigma_s^2$，而 $\eta = 1$ 加入的是后验方差，后者要小
一个因子 $\sigma_s^2 / \sigma_t^2$。两者移向同一个均值。
因此祖先链不属于该族：它保留的噪声与加入的噪声
方差之和大于 $\sigma_s^2$。哪个方差才是对的？一般而言都不对。
当数据只有一个点时，后验方差是精确的，因为此时 $\mathbf{x}_t$
对 $\mathbf{x}_0$ 已无任何不确定性；而在方差保持路径上，
标准高斯数据对应的前向步方差是精确的。
对于比噪声更窄、每个坐标方差小于一的数据，
最佳高斯方差介于两者之间；对更宽的数据，它甚至可能
超过前向步的方差（练习
:exref:`ex_samplers-optimal-variance`）。在千步网格上，
除最后几步两者方差都很小之外，该因子接近一，
因此选择几乎无关紧要；但在五十步上就关系重大。

## 更少的步数

一阶方法的误差与步长成正比，因此跳过若干步
会以可预测的方式损失精度。我们先在能够精确计算之处
度量这种损失，再看更好的方法和更合理的步位
能挽回多少。事先提醒：我们在图像上得到的数字
属于某一个特定小模型，不会迁移到下一个模型；
但找出这些数字的流程可以。

### 在贯穿全章的例子上跳步

我们回到三模态混合分布 `mix`，它来自
:numref:`sec_diffusion-denoising`；它的后验均值以及随之得到的
精确对 $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$，我们在每个水平上都能算出；
`pred_exact` 把这一对包装成采样器的接口。
我们抽取 20,000 个起点和同样多的数据点，并打印数据的
*散布度*，即一个点到最近模态中心的均方距离
（:numref:`sec_diffusion-denoising`）。每个模态每个坐标的方差是
$0.25$，所以散布度略低于 $0.5$。

```{.python .input #samplers-skipping-steps-on-the-running-example-1}
%%tab pytorch
mix = d2l.GaussianMixture.three_modes()
vp, lin = d2l.GaussianPath.vp(), d2l.GaussianPath.linear()

def pred_exact(x, alpha, sigma):
    """The mixture's exact (x0, eps) at x = alpha x0 + sigma eps."""
    x0 = mix.posterior_mean(x, alpha, sigma)
    return x0, (x - alpha * x0) / sigma

torch.manual_seed(0)
z, data = torch.randn(20_000, 2), mix.sample(20_000)
print(f'data: spread {mix.summary(data)["spread"]:.3f}')
```

```{.python .input #samplers-skipping-steps-on-the-running-example-1}
%%tab jax
mix = d2l.GaussianMixture.three_modes()
vp, lin = d2l.GaussianPath.vp(), d2l.GaussianPath.linear()

def pred_exact(x, alpha, sigma):
    """The mixture's exact (x0, eps) at x = alpha x0 + sigma eps."""
    x0 = mix.posterior_mean(x, alpha, sigma)
    return x0, (x - alpha * x0) / sigma

k_z, k_data, k_eta = jax.random.split(jax.random.key(0), 3)  # k_eta: per n
z, data = jax.random.normal(k_z, (20_000, 2)), mix.sample(k_data, 20_000)
print(f'data: spread {mix.summary(data)["spread"]:.3f}')
```

有了精确预测器，同一起点下十步样本与千步样本
之间的任何差异都是大步长造成的误差；对一阶方法，
步数每翻一倍，该误差就应减半。我们在方差保持网格上
以 5 至 1,000 步运行 DDIM，打印到千步样本的平均距离
以及散布度；在 $\eta = 0$ 的散布度旁边，
还列出相同起点下 $\eta = 1$ 与祖先链的
散布度。

```{.python .input #samplers-skipping-steps-on-the-running-example}
%%tab pytorch
samples = {n: d2l.ddim_sample(pred_exact, z, vp, n)
           for n in (5, 10, 20, 50, 200, 1000)}
spread = lambda pts: f'{mix.summary(pts)["spread"]:.3f}'
for n, x in samples.items():
    gap = (x - samples[1000]).norm(dim=1).mean()
    eta1 = d2l.ddim_sample(pred_exact, z, vp, n, eta=1.0)
    chain = d2l.ancestral_sample(pred_exact, z, vp, n)
    print(f'{n:4d} steps: distance to 1,000 steps {gap:.3f}, spread '
          f'{spread(x)} (eta = 1: {spread(eta1)}, ancestral: {spread(chain)})')
d2l.scatter_panels([samples[10][:2000], samples[200][:2000]],
                   ['10 steps', '200 steps'], data=data[:2000]);
```

```{.python .input #samplers-skipping-steps-on-the-running-example}
%%tab jax
samples = {n: d2l.ddim_sample(pred_exact, z, vp, n)
           for n in (5, 10, 20, 50, 200, 1000)}
spread = lambda pts: f'{mix.summary(pts)["spread"]:.3f}'
for n, x in samples.items():
    gap = jnp.linalg.norm(x - samples[1000], axis=1).mean()
    k1, k2 = jax.random.split(jax.random.fold_in(k_eta, n))
    eta1 = d2l.ddim_sample(pred_exact, z, vp, n, 1.0, k1)
    chain = d2l.ancestral_sample(pred_exact, z, vp, n, k2)
    print(f'{n:4d} steps: distance to 1,000 steps {gap:.3f}, spread '
          f'{spread(x)} (eta = 1: {spread(eta1)}, ancestral: {spread(chain)})')
d2l.scatter_panels([samples[10][:2000], samples[200][:2000]],
                   ['10 steps', '200 steps'], data=data[:2000]);
```

距离如预期那样随步数翻倍而减半：
在模态相距约五个单位的尺度上，五步时约为 0.4，
十步时 0.2，五十步时 0.04。误差还有方向性。
十步时确定性样本的散布度约为 0.38，
而数据为 0.47 至 0.48；左图中的点云明显比身后数据更紧。
一个大步把噪声估计固定在其起始处的值，对高斯数据而言
这总会去除过多噪声（练习
:exref:`ex_samplers-gaussian-data`）；一旦噪声小到足以区分模态，
混合分布中的每个模态就表现为每个坐标方差
$0.25$ 的高斯数据。

随机采样器则会朝两个方向出错。十步时 $\eta = 1$
进一步收缩模态，散布度约为 0.32，而祖先链把它们
撑到约 0.52，超出了数据。乍看之下，加入噪声的 $\eta = 1$
反而比不加噪声的 $\eta = 0$ 更紧，这有些意外。
每个成员都在同一份预算 $\sigma_s^2$ 中分配保留噪声
与新噪声。对高斯数据，干净估计与噪声估计
都是 $\mathbf{x}_t$ 的正倍数，因此保留噪声与干净估计
同向，并通过交叉项增大其散布度。新噪声与两者独立，
只贡献自身的方差，别无其他。因此把预算从保留噪声
移向新噪声——正如粗网格上的 $\eta = 1$ 所做——
会使样本变窄（练习 :exref:`ex_samplers-gaussian-data`
证明了这一点）。祖先链保留的噪声与 $\eta = 1$ 一样多，
但还在预算之外加入新噪声；这份多余量适合
与噪声同样宽的数据，而不适合比噪声更窄的模态。
在细网格上，三种采样器都能达到数据的散布度。
一个可能朝任一方向出错的统计量，无法按数值大小排序，
因此我们在图像上采用对任一方向误差都加以惩罚的分数。

### 二阶方法与步长网格

Euler 法在一步之内保持斜率不变，
因此全程误差只与步长成正比地下降。Heun 法
（:numref:`sec_mdl-euler-runge-kutta`）把 Euler 步作为试探，
在试探点再次求斜率，
然后取两者平均值前进：

$$
\begin{aligned}
\bar{\mathbf{x}}' &= \bar{\mathbf{x}}_t + (\bar\sigma_s - \bar\sigma_t)\, \hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}_t, \bar\sigma_t), \\
\bar{\mathbf{x}}_s &= \bar{\mathbf{x}}_t + (\bar\sigma_s - \bar\sigma_t)\, \frac{\hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}_t, \bar\sigma_t) + \hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}', \bar\sigma_s)}{2}.
\end{aligned}
$$

它的误差随步长的平方下降，代价是每步两次求值。
对标准高斯数据，噪声估计为
$\hat{\boldsymbol\epsilon} = \bar\sigma \bar{\mathbf{x}} / (1 +
\bar\sigma^2)$，精确流把 $\bar{\mathbf{x}}$ 乘以
$\sqrt{(1 + \bar\sigma_s^2) / (1 + \bar\sigma_t^2)}$。从 $\bar\sigma_t =
1$ 到 $\bar\sigma_s = 0.5$，精确因子为 $0.791$，Euler 步给出
$0.75$，Heun 给出 $0.80$：误差分别为 $0.041$ 和 $0.009$，
以两倍求值量换来约四分之一的误差。两步无法再取第二个斜率。
在 $\bar\sigma = 0$ 处已无噪声可估计，而从 $\bar\sigma = \infty$
出发的步长无限大，只能写成
$\hat{\mathbf{x}}_0 + \bar\sigma_s \hat{\boldsymbol\epsilon}$ 的形式。
因此最后一步（到 $\bar\sigma = 0$）及从 $\bar\sigma = \infty$
出发的第一步都是 Euler 步；`heun_sample` 在 $n$ 步上花费
$2n - 1$ 次求值，在线性路径上从纯噪声出发则为 $2n - 2$ 次。

第二次求值是否有帮助取决于步的位置。
在具有精确场的一维混合分布上，均匀网格中的 Heun 法
在约四十次求值以下不如 Euler 法；而在向数据端加密的网格上，
它在每个预算下都胜出，同样的加密还使 Euler 法的误差
增加一倍以上
（:numref:`sec_mdl-sampling-learned-dynamics`）。
:citet:`Karras.Aittala.Aila.ea.2022` 把早期采样器一并做出的
两个选择——方法的阶数与步的布置——分离开来，
通过令 $\bar\sigma^{1/\rho}$ 等间距来加密步位，

$$\bar\sigma_i = \Big(\bar\sigma_{\max}^{1/\rho} + \tfrac{i}{n - 1}\big(\bar\sigma_{\min}^{1/\rho} - \bar\sigma_{\max}^{1/\rho}\big)\Big)^{\rho}, \qquad i = 0, \ldots, n - 1,$$

随后再走最后一步到 $\bar\sigma = 0$；对 $[-1, 1]$ 内的图像取
$\bar\sigma_{\max} = 80$、$\bar\sigma_{\min} = 0.002$ 和 $\rho = 7$。
网格是采样器自己的选择，与训练路径无关，因为
`make_pred` 能把任意水平换算成网络自己的时间。`edm_grid`
返回这些水平，`heun_sample` 沿任意水平列表走 Heun 步。
我们打印三种选择各自的十步网格：方差保持路径上时间均匀、
线性路径上时间均匀，以及 Karras 等人的网格；我们按其论文
*Elucidating the Design Space of Diffusion-Based Generative Models*
称之为 EDM 网格。

```{.python .input #samplers-second-order-and-the-step-grid}
%%tab pytorch
def edm_grid(steps, sigma_max=80.0, sigma_min=0.002, rho=7):  #@save
    """Karras et al.'s levels sigma_bar: even in sigma_bar^(1/rho), then 0."""
    hi, lo = sigma_max ** (1 / rho), sigma_min ** (1 / rho)
    return [(hi + i / (steps - 1) * (lo - hi)) ** rho
            for i in range(steps)] + [0.0]

@torch.no_grad()  #@save
def heun_sample(pred, x, sigma_bars):
    """Heun on d x_bar / d sigma_bar = eps: an Euler trial, then the average
    of the two slopes; from x at the first level to data, as ode_sample."""
    r0 = sigma_bars[0]
    xb = x if math.isinf(r0) else x * math.sqrt(1 + r0 ** 2)  # x / alpha
    for r_t, r_s in zip(sigma_bars[:-1], sigma_bars[1:]):
        x0, eps = d2l.pred_bar(pred, xb, r_t)
        x_next = x0 + r_s * eps                       # the Euler step
        if r_s > 0 and not math.isinf(r_t):           # no slope at 0 or inf
            x_next = xb + (r_s - r_t) * (
                eps + d2l.pred_bar(pred, x_next, r_s)[1]) / 2
        xb = x_next
    return xb

for name, levels in (('VP', vp.sigma_bars(10)), ('linear', lin.sigma_bars(10)),
                     ('EDM', d2l.edm_grid(10))):
    print(f'{name:7s}', ' '.join(f'{r:7.3g}' for r in levels))
```

```{.python .input #samplers-second-order-and-the-step-grid}
%%tab jax
def edm_grid(steps, sigma_max=80.0, sigma_min=0.002, rho=7):  #@save
    """Karras et al.'s levels sigma_bar: even in sigma_bar^(1/rho), then 0."""
    hi, lo = sigma_max ** (1 / rho), sigma_min ** (1 / rho)
    return [(hi + i / (steps - 1) * (lo - hi)) ** rho
            for i in range(steps)] + [0.0]

def heun_sample(pred, x, sigma_bars):  #@save
    """Heun on d x_bar / d sigma_bar = eps: an Euler trial, then the average
    of the two slopes; from x at the first level to data, as ode_sample."""
    with jax.ensure_compile_time_eval():          # the grid is a constant
        r = jnp.asarray(sigma_bars)
        from_inf = bool(jnp.isinf(r[0]))
    def step(xb, r):
        r_t, r_s = r
        x0, eps = d2l.pred_bar(pred, xb, r_t)
        x_next = x0 + r_s * eps                   # the Euler step
        correct = lambda _: xb + (r_s - r_t) * (
            eps + d2l.pred_bar(pred, x_next, r_s)[1]) / 2
        heun = jnp.isfinite(r_t) & (r_s > 0)      # no slope at inf or 0
        return jax.lax.cond(heun, correct, lambda _: x_next, None), None
    xb = x if from_inf else x * jnp.sqrt(1 + r[0] ** 2)  # x / alpha
    return jax.lax.scan(step, xb, (r[:-1], r[1:]))[0]

for name, levels in (('VP', vp.sigma_bars(10)), ('linear', lin.sigma_bars(10)),
                     ('EDM', d2l.edm_grid(10))):
    print(f'{name:7s}', ' '.join(f'{float(r):7.3g}' for r in levels))
```

时间上均匀的网格在 $\bar\sigma$ 中看起来毫无相似之处。
方差保持网格的十步中有四步落在 $152$ 到 $6.1$ 之间，
并从 $0.34$ 到达数据。线性网格用从无穷远出发的一步
就跨过 $9$ 以上的全部区域，另有七步用于 $4$ 到 $0.11$ 之间。
EDM 网格从 $80$ 开始，也有四步在 $4$ 以上，
并把最后三个水平挤在 $0.12$ 以下。哪种分配适合某个模型，
无法从水平值本身看出；下文在图像上测量。

### 指数积分器与多步求解器

Heun 法要达到二阶，每步需要第二次求值。
有一条更便宜的路线，起点正是我们一直在用的坐标；
结果表明我们一直就走在这条路上。在 $\mathbf{x}$ 中，概率流
ODE 有一部分是 $\mathbf{x}$ 的线性项，与网络无关：
例如在方差保持路径上，无论得分如何，漂移都以
$\tfrac12\beta(t)$ 的速率缩小 $\mathbf{x}$，其中 $\beta(t)$
是噪声调度率。这个线性部分的精确解是指数衰减，
这里即因子 $\alpha_t$，除以 $\alpha_t$ 就把它消去。
剩下的 $d\bar{\mathbf{x}} /
d\bar\sigma = \hat{\boldsymbol\epsilon}$ 只含网络项。
精确积分线性部分、只近似网络项，正是*指数积分器*
的思想
:cite:`Zhang.Chen.2023,Lu.Zhou.Bao.ea.2022`。DDIM 在一步内保持
$\hat{\boldsymbol\epsilon}$ 不变，是它的一阶成员；
因此那个让 DDIM 看起来像 Euler 法的坐标变换，
就是这些求解器的核心思想。高阶成员的区别仅在于
它们如何让 $\hat{\boldsymbol\epsilon}$ 在一步内变化。DPM-Solver
:cite:`Lu.Zhou.Bao.ea.2022` 在步的中点
（按 $\log \bar\sigma$ 计）再求一次值（练习 :exref:`ex_samplers-dpm-solver`）。

第二次求值可以避免。上一步已经在刚离开的水平上
求过 $\hat{\boldsymbol\epsilon}$，而*多步*方法会复用它：
由最近两次估计线性外推 $\hat{\boldsymbol\epsilon}$
到当前步的中点。令当前步的 $\Delta = \bar\sigma_s - \bar\sigma_t$，
上一步的差分为 $\Delta'$，$\hat{\boldsymbol\epsilon}_t$ 与
$\hat{\boldsymbol\epsilon}'$ 为各自起点处的估计，
则二阶 Adams--Bashforth 步
为：

$$\bar{\mathbf{x}}_s = \bar{\mathbf{x}}_t + \Delta \Big(\hat{\boldsymbol\epsilon}_t + \frac{\Delta}{2\Delta'}\big(\hat{\boldsymbol\epsilon}_t - \hat{\boldsymbol\epsilon}'\big)\Big).$$

当噪声估计在相邻两步间不变时，这就是 DDIM；
否则修正项随变化量而动，每步仍只需一次求值。
第一步没有之前的估计，因而是 Euler 步；
从 $\bar\sigma = \infty$ 出发后的那一步也一样，
此时 $\Delta'$ 为无穷。DPM-Solver++(2M) :cite:`Lu.Zhou.Bao.ea.2025`
把同一思想用于干净图像估计，并在 $\log \bar\sigma$ 中外推；
它及其同类是十到二十五次求值时的常用选择。
`multistep_sample` 沿任意水平列表执行上述步。

```{.python .input #samplers-second-order-and-the-step-grid-1}
%%tab pytorch
@torch.no_grad()
def multistep_sample(pred, x, sigma_bars):
    """Second-order Adams-Bashforth on d x_bar / d sigma_bar = eps: one
    evaluation per step, the slope extrapolated from the last two."""
    r = sigma_bars
    xb = x if math.isinf(r[0]) else x * math.sqrt(1 + r[0] ** 2)  # x / alpha
    eps_prev = 0
    for k in range(len(r) - 1):
        x0, eps = d2l.pred_bar(pred, xb, r[k])
        c = ((r[k + 1] - r[k]) ** 2 / (2 * (r[k] - r[k - 1]))
             if k > 0 and math.isfinite(r[k - 1]) else 0.0)  # 0: Euler
        xb = x0 + r[k + 1] * eps + c * (eps - eps_prev)
        eps_prev = eps
    return xb
```

```{.python .input #samplers-second-order-and-the-step-grid-1}
%%tab jax
def multistep_sample(pred, x, sigma_bars):
    """Second-order Adams-Bashforth on d x_bar / d sigma_bar = eps: one
    evaluation per step, the slope extrapolated from the last two."""
    with jax.ensure_compile_time_eval():          # the grid is a constant
        r = [float(v) for v in sigma_bars]
    c = [0.0] + [(r[k + 1] - r[k]) ** 2 / (2 * (r[k] - r[k - 1]))
                 if math.isfinite(r[k - 1]) else 0.0     # 0: Euler
                 for k in range(1, len(r) - 1)]
    def step(carry, inputs):
        xb, eps_prev = carry
        r_t, r_s, c = inputs
        x0, eps = d2l.pred_bar(pred, xb, r_t)
        return (x0 + r_s * eps + c * (eps - eps_prev), eps), None
    xb = x if math.isinf(r[0]) else x * math.sqrt(1 + r[0] ** 2)  # x / alpha
    return jax.lax.scan(step, (xb, jnp.zeros_like(xb)),
                        (jnp.array(r[:-1]), jnp.array(r[1:]),
                         jnp.array(c)))[0][0]
```

### 图像上的质量与求值次数
:label:`subsec_diffusion-samplers-quality`

在图像上，场是学出来的。我们在线性路径的速度上训练
:numref:`sec_diffusion-images` 中的类条件 U-Net
（约 120 万个参数），共一万次更新，单卡只需几分钟。
其中十分之一的标签被替换为空标签，并从其权重的
移动平均值采样。本节余下部分都使用这一个网络。
无引导的采样器（下文的 $\gamma = 1$）对每个类别
等量请求（第 $i$ 个样本对应类 $i$ mod 10）；有引导的（$\gamma > 1$）
还会求值空标签；反演与编辑则为每张图像指定
自己的标签。

```{.python .input #samplers-quality-against-evaluations-on-images-1}
%%tab pytorch
X, y, X_test, y_test = d2l.load_fashion_mnist_pm1()
loss = d2l.regression_loss(lin, 'velocity')

def batch_fn():
    i = torch.randint(0, len(X), (128,), device=X.device)
    drop = torch.rand(128, device=X.device) < 0.1   # label dropout
    return X[i], torch.where(drop, 10, y[i])        # 10 is the null label

def loss_fn(net, batch):  # the regression loss of the labeled field
    x0, c = batch
    return loss(d2l.conditional(net, c), x0)

torch.manual_seed(0)
net = d2l.UNet(ch=64, num_classes=10).to(X.device)
net, ema, _ = d2l.train_regression(net, loss_fn, batch_fn, 10_000)
```

```{.python .input #samplers-quality-against-evaluations-on-images-1}
%%tab jax
X, y, X_test, y_test = d2l.load_fashion_mnist_pm1()
loss = d2l.regression_loss(lin, 'velocity')

def batch_fn(key):
    k1, k2 = jax.random.split(key)
    i = jax.random.randint(k1, (128,), 0, len(X))
    drop = jax.random.uniform(k2, (128,)) < 0.1     # label dropout
    return X[i], jnp.where(drop, 10, y[i])          # 10 is the null label

def loss_fn(net, batch, key):  # the regression loss of the labeled field
    x0, c = batch
    return loss(d2l.conditional(net, c), x0, key)

net = d2l.UNet(ch=64, num_classes=10, rngs=nnx.Rngs(0))
net, ema, _ = d2l.train_regression(net, loss_fn, batch_fn, 10_000,
                                   jax.random.key(0))
```

我们用 1,000 个样本与 1,000 张测试图像在
`d2l.FeatureCNN` 特征下的 Fréchet 距离（FD）打分
（:numref:`sec_diffusion-images`）。在此规模下，两组真实图像
彼此的得分已略低于 1，换一批图像得分会变动
0.15 到 0.2（:numref:`subsec_diffusion-fd-reference`）。
因此每项测量都在三组各 1,000 张噪声图像上重复，
所有采样器共享这些图像，使每次比较都成对，
结果按均值±半极差报告；基线是测试图像与另外三组
真实图像的比较。半极差之内的差异不算差异。`fd_runs` 还接受
一个引导尺度 $\gamma$，下一小节会用到；$\gamma = 1$
即普通的条件场。

```{.python .input #samplers-quality-against-evaluations-on-images-2}
%%tab pytorch
cnn = d2l.fashion_feature_cnn(X, y)
features = lambda imgs: d2l.fd_features(cnn, imgs)
f_test = features(X_test[:1000])
floors = [d2l.fid_score(features(X_test[k:k + 1000]), f_test)
          for k in (1000, 2000, 3000)]
labels = torch.arange(1000, device=X.device) % 10   # sample i has class i % 10
gen = torch.Generator(X.device).manual_seed(1)
noises = [torch.randn(1000, 1, 28, 28, device=X.device, generator=gen)
          for _ in range(3)]                        # shared by every sampler

def fd_runs(sampler, n, gamma=1.0):
    """FD of sampler(pred, noise, n) on each noise draw, field cfg(gamma)."""
    pred = d2l.make_pred(d2l.cfg(ema, labels, gamma), lin, 'velocity')
    return [d2l.fid_score(features(sampler(pred, z, n).clamp(-1, 1)), f_test)
            for z in noises]

def mean_range(fds):  # the mean, plus or minus half the range of the draws
    return f'{np.mean(fds):5.2f}±{(max(fds) - min(fds)) / 2:.2f}'

print('floor, 1,000 real images against 1,000 others: FD', mean_range(floors))
```

```{.python .input #samplers-quality-against-evaluations-on-images-2}
%%tab jax
cnn = d2l.fashion_feature_cnn(X, y)
features = lambda imgs: d2l.fd_features(cnn, imgs)
f_test = features(X_test[:1000])
floors = [d2l.fid_score(features(X_test[k:k + 1000]), f_test)
          for k in (1000, 2000, 3000)]
labels = jnp.arange(1000) % 10                      # sample i has class i % 10
k_noise, k_run = jax.random.split(jax.random.key(1))
noises = [jax.random.normal(k, (1000, 28, 28, 1))   # shared by every sampler
          for k in jax.random.split(k_noise, 3)]
run_keys = iter(jax.random.split(k_run, 1000))      # fresh noise of the samplers

@nnx.jit(static_argnums=(0, 1, 2))  # one trace per sampler, step count, gamma
def sample(sampler, n, gamma, model, c, z, key):
    pred = d2l.make_pred(d2l.cfg(model, c, gamma), lin, 'velocity')
    return sampler(pred, z, n, key).clip(-1, 1)

def fd_runs(sampler, n, gamma=1.0):
    """FD of sampler(pred, noise, n, key) on each noise draw, field cfg(gamma)."""
    keys = jax.random.split(next(run_keys), len(noises))
    return [d2l.fid_score(features(sample(sampler, n, gamma, ema, labels, z, k)),
                          f_test) for z, k in zip(noises, keys)]

def mean_range(fds):  # the mean, plus or minus half the range of the draws
    return f'{np.mean(fds):5.2f}±{(max(fds) - min(fds)) / 2:.2f}'

print('floor, 1,000 real images against 1,000 others: FD', mean_range(floors))
```

基线约为 0.9。第一张表回答了上文留下的问题：
在方差保持路径上取时间均匀的步，此时 $\eta = 0$ 的 DDIM
就是上面打印的第一个网格上的 Euler 法。如果噪声能修正
确定性采样器一路带到终点的误差，那么随着步数缩短，
$\eta = 1$ 和祖先链应逐渐接近 $\eta = 0$，
并在千步之前反超它。

```{.python .input #samplers-quality-against-evaluations-on-images-3}
%%tab pytorch
vp_samplers = {  # the DDIM family and the ancestral chain, even steps on VP
    'DDIM, eta = 0': lambda p, z, n: d2l.ddim_sample(p, z, vp, n),
    'DDIM, eta = 1': lambda p, z, n: d2l.ddim_sample(p, z, vp, n, eta=1.0),
    'ancestral': lambda p, z, n: d2l.ancestral_sample(p, z, vp, n)}
steps = (10, 20, 50, 100, 200, 1000)
torch.manual_seed(2)  # the fresh noise of the stochastic samplers
fd_vp = {name: [fd_runs(f, n) for n in steps]
         for name, f in vp_samplers.items()}
print('steps        ', ''.join(f'{n:>11d}' for n in steps))
for name, row in fd_vp.items():
    print(f'{name:13s}', ''.join(f'{mean_range(v):>11s}' for v in row))
```

```{.python .input #samplers-quality-against-evaluations-on-images-3}
%%tab jax
vp_samplers = {  # the DDIM family and the ancestral chain, even steps on VP
    'DDIM, eta = 0': lambda p, z, n, k: d2l.ddim_sample(p, z, vp, n),
    'DDIM, eta = 1': lambda p, z, n, k: d2l.ddim_sample(p, z, vp, n, 1.0, k),
    'ancestral': lambda p, z, n, k: d2l.ancestral_sample(p, z, vp, n, k)}
steps = (10, 20, 50, 100, 200, 1000)
fd_vp = {name: [fd_runs(f, n) for n in steps]
         for name, f in vp_samplers.items()}
print('steps        ', ''.join(f'{n:>11d}' for n in steps))
for name, row in fd_vp.items():
    print(f'{name:13s}', ''.join(f'{mean_range(v):>11s}' for v in row))
```

它们逐渐接近，但从未反超。在两百步以内，每个预算下
$\eta = 0$ 的得分都比 $\eta = 1$ 低三分之一到近一半，
远超半极差；到千步时三者相差约 0.2 以内，
落在约 1.3 到 1.5 之间。在这个模型上新噪声从未奏效：
没有任何预算下随机采样器能以超过半极差的优势胜过
$\eta = 0$，千步时祖先链也只是打平。
百步以内祖先链输得最多，五十步时约为 8 到 11，
比十步的 DDIM（略高于 5）还差。它的前向步方差
适合与噪声同样宽的数据，但噪声一旦变小，衣物形状
就已基本确定，多余的方差应表现为噪点；
下一小节末尾的图像行展示了这一点。DDIM 自身在百步后
变化约十分之一；五十步时它已接近千步链约三分之一以内，
而求值量只有其二十分之一，这正是
:citet:`Song.Meng.Ermon.2020` 的核心结果。

关于新噪声的结论只属于这个模型，不应照搬到大模型上。
在 $64 \times 64$ 像素的 ImageNet 上，
:citet:`Karras.Aittala.Aila.ea.2022` 发现，在每个 Heun 步前加入
少量经过调节的噪声，优于其确定性采样器；
:citet:`song2021score` 的预测-校正采样器在求解器步之间
插入 Langevin 步，效果类似；Restart sampling
:cite:`Xu.Deng.Cheng.ea.2023` 则在预算大时收益最大。
机制正是上文所述的 Langevin 拉力。大模型处理困难数据时
会犯下后续噪声仍能纠正的误差，只要步数足够，
这种纠正就超过了噪声引入的方差。

第二张表按网络求值次数而非步数统计，因为这才是
一个样本的真实代价。它在三个网格上以约 10 到 100 次求值
运行 Euler 法、Heun 法和多步采样器：线性网格、
Karras 等人取 $\rho = 7$ 的 EDM 网格，以及取 $\rho = 3$
的同一网格——后者把水平从数据端移向高噪声端。
Heun 法的步数约为一半；在从有限水平出发的 EDM 网格上，
求值次数比预算少一次。

```{.python .input #samplers-quality-against-evaluations-on-images-6}
%%tab pytorch
grids = {'linear': lin.sigma_bars, 'EDM': d2l.edm_grid,
         'EDM, rho = 3': lambda n: d2l.edm_grid(n, rho=3)}
solvers = {'Euler': d2l.ode_sample, 'Heun': d2l.heun_sample,
           'multistep': multistep_sample}
budgets = (10, 20, 50, 100)  # network evaluations per sample

def on_grid(solver, grid):  # a sampler (pred, noise, steps)
    return lambda p, z, n: solver(p, z, grid(n))

def num_steps(s, g, b):  # Heun skips its second slope only at sigma = inf, 0:
    # b // 2 + 1 steps on the linear grid (b evaluations, the first level is
    # infinite), b // 2 on the EDM grids (b - 1)
    return (b // 2 + (g == 'linear')) if s == 'Heun' else b

fd_ode = {(s, g): [fd_runs(on_grid(solver, grid), num_steps(s, g, b))
                   for b in budgets]
          for s, solver in solvers.items() for g, grid in grids.items()}
print('evaluations            ', ''.join(f'{b:>11d}' for b in budgets))
for (s, g), row in fd_ode.items():
    print(f'{s + ", " + g:23s}', ''.join(f'{mean_range(v):>11s}' for v in row))
```

```{.python .input #samplers-quality-against-evaluations-on-images-6}
%%tab jax
grids = {'linear': lin.sigma_bars, 'EDM': d2l.edm_grid,
         'EDM, rho = 3': lambda n: d2l.edm_grid(n, rho=3)}
solvers = {'Euler': d2l.ode_sample, 'Heun': d2l.heun_sample,
           'multistep': multistep_sample}
budgets = (10, 20, 50, 100)  # network evaluations per sample

def on_grid(solver, grid):  # a sampler (pred, noise, steps, key)
    return lambda p, z, n, k: solver(p, z, grid(n))

def num_steps(s, g, b):  # Heun skips its second slope only at sigma = inf, 0:
    # b // 2 + 1 steps on the linear grid (b evaluations, the first level is
    # infinite), b // 2 on the EDM grids (b - 1)
    return (b // 2 + (g == 'linear')) if s == 'Heun' else b

fd_ode = {(s, g): [fd_runs(on_grid(solver, grid), num_steps(s, g, b))
                   for b in budgets]
          for s, solver in solvers.items() for g, grid in grids.items()}
print('evaluations            ', ''.join(f'{b:>11d}' for b in budgets))
for (s, g), row in fd_ode.items():
    print(f'{s + ", " + g:23s}', ''.join(f'{mean_range(v):>11s}' for v in row))
```

两张表在哪里交汇？下图把第一张表的采样器与
线性网格上的三种求解器放在同一条网络求值轴上。

```{.python .input #samplers-quality-against-evaluations-on-images-4}
%%tab pytorch, jax
curves = {**{name: (steps, row) for name, row in fd_vp.items()},
          **{f'{s}, linear': (budgets, fd_ode[s, 'linear']) for s in solvers}}
d2l.plot([x for x, _ in curves.values()] + [[10, 1000]],
         [[np.mean(v) for v in row] for _, row in curves.values()]
         + [[np.mean(floors)] * 2], 'network evaluations', 'FD',
         legend=list(curves) + ['floor'], xscale='log', yscale='log',
         figsize=(6, 4), fmts=('o-', 's-', '^-', 'v--', 'D--', 'x-.', 'k:'))
```

二阶方法最先到达模型的渐近 FD 平台（$\approx 1.1$–$1.3$，约比有限样本基线高 $0.3$）：线性网格上的 Heun 法在 20 次函数求值时达到 $\approx 1.2$–$1.3$，二阶多步求解器在 50 次时达到，而 Euler 法需要 50 到 100 次。

步位安排与求解器阶数同样重要。在 10 次求值时，Euler 法在线性网格上得分 $\approx 3.2$，VP 网格上 $\approx 5$，EDM（$\rho = 7$）网格上 $\approx 6.5$，而 Heun 法在线性网格上为 $\approx 1.6$，在 EDM 上却是 $12$–$15$。把 $\rho$ 降到 $3$（把步从数据端移向高噪声端）会让 10 次和 20 次求值时的表现进一步恶化。在 $\bar\sigma \approx 4$ 以上（约为像素标准差 $\approx 0.7$ 的数倍），带噪图像几乎是纯高斯噪声，轨迹近乎笔直；线性网格用两步（$\infty \to 9 \to 4$）跨过 $\bar\sigma > 4$，而十步 EDM 网格在那里花掉四步，留给衣物结构形成的中段区域就太少。

### 积分误差、引导与采样器的选择

迄今为止只有 FD 用来评判采样器，而 FD 给一组样本打分。
它并不说明每个样本离同一噪声图像经场的精确积分
所能到达的点有多远。为了看清求解器在 FD 察觉之外
损失了什么，我们用 200 次求值的 Heun 法对每张噪声图像
积分作为参考，并测量每个求解器到它的
逐像素均方根距离。

我们对两个场都这样做，因为引导改变了被积分的场。
无分类器引导
（:numref:`subsec_diffusion-images-guided`）从无标签预测
外推到有标签预测，$\tilde{\mathbf{u}} = \mathbf{u}_\varnothing +
\gamma(\mathbf{u}_c - \mathbf{u}_\varnothing)$，所以 $\gamma = 1$
是条件场，而每次引导求值需要两次网络前向。
一个超出其两个组成部分之外外推的场，沿轨迹的变化
也应更快；我们预期在 $\gamma = 2$ 时每个求解器
都需要更多求值才能跟上它。

```{.python .input #samplers-quality-against-evaluations-on-images-7}
%%tab pytorch
def endpoints(solver, n, gamma):
    """Samples of a solver with n steps on the linear grid, per noise draw."""
    pred = d2l.make_pred(d2l.cfg(ema, labels, gamma), lin, 'velocity')
    return [solver(pred, z, lin.sigma_bars(n)).clamp(-1, 1) for z in noises]

for gamma in (1.0, 2.0):
    refs = endpoints(d2l.heun_sample, 101, gamma)    # 200 evaluations
    fds = [d2l.fid_score(features(x), f_test) for x in refs]
    print(f'gamma = {gamma:.0f}, reference: FD {mean_range(fds)}; '
          'FD and RMS distance to it')
    print('evaluations', ''.join(f'{b:>18d}' for b in (10, 20, 50)))
    for s, solver in solvers.items():
        cols = []
        for b in (10, 20, 50):
            xs = endpoints(solver, b // 2 + 1 if s == 'Heun' else b, gamma)
            fds = [d2l.fid_score(features(x), f_test) for x in xs]
            rms = np.mean([((x - r) ** 2).mean().sqrt().item()
                           for x, r in zip(xs, refs)])
            cols.append(f'  {mean_range(fds)} {rms:.3f}')
        print(f'  {s:9s}', ''.join(cols))
```

```{.python .input #samplers-quality-against-evaluations-on-images-7}
%%tab jax
def endpoints(solver, n, gamma):
    """Samples of a solver with n steps on the linear grid, per noise draw."""
    keys = jax.random.split(next(run_keys), len(noises))  # unused: no noise
    return [sample(on_grid(solver, lin.sigma_bars), n, gamma, ema, labels,
                   z, k) for z, k in zip(noises, keys)]

for gamma in (1.0, 2.0):
    refs = endpoints(d2l.heun_sample, 101, gamma)    # 200 evaluations
    fds = [d2l.fid_score(features(x), f_test) for x in refs]
    print(f'gamma = {gamma:.0f}, reference: FD {mean_range(fds)}; '
          'FD and RMS distance to it')
    print('evaluations', ''.join(f'{b:>18d}' for b in (10, 20, 50)))
    for s, solver in solvers.items():
        cols = []
        for b in (10, 20, 50):
            xs = endpoints(solver, b // 2 + 1 if s == 'Heun' else b, gamma)
            fds = [d2l.fid_score(features(x), f_test) for x in xs]
            rms = np.mean([float(jnp.sqrt(((x - r) ** 2).mean()))
                           for x, r in zip(xs, refs)])
            cols.append(f'  {mean_range(fds)} {rms:.3f}')
        print(f'  {s:9s}', ''.join(cols))
```

两种度量并不一致，这种不一致让我们对 FD 有了认识。
在无引导的十次求值下，Heun 的样本比 Euler 的离参考更远
（距离 0.12 到 0.13，而 Euler 约 0.1），但其 FD 只有 Euler 的
一半（约 1.6 对约 3.2）。FD 给样本的分布打分，
而非每个样本各自的误差：求解器完全可能为给定噪声图像
画出错误的衣物，却仍画出一组真实的图像。

正如预期，引导让场更难跟随。在 $\gamma = 2$ 时，
参考本身的得分约为 2.1 到 2.3，因为引导用真实性
换取与类别的一致性。二十次求值时，每个求解器仍比它高
0.4 到 1；到五十次时，多步采样器已达到参考的范围
或其边缘，而 Heun 法高出 0.15 到 0.2，Euler 法约高 0.3。
距离只在部分上印证了预测。二十次求值时，Heun 到参考的距离
比无引导时大三分之一到一半，但 Euler 法和多步采样器的
变化只有六分之一或更少；在十次和二十次求值时，
多步采样器都是三者中最接近的。因此在引导下，
只有多步采样器在五十次求值（一百次网络前向）时
到达平台；Heun 法和 Euler 法需要更多，
而表中并未说明究竟需要多少。

积分误差也可以直接看到。下面是四种采样器各八张图像，
来自相同的八张噪声图像和标签：50 步的祖先链、
10 步和 50 步的 DDIM，以及线性网格上 20 次求值的
Heun 法。

```{.python .input #samplers-quality-against-evaluations-on-images-5}
%%tab pytorch
z8 = noises[0][:8]
pred8 = d2l.make_pred(d2l.conditional(ema, labels[:8]), lin, 'velocity')
rows = [d2l.ancestral_sample(pred8, z8, vp, 50),
        d2l.ddim_sample(pred8, z8, vp, 10), d2l.ddim_sample(pred8, z8, vp, 50),
        d2l.heun_sample(pred8, z8, lin.sigma_bars(11))]
d2l.show_gray(torch.cat(rows).clamp(-1, 1), 4, 8);
```

```{.python .input #samplers-quality-against-evaluations-on-images-5}
%%tab jax
z8 = noises[0][:8]
pred8 = d2l.make_pred(d2l.conditional(ema, labels[:8]), lin, 'velocity')
rows = [d2l.ancestral_sample(pred8, z8, vp, 50, next(run_keys)),
        d2l.ddim_sample(pred8, z8, vp, 10), d2l.ddim_sample(pred8, z8, vp, 50),
        d2l.heun_sample(pred8, z8, lin.sigma_bars(11))]
d2l.show_gray(jnp.concatenate(rows).clip(-1, 1), 4, 8);
```

三行确定性的结果逐列吻合，因为确定性采样器
逼近的是同一个从噪声到图像的映射；十步会平滑掉
五十步与 Heun 法一致认同的细节，如印花和边缘。
祖先链那一行则满是颗粒，背景和纹理上都有噪点。
这正是第一张表中多余的方差，在此变得可见。

那么，对一个尚未测量过的模型，该如何选择采样器？
固定一组噪声图像和一个评分指标，从模型自身训练路径网格上的
确定性求解器开始，不断把求值次数翻倍，直到分数的变化
不再超过其多次运行间的波动范围。剩下的就是模型自身的误差；
采样器能做到的最好之事，就是不再叠加自己的误差。
在这个模型上，该流程停在图中曲线趋于平缓之处：
Heun 法约二十次求值，而新噪声从未带来帮助。
在引导下它停得更晚，约需多步采样器五十次求值；
后者每步只需一次求值且积分误差最小，因而是这种情况下
更好的默认选择。从论文里拿来的网格，在取代训练网格前
也应通过同样的检验。十次求值时还没有求解器到达平台，
而要用一两步就到达平台，则需要另一类模型
（:numref:`sec_diffusion-few-step`）。

## 反演与编辑

确定性采样器积分一个微分方程，而微分方程可以沿
任一方向运行。反向运行会为每张图像得到一个噪声图像，
即它的*代码*，采样器可由该代码复现原图。
代码使图像之间的插值成为可能。同一个采样器
若从部分加噪的图像出发，或在每一步施加约束，
就能完成编辑与修复，且都无需重新训练。

### 潜代码

`ddim_invert` 反向运行确定性采样器，从 $t = 0$ 的图像
向噪声方向上行。每一步用 Euler 步从水平 $t$
走到下一个水平 $t' > t$：

$$\bar{\mathbf{x}}_{t'} = \bar{\mathbf{x}}_t + (\bar\sigma_{t'} - \bar\sigma_t)\, \hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}_t, \bar\sigma_t),$$

噪声估计在低端读取，那是编码器唯一可用的点。
第一步在 $\bar\sigma = 0$ 处进行，此处预测器无定义，
因而改用下一个水平的噪声水平来读取图像。

```{.python .input #samplers-the-latent-code}
%%tab pytorch
@torch.no_grad()  #@save
def ddim_invert(pred, x, path, steps, t_end=1.0):
    """Deterministic DDIM run backwards, from data x at t = 0 to t_end."""
    a, s = path.grid(steps, 0.0, t_end)
    for i in range(steps):
        j = max(i, 1)  # at t = 0 (sigma = 0) x is read at the next level
        eps = pred(x, a[j], s[j])[1]
        x = a[i + 1] * (x - s[i] * eps) / a[i] + s[i + 1] * eps
    return x
```

```{.python .input #samplers-the-latent-code}
%%tab jax
def ddim_invert(pred, x, path, steps, t_end=1.0):  #@save
    """Deterministic DDIM run backwards, from data x at t = 0 to t_end."""
    a, s = path.grid(steps, 0.0, t_end)
    j = np.maximum(np.arange(steps), 1)  # at t = 0 x is read at the next level
    def step(x, inputs):
        a_t, s_t, a_s, s_s, a_j, s_j = inputs
        eps = pred(x, a_j, s_j)[1]
        return a_s * (x - s_t * eps) / a_t + s_s * eps, None
    return jax.lax.scan(step, x, (a[:-1], s[:-1], a[1:], s[1:], a[j], s[j]))[0]
```

解码器则退回去，它使用在高端读取的
$\hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}_{t'}, \bar\sigma_{t'})$。
两次估计相差 $\hat{\boldsymbol\epsilon}$ 在一步内的变化，
所以即使场是精确的，往返也不精确；
其误差应像任何一阶误差那样随步长缩小。
往返过程沿两个方向运行同一个场，
因此其误差就是该场上各步的误差，
无论该场本身是否正确。学得的场仍可能比精确场
沿轨迹变化得更快；那样它的往返就会比
穿过精确场的往返收敛得更慢。我们在线性路径上
以 10 到 200 步编码并解码 100 张测试图像，每张各有自己的标签；
并让 20,000 个混合分布点
在精确场上走同样的往返。

```{.python .input #samplers-the-latent-code-1}
%%tab pytorch
x0 = X_test[:100]
pred = d2l.make_pred(d2l.conditional(ema, y_test[:100]), lin, 'velocity')
codes = {n: d2l.ddim_invert(pred, x0, lin, n) for n in (10, 20, 50, 100, 200)}
recon = {n: d2l.ddim_sample(pred, code, lin, n) for n, code in codes.items()}
for n in codes:  # the mixture's points through its exact field, for contrast
    back = d2l.ddim_sample(pred_exact, d2l.ddim_invert(pred_exact, data, lin, n),
                           lin, n)
    print(f'{n:3d} steps: squared error per pixel '
          f'{((recon[n] - x0) ** 2).mean():.4f}, code std {codes[n].std():.2f}; '
          f'mixture {((back - data) ** 2).mean():.4f}')
d2l.show_gray(torch.cat([x0[:8], recon[10][:8], recon[50][:8]]), 3, 8);
```

```{.python .input #samplers-the-latent-code-1}
%%tab jax
x0 = X_test[:100]
pred = d2l.make_pred(d2l.conditional(ema, y_test[:100]), lin, 'velocity')
codes = {n: d2l.ddim_invert(pred, x0, lin, n) for n in (10, 20, 50, 100, 200)}
recon = {n: d2l.ddim_sample(pred, code, lin, n) for n, code in codes.items()}
for n in codes:  # the mixture's points through its exact field, for contrast
    back = d2l.ddim_sample(pred_exact, d2l.ddim_invert(pred_exact, data, lin, n),
                           lin, n)
    print(f'{n:3d} steps: squared error per pixel '
          f'{((recon[n] - x0) ** 2).mean():.4f}, code std {codes[n].std():.2f}; '
          f'mixture {((back - data) ** 2).mean():.4f}')
d2l.show_gray(jnp.concatenate([x0[:8], recon[10][:8], recon[50][:8]]), 3, 8);
```

两种往返都不精确，但误差都稳步下降：
从十步到百步，两者的均方根误差都缩小约六倍，
远不到一阶误差应有的十倍；从五十步起，
图像的误差下降至少与混合分布一样快。
因此学得的场沿其轨迹并不比精确场更粗糙，
剩下的只是各步的误差。五十步时，在 $-1$ 到 $1$ 的尺度上
每像素为 0.05 到 0.06，第三行接近原图；
十步时约为 0.19，第二行丢失了细节，
比如最后一件衬衫的格纹。

代码则不那么令人满意。十步时其标准差约为 0.7，
二百步时仍低于 0.9，因此能复现图像的代码
比采样器设计起点所用的噪声更窄。
所以代码并不是标准高斯噪声的典型样本，
每当在代码之间插值或在附近抽取新代码时，
都必须小心。

通过代码编辑真实照片的方法还遇到第二个独立的困难。
反演沿一个场的轨迹进行，而引导采样器积分的是另一个场，
因此从代码出发做引导采样会偏离那条轨迹，
不再返回原图。Null-text inversion
:cite:`Mokady.Hertz.Aberman.ea.2023` 的做法是在每一步优化空标签
嵌入，直到引导采样器能从其代码中复现图像，
从而修复这一问题。

由于采样器是其代码的连续函数，我们可以在两幅图像的代码
之间插值，从而在其间移动。直线是糟糕的路径。
两个范数同为 $r$、夹角为 $\omega$ 的代码，在其中点的
范数为 $r \cos(\omega/2)$；当两个代码近乎正交时
（独立噪声图像正是如此），范数约缩小 $\sqrt{2}$ 倍，
而解码器从未从这么短的代码出发过。球面插值则改为
沿两个代码之间的大圆移动：

$$
\begin{aligned}
\mathbf{z}_u &= \frac{\sin\big((1 - u)\omega\big)\, \mathbf{z}_0 + \sin(u \omega)\, \mathbf{z}_1}{\sin \omega}, \\
\cos \omega &= \frac{\mathbf{z}_0^\top \mathbf{z}_1}{\|\mathbf{z}_0\| \|\mathbf{z}_1\|},
\end{aligned}
$$

这样能保持端点的范数。我们在测试图像中两只短靴的
50 步代码之间解码八个点；整行同属一个类别，
解码器便只需使用一个标签。

```{.python .input #samplers-the-latent-code-2}
%%tab pytorch
i, j = torch.nonzero(y_test[:100] == y_test[0])[:2, 0]  # one class: one field
z0, z1 = codes[50][i], codes[50][j]
omega = torch.arccos(((z0 * z1).sum() / (z0.norm() * z1.norm())).clamp(-1, 1))
u = torch.linspace(0, 1, 8, device=z0.device).reshape(-1, 1, 1, 1)
zs = (torch.sin((1 - u) * omega) * z0 + torch.sin(u * omega) * z1
      ) / torch.sin(omega)
pred_i = d2l.make_pred(d2l.conditional(ema, y_test[i].repeat(8)), lin,
                       'velocity')
d2l.show_gray(d2l.ddim_sample(pred_i, zs, lin, 50), 1, 8);
```

```{.python .input #samplers-the-latent-code-2}
%%tab jax
i, j = jnp.nonzero(y_test[:100] == y_test[0])[0][:2]  # one class: one field
z0, z1 = codes[50][i], codes[50][j]
omega = jnp.arccos(jnp.clip(
    (z0 * z1).sum() / (jnp.linalg.norm(z0) * jnp.linalg.norm(z1)), -1, 1))
u = jnp.linspace(0, 1, 8).reshape(-1, 1, 1, 1)
zs = (jnp.sin((1 - u) * omega) * z0 + jnp.sin(u * omega) * z1
      ) / jnp.sin(omega)
pred_i = d2l.make_pred(d2l.conditional(ema, jnp.full(8, y_test[i])), lin,
                       'velocity')
d2l.show_gray(d2l.ddim_sample(pred_i, zs, lin, 50), 1, 8);
```

形状从一只靴子逐渐过渡到另一只，但中间几帧
更像两只靴子的叠加，而非第三只靴子。
球面插值使代码保持合适的范数；但没有任何机制
让解码器把两只靴子之间的代码映射成第三只靴子。

### 通过部分加噪编辑

反演找到的是能精确复现图像的噪声。编辑所需的恰恰相反：
一个忘掉输入细节、却保留其布局的起点。
因此 :citet:`Meng.He.Song.ea.2022` 直接对粗糙输入
$\mathbf{y}$（如草图或粗略拼贴）加入新噪声，到中间时刻
$t_0$，使 $\mathbf{x}_{t_0} = \alpha_{t_0}
\mathbf{y} + \sigma_{t_0} \boldsymbol\epsilon$，再从 $t_0$
把采样器跑回数据端。噪声掩盖了输入中真实图像所没有的细节，
采样器用真实图像才有的细节替换它们，
而粗粒度布局得以保留。时刻 $t_0$ 决定了忠实于输入
与真实性之间的平衡。这个平衡能有多好？

我们的粗糙输入是十张类均值图像，即没有任何真实衣物
会呈现的模糊轮廓；每张加噪一百次到 $t_0 \in \{0.3,
0.5, 0.7, 1\}$，并在各自类别标签下用 25 步 DDIM 积分回去。
我们打印到输入的逐像素平方距离（忠实度）以及 1,000 个
输出的 FD（真实性）；$t_0 = 0$ 那一行存放输入本身。

```{.python .input #samplers-editing-by-partial-noising}
%%tab pytorch
means = torch.stack([X[y == c].mean(0) for c in range(10)])
inputs = means.repeat(100, 1, 1, 1)                  # 1,000 inputs, class i % 10
pred = d2l.make_pred(d2l.conditional(ema, labels), lin, 'velocity')
torch.manual_seed(2)
eps = torch.randn_like(inputs)
edits = {0.0: inputs}
for t0 in (0.3, 0.5, 0.7, 1.0):
    x_t0 = lin.sample(inputs, torch.full((1000,), t0, device=X.device), eps)
    edits[t0] = d2l.ddim_sample(pred, x_t0, lin, 25, t_start=t0).clamp(-1, 1)
for t0, x in edits.items():
    print(f't0 = {t0:.1f}: squared distance to the input '
          f'{((x - inputs) ** 2).mean():.3f}, '
          f'FD {d2l.fid_score(features(x), f_test):.2f}')
d2l.show_gray(torch.cat([x[:10] for x in edits.values()]), 5, 10);
```

```{.python .input #samplers-editing-by-partial-noising}
%%tab jax
means = jnp.stack([X[y == c].mean(0) for c in range(10)])
inputs = jnp.tile(means, (100, 1, 1, 1))             # 1,000 inputs, class i % 10
pred = d2l.make_pred(d2l.conditional(ema, labels), lin, 'velocity')
eps = jax.random.normal(jax.random.key(2), inputs.shape)
edits = {0.0: inputs}
for t0 in (0.3, 0.5, 0.7, 1.0):
    x_t0 = lin.sample(inputs, jnp.full((1000,), t0), eps)
    edits[t0] = d2l.ddim_sample(pred, x_t0, lin, 25, t_start=t0).clip(-1, 1)
for t0, x in edits.items():
    print(f't0 = {t0:.1f}: squared distance to the input '
          f'{((x - inputs) ** 2).mean():.3f}, '
          f'FD {d2l.fid_score(features(x), f_test):.2f}')
d2l.show_gray(jnp.concatenate([x[:10] for x in edits.values()]), 5, 10);
```

输入的 FD 为 85 到 87；随着 $t_0$ 增大，到输入的
距离增加，而 FD 下降。在 $t_0 = 0.3$ 时，输出比均值图像清晰，
却斑驳难看，其约 30 的 FD 相当于十步祖先链，
远逊于任何确定性采样器。在 $0.5$ 时，它们看起来像
纹理奇怪的衣物（11 到 12）。只有在 $0.7$ 时，FD 才降到约 4，
接近十步确定性采样器，而此时输入只剩轮廓与姿态。
到 $t_0 = 1$ 时输入完全消失：每个输出都是其类别的新样本，
FD 低于 2；由于两行从相同的噪声图像出发，
$0.7$ 与 $1$ 两行常常看起来相似。
对于像类均值这样粗糙的输入，真实性只有在 $t_0$
大到几乎不剩输入痕迹时才会到来。

### 图像修复

假设我们知道图像的一部分（比如上半部分），希望模型补全其余部分。
用 $\mathbf{m}$ 表示在已知像素上取 1 的掩码，
用 $\mathbf{y}$ 表示这些像素的值。在每个水平上，我们知道
$\mathbf{x}_s$ 的已知像素应是什么样子：$\alpha_s
\mathbf{y}$ 加上尺度为 $\sigma_s$ 的噪声。因此，替换式修复
:cite:`song2021score,Lugmayr.Danelljan.Romero.ea.2022` 照常执行每个采样步，
然后用新水平上 $\mathbf{y}$ 的一份
新加噪副本覆盖已知像素，

$$\mathbf{x}_s \leftarrow \mathbf{m} \odot \big(\alpha_s \mathbf{y} + \sigma_s \boldsymbol\xi\big) + (\mathbf{1} - \mathbf{m}) \odot \mathbf{x}_s.$$

替换是一种近似。每一步都像已知像素不受约束那样
移动所有像素，然后用完全不知道该步把它们带到哪里
的噪声覆盖已知像素。未知像素只能通过网络下一次
查看带噪图像来了解已知像素，因此采样器并非严格
按给定已知像素的条件分布抽取它们。
`inpaint` 一次运行采样器一步，以便腾出空间
进行覆盖。

```{.python .input #samplers-inpainting-and-posterior-sampling-1}
%%tab pytorch
@torch.no_grad()
def inpaint(pred, known, mask, path, steps):
    """DDIM from noise that resets the known pixels (mask 1) at each level."""
    a, s = path.grid(steps)
    x = torch.randn_like(known)
    for i in range(steps):
        x0, eps = pred(x, a[i], s[i])
        x = a[i + 1] * x0 + s[i + 1] * eps            # one DDIM step, eta = 0
        noised = a[i + 1] * known + s[i + 1] * torch.randn_like(x)
        x = mask * noised + (1 - mask) * x            # keep the known pixels
    return x
```

```{.python .input #samplers-inpainting-and-posterior-sampling-1}
%%tab jax
def inpaint(pred, known, mask, path, steps, key):
    """DDIM from noise that resets the known pixels (mask 1) at each level."""
    a, s = path.grid(steps)
    def step(x, inputs):
        a_t, s_t, a_s, s_s, key = inputs
        x0, eps = pred(x, a_t, s_t)
        x = a_s * x0 + s_s * eps                     # one DDIM step, eta = 0
        noised = a_s * known + s_s * jax.random.normal(key, x.shape)
        return mask * noised + (1 - mask) * x, None   # keep the known pixels
    keys = jax.random.split(key, steps + 1)
    x = jax.random.normal(keys[0], known.shape)
    return jax.lax.scan(step, x, (a[:-1], s[:-1], a[1:], s[1:], keys[1:]))[0]
```

我们保留八张测试图像的上半部分，在各自标签下
从不同的噪声出发，为每张请求三种补全。
各行依次显示已知半幅、三种补全和原图。

```{.python .input #samplers-inpainting-and-posterior-sampling-2}
%%tab pytorch
mask = torch.zeros(1, 1, 28, 28, device=X.device)
mask[..., :14, :] = 1                                # the upper half is known
pred = d2l.make_pred(d2l.conditional(ema, y_test[:8].repeat(3)), lin,
                     'velocity')
torch.manual_seed(3)
fills = inpaint(pred, X_test[:8].repeat(3, 1, 1, 1), mask, lin, 50)
d2l.show_gray(torch.cat([X_test[:8] * mask, fills, X_test[:8]]), 5, 8);
```

```{.python .input #samplers-inpainting-and-posterior-sampling-2}
%%tab jax
mask = jnp.zeros((1, 28, 28, 1)).at[:, :14].set(1)  # the upper half is known
pred = d2l.make_pred(d2l.conditional(ema, jnp.tile(y_test[:8], 3)), lin,
                     'velocity')
fills = inpaint(pred, jnp.tile(X_test[:8], (3, 1, 1, 1)), mask, lin, 50,
                jax.random.key(3))
d2l.show_gray(jnp.concatenate([X_test[:8] * mask, fills, X_test[:8]]), 5, 8);
```

大多数补全都把已知半幅延续成符合其类别的合理衣物，
同一张图像的三种补全也各不相同。近似在接缝处显露：
在若干补全中（衬衫最为明显），下半部分的纹理或色调
与上半部分不同（练习
:exref:`ex_samplers-repaint` 对此做了测量与修复）。

本节每个采样器积分的都是同一个训练好的场，
区别只在于怎么积分。场本身我们一直不加怀疑地接受：
它来自对我们所选目标的非加权平方误差。下一节追问
为何这个损失是合适的，以及目标、路径和权重的
选择会带来什么改变。

## 小结

由于训练只依赖每个时刻 $t$ 上 $\mathbf{x}_t$ 的边缘分布，单个训练好的网络就能支撑由随机性强度 $\eta \ge 0$ 参数化的整个 DDIM 采样器族。在 $\eta = 0$ 时，DDIM 是确定性的，并在重缩放坐标 $(\bar{\mathbf{x}}, \bar\sigma) = (\mathbf{x}/\alpha_t, \sigma_t/\alpha_t)$ 下与概率流 ODE $d\bar{\mathbf{x}}/d\bar\sigma = \hat{\boldsymbol\epsilon}$ 上的 Euler 法一致。在我们的 Fashion-MNIST 模型上，在小到中等预算下，确定性 ODE 求解器始终优于随机采样器（$\eta = 1$ 和祖先链）：线性网格上的 Heun 二阶法约用 20 次求值就到达模型的 FD 平台，而二阶 Adams–Bashforth 多步求解器每步一次求值，约 50 次即到达引导下的平台。反向运行确定性 ODE（`ddim_invert`）可把任意图像映射为潜噪声代码，从而无需重新训练便支持球面潜变量插值、部分加噪图像编辑和替换式图像修复。

## 练习

1. **前向步与马尔可夫成员。** ● 给定 $\mathbf{x}_0$，抽取
   $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$，以及
   使用同一个 $\boldsymbol\epsilon$、由 :eqref:`eq_diffusion-ddim-family` 给出的
   $\mathbf{x}_s$。
    1. 通过对联合高斯分布取条件，计算给定 $\mathbf{x}_s$ 和
       $\mathbf{x}_0$ 时 $\mathbf{x}_t$ 的均值与协方差。
    1. 证明除非 $\tilde\sigma$ 取 $\eta = 1$ 时的值，否则均值依赖
       于 $\mathbf{x}_0$；并证明此时条件分布就是
       :numref:`sec_diffusion-gaussian-paths` 中加噪链的前向步
       $\mathbf{x}_t = (\alpha_t / \alpha_s) \mathbf{x}_s +
       \sqrt{\sigma_t^2 - (\alpha_t / \alpha_s)^2 \sigma_s^2}\,
       \boldsymbol\nu$，从而得出该链是该族中唯一前向过程
       为马尔可夫的成员。
    1. 证明若每一步都取 $\tilde\sigma = 0$，前向过程为
       $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t
       \boldsymbol\epsilon$，且所有时刻共享同一个 $\boldsymbol\epsilon$。
       为什么回归无法区分这些前向过程？
   :exlabel:`ex_samplers-forward-step`
1. **高斯数据。** 设数据是一维的，服从
   分布 $\mathcal{N}(0, v)$。
    1. 在坐标 $(\bar x, \bar\sigma)$ 下，证明精确噪声估计为
       $\hat\epsilon = \bar\sigma \bar x / (v + \bar\sigma^2)$；
       从 $\bar\sigma$ 到 $\bar\sigma'$ 的一个确定性步长
       把 $\bar x$ 乘以 $(v + \bar\sigma \bar\sigma') / (v +
       \bar\sigma^2)$，而精确流把它乘以 $\sqrt{(v +
       \bar\sigma'^2) / (v + \bar\sigma^2)}$。
    1. 证明该步长的因子从不超过精确因子，
       且仅当 $\bar\sigma' = \bar\sigma$ 时相等。这对任意网格上
       高斯数据确定性样本的方差意味着什么？
    1. 取族 :eqref:`eq_diffusion-ddim-step` 中满足 $0 \leq \eta \leq 1$
       的任一成员及精确估计。把从 $x_t \sim \mathcal{N}(0, \alpha_t^2 v +
       \sigma_t^2)$ 出发一步后的 $x_s$ 的方差写成
       $c = \sqrt{\sigma_s^2 - \tilde\sigma^2}$ 的函数，
       并用 Cauchy--Schwarz 不等式证明它始终低于精确的
       $\alpha_s^2 v + \sigma_s^2$，且随 $\eta$ 增大而下降。
       这解释了本节打印的哪个散布度？
    1. 取 $v = 0.25$，即 `mix` 某个模态单个坐标的方差。
       在步数为 200、50、20、10、5 的方差保持网格上，
       计算从 $x_1 \sim \mathcal{N}(0, 1)$ 出发的确定性样本的
       标准差 $s$。比较 $2s^2$（每个坐标具有该标准差的
       二维点云的散布度）与数据的 $0.5$
       以及本节打印的散布度。高斯模态预测的
       是混合分布的收缩、更多收缩，
       还是更少收缩？
   :exlabel:`ex_samplers-gaussian-data`
1. [拓展] **对数 SNR 中的二阶采样器。** ●● DPM-Solver-2
   :cite:`Lu.Zhou.Bao.ea.2022` 用两次求值完成从 $\bar\sigma$ 到
   $\bar\sigma'$ 的一步，第二次在按 $\log \bar\sigma$ 计的中点
   $\bar\sigma_m = \sqrt{\bar\sigma \bar\sigma'}$ 处：
   $\bar{\mathbf{x}}_m = \bar{\mathbf{x}} + (\bar\sigma_m - \bar\sigma)\,
   \hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}, \bar\sigma)$，以及
   $\bar{\mathbf{x}}' = \bar{\mathbf{x}} + (\bar\sigma' - \bar\sigma)\,
   \hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}_m, \bar\sigma_m)$。
    1. 令 $h = \log(\bar\sigma / \bar\sigma')$。把 $\bar{\mathbf{x}}$ 在此步
       中的精确变化写成 $\hat{\boldsymbol\epsilon}$ 沿轨迹的积分，
       并证明该更新的局部误差为 $O(\bar\sigma h^3)$，
       而 Euler 步的为 $O(\bar\sigma h^2)$。假设
       $\hat{\boldsymbol\epsilon}$ 沿轨迹是 $\log \bar\sigma$ 的光滑函数，
       且对 $\mathbf{x} = \bar{\mathbf{x}} / \sqrt{1 + \bar\sigma^2}$
       满足 Lipschitz 条件，因此在大 $\bar\sigma$ 下对
       $\bar{\mathbf{x}}$ 的 Lipschitz 常数阶为
       $1/\bar\sigma$。
    1. 用接口 `pred(x, alpha, sigma)` 实现该更新，
       取 $\alpha = 1 / \sqrt{1 + \bar\sigma^2}$、$\sigma = \bar\sigma
       \alpha$，并用 Euler 法走最后一步到 $\bar\sigma = 0$。
       在约 11、21、51 次求值下，与 `ode_sample`、`heun_sample` 和
       `multistep_sample` 比较：在混合分布上用 `pred_exact`，
       按到千步参考的距离比较；
       在图像上则按 FD 比较。
    1. 改用 80 到 0.002 之间在 $\log \bar\sigma$ 上等间距的水平重做。
       每个预算下哪种方法与网格的组合最好？
   :exlabel:`ex_samplers-dpm-solver`
1. **最优逆向方差。** ● 从 $t$ 到 $s$ 的随机步移到后验均值
   $\alpha_s \hat{\mathbf{x}}_0 + \sigma_s \kappa
   \hat{\boldsymbol\epsilon}$，并加入每坐标方差为 $v$ 的高斯噪声。
   :citet:`ho2020denoising` 试过前向步方差和后验方差；
   :citet:`Bao.Li.Zhu.ea.2022` 找到了任意数据下的最佳 $v$。
   假设估计精确，令 $\bar e_t =
   \mathbb{E}\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}\|^2 / d$，
   表示 $d$ 维下时刻 $t$ 的精确噪声估计
   的每坐标误差。
    1. :numref:`sec_diffusion-integration` 中练习
       :exref:`ex_gaussian-paths-gaussian-reversal`a 表明，
       真实的逆转移 $q(\mathbf{x}_s \mid \mathbf{x}_t)$ 的协方差为
       $\tau^2 \mathbf{I} + c^2 \textrm{Cov}(\mathbf{x}_0 \mid \mathbf{x}_t)$，
       其中 $c$ 是 $q(\mathbf{x}_s \mid \mathbf{x}_t, \mathbf{x}_0)$ 均值中
       $\mathbf{x}_0$ 的系数。把该均值写成
       $\alpha_s \mathbf{x}_0 + \sigma_s \kappa \boldsymbol\epsilon$，其中
       $\boldsymbol\epsilon = (\mathbf{x}_t - \alpha_t
       \mathbf{x}_0)/\sigma_t$，由此得出 $\tau^2 = \tilde\sigma^2$，
       即后验方差，且 $c = k = \alpha_s - \sigma_s \kappa\,
       \alpha_t / \sigma_t$。真实逆转移
       的均值是什么？
    1. 证明使 $q(\mathbf{x}_s \mid \mathbf{x}_t)$ 与高斯步之间的
       期望 KL 散度最小的 $v$ 为
       $v^\star = \tilde\sigma^2 + k^2 \bar\sigma_t^2 \bar e_t$，且
       $\bar e_t = 1 - \sigma_t^2\, \mathbb{E}\|\nabla \log
       p_t(\mathbf{x}_t)\|^2 / d$，因此 $v^\star$ 仅由得分
       即可确定。
    1. 证明当数据只有一个点时 $v^\star$ 就是后验方差，
       当数据在方差保持路径上服从标准高斯分布时
       就是前向步方差。
    1. （选做，代码。）在 50 步方差保持网格上用 `pred_exact`
       在混合分布上估计 $\bar e_t$，并比较随机步 20,000 个
       样本在三种方差下的
       散布度。
   :exlabel:`ex_samplers-optimal-variance`
1. [代码] **带协调的修复。** ● `inpaint` 的补全结果
   可能沿边界与已知半幅不一致。
    1. 测量接缝：补全结果第 13 行与第 14 行之间的
       平均绝对差，并与真实测试图像的同一量比较。
    1. RePaint :cite:`Lugmayr.Danelljan.Romero.ea.2022` 让两半交换信息：
       在从 $t$ 到 $s$ 的每一步后，用前向步把结果重新加噪回 $t$，
       并在每个水平上重复该步 $r$ 次。在 50 个水平上取
       $r \in \{1, 5, 10\}$ 实现它，并再次测量接缝。
       每次重复的代价是什么？
    1. 对每个 $r$，为一张测试图像抽取五种补全。
       它们有多大的差异？
   :exlabel:`ex_samplers-repaint`
1. [代码] **向另一个类别编辑。** 使用本节的类条件模型，
   并用
   `d2l.make_pred(d2l.cfg(ema, c, gamma), lin, 'velocity')` 引导，其中 `c`
   为每张图像保存一个标签。
    1. 把 100 张裤子的测试图像加噪到 $t_0 \in \{0.3, 0.5, 0.7, 0.9\}$，
       在 $\gamma = 1$ 和 $\gamma = 2$ 下，用 25 步 DDIM 朝连衣裙标签
       积分回去。报告被 `cnn` 判为连衣裙的
       输出比例，以及到输入的逐像素平方距离，
       与编辑代码单元中一样。
    1. 从纯噪声出发，在 $t = 1$ 到 $t^*$ 之间用裤子的标签和
       $\gamma = 1$ 采样，再用连衣裙的标签和 (a) 中的两个尺度
       走到 $t = 0$（`ddim_sample` 接受 `t_start` 和 `t_end`），
       其中 $t^* \in \{0.3, 0.5, 0.7, 0.9\}$。画出被判为连衣裙的
       比例随 $t^*$ 的变化，紧挨着 (a) 中随 $t_0$ 变化的曲线，
       并把两者与练习
       :exref:`ex_gaussian-paths-commitment-time` 在混合分布上的
       投入时刻（:numref:`sec_diffusion-integration`）比较。
    1. 证明当网络精确时，在相同 $\gamma$ 和 $t_0 = t^*$ 下
       两个实验产生的输出分布相同。
       曲线之间还剩下哪些差异，它们来自
       哪里？

    *本部分 (a) 改编自 Berkeley CS180/280A，
    [Project 5A](https://cal-cs180.github.io/fa25/hw/proj5/parta.html)
    （2025 年秋季），第 1.7.3 节。*
   :exlabel:`ex_samplers-class-edit`

[Discussions](https://d2l.discourse.group/t/36890)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §17.5]{.kicker}

快速扩散采样器、反演与编辑<br>**DDIM 族（η） · Heun 与多步 ODE 求解器 · 步长网格布置 · ODE 反演与球面插值 · 部分加噪编辑 · 图像修复**
:::
:::

::: {.slide title="为何一个训练好的网络支持多种采样器"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **训练只依赖单时刻的边缘分布 $p_t(\mathbf{x}_t)$：** 回归损失从不依赖两个噪声水平 $s < t$ 之间的联合转移 $q(\mathbf{x}_s, \mathbf{x}_t \mid \mathbf{x}_0)$。
- **非马尔可夫逆过程族（Song、Meng 与 Ermon，2020）：** 任何从 $t \to s$ 且保持边缘分布 $\mathcal{N}(\alpha_s\mathbf{x}_0, \sigma_s^2\mathbf{I})$ 的转移，都与训练好的预测器 $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$ 相容。
- **快速采样的三个杠杆：** 随机性 $\eta$、高阶 ODE 求解器（Heun / 多步）以及步长网格布置（$\bar\sigma_i$）。
:::

::: {.col .fig .big}
@fig:ch17-diff-one-net-many-samplers
:::
:::
:::

::: {.slide title="DDIM 族：分配噪声预算"}
[保持边缘分布的逆步]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{x}_s = \alpha_s \hat{\mathbf{x}}_0 + \sqrt{\sigma_s^2 - \tilde\sigma^2}\,\hat{\boldsymbol\epsilon} + \tilde\sigma\,\boldsymbol\xi, \qquad \tilde\sigma = \eta\,\sigma_s\sqrt{1 - \kappa^2}$$

- **对任意 $\tilde\sigma \in [0, \sigma_s]$ 都保持边缘分布：** 给定 $\mathbf{x}_0$ 时，相互正交的保留噪声项与新噪声项的方差之和为 $(\sigma_s^2 - \tilde\sigma^2) + \tilde\sigma^2 = \sigma_s^2$。
- **DDIM 随机性参数 $\eta \ge 0$：** 利用 $\kappa = \bar\sigma_s/\bar\sigma_t < 1$，相对于前向-后验标准差来缩放 $\tilde\sigma$。
:::

::: {.col .fig}
@fig:ch17-diff-ddim-noise-split
:::
:::
:::

::: {.slide title="比较 DDIM（η = 0、1）与祖先链"}
[确定性 ODE 与随机链]{.kicker}

取 $\eta = 0$、$\eta = 1$，或使用 Ho 等人的祖先方差，会从完全相同的网络预测 $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$ 出发定义出三个不同的逆过程：

::: {.cols .vc}
::: {.col}
- **$\eta = 0$（确定性 DDIM = Euler ODE）：** $\tilde\sigma = 0$，故 $\mathbf{x}_s = \alpha_s\hat{\mathbf{x}}_0 + \sigma_s\hat{\boldsymbol\epsilon}$，即 $\bar{\mathbf{x}}_s = \bar{\mathbf{x}}_t + (\bar\sigma_s - \bar\sigma_t)\hat{\boldsymbol\epsilon}$——正是 $d\bar{\mathbf{x}}/d\bar\sigma = \hat{\boldsymbol\epsilon}$ 的一步精确 Euler 更新。
- **$\eta = 1$（后验方差 DDIM）：** $\tilde\sigma^2 = \sigma_s^2(1 - \kappa^2)$ 是 $q(\mathbf{x}_s \mid \mathbf{x}_t, \mathbf{x}_0)$ 的精确条件方差（当数据只有一个点时精确）。
- **祖先链：** 使用更大的前向步方差 $\sigma_t^2(1 - \kappa^2) = (\sigma_t^2/\sigma_s^2)\tilde\sigma_{\eta=1}^2$（在 VP 上对 $\mathcal{N}(\mathbf{0}, \mathbf{I})$ 数据精确）。
:::

::: {.col .fig}
![](../img/mdl-diffusion-two-samplers.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="二维混合分布上的一阶步长误差" layout="tight"}
[跨步数预算的精确预测器]{.kicker}

::: {.cols .vc}
::: {.col}
用精确混合预测器 `pred_exact` 从 $20{,}000$ 个起点出发，在 $N \in \{5, 10, 20, 50, 200, 1000\}$ 步上运行 DDIM（$\eta = 0, 1$）与祖先链，可以分离出纯粹的离散误差：

- **$O(1/N)$ 一阶收敛：** $\eta = 0$ 样本到千步轨迹的平均 $L_2$ 距离随 $N$ 翻倍而减半（$5$ 步时 $0.40$ $\to$ $10$ 步时 $0.21$ $\to$ $50$ 步时 $0.04$）。
- **粗步长下系统性的模态收缩：** 在 $N = 10$ 步时，确定性 DDIM（$\eta = 0$）把模态内散布度收缩到 **$0.38$**（真实数据为 $0.48$），因为在一个大步内保持 $\hat{\boldsymbol\epsilon}$ 不变会去除过多噪声。
:::

::: {.col .fig}
@!samplers-skipping-steps-on-the-running-example[out=2]
:::
:::
:::

::: {.slide title="二维混合分布上的一阶步长误差（续）" layout="tight"}
[跨步数预算的精确预测器]{.kicker}

@!samplers-skipping-steps-on-the-running-example[out=1]

- **为何 $\eta = 1$ 收缩得更厉害（$0.32$）：** 用正交的新噪声 $\boldsymbol\xi$ 取代相关的保留噪声 $\hat{\boldsymbol\epsilon}$，消除了与 $\hat{\mathbf{x}}_0$ 之间的正交叉项；而祖先链则把散布度过度放大到 **$0.52$**。
:::

::: {.slide title="二阶积分：Heun 的预测-校正"}
[把离散误差从 O(h) 降到 O(h²)]{.kicker}

::: {.cols .vc}
::: {.col}
$$\bar{\mathbf{x}}' = \bar{\mathbf{x}}_t + (\bar\sigma_s - \bar\sigma_t)\,\hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}_t, \bar\sigma_t), \qquad \bar{\mathbf{x}}_s = \bar{\mathbf{x}}_t + (\bar\sigma_s - \bar\sigma_t)\,\frac{\hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}_t, \bar\sigma_t) + \hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}', \bar\sigma_s)}{2}$$

- **梯形斜率平均：** 先走一步 Euler 试探到 $\bar{\mathbf{x}}'$，再平均起点与终点的斜率（每步 $2$ 次 NFE），把局部误差从 $O(\Delta^2)$ 降到 $O(\Delta^3)$。
- **在 $\mathcal{N}(\mathbf{0}, \mathbf{I})$ 上的定量检验（$\bar\sigma: 1 \to 0.5$）：** 精确因子为 $0.7906$；Euler 给出 $0.7500$（误差 $-0.0406$），Heun 给出 $0.8000$（误差 $+0.0094$，小了 $4.3\times$）。
:::

::: {.col .fig}
@fig:ch17-diff-heun-2nd-order
:::
:::
:::

::: {.slide title="指数积分器与多步求解器"}
[每步一次求值的二阶精度]{.kicker}

::: {.cols .vc}
::: {.col}
$$\bar{\mathbf{x}}_s = \bar{\mathbf{x}}_t + \Delta\!\left(\hat{\boldsymbol\epsilon}_t + \frac{\Delta}{2\Delta'}\big(\hat{\boldsymbol\epsilon}_t - \hat{\boldsymbol\epsilon}'\big)\right)$$

- **指数积分器坐标（$\bar{\mathbf{x}} = \mathbf{x}/\alpha_t$）：** 解析地积分线性漂移，留下完全由神经网络驱动的 $d\bar{\mathbf{x}}/d\bar\sigma = \hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}, \bar\sigma)$。
- **二阶 Adams–Bashforth（`multistep_sample` / DPM-Solver++）：** 复用上一步 $\Delta'$ 缓存的斜率 $\hat{\boldsymbol\epsilon}'$，线性外推到中点，**每步只需 1 次 NFE**。
:::

::: {.col .fig}
@fig:ch17-diff-multistep-ab2
:::
:::
:::

::: {.slide title="步长网格布置：线性、VP 与 EDM 网格"}
[求解器应把求值花在哪里？]{.kicker}

Karras 等人（2022）把**采样步长网格** $\{\bar\sigma_0, \ldots, \bar\sigma_N\}$ 与训练调度解耦，提出按 $\bar\sigma^{1/\rho}$ 等间距的多项式 **EDM 网格**（$\bar\sigma_{\max} = 80, \bar\sigma_{\min} = 0.002, \rho = 7$）：

$$\bar\sigma_i = \Big(\bar\sigma_{\max}^{1/\rho} + \frac{i}{N - 1}\big(\bar\sigma_{\min}^{1/\rho} - \bar\sigma_{\max}^{1/\rho}\big)\Big)^\rho, \qquad i = 0, \ldots, N - 1, \quad \bar\sigma_N = 0$$

@!samplers-second-order-and-the-step-grid

- **$\bar\sigma = \sigma/\alpha$ 分配上的对比：** 在 10 步预算下，VP 和 EDM 网格把 $4$ 步花在极高噪声处（$\bar\sigma > 4$，此时图像几乎是纯高斯噪声、轨迹近乎笔直），而线性网格一步跳过 $\infty \to 9 \to 4$，并把 **$10$ 步中的 $7$ 步放在关键的结构形成带 $\bar\sigma \in [0.11, 4.0]$ 内**。
:::

::: {.slide title="衣物图像上的确定性与随机采样器"}
[跨步数的实证基准]{.kicker}

在我们训练好的类条件 Fashion-MNIST U-Net 上，用三组配对的噪声抽样评估 1,000 样本的 FD（均值 $\pm$ 半极差；真实图像之间的基线约为 $0.9$，半极差为 $0.15$–$0.2$）：

@!samplers-quality-against-evaluations-on-images-3

- **确定性 DDIM（$\eta = 0$）在 $\le 200$ 步的每个预算下都占优：** 在 $10$–$200$ 步内，其 FD 比 $\eta = 1$ 低三分之一到近一半；在 $50$ 步时（$\approx 1.7$–$1.8$）已接近 $1{,}000$ 步的平台（$\approx 1.3$）。
- **祖先链为何在 $\le 100$ 步时失败：** 它的前向步方差 $\sigma_t^2(1 - \kappa^2)$ 在粗网格上向图像注入了过多的噪声，$50$ 步时得分为 $\mathrm{FD} \approx 8$–$11$（比约 $5.4$ 的十步 DDIM 还差），直到 $1{,}000$ 步才与 $\eta = 0$ 打平。
:::

::: {.slide title="相同求值量下的求解器阶数与步长网格"}
[Euler、Heun 与多步求解器的基准比较]{.kicker}

在相同的**网络函数求值次数（NFE）**下，于三个网格上比较 Euler、Heun（每步 $2$ 次 NFE）和二阶 Adams–Bashforth 多步法（每步 $1$ 次 NFE），可以看出网格布置与求解器阶数之间有很强的相互作用：

@!samplers-quality-against-evaluations-on-images-6
:::

::: {.slide title="FD 收敛与网络函数求值次数"}
[到达模型的渐近平台]{.kicker}

在双对数坐标上把 FD 对总网络求值次数作图，可以看出每个求解器多快触及模型渐近的质量上限（$\mathrm{FD} \approx 1.15$–$1.30$）：

::: {.cols .vc}
::: {.col}
- **二阶 Heun 只需 20 次求值：** 在线性网格上，Heun 仅用 $20$ 次求值（$11$ 步）就达到 $\mathrm{FD} \approx 1.2$–$1.3$，以 **$1/50\text{th}$ 的计算量**追平 $1{,}000$ 步祖先链。
- **多步法需 50 次求值，Euler 需 50 到 100 次：** 在线性网格上，多步求解器到 $50$ 次求值时达到 $\approx 1.2$–$1.3$；Euler 此时仍为 $\approx 1.4$–$1.5$。
- **EDM 网格为何在这里的 $10$–$20$ 次 NFE 下落后：** 把 $40\%$ 的步花在 $\bar\sigma > 4$ 处，使 $28 \times 28$ 衣物形成的中段区域得不到足够的步数。
:::

::: {.col .fig}
@!samplers-quality-against-evaluations-on-images-4
:::
:::
:::

::: {.slide title="引导下的轨迹误差与 FD（γ = 1、2）"}
[以 200 次求值的参考解比较求解器]{.kicker}

更低的 FD 是否总是意味着更小的逐图 ODE 积分误差？我们在 $\gamma = 1$（无引导条件场）和 $\gamma = 2$（CFG）下，同时测量到 200 次 NFE 的 Heun 参考解的逐像素 RMS 距离与 FD：

@!samplers-quality-against-evaluations-on-images-7

- **分布层面的 FD 与逐点轨迹精度：** 在 $10$ 次 NFE（$\gamma = 1$）下，Heun 的逐点 RMS 误差比 Euler *更大*（$0.12$–$0.13$ 对约 $0.1$），但 **FD 只有其一半**（约 $1.6$ 对约 $3.2$）：Euler 把图像模糊向均值，而 Heun 画出清晰的衣物，只是略微越过了精确轨迹。
- **在引导下（$\gamma = 2$），多步法胜出：** 外推 $(1-\gamma)\mathbf{u}_\varnothing + \gamma\mathbf{u}_c$ 使 ODE 变得更刚性；二阶多步法同时取得最低的 RMS 轨迹误差，并在 $50$ 次求值时到达 $\gamma = 2$ 的 FD 平台。
:::

::: {.slide title="从共享噪声可视化采样器伪影"}
[确定性收敛与祖先链的噪点]{.kicker}

用完全相同的初始噪声 $\mathbf{z}$ 和类别标签，在四种采样器下各生成八件衣物，定量表格中的差异便一目了然：

::: {.cols .vc}
::: {.col}
- **第 1 行（祖先链，50 步）：** 过多的前向步方差在背景和布料上留下明显的椒盐噪点。
- **第 2 行（DDIM，10 步）：** 抹平了细小的印花和衣领边缘。
- **第 3、4 行（DDIM 50 步 对 Heun 20 次 NFE）：** 在姿态、明暗和清晰细节上逐列吻合，证实两者都收敛到同一个确定性 ODE 映射。
:::

::: {.col .fig}
@!samplers-quality-against-evaluations-on-images-5
:::
:::
:::

::: {.slide title="选择采样器的实用流程"}
[如何为新模型调节采样]{.kicker}

由于最佳步数取决于图像分辨率、训练调度和引导尺度 $\gamma$，部署新模型时应采用成对的倍增流程：

1. **固定成对的噪声种子与校准好的指标：** 抽取固定的验证噪声张量 $\mathbf{Z}$（$n \ge 1{,}000$），在同样的 $n$ 下按真实图像之间的参考基线测量 FD。
2. **从模型原生训练网格上的确定性求解器开始：** 在训练路径的网格上，对 $\gamma = 1$ 使用二阶 Heun，对引导生成 $\gamma > 1$ 使用二阶多步法 / DPM-Solver++(2M)。
3. **把 NFE 翻倍，直到 FD 的变化小于多次运行间的波动：** 当求值次数翻倍（$10 \to 20 \to 50 \to 100$）引起的 FD 变化小于多种子范围时，求解器的离散误差便可忽略——与真实基线之间剩下的差距来自模型容量或训练误差。
:::

::: {.slide title="确定性 ODE 反演：图像到潜代码"}
[正向运行概率流 ODE]{.kicker}

由于概率流 ODE 是确定且可逆的，把 Euler 步从 $t = 0$ 向上运行到 $1$（`ddim_invert`）即可把任意真实图像 $\mathbf{x}_0$ 编码为潜噪声代码 $\mathbf{z} = \mathbf{x}_1$：

$$\bar{\mathbf{x}}_{t'} = \bar{\mathbf{x}}_t + (\bar\sigma_{t'} - \bar\sigma_t)\,\hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}_t, \bar\sigma_t), \qquad t' > t$$

@!samplers-the-latent-code-1
:::

::: {.slide title="分析往返反演误差与代码范数"}
[为何反演代码比 N(0, I) 更窄]{.kicker}

::: {.cols .vc}
::: {.col}
- **局部斜率不匹配：** 正向 Euler（$t \to t'$）在低端 $t$ 处求 $\hat{\boldsymbol\epsilon}$，而反向 Euler（$t' \to t$）在高端 $t'$ 处求 $\hat{\boldsymbol\epsilon}$。
- **是离散误差，而非场的粗糙性：** 随着步数从 $10 \to 50 \to 200$ 增加，我们的 U-Net 与精确的二维参照上的往返 MSE 都下降超过 $100\times$（$\approx 0.035 \to \approx 0.003 \to 0.0002$）。
- **代码范数收缩（`std` $\approx 0.7$–$0.85 < 1$）：** 正向 Euler 在弯曲路径上放大方差不足。
:::

::: {.col .fig .big}
@fig:ch17-diff-roundtrip-inversion
:::
:::
:::

::: {.slide title="潜空间中的球面插值（Slerp）"}
[在两幅真实图像之间穿行]{.kicker}

为什么不能在两个反演出的噪声代码 $\mathbf{z}_0, \mathbf{z}_1 \in \mathbb{R}^{784}$ 之间做线性插值（$(1 - u)\mathbf{z}_0 + u\mathbf{z}_1$）？

- **高维下的范数坍缩风险：** $d = 784$ 维中两个独立的高斯向量近乎正交（$\omega \approx \pi/2$），范数约为 $r \approx \sqrt{d}$。它们的线性中点 $\frac{1}{2}(\mathbf{z}_0 + \mathbf{z}_1)$ 的范数为 $r / \sqrt{2} \approx 0.71\,r$，完全落在去噪器受训的 $\mathcal{N}(\mathbf{0}, \mathbf{I})$ 壳层之外。
- **球面线性插值（Slerp）：** 沿连接 $\mathbf{z}_0$ 与 $\mathbf{z}_1$、半径恒为 $r$ 的大圆旋转，其中夹角满足 $\cos\omega = \frac{\mathbf{z}_0^\top \mathbf{z}_1}{\|\mathbf{z}_0\|\|\mathbf{z}_1\|}$：
  $$\mathbf{z}_u = \frac{\sin\big((1 - u)\omega\big)\,\mathbf{z}_0 + \sin(u\omega)\,\mathbf{z}_1}{\sin\omega}, \qquad u \in [0, 1]$$

@!samplers-the-latent-code-2
:::

::: {.slide title="通过部分加噪编辑（SDEdit）" layout="tight"}
[以输入忠实度换样本真实性]{.kicker}

::: {.cols .vc}
::: {.col}
给定一个粗糙的用户草图或模糊拼贴 $\mathbf{y}$（这里是 10 张模糊的类均值轮廓，$\mathrm{FD} \approx 87$），**SDEdit**（Meng 等，2022）把 $\mathbf{y}$ 破坏到中间时刻 $t_0 \in (0, 1]$，再从 $t_0$ 反向积分到 $0$：

$$\mathbf{x}_{t_0} = \alpha_{t_0}\mathbf{y} + \sigma_{t_0}\boldsymbol\epsilon \implies \hat{\mathbf{x}}_0$$

- **较小的 $t_0 = 0.3$（忠实度高，真实性差）：** 与输入的逐像素 MSE 很小（$\approx 0.02$），但噪声太弱，无法抹去不自然的模糊（$\mathrm{FD} \approx 30$）。
- **最佳点 $t_0 = 0.7$：** 噪声抹去高频模糊，而 $\alpha_{0.7} = 0.3$ 保留了粗粒度姿态与轮廓，从而合成出清晰的纹理（$\mathrm{FD} \approx 4$）。
- **完全加噪 $t_0 = 1.0$：** 彻底遗忘 $\mathbf{y}$（$\mathrm{FD}$ 低于 $2$）。
:::

::: {.col .fig}
@!samplers-editing-by-partial-noising[out=2]
:::
:::
:::

::: {.slide title="通过部分加噪编辑（SDEdit）（续）"}
[以输入忠实度换样本真实性]{.kicker}

随着 $t_0$ 增大，到输入 $\mathbf{y}$ 的距离上升，而 FD 下降：

@!samplers-editing-by-partial-noising[out=1]
:::

::: {.slide title="零样本替换式图像修复"}
[以部分像素观测为条件]{.kicker}

给定二值掩码 $\mathbf{m} \in \{0, 1\}^{28 \times 28}$ 上的已知像素 $\mathbf{y}$（这里是图像的上半部分），**替换式修复**（Song 等，2021）照常运行 DDIM 步，并在每个水平 $s$ 上用 $\mathbf{y}$ 的一份新加噪副本覆盖被掩码的区域：

::: {.cols .vc}
::: {.col}
$$\mathbf{x}_s \leftarrow \mathbf{m} \odot \big(\alpha_s\mathbf{y} + \sigma_s\boldsymbol\xi\big) + (\mathbf{1} - \mathbf{m}) \odot \mathbf{x}_s$$

- **无需任何重新训练：** 不同的初始噪声抽样会产生各异的下半部分补全。
- **边界接缝的局限：** 由于未掩码的步与覆盖分开进行，第 14 行的接缝处可能出现纹理不匹配（可用 RePaint 的往返重采样步补救；Lugmayr 等，2022）。
:::

::: {.col .fig}
@!samplers-inpainting-and-posterior-sampling-2
:::
:::
:::

::: {.slide title="概念检查：DDIM、Heun 与球面插值几何"}
[检查你的理解]{.kicker}

检验你对快速扩散求解器与确定性反演的理解：

1. **$\eta = 1$ 时的噪声替换比例：** 在十步 VP 网格上，第一步从 $\bar\sigma_t = 152$ 降到 $\bar\sigma_s = 59$。由于 $\mathrm{SNR} = 1/\bar\sigma^2$，当 $\eta = 1$ 时，水平 $s$ 的噪声方差有多大比例 $f = 1 - \mathrm{SNR}_t/\mathrm{SNR}_s$ 被新噪声 $\boldsymbol\xi$ 替换？
2. **祖先采样为何在 50 步时产生噪点：** 为什么 50 步祖先链会产生颗粒感的图像（$\mathrm{FD} \approx 8$–$11$），而 50 步 DDIM（$\eta = 0$）却很清晰（$\mathrm{FD} \approx 1.7$–$1.8$），尽管两者在 $1{,}000$ 步时打平？
3. **DDIM 往返反演何时精确？** 在精确速度参照下，对什么数据分布 `ddim_sample(ddim_invert(x0))` 只需 $1$ 步就精确？为什么两个代码 $\mathbf{z}_0, \mathbf{z}_1$ 之间的线性插值会失败？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. $\kappa^2 = \mathrm{SNR}_t / \mathrm{SNR}_s = (\bar\sigma_s / \bar\sigma_t)^2 = (59 / 152)^2 \approx 0.151$，因此 $f = 1 - \kappa^2 \approx \mathbf{84.9\%}$ 的噪声方差被新噪声替换。
2. 祖先链注入的是前向步方差 $\sigma_t^2(1 - \kappa^2) = (\sigma_t^2/\sigma_s^2)\tilde\sigma_{\eta=1}^2$。在低噪声的 50 步网格上，$\sigma_t^2/\sigma_s^2 \gg 1$，会在衣物形状已基本确定时注入过多噪声；到 $1{,}000$ 步时，$\sigma_t^2/\sigma_s^2 \approx 1$。
3. 当 $\hat{\boldsymbol\epsilon}$ 沿轨迹为常数（单个数据点）时，反演一步即精确。对于两个范数为 $r$ 的正交代码，线性中点 $\frac{1}{2}(\mathbf{z}_0 + \mathbf{z}_1)$ 的范数缩小到 $r/\sqrt{2} \approx 0.71r$，落在单位高斯壳层之外。
:::
:::

::: {.slide title="小结：快速采样器、反演与编辑"}
[关键结论]{.kicker}

| 方法 / 工具 | $(\bar{\mathbf{x}}, \bar\sigma) = (\mathbf{x}/\alpha, \sigma/\alpha)$ 中的更新规则 | 阶数与每步代价 | 关键实证结果与作用 |
| :--- | :--- | :--- | :--- |
| **DDIM（$\eta = 0$）** | $\bar{\mathbf{x}}_s = \bar{\mathbf{x}}_t + (\bar\sigma_s - \bar\sigma_t)\hat{\boldsymbol\epsilon}_t$ | 一阶（$O(h)$），1 次 NFE | 流 ODE 上的精确 Euler；需 $50$–$100$ 次 NFE 才到达平台 |
| **随机 DDIM（$\eta > 0$）** | $\mathbf{x}_s = \alpha_s\hat{\mathbf{x}}_0 + \sqrt{\sigma_s^2 - \tilde\sigma^2}\hat{\boldsymbol\epsilon} + \tilde\sigma\boldsymbol\xi$ | 一阶 SDE，1 次 NFE | $\eta = 1$ 使用后验方差；在 $\le 200$ 步时不如 $\eta = 0$ |
| **Heun 法** | Euler 起始斜率与试探斜率的平均 | 二阶（$O(h^2)$），2 次 NFE | 在线性网格上用 **$20$ 次 NFE** 到达渐近 FD 平台 |
| **多步法（AB2 / DPM++）** | $\bar{\mathbf{x}}_t + \Delta\big(\hat{\boldsymbol\epsilon}_t + \frac{\Delta}{2\Delta'}(\hat{\boldsymbol\epsilon}_t - \hat{\boldsymbol\epsilon}')\big)$ | 二阶（$O(h^2)$），1 次 NFE | 复用前一步的斜率；在 CFG（$\gamma = 2$）下是最好的求解器 |
| **DDIM 反演与球面插值** | 正向 Euler $t: 0 \to 1$；大圆弧 | $O(h)$ 往返误差 | 把真实图像编码为噪声代码 $\mathbf{z}$ 并保持 $\|\mathbf{z}\|$ |
| **SDEdit 与图像修复** | 从 $t_0 \in (0, 1)$ 出发，或覆盖掩码 $\mathbf{m}$ | 零样本（无需重训） | $t_0$ 权衡忠实度与真实性；掩码覆盖填补缺失区域 |
:::
