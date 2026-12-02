# 高斯路径：扩散与流匹配
:label:`sec_diffusion-gaussian-paths`

如 :numref:`sec_diffusion-denoising` 所示，单一的噪声水平 $\sigma$ 无法兼顾混合与锐利的生成：在较小的 $\sigma$ 下，Langevin 链被困在初始模态中；而在较大的 $\sigma$ 下，它们虽能跨越模态混合，却采样自一个严重模糊的密度。补救办法是沿着连续的*高斯路径* $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$，把 $t = 0$ 处的数据分布连接到 $t = 1$ 处的单位高斯分布，并从高噪声一路走到零噪声。

去噪扩散概率模型（DDPM） :cite:`ho2020denoising`、基于得分的模型 :cite:`song2019generative,song2021score` 以及流匹配 :cite:`Lipman.Chen.BenHamu.ea.2022,Liu.Gong.Liu.2022,Albergo.Boffi.VandenEijnden.2023`，都通过最小二乘回归，在 $t \in [0, 1]$ 的各水平上训练同一个以时间为条件的网络。因为每一个常用的训练目标（干净点 $\mathbf{x}_0$、噪声 $\boldsymbol\epsilon$、得分 $\nabla \log p_t(\mathbf{x}_t)$、速度 $\dot\alpha_t \mathbf{x}_0 + \dot\sigma_t \boldsymbol\epsilon$，以及角速度 $\mathbf{v} = \alpha_t \boldsymbol\epsilon - \sigma_t \mathbf{x}_0$）都是 $\mathbf{x}_t$ 与后验均值 $\hat{\mathbf{x}}_0(\mathbf{x}_t) = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$ 的仿射函数，所以在任意一个目标上训练的网络都能确定其余所有目标。本节将定义标准的高斯路径及其共用的对数信噪比（log-SNR）时钟，在精确得分上验证退火 Langevin 采样，推导条件流匹配与目标转换词典，并在三模态混合分布上对照精确损失下界检验我们训练出的网络。

```{.python .input #gaussian-paths-gaussian-paths-diffusion-and-flow-matching}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #gaussian-paths-gaussian-paths-diffusion-and-flow-matching}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #gaussian-paths-gaussian-paths-diffusion-and-flow-matching-1}
%%tab pytorch
torch.set_float32_matmul_precision('high')  # tf32 matmuls on tensor cores
```

## 从数据到噪声的路径

要走过所有噪声水平，就需要把这些水平排成一列，并用时间给每一个打上标签。

### 信号、噪声与对数信噪比

上一节的带噪点 $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma\boldsymbol\epsilon$，一旦让 $\sigma$ 随时间增长，就变成了一条路径。这条路径让数据保持原大小，任由噪声增长直到数据可以忽略。它的方差无界增长，因此得名*方差爆炸*（variance-exploding，VE）路径。在这条路径上，网络看到的输入会随噪声一起变大，于是一组权重既要处理大小为一的输入，也要处理 Song 和 Ermon 的 CIFAR-10 图像模型中五十倍大的输入。因此大多数模型会在噪声增大时缩小数据，使每个输入都保持在单位大小附近。*高斯路径*是 $t \in [0, 1]$ 上的一对函数 $\alpha_t$ 与 $\sigma_t$，它定义了带噪点

$$
\mathbf{x}_t = \alpha_t\, \mathbf{x}_0 + \sigma_t\, \boldsymbol{\epsilon},
\qquad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}),
$$
:eqlabel:`eq_diffusion-gaussian-path`

起点为 $(\alpha_0, \sigma_0) = (1, 0)$。与 VE 路径不同，常用的两条路径终点是纯噪声 $(\alpha_1, \sigma_1) = (0, 1)$，或非常接近它。

DDPM :cite:`ho2020denoising` 的*方差保持*（variance-preserving，VP）路径满足 $\alpha_t^2 + \sigma_t^2 = 1$，因此单位方差的数据始终保持单位方差。线性增长的速率 $\beta(t) = \beta_{\min} + (\beta_{\max} - \beta_{\min})\, t$ 从 $\beta_{\min} = 0.1$ 升到 $\beta_{\max} = 20$，决定了它遗忘数据的速度。在每一瞬间 $dt$，信号损失其方差中 $\beta(t)\, dt$ 的比例，因此存活下来的比例是负的积分速率的指数：

$$
\begin{aligned}
\bar\alpha_t &:= \alpha_t^2 = \exp\Big(-\int_0^t \beta(r)\, dr\Big), \\
\log \bar\alpha_t &= -\big(0.1\, t + 9.95\, t^2\big).
\end{aligned}
$$

数字 $0.1$ 和 $20$ 并非随意选取。它们是 DDPM 第一步与最后一步的方差 $10^{-4}$ 和 $0.02$ 乘以其 $1{,}000$ 步得到的，下一小节会展示这些步如何变成一个速率。在路径末端 $\bar\alpha_1 = e^{-10.05} \approx 4 \cdot 10^{-5}$，已经足够接近纯噪声。若沿着时间追踪，VP 路径上的一个点执行的是 Ornstein--Uhlenbeck 过程——一种被拉向原点的随机游走（:numref:`sec_mdl-ornstein-uhlenbeck`）——只不过时钟在加速：拉力与噪声的方差都随 $\beta(t)$ 缩放，而它在终点比起点大两百倍。

流匹配与整流流 :cite:`Lipman.Chen.BenHamu.ea.2022,Liu.Gong.Liu.2022,Albergo.Boffi.VandenEijnden.2023` 的*线性*路径从每个干净点向它的噪声画一条直线：

$$
\alpha_t = 1 - t, \qquad \sigma_t = t.
$$
:eqlabel:`eq_diffusion-linear-path`

它是恰好终止于噪声的最简单路径，每个样本沿自己的直线以恒定速度行进。正是这种简洁性使它成为本章默认模型所采用的路径，也成为 2024 年以来许多图像生成器的路径 :cite:`Esser.Kulal.Blattmann.ea.2024`。

两条处于不同时间的路径，什么时候会对去噪器说同样的事情？去噪器能从 $\mathbf{x}_t$ 推断出的东西，只取决于信噪比，即用 *log-SNR* $\lambda_t = \log(\alpha_t^2 / \sigma_t^2)$ 度量的量。要明白原因，把一个带噪点乘以 $c = 1/(\alpha_t + \sigma_t)$。$c\alpha_t \mathbf{x}_0 + c\sigma_t \boldsymbol\epsilon$ 的系数之和为一，所以结果是线性路径上某一时刻的点，该时刻为 $\sigma_t/(\alpha_t + \sigma_t)$，且信噪比相同。乘以一个已知的数不会损失任何信息，因此重缩放后的点携带与 $\mathbf{x}_t$ 相同的信息。

因此，在 log-SNR 相同的时刻读取的两条路径，对干净点持有相同的信息；log-SNR 是所有路径共用的一个时钟。它从数据处的 $+\infty$ 一路走到纯噪声处的 $-\infty$。线性路径覆盖了全部范围，VP 路径则停在 $\lambda = -10$ 附近。因此选择一条路径就等于选择这个时钟走多快，进而决定训练与采样把时间花在哪里。

`GaussianPath` 保存 $\alpha_t$ 与 $\sigma_t$，计算 log-SNR 并抽取 $\mathbf{x}_t$。它的构造函数构建 VP 路径、线性路径，以及第三条路径——余弦路径，下文会介绍它。

```{.python .input #gaussian-paths-signal-noise-and-the-log-snr-clock}
%%tab pytorch
class GaussianPath:  #@save
    """x_t = alpha(t) x0 + sigma(t) eps, data at t = 0 and noise at t = 1."""
    def __init__(self, alpha, sigma):
        self.alpha, self.sigma = alpha, sigma

    @staticmethod
    def vp(beta_min=0.1, beta_max=20.0):
        """Variance preserving, Ho et al.'s linear beta in continuous time."""
        log_abar = lambda t: -(beta_min * t + (beta_max - beta_min) * t**2 / 2)
        return GaussianPath(lambda t: torch.exp(log_abar(t) / 2),
                            lambda t: torch.sqrt(-torch.expm1(log_abar(t))))

    @staticmethod
    def linear():
        """The straight line of flow matching and rectified flow."""
        return GaussianPath(lambda t: 1 - t, lambda t: t)

    @staticmethod
    def cosine(s=0.008):
        """Variance preserving, Nichol and Dhariwal's cosine schedule."""
        c = lambda t: torch.cos(math.pi / 2 * (t + s) / (1 + s))
        g = lambda t: c(t) / c(torch.zeros_like(t))   # exactly 1 at t = 0
        # and exactly 0 at t = 1 (cos(pi/2) is not), keeping the slope
        f = lambda t: torch.where(t < 1, g(t), g(t) - g(t).detach())
        return GaussianPath(f, lambda t: torch.sqrt(1 - f(t) ** 2))

    def log_snr(self, t):
        """lambda_t = log(alpha_t^2 / sigma_t^2), falling from +inf at 0."""
        return 2 * (torch.log(self.alpha(t)) - torch.log(self.sigma(t)))

    def sample(self, x0, t, eps):
        """x_t for per-example times t of shape (n,)."""
        t = t.reshape(-1, *[1] * (x0.dim() - 1))
        return self.alpha(t) * x0 + self.sigma(t) * eps
```

```{.python .input #gaussian-paths-signal-noise-and-the-log-snr-clock}
%%tab jax
class GaussianPath:  #@save
    """x_t = alpha(t) x0 + sigma(t) eps, data at t = 0 and noise at t = 1."""
    def __init__(self, alpha, sigma):
        self.alpha, self.sigma = alpha, sigma

    @staticmethod
    def vp(beta_min=0.1, beta_max=20.0):
        """Variance preserving, Ho et al.'s linear beta in continuous time."""
        log_abar = lambda t: -(beta_min * t + (beta_max - beta_min) * t**2 / 2)
        return GaussianPath(lambda t: jnp.exp(log_abar(t) / 2),
                            lambda t: jnp.sqrt(-jnp.expm1(log_abar(t))))

    @staticmethod
    def linear():
        """The straight line of flow matching and rectified flow."""
        return GaussianPath(lambda t: 1 - t, lambda t: t)

    @staticmethod
    def cosine(s=0.008):
        """Variance preserving, Nichol and Dhariwal's cosine schedule."""
        c = lambda t: jnp.cos(math.pi / 2 * (t + s) / (1 + s))
        g = lambda t: c(t) / c(jnp.zeros_like(t))     # exactly 1 at t = 0
        # and exactly 0 at t = 1 (cos(pi/2) is not), keeping the slope
        f = lambda t: jnp.where(t < 1, g(t),
                                g(t) - jax.lax.stop_gradient(g(t)))
        return GaussianPath(f, lambda t: jnp.sqrt(1 - f(t) ** 2))

    def log_snr(self, t):
        """lambda_t = log(alpha_t^2 / sigma_t^2), falling from +inf at 0."""
        return 2 * (jnp.log(self.alpha(t)) - jnp.log(self.sigma(t)))

    def sample(self, x0, t, eps):
        """x_t for per-example times t of shape (n,)."""
        t = t.reshape(-1, *[1] * (x0.ndim - 1))
        return self.alpha(t) * x0 + self.sigma(t) * eps
```

在 $t = 0.5$ 时，线性路径的信号与噪声各占一半，$\lambda = 0$。VP 路径此时在哪里？

```{.python .input #gaussian-paths-signal-noise-and-the-log-snr-clock-1}
%%tab pytorch
vp, linear = GaussianPath.vp(), GaussianPath.linear()
t = torch.tensor([0.1, 0.5, 0.9])
r2 = lambda v: [round(u, 2) for u in v.tolist()]
for name, path in (('vp', vp), ('linear', linear)):
    print(f'{name:>6}: alpha {r2(path.alpha(t))} sigma {r2(path.sigma(t))} '
          f'log-SNR {r2(path.log_snr(t))}')
```

```{.python .input #gaussian-paths-signal-noise-and-the-log-snr-clock-1}
%%tab jax
vp, linear = GaussianPath.vp(), GaussianPath.linear()
t = jnp.array([0.1, 0.5, 0.9])
r2 = lambda v: [round(float(u), 2) for u in v]
for name, path in (('vp', vp), ('linear', linear)):
    print(f'{name:>6}: alpha {r2(path.alpha(t))} sigma {r2(path.sigma(t))} '
          f'log-SNR {r2(path.log_snr(t))}')
```

在时间走到一半时，VP 路径已经基本是噪声，$\alpha = 0.28$、$\lambda \approx -2.5$；在 $t = 0.9$ 时它只保留百分之二的信号，而线性路径保留百分之十。它在 $t = 0.26$ 附近穿过 $\lambda = 0$，因此有四分之三的时间都处于噪声占主导的区域（:numref:`fig_diffusion-paths`）。

![一条时钟上的两条高斯路径。(a) 方差保持路径的信号系数 $\alpha_t$（实线）与噪声系数 $\sigma_t$（虚线），其中 $\beta(t)$ 从 $0.1$ 升到 $20$；以及线性路径的相应系数。(b) 它们的 log-SNR $\lambda_t$，截断到 $[-10, 10]$。方差保持路径要早得多才进入噪声主导的区域。](../img/mdl-diffusion-paths.svg)
:label:`fig_diffusion-paths`

对小图像来说这很浪费。:citet:`Nichol.Dhariwal.2021` 观察到，在边长为 $32$ 和 $64$ 像素的图像上，DDPM 调度的最后一段贡献甚微，因为图像早在 $t = 1$ 之前就消失了。他们的*余弦路径*在数据附近加一个小偏移后令 $\alpha_t = \cos\frac{\pi t}{2}$，并令 $\sigma_t = \sin\frac{\pi t}{2}$。它同样是 VP 路径，但其 $\bar\alpha_t$ 在中间几乎线性下降，在两端变化缓慢，因此在图像已经消失的地方花的时间更少。

::: {.callout-important title="时钟"}
本书自始至终把数据放在 $t = 0$、噪声放在 $t = 1$，所有采样器都从 $t = 1$ 走到 $0$。流匹配论文则反转了时间（:numref:`fig_mdl-dyn-time-conventions`）：把它们中的 $t$ 替换为 $1 - t$，把它们的噪声 $\mathbf{x}_0$ 读作我们的 $\boldsymbol\epsilon$，把它们的数据 $\mathbf{x}_1$ 读作我们的 $\mathbf{x}_0$，并把每个速度的符号翻转。
:::

关于扩散的论文用几种记号写同样的量。:numref:`tab_diffusion-notation` 供查阅：它收集本章从此往后使用的符号，以及论文中如何书写它们。第一遍阅读时可以跳过，等论文的记号造成困扰时再回头查。

:扩散章节的记号。后续小节会在需要时补充它们各自的几个符号。
:label:`tab_diffusion-notation`

| 符号 | 含义 | 论文中的写法 |
|:--|:--|:--|
| $t \in [0, 1]$ | 沿路径的时间：数据位于 $0$，噪声位于 $1$ | 流匹配中数据位于 $t = 1$；DDPM 中为整数步 |
| $\mathbf{x}_0$, $\boldsymbol\epsilon$, $\mathbf{x}_t$ | 干净点、标准高斯噪声、带噪点 | 流匹配中 $\mathbf{x}_1$ 表示数据，$\mathbf{x}_0$ 表示噪声 |
| $\alpha_t$, $\sigma_t$ | 路径的信号系数与噪声系数 | DDPM 中为 $\sqrt{\bar\alpha_t}$、$\sqrt{1 - \bar\alpha_t}$，其 $\alpha_t$ 为 $1 - \beta_t$ |
| $\bar\alpha_t = \alpha_t^2$, $\beta(t)$ | VP 路径的信号系数平方，及其速率 | |
| $k$, $T$, $\beta_k$ | DDPM 链的步、步数、第 $k$ 步加入的方差 | $t$ 表示 $k$ |
| $\lambda_t$ | 对数信噪比，$\log(\alpha_t^2 / \sigma_t^2)$ | VDM 中为 $-\gamma(t)$ |
| $\sigma$, $\tilde\sigma_i$ | VE 路径的一个噪声水平；阶梯的第 $i$ 级 | $\sigma_i$ 表示 $\tilde\sigma_i$ |
| $p_t$, $\nabla \log p_t$ | $\mathbf{x}_t$ 的密度及其得分 | |
| $\hat{\mathbf{x}}_0$, $\hat{\boldsymbol\epsilon}$ | 给定 $\mathbf{x}_t$ 时 $\mathbf{x}_0$ 与 $\boldsymbol\epsilon$ 的后验均值；带下标 $\boldsymbol\theta$ 时表示网络对它们的预测 | $D_{\boldsymbol\theta}$（去噪器）、$\boldsymbol\epsilon_{\boldsymbol\theta}$ |
| $\mathbf{u}_t$, $\mathbf{u}_{\boldsymbol\theta}$ | 路径的边际速度；预测它的网络 | 流匹配中的 $u_t$、$v_t$，符号相反 |
| $\mathbf{v}$ | $\alpha_t \boldsymbol\epsilon - \sigma_t \mathbf{x}_0$，$\mathbf{v}$ 预测的目标 | |
| $\pi_k$, $\boldsymbol\mu_k$, $s$ | 混合分布各分量的权重、均值与标准差（此处 $k$ 为分量索引） | |

### DDPM 链

VP 路径并非生来就是一条路径。:citet:`ho2020denoising` 定义了一条由 $T$ 个小步组成的马尔可夫链，每一步把点缩小一点并加入一点噪声，

$$
\mathbf{x}_k = \sqrt{1 - \beta_k}\, \mathbf{x}_{k-1} + \sqrt{\beta_k}\, \boldsymbol{\epsilon}_k,
\qquad k = 1, \ldots, T,
$$
:eqlabel:`eq_diffusion-forward`

其中 $\boldsymbol\epsilon_k$ 是独立的标准高斯变量，步长方差 $\beta_k \in (0, 1)$。每一步都把单位方差映射为单位方差，而且由于噪声是独立高斯变量，$k$ 步合成为一次抽样，

$$
\mathbf{x}_k = \sqrt{\bar\alpha_k}\, \mathbf{x}_0 + \sqrt{1 - \bar\alpha_k}\, \boldsymbol{\epsilon},
\qquad \bar\alpha_k = \prod_{j=1}^{k} (1 - \beta_j),
$$
:eqlabel:`eq_diffusion-marginal`

其中存活下来的信号是到目前为止所有步的因子之积（:numref:`sec_mdl-ddpm-discretized-sde` 给出了归纳证明）。这个闭式形式正是训练从不模拟这条链的原因：任意 $\mathbf{x}_k$ 都只需从 $\mathbf{x}_0$ 做一次高斯抽样即可得到。

把各步放在时刻 $t_k = k/T$ 上，并取 $\beta_k = 1 - \bar\alpha_{t_k} / \bar\alpha_{t_{k-1}}$。乘积裂项相消得到 $\bar\alpha_{t_k}$，于是这条链就是在网格上读取的 VP 路径。在细网格上 $\beta_k \approx \beta(t_k)/T$，因此步长方差与速率是同一个量，只是分别按步和按单位时间计数。:numref:`fig_diffusion-forward-reverse` 展示了生成所运行的前向链与反向链。

![扩散模型的图模型。前向过程（上）是从数据 $\mathbf{x}_0$ 到噪声 $\mathbf{x}_T$ 的固定高斯转移马尔可夫链；反向过程（下）是学习得到的高斯转移链，其均值由网络预测。](../img/mdl-diffusion-forward-reverse.svg)
:label:`fig_diffusion-forward-reverse`

`grid` 按从噪声到数据的等间隔时刻列出 $\alpha$ 与 $\sigma$，这是本章采样器的默认网格。

```{.python .input #gaussian-paths-the-chain-view}
%%tab pytorch
@d2l.add_to_class(GaussianPath)  #@save
def grid(self, steps, t_start=1.0, t_end=0.0):
    """Lists of alpha and sigma at steps + 1 even times, t_start to t_end."""
    t = torch.linspace(t_start, t_end, steps + 1, dtype=torch.float64)
    return self.alpha(t).tolist(), self.sigma(t).tolist()
```

```{.python .input #gaussian-paths-the-chain-view}
%%tab jax
@d2l.add_to_class(GaussianPath)  #@save
def grid(self, steps, t_start=1.0, t_end=0.0):
    """Arrays of alpha and sigma at steps + 1 even times, t_start to t_end."""
    with jax.ensure_compile_time_eval():         # constants, even under jit
        t = jnp.linspace(t_start, t_end, steps + 1)
        return self.alpha(t), self.sigma(t)
```

我们的路径在 $T = 1000$ 时给出怎样的步长方差？由 $\beta_k \approx \beta(t_k)/T$，我们预期第一步约为 $10^{-4}$，最后一步约为 $0.02$。网格按从噪声端开始列出时刻，因此它的开头几项属于最后一步。

```{.python .input #gaussian-paths-the-chain-view-1}
%%tab pytorch, jax
a, _ = vp.grid(1000)
print(f'beta_1 = {1 - (a[-2] / a[-1]) ** 2:.1e}, '
      f'beta_T = {1 - (a[0] / a[1]) ** 2:.4f}, alpha_bar_T = {a[0] ** 2:.1e}')
```

这些步从 $1.1 \cdot 10^{-4}$ 增长到 $0.0198$，接近 Ho 等人从 $10^{-4}$ 到 $0.02$ 的线性调度。一千步之后，数据只剩下 $\sqrt{\bar\alpha_T} \approx 0.007$ 的因子。

### 在噪声水平间退火

走过许多噪声水平，能否做到单一水平做不到的事？模糊混合分布的得分是精确已知的，所以我们在训练任何网络之前就能检验：沿着上一节的 VE 路径向下走。我们运行 :numref:`sec_diffusion-denoising` 中的 Langevin 更新 $\mathbf{x} \leftarrow \mathbf{x} + \tfrac{h}{2}\nabla \log p(\mathbf{x}) + \sqrt{h}\,\boldsymbol\xi$，每次加入新的高斯噪声 $\boldsymbol\xi$，沿着由十个噪声水平 $\tilde\sigma_i$ 组成的*阶梯*向下，这些水平在对数尺度上从 $3$ 等间隔降到 $0.05$。每一级在精确得分上走 $100$ 步，从上一级停止的地方开始。其步长 $h_i = 0.1\, \tilde\sigma_i^2$ 随水平的平方缩小，使每一步的噪声 $\sqrt{h_i} \approx 0.3\, \tilde\sigma_i$ 始终是当前模糊程度的固定比例。

对照组在最细的水平上花同样的 $1{,}000$ 步，使用上一节的步长 $h = 0.05$。该步在相同水平下比阶梯的步大两百倍，这让对照组有充分机会穿越谷地。两者都从取自 $\mathcal{N}(\mathbf{0}, 9\mathbf{I})$ 的同样 $2{,}000$ 个点出发。如果想法正确，阶梯会落在 $0.5$、$0.3$ 和 $0.2$ 的权重附近，而对照组会接近各占三分之一。

```{.python .input #gaussian-paths-annealing-through-noise-levels}
%%tab pytorch
torch.manual_seed(0)
device = d2l.try_gpu()
mix = d2l.GaussianMixture.three_modes(device)
x_init = 3 * torch.randn(2000, 2, device=device)
x = x_init
for sig in torch.logspace(math.log10(3), math.log10(0.05), 10).tolist():
    x = d2l.langevin(lambda z: mix.score(z, 1.0, sig), x, 0.1 * sig ** 2, 100)
control = d2l.langevin(lambda z: mix.score(z, 1.0, 0.05), x_init, 0.05, 1000)
print('finest level only:', mix.summary(control))
print('ten levels:       ', mix.summary(x))
d2l.scatter_panels([control, x], ['finest level only', 'ten levels'],
                   data=mix.sample(2000));
```

```{.python .input #gaussian-paths-annealing-through-noise-levels}
%%tab jax
key = jax.random.key(0)
mix = d2l.GaussianMixture.three_modes()
key, k_init, k_ctrl, k_data = jax.random.split(key, 4)
x_init = 3 * jax.random.normal(k_init, (2000, 2))
x = x_init
for sig in jnp.logspace(math.log10(3), math.log10(0.05), 10).tolist():
    key, k = jax.random.split(key)
    x = d2l.langevin(lambda z: mix.score(z, 1.0, sig), x, 0.1 * sig ** 2, 100,
                     k)
control = d2l.langevin(lambda z: mix.score(z, 1.0, 0.05), x_init, 0.05, 1000,
                       k_ctrl)
print('finest level only:', mix.summary(control))
print('ten levels:       ', mix.summary(x))
d2l.scatter_panels([control, x], ['finest level only', 'ten levels'],
                   data=mix.sample(k_data, 2000));
```

阶梯落在权重附近约 $0.03$ 的范围内，有百分之一到二的离群点——远离所有模态的点，而数据本身中约为百分之一。对照组在每个模态周围的散布是对的，但保持了起始点的权重，约各占三分之一。比例是在粗水平上决定的，那里平滑后的密度没有谷地；细水平只是把每个模态锐化。扩散模型沿路径以同样的方式分配工作。没有网络参与，所以这个实验只检验想法本身，之后无论哪里出错都是网络的责任。

这种*退火 Langevin 动力学*采样出了这类生成器的第一个实例，即 :citet:`song2019generative` 的噪声条件得分网络。一个网络把噪声水平作为输入，在阶梯的每一级上用去噪得分匹配训练，权重为 $\tilde\sigma_i^2$（:numref:`sec_mdl-score-based-generative-modeling`）。它的各级水平、步长与步数都是手工设定的，在高维中这很微妙（练习 :exref:`ex_gaussian-paths-ladder-spacing`）。路径把十个水平替换为连续统，而一个网络必须把它们全部学会。

## 回归到边际场

一个网络要服务路径上的每一点。我们先决定它在那里该学什么，再找出一种无需知道答案就能教会它的回归。

### 条件目标与边际场

上一节的网络在一个噪声水平上学习得分，并通过 Tweedie 公式学到干净点的后验均值 $\hat{\mathbf{x}}_0 = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$。在每一时刻，这一个对象给出得分，并告诉带噪点该往哪走。它依赖整个数据分布，是未知的。如果再以干净点为条件，问题就变得平凡：给定 $\mathbf{x}_0$，对 $\mathbf{x}_0$ 的最佳猜测就是 $\mathbf{x}_0$ 本身。

采样器需要知道该把带噪点往哪个方向移动，所以干脆直接向网络要这个量。一个干净点和一次噪声抽样以*条件速度* $\dot{\mathbf{x}}_t = \dot\alpha_t \mathbf{x}_0 + \dot\sigma_t \boldsymbol\epsilon$ 移动，在线性路径上它是常数 $\boldsymbol\epsilon - \mathbf{x}_0$。许多这样的点在时刻 $t$ 经过同一个 $\mathbf{x}$，各自朝自己的方向前进，而整团点在那里以它们的平均速度移动，

$$
\mathbf{u}_t(\mathbf{x}) = \mathbb{E}\big[\dot\alpha_t\, \mathbf{x}_0 + \dot\sigma_t\, \boldsymbol\epsilon \,\big|\, \mathbf{x}_t = \mathbf{x}\big],
$$
:eqlabel:`eq_diffusion-marginal-velocity`

即*边际速度*。在只有一个干净点能产生 $\mathbf{x}$ 的地方，它就是那个点的速度；在有多个点能产生它的地方，就是按各自可能性加权的平均值。

对混合分布，这个场是精确的。给定模态，$\mathbf{x}_0$ 与 $\boldsymbol\epsilon$ 同 $\mathbf{x}_t$ 联合高斯，因此它们的条件均值是 $\mathbf{x}_t$ 的线性函数，而 `velocity` 按各模态的后验概率对它们求平均。

```{.python .input #gaussian-paths-conditional-targets-and-marginal-fields-1}
%%tab pytorch
@d2l.add_to_class(d2l.GaussianMixture)  #@save
def velocity(self, x, t):
    """E[eps - x0 | x_t] on the linear path x_t = (1 - t) x0 + t eps."""
    log_p, r, var, a = self._modes(x, 1 - t, t)
    eps = (1 - a) * r / var                        # E[eps | x_t, mode k]
    x0 = self.means + a * self.std ** 2 / var * r  # E[x0 | x_t, mode k]
    return (torch.softmax(log_p, 1)[..., None] * (eps - x0)).sum(1)
```

```{.python .input #gaussian-paths-conditional-targets-and-marginal-fields-1}
%%tab jax
@d2l.add_to_class(d2l.GaussianMixture)  #@save
def velocity(self, x, t):
    """E[eps - x0 | x_t] on the linear path x_t = (1 - t) x0 + t eps."""
    log_p, r, var, a = self._modes(x, 1 - t, t)
    eps = (1 - a) * r / var                        # E[eps | x_t, mode k]
    x0 = self.means + a * self.std ** 2 / var * r  # E[x0 | x_t, mode k]
    return (jax.nn.softmax(log_p, 1)[..., None] * (eps - x0)).sum(1)
```

对真实数据我们算不出这个场，但能学会它。最小二乘恢复条件均值，因此通过对期望里面的量做回归就能学到条件期望。去噪得分匹配就是这样恢复得分的。对速度而言，回归给出*条件流匹配*损失，它与回归到未知边际场的损失只差一个不依赖网络的常数 $C$：

$$
\begin{aligned}
&\mathbb{E}_{t,\, \mathbf{x}_0,\, \boldsymbol\epsilon}\, \big\| \mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t) - (\dot\alpha_t \mathbf{x}_0 + \dot\sigma_t \boldsymbol\epsilon) \big\|^2 \\
&\qquad = \mathbb{E}_{t,\, \mathbf{x}_t}\, \big\| \mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t) - \mathbf{u}_t(\mathbf{x}_t) \big\|^2 + C.
\end{aligned}
$$
:eqlabel:`eq_diffusion-cfm-loss`

两边有相同的最小化器，所以用逐样本速度训练的网络学到的是边际速度（:numref:`sec_mdl-flow-matching` 给出证明）。我们从不需要 $\mathbf{u}_t$ 才能学到它，正如去噪器从不需要得分。:numref:`fig_diffusion-blueprint` 展示了混合分布上的两种视角。固定 $\mathbf{x}_t = \mathbf{x}$ 后，线性路径的条件速度 $\boldsymbol\epsilon - \mathbf{x}_0$ 等于 $(\mathbf{x} - \mathbf{x}_0)/t$，图中画出的是它的相反数，即采样器移动的方向。

![混合分布上线性路径的条件视角与边际视角，均为精确计算。(a) 来自最重模态的单个干净点 $\mathbf{x}_0$ 的条件路径：在从 $0$ 到 $1$ 的五个时刻，围绕 $\alpha_t\mathbf{x}_0$ 画半径为 $2\sigma_t$ 的圆。(b) 边际路径：同一时刻的 $p_t$ 等高线。(c) $t = 0.5$ 时的条件场 $-(\mathbf{x} - \mathbf{x}_0)/t$，指向那一个点。(d) 边际场 $-\mathbf{u}_{0.5}(\mathbf{x})$，即条件场按后验平均的结果。](../img/mdl-diffusion-blueprint.svg)
:label:`fig_diffusion-blueprint`

`target` 在任意路径上计算逐样本目标，下面的训练向它要速度。`rates` 通过前向模式微分为它提供 $\dot\alpha_t$ 与 $\dot\sigma_t$，因此任何路径都不用手写导数。其他种类的目标，以及把预测转回 $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$ 的 `x0_eps`，留到下一小节。

```{.python .input #gaussian-paths-four-targets-one-oracle}
%%tab pytorch
@d2l.add_to_class(GaussianPath)  #@save
def rates(self, t):
    """The time derivatives (alpha'(t), sigma'(t)), by forward-mode AD."""
    ones = torch.ones_like(t)
    return (torch.func.jvp(self.alpha, (t,), (ones,))[1],
            torch.func.jvp(self.sigma, (t,), (ones,))[1])

@d2l.add_to_class(GaussianPath)  #@save
def target(self, kind, x0, eps, t):
    """The regression target of a kind: eps, x0, v, score or velocity."""
    t = t.reshape(-1, *[1] * (x0.dim() - 1))
    a, s = self.alpha(t), self.sigma(t)
    if kind == 'eps': return eps
    if kind == 'x0': return x0
    if kind == 'v': return a * eps - s * x0
    if kind == 'score': return -eps / s
    if kind != 'velocity': raise ValueError(f'unknown kind {kind!r}')
    da, ds = self.rates(t)                      # velocity = d x_t / dt
    return da * x0 + ds * eps

@d2l.add_to_class(GaussianPath)  #@save
def x0_eps(self, kind, out, x, t):
    """The (x0, eps) that a prediction `out` of a kind implies at (x, t)."""
    t = t.reshape(-1, *[1] * (x.dim() - 1))
    a, s = self.alpha(t), self.sigma(t)
    if kind == 'eps': return (x - s * out) / a, out
    if kind == 'x0': return out, (x - a * out) / s
    if kind == 'v': return ((a * x - s * out) / (a**2 + s**2),
                            (s * x + a * out) / (a**2 + s**2))
    if kind == 'score': return (x + s ** 2 * out) / a, -s * out
    if kind != 'velocity': raise ValueError(f'unknown kind {kind!r}')
    da, ds = self.rates(t)
    det = a * ds - s * da
    return (ds * x - s * out) / det, (a * out - da * x) / det
```

```{.python .input #gaussian-paths-four-targets-one-oracle}
%%tab jax
@d2l.add_to_class(GaussianPath)  #@save
def rates(self, t):
    """The time derivatives (alpha'(t), sigma'(t)), by forward-mode AD."""
    ones = jnp.ones_like(t)
    return (jax.jvp(self.alpha, (t,), (ones,))[1],
            jax.jvp(self.sigma, (t,), (ones,))[1])

@d2l.add_to_class(GaussianPath)  #@save
def target(self, kind, x0, eps, t):
    """The regression target of a kind: eps, x0, v, score or velocity."""
    t = t.reshape(-1, *[1] * (x0.ndim - 1))
    a, s = self.alpha(t), self.sigma(t)
    if kind == 'eps': return eps
    if kind == 'x0': return x0
    if kind == 'v': return a * eps - s * x0
    if kind == 'score': return -eps / s
    if kind != 'velocity': raise ValueError(f'unknown kind {kind!r}')
    da, ds = self.rates(t)                      # velocity = d x_t / dt
    return da * x0 + ds * eps

@d2l.add_to_class(GaussianPath)  #@save
def x0_eps(self, kind, out, x, t):
    """The (x0, eps) that a prediction `out` of a kind implies at (x, t)."""
    t = t.reshape(-1, *[1] * (x.ndim - 1))
    a, s = self.alpha(t), self.sigma(t)
    if kind == 'eps': return (x - s * out) / a, out
    if kind == 'x0': return out, (x - a * out) / s
    if kind == 'v': return ((a * x - s * out) / (a**2 + s**2),
                            (s * x + a * out) / (a**2 + s**2))
    if kind == 'score': return (x + s ** 2 * out) / a, -s * out
    if kind != 'velocity': raise ValueError(f'unknown kind {kind!r}')
    da, ds = self.rates(t)
    det = a * ds - s * da
    return (ds * x - s * out) / det, (a * out - da * x) / det
```

方法现在可以放进一个单元。每一步从混合分布抽取 $512$ 个新点，各配一个时间和一个噪声，把上一节那个读取点与时间正弦特征的小网络 `TimeMLP` 回归到线性路径的条件速度上。训练运行 $40{,}000$ 步 Adam，学习率按余弦衰减，并保持权重的移动平均，半衰期为 $700$ 步。平均权重抹平了最后几步的噪声，下面评估的就是它们。由于每批都是新的，没有可记忆的训练集，不像上一节固定的 $2{,}000$ 个点（练习 :exref:`ex_gaussian-paths-memorization` 问如果有会怎样）。每个网络在单块 GPU 上一两分钟就能训练完。

```{.python .input #gaussian-paths-conditional-targets-and-marginal-fields}
%%tab pytorch
def regression_loss(path, kind):  #@save
    """Squared error of net(x_t, t) against the target of a kind, t ~ U(0, 1)."""
    def loss_fn(net, x0):
        t = torch.rand(len(x0), device=x0.device)
        eps = torch.randn_like(x0)
        error = net(path.sample(x0, t, eps), t) - path.target(kind, x0, eps, t)
        return (error ** 2).flatten(1).sum(1).mean()  # ||error||^2 per example
    return loss_fn

torch.manual_seed(1)
num_steps = 40_000
net_v, ema_v, losses_v = d2l.train_regression(
    d2l.TimeMLP(256, 3).to(device), regression_loss(linear, 'velocity'),
    lambda: mix.sample(512), num_steps, cosine=True, ema_half_life=700)
d2l.plot(torch.arange(100) * num_steps // 100,
         losses_v.reshape(100, -1).mean(1).cpu(), 'step', 'loss')
```

```{.python .input #gaussian-paths-conditional-targets-and-marginal-fields}
%%tab jax
def regression_loss(path, kind):  #@save
    """Squared error of net(x_t, t) against the target of a kind, t ~ U(0, 1)."""
    def loss_fn(net, x0, key):
        k_t, k_eps = jax.random.split(key)
        t = jax.random.uniform(k_t, (len(x0),))
        eps = jax.random.normal(k_eps, x0.shape)
        error = net(path.sample(x0, t, eps), t) - path.target(kind, x0, eps, t)
        return (error ** 2).reshape(len(x0), -1).sum(1).mean()  # per example
    return loss_fn

num_steps = 40_000
net_v, ema_v, losses_v = d2l.train_regression(
    d2l.TimeMLP(256, 3, rngs=nnx.Rngs(1)), regression_loss(linear, 'velocity'),
    lambda k: mix.sample(k, 512), num_steps, jax.random.key(1), cosine=True,
    ema_half_life=700)
d2l.plot(jnp.arange(100) * num_steps // 100,
         losses_v.reshape(100, -1).mean(1), 'step', 'loss')
```

曲线上每个点平均了 $400$ 步。损失在几千步内就稳定在 $5$ 附近，远高于零。网络卡住了吗？我们会看到，没有网络能做得更好多少。

### 等价的目标

DDPM 的网络预测噪声，另一些网络预测干净点。这个选择会改变网络学到的东西吗？在固定的 $\mathbf{x}_t$ 处，它们并不是不同的量。对 :eqref:`eq_diffusion-gaussian-path` 两边取后验均值，得到 $\mathbf{x}_t = \alpha_t \hat{\mathbf{x}}_0 + \sigma_t \hat{\boldsymbol\epsilon}$，其中 $\hat{\boldsymbol\epsilon} = \mathbb{E}[\boldsymbol\epsilon \mid \mathbf{x}_t]$，所以两者互相确定。

得分是同一对象的第三种视角。上一节的 Tweedie 公式指出，对 $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma\boldsymbol\epsilon$，有 $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}] = \tilde{\mathbf{x}} + \sigma^2 \nabla \log p_\sigma(\tilde{\mathbf{x}})$。我们把它用于以 $\alpha_t \mathbf{x}_0$ 充当干净点、以 $\sigma_t$ 充当噪声水平的情形。于是 $\alpha_t \hat{\mathbf{x}}_0 = \mathbf{x}_t + \sigma_t^2 \nabla \log p_t(\mathbf{x}_t)$，而得分为

$$
\nabla \log p_t(\mathbf{x}_t) = \frac{\alpha_t \hat{\mathbf{x}}_0 - \mathbf{x}_t}{\sigma_t^2} = -\frac{\hat{\boldsymbol\epsilon}}{\sigma_t}.
$$
:eqlabel:`eq_diffusion-score-eps`

得分从 $\mathbf{x}_t$ 指向缩放后的后验均值，等于噪声预测除以 $-\sigma_t$。

边际速度 :eqref:`eq_diffusion-marginal-velocity` 是 $\dot\alpha_t \hat{\mathbf{x}}_0 + \dot\sigma_t \hat{\boldsymbol\epsilon}$，把它与得分式中的 $\hat{\mathbf{x}}_0$ 消去，得到得分--速度恒等式

$$
\mathbf{u}_t(\mathbf{x}) = \frac{\dot\alpha_t}{\alpha_t}\, \mathbf{x} - \Big(\sigma_t \dot\sigma_t - \sigma_t^2 \frac{\dot\alpha_t}{\alpha_t}\Big) \nabla \log p_t(\mathbf{x}).
$$
:eqlabel:`eq_diffusion-score-velocity`

在线性路径上 $\dot\alpha_t = -1$、$\dot\sigma_t = 1$，它写作

$$
\mathbf{u}_t(\mathbf{x}) = \hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}_0 = -\frac{\mathbf{x} + t\, \nabla \log p_t(\mathbf{x})}{1 - t}.
$$
:eqlabel:`eq_diffusion-linear-dictionary`

速度等于点的已知倍数加上得分的已知倍数，两者都由路径决定。速度模型不过是伪装的得分模型。

许多图像模型使用第五种目标，*$\mathbf{v}$ 预测* :cite:`Salimans.Ho.2022`，其中 $\mathbf{v} = \alpha_t \boldsymbol\epsilon - \sigma_t \mathbf{x}_0$。在 VP 路径上可以写 $\alpha_t = \cos\phi_t$、$\sigma_t = \sin\phi_t$，此时 $\mathbf{v} = d\mathbf{x}_t/d\phi_t$ 是单位角度的速度，而非单位时间的速度。在去掉小偏移的余弦路径上 $\phi_t = \pi t/2$，$\mathbf{v}$ 是速度的 $2/\pi$ 倍（练习 :exref:`ex_gaussian-paths-v-to-velocity`）。Salimans 和 Ho 引入它是为了步数极少的采样器，这类采样器大多在低信噪比处查询网络。在那里噪声预测要除以很小的 $\alpha_t$ 才能得到干净点，而 $\mathbf{v}$ 无需任何除法就能给出。

五种目标都是 $\mathbf{x}_t$ 与一个后验均值的仿射函数，系数只依赖路径和时间。我们把精确后验均值称为 *oracle*，即无论目标为何，完美网络都会学到的预测器，并把目标之间的转换称为*词典*。:numref:`tab_mdl-score-noise-velocity` 完整列出了这部词典。`target` 按一个方向读取它，从 $(\mathbf{x}_0, \boldsymbol\epsilon)$ 得到任意种类的目标；上面紧挨着定义的 `x0_eps` 反向读取，从任意种类的预测回到 $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$。因此在一个目标上训练的网络定义了所有目标，在另一条路径上训练、按相同 log-SNR 时刻读取的网络也是如此。

让我们在一个点上观察这部词典。对混合分布，`oracle` 返回精确的 $\hat{\mathbf{x}}_0$ 与 $\hat{\boldsymbol\epsilon}$，因此任何损失或采样器都可以用它代替网络。在 VP 路径 $t = 0.5$、$\alpha = 0.28$、$\sigma = 0.96$ 的点 $(0.5, -0.5)$ 上，我们打印每个目标。最后一行把该点按 $1/(\alpha + \sigma)$ 重缩放，落到相同 log-SNR 的线性路径上，即 $t = 0.773$，并在那里求精确场 `velocity` 的值——在不同点上使用不同的公式。它应当返回 $\hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}_0$，而前两行让我们预先算出它。

```{.python .input #gaussian-paths-four-targets-one-oracle-3}
%%tab pytorch
def oracle(x, alpha, sigma):
    """The exact posterior means (x0_hat, eps_hat) of the mixture at x."""
    x0_hat = mix.posterior_mean(x, alpha, sigma)
    a, s = (torch.as_tensor(v, device=x.device).reshape(-1, 1)
            for v in (alpha, sigma))
    return x0_hat, (x - a * x0_hat) / s

x = torch.tensor([[0.5, -0.5]], device=device)   # one noisy point
t = torch.tensor([0.5], device=device)           # VP: alpha 0.28, sigma 0.96
x0_hat, eps_hat = oracle(x, vp.alpha(t), vp.sigma(t))
for kind in ('x0', 'eps', 'score', 'v', 'velocity'):
    print(f'{kind:>8} on vp:', r2(vp.target(kind, x0_hat, eps_hat, t)[0]))
c = 1 / (vp.alpha(t) + vp.sigma(t))     # linear path, same alpha / sigma
print(f'velocity on linear at t = {(c * vp.sigma(t)).item():.3f}:',
      r2(mix.velocity(c * x, c * vp.sigma(t))[0]),
      ' eps_hat - x0_hat:', r2((eps_hat - x0_hat)[0]))
```

```{.python .input #gaussian-paths-four-targets-one-oracle-3}
%%tab jax
def oracle(x, alpha, sigma):
    """The exact posterior means (x0_hat, eps_hat) of the mixture at x."""
    x0_hat = mix.posterior_mean(x, alpha, sigma)
    a, s = (jnp.reshape(jnp.asarray(v), (-1, 1)) for v in (alpha, sigma))
    return x0_hat, (x - a * x0_hat) / s

x = jnp.array([[0.5, -0.5]])                     # one noisy point
t = jnp.array([0.5])                             # VP: alpha 0.28, sigma 0.96
x0_hat, eps_hat = oracle(x, vp.alpha(t), vp.sigma(t))
for kind in ('x0', 'eps', 'score', 'v', 'velocity'):
    print(f'{kind:>8} on vp:', r2(vp.target(kind, x0_hat, eps_hat, t)[0]))
c = 1 / (vp.alpha(t) + vp.sigma(t))     # linear path, same alpha / sigma
print(f'velocity on linear at t = {float((c * vp.sigma(t))[0]):.3f}:',
      r2(mix.velocity(c * x, c * vp.sigma(t))[0]),
      ' eps_hat - x0_hat:', r2((eps_hat - x0_hat)[0]))
```

干净点的预测为 $(0.29, -0.98)$，位于三个均值 $(-2.5, -1.5)$、$(2.5, -1.5)$ 与 $(0, 2.5)$ 构成的三角形内部，且不在任何一个附近，因为在 $\alpha = 0.28$ 时后验仍分布在三个模态上。得分是噪声预测除以 $-0.96$，线性路径的场返回 $(0.15, 0.75) = \hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}_0$。两条路径上的五个目标来自同一个后验均值。

那么该训练哪个目标？达到 oracle 水平的网络并不在意。真实网络达不到，于是两个实际事实起作用。首先，在纯噪声处噪声预测器对干净点无话可说，那里 $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sigma_t \hat{\boldsymbol\epsilon})/\alpha_t$ 要除以零，所以它应放在 $\alpha_t$ 保持为正的路径上，比如 VP。其次，各目标对时间的权重不同。在线性路径上，速度损失是噪声损失乘以 $1/(1 - t)^2$、干净点损失乘以 $1/t^2$（练习 :exref:`ex_gaussian-paths-prediction-targets`），所以速度上相同的平方误差意味着噪声端的噪声误差小、数据端的干净点误差小。实践中有三对占主导：线性路径上的速度、余弦路径上的 $\mathbf{v}$，以及 VP 路径上的噪声。三者都不错，词典可以在它们之间转换。

DDPM 的*简单损失* :cite:`ho2020denoising` 回归到噪声，

$$
\begin{aligned}
L_{\textrm{simple}}(\boldsymbol\theta)
&= \mathbb{E}_{t,\, \mathbf{x}_0,\, \boldsymbol\epsilon}\, \big\| \boldsymbol\epsilon - \boldsymbol\epsilon_{\boldsymbol\theta}(\alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon,\, t) \big\|^2 .
\end{aligned}
$$
:eqlabel:`eq_diffusion-simple-loss`

逐样本得分，即给定 $\mathbf{x}_0$ 时 $\mathbf{x}_t$ 的条件密度 $\mathcal{N}(\alpha_t \mathbf{x}_0, \sigma_t^2 \mathbf{I})$ 的得分，是 $-\boldsymbol\epsilon/\sigma_t$，所以简单损失就是在每一级上做去噪得分匹配，权重为 $\sigma_t^2$（:numref:`sec_mdl-ddpm-discretized-sde`）。Ho 等人从似然的变分下界推导出它，随后去掉了下界对 $t$ 的权重，因为没有这些权重时样本看起来更好。我们的第二个模型采用 DDPM 的选择，即 VP 路径上的噪声目标，其余什么都不改。

```{.python .input #gaussian-paths-four-targets-one-oracle-2}
%%tab pytorch
torch.manual_seed(2)
net_eps, ema_eps, losses_eps = d2l.train_regression(
    d2l.TimeMLP(256, 3).to(device), regression_loss(vp, 'eps'),
    lambda: mix.sample(512), num_steps, cosine=True, ema_half_life=700)
```

```{.python .input #gaussian-paths-four-targets-one-oracle-2}
%%tab jax
net_eps, ema_eps, losses_eps = d2l.train_regression(
    d2l.TimeMLP(256, 3, rngs=nnx.Rngs(2)), regression_loss(vp, 'eps'),
    lambda k: mix.sample(k, 512), num_steps, jax.random.key(2), cosine=True,
    ema_half_life=700)
```

如果两个网络都训练得好，词典说明它们尽管路径与目标不同，却持有相同的后验均值。损失下界让我们检验这一点。

### 损失下界

为什么速度损失稳定在 $5$ 附近？目标中含有自身样本的噪声，任何网络都无法从 $\mathbf{x}_t$ 预测它。即便是 oracle，也保留着目标的条件方差在路径上的平均值。这个*损失下界*——上一节在一个噪声水平上遇到过的——就是 :eqref:`eq_diffusion-cfm-loss` 中的常数 $C$。一旦固定 $\mathbf{x}_t$，噪声就是 $(\mathbf{x}_t - \alpha_t \mathbf{x}_0)/\sigma_t$，所以每个目标都是 $c_t \mathbf{x}_0$ 加上一个 $\mathbf{x}_t$ 的函数，它在时刻 $t$ 的下界为

$$
c_t^2\; \mathbb{E}\, \textrm{tr}\, \textrm{Cov}[\mathbf{x}_0 \mid \mathbf{x}_t].
$$

干净点的 $c_t = 1$，噪声的 $c_t = -\alpha_t/\sigma_t$，线性路径速度的 $c_t = -1/t$。各目标的区别只在于它们把同一个后验方差放大了多少。

在靠近数据处我们可以预测这个数。在 $t = 0.1$ 时，各模态相比噪声仍然相距很远，因此后验就是单个高斯模态的后验，每个坐标的方差为 $s^2 \sigma_t^2 / (\alpha_t^2 s^2 + \sigma_t^2)$。乘以 $c_t^2$ 并对两个坐标求和，得到噪声下界 $2\alpha_t^2 s^2/(\alpha_t^2 s^2 + \sigma_t^2)$，以及线性路径（其中 $\sigma_t = t$）的速度下界 $2 s^2/(\alpha_t^2 s^2 + \sigma_t^2)$。取 $s = 0.5$，VP 路径（$\alpha = 0.95$、$\sigma = 0.32$）的噪声下界约为 $1.37$，线性路径（$\alpha = 0.9$、$\sigma = 0.1$）的速度下界为 $2.35$。

这个单元在百万次抽样上测量每个下界，在三个时刻并沿 $t$ 平均，同时给出标准误。任何网络的损失都可分解为下界加上其预测与 oracle 预测之间的均方距离，因为 oracle 的误差与 $\mathbf{x}_t$ 的任何函数都不相关。因此该单元直接把平均网络超出下界的部分作为那个距离测量出来（列 `excess`），并在旁边打印最后 $1{,}000$ 步的训练损失（列 `train loss`）。最后一行把速度网络读作 VP 路径上的噪声预测器：`eps_from_velocity` 把每个点移到相同 log-SNR 的线性路径上，在那里查询速度网络，并用 `x0_eps` 把答案转换为 $\hat{\boldsymbol\epsilon}$。

```{.python .input #gaussian-paths-the-loss-floor}
%%tab pytorch
@torch.no_grad()
def floor_and_excess(path, kind, net, x0, eps, t):
    """The floor E||target - E[target | x_t]||^2 with its standard error, and
    the network's loss minus the floor, E||net(x_t, t) - E[target | x_t]||^2."""
    x = path.sample(x0, t, eps)
    best = path.target(kind, *oracle(x, path.alpha(t), path.sigma(t)), t)
    err = ((path.target(kind, x0, eps, t) - best) ** 2).sum(1)
    out = torch.cat([net(x[i:i + 100_000], t[i:i + 100_000])  # in chunks
                     for i in range(0, len(x), 100_000)])
    return (err.mean().item(), err.std().item() / math.sqrt(len(err)),
            ((out - best) ** 2).sum(1).mean().item())

def eps_from_velocity(x, t):
    """ema_v as a noise predictor on the VP path, read at the linear-path
    time with the same alpha / sigma (the same posterior mean)."""
    c = 1 / (vp.alpha(t) + vp.sigma(t))
    t_lin, x_lin = c * vp.sigma(t), c[:, None] * x
    return linear.x0_eps('velocity', ema_v(x_lin, t_lin), x_lin, t_lin)[1]

n = 1_000_000
x0, eps = mix.sample(n), torch.randn(n, 2, device=device)
times = [torch.full((n,), t, device=device) for t in (0.1, 0.5, 0.9)]
times.append(torch.rand(n, device=device))             # t ~ U(0, 1)
print('target, path      t=0.1  t=0.5  t=0.9  t~U(0,1)    s.e.'
      '  train loss   excess')
for name, path, kind, net, losses in (
        ('noise, vp', vp, 'eps', ema_eps, losses_eps),
        ('velocity, linear', linear, 'velocity', ema_v, losses_v)):
    rows = [floor_and_excess(path, kind, net, x0, eps, t) for t in times]
    print(f'{name:16}' + ''.join(f'{r[0]:7.3f}' for r in rows[:3])
          + f'{rows[3][0]:10.3f}{rows[3][1]:8.4f}'
          + f'{losses[-1000:].mean().item():12.3f}{rows[3][2]:9.4f}')
floor, _, gap = floor_and_excess(vp, 'eps', eps_from_velocity, x0, eps,
                                 times[3])
print(f'velocity net read as a noise model on vp: loss {floor + gap:.3f},'
      f' excess {gap:.4f}')
```

```{.python .input #gaussian-paths-the-loss-floor}
%%tab jax
def floor_and_excess(path, kind, net, x0, eps, t):
    """The floor E||target - E[target | x_t]||^2 with its standard error, and
    the network's loss minus the floor, E||net(x_t, t) - E[target | x_t]||^2."""
    x = path.sample(x0, t, eps)
    best = path.target(kind, *oracle(x, path.alpha(t), path.sigma(t)), t)
    err = ((path.target(kind, x0, eps, t) - best) ** 2).sum(1)
    out = jnp.concatenate([net(x[i:i + 100_000], t[i:i + 100_000])  # chunks
                           for i in range(0, len(x), 100_000)])
    return (float(err.mean()), float(err.std()) / math.sqrt(len(err)),
            float(((out - best) ** 2).sum(1).mean()))

def eps_from_velocity(x, t):
    """ema_v as a noise predictor on the VP path, read at the linear-path
    time with the same alpha / sigma (the same posterior mean)."""
    c = 1 / (vp.alpha(t) + vp.sigma(t))
    t_lin, x_lin = c * vp.sigma(t), c[:, None] * x
    return linear.x0_eps('velocity', ema_v(x_lin, t_lin), x_lin, t_lin)[1]

n = 1_000_000
key, k_x0, k_eps, k_t = jax.random.split(key, 4)
x0, eps = mix.sample(k_x0, n), jax.random.normal(k_eps, (n, 2))
times = [jnp.full((n,), t) for t in (0.1, 0.5, 0.9)]
times.append(jax.random.uniform(k_t, (n,)))            # t ~ U(0, 1)
print('target, path      t=0.1  t=0.5  t=0.9  t~U(0,1)    s.e.'
      '  train loss   excess')
for name, path, kind, net, losses in (
        ('noise, vp', vp, 'eps', ema_eps, losses_eps),
        ('velocity, linear', linear, 'velocity', ema_v, losses_v)):
    rows = [floor_and_excess(path, kind, net, x0, eps, t) for t in times]
    print(f'{name:16}' + ''.join(f'{r[0]:7.3f}' for r in rows[:3])
          + f'{rows[3][0]:10.3f}{rows[3][1]:8.4f}'
          + f'{float(losses[-1000:].mean()):12.3f}{rows[3][2]:9.4f}')
floor, _, gap = floor_and_excess(vp, 'eps', eps_from_velocity, x0, eps,
                                 times[3])
print(f'velocity net read as a noise model on vp: loss {floor + gap:.3f},'
      f' excess {gap:.4f}')
```

在 $t = 0.1$ 处的下界与我们的单模态解析估计相差不到 $0.01$。沿路径，两个下界朝相反方向移动：噪声下界在 $t = 0$ 附近最大（那里小噪声与模态内方差无法区分），在 $t = 0.9$ 降到 $0.002$；而速度下界在 $t = 0.9$ 升到 $\approx 9$，随后在 $t = 1$ 稳定到 $\operatorname{tr}\textrm{Cov}[\mathbf{x}_0]$（练习 :exref:`ex_gaussian-paths-loss-floor`）。按 $t \sim U(0, 1)$ 平均后，两个下界相差一个数量级（噪声 $0.54$，速度 $4.9$），原因是目标缩放 $c_t^2$ 以及两条路径的时钟不同。

两个训练好的网络都达到了各自的理论下界：相对于精确 oracle 的均方误差（`excess`）对噪声网络是 $0.0002$，对速度网络是 $0.001$，远低于下界本身的蒙特卡洛标准误。而且，当线性路径的速度网络通过 `eps_from_velocity` 作为 VP 噪声预测器被查询时，它取得与直接在 VP 噪声目标上训练的网络完全相同的损失（$0.540$）与超出量（$0.0002$）。两个网络学到了同一个后验均值。（原始的得分目标 $-\boldsymbol\epsilon/\sigma_t$ 把噪声下界除以 $\sigma_t^2$，并在 $t \to 0$ 时发散，这就是得分网络要用 $\sigma_t^2$ 给 DSM 目标加权、把它化为噪声预测的原因。）把这些学出的场变成样本，是 :numref:`sec_diffusion-integration` 的主题。

## 小结

高斯路径 $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$ 在 $t = 0$ 的干净数据与 $t = 1$ 的高斯噪声之间插值，所有这样的路径共用一个由对数信噪比 $\lambda_t = \log(\alpha_t^2 / \sigma_t^2)$ 给出的标准时钟。在噪声水平间退火化解了单一水平的困境：高噪声水平在平滑后的谷地上建立全局模态权重，低噪声水平则锐化每个模态。回归到逐样本条件目标（$\mathbf{x}_0$、$\boldsymbol\epsilon$、$-\boldsymbol\epsilon/\sigma_t$、$\mathbf{v}$，或 $\dot\alpha_t \mathbf{x}_0 + \dot\sigma_t \boldsymbol\epsilon$）训练网络输出给定 $\mathbf{x}_t$ 时相应的条件期望；由于五种目标都是 $\mathbf{x}_t$ 与 $\hat{\mathbf{x}}_0 = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$ 的仿射函数，一个训练好的预测器就能在任意高斯路径上确定全部五种目标。最后，每个逐样本回归目标都有一个由未观测到的噪声实现带来的正的损失下界 $c_t^2\, \mathbb{E}\operatorname{tr}\textrm{Cov}[\mathbf{x}_0 \mid \mathbf{x}_t]$，因此预测器的精度要用超出该下界的损失来衡量，而不是用原始训练损失。

## 练习

1. **从 $\mathbf{v}$ 到速度。** 在 VP 路径 $t = 0.5$、$\alpha_t = 0.28$、$\sigma_t = 0.96$ 的点 $\mathbf{x} = (0.5, -0.5)$ 上，正文打印了精确的预测 $\hat{\mathbf{v}} = (-0.15, 0.88)$。
    1. 在 VP 路径上 $\alpha_t^2 + \sigma_t^2 = 1$。证明 $\hat{\mathbf{x}}_0 = \alpha_t \mathbf{x} - \sigma_t \hat{\mathbf{v}}$ 与 $\hat{\boldsymbol\epsilon} = \sigma_t \mathbf{x} + \alpha_t \hat{\mathbf{v}}$，并手工复原打印出的 $\hat{\mathbf{x}}_0$ 与 $\hat{\boldsymbol\epsilon}$。把输入四舍五入到两位数字会带来约 $0.01$ 的误差。
    1. 写成 $\alpha_t = \cos\phi_t$、$\sigma_t = \sin\phi_t$。证明速度为 $\mathbf{u}_t = \dot\phi_t\, \mathbf{v}$，从而 $\mathbf{v}$ 是单位角度的速度，并推出余弦路径的因子 $2/\pi$。
    1. 对本章的 VP 路径证明 $\dot\phi_t = \beta(t)\, \alpha_t / (2 \sigma_t)$。在 $t = 0.5$ 处求值，并由 $\hat{\mathbf{v}}$ 复原打印出的速度 $(-0.22, 1.29)$，误差在第一问的舍入范围内。
   :exlabel:`ex_gaussian-paths-v-to-velocity`
1. **速度、噪声与干净点目标。** 在线性路径上，取 $\mathbf{x}_t = (1 - t)\mathbf{x}_0 + t\boldsymbol\epsilon$ 的后验均值。
    1. 证明边际速度既等于 $(\mathbf{x} - \hat{\mathbf{x}}_0)/t$，也等于 $(\hat{\boldsymbol\epsilon} - \mathbf{x})/(1 - t)$。
    1. 由第一问，$\hat{\mathbf{x}}_0$ 的误差传到速度上要除以 $t$，$\hat{\boldsymbol\epsilon}$ 的误差要除以 $1 - t$。在路径的哪一端，每种预测作为速度来源都很差？这如何解释为什么从不在 $\alpha = 0$ 处查询噪声模型？（练习 :exref:`ex_mdl-flow-matching-transport-target-conditioning` 推算余弦路径上所有目标之间的误差传播，见 :numref:`sec_mdl-flow-matching-transport`。）
    1. 证明 $\mathbf{u}_{\boldsymbol\theta} = (\mathbf{x} - \hat{\mathbf{x}}_{0,\boldsymbol\theta})/t$ 的速度损失等于干净点损失 $\mathbb{E}\|\hat{\mathbf{x}}_{0,\boldsymbol\theta} - \mathbf{x}_0\|^2$ 乘以 $1/t^2$，而 $\mathbf{u}_{\boldsymbol\theta} = (\hat{\boldsymbol\epsilon}_{\boldsymbol\theta} - \mathbf{x})/(1 - t)$ 的速度损失等于噪声损失乘以 $1/(1 - t)^2$。相对于这两个未加权损失，流匹配强调哪些时刻？
   :exlabel:`ex_gaussian-paths-prediction-targets`
1. [code] **损失下界。** 使用 `oracle` 与 `floor_and_excess`。
    1. 在 $(0, 1)$ 的网格上画出线性路径速度目标与 VP 路径噪声目标的下界随 $t$ 的变化。各自在哪里最大？打印出的训练损失是 $1{,}000$ 个各含 $512$ 点的小批量的均值；从 `losses_v` 估计它的标准误，并与打印出的训练损失同下界之间的差距比较。
    1. 设 $\boldsymbol\Sigma$ 为混合分布的协方差矩阵，特征值为 $\kappa_1, \kappa_2$。对具有该协方差的高斯数据，证明线性路径在时刻 $t$ 的速度下界为 $\sum_i \kappa_i / \big((1 - t)^2 \kappa_i + t^2\big)$。把这条曲线加到图上，并解释为什么它不可能低于混合分布的下界。为什么两个下界在路径两端一致？
    1. 得分目标 $-\boldsymbol\epsilon/\sigma_t$ 的下界是噪声目标下界除以 $\sigma_t^2$。在 VP 路径的 $t = 0.01$、$0.1$ 和 $0.5$ 处求值，并解释为什么没人用 $t$ 在 $(0, 1)$ 上均匀分布的目标来训练网络。
    1. 噪声模型的训练损失约为速度模型的十分之一。它是更好的模型吗？在 VP 时刻 $t \in \{0.1, 0.5, 0.9\}$ 上，用统一的单位 $\mathbb{E}\|\hat{\mathbf{x}}_0 - \hat{\mathbf{x}}_0^\star\|^2$ 测量每个网络相对于 oracle 的误差，其中 $\hat{\mathbf{x}}_0^\star$ 来自 `oracle`。用 `vp.x0_eps` 转换 `ema_eps`，用 `eps_from_velocity` 再接 $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sigma_t \hat{\boldsymbol\epsilon})/\alpha_t$ 转换 `ema_v`。用正文中的因子 $c_t$ 解释为什么原始损失相差这么大。哪种比较能对两个模型排序：原始损失、相对下界的超出量，还是统一单位下的误差？

    *第 (d) 问改编自 CMU 10-799，[Homework 2](https://kellyyutonghe.github.io/10799S26/assets/pdf/hw2.pdf)（2026 年春季），第 3(a) 题。*
   :exlabel:`ex_gaussian-paths-loss-floor`
1. **高维中的阶梯间距。** ● 设数据是 $\mathbb{R}^d$ 原点处的单个点，于是 $p_{\tilde\sigma} = \mathcal{N}(\mathbf{0}, \tilde\sigma^2 \mathbf{I})$，并设阶梯是公比为 $q = \tilde\sigma_{i-1}/\tilde\sigma_i > 1$ 的等比数列。
    1. 证明对 $\mathbf{x} \sim p_{\tilde\sigma}$，$r = \|\mathbf{x}\|$ 满足 $\mathbb{E}[r^2] = d\tilde\sigma^2$ 与 $\textrm{Var}[r^2] = 2d\tilde\sigma^4$，并得出当 $d$ 很大时 $r$ 近似服从 $\mathcal{N}(\tilde\sigma\sqrt d, \tilde\sigma^2/2)$。
    1. 一条链以 $p_{\tilde\sigma_{i-1}}$ 的样本离开第 $i - 1$ 级，进入第 $i$ 级时的半径以高概率落在 $\tilde\sigma_{i-1}(\sqrt d \pm 3/\sqrt 2)$ 内。证明 $p_{\tilde\sigma_i}$ 在该区间上放置的质量为 $\Phi\big(\sqrt{2d}(q - 1) + 3q\big) - \Phi\big(\sqrt{2d}(q - 1) - 3q\big)$，其中 $\Phi$ 是标准正态分布函数。为什么质量接近零意味着链在这一级的起点处，网络几乎没见过训练输入？
    1. :citet:`Song.Ermon.2020` 选择 $q$ 使这个质量约为一半。在 $d = 3072$（CIFAR-10 图像的维数）处解出 $q$，并数出从 $\tilde\sigma = 50$ 降到 $0.01$ 需要多少级。与他们的 CIFAR-10 模型的 $232$ 级比较。
    1. 最高一级还必须足够粗，才能合并各模态。位于 $\pm\mu$、方差为 $v$ 的两个等高高斯分量恰在 $\mu^2 \le v$ 时为单峰（练习 :exref:`ex_mdl-fokker-planck-probability-flow-mode-merging`，见 :numref:`sec_mdl-fokker-planck-probability-flow`）。对混合分布中较低的两个模态使用这个判据，估计它们合并的噪声水平，并与阶梯最高一级的 $3$ 比较。
   :exlabel:`ex_gaussian-paths-ladder-spacing`

:begin_tab:`pytorch`
5. [code] **精确最优解会记忆。** 有限训练集本身就是一个分布，即点质量的混合，其精确速度场是已知的。:citet:`Bertrand.Gagneux.Massias.ea.2025` 以沿着这个场从噪声出发能复现训练点为出发点，追问训练出的网络为何反而能泛化。
    1. 从混合分布抽取 $64$ 个点，用 `regression_loss(linear, 'velocity')` 在只从这些点抽取的批次上训练 `TimeMLP(256, 3)`。
    1. `d2l.GaussianMixture(points.tolist(), [1/64] * 64, 0.0)` 是经验分布（还要传入 `device`），它的 `velocity` 方法在 $t > 0$ 时就是精确场。让这个场和训练好的网络都从同样的 $2{,}000$ 个标准高斯起点出发，走 $100$ 步直线 $\mathbf{x} \leftarrow \mathbf{x} - \mathbf{u}_t(\mathbf{x})/100$，在 $t = 1, 0.99, \ldots, 0.01$ 处进行。对两组样本都画出到最近训练点距离的直方图。
    1. 哪个场复现了训练集，哪个产生了新点？Bertrand 等人认为，回归目标中的噪声并不是网络泛化的原因。用 $1{,}024$ 个训练点重复前两问，描述两个直方图如何变化。
   :exlabel:`ex_gaussian-paths-memorization`
:end_tab:

:begin_tab:`jax`
5. [code] **精确最优解会记忆。** 有限训练集本身就是一个分布，即点质量的混合，其精确速度场是已知的。:citet:`Bertrand.Gagneux.Massias.ea.2025` 以沿着这个场从噪声出发能复现训练点为出发点，追问训练出的网络为何反而能泛化。
    1. 从混合分布抽取 $64$ 个点，用 `regression_loss(linear, 'velocity')` 在只从这些点抽取的批次上训练 `TimeMLP(256, 3)`。
    1. `d2l.GaussianMixture(points.tolist(), [1/64] * 64, 0.0)` 是经验分布，它的 `velocity` 方法在 $t > 0$ 时就是精确场。让这个场和训练好的网络都从同样的 $2{,}000$ 个标准高斯起点出发，走 $100$ 步直线 $\mathbf{x} \leftarrow \mathbf{x} - \mathbf{u}_t(\mathbf{x})/100$，在 $t = 1, 0.99, \ldots, 0.01$ 处进行。对两组样本都画出到最近训练点距离的直方图。
    1. 哪个场复现了训练集，哪个产生了新点？Bertrand 等人认为，回归目标中的噪声并不是网络泛化的原因。用 $1{,}024$ 个训练点重复前两问，描述两个直方图如何变化。
   :exlabel:`ex_gaussian-paths-memorization`
:end_tab:

[Discussions](https://d2l.discourse.group/t/36888)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §17.2]{.kicker}

高斯概率路径：扩散与流匹配<br>**VP、线性与余弦调度 · log-SNR 时钟 · 退火 Langevin 阶梯 · 条件流匹配 · 目标词典 · 损失下界**
:::
:::

::: {.slide title="为什么需要噪声水平的连续统"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **高噪声（$\sigma \gg s$）决定全局权重：** 当高斯模糊填满模态间 $10\text{--}12$ nat 的谷地时，轨迹建立起真实的 $0.5 / 0.3 / 0.2$ 模态比例。
- **低噪声（$\sigma \ll s$）决定局部几何：** 当 $\sigma \to 0$ 时，$\nabla\log p_\sigma \to \nabla\log p$，把点紧紧拉进各模态中心。
- **统一的连续路径：** 在 $t \in [0, 1]$ 上插值 $\mathbf{x}_t = \alpha_t\mathbf{x}_0 + \sigma_t\boldsymbol\epsilon$，并用**一个以时间为条件的网络**跨所有尺度训练。
:::

::: {.col .fig .big}
@fig:ch17-diff-continuum-scales
:::
:::
:::

::: {.slide title="在精确得分上做退火 Langevin 动力学"}
[训练前的概念验证]{.kicker}

在训练任何网络之前，我们用精确混合得分 $\nabla \log p_{\tilde\sigma}$ 沿十个噪声水平 $\tilde\sigma_i \in [3.0, 0.05]$ 的几何阶梯（每级 $100$ 步，步长 $h_i = 0.1\tilde\sigma_i^2$）检验多尺度退火：

::: {.cols .vc}
::: {.col}
- **单一细水平（在 $\tilde\sigma = 0.05$ 上 $1{,}000$ 步）：** 链被困在初始模态中，给出 $\approx [0.33, 0.33, 0.33]$ 的相等权重。
- **十个退火水平（$10 \times 100$ 步）：** 粗水平跨越平滑后的谷地混合，细水平锐化每个模态，在 $\pm 0.03$ 内恢复 $[0.50, 0.30, 0.20]$，离群点 $\approx 1.5\%$。
- **为什么从阶梯走向连续路径：** 在高维中手工调节离散水平 $\tilde\sigma_i$ 与步长 $h_i$ 很脆弱；连续路径 $t \in [0, 1]$ 用光滑的 ODE 或 SDE 取代阶梯。
:::

::: {.col .fig}
@!gaussian-paths-annealing-through-noise-levels
:::
:::
:::

::: {.slide title="高斯概率路径：VE、VP 与线性"}
[前向插值调度]{.kicker}

方差爆炸（VE）路径 $\tilde{\mathbf{x}}_t = \mathbf{x}_0 + \sigma_t\boldsymbol\epsilon$ 让输入的范数增长五十倍，而现代调度则在噪声 $\sigma_t$ 增大时缩小信号系数 $\alpha_t$，使输入保持 $O(1)$：

::: {.cols .vc}
::: {.col}
$$\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon, \qquad t \in [0, 1]$$

- **方差保持（VP / DDPM）：** 通过线性噪声速率 $\beta(t) = 0.1 + 19.9t$ 强制 $\alpha_t^2 + \sigma_t^2 = 1$：
  $$\bar\alpha_t = \alpha_t^2 = \exp\!\Big(-\int_0^t \beta(r)\,dr\Big)$$
- **线性路径（流匹配 / 整流流）：** 在 $t \in [0, 1]$ 上以恒定速度用直线连接 $\mathbf{x}_0$ 与 $\boldsymbol\epsilon$：$\alpha_t = 1 - t$，$\sigma_t = t$。
:::

::: {.col .fig}
![](../img/mdl-diffusion-paths.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="共用的时钟：对数信噪比"}
[调度之间的等价性]{.kicker}

::: {.cols .vc}
::: {.col}
$$\lambda_t = \log\!\left(\frac{\alpha_t^2}{\sigma_t^2}\right), \qquad c\,\mathbf{x}_t = (1 - t_{\textrm{lin}})\,\mathbf{x}_0 + t_{\textrm{lin}}\,\boldsymbol\epsilon$$

- **精确重缩放到线性路径：** 把 $\mathbf{x}_t = \alpha_t\mathbf{x}_0 + \sigma_t\boldsymbol\epsilon$ 除以 $\alpha_t + \sigma_t$（$c = 1/(\alpha_t + \sigma_t)$），就落到线性路径的 $t_{\textrm{lin}} = \sigma_t/(\alpha_t + \sigma_t)$ 处，且 log-SNR $\lambda_t$ 相同。
- **调度即时间重参数化：** 所有高斯路径走的是由 $\lambda \in (-\infty, +\infty)$ 索引的同一族分布，只有时钟速度不同。
:::

::: {.col .fig}
@fig:ch17-diff-log-snr-clock
:::
:::
:::

::: {.slide title="用代码比较 VP、线性与余弦时钟"}
[调度的节奏]{.kicker}

在 $t \in \{0.1, 0.5, 0.9\}$ 上求值 `GaussianPath.vp()` 与 `GaussianPath.linear()`，可以看出它们在 log-SNR 上分配时间的方式有多不同：

@gaussian-paths-signal-noise-and-the-log-snr-clock-1

::: {.d2l-note}
**为什么 Nichol 与 Dhariwal（2021）引入余弦调度：** 线性 $\beta$ 的 VP 路径在 $t \approx 0.26$ 处穿过 $\lambda_t = 0$（信号与噪声相等），有 $74\%$ 的时间处于噪声占主导的区域。**余弦路径** $\alpha_t \approx \cos(\pi t / 2)$ 把 log-SNR 的衰减在 $[0, 1]$ 上分配得均匀得多。
:::
:::

::: {.slide title="DDPM 马尔可夫链就是网格上的 VP 路径"}
[离散时间前向过程]{.kicker}

Ho 等人（2020）把 DDPM 定义为一条 $T$ 步马尔可夫链，每一步用 $\sqrt{1 - \beta_k}$ 缩小状态并注入独立高斯噪声 $\sqrt{\beta_k}\,\boldsymbol\epsilon_k$，$k = 1, \ldots, T$：

::: {.cols .vc}
::: {.col}
$$\mathbf{x}_k = \sqrt{1 - \beta_k}\,\mathbf{x}_{k-1} + \sqrt{\beta_k}\,\boldsymbol\epsilon_k$$

- **闭式 $k$ 步边际：** 因为独立高斯变量的方差相加，$k$ 步复合后裂项相消为从 $\mathbf{x}_0$ 出发的一次抽样，其中 $\bar\alpha_k = \prod_{j=1}^k (1 - \beta_j)$：
  $$\mathbf{x}_k = \sqrt{\bar\alpha_k}\,\mathbf{x}_0 + \sqrt{1 - \bar\alpha_k}\,\boldsymbol\epsilon$$
- **零链训练：** 训练从不模拟 $k$ 个顺序步骤——任意 $\mathbf{x}_k$ 都在 $O(1)$ 时间内从 $(\mathbf{x}_0, \boldsymbol\epsilon)$ 采样得到。
:::

::: {.col .fig}
![](../img/mdl-diffusion-forward-reverse.svg){.nostretch width=100%}

@!gaussian-paths-the-chain-view-1
:::
:::
:::

::: {.slide title="条件速度与边际速度场"}
[流匹配的表述]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{u}_t(\mathbf{x}) = \mathbb{E}\big[\dot\alpha_t \mathbf{x}_0 + \dot\sigma_t \boldsymbol\epsilon \,\big|\, \mathbf{x}_t = \mathbf{x}\big] = \dot\alpha_t \hat{\mathbf{x}}_0(\mathbf{x}) + \dot\sigma_t \hat{\boldsymbol\epsilon}(\mathbf{x})$$

- **条件速度 $\dot{\mathbf{x}}_t = \dot\alpha_t\mathbf{x}_0 + \dot\sigma_t\boldsymbol\epsilon$：** 单个配对的速度（在线性路径上为 $\boldsymbol\epsilon - \mathbf{x}_0$）；不同配对的弦在空间各处相交。
- **边际速度场 $\mathbf{u}_t(\mathbf{x})$：** 所有经过 $(\mathbf{x}, t)$ 的轨迹的后验平均速度，定义了一个输运 $p_t$ 的单值向量场。
:::

::: {.col .fig}
@fig:ch17-diff-cond-vs-marg-vel
:::
:::
:::

::: {.slide title="可视化条件场与边际场"}
[二维混合分布上的几何蓝图]{.kicker}

在我们的三模态混合分布上，单点条件路径 $p_t(\mathbf{x} \mid \mathbf{x}_0)$ 与完整的边际速度场 $\mathbf{u}_t(\mathbf{x})$ 都能闭式画出：

::: {.cols .vc}
::: {.col}
- **(a) 条件路径：** 以 $\alpha_t\mathbf{x}_0$ 为圆心、半径为 $2\sigma_t$ 的逐次扩大的圆，对应单个数据点 $\mathbf{x}_0$。
- **(b) 边际密度 $p_t$：** 当 $t$ 从 $0$ 走到 $1$，三个尖锐的模态合并为一个单位高斯 $\mathcal{N}(\mathbf{0}, \mathbf{I})$。
- **(c) 条件场 $-(\mathbf{x} - \mathbf{x}_0)/t$：** 笔直指向那一个训练样本 $\mathbf{x}_0$。
- **(d) 边际场 $-\mathbf{u}_t(\mathbf{x})$：** 按 $p(\mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x})$ 对所有可能的干净点加权平均，平滑地指向三个模态。
:::

::: {.col .fig}
![](../img/mdl-diffusion-blueprint.svg){.nostretch width=70%}
:::
:::
:::

::: {.slide title="条件流匹配（CFM）回归"}
[无需边际场的训练]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbb{E}_{t, \mathbf{x}_0, \boldsymbol\epsilon}\big[\|\mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t) - (\dot\alpha_t \mathbf{x}_0 + \dot\sigma_t \boldsymbol\epsilon)\|^2\big] = \mathbb{E}_{t, \mathbf{x}_t}\big[\|\mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t) - \mathbf{u}_t(\mathbf{x}_t)\|^2\big] + C$$

- **条件流匹配恒等式（Lipman 等人，2022）：** 以 $\mathbf{x}_t$ 为条件把损失拆成边际场误差加上一个与 $\boldsymbol\theta$ 无关的方差下界 $C$。
- **相同的梯度：** 因为 $\nabla_{\boldsymbol\theta} C = \mathbf{0}$，在随机配对 $(\mathbf{x}_0, \boldsymbol\epsilon)$ 上的 SGD 与回归到未知的 oracle $\mathbf{u}_t(\mathbf{x}_t)$ 具有完全相同的期望梯度。
:::

::: {.col .fig}
@fig:ch17-diff-cfm-identity
:::
:::
:::

::: {.slide title="用五行代码实现速度网络"}
[实现与收敛]{.kicker}

在线性路径上训练 `TimeMLP(256, 3)`，每批抽取 $512$ 个新的混合点、均匀时间 $t \sim U(0, 1)$ 以及噪声 $\boldsymbol\epsilon \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$，共 $40{,}000$ 步 Adam：

::: {.cols .vc}
::: {.col}
- **逐样本目标：** 在线性路径上，`path.target('velocity', x0, eps, t)` 就是 `eps - x0`。
- **正弦时间特征：** `TimeMLP` 用从 $1$ 到 $64\,\text{rad}$ 的几何频率嵌入 $t \in [0, 1]$，使相近的噪声水平仍可区分。
- **为什么损失在 $4.9$ 附近趋于平台？** 训练曲线迅速下降后停在远高于零的地方——不是训练停滞，而是因为不可约的方差下界 $C$。
:::

::: {.col .fig}
@!gaussian-paths-conditional-targets-and-marginal-fields
:::
:::
:::

::: {.slide title="目标词典：一个 oracle 的五种视角"}
[得分、噪声、干净点、v 与速度]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{x}_t = \alpha_t \hat{\mathbf{x}}_0(\mathbf{x}_t) + \sigma_t \hat{\boldsymbol\epsilon}(\mathbf{x}_t)$$

- **一个后验 oracle，五个坐标：** 因为条件期望是线性的，后验均值 $\hat{\mathbf{x}}_0 = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$ 与 $\hat{\boldsymbol\epsilon} = \mathbb{E}[\boldsymbol\epsilon \mid \mathbf{x}_t]$ 决定全部五种目标：
  - **得分：** $\nabla\log p_t(\mathbf{x}_t) = -\hat{\boldsymbol\epsilon}/\sigma_t$
  - **角速度：** $\hat{\mathbf{v}} = \alpha_t\hat{\boldsymbol\epsilon} - \sigma_t\hat{\mathbf{x}}_0$
  - **边际速度：** $\mathbf{u}_t = \dot\alpha_t\hat{\mathbf{x}}_0 + \dot\sigma_t\hat{\boldsymbol\epsilon}$
:::

::: {.col .fig}
@fig:ch17-diff-target-dictionary
:::
:::
:::

::: {.slide title="跨路径的得分--速度恒等式"}
[连接得分模型与流匹配]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{u}_t(\mathbf{x}) = \frac{\dot\alpha_t}{\alpha_t}\,\mathbf{x} - \Big(\sigma_t\dot\sigma_t - \sigma_t^2\frac{\dot\alpha_t}{\alpha_t}\Big)\nabla_{\mathbf{x}} \log p_t(\mathbf{x})$$

- **Linear path ($\alpha_t = 1 - t, \sigma_t = t$):** $\mathbf{u}_t(\mathbf{x}) = \hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}_0 = -\frac{\mathbf{x} + t\nabla\log p_t(\mathbf{x})}{1 - t}$.
- **VP path ($\alpha_t^2 + \sigma_t^2 = 1$):** $\mathbf{u}_t(\mathbf{x}) = -\frac{1}{2}\beta(t)\big(\mathbf{x} + \nabla\log p_t(\mathbf{x})\big)$.
- **要点：** 流匹配速度网络与基于得分的扩散模型在不同坐标下学习的是完全相同的对象。
:::

::: {.col .fig}
@fig:ch17-diff-score-velocity-id
:::
:::
:::

::: {.slide title="在单个点上验证目标词典"}
[用代码做跨路径转换]{.kicker}

在 VP 路径 $t = 0.5$（$\alpha_t = 0.28, \sigma_t = 0.96$）的 $\mathbf{x} = (0.5, -0.5)$ 处，我们向精确混合分布的 `oracle` 查询全部五种目标，并把该点转换到线性路径上：

@!gaussian-paths-four-targets-one-oracle-3
:::

::: {.slide title="实际的条件数：哪个目标适合哪条路径？"}
[数值与权重差异]{.kicker}

::: {.cols .vc}
::: {.col}
- **纯噪声处的除零奇点（$\alpha_1 = 0$）：** 噪声预测（`eps`）要重建 $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sigma_t\hat{\boldsymbol\epsilon})/\alpha_t$，在恰好到达纯噪声的调度上除以 $\alpha_t \to 0$（因此 `eps` 需要 $\alpha_1 \approx 0.007 > 0$ 的 VP）。
- **条件良好的速度与 $\mathbf{v}$ 预测：** 线性速度（$\hat{\mathbf{x}}_0 = \mathbf{x}_t - t\hat{\mathbf{u}}$）与余弦 $\mathbf{v}$ 预测（$\hat{\mathbf{x}}_0 = \alpha_t\mathbf{x}_t - \sigma_t\hat{\mathbf{v}}$）无需除以 $\alpha_t$ 就能重建 $\hat{\mathbf{x}}_0$。
:::

::: {.col .fig .big}
@fig:ch17-diff-target-conditioning
:::
:::
:::

::: {.slide title="DDPM 简单损失与得分匹配权重的对比"}
[历史上的统一]{.kicker}

每一个里程碑式的生成扩散家族，都对应于选择一条路径、词典中的一个目标以及一种时间权重：

| 生成模型家族 | 前向路径 | 回归目标 | 与去噪得分匹配的关系 |
| :--- | :--- | :--- | :--- |
| **NCSN**（Song 与 Ermon，2019） | VE（$\alpha_t = 1$, $\tilde\sigma_i$） | 得分 $-\boldsymbol\epsilon/\tilde\sigma_i$ | 以 $\tilde\sigma_i^2$ 加权，使损失变为 $\mathbb{E}\|\tilde\sigma_i\mathbf{s}_{\boldsymbol\theta} + \boldsymbol\epsilon\|^2$ |
| **DDPM**（Ho 等人，2020） | VP（$\alpha_t^2 + \sigma_t^2 = 1$） | 噪声 $\boldsymbol\epsilon$ | $L_{\textrm{simple}} = \mathbb{E}\|\boldsymbol\epsilon - \boldsymbol\epsilon_{\boldsymbol\theta}(\mathbf{x}_t, t)\|^2 = \mathbb{E}\big[\sigma_t^2\|\mathbf{s}_{\boldsymbol\theta} + \boldsymbol\epsilon/\sigma_t\|^2\big]$ |
| **$\mathbf{v}$ 预测**（Salimans 与 Ho，2022） | 余弦 VP（$\cos\frac{\pi t}{2}$） | 角速度 $\mathbf{v} = \alpha_t\boldsymbol\epsilon - \sigma_t\mathbf{x}_0$ | 等于 $(2/\pi)\,\mathbf{u}_t$；在 $\alpha_1 = 0$ 处条件良好 |
| **流匹配**（Lipman 等人，2022） | 线性（$1 - t$, $t$） | 速度 $\boldsymbol\epsilon - \mathbf{x}_0$ | 等于 $\frac{1}{(1-t)^2}\|\hat{\boldsymbol\epsilon} - \boldsymbol\epsilon\|^2$；沿直线路径速度恒定 |
:::

::: {.slide title="跨目标与时刻的解析损失下界"}
[为什么训练损失永远达不到零]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathrm{floor}(t) = c_t^2\,\mathbb{E}\big[\operatorname{tr}\mathrm{Cov}[\mathbf{x}_0 \mid \mathbf{x}_t]\big]$$

- **固定 $\mathbf{x}_t$ 时每个目标都是 $c_t\mathbf{x}_0 + f(\mathbf{x}_t)$：** 因此每个目标的不可约损失下界都是 $c_t^2$ 乘以后验协方差的迹。
- **解释 $9\times$ 的平台差距（$4.91$ 对 $0.54$）：** 线性速度（$c_t = -1/t$）在 $\approx 4.91$ 处进入平台，VP 噪声（$c_t = -\alpha_t/\sigma_t$）在 $\approx 0.54$ 处：目标被不同的 $c_t^2$ 缩放，两条路径跑在不同的时钟上。
:::

::: {.col .fig}
@fig:ch17-diff-loss-floors
:::
:::
:::

::: {.slide title="测量超出精确 oracle 下界的损失"}
[验证跨路径等价性]{.kicker}

用 $10^6$ 次蒙特卡洛抽样，我们把训练好的线性速度网络（`ema_v`）与 VP 噪声网络（`ema_eps`）的损失分解为精确 oracle 下界加上网络的超出误差 $\mathbb{E}\|\text{net} - \text{oracle}\|^2$：

@!gaussian-paths-the-loss-floor

::: {.d2l-note}
**两个网络学到的是完全相同的后验均值：** 它们相对于 oracle 的超出误差 $\le 0.001$（小于蒙特卡洛标准误），而通过 `eps_from_velocity` 把线性路径速度网络当作 VP 噪声预测器查询时，与 `ema_eps` 吻合到小数点后四位（损失 $0.540$，超出量 $0.0002$）。
:::
:::

::: {.slide title="陷阱：跨目标比较原始训练损失"}
[实用诊断]{.kicker}

由于损失下界随 $c_t^2$ 缩放，扩散与流匹配中的原始训练损失带有三个反直觉的诊断陷阱：

- **陷阱 1：高平台 $\neq$ 欠拟合：** 平台在 $4.9$ 的流匹配速度损失与平台在 $0.54$ 的 DDPM 噪声损失，*都*在贝叶斯最优 oracle 的 $0.001$ 以内。
- **陷阱 2：原始损失更低 $\neq$ 模型更好：** $4.9$ 与 $0.54$ 之间的 $9\times$ 差异来自放大因子 $c_t^2$（$1/t^2$ 对 $\alpha_t^2/\sigma_t^2$）以及两条路径的不同时钟。在不同目标或调度上训练的模型，必须在**统一目标单位**下比较（比如在匹配的 log-SNR $\lambda$ 处比较 $\mathbb{E}\|\hat{\mathbf{x}}_0 - \mathbf{x}_0\|^2$），或者按样本质量比较。
- **陷阱 3：有限数据集的记忆：** 在含 $N$ 个点的小数据集上，经验最优解是 $N$ 个狄拉克 δ 质量的精确后验均值，它逐字记住训练样本（练习 17.2.5）；神经网络之所以能泛化，是因为架构的归纳偏置在空间上平滑了速度场。
:::

::: {.slide title="概念检查：对数信噪比时钟与目标转换"}
[检查你的理解]{.kicker}

检验你对高斯概率路径与目标词典的掌握：

1. **半信号半噪时刻（$\lambda_t = 0$）：** 在线性路径上，与在 $\log \bar\alpha_t = -(0.1t + 9.95t^2)$ 的 VP 路径上，什么时刻 $t \in [0, 1]$ 信号方差等于噪声方差（$\alpha_t^2 = \sigma_t^2$，即 $\lambda_t = 0$）？
2. **跨路径重缩放：** 在 $t = 0.5$ 时，VP 路径有 $\alpha_{0.5} = 0.28$、$\sigma_{0.5} = 0.96$。哪个线性路径时刻 $t_{\textrm{lin}}$ 具有相同的 log-SNR？VP 点 $\mathbf{x}_{0.5}$ 要乘以什么标量 $c$ 才能落到线性路径上？
3. **端点噪声下界：** 在二维混合分布（$d = 2$）上，为什么 VP 噪声预测下界在 $t \to 0$ 时趋近 $2$、在 $t \to 1$ 时趋近 $0$？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **线性：** $1 - t = t \implies \mathbf{t = 0.50}$。**VP：** $\bar\alpha_t = 0.5 \implies 0.1t + 9.95t^2 = \log 2 \approx 0.693 \implies \mathbf{t \approx 0.26}$（VP 有 $74\%$ 的时间处于噪声主导区域）。
2. **匹配的线性时刻：** $t_{\textrm{lin}} = \frac{\sigma}{\alpha + \sigma} = \frac{0.96}{0.28 + 0.96} \approx \mathbf{0.773}$，重缩放因子 $c = \frac{1}{\alpha + \sigma} = \frac{1}{1.24} \approx \mathbf{0.806}$。
3. 当 $t \to 1$ 时，$\mathbf{x}_t \approx \boldsymbol\epsilon$，因此 $\boldsymbol\epsilon$ 几乎完全已知（$\text{floor} \to \mathbf{0}$）。当 $t \to 0$ 时，微小噪声 $\sigma_t\boldsymbol\epsilon$ 与模态内散布无法区分，所以 $\hat{\boldsymbol\epsilon} \to \mathbf{0}$，$\mathbb{E}\|\boldsymbol\epsilon - \mathbf{0}\|^2 = d = \mathbf{2}$。
:::
:::

::: {.slide title="小结：高斯路径与等价目标"}
[关键要点]{.kicker}

| 概念 / 路径 | 数学定义 | 关键性质 / 不变量 | 在扩散中的实际作用 |
| :--- | :--- | :--- | :--- |
| **方差保持（VP）** | $\mathbf{x}_t = \sqrt{\bar\alpha_t}\mathbf{x}_0 + \sqrt{1 - \bar\alpha_t}\boldsymbol\epsilon$ | $\alpha_t^2 + \sigma_t^2 = 1$；网格上的离散 DDPM 链 | 使单位方差输入保持单位方差；$\alpha_1 \approx 0.007 > 0$ |
| **线性路径（流匹配）** | $\mathbf{x}_t = (1 - t)\mathbf{x}_0 + t\boldsymbol\epsilon$ | 条件路径为直线；速度 $\boldsymbol\epsilon - \mathbf{x}_0$ | 以恒定速度到达精确的纯噪声 $(\alpha_1 = 0, \sigma_1 = 1)$ |
| **对数信噪比时钟** | $\lambda_t = \log(\alpha_t^2 / \sigma_t^2)$ | 从 $+\infty$ 单调降到 $-\infty$ | 通过 $c = 1/(\alpha_t + \sigma_t)$ 对齐所有高斯路径的标准时钟 |
| **条件流匹配** | $\mathbb{E}\big[\|\mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t) - (\dot\alpha_t\mathbf{x}_0 + \dot\sigma_t\boldsymbol\epsilon)\|^2\big]$ | 等于边际误差 $\mathbb{E}\|\mathbf{u}_{\boldsymbol\theta} - \mathbf{u}_t\|^2 + C$ | 从逐样本配对中学习边际速度 $\mathbf{u}_t(\mathbf{x})$ |
| **目标词典** | $\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon}, \nabla \log p_t, \hat{\mathbf{v}}, \mathbf{u}_t$ | 对 $\mathbf{x}_t$ 与 $\hat{\mathbf{x}}_0 = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$ 均为仿射 | 在目标与调度之间转换任何训练好的预测器 |
| **不可约损失下界** | $c_t^2\,\mathbb{E}[\operatorname{tr}\mathrm{Cov}(\mathbf{x}_0 \mid \mathbf{x}_t)]$ | $\approx 0.54$（VP 噪声）对 $\approx 4.9$（线性速度） | 解释高损失平台；按超出下界的量给模型排序 |
:::
