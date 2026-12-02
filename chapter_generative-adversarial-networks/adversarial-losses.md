# GAN 之外的对抗损失
:label:`sec_gan_beyond`

在预测房价这类单个标量时，最小化均方误差（$L_2$ 损失）是标准做法。在条件图像生成问题中，例如超分辨率（把低分辨率缩略图 $c$ 映射为高分辨率图像 $x$）或草图到照片的翻译（pix2pix，:citet:`Isola.Zhu.Zhou.ea.2017`），逐像素的 $L_2$ 和 $L_1$ 回归损失会产生模糊的输出。许多不同的高分辨率纹理对应同一个低分辨率输入，而最小化逐像素平方误差会迫使网络输出它们的条件平均值 $\mathbb{E}[x \mid c]$——一种不属于任何一张合理清晰图像的模糊。把回归损失与判别器 $D(x, c)$ 搭配起来——由它评判输出对于条件 $c$ 是否是一张真实的图像——就能恢复锐利的高频细节。

这一机制解释了为什么尽管扩散模型和流匹配模型（:numref:`chap_diffusion`）已在通用图像合成中取代了独立的 GAN，对抗损失仍然被广泛使用。学习得到的判别器仍在训练从多步扩散模型蒸馏而来的一步生成器、潜扩散模型所依赖的图像自编码器（分词器），以及从频谱图重建语音波形的神经音频声码器。下文中，我们将在一个极简的双峰回归问题上分析条件均值的平均效应，说明为什么在没有判别器的情况下从高噪声去噪教师做一步蒸馏会坍缩到条件均值，并总结对抗损失在现代生成式流水线中的用武之地。

```{.python .input #adversarial-losses-adversarial-losses-beyond-gans}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #adversarial-losses-adversarial-losses-beyond-gans}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 条件均值与多峰目标

### 条件均值分解

设 $g(c)$ 是给定条件 $c$ 时对 $x$ 的确定性预测器，并令 $\mu(c) = \mathbb{E}[x \mid c]$ 表示条件均值。在 $\mathbb{E}[\|x - g(c)\|^2]$ 中加减 $\mu(c)$ 即可消去交叉项 $2\,\mathbb{E}[\langle x - \mu(c), \mu(c) - g(c) \rangle] = 0$（在给定 $c$ 下由迭代期望可得），得到正交分解：

$$
\begin{aligned}
\mathbb{E}\big[(x - g(c))^2\big]
&= \mathbb{E}\big[(x - \mu(c))^2\big] + \mathbb{E}\big[(\mu(c) - g(c))^2\big].
\end{aligned}
$$
:eqlabel:`eq_beyond_condmean`

第一项是不可约减的条件方差 $\operatorname{Var}(x \mid c)$，第二项是 $g(c)$ 与 $\mu(c)$ 之间的平方距离。因此，平方误差被条件均值 $g^\star(c) = \mu(c)$ 唯一地最小化。当 $p(x \mid c)$ 单峰且集中时，$\mu(c)$ 是一个有代表性的目标；当 $p(x \mid c)$ 多峰时，$\mu(c)$ 会落在各峰之间低密度区域。把 $L_2$ 换成 $L_1$ 损失 $\mathbb{E}[|x - g(c)|]$ 只是把条件均值换成逐坐标的条件中位数（练习 :exref:`ex_adversarial-losses-mean-and-median`），它同样落在对称双峰分布的支撑之外。

### 一个双峰双带基准
:label:`subsec_gan_beyond_capacity`

考虑一个一维条件分布，其中 $c \sim \textrm{Uniform}[-1, 1]$，并由被一条空走廊隔开的两个平行数据带：

$$
\begin{aligned}
x &= c + b + 0.05\,\xi, \\
b &\in \{-1, +1\} \textrm{ with probability } \tfrac12 \textrm{ each},
\quad \xi \sim \mathcal{N}(0, 1).
\end{aligned}
$$
:eqlabel:`eq_beyond_twoband`

条件均值 $\mu(c) = c$ 沿着带 $x = c \pm 1$ 之间的空走廊延伸，达到 $\mathbb{E}[(x - \mu(c))^2] = 1 + 0.05^2 = 1.0025$。相比之下，一个坚定选择上带的预测器 $g(c) = c + 1$ 的平方误差为 $\tfrac12(0) + \tfrac12(2^2) + 0.05^2 = 2.0025$——是前者的两倍。因此平方误差会惩罚坚定选择有效数据模式的行为。

然而，条件判别器 $D(x, c)$ 估计的是对数密度比（:numref:`sec_gan_conditional`）：

$$
D^\star(x, c) = \log \frac{p(x, c)}{q(x, c)}.
$$

在 $p(x, c) \approx 0$ 的空走廊中，$D^\star(x, c)$ 强烈为负，因此最小化非饱和对抗损失 $-\log \sigma(D(\hat x, c))$ 会把预测器 $\hat x = g(c)$ 逼到某条高密度数据带上。

为了验证这一点，我们从相同的初始权重训练两个完全相同的、带两个隐藏层的 $\tanh$ 多层感知机（`g_mse` 和 `g_adv`）：`g_mse` 最小化平方误差，而 `g_adv` 使用 `d2l.gan_loss_D` 与 `d2l.gan_loss_G`（:numref:`sec_gan_convergence`）对抗一个 leaky-ReLU 判别器 $D(x, c)$ 训练。

```{.python .input #adversarial-losses-the-capacity-argument-1}
%%tab pytorch
def make_bands(n):
    """Draw n pairs (c, x) from the two bands x = c + b + 0.05 xi."""
    c = torch.rand(n, 1) * 2 - 1
    b = torch.randint(0, 2, (n, 1)) * 2.0 - 1.0
    return c, c + b + 0.05 * torch.randn(n, 1)

torch.manual_seed(0)
g_mse = d2l.make_mlp([1, 32, 32, 1], nn.Tanh())
g_adv = d2l.make_mlp([1, 32, 32, 1], nn.Tanh())
g_adv.load_state_dict(g_mse.state_dict())  # both students start alike
D = d2l.make_mlp([2, 32, 32, 1], nn.LeakyReLU(0.2))
c_data, x_data = make_bands(200)  # a data sample for the plot
```

```{.python .input #adversarial-losses-the-capacity-argument-1}
%%tab jax
def make_bands(key, n):
    """Draw n pairs (c, x) from the two bands x = c + b + 0.05 xi."""
    k_c, k_b, k_xi = jax.random.split(key, 3)
    c = jax.random.uniform(k_c, (n, 1), minval=-1, maxval=1)
    b = jax.random.rademacher(k_b, (n, 1), dtype=jnp.float32)
    return c, c + b + 0.05 * jax.random.normal(k_xi, (n, 1))

rngs = nnx.Rngs(0)
g_mse = d2l.make_mlp([1, 32, 32, 1], nnx.tanh, rngs=rngs)
g_adv = nnx.clone(g_mse)  # both students start alike
D = d2l.make_mlp([2, 32, 32, 1], lambda h: nnx.leaky_relu(h, 0.2), rngs=rngs)
key_mse, key_adv, key_data = jax.random.split(rngs(), 3)
c_data, x_data = make_bands(key_data, 200)  # a data sample for the plot
```

第一个学生用 Adam 最小化平方误差，其学习率沿余弦曲线从 0.01 衰减到零，共 2,000 步。无需实验我们也能知道它的结局：根据 :eqref:`eq_beyond_condmean`，它应当沿着直线 $x = c$ 前进，与每条带相距一个单位。它是第二个学生的对照组。

```{.python .input #adversarial-losses-two-bands-1}
%%tab pytorch
def train_mse(g, num_steps=2000, batch_size=128, lr=0.01):
    opt = torch.optim.Adam(g.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, num_steps)
    for _ in range(num_steps):
        c, x = make_bands(batch_size)  # a fresh batch at every step
        opt.zero_grad()
        ((g(c) - x) ** 2).mean().backward()
        opt.step()
        sched.step()

train_mse(g_mse)
```

```{.python .input #adversarial-losses-two-bands-1}
%%tab jax
@nnx.jit(static_argnums=3)
def mse_step(g, opt, key, batch_size):
    c, x = make_bands(key, batch_size)  # a fresh batch at every step
    opt.update(g, nnx.grad(lambda g_: ((g_(c) - x) ** 2).mean())(g))

def train_mse(g, key, num_steps=2000, batch_size=128, lr=0.01):
    schedule = optax.cosine_decay_schedule(lr, num_steps)
    opt = nnx.Optimizer(g, optax.adam(schedule), wrt=nnx.Param)
    for k in jax.random.split(key, num_steps):
        mse_step(g, opt, k, batch_size)

train_mse(g_mse, key_mse)
```

第二个学生玩的是对数损失博弈，使用 :numref:`sec_gan_convergence` 中的损失 `d2l.gan_loss_D` 和 `d2l.gan_loss_G`。在每一步中，评论器先对真实样本对 $(x, c)$ 与预测样本对 $(\hat x, c)$ 做一步逻辑回归，然后学生针对更新后的评论器在 $-\log \sigma\big(D(\hat x, c)\big)$ 上走一步。预测带着数据的观测噪声进入博弈：$\hat x = g(c) + 0.05\,\xi'$，其中 $\xi' \sim \mathcal{N}(0, 1)$ 是新采样的，所以两个分布的差别在于它们把概率质量放在哪里，而不在于平滑程度。博弈比回归移动得慢，所以这个学生得到 8,000 步；平方误差的学生在 2,000 步后已达到最优，再多的步数也不会改变它。

```{.python .input #adversarial-losses-two-bands-2}
%%tab pytorch
def train_adversarial(g, D, num_steps=8000, batch_size=128):
    opt_G = torch.optim.Adam(g.parameters(), lr=1e-3)
    opt_D = torch.optim.Adam(D.parameters(), lr=2e-3)
    for _ in range(num_steps):
        c, x = make_bands(batch_size)
        x_hat = g(c) + 0.05 * torch.randn(batch_size, 1)  # the data's noise
        real, fake = torch.cat([c, x], 1), torch.cat([c, x_hat], 1)
        opt_D.zero_grad()
        d2l.gan_loss_D(D, real, fake.detach()).backward()
        opt_D.step()
        opt_G.zero_grad()
        d2l.gan_loss_G(D, real, fake).backward()
        opt_G.step()

train_adversarial(g_adv, D)
```

```{.python .input #adversarial-losses-two-bands-2}
%%tab jax
@nnx.jit(static_argnums=5)
def adversarial_step(g, D, opt_G, opt_D, key, batch_size):
    k_data, k_xi = jax.random.split(key)
    c, x = make_bands(k_data, batch_size)
    xi = jax.random.normal(k_xi, (batch_size, 1))  # the data's noise
    real = jnp.concatenate([c, x], 1)
    fake = lambda g_: jnp.concatenate([c, g_(c) + 0.05 * xi], 1)
    loss_D = lambda D_: d2l.gan_loss_D(D_, real, fake(g))
    opt_D.update(D, nnx.grad(loss_D)(D))
    loss_G = lambda g_: d2l.gan_loss_G(D, real, fake(g_))
    opt_G.update(g, nnx.grad(loss_G)(g))

def train_adversarial(g, D, key, num_steps=8000, batch_size=128):
    opt_G = nnx.Optimizer(g, optax.adam(1e-3), wrt=nnx.Param)
    opt_D = nnx.Optimizer(D, optax.adam(2e-3), wrt=nnx.Param)
    for k in jax.random.split(key, num_steps):
        adversarial_step(g, D, opt_G, opt_D, k, batch_size)

train_adversarial(g_adv, D, key_adv)
```

在 201 个输入的网格上，用三个数字概括每个学生：其曲线到较近数据带的平均距离、到条件均值 $x = c$ 的平均距离，以及曲线与两条带距离都超过 0.25 的输入所占比例。

```{.python .input #adversarial-losses-the-capacity-argument-2}
%%tab pytorch
cs = torch.linspace(-1, 1, 201).reshape(-1, 1)
with torch.no_grad():
    curves = {'squared error': g_mse(cs), 'adversarial': g_adv(cs)}
for name, x_hat in curves.items():
    to_band = torch.minimum((x_hat - cs - 1).abs(), (x_hat - cs + 1).abs())
    print(f'{name}: {to_band.mean():.2f} from the nearer band, '
          f'{(x_hat - cs).abs().mean():.2f} from x = c, '
          f'{(to_band > 0.25).float().mean():.0%} off the bands')
```

```{.python .input #adversarial-losses-the-capacity-argument-2}
%%tab jax
cs = jnp.linspace(-1, 1, 201).reshape(-1, 1)
curves = {'squared error': g_mse(cs), 'adversarial': g_adv(cs)}
for name, x_hat in curves.items():
    to_band = jnp.minimum(jnp.abs(x_hat - cs - 1), jnp.abs(x_hat - cs + 1))
    print(f'{name}: {to_band.mean():.2f} from the nearer band, '
          f'{jnp.abs(x_hat - cs).mean():.2f} from x = c, '
          f'{(to_band > 0.25).mean():.0%} off the bands')
```

把 `curves` 中学到的两条曲线画在训练样本
`(c_data, x_data)` 上，并附上虚线表示的条件均值 $x = c$，回归训练与
对抗训练之间的差别便一目了然：

```{.python .input #adversarial-losses-the-capacity-argument-3}
%%tab pytorch, jax
d2l.plot([c_data, cs, cs, cs],
         [x_data, curves['squared error'], curves['adversarial'], cs],
         '$c$', '$x$', ['data', 'squared-error student',
                        'adversarial student', '$x = c$'],
         ylim=(-2.2, 3.6), fmts=('C0.', 'C2-', 'C1-', 'k--'),
         figsize=(5.5, 3.2))
```

与预测一致，平方误差模型 `g_mse` 沿空走廊追踪条件均值 $\mu(c) = c$（与每条带约距一个单位，$100\%$ 的预测都落在带外）。对抗模型 `g_adv` 则坚定选择有效的数据带（平均距最近带只有百分之几，最多只有 $2\%$ 的点穿过走廊）。

注意感知–失真之间根本性的权衡 :cite:`Blau.Michaeli.2017`：即使是理想的随机采样器 $\hat x \sim p(x \mid c)$，其期望平方误差也有 $2\,\operatorname{Var}(x \mid c)$——是模糊的条件均值 $\mu(c)$ 的均方误差的两倍（即 PSNR 低 $3\text{ dB}$）（练习 :exref:`ex_adversarial-losses-perfect-sampler`）。此外，由于确定性函数 $g(c)$ 对每个输入 $c$ 只能输出一个值，要同时覆盖*两条*带就需要在 $c$ 之外再传入一个随机潜变量 $z$：$\hat x = g(c, z)$（练习 :exref:`ex_adversarial-losses-latent-bit`）。

## 扩散蒸馏中的判别器

### 作为条件均值的去噪器

扩散模型和流匹配模型（:numref:`chap_diffusion`）用平方误差训练一个去噪网络，从带噪输入 $x_\tau = x_0 + \tau\xi$（$\xi \sim \mathcal{N}(0, I)$）预测干净数据 $x_0$。根据 :eqref:`eq_beyond_condmean`，最优去噪器计算的是后验条件均值 $\mathbb{E}[x_0 \mid x_\tau]$（:numref:`sec_diffusion-denoising`）。在噪声水平 $\tau$ 很大时，与 $x_\tau$ 相符的干净图像有很多，所以 $\mathbb{E}[x_0 \mid x_\tau]$ 是一个模糊的平均；多步采样器从高噪声出发，经许多小步下降到 $\tau \to 0$，从而避免返回这个平均值。

把多步扩散教师*蒸馏*成快速的一步学生生成器时（:numref:`sec_diffusion-few-step`），一种常见做法是给学生输出 $\hat x$ 加上噪声 $\tau\xi$，并把 $\hat x$ 向冻结教师的去噪估计 $\mathbb{E}[x_0 \mid \hat x + \tau\xi]$ 回归。然而在高噪声 $\tau$ 下，教师的去噪目标本身就是一个条件均值——除非加入对抗评论器，否则它会把一步学生拉回模糊的平均。

### 双带基准上的闭式蒸馏
:label:`subsec_gan_beyond_distillation`

在双带问题 :eqref:`eq_beyond_twoband` 上，噪声水平为 $\tau$ 的精确贝叶斯最优去噪教师具有闭式解。给定带上一点 $b \in \{-1, +1\}$ 的带噪观测 $\tilde x = x + \tau\xi$，有 $\tilde x \mid c, b \sim \mathcal{N}(c + b, \tau^2 + 0.05^2)$。根据贝叶斯法则，$b = +1$ 相对 $b = -1$ 的后验对数几率是 $2(\tilde x - c)/(\tau^2 + 0.05^2)$，由此得到后验平均带中心：

$$
\mathbb{E}[c + b \mid \tilde x, c] \;=\; c + \tanh\Big(\frac{\tilde x - c}{\tau^2 + 0.05^2}\Big).
$$
:eqlabel:`eq_beyond_teacher`

现在为每个学生 $g(c, z)$ 配备一维高斯潜变量 $z \sim \mathcal{N}(0, 1)$，使其有能力覆盖两条带，并在教师噪声水平 $\tau = 2$ 下比较三种训练目标：

1. *仅回归*：最小化 $\|\hat x - \operatorname{stop\_grad}(\text{teacher}(\hat x + \tau\xi, c, \tau))\|^2$。由于 :eqref:`eq_beyond_teacher` 在 $\tilde x$ 处的斜率在 $\tau = 2$ 时至多 $(\tau^2 + 0.05^2)^{-1} \approx \tfrac14 < 1$，偏移量 $u = g(c, z) - c$ 的不动点方程 $u = \mathbb{E}_\xi[\tanh((u + \sqrt{\tau^2 + 0.05^2}\,\xi)/(\tau^2 + 0.05^2))]$ 有唯一的收缩不动点 $u = 0$（即空走廊）。
2. *仅评论器*：用 `d2l.gan_loss_D` 与 `d2l.gan_loss_G` 训练 $g(c, z)$ 对抗条件判别器 $D(x, c)$。
3. *评论器 + 回归*：把对抗损失与教师回归损失等权重相加（如对抗扩散蒸馏 ADD，:citet:`Sauer.Lorenz.Blattmann.ea.2023`）。

```{.python .input #adversarial-losses-distillation-on-two-bands-1}
%%tab pytorch
def teacher(x_tilde, c, tau):
    """Posterior mean of the band center c + b given x_tilde = x + tau xi."""
    return c + torch.tanh((x_tilde - c) / (tau ** 2 + 0.05 ** 2))

def train_student(g, D, lam, tau=2.0, num_steps=4000, batch_size=128):
    """Train g(c, z) on the critic's loss if D is given, plus lam times the
    squared error toward the teacher's estimate at noise level tau."""
    opt_G = torch.optim.Adam(g.parameters(), lr=1e-3)
    if D is not None:
        opt_D = torch.optim.Adam(D.parameters(), lr=2e-3)
    for _ in range(num_steps):
        c, x = make_bands(batch_size)
        z = torch.randn(batch_size, 1)  # the student's latent
        x_hat = g(torch.cat([c, z], 1)) + 0.05 * torch.randn(batch_size, 1)
        real, fake = torch.cat([c, x], 1), torch.cat([c, x_hat], 1)
        loss_G = 0
        if D is not None:
            opt_D.zero_grad()
            d2l.gan_loss_D(D, real, fake.detach()).backward()
            opt_D.step()
            loss_G = d2l.gan_loss_G(D, real, fake)
        with torch.no_grad():  # the teacher's estimate is a fixed target
            target = teacher(x_hat + tau * torch.randn(batch_size, 1), c, tau)
        loss_G = loss_G + lam * ((x_hat - target) ** 2).mean()
        opt_G.zero_grad()
        loss_G.backward()
        opt_G.step()
```

```{.python .input #adversarial-losses-distillation-on-two-bands-1}
%%tab jax
def teacher(x_tilde, c, tau):
    """Posterior mean of the band center c + b given x_tilde = x + tau xi."""
    return c + jnp.tanh((x_tilde - c) / (tau ** 2 + 0.05 ** 2))

@nnx.jit(static_argnums=7)
def student_step(g, D, opt_G, opt_D, key, lam, tau, batch_size):
    k_data, k_z, k_xi, k_tau = jax.random.split(key, 4)
    c, x = make_bands(k_data, batch_size)
    z = jax.random.normal(k_z, (batch_size, 1))  # the student's latent
    xi = jax.random.normal(k_xi, (batch_size, 1))  # the data's noise
    sample = lambda g_: g_(jnp.concatenate([c, z], 1)) + 0.05 * xi
    real = jnp.concatenate([c, x], 1)
    fake = lambda g_: jnp.concatenate([c, sample(g_)], 1)
    if D is not None:
        loss_D = lambda D_: d2l.gan_loss_D(D_, real, fake(g))
        opt_D.update(D, nnx.grad(loss_D)(D))
    noise = tau * jax.random.normal(k_tau, (batch_size, 1))
    def loss_G(g_):
        x_hat = sample(g_)  # the teacher's estimate is a fixed target
        target = jax.lax.stop_gradient(teacher(x_hat + noise, c, tau))
        loss = lam * ((x_hat - target) ** 2).mean()
        if D is not None:
            loss += d2l.gan_loss_G(D, real, fake(g_))
        return loss
    opt_G.update(g, nnx.grad(loss_G)(g))

def train_student(g, D, lam, key, tau=2.0, num_steps=4000, batch_size=128):
    """Train g(c, z) on the critic's loss if D is given, plus lam times the
    squared error toward the teacher's estimate at noise level tau."""
    opt_G = nnx.Optimizer(g, optax.adam(1e-3), wrt=nnx.Param)
    opt_D = (None if D is None
             else nnx.Optimizer(D, optax.adam(2e-3), wrt=nnx.Param))
    for k in jax.random.split(key, num_steps):
        student_step(g, D, opt_G, opt_D, k, lam, tau, batch_size)
```

此时的学生在每个 $c$ 处是输出的一个分布。函数 `band_shares` 在第一个实验的 201 个输入和潜变量的 64 个等距分位数处对其进行求值，返回到较近数据带的平均距离，以及与上带、下带距离都在 0.25 以内的输出份额。

```{.python .input #adversarial-losses-distillation-on-two-bands-2}
%%tab pytorch
def band_shares(g, cs):
    """Mean distance of g(c, z) to the nearer band, and its shares on the
    upper and the lower band, over the inputs cs and 64 quantiles z."""
    zs = torch.special.ndtri((torch.arange(64) + 0.5) / 64)
    c, z = (v.reshape(-1, 1) for v in torch.meshgrid(
        cs.flatten(), zs, indexing='ij'))
    with torch.no_grad():
        u = g(torch.cat([c, z], 1)) - c  # offset from the corridor
    to_band = torch.minimum((u - 1).abs(), (u + 1).abs())
    return (to_band.mean(), ((u - 1).abs() < 0.25).float().mean(),
            ((u + 1).abs() < 0.25).float().mean())
```

```{.python .input #adversarial-losses-distillation-on-two-bands-2}
%%tab jax
def band_shares(g, cs):
    """Mean distance of g(c, z) to the nearer band, and its shares on the
    upper and the lower band, over the inputs cs and 64 quantiles z."""
    zs = jax.scipy.special.ndtri((jnp.arange(64) + 0.5) / 64)
    c, z = (v.reshape(-1, 1) for v in jnp.meshgrid(
        cs.flatten(), zs, indexing='ij'))
    u = g(jnp.concatenate([c, z], 1)) - c  # offset from the corridor
    to_band = jnp.minimum(jnp.abs(u - 1), jnp.abs(u + 1))
    return (to_band.mean(), (jnp.abs(u - 1) < 0.25).mean(),
            (jnp.abs(u + 1) < 0.25).mean())
```

每个学生从三个随机种子分别训练。在同一种子内，三个学生从相同的权重出发并看到相同的数据。

```{.python .input #adversarial-losses-distillation-on-two-bands-3}
%%tab pytorch
students = {'regression': (False, 1.0), 'critic': (True, 0.0),
            'critic + regression': (True, 1.0)}
for name, (has_critic, lam) in students.items():
    for seed in range(3):
        torch.manual_seed(seed)
        g = d2l.make_mlp([2, 32, 32, 1], nn.Tanh())
        D = d2l.make_mlp([2, 32, 32, 1], nn.LeakyReLU(0.2))
        train_student(g, D if has_critic else None, lam)
        dist, upper, lower = band_shares(g, cs)
        print(f'{name}, seed {seed}: {dist:.2f} from the nearer band, '
              f'{upper:.0%} upper, {lower:.0%} lower, '
              f'{1 - upper - lower:.0%} off the bands')
```

```{.python .input #adversarial-losses-distillation-on-two-bands-3}
%%tab jax
students = {'regression': (False, 1.0), 'critic': (True, 0.0),
            'critic + regression': (True, 1.0)}
for name, (has_critic, lam) in students.items():
    for seed in range(3):
        rngs = nnx.Rngs(seed)
        g = d2l.make_mlp([2, 32, 32, 1], nnx.tanh, rngs=rngs)
        D = d2l.make_mlp([2, 32, 32, 1], lambda h: nnx.leaky_relu(h, 0.2),
                         rngs=rngs)
        train_student(g, D if has_critic else None, lam, rngs())
        dist, upper, lower = band_shares(g, cs)
        print(f'{name}, seed {seed}: {dist:.2f} from the nearer band, '
              f'{upper:.0%} upper, {lower:.0%} lower, '
              f'{1 - upper - lower:.0%} off the bands')
```

三个种子的结果证实了不动点分析：

- *向高噪声教师回归*会把 $100\%$ 的输出坍缩进空走廊（与每条带约距一个单位），而无视潜变量 $z$。
- *仅评论器*与*评论器 + 回归*都把 $98\text{--}99\%$ 的输出直接放在两条数据带上（平均距离只有百分之几，始终低于 $0.1$），并通过潜变量 $z$ 把概率质量在上带与下带之间均匀分配（约 $49\% / 49\%$）。由于数据带宽度很窄 $\sigma = 0.05$，最优评论器的恢复斜率（$\delta / 0.05^2 = 400\delta$）轻松压过高噪声教师温和的向内拉力。

### 规模化场景下的蒸馏、自编码器与声码器

这种把回归或感知锚点与对抗判别器组合起来的做法，出现在现代三大类生成系统中：

1. **对抗扩散蒸馏（ADD 与 DMD2）：** ADD :cite:`Sauer.Lorenz.Blattmann.ea.2023` 把去噪教师回归损失与建立在冻结 DINOv2 特征上的判别器相结合来训练一步图像生成器，得到与上面实验相同的排序（仅教师回归会产生模糊图像，而加入判别器后能得到锐利的一步样本）。分布匹配蒸馏（DMD，:citet:`Yin.Gharbi.Zhang.ea.2024`）利用冻结教师分数 $\nabla_x \log p_\tau$ 与假分布扩散模型分数 $\nabla_x \log q_\tau$ 之差来下降 $D_{\textrm{KL}}(q_\tau \,\|\, p_\tau)$。我们之前见过这个差：$\nabla_x \log p_\tau - \nabla_x \log q_\tau = \nabla_x \lambda_\tau$ 是加噪分布之间最优评论器 $\lambda_\tau = \log(p_\tau/q_\tau)$ 的输入梯度。因此 DMD 的生成器更新就是练习 :exref:`ex_gan-generator-weight-divergences` 中无加权（$w = 1$）的反向 KL 更新，只是评论器的斜率由两个分数网络而非判别器提供。由于两个分布都加了噪声，它们的支撑在每个噪声水平 $\tau > 0$ 都重叠，这正是 :numref:`subsec_gan_disjoint_supports` 中的实例噪声。DMD2 :cite:`Yin.Gharbi.Park.ea.2024` �加了针对真实图像的对抗判别器，使一步学生的质量能超过教师。
2. **潜图像自编码器（分词器）：** 潜扩散模型（:numref:`sec_diffusion-latent`）用自编码器（如 VQGAN 或 Stable Diffusion VAE，:citet:`Esser.Rombach.Ommer.2021,Rombach.Blattmann.Lorenz.ea.2022`）把图像压缩到低维潜空间。由于压缩后的潜编码使细粒度的局部纹理欠定，在用逐像素 $L_1/L_2$ 与感知（LPIPS）损失训练解码器之外，还要辅以块级判别器（PatchGAN），以保证清晰的高频纹理。
3. **神经语音声码器：** 文本转语音流水线通常先预测梅尔频谱图（它给出帧级的频率幅值却丢弃相位），再用 HiFi-GAN :cite:`Kong.Kim.Bae.2020` 这类声码器把频谱图反演成音频波形。由于正弦 $\sin(\omega n + \vartheta)$ 在未知相位 $\vartheta \sim \textrm{Uniform}[-a, a]$ 上的期望值在幅度上缩小为 $\sin(a)/a$ 倍（当 $\vartheta \sim \textrm{Uniform}[-\pi, \pi]$ 时完全消失，练习 :exref:`ex_adversarial-losses-phase`），波形回归会坍缩为静音；HiFi-GAN 则把梅尔频谱图 $L_1$ 损失和判别器激活上的特征匹配损失，与多周期、多尺度的波形判别器搭配起来。

## 本章对抗目标的比较
:label:`subsec_gan_beyond_verdict`

:numref:`tab_gan_games` 从三个方面综合了本章研究的六种对抗形式：最优评论器估计什么、它如何为输入打分，以及评论器函数类如何正则化。

:本章所分析对抗目标的总结。
:label:`tab_gan_games`

| 目标 | 最优评论器估计 | 打分规则 | 评论器约束 / 正则化 | 不相交支撑上的行为（最优评论器处） |
|:--|:--|:--|:--|:--|
| 对数损失 / $f$-GAN（:numref:`sec_basic_gan`、:numref:`sec_gan_objectives`） | $\log(p/q)$，或 $f'(p/q)$ | 单样本分类 | 无约束 | 饱和 |
| 铰链损失（:numref:`sec_gan_objectives`） | $\operatorname{sign}\log(p/q)$ | 间隔分类 | 无约束（或谱范数） | 饱和（$\kappa$-Lipschitz 评论器下线性至 $2/\kappa$） |
| MMD（:numref:`sec_gan_objectives`） | 核平滑的 $p - q$（witness） | 均值之差 | RKHS 单位球 | 在核带宽 $s$ 内梯度非零 |
| Wasserstein-1（:numref:`sec_gan_objectives`） | Kantorovich 势函数 | 均值之差 | 1-Lipschitz 球（如 WGAN-GP） | 任意间隔下斜率恒为 1 |
| RpGAN（:numref:`sec_gan_relativistic`） | $\log(p/q) + c$ | 成对 Bradley–Terry 排序 | 无约束 | 饱和 |
| R3GAN：RpGAN + $R_1 + R_2$（:numref:`sec_gan_convergence`） | $\log(p/q)$ 在尺度 $2\sqrt{\gamma}$ 以下低通滤波 | 成对 Bradley–Terry 排序 | 对 $p$ 和 $q$ 的零中心输入梯度惩罚 | 通过带惩罚的网络在间隙间平滑插值 |

与迭代的扩散和流模型（:numref:`chap_diffusion`）相比，对抗生成器提供单次推理和针对欠定逆问题的锐利输出，同时也要权衡四个固有的挑战：(i) 无法显式求似然值，(ii) 需要精心调节梯度惩罚的耦合双网络极小极大动力学，(iii) 对被丢弃模式的内在惩罚较弱（:numref:`subsec_gan_mode_dropping`），以及 (iv) 大规模下可能出现的训练不稳定 :cite:`Brock.Donahue.Simonyan.2019`。下一章（:numref:`chap_diffusion`）将转向扩散模型和流匹配模型，它们用多步迭代去噪取代极小极大训练。

## 小结

最小化平方误差 $\mathbb{E}[\|x - g(c)\|^2]$ 会使预测器趋向条件均值 $\mu(c) = \mathbb{E}[x \mid c]$（:eqref:`eq_beyond_condmean`），只要目标 $x$ 在给定 $c$ 下有歧义，它就会在不同模式间取平均。把预测器与估计 $\log(p(x, c)/q(x, c))$ 的条件判别器 $D(x, c)$ 搭配，会惩罚落在模式之间低密度走廊中的预测，并把输出逼上数据流形，以最多使 MSE 加倍（PSNR 低 $3\text{ dB}$）为代价换取感知上的真实感 :cite:`Blau.Michaeli.2017`。由于扩散去噪器同样计算后验均值 $\mathbb{E}[x_0 \mid x_\tau]$，直接向高噪声去噪器回归来蒸馏一步生成器，会把预测收缩向模糊的平均，除非加入对抗评论器。出于同样的原因，对抗判别器仍是潜图像自编码器、神经语音声码器和一步蒸馏扩散生成器不可或缺的组成部分。

## 练习

1. **理想采样器的感知–失真权衡。** 设 $\hat x \sim p(x \mid c)$ 在给定 $c$ 时与 $x$ 独立抽取，使预测器精确匹配真实条件分布 $p(x \mid c)$ :cite:`Blau.Michaeli.2017`。
    1. 用 :eqref:`eq_beyond_condmean` 证明 $\mathbb{E}\big[(x - \hat x)^2\big] = 2\, \mathbb{E}\big[(x - \mu(c))^2\big]$。相对条件均值 $\mu(c)$，精确采样器会损失多少分贝的 PSNR（$10 \log_{10}(x_{\max}^2 / \text{MSE})$）？
    1. 在双带分布 :eqref:`eq_beyond_twoband` 上，比较精确采样器与 $\mu(c) = c$（$1.0025$）以及单带预测器 $g(c) = c + 1$（$2.0025$）的期望平方误差。三者中哪一个无法被最优评论器 $D(x, c)$ 与真实数据区分开？
    1. 设 $x \sim \mathcal{N}(0, 1)$，$c = x + \tau\xi$，其中 $\xi \sim \mathcal{N}(0, 1)$ 独立。证明确定性线性预测器 $\hat x = c / \sqrt{1 + \tau^2}$ 与 $x$ 的边缘分布 $\mathcal{N}(0, 1)$ 相匹配，并计算在 $\tau \in \{0.1, 1, 10\}$ 时其 MSE 与条件均值 $\mathbb{E}[x \mid c]$ 的 MSE 之比。
   :exlabel:`ex_adversarial-losses-perfect-sampler`

1. [code] **条件均值与条件中位数（$L_2$ 对 $L_1$）。** 最小化绝对误差 $\mathbb{E}[|x - g(c)|]$ 得到满足 $P(x \leq x_{\textrm{med}}(c) \mid c) = \tfrac12$ 的条件中位数 $x_{\textrm{med}}(c)$。
    1. 若 :eqref:`eq_beyond_twoband` 中的偏移 $b$ 以概率 $(\tfrac13, \tfrac13, \tfrac13)$ 或 $(\tfrac14, \tfrac14, \tfrac12)$ 取值 $(-1, 0, +1)$，分别求两种情形下的条件均值与条件中位数，并说明各自是否落在数据带上。
    1. 在先验不对称 $P(b = +1) = r$ 的双带问题上，把条件均值表示为 $r$ 的函数，证明当 $r = \tfrac34$ 时条件中位数落在上带上，并刻画 $r = \tfrac12$ 时走廊 $g(c) - c \in (-1, 1)$ 内的 $L_1$ 风险。
    1. 在 (a) 与 (b) 的设定下用 $L_1$ 损失训练一份 `g_mse` 的副本，并把学到的曲线与你的解析预测相比较。
   :exlabel:`ex_adversarial-losses-mean-and-median`

1. [code] **加入二元潜变量。** ● 为 :numref:`subsec_gan_beyond_capacity` 中的学生增配一个独立的均匀二元潜变量 $z \in \{-1, +1\}$，使得 $\hat x = g(c, z)$，而评论器仍对 $(x, c)$ 样本对打分。
    1. 用平方误差训练一个学生，用对抗方式训练另一个学生，并检查 $z = -1$ 与 $z = +1$ 分别映射到哪条带。为什么平方误差学生会忽略 $z$？
    1. 隐式最大似然估计（IMLE，:citet:`Li.Malik.2018`）在没有评论器的情况下最小化 $\mathbb{E}_{(c, x)}[\min_{z \in \{-1, +1\}} (g(c, z) - x)^2]$。用该损失训练一个学生，并解释为什么对每个数据点取关于 $z$ 的最小值会迫使两个潜状态覆盖不同的带。
   :exlabel:`ex_adversarial-losses-latent-bit`

1. **直接判别式优化（DDO）。** DDO :cite:`Zheng.Chen.Chen.ea.2025` 直接把评论器参数化为对数似然比 $D_\theta(x) = \log(q_\theta(x) / q_{\textrm{ref}}(x))$，从 $\theta = \theta_{\textrm{ref}}$ 出发最小化逻辑判别损失 $J(\theta) = -\mathbb{E}_{x \sim p}[\log \sigma(D_\theta(x))] - \mathbb{E}_{x \sim q_{\textrm{ref}}}[\log \sigma(-D_\theta(x))]$，从而对似然模型 $q_\theta$ 相对冻结的参考副本 $q_{\textrm{ref}}$ 进行微调。
    1. 证明若 $q_\theta = p$，则 $D_\theta(x)$ 等于 $p$ 与 $q_{\textrm{ref}}$ 之间的最优评论器 $D^\star(x)$。
    1. 利用 $\mathbb{E}_{x \sim q_\theta}[\nabla_\theta \log q_\theta(x)] = 0$，证明在初始化时（$\theta = \theta_{\textrm{ref}}$，此时 $D_\theta(x) = 0$），梯度 $\nabla_\theta J(\theta)$ 等于负对数似然梯度 $-\nabla_\theta \mathbb{E}_{x \sim p}[\log q_\theta(x)]$ 的 $\tfrac12$ 倍。
   :exlabel:`ex_adversarial-losses-ddo-plays-log-loss`

1. **语音声码器中的相位模糊与波形平均。** 把长度为 $N$ 的单个音频帧建模为正弦 $x_n = \sin(\omega n + \vartheta)$（$n = 0, \ldots, N - 1$），其中频率 $\omega$ 可由频谱图得知，而相位 $\vartheta \sim \textrm{Uniform}[-a, a]$（$0 < a \leq \pi$）不可观测。
    1. 证明条件均值波形 $\mathbb{E}_\vartheta[x_n] = \frac{\sin a}{a}\sin(\omega n)$ 的幅度被衰减为 $\frac{\sin a}{a}$ 倍（当 $a = \pi$ 时衰减为静音）。
    1. 对 $\omega = 2\pi k / N$（$0 < k < N/2$），证明离散傅里叶变换的幅值 $|\hat x_m|$ 与 $\vartheta$ 无关。
    1. 若相邻两帧以独立相位 $\vartheta_1 \neq \vartheta_2$ 生成，则帧级 DFT 幅值损失在每一帧上各自为零。帧边界处会出现什么伪影？为什么时域波形判别器能检测到它？
   :exlabel:`ex_adversarial-losses-phase`

[Discussions](https://d2l.discourse.group/t/36814)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §16.7]{.kicker}

独立 GAN 之外的对抗损失<br>**条件均值模糊 · 感知–失真权衡 · 扩散蒸馏（ADD 与 DMD2） · VQGAN 块评论器 · HiFi-GAN 语音声码器**
:::
:::

::: {.slide title="逐像素回归为何使多峰目标模糊"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **逐点损失的平均化失效：** 在每个条件 $c$ 对应多个合理输出 $x$ 的任务中（超分辨率、图像修复、频谱图反演），最小化逐像素 $L_2$ 或 $L_1$ 会迫使预测器 $g(c)$ 输出**条件均值**或中位数——一种不属于任何模式的模糊。
- **如今对抗评论器依然不可或缺的场合：** (1) 一步扩散蒸馏（ADD / SDXL-Turbo、DMD2），(2) 潜图像自编码器（VQGAN、Stable Diffusion VAE），(3) 神经语音声码器（HiFi-GAN）。
:::

::: {.col .fig .big}
@fig:ch16-gan-multimodal-blur
:::
:::
:::

::: {.slide title="条件均值的正交分解"}
[L₂ 为何对歧义取平均]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbb{E}\big[(x - g(c))^2\big] = \underbrace{\mathbb{E}\big[(x - \mu(c))^2\big]}_{\mathrm{Var}(x \mid c)} + \underbrace{\mathbb{E}\big[(\mu(c) - g(c))^2\big]}_{\text{minimized at } g(c) = \mu(c)}$$

- **唯一的 $L_2$ 最小值点：** 加减 $\mu(c) = \mathbb{E}[x \mid c]$ 并由迭代期望消去交叉项，逐像素地证明 $g^\star(c) = \mu(c)$。
- **多峰空洞：** 当 $p(x \mid c)$ 为双峰时，条件均值 $\mu(c)$（$L_2$）与条件中位数（$L_1$）都落在模式之间空旷的低密度空洞中。
:::

::: {.col .fig}
@fig:ch16-gan-orth-decomp
:::
:::
:::

::: {.slide title="双峰双带基准"}
[极简解析基准]{.kicker}

::: {.cols .vc}
::: {.col}
$$x = c + b + 0.05\,\xi, \qquad b \in \{-1, +1\}\text{ w.p. }\tfrac{1}{2}$$

- **条件均值 $\mu(c) = c$（空走廊）：** 与每个数据点相距 $20\sigma$，却取得了可能的最小 MSE **$1.0025$**。
- **带上预测器 $g(c) = c + 1$：** 总是落在有效数据上，却付出 **$2.0025$** 的 MSE（大 $2\times$）。
- **对抗评论器 $D(x, c)$：** 惩罚空走廊（$D^\star = \log(p/q) \ll 0$），并把预测推到有效数据带上。
:::

::: {.col .fig}
@fig:ch16-gan-two-bands
:::
:::
:::

::: {.slide title="训练平方误差预测器与对抗预测器" only="pytorch"}
[对照代码实验]{.kicker}

我们从相同的初始权重训练两个完全相同的、带两个隐藏层的 $\tanh$ 多层感知机（`g_mse` 和 `g_adv`，$1 \to 32 \to 32 \to 1$）。`g_adv` 加上数据的观测噪声 $0.05\,\xi'$，并通过 `gan_loss_D` 与 `gan_loss_G` 对抗 leaky-ReLU 评论器 $D(x, c)$ 训练：

::: {.cols}
::: {.col}
@adversarial-losses-two-bands-1
:::

::: {.col}
@adversarial-losses-two-bands-2
:::
:::
:::

::: {.slide title="训练平方误差预测器与对抗预测器" only="jax"}
[对照代码实验]{.kicker}

我们从相同的初始权重训练两个完全相同的、带两个隐藏层的 $\tanh$ 多层感知机（`g_mse` 和 `g_adv`，$1 \to 32 \to 32 \to 1$）。`g_adv` 加上数据的观测噪声 $0.05\,\xi'$，并通过 `gan_loss_D` 与 `gan_loss_G` 对抗 leaky-ReLU 评论器 $D(x, c)$ 训练：

@adversarial-losses-two-bands-1
:::

::: {.slide title="训练平方误差预测器与对抗预测器（续）" only="jax"}
[对照代码实验]{.kicker}

`g_adv` 则对抗评论器训练，每个批次各做一步 `gan_loss_D` 与一步 `gan_loss_G`：

@adversarial-losses-two-bands-2
:::

::: {.slide title="双带结果：走廊与模式抉择"}
[实证验证]{.kicker}

在 $201$ 个输入 $c \in [-1, 1]$ 上评估两个训练好的预测器，证实了我们的解析预测：

::: {.cols .vc}
::: {.col}
@!adversarial-losses-the-capacity-argument-2

- **平方误差学生（`g_mse`）：** 沿空走廊追踪条件均值 $x = c$（与每条带约距一个单位；$100\%$ 的预测落在带外）。
- **对抗学生（`g_adv`）：** 坚定选择有效的数据带（平均距较近带只有百分之几；在连续曲线切换分支处至多 $2\%$ 的点落在带外）。
:::

::: {.col .fig}
@!adversarial-losses-the-capacity-argument-3
:::
:::
:::

::: {.slide title="感知–失真权衡"}
[Blau 与 Michaeli 定理]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbb{E}\big[(x - \hat{x})^2\big] = \mathbb{E}\big[(x - \mu(c))^2\big] + \mathbb{E}\big[(\mu(c) - \hat{x})^2\big] = 2\,\mathbb{E}\big[(x - \mu(c))^2\big]$$

- **MSE 恰为 2 倍：** 对完美匹配条件数据分布（$q = p$）的理想随机采样器 $\hat{x} \sim p(x \mid c)$，其期望平方误差是条件均值 $\mu(c)$ 的 **2 倍**（$2.0050$ 对 $1.0025$）。
- **3 dB PSNR 代价（Blau & Michaeli, 2018）：** 与模糊的条件均值相比，完美的感知真实感天然要付出至多 $10\log_{10} 2 \approx 3.01\text{ dB}$ 的 PSNR。
:::

::: {.col .fig}
@fig:ch16-gan-perception-distortion
:::
:::
:::

::: {.slide title="目标歧义与模型容量"}
[为什么需要潜变量]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 目标歧义（偶然不确定性）：** 由于 $c$ 关于带符号 $b \in \{-1, +1\}$ 携带零比特信息，*任何*确定性函数 $g(c)$，无论宽度或深度如何，都无法在同一个 $c$ 处同时覆盖两条带。
- **2. 模型容量限制：** 即使确定性映射存在（如扩散 ODE），在 $L_2$ 回归下，小型一步网络也会在陡峭跳变间取平均。
- **随机潜变量路由：** 给学生配备 $z \sim \mathcal{N}(0, 1)$ 后，$\hat{x} = g(c, z)$ 可以把 $z > 0$ 与 $z < 0$ 均匀地路由到两条数据带。
:::

::: {.col .fig .big}
@fig:ch16-gan-latent-routing
:::
:::
:::

::: {.slide title="扩散去噪器与一步蒸馏"}
[高噪声教师为何模糊]{.kicker}

::: {.cols .vc}
::: {.col}
$$D_\tau^\star(x_\tau) = \arg\min_g \mathbb{E}\big[\|x_0 - g(x_\tau)\|^2\big] = \mathbb{E}\big[x_0 \mid x_\tau\big]$$

- **低噪声（$\tau \ll 1$）与高噪声（$\tau \gg 1$）：** 低噪声时 $x_\tau = x_0 + \tau\xi$ 基本确定了 $x_0$，所以 $\mathbb{E}[x_0 \mid x_\tau]$ 是锐利的；高噪声时与 $x_\tau$ 相符的干净图像很多，所以 $\mathbb{E}[x_0 \mid x_\tau]$ 是模糊的平均。
- **一步蒸馏的风险：** 把一步学生 $\hat{x} = g(c, z)$ 直接向冻结的高噪声教师 $\mathbb{E}[x_0 \mid \hat{x} + \tau\xi]$ 回归，会把学生径直拉向条件均值。
:::

::: {.col .fig}
@fig:ch16-gan-high-noise-blur
:::
:::
:::

::: {.slide title="双带上的闭式去噪教师"}
[解析蒸馏模型]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbb{E}\big[c + b \mid \tilde{x}, c\big] = c + \tanh\!\left(\frac{\tilde{x} - c}{\tau^2 + 0.05^2}\right)$$

- **精确后验教师：** 对 $\tilde{x} = x + \tau\xi$ 应用贝叶斯法则可知，最优去噪器是斜率为 $(\tau^2 + 0.05^2)^{-1}$ 的 $\tanh$。
- **在 $\tau = 2$ 处收缩到空走廊：** 由于斜率处处 $\le (4.0025)^{-1} \approx 0.25 < 1$，不动点方程 $u = \mathbb{E}_\xi[\tanh(\frac{u + \sqrt{\tau^2 + 0.05^2}\xi}{\tau^2 + 0.05^2})]$ 把每个潜变量 $z$ 收缩到唯一不动点 $u^\star = 0$（即空走廊）。
:::

::: {.col .fig}
@fig:ch16-gan-tanh-contraction
:::
:::
:::

::: {.slide title="用评论器实现一步蒸馏" only="pytorch"}
[代码实验]{.kicker}

`train_student` 训练随机学生 $g(c, z)$（$z \sim \mathcal{N}(0, 1)$），使用冻结去噪教师回归损失（$\tau = 2.0$）、对抗评论器 $D(x, c)$，或二者组合（`critic + regression`）：

@-adversarial-losses-distillation-on-two-bands-1[1-10]
:::

::: {.slide title="用评论器实现一步蒸馏（续）" only="pytorch"}
[代码实验]{.kicker}

每一步先更新评论器（若有），再让学生朝评论器和教师的固定估计移动：

@adversarial-losses-distillation-on-two-bands-1[11-]
:::

::: {.slide title="用评论器实现一步蒸馏" only="jax"}
[代码实验]{.kicker}

`train_student` 训练随机学生 $g(c, z)$（$z \sim \mathcal{N}(0, 1)$），使用冻结去噪教师回归损失（$\tau = 2.0$）、对抗评论器 $D(x, c)$，或二者组合（`critic + regression`）：

@-adversarial-losses-distillation-on-two-bands-1[1-16]
:::

::: {.slide title="用评论器实现一步蒸馏（续）" only="jax"}
[代码实验]{.kicker}

学生的损失在 $\lambda$ 倍的、朝教师固定估计的平方误差之上，再加上评论器项：

@adversarial-losses-distillation-on-two-bands-1[17-]
:::

::: {.slide title="蒸馏结果：评论器恢复两条带"}
[三种子对比]{.kicker}

在 $201$ 个输入 $c$ 与 $64$ 个潜变量分位数 $z$ 上、跨三个随机种子评估全部三种学生配置，证实了我们的不动点分析：

@!adversarial-losses-distillation-on-two-bands-3

- **1. 仅教师回归：** 把 $100\%$ 的输出坍缩进空走廊（与每条带约距一个单位），忽略 $z$。
- **2. 仅评论器与评论器 + 回归：** 都把 **$98\text{--}99\%$** 的输出直接放在两条数据带上（距离只有百分之几），并通过 $z$ 把概率质量在上带与下带之间均匀分配（约 $49\% / 49\%$）。由于带宽为 $\sigma = 0.05$，评论器锐利的恢复力（约 $\delta / 0.05^2 = 400\delta$）轻松压过高噪声教师温和的向内拉力（$\delta \approx 0.008$）。
:::

::: {.slide title="对抗扩散蒸馏（ADD 与 DMD2）"}
[一步基础模型蒸馏]{.kicker}

::: {.cols .vc}
::: {.col}
- **ADD / SDXL-Turbo（Sauer 等，2023）：** 把朝冻结扩散教师去噪估计的平方误差回归，与建立在冻结 **DINOv2** 视觉特征上的条件判别器搭配使用。
- **DMD 与 DMD2（Yin 等，2024）：** DMD 用冻结教师分数 $\nabla_x \log p_\tau$ 减去假分数 $\nabla_x \log q_\tau$，沿 $\nabla_x \log(p_\tau/q_\tau)$ 移动学生样本（最优对数损失评论器的精确输入梯度），而 DMD2 增加针对真实图像的 GAN 评论器以防止模式丢弃。
:::

::: {.col .fig .big}
@fig:ch16-gan-add-dmd2
:::
:::
:::

::: {.slide title="潜图像分词器（VQGAN）与 PatchGAN"}
[面向潜扩散的自编码器]{.kicker}

::: {.cols .vc}
::: {.col}
- **8× 空间潜压缩：** 潜扩散模型（Stable Diffusion、Flux）用自编码器（VQGAN 或 KL-VAE；Esser 等，2021；Rombach 等，2022）把 $H \times W \times 3$ 的图像压缩成紧凑的潜网格。
- **三种互补的解码器损失：**
  1. **逐像素 $L_1$/$L_2$** 锚定低频颜色与布局。
  2. **感知 LPIPS** 匹配中层 VGG 特征统计。
  3. **PatchGAN 评论器** 为局部 $N \times N$ 块打分，强制生成清晰的高频纹理。
:::

::: {.col .fig .big}
@fig:ch16-gan-vqgan-patchgan
:::
:::
:::

::: {.slide title="语音声码器（HiFi-GAN）与相位模糊"}
[波形回归为何坍缩为静音]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbb{E}_\vartheta\big[\sin(\omega n + \vartheta)\big] = \frac{\sin a}{a}\,\sin(\omega n) \xrightarrow{a = \pi} 0$$

- **时域 $L_2$ 波形回归为何失效：** 梅尔频谱图只给出频率幅值 $\omega$ 却丢弃相位 $\vartheta \sim \textrm{Uniform}[-\pi, \pi]$（$a = \pi$），所以条件均值波形是**完全的静音**（$\frac{\sin\pi}{\pi} = 0$）。
- **HiFi-GAN（Kong 等，2020）：** 把梅尔频谱图 $L_1$ 损失与多周期、多尺度的时域波形评论器搭配，以保证跨帧相位连贯。
:::

::: {.col .fig}
@fig:ch16-gan-hifigan-phase
:::
:::
:::

::: {.slide title="综合：第 §{num:chap_gans} 章的每一种对抗博弈"}
[比较六种对抗形式]{.kicker}

| 对抗形式 | 最优评论器估计 | 打分机制 | 评论器约束 / 惩罚 | 不相交支撑上的梯度（在 $D^\star$ 处） |
| :--- | :--- | :--- | :--- | :--- |
| **逻辑 / $f$-GAN（§{sec_basic_gan}–§{num:sec_gan_objectives}）** | $\log(p/q)$ 或 $f'(p/q)$ | 单样本分类 | 无约束 | 饱和（$\mathrm{JS} = \log 2$） |
| **铰链（§{sec_gan_objectives}）** | $\operatorname{sign}(\log(p/q))$ | 间隔分类 | 无约束或谱范数 | 饱和（$\kappa$-Lipschitz 下线性至 $2/\kappa$） |
| **MMD（§{sec_gan_objectives}）** | 核平滑的 $p - q$ | 均值之差 | RKHS 单位球（无评论网络） | 核带宽 $s$ 内非零 |
| **Wasserstein-1（§{sec_gan_objectives}）** | Kantorovich 势函数 | 均值之差 | 1-Lipschitz 球（WGAN-GP） | 任意距离下恒为单位斜率 |
| **RpGAN（§{sec_gan_relativistic}）** | $\log(p/q) + c$ | 成对 Bradley–Terry 排序 | 无约束 | 饱和（$d_{\mathrm{Rp}} = \log 2$） |
| **R3GAN（§{sec_gan_convergence}–§{num:sec_gan_conditional}）** | $\log(p/q)$ 在尺度 $2\sqrt{\gamma}$ 以下低通滤波 | 成对 Bradley–Terry 排序 | 对 $p, q$ 的零中心 $R_1 + R_2$ | 通过带阻尼的评论器平滑插值 |
:::

::: {.slide title="概念检查：模糊、蒸馏与相位"}
[检验你的理解]{.kicker}

检验你对条件均值模糊与现代生成流水线中对抗损失的理解：

1. **精确采样的 PSNR 代价：** 利用 Blau 与 Michaeli 的恒等式 $\mathbb{E}[\|x - \hat{x}\|^2] = 2\,\mathbb{E}[\|x - \mu(c)\|^2]$（对理想采样器 $\hat{x} \sim p(x \mid c)$），一个完美真实的生成器相对模糊的条件均值 $\mu(c)$ 会损失多少分贝的峰值信噪比（$\mathrm{PSNR} = 10\log_{10}(x_{\max}^2 / \mathrm{MSE})$）？
2. **声码器中的部分相位不确定性：** 在正弦音频帧模型 $x_n = \sin(\omega n + \vartheta)$ 中，相位 $\vartheta \sim \textrm{Uniform}[-\pi/2, \pi/2]$，$L_2$ 波形回归会把信号收缩到真实幅度的多大比例？若声码器只最小化帧级 DFT 幅值误差而没有时域波形评论器，会出现什么伪影？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. MSE 加倍使 $\mathrm{PSNR} = 10\log_{10}(x_{\max}^2 / \mathrm{MSE})$ 降低 $10\log_{10}(2) \approx \mathbf{3.01\text{ dB}}$。
2. 在 $a = \pi / 2$ 时，幅度收缩为 $\frac{\sin(\pi/2)}{\pi/2} = \mathbf{\frac{2}{\pi} \approx 0.637}$ 倍。只最小化帧级 DFT 幅值误差会使每一帧的相位 $\vartheta_k$ 互相独立，从而在每个帧边界产生**相位不连续的爆音**，时域波形判别器会立即对其施以惩罚。
:::
:::

::: {.slide title="概念检查：模糊、蒸馏与相位（续）"}
[检验你的理解]{.kicker}

3. **选择正确的训练范式：** 在 (a) 从零预训练通用文本转图像基础模型、(b) 把 50 步扩散模型蒸馏成 1 步生成器、(c) 训练潜扩散图像分词器的解码器之中，哪些任务如今使用对抗评论器？

::: {.d2l-note .fragment .fade-up}
**答案：**

3. **(a)** 使用多步扩散/流回归（追求广覆盖与稳定的可扩展性），而 **(b)** 一步扩散蒸馏（ADD/DMD2）和 **(c)** 潜自编码器解码器（VQGAN/SD-VAE）都把回归/感知锚点与**对抗评论器**搭配，以防止条件均值模糊。
:::
:::

::: {.slide title="小结：GAN 之外的对抗损失"}
[核心要点]{.kicker}

| 应用 / 概念 | 核心数学恒等式 | 仅用回归为何失败 | 对抗评论器的作用 |
| :--- | :--- | :--- | :--- |
| **条件均值分解** | $\mathbb{E}[(x - g(c))^2] = \mathrm{Var}(x \mid c)$ $+ \mathbb{E}[(\mu(c) - g(c))^2]$ | 唯一的 $L_2$ 最小值点 $\mu(c) = \mathbb{E}[x \mid c]$ 会在不同模式间取平均 | 惩罚低密度走廊（$D^\star = \log\frac{p}{q} \ll 0$）以迫使模式抉择 |
| **感知–失真权衡** | $\mathrm{MSE}(\hat{x} \sim p(\cdot \mid c)) = 2\,\mathrm{MSE}(\mu(c))$ | 优化 PSNR/MSE（精确采样低 $3\text{ dB}$）会奖励模糊的平均 | 以逐点失真换取分布层面的真实感（$q(x \mid c) = p(x \mid c)$） |
| **一步扩散蒸馏** | $D_\tau^\star(x_\tau) = \mathbb{E}[x_0 \mid x_\tau]$（教师后验均值） | 高噪声教师目标会把一步学生收缩向条件均值 | ADD 与 DMD2 把教师/分数回归与针对真实图像的特征评论器搭配 |
| **图像分词器（VQGAN / VAE）** | $\mathcal{L}_{L_1} + \lambda_{\textrm{perc}}\mathcal{L}_{\textrm{LPIPS}}$ $+ \lambda_{\textrm{adv}}\mathcal{L}_{\textrm{PatchGAN}}$ | $8\times$ 潜瓶颈使细粒度局部纹理在 $L_1$/LPIPS 下欠定 | PatchGAN 评论器跨局部小块强制生成清晰的高频纹理 |
| **语音声码器（HiFi-GAN）** | $\mathbb{E}_\vartheta[\sin(\omega n + \vartheta)] = \frac{\sin a}{a}\sin(\omega n)$ | 未知相位（$a = \pi$）使 $L_2$ 波形预测坍缩为静音（$0$） | 多周期与多尺度波形评论器保证幅度和相位连续 |
:::
