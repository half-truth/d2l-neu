# 对抗目标函数与散度
:label:`sec_gan_objectives`

大多数 GAN 实现都提供了几种可互换的训练目标函数：非饱和 logistic 损失、最小二乘（LSGAN）、hinge 损失和 Wasserstein 损失。:numref:`sec_basic_gan` 分析了 logistic 目标函数，表明其最优判别器恢复了对数密度比 $\lambda(x) = \log(p(x)/q(x))$，且其极小极大值是 Jensen–Shannon 散度——一旦 $p$ 与 $q$ 的支撑不再重叠，这个量就会饱和。其他目标函数度量的是什么散度？当生成的样本远离数据时，梯度消失究竟是源于损失函数、判别器的结构，还是底层的散度？

这一族中的每个目标函数要么修改作用于判别器输出的打分函数，要么修改判别器在其上优化的函数类 $\mathcal{T}$。将无约束的判别器与分类损失配对，得到的是 $f$-散度，它只依赖于逐点密度比 $p(x)/q(x)$。若将判别器约束在带线性收益的光滑函数类上，则得到*积分概率度量*（IPM），如最大均值差异（MMD）和 Wasserstein-1 距离（$W_1$），即使支撑不相交，它们对空间距离仍然敏感。下面我们推导这两族目标函数，并在分离的一维高斯分布和二维高斯混合上比较它们的行为。

```{.python .input #objectives-setup}
%%tab jax
# Deterministic GPU kernels; JAX reads XLA_FLAGS once, before the imports
import os
os.environ['XLA_FLAGS'] = (os.environ.get('XLA_FLAGS', '') +
                           ' --xla_gpu_deterministic_ops=true').strip()
```

```{.python .input #objectives-adversarial-objectives-and-divergences}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #objectives-adversarial-objectives-and-divergences}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #objectives-adversarial-objectives-and-divergences-1}
%%tab pytorch
from torch.nn.functional import relu, softplus
```

```{.python .input #objectives-adversarial-objectives-and-divergences-1}
%%tab jax
from jax.nn import relu, softplus
```

## 一般模板

在 :numref:`sec_basic_gan` 中，判别器在真实样本 $x \sim p$ 上得到 $\log \sigma(D(x))$，在生成样本 $x' \sim q$ 上得到 $\log \sigma(-D(x'))$。将这些对数似然项替换为判别器类 $\mathcal{T}$ 上的一般收益函数 $\ell_p$ 和 $\ell_q$，便得到一般的对抗差异：

$$
\begin{aligned}
d(p, q) &= \sup_{T \in \mathcal{T}} \Big\{ \mathbb{E}_{x \sim p}\big[\ell_p(T(x))\big] \\
&\qquad\qquad + \mathbb{E}_{x' \sim q}\big[\ell_q(T(x'))\big] \Big\}.
\end{aligned}
$$
:eqlabel:`eq_gan_template`

取 $\ell_p(t) = \log \sigma(t)$ 和 $\ell_q(t) = \log \sigma(-t)$ 且 $\mathcal{T}$ 不受约束时，恢复出 $2\,\mathrm{JS}(p, q) - 2\log 2$。在本节中，判别器最大化期望收益之和（等价地，最小化负收益，我们称之为判别器损失）。

:numref:`tab_gan_objective_families` 沿两个维度组织本章的目标函数：判别器是对单个样本打分还是对真实–生成样本对打分，以及判别器类 $\mathcal{T}$ 是无约束的还是经过正则化的。

:按判别器输入与函数类约束对对抗目标函数分类。
:label:`tab_gan_objective_families`

| | 无约束判别器 | 受约束或受惩罚的判别器 |
|:---|:---|:---|
| **单样本判别器** | 分类损失（logistic、最小二乘、hinge）$\to$ $p/q$ 的 $f$-散度 | RKHS 球上的线性收益（MMD）或 Lipschitz 球（$W_1$）；带谱归一化的 hinge 损失 |
| **成对判别器** | 相对论配对损失（RpGAN，:numref:`sec_gan_relativistic`） | 带零中心梯度惩罚 $R_1 + R_2$ 的配对损失（R3GAN，:numref:`sec_gan_convergence`、:numref:`sec_dcgan`） |

值得注意的是，对任意固定的判别器 $T$，:eqref:`eq_gan_template` 中的期望关于分布 $q$ 是线性的。由于一族线性泛函的上确界是凸的，故对固定的 $p$，$d(p, q)$ 关于概率测度 $q$ 总是凸的。然而，由神经网络 $G_\theta$ 参数化的分布集合 $\{q_\theta\}$ 不是凸集，因此分布空间中的凸性并不意味着关于生成器参数 $\theta$ 的凸性（练习 :exref:`ex_objectives-convexity-parameterization`）。

## 分类损失与 $f$-散度

### 一个两结果示例

考虑一个二值结果空间（正面和反面），数据分布为 $p = (\tfrac34, \tfrac14)$，生成器分布为 $q = (\tfrac14, \tfrac34)$，两者以相同的先验概率 $\tfrac12$ 被采样。给定一个结果，它来自 $p$ 的贝叶斯后验概率为 $\eta = p/(p + q)$，对正面等于 $\tfrac34$，对反面等于 $\tfrac14$。盲预测（$D = 0$）无论结果如何都预测 $\tfrac12$。观测到结果所带来的期望损失下降量取决于分类损失：

- *对数损失*：最优预测 $\eta$ 达到二元熵 $H_b(\tfrac34) = 0.562$ nats，而盲猜为 $\log 2 = 0.693$ nats，节省了 $0.131\text{ nats} = \mathrm{JS}(p, q)$。
- 概率上的*平方误差*：预测 $\eta$ 的期望损失为 $\tfrac34 \cdot \tfrac14 = \tfrac{3}{16}$，而预测 $\tfrac12$ 为 $\tfrac14$，节省 $\tfrac{1}{16}$。
- 打分 $t$ 上的 *hinge 损失*：最优打分 $t = +1$（正面）和 $t = -1$（反面）的期望损失为 $2 \cdot \tfrac14 = \tfrac12$，而 $t = 0$ 时为 $1$，节省 $\tfrac12 = \mathrm{TV}(p, q) = \tfrac12 \sum |p - q|$。

基于同一个后验 $\eta$，每种损失都给同一对 $(p, q)$ 指派了一个不同的非负散度。下面我们证明，每种基于边际（margin）的分类损失都定义了一个 $f$-散度。

### 贝叶斯风险差距

对称分类损失将同一个边际收益 $\ell$ 作用于真实样本上的 $D(x)$ 和生成样本上的 $-D(x')$（$\ell_p(t) = \ell(t)$，$\ell_q(t) = \ell(-t)$）：

$$
V_\ell(D) \;=\; \mathbb{E}_{x \sim p}\big[\ell(D(x))\big] + \mathbb{E}_{x' \sim q}\big[\ell(-D(x'))\big].
$$
:eqlabel:`eq_gan_margin`

这里带符号的打分 $t$（真实数据上为 $+D(x)$，生成数据上为 $-D(x')$）就是分类*边际*。在每个点 $x$ 处，$p(x)\ell(t) + q(x)\ell(-t) = 2m(x)\big[\eta(x)\ell(t) + (1 - \eta(x))\ell(-t)\big]$，其中 $m = (p+q)/2$，$\eta(x) = p(x)/(p(x)+q(x))$。后验为 $\eta$ 时的最小逐点期望损失称为*条件贝叶斯风险*：

$$
L(\eta) \;=\; \inf_{t} \Big\{ \eta \, \big({-\ell(t)}\big) + (1 - \eta)\, \big({-\ell(-t)}\big) \Big\}.
$$
:eqlabel:`eq_gan_bayes_risk`

作为 $\eta$ 的仿射函数的下确界，$L(\eta)$ 在 $[0, 1]$ 上是凹的。常数判别器（$t = 0$）达到风险 $L(\tfrac12)$。观测到 $x$ 带来的风险下降量就是*贝叶斯风险差距*：

$$
\Delta_\ell(p, q) \;=\; L(\tfrac12) - \mathbb{E}_{x \sim m}\big[L(\eta(x))\big],
$$
:eqlabel:`eq_gan_bayes_gap`

它决定了最优值 $\sup_D V_\ell(D) = 2\Delta_\ell(p, q) - 2L(\tfrac12)$。由 Jensen 不等式和 $\mathbb{E}_m[\eta] = \tfrac12$ 可知 $\Delta_\ell(p, q) \geq 0$。

### 作为 $f$-散度的贝叶斯风险差距

回顾 :numref:`sec_mdl-f-divergences`：$f$-散度是在 $q$ 下对密度比 $\rho(x) = p(x)/q(x)$ 的凸函数 $f$（满足 $f(1) = 0$）取平均：$D_f(p \,\|\, q) = \mathbb{E}_{x \sim q}[f(\rho(x))]$。

**命题。** *若条件贝叶斯风险 $L$ 在 $[0, 1]$ 上有限，则*

$$
\begin{aligned}
\Delta_\ell(p, q) &= D_f(p \,\|\, q) \\
\textrm{with}\quad f(u) &= L(\tfrac12) - \frac{u+1}{2}\, L\!\left(\frac{u}{u+1}\right),
\end{aligned}
$$

*其中 $f$ 在 $[0, \infty)$ 上是凸的，且 $f(1) = 0$。*

**证明。** 代入 $u = \rho = p/q$ 得 $m = q\,(u+1)/2$ 和 $\eta = u/(u+1)$，于是

$$
\mathbb{E}_{x \sim m}\big[L(\eta(x))\big] = \int q \, \frac{u+1}{2}\, L\!\left(\frac{u}{u+1}\right),
$$

并将 $L(\tfrac12) = \int q\, L(\tfrac12)$ 移入积分内，便得 $\Delta_\ell(p, q) = \mathbb{E}_q[f(\rho)]$。把凹函数 $L(v) = \inf_j \{\alpha_j v + \beta_j\}$ 写成其切线的下包络，可知 $(u+1)L(u/(u+1)) = \inf_j \{\alpha_j u + \beta_j(u+1)\}$ 关于 $u$ 是凹的；因此 $f(u)$ 是凸的，且 $f(1) = L(\tfrac12) - L(\tfrac12) = 0$。 $\blacksquare$

因此，每种带无约束判别器的对称分类损失都在计算某个 $f$-散度，且其最优判别器 $D^\star(x)$ 是对数密度比 $\lambda(x) = \log(p(x)/q(x))$ 的单调*链接函数*。

### 常见分类损失的散度

:numref:`tab_gan_loss_divergences` 总结了四种标准分类损失、它们的条件贝叶斯风险 $L(\eta)$、贝叶斯风险差距 $\Delta_\ell(p, q)$、最优判别器链接 $D^\star(\lambda)$，以及与它们搭配使用的实用生成器损失。

:带无约束判别器的分类损失：边际损失 $-\ell(t)$、贝叶斯风险 $L(\eta)$、贝叶斯风险差距 $\Delta_\ell(p, q)$、最优判别器链接 $D^\star(\lambda)$，以及在 $D = D(x')$ 上的实用生成器损失。
:label:`tab_gan_loss_divergences`

| 损失 | 边际损失 $-\ell(t)$ | 贝叶斯风险 $L(\eta)$ | 差距 $\Delta_\ell(p,q)$ | 最优判别器链接 | 生成器损失 |
|:---|:---|:---|:---|:---|:---|
| logistic | $\log(1 + e^{-t})$ | $H_b(\eta)$ | $\mathrm{JS}(p,q)$ | $\lambda$ | $-\log \sigma(D)$ |
| 最小二乘（LSGAN） | $\tfrac14 (1 - t)^2$, $t = 2D - 1$ | $\eta(1-\eta)$ | $\tfrac{1}{8}\int \frac{(p-q)^2}{p+q}$ | $\sigma(\lambda)$ | $\tfrac12 (D - 1)^2$ |
| 平方 hinge | $\max(0, 1 - t)^2$ | $4\eta(1-\eta)$ | $\tfrac{1}{2}\int \frac{(p-q)^2}{p+q}$ | $\tanh(\lambda/2)$ | $-D$ |
| hinge | $\max(0, 1 - t)$ | $2\min(\eta, 1-\eta)$ | $\mathrm{TV}(p,q)$ | $\operatorname{sign} \lambda$ | $-D$ |

在 LSGAN :cite:`Mao.Li.Xie.ea.2017` 中，判别器向目标 $1$（真实）和 $0$（生成）做回归，在 $t = 2D - 1$ 下这对应于平方边际损失 $\tfrac14(1 - t)^2$，计算的是 Vincze–Le Cam 散度的四分之一：$\chi^2(p \,\|\, m) = \tfrac12 \int (p-q)^2/(p+q)$。hinge 损失 :cite:`Lim.Ye.2017` 计算的是全变差 $\mathrm{TV}(p, q) = \tfrac12 \int |p - q|$，其最优判别器输出 $\operatorname{sign} \lambda$（在 $\eta = \tfrac12$ 时，$[-1, 1]$ 中任何值都是最优的）。平方 hinge 损失与 hinge 损失共享边际和生成器目标 $-D(x')$，但其光滑链接 $\tanh(\lambda/2)$ 保留了 $\lambda$ 的幅值。实践中，每种损失都使用一个共享平衡点 $q = p$ 的非饱和生成器目标（最后一列）。

### Fenchel–Young 变分界（$f$-GAN）

由于 :eqref:`eq_gan_margin` 对 $D$ 和 $-D$ 施加相同的收益，其贝叶斯风险满足 $L(\eta) = L(1 - \eta)$，因此每个分类差距 $\Delta_\ell(p, q)$ 关于 $p$ 和 $q$ 对称，并以 $L(\tfrac12)$ 为上界（练习 :exref:`ex_objectives-divergences-a-loss-can-reach`）。要得到如前向 KL 散度 $D_{\textrm{KL}}(p \,\|\, q)$ 这类非对称或无界的 $f$-散度，就需要非对称的收益 $\ell_p \neq \ell_q$。

设 $f^*(t) = \sup_u \{ut - f(u)\}$ 为凸散度函数 $f$ 的*共轭凸函数*。由 Fenchel–Young 不等式，对所有 $u, t$ 有 $f(u) \geq ut - f^*(t)$，当 $t = f'(u)$ 时取等号。取 $u = \rho(x) = p(x)/q(x)$、$t = T(x)$ 并在 $q$ 下取期望（利用 $\mathbb{E}_q[\rho\, T] = \mathbb{E}_p[T]$），便得到 $f$-GAN :cite:`Nowozin.Cseke.Tomioka.2016` 的变分下界（:numref:`sec_mdl-f-gan-dual`）：

$$
D_f(p \,\|\, q) \;\geq\; \mathbb{E}_{x \sim p}\big[T(x)\big] - \mathbb{E}_{x' \sim q}\big[f^*(T(x'))\big].
$$
:eqlabel:`eq_gan_fgan_bound`

它在 $\ell_p(t) = t$、$\ell_q(t) = -f^*(t)$ 时与我们的模板 :eqref:`eq_gan_template` 相符，且在最优判别器 $T^\star(x) = f'(\rho(x))$ 处取等（练习 :exref:`ex_objectives-variational-bound-eqref-eq`）。对前向 KL 散度而言，$f(u) = u \log u$ 的共轭是 $f^*(t) = e^{t-1}$，最优判别器为 $T^\star(x) = 1 + \log \rho(x) = 1 + \lambda(x)$。

### 实证验证判别器链接函数
:label:`subsec_gan_objectives_critics`

我们现在验证：在 logistic、最小二乘、hinge 和前向 KL 目标下训练的判别器，学到的正是各自理论上的 $\lambda(x)$ 链接函数：$\lambda$、$\sigma(\lambda)$、$\operatorname{sign} \lambda$ 和 $1 + \lambda$。我们将 $p$ 定义为三个二维高斯的均匀混合，并构造一个扰动的三分量混合 $q$，使得 $\lambda(x)$ 处处有解析表达。

```{.python .input #objectives-one-testbed-four-losses-1}
%%tab pytorch, jax
#@save
mu_p = np.array([[0.0, 2.4], [-2.1, -1.2], [2.1, -1.2]])     # data
A_p = np.stack([0.7 * np.eye(2)] * 3)

mu_q = np.array([[0.2, 2.6], [-2.3, -1.0], [2.0, -1.3]])     # hand-set q
A_q = np.stack([np.diag([0.8, 0.55]), np.diag([0.5, 0.6]),
                np.array([[0.65, 0.2], [-0.1, 0.7]])])

#@save
def mixture_logpdf(x, mus, As):
    """Log density of the uniform mixture of Gaussians N(mu_k, A_k^T A_k)."""
    comps = []
    for mu, A in zip(mus, As):
        Sigma, diff = A.T @ A, x - mu
        sol = np.linalg.solve(Sigma, diff.T).T
        comps.append(-0.5 * ((diff * sol).sum(1)
                             + np.linalg.slogdet(2 * np.pi * Sigma)[1]))
    return np.logaddexp.reduce(np.stack(comps) - np.log(len(mus)), axis=0)

#@save
def sample_mixture(n, mus, As, rng):
    """n draws from the uniform mixture of Gaussians mu_k + z A_k."""
    k = rng.integers(0, len(mus), n)
    z = rng.standard_normal((n, 2))
    return np.einsum('ni,nij->nj', z, As[k]) + mus[k]
```

在固定网格上，数值求积可以给出这种形式的任意混合 $q$ 对应的 $\mathrm{JS}(p, q)$。在本节后面，同一函数将在每一步之后为训练中的生成器打分。

```{.python .input #objectives-js-by-quadrature}
%%tab pytorch, jax
#@save
grid_1d = np.linspace(-7.0, 7.0, 281)
grid_2d = np.stack([g.ravel() for g in np.meshgrid(grid_1d, grid_1d)], axis=1)
cell_area = (grid_1d[1] - grid_1d[0]) ** 2

#@save
def js_mixtures(mus_q, As_q, mus_p=mu_p, As_p=A_p):
    """JS(p, q) between two known mixtures, p the data by default, by
    quadrature on grid_2d."""
    logp = mixture_logpdf(grid_2d, mus_p, As_p)
    logq = mixture_logpdf(grid_2d, mus_q, As_q)
    p, q = np.exp(logp), np.exp(logq)
    logm = np.log(np.maximum((p + q) / 2, 1e-300))
    return 0.5 * (p * (logp - logm) + q * (logq - logm)).sum() * cell_area

print(f'JS(p, q) for the hand-set q: {js_mixtures(mu_q, A_q):.3f} nats')
```

手工设定的 $q$ 与数据相差百分之几 nat，这是生成器在训练后期会遇到的失配量级。判别器是一个小型 leaky-ReLU 网络，含两个各有 64 个单元的隐藏层。

```{.python .input #objectives-one-testbed-four-losses-3}
%%tab pytorch
#@save
TRUNC_STD = 0.8796  # standard deviation of N(0, 1) truncated at +-2

#@save
def make_critic():
    """Leaky-ReLU MLP with LeCun-normal weights and zero biases."""
    D = nn.Sequential(nn.Linear(2, 64), nn.LeakyReLU(0.2),
                      nn.Linear(64, 64), nn.LeakyReLU(0.2), nn.Linear(64, 1))
    for layer in D[::2]:  # weight std 1/sqrt(fan_in) after truncation
        s = layer.in_features ** -0.5 / TRUNC_STD
        nn.init.trunc_normal_(layer.weight, std=s, a=-2 * s, b=2 * s)
        nn.init.zeros_(layer.bias)
    return D
```

```{.python .input #objectives-one-testbed-four-losses-3}
%%tab jax
#@save
def make_critic(rngs):
    """Leaky-ReLU MLP; nnx.Linear gives LeCun-normal weights, zero biases."""
    leaky = lambda x: nnx.leaky_relu(x, 0.2)
    return nnx.Sequential(nnx.Linear(2, 64, rngs=rngs), leaky,
                          nnx.Linear(64, 64, rngs=rngs), leaky,
                          nnx.Linear(64, 1, rngs=rngs))
```

每种损失都以一个二元组存储：:numref:`tab_gan_loss_divergences` 中的判别器损失和生成器损失，两者都写作关于判别器对真实批的打分 `r` 和对生成批的打分 `f` 的函数。

```{.python .input #objectives-loss-pairs}
%%tab pytorch, jax
losses = {  # name: (critic loss, generator loss), both on the scores r, f
    'logistic': (lambda r, f: (softplus(-r) + softplus(f)).mean(),
                 lambda r, f: softplus(-f).mean()),
    'least squares': (lambda r, f: ((r - 1) ** 2 + f ** 2).mean() / 2,
                      lambda r, f: ((f - 1) ** 2).mean() / 2),
    'hinge': (lambda r, f: (relu(1 - r) + relu(1 + f)).mean(),
              lambda r, f: -f.mean()),
    'squared hinge': (lambda r, f: (relu(1 - r) ** 2 + relu(1 + f) ** 2).mean(),
                      lambda r, f: -f.mean()),
}
```

链接描述的是对固定 $q$ 的最优响应，因此我们针对手工设定的 $q$，在其中的三种损失下各训练一个全新的判别器，再训练第四个以最大化前向 KL 界 $\mathbb{E}_p[T] - \mathbb{E}_q[e^{T-1}]$。

```{.python .input #objectives-what-each-critic-estimates}
%%tab pytorch
#@save
to_t = lambda a: torch.tensor(a, dtype=torch.float32)

def best_response(critic_loss, seed=0, steps=3000, batch=512, lr=1e-3):
    """Fresh critic trained against the fixed q, as a NumPy function."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    D = make_critic()
    opt = torch.optim.Adam(D.parameters(), lr)
    for _ in range(steps):
        X = to_t(sample_mixture(batch, mu_p, A_p, rng))
        Y = to_t(sample_mixture(batch, mu_q, A_q, rng))
        opt.zero_grad()
        critic_loss(D(X), D(Y)).backward()
        opt.step()
    return lambda x: D(to_t(x)).squeeze(-1).detach().numpy()

kl_dual = lambda r, f: -(r.mean() - torch.exp(f - 1).mean())
critics = {name: best_response(losses[name][0])
           for name in ('logistic', 'least squares', 'hinge')}
critics['forward KL'] = best_response(kl_dual)
```

```{.python .input #objectives-what-each-critic-estimates}
%%tab jax
@nnx.jit(static_argnums=0)
def best_response_step(critic_loss, D, opt, X, Y):
    opt.update(D, nnx.grad(lambda D_: critic_loss(D_(X), D_(Y)))(D))

def best_response(critic_loss, seed=0, steps=3000, batch=512, lr=1e-3):
    """Fresh critic trained against the fixed q, as a NumPy function."""
    rng = np.random.default_rng(seed)
    D = make_critic(nnx.Rngs(seed))
    opt = nnx.Optimizer(D, optax.adam(lr), wrt=nnx.Param)
    for _ in range(steps):
        X = jnp.asarray(sample_mixture(batch, mu_p, A_p, rng), jnp.float32)
        Y = jnp.asarray(sample_mixture(batch, mu_q, A_q, rng), jnp.float32)
        best_response_step(critic_loss, D, opt, X, Y)
    return lambda x: np.asarray(D(jnp.asarray(x, jnp.float32))).squeeze(-1)

kl_dual = lambda r, f: -(r.mean() - jnp.exp(f - 1).mean())
critics = {name: best_response(losses[name][0])
           for name in ('logistic', 'least squares', 'hinge')}
critics['forward KL'] = best_response(kl_dual)
```

我们在来自 $p$ 的 300 个点和来自 $q$ 的 300 个点上评估每个训练好的判别器，把它的输出对真实对数密度比 $\lambda(x)$ 作图，并同画出理论链接函数（虚线）。

```{.python .input #objectives-critic-links-1}
%%tab pytorch, jax
rng = np.random.default_rng(7)
pts = np.concatenate([sample_mixture(300, mu_p, A_p, rng),
                      sample_mixture(300, mu_q, A_q, rng)])
lam = mixture_logpdf(pts, mu_p, A_p) - mixture_logpdf(pts, mu_q, A_q)
lam_line = np.linspace(lam.min(), lam.max(), 200)
links = {'logistic': lambda l: l, 'least squares': lambda l: 1 / (1 + np.exp(-l)),
         'hinge': np.sign, 'forward KL': lambda l: 1 + l}
fig, axes = d2l.plt.subplots(1, 4, figsize=(12, 3))
for ax, (name, link) in zip(axes, links.items()):
    out = critics[name](pts)
    d2l.plot([lam[:300], lam[300:], lam_line],
             [out[:300], out[300:], link(lam_line)], xlabel=r'$\lambda$',
             fmts=('.', '.', 'k--'), axes=ax,
             legend=['x ~ p', "x' ~ q", 'link'] if name == 'logistic' else None)
    ax.set_title(name)
axes[0].set_ylabel('critic output')
fig.tight_layout()
```

四个网络都跟住了各自理论上的 $\lambda(x)$ 链接：恒等映射 $\lambda$、sigmoid $\sigma(\lambda)$、阶跃函数 $\operatorname{sign} \lambda$，以及平移后的恒等映射 $1 + \lambda$。注意 hinge 判别器在 $\lambda = 0$ 附近散布更宽，在那里 $[-1, 1]$ 中的任何输出都能达到最小条件风险。

## 积分概率度量

$f$-散度将无约束判别器与非线性收益配对，而*积分概率度量*（IPM）则使用线性收益 $\ell_p(t) = t$ 和 $\ell_q(t) = -t$，同时把判别器限制在对称函数类 $\mathcal{F}$ 中（:numref:`sec_mdl-ipm-mmd`）：

$$
d_{\mathcal{F}}(p, q) \;=\; \sup_{T \in \mathcal{F}} \Big\{ \mathbb{E}_{x \sim p}\big[T(x)\big] - \mathbb{E}_{x' \sim q}\big[T(x')\big] \Big\}.
$$
:eqlabel:`eq_gan_ipm`

若对 $\mathcal{F}$ 不加约束，只要 $p \neq q$，将 $T$ 乘以任意正常数就能让期望之差趋于 $+\infty$。当 $\mathcal{F}$ 由光滑函数构成时，$d_{\mathcal{F}}(p, q)$ 依赖于 $\mathcal{X}$ 的空间几何，而不仅仅是逐点比 $p(x)/q(x)$。

### 最大均值差异（MMD）

给定一个正定核 $k(x, x')$，例如带宽为 $s$ 的高斯 RBF 核 $k(x, x') = \exp(-\|x - x'\|^2/(2s^2))$，若取 $\mathcal{F}$ 为与 $k$ 相关联的再生核希尔伯特空间（RKHS）的单位球，就得到*最大均值差异* :cite:`Gretton.Borgwardt.Rasch.ea.2012`（:numref:`sec_mdl-ipm-mmd`），其平方值有一个用成对核期望表示的闭式：

$$
\begin{aligned}
\mathrm{MMD}^2(p, q)
&= \mathbb{E}_{x, \tilde x \sim p}\big[k(x, \tilde x)\big] + \mathbb{E}_{x', \tilde x' \sim q}\big[k(x', \tilde x')\big] \\
&\quad - 2\, \mathbb{E}_{x \sim p,\, x' \sim q}\big[k(x, x')\big].
\end{aligned}
$$
:eqlabel:`eq_gan_mmd2`

最优检验函数（在相差一个缩放的意义下）是*见证函数* $w(x) = \mathbb{E}_{\tilde x \sim p}[k(x, \tilde x)] - \mathbb{E}_{\tilde x' \sim q}[k(x, \tilde x')]$，它度量一个点与 $p$ 的平均相似度同它与 $q$ 的平均相似度之差。由于 :eqref:`eq_gan_mmd2` 不需要判别器网络，生成器可以直接最小化无偏有限样本估计量 `mmd2_unbiased`（它也在 :numref:`sec_dcgan` 中用于计算 KID）。

```{.python .input #objectives-maximum-mean-discrepancy}
%%tab pytorch, jax
#@save
def mmd2_unbiased(K_pp, K_qq, K_pq):
    """Unbiased MMD^2 from the kernel matrices within p, within q, and
    across; the diagonals (a point with itself) are left out."""
    m, n = len(K_pp), len(K_qq)
    return ((K_pp.sum() - K_pp.diagonal().sum()) / (m * (m - 1))
            + (K_qq.sum() - K_qq.diagonal().sum()) / (n * (n - 1))
            - 2 * K_pq.mean())
```

### Wasserstein-1 距离（$W_1$）

取 $\mathcal{F}$ 为 *1-Lipschitz* 函数类（对所有 $x, y$ 有 $|T(x) - T(y)| \leq \|x - y\|$），便通过 Kantorovich–Rubinstein 对偶得到 *Wasserstein-1*（即*推土机*）距离（:numref:`sec_mdl-optimal-transport`）：

$$
W_1(p, q) \;=\; \inf_{\pi \in \Pi(p, q)} \mathbb{E}_{(x, x') \sim \pi}\big[\|x - x'\|\big],
$$

其中 $\Pi(p, q)$ 是边缘分布为 $p$ 和 $q$ 的联合运输方案集合。最优的 1-Lipschitz 判别器（一个 *Kantorovich 势函数*）在从 $q$ 到 $p$ 的最优运输射线上梯度范数为 1。在一维中，$W_1(p, q) = \int_{-\infty}^\infty |F_p(t) - F_q(t)|\,dt$，因此将分布平移 $\mu$ 得到 $W_1(p, q) = |\mu|$，在任何分离程度下斜率恒为 1。

在更高维中，Wasserstein GAN（WGAN）通过三种主要机制来近似神经网络判别器 $T$ 上的 1-Lipschitz 约束：

1. *权重裁剪* :cite:`Arjovsky.Chintala.Bottou.2017` 将权重截断到 $[-c, c]$，以限制容量为代价，强制得到架构相关常数 $\kappa$ 下的 $\kappa$-Lipschitz 性。
2. *梯度惩罚*（WGAN-GP）:cite:`Gulrajani.Ahmed.Arjovsky.ea.2017` 在真实样本与生成样本之间的随机插值点 $\tilde x = u x + (1-u)x'$ 处添加 $\gamma\,\mathbb{E}[(\|\nabla_x T(\tilde x)\| - 1)^2]$。
3. *谱归一化* :cite:`Miyato.Kataoka.Koyama.ea.2018` 用最大奇异值 $\sigma_{\max}(W)$ 归一化每个权重矩阵，将每个线性层的 Lipschitz 常数限制在 $1$ 以内。

注意 hinge 损失恰好架起了两族之间的桥梁：当 $|D(x)| \leq 1$ 时其收益是线性的，因此无约束的 hinge 判别器对应于在 $|D(x)| \leq 1$ 范围内有界函数上的 IPM（计算 $2\,\mathrm{TV}(p, q) - 2$）。将 hinge 损失与谱归一化结合（如 SAGAN 和 BigGAN 中那样，使 $D$ 既有界又 $\kappa$-Lipschitz），得到的判别器取值在分离度达到 $2/\kappa$ 之前像 $\kappa\,W_1$ 一样线性增长，随后饱和。

### 高维中的样本复杂度
:label:`subsec_gan_objectives_estimation`

固定核的 MMD 与经验 $W_1$ 在样本复杂度上差异显著：无偏 $\mathrm{MMD}^2$ 估计量以与维数无关的速率 $O(n^{-1/2})$ 收敛 :cite:`Gretton.Borgwardt.Rasch.ea.2012`（尽管被估计的量——固定核下给定偏移的 $\mathrm{MMD}^2$——本身可能随维数增长而缩小 :cite:`Ramdas.Reddi.Poczos.ea.2015`），而维数 $d_x > 2$ 时的插件式经验 $W_1$ 距离则以 $O(n^{-1/d_x})$ 的速率受维数灾难困扰 :cite:`Weed.Bach.2019`。另一方面，变分 $f$-散度估计量在 $\rho = p/q$ 很大时可能方差很高：例如在前向 KL 对偶界中，$e^{T^\star(x') - 1} = \rho(x')$ 在 $q$ 下的方差等于 $\chi^2(p \,\|\, q)$，即便 $D_{\textrm{KL}}(p \,\|\, q) < \infty$，它也可能发散（练习 :exref:`ex_objectives-estimation-and-dimension`）。

## 远离数据处与靠近数据处的梯度
:label:`subsec_gan_objectives_gradients`

### 散度斜率与分离程度
:label:`subsec_gan_objectives_separation`

为了观察两个分布逐渐分离时总体散度的行为，考虑 $p = \mathcal{N}(0, 1)$ 和 $q = \mathcal{N}(\mu, 1)$ 关于分离度 $\mu > 0$ 的函数。这里 $W_1(p, q) = \mu$ 的导数恒为 $1$，$\mathrm{JS}(p, q)$ 可以数值积分，而带宽为 $s$ 的高斯 RBF 核下的 $\mathrm{MMD}^2(p, q)$ 有精确的高斯积分：

$$
\mathrm{MMD}^2(p, q) \;=\; \frac{2s}{\sqrt{s^2 + 2}} \left( 1 - \exp\!\left( -\frac{\mu^2}{2(s^2 + 2)} \right) \right),
$$
:eqlabel:`eq_gan_mmd_gauss`

它关于 $\mu$ 的导数在 $\mu = \sqrt{s^2 + 2}$（$s = 4$ 时 $\approx 4.2$）处达到峰值，随后按 $e^{-\mu^2/(2(s^2+2))}$ 衰减。

```{.python .input #objectives-divergence-against-separation}
%%tab pytorch, jax
xs = np.linspace(-10.0, 30.0, 8001)           # fixed quadrature grid

def normal_pdf(x, mu, sigma=1.0):
    return np.exp(-(x - mu) ** 2 / (2 * sigma ** 2)) / np.sqrt(
        2 * np.pi * sigma ** 2)

def js_gap(p, q):
    """log 2 - JS(p, q) on xs, accurate even when tiny: the integral of
    (p log(1 + q/p) + q log(1 + p/q)) / 2, with log(1 + e^a) computed as
    logaddexp(0, a)."""
    a = np.log(q) - np.log(p)
    return 0.5 * np.trapezoid(p * np.logaddexp(0, a) + q * np.logaddexp(0, -a),
                              xs)

def js_1d(p, q):
    return np.log(2) - js_gap(p, q)

s = 4.0                                        # RBF kernel bandwidth
mus = np.linspace(0.1, 20.0, 200)              # separations mu
gaps = np.array([js_gap(normal_pdf(xs, 0.0), normal_pdf(xs, mu))
                 for mu in mus])
mmd2 = 2 * s / np.sqrt(s ** 2 + 2) * (1 - np.exp(-mus ** 2
                                                 / (2 * (s ** 2 + 2))))
slopes = [-np.gradient(gaps, mus), np.gradient(mmd2, mus),
          np.ones_like(mus)]                   # W1 = |mu| has slope one
for mu in (1.0, 7.0, 20.0):
    js = js_1d(normal_pdf(xs, 0.0), normal_pdf(xs, mu))
    print(f'mu = {mu:2.0f}: JS slope {np.interp(mu, mus, slopes[0]):.4g}, '
          f'JS / log 2 = {js / np.log(2):.4f}, '
          f'MMD^2 slope {np.interp(mu, mus, slopes[1]):.4g}')
peak = slopes[1].argmax()
print(f'MMD^2 slope peaks at mu = {mus[peak]:.1f} with {slopes[1][peak]:.3f}')
d2l.plot(mus, slopes, xlabel=r'separation $\mu$', ylabel='slope',
         legend=['JS', 'MMD$^2$', '$W_1$'], yscale='log', figsize=(5, 3))
```

如图中和 :numref:`fig_gan_critics_separated` 所示，$\mathrm{JS}(p, q)$ 的导数到 $\mu = 7$ 时下降了两个多数量级（$0.0013$，而 $\mu = 1$ 时为 $0.20$），在 $\mu = 20$ 时达到 $1.5 \times 10^{-22}$。相比之下，$W_1$ 在每个距离上都保持单位斜率，而 $\mathrm{MMD}^2$ 在达到核带宽 $s$ 量级的分离度之前都保持较强的梯度。

![当 $p$（蓝色）与 $q$（橙色）支撑不相交时的最优判别器。左：JS 最优判别器 $\log(p/q)$ 在 $\operatorname{supp}(p)$ 上取值 $+\infty$，在 $\operatorname{supp}(q)$ 上取值 $-\infty$，且在两者上斜率均为零。中：$W_1$ 的 Kantorovich 势函数是单位斜率的线性斜坡。右：MMD 的见证函数 $\mathbb{E}_p[k(x, \cdot)] - \mathbb{E}_q[k(x, \cdot)]$ 是核凸起的光滑差，其尾部朝 $p$ 倾斜。](../img/mdl-gan-critics-separated.svg)
:label:`fig_gan_critics_separated`

### 从分离起点训练的判别器
:label:`subsec_gan_objectives_separated_start`

理论上的散度曲线假设判别器在全部可测函数上最优。实践中，判别器是一个有限神经网络，每次生成器更新只训练几步。为了检验训练得到的判别器从很远的初始化出发时的行为，我们用起点 $\theta_0 = 6$ 的一维位置生成器 $q_\theta = \mathcal{N}(\theta, 1)$（$x' = \theta + z$）拟合 $p = \mathcal{N}(0, 1)$，用普通 SGD 更新 $\theta$（因此步长直接反映梯度大小），对手则是每个生成器步更新 5 次的 2 隐藏层 ReLU 判别器。

```{.python .input #objectives-separated-start-losses}
%%tab pytorch
def mmd2_loss(x, y, bandwidths=(0.5, 1.0, 2.0)):
    """Unbiased MMD^2 under the sum of RBF kernels of the given bandwidths."""
    def kernel(a, b):
        sq_dist = torch.cdist(a, b) ** 2
        return sum(torch.exp(-sq_dist / (2 * s ** 2)) for s in bandwidths)
    return mmd2_unbiased(kernel(x, x), kernel(y, y), kernel(x, y))

def mmd2_median(x, y):
    """MMD^2 with one RBF kernel, its bandwidth the median pairwise distance
    of the pooled batch, held constant in the gradient."""
    xy = torch.cat([x, y])
    return mmd2_loss(x, y, (torch.cdist(xy, xy).median().detach(),))

#@save
def gradient_penalty(D, X, fake, u, one_sided=False):
    """Mean (|D'(x)| - 1)^2 at the points u X + (1 - u) fake (inputs 1-D);
    one-sided, only slopes steeper than one pay: max(0, |D'(x)| - 1)^2."""
    x = (u * X + (1 - u) * fake).requires_grad_()
    grad, = torch.autograd.grad(D(x).sum(), x, create_graph=True)
    excess = grad.abs() - 1
    return ((excess.clamp(min=0) if one_sided else excess) ** 2).mean()
```

```{.python .input #objectives-separated-start-losses}
%%tab jax
def mmd2_loss(x, y, bandwidths=(0.5, 1.0, 2.0)):
    """Unbiased MMD^2 under the sum of RBF kernels of the given bandwidths."""
    def kernel(a, b):
        sq_dist = ((a[:, None] - b[None]) ** 2).sum(-1)
        return sum(jnp.exp(-sq_dist / (2 * s ** 2)) for s in bandwidths)
    return mmd2_unbiased(kernel(x, x), kernel(y, y), kernel(x, y))

def mmd2_median(x, y):
    """MMD^2 with one RBF kernel, its bandwidth the median pairwise distance
    of the pooled batch, held constant in the gradient."""
    xy = jnp.concatenate([x, y])
    dist = jnp.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1))
    return mmd2_loss(x, y, (jax.lax.stop_gradient(jnp.median(dist)),))

#@save
def gradient_penalty(D, X, fake, u, one_sided=False):
    """Mean (|D'(x)| - 1)^2 at the points u X + (1 - u) fake (inputs 1-D);
    one-sided, only slopes steeper than one pay: max(0, |D'(x)| - 1)^2."""
    grad = jax.grad(lambda x: D(x).sum())(u * X + (1 - u) * fake)
    excess = jnp.abs(grad) - 1
    return ((jnp.maximum(excess, 0) if one_sided else excess) ** 2).mean()
```

`train_shift` 每次生成器步给判别器五次 Adam 步，使其保持在对最优响应附近。生成器则以学习率 $0.01$ 走普通梯度步：Adam 会把每一步重新缩放到约等于其学习率，掩盖梯度的大小，而这正是我们想观察的东西。该函数在每一步记录 $\theta$ 和生成器的梯度。正的 `gp` 将梯度惩罚加到判别器损失上，`one_sided=True` 只对陡于 1 的斜率收费 $\max(0, |T'| - 1)^2$；将 `critic_loss` 设为 `None` 时，生成器最小化两个批上的 `gen_loss`。

```{.python .input #objectives-separated-start-train}
%%tab pytorch
#@save
class Shift(nn.Module):
    """The generator x' = theta + z."""
    def __init__(self, theta0):
        super().__init__()
        self.theta = nn.Parameter(torch.tensor(theta0))

    def forward(self, z):
        return self.theta + z

#@save
def train_shift(critic_loss, gen_loss, seed, gp=0.0, one_sided=False,
                theta0=6.0, steps=1500, n_critic=5, batch=256, lr_D=1e-2,
                lr_G=1e-2):
    """Fit x' = theta + z to N(0, 1) by plain gradient steps on theta; return
    theta0 and theta after every step, the gradient of every step, and the
    critic."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    G, D = Shift(theta0), d2l.make_mlp([1, 32, 32, 1], nn.ReLU())
    opt_G = torch.optim.SGD(G.parameters(), lr_G)
    opt_D = torch.optim.Adam(D.parameters(), lr_D, betas=(0.5, 0.9))
    n = n_critic if critic_loss else 0
    thetas, grads = [theta0], []
    for _ in range(steps):
        X, Z = (to_t(rng.standard_normal((n + 1, batch, 1))) for _ in range(2))
        U = to_t(rng.uniform(size=(n, batch, 1)))   # interpolation weights
        for i in range(n):
            fake = G(Z[i]).detach()
            loss = critic_loss(D(X[i]), D(fake))
            if gp:
                loss = loss + gp * gradient_penalty(D, X[i], fake, U[i],
                                                    one_sided)
            opt_D.zero_grad()
            loss.backward()
            opt_D.step()
        fake = G(Z[-1])
        loss = (gen_loss(X[-1], fake) if critic_loss is None
                else gen_loss(D(X[-1]), D(fake)))
        opt_G.zero_grad()
        loss.backward()
        grads.append(G.theta.grad.item())
        opt_G.step()
        thetas.append(G.theta.item())
    return np.array(thetas), np.array(grads), D
```

```{.python .input #objectives-separated-start-train}
%%tab jax
#@save
class Shift(nnx.Module):
    """The generator x' = theta + z."""
    def __init__(self, theta0):
        self.theta = nnx.Param(jnp.array(theta0))

    def __call__(self, z):
        return self.theta + z

#@save
@nnx.jit(static_argnums=(0, 1, 2, 3))
def shift_step(critic_loss, gen_loss, gp, one_sided, G, D, opt_G, opt_D, X, Z,
               U):
    """One critic step per row of U, then one generator step; returns the
    generator's gradient."""
    for i in range(len(U)):
        fake = G(Z[i])
        def d_loss(D_):
            loss = critic_loss(D_(X[i]), D_(fake))
            if gp:
                loss = loss + gp * gradient_penalty(D_, X[i], fake, U[i],
                                                    one_sided)
            return loss
        opt_D.update(D, nnx.grad(d_loss)(D))
    def g_loss(G_):
        fake = G_(Z[-1])
        return (gen_loss(X[-1], fake) if critic_loss is None
                else gen_loss(D(X[-1]), D(fake)))
    grad = nnx.grad(g_loss)(G)
    opt_G.update(G, grad)
    return grad.theta[...]

#@save
def train_shift(critic_loss, gen_loss, seed, gp=0.0, one_sided=False,
                theta0=6.0, steps=1500, n_critic=5, batch=256, lr_D=1e-2,
                lr_G=1e-2):
    """Fit x' = theta + z to N(0, 1) by plain gradient steps on theta; return
    theta0 and theta after every step, the gradient of every step, and the
    critic."""
    rng = np.random.default_rng(seed)
    G = Shift(theta0)
    D = d2l.make_mlp([1, 32, 32, 1], nnx.relu, rngs=nnx.Rngs(seed))
    opt_G = nnx.Optimizer(G, optax.sgd(lr_G), wrt=nnx.Param)
    opt_D = nnx.Optimizer(D, optax.adam(lr_D, 0.5, 0.9), wrt=nnx.Param)
    n = n_critic if critic_loss else 0
    thetas, grads = [theta0], []
    for _ in range(steps):
        X, Z = (jnp.asarray(rng.standard_normal((n + 1, batch, 1)),
                            jnp.float32) for _ in range(2))
        U = jnp.asarray(rng.uniform(size=(n, batch, 1)), jnp.float32)
        grad = shift_step(critic_loss, gen_loss, gp, one_sided, G, D, opt_G,
                          opt_D, X, Z, U)
        grads.append(grad)                      # device scalars,
        thetas.append(G.theta[...])             # converted once below
    return np.asarray(jnp.stack(thetas)), np.asarray(jnp.stack(grads)), D
```

我们在每个三条随机种子上比较六种配置：饱和 logistic、非饱和 logistic、hinge、WGAN-GP（$\gamma = 10$，双侧惩罚 $(|T'| - 1)^2$）、带单侧惩罚 $\max(0, |T'| - 1)^2$ 的 WGAN-GP，以及中位数带宽 MMD。对每次运行，我们报告前 100 步生成器梯度大小的中位数、$\theta$ 的轨迹、*到达*步（首次 $|\theta| < 0.5$ 的步）以及到达后的*最远*偏移 $\max |\theta|$。

```{.python .input #objectives-separated-start-runs}
%%tab pytorch, jax
w1 = (lambda r, f: f.mean() - r.mean(), lambda r, f: -f.mean())
arms = {'logistic, sat.': (losses['logistic'][0],
                           lambda r, f: -softplus(f).mean(), {}),
        'logistic, NS': (*losses['logistic'], {}),
        'hinge': (*losses['hinge'], {}),
        'W1 + GP': (*w1, dict(gp=10.0)),
        'W1 + 1-sided GP': (*w1, dict(gp=10.0, one_sided=True)),
        'MMD, median': (None, mmd2_median, {})}
steps, w1_runs = (0, 100, 300, 1000, 1500), []  # (arm, seed, theta, critic)
print(f'{"":17s}|grad|   theta at steps {", ".join(map(str, steps))}'
      '  arrival  farthest')
for name, (critic_loss, gen_loss, kwargs) in arms.items():
    for seed in range(3):
        thetas, grads, D = train_shift(critic_loss, gen_loss, seed, **kwargs)
        if name.startswith('W1'):
            w1_runs.append((name, seed, thetas[-1], D))
        hit = np.flatnonzero(np.abs(thetas) < 0.5)  # arrival: hit[0]
        print(f'{name:16s}{seed}{np.median(np.abs(grads[:100])):7.3f} '
              + ''.join(f'{thetas[t]:7.2f}' for t in steps)
              + (f'{hit[0]:9d}{np.abs(thetas[hit[0]:]).max():10.2f}'
                 if len(hit) else '  not reached'))
```

这些结果澄清了实用的神经判别器与无约束的理论最优之间的差别：

- **饱和与非饱和 logistic 对比：**如 :numref:`sec_basic_gan` 所述，饱和的生成器梯度极小（$\sim 0.01$），$\theta$ 几乎不动，只从 $6.0$ 移到 $5.76$；而非饱和的生成器收到强梯度（$\sim 3$），在第 400 步之前就到达目标。
- **hinge 判别器：**尽管理论最优的 hinge 判别器 $\operatorname{sign} \lambda$ 在两团数据内部斜率为零，有限的 ReLU MLP 仍会以 $1.1\text{--}1.7$ 的斜率在间隙上平滑插值，在第 $700\text{--}950$ 步把生成器送到目标。
- **中位数带宽 MMD：**除饱和臂外，这是唯一在第 1,500 步仍未到达的配置，此时 $\theta \approx 1.3$。生成器在这里很慢，但并未停滞。由于中位数启发式使带宽与分离度相当，梯度从不消失。其大小约 $0.2$，比下一项中 $W_1$ 判别器的斜率大约小六倍，大小为 $0.01$ 的普通梯度步相应地需要更长时间。
- **双侧与单侧 WGAN-GP 对比：**两条 $W_1$ 臂都以 $\approx 1.26$ 的斜率把生成器向内拉（最小化 $-ad + 10(a-1)^2$ 给出 $a = 1 + d/20$），并在第 500 步附近到达。然而到达之后，每次双侧 `W1 + GP` 运行都严重过冲（`farthest` $> 1$，最高 $> 7$），而单侧运行从不越过其到达点（`farthest` $\le 0.5$），且到第 1,000 步时都在距原点 $0.06$ 以内。为什么？一旦 $\theta$ 越过 $0$，判别器必须把斜率从负反转为正。由于双侧惩罚 $(|T'| - 1)^2$ 对平坦判别器（$T' = 0$）收取 $\gamma$ 的代价，它在零斜率处制造了一道势垒，把判别器困在旧的斜率符号上（$1 - d/20$），或者让所有 ReLU 单元死亡——检查第 1,500 步时判别器斜率与活跃 ReLU 数目的结果证实了这一点：

```{.python .input #objectives-separated-start-w1-critics}
%%tab pytorch
def slope_and_units(D, x):
    """D'(x) and, per hidden layer, the number of ReLU units active at x."""
    x = h = torch.tensor([[x]], dtype=torch.float32, requires_grad=True)
    active = []
    for layer in D:
        h = layer(h)
        if isinstance(layer, nn.ReLU):
            active.append(int((h > 0).sum()))
    slope, = torch.autograd.grad(h.sum(), x)
    return slope.item(), active

print(f"{'':19s}theta D'(theta)  active    D'(0)  active"
      '  (of 32 units per layer)')
for name, seed, theta, D in w1_runs:
    (s_t, a_t), (s_0, a_0) = (slope_and_units(D, x) for x in (theta, 0.0))
    print(f'{name:16s}{seed}{theta:7.2f}{s_t:10.2f}{a_t[0]:5d}{a_t[1]:3d}'
          f'{s_0:9.2f}{a_0[0]:5d}{a_0[1]:3d}')
```

```{.python .input #objectives-separated-start-w1-critics}
%%tab jax
def slope_and_units(D, x):
    """D'(x) and, per hidden layer, the number of ReLU units active at x."""
    def forward(x):
        h, active = x, []
        for layer in D.layers:
            h = layer(h)
            if not isinstance(layer, nnx.Linear):  # an activation
                active.append((h > 0).sum())
        return h.sum(), active
    slope, active = jax.grad(forward, has_aux=True)(jnp.array([[x]]))
    return float(slope.squeeze()), [int(a) for a in active]

print(f"{'':19s}theta D'(theta)  active    D'(0)  active"
      '  (of 32 units per layer)')
for name, seed, theta, D in w1_runs:
    (s_t, a_t), (s_0, a_0) = (slope_and_units(D, x) for x in (theta, 0.0))
    print(f'{name:16s}{seed}{theta:7.2f}{s_t:10.2f}{a_t[0]:5d}{a_t[1]:3d}'
          f'{s_0:9.2f}{a_0[0]:5d}{a_0[1]:3d}')
```

单侧惩罚 $\max(0, |T'| - 1)^2$ 在 $|T'| \leq 1$ 时不施加任何代价，允许判别器在 $\theta$ 接近数据时自由穿过零斜率。:numref:`sec_gan_convergence` 分析了在平衡点主动把判别器斜率拉向零的零中心惩罚（$R_1$ 和 $R_2$）。

### 在二维高斯混合上比较五种目标函数
:label:`subsec_gan_objectives_testbed`

接下来，我们在生成器与数据支撑重叠时比较五种目标函数：非饱和 logistic、最小二乘、hinge、平方 hinge，以及多带宽 MMD（$s \in \{0.5, 1.0, 2.0\}$）。生成器 `MixtureGenerator` 参数化一个三分量高斯混合，初始均值取偏移后的 `mu_0`，尺度取更窄的 `A_0 = 0.4 * I`（$\mathrm{JS}(p, q_0) \approx 0.53$ nats）。

```{.python .input #objectives-five-losses-on-a-gaussian-mixture-1}
%%tab pytorch, jax
#@save
mu_0 = np.array([[1.0, -1.0], [-4.3, -2.0], [-1.0, 3.8]])  # off the modes
A_0 = np.stack([0.4 * np.eye(2)] * 3)      # below the data's scale of 0.7

print(f'JS(p, q) at the start: {js_mixtures(mu_0, A_0):.3f} nats')
```

起点离数据约半个 nat。MMD 臂最小化三个带宽分别为 $0.5$、$1$ 和 $2$ 的 RBF 核之和下的无偏小批量 $\mathrm{MMD}^2$，这个核在多个尺度上都是敏感的。

```{.python .input #objectives-one-testbed-four-losses-2}
%%tab pytorch
#@save
class MixtureGenerator(nn.Module):
    """x = mu_k + z A_k for a uniformly drawn component k."""
    def __init__(self, mu, A):
        super().__init__()
        self.mu = nn.Parameter(to_t(mu))
        self.A = nn.Parameter(to_t(A))

    def forward(self, z, k):
        return torch.einsum('ni,nij->nj', z, self.A[k]) + self.mu[k]

    def params_np(self):
        return (self.mu.detach().numpy().copy(),
                self.A.detach().numpy().copy())

losses['MMD'] = (None, mmd2_loss)   # no critic: MMD^2 to the real batch
```

```{.python .input #objectives-one-testbed-four-losses-2}
%%tab jax
#@save
class MixtureGenerator(nnx.Module):
    """x = mu_k + z A_k for a uniformly drawn component k."""
    def __init__(self, mu, A):
        self.mu = nnx.Param(jnp.asarray(mu, jnp.float32))
        self.A = nnx.Param(jnp.asarray(A, jnp.float32))

    def __call__(self, z, k):
        return jnp.einsum('ni,nij->nj', z, self.A[k]) + self.mu[k]

    def params_np(self):
        return np.asarray(self.mu[...]), np.asarray(self.A[...])

losses['MMD'] = (None, mmd2_loss)   # no critic: MMD^2 to the real batch
```

`train_toy` 把两个损失作为参数，交替进行一次判别器步和一次生成器步。MMD 臂以判别器损失 `None` 存储，只走生成器步，作用于 `mmd2_loss(X, fake)` 而不是判别器的打分。每 200 步记录一次精确的 $\mathrm{JS}(p, q_t)$。

```{.python .input #objectives-one-testbed-four-losses-4}
%%tab pytorch
#@save
def train_toy(critic_loss, gen_loss, seed=0, steps=6000, batch=256, lr=1e-3):
    """Fit a MixtureGenerator from (mu_0, A_0) to the data mixture, one
    critic step per generator step. The losses act on the critic's scores of
    the real and generated batch; with critic_loss None, gen_loss acts on the
    two batches. Returns the exact JS(p, q_t) every 200 steps."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    G, D = MixtureGenerator(mu_0, A_0), make_critic()
    opt_G = torch.optim.Adam(G.parameters(), lr)
    opt_D = torch.optim.Adam(D.parameters(), 2 * lr)
    trace = []
    for t in range(steps):
        X = to_t(sample_mixture(batch, mu_p, A_p, rng))
        z = to_t(rng.standard_normal((batch, 2)))
        k = torch.tensor(rng.integers(0, 3, batch))
        if critic_loss is not None:
            opt_D.zero_grad()
            critic_loss(D(X), D(G(z, k).detach())).backward()
            opt_D.step()
        opt_G.zero_grad()
        fake = G(z, k)
        loss = (gen_loss(X, fake) if critic_loss is None
                else gen_loss(D(X), D(fake)))
        loss.backward()
        opt_G.step()
        if t % 200 == 0:
            trace.append(js_mixtures(*G.params_np()))
    return np.array(trace)
```

```{.python .input #objectives-one-testbed-four-losses-4}
%%tab jax
#@save
@nnx.jit(static_argnums=(0, 1))
def train_toy_step(critic_loss, gen_loss, G, D, opt_G, opt_D, X, z, k):
    """A critic step (unless critic_loss is None), then a generator step."""
    if critic_loss is not None:            # the generator is fixed here
        fake = G(z, k)
        opt_D.update(D, nnx.grad(lambda D_: critic_loss(D_(X), D_(fake)))(D))
    def g_loss(G_):
        fake = G_(z, k)
        return (gen_loss(X, fake) if critic_loss is None
                else gen_loss(D(X), D(fake)))
    opt_G.update(G, nnx.grad(g_loss)(G))

#@save
def train_toy(critic_loss, gen_loss, seed=0, steps=6000, batch=256, lr=1e-3):
    """Fit a MixtureGenerator from (mu_0, A_0) to the data mixture, one
    critic step per generator step. The losses act on the critic's scores of
    the real and generated batch; with critic_loss None, gen_loss acts on the
    two batches. Returns the exact JS(p, q_t) every 200 steps."""
    rng = np.random.default_rng(seed)
    G, D = MixtureGenerator(mu_0, A_0), make_critic(nnx.Rngs(seed))
    opt_G = nnx.Optimizer(G, optax.adam(lr), wrt=nnx.Param)
    opt_D = nnx.Optimizer(D, optax.adam(2 * lr), wrt=nnx.Param)
    trace = []
    for t in range(steps):
        X = jnp.asarray(sample_mixture(batch, mu_p, A_p, rng), jnp.float32)
        z = jnp.asarray(rng.standard_normal((batch, 2)), jnp.float32)
        k = jnp.asarray(rng.integers(0, 3, batch))
        train_toy_step(critic_loss, gen_loss, G, D, opt_G, opt_D, X, z, k)
        if t % 200 == 0:
            trace.append(js_mixtures(*G.params_np()))
    return np.array(trace)
```

对每个目标的三条随机种子，我们报告最后 2,000 步上 $\mathrm{JS}(p, q_t)$ 的中位数，以及首次达到 $\mathrm{JS}(p, q_t) < 0.1$ 和 $< 0.01$ nats 的步数。

```{.python .input #objectives-one-testbed-four-losses-6}
%%tab pytorch, jax
def first_below(trace, level):
    """First recorded step (one record per 200 steps) with JS below level."""
    hits = np.flatnonzero(trace < level)
    return f'{200 * hits[0]:6d}' if len(hits) else '   n/a'

runs = {name: [train_toy(*pair, seed=seed) for seed in range(3)]
        for name, pair in losses.items()}
print(f'{"three runs:":14s}{"median JS, last 2,000 steps":>27s}'
      f'{"first JS < 0.1":>21s}{"first JS < 0.01":>21s}')
for name, traces in runs.items():
    medians = [np.median(trace[-2000 // 200:]) for trace in traces]
    print(f'{name:14s}   ' + ''.join(f'{m:8.4f}' for m in medians)
          + '   ' + ''.join(first_below(trace, 0.1) for trace in traces)
          + '   ' + ''.join(first_below(trace, 0.01) for trace in traces))
d2l.plot(np.arange(len(runs['logistic'][0])) * 200,
         [traces[0] for traces in runs.values()], xlabel='step',
         ylabel='JS(p, q_t)', yscale='log', legend=list(runs), figsize=(5, 3))
```

五种目标函数都把 $\mathrm{JS}(p, q_t)$ 从 $0.53$ nats 降到千分之几 nat 或更低。直接最小化 MMD（不跟踪移动的判别器）取得了最紧的最终拟合（$0.0001$ nats），而 hinge 损失的收敛值略高于光滑链接的目标函数（logistic、最小二乘和平方 hinge，全部 $\leq 0.0024$ nats；练习 :exref:`ex_objectives-plateaus-lag`）。接下来，:numref:`sec_gan_relativistic` 将考察成对比较真实与生成样本而非逐个打分的判别器。

## 小结

每个单样本对抗目标函数都在判别器类 $\mathcal{T}$ 上取期望收益的上确界（:eqref:`eq_gan_template`），这使它关于分布 $q$ 是凸的，尽管关于生成器参数 $\theta$ 仍然非凸。在无约束判别器下，对称边际分类损失计算由其贝叶斯风险差距 $\Delta_\ell(p, q)$ 确定的 $f$-散度（:numref:`tab_gan_loss_divergences`），最优判别器输出 $\lambda = \log(p/q)$ 的单调链接；而 Fenchel–Young 变分界（:eqref:`eq_gan_fgan_bound`）把这种对偶推广到非对称的 $f$-散度。若用受限函数类 $\mathcal{F}$ 上的线性期望取代非线性收益，则定义了积分概率度量，尤其是 RKHS 单位球上的最大均值差异和 1-Lipschitz 函数上的 Wasserstein-1 距离。当支撑分离时，$f$-散度会饱和，而 $W_1$ 保持单位斜率，$\mathrm{MMD}^2$ 在达到核带宽之前提供有效梯度；实践中，只要与非饱和生成器损失搭配，有限的神经判别器总能在间隙上平滑插值。

## 练习

1. [code] **分布空间与参数空间中的凸性。**形如 :eqref:`eq_gan_template` 的每个目标函数都关于 $q$ 凸，但参数化生成器改变的是 $\theta$ 而非直接的 $q$。使用 `normal_pdf`、`js_1d` 和 `xs`。
    1. 取 $p = \mathcal{N}(0, 1)$、$q_0 = \mathcal{N}(8, 1)$。沿线性混合路径 $q_t = (1 - t)\, q_0 + t\, p$，用二阶差分验证 $\mathrm{JS}(p, q_t)$ 关于 $t \in [0, 1]$ 是凸的。
    1. 再取 $p = 0.7\, \mathcal{N}(-4, 1) + 0.3\, \mathcal{N}(4, 1)$ 和 $q_\theta = \mathcal{N}(\theta, 1)$。对 $\theta \in [-6, 6]$ 画出 $\mathrm{JS}(p, q_\theta)$，并找出其局部最小值和最大值。
    1. 为什么这些 $\theta$ 中的非凸特征与 $q$ 中的凸性并不矛盾？
   :exlabel:`ex_objectives-convexity-parameterization`

1. **Jensen–Shannon 共轭。**两倍的 Jensen–Shannon 散度对应于散度函数 $f(u) = u \log u - (u + 1) \log \frac{u + 1}{2}$。
    1. 推导其共轭凸函数 $f^*(t) = -\log(2 - e^t)$ 及其定义域 $t < \log 2$。
    1. 证明：在重参数化 $T(x) = \log(2 \sigma(D(x)))$ 下，最优判别器 $T^\star = f'(\rho)$ 对应于 $D^\star = \lambda$，且变分界 :eqref:`eq_gan_fgan_bound` 变为 $2 \log 2 + V(D)$，其中 $V(D)$ 是 :numref:`sec_basic_gan` 中经典的对数损失 GAN 目标函数。
   :exlabel:`ex_objectives-variational-bound-eqref-eq`

1. [code] **高斯混合上的生成器权重与判别器滞后。**●使用 `train_toy` 和 :numref:`subsec_gan_objectives_testbed` 中的五种目标函数。
    1. 将 logistic 判别器损失与线性生成器损失 $-D(x')$（权重 $w = 1$）配对，在三条随机种子上按 $\mathrm{JS}(p, q_t) < 0.1$ nats 的首次到达步数与非饱和损失 $-\log \sigma(D(x'))$ 比较。用它们的逐样本权重解释差异。
    1. 通过在三条种子上运行两个对照实验，检验 hinge 损失略高的最终 $\mathrm{JS}$ 究竟是源于判别器滞后还是小批量噪声：(i) 每次生成器更新做 5 次判别器更新；(ii) 判别器批大小增大 $4\times$。
   :exlabel:`ex_objectives-plateaus-lag`

1. [code] **样本复杂度与维数。**●取 $p = \mathcal{N}(\mathbf{0}, \mathbf{I}_{d_x})$ 和 $q = \mathcal{N}(\boldsymbol{\mu}, \mathbf{I}_{d_x})$，其中 $\|\boldsymbol{\mu}\| = 1$，则在任何维数 $d_x$ 下都有 $W_1(p, q) = 1$。
    1. 用最优线性指派（`scipy.optimize.linear_sum_assignment`）从两个大小为 $n$ 的样本估计 $W_1$，取 $d_x \in \{1, 2, 10, 50\}$ 和 $n \in \{100, 400, 1600\}$，并在双对数坐标上画出相对误差对 $n$ 的曲线。与使用带宽 $s = \sqrt{d_x}$ 的 RBF 核的无偏 $\mathrm{MMD}^2$ 估计量比较。
    1. 在维数 $d_x = 50$ 下，测量来自*同一*分布 $p$ 的两个大小为 $n = 256$ 的独立样本之间的经验 $W_1$ 距离。
    1. 通过对 `grid_2d` 求积，评估 `critics['forward KL']` 的前向 KL 变分界 :eqref:`eq_gan_fgan_bound`，并与真实值 $D_{\textrm{KL}}(p \,\|\, q) \approx 0.16$ nats 及大小为 512 的小批量估计比较。当 $T(x')$ 在 $q(x')$ 很小的区域超过 $1 + \lambda(x')$ 时，为什么来自 $q$ 的有限小批量会高估该界？
   :exlabel:`ex_objectives-estimation-and-dimension`

1. **由分类损失得到的对称 $f$-散度。**●●每种边际分类损失 :eqref:`eq_gan_margin` 都有对称的贝叶斯风险 $L(\eta) = L(1 - \eta)$，因而计算一个对称的 $f$-散度。反之（:citet:`Nguyen.Wainwright.Jordan.2009`，推论 3），设 $f$ 在 $(0, \infty)$ 上是凸的，$f(1) = 0$，$f(u) = u f(1/u)$，$f(0) = \lim_{u \to 0} f(u) < \infty$，并定义

   $$
   L(\eta) = 2 f(0) - 2 (1 - \eta)\, f\!\left( \frac{\eta}{1 - \eta} \right), \qquad 0 < \eta < 1.
   $$

    1. 证明 $L(\eta)$ 是凹的、关于 $\tfrac12$ 对称、在 $\eta \to 0$ 或 $1$ 时趋于零，且贝叶斯风险差距 $\Delta_\ell(p, q) = D_f(p \,\|\, q)$。
    1. 对可微的 $L$ 和 $\hat\eta = \sigma(t)$，定义真实样本损失 $-\ell(t) = L(\hat\eta) + (1 - \hat\eta) L'(\hat\eta)$。证明 $-\ell(-t) = L(\hat\eta) - \hat\eta L'(\hat\eta)$，条件风险在 $\hat\eta = \eta$ 处取得最小值 $L(\eta)$，且 $-\ell(t) \geq 0$。
    1. 验证把这一构造应用于 Jensen–Shannon 散度可恢复出 logistic 损失。
   :exlabel:`ex_objectives-divergences-a-loss-can-reach`

[Discussions](https://d2l.discourse.group/t/36809)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §16.2]{.kicker}

对抗目标函数与散度<br>**分类收益与 $f$-散度 · 最优判别器链接 · Fenchel–Young $f$-GAN 对偶 · MMD 与 Wasserstein-1 IPM · 分离支撑上的梯度**
:::
:::

::: {.slide title="为什么 GAN 代码库提供一组可选的目标函数"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 总体散度饱和：**当支撑分离时（如 $\mathcal{N}(0, 1)$ vs. $\mathcal{N}(7, 1)$），$\mathrm{JS}(p, q)$ 与 $\log 2$ 相差不足 $0.1\%$，导数仅 $0.0013$。
- **2. 判别器函数类几何（$\mathcal{T}$）：**判别器 $D \in \mathcal{T}$ 是在两个支撑之间不连续地跳变，还是在空隙间维持非零的空间梯度 $\nabla_x D(x')$？
- **3. 生成器损失加权：**生成器损失是传递 $\nabla_x D(x')$（`w_ns ≈ 1`），还是将其乘以指数消失的权重（`w_sat ≈ e^D → 0`）？
:::

::: {.col .fig .big}
@fig:ch16-gan-three-stall
:::
:::
:::

::: {.slide title="对抗差异的一般模板"}
[统一表述]{.kicker}

::: {.cols .vc}
::: {.col}
$$d(p, q) = \sup_{T \in \mathcal{T}} \Big\{ \mathbb{E}_{x \sim p}\big[\ell_p(T(x))\big] + \mathbb{E}_{x' \sim q}\big[\ell_q(T(x'))\big] \Big\}$$

- **分类收益（$\mathcal{T}$ 无约束）：**非线性边际损失 $(\ell_p, \ell_q)$ 估计 $\lambda(x) = \log(p/q)$ 的单调链接，并计算 **$f$-散度**（配对下为乘积空间上的 JS）。
- **积分概率度量（$\mathcal{T}$ 受限）：**RKHS 球（**MMD**）或 1-Lipschitz 球（**$W_1$**）上的线性收益 $\ell_p(t) = t, \ell_q(t) = -t$。
- **测度空间中的凸性：**作为关于 $q$ 的线性期望的上确界，$d(p, q)$ 关于 $q$ 总是凸的（尽管关于生成器权重 $\theta$ 非凸）。
:::

::: {.col .fig}
@fig:ch16-gan-general-sup
:::
:::
:::

::: {.slide title="从后验概率到贝叶斯风险差距"}
[两结果直觉]{.kicker}

::: {.cols .vc}
::: {.col}
- **两状态示例（$p = (\frac{3}{4}, \frac{1}{4}), q = (\frac{1}{4}, \frac{3}{4})$）：**每种分类损失都在同一贝叶斯后验 $\eta(x) = \frac{p(x)}{p(x) + q(x)}$（正面 $\frac{3}{4}$，反面 $\frac{1}{4}$）与盲猜基线 $\eta = \frac{1}{2}$ 之间比较。
- **由贝叶斯风险差距 $\Delta_\ell = L(\frac{1}{2}) - \mathbb{E}_m[L(\eta)]$ 导出的散度：**
  - **Logistic：**$\log 2 - H_b(\frac{3}{4}) \approx 0.131\text{ nats} = \mathrm{JS}(p, q)$。
  - **平方（LSGAN）：**$\frac{1}{4} - \frac{3}{16} = \frac{1}{16} = \frac{1}{4}\chi^2(p \,\|\, m)$。
  - **Hinge：**$1 - \frac{1}{2} = \frac{1}{2} = \mathrm{TV}(p, q)$。
:::

::: {.col .fig .big}
@fig:ch16-gan-bayes-risk-gap
:::
:::
:::

::: {.slide title="定理：每种分类损失都是一个 f-散度"}
[贝叶斯风险差距]{.kicker}

::: {.cols .vc}
::: {.col}
$$\Delta_\ell(p, q) = D_f(p \,\|\, q), \qquad f(u) = L(\tfrac{1}{2}) - \frac{u + 1}{2}\,L\!\left(\frac{u}{u + 1}\right)$$

- **凹的条件贝叶斯风险：**$L(\eta) = \inf_t \{-\eta\,\ell(t) - (1 - \eta)\,\ell(-t)\}$ 作为 $\eta$ 的仿射函数的下确界，在 $[0, 1]$ 上是凹的。
- **凸的 $f$-散度生成元：**换元为密度比 $u = p(x)/q(x)$（此时 $\eta = u/(u+1)$）后，$f(u)$ 在 $[0, \infty)$ 上是凸的且 $f(1) = 0$。
- **单调判别器链接 $D^\star(\lambda)$：**逐点最优的判别器是对数密度比 $\lambda = \log(p/q)$ 的单调函数。
:::

::: {.col .fig}
@fig:ch16-gan-f-divergence
:::
:::
:::

::: {.slide title="标准分类损失与判别器链接"}
[边际损失分类]{.kicker}

每种边际损失给出一个散度差距 $\Delta_\ell$ 和一个最优判别器 $D^\star$，后者是 $\lambda = \log(p/q)$ 的单调**链接**：

| 目标函数 | 边际损失 $-\ell(t)$ | 贝叶斯风险 $L(\eta)$ | 差距 $\Delta_\ell(p, q)$ | 最优链接 $D^\star(\lambda)$ | 实用 $G$ 损失 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Logistic** | $\log(1 + e^{-t})$ | $H_b(\eta)$ | $\mathrm{JS}(p, q)$ | $\lambda$ | $-\log \sigma(D)$ |
| **最小二乘** | $\tfrac{1}{4}(1 - t)^2$ ($t = 2D - 1$) | $\eta(1 - \eta)$ | $\tfrac{1}{8}\int \frac{(p-q)^2}{p+q}$ | $\sigma(\lambda)$ | $\tfrac{1}{2}(D - 1)^2$ |
| **平方 hinge** | $\max(0, 1 - t)^2$ | $4\eta(1 - \eta)$ | $\tfrac{1}{2}\int \frac{(p-q)^2}{p+q}$ | $\tanh(\lambda / 2)$ | $-D$ |
| **Hinge** | $\max(0, 1 - t)$ | $2\min(\eta, 1 - \eta)$ | $\mathrm{TV}(p, q)$ | $\operatorname{sign}(\lambda)$ | $-D$ |

@objectives-loss-pairs
:::

::: {.slide title="Fenchel–Young 变分界（f-GAN）"}
[非对称与无界散度]{.kicker}

::: {.cols .vc}
::: {.col}
$$D_f(p \,\|\, q) \ge \mathbb{E}_{x \sim p}\big[T(x)\big] - \mathbb{E}_{x' \sim q}\big[f^*(T(x'))\big]$$

- **为何需要非对称收益 $\ell_p \neq \ell_q$：**任何对称边际损失的差距有界（$\Delta_\ell \le L(\frac{1}{2})$），无法表示如前向 KL $D_{\textrm{KL}}(p \,\|\, q)$ 这样的无界非对称散度。
- **Fenchel 共轭 $f^*(t) = \sup_u \{ut - f(u)\}$：**在 $T^\star(x) = f'(p(x)/q(x))$ 处取等；对前向 KL（$f(u) = u\log u$），$f^*(t) = e^{t-1}$，$T^\star(x) = 1 + \lambda(x)$。
:::

::: {.col .fig}
@fig:ch16-gan-fenchel-dual
:::
:::
:::

::: {.slide title="判别器链接函数的实证验证"}
[二维高斯混合基准]{.kicker}

我们针对固定的三分量二维高斯混合 $q$（$\mathrm{JS}(p, q) = 0.033$ nats，其中 $\lambda(x) = \log(p(x)/q(x))$ 处处有解析表达），从头训练三层 leaky-ReLU MLP 判别器（$2 \to 64 \to 64 \to 1$）$3{,}000$ 步：

::: {.cols .vc}
::: {.col}
- **精确恢复链接：**在 $300$ 个真实样本和 $300$ 个生成样本上评估，四个训练好的网络都跟住了各自理论上的 $\lambda$ 链接函数：
  - **Logistic：**恒等映射 $D^\star(\lambda) = \lambda$
  - **最小二乘：**sigmoid $D^\star(\lambda) = \sigma(\lambda)$
  - **Hinge：**阶跃函数 $D^\star(\lambda) = \operatorname{sign}(\lambda)$（在 $\lambda = 0$ 附近散布更宽，那里任何 $D \in [-1, 1]$ 都达到最优风险）
  - **前向 KL：**平移直线 $T^\star(\lambda) = 1 + \lambda$
:::

::: {.col .fig .big}
@!objectives-critic-links-1
:::
:::
:::

::: {.slide title="积分概率度量（IPM）与 MMD"}
[约束判别器类]{.kicker}

$f$-散度将无约束判别器与非线性收益配对，而**积分概率度量（IPM）**则在受限的对称函数类 $\mathcal{F}$ 上使用线性收益 $\ell_p(t) = t$ 和 $\ell_q(t) = -t$：

::: {.cols .vc}
::: {.col}
- **IPM 定义：**
  $$d_{\mathcal{F}}(p, q) = \sup_{T \in \mathcal{F}} \Big\{ \mathbb{E}_{x \sim p}\big[T(x)\big] - \mathbb{E}_{x' \sim q}\big[T(x')\big] \Big\}$$
- **最大均值差异（MMD；Gretton 等，2012）：**取 $\mathcal{F}$ 为带正定核 $k(x, x')$（如高斯 RBF $e^{-\|x - x'\|^2 / (2s^2)}$）的 RKHS 单位球，得到无需判别器网络的闭式平方距离：
  $$\mathrm{MMD}^2(p, q) = \mathbb{E}_{p,p}[k(x, \tilde{x})] + \mathbb{E}_{q,q}[k(x', \tilde{x}')] - 2\mathbb{E}_{p,q}[k(x, x')]$$
:::

::: {.col .fig}
@objectives-maximum-mean-discrepancy
:::
:::
:::

::: {.slide title="Wasserstein-1 距离与 Lipschitz 判别器"}
[最优传输对偶]{.kicker}

::: {.cols .vc}
::: {.col}
$$W_1(p, q) = \sup_{\|T\|_{\mathrm{Lip}} \le 1} \Big\{ \mathbb{E}_{x \sim p}\big[T(x)\big] - \mathbb{E}_{x' \sim q}\big[T(x')\big] \Big\}$$

- **Kantorovich–Rubinstein 对偶：**把 IPM 见证类 $\mathcal{F}$ 限制在 **1-Lipschitz 函数**（$|T(x) - T(y)| \le \|x - y\|$）上，恢复出推土机距离 $W_1(p, q)$。
- **三种神经实现机制：**权重裁剪（限制容量）、WGAN-GP 射线梯度惩罚（双侧的单位斜率目标在 $q = p$ 处制造势垒），以及谱归一化（$W \leftarrow W/\sigma_{\max}(W)$）。
:::

::: {.col .fig}
@fig:ch16-gan-w1-lipschitz
:::
:::
:::

::: {.slide title="高维中的样本复杂度：MMD 与 W₁"}
[统计缩放陷阱]{.kicker}

::: {.cols .vc}
::: {.col}
- **固定核 MMD（任何维数下 $O(n^{-1/2})$）：**无偏 U 统计量估计量 `mmd2_unbiased` 以与 $d_x$ 无关的参数化速率 $O(n^{-1/2})$ 收敛。
- **经验 $W_1$（$d_x > 2$ 时 $O(n^{-1/d_x})$）：**真正的经验最优传输受维数灾难之困（Weed & Bach, 2019）；WGAN 在实践中可行，是因为其光滑的神经架构充当了参数化的见证函数。
- **变分 $f$-GAN 的方差爆炸：**在前向 KL 对偶中，$e^{T^\star(x')-1} = p(x')/q(x')$ 的方差为 $\chi^2(p \,\|\, q)$，即便 $D_{\textrm{KL}}(p \,\|\, q) < \infty$ 它也可能发散。
:::

::: {.col .fig .big}
@fig:ch16-gan-sample-complexity
:::
:::
:::

::: {.slide title="总体散度斜率与分离程度" layout="tight"}
[远离数据处的梯度]{.kicker}

::: {.cols .vc}
::: {.col}
比较一维单位方差高斯分布 $p = \mathcal{N}(0, 1)$ 与 $q = \mathcal{N}(\mu, 1)$ 在分离度 $\mu > 0$ 下的表现，可以看出每个总体散度在分布分离时的响应：

- **Wasserstein-1（$W_1(p, q) = \mu$）：**在每个分离度 $\mu$ 下导数都恒为 $\frac{d}{d\mu}W_1 = 1$。
- **高斯核 $\mathrm{MMD}^2$（带宽 $s = 4$）：**
  $$\mathrm{MMD}^2(\mu) = \frac{2s}{\sqrt{s^2 + 2}}\!\left(1 - \exp\!\left(-\frac{\mu^2}{2(s^2 + 2)}\right)\right)$$
  其斜率在 $\mu = \sqrt{s^2 + 2} \approx 4.2$ 处达到峰值，随后按高斯尾部衰减。
- **Jensen–Shannon $\mathrm{JS}(p, q)$：**斜率从 $\mu = 1$ 时的 $0.20$ 降到 $\mu = 7$ 时的 $0.0013$，以及 $\mu = 20$ 时的 $1.5 \times 10^{-22}$。
:::

::: {.col}
@!objectives-divergence-against-separation
:::
:::
:::

::: {.slide title="支撑不相交时最优判别器的几何"}
[光滑判别器为何能提供梯度]{.kicker}

![](../img/mdl-gan-critics-separated.svg){.nostretch width=82%}

- **左（无约束 JS 判别器 $\log(p/q)$）：**在 $\operatorname{supp}(p)$ 上取值 $+\infty$，在 $\operatorname{supp}(q)$ 上取值 $-\infty$，在两团数据上空间斜率均为零。
- **中（$W_1$ Kantorovich 势函数）：**连接 $q$ 与 $p$ 的单位斜率线性斜坡，在整个间隙上提供恒定的回复梯度。
- **右（MMD 见证函数 $w(x) = \mathbb{E}_p[k(x, \cdot)] - \mathbb{E}_q[k(x, \cdot)]$）：**核凸起的光滑差，其尾部在与带宽 $s$ 相当的距离上朝 $p$ 倾斜。
:::

::: {.slide title="实现 MMD 与 WGAN-GP 梯度惩罚" layout="tight"}
[代码原语]{.kicker}

`mmd2_loss` 对多个带宽上的 RBF 核求和；`mmd2_median` 把一个带宽设为合并后小批量的成对距离中位数：

@-objectives-separated-start-losses[1-14]
:::

::: {.slide title="实现 MMD 与 WGAN-GP 梯度惩罚（续）" layout="tight"}
[代码原语]{.kicker}

`gradient_penalty` 在随机插值点 $\tilde{x} = uX + (1 - u)X'$ 处计算双侧 WGAN-GP 惩罚 $(|D'(x)| - 1)^2$ 或单侧 Lipschitz 惩罚 $\max(0, |D'(x)| - 1)^2$：

@objectives-separated-start-losses[15-]
:::

::: {.slide title="从分离起点训练的神经判别器" layout="code"}
[理论与神经实践]{.kicker}

我们用起点 $\theta_0 = 6.0$ 的一维位置生成器 $q_\theta = \mathcal{N}(\theta, 1)$（$x' = \theta + z$）拟合 $p = \mathcal{N}(0, 1)$，对 $\theta$ 使用普通 SGD（因此步长直接反映梯度大小），对手是每次生成器步更新 $5$ 次的 2 层 ReLU MLP 判别器：

@!objectives-separated-start-runs

::: {.d2l-note}
**为什么有限的神经判别器在 logistic 与 hinge 损失下也能移动：**尽管*无约束*的最优 hinge 判别器 $\operatorname{sign}(\lambda)$ 在两团数据上都是平的，有限的 ReLU MLP 仍会以 $1.1\text{--}1.7$ 的斜率在间隙上线性插值。只要训练出的判别器在 $x'$ 处斜率非零**且**生成器损失不饱和，远处的生成器就会移动（`logistic, NS` 在第 $400$ 步前到达；`logistic, sat.` 停滞在 $5.76$）。
:::
:::

::: {.slide title="为什么双侧 WGAN-GP 在平衡点过冲"}
[单位斜率势垒陷阱]{.kicker}

两条 $W_1$ 臂都在第 $500$ 步附近把生成器拉到 $|\theta| < 0.5$，但每次双侧 `W1 + GP` 运行随后都会过冲（$|\theta| > 1.1$，最高 $> 7$），而每次单侧 `W1 + 1-sided GP` 运行都稳定在距原点 $0.06$ 以内：

@!objectives-separated-start-w1-critics

- **零斜率势垒：**一旦 $\theta$ 越过 $0$，判别器必须把斜率 $D'$ 从负反转为正。由于双侧惩罚 $\gamma(|D'| - 1)^2$ 在 $D' = 0$ 处收取 $\gamma$ 的代价，判别器要么被困在旧的斜率符号上（把 $\theta$ 推向外），要么让所有隐藏 ReLU 单元死亡（`active = 0`）。
- **单侧补救：**惩罚 $\gamma\max(0, |D'| - 1)^2$ 在 $|D'| \le 1$ 时不收取任何代价，允许判别器斜率在 $q$ 逼近 $p$ 时自由穿过零。
:::

::: {.slide title="在二维高斯混合上比较五种目标函数" layout="tight"}
[支撑重叠基准]{.kicker}

::: {.cols .vc}
::: {.col}
当初始生成器已经与数据重叠时（在我们的三分量二维高斯混合上 $\mathrm{JS}(p, q_0) = 0.529$ nats），我们在三条随机种子上比较五种目标函数各 $6{,}000$ 步交替训练：

- **五个非饱和目标全部收敛：**每条臂都把 $\mathrm{JS}(p, q_t)$ 从 $0.529$ nats 降到千分之几 nat 或更低。
- **直接多带宽 MMD（$s \in \{0.5, 1, 2\}$）：**无需判别器网络，取得最紧的最终拟合（$0.0001$ nats）。
- **光滑链接与 hinge 阶跃链接：**logistic、最小二乘和平方 hinge 都达到 $\le 0.0024$ nats，而不连续的 hinge 链接（$\operatorname{sign}\lambda$）平台略高（$0.003\text{--}0.007$ nats）。
:::

::: {.col}
@!objectives-one-testbed-four-losses-6[out=2]
:::
:::
:::

::: {.slide title="在二维高斯混合上比较五种目标函数（续）"}
[支撑重叠基准]{.kicker}

对每个目标和每条种子，最后 2,000 步上 JS 的中位数，以及 JS 首次降到 $0.1$ 和 $0.01$ 以下的步数：

@!objectives-one-testbed-four-losses-6[out=1]
:::

::: {.slide title="概念检查：散度、链接与判别器"}
[检验你的理解]{.kicker}

检验你对对抗目标函数与积分概率度量的理解：

1. **零一损失与前向 KL：**零一分类损失的条件贝叶斯风险为 $L(\eta) = \min(\eta, 1 - \eta)$。它的贝叶斯风险差距 $\Delta_\ell(p, q)$ 是多少？为什么任何对称的非负分类损失都无法计算前向 KL 散度 $D_{\textrm{KL}}(p \,\|\, q)$？
2. **MMD 梯度峰值距离：**对一维单位方差高斯分布 $p = \mathcal{N}(0, 1)$ 和 $q = \mathcal{N}(\mu, 1)$，在带宽 $s = 4$ 的高斯 RBF 核下，梯度 $\frac{d}{d\mu}\mathrm{MMD}^2(p, q)$ 在什么分离度 $\mu$ 处最大？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. $L(\frac{1}{2}) - \mathbb{E}_m[\min(\eta, 1 - \eta)]$ $= \frac{1}{2}\int |p - q|\,\frac{dx}{2}$ $= \mathbf{\frac{1}{2}\mathrm{TV}(p, q)}$（hinge 差距的一半）。任何非负损失都有 $L(\eta) \ge 0$，故其差距有上界 $\Delta_\ell(p, q) \le L(\frac{1}{2}) < \infty$，而 $D_{\textrm{KL}}(p \,\|\, q)$ 无界且非对称。
2. 对 $1 - \exp(-\mu^2 / (2(s^2 + 2)))$ 关于 $\mu$ 求导得 $\propto \mu\exp(-\mu^2 / (2(s^2 + 2)))$，在 $\mu = \sqrt{s^2 + 2} = \sqrt{18} \approx \mathbf{4.24}$ 处最大。
:::
:::

::: {.slide title="概念检查：散度、链接与判别器（续）"}
[检验你的理解]{.kicker}

3. **为什么 hinge 判别器仍能移动分离的生成器：**在理论最优点 $D^\star(x) = \operatorname{sign}(\lambda(x))$ 处，hinge 判别器除决策边界外处处导数为 $0$。为什么我们训练出的 hinge 判别器仍把 $\theta_0 = 6$ 推到了 $0$？

::: {.d2l-note .fragment .fade-up}
**答案：**

3. 用有限步数训练的有限分段线性 ReLU 网络不会从 $+1$ 不连续地跳到 $-1$；它以 $\approx 1.1\text{--}1.7$ 的斜率在两团数据间的空隙上线性插值，而线性生成器损失 $-D(x')$ 把这个斜率直接传给 $\theta$。
:::
:::

::: {.slide title="小结：对抗目标函数与散度"}
[要点]{.kicker}

| 目标函数族 | 判别器损失 / 约束 | 总体差异 | 最优判别器 $D^\star$ | 分离支撑上的行为 |
| :--- | :--- | :--- | :--- | :--- |
| **Logistic（非饱和）** | $\operatorname{softplus}(-D(x)) + \operatorname{softplus}(D(x'))$ | $\mathrm{JS}(p, q)$（$G$ 下降 $2\,D_{\textrm{KL}}(m \,\|\, p)$） | $\lambda(x) = \log \frac{p(x)}{q(x)}$ | 总体 $\mathrm{JS}$ 饱和；神经判别器 + $w_{\textrm{ns}}$ 仍能移动 $G$ |
| **最小二乘（LSGAN）** | $\frac{1}{2}(D(x) - 1)^2 + \frac{1}{2}D(x')^2$ | $\frac{1}{8}\int \frac{(p - q)^2}{p + q}$（$\frac{1}{4}\chi^2(p \,\|\, m)$） | $\sigma(\lambda(x)) = \frac{p(x)}{p(x) + q(x)}$ | 有界链接 $\sigma(\lambda) \in (0, 1)$ 在远处尾部变平 |
| **Hinge / 平方 Hinge** | $\max(0, 1 - D(x)) + \max(0, 1 + D(x'))$ | $\mathrm{TV}(p, q)$（平方 hinge 为 $\chi^2(p \,\|\, m)$） | $\operatorname{sign}(\lambda(x))$（或 $\tanh \frac{\lambda}{2}$） | 配以 $\kappa$-Lipschitz 判别器时线性斜率延伸到 $2/\kappa$ |
:::

::: {.slide title="小结：对抗目标函数与散度（续）"}
[要点]{.kicker}

| 目标函数族 | 判别器损失 / 约束 | 总体差异 | 最优判别器 $D^\star$ | 分离支撑上的行为 |
| :--- | :--- | :--- | :--- | :--- |
| **$f$-GAN 对偶界** | $-\mathbb{E}_p[T(x)] + \mathbb{E}_q[f^*(T(x'))]$ | 任意 $f$-散度 $D_f(p \,\|\, q)$ | $f'(p(x)/q(x))$ | 可针对前向 KL（$1 + \lambda$），但估计量方差高 |
| **核 MMD** | 闭式 U 统计量（无判别器网络） | RKHS 球中的 $\mathrm{MMD}^2(p, q)$ | 见证函数 $\mathbb{E}_p[k(x, \cdot)] - \mathbb{E}_q[k(x, \cdot)]$ | 任何维数下 $O(n^{-1/2})$；在带宽 $s$ 内斜率强 |
| **Wasserstein-1（$W_1$）** | $\mathbb{E}_q[T(x')] - \mathbb{E}_p[T(x)]$ + Lipschitz 正则 | $W_1(p, q)$（推土机距离） | Kantorovich 势函数（$\|\nabla T^\star\| = 1$） | 所有距离上单位斜率；双侧 GP 在 $q = p$ 处过冲 |
:::
