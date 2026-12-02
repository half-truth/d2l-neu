# 梯度惩罚与收敛
:label:`sec_gan_convergence`

在 :numref:`sec_basic_gan` 的 Fashion-MNIST 实验中，判别器损失和生成器损失都没有稳定到各自的理论均衡值。这究竟是交替梯度下降收敛得太慢，还是它可能围绕均衡点无限旋转而无法到达？:numref:`sec_basic_gan`–:numref:`sec_gan_relativistic` 的总体发散分析刻画了 critic 恰好处于最优值 $D^\star$ 时的极小极大目标，但实践中两个网络都以小的同步或交替梯度步进行更新，每次更新都会改变另一个网络的目标。

为了直接分析梯度训练的动力学，:citet:`Mescheder.Geiger.Nowozin.2018` 提出了 *Dirac-GAN*——一个极简的两参数问题，由点质量数据分布、点质量生成器和线性 critic 组成。即使在这个两参数系统上，未加正则化的梯度下降也无法收敛，而对 critic 输入梯度的平方范数施加惩罚（$R_1$ 与 $R_2$）则使均衡点局部渐近稳定。将这些零中心梯度惩罚与 :numref:`sec_gan_relativistic` 的相对论配对目标相结合，便得到本章其余部分所使用的 R3GAN 配方 :cite:`Huang.Gokaslan.Kuleshov.ea.2024`。

```{.python .input #convergence-gradient-penalties-and-convergence}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #convergence-gradient-penalties-and-convergence}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## Dirac-GAN

### 两参数极小极大系统

设数据分布为原点处的点质量 $p = \delta_0$，生成器在 $\theta \in \mathbb{R}$ 处放置一个点质量 $q_\theta = \delta_\theta$（因此当且仅当 $\theta = 0$ 时 $q_\theta = p$），critic 为无偏置的线性函数 $D_\psi(x) = \psi x$。在对称间隔目标 $V_\ell(D) = \mathbb{E}_{x \sim p}[\ell(D(x))] + \mathbb{E}_{x' \sim q}[\ell(-D(x'))]$（:numref:`sec_gan_objectives`）下，两个期望都化简为单点求值：

$$
\begin{aligned}
V(\theta, \psi) &= \ell\big(D_\psi(0)\big) + \ell\big({-D_\psi(\theta)}\big) \\
&= \ell(0) + \ell(-\psi\theta).
\end{aligned}
$$
:eqlabel:`eq_gan_dirac_value`

我们取 logistic 收益 $\ell(t) = \log \sigma(t)$，它满足 $\ell'(t) = \sigma(-t) > 0$ 和 $\ell''(t) = -\sigma(t)\sigma(-t) < 0$，且 $\ell'(0) = \tfrac12$、$\ell''(0) = -\tfrac14$。

对任意 $\theta \neq 0$，$p$ 与 $q_\theta$ 的支撑不相交：在 $\psi$ 上最大化 $V(\theta, \psi)$ 会把 $\psi\theta \to -\infty$，从而对一切 $\theta \neq 0$ 得到常值 $\sup_\psi V(\theta, \psi) = \ell(0)$，它对 $\theta$ 的梯度为零。

### 连续时间中的无阻尼振荡

梯度训练并不去求解 $\sup_\psi V(\theta, \psi)$，而是从当前值出发增量式地更新 $\theta$ 和 $\psi$。:eqref:`eq_gan_dirac_value` 的唯一驻点是均衡点 $(\theta, \psi) = (0, 0)$。在连续时间的同步梯度流（$\dot\theta = -\partial_\theta V$、$\dot\psi = +\partial_\psi V$）下，

$$
\begin{aligned}
\dot\theta &= -\partial_\theta V = \psi\, \ell'(-\psi\theta), \\
\dot\psi &= +\partial_\psi V = -\theta\, \ell'(-\psi\theta).
\end{aligned}
$$
:eqlabel:`eq_gan_dirac_flow`

由于速度向量 $\mathbf{u}(\theta, \psi) = \ell'(-\psi\theta)\,(\psi, -\theta)$ 处处与状态向量 $(\theta, \psi)$ 正交，到原点的距离平方守恒：

$$
\begin{aligned}
\frac{d}{dt}\big(\theta^2 + \psi^2\big)
&= 2\theta\psi\,\ell'(-\psi\theta) - 2\psi\theta\,\ell'(-\psi\theta) = 0 .
\end{aligned}
$$

对任何严格递增的收益函数 $\ell$，每条轨迹都是围绕 $(0, 0)$、半径恒定的闭合圆周：生成器参数 $\theta$ 在 $0$ 附近来回振荡，永不收敛。

将 :eqref:`eq_gan_dirac_flow` 在 $(\theta, \psi) = (0, 0)$ 附近线性化（:numref:`subsec_mdl-ode-linearization`），得到 Jacobian 矩阵与特征值：

$$
J = \begin{pmatrix} 0 & \ell'(0) \\ -\ell'(0) & 0 \end{pmatrix},
\qquad
\nu_{1,2} = \pm\, i\, \ell'(0).
$$
:eqlabel:`eq_gan_dirac_eigs`

纯虚特征值对应于线性*中心*（即双线性鞍点问题 $\min_\theta \max_\psi \theta\psi$，:citet:`Daskalakis.Ilyas.Syrgkanis.ea.2018`）。注意标量因子 $\ell'(-\psi\theta) = \sigma(D_\psi(\theta)) = w_{\textrm{sat}}$ 同时乘在两个分量上，因此只是在圆周上重新缩放了角速度。

### 离散时间中的外旋螺线与极限带

在离散时间中，步长为 $h > 0$ 的同步梯度下降按 $(\theta, \psi) \mapsto (\theta, \psi) + h\,\mathbf{u}(\theta, \psi)$ 更新。由于 $\mathbf{u}(\theta, \psi) \perp (\theta, \psi)$，勾股定理给出：

$$
\begin{aligned}
\big\| (\theta, \psi) + h\, \mathbf{u} \big\|^2
&= \big\| (\theta, \psi) \big\|^2 + h^2 \big\| \mathbf{u} \big\|^2 .
\end{aligned}
$$

因此，对任何 $h > 0$，每个同步离散步都严格*增大*到均衡点的距离，使迭代点呈螺线向外扩散（练习 :exref:`ex_convergence-discrete-simultaneous-update-dirac`）。

交替梯度更新（先更新 $\psi$，再用更新后的 $\psi$ 更新 $\theta$）的结果稍好一些：在 $(0, 0)$ 附近，每个半步都是保持面积的线性剪切，因此复合 Jacobian 的行列式为 $1$。当 $h\,\ell'(0) \leq 2$ 时，两个特征值都位于单位圆上 :cite:`Mescheder.Geiger.Nowozin.2018`，所以交替迭代在围绕原点的有界带内旋转而不收敛（练习 :exref:`ex_convergence-alternating-updates`）。无论是非饱和生成器损失（它在原点处的线性化 $J$ 相同），还是相对论配对损失（$\ell(D_\psi(0) - D_\psi(\theta)) = \ell(-\psi\theta)$，梯度场完全一样），都不改变这些局部特征值。

## 零中心梯度惩罚

要使均衡点 $(\theta, \psi) = (0, 0)$ 局部渐近稳定，必须把 Jacobian 的特征值从虚轴移入开的左半平面 $\operatorname{Re}(\nu) < 0$。由于均衡处的 critic 必须是平坦的（当 $q = p$ 时 $\nabla_x D^\star(x) = 0$），惩罚 critic 输入梯度的平方范数会在不移动均衡点 $q = p$ 的前提下给 critic 添加阻尼。

:citet:`Mescheder.Geiger.Nowozin.2018` 定义了两个*零中心梯度惩罚* $R_1$（在真实数据 $x \sim p$ 上求值）和 $R_2$（在生成样本 $x' \sim q$ 上求值）：

$$
\begin{aligned}
R_1 &= \frac{\gamma}{2}\, \mathbb{E}_{x \sim p}\Big[ \big\| \nabla_x D(x) \big\|^2 \Big], \\
R_2 &= \frac{\gamma}{2}\, \mathbb{E}_{x' \sim q}\Big[ \big\| \nabla_{x'} D(x') \big\|^2 \Big],
\end{aligned}
$$
:eqlabel:`eq_gan_r1r2`

其中惩罚权重 $\gamma > 0$。critic 最大化 $V_\ell(D) - R_1 - R_2$，而生成器目标不变。记 $m = (p + q)/2$，两项之和是混合分布下的期望平方梯度范数：

$$
\begin{aligned}
R_1 + R_2 &= \gamma\, \mathbb{E}_{x \sim m}\Big[ \big\| \nabla_x D(x) \big\|^2 \Big],
\qquad m = \frac{p + q}{2}.
\end{aligned}
$$
:eqlabel:`eq_gan_r1r2_sum`

### 阻尼 Dirac-GAN

对线性 critic $D_\psi(x) = \psi x$，处处有 $\nabla_x D_\psi(x) = \psi$，故 $R_1 = R_2 = \tfrac{\gamma}{2}\psi^2$。从 critic 目标中减去 $\tfrac{\gamma}{2}\psi^2$ 会给 $\dot\psi$ 添加一个线性阻尼项 $-\gamma\psi$（若同时计入 $R_1$ 和 $R_2$ 则为 $-2\gamma\psi$）：

$$
\dot\theta = \psi\,\ell'(-\psi\theta),
\qquad
\dot\psi = -\theta\,\ell'(-\psi\theta) - \gamma\psi .
$$

$(0, 0)$ 处的 Jacobian 及其特征值变为：

$$
J_\gamma = \begin{pmatrix} 0 & \ell'(0) \\ -\ell'(0) & -\gamma \end{pmatrix},
\qquad
\nu_{1,2} \;=\; -\frac{\gamma}{2} \pm \sqrt{ \frac{\gamma^2}{4} - \ell'(0)^2 } .
$$
:eqlabel:`eq_gan_dirac_pen`

对每个 $\gamma > 0$，两个特征值都具有严格为负的实部（$\operatorname{Re}(\nu_{1,2}) < 0$），因此均衡点 $(0, 0)$ 局部指数稳定。特征多项式 $\nu^2 + \gamma\nu + \ell'(0)^2 = 0$ 与阻尼谐振子（:numref:`subsec_mdl-ode-linearization`）的特征多项式完全相同，共有三种状态：

1. *欠阻尼*（$\gamma < 2\ell'(0)$）：具有实部 $-\gamma/2$ 的共轭复特征值；轨迹呈螺线向内收缩（当 $h < \gamma / \ell'(0)^2$ 时在同步 Euler 步下收敛，练习 :exref:`ex_convergence-discrete-simultaneous-update-dirac`）。
2. *临界阻尼*（$\gamma = 2\ell'(0)$，即对 logistic 损失 $\gamma = 1$）：重实特征值 $\nu = -\ell'(0)$，给出最快的非振荡衰减。
3. *过阻尼*（$\gamma > 2\ell'(0)$）：两个负实特征值，慢模态 $\nu \approx -\ell'(0)^2/\gamma$ 随 $\gamma$ 增大而衰减得更慢。

### 相图

我们从 $(\theta_0, \psi_0) = (1, 1)$（初始半径 $\sqrt{2} \approx 1.41$）出发，用四阶 Runge–Kutta（`rk4_step`）、同步前向 Euler（`euler_step`）和交替梯度更新（`alt_step`）积分 :eqref:`eq_gan_dirac_flow`，以验证这几种状态。

```{.python .input #convergence-phase-portraits}
%%tab pytorch, jax
def dirac_field(theta, psi, gamma=0.0):
    """Simultaneous gradient field of the Dirac-GAN with the logistic loss."""
    w = 1.0 / (1.0 + np.exp(-psi * theta))      # l'(-psi theta) = w_sat
    return np.array([psi * w, -theta * w - gamma * psi])

def euler_step(x, h, gamma):                     # one simultaneous step
    return x + h * dirac_field(*x, gamma)

def alt_step(x, h, gamma):                       # critic first, then generator
    theta, psi = x
    psi = psi + h * dirac_field(theta, psi, gamma)[1]
    return np.array([theta + h * dirac_field(theta, psi, gamma)[0], psi])

def rk4_step(x, h, gamma):                       # one RK4 step of the ODE
    k1 = dirac_field(*x, gamma)
    k2 = dirac_field(*(x + h / 2 * k1), gamma)
    k3 = dirac_field(*(x + h / 2 * k2), gamma)
    k4 = dirac_field(*(x + h * k3), gamma)
    return x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

def trajectory(step, x0, h, steps, gamma=0.0):
    xs = [np.array(x0)]
    for _ in range(steps):
        xs.append(step(xs[-1], h, gamma))
    return np.stack(xs)
```

所有路径都从红点 $(\theta, \psi) = (1, 1)$ 出发，距黑色十字处的均衡点为 $\sqrt 2 \approx 1.41$。左图显示流场。中图显示步长 $h = 0.2$ 的 300 个同步步与 2,000 个交替步。右图显示同样步长下带惩罚的 300 个同步步，其中 $\gamma = 0.3$ 处于欠阻尼状态，$\gamma = 1$ 为临界阻尼。

```{.python .input #convergence-phase-portraits-1}
%%tab pytorch, jax
x0 = np.array([1.0, 1.0])
panels = {'flow': {'RK4': trajectory(rk4_step, x0, 0.05, 800)},
          'steps': {'simultaneous': trajectory(euler_step, x0, 0.2, 300),
                    'alternating': trajectory(alt_step, x0, 0.2, 2000)},
          'penalized': {
              'gamma = 0.3': trajectory(euler_step, x0, 0.2, 300, gamma=0.3),
              'gamma = 1': trajectory(euler_step, x0, 0.2, 300, gamma=1.0)}}
fig, axes = d2l.plt.subplots(1, 3, figsize=(9.5, 3.4))
for ax, (title, paths) in zip(axes, panels.items()):
    for name, P in paths.items():
        r = np.linalg.norm(P, axis=1)            # distance to the equilibrium
        late = r[len(r) // 2:]
        print(f'{title}, {name}: {r[0]:.3g} -> {r[-1]:.3g} in {len(r) - 1} '
              f'steps; second half in [{late.min():.3g}, {late.max():.3g}]')
    lim = 1.25 * max(np.abs(P).max() for P in paths.values())
    d2l.plot([P[:, 0] for P in paths.values()] + [x0[:1], [0.0]],
             [P[:, 1] for P in paths.values()] + [x0[1:], [0.0]],
             r'$\theta$', r'$\psi$', list(paths) if len(paths) > 1 else None,
             xlim=(-lim, lim), ylim=(-lim, lim), axes=ax,
             fmts=('C0-', 'C1-')[:len(paths)] + ('C3o', 'k+'),
             legend_loc='lower right' if title == 'penalized' else None)
    ax.set_title(title)
    ax.set_aspect('equal')
fig.tight_layout()
```

相图证实了上述预测：连续流（`RK4`）在半径 $1.41$ 的圆上旋转，同步 Euler 步在 300 步后沿螺线扩散到半径 $2.87$，交替步在 $[1.34, 1.42]$ 内旋转，而加入零中心惩罚则使同步 Euler 步直接抵达原点（欠阻尼 $\gamma = 0.3$ 时为 $6.5 \times 10^{-4}$，临界阻尼 $\gamma = 1$ 时为 $7 \times 10^{-12}$）。

### 一般网络的局部收敛与惩罚比较

:citet:`Mescheder.Geiger.Nowozin.2018` 将这一局部稳定性分析从两参数 Dirac-GAN 推广到一般神经网络：在生成器表示数据分布 $p$、critic 在 $\operatorname{supp}(p)$ 上平坦的均衡点附近，只要 critic 具有足够的局部容量来检测生成器的一阶扰动，带 $R_1$ 或 $R_2$ 的同步与交替梯度更新（以及满足 $\ell'(0) \neq 0, \ell''(0) < 0$ 的严格凹损失）就指数收敛到均衡流形（:citet:`Huang.Gokaslan.Kuleshov.ea.2024` 为相对论配对目标建立了类似的局部定理）。

这一分析还解释了两个实践中的设计选择：

- **零中心（$R_1, R_2$）惩罚 vs. 单中心（WGAN-GP）惩罚：** WGAN-GP 惩罚 $(\|\nabla_x D\| - 1)^2$，迫使 critic 即使在 $q = p$ 时也保持单位斜率。在收益为线性 $\ell(t) = t$ 的 Dirac-GAN 上，单中心惩罚使生成器无法收敛到 $\theta = 0$。当 $\gamma \geq 2$ 时，生成器停在 $|\theta| = \gamma$ 处，Wasserstein 梯度与惩罚相平衡；$\gamma$ 更小时生成器会越过该点并持续循环（练习 :exref:`ex_convergence-one-centered-dynamics`）。
- **同时使用 $R_1$ 和 $R_2$ vs. 仅用 $R_1$：** 在 $q = p$ 附近，$R_1$ 与 $R_2$ 等价。但远离均衡时，$R_1$ 只惩罚 critic 在真实数据点 $x \sim p$ 处的斜率，而其在生成点 $x' \sim q$ 处的斜率不受约束（例如 $D_c(x) = -cx^2$ 在 $p = \delta_0$ 处斜率为零，故 $R_1 = 0$，允许 $c \to \infty$ 并在 $x' = 1$ 处产生爆炸的生成器梯度；练习 :exref:`ex_convergence-one-sided-penalty`）。加入 $R_2$ 则能同时约束 critic 在生成样本处的梯度。

## 梯度惩罚对价值函数的影响

零中心惩罚 $R_1 + R_2 = \gamma\,\mathbb{E}_m[\|\nabla_x D\|^2]$ 会如何改变生成器在均衡点附近最小化的散度？

### 局部二次近似与高斯偏移

在 $q = p$ 附近，最优 critic $D$ 很小。将 $\ell(t) \approx \ell(0) + \ell'(0)t - \tfrac12|\ell''(0)|t^2$ 在 $V_\ell(D)$ 中展开到 $D$ 的二阶，得到：

$$
\begin{aligned}
V_\ell(D) &\approx 2\ell(0) + \ell'(0)\, \langle p - q,\, D \rangle - |\ell''(0)| \int m\, D^2 ,
\end{aligned}
$$

其中 $\langle p - q, D \rangle = \mathbb{E}_p[D] - \mathbb{E}_q[D]$。考虑两个单位方差、相隔小偏移 $\mu$ 的高斯分布 $p = \mathcal{N}(0, 1)$ 与 $q = \mathcal{N}(\mu, 1)$，以及线性 critic $D(x) = cx$。在 $\mu$ 的首阶，$\langle p - q, D \rangle = -c\mu$，$\int m\,D^2 \approx c^2$，惩罚为 $\gamma\int m\,\|\nabla_x D\|^2 = \gamma c^2$。对该凹二次型 $-\ell'(0)\mu c - (|\ell''(0)| + \gamma)c^2$ 在 $c$ 上最大化，得到最优斜率 $c^\star = -\frac{\ell'(0)\mu}{2(|\ell''(0)| + \gamma)}$ 与价值：

$$
\begin{aligned}
\frac{\ell'(0)^2 \mu^2}{4\,(|\ell''(0)| + \gamma)} &= \frac{\mu^2}{4 + 16\gamma} \\
&\text{for the logistic loss, at slope } c^\star = -\frac{\mu}{1 + 4\gamma} .
\end{aligned}
$$

因此，惩罚把 critic 的斜率和局部价值都缩小了因子 $1 + 4\gamma$。当 $\gamma = 0$ 时，我们恢复 $\mu^2/4 \approx 2\,\mathrm{JS}(p, q)$；$\gamma$ 很大时，价值按 $\mu^2/(16\gamma) = \tfrac{\ell'(0)^2}{4\gamma} W_2(p, q)^2$ 缩放。下面我们在一维网格上用牛顿法计算带惩罚的精确最优值，以验证这个闭式近似。

```{.python .input #convergence-a-gaussian-shift}
%%tab pytorch, jax
def penalized_value(p, q, gamma, x, newton_steps=30):
    """Value of the logistic game minus gamma E_m[D'^2], on a grid."""
    dx, m = x[1] - x[0], (p + q) / 2
    diff = np.diff(np.eye(len(x)), axis=0) / dx       # D -> D'
    K = 2 * gamma * dx * diff.T @ (((m[1:] + m[:-1]) / 2)[:, None] * diff)
    D = np.zeros_like(x)
    for _ in range(newton_steps):                     # Newton ascent on D
        s = 1 / (1 + np.exp(-D))                      # sigma(D)
        grad = (p * (1 - s) - q * s) * dx - K @ D     # gradient of the value
        neg_hess = np.diag(2 * m * s * (1 - s) * dx) + K  # minus its Hessian
        D = D + np.linalg.solve(neg_hess, grad)
    value = -(p * np.logaddexp(0, -D) + q * np.logaddexp(0, D)).sum() * dx
    return value - D @ K @ D / 2 + 2 * np.log(2)       # minus 2 l(0)

x = np.linspace(-8, 8, 401)
for mu in (0.2, 1, 3):
    p, q = [np.exp(-(x - c) ** 2 / 2) / np.sqrt(2 * np.pi) for c in (0, mu)]
    for gamma in (0, 0.01, 1, 10):
        exact = penalized_value(p, q, gamma, x)
        local = mu ** 2 / (4 + 16 * gamma)
        large = mu ** 2 / (16 * gamma) if gamma else np.inf
        print(f'mu {mu:>3}, gamma {gamma:>4}: exact {exact:.3e}, local '
              f'{local:.3e} ({local / exact:.2f}x), large-gamma {large:.3e} '
              f'({large / exact:.2f}x)')
```

对于小偏移（$\mu = 0.2$），二次公式 $\mu^2/(4 + 16\gamma)$ 在所有 $\gamma$ 下与精确数值解的偏差都在 1% 以内。

### 对偶 Sobolev 范数与低通滤波

对均衡附近一般的分布 $p$ 和 $q$，通过分部积分可把梯度惩罚写成 $\int m\,\|\nabla_x D\|^2 = \langle D, \mathcal{L}_m D \rangle$，其中 $\mathcal{L}_m D = -\nabla \cdot (m \nabla D)$ 是以 $m$ 加权的拉普拉斯算子。在所有函数 $D$ 上最大化局部二次近似，得到（练习 :exref:`ex_convergence-prove-eqref-eq-gan`）：

$$
\begin{aligned}
&\sup_{D} \Big\{ \ell'(0)\, \langle p - q,\, D \rangle - |\ell''(0)| \int m\, D^2 - \gamma \int m\, \| \nabla_x D \|^2 \Big\} \\
&\qquad = \frac{\ell'(0)^2}{4}\, \big\langle p - q,\, \big(|\ell''(0)|\, m + \gamma \mathcal{L}_m\big)^{-1} (p - q) \big\rangle .
\end{aligned}
$$
:eqlabel:`eq_gan_local_value`

当 $\gamma \to 0$ 时，它化为 $\tfrac{\ell'(0)^2}{4|\ell''(0)|} \int (p - q)^2/m \approx 2\,\mathrm{JS}(p, q)$。当 $\gamma \to \infty$ 时，它趋于*对偶 Sobolev 范数* $\dot H^{-1}(m)$ 平方的一个倍数：

$$
\begin{aligned}
&\frac{\ell'(0)^2}{4\gamma}\, \big\| p - q \big\|^2_{\dot H^{-1}(m)}, \\
&\|v\|_{\dot H^{-1}(m)} = \sup\Big\{ \langle v, D\rangle : \int m \|\nabla_x D\|^2 \leq 1 \Big\}.
\end{aligned}
$$
:eqlabel:`eq_gan_sobolev`

在 $m$ 近似均匀的区域内，$\mathcal{L}_m$ 把波数为 $\omega$ 的傅里叶模式乘以 $m\omega^2$，使该模式的权重从 $|\ell''(0)|^{-1}$ 变为 $(|\ell''(0)| + \gamma\omega^2)^{-1}$。因此，$R_1 + R_2$ 相当于对 $p - q$ 施加一个空间*低通滤波器*，截止长度尺度为 $\sqrt{\gamma / |\ell''(0)|}$（logistic 损失下为 $2\sqrt{\gamma}$）。由于 $\nabla_x D$ 的单位是长度的倒数，$\gamma$ 的单位是长度的平方，并随数据分辨率和范数缩放。还要注意，$R_1 + R_2$ 只在 $m = (p+q)/2$ 的支撑上惩罚 $\nabla_x D$；在支撑不相交时的空白区域之间，梯度仍依赖神经网络 critic 的平滑性（练习 :exref:`ex_convergence-penalized-best-response`）。

## R3GAN 配方

R3GAN :cite:`Huang.Gokaslan.Kuleshov.ea.2024` 将相对论配对损失（`d2l.rpgan_loss_D` 和 `d2l.rpgan_loss_G`，见 :numref:`sec_gan_relativistic`）与两个零中心梯度惩罚 $R_1$ 和 $R_2$ 相结合。

### 损失与惩罚的实现

为了对比，我们还保存 `gan_loss_D` 和 `gan_loss_G`，它们以相同的 `(critic, real, fake)` 签名实现 :numref:`sec_basic_gan` 的经典 logistic 判别器损失和非饱和生成器损失。

```{.python .input #convergence-the-loss-in-code}
%%tab pytorch
#@save
def gan_loss_D(critic, real, fake):
    """Logistic critic loss -E[log sigma(D(x))] - E[log sigma(-D(x'))]: the
    sum of two batch means, 2 log 2 at equilibrium, as update_D."""
    return F.softplus(-critic(real)).mean() + F.softplus(critic(fake)).mean()

#@save
def gan_loss_G(critic, real, fake):
    """Non-saturating generator loss -E[log sigma(D(x'))]; real is unused."""
    return F.softplus(-critic(fake)).mean()
```

```{.python .input #convergence-the-loss-in-code}
%%tab jax
#@save
def gan_loss_D(critic, real, fake):
    """Logistic critic loss -E[log sigma(D(x))] - E[log sigma(-D(x'))]: the
    sum of two batch means, 2 log 2 at equilibrium, as update_D."""
    return (jax.nn.softplus(-critic(real)).mean()
            + jax.nn.softplus(critic(fake)).mean())

#@save
def gan_loss_G(critic, real, fake):
    """Non-saturating generator loss -E[log sigma(D(x'))]; real is unused."""
    return jax.nn.softplus(-critic(fake)).mean()
```

惩罚函数在乘以因子 $\gamma/2$ 之前，返回两个批次上的逐样本平方输入梯度。它对输入批次求 critic 各分数*之和*的导数：每个分数只依赖于自己所在的行，因此一次反向传播就能得到每个样本的输入梯度（会混合各行的批量归一化会破坏这一点）。输入梯度保留在自动微分图中，因此优化器可以再对 critic 的参数求惩罚的导数。样本保持为常数。第二次求导使得带惩罚的 critic 步大约要花两次反向传播的开销。

:begin_tab:`pytorch`
`create_graph=True` 为第二次求导保留输入梯度的计算图，`detach` 则把样本变成常数。
:end_tab:

:begin_tab:`jax`
对分数之和取 `jax.grad` 得到输入梯度；对 critic 参数求惩罚的导数会在其外再嵌套一层梯度，`jax.lax.stop_gradient` 则把样本变成常数。
:end_tab:

```{.python .input #convergence-the-loss-in-code-2}
%%tab pytorch
#@save
def r1_r2_penalty(critic, real, fake):
    """Per-sample squared critic input gradients on real (R1) and fake (R2),
    before the gamma/2 scale."""
    def sq_grad_norm(x):
        x = x.detach().requires_grad_(True)
        grad, = torch.autograd.grad(critic(x).sum(), x, create_graph=True)
        return grad.reshape(x.shape[0], -1).pow(2).sum(dim=1)
    return sq_grad_norm(real), sq_grad_norm(fake)
```

```{.python .input #convergence-the-loss-in-code-2}
%%tab jax
#@save
def r1_r2_penalty(critic, real, fake):
    """Per-sample squared critic input gradients on real (R1) and fake (R2),
    before the gamma/2 scale."""
    def sq_grad_norm(x):
        # Rows are independent, so the gradient of the sum is per-sample
        grad = jax.grad(lambda x: critic(x).sum())(jax.lax.stop_gradient(x))
        return (grad.reshape(x.shape[0], -1) ** 2).sum(axis=1)
    return sq_grad_norm(real), sq_grad_norm(fake)
```

### 训练步骤

训练循环交替执行每个玩家的单步更新。`critic_step` 在 critic 损失加上 $\gamma/2$ 倍的两个惩罚上对 critic 执行一步优化，生成的批次保持固定，并返回损失以及真实样本和生成样本处平方输入梯度的批均值（即乘以 $\gamma/2$ 之前的 $R_1$ 和 $R_2$），以便循环记录 critic 的陡峭程度。随后 `generator_step` 针对更新后的 critic 在生成器损失上执行一步。可选的标签 `y` 服务于 :numref:`sec_gan_conditional` 的条件 critic。

```{.python .input #convergence-the-loss-in-code-1}
%%tab pytorch
#@save
def critic_step(net_D, opt_D, loss_D, real, fake, gamma, y=None):
    """One critic step on loss_D + gamma/2 (R1 + R2); return the loss and
    the batch means of R1 and R2."""
    critic = net_D if y is None else lambda x: net_D(x, y)
    fake = fake.detach()  # the generator is held fixed
    r1, r2 = r1_r2_penalty(critic, real, fake)
    loss = loss_D(critic, real, fake)
    opt_D.zero_grad()
    (loss + gamma / 2 * (r1 + r2).mean()).backward()
    opt_D.step()
    return loss.detach(), r1.mean().detach(), r2.mean().detach()

#@save
def generator_step(net_G, opt_G, loss_G, net_D, real, z, y=None):
    """One generator step on loss_G against the critic; return the loss."""
    critic = net_D if y is None else lambda x: net_D(x, y)
    loss = loss_G(critic, real, net_G(z) if y is None else net_G(z, y))
    opt_G.zero_grad()
    loss.backward()
    opt_G.step()
    return loss.detach()
```

```{.python .input #convergence-the-loss-in-code-1}
%%tab jax
#@save
@nnx.jit(static_argnums=2)
def critic_step(net_D, opt_D, loss_D, real, fake, gamma, y=None):
    """One critic step on loss_D + gamma/2 (R1 + R2); return the loss and
    the batch means of R1 and R2."""
    def objective(net_D):
        critic = net_D if y is None else lambda x: net_D(x, y)
        r1, r2 = r1_r2_penalty(critic, real, fake)
        loss = loss_D(critic, real, fake)
        return (loss + gamma / 2 * (r1 + r2).mean(),
                (loss, r1.mean(), r2.mean()))
    (_, logs), grads = nnx.value_and_grad(objective, has_aux=True)(net_D)
    opt_D.update(net_D, grads)
    return logs

#@save
@nnx.jit(static_argnums=2)
def generator_step(net_G, opt_G, loss_G, net_D, real, z, y=None):
    """One generator step on loss_G against the critic; return the loss."""
    def objective(net_G):
        critic = net_D if y is None else lambda x: net_D(x, y)
        return loss_G(critic, real, net_G(z) if y is None else net_G(z, y))
    loss, grads = nnx.value_and_grad(objective)(net_G)
    opt_G.update(net_G, grads)
    return loss
```

:begin_tab:`jax`
损失函数是编译后步骤的静态参数，因此每对损失只编译一次，而 $\gamma$ 是被追踪的，可以在不重新编译的情况下改变。
:end_tab:

### 25 个高斯网格上的模式覆盖
:label:`subsec_gan_25_gaussians`

为了检验 $R_1 + R_2$ 和两两排序对神经网络中模式覆盖的影响，我们在一个 $5 \times 5$ 的二维高斯网格（间距 $2.0$，标准差 $\sigma = 0.05$）上训练一个 3 层 MLP 生成器（64 维潜变量，两个隐藏层各有 256 个 ReLU 单元）和一个 3 层 leaky-ReLU MLP critic。我们用四个指标评估 10,000 个生成样本：

1. *覆盖的模式数*：获得至少 $1/5$ 等份在模样本（$1/25$）的模式数。
2. *在模比例*：落在最近模式中心 $3\sigma = 0.15$ 范围内的样本比例（真实分布为 $98.9\%$）。
3. *平均距离*：到最近中心的平均距离（真实分布约为 $\approx 0.06$）。
4. *critic 陡峭度*：生成样本处的 $\mathbb{E}_q[\|\nabla_x D(x')\|^2]$。

```{.python .input #convergence-mode-coverage-on-25-gaussians-1}
%%tab pytorch
def grid_centers(side=5, spacing=2.0):
    coords = (torch.arange(side, dtype=torch.float32) - (side - 1) / 2)
    gx, gy = torch.meshgrid(coords * spacing, coords * spacing, indexing='ij')
    return torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=1)

def sample_modes(centers, n, width=0.05):
    idx = torch.randint(0, centers.shape[0], (n,), device=centers.device)
    return centers[idx] + width * torch.randn(n, 2, device=centers.device)
```

```{.python .input #convergence-mode-coverage-on-25-gaussians-1}
%%tab jax
def grid_centers(side=5, spacing=2.0):
    coords = (jnp.arange(side) - (side - 1) / 2) * spacing
    gx, gy = jnp.meshgrid(coords, coords, indexing='ij')
    return jnp.stack([gx.reshape(-1), gy.reshape(-1)], axis=1)

def sample_modes(key, centers, n, width=0.05):
    k1, k2 = jax.random.split(key)
    idx = jax.random.randint(k1, (n,), 0, centers.shape[0])
    return centers[idx] + width * jax.random.normal(k2, (n, 2))
```

为了将生成的点云对照网格 `centers` 打分，`mode_stats` 将每个样本分配到其最近的模式中心，并返回覆盖的模式数、$3\sigma$ 内的样本比例以及到最近中心的平均距离：

```{.python .input #convergence-mode-coverage-on-25-gaussians-5}
%%tab pytorch, jax
def mode_stats(x, centers, width=0.05):
    """Modes covered (each holds a fifth of an even share of the on-mode
    samples), fraction within three widths, mean distance."""
    dist = np.linalg.norm(x[:, None] - centers[None], axis=-1)
    near, idx = dist.min(axis=1), dist.argmin(axis=1)
    on = near <= 3 * width
    counts = np.bincount(idx[on], minlength=len(centers))
    covered = (counts >= on.sum() / len(centers) / 5).sum()
    return covered, on.mean(), near.mean()
```

`train_grid` 交替执行 `critic_step` 和 `generator_step` 共 10,000 步（批大小 1,024），使用 $\beta_1 = 0$ 的 Adam（遵循 R3GAN，因为在旋转向量场中正的一阶矩动量会缩小稳定域）以及从 $2 \times 10^{-3}$ 到 $2 \times 10^{-4}$ 的余弦学习率衰减。

```{.python .input #convergence-mode-coverage-on-25-gaussians-3}
%%tab pytorch
def train_grid(centers, loss_D, loss_G, gamma, steps=10000, lr=2e-3,
               batch=1024, latent=64, seed=0, checkpoints=8):
    """Alternate critic and generator steps; at each checkpoint record the
    on-mode fraction of 2,000 samples, and the critic loss and E_q|grad D|^2
    averaged over the steps since the previous checkpoint."""
    torch.manual_seed(seed)
    dev, grid = centers.device, centers.cpu().numpy()
    net_G = d2l.make_mlp([latent, 256, 256, 2], nn.ReLU()).to(dev)
    net_D = d2l.make_mlp([2, 256, 256, 1], nn.LeakyReLU(0.2)).to(dev)
    opt_G, opt_D = [torch.optim.Adam(net.parameters(),  # lr on the device
                                     torch.tensor(lr, device=dev),
                                     betas=(0.0, 0.99),
                                     capturable=dev.type == 'cuda')
                    for net in (net_G, net_D)]
    scheds = [torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, lr / 10)
              for opt in (opt_G, opt_D)]
    logs, every = torch.zeros(2, device=dev), steps // checkpoints

    def step():
        real = sample_modes(centers, batch)
        with torch.no_grad():
            fake = net_G(torch.randn(batch, latent, device=dev))
        loss, _, grad_q = critic_step(net_D, opt_D, loss_D, real, fake, gamma)
        logs.add_(torch.stack([loss, grad_q]))  # summed on the device
        z = torch.randn(batch, latent, device=dev)
        generator_step(net_G, opt_G, loss_G, net_D,
                       sample_modes(centers, batch), z)

    step, trace = d2l.cuda_graphed(step, dev), []
    for t in range(1, steps + 1):
        step()
        for sched in scheds:
            sched.step()
        if t % every == 0:                   # checkpoint
            with torch.no_grad():
                x = net_G(torch.randn(2000, latent, device=dev)).cpu().numpy()
            trace.append((mode_stats(x, grid)[1], *(logs / every).tolist()))
            logs.zero_()
    return net_G, trace
```

```{.python .input #convergence-mode-coverage-on-25-gaussians-3}
%%tab jax
def train_grid(centers, loss_D, loss_G, gamma, steps=10000, lr=2e-3,
               batch=1024, latent=64, seed=0, checkpoints=8):
    """Alternate critic and generator steps; at each checkpoint record the
    on-mode fraction of 2,000 samples, and the critic loss and E_q|grad D|^2
    averaged over the steps since the previous checkpoint."""
    rngs = nnx.Rngs(seed)
    net_G = d2l.make_mlp([latent, 256, 256, 2], nnx.relu, rngs=rngs)
    net_D = d2l.make_mlp([2, 256, 256, 1], lambda x: nnx.leaky_relu(x, 0.2),
                         rngs=rngs)
    adam = optax.adam(optax.cosine_decay_schedule(lr, steps, alpha=0.1),
                      b1=0.0, b2=0.99)
    opt_G, opt_D = (nnx.Optimizer(net, adam, wrt=nnx.Param)
                    for net in (net_G, net_D))

    @nnx.jit
    def step(net_G, net_D, opt_G, opt_D, key, logs):
        k1, k2 = jax.random.split(key)
        z = jax.random.normal(k1, (2, batch, latent))    # critic, generator
        real = sample_modes(k2, centers, 2 * batch).reshape(2, batch, 2)
        fake = net_G(z[0])
        loss, _, grad_q = critic_step(net_D, opt_D, loss_D, real[0], fake,
                                      gamma)
        generator_step(net_G, opt_G, loss_G, net_D, real[1], z[1])
        return logs + jnp.stack([loss, grad_q])          # summed on the device

    step = nnx.cached_partial(step, net_G, net_D, opt_G, opt_D)
    trace, every, grid = [], steps // checkpoints, np.asarray(centers)
    keys = jax.random.split(rngs(), steps).reshape(checkpoints, every)
    for chunk in keys:                                   # one checkpoint each
        logs = jnp.zeros(2)
        for key in chunk:
            logs = step(key, logs)
        x = np.asarray(net_G(jax.random.normal(rngs(), (2000, latent))))
        trace.append((mode_stats(x, grid)[1], *(logs / every).tolist()))
    return net_G, trace
```

我们运行一个 $2 \times 2$ 因子实验：交叉两种目标（经典非饱和 `NS` vs. `pairing`）与 $\gamma = 0$（无惩罚）和 $\gamma = 1$（$R_1 + R_2$），每种设置三个随机种子，外加一个 $\gamma = 10$ 的过阻尼运行。

```{.python .input #convergence-mode-coverage-on-25-gaussians-4}
%%tab pytorch
centers, latent = grid_centers().to(d2l.try_gpu()), 64
ns, pairing = (gan_loss_D, gan_loss_G), (d2l.rpgan_loss_D, d2l.rpgan_loss_G)
arms = {'NS': (*ns, 0.0, 3), 'NS + R1 + R2': (*ns, 1.0, 3),
        'pairing': (*pairing, 0.0, 3), 'pairing + R1 + R2': (*pairing, 1.0, 3),
        'pairing + R1 + R2, gamma=10': (*pairing, 10.0, 1)}
runs = {name: [] for name in arms}               # per run: samples, trace
for name, (loss_D, loss_G, gamma, n_runs) in arms.items():
    for seed in range(n_runs):
        net_G, trace = train_grid(centers, loss_D, loss_G, gamma,
                                  latent=latent, seed=seed)
        with torch.no_grad():
            z = torch.randn(10000, latent, device=centers.device)
            runs[name].append((net_G(z).cpu().numpy(), trace))
grid = centers.cpu().numpy()
```

```{.python .input #convergence-mode-coverage-on-25-gaussians-4}
%%tab jax
centers, latent = grid_centers(), 64
ns, pairing = (gan_loss_D, gan_loss_G), (d2l.rpgan_loss_D, d2l.rpgan_loss_G)
arms = {'NS': (*ns, 0.0, 3), 'NS + R1 + R2': (*ns, 1.0, 3),
        'pairing': (*pairing, 0.0, 3), 'pairing + R1 + R2': (*pairing, 1.0, 3),
        'pairing + R1 + R2, gamma=10': (*pairing, 10.0, 1)}
runs, key = {name: [] for name in arms}, jax.random.key(1)  # samples, trace
for name, (loss_D, loss_G, gamma, n_runs) in arms.items():
    for seed in range(n_runs):
        net_G, trace = train_grid(centers, loss_D, loss_G, gamma,
                                  latent=latent, seed=seed)
        key, subkey = jax.random.split(key)
        z = jax.random.normal(subkey, (10000, latent))
        runs[name].append((np.asarray(net_G(z)), trace))
grid = np.asarray(centers)
```

现在，我们对每次运行的 10,000 个生成样本列出 `mode_stats` 的结果，
以及 critic 最终的平方梯度范数
$\mathbb{E}_q[\|\nabla_x D(x')\|^2]$：

```{.python .input #convergence-mode-coverage-on-25-gaussians-2}
%%tab pytorch, jax
print(f'{"arm":28} run  modes  on-mode  distance  E_q|grad D|^2')
for name, results in runs.items():
    for seed, (x, trace) in enumerate(results):
        modes, on, dist = mode_stats(x, grid)
        print(f'{name:28} {seed:3}  {modes:2}/25  {on:7.2f}  {dist:8.2f}'
              f'  {trace[-1][2]:13.1e}')
```

把四个主要组别中首次运行生成的 3,000 个样本
与 25 个模式中心（`grid`）画在一起，可以直接看出模式覆盖的差异：

```{.python .input #convergence-mode-coverage-on-25-gaussians-7}
%%tab pytorch, jax
fig, axes = d2l.plt.subplots(1, 4, figsize=(10, 2.9))
for ax, name in zip(axes, list(runs)[:4]):
    x = runs[name][0][0][:3000]               # run 0; centers drawn last
    d2l.plot([x[:, 0], grid[:, 0]], [x[:, 1], grid[:, 1]],
             fmts=('C1.', 'C0x'), xlim=(-5, 5), ylim=(-5, 5), axes=ax)
    ax.set_title(name)
    ax.set_aspect('equal')
fig.tight_layout()
```

结果分离出了梯度惩罚和配对损失各自的作用：

- **梯度惩罚驱动模式覆盖：** 无惩罚（$\gamma = 0$）时，critic 梯度保持陡峭（$\mathbb{E}_q\|\nabla_x D\|^2 \in [0.7, 17]$），模式覆盖不可靠（随种子不同降到 12–25 个模式）。在 $\gamma = 1$ 下加入 $R_1 + R_2$ 后，critic 梯度被阻尼了三个数量级（$\sim 10^{-3}$），且在 `NS` 和 `pairing` 两种目标下每次运行都覆盖全部 25 个模式。
- **大 $\gamma$ 时的过阻尼：** 把 $\gamma$ 增大到 $10$ 会过度压平 critic（$\sim 10^{-4}$），拖慢收敛，使得 10,000 步后只有 20–30% 的样本落在某个模式的 $3\sigma$ 范围内。

最后，检查检查点轨迹可以看出，为什么一条平静的 critic 损失曲线必须谨慎解读：

```{.python .input #convergence-mode-coverage-on-25-gaussians-6}
%%tab pytorch, jax
traces = {name: np.array(results[0][1]) for name, results in runs.items()}
for col, stat in enumerate(['on-mode fraction', 'critic loss']):
    print(f'{stat} of run 0 at every 1,250 steps')
    for name, trace in traces.items():         # trace: (checkpoint, stat)
        print(f'  {name:28}', ' '.join(f'{v:4.2f}' for v in trace[:, col]))
```

在带惩罚的运行中，critic 损失从第一个检查点起就位于其均衡值附近（`NS` 为 $2\log 2 \approx 1.39$，`pairing` 为 $\log 2 \approx 0.69$），即使生成样本中只有 1–3% 落在某个模式上也是如此，因为梯度惩罚使 $D(x)$ 处处保持很小。critic 损失达到均衡只说明 critic 是平坦的，并不意味着生成器已收敛。

## 小结

在两参数 Dirac-GAN（$p = \delta_0, q_\theta = \delta_\theta, D_\psi(x) = \psi x$）上，连续时间梯度流在半径恒定的圆上旋转，同步离散步沿螺线向外扩散，交替离散步则被困在有界带内。减去零中心梯度惩罚 $R_1 = \frac{\gamma}{2}\mathbb{E}_p[\|\nabla_x D(x)\|^2]$ 和 $R_2 = \frac{\gamma}{2}\mathbb{E}_q[\|\nabla_{x'} D(x')\|^2]$ 后，对每个 $\gamma > 0$，Jacobian 特征值都移入开的左半平面（$\operatorname{Re}(\nu_{1,2}) < 0$），使均衡点局部指数稳定。在均衡点附近，$R_1 + R_2$ 相当于对 $p - q$ 的空间低通滤波器，在 logistic 损失下截止长度尺度为 $2\sqrt{\gamma}$，在大尺度上插值出 $2\,\mathrm{JS}(p, q)$，在细尺度上则是对偶 Sobolev 范数平方 $\|p - q\|_{\dot H^{-1}(m)}^2$。在经验上，25 个高斯的网格上 $\gamma = 1$ 的 $R_1 + R_2$ 把 critic 陡峭度阻尼了三个数量级，并在经典 logistic 与相对论配对两种目标下都实现了完整的模式覆盖。

## 练习

1. [code] **Dirac-GAN 的离散时间稳定性。** 步长为 $h$ 的同步梯度下降将 $(\theta, \psi) \mapsto (\theta, \psi) + h\,\mathbf{u}(\theta, \psi)$。
    1. 证明在 $\gamma = 0$ 时，$(0, 0)$ 处离散更新的 Jacobian 特征值为 $1 \pm i\,h\,\ell'(0)$，且对每个 $h > 0$ 其模为 $\sqrt{1 + h^2\ell'(0)^2} > 1$。
    1. 对 $\gamma > 0$，特征值为 $1 + h\nu_{1,2}$，其中 $\nu_{1,2}$ 由 :eqref:`eq_gan_dirac_pen` 给出。证明在欠阻尼状态 $\gamma < 2\ell'(0)$ 下，离散更新局部稳定（$|1 + h\nu_{1,2}| < 1$）当且仅当 $h < \gamma / \ell'(0)^2$。
    1. 在 $\gamma = 0.3$（$\ell'(0) = \tfrac12$，阈值 $h = 1.2$）时，通过在 $h = 1.1$ 和 $h = 1.3$ 下运行 `trajectory(euler_step, (0.1, 0.1), h, 3000, gamma=0.3)` 验证该阈值。
   :exlabel:`ex_convergence-discrete-simultaneous-update-dirac`

1. **Dirac-GAN 上的带惩罚最优响应。** 考虑在 $\ell = \log \sigma$ 的 Dirac-GAN 上的 $V_\gamma(\theta) = \sup_\psi \{V(\theta, \psi) - \gamma\psi^2\}$。
    1. 证明当 $\theta$ 较小时，最大化斜率为 $\psi^\star \approx -\ell'(0)\theta / (2\gamma)$，且 $V_\gamma(\theta) = 2\ell(0) + \frac{\ell'(0)^2}{4\gamma}\theta^2 + O(\theta^4)$，与 $W_2(\delta_0, \delta_\theta) = |\theta|$ 时的 :eqref:`eq_gan_sobolev` 相符。
    1. 现在令 $D$ 取遍被 $\gamma\int m\,\|\nabla_x D\|^2$ 惩罚的所有可微函数。证明对点质量 $p = \delta_0$ 和 $q_\theta = \delta_\theta$（$\theta \neq 0$），$\sup_D \{V_\ell(D) - R_1 - R_2\} = 2\sup_t \ell(t)$ 与 $\theta$ 无关。为什么有限的神经网络 critic 仍能在间隙上提供非零梯度？
   :exlabel:`ex_convergence-penalized-best-response`

1. **仅惩罚 $R_1$ 与惩罚 $R_1 + R_2$ 的比较。** 设 $p = \delta_0$，$q = \delta_1$，$\ell = \log \sigma$，考虑二次 critic $D_c(x) = -cx^2$（$c \geq 0$）。
    1. 对 $D_c$ 求 $R_1$ 和 $R_2$，并证明 $V_\ell(D_c) - R_1$ 关于 $c$ 严格递增，因此没有有限最大化点。
    1. 证明在非饱和生成器损失 $-\log \sigma(D_c(x'))$ 下，$x' = 1$ 处的生成器梯度大小随 $c$ 无界增长，而减去 $R_1 + R_2$ 则给出有限的最大化点 $c^\star < 1/(8\gamma)$。
   :exlabel:`ex_convergence-one-sided-penalty`

1. [code] **Dirac-GAN 上的交替更新。** ● 交替更新先应用 $\psi_{k+1} = \psi_k + h\,u_\psi(\theta_k, \psi_k)$，再应用 $\theta_{k+1} = \theta_k + h\,u_\theta(\theta_k, \psi_{k+1})$。
    1. 在 $\gamma = 0$ 时于 $(0, 0)$ 处对组合更新线性化，证明其 Jacobian 行列式为 $1$，且当且仅当 $h\,\ell'(0) \leq 2$ 时特征值位于单位圆上。
    1. 在 $\gamma = 0$ 时对 $h \in \{0.2, 1, 3, 5\}$ 运行 `trajectory(alt_step, (0.1, 0.1), h, 10**5)`，记录最后 $10^4$ 步的最小和最大半径，并与 $h = 0.2$ 的 $\gamma = 0.3$ 情形比较。
   :exlabel:`ex_convergence-alternating-updates`

1. [code] **局部二次价值与低通滤波。** ● 记 $\mathcal{A} = |\ell''(0)|\,m + \gamma\mathcal{L}_m$，其中 $\mathcal{L}_m D = -\nabla \cdot (m \nabla D)$。
    1. 利用分部积分，证明

       $$|\ell''(0)|\int m\,D^2 + \gamma\int m\,\|\nabla_x D\|^2 = \langle D, \mathcal{A}D \rangle$$

       并沿射线 $t D_0$ 最大化、应用 Cauchy–Schwarz 不等式，推导出 :eqref:`eq_gan_local_value`。
    1. 设 $p = \mathcal{N}(0, 1)$，$q(x) = p(x)(1 + 0.1\sin(\omega x))$。使用 `penalized_value`，对 $\omega \in \{0.5, 2, 8\}$ 计算 $\gamma \in \{0.01, 0.1, 1\}$ 时的带惩罚价值与 $\gamma = 0$ 时不带惩罚价值之比，并与均匀 $m$ 的傅里叶衰减因子 $(1 + 4\gamma\omega^2)^{-1}$ 比较。
   :exlabel:`ex_convergence-prove-eqref-eq-gan`

1. [code] **Dirac-GAN 上单中心惩罚的动力学。** ● 考虑 WGAN 线性收益 $\ell(t) = t$（$\ell'(0) = 1$），并从 critic 目标中减去单中心惩罚 $\frac{\gamma}{2}(|\psi| - 1)^2$。
    1. 证明同步梯度场在 $\psi \neq 0$ 时永不消失，并求出其当 $\psi \to 0^\pm$ 的单侧极限消失处的生成器位置 $\theta$。
    1. 修改 `dirac_field` 以使用单中心惩罚，并在 $\gamma = 1$ 和 $\gamma = 3$ 下从 $(1, 1)$ 以 $h = 0.01$ 运行 `trajectory` 40,000 步，验证 $\gamma = 3$ 时生成器停在 $\theta = 3$。
   :exlabel:`ex_convergence-one-centered-dynamics`

[Discussions](https://d2l.discourse.group/t/36811)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §16.4]{.kicker}

极小极大博弈动力学与梯度惩罚<br>**Dirac-GAN · 旋转向量场 · 外旋螺线与极限环 · 零中心 $R_1$ 与 $R_2$ 惩罚 · 对偶 Sobolev 滤波 · R3GAN**
:::
:::

::: {.slide title="均衡点的存在性与梯度收敛"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **静态最优 vs. 耦合动力学：** §{num:sec_basic_gan}–§{num:sec_gan_relativistic} 各节假设 $D$ 位于 $D^\star$，但实践中两个玩家都在以增量梯度步更新，互相改变对方的目标。
- **极简反例（Mescheder et al., 2018）：** 即使在唯一均衡点位于 $(0, 0)$ 的两参数极小极大博弈上，从 $(1, 1)$ 出发走 $300$ 个同步梯度步（$h = 0.2$）也会使到 $(0, 0)$ 的距离**翻倍**，从 $1.41$ 增至 $2.87$。
- **关键问题：** 零中心惩罚（$R_1, R_2$）如何使均衡点局部指数稳定？
:::

::: {.col .fig .big}
@fig:ch16-gan-equilibrium-spiral
:::
:::
:::

::: {.slide title="Dirac-GAN：两参数极小极大系统"}
[极简解析模型]{.kicker}

::: {.cols .vc}
::: {.col}
$$V(\theta, \psi) = \ell\big(D_\psi(0)\big) + \ell\big(-D_\psi(\theta)\big) = \ell(0) + \ell(-\psi\theta)$$

- **两个标量参数（Mescheder et al., 2018）：** 真实数据 $p = \delta_0$，生成器 $q_\theta = \delta_\theta$（$q_\theta = p \iff \theta = 0$），线性 critic $D_\psi(x) = \psi x$。
- **不连续的最优响应：** 对任意 $\theta \neq 0$，在 $\psi$ 上最大化会把 $\psi\theta \to -\infty$，得到平坦的价值 $\sup_\psi V(\theta, \psi) = \ell(0)$，斜率为零。
:::

::: {.col .fig}
@fig:ch16-gan-dirac-setup
:::
:::
:::

::: {.slide title="连续时间梯度流在圆上旋转"}
[旋转向量场]{.kicker}

::: {.cols .vc}
::: {.col}
$$\dot{\theta} = -\partial_\theta V = \psi\,\ell'(-\psi\theta), \qquad \dot{\psi} = +\partial_\psi V = -\theta\,\ell'(-\psi\theta)$$

- **半径的精确守恒：** 由于速度 $\mathbf{u}(\theta, \psi) = \ell'(-\psi\theta)(\psi, -\theta)$ 与 $(\theta, \psi)$ 正交，$\frac{d}{dt}(\theta^2 + \psi^2) = 0$。
- **纯虚的 Jacobian 特征值：** 在 $(0, 0)$ 处线性化得 $J = \left(\begin{smallmatrix} 0 & \ell'(0) \\ -\ell'(0) & 0 \end{smallmatrix}\right)$，特征值 $\nu_{1,2} = \pm i\,\ell'(0)$——一个轨迹永远在圆上旋转的线性**中心**。
:::

::: {.col .fig}
@fig:ch16-gan-circular-flow
:::
:::
:::

::: {.slide title="离散时间：外旋螺线与极限带"}
[离散化的风险]{.kicker}

::: {.cols .vc}
::: {.col}
$$\|(\theta, \psi) + h\,\mathbf{u}\|^2 = \|(\theta, \psi)\|^2 + h^2\|\mathbf{u}\|^2 > \|(\theta, \psi)\|^2$$

- **同步 Euler 步对一切 $h > 0$ 都向外扩散：** 由于 $\mathbf{u} \perp (\theta, \psi)$，每一步都增大半径（特征值 $1 \pm i\,h\,\ell'(0)$ 的模 $> 1$）。
- **交替步保持面积：** 组合 $\psi$ 与 $\theta$ 半步得到 $2 \times 2$、$\det = 1$ 的矩阵，使迭代点被困在有界环带内而不收敛。
:::

::: {.col .fig}
@fig:ch16-gan-euler-vs-alt
:::
:::
:::

::: {.slide title="无惩罚与带惩罚流场的相图"}
[数值积分]{.kicker}

从 $(\theta_0, \psi_0) = (1, 1)$（初始半径 $\sqrt{2} \approx 1.41$）积分 Dirac-GAN，证实了全部四种动力学状态：

::: {.cols .vc}
::: {.col}
- **左（`flow`）：** 连续 RK4 积分在半径 $1.41$ 的圆上旋转。
- **中（`steps`，$h = 0.2$）：** $300$ 个同步步沿螺线扩散到半径 $2.87$，而 $2{,}000$ 个交替步在 $[1.34, 1.42]$ 内旋转。
- **右（`penalized`，$h = 0.2$）：** 加入零中心 critic 惩罚使同步 Euler 步直达 $(0, 0)$（$\gamma = 0.3$ 时达到半径 $6.5 \times 10^{-4}$，$\gamma = 1.0$ 时为 $7 \times 10^{-12}$）。
:::

::: {.col .fig .big}
@!convergence-phase-portraits-1
:::
:::
:::

::: {.slide title="零中心梯度惩罚（R₁ 与 R₂）"}
[阻尼 critic]{.kicker}

::: {.cols .vc}
::: {.col}
$$R_1 = \frac{\gamma}{2}\,\mathbb{E}_{x \sim p}\Big[\big\|\nabla_x D(x)\big\|^2\Big], \qquad R_2 = \frac{\gamma}{2}\,\mathbb{E}_{x' \sim q}\Big[\big\|\nabla_{x'} D(x')\big\|^2\Big]$$

- **为什么要惩罚输入梯度？** 在 $q = p$ 处，最优对数比率 critic $D^\star(x) = \log(p/q) = 0$ 是**完全平坦的**（$\nabla_x D^\star = \mathbf{0}$），因此惩罚 $\|\nabla_x D\|^2$ 不会移动均衡点 $q = p$。
- **组合的混合惩罚：** 最大化 $V_\ell(D) - R_1 - R_2$ 相当于减去 $R_1 + R_2 = \gamma\,\mathbb{E}_{x \sim m}[\|\nabla_x D(x)\|^2]$。
:::

::: {.col .fig}
@fig:ch16-gan-r1-r2-flat
:::
:::
:::

::: {.slide title="特征值与三种振子阻尼状态"}
[阻尼谐振子]{.kicker}

::: {.cols .vc}
::: {.col}
$$J_\gamma = \begin{pmatrix} 0 & \ell'(0) \\ -\ell'(0) & -\gamma \end{pmatrix}, \qquad \nu_{1,2} = -\frac{\gamma}{2} \pm \sqrt{\frac{\gamma^2}{4} - \ell'(0)^2}$$

- **对所有 $\gamma > 0$ 局部指数稳定：** 三种振子状态（欠阻尼 $0 < \gamma < 2\ell'(0)$、临界阻尼 $\gamma = 2\ell'(0)$ 和过阻尼 $\gamma > 2\ell'(0)$）下均有 $\operatorname{Re}(\nu_{1,2}) < 0$。
- **过阻尼陷阱（$\gamma \gg 1$）：** 慢特征值 $\nu_{\textrm{slow}} \approx -\ell'(0)^2/\gamma \to 0$，当 $\gamma$ 过大时会拖慢生成器的收敛。
:::

::: {.col .fig}
@fig:ch16-gan-damping-regimes
:::
:::
:::

::: {.slide title="局部网络收敛与惩罚设计"}
[推广与设计规则]{.kicker}

::: {.cols .vc}
::: {.col}
- **局部指数收敛（Mescheder et al., 2018）：** 在 $q_{\theta^\star} = p$ 且 $D_{\psi^\star}$ 在 $\operatorname{supp}(p)$ 上平坦的附近，带 $R_1$/$R_2$ 的同步与交替更新指数收敛。
- **零中心（$R_1, R_2$）vs. 单中心（WGAN-GP）：** WGAN-GP 即使在 $q = p$ 时也强追单位斜率 $\|\nabla_x D\| = 1$。Dirac-GAN 于是永远到不了原点：$\gamma \geq 2$ 时停在 $|\theta| = \gamma$，$\gamma$ 更小时循环不停。
- **为什么 $R_1 + R_2$ 胜过单独的 $R_1$：** 远离均衡（$p = \delta_0, q = \delta_1$）时，二次 critic $D_c(x) = -cx^2$ 在 $x = 0$ 处 $R_1 = 0$，并允许 $c \to \infty$；加入 $R_2$ 则把 $c$ 限制在 $c^\star < 1/(8\gamma)$。
:::

::: {.col .fig .big}
@fig:ch16-gan-zero-vs-one-gp
:::
:::
:::

::: {.slide title="惩罚对局部价值函数的影响"}
[二次展开与高斯偏移]{.kicker}

减去 $R_1 + R_2 = \gamma\int m\,\|\nabla_x D\|^2$ 会如何改变均衡附近的散度？将 $\ell(t) \approx \ell(0) + \ell'(0)t - \frac{1}{2}|\ell''(0)|t^2$ 在 $D$ 中展开到二阶，得到：

$$V_\ell(D) - R_1 - R_2 \approx 2\ell(0) + \ell'(0)\,\langle p - q,\, D\rangle - |\ell''(0)|\int m\,D^2 - \gamma\int m\,\|\nabla_x D\|^2$$

- **一维高斯偏移（$p = \mathcal{N}(0, 1)$、$q = \mathcal{N}(\mu, 1)$、线性 critic $D(x) = cx$）：** 对小 $\mu$，在 logistic 损失（$\ell'(0) = \frac{1}{2}, |\ell''(0)| = \frac{1}{4}$）下最大化 $-\ell'(0)\mu c - (|\ell''(0)| + \gamma)c^2$，会把最优斜率和局部价值都缩小 $1 + 4\gamma$ 倍：
  $$c^\star = -\frac{\mu}{1 + 4\gamma}, \qquad V_\gamma(D^\star) - 2\ell(0) \approx \frac{\mu^2}{4 + 16\gamma}$$
:::

::: {.slide title="惩罚对局部价值函数的影响（验证）" layout="tall-output"}
[二次展开与高斯偏移]{.kicker}

在网格上精确求解带惩罚的博弈（对 $D$ 做牛顿上升），并与局部价值 $\mu^2/(4 + 16\gamma)$ 和大 $\gamma$ 价值 $\mu^2/(16\gamma)$ 比较：

@!convergence-a-gaussian-shift
:::

::: {.slide title="对偶 Sobolev 范数与空间低通滤波"}
[多尺度解读]{.kicker}

::: {.cols .vc}
::: {.col}
$$\sup_D V_\gamma(D) - 2\ell(0) \approx \frac{\ell'(0)^2}{4}\Big\langle p - q,\; \big(|\ell''(0)|\,m + \gamma\mathcal{L}_m\big)^{-1}(p - q)\Big\rangle$$

- **在 JS 与对偶 Sobolev 范数之间插值：** 由 $\mathcal{L}_m D = -\nabla \cdot (m\nabla D)$，局部价值在 $\gamma \to 0$ 时为 $2\,\mathrm{JS}(p, q)$，在 $\gamma \to \infty$ 时趋于 $\frac{\ell'(0)^2}{4\gamma}\|p - q\|_{\dot{H}^{-1}(m)}^2$。
- **空间低通滤波器：** 把傅里叶波数 $\omega$ 按 $(|\ell''(0)| + \gamma\omega^2)^{-1}$ 衰减，截止长度尺度为 $2\sqrt{\gamma}$（$\gamma$ 的单位是**长度的平方**）。
:::

::: {.col .fig}
@fig:ch16-gan-sobolev-filter
:::
:::
:::

::: {.slide title="实现可微的 R₁ + R₂ 惩罚"}
[高阶自动微分]{.kicker}

由于每个样本的 critic 分数 $D(x_i)$ 只依赖于行 $x_i$（前提是不用批量归一化），对输入批次 $x$ 求和 $\sum_i D(x_i)$ 的导数，一次反向传播就能算出每个样本的输入梯度 $\nabla_{x_i} D(x_i)$：

@convergence-the-loss-in-code-2

::: {.d2l-note}
**计算开销：** 把输入梯度保留在自动微分图中，使优化器能对 critic 的参数求 $\|\nabla_x D(x)\|^2$ 的导数，这让每次带惩罚的 critic 更新大约要花**两次反向传播**的开销。
:::
:::

::: {.slide title="R3GAN 的 critic 与生成器步函数" layout="tight"}
[代码中的训练配方]{.kicker}

R3GAN（Huang et al., 2024）将相对论配对损失（`rpgan_loss_D`、`rpgan_loss_G`）与 $R_1 + R_2$ 配对。`critic_step` 在 `loss_D + gamma / 2 * (r1 + r2).mean()` 上更新 `net_D`，并返回未缩放的 $R_1$ 与 $R_2$ 批均值用于日志记录：

@-convergence-the-loss-in-code-1[1-14]
:::

::: {.slide title="R3GAN 的 critic 与生成器步函数（续）" layout="tight"}
[代码中的训练配方]{.kicker}

`generator_step` 针对当前 critic 在生成器损失上执行一步：

@convergence-the-loss-in-code-1[15-]
:::

::: {.slide title="模式覆盖基准：5×5 网格上的 25 个高斯"}
[实验设置]{.kicker}

::: {.cols .vc}
::: {.col}
- **$5 \times 5$ 高斯网格（间距 $2.0, \sigma = 0.05$）：** 三层 ReLU MLP 生成器（$64 \to 256 \to 256 \to 2$）与 leaky-ReLU 评价函数，用 Adam 训练 $10{,}000$ 步，**$\beta_1 = 0, \beta_2 = 0.99$**。
- **$2 \times 2$ 析因设计（每个分支 3 个种子）：** 交叉组合目标（`NS` 与 `pairing`）和惩罚（$\gamma = 0$ 与 $\gamma = 1$），外加一个过阻尼的 $\gamma = 10$ 对照。
- **四个定量指标：** 覆盖的模式数（共 $25$ 个）、落在模式上的样本比例（在 $3\sigma = 0.15$ 以内）、到最近中心点的平均距离，以及评价函数陡峭度 $\mathbb{E}_q[\|\nabla_x D(x')\|^2]$。
:::

::: {.col .fig .big}
@fig:ch16-gan-25g-factorial
:::
:::
:::

::: {.slide title="25 个高斯的结果：惩罚驱动覆盖" layout="code"}
[定量比较]{.kicker}

在第 $10{,}000$ 步评估 $10{,}000$ 个样本，可以分离出每个组成部分的作用。

@!convergence-mode-coverage-on-25-gaussians-2

- **梯度惩罚（$\gamma = 1$ 时的 $R_1 + R_2$）驱动模式覆盖：** 没有惩罚时（$\gamma = 0$），评价函数梯度保持陡峭（$\mathbb{E}_q\|\nabla_x D\|^2 \in [0.7, 17]$），模式覆盖并不可靠（$12\text{--}25$ 个模式）。取 $\gamma = 1$ 时，评价函数陡峭度下降三个数量级（$\sim 10^{-3}$），并且在 `NS` 与 `pairing` 两种设置下，**每次运行都覆盖全部 $25$ 个模式**。
:::

::: {.slide title="模式覆盖与过阻尼的可视化"}
[空间分布]{.kicker}

@!convergence-mode-coverage-on-25-gaussians-7

- **带惩罚与不带惩罚：** 两个 $\gamma = 1$ 分支（`NS + R1 + R2` 与 `pairing + R1 + R2`）都填充了全部 $25$ 个网格中心，而不带惩罚的运行会丢失模式，或让各簇分布不均。
- **为什么细丝会连接相邻模式：** 连续的 ReLU 生成器把连通的高斯潜空间 $\mathcal{N}(0, I_{64})$ 映射到一张连通曲面上，于是在模式之间留下细桥。
- **过阻尼（$\gamma = 10$）：** 评价函数被过度压平（$\mathbb{E}_q\|\nabla_x D\|^2 \sim 10^{-4}$）会减慢收敛，$10{,}000$ 步后只有 $20\text{--}30\%$ 的样本落在某个模式的 $3\sigma$ 范围内。
:::

::: {.slide title="诊断陷阱：平静的损失证明不了什么" layout="tall-output"}
[监控隐患]{.kicker}

在全部 $8$ 个检查点（每 $1{,}250$ 步一次）上比较落在模式上的样本比例与评价函数损失，会揭示一个关键的监控隐患。

@!convergence-mode-coverage-on-25-gaussians-6

::: {.d2l-note .warn}
**为什么均衡的评价函数损失不能证明收敛：** 在每一次带惩罚的运行中，评价函数损失从第 $1{,}250$ 步的第一个检查点起就恰好停在其均衡值（`NS` 为 $2\log 2 \approx 1.39$，`pairing` 为 $\log 2 \approx 0.69$）——而那时只有 **$1\text{--}3\%$** 的生成样本落在某个模式上。由于 $R_1 + R_2$ 迫使 $D(x)$ 处处保持近乎平坦，均衡的评价函数损失只能说明评价函数被阻尼，绝不能说明 $q$ 与 $p$ 匹配。
:::
:::

::: {.slide title="概念检查：极小极大动力学与惩罚"}
[检查你的理解]{.kicker}

检验你对极小极大旋转动力学与零中心梯度惩罚的理解：

1. **离散 Euler 稳定性阈值：** 对 logistic 损失下的带惩罚 Dirac-GAN（$\ell'(0) = \frac{1}{2}$），在欠阻尼的 $\gamma < 1$ 情形下，连续 Jacobian 特征值为 $\nu_{1,2} = -\frac{\gamma}{2} \pm i\sqrt{\ell'(0)^2 - \gamma^2/4}$。同步离散 Euler 步收敛（$|1 + h\nu_{1,2}| < 1$）所允许的最大步长 $h$ 是多少？在 $\gamma = 0.3$ 时其数值又是多少？
2. **带惩罚的高斯偏移：** 对 $p = \mathcal{N}(0, 1)$ 与 $q = \mathcal{N}(\mu, 1)$，在 logistic 损失下取小偏移 $\mu = 0.2$，与 $\gamma = 0$ 相比，$\gamma = 1$ 会把最优线性评价函数斜率 $c^\star$ 缩小多少倍？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 由 $\nu_1 \nu_2 = |\nu|^2 = \ell'(0)^2$ 与 $2\operatorname{Re}(\nu) = -\gamma$ 可得 $|1 + h\nu|^2 = 1 - h\gamma + h^2\ell'(0)^2 < 1$ $\iff$ $h < \frac{\gamma}{\ell'(0)^2} = \mathbf{4\gamma}$。在 $\gamma = 0.3$ 时，同步 Euler 步在 **$h < 1.2$** 时收敛。
2. 由于 $c^\star = -\frac{\mu}{1 + 4\gamma}$，取 $\gamma = 1$ 会把评价函数斜率与局部二次价值 $\frac{\mu^2}{4 + 16\gamma}$ 同时缩小 $1 + 4(1) = \mathbf{5\times}$ 倍。
:::
:::

::: {.slide title="概念检查：极小极大动力学与惩罚（续）"}
[检查你的理解]{.kicker}

3. **Dirac-GAN 上的配对：** 把单样本 logistic 损失换成相对论配对损失 $\ell(D_\psi(0) - D_\psi(\theta))$，会改变无惩罚 Dirac-GAN 的向量场吗？

::: {.d2l-note .fragment .fade-up}
**答案：**

3. **不会。** 由于 $D_\psi(0) = 0$，配对目标 $\ell(D_\psi(0) - D_\psi(\theta)) = \ell(-\psi\theta)$ 与单样本目标 $\ell(0) + \ell(-\psi\theta)$ 只相差常数 $\ell(0)$，产生的旋转向量场完全相同。
:::
:::

::: {.slide title="小结：动力学、梯度惩罚与 R3GAN"}
[关键要点]{.kicker}

| 动力学区域 / 机制 | 数学形式 | Jacobian 特征值 / 取值 | 训练行为与实用作用 |
| :--- | :--- | :--- | :--- |
| **无惩罚 Dirac-GAN 流** | $\dot{\theta} = \psi\ell'(-\psi\theta)$, $\dot{\psi} = -\theta\ell'(-\psi\theta)$ | $\nu_{1,2} = \pm i\,\ell'(0)$（线性中心） | $\frac{d}{dt}(\theta^2 + \psi^2) = 0$；轨道位于恒定半径的圆上 |
| **离散同步步** | $(\theta, \psi) \mapsto (\theta, \psi) + h\,\mathbf{u}(\theta, \psi)$ | $1 \pm i\,h\,\ell'(0)$（$|\lambda| = \sqrt{1 + h^2\ell'(0)^2} > 1$） | 对任意步长 $h > 0$ 都向外螺旋 |
| **离散交替步** | 评价函数半步 $\to$ 生成器半步 | $\det = 1$；当 $h\ell'(0) \le 2$ 时位于单位圆上 | 保面积剪切；轨道位于有界带内 |
| **零中心惩罚（$R_1, R_2$）** | $R_1 + R_2 = \gamma\,\mathbb{E}_m[\|\nabla_x D(x)\|^2]$ | $\nu_{1,2} = -\frac{\gamma}{2} \pm \sqrt{\frac{\gamma^2}{4} - \ell'(0)^2}$（$\operatorname{Re} < 0$） | 对任意 $\gamma > 0$ 都局部指数收敛 |
| **局部带惩罚价值** | $\frac{\ell'(0)^2}{4}\langle p - q, (|\ell''(0)|m + \gamma\mathcal{L}_m)^{-1}(p - q)\rangle$ | 把高斯偏移缩小 $1 + 4\gamma$ 倍 | 对 $p - q$ 做低通滤波，截止尺度为 $2\sqrt{\gamma}$（$\dot{H}^{-1}(m)$） |
| **R3GAN 配方** | $\operatorname{softplus}(D(x') - D(x)) + \frac{\gamma}{2}(R_1 + R_2)$ | 与 Adam $\beta_1 = 0$ 搭配且不用 BatchNorm | 把评价函数陡峭度阻尼 $1000\times$；覆盖全部 $25$ 个模式 |
:::

