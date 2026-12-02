# 相对论目标
:label:`sec_gan_relativistic`

标准分类器判别器以固定的零阈值（$D(x') > 0$）给每个样本打分。然而在许多场景中，成对比较比绝对分数更自然——就像 Bradley–Terry 偏好模型（:numref:`sec_regularized`）那样，把两个候选者之间的分数差转化为获胜概率。:citet:`Jolicoeur-Martineau.2019` 提出了*相对论* GAN 判别器：它取一个真实样本 $x \sim p$ 和一个生成样本 $x' \sim q$，根据二者的分数差 $D(x) - D(x')$ 预测哪一个更真实。

由于我们在 :numref:`sec_gan_convergence` 中构建、并在本章其余部分使用的 R3GAN 方案依赖于这一成对目标，这里我们分析三个问题：

1. 最优的成对排序判别器是否仍能恢复对数密度比 $\lambda(x) = \log(p(x)/q(x))$？
2. 成对目标在最优处度量的是什么散度？它与 $\mathrm{JS}(p, q)$ 相比如何？
3. 在什么条件下，成对排序能消除丢模局部极小值？

```{.python .input #relativistic-relativistic-objectives}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #relativistic-relativistic-objectives}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #relativistic-relativistic-objectives-1}
%%tab pytorch, jax
import itertools
```

## 为样本对打分

### Bradley–Terry 配对判别器

给定独立样本对 $(x, x')$，其中 $x \sim p$、$x' \sim q$，*相对论配对*目标（RpGAN，:citet:`Jolicoeur-Martineau.2019,Jolicoeur-Martineau.2020`）通过 Bradley–Terry 似然 $\sigma(D(x) - D(x'))$ :cite:`Bradley.Terry.1952` 对 $x$ 比 $x'$ 更真实的概率建模：

$$
\Phi(D) \;=\; \mathbb{E}_{x \sim p,\; x' \sim q}\big[\log \sigma\big(D(x) - D(x')\big)\big].
$$
:eqlabel:`eq_gan_rp`

判别器最大化 $\Phi(D)$（最小化 $-\Phi(D)$）。在小批量上，`rpgan_loss_D` 对对齐的样本对 $(x_i, x'_i)$ 求 $-\log \sigma(D(x_i) - D(x'_i)) = \operatorname{softplus}(D(x'_i) - D(x_i))$ 的平均，而 `rpgan_loss_G` 通过交换参数实现非饱和生成器损失：

```{.python .input #relativistic-the-bradley-terry-critic}
%%tab pytorch
#@save
def rpgan_loss_D(critic, real, fake):
    """Relativistic pairing critic loss -E[log sigma(D(x) - D(x'))]."""
    return F.softplus(critic(fake) - critic(real)).mean()

#@save
def rpgan_loss_G(critic, real, fake):
    """Non-saturating pairing loss for the generator."""
    return F.softplus(critic(real) - critic(fake)).mean()
```

```{.python .input #relativistic-the-bradley-terry-critic}
%%tab jax
#@save
def rpgan_loss_D(critic, real, fake):
    """Relativistic pairing critic loss -E[log sigma(D(x) - D(x'))]."""
    return jax.nn.softplus(critic(fake) - critic(real)).mean()

#@save
def rpgan_loss_G(critic, real, fake):
    """Non-saturating pairing loss for the generator."""
    return jax.nn.softplus(critic(real) - critic(fake)).mean()
```

### 平移不变性与最优判别器
:label:`subsec_gan_rp_optimal_critic`

与零阈值由对数损失固定的单样本分类器不同，成对排序目标只依赖于差值 $D(x) - D(x')$（:numref:`fig_gan_pairing`）。给 $D$ 加上任意常数 $b$，$\Phi(D + b) = \Phi(D)$ 不变。因此，单个分数 $D(x')$ 的符号是任意的；自然的准确率指标是成对排序准确率 $P(D(x) > D(x'))$。

![单样本阈值判定（左）与成对差值打分（右）。把判别器分数整体平移常数 $b$ 会改变针对零的单样本分类结果，但成对差值 $D(x) - D(x')$ 保持不变。](../img/mdl-gan-pairing.svg)
:label:`fig_gan_pairing`

在单样本对数损失目标中，最大化 $V(D)$ 在各点 $x$ 上是逐点解耦的。而在 :eqref:`eq_gan_rp` 中，所有点通过差值 $D(x) - D(x')$ 耦合在一起，但凹性仍给出闭式最优解。

**命题。** *$\Phi(D)$ 关于 $D$ 是凹的；当 $p$ 与 $q$ 具有相同支撑时，它在 $D^\star(x) = \lambda(x) = \log(p(x)/q(x))$ 处取得最大值，且在相差一个加性常数的意义下唯一。*

**证明。** 由于 $D \mapsto D(x) - D(x')$ 是线性的，而 $\log \sigma$ 严格凹，故 $\Phi(D)$ 关于 $D$ 凹，且关于分数差严格凹。对 $\Phi(D)$ 关于 $D(t)$ 求泛函导数（$t$ 既作为真实样本 $x$ 出现，也作为生成样本 $x'$ 出现），并利用 $\tfrac{d}{du} \log \sigma(u) = \sigma(-u)$，得：

$$
\begin{aligned}
\frac{\delta \Phi}{\delta D(t)}
&= p(t)\, \mathbb{E}_{x' \sim q}\big[\sigma(D(x') - D(t))\big] \\
&\quad - q(t)\, \mathbb{E}_{x \sim p}\big[\sigma(D(t) - D(x))\big].
\end{aligned}
$$
:eqlabel:`eq_gan_rp_stationarity`

在 $D = \lambda = \log \rho$（其中 $\rho = p/q$）处求值，得 $\sigma(\lambda(x') - \lambda(t)) = \rho(x')/(\rho(x') + \rho(t))$。利用 $q\rho = p$，:eqref:`eq_gan_rp_stationarity` 中的两项都等于 $p(t) \int \frac{p(x)}{\rho(x) + \rho(t)}\,dx$，因此 $\frac{\delta \Phi}{\delta D(t)} = 0$ 处处成立。由 $\log \sigma$ 关于分数差的严格凹性，$D^\star = \lambda + c$ 是在相差常数平移 $c$ 意义下唯一的最大化者。$\blacksquare$

## 配对散度

### 一个两状态例子

为了看出 $\Phi(D)$ 的最优值与 Jensen–Shannon 散度的关系，考虑一个两状态空间 $\{0, 1\}$，其中 $p = (0.8, 0.2)$、$q = (0.2, 0.8)$。真实样本排在前面抽取的有序对 $(a_1, a_2)$ 服从乘积分布 $P(a_1, a_2) = p(a_1)q(a_2)$，而真实样本排在后面的对服从 $Q(a_1, a_2) = q(a_1)p(a_2)$：

| 样本对 $(a_1, a_2)$ | $(0, 0)$ | $(1, 1)$ | $(0, 1)$ | $(1, 0)$ |
|:--|:--|:--|:--|:--|
| $P = p \otimes q$（真实样本在前） | 0.16 | 0.16 | 0.64 | 0.04 |
| $Q = q \otimes p$（真实样本在后） | 0.16 | 0.16 | 0.04 | 0.64 |

平局对 $(0, 0)$ 和 $(1, 1)$ 不携带任何关于哪个元素是真实样本的信息，而混合对 $(0, 1)$ 和 $(1, 0)$ 以后验概率 $0.64/(0.64 + 0.04) = 16/17 \approx 0.94$ 识别出真实元素（相比之下，只观察单个样本时为 $0.80$）。在最优分数差 $d = D^\star(0) - D^\star(1) = \lambda(0) - \lambda(1) = \log 16$ 处，相对随机猜测（$\Phi(0) = -\log 2$）的增益 $\sup_D \Phi(D) + \log 2 = 0.68\big(\log 2 - H_b(\tfrac{1}{17})\big) \approx 0.319$ nats——是 $\mathrm{JS}(p, q) = \log 2 - H_b(0.8) \approx 0.193$ nats 的 $1.66\times$，并且恰好等于两个样本对分布 $P$ 与 $Q$ 之间的 $\mathrm{JS}(P, Q)$：

```{.python .input #relativistic-two-atoms-by-hand}
%%tab pytorch, jax
def entropy(v):
    v = v[v > 0]                       # the convention 0 log 0 = 0
    return -(v * np.log(v)).sum()

def js(a, b):
    return entropy((a + b) / 2) - (entropy(a) + entropy(b)) / 2

p, q = np.array([0.8, 0.2]), np.array([0.2, 0.8])
P, Q = np.outer(p, q), np.outer(q, p)  # P[i, j]: real sample at i, generated at j
lam = np.log(p / q)                    # the optimal critic: lam[0] - lam[1] = log 16
U = lam[:, None] - lam[None, :]        # U[i, j] = D(i) - D(j)
phi = (P * -np.logaddexp(0, -U)).sum() # Phi = E_P[log sigma(D(a_1) - D(a_2))]
print(f'JS(p, q) = {js(p, q):.3f}   JS(P, Q) = {js(P.ravel(), Q.ravel()):.3f}   '
      f'sup Phi + log 2 = {phi + np.log(2):.3f}')
```

### 提升到乘积测度

我们可以在一般情形下证明这一等价性：把有序对 $(a_1, a_2) \in \mathcal{X} \times \mathcal{X}$ 看作单次观测，它或者来自 $P = p \otimes q$（真实样本在前），或者来自 $Q = q \otimes p$（真实样本在后），并在 $\mathcal{X} \times \mathcal{X}$ 上考虑 :numref:`sec_basic_gan` 的标准对数损失目标，配对判别器为 $\mathcal{D}(a_1, a_2)$：

$$
\begin{aligned}
V_{P,Q}(\mathcal{D})
&= \mathbb{E}_{(a_1, a_2) \sim P}\big[\log \sigma(\mathcal{D}(a_1, a_2))\big] \\
&\quad + \mathbb{E}_{(a_1, a_2) \sim Q}\big[\log \sigma(-\mathcal{D}(a_1, a_2))\big].
\end{aligned}
$$

**引理（提升到乘积空间）。** *设 $P = p \otimes q$，$Q = q \otimes p$。则：*

1. *乘积空间上的对数密度比可加地分离：$\log \frac{dP}{dQ}(a_1, a_2) = \lambda(a_1) - \lambda(a_2)$。*
2. *每个反对称差值判别器 $\mathcal{D}(a_1, a_2) = D(a_1) - D(a_2)$ 都满足 $V_{P,Q}(\mathcal{D}) = 2\,\Phi(D)$。*
3. *把 $\mathcal{D}$ 限制在差值判别器 $D(a_1) - D(a_2)$ 上不会降低上确界：$\sup_{\mathcal{D}} V_{P,Q}(\mathcal{D}) = \sup_{D} V_{P,Q}\big(D(a_1) - D(a_2)\big)$。*

**证明。** (1) 直接由 $\frac{dP}{dQ}(a_1, a_2) = \frac{p(a_1)q(a_2)}{q(a_1)p(a_2)} = \frac{\rho(a_1)}{\rho(a_2)}$ 得出。对于 (2)，在 $Q$ 下有 $(a_1, a_2) \sim q \otimes p$ 且 $-\mathcal{D}(a_1, a_2) = D(a_2) - D(a_1)$，故 $V_{P,Q}(\mathcal{D})$ 中的两个期望都等于 $\Phi(D)$。对于 (3)，$V_{P,Q}(\mathcal{D})$ 的无约束最大化者为 $\mathcal{D}^\star(a_1, a_2) = \log \frac{dP}{dQ}(a_1, a_2)$，由 (1) 它已具有差值形式 $\lambda(a_1) - \lambda(a_2)$。$\blacksquare$

（注意，性质 3 特别依赖于 logistic 收益的对数链接函数；对于其他收益（如最小二乘），最优成对判别器是 $\lambda(a_1) - \lambda(a_2)$ 的非线性函数，不再可加分离；参见练习 :exref:`ex_relativistic-separability-choice-loss-replace`。）

**定理。** *校准配对散度 $d_{\mathrm{Rp}}(p, q) := \sup_D \Phi(D) + \log 2$ 满足*

$$
\begin{aligned}
d_{\mathrm{Rp}}(p, q)
&= \mathrm{JS}\big(p \otimes q,\; q \otimes p\big) \\
&= H\Big(\tfrac{1}{2}\big(p \otimes q + q \otimes p\big)\Big) - H(p) - H(q).
\end{aligned}
$$
:eqlabel:`eq_gan_rp_value`

**证明。** 把提升引理的第 2、3 条与 Jensen–Shannon 极小极大恒等式 $\sup_{\mathcal{D}} V_{P,Q}(\mathcal{D}) = 2\,\mathrm{JS}(P, Q) - 2\log 2$（:numref:`sec_basic_gan`）结合，得 $2\sup_D \Phi(D) = \sup_{\mathcal{D}} V_{P,Q}(\mathcal{D}) = 2\,\mathrm{JS}(P, Q) - 2\log 2$，即第一个等式。再应用熵差恒等式 $\mathrm{JS}(P, Q) = H(\tfrac{1}{2}(P + Q)) - \tfrac{1}{2}(H(P) + H(Q))$（:numref:`sec_basic_gan`），并利用 $H(p \otimes q) = H(q \otimes p) = H(p) + H(q)$，即得第二个等式。$\blacksquare$

把 $D^\star = \lambda$ 直接代入 :eqref:`eq_gan_rp`，也得到显式的期望形式：

$$
\begin{aligned}
d_{\mathrm{Rp}}(p, q)
&= \log 2 - \mathbb{E}_{x \sim p,\; x' \sim q}\Big[\log\Big(1 + \frac{q(x)\, p(x')}{p(x)\, q(x')}\Big)\Big],
\end{aligned}
$$
:eqlabel:`eq_gan_rp_explicit`

而样本对空间上的互信息恒等式 $\mathrm{JS}(P, Q) = I((a_1, a_2); y)$（:numref:`sec_basic_gan`）表明：对于次序随机、带排序标签 $y \in \{0, 1\}$ 的样本对 $(a_1, a_2)$，

$$
\begin{aligned}
d_{\mathrm{Rp}}(p, q) &= I\big((a_1, a_2);\, y\big) = \log 2 - H\big(y \mid a_1, a_2\big).
\end{aligned}
$$
:eqlabel:`eq_gan_rp_mi`

### 信息论界
:label:`subsec_gan_rp_bounds`

利用 :eqref:`eq_gan_rp_mi`，可以把 $d_{\mathrm{Rp}}(p, q)$ 与 $\mathrm{JS}(p, q)$ 直接联系起来。随机次序样本对的每个边缘元素 $a_k$ 都服从分布 $m = (p+q)/2$，且关于排序标签 $y$ 携带 $I(a_k; y) = \mathrm{JS}(p, q)$ nats 的信息，而给定 $y$ 时 $a_1$ 与 $a_2$ 条件独立（$H(a_2 \mid a_1, y) = H(a_2 \mid y)$）。由互信息的链式法则：

$$
\begin{aligned}
d_{\mathrm{Rp}}(p, q) &= I(a_1; y) + I(a_2; y \mid a_1) \\
&= I(a_1; y) + I(a_2; y) - I(a_1; a_2) \\
&= 2\, \mathrm{JS}(p, q) - I(a_1; a_2).
\end{aligned}
$$

由于 $I(a_2; y \mid a_1) \geq 0$、$I(a_1; a_2) \geq 0$，且 $d_{\mathrm{Rp}}(p, q) \leq \log 2$，我们得到紧的三明治界：

$$
\begin{aligned}
\mathrm{JS}(p, q) &\leq d_{\mathrm{Rp}}(p, q) \leq \min\big(2\,\mathrm{JS}(p, q),\, \log 2\big).
\end{aligned}
$$

在平衡点附近（$q \to p$），$I(a_1; a_2)$ 是关于 $p - q$ 的四阶量，而 $\mathrm{JS}(p, q)$ 是二阶量，故 $d_{\mathrm{Rp}}(p, q) \approx 2\,\mathrm{JS}(p, q)$（练习 :exref:`ex_relativistic-gap-twice-js`）。当 $p$ 与 $q$ 的支撑不相交时，$\mathrm{JS}(p, q)$ 与 $d_{\mathrm{Rp}}(p, q)$ 都在 $\log 2$ 处饱和。

## 排序与模式覆盖

### 相对论排序权重

通过 $x' = G(z)$ 对生成器参数 $\theta$ 求 $\Phi(D)$ 的导数，得：

$$
\begin{aligned}
\nabla_\theta \Phi &= -\,\mathbb{E}_{z}\big[w_{\textrm{Rp}}(G(z))\, \nabla_\theta D(G(z))\big], \\
w_{\textrm{Rp}}(x') &= \mathbb{E}_{x \sim p}\big[\sigma\big(D(x') - D(x)\big)\big].
\end{aligned}
$$
:eqlabel:`eq_gan_rp_weights`

在饱和的零和表述（最小化 $\Phi$）中，每个生成样本沿着 $\nabla_\theta D(G(z))$ 以权重 $w_{\textrm{Rp}}(x')$ 被推动——该权重是 $x'$ 胜过随机抽取的真实样本 $x \sim p$ 的软化概率。在非饱和表述（`rpgan_loss_G`，最小化 $-\mathbb{E}[\log \sigma(D(x') - D(x))]$）中，权重变为 $1 - w_{\textrm{Rp}}(x') = \mathbb{E}_{x \sim p}[\sigma(D(x) - D(x'))]$。单样本权重 $\sigma(\pm D(x'))$ 只把 $D(x')$ 与零比较，而相对论权重则把 $D(x')$ 与真实分数的分布 $D(x)$ 比较，并对 $D$ 的常数平移不变。

### 固定配对与全配对的损失面
:label:`subsec_gan_rp_landscapes`

成对排序能否消除丢模局部极小值？:citet:`Sun.Fang.Schwing.2020` 分析了离散设定：$n$ 个互不相同的真实点 $x_1, \ldots, x_n$ 与 $n$ 个可自由移动的生成点 $x'_1, \ldots, x'_n$，并在精确的最优响应判别器 $D$ 处求值：

$$
\begin{aligned}
\mathcal{E}_{\mathrm{GAN}} &= \sup_D \tfrac{1}{2n} \textstyle\sum_{i} \big[\log \sigma(D(x_i)) + \log \sigma(-D(x'_i))\big],\\
\mathcal{E}_{\mathrm{diag}} &= \sup_D \tfrac{1}{n} \textstyle\sum_{i} \log \sigma\big(D(x_i) - D(x'_i)\big),\\
\mathcal{E}_{\mathrm{all}} &= \sup_D \tfrac{1}{n^2} \textstyle\sum_{i, j} \log \sigma\big(D(x_i) - D(x'_j)\big).
\end{aligned}
$$
:eqlabel:`eq_gan_rp_landscape`

其中 $\mathcal{E}_{\mathrm{GAN}}$ 是经典单样本目标，$\mathcal{E}_{\mathrm{diag}}$ 是*固定配对*目标（真实点 $x_i$ 与生成点 $x'_i$ 永久配对），$\mathcal{E}_{\mathrm{all}}$ 则对所有 $n^2$ 个真实--生成对求平均。所有 $x'_i$ 都落在真实点上、但至少有两个重合（导致某个真实点未被覆盖）的配置称为*碰撞*。:citet:`Sun.Fang.Schwing.2020` 证明：每个碰撞（共 $n^n - n!$ 个）都是 $\mathcal{E}_{\mathrm{GAN}}$ 的严格局部极小值，而 $\mathcal{E}_{\mathrm{diag}}$ 从每个碰撞到全局最小值 $-\log 2$ 都有一条不增的逃离路径。

我们可以在 $n = 2$ 和 $n = 3$ 时直接验证这一点。取经验分布 $\hat p$ 与 $\hat q$，则 $\mathcal{E}_{\mathrm{GAN}} = \mathrm{JS}(\hat p, \hat q) - \log 2$，$\mathcal{E}_{\mathrm{all}} = \mathrm{JS}(\hat p \otimes \hat q, \hat q \otimes \hat p) - \log 2$，而 $\mathcal{E}_{\mathrm{diag}}$ 等于 $-\log 2$ 乘以位于环上的有向边 $i \to \text{gen}[i]$ 所占的比例（练习 :exref:`ex_relativistic-random-repairing`）。

```{.python .input #relativistic-paired-landscapes-1}
%%tab pytorch, jax
def on_cycle(i, gen):
    """Does the arrow from real point i to its partner's position close a cycle?"""
    j = gen[i]
    for _ in range(len(gen)):
        if j == i:
            return True
        if j not in range(len(gen)):  # a position that holds no data point
            return False
        j = gen[j]                    # follow the arrow of the real point at j
    return False

def losses(gen):
    """Best-response classical, all-pairs and paired losses of a configuration."""
    n = len(gen)
    support = sorted(set(range(n)) | set(gen))
    p_hat = np.isin(support, range(n)) / n
    q_hat = np.array([gen.count(s) for s in support]) / n
    P, Q = np.outer(p_hat, q_hat).ravel(), np.outer(q_hat, p_hat).ravel()
    paired = -np.log(2) * np.mean([on_cycle(i, gen) for i in range(n)])
    return np.array([js(p_hat, q_hat) - np.log(2), js(P, Q) - np.log(2), paired])

print('gen         classical, all pairs, paired: nats, multiples of log 2')
for gen in ([0, 0], [0, 0.1]):   # both on x_1; then x'_2 steps off it
    value = losses(gen)
    print(f'{str(gen):12s}{np.round(value, 3)}  {np.round(value / np.log(2), 2)}')
```

把 $x'_2$ 从 $0$ 移到 $0.1$ 会抬高经典损失与全配对损失
（证实碰撞 `[0, 0]` 对二者都是严格局部极小值），
而固定配对损失保持 $-\frac{1}{2}\log 2$ 不变。为了系统地
检查所有 $n^n$ 种配置，`count_bad_minima(n)` 用来自
`small_moves(gen)` 的局部扰动逐一测试每个配置：

```{.python .input #relativistic-paired-landscapes-2}
%%tab pytorch, jax
def small_moves(gen):
    """Each generated point stays or steps to one of n fresh positions next to it."""
    n = len(gen)
    for steps in itertools.product(range(n + 1), repeat=n):
        if any(steps):
            yield [g + k / 10 if k else g for g, k in zip(gen, steps)]

def count_bad_minima(n):
    """Suboptimal strict local minima among the assignments, per loss."""
    best, count = losses(list(range(n))), np.zeros(3, dtype=int)
    for gen in itertools.product(range(n), repeat=n):
        value = losses(list(gen))
        rises = np.all([losses(m) > value + 1e-9 for m in small_moves(list(gen))],
                       axis=0)
        count += rises & (value > best + 1e-9)
    return count
```

对 $n \in \{2, 3\}$ 运行 `count_bad_minima`，把每个目标下
次优严格局部极小值的数目与理论碰撞数
$n^n - n!$ 相比较：

```{.python .input #relativistic-paired-landscapes-3}
%%tab pytorch, jax
for n in (2, 3):
    c = count_bad_minima(n)
    print(f'n = {n}: classical {c[0]}, all pairs {c[1]}, paired {c[2]};  '
          f'n^n - n! = {n**n - math.factorial(n)}')
```

关键在于，枚举结果表明：固定耦合损失 $\mathcal{E}_{\mathrm{diag}}$ 的碰撞极小值为零，而全配对损失 $\mathcal{E}_{\mathrm{all}}$ 与 $\mathcal{E}_{\mathrm{GAN}}$ 一样，拥有全部 $n^n - n!$ 个碰撞极小值。由于标准小批量训练在每一步都重新采样相互独立的真实小批量和生成小批量，其在随机配对上的期望目标是 $\mathcal{E}_{\mathrm{all}}$ 而非 $\mathcal{E}_{\mathrm{diag}}$（练习 :exref:`ex_relativistic-random-repairing`）。因此，:citet:`Sun.Fang.Schwing.2020` 的损失面定理只适用于固定的一对一耦合，小批量 RpGAN 在模式覆盖上的任何好处都必须经实验检验（:numref:`sec_gan_convergence`）。

### 训练中的饱和与非饱和配对
:label:`subsec_gan_rp_trained`

饱和生成器损失（$\Phi$）与非饱和生成器损失（`rpgan_loss_G`）共享全局最小值 $q = p$。当 $p$ 与 $q$ 已经重叠时——例如在 :numref:`subsec_gan_objectives_testbed` 的 3 模式高斯混合基准上——两种变体都收敛到相差千分之几 nat 以内：

```{.python .input #relativistic-pairing-on-the-mixture-testbed}
%%tab pytorch, jax
scores = lambda s: s   # train_toy passes scores, so the critic is the identity
arms = {'non-saturating': (lambda r, f: d2l.rpgan_loss_D(scores, r, f),
                           lambda r, f: d2l.rpgan_loss_G(scores, r, f)),
        'saturating': (lambda r, f: d2l.rpgan_loss_D(scores, r, f),
                       lambda r, f: -d2l.rpgan_loss_D(scores, r, f))}

def first_step_below(trace, level=0.01, every=200):
    below = np.flatnonzero(trace < level)
    return f'{every * below[0]:5d}' if len(below) else ' none'

print('pairing critic; generator loss, runs 0, 1, 2')
for name, (critic_loss, gen_loss) in arms.items():
    traces = [d2l.train_toy(critic_loss, gen_loss, seed) for seed in range(3)]
    medians = ' '.join(f'{np.median(t[-2000 // 200:]):.4f}' for t in traces)
    firsts = ' '.join(first_step_below(t) for t in traces)
    print(f'{name:15s} median JS {medians}   first JS < 0.01 {firsts}')
```

两条分支的拟合误差都在千分之几 nat 或更低。非饱和运行在 2,200 步到 2,600 步之间越过 0.01 nats，正如 :numref:`sec_gan_objectives` 的 logistic 损失一样，因此配对在拟合上毫无损失；而饱和分支的权重在数据附近并不小，每次运行都在 1,800 步率先越过。

然而，当生成器从远离数据处出发时（`d2l.train_shift` 中的 $\theta_0 = 6$，见 :numref:`subsec_gan_objectives_separated_start`），每个生成样本的排序都远低于每个真实样本（$D(x') \ll D(x)$），使饱和排序权重 $w_{\textrm{Rp}}(x')$ 趋于零：

```{.python .input #relativistic-pairing-on-the-separated-start}
%%tab pytorch, jax
steps = (0, 100, 300, 1000, 1500)
print(f'{"":20s}|gradient|   theta at steps {steps}   first |theta| < 0.5')
for name, (critic_loss, gen_loss) in arms.items():
    for seed in range(3):
        thetas, grads, _ = d2l.train_shift(critic_loss, gen_loss, seed)
        hit = np.flatnonzero(np.abs(thetas) < 0.5)
        print(f'{name:15s} {seed}   {np.median(np.abs(grads[:100])):8.3f}   '
              + ''.join(f'{thetas[t]:7.2f}' for t in steps) + '   '
              + (f'{hit[0]:5d}' if len(hit) else 'not reached'))
```

从 $\theta_0 = 6$ 出发，饱和配对生成器的梯度中位数低于 $5 \times 10^{-4}$，1,500 步后仍卡在 $\theta \approx 6.00$；而非饱和配对生成器（`rpgan_loss_G`）收到的梯度约为 $\sim 3$，在所有随机种子下都在 330 步左右达到 $|\theta| < 0.5$。因此在本章其余部分我们使用非饱和配对损失。

## 小结

相对论配对目标（RpGAN）最大化 Bradley–Terry 对数似然 $\Phi(D) = \mathbb{E}_{x \sim p, x' \sim q}[\log \sigma(D(x) - D(x'))]$——即把真实样本排在生成样本之上的对数似然——并恢复对数密度比 $D^\star(x) = \lambda(x) = \log(p(x)/q(x))$（在相差一个加性常数的意义下）。把 $(a_1, a_2)$ 提升到乘积空间 $\mathcal{X} \times \mathcal{X}$ 可知，校准后的最优值 $d_{\mathrm{Rp}}(p, q) = \sup_D \Phi(D) + \log 2$ 等于 $\mathrm{JS}(p \otimes q, q \otimes p) = 2\,\mathrm{JS}(p, q) - I(a_1; a_2)$，并满足 $\mathrm{JS}(p, q) \leq d_{\mathrm{Rp}}(p, q) \leq \min(2\,\mathrm{JS}(p, q), \log 2)$。虽然永久的一对一耦合 $\mathcal{E}_{\mathrm{diag}}$ 能消除离散情形下的丢模碰撞极小值，但独立的小批量重采样会把期望平均回全配对目标 $\mathcal{E}_{\mathrm{all}}$，从而保留这些极小值。最后，当生成样本远离数据时，饱和排序权重 $w_{\textrm{Rp}}(x') = \mathbb{E}_{x \sim p}[\sigma(D(x') - D(x))]$ 消失，而非饱和权重 $1 - w_{\textrm{Rp}}(x')$ 保持接近 $1$，保住了生成器的梯度。

## 练习

1. [code] **饱和与非饱和排序权重。** 考虑一个 5 状态离散空间，数据分布 $p = (0.35, 0.25, 0.20, 0.12, 0.08)$，生成器分布 $q = (0.02, 0.05, 0.13, 0.30, 0.50)$。
    1. 使用两状态单元中的 `js`，计算 $\mathrm{JS}(p, q)$ 与 $d_{\mathrm{Rp}}(p, q)$，验证 25 个样本对状态上的 $\mathrm{JS}(P, Q)$ 与 $D = \lambda$ 处的 $\sup_D \Phi(D) + \log 2$ 相符（分别约为 $0.234$ 与 $0.377$）。
    1. 在 $D = \lambda$ 下对每个状态求饱和权重 $w_{\mathrm{Rp}}$（:eqref:`eq_gan_rp_weights`）与非饱和权重 $1 - w_{\mathrm{Rp}}$ 的值，并比较它们在 $q$ 下的期望。
    1. 在 $D = \lambda$ 下，证明 $\mathbb{E}_{x' \sim q}[w_{\mathrm{Rp}}(x')] = \iint \frac{P Q}{P + Q}\, da_1\, da_2 \leq \tfrac12$，当且仅当 $q = p$ 时取等号，并且当 $p$ 与 $q$ 的支撑分离时它趋于零。
    1. 用配对判别器和两种生成器损失运行 `d2l.train_shift`，初始偏移 `theta0` $\in \{1, 2, 3, 4\}$（每种三个种子），找出饱和生成器停滞的分离距离。
   :exlabel:`ex_relativistic-zero-sum-weights`

1. **$d_{\mathrm{Rp}}$ 与 $2\,\mathrm{JS}(p, q)$ 之间的差距。** ● 考虑 :eqref:`eq_gan_rp_mi` 中次序随机的样本对 $(a_1, a_2)$ 及其排序标签 $y$。
    1. 证明给定 $y$ 时 $a_1$ 与 $a_2$ 条件独立，且对 $k \in \{1, 2\}$ 有 $I(a_k; y) = \mathrm{JS}(p, q)$。
    1. 当 $p$ 与 $q$ 支撑不相交时，直接由样本对混合分布 $\tfrac12(P + Q)$ 计算 $I(a_1; a_2)$，并验证 $I(a_1; a_2) = \mathrm{JS}(p, q) = \log 2$。
    1. 对局部扰动 $q = p\,(1 + \epsilon v)$（$\mathbb{E}_p[v] = 0$），证明 $\mathrm{JS}(p, q) = \Theta(\epsilon^2)$ 而 $I(a_1; a_2) = \Theta(\epsilon^4)$，故当 $\epsilon \to 0$ 时 $d_{\mathrm{Rp}}(p, q) / \mathrm{JS}(p, q) \to 2$。
    1. 在练习 :exref:`ex_relativistic-zero-sum-weights` 的 5 状态分布上数值验证 $d_{\mathrm{Rp}}(p, q) = 2\,\mathrm{JS}(p, q) - I(a_1; a_2)$。
   :exlabel:`ex_relativistic-gap-twice-js`

1. **两个高斯分布。** 设 $\mathbb{R}^d$ 上 $p = \mathcal{N}(0, I_d)$、$q = \mathcal{N}(\mu, I_d)$。
    1. 证明 $\lambda(x)$ 关于 $x$ 是仿射的，且 :eqref:`eq_gan_rp_explicit` 中的 $u = \lambda(x') - \lambda(x)$ 服从高斯分布；求其均值与方差。
    1. 把 $\mathrm{JS}(p, q)$ 写成同样的形式，并求出对所有 $\mu$ 都满足 $\mathrm{JS}\big(p, \mathcal{N}(c\mu, I_d)\big) = d_{\mathrm{Rp}}(p, q)$ 的缩放常数 $c$。
    1. 对 $\|\mu\| \in \{0.1, 1, 2, 4\}$ 用一维数值积分求 $d_{\mathrm{Rp}}(p, q)$ 与 $\mathrm{JS}(p, q)$，并将二者的比值与局部极限和大幅分离极限比较。
   :exlabel:`ex_relativistic-two-gaussians`

1. **成对判别器的可分离性。** ● 把 :eqref:`eq_gan_rp` 中的 $\log \sigma$ 换成一般凹收益 $\ell$，得到 $\Phi_\ell(D) = \mathbb{E}_{x \sim p, x' \sim q}[\ell(D(x) - D(x'))]$。
    1. 对最小二乘收益 $\ell(t) = -(1 - t)^2$，证明 $\mathcal{X} \times \mathcal{X}$ 上的无约束最优成对判别器是 $2\eta - 1 = \tanh\big(\tfrac{\lambda(a_1) - \lambda(a_2)}{2}\big)$（$\eta = P/(P + Q)$），它不能写成 $D(a_1) - D(a_2)$ 的可加分离形式。
    1. 在练习 :exref:`ex_relativistic-zero-sum-weights` 的 5 状态例子上，计算无约束成对最优值与 $\sup_{D \in \mathbb{R}^5} 2\,\Phi_\ell(D)$ 之间的差距。
    1. 在排序先验不平衡（$\alpha \neq \tfrac12$）的 logistic 收益下，推导贝叶斯最优成对判别器，并说明差值类 $D(a_1) - D(a_2)$ 需要如何扩充才能达到它。
   :exlabel:`ex_relativistic-separability-choice-loss-replace`

1. [code] **固定耦合与随机重配对。** ●●
    1. 证明 `losses` 中对 $\mathcal{E}_{\mathrm{diag}}$ 使用的环规则：在任何有向无环边上，判别器可令 $D(x_i) - D(x'_i) \to +\infty$ 使其损失消失；而在 $k$-环上，差值之和为零，$\log \sigma$ 的凹性使等分数处取得最大值 $-k\log 2$。
    1. 把 `count_bad_minima` 扩展到 $n = 4$（256 种配置），验证 $\mathcal{E}_{\mathrm{GAN}}$、$\mathcal{E}_{\mathrm{all}}$ 与 $\mathcal{E}_{\mathrm{diag}}$ 的计数。
    1. 定义对置换平均的最优响应目标 $\frac{1}{n!} \sum_\pi \sup_D \frac{1}{n} \sum_i \log \sigma(D(x_i) - D(x'_{\pi(i)}))$，并在 $n = 3$ 时数出其严格次优局部极小值的数目。将这一情形与一个在许多随机配对小批量上缓慢适应的判别器（它面对的是 $\mathcal{E}_{\mathrm{all}}$）作比较。
   :exlabel:`ex_relativistic-random-repairing`

[Discussions](https://d2l.discourse.group/t/36810)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §16.3]{.kicker}

相对论目标与成对排序<br>**Bradley–Terry 配对判别器 · 平移不变性 · 乘积测度 JS 散度 · 信息论界 · 固定与随机配对损失面**
:::
:::

::: {.slide title="从绝对阈值到成对排序"}
[动机]{.kicker}

单样本判别器以固定零阈值（$D(x) \gtrless 0$）给每个观测 $x$ 打分，而成对偏好模型——如 RLHF 中的 Bradley–Terry 奖励模型——则从分数差预测两个候选中哪个更好：

::: {.cols .vc}
::: {.col}
- **分数平移下的阈值脆弱性：** 给所有判别器分数加常数 $b$ 会翻转针对 $0$ 的单样本阈值判定，尽管真实样本与生成样本的相对次序并未改变。
- **相对论配对（RpGAN；Jolicoeur-Martineau, 2019）：** 将真实样本 $x \sim p$ 与生成样本 $x' \sim q$ 配对，从二者的差值 $D(x) - D(x')$ 预测哪个是真实样本。
- **三个核心问题：** (1) 最优排序器是否仍能估计 $\lambda(x) = \log(p(x)/q(x))$？(2) 它度量的是什么散度？(3) 成对排序何时能防止模式坍缩？
:::

::: {.col .fig}
![](../img/mdl-gan-pairing.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="Bradley–Terry 配对目标（RpGAN）"}
[表述与实现]{.kicker}

给定独立样本对 $(x, x')$（$x \sim p$，$x' \sim q$），相对论配对目标通过 **Bradley–Terry 似然** $\sigma(D(x) - D(x'))$ 对 $x$ 排在 $x'$ 之前的概率建模：

$$\Phi(D) = \mathbb{E}_{x \sim p,\; x' \sim q}\Big[\log \sigma\big(D(x) - D(x')\big)\Big]$$

- 判别器最大化 $\Phi(D)$（即在小批量对齐对 $(x_i, x'_i)$ 上最小化 $-\Phi(D) = \mathbb{E}[\operatorname{softplus}(D(x') - D(x))]$），而实用的非饱和生成器损失 `rpgan_loss_G` 交换了参数：

@relativistic-the-bradley-terry-critic
:::

::: {.slide title="平移不变性与最优配对判别器"}
[最优性定理]{.kicker}

::: {.cols .vc}
::: {.col}
$$\frac{\delta \Phi}{\delta D(t)} = 0 \quad \Longleftrightarrow \quad D^\star(x) = \log \frac{p(x)}{q(x)} + c = \lambda(x) + c$$

- **平移不变性：** 对任意常数 $b \in \mathbb{R}$，$\Phi(D + b) = \Phi(D)$。单个分数 $D(x')$ 的符号是任意的；应监控**成对排序准确率** $P(D(x) > D(x'))$。
- **唯一的最优排序器：** 由于 $\log \sigma$ 严格凹，令泛函导数 $\delta \Phi / \delta D(t)$ 为零可将 $D^\star(x) = \lambda(x) + c$ 确定为在相差加性平移 $c$ 意义下唯一。
:::

::: {.col .fig}
@fig:ch16-gan-shift-invariance
:::
:::
:::

::: {.slide title="演算示例：两状态上的成对排序"}
[具体计算]{.kicker}

考虑两状态空间 $\{0, 1\}$，$p = (0.8, 0.2)$，$q = (0.2, 0.8)$。比较乘积分布 $P = p \otimes q$（真实样本在前）与 $Q = q \otimes p$（真实样本在后）：

| 有序对 $(a_1, a_2)$ | $(0, 0)$（平局） | $(1, 1)$（平局） | $(0, 1)$（混合） | $(1, 0)$（混合） |
| :--- | :--- | :--- | :--- | :--- |
| **$P = p \otimes q$（真实样本在前）** | $0.16$ | $0.16$ | **$0.64$** | $0.04$ |
| **$Q = q \otimes p$（真实样本在后）** | $0.16$ | $0.16$ | $0.04$ | **$0.64$** |

- 平局对 $(0, 0)$ 与 $(1, 1)$ 不携带任何次序信息，而混合对 $(0, 1)$ 以后验概率 $\frac{0.64}{0.64 + 0.04} = \frac{16}{17} \approx 94.1\%$ 识别出真实元素（单样本只有 $80\%$）。
- 在 $D^\star(0) - D^\star(1) = \lambda(0) - \lambda(1) = \log 16$ 处，增益 $\sup_D \Phi(D) + \log 2 \approx 0.319$ nats 等于 $\mathrm{JS}(P, Q)$（是 $\mathrm{JS}(p, q) \approx 0.193$ nats 的 $1.66\times$）：

@!relativistic-two-atoms-by-hand
:::

::: {.slide title="提升到乘积空间：为何差值就足够"}
[提升引理]{.kicker}

::: {.cols .vc}
::: {.col}
$$\log \frac{dP}{dQ}(a_1, a_2) = \log \frac{p(a_1)\,q(a_2)}{q(a_1)\,p(a_2)} = \lambda(a_1) - \lambda(a_2)$$

- **乘积空间对数损失博弈：** 把有序对 $(a_1, a_2)$ 看作来自 $P = p \otimes q$（真实样本在前）或 $Q = q \otimes p$（真实样本在后）的单次抽取。
- **零限制差距：** 由于无约束的最优成对判别器 $\mathcal{D}^\star(a_1, a_2) = \lambda(a_1) - \lambda(a_2)$ 已具差值形式，把判别器限制在 $\mathcal{D}(a_1, a_2) = D(a_1) - D(a_2)$ 上即可精确达到上确界 $V_{P,Q} = 2\,\Phi(D)$。
:::

::: {.col .fig}
@fig:ch16-gan-lifting-product
:::
:::
:::

::: {.slide title="定理：校准配对散度"}
[乘积空间的 Jensen–Shannon]{.kicker}

::: {.cols .vc}
::: {.col}
$$d_{\mathrm{Rp}}(p, q) := \sup_D \Phi(D) + \log 2 = \mathrm{JS}\big(p \otimes q,\; q \otimes p\big)$$

- **熵形式与显式期望形式：** 等于 $H(\frac{1}{2}(p \otimes q + q \otimes p)) - H(p) - H(q) = \log 2 - \mathbb{E}_{p,q}[\log(1 + \frac{q(x)p(x')}{p(x)q(x')})]$。
- **互信息解释：** 对次序随机、带排序标签 $y \in \{0, 1\}$ 的样本对 $(a_1, a_2)$，$d_{\mathrm{Rp}}(p, q) = I((a_1, a_2); y)$ 是该样本对携带的关于哪个成员是真实样本的信息量。
:::

::: {.col .fig}
@fig:ch16-gan-drp-entropy
:::
:::
:::

::: {.slide title="信息论界：比较 d_Rp 与 JS"}
[互信息的链式法则]{.kicker}

::: {.cols .vc}
::: {.col}
$$d_{\mathrm{Rp}}(p, q) = I(a_1; y) + I(a_2; y \mid a_1) = 2\,\mathrm{JS}(p, q) - I(a_1; a_2)$$

- **平衡点附近（$q \to p$）：** 冗余项 $I(a_1; a_2) = \Theta(\|p - q\|^4)$ 比 $\mathrm{JS}(p, q) = \Theta(\|p - q\|^2)$ 消失得更快，故 $d_{\mathrm{Rp}}(p, q) \approx 2\,\mathrm{JS}(p, q)$。
- **一般三明治界：** $\mathrm{JS}(p, q) \le d_{\mathrm{Rp}}(p, q) \le \min(2\,\mathrm{JS}(p, q), \log 2)$，在支撑不相交时同样于 $\log 2$ 处饱和。
:::

::: {.col .fig}
@fig:ch16-gan-mi-sandwich
:::
:::
:::

::: {.slide title="生成器更新中的相对论排序权重"}
[逐样本梯度加权]{.kicker}

::: {.cols .vc}
::: {.col}
$$\nabla_\theta \Phi = -\mathbb{E}_z\Big[w_{\textrm{Rp}}(G_\theta(z))\,\nabla_\theta D(G_\theta(z))\Big], \quad w_{\textrm{Rp}}(x') = \mathbb{E}_{x \sim p}\Big[\sigma\big(D(x') - D(x)\big)\Big]$$

- **饱和与非饱和排序权重：** $w_{\textrm{Rp}}(x')$ 是 $x'$ 胜过真实数据 $x \sim p$ 的期望获胜概率；`rpgan_loss_G` 使用 $1 - w_{\textrm{Rp}}(x') = \mathbb{E}_p[\sigma(D(x) - D(x'))]$，当 $D(x') \ll D(x)$ 时 $\approx 1$。
- **平移不变的比较：** 把 $D(x')$ 与真实分数的实时分布 $D(x)$ 比较，而非与固定零阈值比较。
:::

::: {.col .fig}
@fig:ch16-gan-rank-weight
:::
:::
:::

::: {.slide title="离散模式覆盖损失面：三种目标"}
[Sun、Fang 与 Schwing 的分析]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathcal{E}_{\mathrm{diag}} = \sup_D \frac{1}{n}\sum_{i=1}^n \log\sigma\big(D(x_i) - D(x'_i)\big), \qquad \mathcal{E}_{\mathrm{all}} = \sup_D \frac{1}{n^2}\sum_{i,j=1}^n \log\sigma\big(D(x_i) - D(x'_j)\big)$$

- **三种耦合情形：** $\mathcal{E}_{\mathrm{GAN}} = \mathrm{JS}(\hat{p}, \hat{q}) - \log 2$（单样本）、$\mathcal{E}_{\mathrm{diag}}$（永久一对一耦合 $x_i \leftrightarrow x'_i$）与 $\mathcal{E}_{\mathrm{all}} = d_{\mathrm{Rp}}(\hat{p}, \hat{q}) - \log 2$（全部 $n^2$ 个对）。
- **碰撞（$n^n - n!$ 种配置）：** 每个 $x'_i$ 都落在真实点 $\{x_1, \ldots, x_n\}$ 上，但至少有两个重合，使某个真实模式未被覆盖。
:::

::: {.col .fig}
@fig:ch16-gan-collision-graphs
:::
:::
:::

::: {.slide title="跨出碰撞：固定配对与全配对"}
[有向图上的环规则]{.kicker}

在固定配对 $\mathcal{E}_{\mathrm{diag}}$ 下，从每个真实下标 $i$ 向其配对生成点 $x'_i$ 所在位置画一条有向箭头。沿任何有向环，分数差 $\sum (D(x_i) - D(x'_i)) = 0$ 相互抵消，$\log\sigma$ 的凹性迫使分数相同（每个环边 $-\log 2$）；而在无环箭头上，$D(x_i) - D(x'_i) \to +\infty$ 可达到 $0$：

@!relativistic-paired-landscapes-1

- 当两个生成点都碰撞在 $x_1$ 上（`[0, 0]`）、随后 $x'_2$ 向 $x_2$ 跨出（`[0, 0.1]`）时，$\mathcal{E}_{\mathrm{GAN}}$ 与 $\mathcal{E}_{\mathrm{all}}$ 都严格**上升**（从 $-0.477$ 与 $-0.347$ 升到 $-0.347$ 与 $-0.173$），把 $x'_2$ 困在碰撞处。
- 在固定配对 $\mathcal{E}_{\mathrm{diag}}$ 下，自环 $1 \to 1$ 保持 $-\log 2$ 不变，无环边 $2 \to x'_2$ 保持 $0$，因此损失一路**完全平坦**地保持 $-0.5\log 2 \approx -0.347$ 直到 $x_2$。
:::

::: {.slide title="枚举次优碰撞极小值"}
[固定耦合与小批量重配对]{.kicker}

在 $\{0, \ldots, n-1\}^n$ 的所有配置（$n = 2, 3$）中，数出作为严格局部极小值的碰撞：

@relativistic-paired-landscapes-2

@!relativistic-paired-landscapes-3
:::

::: {.slide title="为何小批量训练面对全配对碰撞"}
[实践陷阱]{.kicker}

::: {.cols .vc}
::: {.col}
- **Sun 等（2020）证明了什么：** 固定一对一耦合目标 $\mathcal{E}_{\mathrm{diag}}$ 有 **$0$** 个次优碰撞局部极小值（$0$ 对 $n^n - n!$），因为任何不在有向环上的碰撞点 $x'_i$ 都能沿平坦平台向 $x_i$ 移动。
- **小批量重配对下会发生什么：** 每一步都从 $p$ 和 $q$ 重新抽取独立小批量会对随机配对求平均，评估的是**全配对期望** $\mathcal{E}_{\mathrm{all}} = d_{\mathrm{Rp}}(\hat{p}, \hat{q}) - \log 2$（它保留全部 $n^n - n!$ 个碰撞极小值）。
- **要点：** 在 §{sec_gan_convergence} 中，我们在 25 个高斯上的 $2 \times 2$ 实验证实，驱动模式覆盖的是 $R_1 + R_2$ 梯度惩罚，而非配对本身。
:::

::: {.col .fig}
@fig:ch16-gan-minibatch-repair
:::
:::
:::

::: {.slide title="数据附近的饱和与非饱和配对"}
[重叠混合基准]{.kicker}

当 $p$ 与 $q$ 已经重叠时——例如在 3 分量二维高斯混合基准上（$\mathrm{JS}(p, q_0) = 0.529$ nats）——饱和配对生成器损失（$\min_G \Phi(D)$，权重 $w_{\textrm{Rp}}$）与非饱和配对损失（`rpgan_loss_G`，权重 $1 - w_{\textrm{Rp}}$）都收敛到相差千分之几 nat 以内：

@!relativistic-pairing-on-the-mixture-testbed

- 在数据分布附近，生成样本经常排在真实样本之上（$w_{\textrm{Rp}}(x') \approx \frac{1}{2}$），两个权重都不饱和，饱和分支实际上更早越过 $\mathrm{JS} < 0.01$ nats（第 $1{,}800$ 步对 $2{,}200\text{--}2{,}600$ 步）。
:::

::: {.slide title="相距六个单位：饱和配对停滞"}
[分离起点基准]{.kicker}

当从远离数据处初始化时——一维高斯平移问题（$p = \mathcal{N}(0, 1)$，$q_\theta = \mathcal{N}(\theta, 1)$）上的 $\theta_0 = 6.0$——每个生成样本的排序都远低于每个真实样本（$D(x') \ll D(x)$），使 $w_{\textrm{Rp}}(x') = \mathbb{E}_p[\sigma(D(x') - D(x))] \to 0$：

@!relativistic-pairing-on-the-separated-start

::: {.d2l-note}
**为什么我们总是使用 `rpgan_loss_G`：** 在 $\theta_0 = 6.0$ 处，饱和配对生成器收到的梯度中位数低于 $5 \times 10^{-4}$，$1{,}500$ 步后仍卡在 $\theta = 6.00$；而非饱和配对生成器（$1 - w_{\textrm{Rp}} \approx 1$）收到的梯度 $\approx 3.1$，并在第 $330$ 步左右达到 $|\theta| < 0.5$。
:::
:::

::: {.slide title="概念自查：相对论判别器与配对"}
[检验你的理解]{.kicker}

测试你对相对论成对目标的理解：

1. **散度之比 $d_{\mathrm{Rp}}(p, q) / \mathrm{JS}(p, q)$ 的行为：** 在我们的两状态例子上，$d_{\mathrm{Rp}}(p, q) / \mathrm{JS}(p, q) = 0.319 / 0.193 \approx 1.66$。当 $q \to p$ 时这个比值趋于什么值？当 $p$ 与 $q$ 支撑不相交时又趋于什么值？
2. **固定配对下的逃离路径：** 对 $n = 2$、固定配对 $x_1 \leftrightarrow x'_1$ 与 $x_2 \leftrightarrow x'_2$ 的情形，假设两个生成点都碰撞在 $x_1$ 上（$x'_1 = x'_2 = x_1$）。最优响应配对损失 $\mathcal{E}_{\mathrm{diag}}$ 是多少？当 $x'_2$ 从 $x_1$ 连续移向 $x_2$ 时它如何变化？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 由 $d_{\mathrm{Rp}}(p, q) = 2\,\mathrm{JS}(p, q) - I(a_1; a_2)$：当 $q \to p$ 时，$I(a_1; a_2) = \Theta(\|p - q\|^4)$ $\ll$ $\mathrm{JS}(p, q) = \Theta(\|p - q\|^2)$，故比值趋于 **$2$**。在支撑不相交时，$d_{\mathrm{Rp}}$ 与 $\mathrm{JS}$ 都在 $\log 2$ 处饱和，故比值趋于 **$1$**。
2. 在 $x'_1 = x'_2 = x_1$ 处，边 $1 \to 1$ 构成 1-环（贡献 $-\frac{1}{2}\log 2$），而边 $2 \to 1$ 无环（贡献 $0$），故 $\mathcal{E}_{\mathrm{diag}} = -\frac{1}{2}\log 2 \approx -0.347$。当 $x'_2$ 穿过空白区域移向 $x_2$ 时，$\mathcal{E}_{\mathrm{diag}}$ 保持**完全平坦**于 $-\frac{1}{2}\log 2$，一旦 $x'_2$ 落在 $x_2$ 上（闭合第二个 1-环 $2 \to 2$）就降到 $-\log 2$。
:::
:::

::: {.slide title="概念自查：相对论判别器与配对（续）"}
[检验你的理解]{.kicker}

3. **解读单个判别器分数：** 训练好 RpGAN 判别器后，你在一张生成图像上得到 $D(x') = +3.5$。$D(x') > 0$ 是否意味着判别器认为 $x'$ 更可能是真实样本而非生成样本？

::: {.d2l-note .fragment .fade-up}
**答案：**

3. **不是。** 由于 $\Phi(D + b) = \Phi(D)$ 具有平移不变性，$D$ 的零点是任意的。只有成对差值 $D(x) - D(x')$（或排序准确率 $P(D(x) > D(x'))$）才有意义。
:::
:::

::: {.slide title="小结：相对论配对目标"}
[关键要点]{.kicker}

| 概念 / 性质 | 数学表达 | 与经典对数损失 GAN 的关系 | 实践含义 |
| :--- | :--- | :--- | :--- |
| **Bradley–Terry 判别器（$\Phi$）** | $\Phi(D) = \mathbb{E}_{x \sim p,\, x' \sim q}[\log\sigma(D(x) - D(x'))]$ | 用成对排序替换阈值 $D(x) \gtrless 0$ | 对常数平移 $D \mapsto D + b$ 不变 |
| **最优排序判别器** | $D^\star(x) = \lambda(x) + c = \log \frac{p(x)}{q(x)} + c$ | 在相差平移 $c$ 意义下同一对数密度比 | 监控成对准确率 $P(D(x) > D(x'))$，而非符号 |
| **校准配对散度** | $d_{\mathrm{Rp}}(p, q) = \sup_D \Phi(D) + \log 2$ $= \mathrm{JS}(p \otimes q, q \otimes p)$ | $d_{\mathrm{Rp}}(p, q) = 2\,\mathrm{JS}(p, q) - I(a_1; a_2)$ | $\mathrm{JS} \le d_{\mathrm{Rp}} \le \min(2\,\mathrm{JS}, \log 2)$；在 $\log 2$ 处饱和 |
| **相对论排序权重** | $w_{\textrm{Rp}}(x') = \mathbb{E}_{x \sim p}[\sigma(D(x') - D(x))]$ | 把 $D(x')$ 与真实分布 $D(x)$ 比较 | 使用非饱和权重 $1 - w_{\textrm{Rp}}(x')$（`rpgan_loss_G`） |
| **固定配对与全配对损失面** | $\mathcal{E}_{\mathrm{diag}}$（固定 $x_i \leftrightarrow x'_i$）与 $\mathcal{E}_{\mathrm{all}}$（$n^2$ 个对） | $\mathcal{E}_{\mathrm{diag}}$ 有 $0$ 个碰撞极小值；$\mathcal{E}_{\mathrm{all}}$ 有 $n^n - n!$ 个 | 随机小批量重配对平均后面对 $\mathcal{E}_{\mathrm{all}}$ |
:::
