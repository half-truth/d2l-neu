# 生成对抗网络
:label:`sec_basic_gan`

:citet:`Goodfellow.Pouget-Abadie.Mirza.ea.2014` 通过将生成器网络与一个二元分类器配对，引入了*生成对抗网络*（generative adversarial networks，GAN），该分类器被称为*判别器*（discriminator）或*评论家*（critic），它学习区分真实数据与生成样本，颇似 :numref:`subsec_covariate-shift-correction` 中用于协变量偏移纠正的域分类器。

两个根本问题随之而来：

1. 如果生成器骗过了判别器，它是否真的学会了匹配数据分布 $p$？
2. 当判别器能够轻松区分生成样本与真实数据时，它的梯度还能否引导生成器趋向 $p$？

由于固定生成器的最优判别器可以闭式导出，我们可以解析地回答这两个问题。随后，我们在一个二维高斯问题上验证我们的分析——该问题的精确密度与 KL 散度均可闭式求得；最后在 Fashion-MNIST 图像上训练一个多层感知机生成器。

```{.python .input #gan-generative-adversarial-networks}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #gan-generative-adversarial-networks}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 从似然到双样本比较

### 隐式生成器

最大似然估计需要在每个观测点处计算模型的对数密度 $\log p_\theta(x)$。相比之下，本章的生成器是*隐式的*（implicit）：它们采样一个潜向量 $z \sim \mathcal{N}(0, I_{d_z})$，并将其送入确定性网络 $x' = G(z)$。当潜维度 $d_z$ 小于数据维度 $d_x$ 时，生成样本位于一个低维流形上，在 $\mathbb{R}^{d_x}$ 上关于勒贝格测度不存在密度。即便 $d_z = d_x$，用变量替换公式计算诱导密度也要求 $G$ 可逆且其 Jacobian 行列式易于计算。

此外，测试对数似然高并不能保证样本真实 :cite:`Theis.Oord.Bethge.2016`。考虑真实数据分布与均匀噪声或高斯噪声的混合：

$$
\tilde p \;=\; 0.01\, p_{\textrm{data}} + 0.99\, p_{\textrm{noise}}.
$$
:eqlabel:`eq_gan_noise_mixture`

由于处处有 $\tilde p(x) \geq 0.01\, p_{\textrm{data}}(x)$，其期望对数似然与真实数据分布之差至多为 $\log 100 \approx 4.6$ 奈特——对图像而言这一差异可忽略不计，因为图像的对数似然横跨数千奈特。然而，从 $\tilde p$ 中抽取的样本有 99% 是纯噪声。因此，评估一个样本生成器必须直接检查其样本。

### 区分真实样本与生成样本

*双样本检验*（two-sample test）检验两组样本是否来自同一分布，实现它的一种自然方式是训练一个二元分类器来分开它们。GAN 正是利用这一分类器为生成器提供梯度。令 $y \sim \textrm{Bernoulli}(\tfrac12)$ 为均衡的来源标签：若 $y = 1$，则从数据分布抽取 $x \sim p$；若 $y = 0$，则从生成器分布抽取 $x \sim q$。$x$ 的边际分布是均衡混合分布 $m = (p + q)/2$。

*评论家*（critic，或*判别器*）是一个函数 $D: \mathcal{X} \to \mathbb{R}$，它输出*真实性 logit*（realness logit），使得 $\sigma(D(x)) = 1/(1 + e^{-D(x)})$ 估计后验概率 $P(y = 1 \mid x)$。按照 :citet:`Goodfellow.Pouget-Abadie.Mirza.ea.2014`，我们的代码用 `net_D` 和 `update_D` 表示判别器网络，而正文在后文也会用*评论家*一词来涵盖非概率型的打分网络。（注意，GAN 的评论家不同于 actor–critic 强化学习中的价值函数评论家，见 :numref:`sec_actorcritic`。）

如 :numref:`fig_gan` 所示，训练在两个网络之间交替进行：更新判别器以区分真实小批量与生成小批量，并通过经判别器反向传播的梯度更新生成器，使其样本更难被判为假。

![对抗训练。生成器 $G$ 将潜变量采样 $z$ 映射为生成样本，评论家 $D$ 对生成样本和真实样本打分。评论家在真实数据上最大化其得分、在生成样本上最小化它，而生成器利用经 $D$ 反向传播的梯度使两个分布不可区分。](../img/mdl-gan-architecture.svg)
:label:`fig_gan`

## 对数损失目标

在均衡的真实样本与生成样本上用二元交叉熵（对数损失）训练判别器，便得到 :citet:`Goodfellow.Pouget-Abadie.Mirza.ea.2014` 的极小极大价值函数：

$$
V(D) \;=\; \mathbb{E}_{x \sim p}\big[\log \sigma(D(x))\big] + \mathbb{E}_{x' \sim q}\big[\log \sigma(-D(x'))\big].
$$
:eqlabel:`eq_gan_V`

判别器最大化 $V(D)$，而生成器只影响第二项并力求最小化 $V(D)$，从而形成极小极大问题 $\min_G \max_D V(D)$。

### 最优评论家

对于固定的生成器分布 $q$，最大化 :eqref:`eq_gan_V` 可按 $x$ 逐点解耦。在每个点 $x$ 处，被积函数为 $p(x) \log \sigma(D(x)) + q(x) \log \sigma(-D(x))$。令 $u = \sigma(D(x)) \in (0, 1)$，利用一阶条件 $p/u = q/(1-u)$ 最大化严格凹函数 $p \log u + q \log(1-u)$，得到唯一的最优解：

$$
\begin{aligned}
\sigma(D^\star(x)) &= \frac{p(x)}{p(x) + q(x)} = P(y = 1 \mid x), \\
D^\star(x) &= \log \frac{p(x)}{q(x)} = \lambda(x).
\end{aligned}
$$
:eqlabel:`eq_gan_dstar`

因此，最优判别器输出贝叶斯后验 $P(y = 1 \mid x)$，其 logit $D^\star(x)$ 等于*对数密度比*（log density ratio）$\lambda(x) = \log \rho(x)$，其中 $\rho(x) = p(x)/q(x)$。尽管 $q(x)$ 没有闭式密度，二元分类却能直接从样本估计 $\log(p/q)$。此外，对数损失目标还唯一地确定了 $D^\star$ 的加性常数：将 $D^\star$ 平移任何非零常数 $b$ 都会严格减小 $V$（习题 :exref:`ex_gan-log-loss-game-identifies`），因此 $D^\star(x) > 0$ 恰好在 $p(x) > q(x)$ 处成立。

例如，对于两个单位方差的高斯分布 $p = \mathcal{N}(0, 1)$ 和 $q = \mathcal{N}(\mu, 1)$，最优 logit 是 $x$ 的仿射函数：

$$
\lambda(x) = -\frac{x^2}{2} + \frac{(x - \mu)^2}{2} = \mu \Big(\frac{\mu}{2} - x\Big),
$$

它在中间点 $\mu/2$ 处变号。当 $p$ 和 $q$ 的协方差矩阵不同的时候，$\lambda(x)$ 是 $x$ 的二次函数，需要非线性的判别器。

### 与 Jensen–Shannon 散度的联系

将最优判别器 $\sigma(D^\star) = p/(2m)$ 与 $\sigma(-D^\star) = q/(2m)$ 代回 :eqref:`eq_gan_V`，即可揭示面对最优判别器时生成器最小化的是什么：

$$
\begin{aligned}
V(D^\star) &= \int p \log \frac{p}{2m} + \int q \log \frac{q}{2m} \\
&= D_{\textrm{KL}}(p \,\|\, m) + D_{\textrm{KL}}(q \,\|\, m) - 2 \log 2 .
\end{aligned}
$$

利用 Jensen–Shannon 散度（JS 散度）的定义 $\mathrm{JS}(p, q) = \tfrac12 D_{\textrm{KL}}(p \,\|\, m) + \tfrac12 D_{\textrm{KL}}(q \,\|\, m)$，我们得到：

$$
\max_D V(D) = 2\,\mathrm{JS}(p, q) - 2 \log 2 .
$$
:eqlabel:`eq_gan_js_value`

由于 $\mathrm{JS}(p, q) \geq 0$ 且当且仅当 $q = p$ 时取等号，最小化 $\max_D V(D)$ 将在全局最小值 $-2\log 2$ 处唯一地恢复数据分布 $q = p$（此时 $D^\star(x) = 0$ 处处成立，判别器退化为随机猜测）。

将 $D_{\textrm{KL}}(p \,\|\, m)$ 和 $D_{\textrm{KL}}(q \,\|\, m)$ 用微分熵展开，可以得到一个信息论解释：

$$
\mathrm{JS}(p, q) \;=\; H(m) - \frac{H(p) + H(q)}{2} \;=\; I(x; y).
$$
:eqlabel:`eq_gan_entropy_gap`

换言之，$\mathrm{JS}(p, q)$ 等于样本 $x \sim m$ 与其二值来源标签 $y$ 之间的互信息 $I(x; y)$。由于一个二值标签至多携带 $\log 2$ 奈特（nats）的信息，故 $0 \leq \mathrm{JS}(p, q) \leq \log 2$，并且只要 $p$ 与 $q$ 的支撑集不相交，就会达到 $\log 2$。

### 支撑集不相交与梯度消失
:label:`subsec_gan_disjoint_supports`

由于 $\mathrm{JS}(p, q)$ 在 $\log 2$ 处饱和，当 $p$ 与 $q$ 的支撑集不重叠时，极小极大目标就变成常数。例如，若 $p = \delta_0$ 与 $q_\theta = \delta_\theta$ 是 $\mathbb{R}$ 上的点质量，则对每个 $\theta \neq 0$ 都有 $\mathrm{JS}(p, q_\theta) = \log 2$，无论 $\theta$ 多么接近 $0$，关于 $\theta$ 的梯度都为零。即便支撑集在尾部重叠，例如 $p = \mathcal{N}(0, 1)$ 与 $q = \mathcal{N}(\mu, 1)$，$\mathrm{JS}(p, q)$ 在 $\mu = 1, 2, 4$ 处分别为 $0.11$、$0.34$ 和 $0.63$ 奈特；而在 $\mu = 8$ 处，它与 $\log 2 \approx 0.6931$ 的差距已在 $10^{-4}$ 之内。:numref:`fig_gan_js_saturation` 画出了整条曲线：早在两个高斯分布在任何正式意义上停止重叠之前，曲线就已经变平了。

![Jensen–Shannon 散度在 $p = \mathcal{N}(0, 1)$ 与 $q = \mathcal{N}(\mu, 1)$ 之间随平移量 $\mu$ 的变化。散度在几个标准差之内就达到其上限 $\log 2$。超过这一点曲线变平，而平坦的曲线不会给生成器任何梯度。](../img/mdl-gan-js-saturation.svg)
:label:`fig_gan_js_saturation`

在高维情形，支撑集不相交是常态而非例外：自然图像和生成器 $G: \mathbb{R}^{d_z} \to \mathbb{R}^{d_x}$（$d_z \ll d_x$）的输出都集中在低维流形上，而这些流形的交集测度通常为零 :cite:`Arjovsky.Bottou.2017`。当判别器完美地将它们分开时，极小极大值就饱和了。

最直接的补救办法是让支撑集重叠。假设在判别器看到每个真实样本和每个生成样本之前，都给它们加上尺度为 $s$ 的独立高斯噪声。这样判别器比较的是两个处处为正的平滑化密度。对于上面的点质量，它们是 $\mathcal{N}(0, s^2)$ 和 $\mathcal{N}(\theta, s^2)$，其散度就是 :numref:`fig_gan_js_saturation` 的曲线在 $\mu = \theta/s$ 处的读数：只要 $\theta$ 在 $s$ 的几倍范围之内，生成器就能得到梯度。这就是*实例噪声*（instance noise）:cite:`Sonderby.Caballero.Theis.ea.2017,Arjovsky.Bottou.2017`。遗憾的是，生成器此时匹配的是被模糊的数据而非数据本身，所以训练过程中必须把 $s$ 逐渐退火到零。这一思想将在 :numref:`sec_gan_beyond` 中再次出现，届时样本由扩散模型加噪。

## 生成器的梯度

在实践中，生成器是针对固定的判别器 $D$ 作梯度步，而不是直接最小化 $\max_D V(D)$。让我们考察生成器目标的梯度。

### 饱和与非饱和权重

在字面上的极小极大表述中，生成器关于其参数 $\theta$ 最小化 $\mathbb{E}_z[\log \sigma(-D(G(z)))]$。利用 $\tfrac{d}{du} \log \sigma(-u) = -\sigma(u)$ 和 $x' = G(z)$，梯度为：

$$
\begin{aligned}
&\nabla_\theta \, \mathbb{E}_z\big[\log \sigma(-D(G(z)))\big] \\
&\qquad = -\,\mathbb{E}_z\big[\sigma(D(x'))\, \nabla_\theta D(G(z))\big].
\end{aligned}
$$

每个生成样本 $x'$ 都沿着 $\nabla_\theta D(G(z))$ 向上坡方向被推动，权重为 $\sigma(D(x'))$——判别器对 $x'$ 为真实样本的估计概率。当判别器自信地拒绝一个样本（$D(x') \ll 0$）时，该权重 $\sigma(D(x')) \approx e^{D(x')}$ 指数级变小，导致生成器梯度恰恰在生成器最需要改进之时*饱和*（saturate）。

为避免这种饱和，:citet:`Goodfellow.Pouget-Abadie.Mirza.ea.2014` 训练生成器最大化其样本被判为真实的对数概率，即最小化 $-\mathbb{E}_z[\log \sigma(D(G(z)))]$。由于 $\tfrac{d}{du} \log \sigma(u) = \sigma(-u)$，其梯度为：

$$
\begin{aligned}
&\nabla_\theta \Big({-\mathbb{E}_z\big[\log \sigma(D(G(z)))\big]}\Big) \\
&\qquad = -\,\mathbb{E}_z\big[\sigma(-D(x'))\, \nabla_\theta D(G(z))\big].
\end{aligned}
$$

两个目标都把每个样本推向同一方向 $\nabla_\theta D(G(z))$，仅在每个样本的标量权重上有所不同：

$$
\begin{aligned}
w_{\textrm{sat}}(x') &= \sigma(D(x')), \\
w_{\textrm{ns}}(x') &= \sigma(-D(x')) = 1 - \sigma(D(x')).
\end{aligned}
$$
:eqlabel:`eq_gan_weights`

如 :numref:`fig_gan_weights` 所示，*非饱和*权重 $w_{\textrm{ns}}(x')$ 在被自信拒绝的样本（$D(x') \ll 0$）处趋近于 $1$，而 $w_{\textrm{sat}}(x')$ 则按 $e^{D(x')}$ 衰减（比值 $w_{\textrm{ns}}/w_{\textrm{sat}} = e^{-D(x')}$，在 $D = -3$ 时为 $20\times$，在 $D = -5$ 时为 $148\times$）。

![逐样本生成器梯度权重随判别器 logit $D(x')$ 的变化（对数刻度）。对于被自信拒绝的样本（$D(x') \ll 0$），饱和权重 $\sigma(D)$ 指数级衰减，而非饱和权重 $\sigma(-D)$ 保持接近 1。](../img/mdl-gan-weights.svg)
:label:`fig_gan_weights`

### 非饱和损失的有效散度

当判别器被固定在其最优响应 $D = \lambda = \log(p/q)$ 时，非饱和生成器损失下降的是什么散度？利用 $\log \sigma(-D) - \log \sigma(D) = -D$，我们可以将非饱和目标分解为：

$$
\begin{aligned}
&-\mathbb{E}_{x'}\big[\log \sigma(D(x'))\big] \\
&\qquad = \mathbb{E}_{x'}\big[-D(x')\big] - \mathbb{E}_{x'}\big[\log \sigma(-D(x'))\big].
\end{aligned}
$$

固定 $D$ 为 $\lambda$ 后，右边第一项关于 $q$ 的梯度与反向 KL 散度 $D_{\textrm{KL}}(q \,\|\, p) = \mathbb{E}_q[\log(q/p)]$ 相同，而第二项是极小极大损失的负值；由包络定理，其梯度等于 $2\,\mathrm{JS}(p, q) = D_{\textrm{KL}}(p \,\|\, m) + D_{\textrm{KL}}(q \,\|\, m)$ 的梯度 :cite:`Arjovsky.Bottou.2017`（习题 :exref:`ex_gan-generator-weight-divergences`）。利用 $\log(q/p) - \log(q/m) = \log(m/p)$ 和 $p + q = 2m$ 合并各积分，得到：

$$
\begin{aligned}
&D_{\textrm{KL}}(q \,\|\, p) - D_{\textrm{KL}}(p \,\|\, m) - D_{\textrm{KL}}(q \,\|\, m) \\
&\qquad = \int q \log \frac{m}{p} + \int p \log \frac{m}{p} \\
&\qquad = \int (p + q) \log \frac{m}{p} \;=\; 2\, D_{\textrm{KL}}(m \,\|\, p).
\end{aligned}
$$
:eqlabel:`eq_gan_ns_divergence`

因此，面对最优评论家，非饱和生成器下降的是 $2\,D_{\textrm{KL}}(m \,\|\, p)$，即*软化反向 KL 散度*（softened reverse KL divergence）:cite:`Shannon.Poole.Mariooryad.ea.2020`，它与原目标共享唯一的全局最小值 $q = p$。

考察 $2\,D_{\textrm{KL}}(m \,\|\, p)$ 可以看出它对误差的惩罚是不对称的：

- 在 $q(x) > 0$ 而 $p(x) = 0$ 处（数据支撑之外的虚假样本），$m(x) > 0 = p(x)$ 且 $D_{\textrm{KL}}(m \,\|\, p) = \infty$，对不真实样本的惩罚极重。
- 在 $p(x) > 0$ 而 $q(x) = 0$ 处（数据中被丢掉的模式），$m(x) = p(x)/2$，被积函数只贡献 $p(x) \log \tfrac12$，是一个很小的有限惩罚。

### 模式丢失
:label:`subsec_gan_mode_dropping`

当生成器只覆盖多模态分布 $p$ 的部分模式时，就会出现*模式丢失*（mode dropping，或称*模式塌缩*，mode collapse）。设 $p$ 是两个不相交模式的等权混合，而 $q$ 完美匹配其中一个模式却遗漏了另一个。在被覆盖的模式上，$p = q/2$，故 $D_{\textrm{KL}}(q \,\|\, p) = \log 2 \approx 0.69$ 奈特，$\mathrm{JS}(p, q) \approx 0.22$ 奈特，$2\,D_{\textrm{KL}}(m \,\|\, p) \approx 0.26$ 奈特。丢掉一半的数据分布只花费四分之一奈特。相比之下，最大似然最小化的是前向 KL 散度 $D_{\textrm{KL}}(p \,\|\, q)$，只要 $p$ 的任何一部分被赋予零密度，它就是无穷大。

更糟的是，在最优判别器响应 $D^\star(x) = \log(p(x)/q(x)) = -\log 2$（在被覆盖的模式上）处，$D^\star$ 在 $q$ 的支撑集上为常数，于是 $\nabla_\theta D^\star(G(z)) = 0$：被覆盖模式上的局部梯度消失，无法提供任何指向缺失模式的信号。即便判别器不完美——比如给被覆盖模式上的生成样本打 $D = 3$、给未覆盖模式上的真实样本打 $D = 5$——每个生成样本也只通过与固定零阈值的比较被加权（$\sigma(-3) \approx 0.05$），未覆盖真实模式上的更高得分根本不会进入生成器的更新。:numref:`sec_gan_relativistic` 将探讨直接把生成样本的得分与真实样本的得分相比较是否有助于解决这一问题。

## 在二维高斯上验证理论

为了定量检验理论预测，我们先在二维高斯数据上训练一个线性生成器；此时 $p$、$q$、$\lambda(x) = \log(p(x)/q(x))$ 和 $D_{\textrm{KL}}(q \,\|\, p)$ 都可以闭式计算。

### 交替更新规则

我们将 `update_D`、`update_G` 和交替训练循环 `train_gan` 定义一次，并保存到 `d2l` 中以供本章复用。首先，`update_D` 执行一步判别器更新，最大化 :eqref:`eq_gan_V`（即最小化二元交叉熵，真实样本标签为 $1$，经分离梯度处理的生成样本标签为 $0$）。将损失总和除以批大小即得 $-V(D)$ 的估计；当 $D = 0$ 时它等于 $2\log 2 \approx 1.386$。

```{.python .input #gan-the-update-rules-1}
%%tab pytorch
#@save
def update_D(X, Z, net_D, net_G, trainer_D):
    """Update the critic; return its log loss summed over both batches
    (per sample, the sum of two means: 2 log 2 at equilibrium)."""
    trainer_D.zero_grad()
    real_Y = net_D(X)
    # The generator is the fixed player here: detach its output
    fake_Y = net_D(net_G(Z).detach())
    loss_D = (F.binary_cross_entropy_with_logits(
                  real_Y, torch.ones_like(real_Y), reduction='sum') +
              F.binary_cross_entropy_with_logits(
                  fake_Y, torch.zeros_like(fake_Y), reduction='sum'))
    loss_D.backward()
    trainer_D.step()
    return loss_D
```

```{.python .input #gan-the-update-rules-1}
%%tab jax
#@save
@nnx.jit
def update_D(X, Z, net_D, net_G, optimizer_D):
    """Update the critic; return its log loss summed over both batches
    (per sample, the sum of two means: 2 log 2 at equilibrium)."""
    batch_size = X.shape[0]
    fake_X = net_G(Z)  # computed outside the loss: no gradient to net_G
    def loss_D_fn(model_D):
        real_Y = model_D(X).squeeze()
        fake_Y = model_D(fake_X).squeeze()
        return (jnp.sum(optax.sigmoid_binary_cross_entropy(
                    real_Y, jnp.ones(batch_size))) +
                jnp.sum(optax.sigmoid_binary_cross_entropy(
                    fake_Y, jnp.zeros(batch_size))))
    loss_D, grads_D = nnx.value_and_grad(loss_D_fn)(net_D)
    optimizer_D.update(net_D, grads_D)
    return loss_D
```

接下来，`update_G` 执行一步生成器更新，最小化非饱和损失 $-\mathbb{E}[\log \sigma(D(G(z)))]$，其实现为对重新计算的判别器得分 `net_D(net_G(Z))` 以目标标签 $1$ 做二元交叉熵；当 $D = 0$ 时它等于每样本 $\log 2 \approx 0.693$：

```{.python .input #gan-the-update-rules-2}
%%tab pytorch
#@save
def update_G(Z, net_D, net_G, trainer_G):
    """Update the generator on the non-saturating loss; return its sum."""
    trainer_G.zero_grad()
    # net_D changed in its half-step, so recompute the scores
    fake_Y = net_D(net_G(Z))
    loss_G = F.binary_cross_entropy_with_logits(
        fake_Y, torch.ones_like(fake_Y), reduction='sum')
    loss_G.backward()  # also fills net_D's .grad (update_D zeroes it)
    trainer_G.step()
    return loss_G
```

```{.python .input #gan-the-update-rules-2}
%%tab jax
#@save
@nnx.jit
def update_G(Z, net_D, net_G, optimizer_G):
    """Update the generator on the non-saturating loss; return its sum."""
    # Both networks are arguments, so critics with mutable state (batch
    # norm) work too; argnums=0 differentiates the generator only
    def loss_G_fn(model_G, model_D):
        fake_Y = model_D(model_G(Z)).squeeze()
        return jnp.sum(optax.sigmoid_binary_cross_entropy(
            fake_Y, jnp.ones(Z.shape[0])))
    loss_G, grads_G = nnx.value_and_grad(loss_G_fn, argnums=0)(net_G, net_D)
    optimizer_G.update(net_G, grads_G)
    return loss_G
```

`train_gan` 使用 $\beta_1 = 0.5$ 的 Adam（:cite:`Radford.Metz.Chintala.2015`）在各小批量之间交替执行 `update_D` 和 `step_G`，使动量能迅速适应不断变化的目标。它还支持可选的每轮回调 `on_epoch` 和指数移动平均 `ema`。

```{.python .input #gan-training-1}
%%tab pytorch
#@save
def train_gan(net_D, net_G, data_iter, num_epochs, latent_dim, lr_D, lr_G,
              step_G=update_G, seed=None, on_epoch=None, ema=None):
    """Alternate update_D and step_G over the minibatches with Adam
    (beta_1 = 0.5), calling ema.update(net_G) after every generator step
    and on_epoch(epoch) after each epoch if given; return each epoch's
    per-sample losses (loss_D, the sum of the critic's two batch means,
    and loss_G)."""
    if seed is not None:
        torch.manual_seed(seed)
    trainer_D = torch.optim.Adam(net_D.parameters(), lr=lr_D,
                                 betas=(0.5, 0.999))
    trainer_G = torch.optim.Adam(net_G.parameters(), lr=lr_G,
                                 betas=(0.5, 0.999))
    history = []
    for epoch in range(1, num_epochs + 1):
        loss_D, loss_G, n = 0, 0, 0  # summed on the device, read once
        for X, *_ in data_iter:  # labels, if any, are ignored
            Z = torch.randn(X.shape[0], latent_dim, device=X.device)
            loss_D += update_D(X, Z, net_D, net_G, trainer_D).detach()
            loss_G += step_G(Z, net_D, net_G, trainer_G).detach()
            if ema is not None:
                ema.update(net_G)
            n += X.shape[0]
        history.append(torch.stack([loss_D, loss_G]) / n)
        if on_epoch is not None:
            on_epoch(epoch)
    return torch.stack(history).cpu().numpy()
```

```{.python .input #gan-training-1}
%%tab jax
#@save
def train_gan(net_D, net_G, data_iter, num_epochs, latent_dim, lr_D, lr_G,
              step_G=update_G, seed=None, on_epoch=None, ema=None):
    """Alternate update_D and step_G over the minibatches with Adam
    (beta_1 = 0.5), calling ema.update(net_G) after every generator step
    and on_epoch(epoch) after each epoch if given; return each epoch's
    per-sample losses (loss_D, the sum of the critic's two batch means,
    and loss_G)."""
    key = d2l.get_key() if seed is None else jax.random.key(seed)
    optimizer_D = nnx.Optimizer(net_D, optax.adam(lr_D, b1=0.5),
                                wrt=nnx.Param)
    optimizer_G = nnx.Optimizer(net_G, optax.adam(lr_G, b1=0.5),
                                wrt=nnx.Param)
    history = []
    for epoch in range(1, num_epochs + 1):
        loss_D, loss_G, n = 0.0, 0.0, 0  # summed on the device, read once
        for X, *_ in data_iter:  # labels, if any, are ignored
            key, subkey = jax.random.split(key)
            Z = jax.random.normal(subkey, (X.shape[0], latent_dim))
            loss_D += update_D(X, Z, net_D, net_G, optimizer_D)
            loss_G += step_G(Z, net_D, net_G, optimizer_G)
            if ema is not None:
                ema.update(net_G)
            n += X.shape[0]
        history.append((loss_D / n, loss_G / n))
        if on_epoch is not None:
            on_epoch(epoch)
    return np.array(history)
```

### 密度已知的线性生成器
:label:`subsec_gan_training`

我们从 $x = z A + b$（$z \sim \mathcal{N}(0, I_2)$）生成 1,000 个训练点，于是真实数据分布就是倾斜的椭偏高斯分布 $p = \mathcal{N}(b, A^\top A)$。

```{.python .input #gan-data-and-models-1}
%%tab pytorch
torch.manual_seed(0)
Z = torch.normal(0.0, 1.0, (1000, 2))
A = torch.tensor([[1.0, 2.0], [-0.1, 0.5]])
b = torch.tensor([1.0, 2.0])
data = Z @ A + b
print(f'covariance of the data distribution:\n{A.T @ A}')
```

```{.python .input #gan-data-and-models-1}
%%tab jax
Z = jax.random.normal(jax.random.key(0), (1000, 2))
A = jnp.array([[1.0, 2.0], [-0.1, 0.5]])
b = jnp.array([1.0, 2.0])
data = Z @ A + b
print(f'covariance of the data distribution:\n{A.T @ A}')
```

生成器是单个线性层 $G(z) = z A_q + \mu_q$，它诱导高斯分布 $q = \mathcal{N}(\mu_q, A_q^\top A_q)$。由于协方差不同的两个高斯分布之间的对数密度比是二次型，判别器使用一个含两个隐藏层、每层 16 个 leaky ReLU 单元（负斜率 $0.2$）的 3 层 MLP（习题 :exref:`ex_gan-dead-critic` 考察改用饱和的 $\tanh$ 激活时会发生什么）。

```{.python .input #gan-data-and-models-2}
%%tab pytorch
def make_nets(seed=7):
    """The linear generator and the critic, all weights and offsets drawn
    from N(0, 0.02^2) by a generator seeded with seed."""
    gen = torch.Generator().manual_seed(seed)
    net_G = nn.Sequential(nn.Linear(2, 2))
    net_D = nn.Sequential(nn.Linear(2, 16), nn.LeakyReLU(0.2),
                          nn.Linear(16, 16), nn.LeakyReLU(0.2),
                          nn.Linear(16, 1))
    for w in [*net_G.parameters(), *net_D.parameters()]:
        nn.init.normal_(w, 0, 0.02, generator=gen)
    return net_G, net_D
```

```{.python .input #gan-data-and-models-2}
%%tab jax
def make_nets(seed=7):
    """The linear generator and the critic, all weights and offsets drawn
    from N(0, 0.02^2) with keys from seed."""
    normal = nnx.initializers.normal(0.02)
    dense = lambda m, n, rngs: nnx.Linear(m, n, kernel_init=normal,
                                          bias_init=normal, rngs=rngs)
    leaky = lambda x: nnx.leaky_relu(x, 0.2)
    rngs_G, rngs_D = nnx.Rngs(seed), nnx.Rngs(seed + 1)
    net_G = nnx.Sequential(dense(2, 2, rngs_G))
    net_D = nnx.Sequential(dense(2, 16, rngs_D), leaky,
                           dense(16, 16, rngs_D), leaky,
                           dense(16, 1, rngs_D))
    return net_G, net_D
```

我们以批大小 8 训练 20 轮，设置 `lr_D=0.05` 和 `lr_G=0.005`，使判别器随生成器的移动跟踪其最优响应。

```{.python .input #gan-training-2}
%%tab pytorch
data_iter = d2l.load_array((data,), batch_size=8)
net_G, net_D = make_nets()
history = train_gan(net_D, net_G, data_iter, num_epochs=20, latent_dim=2,
                    lr_D=0.05, lr_G=0.005, seed=1)
with torch.no_grad():
    fake = net_G(torch.normal(0, 1, (200, 2)))
```

```{.python .input #gan-training-2}
%%tab jax
data_iter = d2l.ArrayLoader((data,), batch_size=8, shuffle=True,
                            key=jax.random.key(6))
net_G, net_D = make_nets()
history = train_gan(net_D, net_G, data_iter, num_epochs=20, latent_dim=2,
                    lr_D=0.05, lr_G=0.005, seed=1)
fake = net_G(jax.random.normal(jax.random.key(4), (200, 2)))
```

我们现在把 `history` 中每轮的评论家和生成器损失与其理论均衡值（$2\log 2$ 和 $\log 2$）画在一起，并附上真实样本（`data`）与生成样本（`fake`）的散点图：

```{.python .input #gan-training-3}
%%tab pytorch, jax
fig, axes = d2l.plt.subplots(1, 2, figsize=(9, 3.2))
epochs = list(range(1, len(history) + 1))
d2l.plot(epochs, [history[:, 0], history[:, 1], [2 * math.log(2)] * len(epochs),
                  [math.log(2)] * len(epochs)],
         'epoch', 'loss',
         legend=['critic', 'generator', '2 log 2', 'log 2'],
         fmts=('C0-', 'C1--', 'C0:', 'C1:'), axes=axes[0])
d2l.plot([data[:100, 0], fake[:100, 0]], [data[:100, 1], fake[:100, 1]],
         legend=['real', 'generated'], fmts=('C0.', 'C1.'), axes=axes[1])
fig.tight_layout()
```

在 10 轮之内，判别器损失升到均衡值 $2\log 2$，生成器损失稳定在 $\log 2$，生成的点云与目标椭圆吻合。

### 用奈特量化拟合程度
:label:`subsec_gan_fit`

由于 $G(z) = z A_q + \mu_q$ 定义了一个 $\Sigma_q = A_q^\top A_q$ 的高斯分布 $q = \mathcal{N}(\mu_q, \Sigma_q)$，我们可以在 $d_x$ 维计算精确的 KL 散度 $D_{\textrm{KL}}(q \,\|\, p)$ :cite:`Kullback.1959`：

$$
\begin{aligned}
&D_{\textrm{KL}}\big(\mathcal{N}(\mu_0, \Sigma_0) \,\|\, \mathcal{N}(\mu_1, \Sigma_1)\big) \\
&\qquad = \tfrac12 \Big[ \operatorname{tr}(\Sigma_1^{-1} \Sigma_0)
+ (\mu_1 - \mu_0)^\top \Sigma_1^{-1} (\mu_1 - \mu_0) \\
&\qquad\qquad - d_x + \log \tfrac{\det \Sigma_1}{\det \Sigma_0} \Big].
\end{aligned}
$$
:eqlabel:`eq_gan_mvn_kl`

```{.python .input #gan-quantifying-the-fit}
%%tab pytorch
def generator_gaussian(net_G):
    A_qT, b_q = net_G[0].weight.detach(), net_G[0].bias.detach()
    return b_q, A_qT @ A_qT.T  # nn.Linear stores A_q.T

def kl_gaussians(mu0, S0, mu1, S1):
    diff = mu1 - mu0
    return 0.5 * (torch.trace(torch.linalg.solve(S1, S0))
                  + diff @ torch.linalg.solve(S1, diff) - len(mu0)
                  + torch.logdet(S1) - torch.logdet(S0))

mu_p, Sigma_p = b, A.T @ A
for name, net in [('at initialization', make_nets()[0]),
                  ('after training   ', net_G)]:
    mu_q, Sigma_q = generator_gaussian(net)
    print(f'KL(q || p) {name}: '
          f'{kl_gaussians(mu_q, Sigma_q, mu_p, Sigma_p):.3f} nats')
```

```{.python .input #gan-quantifying-the-fit}
%%tab jax
def generator_gaussian(net_G):
    A_q, b_q = net_G.layers[0].kernel[...], net_G.layers[0].bias[...]
    return b_q, A_q.T @ A_q

def kl_gaussians(mu0, S0, mu1, S1):
    diff = mu1 - mu0
    return 0.5 * (jnp.trace(jnp.linalg.solve(S1, S0))
                  + diff @ jnp.linalg.solve(S1, diff) - len(mu0)
                  + jnp.linalg.slogdet(S1)[1] - jnp.linalg.slogdet(S0)[1])

mu_p, Sigma_p = b, A.T @ A
for name, net in [('at initialization', make_nets()[0]),
                  ('after training   ', net_G)]:
    mu_q, Sigma_q = generator_gaussian(net)
    print(f'KL(q || p) {name}: '
          f'{kl_gaussians(mu_q, Sigma_q, mu_p, Sigma_p):.3f} nats')
```

自始至终没有计算过 $q$ 的密度，对抗训练却把 $D_{\textrm{KL}}(q \,\|\, p)$ 从初始化时的约 $8$ 奈特（由初始 $\mathcal{N}(0, 0.02^2)$ 权重的低熵主导）降到百分之几奈特。

### 验证学到的对数密度比
:label:`subsec_gan_verify_critic`

为检验训练出的判别器能否准确恢复 $\lambda(x) = \log(p(x)/q(x))$（:eqref:`eq_gan_dstar`），我们固定一个生成器 $q$（$A_q = [[1, 2], [-0.5, 0.5]]$，$\mu_q = (1.5, 1.5)$，$D_{\textrm{KL}}(q \,\|\, p) \approx 3.4$ 奈特），并针对这个冻结的 $q$ 训练一个全新的判别器 2,000 步。

```{.python .input #gan-verifying-the-optimal-critic-1}
%%tab pytorch
net_G_q, net_D_q = make_nets()  # a fresh critic
with torch.no_grad():  # the hand-set generator; nn.Linear stores A_q.T
    net_G_q[0].weight.copy_(torch.tensor([[1.0, -0.5], [2.0, 0.5]]))
    net_G_q[0].bias.copy_(torch.tensor([1.5, 1.5]))
trainer_D = torch.optim.Adam(net_D_q.parameters(), lr=0.01)
torch.manual_seed(2)
for _ in range(2000):  # critic-only steps against the frozen generator
    X = data[torch.randint(0, len(data), (256,))]
    Zb = torch.normal(0, 1, (256, 2))
    update_D(X, Zb, net_D_q, net_G_q, trainer_D)
```

```{.python .input #gan-verifying-the-optimal-critic-1}
%%tab jax
net_G_q, net_D_q = make_nets()  # a fresh critic
net_G_q.layers[0].kernel[...] = jnp.array([[1.0, 2.0], [-0.5, 0.5]])  # A_q
net_G_q.layers[0].bias[...] = jnp.array([1.5, 1.5])  # b_q
optimizer_D = nnx.Optimizer(net_D_q, optax.adam(0.01), wrt=nnx.Param)
key = jax.random.key(2)
for _ in range(2000):  # critic-only steps against the frozen generator
    key, k1, k2 = jax.random.split(key, 3)
    X = data[jax.random.randint(k1, (256,), 0, len(data))]
    Zb = jax.random.normal(k2, (256, 2))
    update_D(X, Zb, net_D_q, net_G_q, optimizer_D)
```

我们在 200 个真实点和 200 个生成点上同时评估判别器 logit $D(x)$ 和精确的对数密度比 $\lambda(x)$，报告二者的相关系数和可解释方差 $R^2$。

```{.python .input #gan-verifying-the-optimal-critic-2}
%%tab pytorch
def gaussian_logpdf(x, mu, Sigma):
    diff = x - mu
    sol = torch.linalg.solve(Sigma, diff.T).T
    return -0.5 * ((diff * sol).sum(1)
                   + torch.logdet(2 * torch.pi * Sigma))

mu_q, Sigma_q = generator_gaussian(net_G_q)
with torch.no_grad():
    xs = torch.cat([data[:200], net_G_q(torch.normal(0, 1, (200, 2)))])
    lam = (gaussian_logpdf(xs, b, A.T @ A)
           - gaussian_logpdf(xs, mu_q, Sigma_q))
    D_out = net_D_q(xs).squeeze()
r2 = 1 - ((D_out - lam) ** 2).mean() / ((lam - lam.mean()) ** 2).mean()
print(f'correlation {torch.corrcoef(torch.stack([lam, D_out]))[0, 1]:.3f}, '
      f'R^2 {r2:.3f}')
```

```{.python .input #gan-verifying-the-optimal-critic-2}
%%tab jax
def gaussian_logpdf(x, mu, Sigma):
    diff = x - mu
    sol = jnp.linalg.solve(Sigma, diff.T).T
    return -0.5 * ((diff * sol).sum(1)
                   + jnp.linalg.slogdet(2 * jnp.pi * Sigma)[1])

mu_q, Sigma_q = generator_gaussian(net_G_q)
key, subkey = jax.random.split(key)
xs = jnp.concatenate([data[:200],
                      net_G_q(jax.random.normal(subkey, (200, 2)))])
lam = (gaussian_logpdf(xs, b, A.T @ A)
       - gaussian_logpdf(xs, mu_q, Sigma_q))
D_out = net_D_q(xs).squeeze()
r2 = 1 - ((D_out - lam) ** 2).mean() / ((lam - lam.mean()) ** 2).mean()
print(f'correlation {jnp.corrcoef(jnp.stack([lam, D_out]))[0, 1]:.3f}, '
      f'R^2 {r2:.3f}')
```

把评论家 logit `D_out` 与精确对数密度比 `lam` 在 200 个真实点和 200 个生成点上画成散点图，可以直观展示 $D(x)$ 与恒等直线 $D = \lambda$ 的贴合程度：

```{.python .input #gan-the-learned-density-ratio-1}
%%tab pytorch, jax
lims = [float(lam.min()), float(lam.max())]
d2l.plot([lam[:200], lam[200:], lims], [D_out[:200], D_out[200:], lims],
         r'analytic $\lambda = \log(p/q)$', 'critic output $D$',
         legend=['at real samples', 'at generated samples', r'$D = \lambda$'],
         fmts=('C0.', 'C1.', 'k--'), figsize=(4.2, 3.4))
```

学到的 logit 紧密跟踪真实的对数密度比（$\text{correlation} \approx 0.98$，$R^2 > 0.90$）。偏差只出现在 $\lambda$ 的极端负值处（$p(x) \approx 0$ 的生成样本）：分段线性的 leaky-ReLU 网络在尾部按线性而非二次外推；又因 $\tfrac{d}{dD}[-\log \sigma(-D)] = \sigma(D) \ll 1$（当 $D \ll 0$ 时），一旦判别器已经自信，对数损失几乎不再提供使其进一步变陡的梯度。

### 饱和与非饱和生成器损失
:label:`subsec_gan_saturation`

为了比较生成器远离数据时饱和与非饱和权重（:eqref:`eq_gan_weights`）的差异，我们把初始生成器的偏置平移 $(-6, 6)$（距数据均值约 $8$ 个单位，$D_{\textrm{KL}}(q \,\|\, p) \approx 345$ 奈特），并将 `update_G` 与直接最小化 $\mathbb{E}_z[\log \sigma(-D(G(z)))]$ 的 `update_G_saturating` 进行对比。

```{.python .input #gan-saturating-and-non-saturating-losses-compared-2}
%%tab pytorch
def update_G_saturating(Z, net_D, net_G, trainer_G):
    trainer_G.zero_grad()
    fake_Y = net_D(net_G(Z))
    # log sigma(-D) is minus the cross-entropy under the label zero
    loss_G = -F.binary_cross_entropy_with_logits(
        fake_Y, torch.zeros_like(fake_Y), reduction='sum')
    loss_G.backward()
    trainer_G.step()
    return loss_G
```

```{.python .input #gan-saturating-and-non-saturating-losses-compared-2}
%%tab jax
@nnx.jit
def update_G_saturating(Z, net_D, net_G, optimizer_G):
    def loss_G_fn(model_G, model_D):
        fake_Y = model_D(model_G(Z)).squeeze()
        # log sigma(-D) is minus the cross-entropy under the label zero
        return -jnp.sum(optax.sigmoid_binary_cross_entropy(
            fake_Y, jnp.zeros(Z.shape[0])))
    loss_G, grads_G = nnx.value_and_grad(loss_G_fn, argnums=0)(net_G, net_D)
    optimizer_G.update(net_G, grads_G)
    return loss_G
```

我们对每个生成器目标在完全相同的初始化和小批量下运行三个随机种子（`lr_G=0.01`、`lr_D=0.05`）。

```{.python .input #gan-saturating-versus-non-saturating-training-1}
%%tab pytorch
def far_start():
    """make_nets with the generator's offset moved by (-6, 6)."""
    net_G, net_D = make_nets()
    with torch.no_grad():
        net_G[0].bias += torch.tensor([-6.0, 6.0])
    return net_G, net_D

mu_q, Sigma_q = generator_gaussian(far_start()[0])
print(f'start of every run: KL(q || p) = '
      f'{kl_gaussians(mu_q, Sigma_q, mu_p, Sigma_p):.2f} nats')
torch.manual_seed(3)
Z_show = torch.randn(200, 2)  # one latent sample for every snapshot
runs = {}  # name: (losses, snapshots) of the first run, for the plot
for name, step in [('non-saturating', update_G),
                   ('saturating', update_G_saturating)]:
    kls = []
    for seed in (1, 2, 3):  # both arms see the same minibatches and draws
        net_G_ab, net_D_ab = far_start()
        snaps = {}  # epoch: generated samples
        hist = train_gan(net_D_ab, net_G_ab, data_iter, num_epochs=20,
                         latent_dim=2, lr_D=0.05, lr_G=0.01, step_G=step,
                         seed=seed, on_epoch=lambda epoch: snaps.update(
                             {epoch: net_G_ab(Z_show).detach()}))
        runs.setdefault(name, (hist, snaps))
        mu_q, Sigma_q = generator_gaussian(net_G_ab)
        kls.append(f'{kl_gaussians(mu_q, Sigma_q, mu_p, Sigma_p):.2f}')
    print(f'{name}: final KL(q || p) = {", ".join(kls)} nats')
```

```{.python .input #gan-saturating-versus-non-saturating-training-1}
%%tab jax
def far_start():
    """make_nets with the generator's offset moved by (-6, 6)."""
    net_G, net_D = make_nets()
    net_G.layers[0].bias[...] += jnp.array([-6.0, 6.0])
    return net_G, net_D

mu_q, Sigma_q = generator_gaussian(far_start()[0])
print(f'start of every run: KL(q || p) = '
      f'{kl_gaussians(mu_q, Sigma_q, mu_p, Sigma_p):.2f} nats')
Z_show = jax.random.normal(jax.random.key(5), (200, 2))  # for every snapshot
runs = {}  # name: (losses, snapshots) of the first run, for the plot
for name, step in [('non-saturating', update_G),
                   ('saturating', update_G_saturating)]:
    kls = []
    for seed in (1, 2, 3):  # both arms see the same minibatches and draws
        net_G_ab, net_D_ab = far_start()
        data_iter_ab = d2l.ArrayLoader((data,), batch_size=8, shuffle=True,
                                       key=jax.random.key(seed - 1))
        snaps = {}  # epoch: generated samples
        hist = train_gan(net_D_ab, net_G_ab, data_iter_ab, num_epochs=20,
                         latent_dim=2, lr_D=0.05, lr_G=0.01, step_G=step,
                         seed=seed, on_epoch=lambda epoch: snaps.update(
                             {epoch: net_G_ab(Z_show)}))
        runs.setdefault(name, (hist, snaps))
        mu_q, Sigma_q = generator_gaussian(net_G_ab)
        kls.append(f'{kl_gaussians(mu_q, Sigma_q, mu_p, Sigma_p):.2f}')
    print(f'{name}: final KL(q || p) = {", ".join(kls)} nats')
```

为了看清两种最终 KL 散度为何相差如此悬殊，我们把每个目标在第 5 轮和第 20 轮的生成点云 `snaps` 连同其评论家损失轨迹一起画出来：

```{.python .input #gan-saturating-and-non-saturating-losses-compared-1}
%%tab pytorch, jax
fig, axes = d2l.plt.subplots(1, 3, figsize=(10.5, 3.2))
for ax, (name, (hist, snaps)) in zip(axes[:2], runs.items()):
    d2l.plot([data[:150, 0], snaps[5][:, 0], snaps[20][:, 0]],
             [data[:150, 1], snaps[5][:, 1], snaps[20][:, 1]],
             legend=['real', 'epoch 5', 'epoch 20'],
             fmts=('C0.', 'C1+', 'C1.'), axes=ax)
    ax.set_title(name)
epochs = list(range(1, 21))
d2l.plot(epochs, [runs['non-saturating'][0][:, 0],
                  runs['saturating'][0][:, 0], [2 * math.log(2)] * 20],
         'epoch', 'critic loss', legend=['non-saturating', 'saturating',
                                         '2 log 2'],
         fmts=('-', '--', 'k:'), axes=axes[2])
fig.tight_layout()
```

在前两轮中，两个判别器都能轻松地把远处的生成点与数据分开，使判别器损失接近零且 $D(x') \ll 0$。由于 $w_{\textrm{sat}}(x') = \sigma(D(x')) \approx 0$，饱和生成器完全停滞（20 轮后仍距数据 $335\text{--}340$ 奈特）。相比之下，非饱和权重 $w_{\textrm{ns}}(x') = \sigma(-D(x')) \approx 1$ 保留了判别器的空间梯度 $\nabla_\theta D(G(z))$，在 20 轮内把生成器拉到数据分布上（$D_{\textrm{KL}}(q \,\|\, p)$ 降至百分之几奈特）。注意 $w_{\textrm{ns}}$ 只是对 $\nabla_\theta D$ 的重新缩放；它依赖 leaky-ReLU 判别器在 $x'$ 处具有非零的空间斜率。

## 在 Fashion-MNIST 上训练 MLP GAN
:label:`subsec_gan_fashion_mnist`

在图像上，$p(x)$ 和 $q(x)$ 都没有已知的闭式形式，因此我们必须监控样本质量和训练损失。作为第一个图像实验，我们在 Fashion-MNIST（:numref:`sec_fashion_mnist`）的 60,000 张 $28 \times 28$ 灰度图像（缩放到 $[-1, 1]$）上训练两个 leaky-ReLU MLP。生成器把 100 维潜向量经 256 和 512 单元的隐藏层映射到 784 个像素，输出激活为 $\tanh$；判别器把 784 个像素经 512 和 256 单元映射到单个 logit。我们保存辅助函数 `make_mlp`，供后续章节构建简单 MLP 时使用。

```{.python .input #gan-garments-from-noise-5}
%%tab pytorch
#@save
def make_mlp(sizes, act):
    """Linear layers of the given widths with the activation module act
    between them; weights uniform in +-1/sqrt(fan_in), zero biases."""
    layers = []
    for d_in, d_out in zip(sizes[:-1], sizes[1:]):
        linear = nn.Linear(d_in, d_out)  # weights uniform by default
        nn.init.zeros_(linear.bias)
        layers += [linear, act]
    return nn.Sequential(*layers[:-1])
```

```{.python .input #gan-garments-from-noise-5}
%%tab jax
#@save
def make_mlp(sizes, act, *, rngs):
    """Linear layers of the given widths with the activation function act
    between them; weights uniform in +-1/sqrt(fan_in), zero biases."""
    init = nnx.initializers.variance_scaling(1 / 3, 'fan_in', 'uniform')
    layers = []
    for d_in, d_out in zip(sizes[:-1], sizes[1:]):
        layers += [nnx.Linear(d_in, d_out, kernel_init=init, rngs=rngs), act]
    return nnx.Sequential(*layers[:-1])
```

利用 `make_mlp`，我们把 60,000 张 Fashion-MNIST 训练图像重新缩放为
$[-1, 1]$ 中的 $784$ 维向量，构建小批量加载器 `image_iter`，
并实例化生成器 `net_G_img`（以 `tanh` 结尾）
和判别器 `net_D_img`：

```{.python .input #gan-garments-from-noise-1}
%%tab pytorch
torch.manual_seed(0)
fmnist = d2l.FashionMNIST()
# All 60,000 training images as rows of 784 pixels in [-1, 1]
images = fmnist.train.data.reshape(-1, 784).float() / 127.5 - 1
image_iter = d2l.load_array((images,), batch_size=64)
leaky = nn.LeakyReLU(0.2)
net_G_img = nn.Sequential(make_mlp([100, 256, 512, 784], leaky), nn.Tanh())
net_D_img = make_mlp([784, 512, 256, 1], leaky)
```

```{.python .input #gan-garments-from-noise-1}
%%tab jax
fmnist = d2l.FashionMNIST()
# All 60,000 training images as rows of 784 pixels in [-1, 1]
images = fmnist.train[0].reshape(-1, 784).astype(np.float32) / 127.5 - 1
image_iter = d2l.ArrayLoader((images,), batch_size=64, shuffle=True,
                             key=jax.random.key(3))
rngs = nnx.Rngs(0)
leaky = lambda x: nnx.leaky_relu(x, 0.2)
net_G_img = nnx.Sequential(make_mlp([100, 256, 512, 784], leaky, rngs=rngs),
                           jnp.tanh)
net_D_img = make_mlp([784, 512, 256, 1], leaky, rngs=rngs)
```

我们以学习率 $2 \times 10^{-4}$、批大小 64 训练两个网络 20 轮（$\sim 18{,}750$ 步）。

```{.python .input #gan-garments-from-noise-2}
%%tab pytorch, jax
history_img = train_gan(net_D_img, net_G_img, image_iter, num_epochs=20,
                        latent_dim=100, lr_D=2e-4, lr_G=2e-4, seed=1)
print(f'last epoch: critic loss {history_img[-1, 0]:.2f}, '
      f'generator loss {history_img[-1, 1]:.2f}')
```

训练结束后，我们从 $\mathcal{N}(0, I_{100})$ 抽取 30 个潜向量，送
入 `net_G_img`，把输出重塑为 $28 \times 28$ 图像，以
检查生成的服装：

```{.python .input #gan-garments-from-noise-3}
%%tab pytorch
with torch.no_grad():
    fake_img = net_G_img(torch.randn(30, 100))
d2l.show_images(fake_img.reshape(30, 28, 28), 2, 15, scale=0.9, cmap='gray');
```

```{.python .input #gan-garments-from-noise-3}
%%tab jax
fake_img = net_G_img(jax.random.normal(jax.random.key(2), (30, 100)))
d2l.show_images(fake_img.reshape(30, 28, 28), 2, 15, scale=0.9, cmap='gray');
```

我们再把 `history_img` 中每轮的评论家和生成器损失与参考水平
$2\log 2$ 和 $\log 2$ 画在一起：

```{.python .input #gan-garments-from-noise-4}
%%tab pytorch, jax
epochs = list(range(1, len(history_img) + 1))
fig, axes = d2l.plt.subplots(1, 2, figsize=(9, 3), sharex=True)
for ax, loss, ref, name, ref_name, fmt in zip(
        axes, history_img.T, (2 * math.log(2), math.log(2)),
        ('critic', 'generator'), ('2 log 2', 'log 2'), ('C0-', 'C1--')):
    d2l.plot(epochs, [loss, [ref] * len(epochs)], 'epoch', f'{name} loss',
             legend=[name, ref_name], fmts=(fmt, 'k:'), axes=ax)
fig.tight_layout()
```

生成的图像能捕捉到可辨识的服装轮廓（衬衫、裤子、鞋子、包），但因 MLP 缺乏卷积的空间归纳偏置而带有颗粒状像素噪声。注意，即使在 20 轮之后，判别器损失（$\sim 1.05$）仍低于其均衡值 $2\log 2 \approx 1.39$，生成器损失（$\sim 1.4$）仍高于 $\log 2 \approx 0.69$。与二维高斯情形不同，仅凭图像上的损失曲线既无法区分生成不完美与判别器过拟合（习题 :exref:`ex_gan-finite-sample-critic`），也无法揭示所有服装类别是否被同等覆盖（习题 :exref:`ex_gan-class-coverage`）。

## 小结

生成对抗网络通过将隐式生成器 $x' = G(z)$ 与一个区分真实数据 $x \sim p$ 和生成样本 $x' \sim q$ 的判别器（或评论家）$D$ 配对，在无显式似然的情况下训练前者。在二元对数损失下，最优判别器 logit 恢复对数密度比 $D^\star(x) = \lambda(x) = \log(p(x)/q(x))$，最优价值函数化为 $\max_D V(D) = 2\,\mathrm{JS}(p, q) - 2\log 2$，其中 $\mathrm{JS}(p, q) = I(x; y) \in [0, \log 2]$ 是来自 $m = (p + q)/2$ 的样本与其来源标签之间的互信息。当生成样本被自信拒绝（$D(x') \ll 0$）时，字面极小极大表述的生成器权重 $w_{\textrm{sat}}(x') = \sigma(D(x'))$ 指数级消失，而非饱和生成器损失 $-\mathbb{E}[\log \sigma(D(G(z)))]$ 保持接近 1 的权重 $w_{\textrm{ns}}(x') = \sigma(-D(x')) \approx 1$。面对最优判别器，非饱和损失下降的是 $2\,D_{\textrm{KL}}(m \,\|\, p)$：它对支撑集之外的样本施以重罚，而对被丢掉的模式只给予有界的惩罚。

## 练习

1. **超额损失与加性常数。** 令 $\eta = p / (p + q)$，并令 $D_{\textrm{b}}(a \,\|\, u)$ 为参数为 $a$ 与 $u$ 的伯努利分布之间的 KL 散度。
    1. 证明每个评论家都满足 $V(D^\star) - V(D) = 2\, \mathbb{E}_{m}\big[D_{\textrm{b}}(\eta \,\|\, \sigma(D))\big]$，从而 $D^\star$ 是 :eqref:`eq_gan_V` 在 $m$-零测集意义下的唯一最大化者。
    1. 证明对每个常数 $b \neq 0$ 都有 $V(D^\star + b) < V(D^\star)$。
    1. 展开到 $b$ 的二阶，证明

       $$V(D^\star + b) - V(D^\star) = -\frac{b^2}{2} \int \frac{p q}{p + q}\, dx + O(b^3),$$

       其系数在 $[0, \tfrac12]$ 中。当 $p$ 与 $q$ 几乎不相交时，有限样本能把 $D$ 的加性常数约束得多紧？
   :exlabel:`ex_gan-log-loss-game-identifies`

1. **零测度的支撑集。**
    1. 具有一维潜变量 $z \in \mathbb{R}$ 的生成器 $G(z) = z v + \mu_q$ 将其样本置于 $\mathbb{R}^2$ 中的一条直线上。证明：对每个 $v$ 和 $\mu_q$，相对于二维高斯数据分布 $p = \mathcal{N}(\mu_p, A^\top A)$ 都有 $\mathrm{JS}(p, q) = \log 2$。
    1. 证明：对 1,000 个训练点的经验分布 $\hat p$ 和每个连续密度 $q$（包括 $q = p$），都有 $\mathrm{JS}(\hat p, q) = \log 2$。
    1. 对于 $\kappa$-Lipschitz 评论家 $D$，利用 Kantorovich–Rubinstein 对偶（:numref:`sec_mdl-optimal-transport`）证明：把 :eqref:`eq_gan_V` 中的 $p$ 换成 $\hat p$ 时，$V(D)$ 的变化至多为 $\kappa\, W_1(\hat p, p)$。为什么限制 Lipschitz 常数会使在经验样本上的训练有信息量？
   :exlabel:`ex_gan-measure-zero-supports`

1. [code] **饱和的评论家激活。** ● 将 `make_nets` 中的 leaky-ReLU 激活替换为 $\tanh$ 单元，隐藏层宽度为 5 和 3。
    1. 以五个随机种子重跑 :numref:`subsec_gan_saturation` 的非饱和分支，并记录最终的 $D_{\textrm{KL}}(q \,\|\, p)$ 和评论家损失。
    1. 对一次停滞的运行，检查真实样本和生成样本处的隐藏激活以及 $\|\nabla_x D(x)\|$。为什么评论家隐藏单元的饱和会阻碍非饱和生成器损失的恢复？
    1. 收敛的生成器（$q = p$）与常数评论家（$D(x) = 0$）给出的评论家损失都是 $2\log 2$。本节中哪个诊断量能区分这两种情形？
   :exlabel:`ex_gan-dead-critic`

1. [code] **Fashion-MNIST 生成器的类别覆盖。** ●
    1. 在 Fashion-MNIST 上训练 LeNet（:numref:`sec_lenet`），对来自 `net_G_img` 的 1,000 个样本进行分类，并把预测的类别直方图与均匀的数据分布比较。
    1. 对训练 5 轮和 40 轮的生成器重复上述实验。更长的训练会使类别分布更均匀吗？
    1. 当某些生成图像模糊或含混时，强制分为 10 类会如何使直方图产生偏倚？将你的发现与模式丢失（:numref:`subsec_gan_mode_dropping`）联系起来。
   :exlabel:`ex_gan-class-coverage`

1. **生成器权重及其散度。** ●● 具有固定评论家 $D$ 的生成器损失 $\mathbb{E}_z[g(D(G(z)))]$ 的梯度为 $-\mathbb{E}_z[w(D)\, \nabla_\theta D(G(z))]$，其中 $w = -g'$。假设 $D$ 被固定在当前生成器 $q_{\theta_0}$ 的最优对数密度比 $\lambda = \log(p / q_{\theta_0})$，并记 $\rho = e^D = p / q_{\theta_0}$。
    1. 利用 $\int \nabla_\theta q_\theta = 0$，证明不加权的损失 $\mathbb{E}_z[-D(G(z))]$（$w = 1$）在 $\theta = \theta_0$ 处的梯度为 $\nabla_\theta D_{\textrm{KL}}(q_\theta \,\|\, p)$。
    1. 对于 $f$-散度 $D_f(p \,\|\, q_\theta) = \mathbb{E}_{q_\theta}[f(p/q_\theta)]$（:numref:`sec_mdl-f-divergences`），证明 $\nabla_\theta D_f\big|_{\theta_0} = -\mathbb{E}_z\big[\rho^2 f''(\rho)\, \nabla_\theta D(G(z))\big]$，从而权重函数 $w$ 对应于满足 $\rho^2 f''(\rho) = w(\log \rho)$ 的 $f$-散度。
    1. 指出对应于 $w_{\textrm{sat}}$、$w = 1$、$w(t) = e^t$ :cite:`Goodfellow.2016` 和 $w_{\textrm{ns}}$ 的散度（:citet:`Arjovsky.Bottou.2017` 的定理 2.5）。
    1. 用 :eqref:`eq_gan_ns_divergence` 计算 $p$ 有 $K$ 个相等的不相交模式而 $q$ 只覆盖其中一个时 $2\,D_{\textrm{KL}}(m \,\|\, p)$ 的值，并将其随 $K$ 的增长与 $D_{\textrm{KL}}(q \,\|\, p) = \log K$ 比较。

   *改编自 Stefano Ermon 和 Aditya Grover 的 [CS236: Deep Generative Models](https://cs236.stanford.edu)。*
   :exlabel:`ex_gan-generator-weight-divergences`

1. [extended] **有限样本与评论家容量。** ●● 当样本量超过评论家参数量的 $\tilde O(1/\epsilon^2)$ 倍时，经验评论家值以 $\epsilon$ 的精度集中在其总体值附近 :cite:`Arora.Ge.Liang.ea.2017`。将生成器固定为真实数据分布（$G(z) = z A + \mu_p$，故 $q = p$）。
    1. 在来自 $p$ 的 $n \in \{100, 1000, 10000\}$ 个固定训练点上训练宽度为 4、16、128、1,024 的 2 隐藏层评论家（Adam，$10^{-3}$，批大小 256，4,000 步）。画出训练损失与在新样本上测得的总体损失之间的泛化差距随参数数量的变化。
    1. :numref:`subsec_gan_fashion_mnist` 中的 Fashion-MNIST 评论家有 $\sim 530{,}000$ 个参数，在 60,000 张图像上训练。设计并运行一个使用 Fashion-MNIST 测试集的实验，检验其低于 $2\log 2$ 的损失反映的是对训练集的记忆，还是 $p$ 与 $q$ 之间的真实差异。
   :exlabel:`ex_gan-finite-sample-critic`

[Discussions](https://d2l.discourse.group/t/36808)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §16.1]{.kicker}

生成对抗网络：双人极小极大博弈<br>**隐式生成器 · 二元对数损失评论家 · 最优对数密度比 · Jensen–Shannon 饱和 · 非饱和损失与模式丢失**
:::
:::

::: {.slide title="隐式生成器与似然为何误导"}
[动机]{.kicker}

最大似然估计需要在每个训练观测处计算 $\log q_\theta(x)$，而**隐式生成器**直接通过采样程序 $x' = G_\theta(z)$（$z \sim \mathcal{N}(0, I_{d_z})$）定义分布：

::: {.cols .vc}
::: {.col}
- **奇异支撑（$d_z \ll d_x$）：** 把 $d_z = 100$ 个高斯数映射到 $d_x = 784$ 个 Fashion-MNIST 像素，会使 $q_\theta$ 集中在一个 $100$ 维流形上，在 $\mathbb{R}^{784}$ 上没有密度（也没有可计算的 Jacobian 行列式）。
- **高似然 $\neq$ 真实样本（Theis et al., 2016）：** 混合分布 $\tilde{p}(x) = 0.01\,p_{\textrm{data}}(x) + 0.99\,p_{\textrm{noise}}(x)$ 满足 $\log \tilde{p}(x) \ge \log p_{\textrm{data}}(x) - \log 100$，与真实分布的差距至多为 **$4.6$ 奈特**，却产生 **$99\%$ 的噪声**。
:::

::: {.col .fig}
@!gan-garments-from-noise-3
:::
:::
:::

::: {.slide title="通过二元分类器做双样本比较"}
[极小极大架构]{.kicker}

正如域分类器检测训练输入与测试输入之间的协变量偏移，GAN 训练一个二元**判别器（评论家）** $D: \mathcal{X} \to \mathbb{R}$ 来区分真实数据与生成样本：

::: {.cols .vc}
::: {.col}
- **均衡混合协议：** 抽取来源标签 $y \sim \textrm{Bernoulli}(\frac{1}{2})$。若 $y = 1$，采样 $x \sim p$（真实数据）；若 $y = 0$，采样 $x' = G(z) \sim q$（生成器）。合并的样本服从 $m(x) = \frac{1}{2}(p(x) + q(x))$。
- **真实性 logit $D(x)$：** 应用 logistic sigmoid $\sigma(t) = 1/(1 + e^{-t})$ 把无约束的评论家得分 $D(x)$ 映射为后验 $P(y = 1 \mid x)$ 的估计。
- **交替更新：** $D$ 更新其权重以分类真/假小批量；$G$ 利用经 $D$ 反向传播的梯度更新其权重。
:::

::: {.col .fig}
![](../img/mdl-gan-architecture.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="二元对数损失极小极大目标"}
[表述]{.kicker}

::: {.cols .vc}
::: {.col}
$$V(D) = \mathbb{E}_{x \sim p}\big[\log \sigma(D(x))\big] + \mathbb{E}_{x' \sim q}\big[\log \sigma(-D(x'))\big]$$

- **判别器（$\max_D V(D)$）：** 在真实数据 $x \sim p$ 上推高 $D(x) > 0$，在生成样本 $x' \sim q$ 上压低 $D(x') < 0$。
- **生成器（$\min_G \max_D V(D)$）：** 沿 $D$ 上坡移动 $x' = G(z)$，使生成样本与真实数据不可区分。
- **随机猜测基线（$D = 0$）：** 处处预测 $\sigma(0) = \frac{1}{2}$，给出 $V(0) = -2\log 2 \approx -1.386$。
:::

::: {.col .fig}
@fig:ch16-gan-bce-game
:::
:::
:::

::: {.slide title="推导最优评论家：对数密度比"}
[逐点最优性]{.kicker}

::: {.cols .vc}
::: {.col}
$$\sigma\big(D^\star(x)\big) = \frac{p(x)}{p(x) + q(x)}, \qquad D^\star(x) = \log \frac{p(x)}{q(x)} = \lambda(x)$$

- **逐点解耦：** 令 $u = \sigma(D(x)) \in (0, 1)$，最大化 $p(x)\log u + q(x)\log(1 - u)$ 得到 $\frac{p(x)}{u} = \frac{q(x)}{1 - u}$。
- **精确对数密度比：** 反解 logistic sigmoid 恢复 $D^\star(x) = \log(p(x)/q(x)) = \lambda(x)$。
- **被固定的零阈值：** $D^\star(x) > 0 \iff p(x) > q(x)$，且当且仅当 $q = p$ 时 $D^\star(x) = 0$ 处处成立。
:::

::: {.col .fig}
@fig:ch16-gan-pointwise-opt
:::
:::
:::

::: {.slide title="算例：两个高斯分布的最优评论家"}
[解析直觉]{.kicker}

::: {.cols .vc}
::: {.col}
$$D^\star(x) = -\frac{x^2}{2} + \frac{(x - \mu)^2}{2} = \mu\!\left(\frac{\mu}{2} - x\right)$$

- **等方差平移（$p = \mathcal{N}(0, 1)$，$q = \mathcal{N}(\mu, 1)$）：** 二次项 $x^2/2$ 相消，留下一个在中间点 $x = \mu/2$ 处变号的**仿射**评论家。
- **协方差不等（$\Sigma_p \neq \Sigma_q$）：** 对数密度比保留二次项 $-\frac{1}{2}x^\top(\Sigma_p^{-1} - \Sigma_q^{-1})x$，需要**非线性**神经网络（如 leaky-ReLU MLP）。
:::

::: {.col .fig}
@fig:ch16-gan-gaussian-ratio
:::
:::
:::

::: {.slide title="极小极大值与 Jensen–Shannon 散度"}
[总体目标]{.kicker}

::: {.cols .vc}
::: {.col}
$$\max_D V(D) = D_{\textrm{KL}}(p \,\|\, m) + D_{\textrm{KL}}(q \,\|\, m) - 2\log 2 = 2\,\mathrm{JS}(p, q) - 2\log 2$$

- **代入 $\sigma(D^\star) = \frac{p}{2m}$：** 利用混合分布 $m = \frac{1}{2}(p + q)$，最优价值函数化为 **Jensen–Shannon 散度** $\mathrm{JS}(p, q)$。
- **唯一全局均衡（$q = p$）：** 由于 $\mathrm{JS}(p, q) \ge 0$ 且当且仅当 $q = p$ 时取等号，最小化 $\max_D V(D)$ 在值 $-2\log 2$ 处唯一恢复 $q = p$。
:::

::: {.col .fig}
@fig:ch16-gan-js-mixture
:::
:::
:::

::: {.slide title="信息论视角与 JS 饱和"}
[不相交支撑集的隐患]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathrm{JS}(p, q) = H(m) - \frac{H(p) + H(q)}{2} = I(x; y) \in [0, \log 2]$$

- **互信息恒等式：** $\mathrm{JS}(p, q)$ 等于一次抽取 $x \sim m$ 与其二值来源标签 $y \in \{0, 1\}$ 之间的互信息 $I(x; y)$。
- **JS 为何在高维饱和：** 当 $p$ 与 $q$ 位于不相交的低维流形上时，每个样本都以确定性揭示其标签 $y$，使 $\mathrm{JS}(p, q) = \log 2 \approx 0.6931$ 奈特被冻结且斜率为零。
:::

::: {.col .fig}
@fig:ch16-gan-js-saturation
:::
:::
:::

::: {.slide title="饱和与非饱和生成器梯度"}
[梯度重缩放]{.kicker}

在实践中，生成器针对固定的评论家 $D$ 作梯度步。两种生成器损失都把每个样本 $x' = G_\theta(z)$ 沿同一空间方向 $\nabla_\theta D(G_\theta(z))$ 推动差异仅在标量权重上：

::: {.cols .vc}
::: {.col}
- **饱和极小极大损失**（$\min_\theta \mathbb{E}_z[\log \sigma(-D(x'))]$）：
  $$\nabla_\theta \mathcal{L}_{\textrm{sat}} = -\mathbb{E}_z\Big[\underbrace{\sigma(D(x'))}_{w_{\textrm{sat}}(x')}\,\nabla_\theta D(G_\theta(z))\Big]$$
  当 $D$ 拒绝 $x'$（$D(x') \ll 0$）时，$w_{\textrm{sat}}(x') \approx e^{D(x')} \to 0$。
- **非饱和损失**（$\min_\theta -\mathbb{E}_z[\log \sigma(D(x'))]$）：
  $$\nabla_\theta \mathcal{L}_{\textrm{ns}} = -\mathbb{E}_z\Big[\underbrace{\sigma(-D(x'))}_{w_{\textrm{ns}}(x')}\,\nabla_\theta D(G_\theta(z))\Big]$$
  对被拒绝的样本，$w_{\textrm{ns}}(x') \to 1$（$w_{\textrm{ns}}/w_{\textrm{sat}} = e^{-D(x')}$，即在 $D = -3$ 时权重高出 $20\times$，在 $D = -5$ 时高出 $148\times$）。
:::

::: {.col .fig}
![](../img/mdl-gan-weights.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="非饱和损失的有效散度"}
[软化反向 KL]{.kicker}

::: {.cols .vc}
::: {.col}
$$D_{\textrm{KL}}(q \,\|\, p) - 2\,\mathrm{JS}(p, q) = 2\,D_{\textrm{KL}}(m \,\|\, p)$$

- **包络定理恒等式：** 在 $D = \lambda = \log(p/q)$ 处使用 $-\log\sigma(D) = -D - \log\sigma(-D)$，非饱和生成器损失下降的是**软化反向 KL** $2\,D_{\textrm{KL}}(m \,\|\, p)$。
- **不对称惩罚：** 虚假样本（$q > 0$ 而 $p = 0$）付出**无穷大**代价（$m\log(m/0) = \infty$），而被丢掉的数据模式（$q = 0$ 而 $p > 0$）只贡献有限的被积函数 $\tfrac{p}{2}\log\tfrac{1}{2}$，所以丢掉两个模式之一只花费约 $0.26$ 奈特。
:::

::: {.col .fig}
@fig:ch16-gan-soft-rev-kl
:::
:::
:::

::: {.slide title="模式丢失：为何丢掉一半数据如此廉价"}
[失效模式分析]{.kicker}

::: {.cols .vc}
::: {.col}
- **丢掉两个相等模式之一（模式 1 上 $q = 2p$，模式 2 上 $q = 0$）：**
  - 最大似然的 $D_{\textrm{KL}}(p \,\|\, q) = \infty$ 严格禁止丢掉任何模式。
  - 非饱和 GAN 为丢掉一半数据集只付出 $2\,D_{\textrm{KL}}(m \,\|\, p) \approx 0.262$ 奈特（$\mathrm{JS} \approx 0.216$ 奈特）。
- **零局部回复梯度：** 在被覆盖的模式上，$D^\star(x) = \log(p/2p) = -\log 2$ 在 $\operatorname{supp}(q)$ 上为常数，于是 $\nabla_x D^\star(G(z)) = \mathbf{0}$ 无法提供指向缺失模式的拉力。
:::

::: {.col .fig .big}
@fig:ch16-gan-mode-drop
:::
:::
:::

::: {.slide title="实现交替的评论家与生成器步" layout="tight"}
[框架实现]{.kicker}

`update_D` 将生成样本分离梯度（detach），使梯度不流入 `net_G`；而 `update_G` 在 `net_D` 的半步之后重新计算评论家得分，并以目标标签 $1$ 最小化非饱和交叉熵：

@gan-the-update-rules-1

:::

::: {.slide title="实现交替的评论家与生成器步（续）" layout="tight"}
[Framework Implementation]{.kicker}

@gan-the-update-rules-2

:::

::: {.slide title="交替式 GAN 训练循环" only="pytorch"}
[训练基础设施]{.kicker}

`train_gan` 使用降低动量的 Adam（$\beta_1 = 0.5$，Radford et al., 2015）在各小批量之间交替执行 `update_D` 和 `step_G`，使一阶矩估计迅速适应不断变化的对手：

@-gan-training-1[1-15]
:::

::: {.slide title="交替式 GAN 训练循环（续）" only="pytorch"}
[训练基础设施]{.kicker}

每个小批量抽取新的潜变量，执行一步评论家更新和一步生成器更新，并在设备上累加损失：

@gan-training-1[16-]
:::

::: {.slide title="交替式 GAN 训练循环" only="jax"}
[训练基础设施]{.kicker}

`train_gan` 使用降低动量的 Adam（$\beta_1 = 0.5$，Radford et al., 2015）在各小批量之间交替执行 `update_D` 和 `step_G`，使一阶矩估计迅速适应不断变化的对手：

@-gan-training-1[1-14]
:::

::: {.slide title="交替式 GAN 训练循环（续）" only="jax"}
[训练基础设施]{.kicker}

每个小批量抽取新的潜变量，执行一步评论家更新和一步生成器更新，并在设备上累加损失：

@gan-training-1[15-]
:::

::: {.slide title="基准测试 1：二维倾斜高斯上的线性生成器"}
[闭式验证]{.kicker}

为了定量检验理论预测，我们从 $x = zA + b$（$z \sim \mathcal{N}(0, I_2)$）生成 $1{,}000$ 个点，故 $p = \mathcal{N}(b, A^\top A)$，并训练单个线性层 $G(z) = zA_q + \mu_q$：

::: {.cols .vc}
::: {.col}
- **精确闭式的高斯 $q$：** 由于 $G$ 是线性的，$q = \mathcal{N}(\mu_q, A_q^\top A_q)$ 在每个训练步都有精确的均值和协方差——尽管训练从不计算 $q(x)$。
- **非线性评论家的必要性：** 由于 $\Sigma_p \neq \Sigma_q$，真实的对数密度比 $\lambda(x) = \log(p(x)/q(x))$ 是 $x$ 的二次函数，需要 3 层 leaky-ReLU MLP 评论家（$2 \to 16 \to 16 \to 1$，斜率 $0.2$）。
:::

::: {.col .fig}
@gan-data-and-models-2
:::
:::
:::

::: {.slide title="在二维高斯上收敛到均衡"}
[经验验证]{.kicker}

以批大小 $8$ 训练 $20$ 轮（`lr_D = 0.05`、`lr_G = 0.005`，使评论家跟踪其最优响应），两种损失在 $10$ 轮内即达到理论均衡值：

::: {.cols .vc}
::: {.col}
- **均衡损失水平：** 评论家损失 $-V(D)$ 升至 $2\log 2 \approx 1.386$（随机猜测水平），生成器损失稳定在 $\log 2 \approx 0.693$。
- **以奈特计的精确拟合：** 计算闭式的多元高斯 KL 散度证实 $D_{\textrm{KL}}(q \,\|\, p)$ 从初始化时的 $7.5\text{--}7.9$ 奈特降到 $0.02\text{--}0.06$ 奈特：

@!gan-quantifying-the-fit
:::

::: {.col .fig}
@!gan-training-3
:::
:::
:::

::: {.slide title="训练出的评论家能恢复 log(p/q) 吗？"}
[检查密度比]{.kicker}

冻结一个被扰动的生成器 $q$（$D_{\textrm{KL}}(q \,\|\, p) \approx 3.4$ 奈特），并针对它训练一个全新的 leaky-ReLU 评论家 $2{,}000$ 步，检验 $D(x)$ 能否恢复解析的对数密度比 $\lambda(x) = \log(p(x)/q(x))$：

::: {.cols .vc}
::: {.col}
- **样本重叠处的高精度：** 在 $200$ 个真实点和 $200$ 个生成点上，$D(x)$ 跟踪 $\lambda(x)$ 的相关系数约为 $0.98$，可解释方差 $R^2 > 0.90$：

@!gan-verifying-the-optimal-critic-2

- **为何极端负尾部变平（$\lambda \ll 0$）：** 分段线性的 leaky-ReLU 网络在尾部按线性而非二次外推；而一旦 $D(x') \ll 0$，评论家的对数损失梯度 $\sigma(D(x')) \approx e^{D(x')}$ 就消失了。
:::

::: {.col .fig}
@!gan-the-learned-density-ratio-1
:::
:::
:::

::: {.slide title="从远处起点看饱和与非饱和损失"}
[受控消融]{.kicker}

将初始生成器偏移平移 $(-6, 6)$ 后，$q$ 距数据约 $8$ 个单位（$D_{\textrm{KL}}(q \,\|\, p) \approx 345$ 奈特）。在相同的小批量下各运行三个随机种子，即可分离出生成器权重的影响：

::: {.cols .vc}
::: {.col}
@!gan-saturating-versus-non-saturating-training-1

- 到第 $2$ 轮时，两个评论家都能轻松区分远处的点云（$D(x') \ll 0$，评论家损失 $\approx 0$）。
- **饱和生成器（$w_{\textrm{sat}} = \sigma(D(x')) \approx 0$）：** 完全停滞在起点附近（20 轮后仍距 $335\text{--}340$ 奈特）。
- **非饱和生成器（$w_{\textrm{ns}} = \sigma(-D(x')) \approx 1$）：** 保留 leaky-ReLU 评论家的空间斜率 $\nabla_x D(x')$，收敛到百分之几奈特之内。
:::

::: {.col .fig}
@!gan-saturating-and-non-saturating-losses-compared-1
:::
:::
:::

::: {.slide title="扩大规模：Fashion-MNIST 图像上的 MLP GAN"}
[高维合成]{.kicker}

在 $60{,}000$ 张 Fashion-MNIST 图像（$28 \times 28 = 784$ 像素，缩放到 $[-1, 1]$）上，我们训练 leaky-ReLU MLP（$G$：$100 \to 256 \to 512 \to 784$，$\tanh$ 结尾；$D$：$784 \to 512 \to 256 \to 1$）$20$ 轮（Adam $\text{lr} = 2 \times 10^{-4}, \beta_1 = 0.5$，批大小 $64$）：

::: {.cols .vc}
::: {.col}
- **视觉质量：** MLP 生成器能捕捉可辨识的服装轮廓（裤子、衬衫、鞋子、包），但因密集层忽略二维空间局部性而带有颗粒状像素纹理。
- **与均衡的持续差距：** $20$ 轮后，评论家损失（$\sim 1.05$）仍低于 $2\log 2 \approx 1.39$，生成器损失（$\sim 1.4$）高于 $\log 2 \approx 0.69$。
- **诊断歧义：** 没有闭式密度时，仅凭损失曲线无法把生成不完美与评论家记忆或被丢掉的服装类别区分开。
:::

::: {.col .fig}
@!gan-garments-from-noise-4
:::
:::
:::

::: {.slide title="概念自检：最优评论家与梯度权重"}
[检验你的理解]{.kicker}

检验你对经典极小极大 GAN 分析的理解：

1. **梯度权重比：** 一个生成样本的判别器 logit 为 $D(x') = -5$。在非饱和损失下，其逐样本梯度权重比在饱和极小极大损失下大多少倍？
2. **解读均衡的评论家损失：** 训练结束时判别器损失为 $2\log 2 \approx 1.386$。这是否证明生成器分布 $q$ 与数据分布 $p$ 一致？
3. **饱和的评论家隐藏单元：** 如果在远起点高斯问题上把评论家的 leaky-ReLU 激活换成 $\tanh$ 单元，为什么连非饱和生成器也会停滞？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 权重比为 $\frac{w_{\textrm{ns}}(x')}{w_{\textrm{sat}}(x')} = \frac{\sigma(-D(x'))}{\sigma(D(x'))}$ $= e^{-D(x')} = e^5 \approx \mathbf{148.4\times}$（在 $D(x') = -3$ 时为 $e^3 \approx 20.1\times$）。
2. **不能。** 任何恒为零的常数评论家 $D(x) = 0$（例如训练不足、已死或被重罚的评论家）无论 $q$ 距 $p$ 多远都能取得 $2\log 2$ 的损失。你必须直接评估样本或特征距离。
3. 非饱和权重 $w_{\textrm{ns}}(x') = \sigma(-D(x')) \approx 1$ 只是对空间梯度 $\nabla_\theta D(G_\theta(z))$ 的重新缩放。如果评论家内部的 $\tanh$ 隐藏单元在 $\pm 1$ 处饱和，那么 $\nabla_x D(x') \approx \mathbf{0}$，于是 $1 \times \mathbf{0} = \mathbf{0}$。
:::
:::

::: {.slide title="小结：经典极小极大 GAN 框架"}
[关键要点]{.kicker}

| 概念 / 组成部分 | 数学表达式 | 均衡 / 取值范围 | 实际作用与陷阱 |
| :--- | :--- | :--- | :--- |
| **极小极大价值函数** | $V(D) = \mathbb{E}_p[\log\sigma(D(x))] + \mathbb{E}_q[\log\sigma(-D(x'))]$ | $V(D^\star) = -2\log 2 \approx -1.386$ | 在均衡的真/假样本上做二元交叉熵 |
| **最优评论家 logit** | $D^\star(x) = \log \frac{p(x)}{q(x)} = \lambda(x)$ | $D^\star(x) = 0 \iff q(x) = p(x)$ | 仅凭样本估计对数密度比 |
| **总体散度** | $\max_D V(D) = 2\,\mathrm{JS}(p, q) - 2\log 2$ | $\mathrm{JS}(p, q) = I(x; y) \in [0, \log 2]$ | 只要支撑集不相交就在 $\log 2$ 处饱和 |
| **饱和 $G$ 权重** | $w_{\textrm{sat}}(x') = \sigma(D(x'))$ | 在 $D = 0$ 时 $w_{\textrm{sat}} = \frac{1}{2}$ | $D(x') \ll 0$ 时按 $e^{D(x')} \to 0$ 衰减；远离数据时停滞 |
| **非饱和 $G$ 损失** | $-\mathbb{E}_z[\log\sigma(D(G(z)))]$，$\;w_{\textrm{ns}}(x') = \sigma(-D(x'))$ | 在 $D^\star$ 处下降 $2\,D_{\textrm{KL}}(m \,\|\, p)$ | $D(x') \ll 0$ 时保持单位权重；实践中的标准选择 |
| **模式丢失** | $q$ 覆盖 $p$ 的部分模式 | 只花 $\approx 0.26$ 奈特即丢掉 $p$ 的一半 | 被覆盖模式上 $\nabla_x D^\star = \mathbf{0}$，无法拉向缺失模式 |
:::
