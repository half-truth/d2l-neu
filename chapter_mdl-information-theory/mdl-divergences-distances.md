# f-散度
:label:`sec_mdl-divergences-distances`

在本书中，每当我们用极大似然拟合模型时，都用一个数字来衡量模型与数据的匹配程度：KL 散度。然而，正如 :numref:`sec_mdl-information_theory` 末尾所见，KL 散度有一个刺眼的盲点：一旦模型给一个实际发生的事件赋了零概率，它就会立刻跳到无穷大。分类器很少遇到这个问题，因为 softmax 层从不会输出精确的零。而把低维噪声向量映射到图像空间的生成网络会立即撞上它，因为其样本落在图像空间中一张薄薄的曲面上，可能完全错过真实数据。除此之外，我们还能怎样比较两个分布？哪些比较方式仍能把"几乎正确"的模型与"差得很远"的模型区分开？

最简单的例子已经揭示了可能出的问题。假设数据集中在一个点 $P = \delta_0$，而模型把全部质量放在距离为 $d$ 的另一个点上，$Q = \delta_d$。直觉上，$d = 0.01$ 的模型几乎正确，$d = 100$ 的模型差得很远，因此有用的损失函数应当把二者区分开。:numref:`tab_mdl-point-mass-table` 给出了五种标准比较的结果。

:点质量 $\delta_0$ 与 $\delta_d$ 的五种比较。MMD 一行使用长度尺度为 $1$ 的 RBF 核。
:label:`tab_mdl-point-mass-table`

| 对比 | $d = 0.01$ | $d = 1$ | $d = 100$ |
|:----|----:|----:|----:|
| KL 散度 $D_{\textrm{KL}}(P\|Q)$ | $\infty$ | $\infty$ | $\infty$ |
| Jensen–Shannon 散度 | $\log 2$ | $\log 2$ | $\log 2$ |
| 全变差距离 | $1$ | $1$ | $1$ |
| 最大均值差异 $\textrm{MMD}^2$ | $0.0001$ | $0.79$ | $2.00$ |
| Wasserstein 距离 $W_1$ | $0.01$ | $1$ | $100$ |

仔细看这张表：五行中有三行不随 $d$ 变化。用这三者中任何一个训练的模型在 $d = 0.01$ 和 $d = 100$ 处得到相同的损失，因而关于 $d$ 的梯度为零。:numref:`chap_gans` 中最早的生成对抗网络（GAN）正处在这种困境中，因为其目标函数在相差常数因子的情况下归结为 Jensen–Shannon 那一行。

那三行"冻结"的值同属一个家族。KL 散度通过密 度比 $p/q$ 比较 $P$ 与 $Q$。如果保留这个密度比，只改变作用在它上面的凸函数，我们就得到一个庞大的家族，称为 *f-散度*（f-divergences）。它的所有成员共享同一个非负性证明、同一种从样本估计的方法，以及对距离 $d$ 视而不见的同一个结构性原因。剩下两行确实随 $d$ 变化，它们完全避开了密度比；我们将在 :numref:`sec_mdl-test-functions-transport` 中研究它们。

一旦建立起这个家族，我们将回答深度学习中反复出现的三个问题。第一，在 KL 中哪个分布放在前面要紧吗——像极大似然那样数据在前，还是像变分推断那样模型在前（:numref:`sec_mdl-fwd-vs-rev-kl`）？第二，小的散度究竟向试图区分 $P$ 与 $Q$ 的人保证了什么（:numref:`sec_mdl-tv-pinsker`）？第三，当两个分布都只能通过样本获知时，我们还能计算什么（:numref:`sec_mdl-f-gan-dual`）？:numref:`sec_mdl-coding-compression` 正是终止于这最后一个问题，而对抗训练就建立在其答案之上。

在本节中，所有对数都是自然对数，因此 KL 与 Jensen–Shannon 散度都以奈特（nats）为单位。我们用 $P$ 表示数据或目标分布，$Q$ 表示模型，$p$ 和 $q$ 表示它们的概率质量函数或密度，并用 $u = p/q$ 表示*密度比*（density ratio）。

```{.python .input #divergences-distances-imports}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #divergences-distances-imports}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #divergences-distances-imports}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #divergences-distances-imports}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #mdl-divergences-distances-divergences-and-distances-between-distributions-2}
from scipy import integrate, optimize
```

我们可以在代码中直接验证 :numref:`tab_mdl-point-mass-table` 的每一个条目。下一个单元把 $\delta_0$ 和 $\delta_d$ 表示为两点支撑集 $\{0, d\}$ 上的概率向量 $(1, 0)$ 和 $(0, 1)$，并从定义出发计算每种比较。这些定义中的三个将在本节给出，另外两个在下一节给出。

```{.python .input #mdl-divergences-distances-divergences-and-distances-between-distributions-1}
def kl_div(p, q):
    """D_KL(P||Q) on a finite support: 0 log 0 = 0, and inf if q = 0 < p."""
    s = p > 0
    with np.errstate(divide='ignore'):
        return np.sum(p[s] * np.log(p[s] / q[s]))

def five_comparisons(atoms, p, q, ell=1.0):
    """KL, JS, TV, RBF MMD^2 and W1 between pmfs p, q on sorted atoms."""
    m = (p + q) / 2                                   # the mixture for JS
    K = np.exp(-(atoms[:, None] - atoms[None, :]) ** 2 / (2 * ell ** 2))
    F_gap = np.abs(np.cumsum(p) - np.cumsum(q))[:-1]  # |F_P - F_Q| between atoms
    return {'KL': kl_div(p, q), 'JS': (kl_div(p, m) + kl_div(q, m)) / 2,
            'TV': np.abs(p - q).sum() / 2, 'MMD^2': (p - q) @ K @ (p - q),
            'W1': np.sum(F_gap * np.diff(atoms))}

delta_0, delta_d = np.array([1.0, 0.0]), np.array([0.0, 1.0])  # on atoms (0, d)
for d in (0.01, 1.0, 100.0):
    vals = five_comparisons(np.array([0.0, d]), delta_0, delta_d)
    print(f'd = {d:6}: ' + '  '.join(f'{k} {v:.4g}' for k, v in vals.items()))
```

## f-散度家族

在推广 KL 散度之前，让我们先确定两种分布之间的任何比较都应满足的最低性质。当我们追问 KL 的非负性证明究竟用到了哪些要素时，f-散度家族便自然浮现出来。

### 散度与度量
:label:`sec_mdl-what-is-a-divergence`

至少，"分布之间的距离"应当在两个分布重合时为零，在它们不同时严格为正。**散度**（divergence）就是任何具备这一性质的两分布函数：

$$
D(P, Q) \geq 0, \qquad D(P, Q) = 0 \quad \textrm{if and only if} \quad P = Q.
$$

其他一概不要求。而**度量**（metric），如两个向量之间的欧几里得距离 $\|\mathbf{x} - \mathbf{y}\|$（:numref:`sec_linear-algebra`），还必须对称，$D(P, Q) = D(Q, P)$，并满足三角不等式 $D(P, R) \leq D(P, Q) + D(Q, R)$。KL 散度是一个散度：Gibbs 不等式（:numref:`sec_mdl-information_theory`）保证 $D_{\textrm{KL}}(P\|Q) \geq 0$，且仅当 $P = Q$ 时取等。然而它两条度量公理都不满足，一对单变量高斯分布立即同时展示了这两种失败。正如我们在那一节中计算的，两个高斯分布之间的 KL 散度为

$$
D_{\textrm{KL}}\big(\mathcal{N}(\mu_1, \sigma_1^2) \,\big\|\, \mathcal{N}(\mu_2, \sigma_2^2)\big)
= \log\frac{\sigma_2}{\sigma_1} + \frac{\sigma_1^2 + (\mu_1 - \mu_2)^2}{2\sigma_2^2} - \frac{1}{2}.
$$
:eqlabel:`eq_mdl-dd-gaussian-kl`

对 $P = \mathcal{N}(0, 1)$ 和 $Q = \mathcal{N}(0, 4)$，该公式在一个方向上给出 $D_{\textrm{KL}}(P\|Q) \approx 0.318$ 奈特，在另一方向上给出 $D_{\textrm{KL}}(Q\|P) \approx 0.807$ 奈特，因此 KL 不对称。三角不等式则以另一种方式失效。取中心位于 $0$、$1$、$2$ 的三个单位方差高斯分布：公式对每个相邻对给出 $D_{\textrm{KL}} = \tfrac{1}{2}$，对外侧对却给出 $2$，而 $2 > \tfrac{1}{2} + \tfrac{1}{2}$。由于 KL 像均值之间距离的*平方*一样增长，它的表现更像欧几里得距离的平方，而不是真正的长度。

这两种失败都不需要修补。最小化一个散度既不用对称性也不用三角不等式，而 KL 的不对称性实际上是一个真实的建模选择（:numref:`sec_mdl-fwd-vs-rev-kl`）。不过，每当证明需要把比较从 $P$ 链到 $Q$、再从 $Q$ 链到 $R$ 时，三角不等式就变得不可或缺。幸运的是，我们即将构造的家族中也包含真正的度量。

### f-散度模板
:label:`sec_mdl-f-divergences`

Gibbs 不等式正是 KL 成为合法散度的原因。让我们细看它的证明，因为任何共享同样两条性质的函数也将给出一个散度。

首先，把 KL 改写为在 $Q$ 下对密度比函数 $u(x) = p(x)/q(x)$ 的期望：

$$
D_{\textrm{KL}}(P\|Q) = \sum_x p(x) \log\frac{p(x)}{q(x)}
= \sum_x q(x)\, \frac{p(x)}{q(x)} \log\frac{p(x)}{q(x)}
= \mathbb{E}_{x \sim Q}\big[u(x) \log u(x)\big].
$$

这样看，KL 用 $Q$ 给每个结果加权，并通过函数 $u \log u$ 惩罚其密度比。让我们在 :numref:`sec_mdl-information_theory` 中一直在用的例子——离散对 $P = (0.6, 0.3, 0.1)$ 与 $Q = (0.2, 0.5, 0.3)$——上检验该公式。这里比值为 $u = 3$、$0.6$ 和 $\tfrac13$，分别以 $0.2$、$0.5$、$0.3$ 加权：

$$
\begin{aligned}
0.2\,(3 \log 3) &+ 0.5\,(0.6 \log 0.6) + 0.3\,\big(\tfrac13 \log \tfrac13\big) \\
&= 0.659 - 0.153 - 0.110 = 0.396 \textrm{ nats},
\end{aligned}
$$

与我们之前求得的 KL 散度吻合。

其次，看非负性的证明。在 :numref:`sec_mdl-information_theory` 中，我们对 $P$ 下的 $-\log(q/p)$ 用了一次 Jensen 不等式。若改为在 $Q$ 下对函数 $u \log u$ 运行，同样的一步论证只用到两个事实：该函数是凸的，且在 $u = 1$ 处为零。没有任何东西阻止我们把 $u \log u$ 换成任何具有这两条性质的函数。设 $f : (0, \infty) \to \mathbb{R}$ 为凸函数，$f(1) = 0$，并定义 $f(0) = \lim_{u \downarrow 0} f(u)$，它可以是 $+\infty$。暂时假设在 $q(x) = 0$ 处总有 $p(x) = 0$，记作 $P \ll Q$，使得 $Q$ 下的期望能看到 $P$ 的全部。$P$ 关于 $Q$ 的 **f-散度**定义为 :cite:`Csiszar.1967`

$$
D_f(P\|Q) = \mathbb{E}_{x \sim Q}\!\left[ f\!\left( \frac{p(x)}{q(x)} \right) \right].
$$
:eqlabel:`eq_mdl-f-div-def`

逐点来看，比值 $u = p/q$ 度量 $P$ 相对 $Q$ 对 $x$ 的高估或低估程度，而 $f$ 赋予一个在 $u = 1$ 时为零的惩罚。我们称 $f$ 为*散度函数*（divergence function）。文献中常把它称为散度的生成元（generator），我们下面的代码把这些函数存在一个名为 `generators` 的字典里。但在正文中，我们把 *generator* 一词保留给产生样本的网络，如 :numref:`sec_gan_objectives` 中那样。

为了确定散度何时为零，需要对凸性做一点温和的精化：如果某条过 $(1, 0)$ 的直线在其他所有点都严格位于 $f$ 下方，即对所有 $u \neq 1$ 和某个斜率 $c$ 有 $f(u) > c\,(u - 1)$，我们就称 $f$ *在 $1$ 处严格凸*。

**命题（非负性）。** *对任何满足 $f(1) = 0$ 的凸函数 $f$ 以及 $P \ll Q$，*

$$
D_f(P\|Q) \geq 0,
$$

*且若 $f$ 在 $1$ 处严格凸，则 $D_f(P\|Q) = 0$ 当且仅当 $P = Q$。*

**证明。**Jensen 不等式（:numref:`subsec_mdl-jensen`）指出，对任何凸函数 $f$ 和随机变量 $U$，有 $\mathbb{E}[f(U)] \geq f(\mathbb{E}[U])$。将其应用于 $U = u(x)$，其中 $x \sim Q$。一切都建立在一个恒等式上：密度比在 $Q$ 下的平均值为 $1$，因为 $\mathbb{E}_Q[u] = \sum_x q(x)\, p(x)/q(x) = \sum_x p(x) = 1$。因此

$$
D_f(P\|Q) = \mathbb{E}_Q[f(u)] \geq f(\mathbb{E}_Q[u]) = f(1) = 0.
$$

对于取等情形，取那条在远离 $1$ 处严格位于 $f$ 下方的支撑线 $c\,(u - 1)$。于是 $D_f(P\|Q) \geq \mathbb{E}_Q[c\,(u - 1)] = 0$，而间隙正是 $f(u) - c\,(u - 1)$ 的期望，它在所有 $u \neq 1$ 处严格为正。故 $D_f(P\|Q) = 0$ 迫使 $u(x) = 1$ 在每个 $q(x) > 0$ 的 $x$ 处成立，即 $P = Q$。$\blacksquare$

驱动这个证明的恒等式 $\mathbb{E}_Q[u] = 1$ 还有一个我们将反复使用的推论：给 $f$ 加上任何倍数 $c\,(u - 1)$ 都不改变任何散度，因为 $\mathbb{E}_Q[c\,(u - 1)] = 0$。例如，函数 $u \log u$ 与 $u \log u - u + 1$ 定义同一个 KL 散度。

到目前为止我们一直假设 $P \ll Q$，然而开篇的点质量例子恰恰违反了这一条件。生成模型在训练之初也处于同样的情形，其样本与数据各占互不相交的区域，因此必须把 $D_f$ 扩展到 $q$ 中出现零的情形。$p(x) = q(x) = 0$ 的结果没有贡献。在 $p(x) = 0 < q(x)$ 处，贡献就是 $q(x)\, f(0)$，定义本身已经如此表述。在 $q(x) = 0 < p(x)$ 处，比值发散，因此我们把贡献定义为 $q\, f(p/q)$ 当 $q \downarrow 0$ 时的极限。代入 $t = p/q$ 把它改写为 $p\, f(t)/t$，其极限为 $p(x)\, f'(\infty)$，其中 $f'(\infty) := \lim_{t \to \infty} f(t)/t$。对凸函数 $f$ 而言，割线 $f(t)/t$ 与导数 $f'(t)$ 在无穷远处有相同的极限，这解释了这一记号。$f(0)$ 与 $f'(\infty)$ 都可以是 $+\infty$。

现在把这条规则应用于点质量 $\delta_0$ 与 $\delta_d$（任意 $d \neq 0$）。在 $x = 0$ 处 $q = 0 < p = 1$，在 $x = d$ 处 $p = 0 < q = 1$，于是

$$
D_f(\delta_0 \| \delta_d) = f(0) + f'(\infty) \qquad \textrm{for every } d \neq 0.
$$

注意 $d$ 已从右边消失了。这告诉我们的东西远比 :numref:`tab_mdl-point-mass-table` 单独显示的强：*每一个* f-散度在支撑集互不相交时都是常数。它无法区分"差一点就对"与"差得很远"，因此在它上面训练的模型无法从两支撑集之间的距离得到任何梯度。对 KL，$f(u) = u \log u$ 给出 $f(0) = 0$ 和 $f'(\infty) = \lim_{t \to \infty} \log t = \infty$，重现了 :numref:`tab_mdl-point-mass-table` 的第一行。其余两行"冻结"的值一旦写下它们的散度函数便会随之出现。

### 常见散度函数

:numref:`tab_mdl-f-div-generators` 的每一行对应 $f$ 的一种选择，而 :numref:`fig_mdl-f-div-generators` 并排画出了其中六条曲线。记录 $u = 1$ 处曲率的列 $f''(1)$将在下一小节扮演核心角色。

:常见散度函数。每一行给出一个散度的函数 $f$、其在 $u = 1$ 处的曲率、该散度是否对称，以及它（或其平方根）是否为度量。
:label:`tab_mdl-f-div-generators`

| 散度 | $f(u)$ | $f''(1)$ | 对称？ | 度量？ |
|:----|:----|:----|:----|:----|
| Kullback–Leibler（前向） | $u \log u$ | $1$ | 否 | 否 |
| 逆向 KL | $-\log u$ | $1$ | 否 | 否 |
| Pearson $\chi^2$ | $(u - 1)^2$ | $2$ | 否 | 否 |
| 平方 Hellinger $d_{\mathrm{H}}^2$ | $(\sqrt{u} - 1)^2$ | $\tfrac12$ | 是 | $d_{\mathrm{H}}$ 是度量 |
| 全变差 | $\tfrac{1}{2}\lvert u - 1 \rvert$ | 无（角点） | 是 | 是 |
| Jensen–Shannon | $\tfrac{u}{2} \log u - \tfrac{u+1}{2} \log \tfrac{u+1}{2}$ | $\tfrac14$ | 是 | $\sqrt{\textrm{JS}}$ 是度量 |
| $\alpha$-散度（$\alpha \neq 0, 1$） | $\dfrac{u^\alpha-\alpha u+\alpha-1}{\alpha(\alpha-1)}$ | $1$ | 仅当 $\alpha = \tfrac{1}{2}$ | $\alpha = \tfrac{1}{2}$ 时的平方根 |

![六条散度函数曲线，平滑曲线平移了 $f'(1)(u-1)$，使每条都在 $u=1$ 处与零相切而不改变其散度。在 $u=1$ 附近，平滑曲线是以表中所列曲率 $1, 1, 2, \tfrac12, \tfrac14$ 的抛物线，而全变差则有一个尖角。在远离 $u=1$ 处，它们对不一致的惩罚截然不同：逆向 KL 在 $u \to 0$ 时发散，KL 与 $\chi^2$ 超线性增长，而全变差线性增长。](../img/mdl-it-f-div-generators.svg)
:label:`fig_mdl-f-div-generators`

**逆向 KL**使用 $f(u) = -\log u$，因为 $\mathbb{E}_Q[-\log(p/q)] = \mathbb{E}_Q[\log(q/p)] = D_{\textrm{KL}}(Q\|P)$。交换 KL 的两个参数因此只是 $f$ 的另一种选择，所以两个方向并排出现在同一张表里。习题 :exref:`ex_mdl-divergences-distances-recover-kl-reverse-kl`a 给出了交换任何 f-散度参数的一般方法。

**全变差**使用 $f(u) = \tfrac{1}{2}|u - 1|$，它化简为 $\sum_x q(x)\, \tfrac12 |p(x)/q(x) - 1| = \tfrac{1}{2}\sum_x |p(x) - q(x)|$。我们把它写作 $\textrm{TV}(P, Q)$。它是两个概率向量之间 $\ell_1$ 距离的一半；在我们的常备对上，$\textrm{TV} = \tfrac12(0.4 + 0.2 + 0.2) = 0.4$。我们将在 :numref:`sec_mdl-tv-pinsker` 中解读这个数对区分 $P$ 与 $Q$ 意味着什么。在点质量上，其散度函数给出 $f(0) + f'(\infty) = \tfrac12 + \tfrac12 = 1$，对应 :numref:`tab_mdl-point-mass-table` 的第三行。

**Pearson $\chi^2$ 散度**使用抛物线 $f(u) = (u - 1)^2$，给出 $\chi^2(P\|Q) = \sum_x q(x)\,\big(p(x)/q(x) - 1\big)^2
= \sum_x (p(x) - q(x))^2 / q(x)$。在常备对上，它等于 $0.16/0.2 + 0.04/0.5 + 0.04/0.3 = 1.0133$。注意在 $Q$ 很小的地方失配被加重得多么厉害：仅第一个结果（$q = 0.2$）就贡献了总量中的 $0.8$。

**Jensen–Shannon 散度** :cite:`Lin.1991` 通过让两个分布都与它们的均等混合 $M = \tfrac{1}{2}(P + Q)$（质量函数为 $m$）比较来对称化 KL：

$$
\textrm{JS}(P, Q)
= \frac{1}{2} D_{\textrm{KL}}(P \,\|\, M)
+ \frac{1}{2} D_{\textrm{KL}}(Q \,\|\, M).
$$
:eqlabel:`eq_mdl-js-def`

因为 $M$ 在 $P$ 或 $Q$ 有质量的地方都有质量，比值 $p/m$ 和 $q/m$ 永不发散：$p/m = 2p/(p + q) \leq 2$，所以每个 KL 项至多是 $\log 2$。因此 JS 对称且有界，$0 \leq \textrm{JS}(P, Q) \leq \log 2$，且仅当 $P$ 与 $Q$ 支撑集互不相交时（即凡是 $p > 0$ 处 $p/m = 2$）才达到上界 $\log 2$。值得注意的是，它的平方根是一个真正的度量 :cite:`Endres.Schindelin.2003`。用比值 $u$ 改写 :eqref:`eq_mdl-js-def` 就得到表中的散度函数（习题 :exref:`ex_mdl-divergences-distances-recover-kl-reverse-kl`c），它满足 $f(0) = f'(\infty) = \tfrac12 \log 2$。二者之和为 $\log 2$，即 :numref:`tab_mdl-point-mass-table` 的第二行。我们的单一恒等式 $D_f(\delta_0\|\delta_d) = f(0) + f'(\infty)$ 至此解释了全部三行"冻结"的值。

**平方 Hellinger 散度**为 $d_{\mathrm{H}}^2(P, Q) = \sum_x \big(\sqrt{p(x)} - \sqrt{q(x)}\big)^2$。其平方根 $d_{\mathrm{H}}$ 恰是向量 $\sqrt{p}$ 与 $\sqrt{q}$ 之间的欧几里得距离，这立即使 $d_{\mathrm{H}}$ 成为一个度量（习题 :exref:`ex_mdl-divergences-distances-prove-that-total-variation`b）。

表的最后一行是家族之中的连续家族，**$\alpha$-散度** :cite:`Amari.2016`，由下式生成：

$$
f_\alpha(u)=\frac{u^\alpha-\alpha u+\alpha-1}{\alpha(\alpha-1)}.
$$
:eqlabel:`eq_mdl-alpha-generator`

对每个 $\alpha \neq 0, 1$，此函数都是凸的，$f_\alpha(1) = 0$，曲率 $f_\alpha''(1) = 1$。当 $\alpha \to 1$ 时它趋近 $u\log u - u + 1$，当 $\alpha \to 0$ 时趋近 $-\log u + u - 1$。由于加上 $u - 1$ 的倍数不改变任何散度，这两个极限分别恢复前向与逆向 KL。在二者正中间、$\alpha = \tfrac12$ 处，我们得到 $2(\sqrt{u} - 1)^2$（两倍的平方 Hellinger），而 $\alpha = 2$ 给出半个 $\chi^2$。单一参数 $\alpha$ 因此从逆向 KL 经 Hellinger 平滑插值到前向 KL，再到 $\chi^2$（习题 :exref:`ex_mdl-divergences-distances-recover-kl-reverse-kl`d 把该家族与 Rényi 散度联系起来）。

让我们在常备对上以两种参数顺序计算前六行。KL 应打印 $0.396$ 和 $0.365$ 奈特，与 :numref:`sec_mdl-information_theory` 一致，而 TV 与 $\chi^2(P\|Q)$ 应与上面的手算一致。

```{.python .input #divergences-distances-f-table}
def f_divergence(f, p, q):
    """D_f(P||Q) = sum_x q(x) f(p(x)/q(x)); nats for KL/JS, else unitless."""
    return np.sum(q * f(p / q))

generators = {
    'KL':          lambda u: u * np.log(u),
    'reverse KL':  lambda u: -np.log(u),
    'chi^2':       lambda u: (u - 1) ** 2,
    'Hellinger^2': lambda u: (np.sqrt(u) - 1) ** 2,
    'TV':          lambda u: 0.5 * np.abs(u - 1),
    'JS':          lambda u: u / 2 * np.log(u) - (u + 1) / 2 * np.log((u + 1) / 2),
}

p = np.array([0.6, 0.3, 0.1])
q = np.array([0.2, 0.5, 0.3])
for name, f in generators.items():
    print(f'{name:12s} D_f(P||Q) = {f_divergence(f, p, q):.4f}   '
          f'D_f(Q||P) = {f_divergence(f, q, p):.4f}')
```

正如所料，KL 一行不对称，逆向 KL 一行不过是 KL 一行列对调。$\chi^2$ 一行也不对称（$1.0133$ 对 $0.8000$）。相比之下，平方 Hellinger（$0.1862$）、TV（$0.4$）和 JS 是对称的，JS 的 $0.0911$ 奈特远低于其上界 $\log 2 \approx 0.693$。六个散度审视同一对分布，返回的值跨越一个数量级，从 $0.09$ 到 $1.01$。然而，若把 KL 乘以 $2$、平方 Hellinger 乘以 $4$、JS 乘以 $8$，三个重标度后的值是 $0.79$、$0.74$ 和 $0.73$。为什么三个颇为不同的密度比函数会几乎一致？因子 $2$、$4$、$8$ 又从何而来？

### 局部二次型

:numref:`fig_mdl-f-div-generators` 中的曲线在远离 $u = 1$ 处表现迥异。但在 $u = 1$ 附近，它们在相差一个常数因子的意义上坍缩成同一个函数，这也许是整个家族最令人惊讶的性质。本节后面的内容都不依赖这一小节，因此初读时可以跳过。

由于加上线性项 $c\,(u - 1)$ 不改变任何散度，$f(1) = 0$ 的取值与斜率 $f'(1)$ 都不影响 $D_f$。区分一个平滑散度函数与另一个的第一条性质是其曲率 $f''(1)$。在 $u = 1$ 附近，每个平滑的 $f$ 都像抛物线 $\tfrac12 f''(1)(u - 1)^2$，而 $(u - 1)^2$ 在 $Q$ 下的期望正是 $\chi^2$ 散度：$\mathbb{E}_Q[(u - 1)^2] = \sum_x (p(x) - q(x))^2/q(x)$。设 $r = \max_x |u(x) - 1|$ 度量密度比偏离 $1$ 的程度。

**命题（局部二次型）。** *设 $P \ll Q$，$0 < r < 1$，$f$ 在 $[1 - r, 1 + r]$ 上三阶可导且在该区间上 $|f'''| \leq B$，并对每个 $q(x) > 0$ 的 $x$ 有 $|u(x) - 1| \leq r$。则*

$$
\left| D_f(P\|Q) - \frac{f''(1)}{2}\, \chi^2(P\|Q) \right|
\leq \frac{B r}{6}\, \chi^2(P\|Q).
$$
:eqlabel:`eq_mdl-f-div-local`

**证明。**由于 $f(1) = 0$，带余项的 Taylor 定理给出 $f(u) = f'(1)(u - 1) + \tfrac12 f''(1)(u - 1)^2 + R(u)$，其中 $|R(u)| \leq B |u - 1|^3 / 6$。逐项取 $\mathbb{E}_Q$。线性项因 $\mathbb{E}_Q[u - 1] = 0$ 而消失，这消除了一个 $f$ 与另一个 $f$ 之间唯一的一阶差异。二次项成为 $\tfrac12 f''(1)\, \chi^2(P\|Q)$，而余项满足 $\mathbb{E}_Q|R| \leq \tfrac{B}{6}\,\mathbb{E}_Q|u - 1|^3 \leq \tfrac{B r}{6}\, \mathbb{E}_Q(u - 1)^2 = \tfrac{B r}{6}\,\chi^2$。$\blacksquare$

简言之，$D_f \approx \tfrac12 f''(1)\, \chi^2$，相对误差与 $r$ 成正比：只要 $P$ 接近 $Q$，所有平滑 f-散度就互为标量倍数。我们对 KL、平方 Hellinger 与 JS 施加的因子 $2$、$4$、$8$ 正是 $2/f''(1)$，而这三个乘积共同逼近的目标是 $\chi^2(P\|Q) = 1.013$。在我们的常备对上它们仍差约四分之一，这不足为奇：最大的比值是 $3$，故 $r = 2$，超出了命题中 $r < 1$ 的假设。为了观察二次近似如何收紧，让我们沿直线段 $P_t = Q + t\,(P - Q)$ 把 $P$ 向 $Q$ 滑动。这把每个 $u - 1$ 缩放 $t$ 倍，给出 $r = 2t$。对四个平滑散度，我们打印比值 $D_f(P_t\|Q) / \big(\tfrac12 f''(1)\, \chi^2(P_t\|Q)\big)$，它应以与 $t$ 成正比的速率收敛到 $1$。

```{.python .input #mdl-divergences-distances-the-local-quadratic}
curvature = {'KL': 1.0, 'reverse KL': 1.0, 'Hellinger^2': 0.5, 'JS': 0.25}
for t in (0.5, 0.1, 0.01):
    p_t = q + t * (p - q)                     # moves P_t toward Q as t -> 0
    chi2 = f_divergence(generators['chi^2'], p_t, q)
    ratios = [f_divergence(generators[name], p_t, q) / (c / 2 * chi2)
              for name, c in curvature.items()]
    print(f't = {t:4}: ' + '  '.join(f'{name} {r:.3f}'
                                     for name, r in zip(curvature, ratios)))
```

在 $t = 0.5$ 时，四个散度约为其二次近似的 $75\%$ 到 $85\%$；在 $t = 0.1$ 时超过 $91\%$，在 $t = 0.01$ 时超过 $99\%$。最后两行之间 $t$ 缩小十倍，每个差值也几乎缩小十倍，与命题中的线性因子 $r$ 一致。这个界本身相当保守：对 $t = 0.1$ 处的 KL，我们有 $r = 0.2$ 与 $|f'''(u)| = 1/u^2 \leq 1/0.8^2$，容许约 $10\%$ 的相对误差，而实际间隙只有 $4\%$。对优化而言，结论非常实用：平滑 f-散度只在相距甚远的分布上才有实质分歧，而这正是训练早期模型离数据还远时的情形。

在参数族内部，这个共同的局部二次型由 :numref:`sec_mdl-maximum_likelihood` 的 Fisher 信息矩阵 $\mathbf{I}(\boldsymbol{\theta}) = \mathbb{E}\big[\nabla_{\boldsymbol{\theta}}
\log q_{\boldsymbol{\theta}}\, \nabla_{\boldsymbol{\theta}} \log
q_{\boldsymbol{\theta}}^\top\big]$ 支配。对小的参数步长 $\mathbf{h}$，$q_{\boldsymbol{\theta} + \mathbf{h}}$ 对 $q_{\boldsymbol{\theta}}$ 的密度比展开为 $u \approx 1 + \mathbf{h}^\top \nabla_{\boldsymbol{\theta}} \log q_{\boldsymbol{\theta}}$。因此 $\chi^2(q_{\boldsymbol{\theta} + \mathbf{h}}\| q_{\boldsymbol{\theta}}) =
\mathbb{E}[(u - 1)^2] \approx \mathbf{h}^\top \mathbf{I}(\boldsymbol{\theta})\,
\mathbf{h}$，于是每个平滑的 $D_f$ 在 $\mathbf{h} = \mathbf{0}$ 处的 Hessian 都是 $f''(1)\, \mathbf{I}(\boldsymbol{\theta})$。:numref:`sec_mdl-adaptive-stochastic-methods` 的自然梯度虽然通常以 KL 散度来启发，但在任何平滑 f-散度下都会给出同样的更新。全变差是我们表中唯一的例外：其散度函数在 $u = 1$ 处有个角点、不存在二阶导数，习题 :exref:`ex_mdl-divergences-distances-sharpness-pinsker-coins-biases`b 探讨了当 $P$ 逼近 $Q$ 时这如何改变其行为。

## 前向与逆向 KL
:label:`sec_mdl-fwd-vs-rev-kl`

极大似然——本书大多数模型的训练准则——最小化数据在第一位的 KL 散度。变分推断最小化模型在第一位的 KL 散度。两种顺序作为不同的行出现在 :numref:`tab_mdl-f-div-generators` 中，当我们把模型 $Q_{\boldsymbol{\theta}}$（密度 $q_{\boldsymbol{\theta}}$）拟合到位于模型族之外的目标 $P$ 时，它们把模型推向相反的方向：

* **前向 KL**，$D_{\textrm{KL}}(P \,\|\, Q_{\boldsymbol{\theta}}) = \mathbb{E}_P[\log(p/q_{\boldsymbol{\theta}})]$，对*真相*取期望。只要在 $p(x) > 0$ 的某点 $q_{\boldsymbol{\theta}}(x) \to 0$，散度就会发散。因此前向 KL 是*避零的*（zero-avoiding），或称*覆盖模态的*（mode-covering）：模型必须伸展到覆盖数据的每一个模态，即 $p$ 集中的每个区域，哪怕这迫使它把质量洒到 $P$ 从不访问的空白区域。
* **逆向 KL**，$D_{\textrm{KL}}(Q_{\boldsymbol{\theta}} \,\|\, P) = \mathbb{E}_{Q_{\boldsymbol{\theta}}}[\log(q_{\boldsymbol{\theta}}/p)]$，对*模型*取期望。这里模型因把质量放在真相没有质量的地方而受到重罚，而模型忽略的任何模态对目标函数没有贡献。因此逆向 KL 是*逼零的*（zero-forcing），或称*寻找模态的*（mode-seeking）：模型锁定在它能很好解释的那部分目标上。

实践中，方向的选择往往由我们实际能计算什么来决定。前向 KL 需要 $P$ 的样本和模型的密度，最小化它就是极大似然：:numref:`subsec_mdl-nll-crossentropy` 表明平均负对数似然等于经验分布到模型的交叉熵，它与前向 KL 只差一个与 $\boldsymbol{\theta}$ 无关的常数。逆向 KL 需要模型的样本和目标的密度，并且即使目标密度只精确到差一个归一化常数也能工作。变分推断（:numref:`sec_mdl-latent-em-elbo`）正处在这种情形：其目标 $P$ 是一个归一化因子难以处理的后验，因此它在易处理的近似 $Q_{\boldsymbol{\theta}}$ 上最小化 $D_{\textrm{KL}}(Q_{\boldsymbol{\theta}}\|P)$。

然而，当两侧的样本与密度都可得时，方向就成了一个真正的设计选择。从教师网络蒸馏而来的学生网络 [:numref:`sec_lm_distillation`]{.content-visible when-profile="staging"} 在教师排在前面时舒展开来覆盖教师可能说的一切，而在学生排在前面时集中于教师最可能的输出。类似地，:numref:`sec_regularized` 中的 KL 惩罚把学习到的策略放在前面，使其远离参考策略从不采取的动作。

若模型族包含 $P$，两个方向都会恢复 $P$。当模型被*错误设定*（misspecified）时它们才分道扬镳，而最清晰的演示是用单个高斯拟合双峰混合。对前向 KL，甚至不需要优化。由于前向 KL 等于常数减去 $\mathbb{E}_P[\log q(X)]$，其最小化者就是把经验分布换成 $P$ 后的极大似然高斯，而指数族中的极大似然匹配期望充分统计量（:numref:`subsec_mdl-moment-matching`）：$\mu^* = \mathbb{E}_P[X]$、$(\sigma^*)^2 = \textrm{Var}_P(X)$，只要方差有限。逆向 KL 没有这样的闭式解，而且可能在每个模态附近各有一个局部最小。

对于双峰混合 $P = 0.7\,\mathcal{N}(-2, 0.6^2) + 0.3\,\mathcal{N}(2, 0.6^2)$，我们可以预先算出前向拟合。其均值为 $0.7(-2) + 0.3(2) = -0.8$。其方差是成分内方差加成分间方差，对权重 $w_1$、$w_2$ 与相距 $\Delta$ 的均值而言后者等于 $w_1 w_2 \Delta^2$，于是得到 $0.36 + 0.7 \cdot 0.3 \cdot 4^2 = 3.72$。对于逆向拟合，我们对 $\boldsymbol{\theta} = (\mu, \log\sigma)$ 从两个起点（一次在原点，一次靠近较小模态）运行无导数优化器，在网格上用数值求积计算每个 KL。下一个单元报告每次拟合的均值、标准差与两个散度。

```{.python .input #divergences-distances-fwd-rev-kl}
w, mus, sigmas = np.array([0.7, 0.3]), np.array([-2.0, 2.0]), np.array([0.6, 0.6])
x = np.linspace(-8.0, 8.0, 4001)

def log_components(x, w, mus, sigmas):
    """log(w_k N(x; mu_k, sigma_k^2)) for every component k; shape (k, len(x))."""
    return (np.log(w)[:, None] - 0.5 * np.log(2 * np.pi * sigmas[:, None] ** 2)
            - (x - mus[:, None]) ** 2 / (2 * sigmas[:, None] ** 2))

def log_mix(x, w, mus, sigmas):
    """Log-density of the mixture sum_k w_k N(mu_k, sigma_k^2), computed stably."""
    c = log_components(x, w, mus, sigmas)
    c_max = c.max(axis=0)
    return c_max + np.log(np.exp(c - c_max).sum(axis=0))

log_p = lambda x: log_mix(x, w, mus, sigmas)

def log_q(x, theta):
    mu, log_sigma = theta
    return (-0.5 * np.log(2 * np.pi) - log_sigma
            - (x - mu) ** 2 / (2 * np.exp(2 * log_sigma)))

def kl(log_a, log_b, x):
    """D_KL(A||B) by quadrature on the grid x; in nats."""
    return integrate.trapezoid(np.exp(log_a) * (log_a - log_b), x)

fwd = lambda th: kl(log_p(x), log_q(x, th), x)     # D_KL(P || Q_theta)
rev = lambda th: kl(log_q(x, th), log_p(x), x)     # D_KL(Q_theta || P)

th_fwd = optimize.minimize(fwd, x0=[0.0, 0.0], method='Nelder-Mead').x
th_rev = optimize.minimize(rev, x0=[0.0, 0.0], method='Nelder-Mead').x
th_rev2 = optimize.minimize(rev, x0=[2.5, -0.5], method='Nelder-Mead').x

print(f'{"fit":26s}{"mu":>8s}{"sigma":>7s}'
      f'{"forward KL":>12s}{"reverse KL":>12s}')
for name, th in [('forward-KL fit', th_fwd), ('reverse-KL fit', th_rev),
                 ('reverse-KL fit, 2nd start', th_rev2)]:
    print(f'{name:26s}{th[0]:+8.3f}{np.exp(th[1]):7.3f}'
          f'{fwd(th):12.3f}{rev(th):12.3f}')

d2l.plot(x, [np.exp(log_p(x)), np.exp(log_q(x, th_fwd)),
             np.exp(log_q(x, th_rev))], 'x', 'density',
         legend=['target P (mixture)', 'forward-KL fit', 'reverse-KL fit'],
         figsize=(6, 3))
```

前向拟合与我们的计算一致：$\mu = -0.800$，$\sigma = 1.929 \approx \sqrt{3.72}$。它是一条罩在两个模态之上的宽钟形曲线，在两模态之间 $P$ 几乎没有质量的山谷里放上了可观的质量。第一次逆向拟合落在 $\mu = -1.998$、$\sigma = 0.603$：它紧贴占主导的成分，几乎没给次要成分留下任何质量。其逆向 KL 为 $0.356$ 奈特，接近 $\log(1/0.7) \approx 0.357$，即把占 $70\%$ 的成分当作整个分布的代价。当从次要模态附近出发时，优化器则收敛到 $\mu = +1.995$，逆向 KL 为 $1.202$ 奈特，接近 $\log(1/0.3) \approx 1.204$。变分近似捕捉到哪个模态，因此取决于其初始化。

由于逆向 KL 在模型下取平均，模型不曾访问的任何模态永远不会被检查。目标函数只会注意到被选中的模态带有权重 $0.7$（或 $0.3$）而不是 $1$。这就是变分后验出了名地低估不确定性的原因：这里逆向拟合的标准差是 $0.60$，而目标的是 $1.93$。

最后两列凸显了两个准则在同一模型上分歧之剧烈。前向 KL，即极大似然准则，对主导模态拟合的惩罚是 $5.98$ 奈特（超过宽拟合 $0.558$ 奈特的十倍），对次要模态拟合的惩罚是 $14.5$ 奈特。在这两种情形中，被丢掉的模态都离模型均值超过六个模型标准差，那里 $\log q$ 深度为负（习题 :exref:`ex_mdl-divergences-distances-mode-dropping`c）。逆向 KL 对前两个拟合的排序恰好相反，$0.356$ 奈特对 $1.27$：它不能原谅的是宽拟合的质量落在两模态之间的空谷里。

我们为消失密度设定的边界规则在极限下捕捉了这一反差。对前向 KL，$f(u) = u \log u$ 有 $f'(\infty) = \infty$，因此在 $P$ 有正质量处放置零模型质量的代价是无穷，而 $f(0) = 0$ 意味着在 $P$ 没有质量处放置模型质量完全不产生边界项。对逆向 KL，$f(u) = -\log u$，这两个值互换。

## 全变差、Pinsker 不等式与数据处理
:label:`sec_mdl-tv-pinsker`

只知道一个散度等于 $0.4$ 本身说明不了什么，直到我们知道这个数究竟保证了什么。对全变差而言，其操作含义是完全透明的，而 Pinsker 不等式把这种含义的很大一部分传递给了 KL 散度。

### 全变差

散度函数 $\tfrac12|u - 1|$ 是 :numref:`tab_mdl-f-div-generators` 中最简单的条目：它只惩罚比值与 $1$ 的绝对距离。其散度，即 $p$ 与 $q$ 之间 $\ell_1$ 距离的一半，还有第二种等价形式，使这个数可以直接解读。全变差是 $P$ 与 $Q$ 赋予任何事件 $A$ 的概率之间的最大差距：

$$
\textrm{TV}(P, Q) = \frac{1}{2} \sum_x \lvert p(x) - q(x) \rvert
= \sup_{A} \,\lvert P(A) - Q(A) \rvert.
$$
:eqlabel:`eq_mdl-tv-def`

若 $\textrm{TV}(P, Q) = 0.03$，则任何事件都不能把两个分布分开超过三个百分点。上确界由事件 $A^\star = \{x : p(x) > q(x)\}$——即 $P$ 偏好的那些结果——取得。为验证这一点，任取事件 $A$。则 $P(A) - Q(A) = \sum_{x \in A} (p(x) - q(x)) \leq \sum_{x \in A^\star} (p(x) - q(x))$，因为从 $A$ 换到 $A^\star$ 只会增加非负项、去掉非正项。由于 $\sum_x (p(x) - q(x)) = 0$，$p - q$ 的正部与负部总幅度相等，故右边等于 $\tfrac12 \sum_x |p(x) - q(x)|$；同样的界也适用于 $Q(A) - P(A)$。

在我们的常备对上，$A^\star$ 恰由第一个结果组成，给出 $\textrm{TV} = 0.6 - 0.2 = 0.4$，与我们之前的发现一致。:numref:`fig_mdl-tv-area` 对两个连续密度展示了同样的几何。全变差也是真正的度量：两种形式都显然对称，三角不等式可从 $\ell_1$ 公式直接得出（习题 :exref:`ex_mdl-divergences-distances-prove-that-total-variation`a）。

![两个等方差密度及其不一致的区域。$p > q$ 的波瓣与 $q > p$ 的波瓣面积相等，这公共面积就是全变差距离。取得上确界的事件是 $A^\star = \{p > q\}$，此处即交点左侧的半直线：在那里猜 $P$、其余猜 $Q$ 是最优的单样本检验。](../img/mdl-it-tv-area.svg)
:label:`fig_mdl-tv-area`

上确界形式赋予 TV 具体的统计含义。设想递给检验者一个样本，它以相等的概率 $\tfrac12$ 来自 $P$ 或 $Q$，并请其判断由哪个分布生成。任何确定性检验都在样本落入某个区域 $A$ 时回答"$P$"，否则回答"$Q$"，其成功概率为

$$
\tfrac12 P(A) + \tfrac12 \big(1 - Q(A)\big)
= \tfrac12 \big(1 + P(A) - Q(A)\big) \leq \tfrac12 \big(1 + \textrm{TV}(P, Q)\big),
$$

在 $A = A^\star$ 处取等。每个检验都对某个 $A$ 取这种形式（随机化检验只是确定性检验的平均，不可能做得更好），所以即便最优的检验者也比公平抛硬币至多好 $\textrm{TV}/2$。在我们的常备对上，最优检验在第一个结果上回答"$P$"，正确率 $70\%$。GAN 的判别器（试图区分真实数据与生成样本）和机器生成文本的检测器都属于这类检验者，而全变差为二者从单个样本所能达到的准确率设定了硬上限。

### Pinsker 不等式

全变差约束一切统计检验，而 KL 散度是我们实践中通常能够计算或控制的量，因为神经网络的损失由对数概率构成。Pinsker 不等式在二者之间架起桥梁：小的 KL 散度保证任何检验都无法可靠地区分 $P$ 与 $Q$。:numref:`sec_ppo` 中的策略信任区域是一个经典例子：单调改进保证以全变差来证明，却通过 KL 的约束来实施。

**命题（Pinsker 不等式）。** :cite:`Pinsker.1964,Csiszar.1967` *对有限或可数集上的分布 $P$ 与 $Q$，*

$$
\textrm{TV}(P, Q) \;\leq\; \sqrt{ \tfrac{1}{2}\, D_{\textrm{KL}}(P\|Q) }.
$$
:eqlabel:`eq_mdl-pinsker`

**证明。** *第一步：两个结果。*记 $\textrm{Ber}(a)$ 为正面概率为 $a$ 的硬币。对 $a \in [0, 1]$ 与 $b \in (0, 1)$，有 $D_{\textrm{KL}}(\textrm{Ber}(a)\|\textrm{Ber}(b)) = a \log\frac{a}{b} + (1-a) \log\frac{1-a}{1-b}$ 以及 $\textrm{TV}(\textrm{Ber}(a), \textrm{Ber}(b)) = |a - b|$。因此需要证明 $\rho(a) = D_{\textrm{KL}}(\textrm{Ber}(a)\|\textrm{Ber}(b)) - 2(a - b)^2$ 非负。固定 $b$。显然 $\rho(b) = 0$，一阶导数 $\rho'(a) = \log\frac{a}{b} - \log\frac{1-a}{1-b} - 4(a - b)$ 也在 $a = b$ 处为零，且对 $0 < a < 1$ 二阶导数为

$$
\rho''(a) = \frac{1}{a(1-a)} - 4 \geq 0,
$$

因为 $a(1-a) \leq \tfrac{1}{4}$。在 $a = b$ 处值与斜率皆为零的凸函数在整个 $(0, 1)$ 上非负，由连续性（连同 $0 \log 0 = 0$）在端点 $a = 0$ 与 $a = 1$ 处亦然。若 $b$ 为 $0$ 或 $1$，则除非 $a = b$，KL 散度为无穷，不等式平凡成立。

*第二步：化归为两个结果。*设 $A^\star = \{p > q\}$，并令 $a = P(A^\star)$、$b = Q(A^\star)$，使得 $\textrm{TV}(P, Q) = a - b$。把 $A^\star$ 内的所有结果合并为一个桶、其外的所有结果合并为另一个桶，这种粗化只会*降低* KL。这由对数和不等式得出：对非负数 $v_i$ 与 $w_i$，

$$
\sum_i v_i \log\frac{v_i}{w_i} \geq \big(\sum_i v_i\big) \log \frac{\sum_i v_i}{\sum_i w_i},
$$

它本身就是 Jensen 不等式对 $t \mapsto t\log t$ 的一次应用。对 $A^\star$ 及其补集分别应用，给出

$$
D_{\textrm{KL}}(P\|Q) \;\geq\; D_{\textrm{KL}}(\textrm{Ber}(a)\|\textrm{Ber}(b)) \;\geq\; 2(a - b)^2
= 2\,\textrm{TV}(P, Q)^2,
$$

整理即得 :eqref:`eq_mdl-pinsker`。$\blacksquare$

在我们的常备对上，Pinsker 不等式读作 $0.4 \leq \sqrt{0.396/2} = 0.445$，而且我们可以徒手追踪第二步。把第二个与第三个结果合并，把这一对分布坍缩成两枚硬币，$(0.6, 0.4)$ 与 $(0.2, 0.8)$。它们的 TV 距离仍是 $0.4$，KL 散度从 $0.396$ 降到 $0.6 \log 3 + 0.4 \log \tfrac12 = 0.382$ 奈特，而第一步给出它的下界 $2\,(0.4)^2 = 0.32$。

对偏置 $0.6$ 的硬币与公平硬币比较，KL 为 $0.6 \log 1.2 + 0.4 \log 0.8 = 0.0201$ 奈特，而 $2\,(0.1)^2 = 0.02$：对几乎相等的硬币，Pinsker 不等式几乎是紧的。然而关键是，没有有用的逆命题。把 $q = 0$ 放在某个单一稀有结果上的模型有无穷的 KL，即便其 TV 距离微乎其微。这个界对分离良好的分布也会失效，因为 TV 永不超过 $1$：相距 $50$ 的两个单位方差高斯分布有 $\textrm{TV} \approx 1$，而 :eqref:`eq_mdl-dd-gaussian-kl` 给出 KL $= 50^2/2 = 1250$ 奈特。

Pinsker 的界在典型分布上有多紧？常数 $\tfrac12$ 能否改进？为检验第一个问题，我们从单纯形上均匀抽取 $10{,}000$ 个五结果分布的随机对。为检验第二个问题，让两枚硬币在 $a = b = \tfrac12$ 处互相接近：那里第一步在二阶上毫无损失，因此比值 $\textrm{TV}/\sqrt{\textrm{KL}/2}$ 应一路攀升到 $1$。

```{.python .input #divergences-distances-pinsker}
rng = np.random.default_rng()
pr, qr = rng.dirichlet(np.ones(5), 10000), rng.dirichlet(np.ones(5), 10000)
tv = 0.5 * np.abs(pr - qr).sum(axis=1)
kl_pq = np.sum(pr * np.log(pr / qr), axis=1)
ratio = tv / np.sqrt(kl_pq / 2)
print(f'TV / sqrt(KL/2) over 10,000 random pairs: median {np.median(ratio):.2f}, '
      f'max {ratio.max():.3f}')
for delta in (0.1, 0.01, 0.001):
    a, b = np.array([0.5, 0.5]), np.array([0.5 + delta, 0.5 - delta])
    print(f'coins 1/2 vs 1/2 + {delta:5}: TV / sqrt(KL/2) = '
          f'{delta / np.sqrt(kl_div(a, b) / 2):.6f}')
grid = np.linspace(0, 3, 100)
d2l.plot([kl_pq[:2000], grid], [tv[:2000], np.sqrt(grid / 2)], 'KL (nats)',
         'TV', legend=['random pairs', 'sqrt(KL/2)'], fmts=('.', '-'),
         xlim=[0, 3], figsize=(4.5, 3))
```

散点图中的每个点都落在曲线 $\sqrt{\textrm{KL}/2}$ 之下。中位对约位于界的 $0.8$ 处，而 $10{,}000$ 个随机对中最紧的也离 $1$ 只有百分之几。一旦 $\textrm{KL} > 2$，曲线升到 $1$ 以上，这个界就变得空泛。对几乎公平的硬币，比值依次爬过 $0.9899$、$0.9999$ 和 $0.999999$，证实常数 $\tfrac{1}{2}$ 无法再收紧（习题 :exref:`ex_mdl-divergences-distances-sharpness-pinsker-coins-biases`c）。Pinsker 原始证明的常数较弱；锐利的因子 $\tfrac{1}{2}$ 归功于 :citet:`Csiszar.1967`，以及独立工作的 Kullback 与 Kemperman。

### 数据处理
:label:`subsec_mdl-f-div-data-processing`

特征提取器、量化器或任何其他后处理步骤，能把两个分布变得更难区分吗？在 Pinsker 的证明中，合并结果只会降低 KL；而 :numref:`subsec_mdl-kl-chain-rule` 的链式法则表明丢弃一对变量中的一个也是如此。同一原理对每个 f-散度和每种形式的处理都成立。*信道*（channel）$\kappa(y \mid x)$ 是任何把输入 $x$ 变为输出 $y$ 的规则，无论确定性还是随机化。把 $P$ 通过该信道得到输出分布 $(P\kappa)(y) = \sum_x \kappa(y \mid x)\, p(x)$，对 $Q$ 同理得到 $Q\kappa$。

**命题（f-散度的数据处理）。** *对任何信道 $\kappa$、满足 $f(1) = 0$ 的凸函数 $f$，以及有限或可数集上的 $P \ll Q$，*

$$
D_f(P\kappa \,\|\, Q\kappa) \;\leq\; D_f(P\|Q).
$$
:eqlabel:`eq_mdl-f-div-dpi`

**证明。**由于 $\sum_y \kappa(y \mid x) = 1$，可以展开 $D_f(P\|Q) = \sum_y \sum_x \kappa(y \mid x)\, q(x)\, f\big(p(x)/q(x)\big)$。固定某个 $(Q\kappa)(y) > 0$ 的输出 $y$。归一化权重 $\kappa(y \mid x)\, q(x) / (Q\kappa)(y)$ 在 $x$ 上求和为 $1$，而密度比 $p(x)/q(x)$ 在这些权重下的平均给出 $(P\kappa)(y)/(Q\kappa)(y)$。对内层和应用 Jensen 不等式，便把它下界为 $(Q\kappa)(y)\, f\big((P\kappa)(y)/(Q\kappa)(y)\big)$，这正是 $D_f(P\kappa\|Q\kappa)$ 的第 $y$ 项。任何 $(Q\kappa)(y) = 0$ 的输出 $y$ 必然在所有 $q(x) > 0$ 处 $\kappa(y \mid x) = 0$，于是 $(P\kappa)(y) = 0$，对两侧都无贡献。对 $y$ 求和即完成证明。$\blacksquare$

无论选择哪个散度函数，处理数据都绝不可能让两个分布更可区分。在深度学习中，这个不等式常被反过来读：在学习到的特征、量化输出或数据的任何其他摘要上度量的散度，永远是原始输入之间散度的下界。Pinsker 证明中合并结果正是确定性信道 $x \mapsto \mathbf{1}(x \in A^\star)$。在我们的常备对上，它把 KL 从 $0.396$ 降到 $0.382$，把 $\chi^2$ 从 $1.013$ 降到 $0.16/0.2 + 0.16/0.8 = 1$。KL 的这一特例也是 :numref:`subsec_mdl-dpi` 中互信息数据处理不等式的引擎。

可逆变换在两个方向上都充当信道，迫使 :eqref:`eq_mdl-f-div-dpi` 取等：每个 f-散度都对结果的重新标记或坐标的重新缩放不变。相比之下，:numref:`tab_mdl-point-mass-table` 的最后两行在重新缩放坐标轴时确实会改变。这些距离在对 $d$ 的几何敏感性上所得，正是它们在尺度不变性上所失。

## Fenchel 共轭与 Critic 界
:label:`sec_mdl-f-gan-dual`

假设我们有一个生成网络，从分布 $Q$ 产生样本，外加一个来自真实分布 $P$ 的样本数据集。这两批样本都无法直接给出 :eqref:`eq_mdl-f-div-def` 所需的密度比 $p(x)/q(x)$。我们还能仅凭样本估计 $D_f$ 吗？事实证明，我们可以只用 $P$ 与 $Q$ 下的期望来下界任何 f-散度，而这个下界把任何散度都变成了一个对抗训练目标。

### 界的推导

关键工具是 :numref:`subsec_mdl-convex-conjugate` 的凸共轭。对凸函数 $f$，其共轭定义为

$$
f^*(t) = \sup_{u}\, \big( ut - f(u) \big),
$$

于是 $-f^*(t)$ 是 $f$ 的斜率为 $t$ 的切线的纵向截距（:numref:`fig_mdl-f-gan-tangent-bound`）。对 $f(u) = u \log u$，上确界在 $\log u + 1 = t$ 处取得，给出 $f^*(t) = e^{t-1}$。由于凸函数总位于其每条切线之上，我们得到 Fenchel–Young 不等式：

$$
f(u) \geq ut - f^*(t) \quad \textrm{for all } t,
$$
:eqlabel:`eq_mdl-fenchel-young`

且当 $t$ 与 $f$ 在 $u$ 处的斜率一致，即 $t = f'(u)$ 时取等。

![凸散度函数，此处为 $f(u)=u\log u$，是其切线的上包络。斜率为 $t$ 的切线纵向截距为 $-f^*(t)$，此处即 $-e^{t-1}$。保留单条切线给出 Fenchel–Young 下界，对斜率取上确界则恢复 $f(u)$。把该不等式逐点应用于密度比即得 critic 界。](../img/mdl-it-f-gan-tangent-bound.svg)
:label:`fig_mdl-f-gan-tangent-bound`

现在把 :eqref:`eq_mdl-fenchel-young` *逐点应用于散度内部*，让斜率随 $x$ 变化。具体地，任取一个函数 $T(x)$，称为 **critic**（评判器），并代入 $u = p(x)/q(x)$ 与 $t = T(x)$。

**命题（critic 界）。** *设 $f$ 为凸且可导、$f(1) = 0$，$P \ll Q$，且 $T$ 为任何满足 $\mathbb{E}_P|T| < \infty$ 与 $\mathbb{E}_Q|f^*(T)| < \infty$ 的 critic。则*

$$
D_f(P\|Q) \;\geq\; \mathbb{E}_{x \sim P}[T(x)] - \mathbb{E}_{x \sim Q}[f^*(T(x))].
$$
:eqlabel:`eq_mdl-f-gan-bound`

*此外，右端在所有 critic 上的上确界等于 $D_f(P\|Q)$，且在 $T^\star(x) = f'\big(p(x)/q(x)\big)$ 有限之处由 $T^\star$ 取得* :cite:`Nguyen.Wainwright.Jordan.2010,Nowozin.Cseke.Tomioka.2016`。

**证明。**把 $u = p(x)/q(x)$、$t = T(x)$ 处的 :eqref:`eq_mdl-fenchel-young` 乘以 $q(x) \geq 0$：

$$
q(x)\, f\!\left(\frac{p(x)}{q(x)}\right)
\;\geq\; p(x)\, T(x) - q(x)\, f^*(T(x)).
$$

对 $x$ 求和（或积分）即得 :eqref:`eq_mdl-f-gan-bound`。由于 Fenchel–Young 在 $t = f'(u)$ 处取等，选择 $T^\star(x) = f'(p(x)/q(x))$ 使不等式在每一个 $x$ 处都成为等式，因而在期望中也如此。$\blacksquare$

:eqref:`eq_mdl-f-gan-bound` 右端的两项都是简单期望——$T$ 在真实数据上的期望与 $f^*(T)$ 在生成样本上的期望——完全不需要显式的密度。因此我们可以把 $T$ 参数化为一个神经网络，在小批量上训练它以最大化这个界。对 KL 散度，界读作 $D_{\textrm{KL}}(P\|Q) \geq \mathbb{E}_P[T] - \mathbb{E}_Q[e^{T - 1}]$，对每个 critic $T$ 成立。:citet:`Nowozin.Cseke.Tomioka.2016` 的 **f-GAN**（:eqref:`eq_mdl-f-gan-bound` 也因此被称为 f-GAN 界）把这种变分形式变成双人博弈：critic 最大化这个界以追踪散度，而生成 $Q$ 的生成器最小化它。:numref:`sec_gan_objectives` 实现并训练这样的配对。

### 原始 GAN

当我们取 $f(u) = u\log u - (u+1)\log(u+1)$ 时，:citet:`Goodfellow.Pouget-Abadie.Mirza.ea.2014` 的原始 GAN 便直接从这个框架中掉出来。其凸共轭在 $t < 0$ 时为 $f^*(t) = -\log(1 - e^t)$。若把 critic 写成判别器 $D(x) \in (0, 1)$ 的对数，即设 $T = \log D$，critic 界就变成熟悉的二元交叉熵博弈：

$$
\mathbb{E}_P[T] - \mathbb{E}_Q[f^*(T)]
= \mathbb{E}_{x \sim P}[\log D(x)] + \mathbb{E}_{x \sim Q}[\log(1 - D(x))].
$$

最优 critic $T^\star = f'(p/q) = \log\big(p/(p+q)\big)$ 对应 Bayes 最优判别器 $D^\star = p/(p + q)$。与 :numref:`tab_mdl-f-div-generators` 中的 Jensen–Shannon 散度函数 $f_{\textrm{JS}}$ 比较，我们发现 $f(u) = 2 f_{\textrm{JS}}(u) - (u - 1)\log 2 - \log 4$：Jensen–Shannon 函数的两倍，加上一个 $u - 1$ 的线性项（不改变散度）与常数 $f(1) = -\log 4$（只平移取值）。在 $D^\star$ 处，极小极大博弈因此达到 $2\,\textrm{JS}(P, Q) - \log 4$，在我们的常备对上等于 $2(0.0911) - 1.386 = -1.204$。

### 界的局限

实践中，critic 界会遇到两个局限，其中第一个可以直接度量。由于界只在 $T^\star$ 处是紧的，训练不足的 critic 报出的值低于真实散度。让我们观察 critic 在训练中如何缩小这一差距。

在我们的离散常备对上，期望就是简单的求和，critic 只不过是三个数组成的向量，每个结果一个。以 $\chi^2$ 散度为例，其 $f(u) = (u-1)^2$，共轭 $f^*(t) = t + t^2/4$，最优 critic $T^\star = 2(p/q - 1)$。（这里共轭对全体实数 $u$ 取上确界；习题 :exref:`ex_mdl-divergences-distances-derive-convex-conjugate`a 推导它并检验这在 $T^\star$ 处毫无损失。）从界为 $0$ 的 $T = 0$ 出发，以步长 $1$ 对该界做梯度上升，它关于 $T(x)$ 的导数是 $p(x) - q(x)\,\big(1 + T(x)/2\big)$。由命题，上升必须从下方爬向 $\chi^2(P\|Q) = 1.0133$。作为完整性检查，最后一行还计算了一个指向正确方向却过冲一倍的过度自信 critic $2T^\star$。

```{.python .input #divergences-distances-f-gan-bound}
def fgan_bound(T, p, q, f_star):
    """E_P[T] - E_Q[f*(T)]: a lower bound on D_f(P||Q) for any critic T."""
    return np.sum(p * T) - np.sum(q * f_star(T))

chi2_star = lambda t: t + t ** 2 / 4    # conjugate of f(u) = (u - 1)^2
exact = f_divergence(generators['chi^2'], p, q)
T, bounds = np.zeros(3), []             # untrained critic: one number per outcome
for step in range(51):
    bounds.append(fgan_bound(T, p, q, chi2_star))
    T = T + (p - q * (1 + T / 2))       # ascent step 1 along p - q f*'(T)
shown = (0, 1, 2, 5, 10, 20, 50)
print(f'exact chi^2(P||Q) = {exact:.4f}')
print('steps ' + ''.join(f'{s:8d}' for s in shown))
print('bound ' + ''.join(f'{bounds[s]:8.4f}' for s in shown))
T_star = 2 * (p / q - 1)                # the optimal critic f'(p/q)
print(f'overconfident critic 2 T*: bound = '
      f'{fgan_bound(2 * T_star, p, q, chi2_star):.4f}')
d2l.plot(np.arange(51), [bounds, [exact] * 51], 'ascent steps', 'value',
         legend=['bound', 'chi^2(P||Q)'], figsize=(4.5, 2.8))
```

五步之后，critic 认证了 $1.01$ 中的 $0.70$（约真实散度的 $70\%$）；十步后达到 $90\%$，二十步后达到 $99\%$。这个界在任何时刻都不会过冲真实值。即便是过度自信的 critic $2T^\star$ 也只报出零，与未经训练的 critic 无异。在精确期望下，任何对抗散度估计都是低估，而且这个数本身从不揭示缺了多少。当期望被有限样本平均替代时，它只在未用于训练 critic 的新鲜样本上（在期望意义上）仍是有效的下界。

梯度更新还揭示了缺失的散度藏在哪里。由于 $T(x)$ 以与 $q(x)$ 成正比的速率移动，critic 在模型样本最稀少之处学习得最慢。在我们的常备对上，那是第一个结果——密度比最大、散度大部分所在之处（习题 :exref:`ex_mdl-divergences-distances-derive-convex-conjugate`b）。

第二个局限把我们带回互不相交的支撑集，这次从 critic 的视角看。把 $T^\star = f'(p/q)$ 在形式上推广到假设 $P \ll Q$ 之外，比值在数据支撑上等于 $\infty$、在模型支撑上等于 $0$，因此 $T^\star$ 在一边取常值 $f'(\infty)$，在另一边取 $f'(0)$。由于生成器用在自身样本处求值的 critic 梯度来更新参数，在那里局部为常数的 critic 提供零梯度。生成器得不到任何告诉它往哪个方向移动的信号。

两个局限同根同源：密度比 $p/q$。有限样本从不直接交给我们 $p/q$，而一旦支撑集分离，比值就坍缩为 $0$ 或 $\infty$，抹去分布相距多远的全部痕迹。在 :numref:`sec_mdl-test-functions-transport` 中，我们将转向完全不依赖密度比的比较。

## 小结

KL 散度是一个庞大家族的成员之一：f-散度是密度比 $p/q$ 的凸函数在 $Q$ 下的平均。Jensen 不等式保证每个成员非负；当 $P$ 与 $Q$ 接近时，所有平滑成员在相差曲率 $f''(1)$ 的意义上一致；而对数据的任何后处理都不能增大任何 f-散度。选择 KL 的方向是一个建模决策：前向 KL（极大似然）伸展以覆盖每个模态，而逆向 KL（变分推断）可能锁定单个模态。在操作上，区分 $P$ 与 $Q$ 的最优单样本检验以概率 $\tfrac12(1 + \textrm{TV})$ 成功，而 Pinsker 不等式用 $\sqrt{D_{\textrm{KL}}/2}$ 约束 TV。借助凸共轭，任何 critic 仅凭在 $P$ 与 $Q$ 上的期望就能下界 $D_f$，这正是对抗训练从样本估计散度的方法。然而每个成员都共享密度比的同一盲点：在互不相交的支撑集上，$D_f$ 冻结在常数 $f(0) + f'(\infty)$，无论支撑集相距多近多远。

## 习题

1. **散度函数与参数顺序。**:numref:`tab_mdl-f-div-generators` 的每一行都是模板 :eqref:`eq_mdl-f-div-def` 中 $f$ 的一种选择。
    1. 对散度函数 $f$，定义 $f^\diamond(u) = u\, f(1/u)$。证明 $f^\diamond$ 是凸的、$f^\diamond(1) = 0$，且 $D_f(Q\|P) = D_{f^\diamond}(P\|Q)$。对 KL 函数 $u \log u$ 与 $\chi^2$ 函数 $(u - 1)^2$ 计算 $f^\diamond$，并把第二个函数定义的散度写成对 $x$ 的和。
    1. 给 $f$ 加上 $c\,(u - 1)$ 不改变散度。证明只要 $f^\diamond(u) = f(u) + c\,(u - 1)$ 对某个常数 $c$ 成立，$D_f$ 就是对称的。对 :numref:`tab_mdl-f-div-generators` 中标记为对称的各行检验该条件，并对函数 :eqref:`eq_mdl-alpha-generator` 证明 $D_{f_\alpha}(Q\|P) = D_{f_{1-\alpha}}(P\|Q)$。用这个恒等式确认 $\alpha$-散度行在"对称？"列中的条目。
    1. 用比值 $u = p/q$ 展开 :eqref:`eq_mdl-js-def`，恢复 :numref:`tab_mdl-f-div-generators` 中的 Jensen–Shannon 函数。
    1. *Rényi 散度。*对 $\alpha > 0$，$\alpha \neq 1$，定义 $D_\alpha(P\|Q) = \frac{1}{\alpha - 1} \log \sum_x p(x)^\alpha\,
       q(x)^{1-\alpha}$ :cite:`Renyi.1961`。证明 $\sum_x p^\alpha q^{1-\alpha} = 1 + \alpha(\alpha - 1)\,
       D_{f_\alpha}(P\|Q)$，且 $D_\alpha$ 是 $D_{f_\alpha}$ 的增函数。由此推出 $D_\alpha \geq 0$，且 $D_\alpha$ 满足数据处理不等式 :eqref:`eq_mdl-f-div-dpi`。求 $\lim_{\alpha \to 0} D_\alpha(P\|Q)$，并解释为什么只要 $p$ 与 $q$ 在相同的结果上为正它就是 $0$。为什么 Rényi 家族因此在 $\alpha \to 0$ 时*不*到达逆向 KL，而 $D_{f_\alpha}$ 却到达？
   :exlabel:`ex_mdl-divergences-distances-recover-kl-reverse-kl`

1. **散度中的度量。**:numref:`tab_mdl-f-div-generators` 的最后一列记录了哪些散度是度量。
    1. 从 TV 的一半 $\ell_1$ 形式证明三角不等式。
    1. 证明 Hellinger 距离 $d_{\mathrm{H}} = \sqrt{d_{\mathrm{H}}^2}$ 是向量 $\big(\sqrt{p(x)}\big)_x$ 与 $\big(\sqrt{q(x)}\big)_x$ 之间的欧几里得距离，从而 $d_{\mathrm{H}}$ 是度量。找出两个结果上的三个分布，使得 $d_{\mathrm{H}}^2$ 与 JS 都违反三角不等式。
   :exlabel:`ex_mdl-divergences-distances-prove-that-total-variation`

1. **丢弃模态的代价。**模型 $Q$ 漏掉了数据分布 $P$ 的一部分。
    1. 设 $P = (1 - w)\, Q + w R$，$0 < w < 1$，其中 $R$ 是 $Q$ 赋零概率的某个集合上的分布。把 $D_{\textrm{KL}}(P\|Q)$、$D_{\textrm{KL}}(Q\|P)$、$\textrm{TV}(P, Q)$ 与 $d_{\mathrm{H}}^2(P, Q)$ 表示为 $w$ 的函数。哪个方向的 KL 惩罚缺失的质量？当 $w \to 0$ 时这些有限的散度如何变化？
    1. 现在设 $P = w_1 \mathcal{N}(m_1, s^2) + w_2 \mathcal{N}(m_2, s^2)$，间隔 $\Delta = |m_2 - m_1|$，模型 $Q = \mathcal{N}(m_1, s^2)$ 只保留第一个成分。证明对每个 $\Delta$ 有 $D_{\textrm{KL}}(Q\|P) \leq \log(1/w_1)$，在 $\Delta \to \infty$ 的极限下取等，并把该极限与 (a) 联系起来。用这个界解释高斯拟合混合时打印的两个逆向 KL 值 $0.356$ 与 $1.202$ 奈特。
    1. 假设各成分分离良好，使得几乎每个 $x$ 至多在其中一个成分下有不可忽略的密度。证明 $D_{\textrm{KL}}(P\|Q) \approx w_2 \Delta^2 / (2 s^2)
       + w_1 \log w_1 + w_2 \log w_2$。对该实验的混合计算这个近似，并用 `kl(log_p(x), log_q(x, [-2.0, np.log(0.6)]), x)` 检验。实验在其前向 KL 列中打印了两个可作对比的值：逆向 KL 拟合处的 $5.981$ 奈特（其参数 $(-1.998, 0.603)$ 并不完全是 $(-2, 0.6)$），以及前向拟合处的 $0.558$ 奈特。
   :exlabel:`ex_mdl-divergences-distances-mode-dropping`

1. **局部二次型区域。**命题 :eqref:`eq_mdl-f-div-local` 给出了 $D_f$ 与 $\tfrac12 f''(1)\, \chi^2$ 之间间隙的界。
    1. :numref:`sec_mdl-information_theory` 的习题 :exref:`ex_mdl-information-theory-gaussian-kl`b 求出了高斯 KL 散度两个方向首次出现差异的阶。KL 与逆向 KL 函数的哪条性质解释了这个阶？把证明中的 Taylor 展开再多带一项，证明局部二次实验打印的比值为 $1 + c\, t\, f'''(1)/f''(1) + O(t^2)$，其中 $c = \mathbb{E}_Q[(u - 1)^3] / \big(3 \chi^2(P\|Q)\big)$，对常备对约为 $0.49$。对四个函数计算 $f'''(1)/f''(1)$。为什么逆向 KL 在 $t = 0.01$ 处的差值是 KL 的两倍，而平方 Hellinger 与 JS 在那里打印相同的值？
    1. 全变差函数 $\tfrac{1}{2}|u - 1|$ 在 $1$ 处没有二阶导数。设 $P_t = Q + t\,(P - Q)$，$t \in (0, 1]$。$\textrm{TV}(P_t, Q)$ 与 $\chi^2(P_t\|Q)$ 如何随 $t$ 缩放？由此解释为什么 Pinsker 不等式 :eqref:`eq_mdl-pinsker` 用 KL 的平方根而非 KL 的倍数来约束 TV。
    1. 设 $P$ 与 $Q$ 为正面概率分别为 $b$ 与 $b + \delta$ 的硬币。用命题证明 $D_{\textrm{KL}}(P\|Q) = \delta^2 / \big(2 b (1 - b)\big) + O(\delta^3)$。:numref:`sec_mdl-coding-compression` 的习题 :exref:`ex_mdl-information-theory-two-part-coin`a 直接从 Bernoulli KL 散度得到了同样的展开。因子 $1/\big(b(1-b)\big)$ 是这枚硬币的 Fisher 信息（:numref:`sec_mdl-maximum_likelihood`）。求 $\textrm{TV}/\sqrt{D_{\textrm{KL}}/2}$ 在 $\delta \to 0$ 时的极限，以及在此极限下 Pinsker 不等式为紧的 $b$ 值。Pinsker 不等式之后的硬币实验取 $b = \tfrac{1}{2}$，在 $\delta = 10^{-3}$ 处打印比值 $0.999999$。为什么比值以 $\delta^2$ 而非 $\delta$ 的速率趋近 $1$？
   :exlabel:`ex_mdl-divergences-distances-sharpness-pinsker-coins-biases`

1. **Hellinger 界与检验。** ● 一旦 $D_{\textrm{KL}} > 2$，Pinsker 不等式就变得空泛。设 $\textrm{BC}(P, Q) = \sum_x \sqrt{p(x) q(x)} = 1 - \tfrac{1}{2} d_{\mathrm{H}}^2(P, Q)$ 为 Bhattacharyya 系数。
    1. 利用 $|p - q| = |\sqrt{p} - \sqrt{q}|\,(\sqrt{p} + \sqrt{q})$，证明 $\tfrac{1}{2} d_{\mathrm{H}}^2(P, Q) \leq \textrm{TV}(P, Q)$。
    1. 用 :numref:`sec_mdl-geometry-linear-algebraic-ops` 的 Cauchy–Schwarz 不等式证明 $\textrm{TV}(P, Q) \leq d_{\mathrm{H}}(P, Q) \sqrt{1 - \tfrac{1}{4} d_{\mathrm{H}}^2(P, Q)}$，并把该界改写为 $\textrm{TV}^2 \leq 1 - \textrm{BC}^2$。
    1. 用 Jensen 不等式证明 $\textrm{BC}(P, Q) \geq e^{-D_{\textrm{KL}}(P\|Q)/2}$，并由此得到 Bretagnolle–Huber 不等式 $\textrm{TV}(P, Q) \leq \sqrt{1 - e^{-D_{\textrm{KL}}(P\|Q)}}$ :cite:`Bretagnolle.Huber.1978,Canonne.2022`。对哪些 $D_{\textrm{KL}}$ 的取值它比 :eqref:`eq_mdl-pinsker` 更紧？
    1. 一个检验看到 $n$ 个独立样本，全部来自 $P$ 或全部来自 $Q$，两种情形各以概率 $\tfrac{1}{2}$ 出现。结合 (c) 与 :numref:`subsec_mdl-kl-chain-rule` 中 KL 对独立样本的可加性，证明每个检验的出错概率至少为 $\tfrac{1}{4} e^{-n D_{\textrm{KL}}(P\|Q)}$。出错概率至多 $\eta$ 需要多少样本？为什么 Pinsker 不等式给不出这类界？
   :exlabel:`ex_mdl-divergences-distances-hellinger-bretagnolle-huber`

1. **共轭与 critic。**critic 界 :eqref:`eq_mdl-f-gan-bound` 需要散度函数的共轭 $f^*$。
    1. 推导 $\chi^2$ 函数 $f(u) = (u - 1)^2$ 在 $u \in \mathbb{R}$ 上取上确界的共轭 $f^*(t) = t + t^2/4$，及其最优 critic $T^\star = 2(p/q - 1)$。在该函数的定义域 $u \in (0, \infty)$ 上重做此计算，证明上确界在 $t \geq -2$ 时为 $t + t^2/4$，在 $t \leq -2$ 时为 $-1$。
    1. 使用 $\mathbb{R}$-共轭。证明对每个 critic $T$，$\chi^2(P\|Q)$ 与该界之间的间隙等于 $\tfrac{1}{4} \mathbb{E}_Q\big[(T - T^\star)^2\big]$。由此推出缩放后的 critic $T = c\,T^\star$ 认证 $\chi^2(P\|Q)\,(2c - c^2)$，这解释了实验为 $2T^\star$ 打印的值。证明实验的一次上升步把 $T(x) - T^\star(x)$ 乘以 $1 - q(x)/2$。常备对的哪个结果解释了十步之后间隙的大部分？为什么？对哪些步长上升收敛？
    1. 计算全变差函数 $f(u) = \tfrac{1}{2}|u - 1|$ 在 $u \in (0, \infty)$ 上的共轭。证明取值于 $[-\tfrac{1}{2}, \tfrac{1}{2}]$ 的 critic 足以最大化该界，并得出 $\textrm{TV}(P, Q) = \sup_g \big(\mathbb{E}_P[g] - \mathbb{E}_Q[g]\big)$，其中上确界取遍所有 $|g| \leq \tfrac{1}{2}$ 的函数 $g$——这正是 :numref:`sec_mdl-ipm-mmd` 研究的那类上确界。哪个 $g$ 取得它？
   :exlabel:`ex_mdl-divergences-distances-derive-convex-conjugate`

[讨论](https://d2l.discourse.group/t/36835)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §37.3]{.kicker}

f-散度与变分对偶<br>**density ratios · forward vs. reverse KL · total variation · Pinsker's inequality · Fenchel duality · f-GAN**
:::
:::

::: {.slide title="为何支撑集互不相交会击穿基于密度比的损失"}
[Motivation: The Point-Mass Diagnostic]{.kicker}

::: {.cols .vc}
::: {.col}
比较两个相距 $d > 0$ 的点质量 $P = \delta_0$ 与 $Q = \delta_d$：

- **冻结的 f-散度（$u = p/q$）：**对每个 $d > 0$，$D_{\textrm{KL}} = \infty$、$\textrm{JS} = \log 2 \approx 0.693$、$\textrm{TV} = 1.000$，对把 $Q$ 拉向 $P$ 提供**零梯度**。
- **几何感知的度量：**RBF $\textrm{MMD}^2 = 2(1 - e^{-d^2/(2\ell^2)})$ 提供局部梯度，Wasserstein $W_1(\delta_0, \delta_d) = |d|$ 在所有距离上提供单位梯度 $\pm 1$。
:::

::: {.col .fig .big}
@fig:ch37-info-disjoint-point-masses
:::
:::
:::

::: {.slide title="在代码中验证点质量诊断"}
[Five Comparisons on Disjoint Atoms]{.kicker}

把 $\delta_0$ 与 $\delta_d$ 表示为原子 $\{0, d\}$ 上的概率向量 $(1, 0)$ 与 $(0, 1)$，直接复现该表：

@!mdl-divergences-distances-divergences-and-distances-between-distributions-1

- 本节研究密度比家族（**f-散度**）以回答三个问题：(1) 前向与逆向 KL 在错误设定的模型上有何不同，(2) 全变差与 Pinsker 不等式为统计检测器提供什么保证，(3) 凸对偶如何通过 critic 网络从样本估计任何 $D_f$。
:::

::: {.slide title="散度与真正的概率度量"}
[Mathematical Foundations]{.kicker}

::: {.cols .vc}
::: {.col}
- **散度公理：**$D(P, Q) \ge 0$ 且 $D(P, Q) = 0 \iff P = Q$。
- **真度量公理：**还要求对称性 $D(P, Q) = D(Q, P)$ 与三角不等式 $D(P, R) \le D(P, Q) + D(Q, R)$（TV、$d_{\mathrm{H}}$、$\sqrt{\textrm{JS}}$、MMD、$W_1, W_2$ 满足）。
- **为何 KL 不是度量：**不对称（$\mathcal{N}(0,1)$ 对 $\mathcal{N}(0,4)$ 时 $0.318 \neq 0.807$），且表现得像*平方*距离 $\tfrac12(\mu_1 - \mu_2)^2$，违反三角不等式（$2 > \tfrac12 + \tfrac12$）。
:::

::: {.col .fig .big}
@fig:ch37-info-divergence-vs-metric
:::
:::
:::

::: {.slide title="f-散度模板与非负性"}
[Unifying Density-Ratio Divergences]{.kicker}

把 KL 散度改写为 $\mathbb{E}_{x \sim Q}[u(x)\log u(x)]$，其中 $u(x) = p(x)/q(x)$ 为密度比，便揭示出一个通用模板：把 $u \log u$ 换成任何满足 $f(1) = 0$ 的凸函数 $f : (0, \infty) \to \mathbb{R}$（假设 $P \ll Q$）：

$$D_f(P \| Q) = \mathbb{E}_{x \sim Q}\!\left[f\!\left(\frac{p(x)}{q(x)}\right)\right]$$

- **一行证明非负性（Jensen 不等式）：**由于密度比在 $Q$ 下平均为 $1$（$\mathbb{E}_Q[u] = \sum_x q(x)\frac{p(x)}{q(x)} = \sum_x p(x) = 1$），$f$ 的凸性立即给出：
  $$D_f(P \| Q) = \mathbb{E}_Q[f(u)] \ge f(\mathbb{E}_Q[u]) = f(1) = 0$$
- **严格正性与仿射不变性：**若 $f$ 在 $u = 1$ 处严格凸（对所有 $u \neq 1$ 有 $f(u) > c(u-1)$），则 $D_f(P \| Q) = 0 \iff$ 处处 $u(x) = 1$（$P = Q$）。此外，给 $f(u)$ 加上 $c(u - 1)$ 不改变任何散度，因为 $\mathbb{E}_Q[c(u - 1)] = 0$。
:::

::: {.slide title="常见散度函数及其性质"}
[The f-Divergence Catalog]{.kicker}

::: {.cols .vc}
::: {.col}
- **不对称的生成函数：**前向 KL（$u\log u$，$f''(1)=1$）、逆向 KL（$-\log u$，$f''(1)=1$）、Pearson $\chi^2$（$(u-1)^2$，$f''(1)=2$）。
- **对称且为度量的生成函数：**平方 Hellinger（$(\sqrt{u}-1)^2$，$f''(1)=1/2$）、Jensen–Shannon（$f''(1)=1/4$，$\sqrt{\textrm{JS}} \le \sqrt{\log 2}$）、全变差（$\tfrac12|u-1|$，在 $u=1$ 处为 V 形角点）。
:::

::: {.col .fig .big}
@fig:ch37-info-f-divergence-catalog
:::
:::
:::

::: {.slide title="散度生成函数在 u = 1 附近的几何"}
[Comparing Penalty Shapes]{.kicker}

把每个平滑生成函数平移 $f'(1)(u - 1)$，使所有曲线在 $u = 1$ 处与零相切，可看出它们局部一致、尾部各异：

::: {.cols .vc}
::: {.col}
- **在 $u = 1$ 附近（局部一致）：**每条平滑曲线都是抛物线 $\tfrac12 f''(1)(u - 1)^2$，而全变差有一个 V 形角点。
- **当 $u \to 0$（$p \ll q$，模型把质量放到空白区域）：**逆向 KL（$-\log u$）发散到 $+\infty$，重重惩罚虚假的模型模态。
- **当 $u \to \infty$（$p \gg q$，模型漏掉数据）：**前向 KL（$u \log u$）与 $\chi^2$（$(u-1)^2$）超线性增长，而 TV 与 JS 只线性增长。
:::

::: {.col .fig}
@fig:mdl-it-f-div-generators
:::
:::
:::

::: {.slide title="边界规则：为何支撑集互不相交会冻结 D_f"}
[Singular Measures & Disjoint Supports]{.kicker}

当 $P$ 与 $Q$ 把质量放在对方为零的区域时，$D_f(P \| Q)$ 会怎样？

- **在 $p = 0$ 与 $q = 0$ 处的边界极限：**
  - 在 $p(x) = 0 < q(x)$（$u = 0$）处，贡献为 $q(x)\,f(0)$，其中 $f(0) = \lim_{u \downarrow 0} f(u)$。
  - 在 $q(x) = 0 < p(x)$（$u \to \infty$）处，取 $\lim_{q \downarrow 0} q\,f(p/q) = p \lim_{t \to \infty} f(t)/t$ 给出 $p(x)\,f'(\infty)$，其中 $f'(\infty) = \lim_{t \to \infty} f(t)/t$。
- **互不相交点质量上的普适常数（$d \neq 0$）：**在 $x = 0$（$p=1, q=0$）与 $x = d$（$p=0, q=1$）处：
  $$D_f(\delta_0 \| \delta_d) = f(0) + f'(\infty) \quad \text{for every } d \neq 0$$
  - **前向 KL（$u\log u$）：**$f(0) = 0$，$f'(\infty) = \infty$ $\implies$ $D_{\textrm{KL}}(\delta_0 \| \delta_d) = \infty$。
  - **Jensen–Shannon：**$f(0) = \tfrac12\log 2$，$f'(\infty) = \tfrac12\log 2$ $\implies$ $\textrm{JS}(\delta_0, \delta_d) = \log 2$。
  - **全变差（$\tfrac12|u-1|$）：**$f(0) = \tfrac12$，$f'(\infty) = \tfrac12$ $\implies$ $\textrm{TV}(\delta_0, \delta_d) = 1$。
:::

::: {.slide title="在常备对上计算六个 f-散度"}
[Numerical Comparison]{.kicker}

在 $P = (0.6, 0.3, 0.1)$ 与 $Q = (0.2, 0.5, 0.3)$ 上，六个散度跨越一个数量级（$0.091$ 到 $1.013$），但用 $2/f''(1)$ 重标度后，$2\,\textrm{KL} = 0.79$、$4\,d_{\mathrm{H}}^2 = 0.74$、$8\,\textrm{JS} = 0.73$ 几乎重合：

@!divergences-distances-f-table
:::

::: {.slide title="局部二次定理：所有平滑 D_f 一致"}
[Second-Order Taylor Expansion]{.kicker}

::: {.cols .vc}
::: {.col}
在 $u = 1$ 附近展开 $f(u)$ 并取 $\mathbb{E}_Q$，一阶项被消去：$f'(1)\mathbb{E}_Q[u - 1] = 0$：

$$D_f(P \| Q) \approx \frac{f''(1)}{2}\,\chi^2(P \| Q)$$

- **普适的局部几何：**在 $P = Q$ 附近，$2\,\textrm{KL} \approx 4\,d_{\mathrm{H}}^2 \approx 8\,\textrm{JS} \approx \chi^2$。
- **Fisher 信息度量：**对 $q_{\boldsymbol{\theta}+\mathbf{h}}$ 对 $q_{\boldsymbol{\theta}}$，$D_f(q_{\boldsymbol{\theta}+\mathbf{h}} \| q_{\boldsymbol{\theta}}) \approx \tfrac12 f''(1)\mathbf{h}^\top\mathbf{I}(\boldsymbol{\theta})\mathbf{h}$。
:::

::: {.col .fig}
@fig:ch37-info-local-chi2-collapse
:::
:::
:::

::: {.slide title="在代码中验证局部二次收敛"}
[Asymptotic Agreement]{.kicker}

让 $P_t = Q + t(P - Q)$ 向 $Q$ 滑动会把 $r$ 缩放为 $2t$；当 $t$ 从 $0.1$ 降到 $0.01$（缩小十倍）时，$D_f(P_t \| Q)$ 与 $\tfrac12 f''(1)\chi^2(P_t \| Q)$ 的相对差距也缩小十倍，降到 $< 1\%$：

@!mdl-divergences-distances-the-local-quadratic
:::

::: {.slide title="前向对逆向 KL：覆盖模态对寻找模态"}
[Asymmetry as a Modeling Choice]{.kicker}

::: {.cols .vc}
::: {.col}
- **前向 KL $D_{\textrm{KL}}(P \| Q_{\boldsymbol{\theta}})$（避零 / 覆盖模态）：**当 $q_{\boldsymbol{\theta}}(x) \to 0$ 出现在数据上时发散（$f'(\infty) = \infty$），伸展到覆盖 $P$ 的所有模态（极大似然）。
- **逆向 KL $D_{\textrm{KL}}(Q_{\boldsymbol{\theta}} \| P)$（逼零 / 寻找模态）：**当 $p(x) \to 0$ 出现在模型样本上时发散（$f(0) = \infty$），以 $-\log w_k$ 的代价锁定 $P$ 的单个模态（变分推断、RLHF）。
:::

::: {.col .fig .big}
@fig:ch37-info-forward-vs-reverse-kl
:::
:::
:::

::: {.slide title="用单个高斯拟合双峰混合"}
[Misspecified Model Behavior]{.kicker}

考虑把 $Q_{\boldsymbol{\theta}} = \mathcal{N}(\mu, \sigma^2)$ 拟合到不对称的双峰混合 $P = 0.7\,\mathcal{N}(-2, 0.6^2) + 0.3\,\mathcal{N}(2, 0.6^2)$：

- **精确的前向 KL 拟合（矩匹配）：**最小化 $D_{\textrm{KL}}(P \| \mathcal{N}(\mu, \sigma^2))$ 匹配 $P$ 的均值与方差：
  $$\mu^* = 0.7(-2) + 0.3(2) = -0.800, \qquad (\sigma^*)^2 = 0.6^2 + 0.7(0.3)(-2 - 2)^2 = 3.72 \implies \sigma^* = 1.929$$
- **逆向 KL 的局部最小（丢模态）：**若 $Q_{\boldsymbol{\theta}}$ 匹配携带混合权重 $w_k$ 的单个成分 $\mathcal{N}(\mu_k, 0.6^2)$，则在该模态上 $p(x) \approx w_k q_{\boldsymbol{\theta}}(x)$，于是：
  $$D_{\textrm{KL}}(Q_{\boldsymbol{\theta}} \| P) \approx \mathbb{E}_{Q_{\boldsymbol{\theta}}}\!\left[\log\frac{q_{\boldsymbol{\theta}}(x)}{w_k q_{\boldsymbol{\theta}}(x)}\right] = \log\frac{1}{w_k}$$
  - 锁定 $70\%$ 模态（$\mu \approx -2, \sigma \approx 0.6$）的代价是 $\ln(1/0.7) \approx 0.357\text{ nats}$；锁定 $30\%$ 模态（$\mu \approx +2$）的代价是 $\ln(1/0.3) \approx 1.204\text{ nats}$。
:::

::: {.slide title="可视化覆盖模态与寻找模态的拟合"}
[Numerical Optimization Demo]{.kicker}

注意逆向 KL 把目标标准差低估了 $>3\times$（$\sigma = 0.603$ 对 $1.929$），并收敛到离初始化更近的那个模态：

@!divergences-distances-fwd-rev-kl
:::

::: {.slide title="全变差与最优单样本检验"}
[Operational Meaning of TV]{.kicker}

$\textrm{TV}(P, Q) = 0.4$ 的全变差距离在物理上究竟保证什么？

::: {.cols .vc}
::: {.col}
- **最坏情况的事件差：**
  $$\textrm{TV}(P, Q) = \frac{1}{2}\sum_x |p(x) - q(x)| = \sup_{A} |P(A) - Q(A)|$$
- **最优区分事件：**上确界由 $A^\star = \{x : p(x) > q(x)\}$ 取得，因为 $p - q$ 的正负波瓣面积相等。
- **假设检验的上限：**给定一个以相等概率来自 $P$ 或 $Q$ 的抽样，*任何*检测器（GAN 判别器或 AI 文本检测器）的成功概率至多为 $\tfrac12(1 + \textrm{TV}(P, Q))$。
:::

::: {.col .fig}
@fig:mdl-it-tv-area
:::
:::
:::

::: {.slide title="Pinsker 不等式：用 KL 约束 TV"}
[Two-Step Proof via Log-Sum]{.kicker}

::: {.cols .vc}
::: {.col}
**Pinsker 不等式**用对数概率散度约束最坏情况的事件偏移：

$$\textrm{TV}(P, Q) \le \sqrt{\tfrac12 D_{\textrm{KL}}(P \| Q)}$$

- **第 1 步（粗化为 $A^\star = \{p > q\}$）：**令 $a = P(A^\star), b = Q(A^\star)$（$a - b = \textrm{TV}$），数据处理给出 $D_{\textrm{KL}}(P \| Q) \ge D_{\textrm{KL}}(\textrm{Ber}(a) \| \textrm{Ber}(b))$。
- **第 2 步（Bernoulli 曲率 $\ge 4$）：**$\frac{d^2}{da^2}D_{\textrm{KL}}(\textrm{Ber}(a)\|\textrm{Ber}(b)) = \frac{1}{a(1-a)} \ge 4 \implies D_{\textrm{KL}} \ge 2(a - b)^2$。
:::

::: {.col .fig}
@fig:ch37-info-pinsker-coarsening-proof
:::
:::
:::

::: {.slide title="Pinsker 不等式的紧性与局限"}
[Monte Carlo Verification]{.kicker}

在 $10{,}000$ 个随机的五结果分布对上，$\textrm{TV}/\sqrt{\textrm{KL}/2}$ 的中位数约为 $0.78$且从不超过 $1$，而几乎公平的硬币（$\delta \to 0$）证明常数 $\tfrac12$ 无法改进：

@!divergences-distances-pinsker
:::

::: {.slide title="f-散度的数据处理不等式"}
[Monotonicity Under Channels]{.kicker}

特征提取器、量化器或随机化变换，能让两个分布 $P$ 与 $Q$ 更容易区分吗？

- **马尔可夫信道变换：**设 $\kappa(y \mid x)$ 为任何把 $x \mapsto y$ 的转移核，产生输出分布 $(P\kappa)(y) = \sum_x \kappa(y \mid x)p(x)$ 与 $(Q\kappa)(y) = \sum_x \kappa(y \mid x)q(x)$。
- **普适收缩定理：**对每个输出 $y$ 在后验权重 $\frac{\kappa(y \mid x)q(x)}{(Q\kappa)(y)}$ 下应用 Jensen 不等式，可证明对*每一个* f-散度：
  $$D_f(P\kappa \,\|\, Q\kappa) \le D_f(P \| Q)$$
- **对深度学习的两个关键推论：**
  1. 在提取特征 $\phi(x)$ 上度量的任何散度都是原始空间散度 $D_f(P \| Q)$ 的*下界*。
  2. 任何可逆变换 $\phi$ 在两个方向上都充当信道，迫使 $D_f(\phi_\# P \| \phi_\# Q) = D_f(P \| Q)$（**坐标尺度不变性**）。
:::

::: {.slide title="Legendre–Fenchel 共轭与切线界"}
[Convex Duality Foundations]{.kicker}

当只有 $P$ 与 $Q$ 的样本、无法计算 $p(x)/q(x)$ 时，如何估计 $D_f(P \| Q)$？

::: {.cols .vc}
::: {.col}
- **凸共轭：**每个凸函数 $f(u)$ 都是其斜率为 $t$、截距为 $-f^*(t)$ 的切线的上包络：
  $$f^*(t) = \sup_{u}\big(ut - f(u)\big)$$
- **Fenchel–Young 不等式：**对每个 $u$ 与斜率 $t$：
  $$f(u) \ge ut - f^*(t)$$
  在 $t = f'(u)$ 处取等。
- **例子：**$f(u) = u\log u$ $\implies$ $f^*(t) = e^{t-1}$；$f(u) = (u-1)^2$ $\implies$ $f^*(t) = t + t^2/4$。
:::

::: {.col .fig}
@fig:mdl-it-f-gan-tangent-bound
:::
:::
:::

::: {.slide title="变分 critic 界与 f-GAN 训练"}
[Estimating Divergences from Samples]{.kicker}

::: {.cols .vc}
::: {.col}
应用 $f(p/q) \ge (p/q)T(x) - f^*(T(x))$ 并在 $Q$ 下取平均，未知的密度比便被消去：

$$D_f(P \| Q) \ge \mathbb{E}_{x \sim P}[T(x)] - \mathbb{E}_{x \sim Q}\big[f^*(T(x))\big]$$

- **最优 critic：**在 $T^\star(x) = f'(p(x)/q(x))$ 处取等（KL 为 $1 + \log(p/q)$；$\chi^2$ 为 $2(p/q - 1)$）。
- **原始 GAN：**$T(x) = \log D(x)$ 与 $-f^*(T) = \log(1 - D(x))$ 恢复 $2\,\textrm{JS}(P, Q) - \log 4$。
:::

::: {.col .fig}
@fig:ch37-info-fgan-variational-game
:::
:::
:::

::: {.slide title="把原始 GAN 恢复为 JS 对偶"}
[Binary Cross-Entropy Discriminator]{.kicker}

Goodfellow 等人（2014）的原始 GAN 目标是 f-GAN critic 界的特例：

- **1. 选定生成函数与共轭：**取 $f(u) = u\log u - (u+1)\log(u+1)$，其在 $t < 0$ 上的共轭为 $f^*(t) = -\log(1 - e^t)$。
- **2. 用 sigmoid 判别器 $D(x) \in (0, 1)$ 参数化 critic：**设 $T(x) = \log D(x)$，把 $-f^*(T(x))$ 变成 $\log(1 - D(x))$，得到二元交叉熵博弈：
  $$\mathbb{E}_{x \sim P}[T(x)] - \mathbb{E}_{x \sim Q}[f^*(T(x))] = \mathbb{E}_{x \sim P}[\log D(x)] + \mathbb{E}_{x \sim Q}[\log(1 - D(x))]$$
- **3. 最优判别器与 JS 值：**设 $T^\star(x) = f'(p/q) = \log\frac{p(x)}{p(x)+q(x)}$ 给出 Bayes 最优判别器 $D^\star(x) = \frac{p(x)}{p(x)+q(x)}$。由于 $f(u) = 2f_{\textrm{JS}}(u) - (u-1)\log 2 - \log 4$，在 $D^\star$ 处的值恰为 $2\,\textrm{JS}(P, Q) - \log 4$。
:::

::: {.slide title="对抗 critic 界的实践陷阱"}
[Underestimation & Vanishing Gradients]{.kicker}

在 $P = (0.6, 0.3, 0.1)$ 对 $Q = (0.2, 0.5, 0.3)$（$\chi^2 = 1.0133$）上以梯度上升训练 $\chi^2$ critic，暴露了变分界的两个结构性局限：

@!divergences-distances-f-gan-bound
:::

::: {.slide title="对抗 critic 界的实践陷阱（续）"}
[Underestimation & Vanishing Gradients]{.kicker}

- **向下偏倚与支撑集不相交时的饱和：**任何次优 critic（$T \neq T^\star$，包括 $2T^\star$）都把 $D_f$ 低估 $\tfrac14\mathbb{E}_Q[(T - T^\star)^2]$；在支撑集互不相交时，$T^\star$ 是常数（数据上为 $f'(\infty)$，模型样本上为 $f'(0)$），给生成器零梯度。
:::

::: {.slide title="概念自检：f-散度、Pinsker 与 critic"}
[Check Your Understanding]{.kicker}

动手完成这三个计算：

1. **手算：**对 $P = (0.6, 0.3, 0.1)$ 与 $Q = (0.2, 0.5, 0.3)$，计算 $\textrm{TV}(P, Q)$ 与 Pearson 的 $\chi^2(P \| Q)$。哪个结果主导 $\chi^2(P \| Q)$？为什么？
2. **AI 文本检测器的上限：**设人类文本 $P$ 与 LLM 文本 $Q$ 满足 $D_{\textrm{KL}}(P \| Q) = 0.02\text{ nats}$。任何单样本检测器在 $50/50$ 混合上能达到的最高准确率是多少？把文本通过特征提取器有帮助吗？
3. **解读 critic 分数：**用 $\chi^2$ 共轭 $f^*(t) = t + t^2/4$ 训练的 critic 在新鲜的留出测试集上报告 $\mathbb{E}_P[T] - \mathbb{E}_Q[f^*(T)] = 0.70$。关于真实的 $\chi^2(P \| Q)$ 你能得出什么结论？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **TV 与 $\chi^2$：**$\textrm{TV} = \tfrac12(0.4 + 0.2 + 0.2) = 0.40$（在 $A^\star = \{1\}$ 上取得）。$\chi^2 = \frac{0.4^2}{0.2} + \frac{0.2^2}{0.5} + \frac{0.2^2}{0.3} = 0.80 + 0.08 + 0.133 = 1.0133$；结果 $1$ 贡献 $0.80$，因为 $\chi^2$ 除以 $q_1 = 0.2$。
2. **检测器上限：**由 Pinsker，$\textrm{TV}(P, Q) \le \sqrt{0.02/2} = 0.10$，故最高准确率为 $\tfrac12(1 + \textrm{TV}) \le 55\%$。由数据处理，任何特征提取器都不能增大 $D_{\textrm{KL}}$ 或 $\textrm{TV}$。
3. **critic 界：**在新鲜样本上，期望意义下 $\chi^2(P \| Q) \ge 0.70$——这是一个被认证的下界，但当 $T \neq T^\star$ 时它可能大得多（如上升第 5 步时真值为 $1.0133$）。
:::
:::

::: {.slide title="小结：f-散度家族与对偶"}
[Key Takeaways]{.kicker}

| 概念 / 工具 | 数学形式 | 关键性质 / 定理 | 深度学习中的角色与告诫 |
|:--|:---|:---|:---|
| **f-散度** | $D_f(P \| Q) = \mathbb{E}_Q[f(p/q)]$ | 由 Jensen 知 $D_f \ge 0$；局部上 $D_f \approx \tfrac12 f''(1)\chi^2$ | 统一 KL、逆向 KL、$\chi^2$、Hellinger、TV、JS；在互不相交的支撑集上冻结于 $f(0)+f'(\infty)$ |
| **前向对逆向 KL** | $\mathbb{E}_P[\log(p/q)]$ 对 $\mathbb{E}_Q[\log(q/p)]$ | $f'(\infty) = \infty$（前向）对 $f(0) = \infty$（逆向） | 前向 KL（MLE）覆盖所有模态；逆向 KL（VI）锁定单个模态并低估方差 |
| **全变差（TV）** | $\tfrac12\|p-q\|_1 = \sup_A |P(A)-Q(A)|$ | 最优单样本检验准确率为 $\tfrac12(1 + \textrm{TV})$ | $[0, 1]$ 中的真度量；在互不相交的支撑集上饱和于 $1$ |
| **Pinsker 不等式** | $\textrm{TV}(P, Q) \le \sqrt{\tfrac12 D_{\textrm{KL}}(P \| Q)}$ | $P \to Q$时常数 $1/2$ 锐利；无逆命题 | 把 KL 信任区域（PPO）转化为最坏情况的事件界 |
| **数据处理** | $D_f(P\kappa \| Q\kappa) \le D_f(P \| Q)$ | 在任何信道 $\kappa(y \mid x)$ 下收缩 | 特征散度是输入散度的下界；尺度不变性 |
| **Fenchel critic 界** | $D_f(P \| Q) \ge \mathbb{E}_P[T] - \mathbb{E}_Q[f^*(T)]$ | 在 $T^\star = f'(p/q)$ 处紧；GAN 为 $2\,\textrm{JS} - \log 4$ | 支持仅用样本的对抗训练（f-GAN），但对不完美的 $T$ 偏低 |
:::

