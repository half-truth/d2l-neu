# 测试函数与传输
:label:`sec_mdl-test-functions-transport`

一个模型的采样结果若与数据毫不相干，那么 f-散度就让它学不到任何东西：在互不相交的支持集上，该族中的每个散度都退化为常数（:numref:`sec_mdl-f-divergences`），而常数的梯度为零。这一诊断来自一个极端例子：两个点质量。真实的分布通常是有延展的：两个高斯分布在处处重叠，因为它们的尾部永远不会降到零。那么一点点重叠能让梯度恢复吗？f-散度还给我们留下了一个实践上的负担：由于它们依赖于原始样本无法提供的密度比 $p/q$，我们不得不训练一个 critic 网络来估计散度（:numref:`sec_mdl-f-gan-dual`）。我们能否仅凭样本比较两个分布，完全不借助 critic？

为了用数字回答第一个问题，设数据分布为 $P = \mathcal{N}(0, 1)$，模型为 $Q = \mathcal{N}(d, 1)$，即同一钟形曲线平移 $d$ 个标准差，其中 $d$ 是模型的唯一参数。下面，在导入所需的库之后，我们在这一对分布上评估 :numref:`tab_mdl-point-mass-table` 中的五种比较及其关于 $d$ 的斜率，后者正是模型在训练中会收到的梯度。代码中用到的公式已在前一节和本节中推导；现在只需关注打印出来的数字，我们将其称为开篇表。

```{.python .input #mdl-test-functions-transport-test-functions-and-transport-1}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #mdl-test-functions-transport-test-functions-and-transport-1}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #mdl-test-functions-transport-test-functions-and-transport-1}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #mdl-test-functions-transport-test-functions-and-transport-1}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #mdl-test-functions-transport-test-functions-and-transport-2}
from scipy import optimize
from scipy.stats import norm
```

```{.python .input #mdl-test-functions-transport-test-functions-and-transport-3}
def js(d, x=np.linspace(-12, 20, 6401)):
    """JS divergence of N(0, 1) and N(d, 1) by quadrature on the grid x."""
    log_p, log_q = norm.logpdf(x), norm.logpdf(x, loc=d)
    log_m = np.logaddexp(log_p, log_q) - math.log(2)    # log of the mixture
    terms = np.exp(log_p) * (log_p - log_m) + np.exp(log_q) * (log_q - log_m)
    return terms.sum() * (x[1] - x[0]) / 2

comparisons = {                       # N(0, 1) against N(d, 1), RBF ell = 1
    'KL': lambda d: d ** 2 / 2,
    'JS': js,
    'TV': lambda d: 2 * norm.cdf(d / 2) - 1,
    'MMD^2': lambda d: 2 / math.sqrt(3) * (1 - math.exp(-d ** 2 / 6)),
    'W1': lambda d: d}
h = 1e-3                              # step of the central difference
print('   d' + ''.join(f'{name:>8s} {"slope":>7s}' for name in comparisons))
for d in (0.5, 1.0, 2.0, 4.0, 8.0):
    print(f'{d:4.1f}' + ''.join(
        f'{f(d):8.3f} {(f(d + h) - f(d - h)) / (2 * h):7.1e}'
        for f in comparisons.values()))
```

当两个高斯分布相距半个标准差时，五个斜率都落在 $0.1$ 与 $1$ 之间，因此这些目标函数中的任何一个都能有效训练模型。然而到 $d = 8$ 时，Jensen--Shannon 散度已饱和于 $0.693$，总变差饱和于 $1.000$（与互不相交的点质量情形相同的常数 $\log 2$ 和 $1$），且两个斜率都降至约 $10^{-4}$。重叠的尾部救不了它们。KL 散度的斜率仍然健康、等于 $d$ 本身，但那只是因为高斯模型对每个数据点都赋予正密度；一个采样落在低维曲面上的隐式生成器并没有这样的密度。剩下的是那两个对点质量仍能给出信息的度量。$\textrm{MMD}^2$ 起初增长，但到 $d = 8$ 就停滞了，达到 $1.155$、斜率低于 $10^{-4}$。只有 $W_1$ 保持线性，在每个间隔上都等于 $d$、斜率为 $1$。

MMD 与 $W_1$ 都不依赖密度比 $p/q$。MMD 比较的是 $P$ 与 $Q$ 如何对一类函数取*平均*：平均值可以直接由样本估计，而函数类的选择决定了两个分布相距多远时仍能产生有用的信号。$W_1$ 则始于一个几何问题：要把一个分布重整成另一个，概率质量必须移动多远？出人意料的是，它同样是一种平均值的比较。两个结果组织起本节余下的内容。在固定的特征集上，平均值的比较具有闭式解，无需训练辅助网络。同时，移动质量的最小成本等于在斜率至多为 $1$ 的函数上平均值之差的最大值，这正是 Wasserstein GAN 背后的对偶性（:numref:`sec_gan_objectives`）。通篇以 $P$ 记数据、$Q$ 记模型，并在实数线上使用具体例子。

## 积分概率度量与 MMD
:label:`sec_mdl-ipm-mmd`

### 检验函数类

总变差是一个真正的度量，但它在开篇表中仍然变得平坦。它的变分形式既解释了为什么会这样，也指明了如何修正：总变差是 $P$ 与 $Q$ 在任一事件 $A$ 的概率上的最大分歧（:numref:`sec_mdl-tv-pinsker`），即
$\textrm{TV}(P, Q) = \sup_A |P(A) - Q(A)|$。由于事件的概率就是其示性函数的期望，总变差是在一类函数上取的、两个平均值之差的上确界。没有什么迫使我们把自身限制在示性函数上。给定任意一类*检验函数* $g$ 组成的类 $\mathcal{G}$，**积分概率度量**（IPM）:cite:`Muller.1997` 定义为

$$
\textrm{IPM}_{\mathcal{G}}(P, Q)
= \sup_{g \in \mathcal{G}} \,\big( \mathbb{E}_{x \sim P}[g(x)] - \mathbb{E}_{x \sim Q}[g(x)] \big).
$$
:eqlabel:`eq_mdl-ipm-def`

把 $\mathcal{G}$ 想象成一个审计师小组，每个审计师为空间中的点打分；IPM 报告的是小组中任何一位审计师能揭示的平均分差的最大值。我们考虑的每个类都是对称的，即只要 $g$ 属于 $\mathcal{G}$，$-g$ 也属于 $\mathcal{G}$，因此该分差总是非负的，并且关于 $P$ 与 $Q$ 对称。IPM 是否只在 $P = Q$ 时才为零——正如"度量"一词所承诺的——取决于 $\mathcal{G}$ 是否足够丰富，以区分任意两个不同的分布。:numref:`sec_mdl-f-gan-dual` 中的 critic 扮演了类似的审计角色，但有一个关键区别：在变分界
$D_f(P\|Q) \geq \mathbb{E}_P[T] - \mathbb{E}_Q[f^*(T)]$ 中，凸共轭
$f^*$ 会自动约束无限制的 critic $T$。而在 IPM 中，$g$ 直接在 $P$ 与 $Q$ 下取平均，除了属于 $\mathcal{G}$ 之外没有任何东西约束 $g$。因此一切都取决于能否选对类。

三个函数类在这里占据中心位置：

- 满足 $|g| \leq \tfrac{1}{2}$ 的有界函数恢复出总变差。示性函数减去 $\tfrac{1}{2}$ 满足该界，常数在平均差中消去，而 $g = \tfrac{1}{2}\,\textrm{sign}(p - q)$ 达到上确界。
- 在固定特征集上呈线性的函数给出**最大均值差异**（MMD）:cite:`Gretton.Borgwardt.Rasch.ea.2012`，我们接下来将构造它。
- 斜率至多为 $1$ 的函数给出 Wasserstein 距离，详见 :numref:`sec_mdl-optimal-transport`。

为什么不每次都直接选最大的类 $\mathcal{G}$？一个有用的类必须满足两个相互竞争的要求，而把 $\mathcal{G}$ 选得太大就破坏了第一条。第一，样本平均必须能追踪真实期望。虽然样本让我们无需密度比即可直接估计期望，但过于丰富的审计师小组总会在有限样本之间找到虚假的差距。例如，从*同一个*连续分布独立抽取的 $1{,}000$ 个点的两份样本不共享任何点。第一份样本的示性函数在第一份样本上平均为 $1$，在第二份上平均为 $0$，因此无论 $P$ 与 $Q$ 是否相同，经验总变差都是 $1$。为避免这一点，$\mathcal{G}$ 必须足够小或足够光滑，以排除这类尖峰函数。

第二，随着 $P$ 与 $Q$ 相距越来越远，分差应持续增长，这要求 $\mathcal{G}$ 包含随距离增长的函数。总变差没有这一点：因为它的检验函数以 $\tfrac{1}{2}$ 为界，其分差永远不超过 $1$。最大分歧发生在事件
$\{p > q\}$ 上，对开篇表中的两个高斯而言就是半直线 $x < d/2$。在两个高斯下计算该半直线的概率得 $\textrm{TV} = \Phi(d/2) - \Phi(-d/2) = 2\Phi(d/2) - 1$，其中 $\Phi$ 是标准正态分布函数（CDF）。该值在 $d = 4$ 时达到 $0.954$，在 $d = 8$ 时与 $1$ 的差距在 $10^{-4}$ 之内。一旦一个阶梯函数几乎完全分开两条钟形曲线，再把它们推得更远对分数几乎没有影响。总变差同时不满足这两个要求，而我们接下来将用这两个要求来评判后两个函数类。

### 均值特征与核

让我们从零开始构建一个更好的类，从尽可能小的审计师小组出发，并在单独一对分布上检验每一步：
$P = \mathcal{N}(0, 1)$ 对 $Q = \mathcal{N}(0, 4)$，二者均值相同但方差不同。

从最简单的选择开始，取线性检验函数 $g(x) = w\, x$，$|w| \leq 1$。此时
$\mathbb{E}_P g - \mathbb{E}_Q g = w\,(\mathbb{E}_P X - \mathbb{E}_Q X)$，于是对 $|w| \leq 1$ 取上确界得 $|\mathbb{E}_P X - \mathbb{E}_Q X|$，即两个均值之间的距离。这个小组对方差视而不见，在我们的测试对上它报告 $0$。

为了同时看到延展而不仅仅是位置，加入第二个特征。定义特征映射 $\boldsymbol{\varphi}(x) = (x, x^2)$，并取线性组合
$g(x) = \mathbf{w}^\top \boldsymbol{\varphi}(x)$，$\|\mathbf{w}\| \leq 1$。
记 $\mathbf{m}_P = \mathbb{E}_P[\boldsymbol{\varphi}(x)]$ 为 $P$ 的*均值
特征*（对 $Q$ 类似地记 $\mathbf{m}_Q$），则平均差为
$\mathbb{E}_P g - \mathbb{E}_Q g = \mathbf{w}^\top(\mathbf{m}_P - \mathbf{m}_Q)$。
由 Cauchy--Schwarz 不等式，线性函数在单位球上的最大值就是其系数向量的欧氏范数：

$$
\textrm{MMD}(P, Q) = \sup_{\|\mathbf{w}\| \leq 1} \mathbf{w}^\top(\mathbf{m}_P - \mathbf{m}_Q)
= \|\mathbf{m}_P - \mathbf{m}_Q\|.
$$
:eqlabel:`eq_mdl-mmd-features`

于是 MMD 是 $P$ 与 $Q$ 的均值特征向量之间的距离，上确界彻底消失了。在我们的测试对上，均值特征是 $\mathbf{m}_P = (0, 1)$ 与 $\mathbf{m}_Q = (0, 4)$，得
$\textrm{MMD}^2 = 0^2 + 3^2 = 9$：这一比较现在能检测均值与二阶矩两方面的差异。

接下来，展开平方范数。因为两个期望的乘积等于独立抽样乘积的期望，我们可以写
$\|\mathbf{m}_P\|^2 = \mathbb{E}\langle\boldsymbol{\varphi}(x), \boldsymbol{\varphi}(x')\rangle$，
其中 $x, x' \sim P$ 独立。对独立的 $y, y' \sim Q$ 以及交叉项做同样的处理，得
$\|\mathbf{m}_P - \mathbf{m}_Q\|^2 =
\mathbb{E}\langle\boldsymbol{\varphi}(x), \boldsymbol{\varphi}(x')\rangle +
\mathbb{E}\langle\boldsymbol{\varphi}(y), \boldsymbol{\varphi}(y')\rangle -
2\,\mathbb{E}\langle\boldsymbol{\varphi}(x), \boldsymbol{\varphi}(y)\rangle$。
注意特征 $\boldsymbol{\varphi}(x)$ 从不单独出现；出现的只是它们的内积。定义**核**
$k(x, x') = \langle \boldsymbol{\varphi}(x), \boldsymbol{\varphi}(x')\rangle$，
我们得到

$$
\textrm{MMD}^2(P, Q)
= \mathbb{E}_{x, x' \sim P}[k(x, x')] + \mathbb{E}_{y, y' \sim Q}[k(y, y')]
- 2\, \mathbb{E}_{x \sim P, y \sim Q}[k(x, y)].
$$
:eqlabel:`eq_mdl-mmd2`

这个表达式有一个直观的几何解读：前两项度量 $P$ *内部*与 $Q$ *内部*的平均相似性，第三项度量二者*之间*的相似性。当来自 $P$ 与 $Q$ 的抽样相互交融时，组内与组间相似性相互匹配，三项相互抵消；当它们分离成不同的簇时，组内项占主导。我们的第一步对应*线性核* $k(x, x') = x x'$，第二步对应*二次核* $k(x, x') = x x' + x^2 x'^2$。

即便是二次核仍有盲点：任何均值与方差都相同的两个分布距离为零。加入 $x^3$，再加 $x^4$，如此下去永无止境。因此决定性的一步是直接把核选为相似性度量，而不写下任何有限的特征清单。*RBF 核* $k(x, x') = e^{-(x - x')^2/(2\ell^2)}$ 把彼此相距大约一个*长度尺度* $\ell$ 之内的两点视为相似。虽然我们是直接选它的，但它仍是某个特征内积：把它分解为
$e^{-x^2/(2\ell^2)}\, e^{-x'^2/(2\ell^2)}\, e^{x x'/\ell^2}$，再把最后一个因子展开为幂级数，就得到无穷多个特征
$\varphi_j(x) = x^j e^{-x^2/(2\ell^2)} / (\ell^j \sqrt{j!})$（$j = 0, 1, 2, \ldots$）上的内积，它们是阶阶俱全的阻尼单项式，权重迅速衰减。我们的小组现在拥有无穷多位审计师，然而评估其裁决仍然只需要 :eqref:`eq_mdl-mmd2` 中的三个平均值。在 $\mathbb{R}^n$ 中，只需把 $(x - x')^2$ 换成
$\|x - x'\|^2$，其余一概不变。

有了这个核，盲点不复存在：$\textrm{MMD}(P, Q) = 0$ 当且仅当
$P = Q$ :cite:`Gretton.Borgwardt.Rasch.ea.2012`，使 RBF-MMD 成为真正的度量。具有这一性质的核称为*特征的*（characteristic）；线性核与二次核都不是。

对高斯分布，我们可以闭式地计算 RBF 期望。若
$Z \sim \mathcal{N}(\mu, s^2)$，一个标准高斯积分给出

$$
\mathbb{E}\big[e^{-Z^2/(2\ell^2)}\big]
= \Big(1 + \frac{s^2}{\ell^2}\Big)^{-1/2} \exp\!\Big(-\frac{\mu^2}{2(\ell^2 + s^2)}\Big).
$$
:eqlabel:`eq_mdl-rbf-gaussian-integral`

因为两个独立高斯之差仍是高斯、方差为二者之和，我们可以立即读出 :eqref:`eq_mdl-mmd2` 的全部三项。在我们的测试对 $\mathcal{N}(0, 1)$ 对 $\mathcal{N}(0, 4)$、$\ell = 1$ 时，差 $x - x'$、$y - y'$、$x - y$ 的均值都是零、方差分别为 $2$、$8$、$5$，得
$\textrm{MMD}^2 = 3^{-1/2} + 9^{-1/2} - 2 \cdot 6^{-1/2} \approx 0.094$。对开篇表中两个平移的高斯，同一个积分给出
$\tfrac{2}{\sqrt{3}}\big(1 - e^{-d^2/6}\big)$（练习
:exref:`ex_mdl-divergences-distances-q-mathcaln-delta`a）。对 :numref:`tab_mdl-point-mass-table` 的点质量，根本无需做任何平均，:eqref:`eq_mdl-mmd2` 立即给出 $1 + 1 - 2k(0, d) = 2 - 2e^{-d^2/2}$，与该表的第四行吻合。两种情形下都只有交叉项依赖于 $d$，且一旦 $d$ 超过几个长度尺度，它便迅速衰减。因此分差趋于平坦，不满足我们的第二个要求：RBF 审计师是光滑的，却目光短浅。

### 从样本估计

核大放异彩之处正是我们的第一个要求：从样本可靠地估计。给定来自 $P$ 与 $Q$ 的有限样本，:eqref:`eq_mdl-mmd2` 中的每个期望都变成点对上的平均。为得到无偏估计量 :cite:`Gretton.Borgwardt.Rasch.ea.2012`，我们省去把点与自身配对的对角项，否则它们会使组内平均向上偏。下面，我们在来自 $\mathcal{N}(0, 1)$ 的 $N = 1{,}000$ 个样本与来自
$\mathcal{N}(0, 4)$ 的 $1{,}000$ 个样本上，用线性核、二次核与 RBF 核评估该估计量，其总体值刚刚算得为 $0$、$9$ 与 $0.094$。对 RBF 核，我们另外测试两对分布：来自
$\mathcal{N}(0, 1)$ 的第二份独立样本（总体值 $0$），以及来自
$\mathcal{N}(0.5, 1)$ 的平移样本（在开篇表中总体值为 $0.047$）。目的在于看样本估计能多紧密地追踪这些总体值。

```{.python .input #divergences-distances-mmd}
def mmd2_unbiased(x, y, k):
    """Unbiased MMD^2 between samples x and y for the kernel k(a, b)."""
    kxx = k(x[:, None], x[None, :])
    kyy = k(y[:, None], y[None, :])
    n, m = len(x), len(y)
    return ((kxx.sum() - np.trace(kxx)) / (n * (n - 1))
            + (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
            - 2 * k(x[:, None], y[None, :]).mean())

linear = lambda a, b: a * b                         # features phi(x) = x
quadratic = lambda a, b: a * b + a ** 2 * b ** 2    # features (x, x^2)
rbf = lambda a, b: np.exp(-(a - b) ** 2 / 2)        # RBF kernel, ell = 1

rng = np.random.default_rng()
n = 1000
x_p = rng.standard_normal(n)                # P = N(0, 1)
y_var = 2 * rng.standard_normal(n)          # N(0, 4)
y_same = rng.standard_normal(n)             # N(0, 1) again
y_shift = rng.standard_normal(n) + 0.5      # N(0.5, 1)
for name, y, k, pop in [
        ('linear,    N(0,1) vs N(0,4)', y_var, linear, 0.0),
        ('quadratic, N(0,1) vs N(0,4)', y_var, quadratic, 9.0),
        ('RBF,       N(0,1) vs N(0,4)', y_var, rbf,
         3 ** -0.5 + 9 ** -0.5 - 2 * 6 ** -0.5),
        ('RBF,       N(0,1) vs N(0,1)', y_same, rbf, 0.0),
        ('RBF,       N(0,1) vs N(0.5,1)', y_shift, rbf,
         2 / np.sqrt(3) * (1 - np.exp(-1 / 24)))]:
    print(f'{name:30s} MMD^2 = {mmd2_unbiased(x_p, y, k):+.4f}  '
          f'(population {pop:.4f})')
```

线性核给出的数接近零，因为两个均值相同。具体地说，它的无偏估计等于两个样本均值之差的平方减去该差的方差的一个估计，大约是
$(1 + 4)/1{,}000 = 0.005$；因此它很少低于 $-0.005$ 太多，而大约二十分之一的运行会超过 $+0.015$。二次核落在 $9$ 附近、上下浮动 $3$ 左右，因为四次幂放大了抽样噪声。在 RBF 核下，对改变方差的这一对，估计大约是 $0.094 \pm 0.03$；对平移均值的一对，大约是 $0.047 \pm 0.02$，所以抽样误差可能是信号的相当大一部分。然而，对来自*同一个* $\mathcal{N}(0, 1)$ 分布的两份独立样本，RBF 估计惊人地紧，保持在距零千分之几以内（偶尔略微低于零），因为三个平均值中的一阶抽样误差相互抵消。总变差在来自同一分布的两份样本之间报告了 $1$ 的虚假差距，而 RBF 核却看不到任何差距。

简言之，RBF 估计量在测量非零差距时误差相对较大，而在 $P = Q$ 时却异常精确。这使它成为一个强大的*双样本检验*：每份样本 $1{,}000$ 个点时，哪怕只有百分之几的 RBF
$\textrm{MMD}^2$ 也是两分布不同的有力证据，而且既不需要训练 critic，也不需要计算任何一个密度。

### 见证函数

由于 IPM 定义为上确界，自然会问哪个检验函数实际取得了最大差距。对 MMD 而言，:eqref:`eq_mdl-mmd-features` 中的上确界由
$\mathbf{w}^\star \propto \mathbf{m}_P - \mathbf{m}_Q$ 达到。所得的检验函数称为**见证函数**（witness）：
$g^\star(x) \propto \langle \mathbf{m}_P - \mathbf{m}_Q, \boldsymbol{\varphi}(x)\rangle = \mathbb{E}_P[k(x, X)] - \mathbb{E}_Q[k(x, Y)]$，
它同样只需要核的取值。对我们的平移高斯 $\mathcal{N}(0, 1)$ 与 $\mathcal{N}(0.5, 1)$，两个密度关于 $x = 0.25$ 镜像对称，因此总体见证函数恰在
$0.25$ 处变号。下面，我们在网格上从样本估计见证函数，并将其与两个密度一起画出。我们还对未缩放的见证函数
$g = \langle \mathbf{m}_P - \mathbf{m}_Q, \boldsymbol{\varphi}\rangle$ 打印 $\mathbb{E}_P g - \mathbb{E}_Q g$，它等于
$\|\mathbf{m}_P - \mathbf{m}_Q\|^2 = \textrm{MMD}^2$，此处估计时把自身点对也算在内。

```{.python .input #mdl-divergences-distances-integral-probability-metrics-and-mmd-1}
g = lambda s: (rbf(s[:, None], x_p[None, :]).mean(axis=1)    # the unscaled
               - rbf(s[:, None], y_shift[None, :]).mean(axis=1))  # witness
grid = np.linspace(-4.0, 4.5, 400)
witness = g(grid)
print(f'witness changes sign at x = {grid[np.argmax(witness < 0)]:.2f}')
print(f'E_P g - E_Q g = {g(x_p).mean() - g(y_shift).mean():.4f}')
d2l.plot(grid, [witness / np.abs(witness).max(), norm.pdf(grid),
                norm.pdf(grid, loc=0.5)], 'x', '',
         legend=['witness (scaled)', 'p = N(0, 1)', 'q = N(0.5, 1)'],
         figsize=(5, 3))
```

正如预期，见证函数在 $P$ 密度更高处为正、在 $Q$ 密度更高处为负，并在 $x = 0.25$ 附近穿过零（每份样本 $1{,}000$ 个点时，穿越点在不同运行之间波动十分之一左右）。打印出的差距与前一个单元的无偏估计相差约 $0.001$ 以内，小小的出入来自自身点对。

见证函数图像的尾部揭示了一件比穿越点重要得多的事。要缩小差距 $\mathbb{E}_P[g] - \mathbb{E}_Q[g]$，生成模型必须推动它的每个样本沿 $g$ 上坡，因此见证函数在模型样本处的斜率正是该样本收到的梯度信号。在两条钟形曲线之间，见证函数陡峭，提供指向数据的强拉力。然而在尾部走出几个长度尺度之后，见证函数就平到零，留下远处的模型样本几乎没有任何梯度。我们正从单个样本的视角重新看到开篇表中 $\textrm{MMD}^2$ 那一列。

因此固定核的 MMD 在实践中扮演两种截然不同的角色：作为非参数的双样本检验，以及作为生成模型的训练目标，避免对抗式优化 :cite:`Li.Swersky.Zemel.2015`。例如，用于评估图像生成器的核初始距离（:numref:`sec_dcgan`）不过是把无偏 MMD 估计量应用于带三次核的深度图像特征。仔细选择长度尺度 $\ell$ 至关重要：在 $\ell = 1$ 时，$d = 8$ 处的斜率塌缩到
$7 \times 10^{-5}$（练习
:exref:`ex_mdl-divergences-distances-q-mathcaln-delta`b 探讨更大的尺度）。实践中，人们常把 $\ell$ 设为样本间的中位数成对距离，或跨多个长度尺度求 RBF 核之和——:numref:`sec_gan_objectives` 中用 MMD 训练 GAN *生成器*时采用的就是这一策略。

## 最优传输与 Wasserstein 距离
:label:`sec_mdl-optimal-transport`

开篇表中有一列从未变平。$W_1$ 保持了恒定的斜率 $1$，因为它纳入了底层空间的几何，而 f-散度对此视而不见，固定核只能局部地看到它。在 $W_1$ 下，点质量 $\delta_{0.01}$ 接近 $\delta_0$，仅仅因为它的质量只需移动 $0.01$ 的距离。这一思想可以追溯到 1781 年，Gaspard Monge 提出的问题：如何以最小的总功把一堆土移进一个体积相等的坑。这个最小功自然是两个分布相距多远的一种度量。

### 传输方案

考虑支撑在实数线上六个点 $0, 1, \ldots, 5$ 上的两个离散分布，$P$ 集中在左边、$Q$ 集中在右边，如 :numref:`fig_mdl-ot-transport-plan` 的左上面板所示。要把 $P$ 重整成 $Q$，我们必须指明每个源点 $x$ 向每个目的地 $y$ 移动多少质量。这样一个*传输方案*是定义在点对 $(x, y)$ 上的联合分布 $\gamma$，其边缘分布为 $P$ 与 $Q$：每个 $x$ 流出的总质量等于 $P(x)$，到达每个 $y$ 的总质量等于 $Q(y)$。在概率论中，传输方案也称为 $P$ 与 $Q$ 的一个*耦合*。**Wasserstein-1 距离**（也称为推土机距离）是所有有效方案上移动距离期望的最小值。记 $\Pi(P, Q)$ 为 $\mathbb{R}^n$ 上具有一阶矩的 $P$ 与 $Q$ 的所有耦合的集合，

$$
W_1(P, Q) = \inf_{\gamma \in \Pi(P, Q)} \mathbb{E}_{(x, y) \sim \gamma}\big[ \|x - y\| \big].
$$
:eqlabel:`eq_mdl-w1-primal`

下标 $1$ 指距离的一次幂；我们很快会见到平方距离版本 $W_2$。在两个点质量 $\delta_0$
与 $\delta_d$ 之间只有一种可能的方案，即把全部质量从 $0$ 移到 $d$，于是 $W_1(\delta_0, \delta_d) = |d|$，对 $d \neq 0$ 梯度为 $\pm 1$。对开篇表中两个平移的高斯，把每个点平移 $d$ 是代价为 $d$ 的有效方案，而且没有方案能做得更好，因为对每个耦合 $\gamma$ 都有
$\mathbb{E}_\gamma|x - y| \geq |\mathbb{E}_\gamma[x - y]| = d$。两种情形下 $W_1$ 都恢复了间隔 $d$ 本身，提供了 f-散度所缺乏的干净梯度信号。

![直线上的传输。左上：两个六点分布之间的一个传输方案；每条带子把质量从 $P$ 的一个点（上）移到 $Q$ 的一个点（下），宽度与移动的质量成正比。左下：$P$ 与 $Q$ 的 CDF；它们之间的阴影面积为 $1.7$。右：对相距 $d$ 的两个点质量，Jensen--Shannon 散度（以 nat 计）平坦地停在 $\log 2$，而 $W_1$（以 $x$ 为单位）随 $d$ 线性增长。](../img/mdl-it-ot-transport-plan.svg)
:label:`fig_mdl-ot-transport-plan`

### Kantorovich--Rubinstein 对偶

作为计算方案，:eqref:`eq_mdl-w1-primal` 看起来令人生畏：它要在联合分布 $\gamma$ 上做最小化，而联合分布即便只想从样本出发参数化也很棘手。不过在有限点集上，这是一个熟悉的优化问题：线性规划。未知量是方案的各个条目，传输代价与边缘约束对这些条目都是线性的。每个线性规划都有一个在对偶乘子上取最大的*对偶*问题（:numref:`subsec_mdl-dual-problem`）。对最优传输而言，对偶把在联合分布上的搜索换成了对单个函数的最大化，而正是这一重述使 $W_1$ 在深度学习中变得实用。

**命题（Kantorovich--Rubinstein 对偶）。** *对 $\mathbb{R}^n$ 上具有一阶矩的分布 $P$ 与
$Q$，*

$$
W_1(P, Q) = \sup_{\|g\|_{\textrm{Lip}} \leq 1}
\big( \mathbb{E}_{x \sim P}[g(x)] - \mathbb{E}_{y \sim Q}[g(y)] \big),
$$
:eqlabel:`eq_mdl-kr-dual`

*其中上确界取遍所有 1-Lipschitz 函数 $g$，即对所有 $x, y$ 满足
$|g(x) - g(y)| \leq \|x - y\|$ 的函数。*

关于耦合的下确界变成了关于单个检验函数的上确界：$W_1$ 恰是斜率至多为 $1$ 的函数上的 IPM :eqref:`eq_mdl-ipm-def`，即我们先前承诺的第三个类。一位 1-Lipschitz 审计师无法突然跳变，因此无法像示性函数那样记住个别的样本点。然而与有界函数或 RBF 核不同，它可以无限制地增长，满足我们的第二个要求。以开篇表中两个平移的高斯为例，$g(x) = -x$ 是 1-Lipschitz 的，在 $P$ 下期望为 $0$、在 $Q$ 下为 $-d$，取得差距 $d = W_1(P, Q)$。更好的是，它的梯度处处以大小 $1$ 指向数据，无论模型样本离数据有多远。

由于神经网络可以逼近这样的检验函数，**WGAN**
:cite:`Arjovsky.Chintala.Bottou.2017` 直接训练对偶目标
:eqref:`eq_mdl-kr-dual`，用一个被约束为近似 1-Lipschitz 的神经 critic 扮演 $g$。:numref:`sec_gan_objectives` 将该目标与其他对抗损失作了比较并训练了这样一个 critic，其斜率被梯度惩罚拉向一。:numref:`sec_gan_convergence` 说明为什么后来的方案把惩罚中心放在零：偏爱情斜率一的惩罚会继续推挤一个已经匹配数据的生成器，而中心在零的惩罚只把 critic 在样本处的梯度保持得小，并不施加任何 Lipschitz 约束。请记住，当 critic 只是近似 Lipschitz 且受限于某个神经结构时，它报告的分数不再是精确的 $W_1$。

### 直线上的传输

我们将在一维中证明 Kantorovich--Rubinstein 对偶，这一论证还顺带给出一个完全无需优化的闭式公式；更高维的证明见
:citet:`Peyre.Cuturi.2019`。直觉只是数一数有多少质量穿过每个点 $t \in \mathbb{R}$。在 $t$ 的左边（含 $t$），$P$ 持有质量 $F_P(t)$，$Q$ 持有质量
$F_Q(t)$，因此任何有效传输方案都必须把至少 $|F_P(t) - F_Q(t)|$ 的质量移过 $t$。此外，一个从 $x$ 移到 $y$ 的包裹会穿过 $x$ 与 $y$ 之间的每个 $t$，所以它的距离 $|x - y|$ 等于它所穿过的点区间的长度。对所有包裹求和，总传输代价就是总质量穿过 $t$ 的量对 $t$ 的积分。

**命题（直线上的 $W_1$）。** *对 $\mathbb{R}$ 上具有 CDF $F_P$、$F_Q$ 且一阶矩有限的分布 $P$ 与 $Q$，*

$$
W_1(P, Q) = \int_{-\infty}^{\infty} \lvert F_P(t) - F_Q(t) \rvert \, dt
= \sup_{\|g\|_{\textrm{Lip}} \leq 1}
\big( \mathbb{E}_P[g] - \mathbb{E}_Q[g] \big),
$$
:eqlabel:`eq_mdl-w1-cdf`

*于是 Kantorovich--Rubinstein 对偶在实数线上成立。*

**证明。** *第 1 步：任何方案的代价至少是 CDF 之间的面积。*对
$(X, Y) \sim \gamma$，写
$|X - Y| = \int \mathbf{1}(t \textrm{ lies between } X \textrm{ and } Y)\, dt$。
由于被积函数非负，我们可以交换期望与积分：

$$
\begin{aligned}
\mathbb{E}_\gamma|X - Y|
&= \int \Big( \gamma(X \leq t < Y) + \gamma(Y \leq t < X) \Big)\, dt \\
&\geq \int \big| \gamma(X \leq t < Y) - \gamma(Y \leq t < X) \big|\, dt.
\end{aligned}
$$

关键一步是化简最后一个积分内部的差。加减 $\gamma(X \leq t, Y \leq t)$ 得
$\gamma(X \leq t < Y) - \gamma(Y \leq t < X) = \gamma(X \leq t) - \gamma(Y \leq t) = F_P(t) - F_Q(t)$，
因为 $\gamma$ 的边缘是 $P$ 与 $Q$。于是每个传输方案的代价至少是
$\int |F_P - F_Q|$。

*第 2 步：一个方案达到该下界。*直接按分位数配对：把 $P$ 最低的十分之一送到 $Q$ 最低的十分之一，依此沿线而上。形式化地，设 $U$ 为 $(0, 1)$ 上的均匀分布，令 $X = F_P^{-1}(U)$、
$Y = F_Q^{-1}(U)$，其中分位函数
$F^{-1}(\lambda) = \inf\{x : F(x) \geq \lambda\}$（$\lambda \in (0, 1)$）满足：$F^{-1}(\lambda) \leq t$ 当且仅当 $\lambda \leq F(t)$。这定义了一个有效耦合，因为 $\Pr(X \leq t) = \Pr(U \leq F_P(t)) = F_P(t)$，对 $Y$ 同理。我们称之为*单调方案*，因为 $X$ 与 $Y$ 一同增大。在该耦合下，
$\gamma(X \leq t < Y) = \Pr\big(F_Q(t) < U \leq F_P(t)\big)$，
$\gamma(Y \leq t < X) = \Pr\big(F_P(t) < U \leq F_Q(t)\big)$。在每个 $t$，这两个概率至少有一个为零，即单调方案从不同时沿两个方向把质量移过同一个点。因此第 1 步的不等式取等，最小传输代价等于 CDF 之间的面积。

*第 3 步：任何 1-Lipschitz 检验函数都不敌任何方案。*这一*弱对偶*论证在每个维度都成立。对任何 1-Lipschitz 函数 $g$ 与任何耦合 $\gamma$，逐点有 $g(x) - g(y) \leq \|x - y\|$；在 $\gamma$ 下取期望立即得
$\mathbb{E}_P[g] - \mathbb{E}_Q[g] \leq \mathbb{E}_\gamma\|x - y\|$（对比 :numref:`subsec_mdl-dual-problem` 的弱对偶）。

*第 4 步：一个 1-Lipschitz 检验函数达到该面积。*只需考虑形如 $g(x) = g(0) + \int_0^x g'(t)\, dt$ 且
$|g'| \leq 1$ 的函数：每个这样的 $g$ 都是 1-Lipschitz 的，而第 3 步已经界住了所有其他函数。常数 $g(0)$ 在 $\mathbb{E}_P[g] - \mathbb{E}_Q[g]$ 中消去。改写
$\int_0^X g'(t)\,dt = \int_0^{\infty} g'(t)\, \mathbf{1}(X > t)\, dt - \int_{-\infty}^0 g'(t)\, \mathbf{1}(X \leq t)\, dt$
并交换期望与积分（由 :numref:`sec_mdl-integral_calculus` 的 Fubini 定理保证，因为一阶矩有限），得

$$
\mathbb{E}_P[g] - \mathbb{E}_Q[g] = \int_{-\infty}^{\infty} g'(t)\, \big( F_Q(t) - F_P(t) \big)\, dt.
$$

取 $g'(t) = \textrm{sign}\big(F_Q(t) - F_P(t)\big)$ 就把右端变成 $\int |F_P(t) - F_Q(t)|\, dt$。合并四步：1-Lipschitz 函数上的上确界至少是面积（第 4 步），至多是最小方案代价（第 3 步），而后者等于面积（第 1、2 步）。
$\blacksquare$

在实数线上，$W_1$ 就是两条 CDF 之间的面积；对两个等容量样本，它化为排序值的平均绝对差（练习
:exref:`ex_mdl-divergences-distances-eqref-eq-mdl-w1`a）。一个完整的线性规划如此干脆地坍缩，令人称奇。让我们在 :numref:`fig_mdl-ot-transport-plan` 的六点例子上验证这一坍缩。在相邻原子之间的五个区间上，CDF 差为 $0.25$、$0.35$、$0.5$、
$0.35$、$0.25$，总和为 $1.7$，即图中的阴影面积。下面的代码用三种方式计算 $W_1$：把五个 CDF 差相加；在行和为 $p$、列和为 $q$ 的 $6 \times 6$ 传输矩阵上解 $36$ 个变量的线性规划；构造第 2 步的单调方案（每条路线承载相应分位数区间的重叠）并计算其代价。最后，它检查线性规划是否返回了单调方案。

```{.python .input #divergences-distances-w1}
atoms = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
p_w = np.array([0.30, 0.20, 0.25, 0.10, 0.10, 0.05])
q_w = np.array([0.05, 0.10, 0.10, 0.25, 0.20, 0.30])

F_p, F_q = np.cumsum(p_w), np.cumsum(q_w)
w1_cdf = np.sum(np.abs(F_p - F_q)[:-1] * np.diff(atoms))

C = np.abs(atoms[:, None] - atoms[None, :])      # cost matrix |x_i - y_j|
n_atoms = len(atoms)
A_eq = np.zeros((2 * n_atoms, n_atoms * n_atoms))
for i in range(n_atoms):
    A_eq[i, i * n_atoms:(i + 1) * n_atoms] = 1   # row sums    = p
    A_eq[n_atoms + i, i::n_atoms] = 1            # column sums = q
res = optimize.linprog(C.ravel(), A_eq=A_eq,
                       b_eq=np.concatenate([p_w, q_w]), method='highs')
plan_lp = res.x.reshape(n_atoms, n_atoms)
# Monotone plan (Step 2): source i holds the quantiles (F_p[i-1], F_p[i]],
# destination j holds (F_q[j-1], F_q[j]]; route i -> j carries their overlap
lo_p, lo_q = F_p - p_w, F_q - q_w
mono = np.clip(np.minimum(F_p[:, None], F_q[None, :])
               - np.maximum(lo_p[:, None], lo_q[None, :]), 0, None)
print(f'W1 from the CDF gaps     : {w1_cdf:.4f}')
print(f'W1 from the LP           : {res.fun:.4f}')
print(f'cost of the monotone plan: {np.sum(mono * C):.4f}')
print(f'LP plan = monotone plan  : {np.allclose(plan_lp, mono)}, '
      f'mass the LP plan moves leftward: {np.tril(plan_lp, -1).sum():.2f}')
```

三种方法对 $W_1 = 1.7$ 一致：五个 CDF 差之和与解一个 $36$ 个变量的线性规划给出完全相同的答案。然而最后一行藏着一个小惊喜：线性规划返回的并非单调方案。它找到的是代价完全相同的另一个方案，同样不向左移动任何质量。

因此最优 $W_1$ 方案在这里不唯一，原因不难看出。由于 $F_P \geq F_Q$ 处处成立，任何质量都无需向左移动。对*任何*只向右移动质量的方案（$y \geq x$），有
$|x - y| = y - x$，于是其总代价等于两个均值之差
$3.35 - 1.65 = 1.7$，与路线如何交叉无关。图中画出的单调方案只是众多同样好的方案之一。

书中其他地方出现的两个工具把绝对距离换成了它的平方：评估图像生成器的 Fréchet 初始距离（:numref:`sec_dcgan`），以及流匹配中的小批量最优传输——它通过最小化平方距离把噪声与数据配对（:numref:`sec_mdl-flow-matching-transport`）。**Wasserstein-2 距离**对平方距离取平均后再开平方根：
$W_2(P, Q) = \big(\inf_{\gamma} \mathbb{E}_\gamma \|x - y\|^2\big)^{1/2}$。
在平方代价下，让两条传输带交叉的代价总严格高于不交叉，因此在直线上单调方案成为*唯一*的最优解（练习
:exref:`ex_mdl-divergences-distances-eqref-eq-mdl-w1`d）。对均值为 $\mu_1, \mu_2$、标准差为
$\sigma_1, \sigma_2$ 的两个一维高斯，它有干净的闭式
$W_2^2 = (\mu_1 - \mu_2)^2 + (\sigma_1 - \sigma_2)^2$（练习
:exref:`ex_mdl-test-functions-transport-w2-gaussians`a）。Fréchet 初始距离就是把这一公式应用于拟合图像特征的高斯时的多元对应物，协方差矩阵取代了方差。

### 熵正则化与 Sinkhorn 迭代
:label:`subsec_mdl-sinkhorn`

本小节初读时可跳过。在一个维度之外，一般没有闭式的 CDF 公式，而每侧 $N$ 个点上的线性规划有 $N^2$ 个变量。让最优传输变得快速且可微的标准方法是**熵正则化**
:cite:`Cuturi.2013`：给定代价矩阵 $\mathbf{C}$ 与正则化强度 $\varepsilon > 0$，在传输代价 $\sum_{ij} \gamma_{ij} C_{ij}$ 上加上
$\varepsilon \sum_{ij} \gamma_{ij} (\log \gamma_{ij} - 1)$。由于任何有效方案满足
$\sum_{ij}\gamma_{ij} = 1$，这一附加项等于 $-\varepsilon$ 乘以 $\gamma$ 的熵再加上一个常数；它不鼓励把全部质量集中在少数尖锐路线上的方案。熵正则化使最优传输成为深度学习中实用的损失函数，让生成模型可以直接在正则化传输代价上训练
:cite:`Genevay.Peyre.Cuturi.2018`。

令人瞩目的是，正则化后的问题几乎可以闭式求解。构造拉格朗日函数（:numref:`subsec_mdl-dual-problem`），对每个行和约束 $\sum_j \gamma_{ij} = p_i$ 引入乘子 $\xi_i$，对每个列和约束 $\sum_i \gamma_{ij} = q_j$ 引入乘子 $\zeta_j$，并把对 $\gamma_{ij}$ 的导数置零，得
$C_{ij} + \varepsilon \log \gamma_{ij} - \xi_i - \zeta_j = 0$，即
$\gamma_{ij} = e^{-(C_{ij} - \xi_i - \zeta_j)/\varepsilon}$。每条路线承载的质量随其代价 $C_{ij}$ 超出
$\xi_i + \zeta_j$ 的程度（以 $\varepsilon$ 为单位）呈指数衰减。写成矩阵形式，

$$
\boldsymbol{\gamma}_\varepsilon = \textrm{diag}(\mathbf{a})\, \mathbf{K}\, \textrm{diag}(\mathbf{b}),
\qquad \mathbf{K} = e^{-\mathbf{C}/\varepsilon} \textrm{ (entrywise)},
$$
:eqlabel:`eq_mdl-sinkhorn-form`

其中 $\mathbf{a} = e^{\boldsymbol{\xi}/\varepsilon}$ 与
$\mathbf{b} = e^{\boldsymbol{\zeta}/\varepsilon}$ 是正的缩放向量。正则化方案就是*Gibbs 核* $\mathbf{K}$（一个正权重矩阵，与 MMD 的核无关）逐行、逐列重缩放的结果。剩下只需求出 $\mathbf{a}$ 与 $\mathbf{b}$，而两组边缘约束各自决定其一：固定 $\mathbf{b}$ 时，取 $\mathbf{a} = \mathbf{p} / (\mathbf{K}\mathbf{b})$（逐元素）即可强制行和为 $\mathbf{p}$；固定 $\mathbf{a}$ 时，取
$\mathbf{b} = \mathbf{q} / (\mathbf{K}^\top \mathbf{a})$ 即可强制列和为
$\mathbf{q}$。

**Sinkhorn 迭代**交替执行这两个更新，先更新 $\mathbf{b}$ 再更新 $\mathbf{a}$，直到两个边缘都匹配为止。$\mathbf{a}$ 更新之后行和是精确的，因此一旦列和在 $10^{-9}$ 内匹配
$\mathbf{q}$ 即可停止。每一步只需要两次矩阵—向量乘积，使算法在 GPU 上很快且极易求导。下面我们报告的是*熵代价*，即正则化方案的传输代价
$\sum_{ij} (\gamma_\varepsilon)_{ij} C_{ij}$（不含熵惩罚）。当 $\varepsilon \to 0$ 时，该代价逼近未正则化的精确最优，但收敛急剧变慢
:cite:`Peyre.Cuturi.2019`，且 $\mathbf{K}$ 的条目可能下溢；因此生产级实现改为在 $\log \mathbf{a}$
与 $\log \mathbf{b}$ 上的对数空间中工作（练习
:exref:`ex_mdl-divergences-distances-sinkhorn-divergences`b）。

为了看 $\varepsilon$ 必须多小、以及小的 $\varepsilon$ 代价多高，我们对六点例子应用 Sinkhorn，采用平方代价 $C_{ij} = (x_i - x_j)^2$，此时 :numref:`fig_mdl-ot-transport-plan` 的单调方案是唯一最优解，其十条活跃路线的代价为 $W_2^2 = 3.5$。下面的单元先用线性规划验证该最优值，再在三个 $\varepsilon$ 值上运行 Sinkhorn，报告迭代次数、熵代价以及质量超过
$10^{-3}$ 的路线数。

```{.python .input #divergences-distances-sinkhorn}
def sinkhorn(p, q, C, eps, tol=1e-9, max_iters=10 ** 6):
    """Entropic OT by Sinkhorn iterations, stopped once the column sums are
    within tol of q (L1); returns the plan, its cost and the iterations."""
    K = np.exp(-C / eps)                         # the Gibbs kernel
    a = np.ones_like(p)
    for it in range(1, max_iters + 1):
        b = q / (K.T @ a)                        # match the column sums
        a = p / (K @ b)                          # match the row sums ...
        if np.abs(b * (K.T @ a) - q).sum() < tol:  # ... columns still right?
            break
    plan = a[:, None] * K * b[None, :]
    return plan, np.sum(plan * C), it

C2 = (atoms[:, None] - atoms[None, :]) ** 2      # squared cost (x_i - y_j)^2
res2 = optimize.linprog(C2.ravel(), A_eq=A_eq,
                        b_eq=np.concatenate([p_w, q_w]), method='highs')
print(f'squared cost, LP optimum : {res2.fun:.5f}')
plans, eps_values = [], (2.0, 0.5, 0.1)
for eps in eps_values:
    plan, cost, iters = sinkhorn(p_w, q_w, C2, eps)
    plans.append(plan)
    print(f'epsilon = {eps}: {iters:6d} iterations, entropic cost = '
          f'{cost:.5f}, routes above 1e-3 = {(plan > 1e-3).sum()}')
d2l.show_heatmaps(d2l.tensor(np.stack(plans)[None]), 'destination j',
                  'source i', titles=[f'epsilon = {e}' for e in eps_values],
                  figsize=(9, 2.8), cmap='Blues')
```

线性规划确认 $W_2^2 = 3.5$。在 $\varepsilon = 2$ 时，正则化方案把每个源点的质量涂抹到许多目的地（$36$ 条路线中有 $25$ 条的质量超过 $10^{-3}$），把代价推高到 $4.06$。在 $\varepsilon = 0.5$ 时，方案收紧到 $14$ 条活跃路线，代价 $3.57$。到 $\varepsilon = 0.1$，只剩单调方案的十条路线存活，代价达到 $3.50002$，与精确最优相差在 $2 \times 10^{-5}$ 之内。在热图中，模糊的带子锐化成干净的阶梯。$\varepsilon$ 的自然尺度是相互竞争的路线之间的代价差，在这个网格上是 $1$ 的量级；把 $\varepsilon$ 设为该尺度的十分之一即可准确地恢复最优解。

迭代次数揭示了代价。Sinkhorn 在 $\varepsilon = 2$ 时需要约 $50$ 次迭代，$\varepsilon = 0.5$ 时约 $190$ 次，而 $\varepsilon = 0.1$ 时大约要 $150{,}000$ 次。把 $\varepsilon$ 缩小五倍，工作量增加了八百多倍。只有当你能接受一个模糊的传输方案时，Sinkhorn 迭代才是快的（练习
:exref:`ex_mdl-test-functions-transport-sinkhorn-iterations`b 定量追踪这一增长）。

## 固定核与训练的 critic

MMD 与 $W_1$ 恰好把我们的两个要求一分为二。固定核定义了一个小而光滑的函数类：MMD 化为三个样本平均，其来自 $N$ 个点的估计误差在*任何*维度都以 $O(N^{-1/2})$ 衰减 :cite:`Gretton.Borgwardt.Rasch.ea.2012`。可惜核无法这样摆脱维数灾难。误差率与维度无关，但信号的大小不是：使用固定核时，两个给定分布之间的总体 MMD 通常随维度增长而缩小
:cite:`Ramdas.Reddi.Poczos.ea.2015`，这正是核初始距离与 MMD 损失在学习到的特征上、而非原始像素上计算的原因。固定核也会在几个长度尺度之外看不见数据。相比之下，1-Lipschitz 函数在每个间隔处都提供稳定的梯度，这正是远离数据的模型所需要的。然而，尽管它们不能像示性函数那样跳变，全体 1-Lipschitz 函数构成的类在高维中仍然庞大无比：对维度 $n > 2$ 中的两个样本，经验 $W_1$ 误差只以
$O(N^{-1/n})$ 衰减 :cite:`Weed.Bach.2019`。在 $100$ 维中，把估计误差减半需要 $2^{100}$ 倍的数据。没有人用那种方式直接从高维样本估计
$W_1$。实践中，WGAN critic 在一个小得多的神经网络类上搜索，而 Sinkhorn 迭代处理较小的离散匹配问题。

核与对抗式 critic 都从模型的采样开始。对某些生成模型而言，采样本身就是瓶颈，:numref:`sec_mdl-scores` 要问的是：能否在完全不抽取模型样本的情况下比较两个分布。

## 总结

重叠的尾部救不了 f-散度：当两个单位高斯相距八个标准差时，Jensen--Shannon 散度与总变差的斜率都在 $10^{-4}$ 附近。积分概率度量通过比较 $P$ 与 $Q$ 如何平均一类检验函数绕开了密度比，而类的选择同时决定了样本效率与度量能看多远。固定特征上的线性检验函数给出 MMD，即均值特征向量之间的距离：它以三个核平均闭式求值、无需训练 critic，且以 $O(N^{-1/2})$ 的速率估计、与维度无关，尽管 MMD 本身随维度增长趋于缩小，且 RBF 核在几个长度尺度之外便看不见东西。斜率至多为一的函数给出 $W_1$，即把 $P$ 传输成 $Q$ 的最小质量乘距离代价，它在每个间隔处保持斜率一，并支撑着 Wasserstein GAN 的 critic。在一维中，$W_1$ 坍缩为两条 CDF 之间的面积；在更高维中，它要么需要训练的 critic，要么——在小规模离散问题上——需要带熵正则化的 Sinkhorn 迭代。

## 练习

1. [code] **闭式 MMD。** 对长度尺度为
   $\ell$、$P = \mathcal{N}(0, 1)$、$Q = \mathcal{N}(d, 1)$ 的 RBF 核，使用高斯积分
   :eqref:`eq_mdl-rbf-gaussian-integral`。
    1. 证明
       $\textrm{MMD}^2 = \frac{2\ell}{\sqrt{\ell^2 + 2}}
       \big(1 - e^{-d^2/(2(\ell^2 + 2))}\big)$，并验证 $\ell = 1$
       给出开篇表的 $\textrm{MMD}^2$ 列。哪个长度尺度使小位移 $d$ 下的 $\textrm{MMD}^2$ 最大？
       当 $\ell \to 0$ 与 $\ell \to \infty$ 时会怎样？
    1. 对 $\ell = 1$、$4$ 与 $16$，求 $d = 8$ 处关于 $d$ 的斜率。
       这三个值对一个起步时远离数据的模型在长度尺度上有什么启示？
   :exlabel:`ex_mdl-divergences-distances-q-mathcaln-delta`

1. [code] **一维传输。** ● 在实数线上，$W_1$ 是 CDF 之间的面积
   :eqref:`eq_mdl-w1-cdf`。
    1. 对两个等容量、样本分别为 $x_1, \ldots, x_N$ 与
       $y_1, \ldots, y_N$ 的经验分布，利用证明中的单调方案证明
       $W_1 = \tfrac{1}{N} \sum_i |x_{(i)} - y_{(i)}|$，即排序值的平均绝对差。在容量 $7$ 的两份随机样本上，用六点例子的线性规划验证这一点。
    1. 计算 MMD 实验中 `x_p` 与 `y_shift`、以及 `x_p` 与 `y_same` 之间的排序样本 $W_1$。然后对来自
       $\mathcal{N}(0, 1)$、容量 $N$ 的 $20$ 对独立样本（$N \in \{10^2, 10^3, 10^4\}$）求其平均，并找出它衰减的速率。该估计从不是负的。当 $P = Q$ 时，为什么这就排除了无偏性？
    1. 把 `q_w` 改为 $(0.40, 0.05, 0.05, 0.10, 0.10, 0.30)$，使两条 CDF 相交，并重跑计算 $W_1$ 的单元。如证明第 4 步那样，在相邻原子之间构造 $g(0) = 0$、斜率为
       $\textrm{sign}\big(F_Q(t) - F_P(t)\big)$ 的检验函数
       $g$，并验证 $\mathbb{E}_P[g] - \mathbb{E}_Q[g]$ 等于 LP 值。对 LP 解 `plan_lp` 中承载质量的每条路线
       $(i, j)$，比较 $g(x_i) - g(x_j)$ 与 $|x_i - x_j|$。对任何最优方案与任何最优检验函数，为什么这两者在每条这样的路线上必须一致？
    1. *平方代价下的唯一性。*设一个方案把质量从 $x$ 移到 $y'$、从 $x'$ 移到 $y$，其中 $x < x'$、$y < y'$，于是两条带子交叉。证明在平方代价下，把同样的质量改从 $x$ 到 $y$、从 $x'$ 到 $y'$ 发送，每单位质量可节省
       $2(x' - x)(y' - y)$，并由此推出单调方案是唯一最优的。当四个移动都向右时，在代价 $|x - y|$ 下同样的交换节省多少？在六点例子的线性规划返回的方案 `plan_lp` 中，找出两条交叉的带子，并在其上核对你的答案。
   :exlabel:`ex_mdl-divergences-distances-eqref-eq-mdl-w1`

1. **直线上的最优 critic。** :eqref:`eq_mdl-w1-cdf` 证明的第 4 步表明，斜率为
   $g'(t) = \textrm{sign}\big(F_Q(t) - F_P(t)\big)$ 的检验函数达到 $W_1$。
    1. 对 $P = \mathcal{N}(0, 1)$、$Q = \mathcal{N}(d, 1)$（$d > 0$），
       证明 $F_P > F_Q$ 处处成立，于是第 4 步返回
       $g(x) = -x$，即正文通过直接观察找到的 critic。
    1. 对 $P = \mathcal{N}(0, 1)$、$Q = \mathcal{N}(0, 4)$，证明两条 CDF 只在 $0$ 处相交、$g(x) = -|x|$ 是最优的，且
       $W_1 = \sqrt{2/\pi} \approx 0.80$。（对
       $X \sim \mathcal{N}(0, \sigma^2)$，$\mathbb{E}|X| = \sigma\sqrt{2/\pi}$。）
       线性核在这一对上报告 $0$。critic 把 $Q$ 的样本往哪个方向移动？
    1. 设 $P = \tfrac12 \delta_0 + \tfrac12 \delta_3$，
       $Q = \tfrac12 \delta_1 + \tfrac12 \delta_3$。求 $W_1(P, Q)$，
       并描述第 4 步所用形式的所有最优 critic。然后在一般情形下证明：这样的 critic 是最优的，当且仅当在几乎每个满足 $F_P(t) \neq F_Q(t)$ 的 $t$——即质量必须穿过的点——上有
       $g'(t) = \textrm{sign}\big(F_Q(t) - F_P(t)\big)$，而其斜率在其他地方自由。
    1. WGAN critic 常在数据与生成样本之间的点 $x$ 上带 $(|g'(x)| - 1)^2$ 的惩罚来训练
       :cite:`Gulrajani.Ahmed.Arjovsky.ea.2017`。用 (c) 解释这一选择。当 $P = Q$ 时哪些 critic 是最优的？惩罚偏好其中哪一类？:numref:`sec_gan_convergence` 说明这对训练的后果。
   :exlabel:`ex_mdl-test-functions-transport-optimal-critics`

1. [code] **高斯之间的 $W_2$ 与 Fréchet 距离。** 在直线上，单调方案 $X = F_P^{-1}(U)$、$Y = F_Q^{-1}(U)$ 对平方代价是最优的。
    1. 证明对 $P = \mathcal{N}(\mu_1, \sigma_1^2)$ 与
       $Q = \mathcal{N}(\mu_2, \sigma_2^2)$，单调方案为
       $Y = \mu_2 + (\sigma_2/\sigma_1)(X - \mu_1)$，并由此推出
       $W_2^2(P, Q) = (\mu_1 - \mu_2)^2 + (\sigma_1 - \sigma_2)^2$。在同一个方案下，对方差相等恢复 $W_1 = |\mu_1 - \mu_2|$，即开篇表的 $W_1$ 列。
    1. 设两个标准差都是 $\sigma$、均值相距 $d$。则对每个 $\sigma$ 都有
       $W_2^2 = d^2$，而两个高斯之间的 KL 散度为 $d^2/(2\sigma^2)$。当 $\sigma \to 0$，即高斯变成
       :numref:`tab_mdl-point-mass-table` 的点质量时，二者各报告什么？
    1. 在 $\mathbb{R}^n$ 中，
       $\mathcal{N}(\boldsymbol{\mu}_1, \boldsymbol{\Sigma}_1)$ 与
       $\mathcal{N}(\boldsymbol{\mu}_2, \boldsymbol{\Sigma}_2)$ 之间的平方 $W_2$ 是平方
       *Fréchet 距离*
       $\|\boldsymbol{\mu}_1 - \boldsymbol{\mu}_2\|^2 + \textrm{tr}\big(\boldsymbol{\Sigma}_1 + \boldsymbol{\Sigma}_2 - 2\,(\boldsymbol{\Sigma}_1^{1/2} \boldsymbol{\Sigma}_2 \boldsymbol{\Sigma}_1^{1/2})^{1/2}\big)$
       :cite:`Dowson.Landau.1982`。验证它对 $n = 1$ 化为 (a)，且对对角协方差矩阵化为 (a) 对各坐标求和。直接证明对角情形：平方代价是坐标上的和，因此任何方案的代价不小于各坐标最优解之和，而各坐标的单调方案合起来达到它。
    1. Fréchet 初始距离对两个特征分布各拟合一个高斯，并报告拟合之间的平方 Fréchet 距离。设 $P$ 为混合
       $0.7\,\mathcal{N}(-2, 0.6^2) + 0.3\,\mathcal{N}(2, 0.6^2)$，
       $Q = \mathcal{N}(-0.8, 3.72)$，二者均值与方差相同。两个拟合之间的 Fréchet 距离是多少？从每个分布的 $10^5$ 个排序抽样估计
       $W_2^2(P, Q)$（你应得到约 $0.63$）。Fréchet 距离为零能证明什么，又不能证明什么？
   :exlabel:`ex_mdl-test-functions-transport-w2-gaussians`

1. [code] **熵传输与 Sinkhorn 散度。** ●● 用独立方案的散度正则化六点例子的传输 LP，

   $$
   \textrm{OT}_\varepsilon(P, Q) = \min_{\gamma}\, \sum_{i, j} \gamma_{ij} C_{ij}
   + \varepsilon\, D_{\textrm{KL}}\big(\gamma \,\|\, p\, q^\top\big),
   $$

   其中 $\gamma$ 取遍行和为 $p$、列和为
   $q$ 的方案。
    1. 证明对每个这样的方案有
       $D_{\textrm{KL}}(\gamma \,\|\, p\, q^\top) = -H(\gamma) + H(P) + H(Q)$，
       其中 $H$ 表示熵，于是 `sinkhorn`
       返回的正是极小化子。证明当 $\varepsilon \to \infty$ 时
       $\textrm{OT}_\varepsilon(P, Q) \to \sum_{i, j} p_i q_j C_{ij}$，且除非 $P$ 是点质量，对每个 $\varepsilon > 0$ 都有
       $\textrm{OT}_\varepsilon(P, P) > 0$。取 $C_{ij} = |x_i - x_j|$，证明使极限
       $\sum_{i, j} p_i q_j C_{ij}$ 最小的原子上的分布 $P$ 把全部质量放在 $Q$ 的中位数上，对 `q_w` 即原子 $3$ 与 $4$。一个用大 $\varepsilon$ 的
       $\textrm{OT}_\varepsilon$ 训练的模型会学到什么？
    1. Sinkhorn 散度
       $S_\varepsilon(P, Q) = \textrm{OT}_\varepsilon(P, Q)
       - \tfrac{1}{2} \textrm{OT}_\varepsilon(P, P)
       - \tfrac{1}{2} \textrm{OT}_\varepsilon(Q, Q)$ 去除了这一偏差
       :cite:`Genevay.Peyre.Cuturi.2018,Feydy.Sejourne.Vialard.ea.2019`。
       对 `p_w` 与 `q_w` 用绝对代价 `C`，在 $\varepsilon \in \{10^{-3}, 10^{-2}, \ldots, 10^3\}$ 上计算
       $S_\varepsilon(P, Q)$。在
       $\varepsilon = 10^{-3}$ 处 $\mathbf{K}$ 的条目下溢，所以那里要在 $\log \mathbf{a}$ 与
       $\log \mathbf{b}$ 上执行 Sinkhorn 更新，用 `scipy.special.logsumexp`。验证当 $\varepsilon \to 0$ 时 $S_\varepsilon$ 趋于 $W_1$，当 $\varepsilon \to \infty$ 时趋于
       $\tfrac{1}{2} \mathcal{E}(P, Q)$，其中
       $\mathcal{E}(P, Q) = 2\mathbb{E}|X - Y| - \mathbb{E}|X - X'| - \mathbb{E}|Y - Y'|$
       是能量距离 :cite:`Szekely.Rizzo.2013`，即把 :eqref:`eq_mdl-mmd2` 中的核换成 $-|x - y|$ 的表达式。从 (a) 推出第二个极限。
   :exlabel:`ex_mdl-divergences-distances-sinkhorn-divergences`

1. [code] **小 $\varepsilon$ 下的 Sinkhorn 迭代。** ● 使用六点例子的 `sinkhorn`、
   `p_w` 与 `q_w`。
    1. *提前停止。* 在 $\varepsilon = 0.1$、`max_iters=5000` 下用平方代价 `C2` 调用
       `sinkhorn`，使循环在列和尚未稳定时结束。它返回的代价低于最优值 $3.5$。打印返回矩阵的列和减去
       `q_w`。哪些目的地收到的质量太少，为什么这会降低代价？为什么行和为 `p_w`、列和为 `q_w` 的任何矩阵的代价都不可能低于 $3.5$？
    1. *迭代次数。* 统计 `sinkhorn` 在
       $\varepsilon \in \{2, 1, 0.5, 0.3, 0.2, 0.15, 0.1\}$ 下用 `C2` 所需的迭代次数，并把次数的对数对 $1/\varepsilon$ 作图。小 $\varepsilon$ 处的点呈现怎样的增长类型？它对 $\varepsilon = 0.05$ 预测多少次？
    1. *并列。* 在绝对代价 `C` 下，每个只向右移动质量的方案对 `p_w` 与 `q_w` 都是最优的。在 $\varepsilon = 0.1$ 与 $0.02$ 下用 `C` 运行 `sinkhorn`。有多少条路线承载质量？证明极限方案具有 $\gamma_{ij} = a_i b_j$（$j \geq i$）而其他为 $0$ 的形式。在方案上正则化子是 $-\varepsilon$ 乘以熵再加一个常数。用它解释为什么极限是最优方案中熵最大的那个。
   :exlabel:`ex_mdl-test-functions-transport-sinkhorn-iterations`

[Discussions](https://d2l.discourse.group/t/36895)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §37.4]{.kicker}

Test Functions and Optimal Transport<br>**integral probability metrics · kernel MMD · witness functions · Wasserstein-1 · Kantorovich–Rubinstein · Sinkhorn**
:::
:::

::: {.slide title="尾部重叠能拯救密度比损失吗？"}
[Motivation: The Shifted-Gaussian Diagnostic]{.kicker}

::: {.cols .vc}
::: {.col}
考虑重叠的平移高斯 $P = \mathcal{N}(0, 1)$ 与 $Q = \mathcal{N}(d, 1)$，相隔 $d = 8$ 个标准差：

- **光滑的尾部救不了 JS、TV 或局部 MMD：** 到 $d = 8$ 时，$\textrm{JS} \approx \log 2$ 与 $\textrm{TV} \approx 1$ 已经饱和，$\partial\textrm{JS}/\partial d$、$\partial\textrm{TV}/\partial d$ 与 $\partial\textrm{MMD}^2/\partial d$（$\ell = 1$）都塌缩到 $\sim 10^{-4}$。
- **Wasserstein-1（$W_1$）保持稳定：** 在每个距离 $d$ 上都维持单位斜率 $\partial W_1/\partial d = 1.00$，无需显式的模型密度 $q(x)$。
:::

::: {.col .fig .big}
@fig:ch37-info-shifted-gaussian-slopes
:::
:::
:::

::: {.slide title="在间隔 d 处评估值与梯度"}
[Five Comparisons on Shifted Gaussians]{.kicker}

评估全部五种比较及其关于 $d$ 的中心差分导数，揭示了有界的比值与局部核多快就看不见远处的数据：

@!mdl-test-functions-transport-test-functions-and-transport-3
:::

::: {.slide title="积分概率度量：一个审计师小组"}
[Unifying Test-Function Comparisons]{.kicker}

::: {.cols .vc}
::: {.col}
**积分概率度量（IPM）** 在对称的检验函数（"审计师"）类 $\mathcal{G}$ 上比较 $P$ 与 $Q$：

$$\textrm{IPM}_{\mathcal{G}}(P, Q) = \sup_{g \in \mathcal{G}}\Big(\mathbb{E}_{x \sim P}[g(x)] - \mathbb{E}_{y \sim Q}[g(y)]\Big)$$

- **$\mathcal{G}$ 的三种选择：** 有界 $|g| \le \tfrac12$ 给出 **TV**；RKHS 单位球 $\|\mathbf{w}\|_2 \le 1$ 给出 **MMD**（闭式）；1-Lipschitz $\textrm{Lip}_1$ 给出 **Wasserstein $W_1$**（WGAN）。
:::

::: {.col .fig}
@fig:ch37-info-ipm-auditor-classes
:::
:::
:::

::: {.slide title="对检验类 G 的两个相互竞争的要求"}
[Sample Efficiency vs. Far-Sighted Gradients]{.kicker}

::: {.cols .vc}
::: {.col}
- **失败 1（$\mathcal{G}$ 过于丰富/尖峰化）：** 对 $|g(x)| \le \tfrac12$，来自 $\mathcal{N}(0, 1)$ 的两份独立 $N$ 样本几乎必然不共享任何点，于是 $g(x) = \mathbf{1}_{x \in \{X_i\}} - \tfrac12$ 给出经验 $\textrm{TV}(\hat{P}_N, \hat{Q}_N) = 1.00$，即使 $P = Q$。
- **失败 2（$\mathcal{G}$ 高度有界）：** 任何满足 $|g(x)| \le M$ 的类把差距限制在 $2M$，在远处的众数上饱和为零梯度。
- **1-Lipschitz 的解决：** 有界斜率 $|\nabla g| \le 1$ 既防止记住样本，又随距离 $d$ 线性增长。
:::

::: {.col .fig .big}
@fig:ch37-info-test-class-goldilocks
:::
:::
:::

::: {.slide title="从线性与二次特征到均值映射"}
[Building Maximum Mean Discrepancy]{.kicker}

::: {.cols .vc}
::: {.col}
有了特征映射 $\boldsymbol{\varphi}(x)$ 与均值嵌入 $\mathbf{m}_P = \mathbb{E}_{x \sim P}[\boldsymbol{\varphi}(x)]$，Cauchy–Schwarz 解析地解决了 $\|\mathbf{w}\|_2 \le 1$ 上的上确界：

$$\textrm{MMD}(P, Q) = \sup_{\|\mathbf{w}\|_2 \le 1} \mathbf{w}^\top(\mathbf{m}_P - \mathbf{m}_Q) = \|\mathbf{m}_P - \mathbf{m}_Q\|_2$$

- **特征丰富度：** 线性 $\varphi(x) = x$ 对 $\mathcal{N}(0,1)$ 与 $\mathcal{N}(0,4)$ 的差异视而不见，而 $\boldsymbol{\varphi}(x) = (x, x^2)$ 能区分它们（$\|\mathbf{m}_P - \mathbf{m}_Q\|_2 = 3$），特征的 RBF 核则嵌入所有阶矩 $j = 0, \ldots, \infty$。
:::

::: {.col .fig}
@fig:ch37-info-mmd-mean-embedding
:::
:::
:::

::: {.slide title="核技巧消去上确界"}
[Closed-Form Pairwise Expectations]{.kicker}

::: {.cols .vc}
::: {.col}
借助 $k(x, x') = \langle \boldsymbol{\varphi}(x), \boldsymbol{\varphi}(x') \rangle$ 展开 $\|\mathbf{m}_P - \mathbf{m}_Q\|_2^2$，得到三个成对核期望：

$$\textrm{MMD}^2(P, Q) = \mathbb{E}_{P}[k(x, x')] + \mathbb{E}_{Q}[k(y, y')] - 2\mathbb{E}_{P, Q}[k(x, y)]$$

- **无需训练 critic：** 组内相似性减去两倍组间相似性，当且仅当 $P = Q$（对特征的核）时抵消为 $0$。
:::

::: {.col .fig}
@fig:ch37-info-mmd-kernel-expansion
:::
:::
:::

::: {.slide title="特征的核与闭式 RBF MMD"}
[Infinite-Dimensional Feature Spaces]{.kicker}

任何有限多项式核（如 $k(x, x') = xx' + x^2 x'^2$）都对高阶矩视而不见。直接选择 **RBF（高斯）核** $k(x, x') = \exp\!\big(-\frac{\|x - x'\|^2}{2\ell^2}\big)$（长度尺度 $\ell > 0$）则同时比较所有阶矩：

- **无穷特征展开：** 分解 $e^{-(x-x')^2/(2\ell^2)} = e^{-x^2/(2\ell^2)}e^{-x'^2/(2\ell^2)}\sum_{j=0}^\infty \frac{(xx'/\ell^2)^j}{j!}$，揭示出无穷多个阻尼单项式特征 $\varphi_j(x) = \frac{x^j}{\ell^j\sqrt{j!}}e^{-x^2/(2\ell^2)}$ 上的内积。
- **特征性：** 由于这些特征能区分所有分布，$\textrm{MMD}(P, Q) = 0 \iff P = Q$，使 RBF-MMD 成为概率分布上的真正度量（Gretton et al., 2012）。
- **对高斯的闭式（$\ell = 1$）：** 用 $\mathbb{E}[e^{-Z^2/(2\ell^2)}] = (1 + s^2/\ell^2)^{-1/2}e^{-\mu^2/(2(\ell^2+s^2))}$（$Z \sim \mathcal{N}(\mu, s^2)$）：
  - 在 $\mathcal{N}(0, 1)$ 对 $\mathcal{N}(0, 4)$ 上，$x - x' \sim \mathcal{N}(0, 2)$、$y - y' \sim \mathcal{N}(0, 8)$、$x - y \sim \mathcal{N}(0, 5)$，得 $\textrm{MMD}^2 = \frac{1}{\sqrt{3}} + \frac{1}{\sqrt{9}} - \frac{2}{\sqrt{6}} \approx 0.0942$。
  - 在平移高斯 $\mathcal{N}(0, 1)$ 对 $\mathcal{N}(d, 1)$ 上，$\textrm{MMD}^2 = \frac{2}{\sqrt{3}}(1 - e^{-d^2/6})$，在 $d \gg \ell$ 时饱和。
:::

::: {.slide title="来自样本的无偏 U 统计量估计"}
[Two-Sample Testing without a Critic]{.kicker}

给定有限样本 $\{x_i\}_{i=1}^n \sim P$ 与 $\{y_j\}_{j=1}^m \sim Q$，省去对角自身点对（$i = j$，否则会使组内相似性向上偏 $k(x_i, x_i)/n = 1/n$），得到无偏 U 统计量估计量：

@!divergences-distances-mmd
:::

::: {.slide title="见证函数与尾部梯度消失"}
[Why Fixed-Bandwidth MMD Is Nearsighted]{.kicker}

哪个检验函数 $g^\star \in \mathcal{G}$ 取得 $\textrm{MMD}(P, Q)$ 的最大差距？

::: {.cols .vc}
::: {.col}
- **闭式见证函数：** 由 Cauchy–Schwarz，$\mathbf{w}^\star \propto \mathbf{m}_P - \mathbf{m}_Q$，于是最优审计师（**见证函数**）为：
  $$g^\star(x) \propto \mathbb{E}_{X \sim P}[k(x, X)] - \mathbb{E}_{Y \sim Q}[k(x, Y)]$$
- **变号：** 在 $P$ 占优处为正、$Q$ 占优处为负（对 $\mathcal{N}(0, 1)$ 与 $\mathcal{N}(0.5, 1)$ 在 $x = 0.25$ 处穿过 $0$）。
- **消失的尾部梯度：** 生成器沿 $\nabla g^\star(y)$ 把样本推上坡，但在尾部走出几个长度尺度 $\ell$ 之后，$g^\star(x)$ 平到 $0$。
:::

::: {.col .fig}
@!mdl-divergences-distances-integral-probability-metrics-and-mmd-1
:::
:::
:::

::: {.slide title="最优传输与 Wasserstein-1 距离"}
[Moving Probability Mass]{.kicker}

要在*每个*距离 $d$ 都保持稳定梯度，就必须纳入空间的地面距离 $\|x - y\|$。**传输方案**（或*耦合*）$\gamma \in \Pi(P, Q)$ 是 $(x, y)$ 上的联合分布，其边缘为 $P$ 与 $Q$：

$$W_1(P, Q) = \inf_{\gamma \in \Pi(P, Q)} \mathbb{E}_{(x, y) \sim \gamma}\big[\|x - y\|\big]$$

- **物理含义（Monge，1781）：** $\gamma(x, y)$ 指明多少土从源 $x$ 移到坑 $y$；$W_1(P, Q)$ 是把 $P$ 重整成 $Q$ 所需的最小总**质量 × 距离**功。
- **在每个间隔 $d$ 都精确恢复距离：**
  - **互不相交的点质量（$\delta_0$ 对 $\delta_d$）：** �一的耦合把全部质量放在 $(0, d)$ 上，$W_1(\delta_0, \delta_d) = |d|$，梯度 $\pm 1$。
  - **平移高斯（$\mathcal{N}(0, 1)$ 对 $\mathcal{N}(d, 1)$）：** 平移 $y = x + d$ 的代价为 $d$，且由 Jensen 不等式 $\mathbb{E}_\gamma|x - y| \ge |\mathbb{E}_P[X] - \mathbb{E}_Q[Y]| = |d|$，故 $W_1 = |d|$，对所有 $d > 0$ 斜率恒为 $1$。
:::

::: {.slide title="可视化传输方案与一维 CDF 面积"}
[Monge–Kantorovich Geometry]{.kicker}

在实数线上，把左偏分布 $P$ 重整成原子 $\{0, 1, 2, 3, 4, 5\}$ 上的右偏分布 $Q$，移动质量穿过的区间的纵向间隙 $|F_P(t) - F_Q(t)|$ 之和为 $W_1 = 1.7$：

@fig:mdl-it-ot-transport-plan
:::

::: {.slide title="Kantorovich–Rubinstein 对偶：1-Lipschitz critic"}
[Primal Linear Program to Dual IPM]{.kicker}

::: {.cols .vc}
::: {.col}
LP 强对偶把关于耦合 $\gamma \in \Pi(P, Q)$ 的原最优传输下确界，转换为**1-Lipschitz critic** 上的对偶 IPM 上确界：

$$W_1(P, Q) = \inf_{\gamma \in \Pi(P,Q)}\mathbb{E}_\gamma[\|x - y\|] = \sup_{\|g\|_{\textrm{Lip}} \le 1}\big(\mathbb{E}_P[g(x)] - \mathbb{E}_Q[g(y)]\big)$$

- **一行写出弱对偶：** 对 $\|g\|_{\textrm{Lip}} \le 1$ 逐点有 $g(x) - g(y) \le \|x - y\|$，取 $\mathbb{E}_\gamma$ 得 $\mathbb{E}_P[g] - \mathbb{E}_Q[g] \le \mathbb{E}_\gamma[\|x - y\|]$。
:::

::: {.col .fig}
@fig:ch37-info-kr-duality-bridge
:::
:::
:::

::: {.slide title="精确一维最优传输：CDF 之间的面积"}
[Four-Step Proof on the Real Line]{.kicker}

在一维中，Kantorovich–Rubinstein 对偶与原最优传输都坍缩为累积分布函数 $F_P(t) = \Pr(X \le t)$ 与 $F_Q(t) = \Pr(Y \le t)$ 之间的面积：

$$W_1(P, Q) = \int_{-\infty}^\infty \big|F_P(t) - F_Q(t)\big|\,dt$$

- **第 1 步（任何方案的下界）：** 写 $|X - Y| = \int \mathbf{1}(t \text{ between } X \text{ and } Y)\,dt$ 并取 $\mathbb{E}_\gamma$，可知穿过 $t$ 的净质量至少为 $|\gamma(X \le t < Y) - \gamma(Y \le t < X)| = |F_P(t) - F_Q(t)|$。
- **第 2 步（单调分位数耦合达到该面积）：** 设 $U \sim \mathrm{Unif}(0, 1)$，按分位数配对 $X = F_P^{-1}(U)$、$Y = F_Q^{-1}(U)$。因为 $X$ 与 $Y$ 从不沿相反方向把质量移过任何 $t$，其代价等于 $\int |F_P(t) - F_Q(t)|\,dt$。
- **第 3 与 4 步（最优 1-Lipschitz 对偶 critic）：** 由 Fubini 定理，$\mathbb{E}_P[g] - \mathbb{E}_Q[g] = \int_{-\infty}^\infty g'(t)(F_Q(t) - F_P(t))\,dt$，在斜率 $g'(t) = \textrm{sign}(F_Q(t) - F_P(t)) \in \{\pm 1\}$ 处达到 $\int |F_P(t) - F_Q(t)|\,dt$。 $\blacksquare$
:::

::: {.slide title="验证一维传输：CDF 面积对 36 变量 LP"}
[Six-Point Worked Example]{.kicker}

在六点基准上，五个 CDF 差之和（$0.25 + 0.35 + 0.50 + 0.35 + 0.25 = 1.7$）、求解 36 变量线性规划、以及评估单调分位数耦合，全都返回 $W_1 = 1.7000$：

@!divergences-distances-w1
:::

::: {.slide title="平方代价 W₂ 与 Fréchet 初始距离"}
[Strict Convexity & Gaussian Closed Form]{.kicker}

::: {.cols .vc}
::: {.col}
把 $|x - y|$ 换成平方距离 $\|x - y\|^2$ 定义了 **Wasserstein-2（$W_2$）**：

$$W_2^2\big(\mathcal{N}(\mu_1, \sigma_1^2), \mathcal{N}(\mu_2, \sigma_2^2)\big) = (\mu_1 - \mu_2)^2 + (\sigma_1 - \sigma_2)^2$$

- **一维严格不交叉：** 对 $x < x'$ 与 $y < y'$，消除交叉节省 $2(x' - x)(y' - y) > 0$，使单调分位数耦合严格唯一。
- **Fréchet 初始距离（FID）：** 多元高斯 $W_2^2$ 在特征空间中评估图像生成器。
:::

::: {.col .fig}
@fig:ch37-info-w2-uncrossing-fid
:::
:::
:::

::: {.slide title="熵正则化与 Gibbs 核"}
[Fast Differentiable Transport]{.kicker}

在维度 $n \ge 2$ 中，不存在一维 CDF 公式，且求解 $N^2$ 个变量的线性规划代价为 $\mathcal{O}(N^3 \log N)$。**熵最优传输**（Cuturi, 2013）加入强度为 $\varepsilon > 0$ 的熵惩罚以鼓励光滑方案：

$$\min_{\boldsymbol{\gamma} \in \Pi(\mathbf{p}, \mathbf{q})} \sum_{i,j=1}^N \gamma_{ij} C_{ij} + \varepsilon \sum_{i,j=1}^N \gamma_{ij}(\log \gamma_{ij} - 1)$$

- **拉格朗日对角缩放解：** 对行和 $\sum_j \gamma_{ij} = p_i$ 引入乘子 $\xi_i$、对列和 $\sum_i \gamma_{ij} = q_j$ 引入乘子 $\zeta_j$，并令 $\frac{\partial \mathcal{L}}{\partial \gamma_{ij}} = C_{ij} + \varepsilon \log \gamma_{ij} - \xi_i - \zeta_j = 0$，得：
  $$\gamma_{ij} = e^{\xi_i/\varepsilon} e^{-C_{ij}/\varepsilon} e^{\zeta_j/\varepsilon} \iff \boldsymbol{\gamma}_\varepsilon = \textrm{diag}(\mathbf{a})\,\mathbf{K}\,\textrm{diag}(\mathbf{b}), \qquad K_{ij} = e^{-C_{ij}/\varepsilon}$$
- 最优正则化耦合就是逐元素的 **Gibbs 核** $\mathbf{K} = e^{-\mathbf{C}/\varepsilon}$ 经正的行、列向量 $\mathbf{a}, \mathbf{b} > \mathbf{0}$ 重缩放的结果。
:::

::: {.slide title="Sinkhorn 矩阵缩放与 ε 权衡"}
[Alternating Marginal Projections]{.kicker}

::: {.cols .vc}
::: {.col}
要在 $\boldsymbol{\gamma}_\varepsilon = \textrm{diag}(\mathbf{a})\mathbf{K}\textrm{diag}(\mathbf{b})$ 上强制 $\boldsymbol{\gamma}_\varepsilon^\top\mathbf{1} = \mathbf{q}$ 与 $\boldsymbol{\gamma}_\varepsilon\mathbf{1} = \mathbf{p}$，**Sinkhorn–Knopp** 交替执行两次 $\mathcal{O}(N^2)$ 的矩阵—向量除法：

$$\mathbf{b} \leftarrow \frac{\mathbf{q}}{\mathbf{K}^\top \mathbf{a}}, \qquad \mathbf{a} \leftarrow \frac{\mathbf{p}}{\mathbf{K}\mathbf{b}}$$

- **GPU 上可微：** 梯度直接穿过展开的 Sinkhorn 步骤反向传播。
- **$\varepsilon$ 权衡：** 大 $\varepsilon$ 收敛快但把 $\boldsymbol{\gamma}_\varepsilon$ 涂抹得模糊；小 $\varepsilon \to 0$ 恢复精确 LP，但步数增长飞快（从 $\varepsilon = 0.5$ 到 $0.1$ 超过 $800\times$）。
:::

::: {.col .fig}
@fig:ch37-info-sinkhorn-gibbs-scaling
:::
:::
:::

::: {.slide title="六点网格上 Sinkhorn 随 ε 的收敛"}
[Sharpness vs. Iteration Budget]{.kicker}

用平方代价 $C_{ij} = (x_i - x_j)^2$（$10$ 条单调路线上 $W_2^2 = 3.50000$），把 $\varepsilon$ 从 $2.0$ 降到 $0.1$，热图锐化为精确的阶梯，而迭代次数从 $50$ 增至 $\sim 150{,}000$：

@!divergences-distances-sinkhorn
:::

::: {.slide title="固定核对 critic：维数灾难"}
[Statistical & Computational Trade-Offs]{.kicker}

::: {.cols .vc}
::: {.col}
- **固定核 MMD：** 闭式 $\mathcal{O}(N^2)$ U 统计量，在任何维度 $n$ 都有**与维度无关的样本误差 $\mathcal{O}(N^{-1/2})$**，但尾部梯度在 $d \gg \ell$ 时消失。
- **Wasserstein-1（$W_1$）：** 在所有距离 $d$ 上梯度都是单位大小，但经验样本 $W_1$ 在 $n > 2$ 时遭受**维数灾难 $\mathcal{O}(N^{-1/n})$**（在 WGAN 中需要限制到神经 critic）。
:::

::: {.col .fig .big}
@fig:ch37-info-mmd-vs-w1-dimension
:::
:::
:::

::: {.slide title="概念自测：经验 TV、一维 W₁ 与 critic"}
[Check Your Understanding]{.kicker}

测试你对 IPM 与最优传输的理解：

1. **经验总变差的失败：** 你从 $\mathcal{N}(0, 1)$ 独立抽取两份各 $N = 1{,}000$ 个点的样本。两个经验分布 $\hat{P}_N$ 与 $\hat{Q}_N$ 之间的精确总变差距离是多少？无偏 RBF-$\textrm{MMD}^2$ 估计量又报告什么？
2. **重缩放下的一维 Wasserstein 对 TV：** 对支撑在原子 $\{0, 1, 2\}$ 上的 $P = (0.6, 0.3, 0.1)$ 与 $Q = (0.2, 0.5, 0.3)$，计算 $\textrm{TV}(P, Q)$ 与 $W_1(P, Q)$。若原子拉伸为 $\{0, 2, 4\}$，两个量各发生什么变化？
3. **方差平移的最优 critic：** 对 $P = \mathcal{N}(0, 1)$ 与 $Q = \mathcal{N}(0, 4)$，一维单调耦合把 $X$ 映到 $Y = 2X$。用该耦合计算 $W_1(P, Q)$，并指出最优的 1-Lipschitz critic $g^\star(x)$。
:::

::: {.slide title="概念自测：经验 TV、一维 W₁ 与 critic（续）"}
[Check Your Understanding]{.kicker}

::: {.d2l-note}
**答案：**

1. **经验 TV：** 由于连续抽样几乎必然不共享任何点，第一份样本的示性函数给出 $\textrm{TV}(\hat{P}_N, \hat{Q}_N) = 1.0$，而无偏 RBF-$\textrm{MMD}^2$ 抵消一阶噪声，报告 $\approx 0.000 \pm 0.002$。
2. **三原子上的 $W_1$：** $\textrm{TV} = 0.4$。CDF 为 $F_P = (0.6, 0.9, 1.0)$ 与 $F_Q = (0.2, 0.7, 1.0)$，单位区间上的间隙为 $|F_P - F_Q| = (0.4, 0.2)$，故 $W_1 = 0.4(1) + 0.2(1) = 0.6$。把原子拉伸为 $\{0, 2, 4\}$ 使区间宽度加倍（$\Delta x = 2$），$W_1 \to 1.2$ 加倍，而 $\textrm{TV} = 0.4$ 保持不变。
3. **高斯方差平移：** 在 $Y = 2X$ 下，$|X - Y| = |X|$，故 $W_1 = \mathbb{E}_{X \sim \mathcal{N}(0,1)}[|X|] = \sqrt{2/\pi} \approx 0.798$。因为 $F_P(t) < F_Q(t)$（$t < 0$）而 $F_P(t) > F_Q(t)$（$t > 0$），最优 critic 的斜率为 $g'(t) = -\textrm{sign}(t)$，得 $g^\star(x) = -|x|$（把过宽的样本向内拉）。
:::
:::

::: {.slide title="总结：积分概率度量与传输"}
[Key Takeaways]{.kicker}

| 方法 / 距离 | 数学定义 | 样本复杂度 / 计算 | 几何范围与深度学习角色 |
|:--|:---|:---|:---|
| **IPM 模板** | $\sup_{g \in \mathcal{G}}(\mathbb{E}_P[g] - \mathbb{E}_Q[g])$ | 由审计师类 $\mathcal{G}$ 的丰富度决定 | 统一 TV（$|g|\le 1/2$）、MMD（RKHS 球）与 $W_1$（$\textrm{Lip}_1$） |
| **核 MMD** | $\|\mathbf{m}_P - \mathbf{m}_Q\|_2 = (\mathbb{E}[k_{PP} + k_{QQ} - 2k_{PQ}])^{1/2}$ | 任何维度 $n$ 上 $\mathcal{O}(N^{-1/2})$；闭式 U 统计量 | RBF 核具有特征性；适合双样本检验，$d \gg \ell$ 时平坦 |
| **Wasserstein-1（$W_1$）** | $\inf_{\gamma \in \Pi(P,Q)} \mathbb{E}_\gamma\|x-y\| = \sup_{\|g\|_{\textrm{Lip}}\le 1}(\mathbb{E}_P g - \mathbb{E}_Q g)$ | 一维：$\int |F_P - F_Q|\,dt$；$n$ 维：$\mathcal{O}(N^{-1/n})$ 经验收敛率 | 在所有距离 $d$ 上斜率恒为一；WGAN 的基础 |
| **Wasserstein-2（$W_2$）** | $(\inf_{\gamma \in \Pi(P,Q)} \mathbb{E}_\gamma\|x-y\|^2)^{1/2}$ | 一维中单调方案唯一；高斯 Fréchet 距离闭式 | 惩罚交叉路径；支撑 FID 评估与流匹配 OT |
| **Sinkhorn 熵 OT** | $\min_{\gamma \in \Pi(\mathbf{p},\mathbf{q})} \langle \boldsymbol{\gamma}, \mathbf{C} \rangle + \varepsilon \langle \boldsymbol{\gamma}, \log \boldsymbol{\gamma} - \mathbf{1} \rangle$ | $\boldsymbol{\gamma}_\varepsilon = \textrm{diag}(\mathbf{a})e^{-\mathbf{C}/\varepsilon}\textrm{diag}(\mathbf{b})$；每步 $\mathcal{O}(N^2)$ | 快速、GPU 可微传输；以模糊（$\varepsilon$）换迭代次数 |
:::
