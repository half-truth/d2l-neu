# 互信息的估计
:label:`sec_mdl-mi-estimation`

迄今为止我们计算的每一个互信息都来自闭式联合密度。实践中,数据从不会自带密度。我们拿到的是一批成对的样本,例如口语句子与其转写文本,或搜索查询与回答它的文档,并且仅凭这些样本,我们想量化一对中的一个成员向另一个透露了多少信息。表示学习又把这一点向前推进了一步:它训练模型使这份共享信息变大,从而把估计本身变成了训练目标。

一个大家熟悉的对比损失让这一挑战变得具体。SimCLR 和 CLIP 这类系统在同一个样本的成对*视图*上训练,例如一张照片的两个随机裁剪,或一幅图像与其说明文字。给定一个视图,模型要在 $128$ 个候选组成的批次中辨认出其真正的配对对象,做法是最小化一个被称为 InfoNCE 损失的交叉熵损失。论文常常把这个损失从 $\ln 128 = 4.85$ 中减去,并将差值报告为两个视图之间的互信息。然而无论两个视图实际共享多少信息,这个差值都不可能超过 $4.85$ nats:一个每次都选对配对的模型只证明了它能够区分 $128$ 个候选。因为我们既在这样的量上训练模型,又把它们解读为测量值,所以我们需要区分真正的测量与下界,并区分界的松弛量与学习模型的误差。

从样本估计互信息主要有两条路。直接做法对样本计数,无论是在直方图小格内还是在最近邻区域内;它对低维变量之间的小信息量效果不错,但面对向量就会失效。第二种做法用一个学习到的模型代替未知的密度,该模型的构造使得所得期望成为 $I(X; Y)$ 的一个下界,然后最大化这个下界。两个结果为本章余下内容奠定基础:任何估计器在不作分布假设时所能保证的根本极限(:numref:`subsec_mdl-mi-distribution-free`),以及 InfoNCE 损失背后的变分下界及其对数上限(:numref:`sec_mdl-infonce`)。

```{.python .input #mdl-mi-estimation-estimating-mutual-information-1}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #mdl-mi-estimation-estimating-mutual-information-1}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #mdl-mi-estimation-estimating-mutual-information-1}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #mdl-mi-estimation-estimating-mutual-information-1}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #mdl-mi-estimation-estimating-mutual-information-3}
from scipy.spatial.distance import cdist
from scipy.special import digamma, logsumexp
```

## 已知信息量的样本对

要公平地评价一个估计器,我们需要一个互信息精确已知的基准。本节通篇使用
:numref:`subsec_mdl-mi-gaussian` 中相关系数为 $\rho$ 的标准二元高斯样本对,它共享

$$I(X; Y) = -\tfrac{1}{2}\log\left(1 - \rho^2\right)$$

nats:$\rho = 0.9$ 时为 $0.83$ nats,$\rho = 0.99$ 时为 $1.96$ nats。本节中所有对数均为自然对数。

我们将要推导的变分下界依赖于*逐点互信息*
(:numref:`subsec_mdl-pmi`),
$\textrm{pmi}(x, y) = \log \frac{p(x, y)}{p(x)\,p(y)}$,它衡量一个具体的样本对 $(x, y)$ 在联合分布下比在独立假设下更可能出现的程度。对我们这个标准高斯样本对而言,pmi 是一个简单的二次函数:

$$\textrm{pmi}(x, y) = -\tfrac{1}{2}\log(1 - \rho^2) - \frac{x^2 - 2\rho x y + y^2}{2(1 - \rho^2)} + \frac{x^2 + y^2}{2}.$$

由这个定义可以立即得到两条恒等式。第一,把 $\textrm{pmi}(x, y)$ 对从联合分布中抽取的样本对求平均,得到 $I(X; Y)$。第二,把它的指数 $e^{\textrm{pmi}(x, y)}$ 对 $x$ 与 $y$ 的*独立*抽取求平均,得到 $1$,因为 $p(x)\,p(y)\,e^{\textrm{pmi}(x, y)} = p(x, y)$ 的积分是 $1$。让我们在样本上验证这两条恒等式。对于第二条,我们通过把每个 $x$ 与数组中下一个样本的 $y$ 配对来打破相关性。我们称这些为*错配样本对*;每一个都是 $P_X \otimes P_Y$ 的独立抽取,以后凡是下界需要独立样本对时,我们都会复用这个简单的技巧。

```{.python .input #mdl-mi-estimation-estimating-mutual-information-2}
def gauss_pair(rng, rho, n):
    """Samples of the standard Gaussian pair; n is a count or a shape."""
    x = rng.standard_normal(n)
    y = rho * x + np.sqrt(1 - rho**2) * rng.standard_normal(n)
    return x, y

def mi_gauss(rho):
    """I(X;Y) of the pair, in nats."""
    return -0.5 * np.log(1 - rho**2)

def pmi_gauss(x, y, rho):
    """Pointwise mutual information pmi(x, y) of the pair, in nats."""
    c = 1 - rho**2
    return (-0.5 * np.log(c) - (x**2 - 2 * rho * x * y + y**2) / (2 * c)
            + (x**2 + y**2) / 2)

rng = np.random.default_rng()
x, y = gauss_pair(rng, 0.9, 200_000)
print(f'I(X;Y) = {mi_gauss(0.9):.3f} nats, mean pmi over pairs = '
      f'{pmi_gauss(x, y, 0.9).mean():.3f}')
print(f'mean exp(pmi) over independent pairs = '
      f'{np.exp(pmi_gauss(x, np.roll(y, 1), 0.9)).mean():.3f}')
```

两个样本均值都与理论值吻合到大约 $0.01$ 以内。本节中每一个变分下界都建立在这两条恒等式之上,而给我们带来几乎全部统计麻烦的正是第二条。在 $\rho = 0.9$ 时,$e^{\textrm{pmi}}$ 表现良好:它在独立样本对上的方差是 $e^{2I} - 1$(练习 :exref:`ex_mdl-mi-estimation-heavy-tails`),这里只有 $4.3$。然而当 $I = 6$ 时,这个方差会暴涨到 $160{,}000$,使同样的 $200{,}000$ 样本均值带有大约 $0.9$ 的不确定度。

## 非参数估计
:label:`sec_mdl-mi-hard`

从数据估计概率分布最直接的方式是统计有多少样本落入空间的各个区域。关键的设计选择在于如何定义这些区域。我们从最简单的选择开始：一个固定的网格。

### 直方图
:label:`subsec_mdl-mi-high-dim`

直方图估计器把每个变量的取值范围划分为 $b$ 个等宽区间,数出有多少样本落入 $b \times b$ 个小格中的每一个,再把所得的经验频率代入互信息的离散公式。尽管简单,这个估计器却受到两个方向相反、相互竞争的偏差影响。

第一个偏差把估计*向下*拉。用小格编号代替连续取值相当于对 $X$ 施加一个确定性函数,而根据数据处理不等式(:numref:`subsec_mdl-dpi`),$X$ 的任何函数与 $Y$ 分享的信息至多与 $X$ 本身一样多。因此分箱只会破坏信息,而且当相关性的范围窄于一个小格时损失会很严重。例如在 $\rho = 0.99$ 时,给定 $x$ 后 $y$ 的条件标准差是 $\sqrt{1 - \rho^2} = 0.14$。把一个大致横跨 $[-4.5, 4.5]$ 的样本分成 $10$ 个小格,每格宽 $0.9$,是条件散布宽度的六倍多。

第二个偏差把估计*向上*拉。这个代插估计量是经验联合表与其行列边缘分布之积之间的 KL 散度,因此总是非负的,只有当表完全可分解时才等于零。即使 $X$ 与 $Y$ 完全独立,随机抽样波动也会阻止表精确分解,于是噪声冒充成了相关性。每个小格包含的样本越少,这种向上偏差就越严重。

除了这两种误差之外,直方图还有一个硬上限。它的估计不可能超过分箱后 $X$ 的熵,而 $b$ 个小格至多承载 $\log b$ nats:十个格子只有 $2.30$ nats,无论 $X$ 与 $Y$ 的关联多么紧密。在本节的每一个估计器中我们都会遇到这种上限的某个版本:任何方法能够报告的信息量都不会超过它能区分的状态数的对数。

让我们把这个估计器实现为 `binned_mi`,并用 $b = 10$、$40$、$160$ 在来自四个分布的 $200{,}000$ 个样本上测试它:一个独立样本对、$\rho = 0.9$ 和 $\rho = 0.99$ 的高斯样本对,以及来自
:numref:`sec_mdl-mi-nonlinear-correlation` 的抛物线样本对 $Y = X^2 + 0.3\,\epsilon$,后者的线性相关为零却共享 $1.141$ nats。

```{.python .input #mutual-information-gaussian-binned}
def binned_mi(x, y, bins):
    """Plug-in MI of the bins x bins histogram of (x, y), in nats."""
    p = np.histogram2d(x, y, bins=bins)[0] / len(x)       # cell frequencies
    q = p.sum(axis=1, keepdims=True) * p.sum(axis=0, keepdims=True)
    nz = p > 0                                            # occupied cells
    return float((p[nz] * np.log(p[nz] / q[nz])).sum())

mi_parabola = 1.141  # by quadrature, sec_mdl-mi-nonlinear-correlation
n = 200_000
x = rng.standard_normal(n)
pairs = {'rho = 0': (gauss_pair(rng, 0.0, n), 0.0),
         'rho = 0.9': (gauss_pair(rng, 0.9, n), mi_gauss(0.9)),
         'rho = 0.99': (gauss_pair(rng, 0.99, n), mi_gauss(0.99)),
         'parabola': ((x, x**2 + 0.3 * rng.standard_normal(n)), mi_parabola)}
print('pair        truth  b = 10  b = 40  b = 160')
for name, ((u, v), truth) in pairs.items():
    print(f'{name:10}  {truth:5.3f}'
          + ''.join(f'  {binned_mi(u, v, b):6.3f}' for b in (10, 40, 160)))
```

两种偏差在表中都表现得很明显。$b = 10$ 时,每个相关的样本对读数都偏低:在 $\rho = 0.9$ 时大约是 $0.6$ 而非 $0.83$ nats,在 $\rho = 0.99$ 和抛物线样本对上只有真值的一半左右。$b = 160$ 时,独立样本对被记上了百分之几 nats 的信息,而 $\rho = 0.9$ 的样本对实际上超过了真值,这是单纯粗分箱绝不会造成的。$\rho = 0.99$ 且 $b = 160$ 时,估计落在真值约 $0.01$ 以内,但那只是靠两个相反误差的幸运抵消;上一行用同样的网格就出现了明显的超出。当真值未知时,表中的任何信息都告诉我们该相信哪一列。

第三个弱点是对坐标的敏感性。对任一变量施加可逆变换不会改变互信息
(:numref:`sec_mdl-mi-nonlinear-correlation`),却会使固定宽度的网格发生畸变。假设我们在 $\rho = 0.9$ 的高斯样本对中把 $x$ 换成 $x^3$。$200{,}000$ 个标准正态抽取中的最大值约为 $\pm 4.5$,所以 $x^3$ 大致横跨 $\pm 90$。于是 $40$ 个等宽小格中每个宽约 $4.5$,这会把大约九成的样本挤进零点附近的两个或三个小格里。一个干净的修正办法是对*秩*分箱,即每个值在排序后的样本中的位置。任何严格递增的映射都保持秩不变,而每个秩小格自动含有相同数量的样本。

```{.python .input #mdl-mutual-information-mutual-information-as-nonlinear-correlation-2}
x, y = gauss_pair(rng, 0.9, n)
rank = lambda a: np.argsort(np.argsort(a))       # position in sorted order
print(f'true I = {mi_gauss(0.9):.3f} nats; histograms with b = 40:')
for name, u in (('x', x), ('x**3', x**3)):
    print(f'{name:4}: correlation {np.corrcoef(u, y)[0, 1]:.3f}, '
          f'raw {binned_mi(u, y, 40):.3f}, '
          f'ranks {binned_mi(rank(u), rank(y), 40):.3f} nats')
```

尽管真实互信息保持 $0.830$ nats 不变,把 $x$ 立方会把线性相关从 $0.90$ 降到约 $0.7$,并把原始直方图估计砍到 $0.3$ 到 $0.5$ nats 之间(具体数值取决于决定小格跨度的少数极端抽取)。相比之下,对秩分箱对 $x$ 和 $x^3$ 给出完全相同的估计,一位不差,并保持在真值的 $0.02$ nats 以内。

秩解决了坐标问题,但没有什么能挽救直方图的高维困境。一对五维向量需要一张十维的网格;每个轴上只放十个格子就会产生 $10^{10}$ 个小格,对任何现实的样本量来说,其中几乎所有小格都是空的。要处理向量,估计器必须让数据自己来设定分辨率:在样本稠密处用小区域,在稀疏处用大区域。

### KSG 估计器
:label:`subsec_mdl-ksg`

:citet:`Kraskov.Stogbauer.Grassberger.2004` 提出的估计器称为 KSG,它用围绕每个数据点的自适应最近邻区域代替固定的直方图小格。它是低维变量样本对的标准非参数工具。(首次阅读时可以跳过本小节和下一小节。)

KSG 用最大的坐标差(切比雪夫距离,即 $\ell_\infty$ 距离)来度量距离,这样半径为 $r$ 的球在二维中是一个正方形,在高维中是一个超立方体。围绕每个样本点 $i$,我们在联合的 $(x, y)$ 空间中画出能够到其第 $m$ 个最近邻的最小方框,并令 $r_i$ 表示该方框的半宽。按构造,这个方框包含 $n$ 个样本中 $m/n$ 的比例,给出了 $(x_i, y_i)$ 附近联合概率质量的局部估计。

接下来,我们在完全相同的尺度 $r_i$ 上度量两个边缘概率。令 $n_x^{(i)}$ 为严格落在竖直条带 $|x - x_i| < r_i$ 内的其他样本数,$n_y^{(i)}$ 为严格落在水平条带 $|y - y_i| < r_i$ 内的其他样本数。共享半宽 $r_i$ 正是让原始计数能够充当概率密度的关键:如果密度在整个方框内近似恒定,那么方框含有约 $p(x_i, y_i)\,(2r_i)^2$ 的概率质量,而两个条带各含约
$p(x_i)\,2r_i$ 和 $p(y_i)\,2r_i$。当我们用方框比例除以两个条带比例之积时,几何因子 $2r_i$ 相互抵消。取对数便得到纯粹通过计数算出的逐点互信息的局部估计。:numref:`fig_mdl-ksg-box` 在单个点上展示了这三个计数。

![单个样本点 $i$(星形)处的 KSG 计数,取 $m = 3$。半宽为 $r_i$ 的方框到达联合平面上的第三个最近邻(其左边缘上的圆环,它位于水平条带内,只计入 $n_y^{(i)}$),同时有两个邻居严格落在方框内部。同一半宽的竖直条带容纳 $n_x^{(i)}$ 个其他样本,水平条带容纳 $n_y^{(i)}$ 个(蓝点与绿点只落在一个条带中)。估计器的每一项近似为 $\log\frac{m/n}{(n_x/n)(n_y/n)}$,即由计数算出的逐点互信息。](../img/mdl-it-ksg-box.svg)
:label:`fig_mdl-ksg-box`

把所有 $n$ 个点上的这些局部对数比值取平均,再加上一个有限样本修正,就得到 $I(X; Y)$ 的估计。对小计数取对数是有偏的对数概率估计:对于到达 $n - 1$ 个邻居中第 $m$ 个的方框,期望对数概率质量是 $\mathbb{E}[\log p] = \psi(m) - \psi(n)$ 而非 $\log(m/n)$,其中 $\psi = (\log \Gamma)'$ 是 digamma 函数(推导从略)。把对数换成 $\psi$ 便得到 KSG 估计器:

$$\hat{I}_{\textrm{KSG}} = \psi(m) + \psi(n) - \frac{1}{n} \sum_{i=1}^{n} \left(\psi\left(n_x^{(i)} + 1\right) + \psi\left(n_y^{(i)} + 1\right)\right).$$
:eqlabel:`eq_mdl-ksg`

由于当 $j$ 较大时 $\psi(j) \approx \log j$,每一项近似为 $\log\frac{m\,n}{n_x^{(i)}\, n_y^{(i)}}$,与方框比例对条带比例之积的局部对数比值一致。条带项内的 $+1$ 把它们与方框对齐:$\psi(m)$ 对应边界恰好穿过第 $m$ 个邻居的方框,因此严格含有 $n_x^{(i)}$ 个点的条带被视作边界穿过第 $(n_x^{(i)} + 1)$ 个点。两个条带计数都使用严格不等式并排除点 $i$ 本身,所以正好落在条带边界上的邻居不会被计入。由于每个半径 $r_i$ 都自动适应局部样本密度,不存在需要调节的小格宽度或核带宽。

我们可以用 `cdist` 从 $x$ 和 $y$ 的 $n \times n$ 切比雪夫距离矩阵中一次性算出所有邻居计数,并对两个矩阵取逐元素最大值得到联合距离。

```{.python .input #mdl-mutual-information-the-curse-of-estimation}
def ksg_counts(x, y, m=5):
    """Strip counts n_x, n_y of every sample point; x, y are (n, d)."""
    dx, dy = cdist(x, x, 'chebyshev'), cdist(y, y, 'chebyshev')
    d = np.maximum(dx, dy)                       # joint Chebyshev distance
    np.fill_diagonal(d, np.inf)
    r = np.partition(d, m - 1, axis=1)[:, m - 1]  # half-width: m-th neighbor
    n_x = (dx < r[:, None]).sum(axis=1) - 1      # strict, self excluded
    n_y = (dy < r[:, None]).sum(axis=1) - 1
    return n_x, n_y

def ksg_mi(x, y, m=5):
    """KSG nearest-neighbor estimate of I(X;Y) in nats; x, y are (n, d)."""
    n_x, n_y = ksg_counts(x, y, m)
    return float(digamma(m) + digamma(len(x))
                 - (digamma(n_x + 1) + digamma(n_y + 1)).mean())
```

Because every summand in :eqref:`eq_mdl-ksg` depends solely on neighbor counts,
counting alone places a hard ceiling on what KSG can report.

**命题(KSG 的样本量上限)。** *对任何由 $n$ 个点组成的样本,只要同一 Joint 距离没有并列,即从同一点出发没有两个联合距离相等,*

$$\hat{I}_{\textrm{KSG}} \leq \psi(n) - \psi(m),$$
:eqlabel:`eq_mdl-ksg-ceiling`

*且当 $Y = X$ 时取等号。*

**证明。**在没有距离并列时,恰好有 $m - 1$ 个样本到点 $i$ 的距离严格小于其第 $m$ 个邻居。由于联合切比雪夫距离是两个坐标距离中较大者,这 $m - 1$ 个点都同时满足 $|x_j - x_i| < r_i$ 和 $|y_j - y_i| < r_i$,因此同时位于两个条带中:$n_x^{(i)} \geq m - 1$ 且 $n_y^{(i)} \geq m - 1$。因为 $\psi$ 严格递增,每一项至多为 $\psi(m) + \psi(n) - 2\psi(m) = \psi(n) - \psi(m)$。当 $Y = X$ 时,联合距离与边缘距离重合,两个条带都只含严格位于方框内的那 $m - 1$ 个点,每一项都达到上界。$\blacksquare$

对 $n = 2{,}000$、$m = 5$,这个上限是 $\psi(2000) - \psi(5) = 6.09$ nats,接近 $\log(n/m) = 5.99$。即使对 $Y = X$ 且 $X$ 连续的情形——其真实互信息为无穷大——KSG 也只报告 $6.1$ nats,而把样本量翻倍只会使这个上限提高约 $\log 2$。我们再次看到了直方图的 $\log b$ 上限,只不过这次是以自适应邻域代替小格:一个基于邻居计数的估计器至多能报告样本所能提供的不同邻域数的对数,大约是 $n/m$。

### 高维中的 KSG
:label:`subsec_mdl-ksg-dimension`

遗憾的是,在更高维度中,KSG 会远在其样本量上限之前就失效,原因在于几何。考虑高斯样本对的 $d$ 个独立副本,每个副本取 $\rho = 0.9$,于是 $X$ 和 $Y$ 是 $d$ 维向量。由于对数密度比分裂为 $d$ 个独立项之和,互信息在独立坐标之间是可加的,真值为 $d \times 0.83$ nats。

KSG 依赖于联合密度与边缘密度在每个邻居方框内近似恒定,这一假设随维度增长而崩塌。取 $n = 2{,}000$、$m = 5$,每个方框捕获样本的 $m/n = 0.0025$。如果点均匀分布在 $2d$ 维中,这样一个方框在每个轴上会横跨数据宽度的 $(m/n)^{1/(2d)}$:$d = 1$ 时为 $0.05$,$d = 4$ 时跳到 $0.47$,$d = 16$ 时达到 $0.83$。然而相关性存在于 $y = \rho x$ 附近的狭窄带内:给定 $x$,$y$ 的每个坐标的标准差为 $\sqrt{1 - \rho^2} = 0.44$,约为样本总跨度(约 $-3.3$ 到 $3.3$)的 $0.07$。一个比这条带宽许多倍的方框会像过粗的直方图小格一样把相关性涂抹掉。让我们对 $d = 1, 2, 4, 8, 16$ 在 $2{,}000$ 个样本上运行 KSG,记录估计值与平均条带计数,以及达到上限的 $Y = X$ 情形。

```{.python .input #mdl-mi-estimation-ksg-in-dimension}
n, rho = 2000, 0.9
print(' d  true I    KSG  mean strip count')
for dim in (1, 2, 4, 8, 16):
    x, y = gauss_pair(rng, rho, (n, dim))        # dim independent pairs
    n_x, n_y = ksg_counts(x, y)
    print(f'{dim:2d}  {dim * mi_gauss(rho):6.2f}  {ksg_mi(x, y):5.2f}  '
          f'{(n_x.mean() + n_y.mean()) / 2:16.1f}')
x = rng.standard_normal((n, 1))
print(f'Y = X:  KSG = {ksg_mi(x, x):.2f}, '
      f'ceiling psi(n) - psi(m) = {digamma(n) - digamma(5):.2f} nats')
```

在一维和二维中,KSG 与真值之差保持在约 $0.1$ nat 以内。到 $d = 4$ 时,它降到约 $2.5$ nats,而真值是 $3.3$,低了将近整整一个 nat。此后它停滞不前:在 $d = 8$ 和 $d = 16$,尽管真实互信息从 $6.6$ 翻倍到 $13.3$,KSG 报告的仍略低于 $3$ nats。注意这里挡住它的并不是样本量上限,因为 $3$ nats 远小于为 $Y = X$ 打印出的 $6.1$ nat 上限的一半。

平均条带计数揭示了估计为何停滞。每一项近似为 $\log\frac{m\,n}{n_x n_y}$,所以估计值只有在边缘条带变空时才能攀升。条带计数从 $d = 1$ 时的约 $70$ 个点降到 $d = 4$ 时的约 $31$ 个,然后在 $26$ 附近趋于平稳。要让 $d = 16$ 时的方框保持 $d = 1$ 时那样的局部性,我们需要 $m/n = 0.05^{32}$,也就是大约 $10^{42}$ 个点的样本。维持局部邻域所需的样本量随维度呈指数增长。

### 分布式无关估计的极限
:label:`subsec_mdl-mi-distribution-free`

也许一个更聪明的估计器能绕过这一瓶颈。为了检验这个希望,让我们要求比精确测量更弱的东西:*下界*。具体地说,我们寻找一个由 $n$ 个样本决定的函数 $B$,使得 $B \leq I(X; Y)$ 以至少 $0.95$ 的概率对样本对 $(X, Y)$ 的*每一个分布*都成立。(任何高于 $1/2$ 的置信水平都可以。)下界同样正是表示学习想要的东西,因为我们想确信两个视图共享大量信息。

最简单的情形就已经揭示了根本性的障碍。取离散变量 $X$ 并令 $Y = X$,于是 $I(X; Y) = H(X)$。如果一个估计器把离散符号当作没有内建度量或顺序的任意标签,它就无法利用*出现了哪些*符号。它能考察的只有重复的模式:有多少个不同的值出现了一次,出现了两次的有多少,依此类推。这个摘要称为样本的*类型*,我们假设 $B$ 只依赖于它。短短四步即可确立这个极限,其中第三步是真正的关键:

1. 设 $X$ 在 $M$ 个符号上均匀分布,抽取 $n$ 个样本。任意给定的一对抽取以 $1/M$ 的概率碰撞,于是由并集界,$n(n-1)/2$ 个样本对中*某*一对重合的概率至多为 $n(n-1)/(2M)$。
1. 把 $0.95$ 的保证用于 $M = n^2$ 个符号的均匀分布,其熵为 $2 \log n$:在来自*这个*分布的样本上,$B \leq 2 \log n$ 以至少 $0.95$ 的概率成立。
1. 由第一步,从 $M = n^2$ 个符号中抽取的 $n$ 个样本以大于 $\tfrac{1}{2}$ 的概率由 $n$ 个互不相同的值组成。由于概率之和超过 $1$ 的两个事件必然相交,故至少存在一个全相异的样本使 $B \leq 2 \log n$。
1. 每个由 $n$ 个互异值组成的样本都有完全相同的类型,因此 $B$ 在*每一个*全相异样本上必须返回相同的值(至多 $2 \log n$),无论实际生成它的分布是什么。

现在在一个 $M = 2^{256}$ 个符号的均匀分布上检验这个界,其熵为 $256 \ln 2 = 177$ nats。取 $n = 10^6$ 个样本,所有抽取互不相同的概率至少为 $1 - 4.3 \times 10^{-66}$,而在这样的样本上 $B$ 至多能证明 $2 \log 10^6 = 27.6$ nats。一百万个样本无法保证 $177$ nats;事实上连 $30$ 都保证不了。练习
:exref:`ex_mdl-mutual-information-entropy-bounds-samples` 把这个常数进一步收紧,并问需要多少样本才够。

:citet:`McAllester.Stratos.2020` 在不把估计器限制为只依赖样本类型的前提下证明了一般定理:

> **定理(McAllester–Stratos,非正式)。**任何在固定置信水平下、由 $n$ 个样本成立的对 $I(X; Y)$ 的分布式无关下界都是 $O(\log n)$。

互信息的不变性正是这道屏障的根源。因为对 $X$ 或 $Y$ 的任何可逆变号(重标记)都不改变 $I(X; Y)$
(:numref:`sec_mdl-mi-nonlinear-correlation`),一个对坐标不作任何假设的估计器必须在每一种可能的重标记下表现一致,于是只剩下重复的模式可用。要突破 $O(\log n)$,估计器必须对数据假设点什么。KSG 假设坐标距离有意义且密度光滑,由此得到的估计不具备有限样本保证。:numref:`sec_mdl-mi-variational-bounds` 的变分下界可以报告大于 $\log n$ 的数字,而在
:numref:`subsec_mdl-exact-critics` 中我们将看到,当它们真这么做时,能在多大程度上被信任。

### 压缩阶段之争
:label:`subsec_mdl-compression-debate`

我们刚刚看到的两个局限——依赖坐标的直方图与对数样本上限——为一度闻名于深度学习界的一场争论提供了注解。:citet:`Shwartz-Ziv.Tishby.2017` 在 $12$ 比特的 $4{,}096$ 个二值模式上训练了一个小型分类器,在整个训练过程中把每个隐藏层 $Z$ 的激活分箱,并画出输入 $X$ 与标签 $Y$ 的 $I(X; Z)$ 和 $I(Y; Z)$ 的估计。他们观察到一个短暂的*拟合*阶段,其中两个量都上升;随后是一个漫长的*压缩*阶段,其中 $I(X; Z)$ 下降而 $I(Y; Z)$ 保持高位,并提出这种压缩解释了深度网络为何能泛化。后来,
:citet:`Saxe.Bansal.Dapello.ea.2018` 证明这个压缩阶段在使用 $\tanh$ 这类饱和激活时出现,而在 ReLU 激活下消失,尽管 ReLU 网络的泛化能力同样好。

直方图到底在测量什么?在确定性网络中,分箱后的激活 $Z_{\textrm{bin}}$ 是输入 $X$ 的确定性函数。于是 $H(Z_{\textrm{bin}} \mid X) = 0$,分箱估计简化为 $I(X; Z_{\textrm{bin}}) = H(Z_{\textrm{bin}})$,也就是分箱后激活的熵。这个量永远不会超过输入个数的对数 $\ln 4096 = 8.3$ nats,并且每当不同的输入坍缩进同一个直方图小格时它就会下降——训练把饱和的 $\tanh$ 单元驱向 $\pm 1$ 附近的两个外侧小格时,发生的正是这件事。真实的互信息 $I(X; Z)$ 本身从不移动:只要不同的输入产生不同的激活,对有限输入集就有 $I(X; Z) = H(X)$,而对连续输入 $I(X; Z)$ 是无穷大
(:numref:`subsec_mdl-mi-gaussian`)。画出的曲线追踪的是激活在固定小格间如何聚集,这是估计器的性质,而不是网络真实互信息的性质(练习
:exref:`ex_mdl-mutual-information-compression-phase`)。

## 变分下界
:label:`sec_mdl-mi-variational-bounds`

由于计数无法测量高维中的大互信息,变分方法改变了目标。它们不直接估计 $\log\frac{p(x, y)}{p(x)\,p(y)}$ 中的未知密度,而是引入一个辅助模型,其构造保证期望得分是 $I(X; Y)$ 的*下界*,无论模型多么不完美。训练模型去最大化这个期望,可以在从不越过 $I(X; Y)$ 的前提下收紧下界。于是估计变成了优化。它的输出带有两种截然不同的误差:来自辅助模型的近似误差——它可能达不到最优模型——以及抽样误差,因为我们必须用有限的批次平均代替总体期望。

我们依次考察四个变分下界,它们由 :citet:`Poole.Oord.Alemi.ea.2019` 统一在同一个框架中。第一个使用归一化的解码器(Barber–Agakov)。中间两个使用未归一化的评分函数,分别给出 Donsker–Varadhan(DV)界与 Nguyen、Wainwright、Jordan 的界(NWJ)。第四个 InfoNCE 非常重要,值得单独一节。每一个证明都只依赖一件工具,即 Gibbs 不等式
(:numref:`sec_mdl-information_theory`):KL 散度总是非负的。

### Barber–Agakov 界

最简单的变分下界用一个易处理的模型 $q(x \mid y)$ 代替未知的后验 $p(x \mid y)$。

**命题(Barber–Agakov 界)。** *对任意条件密度 $q(x \mid y)$,*

$$I(X; Y) \geq H(X) + \mathbb{E}_{(x,y) \sim P_{X,Y}}\left[\log q(x \mid y)\right],$$
:eqlabel:`eq_mdl-ba_bound`

*且当且仅当 $q(x \mid y) = p(x \mid y)$ 时取等号。对连续的 $X$,微分熵 $h(X)$ 代替 $H(X)$。*

**证明。**从 $I(X; Y) = H(X) - H(X \mid Y)$ 出发,减去 :eqref:`eq_mdl-ba_bound` 的右端:

$$
\begin{aligned}
I(X; Y) - H(X) - \mathbb{E}\left[\log q(x \mid y)\right]
&= \mathbb{E}\left[\log \frac{p(x \mid y)}{q(x \mid y)}\right] \\
&= \mathbb{E}_{y}\left[D_{\textrm{KL}}\big(p(\cdot \mid y) \,\|\, q(\cdot \mid y)\big)\right]
\geq 0.
\end{aligned}
$$

不等号来自对每个 $y$ 应用的 Gibbs 不等式并对 $P_Y$ 取平均。当且仅当 KL 散度对每个 $y$ 都为零,即 $q(x \mid y) = p(x \mid y)$ 时取等号。$\blacksquare$

Barber–Agakov 界 :cite:`Barber.Agakov.2003` 给出了编码器–解码器的一个信息论解读:如果解码器 $q(x \mid y)$ 能以低交叉熵从 $Y$ 重构 $X$,那么 $X$ 与 $Y$ 必定共享大量信息。它的实际局限是 $H(X)$ 这一项,通常是未知的。幸运的是,$H(X)$ 不依赖于 $q$,所以对 $q$ *最大化*这个界从不需要知道它。写出 $H(X) = -\mathbb{E}[\log p(x)]$ 可得等价的比值形式 $I(X; Y) \geq \mathbb{E}\left[\log \left(q(x \mid y)/p(x)\right)\right]$,这将是证明 InfoNCE 界的关键一步。

在本节余下内容中,我们说一个模型*证明*(certifies)了其界的数值。请记住,这种证明只在总体期望的层面上成立;有限批次平均只是对被证明值的估计,可能在其上下波动。

一个标准分类器是大家熟悉的特例。利用互信息的对称性,我们可以交换 $X$ 与 $Y$,把分类器 $q(y \mid x)$ 视作标签的解码器。这恢复了
:numref:`subsec_mdl-loss-certificate` 的损失证明:对 $k$ 个均衡类别和留出交叉熵 $L$,有 $I(X; Y) \geq \log k - L$。由于 $L \geq 0$,一个 $10$ 类分类器能够证明的信息至多是 $\ln 10 = 2.30$ nats。InfoNCE 将取完全相同的形式。

我们的高斯样本对展示了不匹配的解码器会损失多少。仅用平方误差训练一个预测器,相当于一个单位方差的高斯解码器 $q(x \mid y) = \mathcal{N}(x; a y, 1)$。由于 $h(X) = \tfrac{1}{2}\log(2\pi e)$,Barber–Agakov 界计算得 $\tfrac{1}{2} - \tfrac{1}{2}\mathbb{E}[(X - aY)^2] = \tfrac{1}{2} - \tfrac{1}{2}(1 - 2a\rho + a^2)$,它在 $a = \rho$ 处达到峰值 $\rho^2/2$。在 $\rho = 0.9$ 时,这个解码器只能证明真值 $0.83$ 中的 $0.41$ nats,而且无论 $\rho$ 多么接近 $1$,它能证明的都不超过 $\tfrac{1}{2}$ nat。缺失的信息正是把解码器方差固定为 $1$ 而不去匹配真实条件方差 $1 - \rho^2$ 的代价(练习
:exref:`ex_mdl-mutual-information-ba-gaussian-decoder`)。

### Donsker–Varadhan 界

我们的第二个界同时去掉了 Barber–Agakov 的两项要求:既不需要 $H(X)$,也不需要归一化的密度 $q$。由于互信息是联合分布相对其边缘分布之积的 KL 散度
(:numref:`sec_mdl-mutual-information`),任何对 KL 散度的下界都立刻给出 $I(X; Y)$ 的下界。Donsker–Varadhan 界用一个任意的评分函数 $T$ 做到这一点,这个函数被称为*评论员*(critic,如
:numref:`sec_mdl-f-gan-dual` 中那样),不带任何归一化约束。

**命题(Donsker–Varadhan 界)。** *对分布 $P$ 和 $Q$,以及任意使 $\mathbb{E}_P[T]$ 有定义且 $\mathbb{E}_Q[e^T] < \infty$ 的函数 $T$,*

$$D_{\textrm{KL}}(P \| Q) \geq \mathbb{E}_P[T] - \log \mathbb{E}_Q\left[e^{T}\right],$$
:eqlabel:`eq_mdl-dv_bound`

*且当且仅当 $T = \log \frac{dP}{dQ} + c$($c$ 为某常数)时取等号。当 $P \ll Q$ 且散度有限时,$T$ 上的上确界达到 $D_{\textrm{KL}}(P \| Q)$,这给出 KL 散度的 Donsker–Varadhan 表示* :cite:`Donsker.Varadhan.1983`。

**证明。**若 $P$ 关于 $Q$ 不绝对连续,则左端为无穷,不等式平凡成立。否则,利用评论员对 $Q$ 重加权:定义*倾斜分布* $\tilde{Q}$,其密度为 $\tilde{q}(x) = q(x)\, e^{T(x)} / Z$,其中 $Z = \mathbb{E}_Q[e^T]$ 是归一化常数。于是

$$
\begin{aligned}
D_{\textrm{KL}}(P \| Q) - \left(\mathbb{E}_P[T] - \log Z\right)
&= \mathbb{E}_P\left[\log \frac{p}{q} - T + \log Z\right] \\
&= \mathbb{E}_P\left[\log \frac{p}{\tilde{q}}\right]
= D_{\textrm{KL}}(P \| \tilde{Q}) \geq 0
\end{aligned}
$$

由 Gibbs 不等式,上式非负。当且仅当 $P = \tilde{Q}$,即 $p/q = e^{T}/Z$,等价地 $T = \log(p/q) + \log Z$ 时取等号。$\blacksquare$

界的松弛量就是 $D_{\textrm{KL}}(P \| \tilde{Q})$,所以评论员准确当且仅当用 $e^T$ 倾斜 $Q$ 能复现 $P$。还要注意,把 $T$ 平移任意常数 $c$ 会在两项之间相互抵消。取 $P = P_{X,Y}$ 和 $Q = P_X \otimes P_Y$,就对任意评论员 $T(x, y)$ 得到互信息的下界:

$$
I(X; Y) \geq \mathbb{E}_{P_{X,Y}}[T] - \log \mathbb{E}_{P_X \otimes P_Y}\left[e^{T}\right],
$$

其最优评论员是 $\textrm{pmi}(x, y)$(可相差任意可加常数)。实践中,我们用 $T$ 在观测样本对上的平均估计第一个期望,用 $e^T$ 在同一小批的错配样本对上的平均估计第二个期望。用神经网络参数化 $T$ 便得到 *MINE*(mutual information neural estimation,互信息神经估计):cite:`Belghazi.Baratin.Rajeshwar.ea.2018`。

### NWJ 界

尽管 Donsker–Varadhan 界在期望意义上是紧的,但 $\mathbb{E}_Q[e^T]$ 外面的对数在小批次上造成了一个微妙的偏差。因为 $\log$ 是凹函数,Jensen 不等式意味着批次平均的对数平均而言小于真实期望的对数。减去一个更小的数会把批次估计 $\overline{T} - \log \overline{e^T}$ 平均而言*向上*推,这对一个下界的估计器来说并不是好性质。

我们可以用初等的切线不等式 $\log z \leq z/e$(对所有 $z > 0$ 成立,在 $z = e$ 处取等号)消去对数。把它用于 :eqref:`eq_mdl-dv_bound` 中的 $Z = \mathbb{E}_Q[e^T]$,就对每个评论员 $T$ 得到

$$I(X; Y) \geq \mathbb{E}_{P_{X,Y}}[T] - e^{-1}\, \mathbb{E}_{P_X \otimes P_Y}\left[e^{T}\right].$$
:eqlabel:`eq_mdl-nwj_bound`

这就是 *NWJ 界* :cite:`Nguyen.Wainwright.Jordan.2010`。对任意固定评论员 $T$,NWJ 从不超过 DV,只在 $Z = e$ 时两者相等。它在 $T^* = 1 + \textrm{pmi}$ 处是紧的:DV 对给评论员加常数不变,而 NWJ 把这个常数钉在 $1$。写出 $e^{-1}\, \mathbb{E}_Q[e^T] = \mathbb{E}_Q[e^{T-1}]$ 可以看出,NWJ 不过是
:numref:`sec_mdl-f-gan-dual` 中一般的 f-散度对偶界取 KL 散度时的特例,即 $D_{\textrm{KL}}(P \| Q) \geq \mathbb{E}_P[T] - \mathbb{E}_Q[e^{T-1}]$,后者在那里由 $u \log u$ 的凸共轭导出。对 KL 散度而言,Donsker–Varadhan 严格地精化了那个一般的界。

由于没有对数包裹第二个期望,在小批次上计算 :eqref:`eq_mdl-nwj_bound` 得到的是下界的*无偏*估计。然而无偏不等于可靠。在最优评论员处,$e^{T^*-1} = e^{\textrm{pmi}}$ 是密度比 $p(x,y)/(p(x)p(y))$。它在独立样本对上的期望是 $1$,但当 $X$ 与 $Y$ 强相关时,这个期望由极少数混在大量近零值中的巨大值主导。任何碰巧错过这些稀有尖峰的批次都会严重低估第二项,从而越过下界。我们将在
:numref:`subsec_mdl-exact-critics` 中定量并实测这种行为。

## InfoNCE
:label:`sec_mdl-infonce`

### 对比损失

由于 DV 界和 NWJ 界中的指数项 $e^T$ 未归一化,单个极端样本对就能主导整个批次。InfoNCE 通过*在批次内部*归一化来避免这种不稳定,迫使候选对象彼此竞争。具体来说,我们抽取一个*正*样本对 $(x, y^+) \sim P_{X,Y}$,称 $x$ 为*锚点*,以及独立抽取自边缘分布 $P_Y$ 的 $N - 1$ 个*负*样本 $y_2, \ldots, y_N$。我们用评论员 $T(x, y)$ 给全部 $N$ 个候选打分,并把分数通过 softmax 来预测哪个候选才是真正的配对。*InfoNCE 损失* :cite:`Oord.Li.Vinyals.2018` 就是所得的交叉熵:

$$\mathcal{L}_{\textrm{NCE}} = -\mathbb{E}\left[\log \frac{e^{T(x, y^+)}}{e^{T(x, y^+)} + \sum_{j=2}^{N} e^{T(x, y_j)}}\right],$$
:eqlabel:`eq_mdl-infonce_def`

其中期望遍历正样本对和 $N - 1$ 个负样本。相应的互信息估计用 $\log N$ 减去这个损失:

$$\hat{I}_{\textrm{NCE}} = \log N - \mathcal{L}_{\textrm{NCE}}.$$
:eqlabel:`eq_mdl-infonce_est`

一些论文把分母写成平均 $\frac{1}{N}\sum_{j=1}^N e^{T(x, y_j)}$,此时期望对数比恰好等于 $\hat{I}_{\textrm{NCE}}$。从概念上讲,$\mathcal{L}_{\textrm{NCE}}$ 不过是一个 $N$ 类交叉熵,只是它的类别是批次中的其他样本而非固定标签。这就是 CPC、SimCLR 和 CLIP 背后的训练目标
:cite:`Oord.Li.Vinyals.2018,Chen.Kornblith.Norouzi.ea.2020,radford2021learning`,其中 $x$ 和 $y$ 是同一样本的两个视图或两种模态,批次中其余样本充当负样本。

![InfoNCE 任务。左:评论员对锚点 $x$ 与其正样本 $y^+$(与之联合抽取)以及 $N-1$ 个独立抽取自边缘分布的负样本打分;射线上标注分数 $T(x, y_j)$。右:对 $N$ 个分数做 softmax 以辨认出正样本。所得交叉熵证明 $I(X;Y) \geq \log N - \mathcal{L}_{\textrm{NCE}}$,这个界永远不会超过 $\log N$。](../img/mdl-it-infonce-pos-neg.svg)
:label:`fig_mdl-infonce-pos-neg`

:numref:`fig_mdl-infonce-pos-neg` 展示了这一设置。在最小的非平凡情形 $N = 2$ 中,模型面对单个负样本,损失退化为二元交叉熵:把真正的配对与一个干扰项区分开。此时即使是完美的模型也只能证明它在两个选项中选对了,因此估计值被封顶在 $\ln 2 = 0.69$ nats。

### InfoNCE 界

下面的命题确认:最小化 InfoNCE 损失证明的是互信息的一个下界,并指出 $\log N$ 上限的来源 :cite:`Poole.Oord.Alemi.ea.2019`。

**命题(InfoNCE 界)。** *对任意可测评论员 $T$ 和任意 $N \geq 1$,*

$$I(X; Y) \geq \log N - \mathcal{L}_{\textrm{NCE}}.$$
:eqlabel:`eq_mdl-infonce_bound`

*此外,右端至多为 $\log N$。*

**证明。**把候选记为 $y_1 = y^+, y_2, \ldots, y_N$,并把它们汇成一个随机袋子 $V = (Y_1, \ldots, Y_N)$,其中负样本 $Y_{2:N}$ 与 $(X, Y_1)$ 独立。策略是:把 $Y$ 换成袋子 $V$,构造一个给定 $X$ 时袋子上的归一化条件分布,然后调用 Barber–Agakov 界。

*第 1 步:独立的负样本不增加信息。*由互信息的链式法则
(:numref:`sec_mdl-mutual-information`),$I(X; Y_1, Y_{2:N}) = I(X; Y_1) + I(X; Y_{2:N} \mid Y_1)$。由于 $Y_{2:N}$ 与 $(X, Y_1)$ 独立,给定 $Y_1$ 后它仍与 $X$ 独立。于是第二项为 $0$,即 $I(X; V) = I(X; Y)$。

*第 2 步:softmax 比值定义了一个归一化模型。*下面是关键计算。定义重标度的 softmax 分数

$$
\gamma(x, v) = \frac{e^{T(x, y_1)}}{\frac{1}{N}\sum_{j=1}^N e^{T(x, y_j)}},
$$

它的取值范围是 $(0, N]$。令 $p(v)$ 为由 $N$ 个独立抽取自 $P_Y$ 的样本组成的袋子(包括第一个位置)的分布。因为这 $N$ 个分量是独立同分布的,对它们做置换不会改变 $p(v)$。于是所有 $N$ 个比值 $e^{T(x, Y_i)} / \left(\frac{1}{N}\sum_j e^{T(x, Y_j)}\right)$ 在 $p(v)$ 下有相同的期望,并对每个固定的 $x$ 有

$$
\begin{aligned}
\mathbb{E}_{p(v)}\left[\gamma(x, V)\right]
&= \frac{1}{N}\sum_{i=1}^{N} \mathbb{E}_{p(v)}\left[\frac{e^{T(x, Y_i)}}{\frac{1}{N}\sum_{j} e^{T(x, Y_j)}}\right] \\
&= \mathbb{E}_{p(v)}\left[\frac{\frac{1}{N}\sum_{i} e^{T(x, Y_i)}}{\frac{1}{N}\sum_{j} e^{T(x, Y_j)}}\right] = 1.
\end{aligned}
$$

于是 $q(v \mid x) = p(v)\, \gamma(x, v)$ 是袋子上的一个合法条件概率分布。

*第 3 步:对袋子应用 Barber–Agakov。*由于 $Y_1$ 的边缘分布是 $P_Y$ 且与 $Y_{2:N}$ 独立,$V$ 的边缘分布同样是 $p(v)$。利用 $I$ 的对称性,把 :eqref:`eq_mdl-ba_bound` 的比值形式应用于 $(X, V)$ 并交换两个变量的角色,得到

$$
I(X; V) \geq \mathbb{E}_{p(x, v)}\left[\log \frac{q(v \mid x)}{p(v)}\right]
= \mathbb{E}\left[\log \gamma(X, V)\right]
= \log N - \mathcal{L}_{\textrm{NCE}}.
$$

最后一个等号成立是因为 $\log \gamma$ 等于 $\log N$ 加上分给正样本的对数 softmax 概率。结合第 1 步便证明了该界。最后,由于正样本的 softmax 概率不超过 $1$,有 $\mathcal{L}_{\textrm{NCE}} \geq 0$,因此右端至多为 $\log N$。$\blacksquare$

直观地说,从 $N$ 个候选中挑出真正的配对,即使零误差,也只能展示至多 $\log N$ nats:即从 $N$ 个选项中做出一次选择所含的信息。没有评论员能从这个任务中榨取更多信息,正如一个 $10$ 类分类器永远无法证明超过 $\ln 10$ nats 一样。增大 $N$ 会抬高上限,这也是 CPC、SimCLR、CLIP 等对比方法使用大批次的动机之一。但这并不是全部:正如我们在本节末尾将看到的,更紧的界并不是表示良好的原因。任何形如 $T^*(x, y) = \textrm{pmi}(x, y) + c(x)$ 的评论员都使损失达到最小,其中 $c(x)$ 是只依赖锚点的任意函数(练习
:exref:`ex_mdl-mutual-information-optimal-critic`)。

### 精确评论员下的上限
:label:`subsec_mdl-infonce-ceiling`

人们可能自然地以为,取精确评论员 $T = \textrm{pmi}$ 时,$\hat{I}_{\textrm{NCE}}$ 会一路追踪真实的 $I(X; Y)$ 直到 $\log N$,然后在一个尖锐的拐角处变平。把 $T = \textrm{pmi}$ 代入
:eqref:`eq_mdl-infonce_est` 揭示的是一种更平缓、也更发人深省的行为:

$$\hat{I}_{\textrm{NCE}} = I(X; Y) - \mathbb{E}\left[\log \frac{1}{N}\sum_{j=1}^N e^{\textrm{pmi}(x, y_j)}\right].$$

估计值等于真实互信息减去一个松弛项,由命题可知该松弛项非负。我们可以用一个快速的信封背面试算来估计这个松弛量的大小。对数里面是 $N$ 项的平均:$N - 1$ 个负样本与 $x$ 独立,所以每一项的均值是 $1$(本节开头验证的第二条恒等式),对平均的贡献约为 $1$;同时正样本贡献 $e^{\textrm{pmi}(x, y^+)}/N$,对典型的样本对约为 $e^I / N$。把这个随机平均换成这个典型值,得到

$$\hat{I}_{\textrm{NCE}} \approx I - \log\left(1 + \frac{e^I}{N}\right) = -\log\left(e^{-I} + \frac{1}{N}\right).$$
:eqlabel:`eq_mdl-infonce-smooth-min`

右端是 $I$ 与 $\log N$ 的一个平滑最小值。当 $e^I \ll N$ 时它紧贴 $I$,当 $e^I \gg N$ 时趋近 $\log N$,而在过渡区域弯到两者之下:恰在 $I = \log N$ 处,它读出 $\log N - \log 2$,比上限低 $0.69$ nats。我们最初的猜想忘记了一件事实:正样本和均值约为 $1$ 的负样本一起待在它自己的分母里;只有当 $e^I$ 远超 $N$ 时,正样本才主导分母。

由于用均值代替重尾平均只是粗略的启发式,我们应当在经验上检验
:eqref:`eq_mdl-infonce-smooth-min`。对 $N = 128$ 和 $I = 4$,它预测 $3.6$ nats,尽管上限 $\ln 128 = 4.85$ 看上去还远得很。下面我们在一个批次中同时给所有 $N \times N$ 个样本对打分:第 $i$ 行把锚点 $x_i$ 与每个 $y_j$ 配对,其对角元是正样本,其余 $N - 1$ 个非对角元是它的负样本。虽然各行共享候选,这个界仍然成立(练习
:exref:`ex_mdl-mi-estimation-in-batch-negatives`)。让我们对 $N = 16$、$128$、$1024$(上限分别为 $2.77$、$4.85$、$6.93$ nats)扫描 $I(X; Y)$,并把经验估计与真值比较。

```{.python .input #mutual-information-log-n-ceiling}
def infonce_bound(f):
    """log N minus the InfoNCE loss of an N x N score matrix f[i, j]."""
    return np.log(len(f)) + np.mean(np.diag(f) - logsumexp(f, axis=1))

def exact_scores(x, y, rho):
    """The exact critic T = pmi on all N x N pairs (x_i, y_j) of a batch."""
    return pmi_gauss(x[:, None], y[None, :], rho)

true_mi = np.array([0.25, 0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 7])
rhos = np.sqrt(1 - np.exp(-2 * true_mi))                 # invert mi_gauss
Ns = (16, 128, 1024)
ests = np.array([[np.mean([infonce_bound(exact_scores(*gauss_pair(rng, r, N), r))
                            for _ in range(200 if N <= 128 else 50)])
                  for r in rhos] for N in Ns])              # (N, level)
ceilings = [[np.log(N)] * len(true_mi) for N in Ns]
d2l.plot(true_mi, [*ests, true_mi, *ceilings], 'true I(X;Y) (nats)',
         'InfoNCE estimate (nats)',
         legend=[f'N = {N}' for N in Ns] + ['truth'] + [f'ln {N}' for N in Ns],
         fmts=('C0-', 'C1-', 'C2-', 'k--', 'C0:', 'C1:', 'C2:'),
         figsize=(5.5, 3), legend_loc='outside')
for I in (1, 4, 7):
    k = list(true_mi).index(I)
    print(f'I = {I}:  ' + '   '.join(f'N = {N}: {e:.2f}'
                                     for N, e in zip(Ns, ests[:, k])))
```

没有一条曲线出现尖锐的拐角。每条曲线都早早离开对角线,然后平滑地弯向各自的上限,打印出的九个数值全部落在 :eqref:`eq_mdl-infonce-smooth-min` 的 $0.1$ nat 之内。在 $I = 1$ 处,每个批次规模都与真值相差约 $0.1$ nat 以内。到 $I = 4$ 时,批次为 $128$ 的估计只报出 $3.7$ nats,连 $N = 1024$ 也开始略微落后。在 $I = 7$——刚过其上限 $6.93$——$N = 1024$ 只报出 $6.3$。

两个精确的事实解释了为什么会这样。第一,对数内的平均至少包含正样本自己的项 $e^{\textrm{pmi}(x, y^+)}/N$,所以松弛量至少为 $\mathbb{E}[\textrm{pmi}(x, y^+)] - \log N = I - \log N$,这正是 $\log N$ 上限的由来。第二,松弛量只在 $N \to \infty$ 的极限下才消失(练习
:exref:`ex_mdl-mutual-information-optimal-critic`)。硬上限 $\log N$ 只是这种有限批次松弛最粗糙的症状。

这种平滑压缩也让估计值难以反演。取 $N = 128$,读数 $3.7$ 对应 $4$ nats,读数接近 $4.75$ 对应 $7$ nats,于是从 $4$ nats 到无穷之间的每一个真值都被压进了量尺顶端 $1.2$ nats 的区间里。

图像分类能让这些数字变得直观。假设一幅图像的两个视图各自都能确定它在 $1{,}000$ 个均衡类别中的类别。由于标签是任一视图的函数,数据处理不等式
(:numref:`subsec_mdl-dpi`)意味着两个视图至少共享标签的熵,即 $\ln 1000 = 6.91$ nats。一个 $N = 128$ 个候选的 InfoNCE 损失永远证明不了任何接近这个数字的东西,即使 $N = 1024$,当真实共享信息为 $7$ 时估计也只读出 $6.3$。两个视图是否保留了足够做细粒度分类的信息,根本无法从这样的数字中读出。

### 精确评论员比较
:label:`subsec_mdl-exact-critics`

现在我们可以在完全相同的基础上比较 DV、NWJ 与 InfoNCE:批次大小 $N = 128$,都使用精确最优评论员 $T^* = 1 + \textrm{pmi}$(加常数不改变 InfoNCE)。DV 和 NWJ 从批次的 $N$ 个错配样本对中取独立样本对,而我们之前注意到的重尾行为让我们在运行任何一行代码之前就能预言将会发生什么。

一个典型的联合样本对的 pmi 接近 $I$。在乘积分布 $P_X \otimes P_Y$ 下,这样的样本对出现的概率约为 $e^{-I}$,因为 $p(x)\,p(y) = p(x, y)\,e^{-\textrm{pmi}}$。换句话说,大约每 $e^I$ 个错配样本对中就有一个看起来足够像真正的样本对。这些*稀有样本对*每一个都带着巨大的权重 $e^{\textrm{pmi}} \approx e^I$,合在一起恰好构成整个期望 $\mathbb{E}[e^{\textrm{pmi}}] = 1$。一个大小为 $N$ 的批次平均含有约 $N e^{-I}$ 个这样的样本对:在 $I = 3$ 时约六个,$I = 4$ 时约两个,$I = 6$ 时只有 $0.3$ 个。

只要一个批次含有若干稀有样本对,其 $e^{\textrm{pmi}}$ 的样本平均就保持在 $1$ 附近,三个界应该一致。一旦期望计数 $N e^{-I}$ 降到 $1$ 以下,大多数批次就完全不含稀有样本对。称这样的批次为*饥饿的*。在一个饥饿的批次上,$e^{\textrm{pmi}}$ 的平均接近零:NWJ 于是报出 $T^*$ 的批次均值减去几乎为零的数(约 $I + 1$,高了整整一个 nat),而 DV 则减去一个小数的对数,越界好几个 nats。

因为 NWJ 是无偏的,必有某种东西来平衡这些饥饿的批次。这个配重是*命中*批次,即碰巧含有一个 $e^{\textrm{pmi}} \geq N$ 的错配样本对的批次。单独这样一个对就给 $e^{\textrm{pmi}}$ 的批次均值增加至少 $1$,把 NWJ 向下拉低至少一个 nat,使其落在 $I$ 附近,偶尔远低于 $I$。在 $I = 6$ 时,一个稀有样本对有 $e^{\textrm{pmi}} \approx e^6 = 403 > N$,所以每个含有它的批次都是命中批次。平均每批次 $0.3$ 个稀有样本对,大约四分之一的批次会被命中,而其余大多数批次是饥饿的。

InfoNCE 的表现则完全不同。由于它在批次内归一化,一个有说服力的负样本至多影响 softmax 的一行。它应该稳定在 :eqref:`eq_mdl-infonce-smooth-min` 预测的位置附近,即在 $I = 6$ 时约 $4.6$ nats。注意交叉点 $N e^{-I} \approx 1$ 出现在 $I \approx \ln N$ 处。批次大小的对数对 DV 和 NWJ 的限制丝毫不亚于对 InfoNCE 的限制;DV 和 NWJ 只是把这一限制藏在爆炸的方差后面,而不是一个可见的上限。

让我们通过在每个 $I$ 水平上抽取 $200$ 个批次来检验这些预测。由于重尾分布会扭曲样本均值和标准差,我们对每个界报告中位数和四分位距,并附上 NWJ 的样本均值。最后两列追踪饥饿批次(均值 $e^{\textrm{pmi}} < 0.1$)与命中批次($\max e^{\textrm{pmi}} \geq N$)的比例,图中比较三个中位数。

```{.python .input #mutual-information-perfect-critic-bounds}
def quartiles(a):
    """Median and quartiles of a list of batch values, as text."""
    q1, med, q3 = np.percentile(a, [25, 50, 75])
    return f'{med:5.2f} [{q1:5.2f}, {q3:5.2f}]'

N, true_mi = 128, np.array([0.5, 1, 2, 3, 4, 5, 6])
medians = []
# Last two columns: share of batches whose mean e^pmi over mismatched pairs
# is below 0.1, and share holding a mismatched pair with e^pmi >= N.
print(f'{"I":>3}  {"DV median [IQR]":20}  {"NWJ median [IQR]":20}  '
      f'{"NWJ mean":>8}  {"InfoNCE median [IQR]":20}  {"<0.1":>4}  {">=N":>4}')
for I in true_mi:
    rho, batches = np.sqrt(1 - np.exp(-2 * I)), []
    for _ in range(200):
        x, y = gauss_pair(rng, rho, N)
        T_joint = 1 + pmi_gauss(x, y, rho)               # T* on true pairs
        T_prod = 1 + pmi_gauss(x, np.roll(y, 1), rho)    # T* on mismatched
        e_pmi = np.exp(T_prod - 1)                       # e^pmi, mismatched
        batches.append((T_joint.mean() - (logsumexp(T_prod) - np.log(N)),  # DV
                        T_joint.mean() - e_pmi.mean(),                     # NWJ
                        infonce_bound(exact_scores(x, y, rho)),
                        e_pmi.mean() < 0.1, e_pmi.max() >= N))
    dv, nwj, nce, low, rare = np.array(batches).T
    medians.append([np.median(a) for a in (dv, nwj, nce)])
    print(f'{I:3.1f}  {quartiles(dv)}  {quartiles(nwj)}  {nwj.mean():8.2f}'
          f'  {quartiles(nce)}  {low.mean():4.0%}  {rare.mean():4.0%}')
d2l.plot(true_mi, [*np.array(medians).T, true_mi, [np.log(N)] * len(true_mi)],
         'true I(X;Y) (nats)', 'median batch value (nats)',
         legend=['DV', 'NWJ', 'InfoNCE', 'truth', 'ln N'], ylim=[0, 8],
         fmts=('C0-', 'C1-', 'C2-', 'k--', 'k:'), figsize=(5.5, 3),
         legend_loc='outside')
```

直到 $I = 3$,三个中位数都与真值相差约 $0.2$ nat 以内,几乎没有批次饥饿或被命中,InfoNCE 的散布最紧。过了这个点,饥饿批次如期而至:$I = 4$ 时至多约十分之一,$I = 5$ 时约三分之一,$I = 6$ 时超过一半。

在 $I = 6$ 这一行,NWJ 的中位数攀升到约 $7 = I + 1$,其上四分位数正压在上面,意味着一半的批次越界了大约整整一个 nat。那约四分之一的命中批次把样本均值拉回到 $6$ 的半个 nat 附近。DV 的处境更糟:其中位数高出真值好几个 nats,其上四分位数达到几十,使它的曲线径直冲出图外。相比之下,InfoNCE 稳稳读出 $4.6$ nats,四分位距不足 $0.1$。

我们还可以解析地算出 NWJ 的散布。它的错配样本对项是 $e^{\textrm{pmi}}$ 的批次平均,方差为 $(e^{2I} - 1)/N$。取 $I = 6$、$N = 128$,算出的标准差是 $36$ nats,由极端罕见的命中批次驱动,以至于 $200$ 次抽取都很少含有一个(练习
:exref:`ex_mdl-mi-estimation-heavy-tails`)。

这些结果都不与变分不等式矛盾——那些不等式对总体期望成立。相反,它说明了变分下界如何与
:numref:`subsec_mdl-mi-distribution-free` 的分布式无关极限相调和。InfoNCE 不能超过 $\log N$($N$ 至多为样本量),因此按构造服从对数极限。DV 和 NWJ 可以报告更大的数字,但每当它们真这么做时,其批次估计就不再是可靠的下界。

### 训练一个评论员
:label:`subsec_mdl-infonce-learned-critic`

在真实应用中我们并不知道真实的 pmi,所以评论员必须从数据中学出。当一个对比损失报出的值低于真实互信息时,我们如何判断缺口来自不完美的评论员还是来自界本身的松弛?为回答这个问题,让我们训练一个 CLIP 和 SimCLR 所用的精确形式的双编码器评论员:两个小网络 $g, h : \mathbb{R} \to \mathbb{R}^{16}$ 分别嵌入 $x$ 和 $y$,评论员是它们的内积 $T(x, y) = g(x)^\top h(y)$。计算一个批次的全部 $N \times N$ 个分数因此只需一次两个嵌入矩阵的矩阵乘法,把 $N^2$ 次网络求值降到 $2N$。我们在 $\rho = 0.99$(真实信息 $1.96$ nats)下生成两个互不相交的 $4{,}096$ 样本对的池子,一个用于训练,一个用于评估。

```{.python .input #mdl-mi-estimation-training-a-critic-1}
rho, n_pool = 0.99, 4096
x_tr, y_tr = (a.astype(np.float32) for a in gauss_pair(rng, rho, n_pool))
x_ev, y_ev = (a.astype(np.float32) for a in gauss_pair(rng, rho, n_pool))
```

每个编码器是一个带两个 $64$ 单元 ReLU 隐藏层的多层感知机,采用 Glorot 均匀初始化。在所得的 $N \times N$ 分数矩阵上,InfoNCE 损失就是标准的多类交叉熵,其中第 $i$ 行的目标类别是 $i$,即其对角正样本对的索引。

```{.python .input #mdl-mi-estimation-training-a-critic-2}
#@tab mxnet
def encoder(d_out=16, hidden=64):
    """An MLP that embeds a scalar in d_out dimensions."""
    net = gluon.nn.HybridSequential()
    net.add(gluon.nn.Dense(hidden, activation='relu'),
            gluon.nn.Dense(hidden, activation='relu'), gluon.nn.Dense(d_out))
    net.initialize(init.Xavier())
    net.hybridize()
    return net

def scores(g, h, x, y):
    """All N x N critic values T(x_i, y_j) = g(x_i) . h(y_j)."""
    return mnp.dot(g(x.reshape(-1, 1)), h(y.reshape(-1, 1)).T)

cross_entropy = gluon.loss.SoftmaxCrossEntropyLoss()

def infonce_loss(f):
    """Cross-entropy of each row's softmax at its positive, the diagonal."""
    return cross_entropy(f, mnp.arange(len(f))).mean()

g, h = encoder(), encoder()
```

```{.python .input #mdl-mi-estimation-training-a-critic-2}
#@tab pytorch
def encoder(d_out=16, hidden=64):
    """An MLP that embeds a scalar in d_out dimensions."""
    net = torch.nn.Sequential(torch.nn.Linear(1, hidden), torch.nn.ReLU(),
                              torch.nn.Linear(hidden, hidden), torch.nn.ReLU(),
                              torch.nn.Linear(hidden, d_out))
    for layer in net[::2]:                          # the Linear layers
        torch.nn.init.xavier_uniform_(layer.weight)
        torch.nn.init.zeros_(layer.bias)
    return net

def scores(g, h, x, y):
    """All N x N critic values T(x_i, y_j) = g(x_i) . h(y_j)."""
    return g(x[:, None]) @ h(y[:, None]).T

def infonce_loss(f):
    """Cross-entropy of each row's softmax at its positive, the diagonal."""
    return torch.nn.functional.cross_entropy(f, torch.arange(len(f)))

g, h = encoder(), encoder()
```

```{.python .input #mdl-mi-estimation-training-a-critic-2}
#@tab tensorflow
def encoder(d_out=16, hidden=64):
    """An MLP that embeds a scalar in d_out dimensions."""
    return tf.keras.Sequential([
        tf.keras.Input((1,)), tf.keras.layers.Dense(hidden, activation='relu'),
        tf.keras.layers.Dense(hidden, activation='relu'),
        tf.keras.layers.Dense(d_out)])

def scores(g, h, x, y):
    """All N x N critic values T(x_i, y_j) = g(x_i) . h(y_j)."""
    return tf.matmul(g(x[:, None]), h(y[:, None]), transpose_b=True)

def infonce_loss(f):
    """Cross-entropy of each row's softmax at its positive, the diagonal."""
    return tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(
        tf.range(tf.shape(f)[0]), f, from_logits=True))

g, h = encoder(), encoder()
```

```{.python .input #mdl-mi-estimation-training-a-critic-2}
#@tab jax
def init_encoder(key, sizes=(1, 64, 64, 16)):
    """Glorot-uniform weights and zero biases of an MLP with these widths."""
    glorot = jax.nn.initializers.glorot_uniform()
    keys = jax.random.split(key, len(sizes) - 1)
    return [(glorot(k, (a, b)), jnp.zeros(b))
            for k, a, b in zip(keys, sizes[:-1], sizes[1:])]

def encode(params, x):
    """Embed each scalar of x with the MLP."""
    z = x[:, None]
    for W, b in params[:-1]:
        z = jax.nn.relu(z @ W + b)
    W, b = params[-1]
    return z @ W + b

def scores(params, x, y):
    """All N x N critic values T(x_i, y_j) = g(x_i) . h(y_j)."""
    params_g, params_h = params
    return encode(params_g, x) @ encode(params_h, y).T

def infonce_loss(params, x, y):
    """Cross-entropy of each row's softmax at its positive, the diagonal."""
    f = scores(params, x, y)
    return optax.softmax_cross_entropy_with_integer_labels(
        f, jnp.arange(len(f))).mean()

key_g, key_h = jax.random.split(jax.random.key(int(rng.integers(2**31))))
params = (init_encoder(key_g), init_encoder(key_h))
```

我们以学习率 $10^{-3}$、从训练池中采样的 $N = 128$ 样本对的小批次上训练 $1{,}000$ 步 Adam,然后把训练好的模型包装成 `critic_np`,使它像 `exact_scores` 一样接受 NumPy 数组。

```{.python .input #mutual-information-infonce-train}
#@tab mxnet
trainer = gluon.Trainer(
    list(g.collect_params().values()) + list(h.collect_params().values()),
    'adam', {'learning_rate': 1e-3})
N = 128
for step in range(1000):
    idx = rng.choice(n_pool, N, replace=False)
    with autograd.record():
        loss = infonce_loss(scores(g, h, mnp.array(x_tr[idx]),
                                   mnp.array(y_tr[idx])))
    loss.backward()
    trainer.step(1)

def critic_np(a, b):
    """The trained critic on NumPy inputs, as an N x N NumPy array."""
    return scores(g, h, mnp.array(a), mnp.array(b)).asnumpy()
```

```{.python .input #mutual-information-infonce-train}
#@tab pytorch
opt = torch.optim.Adam([*g.parameters(), *h.parameters()], lr=1e-3)
N = 128
for step in range(1000):
    idx = rng.choice(n_pool, N, replace=False)
    loss = infonce_loss(scores(g, h, torch.tensor(x_tr[idx]),
                               torch.tensor(y_tr[idx])))
    opt.zero_grad()
    loss.backward()
    opt.step()

def critic_np(a, b):
    """The trained critic on NumPy inputs, as an N x N NumPy array."""
    with torch.inference_mode():
        return scores(g, h, torch.tensor(a), torch.tensor(b)).numpy()
```

```{.python .input #mutual-information-infonce-train}
#@tab tensorflow
opt = tf.keras.optimizers.Adam(1e-3)
params = g.trainable_variables + h.trainable_variables

@tf.function
def train_step(x, y):
    with tf.GradientTape() as tape:
        loss = infonce_loss(scores(g, h, x, y))
    opt.apply_gradients(zip(tape.gradient(loss, params), params))

N = 128
for step in range(1000):
    idx = rng.choice(n_pool, N, replace=False)
    train_step(tf.constant(x_tr[idx]), tf.constant(y_tr[idx]))

def critic_np(a, b):
    """The trained critic on NumPy inputs, as an N x N NumPy array."""
    return scores(g, h, tf.constant(a), tf.constant(b)).numpy()
```

```{.python .input #mutual-information-infonce-train}
#@tab jax
opt = optax.adam(1e-3)
state = opt.init(params)

@jax.jit
def train_step(params, state, x, y):
    grads = jax.grad(infonce_loss)(params, x, y)
    updates, state = opt.update(grads, state)
    return optax.apply_updates(params, updates), state

N = 128
for step in range(1000):
    idx = rng.choice(n_pool, N, replace=False)
    params, state = train_step(params, state, x_tr[idx], y_tr[idx])

def critic_np(a, b):
    """The trained critic on NumPy inputs, as an N x N NumPy array."""
    return np.asarray(scores(params, a, b))
```

为了干净地把评论员误差与界的松弛分开,我们在*相同的*留出批次上同时评估学习到的评论员和精确评论员。下面,我们把评估池划分成大小为 $N \in \{2, 8, 32, 128\}$ 的互不相交的批次,并在其上对 InfoNCE 界取平均。注意,在 $N = 128$ 下训练的评论员可以在任何其他批次大小下评估,因为最优评论员 $\textrm{pmi}(x, y) + c(x)$ 不依赖于 $N$。

```{.python .input #mdl-mi-estimation-training-a-critic-3}
def infonce_eval(score, x, y, N):
    """Mean InfoNCE bound over the disjoint batches of N pairs in (x, y)."""
    return np.mean([infonce_bound(score(x[i:i + N], y[i:i + N]))
                    for i in range(0, len(x), N)])

exact_np = lambda a, b: exact_scores(a, b, rho)   # the exact critic T = pmi

print('   N   ln N   learned   exact')
for N_ev in (2, 8, 32, 128):
    print(f'{N_ev:4d}  {np.log(N_ev):5.2f}  '
          f'{infonce_eval(critic_np, x_ev, y_ev, N_ev):7.2f}  '
          f'{infonce_eval(exact_np, x_ev, y_ev, N_ev):6.2f}')
print(f'true I(X;Y) = {mi_gauss(rho):.2f} nats')
```

在每一个批次大小上,学到的评论员与精确评论员之差都在百分之几 nat 以内。因此,与真实值 $1.96$ nats 的剩余差距完全属于界本身,它随 $N$ 增大逐渐收窄,直到两个评论员在 $N = 128$ 时都达到约 $1.9$ nats。仔细看 $N = 8$:上限 $\ln 8 = 2.08$ 已经高于真值 $1.96$,所以约 $0.55$ nat 的缺口并非因为撞上上限。它是界的平滑最小值松弛,:eqref:`eq_mdl-infonce-smooth-min` 预测约为 $0.6$ nat。当然,标量高斯样本对给了评论员一个容易的任务;在高维中,评论员的近似误差不再可以忽略,而且没有已知真值时,两种误差来源无法拆开。

SimCLR 这类对比系统对评论员稍作修改:它们把嵌入 $z_x$ 和 $z_y$ 归一化到单位长度,并把余弦相似度除以一个*温度* $\tau$,即设 $T(x, y) = \textrm{sim}(z_x, z_y)/\tau$ :cite:`Chen.Kornblith.Norouzi.ea.2020`。温度控制 softmax 区分候选的陡峭程度,并且它自带第二个上限。由于余弦相似度落在 $[-1, 1]$ 中,任何两个分数之差不超过 $2/\tau$,所以无论 $N$ 多大,余弦评论员能够证明的都少于 $2/\tau$ nats(练习
:exref:`ex_mdl-mutual-information-temperature`):这把界压到 $\tau = 0.5$ 时的 $4$ nats 以下、$\tau = 0.1$ 时的 $20$ nats 以下。因此,过大的温度可能远在批次大小之前就把界封住了。

实践中应当选择哪个估计器?对共享至多几个 nats 信息的一维或二维变量样本对,最近邻计数是正确的工具:KSG 在那个区间落在真值约 $0.1$ nat 以内。对高维向量,本节没有任何估计器能精确测量大的互信息,于是问题从两个视图共享*多少*信息变成*至少*共享多少。InfoNCE 可靠地回答后一个问题:用内存允许的尽量多的负样本训练它,并把 $\log N - \mathcal{L}_{\textrm{NCE}}$ 严格解读为下界。读数在 $\log N$ 一个 nat 以内只告诉我们两个视图至少共享那么多信息,而偏低的读数可能仅仅反映评论员太弱。至于 DV 和 NWJ,它们没有自己的甜点区:在低于 $\log N$ 几个 nats、批次估计尚可信的地方,InfoNCE 几乎同样精确且稳得多;再往上,它们的典型小批次就会越界。

最后,更紧的下界并不自动带来更好的表示。:citet:`Tschannen.Djolonga.Rubenstein.ea.2020` 证明,下游任务的表现与被最大化的互信息界的紧度相关性很差:更松的界常常给出更强的表示,而编码器和评论员的架构选择至少与估计出的信息同等重要。于是两个根本问题仍未解决:如何在高维中可靠地估计大的互信息,以及为什么最大化松散的变分下界仍能产生如此有效的表示。

## 总结

仅凭有限样本,只有当变量是低维且共享信息不大时,互信息才能被直接测量。超出这个区间,每个估计器都受制于它能区分的结果数的对数:$b$ 个小格的直方图是 $\log b$,KSG 最近邻计数约为 $\log(n/m)$(在高维中远达不到这个上限),任何分布式无关下界是 $O(\log n)$。变分方法通过最大化一个由解码器或评论员参数化的下界来绕开密度估计。作为对比学习的交叉熵目标,InfoNCE 方差小、行为良好:取精确评论员时大致给出 $-\log(e^{-I} + 1/N)$,且对 $N$ 个候选从不超过 $\log N$。Donsker–Varadhan 与 NWJ 没有硬上限,但它们的小批次估计只在低于 $\log N$ 一两个 nats 的范围内可靠。在我们的高斯基准上,学到的双编码器评论员与精确 pmi 评论员之差在百分之几 nat 以内,证实观测到的缺口属于界本身。即便如此,信息界的紧度本身并不能预测学到的表示的质量。

## 练习

1. **指数化 pmi 的重尾。** ● 设 $(X, Y)$ 是相关系数为 $\rho$ 的高斯样本对,$I = -\tfrac{1}{2}\log(1 - \rho^2)$,$Q = P_X \otimes P_Y$。在 $Q$ 下 $e^{\textrm{pmi}}$ 的均值为 $1$,对每个 $\rho$ 都如此,尽管当 $\rho$ 接近 $1$ 时典型的独立样本对的 $e^{\textrm{pmi}}$ 接近 $0$。
    1. 证明 $\mathbb{E}_Q[e^{2\,\textrm{pmi}}] = \int p^2/q = 1/(1 - \rho^2) = e^{2I}$,从而 $e^{\textrm{pmi}}$ 在 $Q$ 下的方差为 $e^{2I} - 1$。*提示:*被积函数正比于一个精度矩阵为 $2\boldsymbol{\Sigma}^{-1} - \mathbf{I}$ 的高斯密度,其中 $\boldsymbol{\Sigma}$ 是样本对的协方差,且 $\det(2\boldsymbol{\Sigma}^{-1} - \mathbf{I}) = 1$。
    1. 对一个批次做随机置换,平均而言会有一个 $y$ 与自己的 $x$ 配对。证明这样一个不动点给置换样本对上 $e^{\textrm{pmi}}$ 的批次均值增加 $e^{\textrm{pmi}}/N$,其期望为 $e^{2I}/N$:在 $I = 2, 4, 6$ 且 $N = 128$ 时分别为 $0.43$、$23$、$1270$。为什么 `np.roll` 能避免这一点?
    1. 对 NWJ 评论员 $T^* = 1 + \textrm{pmi}$,证明当错配样本对为独立抽取时批次估计的均值为 $I$,且其错配样本对项的方差为 $(e^{2I} - 1)/N$:在 $I = 2, 4, 6$ 且 $N = 128$ 时标准差分别为 $0.65$、$4.8$、$36$ nats。证明本单元中滚动得到的样本对 $(x_j, y_{j+1})$ 在 $N \geq 3$ 时给出相同的方差,尽管相邻项共享一个变量。*提示:*在共享的样本对上取条件。
   :exlabel:`ex_mdl-mi-estimation-heavy-tails`

1. **高斯解码器下的 Barber–Agakov。**取相关系数为 $\rho$ 的标准二元高斯样本对,其信息为 $-\tfrac{1}{2}\log(1 - \rho^2)$,以及解码器 $q(x \mid y) = \mathcal{N}(x; a y, s^2)$,参数为 $a \in \mathbb{R}$ 与 $s^2 > 0$。在界 :eqref:`eq_mdl-ba_bound` 中使用微分熵 $h(X) = \tfrac{1}{2}\log(2\pi e)$。
    1. 把 :eqref:`eq_mdl-ba_bound` 的右端表示为 $a$ 和 $s^2$ 的函数。对两个参数最大化它,并证明最大值就是真实信息。
    1. 正文固定 $s^2 = 1$(这正相当于只用平方误差训练),并求出最好的界 $\rho^2/2$。证明它与真实信息之差为 $D_{\textrm{KL}}\big(\mathcal{N}(0, 1 - \rho^2) \,\|\, \mathcal{N}(0, 1)\big)$,正如命题的证明所要求的。当 $\rho \to 1$ 时这个差如何变化?
    1. 设 $\hat{x}(y)$ 是均方误差为 $D$ 的任意 $X$ 的预测器。使用解码器 $\mathcal{N}(x; \hat{x}(y), D)$ 证明 $I(X; Y) \geq -\tfrac{1}{2}\log D$。当 $X \sim \mathcal{N}(0, v)$ 时相应的界是什么?把它与 :numref:`subsec_mdl-rate-distortion` 中 $D < v$ 的高斯率失真函数 $R(D) = \tfrac{1}{2}\log(v/D)$ 比较,后者是 $X$ 的任何描述要达到平方误差 $D$ 所需的最少信息。
   :exlabel:`ex_mdl-mutual-information-ba-gaussian-decoder`

1. **余弦评论员的温度。**SimCLR 式的系统用 $T(x, y) = s(x, y)/\tau$ 给候选打分,其中 $s(x, y) = \textrm{sim}(z_x, z_y) \in [-1, 1]$ 是余弦相似度,$\tau > 0$ 是温度。对一个锚点 $x$,记 $s_j = s(x, y_j)$,其中 $y_1 = y^+$ 是正样本,并令 $\ell$ 为期望 :eqref:`eq_mdl-infonce_def` 内的损失。
    1. 证明 $\mathcal{L}_{\textrm{NCE}} \geq \log\big(1 + (N-1)e^{-2/\tau}\big)$,从而对每个 $N$ 都有 $\hat{I}_{\textrm{NCE}} < 2/\tau$。对 $N = 4096$ 和 $\tau \in \{1, 0.5, 0.1\}$ 计算上限 $\log N - \log\big(1 + (N-1)e^{-2/\tau}\big)$(你应该得到约 $2.0$、$4.0$ 和 $8.3$ nats)。什么时候是温度而不是批次大小限制了界?
    1. 证明对每个负样本 $j \geq 2$ 有 $\partial \ell / \partial s_j = p_j/\tau$,其中 $p_j$ 是候选 $j$ 的 softmax 概率。用诸 $p_j$ 表达 $\partial \ell / \partial s_1$。
    1. 证明当 $\tau \to 0$ 时 $\tau \ell \to \max\{0, \max_{j \geq 2} s_j - s_1\}$,并且

       $$\ell = \log N - \frac{1}{\tau}\Big(s_1 - \frac{1}{N}\sum_{j=1}^N s_j\Big) + O(\tau^{-2}) \quad \textrm{as } \tau \to \infty.$$

       在每个极限下是哪些负样本驱动了梯度 :cite:`Wang.Liu.2021`?
   :exlabel:`ex_mdl-mutual-information-temperature`

1. **由样本得到熵的界。** ●
   :numref:`subsec_mdl-mi-distribution-free` 非正式地陈述了
   :citet:`McAllester.Stratos.2020` 的定理,并对其熵情形证明了一个版本;本题把这个证明收紧并加以应用。从离散分布 $p$ 抽取 $n$ 个独立同分布的值组成样本 $S$。$S$ 的*类型*对每个 $i \geq 1$ 记录在 $S$ 中恰好出现 $i$ 次的不同值的个数;它忘记这些值是什么。设 $B$ 是类型的一个函数,且对每个离散分布都是下置信界:对每个 $p$ 都有 $P_{S \sim p^n}\big(B \leq H(p)\big) \geq 0.95$。令 $\mathcal{T}_0$ 为由 $n$ 个互异值组成的样本的类型。
    1. 正文把保证用于 $n^2$ 个值上的均匀分布。证明任何整数 $M \geq n^2/1.9$ 也同样可行,从而 $B(\mathcal{T}_0) \leq \log M$。这比 $2 \log n$ 改进了多少?
    1. 设 $p$ 在 $M = 2^{256}$ 个值上均匀。$n$ 要多大,$2 \log n$ 才能达到 $H(p)$?这对从样本测量加密密钥的熵意味着什么?
   :exlabel:`ex_mdl-mutual-information-entropy-bounds-samples`

1. **最优 InfoNCE 评论员。** ● 对一个锚点 $x$ 和一个袋子 $v = (y_1, \ldots, y_N)$,其中 $y_1 = y^+$,记 $\ell(x, v) = -\log\big(e^{T(x, y_1)} / \sum_{j=1}^N e^{T(x, y_j)}\big)$,于是 :eqref:`eq_mdl-infonce_def` 的 $\mathcal{L}_{\textrm{NCE}}$ 就是它的期望。
    1. 证明把 $T(x, y)$ 换成 $T(x, y) + c(x)$($c$ 为任意函数)不改变 $\mathcal{L}_{\textrm{NCE}}$。
    1. 洗这个袋子,使正样本落在一致随机选取的位置 $J$,其余 $N - 1$ 个位置放负样本。证明

       $$P(J = i \mid x, y_1, \ldots, y_N) = \frac{e^{\textrm{pmi}(x, y_i)}}{\sum_{j=1}^N e^{\textrm{pmi}(x, y_j)}}.$$

       用 Gibbs 不等式得出:每个形如 $T(x, y) = \textrm{pmi}(x, y) + c(x)$ 的评论员都最小化 $\mathcal{L}_{\textrm{NCE}}$。
    1. 对这个评论员,证明

       $$\hat{I}_{\textrm{NCE}} = I(X;Y) - \mathbb{E}\left[\log \frac{1}{N}\sum_{j=1}^N e^{\textrm{pmi}(x, y_j)}\right].$$

       用大数定律论证:当 $I(X;Y)$ 有限时,修正项在 $N \to \infty$ 时趋于零。用蒙特卡洛在 $\rho = 0.99$、$N = 8$ 处计算这个修正项,并与
       :numref:`subsec_mdl-infonce-learned-critic` 中精确评论员的值(约 $1.4$)与真值($1.96$)之间的差比较。
    1. 近似式 :eqref:`eq_mdl-infonce-smooth-min` 把负样本在平均中的份额换成 $1$,并把 $\textrm{pmi}(x, y^+)$ 换成 $I$。用 Jensen 不等式证明第一个替换使估计降低,第二个替换使估计升高。在
       :numref:`subsec_mdl-infonce-ceiling` 的表格中哪一方胜出?
   :exlabel:`ex_mdl-mutual-information-optimal-critic`

1. **批内负样本与对称损失。**:numref:`subsec_mdl-infonce-learned-critic` 的单元给由 $N$ 个独立样本对 $(x_i, y_i)$ 组成的批次的全部 $N \times N$ 个样本对打分,并把第 $i$ 行的非对角元用作锚点 $x_i$ 的负样本。
    1. 证明每一行都满足 InfoNCE 命题的前提:它的候选 $y_j$($j \neq i$)是独立于 $(x_i, y_i)$ 抽取自 $P_Y$ 的。得出结论:平均行损失 $\mathcal{L}$ 在期望中证明 $I(X; Y) \geq \log N - \mathcal{L}$。
    1. 各行共享候选,所以它们的损失是相依的。这会影响界的有效性、平均行损失的期望,还是它的方差?
    1. CLIP 使用对称损失,即按行与按列交叉熵的均值。证明它以同样的方式给出 $I(X; Y)$ 的界,上限同样是 $\log N$。
    1. 一个联合评论员 $T(x, y)$,即作用在拼接对上的网络,为一个批次的分数需要 $N^2$ 次网络求值,而可分离评论员 $g(x)^\top h(y)$ 只需 $2N$。对 CLIP 的 $N = 32{,}768$ 批次计算两种计数。可分离评论员无法表示对的每一个函数。证明高斯样本对的 pmi 用三维嵌入即可分离,而对 InfoNCE 两维就够。
   :exlabel:`ex_mdl-mi-estimation-in-batch-negatives`

1. **负采样即移位的 PMI。** ● 带负采样的 skip-gram(word2vec 的训练方法)用内积 $s(w, o) = \mathbf{u}_o^\top \mathbf{v}_w$ 给中心词 $w$ 和上下文词 $o$ 打分。它学习区分语料中出现的样本对与上下文词取自分布 $P$ 抽出的 $K$ 个噪声词之一的样本对。设 $p(w, o)$ 是该样本对在语料全部(中心词,上下文词)对中的频率,边缘为 $p(w)$ 和 $p(o)$。对语料取平均,损失为

   $$\ell = -\sum_{w, o} p(w, o) \log \sigma\big(s(w, o)\big) - K \sum_{w} p(w) \sum_{o} P(o) \log \sigma\big(-s(w, o)\big),$$

   其中 $\sigma(s) = 1/(1 + e^{-s})$ 是 sigmoid。假设嵌入的维度足够多,使每个分数 $s(w, o)$ 都能被独立选取。
    1. 证明 $\ell$ 在 $s^*(w, o) = \log \frac{p(w, o)}{p(w)\, P(o)} - \log K$ 处最小,当 $P$ 是一元分布 $p(o)$ 时它等于 $\textrm{pmi}(w, o) - \log K$ :cite:`Levy.Goldberg.2014`。
    1. word2vec 抽取噪声词的概率正比于其计数的 $0.75$ 次幂。证明此时 $s^*$ 与 $\textrm{pmi}(w, o) - \log K$ 相差一个只依赖 $o$ 的项。这个项对哪些上下文词是负的?它如何作用于稀有词的样本对,例如
       :numref:`sec_mdl-mutual-information` 练习
       :exref:`ex_mdl-mutual-information-rare-pairs` 中的 "sri lanka"?
    1. 把 $s^*$ 与练习
       :exref:`ex_mdl-mutual-information-optimal-critic`b 的最优 InfoNCE 评论员比较。为什么负采样的二元分类钉住了 InfoNCE 留白的可加项?
   :exlabel:`ex_mdl-mutual-information-negative-sampling-pmi`

1. [extended] **小尺度上的压缩阶段。** ●●
   :citet:`Shwartz-Ziv.Tishby.2017` 研究了宽度为 12-10-7-5-4-3-2 的全连接 tanh 网络在 $12$ 比特的 $4096$ 个二值输入模式上的表现。对每个隐藏层 $Z$,他们把每个单元的激活分入 $[-1, 1]$ 的 $30$ 个等宽区间,并由分箱值计算 $I(X;Z)$ 和 $I(Y;Z)$。:numref:`subsec_mdl-compression-debate` 描述了关于他们报告的压缩阶段的争论。
    1. 设 $X$ 在 $4096$ 个模式上均匀,并设 $Z_{\textrm{bin}}$ 是确定性网络的分箱层。证明 $I(X;Z)$ 的分箱估计等于 $H(Z_{\textrm{bin}})$,且永不超过 $\ln 4096 \approx 8.32$ nats。训练中它何时会下降?
    1. 固定随机向量 $\mathbf{w} \in \mathbb{R}^{12}$,当 $\mathbf{w}^\top \mathbf{x}$ 超过其在 $4096$ 个模式上的中位数时令 $Y = 1$。训练该 tanh 网络(输出两个单元上加 softmax),用交叉熵损失在随机的 $85\%$ 模式上做 SGD。在训练过程中画出每个隐藏层在信息平面 $\big(I(X;Z), I(Y;Z)\big)$ 中的轨迹。
    1. 用 ReLU 隐藏单元重复 (b),把每个单元分入 $0$ 到其整个训练过程中最大激活之间的 $30$ 个等宽区间。
    1. 记录训练中 $|z| > 0.99$ 的 tanh 单元的比例。(b) 中分箱 $I(X;Z)$ 的下降是否跟踪这个比例?(c) 中更换激活后,哪些关于压缩的结论仍然成立 :cite:`Saxe.Bansal.Dapello.ea.2018`?
   :exlabel:`ex_mdl-mutual-information-compression-phase`

[讨论区](https://d2l.discourse.group/t/36866)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §37.7]{.kicker}

Estimating Mutual Information from Samples<br>**histograms & ranks · KSG nearest neighbors · McAllester–Stratos ceiling · DV & NWJ bounds · InfoNCE**
:::
:::

::: {.slide title="为什么 InfoNCE 至多报告 ln N nats"}
[Motivation: Contrastive Learning vs. Measurement]{.kicker}

在自监督对比学习(SimCLR、CLIP、CPC)中,网络用 $N$ 类交叉熵损失 $\mathcal{L}_{\textrm{NCE}} \ge 0$ 对锚点视图 $x$ 与其正样本 $y^+$ 及 $N - 1$ 个负干扰项打分:

$$\hat{I}_{\textrm{NCE}} = \log N - \mathcal{L}_{\textrm{NCE}} \le \log N$$

- **$\log N$ 批次大小上限:** 当 $N = 128$ 个候选时,即使两个视图共享 $50\text{ nats}$ 的信息,$\hat{I}_{\textrm{NCE}}$ 也永不超过 $\ln 128 = 4.85\text{ nats}$——从 $128$ 个候选中辨认 $1$ 个配对至多展示 $\ln 128\text{ nats}$。
- **基于样本的互信息的两种范式:**
  1. **直接非参数计数(直方图与 KSG):** 对小格或自适应邻居方框中的点计数;在 $1\text{--}2$ 维、小 $I$ 时准确,但在高维中失效。
  2. **变分下界(Barber–Agakov、DV、NWJ、InfoNCE):** 训练辅助解码器或评论员 $T(x, y)$ 来最大化 $I(X; Y)$ 的一个有保证的总体下界。
:::

::: {.slide title="基准:高斯样本对与指数化 PMI 的重尾"}
[Ground Truth & Heavy-Tailed Ratios]{.kicker}

为了在精确真值上检验估计器,我们使用相关系数为 $\rho$ 的标准二元高斯样本对 $(X, Y)$,其中 $I(X; Y) = -\tfrac12\log(1 - \rho^2)$,且逐点互信息是二次的:

$$\textrm{pmi}(x, y) = \log\frac{p(x, y)}{p(x)p(y)} = -\frac{1}{2}\log(1 - \rho^2) - \frac{x^2 - 2\rho xy + y^2}{2(1 - \rho^2)} + \frac{x^2 + y^2}{2}$$

- **两条基本恒等式:** 在联合抽取 $(x, y) \sim P_{X,Y}$ 下,$\mathbb{E}_{P_{X,Y}}[\textrm{pmi}(x, y)] = I(X; Y)$。在独立抽取 $(x, y) \sim P_X \otimes P_Y$(通过把 $y$ 滚动一个索引得到)下,$\mathbb{E}_{P_X \otimes P_Y}[e^{\textrm{pmi}(x, y)}] = 1$,但其方差 $\textrm{Var}_{P_X \otimes P_Y}(e^{\textrm{pmi}}) = e^{2I} - 1$ 随 $I$ 爆炸。

@!mdl-mi-estimation-estimating-mutual-information-2
:::

::: {.slide title="代插直方图:两个相互竞争的偏差"}
[Coarse Binning vs. Finite-Sample Noise]{.kicker}

把每个轴分成 $b$ 个等宽小格并对 $b \times b$ 经验频率表应用离散互信息,会触发两个相反的误差外加一个硬上限 $\log b$:

- **向下数据处理偏差(粗小格):** 由 DPI,$I(X_{\textrm{bin}}; Y_{\textrm{bin}}) \le I(X; Y)$。当小格宽度($\approx 9/b$)超过条件散布 $\sqrt{1 - \rho^2}$($\rho = 0.99$ 时为 $0.14$)时,分箱破坏了精细的相关性。
- **向上有限样本偏差(细小格):** 经验小格频率围绕独立性随机波动,而由于 $D_{\textrm{KL}} \ge 0$,抽样噪声总是冒充成正的互信息。

@!mutual-information-gaussian-binned
:::

::: {.slide title="坐标敏感性与基于秩的分箱"}
[Fixing Grid Distortion in 1D]{.kicker}

尽管真实的 $I(X; Y)$ 对任何双射 $X \mapsto \phi(X)$ 不变,取立方 $X \mapsto X^3$ 会把样本范围拉伸到 $\pm 90$,并把 $90\%$ 的点挤进 2–3 个等宽小格。对排序后的**秩**分箱恢复了在单调映射下精确不变:

@!mdl-mutual-information-mutual-information-as-nonlinear-correlation-2

::: {.d2l-note .warn}
**为什么直方图止步于 $d = 2$:** 对两个 $d$ 维向量、每轴 $b = 10$ 个小格,联合网格有 $b^{2d} = 10^{2d}$ 个小格($d = 5$ 时 $10^{10}$ 个),几乎每个小格都是空的。
:::
:::

::: {.slide title="KSG 自适应最近邻估计器"}
[Local Chebyshev Boxes & Strips]{.kicker}

**Kraskov–Stögbauer–Grassberger (KSG)** 估计器用适应样本密度的局部方框代替固定网格:

::: {.cols .vc}
::: {.col}
- **联合切比雪夫($\ell_\infty$)方框:** 围绕点 $i$,在 $\max(\|x - x_i\|_\infty, \|y - y_i\|_\infty)$ 下找到其第 $m$ 个最近邻的距离 $r_i$,包围约 $m/n$ 的联合质量。
- **完全相同半径 $r_i$ 处的边缘条带:** 计数满足 $\|x_j - x_i\|_\infty < r_i$ 的点数 $n_x^{(i)}$ 和满足 $\|y_j - y_i\|_\infty < r_i$ 的点数 $n_y^{(i)}$。边长 $(2r_i)$ 在比值 $\frac{m/n}{(n_x/n)(n_y/n)}$ 中相消。
- **Digamma 偏差修正($\psi = \Gamma'/\Gamma$):**
  $$\hat{I}_{\textrm{KSG}} = \psi(m) + \psi(n) - \overline{\psi(n_x + 1) + \psi(n_y + 1)}$$
:::

::: {.col .fig}
@fig:mdl-it-ksg-box
:::
:::
:::

::: {.slide title="实现 KSG 并证明其样本上限"}
[Exact Digamma Upper Bound]{.kicker}

由于严格落在半宽为 $r_i$ 的联合 $\ell_\infty$ 方框内的每个点都同时满足 $\|x_j - x_i\|_\infty < r_i$ 和 $\|y_j - y_i\|_\infty < r_i$,两个边缘条带都至少含 $m - 1$ 个点($n_x^{(i)}, n_y^{(i)} \ge m - 1$)。由于 $\psi$ 递增:

$$\hat{I}_{\textrm{KSG}} \le \psi(m) + \psi(n) - 2\psi(m) = \psi(n) - \psi(m) \approx \log\frac{n}{m} \quad (\text{attained when } Y = X)$$

@mdl-mutual-information-the-curse-of-estimation
:::

::: {.slide title="为什么 KSG 在更高维中失效"}
[The Curse of Dimensionality]{.kicker}

在 $\rho = 0.9$ 高斯样本对(真实 $I = 0.830\,d\text{ nats}$)的 $d$ 个独立副本上,KSG($n = 2{,}000, m = 5$)在 $d \le 2$ 时准确,但在 $d \ge 8$ 时停滞在 $3\text{ nats}$ 之下——远低于其 $6.09$ nat 的样本上限:

@!mdl-mi-estimation-ksg-in-dimension

- **局部恒常性的几何失效:** 在 $2d$ 维中捕获 $m/n = 0.0025$ 比例的样本,需要方框在每个轴上横跨 $(m/n)^{1/(2d)}$($d = 1$ 时 $5\%$,$d = 16$ 时跳到 $83\%$),从而把 $7\%$ 宽的条件带涂抹掉。
:::

::: {.slide title="McAllester–Stratos 分布式无关极限"}
[Four-Step Collision Proof]{.kicker}

::: {.cols .vc}
::: {.col}
- **定理(McAllester & Stratos, 2020):** 任何对一切分布都满足 $\Pr(B(S_n) \le I(X; Y)) \ge 0.95$ 的分布式无关估计器 $B(S_n)$ 都被封在 $\mathcal{O}(\log n)$(约 $2\log n$)。
- **生日碰撞证明:** 在 $M = n^2$ 个均匀符号($H = 2\log n$)上,所有 $n$ 次抽取互异的概率 $> 1/2$,迫使任何标签不变的界在每个无碰撞样本上输出 $\le 2\log n$。
:::

::: {.col .fig .big}
@fig:ch37-info-mcallester-stratos-wall
:::
:::
:::

::: {.slide title="化解深度网络压缩之争"}
[What Binned Activations Actually Measure]{.kicker}

::: {.cols .vc}
::: {.col}
在确定性网络中,分箱激活 $Z_{\textrm{bin}} = f_{\textrm{bin}}(X)$ 满足 $H(Z_{\textrm{bin}} \mid X) = 0$,于是:

$$I(X; Z_{\textrm{bin}}) = H(Z_{\textrm{bin}}) - H(Z_{\textrm{bin}} \mid X) = H(Z_{\textrm{bin}})$$

- **饱和与真实互信息:** 随权重增长,$\tanh(z)$ 在 $\pm 1$ 附近饱和,把输入压进两个极端直方图小格,从而降低 $H(Z_{\textrm{bin}})$;而 ReLU 不饱和,真实的未分箱 $I(X; Z)$ 从不下降。
:::

::: {.col .fig}
@fig:ch37-info-tishby-tanh-binning
:::
:::
:::

::: {.slide title="变分下界:估计即优化"}
[Poole et al. Unified Framework]{.kicker}

::: {.cols .vc}
::: {.col}
- **Barber–Agakov(BA):** 用归一化解码器 $q(x \mid y)$ 证明 $I(X; Y) \ge H(X) + \mathbb{E}[\log q(x \mid y)]$。
- **Donsker–Varadhan(DV / MINE)与 NWJ:** 用无约束标量评论员 $T(x, y)$($T^* = \textrm{pmi} + c$),但受制于 $\textrm{Var}_Q(e^{\textrm{pmi}}) = e^{2I} - 1$。
- **InfoNCE(对比式):** 在 $N$ 个批内候选之间归一化 $e^{T(x,y)}$,以低方差换取平滑的 $\log N$ 上限。
:::

::: {.col .fig .big}
@fig:ch37-info-variational-mi-bounds
:::
:::
:::

::: {.slide title="Barber–Agakov 变分解码器界"}
[Reconstruction Certifies Information]{.kicker}

把 $I(X; Y) = H(X) - H(X \mid Y) = H(X) + \mathbb{E}[\log p(x \mid y)]$ 中未知的真实后验 $p(x \mid y)$ 换成任意易处理的解码器 $q(x \mid y)$,便得到 **Barber–Agakov 界**(2003):

$$I(X; Y) \ge H(X) + \mathbb{E}_{(x, y) \sim P_{X,Y}}\big[\log q(x \mid y)\big] = \mathbb{E}_{(x, y) \sim P_{X,Y}}\!\left[\log\frac{q(x \mid y)}{p(x)}\right]$$

- **精确松弛量:** 用 $I(X; Y)$ 减去该界,余下 $\mathbb{E}_{y \sim P_Y}\big[D_{\textrm{KL}}(p(\cdot \mid y) \,\|\, q(\cdot \mid y))\big] \ge 0$,当且仅当 $q(x \mid y) = p(x \mid y)$ 时为零。
- **固定方差 MSE 解码器的代价:** 在我们的单位方差高斯样本对($h(X) = \tfrac12\log(2\pi e)$)上,固定方差高斯解码器 $q(x \mid y) = \mathcal{N}(x; ay, 1)$ 在 $a^* = \rho$ 处证明 $\tfrac12 - \tfrac12\mathbb{E}[(X - aY)^2] = \rho^2/2$——在 $\rho = 0.9$ 时只捕获 $0.830\text{ nats}$ 中的 $0.405$,且随 $\rho \to 1$ 永不超过 $0.5\text{ nats}$。
:::

::: {.slide title="Donsker–Varadhan(DV)与 MINE 评论员界"}
[Exponential Tilting Without H(X)]{.kicker}

::: {.cols .vc}
::: {.col}
在倾斜密度 $\tilde{q}(x) = q(x)e^{T(x)} / Z$($Z = \mathbb{E}_Q[e^T]$)下,DV 缺口等于 $D_{\textrm{KL}}(P \| \tilde{Q}) \ge 0$:

$$D_{\textrm{KL}}(P \| Q) \ge \mathbb{E}_{P}[T] - \log \mathbb{E}_{Q}\big[e^T\big]$$

- **MINE 特化:** 取 $P = P_{X,Y}$、$Q = P_X \otimes P_Y$,在 $T^*(x, y) = \textrm{pmi}(x, y) + c$ 处达到 $I(X; Y)$。
- **NWJ 线性化:** 用 $\log Z \le Z/e$ 得到 $\mathbb{E}_P[T] - e^{-1}\mathbb{E}_Q[e^T]$(小批次上无偏,在 $T^* = 1 + \textrm{pmi}$ 处紧)。
:::

::: {.col .fig}
@fig:ch37-info-dv-nwj-tilting
:::
:::
:::

::: {.slide title="NWJ 界:无偏的批次估计"}
[Linearizing the Logarithm]{.kicker}

在 Donsker–Varadhan 中,$-\log \mathbb{E}_Q[e^T]$ 的外层对数使小批次估计 $\overline{T} - \log \overline{e^T}$ **向上偏**(由 Jensen 不等式,$\mathbb{E}[\log \overline{e^T}] < \log \mathbb{E}[e^T]$)。用切线不等式 $\log Z \le Z/e$(在 $Z = e$ 处紧)把第二项线性化,便得到 **NWJ 界**(Nguyen, Wainwright & Jordan, 2010):

$$I(X; Y) \ge \mathbb{E}_{P_{X,Y}}\big[T(x, y)\big] - e^{-1}\mathbb{E}_{P_X \otimes P_Y}\big[e^{T(x, y)}\big]$$

- **与 §{sec_mdl-divergences-distances} 的 $f$-GAN 对偶的联系:** 写出 $e^{-1}\mathbb{E}_Q[e^T] = \mathbb{E}_Q[e^{T-1}]$ 可见,NWJ 恰是 $f(u) = u\log u$($f^*(t) = e^{t-1}$)时的 Fenchel–Young 评论员界 $\mathbb{E}_P[T] - \mathbb{E}_Q[f^*(T)]$。
- **被钉住的可加常数:** 与 DV 不同,平移 $T$ 会改变 $\log Z - Z/e$;NWJ 在 $T^*(x, y) = 1 + \textrm{pmi}(x, y)$(此时 $Z = \mathbb{E}_Q[e^{1+\textrm{pmi}}] = e$)处唯一取得等式 $I(X; Y)$。
- **无偏但重尾:** 由于没有 $\log$ 包裹期望,NWJ 的小批次平均严格无偏,却受制于爆炸方差 $\textrm{Var}_Q(e^{\textrm{pmi}}) = e^{2I} - 1$。
:::

::: {.slide title="InfoNCE:作为互信息下界的对比检索"}
[In-Batch Softmax Classification]{.kicker}

**InfoNCE**(van den Oord et al., 2018)不对未归一化的指数 $e^{T(x, y)}$ 取平均,而是*在* $N$ 个候选的袋子内部归一化 $e^{T}$——袋子由一个抽自 $p(y \mid x)$ 的正样本 $y_1 = y^+$ 和独立同分布抽自 $P_Y$ 的 $N - 1$ 个负样本 $y_{2:N}$ 组成:

::: {.cols .vc}
::: {.col}
- **对比交叉熵损失:**
  $$\mathcal{L}_{\textrm{NCE}} = -\mathbb{E}\!\left[\log\frac{e^{T(x, y^+)}}{e^{T(x, y^+)} + \sum_{j=2}^N e^{T(x, y_j)}}\right]$$
- **互信息下界:**
  $$\hat{I}_{\textrm{NCE}} = \log N - \mathcal{L}_{\textrm{NCE}} \le I(X; Y)$$
- 自归一化的 softmax 使每个批次项至多为 $\log N$(比值 $\gamma$ 落在 $(0, N]$ 中)。
:::

::: {.col .fig}
@fig:mdl-it-infonce-pos-neg
:::
:::
:::

::: {.slide title="InfoNCE 下界的三步证明"}
[Barber–Agakov on a Bag of N Candidates]{.kicker}

::: {.cols .vc}
::: {.col}
对袋子 $V = (Y_1, \ldots, Y_N)$,其中 $Y_1 = Y^+$、$Y_{2:N} \sim P_Y^{\otimes(N-1)}$:

$$I(X; Y) = I(X; V) \ge \mathbb{E}\!\left[\log\frac{q(V \mid X)}{p(V)}\right] = \log N - \mathcal{L}_{\textrm{NCE}}$$

- **为什么可行:** 独立的负样本不增加互信息($I(X; V) = I(X; Y_1)$),且由 $p(v) = \prod_j p_Y(y_j)$ 的置换对称性,$q(v \mid x) = p(v)\frac{N e^{T(x,y_1)}}{\sum_j e^{T(x,y_j)}}$ 积分为 $1$。
:::

::: {.col .fig}
@fig:ch37-info-infonce-bag-proof
:::
:::
:::

::: {.slide title="为什么 InfoNCE 在 ln N 上限之下平滑弯曲"}
[Exact Critic Slack Analysis]{.kicker}

InfoNCE 被任何形如 $T^*(x, y) = \textrm{pmi}(x, y) + c(x)$ 的评论员最小化。把 $T = \textrm{pmi}$ 代入 $\hat{I}_{\textrm{NCE}} = \log N - \mathcal{L}_{\textrm{NCE}}$ 揭示其精确的总体松弛量:

$$\hat{I}_{\textrm{NCE}} = I(X; Y) - \mathbb{E}\!\left[\log\!\left(\frac{1}{N}e^{\textrm{pmi}(x, y^+)} + \frac{1}{N}\sum_{j=2}^N e^{\textrm{pmi}(x, y_j)}\right)\right]$$

- **平滑最小值近似:** 在分母的平均中,$N - 1$ 个独立的负样本各有期望 $\mathbb{E}[e^{\textrm{pmi}(x, y_j)}] = 1$,而典型的正样本对贡献 $\frac{1}{N}e^{\textrm{pmi}(x, y^+)} \approx \frac{e^I}{N}$:
  $$\hat{I}_{\textrm{NCE}} \approx I - \log\!\left(1 + \frac{e^I}{N}\right) = -\log\!\left(e^{-I} + \frac{1}{N}\right)$$
- **为什么 InfoNCE 提前弯曲:** 恰在 $I = \log N$ 处(此时 $e^I/N = 1$),正样本与 $N-1$ 个负样本对分母的贡献相等,留下 $\hat{I}_{\textrm{NCE}} \approx \log N - \ln 2$(比上限低 $0.69\text{ nats}$)。
:::

::: {.slide title="跨 N 模拟平滑的 InfoNCE 上限"}
[Batch Sizes N = 16, 128, 1024]{.kicker}

用精确评论员 $T^* = \textrm{pmi}$ 扫描真实 $I(X; Y) \in [0.25, 7]$ 与 $N \in \{16, 128, 1024\}$,证实每条曲线都在 $0.1\text{ nat}$ 内跟随平滑最小值 $-\log(e^{-I} + 1/N)$:

@!mutual-information-log-n-ceiling
:::

::: {.slide title="DV 与 NWJ 界中的饥饿批次与命中批次"}
[Why Unnormalized Critics Explode Above ln N]{.kicker}

::: {.cols .vc}
::: {.col}
- **$P_X \otimes P_Y$ 下的稀有样本对彩票:** 一个看似可信的样本对($\textrm{pmi} \approx I$,权重 $e^I$)凭偶然出现的概率约为 $e^{-I}$,于是 $N$ 个负样本的批次平均看到 $N e^{-I}$ 个命中。
- **饥饿批次与命中批次($I > \log N \implies N e^{-I} < 1$):** 大多数批次是*饥饿的*($\overline{e^{\textrm{pmi}}} \ll 1$),使 DV 和 NWJ 疯狂越过 $I$;而稀有的*命中*批次则以标准差 $\sqrt{(e^{2I}-1)/N}$ 爆炸。
:::

::: {.col .fig .big}
@fig:ch37-info-starved-vs-hit-batches
:::
:::
:::

::: {.slide title="在精确评论员上比较 DV、NWJ 与 InfoNCE"}
[200-Batch Quartile Experiment]{.kicker}

用精确评论员评估 $200$ 个大小为 $N = 128$ 的批次,显示一旦 $I > 3$,DV 和 NWJ 就失去稳定,而 InfoNCE 把四分位距保持在 $0.1\text{ nat}$ 之下:

@!mutual-information-perfect-critic-bounds[out=2]
:::

::: {.slide title="在精确评论员上比较 DV、NWJ 与 InfoNCE(续)"}
[200-Batch Quartile Experiment]{.kicker}

图背后的中位数与四分位距;最后两列分别给出错配样本对的均值 $e^{\textrm{pmi}} < 0.1$ 的批次占比,以及含有一个 $e^{\textrm{pmi}} \ge N$ 的错配样本对的批次占比:

@!mutual-information-perfect-critic-bounds[out=1]
:::

::: {.slide title="训练双编码器对比评论员"}
[Separable Inner-Product Architecture]{.kicker}

实践中 $\textrm{pmi}(x, y)$ 是未知的。SimCLR 和 CLIP 这类系统训练一个**可分离的双编码器评论员** $T(x, y) = g(x)^\top h(y)$,嵌入为 $g, h : \mathcal{X} \to \mathbb{R}^d$,通过一次矩阵乘积计算全部 $N \times N$ 个批内分数($2N$ 次编码器前向,而非 $N^2$ 次):
:::

::: {.slide title="训练双编码器对比评论员(续)"}
[Separable Inner-Product Architecture]{.kicker}

@mdl-mi-estimation-training-a-critic-2
:::

::: {.slide title="用 InfoNCE 训练双编码器评论员"}
[Separable Inner-Product Architecture]{.kicker}

@mutual-information-infonce-train
:::

::: {.slide title="把评论员误差与界的松弛拆开"}
[Learned vs. Exact Critic Across Batch Sizes]{.kicker}

在 $\rho = 0.99$($I = 1.96\text{ nats}$)的留出批次上,把训练好的双编码器评论员与精确 $\textrm{pmi}$ 评论员放在一起评估,可以把网络近似误差与界的松弛分开:

@!mdl-mi-estimation-training-a-critic-3

- **界的松弛与温度上限:** 在每个 $N$ 上,学到的评论员与精确评论员之差在 $0.02\text{ nats}$ 以内,证明 $N = 8$(此时 $\ln 8 = 2.08 > 1.96$)时约 $1.4\text{ nat}$ 的读数纯属平滑最小值松弛。此外,对余弦相似度 $T(x, y) = \mathrm{sim}(z_x, z_y)/\tau \in [-1/\tau, 1/\tau]$,分数差至多为 $2/\tau$,这强加了第二个上限 $\hat{I}_{\textrm{NCE}} < 2/\tau$。
:::

::: {.slide title="互信息估计与学习的实用指南"}
[When to Count vs. When to Bound]{.kicker}

在研究和工程中,应当如何选择并解读互信息估计器?

- **低维($d \le 2$)且相关程度中等($I \lesssim 4\text{ nats}$):** 使用 **KSG 最近邻**(或一维中的秩直方图)做直接的、无需调参的非参数测量,误差在 $\sim 0.1\text{ nat}$ 内。
- **高维表示($d \gg 2$):** 由于 $\mathcal{O}(\log n)$ 的 McAllester–Stratos 屏障与方框数的指数增长,直接估计不可能。使用带大负样本池 $N$ 的 **InfoNCE**,并把 $\log N - \mathcal{L}_{\textrm{NCE}}$ 严格解读为已证明的下界。
- **当 $I \gtrsim \log N - 2$ 时避免未归一化的指数评论员(DV / NWJ):** 它们在小批次上报出高于 $\log N$ 的数值,是饥饿批次向上偏差与 $\mathcal{O}(e^I/\sqrt{N})$ 标准差造成的假象。
- **更大的互信息不等于更好的表示(Tschannen et al., 2020):** 下游线性探测精度严重依赖编码器的归纳偏置与评论员温度 $\tau$,常常在更松的互信息界下达到峰值。
:::

::: {.slide title="概念自测:KSG、温度与界的松弛"}
[Check Your Understanding]{.kicker}

检验你对互信息估计与对比界的理解:

1. **确定性副本上的 KSG:** 你在一个 $Y = X \sim \mathcal{N}(0, 1)$ 的连续样本对(真实 $I(X; Y) = \infty$)的 $n = 2{,}000$ 个样本上用 $m = 5$ 个邻居运行 KSG。KSG 返回什么数值,为什么?
2. **余弦温度上限:** 在批大小 $N = 256$、余弦评论员 $T(x, y) = \mathrm{sim}(z_x, z_y)/\tau$($\mathrm{sim} \in [-1, 1]$)的 SimCLR 中,无约束评论员下 $\hat{I}_{\textrm{NCE}}$ 的最大可能值是多少?在温度 $\tau = 0.5$ 下又是多少?
3. **诊断对比损失的缺口:** 在真实 $I(X; Y) = 1.96\text{ nats}$ 的数据集上,你在 $N = 8$($\ln 8 = 2.08\text{ nats}$)训练的 InfoNCE 评论员报出 $\hat{I}_{\textrm{NCE}} = 1.40\text{ nats}$。为什么尽管 $\ln 8 > 1.96$,它仍少了 $0.56\text{ nats}$?
:::

::: {.slide title="概念自测:KSG、温度与界的松弛(续)"}
[Check Your Understanding]{.kicker}

::: {.d2l-note}
**答案:**

1. **KSG 上限:** 当 $Y = X$ 时,联合切比雪夫距离等于边缘距离,所以每个边缘条带只含方框内的 $m - 1 = 4$ 个点,返回 $\psi(2000) - \psi(5) = 6.09\text{ nats} \approx \ln(400)$。
2. **温度与批次上限:** 无约束评论员被钉在 $\ln 256 = 5.55\text{ nats}$。当 $\mathrm{sim} \in [-1, 1]$ 且 $\tau = 0.5$ 时,分数差至多为 $2/\tau = 4$,于是 $\mathcal{L}_{\textrm{NCE}} \ge \ln(1 + 255 e^{-4}) = 1.74$,$\hat{I}_{\textrm{NCE}} \le 5.55 - 1.74 = 3.81 < 2/\tau = 4\text{ nats}$(温度先于批次大小起约束作用)。
3. **平滑最小值松弛:** 即使取精确评论员 $T^* = \textrm{pmi}$,正样本也与均值约为 $1$ 的 $N-1$ 个负样本一起待在它自己的分母里,给出 $-\ln(e^{-1.96} + 1/8) = 1.33\text{ nats}$——缺口是界固有的松弛,而不是评论员失败。
:::
:::

::: {.slide title="总结:互信息估计器与下界"}
[Key Takeaways]{.kicker}

| 估计器 / 下界 | 数学公式 | 上限 / 方差标度 | 最佳区间与主要陷阱 |
|:--|:---|:---|:---|
| **直方图 / 秩** | $b \times b$ 网格上的 $\sum_{i,j} \hat{p}_{ij}\log\frac{\hat{p}_{ij}}{\hat{p}_i\hat{p}_j}$ | $\le \log b$;$\mathbb{R}^{2d}$ 中 $b^{2d}$ 个小格 | 一维秩直方图坐标不变;$d > 2$ 时失效 |
| **KSG 邻居** | $\psi(m) + \psi(n) - \overline{\psi(n_x+1) + \psi(n_y+1)}$ | $\le \psi(n) - \psi(m) \approx \log(n/m)$ | $d \le 2$ 的金标准;方框横跨 $(m/n)^{1/(2d)}$,高维失效 |
| **McAllester–Stratos** | 任何分布式无关的 95% 下界 $B(S_n)$ | $B(S_n) \le \mathcal{O}(\log n)$(约 $2\log n$) | 证明没有模型假设就不可能证明大的 $I$ |
| **Barber–Agakov** | $H(X) + \mathbb{E}_{P_{X,Y}}[\log q(x \mid y)]$ | 松弛量 $\mathbb{E}_y[D_{\textrm{KL}}(p(\cdot\mid y) \| q(\cdot\mid y))]$ | 对分类器证明 $I \ge \log k - L$;需要已知的 $H(X)$ |
| **DV (MINE) 与 NWJ** | $\mathbb{E}_P[T] - \log \mathbb{E}_Q[e^T]$;$\mathbb{E}_P[T] - e^{-1}\mathbb{E}_Q[e^T]$ | 无上限,但 $\textrm{Var}_Q(e^{\textrm{pmi}}) = e^{2I}-1$ | 只要 $I \gtrsim \log N$,饥饿小批次便疯狂越界 |
| **InfoNCE** | $\log N + \mathbb{E}\big[\log\frac{e^{T(x,y^+)}}{\sum_{j=1}^N e^{T(x,y_j)}}\big]$ | $\le \min(\log N, 2/\tau)$;约 $-\log(e^{-I}+1/N)$ | SimCLR/CLIP 的低方差主力;在 $\log N$ 处平滑饱和 |
:::
