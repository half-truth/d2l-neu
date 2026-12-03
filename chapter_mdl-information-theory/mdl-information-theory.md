# 熵、交叉熵与 KL 散度
:label:`sec_mdl-information_theory`

分类器训练时，我们最先查看的就是损失曲线，并且很快学会了解读它的形状：曲线下降是好消息，曲线平坦则令人生疑。但纵轴上的数字却更难解读——到目前为止，我们只能解释其中一个。一个刚初始化的十分类分类器报告的损失约为 $2.30$，:numref:`sec_mlp-implementation` 曾用这个值对未训练的网络做过健全性检查。这个数是 $\ln 10$，即当模型仍认为十个标签同等可能时，从十个标签中说出一个的代价。曲线的另一端则引出更深的问题：最终损失 $0.6$ 算好吗？当曲线趋于平缓时，这个平台究竟是训练中的 bug，还是数据本身不可回避的性质？如果部分标签是错的，任何模型最低能把损失压到多少？

交叉熵损失是 $-\log q(y)$ 的平均值，它度量的是模型对实际发生的标签 $y$ 感到多么惊讶。这个平均量自然地分成两部分。第一部分是*熵*（entropy）：已经知道标签真实分布的人所感受到的平均惊讶。由于熵由数据本身决定，任何模型都无法降低它。第二部分是 *Kullback--Leibler（KL）散度*：用不完美的模型代替真相所带来的额外惊讶。它永不取负值，并且仅当模型与真实分布一致时才为零。因此，一个损失值只能对照这个不可约减的下界来评判。

其中的两个概念我们在上一章已经遇到过：最大似然最小化交叉熵（:numref:`subsec_mdl-nll-crossentropy`），KL 散度永不取负（:numref:`subsec_mdl-max-entropy-derivation`），后一结果即 Gibbs 不等式。在那里它们只是工具，而在本章它们是主角。我们从一副纸牌和一个四符号信源出发，在那里熵就是数是/否问题的次数。随后我们比较成对的分布，回到分类器找出它的损失下界，最后考察当目标被软化、或结果变为连续实数时会发生什么。

对数的底只是单位的选择：底 $2$ 度量的是以*比特*（bit）为单位的信息，底 $e$ 度量的则是以*奈特*（nat）为单位的信息。**我们全篇使用奈特**，与数值库及报告训练损失时使用的自然对数 `log` 保持一致。在数是/否问题时比特更方便，所以我们用下标 $2$ 标记以比特计的量，例如熵记作 $H_2$。一比特等于 $\ln 2 \approx 0.693$ 奈特。
:numref:`tab_mdl-it-notation` 汇总了本章用到的符号。

:信息论一章的符号。二元熵 $H_b(p)$ 是以数为自变量的函数，而不是随机变量的函数。互信息 $I(X;Y)$ 以及最后五行在后面的小节中定义。
:label:`tab_mdl-it-notation`

| Symbol | Meaning | Unit |
|:--|:--|:--|
| $I(x) = -\log p(x)$ | 结果 $x$ 的自信息（惊异度）；按惯例与互信息 $I(X;Y)$ 共用字母 | 奈特 |
| $H(X)$, $H(P)$ | 离散随机变量或分布的熵；下标 $2$（如 $H_2$ 和 $\textrm{CE}_2$）表示以比特计 | 奈特 |
| $H_b(p)$ | 正面概率为 $p$ 的硬币的二元熵 | 奈特 |
| $h(X)$ | 连续随机变量的微分熵 | 奈特，依赖于 $X$ 的单位 |
| $D_{\textrm{KL}}(P \Vert Q)$ | 从 $P$ 到 $Q$ 的 KL 散度 | 奈特 |
| $\textrm{CE}(P, Q)$ | 从 $P$ 到 $Q$ 的交叉熵 | 奈特 |
| $k$ | 类别数（结果集合的大小） | |
| $n$ | 样本数，或一条消息中的符号数；$\mathbb{R}^n$ 中的维数 | |
| $\mathbf{p}$, $\mathbf{q}$ | $k$ 个类上的概率向量（真值，模型） | |
| $\mathbf{z}$ | logits，$\mathbf{q} = \mathrm{softmax}(\mathbf{z})$ | |
| $\epsilon$ | 标签平滑质量（在后面的小节中是噪声变量） | |
| $\tau$ | 温度 | |
| $\rho$ | 标签噪声率：记录下的标签不是干净类别的概率 | |
| $H(X \mid Y)$, $I(X;Y)$ | 条件熵、互信息 | 奈特 |
| $D_f(P \Vert Q)$ | 散度函数为 $f$ 的 f-散度 | |
| $T$ | 判别器：其在两个分布下的平均值给出散度上界的函数 | |
| $g$ | 积分概率度量的检验函数 | |
| $\gamma$ | 两个分布的耦合（传输方案） | |
| $N$ | 被比较的两个样本各自的点数；对比批次中的候选数 | |

```{.python .input #information-theory-imports}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #information-theory-imports}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #information-theory-imports}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #information-theory-imports}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 信息与熵

### 自信息

考虑关于一副刚洗好的纸牌的四份报告。“我看到了一张牌”不传递任何信息，因为这个事件是确定的。“我看到了一张红桃”把结果缩小到四个同等可能的花色之一；“它是黑桃 3”指出的是 $52$ 张同等可能的牌中的一张；而报告整副牌的顺序则确定 $52!$ 种可能排列中的一种。一个事件的概率越小，观察它所获得的信息就越多。Shannon :cite:`Shannon.1948` 用发生概率为 $p(x)$ 的结果 $x$ 的*自信息*（self-information）量化了这一思想，

$$
I(x) = -\log p(x).
$$

这个量也称为该结果的*惊异度*（surprisal），即 :numref:`subsec_info_theory_basics` 中使用的术语：我们越没预料到某个结果，它就越令我们惊讶。重要的是，惊讶属于指派概率的那一方，因此一个自信满满却错得离谱的模型会觉得寻常事件极其令人惊讶。确定性事件携带零信息；把一个结果的概率减半，其惊异度增加 $\ln 2$ 奈特（一比特）。前三份纸牌报告分别携带 $0$、$\ln 4 \approx 1.39$ 和 $\ln 52 \approx 3.95$ 奈特。若以比特计——一比特即从一次公平掷硬币中获得的信息——它们分别携带 $0$、$2$ 和 $5.70$ 比特。

为什么选对数？我们想要三条性质：确定性事件携带零信息；越罕见的事件携带的信息越多；两个独立事件的信息相加。由于独立概率相乘，第三条要求即为 $I(p_1 p_2) = I(p_1) + I(p_2)$。满足这一恒等式的唯一一类递减函数是 $-\log p$ 的正倍数
(:citet:`Csiszar.2008`；习题
:exref:`ex_mdl-information-theory-show-that-self-information` 给出了证明)。选定常数倍数就等于选定单位。

![以概率 $p$ 为自变量、以奈特为单位的自信息 $I(x) = -\log p(x)$。确定性事件（$p = 1$）携带零信息，公平硬币（$p = \tfrac{1}{2}$）携带 $\ln 2 \approx 0.693$ 奈特，且当 $p \to 0$ 时曲线发散。](../img/mdl-it-self-info-curve.svg)
:label:`fig_mdl-self-info-curve`

:numref:`fig_mdl-self-info-curve` 画出了这条曲线：它递减且凸，在 $p = 1$ 处取零，当 $p \to 0$ 时发散。第四份纸牌报告，也就是整副牌的顺序，远远坐落在这条曲线上 $\ln 52!$ 处。我们可以通过 log-gamma 函数计算它的值，$\ln 52! = \ln \Gamma(53)$，而无需真正形成那个 68 位的整数 $52!$。

```{.python .input #information-theory-self-information}
deck_order = math.lgamma(53)          # ln 52! without forming 52!
print(f'the order of the deck: {deck_order:.2f} nats '
      f'= {deck_order / math.log(2):.1f} bits')
```

说出洗好的牌的顺序携带 $156$ 奈特的信息，大约相当于 $226$ 次公平掷硬币的信息量。

### 熵

只有在结果到来之后，我们才能计算惊异度。在此之前，我们可以问：平均而言，我们预计会有多惊讶。设 $X$ 为一个离散随机变量，以概率 $p_i$ 取值 $x_i$。它的*熵*（entropy）是其结果的自信息的期望，

$$
H(X) = -\mathbb{E}_{x \sim P}[\log p(x)] = -\sum_i p_i \log p_i,
$$
:eqlabel:`eq_mdl-ent_def`

并约定 $0 \log 0 = 0$，这一约定由连续性保证正当性（$t \log t \to 0$ 当 $t \to 0$）：不可能的结果不贡献任何东西。由于熵只依赖于 $X$ 的分布 $P$，我们可互换地写作 $H(P)$ 与 $H(X)$。

在有限集合上，以比特计的熵有一个具体的可操作含义：它数的是一个善于提问的人识别结果所需的平均是/否问题数。取四符号 $a, b, c, d$ 上的分布 $P = (\tfrac12, \tfrac14, \tfrac18, \tfrac18)$。我们将贯穿本节使用这个例子，并称它为*二进信源*（dyadic source），因为它的所有概率都是 $\tfrac12$ 的幂。一个善于提问的人先问“是 $a$ 吗？”，一半的情况下问题就此解决。若不是，他问“是 $b$ 后？”，再问“是 $c$ 吗？”，此时“否”就只剩 $d$ 了。期望问题数为

$$
\tfrac12 \cdot 1 + \tfrac14 \cdot 2 + \tfrac18 \cdot 3 + \tfrac18 \cdot 3
= 1.75,
$$

与以比特计的熵吻合：$H_2(P) = \tfrac12 \log_2 2 + \tfrac14 \log_2 4 + 2 \cdot \tfrac18 \log_2 8
= 1.75$ 比特，即 $1.213$ 奈特。每个结果用 $\log_2(1/p_i)$ 个问题识别，这正是它以比特计的自信息。

相比之下，一个无视概率的提问者会问“是 $a$ 或 $b$ 吗？”，再问“两者中的哪一个？”，总是需要 $2$ 个问题。注意，提问策略其实是二进制码的化身：记 $1$ 为是、$0$ 为否，识别一个结果的答案序列就成了它的码字，这里对 $a$、$b$、$c$、$d$ 分别是 $1$、$01$、$001$、$000$。此处平均问题数之所以与熵吻合，是因为每个概率都是 $\tfrac12$ 的幂。用码的语言说，:numref:`sec_mdl-coding-compression` 证明了这个计数从不会偏差太远：对有限集合上的任何分布，最好的策略平均需要 $H_2$ 到 $H_2 + 1$ 个问题。

在代码中，函数 `entropy` 将零概率屏蔽掉，实现了 $0 \log 0 = 0$。我们将贯穿本节复用它，先从二进信源开始。

```{.python .input #information-theory-definition}
def entropy(p):
    """Entropy of a probability vector, in nats (0 log 0 = 0 by masking)."""
    p = np.asarray(p, dtype=float)
    p = p[p > 0]
    return float(-np.dot(p, np.log(p)))

p_dyadic = np.array([1 / 2, 1 / 4, 1 / 8, 1 / 8])
h = entropy(p_dyadic)
print(f'H = {h:.3f} nats = {h / math.log(2):.2f} bits')
```

它返回的正是我们用问题数出的那 $1.75$ 比特。

由于 $0 \le p_i \le 1$，每一项 $-p_i \log p_i$ 都非负，故 $H(X) \ge 0$，且仅当分布为点质量（结果确定的变量）时取等号。还要注意，熵只依赖概率列表，而不依赖结果的数值大小或名字。一个以二进概率取值 $1$、$100$、$10^6$ 和 $10^9$ 的变量，其熵仍是 $1.75$ 比特。

### 联合熵与条件熵
:label:`subsec_mdl-joint-conditional-entropy`

在机器学习中，标签总是与输入成对出现，而一个字符出现在它前面的文本之后。因此我们既需要两个变量合在一起的熵，也需要在已知其中一个之后另一个剩余的熵。第一件事不需要任何新东西：具有联合概率质量函数 $p(x, y)$ 的数对 $(X, Y)$ 就是一个以数对为结果的随机变量，所以它的*联合熵*是 $H(X, Y) = -\mathbb{E}[\log p(X, Y)]$。*条件熵*则是在观察到 $X$ 之后 $Y$ 中遗留的平均惊异度，

$$
H(Y \mid X) = -\mathbb{E}[\log p(Y \mid X)] = \sum_x p(x)\, H(Y \mid X = x),
$$

其中 $H(Y \mid X = x)$ 是条件分布 $p(\cdot \mid x)$ 的熵。因为 $\log p(x, y) = \log p(x) + \log p(y \mid x)$，对两边取期望就得到熵的*链式法则*：

$$
H(X, Y) = H(X) + H(Y \mid X).
$$
:eqlabel:`eq_mdl-entropy-chain-rule`

用文字说，一对变量的熵等于第一个变量的熵加上已知第一个变量后第二个变量剩余的不确定性。反复应用链式法则给出
$H(X_1, \ldots, X_n) = \sum_{i=1}^n H(X_i \mid X_1, \ldots, X_{i-1})$：序列的熵是其各符号熵之和，每个符号以所有前驱符号为条件。语言模型正是按这种从左到右的顺序预测文本的，一次一个符号。

提问游戏直接演示了这个恒等式。设 $X$ 为第一个问题“是 $a$ 吗？”的答案，$Y$ 为二进信源的结果。因为答案是一枚公平硬币，$H_2(X) = 1$ 比特。答“是”之后，再无需问什么（$0$ 比特）。答“否”之后，结果以概率 $(\tfrac12, \tfrac14, \tfrac14)$ 为 $b$、$c$ 或 $d$，其熵为 $1.5$ 比特。对两个答案取平均得
$H_2(Y \mid X) = \tfrac12 \cdot 0 + \tfrac12 \cdot 1.5 = 0.75$ 比特。由链式法则，$H_2(X, Y) = 1 + 0.75 = 1.75$ 比特：第一个答案供出一比特，其余问题供出剩下的部分。这个和等于 $H_2(Y)$，正如它必须的那样：知道结果 $Y$ 就完全决定了答案 $X$，故 $H(X \mid Y) = 0$，于是反序的链式法则读作 $H(X, Y) = H(Y) + 0$。

### 有限集合上的最大熵

一个有 $k$ 个结果的变量，其熵最大能有多大？让我们从最小的情形开始：一次掷硬币。正面概率为 $p$ 的 Bernoulli 变量具有*二元熵*（binary entropy）

$$
H_b(p) = -p \log p - (1-p) \log(1-p),
$$

它是标量 $p$ 的函数，而不是随机变量的函数。
:numref:`fig_mdl-bernoulli-entropy` 画出了这条曲线。熵在 $p \in \{0, 1\}$ 处消失，那里结果是确定的；它在公平硬币处达到峰值，$H_b(\tfrac12) = \ln 2 \approx 0.693$ 奈特（一比特）。一枚 $p = 0.1$ 的偏硬币有 $H_b(0.1) \approx 0.325$ 奈特，因为它的结果要容易猜得多。

![以奈特为单位的二元熵 $H_b(p)$，关于 $p = \tfrac{1}{2}$ 对称，并在该处达到峰值 $\ln 2 \approx 0.693$ 奈特。在确定性的端点 $p = 0$ 与 $p = 1$ 处，结果不携带任何惊讶，熵为零。曲线是凹的：任何弦都位于其下方。](../img/mdl-it-bernoulli-entropy.svg)
:label:`fig_mdl-bernoulli-entropy`

注意这条曲线是凹的：连接其任意两点的弦都位于曲线下方。它在均匀硬币处取峰值，而同一原理对任意有限个结果都成立。若 $X$ 至多取 $k$ 个值，则

$$
H(X) \leq \log k,
$$

当且仅当 $X$ 在全部 $k$ 个值上均匀分布时取等号。均匀分布把概率质量尽可能均匀地铺开，使结果最难以猜测。对四个结果，上界是 $\log_2 4 = 2$ 比特，比二进信源的 $1.75$ 比特高出 $0.25$ 比特。我们把证明推迟到 Gibbs 不等式就位之后，届时它只需一行。由于该不等式比较的是两个分布，我们接下来转向分布的比较。

## KL 散度与交叉熵

### Kullback--Leibler 散度

假设我们想度量一个模型 $Q$ 把真实分布 $P$ 歪曲得有多糟。信息论用 *Kullback--Leibler（KL）散度*（又称*相对熵*（relative entropy））来回答 :cite:`Kullback.Leibler.1951`：当结果实际来自 $P$ 时，相信 $Q$ 的人平均要付出多少额外惊讶。在提问游戏中，以比特计的 KL 散度就是：为 $Q$ 设计的提问策略在来自 $P$ 的结果上平均需要多付出多少个问题——取整到整数问题为止。设 $P$ 和 $Q$ 的概率质量函数（或密度）分别为 $p$ 和 $q$。从 $P$ 到 $Q$ 的 KL 散度是

$$
D_{\textrm{KL}}(P\|Q) = \mathbb{E}_{x \sim P} \left[ \log \frac{p(x)}{q(x)} \right].
$$
:eqlabel:`eq_mdl-kl_def`

期望内的量是 $\log p(x) - \log q(x) = (-\log q(x)) - (-\log p(x))$，即相信 $Q$ 者的惊异度减去相信 $P$ 者的惊异度。当 $Q$ 低估某个结果时（$q(x) < p(x)$）它取正，当 $Q$ 高估时取负。KL 散度在真实分布 $P$ 下对这个差取平均。

因为 $P$ 既提供样本又出现在分子中，这个定义是不对称的：一般地，$D_{\textrm{KL}}(P\|Q) \neq D_{\textrm{KL}}(Q\|P)$。$p(x) = 0$ 的结果不贡献任何东西，遵循约定 $0 \log(0/q) = 0$。但如果某个结果 $p(x) > 0$ 而 $q(x) = 0$，则 $D_{\textrm{KL}}(P\|Q) = +\infty$。

一个小型数值例子让定义变得具体，我们将贯穿本节余下部分沿用它。设 $P = (0.6, 0.3, 0.1)$ 为真值，$Q = (0.2, 0.5, 0.3)$ 为三个结果上的一个模型。则

$$
D_{\textrm{KL}}(P\|Q)
= 0.6 \ln\frac{0.6}{0.2} + 0.3 \ln\frac{0.3}{0.5} + 0.1 \ln\frac{0.1}{0.3}
= 0.659 - 0.153 - 0.110 = 0.396 \textrm{ nats},
$$

而反方向给出 $D_{\textrm{KL}}(Q\|P) = 0.365$ 奈特。以比特计，两个方向分别是 $0.571$ 和 $0.527$。两者不仅不同，而且第一个值告诉我们：相信 $Q$ 的提问者对每个结果平均要比必需的多问 $0.57$ 个问题——这是对来自 $P$ 的长串结果取的平均。

下面是离散 KL 散度的代码，通过屏蔽 $P$ 的零概率来实现 $0 \log 0 = 0$，与 `entropy` 中的做法相同。我们在运行中的这对分布上双向求值，也在一个宣称第三个结果不可能的模型 $Q' = (0.5, 0.5, 0)$ 上求值。

```{.python .input #information-theory-definition-2}
def kl_divergence(p, q):
    """KL(P || Q) for two probability vectors, in nats; inf where q = 0 < p."""
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    m = p > 0
    if np.any(q[m] == 0):
        return float('inf')
    return float(np.dot(p[m], np.log(p[m] / q[m])))

p = np.array([0.6, 0.3, 0.1])
q = np.array([0.2, 0.5, 0.3])
print(f'KL(P||Q) = {kl_divergence(p, q):.4f} nats, '
      f'KL(Q||P) = {kl_divergence(q, p):.4f} nats')
print(f"KL(P||Q') = {kl_divergence(p, [0.5, 0.5, 0.0])}")
```

要记住的是第二行。模型 $Q'$ 给一个十分之一概率出现的结果指派了零概率，其 KL 散度为无穷大：一个宣称某事件不可能的模型，当该事件发生时会被无限惊讶。

### Gibbs 不等式

平均额外惊异度有没有可能是负的？如果可能，一个错误的模型在平均上就会比真相本身还少惊讶。Gibbs 不等式 :cite:`Gibbs.1902` 排除了这一点：没有任何模型能在平均上胜过真相。由于后面的一切都建立在这个结果之上，我们完整地证明它，作为对凹函数取平均的一个推论。对任何凹函数 $f$ 和任何具有有限均值的随机变量 $X$，*Jensen 不等式*断言

$$
\mathbb{E}[f(X)] \le f(\mathbb{E}[X]).
$$

用文字说，先平均再施加 $f$ 得到的值更大。当 $X$ 取两个值时，这就是 :numref:`fig_mdl-bernoulli-entropy` 中弦位于曲线下方这一事实本身。若 $f$ 严格凹，则等号仅在 $X$ 以概率一为常数时成立（:numref:`subsec_mdl-jensen` 证明一般情形）。我们只需要对一个函数——对数——使用 Jensen 不等式，而它是严格凹的：平均值的对数不小于对数的平均值。

**命题（Gibbs 不等式）。** *对同一空间上的任何分布 $P$ 和 $Q$，*

$$
D_{\textrm{KL}}(P\|Q) \geq 0,
$$

*当且仅当 $P = Q$ 时取等号。*

**证明。** 若存在 $x$ 使 $q(x) = 0$ 而 $p(x) > 0$，则散度为 $+\infty$，无需证明，故设不然。将散度改写为在 $x \sim P$ 下 $\log(q(x)/p(x))$ 的平均值的相反数，并对对数应用 Jensen 不等式：

$$
\begin{aligned}
D_{\textrm{KL}}(P\|Q)
&= -\mathbb{E}_{x\sim P}\!\left[\log\frac{q(x)}{p(x)}\right]
\geq -\log \mathbb{E}_{x\sim P}\!\left[\frac{q(x)}{p(x)}\right] \\
&= -\log \!\!\sum_{x\,:\,p(x)>0}\!\! q(x)
= -\log Q(\textrm{supp}\,P)
\geq 0.
\end{aligned}
$$

前面的负号把 Jensen 的“至多”翻转成“至少”。证明的其余部分发生在第二行。期望跑遍 $P$ 的支撑集，即 $p(x) > 0$ 的那些结果。因子 $p(x)$ 相消，剩下该支撑集上 $Q$ 的总概率——一个至多为 $1$ 的数，其负对数因此非负。对连续密度，同样的步骤把求和换成积分后依然成立。要使等号成立，两个不等式都必须取等。因为对数严格凹，第一个不等式取等仅当对 $P$-几乎所有的 $x$（即在 $P$-概率为零的集合之外），$q(x)/p(x)$ 等于常数 $c$；第二个不等式要求 $Q(\textrm{supp}\,P) = 1$。在 $P$ 的支撑上对 $q = c\,p$ 求和（或积分）便强制 $c = 1$，故 $q = p$（对密度，同样在概率为零的集合之外）。$\blacksquare$

这个证明依赖一个想法。在真值下取平均，比值 $q/p$ 至多为 $1$，所以它的对数平均至多为 $0$，等号仅当 $q/p$ 完全不变时成立（即 $q = p$）。一个模型只有在对的时候才不付出额外惊讶。

Gibbs 不等式立即敲定了我们尚未证明的均匀上界。对 $k$ 个结果上的任何分布 $P$ 与同一集合上的均匀分布 $U$，有 $D_{\textrm{KL}}(P\|U) = \sum_i p_i \log(k\,p_i) = \log k - H(P)$，它非负，且仅当 $P = U$ 时为零。

它还证明了条件化不可能在平均上增大熵。比较数对 $(X, Y)$ 的联合分布与其边缘分布的乘积。对数比为 $\log \frac{p(x, y)}{p(x)\,p(y)} = \log p(y \mid x) - \log p(y)$，其在联合分布下的期望是 $H(Y) - H(Y \mid X)$。由于该期望是一个 KL 散度，

$$
H(Y) - H(Y \mid X) = D_{\textrm{KL}}(p_{X,Y} \,\|\, p_X\, p_Y) \ge 0,
$$

当且仅当 $X$ 和 $Y$ 独立时取等号。平均而言，知道 $X$绝不会使 $Y$ 更不确定。但某一次*特定的*观察却可以。假设当 $X = 0$ 时 $Y$ 必为反面，当 $X = 1$ 时 $Y$ 是一枚公平硬币，而 $X = 1$ 五分之一的概率发生。总体上 $Y$ 以概率 $0.1$ 落在正面，故 $H(Y) = H_b(0.1) \approx 0.325$ 奈特。观察到 $X = 1$ 把我们对 $Y$ 的不确定性提高到 $\ln 2 \approx 0.693$ 奈特；而条件熵对 $X$ 的两种结果取平均，给出 $H(Y \mid X) = 0.2 \cdot 0.693 \approx 0.139$ 奈特，不到 $H(Y)$ 的一半。

### 交叉熵

分类器用一个与 KL 散度关系密切的量来训练。从 $P$ 到 $Q$ 的*交叉熵*是相信 $Q$ 者在来自 $P$ 的结果上的平均惊异度，

$$
\textrm{CE}(P, Q) = -\mathbb{E}_{x \sim P} [\log q(x)].
$$
:eqlabel:`eq_mdl-ce_def`

在期望内加上再减去 $\log p(x)$——只要 $H(P)$ 有限这就是合法的——就把模型的惊异度拆成真值自身的熵加上超额散度：

$$
\textrm{CE}(P, Q) = H(P) + D_{\textrm{KL}}(P\|Q).
$$
:eqlabel:`eq_mdl-ce_decomp`

因此交叉熵是一个不可约减的熵下界加上一个非负的超额：由 Gibbs 不等式，$\textrm{CE}(P, Q) \ge H(P)$，等号当且仅当 $Q = P$。对我们运行中的这一对，$\textrm{CE}(P, Q) = -(0.6 \ln 0.2 + 0.3 \ln 0.5 + 0.1 \ln 0.3) = 1.294$ 奈特，$H(P) = 0.898$ 奈特；其差 $0.396$ 奈特正是我们先前算出的 KL 散度。由于 $H(P)$ 不依赖于 $Q$，对 $Q$ 最小化交叉熵等价于最小化 KL 散度。离散数据上的最大似然做的正是这件事：其平均负对数似然就是从经验数据分布到模型的交叉熵（:numref:`subsec_mdl-nll-crossentropy`）。

:numref:`fig_mdl-code-length-bars` 在提问游戏中对二进信源 $P$ 和均匀模型 $U = (\tfrac14, \tfrac14, \tfrac14, \tfrac14)$ 演示了这一分解。针对 $P$ 设计的提问平均需要 $H_2(P) = 1.75$ 个问题。均匀策略下固定问两个问题需要 $\textrm{CE}_2(P, U) = 2$ 个问题，所以浪费是 $D_{\textrm{KL}}(P\|U) = 0.25$ 比特。由于提问策略就是二进制码，这些数字同时也是每符号的平均码长（比特）。（对这一对特定的分布，反向散度 $D_{\textrm{KL}}(U\|P)$ 恰好也等于 $0.25$ 比特——这正是我们早前用另一对分布来展示 KL 散度不对称性的原因。）

![分解式 :eqref:`eq_mdl-ce_decomp` 在二进信源 $P = (\tfrac{1}{2}, \tfrac{1}{4}, \tfrac{1}{8}, \tfrac{1}{8})$ 与均匀模型 $U$ 上的体现，以比特计。针对 $P$ 设计的提问平均需要 $H_2(P) = 1.75$ 个问题，固定问两个问题需要 $\textrm{CE}_2(P, U) = 2.0$，浪费为 $D_{\textrm{KL}}(P\|U) = 0.25$ 比特。](../img/mdl-it-code-length-bars.svg)
:label:`fig_mdl-code-length-bars`

### KL 散度的链式法则
:label:`subsec_mdl-kl-chain-rule`

熵沿数对分裂：$(X, Y)$ 中的惊讶等于 $X$ 中的惊讶加上 $Y$ 中剩余的惊讶
(:numref:`subsec_mdl-joint-conditional-entropy`)。KL 散度以同样的方式、因同样的理由分裂。设 $P_{X,Y}$ 和 $Q_{X,Y}$ 为两个联合分布，分解为 $p(x, y) = p(x)\,p(y \mid x)$ 和 $q(x, y) = q(x)\,q(y \mid x)$。比值 $p(x, y)/q(x, y)$ 的对数便是两项之和，在 $P_{X,Y}$ 下取期望就得到 KL 散度的*链式法则*：

$$
D_{\textrm{KL}}(P_{X,Y}\|Q_{X,Y}) = D_{\textrm{KL}}(P_X\|Q_X) + \mathbb{E}_{x \sim P_X}\big[D_{\textrm{KL}}(P_{Y \mid x}\|Q_{Y \mid x})\big].
$$
:eqlabel:`eq_mdl-kl-chain`

一个错误的数对模型先为它关于 $X$ 的错误付出代价，然后在已知 $X$ 之后，平均而言再为它关于 $Y$ 的错误付出代价。注意平均跑的是真值 $P_X$，而不是模型。这个恒等式只是一行代数，而本书余下的部分要靠它的三个推论。

第一，KL 散度在独立坐标上相加。若 $X$ 和 $Y$ 在 $P$ 与 $Q$ 下都独立，则条件项不再依赖于 $x$，数对的散度就是两个散度之和。从我们运行中的这对分布取 $10$ 次独立抽样，就把 $P$ 与 $Q$ 分隔开 $10 \cdot 0.396 = 3.96$ 奈特——这正是长样本远比短样本更能区分两个分布的原因。第二，两个联合分布之间的散度至少等于其边缘分布之间的散度，因为条件项由 Gibbs 不等式知非负。丢掉一个变量只会让两个分布更难区分。隐变量模型正依赖于此：数据与隐变量之上的联合散度在相差一个常数的意义下就是它们能计算的目标，而它超出仅数据散度的部分即条件项，也就是证据下界的差距（:numref:`sec_mdl-latent-em-elbo`）。第三，把该法则反复用于一个序列给出

$$
D_{\textrm{KL}}(P_{X_1, \ldots, X_n}\|Q_{X_1, \ldots, X_n}) = \sum_{i=1}^n \mathbb{E}_{x_{<i} \sim P}\big[D_{\textrm{KL}}(P_{X_i \mid x_{<i}}\|Q_{X_i \mid x_{<i}})\big],
$$

所以自回归模型在整条序列上的超额损失是它在各步超额损失之和。因此，把每个下一个 token 都预测好，与把整条序列建好模是同一个任务，而 :numref:`subsec_mdl-perplexity` 用这个分解为每个语言模型的损失给出了下界。

## 分类损失

在 $k$ 类分类问题中，单个样本的目标是把全部质量放在记录标签 $y$ 上的 one-hot 分布，而模型输出一个预测分布 $\mathbf{q} = (q_1, \ldots, q_k)$。二者之间的交叉熵 :eqref:`eq_mdl-ce_def` 坍缩成一项 $-\log q_y$，也就是模型在观察到的标签处的惊异度。对 $n$ 个标签为 $y_i$、预测为 $\mathbf{q}_i$ 的样本取平均，就得到*交叉熵损失*

$$
\textrm{CE} = -\frac{1}{n} \sum_{i=1}^n \log q_{i, y_i},
$$

以奈特计量。深度学习框架直接从 *logits* $\mathbf{z}$——其 softmax 为 $\mathbf{q}$ 的未归一化分数——计算这个损失。它们在内部应用数值稳定的 log-softmax，因为先算出概率本身，遇到大的 logits 会溢出，遇到很负的 logits 会下溢成 $\log 0$（:numref:`subsec_softmax-implementation-revisited`；
:numref:`subsec_mdl-stable-softmax` 推导了稳定形式）。在接下来的几个小节里，我们将拆解这个损失对数据中的噪声、概率校准以及软化目标各说了什么。

### 不可约减的损失
:label:`subsec_mdl-irreducible-loss`

在本节开头我们问过：当部分标签是错的时候，损失最低能到多少？在固定的训练集上，这个答案没有信息量：一个足以记住数据集的大网络可以拟合每一条记录标签——包括错的那部分——并把训练损失推向零。这个问题只有在模型没见过的新样本上才有实质内容，而在那里，one-hot 目标并不是全部的真相。在真实数据中，标签很少是输入的确定性函数：同一张图像可能因真实的歧义或标注错误而得到不同的标签。输入 $\mathbf{x}$ 的真值是其标签从中抽取的条件分布，而记录下的标签只是它的一个样本。

设输入 $\mathbf{x}$ 与标签 $y \in \{1, \ldots, k\}$ 服从一个联合分布，其中 $p(\cdot \mid \mathbf{x})$ 是标签的真实条件分布，$q(\cdot \mid \mathbf{x})$ 是任意模型的预测。随着新样本数增长，它们的平均损失收敛到其在 $(\mathbf{x}, y)$ 上的期望，我们称之为*总体损失*（population loss）。任何模型都无法把这个总体损失压到标签在给定输入下的平均熵之下。

**命题（不可约减的分类损失）。** *任何模型的总体交叉熵损失满足*

$$
\begin{aligned}
\mathbb{E}_{(\mathbf{x}, y)}\big[-\log q(y \mid \mathbf{x})\big]
&= \mathbb{E}_{\mathbf{x}}\big[H(p(\cdot \mid \mathbf{x}))\big]
+ \mathbb{E}_{\mathbf{x}}\big[D_{\textrm{KL}}\big(p(\cdot \mid \mathbf{x}) \,\|\, q(\cdot \mid \mathbf{x})\big)\big] \\
&\ge \mathbb{E}_{\mathbf{x}}\big[H(p(\cdot \mid \mathbf{x}))\big],
\end{aligned}
$$
:eqlabel:`eq_mdl-irreducible-loss`

*且等号当且仅当对几乎所有的 $\mathbf{x}$（即在概率为零的集合之外的所有输入）有 $q(\cdot \mid \mathbf{x}) = p(\cdot \mid
\mathbf{x})$。*

**证明。** 对 $\mathbf{x}$ 条件化。内层对 $y$ 的期望是交叉熵 $\textrm{CE}(p(\cdot \mid \mathbf{x}), q(\cdot \mid \mathbf{x}))$，所以分解式 :eqref:`eq_mdl-ce_decomp` 在每个 $\mathbf{x}$ 处逐点成立（所有熵都有限，至多 $\log k$）。对 $\mathbf{x}$ 取外层期望即得恒等式。由 Gibbs 不等式，每个 KL 项非负，而非负项的平均为零当且仅当几乎每一项都为零。$\blacksquare$

这个下界是标签在给定输入下的条件熵
(:numref:`subsec_mdl-joint-conditional-entropy`)。它是数据的内在属性：任何架构、任何额外训练数据、任何更长的训练日程都无法降低它。在本节的所有结果中，这是每当你读损失曲线时都该记住的那一个。三个例子说明它意味着什么：

* 预测均匀分布的模型在每个输入上承受 $\ln k$ 的交叉熵，与标签无关；对 $k = 10$ 就是我们熟悉的 $2.30$ 奈特。
* 当标签是输入的确定性函数时，每个 $H(p(\cdot \mid \mathbf{x}))$ 都是零，完美的模型可达到损失 $0$。
* 在对称标签噪声下，干净类别由输入决定，而记录标签以概率 $1 - \rho$ 等于干净类别、以概率 $\rho/(k-1)$ 等于其余 $k - 1$ 个类别中的每一个。在每个输入处，条件熵为
  $H = -(1-\rho)\log(1-\rho) - \rho\log\tfrac{\rho}{k-1} = H_b(\rho) + \rho\log(k-1)$。
  当 $\rho = 0.1$、$k = 10$ 时，这个下界是 $0.325 + 0.220 = 0.545$ 奈特。只要 $1 - \rho > \rho/(k-1)$，预测干净类别仍然是最优的，所以最高可达准确率为 $1 - \rho$（此处 $90\%$）。

在运行下一个单元之前，先停下来猜一猜：在这个噪声设定下，一个给干净类别指派概率 $0.99$ 的自信预测器的损失是多少？它十有九次正确，而且每次都近乎确定。代码将它与均匀预测器和报告真实条件分布 $q = p$ 的 *Bayes 预测器*作比较。

```{.python .input #mdl-information-theory-the-irreducible-loss}
k, rho = 10, 0.1
p_noisy = np.array([1 - rho] + [rho / (k - 1)] * (k - 1))  # clean class first
predictors = {'uniform': np.full(k, 1 / k),
              'confident 0.99': np.array([0.99] + [0.01 / (k - 1)] * (k - 1)),
              'Bayes q = p': p_noisy}
print(f'floor = H(p) = {entropy(p_noisy):.3f} nats')
for name, q_hat in predictors.items():
    ce = float(-np.dot(p_noisy, np.log(q_hat)))
    print(f'{name:15s} CE = {ce:.3f} nats')
```

过度自信的预测器承受 $0.689$ 的损失，远高于下界：每个被翻转的标签都让它措手不及，而它的高置信度在十分之一被翻转的标签上付出的代价，远超它在其余标签上赚到的。只有 Bayes 预测器达到了下界。

现在可以回答开篇的问题了：最终损失 $0.6$ 算好吗？在干净标签上，下界为零，$0.6$ 还留有充足的改进空间。可是在这些含噪标签上，它距离下界只差 $0.06$ 奈特，几乎没有余量了。停在下界处的平台只是数据的一种属性；只有停在下界之上的平台才指向模型或其训练的局限。请记住，这一切都只适用于新数据。在留出集上，损失*低于*下界不可能来自一个更好的模型，习题
:exref:`ex_mdl-information-theory-label-noise-floor` 会问它真正意味着什么。

到目前为止，我们为单一的惩罚项（$-\log q_y$）、未修改的 one-hot 标签以及可数的结果导出了损失下界。在本节余下的部分里，我们依次放松这三个假设，考察其他惩罚项、软化目标和连续实值结果。

### 合当评分规则

损失下界只有真实条件概率才能达到，而这恰恰是当我们打算把分类器的输出解释为概率时想要的性质。决策论给这个性质起了名字。*评分规则*（scoring rule）为“当类别 $y$ 实际发生时报告概率向量 $\mathbf{q}$”这一行为指派惩罚 $S(\mathbf{q}, y)$。若如实报告是最优的，则称该规则是*合当的*（proper）：当标签服从 $\mathbf{p}$ 时，期望惩罚 $\mathbb{E}_{y \sim \mathbf{p}}[S(\mathbf{q}, y)]$ 在报告 $\mathbf{q} = \mathbf{p}$ 时最小。若这一如实报告是唯一的极小化者，则称其*严格合当*（strictly proper）。交叉熵损失就是*对数评分*（log score）$S(\mathbf{q}, y) = -\log q_y$，而 Gibbs 不等式表明它严格合当：其期望惩罚为 $\textrm{CE}(\mathbf{p}, \mathbf{q})$，在 $\mathbf{q} = \mathbf{p}$ 处唯一最小。

因此，在一个丰富到足以容纳真值的模型类上取总体最优时，用交叉熵训练的分类器输出的是真实条件概率。特别地，它的预测是*校准的*（calibrated）：在所有模型对某给定类别预测概率为 $0.8$ 的输入中，该类别实际发生的比例约为 $80\%$。（有限的训练集或受限的模型类仍可能使训练出的网络在实践中失准。）

对数评分不是唯一的严格合当评分规则。*Brier 评分* $S(\mathbf{q}, y) = \sum_j (q_j - \mathbf{1}(j = y))^2$ 同样严格合当，而且与对数评分不同，它对自信的错误施加有界惩罚，而 $-\log q_y$ 在那里发散 :cite:`Gneiting.Raftery.2007`。习题
:exref:`ex_mdl-information-theory-scoring-rule-is-strictly` 计算其超额惩罚，并考察一个看似合理、结果却不合当的规则。

### 标签平滑

到目前为止，我们的训练目标一直是 one-hot 标签。用一个更软的目标替换它，会同时改变损失对 logits 的要求与损失下界的位置，而且确实有这么做实际的理由。one-hot 目标要求 softmax 层根本做不到的事：给真实类指派概率 $1$ 需要它的 logit 无穷大于其他所有 logit。结果，损失没有有限的极小化者，梯度下降只要训练还在进行就会一直把 logits 推得更开。*标签平滑*（label smoothing）
:cite:`Szegedy.Vanhoucke.Ioffe.ea.2016` 通过把 one-hot 目标 $\mathbf{e}_y$ 与全部 $k$ 类上均匀分布的比例 $\epsilon$ 混合来修复这一点：

$$
\mathbf{p}^\epsilon = (1 - \epsilon)\, \mathbf{e}_y + \frac{\epsilon}{k}\, \mathbf{1}.
$$
:eqlabel:`eq_mdl-label-smoothing-target`

在这个目标下，真实类获得概率 $1 - \epsilon +
\epsilon/k$，其余每类获得 $\epsilon/k$。训练目标就是针对这个平滑目标的普通交叉熵 $\textrm{CE}(\mathbf{p}^\epsilon, \mathbf{q})$（与
:numref:`sec_training_recipes` 中使用的损失相同）。它在 $\mathbf{q} = \mathbf{p}^\epsilon$ 处最小，而 softmax 可以用一个有限的 logit 间距达到它——真实类的 logit 与每个竞争 logit 之间有有限差距：

$$
z_y - z_j = \log\frac{1 - \epsilon + \epsilon/k}{\epsilon/k}
= \log\!\Big(1 + \frac{k(1-\epsilon)}{\epsilon}\Big).
$$

对 $k = 10$ 个类和 $\epsilon = 0.1$，这个最优 logit 间距是 $\ln 91 \approx 4.51$，最优处的损失等于平滑目标的熵，$H(\mathbf{p}^\epsilon) = 0.500$ 奈特。

看看没有平滑时 logits 漂移得多快，是很有教益的。考虑一个 logits 从零开始、以步长 $1$ 做梯度下降更新的单个样本。交叉熵对 logits 的梯度是 $\mathbf{q} - \mathbf{p}^\epsilon$。在 one-hot 目标下，所有错误类保持并列，每一步把真实类与其余各类之间的间距 $g$ 拉宽 $(1 - q_y) + q_j = k/(e^g + k - 1)$，当 $g$ 较大时它近似为 $k e^{-g}$。把 $g$ 增加 $k e^{-g}$ 相当于把 $e^g$ 乘以 $e^{k e^{-g}} \approx 1 + k e^{-g}$，也就是每步大约给 $e^g$ 加上 $k$。因此 $t$ 步后我们预计 $e^g \approx kt$，即 $g \approx \ln(kt)$。间距从不停止增长，不过其增长是对数的：多十倍的步数只增加 $\ln 10 \approx 2.30$。$10{,}000$ 步后，我们预计 $g \approx \ln 10^5 \approx 11.51$。下一个单元分别在不平滑与平滑两种情形下运行这个梯度下降。

```{.python .input #information-theory-label-smoothing}
k, checkpoints = 10, (10, 100, 1000, 10000)
for eps in (0.0, 0.1):
    p_eps = np.full(k, eps / k)
    p_eps[0] += 1 - eps                   # the true class first
    z = np.zeros(k)                       # the logits of one example
    for step in range(1, checkpoints[-1] + 1):
        q = np.exp(z - z.max())
        z -= q / q.sum() - p_eps          # gradient step, step size 1
        if step in checkpoints:
            log_q = z - z.max() - np.log(np.exp(z - z.max()).sum())
            print(f'eps = {eps}  step {step:5d}  gap = {z[0] - z[1]:5.2f}  '
                  f'loss = {-p_eps @ log_q:.4f}')
print(f'optimum for eps = 0.1: gap = ln 91 = {math.log(91):.2f}, '
      f'loss = H(p_eps) = {entropy(p_eps):.4f}')
```

在 one-hot 目标下，logit 间距依次达到 $4.29$、$6.87$、$9.21$ 和 $11.51$。我们的近似 $\ln(kt)$ 预测出 $4.61$、$6.91$、$9.21$ 和 $11.51$：实际间距起初略低于估计（那里 $k e^{-g}$ 还很粗糙），从 $1{,}000$ 步起就与估计精确到小数点后两位了。与此同时，损失持续缓慢下降却从不到达零。在一个足以拟合其训练集的神经网络中，这种无界漂移表现为权重不断增长、对每条训练样本——包括标错的那些——都给出接近 $1$ 的预测概率。相比之下，$\epsilon = 0.1$ 时间距在第 $100$ 步就稳定在 $4.51$ 并保持不动，损失则停在 $0.500$。

训练现在有了有限的最优，不过对平滑后的模型必须小心解读。即使它毫无误差地预测了平滑目标，其训练损失也是停在 $H(\mathbf{p}^\epsilon)$ 而非零。而且，它的输出不再是真实条件概率：任何类别的概率都不会超过 $1 - \epsilon + \epsilon/k$（此处 $0.91$）。实践中 $\epsilon = 0.1$ 是标准选择，:numref:`sec_training_recipes` 的训练配方也采用它。习题
:exref:`ex_mdl-information-theory-label-smoothing` 探究标签平滑对错误类别 logits 的影响。

### 知识蒸馏
:label:`subsec_mdl-distillation`

软目标也可以来自另一个训练好的模型。*知识蒸馏*（knowledge distillation）
:cite:`Hinton.Vinyals.Dean.2015` 训练一个紧凑的*学生*网络去模仿一个更大的*教师*网络[, 这一方法在
:numref:`sec_lm_distillation` 中被应用于语言模型]{.content-visible when-profile="staging"}。学生不在 one-hot 标签上训练，而是在教师对各类别的完整概率分布上训练。手写“2”更像“7”而不是“0”，这一信息是 one-hot 标签丢弃的；它藏在教师的 logits 里那些错误类的分量中。（习题 :exref:`ex_mdl-information-theory-label-smoothing`
问：为什么用标签平滑训练的教师传递的这类信息更少。）

与任何固定的目标分布一样，当学生复现目标本身时损失最小，所以分解式 :eqref:`eq_mdl-ce_decomp` 在这里没有新增什么。真正需要解释的是损失的量纲中那个乍看之下很随意的因子。

因为训练良好的教师的 softmax 输出接近 one-hot，它分给错误类的概率通常小得对学生几乎没有牵引力。所以我们先把两个分布都*软化*：在应用 softmax 之前把 logits 除以一个*温度* $\tau > 0$：

$$
p_j^{(\tau)} = \mathrm{softmax}(\mathbf{z}^{\textrm{tea}}/\tau)_j, \qquad
q_j^{(\tau)} = \mathrm{softmax}(\mathbf{z}^{\textrm{stu}}/\tau)_j.
$$

取 $\tau > 1$ 会压缩 logits 之间的间距，把概率质量推向错误类。蒸馏损失是这两个软化分布之间的 KL 散度，乘以 $\tau^2$：

$$
\mathcal{L}_{\textrm{distill}}
= \tau^2\, D_{\textrm{KL}}\big(\mathbf{p}^{(\tau)} \,\|\, \mathbf{q}^{(\tau)}\big).
$$
:eqlabel:`eq_mdl-distill-loss`

这个损失为零当且仅当学生匹配软化后的教师。要弄清为什么需要因子 $\tau^2$，让我们对某个学生 logit 求未缩放 KL 项的导数。其中只有交叉熵部分
$-\sum_j p_j^{(\tau)} \log q_j^{(\tau)}$ 依赖学生，而温度 $\tau$ 下 log-softmax 的导数是熟悉的 softmax 减目标的表达式再乘以 $1/\tau$：

$$
\frac{\partial}{\partial z^{\textrm{stu}}_j}
D_{\textrm{KL}}\big(\mathbf{p}^{(\tau)} \| \mathbf{q}^{(\tau)}\big)
= \frac{1}{\tau}\big(q_j^{(\tau)} - p_j^{(\tau)}\big).
$$

于是每个学生 logit 被推动的量，是该类上学生与教师软化概率之差除以 $\tau$。

在高温下，这个概率差也会收缩。减去平均 logit $\bar z$ 不改变 softmax，而对大的 $\tau$ 可将 $e^{(z_j - \bar z)/\tau} \approx 1 + (z_j - \bar z)/\tau$ 展开到一阶。因为中心化的偏差 $z_j - \bar z$ 之和为零，softmax 分母近似为 $k$，给出 $\mathrm{softmax}(\mathbf{z}/\tau)_j \approx \tfrac{1}{k}\big(1 + (z_j - \bar z)/\tau\big)$。因此 $q_j^{(\tau)} - p_j^{(\tau)}$ 以 $1/\tau$ 的速度收缩，未缩放的梯度以 $1/\tau^2$ 的速度收缩：

$$
\frac{1}{\tau}\big(q_j^{(\tau)} - p_j^{(\tau)}\big)
\;\approx\; \frac{1}{k\,\tau^2}\Big(\big(z^{\textrm{stu}}_j - \bar z^{\textrm{stu}}\big)
- \big(z^{\textrm{tea}}_j - \bar z^{\textrm{tea}}\big)\Big).
$$

把损失乘以 $\tau^2$ 恰好抵消这个衰减，使梯度量级在 $\tau$ 变化时大致恒定。这种稳定性在实践中至关重要，因为蒸馏损失很少单独使用：它通常以固定权重加到硬标签的标准交叉熵损失上。没有 $\tau^2$ 因子，调节 $\tau$ 会不经意间改变两个损失的相对权重；有了它，温度只控制学生能看到多少教师的那些微小的错误类概率。

让我们用教师 logits $(5, 2, -1)$、学生 logits $(3, 3, 0)$ 数值验证这一缩放。两个向量的均值都是 $2$，所以 $\tau^2$ 倍的梯度应收敛于
$\tfrac13\big((1, 1, -2) - (3, 0, -3)\big) = (-0.667, 0.333, 0.333)$，其范数为 $0.816$。在下面的单元中，我们用自动微分计算未缩放 KL 项在五个温度下的梯度，并比较乘以 $\tau^2$ 前后的范数。

```{.python .input #information-theory-distillation}
#@tab mxnet
z_tea = mnp.array([5.0, 2.0, -1.0])
z_stu = mnp.array([3.0, 3.0, 0.0])
z_stu.attach_grad()                   # every backward() overwrites the grad
print(' tau  |grad|  |tau^2 grad|  tau^2 grad')
for tau in (1.0, 2.0, 5.0, 10.0, 20.0):
    with autograd.record():
        p_tau = npx.softmax(z_tea / tau)
        kl = (p_tau * (mnp.log(p_tau) - npx.log_softmax(z_stu / tau))).sum()
    kl.backward()
    g = z_stu.grad.asnumpy()
    print(f'{tau:4.0f}  {np.linalg.norm(g):.4f}  '
          f'{np.linalg.norm(tau**2 * g):12.3f}  {np.round(tau**2 * g, 3)}')
limit = (z_stu - z_stu.mean()) - (z_tea - z_tea.mean())
limit = limit.asnumpy() / len(limit)
print(f'limit {"":6s}  {np.linalg.norm(limit):12.3f}  {np.round(limit, 3)}')
```

```{.python .input #information-theory-distillation}
#@tab pytorch
z_tea = torch.tensor([5.0, 2.0, -1.0])
z_stu = torch.tensor([3.0, 3.0, 0.0], requires_grad=True)
print(' tau  |grad|  |tau^2 grad|  tau^2 grad')
for tau in (1.0, 2.0, 5.0, 10.0, 20.0):
    p_tau = torch.softmax(z_tea / tau, 0)
    kl = (p_tau * (torch.log(p_tau) - torch.log_softmax(z_stu / tau, 0))).sum()
    g = torch.autograd.grad(kl, z_stu)[0].numpy()
    print(f'{tau:4.0f}  {np.linalg.norm(g):.4f}  '
          f'{np.linalg.norm(tau**2 * g):12.3f}  {np.round(tau**2 * g, 3)}')
limit = (z_stu - z_stu.mean()) - (z_tea - z_tea.mean())
limit = limit.detach().numpy() / len(limit)
print(f'limit {"":6s}  {np.linalg.norm(limit):12.3f}  {np.round(limit, 3)}')
```

```{.python .input #information-theory-distillation}
#@tab tensorflow
z_tea = tf.constant([5.0, 2.0, -1.0])
z_stu = tf.Variable([3.0, 3.0, 0.0])
print(' tau  |grad|  |tau^2 grad|  tau^2 grad')
for tau in (1.0, 2.0, 5.0, 10.0, 20.0):
    with tf.GradientTape() as tape:
        p_tau = tf.nn.softmax(z_tea / tau)
        kl = tf.reduce_sum(
            p_tau * (tf.math.log(p_tau) - tf.nn.log_softmax(z_stu / tau)))
    g = tape.gradient(kl, z_stu).numpy()
    print(f'{tau:4.0f}  {np.linalg.norm(g):.4f}  '
          f'{np.linalg.norm(tau**2 * g):12.3f}  {np.round(tau**2 * g, 3)}')
limit = (z_stu - tf.reduce_mean(z_stu)) - (z_tea - tf.reduce_mean(z_tea))
limit = limit.numpy() / len(limit)
print(f'limit {"":6s}  {np.linalg.norm(limit):12.3f}  {np.round(limit, 3)}')
```

```{.python .input #information-theory-distillation}
#@tab jax
z_tea = jnp.array([5.0, 2.0, -1.0])
z_stu = jnp.array([3.0, 3.0, 0.0])

def distill_kl(z_stu, z_tea, tau):
    p_tau = jax.nn.softmax(z_tea / tau)
    return (p_tau * (jnp.log(p_tau) - jax.nn.log_softmax(z_stu / tau))).sum()

print(' tau  |grad|  |tau^2 grad|  tau^2 grad')
for tau in (1.0, 2.0, 5.0, 10.0, 20.0):
    g = np.asarray(jax.grad(distill_kl)(z_stu, z_tea, tau))
    print(f'{tau:4.0f}  {np.linalg.norm(g):.4f}  '
          f'{np.linalg.norm(tau**2 * g):12.3f}  {np.round(tau**2 * g, 3)}')
limit = (z_stu - z_stu.mean()) - (z_tea - z_tea.mean())
limit = np.asarray(limit) / len(limit)
print(f'limit {"":6s}  {np.linalg.norm(limit):12.3f}  {np.round(limit, 3)}')
```

没有 $\tau^2$ 因子时，梯度会坍缩：其范数从 $\tau = 1$ 时的 $0.64$ 降到 $\tau = 20$ 时的 $0.0021$，缩小约三百倍；$\tau$ 最后翻倍把它除以约四，正如 $1/\tau^2$ 所预测。包含该因子时，范数保持在 $0.64$ 与 $0.92$ 之间。它略微越过渐近极限 $0.816$，在 $\tau = 5$ 附近达到峰值，然后以 $1/\tau$ 量级的速率缓慢回落（在 $\tau = 20$ 时仍读得 $0.854$）。还要注意，$\tau = 1$ 时损失退化为普通的 KL 散度；对 one-hot 教师（其熵为零）它变成普通的交叉熵损失，所以标准监督训练是一个特例。

## 密度的熵与 KL 散度

到目前为止，每个结果都是离散可数的。相比之下，回归目标是由概率密度描述的实数，求和变成积分。KL 散度完好地经受住这一转变，熵却没有：连续熵可以取负值，并且依赖于变量所用的单位。因此，连续模型的负对数似然损失可以降到零以下，而且每当我们重新缩放数据，它的下界就会移动。保有其绝对意义的是高出下界的超额部分，以及在同一数据上任意两个模型之间的损失之差。（初读时，你可以跳过这三个小节，直接从小节的最后一段继续。）

### 微分熵
:label:`subsec_mdl-differential-entropy`

对具有密度 $p$ 的连续随机变量 $X$，把离散熵中的求和换成积分，得到*微分熵*：

$$
h(X) = -\int p(x) \log p(x) \,dx.
$$
:eqlabel:`eq_mdl-diff-ent-def`

它是期望的负对数密度，而密度值不是概率：它们带有 $1/x$ 的单位，可以轻松超过 $1$。我们用小写的 $h$ 区分微分熵与离散的 $H$，因为二者的行为大不相同。

最简单的例子已经说明了原因。$[0, a]$ 上的均匀密度在整个区间上等于 $1/a$，所以
$h = -\int_0^a \tfrac1a \log \tfrac1a \,dx = \log a$。当 $a = \tfrac12$ 时，这给出 $-\ln 2 \approx -0.693$ 奈特——一个任何离散分布都不可能具有的负熵。更糟的是，把同一段长度改用厘米而不是米来量，$a$ 乘以 $100$，$h$ 就加上 $\ln 100 \approx 4.61$ 奈特，尽管底层的不确定性根本没有改变。

在任何光滑的变量替换下都会发生同样的移动。若 $y = g(x)$ 可逆且导数为 $g'$，则 $Y$ 在 $g(x)$ 处的密度是 $p_X(x)/\lvert g'(x)\rvert$，因此

$$
h(Y) = h(X) + \mathbb{E}\big[\log\lvert g'(X)\rvert\big].
$$

对随机向量 $\mathbf{x} \in \mathbb{R}^n$，定义和这条变换法则都保持完全相同的形式，只是积分换成了 $\mathbb{R}^n$ 上的积分，$\lvert g'\rvert$ 换成雅可比行列式 $\lvert\det \partial g/\partial \mathbf{x}\rvert$。拉伸变量会增大其微分熵，压缩变量则使熵无界下降。正如我们将在
:numref:`subsec_mdl-gaussian-max-entropy` 中推导的，标准差为
$\sigma$ 的高斯分布具有微分熵 $h = \tfrac12 \log(2\pi e \sigma^2)$，一旦 $\sigma < (2\pi e)^{-1/2} \approx 0.24$ 它就变负。

幸运的是，KL 散度并不具有这种对单位的敏感性。若我们对数据密度 $p$ 和模型密度 $q$ 施加同一个变量替换，二者都被除以同一个雅可比因子，它在比值 $p/q$ 内部相消。因此 KL 散度对可逆重参数化不变。例如对 $[0, a_1]$ 上的两个均匀密度 $p_1$ 与 $[0, a_2]$ 上的 $p_2$，其中 $a_1 \le a_2$，有 $\int p_1 \log(p_1/p_2)\,dx = \log(a_2/a_1)$：取 $a_1 = \tfrac12$、$a_2 = 1$，无论用来还是厘米量度，它都是 $\ln 2 \approx 0.693$ 奈特。用于训练连续模型的交叉熵 $-\mathbb{E}_P[\log q]$ 平移同样的常数，而该常数不依赖于模型，所以梯度和极小化者都保持不变。只要 $h(p)$ 有限，分解式
:eqref:`eq_mdl-ce_decomp` 在把 $H$ 换成 $h$ 后依然成立，于是密度的最大似然在总体层面最小化 $D_{\textrm{KL}}(p\|q_{\boldsymbol\theta})$。

还要注意，微分熵并不是离散熵在细分割下的简单极限。把实轴分割成宽度 $\Delta$ 的格子，令 $X_\Delta$ 记录 $X$ 落在哪个格子。对格子 $i$ 内的点 $x_i$，$P(X_\Delta = i) \approx p(x_i)\Delta$，且

$$
H(X_\Delta) + \log \Delta \to h(X) \quad \textrm{as } \Delta \to 0
$$

只要 $p$ 正则到使 Riemann 和收敛于积分（例如 $p$ 连续且 $p$、$p \log p$ 都 Riemann 可积）。离散熵 $H(X_\Delta)$ 自身像 $\log(1/\Delta)$ 一样发散，因为越细的网格总是需要更多是/否问题，而 $h(X)$ 正是减去这一增长后剩下的有限偏移。对 $[0, 1]$ 上的均匀密度取 $\Delta = \tfrac18$，八个格子同等可能，故 $H_2(X_\Delta) = 3$ 比特，$\log_2 \Delta = -3$，二者相加得 $0 = h$。习题 :exref:`ex_mdl-information-theory-quantized-entropy` 证明这个极限并在高斯上数值检验它。

### 高斯之间的 KL 散度

当回归模型预测一个实数连同其不确定性时，它最常输出一个高斯分布：一个均值和一个方差。把这样的模型与数据比较，或把两个高斯模型互相比较，需要两个高斯之间的 KL 散度，而它有一个干净的闭式。对
$P = \mathcal{N}(\mu_1, \sigma_1^2)$ 和 $Q = \mathcal{N}(\mu_2, \sigma_2^2)$，

$$
D_{\textrm{KL}}\!\left(\mathcal{N}(\mu_1,\sigma_1^2) \,\big\|\, \mathcal{N}(\mu_2,\sigma_2^2)\right)
= \log\frac{\sigma_2}{\sigma_1} + \frac{\sigma_1^2 + (\mu_1 - \mu_2)^2}{2\sigma_2^2} - \frac{1}{2}.
$$
:eqlabel:`eq_mdl-gaussian_kl`

这个公式把标准差的对数比与 $P$ 的方差、均值平方误差结合起来，后者都相对于模型的方差 $\sigma_2^2$ 量度。正如 Gibbs 不等式所保证的，它非负，且仅当 $\mu_1 = \mu_2$ 且 $\sigma_1 = \sigma_2$ 时为零。它也明显不对称，因为 $\sigma_1$ 与 $\sigma_2$ 以不同的方式进入。习题
:exref:`ex_mdl-information-theory-gaussian-kl` 直接从定义推导这个表达式。

从最简单的情形开始：等方差下的单位均值平移，$P = \mathcal{N}(0, 1)$ 与 $Q = \mathcal{N}(1, 1)$。此时公式在两个方向上都简化为 $(\mu_1 - \mu_2)^2/(2\sigma^2) = \tfrac12$ 奈特。现在让方差不同：取 $P = \mathcal{N}(0, 1)$、$Q = \mathcal{N}(0, 4)$，于是 $\sigma_2 = 2$。代入得
$D_{\textrm{KL}}(P\|Q) = \ln 2 + \tfrac18 - \tfrac12 \approx 0.318$ 奈特，而反方向给出
$D_{\textrm{KL}}(Q\|P) = -\ln 2 + 2 - \tfrac12 \approx 0.807$ 奈特，是前者的 $2.5$ 倍以上。

:numref:`fig_mdl-kl-integrand` 揭示了每个方向的散度从何而来。在两个方向上，被积函数都在 $|x| = (8 \ln 2/3)^{1/2} \approx 1.36$ 处变号——两个密度交叉的地方。面板 (a) 中，宽模型解释窄数据：它在核心区过于惊讶（$|x| < 1.36$，贡献 $+0.424$），在尾部则比真值略微不那么惊讶（贡献 $-0.106$）。面板 (b) 中，窄模型必须解释宽数据：核心贡献 $-0.240$，而尾部——窄模型对实际发生的结果指派了极小的概率——贡献了可观的 $+1.046$。

![KL 散度在 $\mathcal{N}(0,1)$ 与 $\mathcal{N}(0,4)$ 之间的来源。(a) 由宽模型解释的窄分布：正的核心与略负的尾部相加得 $0.318$ 奈特。(b) 由窄模型解释的宽分布：窄模型指派概率很小的尾部贡献 $1.05$ 奈特，核心为 $-0.24$，总计 $0.807$。两个方向上都在 $|x| = 1.36$ 处变号。](../img/mdl-it-kl-integrand.svg)
:label:`fig_mdl-kl-integrand`

窄模型对宽数据的惊讶，远甚于宽模型对窄数据的惊讶。一般地，当出现一个它几乎排除掉的结果时，KL 散度对模型的惩罚很重；而当模型只是把多余的概率铺在没有数据出现的区域上时，惩罚保持温和。这种不对称对单向还是反向拟合生成模型意味着什么，是
:numref:`sec_mdl-fwd-vs-rev-kl` 的主题。

这个定义还提示了一个在没有闭式时估计 KL 散度的一般方法：从 $P$ 抽样并对 $\log p(x) - \log q(x)$ 取平均。因为我们稍后会依赖基于样本的估计，值得在这个高斯对上检查它们有多准。下一个单元实现了闭式和 Monte Carlo 估计器及其标准误。

```{.python .input #information-theory-example-1}
def gaussian_kl(mu1, sigma1, mu2, sigma2):
    """Closed-form KL(N(mu1, sigma1^2) || N(mu2, sigma2^2)), in nats."""
    return (math.log(sigma2 / sigma1)
            + (sigma1 ** 2 + (mu1 - mu2) ** 2) / (2 * sigma2 ** 2)
            - 0.5)

def gaussian_log_pdf(x, mu, sigma):
    """Log-density of N(mu, sigma^2) at x."""
    return (-0.5 * math.log(2 * math.pi * sigma ** 2)
            - (x - mu) ** 2 / (2 * sigma ** 2))

def mc_kl(mu1, sigma1, mu2, sigma2, n=200000):
    """Monte Carlo estimate of the same KL from n samples x ~ P, with its
    standard error."""
    x = np.random.default_rng().normal(loc=mu1, scale=sigma1, size=n)
    r = gaussian_log_pdf(x, mu1, sigma1) - gaussian_log_pdf(x, mu2, sigma2)
    return float(r.mean()), float(r.std() / math.sqrt(n))
```

对均值平移的情形，我们可以预先预测估计器的精度。对数比是 $\log p(x) - \log q(x) = \tfrac12 - x$，它在 $P$ 下的方差为 $1$，所以 $n = 2 \cdot 10^5$ 个样本的平均值的标准误为 $1/\sqrt{n} = 0.0022$。

然而对方差不同的那一对，两个方向的估计难度并不相同。除符号外，二者平均的是同一个函数 $\ln 2 - \tfrac38 x^2$，但一个从窄高斯抽样，另一个从宽高斯抽样，而宽高斯中 $x^2$ 的波动是四倍。让我们估计全部三个散度并检验。

```{.python .input #information-theory-example-2}
pairs = {'N(0,1) || N(1,1)': (0.0, 1.0, 1.0, 1.0),
         'N(0,1) || N(0,4)': (0.0, 1.0, 0.0, 2.0),
         'N(0,4) || N(0,1)': (0.0, 2.0, 0.0, 1.0)}
print(f'{"P || Q":18s} {"closed":>7s} {"sampled":>8s} {"std err":>8s}')
for name, args in pairs.items():
    estimate, std_err = mc_kl(*args)
    print(f'{name:18s} {gaussian_kl(*args):7.4f} {estimate:8.4f} {std_err:8.4f}')
```

标准误分别为 $0.0022$、$0.0012$ 和 $0.0047$，每个估计都落在闭式值的几个标准误之内。注意，从宽高斯抽样的那个方向噪声是反向的四倍，意味着要达到同样精度需要十六倍的样本。:numref:`fig_mdl-kl-integrand` 的面板 (b) 解释了原因：这个散度的大部分来自尾部，那里对数比很大而样本稀少。我们将在
:numref:`sec_mdl-mi-estimation` 中以大得多的规模再次遇到这同样的抽样困难。

### 最大熵与高斯
:label:`subsec_mdl-gaussian-max-entropy`

在有限集合上，均匀分布使不确定性最大。实轴上哪个密度扮演同样的角色？不加任何约束时，没有：没有密度能在整个 $\mathbb{R}$ 上均匀，而拉伸密度会使微分熵无界增大。那就换个思路：固定高斯模型报告的两个矩——均值 $\mu$ 和方差 $\sigma^2$。在具有这两个矩的所有密度中，高斯拥有最大的微分熵。在这个精确的意义上，高斯噪声模型做的假设最少：它只承诺一个均值和一个方差，此外别无他物。

这个证明与我们为均匀上界所做的一行论证如出一辙，只带一个转折。在离散情形，$-\log u(x) = \log k$ 在所有结果上是常数，所以每个分布 $P$ 到均匀模型的交叉熵都是 $\log k$。这里设 $\varphi$ 表示均值 $\mu$、方差 $\sigma^2$ 的高斯密度。它的惊异度
$-\log \varphi(x) = \tfrac{1}{2}\log(2\pi\sigma^2) + \tfrac{(x-\mu)^2}{2\sigma^2}$
不再是常数，但它是 $x$ 的二次函数，而二次函数的期望只通过我们固定的那两个矩依赖于 $P$。对每个均值为 $\mu$、方差为 $\sigma^2$ 的密度 $P$，

$$
\textrm{CE}(P, \varphi)
= \tfrac{1}{2}\log(2\pi\sigma^2) + \frac{\mathbb{E}_P\big[(x-\mu)^2\big]}{2\sigma^2}
= \tfrac{1}{2}\log(2\pi\sigma^2) + \tfrac{1}{2}
= \tfrac{1}{2}\log(2\pi e \sigma^2).
$$

值得注意的是，到 $\varphi$ 的交叉熵不依赖于是哪个这样的 $P$ 生成了数据。取 $P = \varphi$ 就把交叉熵化成熵，所以这个常数就是高斯自身的微分熵，也就是我们前面引用的闭式。对具有同样矩的任何其他密度 $P$，分解式 :eqref:`eq_mdl-ce_decomp`（$H$ 换成 $h$）与 Gibbs 不等式给出

$$
h(P) = \textrm{CE}(P, \varphi) - D_{\textrm{KL}}(P\|\varphi)
\leq \tfrac{1}{2}\log(2\pi e \sigma^2) = h(\mathcal{N}(\mu, \sigma^2)),
$$
:eqlabel:`eq_mdl-gaussian-max-entropy`

等号当且仅当 $P = \mathcal{N}(\mu, \sigma^2)$。（若
$h(P) = -\infty$，不等式平凡成立。）这个界的差距
$D_{\textrm{KL}}(P\|\varphi)$ 还有一个直接解读：当数据不是高斯分布时，它是最好的高斯模型所付出的超额损失（习题 :exref:`ex_mdl-information-theory-gaussian-excess`）。

均匀分布与高斯分布是同一条原理的两个实例。只要某个候选密度的惊异度在每个满足约束的分布下平均为同一个常数，该候选就在它们全体中使熵最大。:numref:`subsec_mdl-max-entropy-derivation` 对任意统计量期望上的约束以完全的一般性确立了这一结果，在那里使熵最大的分布构成指数族。非负整数 $\{0, 1, 2, \ldots\}$ 上的几何分布是第三个例子：它的惊异度是结果的仿射函数，所以它在具有给定均值的非负整数分布中使熵最大。

让我们退一步看看还有什么悬而未决。早前，离散模型 $Q'$ 给实际发生的结果指派了零概率，使其 KL 散度为无穷；:numref:`fig_mdl-kl-integrand` 中的窄高斯已经很接近，它把大部分散度积累在它几乎排除掉的尾部。把几个随机数映射成一张图像的生成模型，把它的全部概率质量放在像素空间里一张薄薄的曲面上。如果真实数据不恰好落在这张曲面上，KL 散度就是无穷，无论这张曲面紧挨着数据经过还是相隔十万八千里。
:numref:`sec_mdl-divergences-distances` 表明，凡是由密度比 $p/q$ 构造的散度都共享这种盲区，而
:numref:`sec_mdl-test-functions-transport` 发展出仍能区分近与远的比较度量。第二个问题就在眼前。早前我们数了是/否问题并把它们读作二进制码字，但那只是针对惊异度为整数比特的二进信源。
:numref:`sec_mdl-coding-compression` 为任意信源构造编码，并追问真实的压缩器能离熵多近。

## 总结

交叉熵损失度量模型在数据上的平均惊异度。它分解为数据的熵——任何模型都无法降低——加上从数据到模型的 KL 散度——由 Gibbs 不等式知它永不取负、且仅对真实分布为零。因此任何损失值都必须对照其不可约减的下界来评判：标签在给定输入下的条件熵，在新数据上只有真实条件概率才能达到它。当输入唯一决定标签时，该下界为零；在速率 $\rho$ 的对称标签噪声下则为 $H_b(\rho) + \rho \log(k-1)$。

以比特计时，有限信源的熵等于识别一个结果所需的平均是/否问题数（误差在一问以内），且对 $k$ 个结果至多为 $\log_2 k$。软化目标会移动最优点：标签平滑造出一个有限的、损失下界为正的最优 logit 间距，而知识蒸馏去匹配软化后的教师，因子 $\tau^2$ 使梯度量级在温度变化时保持平稳。对连续密度，微分熵可以为负并随计量单位移动，而 KL 散度与交叉熵的极小化者都保持不变。

## 习题

1. **自信息的唯一性。** ● 证明自信息在相差一个尺度因子下唯一：若 $(0, 1]$ 上严格递减的函数 $I(p)$ 满足 $I(1) = 0$ 且对一切 $p_1, p_2 \in (0, 1]$ 有 $I(p_1 p_2) = I(p_1) + I(p_2)$，则存在常数 $c > 0$ 使 $I(p) = -c \log p$。对 $t \geq 0$ 使用函数 $g(t) = I(e^{-t})$ 进行证明。
   :exlabel:`ex_mdl-information-theory-show-that-self-information`

1. [code] **标签噪声下界。** $k$ 类标签以概率 $1-\rho$ 正确，否则在其余 $k-1$ 类上均匀分布，且与输入无关。
    1. 假设干净标签是输入的函数。证明任何分类器的总体交叉熵至少为
       $H_b(\rho) + \rho\log(k-1)$，最优预测是含噪条件分布本身，并且只要 $1 - \rho > \rho/(k-1)$，最优准确率就是 $1-\rho$。
    1. 对 $k = 10$ 与 $\rho = 0.05, 0.1, 0.2$ 计算该下界。
    1. 一位同事报告：在一个已知每个划分都含 $10\%$ 此类噪声的 10 类数据集上，验证损失为 $0.40$ 奈特。列出可能的解释，说明下界排除了哪些、不排除哪些。
    1. 将 :numref:`sec_softmax_scratch` 的 softmax 回归在 Fashion-MNIST 上训练，并把 $10\%$ 的训练与测试标签按此方式翻转。将测试损失与 $0.545$ 比较、测试准确率与
       $90\%$ 比较。差距很大。(a) 的哪个假设被 Fashion-MNIST 违反了？线性模型自身的误差额外增加了什么？你如何估计实际适用的下界？
   :exlabel:`ex_mdl-information-theory-label-noise-floor`

1. **其他评分规则。** 评分规则 $S(\mathbf{q}, y)$ 严格合当，若期望惩罚
   $\mathbb{E}_{y \sim \mathbf{p}}[S(\mathbf{q}, y)]$ 在 $\mathbf{q} = \mathbf{p}$ 处唯一最小。对对数评分而言，这一性质正是 Gibbs 不等式。
    1. 证明：取 $S(\mathbf{q}, y) = \sum_j (q_j - \mathbf{1}(j = y))^2$，Brier 评分的期望超出如实报告的期望的部分为
       $\|\mathbf{q} - \mathbf{p}\|^2$，因此 Brier 评分严格合当
       :cite:`Gneiting.Raftery.2007`。
    1. 线性评分 $S(\mathbf{q}, y) = -q_y$ 奖励放在被观察类别上的概率。哪种报告使其期望惩罚最小？线性评分合当吗？用它训练的分类器对一个以概率 $0.6$ 属于类 $1$、概率 $0.4$ 属于类 $2$ 的输入会报告什么？
   :exlabel:`ex_mdl-information-theory-scoring-rule-is-strictly`

1. **歧义输入上的标签平滑。** ● 标签平滑用目标 :eqref:`eq_mdl-label-smoothing-target` 训练。
    1. 在训练分布中，输入 $\mathbf{x}$ 以概率 $p(y \mid \mathbf{x})$ 携带标签 $y$。证明该输入的期望平滑损失在
       $\mathbf{q}^*(\cdot \mid \mathbf{x}) = (1 - \epsilon)\,
       p(\cdot \mid \mathbf{x}) + \tfrac{\epsilon}{k}\mathbf{1}$ 处最小。如何从 $\mathbf{q}^*$ 恢复出
       $p(\cdot \mid \mathbf{x})$？极小化者能指派给一个类别的最大概率是多少？
    1. 对一个 logits 为 $\mathbf{z}$、$\mathbf{q} = \mathrm{softmax}(\mathbf{z})$ 的样本，$\textrm{CE}(\mathbf{p}^\epsilon, \mathbf{q})$ 对 $z_j$ 的梯度是 $q_j - p^\epsilon_j$。对 $\epsilon > 0$，证明在每个驻点处所有错误类的 logits 都相等。
    1. 在 one-hot 目标（$\epsilon = 0$）下，错误类 logit 的梯度是 $q_j$，损失没有驻点。证明：对单个样本的 logits 做梯度下降仍会缩小两个错误类 logits 之间的差，并解释为什么当 $q_y \to 1$ 时这种缩小会停滞。在网络中，所有样本的 logits 都由共享特征计算得出。因此哪些错误类 logits 之间的差能在 $\epsilon = 0$ 的训练中幸存？为什么用 $\epsilon > 0$ 训练会消除它们？
    1. :citet:`Muller.Kornblith.Hinton.2019` 观察到，用标签平滑训练的教师经蒸馏损失 :eqref:`eq_mdl-distill-loss` 得到的学生更差。用 (b) 和 (c) 的结果解释这一观察。
   :exlabel:`ex_mdl-information-theory-label-smoothing`

1. [code] **高温下的蒸馏。** ●
   :citet:`Hinton.Vinyals.Dean.2015` 在其 2.1 节中说：高温下，蒸馏退化为以平方误差匹配零均值 logits。
    1. 写 $q_j = p_j(1 + u_j)$，使 $\sum_j p_j u_j = 0$，并把
       $D_{\textrm{KL}}(\mathbf{p} \| \mathbf{q}) = -\sum_j p_j \log(1 + u_j)$
       展开到二阶，得到

       $$
       D_{\textrm{KL}}(\mathbf{p} \| \mathbf{q}) =
       \frac{1}{2}\sum_j \frac{(q_j - p_j)^2}{p_j}
       + O\big(\|\mathbf{q} - \mathbf{p}\|^3\big).
       $$

       把这个展开与
       $\mathrm{softmax}(\mathbf{z}/\tau)$ 在
       :numref:`subsec_mdl-distillation` 中的大 $\tau$ 近似结合，证明当 $\tau \to \infty$ 时，

       $$
       \tau^2 D_{\textrm{KL}}\big(\mathbf{p}^{(\tau)} \,\|\, \mathbf{q}^{(\tau)}\big)
       \to \frac{1}{2k} \sum_{j=1}^k
       \Big(\big(z^{\textrm{stu}}_j - \bar z^{\textrm{stu}}\big)
       - \big(z^{\textrm{tea}}_j - \bar z^{\textrm{tea}}\big)\Big)^2.
       $$

    1. 用 :numref:`subsec_mdl-distillation` 中 logits `z_tea` $= (5, 2, -1)$ 与 `z_stu` $= (3, 3, 0)$，对 $\tau = 1, 2, 5, 10, 100$ 计算并比较 $\tau^2 D_{\textrm{KL}}(\mathbf{p}^{(\tau)} \| \mathbf{q}^{(\tau)})$ 与该极限。
    1. 低温时，哪些教师 logits 对损失几乎没有影响？:citet:`Hinton.Vinyals.Dean.2015` 论证这既可以是优点也可以是缺点。基于教师自身的交叉熵训练对这些 logits 的影响，为两边各给一个论证。
   :exlabel:`ex_mdl-information-theory-distillation-high-temperature`

1. [code] **量化熵对照微分熵。** 设 $X$ 具有密度 $p$，令 $X_\Delta$ 记录格子
   $[i\Delta, (i+1)\Delta)$ 中哪个包含 $X$。
    1. 证明当 $p$ 连续且 $p$、$p \log p$ Riemann 可积时，$\Delta \to 0$ 有 $H(X_\Delta) + \log \Delta \to h(X)$。可由积分中值定理写 $P(X_\Delta = i) = p(x_i)\Delta$，其中 $x_i$ 在格子内。
    1. 对 $[0, 1]$ 上的均匀密度、$\Delta = \tfrac18$，手工验证该极限。对不能整除 $1$ 的格子宽度，如 $\Delta = 0.3$，会发生什么？
    1. 对 $X \sim \mathcal{N}(0, 1)$、$\Delta = 0.5, 0.1, 0.01$ 数值计算 $H(X_\Delta) + \log \Delta$，用高斯分布函数计算格子概率，并与 $h = \tfrac12\log(2\pi e) \approx 1.4189$ 奈特比较。（在 $\Delta = 0.5$ 时你应得 $1.4292$。）
    1. 为什么 $H(X_\Delta)$ 自身在 $\Delta \to 0$ 时发散？一个回归目标被分割成宽度 $\Delta$ 的格子并用 softmax 分类器预测。它的损失至多逼近哪个量？要让它能与连续模型的负对数密度比较，必须先加上什么？
   :exlabel:`ex_mdl-information-theory-quantized-entropy`

1. **高斯 KL 散度。** 设 $P = \mathcal{N}(\mu_1, \sigma_1^2)$。
    1. 通过写出 $\mathbb{E}_{x\sim P}[\log p(x) - \log q(x)]$ 并利用
       $\mathbb{E}_{x \sim P}[x] = \mu_1$ 和
       $\mathbb{E}_{x\sim P}[(x-\mu_1)^2] = \sigma_1^2$，推导闭式 :eqref:`eq_mdl-gaussian_kl`。
    1. 设 $Q$ 的均值为 $\mu_1 + \delta$、标准差为 $\sigma_1 e^{\eta}$。把 $D_{\textrm{KL}}(P\|Q)$ 和
       $D_{\textrm{KL}}(Q\|P)$ 都展开到 $\delta$ 与 $\eta$ 的二阶。两个方向从哪一阶开始不同？
    1. 对 $P = \mathcal{N}(0, 1)$ 与 $Q = \mathcal{N}(0, 4)$ 计算二阶近似，并与两个方向的精确值 $0.318$ 与 $0.807$ 奈特比较。
   :exlabel:`ex_mdl-information-theory-gaussian-kl`

1. **高斯模型的超额损失。** 一个回归模型对某个密度为 $P$ 的目标报告高斯 $\mathcal{N}(m, s^2)$，该目标均值为 $\mu$、方差为 $\sigma^2$、微分熵有限。
    1. 证明 $\textrm{CE}(P, \mathcal{N}(m, s^2))$ 在 $m = \mu$、$s^2 = \sigma^2$ 处最小，并且这个最好的高斯模型超出下界 $h(P)$ 的量为
       $D_{\textrm{KL}}(P\|\varphi) = h(\varphi) - h(P)$，其中 $\varphi$ 是 $\mathcal{N}(\mu, \sigma^2)$ 的密度。
    1. 对 $[0, a]$ 上方差为 $a^2/12$ 的均匀密度，以及方差为 $2b^2$、微分熵为 $1 + \log(2b)$ 的 Laplace 密度 $\tfrac{1}{2b} e^{-|x|/b}$ 计算超额。（你应得约 $0.176$ 与 $0.072$ 奈特。）
    1. 两个答案都不依赖于尺度 $a$ 或 $b$。不通过计算、而是从 :numref:`subsec_mdl-differential-entropy` 关于单位变换的论述解释原因。
    1. 高斯在给定方差下熵最大，所以没有密度有更高的下界。那是否也有最大的超额？考虑集中在两点 $\mu \pm \sigma$ 附近的密度。你的答案对具有两个分得很开模态的目标的高斯模型说明了什么？
   :exlabel:`ex_mdl-information-theory-gaussian-excess`

[Discussions](https://d2l.discourse.group/t/1104)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §37.1]{.kicker}

熵、交叉熵与 KL 散度<br>**self-information · Shannon entropy · Gibbs' inequality · irreducible loss · label smoothing · distillation**
:::
:::

::: {.slide title="损失曲线上的数字究竟意味着什么？"}
[Motivation & Core Question]{.kicker}

::: {.cols .vc}
::: {.col}
- **未训练的 10 类基线（$\ln 10 \approx 2.30$ 奈特）：** 均匀猜测（$q_j = 1/10$）对每个样本承受 $2.30$ 奈特的惊讶。
- **干净与含噪下界（$0$ 对 $0.545$ 奈特）：** 干净的确定性标签下界为 $0$，而 $10\%$ 对称标签噪声造成不可约减的下界 $H(Y \mid X) = 0.545$ 奈特。
- **诊断平台：** $0.60$ 奈特处的平台在干净标签上很差，但在 $10\%$ 标签噪声下距 Bayes 最优仅差 $0.055$ 奈特。
:::

::: {.col .fig .big}
@fig:ch37-info-loss-curve-landmarks
:::
:::
:::

::: {.slide title="自信息量化事件的惊异度"}
[Self-Information]{.kicker}

观察概率为 $p(x)$ 的结果 $x$，我们能获得多少信息？

::: {.cols .vc}
::: {.col}
- **Shannon 的三条要求：**
  1. 确定性事件（$p = 1$）携带零惊讶：$I(1) = 0$。
  2. 越罕见的事件携带严格更多的惊讶：$I(p)$ 随 $p$ 递减。
  3. 独立事件的惊讶相加：$I(p_1 p_2) = I(p_1) + I(p_2)$。
- **唯一的数学解：** 在相差一个尺度因子（对数底）的意义下，满足这些公理的唯一函数就是**自信息**（或 *surprisal*）：
  $$I(x) = -\log p(x)$$
- **单位：** 底 $e$ 以**奈特**（nat）计信息；底 $2$ 以**比特**（bit）计信息（$1\text{ bit} = \ln 2 \approx 0.693\text{ nats}$）。
:::

::: {.col .fig}
@fig:mdl-it-self-info-curve
:::
:::
:::

::: {.slide title="跨越尺度的惊异度计算：52! 张牌"}
[Self-Information in Practice]{.kicker}

惊异度从单次掷硬币到庞大的组合空间按对数尺度增长，且不会数值溢出：

| 观察一副洗好的牌 | 概率 $p(x)$ | 惊异度（奈特，$-\ln p$） | 惊异度（比特，$-\log_2 p$） |
|:--|:---|---:|---:|
| "我看到了一张牌"（确定性事件） | $1$ | $0.00$ | $0.00$ |
| "我看到了一张红桃"（4 个花色之一） | $1/4$ | $\ln 4 \approx 1.39$ | $2.00$ |
| "它是黑桃 3"（52 张之一） | $1/52$ | $\ln 52 \approx 3.95$ | $5.70$ |
| 整副 52 张牌的完整顺序 | $1/52!$ | $\ln \Gamma(53) \approx 156.36$ | $225.58$ |

@information-theory-self-information
:::

::: {.slide title="Shannon 熵是期望的自信息"}
[Discrete Entropy]{.kicker}

::: {.cols .vc}
::: {.col}
对概率为 $p_i$ 的离散随机变量 $X \sim P$，**Shannon 熵**是期望的惊异度：

$$H(X) = H(P) = -\mathbb{E}_{x \sim P}[\log p(x)] = -\sum_i p_i \log p_i$$

- **零概率法则（$0\log 0 = 0$）：** 不可能的事件贡献零期望惊讶。
- **取值范围与不变性：** $0 \le H(P) \le \log k$（$0$ 当且仅当确定，$\log k$ 当且仅当均匀），只依赖于 $\mathbf{p}$ 而从不依赖结果的取值。
:::

::: {.col .fig}
@fig:ch37-info-shannon-entropy-axioms
:::
:::
:::

::: {.slide title="可操作含义：最优是/否提问"}
[Entropy & Binary Codes]{.kicker}

在有限集合上，以比特计的 $H_2(P)$ 数的是最优策略识别一个结果所需的平均是/否问题数：

- **二进信源：** 取四个符号 $\{a, b, c, d\}$ 上的 $P = (\tfrac12, \tfrac14, \tfrac18, \tfrac18)$，其惊异度为 $(1, 2, 3, 3)$ 比特。
- **自适应提问策略：** 先问 *"是 $a$ 吗？"*（$50\%$ 的情况一问定局），再问 *"是 $b$ 吗？"*，然后 *"是 $c$ 吗？"*（得到码字 `1`、`01`、`001`、`000`）：
  $$\mathbb{E}[\text{questions}] = \tfrac12 \cdot 1 + \tfrac14 \cdot 2 + \tfrac18 \cdot 3 + \tfrac18 \cdot 3 = 1.75\text{ bits} = H_2(P)$$

@information-theory-definition
:::

::: {.slide title="联合熵、条件熵与链式法则"}
[Pairs & Sequences]{.kicker}

::: {.cols .vc}
::: {.col}
因为 $\log p(x, y) = \log p(x) + \log p(y \mid x)$，取期望便把联合不确定性加性分解：

$$H(X, Y) = H(X) + H(Y \mid X)$$

- **自回归序列链式法则：** $H(X_1, \ldots, X_n) = \sum_{i=1}^n H(X_i \mid X_{<i})$。
- **二进信源检验：** 提问 *"是 $a$ 吗？"* 用去 $H_2(X) = 1.00$ 比特，剩下 $H_2(Y \mid X) = \tfrac12(0) + \tfrac12(1.5) = 0.75$ 比特，合计 $1.75$ 比特。
:::

::: {.col .fig}
@fig:ch37-info-entropy-chain-rule
:::
:::
:::

::: {.slide title="二元熵与均匀上界"}
[Maximum Discrete Entropy]{.kicker}

$k$ 个结果上的离散随机变量至多能有多不确定？

::: {.cols .vc}
::: {.col}
- **二元熵函数：** 对正面概率 $p \in [0, 1]$ 的 Bernoulli 硬币：
  $$H_b(p) = -p \log p - (1-p)\log(1-p)$$
- **严格凹性与峰值：** $H_b(p)$ 在确定性端点 $p \in \{0, 1\}$ 处为零，在公平硬币 $p = \tfrac12$ 处唯一取峰，$H_b(\tfrac12) = \ln 2 \approx 0.693$ 奈特（$1$ 比特）。
- **一般的 $k$ 结果上界：** $k$ 个结果上的任何分布满足 $H(P) \le \log k$，等号当且仅当 $P$ 均匀（$p_i = 1/k$）。
:::

::: {.col .fig}
@fig:mdl-it-bernoulli-entropy
:::
:::
:::

::: {.slide title="KL 散度度量平均额外惊异度"}
[Kullback–Leibler Divergence]{.kicker}

假设数据来自真实分布 $P$，但我们用模型 $Q$ 评估概率。**KL 散度**（或*相对熵*）在 $P$ 下平均我们的额外惊异度：

$$D_{\textrm{KL}}(P \| Q) = \mathbb{E}_{x \sim P}\!\left[\log \frac{p(x)}{q(x)}\right] = \mathbb{E}_{x \sim P}\big[(-\log q(x)) - (-\log p(x))\big]$$

- **以比特计的可操作含义：** $D_{\textrm{KL}}^{(2)}(P \| Q)$ 是为 $Q$ 设计提问策略、而结果实际服从 $P$ 时，每符号平均多付出的是/否问题数。
- **在运行样本上的演算：** 对 $P = (0.6, 0.3, 0.1)$ 与 $Q = (0.2, 0.5, 0.3)$：
  $$D_{\textrm{KL}}(P \| Q) = 0.6 \ln\frac{0.6}{0.2} + 0.3 \ln\frac{0.3}{0.5} + 0.1 \ln\frac{0.1}{0.3} = 0.659 - 0.153 - 0.110 = 0.396\text{ nats}$$
- **固有的不对称性：** 交换真值与模型的角色得 $D_{\textrm{KL}}(Q \| P) = 0.365\text{ nats} \neq D_{\textrm{KL}}(P \| Q)$。
:::

::: {.slide title="KL 的不对称性与零概率惩罚"}
[KL Divergence in Code]{.kicker}

若 $q'(x) = 0$ 而 $p(x) > 0$，则惊异度 $-\log q'(x)$ 无穷大，且 $D_{\textrm{KL}}(P \| Q') = +\infty$：

@information-theory-definition-2

::: {.d2l-note .warn}
**为什么 softmax 从不输出零：** 因为对一切有限 logits $z_j$ 都有 $e^{z_j} > 0$，softmax 分类器保证处处 $q_j > 0$，从而避免无穷大的 KL 损失。
:::
:::

::: {.slide title="Gibbs 不等式：没有模型能胜过真相"}
[Fundamental Theorem]{.kicker}

::: {.cols .vc}
::: {.col}
对任何分布 $P$ 与 $Q$，**Gibbs 不等式**断言 $D_{\textrm{KL}}(P \| Q) \ge 0$，等号当且仅当 $P = Q$：

$$D_{\textrm{KL}}(P \| Q) = -\mathbb{E}_{P}\!\left[\log\frac{q(x)}{p(x)}\right] \ge -\log Q(\textrm{supp}\,P) \ge 0$$

- **Jensen 步：** 严格凹的 $\log$ 给出 $-\mathbb{E}_P[\log(q/p)] \ge -\log\mathbb{E}_P[q/p] = -\log Q(\textrm{supp}\,P) \ge 0$。
- **等号证书：** 严格凹性强制在 $\textrm{supp}\,P$ 上 $q(x)/p(x) = 1$，故 $P = Q$。
:::

::: {.col .fig}
@fig:ch37-info-gibbs-jensen-proof
:::
:::
:::

::: {.slide title="Gibbs 不等式的两个直接推论"}
[Uniform Bound & Conditioning]{.kicker}

Gibbs 不等式各用一行敲定熵的两个基础性质：

- **1. 均匀分布使离散熵最大（$H(P) \le \log k$）：**
  把 $k$ 个结果上的任何分布 $P$ 与均匀分布 $U = (1/k, \ldots, 1/k)$ 比较：
  $$0 \le D_{\textrm{KL}}(P \| U) = \sum_{i=1}^k p_i \log\frac{p_i}{1/k} = \log k - H(P) \implies H(P) \le \log k$$
- **2. 条件化不会在平均上增大熵（$H(Y \mid X) \le H(Y)$）：**
  把联合分布 $p_{X,Y}$ 与边缘的独立乘积 $p_X p_Y$ 比较：
  $$H(Y) - H(Y \mid X) = \mathbb{E}_{p_{X,Y}}\!\left[\log\frac{p(x, y)}{p(x)p(y)}\right] = D_{\textrm{KL}}(p_{X,Y} \,\|\, p_X p_Y) \ge 0$$
  *（注意：单次实现 $X = x$ 仍可以有 $H(Y \mid X = x) > H(Y)$，例如一个罕见的指示 $X=1$ 揭示了本应确定的硬币其实是公平的。）*
:::

::: {.slide title="交叉熵分解为熵加 KL"}
[The Loss Decomposition]{.kicker}

从 $P$ 到 $Q$ 的**交叉熵**是 $Q$ 在来自 $P$ 的数据上的平均惊异度：

::: {.cols .vc}
::: {.col}
- **精确的加性拆分：** 在 $\textrm{CE}(P, Q) = -\mathbb{E}_P[\log q(x)]$ 中加上再减去 $\log p(x)$ 得：
  $$\textrm{CE}(P, Q) = H(P) + D_{\textrm{KL}}(P \| Q)$$
- **为什么 MLE 最小化 KL：** 因为数据熵 $H(P)$ 不依赖模型参数 $\boldsymbol{\theta}$，最小化 $\textrm{CE}(P, Q_{\boldsymbol{\theta}})$ 与最小化 $D_{\textrm{KL}}(P \| Q_{\boldsymbol{\theta}})$ 完全相同。
- **运行中的例子：** 在 $(P, Q)$ 上，$1.294 = 0.898 + 0.396$ 奈特；在二进信源对均匀 $U$ 上，$2.00 = 1.75 + 0.25$ 比特。
:::

::: {.col .fig}
@fig:mdl-it-code-length-bars
:::
:::
:::

::: {.slide title="One-Hot 分类与稳定的 Log-Softmax"}
[Supervised Classification Loss]{.kicker}

在 $k$ 类分类中，一般的交叉熵公式如何变成我们的训练损失？

- **单样本损失：** 对记录标签 $y \in \{1, \ldots, k\}$，经验目标是 one-hot 向量 $\mathbf{e}_y$，故 $\textrm{CE}(\mathbf{e}_y, \mathbf{q}) = -\sum_{j=1}^k \mathbf{1}(j = y)\log q_j = -\log q_y$。
- **数据集经验 NLL：** 对 $n$ 条训练样本 $\{(\mathbf{x}_i, y_i)\}_{i=1}^n$ 取平均得：
  $$\mathcal{L}_{\textrm{CE}} = -\frac{1}{n}\sum_{i=1}^n \log q_{i, y_i}$$
- **经 LogSumExp 的数值稳定性：** 先算 $q_j = e^{z_j}/\sum_\ell e^{z_\ell}$，遇到大的 logits 会溢出、遇到负的 logits 会下溢成 $\log 0 = -\infty$。框架直接在 log 空间内平移 $m = \max_\ell z_\ell$：
  $$\log q_y = (z_y - m) - \log \sum_{\ell=1}^k e^{z_\ell - m}$$
:::

::: {.slide title="不可约减的分类损失下界"}
[Population Loss Decomposition]{.kicker}

::: {.cols .vc}
::: {.col}
在新的测试样本 $(\mathbf{x}, y) \sim P$ 上，总体交叉熵分裂为条件标签熵加期望 KL：

$$\mathbb{E}_{(\mathbf{x}, y)}\big[-\log q(y \mid \mathbf{x})\big] = H(Y \mid X) + \mathbb{E}_{\mathbf{x}}\big[D_{\textrm{KL}}\big(p(\cdot \mid \mathbf{x}) \,\|\, q(\cdot \mid \mathbf{x})\big)\big]$$

- **唯一的全局最优：** 当且仅当 $q(\cdot \mid \mathbf{x}) = p(\cdot \mid \mathbf{x})$ 几乎处处成立时达到 $H(Y \mid X)$。
- **对称噪声下界（速率 $\rho$，$k$ 类）：** $H(Y \mid X) = H_b(\rho) + \rho\log(k - 1)$。
:::

::: {.col .fig}
@fig:ch37-info-irreducible-floor-split
:::
:::
:::

::: {.slide title="对称标签噪声与过度自信的代价"}
[Worked Example: 10% Label Noise]{.kicker}

取 $k = 10$ 类、$\rho = 0.1$ 的标签噪声，下界为 $H_b(0.1) + 0.1 \ln 9 = 0.325 + 0.220 = 0.545$ 奈特。在这个含噪测试分布上比较三个预测器：

@!mdl-information-theory-the-irreducible-loss

::: {.d2l-note .warn}
**为什么过度自信有害：** 在干净类上预测 $0.99$ 的分类器达到了最高可达的 $90\%$ 准确率，却承受 $0.689$ 奈特的损失，因为每个 $10\%$ 被翻转的标签都会带来 $-\ln(0.01/9) = 6.80$ 奈特的惊讶。
:::
:::

::: {.slide title="严格合当评分规则与校准"}
[Decision Theory & Calibration]{.kicker}

::: {.cols .vc}
::: {.col}
- **严格合当评分规则：** 一种惩罚 $S(\mathbf{q}, y)$，其期望分数 $\mathbb{E}_{y \sim \mathbf{p}}[S(\mathbf{q}, y)]$ 在报告 $\mathbf{q} = \mathbf{p}$ 时唯一最小（从而保证概率校准）。
- **对数评分（$-\log q_y$）：** 超出真值的部分为 $D_{\textrm{KL}}(\mathbf{p} \| \mathbf{q}) \ge 0$；当 $q_y \to 0$ 时发散，重重惩罚自信的错误。
- **Brier 评分（$\sum_j(q_j - \mathbf{1}_{j=y})^2$）：** 超出真值的部分为 $\|\mathbf{q} - \mathbf{p}\|_2^2 \ge 0$；即使 $q_y = 0$ 也以 $2$ 为界。
:::

::: {.col .fig .big}
@fig:ch37-info-proper-scoring-calibration
:::
:::
:::

::: {.slide title="标签平滑造出有限的最优间距"}
[Softened Targets]{.kicker}

在 one-hot 目标（$\mathbf{e}_y$）下，要达到 $q_y = 1$ 需要无穷的 logit 间距 $z_y - z_j \to \infty$，导致无界的权重增长与过度自信。**标签平滑**把 $\mathbf{e}_y$ 与均匀质量 $\epsilon \in (0, 1)$ 混合：

$$\mathbf{p}^\epsilon = (1 - \epsilon)\mathbf{e}_y + \frac{\epsilon}{k}\mathbf{1}$$

- **有限的最优 logit 间距：** 最小化 $\textrm{CE}(\mathbf{p}^\epsilon, \mathbf{q})$ 给出 $q_y = 1 - \epsilon + \epsilon/k$ 与 $q_j = \epsilon/k$（$j \neq y$），softmax 在有限间距处即可达到：
  $$z_y - z_j = \log\frac{1 - \epsilon + \epsilon/k}{\epsilon/k} = \log\!\left(1 + \frac{k(1 - \epsilon)}{\epsilon}\right)$$
- **具体数字（$k = 10, \epsilon = 0.1$）：** 最优 logit 间距为 $\ln 91 \approx 4.51$，最大预测概率封顶在 $0.91$，训练损失停在 $H(\mathbf{p}^\epsilon) = 0.500$ 奈特而非 $0$。
:::

::: {.slide title="One-Hot 与平滑目标下的 logit 漂移"}
[Gradient Dynamics]{.kicker}

在单样本上做梯度下降（$\nabla_{\mathbf{z}} \textrm{CE} = \mathbf{q} - \mathbf{p}^\epsilon$）时，one-hot 目标（$\epsilon = 0$）每步把 logit 间距 $g_t$ 拉宽约 $k e^{-g_t}$，造成对数漂移 $g_t \approx \ln(kt)$；而 $\epsilon = 0.1$ 把间距按住在 $\ln 91 = 4.51$：

@!information-theory-label-smoothing
:::

::: {.slide title="知识蒸馏与温度缩放"}
[Teacher-Student Distillation]{.kicker}

在**知识蒸馏**中，紧凑的学生网络 $\mathbf{z}^{\textrm{stu}}$ 通过以温度 $\tau > 0$ 软化两个分布，去匹配教师错误类概率中蕴含的暗知识：

$$p_j^{(\tau)} = \mathrm{softmax}(\mathbf{z}^{\textrm{tea}}/\tau)_j, \qquad q_j^{(\tau)} = \mathrm{softmax}(\mathbf{z}^{\textrm{stu}}/\tau)_j, \qquad \mathcal{L}_{\textrm{distill}} = \tau^2 D_{\textrm{KL}}\!\left(\mathbf{p}^{(\tau)} \,\|\, \mathbf{q}^{(\tau)}\right)$$

- **为什么要乘 $\tau^2$？** 未缩放的 $D_{\textrm{KL}}(\mathbf{p}^{(\tau)} \| \mathbf{q}^{(\tau)})$ 对学生 logit $z_j^{\textrm{stu}}$ 的梯度是 $\frac{1}{\tau}(q_j^{(\tau)} - p_j^{(\tau)})$。
- **高温 Taylor 展开（$\tau \gg 1$）：** 展开 $\mathrm{softmax}(\mathbf{z}/\tau)_j \approx \frac{1}{k}(1 + \frac{z_j - \bar{z}}{\tau})$ 可见概率差以 $1/\tau$ 收缩，故未缩放梯度以 $1/\tau^2$ 衰减：
  $$\frac{\partial}{\partial z_j^{\textrm{stu}}} D_{\textrm{KL}}\!\left(\mathbf{p}^{(\tau)} \,\|\, \mathbf{q}^{(\tau)}\right) \approx \frac{1}{k\tau^2}\Big(\big(z_j^{\textrm{stu}} - \bar{z}^{\textrm{stu}}\big) - \big(z_j^{\textrm{tea}} - \bar{z}^{\textrm{tea}}\big)\Big)$$
:::

::: {.slide title="在代码中验证 τ² 的梯度缩放"}
[Distillation Numerics]{.kicker}

没有 $\tau^2$ 因子时，把 $\tau$ 从 $1$ 提到 $20$ 使蒸馏梯度范数缩小 $300\times$（从 $0.64$ 到 $0.0021$）；乘以 $\tau^2$ 则使梯度量级稳定在零均值 logit 匹配极限附近：

@!information-theory-distillation
:::

::: {.slide title="微分熵随坐标单位移动"}
[Continuous Random Variables]{.kicker}

对具有密度 $p(x)$ 的连续随机变量 $X$，**微分熵**是 $h(X) = -\int p(x)\log p(x)\,dx$。与离散熵 $H(X)$ 不同，微分熵既非非负也非尺度不变：

- **负值与单位敏感性：** 对 $X \sim \mathrm{Unif}[0, a]$，$p(x) = 1/a$ 给出 $h(X) = \log a$。在 $a = \tfrac12\text{ m}$ 时，$h(X) = -\ln 2 \approx -0.693$ 奈特；用厘米记录同一段长度（$a = 50\text{ cm}$）则加上 $\ln 100 \approx 4.61$ 奈特。
- **变量替换法则：** 在任何光滑双射 $\mathbf{y} = g(\mathbf{x})$ 下，雅可比平移 $h$：
  $$h(g(\mathbf{X})) = h(\mathbf{X}) + \mathbb{E}\big[\log |\det Dg(\mathbf{X})|\big]$$
- **量化极限与 KL 不变性：** 把 $X$ 分割成宽度 $\Delta$ 的格子，当 $\Delta \to 0$ 时 $H(X_\Delta) + \log \Delta \to h(X)$。在 $D_{\textrm{KL}}(P \| Q) = \int p(x)\log\frac{p(x)}{q(x)}\,dx$ 中，雅可比因子在比值 $p/q$ 内相消，所以 **KL 散度对坐标缩放完全不变**。
:::

::: {.slide title="一元高斯之间的 KL 散度"}
[Closed Form & Tail Asymmetry]{.kicker}

比较两个高斯分布 $P = \mathcal{N}(\mu_1, \sigma_1^2)$ 与 $Q = \mathcal{N}(\mu_2, \sigma_2^2)$ 得到精确的闭式：

::: {.cols .vc}
::: {.col}
- **精确的高斯 KL 公式：**
  $$D_{\textrm{KL}}(P \| Q) = \log\frac{\sigma_2}{\sigma_1} + \frac{\sigma_1^2 + (\mu_1 - \mu_2)^2}{2\sigma_2^2} - \frac{1}{2}$$
- **宽模型对窄数据：** $D_{\textrm{KL}}(\mathcal{N}(0, 1) \| \mathcal{N}(0, 4)) = \ln 2 + \tfrac18 - \tfrac12 \approx 0.318$ 奈特。
- **窄模型对宽数据：** $D_{\textrm{KL}}(\mathcal{N}(0, 4) \| \mathcal{N}(0, 1)) = -\ln 2 + 2 - \tfrac12 \approx 0.807$ 奈特（因 $|x| > 1.36$ 处沉重的尾部惊异而大 $2.5\times$）。
:::

::: {.col .fig}
![](../img/mdl-it-kl-integrand.svg){width=100%}
:::
:::
:::

::: {.slide title="Monte Carlo KL 估计与最大熵"}
[Sampling Variance & Gaussian Optimality]{.kicker}

用 $n = 2 \times 10^5$ 个样本估计 $D_{\textrm{KL}}(P \| Q)$ 时，从宽高斯抽样噪声大 $4\times$（等精度需多 $16\times$ 的样本），因为散度集中在稀疏的尾部：

@!information-theory-example-2

::: {.d2l-note .rule}
**高斯最大熵定理：** 因为高斯的惊异度 $-\log \varphi(x) = \tfrac12\log(2\pi\sigma^2) + \frac{(x-\mu)^2}{2\sigma^2}$ 是二次函数，对*每一个*均值为 $\mu$、方差为 $\sigma^2$ 的密度 $P$ 都有 $\textrm{CE}(P, \varphi) = \tfrac12\log(2\pi e\sigma^2) = h(\varphi)$。于是 $h(P) = h(\varphi) - D_{\textrm{KL}}(P \| \varphi) \le \tfrac12\log(2\pi e\sigma^2)$，等号当且仅当 $P = \mathcal{N}(\mu, \sigma^2)$。
:::
:::

::: {.slide title="概念检验：熵、噪声下界与单位"}
[Check Your Understanding]{.kicker}

完成以下三个诊断性计算：

1. **未训练基线：** 刚初始化的均匀分类器在 $3$ 类上报告的交叉熵损失是多少奈特？在 $10$ 类上呢（比特）？
2. **可疑的验证损失：** 在每个划分都有 $20\%$ 对称标签噪声的 10 类数据集上，不可约减的总体损失下界是多少？如果同事报告验证损失为 $0.40$ 奈特，你必须得出什么结论？
3. **连续目标的重新缩放：** 成年身高近似高斯，标准差 $\sigma = 0.07\text{ m}$。把身高换算成厘米后，微分熵 $h(X)$ 与 $D_{\textrm{KL}}(P \| Q)$ 各发生什么变化？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **未训练基线：** $3$ 类时 $\ln 3 \approx 1.10\text{ nats}$；$10$ 类时 $\log_2 10 = \frac{\ln 10}{\ln 2} \approx 3.32\text{ bits}$（$2.30\text{ nats}$）。
2. **噪声下界：** $H_b(0.2) + 0.2\ln 9 = 0.500 + 0.439 = 0.940\text{ nats}$（最高准确率 $80\%$）。验证损失 $0.40 < 0.940$ 不可能来自更好的模型——它意味着数据泄漏或被清洗过的验证标签。
3. **单位：** 用来量时，$h = \tfrac12\ln(2\pi e) + \ln 0.07 = 1.42 - 2.66 = -1.24\text{ nats}$。换算成厘米使 $\sigma$ 乘以 $100$，加上 $\ln 100 = 4.61\text{ nats}$ 得 $+3.36\text{ nats}$，而 $D_{\textrm{KL}}(P \| Q)$ 完全不变。
:::
:::

::: {.slide title="总结：信息论诸量"}
[Key Takeaways]{.kicker}

| 量 | 数学定义 | 取值范围与不变性 | 深度学习中的角色 |
|:--|:---|:---|:---|
| **自信息** | $I(x) = -\log p(x)$ | $[0, \infty]$；独立事件上可加 | 单样本负对数似然损失 |
| **离散熵** | $H(P) = -\sum_{i=1}^k p_i \log p_i$ | $[0, \log k]$；在均匀 $U$ 处取峰 | 不可约减的损失下界 $H(Y \mid X)$；期望问题数 |
| **微分熵** | $h(P) = -\int p(x)\log p(x)\,dx$ | $(-\infty, \infty)$；平移 $\mathbb{E}[\log|\det Dg|]$ | 固定方差下高斯最大熵 $\tfrac12\log(2\pi e\sigma^2)$ |
| **KL 散度** | $D_{\textrm{KL}}(P \| Q) = \mathbb{E}_P[\log(p/q)]$ | $[0, \infty]$；$0 \iff P = Q$；尺度不变 | 额外惊异度；模型失配的惩罚 |
| **交叉熵** | $\textrm{CE}(P, Q) = H(P) + D_{\textrm{KL}}(P \| Q)$ | $[H(P), \infty]$；严格合当的对数评分 | 分类器与大语言模型的标准训练目标 |
| **标签平滑** | $\mathbf{p}^\epsilon = (1-\epsilon)\mathbf{e}_y + (\epsilon/k)\mathbf{1}$ | 最优 logit 间距 $\log(1 + k(1-\epsilon)/\epsilon)$ | 防止无界的 logit 漂移与过度自信 |
| **蒸馏损失** | $\tau^2 D_{\textrm{KL}}(\mathbf{p}^{(\tau)} \| \mathbf{q}^{(\tau)})$ | 所有 $\tau > 0$ 上梯度量级 $\mathcal{O}(1)$ | 从教师传递错误类的暗知识 |
:::
