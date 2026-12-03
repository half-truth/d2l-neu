# 互信息
:label:`sec_mdl-mutual-information`

前面几节比较的是同一变量上的两个分布，例如数据分布与模型分布。深度学习中的许多问题
关心的却是一对变量：一幅图像及其说明文字、同一张照片的两个裁剪、或一个句子及其翻译。
一个变量能告诉我们多少关于另一个变量的信息？

度量依赖关系的标准工具——相关系数——只能检测线性关系。设
$X\sim\mathcal N(0,1)$，并令 $Y=X^2+0.3\,\epsilon$，其中
$\epsilon\sim\mathcal N(0,1)$ 是独立噪声。因为 $X^3$ 关于零对称，
$\textrm{Cov}(X,Y)=\mathbb{E}[X^3]=0$，所以 $X$ 与 $Y$ 之间的相关性为零。然而 $X$
几乎决定了 $Y$：一旦知道 $X$，$Y$ 只在标准差为 $0.3$ 的噪声范围内变化，而 $Y$ 自身
大致分布在 $0$ 到 $9$ 之间。本节要定义的量可以轻松捕捉这种依赖关系——事实上，它赋予
这一对变量比相关系数为 $0.9$ 的二元高斯分布更多的共享信息。

我们想要的是这样一种度量：当且仅当两个变量独立时它等于零，随依赖关系增强而增大，
并且当任一变量用不同坐标重新表达时保持不变。构造它所需的精确工具我们已经有了：来自
:numref:`sec_mdl-information_theory` 的 KL 散度 $D_{\textrm{KL}}(P\|Q)$，由 Gibbs
不等式，它总是非负的，且仅在 $P=Q$ 时为零。取 $P$ 为这一对变量的真实联合分布，$Q$
为若其各分量相互独立时这对变量应服从的乘积分布，就得到*互信息* $I(X;Y)$。

定义互信息并不难；它真正的价值在于由它推导出的种种结论。我们将建立三个基本结果。
第一，对变量做处理不可能增加它与其他任何东西之间的互信息，因此神经网络的任何一层
所携带的关于输入的信息都不会比它下面的一层更多。第二，分类器要想达到给定的错误率，
其输入必须携带关于标签的最低限度的信息。第三，任何概率模型的测试损失都直接给出该
信息量的一个下界。随后我们转向 Shannon 的两个基础问题（一条噪声信道能承载多少信息，
以及有损压缩器最少必须保留多少信息）和由压缩衍生出的第三个问题：学习到的表示应当
保留什么？本节通篇假设底层分布已知；仅凭样本估计互信息是一个更难的问题，我们将
在 :numref:`sec_mdl-mi-estimation` 中讨论。

与之前一样，我们在 nats 下工作，其中 $1$ bit $=\ln 2\approx0.693$ nats。所有对数
均为自然对数；在一般公式中我们写 $\log$，在计算数值时写 $\ln$。二元熵记为
$H_b(p)=-p\log p-(1-p)\log(1-p)$。

```{.python .input #mutual-information-imports}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #mutual-information-imports}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #mutual-information-imports}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #mutual-information-imports}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 依赖关系的度量
:label:`sec_mdl-mi-recap`

为了让每个定义都具体可感，我们先在一个 $2 \times 2$ 概率表上逐一考察它们；这个表
将作为贯穿全节的运行示例反复出现。

### 联合熵与条件熵

设 $X$ 是一个公平比特，$Y$ 是 $X$ 的一份以概率 $\delta=0.1$ 被翻转的副本。我们可以
把 $X$ 读作通过一条噪声线路发送的比特、$Y$ 读作接收到的比特，也可以把 $Y$ 读作二元
标签、$X$ 读作在 $90\%$ 的情况下与之一致的噪声特征。由于该表是对称的，下面的一切都
不依赖于我们选择哪种解读。令行对应 $x\in\{0,1\}$、列对应 $y\in\{0,1\}$，联合分布为

$$
p_{X,Y}=\begin{pmatrix}0.45&0.05\\0.05&0.45\end{pmatrix},
$$

对行和列求和得到边缘分布 $p_X=p_Y=(\tfrac12,\tfrac12)$。我们把这一对变量称为
*翻转比特*。通篇中，下标标明分布所涉及的变量；当自变量已经足以说明分布时，我们省略
它们，例如条件分布 $p(y\mid x)$。

除了各自的熵 $H(X)$ 和 $H(Y)$ 之外，一对随机变量还有两个自然的熵，二者都已在
:numref:`subsec_mdl-joint-conditional-entropy` 中引入。*联合熵*是把这一对变量看作
单个随机变量时的熵——这里是具有四种结果的随机变量：

$$H(X, Y) = -\mathbb{E}_{(x, y) \sim P_{X,Y}} [\log p_{X, Y}(x, y)].$$
:eqlabel:`eq_mdl-joint_ent_def`

对我们的表，$H(X,Y)=-2(0.45\ln0.45)-2(0.05\ln0.05)=1.018$ nats。它大于单个公平
比特的 $0.693$ nats，但小于两个独立公平比特的 $1.386$ nats。

*条件熵*度量的是在已知 $X$ 之后 $Y$ 中残留的意外程度。它是各条件行
$p(y\mid x)=p_{X,Y}(x,y)/p_X(x)$ 的平均熵：

$$H(Y \mid X) = - \mathbb{E}_{(x, y) \sim P_{X,Y}} [\log p(y \mid x)] = \sum_x p_X(x)\, H(Y \mid X = x).$$
:eqlabel:`eq_mdl-cond_ent_def`

对于翻转比特，两行分别是 $(0.9,0.1)$ 和 $(0.1,0.9)$，每行的熵都是
$H_b(0.1)=0.325$ nats，因此 $H(Y\mid X)=0.325$ nats。即使观测了 $X$，$Y$ 仍保留其
原有 $0.693$ nats 意外程度中的 $0.325$。

注意这三个数满足 $1.018=0.693+0.325$。这正是来自
:numref:`subsec_mdl-joint-conditional-entropy` 的链式法则
$H(X,Y)=H(X)+H(Y\mid X)$：这一对变量的意外程度等于 $X$ 的意外程度加上已知 $X$ 之后
$Y$ 的额外意外程度。

### 互信息

条件熵捕捉的是 $Y$ 的意外程度中 $X$ 无法解释的部分。我们现在想要的是两个变量共享的
那部分。若 $X$ 与 $Y$ 相互独立，它们的联合分布将是各自边缘分布的乘积
$P_X \otimes P_Y$，在每个单元格放入 $p_X(x)\,p_Y(y)$。*互信息*就是从实际联合分布
到该独立乘积的 KL 散度：

$$I(X; Y) = D_{\textrm{KL}}\big(P_{X,Y} \,\|\, P_X \otimes P_Y\big) = \mathbb{E}_{(x, y) \sim P_{X,Y}} \left[ \log\frac{p_{X, Y}(x, y)}{p_X(x)\, p_Y(y)} \right].$$
:eqlabel:`eq_mdl-mut_ent_def`

对翻转比特，边缘分布的乘积在每个单元格放入 $0.25$。联合概率与独立乘积之比在对角线
上（$X$ 与 $Y$ 一致处）为 $0.45/0.25=1.8$，在对角线外（不一致处）为
$0.05/0.25=0.2$。在联合分布下对对数比取平均，得到

$$
I(X;Y)=0.9\ln1.8+0.1\ln0.2=0.529-0.161=0.368\textrm{ nats}.
$$

一致情况出现的频率是独立性预测的 $1.8$ 倍，不一致情况只有五分之一；互信息不过是
这个倍数的对数的期望。由于 KL 散度还度量因使用错误模型而产生的额外编码长度
（:numref:`sec_mdl-coding-compression`），$I(X;Y)$ 就是把 $X$ 与 $Y$ 视为独立的
编码在每一对变量上浪费的 nats 数。我们将在 :numref:`sec_diffusion-discrete` 中
恰好遇到这一惩罚，届时一个网络要独立地预测两个被遮蔽的词元。

我们还可以每次读一行表来理解 :eqref:`eq_mdl-mut_ent_def`。把分子和分母同除以
$p_X(x)$，比值变为 $p(y\mid x)/p_Y(y)$，从而把对数对的期望改写为对 $x$ 取平均的
KL 散度，即 $Y$ 的条件分布与其边缘分布之间的 KL 散度：

$$I(X;Y)=\mathbb{E}_{x\sim P_X}\Big[D_{\textrm{KL}}\big(p(y\mid x)\,\|\,p_Y(y)\big)\Big].$$
:eqlabel:`eq_mdl-mi-conditional-form`

在这种形式下，互信息度量的是平均而言观测 $x$ 把 $Y$ 的分布从其边缘分布推移了多远。
对翻转比特，每个条件行 $(0.9,0.1)$ 或 $(0.1,0.9)$ 距边缘分布 $(0.5,0.5)$ 均为
$0.9\ln1.8+0.1\ln0.2=0.368$ nats。当两个变量扮演不同角色时——例如一个输入与一个
噪声编码器的输出——这种不对称的视角尤为自然，我们在
:numref:`sec_mdl-information-bottleneck` 中还会回到它。

**命题（互信息的性质）。** *对任意一对 $(X,Y)$，$I(X;Y)=I(Y;X)\ge0$，当且仅当 $X$
与 $Y$ 相互独立时取等号。当所涉及的熵有限时，*

$$
I(X;Y)=H(X)+H(Y)-H(X,Y)=H(X)-H(X\mid Y)=H(Y)-H(Y\mid X).
$$

**证明。** 交换 $X$ 与 $Y$ 不改变 :eqref:`eq_mdl-mut_ent_def` 中的比值，这就证明了
对称性。非负性与取等条件可直接由 Gibbs 不等式应用于 $P_{X,Y}$ 与
$P_X \otimes P_Y$ 得到：KL 散度非负，且当且仅当
$p_{X,Y}(x,y) = p_X(x)\,p_Y(y)$ 处处成立时为零，而后者正是独立性的定义。为得到熵
恒等式，把比值的对数拆成三项并取期望：

$$
I(X; Y) = \mathbb{E}\left[\log p_{X,Y}(x,y)\right] - \mathbb{E}\left[\log p_X(x)\right] - \mathbb{E}\left[\log p_Y(y)\right] = -H(X,Y) + H(X) + H(Y).
$$

代入两种次序下的链式法则
$H(X,Y) = H(Y) + H(X \mid Y)=H(X)+H(Y\mid X)$，即得其余两种形式。
$\blacksquare$

因此 $X$ 关于 $Y$ 所说的，恰好与 $Y$ 关于 $X$ 所说的一样多。最后一个恒等式把互信息
解释为不确定性的削减：观测 $X$ 把 $Y$ 的意外程度从 $H(Y)$ 降到 $H(Y\mid X)$——对
翻转比特而言，从 $0.693$ 降到 $0.325$ nats。非负性还蕴含次可加性上界
$H(X,Y)\le H(X)+H(Y)$，且仅在独立时取等号：一对变量所携带的意外程度从不超过其
各分量单独的意外程度之和。:numref:`fig_mdl-mi-overlap` 直观地展示了这些关系；命题
中的每个恒等式都只是读取重叠区域面积的不同方式。

![互信息 $I(X;Y)$ 是熵 $H(X)$ 与 $H(Y)$ 的重叠部分：两个月牙形分别是条件熵 $H(X\mid Y)$ 与 $H(Y\mid X)$，并集是联合熵 $H(X,Y)$，而 $I(X;Y)$ 的三种等价表达式都可以通过读取相应区域的面积得到。](../img/mdl-it-mi-overlap.svg)
:label:`fig_mdl-mi-overlap`

下面的 `mutual_information` 函数为任意离散联合表实现了散度形式，全节都会复用它。
该单元还通过对各行的熵取平均，验证了恒等式 $I(X;Y) = H(Y) - H(Y\mid X)$。

```{.python .input #mutual-information-joint-conditional}
p_xy = np.array([[0.45, 0.05],    # rows x, columns y: a fair bit X and
                 [0.05, 0.45]])   # its copy Y, flipped with probability 0.1

def entropy(p):
    """Entropy of a p.m.f. of any shape, in nats (0 log 0 = 0)."""
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())

def mutual_information(p_xy):
    """I(X;Y) of a discrete joint p.m.f. (rows x, columns y), in nats."""
    p_x = p_xy.sum(axis=1, keepdims=True)
    p_y = p_xy.sum(axis=0, keepdims=True)
    m = p_xy > 0                                  # 0 log 0 = 0
    return float((p_xy[m] * np.log(p_xy[m] / (p_x * p_y)[m])).sum())

p_x, p_y = p_xy.sum(axis=1), p_xy.sum(axis=0)     # marginals from the joint
H_rows = sum(p_x[i] * entropy(p_xy[i] / p_x[i]) for i in range(2))   # H(Y|X)
I = mutual_information(p_xy)
print(f'I(X;Y) = {I:.4f} nats (KL form) = {entropy(p_y) - H_rows:.4f} '
      f'(H(Y) - H(Y|X)) = {I / np.log(2):.3f} bits')
```

两个表达式都返回 $0.3681$ nats，即 $0.531$ bits：一个十次中翻转一次的副本，关于
原比特仍恰好传递半比特多一点的信息。

### 高斯对
:label:`subsec_mdl-mi-gaussian`

到目前为止我们处理的是离散表，而深度学习中的大多数变量（激活、梯度和嵌入）是连续
的。有一个连续情形可以完全手工算出：二元高斯分布。它将作为我们的第二个运行示例，
并为本节后面的率–失真曲线和信息瓶颈奠定基础。对连续密度而言，离散熵被
:numref:`subsec_mdl-differential-entropy` 中的微分熵 $h$ 取代，后者可以为负，且依赖
于度量单位。互信息的 KL 定义则不受这两个缺点的困扰。由于链式法则的代数推导从未依赖
离散性，只要这些量有限，就有
$I(X;Y)=h(X)+h(Y)-h(X,Y)=h(Y)-h(Y\mid X)$，其中 $h(Y\mid X)$ 表示条件密度
$p(y\mid x)$ 的微分熵在 $x$ 上的平均。

**命题（高斯互信息）。** *若 $(X, Y)$ 是方差为 $\sigma_X^2,\sigma_Y^2>0$、相关系数
为 $\rho$（$\rho^2<1$）的二元高斯分布，则*

$$I(X; Y) = -\tfrac{1}{2} \log\left(1 - \rho^2\right).$$
:eqlabel:`eq_mdl-gaussian_mi`

**证明。** 我们使用 $I(X;Y)=h(Y)-h(Y\mid X)$。方差为 $\sigma^2$ 的高斯变量的微分熵
为 $\tfrac12\log(2\pi e\sigma^2)$（:numref:`subsec_mdl-gaussian-max-entropy`），故
$h(Y)=\tfrac12\log(2\pi e\sigma_Y^2)$。在 $X=x$ 条件下，$Y$ 仍是高斯变量，方差为
$\sigma_Y^2(1-\rho^2)$，与 $x$ 无关。这是从 $X$ 对 $Y$ 的最佳线性预测中减去后所得
残差的方差，而对二元高斯分布而言该残差与 $X$ 独立
（:numref:`subsec_mdl-mvn-conditioning`）。于是
$h(Y\mid X)=\tfrac12\log\big(2\pi e\sigma_Y^2(1-\rho^2)\big)$，相减即得
$-\tfrac12\log(1-\rho^2)$。$\blacksquare$

结果只依赖于 $1-\rho^2$，即 $Y$ 的方差中未被 $X$ 解释的部分。注意 $Y$ 的单位已经
消去——这是 :numref:`sec_mdl-mi-nonlinear-correlation` 中将证明的坐标不变性的第一次
亮相。

当 $\rho = 0$ 时，两变量独立，$I(X;Y) = 0$。当 $\rho \to \pm 1$ 时，联合密度坍缩到
一条直线上，$I(X;Y) \to \infty$。在两个极端之间，$\rho = 0.5$ 给出 $0.144$ nats，
$\rho = 0.9$ 给出 $0.830$ nats，$\rho = 0.99$ 给出 $1.959$ nats。边缘为标准正态、
$\rho=0.9$ 的二元高斯分布将贯穿本节反复出现；我们称之为*$\rho=0.9$ 的高斯对*。

正如极限 $\rho \to \pm 1$ 所示，互信息确实可以为无穷大。这一现象后面还会出现两次——
一次针对神经网络中的确定性层，一次针对信息瓶颈的编码器。若对连续随机变量 $X$ 有
$Y=X$，知道 $X$ 就把 $Y$ 确定到无穷多位小数；只要 $Y$ 是 $X$ 的、不以正概率取任何
单一值的确定函数，情况亦然。相比之下，当 $Y$ 是熵有限的离散变量时，无穷互信息是不
可能的：此时无论 $X$ 如何，$I(X;Y)=H(Y)-H(Y\mid X)\le H(Y)$，其中 $H(Y\mid X)$ 是
$p(\cdot\mid x)$ 的熵在 $x$ 上的平均。例如对一个标准正态的 $X$，$X$ 的符号恰好携带
$\ln 2$ nats。同样的上限把 :numref:`sec_basic_gan` 中的 Jensen–Shannon 散度限制在
$\ln 2$：正如那里所示，它等于样本与标识其来源的二元标签之间的互信息。

### 逐点互信息
:label:`subsec_mdl-pmi`

互信息对所有结果对取平均，这掩盖了是哪些具体的结果对在驱动依赖关系。通常我们关心的
正是单个结果对：看到单词 *new* 会让下一个词 *york* 远比随机情况下更可能出现吗？
:eqref:`eq_mdl-mut_ent_def` 中的被加项直接回答了这个问题。它就是*逐点互信息*，

$$\textrm{pmi}(x, y) = \log\frac{p_{X, Y}(x, y)}{p_X(x)\, p_Y(y)},$$
:eqlabel:`eq_mdl-pmi_def`

它比较的是特定对 $(x, y)$ 实际出现的频率与 $X$、$Y$ 相互独立时应出现的频率。正的
pmi 表示两个结果相互吸引（它们的共现比随机预测的更频繁），负的 pmi 表示相互排斥，
而 $I(X;Y) = \mathbb{E}_{(x,y) \sim P_{X,Y}}[\textrm{pmi}(x,y)]$ 是平均吸引力。对
翻转比特，pmi 在两个一致单元格上为 $\ln1.8=+0.588$，在两个不一致单元格上为
$\ln0.2=-1.609$——正是我们前面取平均的那几个对数。

逐点互信息是自然语言处理中的经典工具 :cite:`Church.Hanks.1990`，它把真正搭配在一起的
词对（*collocation*，搭配）与仅仅因为各自常见而共现的词区分开来。假设我们在一个小
语料库中统计相邻词对（二元组），并记录 *new*、*machine*、*the* 后面接 *york*、
*learning*、*day* 的频次：

| 计数 | york | learning | day |
| :-- | --: | --: | --: |
| **new** | 38 | 3 | 9 |
| **machine** | 1 | 46 | 3 |
| **the** | 11 | 21 | 168 |

原始计数在这里是有误导性的。"the day" 是迄今最常见的词对（$168$ 次对 "new york" 的
$38$ 次），原因仅仅是 *the* 与 *day* 都属高频词。下面的代码把每个联合频率除以两个
边缘词频的乘积，打印四个词对的 pmi，并报告整张表的互信息。

```{.python .input #mutual-information-pmi-corpus}
counts = np.array([[38., 3., 9.],      # new york / new learning / new day
                   [1., 46., 3.],      # machine ...
                   [11., 21., 168.]])  # the ...
first, second = ['new', 'machine', 'the'], ['york', 'learning', 'day']

p = counts / counts.sum()
pmi = np.log(p / (p.sum(axis=1, keepdims=True) * p.sum(axis=0, keepdims=True)))
for (i, j) in [(0, 0), (1, 1), (2, 2), (2, 0)]:
    print(f'pmi({first[i]}, {second[j]}) = {pmi[i, j]:6.3f} nats '
          f'(count {counts[i, j]:.0f})')
print(f'I(first; second) = {float((p * pmi).sum()):.4f} nats')
```

一旦对边缘频率做了校正，真正的搭配便脱颖而出："new york" 得 $1.52$ nats，
"machine learning" 得 $1.37$，而高频词对 "the day" 只达到 $0.34$。与此同时，
"the york" 为负，$-1.11$ nats，其出现频率比独立性预测低约三倍。这张表的互信息
$0.41$ nats 概括了第一个词平均而言对第二个词的约束有多强。同样的边缘校正在学习到的
词嵌入中重现（[:numref:`sec_word2vec`]{.content-hidden when-profile="staging"}[:numref:`sec_lm_word_embeddings`]{.content-visible when-profile="staging"}）：通过训练一个
skip-gram 模型来区分观测到的相邻词对与 $K$ 个随机词对，我们隐式地对平移后的逐点互
信息矩阵 $\textrm{pmi}(x,y)-\log K$ 做了因子分解 :cite:`Levy.Goldberg.2014`，这正是
:numref:`sec_mdl-mi-estimation` 的习题
:exref:`ex_mdl-mutual-information-negative-sampling-pmi` 所推导的。

### 互信息与相关性
:label:`sec_mdl-mi-nonlinear-correlation`

:numref:`sec_mdl-joint-distributions` 的相关系数
$\rho(X,Y)=\textrm{Cov}(X,Y)/(\sigma_X\sigma_Y)$ 只能检测线性依赖：$\rho(X,Y)=0$
并不意味着独立。相比之下，互信息当且仅当两变量独立时才为零。回到开头的例子可以把
这一差别变得具体。

设 $X \sim \mathcal{N}(0, 1)$，$Y = X^2 + 0.3\,\epsilon$，其中
$\epsilon \sim \mathcal{N}(0,1)$ 独立，这一对变量的相关性 $\rho=0$。写出
$I(X;Y)=h(Y)-h(Y\mid X)$ 使我们可以用一维积分求出互信息。在 $X=x$ 条件下，$Y$ 中
剩下的随机性只有加性噪声，而把分布平移已知常数 $x^2$ 不改变微分熵，故
$h(Y\mid X)=h(0.3\,\epsilon)=\tfrac12\ln(2\pi e\cdot0.09)=0.215$ nats。在数值计算
$h(Y)$ 之前，我们可以先解析地给出上界：$Y$ 的方差为
$\textrm{Var}(X^2)+0.09=2.09$，而在所有给定方差的密度中，高斯分布使微分熵最大
（:numref:`subsec_mdl-gaussian-max-entropy`），于是
$h(Y)\le\tfrac12\ln(2\pi e\cdot2.09)=1.79$ nats，从而
$I(X;Y)\le1.79-0.215=1.57$ nats。由于 $Y$ 的边缘密度是关于 $x$ 的连续混合，
$p_Y(y)=\int\mathcal N(x;0,1)\,\mathcal N(y;x^2,0.09)\,dx$，没有闭式解，我们数值
积分求出 $h(Y)$。

```{.python .input #mdl-mutual-information-mutual-information-as-nonlinear-correlation-1}
normal = lambda t, var: np.exp(-t**2 / (2 * var)) / np.sqrt(2 * np.pi * var)
xs = np.linspace(-6, 6, 6001)              # quadrature grid for X
ys = np.linspace(-2.5, 30, 6501)           # grid for Y = X^2 + 0.3 eps
dx, dy = xs[1] - xs[0], ys[1] - ys[0]
p_Y = np.concatenate([                     # p_Y(y) = int N(x;0,1) N(y;x^2,0.09) dx
    (normal(xs, 1) * normal(c[:, None] - xs**2, 0.09)).sum(axis=1) * dx
    for c in np.array_split(ys, 13)])      # 13 chunks keep memory small
h_Y = float(-(p_Y[p_Y > 0] * np.log(p_Y[p_Y > 0])).sum() * dy)
h_noise = 0.5 * np.log(2 * np.pi * np.e * 0.09)   # h(Y|X) = h(0.3 eps)
print(f'h(Y) = {h_Y:.3f}, h(Y|X) = {h_noise:.3f}, '
      f'I(X;Y) = h(Y) - h(Y|X) = {h_Y - h_noise:.3f} nats')
```

这一对变量共享 $1.141$ nats。这远低于我们 $1.57$ nats 的高斯上界，因为 $Y$ 的密度
——集中在零附近并带有长长的右尾——与高斯相差甚远。与此同时，它又超过了
$\rho=0.9$ 的高斯对的 $0.830$ nats，尽管其线性相关性为零。
:numref:`fig_mdl-mi-corr-vs-mi` 将三种情形并排比较。

![按相关性与按互信息比较的三对变量。(a) 相关系数为 $0.9$ 的高斯对。(b) $Y=X^2+0.3\epsilon$，由对称性其相关性为零，尽管 $X$ 几乎决定了 $Y$；注意 (b) 的纵轴刻度不同。(c) 独立的一对。相关性无法区分 (b) 与 (c)，而互信息把 (b) 排在 (a) 之上。](../img/mdl-it-mi-corr-vs-mi.svg)
:label:`fig_mdl-mi-corr-vs-mi`

相关性与互信息在第二个根本方面也不同：它们在坐标变换下的行为。把温度从摄氏改为
华氏，或把价格记录在对数尺度上，都不会改变该变量对其他任何事物的信息量，因此一个
有原则的依赖性度量应当保持不变。

**命题（重参数化不变性）。** *设 $\phi$ 与 $\psi$ 分别是 $X$ 与 $Y$ 取值上的可逆
映射。则 $I(\phi(X);\psi(Y))=I(X;Y)$。*

**证明。** 对离散变量，可逆映射只是给结果重新贴标签：$(\phi(X), \psi(Y))$ 的联合
分布对重标后的结果赋予与 $(X, Y)$ 相同的概率，:eqref:`eq_mdl-mut_ent_def` 中的
求和不变。对连续变量，我们在此证明光滑情形以展示机制；
:numref:`subsec_mdl-dpi` 会去掉光滑性假设。设 $\phi$ 与 $\psi$ 连续可微且逆映射
连续可微，并用 $(x, y) \mapsto (\phi(x), \psi(y))$ 换元。变换后的一对变量在
$(\phi(x),\psi(y))$ 处的联合密度为
$p_{X,Y}(x,y)\,|\det D\phi(x)|^{-1}|\det D\psi(y)|^{-1}$，而两个边缘密度各获得因子
$|\det D\phi(x)|^{-1}$ 与 $|\det D\psi(y)|^{-1}$。这些雅可比因子在密度比中相消，因此
:eqref:`eq_mdl-mut_ent_def` 的被积函数在对应点取相同值，期望不变。概率为零的例外点
集（例如 $x\mapsto x^3$ 的原点）不影响积分。$\blacksquare$

微分熵不具备这种不变性，因为其雅可比因子没有与之相消的对象，这正是 $h$ 依赖于单位
的原因。相关性只在仿射变换（至多差一个符号）下保持。例如，对 $\rho=0.9$ 的高斯对的
第一个坐标施加可逆映射 $x\mapsto x^3$，互信息保持 $0.830$ nats 不变，而相关性从
$0.9$ 降到 $3\rho/\sqrt{15}=0.697$（因为对标准正态的 $X$ 有
$\mathbb{E}[X^3Y]=3\rho$ 与 $\textrm{Var}(X^3)=15$）。互信息问的是两个变量在*任何*
坐标下是否相互携带信息，而不是它们是否恰好落在一条直线上。

## 处理与预测

现在我们来建立引言中承诺的三个结果。前两个是基本极限：处理数据不可能创造信息，而
准确的预测则要求最低限度的信息。二者都源于同一个恒等式——互信息的链式法则。第三个
结果把任何概率模型的交叉熵损失转化为其输入所携带信息量的直接下界。

### 条件互信息与链式法则

让我们把翻转比特再延长一步。设 $Z$ 由 $Y$ 再以概率 $0.2$ 独立地翻转一次得到——这是
一个经过两条串联噪声线路的公平比特，或者一个标签后面跟着一个噪声特征以及该特征的
一个带噪副本（:numref:`fig_mdl-it-bsc-chain`）。串联的两次翻转等效于一次翻转：当且仅
当两条线路中恰好一条翻转了该比特时，它到达时是反的，这发生的概率为
$0.1\cdot0.8+0.9\cdot0.2=0.26$。因此 $(X,Z)$ 是一个 $\delta=0.26$ 的翻转比特，给出
$I(X;Z)=\ln2-H_b(0.26)=0.120$ nats。第二条噪声线路抹去了 $Y$ 所携带的 $0.368$ nats
中的三分之二。

![两次串联的翻转：公平比特 $X$ 以概率 $0.1$ 翻转得到 $Y$，$Y$ 再以概率 $0.2$ 翻转得到 $Z$；两次翻转合成为概率 $0.26$ 的一次翻转。第二次翻转抹去了三分之二的信息，而 $I(X;Z\mid Y)=0$ 表示 $Z$ 关于 $X$ 不含任何 $Y$ 尚不知道的东西。](../img/mdl-it-bsc-chain.svg)
:label:`fig_mdl-it-bsc-chain`

有了三个变量，一个新问题出现了：在 $Z$ 已知之后，$X$ 与 $Y$ 还共享多少信息？正如
熵有条件版本，互信息也有：

$$I(X; Y \mid Z) = H(X \mid Z) - H(X \mid Y, Z),$$
:eqlabel:`eq_mdl-cond_mi_def`

其中 $H(X\mid Y,Z)$ 是给定数对 $(Y,Z)$ 时 $X$ 的条件熵。把每个条件熵写成期望并合并
对数，就得到散度形式
$I(X; Y \mid Z) = \mathbb{E}_{z}\big[D_{\textrm{KL}}(P_{X,Y \mid z}\,\|\, P_{X \mid z} \otimes P_{Y \mid z})\big]$，
它就是普通的互信息在 $z$ 的每个取值的条件分布上的平均。由于它是 KL 散度的期望，
$I(X; Y \mid Z)$ 总是非负，且当且仅当 $X$ 与 $Y$ 在给定 $Z$ 下条件独立时为零。

这个定义让我们能把 $(Y,Z)$ 关于 $X$ 携带的信息拆成两块。在
$I(X;Y,Z)=H(X)-H(X\mid Y,Z)$ 中减去再加上 $H(X\mid Z)$，得到

$$
I(X; Y, Z) = \underbrace{H(X) - H(X \mid Z)}_{I(X;\, Z)}
+ \underbrace{H(X \mid Z) - H(X \mid Y, Z)}_{I(X;\, Y \mid Z)}.
$$

这个恒等式就是*互信息的链式法则*，当每一项都以 KL 形式书写时，它在完全一般的意义
下成立。用语言说，$(Y,Z)$ 告诉我们的关于 $X$ 的东西，等于 $Z$ 告诉我们的加上已知
$Z$ 后 $Y$ 再补充的。我们同样可以先以 $Y$ 为条件。对我们串联的两次翻转，两种次序以
两种方式分解同一个总量。由于 $Z$ 由 $Y$ 和独立噪声生成，一旦知道 $Y$，$Z$ 对 $X$
不再补充任何东西：$I(X;Z\mid Y)=0$，因此把 $Y$ 放在前给出
$I(X;Y,Z)=I(X;Y)+0=0.368$ nats。把 $Z$ 放在前，则把同样的 $0.368$ nats 分解为
$I(X;Z)+I(X;Y\mid Z)=0.120+I(X;Y\mid Z)$，留下 $I(X;Y\mid Z)=0.248$ nats。这里以
$Z$ 为条件削弱了 $Y$ 关于 $X$ 所揭示的内容，因为 $Z$ 已经掌握了其中一部分。但正如
下一小节将看到的，条件作用也可能*增大*互信息。

### 数据处理不等式
:label:`subsec_mdl-dpi`

在神经网络中，每个隐藏层由它下面的一层计算而来，而那一层又由输入计算而来。这样的
处理有可能创造出前一层本不包含的关于输入的信息吗？对两条噪声线路而言答案是否定的，
而其原因与比特这个特例毫无关系。

三个随机变量 $X, Y, Z$ 构成*马尔可夫链*（记作 $X \to Y \to Z$），当 $Z$ 对 $(X, Y)$
的依赖仅通过 $Y$ 实现，即 $p(z \mid x, y) = p(z \mid y)$。这恰好刻画了顺序处理的结构：
$Y$ 由 $X$ 产生（一次测量、一个特征图或一个隐藏层），而 $Z$ 随后仅由 $Y$ 计算，可能
还带有新的随机性。等价地，$X$ 与 $Z$ 在给定 $Y$ 下条件独立，故 $I(X; Z \mid Y) = 0$。

**命题（数据处理不等式）。** *若 $X \to Y \to Z$ 是马尔可夫链且所涉及的熵有限，则*

$$
I(X; Z) \leq I(X; Y),
$$

*当且仅当 $I(X; Y \mid Z) = 0$，即当且仅当 $X \to Z \to Y$ 也是马尔可夫链时取等号*
:cite:`Cover.Thomas.1999`。

**证明。** 用两种次序按链式法则展开 $I(X; Y, Z)$：

$$
I(X; Z) + I(X; Y \mid Z) = I(X; Y, Z) = I(X; Y) + I(X; Z \mid Y).
$$

由马尔可夫性最后一项为零，留下
$I(X; Z) = I(X; Y) - I(X; Y \mid Z) \leq I(X; Y)$，因为条件互信息非负。当且仅当
$I(X; Y \mid Z) = 0$ 时取等号。$\blacksquare$

对 $Y$ 的任何处理——无论确定性还是随机化——都不能增加它所携带的关于 $X$ 的信息。
对我们串联的两次翻转，该不等式就是简单的 $0.120 \le 0.368$。

注意这个不等式严格依赖马尔可夫链结构，而非一般的条件作用：在马尔可夫链之外，条件
作用可以在原本无依赖之处制造依赖。设 $X$ 与 $Y$ 是独立的公平比特，$Z = X \oplus Y$
是它们的异或。边缘上 $X$ 与 $Y$ 不共享任何信息，但一旦揭示 $Z$，$Y$ 就完全决定了
$X$。下面的代码计算串联两次翻转与这个 XOR 三元组的互信息。

```{.python .input #mutual-information-dpi-check}
def cond_mi(p_abc):
    """I(A;B|C) of a joint p.m.f. indexed [a, b, c], in nats."""
    p_ac, p_bc, p_c = p_abc.sum(1), p_abc.sum(0), p_abc.sum((0, 1))
    m = p_abc > 0                                  # 0 log 0 = 0
    ratio = ((p_abc * p_c[None, None, :])[m]
             / (p_ac[:, None, :] * p_bc[None, :, :])[m])
    return float((p_abc[m] * np.log(ratio)).sum())

flip = lambda d: np.array([[1 - d, d], [d, 1 - d]])   # p(output | input)
p_xyz = 0.5 * flip(0.1)[:, :, None] * flip(0.2)[None, :, :]   # X -> Y -> Z
I_xy, I_xz = mutual_information(p_xyz.sum(2)), mutual_information(p_xyz.sum(1))
I_xz_y, I_xy_z = cond_mi(p_xyz.transpose(0, 2, 1)), cond_mi(p_xyz)
print(f'I(X;Y) = {I_xy:.4f}, I(X;Z) = {I_xz:.4f}, '
      f'I(X;Z|Y) = {I_xz_y:.4f}, I(X;Y|Z) = {I_xy_z:.4f}')
print(f'I(X;Y,Z) by the chain rule: {I_xz + I_xy_z:.4f} = {I_xy + I_xz_y:.4f}')
p_xor = np.zeros((2, 2, 2))
for a, b in np.ndindex(2, 2):
    p_xor[a, b, a ^ b] = 0.25          # independent fair bits, Z = X xor Y
print(f'XOR: I(X;Y) = {mutual_information(p_xor.sum(2)):.4f}, '
      f'I(X;Y|Z) = {cond_mi(p_xor):.4f} nats')
```

对两次翻转，$I(X; Z \mid Y) = 0$ 从数值上印证了马尔可夫性，且 $I(X; Y, Z)$ 的两种
链式分解都得到 $0.368$ nats。对异或而言，以 $Z$ 为条件把 $X$ 与 $Y$ 之间的互信息
从 $0$ 推高到一个比特的完整值 $\ln2=0.693$ nats。

处理何时会完全不损失信息？由命题可知，当且仅当 $X\to Z\to Y$ 也是马尔可夫链时取
等号，即 $Z$ 保留了 $Y$ 告诉我们的关于 $X$ 的一切。可逆变换 $Z=g(Y)$ 当然满足，
因为 $Y$ 可以从 $Z$ 恢复。然而一个映射也可以丢弃 $Y$ 的一部分而不损失关于 $X$ 的
信息，只要它丢弃的部分与 $X$ 无关。例如，一列抛硬币结果中正面的总数保留了该序列
关于硬币偏差所说的一切，因为抛掷的顺序不携带关于偏差的任何信息。任何具有这种性质的
摘要 $T(Y)$（使得 $p(x \mid y)$ 仅通过 $T(y)$ 依赖于 $y$，从而
$I(X;T(Y))=I(X;Y)$）称为*充分统计量*。指数族
（:numref:`sec_mdl-exponential-family`）的充分统计量正是这类摘要，其中 $Y$ 扮演数据
的角色，$X$ 扮演参数 $\theta$ 的角色（配一个先验以使 $I(\theta;Y)$ 有定义）。

数据处理不等式本身既不需要有限熵也不需要密度。由于互信息是 KL 散度，而对数据的任何
映射——随机或确定性的——都不能增大 KL 散度
（:numref:`subsec_mdl-f-div-data-processing` 对可数集证明了这一点，且它在完全一般的
情形下成立），习题 :exref:`ex_mdl-mutual-information-dpi-from-f-divergence` 把这一
事实转化为该不等式的一般证明。把该不等式先用在一个可逆映射上、再用在其逆上，也
无需光滑性即可得到 :numref:`sec_mdl-mi-nonlinear-correlation` 的重参数化不变性。

应用到深度网络时，数据处理不等式很容易被误读。网络的各层构成马尔可夫链
$X \to Z_1 \to Z_2 \to \cdots$，因此 $I(X; Z_\ell)$ 不可能随深度 $\ell$ 增加。从
这里到本部分末尾，令 $Y$ 表示预测标签而非链的中间变量。网络关于标签所知道的一切都
必须经由输入而来，因此 $Y \to X \to Z_1 \to Z_2 \to \cdots$ 也是马尔可夫链，
$I(Y; Z_\ell)$ 同样不能随 $\ell$ 增加。任何架构都无法凭空召唤输入中不存在的标签
信息，任何后一层也无法恢复前一层已经丢弃的信息。

这并*不*意味着深度没有用处。隐藏层并不增添关于标签的信息；它们做的是把已有信息
重新组织，使得一个简单的最终层能够把它读取出来。设标签 $Y$ 是一个公平比特，输入
$X \in \mathbb{R}^2$ 在 $Y=0$ 时均匀分布在半径 $1$ 的圆上，在 $Y=1$ 时均匀分布在
半径 $2$ 的圆上。输入完全决定了标签，故 $I(Y;X)=\ln2$，但没有任何直线能分开这两个
同心圆。最佳线性分类器把决策边界置于与内圆相切的位置：它把整个内圆以及位于直线之外的
三分之一外圆正确分类，达到 $2/3$ 的准确率。现在施加一个非线性特征 $Z=\|X\|^2$，
它只取 $1$ 和 $4$ 两个值。它们之间的一个简单阈值就能完美分类每个点，尽管
$I(Y;Z)=\ln2$ 并不比 $I(Y;X)$ 大。这一变换没有增添任何信息，却让所有信息变得线性
可读。习题 :exref:`ex_mdl-mutual-information-usable-information` 形式化了“可用
信息”的概念，它只统计受限的一族分类器能够提取的信息。

关于输入链 $X \to Z_1 \to Z_2 \to \cdots$ 还有一个最后的提醒。对确定性层，
$H(Z_\ell\mid X)=0$。若表示是离散或量化的，$I(X;Z_\ell)$ 就简单地退化为熵
$H(Z_\ell)$；若它是连续的，$I(X;Z_\ell)$ 通常为无穷
（:numref:`subsec_mdl-mi-gaussian`）。因此，作为“一层保留了多少关于其输入的信息”的
度量，$I(X;Z_\ell)$ 只有在该层注入噪声或产生离散输出时才有意义。

### Fano 不等式
:label:`subsec_mdl-fano`

准确预测需要互信息。一个在 $1{,}000$ 个类别上达到 $5\%$ 错误率的分类器，其输入必须
携带标签熵的大部分，而 Fano 不等式恰好告诉我们需要多少。

**命题（Fano 不等式）。** *设 $Y$ 取值于一个含 $k$ 个元素的集合，$\hat Y=g(X)$ 是
由 $X$ 计算的 $Y$ 的任意估计，取值于同一集合，并设 $P_e=P(\hat Y\ne Y)$ 为其错误
概率。则*

$$H_b(P_e) + P_e \log(k - 1) \geq H(Y \mid X) = H(Y) - I(X; Y).$$
:eqlabel:`eq_mdl-fano`

不等式左边有一个清晰的编码解释，即修复估计 $\hat Y$ 的代价：指定 $\hat Y$ 是否出错
需要 $H_b(P_e)$ nats，而每当它出错时（概率 $P_e$），指定其余 $k-1$ 个标签中哪个正确
至多需要 $\log(k-1)$ nats。同时拿到估计和修复信息的人就完全知道 $Y$，因此修复的
代价不会低于 $\hat Y$ 关于 $Y$ 留下的不确定性——而由数据处理不等式，它至少是 $X$
留下的不确定性。

证明用一个单一装置把这一直觉变成精确的界：一个指示是否发生了错误的指示变量。其余
的只是链式法则。

**证明。** 令 $W = \mathbf{1}\{\hat Y \neq Y\}$ 为错误指示变量。我们用两种方式展开
$H(W, Y \mid \hat Y)$，即在给定估计时关于错误与真实标签的剩余不确定性。首先，$W$
由 $(Y,\hat Y)$ 完全决定，因而不增添熵，故
$H(W, Y \mid \hat Y) = H(Y \mid \hat Y)$。其次，链式法则给出
$H(W, Y \mid \hat Y) = H(W \mid \hat Y) + H(Y \mid W, \hat Y)$，我们对两项分别
界定：

* 条件作用不能增加熵，因为 $H(W)-H(W\mid\hat Y)=I(W;\hat Y)\ge0$。因此
  $H(W \mid \hat Y) \leq H(W) = H_b(P_e)$。
* 当 $W=0$ 时，标签等于 $\hat Y$，不确定性为零。当 $W=1$（概率为 $P_e$）时，标签
  必是除 $\hat Y$ 之外的 $k-1$ 个值之一，故其熵至多为 $\log(k-1)$。对 $W$ 取平均
  得 $H(Y \mid W, \hat Y) \leq P_e \log(k-1)$。

把两个界合并得 $H(Y\mid\hat Y)\le H_b(P_e)+P_e\log(k-1)$。最后，由于 $\hat Y$ 仅由
$X$ 计算，三元组 $Y \to X \to \hat Y$ 构成马尔可夫链，数据处理不等式给出
$I(Y; \hat Y) \leq I(Y; X)$，等价地 $H(Y \mid \hat Y) \geq H(Y \mid X)$。
$\blacksquare$

注意第二步中“其余 $k-1$ 个标签”的计数依赖 $\hat Y$ 在同一标签集内取值。若允许
分类器“弃权”，则 $\log k$ 必须取代 $\log(k-1)$，所述不等式随之失效：对独立于 $X$
的公平比特 $Y$ 和总是弃权的分类器，$P_e=1$，左边变为 $H_b(1)+\ln1=0$，低于
$H(Y\mid X)=\ln2$。

在最简单的情形下，Fano 的界是紧的。对估计 $\hat Y=X$ 的翻转比特，$P_e=0.1$，
$k=2$，左边等于 $H_b(0.1)+0.1\ln1=0.325$，与 $H(Y\mid X)$ 恰好吻合。

无论架构或训练方法如何，任何分类器都无法打破 Fano 的界。对 $1{,}000$ 个均衡类别，
$H(Y)=\ln1000=6.91$ nats；对 :eqref:`eq_mdl-fano` 关于 $I(X;Y)$ 求解，即可得到达到
每个目标错误率所需的最低互信息。

```{.python .input #mutual-information-fano}
H_b = lambda p: -p * np.log(p) - (1 - p) * np.log(1 - p)   # binary entropy
k = 1000
for p_e in (0.01, 0.05, 0.2, 0.5):
    need = np.log(k) - H_b(p_e) - p_e * np.log(k - 1)
    print(f'P_e = {p_e:4.2f}: I(X;Y) >= {need:.3f} of log k = {np.log(k):.3f} nats')
```

要达到 $5\%$ 的错误率，至少需要标签 $6.91$ nats 熵中的 $6.36$ nats（占总量的
$92\%$）；而即便是错一半时间的分类器也需要 $2.76$ nats，即总量的五分之二。

### 损失证书
:label:`subsec_mdl-loss-certificate`

Fano 不等式把分类错误率转化为互信息的下界。然而语言模型并不是用硬错误率来评估的；
与几乎所有用最大似然训练的模型一样，它报告的是交叉熵损失。该损失同样给出互信息的
下界，而且证明只需三行。

**命题（损失给出信息证书）。** *设 $q(y\mid x)$ 是给定输入时标签的任意模型，在
$P_{X,Y}$ 下交叉熵损失为 $L=\mathbb{E}[-\log q(Y\mid X)]$。则*

$$I(X;Y)\;\ge\;H(Y)-L,$$
:eqlabel:`eq_mdl-info-certificate`

*且对 $k$ 个均衡类别，$I(X;Y)\ge\log k-L$。*

**证明。** 由定义，$I(X;Y)=H(Y)-H(Y\mid X)$。对每个 $x$，$q(\cdot\mid x)$ 在
$p(\cdot\mid x)$ 下的交叉熵比 $p(\cdot\mid x)$ 的真实条件熵多出
$D_{\textrm{KL}}(p(\cdot\mid x)\,\|\,q(\cdot\mid x))\ge0$
（:numref:`sec_mdl-information_theory`）。对 $x$ 取平均得 $H(Y\mid X)\le L$，用
$H(Y)$ 减去即完成证明。$\blacksquare$

由于留出测试损失估计的是 $L$，任何分类器或语言模型的测试损失都直接给出其输入所携带
信息量的下界。例如，一个均衡标签上的 $10$ 类分类器，若测试损失为 $0.3$ nats，则其
输入在标签的 $2.30$ nats 中至少携带 $\ln10-0.3=2.0$ nats。即使模型校准很差或训练得
很糟，该界依然成立；较弱的模型只是给出较小的下界。这就是
:citet:`Barber.Agakov.2003` 的变分界（以分类器作为解码器），而
:numref:`sec_mdl-mi-variational-bounds` 将把它发展为更广的一族互信息估计器。

该证书当且仅当 $q(y\mid x)$ 与真实条件分布 $p(y\mid x)$ 吻合时才是紧的。在翻转比特
上，以置信度 $c$ 预测 $\hat Y=X$ 的模型的期望损失为
$L=-0.9\log c-0.1\log(1-c)$，我们在下面评估四个置信度水平。

```{.python .input #mdl-mutual-information-fano-s-inequality-1}
for c in (0.6, 0.8, 0.9, 0.99):
    L = -(0.9 * np.log(c) + 0.1 * np.log(1 - c))   # cross-entropy of q
    print(f'confidence {c:4.2f}: loss {L:.4f}, '
          f'certifies I(X;Y) >= {np.log(2) - L:.4f} nats')
```

只有校准良好的模型（$c=0.9$）给出完整的 $0.368$ nats。过度自信的模型（$c=0.99$）
一旦出错就付出高昂代价，只能给出 $0.22$ nats；而欠自信的模型（$c=0.6$）给出
$0.14$ nats。然而这四个模型做出的硬预测完全相同，出错率也都是 $10\%$，因此只看
错误率的 Fano 不等式对每一个都给出完整的 $0.368$ nats。交叉熵损失还看到了预测的
概率，并惩罚校准不良。两个结果上界的是同一个条件熵 $H(Y\mid X)$（Fano 通过错误率，
证书通过损失），从而各自把该上界转化为 $I(X;Y)$ 的下界。事实上，二者的联系比表面
看起来还要紧密：习题 :exref:`ex_mdl-mutual-information-certificate-and-fano` 表明
Fano 的界本身正是某个特定模型的损失证书，而一个知道何时不确定、校准良好的分类器
可以给出严格更多的证书。

## 通信与压缩

Shannon 提出了两个基础工程问题，其答案恰好是互信息的一个最大值和一个最小值：一条
噪声信道能可靠承载多少信息，以及一个有损压缩器最少必须保留多少信息。关注表示学习的
读者初读时可以略过信道容量，而率–失真理论则是必不可少的，因为本节最后的部分直接
建立在它之上。

### 信道容量
:label:`subsec_mdl-channel-capacity`

一条以概率 $\delta$ 独立翻转每个比特的通信线路能保留多少信息？无记忆*信道*由一个
条件分布 $p(y\mid x)$ 描述，它独立地作用于每个输入符号，每个被传输的符号记作一次
信道使用。我们的翻转比特正是这样一个信道，输入为 $X$、输出为 $Y$。虽然信道噪声
是固定的，发送方却可以自由选择输入分布 $p(x)$。信道的*容量*是所有输入分布下可达到
的最大互信息，以每次使用多少 nats 来度量：

$$
C=\max_{p(x)} I(X;Y).
$$
:eqlabel:`eq_mdl-channel-capacity`

主要传输零的发送方没有充分利用信道，因为这样的输入本携带的熵就少。Shannon 的信道
编码定理赋予这个量操作上的含义。把一个码的*速率*定义为每次信道使用传递的消息 nats
数，Shannon 证明：通过编码长符号块，可以在任何低于 $C$ 的速率下可靠传输——错误概率
可以任意小——而在任何高于 $C$ 的速率下可靠通信是不可能的
:cite:`Shannon.1948,Cover.Thomas.1999`。我们不加证明地陈述这一定理。

对翻转比特信道（称为*二元对称信道*）而言，计算容量只需一行。写
$I(X;Y)=H(Y)-H(Y\mid X)$。$p(y\mid x)$ 的每一行无论次序如何都是 $(1-\delta,\delta)$，
故无论输入分布如何，$H(Y\mid X)=H_b(\delta)$。同时 $H(Y)\le\ln2$，当且仅当 $Y$
均匀时取等号。由于 $P(Y=1)=\delta+P(X=1)(1-2\delta)$，只要 $\delta\ne\tfrac12$，
输出均匀当且仅当输入均匀。因此

$$C=\ln 2-H_b(\delta)\quad\textrm{nats per use},$$
:eqlabel:`eq_mdl-bsc-capacity`

由均匀输入达到。在 $\delta=0.1$ 处，这恢复了我们的翻转比特的 $0.368$ nats（其输入
本就是均匀的）；对串联的两条线路（$\delta=0.26$），容量降至 $0.120$ nats。在
$\delta=\tfrac12$ 处，输出与输入无关，容量为零。在 $\delta=1$ 处，容量恢复到完整的
$\ln2$ nats，因为知道每个比特都被翻转的接收者只需把它翻回来即可：噪声破坏信息的
程度，仅限于接收者无法预测它的程度。下面的代码先对 $\delta=0.1$ 的信道扫描输入
分布，然后在均匀输入下扫描翻转概率 $\delta$。

```{.python .input #mdl-mutual-information-channel-capacity}
inputs = (0.1, 0.3, 0.5, 0.7, 0.9)
I_in = [mutual_information(np.array([[1 - a], [a]]) * flip(0.1)) for a in inputs]
print('P(X=1):', '  '.join(f'{a:6.2f}' for a in inputs))
print('I(X;Y):', '  '.join(f'{v:6.4f}' for v in I_in))
deltas = (0.0, 0.1, 0.26, 0.5, 1.0)
C = [np.log(2) - entropy(np.array([d, 1 - d])) for d in deltas]
print('delta: ', '  '.join(f'{d:6.2f}' for d in deltas))
print('C:     ', '  '.join(f'{c:6.4f}' for c in C))
```

只在 $10\%$ 的时间里发送 $1$ 的输入只有 $H_b(0.1)=0.325$ nats 可供传输，而且只有
$0.146$ nats 传了出去——是均匀输入所达到的五分之二。:numref:`fig_mdl-it-capacity-rd`
的左图画出容量随 $\delta$ 变化的曲线。神经网络本身就含有信道：dropout 以概率
$\alpha$ 抹去一个特征、否则让它通过，而习题
:exref:`ex_mdl-information-theory-binary-channels` 表明一个二元特征至多能让
$(1-\alpha)\ln2$ nats 通过它。

![Shannon 的两条操作曲线，以 nats 计。左：二元对称信道的容量 $C=\ln2-H_b(\delta)$，标出了翻转比特（$\delta=0.1$）与串联的两次翻转（$\delta=0.26$）；以概率 $1/2$ 翻转的信道不携带任何东西，而总是翻转的信道携带完整的 $\ln2$。右：方差 $\sigma_X^2=1$ 的信源的高斯率–失真函数；速率随 $D\to0$ 发散，并在 $D$ 达到信源方差时降为零。](../img/mdl-it-capacity-rd.svg)
:label:`fig_mdl-it-capacity-rd`

### 率–失真
:label:`subsec_mdl-rate-distortion`

无损压缩需要每符号 $H(X)$ nats（:numref:`sec_mdl-coding-compression`），这意味着对
连续信源的无损精确编码将需要无穷多 nats。实践中，近似重构通常就足够了：图像编解码器
可以轻微扰动像素，学习到的表示也可以有意丢弃无关细节。设我们选定一个非负的*失真*
度量 $d(x,\hat x)\ge0$ 来给 $\hat x$ 重构 $x$ 的好坏打分，并允许平均失真至多为
$D$。每样本最少需要多少 nats？*率–失真函数*把它回答为编码器 $p(\hat x\mid x)$ 为
保持在失真预算内必须保留的最低互信息：

$$
R(D)=\inf_{p(\hat x\mid x):\;\mathbb{E}[d(X,\hat X)]\le D} I(X;\hat X).
$$
:eqlabel:`eq_mdl-rate-distortion`

越紧的失真预算要求越多的信息。Shannon 的率–失真定理与信道编码定理互为镜像，只是
速率现在度量一个码在每个信源样本上花费的 nats：以任何高于 $R(D)$ 的速率运行的分组码
可以达到平均失真 $D$，而低于 $R(D)$ 的码则不能 :cite:`Shannon.1959`。

实践中，通常更容易的做法是用一个惩罚项取代硬性的失真约束，即对某个乘子 $\lambda>0$，
在所有编码器上最小化 $I(X;\hat X)+\lambda\,\mathbb{E}[d(X,\hat X)]$。每个编码器对应
失真–速率平面中落在 $R(D)$ 曲线上或其上方的一点，而带惩罚的目标函数沿斜率为
$-\lambda$ 的直线是常数。由于 $R(D)$ 是凸的，最小值出现在斜率为 $-\lambda$ 的直线
从下方与曲线相切之处：$\lambda$ 越大，选取的失真越低、速率越高。
:numref:`sec_mdl-information-bottleneck` 的信息瓶颈正是以这种拉格朗日形式表述的。

**命题（高斯率–失真）。** *对信源 $X\sim\mathcal N(0,\sigma_X^2)$ 与平方误差
$d(x,\hat x)=(x-\hat x)^2$，*

$$
R(D)=\frac12\log\frac{\sigma_X^2}{D}
\quad (0<D<\sigma_X^2),
\qquad R(D)=0\quad(D\ge\sigma_X^2).
$$
:eqlabel:`eq_mdl-gaussian-rd`

对该公式就失真求逆得 $D=\sigma_X^2 e^{-2R}$：速率每增加一比特（$\ln2$ nats），平方
误差就缩小为四分之一。

**证明。** 下界是主要步骤，它依赖于 :numref:`subsec_mdl-gaussian-max-entropy` 的一个
事实：在所有方差为 $s^2$ 的密度中，高斯分布使微分熵最大，为
$\tfrac12\log(2\pi e s^2)$，且它随 $s^2$ 递增。取任一满足
$\mathbb{E}[(X-\hat X)^2]\le D$ 的编码器。则

$$
\begin{aligned}
I(X;\hat X)&=h(X)-h(X\mid\hat X)=h(X)-h(X-\hat X\mid\hat X)\\
&\ge h(X)-h(X-\hat X)\\
&\ge \tfrac12\log(2\pi e\sigma_X^2)-\tfrac12\log(2\pi eD)=\tfrac12\log\frac{\sigma_X^2}{D}.
\end{aligned}
$$

第二个等号成立，是因为减去已知值 $\hat X$ 只是平移条件密度而不改变其熵。第一个不
等式用了条件作用不能增加熵这一事实，第二个不等式应用了高斯最大熵界，因为重构误差
$X-\hat X$ 的方差至多为 $\mathbb{E}[(X-\hat X)^2]\le D$。当 $D\ge\sigma_X^2$ 时，
一个不传输任何信息、总是输出均值 $0$ 的常数编码器就已满足预算，故 $R(D)=0$。

剩下要构造一个在 $D<\sigma_X^2$ 时达到该界的编码器。取 $\sigma_X^2=1$ 并加入独立
高斯噪声：$Z=X+\sigma\epsilon$，其中 $\epsilon\sim\mathcal N(0,1)$，$\sigma>0$。
则 $\textrm{Cov}(X,Z)=1$，$\textrm{Var}(Z)=1+\sigma^2$，平方相关为
$\rho_{XZ}^2=1/(1+\sigma^2)$。应用 :eqref:`eq_mdl-gaussian_mi` 得到该编码器保留的
互信息：

$$I(X;X+\sigma\epsilon)=\tfrac12\log\left(1+\sigma^{-2}\right).$$
:eqlabel:`eq_mdl-gaussian-channel`

现在用条件均值 $\hat X=\mathbb{E}[X\mid Z]=Z/(1+\sigma^2)$ 重构 $X$，这是 $X$ 对
$Z$ 的最优线性回归，斜率为 $\textrm{Cov}(X,Z)/\textrm{Var}(Z)$。其均方误差为条件
方差 $D=1-1/(1+\sigma^2)=\sigma^2/(1+\sigma^2)$，它随 $\sigma$ 的变化扫过整个区间
$(0,1)$。由于 $\hat X$ 是 $Z$ 的可逆变尺度，故
$I(X;\hat X)=\tfrac12\log(1+\sigma^{-2})=\tfrac12\log(1/D)$。对一般方差
$\sigma_X^2$，只需对 $X$ 与 $\hat X$ 做尺度缩放。$\blacksquare$

这个证明中使用的编码器——一个被独立高斯噪声污染的信号——被称为信噪比为
$\sigma^{-2}$ 的*高斯信道*，而 :eqref:`eq_mdl-gaussian-channel` 就是它的容量（习题
:exref:`ex_mdl-mutual-information-gaussian-channel`）。扩散模型的正向加噪过程
（:numref:`chap_diffusion`）恰恰就是这样一个信道：无论数据分布如何，被加噪到信噪比
$s$ 的坐标关于其干净值至多携带 $\tfrac12\log(1+s)$ nats。下面的代码在
$\sigma^2=1/9$、$1$ 和 $3$（对应 $D=0.1$、$0.5$ 和 $0.75$）下在一百万个样本上
模拟这个编码器，并验证其平方误差。

```{.python .input #mdl-mutual-information-rate-distortion}
rng = np.random.default_rng()
x = rng.standard_normal(1_000_000)
for s2 in (1 / 9, 1.0, 3.0):                              # sigma^2
    z = x + np.sqrt(s2) * rng.standard_normal(x.size)     # encoder
    x_hat = z / (1 + s2)                                  # E[X | Z]
    D = s2 / (1 + s2)
    mse = np.mean((x - x_hat)**2)
    print(f'sigma^2 = {s2:5.3f}: D = {D:.3f}, MSE {mse:.3f}, '
          f'I(X;Z) = R(D) = {0.5 * np.log(1 + 1 / s2):.3f} nats')
```

经验平方误差与 $D$ 的偏差在千分之几以内：失真 $D=0.1$ 花费每样本 $1.15$ nats，
$D=0.5$ 花费 $0.35$ nats（半比特），$D=0.75$ 花费 $0.14$ nats。

请记住，这个噪声编码器是以互信息、而非以实际文件大小的形式达到 $R(D)$ 的。实用的
码必须把样本映射到离散的比特串，而且只有联合编码长块样本才可能逼近率–失真曲线。
任何一次量化一个样本的标量码都严格位于曲线之上。最简单的例子只保留 $X$ 的符号：它
花费 $\ln2=0.693$ nats，重构 $\pm\sqrt{2/\pi}$（$|X|$ 的均值），产生平方误差
$1-2/\pi=0.363$，而率–失真曲线对这一失真只要求 $0.506$ nats。

:numref:`fig_mdl-it-capacity-rd` 的右图画出完整的曲线。当 $D\to0$ 时，所需速率无界
攀升——反映了一个连续变量的精确副本所含的无穷信息——并在 $D$ 达到 $\sigma_X^2$ 时
降为 $0$。$D=0$ 附近的陡峭攀升解释了为什么现代图像生成器在建模之前先压缩图像：最
精细、几乎不可察觉的像素细节消耗了绝大多数比特，因此
:numref:`sec_diffusion-latent` 把它们交给自编码器处理。

## 信息瓶颈
:label:`sec_mdl-information-bottleneck`

一个好的表示应当保留能预测标签的部分，丢弃其余。乍看之下，丢弃任何东西似乎都与目标
背道而驰，因为数据处理不等式告诉我们，丢弃信息永远无法改进贝叶斯最优预测器。然而在
实践中，无关细节是有实际代价的。一张狗的照片还编码了光照、草坪，以及狗恰好站在画面
中的位置。存储所有这些细节需要额外的 nats，而用有限张图像训练的分类器很容易把它们
误认为指向标签的真实线索。信息瓶颈用两个互信息将这一权衡形式化：它是一个率–失真
问题，只不过失真由标签本身来定义。

### 瓶颈目标函数

设 $Z$ 是由随机编码器 $p(z\mid x)$ 生成的输入 $X$ 的表示，$Y$ 是目标标签。当 $Z$
连续时，编码器必须是随机的，因为确定性映射通常会导致 $I(X;Z)=\infty$
（:numref:`subsec_mdl-mi-gaussian`）。*信息瓶颈*
:cite:`Tishby.Pereira.Bialek.1999` 寻找一个表示 $Z$，使其尽可能少地保留 $X$，同时
尽可能多地保留关于 $Y$ 的信息：

$$\min_{p(z \mid x)}\; I(X; Z) - \beta\, I(Y; Z).$$
:eqlabel:`eq_mdl-ib_lagrangian`

这里 $I(X;Z)$ 是速率——表示保留了关于输入的多少信息——而加权 $\beta>0$ 的
$I(Y;Z)$ 是它保留的关于标签的信息。由于编码器只能看到 $X$，变量构成马尔可夫链
$Y\to X\to Z$，数据处理不等式约束 $I(Y; Z) \leq \min\{I(X; Y),\, I(X; Z)\}$。
表示对标签的了解永远不可能超过输入，而不保留输入信息它也不可能预测得好。

乘子 $\beta$ 控制权衡，它的两个极端很容易理解。只要 $\beta\le1$，什么都不保留就是
最优的：由上面的不等式，
$I(X;Z)-\beta I(Y;Z)\ge(1-\beta)\,I(X;Z)\ge0$，而完全忽略 $X$ 的常数编码器达到
$I(X;Z)=I(Y;Z)=0$。当常数编码器为最优时，我们说瓶颈*坍缩*。反之，当 $\beta$ 变大
时，标签项占主导，编码器会保留一切有助于预测 $Y$ 的东西。在那个极限下，$I(Y;Z)$
趋近其上限 $I(X;Y)$，表示趋近一个*最小充分统计量*：$X$ 的最粗略的、但仍能像 $X$
本身一样好地预测 $Y$ 的摘要。当然，当编码器被限制在参数族内时——每个神经网络都是
如此——它可能达不到这个上限。

**命题（作为率–失真问题的瓶颈）。** *若 $Y\to X\to Z$ 是马尔可夫链，则*

$$
I(Y;Z)=I(X;Y)-\mathbb{E}_{(x,z)\sim P_{X,Z}}\Big[D_{\textrm{KL}}\big(p(y\mid x)\,\|\,p(y\mid z)\big)\Big].
$$
:eqlabel:`eq_mdl-ib-as-rd`

**证明。** 用两种次序按链式法则展开 $I(Y;X,Z)$：
$I(Y;Z)+I(Y;X\mid Z)=I(Y;X)+I(Y;Z\mid X)$。马尔可夫性给出 $I(Y;Z\mid X)=0$。把剩下
的条件互信息写成 KL 形式得
$I(Y;X\mid Z)=\mathbb{E}_{(x,z)}\big[D_{\textrm{KL}}(p(y\mid x,z)\,\|\,p(y\mid z))\big]$，
而马尔可夫性把 $p(y\mid x,z)$ 简化为 $p(y\mid x)$。$\blacksquare$

把 :eqref:`eq_mdl-ib-as-rd` 代入目标函数，:eqref:`eq_mdl-ib_lagrangian` 变为
$I(X;Z)+\beta\,\mathbb{E}[d(X,Z)]-\beta I(X;Y)$，其中失真为
$d(x,z)=D_{\textrm{KL}}(p(y\mid x)\,\|\,p(y\mid z))$。由于最后一项 $\beta I(X;Y)$
不依赖于编码器，信息瓶颈恰是某个率–失真问题的拉格朗日形式。它不要求设计者手工构造
失真度量，而是由标签自动提供：只要码 $z$ 预测 $Y$ 与 $x$ 一样准确，它就是 $x$ 的
忠实表示。然而与普通的率–失真不同，这个失真通过 $p(y\mid z)$ 依赖于编码器本身，
使优化难度大大增加。

### 高斯信息瓶颈
:label:`subsec_mdl-gaussian-bottleneck`

在一个特殊的情形里，信息瓶颈中的每个量都可以闭式求解
:cite:`Chechik.Globerson.Tishby.ea.2005`。取 $(X, Y)$ 为我们的 $\rho = 0.9$ 高斯对，
其 $I(X; Y) = 0.830$ nats，并使用来自 :numref:`subsec_mdl-rate-distortion` 的加性
噪声编码器：

$$
Z = X + \sigma\, \epsilon, \qquad \epsilon \sim \mathcal{N}(0, 1),
$$

它仅由噪声尺度 $\sigma$ 参数化。速率 $I(X;Z)$ 已由
:eqref:`eq_mdl-gaussian-channel` 给出。对标签而言，
$\textrm{Cov}(Y,Z)=\textrm{Cov}(Y,X)=\rho$，$\textrm{Var}(Z)=1+\sigma^2$，故
$\rho_{YZ}^2=\rho^2/(1+\sigma^2)$。应用 :eqref:`eq_mdl-gaussian_mi` 给出两个互信息：

$$
I(X; Z) = \tfrac{1}{2}\log\left(1 + \sigma^{-2}\right), \qquad
I(Y; Z) = -\tfrac{1}{2}\log\left(1 - \frac{\rho^2}{1 + \sigma^2}\right).
$$
:eqlabel:`eq_mdl-gaussian-ib-info`

当 $\sigma$ 从 $\infty$ 降到 $0$ 时，表示从对 $X$ 一无所知平滑地过渡到完全知道
$X$，其标签信息从 $0$ 上升到数据处理上限 $0.830$ nats。

为了直接可视化这一权衡，令 $u=I(X;Z)$ 为速率（把 $R$ 留给率–失真函数 $R(D)$）。
对 :eqref:`eq_mdl-gaussian-ib-info` 求逆得 $\sigma^{-2}=e^{2u}-1$，于是
$1/(1+\sigma^2)=1-e^{-2u}$，从而把标签信息直接表示为速率的函数：

$$
I(Y;Z)=-\tfrac12\log\big(1-\rho^2(1-e^{-2u})\big),\qquad
\frac{d\,I(Y;Z)}{du}=\frac{\rho^2}{\rho^2+(1-\rho^2)\,e^{2u}}.
$$

该导数从 $u=0$ 处的 $\rho^2$ 单调递减趋于 $0$，因此曲线是严格凹的。曲线以斜率
$\rho^2=0.81$ 离开原点：第一 nat 的输入信息至多买到 $0.81$ nats 的标签信息，而随着
$I(Y;Z)$ 趋近 $I(X;Y)$，之后每一 nat 的收益都在递减。
:citet:`Chechik.Globerson.Tishby.ea.2005` 证明了对高斯对而言，任何编码器——线性或
非线性——都无法超越这条曲线，因此它正是最优前沿；我们不加证明地使用该结果。对任意
选定的 $\beta$，拉格朗日函数的最小值在这条前沿上选取一个唯一的*工作点*。

**命题（工作点与坍缩）。** *在 $\rho^2<1$ 的高斯瓶颈中，拉格朗日函数
$u-\beta\,I(Y;Z)$ 是 $u$ 的凸函数，在 $u=0$ 处导数为 $1-\beta\rho^2$。当
$\beta\le1/\rho^2$ 时，其最小值在 $u=0$，即常数编码器。当 $\beta>1/\rho^2$ 时，
最小值点及其标签信息为*

$$
u^*=\frac12\log\frac{\rho^2(\beta-1)}{1-\rho^2},\qquad I(Y;Z)^*=\frac12\log\frac{\beta-1}{\beta(1-\rho^2)}.
$$
:eqlabel:`eq_mdl-ib-threshold`

**证明。** 由于 $I(Y;Z)$ 关于 $u$ 是凹的，拉格朗日函数 $u-\beta I(Y;Z)$ 是凸的，
导数为 $1-\beta\rho^2/(\rho^2+(1-\rho^2)e^{2u})$。在 $u=0$ 处该导数等于
$1-\beta\rho^2$。只要 $\beta\rho^2\le1$，导数在 $u=0$ 处非负且严格递增，故在
$u\ge0$ 上的最小值出现在 $u=0$。否则，令导数为零得
$\rho^2+(1-\rho^2)e^{2u}=\beta\rho^2$，即
$e^{2u}=\rho^2(\beta-1)/(1-\rho^2)$。把 $\rho^2e^{-2u}=(1-\rho^2)/(\beta-1)$ 代入
$I(Y;Z)=-\tfrac12\log(1-\rho^2+\rho^2e^{-2u})$ 即得第二个表达式。$\blacksquare$

前面一般性的数据处理论证只保证 $\beta\le1$ 时坍缩。对 $\rho=0.9$ 的高斯对，坍缩
实际延伸到 $\beta\le1/\rho^2=1.235$。低于该阈值时，每一 nat 的速率给目标函数增加
$1$，同时至多使其减少 $\beta\rho^2\le1$，因为前沿的斜率从不超过其初始值 $\rho^2$。
高于阈值时，增大 $\beta$ 把工作点沿前沿滑向上限：$\beta=2$ 给出
$u^*=\tfrac12\ln(0.81/0.19)=0.725$ nats 的速率与 $0.484$ nats 的标签信息，而
$\beta=16$ 达到 $2.079$ 与 $0.798$ nats。:numref:`fig_mdl-ib-tradeoff` 在*信息平面*
中画出这条前沿及其工作点，横轴为速率 $I(X;Z)$，纵轴为标签信息 $I(Y;Z)$。

![$\rho = 0.9$ 的高斯瓶颈的信息平面。凹的前沿刻画了在每个速率 $I(X;Z)$ 下可达到的最大 $I(Y;Z)$；其上方的阴影区域不可行，虚线上限是数据处理极限 $I(X;Y) = -\tfrac{1}{2}\log(1-\rho^2) \approx 0.830$ nats。前沿以斜率 $\rho^2$ 离开原点，乘子选取斜率等于 $1/\beta$ 的点；当 $\beta\le1/\rho^2\approx1.23$ 时该点坍缩到原点。](../img/mdl-it-ib-tradeoff.svg)
:label:`fig_mdl-ib-tradeoff`

如此尖锐的相变值得数值验证：命题预测最优编码器在 $\beta=1.2$ 时什么都不保留，而在
$\beta=1.25$ 时却保留信息。下面我们直接在 $4{,}001$ 个噪声尺度的网格上最小化拉格朗
日函数，而不借助闭式解。

```{.python .input #mutual-information-ib-plane}
rho = 0.9
sigma = np.logspace(-2, 2, 4001)                  # encoder Z = X + sigma eps
I_xz = 0.5 * np.log(1 + sigma**-2)
I_yz = -0.5 * np.log(1 - rho**2 / (1 + sigma**2))
for beta in (1.2, 1.25, 1.5, 2, 4, 16):
    i = np.argmin(I_xz - beta * I_yz)             # Lagrangian on the grid
    u = (0.5 * np.log(rho**2 * (beta - 1) / (1 - rho**2))
         if beta * rho**2 > 1 else 0.0)           # closed-form optimum
    print(f'beta = {beta:5.2f}: I(X;Z) grid {I_xz[i]:.3f}, closed form {u:.3f};'
          f' I(Y;Z) = {I_yz[i]:.3f}')
```

网格搜索与闭式解吻合到千分之一 nat 以内，恰好印证了命题预测的坍缩阈值：$\beta=1.2$
时常数编码器最优，而到 $\beta=1.25$ 时编码器已保留 $0.032$ nats。注意，这个带噪声
尺度 $\sigma$ 的编码器同样在 $D=\sigma^2/(1+\sigma^2)$ 处达到平方误差的率–失真曲线
$R(D)$。率–失真按重构 $X$ 的好坏评价编码器，而信息瓶颈按预测 $Y$ 的好坏评价它。

### 变分信息瓶颈
:label:`subsec_mdl-variational-bottleneck`

对高斯对，我们可以解析地计算瓶颈目标函数中的两个互信息。在真实数据上我们一个也算
不出来，因为真实的联合分布未知：我们观测到的只是样本 $(x,y)$ 与一个我们选择的编码器
$p(z\mid x)$ 的配对。*变分信息瓶颈*
:cite:`Alemi.Fischer.Dillon.ea.2017` 通过把每个互信息替换为可由样本估计的易处理
上界或下界，使目标函数变得可训练。

对标签项，我们已经有了所需的界。引入一个解码器 $q(y\mid z)$（从表示预测标签的
分类器），其交叉熵损失为 $L_Z=\mathbb{E}[-\log q(Y\mid Z)]$。把损失证书
:eqref:`eq_mdl-info-certificate` 应用于数对 $(Z,Y)$ 立即给出 $I(Y;Z)\ge H(Y)-L_Z$。

由于我们想要*最小化*速率 $I(X;Z)$，我们需要的是它的上界。把速率写成条件形式
:eqref:`eq_mdl-mi-conditional-form`，
$I(X;Z)=\mathbb{E}_x\big[D_{\textrm{KL}}(p(z\mid x)\,\|\,p(z))\big]$。编码器
$p(z\mid x)$ 是已知的，但聚合边缘 $p(z)$ 未知，因为它要在未知的数据分布上对
$p(z\mid x)$ 取平均。用我们选定的任意固定先验密度 $r(z)$（例如标准正态）替换
$p(z)$。利用恒等式
$\log\frac{p(z\mid x)}{r(z)}=\log\frac{p(z\mid x)}{p(z)}+\log\frac{p(z)}{r(z)}$
并对 $x$ 与 $z$ 取期望，得

$$\mathbb{E}_x\Big[D_{\textrm{KL}}\big(p(z\mid x)\,\|\,r(z)\big)\Big]=I(X;Z)+D_{\textrm{KL}}\big(p(z)\,\|\,r(z)\big)\;\ge\;I(X;Z).$$
:eqlabel:`eq_mdl-vib-rate-bound`

我们选定的先验 $r$ 与真实边缘 $p(z)$ 之间的任何失配只会抬高速率界；习题
:exref:`ex_mdl-mutual-information-vae-rate` 对高斯编码器显式计算了这一差距。把两个
界合并可知，:eqref:`eq_mdl-vib-rate-bound` 左边的 KL 项加上 $\beta L_Z$，在相差
常数 $\beta H(Y)$ 的意义上是瓶颈目标函数 :eqref:`eq_mdl-ib_lagrangian` 的上界。
由于两项都是训练样本上简单的期望，神经网络可以用随机梯度下降直接最小化这个界。

任何训练过变分自编码器的人都会立刻认出 :eqref:`eq_mdl-vib-rate-bound` 的左边。
变分自编码器（:numref:`sec_diffusion-latent`）恰恰是同一个构造，只不过输入本身就是
自己的标签：一个编码器 $p(z\mid x)$、一个固定先验 $r(z)$，以及一个从 $z$ 重构
$x$ 而非预测独立类别标签的解码器。它的训练损失是重构误差加一个加权的 KL 惩罚。
透过我们的视角看，那个 KL 惩罚是速率的上界，限制了潜在编码能存储多少关于输入的
nats，而重构误差扮演失真的角色。只有权衡权重的摆放位置不同：
:eqref:`eq_mdl-ib_lagrangian` 把保留的信息乘以 $\beta$，而变分自编码器把权重放在
KL 速率项上，因此那里的大 KL 权重对应这里的小 $\beta$。

解码器的交叉熵损失与到先验的 KL 散度是本节仅有的两个可以仅凭样本计算的量——前者
给出一个互信息的下界，后者给出另一个的上界。我们计算过的所有其他数都依赖于知道联合
分布，而对真实图像或文本来说我们从不掌握它。在 :numref:`sec_mdl-mi-estimation` 中，
我们将追问：仅凭样本究竟能估计出多少互信息。

## 小结

互信息是一个联合分布与其边缘分布乘积之间的 KL 散度，
$I(X;Y)=D_{\textrm{KL}}(P_{X,Y}\,\|\,P_X\otimes P_Y)$；它当且仅当 $X$ 与 $Y$ 相互
独立时为零，并且在任一变量的可逆重参数化下不变。与线性相关性不同，它能检测非线性的
依赖——尽管 $X$ 与 $Y=X^2+0.3\epsilon$ 的相关性为零，它仍赋予这一对变量 $1.14$
nats。由数据处理不等式，顺序处理不能创造信息，但神经网络层可以重新组织已有信息，
使分类器更容易读取。Fano 不等式把任何目标错误率转化为对互信息的最低要求，而任何
概率模型的交叉熵损失 $L$ 给出证书 $I(X;Y)\ge H(Y)-L$。Shannon 的信道容量与率–失真
函数分别是互信息在输入上的最大值与在有损编码器上的最小值。最后，信息瓶颈
$\min I(X;Z)-\beta I(Y;Z)$ 把表示学习转化为一个失真由标签提供的率–失真问题：对
高斯对，它在 $\beta$ 超过 $1/\rho^2$ 之前一直坍缩，而在其变分形式中，速率惩罚变成
变分自编码器里熟悉的 KL 正则项。

## 习题

1. [code] **稀有词对与 PMI。** 逐点互信息
   :eqref:`eq_mdl-pmi_def` 对两个词的频率校正共现计数
   （:numref:`subsec_mdl-pmi`）。
    1. 证明
       $\textrm{pmi}(x, y) \leq \min\{-\log p_X(x), -\log p_Y(y)\}$。这两个界各在
       何时取到？
    1. 给 `counts` 增加第四个第一词 *sri* 与第四个第二词 *lanka*，它们只出现在
       二元组 "sri lanka" 中，计数为 $2$。重新计算 "new york"、"machine
       learning"、"the day" 与 "sri lanka" 的 pmi，再把计数改为 $1$ 重算一遍。零
       计数给出 $\textrm{pmi} = -\infty$，并使 `(p * pmi).sum()` 返回 `nan`，因此
       要把求和限制在非零单元格上，正如 `mutual_information` 所做的那样。
    1. 比较 "new york" 与 "sri lanka" 对 $I(X;Y)$ 的贡献
       $p_{X,Y}(x, y)\,\textrm{pmi}(x, y)$。然后给每个计数加 $1$ 并重新计算两个
       pmi 值。你会用哪个分数来给搭配排序，为什么？
   :exlabel:`ex_mdl-mutual-information-rare-pairs`

1. **信息与可用信息。** 标签 $Y$ 是一个公平比特。给定 $Y = 0$，输入
   $X \in \mathbb{R}^2$ 均匀分布在半径 $1$ 的圆上；给定 $Y = 1$，它均匀分布在半径
   $2$ 的圆上。一个表示计算 $Z = \|X\|^2$。
    1. 证明 $I(Y;Z) = I(Y;X) = \ln 2$，尽管 $x \mapsto \|x\|^2$ 不可逆。
       :numref:`subsec_mdl-dpi` 的数据处理不等式中等号成立的哪个条件被满足了？
    1. 证明没有线性分类器
       $\hat y = \mathbf{1}(\mathbf{w}^\top \mathbf{x} + b > 0)$ 能正确分类每个
       输入，而 $Z$ 上的一个阈值却可以。
    1. 网络的各层构成马尔可夫链
       $X \to Z_1 \to Z_2 \to \cdots$。证明读取 $Z_\ell$ 的任何类型最佳分类器的
       错误率不会随 $\ell$ 增大而下降。然而拟合到 $Z_\ell$ 的线性分类器的准确率
       却常常随 $\ell$ 上升。为什么没有矛盾？
    1. :citet:`Xu.Zhao.Song.ea.2020` 度量一族预测器 $q(y \mid x)$，即
       $\mathcal{V}$，所能提取的信息。令
       $H_{\mathcal{V}}(Y \mid X) = \inf_{q \in \mathcal{V}} \mathbb{E}[-\log q(Y \mid X)]$，
       并令 $H_{\mathcal{V}}(Y)$ 为 $\mathcal{V}$ 中忽略输入的预测器上的同一
       下确界。*可用信息*定义为

       $$I_{\mathcal{V}}(X \to Y) = H_{\mathcal{V}}(Y) - H_{\mathcal{V}}(Y \mid X).$$

       设 $\mathcal{V}$ 是给定输入上的逻辑回归。证明
       $I_{\mathcal{V}}(X \to Y) = 0$ 且 $I_{\mathcal{V}}(Z \to Y) = \ln 2$。
       对 $X$，利用期望逻辑损失关于 $(\mathbf{w}, b)$ 是凸的、且在 $\mathbf{w}$
       旋转时不变这一事实。$I_{\mathcal{V}}$ 违反了 :numref:`subsec_mdl-dpi` 的哪个
       不等式？
   :exlabel:`ex_mdl-mutual-information-usable-information`

1. **协同作用与维恩图。** 设 $X$ 与 $Y$ 是独立的公平比特，$Z = X \oplus Y$ 是它们
   的异或，本节已算得 $I(X;Y) = 0$ 与 $I(X;Y \mid Z) = \ln 2$。
    1. 三个马尔可夫链 $X \to Z \to Y$、$X \to Y \to Z$ 与 $Y \to X \to Z$ 中哪些
       成立？数据处理不等式因此对这个三元组说了什么？
    1. 在 :numref:`fig_mdl-mi-overlap` 的三变量版本中，三个圆盘共同拥有的区域将是
       *交互信息*
       $I(X;Y;Z) = I(X;Y) - I(X;Y \mid Z)$。证明
       $I(X;Y;Z) = H(X) + H(Y) + H(Z) - H(X,Y) - H(X,Z) - H(Y,Z) + H(X,Y,Z)$，
       并得出结论：$I(X;Y;Z)$ 关于其三个自变量是对称的。
    1. 对 (a) 中的三元组以及一个公平比特的三份副本 $X = Y = Z$，分别求
       $I(X;Y;Z)$。这两个值对三圆盘熵图意味着什么？

   *改编自 Thomas M. Cover 与 Joy A. Thomas,
   [Elements of Information Theory, 2nd ed.](https://www.wiley.com/en-us/Elements+of+Information+Theory%2C+2nd+Edition-p-9780471241959),
   Exercise 2.25，以及 David J. C. MacKay,
   [Information Theory, Inference, and Learning Algorithms](https://www.inference.org.uk/itprnn/book.pdf),
   Exercise 8.8。*
   :exlabel:`ex_mdl-mutual-information-synergy-conditioning-can-create`

1. [code] **来自 $f$-散度的数据处理。** 对把输入映射到随机输出的任意信道
   $\kappa$，以及输入的任意两个分布 $P$ 与 $Q$，输出分布满足：对每个 $f$-散度有
   $D_f(P\kappa\,\|\,Q\kappa)\le D_f(P\,\|\,Q)$
   （:numref:`subsec_mdl-f-div-data-processing`）。KL 散度与
   $\chi^2(P\|Q)=\sum_x p(x)^2/q(x)-1$ 都是其中之一。
    1. 设 $X\to Y\to Z$ 是马尔可夫链。取 $P=P_{X,Y}$、$Q=P_X\otimes P_Y$，以及把
       $(x,y)$ 映到 $(x,z)$（其中 $z\sim p(z\mid y)$）的信道 $\kappa$。证明
       $P\kappa=P_{X,Z}$ 与 $Q\kappa=P_X\otimes P_Z$，并得出结论
       $I(X;Z)\le I(X;Y)$。
    1. 本节的数据处理命题中，哪一部分是这条路线没有给出的？
    1. 对概率为 $0.1$ 与 $0.2$ 的串联两次翻转，计算每个联合表与其边缘乘积之间的
       KL 散度与 $\chi^2$ 散度，包括第二次翻转之前与之后。
    1. 证明对经翻转概率为 $\delta$ 的信道的公平输入，
       $\chi^2(P_{X,Y}\,\|\,P_X\otimes P_Y)=(1-2\delta)^2$，并用 (c) 中的数字
       验证。由此得出结论：再经过一次概率为 $\delta'$ 的翻转会把该散度乘以
       $(1-2\delta')^2$，此处即乘以 $0.36$。来自 (c) 的比值
       $I(X;Z)/I(X;Y)$ 是同一个因子吗？
   :exlabel:`ex_mdl-mutual-information-dpi-from-f-divergence`

1. **Fano 与逆问题。** ● Fano 不等式 :eqref:`eq_mdl-fano` 给出有 $k$ 个取值的标签
   $Y$ 的任何估计 $\hat Y = g(X)$ 的错误率下界。
    1. 设 $\hat Y(x) = \arg\max_y p(y \mid x)$ 为最可能的标签。证明其错误率满足
       $P_e \leq 1 - e^{-H(Y \mid X)}$。提示：用
       $\sum_y p(y \mid x)^2=\mathbb{E}[p(Y\mid X)\mid X=x]$ 给
       $\max_y p(y \mid x)$ 提供下界，然后对
       $\mathbb{E}[p(Y\mid X)]=\mathbb{E}\big[e^{\log p(Y\mid X)}\big]$ 应用一次
       Jensen 不等式。
    1. 一次观测 $X$ 关于均衡的 $10{,}000$ 类标签 $Y$ 携带 $I(X;Y) = 9$ nats。用
       :eqref:`eq_mdl-fano` 与 (a) 给最佳分类器的错误率夹出一个区间。不等式
       :eqref:`eq_mdl-fano` 关于 $P_e$ 没有闭式解，因此要数值求解。这个区间的宽度
       对“从互信息预测下游错误率”说明了什么？
   :exlabel:`ex_mdl-mutual-information-fano-converse`

1. **损失证书与 Fano。** 一个 $k=10$ 个均衡类别的分类器测试错误率
   $P_e=0.08$，测试损失 $L=0.30$ nats。
    1. Fano 不等式 :eqref:`eq_mdl-fano` 给出的 $I(X;Y)$ 是多少 nats？损失证书
       :eqref:`eq_mdl-info-certificate` 又给出多少？
    1. 对错误概率为 $P_e$ 的任意估计 $\hat Y=g(X)$，令模型 $q(y\mid x)$ 把概率
       $1-P_e$ 放在 $y=g(x)$ 上，并把 $P_e$ 均匀摊到其余 $k-1$ 个标签上。证明其
       交叉熵损失为 $H_b(P_e)+P_e\log(k-1)$，并得出结论：Fano 不等式正是这个模型
       的损失证书。它是 :numref:`subsec_mdl-loss-certificate` 中评估的四个模型里的
       哪一个？
    1. (a) 的分类器报告的损失比 (b) 由其决策构造的模型更小。它的置信度必须如何才能
       做到这一点？给出一对带二元标签的 $(X,Y)$ 和一个错误率为 $P_e$ 的模型，使其
       给出的证书严格多于 Fano 不等式。
   :exlabel:`ex_mdl-mutual-information-certificate-and-fano`

1. **二元信道。** ● 以 nats 为单位计算，使用二元熵 $H_b$。
    1. 一个 *Z 信道*让 $0$ 原样通过，并以概率 $\tfrac12$ 把 $1$ 变成 $0$。把
       $I(X;Y)=H(Y)-H(Y\mid X)$ 表示为 $a=P(X=1)$ 的函数，并证明它在 $a=\tfrac25$
       处最大，值为 $\ln\tfrac54$ nats。为什么最佳输入让不可靠符号的出现时间少于
       一半，又为什么不是从不发送？
    1. 一个特征取值 $\pm 1$，并经过率为 $\alpha$ 的 dropout：它以概率 $\alpha$ 被
       替换为 $0$，否则被重新缩放。证明这个*二元擦除信道*的容量为
       $(1 - \alpha)\ln2$ nats。
    1. 求出二元对称信道的翻转概率 $\delta$，使其容量与 $\alpha = 0.5$ 的 dropout
       相同。为什么被翻转的比特比被擦除的比特花费更多容量？
   :exlabel:`ex_mdl-information-theory-binary-channels`

1. **高斯信道。** 设 $Y=X+N$，噪声 $N\sim\mathcal N(0,\sigma_N^2)$ 独立于 $X$，且
   输入满足功率约束 $\mathbb{E}[X^2]\le P$。
    1. 证明对任何有密度的输入都有 $I(X;Y)=h(Y)-h(N)$。
    1. 在方差为 $s^2$ 的密度中，高斯分布的微分熵最大，为
       $\tfrac12\log(2\pi e s^2)$。用它证明
       $h(Y)\le\tfrac12\log\big(2\pi e(P+\sigma_N^2)\big)$，并得出结论：容量为
       $C=\tfrac12\log(1+P/\sigma_N^2)$，由高斯输入达到。
    1. 在信噪比 $P/\sigma_N^2=1,10,100$ 处求 $C$，分别以 nats 与 bits 表示。证明
       在高信噪比下，$P$ 每翻一倍约增加 $\tfrac12\ln2$ nats，即半比特。
    1. 扩散模型把数据的一个坐标 $X$（经缩放使 $\mathbb{E}[X^2]=1$）替换为
       $\sqrt{a}\,X+\sqrt{1-a}\,\epsilon$，其中 $0<a<1$，
       $\epsilon\sim\mathcal N(0,1)$ 独立。证明无论 $X$ 的分布如何，加噪后的坐标
       关于 $X$ 至多携带 $\tfrac12\log\frac{1}{1-a}$ nats，并在 $a=0.5$ 与
       $a=0.01$ 处求该界的值。对什么样的数据该界取到？
   :exlabel:`ex_mdl-mutual-information-gaussian-channel`

1. **变分自编码器的速率界。** 设 $X\sim\mathcal N(0,1)$，编码器为
   $Z=X+\sigma\epsilon$（如 :numref:`subsec_mdl-gaussian-bottleneck` 中那样），故
   $p(z\mid x)=\mathcal N(z;x,\sigma^2)$，先验为 $r=\mathcal N(0,1)$。使用
   $D_{\textrm{KL}}\big(\mathcal N(\mu,s^2)\,\|\,\mathcal N(0,1)\big)=\tfrac12(\mu^2+s^2-1-\log s^2)$。
    1. 计算 :eqref:`eq_mdl-vib-rate-bound` 的三项并验证恒等式。在 $\sigma=1$ 处，
       KL 惩罚把速率高估了多少 nats？
    1. 把编码重新缩放为 $Z'=Z/\sqrt{1+\sigma^2}$。证明 $I(X;Z')=I(X;Z)$，且此时
       界变为等式。
    1. 速率不依赖于编码的单位，而界依赖。对给定的编码器，哪个先验 $r$ 使界成为
       等式？因此，最小化 KL 惩罚除了降低速率之外，还对编码做了什么？
   :exlabel:`ex_mdl-mutual-information-vae-rate`

[讨论](https://d2l.discourse.group/t/36836)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §37.6]{.kicker}

互信息与信息瓶颈<br>**dependence · PMI · data processing · Fano's inequality · channel capacity · rate–distortion · IB**
:::
:::

::: {.slide title="为什么相关性错过了非线性依赖"}
[Motivation: Zero Correlation, High Information]{.kicker}

线性相关性 $\rho(X, Y) = \frac{\textrm{Cov}(X, Y)}{\sigma_X \sigma_Y}$ 只能检测直线关系。设 $X \sim \mathcal{N}(0, 1)$，带噪抛物线 $Y = X^2 + 0.3\epsilon$（$\epsilon \sim \mathcal{N}(0, 1)$）：

![](../img/mdl-it-mi-corr-vs-mi.svg){width=100%}

- 由于 $X^3$ 关于零对称，$\textrm{Cov}(X, Y) = \mathbb{E}[X^3] = 0$ $\implies$ $\rho(X, Y) = 0$，然而知道 $X$ 就把 $Y$ 确定到标准差 $0.3$ 之内，且共享 **$1.14\text{ nats}$**——多于 $\rho = 0.9$ 的二元高斯（$0.83\text{ nats}$）。
:::

::: {.slide title="翻转比特上的联合熵与条件熵"}
[Running Benchmark: Binary Symmetric Channel]{.kicker}

::: {.cols .vc}
::: {.col}
设 $X \in \{0, 1\}$ 是公平比特（$H(X) = \ln 2 \approx 0.693\text{ nats}$），以概率 $\delta = 0.1$ 翻转得到 $Y$：

$$p_{X,Y} = \begin{pmatrix} 0.45 & 0.05 \\ 0.05 & 0.45 \end{pmatrix}, \qquad H(X, Y) = H(X) + H(Y \mid X)$$

- **条件熵与联合熵：** 每行的 $H(Y \mid X = x) = H_b(0.1) = 0.325\text{ nats}$，故 $H(X, Y) = 0.693 + 0.325 = 1.018\text{ nats}$，而 $I(X; Y) = 0.693 - 0.325 = 0.368\text{ nats}$。
:::

::: {.col .fig}
@fig:ch37-info-bsc-flipped-bit
:::
:::
:::

::: {.slide title="互信息：独立性的 KL 散度"}
[Core Definition]{.kicker}

若 $X$ 与 $Y$ 相互独立，它们的联合分布将是边缘分布的乘积 $P_X \otimes P_Y$。**互信息**是从真实联合分布到独立乘积的 KL 散度：

$$I(X; Y) = D_{\textrm{KL}}\big(P_{X,Y} \,\|\, P_X \otimes P_Y\big) = \mathbb{E}_{(x, y) \sim P_{X,Y}}\!\left[\log\frac{p_{X,Y}(x, y)}{p_X(x)\,p_Y(y)}\right]$$

- **在翻转比特上的计算（$\delta = 0.1$）：** 独立乘积在每个单元格放入 $0.25$，故 $p_{X,Y}/(p_X p_Y)$ 在一致对角线上等于 $0.45/0.25 = 1.8$（权重 $0.9$），在非对角线上等于 $0.05/0.25 = 0.2$（权重 $0.1$）：
  $$I(X; Y) = 0.9\ln 1.8 + 0.1\ln 0.2 = 0.529 - 0.161 = 0.368\text{ nats} \approx 0.531\text{ bits}$$
- **条件 KL 视角（逐行）：** 由于 $\frac{p_{X,Y}(x, y)}{p_X(x)p_Y(y)} = \frac{p(y \mid x)}{p_Y(y)}$，$I(X; Y) = \mathbb{E}_{x \sim P_X}\big[D_{\textrm{KL}}(p(y \mid x) \,\|\, p_Y(y))\big]$ 度量观测 $x$ 把 $Y$ 从其边缘先验 $p_Y$ 推移了多远。
:::

::: {.slide title="对称性、非负性与熵的重叠"}
[Fundamental Identities]{.kicker}

互信息如何与单个熵、联合熵和条件熵相联系？

::: {.cols .vc}
::: {.col}
- **非负性与独立性：** 由 Gibbs 不等式，$I(X; Y) = I(Y; X) \ge 0$，且 $I(X; Y) = 0 \iff P_{X,Y} = P_X \otimes P_Y$（$X$ 与 $Y$ 独立）。
- **三种等价的熵分解：** 展开 $\log\frac{p(x,y)}{p(x)p(y)}$ 得：
  $$I(X; Y) = H(X) + H(Y) - H(X, Y)$$
  $$I(X; Y) = H(X) - H(X \mid Y) = H(Y) - H(Y \mid X)$$
- **不确定性的削减：** 在翻转比特上，观测 $X$ 把 $Y$ 的不确定性削减 $0.693 - 0.325 = 0.368\text{ nats}$。
:::

::: {.col .fig}
![](../img/mdl-it-mi-overlap.svg){width=100%}
:::
:::
:::

::: {.slide title="用代码验证离散互信息"}
[KL Form vs. Entropy Reduction]{.kicker}

在 $2 \times 2$ 翻转比特表上同时计算 KL 散度公式与条件熵削减 $H(Y) - H(Y \mid X)$，确认 $I(X; Y) = 0.3681\text{ nats}$（$0.531\text{ bits}$）：

@-mutual-information-joint-conditional[1-14]
:::

::: {.slide title="用代码验证离散互信息（续）"}
[KL Form vs. Entropy Reduction]{.kicker}

有了联合表和两个辅助函数，边缘分布给出 $H(Y \mid X)$，通往 $I(X; Y)$ 的两条路径吻合：

@mutual-information-joint-conditional[16-]
:::

::: {.slide title="二元高斯对的互信息"}
[Exact Closed Form in Continuous Space]{.kicker}

::: {.cols .vc}
::: {.col}
对相关系数 $\rho \in (-1, 1)$ 的二元高斯对 $(X, Y)$，以 $X$ 为条件把 $Y$ 的方差从 $\sigma_Y^2$ 削减到 $\sigma_Y^2(1 - \rho^2)$：

$$I(X; Y) = h(Y) - h(Y \mid X) = -\frac{1}{2}\log(1 - \rho^2)$$

- **未解释方差定律：** 只依赖于 $1 - \rho^2$（$\rho = 0$ 时 $0$ nats，$\rho = 0.9$ 时 $0.830$ nats，$\rho = 0.99$ 时 $1.959$ nats，$\rho \to \pm 1$ 时 $\infty$）。
:::

::: {.col .fig}
@fig:ch37-info-bivariate-gaussian-mi
:::
:::
:::

::: {.slide title="逐点互信息与搭配"}
[Local Attraction vs. Repulsion]{.kicker}

$I(X; Y)$ 对所有结果对取平均，而单个对 $(x, y)$ 的对数比就是**逐点互信息**：

$$\textrm{pmi}(x, y) = \log\frac{p_{X,Y}(x, y)}{p_X(x)\,p_Y(y)}, \qquad I(X; Y) = \mathbb{E}_{(x, y) \sim P_{X,Y}}\big[\textrm{pmi}(x, y)\big]$$

- 除以边缘频率 $p_X(x)p_Y(y)$ 把真正的词搭配（*new york*、*machine learning*）与仅仅因为各自常见而共现的词对（*the day*）区分开来：

@!mutual-information-pmi-corpus
:::

::: {.slide title="在带噪抛物线上评估非线性互信息"}
[1D Quadrature vs. Gaussian Upper Bound]{.kicker}

对 $X \sim \mathcal{N}(0, 1)$ 与 $Y = X^2 + 0.3\epsilon$（$\rho = 0$），以 $X = x$ 为条件后只剩加性高斯噪声 $0.3\epsilon$，故 $h(Y \mid X) = \tfrac12\ln(2\pi e \cdot 0.09) = 0.215\text{ nats}$，而 $p_Y(y)$ 的一维数值积分给出 $h(Y) = 1.356\text{ nats}$ 与 $I(X; Y) = 1.141\text{ nats}$：

@!mdl-mutual-information-mutual-information-as-nonlinear-correlation-1
:::

::: {.slide title="双射下的重参数化不变性"}
[Coordinate Independence]{.kicker}

与微分熵 $h(X)$（随单位平移）和线性相关性 $\rho(X, Y)$（在非线性拉伸下改变）不同，互信息在变量的任何可逆变换下不变：

$$I\big(\phi(X); \psi(Y)\big) = I(X; Y) \quad \text{for all bijections } \phi, \psi$$

- **为什么雅可比因子相消：** 对光滑双射 $\tilde{x} = \phi(x)$ 与 $\tilde{y} = \psi(y)$，联合密度按 $p_{\tilde{X},\tilde{Y}}(\tilde{x}, \tilde{y}) = p_{X,Y}(x, y)|\det D\phi(x)|^{-1}|\det D\psi(y)|^{-1}$ 变换，而边缘乘积 $p_{\tilde{X}}(\tilde{x})p_{\tilde{Y}}(\tilde{y})$ 获得完全相同的两个雅可比因子，它们在比值 $\frac{p_{\tilde{X},\tilde{Y}}}{p_{\tilde{X}}p_{\tilde{Y}}}$ 中相消。
- **$\rho = 0.9$ 高斯对上的具体演示：** 施加立方双射 $X \mapsto X^3$ 后，$I(X^3; Y) = I(X; Y) = 0.830\text{ nats}$ 完全不变，而线性相关性从 $\rho = 0.900$ 降到 $\frac{\mathbb{E}[X^3 Y]}{\sqrt{\textrm{Var}(X^3)\textrm{Var}(Y)}} = \frac{3\rho}{\sqrt{15}} = 0.697$。
:::

::: {.slide title="条件互信息与链式法则"}
[Three-Variable Decompositions]{.kicker}

一旦观测到第三个变量 $Z$，$X$ 与 $Y$ 还共享多少信息？

::: {.cols .vc}
::: {.col}
- **条件互信息：**
  $$I(X; Y \mid Z) = H(X \mid Z) - H(X \mid Y, Z) \ge 0$$
  它等于 $\mathbb{E}_z[D_{\textrm{KL}}(P_{X,Y\mid z} \| P_{X\mid z}\otimes P_{Y\mid z})]$，当且仅当 $X \perp Y \mid Z$ 时为零。
- **互信息的链式法则：**
  $$I(X; Y, Z) = I(X; Z) + I(X; Y \mid Z) = I(X; Y) + I(X; Z \mid Y)$$
- **串联的两次翻转（$\delta_1 = 0.1, \delta_2 = 0.2 \implies \delta = 0.26$）：** $I(X; Y, Z) = 0.368 = 0.120 + 0.248\text{ nats}$。
:::

::: {.col .fig}
![](../img/mdl-it-bsc-chain.svg){width=100%}
:::
:::
:::

::: {.slide title="数据处理不等式（DPI）"}
[Sequential Processing Cannot Create Information]{.kicker}

若 $Z$ 对 $(X, Y)$ 的依赖仅通过 $Y$ 实现（$p(z \mid x, y) = p(z \mid y)$，等价地 $I(X; Z \mid Y) = 0$），则三个变量构成**马尔可夫链** $X \to Y \to Z$。

::: {.d2l-note .rule}
**定理（数据处理不等式）：** 若 $X \to Y \to Z$ 是马尔可夫链，则
$$I(X; Z) \le I(X; Y)$$
当且仅当 $I(X; Y \mid Z) = 0$（即 $X \to Z \to Y$ 也是马尔可夫链）时取等号。
:::

- **链式法则的两行证明：** 用两种次序展开 $I(X; Y, Z)$：
  $$\begin{aligned} I(X; Z) + I(X; Y \mid Z) &= I(X; Y, Z) = I(X; Y) + \underbrace{I(X; Z \mid Y)}_{= 0 \text{ (Markov)}} \\ \implies I(X; Z) &= I(X; Y) - \underbrace{I(X; Y \mid Z)}_{\ge 0} \le I(X; Y) \quad \blacksquare \end{aligned}$$
- **充分统计量：** 等式 $I(X; T(Y)) = I(X; Y)$ 成立，当且仅当 $T(Y)$ 保留了 $Y$ 关于 $X$ 所揭示的一切（$p(x \mid y) = p(x \mid T(y))$，例如抛硬币序列中正面总数之于硬币偏差）。
:::

::: {.slide title="条件作用不是处理：XOR 的协同作用"}
[When Conditioning Increases MI]{.kicker}

不等式 $I(X; Y \mid Z) \le I(X; Y)$ 在马尔可夫链 $X \to Y \to Z$ 内成立，但一般并*不*成立。若 $X, Y$ 是独立的公平比特且 $Z = X \oplus Y$，观测 $Z$ 会把二者共享的信息从 $0$ 跳到 $\ln 2 = 0.693\text{ nats}$：

@!mutual-information-dpi-check
:::

::: {.slide title="深度网络层做什么：可用信息"}
[Interpreting DPI in Deep Learning]{.kicker}

::: {.cols .vc}
::: {.col}
沿着前馈网络 $Y \to X \to Z_1 \to Z_2 \to \cdots$，数据处理不等式保证：

$$I(Y; Z_\ell) \le \cdots \le I(Y; Z_1) \le I(Y; X)$$

- **为什么深度有帮助：** 隐藏层不能创造新的 Shannon 信息，但它们把同心流形解开（例如 $Z_1 = \|X\|_2^2 \in \{1, 4\}$），使得受限的线性读取 $\mathcal{V}$ 能提取全部 $\ln 2$ nats（**可用信息**）。
:::

::: {.col .fig}
@fig:ch37-info-dpi-usable-info
:::
:::
:::

::: {.slide title="Fano 不等式：预测需要信息"}
[Lower-Bounding Classification Error]{.kicker}

为了让*任何*分类器 $\hat{Y} = g(X) \in \{1, \ldots, k\}$ 达到错误概率 $P_e = \Pr(\hat{Y} \neq Y)$，输入 $X$ 必须携带多少关于 $k$ 类标签 $Y$ 的互信息 $I(X; Y)$？

::: {.d2l-note .rule}
**定理（Fano 不等式）：** 对任意 $k$ 类目标 $Y$ 和错误率为 $P_e = \Pr(\hat{Y} \neq Y)$ 的任意估计 $\hat{Y} = g(X) \in \{1, \ldots, k\}$，
$$H_b(P_e) + P_e \log(k - 1) \ge H(Y \mid X) = H(Y) - I(X; Y)$$
:::

- **编码直觉（修复 $\hat{Y}$）：** 要从 $\hat{Y}$ 重构 $Y$，我们发送 $H_b(P_e)$ nats 说明 $\hat{Y}$ 是否出错，再加上至多 $\log(k-1)$ nats，在它出错时（概率 $P_e$）指明其余 $k-1$ 个类别中哪个出现。

@!mutual-information-fano
:::

::: {.slide title="Fano 不等式的三步证明"}
[Error Indicator & Chain Rule]{.kicker}

令 $W = \mathbf{1}\{\hat{Y} \neq Y\} \in \{0, 1\}$ 为二元错误指示变量（$P(W = 1) = P_e$）。用两种次序展开条件熵 $H(W, Y \mid \hat{Y})$：

- **第 1 步（$W$ 是 $Y$ 与 $\hat{Y}$ 的确定函数）：**
  $$H(W, Y \mid \hat{Y}) = H(Y \mid \hat{Y}) + \underbrace{H(W \mid Y, \hat{Y})}_{= 0} = H(Y \mid \hat{Y})$$
- **第 2 步（先展开 $W$ 并分别界定两项）：**
  $$H(W, Y \mid \hat{Y}) = \underbrace{H(W \mid \hat{Y})}_{\le H(W) = H_b(P_e)} + \underbrace{H(Y \mid W, \hat{Y})}_{= (1-P_e)\cdot 0 + P_e H(Y \mid W=1, \hat{Y}) \le P_e \log(k-1)}$$
- **第 3 步（对 $Y \to X \to \hat{Y}$ 应用数据处理）：** 因为 $I(Y; \hat{Y}) \le I(Y; X)$，我们有 $H(Y \mid X) \le H(Y \mid \hat{Y}) \le H_b(P_e) + P_e \log(k - 1)$。$\blacksquare$
:::

::: {.slide title="测试损失证书：I(X; Y) ≥ H(Y) − L"}
[Barber–Agakov Variational Certificate]{.kicker}

Fano 不等式使用硬错误率 $P_e$，而任何带留出交叉熵损失 $L = \mathbb{E}_{(x,y) \sim P_{X,Y}}[-\log q(y \mid x)]$ 的概率预测器 $q(y \mid x)$ 都直接给出 $I(X; Y)$ 的下界：

$$I(X; Y) = H(Y) - H(Y \mid X) \ge H(Y) - L \quad \Big(\text{with gap } \mathbb{E}_x\big[D_{\textrm{KL}}(p(\cdot \mid x) \,\|\, q(\cdot \mid x))\big] \ge 0\Big)$$

@!mdl-mutual-information-fano-s-inequality-1
:::

::: {.slide title="Shannon 的两条曲线：容量与率–失真"}
[Extremizing Mutual Information]{.kicker}

通信与有损压缩的两个基本操作极限是互信息上的对偶极值问题：

![](../img/mdl-it-capacity-rd.svg){width=100%}

- **信道容量（左）：** 固定噪声信道 $p(y \mid x)$，对发送方的输入分布*最大化*：$C = \max_{p(x)} I(X; Y)$。
- **率–失真（右）：** 固定信源 $p(x)$，在失真预算 $D$ 下对有损编码器 $p(\hat{x} \mid x)$*最小化*：$R(D) = \inf_{p(\hat{x} \mid x): \mathbb{E}[d(X, \hat{X})] \le D} I(X; \hat{X})$。
:::

::: {.slide title="二元对称信道的容量"}
[Maximizing Over Input Distributions]{.kicker}

对以概率 $\delta \in [0, 1]$ 独立翻转每个传输比特的二元对称信道，$p(y \mid x)$ 的每一行熵为 $H_b(\delta)$，故 $I(X; Y) = H(Y) - H_b(\delta)$ 在 $Y$（从而 $X$）均匀（$\tfrac12, \tfrac12$）时最大：

$$C(\delta) = \max_{p(x)} I(X; Y) = \ln 2 - H_b(\delta)\text{ nats per channel use}$$

@!mdl-mutual-information-channel-capacity
:::

::: {.slide title="高斯率–失真：1 比特使 RMS 误差减半"}
[Minimizing Over Lossy Encoders]{.kicker}

对高斯信源 $X \sim \mathcal{N}(0, \sigma_X^2)$ 与平方误差失真 $\mathbb{E}[(X - \hat{X})^2] \le D < \sigma_X^2$，率–失真函数为：

$$R(D) = \frac{1}{2}\log\frac{\sigma_X^2}{D} \iff D(R) = \sigma_X^2 e^{-2R} \quad \text{(each extra bit } \ln 2\text{ nats cuts MSE by } 4\times\text{)}$$

- **下界证明：**
  $$\begin{aligned} I(X; \hat{X}) &= h(X) - h(X - \hat{X} \mid \hat{X}) \ge h(X) - h(X - \hat{X}) \\ &\ge \tfrac12\log(2\pi e\sigma_X^2) - \tfrac12\log(2\pi e D) = \tfrac12\log(\sigma_X^2/D). \end{aligned}$$
- **经由加性高斯信道达到该界：** 编码 $Z = X + \sigma\epsilon$ 并以后验均值 $\hat{X} = \mathbb{E}[X \mid Z] = \frac{\sigma_X^2}{\sigma_X^2 + \sigma^2}Z$ 重构：

@!mdl-mutual-information-rate-distortion
:::

::: {.slide title="作为率–失真问题的信息瓶颈"}
[Task-Relevant Representation Learning]{.kicker}

::: {.cols .vc}
::: {.col}
沿 $Y \to X \to Z$，**信息瓶颈**（Tishby et al., 1999）在压缩速率与保留的标签信息之间权衡：

$$\min_{p(z \mid x)}\; I(X; Z) - \beta\,I(Y; Z) \qquad (\beta > 0)$$

- **率–失真恒等式：** $I(Y; Z) = I(X; Y) - \mathbb{E}[D_{\textrm{KL}}(p(y \mid x) \| p(y \mid z))]$，且只要 $\beta \le 1$，编码器总会坍缩（$I(X; Z) = 0$）。
:::

::: {.col .fig}
@fig:ch37-info-ib-rate-distortion
:::
:::
:::

::: {.slide title="高斯瓶颈的闭式解"}
[Concave Frontier & Phase Transition]{.kicker}

对相关系数 $\rho = 0.9$（$I(X; Y) = 0.830\text{ nats}$）的二元高斯对与加性编码器 $Z = X + \sigma\epsilon$，记速率 $u = I(X; Z) = \tfrac12\log(1 + \sigma^{-2})$，即得精确的最优前沿：

::: {.cols .vc}
::: {.col}
- **凹的信息平面曲线：**
  $$I(Y; Z) = -\frac{1}{2}\log\Big(1 - \rho^2\big(1 - e^{-2u}\big)\Big)$$
- **$\beta_c = 1/\rho^2$ 处的相变：** 前沿以斜率 $\frac{dI(Y;Z)}{du}\big|_{u=0} = \rho^2 = 0.81$ 离开 $(0, 0)$。对所有 $\beta \le 1/\rho^2 \approx 1.235$，最优编码器**坍缩**（$u^* = 0$）。
- **$\beta > 1/\rho^2$ 的工作点：**
  $$u^* = \frac{1}{2}\log\frac{\rho^2(\beta - 1)}{1 - \rho^2}$$
:::

::: {.col .fig}
![](../img/mdl-it-ib-tradeoff.svg){width=100%}
:::
:::
:::

::: {.slide title="验证瓶颈相变与 VIB"}
[Grid Search & Variational Autoencoders]{.kicker}

在 $4{,}001$ 个噪声尺度 $\sigma$ 上的网格搜索确认了 $\beta = 1.20$ 时的坍缩与 $\beta = 1.25$ 时的开启：

@!mutual-information-ib-plane

- **变分信息瓶颈（VIB）与 VAE：** 当 $p(z)$ 未知时，用先验 $r(z) = \mathcal{N}(0, I)$ 替换它经由 $\mathbb{E}_x[D_{\textrm{KL}}(p(z \mid x) \| r(z))] = I(X; Z) + D_{\textrm{KL}}(p(z) \| r(z)) \ge I(X; Z)$ 给出速率的上界——这正是变分自编码器的 KL 正则项。
:::

::: {.slide title="概念自测：级联信道、容量与 IB"}
[Check Your Understanding]{.kicker}

完成以下三道题：

1. **串联的两条噪声线路：** 公平比特 $X$ 经过 $\delta_1 = 0.1$ 的翻转信道得到 $Y$，$Y$ 再经过独立的 $\delta_2 = 0.2$ 翻转信道得到 $Z$。$I(X; Y)$、$I(X; Z)$、$I(X; Z \mid Y)$ 与 $I(X; Y \mid Z)$ 各是多少？
2. **二元对称信道容量：** 为什么翻转概率 $\delta = 1.0$ 的 BSC 与无噪信道（$\delta = 0$）容量相同（$\ln 2\text{ nats}$），而 $\delta = 0.5$ 的容量为 $0$？
3. **高斯瓶颈的工作点：** 对 $\rho = 0.9$（$\rho^2 = 0.81$）的高斯对，计算权衡乘子 $\beta = 2$ 时的最优速率 $u^* = I(X; Z)^*$ 与保留的标签信息 $I(Y; Z)^*$。
:::

::: {.slide title="概念自测：级联信道、容量与 IB（续）"}
[Check Your Understanding]{.kicker}

::: {.d2l-note}
**答案：**

1. **级联翻转：** $I(X; Y) = \ln 2 - H_b(0.1) = 0.368\text{ nats}$。复合翻转概率为 $0.1(0.8) + 0.9(0.2) = 0.26$，故 $I(X; Z) = \ln 2 - H_b(0.26) = 0.120\text{ nats}$。由马尔可夫链 $X \to Y \to Z$，$I(X; Z \mid Y) = 0$，链式法则给出 $I(X; Y \mid Z) = 0.368 - 0.120 = 0.248\text{ nats}$。
2. **BSC 容量：** $C(\delta) = \ln 2 - H_b(\delta)$。在 $\delta = 1$ 处，每个比特都被确定性地翻转（$H_b(1) = 0$），接收者只需把它翻回来；在 $\delta = 0.5$ 处，输出是独立于输入的公平硬币（$H_b(0.5) = \ln 2 \implies C = 0$）。
3. **$\beta = 2$ 的高斯 IB：** 由于 $\beta = 2 > 1/0.81 = 1.235$，$u^* = \tfrac12\ln\frac{0.81(1)}{0.19} = 0.725\text{ nats}$，而 $I(Y; Z)^* = \tfrac12\ln\frac{1}{2(0.19)} = 0.484\text{ nats}$。
:::
:::

::: {.slide title="小结：互信息与瓶颈"}
[Key Takeaways]{.kicker}

| 概念 / 定理 | 数学公式 | 关键不变性 / 界 | 深度学习角色 |
|:--|:---|:---|:---|
| **互信息** | $I(X; Y) = D_{\textrm{KL}}(P_{X,Y} \| P_X \otimes P_Y)$ | $I(\phi(X); \psi(Y)) = I(X; Y)$ for bijections | 以 nats 度量任意非线性依赖 |
| **高斯互信息** | $I(X; Y) = -\tfrac12\log(1 - \rho^2)$ | 只依赖未解释方差 $1-\rho^2$ | 精确基准；$\rho \to \pm 1$ 时发散（$Y = X$） |
| **逐点互信息（PMI）** | $\textrm{pmi}(x, y) = \log\frac{p(x,y)}{p(x)p(y)}$ | $\mathbb{E}_{P_{X,Y}}[\textrm{pmi}] = I(X; Y)$; $\mathbb{E}_{P_X\otimes P_Y}[e^{\textrm{pmi}}] = 1$ | NLP 搭配排序；Word2Vec 与 InfoNCE 的最优判别器 |
| **数据处理（DPI）** | $X \to Y \to Z \implies I(X; Z) \le I(X; Y)$ | 差距为 $I(X; Y \mid Z) \ge 0$（充分统计量时为 0） | 层不能创造标签信息；只是让它线性可读 |
| **Fano 与损失证书** | $H_b(P_e) + P_e\log(k-1) \ge H(Y \mid X)$; $I \ge H(Y) - L$ | 对任何分类器 $\hat{Y} = g(X)$ 或模型 $q(y \mid x)$ 成立 | 从测试准确率或 NLL 认证最低输入信息 |
| **容量与率–失真** | $C = \max_{p(x)} I(X; Y)$; $R(D) = \min_{\mathbb{E}d \le D} I(X; \hat{X})$ | BSC: $\ln 2 - H_b(\delta)$；高斯 RD: $\tfrac12\log(\sigma_X^2/D)$ | 噪声信道与有损自编码器的基本极限 |
| **信息瓶颈** | $\min_{p(z\mid x)} I(X; Z) - \beta I(Y; Z)$ | $\beta \le 1/\rho^2$ 时高斯坍缩；VIB 速率 $\le \mathbb{E}[D_{\textrm{KL}}(p \| r)]$ | 任务相关的压缩；解释 VAE 的 KL 正则项 |
:::






