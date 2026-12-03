# 离散扩散
:label:`sec_diffusion-discrete`

前面各节的每个模型都依赖向连续向量添加高斯噪声：$\mathbb{R}^2$ 中的点、像素强度或自编码器潜变量。诸如文本词元、源代码或量化图像词元之类的离散序列，无法用小的加性实数来扰动。自回归模型（:numref:`sec_gpt`）需要从左至右经过 $L$ 次顺序前向传播生成 $L$ 个词元，而离散扩散模型每次网络求值可以并行生成多个词元，并享有双向上下文。

为了在有限词表上定义扩散，:citet:`Hoogeboom.Nielsen.Jaini.ea.2021` 与 :citet:`Austin.Johnson.Ho.ea.2021` 用由转移矩阵 $\mathbf{Q}_t$ 控制的离散状态马尔可夫链取代了高斯扰动。在文本和离散编码上，最有效的破坏过程是*吸收（掩码）核*，它以独立方式把词元替换为掩码符号 $[\textrm{M}]$，直到序列被完全抹去。在这条吸收链下，:numref:`sec_diffusion-design-space` 的变分下界简化为一个带权重的掩码交叉熵目标 :cite:`Sahoo.Arriola.Schiff.ea.2024,Shi.Han.Wang.ea.2024`。本节推导吸收马尔可夫链及其变分界，在三峰混合的二词元量化版本和二值 Fashion-MNIST 图像上分析并行解掩多个词元所带来的独立性误差，并把掩码扩散与自回归模型及掩码语言模型联系起来（:numref:`sec_transformer` 与 :numref:`sec_gpt`）。

```{.python .input #discrete-diffusion}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #discrete-diffusion}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #discrete-diffusion-1}
%%tab pytorch, jax
from scipy.special import ndtr, xlogy
```

```{.python .input #discrete-diffusion-2}
%%tab pytorch
torch.set_float32_matmul_precision('high')  # tf32 matmuls on tensor cores
```

## 破坏词元

我们期望词元的前向过程具备 :numref:`sec_diffusion-gaussian-paths` 中高斯链
所提供的性质：闭式形式的边际分布与后验分布，
以及一个不携带关于数据任何信息的
终态。

### 转移矩阵

首先换一下记号。为了与离散扩散的论文保持一致，
$t = 1, \ldots, T$ 现在是计数步数的整数，即高斯链中 $k$
所扮演的角色。网络接收到的仍是 $t/T$，也就是本书
时钟上的时间。

设词元取 $K$ 个值之一，写作独热行向量
$\mathbf{x} \in \{0, 1\}^K$。对词元施加噪声就是随机改变它的
取值，由*转移矩阵* $\mathbf{Q}_t \in [0, 1]^{K \times K}$ 给出，
其各行之和为一：$[\mathbf{Q}_t]_{ij}$ 是在第 $t$ 步从
取值 $i$ 转移到取值 $j$ 的概率。这些正是
马尔可夫链蒙特卡洛（:numref:`sec_mdl-bayes-mcmc`）中的
行随机矩阵：分布是行向量，从右侧乘以
$\mathbf{Q}_t$。因此

$$
q(\mathbf{x}_t \mid \mathbf{x}_{t-1}) = \mathrm{Cat}(\mathbf{x}_t;\ \mathbf{x}_{t-1} \mathbf{Q}_t),
$$
:eqlabel:`eq_diffusion-discrete-forward`

其中 $\mathrm{Cat}(\mathbf{x}; \mathbf{p})$ 是以 $\mathbf{p}$ 为
概率向量的分类分布，这里取 $\mathbf{Q}_t$ 中由当前值选中的那一行。
长度为 $L$ 的词元序列，是在每个位置上独立运行该链来破坏的。
两次转移复合就是矩阵相乘，因此对 $t$ 归纳可得，
经过 $t$ 步之后的边际分布
为

$$
q(\mathbf{x}_t \mid \mathbf{x}_0) = \mathrm{Cat}(\mathbf{x}_t;\ \mathbf{x}_0 \bar{\mathbf{Q}}_t),
\qquad \bar{\mathbf{Q}}_t = \mathbf{Q}_1 \mathbf{Q}_2 \cdots \mathbf{Q}_t.
$$
:eqlabel:`eq_diffusion-discrete-marginal`

已知单步的两端时，该步的后验分布由贝叶斯公式
与马尔可夫性质得出，

$$
\begin{aligned}
q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0)
&= \frac{q(\mathbf{x}_t \mid \mathbf{x}_{t-1})\, q(\mathbf{x}_{t-1} \mid \mathbf{x}_0)}{q(\mathbf{x}_t \mid \mathbf{x}_0)} \\
&= \mathrm{Cat}\!\left(\mathbf{x}_{t-1};\ \frac{\mathbf{x}_t \mathbf{Q}_t^\top \odot \mathbf{x}_0 \bar{\mathbf{Q}}_{t-1}}{\mathbf{x}_0 \bar{\mathbf{Q}}_t \mathbf{x}_t^\top}\right),
\end{aligned}
$$
:eqlabel:`eq_diffusion-discrete-posterior`

其中 $\odot$ 表示逐元素乘积：每个可能的前驱
都按它在给定起点时的概率以及它导致观测到的
$\mathbf{x}_t$ 的概率加权。

每一步以概率 $0.1$ 翻转的二值词元可以展示后验的作用。
这里
$\mathbf{Q}_1 = \mathbf{Q}_2 = \left(\begin{smallmatrix} 0.9 & 0.1 \\ 0.1 & 0.9 \end{smallmatrix}\right)$.
从第一个取值 $\mathbf{x}_0 = (1, 0)$ 出发，假设两步之后
该词元显示第二个取值 $\mathbf{x}_2 = (0, 1)$。
这发生的概率为 $0.9 \cdot 0.1 + 0.1 \cdot 0.9 = 0.18$，也就是
分母。对于中间状态，
$\mathbf{x}_2 \mathbf{Q}_2^\top = (0.1, 0.9)$ 与
$\mathbf{x}_0 \bar{\mathbf{Q}}_1 = (0.9, 0.1)$。它们的逐元素乘积
为 $(0.09, 0.09)$，除以 $0.18$ 得到 $(1/2, 1/2)$。该词元
翻转了一次，而在已知两端的情况下，这次翻转发生在
第一步或第二步的可能性相同。

### 吸收核

变分界需要 $\bar{\mathbf{Q}}_t$ 的闭式形式，采样器则需要一个
已知的起始状态。:citet:`Austin.Johnson.Ho.ea.2021` 的*吸收核*
同时提供了这两者。它把词表扩大一个取值，即*掩码* $[\textrm{M}]$，
并在第 $t$ 步以概率 $\beta_t$ 把每个词元移到该取值；
已被掩码的词元保持掩码状态：

$$
\mathbf{Q}_t = (1 - \beta_t)\, \mathbf{I} + \beta_t\, \mathbf{1} \mathbf{e}_{\textrm{M}}^\top,
$$
:eqlabel:`eq_diffusion-absorbing-kernel`

其中 $\mathbf{1}$ 是全 1 列向量，$\mathbf{e}_{\textrm{M}}$ 是掩码的
独热列向量，因此 $\mathbf{1} \mathbf{e}_{\textrm{M}}^\top$ 的每一行
都把全部概率质量放在掩码上。

这类矩阵的乘积会塌缩。记
$\mathbf{P} = \mathbf{1} \mathbf{e}_{\textrm{M}}^\top$。由于
$\mathbf{e}_{\textrm{M}}^\top \mathbf{1} = 1$，有
$\mathbf{P}^2 = \mathbf{P}$，因此
$(a\mathbf{I} + b\mathbf{P})(c\mathbf{I} + d\mathbf{P}) = ac\, \mathbf{I} + (ad + bc + bd)\, \mathbf{P}$.
当 $a + b = c + d = 1$ 时，第二个系数等于 $1 - ac$，于是
$\mathbf{I}$ 的系数沿链相乘。令
$\bar{\alpha}_t = \prod_{s \leq t} (1 - \beta_s)$，这与
:numref:`sec_diffusion-gaussian-paths` 中高斯链的乘积相同。
在那里它是干净点权重的平方；这里它有更直接的含义，
即词元经过 $t$ 步而未被掩码的概率。于是

$$
\bar{\mathbf{Q}}_t = \bar{\alpha}_t\, \mathbf{I} + (1 - \bar{\alpha}_t)\, \mathbf{1}\mathbf{e}_{\textrm{M}}^\top.
$$
:eqlabel:`eq_diffusion-discrete-qbar`

这条链从不把一个词元混淆为另一个；它只会擦除。
满足 $\bar{\alpha}_T = 0$ 的调度终止于完全掩码的序列
（:numref:`fig_diffusion-masking`），它不携带关于数据的
任何信息，正如高斯链终止于纯噪声。另一种常见选择是*均匀核*，
它从词表中均匀重采样一个词元
:cite:`Hoogeboom.Nielsen.Jaini.ea.2021`（练习
:exref:`ex_discrete-diffusion-uniform-kernel`）。

![吸收链作用在九个词元上。前向过程中，每个词元在每一步以概率 $\beta_t$ 被独立替换为掩码（画成 ?）并保持掩码；经过 $T$ 步后所有词元都被掩码。反向过程中，模型从部分掩码的序列预测被掩码的词元，已揭示的词元不再改变。](../img/mdl-diffusion-masking.svg)
:label:`fig_diffusion-masking`

从现在起我们使用吸收核。在 Austin 等人的比较中，它在文本上
给出了最好的似然，而且它的后验简单得不能再简单。
但它也有取舍。反向时这条链只做揭示，因此采样器一旦写出
一个词元就不可更改，正如从左到右的模型那样。
会对词元重采样的链（如均匀核），以及会把已揭示词元再次掩码的
采样器（如 ReMDM :cite:`Wang.Schiff.Sahoo.ea.2025`），
则可以修正早期的错误
（:numref:`sec_diffusion-further-reading`）。

## 掩码界

要训练反向链，我们需要一个损失函数，而
:numref:`sec_diffusion-design-space` 的变分界正好提供一个。

### 同一个界，不同的目标

反向模型是一条马尔可夫链
$p_{\boldsymbol{\theta}}(\mathbf{x}_{t-1} \mid \mathbf{x}_t)$，从全掩码
序列出发。:numref:`sec_diffusion-design-space` 将这样一条链的
负对数似然界定为

$$
\begin{aligned}
-\log p_{\boldsymbol{\theta}}(\mathbf{x}_0) \leq L_{\textrm{VLB}}
&= D_{\textrm{KL}}\big(q(\mathbf{x}_T \mid \mathbf{x}_0)\, \|\, p(\mathbf{x}_T)\big) \\
&\quad + \sum_{t=2}^{T} \mathbb{E}_q\Big[D_{\textrm{KL}}\big(q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0)\, \|\, p_{\boldsymbol{\theta}}(\mathbf{x}_{t-1} \mid \mathbf{x}_t)\big)\Big] \\
&\quad + \mathbb{E}_q\big[-\log p_{\boldsymbol{\theta}}(\mathbf{x}_0 \mid \mathbf{x}_1)\big].
\end{aligned}
$$

这就是 :numref:`sec_mdl-latent-em-elbo` 中证据下界的相反数，
其中前向链充当变分分布。它的推导只用到马尔可夫性质与
贝叶斯公式，因此原封不动地对词元也成立。

变化的是目标。对于高斯噪声，网络预测的是噪声、速度或干净点，
它们都是某个后验均值 $\mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$ 的
仿射函数（:numref:`sec_diffusion-denoising`）。对于独热词元，
该后验均值是干净词元可能取值的概率向量，
因此预测这一分布就是本章开篇那个去噪器的
离散形式。
按照
:citet:`Austin.Johnson.Ho.ea.2021`，网络对每个位置
$i$ 输出一个分布
$p_{\boldsymbol{\theta}}(\mathbf{x}_0^i \mid \mathbf{x}_t)$，给出在整条被破坏序列条件下
干净取值的概率；反向转移则把真实后验在该预测上
取平均，

$$
p_{\boldsymbol{\theta}}(\mathbf{x}_{t-1} \mid \mathbf{x}_t)
= \sum_{\hat{\mathbf{x}}_0} q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \hat{\mathbf{x}}_0)\, p_{\boldsymbol{\theta}}(\hat{\mathbf{x}}_0 \mid \mathbf{x}_t),
$$
:eqlabel:`eq_diffusion-x0-parameterization`

逐位置地进行，其中未掩码位置上的预测
取为观测到的词元。对于单个词元，完美的预测使
它成为真实的反向转移（练习
:exref:`ex_discrete-diffusion-two-forms`a）。对序列而言，它在
一个方面有所欠缺：同一步中恢复的位置彼此独立抽取，
而真实的反向转移则联合抽取它们。
本节大半内容都在讨论这一欠缺的代价。

### 吸收链的后验

**命题（吸收链的后验）。** *在 $\beta_1 > 0$ 的吸收核下，
对每个 $t \geq 1$ 都有 $\bar{\alpha}_t < 1$。考虑一个干净值为
$\mathbf{x}_0 \neq [\textrm{M}]$ 的位置。若 $\mathbf{x}_t = \mathbf{x}_0$，
则 $\mathbf{x}_{t-1} = \mathbf{x}_0$ 的概率为 1。若 $\mathbf{x}_t = [\textrm{M}]$，
则*

$$
\begin{aligned}
q(\mathbf{x}_{t-1} = \mathbf{x}_0 \mid \mathbf{x}_t = [\textrm{M}], \mathbf{x}_0) &= \frac{\bar{\alpha}_{t-1} - \bar{\alpha}_t}{1 - \bar{\alpha}_t}, \\
q(\mathbf{x}_{t-1} = [\textrm{M}] \mid \mathbf{x}_t = [\textrm{M}], \mathbf{x}_0) &= \frac{1 - \bar{\alpha}_{t-1}}{1 - \bar{\alpha}_t},
\end{aligned}
$$
:eqlabel:`eq_diffusion-masked-posterior`

*其他任何取值都不具有正概率。*

**证明。** 用 :eqref:`eq_diffusion-absorbing-kernel` 和
:eqref:`eq_diffusion-discrete-qbar` 代入 :eqref:`eq_diffusion-discrete-posterior`。
向量 $\mathbf{x}_0 \bar{\mathbf{Q}}_{t-1}$ 在 $\mathbf{x}_0$ 上
赋予质量 $\bar{\alpha}_{t-1}$，在掩码上赋予 $1 - \bar{\alpha}_{t-1}$，
因此只有这两个前驱是可能的。若 $\mathbf{x}_t = \mathbf{x}_0$，
向量 $\mathbf{x}_t \mathbf{Q}_t^\top$ 在 $\mathbf{x}_0$ 处
的项为 $1 - \beta_t$，在掩码处的项为 $0$，因为掩码
永远不会变回词元，此时后验是点质量。若
$\mathbf{x}_t = [\textrm{M}]$，两项分别是 $\mathbf{x}_0$ 处的 $\beta_t$
和掩码处的 $1$，故未归一化的后验在 $\mathbf{x}_0$ 上为
$\bar{\alpha}_{t-1}\beta_t$，在掩码上为 $1 - \bar{\alpha}_{t-1}$。
二者之和 $1 - \bar{\alpha}_{t-1}(1 - \beta_t) = 1 - \bar{\alpha}_t$
就是分母 $q(\mathbf{x}_t = [\textrm{M}] \mid \mathbf{x}_0)$，
而分子为
$\bar{\alpha}_{t-1}\beta_t = \bar{\alpha}_{t-1} - \bar{\alpha}_t$.
$\blacksquare$

往回一步时，被掩码的词元要么保持掩码，要么恢复为干净
取值。因此反向模型 :eqref:`eq_diffusion-x0-parameterization`
复制 $\mathbf{x}_t$ 中未掩码的位置，并以恢复的概率
独立地把每个被掩码的位置替换为从
$p_{\boldsymbol{\theta}}(\mathbf{x}_0^i \mid \mathbf{x}_t)$ 中
抽取的样本。

### 带权重的交叉熵
:label:`subsec_diffusion-masked-ce`

反向模型复制可见的部分、只填充掩码，因此界中只有被掩码的位置
会产生代价。:citet:`Sahoo.Arriola.Schiff.ea.2024` 与
:citet:`Shi.Han.Wang.ea.2024` 以这种形式给出了下一个结论，
它是本节的核心：这些位置付出的代价
就是交叉熵。

**命题（掩码扩散界）。** *对于满足 $\bar{\alpha}_0 = 1$、
$\bar{\alpha}_t < 1$（$t \geq 1$）且 $\bar{\alpha}_T = 0$ 的吸收核，
以及上述反向模型，*

$$
\begin{aligned}
L_{\textrm{VLB}}
&= \sum_{t=1}^{T} \frac{\bar{\alpha}_{t-1} - \bar{\alpha}_t}{1 - \bar{\alpha}_t}\;
\mathbb{E}_{q(\mathbf{x}_t \mid \mathbf{x}_0)}\Big[ \sum_{i \,:\, \mathbf{x}_t^i = [\textrm{M}]} -\log p_{\boldsymbol{\theta}}(\mathbf{x}_0^i \mid \mathbf{x}_t) \Big].
\end{aligned}
$$
:eqlabel:`eq_diffusion-masked-loss`

**证明。** 先验项消失：$\bar{\alpha}_T = 0$ 使
$q(\mathbf{x}_T \mid \mathbf{x}_0)$ 成为全掩码序列上的点质量，
而这也正是 $p(\mathbf{x}_T)$。
$q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0)$ 与
$p_{\boldsymbol{\theta}}(\mathbf{x}_{t-1} \mid \mathbf{x}_t)$ 都按位置
分解，因此每个散度都是各位置散度之和。
在未掩码的位置，两者都是同一个点质量，散度为零。
在被掩码的位置，记
$w_t = (\bar{\alpha}_{t-1} - \bar{\alpha}_t) / (1 - \bar{\alpha}_t)$。
真实后验把 $1 - w_t$ 放在掩码上、$w_t$ 放在 $\mathbf{x}_0^i$ 上；
模型把 $1 - w_t$ 放在掩码上，把
$w_t\, p_{\boldsymbol{\theta}}(\cdot \mid \mathbf{x}_t)$ 放在词元上；
因此

$$
\begin{aligned}
D_{\textrm{KL}}
&= (1 - w_t) \log \frac{1 - w_t}{1 - w_t}
+ w_t \log \frac{w_t}{w_t\, p_{\boldsymbol{\theta}}(\mathbf{x}_0^i \mid \mathbf{x}_t)} \\
&= -w_t \log p_{\boldsymbol{\theta}}(\mathbf{x}_0^i \mid \mathbf{x}_t).
\end{aligned}
$$

这涵盖了 $t = 2, \ldots, T$。重构项是
$\mathbb{E}[-\log p_{\boldsymbol{\theta}}(\mathbf{x}_0 \mid \mathbf{x}_1)]$。
由于 $w_1 = (1 - \bar{\alpha}_1)/(1 - \bar{\alpha}_1) = 1$，模型
把第 $1$ 步被掩码的每个位置替换为从
$p_{\boldsymbol{\theta}}(\cdot \mid \mathbf{x}_1)$ 中抽取的样本，其余位置照抄，
因此该项等于被掩码位置上
$-\log p_{\boldsymbol{\theta}}(\mathbf{x}_0^i \mid \mathbf{x}_1)$ 的和，
也就是求和式中的 $t = 1$ 项。$\blacksquare$

这就是掩码语言模型的损失，只是有两点变化：掩码率不再固定
在一个取值，而是覆盖从全不掩到全掩的所有等级，
且每个等级各有自己的权重。除以
$\log 2$ 和词元数后，该界就是每词元比特数的码长
（:numref:`sec_mdl-coding-compression`），也就是我们在图像上
读取它时所用的单位。

在*线性调度* $\bar{\alpha}_t = 1 - t/T$ 下，第 $t$ 步有 $t/T$
比例的词元被掩码，且 $w_t = (1/T)/(t/T) = 1/t$。
在高度掩码序列上的错误，比在轻度掩码序列上同样的错误
权重更低。由于被掩码位置的数量与 $t$ 成正比，
每一步都承载相同的期望加权掩码位置数，
对 $L$ 个词元为 $L/T$；各步的区别只在于
它们的掩码词元有多难预测。

这个和也是一个黎曼和。记 $\ell(\mathbf{x}_0, \mathbf{x})$
为 $\mathbf{x}$ 在掩码位置上的交叉熵，
即 :eqref:`eq_diffusion-masked-loss` 的内层求和；令 $T \to \infty$，
并令 $\bar{\alpha}_t = \bar{\alpha}(t/T)$，其中 $\bar{\alpha}$ 是本书时钟上
的递减函数，时刻 $0$ 为数据，
时刻 $1$ 为全掩码序列。
由于 $t$ 现在计数步数，我们用 $\tau = t/T$ 表示时间。于是
$w_t \approx -\bar{\alpha}'(\tau)/(T(1 - \bar{\alpha}(\tau)))$。其中因子
$1/T$ 就是一步的宽度 $d\tau$，因此该界趋于

$$
\int_0^1 \frac{-\bar{\alpha}'(\tau)}{1 - \bar{\alpha}(\tau)}\, \mathbb{E}\big[\ell(\mathbf{x}_0, \mathbf{x}_\tau)\big]\, d\tau .
$$

现在代入掩码概率 $u = 1 - \bar{\alpha}(\tau)$（本节中
$u$ 是概率，不是速度）。由于
$du = -\bar{\alpha}'(\tau)\, d\tau$，积分变为

$$
\int_0^1 \frac{1}{u}\, \mathbb{E}_u\big[\ell(\mathbf{x}_0, \mathbf{x})\big]\, du,
$$

其中 $\mathbb{E}_u$ 表示以概率 $u$
独立地掩码每个词元。对于一个被告知掩码概率
而非时间的网络，该极限不依赖于调度，
这是高斯界调度不变性的离散对应
（:numref:`sec_diffusion-design-space`）
:cite:`Kingma.Salimans.Poole.ea.2021`。

事实上，最好的网络两者都不需要。哪些位置被掩码，
是由从不查看词元的抛硬币决定的。一旦输入表明
哪些位置被掩码、其他位置是什么，时间对于被隐藏的词元
就不再提供任何信息。被掩码位置上的最佳预测，
即给定可见词元后该词元的条件分布，因此完全
不依赖时间 :cite:`Ou.Nie.Xue.ea.2025`（练习
:exref:`ex_discrete-diffusion-time-agnostic`）。

近期论文的读者会以另一种形式遇到这个极限：一条
*连续时间马尔可夫链*，它以速率
$-\bar{\alpha}'(\tau)/\bar{\alpha}(\tau)$
掩码每个尚存的词元 :cite:`Campbell.Benton.DeBortoli.ea.2022`，
反向过程则借助仅相差一个词元的两条序列之间的概率比
:cite:`Lou.Meng.Ermon.2024`。对吸收核而言，这样的比值是
时间的已知函数乘以我们网络预测的干净条件分布
:cite:`Ou.Nie.Xue.ea.2025`，因此两种视角训练的是同一个对象。

函数 `masked_loss` 在给定调度 `alpha_bar`（即
$\bar{\alpha}_0, \ldots, \bar{\alpha}_T$）和掩码索引 `mask_id` 时，
每条序列只抽取一个步 $t$ 来估计该界；
因子 $T$ 使均匀抽取的一步对步数之和无偏。
求和覆盖第一个轴之后的所有轴，因此词元对和图像
共用这个函数。我们的网络仍接收 $t/T$，以保持本章的接口；
练习 :exref:`ex_discrete-diffusion-time-agnostic`
衡量训练好的词元对模型实际上有多么少地使用它。

```{.python .input #discrete-diffusion-a-weighted-cross-entropy}
%%tab pytorch
def masked_loss(model, x0, t, alpha_bar, mask_id):
    """One-draw estimate of the masked bound per sequence, in nats."""
    T = len(alpha_bar) - 1
    shape = (-1,) + (1,) * (x0.dim() - 1)      # broadcast over positions
    masked = (torch.rand(x0.shape, device=x0.device)
              < (1 - alpha_bar[t]).view(shape))  # with prob. 1 - abar_t
    logits = model(torch.where(masked, mask_id, x0), t / T)
    nll = -torch.log_softmax(logits, -1).gather(-1, x0[..., None])[..., 0]
    w = (alpha_bar[t - 1] - alpha_bar[t]) / (1 - alpha_bar[t])  # 1/t if linear
    return (T * w.view(shape) * nll * masked).flatten(1).sum(1)
```

```{.python .input #discrete-diffusion-a-weighted-cross-entropy}
%%tab jax
def masked_loss(model, x0, t, alpha_bar, mask_id, key):
    """One-draw estimate of the masked bound per sequence, in nats."""
    T = len(alpha_bar) - 1
    shape = (-1,) + (1,) * (x0.ndim - 1)       # broadcast over positions
    masked = (jax.random.uniform(key, x0.shape)
              < (1 - alpha_bar[t]).reshape(shape))  # with prob. 1 - abar_t
    logits = model(jnp.where(masked, mask_id, x0), t / T)
    nll = -jnp.take_along_axis(jax.nn.log_softmax(logits), x0[..., None],
                               -1)[..., 0]
    w = (alpha_bar[t - 1] - alpha_bar[t]) / (1 - alpha_bar[t])  # 1/t if linear
    return (T * w.reshape(shape) * nll * masked).reshape(len(x0), -1).sum(1)
```

## 通过解掩采样

训练好的网络在每个被掩码位置给出分布。
生成时必须决定填充哪些位置，以及何时填充。

### 并行揭示与独立性误差

生成从全掩码序列开始。在第 $t$ 步，一次前向传播
在每个被掩码位置产出 $p_{\boldsymbol{\theta}}(\cdot \mid \mathbf{x}_t)$；
每个被掩码位置抽取一个候选词元，并以概率 $w_t$ 接受它。
和 :numref:`sec_diffusion-samplers` 中的高斯采样器一样，
我们不愿花费 $T$ 次网络求值，于是选取层级
$T = t_0 > t_1 > \cdots > t_S = 0$ 并在它们之间跳跃。
跳过层级就是复合核，而由上面的塌缩可知，吸收核的乘积
仍是吸收核。因此这条较粗的链在其各层级上具有
:eqref:`eq_diffusion-discrete-qbar` 的边际分布，上述命题
原封不动地适用于它：函数 `unmask` 从 $t_k$ 跳到 $t_{k+1}$，
揭示每个被掩码的词元，
所用概率为
$(\bar{\alpha}_{t_{k+1}} - \bar{\alpha}_{t_k}) / (1 - \bar{\alpha}_{t_k})$.

揭示决策从不查看网络，因此可以预先知道每个词元
何时出现。保持掩码的概率
$(1 - \bar{\alpha}_{t_{k+1}})/(1 - \bar{\alpha}_{t_k})$ 沿各次跳跃相乘后
连锁相消：词元在层级 $t_k$ 上仍被掩码的概率为
$1 - \bar{\alpha}_{t_k}$，与前向链一致。因此它在跳跃 $k$
（$k = 0, \ldots, S - 1$）中被揭示的概率为
（即
$\Delta_k = \bar{\alpha}_{t_{k+1}} - \bar{\alpha}_{t_k}$，与其他位置
相互独立。

```{.python .input #discrete-diffusion-parallel-reveals-and-the-independence-error}
%%tab pytorch
@torch.inference_mode()
def unmask(model, shape, steps, alpha_bar, mask_id):
    """Reveal tokens from the all-mask state in `steps` jumps."""
    T = len(alpha_bar) - 1
    levels = torch.linspace(T, 0, steps + 1).round().long().tolist()
    z = torch.full(shape, mask_id, device=alpha_bar.device)
    for t, s in zip(levels[:-1], levels[1:]):
        logits = model(z, torch.full(shape[:1], t / T, device=z.device))
        draw = torch.distributions.Categorical(logits=logits).sample()
        p = (alpha_bar[s] - alpha_bar[t]) / (1 - alpha_bar[t])  # reveal prob.
        reveal = (z == mask_id) & (torch.rand(shape, device=z.device) < p)
        z = torch.where(reveal, draw, z)
    return z
```

```{.python .input #discrete-diffusion-parallel-reveals-and-the-independence-error}
%%tab jax
@nnx.jit
def reveal(model, z, t, s, alpha_bar, mask_id, key):
    """One jump of the sampler, from level t down to level s."""
    T, (k1, k2) = len(alpha_bar) - 1, jax.random.split(key)
    draw = jax.random.categorical(k1, model(z, jnp.full(z.shape[:1], t / T)))
    p = (alpha_bar[s] - alpha_bar[t]) / (1 - alpha_bar[t])  # reveal prob.
    accept = (z == mask_id) & (jax.random.uniform(k2, z.shape) < p)
    return jnp.where(accept, draw, z)

def unmask(model, shape, steps, alpha_bar, mask_id, key):
    """Reveal tokens from the all-mask state in `steps` jumps."""
    T = len(alpha_bar) - 1
    levels = [round(l) for l in np.linspace(T, 0, steps + 1)]
    z = jnp.full(shape, mask_id)
    for t, s, k in zip(levels[:-1], levels[1:], jax.random.split(key, steps)):
        z = reveal(model, z, t, s, alpha_bar, mask_id, k)
    return z
```

网络的预测是各位置上的乘积。因此在同一次跳跃中揭示的词元
彼此独立抽取，各自服从自己预测的分布；
而在不同跳跃中揭示的词元则依次抽取，
每个都以已经揭示的词元为条件。这种独立性代价几何？
让我们从它可能产生代价的最小情形开始：
两个词元。

本章贯穿始终的例子提供了它们。那是平面上的三高斯混合，
均值为 $(-2.5, -1.5)$、$(2.5, -1.5)$ 和
$(0, 2.5)$，权重为 $0.5$、$0.3$ 和 $0.2$，标准差为 $0.5$
（:numref:`sec_diffusion-denoising`）。把平面量化为 $[-5, 5]^2$ 上的
$32 \times 32$ 网格后，每个样本变成一对
词元，即其所在单元格沿两个轴的索引。词元对的表格 $p$
有三个团块，每个模式一个。它的边际 $p^1$ 和 $p^2$
在第一根轴上有三个峰，在第二根轴上只有两个，因为
两个模式共享同一高度。边际的乘积 $p^1 \otimes p^2$
独立抽取两个词元，并在一个边际的峰与另一个边际的峰
每次相交处产生一个团块：共六个团块，其中三个
位于没有数据的地方。

现在取一个*精确*网络，它在每个被掩码位置的预测
就是给定未掩码词元后该词元的真实条件分布。在线性调度下取 $S$
次等间隔跳跃时，每次跳跃都有 $\Delta_k = 1/S$，
因此两个词元在同一次跳跃中被揭示的概率为
$S \cdot (1/S)^2 = 1/S$，此时该词元对来自
$p^1 \otimes p^2$。否则，一个词元从边际抽取，另一个稍后
从条件分布抽取，词元对来自 $p$。于是采样器
从如下混合分布中抽取：

$$
\left(1 - \tfrac{1}{S}\right) p + \tfrac{1}{S}\, p^1 \otimes p^2 .
$$

以全变差——两张概率表逐项绝对差之和的一半——衡量，
该混合分布与 $p$ 的距离为 $\mathrm{TV}(p^1 \otimes p^2, p)/S$。
误差随步数倒数下降，并随词元之间的依赖性
增大。

在任何计算之前，我们就能预测单步误差。乘积的三个
幽灵团块获得的质量为
$0.5 \cdot 0.2 + 0.3 \cdot 0.2 + 0.2 \cdot 0.8 = 0.32$；若
团块互不重叠，这就是全变差。单元格概率可分解为一维
高斯积分，因此下面的代码单元精确计算 $p$，
并给出其熵、两个词元的互信息，以及精确网络采样器
在四种步数下的误差。

```{.python .input #discrete-diffusion-parallel-reveals-and-the-independence-error-2}
%%tab pytorch, jax
mix = d2l.GaussianMixture.three_modes()
means, weights = np.float64(mix.means), np.float64(mix.weights)
K, T = 32, 32                 # vocabulary of each token; number of steps
edges = np.linspace(-5, 5, K + 1)
cdf = ndtr((edges - means[:, :, None]) / mix.std)  # (modes, axes, K + 1)
cdf[:, :, 0], cdf[:, :, -1] = 0, 1      # edge cells extend to infinity
cell = np.diff(cdf, axis=2)             # mass of each cell, per mode, axis
table = np.einsum('m,mi,mj->ij', weights, cell[:, 0], cell[:, 1])
p1, p2 = table.sum(1), table.sum(0)     # marginals of the two tokens
product = np.outer(p1, p2)
H = lambda p: -xlogy(p, p).sum()        # entropy in nats
tv = lambda p, q: np.abs(p - q).sum() / 2
mutual = H(p1) + H(p2) - H(table)
print(f'entropy {H(table):.3f} nats, mutual information {mutual:.3f} nats')
for S in (1, 2, 8, 32):
    print(f'{S:>2} steps, exact network: TV {tv(product, table) / S:.3f}')
```

单步采样器错放了 $0.314$ 的质量，略低于预测的 $0.32$，
因为相邻团块略有重叠；三十二步则把误差降到
$0.010$。

### 按置信度排序的揭示

许多实用采样器并不随机揭示。MaskGIT
:cite:`Chang.Zhang.Jiang.ea.2022` 和扩散语言模型 LLaDA
:cite:`Nie.Zhu.You.ea.2025` 在每个被掩码位置抽取候选词元，
保留在各自预测分布下概率最高的候选，
其余再次掩码。这种*置信度重掩码*
根据抽到的取值决定揭示哪些词元。
这比随机顺序更好吗？词元对表格无需任何训练就能回答。
对两个词元，置信度重掩码从边际 $A \sim p^1$、$B \sim p^2$
抽取两者，保留在其边际下概率较高的抽取，
再从以保留值为条件的分布中重抽另一个。
其输出表格为

$$
\begin{aligned}
q(a, b) &= p^1(a)\, P\big(p^2(B) \leq p^1(a)\big)\, p(b \mid a) \\
&\quad + p^2(b)\, P\big(p^1(A) < p^2(b)\big)\, p(a \mid b),
\end{aligned}
$$

其中第一项保留第一个词元的抽取 $a$，第二项保留第二个的
抽取 $b$。下面的代码单元把这张表与单步、两次随机跳跃
以及固定顺序（第一个词元取自边际，第二个取自其条件分布）
的表相比较。

```{.python .input #discrete-diffusion-diffusion-language-models-in-practice}
%%tab pytorch, jax
c2 = table / p1[:, None]                # p(x2 | x1); each row sums to one
c1 = table / p2[None, :]                # p(x1 | x2); each column sums to one
keep1 = p1[:, None] >= p2[None, :]      # the draw of x1 is the likelier one
confidence = ((product * keep1).sum(1)[:, None] * c2
              + (product * ~keep1).sum(0)[None, :] * c1)
centers = (edges[:-1] + edges[1:]) / 2
grid = np.stack(np.meshgrid(centers, centers, indexing='ij'), -1)
mode = ((grid[:, :, None] - means) ** 2).sum(-1).argmin(-1)  # nearest mode
orders = {'one step': product, 'two random jumps': (product + table) / 2,
          'fixed order': p1[:, None] * c2, 'confidence': confidence}
print(f'{"order":>16} {"TV":>6} {"entropy":>8}  mass near the modes')
for name, q in orders.items():
    masses = ' '.join(f'{q[mode == k].sum():.3f}' for k in range(3))
    print(f'{name:>16} {tv(q, table):6.3f} {H(q):8.3f}  {masses}')
```

在条件分布精确时，若每步只揭示一个词元，
那么事先固定的顺序无论是从左到右还是随机，采样器都是精确的，
固定顺序那一行正说明了这一点。两次随机跳跃有一半时间
同时揭示两个词元，从而把单步误差减半。
令人惊讶的是，置信度重掩码虽然也每步揭示一个词元，
却根据抽到的值选择顺序，结果比两次随机跳跃离 $p$ 更远：
$0.179$ 对 $0.157$。公式解释了原因。来自小模式的抽取
边际概率较小，因此在比较中往往落败，成为被重抽的那个；
而给定获胜者的条件分布很少能回到小模式。
采样器追逐模式：最小模式的质量从 $0.2$ 降到约 $0.07$，
熵从 $4.84$ 降到 $4.41$ nat。
在文本上，更低的熵常被读作更流畅，
而在网络不完美时，先揭示容易的位置可能确有裨益。
但该界并不描述这个采样器，也无法察觉它的偏差。
它在随机掩码下给预测打分，换言之，
它描述的是随机顺序采样器。

## 训练去噪器

到目前为止，所有数字都来自精确的表格。我们现在训练网络，
先在词元对上（每个误差都可归因），再在图像上。

### 量化混合

词元对的网络接收两个词元的独热编码，
其中掩码为第 $K$ 个取值（索引 $K$），以及时间 $t/T$，
并在每个位置输出 $32$ 个干净取值的 logits。
调度为线性，$T = 32$ 步。

```{.python .input #discrete-diffusion-the-quantized-mixture}
%%tab pytorch
class MaskedMLP(nn.Module):
    """Logits of both clean tokens of a pair, given the masked pair and t."""
    def __init__(self, K, hidden=256):
        super().__init__()
        self.K = K
        self.net = d2l.make_mlp([2 * (K + 1) + 1, hidden, hidden, 2 * K],
                                nn.SiLU())

    def forward(self, z, t):  # z: (n, 2) in {0, ..., K}, where K is the mask
        h = F.one_hot(z, self.K + 1).float().flatten(1)
        return self.net(torch.cat([h, t[:, None]], 1)).view(-1, 2, self.K)

def quantize(x):  # points in the plane to pairs of tokens in {0, ..., K - 1}
    return ((x + 5) / 10 * K).floor().long().clamp(0, K - 1)

alpha_bar = 1 - torch.arange(T + 1) / T     # the linear schedule
```

```{.python .input #discrete-diffusion-the-quantized-mixture}
%%tab jax
class MaskedMLP(nnx.Module):
    """Logits of both clean tokens of a pair, given the masked pair and t."""
    def __init__(self, K, hidden=256, *, rngs):
        self.K = K
        self.net = d2l.make_mlp([2 * (K + 1) + 1, hidden, hidden, 2 * K],
                                nnx.silu, rngs=rngs)

    def __call__(self, z, t):  # z: (n, 2) in {0, ..., K}, where K is the mask
        h = jax.nn.one_hot(z, self.K + 1).reshape(len(z), -1)
        return self.net(jnp.concatenate([h, t[:, None]], 1)).reshape(
            -1, 2, self.K)

def quantize(x):  # points in the plane to pairs of tokens in {0, ..., K - 1}
    return jnp.clip(jnp.floor((x + 5) / 10 * K), 0, K - 1).astype(jnp.int32)

alpha_bar = 1 - jnp.arange(T + 1) / T       # the linear schedule
```

我们用 `d2l.train_regression`
（:numref:`sec_diffusion-denoising`）在混合分布的新样本上训练它，
每批 512 个词元对，每对均匀抽取一个步，
学习率在 6,000 次更新中按余弦衰减。

```{.python .input #discrete-diffusion-the-quantized-mixture-2}
%%tab pytorch
torch.manual_seed(0)
batch_fn = lambda: (quantize(mix.sample(512)), torch.randint(1, T + 1, (512,)))
loss_fn = lambda model, batch: masked_loss(model, *batch, alpha_bar,
                                           mask_id=K).mean()
_, pair_model, _ = d2l.train_regression(MaskedMLP(K), loss_fn, batch_fn,
                                        6000, cosine=True)
```

```{.python .input #discrete-diffusion-the-quantized-mixture-2}
%%tab jax
def batch_fn(key):
    k1, k2 = jax.random.split(key)
    return (quantize(mix.sample(k1, 512)),
            jax.random.randint(k2, (512,), 1, T + 1))

loss_fn = lambda model, batch, key: masked_loss(model, *batch, alpha_bar,
                                                mask_id=K, key=key).mean()
_, pair_model, _ = d2l.train_regression(
    MaskedMLP(K, rngs=nnx.Rngs(0)), loss_fn, batch_fn, 6000,
    jax.random.key(0), cosine=True)
```

只有两个位置时，界中的期望可以精确计算。
每一步有三种至少含一个掩码的掩码模式。
含 $m$ 个掩码的模式概率为 $u^m (1 - u)^{2 - m}$，其中
$u = 1 - \bar{\alpha}_t$，且这 1,024 个词元对按表格加权。
该平均值不可能低于表格的熵，即任何模型所能达到的
最小平均负对数似然
（:numref:`sec_mdl-information_theory`）。网络能有多接近？

让我们对精确网络算一算，用 $X^1$ 和 $X^2$ 表示
从表格中抽出的词元对的两个词元。该界在反向链揭示每个词元
的那一步给它打分：权重 $w_t$ 乘以词元在第 $t$ 步
被掩码的概率 $1 - \bar{\alpha}_t$，等于
$\bar{\alpha}_{t-1} - \bar{\alpha}_t$，也就是反向链
在第 $t$ 步揭示它的概率。当两个词元在不同步被揭示时，
第一个由边际预测，第二个由以第一个为条件的分布预测；
二者合计代价为
$H(X^1) + H(X^2 \mid X^1) = H(X^1, X^2)$，不多不少。
在同一步揭示的两个词元则独立地按各自边际预测，
代价为
$H(X^1) + H(X^2)$ 而非 $H(X^1, X^2)$，多出的正是
互信息 $I(X^1; X^2)$（:numref:`sec_mdl-mutual-information`）。
在线性调度下，每个词元在给定步被揭示的概率为 $1/T$，
因此两者在同一步揭示的概率为
$T \cdot (1/T)^2 = 1/T$，精确网络达到

$$
H(X^1, X^2) + \frac{I(X^1; X^2)}{T}
$$

（练习 :exref:`ex_discrete-diffusion-revealed-together` 把这个
论证推广为适用于所有调度的证明）。任何独立预测各位置的网络
都无法低于这个下界：$4.840 + 0.479/32 \approx 4.855$ nat。
当 $T \to \infty$ 时，不再有两个词元在同一步被揭示，
下界随之降到熵。

```{.python .input #discrete-diffusion-the-quantized-mixture-3}
%%tab pytorch
@torch.inference_mode()
def exact_bound(model, table, alpha_bar, mask_id):
    """The bound averaged over the table, summed exactly over t and masks."""
    T, K = len(alpha_bar) - 1, len(table)
    pairs = torch.cartesian_prod(torch.arange(K), torch.arange(K))
    p, total = torch.tensor(table.flatten(), dtype=torch.float32), 0.0
    for t in range(1, T + 1):
        u = 1 - alpha_bar[t]
        w = (alpha_bar[t - 1] - alpha_bar[t]) / u
        for masked in torch.tensor([[1, 0], [0, 1], [1, 1]], dtype=torch.bool):
            z, m = torch.where(masked, mask_id, pairs), masked.sum()
            logp = torch.log_softmax(model(z, torch.full((K * K,), t / T)), -1)
            nll = -(logp.gather(-1, pairs[..., None])[..., 0] * masked).sum(1)
            total += u ** m * (1 - u) ** (2 - m) * w * (p @ nll)
    return float(total)

bound = exact_bound(pair_model, table, alpha_bar, mask_id=K)
print(f'exact bound {bound:.3f} nats; '
      f'entropy {H(table):.3f}, floor {H(table) + mutual / T:.3f}')
```

```{.python .input #discrete-diffusion-the-quantized-mixture-3}
%%tab jax
def exact_bound(model, table, alpha_bar, mask_id):
    """The bound averaged over the table, summed exactly over t and masks."""
    T, K = len(alpha_bar) - 1, len(table)
    pairs = jnp.stack(jnp.meshgrid(jnp.arange(K), jnp.arange(K),
                                   indexing='ij'), -1).reshape(-1, 2)
    p, total = jnp.asarray(table.flatten(), jnp.float32), 0.0
    for t in range(1, T + 1):
        u = 1 - alpha_bar[t]
        w = (alpha_bar[t - 1] - alpha_bar[t]) / u
        for masked in jnp.array([[1, 0], [0, 1], [1, 1]], dtype=bool):
            z, m = jnp.where(masked, mask_id, pairs), masked.sum()
            logp = jax.nn.log_softmax(model(z, jnp.full(K * K, t / T)))
            nll = -(jnp.take_along_axis(logp, pairs[..., None], -1)[..., 0]
                    * masked).sum(1)
            total += u ** m * (1 - u) ** (2 - m) * w * (p @ nll)
    return float(total)

bound = exact_bound(pair_model, table, alpha_bar, mask_id=K)
print(f'exact bound {bound:.3f} nats; '
      f'entropy {H(table):.3f}, floor {H(table) + mutual / T:.3f}')
```

该界比熵高出不到百分之二 nat：模型学到了每个词元的边际
以及给定另一个词元时的条件分布。
差距几乎全部来自下界；网络自身超出下界的部分
约为千分之一 nat。这个下界并不只是界的松弛：
精确网络的三十二步采样器建模的是
$(1 - 1/32)\, p + (1/32)\, p^1 \otimes p^2$ 而非 $p$。
界与采样器对损失的判断一致。

训练好的采样器损失是否相同？只有两个词元时，其输出表格
可以求和而不必采样。每个词元在跳跃 $k$ 中被揭示的概率
为 $\Delta_k$（代码中的 `pi`），与其他词元独立。
同时揭示的词元从该层级上网络的两个边际中抽取，
较晚揭示的词元则从以先揭示者为条件的
分布中抽取。`conditionals` 从词元对模型读取这些预测，
`sampler_table` 则对跳跃求和；若喂给它真实的边际与
条件分布，它必须重现前面打印出的精确网络
误差。

```{.python .input #discrete-diffusion-the-quantized-mixture-4}
%%tab pytorch
@torch.inference_mode()
def conditionals(model, tau):
    """A pair model's predictions at time tau: both marginals with both
    tokens masked, then c2[a, b] = q(x2 = b | x1 = a), c1[a, b] = q(x1 = a |
    x2 = b)."""
    K = model.K                                   # also the mask index
    a, m = torch.arange(K), torch.full((K,), K)
    z = torch.cat([torch.tensor([[K, K]]),        # both masked
                   torch.stack([a, m], 1),        # x1 = a revealed
                   torch.stack([m, a], 1)])       # x2 = a revealed
    q = torch.softmax(model(z, torch.full((2 * K + 1,), tau)), -1)
    q = q.double().numpy()                        # (2K + 1, 2, K)
    return q[0, 0], q[0, 1], q[1:K + 1, 1], q[K + 1:, 0].T
```

```{.python .input #discrete-diffusion-the-quantized-mixture-4}
%%tab jax
def conditionals(model, tau):
    """A pair model's predictions at time tau: both marginals with both
    tokens masked, then c2[a, b] = q(x2 = b | x1 = a), c1[a, b] = q(x1 = a |
    x2 = b)."""
    K = model.K                                   # also the mask index
    a, m = jnp.arange(K), jnp.full(K, K)
    z = jnp.concatenate([jnp.array([[K, K]]),     # both masked
                         jnp.stack([a, m], 1),    # x1 = a revealed
                         jnp.stack([m, a], 1)])   # x2 = a revealed
    q = jax.nn.softmax(model(z, jnp.full(2 * K + 1, tau)))
    q = np.float64(q)                             # (2K + 1, 2, K)
    return q[0, 0], q[0, 1], q[1:K + 1, 1], q[K + 1:, 0].T
```

给定具有 `conditionals` 签名的函数 `cond`，`sampler_table`
对所有跳跃组合求和，得到 $S$ 步解掩采样器的精确输出分布；
我们在 $S \in \{32, 8, 2, 1\}$ 上把它与真实的联合 `table`
相比较，对象包括 `pair_model` 和 `exact`：

```{.python .input #discrete-diffusion-the-quantized-mixture-1}
%%tab pytorch, jax
def sampler_table(cond, steps, alpha_bar):
    """Exact output table of `unmask` on a pair; cond(t / T) returns the
    predictions at level t in the order of `conditionals`."""
    T = len(alpha_bar) - 1
    levels = [round(l) for l in np.linspace(T, 0, steps + 1)]
    pi = np.float64([float(alpha_bar[s] - alpha_bar[t])  # P(revealed in jump)
                     for t, s in zip(levels[:-1], levels[1:])])[:, None]
    q1, q2, c2, c1 = map(np.stack, zip(*[cond(t / T) for t in levels[:-1]]))
    before1 = np.cumsum(pi * q1, 0) - pi * q1     # revealed in earlier jumps
    before2 = np.cumsum(pi * q2, 0) - pi * q2
    return (np.einsum('j,ja,jb->ab', pi[:, 0] ** 2, q1, q2)   # same jump
            + np.einsum('ja,jab->ab', pi * before1, c2)       # x1 first
            + np.einsum('jb,jab->ab', pi * before2, c1))      # x2 first

exact = lambda tau: (p1, p2, c2, c1)  # the true marginals and conditionals
print('TV to the table: trained and exact network; TV between the two')
for S in (32, 8, 2, 1):
    q = sampler_table(lambda tau: conditionals(pair_model, tau), S, alpha_bar)
    q_exact = sampler_table(exact, S, alpha_bar)
    print(f'{S:>2} steps: trained {tv(q, table):.3f}, exact '
          f'{tv(q_exact, table):.3f}, between {tv(q, q_exact):.3f}')
```

精确那一列重现了 $0.314/S$，训练好的采样器
在每一种步数下都紧随其后。网络自身的误差，
即训练表格与精确表格之间的距离，对每个 $S$ 约为 $0.01$。
在三十二步时它使距离翻倍，达到 $0.020$ 对 $0.010$，
而在一步或两步时几乎无关紧要。
更多步数无法消除它，只有更好的网络才能。

下面各面板显示 2,000 个数据词元对，以及用 `unmask` 从每个采样器
抽取的 2,000 个词元对，每个点在其单元格内随机放置。
单步采样器填满了三个幽灵团块，即某一模式的列
与另一模式的行相交之处。

```{.python .input #discrete-diffusion-the-quantized-mixture-5}
%%tab pytorch
torch.manual_seed(1)
pairs = [quantize(mix.sample(2000))] + [
    unmask(pair_model, (2000, 2), S, alpha_bar, mask_id=K) for S in (32, 1)]
decode = lambda z: (z + torch.rand(len(z), 2)) / K * 10 - 5  # inside cell
d2l.scatter_panels([decode(z) for z in pairs], ['data', '32 steps', '1 step']);
```

```{.python .input #discrete-diffusion-the-quantized-mixture-5}
%%tab jax
k0, k32, k1, *kc = jax.random.split(jax.random.key(1), 6)
pairs = [quantize(mix.sample(k0, 2000))] + [
    unmask(pair_model, (2000, 2), S, alpha_bar, mask_id=K, key=k)
    for S, k in ((32, k32), (1, k1))]
decode = lambda z, k: (z + jax.random.uniform(k, z.shape)) / K * 10 - 5
d2l.scatter_panels([decode(z, k) for z, k in zip(pairs, kc)],
                   ['data', '32 steps', '1 step']);
```

### 作为二值词元的图像
:label:`subsec_diffusion-binary-images`

两个词元展示了机制，图像则展示了它的规模。
图像的掩码扩散作用在学得的分词器产生的离散编码上
:cite:`Chang.Zhang.Jiang.ea.2022`。这里用二值像素代替这种编码，
因为它无需分词器。把 Fashion-MNIST 在半强度处二值化，
使每个像素成为有两个取值的词元，被掩码的像素则有第三个取值。
于是图像就是网格上 784 个词元的序列，网络可以采用本章的
U-Net（:numref:`sec_diffusion-images`）：
它把独热编码作为三个输入通道，并以两个输出通道
给出干净像素的 logits。
损失和采样器与词元对相同，调度为线性，
$T = 100$ 步，掩码索引为 2。

```{.python .input #discrete-diffusion-images-as-binary-tokens}
%%tab pytorch
X, _, X_test, _ = d2l.load_fashion_mnist_pm1(binary=True)  # (n, 28, 28)
T_img = 100                                   # steps of the image chain
alpha_bar_img = 1 - torch.arange(T_img + 1, device=X.device) / T_img

class MaskedUNet(nn.Module):
    """d2l.UNet on one-hot pixels (black, white, mask); clean-pixel logits."""
    def __init__(self):
        super().__init__()
        self.unet = d2l.UNet(in_channels=3, out_channels=2)

    def forward(self, z, t):  # z: (n, 28, 28) in {0, 1, 2}
        x = F.one_hot(z, 3).float().permute(0, 3, 1, 2)
        return self.unet(x, t).permute(0, 2, 3, 1)  # (n, 28, 28, 2)
```

```{.python .input #discrete-diffusion-images-as-binary-tokens}
%%tab jax
X, _, X_test, _ = d2l.load_fashion_mnist_pm1(binary=True)  # (n, 28, 28)
T_img = 100                                   # steps of the image chain
alpha_bar_img = 1 - jnp.arange(T_img + 1) / T_img

class MaskedUNet(nnx.Module):
    """d2l.UNet on one-hot pixels (black, white, mask); clean-pixel logits."""
    def __init__(self, *, rngs):
        self.unet = d2l.UNet(in_channels=3, out_channels=2, rngs=rngs)

    def __call__(self, z, t):  # z: (n, 28, 28) in {0, 1, 2}
        return self.unet(jax.nn.one_hot(z, 3), t)  # (n, 28, 28, 2)
```

训练进行 6,000 次更新，每批 128 张图像，
学习率恒定，并对权重使用半衰期为 1,000 次更新的
移动平均。

```{.python .input #discrete-diffusion-images-as-binary-tokens-2}
%%tab pytorch
torch.manual_seed(2)
def batch_fn():
    i = torch.randint(0, len(X), (128,), device=X.device)
    return X[i], torch.randint(1, T_img + 1, (128,), device=X.device)

loss_fn = lambda model, batch: masked_loss(  # per pixel
    model, *batch, alpha_bar_img, mask_id=2).mean() / (28 * 28)
_, unet, _ = d2l.train_regression(MaskedUNet().to(X.device), loss_fn,
                                  batch_fn, 6000)
```

```{.python .input #discrete-diffusion-images-as-binary-tokens-2}
%%tab jax
def batch_fn(key):
    k1, k2 = jax.random.split(key)
    return (X[jax.random.randint(k1, (128,), 0, len(X))],
            jax.random.randint(k2, (128,), 1, T_img + 1))

loss_fn = lambda model, batch, key: masked_loss(  # per pixel
    model, *batch, alpha_bar_img, mask_id=2, key=key).mean() / (28 * 28)
_, unet, _ = d2l.train_regression(MaskedUNet(rngs=nnx.Rngs(2)), loss_fn,
                                  batch_fn, 6000, jax.random.key(2))
```

我们在 1,000 张留出图像上估计该界，每张图像和每个层级
各抽取一个随机掩码，并把它与把像素视为独立的模型的
交叉熵相比较；后者使用训练集中每个位置上白色的
出现频率。

```{.python .input #discrete-diffusion-images-as-binary-tokens-3}
%%tab pytorch
X_eval = X_test[:1000]
with torch.inference_mode():
    bound = sum(masked_loss(unet, X_eval, torch.full_like(X_eval[:, 0, 0], t),
                            alpha_bar_img, mask_id=2).mean()
                for t in range(1, T_img + 1)) / T_img
white = X.float().mean(0).clamp(1e-6, 1 - 1e-6)  # frequency of white
indep = -torch.where(X_eval == 1, white.log(), (1 - white).log()).sum((1, 2))
bits = lambda nats: f'{nats / math.log(2) / (28 * 28):.3f} bits per pixel'
print(f'bound {bits(bound)}, independent pixels {bits(indep.mean())}')
```

```{.python .input #discrete-diffusion-images-as-binary-tokens-3}
%%tab jax
X_eval, keys = X_test[:1000], jax.random.split(jax.random.key(3), T_img)
term = nnx.jit(lambda model, x0, t, key: masked_loss(
    model, x0, jnp.full(len(x0), t), alpha_bar_img, mask_id=2,
    key=key).mean())
bound = sum(term(unet, X_eval, t, k)
            for t, k in zip(range(1, T_img + 1), keys)) / T_img
white = jnp.clip(X.mean(0), 1e-6, 1 - 1e-6)  # frequency of white
indep = -jnp.where(X_eval == 1, jnp.log(white), jnp.log(1 - white)).sum((1, 2))
bits = lambda nats: f'{nats / math.log(2) / (28 * 28):.3f} bits per pixel'
print(f'bound {bits(bound)}, independent pixels {bits(indep.mean())}')
```

该界约为每像素 0.17 比特，独立像素则约为
每像素 0.70 比特：读作码长，一张留出衣物图像
约需 135 比特，而非约 550 比特。诚然，独立像素
是个较弱的参照，因为几乎任何查看像素邻域的模型
都会大幅胜过它。这次运行确证的是差距的规模：
刻画像素间依赖性的模型至少能节省独立像素码长的
四分之三，而网络已学到足够的这种依赖性来做到这一点。
公平的对手是同样大小、按光栅顺序一次揭示一个像素的
模型。我们这里不训练这样的模型；
:numref:`subsec_diffusion-autoregression` 报告了掩码扩散
与从左到右模型在文本上的
比较。

采样器用一百步抽取 1,000 张图像；网格显示
前 48 张。

```{.python .input #discrete-diffusion-images-as-binary-tokens-4}
%%tab pytorch
torch.manual_seed(3)
z100 = unmask(unet, (1000, 28, 28), T_img, alpha_bar_img, mask_id=2)
d2l.show_gray(z100[:48], 6, 8, scale=0.8);
```

```{.python .input #discrete-diffusion-images-as-binary-tokens-4}
%%tab jax
z100 = unmask(unet, (1000, 28, 28), T_img, alpha_bar_img, mask_id=2,
              key=jax.random.key(4))
d2l.show_gray(z100[:48], 6, 8, scale=0.8);
```

大多数样本都是可辨认的二值衣物，
比前面几节的灰度样本更粗糙；约五分之一
是残片或近乎空白。6,000 次更新使 U-Net 训练不足，
这在此处可以接受：实验关注的是界和步数，
而不是最好的衣物图像。这一百次跳跃每次揭示约八个像素，
抽取依据是能看到先前跳跃中所有已揭示像素的预测。
下一幅网格使用四次跳跃，
每次约 200 个像素。

```{.python .input #discrete-diffusion-images-as-binary-tokens-6}
%%tab pytorch
z4 = unmask(unet, (1000, 28, 28), 4, alpha_bar_img, mask_id=2)
d2l.show_gray(z4[:48], 6, 8, scale=0.8);
```

```{.python .input #discrete-diffusion-images-as-binary-tokens-6}
%%tab jax
z4 = unmask(unet, (1000, 28, 28), 4, alpha_bar_img, mask_id=2,
            key=jax.random.key(5))
d2l.show_gray(z4[:48], 6, 8, scale=0.8);
```

没有一件衣物幸存。第一次跳跃独立地从全掩码图像的预测
中抽取像素，而这些预测只知道衣物通常出现在哪里；
之后每次跳跃都以这些噪声为条件。
剩下的是衣物的轮廓，更像平均衣物而非任何一件具体衣物，
其中填满纹理。

为了衡量四步损失的多少，我们统计*斑点*，
即与四个邻像素都不同的像素：每种图像各取 1,000 张，
打印该比例及其在 1,000 张图像上的标准误。
第三批采用 784 次跳跃，平均每次跳跃一个像素，
以显示一百步仍损失多少。这条链的一百个层级
容不下这么多跳跃：`unmask` 会把自己的层级取整到链的层级，
而两个相同层级之间的跳跃不揭示任何东西。
因此这些跳跃运行在自己的 784 层线性调度上。
它们的时间 $k/784$ 大多落在网络受训的一百个时刻之间
（最后七个低于最小的一个），而且无论如何，
被掩码像素的数量本身就告诉网络时间。

```{.python .input #discrete-diffusion-images-as-binary-tokens-7}
%%tab pytorch
def speckles(z):
    """Per image, the fraction of interior pixels unlike all four neighbors."""
    c = z[:, 1:-1, 1:-1]
    unlike = ((c != z[:, :-2, 1:-1]) & (c != z[:, 2:, 1:-1])
              & (c != z[:, 1:-1, :-2]) & (c != z[:, 1:-1, 2:]))
    return unlike.float().mean((1, 2))

alpha_bar_784 = 1 - torch.arange(785, device=X.device) / 784  # 784 levels
z784 = unmask(unet, (1000, 28, 28), 784, alpha_bar_784, mask_id=2)
for name, z in (('data', X[:1000]), ('784 steps', z784), ('100 steps', z100),
                ('4 steps', z4)):
    per_image = speckles(z)
    print(f'{name:>9}: speckles {per_image.mean():.4f}, standard error over '
          f'the 1,000 images {per_image.std() / len(z) ** 0.5:.5f}')
```

```{.python .input #discrete-diffusion-images-as-binary-tokens-7}
%%tab jax
def speckles(z):
    """Per image, the fraction of interior pixels unlike all four neighbors."""
    c = z[:, 1:-1, 1:-1]
    unlike = ((c != z[:, :-2, 1:-1]) & (c != z[:, 2:, 1:-1])
              & (c != z[:, 1:-1, :-2]) & (c != z[:, 1:-1, 2:]))
    return unlike.mean((1, 2))

alpha_bar_784 = 1 - jnp.arange(785) / 784          # 784 levels
z784 = unmask(unet, (1000, 28, 28), 784, alpha_bar_784, mask_id=2,
              key=jax.random.key(6))
for name, z in (('data', X[:1000]), ('784 steps', z784), ('100 steps', z100),
                ('4 steps', z4)):
    per_image = speckles(z)
    print(f'{name:>9}: speckles {per_image.mean():.4f}, standard error over '
          f'the 1,000 images {per_image.std(ddof=1) / len(z) ** 0.5:.5f}')
```

数据中每千个内部像素约有四个斑点，
四步样本则约有九倍：这是单步词元对的幽灵团块
在图像上的对应物。百步样本的斑点约为数据的两倍，
其中两种原因交织：每次跳跃仍出现约八个像素，
而且网络在 6,000 次更新后并不完美。
784 步那一行把它们分开。更多跳跃缩小独立性误差，
而网络自身的误差保持不变，词元对上也是如此；
每次跳跃一个像素，消除了百步多余部分的
三分之二到四分之三。仅凭图像抽取本身
能否产生这样的下降？两行来自同一个网络，
因此各自的 1,000 张图像是这次比较中唯一的随机机会。
每个计数都是独立图像上的均值，标准误为 0.00016 至 0.0002，
两个这样的均值之差的标准误约为 0.00026；
下降幅度约为其十倍。因此百步所损失的大部分
是独立性误差，而不是网络。剩下的部分使 784 步样本
的斑点约为数据的 1.3 倍，仍高出数据约四个标准误；
它是网络自身的误差，加上当像素很少与邻像素同跳时
残留的那点独立性。练习
:exref:`ex_discrete-diffusion-pairs-revealed`e
把两者分开。

## 邻近模型与回顾

本节独立地讨论了掩码扩散。
它在书中的近邻是 :numref:`sec_gpt` 与
:numref:`sec_transformer` 的语言模型，其先驱则是本章
前面的各节。

### 扩散与自回归
:label:`subsec_diffusion-autoregression`

训练过 :numref:`sec_gpt` 中语言模型的读者，
会想知道它与本节的模型有何关系。只要按每步揭示的词元数
给采样器排序，词元对表格就能回答。

按固定顺序从左到右每步揭示一个词元，采样器就具有
:numref:`sec_gpt` 中语言模型的形式。它的条件分布
就是网络在“前缀已解掩、其余被掩码”的输入上的预测。
在词元对上，这是四种顺序表格中的固定顺序行，
与 $p$ 的距离为 $0.000$：条件分布精确时，
每次只揭示一个词元的链是精确的，
其损失等于熵。

按均匀随机顺序每步揭示一个词元，采样器就是
*顺序无关的自回归模型* :cite:`Uria.Murray.Larochelle.2014`，
其损失是所有顺序的负对数似然的平均值。
:citet:`Hoogeboom.Gritsenko.Bastings.ea.2022` 证明，对忽略时间的网络而言，
这个损失就是 :numref:`subsec_diffusion-masked-ce` 的连续时间界
（练习 :exref:`ex_discrete-diffusion-order-agnostic`
用 Beta 积分推导它）；:citet:`Ou.Nie.Xue.ea.2025` 则证明
忽略时间毫无损失，因为被掩码词元的最佳预测
只依赖于已经揭示的词元。因此掩码扩散模型
是同时在所有顺序上训练的语言模型。对精确网络，
每种顺序都给出相同的联合似然，即数据的熵，
所以它的连续时间界是紧的。这就是从顺序视角看到的
词元对下界：当 $T \to \infty$ 时没有两个词元同时揭示，
多出的 $I/T$ 随之消失。

每步揭示多个词元，采样器就会招致独立性误差：
在词元对上，$S$ 次跳跃使 $1/S$ 的质量来自边际的乘积，
而 $T$ 步界上升 $I/T$。作为交换，$S$ 次网络求值
生成 $L$ 个词元，而从左到右模型需要 $L$ 次。

不过，两种求值的规模并不相同。缓存键和值的从左到右模型
（:numref:`sec_kv-cache`）每步只处理一个新词元。
去噪器没有因果掩码，因此一个已揭示的词元会改变
所有位置的激活，什么都无法缓存，
每次求值都是对全部 $L$ 个位置的完整一遍。
按词元遍数计，代价约为 $L$ 对 $S L$。
因此并行解码省下了顺序步数以及随之而来的延迟，
但总算术量通常更高。Fast-dLLM :cite:`Wu.Zhang.Xue.ea.2026`
通过跨步复用近似缓存找回其中一部分，
块扩散 :cite:`Arriola.Gokaslan.Chiu.ea.2025`
则对已完成块使用精确缓存，逐块解码。

另一端是 BERT :cite:`Devlin.Chang.Lee.ea.2018`，
它遮蔽文本中 15% 的词元并从两侧预测它们；
:numref:`sec_transformer` 的掩码语言模型也是如此，
以 15% 的概率掩码每个字节。限于这单一的掩码等级，
损失 :eqref:`eq_diffusion-masked-loss` 就变成它们的
掩码词元目标，即被隐藏词元的负对数似然之和；
差别仅在于 BERT 会把部分掩码替换为随机或未改动的词元。
因此掩码语言模型是只有一步的离散扩散模型
:cite:`Austin.Johnson.Ho.ea.2021`，尽管它只见过单一掩码等级；
从全掩码序列出发的采样器，会向它呈现
与训练时见过的任何输入都相去甚远的输入。

介于这两个极端之间的是当今的扩散语言模型，
其去噪器是没有因果掩码的 Transformer，
为 $[\textrm{M}]$ 增加一个词表项，且不输入时间
:cite:`Nie.Zhu.You.ea.2025`。它们得到了什么？在数据充足时
并非似然：若自始至终使用新数据，掩码扩散要达到
相同损失，需要常数倍于自回归模型的计算量
:cite:`Nie.Zhu.Du.ea.2025`。当数据稀缺且被多次重复时，
它可能反而占优 :cite:`Prabhudesai.Wu.Zadeh.ea.2025`，
作者把这归因于随机掩码起到了数据增广的作用。
支持这些模型的理由在于并行解码：每次网络求值写入
多个词元，因而需要更少的顺序步数；以及填充：
以缺口两侧的文本为条件。

### 扩散模型回顾
:label:`subsec_diffusion-retrospect`

除扩展阅读外，本章到此结束，进阶部分也随之结束，
让我们回顾一下。有一个思想贯穿每一节：
在每个噪声等级上从带噪点预测干净点的网络就是一个生成器，
而采样器通过对其预测作积分把它们变成数据。
对词元而言，带噪点变成了部分擦除的序列，
预测变成对被擦除取值的分布，积分变成一系列揭示；
而界则原封不动地沿用下来。

这个答案的每一部分都有缺点，实践者都会遇到。
密度以界的形式出现，而给出最佳界的权重
并不是给出最佳样本的权重
（:numref:`sec_diffusion-design-space`）。回归取代了
:numref:`chap_gans` 的对抗博弈，但采样需要多次调用网络：
最初的 DDPM 链要一千次，好的求解器只需几十次
（:numref:`sec_diffusion-samplers`），而只有再训练一次
蒸馏出学生模型后才能降到个位数
（:numref:`sec_diffusion-few-step`）。潜空间让大图像
变得可负担，却增加了第二个模型——自编码器，
先训练再冻结（:numref:`sec_diffusion-latent`）。
至于文本，每次求值多个词元带来独立性误差，
而且采样器无法收回已经写出的内容。

仍有若干问题悬而未决。沿教师轨迹训练的少步学生模型
仍落后于教师。能够追平或超越教师的学生在分布匹配之外
又加入了一个评论家，并放弃了从噪声到样本的映射
（:numref:`sec_diffusion-few-step`）。目前尚无已知的单一加权
能同时给出最佳似然与最佳样本。文本上掩码扩散
与自回归之间的计算量差距在最大规模下是否依然存在，
正由远大于本书中任何实验的实验所裁决[；语言模型部分
在其所综述的各架构中会回到扩散语言模型
（:numref:`sec_lm_architectures_fr`）]{.content-visible when-profile="staging"}。

## 小结

离散扩散通过行随机转移矩阵 $\mathbf{Q}_t$ 破坏分类分布词元；在吸收核下，每个词元以概率 $\bar\alpha_t = \prod_{s \le t}(1 - \beta_s)$ 存活 $t$ 步，否则被替换为 $[\textrm{M}]$。其负对数似然的变分界简化为掩码词元交叉熵的加权和，权重 $w_t = (\bar\alpha_{t-1} - \bar\alpha_t)/(1 - \bar\alpha_t)$（线性调度下为 $1/t$），连续时间极限为 $\int_0^1 \frac{1}{u}\, \mathbb{E}_u[\ell]\, du$，其中独立掩码使掩码位置上最优干净词元分布与时间无关。由于反向模型在每步内按位置分解，同时解掩多个词元会带来独立性误差：在二词元分布 $p$ 上，$S$ 次等间隔线性跳跃从 $(1 - 1/S)p + (1/S)p^1 \otimes p^2$ 采样，全变差误差正比于 $1/S$，而 $T$ 步界的下界比熵 $H(X^1, X^2)$ 高出 $I(X^1; X^2)/T$。从解掩调度来看，掩码扩散连接了经典序列模型：每步从左到右揭示一个词元即恢复自回归建模（:numref:`sec_gpt`），每步按随机顺序揭示一个词元即恢复顺序无关的自回归，而以单一掩码率 $u = 0.15$ 训练则恢复 BERT（:numref:`sec_transformer`）。

## 练习

1. **均匀核。** 设前向链使用均匀核
   $\mathbf{Q}_t = (1 - \beta_t)\, \mathbf{I} + \beta_t\, \tfrac{1}{K}\mathbf{1}\mathbf{1}^\top$
   且每一步都有 $\beta_t > 0$。
    1. 证明
       $\bar{\mathbf{Q}}_t = \bar{\alpha}_t\, \mathbf{I} + (1 - \bar{\alpha}_t)\, \tfrac{1}{K}\mathbf{1}\mathbf{1}^\top$
       且 $\mathbf{x}_t = \mathbf{x}_0$ 的概率为
       $\bar{\alpha}_t + (1 - \bar{\alpha}_t)/K$。因此在第 $t$ 步
       显示某个取值的词元可能曾被重采样。在此核下，网络
       必须在每个位置回答一个在吸收核下无需回答的
       问题，是什么？
    1. 从
       $q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0)$ 由
       :eqref:`eq_diffusion-discrete-posterior` 推导，分别讨论
       $\mathbf{x}_t = \mathbf{x}_0$ 与 $\mathbf{x}_t \neq \mathbf{x}_0$
       两种情形。证明当 $t \geq 2$ 时，$K$ 个取值中的每一个
       都有正概率，这与两点后验
       :eqref:`eq_diffusion-masked-posterior` 不同。
    1. 界的散度项在每个位置比较该后验与反向模型。
       为什么它们比 :eqref:`eq_diffusion-masked-loss` 中的
       被加项更难计算？
   :exlabel:`ex_discrete-diffusion-uniform-kernel`

1. [code] **同时揭示的词元对。** 设采样器使用如下层级
   $T = t_0 > t_1 > \cdots > t_S = 0$，调度满足
   $\bar{\alpha}_0 = 1$ 且 $\bar{\alpha}_T = 0$，并记
   $\Delta_k = \bar{\alpha}_{t_{k+1}} - \bar{\alpha}_{t_k}$ 为跳跃 $k$ 中
   $\bar{\alpha}$ 的增量，其中 $k = 0, \ldots, S - 1$。
    1. 在层级 $t_k$ 上的较粗链中，词元以概率 $\Delta_k$
       在跳跃 $k$ 中被揭示，且与其他位置独立。证明两个词元
       在同一次跳跃中被揭示的概率为 $\rho = \sum_k \Delta_k^2$，
       并在所有和为 1 的 $S$ 个增量中，
       等增量
       $\Delta_k = 1/S$ 使 $\rho$ 最小。
    1. 证明精确网络下，采样器从量化混合中抽取的
       两个词元服从
       $(1 - \rho)\, p + \rho\, p^1 \otimes p^2$.
    1. 对长度为 $L$ 的词元序列，在等增量下计算同一次跳跃中
       被揭示的词元对的期望数量。当 $L = 1024$ 时多少步
       能使其小于一？为什么这个计数高估了采样器
       在文本上的误差？
    1. 不揭示词元的跳跃不会改变下一次跳跃的输入。
       若采样器的网络忽略时间（正如精确网络按练习
       :exref:`ex_discrete-diffusion-time-agnostic`a 所做的那样），
       它便可先决定揭示方案，只在至少揭示一个词元的跳跃中
       求值网络。证明线性调度下 $S$ 次等间隔跳跃时，
       对 $L$ 个词元的期望求值次数为
       $S\, (1 - (1 - 1/S)^L)$。对词元对取 $S = 32$、
       对二值图像取 $S = 100$ 和 $S = 784$，
       以及 $L = S = 1024$，分别求值。
    1. :numref:`subsec_diffusion-binary-images` 的 784 步样本
       保留了百步多余斑点的四分之一到三分之一。
       证明在 $S$ 次等间隔跳跃下，内部像素与四个邻像素中
       至少一个同跳的概率为
       $1 - (1 - 1/S)^4$，并对 $S = 4$、$100$ 和 $784$ 求值。
       然后把 `unet` 的训练更新次数加倍，
       再次统计 100 次和 784 次跳跃时的斑点。
       哪个计数下降了？这说明剩余多余部分中网络的份额有多大？
   :exlabel:`ex_discrete-diffusion-pairs-revealed`

1. **两种反向参数化。** ● 反向模型
   :eqref:`eq_diffusion-x0-parameterization` 对网络的预测
   求后验平均。:citet:`Austin.Johnson.Ho.ea.2021` 则改为设定
   令

   $$p_{\boldsymbol{\theta}}(\mathbf{x}_{t-1} \mid \mathbf{x}_t) \propto \sum_{\hat{\mathbf{x}}_0} q(\mathbf{x}_{t-1}, \mathbf{x}_t \mid \hat{\mathbf{x}}_0)\, \tilde{p}_{\boldsymbol{\theta}}(\hat{\mathbf{x}}_0 \mid \mathbf{x}_t)$$

   其中网络输出 $\tilde{p}_{\boldsymbol{\theta}}$，
   它用 $q(\mathbf{x}_t \mid \hat{\mathbf{x}}_0)$ 对每个候选重新加权。
   对大多数核，两种形式并不相同。
   令 $q(\mathbf{x}_0 \mid \mathbf{x}_t)$ 与
   $q(\mathbf{x}_{t-1} \mid \mathbf{x}_t)$ 表示从数据出发的前向过程的
   条件分布。
    1. 取单个词元。证明若
       :eqref:`eq_diffusion-x0-parameterization` 中的预测等于
       $q(\mathbf{x}_0 \mid \mathbf{x}_t)$，则反向模型就是
       真实的反向转移 $q(\mathbf{x}_{t-1} \mid \mathbf{x}_t)$，
       对任意核都成立。
    1. 证明在吸收核下，权重
       $q(\mathbf{x}_t \mid \hat{\mathbf{x}}_0)$ 对被掩码位置上的
       每个候选都相同，因此两种形式一致。
   :exlabel:`ex_discrete-diffusion-two-forms`

1. [code] **时间无关预测。** ● 本节论证了在吸收核下
   被掩码位置上的最佳预测不
   依赖 $t$ :cite:`Ou.Nie.Xue.ea.2025`。
    1. 把上述论证写成一段简短证明。它用了吸收前向过程的
       什么性质？对均匀核是否同样
       成立？
    1. :numref:`sec_transformer` 的掩码语言模型以概率 15%
       独立掩码每个词元。由 (a)，它的精确预测
       正是采样器在这种密度的掩码模式下所需的预测。
       对 $L = 512$ 个词元的序列，求模型在训练中见到的
       掩码比例范围，取 15% 的三个标准差以内。
       从全掩码序列出发、在线性调度下取 $S = 512$ 个
       等间隔层级的运行，有多大比例的步会向网络
       呈现这一范围内的掩码比例？
    1. `MaskedMLP` 把时间作为输入。固定一种掩码模式：
       第一个词元被掩码，第二个被观测。计算 `pair_model`
       对第二个词元全部 32 个取值在 $t \in \{1, 16, 31\}$
       时的预测，即时间输入为 $t/32$ 时的预测。
       然后计算两种 Kullback–Leibler 散度，
       各自按第二个词元的边际平均：一是 $t = 16$ 与 $t = 31$
       的预测相对于 $t = 1$ 预测的散度，
       二是每个 $t$ 的预测相对于 `table` 精确条件分布的散度
       （概率截断在 $10^{-12}$）。
       这两种散度的大小说明训练好的网络
       在多大程度上使用了它的时间输入？
   :exlabel:`ex_discrete-diffusion-time-agnostic`

1. [code] **精确网络的下界。** ● 设一个满足 $\bar{\alpha}_0 = 1$
   与 $\bar{\alpha}_T = 0$ 的调度具有增量
   $\Delta_t = \bar{\alpha}_{t-1} - \bar{\alpha}_t$，考虑量化混合的
   两个词元。
    1. 证明精确网络的界
       :eqref:`eq_diffusion-masked-loss` 在真实表格上平均后为

       $$H(X^1, X^2) + I(X^1; X^2) \sum_{t=1}^{T} \Delta_t^2.$$

       用三种掩码模式及其概率写出第 $t$ 步的项；
       $(1 - \bar{\alpha}_t)^2$ 的连锁求和可计算对 $t$ 的和。
       验证线性调度给出
       $H(X^1, X^2) + I(X^1; X^2)/T$。
    1. 对调度 $\bar{\alpha}_t = 1 - (t/T)^2$ 闭式求值该和，
       并在 $T = 32$ 时求值，与线性调度的下界比较。
       为什么当 $T \to \infty$ 时，调度的选择
       不再重要？
    1. 写一个具有 `MaskedMLP` 调用签名的函数，
       返回由 `table` 计算出的精确条件分布的对数，
       以及两词元都被掩码时的边际（概率截断在 $10^{-12}$）。
       把它传给 `exact_bound`，两种调度分别作为
       `alpha_bar`。
    1. 用 (b) 的调度和训练 `pair_model` 的设置，
       以 `masked_loss` 训练 `MaskedMLP`，把它的精确界
       与下界及 `pair_model` 的精确界相比较。
   :exlabel:`ex_discrete-diffusion-revealed-together`

1. **顺序无关的界。** ● 设一个网络忽略时间，
   正如精确网络按练习
   :exref:`ex_discrete-diffusion-time-agnostic`a 所做的那样，
   并记 $\ell(i, U) = -\log p_{\boldsymbol{\theta}}(\mathbf{x}_0^i \mid \mathbf{x}_0^U)$
   为当且仅当集合 $U$ 中的位置未被掩码时它在位置 $i$ 的损失。
   于是 :numref:`subsec_diffusion-masked-ce` 中界的连续时间极限
   （写成对掩码概率 $u$ 的积分），就是
   $\ell(i, U)$ 在 $i \notin U$ 上的
   加权和。
   :citet:`Hoogeboom.Gritsenko.Bastings.ea.2022` 与
   :citet:`Ou.Nie.Xue.ea.2025` 证明它等于顺序无关
   自回归模型 :cite:`Uria.Murray.Larochelle.2014` 的期望负对数似然，

   $$\mathbb{E}_{\sigma} \Big[ \sum_{k=1}^{L} -\log p_{\boldsymbol{\theta}}\big(\mathbf{x}_0^{\sigma(k)} \mid \mathbf{x}_0^{\sigma(1)}, \ldots, \mathbf{x}_0^{\sigma(k-1)}\big) \Big],$$

   其中 $\sigma$ 是 $L$ 个位置上的均匀随机排列。
    1. 当 $|U| = L - m$ 时，求积分中 $\ell(i, U)$ 的权重。
       Beta 积分
       $\int_0^1 u^{m-1} (1 - u)^{L-m}\, du = (m-1)!\, (L-m)! / L!$
       可计算它。
    1. 求随机顺序先揭示 $U$ 中的位置、
       接着揭示位置 $i$ 的概率，并断定两个
       表达式一致。
    1. 对精确网络，每种顺序都给出相同的值。是哪个值？
       与当 $T \to \infty$ 时的练习
       :exref:`ex_discrete-diffusion-revealed-together`a
       相比较。
    1. 用 Jensen 不等式证明，该表达式也界定了
       随机均匀抽取顺序并按该顺序采样词元的模型的
       负对数似然。
   :exlabel:`ex_discrete-diffusion-order-agnostic`

1. [extended] **掩码扩散语言模型。** ●●
   :citet:`Prabhudesai.Wu.Zadeh.ea.2025` 报告称，
   掩码扩散模型比自回归模型更好地利用重复数据。
   本题故意重复数据。使用
   字符级窗口 `d2l.TimeMachine(batch_size=64, num_steps=128,
   tokenization='char', num_train=100000, num_val=3000)` 的
   :numref:`sec_text-sequence`，其 100,000 个训练窗口始于
   *The Time Machine* 的前 100,000 个位置；此后对 128 字符、
   64 窗口的小批量进行 2,000 次更新，相当于在这些位置上
   遍历约 160 次。
    1. 用 :numref:`sec_gpt` 的配方和 `LMOptimizer` 在这些窗口上
       训练 `GPT` 2,000 次更新，每 200 次更新记录其训练
       损失和验证损失。验证损失在哪次更新达到最小？
       此后两个损失
       如何变化？
    1. 把去噪器构建为 `d2l.GPT` 的子类，
       词表大小为 `vocab_size + 1`（最后一个是掩码），
       前向传播接受时间并忽略它（本节论证允许这样做）。
       （提示：要去掉因果掩码，覆盖嵌套类 `CausalAttention`
       并无掩码地调用框架的融合注意力。）用 `masked_loss`
       和 $T = 128$ 步的线性 `alpha_bar`
       训练 2,000 次更新。
    1. 每 200 次更新，在验证窗口上以每窗口多个掩码
       估计其界（单位：每字符比特），
       与 `GPT` 的验证损失（每字符比特）画在一起。
       找出每条曲线的最优值及达到它的更新次数。
       预期在 `GPT` 开始过拟合之前，去噪器的界
       在每次更新都远高于 `GPT` 的损失：这个差距是
       缩放研究所衡量的代价，而非缺陷。
    1. 若去噪器的界在第 2,000 次更新时仍在下降，
       就继续训练到 8,000 次更新。哪个模型更晚开始过拟合？
       在随机掩码窗口上训练，如何改变去噪器从
       多次见过的窗口中能记住的内容？
    1. 用 $S \in \{128, 32, 8\}$ 步采样窗口，
       与 `GPT` 的样本比较。少步样本在哪里失败？
       把失败与练习
       :exref:`ex_discrete-diffusion-pairs-revealed`c
       联系起来。

[Discussions](https://d2l.discourse.group/t/36825)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §17.9]{.kicker}

离散与掩码扩散模型<br>**转移矩阵 Q_t · 吸收（掩码）核 · 带权重的交叉熵 ELBO · 并行解掩与独立性误差 · BERT 与 GPT**
:::
:::

::: {.slide title="为什么离散词元需要非高斯破坏"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **没有连续的向量加法：** 给词元索引 `412`（*“猫”*）加上 $0.3\,\boldsymbol\epsilon$ 毫无意义——分类 ID 没有欧氏度量结构。
- **GPT 的顺序瓶颈：** 自回归解码 $L = 1{,}024$ 个词元需要 $1{,}024$ 次顺序调用，每次都是对一个新词元的缓存前向。
- **离散扩散（Austin 等，2021；Sahoo 等，2024）：** 通过马尔可夫链把词元破坏为掩码 $[\textrm{M}]$，并训练双向去噪器并行解掩词元。
:::

::: {.col .fig .big}
@fig:ch17-diff-discrete-motivation
:::
:::
:::

::: {.slide title="通过转移矩阵定义离散前向链"}
[有限词表上的马尔可夫链]{.kicker}

::: {.cols .vc}
::: {.col}
$$q(\mathbf{x}_t \mid \mathbf{x}_0) = \mathrm{Cat}\big(\mathbf{x}_t;\; \mathbf{x}_0\bar{\mathbf{Q}}_t\big), \qquad \bar{\mathbf{Q}}_t = \mathbf{Q}_1\mathbf{Q}_2\cdots\mathbf{Q}_t$$

- **行随机转移：** 对独热行向量 $\mathbf{x} \in \{0, 1\}^K$，$[\mathbf{Q}_t]_{ij} = P(i \to j)$ 独立地破坏每个位置。
- **精确的贝叶斯后验：** 给定 $(\mathbf{x}_0, \mathbf{x}_t)$，前驱分布是后向概率与前向概率的逐元素乘积（$\odot$）：
  $$q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0) = \mathrm{Cat}\!\left(\frac{\mathbf{x}_t\mathbf{Q}_t^\top \odot \mathbf{x}_0\bar{\mathbf{Q}}_{t-1}}{\mathbf{x}_0\bar{\mathbf{Q}}_t\mathbf{x}_t^\top}\right)$$
:::

::: {.col .fig}
@fig:ch17-diff-transition-matrix
:::
:::
:::

::: {.slide title="实例演示：两步二值翻转的后验"}
[手算离散前向后验]{.kicker}

::: {.cols .vc}
::: {.col}
- **对称 $10\%$ 二值翻转（$\mathbf{Q}_1 = \mathbf{Q}_2$）：** 从 $\mathbf{x}_0 = (1, 0)$ 出发，两步后观测到 $\mathbf{x}_2 = (0, 1)$，意味着恰好发生了一次翻转。
- **前向先验 $\odot$ 后向似然：** $\mathbf{x}_0\bar{\mathbf{Q}}_1 = (0.9, 0.1)$ 与 $\mathbf{x}_2\mathbf{Q}_2^\top = (0.1, 0.9)$ 逐元素相乘得 $(0.09, 0.09)$，边缘证据为 $0.18$。
- **归一化后验 $(0.50, 0.50)$：** 这一次翻转发生在第 1 步（$\mathbf{x}_1 = 1$）或第 2 步（$\mathbf{x}_1 = 0$）的可能性相同。
:::

::: {.col .fig .big}
@fig:ch17-diff-binary-flip-bayes
:::
:::
:::

::: {.slide title="吸收（掩码）核"}
[噪声即词元擦除]{.kicker}

在文本和离散图像编码上，**吸收核**（Austin 等，2021）给词表增加一个掩码词元 $[\textrm{M}]$（索引 $K$）。在第 $t$ 步，每个未掩码词元以概率 $\beta_t$ 被独立替换为 $[\textrm{M}]$，而已被掩码的词元永远保持掩码：

::: {.cols .vc}
::: {.col}
$$\mathbf{Q}_t = (1 - \beta_t)\,\mathbf{I} + \beta_t\,\mathbf{1}\mathbf{e}_{\textrm{M}}^\top$$

- **幂等投影的塌缩：** 因为 $\mathbf{P} = \mathbf{1}\mathbf{e}_{\textrm{M}}^\top$ 满足 $\mathbf{P}^2 = \mathbf{P}$，$t$ 步乘积 $\bar{\mathbf{Q}}_t$ 可解析塌缩，存活概率为 $\bar\alpha_t = \prod_{s=1}^t (1 - \beta_s)$：
  $$\bar{\mathbf{Q}}_t = \bar\alpha_t\,\mathbf{I} + (1 - \bar\alpha_t)\,\mathbf{1}\mathbf{e}_{\textrm{M}}^\top$$
- **纯掩码终态（$\bar\alpha_T = 0$）：** 在 $t = T$ 时，每个词元以概率 $1$ 为 $[\textrm{M}]$。
:::

::: {.col .fig}
![](../img/mdl-diffusion-masking.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="吸收链的两点后验"}
[为何反向过程中可见词元永不改变]{.kicker}

::: {.cols .vc}
::: {.col}
$$q\big(\mathbf{x}_{t-1} = \mathbf{x}_0 \,\big|\, [\textrm{M}], \mathbf{x}_0\big) = \frac{\bar\alpha_{t-1} - \bar\alpha_t}{1 - \bar\alpha_t} =: w_t, \quad q\big(\mathbf{x}_{t-1} = [\textrm{M}] \,\big|\, [\textrm{M}], \mathbf{x}_0\big) = 1 - w_t$$

- **若 $\mathbf{x}_t^i \neq [\textrm{M}]$（可见）：** 从未被破坏，故 $\mathbf{x}_{t-1}^i = \mathbf{x}_t^i$ 的概率为 $1$（已揭示的词元不会被修改）。
- **若 $\mathbf{x}_t^i = [\textrm{M}]$（被掩码）：** 只有两个前驱——以概率 $1 - w_t$ 保持 $[\textrm{M}]$，或以概率 $w_t$ 解掩为 $\mathbf{x}_{t-1}^i \sim p_{\boldsymbol\theta}(\cdot \mid \mathbf{x}_t)$。
:::

::: {.col .fig}
@fig:ch17-diff-absorbing-posterior
:::
:::
:::

::: {.slide title="掩码扩散 ELBO 即带权重的交叉熵"}
[简化变分界（Sahoo 等，2024；Shi 等，2024）]{.kicker}

::: {.cols .vc}
::: {.col}
$$L_{\textrm{VLB}}(\mathbf{x}_0) = \sum_{t=1}^T w_t\;\mathbb{E}_{q(\mathbf{x}_t \mid \mathbf{x}_0)}\!\left[\sum_{i \,:\, \mathbf{x}_t^i = [\textrm{M}]} -\log p_{\boldsymbol\theta}\big(\mathbf{x}_0^i \mid \mathbf{x}_t\big)\right]$$

- **$D_{\textrm{KL}}$ 内部的精确抵消：** 未掩码处的散度消失（$0$），而 $(1-w_t)\log\frac{1-w_t}{1-w_t} = 0$ 在掩码位置上留下 $-w_t\log p_{\boldsymbol\theta}(\mathbf{x}_0^i \mid \mathbf{x}_t)$。
- **线性调度（$\bar\alpha_t = 1 - t/T$）：** 比例 $t/T$ 的词元被掩码，权重 $w_t = 1/t$，因此每步期望加权掩码数恒为 $L/T$。
:::

::: {.col .fig}
@fig:ch17-diff-masked-elbo-ce
:::
:::
:::

::: {.slide title="调度不变性与时间无关的最优性"}
[连续时间 CTMC 极限（T → ∞）]{.kicker}

::: {.cols .vc}
::: {.col}
$$L_{\textrm{VLB}}(\mathbf{x}_0) \xrightarrow{T \to \infty} \int_0^1 \frac{-\bar\alpha'(\tau)}{1 - \bar\alpha(\tau)}\,\mathbb{E}\big[\ell(\mathbf{x}_0, \mathbf{x}_\tau)\big]\,d\tau = \int_0^1 \frac{1}{u}\,\mathbb{E}_u\big[\ell(\mathbf{x}_0, \mathbf{x})\big]\,du$$

- **调度不变性：** 换元到掩码率 $u(\tau) = 1 - \bar\alpha(\tau) \in [0, 1]$ 后，调度 $\bar\alpha(\tau)$ 完全消失。
- **时间无关最优性（Ou 等，2025）：** 一旦 $\mathbf{x}_t$ 显示哪些位置被掩码，步号 $t$ 对 $\mathbf{x}_0$ 就不再携带额外信息，故 $p^\star(\mathbf{x}_0^i \mid \mathbf{x}_t)$ 不需要 $t$。
:::

::: {.col .fig}
@fig:ch17-diff-time-agnostic
:::
:::
:::

::: {.slide title="实现掩码扩散损失与采样器"}
[向量化交叉熵与跳跃解掩]{.kicker}

由于复合吸收核仍得到吸收核，`unmask` 可以在 $S$ 次求值中跨越任意粗网格 $T = t_0 > t_1 > \cdots > t_S = 0$，以概率 $(\bar\alpha_s - \bar\alpha_t)/(1 - \bar\alpha_t)$ 揭示每个被掩码词元：

@discrete-diffusion-a-weighted-cross-entropy

- **揭示概率的连锁相消：** 跨越 $S$ 次跳跃，每个位置 $i$ 在跳跃 $k$ 中以概率 $\Delta_k = \bar\alpha_{t_{k+1}} - \bar\alpha_{t_k}$（等间隔线性网格上为 $1/S$）被解掩，且与其他所有位置独立。
:::

::: {.slide title="两个词元上的并行独立性误差"}
[量化 32×32 混合上的解析推导]{.kicker}

::: {.cols .vc}
::: {.col}
$$q_S = \left(1 - \frac{1}{S}\right)p + \frac{1}{S}\,p^1 \otimes p^2 \quad \Longrightarrow \quad \mathrm{TV}(q_S, p) = \frac{\mathrm{TV}(p^1 \otimes p^2, p)}{S} = \frac{0.314}{S}$$

- **顺序揭示（概率 $1 - 1/S$）：** $X^1$ 与 $X^2$ 在不同跳跃中解掩（先边际后条件），从 $p$ 抽出精确样本。
- **同时碰撞（概率 $S \cdot (1/S)^2 = 1/S$）：** 两者在同一次跳跃中从 $([\textrm{M}], [\textrm{M}])$ 解掩，独立地从 $p^1 \otimes p^2$ 抽取，产生幽灵模式。
:::

::: {.col .fig}
@fig:ch17-diff-parallel-indep-error
:::
:::
:::

::: {.slide title="边际乘积中的幽灵模式"}
[验证 0.314 / S 的全变差定律]{.kicker}

因为三个高斯模式中有两个共享相同的纵向均值（$y = -1.5$），边际 $p^1$ 有 $3$ 个峰而 $p^2$ 有 $2$ 个峰——因此独立乘积 $p^1 \otimes p^2$ 产生 **$3 \times 2 = 6$ 个团块**（$3$ 个真实模式 + $3$ 个携带 $0.32$ 质量的幽灵模式）：

@!discrete-diffusion-parallel-reveals-and-the-independence-error-2
:::

::: {.slide title="随机顺序 vs. 按置信度重掩码"}
[为何 MaskGIT / LLaDA 的置信度排序会追逐模式]{.kicker}

实践中，MaskGIT（Chang 等，2022）与 LLaDA（Nie 等，2025）在所有被掩码位置抽取候选词元，并**保留置信度最高的抽取**（预测边际概率最高者），其余重新掩码。在我们精确的二词元表格上测试，揭示出一种隐藏偏差：

@!discrete-diffusion-diffusion-language-models-in-practice

- **固定顺序（每步 1 个词元）：** 独立性误差为零（$\mathrm{TV} = 0.000$），恢复精确熵 $4.840$ nat 及模式权重 $[0.500, 0.300, 0.200]$。
- **置信度重掩码（$\mathrm{TV} = 0.179$，差于两次随机跳跃的 $0.157$）：** 来自最轻模式（$\pi_3 = 0.20$）的抽取边际概率较低，在置信度比拼中落败而被覆盖——模式 3 的权重从 **$0.200$ 塌缩到 $0.072$**，熵降至 $4.41$ nat。
:::

::: {.slide title="任意分解式去噪器的 ELBO 下界"}
[为何有限 T 的离散 ELBO 比真实熵高出 I / T]{.kicker}

我们在量化混合词元对上训练 `MaskedMLP`（$K = 32, T = 32$）$6{,}000$ 次更新，并对全部 $T = 32$ 步及掩码模式求和，评估精确离散 ELBO：

@!discrete-diffusion-the-quantized-mixture-3

- **$H(X^1, X^2) + I(X^1; X^2)/T$ 下界的解析推导：**
  - 当 $X^1$ 与 $X^2$ 在不同步解掩（概率 $1 - 1/T$），其期望交叉熵为 $H(X^1) + H(X^2 \mid X^1) = H(X^1, X^2)$。
  - 当两者在同一步解掩（概率 $1/T$），从 $([\textrm{M}], [\textrm{M}])$ 独立预测它们的代价为 $H(X^1) + H(X^2) = H(X^1, X^2) + I(X^1; X^2)$。
  - 因此没有任何分解式反向网络能低于 $H + I/T = 4.840 + 0.479/32 = \mathbf{4.855\text{ nats}}$（我们训练的 MLP 达到 **$4.856\text{ nats}$**，距理论下界不到 $0.001$ nat）。
:::

::: {.slide title="不同步数预算下训练与精确解掩的对比"}
[把并行独立性误差与网络误差分开]{.kicker}

把训练好的 `pair_model` 与精确表格神谕在 $S \in \{32, 8, 2, 1\}$ 步上的 `unmask` 精确输出分布求和对比，可把 $1/S$ 并行误差与网络的逼近误差分开：

::: {.cols .vc}
::: {.col}
@!discrete-diffusion-the-quantized-mixture-1

- **1 步（$\mathrm{TV} = 0.315$）：** 完全由并行独立性误差主导（$0.314$）；散点图明显填满了模式列与模式行相交处的**三个幽灵模式**。
- **32 步（$\mathrm{TV} = 0.020$）：** 并行误差下降 $32\times$ 至 $0.010$，剩下网络固有的 $\approx 0.010$ 逼近误差。
:::

::: {.col .fig}
@!discrete-diffusion-the-quantized-mixture-5
:::
:::
:::

::: {.slide title="扩展到 784 词元的二值 Fashion-MNIST 衣物"}
[每像素比特界与 100 步解掩]{.kicker}

把 Fashion-MNIST 二值化为像素 $\{0, 1\}$、掩码词元 $[\textrm{M}] = 2$ 后，每张图像成为 $L = 784$ 个词元。我们训练一个 3 通道输入、2 通道输出的 `MaskedUNet`（$T = 100$）$6{,}000$ 次更新：

::: {.cols .vc}
::: {.col}
@!discrete-diffusion-images-as-binary-tokens-3

- **相对独立像素的 $4\times$ 压缩：** 变分界达到 **$\approx 0.170\text{ bits/pixel}$**（每张衣物图像约 $133$ 比特），而独立像素边际为 $0.702\text{ bits/pixel}$（约 $550$ 比特）。
- **100 步生成（每次跳跃解掩 $\approx 8$ 个像素）：** 产生连贯的二值衣物轮廓。
:::

::: {.col .fig}
@!discrete-diffusion-images-as-binary-tokens-4
:::
:::
:::

::: {.slide title="诊断图像上并行解掩的失败"}
[为何 4 次跳跃把衣物打散成斑点]{.kicker}

把 $L = 784$ 个二值像素在 $S = 4$ 次跳跃（每次 $\approx 196$ 个）中解掩，对比 $S = 100$ 或 $784$ 次（每次 $\approx 1$ 个）：

::: {.cols .vc}
::: {.col}
@!discrete-diffusion-images-as-binary-tokens-7

- **4 步（斑点比真实数据多 $9\times$）：** 第一次跳跃从全掩码边际独立抽取 $\approx 196$ 个像素，产生后续跳跃无法抹去的不相关椒盐噪声。
- **100 步 vs. 784 步（斑点下降 $10\,\mathrm{SE}$）：** 用*完全相同的已训练 U-Net*，从 $100$ 步细化到 $784$ 步消除了 $70\%$ 的多余斑点——证明 100 步的伪影是并行独立性误差。
:::

::: {.col .fig}
@!discrete-diffusion-images-as-binary-tokens-6
:::
:::
:::

::: {.slide title="统一 GPT、顺序无关自回归与 BERT"}
[序列模型作为掩码扩散的特例]{.kicker}

::: {.cols .vc}
::: {.col}
- **自回归（GPT）与顺序无关自回归：** 每次调用解掩 $1$ 个词元（共 $L$ 次，$\mathrm{TV} = 0$），沿因果从左到右前缀或随机排列 $\sigma$，以权重 $1/u$ 在 $u \sim U(0, 1)$ 上训练。
- **掩码扩散语言模型（MDLM / LLaDA）：** 以权重 $1/u$ 在 $u \sim U(0, 1)$ 上训练，但每次调用并行揭示 $\approx L/S$ 个词元——用 $\propto 1/S$ 的独立性误差换取顺序调用次数减少 $L/S\times$（每次调用都是对全部 $L$ 个位置的完整一遍，没有 KV 缓存）。
- **掩码语言模型（BERT）：** 单一固定掩码切片 $u = 0.15$；无法从 $u = 1.0$ 的全掩码起点生成。
:::

::: {.col .fig .big}
@fig:ch17-diff-sequence-unification
:::
:::
:::

::: {.slide title="本章 §{num:chap_diffusion} 回顾：优势与开放前沿"}
[在设计空间里比较扩散模型与流模型]{.kicker}

在全部九节中，有一个原则驱动着每一个连续与离散生成器——**在所有破坏等级上回归干净点，然后从纯噪声/掩码反向积分**：

| 生成能力 | 扩散 / 流匹配如何实现 | 固有的工程权衡与开放前沿 |
| :--- | :--- | :--- |
| **稳定的单网络训练** | 对 $\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon}, \mathbf{u}_t$ 或 $\log p(\mathbf{x}_0^i \mid \mathbf{x}_t)$ 作最小二乘回归 | 消除了 GAN 的极小极大不稳定性，但推理时需要多步积分 |
| **精确似然与模式覆盖** | 连续 ELBO（$w(\lambda) \equiv 1$）与 ODE 变量替换 | 最佳似然权重（$w \equiv 1$）不同于最佳感知样本权重（$e^{-\lambda/2}$） |
| **快速的 $20$–$50$ 步 ODE 采样** | 确定性 DDIM、二阶 Heun 与多步求解器 | 若不进行二次流映射蒸馏，仍比单步生成器慢 $20$–$50\times$ |
| **高分辨率扩展（$512^2+$）** | 潜扩散（VAE）+ `adaLN-Zero` Diffusion Transformer | 增加两阶段流水线，自编码器的可建模性成为样本 FD 的瓶颈 |
| **并行离散词元生成** | 吸收掩码扩散（$w_t = (\bar\alpha_{t-1}-\bar\alpha_t)/(1-\bar\alpha_t)$） | 同时揭示带来 $\propto 1/S$ 的独立性误差，且无法修改已写出的词元 |
:::

::: {.slide title="概念检查：吸收后验与并行误差"}
[检查你的理解]{.kicker}

检验你对离散与掩码扩散机制的掌握：

1. **吸收核 vs. 均匀核的可见性：** 在均匀破坏核 $\mathbf{Q}_t = (1 - \beta_t)\mathbf{I} + (\beta_t/K)\mathbf{1}\mathbf{1}^\top$ 下，即使未掩码位置，每个词元取值都有正后验概率。在均匀核下，网络必须在每个可见词元上回答一个在吸收核下永远无需回答的问题，是什么？
2. **线性调度的 ELBO 权重：** 对两个词元（$L = 2$），在线性调度 $\bar\alpha_t = 1 - t/T$、$T = 32$ 步下，各步权重 $w_1$ 和 $w_{32}$ 是多少？任意步 $t$ 的期望加权掩码词元数是多少？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 在均匀核下，网络必须推断**每个可见词元是真正的干净数据，还是被噪声随机重采样所得**；在吸收核下，任何可见词元（$\neq [\textrm{M}]$）都保证是 $100\%$ 干净的。
2. 由于 $w_t = 1/t$，有 **$w_1 = 1$**、**$w_{32} = 1/32$**。在第 $t$ 步，期望掩码词元数为 $L(t/T) = 2t/32$，故期望加权数为 $(2t/32) \cdot (1/t) = \mathbf{1/16 = L/T}$，对每一步 $t$ 都成立。
:::
:::

::: {.slide title="概念检查：吸收后验与并行误差（续）"}
[检查你的理解]{.kicker}

3. **把并行误差与网络误差分开：** 在我们的量化混合词元对上，精确神谕采样器的全变差误差为 $0.314 / S$，而训练好的 `pair_model` 在 $S = 32$ 步时 $\mathrm{TV} = 0.020$。把采样器预算提高到 $S = 1{,}024$ 步，能否让训练网络的 TV 误差降到 $0.005$ 以下？

::: {.d2l-note .fragment .fade-up}
**答案：**

3. **不能：** 在 $S = 32$ 时，并行独立性误差为 $0.314/32 \approx 0.010$，训练网络自身的条件逼近误差也 $\approx 0.010$。取 $S = 1{,}024$ 消除了 $0.314/S$ 项，但 $\approx 0.010$ 的网络误差不随步数变化。
:::
:::

::: {.slide title="小结：离散与掩码扩散模型"}
[关键要点]{.kicker}

| 概念 / 公式 | 数学表达 | 关键性质 / 缩放 | 在离散扩散中的作用 |
| :--- | :--- | :--- | :--- |
| **吸收前向链** | $\bar{\mathbf{Q}}_t = \bar\alpha_t\mathbf{I} + (1 - \bar\alpha_t)\mathbf{1}\mathbf{e}_{\textrm{M}}^\top$ | 词元以概率 $\bar\alpha_t = \prod_{s \le t}(1-\beta_s)$ 存活 $t$ 步 | 当 $\bar\alpha_T = 0$ 时把任意序列映为全掩码 $[\textrm{M}]^L$ |
| **吸收单步后验** | $q(\mathbf{x}_{t-1} = \mathbf{x}_0 \mid [\textrm{M}], \mathbf{x}_0) = w_t = \frac{\bar\alpha_{t-1}-\bar\alpha_t}{1-\bar\alpha_t}$ | 未掩码词元照抄（$\mathbf{x}_t$）；掩码以概率 $w_t$ 恢复 | 把全部 KL 散度集中到掩码位置 |
| **掩码扩散 ELBO** | $\sum_{t=1}^T w_t\,\mathbb{E}_q\!\big[\sum_{i:\mathbf{x}_t^i=[\textrm{M}]} -\log p_{\boldsymbol\theta}(\mathbf{x}_0^i \mid \mathbf{x}_t)\big]$ | 连续极限 $\int_0^1 \frac{1}{u}\mathbb{E}_u[\ell]\,du$；线性时 $w_t = 1/t$ | 调度无关的界；最优预测器与时间无关 |
| **分解式 ELBO 下界** | $H(X^1, X^2) + \frac{1}{T}I(X^1; X^2)$ | 超出熵的部分随 $1/T \to 0$ 消失 | 训练的二词元 MLP 与理论下界相差不到 $0.001$ nat |
| **并行独立性误差** | $q_S = (1 - \frac{1}{S})p + \frac{1}{S}p^1 \otimes p^2$ | $\mathrm{TV}(q_S, p) = \mathrm{TV}(p^1 \otimes p^2, p)/S \propto 1/S$ | 同时揭示从边际乘积抽取（斑点 / 幽灵模式） |
:::
