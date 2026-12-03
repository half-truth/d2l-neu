# 朴素贝叶斯
:label:`sec_mdl-naive_bayes`

在 :numref:`sec_softmax_concise` 中，我们直接在给定图像的标签概率上运行梯度下降，在 Fashion-MNIST 上训练了 softmax 回归。那次拟合产生了 7,850 个参数（每个像素和每个类别一个权重，外加十个偏移量），达到了约 83% 的精度，并通过了 :numref:`sec_classification` 的校准检验。然而梯度下降并不是构建分类器的唯一方法。我们也可以描述每个类别如何生成它的图像，刻画一件典型的外套或凉鞋长什么样，再让贝叶斯法则把这一描述反演成预测。这种替代方案效果如何，选择它又要放弃什么？

直接的障碍是规模。描述外套的样子意味着要为每一幅可能的图片分配一个概率。即使我们把每个像素简化为单个比特（有墨或空白），可能的 $28\times28$ 图片也远远多于可观测宇宙中的原子数，而我们只有 60,000 张训练图像。*朴素贝叶斯*分类器用一条大胆的假设绕开了这个障碍：一旦类别已知，特征之间就不再提供关于彼此的任何信息。

这一思想可追溯到 Maron 早期按所含单词对文档进行分类的工作 :cite:`Maron.1961`，它也曾驱动了 1990 年代的垃圾邮件过滤器 :cite:`Sahami.Dumais.Heckerman.ea.1998`。在独立性假设下，垃圾邮件过滤器只需要知道每个单词在垃圾邮件与普通邮件中出现的频率，服装分类器只需要知道每个像素在每个类别中被着墨的频率。训练归结为计数，预测归结为相乘。

朴素贝叶斯是最简单的*生成式*分类器，它建立在“每个类别如何产生其输入”的模型之上。它只需对数据做一遍遍历即可拟合，无需优化器，并能通过丢弃相应因子干净地处理缺失特征。它的独立性假设对图像而言显然是错误的，对大多数真实世界数据也是如此，而没有任何其他模型能如此清晰地展示错误的独立性假设会对分类器的决策和概率造成什么影响。

本节是本章的案例研究。在 :numref:`sec_mdl-generalization-bounds` 的泛化界之后，这里的数学并不艰深；其价值在于把本章的工具汇聚到一个具体模型上。最大似然拟合其参数，Beta 后验对其平滑，自助法为其精度加上误差棒，可靠性检验则检验其概率。

下面的实现使用纯 NumPy；深度学习框架只提供数据加载器。

```{.python .input #naive-bayes-imports}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #naive-bayes-imports}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #naive-bayes-imports}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #naive-bayes-imports}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #mdl-naive-bayes-naive-bayes-1}
d2l.use_svg_display()
```

## 用于分类的贝叶斯法则

给定输入求标签概率有两条路径。在本书前面，我们直接学习了那个概率。这里我们走间接路径，通过一个输入模型来得到它，看看为什么它在完全一般的情形下不可行，并用赋予该分类器名字的那条假设使其变得可行。

### 生成式路径

分类器为输入 $\mathbf x$ 分配标签 $y\in\{1,\ldots,K\}$。如果我们知道真实后验 $p(y\mid\mathbf x)$（给定输入时每个标签的概率），那么最常正确的决策规则就是简单地挑选最可能的标签，

$$\hat y=\operatorname*{argmax}_y\,p(y\mid\mathbf x).$$

对于 Fashion-MNIST，$K=10$。如果把 784 个像素中的每一个都记录为有墨或空白，那么 $\mathbf x$ 就是 $2^{784}$ 种二值模式之一。因为 $784\log_{10}2=236.0$，这相当于大约 $10^{236}$ 幅不同的图像。为 $p(y\mid\mathbf x)$ 建立查找表需要为每一种模式准备一行，而 60,000 张训练图像几乎让所有行都是空的。

贝叶斯法则（:numref:`sec_mdl-joint-distributions`）把后验改写为 $p(y\mid\mathbf x)=p(\mathbf x\mid y)\,p(y)/p(\mathbf x)$。由于分母 $p(\mathbf x)$ 不依赖于 $y$，它无法改变哪个类别取得最大值：

$$\hat y=\operatorname*{argmax}_y\,p(\mathbf x\mid y)\,p(y).$$

对每个类别，分类器把该类别下图像的概率与类别整体的常见程度相乘。我们称这个乘积 $p(\mathbf x\mid y)\,p(y)$ 为*贝叶斯分子*。用 $K$ 个分子之和去除它们即可恢复 $p(\mathbf x)$，并还原完整后验。

这把分类划分成两大类。*生成式分类器*对每个类别的输入如何产生建模，把类条件分布 $p(\mathbf x\mid y)$ 与先验 $p(y)$ 结合起来，然后应用贝叶斯法则。*判别式分类器*直接对 $p(y\mid\mathbf x)$ 建模，从不描述输入本身是如何生成的；softmax 回归（:numref:`sec_softmax`）就是典型例子。

你或许会合理地反驳说，贝叶斯法则并没有解决规模问题：$p(\mathbf x\mid y)$ 仍然是 $2^{784}$ 种模式上的分布。这个反驳是对的，而概率的链式法则精确指出了组合爆炸所在的位置。逐个特征展开，

$$p(\mathbf x\mid y)=p(x_1\mid y)\,p(x_2\mid x_1,y)\cdots p(x_d\mid x_1,\ldots,x_{d-1},y).$$

每个因子都以之前所有特征的历史为条件，因此仅最后一个因子就需要一张覆盖 $2^{d-1}$ 种历史的表。下一小节将把这些历史全部丢弃。

### 朴素假设

要从现实的数据集中估计 $p(\mathbf x\mid y)$，我们需要远少得多的参数。朴素假设用平实的话说就是：一旦我们知道服装类别，得知某个像素有墨就不会再告诉我们关于其他任何像素的更多信息。用符号表示，特征*在给定标签下条件独立*，因此链式法则中的每个因子都遗忘了自己的历史：

$$p(\mathbf x\mid y) = \prod_{i=1}^d p(x_i\mid y).$$
:eqlabel:`eq_mdl-naive_assumption`

对于二值像素，每个因子由单个数字确定：类别 $y$ 中像素 $i$ 有墨的概率。不受限制的 $p(\mathbf x\mid y)$ 每个类别需要 $2^{784}-1$ 个自由概率，而因子化模型只需要 784 个。这 784 个数字中的每一个都是普通频率，每个类别 6,000 张训练图像能以至多 $0.5/\sqrt{6000}\approx0.0065$ 的标准误估计它（:numref:`sec_mdl-statistics`）。两个模型还都需要 $K-1=9$ 个数字来表示类别先验。

请注意，这个假设是对全部 $d$ 个特征的一个联合条件；只检查特征对不足以验证它。在单个类别内，假设 $x_1$ 与 $x_2$ 是独立的公平比特，而 $x_3=x_1\oplus x_2$ 在二者恰好一个为 $1$ 时等于 $1$。每一对特征都是独立的，然而第三个特征完全由另外两个决定。结果，模式 $(1,1,1)$ 的真实概率为 $0$，而三个边缘概率的乘积却给它 $\tfrac18$（练习 :exref:`ex_mdl-naive-bayes-xor`）。

若画成有向图，每个变量向它直接影响的变量连一条箭头，则这种因子分解形成星形：标签 $y$ 是每个特征的父节点，特征之间没有边相连（:numref:`fig_mdl-naive-independence`，左）。一个保留特征间条件依赖的更丰富模型会在它们之间添加边（右）。

![条件独立结构。左：在朴素贝叶斯中，标签 $y$ 是每个特征的父节点，特征之间没有边相连，表示 $p(\mathbf x\mid y)=\prod_i p(x_i\mid y)$。右：一个保留特征间条件依赖的模型在特征之间添加边。](../img/mdl-prob-naive-independence.svg)
:label:`fig_mdl-naive-independence`

把因子分解 :eqref:`eq_mdl-naive_assumption` 代入贝叶斯法则，得到*朴素贝叶斯法则* :cite:`Maron.1961`：

$$\hat{y} = \operatorname*{argmax}_y \; p(y) \prod_{i=1}^d p(x_i\mid y).$$
:eqlabel:`eq_mdl-naive_bayes`

对图像而言，这个假设显然是错误的。一件衣服相邻的像素会一起有墨或一起空白，因为它们属于同一只袖子或同一个下摆。下面我们将度量该假设在 Fashion-MNIST 上究竟失败得多严重，以及这种失败对分类器造成了什么影响。

### 一个两词垃圾邮件过滤器

在扩展到 784 个像素之前，让我们先手算最小的例子。考虑一个只检查两个二值特征的邮件过滤器：一条消息是否包含单词“free”，以及是否包含“meeting”。假设我们的训练集有十封邮件（4 封垃圾邮件、6 封普通邮件），计数如下：

| | 垃圾邮件（4 封） | 普通邮件（6 封） |
|---|---|---|
| 包含“free” | 3 | 1 |
| 包含“meeting” | 0 | 4 |

简单计数提供了模型所需的每一个数字。先验为 $\hat p(\text{spam})=4/10=0.4$。单词“free”出现在 $3/4$ 的垃圾邮件和 $1/6$ 的普通邮件中，而“meeting”出现在 $0/4$ 的垃圾邮件和 $4/6$ 的普通邮件中。现在假设一封新邮件包含“free”且不包含“meeting”。它的两个贝叶斯分子为

$$
\text{spam: } 0.4\cdot\tfrac34\cdot\bigl(1-\tfrac04\bigr)=0.30,\qquad
\text{ordinary: } 0.6\cdot\tfrac16\cdot\bigl(1-\tfrac46\bigr)=\tfrac1{30}\approx0.033,
$$

这给出后验垃圾邮件概率 $0.30/(0.30+0.033)=0.90$。用几率来表示，同一计算甚至更透明。每个观测到的特征都把先验几率乘以其似然比——我们在垃圾邮件下看到它的概率除以在普通邮件下看到它的概率：

$$
\begin{aligned}
\frac{p(\text{spam}\mid\mathbf x)}{p(\text{ordinary}\mid\mathbf x)}
&=\underbrace{\frac{0.4}{0.6}}_{\text{prior}}\cdot
\underbrace{\frac{3/4}{1/6}}_{\text{"free"}}\cdot
\underbrace{\frac{1}{2/6}}_{\text{no "meeting"}} \\
&=\frac23\cdot4.5\cdot3=9.
\end{aligned}
$$

$9$ 比 $1$ 的几率对应概率 $9/10$。我们下面构建的 784 像素分类器执行的正是完全相同的计算，只是用 784 个似然比代替两个。我们还会再回到这个小小的过滤器三次：当某个计数为零时、当我们转向对数时，以及当某个特征被重复计数时。

## 通过计数来学习

朴素贝叶斯法则需要类别先验以及每个类别和每个特征的一个概率。这些估计从何而来，计算机又如何在不因数值下溢而丢失的情况下计算 785 个概率的乘积？

### 最大似然与平滑

在我们的垃圾邮件过滤器中，我们只是直接代入了观测到的频率。最大似然为这一选择提供了依据，也揭示了它在何处失效。记 $\theta_{iy}=p(x_i=1\mid y)$ 为特征 $i$ 在类别 $y$ 中被激活的概率。假设类别 $y$ 在 $n$ 个训练样本中出现 $n_y$ 次，特征 $i$ 在其中 $n_{iy}$ 个样本中被激活。在朴素贝叶斯因子分解下，整个训练集的对数似然分解为类别先验的一项，以及每个类别和每个特征各自独立的一项：

$$\sum_y n_y\log p(y)+\sum_{y}\sum_{i=1}^d\Bigl[n_{iy}\log\theta_{iy}+(n_y-n_{iy})\log(1-\theta_{iy})\Bigr].$$

每个方括号项就是偏置为 $\theta_{iy}$ 的硬币抛掷 $n_y$ 次出现 $n_{iy}$ 次正面的对数似然，因此每个参数都可以独立拟合。由于硬币偏置的最大似然估计就是其观测频率（:numref:`sec_mdl-maximum_likelihood`），我们得到 $\hat\theta_{iy}=n_{iy}/n_y$ 和 $\hat p(y)=n_y/n$。

然而原始频率带有严重的隐患。如果特征 $i$ 从未出现在类别 $y$ 的训练样本中，那么 $\hat\theta_{iy}=0$，任何将来激活特征 $i$ 的样本对类别 $y$ 都会得到为 $0$ 的贝叶斯分子，无论它的其他特征怎么说。一个特征就否决了整个类别。我们的两词垃圾邮件过滤器已经有这样一个零：“meeting”在四封训练垃圾邮件中从未出现，因此同时包含“free”和“meeting”的消息得到的垃圾邮件分子为 $0.4\cdot\frac34\cdot0=0$，被完全确定地判为普通邮件。下面我们将检查 Fashion-MNIST 中某个像素在给定类别里从未有墨的频率有多高。

标准的补救办法是*拉普拉斯平滑* :cite:`Laplace.1814`：添加一个特征激活的想象样本和一个特征未激活的想象样本，得到

$$\hat\theta_{iy}=\frac{n_{iy}+1}{n_y+2}.$$

这把每个估计稍微推向 $\tfrac12$，并保证没有任何估计概率会是 $0$ 或 $1$。

拉普拉斯平滑还有一个干净的贝叶斯解释。在 $\theta$ 上的均匀先验下，观测到 $n_y$ 次试验中 $n_{iy}$ 次成功得到后验 $\mathrm{Beta}(n_{iy}+1,\,n_y-n_{iy}+1)$，其均值正是 $(n_{iy}+1)/(n_y+2)$（:numref:`sec_mdl-exponential-family`）；拉普拉斯称之为成功法则。

回到两词垃圾邮件过滤器，平滑把“free”和“meeting”在垃圾邮件中的估计概率变为 $4/6$ 和 $1/6$，在普通邮件中变为 $2/8$ 和 $5/8$，而先验保持 $0.4$。同时包含两个词的消息现在的贝叶斯分子为 $0.4\cdot\frac46\cdot\frac16=0.044$ 和 $0.6\cdot\frac28\cdot\frac58=0.094$，给出 $0.32$ 的垃圾邮件概率而不是 $0$。与此同时，第一封消息（含“free”不含“meeting”）从 $0.90$ 降到 $0.80$，反映了这样一个事实：四封垃圾邮件是“垃圾邮件从不提及会议”的适度证据。

### 对数空间中的得分

即使有平滑，直接计算朴素贝叶斯法则也要乘 $d+1$ 个介于 $0$ 和 $1$ 之间的数，而对图像来说这个乘积小得几乎为零。如果每个因子都是 $\tfrac12$，784 个这样的因子的乘积将是 $2^{-784}\approx10^{-236}$。最小的正单精度浮点数约为 $1.4\cdot10^{-45}$，最小的正双精度数约为 $4.9\cdot10^{-324}$，因此在单精度下乘积会立即下溢为 $0$。双精度能承受 $2^{-784}$，但承受不了我们下面要计算的真实图像得分，其中一些会低到 $10^{-1000}$ 附近。

取对数把乘积变成求和。因为 $\log$ 严格递增，它不改变获胜类别（:numref:`sec_mdl-numerical-stability-conditioning` 一般性地讨论了这一技巧）。把*类别得分* $s_y(\mathbf x)$ 定义为贝叶斯分子的对数，决策规则变为

$$\hat{y} = \operatorname*{argmax}_y \; s_y(\mathbf x),\qquad s_y(\mathbf x)=\log p(y) + \sum_{i=1}^d \log p(x_i\mid y).$$
:eqlabel:`eq_mdl-naive_bayes_log`

785 个对数之和取代了 785 个概率之积，只要没有概率为 $0$（平滑保证了这一点），每一项都保持有限。对未平滑的垃圾邮件过滤器，第一封消息的对数得分为 $\log0.30=-1.20$ 和 $\log\frac1{30}=-3.40$；它们的差 $2.20=\log 9$ 正是我们手算的后验几率的对数。

### 线性决策边界

对于二值特征，类别得分简化为一个惊人的熟悉形式，而这一形式揭示了朴素贝叶斯能够表示哪些分类器。二值特征在激活时贡献 $\log\theta_{iy}$，在未激活时贡献 $\log(1-\theta_{iy})$，因此 $\log p(x_i\mid y)=x_i\log\theta_{iy}+(1-x_i)\log(1-\theta_{iy})$。把乘以 $x_i$ 的项与不乘 $x_i$ 的项分别归并，得到

$$
s_y(\mathbf x)=\mathbf w_y^\top\mathbf x+b_y,\qquad
w_{iy}=\log\frac{\theta_{iy}}{1-\theta_{iy}},\qquad
b_y=\log p(y)+\sum_{i=1}^d\log(1-\theta_{iy}).
$$
:eqlabel:`eq_mdl-naive_bayes_affine`

每个有墨像素加上 $w_{iy}$，即像素 $i$ 在类别 $y$ 中有墨的对数几率，而偏移 $b_y$ 是完全空白图像的得分。因为每个类别得分对 $\mathbf x$ 都是仿射的，任意两个类别之间的决策边界（即它们得分相等之处）是一个超平面 :cite:`Bishop.2006`。这是本节中值得记住的两个结果中的第一个：伯努利朴素贝叶斯是与 softmax 回归属于同一族的线性分类器，参数数组的形状完全相同（$784\times10$ 个权重和 $10$ 个偏移）。两种方法的区别只在于如何选择这些数字——通过计数频率，还是通过对 $p(y\mid\mathbf x)$ 运行梯度下降。对于两个类别，后验简化为得分差的 sigmoid，$p(y=1\mid\mathbf x)=\operatorname{sigmoid}\bigl((\mathbf w_1-\mathbf w_0)^\top\mathbf x+b_1-b_0\bigr)$，其形式与逻辑回归完全相同（练习 :exref:`ex_mdl-naive-bayes-discussion-after-eqref-eq`）。

边界是否保持线性取决于特征分布。高斯朴素贝叶斯把类别 $y$ 中的每个连续特征 $x_i$ 建模为均值为 $\mu_{iy}$、方差为 $\sigma_{iy}^2$ 的高斯分布，向类别得分贡献 $-(x_i-\mu_{iy})^2/(2\sigma_{iy}^2)$。如果所有特征在所有类别中共享相同的方差，那么 $x_i^2$ 项在每个得分中都相同，在每次成对比较中相互抵消，留下线性边界。若方差随类别而变，$x_i^2$ 项得以保留，边界在每个 $x_i$ 上变成二次的，但仍没有交叉项 $x_ix_j$（练习 :exref:`ex_mdl-naive-bayes-gaussian-boundaries`）。

高斯情形让我们能可视化拟合方法有多重要。在 :numref:`fig_mdl-naive-genvdisc` 中，两个特征在每个类别内都强烈相关，使两团点云沿对角线倾斜。朴素贝叶斯用轴对齐的高斯拟合每个类别（两个类别方差相等，因此其边界是一条直线）。由于轴对齐的椭圆忽略了倾斜，所得的边界横切两团点云，将 19% 的点分错。右图展示了用足够数据直接拟合 $p(y\mid\mathbf x)$ 得到的线性边界。它与倾斜方向一致，达到 7% 的错误率，这对该问题是优化的：任何类型的分类器都无法做得更好。

![同一数据上通往线性分类器的两条路径，其中两个特征在每个类别内相关。左：朴素生成式拟合把每个类别建模为特征独立的高斯（椭圆为一倍和二倍标准差），并通过贝叶斯法则导出边界。右：直接对 $p(y\mid\mathbf x)$ 拟合的线性边界。错误率为等先验下的总体值。](../img/mdl-prob-naive-genvdisc.svg)
:label:`fig_mdl-naive-genvdisc`

从历史上看，文本而非像素一直是朴素贝叶斯的旗舰应用：一个真正的垃圾邮件过滤器不过是我们两词例子扩展到数万个单词 :cite:`Manning.Raghavan.Schutze.2008`。文档既可以用出现了哪些单词来表示，也可以用每个单词出现多少次来表示，而两种情况下类别得分都是线性的。这里我们仍以像素为主；练习 :exref:`ex_mdl-naive-bayes-two-event-models` 会展开两种文本事件模型，并展示它们在同一文档上如何可能给出不同结论。

## 用计数处理 Fashion-MNIST

两词垃圾邮件过滤器很容易手算核对。同样的简单计数在 784 个明显相关的像素上是否仍然有效，只能通过尝试来判定，而 Fashion-MNIST 让我们能把结果直接与在完全相同图像上的 softmax 回归比较。

### 二值像素

Fashion-MNIST :cite:`Xiao.Rasul.Vollgraf.2017` 包含横跨十个服装类别的 60,000 张训练图像和 10,000 张测试图像，每张是 $28\times28$ 的灰度网格（:numref:`sec_fashion_mnist`）。由于背景像素严格为 $0$，我们可以把每幅图像转成二值向量：像素 $i$ 为正（属于服装）处令 $x_i=1$，背景处令 $x_i=0$。加载器为两个划分提供原始图像，我们将其展平为 784 个二值特征的向量。

```{.python .input #naive-bayes-load}
#@tab mxnet
data = d2l.FashionMNIST()
def binarize(images):  # 1 where the pixel belongs to the garment
    return (images.reshape(-1, 784) > 0).astype(np.float32)

X, Y = (a.asnumpy() for a in data.read(train=True))
X_test, Y_test = (a.asnumpy() for a in data.read(train=False))
X, X_test = binarize(X), binarize(X_test)
print(X.shape, X_test.shape, f'ink fraction {X.mean():.2f}')
```

```{.python .input #naive-bayes-load}
#@tab pytorch
data = d2l.FashionMNIST()
def binarize(images):  # 1 where the pixel belongs to the garment
    return (images.reshape(-1, 784) > 0).astype(np.float32)

X, Y = binarize(data.train.data.numpy()), data.train.targets.numpy()
X_test, Y_test = binarize(data.val.data.numpy()), data.val.targets.numpy()
print(X.shape, X_test.shape, f'ink fraction {X.mean():.2f}')
```

```{.python .input #naive-bayes-load}
#@tab tensorflow
data = d2l.FashionMNIST()
def binarize(images):  # 1 where the pixel belongs to the garment
    return (images.reshape(-1, 784) > 0).astype(np.float32)

(X, Y), (X_test, Y_test) = data.train, data.val
X, X_test = binarize(X), binarize(X_test)
print(X.shape, X_test.shape, f'ink fraction {X.mean():.2f}')
```

```{.python .input #naive-bayes-load}
#@tab jax
data = d2l.FashionMNIST()
def binarize(images):  # 1 where the pixel belongs to the garment
    return (images.reshape(-1, 784) > 0).astype(np.float32)

(X, Y), (X_test, Y_test) = data.train, data.val
X, X_test = binarize(X), binarize(X_test)
print(X.shape, X_test.shape, f'ink fraction {X.mean():.2f}')
```

大约一半的像素有墨。每个类别有 6,000 张训练图像和 1,000 张测试图像，因此估计先验为均匀的 $0.1$，对每个类别得分加上相同的常数；我们在代码中保留先验项，以便实现保持一般性。

### 模板与样本

训练只需要两个计数：每个类别中的图像数 $n_y$，以及这些图像中每个像素有墨的图像数 $n_{iy}$。下面的单元把拉普拉斯平滑后的估计 $\hat\theta_{iy}$ 存入 `P_xy`，每行一个类别。同时，它回答了我们关于平滑提出的实际问题：一个类别的训练图像中有多少像素从未有墨，又有多少测试图像恰好给其中之一着墨？

```{.python .input #naive-bayes-train}
n_y = np.bincount(Y, minlength=10)              # images per class
n_x = np.stack([X[Y == y].sum(axis=0) for y in range(10)])
P_y = n_y / n_y.sum()                           # prior p(y)
P_xy = (n_x + 1) / (n_y + 2)[:, None]           # smoothed theta_iy
print('prior:', P_y)
print('never-inked pixels per class:', (n_x == 0).sum(axis=1))
unseen = (X_test * (n_x[Y_test] == 0)).sum(axis=1) > 0
print('test images inking one of their class:', unseen.sum())
```

这里的零计数相当罕见：十个类别中有四个完全没有，长裤有 13 个，运动鞋有 57 个（因为运动鞋是平的，让画框顶部保持空白）。在整个测试集中，只有 5 幅图像给一个其真实类别在训练中从未着墨的像素着墨。若没有平滑，这五幅图像中的每一幅都会为其真实类别得到 $-\infty$ 的得分，无论其他 783 个像素多么强烈地支持它，都会被分错。

由于 `P_xy` 的每一行记录了训练图像中每个像素有墨的比例，我们可以把十行重新塑形为 $28\times28$ 的图像，看看模型为每个服装类别学到了什么。

```{.python .input #naive-bayes-templates}
d2l.show_images(P_xy.reshape(10, 28, 28), 2, 5,
                titles=data.text_labels(range(10)), cmap='gray');
```

所得的模板看起来像十种服装的柔和、模糊的轮廓。因为每个模板不过是其类别的逐像素平均值，这种模糊反映了服装形状和位置的真实变化。任何匹配数据逐像素频率的模型，无论是否假设独立，都会产生完全相同的模板；模糊属于数据，而不属于假设。朴素假设额外添加的论断是：这些平均值连同先验就是我们所要知道的全部。要看看这一论断意味着什么，我们可以通过为每个像素以概率 $\hat\theta_{iy}$ 抛一枚独立硬币，从模型中抽取合成图像。

```{.python .input #mdl-naive-bayes-templates-and-samples-1}
rng = np.random.default_rng()
samples = (rng.random((1000, 10, 784)) < P_xy).astype(np.float32)
d2l.show_images(samples[0].reshape(10, 28, 28), 2, 5,
                titles=data.text_labels(range(10)), cmap='gray');
```

每个样本都抓住了正确的整体轮廓，但边缘参差不齐、布满斑点，因为每个边界像素都由它自己独立的硬币抛掷决定。我们可以直接量化这种视觉差异。扫描真实图像的一行，有墨与背景只切换少数几次；在模型样本中它们应当切换得频繁得多。下面我们比较训练集和每个类别 1,000 个生成样本上的整体着墨比例，以及每行平均的有墨到背景切换次数。

```{.python .input #mdl-naive-bayes-templates-and-samples-2}
def switches(images):  # ink/background changes along a row, mean per row
    return np.abs(np.diff(images.reshape(-1, 28, 28), axis=2)).sum(axis=2).mean()

print(f'ink fraction: data {X.mean():.3f}, samples {samples.mean():.3f}')
print('switches per row, data:   ',
      np.round([switches(X[Y == y]) for y in range(10)], 1))
print('switches per row, samples:',
      np.round([switches(samples[:, y]) for y in range(10)], 1))
```

样本携带与真实数据相同的总着墨量，这是必然的，因为每个像素都有正确的边缘概率。然而它们在墨与背景之间跳变得频繁得多：套头衫大约每行 5 次切换而不是 3 次，凉鞋和包大约 8 次而不是 3 次。真实服装有平滑的轮廓，因为相邻像素倾向于一致，而这种局部一致性正是独立性假设所丢弃的。

### 检验该假设

生成的样本显示了独立性假设在整个图像上失败；一对像素就能用具体数字把它钉住。考虑套头衫下摆处沿第 26 行、第 14 列和第 15 列的两个相邻像素。如果这两个像素在给定类别下条件独立，那么两个都有墨的套头衫比例应等于它们各自着墨比例的乘积。让我们把这个乘积与训练套头衫和 1,000 个采样套头衫中的实际联合频率进行比较。

```{.python .input #mdl-naive-bayes-checking-the-assumption}
i, j = 26 * 28 + 14, 26 * 28 + 15     # two neighbouring hem pixels
for name, Z in (('data', X[Y == 2]), ('model', samples[:, 2])):
    p_i, p_j, both = Z[:, i].mean(), Z[:, j].mean(), (Z[:, i] * Z[:, j]).mean()
    print(f'{name:5s}: P(i)={p_i:.2f}  P(j)={p_j:.2f}  '
          f'P(i)P(j)={p_i * p_j:.2f}  P(i,j)={both:.2f}')
```

每个像素在大约 55% 的套头衫中有墨。在独立假设下，两者同时有墨的比例应为 $0.55\times0.55\approx30\%$。在实际数据中，54% 的套头衫两者都有墨——几乎和任一单个像素的着墨频率一样高。套头衫的下摆要么到达第 26 行，要么在此之上下就停了，因此这两个相邻像素几乎就像一个被记录了两次的特征。模型的样本按构造恰好匹配该乘积。

### 测试精度

为了对测试集分类，我们使用仿射形式 :eqref:`eq_mdl-naive_bayes_affine`。我们从 `P_xy` 和 `P_y` 计算权重 $w_{iy}$ 和偏移 $b_y$，在一次矩阵乘法中为每幅测试图像对全部十个类别打分，并保存预测以供后续分析。softmax 回归以完全相同形式的得分达到了约 83% 的精度；改用计数我们要放弃多少？

```{.python .input #naive-bayes-predict}
W = np.log(P_xy) - np.log1p(-P_xy)              # w_iy, log-odds per pixel
b = np.log1p(-P_xy).sum(axis=1) + np.log(P_y)   # b_y, score of a blank image
s = X_test @ W.T + b                            # s_y(x), shape (10000, 10)
pred = s.argmax(axis=1)
print(f'test accuracy {(pred == Y_test).mean():.4f}, training accuracy '
      f'{((X @ W.T + b).argmax(axis=1) == Y).mean():.4f}')
```

朴素贝叶斯把大约 71% 的测试图像分类正确，远高于随机猜测 10% 的基线。因为计数不涉及随机性，这个数字在每次运行中完全确定；稍后我们将为其抽样不确定性加上误差棒。

训练精度同样有信息量。在用于拟合它的 60,000 张图像上，模型有 72% 的时候是对的——仅比在未见过的测试图像上高一个百分点。一个过拟合训练集的模型会在这两者之间显示出很大的差距；而这里几乎没有差距。因此这些错误不是由训练数据不足造成的。模型在自己的训练集上犯的错误与在新图像上相同，因为它的假设过于受限：用 :numref:`sec_mdl-statistics` 的语言来说，误差主要由偏差而非方差主导。收集更多图像几乎不会改变结果。我们需要的是更好的一组参数，而下面与 softmax 回归的对比将证实：在完全相同的模型族内，存在一个好得多的线性分类器。

这些对数得分也让我们能检查如果直接计算原始乘积 :eqref:`eq_mdl-naive_bayes` 会发生什么。由于每个得分都是一个贝叶斯分子的自然对数，除以 $\log 10$ 就得到它的以 10 为底的指数。让我们把分子与最小正单精度数和最小的*正规*双精度数（低于它双精度就开始损失精度）进行比较。

```{.python .input #mdl-naive-bayes-test-accuracy-1}
log10 = s / np.log(10)                     # decimal exponent of each numerator
print(f'log10 of the numerators: largest {log10.max():.0f}, smallest '
      f'{log10.min():.0f}, median best {np.median(log10.max(axis=1)):.0f}')
f32 = -149 * np.log(2)     # log of 2**-149, the smallest positive float32
f64 = -1022 * np.log(2)    # log of 2**-1022, the smallest normal float64
print(f'images whose best numerator underflows float32: '
      f'{(s.max(axis=1) < f32).mean():.2f}')
print(f'numerators below the smallest normal float64: {(s < f64).mean():.2f}, '
      f'images whose best one is: {(s.max(axis=1) < f64).mean():.4f}')
print(f'accuracy of the raw float64 product: '
      f'{(np.exp(s).argmax(axis=1) == Y_test).mean():.4f}')
```

贝叶斯分子大约从 $10^{-32}$ 跨度到 $10^{-1000}$，典型图像的获胜类别位于 $10^{-81}$ 附近。对 96% 的测试图像，甚至十个分子中最大的也低于最小正单精度浮点数，因此原始单精度乘积会看到十个零，完全无法对它们分类。在双精度下，44% 的分子低于最小正规 float64，尽管其中几乎全部属于落败的类别。最大的分子除万分之一的三幅图像外都保持可表示，因此原始 float64 乘积与对数空间精度相差不超过万分之一幅图像。尽管如此，双精度承受 784 个像素的余量有限：典型获胜得分在 $10^{-81}$，若输入长度翻两番，float64 也会下溢。在对数空间中工作则让每个得分都舒适地处于普通浮点范围内。

## 评估分类器

71% 的头条精度立刻引出三个问题。这个估计有多精确？剩余的 29% 由哪些混淆构成？我们能否信任分类器报告的概率？

### 误差棒

我们的测试精度是对 10,000 幅随机测试图像的平均，因此不同的测试样本会产生略有不同的数字。每幅测试图像产生一个伯努利结果，对或错。这正是开篇本章的那枚硬币，每幅测试图像抛一次，因此观测精度 $\hat p$ 是 $n$ 次抛掷的样本均值，标准误为 $\sqrt{\hat p(1-\hat p)/n}$（:numref:`sec_mdl-statistics`）。对于 $\hat p=0.706$ 和 $n=10{,}000$，

$$\sqrt{\frac{0.706\cdot0.294}{10^4}}\approx0.0046,\qquad 1.96\times0.0046\approx0.009,$$

给出一个在任一方向延伸约 $0.9$ 个百分点的 95% 置信区间。自助法（:numref:`sec_mdl-statistics`）提供了第二个无需公式的检验：我们对测试图像有放回地重采样，在每个重采样上重新计算精度，并取所得分布中间的 95%。

```{.python .input #mdl-naive-bayes-calibration-1}
rng = np.random.default_rng()
correct = pred == Y_test                           # per-image 0/1 outcomes
n, p = len(correct), correct.mean()
boot = correct[rng.integers(0, n, (1000, n))].mean(axis=1)  # 1,000 resamples
print(f'accuracy {p:.4f}, bootstrap 95% interval '
      f'({np.percentile(boot, 2.5):.3f}, {np.percentile(boot, 97.5):.3f})')
print(f'binomial half-width 1.96 se = {1.96 * np.sqrt(p * (1 - p) / n):.4f}')
```

自助区间大约从 0.70 到 0.715，与二项半宽 $0.009$ 相符。因此我们应把精度报告为 $71\%\pm0.9$ 个百分点；“70.59%”中小数点后的数字是抽样噪声。注意，在完全相同的测试集上比较两个分类器时，它们的错误是相关的，因此对逐图像差异做配对分析要比比较两个单独的置信区间锐利得多（练习 :exref:`ex_mdl-naive-bayes-paired-comparison`）。

### 混淆与权重

总体精度告诉我们分类器出错的频率；:numref:`sec_classification` 的混淆矩阵告诉我们它*如何*出错。遵循 :numref:`sec_softmax_scratch` 的约定，行对应预测类别，列对应真实类别，因此每一列追踪某个服装的 1,000 张测试图像最终去了哪里。

```{.python .input #mdl-naive-bayes-calibration-2}
conf = np.zeros((10, 10), dtype=int)
np.add.at(conf, (pred, Y_test), 1)       # N[i, j]: class j predicted as i
print(conf)
```

一张 $10\times10$ 的计数表在我们抽出其最大错误时更易读。下面我们打印六个最大的非对角项，格式为真实类别到预测类别，以及每个类别的个体精度（其对角项除以其列和）。

```{.python .input #mdl-naive-bayes-confusions-and-weights-1}
names = data.text_labels(range(10))
off = conf - np.diag(np.diag(conf))      # errors only
order = np.argsort(off, axis=None, kind='stable')[::-1][:6]  # largest first
pairs = [f'{names[t]}->{names[q]} {off[q, t]}'  # true -> predicted
         for q, t in zip(*np.unravel_index(order, off.shape))]
print(', '.join(pairs[:3]))
print(', '.join(pairs[3:]))
print('per-class accuracy:', np.round(np.diag(conf) / conf.sum(axis=0), 2))
```

错误高度集中。外套被误分为套头衫 372 次，套头衫被误分为外套 242 次；衬衫被误分为套头衫、外套和 T 恤各超过 200 次；凉鞋被误分为运动鞋 232 次。长裤（91%）和运动鞋（89%）容易，而外套（48%）和衬衫（17%）难得多。这些正是 softmax 回归在 :numref:`sec_softmax_scratch` 中挣扎的同样两个混淆组——四种上身服装和三种鞋类——但计数模型在上身组上表现得差得多：softmax 回归识别衬衫的比例为 40% 到 60%，而朴素贝叶斯只有大约六分之一。

71% 是否就是二值像素上线性分类器的上限？softmax 回归定义了完全相同形式的超平面，但通过最小化 $p(y\mid\mathbf x)$ 的交叉熵来选择权重。让我们用同样的小批量随机梯度下降在这些相同的二值像素上训练 softmax 回归，使唯一的区别在于拟合过程。更新使用 :numref:`sec_softmax` 的结果：交叉熵对 logits 的梯度就是预测概率向量减去独热标签。

```{.python .input #mdl-naive-bayes-confusions-and-weights-2}
rng = np.random.default_rng()
W_sr, b_sr = np.zeros((10, 784)), np.zeros(10)
for epoch in range(20):                  # minibatches of 256 images
    for idx in np.array_split(rng.permutation(len(X)), len(X) // 256):
        O = X[idx] @ W_sr.T + b_sr                   # logits
        E = np.exp(O - O.max(axis=1, keepdims=True))
        G = E / E.sum(axis=1, keepdims=True) - np.eye(10)[Y[idx]]
        W_sr -= 0.05 * G.T @ X[idx] / len(idx)       # mean-loss gradient
        b_sr -= 0.05 * G.mean(axis=0)
pred_sr = (X_test @ W_sr.T + b_sr).argmax(axis=1)
conf_sr = np.zeros((10, 10), dtype=int)
np.add.at(conf_sr, (pred_sr, Y_test), 1)
print(f'accuracy: softmax regression {(pred_sr == Y_test).mean():.3f}, '
      f'naive Bayes {(pred == Y_test).mean():.3f}')
print('pullover<->coat errors: softmax regression',
      conf_sr[2, 4] + conf_sr[4, 2], 'naive Bayes', conf[2, 4] + conf[4, 2])
```

softmax 回归达到约 83% 的精度，比朴素贝叶斯领先十二个百分点，并把套头衫与外套之间的错误大致减半。因此线性模型族本身不是瓶颈；差距完全来自计数设置权重的方式。我们在下一步检查校准时会精确指出计数为何会扭曲这些权重。

首先，直接观察朴素贝叶斯的权重可以显示分类器依靠哪些特征来区分两个类别。套头衫与外套之间的得分差是一个仿射函数，权重向量为 $\mathbf w_{\text{pullover}}-\mathbf w_{\text{coat}}$：每当像素 $i$ 有墨而非空白时，它就把得分按该向量的第 $i$ 个元素向套头衫方向推移。让我们把这个差向量画成 $28\times28$ 的图像，红色偏向套头衫，蓝色偏向外套，并打印其最大元素及对应的底层计数。

```{.python .input #mdl-naive-bayes-confusions-and-weights-3}
w = (W[2] - W[4]).reshape(28, 28)        # pullover minus coat, in nats
m = np.abs(w).max()
d2l.plt.imshow(w, cmap='RdBu_r', vmin=-m, vmax=m)
d2l.plt.colorbar()
k = np.abs(w).argmax()
print(f'largest |weight| {m:.1f} nats at row {k // 28}, column {k % 28}: '
      f'inked in {n_x[2, k]:.0f} pullovers and {n_x[4, k]:.0f} coats')
```

红色像素沿着图像两侧并横跨顶部几行分布，那里套头衫比外套更有墨。蓝色像素填充躯干，权重接近 $-1$，但把这些蓝色像素在有墨时解读为外套的强证据是错误的。记住每个权重衡量的是一个有墨像素*相对于*空白像素的得分。躯干像素在大约 99% 的套头衫和超过 99.5% 的外套中有墨，因此看到它有墨几乎不改变结果——大约 $-0.01$ 奈特。权重 $-1$ 实际上是模型在罕见情况下躯干像素被留空时，为支持套头衫而加上的。实践中，决策是沿两侧做出的。与此同时，单个最大的权重约 3 奈特，位于一个角落，那里大约有二十件套头衫和零件外套有墨，这意味着它的量级很大程度上由拉普拉斯伪计数而非充足数据控制。

在我们进一步批评生成式拟合之前，请注意它相对于判别式模型的一个真正优势。如果测试时某些像素缺失，比如被遮挡物挡住，朴素贝叶斯只需从乘积中丢弃它们的因子。在生成式模型下这是数学上精确的，因为把 $p(x_i\mid y)$ 对未观测 $x_i$ 的两个取值边缘化求和为 $1$。softmax 回归没有相应的边缘化规则，必须为缺失像素填补数值（练习 :exref:`ex_mdl-naive-bayes-missing-pixels`）。

### 校准

类别得分的作用不止是对十个类别排序。对它们取指数可恢复贝叶斯分子，归一化则可恢复我们先前丢弃的分母 $p(\mathbf x)$，因此模型的后验概率正是其得分的 softmax：

$$p(y\mid\mathbf x)=\frac{\exp s_y(\mathbf x)}{\sum_{y'}\exp s_{y'}(\mathbf x)}.$$

因此每个预测都附带一个声明的置信度，即这些后验概率中最大的那个。正如 :numref:`sec_classification` 中所述，当分类器声明的置信度与经验频率相符时，它就是*校准的*：在所有以置信度 $c$ 做出的预测中，应有比例 $c$ 实际正确。为了检验校准，我们把测试图像分成置信度区间，并比较每个区间中平均声称置信度与实际精度。

*期望校准误差*（ECE）把这张表浓缩为单个数字：各区间中声称置信度与达到精度之差的加权平均，权重为每个区间中测试图像的比例。下面我们以数值稳定的形式计算 softmax，即先减去最大得分（:numref:`subsec_mdl-stable-softmax`），并且还打印最高与次高类别得分之间的中位差距。

```{.python .input #mdl-naive-bayes-calibration-3}
post = np.exp(s - s.max(axis=1, keepdims=True))      # softmax, stably
post /= post.sum(axis=1, keepdims=True)
c = post.max(axis=1)                                 # claimed confidence
print(f'mean confidence {c.mean():.3f}, accuracy {correct.mean():.3f}')
edges, ece = [0, 0.9, 0.99, 0.999, 1], 0
for lo, hi in zip(edges[:-1], edges[1:]):
    m = (c > lo) & (c <= hi)
    ece += m.mean() * abs(c[m].mean() - correct[m].mean())
    print(f'({lo}, {hi}]: {m.sum():5d} images, claimed {c[m].mean():.3f}, '
          f'achieved {correct[m].mean():.3f}')
top2 = np.sort(s, axis=1)[:, -2:]
print(f'ECE {ece:.2f}, median top-two score gap '
      f'{np.median(top2[:, 1] - top2[:, 0]):.0f} nats')
```

结果令人震惊：模型平均声称 99% 的置信度，却只有 71% 的预测正确。大约 92% 的测试图像落入最高区间，那里模型声称精确到小数点后三位的确定性，却只有约 73% 的时候是对的。在三个较低区间，它声称 73% 到 99.6% 的置信度，却只达到 35% 到 42% 的精度。因为每个区间都过度自信，期望校准误差等于平均置信度与精度之间的差距，约 0.29——相比之下 :numref:`sec_classification` 中 softmax 回归低于 0.03。置信度的排序仍然携带有用信号，因为精度随区间递增，但声明的概率不能按面值采信。

罪魁祸首是我们在套头衫下摆看到的同一现象：相关像素被当作独立的证据片段来计数。这种失败最简单的版本是一个特征被重复若干次，而算术只需三行。考虑两个类别，先验为 $\pi_0$ 和 $\pi_1$，一个特征 $x$ 的似然比为 $r(x)=p(x\mid y=1)/p(x\mid y=0)$。假设我们的数据集包含 $x$ 的 $k$ 个完全相同的副本。因为所有 $k$ 个副本总是一致，它们携带的信息不超过单个副本，因此真实的对数后验几率为 $\log(\pi_1/\pi_0)+\log r(x)$。然而朴素贝叶斯把这些副本当作条件独立，乘以 $k$ 个相同的因子 $p(x\mid y)$，并报告

$$\log\frac{\pi_1}{\pi_0}+k\log r(x).$$

重复的证据把对数几率乘以 $k$。当先验相等时，把对数几率乘以一个正常数从不改变其符号，因此朴素贝叶斯对每个 $k$ 都预测完全相同的类别，却声称后验几率为 $\bar r^k$，而正确值为 $\bar r$，其中 $\bar r=\max(r,1/r)$。这是本节中值得记住的第二个结果：排序得以保留，而置信度崩塌。

一个具体数字让这种膨胀变得生动。取一个 80% 的时候正确的线索，$p(x=1\mid y=1)=0.8$ 且 $p(x=1\mid y=0)=0.2$，于是线索激活时 $r=4$。单个副本给出正确的置信度 $0.80$。存储两、三、四、五个副本会把朴素贝叶斯声称的置信度推到 $0.94$、$0.985$、$0.996$ 和 $0.999$，尽管它的预测仍然只有 80% 的时候正确。在我们的两词垃圾邮件过滤器中复制单词“free”也会做同样的事：第一封消息的几率从 $9$ 跳到 $\frac23\cdot4.5^2\cdot3=40.5$，把其声称的垃圾邮件概率提高到 $0.976$。

注意不要夸大排序有多安全：上面的论证依赖于相等的先验，这个告诫很重要。先验几率 $\pi_1/\pi_0=1/5$ 且 $r=4$ 时，单个副本给出后验几率 $4/5$，正确预测类别 $0$；两个副本给出 $16/5$，把预测翻转为类别 $1$。重复的证据可能压倒一个本不应被单次观测推翻的先验。只有当证据已与先验一致，或单个副本本身就超过它时，排序才保持完整。

在 Fashion-MNIST 上，784 个像素并非彼此的字面副本，但其中大片区域紧密相关。我们下摆的两个像素几乎就像一个被计数两次的特征，而数十个这样的相关区域堆积起来，在最高与次高类别得分之间造成约 60 奈特的中位差距。由于 $e^{-60}\approx10^{-26}$，softmax 把 60 奈特的差距变成 $1.000$ 的报告置信度。朴素贝叶斯尽管极度过度自信，却仍能有效地对类别排序，这是该模型的经典性质 :cite:`Domingos.Pazzani.1997`。即便如此，排序也并非完全无损：相关区域大小不一，因此一片广阔的多余像素区域很容易压倒一片携带独立信息的较小区域。这种失衡是对 softmax 回归损失十二个百分点的一个合理解释，因为 softmax 回归可以降低那些仅仅重复邻居的像素的权重，不过我们的实验本身并未分离出这一机制。

过度自信有一个非常简单的后验修正，我们这里只提其名。温度缩放（:numref:`sec_classification`）把每个类别得分除以一个在留出验证数据上拟合的标量 $T$，完全保持类别排序不变；对于 $k$ 个相同副本和相等先验，令 $T=k$ 可恢复精确后验。练习 :exref:`ex_mdl-naive-bayes-temperature-scaling` 为我们的计数模型拟合 $T$。过度自信也并非朴素贝叶斯独有：深度神经网络也可能遭受同样的偏差，尽管程度通常较轻，并取决于其架构和训练配方 :cite:`Guo.Pleiss.Sun.Weinberger.2017`，因此对任何其概率将驱动决策的分类器，做可靠性检验都是良好实践。

还有一个自然的问题悬而未决。每类 6,000 张图像时，判别式拟合轻松获胜。然而训练样本很少时，排序常常反转：:citet:`Ng.Jordan.2002` 证明了朴素贝叶斯参数在维数 $d$ 的对数级样本数后收敛，而逻辑回归可能需要线性于 $d$ 的样本数。练习 :exref:`ex_mdl-naive-bayes-generative-vs-discriminative` 在套头衫和外套上探讨这一交叉点。

## 小结

贝叶斯法则把每个类别如何产生其输入的生成式模型变成分类器，但在 $10^{236}$ 幅二值图像上估计一个不受限制的 $p(\mathbf x\mid y)$ 表是不可能的。假设特征在给定类别下条件独立，模型就化简为每个类别和每个特征一个频率，并由一个拉普拉斯伪计数平滑，于是训练归结为计数。由于朴素贝叶斯分子的对数在二值特征上是仿射的，伯努利朴素贝叶斯是与 softmax 回归属于完全相同模型族的线性分类器。

在 Fashion-MNIST 上，这个计数分类器达到约 $71\%\pm0.9$ 个百分点，比直接在相同二值像素上拟合的 softmax 回归低十二个点。它报告 99% 的平均置信度，因为相关像素被当作独立证据，而重复证据会把对数几率相乘。这种极端的过度自信说明了为什么只要分类器的概率在实践中被使用，就应检验校准。

## 练习

1. **XOR 与朴素假设。** 四个点 $(0,0)$、$(0,1)$、
   $(1,0)$ 和 $(1,1)$ 携带标签 $y=x_1\oplus x_2$，即 $0$、$1$、
   $1$ 和 $0$。每个点在训练集中出现一次。
    1. 计算 $p(y)$ 和 $\theta_{iy}=p(x_i=1\mid y)$ 的最大似然估计，
       以及全部四个点的类别得分。朴素贝叶斯法则
       :eqref:`eq_mdl-naive_bayes` 做出哪些预测？
    1. 利用得分的仿射形式
       :eqref:`eq_mdl-naive_bayes_affine`，证明任何伯努利朴素贝叶斯参数选择都无法把四个点全部分类正确。
       为什么退化参数 $\theta_{iy}\in\{0,1\}$ 帮不上忙？（每个类别必须
       给其自己的两个点正概率。）
    1. 把两个因子 $p(x_1\mid y)\,p(x_2\mid y)$ 替换为联合表
       $p(x_1,x_2\mid y)$。用贝叶斯网络的语言
       :cite:`Koller.Friedman.2009`，这添加了
       :numref:`fig_mdl-naive-independence` 右图所示的
       $x_1$ 与 $x_2$ 之间的边。从四个点估计这个模型，并证明它
       能正确分类它们。为什么它的类别得分不再是 $\mathbf x$ 的仿射函数？
    1. 在一个类别内，令 $x_1$ 与 $x_2$ 是独立的公平比特，并令
       $x_3=x_1\oplus x_2$。证明三个特征中的每一对都
       独立。把八种模式各自的概率与三个边缘概率的乘积
       进行比较。为什么检查一个类别内所有
       成对相关性不能确认假设
       :eqref:`eq_mdl-naive_assumption`？
   :exlabel:`ex_mdl-naive-bayes-xor`

1. **作为逻辑回归的朴素贝叶斯。** 考虑两个类别
   $y\in\{0,1\}$，先验为 $\pi_1=p(y=1)$，伯努利参数为
   $\theta_{iy}=p(x_i=1\mid y)$。
    1. 证明朴素贝叶斯后验为
       $p(y=1\mid\mathbf x)=\operatorname{sigmoid}(\mathbf w^\top\mathbf x+b)$，
       其中 $\operatorname{sigmoid}(z)=1/(1+e^{-z})$，且
       $w_i=\log\frac{\theta_{i1}(1-\theta_{i0})}{\theta_{i0}(1-\theta_{i1})}$。
       用 $\theta_{iy}$ 和 $\pi_1$ 表示 $b$。对于一个在类别 $1$ 中比在类别
       $0$ 中更有墨的像素，$w_i$ 是什么符号？
    1. 反过来，证明每一对 $(\mathbf w,b)$ 都来自某个
       $\theta_{iy}\in(0,1)$ 和 $\pi_1\in(0,1)$ 的选择。因此朴素贝叶斯与
       逻辑回归定义同一组后验，区别只在于如何拟合它。
    1. 假设训练集的两个类别线性可分。
       当分离的 $(\mathbf w,b)$ 乘以因子 $t\to\infty$ 时，逻辑回归的条件似然如何变化？
       这对 $(\mathbf w,b)$ 的最大似然估计意味着什么？
       在相同数据上，带拉普拉斯平滑的朴素贝叶斯返回哪个 $(\mathbf w,b)$？
   :exlabel:`ex_mdl-naive-bayes-discussion-after-eqref-eq`

1. **高斯类条件分布。** 单个特征有
   $x\mid y=0\sim\mathcal N(0,1)$ 和 $x\mid y=1\sim\mathcal N(0,4)$，两个
   类别的先验均为 $1/2$。
    1. 求贝叶斯分类器分配给类别 $1$ 的 $x$ 集合。
       为什么 $x$ 上没有任何阈值能产生这个集合？哪个变换后的
       特征能把边界变成阈值？
    1. 在 $d$ 维中，具有类别特定方差的高斯朴素贝叶斯
       的类别得分为
       $$\log p(y)-\sum_{i=1}^d\left[\frac{(x_i-\mu_{iy})^2}{2\sigma_{iy}^2}+\frac12\log\left(2\pi\sigma_{iy}^2\right)\right].$$
       证明两个类别之间的边界是一个没有交叉项 $x_ix_j$ 的二次曲面。
    1. 二维中的两个类别具有相等先验和
       类条件分布 $\mathcal N(\mathbf 0,\boldsymbol\Sigma_+)$ 与
       $\mathcal N(\mathbf 0,\boldsymbol\Sigma_-)$，其中
       $\boldsymbol\Sigma_\pm=\left(\begin{smallmatrix}1&\pm\rho\\\pm\rho&1\end{smallmatrix}\right)$，
       对某个 $0<\rho<1$。证明两个类别得分之差
       为 $2\rho x_1x_2/(1-\rho^2)$，因此贝叶斯分类器恰在 $x_1x_2>0$ 时分配
       类别 $+$，并且每个单独的得分也
       依赖于 $x_1^2+x_2^2$。两个类别具有相同的边缘分布，因此
       高斯朴素贝叶斯即使数据无限也处于随机水平。在
       $\mathcal N(\mathbf 0,\boldsymbol\Sigma_+)$ 下，
       $P(x_1x_2>0)=\frac12+\frac1\pi\arcsin\rho$（Sheppard 公式）。求
       贝叶斯误差作为 $\rho$ 的函数，并对
       $\rho=0.1$ 和 $\rho=0.9$ 求值。
    :exlabel:`ex_mdl-naive-bayes-gaussian-boundaries`

1. **文本的两种事件模型。** 词表 $V$ 有四个单词
   *goal*、*match*、*vote* 和 *poll*。训练集包含三篇
   体育文档，“goal goal match”、“goal match match”和“match vote”，
   以及三篇政治文档，“vote poll poll”、“vote vote match”和
   “poll vote”。多项式模型把文档视为从 $V$ 上的类别特定分布
   独立抽取单词的序列。伯努利模型对 $V$ 的每个单词
   只记录它是否出现在文档中。
    1. 用拉普拉斯平滑估计两个模型。对于多项式
       模型，给一个类别的每个单词计数加 $1$，给该类别
       总计数加 $|V|$。对于伯努利模型，用
       $(n_{iy}+1)/(n_y+2)$ 估计单词出现的概率，其中 $n_{iy}$ 统计
       包含单词 $i$ 的类别 $y$ 文档数。
    1. 用两个模型对文档“goal match poll poll”分类。每个决策由哪些
       单词驱动？
    1. 把一篇文档与自身连接 $k$ 次。两个模型的对数后验
       几率如何变化？在真实文本中，一个在文档中出现过
       一次的单词往往会再次出现 :cite:`Church.Gale.1995`，
       :numref:`sec_mdl-distributions` 的练习 :exref:`ex_mdl-distributions-word-burstiness`
       复现了这一发现。这违反了多项式模型的哪条假设？
    :exlabel:`ex_mdl-naive-bayes-two-event-models`

1. [code] **配对比较。** 正文通过 `pred` 与 `pred_sr` 的精度比较了朴素贝叶斯与 softmax
   回归。
    1. 对逐图像正确性差异做自助法，两个模型使用相同的
       重采样索引，并报告精度差
       的 95% 区间。
    1. 把这个区间的宽度与两个边缘
       区间的宽度以及非配对标准误
       $\sqrt{p_1(1-p_1)/n+p_2(1-p_2)/n}$ 比较。计算两个正确性
       向量的相关性，并用它解释配对为何有帮助。
    1. 统计两个模型都错的测试图像、只有朴素贝叶斯
       对的、以及只有 softmax 回归对的。这些计数中哪些决定了精度差？
       对于一个仅通过纠正朴素贝叶斯部分错误而与之不同的模型，
       这张表会是什么样？
    :exlabel:`ex_mdl-naive-bayes-paired-comparison`

1. **重复与相关的证据。** 两个类别具有相等先验，
   一个二值特征有 $p(x=1\mid y=1)=0.8$ 和 $p(x=1\mid y=0)=0.2$。
    1. 一条流水线把该特征存储 $k$ 次。求最小的 $k$，
       使朴素贝叶斯对只有 80% 的时候正确的预测声称至少 99.9% 的
       置信度。
    1. 现在存储两个只部分一致的副本：给定 $y$，第二个
       副本以概率 $q$ 等于第一个，否则是从同一类条件分布中
       新鲜抽取的。证明两个副本具有与 $x$ 相同的边缘分布，因此当两个副本
       都为 $1$ 时朴素贝叶斯仍声称 $16/17\approx0.94$。证明正确的
       后验为 $r/(1+r)$，其中 $r=4(0.8+0.2q)/(0.2+0.8q)$，并对
       $q\in\{1,0.75,0.5,0.25,0\}$ 求值。过度计数如何依赖于副本的
       相关性？
    1. 证明在 softmax 之前把每个类别得分除以 $T=k$
       可在 (a) 中恢复正确的后验。为什么这需要相等的先验？
       （先验项也被除以 $k$。）
    :exlabel:`ex_mdl-naive-bayes-duplicated-features`

1. [code] **标签偏移。** 在标签偏移
   （:numref:`sec_environment-and-distribution-shift`）下，目标先验
   $p_T(y)$ 与源先验 $p_S(y)$ 不同，而
   $p(\mathbf x\mid y)$ 保持不变。
    1. 证明目标先验下的后验为
       $p_T(y\mid\mathbf x)\propto p_S(y\mid\mathbf x)\,p_T(y)/p_S(y)$。为什么
       朴素贝叶斯无需重新训练就能使用它？
    1. 构建一个测试集，其中套头衫占图像的 90%：全部
       1,000 张测试套头衫，以及从其他类别中随机抽取的 111 张图像。
       把 `pred` 在其上的精度与 (a) 的修正规则的精度进行比较，
       取 $p_T(\text{pullover})=0.9$，其他每个类别
       $p_T(y)=1/90$。
    1. 该修正给套头衫得分加上 $\log 9\approx2.2$ 奈特，并从其他类别
       减去 $2.2$。把这与 `#mdl-naive-bayes-calibration-3` 单元的得分差距
       比较，并解释你在 (b) 中测得的改变量的大小。
    :exlabel:`ex_mdl-naive-bayes-label-shift`

1. [code] **温度缩放。** ● 练习
   :exref:`ex_mdl-naive-bayes-duplicated-features` 表明，把类别得分除以 $T=k$
   可抵消把特征复制 $k$ 份的效果。对
   Fashion-MNIST 而言有效复制次数未知，而温度
   缩放 :cite:`Guo.Pleiss.Sun.Weinberger.2017` 改为在留出数据上拟合 $T$：
   后验变成 $s_y(\mathbf x)/T$ 的 softmax。
    1. 在前 $50{,}000$ 张训练图像上重新拟合模型，并通过最小化
       剩余 $10{,}000$ 张上后验的平均负对数似然来选择
       $T$。为什么 $T$ 不改变测试精度？
    1. 把拟合的 $T$ 应用于同一个 $50{,}000$ 图像模型在测试集上的得分，
       并用区间边界 $0$、$0.5$、
       $0.7$、$0.9$、$0.99$ 和 $1$ 重复
       `#mdl-naive-bayes-calibration-3` 单元的可靠性表。比较平均声称置信度
       与精度。
    1. 在练习
       :exref:`ex_mdl-naive-bayes-duplicated-features` 的设定中，证明
       真实数据上得分差距的标准差是模型预测的标准差的 $\sqrt k$ 倍。
       对套头衫/外套、T 恤/衬衫、套头衫/衬衫这几对计算这个比值的
       平方，并与拟合的 $T$ 比较。
    1. 把练习
       :exref:`ex_mdl-naive-bayes-label-shift` 的先验修正应用于温度缩放后的
       后验，在那里构建的测试集上进行。为什么修正先验在温度缩放后会
       改变多得多的预测？
    :exlabel:`ex_mdl-naive-bayes-temperature-scaling`

1. [code] **缺失像素。** 用与 `X_test` 形状相同的布尔掩码 `M` 隐藏每幅测试
   图像中随机一半的像素，该掩码在
   可见像素处为 `True`。
    1. 证明在模型下，把隐藏像素从
       $p(\mathbf x\mid y)$ 中边缘化会移除其因子，因此可见像素的
       得分为 $\log p(y)+\sum_{i\text{ visible}}\log p(x_i\mid y)$。
       用两个矩阵乘积
       `(X_test * M) @ np.log(P_xy).T + ((1 - X_test) * M) @ np.log(1 - P_xy).T`
       加上对数先验实现它，并把精度与完整
       图像的 71% 比较。
    1. 改为用 $0$、用 $1$、或用训练图像的均值填充隐藏像素，
       并用仿射形式打分。由 :eqref:`eq_mdl-naive_bayes_affine` 解释每个
       精度；用 $0$ 填充给每个类别的得分添加了什么？
    1. 对隐藏像素置 $0$ 的图像，用正文中的 softmax 回归打分。
       判别式模型缺少生成式模型在 (a) 中使用的哪种操作？
    :exlabel:`ex_mdl-naive-bayes-missing-pixels`

1. [extended] **生成式与判别式学习。** ●●
   :citet:`Ng.Jordan.2002` 比较朴素贝叶斯与逻辑回归，
   后者按练习 :exref:`ex_mdl-naive-bayes-discussion-after-eqref-eq`
   通过最大化条件似然拟合同一族后验。他们证明
   朴素贝叶斯参数在维数 $d$ 的对数级样本数后接近其
   总体值。对于逻辑回归，接近其
   渐近误差所需的样本数至多线性于 $d$，而在最坏情况下也
   至少线性于 $d$。在他们的许多 $15$ 个数据集上，小训练集时
   朴素贝叶斯测试误差更低，大训练集时逻辑回归更低。
    1. 设每个类别至少有 $m$ 个训练样本。使用 Hoeffding
       不等式（:numref:`sec_mdl-concentration-generalization`）和联合界，证明
       二分类模型的全部 $2d$ 个未平滑估计 $\hat\theta_{iy}$
       以至少 $1-\delta$ 的概率落在其总体值的 $\varepsilon$ 范围内，当
       $$m\ge\frac{\log(4d/\delta)}{2\varepsilon^2}.$$
       对 $d=784$、$\varepsilon=0.05$ 和 $\delta=0.05$ 求该界。
    1. 对 $|\hat\theta_{iy}-\theta_{iy}|$ 的一致界本身并不能
       界定类别得分的变化。为什么不能，对于那些 $\theta_{iy}$ 接近 $0$ 或 $1$
       的像素，比如正文中携带最大套头衫-外套权重的角落像素？
       为使得分以参数的速率收敛，必须对
       $\theta_{iy}$ 作何假设？
    1. 把数据限制为套头衫和外套。对于总训练集
       大小 $n\in\{10,20,50,100,200,500,1000,2000,5000\}$ 和全部
       $12{,}000$ 幅图像，抽取包含两个类别的随机训练子集，
       $n\le200$ 的每个大小抽 $20$ 个，更大的每个大小抽 $5$ 个。
       拟合带拉普拉斯平滑的朴素贝叶斯，以及不带权重衰减的逻辑回归。
       对于小的 $n$，训练数据线性可分，且按练习
       :exref:`ex_mdl-naive-bayes-discussion-after-eqref-eq`c，逻辑
       损失没有最小值点，因此从零初始化运行固定次数的全批量梯度
       步。用 `d2l.plot` 在对数轴上绘制两个
       分类器的平均测试误差随 $n$ 的变化。在
       哪个 $n$ 范围（如果有）朴素贝叶斯误差更低？
    1. 对满足朴素假设的合成数据重复 (c)：抽取平衡标签，
       并从 $\mathrm{Bernoulli}(\theta_{iy})$ 独立采样每个像素，
       $\theta_{iy}$ 从两个类别的全部训练图像估计。
       两条学习曲线及其渐近误差如何变化？
    1. :citet:`Ng.Jordan.2002` 的定理 4 用总体模型的得分差距
       落在零附近的概率来界定朴素贝叶斯的超额误差。
       比较真实像素与 (d) 的合成数据的这个概率，并解释这一比较
       连同 (c) 和 (d) 的渐近误差如何解释这两对
       学习曲线。
    :exlabel:`ex_mdl-naive-bayes-generative-vs-discriminative`

:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/418)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/1100)
:end_tab:

:begin_tab:`tensorflow`
[Discussions](https://d2l.discourse.group/t/1101)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/1101)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §36.11]{.kicker}

朴素贝叶斯与生成式 vs. 判别式分类器<br>**生成式 vs. 判别式 · 条件独立 · 拉普拉斯平滑 · 对数几率线性 · 校准与过度自信**
:::
:::

::: {.slide title="10^236 幅二值图像，却只有 60,000 个训练样本"}
[Motivation & Combinatorial Explosion]{.kicker}

在之前的章节中，我们直接在条件标签概率 $p(y \mid \mathbf{x})$ 上运行梯度下降，在 Fashion-MNIST 上训练了 softmax 回归（$7{,}850$ 个参数，$\approx 83\%$ 精度）。如果我们改为对每个服装类别如何生成其图像 $p(\mathbf{x} \mid y)$ 建模，再通过贝叶斯法则将其反演，会怎样？

- **组合之墙：** 即使把 $d = 28 \times 28 = 784$ 个像素中的每一个简化为单个二值比特 $x_i \in \{0, 1\}$（有墨或空白），也存在 $2^{784} \approx 10^{236}$ 幅不同的二值图像。
- **不受限制的查找表不可能实现：** 指定任意的分布 $p(\mathbf{x} \mid y)$ 每个类别需要 $2^{784} - 1$ 个自由概率，而我们整个训练集只有 $60{,}000$ 幅图像（每类 $6{,}000$ 幅）。
- **朴素贝叶斯的捷径：** 假设一旦类别 $y$ 已知，$d$ 个特征就条件独立——从而把训练化简为计数单像素频率，把预测化简为对数几率相加。
:::

::: {.slide title="贝叶斯法则：生成式与判别式两条路径"}
[Two Families of Classifiers]{.kicker}

::: {.cols .vc}
::: {.col}
$$\hat{y} = \mathop{\mathrm{argmax}}_{y \in \{1,\dots,K\}} p(y \mid \mathbf{x}) = \mathop{\mathrm{argmax}}_{y} p(\mathbf{x} \mid y)\,p(y)$$

- **生成式路径（朴素贝叶斯）：** 为每个类别分别拟合 $p(\mathbf{x} \mid y)$ 与 $p(y)$，再通过贝叶斯分子 $p(y)\prod_i p(x_i \mid y)$ 反演。
- **判别式路径（softmax 回归）：** 跳过对 $p(\mathbf{x} \mid y)$ 的建模，直接用条件负对数似然优化决策边界 $p(y \mid \mathbf{x})$。
:::

::: {.col .fig}
@fig:ch36-prob-gen-vs-disc-route
:::
:::
:::

::: {.slide title="朴素条件独立假设"}
[Factorizing the Class-Conditional Density]{.kicker}

::: {.cols .vc}
::: {.col}
- **遗忘特征历史：** 朴素贝叶斯假设给定类别 $y$ 后，知道一个特征 $x_i$ 不会再告诉我们关于任何其他特征 $x_j$ 的信息：
  $$p(\mathbf{x} \mid y) = \prod_{i=1}^d p(x_i \mid y)$$
- **指数级的参数缩减：** 对于 $d = 784$ 个二值特征和 $K = 10$ 个类别，每个类别的 $2^{784} - 1$ 个参数坍缩为 $784$ 个伯努利频率 $\theta_{iy} = p(x_i = 1 \mid y)$（每个估计的标准误 $\le \frac{0.5}{\sqrt{6000}} \approx 0.0065$）。
- **联合独立与成对独立：** 成对不相关的特征并不蕴含联合条件独立（例如，若 $x_1, x_2$ 是公平比特且 $x_3 = x_1 \oplus x_2$，则每一对都独立，然而 $p(1,1,1) = 0 \neq \frac{1}{8}$）。
:::

::: {.col .fig}
@fig:mdl-prob-naive-independence
:::
:::
:::

::: {.slide title="实例演算：手算两词垃圾邮件过滤器"}
[Multiplicative Likelihood Ratios]{.kicker}

::: {.cols .vc}
::: {.col}
$$\frac{p(\text{spam} \mid \mathbf{x})}{p(\text{ordinary} \mid \mathbf{x})} = \frac{0.4}{0.6} \times \frac{3/4}{1/6} \times \frac{1}{2/6} = \frac{2}{3} \times 4.5 \times 3 = 9$$

- **相乘的证据：** 先验几率（$2/3$）、`"free"` 的出现（$\times 4.5$）以及 `"meeting"` 的不出现（$\times 3.0$）相乘得到后验几率 $9:1$（$P = 0.90$）。
- **相加的对数几率：** 在对数空间中，相乘似然比变成相加对数几率（$-0.41 + 1.50 + 1.10 = +2.20$ 奈特）。
:::

::: {.col .fig}
@fig:ch36-prob-spam-odds
:::
:::
:::

::: {.slide title="最大似然计数与零计数否决"}
[Laplace Add-One Smoothing]{.kicker}

在条件独立下，训练集对数似然解耦为每个类别 $y$ 和特征 $i$ 各自独立的硬币抛掷对数似然（其中 $n_y$ 是类别计数，$n_{iy}$ 是类别 $y$ 中特征激活的计数）：

$$\log P(\mathcal{D} \mid \boldsymbol{\theta}) = \sum_{y=1}^K n_y \log p(y) + \sum_{y=1}^K \sum_{i=1}^d \Bigl[n_{iy}\log\theta_{iy} + (n_y - n_{iy})\log(1 - \theta_{iy})\Bigr]$$

- **原始 MLE 的零计数病态（$\hat{\theta}_{iy} = n_{iy}/n_y$）：** 只要 $n_{iy} = 0$（比如我们 $4$ 封训练垃圾邮件中的 `"meeting"`），就有 $\hat{\theta}_{iy} = 0$，任何将来 $x_i = 1$ 的测试样本对类别 $y$ 都会得到为 $0$ 的贝叶斯分子，于是一个特征就否决了整个类别。
- **拉普拉斯平滑（Beta 后验均值）：** 附加一个想象的正面样本和一个想象的负面样本，得到均匀 $\mathrm{Beta}(1,1)$ 先验下的后验均值：
  $$\hat{\theta}_{iy} = \frac{n_{iy} + 1}{n_y + 2} \in (0, 1)$$
  有了平滑，同时包含 `"free"` 和 `"meeting"` 的邮件得到的垃圾邮件概率是 $0.32$ 而不是 $0$。
:::

::: {.slide title="在对数空间中防止浮点下溢"}
[Additive Class Scores]{.kicker}

在浮点运算中直接相乘 $d = 784$ 个像素概率 $\prod_{i=1}^{784} p(x_i \mid y)$ 会灾难性地失败：如果每个因子都是 $1/2$，它们的乘积为 $2^{-784} \approx 10^{-236}$，远低于 `float32` 的最小正次正规数（$1.4 \times 10^{-45}$）。取对数把乘积变成相加的**类别得分**：

$$s_y(\mathbf{x}) = \log p(y) + \sum_{i=1}^d \log p(x_i \mid y), \qquad \hat{y} = \mathop{\mathrm{argmax}}_{y} s_y(\mathbf{x})$$

在 $10{,}000$ 幅 Fashion-MNIST 测试图像上检查十进制指数 $\log_{10} = s_y(\mathbf{x}) / \log 10$，证实了对数空间为何是必需的：

@!mdl-naive-bayes-test-accuracy-1
:::

::: {.slide title="定理：伯努利朴素贝叶斯是线性分类器"}
[Log-Odds Weight Matrix and Offset]{.kicker}

对于二值特征 $x_i \in \{0, 1\}$，我们可以写 $\log p(x_i \mid y) = x_i \log\theta_{iy} + (1 - x_i)\log(1 - \theta_{iy})$。把乘以 $x_i$ 的项与不依赖于 $x_i$ 的项分别归并，可以看出每个类别得分都是 **$\mathbf{x}$ 的仿射函数**：

$$s_y(\mathbf{x}) = \mathbf{w}_y^\top \mathbf{x} + b_y, \qquad w_{iy} = \log\frac{\theta_{iy}}{1 - \theta_{iy}}, \qquad b_y = \log p(y) + \sum_{i=1}^d \log(1 - \theta_{iy})$$

- **与 softmax 回归架构相同：** 伯努利朴素贝叶斯存储一个 $10 \times 784$ 的权重矩阵 $\mathbf{W}$（其中 $w_{iy}$ 是像素 $i$ 在类别 $y$ 中有墨的对数几率）和一个 $10$ 维偏置向量 $\mathbf{b}$（其中 $b_y$ 是全空白图像的对数得分）。
- **与逻辑回归的二分类等价：** 对于 $K = 2$ 个类别，$p(y = 1 \mid \mathbf{x}) = \operatorname{sigmoid}\bigl((\mathbf{w}_1 - \mathbf{w}_0)^\top \mathbf{x} + b_1 - b_0\bigr)$。
- **高斯朴素贝叶斯的边界：** 对于连续特征 $x_i \mid y \sim \mathcal{N}(\mu_{iy}, \sigma_{iy}^2)$，共享方差（$\sigma_{iy}^2 = \sigma_i^2$）会抵消二次项 $x_i^2$，产生**线性**边界，而类别特定方差则给出没有交叉项 $x_i x_j$ 的**对角二次**边界。
:::

::: {.slide title="生成式与判别式超平面的几何"}
[Why Correlated Features Tilt the Boundary]{.kicker}

::: {.cols .vc}
::: {.col}
- **相同的线性假设类，不同的拟合：** 为什么同一模型族中的两个线性分类器会有不同的错误率？
- **朴素生成式拟合（左，$19\%$ 错误）：** 当特征 $x_1, x_2$ 在每个类别内相关时，真实的点云沿对角线倾斜。高斯朴素贝叶斯拟合轴对齐的椭圆（$\operatorname{Cov} = \operatorname{diag}$），而通过贝叶斯法则反演这些设定错误的椭圆会把超平面放在错误的角度。
- **直接判别式拟合（右，$7\%$ 错误）：** 直接拟合 $p(y \mid \mathbf{x})$ 会让超平面与相关倾斜对齐，达到贝叶斯最优错误率。
:::

::: {.col .fig}
@fig:mdl-prob-naive-genvdisc
:::
:::
:::

::: {.slide title="四行代码在 Fashion-MNIST 上训练朴素贝叶斯"}
[Single-Pass Counting in Code]{.kicker}

把 Fashion-MNIST 二值化之后（灰度强度 $> 0$ 处 $x_i = 1$，整体着墨比例为 $0.50$），拟合全部 $7{,}850$ 个参数只需一遍零梯度步的计数：

@naive-bayes-train

- **为什么拉普拉斯平滑不可省略：** 运动鞋在训练中从不给画框顶部附近的 $57$ 个像素着墨，而有 $5$ 幅测试图像给一个其真实类别在 $6{,}000$ 个训练样本中从未着墨的像素着墨——若没有 $+1 / +2$ 伪计数，这 $5$ 幅都会为其真实类别得到 $-\infty$ 的得分。
:::

::: {.slide title="学到的类别模板与生成的像素样本"}
[What the Generative Model Remembers and Forgets]{.kicker}

::: {.cols}
::: {.col}
**逐像素类别模板（$\hat{\theta}_{iy}$）**
@!naive-bayes-templates
:::

::: {.col}
**独立像素硬币样本**
@!mdl-naive-bayes-templates-and-samples-1
:::
:::

- **模板反映数据边缘分布：** 左边的每个模板都是 $6{,}000$ 幅训练图像的精确逐像素平均值；任何匹配数据边缘分布的模型都有完全相同的模板。
- **样本暴露独立性谬误：** 以概率 $\hat{\theta}_{iy}$ 抛 $784$ 枚独立硬币（右）会产生斑点状、参差不齐的边缘，因为相邻的边界像素并不协调。
:::

::: {.slide title="量化真实服装上的独立性失效"}
[Row Transitions and Pairwise Hem Correlations]{.kicker}

我们既可以从全局（沿每条水平扫描线计数有墨到背景的切换）也可以从局部（套头衫下摆处第 $26$ 行、第 $14$ 列和第 $15$ 列的两个相邻像素）度量条件独立的失效：

@!mdl-naive-bayes-templates-and-samples-2

@!mdl-naive-bayes-checking-the-assumption

- **几乎是一个被记录两次的特征：** 每个下摆像素在 $55\%$ 的套头衫中有墨。独立性预测两者同时有墨的套头衫比例为 $0.55^2 = 30\%$，而在真实数据中两者同时有墨的套头衫占 **$54\%$**。
:::

::: {.slide title="向量化推断与自助误差棒"}
[70.6% +/- 0.9% Test Accuracy]{.kicker}

使用仿射形式 $s_y(\mathbf{x}) = \mathbf{w}_y^\top \mathbf{x} + b_y$，一次矩阵乘法 `X_test @ W.T + b` 即可分类全部 $10{,}000$ 幅测试图像，而 $1{,}000$ 次自助重采样可验证二项标准误：

@!naive-bayes-predict

@!mdl-naive-bayes-calibration-1

- **高偏差，近乎为零的过拟合差距：** 训练精度（$71.7\%$）只比测试精度（$70.6\% \pm 0.9\%$）高约 $1$ 个百分点。收集更多训练数据无法修复剩余的 $29\%$ 错误——瓶颈在于独立性假设的**偏差**。
:::

::: {.slide title="正面对决：朴素贝叶斯 vs. softmax 回归"}
[Same Linear Family, Different Objective]{.kicker}

$71\%$ 是否是任何线性超平面分类器在二值化 $28 \times 28$ 像素上能做到的最好结果？通过最小化交叉熵 $-\sum_i \log p(y_i \mid \mathbf{x}_i)$ 在完全相同的二值向量 $\mathbf{X}$ 上训练 softmax 回归即可回答这个问题：

@!mdl-naive-bayes-confusions-and-weights-2

- **同一模型族内跃升 $12$ 个百分点：** softmax 回归达到**约 $83\%$** 的精度，并把套头衫$\leftrightarrow$外套的混淆大致减半（约 $300$ 对 $614$），因为判别式梯度下降会联合调整权重，避免重复计数相关的像素块。
:::

::: {.slide title="跨服装组分析混淆矩阵"}
[Where Counting Struggles Most]{.kicker}

抽出 $10 \times 10$ 混淆矩阵 $N_{ij}$ 的六个最大非对角项（其中列 $j$ 是真实类别，行 $i$ 是预测类别），就能精确指出朴素贝叶斯在哪里丢掉那 $12$ 个点：

@!mdl-naive-bayes-confusions-and-weights-1

- **两个主要混淆簇：** 四种长袖/上身服装（外套、套头衫、衬衫、T 恤）和三种鞋类（凉鞋、运动鞋、短靴）占了绝大多数错误，其中衬衫只有 **$17\%$** 的时候被识别出来。
- **轮廓独特的类别仍然容易：** 具有独特空间足迹的类别，如长裤（$91\%$）和运动鞋（$89\%$），即使靠独立的像素计数也能干净地分开。
:::

::: {.slide title="可视化对数几率判别权重"}
[Interpreting w_pullover - w_coat]{.kicker}

::: {.cols .vc}
::: {.col}
- **线性对数几率差（$\mathbf{w}_{\text{pullover}} - \mathbf{w}_{\text{coat}}$）：** 当像素 $i$ 有墨（$x_i = 1$）而非空白（$x_i = 0$）时，它把套头衫与外套之间的对数几率移动 $w_{i,\text{pullover}} - w_{i,\text{coat}}$ 奈特。
- **为什么蓝色躯干（$-1$ 奈特）在有墨时并不投给外套：** 躯干像素在约 $99.0\%$ 的套头衫和约 $99.6\%$ 的外套中有墨，因此看到有墨的躯干像素只把对数比移动 $\log\frac{0.990}{0.996} \approx -0.006$ 奈特。$-1$ 奈特的权重来自 $-\log\frac{1-0.990}{1-0.996}$：它是躯干像素被留*空*时的惩罚。
- **决策沿红色两侧发生：** 在有墨的服装上，外袖和肩部像素驱动实际的区分。
:::

::: {.col .fig}
@!mdl-naive-bayes-confusions-and-weights-3
:::
:::
:::

::: {.slide title="校准审计：99.2% 置信度 vs. 70.6% 精度"}
[Expected Calibration Error (ECE)]{.kicker}

对类别得分取指数并归一化可恢复模型的后验概率 $p(y \mid \mathbf{x}) = \frac{\exp s_y(\mathbf{x})}{\sum_{y'} \exp s_{y'}(\mathbf{x})}$。把 $10{,}000$ 个测试预测分组到置信度区间，就暴露出严重的**过度自信**：

@!mdl-naive-bayes-calibration-3

::: {.d2l-note .warn}
**92% 的测试图像声称 $\ge 99.9\%$ 置信度（`1.000`）：** 在整个测试集上，最高与次高类别得分之间的中位差距为 **$60$ 奈特**（$e^{-60} \approx 10^{-26}$），产生期望校准误差 $\mathrm{ECE} = 0.29$（相比之下 softmax 回归为 $< 0.03$）。
:::
:::

::: {.slide title="为什么相关特征导致极端过度自信"}
[The Duplicated-Evidence Theorem]{.kicker}

::: {.cols .vc}
::: {.col}
$$\log\frac{p_{\mathrm{NB}}(y=1 \mid \mathbf{x})}{p_{\mathrm{NB}}(y=0 \mid \mathbf{x})} = \log\frac{\pi_1}{\pi_0} + k\log r(x)$$

- **重复把对数几率乘以 $k$：** 当一个似然比 $r = 4$（真实精度 $80\%$）的线索被复制 $k = 5$ 次时，朴素贝叶斯报告几率 $4^5 = 1024$（$99.9\%$ 置信度）。
- **修正：** 在相等先验下，用 $T = k$ 做温度缩放 $s_y(\mathbf{x})/T$ 可恢复校准的对数几率，而不改变类别排序。
:::

::: {.col .fig}
@fig:ch36-prob-dup-evidence
:::
:::
:::

::: {.slide title="事后修正：温度缩放与标签偏移"}
[Fixing Probabilities Without Retraining]{.kicker}

两种操作层面的调整可在测试时修复朴素贝叶斯的概率，而无需触碰 $7{,}840$ 个学到的像素频率 $\hat{\theta}_{iy}$：

- **1. 温度缩放（$p_T(y \mid \mathbf{x}) = \operatorname{softmax}\bigl(s_y(\mathbf{x})/T\bigr)$）：** 把每个类别得分除以单个标量温度 $T > 1$（通过在留出验证划分上最小化负对数似然拟合），可把 $60$ 奈特的得分差距缩回校准的对数几率，而不改变 $\operatorname{argmax}_y s_y(\mathbf{x})$。对于相等先验下 $k$ 个重复特征，令 $T = k$ 可恢复精确后验。
- **2. 免重训的标签偏移适配：** 如果部署时的类别先验 $p_T(y)$ 与训练先验 $p_S(y)$ 不同，而 $p(\mathbf{x} \mid y)$ 保持不变（*标签偏移*），生成式分类器只需一行就能更新其偏移：
  $$s_y^{\mathrm{target}}(\mathbf{x}) = s_y^{\mathrm{source}}(\mathbf{x}) + \log\frac{p_T(y)}{p_S(y)}$$
  （注意，温度缩放必须在加上先验偏移*之前*应用，以免 $60$ 奈特的特征和淹没 $2.2$ 奈特的先验偏移。）
:::

::: {.slide title="生成式分类器的优势：缺失特征"}
[Exact Analytical Marginalization]{.kicker}

::: {.cols .vc}
::: {.col}
$$p(\mathbf{x}_{\mathcal{V}} \mid y) = \Biggl[\prod_{i \in \mathcal{V}} p(x_i \mid y)\Biggr] \prod_{j \in \mathcal{U}} \underbrace{\sum_{x_j \in \{0,1\}} p(x_j \mid y)}_{=\,1} = \prod_{i \in \mathcal{V}} p(x_i \mid y)$$

- **精确边缘化：** 对遮挡像素 $j \in \mathcal{U}$ 求和消去，只需从得分 $s_y(\mathbf{x}_{\mathcal{V}}) = \log p(y) + \sum_{i \in \mathcal{V}} \log p(x_i \mid y)$ 中丢弃它们的因子。
- **零填充的陷阱：** 在 $\mathbf{w}_y^\top\mathbf{x} + b_y$ 中令 $x_j = 0$，会通过 $b_y = \log p(y) + \sum_j \log(1-\theta_{jy})$ 把遮挡像素当作观测到的空白背景。
:::

::: {.col .fig}
@fig:ch36-prob-missing-pixels
:::
:::
:::

::: {.slide title="Ng & Jordan（2002）的样本复杂度交叉点"}
[O(log d) vs. O(d) Learning Curves]{.kicker}

::: {.cols .vc}
::: {.col}
- **小 $n$（朴素贝叶斯可能获胜）：** 因为 $1\text{D}$ 像素频率是解耦的，对 $2d$ 个参数做联合界只需 $n = O(\log d)$ 个样本就能达到其渐近下限（低方差、较高偏差）。
- **大 $n$（判别式获胜）：** 逻辑/softmax 回归拟合 $d$ 个耦合权重，可能需要 $n = O(d)$ 个样本，但达到更低的渐近误差。在完整的 Fashion-MNIST 训练集上：约 $83\%$ 对 $71\%$ 精度。
- **这些曲线是该定理的示意。** 它们在 Fashion-MNIST 上是否以及在哪里交叉，留作练习。
:::

::: {.col .fig .big}
@fig:ch36-prob-ng-jordan-crossover
:::
:::
:::

::: {.slide title="生成式与判别式分类器对比"}
[Head-to-Head Synthesis]{.kicker}

| 维度 | 伯努利朴素贝叶斯（生成式） | 逻辑/softmax 回归（判别式） |
| :--- | :--- | :--- |
| **概率目标** | 联合似然 $\prod_i p(\mathbf{x}_i \mid y_i)\,p(y_i)$ | 条件似然 $\prod_i p(y_i \mid \mathbf{x}_i)$ |
| **决策得分 $s_y(\mathbf{x})$** | 仿射 $\mathbf{w}_y^\top \mathbf{x} + b_y$（$w_{iy} = \log\frac{\theta_{iy}}{1-\theta_{iy}}$） | 仿射 $\mathbf{w}_y^\top \mathbf{x} + b_y$（由 SGD 直接拟合） |
| **训练算法** | 单遍闭式计数（$O(nd)$） | 多轮迭代梯度优化 |
| **样本复杂度** | 达到渐近下限需 **$O(\log d)$** 个样本 | 达到渐近下限需 **$O(d)$** 个样本 |
| **渐近精度（$n \gg d$）** | 较低（Fashion-MNIST 上 $70.6\%$；高偏差） | 较高（Fashion-MNIST 上 $\approx 83\%$；低偏差） |
| **概率校准** | 严重过度自信（$\mathrm{ECE} = 0.29$；重复计数） | 校准良好（$\mathrm{ECE} < 0.03$） |
| **测试时的缺失特征** | 精确闭式边缘化（丢弃因子） | 无边缘化规则；需要填补 |
:::

::: {.slide title="概念检验：朴素贝叶斯与校准"}
[Check Your Understanding]{.kicker}

1. **伯努利朴素贝叶斯能学会 XOR 吗？** 假设在四个二值点 $(0,0), (0,1), (1,0), (1,1)$ 上有 $y = x_1 \oplus x_2$。为什么任何伯努利朴素贝叶斯参数 $\theta_{iy} \in (0, 1)$ 的选择都无法把四个点全部分类正确？
2. **重复线索对抗强先验：** 两个类别的先验几率 $\frac{\pi_1}{\pi_0} = \frac{1}{5}$。二值特征 $x=1$ 的似然比 $r = \frac{p(x=1\mid y=1)}{p(x=1\mid y=0)} = 4$，而流水线把 $x$ 重复三次（$k = 3$）。真实后验预测哪个类别，朴素贝叶斯又预测哪个类别？
3. **为什么零填充不是边缘化：** 在仿射得分 $s_y(\mathbf{x}) = \mathbf{w}_y^\top \mathbf{x} + b_y$ 中，为什么令遮挡像素 $x_i = 0$ 不能把 $x_i$ 从 $p(\mathbf{x} \mid y)$ 中边缘化掉？
:::

::: {.slide title="概念检验：朴素贝叶斯与校准（续）"}
[Check Your Understanding]{.kicker}

::: {.d2l-note}
**答案：**

1. 伯努利朴素贝叶斯产生仿射的对数几率得分 $(\mathbf{w}_1 - \mathbf{w}_0)^\top \mathbf{x} + (b_1 - b_0)$，其决策边界是单个直超平面，而 XOR 不是线性可分的（事实上每个边缘频率 $\hat{\theta}_{iy} = 1/2$，使每个权重 $w_{iy} = \log 1 = 0$）。
2. 真实的后验几率为 $\frac{1}{5} \times 4 = \frac{4}{5} < 1$，预测**类别 $0$**（$p(y=1\mid x=1) = 4/9 \approx 44\%$）。朴素贝叶斯计算出的几率为 $\frac{1}{5} \times 4^3 = \frac{64}{5} = 12.8 > 1$，把预测翻转为**类别 $1$**，并声称 $92.8\%$ 的置信度。
3. 因为 $b_y = \log p(y) + \sum_{j=1}^d \log(1 - \theta_{jy})$ 已经包含每个像素的 $\log(1 - \theta_{iy})$，令 $x_i = 0$ 会把像素 $i$ 评为**观测到的空白背景**（$p(x_i=0\mid y) = 1-\theta_{iy}$），而不是丢弃像素 $i$ 的因子（$1$）。
:::
:::

::: {.slide title="小结：朴素贝叶斯与生成式分类"}
[Key Takeaways]{.kicker}

| 概念 | 数学形式 | 统计与深度学习中的作用 |
| :--- | :--- | :--- |
| **生成式贝叶斯法则** | $\hat{y} = \operatorname{argmax}_y p(\mathbf{x} \mid y)\,p(y)$ | 把类条件数据模型反演成分类器 |
| **朴素因子分解** | $p(\mathbf{x} \mid y) = \prod_{i=1}^d p(x_i \mid y)$ | 把每个类别的 $2^d - 1$ 个表项坍缩为 $d$ 个独立边缘分布 |
| **拉普拉斯平滑** | $\hat{\theta}_{iy} = \frac{n_{iy} + 1}{n_y + 2}$（$\mathrm{Beta}(1,1)$ 均值） | 防止未见过的特征-类别组合（$n_{iy} = 0$）否决类别 $y$ |
| **对数几率仿射得分** | $s_y(\mathbf{x}) = \mathbf{w}_y^\top \mathbf{x} + b_y$，$w_{iy} = \log\frac{\theta_{iy}}{1-\theta_{iy}}$ | 证明伯努利朴素贝叶斯是 softmax 族中的线性分类器 |
| **重复证据偏差** | $\log\text{odds}_{\mathrm{NB}} = \log\frac{\pi_1}{\pi_0} + k\log r(x)$ | 相关特征把对数几率相乘，抬高置信度（$\mathrm{ECE} = 0.29$） |
| **Ng–Jordan 权衡** | 朴素贝叶斯：$O(\log d)$ 个样本；逻辑回归：$O(d)$ | 小 $n$ 时生成式计数收敛更快；大 $n$ 时判别式 SGD 获胜 |
:::

