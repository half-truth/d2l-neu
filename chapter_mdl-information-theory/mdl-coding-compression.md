# 编码、压缩与困惑度
:label:`sec_mdl-coding-compression`

在 :numref:`sec_mdl-information_theory` 中，我们把熵和交叉熵解释为平均码字长度，这暗示一个损失达到每符号 $x$ 比特的模型应当能够把文本压缩到大约每符号 $x$ 比特。然而，我们只对一个方便的来源验证过这一论断——其意外度恰好是整数个比特；我们从未为任何其他分布构造过码。在真正构造出这样的码之前，对数损失与文件大小之间的联系仍只是一种类比。本节通过提出两个问题来弥补这一缺口：我们能否构造出长度与模型对数损失相匹配的码？实用的压缩器离这一极限有多近？

日常使用的压缩器已经暗示了答案。取 :numref:`sec_text-sequence` 中的小说《时间机器》，清洗为 27 个符号的字母表上的 173,428 个字符（26 个小写字母加空格）。通用压缩器 `zlib` 用反向引用替换重复的字符串，然后逐个编码符号，以每字符 $2.84$ 比特存储该文本。相比之下，一个微小的计数模型——根据它前面的三个字符预测每个字符，并在读取过程中更新计数——把同一文本压缩到每字符 $2.55$ 比特。更好的预测产生更短的文件，本节将解释为什么。一旦码把对数损失转化为文件大小，像本章导言中每字符 $1.2$ 奈特那样的损失就变成了具体的存储率，比较两个模型也变得像比较它们产生的文件长度一样直接。

我们分四步走向这一结果。首先，我们问：当接收方必须解析一个符号之间没有分隔符的二进制流时，码字能有多短。其次，我们度量强制每个码字使用整数个比特的代价，并构造一种流码，避免在每个符号上都付出这一代价。第三，我们转向真实文本——其中每个字符都依赖于过去——看看文件最短能达到多少，以及学习模型的成本如何计入总长度。最后，我们把这些码长与困惑度——语言模型在保留文本上报告的指标——联系起来。本节通篇使用比特而非奈特，因为码字是二进制串；回忆一下，$x$ 比特等于 $x \ln 2$ 奈特。

除了本书的标准导入之外，我们还需要用于文本预处理的 `re`，以及作为基线压缩器的 `zlib`。

```{.python .input #mdl-coding-compression-codes-compression-and-perplexity}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #mdl-coding-compression-codes-compression-and-perplexity}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #mdl-coding-compression-codes-compression-and-perplexity}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #mdl-coding-compression-codes-compression-and-perplexity}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #mdl-coding-compression-codes-compression-and-perplexity-1}
import re
import zlib
```

## 符号码

让我们从最简单的通信问题开始。发送方观察到一个符号流，符号独立地抽取自 $k$ 种结果上的分布 $P$，必须把它们作为单个二进制串传输且符号之间没有分隔符，而接收方必须无歧义地恢复原始序列。

### 前缀码与 Kraft 不等式
:label:`subsec_mdl-kraft`

在符号码中，每个结果 $i$ 被指派一个二进制串，即它的*码字*，长度为 $\ell_i$。在没有分隔符的情况下，接收方如何判断一个码字在哪里结束、下一个从哪里开始？最简单的保证是任何码字都不是其他码字的前缀；这样的码称为*无前缀码*，或简称*前缀码*。电话号码遵循同样的规则：一旦你拨的数字与某个有效号码匹配，就不会有更长的号码以同一序列开头，因此交换机立即知道号码已经拨完。对于四个符号，码 $0, 10, 110, 111$ 是无前缀的，输入流 `110010111` 只能以一种方式解析，即 `110|0|10|111`。

![把无前缀码 $0, 10, 110, 111$ 画成二叉树。每个码字是从根到叶子的路径（左边为 $0$，右边为 $1$），且没有码字穿过另一个码字。深度 $\ell$ 处的叶子占据树的 $2^{-\ell}$ 比例；这里四个叶子恰好用尽全部预算，$2^{-1} + 2^{-2} + 2^{-3} + 2^{-3} = 1$。符号 $a, b, c, d$ 及其概率属于上一节的二进（dyadic）来源。](../img/mdl-it-kraft-tree.svg)
:label:`fig_mdl-kraft-tree`

把前缀码可视化为二叉树（:numref:`fig_mdl-kraft-tree`）立刻揭示了对码字长度的约束。长度为 $\ell$ 的码字终止于深度 $\ell$ 的叶子，并排除了其下所有后代，占据整棵树的 $2^{-\ell}$ 比例。由于不同码字不能重叠，它们占据的比例必须装进同一棵树——总预算为 $1$——这使得短码字代价高昂。图中的长度 $(1, 2, 3, 3)$ 花费 $\tfrac12 + \tfrac14 + \tfrac18 + \tfrac18 = 1$，用尽了整棵树。相比之下，四个长度为 $1$ 的码字需要预算 $2$，这是不可能的，因为长度为 $1$ 的二进制串只有两个。长度 $(1, 2, 4)$ 花费 $\tfrac12 + \tfrac14 + \tfrac1{16} = 0.8125$，留有余地，例如 $0, 10, 1100$。

同一棵树也描述了 :numref:`sec_mdl-information_theory` 中“是/否”提问游戏的一种策略。每个内部节点提出一个二进制问题，每个码字记录到达某个符号的回答序列。取 $0$ 为“是”，码 $0, 10, 110, 111$ 依次问“是第一个符号吗？”“是第二个吗？”“是第三个吗？”。上一节取 $1$ 为“是”，得到的是镜像版本 $1, 01, 001, 000$。

**命题（Kraft 不等式）。** *码字长度为 $\ell_1, \ldots, \ell_k$ 的无前缀二进制码存在，当且仅当*

$$
\sum_{i=1}^k 2^{-\ell_i} \leq 1.
$$
:eqlabel:`eq_mdl-kraft`

**证明。** 把每个长度为 $\ell$ 的二进制码字 $c$ 对应到半开区间 $[0.c,\, 0.c + 2^{-\ell})$，它由 $[0, 1)$ 中二进制展开以 $c$ 开头的所有实数组成。例如，码字 $10$ 对应 $[0.10_2, 0.11_2) = [\tfrac{1}{2},
\tfrac{3}{4})$，其宽度为 $2^{-2}$。在 :numref:`fig_mdl-kraft-tree` 中，这个区间表示 $b$ 的叶子连同其下被移除的整个子树。任意两个这样的*二进*区间要么嵌套要么不相交：如果 $c$ 是 $c'$ 的前缀，则每个以 $c'$ 开头的数也以 $c$ 开头，区间嵌套；否则 $c$ 和 $c'$ 在较短长度之内的某个位置不同，没有数能同时以两者开头，区间不相交。因此无前缀码对应于 $[0, 1)$ 内两两不相交的区间，其总宽度 $\sum_i 2^{-\ell_i}$ 至多为 $1$。

反之，设长度满足 :eqref:`eq_mdl-kraft`。将其按不减序排列，$\ell_1 \leq \cdots \leq \ell_k$，并从 $0$ 开始并排放置宽度为 $2^{-\ell_i}$ 的区间。第 $i$ 个区间从 $s_i = \sum_{m < i} 2^{-\ell_m}$ 开始，到 $s_i + 2^{-\ell_i} \leq 1$ 结束。因为每个更靠前的长度都满足 $\ell_m \leq \ell_i$，$s_i$ 中的每一项 $2^{-\ell_m}$ 都是 $2^{-\ell_i}$ 的整数倍，因此 $s_i$ 本身是 $2^{-\ell_i}$ 的整数倍。第 $i$ 个区间因此是由 $s_i$ 的前 $\ell_i$ 个二进制数字给出的码字的二进区间。由于这些区间不相交，证明的前半部分保证没有码字是另一个码字的前缀。$\blacksquare$

值得注意的是，Kraft 预算并非坚持无前缀码所带来的产物。如果每个码字拼接而成的串都只能以一种方式解析，即使某些码字是其他码字的前缀，这样的码也称为*唯一可解码*。McMillan 证明了每个唯一可解码码仍必须满足 :eqref:`eq_mdl-kraft` :cite:`McMillan.1956`（习题 :exref:`ex_mdl-coding-compression-mcmillan`）。因此唯一可解码码所能达到的任何码字长度集合，前缀码也都能达到，把注意力限制在前缀码上毫无损失。

### Shannon 长度与熵界

知道了预算，我们现在可以问：哪些码字长度使期望长度 $\mathbb{E}[\ell] = \sum_i p_i \ell_i$ 最小。频繁出现的符号显然理应得到更短的码字，但指派一个长度为 $1$ 的码字就已消耗掉整个 Kraft 预算的一半。

为了找到理想平衡，我们暂时放宽整数约束，把长度 $\ell_i$ 视为实数。留下预算不用绝无好处，因为缩短任何码字都严格降低 $\mathbb{E}[\ell]$，所以最优解必须满足 $\sum_i 2^{-\ell_i} = 1$。由等式约束优化的 Lagrange 方法（:numref:`subsec_mdl-lagrange`），目标函数在最小值处的梯度必须与约束的梯度成比例。$\mathbb{E}[\ell]$ 对 $\ell_i$ 的导数是 $p_i$，而 $\sum_i 2^{-\ell_i}$ 的导数是 $-2^{-\ell_i}\ln 2$。因此 $2^{-\ell_i} = c\, p_i$，其中 $c$ 是对所有 $i$ 相同的常数。对两边关于 $i$ 求和迫使 $c = 1$，得到最优实数长度及由此产生的期望长度：

$$
\ell_i = \log_2 \frac{1}{p_i},
\qquad
\mathbb{E}[\ell] = \sum_i p_i \log_2 \frac{1}{p_i} = H_2(P).
$$

每个符号的理想长度就是它的*意外度* $\log_2(1/p_i)$，即 :numref:`sec_mdl-information_theory` 中以比特度量的自信息，由此得到的期望长度是二进制熵 $H_2(P)$。当然，实际码字的长度必须是整数。对于二进来源 $P = (\tfrac12, \tfrac14, \tfrac18, \tfrac18)$，意外度 $1, 2, 3, 3$ 已经是整数，因此 :numref:`fig_mdl-kraft-tree` 的码以零浪费达到 $\mathbb{E}[\ell] = 1.75$ 比特 $= H_2(P)$。对于 $P = (0.6, 0.3, 0.1)$——本章贯穿使用的第一组分布——意外度分别为 $0.74$、$1.74$ 和 $3.32$ 比特。逐个向上取整到下一个整数，得到 *Shannon 长度* $1, 2, 4$，与那个留有余地装进二叉树的轮廓相同。其 Kraft 和为 $0.8125$，期望长度为 $\mathbb{E}[\ell] = 0.6 + 0.6 + 0.4 = 1.6$ 比特，相比之下 $H_2(P) = 1.295$。

即使精心选择整数长度，也没有前缀码能胜过熵，而 Shannon 长度超出熵的量从不超过一比特。两个界都来自 :numref:`sec_mdl-information_theory` 中的同一个恒等式——交叉熵分解——这里以比特重述（其中下标 $2$ 和上标 $(2)$ 表示以 $2$ 为底的对数）。模型 $Q$ 在抽自 $P$ 的数据上的期望对数损失，分解为 $P$ 的熵与从 $P$ 到 $Q$ 的 Kullback–Leibler 散度：

$$
\textrm{CE}_2(P, Q) = -\sum_i p_i \log_2 q_i
= H_2(P) + D_{\textrm{KL}}^{(2)}(P \| Q),
\qquad D_{\textrm{KL}}^{(2)}(P \| Q) \geq 0.
$$
:eqlabel:`eq_mdl-ce2-decomp`

这里 KL 散度的非负性即 Gibbs 不等式：任何模型的期望对数损失都不能低于来源的真实熵，且等号成立当且仅当 $Q = P$。对我们的贯穿用例 $P = (0.6, 0.3,
0.1)$ 和 $Q = (0.2, 0.5, 0.3)$，三个量是 $1.867 = 1.295 + 0.571$ 比特（末位小数允许舍入）。

**命题（熵约束码长）。** *设 $P$ 为对所有 $i$ 都有 $p_i > 0$ 的分布（零概率符号不需要码字）。每个无前缀二进制码都满足 $\mathbb{E}[\ell] \geq H_2(P)$，等号成立当且仅当每个 $i$ 都有 $p_i = 2^{-\ell_i}$。反之，取长度 $\ell_i = \lceil \log_2 (1/p_i) \rceil$ 的* Shannon 码 *是无前缀的，且满足 $\mathbb{E}[\ell] < H_2(P) + 1$。*

**证明。** 对下界，我们把码与它隐含定义的概率分布作比较。设 $Z = \sum_i 2^{-\ell_i}$，由 Kraft 不等式它满足 $Z \leq 1$，并定义归一化分布 $q_i = 2^{-\ell_i}/Z$。解出 $\ell_i$ 得 $\ell_i = -\log_2 q_i - \log_2 Z$，在 $P$ 下取期望得到

$$
\mathbb{E}[\ell] = \sum_i p_i \ell_i
= -\sum_i p_i \log_2 q_i - \log_2 Z
= H_2(P) + D_{\textrm{KL}}^{(2)}(P \| Q) - \log_2 Z
\geq H_2(P).
$$
:eqlabel:`eq_mdl-code-length-decomp`

两个多余项都非负：$D_{\textrm{KL}}^{(2)}(P \| Q) \geq 0$ 由 Gibbs 不等式给出，$-\log_2 Z \geq 0$ 因为 $Z \leq 1$。取等要求两者同时为零，即 $Q = P$ 且 $Z = 1$，等价于所有 $i$ 都有 $p_i = 2^{-\ell_i}$。对上界，Shannon 长度满足 $2^{-\ell_i} \leq p_i$，所以 $\sum_i 2^{-\ell_i} \leq \sum_i p_i = 1$；因此它们通过 Kraft 检验并定义一个有效前缀码。由于每次向上取整严格增加不到一比特，$\ell_i < \log_2(1/p_i) + 1$，在 $P$ 下取平均得 $\mathbb{E}[\ell] < H_2(P) + 1$。$\blacksquare$

恒等式 :eqref:`eq_mdl-code-length-decomp` 比它建立的界蕴含更多信息：它表明前缀码浪费比特的方式只有两种——隐含一个不同于 $P$ 的分布 $Q$，或者留下一部分 Kraft 预算未用（$Z < 1$）。对我们的贯穿分布 $P$，Shannon 码每符号浪费 $1.6 - 1.295 = 0.305$ 比特，其中只有 $0.005$ 比特来自失配，而 $0.300$ 比特来自未用完的预算。

命题的两半合起来，把任何符号码的最优期望长度夹在 $H_2(P)$ 与 $H_2(P) + 1$ 比特之间。这正是 :numref:`sec_mdl-information_theory` 中承诺的“是/否”提问次数的界。熵的下限只有当每个概率都是 $\tfrac12$ 的精确幂时才能达到。

一个更聪明的符号码能挽回这一比特开销的多大一部分？Huffman 算法 :cite:`Huffman.1952` 通过反复把两个最不可能的符号合并为单个组合符号来构造最优前缀码（习题 :exref:`ex_mdl-coding-compression-huffman`），它正是 `zlib` 内部使用的符号编码器。在我们的贯穿分布 $P$ 上，Huffman 算法选择长度 $1, 2, 2$，平均 $1.4$ 比特，仅比熵高 $0.1$ 比特，消除了 Shannon 码三分之二的浪费。然而即使最优符号码也面临一堵不可回避的墙：任何码字都不能短于 $1$ 比特，而在高度偏斜的来源上，这一比特下限几乎吞掉全部节省。

考虑一个以概率 $0.9$ 发出 `a`、以概率 $0.1$ 发出 `b` 的来源。它的熵是每符号 $0.47$ 比特，而每个 `a` 只携带 $\log_2(1/0.9) = 0.15$ 比特的意外度。然而每个符号码都必须在每个 `a` 上花至少一整比特，是它信息含量的六倍多。如果 `a` 以概率 $0.999$ 出现，熵降到每符号 $0.011$ 比特，但任何符号码仍要花 $1$ 比特。这个“$+1$”的代价就是每符号一次舍入的成本。一次对 $n$ 个符号成块编码可以把这一成本摊薄：把 $n$ 个符号的块当作更大字母表中的单个符号，每块只需向上取整一次，使每符号开销降到 $1/n$ 以下。即使只用 Huffman 算法对 `a`/`b` 的*成对*符号编码，也能立即把速率从 $1$ 比特降到每原始符号 $0.645$ 比特。

### 失配码与交叉熵

实践中我们很少知道真实的数据分布 $P$；相反，我们基于模型 $Q$ 构造码。$Q$ 的 Shannon 码指派长度 $\ell_i = \lceil \log_2 (1/q_i) \rceil$，这要求 $P$ 可能发出的每个符号都有 $q_i > 0$。当这个码被用在真正由 $P$ 生成的数据上时，其期望长度满足

$$
\textrm{CE}_2(P, Q) \;\leq\; \mathbb{E}_P[\ell] \;<\; \textrm{CE}_2(P, Q) + 1,
$$
:eqlabel:`eq_mdl-wrong-code-length`

因为对每个符号 $i$ 都有 $\log_2(1/q_i) \leq \ell_i < \log_2(1/q_i) + 1$，而在 $P$ 下取平均保持两个不等式。因此，交叉熵就是为模型 $Q$ 设计的码的期望长度（最多差一比特的舍入），而由 :eqref:`eq_mdl-ce2-decomp`，KL 散度正是用 $Q$ 代替真实分布 $P$ 所付出的代价。

让我们数值地验证这些界。下面的单元为模型 `q` 构造 Shannon 码，在数据分布 `p` 下求其期望长度，并同时报告 Kraft 和与交叉熵。我们在匹配和失配码下测试本节的两个来源：二进来源配均匀模型，以及贯穿分布 $P$ 配 $Q = (0.2, 0.5, 0.3)$。

```{.python .input #information-theory-coding}
def shannon_lengths(q):
    return [math.ceil(math.log2(1 / q_i)) for q_i in q]

def code_report(name, p, q):
    """The Shannon code built from q, used on data from p (all in bits)."""
    ells = shannon_lengths(q)
    kraft = sum(2 ** -ell for ell in ells)
    avg = sum(p_i * ell for p_i, ell in zip(p, ells))
    ce2 = -sum(p_i * math.log2(q_i) for p_i, q_i in zip(p, q))
    print(f'{name:<16} lengths {ells}  Kraft {kraft:.4f}  '
          f'E[ell] {avg:.3f}  CE2 {ce2:.3f}')

dyadic, uniform = [1/2, 1/4, 1/8, 1/8], [1/4] * 4
p, q = [0.6, 0.3, 0.1], [0.2, 0.5, 0.3]
code_report('dyadic, own', dyadic, dyadic)
code_report('dyadic, uniform', dyadic, uniform)
code_report('P, own', p, p)
code_report('P, code from Q', p, q)
```

匹配的两行再现了我们的手算：这里 `CE2` 等于熵，期望长度分别为 $1.75$ 和 $1.6$ 比特。失配的行揭示了使用错误模型的代价。从 $Q$ 构造的 Shannon 码给出长度 $3, 1, 2$，无意中把最长的码字指派给了 $P$ 中最频繁的符号。在来自 $P$ 的数据上，它平均每符号 $2.3$ 比特，恰好落在 :eqref:`eq_mdl-wrong-code-length` 预测的区间 $1.867 \leq 2.3 < 2.867$ 之内。均匀码给二进来源的每个符号都指派两比特；没有任何舍入，所以下界以等号成立，$2.0 = 1.75 + 0.25$ 比特干净地分解为熵加 $0.25$ 比特的 KL 散度。最后，Kraft 列显示每个码留下多少预算未用：二进来源一分未剩，$P$ 的 Shannon 码为 $0.1875$，由 $Q$ 构造的码为 $0.125$。

注意一个微妙之处：界 :eqref:`eq_mdl-wrong-code-length` 特指 $Q$ 的 Shannon 码，而不是从 $Q$ 出发可能构造的任何码。$Q$ 的 Huffman 码长度为 $2, 1, 2$，用足了整个 Kraft 预算，在来自 $P$ 的数据上平均只有 $1.2 + 0.3 + 0.2 = 1.7 < 1.867$ 比特。这并不矛盾：它隐含的分布是 $(\tfrac14, \tfrac12, \tfrac14)$ 而非 $Q$，而那个二进分布恰好更接近 $P$。正如 :eqref:`eq_mdl-code-length-decomp` 所示，一个码的多余长度只取决于它隐含的分布和它未用完的预算；$Q$ 只通过它产生的码字长度起作用。

## 流码与描述长度

符号码在每个符号上都要付出一次舍入的代价。接下来我们构造一种每条消息只舍入一次的码，把它直接与语言模型联系起来，然后讨论如何计入描述模型本身的成本。

### 算术编码
:label:`subsec_mdl-arithmetic-coding`

对符号分块编码消除了每符号的舍入损失，却一头撞上组合数学的墙：$100$ 个二进制符号的块的码本需要 $2^{100}$ 个条目，多到无法存储。我们真正想要的是分块码的效率而不必带上它的查找表：整条消息一个码字，从消息本身即时计算得出。这类码称为*流码*，而*算术编码* :cite:`Rissanen.1976,Witten.Neal.Cleary.1987` 是经典构造。算术编码不是查找码字，而是把消息表示为 $[0, 1)$ 的一个子区间。:numref:`fig_mdl-arith-intervals` 以十个符号的消息 `aaaaaaaaba` 为例说明这一想法，该消息由我们的偏斜来源生成（$q(\texttt{a}) = 0.9$），并在真实模型下编码。

![在模型 $q(\texttt{a}) = 0.9$ 下对消息 aaaaaaaiba 的算术编码。(a) 每个符号把当前区间收窄到模型分配给它的子区间；十个符号之后，剩余宽度为 $w = 0.9^9 \cdot 0.1 = 0.0387$，即消息的概率。(b) 最终区间由一个完全落在其内部的二进区间编码。与其重叠的两个长度 $2^{-5}$ 的二进区间都不能完全落在其内，而 $0.390625$ 到 $0.40625$ 的长度 $2^{-6}$ 的区间可以。其二进制地址 011001 就是码字：一条意外度为 $4.69$ 比特的消息只用了六比特。](../img/mdl-it-arith-intervals.svg)
:label:`fig_mdl-arith-intervals`

编码器维护一个当前区间，初始为 $[0, 1)$。要编码下一个符号 $x_i$，它把当前区间分割成每个可能符号一片，宽度与模型的条件概率 $q(\cdot \mid x_{<i})$ 成比例，只保留实际出现的符号对应的那一片。每一步都把区间宽度乘以被观测符号的概率，因此处理完 $x_1, \ldots, x_n$ 后，最终区间的宽度为

$$
w = \prod_{i=1}^n q(x_i \mid x_{<i}),
$$

这正是模型赋给整条消息的概率。由于长度为 $n$ 的不同消息落在不相交的区间中，最终区间内的任何一点都唯一地标识该消息：重放同一模型的解码器检查传输来的数落在哪一片中，输出对应的符号，并以完全相同的步调收窄自己的区间。解码器还需要知道何时停止——要么预先知道 $n$，要么加入一个专用的消息结束符号——这里我们把这一帧开销放在一边。剩下的只是在最终区间内用二进制指定一个点，而 Kraft 证明中的二进区间正好干净利落地做到这一点。

只要取 $\ell = \lceil \log_2(1/w) \rceil + 1$，任何宽度为 $w$ 的区间都保证包含一个长度 $2^{-\ell}$ 的二进区间。为什么？因为这个选择保证 $2^{-\ell} \leq w/2$，所以区间左端点处及之后的第一个 $2^{-\ell}$ 的倍数落在其左半部分之内，从那里开始的长度 $2^{-\ell}$ 的二进区间不会越过右端点。:numref:`fig_mdl-arith-intervals` 的面板 (b) 展示了两种情形：长度 $2^{-5}$ 的二进区间伸出了最终区间的边缘，而一个长度 $2^{-6}$ 的区间完全落在其内。由于 $\ell < \log_2(1/w) + 2$，所得码字长度满足

$$
\ell \;<\; \sum_{i=1}^n \log_2 \frac{1}{q(x_i \mid x_{<i})} + 2,
$$
:eqlabel:`eq_mdl-arith-bound`

即消息以它在模型下的总意外度加至多两比特编码（对已知的消息长度 $n$）。舍入现在对整条消息只发生一次，而不是每个符号一次。此外，不同长度为 $n$ 的消息的码字标识的是不相交消息区间内的二进区间，因此由 Kraft 证明的前半部分，它们构成消息上的前缀码。所以熵下界同样适用于整条消息，正如它适用于单个符号：无论我们选择什么模型，期望码长都永远不会低于消息的熵。

让我们对 `aaaaaaaaba` 运行这一区间收窄过程，并将其长度与逐符号的 Shannon 码比较。下面的单元跟踪区间、提取二进制码字、验证其二进区间落在最终区间之内，并打印两个比特数。

```{.python .input #mdl-information-theory-from-symbol-codes-to-arithmetic-coding}
msg = 'aaaaaaaaba'                    # nine a's, one b
q = {'a': 0.9, 'b': 0.1}              # an i.i.d. model of the source

lo, hi = 0.0, 1.0
for ch in msg:                        # keep the observed symbol's slice
    width = hi - lo
    if ch == 'a':                     # 'a' owns the left 90% of the interval
        hi = lo + width * q['a']
    else:                             # 'b' owns the right 10%
        lo = lo + width * q['a']

ell = math.ceil(-math.log2(hi - lo)) + 1      # codeword length
m = math.ceil(lo * 2 ** ell)                  # first multiple of 2^-ell >= lo
assert lo <= m / 2 ** ell and (m + 1) / 2 ** ell <= hi
surprisal = -math.log2(math.prod(q[ch] for ch in msg))
shannon_bits = sum(math.ceil(math.log2(1 / q[ch])) for ch in msg)
print(f'final interval [{lo:.4f}, {hi:.4f}), width {hi - lo:.4f}')
print(f'surprisal {surprisal:.2f} bits, codeword {m:0{ell}b} ({ell} bits)')
print(f'symbol-by-symbol Shannon code: {shannon_bits} bits')
```

最终宽度 $0.0387$ 与预期的乘积 $0.9^9 \cdot 0.1$ 相符。消息的意外度是 $4.69$ 比特，算术编码用 $6$ 比特（`011001`）存储它，而逐符号的 Shannon 码需要 $13$ 比特，因为它把一整比特花在九个廉价的 `a` 的每一个上。由于这个特定字符串具有来源的平均构成（九个 `a` 一个 `b`），其意外度等于 $10\, H_2(0.9, 0.1) = 4.69$ 比特；含两个 `b` 的消息将需要更多比特。

朴素的浮点收窄只对短消息有效。由于宽度每一步都缩小一个因子 $q$，大约一百个符号之后，双精度浮点数 $53$ 位有效数字内两个端点变得不可区分（习题 :exref:`ex_mdl-information-theory-exact-arithmetic-coding`）。实用的算术编码器用定宽整数算术解决这一问题，并在两个端点对前导比特达成一致时立即输出它们，使工作区间保持重标定后的满精度 :cite:`Witten.Neal.Cleary.1987`。有了重标定，消息可以任意长，两比特的开销随符号消失：$n$ 个符号的文本以模型平均对数损失（比特）的 $n$ 倍存储。

### 语言模型即压缩器
:label:`subsec_mdl-lm-compressor`

算术编码中没有任何地方假设符号独立。任何条件模型 $q(\cdot \mid x_{<i})$ 都可以驱动区间收窄，只要编码器和解码器在有限精度下逐比特计算出相同的下一符号概率。把自回归语言模型与算术编码器配对，你就得到了一个无损压缩器：给定共享的分词器、模型和编码器，任何文档都压缩为其在模型下的总意外度加至多两比特。（实用的文件格式会增加少量帧开销，而若模型本身事先固定，双方必须已经拥有它。）

最简单的在线学习模型是计数模型。*自适应 $m$ 阶模型*根据紧邻的前 $m$ 个字符——即它的*上下文* $s$——预测每个字符，使用

$$
q(x \mid s) = \frac{c(s, x) + \tfrac12}{c(s) + \tfrac{k}{2}},
$$

其中 $c(s, x)$ 统计到目前为止 $x$ 跟随 $s$ 出现的次数，$c(s) = \sum_x c(s, x)$ 是上下文 $s$ 的总计数，$k$ 是字母表大小。给每个计数加 $\tfrac12$ 保证任何字符的概率都不为零（那将花费无穷多比特）。关键是，模型在编码*完*每个字符*之后*更新计数。由于解码器对它已恢复的字符执行相同的更新，编码器与解码器保持步调一致，无需传输任何模型参数。

让我们在《时间机器》上测试这个压缩器。第一个单元下载并把文本清洗为小写字母和空格，然后定义一个以比特计的每字符自适应码长的计算函数。

```{.python .input #mdl-coding-compression-a-language-model-as-a-compressor-1}
fname = d2l.download(d2l.DATA_URL + 'timemachine.txt',
                     sha1_hash='090b5e7e70c295757f55df93cb0a180b9691891a')
with open(fname) as f:
    text = re.sub('[^A-Za-z]+', ' ', f.read()).lower()   # 26 letters, space

def adaptive_bits(text, m, k):
    """Bits per character of the adaptive order-m model with half counts."""
    counts, totals, bits = {}, {}, 0.0
    for i, ch in enumerate(text):
        s = text[max(0, i - m):i]                # the context
        c = counts.setdefault(s, {})
        bits -= math.log2((c.get(ch, 0) + 0.5) / (totals.get(s, 0) + k / 2))
        c[ch] = c.get(ch, 0) + 1                 # learn after coding
        totals[s] = totals.get(s, 0) + 1
    return bits / len(text)
```

接下来我们评估长度从零到四的上下文，并将其与最高压缩级别的 `zlib` 比较。一旦计数积累起来，更长的上下文预测得更好，但它们需要学习的计数也多得多；输出显示了这一权衡在何处反转。

```{.python .input #mdl-coding-compression-a-language-model-as-a-compressor-2}
k, n = len(set(text)), len(text)
freq = [text.count(ch) / n for ch in set(text)]
h_freq = -sum(f * math.log2(f) for f in freq)
print(f'{n} characters over {k} symbols, letter-frequency entropy '
      f'{h_freq:.3f} bits')
bits = [adaptive_bits(text, m, k) for m in range(5)]
for m, b in enumerate(bits):
    print(f'order {m}: {b:.2f} bits/char = {b * math.log(2):.2f} '
          f'nats/char, perplexity 2^bits = {2 ** b:.2f}')
print(f'zlib -9: {8 * len(zlib.compress(text.encode(), 9)) / n:.2f} bits/char')
print(f'order 0 minus the letter-frequency entropy: {bits[0] - h_freq:.4f} '
      f'bits/char, {(bits[0] - h_freq) * n:.0f} bits in all')
```

加入上下文把码长从无上下文时的每字符 $4.08$ 比特降到三字符上下文时的每字符 $2.55$ 比特，胜过 `zlib` 的 $2.84$。然而加入第四个字符却逆转了收益：$4$ 阶模型回升到每字符 $2.78$ 比特。它的 $27^4 \approx 530{,}000$ 个可能上下文中，大多数在小说中出现得过于稀少，模型学不到它们的下一字符概率，而这些计数热身期间花费的每一额外比特都直接进了文件。

相比之下，完全没有上下文时几乎没有可学的东西。输出的第一行报告了小说经验字母频率的熵，即每字符 $4.078$ 比特，这是无上下文的编码器若预先知道这些频率所能达到的速率。$0$ 阶模型从零开始学起，最后一行度量了学习它们的精确成本：仅每字符 $0.0011$ 比特，或全书共 $183$ 比特。学习 $26$ 个字母频率是廉价的；学习五十万个上下文则不是。（我们将在 :numref:`subsec_mdl-perplexity` 回到奈特和困惑度列。）

自适应模型避免传输参数，代价是在文件开头的学习阶段预测很差。预训练模型采取相反的权衡：只要其权重已被共享过一次，它从第一个字节起就把每个文件压缩得很好。:citet:`Deletang.Ruoss.Duquenne.ea.2023` 用一个 700 亿参数的语言模型演示了这一权衡。用其下一词元概率驱动算术编码器，可将 ImageNet 图像块压缩到原始大小的 $43.4\%$（PNG 为 $58.5\%$），将 LibriSpeech 音频压缩到 $16.4\%$（FLAC 为 $30.3\%$）。这些数字不含模型本身：按每参数两字节计，权重占 $140$ GB，而每个数据集只有 $1$ GB；一旦计入模型大小，它就不再胜过标准编解码器。

### 最小描述长度
:label:`subsec_mdl-mdl`

在《时间机器》实验中，每个自适应模型都边学边付地为其计数买单。去掉这笔费用，排名就完全翻转：如果我们先从整部小说收集计数，再用这些计数为同一部小说打分，那么 $4$ 阶胜过 $3$ 阶，$5$ 阶胜过 $4$ 阶，依此类推，因为更大的查找表可以直接记住文本（习题 :exref:`ex_mdl-information-theory-adaptive-compression`）。单凭事后拟合数据的好坏来评判，更丰富的模型永远不会输。然而，尚未拥有模型的接收方必须先收到它的描述。*最小描述长度*（MDL）原则通过选择使模型与数据加在一起的总码长最小的模型 $\mathcal{M}$ 来解决这一问题：

$$
\hat{\mathcal{M}}
=\mathop{\mathrm{argmin}}_{\mathcal{M}}
\bigl[L(\mathcal{M})+L(\mathcal{D}\mid \mathcal{M})\bigr],
$$
:eqlabel:`eq_mdl-mdl`

其中 $L(\mathcal{M})$ 是指定模型所需的比特数，$L(\mathcal{D}\mid\mathcal{M})$ 是数据 $\mathcal{D}$ 在该模型下的对数损失——按前几小节，这就是以比特计的码长。在 MDL 下，只有当更精细的模型在数据上节省的比特多于其描述成本时才更受青睐。在这个意义上，MDL 是以比特量化的奥卡姆剃刀。此外，当模型描述来自先验分布，即 $L(\mathcal{M}) = -\log_2 P(\mathcal{M})$ 时，最小化该和即最小化负对数先验加负对数似然，因此 MDL 与最大后验估计一致（:numref:`subsec_mdl-map`）。

一个简单的抛硬币例子让这两项都具体起来。设 $n = 1{,}000$ 次投掷产生 $600$ 次正面。公平硬币假设 $\mathcal{M}_0$ 没有参数要传输，每次投掷用 $1$ 比特编码，给出 $L(\mathcal{D} \mid \mathcal{M}_0) = 1{,}000$ 比特。有偏硬币假设 $\mathcal{M}_1$ 必须先传输其偏差 $\theta$，这需要选择一个有限精度。由于 $n$ 次投掷中正面比例的波动尺度为 $1/\sqrt{n}$，发送比 $1/\sqrt{n}$ 更细的 $\theta$ 的数字是在浪费比特描述抽样噪声（习题 :exref:`ex_mdl-information-theory-two-part-coin`）。$(0, 1)$ 上间距为 $1/\sqrt{n}$ 的网格有 $\sqrt{n}$ 个点，因此指名最接近的网格点花费 $L(\mathcal{M}_1) = \log_2 \sqrt{n} = \tfrac12 \log_2 1{,}000 \approx 5$ 比特。给定 $\theta$，数据花费 $L(\mathcal{D} \mid \mathcal{M}_1) \approx 1{,}000\, H_2(0.6, 0.4) = 971$ 比特，总计 $976 < 1{,}000$ 比特。MDL 因此选择有偏硬币：在参数上花 $5$ 比特，在数据上省 $29$ 比特。如果我们只观测到 $520$ 次正面，数据上的节省只有 $1.2$ 比特，小于 $5$ 比特的参数成本，MDL 将保留公平硬币。以这种方式对每个实参数收取 $\tfrac12 \log_2 n$ 比特，称为*贝叶斯信息准则*。

事实上，《时间机器》实验已经在应用 MDL。自适应码长是数据的一个有效完整描述，学习模型的成本直接折入比特流。对 $0$ 阶模型，这一学习成本很小：给 $26$ 个自由字母频率各收取 $\tfrac12 \log_2 n \approx 8.7$ 比特，预测约 $226$ 比特，与实际观测的 $183$ 比特相当接近（该准则只保留首项渐近项）。对 $4$ 阶模型，为每个观测到的上下文学习一个单独分布的比特代价超过了第四个上下文字符的节省，因此自适应码长自动偏向 $3$ 阶。

注意，天真的参数计数在这里会错得很离谱。$4$ 阶模型形式上有 $27^4 \cdot 26 \approx 1400$ 万个自由频率；按每个 $8.7$ 比特计，贝叶斯信息准则将评出 1.2 亿比特的惩罚，而这部小说按每字符八比特未压缩也只有 140 万比特。参数计数的渐近性假设数据远多于参数。实际上，那些四字符上下文大多从不出现，自适应码对它们分文不收。每当模型的参数多于数据——包括现代神经网络在内——自适应码长才是仍然有意义的描述长度。

## 熵率与典型序列

到目前为止，我们都把模型当作给定的，并度量其码的长度。现在我们反过来问：对于一个有记忆的来源，*最好的*模型的码能有多短？

### 熵率
:label:`subsec_mdl-entropy-rate`

对独立符号，基本的压缩下限是单符号熵。然而真实文本充满依赖：`q` 之后是 `u`，`th` 之后是 `e` 或 `a` 的次数远多于 `z`。为分析有记忆的来源，设序列 $X_1, X_2, \ldots$ 是*平稳的*，即任何符号块的联合分布在时间平移下不变。

我们使用 :numref:`subsec_mdl-joint-conditional-entropy` 中引入的联合熵和条件熵。在本节余下部分，$H$ 表示随机变量以比特计的熵，而 $H_2(p_1, \ldots, p_k)$ 继续表示显式概率向量的二进制熵。联合熵 $H(X_1, \ldots, X_n)$ 把整个 $n$ 符号块当作单个随机变量，而条件熵 $H(X_n \mid X_{<n}) = \mathbb{E}\big[-\log_2 p(X_n \mid X_{<n})\big]$ 度量最好的下一符号预测器的期望对数损失，即真实来源本身。反复应用链式法则 $H(X, Y) = H(X) + H(Y \mid X)$ 把块熵分解为条件熵之和 $H(X_1, \ldots, X_n) = \sum_{i=1}^n H(X_i \mid X_{<i})$。来源的*熵率*是极限条件熵，等价地，是长块的每符号极限熵：

$$
H_{\textrm{rate}} = \lim_{n \to \infty} \frac{1}{n} H(X_1, \ldots, X_n)
= \lim_{n \to \infty} H(X_n \mid X_{<n}).
$$
:eqlabel:`eq_mdl-entropy_rate`

由于块熵是 $n$ 个条件熵之和，第一个表达式正是第二个表达式中极限项的滑动平均。对任何平稳来源，两个极限都存在且相等，且 $\tfrac1n H(X_1, \ldots, X_n)$ 单调递减趋于 $H_{\textrm{rate}}$ :cite:`Cover.Thomas.1999`，这些事实我们直接引用。直觉很直接：条件化从不增加熵（:numref:`sec_mdl-information_theory`），所以每多一符号上下文只会降低下一符号的不确定性，而不增序列的滑动平均自身也不增。当符号独立同分布时，两个极限立即都化为 $H(X_1)$。

两状态马尔可夫链表明记忆能把下限压低多少。设链发出 `a` 或 `b`，以概率 $0.9$ 停留在当前符号，以概率 $0.1$ 切换。由对称性，两个符号出现得同样频繁，因此孤立地看单个符号的熵为 $H(X_1) = 1$ 比特。然而给定前一个符号，下一个符号就像一枚以概率 $0.1$ 切换的偏斜硬币，因此 $H(X_n \mid X_{n-1}) = H_2(0.9, 0.1) = 0.47$ 比特，再往回看也不增添新信息。仅凭记忆，基本的下限就从每符号 $1$ 比特降到 $0.47$（习题 :exref:`ex_mdl-coding-compression-markov-entropy-rate` 分析一般的不对称两状态链）。

对任何平稳来源，没有唯一可解码码能平均低于每符号 $H_{\textrm{rate}}$ 比特。的确，$n$ 符号块的任何码都是 $n$ 符号块字母表上的符号码；由熵界（经 McMillan 定理推广到唯一可解码码），它每块至少要花 $H(X_1, \ldots, X_n)$ 比特，而单调性保证 $H(X_1, \ldots, X_n) \geq n H_{\textrm{rate}}$。

同样重要的是，这个下限是可达到的。由来源真实条件概率驱动的算术编码器，由 :eqref:`eq_mdl-arith-bound`，花费严格少于消息意外度加两比特。由于 $n$ 符号块在其自身分布下的期望意外度是 $H(X_1, \ldots, X_n)$，编码器平均少于每符号 $\tfrac1n H(X_1, \ldots, X_n) + \tfrac2n$ 比特，当 $n$ 增大时收敛到 $H_{\textrm{rate}}$。

在一个经典实验中，Shannon 请人们猜测印刷英语的下一个字母，并得出其熵率约在每字符 $0.6$ 到 $1.3$ 比特之间 :cite:`Shannon.1951`，远低于均匀随机的字母和空格所需的 $\log_2 27 = 4.75$ 比特。注意，任何可用的压缩器都给出熵率的*上*界：我们的 $3$ 阶计数模型的每字符 $2.55$ 比特就是这样一个上界，而压缩器永远无法证明下界。回到本章导言，损失为每字符 $1.2$ 奈特的语言模型达到每字符 $1.73$ 比特，远低于我们计数模型的 $2.55$，但仍高于 Shannon 范围的上端。

今天最好的上界来自大语言模型。驱动一个算术编码器，:citet:`Deletang.Ruoss.Duquenne.ea.2023` 的模型把 Wikipedia 文本压缩到每字节不到一比特，落在 Shannon 范围之内。在把它当作英语的熵率之前有三个保留：模型的大小没有计入，部分测试文本可能在训练中被见过，而且一个字节的 Wikipedia 标记并不是 Shannon 的 $27$ 字母表中的一个符号。真实速率位于这些界之下的何处，无人知晓。

### 典型序列
:label:`subsec_mdl-aep`

到目前为止我们界定的是*平均*码长。一条单独的长消息是什么样子？真正可能的消息究竟有多少个？回答这一点从第二个角度照亮熵：作为统计可能消息集合的指数。本节其余内容不依赖这一小节，所以第一遍阅读可以跳过。为了使数字具体，考虑以概率 $0.3$ 等于 $1$ 的独立二进制符号，消息长度 $n = 200$。

最可能的消息是全零，概率 $0.7^{200} = 2^{-103}$。有 $60$ 个 1 的消息——即期望计数——概率为 $0.3^{60}\, 0.7^{140} = 2^{-176.3}$，等于 $2^{-nH}$，其中 $H = H_2(0.3, 0.7) = 0.881$ 比特；这样的消息有 $\binom{200}{60} = 2^{172.2}$ 条。与此同时，字符串总数在 $100$ 个 1 处达到峰值，有 $2^{195.9}$ 条，但每条的概率只有 $2^{-225}$，因此它们加起来只占总概率质量的 $2^{-29}$。大多数消息都不太可能发生，而最可能的消息不具代表性。

记 $x_{1:n}$ 为序列 $x_1, \ldots, x_n$。由于符号独立，每符号意外度是 i.i.d. 随机变量的样本均值，每个的期望是 $H = H_2(P)$。由大数定律，这个样本均值依概率收敛到其期望：

$$
-\frac{1}{n}\log_2 P(X_{1:n})
=\frac{1}{n}\sum_{i=1}^n -\log_2 p(X_i)
\xrightarrow{P} H.
$$
:eqlabel:`eq_mdl-aep`

对任意固定容差 $\delta > 0$，长消息因此以趋近于 1 的概率，其意外度落在 $nH$ 比特附近的 $n\delta$ 之内。这一现象称为*渐近均分性*（AEP），它捕捉的消息构成容差 $\delta$ 下的*典型集*：

$$
A_\delta = \Big\{x_{1:n} :\ \Big|-\frac1n \log_2 P(x_{1:n}) - H\Big| < \delta\Big\}.
$$
:eqlabel:`eq_mdl-typical-set`

**命题（AEP）。** *设 $X_1, \ldots, X_n$ 是某个二进制熵为 $H$ 的有限字母表上分布 $P$ 的独立抽取，设 $\delta > 0$。则：(i) 当 $n \to \infty$ 时 $P(A_\delta) \to 1$；(ii) 每个 $x_{1:n} \in A_\delta$ 都满足 $2^{-n(H+\delta)} < P(x_{1:n}) < 2^{-n(H-\delta)}$；(iii) $|A_\delta| \leq 2^{n(H+\delta)}$，而当 $P(A_\delta) \geq 1-\eta$ 时 $|A_\delta| \geq (1-\eta)\,2^{n(H-\delta)}$。*

**证明。** 部分 (i) 直接由 :eqref:`eq_mdl-aep` 得到，部分 (ii) 只是把 $A_\delta$ 的定义不等式取指数。对部分 (iii)，把 (ii) 中的界对 $A_\delta$ 的所有成员求和，得 $1 \geq P(A_\delta) > |A_\delta|\, 2^{-n(H+\delta)}$ 和 $1 - \eta \leq P(A_\delta) < |A_\delta|\, 2^{-n(H-\delta)}$，两个大小界由此直接得出。$\blacksquare$

于是，在指数尺度上，几乎所有的概率质量都集中在约 $2^{nH}$ 条典型序列上，每条出现的概率约为 $2^{-nH}$。记住“大约”隐藏着因子 $2^{\pm n\delta}$，在有限长度下它相当可观：对 $n = 200$ 和 $\delta = 0.1$，这份松弛是 $2^{20}$。

AEP 直接引出 Shannon 的信源编码定理 :cite:`Shannon.1948,Cover.Thomas.1999`。为压缩，给 $A_\delta$ 中每条序列指派一个 $\lceil n(H+\delta) \rceil$ 比特的定长索引，并对任何非典型消息宣告失败。每源符号花费的比特数称为码的*速率*；这里速率为 $H + \delta$（舍入以内），失败概率 $P(A_\delta^c) \to 0$。由于 $\delta > 0$ 可以任意小，每个高于 $H$ 的速率都可达到。（在前面加一个标志比特，并对非典型消息退回到未压缩副本，可使码在相同渐近速率下严格无损。）反之，速率为 $R < H$ 的定长码只有 $2^{nR}$ 个码字，因此它能表示至多 $2^{nR}$ 条消息组成的集合 $B$。取 $\delta < H - R$，我们发现

$$
P(B) \leq P(B \cap A_\delta) + P(A_\delta^c)
< 2^{nR}\, 2^{-n(H-\delta)} + P(A_\delta^c) \to 0.
$$

因此每个速率低于 $H$ 的定长码都以趋近于 1 的概率失败。同一定理对平稳遍历来源也成立，只是把 $H$ 换成 $H_{\textrm{rate}}$，这一推广我们不加证明地接受 :cite:`Cover.Thomas.1999`。

对我们的伯努利来源，我们可以*精确*统计典型集，因为具有相同数量 $j$ 个 1 的所有消息共享相同的概率。下面的单元按 $j$ 把所有 $2^{200}$ 条二进制串分组，对满足 $\delta = 0.1$ 典型性条件的组求和其计数与概率，并把所得大小与基准 $2^{nH} = 2^{176.3}$ 比较。

```{.python .input #mdl-information-theory-typical-sequences-and-the-source-coding-theorem}
n, p, delta = 200, 0.3, 0.1
j = np.arange(n + 1)                                 # number of ones
log_fact = np.concatenate([[0.0], np.cumsum(np.log(np.arange(1, n + 1)))])
log2_count = (log_fact[n] - log_fact[j] - log_fact[n - j]) / np.log(2)
bits_per_symbol = -(j * np.log2(p) + (n - j) * np.log2(1 - p)) / n
log2_prob_j = log2_count - n * bits_per_symbol       # log2 P(j ones)
h = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
typical = np.abs(bits_per_symbol - h) < delta
log2_size = np.logaddexp2.reduce(log2_count[typical])
prob = (2 ** log2_prob_j[typical]).sum()
print(f'H = {h:.3f} bits/symbol, nH = {n * h:.1f} bits')
print(f'typical: 2^{log2_size:.1f} of 2^{n} strings, '
      f'{j[typical].min()} <= j <= {j[typical].max()}')
print(f'probability they carry: {prob:.4f}')
print(f'bounds: {prob:.3f} * 2^{n * (h - delta):.1f} <= |A| '
      f'<= 2^{n * (h + delta):.1f}')
```

这 $2^{188.8}$ 条典型字符串——含有 $44$ 到 $76$ 个 1 的那些——只占全部二进制串的 $2^{11}$ 之一，但它们加起来携带概率 $0.989$。它们的数量超出 $2^{nH}$ 数千倍，因为 $\delta = 0.1$ 容纳了多达 $76$ 个 1 的字符串，而这样的字符串远多于 $60$ 附近的字符串；尽管如此，其大小仍安然落在命题的界 $0.989 \cdot 2^{156.3}$ 和 $2^{196.3}$ 之内。让我们把概率和字符串比例作为 $j$ 的函数画出来，看看它们如何干净地分离。

```{.python .input #mdl-coding-compression-typical-sequences-1}
d2l.plot(j, [log2_prob_j, log2_count - n], 'j (number of ones)', 'log2',
         legend=['probability', 'fraction of strings'],
         ylim=[-60, 0])
```

两条曲线相距甚远地达到峰值。概率质量在 $j = 60$ 处达到峰值，那里的字符串只占所有可能性的 $2^{-28}$ 比例；字符串计数在 $j = 100$ 处达到峰值，那里它们的联合概率只有 $2^{-29}$。最可能的那条字符串（$j = 0$，全零）概率为 $2^{-103}$，完全掉出图外。典型序列既不是最可能的字符串，也不是数量最多的字符串；它们位于计数与单个概率的乘积最大的那个窄带里。

典型集是证明的利器，却是笨拙的实际编码器。直接为典型字符串编索引每条花费 $189$ 比特，比 $nH = 176.3$ 高 $13$ 比特，并且约每百条消息就有一例失败。相比之下，用真实模型的算术编码严格无损，且由 :eqref:`eq_mdl-arith-bound` 平均低于 $nH + 2 = 178.3$ 比特。典型集给我们的是几何直觉：一条长消息几乎必然反映来源的真实构成，而约 $2^{nH}$ 条消息共享这一构成。

## 困惑度

在实践中，语言模型很少以文件大小的形式报告性能。它们在保留文本上报告单个数字——*困惑度*，它不过是本节的码长换了一个单位。

### 困惑度作为分支因子
:label:`subsec_mdl-perplexity`

给定 $n$ 个词元的文本和为下一词元指派概率 $q(\cdot \mid x_{<i})$ 的模型，每词元的平均对数损失（奈特）及其指数——*困惑度* :cite:`Jelinek.Mercer.Bahl.ea.1977`——定义为

$$
\textrm{CE} = -\frac{1}{n}\sum_{i=1}^n \log q(x_i \mid x_{<i}),
\qquad
\textrm{PPL} = \exp(\textrm{CE})
= \Big(\prod_{i=1}^n q(x_i \mid x_{<i})\Big)^{-1/n}.
$$
:eqlabel:`eq_mdl-perplexity-def`

不带分布参数书写时，$\textrm{CE}$ 表示模型在这段特定文本上的经验损失；它对抽自来源的文本的期望是来源与模型之间的交叉熵。第二个表达式表明，困惑度是赋给被观测词元的概率的几何平均的倒数。如 :numref:`subsec_perplexity` 所引入的，困惑度可以直接解释为*有效分支因子*：每一步把概率均匀摊在 $k$ 个词元上的模型困惑度为 $k$，而确定性序列上的完美预测器困惑度为 $1$。

:numref:`subsec_mdl-lm-compressor` 中《时间机器》的结果在字符级文本上把这一点具体化。一个完全无知的模型会在全部 $27$ 个符号中均匀猜测，困惑度为 $27$。仅学习字母频率就把困惑度降到 $16.91$（大约每个字符 $17$ 个等可能的选择），而使用三个字符的上下文把它降到 $5.84$：平均而言，模型对下一字符的不确定程度大约相当于你掷一颗六面骰子。注意，我们的代码把困惑度计算为 $2$ 的每字符比特次幂，而 :eqref:`eq_mdl-perplexity-def` 用的是 $e$ 的每字符奈特次幂；两者给出同一个数，因为对任何对数底 $b$ 都有 $\textrm{PPL} = b^{\textrm{CE}_b}$（习题 :exref:`ex_mdl-information-theory-show-that-perplexity-does`）。

### 困惑度下限

正如码长不能低于熵率，困惑度也有一个基本下限：对平稳来源，期望困惑度至少为 $2^{H_{\textrm{rate}}}$。由于 $\textrm{CE}$ 以奈特度量，而 :eqref:`eq_mdl-entropy_rate` 中的 $H_{\textrm{rate}}$ 以比特度量，两制之间用因子 $\ln 2$ 换算。

**命题（困惑度下限）。** *设 $X_1, \ldots, X_n$ 抽自平稳来源，$q$ 为任意模型，$\textrm{CE}$ 和 $\textrm{PPL}$ 为这段文本在 $q$ 下按 :eqref:`eq_mdl-perplexity-def` 的经验损失和困惑度。则*

$$
\mathbb{E}[\textrm{CE}] \geq H_{\textrm{rate}} \ln 2,
\qquad
\mathbb{E}[\textrm{PPL}] = \mathbb{E}\big[e^{\textrm{CE}}\big] \geq 2^{H_{\textrm{rate}}}.
$$
:eqlabel:`eq_mdl-ppl-floor`

**证明。** 固定任意前缀 $x_{<i}$。模型在给定 $x_{<i}$ 下的期望下一词元损失是真实条件分布 $p(\cdot \mid x_{<i})$ 与 $q(\cdot \mid x_{<i})$ 之间的交叉熵，由 Gibbs 不等式，它至少是来源的条件熵。对前缀取平均给出 $\mathbb{E}[-\log q(X_i \mid X_{<i})] \geq \mathbb{E}[-\log p(X_i \mid
X_{<i})]$。由于序列的对数概率分解为 $\log p(x_{1:n}) = \sum_i \log p(x_i \mid x_{<i})$，对 $i$ 求和并除以 $n$ 得 $\mathbb{E}[\textrm{CE}] \geq \tfrac{\ln 2}{n} H(X_1, \ldots, X_n) \geq
H_{\textrm{rate}} \ln 2$，其中第二个不等式来自每符号块熵的单调下降。最后，由于 $e^x$ 是凸的，Jensen 不等式给出 $\mathbb{E}[e^{\textrm{CE}}] \geq e^{\mathbb{E}[\textrm{CE}]}
\geq 2^{H_{\textrm{rate}}}$。$\blacksquare$

简言之，任何模型在平均意义上的困惑度都不能低于来源内在随机性所允许的水平。为了有数量级的感受，设某文本的熵率为每字符一比特——这是 Shannon 对英语给出的范围内的一个值。那么任何字符级模型都无法战胜期望困惑度 $2$——每个字母一次公平的抛硬币——而我们 $3$ 阶计数模型的 $5.84$ 将远高于这个下限。对真实文本，下限和熵率本身一样不确定，我们只知道上界。

请仔细注意，命题界定的是*期望*；单条短文本的困惑度很容易低于下限。再考虑以概率 $0.9$ 发出 `a` 的来源，其下限为 $2^H = 1.38$。即使在真实模型下，一条十个符号的字符串只要完全不含有 `b`，得分就低于 $1.38$，而这以概率 $0.9^{10} = 35\%$ 发生。即使对于来自这一来源的长文本，困惑度仍几乎有一半的时间低于 $2^H$，只是差距随长度增长而消失。更一般地，对由真实模型打分的遍历来源，单条长文本的困惑度当 $n \to \infty$ 时收敛到 $2^{H_{\textrm{rate}}}$，这一事实我们直接引用。

### 跨分词器的困惑度

由于困惑度按词元平均，其数值直接取决于分词器，因此只有当两个模型共享同一分词器时，才能用原始困惑度比较它们。:numref:`subsec_bits-per-byte` 在三个分词器上演示了这一陷阱，并通过把总意外度除以文本的字节数来解决它。用本节的语言说，这个修正只是把困惑度换算回每单位原始文本的码长。由 $n_{\textrm{char}}$ 个字符组成的文本分成 $n_{\textrm{tok}}$ 个词元，总码长为 $n_{\textrm{tok}} \log_2 \textrm{PPL}$ 比特，给出

$$
\textrm{bpc} = \frac{n_{\textrm{tok}}}{n_{\textrm{char}}}\, \log_2 \textrm{PPL},
$$
:eqlabel:`eq_mdl-bpc`

其中分母只取决于文本本身。当每个字符就是一个字节时——如在我们的 27 符号文本中——每字符比特与正文中使用的每字节比特相同。

本节中从码长到困惑度的每一个量都依赖一个关键要求：编码器与解码器都必须能够对每个符号求值模型的概率 $q(x_i \mid x_{<i})$。当两个分布只能通过样本来访问时——例如把生成模型的输出与真实数据比较——这样的码就不存在。:numref:`sec_mdl-divergences-distances` 和 :numref:`sec_mdl-test-functions-transport` 发展了在只有样本可用时比较分布的方法。

## 总结

一旦与正确的码配对，模型的对数损失就是一个文件大小。任何逐符号的前缀码都必须把每个码字舍入到整数比特，使其最优期望长度落在 $H_2(P)$ 与 $H_2(P) + 1$ 比特之间。算术编码通过每条消息只舍入一次消除了每符号的代价：由任何下一符号模型——包括自回归语言模型——驱动，它把一条序列压缩为其总意外度加至多两比特。在失配模型 $Q$ 下，期望码长是交叉熵 $\textrm{CE}_2(P, Q)$，KL 散度度量用 $Q$ 代替 $P$ 的开销。在《时间机器》上，自适应 $3$ 阶计数模型把文本压缩到每字符 $2.55$ 比特并胜过 `zlib`，而 $4$ 阶更差，因为学习其更稀有上下文所花的比特超过了额外一个字符的节省——这正是最小描述长度原则的体现。对有记忆的平稳来源，没有唯一可解码码的每符号平均比特数低于熵率 $H_{\textrm{rate}}$。最后，困惑度不过是这个码长取指数：它充当有效分支因子，服从期望下界 $2^{H_{\textrm{rate}}}$，且只有在换算回每字符比特或每字节比特之后才能跨不同的分词器比较。

## 习题

1. **McMillan 定理。** 若每个码字拼接都只能以一种方式解析，则码是唯一可解码的。
    1. 证明码 $\{0, 01, 011\}$ 是唯一可解码的但不是无前缀的，并验证它满足 Kraft 不等式。
    1. 证明每个唯一可解码码都满足 Kraft 不等式 :eqref:`eq_mdl-kraft`。提示：把 $\big(\sum_i 2^{-\ell_i}\big)^m$ 展开为对所有由 $m$ 个码字组成的串的 $2^{-(\textrm{total length})}$ 之和，并按它们的总长度 $L$ 分组，其中 $m \leq L \leq m \ell_{\max}$。唯一可解码性允许总长为 $L$ 的串至多 $2^L$ 条，所以和至多为 $m \ell_{\max}$。取 $m$ 次根并令 $m \to \infty$。
   :exlabel:`ex_mdl-coding-compression-mcmillan`

1. **Huffman 码。** Huffman 算法 :cite:`Huffman.1952` 通过反复把两个最不可能的符号合并为其概率之和的一个符号来构造前缀码，并为每次合并的两个成员指派 $0$ 和 $1$。
    1. 在 $P = (0.6, 0.3, 0.1)$ 和 $(0.4, 0.3, 0.2, 0.1)$ 上运行它。报告各码的码字长度和期望长度，并与 Shannon 码及 $H_2$ 并列。
    1. 证明 Huffman 码在所有前缀码中期望长度最小。先证明在最优码中 $p_i > p_j$ 蕴含 $\ell_i \leq \ell_j$，且两个最长的码字长度相同并且可以取作树中的兄弟。然后证明合并两个最不可能的符号 $i, j$ 使问题减少一个符号，且 $\mathbb{E}[\ell] = \mathbb{E}[\ell'] + p_i + p_j$，其中 $\ell'$ 是合并后码的长度。用归纳法收尾。提示：交换两个码字并比较期望长度。
    1. 对以概率 $0.9$ 发出 `a` 的来源，证明每个符号码每符号至少花一比特。然后以 Huffman 算法把符号*成对*编码为四符号来源，并核对正文的每原始符号 $0.645$ 比特。对三元组做同样的计算。每种情形下超出熵的松弛与界 $1/n$ 相比如何？
    1. 考虑长度为 $1, 2, \ldots, k-1, k-1$ 的线性猜测码。将概率排序，$p_1 \geq \cdots \geq p_k$，并证明只要对每个 $i$ 都有 $p_i \geq \sum_{j > i} p_j$，Huffman 算法就能返回这些长度，从而线性猜测此时是最优前缀码。来源 $(0.4, 0.3, 0.2, 0.1)$ 违反该条件。对它而言线性猜测最优吗？
   :exlabel:`ex_mdl-coding-compression-huffman`

1. [code] **精确算术编码。** ● :numref:`subsec_mdl-arithmetic-coding` 的区间收窄把 `lo` 和 `hi` 存为浮点数。抽取一条 $n = 1000$ 个符号的消息，每个符号以概率 $0.9$ 为 `a`，否则为 `b`。
    1. 用模型 $q(\texttt{a}) = 0.9$ 对这条消息运行浮点收窄。经过多少个符号后 `hi - lo` 与概率的乘积之差首次超过 $0.1\%$？经过多少个符号后它变为零？把两个答案与双精度数的 $53$ 位有效数字联系起来。
    1. 用精确有理数（`fractions.Fraction`）重复收窄。像正文的单元那样指名最终区间内的一个点，写一个重放模型以恢复消息的解码器，并把码长与消息的意外度以及 $n H_2(0.9, 0.1)$ 比较。
    1. 用失配模型 $q(\texttt{a}) = 0.7$ 编码同一条消息。把码长的增加与 $n D_{\textrm{KL}}^{(2)}(P \| Q)$ 比较。为什么对单条消息这两个数会不同？
   :exlabel:`ex_mdl-information-theory-exact-arithmetic-coding`

1. [extended] **自适应上下文模型压缩。** ●● 正文的 `adaptive_bits` 是 :eqref:`eq_mdl-mdl` 意义上的一个完整描述长度，学习模型的成本就包含在其中。由 :eqref:`eq_mdl-arith-bound`，由其预测驱动的算术编码器至多多花两比特。:citet:`Blier.Ollivier.2018` 用这类 prequential 码度量深度网络的描述长度。
    1. 把正文的实验扩展到 $m = 0, 1, \ldots, 8$。对每个 $m$，把自适应码长与计数取自整个文本的 $m$ 阶模型的每字符交叉熵比较，并与 `zlib` 比较。
    1. 解释为什么自适应码长在某个 $m$ 处有最小值，而拟合模型的交叉熵持续下降。MDL 会选择哪一阶？拟合模型的交叉熵漏掉了 :eqref:`eq_mdl-mdl` 的哪一项？
    1. 设计一个组合多个阶的上下文的自适应模型，例如当长上下文计数很少时退回到更短的上下文。报告你尝试过的每个模型连同 `zlib` 的每字符比特表，以及一段关于最关键设计选择的文字。
   :exlabel:`ex_mdl-information-theory-adaptive-compression`

1. **硬币的两部码。** ● 由 $n$ 次抛硬币组成的序列 $\mathcal{D}$ 含 $j$ 次正面，$\hat\theta = j/n$。假设 $\mathcal{M}_0$ 是公平硬币：它没有参数要描述，且 $L(\mathcal{D} \mid \mathcal{M}_0) = n$ 比特。假设 $\mathcal{M}_1$ 是偏差为 $\theta$ 的硬币。其编码器在 $(0, 1)$ 内间距为 $\Delta$ 的网格上发送最接近 $\hat\theta$ 的点 $\theta_q$，这花费 $L(\mathcal{M}_1) = \log_2(1/\Delta)$ 比特，且解码器知道 $n$ 和 $\Delta$。
    1. 用分解 :eqref:`eq_mdl-ce2-decomp` 证明 $L(\mathcal{D} \mid \mathcal{M}_1) = n H_2(\hat\theta, 1 - \hat\theta)
       + n D_{\textrm{KL}}^{(2)}(\hat\theta \,\|\, \theta_q)$，其中 KL 散度是具有这些参数的伯努利分布的 KL 散度。以奈特计，这个 KL 散度在二阶近似下为 $(\theta_q - \hat\theta)^2 / \big(2\hat\theta(1 - \hat\theta)\big)$。推导该展开，并证明 $\mathcal{M}_1$ 的总长度 :eqref:`eq_mdl-mdl` 超出 $n H_2(\hat\theta, 1 - \hat\theta)$ 至多约 $\log_2(1/\Delta) + n\Delta^2 /
       \big(8\hat\theta(1 - \hat\theta) \ln 2\big)$ 比特。
    1. 哪个间距 $\Delta$ 最小化这个界？解码器必须在解码 $\theta_q$ 之前知道 $\Delta$。为什么因此这个码不能使用该最小化子？证明只依赖于 $n$ 的间距 $\Delta = 1/\sqrt{n}$ 给出超额 $\tfrac{1}{2}\log_2 n + O(1)$ 比特，只要 $\hat\theta$ 与 $0$ 和 $1$ 保持有界距离。
    1. 取 $n = 1000$ 和近似 $L(\mathcal{M}_1) + L(\mathcal{D} \mid \mathcal{M}_1) \approx
       n H_2(\hat\theta, 1 - \hat\theta) + \tfrac{1}{2}\log_2 n$ 比特。正文表明在 $j = 600$ 时 $\mathcal{M}_1$ 以 $24$ 比特获胜。在 $j = 520$ 时哪个假设获胜？$j$ 必须离 $n/2$ 大约多远 $\mathcal{M}_1$ 才能获胜，这在公平硬币下 $j$ 的多少个标准差 $\sqrt{n}/2$ 之外？
   :exlabel:`ex_mdl-information-theory-two-part-coin`

1. **两状态链的熵率。** $\{\texttt{a},
   \texttt{b}\}$ 上的链以概率 $0.1$ 从 `a` 移到 `b`，以概率 $0.3$ 从 `b` 移到 `a`，并从其平稳分布出发。
    1. 求平稳分布和以比特计的 $H(X_1)$。
    1. 证明 $H(X_n \mid X_{n-1}) = \sum_s \pi_s H_2(r_s, 1 - r_s)$ 比特，其中 $\pi$ 是平稳分布，$r_s$ 是状态 $s$ 的离开概率，并证明熵率等于该值。计算它。
    1. 证明 $\tfrac1n H(X_1, \ldots, X_n) = \tfrac1n\big(H(X_1) +
       (n-1) H_{\textrm{rate}}\big)$，且它递减到 $H_{\textrm{rate}}$。
    1. 考虑两个极限。当两个离开概率都等于 $\tfrac12$ 时，链是 i.i.d. 的，速率为 $1$ 比特。当两个离开概率都等于 $r$ 时，速率当 $r \to 0$ 时趋于 $0$，而 $H(X_1)$ 保持 $1$ 比特。$H(X_1)$ 对链的可压缩程度说明了什么？
    1. [code] 模拟第一条链的 $10^5$ 步，并用正文的 `adaptive_bits` 以 $0$、$1$ 和 $2$ 阶编码它们。哪些阶达到了速率？$0$ 阶长度收敛到什么？
   :exlabel:`ex_mdl-coding-compression-markov-entropy-rate`

1. [code] **典型集与高概率集。** ● :numref:`subsec_mdl-aep` 的代码在来自 $p = 0.3$ 的伯努利来源、长度为 $n = 200$ 的二进制串的每符号意外度落在以比特计的熵 $H$ 附近 $\delta = 0.1$ 比特之内时，宣布它是典型的。它找到 $2^{188.8}$ 条典型字符串，落在 AEP 命题的界 $0.989 \cdot 2^{156.3} \leq |A_\delta| \leq 2^{196.3}$ 之内，且远高于 $2^{nH} = 2^{176.3}$。
    1. 哪条字符串最可能？计算它的每符号意外度并判断它是否典型。为什么这条字符串对压缩无关紧要？
    1. 设 $A$ 为典型集，$B$ 为任何满足 $P(B) \geq 1 - \eta$ 的字符串集合。证明 $P(A \cap B) \geq 1 - \eta - P(A^c)$，并推出 $|B| \geq \big(1 - \eta - P(A^c)\big)\, 2^{n(H - \delta)}$。
    1. 概率至少为 $0.9$ 的最小集合按概率递减的顺序收集字符串。像代码那样按 1 的个数 $j$ 把字符串分组，并对 $n = 200$、$1000$、$5000$ 和 $20000$ 计算该集合大小的 $\tfrac{1}{n}\log_2$。把它与 $H$ 以及同一 $n$ 下的 $\tfrac{1}{n}\log_2 |A_\delta|$ 比较。两个集合中哪一个按 $2^{nH}$ 增长？为什么固定 $\delta$ 的典型集不是？

   *改编自 David Tse,
   [EE376A/Stats376A: Information Theory, Homework 2](https://web.stanford.edu/~kedart/ee376a_winter1617/hw2.pdf),
   Problem 6。*
   :exlabel:`ex_mdl-information-theory-typical-sets`

1. **跨分词器的困惑度。** 困惑度按词元计算，因此它取决于文本如何被切分成词元。
    1. 证明 $b^{\textrm{CE}_b}$ 对每个对数底 $b$ 都是同一个数，其中 $\textrm{CE}_b$ 是以底 $b$ 为单位计的每词元交叉熵。
    1. 两个语言模型在同一段 $10^6$ 字符的文本上评估。模型 A 的分词器把它切成 $2.5 \times 10^5$ 个词元，A 的每词元困惑度为 $20$。模型 B 的分词器把它切成 $6.7 \times 10^5$ 个词元，B 的每词元困惑度为 $8$。用 :eqref:`eq_mdl-bpc` 把两个结果换算成每字符比特。哪个模型对文本的预测更好？
    1. 取文本的熵率为每字符一比特，这是 :citet:`Shannon.1951` 为英语估计的范围内的一个值。由 :eqref:`eq_mdl-ppl-floor`，期望每词元困惑度至少为 $2^{H}$，其中 $H$ 是以比特计的每*词元*熵率。用 A 的分词器，任何模型在期望意义上能达到的最低困惑度是多少？用 B 的呢？每个模型离它的下限还有多远？
    1. 用两句话解释为什么两个困惑度不能直接比较，而两个每字符比特的值可以。
   :exlabel:`ex_mdl-information-theory-show-that-perplexity-does`

[Discussions](https://d2l.discourse.group/t/36865)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §37.2]{.kicker}

编码、压缩与困惑度<br>**前缀码 · Kraft 不等式 · 算术编码 · MDL · 熵率 · AEP · 困惑度**
:::
:::

::: {.slide title="为什么更好的预测产生更短的文件？"}
[动机与核心问题]{.kicker}

::: {.cols .vc}
::: {.col}
- **压缩《时间机器》（$173{,}428$ 字符，$27$ 个符号）：** 原始 ASCII 需要 $8.00\text{ bpc}$，固定的 27 符号码需要 $4.75\text{ bpc}$，`zlib -9` 需要 $2.84\text{ bpc}$，而一个微小的自适应 3 阶字符模型达到 **$2.55\text{ bpc}$**。
- **预测 = 压缩：** 任何因果模型 $q(x_i \mid x_{<i})$ 与算术编码器配对，都能把 $n$ 个符号存储在 $-\sum_{i=1}^n \log_2 q(x_i \mid x_{<i}) + 2$ 比特之内。
:::

::: {.col .fig .big}
@fig:ch37-info-time-machine-bpc
:::
:::
:::

::: {.slide title="无前缀码与二叉编码树"}
[无歧义解析]{.kicker}

接收方如何解析一条在符号之间没有分隔符的拼接比特流？

::: {.cols .vc}
::: {.col}
- **无前缀保证：** 若任何码字都不是其他码字的前缀，则符号码是*无前缀的*。流 `110010111` 在 $\{0, 10, 110, 111\}$ 下唯一且即时地解析为 `110|0|10|111`。
- **二叉树几何：** 长度为 $\ell_i$ 的每个码字位于深度 $\ell_i$ 的叶子上，并剪掉其下所有后代，消耗完整二叉树的 $2^{-\ell_i}$ 比例。
- **用尽树预算：** 长度 $(1, 2, 3, 3)$ 花费 $\tfrac12 + \tfrac14 + \tfrac18 + \tfrac18 = 1$，没有留下未用的叶子。
:::

::: {.col .fig}
@fig:mdl-it-kraft-tree
:::
:::
:::

::: {.slide title="Kraft 不等式：二进区间证明"}
[前缀码的存在性]{.kicker}

::: {.cols .vc}
::: {.col}
整数长度为 $\ell_1, \ldots, \ell_k$ 的无前缀二进制码存在，当且仅当：

$$\sum_{i=1}^k 2^{-\ell_i} \le 1$$

- **必要性（$\Rightarrow$）：** 长度为 $\ell$ 的码字 $c$ 对应到二进区间 $[0.c, 0.c + 2^{-\ell}) \subset [0, 1)$。无前缀 $\iff$ 区间不相交 $\implies$ 总宽度 $\le 1$。
- **充分性（$\Leftarrow$）：** 排序 $\ell_1 \le \cdots \le \ell_k$ 并从左到右打包宽度 $2^{-\ell_i}$；每个起点 $s_i$ 都是 $2^{-\ell_i}$ 的整数倍。
:::

::: {.col .fig}
@fig:ch37-info-kraft-dyadic-intervals
:::
:::
:::

::: {.slide title="最优码字长度与意外度匹配"}
[Lagrange 乘子推导]{.kicker}

给定符号概率 $P = (p_1, \ldots, p_k)$，在 Kraft 预算 $\sum_{i=1}^k 2^{-\ell_i} = 1$ 的约束下，哪些码字长度最小化期望长度 $\mathbb{E}[\ell] = \sum_{i=1}^k p_i \ell_i$？

- **Lagrange 乘子的连续松弛：** 把 Lagrange 函数 $\sum_i p_i \ell_i + \lambda(\sum_i 2^{-\ell_i} - 1)$ 对 $\ell_i$ 求导并置零得 $p_i - \lambda (\ln 2) 2^{-\ell_i} = 0$，于是 $2^{-\ell_i} \propto p_i$。对 $i$ 求和迫使 $2^{-\ell_i} = p_i$：
  $$\ell_i^* = \log_2 \frac{1}{p_i}, \qquad \mathbb{E}[\ell^*] = \sum_{i=1}^k p_i \log_2 \frac{1}{p_i} = H_2(P)$$
- **整数舍入（Shannon 码）：** 实际码字需要整数长度。把每个理想长度向上取整得到 **Shannon 长度** $\ell_i = \lceil \log_2(1/p_i) \rceil$，它自动满足 $2^{-\ell_i} \le p_i$ 并通过 Kraft 检验（$\sum_i 2^{-\ell_i} \le \sum_i p_i = 1$）。
:::

::: {.slide title="前缀码的基本熵夹逼"}
[Shannon 信源编码界]{.kicker}

::: {.cols .vc}
::: {.col}
设已用的 Kraft 预算为 $Z = \sum_i 2^{-\ell_i} \le 1$，隐含分布为 $q_i = 2^{-\ell_i}/Z$，则期望长度分解为三项：

$$\mathbb{E}_P[\ell] = H_2(P) + D_{\textrm{KL}}^{(2)}(P \| Q) + (-\log_2 Z) \ge H_2(P)$$

- **Shannon 夹逼：** 取 $\ell_i = \lceil \log_2(1/p_i) \rceil < \log_2(1/p_i) + 1$ 保证 $H_2(P) \le \mathbb{E}_P[\ell] < H_2(P) + 1$。
:::

::: {.col .fig}
@fig:ch37-info-entropy-waste-split
:::
:::
:::

::: {.slide title="Shannon 码与 Huffman 码及一比特之墙"}
[最优符号码]{.kicker}

::: {.cols .vc}
::: {.col}
- **Huffman 贪心合并：** 反复合并两个最稀有的符号使 $Z = 1$，把 $P = (0.6, 0.3, 0.1)$ 上的期望长度从 Shannon 的 $1.60$ 比特降到 $1.40$ 比特（$H_2 = 1.295$）。
- **一比特符号之墙：** 由于每个符号码字都有 $\ell_i \ge 1$，*没有符号码*能低于 $1.00$ 比特/符号——即使 $P(\texttt{a}) = 0.9$ 的 $H_2(P) = 0.469$ 比特也一样。
:::

::: {.col .fig .big}
@fig:ch37-info-shannon-vs-huffman
:::
:::
:::

::: {.slide title="失配码：交叉熵即文件长度"}
[在模型 Q 下编码]{.kicker}

当我们从模型 $Q$ 构造 Shannon 码 $\ell_i = \lceil \log_2(1/q_i) \rceil$ 并把它用于抽自 $P$ 的数据时，其期望码长被交叉熵 $\textrm{CE}_2(P, Q) = H_2(P) + D_{\textrm{KL}}^{(2)}(P \| Q)$ 夹逼：

$$\textrm{CE}_2(P, Q) \le \mathbb{E}_P[\ell] < \textrm{CE}_2(P, Q) + 1$$

@!information-theory-coding
:::

::: {.slide title="算术编码：每条消息一个区间"}
[流码]{.kicker}

**算术编码**无需查找表即达到分块编码的效率：把整条 $n$ 符号消息 $x_{1:n}$ 即时映射到 $[0, 1)$ 的一个宽度为 $w = \prod_{i=1}^n q(x_i \mid x_{<i})$ 的子区间：

![](../img/mdl-it-arith-intervals.svg){width=100%}

- 在第 $i$ 步，编码器按 $q(\cdot \mid x_{<i})$ 的比例细分当前区间 $[lo, hi)$，并保留被观测符号 $x_i$ 对应的那一片。
:::

::: {.slide title="算术编码的两比特开销界"}
[二进区间选择]{.kicker}

::: {.cols .vc}
::: {.col}
要指定一个完全落在宽度为 $w = \prod_{i=1}^n q(x_i \mid x_{<i})$ 的 $[lo, hi)$ 之内的二进区间 $[m 2^{-\ell}, (m+1)2^{-\ell})$，取 $\ell = \lceil\log_2(1/w)\rceil + 1$（$2^{-\ell} \le w/2$）：

$$\ell < \sum_{i=1}^n \log_2 \frac{1}{q(x_i \mid x_{<i})} + 2\text{ bits}$$

- **摊薄的舍入：** 舍入对整条消息只发生*一次*，因此每符号开销 $2/n \to 0$ 当 $n \to \infty$。
:::

::: {.col .fig}
@fig:ch37-info-arith-two-bit-overhead
:::
:::
:::

::: {.slide title="代码中的算术编码：6 比特 vs. 13 比特"}
[现场演示]{.kicker}

对 10 个符号的消息 `aaaaaaaaba`（在 $q(\texttt{a}) = 0.9$ 下意外度 $4.69$ 比特），算术编码输出 6 比特的码字 `011001`，而逐符号的 Shannon 编码要花 13 比特：

@!mdl-information-theory-from-symbol-codes-to-arithmetic-coding

::: {.d2l-note .warn}
**系统陷阱（53 位浮点下溢）：** 朴素的 IEEE-754 双精度（`float64`）在约 $100$ 个符号后把 `hi - lo` 下溢为零。生产级编码器使用定宽整数寄存器，并在 `lo` 与 `hi` 的最高位一致时立即流式输出前导比特。
:::
:::

::: {.slide title="任何自回归语言模型都是压缩器"}
[自适应与预训练模型]{.kicker}

由于算术编码只需要下一符号概率 $q(\cdot \mid x_{<i})$，*任何*因果预测器（从 n-gram 表到 Transformer LLM）都成为无损压缩器：

- **自适应 $m$ 阶计数模型：** 用加 $\tfrac12$（Krichevsky–Trofimov）平滑的运行计数（$k = 27$），从前 $m$ 个字符的上下文 $s = x_{i-m:i}$ 预测字符 $x_i$：
  $$q(x \mid s) = \frac{c(s, x) + 1/2}{c(s) + k/2}$$
- **零参数传输开销：** 计数在编码*完*每个字符*之后*更新，因此解码器以同步的步调更新相同的计数，无需接收头部表。
:::

::: {.slide title="任何自回归语言模型都是压缩器（续）"}
[自适应与预训练模型]{.kicker}

@mdl-coding-compression-a-language-model-as-a-compressor-1
:::

::: {.slide title="压缩《时间机器》：上下文权衡"}
[实证压缩基准]{.kicker}

在《时间机器》（$173{,}428$ 字符）上评估自适应上下文长度 $m \in \{0, 1, 2, 3, 4\}$，揭示出偏差-方差 / 热身权衡：

@!mdl-coding-compression-a-language-model-as-a-compressor-2

- **为什么 3 阶获胜（$2.55$ bpc vs. `zlib` $2.84$ bpc）：** 三个字符足以捕捉英语词素，同时出现得足够频繁使计数迅速积累；4 阶（$27^4 \approx 530{,}000$ 个上下文）在稀有上下文热身上浪费的比特，多于第 4 个字符带来的节省。
:::

::: {.slide title="预训练 LLM 作为通用压缩器"}
[参数化与自适应的权衡]{.kicker}

::: {.cols .vc}
::: {.col}
- **冻结的 70B LLM + 算术编码器（Delétang et al., 2023）：** 把原始 ImageNet 图像块压缩到 **$43.4\%$**（胜过 PNG 的 $58.5\%$），把 LibriSpeech 音频压缩到 **$16.4\%$**（胜过 FLAC 的 $30.3\%$）。
- **两部 MDL 的提醒：** 若接收方尚未持有 $140\text{ GB}$ 的权重（每参数 $2$ 字节），传输模型将把 $1\text{ GB}$ 的数据集膨胀到 $>14{,}000\%$。
:::

::: {.col .fig .big}
@fig:ch37-info-llm-universal-compressor
:::
:::
:::

::: {.slide title="最小描述长度（MDL）与 BIC"}
[以比特计的奥卡姆剃刀]{.kicker}

::: {.cols .vc}
::: {.col}
**最小描述长度（MDL）**选择最小化两部分文件总大小的模型 $\mathcal{M}$：

$$\hat{\mathcal{M}} = \operatorname{argmin}_{\mathcal{M}}\big[L(\mathcal{M}) + L(\mathcal{D} \mid \mathcal{M})\big]$$

- **BIC 规则（每参数 $\tfrac12\log_2 n$ 比特）：** 经验参数不确定性按 $1/\sqrt{n}$ 缩放，因此一个 $\sqrt{n}$ 的网格在 $n = 1{,}000$ 时花费约 $5$ 比特。
- **自适应 prequential 优势：** 只为文本流中真正出现的上下文付费。
:::

::: {.col .fig}
@fig:ch37-info-mdl-two-part-code
:::
:::
:::

::: {.slide title="有记忆平稳源的熵率"}
[序列的基本极限]{.kicker}

对有记忆的平稳随机过程 $X_1, X_2, \ldots$，每符号的基本压缩下限是**熵率**：

$$H_{\textrm{rate}} = \lim_{n \to \infty} \frac{1}{n} H(X_1, \ldots, X_n) = \lim_{n \to \infty} H(X_n \mid X_{<n})$$

- **随上下文单调下降：** 由链式法则 $H(X_{1:n}) = \sum_{i=1}^n H(X_i \mid X_{<i})$ 以及条件化从不增加熵这一事实，$H(X_n \mid X_{<n})$ 及其 Cesàro 平均 $\frac{1}{n}H(X_{1:n})$ 单调下降到 $H_{\textrm{rate}}$。
- **粘性马尔可夫链示例：** 设 $X_n \in \{\texttt{a}, \texttt{b}\}$ 以概率 $0.9$ 停留在当前状态，以概率 $0.1$ 切换。由对称性，边缘分布是均匀的（$H(X_1) = 1\text{ bit}$），但给定 $X_{n-1}$，转移熵为 $H_{\textrm{rate}} = H(X_n \mid X_{n-1}) = H_2(0.9, 0.1) = 0.469\text{ bits/symbol}$。
:::

::: {.slide title="达到并界定熵率"}
[英语压缩阶梯]{.kicker}

::: {.cols .vc}
::: {.col}
- **基本下限：** 没有唯一可解码的分块码能平均低于 $H_{\textrm{rate}}$ 比特/符号，而在真实条件模型下，算术编码达到 $\frac{1}{n}H(X_{1:n}) + \frac{2}{n} \to H_{\textrm{rate}}$。
- **英语进展（$\textrm{PPL} = 2^{\textrm{bpc}}$）：** 从均匀的 $4.75\text{ bpc}$（$\textrm{PPL} = 27$）降到一元模型的 $4.08\text{ bpc}$、`zlib` 的 $2.84\text{ bpc}$、3 阶模型的 $2.55\text{ bpc}$（$\textrm{PPL} = 5.84$）、神经语言模型的 $1.73\text{ bpc}$，以及 Shannon 的人类界 $0.6\text{–}1.3\text{ bpc}$（$\textrm{PPL} \approx 1.5\text{–}2.5$）。
:::

::: {.col .fig .big}
@fig:ch37-info-english-compression-ladder
:::
:::
:::

::: {.slide title="渐近均分性（AEP）"}
[典型序列]{.kicker}

对 i.i.d. 抽取 $X_1, \ldots, X_n \sim P$（二进制熵 $H = H_2(P)$），弱大数定律蕴含 $-\frac{1}{n}\log_2 P(X_{1:n}) = -\frac{1}{n}\sum_{i=1}^n \log_2 P(X_i) \xrightarrow{P} H$。容差 $\delta > 0$ 下的**典型集**为：

$$A_\delta = \left\{x_{1:n} : \left|-\frac{1}{n}\log_2 P(x_{1:n}) - H\right| < \delta\right\}$$

- **1. 集中（$P(A_\delta) \to 1$）：** 当 $n \to \infty$ 时，几乎所有的概率质量都集中在 $A_\delta$ 内。
- **概率均分：** 每条典型序列 $x_{1:n} \in A_\delta$ 的概率满足 $2^{-n(H+\delta)} < P(x_{1:n}) < 2^{-n(H-\delta)}$。
- **指数级基数（$|A_\delta| \approx 2^{nH}$）：** 把概率界对 $A_\delta$ 求和得 $(1-\eta)2^{n(H-\delta)} \le |A_\delta| \le 2^{n(H+\delta)}$，证明为 $A_\delta$ 编索引需要 $n(H+\delta)$ 比特，而任何速率为 $R < H$ 的定长码的失败概率 $\to 1$。
:::

::: {.slide title="典型序列并非最可能的序列"}
[典型集的几何]{.kicker}

对 $n = 200$ 个 i.i.d. $\textrm{Bernoulli}(0.3)$ 比特（$H = 0.881\text{ bits}$，$nH = 176.3\text{ bits}$，$\delta = 0.1$），精确的二项求和统计出典型集（$44 \le j \le 76$ 个 1）：

@!mdl-information-theory-typical-sequences-and-the-source-coding-theorem
:::

::: {.slide title="把概率质量与字符串计数分开"}
[可视化 AEP 集中]{.kicker}

为什么典型集位于 $j = np = 60$ 个 1 附近，而不是 $j = 0$ 或 $j = 100$ 处？

::: {.cols .vc}
::: {.col}
- **最可能的字符串（$j = 0$，全零）：** 单个概率为 $0.7^{200} = 2^{-103}$，但这样的字符串只有 $\binom{200}{0} = 1$ 条，因此它完全不典型（$0.515\text{ bits/symbol} \notin H \pm \delta$）。
- **数量最多的字符串（$j = 100$ 个 1）：** 存在 $\binom{200}{100} = 2^{195.9}$ 条，但每条的概率只有 $2^{-225}$，总计 $2^{-29}$。
- **典型带（$j \approx 60$）：** 乘积 $\binom{n}{j} p^j (1-p)^{n-j}$ 在 $2^{172.2}$ 条字符串各自携带约 $2^{-176.3}$ 处达到峰值。
:::

::: {.col .fig}
@!mdl-coding-compression-typical-sequences-1
:::
:::
:::

::: {.slide title="困惑度是取指数后的码长"}
[语言模型评估]{.kicker}

语言模型通过保留集交叉熵损失 $\textrm{CE} = -\frac{1}{n}\sum_{i=1}^n \log q(x_i \mid x_{<i})$ 的指数——**困惑度**——来报告性能：

$$\textrm{PPL} = \exp(\textrm{CE}) = 2^{\textrm{CE}_2} = \left(\prod_{i=1}^n q(x_i \mid x_{<i})\right)^{-1/n}$$

- **底数无关性：** 由于 $e^{\textrm{CE}} = 2^{\textrm{CE}/\ln 2} = b^{\textrm{CE}_b}$，无论损失以奈特还是比特计算，困惑度都相同。
- **有效分支因子：** 每一步把概率均匀摊在 $k$ 个可能的下一词元上的模型有 $\textrm{CE}_2 = \log_2 k$ 比特和 $\textrm{PPL} = k$；完美的确定性预测器有 $\textrm{PPL} = 1$。
- **在《时间机器》上的可解释性：** 3 阶上下文把下一字符的不确定性从 $27$ 种可能降到 $5.84$ 的有效分支因子（大约每个字符掷一次六面骰）。
:::

::: {.slide title="期望困惑度下限：2 的熵率次方"}
[Gibbs + Jensen 推导]{.kicker}

在熵率为 $H_{\textrm{rate}}$ 比特/词元的平稳来源上，期望困惑度能低到什么程度？

::: {.d2l-note .rule}
**命题（困惑度下限）：** 对任何平稳来源 $P$ 和任何自回归模型 $q$，$\mathbb{E}[\textrm{CE}] \ge H_{\textrm{rate}} \ln 2$ 且 $\mathbb{E}[\textrm{PPL}] = \mathbb{E}[e^{\textrm{CE}}] \ge 2^{H_{\textrm{rate}}}$。
:::

- **第 1 步（逐点的 Gibbs 不等式）：** 在前缀 $x_{<i}$ 的条件下，期望模型损失至少是真实条件熵：$\mathbb{E}[-\log q(X_i \mid X_{<i})] \ge \mathbb{E}[-\log p(X_i \mid X_{<i})]$。
- **第 2 步（链式法则与平稳性）：** 对 $i = 1, \ldots, n$ 取平均得 $\mathbb{E}[\textrm{CE}] \ge \frac{\ln 2}{n}H(X_{1:n}) \ge H_{\textrm{rate}} \ln 2$。
- **第 3 步（凸函数 $e^x$ 的 Jensen 不等式）：** $\mathbb{E}[\textrm{PPL}] = \mathbb{E}[e^{\textrm{CE}}] \ge e^{\mathbb{E}[\textrm{CE}]} \ge e^{H_{\textrm{rate}}\ln 2} = 2^{H_{\textrm{rate}}}$。$\blacksquare$
  *(注意：该界适用于期望 $\mathbb{E}[\textrm{PPL}]$；在 $P(\texttt{a})=0.9$ 下，一条碰巧十个字符全为 $\texttt{a}$ 的字符串以概率 $0.9^{10} = 35\%$ 得分低于 $2^H = 1.38$。)*
:::

::: {.slide title="跨不同分词器比较困惑度"}
[系统陷阱：词元粒度]{.kicker}

::: {.cols .vc}
::: {.col}
由于困惑度是*按词元*定义的，不同词表的模型必须通过**每字符比特（bpc）**或**每字节比特（bpb）**来比较：

$$\textrm{bpc} = \frac{n_{\textrm{tok}}}{n_{\textrm{char}}}\log_2 \textrm{PPL}$$

- **粗粒度子词 vs. 细粒度字符（$10^6$ 字符）：** 模型 A（$2 \times 10^5$ 个词元，$\textrm{PPL} = 32$）达到 **$1.00\text{ bpc}$**，胜过模型 B（$5 \times 10^5$ 个词元，$\textrm{PPL} = 8$，**$1.50\text{ bpc}$**）$33\%$，尽管其词元级 PPL 高出 $4\times$。
:::

::: {.col .fig}
@fig:ch37-info-tokenizer-bpc-normalization
:::
:::
:::

::: {.slide title="概念自查：前缀码、AEP 与困惑度"}
[检验你的理解]{.kicker}

测试你对信源编码和语言模型评估的掌握：

1. **Shannon 与 Huffman 长度：** 对 $P = (0.6, 0.3, 0.1)$（$H_2(P) = 1.295$ 比特），Shannon 规则与 Huffman 算法分别给出什么码字长度和期望码长？
2. **典型集编索引 vs. 算术编码：** 对 $n = 200$ 次 $\textrm{Bernoulli}(0.3)$ 抽取（$nH = 176.3$ 比特），为 $\delta = 0.1$ 的典型集（$2^{188.8}$ 条字符串）编索引花费 $189$ 比特。算术编码在期望长度和失败率上与之相比如何？
3. **均匀词表基线：** 一个刚初始化的 LLM 对词表中每个词元指派均匀概率 $1/50{,}000$。它的困惑度是多少？以每词元比特和每词元奈特计的损失是多少？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **符号码：** Shannon 把意外度 $(0.74, 1.74, 3.32)$ 向上取整为 $(1, 2, 4)$，得 $\mathbb{E}[\ell] = 1.60\text{ bits}$（$Z = 0.8125$）。Huffman 合并两个最稀有的符号得 $(1, 2, 2)$，$\mathbb{E}[\ell] = 1.40\text{ bits}$（$Z = 1$）。
2. **AEP vs. 算术编码：** 为 $A_{0.1}$ 编索引花费 $189\text{ bits}$（比 $nH$ 高 $12.7$ 比特），并在 $A_{0.1}$ 之外的 $1.1\%$ 消息上失败；算术编码对*所有*消息严格无损，平均低于 $nH + 2 = 178.3\text{ bits}$。
3. **均匀 LLM：** $\textrm{PPL} = 50{,}000$（分支因子）；损失为 $\log_2 50{,}000 \approx 15.61\text{ bits/token}$ 或 $\ln 50{,}000 \approx 10.82\text{ nats/token}$。
:::
:::

::: {.slide title="总结：信源编码与压缩指标"}
[要点回顾]{.kicker}

| 概念 / 方法 | 数学公式 / 界 | 每符号开销 | 深度学习 / 压缩中的作用 |
|:--|:---|:---|:---|
| **Kraft 不等式** | $\sum_{i=1}^k 2^{-\ell_i} \le 1$ | 确切的树 / 二进预算 | 前缀码 / 唯一可解码码的充要条件 |
| **Shannon 符号码** | $\ell_i = \lceil \log_2(1/q_i) \rceil$ | $\textrm{CE}_2(P, Q) \le \mathbb{E}_P[\ell] < \textrm{CE}_2 + 1$ | 把交叉熵和 KL 散度与码字长度联系起来 |
| **算术编码** | 宽度为 $w = \prod_i q(x_i \mid x_{<i})$ 的子区间 | $< \frac{2}{n}$ 比特/符号（总共 $\le 2$ 比特） | 把任何自回归 LLM 变成通用压缩器 |
| **MDL 原则** | $\min_{\mathcal{M}}[L(\mathcal{M}) + L(\mathcal{D} \mid \mathcal{M})]$ | 每参数约 $\frac{1}{2}\log_2 n$ 比特（BIC） | 直接以比特惩罚上下文/参数过拟合 |
| **熵率** | $H_{\textrm{rate}} = \lim_{n\to\infty} H(X_n \mid X_{<n})$ | 平稳序列的不可约下限 | 语言的基本压缩极限（约 1 bpc） |
| **困惑度与 BPC** | $\textrm{PPL} = e^{\textrm{CE}} = 2^{\textrm{CE}_2}$，$\textrm{bpc} = \frac{n_{\textrm{tok}}}{n_{\textrm{char}}}\log_2 \textrm{PPL}$ | $\mathbb{E}[\textrm{PPL}] \ge 2^{H_{\textrm{rate}}}$ | 评估 LLM；$\textrm{bpc}$ 跨分词器归一化 |
:::
