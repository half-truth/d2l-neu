# From Fully Connected Layers to Convolutions
:label:`sec_why-conv`

:numref:`chap_perceptrons` 中的多层感知机把每张图像展平成无序的数字向量：这对表格数据是合适的，但对图像却是浪费，因为展平丢弃了"哪些像素相邻"的信息。在一张一百万像素（$1000 \times 1000$）的灰度照片上，即使一个不起眼的 1,000 单元隐藏层也需要 $10^6 \times 10^3 = 10^9$ 个权重（fp32 下 4 GB），而一幅全分辨率的 $1000 \times 1000$ 隐藏映射则需求 $10^{12}$ 个权重。然而，自然图像与任意的百万维向量毫无相似之处：相邻像素高度相关（*局部性*），而且胡须这类视觉特征无论出现在画面何处，含义都相同（*平移等变性*）。

如果我们把这两条几何原则直接施加在把二维像素网格映射到二维隐藏网格的稠密层上，会发生什么？仅平移等变性就能把 $10^{12}$ 个权重削减到约 $4 \times 10^6$，再把每个隐藏单元限制在小的局部邻域内，权重进一步降到几百个。同时经受住这两条约束的，正是一个*卷积层*。

## Equivariance and Invariance

儿童游戏"找哇蜘"（:numref:`img_waldo`）恰好刻画了视觉感知的挑战。每个热闹的场景都充满干扰，哇蜘藏在某个出乎意料的地方，然而*哇蜘长什么样*并不取决于*他站在哪里*。因此我们可以让一个哇蜘检测器在整幅图像上滑动，在每一个位置用完全相同的规则给每个小窗口打分。现代目标检测
:cite:`Girshick.Donahue.Darrell.ea.2014` 与语义分割
:cite:`Long.Shelhamer.Darrell.2015` 流水线正是直接建立在这一思想之上。

![你能找到哇蜘吗（图片由 William Murphy (Infomatique) 提供）？](../img/waldo-football.jpg)
:width:`400px`
:label:`img_waldo`

这一直觉为视觉网络的早期层指出两条指导原则：

1. 它们对同一局部小块的响应应与该小块出现的位置无关，即平移输入会等量地平移输出。
1. 它们只应关注小的局部邻域，而不必理会图像的遥远部分——即*局部性*原则。

后续各层随后把这些局部响应组合成越来越大、越来越抽象的模式，最终形成对整幅图像的预测。

为了把第一条原则形式化，设 $T_v$ 表示把图像平移偏移量 $v = (v_1, v_2)$ 的平移算子，它把像素 $(i, j)$ 移到 $(i + v_1, j + v_2)$，即 $[T_v \mathbf{X}]_{i,j} = [\mathbf{X}]_{i-v_1, j-v_2}$。若图像到图像的映射 $f$ 在平移输入时以完全相同的向量平移输出，则称其*平移等变*；而图像到标签的映射若在平移输入时输出完全不变，则称其*平移不变*：

$$
\begin{aligned} f(T_v \mathbf{X}) &= T_v f(\mathbf{X}) && \textrm{(等变性)},\\ f(T_v \mathbf{X}) &= f(\mathbf{X}) && \textrm{(不变性)}.\end{aligned}
$$
:eqlabel:`eq_equivariance_invariance`

:numref:`fig_why_conv_equivariance` 用交换图展示平移等变性。这里 $f$ 把一个小模板与图像的每个窗口比对——这正是我们即将推导的运算。先平移再比对，与先比对再平移，产生完全相同的映射。

![平移等变性。输入包含一个 $2\times 2$ 的全 1 小块，$f` 把每个 `$2\times 2$ 窗口与该块比对，因此窗口完整覆盖小块处响应为 4。先把输入平移 $v = (3, 2)$ 再应用 $f$（下行），与应用 $f$ 再平移响应（右列）给出相同的映射。](../img/why-conv-equivariance.svg)
:label:`fig_why_conv_equivariance`

注意这种清晰的分工：*等变性*保留模式*出现的位置*，而*不变性*丢弃位置。哇蜘检测器应当是等变的，使其得分图在场景中追踪哇蜘；而回答"这张图里有没有哇蜘"的是非问题应当是不变的，这可以在最后通过对等变映射做空间聚合（例如取最大值）来实现。


## Constraints on the Fully Connected Layer

在一维情形下两条约束变得一目了然，因为整个权重矩阵都画得出来。考虑一个八样本信号 $x_0, \ldots, x_7$，由全连接层映射到八个隐藏单元，
$h_i = u_i + \sum_k W_{i,k} x_k$。其 $8 \times 8$ 权重矩阵有 64 个独立条目，如 :numref:`fig_why_conv_weight_sharing` 的面板 (a) 所示。

![把 8 个样本（列）的一维信号映射到 8 个隐藏单元（行）的线性层的权重。颜色相同即权重相等；白色为零。(a) 全连接：每个权重自由。(b) 平移等变：权重只依赖于输入与输出之间的偏移，矩阵沿每条对角线为常数。(c) 等变且局部：只有偏移 $-1$、$0$、$1$ 具有非零权重。](../img/why-conv-weight-sharing.svg)
:label:`fig_why_conv_weight_sharing`

平移等变性对 $\mathbf{W}$ 施加了什么？暂且忽略偏置（下面的证明表明所有偏置必须相同），在第 $k$ 个样本处送入单个 1 的单位脉冲：该层输出 $\mathbf{W}$ 的第 $k$ 列。把脉冲移到 $k + 1$，该层输出第 $k + 1$ 列。等变性坚持第 $k + 1$ 列必须等于第 $k$ 列向下平移一行，即 $W_{i+1, k+1} = W_{i, k}$。因此，$\mathbf{W}$ 沿每条对角线必须为常数（一个 *Toeplitz* 矩阵），如面板 (b)。每条对角线对应单个相对偏移 $a = k - i$，把 64 个自由权重压缩到只剩 15 个（偏移 $-7$ 到 $7$）。

局部性几乎把这剩下的 15 个权重全部裁掉。把每个隐藏单元限制为只看距离 1 以内的邻居，会把 $\{-1, 0, 1\}$ 之外的所有偏移置零，只留 3 个共享权重在面板 (c) 的每一行重复。此时该层让一个只有 3 个权重的小模板扫过整个信号。这就是整个推导的缩影；推广到二维图像只是多加一个空间下标。

对图像而言，输入 $\mathbf{X}$ 与隐藏表示 $\mathbf{H}$ 都是二维网格，输入像素 $[\mathbf{X}]_{k,l}$ 位于 $(k, l)$，隐藏单元 $[\mathbf{H}]_{i,j}$ 位于 $(i, j)$。把每个隐藏单元与每个像素相连，权重变成四阶张量 $\mathsf{W}$，并伴随偏置矩阵 $\mathbf{U}$：

$$[\mathbf{H}]_{i, j} = [\mathbf{U}]_{i, j} + \sum_k \sum_l [\mathsf{W}]_{i, j, k, l}  [\mathbf{X}]_{k, l}.$$

由于两条约束都取决于像素*相对*于隐藏单元 $(i, j)$ 的位置，我们用偏移 $a = k - i$ 与 $b = l - j$ 重新标记，定义 $[\mathsf{V}]_{i, j, a, b} = [\mathsf{W}]_{i, j, i+a, j+b}$：

$$[\mathbf{H}]_{i, j} = [\mathbf{U}]_{i, j} + \sum_a \sum_b [\mathsf{V}]_{i, j, a, b}  [\mathbf{X}]_{i+a, j+b}.$$
:eqlabel:`eq_mlp_fourth_order`

这里 $a$ 与 $b$ 取遍正负偏移。这次重新标记纯属记法上的：我们只是沿着对角线读取 $\mathsf{W}$，还没有削减参数。在 $1000 \times 1000$ 图像映射到 $1000 \times 1000$ 隐藏网格时，这一层仍然需要 $10^6 \times 10^6 = 10^{12}$ 个权重。

### Translation Equivariance

Just as in one dimension, a layer of the form :eqref:`eq_mlp_fourth_order` is
translation equivariant if and only if its weights and bias are independent of
location $(i, j)$. Checking that shared weights yield equivariance takes one
line; the converse is what makes convolution unavoidable, since equivariance leaves no
other linear option.

To handle boundaries cleanly (where a shift pushes pixels off the edge of a
finite frame), we embed the image on an infinite grid padded with zeros outside
its support so no information ever leaves the grid. On finite images,
equivariance holds strictly away from borders, a detail we address in
:numref:`sec_padding`.

**Proposition.** Let the input (with finitely many nonzero pixels) and the
hidden representation live on the infinite grid. The layer
:eqref:`eq_mlp_fourth_order` is translation equivariant for every shift $v$ if
and only if there exist a scalar $u$ and a matrix $\mathbf{K}$ such that
$[\mathbf{U}]_{i,j} = u$ and $[\mathsf{V}]_{i,j,a,b} = [\mathbf{K}]_{a,b}$ for
all $i, j, a, b$.

**Proof.** If neither weights nor bias depend on $(i, j)$, then shifting the
input by $v$ directly shifts the output by $v$:

$$
\begin{aligned}
[f(T_v \mathbf{X})]_{i,j} &= u + \sum_a \sum_b [\mathbf{K}]_{a,b} [\mathbf{X}]_{i - v_1 + a, j - v_2 + b} \\
&= [f(\mathbf{X})]_{i - v_1, j - v_2} = [T_v f(\mathbf{X})]_{i,j}.
\end{aligned}
$$

Conversely, assume the layer is equivariant. The all-zero image is invariant
under every shift and maps to $\mathbf{U}$, forcing $\mathbf{U} = T_v \mathbf{U}$
for all $v$, so the bias must be a constant $u$. Subtracting $u$ from both sides
shows that the linear part alone is also equivariant. Feed in an image with a
single 1 at $(k, l)$ and zeros elsewhere: its response at $(i, j)$ is
$[\mathsf{W}]_{i,j,k,l}$. Shifting that impulse by $v$ moves it to
$(k + v_1, l + v_2)$, and equivariance requires
$[\mathsf{W}]_{i, j, k+v_1, l+v_2} = [\mathsf{W}]_{i-v_1, j-v_2, k, l}$.
Setting $(k, l) = (a, b)$ and $v = (i, j)$ yields
$[\mathsf{V}]_{i,j,a,b} = [\mathsf{W}]_{i,j,i+a,j+b} = [\mathsf{W}]_{0,0,a,b}$,
which is independent of $(i, j)$. $\blacksquare$

In short, probing the layer with a single bright pixel forces every location to
share the exact same weights, collapsing the layer to

$$[\mathbf{H}]_{i, j} = u + \sum_a\sum_b [\mathbf{K}]_{a, b}  [\mathbf{X}]_{i+a, j+b}.$$

Every hidden unit now applies the same pattern $\mathbf{K}$ centered at its own
coordinates. On a $1000 \times 1000$ zero-padded image, only offsets
$a, b \in [-999, 999]$ ever touch a nonzero pixel, slashing $10^{12}$ weights
down to $1999^2 \approx 4 \times 10^6$.

### Locality

Four million weights for a single filter is still far too many, and most of
those weights link a hidden unit to pixels clear across the image. Enforcing
*locality* (requiring $[\mathbf{H}]_{i,j}$ to depend only on pixels within
distance $\Delta$ along each axis) sets $[\mathbf{K}]_{a, b} = 0$ whenever
$|a| > \Delta$ or $|b| > \Delta$, giving

$$[\mathbf{H}]_{i, j} = u + \sum_{a = -\Delta}^{\Delta} \sum_{b = -\Delta}^{\Delta} [\mathbf{K}]_{a, b}  [\mathbf{X}]_{i+a, j+b}.$$
:eqlabel:`eq_conv-layer`

Each hidden unit now computes a weighted sum over a
$(2\Delta+1) \times (2\Delta+1)$ local window centered at $(i, j)$, using just
$(2\Delta+1)^2$ shared weights and one bias: 9 weights for $\Delta = 1$ (a
$3 \times 3$ window), or 121 for $\Delta = 5$. Because $\Delta$ is typically
well below 10, a few dozen or hundred weights replace $4 \times 10^6$ while
preserving the full spatial resolution of the hidden map.

Equation :eqref:`eq_conv-layer` defines a *convolutional layer*, the building
block of *convolutional neural networks* (CNNs). The shared matrix $\mathbf{K}$
is called the *convolution kernel* or *filter*. Early pioneers of spatial and
temporal weight sharing included time-delay neural networks for speech
recognition :cite:`Waibel.Hanazawa.Hinton.ea.1989` and the shift-invariant
networks of :citet:`Zhang.ea.1988`.

Crucially, the parameter count shrank from $10^{12}$ to $(2\Delta + 1)^2$ by
restricting the hypothesis class to local, translation-equivariant mappings.
This built-in *inductive bias* (:numref:`sec_generalization_deep`) dramatically
improves sample efficiency whenever features are local and position-independent
(such as edges and textures), though a single layer cannot distinguish identical
patches by absolute position alone (e.g., an eye near the top of a passport
photo versus a nostril lower down). Stacking multiple layers with nonlinearities
allows deeper units to integrate context across progressively wider regions.

## Convolution and Cross-Correlation

Strictly speaking, the name "convolution" in deep learning is a slight misnomer.
In mathematics, the discrete *convolution* of two 1D functions is
$(f * g)(i) = \sum_a f(a) g(i-a)$ (with an integral on $\mathbb{R}^d$),
measuring the overlap between $f$ and a *flipped*, shifted copy of $g$. In two
dimensions,

$$(f * g)(i, j) = \sum_a\sum_b f(a, b) g(i-a, j-b).$$
:eqlabel:`eq_2d-conv-discrete`

Compare this with :eqref:`eq_conv-layer`, which indexes $\mathbf{X}$ at
$(i + a, j + b)$ rather than $(i - a, j - b)$. Substituting $-a$ for $a$ and
$-b$ for $b$ reveals that :eqref:`eq_conv-layer` is the mathematical
convolution of $\mathbf{X}$ with the flipped kernel
$[\mathbf{K}']_{a,b} = [\mathbf{K}]_{-a,-b}$:

$$\sum_{a}\sum_{b} [\mathbf{K}]_{a, b}  [\mathbf{X}]_{i+a, j+b} = \sum_{a}\sum_{b} [\mathbf{K}']_{a, b}  [\mathbf{X}]_{i-a, j-b} = (\mathbf{K}' * \mathbf{X})(i, j).$$

Flipping reverses the kernel along both axes, so that its top-left weight
becomes the bottom-right one (:numref:`fig_conv_flipped_kernel`).

![一个 $3 \times 3$ 卷积核 $\mathbf{K}$ 及其翻转副本 $\mathbf{K}'$，行和列由偏移 $a$ 与 $b$ 标记。翻转把两个轴都反过来：两个带阴影的权重从偏移 $(-1, -1)$ 与 $(-1, 0)$ 移到 $(1, 1)$ 与 $(1, 0)$。与 $\mathbf{K}$ 的互相关就是与 $\mathbf{K}'$ 的卷积。](../img/conv-flipped-kernel.svg)
:label:`fig_conv_flipped_kernel`

The unflipped operation is properly called *cross-correlation*. Because CNN
kernels are learned from data, the distinction has no effect on expressive
power: a layer that cross-correlates with $\mathbf{K}$ learns the exact same
family of functions as one that convolves with $\mathbf{K}'$. Deep learning
frameworks compute cross-correlation and call it convolution, and we follow
that standard convention throughout this book.


## Channels
:label:`subsec_why-conv-channels`

到目前为止，我们把输入和隐藏映射都当作单一灰度网格。真实的彩色照片每个像素有三个强度值（红、绿、蓝），因此图像是形状为
$3 \times \textrm{height} \times \textrm{width}$ 的三阶张量 $\mathsf{X}$，条目为
$[\mathsf{X}]_{c,i,j}$。领先的*通道*轴为每个空间像素附着一个特征向量，而卷积核既对局部空间窗口求和，也对所有输入通道求和。

同样重要的是，单个卷积核只产生单个响应图（类似 :numref:`fig_waldo_mask` 中的哇蜘得分图），只能捕捉一种视觉模式。丰富的视觉表征需要并行检测多种模式（定向边缘、角点、颜色对比、纹理），因此隐藏表示 $\mathsf{H}$ 也变成沿*输出通道*轴堆叠的三阶张量。每个输出通道 $o$ 有自己的可学习卷积核切片和偏置 $u_o$，使 $\mathsf{K}$ 成为四阶张量：

$$[\mathsf{H}]_{o,i,j} = u_o + \sum_c \sum_{a = -\Delta}^{\Delta} \sum_{b = -\Delta}^{\Delta} [\mathsf{K}]_{o, c, a, b} [\mathsf{X}]_{c, i+a, j+b}.$$
:eqlabel:`eq_conv-layer-channels`

这里 $c$ 索引输入通道，$o$ 索引输出通道；本章通篇保持"输出在前、输入在后"的通道顺序。由于每个输出通道映射某个学到的特征在网格各处的出现位置，隐藏通道也被称为*特征图*，整组通道馈入下一层。在 $c_\textrm{i}$ 个输入通道与 $c_\textrm{o}$ 个输出通道下，该层需要 $(2\Delta+1)^2 c_\textrm{i} c_\textrm{o}$ 个权重与 $c_\textrm{o}$ 个偏置。因此，一个把 RGB 图像映射到 64 个特征图的 $3 \times 3$ 层只有 $9 \cdot 3 \cdot 64 + 64 = 1{,}792$
个参数，与图像分辨率完全无关。

![一个哇蜘检测器：匹配哇蜘的卷积核的响应在他的位置达到峰值（图片由 William Murphy (Infomatique) 提供）。](../img/waldo-mask.jpg)
:width:`400px`
:label:`fig_waldo_mask`

这一推导没有任何内容绑定在二维上：完全相同的逻辑给出在音频样本或文本词元上滑动的一维卷积，以及在视频帧或体积医学扫描上滑动的三维卷积。

:eqref:`eq_conv-layer-channels` 是本章余下内容的基础。因为它是在理想化的无限网格上推导的，还剩三个实际问题：处理有限的图像边界、扩展更深层单元能看到的范围，以及把空间特征图聚合为单幅图像层面的决策（比如哇蜘是否出现在场景的*任何地方*）。不过首先，我们在代码中让 :eqref:`eq_conv-layer` 落地。

## Summary

把图像展平成无结构的向量会使稠密层大到不可行（把一百万像素的图像映射到等大的隐藏网格需要 $10^{12}$ 个权重）。关于图像的两条自然假设把这个数字压缩到几百个：*平移等变性*迫使每个空间位置共享一个卷积核（已在无限网格上证明），*局部性*则把该核限制在很小的窗口内。由此得到的层计算互相关（在深度学习中普遍被称为卷积），而堆叠多个输入与输出通道让单层同时检测多种视觉模式，同时保持参数量与图像尺寸无关。这些收益直接来自归纳偏置：卷积层以放弃任意的、依赖位置的映射为代价，换取在空间结构化数据上的强泛化。

## Exercises

1. **Weight sharing on a ring.** 把 :numref:`fig_why_conv_weight_sharing` 的论证重做一遍，这次针对周期网格上的四样本信号——最后一个样本之后又回到第一个样本，因此平移不丢失任何东西。
    1. 依次给该层送入单个 1（每个样本一次），写出一个平移等变层的 $4 \times 4$ 权重矩阵。它有多少个自由权重？与四周补零的四个样本的 $2 \cdot 4 - 1 = 7$ 个偏移比较。
    1. 施加偏移为 $-1$、$0$、$1$ 的局部性。矩阵的哪些条目非零？其中哪些在图的面板 (c) 中没有对应物？
2. **Commutativity of convolution.**
    1. 证明 :eqref:`eq_2d-conv-discrete` 的卷积满足交换律，即 $f * g = g * f$。
    1. 定义互相关 $(f \star g)(i, j) = \sum_a \sum_b f(i+a, j+b)\, g(a, b)$，即 :eqref:`eq_conv-layer` 以 $f$ 为输入、$g$ 为卷积核的运算。用 $f \star g$ 的值表示 $(g \star f)(i, j)$，并据此判断互相关是否可交换。
3. **Convolutions for audio.** 音频数据常被表示为一维的样本序列。
    1. 推导 :eqref:`eq_conv-layer` 的一维类比。
    1. 分别举出一个适合"在时间上局部且平移等变"的层的音频任务，和一个不适合的任务，并说明理由。
    1. 频谱图把一段录音表示为轴为时间与频率的二维数组，其中频率以赫兹线性刻度。对每个轴，说明平移等变性是否为合理的假设，并从"沿该轴平移会对声音产生什么"出发论证。然后对对数刻度的频率轴回答同一问题。
4. **Equivariance versus invariance.** 一个卷积分类器用堆叠的 :eqref:`eq_conv-layer-channels` 层与夹在其间的非线性计算特征图 $h(\mathsf{X})$，再由头部 $g$ 给出预测 $g(h(\mathsf{X}))$。
    1. 假设网格是周期性的（环绕，使最后一列之后又是第一列）；在此网格上，由命题的论证可知 $h$ 平移等变。设 $g` 对 `$h(\mathsf{X})$ 的每个通道在所有位置上取平均。用 :eqref:`eq_equivariance_invariance` 证明该预测平移不变。
    1. 一幅图像在 $3 \times 3$ 网格的九个格子之一中显示一个数字，任务是说出该格子。解释为什么第一问的分类器无法解决这个任务。描述一个能从同样的特征图 $h(\mathsf{X})$ 解决它的头部 $g$。
5. **Rotation equivariance.** ● 本节的命题从平移等变性导出了权重共享。对旋转提出同样的问题。在命题的无限网格上，设 $R` 把图像绕原点旋转 `$90^\circ$，
   $[R\mathbf{X}]_{i,j} = [\mathbf{X}]_{-j,i}$。
    1. 证明卷积层 :eqref:`eq_conv-layer` 对每幅图像 $\mathbf{X}$ 满足
       $f(R\mathbf{X}) = R f(\mathbf{X})$，当且仅当对所有偏移 $(a, b)$ 有
       $[\mathbf{K}]_{a,b} = [\mathbf{K}]_{-b,a}$。
    1. 取 $\Delta = 1$，这样的卷积核有多少个自由权重？证明当图像绕被评估的像素旋转 $90^\circ$ 时，其响应不变，因此它无法区分竖直边缘与水平边缘。
    1. 不约束单个卷积核，而是用四个输出通道，其卷积核是同一个无约束核 $\mathbf{K}$ 分别旋转 $0^\circ$、$90^\circ$、$180^\circ$、$270^\circ$ 的副本。证明旋转输入会旋转每个输出映射并循环置换这四个通道。与第一问中受约束的核相比，这个层保留了什么？

[Discussions](https://d2l.discourse.group/t/64)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §6.1]{.kicker}

From Fully Connected Layers to Convolutions<br>**translation equivariance · locality · weight sharing · cross-correlation · channels**
:::
:::

::: {.slide title="Why Dense Layers Fail on High-Resolution Images"}
[The Scaling Bottleneck]{.kicker}

::: {.cols .vc}
::: {.col}
- **All-to-all quadratic explosion:** Mapping a $1000 \times 1000$ image to an equal-sized hidden grid needs $10^{12}$ weights (**4 TB** grayscale, **36 TB** RGB).
- **Even narrow projections fail:** Projecting a 1MP RGB frame to just 300 hidden units demands $9 \times 10^8$ weights (**3.6 GB**).
- **Root cause:** Dense layers assign separate weights to every input–output coordinate pair and ignore 2D spatial proximity.
:::

::: {.col .fig .big}
@fig:ch06-cnn-dense-param-explosion
:::
:::
:::

::: {.slide title="Visual Perception Relies on Two Spatial Symmetries"}
[The "Where's Waldo" Intuition]{.kicker}

Finding a target pattern in a cluttered visual scene illustrates the two geometric principles that govern early vision layers:

::: {.cols .vc}
::: {.col}
- **Position-independent appearance:** What Waldo looks like does not depend on where he stands, so a single local template can sweep across every patch of the scene.
- **Translation equivariance:** Shifting the input image shifts the detector's response map by the exact same offset.
- **Locality:** Early feature detectors need only inspect a small neighborhood around each pixel, leaving deeper layers to aggregate global context.
:::

::: {.col .fig}
![](../img/waldo-football.jpg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="Translation Equivariance vs. Translation Invariance"}
[Formalizing Spatial Symmetries]{.kicker}

::: {.cols .vc}
::: {.col}
- **Shift operator $T_v$:** Translates an image by $v = (v_1, v_2)$ so $[T_v \mathbf{X}]_{i,j} = [\mathbf{X}]_{i-v_1, j-v_2}$.
- **Equivariance ($f(T_v \mathbf{X}) = T_v f(\mathbf{X})$):** Feature maps shift with the input, preserving *where* patterns occur for localization.
- **Invariance ($f(T_v \mathbf{X}) = f(\mathbf{X})$):** Whole-image classifiers pool equivariant maps across space so the final label is shift-independent.
:::

::: {.col .fig .big}
@fig:ch06-cnn-equivariance-vs-invariance
:::
:::
:::

::: {.slide title="Equivariance as a Commuting Diagram"}
[Shift Then Filter Equals Filter Then Shift]{.kicker}

When $f$ scores every $2 \times 2$ window against a $2 \times 2$ patch of ones, both paths around the diagram produce the identical output grid:

::: {.cols .vc}
::: {.col .fig}
![](../img/why-conv-equivariance.svg){.nostretch width=100%}
:::

::: {.col}
::: {.d2l-note .rule}
**Commutation invariant:** Shifting the input by $v = (3, 2)$ and then applying the filter $f$ (bottom path) yields the exact same response map as applying $f$ first and shifting the output by $v$ (right path).
:::
:::
:::
:::

::: {.slide title="1D Intuition: From 64 Weights to 15, Then to 3"}
[Toeplitz Structure & Locality in 1D]{.kicker}

On an 8-sample 1D signal mapped to 8 hidden units ($h_i = u_i + \sum_k W_{i,k} x_k$), each geometric constraint prunes the $8 \times 8$ weight matrix $\mathbf{W}$:

![](../img/why-conv-weight-sharing.svg){.nostretch width=46% fig-align="center"}

- **(a) Fully connected (64 weights):** Every entry $W_{i,k}$ is independent.
- **(b) Equivariant / Toeplitz (15 weights):** Shifting a unit impulse at $k$ to $k+1$ shifts the output down one row ($W_{i+1,k+1} = W_{i,k}$), making $\mathbf{W}$ constant along each diagonal $a = k - i \in \{-7,\dots,7\}$.
- **(c) Equivariant + Local (3 weights):** Restricting each unit to neighbors within distance $\Delta = 1$ zeroes out all diagonals with $|a| > 1$, leaving one 3-tap kernel swept across every row.
:::

::: {.slide title="Re-Indexing a 2D Dense Layer by Relative Offsets"}
[From 4D Weight Tensors to Spatial Offsets]{.kicker}

::: {.cols .vc}
::: {.col}
$$[\mathbf{H}]_{i, j} = [\mathbf{U}]_{i, j} + \sum_a \sum_b [\mathsf{V}]_{i, j, a, b} [\mathbf{X}]_{i+a, j+b}$$

- **变量替换：** 代入相对偏移 $(a, b) = (k - i, l - j)$ 并定义 $[\mathsf{V}]_{i, j, a, b} = [\mathsf{W}]_{i, j, i+a, j+b}$。
- **尚未削减：** 重新标记只是沿空间对角线读取 $\mathsf{W}$（在去掉对 $(i,j)$ 的依赖之前，仍有 $10^{12}$ 个自由权重）。
:::

::: {.col .fig}
@fig:ch06-cnn-offset-reindexing
:::
:::
:::

::: {.slide title="Proposition: Shared Weights Yield Equivariance"}
[无限网格上的充分性证明]{.kicker}

::: {.cols .vc}
::: {.col}
$$[f(T_v \mathbf{X})]_{i,j} = u + \sum_{a,b} [\mathbf{K}]_{a,b} [\mathbf{X}]_{i - v_1 + a, j - v_2 + b} = [T_v f(\mathbf{X})]_{i,j}$$

- **无限零填充网格：** 确保平移永远不会在有限边界处截掉非零像素。
- **充分性：** 绑定 $[\mathbf{U}]_{i,j} = u$ 与 $[\mathsf{V}]_{i,j,a,b} = [\mathbf{K}]_{a,b}$ 使 $f` 与每个平移 `$T_v$ 交换。
:::

::: {.col .fig}
@fig:ch06-cnn-infinite-grid-shift
:::
:::
:::

::: {.slide title="Converse Proof: Equivariance Forces Weight Sharing"}
[经由单位脉冲探测的必要性证明]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 常数偏置：** $T_v \mathbf{0} = \mathbf{0} \implies \mathbf{U} = T_v \mathbf{U}$，故 $[\mathbf{U}]_{i,j} = u$。
- **2. 脉冲探测：** 在 $(k,l)$ 处送入单个 $1$ 并平移 $v = (i,j)$，迫使 $[\mathsf{V}]_{i,j,a,b} = [\mathsf{W}]_{0,0,a,b} \equiv [\mathbf{K}]_{a,b}$。
- **等变性定理：** 线性层与平移交换 $\iff$ 它共享一个卷积核 $\mathbf{K}$ 与标量偏置 $u$（$10^{12} \to 4 \times 10^6$ 个权重）。
:::

::: {.col .fig .big}
@fig:ch06-cnn-impulse-probing
:::
:::
:::

::: {.slide title="Enforcing Locality Yields the Convolutional Layer"}
[把远处偏移裁剪成 $(2\Delta+1) \times (2\Delta+1)$ 窗口]{.kicker}

::: {.cols .vc}
::: {.col}
$$[\mathbf{H}]_{i, j} = u + \sum_{a = -\Delta}^{\Delta} \sum_{b = -\Delta}^{\Delta} [\mathbf{K}]_{a, b} [\mathbf{X}]_{i+a, j+b}$$

- **局部窗口 $|a|, |b| \le \Delta$：** 把远处的偏移置零，使每个单元只检查 $(2\Delta+1) \times (2\Delta+1)$ 的邻域。
- **11 个数量级的坍缩：** 对 $\Delta = 1$（$3 \times 3$ 核），$10^{12}$ 个权重（**4 TB**）缩到只有 **9 个共享权重**（**36 B**）。
:::

::: {.col .fig}
@fig:ch06-cnn-locality-window
:::
:::
:::

::: {.slide title="Inductive Bias: Sample Efficiency vs. Expressivity"}
[我们得到了什么、又放弃了什么]{.kicker}

::: {.cols .vc}
::: {.col}
- **样本效率：** 在全部 $H \times W$ 个位置上汇聚证据，防止在局部、平移等变的视觉结构上过拟合。
- **单层盲区：** 绑定的权重无法凭绝对位置区分相同的局部小块（例如眼睛与鼻孔）。
- **深度恢复：** 堆叠带非线性的层以扩大感受野，捕捉整个物体的布局。
:::

::: {.col .fig .big}
@fig:ch06-cnn-inductive-bias
:::
:::
:::

::: {.slide title="Mathematical Convolution vs. Cross-Correlation"}
[为什么深度学习库省去了卷积核翻转]{.kicker}

::: {.cols .vc}
::: {.col}
$$\sum_{a,b} [\mathbf{K}]_{a, b} [\mathbf{X}]_{i+a, j+b} = (\mathbf{K}' * \mathbf{X})(i, j)$$

- **符号约定：** 数学卷积用 $(i-a, j-b)$；互相关用 $(i+a, j+b)$。
- **相同的假设类：** 由于 $[\mathbf{K}']_{a,b} = [\mathbf{K}]_{-a,-b}$ 只是学到的权重的 180° 翻转，框架实现互相关并称之为卷积层。
:::

::: {.col .fig}
@fig:ch06-cnn-conv-vs-xcorr
:::
:::
:::

::: {.slide title="From Grayscale Grids to 3D Channel Tensors"}
[多通道输入与特征图]{.kicker}

真实图像每个像素携带多个值（如红、绿、蓝），而隐藏层必须并行检测几十种不同的视觉模式：

::: {.cols .vc}
::: {.col}
- **输入张量 $\mathsf{X} \in \mathbb{R}^{c_\textrm{i} \times H \times W}$：** 为每个空间像素 $(i, j)$ 附着一个 $c_\textrm{i}$ 维向量（RGB 时 $c_\textrm{i} = 3$）。
- **单通道的局限：** 一个卷积核只产生一张得分图（如右图单一的哇蜘激活图）。
- **输出张量 $\mathsf{H} \in \mathbb{R}^{c_\textrm{o} \times H \times W}$：** 堆叠 $c_\textrm{o}$ 张并行的**特征图**，每张检测一个不同的已学模式（定向边缘、颜色对比、纹理）。
:::

::: {.col .fig}
![](../img/waldo-mask.jpg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="The 4D Convolutional Kernel and Parameter Count"}
[All-to-All Channel Wiring with Spatial Weight Sharing]{.kicker}

::: {.cols .vc}
::: {.col}
$$[\mathsf{H}]_{o, i, j} = u_o + \sum_{c=1}^{c_\textrm{i}} \sum_{a = -\Delta}^{\Delta} \sum_{b = -\Delta}^{\Delta} [\mathsf{K}]_{o, c, a, b} [\mathsf{X}]_{c, i+a, j+b}$$

- **4D kernel $\mathsf{K} \in \mathbb{R}^{c_\textrm{o} \times c_\textrm{i} \times k_\textrm{h} \times k_\textrm{w}}$:** Total parameters $= c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w} + c_\textrm{o}$.
- **Resolution independence:** A $3 \times 3$ RGB-to-64 layer uses $1{,}792$ parameters on both $28 \times 28$ and $4000 \times 4000$ images.
:::

::: {.col .fig}
@fig:ch06-cnn-4d-kernel-tensor
:::
:::
:::

::: {.slide title="Convolutions Beyond 2D Images: 1D, 2D, and 3D"}
[跨模态的同一对称性原理]{.kicker}

::: {.cols .vc}
::: {.col}
- **1D、2D 与 3D 网格：** 等变性 + 局部性给出时间上的 1D 卷积 $(c_\textrm{i}, T)$、图像上的 2D 卷积 $(c_\textrm{i}, H, W)$、视频/体积上的 3D 卷积 $(c_\textrm{i}, D, H, W)$。
- **等变性何时失效：** 在线性赫兹的频谱图中，平移频率会改变谐波比例——需要先换成对数频率（mel）轴，才能应用 2D 卷积。
:::

::: {.col .fig .big}
@fig:ch06-cnn-1d-2d-3d-modalities
:::
:::
:::

::: {.slide title="Concept Check: Deriving and Counting Convolutions"}
[概念检测]{.kicker}

从第一性原理推演以下三个问题：

1. **28×28 权重坍缩：** 把 $28 \times 28$ 的单通道图像映射到 $28 \times 28$ 网格时，稠密层有多少个权重？在平移等变性下（帧外零填充）剩多少？再用 $5 \times 5$ 局部窗口（$\Delta = 2$）后剩多少？
2. **分辨率 vs. 参数：** 一个 $3 \times 3$ 层把 $c_\textrm{i}=3$ 映射到 $c_\textrm{o}=64$ 个通道。它在 $224 \times 224$ 图像与 $1024 \times 1024$ 图像上分别有多少参数？与我们 Fashion-MNIST MLP（$784 \to 256$）的 $200{,}704` 个第一层权重比较。
3. **周期边界环：** 在 4 个样本的一维周期环上（索引 4 回绕到 0），在施加局部性之前，一个等变的 $4 \times 4$ 矩阵有多少个自由权重？

::: {.d2l-note .fragment .fade-up}
**答案：**
(1) 稠密层：$784^2 = 614{,}656`；等变（偏移 `$-27 \dots 27$）：$55^2 = 3{,}025`；局部 `$5 \times 5$：$25$ 个权重（外加 $1$ 个偏置）。
(2) 两种分辨率都用 $64 \times 3 \times 9 + 64 = 1{,}792` 个参数（不到 MLP 第一层的 `$0.9\%$）。
(3) 恰好 $4$ 个自由权重（一个循环矩阵，每行循环移位 1 位；而零填充直线上为 $2(4)-1 = 7$）。
:::
:::

::: {.slide title="Summary & Key Takeaways"}
[小节综合]{.kicker}

| 原理 / 机制 | 数学形式 | 参数量（$c_\textrm{i} \to c_\textrm{o}$，网格 $H \times W$） | 深度学习角色 |
|---|---|---|---|
| **二维网格上的稠密层** | $[\mathbf{H}]_{i,j} = [\mathbf{U}]_{i,j} + \sum_{a,b} [\mathsf{V}]_{i,j,a,b}[\mathbf{X}]_{i+a,j+b}$ | $c_\textrm{o} c_\textrm{i} H^2 W^2 + c_\textrm{o} HW$ | 任意空间连线；高分辨率下不可行 |
| **平移等变性** | $f(T_v \mathbf{X}) = T_v f(\mathbf{X}) \iff [\mathsf{V}]_{i,j,a,b} = [\mathbf{K}]_{a,b}$ | $c_\textrm{o} c_\textrm{i} (2H-1)(2W-1) + c_\textrm{o}$ | 在空间上绑定权重，使特征图随输入移动 |
| **局部性（$\|a\|, \|b\| \le \Delta$）** | 在 $(2\Delta+1) \times (2\Delta+1)$ 之外 $[\mathbf{K}]_{a,b} = 0$ | $c_\textrm{o} c_\textrm{i} (2\Delta+1)^2 + c_\textrm{o}$ | 把每个单元限制在局部邻域；与 $H, W$ 无关 |
| **互相关 vs. 卷积** | $(\mathbf{X} \star \mathbf{K})_{i,j} = (\mathbf{K}' * \mathbf{X})_{i,j}$ | 相同 | 所有框架实现的都是未翻转的索引 $(i+a, j+b)$ |

::: {.d2l-note}
**下一节（§{sec_conv_layer}）：** 我们将在代码中实现 2D 互相关，手工构造并用梯度下降*学习*一个边缘检测核，把卷积改写为矩阵乘法（*im2col*），并分析多层感受野。
:::
:::
