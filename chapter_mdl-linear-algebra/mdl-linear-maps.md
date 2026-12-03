# 矩阵作为线性映射
:label:`sec_mdl-linear-maps`

在 :numref:`sec_mdl-geometry-linear-algebraic-ops` 中，我们逐行解读矩阵--向量
乘积 $\mathbf{A}\mathbf{x}$：第 $i$ 个分量是第 $i$ 行与 $\mathbf{x}$ 的点积，
即一次超平面检验。这种行视图告诉我们矩阵对一个输入向量计算了什么，却掩盖了
矩阵对整个输入空间同时做的事情。尤其是，它无法告诉我们这个映射究竟保留了
信息还是丢弃了信息，以及它的作用是否可能被撤销。

只要某一层神经网络的宽度小于其输入，这个问题就会出现。一个把
Fashion-MNIST 图像的 784 个像素映射到 256 个隐藏特征的全连接层，就是一个
$256 \times 784$ 矩阵。由于它的输出所含的数字比输入少，它必然使空间塌缩：
用一个我们很快会精确给出的计数来说，至少有 $784 - 256 = 528$ 个独立的输入
方向被送到零点，因此不同的图像在任何非线性单元看到它们之前就能产生相同的
特征。

即便是方阵也可能丢失信息。考虑本章一直使用的矩阵
$\mathbf{A} = \left(\begin{smallmatrix}1 & 2\\ -1 & 3\end{smallmatrix}\right)$。
它把 $(2, -1)$ 送到 $(0, -5)$，而且存在另一个矩阵能把 $(0, -5)$ 原样送回
$(2, -1)$。事实上，第二个矩阵在所有输入上都撤销了 $\mathbf{A}$ 的作用，所以
$\mathbf{A}$ 没有丢失任何东西。对比
$\mathbf{B} = \left(\begin{smallmatrix}2 & 1\\ 4 & 2\end{smallmatrix}\right)$，
它把 $(1, 1)$ 和 $(0, 3)$ 都送到 $(3, 6)$。仅凭输出 $(3, 6)$，我们无从判断
是哪个输入产生的，因此没有矩阵能逆转 $\mathbf{B}$。

线性映射能否被撤销，决定了一层网络是否丢弃信息、一个线性系统是否有唯一解，
以及概率密度在变量替换下如何重缩
（:numref:`subsec_mdl-change-of-variables`）。为了干净地回答这个问题，我们从
行的视角转向列的视角。矩阵的第 $j$ 列就是它把第 $j$ 个坐标轴送到的地方，而
仅凭这些像就足以确定整个映射。数一数有多少列线性无关，就知道有多少个输入
维度在映射下幸存；而度量变换后单位立方体的有向体积，则给出一个能检测是否
丢失了某个维度的单一数字。我们先在二维中发展这两个思想——那里每个论断都是
一幅图——然后推广到 $n$ 维。

三个结果组织起本节的内容：幸存维度与塌缩维度之间的平衡、方阵可逆的精确
条件，以及两个映射复合时体积缩放的规律。行列式的一般 $n$ 维构造
（:numref:`subsec_mdl-determinant-general`）是技术上最难的部分，初读时可以
略过。

```{.python .input #mdl-linear-maps-matrices-as-linear-maps}
#@tab mxnet
import numpy as np
```

```{.python .input #mdl-linear-maps-matrices-as-linear-maps}
#@tab pytorch
import numpy as np
```

```{.python .input #mdl-linear-maps-matrices-as-linear-maps}
#@tab tensorflow
import numpy as np
```

```{.python .input #mdl-linear-maps-matrices-as-linear-maps}
#@tab jax
import numpy as np
```

## 线性映射

### 列作为坐标轴的像
:label:`subsec_mdl-column-view`

矩阵作用于无穷多个输入向量，却被存储为一张有限的数字表。仅仅四个数字，怎么
能确定平面内每个向量的输出呢？取一个 $2 \times 2$ 矩阵 $\mathbf{A}$，其元素
为 $p, q, r, s$，把它作用于 $\mathbf{x} = (x, y)$。把乘 $x$ 的项和乘 $y$ 的
项分别归拢，得到

$$
\mathbf{A}\mathbf{x} = \begin{bmatrix}p & q \\ r & s\end{bmatrix}\begin{bmatrix}x \\ y\end{bmatrix}
 = \begin{bmatrix}px+qy\\ rx+sy\end{bmatrix}
 = x\begin{bmatrix}p \\ r\end{bmatrix} + y\begin{bmatrix}q \\s\end{bmatrix}
 = x\,\mathbf{A}\mathbf{e}_1 + y\,\mathbf{A}\mathbf{e}_2.
$$

因此 $\mathbf{A}\mathbf{x}$ 就是以 $\mathbf{x}$ 的坐标为权重、对 $\mathbf{A}$
的两列做加权和。因为 $\mathbf{A}\mathbf{e}_1 = (p, r)$ 且
$\mathbf{A}\mathbf{e}_2 = (q, s)$，两列正是标准基向量 $\mathbf{e}_1 = (1, 0)$
和 $\mathbf{e}_2 = (0, 1)$ 的像。一旦知道这两条坐标轴落在哪里，平面内其他
每个向量的像就完全确定了。

对我们的常用矩阵（$p = 1$，$q = 2$，$r = -1$，$s = 3$），两条轴被送到
$\mathbf{A}\mathbf{e}_1 = (1, -1)$ 和 $\mathbf{A}\mathbf{e}_2 = (2, 3)$。
由于输入 $\mathbf{v} = (2, -1)$ 等于 $2\mathbf{e}_1 - \mathbf{e}_2$，它的像
就是两列的同一个组合：

$$
\mathbf{A}\mathbf{v} = 2\,(1, -1) - (2, 3) = (0, -5).
$$

按行验算可以确认结果：$(1, 2)\cdot(2, -1) = 0$，
$(-1, 3)\cdot(2, -1) = -5$。两种视图算出同一个乘积，但列视图让我们一眼看清
$\mathbf{A}$ 对整个平面的作用。:numref:`fig_mdl-la-linear-map` 展示了这一
几何图像：由 $\mathbf{e}_1$ 和 $\mathbf{e}_2$ 张成的单位正方形被带到由两列
张成的平行四边形，网格点 $\mathbf{v}$ 落在变换后网格的对应点
$\mathbf{A}\mathbf{v}$ 上。

![常用矩阵 $\mathbf{A} = \left(\begin{smallmatrix}1 & 2\\ -1 & 3\end{smallmatrix}\right)$ 对平面的作用。(a) 输入网格、阴影单位正方形、基向量和输入 $\mathbf{v} = (2, -1)$。(b) 它们的像：$\mathbf{e}_1$ 送到 $(1, -1)$，$\mathbf{e}_2$ 送到 $(2, 3)$，$\mathbf{v}$ 送到 $(0, -5)$。直线仍是直线，原点保持不动，等距的点仍保持等距。阴影正方形映为阴影平行四边形，其面积引出行列式。面板 (b) 的绘制比例为 (a) 的三分之一。](../img/mdl-la-linear-map.svg)
:label:`fig_mdl-la-linear-map`

同样的列图像在任何维度都成立。$m \times n$ 矩阵把 $\mathbb{R}^n$ 中的向量
映射到 $\mathbb{R}^m$ 中的向量，并且它是*线性的*（linear）：

$$
\mathbf{A}(\alpha\mathbf{x} + \beta\mathbf{y}) = \alpha\,\mathbf{A}\mathbf{x} + \beta\,\mathbf{A}\mathbf{y}
\quad \textrm{for all } \mathbf{x}, \mathbf{y} \in \mathbb{R}^n \textrm{ and } \alpha, \beta \in \mathbb{R}.
$$

用文字说：加权和的像等于像的同一个加权和。把任何输入写成
$\mathbf{x} = \sum_j x_j \mathbf{e}_j$，就得到
$\mathbf{A}\mathbf{x} = \sum_j x_j\,\mathbf{A}\mathbf{e}_j$，其中乘
$\mathbf{e}_j$ 恰好取出第 $j$ 列。反之，任何满足这条线性规则的映射
$f : \mathbb{R}^n \to \mathbb{R}^m$ 都可以写成一个矩阵，其第 $j$ 列为
$f(\mathbf{e}_j)$，因为
$f(\mathbf{x}) = f(\sum_j x_j\mathbf{e}_j) = \sum_j x_j f(\mathbf{e}_j)$。
因此，从 $\mathbb{R}^n$ 到 $\mathbb{R}^m$ 的线性映射与 $m \times n$ 矩阵，
是描述同一对象的两种方式。

线性也正是让 :numref:`fig_mdl-la-linear-map` 中的网格保持为网格的原因。
每条直线 $\mathbf{p} + t\mathbf{u}$ 被映射为
$\mathbf{A}\mathbf{p} + t\,\mathbf{A}\mathbf{u}$，这仍是一条直线（若
$\mathbf{A}\mathbf{u} = \mathbf{0}$ 则是一个点），而且原点从不动：
$\mathbf{A}\mathbf{0} = \mathbf{0}$。

这里没有任何地方要求矩阵必须是方的。$2 \times 3$ 矩阵把 $\mathbb{R}^3$
映入它在 $\mathbb{R}^2$ 中三列的张成空间，只要至少有两列线性无关，就能填满
整个输出平面。反过来说，$3 \times 2$ 矩阵把平面映入 $\mathbb{R}^3$，其输出
构成一个过原点的平面、一条直线，或只是原点，取决于它的两列。神经网络中的
每个全连接层都是这种矩形映射，其后紧跟一个偏置平移和一个非线性单元。

为了建立直观印象，:numref:`fig_mdl-la-map-gallery` 通过对单位正方形的
作用展示了六个 $2 \times 2$ 矩阵。$90^\circ$ 逆时针旋转把 $\mathbf{e}_1$
送到 $\mathbf{e}_2$，把 $\mathbf{e}_2$ 送到 $-\mathbf{e}_1$，所以它的两列是
$(0, 1)$ 和 $(-1, 0)$。水平剪切保持 $\mathbf{e}_1$ 不动，把 $\mathbf{e}_2$
倾斜到 $(1, 1)$，并把每条水平线按其高度成比例地向侧边滑动。最后两个面板在
性质上截然不同：它们丢失一个维度，把整个正方形——连同整个平面——压扁到
一条直线上。

![$2 \times 2$ 矩阵变换单位正方形（虚线）的六种方式。在每个面板中，箭头表示两列，即 $\mathbf{e}_1$（蓝色）和 $\mathbf{e}_2$（橙色）的像，阴影区域是正方形的像。面板 (e) 和 (f) 把平面压塌到一条直线上；在 (f) 中两列都是 $(1, 1)$。](../img/mdl-la-map-gallery.svg)
:label:`fig_mdl-la-map-gallery`

这个画廊里明显缺席了一种我们熟悉的操作：平移
$\mathbf{x} \mapsto \mathbf{x} + \mathbf{c}$（$\mathbf{c} \neq \mathbf{0}$）。
因为它移动原点，所以不是线性的。神经网络中的仿射层
$\mathbf{W}\mathbf{x} + \mathbf{b}$ 因此是一个线性映射再接一个平移。

### 复合
:label:`subsec_mdl-composition`

两个背靠背放置、中间没有非线性的线性层，会塌缩成一个线性映射。哪个矩阵
表示这个合并后的映射呢？让我们用 :numref:`fig_mdl-la-map-gallery` 中两个
具体映射来检验：$90^\circ$ 旋转 $\mathbf{R}_{90}$ 和剪切 $\mathbf{T}$
（以它倾斜竖轴的方式命名），

$$
\mathbf{R}_{90} = \begin{bmatrix}0 & -1\\ 1 & 0\end{bmatrix},
\qquad
\mathbf{T} = \begin{bmatrix}1 & 1\\ 0 & 1\end{bmatrix}.
$$

这两个矩阵在整章中还会反复出现。让我们追踪标准基向量在两种先后次序下的
去向。若先剪切，$\mathbf{e}_1$ 停在 $(1, 0)$，旋转把它送到 $(0, 1)$，而 $\mathbf{e}_2$ 被剪切到 $(1, 1)$，再旋转到 $(-1, 1)$。于是“先剪切后旋转”
的两列为 $(0, 1)$ 和 $(-1, 1)$。按相反次序，旋转把 $\mathbf{e}_1$ 送到
$(0, 1)$，剪切把它移到 $(1, 1)$；旋转把 $\mathbf{e}_2$ 送到 $(-1, 0)$，
剪切让它保持不变。两个复合因此是

$$
\textrm{shear, then rotate: }\begin{bmatrix}0 & -1\\ 1 & 1\end{bmatrix},
\qquad
\textrm{rotate, then shear: }\begin{bmatrix}1 & -1\\ 1 & 0\end{bmatrix}.
$$

它们不是同一个映射，:numref:`fig_mdl-la-composition` 清楚地表明了这一点。

![复合的次序很重要。(a) 先施加剪切 $\mathbf{T}$（虚线轮廓）再施加旋转 $\mathbf{R}_{90}$，得到 $\mathbf{R}_{90}\mathbf{T}$。(b) 先施加旋转（虚线轮廓）再施加剪切，得到 $\mathbf{T}\mathbf{R}_{90}$。标签标出 $\mathbf{e}_1$（蓝色）和 $\mathbf{e}_2$（橙色）最终的像。矩阵乘积总是从右往左读。](../img/mdl-la-composition.svg)
:label:`fig_mdl-la-composition`

矩阵乘法就是计算这种复合的代数规则。对任意两个维度匹配的矩阵
$\mathbf{A}$ 和 $\mathbf{B}$，先把 $\mathbf{B}$ 作用于 $\mathbf{v}$，再把
$\mathbf{A}$ 作用于结果，考察第 $i$ 个分量：

$$
\bigl(\mathbf{A}(\mathbf{B}\mathbf{v})\bigr)_i
 = \sum_j a_{ij} (\mathbf{B}\mathbf{v})_j
 = \sum_j \sum_k a_{ij} b_{jk} v_k
 = \sum_k \Bigl(\sum_j a_{ij} b_{jk}\Bigr) v_k
 = \bigl((\mathbf{A}\mathbf{B})\mathbf{v}\bigr)_i.
$$
:eqlabel:`eq_mdl-composition`

依次施加两个映射，与施加单个矩阵 $\mathbf{A}\mathbf{B}$ 完全相同，后者的
$(i, k)$ 元素是 $\mathbf{A}$ 的第 $i$ 行与 $\mathbf{B}$ 的第 $k$ 列的点积。
注意次序：乘积 $\mathbf{A}\mathbf{B}$ 的意思是“先施加 $\mathbf{B}$，再施加
$\mathbf{A}$”，从右往左读，正如函数复合 $f(g(x))$。在
:eqref:`eq_mdl-composition` 中取 $\mathbf{v} = \mathbf{e}_j$ 还给出一条
有用的列规则：$\mathbf{A}\mathbf{B}$ 的第 $j$ 列是 $\mathbf{A}\mathbf{b}_j$，
即 $\mathbf{B}$ 的第 $j$ 列在 $\mathbf{A}$ 下的像。学习行列式时我们会依赖
这个事实。

把乘法看作复合，就解释了它看似奇怪的定义。行乘列的公式不是任意的约定，
它只是两个线性映射复合后的自然产物。它也让代数性质一目了然。矩阵乘法满足
结合律 $(\mathbf{A}\mathbf{B})\mathbf{C} = \mathbf{A}(\mathbf{B}\mathbf{C})$，
因为函数复合满足结合律：两边都是先施加 $\mathbf{C}$，再施加 $\mathbf{B}$，
最后施加 $\mathbf{A}$。而它一般不满足交换律，因为以相反次序执行两个几何
操作通常导致不同结果。在 NumPy 中，矩阵乘法使用 `@` 运算符。让我们验证
它能复现旋转与剪切的两个复合（下文记作 `R90` 和 `S`）。

```{.python .input #mdl-linear-maps-composition}
R90 = np.array([[0.0, -1.0], [1.0, 0.0]])  # rotation by 90 degrees
S = np.array([[1.0, 1.0], [0.0, 1.0]])     # shear
print(R90 @ S)
print(S @ R90)
```

当然，有些矩阵对确实交换。平面内的两个旋转可以交换次序，因为先转 $\phi$
再转 $\psi$，无论哪种次序都等于旋转 $\phi + \psi$。两个对角矩阵也可交换，
因为各自独立地缩放坐标轴。练习
:exref:`ex_mdl-linear-maps-commute-rotation` 刻画了所有与
$\mathbf{R}_{90}$ 可交换的 $2 \times 2$ 矩阵。

### 正交矩阵
:label:`subsec_mdl-orthogonal-matrices`

有些线性映射以刚体方式移动空间，不改变任何长度和角度。哪些矩阵具有这种
性质呢？考虑平面内逆时针旋转角 $\phi$ 的旋转。它把 $\mathbf{e}_1$ 送到
$(\cos\phi, \sin\phi)$，把 $\mathbf{e}_2$ 送到 $(-\sin\phi, \cos\phi)$，
因此其矩阵为

$$
\mathbf{R}_\phi = \begin{bmatrix}\cos\phi & -\sin\phi\\ \sin\phi & \cos\phi\end{bmatrix}.
$$

它的两列长度为单位长，$\sqrt{\cos^2\phi + \sin^2\phi} = 1$，点积为零，
$-\cos\phi\sin\phi + \sin\phi\cos\phi = 0$。它们是标准正交的，这个条件在
:numref:`sec_mdl-geometry-linear-algebraic-ops` 中写作
$\mathbf{R}_\phi^\top\mathbf{R}_\phi = \mathbf{I}$。取 $\phi = 90^\circ$
即得 $\mathbf{R}_{90}$，它把 $(3, 2)$ 送到 $(-2, 3)$；两个向量的长度都是
$\sqrt{13}$。关于 $x$ 轴的反射 $\operatorname{diag}(1, -1)$ 的列同样是
标准正交的。

在任何维度，若方阵 $\mathbf{Q}$ 的列标准正交，就称其为*正交矩阵*
（orthogonal matrix），即

$$
\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}.
$$

这个定义中有两处微妙之处值得指出。首先，仅仅是相互垂直的列还不够：
$\operatorname{diag}(1, 10)$ 的两列垂直，长度分别为 $1$ 和 $10$，但它把
$(1, 1)$ 与 $(1, -1)$ 之间的 $90^\circ$ 角弯成
$\arccos(-99/101) \approx 169^\circ$
（:exref:`ex_mdl-geometry-linear-algebraic-ops-angle-preserving`）。其次，
“正交”这个名字专属于方阵。一个有 $k < n$ 个标准正交列的高个 $n \times k$
矩阵仍然保持长度，但它把 $\mathbb{R}^k$ 嵌入更大的空间 $\mathbb{R}^n$，
因此没有双侧逆（:numref:`subsec_mdl-inverses`）。

正交映射保持所有点积：

$$
(\mathbf{Q}\mathbf{x})\cdot(\mathbf{Q}\mathbf{y})
 = (\mathbf{Q}\mathbf{x})^\top(\mathbf{Q}\mathbf{y})
 = \mathbf{x}^\top\mathbf{Q}^\top\mathbf{Q}\,\mathbf{y}
 = \mathbf{x}^\top\mathbf{y}
 = \mathbf{x}\cdot\mathbf{y}.
$$

取 $\mathbf{y} = \mathbf{x}$ 得
$\|\mathbf{Q}\mathbf{x}\| = \|\mathbf{x}\|$，所以长度不变；又因为角度只依赖
点积和长度，角度也不变。如果你用同一个正交矩阵旋转整组嵌入向量，所有两两
之间的余弦相似度都保持不变。

定义式 $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}$ 说的是：在施加
$\mathbf{Q}$ *之后*施加 $\mathbf{Q}^\top$ 会撤销它。对方阵 $\mathbf{Q}$，
事实证明 $\mathbf{Q}^\top$ 在*之前*施加也能撤销 $\mathbf{Q}$，即
$\mathbf{Q}\mathbf{Q}^\top = \mathbf{I}$，这意味着 $\mathbf{Q}$ 的行也标准
正交，且 $\mathbf{Q}^{-1} = \mathbf{Q}^\top$。仅凭定义这一点并不显然；它
来自一个关于方阵的一般定理，我们将在 :numref:`subsec_mdl-inverses` 中证明。

在二维中，旋转和反射是仅有的正交矩阵。第一列必为单位向量
$(\cos\phi, \sin\phi)$，与它垂直的单位向量只剩两个可供第二列选择：
$\pm(-\sin\phi, \cos\phi)$。取正号得到旋转 $\mathbf{R}_\phi$。取负号得到
$\mathbf{R}_\phi\operatorname{diag}(1, -1)$，即先关于 $x$ 轴反射再旋转，
它本身就是关于一条过原点直线的反射。稍后我们会看到，行列式的符号一眼就能
区分旋转与反射（:numref:`subsec_mdl-multiplicativity`）。

### 张量与爱因斯坦求和
:label:`subsec_mdl-einsum`

在 Transformer 中，自注意力要在每个注意力头、批内每条序列上，把每个查询与
每个键比较。以 $b$ 标记批次、$h$ 标记头、$i$ 标记查询位置、$t$ 标记键位置、
$j$ 标记头内的特征维度，注意力分数为

$$
s_{bhit} = \sum_j q_{bhij}\, k_{bhtj},
$$

其中 $q_{bhij}$ 和 $k_{bhtj}$ 是四轴查询张量和键张量的元素
（:numref:`sec_ndarray`）。每个分数都是沿特征轴 $j$ 的点积，对其他四个下标
的每种组合都要计算。标准的矩阵记号没有办法干净地写出这个四下标收缩；把它
称作“对最后两轴转置的分批矩阵乘法”反而模糊了实际被求和的是哪条轴。

退一步看，会发现我们迄今遇到的每个乘积都遵循完全相同的模式。点积、矩阵--
向量乘积、矩阵乘积，以及*迹*（trace）$\operatorname{tr}(\mathbf{A})$（方阵
对角元素之和），全都形如

$$
\mathbf{v} \cdot \mathbf{w} = \sum_i v_i w_i,
\qquad
(\mathbf{A}\mathbf{v})_i = \sum_j a_{ij} v_j,
\qquad
(\mathbf{A}\mathbf{B})_{ik} = \sum_j a_{ij} b_{jk},
\qquad
\operatorname{tr}(\mathbf{A}) = \sum_i a_{ii}.
$$

迹在这里是初次登场，它将在 :numref:`sec_mdl-eigendecompositions` 中作为矩阵
特征值之和再次出现。这四个公式都是把元素相乘，再对一个出现两次的下标求和。
*爱因斯坦记号*（Einstein notation）把这一模式变成一条约定：省略求和号，
自动对每个重复出现的下标求和。按此规则，$\mathbf{v}\cdot\mathbf{w} = v_i w_i$，
$(\mathbf{A}\mathbf{B})_{ik} = a_{ij}b_{jk}$。

注意力分数暴露了经典约定的不足之处：批次和头的下标 $b$、$h$ 同时出现在两个
因子中，但我们想保留它们，而不是把它们求和掉。数值库在 `einsum` 中通过让你
显式命名要保留下来的下标来解决这个问题。你传入一个字符串，列出输入下标、
一个箭头 `->` 和输出下标；凡是在右侧被省略的下标都会被求和掉。让我们用这种
方式表达四个基本乘积，并在常用矩阵上验证。

```{.python .input #geometry-linear-algebraic-ops-expressing-in-code-2}
A = np.array([[1.0, 2.0], [-1.0, 3.0]])    # the running matrix
v = np.array([2.0, -1.0])
(np.einsum('i,i->', v, v),        # dot product: v.v
 np.einsum('ij,j->i', A, v),      # matrix-vector product: Av
 np.einsum('ij,jk->ik', R90, S),  # matrix product: R90 S
 np.einsum('ii->', A))            # trace: tr(A)
```

每个输出都与之前的手算一致，包括 $\operatorname{tr}\mathbf{A} = 1 + 3 = 4$。
注意力分数用同样的记号只需一行。下面我们用 `einsum` 计算它们，验证其与对
转置后的键做分批矩阵乘法的结果一致，并统计乘--加的总次数。

```{.python .input #mdl-linear-maps-tensors-and-einstein-summation-1}
rng = np.random.default_rng()
queries = rng.standard_normal((2, 3, 4, 8))   # (batch, heads, queries, width)
keys = rng.standard_normal((2, 3, 5, 8))      # (batch, heads, keys, width)
scores = np.einsum('bhij,bhtj->bhit', queries, keys)
(scores.shape, np.allclose(scores, queries @ keys.swapaxes(-1, -2)),
 scores.size * queries.shape[-1])             # multiply-adds
```

输出的形状是 $(2, 3, 4, 5)$，即每条序列、每个头对应一张 $4 \times 5$ 的
分数表。两个表达式结果一致，且该收缩需要
$2 \cdot 3 \cdot 4 \cdot 5 \cdot 8 = 960$ 次乘--加，也就是五个下标大小的
乘积。

超出代码之外，下标记号还能给出毫不费力的一行式证明。对任意
$\mathbf{A} \in \mathbb{R}^{m \times n}$ 和
$\mathbf{B} \in \mathbb{R}^{n \times m}$，$\mathbf{A}\mathbf{B}$ 与
$\mathbf{B}\mathbf{A}$ 都是方阵，且它们的迹满足

$$
\operatorname{tr}(\mathbf{A}\mathbf{B}) = a_{ij} b_{ji} = b_{ji} a_{ij}
 = \operatorname{tr}(\mathbf{B}\mathbf{A}).
$$
:eqlabel:`eq_mdl-trace-cyclic`

中间一步只是交换了两个标量数字，而没有动下标。出人意料的是，乘积的迹不依赖
两个因子的次序——即使 $\mathbf{A}\mathbf{B} \neq \mathbf{B}\mathbf{A}$，即使
两个乘积的维度不同。一个直接的推论在学习特征值时很重要：若 $\mathbf{V}$ 有
逆 $\mathbf{V}^{-1}$（:numref:`subsec_mdl-inverses`），则
$\operatorname{tr}(\mathbf{V}\mathbf{A}\mathbf{V}^{-1}) =
\operatorname{tr}(\mathbf{A}\mathbf{V}^{-1}\mathbf{V}) =
\operatorname{tr}(\mathbf{A})$。由于
$\mathbf{V}\mathbf{A}\mathbf{V}^{-1}$ 表示同一个线性映射 $\mathbf{A}$ 在另一
坐标系下的写法，迹是这个映射的内在性质，而不是我们所选坐标系的产物。行列式
也会具有这种不变性（:numref:`subsec_mdl-multiplicativity`）。

一条实用警告：当 `einsum` 表达式组合三个或更多张量时，字符串只规定数学结果，
却不规定两两收缩执行的顺序，而这个顺序对速度的影响可能极其巨大。对
$n \times n$ 矩阵，计算 $(\mathbf{A}\mathbf{B})\mathbf{v}$ 大约需要 $n^3$
次乘--加，而计算 $\mathbf{A}(\mathbf{B}\mathbf{v})$ 只需 $2n^2$ 次。

## 秩与可逆性

### 列空间与零空间
:label:`subsec_mdl-column-null-space`

一个矩阵实际能产生哪些输出，又会抹掉哪些输入？为了同时看清这两点，考察我们
的奇异例子

$$
\mathbf{B} = \begin{bmatrix} 2 & 1 \\ 4 & 2 \end{bmatrix}.
$$

它的两列是 $\mathbf{b}_1 = (2, 4)$ 和 $\mathbf{b}_2 = (1, 2)$，其中一列恰好
是另一列的两倍：$\mathbf{b}_1 = 2\mathbf{b}_2$。由于 $\mathbf{B}$ 的每个
输出都是其两列的加权和，每个输出都塌缩为 $\mathbf{b}_2$ 的一个标量倍：

$$
a_1\mathbf{b}_1 + a_2\mathbf{b}_2 = (2a_1 + a_2)\,\mathbf{b}_2.
$$

于是 $\mathbf{B}$ 把整个二维平面压到过 $(1, 2)$ 的单条直线 $y = 2x$ 上。
不可避免地，不同的输入会在这条直线上相撞：$(1, 1)$ 和 $(0, 3)$ 都落在
$(3, 6)$ 上。由线性性，它们的差 $(1, -2)$ 必须映射到输出的差，
$\mathbf{B}(1, -2) = \mathbf{0}$。行视图给出了第二种看法：$\mathbf{B}$ 的
两行 $(2, 1)$ 和 $(4, 2)$ 都与 $(1, -2)$ 垂直，所以两个超平面检验都返回
零。:numref:`fig_mdl-la-null-collapse` 把两条线并排画出。

![矩阵 $\mathbf{B} = \left(\begin{smallmatrix}2 & 1\\ 4 & 2\end{smallmatrix}\right)$ 使平面塌缩。(a) 在输入平面中，过 $(1, -2)$ 的虚线零空间直线与行方向 $(2, 1)$ 垂直；标出了三个输入：$\mathbf{x}_1 = (1, 1)$、$\mathbf{x}_2 = (0, 3)$，以及零空间直线上的 $\mathbf{x}_3 = (1, -2)$。(b) 在输出平面（同一比例）中，每个输出都落在列空间上，即由 $\mathbf{b}_1$ 和 $\mathbf{b}_2$ 张成的直线 $y = 2x$；$\mathbf{x}_1$ 和 $\mathbf{x}_2$ 都映射到 $(3, 6)$，而 $\mathbf{x}_3$ 塌缩到原点。因为不同的输入共享同一个像，逆不可能存在。](../img/mdl-la-null-collapse.svg)
:label:`fig_mdl-la-null-collapse`

这个例子说明了附属于每个 $m \times n$ 矩阵 $\mathbf{A}$ 的两个基本子空间。
*列空间*（column space）记作 $\operatorname{col}\mathbf{A}$，是 $\mathbf{A}$
的列的张成空间。由于 $\mathbf{A}\mathbf{x}$ 是以权重
$x_1, \ldots, x_n$ 对各列的加权组合，列空间正是全部可达输出的集合。
*零空间*（null space）也称作*核*（kernel），记作 $\ker\mathbf{A}$，是
$\mathbf{A}$ 送到零的全部输入的集合：

$$
\ker\mathbf{A} = \{\mathbf{x} \in \mathbb{R}^n : \mathbf{A}\mathbf{x} = \mathbf{0}\}.
$$

它是 $\mathbb{R}^n$ 的子空间：若
$\mathbf{A}\mathbf{x} = \mathbf{A}\mathbf{y} = \mathbf{0}$，则
$\mathbf{A}(\alpha\mathbf{x} + \beta\mathbf{y}) = \alpha\mathbf{A}\mathbf{x} +
\beta\mathbf{A}\mathbf{y} = \mathbf{0}$。对 $\mathbf{B}$ 而言，列空间是
输出平面中的直线 $y = 2x$，零空间是输入平面中过 $(1, -2)$ 的直线。（两者都
住在 $\mathbb{R}^2$ 里只是 $\mathbf{B}$ 是方阵的偶然；一般地，
$\ker\mathbf{A} \subseteq \mathbb{R}^n$，$\operatorname{col}\mathbf{A}
\subseteq \mathbb{R}^m$。）

三条一般性结论可以从这个例子直接推广：

1. *零空间由与每一行都垂直的全部输入组成。*在行视图中，
   $(\mathbf{A}\mathbf{x})_i$ 是第 $i$ 行与 $\mathbf{x}$ 的点积，所以
   $\mathbf{A}\mathbf{x}$ 的所有分量都为零，当且仅当 $\mathbf{x}$ 与每一行
   都正交。
2. *各列线性相关，当且仅当零空间包含非零向量。*列 $\mathbf{a}_j$ 之间的
   非平凡关系 $\sum_j x_j\mathbf{a}_j = \mathbf{0}$ 无非是说，对非零向量
   $\mathbf{x}$ 有 $\mathbf{A}\mathbf{x} = \mathbf{0}$；把等式反着读即得
   逆命题。对 $\mathbf{B}$，关系 $\mathbf{b}_1 - 2\mathbf{b}_2 = \mathbf{0}$
   给出零向量 $(1, -2)$。
3. *两个输入产生相同输出，当且仅当它们相差一个零向量。*的确，
   $\mathbf{A}\mathbf{x} = \mathbf{A}\mathbf{y}$ 等价于
   $\mathbf{A}(\mathbf{x} - \mathbf{y}) = \mathbf{0}$。$\mathbf{B}$ 映到
   $(3, 6)$ 的全部输入构成平移直线 $(1, 1) + t(1, -2)$，它在 $t = -1$ 时
   经过 $(0, 3)$。只要 $\ker\mathbf{A}$ 包含非零向量，不同的输入就会相撞，
   逆便不可能存在。

### 秩
:label:`subsec_mdl-rank`

有多少输入维度能在线性映射下幸存？矩阵的*秩*（rank）是其列空间的维度，
等价地，是线性无关列的最大数目：

$$
\operatorname{rank}\mathbf{A} = \dim\operatorname{col}\mathbf{A}.
$$

我们的矩阵 $\mathbf{B}$ 秩为 $1$：它的两列相关，且都不是零列。举一个更丰富
的例子，考虑 $4 \times 5$ 矩阵

$$
\mathbf{C} = \begin{bmatrix}
1& 3 & 0 & -1 & 0 \\
-1 & 0 & 1 & 1 & -1 \\
0 & 3 & 1 & 0 & -1 \\
2 & 3 & -1 & -2 & 1
\end{bmatrix},
$$

它秩为 $2$：前两列线性无关，但 $\binom{5}{3} = 10$ 组三列的每一组都线性
相关。

值得注意，在映射下幸存的维度数与被压为零的维度数，二者之和总等于输入空间
的维度。

**命题（秩--零化度，rank--nullity）。***对 $m \times n$ 矩阵
$\mathbf{A}$，*

$$
\operatorname{rank}\mathbf{A} + \dim\ker\mathbf{A} = n.
$$
:eqlabel:`eq_mdl-rank-nullity`

**证明。**取 $\ker\mathbf{A}$ 的一组基 $\mathbf{w}_1, \ldots,
\mathbf{w}_k$，并把它们扩充为 $\mathbb{R}^n$ 的一组基
$\mathbf{w}_1, \ldots, \mathbf{w}_k, \mathbf{u}_1, \ldots,
\mathbf{u}_{n-k}$。（任何线性无关组都可扩充为一组基，以及子空间的任意两组
基大小相同，这两个标准事实我们不加证明地使用。）像
$\mathbf{A}\mathbf{u}_1, \ldots, \mathbf{A}\mathbf{u}_{n-k}$ 张成
$\operatorname{col}\mathbf{A}$，因为任何输入
$\mathbf{x} \in \mathbb{R}^n$ 都是完整基的组合，而 $\mathbf{w}_j$ 在
$\mathbf{A}$ 下消失。它们也线性无关：若
$\sum_i c_i \mathbf{A}\mathbf{u}_i = \mathbf{0}$，则
$\sum_i c_i \mathbf{u}_i$ 落在 $\ker\mathbf{A}$ 中，因此可写成
$\mathbf{w}_1, \ldots, \mathbf{w}_k$ 的组合。在基内部，除非每个
$c_i = 0$，否则这是不可能的。所以 $\operatorname{col}\mathbf{A}$ 的维度是
$n - k$。$\blacksquare$

:numref:`fig_mdl-la-rank-nullity` 画出了证明所构造的那组基。它的 $n$ 个
向量，要么在 $\mathbf{A}$ 下消失，要么为列空间贡献一个维度，没有一个向量
两者兼有。

![秩--零化度定理证明中的那组基。$k$ 个向量 $\mathbf{w}_1, \ldots, \mathbf{w}_k$ 张成 $\ker\mathbf{A}$ 且被送到 $\mathbf{0}$。$n-k$ 个向量 $\mathbf{u}_1, \ldots, \mathbf{u}_{n-k}$ 把它们补成 $\mathbb{R}^n$ 的一组基，其像构成 $\operatorname{col}\mathbf{A}$ 的一组基。](../img/mdl-la-rank-nullity.svg)
:label:`fig_mdl-la-rank-nullity`

让我们在例子上验证这种维度的守恒。对 $\mathbf{B}$，我们得到 $1 + 1 = 2$。
对开篇那个 $256 \times 784$ 的 Fashion-MNIST 层，秩不可能超过 $256$ 个输出
坐标，所以零空间的维度至少是 $784 - 256 = 528$。对 $\mathbf{C}$，零空间的
维度必为 $5 - 2 = 3$，也就是说任何三个线性无关的零向量都构成 $\ker\mathbf{C}$
的一组基。下面我们验证 $(3, -1, 3, 0, 0)$、$(1, 0, 0, 1, 0)$ 和
$(0, 0, 1, 0, 1)$ 在 $\mathbf{C}$ 下都映到零，并检查以它们为列的矩阵 `Z`
的秩。

```{.python .input #mdl-linear-maps-rank}
B = np.array([[2.0, 1.0], [4.0, 2.0]])
C = np.array([[1, 3, 0, -1, 0], [-1, 0, 1, 1, -1],
              [0, 3, 1, 0, -1], [2, 3, -1, -2, 1]], dtype=float)
Z = np.array([[3, -1, 3, 0, 0], [1, 0, 0, 1, 0],
              [0, 0, 1, 0, 1]], dtype=float).T   # candidate null vectors
rank_C, rank_Z = np.linalg.matrix_rank(C), np.linalg.matrix_rank(Z)
np.linalg.matrix_rank(B), rank_C, np.abs(C @ Z).max(), rank_Z, rank_C + rank_Z
```

$\mathbf{B}$ 与 $\mathbf{C}$ 的秩分别为 $1$ 和 $2$，
$|\mathbf{C}\mathbf{Z}|$ 的最大元素为零，`Z` 的三列秩为 $3$，确认了
$2 + 3 = 5$。

如果我们不按列而按行读矩阵会怎样？矩阵的*行秩*（row rank），即线性无关行
的最大数目，数的是这个矩阵执行了多少个独立的超平面检验。在 $\mathbf{C}$
中，第 3 行是第 1 行加第 2 行，第 4 行是第 1 行减第 2 行，所以行秩是 $2$，
与列秩一致。这种一致是普遍的。

**命题（行秩等于列秩）。***对每个矩阵 $\mathbf{A}$，线性无关行的最大数目
等于线性无关列的最大数目。*

**证明。**令 $r = \operatorname{rank}\mathbf{A}$，并把
$\operatorname{col}\mathbf{A}$ 的一组基放入 $m \times r$ 矩阵
$\mathbf{G}$ 的各列。由于 $\mathbf{A}$ 的每一列都是 $\mathbf{G}$ 各列的线性
组合，把 $\mathbf{A}$ 第 $j$ 列的系数存入 $r \times n$ 矩阵 $\mathbf{H}$
的第 $j$ 列，就得到分解

$$
\mathbf{A} = \mathbf{G}\mathbf{H}.
$$
:eqlabel:`eq_mdl-row-rank`

现在按行读同一个乘积。$\mathbf{A}$ 的第 $i$ 行是
$\sum_k g_{ik}\,(\textrm{row } k \textrm{ of } \mathbf{H})$，所以 $\mathbf{A}$
的每一行都落在 $\mathbf{H}$ 的 $r$ 行的张成空间内。于是 $\mathbf{A}$ 的
行秩至多是 $r$。对 $\mathbf{A}^\top$（其列正是 $\mathbf{A}$ 的行）重复这个
论证，可知列秩至多是行秩，故二者必相等。$\blacksquare$

分解 $\mathbf{A} = \mathbf{G}\mathbf{H}$ 不只是一个证明工具。它揭示出任何
秩-$r$ 矩阵都把输入送过一个宽度为 $r$ 的瓶颈：$\mathbf{H}$ 把
$\mathbf{x} \in \mathbb{R}^n$ 压缩成 $r$ 个数，$\mathbf{G}$ 再把这 $r$ 个
数展开回 $\mathbb{R}^m$。当 $r$ 远小于 $m$ 和 $n$ 时，存储 $\mathbf{G}$
和 $\mathbf{H}$ 只需 $r(m + n)$ 个参数而非 $mn$ 个，这正是
:numref:`subsec_mdl-low-rank-updates` 中低秩更新背后的核心思想。

实践中，靠逐一检验列的子集来求秩会花费指数级的时间。手算时人们使用高斯
消元（本章不涉及）。而像 `np.linalg.matrix_rank` 这样的数值库，改为数数
有多少个*奇异值*（singular value，:numref:`sec_mdl-svd-low-rank`）超过一个
小容差。容差是不可避免的，因为秩不是矩阵元素的连续函数：一个微小的扰动就
能让秩从亏损跃升到满秩（:numref:`subsec_mdl-det-limits`）。

### 逆矩阵
:label:`subsec_mdl-inverses`

给定输出 $\mathbf{A}\mathbf{x}$，我们何时能可靠地恢复输入 $\mathbf{x}$？
方阵 $\mathbf{A}$ 的*逆*（inverse）是一个从两侧都撤销 $\mathbf{A}$ 的矩阵
$\mathbf{A}^{-1}$：

$$
\mathbf{A}^{-1}\mathbf{A} = \mathbf{A}\mathbf{A}^{-1} = \mathbf{I},
$$

从而对每个输入 $\mathbf{x}$ 都有 $\mathbf{x} =
\mathbf{A}^{-1}(\mathbf{A}\mathbf{x})$。对元素为 $p, q, r, s$ 且满足
$ps - qr \neq 0$ 的 $2 \times 2$ 矩阵，有一个显式公式：

$$
\mathbf{A}^{-1} = \frac{1}{ps - qr}\begin{bmatrix} s & -q \\ -r & p \end{bmatrix}.
$$
:eqlabel:`eq_mdl-inverse-2x2`

一次快速的乘法即可确认：以任一次序把
$\left(\begin{smallmatrix}s & -q\\ -r & p\end{smallmatrix}\right)$ 与
$\mathbf{A}$ 相乘都得到 $(ps - qr)\,\mathbf{I}$，再除以 $ps - qr$ 就剩下
$\mathbf{I}$。条件 $ps - qr \neq 0$ 不能省略。若 $ps - qr = 0$，该乘积就是
零矩阵；两边同乘一个假想的逆 $\mathbf{A}^{-1}$，就会迫使
$\left(\begin{smallmatrix}s & -q\\ -r & p\end{smallmatrix}\right) =
\mathbf{0}$，进而 $\mathbf{A} = \mathbf{0}$，而后者显然没有逆。我们将在
:numref:`subsec_mdl-parallelogram-area` 中以有向面积的身份再次见到量
$ps - qr$。对常用矩阵，$ps - qr = 3 + 2 = 5$，于是

$$
\mathbf{A}^{-1} = \frac{1}{5}\begin{bmatrix} 3 & -2 \\ 1 & 1 \end{bmatrix},
\qquad
\mathbf{A}^{-1}(0, -5) = \tfrac15\,(10, -5) = (2, -1).
$$

果然，$\mathbf{A}^{-1}$ 撤销了 :numref:`subsec_mdl-column-view` 中的那个
演示例子。

只要逆存在，它就是唯一的。更进一步，同一矩阵的任何左逆与任何右逆必然
重合：若 $\mathbf{L}\mathbf{A} = \mathbf{I}$ 且
$\mathbf{A}\mathbf{X} = \mathbf{I}$，则由结合律，

$$
\mathbf{L} = \mathbf{L}(\mathbf{A}\mathbf{X}) = (\mathbf{L}\mathbf{A})\mathbf{X} = \mathbf{X}.
$$

一般何时逆存在呢？对方阵来说，答案只需要零空间和秩--零化度定理，而本章
后续内容对它的依赖超过对本节其他任何结果的依赖。

**命题（可逆矩阵）。***对 $n \times n$ 矩阵 $\mathbf{A}$，以下命题等价：*
(i) *$\mathbf{A}$ 可逆；*
(ii) *$\mathbf{A}$ 的列线性无关；*
(iii) *$\ker\mathbf{A} = \{\mathbf{0}\}$；*
(iv) *$\operatorname{rank}\mathbf{A} = n$。*

**证明。**由 :numref:`subsec_mdl-column-null-space` 的事实 2，(ii) 与
(iii) 等价；由秩--零化度，(iii) 与 (iv) 等价。若 $\mathbf{A}$ 可逆且
$\mathbf{A}\mathbf{x} = \mathbf{0}$，左边乘 $\mathbf{A}^{-1}$ 得
$\mathbf{x} = \mathbf{A}^{-1}\mathbf{A}\mathbf{x} = \mathbf{0}$，所以 (i)
蕴含 (iii)。

逆命题要费些功夫，因为我们必须真正构造出逆。由 (iv)，列空间是
$\mathbb{R}^n$ 的 $n$ 维子空间，必为整个 $\mathbb{R}^n$：把任何向量添加到
$\operatorname{col}\mathbf{A}$ 的基之外，会在 $\mathbb{R}^n$ 中产生
$n + 1$ 个线性无关向量，这是不可能的。于是 $\mathbb{R}^n$ 中的每个目标
向量都能到达。由 (iii) 和事实 3，没有两个输入映射到同一输出。因此我们可以
把矩阵 $\mathbf{X}$ 的第 $j$ 列定义为 $\mathbf{A}\mathbf{x} = \mathbf{e}_j$
的唯一解。由构造，$\mathbf{A}\mathbf{X} = \mathbf{I}$。为说明 $\mathbf{X}$
从左边也成立，取任意 $\mathbf{x} \in \mathbb{R}^n$：由于
$\mathbf{A}(\mathbf{X}\mathbf{A}\mathbf{x}) =
(\mathbf{A}\mathbf{X})\mathbf{A}\mathbf{x} = \mathbf{A}\mathbf{x}$，且没有
两个输入相撞，必有 $\mathbf{X}\mathbf{A}\mathbf{x} = \mathbf{x}$。所以
$\mathbf{X}\mathbf{A} = \mathbf{I}$ 也成立，且 $\mathbf{X} =
\mathbf{A}^{-1}$。$\blacksquare$

这就立刻解决了 :numref:`subsec_mdl-orthogonal-matrices` 中悬而未断的论断。
对方正交矩阵 $\mathbf{Q}$（满足 $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}$），
若 $\mathbf{Q}\mathbf{c} = \mathbf{0}$，则
$\mathbf{c} = \mathbf{Q}^\top\mathbf{Q}\mathbf{c} = \mathbf{0}$，故
$\ker\mathbf{Q} = \{\mathbf{0}\}$。由命题，$\mathbf{Q}$ 可逆，其左逆
$\mathbf{Q}^\top$ 必等于 $\mathbf{Q}^{-1}$，于是
$\mathbf{Q}\mathbf{Q}^\top = \mathbf{I}$。

没有逆的方阵称为*奇异的*（singular）；$\mathbf{B}$ 是我们的标准例子。
矩形矩阵根本没有双侧逆。$m \times n$ 矩阵的秩至多是 $\min(m, n)$。当
$m > n$ 时，列空间的维度至多 $n < m$，所以该映射*不是满射*（onto）：
$\mathbb{R}^m$ 中的某些目标永远打不到。当 $n > m$ 时，秩--零化度强制零空间
的维度至少为 $n - m > 0$，所以该映射*不是单射*（one-to-one）：不同的输入
会相撞。把映射反向运行需要这两条性质同时成立，而上述命题的美妙之处在于：
对方阵，其中一条就保证另一条。

### 实践中求解线性系统
:label:`subsec_mdl-numerical-issues`

矩阵逆是代数与证明中不可或缺的工具，但在数值计算中我们几乎从不显式地构造
它。当需要求解 $\mathbf{A}\mathbf{x} = \mathbf{b}$ 时，应使用
`np.linalg.solve(A, b)` 而不是 `np.linalg.inv(A) @ b`。

有两个主要原因：速度与精度。首先，`solve` 把 $\mathbf{A}$ 一次性分解为三角
矩阵（*LU 分解*，LU factorization，代价约 $n^3/3$ 次乘--加），然后求解两个
快速的三角系统。显式构造 $\mathbf{A}^{-1}$ 大约要花 $n^3$ 次乘--加，工作量
是三倍，而且这还没乘 $\mathbf{b}$。其次，`solve` 是*向后稳定*的（backward
stable）：它算出的解是一个略微扰动过的系统的精确解，该系统的元素与
$\mathbf{A}$ 和 $\mathbf{b}$ 的差异只在浮点舍入的水平。因此，其残差
$\|\mathbf{A}\mathbf{x} - \mathbf{b}\|$保持在机器精度乘以
$\|\mathbf{A}\|\,\|\mathbf{x}\|$ 的量级上（使用
:numref:`subsec_lin-algebra-norms` 的谱范数）。计算 `inv(A) @ b` 没有这样的
保证；其残差可能大出一个高达*条件数*（condition number）
$\kappa(\mathbf{A})$ 的因子，这个数衡量 $\mathbf{A}$ 距奇异有多近
（:numref:`subsec_mdl-condition-number`）。

矩阵离奇异有多近，是问题本身的性质，而不是算法的性质。在双精度（约十六位
十进制数字）下，两种方法在解 $\mathbf{x}$ 中都可能损失约
$\log_{10}\kappa(\mathbf{A})$ 位数字。这是最坏情形的界，而不是对任何单个
右端项的精确预测，所以让我们看看一个臭名昭著的例子离这个界有多近。
*希尔伯特矩阵*（Hilbert matrix）的元素为 $h_{ij} = 1/(i + j - 1)$，是近乎
奇异矩阵的经典测试用例。我们取 $\mathbf{x}_{\textrm{true}} = \mathbf{1}$，
对 $10 \times 10$ 希尔伯特矩阵 $\mathbf{H}$ 构造 $\mathbf{b} = \mathbf{H}\mathbf{1}$，
并尝试用两种方法恢复 $\mathbf{x}$。

```{.python .input #mdl-linear-maps-solving-linear-systems-in-practice}
H = 1 / (np.arange(10)[:, None] + np.arange(10) + 1)   # Hilbert matrix
x_true = np.ones(10)
b = H @ x_true
for x in (np.linalg.solve(H, b), np.linalg.inv(H) @ b):
    print(f'residual {np.linalg.norm(H @ x - b):.1e}, '
          f'error {np.linalg.norm(x - x_true):.1e}')
np.linalg.cond(H)
```

条件数是 $\kappa(\mathbf{H}) \approx 1.6 \cdot 10^{13}$，警告我们最多可能
丢失十三位数字。如前所述，`solve` 的残差保持在机器精度附近，而 `inv` 的
残差大了大约十一个数量级，正与因子 $\kappa$ 相符。但请注意，残差小并不
保证解准确。两条路径都丢失了十六位数字中的十二位以上，逼近最坏情形的界，
其中 `inv` 仍差出一个数量级以上。

稀疏矩阵给出了永不求逆的第三条、也是决定性的理由。一百万乘一百万、只有
五百万个非零元素的矩阵可以轻松放进内存，而它的逆通常完全是稠密的，需要
约 $10^{12}$ 个元素。

## 行列式

### 平行四边形的面积
:label:`subsec_mdl-parallelogram-area`

矩阵以什么比例缩放面积？回头看 :numref:`fig_mdl-la-linear-map`：常用矩阵
$\mathbf{A}$ 把单位正方形（边为 $\mathbf{e}_1$ 和 $\mathbf{e}_2$，面积 $1$）
送到以 $\mathbf{a}_1 = (1, -1)$ 和 $\mathbf{a}_2 = (2, 3)$ 为边、以 $(0, 0)$、
$(1, -1)$、$(3, 2)$、$(2, 3)$ 为顶点的平行四边形。该平行四边形恰好落在
面积为 $12$ 的外接矩形 $[0, 3] \times [-1, 3]$ 内。矩形未被占用的部分由四个
直角三角形组成，直角边分别为 $1$ 和 $1$、$2$ 和 $3$、$1$ 和 $1$、$2$ 和
$3$，面积之和为 $\tfrac12 + 3 + \tfrac12 + 3 = 7$。相减剩下面积
$12 - 7 = 5$（:numref:`fig_mdl-la-parallelogram-area`，面板 (a)）。矩阵
$\mathbf{A}$ 把单位正方形的面积乘以 $5$。

![单位正方形在 $\mathbf{A}$ 下的像面积为 $5$。(a) 外接矩形法：面积 $12$ 的矩形 $[0, 3] \times [-1, 3]$ 减去总面积 $7$ 的四个直角三角形。(b) 底乘高：底 $\mathbf{a}_1 = (1, -1)$ 的长度为 $\sqrt{2}$，单位法向量 $\mathbf{n} = (1, 1)/\sqrt{2}$ 与之垂直，$\mathbf{a}_2 = (2, 3)$ 到底边直线的距离为 $\mathbf{a}_2\cdot\mathbf{n} = 5/\sqrt{2}$。](../img/mdl-la-parallelogram-area.svg)
:label:`fig_mdl-la-parallelogram-area`

裁三角形的办法只适用于一幅图，但顶点布局每换一种就得重画。底乘高则一招
处理所有情形。设平行四边形以 $\mathbf{u} = (p, r)$ 和 $\mathbf{w} = (q, s)$
为边，即一般 $2 \times 2$ 矩阵的两列。它的底长为 $\|\mathbf{u}\|$。把
$\mathbf{u}$ 逆时针旋转 $90^\circ$ 得 $\mathbf{R}_{90}\mathbf{u} = (-r, p)$，
于是

$$
\mathbf{n} = \frac{(-r, p)}{\|\mathbf{u}\|}
$$

是与底垂直的单位向量。由 :numref:`sec_mdl-geometry-linear-algebraic-ops`，
$\mathbf{w}$ 沿单位向量 $\mathbf{n}$ 的有向分量就是点积
$\mathbf{w}\cdot\mathbf{n}$。几何上，这是平行四边形在底之上的高度，并带有
符号：当 $\mathbf{w}$ 在 $\mathbf{u}$ 的逆时针一侧时为正，在顺时针一侧时为
负。底乘以有向高度，得

$$
\|\mathbf{u}\|\,(\mathbf{w}\cdot\mathbf{n})
 = \|\mathbf{u}\|\,\frac{-qr + ps}{\|\mathbf{u}\|}
 = ps - qr.
$$

方便的是，长度 $\|\mathbf{u}\|$ 消掉了，剩下四个矩阵元素的一个干净多项式，
无须分任何符号情形讨论。对常用矩阵，$\|\mathbf{u}\| = \sqrt{2}$，
$\mathbf{n} = (1, 1)/\sqrt{2}$，$\mathbf{w}\cdot\mathbf{n} = 5/\sqrt{2}$，
给出有向面积 $5$（面板 (b)），为正是因为 $\mathbf{a}_2$ 在 $\mathbf{a}_1$
的逆时针一侧。

我们把 $2 \times 2$ 矩阵的*行列式*（determinant）定义为这个单位正方形之像
的有向面积：

$$
\det\begin{bmatrix} p & q \\ r & s \end{bmatrix} = ps - qr.
$$
:eqlabel:`eq_mdl-det-2x2`

它的模 $|\det\mathbf{A}|$ 是映射缩放面积的比例因子，它的符号记录 $\mathbf{e}_1$
和 $\mathbf{e}_2$ 的像是否保持逆时针定向。对 $\mathbf{A}$，我们得到
$1 \cdot 3 - 2 \cdot (-1) = 5$。交换 $\mathbf{A}$ 的两列得到
$\left(\begin{smallmatrix}2 & 1\\ 3 & -1\end{smallmatrix}\right)$，它张成的
是同一个平行四边形，只是两条边列出的顺序相反，而行列式翻号为 $-2 - 3 = -5$。
对奇异矩阵 $\mathbf{B}$，我们得到 $2 \cdot 2 - 1 \cdot 4 = 0$：单位正方形
被压扁成从 $\mathbf{0}$ 到 $(3, 6)$ 的线段，面积为零。

:numref:`fig_mdl-la-determinant` 对比了全部三种情形：正行列式保持定向，
负行列式反转定向，零行列式把正方形压塌。

![我们三个 $2 \times 2$ 例子的行列式作为有向面积。单位正方形（虚线）映为由两列张成的区域。(a) $\mathbf{A}$，行列式 $5$：两列保持逆时针顺序（弯箭头）。(b) 交换两列后的 $\mathbf{A}$，行列式 $-5$：同一个平行四边形，定向相反。(c) $\mathbf{B}$，行列式 $0$：正方形塌缩成直线 $y = 2x$ 上的一段线段。面板 (c) 的绘制比例为 (a) 和 (b) 的一半。](../img/mdl-la-determinant.svg)
:label:`fig_mdl-la-determinant`

底乘高给出了平面的情形。要走向 $n$ 维，我们需要 $n$ 维箱子的有向体积。

### 一般情形的行列式
:label:`subsec_mdl-determinant-general`

如何定义 $\mathbb{R}^n$ 中 $n$ 个列张成的箱子的有向体积？与其靠切分图形
来计算高维体积，不如走一条更干净的路线：我们写下任何有向体积都必须满足的
三条几何性质，让这些性质唯一确定公式。把行列式看作 $n \times n$ 矩阵的列
$\mathbf{a}_1, \ldots, \mathbf{a}_n$ 的函数，它满足：

1. **多重线性**（multilinear）：固定其他列时，对每一列分别是线性的。
   （把箱子的一条边缩放若干倍，体积按同一比例缩放；把一条边写成和，体积
   相应拆分。）
2. **交错性**（alternating）：只要有两列相同就为零。（两条边重合时，箱子
   塌缩成体积为零的低维薄片。）
3. **归一化**（normalized）：$\det \mathbf{I} = 1$。（单位立方体体积为
   $1$。）

请验证我们的 $2 \times 2$ 公式 $ps - qr$ 满足全部三条：它对 $(p, r)$ 和
$(q, s)$ 分别线性，只要 $(p, r) = (q, s)$ 就为零，且在 $\mathbf{I}$ 上等于
$1$。仅凭这三条公理就能立即得到两个强有力的推论：一条交换列的规则，以及
一个证明至多只有一个函数满足全部三条的显式公式。

首先，**交换任意两列会使行列式翻号**。理由如下：把 $\mathbf{u} +
\mathbf{w}$ �进两个列槽，并利用多重线性展开：

$$
\begin{aligned}
0 &= \det(\ldots, \mathbf{u}+\mathbf{w}, \ldots, \mathbf{u}+\mathbf{w}, \ldots) \\
  &= \det(\ldots, \mathbf{u}, \ldots, \mathbf{u}, \ldots)
   + \det(\ldots, \mathbf{u}, \ldots, \mathbf{w}, \ldots) \\
  &\quad + \det(\ldots, \mathbf{w}, \ldots, \mathbf{u}, \ldots)
   + \det(\ldots, \mathbf{w}, \ldots, \mathbf{w}, \ldots).
\end{aligned}
$$

左端、第一项和最后一项都有两个相同的列，因此由交错性为零。剩下

$$
\det(\ldots, \mathbf{u}, \ldots, \mathbf{w}, \ldots)
 = -\det(\ldots, \mathbf{w}, \ldots, \mathbf{u}, \ldots).
$$

交换箱子的两条边会反转其定向，正如我们在
:numref:`fig_mdl-la-determinant` 的面板 (b) 中看到的。

其次，这三条性质完全确定了一个公式。把每列按标准基展开为
$\mathbf{a}_j = \sum_i a_{ij}\,\mathbf{e}_i$，并逐列应用多重线性。这把
$\det\mathbf{A}$ 变成一个大的和，形如
$a_{i_1 1} a_{i_2 2} \cdots a_{i_n n}\, \det(\mathbf{e}_{i_1}, \ldots,
\mathbf{e}_{i_n})$，对每列 $j$ 中行下标 $i_j$ 的每种取法都有一项。只要有两个
选中的行下标相等，该项就由交错性为零。当 $n$ 个行下标互不相同时，
列表 $\mathbf{e}_{i_1}, \ldots, \mathbf{e}_{i_n}$ 只是 $\mathbf{I}$ 各列的
一个重排，于是反复交换列可把
$\det(\mathbf{e}_{i_1}, \ldots, \mathbf{e}_{i_n})$ 归约为 $\pm 1$。

在 $2 \times 2$ 的情形，两列为 $\mathbf{a}_1 = p\,\mathbf{e}_1 +
r\,\mathbf{e}_2$ 和 $\mathbf{a}_2 = q\,\mathbf{e}_1 + s\,\mathbf{e}_2$，
展开有四项。两项因出现重复的基向量而消失，剩下

$$
\det(\mathbf{a}_1, \mathbf{a}_2)
 = ps\,\det(\mathbf{e}_1, \mathbf{e}_2)
 + rq\,\det(\mathbf{e}_2, \mathbf{e}_1)
 = ps - qr,
$$

与我们手推的有向面积吻合。一般地，$\det\mathbf{A}$ 是对所有“从每一行、每一
列各取一个元素”的方式的一个带符号求和。以 $\sigma(j)$ 记第 $j$ 列选中的
行，我们得到*置换公式*（permutation formula）：

$$
\det\mathbf{A} = \sum_{\sigma} \operatorname{sgn}(\sigma)\, a_{\sigma(1)1}\, a_{\sigma(2)2} \cdots a_{\sigma(n)n},
$$
:eqlabel:`eq_mdl-det-permutation`

其中 $\sigma$ 取遍 $\{1, \ldots, n\}$ 的全部 $n!$ 个置换，而
$\operatorname{sgn}(\sigma) = \det(\mathbf{e}_{\sigma(1)}, \ldots,
\mathbf{e}_{\sigma(n)})$ 在 $\sigma$ 需要偶数次交换时为 $+1$、需要奇数次
交换时为 $-1$。由于任何满足三条公理的函数都必须等于这个公式，行列式至多
只有一个。

这里不完整证明存在性。微妙之处在于 $\operatorname{sgn}(\sigma)$ 是良定义的
（没有任何置换既能用偶数次又能用奇数次交换构造出来），这是我们从
:cite:`Horn.Johnson.2012` 中取用的一个标准事实。一旦有了这条奇偶性事实，
公式就满足全部三条公理：每一项从每列取一个元素（给出多重线性），对
$\mathbf{I}$ 只有恒等置换存活（给出归一化），交错性则由同一奇偶性论证
得到（此处从略）。

注意，归一化直到推导的最后一步才登场。这一观察给了我们一个更锋利的工具，
将在下一小节使用：若 $f$ 是列的*任意*多重线性交错函数，同样的交换规则和
展开都适用，把每个因子
$f(\mathbf{e}_{\sigma(1)}, \ldots, \mathbf{e}_{\sigma(n)})$ 变成
$\operatorname{sgn}(\sigma)\,f(\mathbf{I})$。因此，

$$
f(\mathbf{A}) = f(\mathbf{I})\,\det\mathbf{A}.
$$

总之，列的每个多重线性交错函数都只是行列式的一个标量倍。

对小规模的手算，把 :eqref:`eq_mdl-det-permutation` 的各项按第 $1$ 列选中的
行分组，就得到*余子式展开*（cofactor expansion）：每个元素 $a_{i1}$ 乘以
删去第 $i$ 行和第 $1$ 列后得到的 $(n-1) \times (n-1)$ 子矩阵的行列式，并带上
交错符号 $(-1)^{i+1}$ 的权重。对 $3 \times 3$ 矩阵

$$
\mathbf{M} = \begin{bmatrix}
2 & 1 & 0 \\
1 & 3 & 1 \\
0 & 1 & 2
\end{bmatrix},
$$

沿第一列展开给出

$$
\begin{aligned}
\det \mathbf{M}
 &= 2 \det \begin{bmatrix} 3 & 1 \\ 1 & 2 \end{bmatrix}
  - 1 \det \begin{bmatrix} 1 & 0 \\ 1 & 2 \end{bmatrix}
  + 0 \det \begin{bmatrix} 1 & 0 \\ 3 & 1 \end{bmatrix} \\
 &= 2 \cdot 5 - 1 \cdot 2 + 0 = 8.
\end{aligned}
$$
:eqlabel:`eq_mdl-det-3x3`

于是 $\mathbf{M}$ 把 $\mathbb{R}^3$ 中的单位立方体映成一个体积为 $8$ 的
箱子。

对三角矩阵，行列式急剧简化：它就是对角元素之积。在所有计算行列式的规则中，
这是最值得记住的一条。设 $\mathbf{U}$ 是上三角的，即只要 $i > j$ 就有
$u_{ij} = 0$。在置换公式中，非零项必须从每一列取一个元素，且全部位于不同的
行。第 $1$ 列中唯一非零的元素位于第 $1$ 行。第 $2$ 列中，第 $1$ 行已被占用，
而第 $3, \ldots, n$ 行是零，迫使我们选第 $2$ 行。逐列继续下去，只有对角
置换存活，而它需要零次交换，所以

$$
\det \mathbf{U} = u_{11} u_{22} \cdots u_{nn}.
$$

从第 $n$ 列反向运行同一论证，就覆盖了下三角矩阵。更进一步，它还能推广到
分块。考虑一个*分块上三角*矩阵
$\left(\begin{smallmatrix}\mathbf{D}_1 & *\\ \mathbf{0} &
\mathbf{D}_2\end{smallmatrix}\right)$，其方形的对角块 $\mathbf{D}_1$ 和
$\mathbf{D}_2$ 本身不必是三角的。任何非零的置换项必须在 $\mathbf{D}_1$ 的
列中从 $\mathbf{D}_1$ 的行里取元素，因为其下方的元素全为零。这就用尽了
$\mathbf{D}_1$ 的所有行，迫使剩余的列从 $\mathbf{D}_2$ 的行里取元素；
非对角块 $*$ 则完全不起作用。每个存活的置换都拆成两个块上相互独立的
置换，符号相乘，和式干净地分解：

$$
\det\begin{bmatrix}\mathbf{D}_1 & *\\ \mathbf{0} & \mathbf{D}_2\end{bmatrix}
 = \det\mathbf{D}_1\,\det\mathbf{D}_2 .
$$

:numref:`fig_mdl-la-triangular-det` 标出了每种情形下存活的元素。

![进入行列式的元素。(a) 在上三角矩阵中，对角线之下的零排除了对角置换之外的
一切置换，所以行列式是对角元素之积。(b) 在分块上三角矩阵中，零块把每个存活
的置换限制在对角块 $\mathbf{D}_1$ 和 $\mathbf{D}_2$ 内。标记为 $*$ 的元素
从不进入。](../img/mdl-la-triangular-det.svg)
:label:`fig_mdl-la-triangular-det`

这两条规则在现代机器学习中至关重要，而不仅限于手算。归一化流（normalizing
flow）通过一个可逆神经网络变换一个简单的随机变量，并且必须在每一步求网络
雅可比矩阵的对数行列式，因为变量替换会用局部体积缩放因子除概率密度
（:numref:`subsec_mdl-change-of-variables`）。因此流被设计成每层的雅可比
都是三角或分块三角的：对数行列式随即归约为 $n$ 个标量对数之和，避免了
一般矩阵所需的约 $n^3/3$ 次乘--加。

另一个有用的对称性是：转置不改变行列式，$\det\mathbf{A}^\top =
\det\mathbf{A}$。在 $\mathbf{A}^\top$ 的置换公式中，每一项是
$\operatorname{sgn}(\sigma)\prod_j a_{j\sigma(j)}$。令
$j = \sigma^{-1}(i)$ 可把乘积改写为 $\prod_i a_{\sigma^{-1}(i)\, i}$，这正是
$\mathbf{A}$ 对应于逆置换 $\sigma^{-1}$ 的那一项。由于撤销一列交换序列需要
恰好相同次数的交换，$\operatorname{sgn}(\sigma^{-1}) =
\operatorname{sgn}(\sigma)$。两个和式因此含有完全相同的项，这意味着关于
行列式的列的每个论断都同样适用于行。

拥有 $n!$ 项的置换公式严格来说是理论工具，除了极小的矩阵之外从不用于数值
计算。库通过把矩阵分解为三角因子（如 `solve` 中那样）并乘起它们的对角元素
来计算行列式，遇到行交换时调整符号，代价约为 $n^3/3$ 次乘--加。

### 可乘性
:label:`subsec_mdl-multiplicativity`

如果 $\mathbf{B}$ 以 $\det\mathbf{B}$ 缩放面积，$\mathbf{A}$ 以
$\det\mathbf{A}$ 缩放面积，那么先施加 $\mathbf{B}$ 再施加 $\mathbf{A}$，理应
以两个因子的乘积缩放面积。让我们检验两个例子。对常用矩阵，
$\mathbf{A}^2 = \left(\begin{smallmatrix}-1 & 8\\ -4 & 7\end{smallmatrix}\right)$，
其 $\det\mathbf{A}^2 = -7 + 32 = 25 = 5^2$。对
:numref:`subsec_mdl-composition` 的复合，$\det(\mathbf{R}_{90}\mathbf{T}) =
0 \cdot 1 - (-1) \cdot 1 = 1$，与 $\det\mathbf{R}_{90} \cdot \det\mathbf{T}
= 1 \cdot 1$ 相符。

一幅简单的铺砌图解释了为何这在一般情形成立。用细密的微小正方形网格覆盖任何
平面区域。由于线性映射在空间中均匀作用，它把每个正方形变成面积为原来
$|\det\mathbf{A}|$ 倍的平行四边形。因此线性映射以 $|\det\mathbf{A}|$ 缩放
*每个*形状的面积。把 $\mathbf{B}$ 施加到面积为 $V$ 的区域产生面积
$|\det\mathbf{B}|\,V$，接着施加 $\mathbf{A}$ 又把它缩放到
$|\det\mathbf{A}|\,|\det\mathbf{B}|\,V$。由于复合 $\mathbf{A}\mathbf{B}$
本身就是一个线性映射，它的缩放因子必为这个乘积。利用
:numref:`subsec_mdl-determinant-general` 中的刻画，我们可以把这一直观变成
一个三行证明，并同时处理好符号。

**命题（行列式的可乘性）。***对同尺寸的方阵 $\mathbf{A}$ 和 $\mathbf{B}$，*

$$
\det(\mathbf{A}\mathbf{B}) = \det(\mathbf{A})\,\det(\mathbf{B}).
$$
:eqlabel:`eq_mdl-det-multiplicative`

**证明。**固定 $\mathbf{A}$，把 $D(\mathbf{B}) =
\det(\mathbf{A}\mathbf{B})$ 看作 $\mathbf{B}$ 的列的函数。由
:numref:`subsec_mdl-composition`，$\mathbf{A}\mathbf{B}$ 的第 $j$ 列是
$\mathbf{A}\mathbf{b}_j$。由于 $\mathbf{A}$ 线性且 $\det$ 多重线性，$D$
对 $\mathbf{B}$ 的列多重线性。若 $\mathbf{B}$ 的两列相同，则
$\mathbf{A}\mathbf{B}$ 对应的两列也相同，故 $D(\mathbf{B}) = 0$，$D$ 是
交错的。列的每个多重线性交错函数都是行列式的标量倍
（:numref:`subsec_mdl-determinant-general`），于是

$$
\det(\mathbf{A}\mathbf{B}) = D(\mathbf{B}) = D(\mathbf{I})\,\det(\mathbf{B})
 = \det(\mathbf{A})\,\det(\mathbf{B}). \qquad \blacksquare
$$

:eqref:`eq_mdl-det-multiplicative` 的四条推论在本章其余部分反复出现：

1. *行列式可交换，即使矩阵不可交换。*由于行列式是普通的标量，
   $\det(\mathbf{A}\mathbf{B}) =
   \det\mathbf{A}\,\det\mathbf{B} = \det\mathbf{B}\,\det\mathbf{A} =
   \det(\mathbf{B}\mathbf{A})$。对我们的旋转与剪切，
   $\mathbf{R}_{90}\mathbf{T} \neq \mathbf{T}\mathbf{R}_{90}$，但两个乘积的
   行列式都是 $1$。
2. *相似不变性。*对任何可逆矩阵 $\mathbf{V}$，把推论 1 应用于因子
   $\mathbf{V}\mathbf{A}$ 和 $\mathbf{V}^{-1}$，得
   $\det(\mathbf{V}\mathbf{A}\mathbf{V}^{-1}) =
   \det(\mathbf{V}^{-1}\mathbf{V}\mathbf{A}) = \det\mathbf{A}$。矩阵
   $\mathbf{V}\mathbf{A}\mathbf{V}^{-1}$ 无非是映射 $\mathbf{A}$ 在以
   $\mathbf{V}^{-1}$ 的列为轴的坐标系下的写法，而换坐标不能改变体积缩放
   因子。
3. *逆矩阵。*若 $\mathbf{A}$ 可逆，取 $\mathbf{B} = \mathbf{A}^{-1}$，得
   $\det\mathbf{A}\,\det\mathbf{A}^{-1} = \det\mathbf{I} = 1$。因此每个可逆
   矩阵都满足 $\det\mathbf{A} \neq 0$ 且 $\det\mathbf{A}^{-1} =
   1/\det\mathbf{A}$（对常用矩阵即 $1/5 = 0.2$）。
4. *正交矩阵。*把可乘性与 $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}$ 上的
   $\det\mathbf{Q}^\top = \det\mathbf{Q}$ 相结合，给出

   $$
   \det(\mathbf{Q})^2 = \det(\mathbf{Q}^\top)\det(\mathbf{Q})
    = \det(\mathbf{Q}^\top\mathbf{Q}) = \det(\mathbf{I}) = 1,
   $$

   所以 $\det\mathbf{Q} = \pm 1$。刚体运动从不改变体积，符号在平面内区分
   保定向的旋转（$\det = +1$）与反定向的反射（$\det = -1$）
   （:numref:`subsec_mdl-orthogonal-matrices`）。

### 可逆性与行列式
:label:`subsec_mdl-invertibility-determinant`

行列式为 :numref:`subsec_mdl-inverses` 的可逆性定理添加了第五个等价条件，
而且它是唯一表述为单个数字的条件。在二维中这个等价是即时的：有向面积
$ps - qr$ 为零，当且仅当两列落在过原点的同一条直线上（或其中一列为
$\mathbf{0}$），也就是说，当且仅当两列线性相关。在每个维度都同样成立。

**命题（可逆性与行列式）。*$n \times n$ 矩阵 $\mathbf{A}$ 可逆，当且仅当
$\det\mathbf{A} \neq 0$。等价地，$\det\mathbf{A} = 0$ 当且仅当
$\mathbf{A}$ 的列线性相关。***

**证明。**若 $\mathbf{A}$ 可逆，则由可乘性的推论 3，
$\det\mathbf{A}\,\det\mathbf{A}^{-1} = 1$，故 $\det\mathbf{A} \neq 0$。反之，
设 $\mathbf{A}$ 不可逆。由 :numref:`subsec_mdl-inverses` 的命题，其列线性
相关，于是某一列是其余列的组合：
$\mathbf{a}_j = \sum_{i \neq j} c_i\mathbf{a}_i$。用多重线性展开第 $j$ 列，
得 $\det\mathbf{A} = \sum_{i \neq j} c_i\det(\ldots, \mathbf{a}_i, \ldots)$，
其中 $\mathbf{a}_i$ 同时出现在第 $i$ 槽和第 $j$ 槽。每一项都有两个相同的
列，因而由交错性为零。$\blacksquare$

对常用矩阵，$\det\mathbf{A} = 5 \neq 0$ 证明了可逆性；对 $\mathbf{B}$，
$\det\mathbf{B} = 0$ 证实了奇异性。但要记住这个定理*不*承诺什么：非零行列式
保证 $\mathbf{A}^{-1}$ 在数学上存在，却不能保证数值上计算它是安全的
（:numref:`subsec_mdl-det-limits`）。

### 分块矩阵与低秩更新
:label:`subsec_mdl-block-matrices`

通常我们已经知道矩阵某个部分的逆：某个块的逆，或者矩阵在小的改动之前的逆。
能复用它吗？答案来自一步消元，只不过是在块上而非数字上进行。把方阵
$\mathbf{M}$ 分成四个块 $\mathbf{M}_{11}$、$\mathbf{M}_{12}$、
$\mathbf{M}_{21}$、$\mathbf{M}_{22}$，其中 $\mathbf{M}_{11}$ 是方可逆的。
用第二块行减去 $\mathbf{M}_{21}\mathbf{M}_{11}^{-1}$ 乘以第一块行，可以
清掉左下块；对列做同样的步骤，清掉右上块。写成一个乘积，就是

$$
\begin{bmatrix}\mathbf{M}_{11} & \mathbf{M}_{12}\\ \mathbf{M}_{21} & \mathbf{M}_{22}\end{bmatrix}
 = \begin{bmatrix}\mathbf{I} & \mathbf{0}\\ \mathbf{M}_{21}\mathbf{M}_{11}^{-1} & \mathbf{I}\end{bmatrix}
   \begin{bmatrix}\mathbf{M}_{11} & \mathbf{0}\\ \mathbf{0} & \mathbf{S}\end{bmatrix}
   \begin{bmatrix}\mathbf{I} & \mathbf{M}_{11}^{-1}\mathbf{M}_{12}\\ \mathbf{0} & \mathbf{I}\end{bmatrix},
 \qquad \mathbf{S} = \mathbf{M}_{22} - \mathbf{M}_{21}\mathbf{M}_{11}^{-1}\mathbf{M}_{12},
$$
:eqlabel:`eq_mdl-block-ldu`

把三个因子乘开即可确认。矩阵 $\mathbf{S}$ 是 $\mathbf{M}_{11}$ 的*舒尔补*
（Schur complement）：它是第一个块被消去之后 $\mathbf{M}_{22}$ 的剩余部分。
对以 $1 \times 1$ 块形式呈现的常用矩阵，$\mathbf{S} = 3 - (-1) \cdot
1^{-1} \cdot 2 = 5$。

两个外侧因子都是对角线上为 1 的三角矩阵，所以各自的行列式为 $1$。可乘性
与分块规则于是给出 $\det\mathbf{M} = \det\mathbf{M}_{11}\,\det\mathbf{S}$
（例子中为 $1 \cdot 5$），且 $\mathbf{M}$ 可逆当且仅当 $\mathbf{S}$ 可逆。
把外侧因子取逆只需翻转其非对角块的符号。因此把三个因子按相反次序取逆得到

$$
\mathbf{M}^{-1}
 = \begin{bmatrix}\mathbf{I} & -\mathbf{M}_{11}^{-1}\mathbf{M}_{12}\\ \mathbf{0} & \mathbf{I}\end{bmatrix}
   \begin{bmatrix}\mathbf{M}_{11}^{-1} & \mathbf{0}\\ \mathbf{0} & \mathbf{S}^{-1}\end{bmatrix}
   \begin{bmatrix}\mathbf{I} & \mathbf{0}\\ -\mathbf{M}_{21}\mathbf{M}_{11}^{-1} & \mathbf{I}\end{bmatrix}.
$$
:eqlabel:`eq_mdl-block-inverse`

$\mathbf{M}^{-1}$ 的右下块就是 $\mathbf{S}^{-1}$，左上块是
$\mathbf{M}_{11}^{-1} +
\mathbf{M}_{11}^{-1}\mathbf{M}_{12}\mathbf{S}^{-1}\mathbf{M}_{21}\mathbf{M}_{11}^{-1}$。
然而，没有什么迫使我们从左上角开始。先消去 $\mathbf{M}_{22}$ 会交换各块的
角色，此时 $\mathbf{M}^{-1}$ 的左上块以另一个舒尔补的逆的形式出现，即
$\mathbf{M}_{11} - \mathbf{M}_{12}\mathbf{M}_{22}^{-1}\mathbf{M}_{21}$。
这个矩阵将在 :numref:`subsec_mdl-mvn-conditioning` 中以高斯分布的条件协方差
的身份回归。

左上块的两种表达式必须相等，而这出人意料地有用。设我们已知 $n \times n$
矩阵 $\mathbf{A}$ 的 $\mathbf{A}^{-1}$，而 $\mathbf{A}$ 随后被一个秩 $k$
的矩阵改动，我们把它写成 $\mathbf{U}\mathbf{W}^\top$，其中
$\mathbf{U}, \mathbf{W} \in \mathbb{R}^{n \times k}$。取块
$\mathbf{M}_{11} = \mathbf{A}$、$\mathbf{M}_{12} = -\mathbf{U}$、
$\mathbf{M}_{21} = \mathbf{W}^\top$、$\mathbf{M}_{22} = \mathbf{I}_k$。
此时一个舒尔补是 $\mathbf{A} + \mathbf{U}\mathbf{W}^\top$，另一个是
$k \times k$ 矩阵 $\mathbf{I}_k + \mathbf{W}^\top\mathbf{A}^{-1}\mathbf{U}$。
令两个左上块相等，给出*伍德伯里恒等式*（Woodbury identity）

$$
(\mathbf{A} + \mathbf{U}\mathbf{W}^\top)^{-1}
 = \mathbf{A}^{-1} - \mathbf{A}^{-1}\mathbf{U}\,
   (\mathbf{I}_k + \mathbf{W}^\top\mathbf{A}^{-1}\mathbf{U})^{-1}\,
   \mathbf{W}^\top\mathbf{A}^{-1}.
$$
:eqlabel:`eq_mdl-woodbury`

矩阵上一个秩 $k$ 的改动，对其逆的改变是一个秩至多 $k$ 的矩阵，而求出这个
改变只需要一个 $k \times k$ 的逆。手里有了 $\mathbf{A}^{-1}$，这个更新的
代价是 $n^2k$ 量级的乘--加，而不是全新求逆的 $n^3$。当 $\mathbf{A}$ 是
对角矩阵时，用 $\mathbf{A} + \mathbf{U}\mathbf{W}^\top$ 解一个系统的代价
只有 $nk^2$ 量级。两次消元也给出 $\det\mathbf{M}$ 的两种表达式，从而
$\det(\mathbf{A} + \mathbf{U}\mathbf{W}^\top) = \det\mathbf{A}\,
\det(\mathbf{I}_k + \mathbf{W}^\top\mathbf{A}^{-1}\mathbf{U})$。当 $k = 1$
时内部的逆是一次除法，该恒等式被称为*舍曼--莫里森公式*（Sherman--Morrison
formula）：

$$
(\mathbf{A} + \mathbf{u}\mathbf{w}^\top)^{-1}
 = \mathbf{A}^{-1} - \frac{\mathbf{A}^{-1}\mathbf{u}\,\mathbf{w}^\top\mathbf{A}^{-1}}
   {1 + \mathbf{w}^\top\mathbf{A}^{-1}\mathbf{u}}.
$$
:eqlabel:`eq_mdl-sherman-morrison`

这条公式正是最小二乘拟合可以逐条吸收或丢弃样本的原因：每条样本使
$\mathbf{X}^\top\mathbf{X}$ 改变一个秩一项。练习
:exref:`ex_mdl-geometry-linear-algebraic-ops-det-rank-one-update`
把行列式与逆同时应用于一个标准化流。

### 行列式的局限
:label:`subsec_mdl-det-limits`

知道 $\det\mathbf{A} \neq 0$ 只说明矩阵可以求逆，却丝毫没有说明矩阵离使空间
塌缩有*多近*，以及沿着哪些方向。两个鲜明的例子从相反的极端说明了这一点。
第一，缩放后的单位阵 $0.1\,\mathbf{I}_{400}$ 是一个矩阵可以做到的最规矩的
情形，逆为 $10\,\mathbf{I}_{400}$，但它的行列式 $10^{-400}$ 太小，会下溢到
最小正双精度浮点数之下。第二，极端剪切
$\left(\begin{smallmatrix}1 & 10^8\\ 0 & 1\end{smallmatrix}\right)$ 的行列式
为 $1$，但把它的左下元素改动 $10^{-8}$ 就会变成奇异的
（:exref:`ex_mdl-geometry-linear-algebraic-ops-det-near-singular`）。

下面我们计算这两个行列式（第一个用 `slogdet` 以安全地获得其符号和对数
模长）以及剪切的奇异值。在运行这个单元之前，先猜一猜 NumPy 会为*未改动*的
剪切报告什么秩。

```{.python .input #mdl-linear-maps-limits-of-the-determinant}
sign, logdet = np.linalg.slogdet(0.1 * np.eye(400))
print(np.linalg.det(0.1 * np.eye(400)), sign, logdet)
shear = np.array([[1.0, 1e8], [0.0, 1.0]])
print(np.linalg.det(shear), np.linalg.matrix_rank(shear),
      np.linalg.svd(shear, compute_uv=False))
shear[1, 0] = 1e-8
print(np.linalg.det(shear), np.linalg.matrix_rank(shear))
```

如预期，对 $0.1\,\mathbf{I}_{400}$ 用 `det` 下溢为 `0.0`，而 `slogdet` 轻松
算出 $400 \ln 0.1 \approx -921.03$。未改动的剪切行列式为 $1$，扰动后的
剪切行列式在舍入意义下为 $0$，但 `matrix_rank` 对*两者*都报告秩 $1$。在
精确算术下，未改动的剪切秩为 $2$，但它的两个奇异值约为 $10^8$ 和
$10^{-8}$。NumPy 把任何低于“最大奇异值乘矩阵尺寸乘机器精度”的奇异值视为
零，此处即 $10^8 \cdot 2 \cdot 2.2 \cdot 10^{-16} \approx 4 \cdot
10^{-8}$。尽管剪切的元素被精确存储，但用 $10^8$ 量级的数做浮点算术会引入
$10^{-8}$ 量级的舍入误差，因此在数值上这个剪切与奇异矩阵无法区分。

单个数字根本无法刻画矩阵如何沿不同方向拉伸和压缩空间。要看清这些方向，
我们需要特征值和奇异值。对常用矩阵 $\mathbf{A}$，特征值是 $2 \pm i$，其
乘积为 $5 = \det\mathbf{A}$（:numref:`sec_mdl-eigendecompositions`）；奇异
值约为 $3.618$ 和 $1.382$，其乘积为 $5 = |\det\mathbf{A}|$
（:numref:`sec_mdl-svd-low-rank`）。事实上，对每个方阵，行列式都是其特征值
的乘积（按重数计，包括复数对），而 $|\det\mathbf{A}|$ 是其奇异值的乘积。
真正衡量矩阵离使空间塌缩有多近的，是最大与最小奇异值的*比值*，而不是行列
式；寻找这些方向性的因子正是我们接下来的任务。

## 小结

矩阵是一个由其各列完全确定的线性映射，各列记录标准坐标轴落在哪里；矩阵
乘法无非是从右往左读的线性映射的复合。爱因斯坦记号和 `einsum` 用单一的下标
规则统一了点积、矩阵乘积、迹以及诸如 Transformer 注意力之类的多轴张量
收缩。

每个 $m \times n$ 矩阵定义了一个可达输出的列空间和一个被送到零的输入的
零空间，二者由秩--零化度定理
$\operatorname{rank}\mathbf{A} + \dim\ker\mathbf{A} = n$ 联系起来：一个
$256 \times 784$ 的层必然抹去至少 $528$ 个输入维度。对方阵，列无关、零空间
平凡、满秩、行列式非零、存在逆，全部等价。行列式度量映射缩放体积的有向
比例因子；它在复合下相乘，对任何三角矩阵等于对角元素之积。一步分块消元
产生舒尔补，它给出分块矩阵的行列式与逆，并经由伍德伯里恒等式给出低秩改动
之后矩阵的逆。尽管如此，非零行列式只保证逆存在，却不能告诉我们矩阵离奇异
有多近——这个问题直接把我们引向特征值和奇异值。

## 练习

1. **保持角度的映射。**用同一个正交矩阵旋转所有嵌入向量，所有余弦相似度
   都不变。本题要求找出所有具有该性质的线性映射。
    1. 找出方阵 $\mathbf{A}$ 的两列应满足的条件，使得 $\mathbf{A}\mathbf{e}_1$
       与 $\mathbf{A}\mathbf{e}_2$ 正交。证明 $\mathbf{A} =
       \operatorname{diag}(1, 10)$ 满足该条件，却改变了 $(1, 1)$ 与
       $(1, -1)$ 之间的角。
    1. 设可逆的 $\mathbf{A}$ 保持每一对非零向量之间的角度。把它应用于向量对
       $\mathbf{e}_i, \mathbf{e}_j$ 和
       $\mathbf{e}_i + \mathbf{e}_j, \mathbf{e}_i - \mathbf{e}_j$（$i \neq j$），
       证明 $\mathbf{A}^\top\mathbf{A} = c^2\mathbf{I}$（某个 $c > 0$），从而
       $\mathbf{A} = c\mathbf{Q}$，其中 $\mathbf{Q}$ 正交。反之，证明每个
       这样的矩阵保持所有余弦相似度。
    1. 设改为对每个 $\mathbf{x}$ 都有 $\|\mathbf{A}\mathbf{x}\| =
       \|\mathbf{x}\|$。展开 $\|\mathbf{x} + \mathbf{y}\|^2$ 和
       $\|\mathbf{x} - \mathbf{y}\|^2$，证明 $\mathbf{A}$ 保持所有点积，并
       得出 $\mathbf{A}$ 正交的结论。
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-angle-preserving`

1. **乘积的秩。**线性自编码器把 $d$ 维输入送过一个宽度为 $k < d$ 的隐藏层，
   $\mathbf{x} \mapsto \mathbf{W}_2\mathbf{W}_1\mathbf{x}$，其中
   $\mathbf{W}_1 \in \mathbb{R}^{k \times d}$，
   $\mathbf{W}_2 \in \mathbb{R}^{d \times k}$。
    1. 设 $\mathbf{A}$ 是 $m \times n$ 矩阵，$\mathbf{B}$ 是 $n \times p$
       矩阵。证明 $\mathbf{A}\mathbf{B}$ 的列空间包含于 $\mathbf{A}$ 的列
       空间，且 $\mathbf{B}$ 的零空间包含于 $\mathbf{A}\mathbf{B}$ 的零空间。
       结合第一个事实，并把秩--零化度用于第二个，证明
       $\operatorname{rank}(\mathbf{A}\mathbf{B}) \le
       \min(\operatorname{rank}\mathbf{A}, \operatorname{rank}\mathbf{B})$。
    1. 由此得出 $\mathbf{W}_2\mathbf{W}_1$ 的秩至多为 $k$。其零空间的最小
       可能维度是多少？自编码器能精确重构每个输入的子空间，其最大维度是
       多少？
    1. 构造一个秩为二的 $2 \times 3$ 矩阵和一个秩为二的 $3 \times 2$ 矩阵，
       使得二者的 $2 \times 2$ 乘积秩为一。
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-rank-of-product`

1. **与旋转交换的矩阵。**矩阵乘积一般不交换。本题求出与 $\mathbf{R}_{90}$
   可交换的例外。
    1. 求出所有满足 $\mathbf{X}\mathbf{R}_{90} = \mathbf{R}_{90}\mathbf{X}$
       的 $2 \times 2$ 矩阵 $\mathbf{X}$，并证明它们恰为
       $\left(\begin{smallmatrix}p & -q\\ q & p\end{smallmatrix}\right)
       = p\mathbf{I} + q\mathbf{R}_{90}$。
    1. 利用 $\mathbf{R}_{90}^2 = -\mathbf{I}$，证明
       $(p\mathbf{I} + q\mathbf{R}_{90})(r\mathbf{I} + s\mathbf{R}_{90}) =
       (pr - qs)\,\mathbf{I} + (ps + qr)\,\mathbf{R}_{90}$，于是这些矩阵的
       乘法如同复数 $p + qi$。
    1. 对 $(p, q) \neq (0, 0)$，证明 $p\mathbf{I} + q\mathbf{R}_{90} =
       \sqrt{p^2 + q^2}\,\mathbf{R}_\phi$，其中 $\phi$ 满足
       $(\cos\phi, \sin\phi) = (p, q)/\sqrt{p^2 + q^2}$，即一个缩放后的
       旋转。计算其行列式，并得出只要非 $p = q = 0$ 它就可逆的结论。
    1. 常用矩阵 $\mathbf{A}$ 与 $\mathbf{R}_{90}$ 可交换吗？计算两个乘积。
   :exlabel:`ex_mdl-linear-maps-commute-rotation`

1. **豪斯霍尔德反射。**设 $\mathbf{u}$ 是 $\mathbb{R}^n$ 中的单位向量，
   $\mathbf{H} = \mathbf{I} - 2\mathbf{u}\mathbf{u}^\top$。
    1. 证明 $\mathbf{H}$ 对称且正交，$\mathbf{H}\mathbf{u} = -\mathbf{u}$，
       且对每个与 $\mathbf{u}$ 垂直的 $\mathbf{x}$ 有 $\mathbf{H}\mathbf{x} =
       \mathbf{x}$，从而 $\mathbf{H}$ 在以 $\mathbf{u}$ 为法向量的超平面上
       做反射。
    1. 写 $\mathbf{H} = \mathbf{I} - 2\mathbf{P}$，其中
       $\mathbf{P} = \mathbf{u}\mathbf{u}^\top$，并用
       :numref:`sec_mdl-geometry-linear-algebraic-ops` 中向 $\mathbf{u}$
       的投影解释该公式：$\mathbf{x} - 2\mathbf{P}\mathbf{x}$ 对 $\mathbf{x}$
       沿 $\mathbf{u}$ 的分量做了什么？
    1. 证明 $\det\mathbf{H} = -1$。把 $\mathbf{u}$ 扩充为一组标准正交基，
       即正交矩阵 $\mathbf{Q} = [\mathbf{u}\
       \mathbf{q}_2 \cdots \mathbf{q}_n]$ 的各列，计算
       $\mathbf{Q}^\top\mathbf{H}\mathbf{Q}$，并使用可乘性。
    1. 求其反射把 $(3, 4)$ 送到 $(5, 0)$ 的单位向量 $\mathbf{u}$（提示：
       $\mathbf{u}$ 与 $(3, 4) - (5, 0)$ 平行），写下 $\mathbf{H}$，并检查
       $\det\mathbf{H} = -1$。这类反射逐列应用时，正是库把一个矩阵分解为
       一个正交因子与一个三角因子的方法。
   :exlabel:`ex_mdl-linear-maps-householder`

1. [code] **行列式与近奇异性。**方阵可逆当且仅当其行列式非零。行列式的大小
  能在多大程度上衡量一个矩阵离奇异有多近？
    1. 用多重线性证明 $\det(c\mathbf{A}) = c^n\det\mathbf{A}$（$n \times n$
       矩阵 $\mathbf{A}$ 与标量 $c$），并在代码中对 :eqref:`eq_mdl-det-3x3`
       的矩阵 $\mathbf{M}$ 取 $c = 2$ 验证该恒等式。
    1. 对 $n = 20$、$100$、$1000$，画出一个 $n \times n$ 下三角矩阵，其对角
       及以下元素为独立的标准高斯随机数。比较 `np.linalg.slogdet` 返回的
       对数与对角元素绝对值的对数之和——由三角规则，后者在舍入意义下是精确
       的。从哪个 $n$ 开始二者不一致？$n = 1000$ 时相差多少？对 $n = 20$
       和 $n = 100$ 计算 `np.linalg.cond`，并解释失败的原因。（该例程并不知道
       矩阵是三角的。它像对待任何矩阵一样，带行交换地对它分解。）
    1. 正文断言：把左下元素改动 $10^{-8}$ 会使剪切
       $\left(\begin{smallmatrix}1 & 10^8\\ 0 &
       1\end{smallmatrix}\right)$ 变为奇异。请验证，并证明不存在更小的
       单元素改动也能做到这一点。
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-det-near-singular`

1. **秩一更新的行列式。** ● *平面流*（planar flow）
   :cite:`rezende2015variational` 以
   $f(\mathbf{z}) = \mathbf{z} + \mathbf{u}\,h(\mathbf{w}\cdot\mathbf{z} + b)$
   变换 $\mathbf{z} \in \mathbb{R}^d$，其中 $\mathbf{u}, \mathbf{w}$ 是
   向量，$b$ 是标量，$h$ 是标量非线性。计算 $f(\mathbf{z})$ 的密度需要
   雅可比矩阵
   $\mathbf{I} + h'(\mathbf{w}\cdot\mathbf{z} + b)\,\mathbf{u}\mathbf{w}^\top$
   的行列式。
    1. 用多重线性和交错性证明：对 $n \ge 2$ 的 $n \times n$ 矩阵，
       $\det(\mathbf{u}\mathbf{w}^\top) = 0$。
    1. 验证两个分解
       $$\begin{aligned}\begin{bmatrix}\mathbf{I} & -\mathbf{u}\\ \mathbf{w}^\top & 1\end{bmatrix} &= \begin{bmatrix}\mathbf{I} & \mathbf{0}\\ \mathbf{w}^\top & 1\end{bmatrix}\begin{bmatrix}\mathbf{I} & -\mathbf{u}\\ \mathbf{0}^\top & 1 + \mathbf{w}\cdot\mathbf{u}\end{bmatrix} \\ &= \begin{bmatrix}\mathbf{I} & -\mathbf{u}\\ \mathbf{0}^\top & 1\end{bmatrix}\begin{bmatrix}\mathbf{I} + \mathbf{u}\mathbf{w}^\top & \mathbf{0}\\ \mathbf{w}^\top & 1\end{bmatrix}.\end{aligned}$$
       用置换公式 :eqref:`eq_mdl-det-permutation` 证明：最后一列为
       $\mathbf{e}_{n+1}$ 的矩阵，其行列式等于其左上 $n \times n$ 块的行列式。
       由 :eqref:`eq_mdl-det-multiplicative` 和三角规则推出
       $\det(\mathbf{I} + \mathbf{u}\mathbf{w}^\top) = 1 + \mathbf{w}\cdot\mathbf{u}$。
    1. 写出平面流雅可比行列式绝对值的对数，并比较求值它的代价与一般
       $d \times d$ 行列式的代价。对 $h = \tanh$，$\mathbf{u}\cdot\mathbf{w}$
       取哪些值能保证雅可比在每个 $\mathbf{z}$ 处都可逆？
    1. 用舍曼--莫里森公式 :eqref:`eq_mdl-sherman-morrison` 写出雅可比
       $\mathbf{I} + c\,\mathbf{u}\mathbf{w}^\top$ 的逆，其中
       $c = h'(\mathbf{w}\cdot\mathbf{z} + b)$。检查该公式恰好在使行列式为
       零的那些 $c$ 值处失效，并统计把该逆作用到一个向量所需的乘--加次数。
       逆雅可比并不能对 $f$ 本身求逆：证明从 $f(\mathbf{z})$ 恢复
       $\mathbf{z}$ 归结为对 $\mathbf{w}\cdot\mathbf{z}$ 解一个标量方程。
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-det-rank-one-update`

1. [code] **注意力的爱因斯坦求和。**设查询、键、值张量的形状分别为
   $(n_b, n_h, n_q, d_h)$、$(n_b, n_h, n_k, d_h)$ 和
   $(n_b, n_h, n_k, d_h)$。
    1. 写出分数 $s_{bhit} = \sum_j
       q_{bhij}k_{bhtj}$ 与数值加权和 $o_{bhij} =
       \sum_t p_{bhit}\,v_{bhtj}$ 的 `einsum` 字符串（$p_{bhit}$ 为注意力
       权重），并用 `@` 配合 `swapaxes` 检查两者。
    1. 把每个收缩的乘--加次数表示为各维大小的乘积并计数。把它们与“把一个
       $d_h \times d_h$ 线性映射作用于每个查询”的乘--加次数比较，并求出
       超过哪个键数 $n_k$ 之后分数的计算代价更高。
    1. 对一个随机的 $3 \times 5$ 矩阵，把
       $\operatorname{tr}(\mathbf{A}^\top\mathbf{A})$、
       $\operatorname{tr}(\mathbf{A}\mathbf{A}^\top)$ 和 $\sum_{ij}
       a_{ij}^2$ 各写成一条 `einsum`，并检查三者一致。两条等式中哪一条是
       :eqref:`eq_mdl-trace-cyclic` 的实例，另一条又为何成立？
   :exlabel:`ex_mdl-linear-maps-einsum-attention`

:begin_tab:`mxnet`
:end_tab:

:begin_tab:`pytorch`
:end_tab:

:begin_tab:`tensorflow`
:end_tab:

:begin_tab:`jax`
:end_tab:

[Discussions](https://d2l.discourse.group/t/36855)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §33.2]{.kicker}

矩阵作为线性映射<br>**列几何 · 复合与 einsum · 秩–零化度 · 可逆性 · 行列式与体积缩放**
:::
:::

::: {.slide title="线性层何时摧毁信息？"}
[Motivation]{.kicker}

::: {.cols .vc}
::: {.col}
- **从行到列：**按行读 $\mathbf{A}\mathbf{x}$ 给出 $m$ 次超平面检验，而按列读则给出输入坐标轴落在哪里。
- **维度瓶颈：**$256 \times 784$ 的 Fashion-MNIST 层输出的数字比输入少，把至少 $784 - 256 = 528$ 个方向压为零。
- **可逆 vs. 奇异：**常用矩阵 $\mathbf{A} = \left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$ 可逆，而 $\mathbf{B} = \left(\begin{smallmatrix}2&1\\4&2\end{smallmatrix}\right)$ 把 $(1, 1)$ 和 $(0, 3)$ 合并到 $(3, 6)$。
:::

::: {.col .fig .big}
@fig:ch33-la-row-vs-col-view
:::
:::
:::

::: {.slide title="列是坐标轴的像"}
[Column Geometry]{.kicker}

::: {.cols .vc}
::: {.col}
- **对基向量的作用：**写 $\mathbf{x} = x\mathbf{e}_1 + y\mathbf{e}_2$，可见 $\mathbf{A}\mathbf{x}$ 是 $\mathbf{A}$ 各列的加权组合：
  $$\mathbf{A}\mathbf{x} = x\,\mathbf{A}\mathbf{e}_1 + y\,\mathbf{A}\mathbf{e}_2$$
- **常用矩阵 $\mathbf{A}$：**第 1 列是 $\mathbf{A}\mathbf{e}_1 = (1, -1)$，第 2 列是 $\mathbf{A}\mathbf{e}_2 = (2, 3)$，于是 $\mathbf{v} = (2, -1)$ 映到 $2(1, -1) - (2, 3) = (0, -5)$。
- **网格保持：**由于 $\mathbf{A}(\alpha\mathbf{x} + \beta\mathbf{y}) = \alpha\mathbf{A}\mathbf{x} + \beta\mathbf{A}\mathbf{y}$，直线仍是直线，原点固定不动（$\mathbf{A}\mathbf{0} = \mathbf{0}$），单位正方形映为平行四边形。
:::

::: {.col .fig}
![](../img/mdl-la-linear-map.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="单位正方形上的六种几何作用"}
[Linear Map Gallery]{.kicker}

::: {.cols .vc}
::: {.col}
- **满秩 vs. 秩亏映射：**缩放、旋转 $\mathbf{R}_{90} = \left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$、剪切 $\mathbf{T} = \left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$ 和反射把单位正方形映为二维平行四边形，而投影 (e) 与相关列 (f) 把整个平面压成一条一维直线。
- **仿射层（$\mathbf{W}\mathbf{x} + \mathbf{b}$）：**非零的偏置平移会移动原点（$\mathbf{0} \mapsto \mathbf{b}$），使仿射层成为线性映射再加一个平移。
:::

::: {.col .fig}
![](../img/mdl-la-map-gallery.svg){width=100%}
:::
:::
:::

::: {.slide title="矩阵乘法就是映射的复合"}
[Composition]{.kicker}

::: {.cols .vc}
::: {.col}
- **从右往左复合：**对 $\mathbf{v}$ 先施加 $\mathbf{B}$ 再施加 $\mathbf{A}$，等于施加乘积 $\mathbf{A}\mathbf{B}$，其第 $j$ 列为 $\mathbf{A}\mathbf{b}_j$：
  $$\bigl(\mathbf{A}(\mathbf{B}\mathbf{v})\bigr)_i = \sum_k \Bigl(\sum_j a_{ij} b_{jk}\Bigr) v_k = \bigl((\mathbf{A}\mathbf{B})\mathbf{v}\bigr)_i$$
- **次序重要（$\mathbf{R}_{90}\mathbf{T} \neq \mathbf{T}\mathbf{R}_{90}$）：**先剪切再旋转把 $\mathbf{e}_1 \mapsto (0, 1)$，而先旋转再剪切把 $\mathbf{e}_1 \mapsto (1, 1)$。
- **结合律：**$(\mathbf{A}\mathbf{B})\mathbf{C} = \mathbf{A}(\mathbf{B}\mathbf{C})$ 自动成立，因为函数复合满足结合律。
:::

::: {.col .fig}
![](../img/mdl-la-composition.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="正交矩阵保持长度与角度"}
[Rigid Motions]{.kicker}

::: {.cols .vc}
::: {.col}
- **标准正交列（$\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}$）：**方阵 $\mathbf{Q}$ 保持点积 $(\mathbf{Q}\mathbf{x})\cdot(\mathbf{Q}\mathbf{y}) = \mathbf{x}^\top\mathbf{Q}^\top\mathbf{Q}\mathbf{y} = \mathbf{x}\cdot\mathbf{y}$、长度和角度。
- **双侧逆（$\mathbf{Q}^{-1} = \mathbf{Q}^\top$）：**在 $\mathbb{R}^2$ 中，只有旋转 $\mathbf{R}_\phi$ 和反射是正交的。
- **等长必不可少：**$\operatorname{diag}(1, 10)$ 的列相互垂直，却把 $90^\circ$ 弯成 $169^\circ$。
:::

::: {.col .fig .big}
@fig:ch33-la-orthogonal-isometry
:::
:::
:::

::: {.slide title="爱因斯坦求和统一张量收缩"}
[Index Notation]{.kicker}

::: {.cols .vc}
::: {.col}
- **一条规则覆盖所有乘积：**元素相乘，并对在 `->` 之后被省略的下标求和。
- **循环迹不变性：**$\operatorname{tr}(\mathbf{A}\mathbf{B}) = \sum_{i,j} a_{ij}b_{ji} = \operatorname{tr}(\mathbf{B}\mathbf{A})$，于是 $\operatorname{tr}(\mathbf{V}\mathbf{A}\mathbf{V}^{-1}) = \operatorname{tr}(\mathbf{A})$。

@geometry-linear-algebraic-ops-expressing-in-code-2
:::

::: {.col .fig}
@fig:ch33-la-einsum-unification
:::
:::
:::

::: {.slide title="用 einsum 进行多头注意力收缩"}
[Index Notation in Practice]{.kicker}

::: {.cols .vc}
::: {.col}
- **命名的保留轴 vs. 求和轴：**`'bhij,bhtj->bhit'` 保留批次 $b$、头 $h$、查询 $i$、键 $t$，并对特征宽度 $j$ 求和。
- **收缩次序陷阱：**计算 $\mathbf{A}(\mathbf{B}\mathbf{v})$ 需要 $2n^2$ 次运算，而 $(\mathbf{A}\mathbf{B})\mathbf{v}$ 需要 $n^3$ 次。

@mdl-linear-maps-tensors-and-einstein-summation-1
:::

::: {.col .fig}
@fig:ch33-la-einsum-attention
:::
:::
:::

::: {.slide title="矩阵的列空间与零空间"}
[Fundamental Subspaces]{.kicker}

::: {.cols .vc}
::: {.col}
- **列空间（$\operatorname{col}\mathbf{A} \subseteq \mathbb{R}^m$）：**$\mathbf{A}$ 各列的张成空间，正是可达输出的集合 $\{\mathbf{A}\mathbf{x} : \mathbf{x} \in \mathbb{R}^n\}$。
- **零空间 / 核（$\ker\mathbf{A} \subseteq \mathbb{R}^n$）：**被压为零的输入构成的子空间，$\{\mathbf{x} \in \mathbb{R}^n : \mathbf{A}\mathbf{x} = \mathbf{0}\}$，由与 $\mathbf{A}$ 每一行都正交的全部向量组成。
- **奇异例子 $\mathbf{B} = \left(\begin{smallmatrix}2&1\\4&2\end{smallmatrix}\right)$：**由于 $\mathbf{b}_1 = 2\mathbf{b}_2$，$\operatorname{col}\mathbf{B}$ 是直线 $y = 2x$，$\ker\mathbf{B}$ 是过 $(1, -2)$ 的直线：输入 $(1, 1)$ 与 $(0, 3)$ 相差 $(1, -2)$，并在 $(3, 6)$ 相撞。
:::

::: {.col .fig}
![](../img/mdl-la-null-collapse.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="秩–零化度定理：维度的守恒"}
[Rank and Dimension]{.kicker}

::: {.cols .vc}
::: {.col}
- **维度守恒：**对每个 $\mathbf{A} \in \mathbb{R}^{m \times n}$，$\operatorname{rank}\mathbf{A} + \dim\ker\mathbf{A} = n$。
- **基扩充证明：**用 $\mathbf{u}_1, \ldots, \mathbf{u}_{n-k}$ 把 $\ker\mathbf{A}$ 的基 $\mathbf{w}_1, \ldots, \mathbf{w}_k$ 扩充，得到的像 $\mathbf{A}\mathbf{u}_i$ 线性无关且张成 $\operatorname{col}\mathbf{A}$。
- **瓶颈层：**$256 \times 784$ 的层有 $\operatorname{rank}\mathbf{A} \le 256$，迫使 $\dim\ker\mathbf{A} \ge 528$。
:::

::: {.col .fig .big}
@fig:ch33-la-rank-nullity-split
:::
:::
:::

::: {.slide title="行秩等于列秩与瓶颈因子分解"}
[Rank and Bottlenecks]{.kicker}

::: {.cols .vc}
::: {.col}
- **秩-$r$ 因子分解（$\mathbf{A} = \mathbf{G}\mathbf{H}$）：**$\mathbf{G} \in \mathbb{R}^{m \times r}$ 存列空间的一组基，$\mathbf{H} \in \mathbb{R}^{r \times n}$ 存行空间基的系数，由此证明行秩等于列秩。
- **低秩存储：**$\mathbf{G}\mathbf{H}$ 存储 $r(m+n)$ 个数，而不是 $mn$ 个。

@mdl-linear-maps-rank
:::

::: {.col .fig}
@fig:ch33-la-bottleneck-gh
:::
:::
:::

::: {.slide title="矩阵的逆与 2×2 显式公式"}
[Invertibility]{.kicker}

::: {.cols .vc}
::: {.col}
- **双侧逆（$\mathbf{A}^{-1}\mathbf{A} = \mathbf{A}\mathbf{A}^{-1} = \mathbf{I}$）：**经由 $\mathbf{x} = \mathbf{A}^{-1}(\mathbf{A}\mathbf{x})$ 唯一地恢复输入。
- **显式 $2 \times 2$ 规则：**当 $ps - qr \neq 0$ 时，$\mathbf{A}^{-1} = \frac{1}{ps - qr}\left(\begin{smallmatrix}s & -q \\ -r & p\end{smallmatrix}\right)$。
- **常用矩阵 $\mathbf{A}$：**$ps - qr = 5$ 给出 $\mathbf{A}^{-1} = \frac{1}{5}\left(\begin{smallmatrix}3&-2\\1&1\end{smallmatrix}\right)$，把 $(0, -5) \mapsto (2, -1)$。
:::

::: {.col .fig .big}
@fig:ch33-la-inverse-2x2-wheel
:::
:::
:::

::: {.slide title="方阵映射的可逆矩阵定理"}
[Invertibility]{.kicker}

对 $n \times n$ 方阵 $\mathbf{A}$，单射与映满 $\mathbb{R}^n$ 等价，把我们的子空间
条件联系在一起：

::: {.d2l-note .rule}
**命题（可逆矩阵）。**对 $n \times n$ 矩阵 $\mathbf{A}$，以下命题等价：
(i) $\mathbf{A}$ 可逆；(ii) $\mathbf{A}$ 的列线性无关；(iii) $\ker\mathbf{A} = \{\mathbf{0}\}$；(iv) $\operatorname{rank}\mathbf{A} = n$。
:::

- **逐列构造 $\mathbf{A}^{-1}$：**当 $\operatorname{rank}\mathbf{A} = n$ 时，$\operatorname{col}\mathbf{A} = \mathbb{R}^n$ 且 $\ker\mathbf{A} = \{\mathbf{0}\}$，于是 $\mathbf{A}\mathbf{x} = \mathbf{e}_j$ 对每条轴都有唯一解 $\mathbf{x}_j$；拼装 $\mathbf{X} = [\mathbf{x}_1 \cdots \mathbf{x}_n]$ 得 $\mathbf{A}\mathbf{X} = \mathbf{I}$ 且 $\mathbf{X}\mathbf{A} = \mathbf{I}$。
- **矩形矩阵为何没有双侧逆：**若 $m > n$（高个），$\operatorname{rank}\mathbf{A} \le n < m$，映射必不满；若 $n > m$（宽个），$\dim\ker\mathbf{A} \ge n - m > 0$，不同输入必相撞。
:::

::: {.slide title="数值规则：求解线性系统，而非求逆"}
[Numerical Linear Algebra]{.kicker}

- **速度与向后稳定性：**`np.linalg.solve(A, b)` 以 $\sim n^3/3$ 次运算经 LU 分解 $\mathbf{A}$，并保证机器精度的残差 $\|\mathbf{A}\hat{\mathbf{x}} - \mathbf{b}\|$，而 `np.linalg.inv(A) @ b` 花费 $\sim n^3$ 次运算，且残差可能被放大至多 $\kappa(\mathbf{A})$ 倍：

@mdl-linear-maps-solving-linear-systems-in-practice

::: {.d2l-note .warn}
**条件数 vs. 稳定性：**在病态的 $10 \times 10$ 希尔伯特矩阵（$\kappa \approx 1.6 \times 10^{13}$）上，`solve` 取得 $10^{-16}$ 的残差，而 `inv` 留下 $10^{-5}$ 的残差——对稀疏矩阵而言，`inv` 会用稠密元素填满内存，破坏稀疏性。
:::
:::

::: {.slide title="作为有向平行四边形面积的 2×2 行列式"}
[The Determinant]{.kicker}

::: {.cols .vc}
::: {.col}
- **底乘有向高：**对列 $\mathbf{u} = (p, r)$ 和 $\mathbf{w} = (q, s)$，把 $\mathbf{u}$ 旋转 $+90^\circ$ 得单位法向量 $\mathbf{n} = (-r, p)/\|\mathbf{u}\|$。
- **长度干净地消去：**把 $\mathbf{w}$ 投影到 $\mathbf{n}$ 上得有向高度，于是面积为：
  $$\det\begin{bmatrix}p & q \\ r & s\end{bmatrix} = \|\mathbf{u}\|(\mathbf{w}\cdot\mathbf{n}) = ps - qr$$
- **常用矩阵（$\det\mathbf{A} = 5$）：**外接矩形 $12$ 减去外侧直角三角形 $7$ 等于 $5$，与 $1(3) - 2(-1) = 5$ 相符。
:::

::: {.col .fig}
![](../img/mdl-la-parallelogram-area.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="定向符号与体积塌缩"}
[Geometric Regimes]{.kicker}

![](../img/mdl-la-determinant.svg){.nostretch width=82%}

- **三种几何情形：**$|\det\mathbf{A}|$ 是面积的缩放因子：$\det > 0$ 保持逆时针定向 (a)，$\det < 0$ 在两列交换时反转定向 (b)，$\det = 0$ 把正方形压塌成面积为零的线段 (c)。
:::

::: {.slide title="三条公理定义 n 维行列式"}
[General Determinant]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 对每列多重线性：**对第 $j$ 列缩放或相加，有向体积相应缩放或相加。
- **2. 交错性（两列相同时 $\det = 0$）：**重合的列把箱子压扁；交换任意两列翻号。
- **3. 归一化（$\det\mathbf{I} = 1$）：**唯一地强制 $n!$ 项置换和 $\det\mathbf{A} = \sum_\sigma \operatorname{sgn}(\sigma)\prod_j a_{\sigma(j)j}$。
:::

::: {.col .fig .big}
@fig:ch33-la-det-axioms
:::
:::
:::

::: {.slide title="三角矩阵、分块规则与余子式"}
[Computing Determinants]{.kicker}

::: {.cols .vc}
::: {.col}
- **三角捷径：**只有 $\sigma(j) = j$ 能避开零，于是 $\det\mathbf{U} = \prod_i u_{ii}$，且 $\det\left(\begin{smallmatrix}\mathbf{D}_1 & * \\ \mathbf{0} & \mathbf{D}_2\end{smallmatrix}\right) = \det\mathbf{D}_1\det\mathbf{D}_2$。
- **转置对称性：**$\det\mathbf{A}^\top = \det\mathbf{A}$。
- **标准化流：**三角雅可比把 $\log|\det\mathbf{J}| = \sum_i \log|J_{ii}|$ 变成 $O(d)$ 的求和，而不是 $O(d^3)$。
:::

::: {.col .fig .big}
@fig:ch33-la-triangular-flow-det
:::
:::
:::

::: {.slide title="可乘性：复合下的体积缩放"}
[Multiplicativity]{.kicker}

::: {.cols .vc}
::: {.col}
- **可乘性（$\det(\mathbf{A}\mathbf{B}) = \det\mathbf{A}\det\mathbf{B}$）：**$D(\mathbf{B}) = \det(\mathbf{A}\mathbf{B})$ 对 $\mathbf{B}$ 的列多重线性且交错，故 $D(\mathbf{B}) = D(\mathbf{I})\det\mathbf{B}$。
- **关键推论：**标量可交换 $\det(\mathbf{A}\mathbf{B}) = \det(\mathbf{B}\mathbf{A})$、相似不变性 $\det(\mathbf{V}\mathbf{A}\mathbf{V}^{-1}) = \det\mathbf{A}$、$\det(\mathbf{A}^{-1}) = 1/\det\mathbf{A}$，以及 $\det\mathbf{Q} = \pm 1$。
:::

::: {.col .fig .big}
@fig:ch33-la-det-multiplicativity
:::
:::
:::

::: {.slide title="可逆性判据：det A ≠ 0"}
[Invertibility & Volume]{.kicker}

::: {.d2l-note .rule}
**命题（经由行列式的可逆性）。**$n \times n$ 矩阵 $\mathbf{A}$ 可逆当且仅当 $\det\mathbf{A} \neq 0$。等价地，$\det\mathbf{A} = 0$ 当且仅当 $\mathbf{A}$ 的列线性相关。
:::

- **证明（两个方向）：**
  - 若 $\mathbf{A}$ 可逆，$\det(\mathbf{A})\det(\mathbf{A}^{-1}) = \det\mathbf{I} = 1$，故 $\det\mathbf{A} = 0$ 不可能。
  - 若 $\mathbf{A}$ 不可逆，某一列是其余列的线性组合，$\mathbf{a}_j = \sum_{i \neq j} c_i \mathbf{a}_i$；用多重线性展开第 $j$ 列，得到的行列式之和每一项都有两个相同的列 $\mathbf{a}_i$，因而为零。
- **$n \times n$ 矩阵的五条统一等价：**可逆 $\iff$ 列无关 $\iff$ $\ker\mathbf{A} = \{\mathbf{0}\}$ $\iff$ $\operatorname{rank}\mathbf{A} = n$ $\iff$ $\det\mathbf{A} \neq 0$。
:::

::: {.slide title="为什么行列式的大小不能衡量条件数"}
[Numerical Pitfalls]{.kicker}

- **两种相反的失效模式：**行列式很小未必意味着矩阵近乎奇异，$\det = 1$ 也未必意味着矩阵良态：

@mdl-linear-maps-limits-of-the-determinant

- **下溢 vs. 病态：**$0.1\,\mathbf{I}_{400}$ 条件完美（$\kappa = 1$，逆为 $10\,\mathbf{I}_{400}$），但 `det` 下溢为 `0.0`（$10^{-400}$，需用 `slogdet`）；而极端剪切 $\left(\begin{smallmatrix}1&10^8\\0&1\end{smallmatrix}\right)$ 有 $\det = 1$，奇异值却是 $10^8$ 和 $10^{-8}$，距奇异仅 $10^{-8}$。
:::

::: {.slide title="预告：特征值 vs. 奇异值"}
[Looking Ahead]{.kicker}

- **为什么单个标量不够：**行列式把所有 $n$ 个维度上的方向性拉伸乘成单个乘积，掩盖了矩阵是均匀拉伸每条轴，还是压垮一条轴同时放大另一条。
- **常用矩阵 $\mathbf{A} = \left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$：**
  - 其特征值为 $\lambda_{1,2} = 2 \pm i$，乘积为 $(2+i)(2-i) = 5 = \det\mathbf{A}$（§{sec_mdl-eigendecompositions}）。
  - 其奇异值为 $\sigma_1 \approx 3.618$ 和 $\sigma_2 \approx 1.382$，乘积为 $3.618 \times 1.382 = 5 = |\det\mathbf{A}|$（§{sec_mdl-svd-low-rank}）。
- **真正衡量与奇异的距离：**比值 $\kappa(\mathbf{A}) = \sigma_1/\sigma_n$，而非 $\det\mathbf{A}$，衡量矩阵离使空间塌缩有多近。
:::

::: {.slide title="概念自检：线性映射、秩与行列式"}
[Concept Check]{.kicker}

1. **可交换性自检：**$\mathbf{D} = \operatorname{diag}(2, 1)$ 与 $90^\circ$ 旋转 $\mathbf{R}_{90} = \left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$ 可交换吗？在 $\mathbf{e}_1 = (1, 0)$ 上检验两个乘积。
2. **秩–零化度的应用：**对 $\mathbf{M} = \left(\begin{smallmatrix}1&1\\2&2\end{smallmatrix}\right)$，其列空间、零空间的一个基向量、秩和行列式各是什么？
3. **自编码器瓶颈：**线性自编码器 $\mathbf{W}_2\mathbf{W}_1$ 把 $\mathbb{R}^{100} \to \mathbb{R}^{16} \to \mathbb{R}^{100}$。$\ker(\mathbf{W}_2\mathbf{W}_1)$ 的最小可能维度是多少？

::: {.d2l-note .fragment .fade-up}
**答案：**
**1.** 不能：$\mathbf{R}_{90}\mathbf{D}\mathbf{e}_1 = \mathbf{R}_{90}(2, 0) = (0, 2)$，而 $\mathbf{D}\mathbf{R}_{90}\mathbf{e}_1 = \mathbf{D}(0, 1) = (0, 1)$。
**2.** 两列都是 $(1, 2)$，故 $\operatorname{col}\mathbf{M}$ 是直线 $y = 2x$，$\ker\mathbf{M} = \operatorname{span}\{(1, -1)\}$，$\operatorname{rank}\mathbf{M} = 1$，$\det\mathbf{M} = 2 - 2 = 0$。
**3.** 中间空间维度为 $16$，故 $\operatorname{rank}(\mathbf{W}_2\mathbf{W}_1) \le 16$，$\dim\ker(\mathbf{W}_2\mathbf{W}_1) \ge 100 - 16 = 84$。
:::
:::

::: {.slide title="小结：矩阵作为线性映射"}
[Key Takeaways]{.kicker}

| 概念 | 数学规则 | 几何意义与深度学习角色 |
| :--- | :--- | :--- |
| **列视图** | $\mathbf{A}\mathbf{x} = \sum_{j=1}^n x_j \mathbf{a}_j$，$\mathbf{a}_j = \mathbf{A}\mathbf{e}_j$ | 各列是坐标轴的像；确定映射对整个输入网格的作用 |
| **复合与 `einsum`** | $(\mathbf{A}\mathbf{B})_{ik} = \sum_j a_{ij}b_{jk}$ | 先施加 $\mathbf{B}$ 再施加 $\mathbf{A}$；`einsum` 把收缩推广到 4D 注意力张量 |
| **正交矩阵** | $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I} \iff \mathbf{Q}^{-1} = \mathbf{Q}^\top$ | 保持点积、欧氏范数与角度的刚体旋转/反射 |
| **秩–零化度定理** | $\operatorname{rank}\mathbf{A} + \dim\ker\mathbf{A} = n$ | 幸存维度（$\operatorname{col}\mathbf{A}$）加被抹去维度（$\ker\mathbf{A}$）等于输入宽度 $n$ |
| **可逆性与 `solve`** | $\ker\mathbf{A} = \{\mathbf{0}\} \iff \operatorname{rank}\mathbf{A} = n \iff \det\mathbf{A} \neq 0$ | 方阵映射单射且满射；总是用 `solve(A, b)`（$n^3/3$），从不用 `inv(A)` |
| **行列式体积** | $\det(\mathbf{A}\mathbf{B}) = \det\mathbf{A}\det\mathbf{B}$，$\det\mathbf{U} = \prod_i u_{ii}$ | 有向体积缩放因子；三角雅可比在流中给出 $O(n)$ 的 `slogdet` |
:::
