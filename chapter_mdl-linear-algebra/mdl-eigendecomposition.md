# 特征值分解
:label:`sec_mdl-eigendecompositions`

在 :numref:`sec_mdl-linear-maps` 中我们问过矩阵作用于空间一次会做什么。然而，机器学习中的许多计算会反复应用同一个矩阵。具有相同层的深度线性网络在 50 层后计算 $\mathbf A^{50}\mathbf x$，二次目标上的梯度下降在每一步都用同一个固定矩阵乘以它的误差。在这些情况中，我们都想知道信号是增长、消亡还是趋于稳定，以及发生得有多快。直接展开矩阵幂给我们数字，但并未解释它们。

两个网页之间的随机游走是这个问题的最小版本。假设一个冲浪者在第 1 页，以概率 $1/2$ 留在第 1 页或点击跳到第 2 页；从第 2 页，以概率 $3/4$ 停留，以概率 $1/4$ 回到第 1 页。令 $\mathbf p_k$ 记录 $k$ 次点击后位于各页的概率。每次点击都用一个固定矩阵乘这个向量，

$$
\mathbf p_{k+1}=\mathbf P\mathbf p_k,
\qquad
\mathbf P=\begin{pmatrix}1/2&1/4\\1/2&3/4\end{pmatrix},
$$

其列记录从各页的点击概率，因此和为一。从第 1 页开始，$\mathbf p_0=(1,0)$，前几个分布是 $(0.5,0.5)$、$(0.375,0.625)$、$(0.344,0.656)$、$(0.336,0.664)$。变化随每次点击而缩小，仿佛游走正趋向一个固定分布。50 次点击后冲浪者在哪里，分布以何速度收敛？PageRank 对整个网络提出了完全相同的问题。

关键是将起始向量用几个特殊方向（即特征向量）的坐标来重写，矩阵在其上仅作乘以一个数的操作。在这些坐标下，每个分量独立地按标量幂 $\lambda^k$ 演化。

在 :numref:`sec_linear-algebra` 中，我们已遇到特征向量，即矩阵仅将其拉伸的方向：对称矩阵 $\mathbf S=\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$ 将 $(1,1)$ 拉伸 3 倍，将 $(1,-1)$ 拉伸 1 倍，且对任意对称矩阵都有 $\mathbf A^k\mathbf x=\sum_i c_i\lambda_i^k\mathbf v_i$。这里我们放弃对称性要求。我们将学习如何求任意方阵的特征值，了解何时存在一整套特征向量，当不存在时由什么取代，再证明对称性为何能保证更多。

三个结果最具分量：$\mathbf A^k\mathbf x$ 的特征向量展开 :eqref:`eq_mdl-eig-power-expansion`、谱定理，以及写成平方加权和的二次型 :eqref:`eq_mdl-quadform`。赶时间的读者可从 :numref:`subsec_mdl-diagonalization` 直接跳到 :numref:`subsec_mdl-spectral-theorem`。两个实际问题留给 :numref:`sec_mdl-spectra-in-practice`：矩阵较大时如何定位并计算特征值，以及特征值可能误导我们的情况。全节我们用 NumPy 计算，其 `eig` 函数在实矩阵有特征值时会返回复数特征值。

```{.python .input #eigendecomposition-imports}
#@tab mxnet
import numpy as np
```

```{.python .input #eigendecomposition-imports}
#@tab pytorch
import numpy as np
```

```{.python .input #eigendecomposition-imports}
#@tab tensorflow
import numpy as np
```

```{.python .input #eigendecomposition-imports}
#@tab jax
import numpy as np
```

## 特征值与对角化

### 特征向量与特征值
:label:`subsec_mdl-eigen-definition`

某些输入向量仅被 $\mathbf P$ 重新缩放，仿佛矩阵只是一个数。将 $\mathbf P$ 应用到 $(1,2)$ 得 $\mathbf P(1,2)=(\tfrac12+\tfrac12,\ \tfrac12+\tfrac32)=(1,2)$，完全不变；而对 $(1,-1)$ 应用得 $(\tfrac12-\tfrac14,\ \tfrac12-\tfrac34)=\tfrac14(1,-1)$。沿第一个方向，$\mathbf P$ 乘以 $1$；沿第二个方向，乘以 $1/4$。

一般来说，平方矩阵 $\mathbf A$ 的非零向量 $\mathbf v$ 被称为其 *特征向量*，对应的数 $\lambda$ 称为其 *特征值*，若

$$
\mathbf{A}\mathbf{v} = \lambda \mathbf{v}.
$$
:eqlabel:`eq_mdl-eigpair`

从几何上看，$\mathbf A$ 仅将特征向量按因子 $\lambda$ 拉伸，当 $\lambda<0$ 时会反转其方向。对冲浪者的矩阵 $\mathbf P$，特征对 $(\lambda,\mathbf v)$ 为 $(1,(1,2))$ 和 $(\tfrac14,(1,-1))$。我们排除零向量作为特征向量，因为它对每个 $\lambda$ 都平凡地满足 :eqref:`eq_mdl-eigpair`。然而，对固定 $\lambda$ 的 $\mathbf A\mathbf v=\lambda\mathbf v$ 的所有解，连同 $\mathbf 0$，构成一个称为 $\lambda$ 的 *特征空间*（eigenspace）的线性子空间。

很容易把特征向量与可逆 $2\times2$ 矩阵作用于单位圆时产生的椭圆的轴混淆。:numref:`fig_mdl-la-eig-ellipse` 说明了这两个概念为何不同。对对称矩阵 $\mathbf S$，特征向量确实沿椭圆轴分布。然而对上三角矩阵 $\left(\begin{smallmatrix}1&1\\0&2\end{smallmatrix}\right)$ 则不然：其特征向量是 $\lambda=1$ 时的 $(1,0)$ 与 $\lambda=2$ 时的 $(1,1)$，而椭圆轴指向 $58^\circ$ 和 $-32^\circ$（:numref:`sec_mdl-svd-low-rank` 展示了如何计算它们）。椭圆轴标记最大和最小伸展的方向，而特征向量标记完全不旋转的方向。对对称矩阵，这两组方向总是重合，如 :numref:`subsec_mdl-spectral-theorem` 的谱定理所证明；对一般矩阵则未必。

![单位圆（虚线）及其像（蓝色）。左：对称矩阵 $\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$ 的单位特征向量（绿色）沿椭圆轴分布，其像（红色）按 3 和 1 缩放（$\lambda=1$ 时两箭头重合）。右：上三角矩阵 $\left(\begin{smallmatrix}1&1\\0&2\end{smallmatrix}\right)$ 的特征向量 $(1,0)$ 和 $(1,1)$ 与椭圆轴不重合（灰色）。](../img/mdl-la-eig-ellipse.svg)
:label:`fig_mdl-la-eig-ellipse`

### 特征多项式
:label:`subsec_mdl-finding-eigenvalues`

我们是通过观察找到 $\mathbf P$ 的特征向量的，但这方法在较大矩阵上行不远。为系统地求任何方阵的特征值，将 $\lambda\mathbf v$ 移到 :eqref:`eq_mdl-eigpair` 左侧并提取 $\mathbf v$：

$$
(\mathbf{A} - \lambda \mathbf{I})\mathbf{v} = \mathbf 0.
$$
:eqlabel:`eq_mdl-eigvalue_der`

非零解 $\mathbf v$ 存在，当且仅当 $\mathbf A-\lambda\mathbf I$ 有非平凡零空间——即当且仅当它奇异，所以 $\det(\mathbf A-\lambda\mathbf I)=0$。展开此行列式得 $\lambda$ 的 $n$ 次多项式，称为 *特征多项式*（characteristic polynomial）$p(\lambda)=\det(\mathbf A-\lambda\mathbf I)$。其根恰好是 $\mathbf A$ 的特征值。一旦已知某个根 $\lambda$，求齐次线性系统 :eqref:`eq_mdl-eigvalue_der` 即得其特征空间。

让我们在冲浪者的矩阵上跑一遍这个流程：

$$
\det(\mathbf P-\lambda\mathbf I)
=\Bigl(\tfrac12-\lambda\Bigr)\Bigl(\tfrac34-\lambda\Bigr)-\tfrac14\cdot\tfrac12
=\lambda^2-\tfrac54\lambda+\tfrac14
=(\lambda-1)\Bigl(\lambda-\tfrac14\Bigr).
$$

根为 $1$ 和 $1/4$，与之前注意到的两个缩放因子一致。由于 $\mathbf P-\lambda\mathbf I$ 在每个根处奇异，一行就足以找到特征向量。对 $\lambda=1$，$\mathbf P-\mathbf I$ 的第一行给出 $-\tfrac12v_1+\tfrac14v_2=0$，即 $v_2=2v_1$，我们可选 $\mathbf v=(1,2)$。对 $\lambda=\tfrac14$，$\mathbf P-\tfrac14\mathbf I$ 的第一行给出 $\tfrac14v_1+\tfrac14v_2=0$，得 $\mathbf v=(1,-1)$。请记住，每个特征向量只在非零标量因子意义下确定：若 $\mathbf v$ 是特征向量，则对任何 $c\neq0$，$c\mathbf v$ 也是，因为 :eqref:`eq_mdl-eigpair` 两边都按 $c$ 缩放。

实际中，我们把这部分代数留给数值库。NumPy 的 `eig` 返回特征值，连同一列为对应特征向量的矩阵；下面最后一行一次性对全部特征对检查 :eqref:`eq_mdl-eigpair`。

```{.python .input #eigendecomposition-an-example}
P = np.array([[0.5, 0.25], [0.5, 0.75]])
lam, V = np.linalg.eig(P)
print('eigenvalues:', lam)
print('eigenvectors (columns):\n', V)
print('max |P V - V diag(lam)|:', np.abs(P @ V - V * lam).max())
```

顺序、尺度和符号都由库决定：这里 `eig` 返回特征值为 $1/4$ 和 $1$，列为与 $(1,-1)$ 和 $(1,2)$ 平行的单位长度向量。

数值库并不实际形成并求解特征多项式。对 $n\ge5$，多项式根在根式中没有一般闭式公式，且即使对中等 $n$，根也对多项式系数的微小舍入误差极其敏感。相反，`eig` 施加一系列正交基变换，逐步将矩阵推向三角形而不改变其特征值。三角矩阵直接在其对角线上显示特征值：减去 $\lambda\mathbf I$ 保持其三角形，三角矩阵的行列式仅为对角线元素之积（:numref:`subsec_mdl-determinant-general`）。对太大而无法分解的矩阵，幂迭代（:numref:`subsec_mdl-power-iteration`）仅用矩阵—向量积提取主导特征值。

### 对角化
:label:`subsec_mdl-diagonalization`

现在我们可以回答开头关于 $\mathbf P^{50}\mathbf p_0$ 的问题了。将 $\mathbf P$ 的两个特征向量作为矩阵 $\mathbf V$ 的列，并把特征值放在 $\boldsymbol\Lambda$ 的对角线上：

$$
\mathbf V=\begin{pmatrix}1&1\\2&-1\end{pmatrix},
\qquad
\boldsymbol\Lambda=\begin{pmatrix}1&0\\0&1/4\end{pmatrix}.
$$

将两个特征向量方程 $\mathbf P\mathbf v_i=\lambda_i\mathbf v_i$ 并列为列，紧凑地写作 $\mathbf P\mathbf V=\mathbf V\boldsymbol\Lambda$。由于 $\det\mathbf V=-1-2=-3\neq0$，矩阵 $\mathbf V$ 可逆，$\mathbf V^{-1}=\tfrac13\left(\begin{smallmatrix}1&1\\2&-1\end{smallmatrix}\right)$。右乘 $\mathbf V^{-1}$ 得

$$
\mathbf{P} = \mathbf{V} \boldsymbol{\Lambda} \mathbf{V}^{-1}.
$$
:eqlabel:`eq_mdl-eig_decomp`

从右到左读这个分解，即三步：换到特征向量坐标（$\mathbf V^{-1}$），按各自特征值独立缩放每个坐标（$\boldsymbol\Lambda$），再换回原始坐标（$\mathbf V$）。能写成 $\mathbf A=\mathbf V\boldsymbol\Lambda\mathbf V^{-1}$（$\mathbf V$ 可逆、$\boldsymbol\Lambda$ 对角）的方阵 $\mathbf A$ 称为 *可对角化*（diagonalizable），该分解本身称其 *特征值分解*（eigendecomposition）。当且仅当 $\mathbf A$ 有 $n$ 个线性无关的特征向量填满 $\mathbf V$ 的列时，此分解才存在。

对可对角化矩阵取幂现在轻而易举。在 $k$ 份 $\mathbf V\boldsymbol\Lambda\mathbf V^{-1}$ 的乘积中，每一对相邻的 $\mathbf V^{-1}\mathbf V$ 都抵消：

$$
\mathbf{A}^k = \overbrace{(\mathbf{V}\boldsymbol{\Lambda} \mathbf{V}^{-1})\cdots(\mathbf{V}\boldsymbol{\Lambda} \mathbf{V}^{-1})}^{\textrm{$k$ times}} =  \mathbf{V}\overbrace{\boldsymbol{\Lambda}\cdots\boldsymbol{\Lambda}}^{\textrm{$k$ times}}\mathbf{V}^{-1} = \mathbf{V}\boldsymbol{\Lambda}^k \mathbf{V}^{-1}.
$$

因此，可对角化矩阵的幂归结为标量的幂。将 $\mathbf A^k$ 作用于向量 $\mathbf x$，并记 $\mathbf c=\mathbf V^{-1}\mathbf x$ 为 $\mathbf x$ 在特征基中的坐标（所以 $\mathbf x=\sum_i c_i\mathbf v_i$），得

$$
\mathbf A^k\mathbf x=\mathbf V\boldsymbol\Lambda^k\mathbf c
=\sum_{i=1}^n c_i\lambda_i^k\mathbf v_i .
$$
:eqlabel:`eq_mdl-eig-power-expansion`

每个特征坐标按几何数列 $c_i\lambda_i^k$ 独立演化。从第 1 页开始的冲浪者，$\mathbf c=\mathbf V^{-1}\mathbf p_0=\tfrac13(1,2)=(\tfrac13,\tfrac23)$，给出任意点击次数 $k$ 后的闭式分布：

$$
\mathbf p_k=\mathbf P^k\mathbf p_0
=\frac13\begin{pmatrix}1\\2\end{pmatrix}
+\frac23\Bigl(\frac14\Bigr)^k\begin{pmatrix}1\\-1\end{pmatrix}.
$$
:eqlabel:`eq_mdl-markov-closed-form`

这完全解决了开头的问题。随着 $k$ 增大，第二项消失，分布趋近 $\boldsymbol\pi=(1/3,2/3)$：从长远看，冲浪者在第 2 页花费的时间是第 1 页的两倍。剩余误差每项为 $\tfrac23\,4^{-k}$，始终沿特征向量 $(1,-1)$ 指向。每次点击将误差除以 4，10 次点击后已降至 $6\times10^{-7}$，50 次点击后低于 $10^{-30}$。为作检查，令 $k=3$ 得 $(\tfrac13+\tfrac1{96},\ \tfrac23-\tfrac1{96})=(0.34375,0.65625)$，与开头计算的第三次迭代一致。:numref:`fig_mdl-la-markov-iterates` 说明了其几何：由于每个 $\mathbf p_k$ 的项和为 1，迭代沿直线 $x+y=1$ 滑向 $\lambda=1$ 的特征向量与该直线的交点。

![冲浪者的分布 $\mathbf p_k$ 沿 $x+y=1$ 滑向 $\boldsymbol\pi=(1/3,2/3)$，即 $\lambda=1$ 的特征向量 $(1,2)$ 与该直线的交点。误差沿 $\lambda=1/4$ 的特征向量 $(1,-1)$ 指向，每次点击缩小 4 倍。](../img/mdl-la-markov-iterates.svg)
:label:`fig_mdl-la-markov-iterates`

让我们验证五十次矩阵乘法与两项特征展开产生相同的 $\mathbf p_{50}$，并检查连续误差的比值。

```{.python .input #mdl-eigendecomposition-diagonalization}
p0 = np.array([1.0, 0.0])
c = np.linalg.solve(V, p0)              # coordinates of p0 in the eigenbasis
print('P^50 p0             :', np.linalg.matrix_power(P, 50) @ p0)
print('sum c_i lam_i^50 v_i:', V @ (c * lam ** 50))
pi = np.array([1 / 3, 2 / 3])
errs = np.array([np.abs(np.linalg.matrix_power(P, k) @ p0 - pi).max()
                 for k in range(8)])
print('error ratios:', np.round(errs[1:] / errs[:-1], 4))
```

两次计算一致，且每个连续误差比为 $0.25$。特征值 1 管辖 $\mathbf p_0$ 中幸存的部分，而特征值 $1/4$ 管辖消亡的部分。

同样的方法适用于可对角化矩阵的其他函数。当没有特征值为零时，$\mathbf A^{-1}=\mathbf V\boldsymbol\Lambda^{-1}\mathbf V^{-1}$：只需对角线上每个特征值求逆。类似地，矩阵指数 $e^{\mathbf A t}=\mathbf V e^{\boldsymbol\Lambda t}\mathbf V^{-1}$（求解线性微分方程 $\dot{\mathbf x}=\mathbf A\mathbf x$）是通过对每个特征值求指数构建的；:numref:`sec_mdl-odes-solvers` 将详细展开。

**相似性。** 特征值分解告诉我们，$\mathbf P$ 和 $\boldsymbol\Lambda$ 是用两个不同基写出的同一个线性映射。一般来说，两个由 $\mathbf A'=\mathbf B\mathbf A\mathbf B^{-1}$（某个可逆 $\mathbf B$）相关的矩阵称为 *相似*（similar）。下一命题证实，换基不会改变矩阵的特征值。它依赖于 :numref:`sec_mdl-linear-maps` 中的行列式乘法性，

$$
\det(\mathbf X\mathbf Y)=\det\mathbf X\,\det\mathbf Y,
$$

特别是，由 $\mathbf B\mathbf B^{-1}=\mathbf I$ 得 $\det(\mathbf B^{-1})=1/\det\mathbf B$。

**命题（相似矩阵有相同的特征多项式）。** *对每个方阵 $\mathbf A$ 和每个可逆 $\mathbf B*，

$$
\det(\mathbf B\mathbf A\mathbf B^{-1}-\lambda\mathbf I)=\det(\mathbf A-\lambda\mathbf I).
$$
:eqlabel:`eq_mdl-similar-charpoly`

**证明。** 改写 $\lambda\mathbf I=\mathbf B(\lambda\mathbf I)\mathbf B^{-1}$ 并提取 $\mathbf B$ 与 $\mathbf B^{-1}$：$\det(\mathbf B\mathbf A\mathbf B^{-1}-\lambda\mathbf I)=\det\bigl(\mathbf B(\mathbf A-\lambda\mathbf I)\mathbf B^{-1}\bigr)=\det\mathbf B\,\det(\mathbf A-\lambda\mathbf I)\,\det\mathbf B^{-1}=\det(\mathbf A-\lambda\mathbf I)$。$\blacksquare$

因此，相似矩阵具有相同的特征值及其作为根的重数，任何由特征多项式决定的量都是 *相似不变量*（similarity invariant）。最有用的两个不变量是行列式和迹。对任意可对角化矩阵，

$$
\det(\mathbf{A}) = \det(\mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1})
  = \det(\mathbf{V})\det(\boldsymbol{\Lambda})\det(\mathbf{V}^{-1})
  = \det(\boldsymbol{\Lambda})
  = \lambda_1 \lambda_2 \cdots \lambda_n .
$$
:eqlabel:`eq_mdl-det-eig`

因此，行列式是特征值的乘积：$\mathbf V$ 引入的无论什么体积畸变，都被 $\mathbf V^{-1}$ 撤销，只留下 $\boldsymbol\Lambda$ 的轴缩放。对迹，我们用其循环性质（:numref:`subsec_mdl-einsum`），

$$
\operatorname{tr}(\mathbf X\mathbf Y)=\operatorname{tr}(\mathbf Y\mathbf X),
$$

该等式对任意 $\mathbf X$、$\mathbf Y$（其乘积为方阵）成立。令 $\mathbf X=\mathbf V$、$\mathbf Y=\boldsymbol\Lambda\mathbf V^{-1}$ 得

$$
\operatorname{tr}(\mathbf{A})
  = \operatorname{tr}(\mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1})
  = \operatorname{tr}(\boldsymbol{\Lambda}\mathbf{V}^{-1}\mathbf{V})
  = \operatorname{tr}(\boldsymbol{\Lambda})
  = \lambda_1+\cdots+\lambda_n .
$$
:eqlabel:`eq_mdl-tr-eig`

因此，迹是特征值之和。对冲浪者的矩阵，我们一眼可检查两个恒等式：
$\operatorname{tr}\mathbf P=\tfrac12+\tfrac34=\tfrac54=1+\tfrac14$ 且
$\det\mathbf P=\tfrac38-\tfrac18=\tfrac14=1\cdot\tfrac14$。对任意 $2\times2$ 矩阵，这两个数直接以根 $\lambda^2-(\operatorname{tr})\lambda+\det$ 的形式确定两个特征值。

事实上，这两个恒等式对*每个*方阵（无论是否可对角化）均成立，只要我们在 $\mathbb C$ 上按根的重数计算特征值。根据（我们作为已知接受的）*代数基本定理*，每个 $n$ 次多项式在 $\mathbb C$ 上完全分解：

$$
\det(\mathbf A-\lambda\mathbf I)=\prod_{i=1}^n(\lambda_i-\lambda).
$$

令 $\lambda=0$ 立即得 $\det\mathbf A=\prod_i\lambda_i$。对迹，比较两边 $\lambda^{n-1}$ 的系数。右边系数为 $(-1)^{n-1}\sum_i\lambda_i$。左边，只有 $\mathbf A-\lambda\mathbf I$ 的对角线元素之积能达到 $n-1$ 次，给出 $(-1)^{n-1}\sum_i a_{ii}$。故 $\operatorname{tr}\mathbf A=\sum_i\lambda_i$。由于实矩阵的非实特征值成共轭对出现，和与积都保持为实数。

最后，可对角化矩阵的秩等于其非零特征值的数量（按重数计）：乘以可逆矩阵 $\mathbf V$ 和 $\mathbf V^{-1}$ 保持维数，所以 $\operatorname{rank}\mathbf A=\operatorname{rank}\boldsymbol\Lambda$。习题 :exref:`ex_mdl-eigendecomposition-rank-zero-eigenvalues` 考察矩阵不可对角化时的情况。

### 代数重数与几何重数
:label:`subsec_mdl-multiplicity`

冲浪者的矩阵有两个不同特征值并得到了两个线性无关的特征向量。这并非巧合：不同特征值总是产生线性无关的特征向量。

**命题（不同特征值给出线性无关特征向量）。** *属于不同特征值的特征向量线性无关。特别地，任何具有 $n$ 个不同特征值的 $n\times n$ 矩阵都是可对角化的。*

**证明。** 假（为反证）存在一些具有不同特征值 $\lambda_1,\ldots,\lambda_m$ 的特征向量 $\mathbf{v}_1,\ldots,\mathbf{v}_m$ 线性相关。在所有非平凡的相关关系中，选一组非零系数最少的，$\sum_{i=1}^{m} c_i\mathbf{v}_i = \mathbf 0$，并视需要重新标记使得 $c_m\neq0$。这样的关系至少有两个非零系数，因为单独 $c_m\mathbf{v}_m=\mathbf 0$ 会迫使 $\mathbf{v}_m=\mathbf 0$。现在对关系两边作用 $\mathbf{A}$ 并减去 $\lambda_m$ 倍的原始关系：

$$
\mathbf 0 = \mathbf{A}\!\sum_i c_i\mathbf{v}_i - \lambda_m\!\sum_i c_i\mathbf{v}_i
   = \sum_{i=1}^{m-1} c_i(\lambda_i-\lambda_m)\,\mathbf{v}_i .
$$

$\mathbf{v}_m$ 项消失，留下一个更短的关系。它仍非平凡：任何其他非零系数 $c_i$（$i<m$）作为 $c_i(\lambda_i-\lambda_m)\neq0$ 存留，因为特征值不同。这与所选关系的最小性矛盾。当 $\mathbf A$ 有 $n$ 个不同特征值时，其 $n$ 个无关特征向量构成 $\mathbb C^n$（当全部特征值实时则为 $\mathbb R^n$）的基，故 $\mathbf V$ 可逆。$\blacksquare$

当特征值重复时，我们需跟踪两个不同的计数。$\lambda$ 作为特征多项式根出现的次数为其 *代数重数*（algebraic multiplicity）$a(\lambda)$。其特征空间的维度——即其贡献的线性无关特征向量的数量——为其 *几何重数*（geometric multiplicity）$g(\lambda)$。

**命题。** *对方阵的每个特征值 $\lambda$，$1\le g(\lambda)\le a(\lambda)$。*

**证明。** 因为 $\mathbf A-\lambda\mathbf I$ 奇异，其零空间非平凡，得 $g\ge1$。对上界，选特征空间的一组基 $\mathbf v_1,\ldots,\mathbf v_g$，将其扩展为 $\mathbb C^n$ 的一组基，并把这些基向量作为 $\mathbf B$ 的列。$\mathbf A\mathbf B$ 的前 $g$ 列即为 $\lambda\mathbf v_1,\ldots,\lambda\mathbf v_g$，所以在此新基下，矩阵呈块上三角形式：

$$
\mathbf B^{-1}\mathbf A\mathbf B=\begin{pmatrix}\lambda\mathbf I_g&\mathbf X\\\mathbf 0&\mathbf Y\end{pmatrix}.
$$

由 :eqref:`eq_mdl-similar-charpoly`，此矩阵与 $\mathbf A$ 有相同的特征多项式 $p$。将多项式变量记为 $t$（因为 $\lambda$ 现在代表我们固定的特征值）。减去 $t\mathbf I$ 保持块上三角结构，对角块为 $(\lambda-t)\mathbf I_g$ 与 $\mathbf Y-t\mathbf I$。由于块上三角矩阵的行列式为对角块行列式之积（:numref:`subsec_mdl-determinant-general`），得 $p(t)=(\lambda-t)^g\det(\mathbf Y-t\mathbf I)$。故 $(\lambda-t)^g$ 整除特征多项式，即 $a\ge g$。$\blacksquare$

一个特征值能提供的独立特征向量数，不能超过其作为根的重数，尽管可能更少。现在为每个特征空间选一组基并把所有选出的向量合在一起。它们共同无关：若它们的一个线性组合等于零，按特征值分组；每组要么为零要么是一个特征向量，不同特征值的命题迫使每组都消失。因此，一个矩阵最多拥有 $\sum_\lambda g(\lambda)$ 个线性无关的特征向量。在 $\mathbb C$ 上，代数重数之和为 $n$ 且对每个 $\lambda$ 都有 $g(\lambda)\le a(\lambda)$，这给出了一个清晰的准则：$\mathbf A$ 的特征向量跨越 $\mathbb C^n$ 当且仅当每个复数特征值 $\lambda$ 都有 $g(\lambda)=a(\lambda)$。

实矩阵要有一组*实*特征向量基，其全部特征值必须也是实数。$90^\circ$ 旋转 $\mathbf R_{90}=\left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$ 说明了为何这个额外要求必不可少：其特征值 $\pm i$ 各自满足 $g=a=1$，所以它有一个完整的复特征基，却没有任何实特征向量。

当特征值重复时，可对角化性可能彻底失败。最简单的反例是 :numref:`subsec_mdl-composition` 中的*剪切*（shear）：

$$
\mathbf{T} = \begin{pmatrix}
1 & 1 \\
0 & 1
\end{pmatrix}.
$$
:eqlabel:`eq_mdl-defective-shear`

其特征多项式为 $(1-\lambda)^2$，所以 $\lambda=1$ 的代数重数为 2。然而 $(\mathbf{T}-\mathbf{I})\mathbf{v}=\mathbf 0$ 变为 $\left(\begin{smallmatrix}0&1\\0&0\end{smallmatrix}\right)\mathbf v=\mathbf 0$，这迫使 $v_2=0$。特征空间仅为 $(1,0)$ 张成的直线，所以几何重数为 1。没有特征基，剪切不可对角化。对任何存在特征值使得 $g(\lambda)<a(\lambda)$ 的矩阵，称为 *不完备*（defective）。:numref:`fig_mdl-la-defective-shear` 将这种不足显现出来：剪切将每条水平线按其高度横向滑动，使水平轴成为通过原点且保持方向的唯一直线。（相比之下，一个具有重复特征值 $\lambda$ 的可对角化 $2\times2$ 矩阵必须是 $\lambda\mathbf I$，它保持每个方向。）

![作用于平面的不完备剪切。每条水平线按其高度向右滑动等量，使网格倾斜，而 $x$ 轴（绿色）映射到自身：$\mathbf{T}\mathbf{e}_1=\mathbf{e}_1$ 是唯一的特征方向，$\lambda=1$。另一个基向量获得一个水平分量，$\mathbf{T}\mathbf{e}_2=(1,1)$，因此没有第二个方向被保留：几何重数 1 对 代数重数 2。](../img/mdl-la-defective-shear.svg)
:label:`fig_mdl-la-defective-shear`

迭代剪切展示了不完备性如何改变矩阵幂的行为：$\mathbf T^k=\left(\begin{smallmatrix}1&k\\0&1\end{smallmatrix}\right)$，所以 $\mathbf T^k\mathbf e_2=(k,1)$ 无界增长，尽管唯一的特征值是 1。没有纯特征展开能产生那个线性因子 $k$。下一小节解释它来自何处。

### 乔尔当标准型
:label:`subsec_mdl-jordan`

当几何重数不足时，不存在特征基。何种结构取而代之？在本书后续内容中，一个后果最为重要：不完备特征值将 $\lambda^k$ 乘以 $k$ 的一个多项式。在复数域，每个方阵都相似于由 *Jordan 块*（Jordan blocks）构成的块对角矩阵

$$
\mathbf{J}_m(\lambda) =
\begin{pmatrix}
\lambda & 1      &        &        \\
        & \lambda& \ddots &        \\
        &        & \ddots & 1      \\
        &        &        & \lambda
\end{pmatrix},
$$

这些是 $m\times m$ 的块，对角线上带单个特征值 $\lambda$，紧邻其上的超对角线上带 1。此分解称为 *乔尔当标准型*（Jordan normal form）:cite:`Horn.Johnson.2012`，我们无证明地使用它。由 :eqref:`eq_mdl-similar-charpoly`，它与原矩阵有相同的特征值。

每个 Jordan 块恰提供一个特征向量，即其第一个基向量。因此，$\lambda$ 的几何重数等于承载 $\lambda$ 的块的数量，而其代数重数等于块尺寸之和。特别地，矩阵可对角化当且仅当每个 Jordan 块尺寸为 $1\times1$。:eqref:`eq_mdl-defective-shear` 中的剪切 $\mathbf T$ 是单个块 $\mathbf{J}_2(1)$。

反复作用下，Jordan 块不仅仅是缩放。写 $\mathbf{J}_m(\lambda)=\lambda\mathbf{I}+\mathbf{N}$，其中 $\mathbf N$ 在对角线正上方带 1、其余为 0。几何上，$\mathbf N$ 作为一个移位，将每个基向量送至前一个，所以 $\mathbf N^m=\mathbf 0$（任何某幂消失的矩阵称为*幂零*（nilpotent））。由于 $\mathbf I$ 与 $\mathbf N$ 交换，我们可用二项式定理展开幂。对 $m=2$，除前两项外的每一项都含 $\mathbf{N}^2=\mathbf 0$，余下

$$
\mathbf{J}_2(\lambda)^k = (\lambda\mathbf{I}+\mathbf{N})^k
  = \lambda^k\mathbf{I} + k\lambda^{k-1}\mathbf{N}.
$$

从长远看，特征值仍决定增长与衰减，但现在被乘以 $k$ 的一个多项式（$m\times m$ 块中次数为 $m-1$）。当 $|\lambda|=1$ 时（如剪切），迭代呈线性漂移。当 $|\lambda|$ 略小于 1 时，会发生更令人惊讶的情况：右上角项 $k\lambda^{k-1}$ 初期增长，在 $k\approx-1/\log|\lambda|$ 附近达到峰值，然后才衰减到零。对 $\lambda=0.99$，峰值在 $k\approx100$ 附近，项达到 $100\cdot0.99^{99}\approx37$。让我们数值上检验此预测。

```{.python .input #mdl-eigendecomposition-jordan-power}
J = np.array([[0.99, 1.], [0., 0.99]])   # the Jordan block J_2(0.99)
for k in [1, 50, 100, 200, 800]:
    Jk = np.linalg.matrix_power(J, k)
    pred = k * 0.99 ** (k - 1)   # predicted corner entry, k * lambda^(k-1)
    print(f'k = {k:3d}   ||J^k|| = {np.linalg.norm(Jk, 2):8.3f}   '
          f'k * 0.99^(k-1) = {pred:8.3f}')
```

$\mathbf J$ 的每个特征值都是 0.99，但其幂的范数在 $k=100$ 时上升到约 37，在 $k=200$ 时仍为 27，之后指数因子 $0.99^k$ 才最终占主导。仅靠特征值无法预警这种暂态增长，我们将在 :numref:`subsec_mdl-transient-growth` 中再讨论这一现象。

Jordan 块是实矩阵缺乏实特征基的一种方式：它只是特征向量太少。第二种方式在性质上截然不同。一个实矩阵在一个平面内可能没有任何实特征向量，因为它*旋转*该平面。

### 复特征值
:label:`subsec_mdl-complex-rotation`

考虑按角度 $\theta$ 作平面旋转（:numref:`subsec_mdl-orthogonal-matrices`），

$$
\mathbf{R}_\theta = \begin{pmatrix}\cos\theta & -\sin\theta\\
                            \sin\theta & \phantom{-}\cos\theta\end{pmatrix}.
$$

只要 $\theta$ 不是 $\pi$ 的整数倍，$\mathbf R_\theta$ 就会转动每个非零实向量，不留任何实特征向量。其特征多项式 $\lambda^2-2\cos\theta\,\lambda+1$ 有共轭复根 $\lambda=\cos\theta\pm i\sin\theta=e^{\pm i\theta}$。这里模长 $|\lambda|=1$ 反映 $\mathbf R_\theta$ 保持长度，而幅角 $\pm\theta$ 记录旋转角。

现在看本章的运行中的 $2\times2$ 矩阵，其条目中没有明显的旋转：

$$
\mathbf A=\begin{pmatrix}1&2\\-1&3\end{pmatrix},
\qquad \operatorname{tr}\mathbf A=4,\quad \det\mathbf A=5 .
$$

其特征多项式为 $\lambda^2-4\lambda+5$，根为 $\lambda=2\pm i=\sqrt5\,e^{\pm i\theta}$，其中 $\theta=\arctan\tfrac12\approx26.6^\circ$。为找到 $2+i$ 的特征向量，读取 $\mathbf A-(2+i)\mathbf I$ 的第二行，得 $-w_1+(1-i)w_2=0$。令 $w_2=1$ 得

$$
\mathbf w=\begin{pmatrix}1-i\\1\end{pmatrix}
=\underbrace{\begin{pmatrix}1\\1\end{pmatrix}}_{\mathbf u}
+i\underbrace{\begin{pmatrix}-1\\0\end{pmatrix}}_{\mathbf v}.
$$

旋转藏在哪里？取任何带复特征对 $\mathbf{A}\mathbf{w}=\lambda\mathbf{w}$（$\lambda=a+ib$，$b\neq0$）的实矩阵 $\mathbf A$，将特征向量拆为实部与虚部，$\mathbf{w}=\mathbf{u}+i\mathbf{v}$。展开 $\mathbf{A}(\mathbf{u}+i\mathbf{v})=(a+ib)(\mathbf{u}+i\mathbf{v})$ 并分别比较实部与虚部，得

$$
\mathbf{A}\mathbf{u} = a\mathbf{u} - b\mathbf{v},
\qquad
\mathbf{A}\mathbf{v} = b\mathbf{u} + a\mathbf{v}.
$$

两个像都留在 $\operatorname{span}\{\mathbf{u},\mathbf{v}\}$ 内，所以该子空间在 $\mathbf A$ 下不变。而且，它是一个真正的二维平面。若 $\mathbf u$ 与 $\mathbf v$ 线性相关，它们的张成将是一条直线（非零，因为 $\mathbf w\neq\mathbf 0$），被自身映射，$\mathbf A$ 在其上按某个实标量 $\mu$ 乘法作用。这将迫使 $\mathbf A\mathbf w=\mu\mathbf w$，使 $\lambda=\mu$ 为实数，与 $b\neq0$ 矛盾。将 $\mathbf v$ 与 $\mathbf u$ 作为 $\mathbf B=[\mathbf{v}\;\;\mathbf{u}]$ 的列，把两个等式转为 $\mathbf{A}\mathbf{B}=\mathbf{B}\left(\begin{smallmatrix}a & -b\\ b & \phantom{-}a\end{smallmatrix}\right)$，或等价地，

$$
\mathbf{B}^{-1}\mathbf{A}\mathbf{B}
= \begin{pmatrix} a & -b\\ b & \phantom{-}a \end{pmatrix}
= \underbrace{\sqrt{a^2+b^2}}_{r}\,
  \begin{pmatrix} \cos\theta & -\sin\theta\\ \sin\theta & \phantom{-}\cos\theta \end{pmatrix},
\qquad \theta=\arg(a+ib).
$$
:eqlabel:`eq_mdl-rotation-scaling-block`

在其不变平面的基底 $(\mathbf v,\mathbf u)$ 中，$\mathbf A$ 作为一个旋转–缩放块 $r\mathbf R_\theta$ 作用：按模长 $r$ 缩放，按幅角 $\theta$ 旋转。由于推导仅用了 $\mathbf A\mathbf w=\lambda\mathbf w$，该块独立于 $\mathbf w$ 如何缩放或相位旋转。此联系也可逆：若把 $(x,y)\in\mathbb{R}^2$ 识别为复数 $x+iy$，则该块将 $(x,y)$ 映射到 $(ax-by,\,bx+ay)$，即复数乘以 $a+ib$。

对本章的运行矩阵 $\mathbf A$，我们有 $\mathbf B=\left(\begin{smallmatrix}-1&1\\0&1\end{smallmatrix}\right)$ 且 $\mathbf B^{-1}\mathbf A\mathbf B=\left(\begin{smallmatrix}2&-1\\1&2\end{smallmatrix}\right)$，按 $\sqrt5$ 缩放并按 $26.6^\circ$ 旋转。人们可能期望每步都按 $\sqrt5\approx2.24$ 的因子拉长向量。让我们从 `eig` 返回的特征向量计算该块，并跟踪迭代 $\mathbf A^k(1,0)$ 的实际长度。

```{.python .input #mdl-eigendecomposition-complex-eigenvalues-are-rotations-1}
A = np.array([[1., 2.], [-1., 3.]])
lam, V = np.linalg.eig(A)
j = np.argmax(lam.imag)                  # the eigenvalue a + ib with b > 0
r, theta = np.abs(lam[j]), np.angle(lam[j])
u, v = V[:, j].real, V[:, j].imag
B = np.column_stack([v, u])              # basis (v, u) of the invariant plane
print(f'lambda = {lam[j]:.4f}   r = {r:.4f}   theta = {theta:.4f}')
print('B^-1 A B =\n', np.round(np.linalg.inv(B) @ A @ B, 4))
xs = [np.array([1., 0.])]
for _ in range(8):
    xs.append(A @ xs[-1])
norms = np.linalg.norm(xs, axis=1)
print('norm ratios:', np.round(norms[1:] / norms[:-1], 2))
x20 = np.linalg.matrix_power(A, 20) @ np.array([1., 0.])
print(f'average rate ||A^20 x||^(1/20) = {np.linalg.norm(x20) ** (1 / 20):.3f}')
```

无论 `eig` 选哪个特征向量，得到的块都是 $\left(\begin{smallmatrix}2&-1\\1&2\end{smallmatrix}\right)$。然而，向量长度并非每步都按 $2.24$ 的稳定因子增长。沿轨迹 $(1,0)\to(1,-1)\to(-1,-4)\to(-9,-11)\to(-31,-24)$，每步范数比在约 1.4 到 3.5 之间摆动。原因在于，缩放仅在非标准正交坐标 $(\mathbf v,\mathbf u)$ 中是均匀的。回到标准坐标，迭代沿拉长的椭圆螺旋向外，大约每 $2\pi/\theta\approx13.6$ 步完成一圈。只有长期几何平均 $\|\mathbf A^k\mathbf x\|^{1/k}$ 落在 $\sqrt5$（到 $k=20$ 时达 2.25）。运动只有在矩阵是*正规*（normal）时，在标准坐标中才是刚性旋转与均匀缩放；我们将在 :numref:`subsec_mdl-normal-matrices` 定义该性质。

至多经过一个实基变换，每个实方阵都由我们现在发现的三种基本行为（单独或组合）构成：沿直线伸展、Jordan 块内的剪切、以及平面内的旋转–缩放。此分解称为 *实 Jordan 标准型*（real Jordan form）:cite:`Horn.Johnson.2012`。

## 对称矩阵与二次型

### 谱定理
:label:`subsec_mdl-spectral-theorem`

哪些矩阵保证有一个实正交特征基？对称性消除了我们刚刚遇到的两种障碍：它排除复特征值以及特征向量不足。:numref:`sec_linear-algebra` 中的对称矩阵 $\mathbf S$ 说明了情况。其单位特征向量 $(1,1)/\sqrt2$ 和 $(1,-1)/\sqrt2$ 互相垂直，给出

$$
\mathbf S=\begin{pmatrix}2&1\\1&2\end{pmatrix}
=\underbrace{\frac1{\sqrt2}\begin{pmatrix}1&1\\1&-1\end{pmatrix}}_{\mathbf V}
\begin{pmatrix}3&0\\0&1\end{pmatrix}
\underbrace{\frac1{\sqrt2}\begin{pmatrix}1&1\\1&-1\end{pmatrix}}_{\mathbf V^\top}.
$$

由于特征向量矩阵 $\mathbf V$ 是正交的（$\mathbf V^\top\mathbf V=\mathbf I$），其逆仅是其转置。谱定理保证这对*每个*实对称矩阵成立。这是本章的核心定理：正定性、Rayleigh 商，以及 :numref:`sec_mdl-svd-low-rank` 的全部内容都建立在其上。

**定理（谱定理）。** *每个实对称矩阵 $\mathbf A$ 都有实特征值和一组实正交特征基。等价地，*

$$
\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top ,
$$
:eqlabel:`eq_mdl-spectral`

*其中 $\boldsymbol{\Lambda}=\operatorname{diag}(\lambda_1,\ldots,\lambda_n)$ 为实数，$\mathbf V$ 为正交矩阵。*

我们分三步证明：第一，每个特征值都是实数；第二，不同特征值的特征向量正交；第三，总存在一个完整的正交特征基。对复向量，我们使用 Hermitian 内积 $\langle\mathbf x,\mathbf y\rangle=\mathbf x^*\mathbf y$，其中 $\mathbf x^*$ 是共轭转置（在实向量上退化为普通点积）。我们借用的唯一外部事实是特征多项式至少有一个复根（代数基本定理），保证在 $\mathbb C$ 上至少存在一对特征对。部分 (i) 和 (ii) 各只需两行；真正的工作在部分 (iii)。

**证明，部分 (i)：特征值为实数。** 假 $\mathbf{A}\mathbf{v}=\lambda\mathbf{v}$ 且 $\mathbf{v}\neq\mathbf 0$，暂时允许复数项。由于 $\mathbf A$ 是实对称矩阵，$\mathbf A^*=\mathbf A^\top=\mathbf A$，故

$$
\lambda\,\mathbf{v}^*\mathbf{v}
   = \mathbf{v}^*\mathbf{A}\mathbf{v}
   = (\mathbf{A}\mathbf{v})^*\mathbf{v}
   = \bar\lambda\,\mathbf{v}^*\mathbf{v}.
$$

由于 $\mathbf{v}^*\mathbf{v}=\|\mathbf v\|^2>0$，我们可两边除以它得到 $\lambda=\bar\lambda$：特征值必须是实数。其特征向量也可选为实向量，因为它求解的是实齐次系统 $(\mathbf A-\lambda\mathbf I)\mathbf v=\mathbf 0$。$\blacksquare$

**证明，部分 (ii)：不同特征值的特征向量正交。** 令 $\mathbf{A}\mathbf{u}=\lambda\mathbf{u}$ 且 $\mathbf{A}\mathbf{v}=\mu\mathbf{v}$，$\lambda\neq\mu$，两个特征值和特征向量均由部分 (i) 为实数。利用 $\mathbf{A}=\mathbf{A}^\top$ 将 $\mathbf A$ 移过内积，

$$
\lambda\langle\mathbf{u},\mathbf{v}\rangle
  = \langle\mathbf{A}\mathbf{u},\mathbf{v}\rangle
  = \langle\mathbf{u},\mathbf{A}\mathbf{v}\rangle
  = \mu\langle\mathbf{u},\mathbf{v}\rangle.
$$

故 $(\lambda-\mu)\langle\mathbf{u},\mathbf{v}\rangle=0$。因为 $\lambda\neq\mu$，必有 $\langle\mathbf{u},\mathbf{v}\rangle=0$。$\blacksquare$

**证明，部分 (iii)：一个正交特征基。** 我们对 $n$ 归纳；$n=1$ 时结论立即成立。对 $n>1$，部分 (i) 提供一个实特征对 $(\lambda_1,\mathbf{v}_1)$，$\|\mathbf{v}_1\|=1$。考虑 $(n-1)$ 维正交补 $U=\mathbf{v}_1^{\perp}$。对称性保证 $\mathbf A$ 将 $U$ 映回自身：对任何 $\mathbf{x}\in U$，

$$
\langle\mathbf{A}\mathbf{x},\mathbf{v}_1\rangle
  = \langle\mathbf{x},\mathbf{A}\mathbf{v}_1\rangle
  = \lambda_1\langle\mathbf{x},\mathbf{v}_1\rangle = 0 .
$$

选 $U$ 的一组正交基并将其向量作为 $\mathbf Q\in\mathbb R^{n\times(n-1)}$ 的列。因为 $\mathbf A\mathbf Q$ 的每列都在 $U$ 中，可写 $\mathbf A\mathbf Q=\mathbf Q\mathbf C$，其中 $\mathbf C=\mathbf Q^\top\mathbf A\mathbf Q$ 表示 $\mathbf A$ 限制到 $U$。注意 $\mathbf C$ 是对称的，$\mathbf C^\top=\mathbf Q^\top\mathbf A^\top\mathbf Q=\mathbf C$，大小为 $(n-1)\times(n-1)$。由归纳假设，$\mathbf C=\mathbf V'\boldsymbol\Lambda'\mathbf V'^\top$，$\mathbf V'$ 为正交矩阵。现在看 $\mathbf Q\mathbf V'$ 的列：它们正交，因为 $(\mathbf Q\mathbf V')^\top\mathbf Q\mathbf V'=\mathbf V'^\top\mathbf V'=\mathbf I$；它们位于 $U$，所以与 $\mathbf v_1$ 正交；而且它们是 $\mathbf A$ 的特征向量，因为 $\mathbf A\mathbf Q\mathbf V'=\mathbf Q\mathbf C\mathbf V'=\mathbf Q\mathbf V'\boldsymbol\Lambda'$。将它们追加到 $\mathbf v_1$ 得到正交矩阵 $\mathbf V=[\mathbf v_1\;\mathbf Q\mathbf V']$，满足 $\mathbf A\mathbf V=\mathbf V\boldsymbol\Lambda$。$\blacksquare$

从几何上看，:eqref:`eq_mdl-spectral` 将任意对称线性映射分解为三个清晰动作。首先，$\mathbf V^\top$ 将正交特征向量与坐标轴对齐——一个纯旋转，可能伴随反射（对上述 $\mathbf S$，$\det\mathbf V=-1$）。接着，$\boldsymbol\Lambda$ 按特征值缩放每个坐标轴。最后，$\mathbf V$ 将轴转回。这证明了 :numref:`fig_mdl-la-eig-ellipse` 左侧面板对 $\mathbf S$ 的说明，现在对每个对称矩阵成立。

每个矩阵 $\mathbf A$（矩形或方阵）都产生一个对称矩阵 $\mathbf A^\top\mathbf A$。其二次型 $\mathbf x^\top\mathbf A^\top\mathbf A\mathbf x=\|\mathbf A\mathbf x\|^2$ 永不为负——一种我们将命名、测试并利用的性质。

### 正定性
:label:`subsec_mdl-psd`

二次型 $\mathbf{x}^\top\mathbf{A}\mathbf{x}$ 可能变为负数吗？这个问题单独决定：损失曲面的临界点是否为极小值，矩阵是否为有效协方差，以及最小二乘问题是否有唯一解。对称矩阵 $\mathbf A$ 若对所有 $\mathbf x$ 都 $\mathbf{x}^\top\mathbf{A}\mathbf{x}\ge0$，称为 *正半定*（positive semidefinite, PSD），记作 $\mathbf{A}\succeq0$；若对每个非零 $\mathbf x$ 都严格大于 0，称为 *正定*（positive definite, PD），记作 $\mathbf{A}\succ0$。例如，$\mathbf x^\top\mathbf S\mathbf x=2x_1^2+2x_1x_2+2x_2^2=x_1^2+x_2^2+(x_1+x_2)^2$ 在 $\mathbf x\neq\mathbf 0$ 时严格为正，所以 $\mathbf S\succ0$，而 $\left(\begin{smallmatrix}1&0\\0&-1\end{smallmatrix}\right)$ 既非 PD 也非 PSD，因为 $\mathbf e_2$ 给出 $-1$。手工配方在高维中很快变得不切实际，但特征值为任何对称矩阵清晰地解决了这个问题。

**命题（由特征值判定正定性）。** *对对称 $\mathbf A*，

$$
\mathbf{A}\succeq0 \iff \lambda_i\ge0\ \textrm{for all } i,
\qquad
\mathbf{A}\succ0 \iff \lambda_i>0\ \textrm{for all } i .
$$

**证明。** 应用谱定理写出 $\mathbf{A}=\mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$，并切换到特征向量坐标 $\mathbf{y}=\mathbf{V}^\top\mathbf{x}$——一个保持长度的正交基变换。则

$$
\mathbf{x}^\top\mathbf{A}\mathbf{x}
  = \mathbf{x}^\top\mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top\mathbf{x}
  = \mathbf{y}^\top\boldsymbol{\Lambda}\mathbf{y}
  = \sum_{i=1}^{n}\lambda_i\,y_i^2
  = \sum_{i=1}^{n}\lambda_i\,(\mathbf{v}_i^\top\mathbf{x})^2 .
$$
:eqlabel:`eq_mdl-quadform`

在特征向量坐标中，二次形简单地是权为特征值的平方加权和。若每个 $\lambda_i\ge0$，该和显然非负。反之，代入 $\mathbf{x}=\mathbf{v}_j$ 得 $\mathbf y=\mathbf e_j$ 且 $\mathbf{v}_j^\top\mathbf{A}\mathbf{v}_j=\lambda_j$，迫使 $\lambda_j\ge0$。正定情况由同一论证（取严格不等式）得出，因为 $\mathbf x\neq\mathbf 0$ 时 $\mathbf y\neq\mathbf 0$。$\blacksquare$

用 $\mathbf x=\mathbf e_1$ 在 $\mathbf S$ 上检验 :eqref:`eq_mdl-quadform`：特征坐标为 $\mathbf y=\mathbf V^\top\mathbf e_1=(1/\sqrt2,1/\sqrt2)$，加权和给出 $3\cdot\tfrac12+1\cdot\tfrac12=2$，与 $\mathbf e_1^\top\mathbf S\mathbf e_1=s_{11}$ 一致。

三个后果解释了正定性在深度学习中的大多数出现：

* **正定意味着可逆。** 若 $\mathbf A\succ0$ 且 $\mathbf A\mathbf x=\mathbf 0$，则 $\mathbf x^\top\mathbf A\mathbf x=0$，迫使 $\mathbf x=\mathbf 0$。
* **Gram 矩阵与协方差矩阵是 PSD。** 对任意矩阵 $\mathbf X$，$\mathbf x^\top\mathbf X^\top\mathbf X\mathbf x=\|\mathbf X\mathbf x\|^2\ge0$，故 $\mathbf X^\top\mathbf X\succeq0$。当且仅当 $\mathbf X$ 满列秩时，它才是严格正定（即 $\mathbf X\mathbf x=\mathbf 0$ 意味着 $\mathbf x=\mathbf 0$）。由于中心化数据的样本协方差是除以样本数的 Gram 矩阵，它总是 PSD。
* **正定 Hessian 保证严格局部极小。** 假设 $f$ 二次连续可微，$\nabla f(\mathbf x^*)=\mathbf 0$，且其 Hessian $\nabla^2 f(\mathbf x^*)$（二阶偏导数组成的对称矩阵）为 PD。对任何小步 $\boldsymbol\delta$，二阶泰勒展开（:numref:`subsec_mdl-second-order-taylor`）为 $f(\mathbf x^*+\boldsymbol\delta)=f(\mathbf x^*)+\tfrac12\boldsymbol\delta^\top\nabla^2 f(\mathbf x^*)\boldsymbol\delta+o(\|\boldsymbol\delta\|^2)$。由 :eqref:`eq_mdl-quadform`，二次项至少为 $\tfrac12\lambda_{\min}\|\boldsymbol\delta\|^2>0$，所以 $\mathbf x^*$ 是严格局部极小。注意该条件是充分而非必要的：$f(x)=x^4$ 在 0 处有严格极小，尽管其二阶导数在该点为 0。

正定性也有快速的算法检验，即 *Cholesky 分解*（Cholesky factorization）：$\mathbf A\succ0$ 当且仅当 $\mathbf A=\mathbf L\mathbf L^\top$，其中 $\mathbf L$ 为对角元为正的下三角矩阵。一个方向立即成立：这样的 $\mathbf L$ 可逆，所以每个非零 $\mathbf x$ 都有 $\mathbf x^\top\mathbf A\mathbf x=\|\mathbf L^\top\mathbf x\|^2>0$。尝试 Cholesky 分解是检验正定性的标准数值方式，且比计算所有特征值便宜得多。顺便，同一因子 $\mathbf L$ 将独立标准高斯样本 $\mathbf z$ 转换为协方差为 $\mathbf L\mathbf L^\top=\mathbf A$ 的样本 $\mathbf L\mathbf z$。

几何上，特征值的符号决定曲面 $z=\mathbf{x}^\top\mathbf{A}\mathbf{x}$ 的形状（:numref:`fig_mdl-la-psd`）：所有特征值为正时为碗，任何零特征值方向上平坦时为槽，符号混合时为鞍。

![三个对角矩阵的二次型曲面 $z=\mathbf{x}^\top\mathbf{A}\mathbf{x}$ 其形状由特征值符号决定：所有 $\lambda_i>0$ 时为碗（正定），一个 $\lambda_i=0$ 时为槽（正半定），符号混合时为鞍（不定）。](../img/mdl-la-psd.svg)
:label:`fig_mdl-la-psd`

我们可以直接从 Gram 矩阵的特征值中看出秩条件。下面我们比较一个高矩阵 $\mathbf X$（其列独立，$\mathbf X^\top\mathbf X$ 应为 PD），与第二列是第一列两倍的矩阵（应产生一个带零特征值的 PSD 矩阵）。

```{.python .input #eigendecomposition-psd-gram}
X_full = np.array([[1., 0.], [1., 1.], [0., 1.], [2., 1.]])  # rank 2
X_dep = np.array([[1., 2.], [1., 2.], [0., 0.], [2., 4.]])   # col 2 = 2*col 1
for X, name in [(X_full, 'full column rank'), (X_dep, 'dependent columns')]:
    eigvals = np.linalg.eigvalsh(X.T @ X).round(4)
    eigvals[np.abs(eigvals) < 1e-9] = 0.0  # clean up tiny round-off / -0.0
    print(f'{name}: eigenvalues of X^T X = {eigvals}')
```

两个特征值都严格为正在满秩情况下。在列相关的情况下，一个特征值降至零：二次型在 $(2,-1)$ 方向消失，正是 $\mathbf X$ 映射到零的方向。

### Rayleigh 商
:label:`subsec_mdl-rayleigh`

恒等式 :eqref:`eq_mdl-quadform` 不仅用于判定符号：它将最大和最小特征值转化为优化问题的解。对对称矩阵 $\mathbf A$，定义 *Rayleigh 商*（Rayleigh quotient）

$$
R(\mathbf{x}) = \frac{\mathbf{x}^\top\mathbf{A}\mathbf{x}}{\mathbf{x}^\top\mathbf{x}},
\qquad \mathbf{x}\neq\mathbf 0 .
$$

这测量每单位平方长度的二次型，且当 $\mathbf x$ 是特征向量时，$R(\mathbf x)$ 等于其特征值。全小节中我们按签名值对特征值排序，$\lambda_1\ge\cdots\ge\lambda_n$，而非按幅值。

**命题（Rayleigh）。** *对对称 $\mathbf A*，特征值 $\lambda_1\ge\cdots\ge\lambda_n*，*

$$
\lambda_1 = \max_{\mathbf{x}\neq\mathbf 0} R(\mathbf{x}),
\qquad
\lambda_n = \min_{\mathbf{x}\neq\mathbf 0} R(\mathbf{x}),
$$

*最大值和最小值分别在对应的特征向量处取得。*

**证明。** 重新缩放 $\mathbf x$ 不改变 $R(\mathbf x)$，所以我们可只考虑单位向量。令 $\mathbf y=\mathbf V^\top\mathbf x$ 保持范数（$\|\mathbf y\|=\|\mathbf x\|=1$）并将 :eqref:`eq_mdl-quadform` 转为 $R(\mathbf x)=\sum_i\lambda_i y_i^2$。这是一个权为 $y_i^2$（非负且和为 1）的特征值加权平均。每个平均值介于最小值与最大值之间，所以 $\lambda_n\le R(\mathbf x)\le\lambda_1$。把所有权重放在单个坐标上，在 $\mathbf x=\mathbf v_1$ 或 $\mathbf x=\mathbf v_n$ 处达到两个边界。$\blacksquare$

对我们的运行对称矩阵 $\mathbf S$，这告诉我们 $R(\mathbf x)$ 取值于 $[1,3]$，沿 $45^\circ$ 的特征向量取峰值，沿 $135^\circ$ 的特征向量取最小值。每个中间方向按其特征坐标的平方比例混合特征值 1 和 3。

最大化子空间还能恢复所有中间特征值：*Courant--Fischer 定理*（Courant--Fischer theorem）指出
$\lambda_j=\max_{\dim U=j}\ \min_{\mathbf 0\neq\mathbf x\in U}R(\mathbf x)$，
即所有 $j$ 维子空间 $U$ 中能保证的最高 Rayleigh 商（练习 :exref:`ex_mdl-eigendecomposition-computed-eigenvalue-accuracy`d 带你完成证明）。

两个极端特征值的应用在本书中反复出现。首先，对任意矩阵 $\mathbf A$，$\mathbf A^\top\mathbf A$ 的最大 Rayleigh 商为
$\max_{\mathbf x\neq\mathbf 0}\|\mathbf A\mathbf x\|^2/\|\mathbf x\|^2$，即 $\mathbf A$ 能拉伸向量的最大因子的平方。其次，考虑对凸二次 $f(\mathbf x)=\tfrac12\mathbf x^\top\mathbf A\mathbf x$（$\mathbf A\succ0$）作梯度下降，其更新为
$\mathbf x\leftarrow(\mathbf I-\eta\mathbf A)\mathbf x$。由 :eqref:`eq_mdl-eig-power-expansion`，每个特征坐标每步都乘以 $1-\eta\lambda_i$，所以从任意起点收敛当且仅当对每个 $i$ 都 $|1-\eta\lambda_i|<1$——即 $0<\eta<2/\lambda_{\max}$。最大特征值因此限制了步长（它是 :numref:`sec_mdl-gradient-based-optimization` 中的光滑常数 $L$），而对 $\eta\le1/\lambda_{\max}$ 的步长，最小特征值决定最慢的收缩速率 $1-\eta\lambda_{\min}$。它们的比值 $\lambda_{\max}/\lambda_{\min}$ 是 $\mathbf A$ 的条件数，:numref:`subsec_mdl-condition-number` 将其推广到任意矩阵。

### 样本协方差与 Marchenko--Pastur 定律
:label:`subsec_mdl-sample-covariance-mp`

当我们寻找高维数据的结构时，我们会检查样本协方差矩阵的最大特征值。然而，为了判断哪些特征值是真正大的，我们首先需要一条基线：当数据完全没有结构时，特征值长什么样？假设我们在 $d$ 维中绘制 $n$ 个纯噪声样本，坐标独立且均值为 0、方差为 1（所以真协方差是 $\mathbf I$），并将它们堆为 $\mathbf X\in\mathbb R^{n\times d}$ 的行。样本协方差 $\mathbf C=\tfrac1n\mathbf X^\top\mathbf X$ 的特征值会聚集在 1 附近吗？对任何单位向量 $\mathbf w$，Rayleigh 商 $\mathbf w^\top\mathbf C\mathbf w$ 是数据投影到 $\mathbf w$ 上的样本方差。$\mathbf C$ 的极端特征值因此是最不变和最变方向上的样本方差——正是主成分分析将其解释为结构的量（:numref:`subsec_mdl-pca`）。

出人意料的是，它们并*不*聚集在 1 附近。令 $d,n\to\infty$ 同时保持*纵横比*（aspect ratio）$c=d/n\le1$ 不变。那么 $\mathbf C$ 的特征值直方图会收敛到一个确定密度，其支持区间为

$$
\bigl[(1-\sqrt c)^2,\ (1+\sqrt c)^2\bigr],
$$

这被称为 *Marchenko--Pastur 量块*（Marchenko--Pastur bulk）:cite:`Marchenko.Pastur.1967`，且只要噪声有四阶矩，极端特征值就会收敛到其边缘。当 $c>1$ 时，矩阵 $\mathbf C$ 的秩最多为 $n<d$，所以至少 $d-n$ 个特征值恒为零，其余落在量块内。即使每维四个样本（$c=1/4$），纯噪声特征值也会展开到整个 $[0.25,2.25]$：最嘈杂随机方向上的样本方差超过真方差两倍，而最安静方向上仅为四分之一。在 $n=4000$ 且 $d=1000$ 时，这个渐近极限已非常准确。让我们测试一下。

```{.python .input #mdl-eigendecomposition-sample-covariance-and-the-marchenko-pastur-law}
n, d = 4000, 1000                       # aspect ratio c = d / n = 1/4
X = np.random.randn(n, d)               # pure noise: true covariance I
ev = np.linalg.eigvalsh(X.T @ X / n)
c = d / n
print(f'eigenvalues of C: min {ev.min():.3f}, max {ev.max():.3f}')
print(f'Marchenko-Pastur edges: {(1 - c ** 0.5) ** 2:.3f}, '
      f'{(1 + c ** 0.5) ** 2:.3f}')
```

每次运行中，最小和最大特征值都落在预测边缘 $0.25$ 和 $2.25$ 以内几百分点内。落入这个量块的任何特征值都无法与纯噪声区分；只有明显高于量块上边缘的特征值才提供真结构的证据。练习 :exref:`ex_mdl-eigendecomposition-spiked-covariance` 探讨信号必须有多强才能使其特征值逃离量块。

全节中我们视两件事为理所当然：我们能实际计算矩阵的特征值，并且这些特征值在几步后和许多步后一样告诉我们矩阵的幂做什么。对大矩阵和远离对称的矩阵，这两个假设都不安全。:numref:`sec_mdl-spectra-in-practice` 将承担这两者。

## 总结

在特征向量坐标中，可对角化矩阵表现为一组标量，$\mathbf A^k\mathbf x=\sum_i c_i\lambda_i^k\mathbf v_i$，解释了马尔可夫链、深度线性网络以及二次目标上的梯度下降中的重复应用。在 $\mathbb C$ 上，当且仅当每个特征值的几何重数等于其代数重数时，才存在一个完整的特征基；否则 Jordan 块会引入 $k$ 的多项式因子并可能导致暂态增长，而复共轭对则对应于不变平面中的旋转与缩放。实对称矩阵避免这两个陷阱：它们总是有实特征值和一组正交特征基。其二次型成为平方的加权和，因此特征值的符号决定正定性，而极端特征值是 Rayleigh 商的极值。最后，纯噪声样本协方差的特征值扩散于 Marchenko--Pastur 区间，意味着只有高于量块上边缘的特征值才能发出真结构的信号。

## 练习

1. **迹、行列式与正定性。** 恒等式 :eqref:`eq_mdl-det-eig` 和 :eqref:`eq_mdl-tr-eig` 通过其和与积固定 $2\times2$ 矩阵的两个特征值。
   1. 不形成特征多项式，仅从迹与行列式中找出 $\left(\begin{smallmatrix}4&1\\1&4\end{smallmatrix}\right)$ 的特征值，然后找出其特征向量。对迹为 $5/4$、行列式为 $1/4$ 的冲浪者矩阵 $\mathbf P$ 也做同样的事。
   1. 证明对称 $2\times2$ 矩阵正定当且仅当其迹和行列式均为正。迹与行列式的什么符号条件刻画正半定性？
   1. 每个矩阵 $\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$、$\left(\begin{smallmatrix}1&2\\2&1\end{smallmatrix}\right)$、$\left(\begin{smallmatrix}1&1\\1&1\end{smallmatrix}\right)$ 都是二次 $f(\mathbf{x})=\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ 在其临界点 $\mathbf{0}$ 的 Hessian。用 (b) 判断每个 $f$ 的原点是严格极小值、非严格极小值，还是鞍点。对于鞍点，给出一个 $f$ 降低的方向。
   1. 证明 $\left(\begin{smallmatrix}a&b\\b&c\end{smallmatrix}\right)$ 的 Cholesky 因子 $\mathbf L$ 有对角元 $\sqrt a$ 与 $\sqrt{(ac-b^2)/a}$。为什么存在带正对角元因子的条件与 (b) 的测试相一致？
   :exlabel:`ex_mdl-eigendecomposition-trace-determinant`

1. **秩与零特征值。** 本节表明，可对角化矩阵的秩等于其非零特征值的数量（按重数计）。
   1. 找出 $\mathbf{N}=\left(\begin{smallmatrix}0&1\\0&0\end{smallmatrix}\right)$ 的秩与特征值。对 $\mathbf N$ 来说，对可对角化矩阵的论证中哪一步会失败？
   1. 设 $g_0$ 为 $n\times n$ 矩阵 $\mathbf A$ 特征值 0 的几何重数，当 0 不是特征值时 $g_0=0$。证明对每个方阵 $\operatorname{rank}\mathbf A=n-g_0$。得出：秩至少为非零特征值的代数重数之和，当且仅当特征值 0 不是不完备时取等号。
   1. 矩阵的 *奇异值*（singular values）为 $\sigma_i=\sqrt{\lambda_i(\mathbf{A}^\top\mathbf{A})}$，即 PSD 矩阵 $\mathbf A^\top\mathbf A$ 特征值的平方根。找出 $\mathbf N$ 与 Jordan 块 $\mathbf{J}_m(0)$（:numref:`subsec_mdl-jordan`）的奇异值。将非零奇异值的数量与秩及非零特征值的数量进行比较。
   :exlabel:`ex_mdl-eigendecomposition-rank-zero-eigenvalues`

1. **中心矩阵。** 令 $\mathbf{1}\in\mathbb{R}^n$ 为全一向量，$\mathbf{H}=\mathbf{I}-\tfrac1n\mathbf{1}\mathbf{1}^\top$。
   1. 证明 $n\mathbf{I}-\mathbf{1}\mathbf{1}^\top$ 是正半定的，将 $\mathbf{x}^\top(n\mathbf{I}-\mathbf{1}\mathbf{1}^\top)\mathbf{x}$ 写成差值 $x_i-x_j$ 的平方和。然后找出 $n\mathbf{I}-\mathbf{1}\mathbf{1}^\top$ 的全部特征值及其特征向量。
   1. 证明 $\mathbf H$ 是对称的且 $\mathbf H^2=\mathbf H$，并由 (a) 推导其特征值与秩。
   1. 令 $\mathbf X\in\mathbb R^{n\times d}$ 的行为 $n$ 个样本。从每行减去样本均值得到 $\mathbf H\mathbf X$，因此样本协方差是 $\mathbf C=\tfrac1n\mathbf X^\top\mathbf H\mathbf X$。证明 $\mathbf C\succeq0$ 且 $\operatorname{rank}\mathbf C\le n-1$。计算 $512$ 维嵌入、由 $256$ 个样本的小批量计算的样本协方差至少有多少个零特征值？这是 :numref:`subsec_mdl-sample-covariance-mp` 中 $c=d/n>1$ 的情况。它排除了对 $\mathbf C$ 的哪些操作？

   *改编自 Gilbert Strang 的 [MIT 18.065 问题集](https://ocw.mit.edu/courses/18-065-matrix-methods-in-data-analysis-signal-processing-and-machine-learning-spring-2018/cd4c57b7e61b8ca9fdd3511a30aca052_MIT18_065S18PSets.pdf)，第 13 讲问题 4。*
   :exlabel:`ex_mdl-eigendecomposition-centering-matrix`

1. [code] **计算特征值的精度。** ● `np.linalg.eigvals` 背后的算法是后向稳定的：它返回矩阵 $\mathbf A+\mathbf E$ 的精确特征值，其中 $\|\mathbf E\|_2$ 的数量级为 $\epsilon_{\textrm{mach}}\|\mathbf A\|_2$，双精度中 $\epsilon_{\textrm{mach}}\approx2.2\times10^{-16}$ :cite:`Golub.Van-Loan.1996`。微小扰动可使不完备特征值按 $\varepsilon$ 的分次幂移动。
   1. 令 $\mathbf e_1,\ldots,\mathbf e_m$ 为标准基向量。证明 $\mathbf J_m(\lambda)+\varepsilon\,\mathbf e_m\mathbf e_1^\top$（在 Jordan 块左下角放置 $\varepsilon$）的特征值为 $\lambda+\varepsilon^{1/m}\omega$，其中 $\omega$ 遍历 $m$ 次单位根。
   1. 对 $m=1,\ldots,4$，由高斯矩阵的 QR 分解得到的正交 $\mathbf Q$ 构造 $\mathbf Q\mathbf J_m(2)\mathbf Q^\top$，并在 20 次抽样中记录 $\max_i|\hat\lambda_i-2|$ 的中位数，与 $\epsilon_{\textrm{mach}}^{1/m}$ 比较。对称矩阵 $\mathbf Q(2\mathbf I)\mathbf Q^\top$ 也重复一次。
   1. 令 $\mathbf A$ 与 $\mathbf E$ 为对称矩阵。利用 :numref:`subsec_mdl-rayleigh` 的 Rayleigh 命题，证明 $\lambda_{\max}(\mathbf A+\mathbf E)\le\lambda_{\max}(\mathbf A)+\|\mathbf E\|_2$ 与 $\lambda_{\min}(\mathbf A+\mathbf E)\ge\lambda_{\min}(\mathbf A)-\|\mathbf E\|_2$。这如何解释 (b) 中对称结果？
   1. 证明对称 $\mathbf A$（$\lambda_1\ge\cdots\ge\lambda_n$）的 Courant--Fischer 定理 $\lambda_j=\max_{\dim U=j}\ \min_{\mathbf 0\neq\mathbf x\in U}R(\mathbf x)$。对上界，将 $U$ 与维度为 $n-j+1$ 的 $\operatorname{span}(\mathbf v_j,\ldots,\mathbf v_n)$ 相交，交集至少是一条直线；对下界取 $U=\operatorname{span}(\mathbf v_1,\ldots,\mathbf v_j)$。由此推导 Weyl 不等式 $|\lambda_j(\mathbf A+\mathbf E)-\lambda_j(\mathbf A)|\le\|\mathbf E\|_2$ 对每个 $j$ 成立，将 (c) 扩展到所有特征值。
   :exlabel:`ex_mdl-eigendecomposition-computed-eigenvalue-accuracy`

1. [code] **量块之上的峰值。** ● :numref:`subsec_mdl-sample-covariance-mp` 将 Marchenko--Pastur 量块视为纯噪声特征值的范围。假设数据包含一个真方向：$n$ 个样本的坐标独立且为方差 1 的高斯分布，除第一个坐标外，其方差为 $1+\beta$。对 $n\to\infty$ 且 $c=d/n$ 固定，:citet:`Baik.Silverstein.2006` 表明 $\mathbf C=\tfrac1n\mathbf X^\top\mathbf X$ 的最大特征值收敛到

   $$
   \lambda_{\max}\to\begin{cases}(1+\sqrt c)^2, & \beta\le\sqrt c,\\
   (1+\beta)\left(1+c/\beta\right), & \beta>\sqrt c.\end{cases}
   $$

   1. 对 $n=2000$ 与 $d=500$，对 $\beta\in\{0,0.3,0.5,0.7,1,2\}$ 计算 $\mathbf C$ 的最大特征值，取五次抽样的平均值，并与预测比较。
   1. 修正 $d=500$ 与 $\beta=0.4$。用公式找出最大特征值逃离量块所需的样本量 $n$。随后将样本量提升至 $n\in\{500,1000,2000,4000,8000\}$，并将最大特征值与量块边缘、预测值以及同 $n$ 下 $\beta=0$ 的最大特征值进行比较。为什么在 $n=4000$ 时分离难以看清？
   1. 一位实践者保留超过量块边缘的主成分。在 $c=1/4$ 时，方向的方差必须有多大才会被保留？要检测出方差比其他方向高 $10\%$ 的方向，需要每维多少个样本？
   :exlabel:`ex_mdl-eigendecomposition-spiked-covariance`

:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/411)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/1086)
:end_tab:

:begin_tab:`tensorflow`
[Discussions](https://d2l.discourse.group/t/1087)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/1087)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §33.3]{.kicker}

Eigendecompositions<br>**eigenvectors · diagonalization & matrix powers · defective & complex spectra · spectral theorem · quadratic forms**
:::
:::

::: {.slide title="Repeated Matrix Application: Where Does P⁵⁰ Land?"}
[Motivation]{.kicker}

::: {.cols .vc}
::: {.col}
- **Iterated Linear Maps in ML:** Deep linear networks apply $\mathbf{W}^{50}\mathbf{x}$, gradient descent on a quadratic updates errors by $(\mathbf{I} - \eta\mathbf{H})^k$, and Markov chains iterate transition matrices $\mathbf{p}_{k+1} = \mathbf{P}\mathbf{p}_k$.
- **A Two-Page Random Surfer:** From page 1, click to page 1 or 2 with probability $1/2$ each; from page 2, return to 1 with probability $1/4$ or stay with $3/4$:
  $$\mathbf{P} = \begin{bmatrix}1/2 & 1/4 \\ 1/2 & 3/4\end{bmatrix}$$
- **Rapid Settling:** Starting at $\mathbf{p}_0 = (1, 0)$, iterates move $(0.5, 0.5)$ $\to$ $(0.375, 0.625)$ $\to$ $(0.344, 0.656)$. Eigenvectors explain both the limit and the exact convergence rate.
:::

::: {.col .fig}
![](../img/mdl-la-markov-iterates.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="Eigenvectors: Directions a Matrix Only Stretches"}
[Core Definition]{.kicker}

::: {.cols .vc}
::: {.col}
- **Eigenpair Equation ($\mathbf{v} \neq \mathbf{0}$):** A nonzero vector $\mathbf{v}$ is an *eigenvector* of $\mathbf{A}$ with *eigenvalue* $\lambda$ if $\mathbf{A}$ acts on $\mathbf{v}$ as pure scalar multiplication:
  $$\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$$
- **Surfer Matrix Eigenpairs:** $\mathbf{P}(1, 2) = 1\cdot(1, 2)$ (stationary direction, $\lambda_1 = 1$) and $\mathbf{P}(1, -1) = \tfrac{1}{4}(1, -1)$ (decaying error direction, $\lambda_2 = 1/4$).
- **Unrotated vs. Maximum-Stretch Axes:** Eigenvectors mark directions that are *not rotated*; they align with the ellipse axes of the transformed unit circle for symmetric matrices, but not for general matrices.
:::

::: {.col .fig}
![](../img/mdl-la-eig-ellipse.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="Finding Eigenvalues via det(A − λI) = 0"}
[Characteristic Polynomial]{.kicker}

- **Singularity Condition:** Rewriting $\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$ as $(\mathbf{A} - \lambda\mathbf{I})\mathbf{v} = \mathbf{0}$ shows that a nonzero eigenvector $\mathbf{v}$ exists if and only if $\mathbf{A} - \lambda\mathbf{I}$ is singular:
  $$p(\lambda) = \det(\mathbf{A} - \lambda\mathbf{I}) = 0$$
- **Worked $2 \times 2$ Surfer Matrix:** $\det(\mathbf{P} - \lambda\mathbf{I}) = (\tfrac{1}{2}-\lambda)(\tfrac{3}{4}-\lambda) - \tfrac{1}{8} = \lambda^2 - \tfrac{5}{4}\lambda + \tfrac{1}{4} = (\lambda - 1)(\lambda - \tfrac{1}{4})$, giving roots $\lambda_1 = 1$ and $\lambda_2 = 1/4$.
- **Solving for Eigenspaces:** Plugging $\lambda_1 = 1$ into $(\mathbf{P} - \mathbf{I})\mathbf{v} = \mathbf{0}$ gives $-\tfrac{1}{2}v_1 + \tfrac{1}{4}v_2 = 0 \implies \mathbf{v}_1 = (1, 2)$; plugging $\lambda_2 = 1/4$ gives $\tfrac{1}{4}v_1 + \tfrac{1}{4}v_2 = 0 \implies \mathbf{v}_2 = (1, -1)$.

::: {.cols .vc}
::: {.col}
@-eigendecomposition-an-example
:::

::: {.col}
@!eigendecomposition-an-example
:::
:::
:::

::: {.slide title="How Libraries Compute Eigenvalues in Practice"}
[Numerical Eigensolvers]{.kicker}

::: {.cols .vc}
::: {.col}
- **Never Solve $p(\lambda) = 0$ Directly:** For $n \ge 5$, no closed-form radical formula exists, and polynomial roots are catastrophically sensitive to coefficient roundoff.
- **Iterative Orthogonal Similarity (QR / Schur):** Solvers apply $\mathbf{A}_{k+1} = \mathbf{Q}_k^\top\mathbf{A}_k\mathbf{Q}_k$ to drive off-diagonal entries to zero while preserving eigenvalues.
- **Triangular Readout:** Once upper-triangular, $\det(\mathbf{U} - \lambda\mathbf{I}) = \prod_i (u_{ii} - \lambda)$ displays all eigenvalues on the diagonal.
:::

::: {.col .fig .big}
@fig:ch33-la-schur-qr-loop
:::
:::
:::

::: {.slide title="Diagonalization Turns Matrix Powers Into Scalars"}
[Diagonalization]{.kicker}

::: {.cols .vc}
::: {.col}
- **Eigenbasis Factorization ($\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$):** Stacking $n$ independent eigenvectors into $\mathbf{V}$ gives $\mathbf{A}\mathbf{V} = \mathbf{V}\boldsymbol{\Lambda}$.
- **Telescoping Powers:** Interior $\mathbf{V}^{-1}\mathbf{V} = \mathbf{I}$ cancel in $\mathbf{A}^k = \mathbf{V}\boldsymbol{\Lambda}^k\mathbf{V}^{-1}$, so $\mathbf{A}^k\mathbf{x} = \sum_{i=1}^n c_i\lambda_i^k\mathbf{v}_i$ ($\mathbf{c} = \mathbf{V}^{-1}\mathbf{x}$).
- **Surfer Closed Form:** $\mathbf{p}_k = \tfrac{1}{3}(1, 2) + \tfrac{2}{3}(\tfrac{1}{4})^k(1, -1) \to (1/3, 2/3)$ as error divides by $4$ each click.
:::

::: {.col .fig .big}
@fig:ch33-la-diag-powers
:::
:::
:::

::: {.slide title="Verifying the Closed-Form Eigen-Expansion"}
[Diagonalization in Code]{.kicker}

Fifty matrix multiplications $\mathbf{P}^{50}\mathbf{p}_0$ and the scalar power formula $\sum_i c_i \lambda_i^{50}\mathbf{v}_i$ match to machine precision, with consecutive errors dividing by $4$ at every step:

@mdl-eigendecomposition-diagonalization

::: {.d2l-note}
**General Matrix Functions:** The exact same eigenbasis recipe defines matrix inverses $\mathbf{A}^{-1} = \mathbf{V}\boldsymbol{\Lambda}^{-1}\mathbf{V}^{-1}$ (when all $\lambda_i \neq 0$) and matrix exponentials $e^{\mathbf{A}t} = \mathbf{V}e^{\boldsymbol{\Lambda}t}\mathbf{V}^{-1}$ for continuous-time differential equations $\dot{\mathbf{x}} = \mathbf{A}\mathbf{x}$.
:::
:::

::: {.slide title="Similarity Invariants: Trace and Determinant"}
[Similarity & Invariants]{.kicker}

::: {.cols .vc}
::: {.col}
- **Basis Independence:** Similar matrices $\mathbf{A}' = \mathbf{B}\mathbf{A}\mathbf{B}^{-1}$ share the exact same characteristic polynomial $\det(\mathbf{A} - \lambda\mathbf{I}) = \prod_{i=1}^n (\lambda_i - \lambda)$.
- **Trace & Determinant Identities:** $\operatorname{tr}\mathbf{A} = \sum_{i=1}^n \lambda_i$ and $\det\mathbf{A} = \prod_{i=1}^n \lambda_i$ hold for every square matrix.
- **$2 \times 2$ Shortcut:** $p(\lambda) = \lambda^2 - (\operatorname{tr}\mathbf{A})\lambda + \det\mathbf{A} = 0$.
:::

::: {.col .fig .big}
@fig:ch33-la-similarity-invariants
:::
:::
:::

::: {.slide title="Distinct Eigenvalues Guarantee Independence"}
[Multiplicity & Diagonalizability]{.kicker}

::: {.cols .vc}
::: {.col}
- **Distinct Eigenvalues $\implies$ Independent Eigenvectors:** Minimal-dependence proof by applying $\mathbf{A} - \lambda_m\mathbf{I}$ shows $n$ distinct eigenvalues always diagonalize $\mathbf{A}$.
- **Multiplicity Bound ($1 \le g(\lambda) \le a(\lambda)$):** Geometric multiplicity $g(\lambda) = \dim\ker(\mathbf{A} - \lambda\mathbf{I})$ never exceeds root multiplicity $a(\lambda)$.
- **Diagonalizability Criterion:** $\mathbf{A}$ is diagonalizable over $\mathbb{C}$ iff $g(\lambda) = a(\lambda)$ for every eigenvalue $\lambda$.
:::

::: {.col .fig .big}
@fig:ch33-la-multiplicity-gap
:::
:::
:::

::: {.slide title="Defective Matrices: The Shear Lacks an Eigenbasis"}
[When Diagonalization Fails]{.kicker}

::: {.cols .vc}
::: {.col}
- **Repeated Root ($\lambda = 1$ Twice):** For the horizontal shear $\mathbf{T} = \left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$, $\det(\mathbf{T} - \lambda\mathbf{I}) = (1 - \lambda)^2 = 0$, so algebraic multiplicity is $a(1) = 2$.
- **Single Eigendirection ($g(1) = 1$):** Solving $(\mathbf{T} - \mathbf{I})\mathbf{v} = \left(\begin{smallmatrix}0&1\\0&0\end{smallmatrix}\right)\mathbf{v} = \mathbf{0}$ forces $v_2 = 0$, leaving only the horizontal axis $\operatorname{span}\{(1, 0)\}$.
- **Linear Drift Under Powers:** Because $g(1) < a(1)$, $\mathbf{T}$ is *defective*; its powers $\mathbf{T}^k = \left(\begin{smallmatrix}1&k\\0&1\end{smallmatrix}\right)$ grow linearly in $k$ even though $\lambda = 1$.
:::

::: {.col .fig}
![](../img/mdl-la-defective-shear.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="Jordan Blocks Multiply λᵏ by a Polynomial in k"}
[Jordan Normal Form]{.kicker}

::: {.cols .vc}
::: {.col}
- **Jordan Block ($\mathbf{J}_m(\lambda) = \lambda\mathbf{I} + \mathbf{N}$):** Nilpotent shift $\mathbf{N}^m = \mathbf{0}$ gives $\mathbf{J}_2(\lambda)^k = \lambda^k\mathbf{I} + k\lambda^{k-1}\mathbf{N}$.
- **Transient Amplification:** At $\lambda = 0.99$, $k(0.99)^{k-1}$ climbs to $37.0$ at $k = 100$ before decaying.
:::

::: {.col .fig}
@fig:ch33-la-jordan-transient
:::
:::
:::

::: {.slide title="Jordan Blocks Multiply λᵏ by a Polynomial in k (cont.)"}
[Jordan Normal Form]{.kicker}

@mdl-eigendecomposition-jordan-power
:::

::: {.slide title="Complex Eigenvalues Encode Rotation Plus Scaling"}
[Complex Spectra in Real Matrices]{.kicker}

::: {.cols .vc}
::: {.col}
- **Real Invariant Plane:** Splitting $\mathbf{A}(\mathbf{u} + i\mathbf{v}) = (a + ib)(\mathbf{u} + i\mathbf{v})$ into real and imaginary parts gives $\mathbf{B}^{-1}\mathbf{A}\mathbf{B} = r\mathbf{R}_\theta$ in basis $\mathbf{B} = [\mathbf{v}\;\;\mathbf{u}]$.
- **Modulus & Angle:** Scales by $r = \sqrt{a^2 + b^2}$ and rotates by $\theta = \arg(a + ib)$.
- **Running Matrix $\mathbf{A} = \left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$:** $\lambda = 2 \pm i = \sqrt{5}\,e^{\pm i\,26.6^\circ}$.
:::

::: {.col .fig .big}
@fig:ch33-la-complex-rotation-block
:::
:::
:::

::: {.slide title="Elliptical Spirals of the Running Matrix A"}
[Complex Spectra in Code]{.kicker}

Extracting the real and imaginary parts of the complex eigenvector transforms $\mathbf{A}$ into the exact block $\left(\begin{smallmatrix}2&-1\\1&2\end{smallmatrix}\right)$, while standard coordinates show non-uniform per-step norm ratios:

@-mdl-eigendecomposition-complex-eigenvalues-are-rotations-1
:::

::: {.slide title="Elliptical Spirals of the Running Matrix A (cont.)"}
[Complex Spectra in Code]{.kicker}

@!mdl-eigendecomposition-complex-eigenvalues-are-rotations-1

::: {.d2l-note}
**Why Per-Step Ratios Swing Between $1.4$ and $3.5$:** The rotation–scaling is uniform only in the non-orthogonal basis $(\mathbf{v}, \mathbf{u})$; in standard coordinates, iterates spiral along tilted ellipses whose geometric average growth rate settles to $\sqrt{5} \approx 2.236$.
:::
:::

::: {.slide title="Three Elementary Behaviors of Real Square Matrices"}
[Real Jordan Form Synthesis]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. Distinct Real Eigenvalues:** Pure exponential scaling $\lambda_i^k$ along real axes (surfer $\mathbf{P}$, symmetric $\mathbf{S}$).
- **2. Defective Jordan Block:** Polynomial-times-exponential $k\lambda^{k-1}$ drift or transient growth (shear $\mathbf{T}$, $\mathbf{J}_2(0.99)$).
- **3. Complex Conjugate Pair:** Rotation–scaling $r^k\mathbf{R}_{k\theta}$ in an invariant 2D plane (running matrix $\mathbf{A}$).
:::

::: {.col .fig .big}
@fig:ch33-la-real-jordan-cases
:::
:::
:::

::: {.slide title="The Spectral Theorem for Real Symmetric Matrices"}
[Symmetric Matrices]{.kicker}

::: {.cols .vc}
::: {.col}
- **Spectral Theorem ($\mathbf{A} = \mathbf{A}^\top \implies \mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$):** Real eigenvalues $\boldsymbol{\Lambda}$ and orthonormal eigenvectors $\mathbf{V}^\top\mathbf{V} = \mathbf{I}$.
- **Part (i) Real $\lambda$:** $\lambda\|\mathbf{v}\|^2 = \mathbf{v}^*\mathbf{A}\mathbf{v} = \bar{\lambda}\|\mathbf{v}\|^2 \implies \lambda \in \mathbb{R}$.
- **Part (ii) Orthogonal $\mathbf{v}_i$:** $(\lambda - \mu)\mathbf{u}^\top\mathbf{v} = 0 \implies \mathbf{u} \perp \mathbf{v}$ for $\lambda \neq \mu$.
:::

::: {.col .fig .big}
@fig:ch33-la-spectral-theorem-proof
:::
:::
:::

::: {.slide title="Inductive Proof & Geometry of the Spectral Theorem"}
[Symmetric Matrices]{.kicker}

- **Proof Part (iii) — Induction on the Orthogonal Complement:** Given a unit eigenvector $\mathbf{v}_1$ of $\mathbf{A}$, symmetry keeps the $(n-1)$-dimensional subspace $U = \mathbf{v}_1^\perp$ invariant because $\mathbf{x} \perp \mathbf{v}_1 \implies (\mathbf{A}\mathbf{x})^\top\mathbf{v}_1 = \mathbf{x}^\top(\mathbf{A}\mathbf{v}_1) = \lambda_1(\mathbf{x}^\top\mathbf{v}_1) = 0$.
- **Restricting to $U$:** Choosing an orthonormal basis $\mathbf{Q} \in \mathbb{R}^{n \times (n-1)}$ of $U$ produces a smaller $(n-1) \times (n-1)$ symmetric matrix $\mathbf{C} = \mathbf{Q}^\top\mathbf{A}\mathbf{Q}$, whose orthonormal eigenbasis completes $\mathbf{V} = [\mathbf{v}_1\;\;\mathbf{Q}\mathbf{V}']$.
- **Rotate–Scale–Rotate Geometry:** Because $\mathbf{V}^{-1} = \mathbf{V}^\top$, applying a symmetric matrix $\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$ simply rotates the orthonormal eigen-axes onto the standard axes ($\mathbf{V}^\top$), stretches each axis by $\lambda_i$ ($\boldsymbol{\Lambda}$), and rotates back ($\mathbf{V}$).
- **Worked Symmetric Matrix $\mathbf{S} = \left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$:** Unit eigenvectors $(1, 1)/\sqrt{2}$ ($\lambda_1 = 3$) and $(1, -1)/\sqrt{2}$ ($\lambda_2 = 1$) are mutually orthogonal, aligning directly with the semi-axes of the output ellipse.
:::

::: {.slide title="Quadratic Forms and Positive Definiteness"}
[Quadratic Forms]{.kicker}

::: {.cols .vc}
::: {.col}
- **Sum of Squares in Eigen-Coordinates:** Substituting $\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$ and $\mathbf{y} = \mathbf{V}^\top\mathbf{x}$ decouples any symmetric quadratic form:
  $$\mathbf{x}^\top\mathbf{A}\mathbf{x} = \mathbf{y}^\top\boldsymbol{\Lambda}\mathbf{y} = \sum_{i=1}^n \lambda_i\,y_i^2 = \sum_{i=1}^n \lambda_i (\mathbf{v}_i^\top\mathbf{x})^2$$
- **Definiteness From Eigenvalue Signs:**
  - *Positive definite* ($\mathbf{A} \succ 0$, bowl): $\mathbf{x}^\top\mathbf{A}\mathbf{x} > 0$ for all $\mathbf{x} \neq \mathbf{0} \iff$ all $\lambda_i > 0$.
  - *Positive semidefinite* ($\mathbf{A} \succeq 0$, trough): $\mathbf{x}^\top\mathbf{A}\mathbf{x} \ge 0$ for all $\mathbf{x} \iff$ all $\lambda_i \ge 0$.
  - *Indefinite* (saddle): mixed-sign eigenvalues $\lambda_i$.
:::

::: {.col .fig}
![](../img/mdl-la-psd.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="Gram Matrices, Hessians, and Cholesky Testing"}
[Positive Definiteness in ML]{.kicker}

- **Where PD and PSD Matrices Arise in Deep Learning:**
  - *Gram & Covariance Matrices:* For any $\mathbf{X}$, $\mathbf{x}^\top(\mathbf{X}^\top\mathbf{X})\mathbf{x} = \|\mathbf{X}\mathbf{x}\|^2 \ge 0$, so $\mathbf{X}^\top\mathbf{X} \succeq 0$, and $\mathbf{X}^\top\mathbf{X} \succ 0 \iff \mathbf{X}$ has full column rank.
  - *Strict Local Minima:* At a critical point $\nabla f(\mathbf{x}^\star) = \mathbf{0}$, a PD Hessian $\nabla^2 f(\mathbf{x}^\star) \succ 0$ bounds the second-order Taylor term below by $\tfrac{1}{2}\lambda_{\min}\|\boldsymbol{\delta}\|^2 > 0$.
  - *Cholesky Factorization ($\mathbf{A} = \mathbf{L}\mathbf{L}^\top$):* Testing whether a lower-triangular Cholesky factor $\mathbf{L}$ with positive diagonal exists is the fastest numerical check for $\mathbf{A} \succ 0$ and generates correlated Gaussians $\mathbf{L}\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{A})$.

@eigendecomposition-psd-gram
:::

::: {.slide title="The Rayleigh Quotient Bounds Quadratic Stretch"}
[Variational Characterization]{.kicker}

::: {.cols .vc}
::: {.col}
- **Convex Average of Eigenvalues:** For unit $\mathbf{x}$ ($\mathbf{y} = \mathbf{V}^\top\mathbf{x}$), $R(\mathbf{x}) = \frac{\mathbf{x}^\top\mathbf{A}\mathbf{x}}{\mathbf{x}^\top\mathbf{x}} = \sum_{i=1}^n \lambda_i y_i^2 \in [\lambda_{\min}, \lambda_{\max}]$.
- **Maximum Stretch:** On $\mathbf{A}^\top\mathbf{A}$, $\max_{\|\mathbf{x}\|=1}\|\mathbf{A}\mathbf{x}\|^2 = \lambda_{\max}(\mathbf{A}^\top\mathbf{A}) = \|\mathbf{A}\|_2^2$.
- **Gradient Descent Limit:** On $\tfrac{1}{2}\mathbf{x}^\top\mathbf{A}\mathbf{x}$, $|1 - \eta\lambda_i| < 1$ requires $0 < \eta < 2/\lambda_{\max}$.
:::

::: {.col .fig .big}
@fig:ch33-la-rayleigh-quotient
:::
:::
:::

::: {.slide title="Sample Covariance Noise: Marchenko–Pastur Law"}
[High-Dimensional Statistics]{.kicker}

::: {.cols .vc}
::: {.col}
- **Marchenko–Pastur Bulk:** For $n$ pure-noise samples in $\mathbb{R}^d$ ($c = d/n$), eigenvalues of $\mathbf{C} = \tfrac{1}{n}\mathbf{X}^\top\mathbf{X}$ spread across $[(1 - \sqrt{c})^2, (1 + \sqrt{c})^2]$ ($[0.25, 2.25]$ at $c = 1/4$).
- **Signal Detection:** Only eigenvalues escaping above $(1 + \sqrt{c})^2$ reflect genuine data structure.

@mdl-eigendecomposition-sample-covariance-and-the-marchenko-pastur-law
:::

::: {.col .fig}
@fig:ch33-la-marchenko-pastur
:::
:::
:::

::: {.slide title="Concept Check: Eigenvalues, Powers & Definiteness"}
[Concept Check]{.kicker}

1. **Eigenvalues from Trace & Determinant:** A $2 \times 2$ matrix has $\operatorname{tr}\mathbf{A} = 8$ and $\det\mathbf{A} = 15$. What are its eigenvalues?
2. **Two Ways to Test Positive Definiteness:** Without computing roots of $p(\lambda)$, give two independent proofs that $\mathbf{S} = \left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$ is strictly positive definite.
3. **Rank Deficiency when $d > n$:** If you compute a $512 \times 512$ sample covariance matrix $\mathbf{C}$ from a minibatch of $n = 256$ centered embeddings, how many zero eigenvalues must $\mathbf{C}$ have at least?

::: {.d2l-note .fragment .fade-up}
**Answers:**
**1.** Roots of $\lambda^2 - 8\lambda + 15 = (\lambda - 3)(\lambda - 5) = 0$, so $\lambda_1 = 5$ and $\lambda_2 = 3$.
**2.** (i) $\operatorname{tr}\mathbf{S} = 4 > 0$ and $\det\mathbf{S} = 3 > 0$, so both real eigenvalues are positive; (ii) completing the square gives $\mathbf{x}^\top\mathbf{S}\mathbf{x} = x_1^2 + x_2^2 + (x_1 + x_2)^2 > 0$ for all $\mathbf{x} \neq \mathbf{0}$.
**3.** Centering $256$ rows leaves rank at most $n - 1 = 255$, so $\mathbf{C}$ has at least $512 - 255 = 257$ zero eigenvalues and cannot be inverted without regularization.
:::
:::

::: {.slide title="Summary: Eigendecompositions"}
[Key Takeaways]{.kicker}

| Concept | Mathematical Form | Key Property / Deep Learning Role |
| :--- | :--- | :--- |
| **Eigenpair & Polynomial** | $\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$, $\det(\mathbf{A} - \lambda\mathbf{I}) = 0$ | Invariant directions scaled by $\lambda$; $\operatorname{tr}\mathbf{A} = \sum_i \lambda_i$ and $\det\mathbf{A} = \prod_i \lambda_i$ |
| **Diagonalization & Powers** | $\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$, $\mathbf{A}^k\mathbf{x} = \sum_i c_i \lambda_i^k \mathbf{v}_i$ | Exists iff $g(\lambda) = a(\lambda)$ for all $\lambda$; decouples $k$-step dynamics into scalar powers |
| **Defective & Complex Cases** | $\mathbf{J}_2(\lambda)^k = \lambda^k\mathbf{I} + k\lambda^{k-1}\mathbf{N}$, $\lambda = r e^{\pm i\theta}$ | Missing eigenvectors cause $k\lambda^{k-1}$ transient growth; complex pairs rotate and scale a 2D plane |
| **Spectral Theorem** | $\mathbf{A} = \mathbf{A}^\top \implies \mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$ | Every real symmetric matrix has real eigenvalues and an orthonormal eigenbasis ($\mathbf{V}^{-1} = \mathbf{V}^\top$) |
| **Quadratic Form & Rayleigh** | $\mathbf{x}^\top\mathbf{A}\mathbf{x} = \sum_i \lambda_i y_i^2$, $R(\mathbf{x}) \in [\lambda_{\min}, \lambda_{\max}]$ | $\mathbf{A} \succ 0 \iff$ all $\lambda_i > 0$; caps gradient descent step size at $\eta < 2/\lambda_{\max}$ |
| **Marchenko–Pastur Bulk** | $\lambda(\tfrac{1}{n}\mathbf{X}^\top\mathbf{X}) \in [(1-\sqrt{c})^2, (1+\sqrt{c})^2]$ | Pure-noise sample eigenvalues spread with $c = d/n$; only spikes above $(1+\sqrt{c})^2$ are signal |
:::
