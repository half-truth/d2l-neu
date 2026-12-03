# 实践中的谱分析
:label:`sec_mdl-spectra-in-practice`

在 :numref:`sec_mdl-eigendecompositions` 中，我们的矩阵足够小，可以手工分解，且它们的特征值实现了每一个承诺：冲浪者的误差每次点击缩小 $1/4$，正如第二个特征值所预言的。脱离教科书例子，这两种便利都不再存在。网络的链接矩阵有数十亿行，没有人会写下它的特征多项式或计算完整的特征值分解。即使特征值已知，其承诺也看似而非实际。一个两个特征值均为 $0.99$ 的 Jordan 块在衰减前仍增长到范数 37（:numref:`subsec_mdl-jordan`），而循环网络的反向传播会用五十个*不同*的矩阵乘以梯度，而不是把同一个矩阵应用五十次。

本节逐一处理这两个问题。首先，对于一个太大而无法分解的矩阵，我们能了解哪些关于其特征值的信息？出乎意料的是，很多：仅凭矩阵条目，就能将所有特征值限制在复平面内的几个圆盘之中；而重复的矩阵—向量乘法——在规模上仍廉价的唯一运算——能找到最大特征值及其特征向量。PageRank 最初正是这样计算的。其次，特征值对有限步内的行为，或对变化矩阵的乘积，未曾说明什么？这里的答案令人沮丧。特征值支配单个矩阵幂的长期行为；对任何其他情况，我们需要矩阵范数，并最终需要 :numref:`sec_mdl-svd-low-rank` 中的奇异值。

下述并非每个主题在深度学习中都同等重要，了解侧重点有所帮助。三个思想贯穿全书。幂迭代（:numref:`subsec_mdl-power-iteration`）估计一层的最大伸展，是谱归一化（:numref:`subsec_mdl-spectrum-control`）的核心。暂态增长与雅可比乘积（:numref:`subsec_mdl-transient-growth`、:numref:`subsec_mdl-jacobian-products`）为 :numref:`sec_bptt` 中的梯度爆炸与消失提供了数学基础。而 :numref:`subsec_mdl-random-matrices` 中的随机矩阵则模拟 :numref:`sec_numerical_stability` 中初始化时的权重矩阵。格肖加林定理和 PageRank 是经典亮点，在深度学习中出现较少，读者若赶时间可略过两者；伪谱（:numref:`subsec_mdl-pseudospectra`）是专门诊断工具，初读时也可跳过。下列所有数值示例均使用 NumPy。

```{.python .input #mdl-spectra-in-practice-imports}
#@tab mxnet
import numpy as np
```

```{.python .input #mdl-spectra-in-practice-imports}
#@tab pytorch
import numpy as np
```

```{.python .input #mdl-spectra-in-practice-imports}
#@tab tensorflow
import numpy as np
```

```{.python .input #mdl-spectra-in-practice-imports}
#@tab jax
import numpy as np
```

## 定位与计算特征值

### 格肖加林圆盘
:label:`subsec_mdl-gershgorin`

能不计算特征值，就大致判断矩阵的特征值位于何处吗？对角矩阵中，特征值就是对角线条目。直觉表明，若非对角线条目较小，特征值应停留在对角线条目附近。以下定理使该直觉精确化，且证明只需三行。

**定理（格肖加林** :cite:`Gershgorin.1931`**）** *令 $\mathbf{A}=(a_{ij})$ 为任意 $n\times n$ 矩阵，对每一行 $i$，令 $r_i=\sum_{j\neq i}|a_{ij}|$ 为其非对角线条目绝对值之和。令 $\mathcal{D}_i$ 为复平面内以 $a_{ii}$ 为圆心、$r_i$ 为半径的闭圆盘。则 $\mathbf{A}$ 的每个特征值都位于并集 $\bigcup_i\mathcal{D}_i$ 中。*

**证明。** 假 $\mathbf{A}\mathbf{v}=\lambda\mathbf{v}$ 且 $\mathbf{v}\neq\mathbf 0$，选取一个索引 $i$，使 $\mathbf v$ 在该位置的条目模最大，即对所有 $j$ 都有 $|v_i|\ge|v_j|$ 且 $v_i\neq0$。从 $\mathbf{A}\mathbf{v}=\lambda\mathbf{v}$ 的第 $i$ 行读出

$$
\sum_j a_{ij}v_j = \lambda v_i
\quad\Longrightarrow\quad
(\lambda - a_{ii})\,v_i = \sum_{j\neq i} a_{ij} v_j .
$$

两边同时除以 $v_i$ 并取绝对值，利用每个 $j$ 都有 $|v_j/v_i|\le 1$：

$$
|\lambda - a_{ii}|
  = \Bigl|\sum_{j\neq i} a_{ij}\,\tfrac{v_j}{v_i}\Bigr|
  \le \sum_{j\neq i} |a_{ij}| = r_i ,
$$

即 $\lambda\in\mathcal{D}_i$。$\blacksquare$

请注意证明实际告诉我们的：每个特征值落入其特征向量条目最大的那一行的圆盘。由于我们事先不知道那一行，定理只保证每个特征值位于所有 $n$ 个圆盘的并集的某处。为直观理解，考虑非对称矩阵

$$
\mathbf A=\begin{pmatrix}4&1&0\\-1&4&0.5\\0.5&0&1\end{pmatrix}.
$$
:eqlabel:`eq_mdl-gershgorin-example`

其三个圆盘圆心分别为 $4$、$4$、$1$，半径分别为 $1$、$1.5$、$0.5$。以 $4$ 为圆心的两个圆盘重叠（事实上，一个位于另一个内部），而以 $1$ 为圆心的圆盘与它们完全分离，因为 $|4-1|=3>1.5+0.5$。实际特征值为 $3.99\pm0.96i$ 与 $1.03$：共轭复对位于以 $4$ 为圆心的两个圆盘内，实特征值位于以 $1$ 为圆心的孤立圆盘内。:numref:`fig_mdl-la-gershgorin` 将圆盘与特征值一并展示。

![$3\times3$ 矩阵的格肖加林圆盘（圆心位于对角线条目，半径为每行非对角线条目绝对值之和）及其特征值（叉号）。以 4 为圆心的两个重叠圆盘共同容纳两个特征值，即复数对；以 1 为圆心的不相交圆盘容纳第三个。](../img/mdl-la-gershgorin.svg)
:label:`fig_mdl-la-gershgorin`

这种分割——重叠圆盘对中有两个特征值，孤立圆盘中有一个——并非偶然。*若 $m$ 个圆盘的并集相连，且与其余所有圆盘不相交，则它恰包含 $m$ 个特征值（按重数计）*。原因在于连续性：当我们将非对角线条目从零逐渐增大到实际值时，特征值从对角线条目出发连续移动，因此永远无法跨越分离的圆盘组之间的空隙 :cite:`Horn.Johnson.2012`。让我们数值上验证圆心、半径和特征值。

```{.python .input #eigendecomposition-gershgorin-circle-theorem}
A = np.array([[4.0, 1.0, 0.0],
              [-1.0, 4.0, 0.5],
              [0.5, 0.0, 1.0]])
centres = np.diag(A)
radii = np.abs(A).sum(axis=1) - np.abs(centres)
print('centres:', centres, '  radii:', radii)
for z in np.linalg.eigvals(A):
    print(f'eigenvalue {z:.3f}   distances to the centres: '
          f'{np.abs(z - centres).round(2)}')
```

这里复数对位于 $4$ 处距离 $0.96$ 处，正好贴近半径为 1 的内圆盘边缘，表明格肖加林的界几乎可以取得。

无需任何计算即可得到一个直接推论。若 $\mathbf A$ 为*严格对角占优*且对角线条目为正，即对每个 $i$ 都 $a_{ii}>r_i$，则每个圆盘严格位于开右半平面内。零不能是特征值，所以 $\mathbf A$ 自动可逆。若 $\mathbf A$ 还为对称矩阵，其特征值为实数且严格为正，因而它为正定。

### 幂迭代
:label:`subsec_mdl-power-iteration`

格肖加林圆盘只能粗略定位特征值。若想获得一个有数十亿行的矩阵的精确特征值，分解它不现实，但若它稀疏，我们仍可廉价地将其乘以向量。若从向量 $\mathbf{v}_0$ 开始，反复乘以 $\mathbf A$，会发生什么？

:numref:`subsec_mdl-diagonalization` 的幂展开 $\mathbf{A}^k\mathbf{x} = \sum_i c_i\lambda_i^k\mathbf{v}_i$ 给出了答案。假设 $\mathbf A$ 可对角化，特征向量为 $\mathbf{v}_i$，按特征值模长排序，且最大特征值*严格占优*，即 $|\lambda_1|>|\lambda_2|\ge\cdots\ge|\lambda_n|$。（当 $\mathbf A$ 为实矩阵时，严格占优也迫使 $\lambda_1$ 为实数，因为一个复特征值会与其共轭共享模长。）将 $\mathbf{v}_0=\sum_i c_i\mathbf{v}_i$ 展开并提取 $\lambda_1^k$ 得

$$
\mathbf{A}^k\mathbf{v}_0
  = \sum_{i=1}^{n} c_i\lambda_i^k\mathbf{v}_i
  = \lambda_1^k\Bigl(c_1\mathbf{v}_1
       + \sum_{i\ge2} c_i\Bigl(\tfrac{\lambda_i}{\lambda_1}\Bigr)^{k}\mathbf{v}_i\Bigr).
$$
:eqlabel:`eq_mdl-power-iter`

对每个 $i\ge 2$，比率 $|\lambda_i/\lambda_1|$ 严格小于 1，因此每一项后项随 $k$ 增大而消失。只要 $c_1\neq0$，括号内会收敛到 $c_1\mathbf{v}_1$。于是 $\mathbf{A}^k\mathbf{v}_0$ 的方向趋近于主特征向量 $\mathbf{v}_1$，误差以 $|\lambda_2/\lambda_1|^k$ 衰减，而其长度每步以趋近于 $|\lambda_1|$ 的因子缩放。为避免条目溢出或下溢，我们在每次乘法后将向量归一化回单位长度；这个简单循环就是 *幂迭代*（power iteration）:cite:`Golub.Van-Loan.1996`。当 $\mathbf A$ 为对称矩阵时，我们对特征值本身能做得更好：当前迭代的 Rayleigh 商以平方速率 $|\lambda_2/\lambda_1|^{2k}$ 收敛到 $\lambda_1$。因为对称矩阵的特征向量正交，方向错配大小为 $\delta$ 时，Rayleigh 商仅移动 $O(\delta^2)$（练习 :exref:`ex_mdl-eigendecomposition-power-iteration-rates`）。

我们在一个具体的 $2\times2$ 示例中看到两种速率。在 :numref:`sec_linear-algebra` 中，我们从 $\mathbf e_1$ 出发计算了 $\mathbf{S}=\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$ 的迭代：$(2,1)$、$(5,4)$、$(14,13)$，一般而言 $\bigl((3^k+1)/2,\,(3^k-1)/2\bigr)$。用单位特征向量 $\mathbf{v}_1=(1,1)/\sqrt2$ 和 $\mathbf{v}_2=(1,-1)/\sqrt2$ 表示，我们有 $\mathbf{e}_1=(\mathbf{v}_1+\mathbf{v}_2)/\sqrt2$，所以

$$
\mathbf S^k\mathbf e_1=\frac{3^k\mathbf v_1+\mathbf v_2}{\sqrt2},
\qquad
\tan\angle(\mathbf S^k\mathbf e_1,\mathbf v_1)=3^{-k},
\qquad
3-R(\mathbf S^k\mathbf e_1)=\frac{2}{9^k+1}.
$$

由于 $|\lambda_2/\lambda_1|=1/3$，方向误差每步缩小 3 倍：$\angle(\mathbf S^k\mathbf e_1,\mathbf v_1)$ 的正弦值对 $k=1,2,3$ 分别为 $0.316$、$0.110$、$0.037$。同时 Rayleigh 商误差每步缩小 9 倍：$0.2$、$0.024$、$0.0027$。:numref:`fig_mdl-la-power-iter` 在对数坐标下描绘了两条曲线。

![对 $\mathbf S=\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$ 从 $\mathbf e_1$ 开始的幂迭代。方向误差每步缩小 3 倍，而特征值估计每步改善 9 倍，这是正交特征向量带来的平方速率。虚线显示 $3^{-k}$ 与 $2\cdot9^{-k}$。](../img/mdl-la-power-iter.svg)
:label:`fig_mdl-la-power-iter`

幂迭代何时会失败？:eqref:`eq_mdl-power-iter` 中的两个假设至关重要。首先，起始向量需沿 $\mathbf{v}_1$ 具有非零分量（$c_1\neq0$）；随机选取 $\mathbf{v}_0$ 可几乎 surely 满足此条件。其次，最大特征值必须严格占优。若最大模长由一个共轭复对共享，迭代的主导分量会无限期旋转而不趋于一条直线。连续范数比值将永远振荡，正如 :numref:`subsec_mdl-complex-rotation` 中运行矩阵的情况。即便如此，几何平均 $\|\mathbf A^k\mathbf v_0\|^{1/k}$ 仍会收敛到最大模长。

全正矩阵完全避免了这个问题：如 :numref:`subsec_mdl-pagerank` 所见，Perron–Frobenius 定理保证一个实的、单值的、严格占优的特征值。让我们通过对一个随机 $5\times5$ 矩阵（条目均匀取自 $[0,1]$，从随机向量出发）运行 200 步幂迭代，并将最终范数比与真实最大特征值模长相比，来检验这一点。

```{.python .input #eigendecomposition-power-iteration}
A = np.random.rand(5, 5)                 # positive entries
v = np.random.randn(5)
for _ in range(200):
    Av = A @ v
    ratio = np.linalg.norm(Av) / np.linalg.norm(v)
    v = Av / np.linalg.norm(Av)
mods = np.sort(np.abs(np.linalg.eigvals(A)))[::-1]
print(f'norm ratio after 200 steps = {ratio:.10f}')
print(f'largest |eigenvalue|       = {mods[0]:.10f}')
print(f'|lambda_2| / |lambda_1|    = {mods[1] / mods[0]:.3f}')
```

每次抽样中，范数比与最大特征值模长匹配至打印的所有位数。为看这种快速收敛有多典型，让我们在 10000 个此类正矩阵上计算比率 $|\lambda_2/\lambda_1|$。为对比，我们也绘制 10000 个标准高斯条目矩阵（无正性保证），并测量其主导特征值形成共轭复对的频率。

```{.python .input #mdl-spectra-in-practice-power-iteration-1}
mods = np.sort(np.abs(np.linalg.eigvals(np.random.rand(10000, 5, 5))), axis=1)
print('uniform entries, gap ratio |lambda_2| / |lambda_1|, 5% and 95% quantiles:',
      np.quantile(mods[:, -2] / mods[:, -1], [0.05, 0.95]).round(2))
lam = np.linalg.eigvals(np.random.randn(10000, 5, 5))
top = lam[np.arange(10000), np.abs(lam).argmax(axis=1)]   # a dominant eigenvalue
print('Gaussian entries, fraction with a complex dominant pair:',
      np.mean(top.imag != 0).round(2))
```

对正条目，比率在九次抽样中落在约 0.14 到 0.37 之间，因此 200 次迭代使方向误差远低于浮点精度。对高斯条目，相比之下，约四成抽样存在共轭复主导对，在这些矩阵上范数比永不稳定。

### PageRank
:label:`subsec_mdl-pagerank`

对非负条目矩阵，主特征向量往往正是我们关心的对象，幂迭代就是计算它的方法。为说明该特征值何时唯一且行为良好，称非负矩阵为*不可约*（irreducible），如果在其有向图中（当 $a_{ij}>0$ 时放置一条边 $j\to i$），每个节点都可到达每个其他节点。*Perron–Frobenius 定理* :cite:`Horn.Johnson.2012` 保证任何不可约非负矩阵具有一个实的、正的特征值，等于其所有特征值中最大模长，该特征值为单值，且其特征向量可选为严格正条目。若矩阵每个条目均严格正，该特征值还严格占优，即其他每个特征值模长均严格更小。

Google 最初的 PageRank 算法 :cite:`Brin.Page.1998` 将网页排序转化为恰是这样的特征向量问题。考虑一个含三页的微型网络，链接 $1\to2$、$2\to1$、$2\to3$。一个随机冲浪者均匀随机地遵循一个外出链接。第 3 页没有外出链接，我们通过让冲浪者从第 3 页以相等概率跳到任一页来修复这个死端。修复后的转移矩阵 $\mathbf P$ 为列随机矩阵，其中第 $j$ 列存放从第 $j$ 页点击的概率：

$$
\mathbf P=\begin{pmatrix}0&\tfrac12&\tfrac13\\1&0&\tfrac13\\0&\tfrac12&\tfrac13\end{pmatrix}.
$$

长期来看，冲浪者在每页花费时间的比例是平稳分布 $\boldsymbol{\pi}$，满足 $\mathbf{P}\boldsymbol{\pi}=\boldsymbol{\pi}$。我们可手工求解：第 1 行和第 3 行均给出 $\pi_1=\tfrac12\pi_2+\tfrac13\pi_3=\pi_3$，将 $\pi_1=\pi_3$ 代回第 1 行得 $\pi_2=\tfrac43\pi_3$。将条目归一化为和为 1 得 $\boldsymbol{\pi}=(0.3,0.4,0.3)$。第 2 页排名第一，因为第 1 页将其所有点击都给了它，而第 2 页将其点击在第 1 页和第 3 页之间拆分。$\mathbf P$ 的特征值为 $1$、$-\tfrac23$ 和 $0$，所以从任意初始分布出发的幂迭代以每步 $2/3$ 的速率收敛。

事实上，*每个*列随机矩阵都有 1 作为最大模长特征值。首先，由于每列和为 1，我们有 $\mathbf{1}^\top\mathbf{P}=\mathbf{1}^\top$，即 1 是 $\mathbf{P}^\top$ 的特征值，因此也是 $\mathbf P$ 的特征值（一个矩阵及其转置共享相同的特征多项式，因为 $\det\mathbf{X}^\top=\det\mathbf{X}$）。其次，将格肖加林定理应用于 $\mathbf{P}^\top$（其行即 $\mathbf P$ 的列），将每个特征值置于圆心 $p_{ii}\ge0$、半径 $1-p_{ii}$ 的圆盘内；每个此类圆盘都位于单位圆内。

然而，真实的网络比我们的三页例子复杂：它包含链接环路和孤立的页面口袋，冲浪者从中无法逃脱。修复后的矩阵 $\mathbf P$ 可能不可约，或可能有多个模长为 1 的特征值。例如，一个简单的四页环路具有特征值 $\pm 1$ 和 $\pm i$，因此对其进行无阻尼幂迭代永不趋稳（练习 :exref:`ex_mdl-eigendecomposition-pagerank-damping`）。PageRank 通过同时迭代*阻尼*矩阵一次性解决这两个问题

$$
\mathbf G=\alpha\mathbf P+(1-\alpha)\tfrac1n\mathbf 1\mathbf 1^\top,
\qquad \alpha=0.85,
$$

它描述了一个以概率 $0.85$ 遵循随机链接、以概率 $0.15$ 跳转到均匀随机页面的冲浪者。因为 $\mathbf G$ 的每个条目均严格正，Perron–Frobenius 定理按构造适用。更好的是，:citet:`Haveliwala.Kamvar.2003` 表明 $|\lambda_2(\mathbf{G})|\le\alpha$，所以幂迭代的误差每步至少缩小 $0.85$ 倍，无论链接图多么复杂。这一界限单独使网络规模 PageRank 成为可能：五十次扫除将误差削减超过 3000 倍（$0.85^{50}\approx 3\times 10^{-4}$），无论图中有多少亿页。

在网络规模上，$\mathbf P$ 以每条链接一个条目的方式稀疏存储，而稠密矩阵 $\mathbf G$ 永不显式构建。对任意概率向量 $\mathbf p$（$\mathbf{1}^\top\mathbf p=1$），我们可以用一个稀疏矩阵—向量乘积加上一个常数偏移来评估 $\mathbf G\mathbf p=\alpha\mathbf P\mathbf p+(1-\alpha)\tfrac1n\mathbf{1}$。对于无外出链接的页面的死端修复是一个按同样方式处理的秩一项。

## 迭代与稳定性

### 谱半径
:label:`subsec_mdl-spectral-radius`

幂迭代指出了一个数：最大特征值模长。该数称为 *谱半径*（spectral radius），$\rho(\mathbf{A})=\max_i|\lambda_i|$，并支配单个固定矩阵幂的长期增长率。Gelfand 公式使其精确：对每个方阵 $\mathbf A$ 和每个矩阵范数，

$$
\lim_{k\to\infty}\|\mathbf A^k\|^{1/k}=\rho(\mathbf A).
$$

这一陈述的较易一半，$\rho(\mathbf{A})\le\|\mathbf{A}^k\|^{1/k}$ 对每个 $k\ge1$ 成立，是练习 :exref:`ex_mdl-eigendecomposition-spectral-radius-norms`。

Gelfand 公式*并未*告诉我们在任何固定、有限步 $k$ 会发生什么，我们已遇到两个该差距重要的矩阵。剪切 $\mathbf{T}=\left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$ 有 $\rho(\mathbf{T})=1$，但其幂 $\mathbf{T}^k=\left(\begin{smallmatrix}1&k\\0&1\end{smallmatrix}\right)$ 无界增长，所以 $\rho\le1$ 甚至不能保持迭代有界。Jordan 块 $\mathbf{J}_2(0.99)$ 有 $\rho<1$ 且最终必须衰减到零，但其幂在转向下降前会攀升到范数 37，所以 $\rho<1$ 排除不了大的暂态增长。那么，何时特征值控制*每一步*，而不仅是遥远的极限？

### 正规矩阵
:label:`subsec_mdl-normal-matrices`

我们的两个反例，剪切和 Jordan 块，都是不完备的：它们缺少足够构成一组基的特征向量。让我们直接走向另一极端，考虑承认一组*标准正交*特征基的矩阵。这样的矩阵沿互相垂直的方向独立作用，因此其特征值理应在每一步都讲完整个故事。

若实矩阵与其转置交换，$\mathbf{A}^\top\mathbf{A}=\mathbf{A}\mathbf{A}^\top$，则称为 *正规*（normal）（对复矩阵，将转置替换为共轭转置 $\mathbf{A}^*$，要求 $\mathbf{A}^*\mathbf{A}=\mathbf{A}\mathbf{A}^*$）。对称矩阵、正交矩阵以及 :numref:`subsec_mdl-complex-rotation` 中的旋转—缩放块 $r\mathbf{R}_\theta$ 都是正规的。相比之下，我们的运行例子 $\mathbf{A}=\left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$ 不是正规矩阵：$\mathbf{A}\mathbf{A}^\top=\left(\begin{smallmatrix}5&5\\5&10\end{smallmatrix}\right)$，而 $\mathbf{A}^\top\mathbf{A}=\left(\begin{smallmatrix}2&-1\\-1&13\end{smallmatrix}\right)$。这种未交换正是其迭代沿椭圆而非圆形螺旋的原因。

*复谱定理* :cite:`Horn.Johnson.2012` 完整刻画了这类矩阵：一个矩阵正规，当且仅当它在 $\mathbb C$ 上有一组标准正交特征基，即 $\mathbf{A}=\mathbf{U}\boldsymbol{\Lambda}\mathbf{U}^*$，其中 $\mathbf U$ 为酉矩阵（$\mathbf{U}^*\mathbf{U}=\mathbf{I}$）。证明遵循与 :numref:`subsec_mdl-spectral-theorem` 中实谱定理相同的归纳论证。

为衡量单步内的最坏放大，写 $\|\mathbf{X}\|_2=\max_{\|\mathbf{x}\|=1}\|\mathbf{X}\mathbf{x}\|$ 为 $\mathbf X$ 的 *谱范数*（spectral norm），即 $\mathbf X$ 能拉伸向量的最大因子。由于酉基变换保持欧几里得长度，每个正规矩阵的幂都满足

$$
\|\mathbf A^k\|_2
=\|\mathbf U\boldsymbol\Lambda^k\mathbf U^*\|_2
=\max_i|\lambda_i|^k
=\rho(\mathbf A)^k .
$$
:eqlabel:`eq_mdl-normal-power-norm`

对正规矩阵，特征值控制每一步 $k$ 的最坏放大，而不仅是渐近值。

若 $\mathbf A$ 可对角化，$\mathbf{A}=\mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$，但不正规会怎样？现在特征向量矩阵 $\mathbf V` 不再是正交的，谱范数的次乘性仅给出上界

$$
\|\mathbf A^k\|_2
\le \underbrace{\|\mathbf V\|_2\|\mathbf V^{-1}\|_2}_{\kappa_2(\mathbf V)}
   \rho(\mathbf A)^k .
$$
:eqlabel:`eq_mdl-nonnormal-power-bound`

前因子 $\kappa_2(\mathbf{V})$ 是特征向量矩阵的条件数（:numref:`subsec_mdl-condition-number`）。当特征向量正交时它等于 1，并在两个特征向量几乎指向同一方向时任意增大。它允许的暂态增长有清晰的几何原因：抵消。当特征向量近乎平行时，一个普通单位向量只能表示为几乎互相抵消的巨大特征分量的组合。反复应用 $\mathbf A$ 时，那些分量以不同速率衰减，精妙的抵消被打破，迭代在共同指数衰减最终接管前会膨胀。

### 暂态增长
:label:`subsec_mdl-transient-growth`

展示暂态增长的最简单矩阵是上三角 $2\times2$ 矩阵

$$
\mathbf M=\begin{pmatrix}0.9&4\\0&0.8\end{pmatrix}.
$$
:eqlabel:`eq_mdl-nonnormal-example`

其特征值为对角线条目 $0.9$ 和 $0.8$。两者都安全地位于单位圆内，且因它们互异，$\mathbf M` 可对角化。让我们手工计算其特征向量，并将单位向量 $\mathbf{e}_2=(0,1)$ 在它们中展开。对 $\lambda=0.9$，$\mathbf M-0.9\mathbf I$ 的第二行读作 $-0.1v_2=0$，得 $\mathbf{v}_1=(1,0)$。对 $\lambda=0.8$，$\mathbf M-0.8\mathbf I$ 的第一行读作 $0.1v_1+4v_2=0$，得 $\mathbf{v}_2=(-40,1)$。注意这两个方向有多接近：它们之间的角仅为 $\arctan(1/40)\approx1.4^\circ$。将 $\mathbf e_2$ 在这个近乎平行的基中展开得 $\mathbf e_2=40\mathbf v_1+\mathbf v_2$，应用特征向量幂展开（:numref:`subsec_mdl-diagonalization`）得

$$
\mathbf M^k\mathbf e_2=40\cdot0.9^k\,\mathbf v_1+0.8^k\,\mathbf v_2
=\begin{pmatrix}40\,(0.9^k-0.8^k)\\0.8^k\end{pmatrix}.
$$
:eqlabel:`eq_mdl-transient-closed-form`

在 $k=0$ 时，长度为 1 的向量由两个长度约为 40 的特征分量之差形成。两个分量每步都衰减，但由于 $0.8^k$ 比 $0.9^k$ 下降更快，抵消被瓦解，和起初增长。第一个分量 $40(0.9^k-0.8^k)$ 在其对 $k$ 的导数消失时达到峰值，即 $(9/8)^k=\ln 0.8/\ln 0.9$ 处，发生于 $k\approx6.4$，高度约为 $10.8$。:numref:`fig_mdl-la-transient-cancel` 说明了 $k=0$ 和 $k=6$ 时的两个分量。为对比，一般界 :eqref:`eq_mdl-nonnormal-power-bound` 对单位特征向量有 $\kappa_2(\mathbf{V})=80$ 并预测 $\|\mathbf{M}^6\|_2\le 80\cdot 0.9^6\approx42.5$。界成立，但与真实峰值 $10.8$ 相比保守了四倍。

![$\mathbf M^k\mathbf e_2$ 在衰减前的增长。左：在 $k=0$ 时，单位向量 $\mathbf e_2$ 是两个长度约为 40、几乎互相抵消的特征分量之差。右：六步后，两个分量分别衰减了 $0.9^6$ 和 $0.8^6$，抵消被打破，产生一个超过十倍长度的向量。垂直轴被拉伸约 30 倍；按比例绘制时，$\mathbf v_1$ 与 $\mathbf v_2$ 仅相隔 $1.4^\circ$。](../img/mdl-la-transient-cancel.svg)
:label:`fig_mdl-la-transient-cancel`

让我们数值上检查此计算，并将 $\mathbf M$ 与具有完全相同特征值但为正规矩阵的对角矩阵 $\boldsymbol{\Lambda}=\operatorname{diag}(0.9,0.8)$ 相比。

```{.python .input #mdl-eigendecomposition-nonnormal-transient}
M = np.array([[0.9, 4.0], [0.0, 0.8]])
Lam = np.diag([0.9, 0.8])                   # same eigenvalues, normal
lam, V = np.linalg.eig(M)                   # unit eigenvectors as columns
print('eigenvalues:', lam)
print('coefficients of e_2 on the unit eigenvectors:',
      np.linalg.solve(V, [0., 1.]))
ks = np.arange(61)
norm_M = [np.linalg.norm(np.linalg.matrix_power(M, k), 2) for k in ks]
norm_L = [np.linalg.norm(np.linalg.matrix_power(Lam, k), 2) for k in ks]
k_peak = int(np.argmax(norm_M))
print(f'max ||M^k|| = {norm_M[k_peak]:.3f} at k = {k_peak};  '
      f'max ||Lambda^k|| = {max(norm_L):.3f}')
print(f'kappa_2(V) = {np.linalg.cond(V):.1f}')
```

用单位特征向量表示时，$\mathbf e_2$ 带有约 40 幅值的两个系数，匹配 $40\mathbf v_1$ 和 $\mathbf v_2$ 的长度。谱范数 $\|\mathbf M^k\|_2$ 在 $k=6$ 时攀升到 10.8，而 $\|\boldsymbol\Lambda^k\|_2$ 从不超过其初始值 1。尽管两个矩阵共享相同特征值，正规矩阵从第一步起就收缩，而非正规矩阵在衰减前增长十倍多。:numref:`fig_mdl-la-transient-growth` 的左侧面板在对数尺度上描绘了两条轨迹；峰值之后，两条曲线最终以相同斜率 $\log 0.9$ 下降，正如 Gelfand 公式所保证的。

![左：特征值 0.9 和 0.8 的 $\|\mathbf M^k\|_2$ 与 $\|\boldsymbol\Lambda^k\|_2$；$\mathbf M$ 在 $k=6$ 时攀升到 10.8，随后两条曲线都以斜率 $\log 0.9$ 衰减。右：$\varepsilon=0.05,0.1,0.2,0.4$ 的 $\varepsilon$-伪谱；围绕正规矩阵 $\boldsymbol\Lambda$，它们只是半径为 $\varepsilon$ 的圆盘，而围绕 $\mathbf M`，它们远凸出单位圆。](../img/mdl-la-transient-growth.svg)
:label:`fig_mdl-la-transient-growth`

### 伪谱
:label:`subsec_mdl-pseudospectra`

本小节为非正规性添加一个诊断工具，而非新现象，初读时可跳过。除暂态增长外，非正规性的第二个症状是特征值对小扰动极其敏感。为使该敏感性可见，*$\varepsilon$-伪谱*（$\varepsilon$-pseudospectrum）收集每个复数，它成为 $\mathbf A+\mathbf E$ 的一个特征值，其中 $\mathbf E` 的谱范数至多为 $\varepsilon$。方便的是，同一集合可直接从 *逆解*（resolvent）$(z\mathbf I-\mathbf A)^{-1}$ 计算：

$$
\begin{aligned}
\Lambda_\varepsilon(\mathbf A)
&=\{z\in\mathbb C:z\text{ is an eigenvalue of }\mathbf A+\mathbf E
       \text{ for some }\|\mathbf E\|_2\le\varepsilon\} \\
&=\{z\in\mathbb C:\|(z\mathbf I-\mathbf A)^{-1}\|_2\ge1/\varepsilon\},
\end{aligned}
$$
:eqlabel:`eq_mdl-pseudospectrum`

其中逆解范数在 $\mathbf A` 自身的特征值处取为无穷大。证明这两种描述的等价性是练习 :exref:`ex_mdl-eigendecomposition-pseudospectra-transient-growth`。对正规矩阵，逆解范数在 $z$ 处仅为 $z$ 到最近特征值距离的倒数，所以 $\Lambda_\varepsilon(\mathbf A)` 只是围绕特征值的半径 $\varepsilon$ 圆盘并集。对像 $\mathbf M` 这样的非正规矩阵，逆解范数可能大得多，我们可以在单位圆上的 $z=1` 处检验。

```{.python .input #mdl-eigendecomposition-pseudospectra}
I = np.eye(2)
print(f'||(I - M)^-1||      = {np.linalg.norm(np.linalg.inv(I - M), 2):.1f}')
print(f'||(I - Lambda)^-1|| = {np.linalg.norm(np.linalg.inv(I - Lam), 2):.1f}')
```

对 $\boldsymbol\Lambda`，逆解范数为 10，即 1 到特征值 0.9 距离 0.1 的倒数。对 $\mathbf M`，它跳升到 200.3：大小为 $1/200.3\approx0.005$ 的微小扰动即可将 $\mathbf M` 的一个特征值推上单位圆，而 $\boldsymbol\Lambda` 需要大二十倍、大小 0.1 的扰动（右侧面板 :numref:`fig_mdl-la-transient-growth`）。由于浮点舍入作用于矩阵条目类似小扰动，强非正规矩阵的数值计算特征值可能出人意料地不准确。:numref:`sec_mdl-linear-algebra-further-reading` 沿着这条线索，通过 Kreiss 矩阵定理进一步讨论。

### 雅可比乘积
:label:`subsec_mdl-jacobian-products`

至此，我们一直反复用*同一*矩阵乘向量。循环神经网络（:numref:`sec_bptt`）甚至打破了这一假设。一个循环层按 $\mathbf h_t=\phi(\mathbf W\mathbf h_{t-1}+\cdots)` 更新其隐藏状态，在每个步骤使用相同的权重矩阵 $\mathbf W`，然而通过时间的反向传播将梯度乘以逐步雅可比矩阵序列 $\mathbf D_t=\partial\mathbf h_t/\partial\mathbf h_{t-1}`：

$$
\nabla_{\mathbf h_0}\mathcal L
   = \mathbf D_1^\top\mathbf D_2^\top\cdots\mathbf D_T^\top
   \,\nabla_{\mathbf h_T}\mathcal L .
$$

由于非线性 $\phi$ 在每个步骤的不同隐藏状态下计算，雅可比矩阵 $\mathbf D_1,\ldots,\mathbf D_T` 是不同的矩阵，单个矩阵幂的理论不再适用。

事实上，各因子的谱半径对其乘积一无所知。考虑两个 $2\times2$ 矩阵

$$
\mathbf D_1=\begin{pmatrix}0&2\\0&0\end{pmatrix},
\qquad
\mathbf D_2=\begin{pmatrix}0&0\\2&0\end{pmatrix},
\qquad
\mathbf D_2\mathbf D_1=\begin{pmatrix}0&0\\0&4\end{pmatrix}.
$$

$\mathbf D_1` 与 $\mathbf D_2$ 均为幂零且 $\rho=0$，所以任一矩阵的幂在第二步即消失。然而它们的乘积有 $\rho=4`：$\mathbf D_1` 将第二个坐标复制到第一个并加倍，$\mathbf D_2` 再将其原样复制回去并再次加倍。

因此，研究迭代线性映射时，区分三个不同量很有帮助。*谱半径*给出一个固定矩阵幂的渐近增长率。*谱范数*对任意变化矩阵的有限乘积给出上界，因为次乘性给出 $\|\mathbf D_T\cdots\mathbf D_1\|_2\le\prod_t\|\mathbf D_t\|_2`（在我们的例子中，$4\le2\cdot2`）。最后，*最大李雅普诺夫指数*

$$
\mu=\lim_{T\to\infty}\frac1T\log\|\mathbf D_T\cdots\mathbf D_1\mathbf x_0\|
$$

衡量沿变化矩阵长乘积的每步平均对数增长率。当因子是独立同分布的随机矩阵时，在温和条件下该极限几乎 surely 存在 :cite:`Furstenberg.Kesten.1960`。

当梯度沿一系列 $\mu>0$ 的雅可比矩阵向后传递时，它指数增长并爆炸；当 $\mu<0` 时，它指数收缩并消失 :cite:`bengio1994learning,Pascanu.Mikolov.Bengio.2013`。注意，深度学习中的标准补救措施针对范数和雅可比矩阵，而非特征值。正交初始化 :cite:`Saxe.McClelland.Ganguli.2014` 选择一个正交权重矩阵，使线性递归在每个步骤保持每个向量的欧几里得长度，这是比 $\rho=1` 更强的保证。梯度裁剪直接在反向传播后限制梯度的范数。LSTM 和 GRU 等门控架构改变了雅可比矩阵本身，沿选定方向创建因子接近 1 的通路（:numref:`subsec_bptt-gradient-pathologies`）。

### 初始化时的随机矩阵
:label:`subsec_mdl-random-matrices`

初始化神经网络的随机权重矩阵的谱半径和谱范数有多大？考虑一个 $n\times n$ 矩阵 $\mathbf A`，具有独立标准高斯条目，称为实 *Ginibre 组合*（real Ginibre ensemble）:cite:`Ginibre.1965`。当 $n\to\infty` 时，按 $1/\sqrt n$ 重缩的特征值均匀分布在复平面的单位圆上。这是 *圆规律*（circular law），:citet:`Tao.Vu.2010` 证明其对独立同分布、均值 0、方差 1 的条目普遍成立。圆规律告诉我们几乎所有特征值的位置，尽管它本身不排除少数离群特征值。一个独立定理建立没有离群特征值逃出单位圆，所以 $\rho(\mathbf A)/\sqrt n\to1` 几乎 surely 成立 :cite:`Geman.1986`。

谱范数的行为则截然不同：$\|\mathbf A\|_2/\sqrt n\to2` :cite:`Yin.Bai.Krishnaiah.1988`。这是 :numref:`subsec_mdl-sample-covariance-mp` 中的 Marchenko–Pastur 定律的一个特例，纵横比 $c=1`：$\tfrac1n\mathbf A^\top\mathbf A$ 的最大特征值收敛到上边缘 $(1+\sqrt c)^2=4`，而 $\|\mathbf A\|_2^2$ 仅为该特征值的 $n` 倍。即使在 $n=1000` 时，单次抽样也紧邻两个渐近极限。

```{.python .input #mdl-eigendecomposition-random-matrices-at-initialization}
n = 1000
A = np.random.randn(n, n)
print(f'rho(A) / sqrt(n)       = {np.abs(np.linalg.eigvals(A)).max() / n ** 0.5:.3f}')
print(f'sigma_max(A) / sqrt(n) = {np.linalg.norm(A, 2) / n ** 0.5:.3f}')
```

在大 $n$ 处，谱半径落在 $\sqrt n` 以内几个百分点，而最大伸展接近 $2\sqrt n`：随机高斯矩阵拉伸某些向量的程度是其特征值所暗示的两倍。标准初始化方案将随机权重除以 $\sqrt{\textrm{fan-in}}$，原因完全不同。若条目方差为 $1/n`，则每个固定向量 $\mathbf x` 都有 $\mathbb E\|\mathbf A\mathbf x\|^2=\|\mathbf x\|^2`，因此平方长度平均保持。谱半径接近 1 仅为副作用，且如 :numref:`subsec_mdl-jacobian-products` 所示，它不控制不同矩阵的乘积。出人意料的是，具有此精确缩放的独立矩阵长乘积会*收缩*典型向量，给出 $\mu<0`，尽管每个单独因子平均保持平方长度。原因在于对数的凹性：对单位向量 $\mathbf x`，$\log\|\mathbf A\mathbf x\|^2$ 的期望严格低于 $\|\mathbf A\mathbf x\|^2` 期望的对数（即 $\log 1=0`），且正是对数在深度乘积中相加（练习 :exref:`ex_mdl-eigendecomposition-lyapunov-random-products`）。

非正规矩阵 $\mathbf M` 和随机高斯矩阵指向同一结论：特征值几乎不告诉我们矩阵在有限步内拉伸向量多少，对矩形矩阵，特征值甚至不存在。为直接测量伸展，对任意形状的矩阵，我们转向下一节的奇异值 :numref:`sec_mdl-svd-low-rank`。

## 总结

即使不分解矩阵，格肖加林圆盘也能直接从条目定位其特征值，幂迭代以几何速率 $|\lambda_2/\lambda_1|^k$ 提取主特征对，是 PageRank 的机制。谱半径 $\rho(\mathbf A)` 单独支配单个固定矩阵幂的长期速率，而不止这些：非正规矩阵在衰减前可能剧烈增长，且单个因子的特征值对变化矩阵的乘积一无所知。对变化映射的乘积，谱范数界定有限步，最大李雅普诺夫指数给出平均长期速率。初始化时的随机 $n\times n` 高斯矩阵使特征值与伸展之间的差距具体化：其谱半径接近 $\sqrt n`，而其谱范数接近 $2\sqrt n`。

## 练习

1. **谱半径与范数。** 谱半径从下方界限每个矩阵的每个幂，对正规矩阵它还从上方界限。
    1. 证明对每个方阵 $\mathbf A` 和每个 $k\ge1` 都有 $\rho(\mathbf A)\le\|\mathbf A^k\|_2^{1/k}`。
    1. 链 :eqref:`eq_mdl-normal-power-norm` 使用了两个未证明事实。证明对每个酉 $\mathbf U` 和每个方阵 $\mathbf X` 都有 $\|\mathbf U\mathbf X\mathbf U^*\|_2=\|\mathbf X\|_2`，且对角矩阵的谱范数为其对角线条目最大模长。
    1. 证明 :eqref:`eq_mdl-normal-power-norm` 的逆命题不成立：找一个 $3\times3` 矩阵，它不正规但对每个 $k\ge1` 满足 $\|\mathbf A^k\|_2=\rho(\mathbf A)^k`。
    1. 对给定 $t>0`，构造一个可对角化 $2\times2` 矩阵，其谱半径为 $1/2` 且 $\|\mathbf A\|_2>t`。
   :exlabel:`ex_mdl-eigendecomposition-spectral-radius-norms`

1. [code] **幂迭代速率。** 令 $\mathbf S` 为 :numref:`fig_mdl-la-power-iter` 中的矩阵。
    1. 由 :eqref:`eq_mdl-power-iter`，迭代与 $\mathbf v_1` 之间的错配以速率 $|\lambda_2/\lambda_1|=1/3` 衰减。多少次迭代可将其缩小 100 倍？
    1. 令 $\mathbf A` 为对称矩阵，$\mathbf v_1` 为特征值 $\lambda_1` 的单位特征向量，且令 $\mathbf x=\mathbf v_1+\delta\mathbf u`，其中 $\mathbf u` 为与 $\mathbf v_1` 正交的单位向量。证明 :numref:`subsec_mdl-rayleigh` 的 Rayleigh 商满足 $R(\mathbf x)-\lambda_1=O(\delta^2)`，不含与 $\delta` 线性的项。因此幂迭代的 Rayleigh 商以何种速率趋近 $\lambda_1`？该论证何处用到 $\mathbf A` 对称？
    1. 从随机起点出发，对 $\left(\begin{smallmatrix}1&0.1\\0.1&1\end{smallmatrix}\right)` 重复 :numref:`fig_mdl-la-power-iter` 的实验，其特征向量与 $\mathbf S` 相同且特征值为 1.1 和 0.9。对 30 步，在对数尺度上描绘到 $\mathbf v_1` 角度的正弦值与 Rayleigh 商误差。预测两条斜率及各误差缩小 100 倍所需步数，并解释为何该矩阵收敛比 $\mathbf S` 慢得多。
   :exlabel:`ex_mdl-eigendecomposition-power-iteration-rates`

1. [code] **伪谱与暂态增长。** ● 令 $\mathbf M` 为非正规矩阵 :eqref:`eq_mdl-nonnormal-example`，$\boldsymbol\Lambda=\operatorname{diag}(0.9,0.8)` 为具有相同特征值的正规矩阵，如 :numref:`subsec_mdl-transient-growth`。
    1. 证明 :eqref:`eq_mdl-pseudospectrum` 中两个集合的等价性。首先证明 $\|(z\mathbf I-\mathbf A)^{-1}\|_2=1/\sigma_{\min}(z\mathbf I-\mathbf A)$，其中 $\sigma_{\min}(\mathbf X)=\min_{\|\mathbf x\|=1}\|\mathbf X\mathbf x\|$。对一个包含，取单位向量 $\mathbf u,\mathbf v` 使 $(z\mathbf I-\mathbf A)\mathbf v=\sigma\mathbf u`，$\sigma=\sigma_{\min}(z\mathbf I-\mathbf A)`，并证明 $z` 是 $\mathbf A+\sigma\mathbf u\mathbf v^*` 的特征值。对另一个包含，将 $(z\mathbf I-\mathbf A)\mathbf x=\mathbf E\mathbf x` 应用到 $\mathbf A+\mathbf E` 的一个特征向量 $\mathbf x` 上。使用 :numref:`subsec_mdl-pseudospectra` 中打印的逆解范数，有多大的扰动使 $z=1` 成为被扰动 $\mathbf M` 的一个特征值，对 $\boldsymbol\Lambda` 又为多少？
    1. 假设对所有 $k\ge0` 都有 $\|\mathbf A^k\|_2\le K_0`。证明对 $|z|>1`，级数 $\sum_{k\ge0}\mathbf A^k/z^{k+1}` 收敛到 $(z\mathbf I-\mathbf A)^{-1}`，并由此得出
      $$
      \sup_{k\ge0}\|\mathbf A^k\|_2\;\ge\;K(\mathbf A)=\sup_{|z|>1}\,(|z|-1)\,\|(z\mathbf I-\mathbf A)^{-1}\|_2 .
      $$
      量 $K(\mathbf A)` 称为 Kreiss 常数。用伪谱重述该界：若 $\Lambda_\varepsilon(\mathbf A)` 包含单位圆外距离 $\delta` 处的一点，则某个 $\mathbf A` 的幂必有多大？
    1. 在 $|z|>1` 的 $z` 网格上数值计算 $K(\mathbf M)`，并与 :numref:`subsec_mdl-transient-growth` 中打印的最大 $\|\mathbf M^k\|_2` 比较。手算 $K(\boldsymbol\Lambda)`。
   :exlabel:`ex_mdl-eigendecomposition-pseudospectra-transient-growth`

1. [code] **PageRank 中的阻尼。** ● 令 $\mathbf P` 为 $n\times n` 列随机矩阵，$\mathbf G=\alpha\mathbf P+(1-\alpha)\tfrac1n\mathbf 1\mathbf 1^\top` 为 :numref:`subsec_mdl-pagerank` 中的阻尼矩阵，$0<\alpha<1`。
    1. 令 $\mathbf P\mathbf x=\lambda\mathbf x`。证明当 $\lambda\neq1` 时 $\mathbf 1^\top\mathbf x=0`，且当 $\mathbf 1^\top\mathbf x=0` 时 $\mathbf G\mathbf x=\alpha\lambda\mathbf x`。
    1. $\mathbf P` 的特征值 1 可能重复，如链接分离成不连通口袋时。你可使用每个列随机 $\mathbf P` 对特征值 1 都有一个非负特征向量（平稳分布）。证明此特征空间中满足 $\mathbf 1^\top\mathbf x=0` 的向量 $\mathbf x` 构成一个维度比特征空间少一的子空间。得出：对可对角化 $\mathbf P`，$\mathbf G` 的特征值为 $1$ 和 $\alpha\lambda_2(\mathbf P),\ldots,\alpha\lambda_n(\mathbf P)`，这给出了 :citet:`Haveliwala.Kamvar.2003` 的界 $|\lambda_2(\mathbf G)|\le\alpha`。
    1. 四页成环链接，$1\to2\to3\to4\to1`。找出其链接矩阵 $\mathbf P` 的特征值。为何从第 1 页开始的无阻尼幂迭代永不趋稳？
    1. 对 (c) 中的环路，$\alpha=0.85`，从第 1 页开始对 $\mathbf G` 运行幂迭代，计数直到 $\ell_1` 距平稳分布低于 $10^{-8` 的迭代次数。与 (b) 的预测 $0.85^k\le10^{-8` 比较。
    1. 数值检查 :numref:`subsec_mdl-pagerank` 中的三页示例：$\mathbf G` 的特征值除特征值 1 外均为 $\mathbf P` 特征值的 $\alpha` 倍，且平稳分布从 $(0.3,0.4,0.3)` 移动到约 $(0.303,0.394,0.303)`。为何阻尼使其趋向均匀？
   :exlabel:`ex_mdl-eigendecomposition-pagerank-damping`

1. [code] **随机乘积的李雅普诺夫指数。** ●● 令 $\mathbf D_1,\mathbf D_2,\ldots` 为独立 $n\times n` 矩阵，具有独立 $\mathcal N(0,1/n)` 条目，这是宽网络在扇入初始化时雅可比矩阵的线性模型，并令 $\mathbf x_0` 为单位向量。由 :numref:`subsec_mdl-random-matrices`，对大 $n` 各因子谱半径接近 1。:numref:`subsec_mdl-jacobian-products` 以其最大李雅普诺夫指数概括乘积的增长

   $$
   \mu=\lim_{T\to\infty}\frac1T\log\|\mathbf D_T\cdots\mathbf D_1\mathbf x_0\|,
   $$

   由 Furstenberg–Kesten 定理，几乎 surely 存在。
    1. 证明对每个固定 $\mathbf x` 都有 $\mathbb E\|\mathbf D\mathbf x\|^2=\|\mathbf x\|^2`，因此此缩放平均保持平方范数。
    1. 令 $\mathbf u_0=\mathbf x_0`，$\mathbf u_t=\mathbf x_t/\|\mathbf x_t\|`，其中 $\mathbf x_t=\mathbf D_t\cdots\mathbf D_1\mathbf x_0`。给定 $\mathbf D_1,\ldots,\mathbf D_{t-1}`，分布 $n\|\mathbf D_t\mathbf u_{t-1}\|^2` 为何？用答案将 $\log\|\mathbf D_T\cdots\mathbf D_1\mathbf x_0\|` 写为独立项之和。用 $\mathbb E\log\chi^2_n=\psi(n/2)+\log2`（$\psi` 为 Digamma 函数），推导 :citet:`Cohen.Newman.1984` 的闭式

      $$
      \mu=\tfrac12\bigl(\psi(n/2)+\log2-\log n\bigr).
      $$

    1. 证明对每个 $n` 都 $\mu<0`，尽管 (a) 成立。对 $n=1` 评估闭式，使用 $\psi(1/2)=-\gamma_{\textrm E}-2\log2`，其中欧拉常数 $\gamma_{\textrm E}\approx0.5772`。用 $\psi(x)=\log x-\tfrac1{2x}+O(x^{-2})`，显示对大 $n` 有 $\mu\approx-1/(2n)`。
    1. 对 $n\in\{1,2,5,50` 模拟 $T=10^4` 步并重归一化，将测得的指数与 (b) 及单个因子的谱半径和最大奇异值的对数相比较。在宽度 50、深度 100 的线性网络中在此初始化下，典型输入缩小了多少倍？此比较对 :numref:`subsec_mdl-jacobian-products` 的三个量有何说明？
   :exlabel:`ex_mdl-eigendecomposition-lyapunov-random-products`

[Discussions](https://d2l.discourse.group/t/36876)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §33.4]{.kicker}

Spectra in Practice<br>**Gershgorin discs · power iteration & PageRank · non-normal transient growth · Jacobian products · random matrices**
:::
:::

::: {.slide title="Billion-Row Matrices and Misleading Eigenvalues"}
[Motivation]{.kicker}

::: {.cols .vc}
::: {.col}
- **Scale Prohibits $O(n^3)$ Factoring:** At web or LLM scale, only matrix–vector products $\mathbf{A}\mathbf{v}$ are affordable.
- **Finite-Step Transient Growth:** Even when all $|\lambda_i| < 1$, non-normal powers $\|\mathbf{M}^k\|_2$ can balloon ten-fold before decaying.
- **Changing BPTT Jacobians:** Recurrent backprop multiplies $T$ different matrices $\mathbf{D}_1^\top\cdots\mathbf{D}_T^\top$ where individual eigenvalues promise nothing.
:::

::: {.col .fig .big}
@fig:ch33-la-three-challenges
:::
:::
:::

::: {.slide title="Gershgorin Discs Bound Eigenvalues From Entries"}
[Locating Eigenvalues]{.kicker}

::: {.cols .vc}
::: {.col}
- **Row-Sum Discs:** For each row $i$ of $\mathbf{A}$, define disc $\mathcal{D}_i$ with center $a_{ii}$ and radius $r_i = \sum_{j \neq i} |a_{ij}|$.
- **Three-Line Proof:** If $\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$ and $|v_i| = \max_j |v_j| > 0$, row $i$ gives $(\lambda - a_{ii})v_i = \sum_{j \neq i} a_{ij}v_j$, so:
  $$|\lambda - a_{ii}| \le \sum_{j \neq i} |a_{ij}|\,\frac{|v_j|}{|v_i|} \le r_i$$
- **Connected Components & Diagonal Dominance:** A disjoint union of $m$ discs traps $m$ eigenvalues; if $a_{ii} > r_i$ for all $i$, $0 \notin \bigcup_i \mathcal{D}_i$ so $\mathbf{A}$ is invertible (and PD if symmetric).
:::

::: {.col .fig}
![](../img/mdl-la-gershgorin.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="Verifying Gershgorin Discs on a 3×3 Matrix"}
[Locating Eigenvalues]{.kicker}

For $\mathbf{A} = \left(\begin{smallmatrix}4&1&0\\-1&4&0.5\\0.5&0&1\end{smallmatrix}\right)$, the two overlapping discs around $4$ trap the complex pair $3.99 \pm 0.96i$, while the isolated disc around $1$ traps $1.03$:

@eigendecomposition-gershgorin-circle-theorem

::: {.d2l-note}
**Near-Tightness:** The complex eigenvalues sit at distance $0.96$ from center $4$, almost touching the radius-$1$ boundary of the first disc.
:::
:::

::: {.slide title="Power Iteration Extracts the Dominant Eigenpair"}
[Computing Eigenvalues at Scale]{.kicker}

::: {.cols .vc}
::: {.col}
- **Repeated Multiplication & Normalization:** When $|\lambda_1| > |\lambda_2| \ge \cdots \ge |\lambda_n|$ and $\mathbf{v}_0 = \sum_i c_i\mathbf{v}_i$ has $c_1 \neq 0$, factoring out $\lambda_1^k$ gives:
  $$\mathbf{A}^k\mathbf{v}_0 = \lambda_1^k\Bigl(c_1\mathbf{v}_1 + \sum_{i \ge 2} c_i\Bigl(\frac{\lambda_i}{\lambda_1}\Bigr)^k \mathbf{v}_i\Bigr)$$
- **Linear Direction Rate ($|\lambda_2/\lambda_1|^k$):** Normalizing $\mathbf{v}_{k+1} = \mathbf{A}\mathbf{v}_k / \|\mathbf{A}\mathbf{v}_k\|$ aligns $\mathbf{v}_k$ with $\mathbf{v}_1$ at geometric rate $|\lambda_2/\lambda_1|$ ($1/3$ per step on $\mathbf{S} = \left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$).
- **Squared Rayleigh Rate ($|\lambda_2/\lambda_1|^{2k}$):** For symmetric $\mathbf{A}$, orthogonal eigenvectors make a $\delta$ angle error shift $R(\mathbf{v}_k)$ by only $O(\delta^2)$ ($1/9$ per step on $\mathbf{S}$).
:::

::: {.col .fig}
![](../img/mdl-la-power-iter.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="Power Iteration in Code and When It Fails"}
[Power Iteration]{.kicker}

On a positive $5 \times 5$ matrix, 200 power-iteration steps recover $|\lambda_1|$ to 10 decimal places, whereas matrices with a complex conjugate top pair never settle in direction:

@eigendecomposition-power-iteration

::: {.d2l-note .warn}
**Positive vs. Gaussian Matrices:** Across $10{,}000$ random $5 \times 5$ draws, uniform positive matrices have a real strictly dominant eigenvalue $100\%$ of the time (gap ratio $0.14$–$0.37$), whereas standard Gaussian matrices have a complex dominant pair $\sim 40\%$ of the time, causing the norm ratio to oscillate forever.
:::
:::

::: {.slide title="PageRank and the Perron–Frobenius Theorem"}
[Web-Scale Eigenvectors]{.kicker}

::: {.cols .vc}
::: {.col}
- **Perron–Frobenius:** Any strictly positive matrix has a unique, real, strictly dominant eigenvalue $\lambda_1 = \rho(\mathbf{A})$ with a positive eigenvector.
- **Damped Google Matrix ($\alpha = 0.85$):** Mixing column-stochastic $\mathbf{P}$ with uniform teleportation $\mathbf{G} = \alpha\mathbf{P} + (1-\alpha)\tfrac{1}{n}\mathbf{1}\mathbf{1}^\top$ breaks dead ends and cycles, bounding $|\lambda_2(\mathbf{G})| \le 0.85$.
- **Sparse Sweep:** Evaluates $\mathbf{G}\mathbf{p} = \alpha\mathbf{P}\mathbf{p} + \tfrac{1-\alpha}{n}\mathbf{1}$ in $O(\text{edges})$.
:::

::: {.col .fig .big}
@fig:ch33-la-pagerank-damping
:::
:::
:::

::: {.slide title="The Spectral Radius Governs Only the Distant Limit"}
[Iteration & Stability]{.kicker}

::: {.cols .vc}
::: {.col}
- **Gelfand's Formula:** $\rho(\mathbf{A}) = \max_i |\lambda_i| = \lim_{k\to\infty} \|\mathbf{A}^k\|^{1/k}$ sets only the asymptotic $k \to \infty$ rate.
- **Why $\rho \le 1$ Fails at Finite $k$:** The shear $\mathbf{T}$ has $\rho = 1$ yet $\|\mathbf{T}^k\|_2 \sim k \to \infty$, and $\mathbf{J}_2(0.99)$ has $\rho = 0.99 < 1$ yet climbs to $37$ at $k = 100$.
:::

::: {.col .fig .big}
@fig:ch33-la-gelfand-vs-finite
:::
:::
:::

::: {.slide title="Normal Matrices vs. Non-Normal Amplification"}
[Normal vs. Non-Normal Maps]{.kicker}

::: {.cols .vc}
::: {.col}
- **Normal ($\mathbf{A}^\top\mathbf{A} = \mathbf{A}\mathbf{A}^\top$):** Unitary eigenbasis $\mathbf{A} = \mathbf{U}\boldsymbol{\Lambda}\mathbf{U}^*$ guarantees $\|\mathbf{A}^k\|_2 = \rho(\mathbf{A})^k$ at every step $k$.
- **Non-Normal Bound:** When eigenvectors are non-orthogonal, $\|\mathbf{A}^k\|_2 \le \kappa_2(\mathbf{V})\rho(\mathbf{A})^k$.
- **Unraveling Cancellation:** Nearly parallel eigenvectors ($\kappa_2(\mathbf{V}) \gg 1$) cause huge cancelling components at $k = 0$ to decouple at finite $k$.
:::

::: {.col .fig .big}
@fig:ch33-la-normal-vs-nonnormal
:::
:::
:::

::: {.slide title="Transient Growth From Nearly Parallel Eigenvectors"}
[Non-Normal Dynamics]{.kicker}

::: {.cols .vc}
::: {.col}
- **Distinct Eigenvalues Inside the Unit Disc:** $\mathbf{M} = \left(\begin{smallmatrix}0.9&4\\0&0.8\end{smallmatrix}\right)$ has $\lambda_1 = 0.9$ and $\lambda_2 = 0.8$, with eigenvectors $\mathbf{v}_1 = (1, 0)$ and $\mathbf{v}_2 = (-40, 1)$ separated by only $1.4^\circ$.
- **Unraveling Cancellation:** Writing $\mathbf{e}_2 = (0, 1) = 40\mathbf{v}_1 + \mathbf{v}_2$ gives:
  $$\mathbf{M}^k\mathbf{e}_2 = \begin{bmatrix}40(0.9^k - 0.8^k) \\ 0.8^k\end{bmatrix}$$
- **Ten-Fold Peak at $k = 6$:** Because $0.8^k$ decays faster than $0.9^k$, the difference peaks at $\|\mathbf{M}^6\|_2 \approx 10.8$ before decaying.
:::

::: {.col .fig}
![](../img/mdl-la-transient-cancel.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="Comparing Non-Normal M Against Normal Λ in Code"}
[Non-Normal Dynamics]{.kicker}

Even though $\mathbf{M} = \left(\begin{smallmatrix}0.9&4\\0&0.8\end{smallmatrix}\right)$ and $\boldsymbol{\Lambda} = \operatorname{diag}(0.9, 0.8)$ share the exact same eigenvalues, $\boldsymbol{\Lambda}^k$ contracts monotonically from step 1 while $\mathbf{M}^k$ amplifies ten-fold:

@mdl-eigendecomposition-nonnormal-transient
:::

::: {.slide title="Pseudospectra and Eigenvalue Sensitivity"}
[Non-Normal Diagnostics]{.kicker}

::: {.cols .vc}
::: {.col}
- **$\varepsilon$-Pseudospectrum $\Lambda_\varepsilon(\mathbf{A})$:** The set of all $z \in \mathbb{C}$ that are eigenvalues of $\mathbf{A} + \mathbf{E}$ for some perturbation $\|\mathbf{E}\|_2 \le \varepsilon$, equivalently where the resolvent norm satisfies:
  $$\|(z\mathbf{I} - \mathbf{A})^{-1}\|_2 \ge \frac{1}{\varepsilon}$$
- **Normal Discs vs. Non-Normal Bulge:** At $z = 1$, $\|(\mathbf{I} - \boldsymbol{\Lambda})^{-1}\|_2 = 1/(1 - 0.9) = 10$, whereas $\|(\mathbf{I} - \mathbf{M})^{-1}\|_2 = 200.3$: a tiny perturbation of size $\varepsilon \approx 0.005$ pushes an eigenvalue of $\mathbf{M}$ onto the unit circle.
:::

::: {.col .fig}
![](../img/mdl-la-transient-growth.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="Products of Changing Jacobians in Recurrent Networks"}
[Backpropagation Through Time]{.kicker}

::: {.cols .vc}
::: {.col}
- **Changing Jacobians in BPTT:** Backprop multiplies $T$ distinct per-step matrices $\nabla_{\mathbf{h}_0}\mathcal{L} = \mathbf{D}_1^\top\mathbf{D}_2^\top\cdots\mathbf{D}_T^\top\nabla_{\mathbf{h}_T}\mathcal{L}$.
- **Zero Spectral Radius Can Still Explode:** Nilpotent $\mathbf{D}_1 = \left(\begin{smallmatrix}0&2\\0&0\end{smallmatrix}\right)$ and $\mathbf{D}_2 = \left(\begin{smallmatrix}0&0\\2&0\end{smallmatrix}\right)$ both have $\rho = 0$, yet $\mathbf{D}_2\mathbf{D}_1 = \operatorname{diag}(0, 4)$ has $\rho = 4$ and explodes as $4^{T/2}$.
:::

::: {.col .fig .big}
@fig:ch33-la-bptt-nilpotent
:::
:::
:::

::: {.slide title="Three Quantities for Iterated Linear Maps"}
[Stability Hierarchy]{.kicker}

::: {.cols .vc}
::: {.col}
- **Spectral Radius $\rho(\mathbf{A})$:** Asymptotic $k \to \infty$ growth rate of powers of *one fixed* matrix.
- **Spectral Norm $\|\mathbf{A}\|_2 = \sigma_1$:** Worst-case 1-step stretch; bounds finite products $\|\mathbf{D}_T\cdots\mathbf{D}_1\|_2 \le \prod_t \|\mathbf{D}_t\|_2$.
- **Top Lyapunov Exponent $\mu$:** Long-run exponential rate $\lim_{T\to\infty}\frac{1}{T}\log\|\mathbf{D}_T\cdots\mathbf{D}_1\mathbf{x}_0\|$ of changing matrices.
:::

::: {.col .fig .big}
@fig:ch33-la-stability-hierarchy
:::
:::
:::

::: {.slide title="Random Weight Matrices at Initialization"}
[Random Matrix Theory]{.kicker}

::: {.cols .vc}
::: {.col}
- **Circular Law vs. $2\times$ Stretch:** An $n \times n$ Gaussian matrix has $\rho(\mathbf{A}) \approx \sqrt{n}$ but maximum stretch $\|\mathbf{A}\|_2 \approx 2\sqrt{n}$.
- **Deep Product Paradox ($\mu < 0$):** Fan-in scaling $\mathcal{N}(0, 1/n)$ preserves $\mathbb{E}\|\mathbf{D}\mathbf{x}\|^2 = \|\mathbf{x}\|^2$, yet concavity of $\log$ causes deep products to shrink at rate $\mu \approx -1/(2n)$.

@mdl-eigendecomposition-random-matrices-at-initialization
:::

::: {.col .fig}
@fig:ch33-la-random-matrix-gap
:::
:::
:::

::: {.slide title="Why Deep Learning Needs Singular Values Next"}
[Bridge to SVD]{.kicker}

::: {.cols .vc}
::: {.col}
- **Four Gaps Eigenvalues Cannot Fill:** Rectangular layers ($m \neq n$), defective shears, non-normal transient growth, and the $2\times$ stretch gap in random Gaussian weights.
- **The SVD Remedy (§{sec_mdl-svd-low-rank}):** Separate orthonormal input ($\mathbf{V}$) and output ($\mathbf{U}$) bases decompose *every* matrix into non-negative stretches $\sigma_1 \ge \sigma_2 \ge \cdots \ge 0$.
:::

::: {.col .fig .big}
@fig:ch33-la-eigen-to-svd-bridge
:::
:::
:::

::: {.slide title="Concept Check: Discs, Power Iteration & Stability"}
[Concept Check]{.kicker}

1. **Gershgorin Invertibility:** Use Gershgorin discs to explain at a glance why $\mathbf{A} = \left(\begin{smallmatrix}5&-1&1\\2&6&-1\\0&1&4\end{smallmatrix}\right)$ is guaranteed to be invertible without computing its determinant.
2. **Power Iteration Rate:** For symmetric $\mathbf{S}$ with eigenvalues $\lambda_1 = 3$ and $\lambda_2 = 1$, by what factor does the Rayleigh quotient error $3 - R(\mathbf{v}_k)$ shrink per power-iteration step?
3. **Spectral Radius vs. Norm:** Does $\rho(\mathbf{A}) \le 1$ guarantee that $\|\mathbf{A}^k\|_2$ stays bounded for all $k \ge 1$? Give a $2 \times 2$ counterexample.

::: {.d2l-note .fragment .fade-up}
**Answers:**
**1.** The three row discs have centers $5, 6, 4$ and radii $2, 3, 1$; since $a_{ii} > r_i$ in every row, all discs lie strictly in $\operatorname{Re}(z) \ge 3 > 0$, so $0$ cannot be an eigenvalue and $\mathbf{A}$ is invertible.
**2.** Direction error shrinks by $|\lambda_2/\lambda_1| = 1/3$ per step, while the Rayleigh quotient error shrinks at the squared rate $(1/3)^2 = 1/9$ per step.
**3.** No: the defective shear $\mathbf{T} = \left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$ has $\rho(\mathbf{T}) = 1$, yet $\mathbf{T}^k = \left(\begin{smallmatrix}1&k\\0&1\end{smallmatrix}\right)$ has $\|\mathbf{T}^k\|_2 \sim k \to \infty$.
:::
:::

::: {.slide title="Summary: Spectra in Practice"}
[Key Takeaways]{.kicker}

::: {.cols .vc}
::: {.col}
- **Locating & Extracting Eigenvalues:** Gershgorin discs bound spectra in $O(n^2)$, power iteration converges at $|\lambda_2/\lambda_1|^k$, and PageRank damping caps $|\lambda_2(\mathbf{G})| \le 0.85$.
- **Stability Beyond Eigenvalues:** Non-normal matrices grow up to $\kappa_2(\mathbf{V})\rho(\mathbf{A})^k$, changing BPTT Jacobians require spectral norms and gates, and Gaussian matrices stretch by $2\sqrt{n}$.
:::

::: {.col .fig .big}
@fig:ch33-la-spectra-summary
:::
:::
:::
