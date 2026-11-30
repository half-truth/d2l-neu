```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 线性回归
:label:`sec_linear_regression`

假设你想根据一套房屋的建筑面积和房龄估计它的售价。与把输入归入离散类别的分类不同，*回归*（regression）预测的是连续的数值量。寻找一条把定量输入映射为数值输出的规则，有着两百年的显赫渊源。1805 年，Adrien-Marie Legendre 发表了*最小二乘法*（method of least squares），用含噪的天文观测确定彗星轨道 :cite:`Legendre.1805`；四年之后，Carl Friedrich Gauss 从概率论出发为最小二乘奠基——他追问：测量误差应当服从什么分布，才能使最小二乘拟合成为最可能的那一个——由此得到了高斯分布 :cite:`Gauss.1809`（他早在 1801 年就用了这个方法：在 newly-discovered 的矮行星谷神星隐入太阳眩光之后，重新定位了它）。

如今，从临床风险评分、需求预测，到目标检测器的边界框输出头，回归无处不在。更妙的是，*线性回归*（linear regression）——预测值为输入的仿射组合——在一个简单到可以完全手工分析的场景中，引入了深度学习的几乎全部核心概念。把它看作计算图，线性回归就是一个单个人工神经元：一个只有一个输出单元的*全连接层*（fully connected layer）。本节中，我们给出模型与平方损失的表述，用正规方程解析求解、用*小批量随机梯度下降*（minibatch stochastic gradient descent，深度学习的主力优化器）迭代求解，把向量化的数组运算与 Python 循环进行基准对比，并把损失函数与不同噪声分布下的最大似然估计联系起来。

```{.python .input #linear-regression}
%%tab mxnet
import time
import numpy as np
from mxnet import np as mnp, npx
npx.set_np()
```

```{.python .input #linear-regression}
%%tab pytorch
import time
import numpy as np
import torch
```

```{.python .input #linear-regression}
%%tab tensorflow
import time
import numpy as np
import tensorflow as tf
```

```{.python .input #linear-regression}
%%tab jax
import time
import jax
from jax import numpy as jnp
import numpy as np
```

## 模型与损失

### 特征与标签

要根据面积（平方米）和房龄（年）估计一套房屋的售价，我们收集一个历史成交的*训练数据集*（training dataset）。记录中的每套房是一个*样本*（example，或*数据点*、*sample*、*实例*）。我们想预测的量——这里是价格——是*标签*（label，或*目标*（target）），而预测所依据的可测量属性（面积和房龄）是*特征*（feature，或*协变量*（covariate））。

假设数据集包含 $n$ 个样本。我们以 $i \in \{1, \ldots, n\}$ 索引，记 $\mathbf{x}^{(i)} = (x_1^{(i)}, x_2^{(i)})^\top \in \mathbb{R}^2$ 为第 $i^{\textrm{th}}$套房的特征向量，$y^{(i)} \in \mathbb{R}$ 为其成交价。更一般地，当每个样本由 $d$ 个特征描述时，$\mathbf{x}^{(i)} \in \mathbb{R}^d$，整个数据集就是配对集合 $\{(\mathbf{x}^{(1)}, y^{(1)}), \ldots, (\mathbf{x}^{(n)}, y^{(n)})\}$。

### 线性模型
:label:`subsec_linear_model`

每种监督学习方法都从*模型类*（model class）出发：一个把特征映射为预测的参数化函数族。线性假设认为，目标可以用特征的加权和加一个偏移来近似：

$$\textrm{price} = w_{\textrm{area}} \cdot \textrm{area} + w_{\textrm{age}} \cdot \textrm{age} + b.$$
:eqlabel:`eq_price-area`

这里 $w_{\textrm{area}}$ 和 $w_{\textrm{age}}$ 是*权重*（weight），$b$ 是*偏置*（bias，也叫*偏移*（offset）或*截距*（intercept））。每个权重决定其特征的边际影响——在房龄固定时，每多一平方米建筑面积，预测价格变化多少——而偏置 $b$ 在所有特征为零时锚定预测。即便现实中没有面积为零的房子，保留 $b$ 也必不可少：没有它，拟合出的平面被强制穿过原点，模型能表达的函数将大受限制。严格来说，:eqref:`eq_price-area` 是特征的*仿射*（affine）函数（一个线性映射加一个常数平移），不过机器学习界普遍把它称为线性模型。

有 $d$ 个特征时，模型的预测 $\hat{y}$（帽号用来区分估计值与观测标签 $y$）形如

$$\hat{y} = w_1 x_1 + \cdots + w_d x_d + b = \mathbf{w}^\top \mathbf{x} + b,$$
:eqlabel:`eq_linreg-y`

其中 $\mathbf{w} = (w_1, \ldots, w_d)^\top \in \mathbb{R}^d$ 把权重收进一个列向量。当我们一次对全部 $n$ 个样本求模型输出时，把特征向量 $\mathbf{x}^{(i)}$ 作为*设计矩阵*（design matrix）$\mathbf{X} \in \mathbb{R}^{n \times d}$ 的行堆叠，把预测 $\hat{y}^{(i)}$ 收进列向量 $\hat{\mathbf{y}} \in \mathbb{R}^n$：

$$\hat{\mathbf{y}} = \mathbf{X} \mathbf{w} + b,$$
:eqlabel:`eq_linreg-y-vec`

其中标量偏置 $b$ 通过广播（broadcasting）加到 $\mathbf{X}\mathbf{w}$ 的每个分量上（:numref:`subsec_broadcasting`）。:numref:`fig_linreg_design_matrix` 展示了涉及的形状。寻找最佳线性预测器，于是归结为寻找使 $\hat{\mathbf{y}}$ 尽可能接近观测标签 $\mathbf{y} = (y^{(1)}, \ldots, y^{(n)})^\top$ 的参数 $(\mathbf{w}, b) \in \mathbb{R}^d \times \mathbb{R}$。即便特征与标签之间的真实关系只是近似线性、且被未测因素和测量噪声污染，线性模型也常常能提供一个快速、可解释、竞争力惊人的基线。

![$\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b$ 中的形状，以 $n = 6$ 个样本、$d = 3$ 个特征绘制。$\mathbf{X}$ 的每一行是一个样本，产生 $\hat{\mathbf{y}}$ 中的一个分量（阴影）；$\mathbf{w}$ 的每个分量对应一列，标量 $b$ 广播到全部 $n$ 个分量。](../img/mdl-linreg-design-matrix.svg)
:label:`fig_linreg_design_matrix`

### 平方损失
:label:`subsec_linear-regression-loss-function`

在搜索最佳参数之前，我们需要一个定量度量，衡量任一候选 $(\mathbf{w}, b)$ 偏离观测标签的程度。*损失函数*（loss function）给预测 $\hat{y}$ 与真值 $y$ 之间的差距分配一个非负惩罚，两者一致时惩罚为零。对回归，标准选择是*平方误差*（squared error）：

$$l^{(i)}(\mathbf{w}, b) = \frac{1}{2} \left(\hat{y}^{(i)} - y^{(i)}\right)^2.$$
:eqlabel:`eq_mse`

因子 $\frac{1}{2}$ 纯粹是美观上的方便：它抵消了对平方求导时落下来的因子 $2$，而不改变最小值的位置。因为差值 $\hat{y}^{(i)} - y^{(i)}$ 被平方，同幅度的低估与高估受到对称的惩罚，而大偏差受到的惩罚远重于小偏差：偏差 $3$ 的预测，损失是偏差 $1$ 的九倍。几何上（:numref:`fig_fit_linreg`），每个残差 $\hat{y}^{(i)} - y^{(i)}$ 是数据点到回归线的竖直距离，$2\,l^{(i)}$ 是以这条竖直线段为边长构成的正方形的面积。

![通过最小化竖直残差的平方和来拟合直线。](../img/fit-linreg.svg)
:label:`fig_fit_linreg`

要在全部 $n$ 个训练样本上为 $(\mathbf{w}, b)$ 打分，我们把逐样本损失取平均，得到经验*损失*（或*代价*、*目标*）：

$$
\begin{aligned}
L(\mathbf{w}, b) &= \frac{1}{n} \sum_{i=1}^n l^{(i)}(\mathbf{w}, b) = \frac{1}{n} \sum_{i=1}^n \frac{1}{2}\left(\mathbf{w}^\top \mathbf{x}^{(i)} + b - y^{(i)}\right)^2 \\
&= \frac{1}{2n} \|\mathbf{X}\mathbf{w} + b - \mathbf{y}\|_2^2.
\end{aligned}
$$

除以 $n$ 把目标放到逐样本的尺度上，这样数据集翻倍不会让损失或其梯度的数值翻倍。训练模型意味着求解优化问题

$$\mathbf{w}^*, b^* = \operatorname*{argmin}_{\mathbf{w},\, b}\  L(\mathbf{w}, b).$$

由于误差被平方，偏差 $10$ 的预测受到的惩罚是偏差 $1$ 的一百倍，因此单个损坏的标签就能主导整个拟合。想看它有多严重：把二十个点放在直线 $y = 2x$ 上，把其中一个标签破坏成 $y^{(6)} = 10{,}000$（比如数据录入手误），然后用两种方式拟合过原点的直线 $\hat{y} = wx$：其一是闭式的平方损失最小化器 $w = \sum_i x^{(i)} y^{(i)} / \sum_i (x^{(i)})^2$，其二是在精细的候选斜率网格上最小化*平均绝对误差*（mean absolute error）$\frac{1}{n}\sum_i |w x^{(i)} - y^{(i)}|$：

```{.python .input #linear-regression-loss-function}
x = np.arange(1.0, 21.0)
y = 2 * x
y[5] = 10000                            # corrupt a single label
w_sq = (x * y).sum() / (x * x).sum()    # squared-loss minimizer
w_grid = np.linspace(0, 30, 3001)       # slopes 0, 0.01, ..., 30
mae = np.abs(w_grid[:, None] * x - y).mean(axis=1)
w_mae = w_grid[mae.argmin()]            # MAE minimizer on the grid
print(f'true w: 2.00, squared loss: {w_sq:.2f}, MAE: {w_mae:.2f}')
```

二十个点里一个被破坏的点，就把平方损失的斜率从 $2.00$ 一路拽到 $22.88$，而绝对误差的斜率纹丝不动，仍是 $2.00$。在平方损失下，一个近 $10{,}000$ 的误差压过了其余十九个干净点的合力；在绝对误差下，它的拉力只线性增长，十九个干净点轻松把它否决掉。哪种行为可取，取决于我们预期标签中的噪声是哪种类型——我们将在 :numref:`subsec_normal_distribution_and_squared_loss` 从第一性原理回答这个问题。

## 最小化损失

有 $d$ 个特征、$n$ 个样本时，怎么找到 $(\mathbf{w}^*, b^*)$？线性回归是机器学习中极少数兼有精确闭式公式和可扩展迭代优化器的模型之一。对比两者，就能看清深度学习为何压倒性地偏爱迭代梯度法。

### 正规方程
:label:`subsec_linear-regression-analytic-solution`

首先，可以在设计矩阵后追加一列常数 $1$，把标量偏置 $b$ 吸收进权重向量：每个输入变为 $(\mathbf{x}^{(i)}, 1)^\top \in \mathbb{R}^{d+1}$，参数向量变为 $(\mathbf{w}, b)^\top \in \mathbb{R}^{d+1}$（或者等价地，把 $\mathbf{X}$ 和 $\mathbf{y}$ 都按样本均值中心化；见练习 :exref:`ex_linear-regression-centering`）。在这一增广记号下，损失就是

$$L(\mathbf{w}) = \frac{1}{2n} \|\mathbf{y} - \mathbf{X}\mathbf{w}\|_2^2.$$

只要 $\mathbf{X}^\top\mathbf{X}$ 可逆（当且仅当 $\mathbf{X}$ 的列线性无关，要求 $n \geq d$），我们就能用纯代数——配平方而不求导——找到它的全局最小。定义 $\hat{\mathbf{w}} = (\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top\mathbf{y}$，于是 $\mathbf{X}^\top\mathbf{X}\hat{\mathbf{w}} = \mathbf{X}^\top\mathbf{y}$。在范数内部加减 $\mathbf{X}\hat{\mathbf{w}}$ 并展开平方，得到

$$
\begin{aligned}
\|\mathbf{y} - \mathbf{X}\mathbf{w}\|_2^2
&= \|(\mathbf{y} - \mathbf{X}\hat{\mathbf{w}}) + \mathbf{X}(\hat{\mathbf{w}} - \mathbf{w})\|_2^2 \\
&= \|\mathbf{y} - \mathbf{X}\hat{\mathbf{w}}\|_2^2 + \|\mathbf{X}(\hat{\mathbf{w}} - \mathbf{w})\|_2^2 + 2(\mathbf{y} - \mathbf{X}\hat{\mathbf{w}})^\top\mathbf{X}(\hat{\mathbf{w}} - \mathbf{w}).
\end{aligned}
$$
:eqlabel:`eq_linreg-pythagoras`

看末尾的交叉项：

$$(\mathbf{y} - \mathbf{X}\hat{\mathbf{w}})^\top\mathbf{X} = (\mathbf{X}^\top\mathbf{y} - \mathbf{X}^\top\mathbf{X}\hat{\mathbf{w}})^\top = \mathbf{0}^\top.$$

它对*每一个* $\mathbf{w}$ 都恒为零。剩下的就是两个非负平方范数之和。第一项 $\|\mathbf{y} - \mathbf{X}\hat{\mathbf{w}}\|_2^2$ 完全不依赖 $\mathbf{w}$；第二项 $\|\mathbf{X}(\hat{\mathbf{w}} - \mathbf{w})\|_2^2$ 当且仅当 $\mathbf{w} = \hat{\mathbf{w}}$ 时为零（因为 $\mathbf{X}$ 列满秩）。于是 $\hat{\mathbf{w}}$ 是唯一的全局最小化器。我们也可以用微积分得到同一个方程：令梯度 $\nabla_{\mathbf{w}} L(\mathbf{w}) = -\frac{1}{n}\mathbf{X}^\top(\mathbf{y} - \mathbf{X}\mathbf{w})$ 为零，便得到经典的*正规方程*（normal equations）：

$$\mathbf{X}^\top \mathbf{X}\, \mathbf{w}^* = \mathbf{X}^\top \mathbf{y}, \qquad \textrm{or} \qquad \mathbf{w}^* = (\mathbf{X}^\top \mathbf{X})^{-1}\mathbf{X}^\top \mathbf{y}.$$

当 $\mathbf{X}$ 的列线性相关时（例如两个特征冗余，或 $d > n$），$\mathbf{X}^\top\mathbf{X}$ 奇异：最小二乘最小化器仍然存在，但有无穷多个权重向量达到同样的最小损失（练习 :exref:`ex_linear-regression-singular-design-matrix`）。

写代码时，你几乎永远不应该显式地构造 $(\mathbf{X}^\top\mathbf{X})^{-1}$；专用的最小二乘求解器（`lstsq`）使用 QR 或 SVD 分解，在相近开销下数值稳定性好得多。我们用 :numref:`sec_calculus` 中的三点直线模型验证正规方程：输入 $0, 1, 2$，标签 $1, 1, 0$，增广行 $(1, \textrm{input})$，于是 $\hat{\mathbf{w}} = (w_1, w_2)^\top = (7/6, -1/2)^\top$（先截距后斜率）。我们同时验证残差向量 $\mathbf{r} = \mathbf{X}\hat{\mathbf{w}} - \mathbf{y} = (1/6, -1/3, 1/6)^\top$ 在 `float32` 精度下满足 $\mathbf{X}^\top\mathbf{r} = \mathbf{0}$：

```{.python .input #linear-regression-the-normal-equations}
%%tab pytorch
X = torch.tensor([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])  # rows (1, input)
y = torch.tensor([[1.0], [1.0], [0.0]])
w_hat = torch.linalg.lstsq(X, y).solution
r = X @ w_hat - y                                       # errors
print('w_hat:', tuple(round(float(v), 4) for v in w_hat[:, 0]))
print('r:', tuple(round(float(v), 4) for v in r[:, 0]))
print(f'max |X^T r|: {float((X.T @ r).abs().max()):.0e}')
```

```{.python .input #linear-regression-the-normal-equations}
%%tab tensorflow
X = tf.constant([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])  # rows (1, input)
y = tf.constant([[1.0], [1.0], [0.0]])
w_hat = tf.linalg.lstsq(X, y, fast=False)      # do not form X^T X
r = X @ w_hat - y                                      # errors
print('w_hat:', tuple(round(float(v), 4) for v in w_hat[:, 0]))
print('r:', tuple(round(float(v), 4) for v in r[:, 0]))
XTr = tf.transpose(X) @ r
print(f'max |X^T r|: {float(tf.reduce_max(tf.abs(XTr))):.0e}')
```

```{.python .input #linear-regression-the-normal-equations}
%%tab jax
X = jnp.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])  # rows (1, input)
y = jnp.array([[1.0], [1.0], [0.0]])
w_hat = jnp.linalg.lstsq(X, y)[0]
r = X @ w_hat - y                                    # errors
print('w_hat:', tuple(round(float(v), 4) for v in w_hat[:, 0]))
print('r:', tuple(round(float(v), 4) for v in r[:, 0]))
print(f'max |X^T r|: {float(jnp.abs(X.T @ r).max()):.0e}')
```

```{.python .input #linear-regression-the-normal-equations}
%%tab mxnet
X = mnp.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])  # rows (1, input)
y = mnp.array([[1.0], [1.0], [0.0]])
w_hat = mnp.linalg.lstsq(X, y, rcond=None)[0]
r = X @ w_hat - y                                    # errors
print('w_hat:', tuple(round(float(v), 4) for v in w_hat[:, 0]))
print('r:', tuple(round(float(v), 4) for v in r[:, 0]))
print(f'max |X^T r|: {float(mnp.abs(X.T @ r).max()):.0e}')
```

### 最小二乘作为投影

这些方程为何叫*正规*（normal）方程？带消失交叉项的恒等式 :eqref:`eq_linreg-pythagoras` 其实就是 $\mathbb{R}^n$ 中的勾股定理（:numref:`fig_linreg_projection`）。当 $\mathbf{w}$ 遍历 $\mathbb{R}^d$ 时，可能的预测向量 $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w}$ 扫出 $\mathbb{R}^n$ 的一个 $d$ 维子空间：$\mathbf{X}$ 的列空间（或张成空间）。通常观测到的标签向量 $\mathbf{y} \in \mathbb{R}^n$ 并不在该子空间中，因为 $d$ 个特征列的线性组合无法复现全部 $n$ 个含噪观测。

![$\mathbb{R}^n$ 中的正交投影视角下的最小二乘。$\mathbf{X}$ 的列空间包含每个预测向量 $\mathbf{X}\mathbf{w}$；离 $\mathbf{y}$ 最近的点是正交投影 $\hat{\mathbf{y}} = \mathbf{X}\hat{\mathbf{w}}$，其残差 $\mathbf{y} - \hat{\mathbf{y}}$ 与 $\mathbf{X}$ 的每一列垂直（正交）。](../img/mdl-linreg-projection.svg)
:label:`fig_linreg_projection`

最小化 $\|\mathbf{y} - \mathbf{X}\mathbf{w}\|_2^2$，就是在 $\mathbf{X}$ 的列空间中找欧氏距离上离 $\mathbf{y}$ 最近的点 $\hat{\mathbf{y}} = \mathbf{X}\hat{\mathbf{w}}$。由初等几何，平坦子空间中最近的点就是 $\mathbf{y}$ 在该子空间上的*正交投影*：差向量 $\mathbf{y} - \mathbf{X}\hat{\mathbf{w}}$ 与 $\mathbf{X}$ 的每一列都垂直（*正交*）的那个唯一点。要求 $\mathbf{y} - \mathbf{X}\hat{\mathbf{w}}$ 与 $\mathbf{X}$ 的所有列正交，写作 $\mathbf{X}^\top(\mathbf{y} - \mathbf{X}\hat{\mathbf{w}}) = \mathbf{0}$——这正是正规方程。

### 小批量随机梯度下降
:label:`subsec_linear-regression-minibatch-sgd`

既然线性回归有一行代码的解析解，为何不就此打住？两个障碍使闭式解在现代深度学习中无能为力：

1. **计算上的伸缩性：** 构造 $\mathbf{X}^\top\mathbf{X} \in \mathbb{R}^{d \times d}$ 需要 $O(nd^2)$ 次运算，求解 $d \times d$ 方程组需要 $O(d^3)$ 次。当数据集有数百万样本、模型有数百万乃至数十亿参数时，存储或求逆一个 $d \times d$ 矩阵完全不可行。
2. **非线性：** 一旦把平方损失换成其他目标（如 :numref:`chap_classification` 中的交叉熵），或者堆叠非线性的隐藏层（:numref:`chap_perceptrons`），闭式解就根本不存在了。

于是，我们改用*梯度下降*（gradient descent）及其随机变体，迭代地训练几乎所有深度学习模型。回忆 :numref:`sec_calculus`：梯度 $\nabla L(\mathbf{w}, b)$ 指向损失上升最陡的方向。朝*相反*的方向迈步就能降低损失；然而计算完整梯度 $\nabla L(\mathbf{w}, b) = \frac{1}{n}\sum_{i=1}^n \nabla l^{(i)}(\mathbf{w}, b)$ 需要遍历全部 $n$ 个训练样本，才换得一步参数更新。当 $n = 10^7$ 时，全批梯度下降慢如冰川，统计上也浪费——因为 100 个随机样本上的平均梯度，已经是对一千万样本平均值的可用估计。这个估计有多准，取决于样本的大小，而不取决于它所来自的数据集的大小。

*小批量随机梯度下降*（minibatch SGD）正是利用了这种统计冗余。在每一步 $t$，我们从 $\{1, \ldots, n\}$ 中抽取一个大小为 $|\mathcal{B}|$ 的小随机*小批量*（minibatch）$\mathcal{B}_t$，只在 $\mathcal{B}_t$ 上平均损失梯度，然后用正的*学习率*（learning rate，步长）$\eta > 0$ 更新参数：

$$(\mathbf{w}, b) \leftarrow (\mathbf{w}, b) - \frac{\eta}{|\mathcal{B}|} \sum_{i \in \mathcal{B}_t} \partial_{(\mathbf{w}, b)}\, l^{(i)}(\mathbf{w}, b).$$

由于 $\mathcal{B}_t$ 从训练集均匀抽样，小批量梯度是真实全批梯度的*无偏估计*（unbiased estimator），标准误差以 $1/\sqrt{|\mathcal{B}|}$ 衰减。对平方损失 :eqref:`eq_mse` 下的线性回归，显式求导 $l^{(i)} = \frac{1}{2}(\mathbf{w}^\top\mathbf{x}^{(i)} + b - y^{(i)})^2$ 即得更新规则

$$
\begin{aligned}
\mathbf{w} &\leftarrow \mathbf{w} - \frac{\eta}{|\mathcal{B}|} \sum_{i \in \mathcal{B}_t} \mathbf{x}^{(i)} \left(\mathbf{w}^\top \mathbf{x}^{(i)} + b - y^{(i)}\right),\\
b &\leftarrow b - \frac{\eta}{|\mathcal{B}|} \sum_{i \in \mathcal{B}_t} \left(\mathbf{w}^\top \mathbf{x}^{(i)} + b - y^{(i)}\right).
\end{aligned}
$$
:eqlabel:`eq_linreg_batch_update`

看每一项做了什么：标量 $\mathbf{w}^\top\mathbf{x}^{(i)} + b - y^{(i)}$ 是样本 $i$ 上的带符号预测误差。如果模型预测偏高（$\hat{y}^{(i)} > y^{(i)}$），更新就从 $\mathbf{w}$ 中减去 $\mathbf{x}^{(i)}$ 的若干倍并把 $b$ 往下拨，把下一次预测拉近 $y^{(i)}$。还要注意一个概念上的区分：$\mathbf{w}$ 和 $b$ 是通过优化学习到的*模型参数*，而小批量大小 $|\mathcal{B}|$ 和学习率 $\eta$ 是训练开始前就选定的*超参数*（并在留出的验证数据上调优，见 :numref:`sec_generalization_basics`）。

### 梯度噪声与学习率

小批量 SGD 的轨迹与全批梯度下降相比如何？考虑经验损失 $L(\mathbf{w})$ 在最小二乘解 $\hat{\mathbf{w}}$ 附近的等高线（:numref:`fig_linreg_gd_sgd`）。全批梯度下降每一步都计算 $L$ 在全部 $n$ 个样本上的梯度，沿椭圆等高线平滑地走向最小值 $\hat{\mathbf{w}}$（前提是 $\eta$ 大到不会冲过头而发散）。

小批量 SGD 走的是另一条路。即使在全局最小值 $\hat{\mathbf{w}}$ 处——全体 $n$ 个样本的平均梯度为零——单个含噪样本仍有非零残差 $\hat{y}^{(i)} - y^{(i)} \neq 0$，而随机的小批量 $\mathcal{B}_t$ 的逐样本梯度几乎从不恰好抵消为零。于是，在恒定学习率 $\eta$ 下，小批量 SGD迅速下降到 $\hat{\mathbf{w}}$ 附近的小邻域，然后永远在一个围绕 $\hat{\mathbf{w}}$、平方半径按 $\eta / |\mathcal{B}|$ 伸缩的*噪声球*（noise ball）内持续波动。

![全批梯度下降（黑）沿 $L$ 的梯度平滑行进到最小值 $\hat{\mathbf{w}}$，每步遍历全部 $n$ 个样本一次。小批量 SGD（彩色）每遍用 $n/|\mathcal{B}|$ 步廉价的噪声梯度估计，迅速下降到 $\hat{\mathbf{w}}$ 附近的小噪声球内；学习率缩为四分之一（右）使球缩小。](../img/mdl-linreg-gd-sgd.svg)
:label:`fig_linreg_gd_sgd`

减半 $\eta$ 或加倍 $|\mathcal{B}|$ 都能缩小这个终态噪声球；训练中让 $\eta \to 0$ 衰减，则能让迭代点稳定在 $\hat{\mathbf{w}}$ 上（:numref:`chap_optimization`）。但实践中，把训练损失压到小数点后十位很少是可取的：我们的最终目标是在*未见*数据上的低误差，而 $\hat{\mathbf{w}}$ 本身就带着 $1/\sqrt{n}$ 量级的统计估计误差，落在这个统计不确定性之内的小幅优化抖动，不损失任何泛化能力。

### 为速度向量化

实现小批量更新 :eqref:`eq_linreg_batch_update` 时，千万不要在 Python 里逐个循环样本 $i \in \mathcal{B}_t$。相反，我们要把计算*向量化*（vectorize）：把整个小批量前向计算和梯度更新表示成数组与矩阵运算，分派给 C++/CUDA 库，在 SIMD 向量单元或 GPU 核心上并行执行。

为直观体会差别，我们来做个基准测试：用权重 $\mathbf{w} = (2, -3.4)^\top$、偏置 $b = 4.2$ 预测 $n = 1{,}000$ 个样本的标签——先在 Python `for` 循环中逐个样本计算，再用一次矩阵乘法 `X @ w + b` 同时算出全部 $1{,}000$ 个：

```{.python .input #linear-regression-vectorization-for-speed-1}
%%tab pytorch
n = 1000
X = torch.ones(n, 2)                # the values do not affect the timing
w = torch.tensor([[2.0], [-3.4]])
b = 4.2
# Wait until the device has finished (CUDA runs asynchronously)
wait = lambda x: torch.cuda.synchronize() if torch.cuda.is_available() else None
```

```{.python .input #linear-regression-vectorization-for-speed-1}
%%tab tensorflow
n = 1000
X = tf.ones((n, 2))                 # the values do not affect the timing
w = tf.constant([[2.0], [-3.4]])
b = 4.2
# Wait until all devices have finished (a GPU runs asynchronously)
wait = lambda x: tf.test.experimental.sync_devices()
```

```{.python .input #linear-regression-vectorization-for-speed-1}
%%tab jax
n = 1000
X = jnp.ones((n, 2))                # the values do not affect the timing
w = jnp.array([[2.0], [-3.4]])
b = 4.2
wait = jax.block_until_ready        # JAX returns before it has finished
```

```{.python .input #linear-regression-vectorization-for-speed-1}
%%tab mxnet
n = 1000
X = mnp.ones((n, 2))                # the values do not affect the timing
w = mnp.array([[2.0], [-3.4]])
b = 4.2
wait = lambda x: npx.waitall()      # MXNet returns before it has finished
```

我们的计时辅助函数 `seconds` 先跑一次预热调用（吸收一次性的初始化与 JIT 编译开销），并在停表之前调用 `wait`，因为 GPU 与加速器框架是异步派发操作的，可能在硬件仍在计算时就返回到 Python。

```{.python .input #linear-regression-vectorization-for-speed-2}
def seconds(f):
    """Time one call of f, after a warm-up call."""
    wait(f())
    start = time.perf_counter()
    wait(f())
    return time.perf_counter() - start
```

```{.python .input #linear-regression-vectorization-for-speed-3}
loop = seconds(lambda: [X[i:i + 1] @ w + b for i in range(n)])
vectorized = seconds(lambda: X @ w + b)
print(f'one example at a time: {loop * 1e3:8.3f} ms')
print(f'all examples at once:  {vectorized * 1e3:8.3f} ms')
print(f'speedup: {loop / vectorized:.0f}x')
```

尽管两条路径执行的是同样的算术，一次向量化调用算出全部 $1{,}000$ 个预测，比逐个循环快数百倍。循环方式在每个样本上都要付出 Python 解释器开销和内核启动延迟；而矩阵乘法只付一次开销，就把整批交给单个编译好的线性代数例程。在全书各处，"对小批量向量化"——把 $n$ 个内积 $\mathbf{w}^\top\mathbf{x}^{(i)}$ 变成一个矩阵-向量乘积 $\mathbf{X}\mathbf{w}$——是写出高速深度学习代码的头号要诀。

## 平方损失与高斯噪声
:label:`subsec_normal_distribution_and_squared_loss`

到目前为止，我们以几何上的方便和求导的整洁为由，引出了平方误差损失 $\frac{1}{2}(\hat{y} - y)^2$。现在来回答高斯那个更深的问题：*对数据作出怎样的概率假设，才能使最小化平方误差成为统计上的最优做法？*

### 正态分布

回忆均值 $\mu$、方差 $\sigma^2$（标准差 $\sigma$）的正态（高斯）分布，其概率密度为

$$p(x) = \frac{1}{\sqrt{2 \pi \sigma^2}} \exp\left(-\frac{1}{2 \sigma^2} (x - \mu)^2\right).$$

这条密度曲线是以 $\mu$ 为中心的对称钟形曲线，宽度由标准差 $\sigma$ 决定（约 68% 的概率落在距均值 $\sigma$ 之内，约 95% 落在 $2\sigma$ 之内）。由于*平方*偏差 $(x - \mu)^2$ 出现在负指数里，极端偏差的概率小到可以忽略：偏离均值 $5\sigma$ 的取值，其密度只有峰值的 $e^{-12.5} \approx 4 \times 10^{-6}$ 倍。我们写 $\epsilon \sim \mathcal{N}(\mu, \sigma^2)$ 表示服从正态分布的随机变量。由于许多小的独立扰动之和趋向正态分布（:numref:`subsec_mdl-gaussian-clt`），高斯分布是表现良好的测量噪声的自然默认模型。

形式上，带加性高斯噪声的线性回归假设每个观测标签都是线性信号加一个独立的正态噪声项：

$$y = \mathbf{w}^\top \mathbf{x} + b + \epsilon, \quad \epsilon \sim \mathcal{N}(0, \sigma^2).$$

在此模型下，条件均值 $\mathbb{E}[y \mid \mathbf{x}]$ 确实是 $\mathbf{w}^\top \mathbf{x} + b$（与 :numref:`subsec_linear_model` 一致），且标签在直线两侧对称散布，在每个输入 $\mathbf{x}$ 处都有相同的噪声尺度 $\sigma$（:numref:`fig_linreg_gaussian_noise`）。

![高斯噪声模型。对每个输入 $x$，标签 $y$ 从以直线 $wx + b$ 为中心、处处同宽的正态密度 $p(y \mid x)$ 中抽取。](../img/mdl-linreg-gaussian-noise.svg)
:label:`fig_linreg_gaussian_noise`


### 最大似然

在这一加性高斯噪声模型下，给定特征 $\mathbf{x}$，观测标签 $y$ 的条件分布是均值为 $\mathbf{w}^\top\mathbf{x} + b$、方差为 $\sigma^2$ 的正态分布：

$$P(y \mid \mathbf{x}) = \frac{1}{\sqrt{2 \pi \sigma^2}} \exp\left(-\frac{1}{2 \sigma^2} (y - \mathbf{w}^\top \mathbf{x} - b)^2\right).$$

按照*最大似然*（maximum likelihood）原理，我们应当选取 $(\mathbf{w}, b)$，使在给定 $\{\mathbf{x}^{(1)}, \ldots, \mathbf{x}^{(n)}\}$ 的条件下观测到整个数据集 $\{y^{(1)}, \ldots, y^{(n)}\}$ 的条件概率密度最大。假设样本独立抽取，数据集的似然分解为乘积 $\prod_{i=1}^n P(y^{(i)} \mid \mathbf{x}^{(i)})$。最大化一个正的乘积，等价于最小化其负对数，即*负对数似然*（negative log-likelihood）：

$$-\log P(\mathbf{y} \mid \mathbf{X}) = \sum_{i=1}^n \frac{1}{2} \log(2 \pi \sigma^2) + \frac{1}{2 \sigma^2} \sum_{i=1}^n \left(y^{(i)} - \mathbf{w}^\top \mathbf{x}^{(i)} - b\right)^2.$$

细看右边两项。第一项 $\frac{n}{2}\log(2\pi\sigma^2)$ 完全不依赖 $\mathbf{w}$ 或 $b$；第二项正是 $\frac{n}{\sigma^2} L(\mathbf{w}, b)$——我们的均方误差损失乘以正常数 $n/\sigma^2$。因此，在独立同方差的加性高斯噪声下，最小化平方误差损失得到的恰是 $(\mathbf{w}, b)$ 的*最大似然估计*（maximum-likelihood estimator），与 $\sigma^2$ 的取值无关。

### 从噪声模型选择损失
:label:`subsec_linreg-loss-menu`

当噪声*不是*高斯分布时，平方损失会怎样？答案根本不需要似然。固定输入 $\mathbf{x}$，问哪个数 $c$ 最小化期望平方误差 $\mathbb{E}[(y - c)^2 \mid \mathbf{x}]$：令导数 $2(c - \mathbb{E}[y \mid \mathbf{x}])$ 为零，得 $c = \mathbb{E}[y \mid \mathbf{x}]$——条件均值，对任何方差有限的噪声分布都成立。而期望绝对误差 $\mathbb{E}[|y - c| \mid \mathbf{x}]$ 的最小化器是条件*中位数*。把损失倾斜——低估一单位代价 $q$，高估一单位代价 $1 - q$——最小化器就变成 $q$ 分位数；需要"90% 需求水平"甚于均值的预测师们称之为*弹球损失*（pinball loss）。:numref:`subsec_linear-regression-loss-function` 中被破坏的标签正展示了这种差别：均值追着那个巨大的值跑，中位数则无视它。因此，选择损失就是选择模型预测 $y$ 的哪种统计量，无论噪声最终是什么分布。

当高斯噪声*并非*对现实的正确刻画时，最大似然的联系为设计损失函数提供了一条有原则的配方（:numref:`fig_linreg-loss-menu`）：

| 输出类型 | 噪声模型 | 损失（负对数似然） | 预测的统计量 |
|:--|:--|:--|:--|
| 实值、表现良好的噪声 | 高斯 | 平方误差（本节） | $y$ 的均值 |
| 实值、有离群点或重尾 | 拉普拉斯 | 绝对误差（练习 :exref:`ex_linear-regression-laplace-noise`） | $y$ 的中位数 |
| 正值、乘性波动（价格） | $\log y$ 上的高斯 | $\log y$ 上的平方误差（练习 :exref:`ex_linear-regression-beyond-gaussian-noise`） | $\log y$ 的均值 |
| 计数（销量、到达人数） | 泊松 | $\nu(\mathbf{x}) - y \log \nu(\mathbf{x})$（练习 :exref:`ex_linear-regression-counting-apples`） | $y$ 的均值 |

- **重尾离群点（拉普拉斯噪声 $\rightarrow$ $\ell_1$ 损失）：** 若偶尔损坏的测量产生离谱的离群点，$(\hat{y} - y)^2$ 的二次增长会让一个坏数据点把拟合线拽向自己。用拉普拉斯分布 $p(\epsilon) = \frac{1}{2\tau}\exp(-|\epsilon|/\tau)$ 的更重指数尾来建模噪声，负对数似然就变成*绝对误差*（$\ell_1$）损失 $|\hat{y} - y|$（练习 :exref:`ex_linear-regression-laplace-noise`），其梯度无论离群点多远都只有恒定幅度 $\pm 1$。
- **平滑最优与抗离群的结合（Huber 损失）：** 因为 $|\hat{y} - y|$ 在零点有个尖角——导数在 $-1$ 与 $+1$ 之间跳变——实践者常用 *Huber 损失*：对小残差（$|\hat{y} - y| \leq \delta$）接一段二次碗形，对大残差（$|\hat{y} - y| > \delta$）接线性斜坡。
- **计数数据（泊松噪声）：** 当目标 $y \in \{0, 1, 2, \ldots\}$ 是离散计数（如每日到店顾客数）时，泊松似然导出它自己的凸负对数似然（练习 :exref:`ex_linear-regression-counting-apples`）。

![三种回归损失（右），以及前两种在最大似然下对应的噪声密度 $p(\epsilon) \propto \exp(-l(\epsilon))$（左）：平方误差（高斯）与绝对误差（拉普拉斯），Huber 损失介于其间。对数尺度的小图显示拉普拉斯更重的尾部。](../img/mdl-linreg-loss-menu.svg)
:label:`fig_linreg-loss-menu`

## 作为神经网络的线性回归

为了把线性回归与后续章节的深度架构联系起来，可以把它画成一个单层神经网络（:numref:`fig_single_neuron`）。图中，输入特征 $x_1, \ldots, x_d$ 是*输入层*（input layer）中的节点，各自通过自己的突触权重 $w_1, \ldots, w_d$ 连到*输出层*（output layer）中的单个计算单元 $o_1$；后者对加权的输入求和、加上偏置 $b$，输出 $\hat{y} = o_1$。

![线性回归是单层神经网络（单个人工神经元）。](../img/singleneuron.svg)
:label:`fig_single_neuron`

按惯例，我们只计入持有可调参数的层，因此线性回归是一个*一层*网络。由于每个输入特征都连接到输出节点，这一层称为*全连接层*（fully connected layer，或*稠密层*（dense layer））。大脑皮层中的神经元同样在其树突上整合来自数千个突触的加权信号——这一类比启发了 McCulloch 和 Pitts 等早期先驱 :cite:`McCulloch.Pitts.1943`——不过本书关注的始终是把这样的层组合成深度网络的数学与工程。

## 小结

线性回归通过特征的仿射组合预测连续目标，$\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b$，并用均方误差 $L(\mathbf{w}, b) = \frac{1}{2n}\|\mathbf{X}\mathbf{w} + b - \mathbf{y}\|_2^2$ 度量失配。几何上，闭式正规方程 $\mathbf{X}^\top\mathbf{X}\mathbf{w}^* = \mathbf{X}^\top\mathbf{y}$ 把 $\mathbf{y}$ 正交投影到 $\mathbf{X}$ 的列空间上，但构造并求解那个 $d \times d$ 方程组需要 $O(nd^2 + d^3)$ 次运算，且无法推广到非线性网络。小批量随机梯度下降则用小随机批 $\mathcal{B}_t$ 上的向量化矩阵运算更新参数，每步以 $O(|\mathcal{B}|d)$ 的工作量迅速下降到最优解附近的噪声球内。统计上，最小化平方误差等价于加性高斯噪声下的最大似然估计；把高斯模型换成重尾或离散分布，就得到绝对误差、泊松负对数似然等其他损失。

## 练习

1. **截距与中心化。** 给每个输入追加一个常数特征 $1$，就把仿射模型 $\mathbf{w}^\top \mathbf{x} + b$ 变成了 $(\mathbf{x}, 1)$ 上的线性模型。对数据中心化则以另一种方式去掉偏置。设 $\bar{\mathbf{x}}$ 与 $\bar{y}$ 分别为训练集上特征与标签的均值。
    1. 证明平方损失的每个最小化器 $(\hat{\mathbf{w}}, \hat{b})$ 都满足 $\hat{b} = \bar{y} - \hat{\mathbf{w}}^\top \bar{\mathbf{x}}$，并由此推出：带偏置的最小二乘拟合，其误差 $\hat{y}^{(i)} - y^{(i)}$ 之和为零。
    1. 证明 $\hat{\mathbf{w}}$ 是对中心化数据 $(\mathbf{x}^{(i)} - \bar{\mathbf{x}},\, y^{(i)} - \bar{y})$ 的不带偏置最小二乘拟合。
   :exlabel:`ex_linear-regression-centering`

1. **拉普拉斯噪声。** 假设加性噪声 $\epsilon$ 服从尺度为 $1$ 的拉普拉斯分布（见 :numref:`sec_mdl-distributions`），即 $p(\epsilon) = \frac{1}{2} \exp(-|\epsilon|)$。
    1. 写出该模型下数据的负对数似然 $-\log p(\mathbf y \mid \mathbf X)$。
    1. 判断是否存在闭式解。
    1. 以 :eqref:`eq_linreg_batch_update` 的形式写出该损失下 $(\mathbf{w}, b)$ 的小批量随机梯度下降更新，在 $|\cdot|$ 于零处不可导处取 $0$，其余处取其斜率 $\operatorname{sign}(\cdot) = \pm 1$。这类替代品称为*次梯度*（subgradient）。比较在此损失与平方损失下，每个样本的贡献大小如何依赖于其误差。
    1. [code] 把这个更新应用到 :numref:`subsec_linear-regression-loss-function` 的损坏标签数据上（过原点的直线），每步用完整数据集，学习率取 $0.002$，从 $w = 0$ 起迭代 2,000 步。绝对误差的最小化器恰为 $w = 2$。迭代点最终停在哪里？解释它们为何不停在最小化器处，并提出一个补救办法。
   :exlabel:`ex_linear-regression-laplace-noise`

1. **超越高斯噪声。** 假设你用回归来估计房屋或股票的价格。
    1. 直接把价格建模为 $y = \mathbf{w}^\top \mathbf{x} + b + \epsilon$，其中 $\epsilon \sim \mathcal{N}(0, \sigma^2)$，并取 $\sigma = 100{,}000$ 美元。计算模型给预测价为 $50{,}000$ 美元的房子分派负价格的概率。解释为什么没有任何单一 $\sigma$ 能同时适用于这套房子和预测价为 $5{,}000{,}000$ 美元的房子。
    1. 现在改在对数价格上回归：$\log \textrm{price} = \mathbf{w}^\top \mathbf{x} + b + \epsilon$，其中 $\epsilon \sim \mathcal{N}(0, \sigma^2)$ 作用在log尺度上。计算价格的条件均值与条件标准差，并证明二者之比不依赖 $\mathbf{x}$。判断 $\exp(\mathbf{w}^\top \mathbf{x} + b)$ 是不是价格的无偏预测。同样的建模选择正是期权定价的 Black--Scholes 模型的基石 :cite:`Black.Scholes.1973`。
   :exlabel:`ex_linear-regression-beyond-gaussian-noise`

1. **数苹果。** 假设我们想用回归来估计一家杂货店售出苹果的*数量*。
    1. 指出对这种目标使用高斯加性噪声模型的问题。
    1. [泊松分布](https://en.wikipedia.org/wiki/Poisson_distribution)为计数建模：$p(k \mid \nu) = \nu^k e^{-\nu}/k!$，其中 $\nu > 0$ 是速率，$k \in \{0, 1, 2, \ldots\}$ 是观测到的计数。证明 $\mathbb{E}[k] = \nu$。
    1. 推导计数 $k$ 在依赖于特征的速率 $\nu(\mathbf{x})$ 下的负对数似然，舍弃不依赖参数的项，并与 :numref:`subsec_linreg-loss-menu` 中的表格核对。
    1. 比较两种参数化：$\nu(\mathbf{x}) = \mathbf{w}^\top \mathbf{x} + b$ 与 $\log \nu(\mathbf{x}) = \mathbf{w}^\top \mathbf{x} + b$。对每种判断 $\nu(\mathbf{x}) > 0$ 是否对所有输入和参数都成立，并说明其对 (c) 中损失的后果。把第二种参数化下的损失写成 $(\mathbf{w}, b)$ 的形式。
   :exlabel:`ex_linear-regression-counting-apples`

1. [code] **噪声球的大小。** 生成 $n = 1{,}000$ 个样本：两个特征取自 $\mathcal{N}(0, 1)$，标签为 $y = \mathbf{x}^\top \mathbf{w}^* + \epsilon$，其中 $\mathbf{w}^* = (2, -3.4)$、$\epsilon \sim \mathcal{N}(0, 1)$，并用 `lstsq` 计算最小二乘解 $\hat{\mathbf{w}}$。
    1. 不带偏置运行小批量 SGD：从 $\hat{\mathbf{w}}$ 出发，小批量为 10，$\eta = 0.1$，跑 20,000 步。估计迭代点相对 $\hat{\mathbf{w}}$ 的均方距离 $\mathbb{E}\|\mathbf{w} - \hat{\mathbf{w}}\|^2$。
    1. 对 $\eta \in \{0.05, 0.025\}$ 以及小批量大小 20 和 40 重复实验。验证均方距离大致与 $\eta / |\mathcal{B}|$ 成正比。
    1. 为什么该距离不依赖 $\hat{\mathbf{w}}$ 离 $\mathbf{w}^*$ 多远？如果标签完全没有噪声，会有什么变化？


1. **奇异设计矩阵。** ● 列满秩使最小二乘最小化器唯一。假设 $\mathbf{X}^\top \mathbf{X}$ 奇异。
    1. 证明 $\|\mathbf{y} - \mathbf{X}\mathbf{w}\|^2$ 的最小化器仍然存在，并刻画所有最小化器构成的集合。
    1. 把奇异值分解写成 $\mathbf{X} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$，其中 $\mathbf{U}$、$\mathbf{V}$ 正交，$\boldsymbol{\Sigma}$ 是由非负奇异值构成的矩形对角矩阵。Moore--Penrose 伪逆为

       $$\mathbf{X}^{\dagger} = \mathbf{V}\boldsymbol{\Sigma}^{\dagger}\mathbf{U}^\top,$$

       其中 $\boldsymbol{\Sigma}^{\dagger}$ 转置 $\boldsymbol{\Sigma}$ 并取其非零元素的倒数。证明 $\mathbf{X}^{\dagger}\mathbf{y}$ 是 (a) 的集合中范数最小的最小化器。
    1. 从 $\mathbf{w} = \mathbf{0}$ 出发，梯度下降会收敛到哪个最小化器？说明答案对小批量随机梯度下降是否不同。
   :exlabel:`ex_linear-regression-singular-design-matrix`

:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/40)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/258)
:end_tab:

:begin_tab:`tensorflow`
[Discussions](https://d2l.discourse.group/t/259)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/17973)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §2.1]{.kicker}

线性回归：理论、几何与随机优化<br>
**仿射模型 · 平方损失 · 正规方程 · 正交投影 · 小批量 SGD · 高斯最大似然**
:::
:::

::: {.slide title="从特征预测连续量"}
[动机与问题表述]{.kicker}

回归从观测到的协变量预测连续的数值目标：

::: {.cols .vc}
::: {.col}
- **具体任务：** 从 $n$ 条历史成交记录 $\{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^n$ 估计一套房（$150\text{ m}^2$、房龄 $20\text{ years}$）的售价 $y \in \mathbb{R}$。
- **特征与标签：** 每个样本 $i$ 由特征向量 $\mathbf{x}^{(i)} = (x_1^{(i)}, \ldots, x_d^{(i)})^\top \in \mathbb{R}^d$ 与观测标量目标 $y^{(i)} \in \mathbb{R}$ 描述。
- **核心假设：** 平均而言，目标随特征呈仿射组合变化，外加未建模的测量噪声。

::: {.d2l-note}
对历史成交拟合一个平面，就得到闭式的定价规则，可立即推广到任何未见过的房子 $\mathbf{x}$。
:::
:::

::: {.col .fig .big}
![](../img/mdl-linreg-house-prices.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="仿射模型：权重与偏置"}
[模型类]{.kicker}

::: {.cols .vc}
::: {.col}
$$\hat{y} = w_1 x_1 + \cdots + w_d x_d + b = \mathbf{w}^\top \mathbf{x} + b$$

- **边际斜率（$\mathbf{w} \in \mathbb{R}^d$）：** 取 $w_{\textrm{area}} = 3{,}000\text{ \$/m}^2$、$w_{\textrm{age}} = -1{,}000\text{ \$/yr}$，则每多一平方米加 $\$3{,}000$，每多一年房龄减 $\$1{,}000$。
- **截距 / 偏置（$b \in \mathbb{R}$）：** 取 $b = \$50{,}000$，则这套 $150\text{ m}^2$、房龄 $20$ 年的房子定价 $\$480{,}000$；保留 $b$ 使拟合的超平面摆脱原点 $\mathbf{x} = \mathbf{0}$ 的束缚。
:::

::: {.col .fig}
@fig:ch02-lr-affine-plane
:::
:::
:::

::: {.slide title="用设计矩阵在数据集上向量化"}
[矩阵表述]{.kicker}

::: {.cols .vc}
::: {.col}
$$\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b = \tilde{\mathbf{X}}\tilde{\mathbf{w}}$$

- **形状对齐：** 设计矩阵 $\mathbf{X} \in \mathbb{R}^{n \times d}$ 乘列向量 $\mathbf{w} \in \mathbb{R}^{d \times 1}$ 得到形状 $(n, 1)$ 的 $\mathbf{X}\mathbf{w}$，广播把 $b$ 加到全部 $n$ 行上。
- **吸收偏置：** 追加全 1 列 $\tilde{\mathbf{X}} = [\mathbf{X}, \mathbf{1}] \in \mathbb{R}^{n \times (d+1)}$，把仿射映射化简为单个矩阵乘积 $\tilde{\mathbf{X}}\tilde{\mathbf{w}}$。
:::

::: {.col .fig}
@fig:ch02-lr-design-matrix
:::
:::
:::

::: {.slide title="平方误差损失函数"}
[度量失配]{.kicker}

我们把预测 $\hat{y}^{(i)}$ 与观测目标 $y^{(i)}$ 的接近程度，量化为训练集上竖直残差平方之半的平均：

::: {.cols .vc}
::: {.col}
$$L(\mathbf{w}, b) = \frac{1}{2n} \sum_{i=1}^{n} \bigl(\hat{y}^{(i)} - y^{(i)}\bigr)^2$$

- **残差（$r^{(i)} = \hat{y}^{(i)} - y^{(i)}$）：** 直线上的预测点与观测数据点之间带符号的竖直差距。
- **为何有因子 $1/2$：** 纯粹是代数上的方便——它抵消求导时落下的因子 $2$，而 $\operatorname{argmin}_{\mathbf{w}, b} L(\mathbf{w}, b)$ 不变。
- **为何除以 $n$：** 按样本量归一化，使损失及其梯度的数值量纲不随数据集大小改变。
:::

::: {.col .fig}
![](../img/fit-linreg.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="陷阱：平方损失对离群点敏感"}
[统计失效模式]{.kicker}

::: {.cols .vc}
::: {.col}
@linear-regression-loss-function

- **二次拉力 vs. 一人一票：** 把单个标签破坏成 $10{,}000$，就把最小二乘斜率从 $2.00$ 拽到 $22.88$；而平均绝对误差（$\frac{1}{n}\sum_i |\hat{y}^{(i)} - y^{(i)}|$）把每个离群点的次梯度限制在 $\pm 1$，保住 $w = 2.00$。
:::

::: {.col .fig}
@fig:ch02-lr-outlier-pull
:::
:::
:::

::: {.slide title="闭式解：正规方程"}
[解析优化]{.kicker}

在增广记号 $\tilde{\mathbf{X}} = [\mathbf{X}, \mathbf{1}] \in \mathbb{R}^{n \times (d+1)}$ 下，经验损失是一个凸二次碗 $L(\tilde{\mathbf{w}}) = \frac{1}{2n}\|\tilde{\mathbf{X}}\tilde{\mathbf{w}} - \mathbf{y}\|_2^2$：

$$\nabla_{\tilde{\mathbf{w}}} L(\tilde{\mathbf{w}}) = \frac{1}{n}\tilde{\mathbf{X}}^\top\bigl(\tilde{\mathbf{X}}\tilde{\mathbf{w}} - \mathbf{y}\bigr) = \mathbf{0} \quad\Longleftrightarrow\quad \tilde{\mathbf{X}}^\top \tilde{\mathbf{X}}\, \hat{\tilde{\mathbf{w}}} = \tilde{\mathbf{X}}^\top \mathbf{y}$$

- **勾股分解：** 对任一候选 $\tilde{\mathbf{w}}$，围绕解 $\hat{\tilde{\mathbf{w}}}$ 展开 $\|\mathbf{y} - \tilde{\mathbf{X}}\tilde{\mathbf{w}}\|_2^2$，得 $\|\mathbf{y} - \tilde{\mathbf{X}}\hat{\tilde{\mathbf{w}}}\|_2^2 + \|\tilde{\mathbf{X}}(\hat{\tilde{\mathbf{w}}} - \tilde{\mathbf{w}})\|_2^2$，因为交叉项 $(\mathbf{y} - \tilde{\mathbf{X}}\hat{\tilde{\mathbf{w}}})^\top\tilde{\mathbf{X}}$ 恒为零。
- **唯一性条件：** 当 $\tilde{\mathbf{X}}$ 的 $d + 1$ 列线性无关（要求 $n \geq d + 1$）时，Gram 矩阵 $\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}$ 严格正定，$\hat{\tilde{\mathbf{w}}} = (\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}})^{-1}\tilde{\mathbf{X}}^\top\mathbf{y}$ 唯一。
- **共线性（$d > n$ 或特征重复）：** 当 $\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}$ 奇异时，无穷多个权重向量达到完全相同的最小损失；`lstsq` 经 QR 或 SVD 返回最小范数解 $\tilde{\mathbf{X}}^\dagger \mathbf{y}$。
:::

::: {.slide title="算例与矩阵求逆的数值陷阱"}
[代码中的正规方程]{.kicker}

::: {.cols .vc}
::: {.col}
@linear-regression-the-normal-equations

- **为什么永远不要构造 `inv(X.T @ X)`：** 计算 $\mathbf{X}^\top\mathbf{X}$ 会把条件数平方（$\kappa(\mathbf{X}^\top\mathbf{X}) = \kappa(\mathbf{X})^2$）；专用求解器（`lstsq`）以 $O(nd^2)$ 浮点运算经 QR 或 SVD 直接分解 $\mathbf{X}$。
:::

::: {.col .fig}
@fig:ch02-lr-qr-vs-gram
:::
:::
:::

::: {.slide title="几何视角：最小二乘作为正交投影"}
[为何叫"正规"方程]{.kicker}

在观测空间 $\mathbb{R}^n$ 中，变动 $\tilde{\mathbf{w}} \in \mathbb{R}^{d+1}$ 扫出一个 $(d+1)$ 维的平坦子空间——列空间 $\operatorname{col}(\tilde{\mathbf{X}})$：

::: {.cols .vc}
::: {.col}
- **子空间中最近的点：** 含噪的 $\mathbf{y} \in \mathbb{R}^n$ 几乎从不在 $\operatorname{col}(\tilde{\mathbf{X}})$ 中；最小化 $\|\mathbf{y} - \tilde{\mathbf{X}}\tilde{\mathbf{w}}\|_2^2$ 找到最近的点 $\hat{\mathbf{y}} = \tilde{\mathbf{X}}\hat{\tilde{\mathbf{w}}}$。
- **残差的正交性：** 从 $\mathbf{y}$ 到子空间的最短线段与子空间垂直（*正交*），故 $\mathbf{r} = \hat{\mathbf{y}} - \mathbf{y}$ 满足：
  $$\tilde{\mathbf{X}}^\top \mathbf{r} = \mathbf{0}$$
- **零和残差：** 因为偏置列 $\mathbf{1}$ 在 $\operatorname{col}(\tilde{\mathbf{X}})$ 中，带截距的每个最小二乘拟合都有 $\mathbf{1}^\top\mathbf{r} = \sum_{i=1}^n r^{(i)} = 0$。
:::

::: {.col .fig .big}
![](../img/mdl-linreg-projection.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="深度学习为何改用小批量 SGD"}
[从闭式到迭代优化]{.kicker}

::: {.cols .vc}
::: {.col}
- **参数的三次方伸缩（$O(nd^2 + d^3)$）：** 当 $d = 10^8$ 个参数时，存储 $d \times d$ 的 Gram 矩阵需要 $40\text{ petabytes}$ 内存。
- **数据集冗余（$n \gg |\mathcal{B}|$）：** 全批 GD 要读完全部 $n = 10^7$ 个样本才走一步，而 $|\mathcal{B}| = 64$ 个随机样本指出的下降方向已几乎相同。
- **无解析解的深度模型：** 交叉熵与非线性隐藏层不存在闭式的正规方程。
:::

::: {.col .fig .big}
@fig:ch02-lr-scaling-cost
:::
:::
:::

::: {.slide title="小批量随机梯度下降的机制"}
[主力更新规则]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{w} \leftarrow \mathbf{w} - \frac{\eta}{|\mathcal{B}|} \sum_{i \in \mathcal{B}_t} \mathbf{x}^{(i)} \bigl(\mathbf{w}^\top \mathbf{x}^{(i)} + b - y^{(i)}\bigr)$$

- **误差驱动的修正：** $\mathcal{B}_t$ 中每个样本 $i$ 按其残差 $r^{(i)} = \hat{y}^{(i)} - y^{(i)}$ 的比例沿 $-\mathbf{x}^{(i)}$ 拉动 $\mathbf{w}$。
- **无偏估计：** 均匀抽样给出 $\mathbb{E}[\nabla L_{\mathcal{B}_t}] = \nabla L$，标准误差 $\propto 1/\sqrt{|\mathcal{B}|}$；$(\mathbf{w}, b)$ 是学到的*参数*，$(\eta, |\mathcal{B}|)$ 是*超参数*。
:::

::: {.col .fig}
@fig:ch02-lr-minibatch-step
:::
:::
:::

::: {.slide title="梯度噪声球与学习率的伸缩"}
[随机动力学]{.kicker}

即便恰在经验最小值 $\hat{\mathbf{w}}$ 处——全批梯度 $\nabla L(\hat{\mathbf{w}}) = \mathbf{0}$——单个含噪样本的残差 $r^{(i)} \neq 0$ 依然存在：

::: {.cols .vc}
::: {.col}
- **全批 GD（黑）：** 每步在全部 $n$ 个样本上计算精确梯度，沿椭圆等高线平滑行进到 $\hat{\mathbf{w}}$。
- **小批量 SGD（彩色）：** 每轮以 $n / |\mathcal{B}|$ 步廉价的更新迅速下降，然后在 $\hat{\mathbf{w}}$ 附近的终态**噪声球**内持续波动：
  $$\mathbb{E}\bigl[\|\mathbf{w}_t - \hat{\mathbf{w}}\|_2^2\bigr] \propto \frac{\eta\,\sigma^2}{|\mathcal{B}|}$$
- **控制半径：** $\eta$ 缩为四分之一（右图）或 $|\mathcal{B}|$ 扩为四倍，噪声球半径减半；让 $\eta_t \to 0$ 衰减则收敛到 $\hat{\mathbf{w}}$。
:::

::: {.col .fig .big}
![](../img/mdl-linreg-gd-sgd.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="向量化：Python 循环 vs. 矩阵内核"}
[系统性能]{.kicker}

::: {.cols .vc}
::: {.col}
@linear-regression-vectorization-for-speed-3

- **消除派发开销：** Python 循环要付 1,000 次解释器与内核启动延迟，而 `X @ w + b` 只启动一个编译好的 BLAS/GPU 内核（计时时记得同步异步的 GPU 流）。
:::

::: {.col .fig}
@fig:ch02-lr-loop-vs-gemm
:::
:::
:::

::: {.slide title="概率基础：高斯噪声模型"}
[为何是平方误差？]{.kicker}

1809 年，高斯问道：测量误差 $\epsilon$ 服从什么概率分布，才能使最小二乘成为最可能的参数估计？

::: {.cols .vc}
::: {.col}
- **加性高斯噪声（$y = \mathbf{w}^\top \mathbf{x} + b + \epsilon$，$\epsilon \sim \mathcal{N}(0, \sigma^2)$）：**
  $$p(y \mid \mathbf{x}; \mathbf{w}, b) = \frac{1}{\sqrt{2\pi\sigma^2}} \exp\Bigl(-\frac{(y - \mathbf{w}^\top \mathbf{x} - b)^2}{2\sigma^2}\Bigr)$$

- **同方差的正态散布：** 每个条件密度 $p(y \mid \mathbf{x})$ 都是以回归线 $\mathbf{w}^\top\mathbf{x} + b$ 为中心、标准差恒为 $\sigma$ 的高斯钟形曲线。
- **轻的二次尾：** 因为 $(y - \hat{y})^2$ 位于 $\exp(-\cdot / 2\sigma^2)$ 之内，$5\sigma$ 的残差其密度只有峰值的 $e^{-12.5} \approx 4 \times 10^{-6}$。
:::

::: {.col .fig}
![](../img/mdl-linreg-gaussian-noise.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="高斯最大似然导出最小二乘"}
[统计推导]{.kicker}

对 $n$ 个独立观测 $\{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^n$，数据集的条件似然分解为 $\prod_{i=1}^n p(y^{(i)} \mid \mathbf{x}^{(i)}; \mathbf{w}, b)$。最大化似然等价于最小化负对数似然（NLL）：

$$-\log p(\mathbf{y} \mid \mathbf{X}; \mathbf{w}, b) = \frac{n}{2}\log(2\pi\sigma^2) + \frac{1}{2\sigma^2}\sum_{i=1}^n \bigl(y^{(i)} - \mathbf{w}^\top \mathbf{x}^{(i)} - b\bigr)^2$$

- **对 $\sigma^2$ 不变：** 第一项 $\frac{n}{2}\log(2\pi\sigma^2)$ 是与 $(\mathbf{w}, b)$ 无关的常数。
- **精确等价：** 第二项是 $\frac{n}{\sigma^2} L(\mathbf{w}, b)$——我们的经验平方误差损失乘以正常数 $n / \sigma^2$。

::: {.d2l-note .rule}
**最大似然的损失配方：** 在加性同方差高斯噪声下，最小化平方误差损失得到的恰是最大似然估计 $(\hat{\mathbf{w}}_{\textrm{MLE}}, \hat{b}_{\textrm{MLE}})$，与噪声方差 $\sigma^2$ 无关。
:::
:::

::: {.slide title="从替代噪声分布设计损失"}
[超越高斯噪声]{.kicker}

替换高斯噪声密度 $p(\epsilon) \propto \exp(-l(\epsilon))$，即可经由 $-\log p(y \mid \mathbf{x})$ 系统地导出稳健的、面向特定领域的回归损失：

::: {.cols .vc}
::: {.col}
- **拉普拉斯噪声 $\to$ $\ell_1$ 绝对误差：** 重指数尾 $p(\epsilon) = \frac{1}{2\tau}e^{-|\epsilon|/\tau}$ 给出 $l(\hat{y}, y) = |\hat{y} - y|$，其次梯度 $\operatorname{sign}(\hat{y} - y) \in \{\pm 1\}$ 限制任何离群点的拉力。
- **Huber 损失（平滑且稳健）：** 对小残差（$|r| \leq \delta$）接二次碗 $\frac{1}{2}r^2$，对大残差（$|r| > \delta$）接线性斜坡 $\delta(|r| - \delta/2)$。
- **泊松计数（$y \in \{0, 1, \ldots\}$）：** 对速率建模 $\log \nu(\mathbf{x}) = \mathbf{w}^\top\mathbf{x} + b$，得到凸 NLL $l = \nu(\mathbf{x}) - y\log\nu(\mathbf{x})$。
:::

::: {.col .fig .big}
![](../img/mdl-linreg-loss-menu.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="作为单层神经网络的线性回归"}
[通向深度学习的桥梁]{.kicker}

用神经网络的语言说，线性回归是单个人工神经元——一个有 $d$ 个输入、$1$ 个线性输出单元的**全连接（稠密）层**：

::: {.cols .vc}
::: {.col}
- **输入层（$x_1, \ldots, x_d$）：** 持有 $d$ 个原始特征坐标（因不含可调参数，不计入层的深度）。
- **突触权重与输出（$o_1$）：** 每个输入节点 $x_j$ 以权重 $w_j$ 连到输出节点 $o_1$，计算 $o_1 = \sum_{j=1}^d w_j x_j + b$。
- **日后为何堆层：** 不加非线性地复合多个仿射层会塌缩成单个仿射映射；在 MLP 一章插入逐元素激活，才解锁万能逼近。
:::

::: {.col .fig}
![](../img/singleneuron.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="概念自查：正交性、噪声球与似然"}
[检验你的理解]{.kicker}

先从第一性原理推演这三道题，再看答案：

1. **零和残差：** 为什么带偏置 $b$ 的*每一个*最小二乘拟合，其残差 $r^{(i)} = \hat{y}^{(i)} - y^{(i)}$ 都满足 $\sum_{i=1}^n r^{(i)} = 0$？
2. **批量大小 vs. 噪声球：** 若在固定学习率 $\eta$ 下把小批量大小从 $|\mathcal{B}| = 32$ 增到 $|\mathcal{B}| = 128$，稳态均方距离 $\mathbb{E}[\|\mathbf{w}_t - \hat{\mathbf{w}}\|_2^2]$ 如何变化？什么学习率能恢复原来的噪声球？
3. **离群点似然比：** 在单位尺度噪声下，残差 $\epsilon = 10$ 比 $\epsilon = 1$ 少多大概率：在 $\mathcal{N}(0, 1)$ 下，还是在拉普拉斯 $p(\epsilon) = \frac{1}{2}e^{-|\epsilon|}$ 下？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 增广设计矩阵 $\tilde{\mathbf{X}} = [\mathbf{X}, \mathbf{1}]$ 含全 1 列 $\mathbf{1}$，正规方程 $\tilde{\mathbf{X}}^\top\mathbf{r} = \mathbf{0}$ 便强制 $\mathbf{1}^\top\mathbf{r} = \sum_{i=1}^n r^{(i)} = 0$。
2. 因为 $\mathbb{E}[\|\mathbf{w}_t - \hat{\mathbf{w}}\|_2^2] \propto \eta / |\mathcal{B}|$，$|\mathcal{B}|$ 扩为四倍使平方距离缩小 $4\times$（球半径减半）；把学习率线性放大到 $4\eta$ 即恢复原来的比值 $\eta / |\mathcal{B}|$。
3. 高斯之比：$e^{-(10^2 - 1^2)/2} = e^{-49.5} \approx 3 \times 10^{-22}$（几乎不可能，直线被迫倾斜）。拉普拉斯之比：$e^{-(10 - 1)} = e^{-9} \approx 1.2 \times 10^{-4}$（罕见但可信，斜率便无视离群点）。
:::
:::

::: {.slide title="小结与要点"}
[小结]{.kicker}

| 概念 | 数学形式 | 计算开销 / 伸缩性 | 作用与实践要点 |
|---|---|---|---|
| **仿射模型** | $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b = \tilde{\mathbf{X}}\tilde{\mathbf{w}}$ | 每遍全数据 $O(nd)$ 次浮点运算 | 单个全连接层；偏置 $b$ 使超平面摆脱原点 |
| **平方误差损失** | $L(\mathbf{w}, b) = \frac{1}{2n}\|\mathbf{X}\mathbf{w} + b - \mathbf{y}\|_2^2$ | 对残差做 $O(n)$ 规约 | $\mathcal{N}(0, \sigma^2)$ 噪声下的精确 MLE；对重尾离群点敏感 |
| **正规方程** | $\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}\hat{\tilde{\mathbf{w}}} = \tilde{\mathbf{X}}^\top\mathbf{y}$ | 经 QR/SVD（`lstsq`）$O(nd^2 + d^3)$ | 把 $\mathbf{y}$ 正交投影到 $\operatorname{col}(\tilde{\mathbf{X}})$；$d$ 大时不可行 |
| **小批量 SGD** | $\tilde{\mathbf{w}} \leftarrow \tilde{\mathbf{w}} - \frac{\eta}{|\mathcal{B}|}\tilde{\mathbf{X}}_{\mathcal{B}}^\top(\tilde{\mathbf{X}}_{\mathcal{B}}\tilde{\mathbf{w}} - \mathbf{y}_{\mathcal{B}})$ | 每步 $O(|\mathcal{B}|d)$ 次浮点运算，与 $n$ 无关 | 方差 $\propto 1/|\mathcal{B}|$ 的无偏梯度；止步于 $\propto \eta/|\mathcal{B}|$ 的噪声球 |
| **稳健替代损失** | $\ell_1$: $\|\hat{\mathbf{y}} - \mathbf{y}\|_1 / n$；Huber $l_\delta$ | 每步次梯度 $O(|\mathcal{B}|d)$ | 由拉普拉斯 MLE 导出；把每个离群点的梯度贡献限制在 $\pm 1$ |
:::
