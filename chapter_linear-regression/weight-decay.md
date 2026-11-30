```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 权重衰减
:label:`sec_weight_decay`

在 :numref:`sec_generalization_basics` 中，我们以最生硬的方式控制模型复杂度：改变多项式特征的离散个数 $k + 1$。然而离散的特征选择很快撞墙。在带数百乃至数千特征的高维问题中，可能的特征子集有 $2^d$ 种；更糟的是，我们已经看到，当多项式过拟合时，它的权重 $w_j$ 会爆炸到百万级乃至更高，用来让几乎共线的特征相互抵消。

想以最简的两特征形态看清这一核心病灶，不妨想象用并排摆放的两只含噪温度计 $x_1$ 和 $x_2$ 预测室温，各自读到的都是真实温度加一点独立的噪声抖动。考虑两个权重之和为 $2$ 的线性模型：

- **模型 A** 取 $\mathbf{w} = (1, 1)^\top$，对两个传感器取平均，把传感器噪声方差砍掉一半。
- **模型 B** 取 $\mathbf{w} = (501, -499)^\top$。只要两只温度计读数一致，$501 x_1 - 499 x_2 = 2 x_1$ 给出同样的平均值；可两只传感器之间任何微小的差异 $x_1 - x_2$ 都被放大 $500$ 倍。

在一个小训练样本上，如果 $x_1 - x_2$ 恰好碰巧与标签噪声轻微相关，无正则的最小二乘就会选 $(501, -499)^\top$ 来从训练误差上刮下一条细缝，结果在新读数上惨败。如何既把全部 $d$ 个特征留在模型里，又不让权重沿病态决定的方向爆炸？

经典药方——统计学中称*岭回归*（ridge regression）或 *Tikhonov 正则化*（Tikhonov regularization）:cite:`Hoerl.Kennard.1970,tikhonov1977solutions`，深度学习中称*权重衰减*（weight decay）——直接在损失函数上为欧氏范数的平方 $\|\mathbf{w}\|_2^2$ 加一个光滑惩罚。本节从四个互补的视角推导权重衰减（惩罚化优化、SGD 中的逐步乘性衰减、贝叶斯高斯先验，以及沿 $\mathbf{X}^\top\mathbf{X}$ 特征向量的谱收缩），并在四个框架中同时给出从零实现与简洁实现。

```{.python .input #weight-decay}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #weight-decay}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #weight-decay}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #weight-decay}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```


## 范数惩罚

### 惩罚化的损失

我们不限制特征的个数，而是通过惩罚权重向量的平方 $\ell_2$ 范数 $\|\mathbf{w}\|_2^2 = \sum_{j=1}^d w_j^2$ 来控制线性模型的有效容量。给均方误差损失 $L(\mathbf{w}, b)$ 加上这一惩罚（乘以非负的*正则化常数*（regularization constant）$\lambda \geq 0$），得到正则化目标：

$$L(\mathbf{w}, b) + \frac{\lambda}{2} \|\mathbf{w}\|_2^2.$$
:eqlabel:`eq_wd-objective`

又一次，因子 $\frac{1}{2}$ 在对 $\|\mathbf{w}\|_2^2$ 求导时抵消了 $2$。注意 :eqref:`eq_wd-objective` 的三条基本性质：

1. **经 $\lambda$ 权衡：** $\lambda = 0$ 恢复无正则的最小二乘；增大 $\lambda$ 对大权重课以更重的税，把 $\mathbf{w}$ 拉向 $\mathbf{0}$（$\lambda \to \infty$ 时 $\mathbf{w} \to \mathbf{0}$）。
2. **为何不对偏置 $b$ 惩罚：** 偏置 $b$ 只是平移输出的平均水平以匹配目标 $y$ 的均值；若把 $y$ 从摄氏换成开尔文，把 $b$ 收缩到零会让每个预测都偏向零，却丝毫不降低模型对输入扰动的敏感度。
3. **特征缩放很重要：** 因为 $\sum_j w_j^2$ 对坐标的原始平方系数求和，把某个特征用毫米而非米表示，会使其权重 $w_j$ 除以 $1{,}000$、惩罚贡献缩小 $10^6$。实践中，在施加各向同性的 $\|\mathbf{w}\|_2^2$ 惩罚之前，先把特征标准化到可比尺度（零均值、单位方差）。

为什么惩罚平方 $\ell_2$ 范数？在双温度计的例子里，$(1, 1)^\top$ 的 $\|\mathbf{w}\|_2^2 = 2$，而 $(501, -499)^\top$ 的 $\|\mathbf{w}\|_2^2 = 500{,}002$，因此哪怕极小的 $\lambda > 0$ 都会强烈偏好对两个传感器取平均而非相减。

### 梯度步中的权重衰减

惩罚 $\frac{\lambda}{2}\|\mathbf{w}\|_2^2$ 如何改变我们的小批量 SGD 更新规则？由于 $\nabla_{\mathbf{w}}\left(\frac{\lambda}{2}\|\mathbf{w}\|_2^2\right) = \lambda \mathbf{w}$，带惩罚的梯度步是

$$\mathbf{w} \leftarrow \mathbf{w} - \eta \left(\frac{\partial L}{\partial \mathbf{w}} + \lambda \mathbf{w}\right) = (1 - \eta \lambda) \mathbf{w} - \eta \frac{\partial L}{\partial \mathbf{w}}.$$
:eqlabel:`eq_wd-update`

看右边第一项：**在执行常规的数据驱动梯度步 $-\eta\,\partial L / \partial \mathbf{w}$ 之前，我们先把权重向量乘以 $(1 - \eta\lambda) < 1$，每次更新都把它略微向零收缩（"衰减"）。**这个乘性的收缩因子 $(1 - \eta\lambda)$，正是深度学习实践者把 $\ell_2$ 正则化称为*权重衰减*的原因。（对普通 SGD，往损失里加 $\frac{\lambda}{2}\|\mathbf{w}\|_2^2$ 与按 $(1 - \eta\lambda)$ 衰减权重在代数上完全等价；但对 :numref:`chap_optimization` 中的 Adam 这类自适应优化器，把乘性权重衰减解耦成 *AdamW* 会带来重要差别。）

### $\ell_1$ 惩罚与稀疏性

如果用 $\ell_1$ 范数 $\|\mathbf{w}\|_1 = \sum_j |w_j|$ 取代平方 $\ell_2$ 范数 $\|\mathbf{w}\|_2^2 = \sum_j w_j^2$ 会怎样？这便是统计学中的 *Lasso* 方法 :cite:`Tibshirani.1996`。比较两者约束集的几何形状（:numref:`fig_ridge_geometry`）可以看出惊人的差别。在约束 $\|\mathbf{w}\|_2^2 \leq r^2$ 下最小化数据损失 $L(\mathbf{w})$，是在一个光滑的圆盘（$\mathbb{R}^d$ 中为球）内搜索，椭圆的损失等高线几乎总在一个*每个*坐标 $w_j$ 都小而非零的点上触及边界。相比之下，在约束 $\|\mathbf{w}\|_1 \leq r$ 下最小化 $L(\mathbf{w})$，是在一个尖角的菱形（交叉多面体）内搜索，其顶点恰好落在坐标轴上。椭圆的损失等高线经常先撞上某个尖角，把许多坐标 $w_j$ 设成*精确的零*，从而自动进行特征选择（*稀疏性*（sparsity））。

![$\ell_2$ 岭回归（左）与 $\ell_1$ Lasso 回归（右）的约束几何。从无正则最小值 $\hat{\mathbf{w}}$ 向外扩张的数据损失 $L(\mathbf{w})$ 椭圆等高线，通常在远离坐标轴处与光滑的 $\ell_2$ 圆相切（两个权重都保持非零），而常常恰好撞在 $\ell_1$ 菱形位于坐标轴上的尖角（使 $w_2 = 0$）。](../img/mdl-linreg-ridge-geometry.svg)
:label:`fig_ridge_geometry`

### 权重的高斯先验

正如 :numref:`subsec_normal_distribution_and_squared_loss` 中高斯观测噪声下的最大似然给出了平方数据损失，贝叶斯统计也给权重衰减一个同样干净的概率解释。假设在观测任何数据之前，我们对权重施加各向同性的零均值高斯*先验分布*（prior distribution）：$w_j \sim \mathcal{N}(0, \tau^2)$ 相互独立，即 $p(\mathbf{w}) \propto \exp(-\|\mathbf{w}\|_2^2 / (2\tau^2))$；标签则满足 $y \mid \mathbf{x}, \mathbf{w}, b \sim \mathcal{N}(\mathbf{w}^\top\mathbf{x} + b, \sigma^2)$。

由贝叶斯定理，*后验密度* $p(\mathbf{w} \mid \mathbf{X}, \mathbf{y}) \propto p(\mathbf{y} \mid \mathbf{X}, \mathbf{w}, b)\,p(\mathbf{w})$ 的最大化等价于最小化其负对数（*最大后验*（maximum a posteriori）估计，即 MAP）：

$$\frac{1}{2\sigma^2} \sum_{i=1}^n \left(y^{(i)} - \mathbf{w}^\top \mathbf{x}^{(i)} - b\right)^2 + \frac{1}{2\tau^2} \|\mathbf{w}\|_2^2.$$

整体除以 $n / \sigma^2$，即得我们的权重衰减目标 :eqref:`eq_wd-objective`，其中 $\lambda = \sigma^2 / (n\tau^2)$。这个比值相当合理：越相信权重偏小（$\tau^2$ 越小）或观测越噪（$\sigma^2$ 越大），就该用越强的正则化 $\lambda$；而样本量 $n \to \infty$ 时，惩罚 $\lambda = \sigma^2 / (n\tau^2) \to 0$，因为充足的数据终将自己说话。

## 从零实现权重衰减

为了亲眼看到权重衰减如何拯救一个权重数接近训练样本数的模型，我们来构造一个维度 $d = 200$ 接近训练样本量 $n_{\textrm{train}} = 300$ 的高维合成回归问题。具体地，我们抽取输入 $\mathbf{x} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{200})$，并由

$$y = 0.05 + \sum_{j=1}^{200} 0.1\, x_j + \epsilon, \qquad \epsilon \sim \mathcal{N}(0, 1),$$

生成标签；使用 :numref:`sec_oo-design` 的 `SyntheticRegressionData`，共 $300$ 个训练样本（每批 20 个）与 $1{,}000$ 个验证样本。真值权重 $\mathbf{w}^* = (0.1, \ldots, 0.1)^\top$ 的坐标尺度 $\tau = 0.1$，而噪声相当可观：其标准差 $\sigma = 1$ 与无噪信号的相当，$\|\mathbf{w}^*\| = \sqrt{2} \approx 1.4$。虽然 300 个样本在技术上足以辨识全部 200 个权重，但我们很快会看到，它们的许多线性组合只能被很弱地确定。

```{.python .input #weight-decay-high-dimensional-linear-regression}
tau, sigma, n = 0.1, 1.0, 300   # size of the weights, noise, examples
data = d2l.SyntheticRegressionData(w=d2l.ones(200) * tau, b=0.05,
                                   noise=sigma, num_train=n, num_val=1000,
                                   batch_size=20)
```

训练任何东西之前，先为验证 loss设两个基准。对独立的标准正态输入 $\mathbf{x} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_d)$ 与噪声 $\epsilon \sim \mathcal{N}(0, \sigma^2)$，$(\mathbf{w}, b^*)$ 处的期望损失为 $\frac{1}{2}\|\mathbf{w} - \mathbf{w}^*\|_2^2 + \frac{1}{2}\sigma^2$（:numref:`sec_linear_scratch`）。一个忽略全部 200 个输入、处处预测 $b^*$ 的平凡常数模型，其期望损失为 $\frac{1}{2}(\|\mathbf{w}^*\|^2 + \sigma^2) = \frac{1}{2}(2 + 1) = 1.5$；而神谕参数 $(\mathbf{w}^*, b^*)$ 达到 $\sigma^2/2 = 0.5$。任何学到的模型都必须轻松落在 1.5 以下，才配得上它的 200 个权重。


### 带惩罚的模型

我们定义 `l2_penalty(w)` 返回 $\frac{1}{2}\|\mathbf{w}\|_2^2$：

```{.python .input #weight-decay-defining-ell-2-norm-penalty}
def l2_penalty(w):
    return d2l.reduce_sum(w**2) / 2
```

我们把 `LinearRegressionScratch`（:numref:`sec_oo-design` 中 :numref:`sec_linear_scratch` 从零模型的面向对象版本）子类化。只有 `training_step` 需要修改，使其返回带惩罚的目标 :eqref:`eq_wd-objective` 以便求导与优化。关键在于，`validation_step` 继续报告不加惩罚的平方损失，保证不同 $\lambda$ 下的验证损失仍是可直接比较的预测精度度量。

```{.python .input #weight-decay-defining-the-model-1}
%%tab pytorch, tensorflow, jax
class WeightDecayScratch(d2l.LinearRegressionScratch):
    def __init__(self, num_inputs, lambd, lr, sigma=0.01):
        super().__init__(num_inputs, lr, sigma)
        self.save_hyperparameters()

    def training_step(self, batch):
        loss = super().training_step(batch)
        return loss + self.lambd * l2_penalty(self.w)
```

```{.python .input #weight-decay-defining-the-model-1}
%%tab mxnet
class WeightDecayScratch(d2l.LinearRegressionScratch):
    def __init__(self, num_inputs, lambd, lr, sigma=0.01):
        super().__init__(num_inputs, lr, sigma)
        self.save_hyperparameters()

    def training_step(self, batch):
        loss = super().training_step(batch)
        return loss + self.lambd * l2_penalty(self.w.data())
```


### 有惩罚与无惩罚的训练

编写 `train_scratch(lambd, data)`：以学习率 $\eta = 0.05$ 训练 `WeightDecayScratch` 50 个 epoch（750 步 SGD），同时绘制训练与验证曲线，并返回拟合好的模型、逐 epoch 的验证损失和学到的权重范数 $\|\mathbf{w}\|_2$（作为对比，真值权重 $\mathbf{w}^* = (0.1, \ldots, 0.1)^\top \in \mathbb{R}^{200}$ 有 $\|\mathbf{w}^*\|_2 = \sqrt{200 \times 0.1^2} \approx 1.4$）：

```{.python .input #weight-decay-defining-the-model-2}
%%tab pytorch
def train_scratch(lambd, data):
    trainer = d2l.Trainer(max_epochs=50)
    model = WeightDecayScratch(num_inputs=200, lambd=lambd, lr=0.05)
    trainer.fit(model, data)
    norm = float(torch.linalg.vector_norm(model.w.detach()))
    return model, [float(v) for v in trainer.history['val_loss']], norm
```

```{.python .input #weight-decay-defining-the-model-2}
%%tab tensorflow
def train_scratch(lambd, data):
    trainer = d2l.Trainer(max_epochs=50)
    model = WeightDecayScratch(num_inputs=200, lambd=lambd, lr=0.05)
    trainer.fit(model, data)
    norm = float(tf.norm(model.w))
    return model, [float(v) for v in trainer.history['val_loss']], norm
```

```{.python .input #weight-decay-defining-the-model-2}
%%tab jax
def train_scratch(lambd, data):
    trainer = d2l.Trainer(max_epochs=50)
    model = WeightDecayScratch(num_inputs=200, lambd=lambd, lr=0.05)
    trainer.fit(model, data)
    norm = float(jnp.linalg.norm(model.w[...]))
    return model, [float(v) for v in trainer.history['val_loss']], norm
```

```{.python .input #weight-decay-defining-the-model-2}
%%tab mxnet
def train_scratch(lambd, data):
    trainer = d2l.Trainer(max_epochs=50)
    model = WeightDecayScratch(num_inputs=200, lambd=lambd, lr=0.05)
    trainer.fit(model, data)
    norm = float(mnp.linalg.norm(model.w.data()))
    return model, [float(v) for v in trainer.history['val_loss']], norm
```

我们先取 `lambd = 0`，完全关闭正则化。

```{.python .input #weight-decay-training-without-regularization}
model_0, val_losses, norm = train_scratch(0, data)
```

```{.python .input #weight-decay-training-with-and-without-the-penalty-1}
print(f'validation loss {val_losses[-1]:.3f} (lowest {min(val_losses):.3f}, '
      f'epoch {val_losses.index(min(val_losses)) + 1}), norm of w {norm:.2f}')
```

训练损失骤降到约 0.2–0.3，远低于真值参数所能达到的 0.5 不可约噪声底——证实模型正在记忆其 300 个训练标签中的噪声。与此同时，验证损失在仅仅两三个 epoch 后触及 0.8–1.0 的最低点，随后稳步上爬，通常收在 1.1 到 1.9 之间。50 个 epoch 后，这个 200 权重的模型交还了它早期的许多收益，常常不比（甚至差于）1.5 的平凡常数 $b^*$：教科书式的过拟合展示。为什么验证损失这么早、只过了 30 到 45 步梯度就触底？等我们看清梯度下降先学习权重空间中的哪些方向，谜底自会揭开。

接着打开权重衰减。我们不盲猜 $\lambda$，而是查询高斯先验公式：对 $\sigma = 1$、$n = 300$、真值权重尺度 $\tau = 0.1$，MAP 估计给出 $\lambda = \sigma^2/(n\tau^2) = \frac{1}{3}$。

```{.python .input #weight-decay-using-weight-decay}
lambd = sigma**2 / (n * tau**2)   # the value the prior suggests, 1/3
model_lambd, val_losses, norm = train_scratch(lambd, data)
```

```{.python .input #weight-decay-training-with-and-without-the-penalty-2}
print(f'validation loss {val_losses[-1]:.3f}, norm of w {norm:.2f}')
```

现在训练曲线追踪的是带惩罚的目标，稳稳停在 0.5 之上：惩罚阻止了模型追逐训练标签中的噪声。验证 loss稳定在约 0.75–1.05 并保持平坦，远低于常数预测器的 1.5 基线；权重范数从约 2 收缩到约 1.2，实际上比真值范数 $\|\mathbf{w}^*\| \approx 1.4$ 还要*短*。尽管正则化后的权重被收缩到真值长度之下，它们的泛化却好得多。

让我们诚实地盘点这一节的收获。与训练满 50 个 epoch 的无惩罚模型相比，权重衰减把验证 loss砍掉四分之一到一半。但与同一无惩罚模型停在最佳 epoch 时的结果相比，收益很小：两者都在 0.8–1.0 左右。实际的差别在于稳定性。因为权重衰减改变的是目标本身，无论训练多久，它的解都保持良好；而无惩罚的运行必须停在一个训练损失本身毫无提示的甜点上。要理解*为什么*正则化与早停都如此行事，让我们钻进权重向量，看看惩罚实际移除了哪些分量。

## 沿特征向量的收缩
:label:`subsec_wd-shrinkage`

为什么加上 $\frac{\lambda}{2}\|\mathbf{w}\|_2^2$ 能如此显著地改善验证误差，而不只是把每个权重盲目地按比例缩小？我们可以闭式地回答这个问题——在特征协方差矩阵的特征基里求出岭目标（ridge objective）的精确最小化器。

### 岭估计器

假设特征与标签都已中心化，故 $b = 0$，把岭目标 :eqref:`eq_wd-objective` 写成矩阵形式：

$$L_{\lambda}(\mathbf{w}) = \frac{1}{2n}\|\mathbf{X}\mathbf{w} - \mathbf{y}\|_2^2 + \frac{\lambda}{2}\|\mathbf{w}\|_2^2.$$

令梯度 $\nabla_{\mathbf{w}} L_{\lambda}(\mathbf{w}) = \frac{1}{n}\mathbf{X}^\top(\mathbf{X}\mathbf{w} - \mathbf{y}) + \lambda \mathbf{w} = \mathbf{0}$，得到正则化的正规方程：

$$
\begin{aligned}
\left(\frac{1}{n}\mathbf{X}^\top\mathbf{X} + \lambda \mathbf{I}\right) \hat{\mathbf{w}}_{\lambda} &= \frac{1}{n}\mathbf{X}^\top\mathbf{y}, \\
\hat{\mathbf{w}}_{\lambda} &= \left(\mathbf{X}^\top\mathbf{X} + n\lambda \mathbf{I}\right)^{-1}\mathbf{X}^\top\mathbf{y}.
\end{aligned}
$$
:eqlabel:`eq_wd-ridge-normal`

注意其直接的代数后果：即便 $\mathbf{X}^\top\mathbf{X}$ 奇异（只要样本数少于特征数就会如此：$n = 20$、$d = 200$ 时，$\mathbf{X}^\top\mathbf{X}$ 有 180 个零特征值，练习 :exref:`ex_weight-decay-more-weights`），对任意 $\lambda > 0$ 加上 $n\lambda\mathbf{I}$ 都会把每个特征值抬高 $n\lambda > 0$，使 $\mathbf{X}^\top\mathbf{X} + n\lambda\mathbf{I}$ 严格正定且可逆。

### 收缩因子

要看 :eqref:`eq_wd-ridge-normal` 在特征空间每个方向上的作用，设 $\mathbf{S} = \frac{1}{n}\mathbf{X}^\top\mathbf{X}$ 为特征的 $d \times d$ 样本二阶矩（协方差）矩阵。由于 $\mathbf{S}$ 对称半正定（:numref:`sec_linear-algebra`），它有正交特征分解 $\mathbf{S} = \sum_{j=1}^d \mu_j \mathbf{v}_j \mathbf{v}_j^\top$，特征值 $\mu_1 \geq \mu_2 \geq \cdots \geq \mu_d \geq 0$，特征向量 $\mathbf{v}_1, \ldots, \mathbf{v}_d$ 正交。这里 $\mu_j = \frac{1}{n}\|\mathbf{X}\mathbf{v}_j\|_2^2$ 度量训练输入沿方向 $\mathbf{v}_j$ 的经验方差（散布）。

在这组特征基里，$\mathbf{S}$ 作用于 $\mathbf{v}_j$ 就是乘以 $\mu_j$，而 $(\mathbf{S} + \lambda\mathbf{I})^{-1}$ 作用于 $\mathbf{v}_j$ 就是除以 $\mu_j + \lambda$。只要 $\mu_j > 0$，把岭分量 $\mathbf{v}_j^\top \hat{\mathbf{w}}_{\lambda}$ 与无正则的最小二乘分量 $\mathbf{v}_j^\top \hat{\mathbf{w}}_0$ 相比，即得

$$
\begin{aligned}
\mathbf{v}_j^\top \hat{\mathbf{w}}_{\lambda} &= \frac{\mu_j}{\mu_j + \lambda}\, \left(\mathbf{v}_j^\top \hat{\mathbf{w}}_0\right), \\
\mathbf{v}_j^\top \hat{\mathbf{w}}_{\lambda} &= 0 \quad \textrm{whenever } \mu_j = 0.
\end{aligned}
$$

每个特征方向 $\mathbf{v}_j$ 各自乘上自己的*收缩因子*（shrinkage factor，:numref:`fig_ridge_shrinkage`）：

$$\frac{\mu_j}{\mu_j + \lambda} \in [0, 1).$$

![特征值 $\mu$ 的特征方向上的岭收缩因子 $\mu / (\mu + \lambda)$ 对正则化常数 $\lambda$（对数尺度）。数据充分决定的方向在 $\lambda \ll \mu$ 时几乎原样保留，而 $\lambda \gg \mu$ 时被强烈收缩向零；$\lambda = \mu$ 处因子为 $\frac{1}{2}$（圆点）。$\mu = 0$ 的方向对一切 $\lambda > 0$ 被置零（虚线）。](../img/mdl-linreg-ridge-shrinkage.svg)
:label:`fig_ridge_shrinkage`

这正是岭回归的秘密：**权重衰减不是均匀收缩，而是随方差自适应的方向性滤波。**

- 沿数据变化丰富、被**充分决定**的方向（$\mu_j \gg \lambda$），斜率被观测紧紧钉住，收缩因子 $\mu_j / (\mu_j + \lambda) \approx 1$，最小二乘估计几乎原样保留。
- 沿数据几乎不变、**病态决定**的方向（$\mu_j \ll \lambda$）——比如我们两只几乎相同的温度计之差 $x_1 - x_2$——无正则的最小二乘用一个微小的 $\mu_j$ 去除噪声而爆炸（系数方差 $\sigma^2 / (n \mu_j)$），而岭回归乘以 $\mu_j / (\mu_j + \lambda) \approx \mu_j / \lambda \ll 1$，把含噪分量阻尼掉。
- 沿**未被观测的零空间方向**（$\mu_j = 0$），岭回归把权重分量恒置为 $0$。

### 数据所决定的方向

在 $d = 200$ 的 `data` 上验证这幅谱图景。先为 300 个训练输入计算 $\mathbf{S} = \frac{1}{n}\mathbf{X}^\top\mathbf{X}$ 的特征值 $\mu_j$（未中心化，几乎不改变谱），以及 $\lambda = \frac{1}{3}$ 处的收缩因子。如 :numref:`sec_linear-algebra` 所述，`eigh` 按升序返回特征值，特征向量为其第二个输出的列。我们还统计有多少特征值低于 $\lambda$，标记出岭回归把最小二乘坐标削掉一半以上的病态决定方向：

```{.python .input #weight-decay-why-shrinkage-helps-the-spectral-view}
%%tab pytorch
X = data.X[:n]                                # the 300 training inputs
mu, V = torch.linalg.eigh(X.T @ X / n)        # increasing eigenvalues
factors = mu / (mu + lambd)                   # shrinkage at lambda = 1/3
k = int((mu < lambd).sum())                   # the poorly determined ones
print(f'mu from {float(mu[0]):.2f} to {float(mu[-1]):.1f}, '
      f'{k} of {len(mu)} below lambda')
print(f'factors from {float(factors[0]):.2f} to {float(factors[-1]):.2f}, '
      f'df = {float(factors.sum()):.0f}')
```

```{.python .input #weight-decay-why-shrinkage-helps-the-spectral-view}
%%tab tensorflow
X = data.X[:n]                                # the 300 training inputs
mu, V = tf.linalg.eigh(tf.transpose(X) @ X / n)  # increasing eigenvalues
factors = mu / (mu + lambd)                   # shrinkage at lambda = 1/3
k = int(tf.reduce_sum(tf.cast(mu < lambd, tf.int32)))  # poorly determined
print(f'mu from {float(mu[0]):.2f} to {float(mu[-1]):.1f}, '
      f'{k} of {len(mu)} below lambda')
print(f'factors from {float(factors[0]):.2f} to {float(factors[-1]):.2f}, '
      f'df = {float(tf.reduce_sum(factors)):.0f}')
```

```{.python .input #weight-decay-why-shrinkage-helps-the-spectral-view}
%%tab jax
X = data.X[:n]                                # the 300 training inputs
mu, V = jnp.linalg.eigh(X.T @ X / n)          # increasing eigenvalues
factors = mu / (mu + lambd)                   # shrinkage at lambda = 1/3
k = int((mu < lambd).sum())                   # the poorly determined ones
print(f'mu from {float(mu[0]):.2f} to {float(mu[-1]):.1f}, '
      f'{k} of {len(mu)} below lambda')
print(f'factors from {float(factors[0]):.2f} to {float(factors[-1]):.2f}, '
      f'df = {float(factors.sum()):.0f}')
```

```{.python .input #weight-decay-why-shrinkage-helps-the-spectral-view}
%%tab mxnet
X = data.X[:n]                                # the 300 training inputs
mu, V = mnp.linalg.eigh(X.T @ X / n)          # increasing eigenvalues
factors = mu / (mu + lambd)                   # shrinkage at lambda = 1/3
k = int((mu < lambd).sum())                   # the poorly determined ones
print(f'mu from {float(mu[0]):.2f} to {float(mu[-1]):.1f}, '
      f'{k} of {len(mu)} below lambda')
print(f'factors from {float(factors[0]):.2f} to {float(factors[-1]):.2f}, '
      f'df = {float(factors.sum()):.0f}')
```

没有任何特征值为零：300 个样本足以张满权重空间的全部 200 个维度。然而数据对一些方向的约束远紧于其他方向。特征值横跨近两个数量级，从百分之几到约 3.2，其中约四分之一（50 到 60 个方向）低于 $\lambda = \frac{1}{3}$。对应的收缩因子从约 0.1 到 0.9。它们的和定义了*有效参数个数* $\textrm{df}(\lambda) = \sum_j \mu_j/(\mu_j + \lambda)$，此处 $\textrm{df}(\frac{1}{3}) \approx 127$：在 200 个原始权重中，正则化后的模型表现得好像只有约 127 个有效参数。

一个微小的特征值会给最小二乘造成多大的破坏？沿特征向量 $\mathbf{v}_j$，标签噪声向 $\frac{1}{n}\mathbf{v}_j^\top\mathbf{X}^\top\mathbf{y}$ 注入 $\frac{1}{n}(\mathbf{X}\mathbf{v}_j)^\top\boldsymbol{\epsilon}$——一个标准差为 $\sigma\sqrt{\mu_j/n}$ 的随机扰动（因为 $\|\mathbf{X}\mathbf{v}_j\|^2 = n\mu_j$）。最小二乘除以 $\mu_j$，使其坐标 $\mathbf{v}_j^\top\hat{\mathbf{w}}_0$ 偏移约 $\sigma/\sqrt{n\mu_j}$：$\mu_j = 1$ 时约 0.06，而 $\mu_j = 0.04$ 时高达 0.3。既然真值坐标只有 $\|\mathbf{w}^*\|/\sqrt{200} = 0.1$ 左右的量级，最小二乘在最小特征值方向上已被噪声淹没。与此同时，验证输入是各向同性的标准正态，故 $\|\mathbf{w} - \mathbf{w}^*\|_2^2 = \sum_j c_j^2$ 的正交不变性意味着：沿 $\mathbf{v}_j$ 的误差 $c_j$ 会把期望验证 loss抬高 $c_j^2/2$，与 $\mu_j$ 无关。让我们直接验证：把两个训练后模型的参数误差 $\mathbf{w} - \mathbf{w}^*$ 投影到特征向量上（`V.T @ (w - w_star)`），比较 $k$ 个病态决定方向与其余方向各自累积的平方误差：

```{.python .input #weight-decay-the-directions-our-data-determine-1}
%%tab pytorch
w_star = d2l.reshape(data.w, (-1, 1))
for name, model in (('lambda = 0', model_0), ('lambda = 1/3', model_lambd)):
    c = V.T @ (model.w.detach() - w_star)     # error along each eigenvector
    print(f'{name:>12}: squared error {float((c[:k] ** 2).sum()):.2f} in the '
          f'{k} poorly determined directions, '
          f'{float((c[k:] ** 2).sum()):.2f} in the rest')
```

```{.python .input #weight-decay-the-directions-our-data-determine-1}
%%tab tensorflow
w_star = d2l.reshape(data.w, (-1, 1))
for name, model in (('lambda = 0', model_0), ('lambda = 1/3', model_lambd)):
    c = tf.transpose(V) @ (model.w - w_star)  # error along each eigenvector
    print(f'{name:>12}: squared error {float(tf.reduce_sum(c[:k] ** 2)):.2f} '
          f'in the {k} poorly determined directions, '
          f'{float(tf.reduce_sum(c[k:] ** 2)):.2f} in the rest')
```

```{.python .input #weight-decay-the-directions-our-data-determine-1}
%%tab jax
w_star = d2l.reshape(data.w, (-1, 1))
for name, model in (('lambda = 0', model_0), ('lambda = 1/3', model_lambd)):
    c = V.T @ (model.w[...] - w_star)         # error along each eigenvector
    print(f'{name:>12}: squared error {float((c[:k] ** 2).sum()):.2f} in the '
          f'{k} poorly determined directions, '
          f'{float((c[k:] ** 2).sum()):.2f} in the rest')
```

```{.python .input #weight-decay-the-directions-our-data-determine-1}
%%tab mxnet
w_star = d2l.reshape(data.w, (-1, 1))
for name, model in (('lambda = 0', model_0), ('lambda = 1/3', model_lambd)):
    c = V.T @ (model.w.data() - w_star)       # error along each eigenvector
    print(f'{name:>12}: squared error {float((c[:k] ** 2).sum()):.2f} in the '
          f'{k} poorly determined directions, '
          f'{float((c[k:] ** 2).sum()):.2f} in the rest')
```

这个分解讲完了全部故事。没有正则化时，约四分之一的特征向量就占据了超过一半的总平方参数误差：典型地在 0.8 到 2.2 之间，而其余所有方向加起来才约 0.5。打开权重衰减，把病态决定方向的误差砍掉二到六倍，对其余方向适度修剪，每组各余约 0.3 到 0.5。即便沿决定得较好的方向，标签噪声相对真值坐标也不算小，因此把它们收缩 0.5–0.9 倍仍然丢掉的噪声多于信号。作为快速核对，总平方参数误差之半加上 $\sigma^2/2 = 0.5$，与我们观察到的两次运行的验证损失大致相符。实际上，权重衰减在约五十个病态方向上同时执行了它在两只温度计之差方向 $x_1 - x_2$ 上的那种选择性阻尼。

这副谱的眼镜还解开了前面悬着的谜团：为什么无惩罚的运行在仅仅两三个 epoch 后就达到最低验证损失？在无惩罚损失上，每步梯度把当前坐标沿 $\mathbf{v}_j$ 与其最小二乘解的差距缩小 $1 - \eta\mu_j$ 倍。$\eta = 0.05$ 下走完一个 epoch 的 15 步后，大特征值方向（$\mu_j = 3.2$）已闭合 $1 - 0.84^{15} \approx 93\%$ 的差距，而小特征值方向（$\mu_j = 0.04$）只闭合了 $1 - 0.998^{15} \approx 3\%$。两个 epoch之后，梯度下降已沿良态方向基本收敛，而沿含噪方向几乎未动——这 closely 模拟了岭估计器。这种相似可以定量化：从近零权重出发，$t$ 步沿 $\mathbf{v}_j$ 建起最小二乘坐标的 $1 - (1 - \eta\mu_j)^t$ 份额，它接近取 $\lambda \approx 1/(\eta t)$ 的岭因子 $\mu_j/(\mu_j + \lambda)$：当 $\mu_j \gg 1/(\eta t)$ 时两者都接近 $1$，当 $\mu_j \ll 1/(\eta t)$ 时都接近 $\eta t \mu_j$。我们在 $\eta = 0.05$ 下 30 到 45 步的最佳停止点给出 $1/(\eta t)$ 介于 $0.45$ 与 $0.67$ 之间，与先验规定的 $\lambda = \frac{1}{3}$ 同一数量级。但继续训练，那些病态决定方向会稳步吸收标签噪声，把验证损失重新推高。*早停*因此本身就是一种货真价实的正则化，且在本实验中精度与权重衰减相当。不过它部署起来更麻烦：最优停止点随学习率与小批量噪声而移动，必须在每次运行中全程用验证数据监视（练习 :exref:`ex_weight-decay-early-stopping`）。

## 简洁实现

权重衰减在神经网络训练中无处不在，因此每个主流深度学习框架都允许优化器直接施加更新 :eqref:`eq_wd-update`，你无需修改损失函数。除便利之外，这种集成的计算也干净：优化器每步本来就要访问每个参数一次，施加衰减因子几乎不增加任何开销。框架还支持按参数定制更新规则，让我们衰减权重而不触碰偏置。

我们只需把 `d2l.LinearRegression` 子类化为 `WeightDecay`，并在 `configure_optimizers` 中把权重衰减超参数 `wd` 传给框架的 SGD 优化器（把偏置参数排除在衰减之外，使只有权重 $\mathbf{w}$ 被惩罚，与 :eqref:`eq_wd-objective` 一致）。

:begin_tab:`mxnet`
在 Gluon 中，实例化 `Trainer` 时直接把权重衰减超参数作为 `wd` 传入。由于 Gluon 按每个参数自己的 `wd_mult` 属性缩放其衰减，在偏置上设 `wd_mult = 0` 即可豁免它。
:end_tab:

:begin_tab:`pytorch`
PyTorch 的优化器接受 `weight_decay` 参数。把参数拆成两个参数组，我们只对 `net.weight` 施加 `weight_decay`，而让 `net.bias` 不受正则化。与 :numref:`sec_linear_concise` 相同，在第一次前向计算具现惰性层的参数之后，用 `weight_init` 把权重初始化为 $\mathcal{N}(0, 0.01^2)$、偏置置零。
:end_tab:

:begin_tab:`tensorflow`
Keras 的优化器接受 `weight_decay` 参数，并在每次更新前把每个变量乘以 $1 - \eta \cdot$ `weight_decay`。调用 `exclude_from_weight_decay` 豁免偏置。
:end_tab:

:begin_tab:`jax`
`optax.sgd` 不直接包含权重衰减，但 Optax 通过串联梯度变换来组合优化器。这里 `add_decayed_weights` 把 `wd` 倍的每个参数加到其梯度上，`masked` 把该变换限制在满足谓词的参数上——即维度大于一的数组（权重矩阵，排除偏置向量）。
:end_tab:

```{.python .input #weight-decay-concise-implementation-1}
%%tab mxnet
class WeightDecay(d2l.LinearRegression):
    def __init__(self, wd, lr):
        super().__init__(lr)
        self.save_hyperparameters()

    def configure_optimizers(self):
        for p in self.collect_params('.*bias').values():
            p.wd_mult = 0
        return gluon.Trainer(self.collect_params(), 'sgd',
                             {'learning_rate': self.lr, 'wd': self.wd})
```

```{.python .input #weight-decay-concise-implementation-1}
%%tab pytorch
class WeightDecay(d2l.LinearRegression):
    def __init__(self, wd, lr):
        super().__init__(lr)
        self.save_hyperparameters()

    def configure_optimizers(self):
        return torch.optim.SGD([
            {'params': self.net.weight, 'weight_decay': self.wd},
            {'params': self.net.bias}], lr=self.lr)
```

```{.python .input #weight-decay-concise-implementation-1}
%%tab tensorflow
class WeightDecay(d2l.LinearRegression):
    def __init__(self, wd, lr):
        super().__init__(lr)
        self.save_hyperparameters()

    def configure_optimizers(self):
        optimizer = tf.keras.optimizers.SGD(self.lr, weight_decay=self.wd)
        optimizer.exclude_from_weight_decay(var_names=['bias'])
        return optimizer
```

```{.python .input #weight-decay-concise-implementation-1}
%%tab jax
def is_matrix(params):
    """Mask that selects the parameters with more than one dimension."""
    return jax.tree.map(lambda p: p.ndim > 1, params)

class WeightDecay(d2l.LinearRegression):
    def __init__(self, wd, num_inputs, lr, rngs=None):
        super().__init__(num_inputs, lr, rngs)
        self.save_hyperparameters(ignore=['rngs'])

    def configure_optimizers(self):
        return optax.chain(
            optax.masked(optax.add_decayed_weights(self.wd), is_matrix),
            optax.sgd(self.lr))
```

要精确复现 `train_scratch(lambd, data)`，必须把两个超参数都重新标定。内置的平方误差损失省去了我们的 $\frac{1}{2}$ 因子，所以与 :numref:`sec_linear_concise` 中一样，把学习率减半到 0.025。但衰减项 $\lambda\mathbf{w}$ 是在优化器内部注入的，不经过损失梯度乘除。学习率减半后，优化器的权重衰减必须加倍为 $2\lambda = \frac{2}{3}$，使每一步保持完全相同的收缩因子 $1 - 0.025 \cdot \frac{2}{3} = 1 - \frac{1}{60}$。

```{.python .input #weight-decay-concise-implementation-2}
%%tab pytorch
trainer = d2l.Trainer(max_epochs=50)
model = WeightDecay(wd=2 * lambd, lr=0.025)
model(data.X[:1])  # Creates the parameters of the lazy layer
model.net.apply(model.weight_init)
trainer.fit(model, data)
norm = float(torch.linalg.vector_norm(model.get_w_b()[0]))
```

```{.python .input #weight-decay-concise-implementation-2}
%%tab tensorflow
trainer = d2l.Trainer(max_epochs=50)
model = WeightDecay(wd=2 * lambd, lr=0.025)
trainer.fit(model, data)
norm = float(tf.norm(model.get_w_b()[0]))
```

```{.python .input #weight-decay-concise-implementation-2}
%%tab jax
trainer = d2l.Trainer(max_epochs=50)
model = WeightDecay(wd=2 * lambd, num_inputs=200, lr=0.025)
trainer.fit(model, data)
norm = float(jnp.linalg.norm(model.get_w_b()[0]))
```

```{.python .input #weight-decay-concise-implementation-2}
%%tab mxnet
trainer = d2l.Trainer(max_epochs=50)
model = WeightDecay(wd=2 * lambd, lr=0.025)
trainer.fit(model, data)
norm = float(mnp.linalg.norm(model.get_w_b()[0]))
```

```{.python .input #weight-decay-concise-implementation-3}
print(f'validation loss {trainer.history["val_loss"][-1]:.3f}, '
      f'norm of w {norm:.2f}')
```

得到的权重范数（约 1.2）复现了从零实现在 $\lambda = \frac{1}{3}$ 下的结果；验证损失（约为从零实现的两倍）在计入框架均方误差多出的因子 2 之后也一致。注意，图中绘出的训练曲线现在追踪的是普通均方误差而非带惩罚的损失，因为衰减活在优化器里而不是损失函数里。

日常实践中，启用权重衰减就像传一个优化器超参数那么简单。合成基准之外，我们很少预先知道噪声水平 $\sigma$ 或先验尺度 $\tau$，因此 $\lambda$ 通常在各候选运行中用验证数据调出。请记住，这套基于范数的论述直接适用于线性模型——它的权重就是函数本身的斜率。对非线性函数，严格度量复杂度更为微妙：再生核希尔伯特空间（RKHS）等框架把范数惩罚推广到非线性函数，但经典核方法在大数据集上伸缩性差。即便如此，对神经网络层的权重施加权重衰减，仍是现代深度学习中最可靠的正则化手段之一。

## 小结

在训练目标上加入平方 $\ell_2$ 惩罚 $\frac{\lambda}{2}\|\mathbf{w}\|_2^2$（偏置 $b$ 不受惩罚），可以阻止高维模型沿几乎共线的特征组合放大噪声。在小批量 SGD 中，这一惩罚在每次梯度步之前把 $\mathbf{w}$ 乘以 $(1 - \eta\lambda)$——"*权重衰减*"之名由此而来——并等价于各向同性高斯先验 $w_j \sim \mathcal{N}(0, \tau^2)$ 下、$\lambda = \sigma^2/(n\tau^2)$ 的最大后验估计。$\ell_1$ 惩罚的尖角把权重推到精确的零，而光滑的 $\ell_2$ 惩罚在 $\frac{1}{n}\mathbf{X}^\top\mathbf{X}$ 的特征基里 acts 为一个方向性滤波：把每个最小二乘坐标乘以 $\mu_j/(\mu_j + \lambda)$，保留数据充分决定的方向（$\mu_j \gg \lambda$），强烈阻尼含噪方向（$\mu_j \ll \lambda$），并把未观测的零空间方向（$\mu_j = 0$）置零。

## 练习

1. **$\ell_1$ 更新。** 把惩罚 $\frac{\lambda}{2}\|\mathbf{w}\|^2$ 换成 $\lambda \sum_j |w_j|$。
    1. 推导 $\mathbf{w}$ 的小批量 SGD 更新，用练习 :exref:`ex_linear-regression-laplace-noise` 的次梯度 $\operatorname{sign}(w_j)$ 代替 $|w_j|$ 的导数。
    1. 对大 $|w_j|$ 与小 $|w_j|$ 各一次，比较该惩罚单步对 $w_j$ 的改动与此更新中的改动（:eqref:`eq_wd-update`）。
    1. (a) 的更新几乎从不把 $w_j$ 恰好设为零。把它拆成先对 $L$ 的一步梯度、再走惩罚步，并修改惩罚步：只要它会改变 $w_j$ 的符号，就把 $w_j$ 置零。把结果与 lasso 所做的特征选择联系起来。修改后的步即*软阈值*（soft-thresholding），$\ell_1$ 范数的邻近步（proximal step，:numref:`subsec_mdl-proximal-operators`）。

1. **收缩与惩罚。** 权重衰减既可以在梯度步之前收缩权重，也可以在损失 $L$ 上加 $\frac{\lambda}{2}\|\mathbf{w}\|^2$。
    1. 证明更新 $\mathbf{w} \leftarrow (1-\eta\lambda)\mathbf{w} - \eta\nabla L$ 与对惩罚化损失 $L + \frac{\lambda}{2}\|\mathbf{w}\|^2$ 的一步梯度相同。
    1. 假设梯度在步进前被逐坐标地乘以固定常数 $a_j > 0$。先收缩再步进得到下面第一个更新，对惩罚梯度步进得到第二个：

       $$w_j \leftarrow (1-\eta\lambda)\, w_j - \eta a_j \,\partial_{w_j} L
       \qquad \textrm{and} \qquad
       w_j \leftarrow w_j - \eta a_j \left(\partial_{w_j} L + \lambda w_j\right).$$

       判断哪些 $a_j$ 下两者一致，以及当 $\partial_{w_j} L = 0$ 时第二个更新对 $w_j$ 的收缩倍数。深度学习中许多优化器都这样缩放梯度。两种更新中，哪一个让 $\lambda$ 保持为对每个权重相同的衰减速率？

    *改编自 Simon Prince,
    [Understanding Deep Learning](https://udlbook.github.io/udlbook/)，习题 9.5。*
   :exlabel:`ex_weight-decay-shrinkage-vs-penalty`

1. [code] **增广最小二乘形式的岭回归。** 把 300 个训练输入与标签中心化，使偏置消失，然后用两种方式计算 $\lambda = \frac{1}{3}$ 的岭估计器。
    1. 直接解线性方程组 :eqref:`eq_wd-ridge-normal`，例如用 `np.linalg.solve`。
    1. 在 $\mathbf{X}$ 的上方堆叠 $\sqrt{n\lambda}\,\mathbf{I}$、在标签 $\mathbf{y}$ 之后追加 $d$ 个零，再用 `lstsq` 跑普通最小二乘。

    确认两者在舍入误差内一致，并解释原因。再把结果的范数与 `train_scratch(lambd, data)` 返回的范数比较，指出两个过程之间可能造成差距的差别。

    *改编自 Hastie, Tibshirani, and Friedman，
    [The Elements of Statistical Learning](https://hastie.su.domains/ElemStatLearn/)，习题 3.12。*
   :exlabel:`ex_weight-decay-augmented-least-squares`

1. [code] **$\lambda$ 扫描。** 在 `data` 上对 $\lambda \in \{0.01, 0.1, 0.3, 1, 3, 10, 30\}$ 训练 `WeightDecayScratch`。
    1. 把最终验证损失与 $\mathbf{w}$ 的范数对 $\lambda$ 在对数轴上作图，并以水平线标出 `train_scratch(0, data)` 的取值，报告验证损失最小的 $\lambda$。
    1. 用 :numref:`subsec_wd-shrinkage` 的特征值，对同样的取值计算 $\textrm{df}(\lambda)$，并把验证损失对 $\textrm{df}(\lambda)$ 作图。与 :numref:`fig_capacity_vs_error` 的形状比较。
    1. 先验建议的 $\lambda = \frac{1}{3}$ 接近扫描的最优值吗？分别生成噪声 $\sigma = 0.5$ 与 $\sigma = 2$ 的数据，重算各自的先验 $\lambda$，检验它是否跟随扫描的最优值。

1. [code] **早停与衰减。** 本节的无惩罚运行在两三个 epoch 后达到最低验证损失，与 $\lambda = \frac{1}{3}$ 的运行收尾时一样低。
    1. 从近零权重出发，对无惩罚损失的梯度下降每步把沿 $\mathbf{v}_j$ 的坐标与其最小二乘值之差乘以 $1 - \eta\mu_j$，故 $t$ 步后已建起该坐标的 $1 - (1 - \eta\mu_j)^t$ 份额。对 :numref:`subsec_wd-shrinkage` 的特征值，取 $t$ 等于 $1$、$2$ 和 $50$ 个 epoch（每轮 15 步、$\eta = 0.05$），把该因子对 $\mu_j$ 作图，并在 $\lambda = \frac{1}{3}$ 处并排画出岭因子 $\mu_j/(\mu_j + \lambda)$。哪个 $t$ 最接近岭回归？
    1. 以 $\lambda = 0$ 训练 `WeightDecayScratch` 两个 epoch，像 :numref:`subsec_wd-shrinkage` 那样沿特征向量分解其误差。把 $k$ 个病态决定方向与其余方向的平方误差，与那里打印的 $\lambda = 0$ 与 $\lambda = \frac{1}{3}$、50 epoch 的取值比较。
    1. 在 $\eta = 0.01$ 与 $\eta = 0.1$ 下重复无惩罚运行，从 `trainer.history` 读出最佳 epoch。说明它如何移动，并指出早停在实践中需要而惩罚不需要的东西。
   :exlabel:`ex_weight-decay-early-stopping`

1. [code] **权重多于样本。** ● 生成 200 个特征、仅 20 个训练样本的数据：真值权重 $0.01$、偏置 $0.05$、噪声 $\sigma = 0.01$，小批量为 5。
    1. 对 20 个训练输入计算 $\frac{1}{n}\mathbf{X}^\top\mathbf{X}$ 的特征值。有多少个为零？为什么梯度下降从不改变沿其特征向量的权重？
    1. 以 $\lambda = 0$ 与 $\lambda = 3$、学习率 0.01 训练 30 个 epoch：一次从 `WeightDecayScratch` 的随机初始化，一次从 $\mathbf{w} = \mathbf{0}$（传 `sigma=0`）。运行前，先由未决定方向上初始权重的范数预测四个验证损失；再比较。
    1. 把全部四个损失与处处预测 $b^*$ 的模型的损失比较。权重衰减在这里实现了什么？又有什么是任何 $\lambda$ 都无法实现的？
   :exlabel:`ex_weight-decay-more-weights`

:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/98)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/99)
:end_tab:

:begin_tab:`tensorflow`
[Discussions](https://d2l.discourse.group/t/236)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/17979)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §2.7]{.kicker}

权重衰减与谱正则化<br>
**ℓ₂ 岭惩罚 · 乘性衰减 · ℓ₁ lasso 稀疏性 · 高斯 MAP 先验 · 特征谱收缩**
:::
:::

::: {.slide title="为什么特征选择在共线特征上失效"}
[动机：双温度计的病灶]{.kicker}

::: {.cols .vc}
::: {.col}
- **模型 A（$\mathbf{w} = (1, 1)^\top$）：** 对两个近似的传感器 $x_1 \approx x_2$ 取平均，$\|\mathbf{w}\|_2^2 = 2$，把传感器噪声方差砍半。
- **模型 B（$\mathbf{w} = (501, -499)^\top$）：** $\|\mathbf{w}\|_2^2 = 500{,}002$；拟合 $x_1 - x_2$ 中的微弱噪声，把 $2^\circ$ 的传感器漂移放大 $+1{,}000$。
- **连续的容量控制：** 惩罚 $\|\mathbf{w}\|_2^2$ 保留全部 $d$ 个特征，同时连续地阻尼病态决定的方向。
:::

::: {.col .fig .big}
@fig:ch02-lr-two-thermometers
:::
:::
:::

::: {.slide title="ℓ₂ 惩罚化的目标（岭回归）"}
[惩罚化的经验风险]{.kicker}

::: {.cols .vc}
::: {.col}
$$L_{\lambda}(\mathbf{w}, b) = L(\mathbf{w}, b) + \frac{\lambda}{2}\|\mathbf{w}\|_2^2$$

- **Lipschitz 敏感度界：** 约束 $\|\mathbf{w}\|_2$ 即约束 $|\mathbf{w}^\top(\mathbf{x} - \mathbf{x}')| \leq \|\mathbf{w}\|_2\|\mathbf{x} - \mathbf{x}'\|_2$。
- **不惩罚偏置与特征标准化：** 截距 $b$ 只平移输出的基线单位，故不受惩罚；特征应标准化到单位方差。
:::

::: {.col .fig}
@fig:ch02-lr-penalized-loss
:::
:::
:::

::: {.slide title="为什么 ℓ₂ 正则化叫'权重衰减'"}
[逐步的乘性收缩]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{w} \leftarrow (1 - \eta\lambda)\,\mathbf{w} - \eta\,\nabla_{\mathbf{w}} L_{\mathcal{B}}(\mathbf{w}, b)$$

- **乘性收缩：** 在施加数据梯度步 $-\eta\nabla_{\mathbf{w}} L_{\mathcal{B}}$ 之前，每次更新都把 $\mathbf{w}$ 向 $\mathbf{0}$ 收缩 $(1 - \eta\lambda) < 1$ 倍。
- **无强化方向的几何衰减：** 在 $\nabla_{\mathbf{w}} L_{\mathcal{B}} = \mathbf{0}$ 处，权重按 $(1 - \eta\lambda)^t$ 指数衰减。
:::

::: {.col .fig}
@fig:ch02-lr-multiplicative-decay
:::
:::
:::

::: {.slide title="约束几何：ℓ₂ 岭 vs. ℓ₁ Lasso 稀疏性"}
[为何 Lasso 归零坐标而岭保持全部非零]{.kicker}

由拉格朗日对偶，最小化 $L(\mathbf{w}) + \frac{\lambda}{2}\|\mathbf{w}\|_p^p$ 等价于在范数球 $\|\mathbf{w}\|_p \leq r$ 内最小化 $L(\mathbf{w})$：

::: {.cols .vc}
::: {.col}
- **$\ell_2$ 岭（光滑圆盘 $\|\mathbf{w}\|_2 \leq r$）：** 以 $\hat{\mathbf{w}}$ 为中心扩张的 $L(\mathbf{w})$ 椭圆等高线在远离坐标轴处与光滑圆相切，保持所有坐标非零，偏好 $(1, 1)^\top$ 而非 $(2, 0)^\top$。
- **$\ell_1$ Lasso（尖角菱形 $\|\mathbf{w}\|_1 \leq r$）：** $\ell_1$ 球 $\sum_j |w_j| \leq r$ 的尖角恰好位于坐标轴上；损失等高线常先撞上尖角，使 $w_2 = 0$（**稀疏性** / 特征选择）。
:::

::: {.col .fig .big}
![](../img/mdl-linreg-ridge-geometry.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="贝叶斯视角：高斯先验下的 MAP 估计"}
[λ 的概率推导]{.kicker}

::: {.cols .vc}
::: {.col}
$$-\log p(\mathbf{w} \mid \mathbf{X}, \mathbf{y}) = \frac{n}{\sigma^2}L(\mathbf{w}, b) + \frac{1}{2\tau^2}\|\mathbf{w}\|_2^2 + \textrm{const} \implies \lambda = \frac{\sigma^2}{n\tau^2}$$

- **零均值高斯先验 $w_j \sim \mathcal{N}(0, \tau^2)$：** 最大化后验密度给出 $\lambda = \sigma^2 / (n\tau^2)$ 的岭回归（$\sigma = 1, n = 300, \tau = 0.1$ 时为 $1/3$）。
:::

::: {.col .fig}
@fig:ch02-lr-gaussian-prior-map
:::
:::
:::

::: {.slide title="高维试验台：200 个特征、300 个样本"}
[从零实现的实验设置]{.kicker}

::: {.cols .vc}
::: {.col}
@weight-decay-high-dimensional-linear-regression

@weight-decay-defining-the-model-1

- **参照基准：** 神谕 $(\mathbf{w}^*, b^*)$ 达到 $\frac{1}{2}\sigma^2 = 0.50$，而常数预测器 $\mathbf{w} = \mathbf{0}$ 要付 $\frac{1}{2}(\|\mathbf{w}^*\|_2^2 + \sigma^2) = 1.50$。
:::

::: {.col .fig}
@fig:ch02-lr-highdim-testbed
:::
:::
:::

::: {.slide title="无正则（λ = 0）vs. 先验衰减（λ = 1/3）"}
[权重衰减治愈过拟合]{.kicker}

对 $\sigma = 1.0, n = 300, \tau = 0.1$，高斯先验公式规定 $\lambda = \sigma^2 / (n\tau^2) = 1 / (300 \times 0.01) = \frac{1}{3}$：

::: {.cols .vc}
::: {.col}
@!weight-decay-training-with-and-without-the-penalty-1

@!weight-decay-training-with-and-without-the-penalty-2

- **无惩罚（$\lambda = 0$）：** 训练损失降到 $\sim 0.25$（远低于 $0.50$ 噪声底），验证损失却爬到 $1.1$–$1.9$，不优于 $1.50$ 的平凡常数预测器。
- **有惩罚（$\lambda = 1/3$）：** 验证损失稳定在约 $0.75$–$1.05$，$\|\hat{\mathbf{w}}\|_2 \approx 1.2$ 保持紧凑。
:::

::: {.col .fig}
@!weight-decay-using-weight-decay
:::
:::
:::

::: {.slide title="谱视角：XᵀX/n 特征基中的收缩"}
[为何权重衰减是方向性滤波而非盲目缩放]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{v}_j^\top \hat{\mathbf{w}}_{\lambda} = \frac{\mu_j}{\mu_j + \lambda}\bigl(\mathbf{v}_j^\top \hat{\mathbf{w}}_0\bigr), \qquad \operatorname{df}(\lambda) = \sum_{j=1}^d \frac{\mu_j}{\mu_j + \lambda}$$

- **随方差自适应的滤波：** 保留良态方向（$\mu_j \gg \lambda$），强烈阻尼含噪的共线方向（$\mu_j \ll \lambda$），并把零空间方向（$\mu_j = 0$）置零。
:::

::: {.col .fig}
@fig:ch02-lr-eigen-filter
:::
:::
:::

::: {.slide title="可视化方向性收缩因子 μ/(μ + λ)"}
[随方差自适应的滤波]{.kicker}

::: {.cols .vc}
::: {.col}
- **减半阈值（$\mu_j = \lambda$）：** 经验特征方差恰为 $\lambda$ 的特征方向，其最小二乘坐标被减半（$\frac{\mu_j}{\mu_j + \lambda} = \frac{1}{2}$）。
- **零空间湮灭（$\mu_j = 0$）：** 任何未被观测的方向（$d > n$ 或特征完全重复）被恒置为 $0$。
- **双温度计的解答：** 对 $x_1 \approx x_2$，和方向 $\mathbf{v}_+ = (1, 1)^\top/\sqrt{2}$ 有 $\mu_+ \approx 2 \gg \lambda$（保留），而差方向 $\mathbf{v}_- = (1, -1)^\top/\sqrt{2}$ 有 $\mu_- \approx 10^{-6} \ll \lambda$（被置零，强制 $\hat{w}_1 \approx \hat{w}_2 \approx 1$）。
:::

::: {.col .fig .big}
![](../img/mdl-linreg-ridge-shrinkage.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="200 个特征上的谱与误差分解"}
[误差住在哪些方向]{.kicker}

::: {.cols .vc}
::: {.col}
@!weight-decay-why-shrinkage-helps-the-spectral-view

@!weight-decay-the-directions-our-data-determine-1

- **选择性地去噪：** 约 $k \approx 55$ 个特征值低于 $\lambda = 1/3$（$\operatorname{df} \approx 127$）；打开 $\lambda = 1/3$ 把这些含噪方向的平方误差砍掉 $2\times$–$6\times$。
:::

::: {.col .fig}
@fig:ch02-lr-error-spectrum
:::
:::
:::

::: {.slide title="为何无正则的 SGD 峰值来得早：早停"}
[梯度下降的谱动力学]{.kicker}

::: {.cols .vc}
::: {.col}
- **依赖特征值的速度：** 沿 $\mathbf{v}_j$，每步把与 $\hat{w}_{0,j}$ 的差距缩小 $(1 - \eta\mu_j)$——1 个 epoch（$\eta = 0.05$ 下 15 步）后，$\mu_j = 3.2$ 已收敛 $93\%$，而 $\mu_j = 0.04$ 只收敛 $3\%$。
- **作为谱滤波的早停：** $T$ 步后停止，相当于施加滤波 $1 - (1 - \eta\mu_j)^T \approx \mu_j / (\mu_j + 1/(\eta T))$，不用惩罚便模拟了岭回归。
:::

::: {.col .fig .big}
@fig:ch02-lr-early-stopping-filter
:::
:::
:::

::: {.slide title="简洁实现：优化器层面的权重衰减"}
[框架的参数组与掩码]{.kicker}

::: {.cols .vc}
::: {.col}
@weight-decay-concise-implementation-1

- **豁免偏置：** 优化器衰减权重而让偏置不受惩罚。
:::

::: {.col .fig}
@fig:ch02-lr-param-groups-wd
:::
:::
:::

::: {.slide title="框架 MSE 省去 1/2 时如何对齐超参数"}
[简洁训练的验证]{.kicker}

框架 MSE 省去数据损失的 $\frac{1}{2}$ 因子，故其数据梯度加倍（$2\nabla L$）；而优化器层面的权重衰减把 `wd` $\cdot\,\mathbf{w}$ 直接加到梯度上，不经损失：

::: {.cols .vc}
::: {.col}
@!weight-decay-concise-implementation-3

- **`lr` 减半、`wd` 加倍：** 为同时保住数据步 $-\eta \nabla L$ 与逐步乘性衰减因子 $(1 - \eta\lambda) = 1 - 0.05 \times \frac{1}{3} = 1 - \frac{1}{60}$，取 `lr = 0.025`（$\eta/2$）与 `wd = 2 * lambd`（$2/3$）。
- **同一解：** 简洁运行恢复同样的权重范数 $\|\hat{\mathbf{w}}\|_2 \approx 1.2$；其验证 MSE 是从零实现的两倍，恰为缺失的 $\frac{1}{2}$。
:::

::: {.col .fig}
@!weight-decay-concise-implementation-2
:::
:::
:::

::: {.slide title="概念自查：先验、收缩与自适应衰减"}
[检验你的理解]{.kicker}

推演这三道题：

1. **收缩真值的代价：** 在 200 特征基准上（$\|\mathbf{w}^*\|_2^2 = 2.0$，期望验证损失 $\frac{1}{2}\|\mathbf{w} - \mathbf{w}^*\|_2^2 + 0.5$），$\mathbf{w} = 0.8\,\mathbf{w}^*$ 的验证损失是多少？
2. **$\lambda = \mu_j$ 时的有效参数：** 一个 10 特征的设计矩阵有特征值 $\mu = 2.0$（$5\times$）、$0.5$（$3\times$）与 $0$（$2\times$）。$\lambda = 0.5$ 时 $\operatorname{df}(\lambda)$ 是多少？
3. **解耦的权重衰减（AdamW vs. $\ell_2$ 惩罚）：** 若自适应优化器把每个坐标的梯度预条件化 $a_j > 0$，比较解耦更新 $w_j \leftarrow (1 - \eta\lambda)w_j - \eta a_j \partial_{w_j} L$ 与耦合更新 $w_j \leftarrow w_j - \eta a_j (\partial_{w_j} L + \lambda w_j)$。哪一个让所有权重以与 $a_j$ 无关的相同速率衰减？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 把 $\mathbf{w}^*$ 收缩 $20\%$ 得 $\frac{1}{2}\|(0.8 - 1)\mathbf{w}^*\|_2^2 + 0.5 = \frac{1}{2}(0.04)(2.0) + 0.5 = 0.54$：只比神谕底线 $0.50$ 高 $0.04$，而无正则拟合噪声的代价 $> 0.70$。
2. $\operatorname{df}(0.5) = 5 \cdot \frac{2.0}{2.0 + 0.5} + 3 \cdot \frac{0.5}{0.5 + 0.5} + 2 \cdot \frac{0}{0 + 0.5} = 5(0.8) + 3(0.5) + 0 = 5.5$ 个有效参数（共 $10$ 个）。
3. **解耦更新**（`AdamW`）以统一因子 $(1 - \eta\lambda)$ 收缩每个权重；耦合更新把坐标 $j$ 收缩 $(1 - \eta a_j \lambda)$，对历史梯度大的坐标（$a_j \ll 1$）衰减不足。
:::
:::

::: {.slide title="小结与要点"}
[小结]{.kicker}

| 权重衰减的视角 | 数学表述 | 关键洞见 / 机制 |
|---|---|---|
| **惩罚化优化** | $\min_{\mathbf{w}, b} L(\mathbf{w}, b) + \frac{\lambda}{2}\|\mathbf{w}\|_2^2$ | 约束 Lipschitz 斜率 $\|\mathbf{w}\|_2$；偏置 $b$ 永不受惩罚；特征须标准化 |
| **SGD 乘性步** | $\mathbf{w} \leftarrow (1 - \eta\lambda)\mathbf{w} - \eta \nabla_{\mathbf{w}} L_{\mathcal{B}}$ | 施加数据梯度前，每步把 $\mathbf{w}$ 向 $\mathbf{0}$ 收缩 $1 - \eta\lambda$ 倍 |
| **约束几何（$\ell_2$ vs. $\ell_1$）** | 光滑球 $\|\mathbf{w}\|_2 \leq r$ vs. 菱形 $\|\mathbf{w}\|_1 \leq r$ | $\ell_2$ 岭把权重摊到相关特征上 $(1,1)$；$\ell_1$ lasso 撞上轴上尖角（稀疏性） |
| **贝叶斯 MAP 先验** | $w_j \sim \mathcal{N}(0, \tau^2),\, \epsilon \sim \mathcal{N}(0, \sigma^2) \Rightarrow \lambda = \frac{\sigma^2}{n\tau^2}$ | 最优惩罚随噪信比 $\sigma^2/\tau^2$ 缩放、随 $1/n$ 衰减 |
| **谱收缩** | $\mathbf{v}_j^\top\hat{\mathbf{w}}_\lambda = \frac{\mu_j}{\mu_j + \lambda}(\mathbf{v}_j^\top\hat{\mathbf{w}}_0)$，$\operatorname{df}(\lambda) = \sum_j \frac{\mu_j}{\mu_j+\lambda}$ | 保留良态方向（$\mu_j \gg \lambda$），压制病态噪声（$\mu_j \ll \lambda$） |
:::
