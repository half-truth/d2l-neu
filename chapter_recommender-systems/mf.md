# 矩阵分解

矩阵分解将每个用户和每个物品表示为一个低维向量,并通过二者的内积来预测评分 :cite:`Koren.Bell.Volinsky.2009`。该方法因 Netflix 大赛而声名鹊起,因子模型是获胜集成模型中的重要组成部分 :cite:`Toscher.Jahrer.Bell.2009`。它的持久价值既在概念层面,也在实践层面:一个稀疏的交互矩阵可以用两组紧凑的嵌入来建模,参数在所有已观测的评分之间共享。


## 矩阵分解模型

设 $\mathbf R\in\mathbb R^{m\times n}$ 包含 $m$ 个用户对 $n$ 个物品的显式评分。我们用 $\hat{\mathbf R}=\mathbf P\mathbf Q^\top$ 来近似它,其中 $\mathbf P\in\mathbb R^{m\times k}$ 包含用户嵌入,$\mathbf Q\in\mathbb R^{n\times k}$ 包含物品嵌入,且 $k\ll\min(m,n)$。

行向量 $\mathbf p_u$ 表示用户 $u$,$\mathbf q_i$ 表示物品 $i$。当两个嵌入方向一致时,它们的内积就会很大。通常不应把单个坐标读作固定的语义属性:用同一个正交矩阵旋转两个嵌入空间,所有预测都保持不变。模型刻画的是一种有用的相对几何结构,而不是每个潜在坐标的唯一标签。预测矩阵为

$$\hat{\mathbf{R}} = \mathbf{PQ}^\top$$

朴素的内积忽略了系统性的偏移:有些用户给出的评分整体偏高,有些物品在所有用户那里获得的评分都更高。用户偏置和物品偏置可以刻画这些效应,

$$
\hat{\mathbf{R}}_{ui} = \mathbf{p}_u\mathbf{q}^\top_i + b_u + b_i
$$

我们只在已观测的集合 $\mathcal K$ 上拟合模型,并对所有可学习的参数进行正则化:

$$
\underset{\mathbf P,\mathbf Q,\mathbf b^{(u)},\mathbf b^{(i)}}{\mathrm{argmin}}
\sum_{(u,i)\in\mathcal K}(R_{ui}-\hat R_{ui})^2
+\lambda\left(\|\mathbf P\|_F^2+\|\mathbf Q\|_F^2
+\|\mathbf b^{(u)}\|_2^2+\|\mathbf b^{(i)}\|_2^2\right).
$$

该损失并不把缺失条目当作零评分处理。系数 $\lambda$ 惩罚嵌入和偏置的幅值,参数可以用随机梯度方法拟合。

![矩阵分解查找一个用户嵌入 $\mathbf p_u$ 和一个物品嵌入 $\mathbf q_i$。二者的内积加上用户偏置和物品偏置,预测出 $R_{ui}$;参数在稀疏的交互矩阵之间共享信息。](../img/rec-mf.svg)

```{.python .input #mf-the-matrix-factorization-model  n=2}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #mf-the-matrix-factorization-model  n=2}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #mf-the-matrix-factorization-model-1}
#@tab mxnet
import mxnet as mx
```

## 模型实现

首先,我们实现上文描述的矩阵分解模型。用户和物品的潜在因子可以用 `nn.Embedding` 来创建。嵌入的行数是物品/用户的数量,其宽度是潜在因子的维度 $k$。我们还可以把宽度设为 1,用 `nn.Embedding` 来创建用户/物品偏置。在 `forward` 函数中,用户和物品的 ID 用于查找对应的嵌入。

:begin_tab:`mxnet`
在 Gluon 中,行数和宽度分别是 `input_dim` 和 `output_dim` 参数。
:end_tab:

:begin_tab:`pytorch`
在 PyTorch 中,行数和宽度分别是 `num_embeddings` 和 `embedding_dim` 参数。
:end_tab:

```{.python .input #mf-model-implementation  n=4}
#@tab mxnet
class MF(nn.Block):
    def __init__(self, num_factors, num_users, num_items):
        super().__init__()
        self.P = nn.Embedding(input_dim=num_users, output_dim=num_factors)
        self.Q = nn.Embedding(input_dim=num_items, output_dim=num_factors)
        self.user_bias = nn.Embedding(num_users, 1)
        self.item_bias = nn.Embedding(num_items, 1)

    def forward(self, user_id, item_id):
        P_u = self.P(user_id)
        Q_i = self.Q(item_id)
        b_u = self.user_bias(user_id)
        b_i = self.item_bias(item_id)
        outputs = (P_u * Q_i).sum(axis=1) + mnp.squeeze(b_u) + mnp.squeeze(b_i)
        return outputs.flatten()
```

```{.python .input #mf-model-implementation  n=4}
#@tab pytorch
class MF(nn.Module):
    def __init__(self, num_factors, num_users, num_items):
        super().__init__()
        self.P = nn.Embedding(num_users, num_factors)
        self.Q = nn.Embedding(num_items, num_factors)
        self.user_bias = nn.Embedding(num_users, 1)
        self.item_bias = nn.Embedding(num_items, 1)
        nn.init.normal_(self.P.weight, std=0.01)
        nn.init.normal_(self.Q.weight, std=0.01)
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.item_bias.weight)

    def forward(self, user_id, item_id):
        P_u = self.P(user_id)
        Q_i = self.Q(item_id)
        b_u = self.user_bias(user_id)
        b_i = self.item_bias(item_id)
        outputs = (P_u * Q_i).sum(dim=1) + b_u.squeeze() + b_i.squeeze()
        return outputs.flatten()
```

## 评估指标

接下来我们实现 RMSE(均方根误差)指标,它常用来衡量模型预测的评分与实际观测到的评分(真实值)之间的差异 :cite:`Gunawardana.Shani.2015`。RMSE 定义为:

$$
\textrm{RMSE} = \sqrt{\frac{1}{|\mathcal{T}|}\sum_{(u, i) \in \mathcal{T}}(\mathbf{R}_{ui} -\hat{\mathbf{R}}_{ui})^2}
$$

其中 $\mathcal{T}$ 是要评估的用户-物品对的集合。$|\mathcal{T}|$ 是该集合的大小。

:begin_tab:`mxnet`
我们可以使用 `mx.gluon.metric` 提供的 MXNet RMSE 函数。
:end_tab:

:begin_tab:`pytorch`
我们对测试集上的平方误差求和,然后取平方根。
:end_tab:

```{.python .input #mf-evaluation-measures  n=3}
#@tab mxnet
def evaluator(net, test_iter, devices):
    rmse = mx.gluon.metric.RMSE()  # Get the RMSE
    rmse_list = []
    for idx, (users, items, ratings) in enumerate(test_iter):
        u = gluon.utils.split_and_load(users, devices, even_split=False)
        i = gluon.utils.split_and_load(items, devices, even_split=False)
        r_ui = gluon.utils.split_and_load(ratings, devices, even_split=False)
        r_hat = [net(u, i) for u, i in zip(u, i)]
        rmse.update(labels=r_ui, preds=r_hat)
        rmse_list.append(rmse.get()[1])
    return float(mnp.mean(mnp.array(rmse_list)))
```

```{.python .input #mf-evaluation-measures  n=3}
#@tab pytorch
def evaluator(net, test_iter, devices):
    net.eval()
    sq_err_total, n = 0.0, 0
    with torch.no_grad():
        for users, items, ratings in test_iter:
            users, items, ratings = (users.to(devices[0]),
                                     items.to(devices[0]),
                                     ratings.to(devices[0]))
            preds = net(users, items)
            sq_err_total += ((preds - ratings) ** 2).sum().item()
            n += ratings.numel()
    return (sq_err_total / n) ** 0.5
```

## 训练和评估模型


在训练函数中,我们采用带权重衰减的 $\ell_2$ 损失。权重衰减机制与 $\ell_2$ 正则化具有相同的效果。

```{.python .input #mf-training-and-evaluating-the-model-1  n=4}
#@tab mxnet
#@save
def train_recsys_rating(net, train_iter, test_iter, loss, trainer, num_epochs,
                        devices=d2l.try_all_gpus(), evaluator=None,
                        **kwargs):
    timer = d2l.Timer()
    animator = d2l.Animator(xlabel='epoch', xlim=[1, num_epochs], ylim=[0, 2],
                            legend=['train loss', 'test RMSE'])
    for epoch in range(num_epochs):
        metric, l = d2l.Accumulator(3), 0.
        for i, values in enumerate(train_iter):
            timer.start()
            input_data = []
            values = values if isinstance(values, list) else [values]
            for v in values:
                input_data.append(gluon.utils.split_and_load(v, devices))
            train_feat = input_data[:-1] if len(values) > 1 else input_data
            train_label = input_data[-1]
            with autograd.record():
                preds = [net(*t) for t in zip(*train_feat)]
                ls = [loss(p, s) for p, s in zip(preds, train_label)]
            [l.backward() for l in ls]
            # Sum of the per-example losses of this batch over all devices
            batch_l = sum(float(l.sum()) for l in ls)
            l += batch_l / values[0].shape[0]
            trainer.step(values[0].shape[0])
            metric.add(batch_l, values[0].shape[0], values[0].size)
            timer.stop()
        if len(kwargs) > 0:  # It will be used in section AutoRec
            test_rmse = evaluator(net, test_iter, kwargs['inter_mat'],
                                  devices)
        else:
            test_rmse = evaluator(net, test_iter, devices)
        train_l = l / (i + 1)
        animator.add(epoch + 1, (train_l, test_rmse))
    print(f'train loss {metric[0] / metric[1]:.3f}, '
          f'test RMSE {test_rmse:.3f}')
    print(f'{metric[2] * num_epochs / timer.sum():.1f} examples/sec '
          f'on {str(devices)}')
```

```{.python .input #mf-training-and-evaluating-the-model-1  n=4}
#@tab pytorch
#@save
def train_recsys_rating(net, train_iter, test_iter, loss, trainer, num_epochs,
                        devices=d2l.try_all_gpus(), evaluator=None,
                        **kwargs):
    net = net.to(devices[0])
    timer = d2l.Timer()
    animator = d2l.Animator(xlabel='epoch', xlim=[1, num_epochs], ylim=[0, 2],
                            legend=['train loss', 'test RMSE'])
    for epoch in range(num_epochs):
        net.train()
        metric, l = d2l.Accumulator(3), 0.
        for i, values in enumerate(train_iter):
            timer.start()
            users, items, ratings = [v.to(devices[0]) for v in values]
            trainer.zero_grad()
            preds = net(users, items)
            ls = loss(preds, ratings)
            ls.backward()
            trainer.step()
            l += ls.item()
            metric.add(ls.item() * users.shape[0], users.shape[0],
                       users.shape[0])
            timer.stop()
        if len(kwargs) > 0:  # It will be used in section AutoRec
            test_rmse = evaluator(net, test_iter, kwargs['inter_mat'],
                                  devices)
        else:
            test_rmse = evaluator(net, test_iter, devices)
        train_l = l / (i + 1)
        animator.add(epoch + 1, (train_l, test_rmse))
    print(f'train loss {metric[0] / metric[1]:.3f}, '
          f'test RMSE {test_rmse:.3f}')
    print(f'{metric[2] * num_epochs / timer.sum():.1f} examples/sec '
          f'on {str(devices)}')
```

最后,我们把所有东西放在一起并训练模型。这里,我们将潜在因子的维度设为 30。

```{.python .input #mf-training-and-evaluating-the-model-2  n=5}
#@tab mxnet
devices = d2l.try_all_gpus()
num_users, num_items, train_iter, test_iter = d2l.split_and_load_ml100k(
    test_ratio=0.1, batch_size=512)
net = MF(30, num_users, num_items)
net.initialize(device=devices, force_reinit=True, init=mx.init.Normal(0.01))
lr, num_epochs, wd, optimizer = 0.002, 20, 1e-5, 'adam'
# `gluon.loss.L2Loss()` returns 0.5 * MSE, so with identical `lr` MX would
# train at half the effective gradient of PT's `nn.MSELoss()`. Scale by 2
# to match PyTorch's mean-MSE convention.
loss = gluon.loss.L2Loss(weight=2)
trainer = gluon.Trainer(net.collect_params(), optimizer,
                        {"learning_rate": lr, 'wd': wd})
train_recsys_rating(net, train_iter, test_iter, loss, trainer, num_epochs,
                    devices, evaluator)
```

```{.python .input #mf-training-and-evaluating-the-model-2  n=5}
#@tab pytorch
devices = d2l.try_all_gpus()
num_users, num_items, train_iter, test_iter = d2l.split_and_load_ml100k(
    test_ratio=0.1, batch_size=512)
net = MF(30, num_users, num_items)
loss = nn.MSELoss()
trainer = torch.optim.Adam(net.parameters(), lr=0.002, weight_decay=1e-5)
train_recsys_rating(net, train_iter, test_iter, loss, trainer, num_epochs=20,
                    devices=devices, evaluator=evaluator)
```

下面,我们用训练好的模型来预测某个用户(ID 为 20)可能给某个物品(ID 为 30)的评分。

```{.python .input #mf-training-and-evaluating-the-model-3  n=6}
#@tab mxnet
scores = net(mnp.array([20], dtype='int', device=devices[0]),
             mnp.array([30], dtype='int', device=devices[0]))
scores
```

```{.python .input #mf-training-and-evaluating-the-model-3  n=6}
#@tab pytorch
scores = net(torch.tensor([20], device=devices[0]),
             torch.tensor([30], device=devices[0]))
scores
```

## 小结

* 矩阵分解模型在推荐系统中被广泛使用。它可以用来预测用户可能给某个物品的评分。
* 我们可以实现并训练用于推荐系统的矩阵分解。


## 练习

1. `split_and_load_ml100k` 默认使用 `split_mode='seq-aware'`,因此上面的测试
   集保存的是每个用户最近的一次评分。用相同的设置在
   `split_mode='random'` 上训练 `MF`,并报告两种测试 RMSE。从每个测试集
   要求模型预测的内容出发,解释这一差异。
1. `MF` 没有全局偏移,因此其初始化为零的偏置表必须吸收约 3.5 的平均
   评分。添加一个可学习的全局偏移 $\mu$,并写出第二个只保留
   $\mu + b_u + b_i$ 的变体。用上面的设置训练两者,并将它们的测试 RMSE 与
   `MF` 的以及与设为训练集均值的常数预测 $\mu$ 的进行比较。
   `MF` 相对于常数预测的提升中,有多少来自偏置?
1. 在 `train_recsys_rating` 中,Adam 的权重衰减设置会在每一步给每个参数的
   梯度加上 $\lambda\boldsymbol\theta$,包括未出现在小批量中的用户的嵌入行。
   许多 SGD 实现改为最小化
   $\sum_{(u,i)\in\mathcal K}\big[(R_{ui}-\hat R_{ui})^2
   +\lambda(\|\mathbf p_u\|^2+\|\mathbf q_i\|^2)\big]$。对于一个有 $n_u$
   条训练评分的用户,分别统计在每种方案下以及在正文中将
   $\|\mathbf P\|_F^2$ 惩罚一次的目标下,每个 epoch 中 $\mathbf p_u$ 被拉向
   零的次数。哪种方案对高频用户的正则化强于低频用户?
1. 用 $k \in \{1, 5, 30, 100\}$ 和权重衰减
   $\in \{0, 10^{-5}, 10^{-3}\}$ 训练 `MF`,并列表给出最终训练损失和测试
   RMSE。该模型有 $(m+n)(k+1)$ 个参数:在哪个 $k$ 时它的参数多于训练
   评分?测试 RMSE 是否在每种权重衰减下都在同一个 $k$ 处开始上升?
1. 证明:用 $\mathbf P\mathbf A$ 替换 $\mathbf P$、用
   $\mathbf Q\mathbf A^{-\top}$ 替换 $\mathbf Q$,对任意可逆的
   $\mathbf A$ 都不改变任何预测;而正则项
   $\|\mathbf P\|_F^2+\|\mathbf Q\|_F^2$ 仅对正交的 $\mathbf A$ 保持
   不变。然后证明
   $\min\{\tfrac12(\|\mathbf P\|_F^2+\|\mathbf Q\|_F^2) :
   \mathbf P\mathbf Q^\top=\mathbf X\}=\|\mathbf X\|_*$,即 $\mathbf X$ 的
   奇异值之和(:numref:`sec_mdl-svd-low-rank`)。对于上界,把奇异值平均
   分给 SVD $\mathbf X=\mathbf U\boldsymbol\Sigma\mathbf V^\top$ 的两个
   因子。对于下界,写出 $\|\mathbf X\|_*=\operatorname{tr}(\mathbf U^\top\mathbf X
   \mathbf V)$,并把 Cauchy--Schwarz 不等式应用于
   $\langle\mathbf U^\top\mathbf P,\mathbf V^\top\mathbf Q\rangle_F$。这对
   正则化目标所偏好的矩阵的秩说明了什么?


:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/400)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/400)
:end_tab:

<!-- slides -->

::: {.slide title="矩阵分解"}
**矩阵分解** —— 所有其他推荐方法都要与之竞争的基线。把评分矩阵
$\mathbf{R} \in \mathbb{R}^{m \times n}$(用户 × 物品)
看作一个低秩乘积:

$$\mathbf{R} \approx \mathbf{P}\mathbf{Q}^\top,\quad \mathbf{P} \in \mathbb{R}^{m \times k},\; \mathbf{Q} \in \mathbb{R}^{n \times k}.$$

用户 $u$ 得到一个 $k$ 维潜在向量 $\mathbf{p}_u$;
物品 $i$ 得到 $\mathbf{q}_i$。预测评分就是点积,
加上偏置项:

$$\hat r_{ui} = \mathbf{p}_u^\top \mathbf{q}_i + b_u + b_i.$$

训练在已观测评分上最小化平方误差,
外加正则化:

$$\mathcal{L} = \sum_{(u,i)\in\Omega}(r_{ui}-\hat r_{ui})^2
  + \lambda(\|\mathbf{P}\|_F^2+\|\mathbf{Q}\|_F^2
  + \|\mathbf{b}^{user}\|_2^2+\|\mathbf{b}^{item}\|_2^2).$$

曾在 Netflix 大赛时代大放异彩(Koren 等,2009)。
至今仍是强基线;深度模型在其上增加容量。
:::

::: {.slide title="点积为用户-物品的匹配度打分"}
两个嵌入表 + 每用户/每物品偏置:

@mf-the-matrix-factorization-model

. . .

@mf-model-implementation
:::

::: {.slide title="RMSE 在留出的已观测评分上评估"}
标准的评分预测指标:

$$\text{RMSE} = \sqrt{\frac{1}{|\mathcal{T}|} \sum_{(u,i) \in \mathcal{T}} (r_{ui} - \hat r_{ui})^2}.$$

@mf-evaluation-measures
:::

::: {.slide title="只有已观测的评分进入目标函数"}
在 MSE 损失上用 Adam,带 $\ell_2$ 权重衰减(正则化嵌入幅值,对未观测的样本对至关重要):

@mf-training-and-evaluating-the-model-1
:::

::: {.slide title="拟合出的子空间不必有命名的坐标"}
初始化嵌入表并运行评分预测训练:

@-mf-training-and-evaluating-the-model-2
:::

::: {.slide title="拟合出的子空间不必有命名的坐标(续)"}
@!mf-training-and-evaluating-the-model-2

. . .

最终的 RMSE 是 1-5 评分尺度上的平均预测误差。训练好的模型可以为任何用户-物品对打分:

@mf-training-and-evaluating-the-model-3
:::

::: {.slide title="低秩在稀疏评分之间共享证据"}
- 矩阵分解 = 用户 × 物品评分矩阵的低秩近似。
- $\hat r_{ui} = \mathbf{p}_u^\top \mathbf{q}_i + b_u + b_i$,
  用 MSE + 权重衰减训练。
- 点积是*唯一*的非线性(双线性);
  神经协同过滤用 MLP 替换它。
- 冷启动(新用户或新物品)会让所有基于
  嵌入的方法失效 —— 特征丰富的 CTR 模型
  (本章后文)可以处理这种情况。
:::
