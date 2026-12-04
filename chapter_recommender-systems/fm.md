# 因子分解机

线性模型对每个特征只用一个标量系数，无法刻画特征之间的两两交互。二阶因子分解机（FM）:cite:`Rendle.2010` 为每个特征赋予一个 $k$ 维向量，用向量内积作为成对系数：这一低秩参数化让统计强度在特征对之间共享，且计算量与活跃特征数呈线性关系。


## 二阶因子分解机

对输入 $\mathbf{x}\in\mathbb{R}^d$，二阶 FM 的打分为

$$
\hat{y}(\mathbf{x}) = w_0 + \sum_{i=1}^d w_i x_i + \sum_{i=1}^d\sum_{j=i+1}^d \langle\mathbf{v}_i, \mathbf{v}_j\rangle x_i x_j.
$$

其中 $w_0\in\mathbb{R}$ 是截距，$\mathbf{w}\in\mathbb{R}^d$ 是线性系数，$\mathbf{V}\in\mathbb{R}^{d\times k}$ 的行 $\mathbf{v}_i\in\mathbb{R}^k$ 决定成对系数。$x_ix_j$ 的系数并不是自由的：它必须等于 $\langle\mathbf{v}_i,\mathbf{v}_j\rangle$。对独热（one-hot）的用户和物品特征而言，矩阵分解的打分是这一成对项的特例。更高阶的 FM �要额外的参数化；仅增大 $k$ 并不能从二阶公式得到高阶形式。


## 一种高效的优化准则

对稠密输入，直接对所有特征对求和的代价是 $O(kd^2)$。对隐变量坐标 $l$，展开 $(\sum_i v_{i,l}x_i)^2$：其交叉项把每个无序对计数两次，而 $\sum_i v_{i,l}^2x_i^2$ 恰好包含对角项。减去对角项再除以二，得到

$$
\begin{aligned}
&\sum_{i=1}^d \sum_{j=i+1}^d \langle\mathbf{v}_i, \mathbf{v}_j\rangle x_i x_j \\
 &= \frac{1}{2} \sum_{i=1}^d \sum_{j=1}^d\langle\mathbf{v}_i, \mathbf{v}_j\rangle x_i x_j - \frac{1}{2}\sum_{i=1}^d \langle\mathbf{v}_i, \mathbf{v}_i\rangle x_i x_i \\
 &= \frac{1}{2} \big (\sum_{i=1}^d \sum_{j=1}^d \sum_{l=1}^k\mathbf{v}_{i, l} \mathbf{v}_{j, l} x_i x_j - \sum_{i=1}^d \sum_{l=1}^k \mathbf{v}_{i, l} \mathbf{v}_{i, l} x_i x_i \big)\\
 &=  \frac{1}{2} \sum_{l=1}^k \big ((\sum_{i=1}^d \mathbf{v}_{i, l} x_i) (\sum_{j=1}^d \mathbf{v}_{j, l}x_j) - \sum_{i=1}^d \mathbf{v}_{i, l}^2 x_i^2 \big ) \\
 &= \frac{1}{2} \sum_{l=1}^k \big ((\sum_{i=1}^d \mathbf{v}_{i, l} x_i)^2 - \sum_{i=1}^d \mathbf{v}_{i, l}^2 x_i^2 \big )
 \end{aligned}
$$

两个内层和可以一遍扫描累积完成。因此对稠密向量的代价是 $O(kd)$，只访问非零元素时是 $O(k\,\mathrm{nnz}(\mathbf{x}))$。

训练 FM 模型时，回归任务可用 MSE 损失，分类任务可用交叉熵损失，排序任务可用 BPR 损失。随机梯度下降、Adam 等标准优化器均可用于优化。

```{.python .input #fm-an-efficient-optimization-criterion  n=2}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #fm-an-efficient-optimization-criterion  n=2}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #fm-an-efficient-optimization-criterion-1}
#@tab mxnet, pytorch
import os
```

## 模型实现
下面的实现分别计算线性项与"和的平方"恒等式，返回 logits；将 sigmoid 与二元交叉熵合为一体的损失避免了在概率接近 0 或 1 时显式取对数。

:begin_tab:`mxnet`
在 MXNet 中该损失是 `SigmoidBinaryCrossEntropyLoss`。
:end_tab:

:begin_tab:`pytorch`
在 PyTorch 中该损失是 `BCEWithLogitsLoss`。
:end_tab:

```{.python .input #fm-model-implementation  n=2}
#@tab mxnet
class FM(nn.Block):
    def __init__(self, field_dims, num_factors):
        super(FM, self).__init__()
        num_inputs = int(sum(field_dims))
        self.embedding = nn.Embedding(num_inputs, num_factors)
        self.fc = nn.Embedding(num_inputs, 1)
        self.linear_layer = nn.Dense(1, use_bias=True)

    def forward(self, x):
        square_of_sum = mnp.sum(self.embedding(x), axis=1) ** 2
        sum_of_square = mnp.sum(self.embedding(x) ** 2, axis=1)
        x = self.linear_layer(self.fc(x).sum(1)) \
            + 0.5 * (square_of_sum - sum_of_square).sum(1, keepdims=True)
        return x
```

```{.python .input #fm-model-implementation  n=2}
#@tab pytorch
class FM(nn.Module):
    def __init__(self, field_dims, num_factors):
        super().__init__()
        num_inputs = int(sum(field_dims))
        self.embedding = nn.Embedding(num_inputs, num_factors)
        self.fc = nn.Embedding(num_inputs, 1)
        self.linear_layer = nn.Linear(1, 1)

    def forward(self, x):
        square_of_sum = self.embedding(x).sum(dim=1) ** 2
        sum_of_square = (self.embedding(x) ** 2).sum(dim=1)
        x = self.linear_layer(self.fc(x).sum(dim=1)) \
            + 0.5 * (square_of_sum - sum_of_square).sum(dim=1, keepdim=True)
        return x
```

## 加载广告数据集
我们用上一节的 CTR 数据包装器来加载在线广告数据集。

```{.python .input #fm-load-the-advertising-dataset  n=3}
#@tab mxnet
batch_size = 2048
data_dir = d2l.download_extract('ctr')
train_data = d2l.CTRDataset(os.path.join(data_dir, 'train.csv'))
test_data = d2l.CTRDataset(os.path.join(data_dir, 'test.csv'),
                           feat_mapper=train_data.feat_mapper,
                           defaults=train_data.defaults)
train_iter = gluon.data.DataLoader(
    train_data, shuffle=True, last_batch='rollover', batch_size=batch_size,
    num_workers=d2l.get_dataloader_workers())
test_iter = gluon.data.DataLoader(
    test_data, shuffle=False, last_batch='rollover', batch_size=batch_size,
    num_workers=d2l.get_dataloader_workers())
```

```{.python .input #fm-load-the-advertising-dataset  n=3}
#@tab pytorch
batch_size = 2048
data_dir = d2l.download_extract('ctr')
train_data = d2l.CTRDataset(os.path.join(data_dir, 'train.csv'))
test_data = d2l.CTRDataset(os.path.join(data_dir, 'test.csv'),
                           feat_mapper=train_data.feat_mapper,
                           defaults=train_data.defaults)
train_iter = torch.utils.data.DataLoader(
    train_data, shuffle=True, drop_last=True, batch_size=batch_size,
    num_workers=d2l.get_dataloader_workers())
test_iter = torch.utils.data.DataLoader(
    test_data, shuffle=False, drop_last=True, batch_size=batch_size,
    num_workers=d2l.get_dataloader_workers())
```

## 训练模型
接下来训练模型。学习率设为 0.02，嵌入维度默认为 20。使用 `Adam` 优化器和结合 sigmoid 与二元交叉熵的损失进行训练。

```{.python .input #fm-train-the-model  n=5}
#@tab mxnet
devices = d2l.try_all_gpus()
net = FM(train_data.field_dims, num_factors=20)
net.initialize(init.Xavier(), device=devices)
lr, num_epochs, optimizer = 0.02, 30, 'adam'
trainer = gluon.Trainer(net.collect_params(), optimizer,
                        {'learning_rate': lr})
loss = gluon.loss.SigmoidBinaryCrossEntropyLoss()
d2l.train_ch13(net, train_iter, test_iter, loss, trainer, num_epochs, devices)
```

```{.python .input #fm-train-the-model  n=5}
#@tab pytorch
devices = d2l.try_all_gpus()
net = FM(train_data.field_dims, num_factors=20)

def init_weights(m):
    if type(m) == nn.Linear:
        nn.init.xavier_uniform_(m.weight)
    if type(m) == nn.Embedding:
        nn.init.xavier_uniform_(m.weight)

net.apply(init_weights)
lr, num_epochs = 0.02, 30
optimizer = torch.optim.Adam(net.parameters(), lr=lr)
loss = nn.BCEWithLogitsLoss(reduction='none')
d2l.train_ch13(net, train_iter, test_iter, loss, optimizer, num_epochs, devices)
```

## 小结

* 二阶 FM 把每个成对系数参数化为特征向量的内积，从而在稀疏特征对之间共享参数。
* 利用"和的平方"恒等式，成对打分的代价是 $O(k\,\mathrm{nnz}(\mathbf{x}))$。

## 练习

1. 对一个包含独热用户字段和独热物品字段的输入，证明 FM 的打分为
   $w_0+w_u+w_i+\langle\mathbf v_u,\mathbf v_i\rangle$，即带偏置和全局偏移的
   矩阵分解。再增加一个表示一天中小时的独热字段，写出所有成对项，并计算
   字段大小为 943、1,682 和 24、$k=20$ 时 FM 的参数量。与给每对不同字段的
   特征对都配一个自由权重的模型进行比较。
1. 证明成对项对 $v_{i,l}$ 的导数是
   $x_i\sum_j v_{j,l}x_j-v_{i,l}x_i^2$。解释前向传播中计算的和如何在
   $O(k\,\mathrm{nnz}(\mathbf x))$ 时间内给出所有 $k\,\mathrm{nnz}(\mathbf x)$
   个活跃嵌入坐标的梯度。
1. `train_ch13` 只报告准确率。记录每个 epoch 之后训练和测试的对数损失，
   找出测试对数损失最低的 epoch。然后用 $k\in\{2, 8, 20\}$ 以及一个去掉
   成对项的模型（即相同特征上的逻辑回归）训练，报告各自最低的测试对数损失。
   在该数据集上成对项相对逻辑回归提升了多少？
1. 将 MovieLens 100K 编码为用户和物品两个字段（使用 `CTRDataset` 的偏移
   方案），在 `seq-aware` 划分上用平方损失训练 `FM`，并将其测试 RMSE 与同一
   划分上 `MF` 的结果比较。用第 1 题解释为什么这两个值应当接近。MovieLens
   数据中哪个额外的字段可能使二者不同？
1. 证明任何 $k$ 的二阶 FM 都无法在全部八个输入上精确表示三个二元特征的
   三阶交互 $x_1x_2x_3$。三阶项
   $\sum_{i<j<l}\sum_{f=1}^k v_{i,f}v_{j,f}v_{l,f}\,x_ix_jx_l$ 可以解决这一问题。
   利用关于 $a_1,\ldots,a_d$（其中
   $p_m=\sum_i a_i^m$）的第三初等对称多项式恒等式
   $e_3=(p_1^3-3p_1p_2+2p_3)/6$，在 $O(k\,\mathrm{nnz}(\mathbf x))$
   时间内计算这一项。

:begin_tab:`mxnet`
[讨论区](https://d2l.discourse.group/t/406)
:end_tab:

:begin_tab:`pytorch`
[讨论区](https://d2l.discourse.group/t/406)
:end_tab:

<!-- slides -->

::: {.slide title="因子分解机"}
**因子分解机**（FM，Rendle, 2010）——把 MF 推广到*任意*特征对，
而不只是（用户，物品）。
从稀疏特征向量 $\mathbf{x}$ 预测：

$$\hat y(\mathbf{x}) = w_0 + \sum_i w_i x_i + \sum_{i<j} \langle \mathbf{v}_i, \mathbf{v}_j \rangle x_i x_j.$$

- 线性项——类似逻辑回归。
- 成对项——每对特征都贡献一个双线性交互，
  每个特征由一个 $k$ 维隐向量 $\mathbf{v}_i$ 表示
  （就像一个嵌入）。

关键技巧：成对和可以在
$O(kn)$ 而非 $O(n^2)$ 时间内算出：

$$\sum_{i<j} \langle \mathbf{v}_i, \mathbf{v}_j \rangle x_i x_j = \tfrac{1}{2} \sum_f \big[ (\sum_i v_{i,f} x_i)^2 - \sum_i v_{i,f}^2 x_i^2 \big].$$

这一结构对稀疏独热广告特征上的 **CTR 预测**十分有用。
它推广了 MF（两个特征 = 用户 +
物品），并把逻辑回归作为特例包含进来。
:::

::: {.slide title="平方展开消去成对循环"}
@fm-an-efficient-optimization-criterion
:::

::: {.slide title="两个累加器计算所有成对系数"}
@fm-model-implementation
:::

::: {.slide title="字段索引表示稀疏类别输入"}
标准稀疏特征基准——每行有多个独热
类别字段：

@fm-load-the-advertising-dataset
:::

::: {.slide title="二元对数损失训练点击 logits"}
二元交叉熵 + Adam：

@-fm-train-the-model
:::

::: {.slide title="二元对数损失训练点击 logits（续）"}
训练各 epoch 上的损失与准确率：

@!fm-train-the-model
:::

::: {.slide title="低秩系数在特征对之间共享信息"}
- FM = 线性模型 + 双线性特征交互，所有
  特征对共享隐因子结构。
- 闭式 $O(kn)$ 成对计算
  使 FM 在拥有数百万字段的稀疏特征上依然实用。
- 推广了 MF；是 DeepFM（下一份幻灯片）与
 众多生产级 CTR 模型的基础。
:::
