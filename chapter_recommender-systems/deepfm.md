# Deep Factorization Machines

二阶因子分解机为每个特征对分配一个结构化的系数，但它的得分中不包含任何同时涉及三个或更多特征值的交互。将一个 MLP 应用于所有字段嵌入之上可以表示这种联合依赖，但它并不保留 FM 显式的成对项。DeepFM :cite:`Guo.Tang.Ye.ea.2017` 把这两种归纳偏置结合起来，并在二者之间共享嵌入表。

这种区别是架构层面的，而不是保证其中一个分支只学到"低阶"效应、另一个分支只学到"高阶"效应。它们各自学到的角色取决于数据、正则化和优化过程。


## Model Architectures

假设一个样本从 $f$ 个字段中各取一个类别值。一个共享的查找表把这些值映射为嵌入 $\mathbf{e}_1,\ldots,\mathbf{e}_f\in\mathbb{R}^k$。FM 分支在其成对内积中使用这些嵌入。与此同时，深度分支将它们拼接起来：

$$\mathbf{z}^{(0)}=[\mathbf{e}_1;\mathbf{e}_2;\cdots;\mathbf{e}_f]\in\mathbb{R}^{fk}.$$

$$
\mathbf{z}^{(\ell)}=\alpha_\ell\!\left(\mathbf{W}^{(\ell)}\mathbf{z}^{(\ell-1)}+\mathbf{b}^{(\ell)}\right), \qquad \ell=1,\ldots,L.
$$

设 $s_{\mathrm{FM}}$ 为 FM 的 logit，$s_{\mathrm{DNN}}=\mathbf{a}^\top\mathbf{z}^{(L)}+b$ 为深度分支的 logit。它们的和决定点击概率：

$$
\hat p(y=1\mid\mathbf{x})=\sigma(s_{\mathrm{FM}}+s_{\mathrm{DNN}}).
$$

![DeepFM 在两个分支中使用同一张字段嵌入表。FM 分支计算线性项和成对项；MLP 分支变换拼接后的嵌入。在 sigmoid 之前将二者的 logit 相加即得到点击概率。](../img/rec-deepfm.svg)

DeepFM 是将显式交互项与学到的非线性特征相结合的若干方式之一；另一种做法是把非线性层直接应用于交互特征 :cite:`He.Chua.2017`。

```{.python .input #deepfm-model-architectures  n=2}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #deepfm-model-architectures  n=2}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #deepfm-model-architectures-1}
#@tab mxnet, pytorch
import os
```

## Implementation of DeepFM
DeepFM 的实现与 FM 类似。我们保持 FM 部分不变，并使用一个以 `relu` 为激活函数的 MLP 模块，同时用 Dropout 来正则化模型。MLP 的神经元数量可以通过 `mlp_dims` 超参数调节。

```{.python .input #deepfm-implementation-of-deepfm  n=2}
#@tab mxnet
class DeepFM(nn.Block):
    def __init__(self, field_dims, num_factors, mlp_dims, drop_rate=0.1):
        super(DeepFM, self).__init__()
        num_inputs = int(sum(field_dims))
        self.embedding = nn.Embedding(num_inputs, num_factors)
        self.fc = nn.Embedding(num_inputs, 1)
        self.linear_layer = nn.Dense(1, use_bias=True)
        input_dim = self.embed_output_dim = len(field_dims) * num_factors
        self.mlp = nn.Sequential()
        for dim in mlp_dims:
            self.mlp.add(nn.Dense(dim, 'relu', True, in_units=input_dim))
            self.mlp.add(nn.Dropout(rate=drop_rate))
            input_dim = dim
        self.mlp.add(nn.Dense(in_units=input_dim, units=1))

    def forward(self, x):
        embed_x = self.embedding(x)
        square_of_sum = mnp.sum(embed_x, axis=1) ** 2
        sum_of_square = mnp.sum(embed_x ** 2, axis=1)
        inputs = mnp.reshape(embed_x, (-1, self.embed_output_dim))
        x = self.linear_layer(self.fc(x).sum(1)) \
            + 0.5 * (square_of_sum - sum_of_square).sum(1, keepdims=True) \
            + self.mlp(inputs)
        return x
```

```{.python .input #deepfm-implementation-of-deepfm  n=2}
#@tab pytorch
class DeepFM(nn.Module):
    def __init__(self, field_dims, num_factors, mlp_dims, drop_rate=0.1):
        super().__init__()
        num_inputs = int(sum(field_dims))
        self.embedding = nn.Embedding(num_inputs, num_factors)
        self.fc = nn.Embedding(num_inputs, 1)
        self.linear_layer = nn.Linear(1, 1)
        input_dim = self.embed_output_dim = len(field_dims) * num_factors
        mlp_layers = []
        for dim in mlp_dims:
            mlp_layers.append(nn.Linear(input_dim, dim))
            mlp_layers.append(nn.ReLU())
            mlp_layers.append(nn.Dropout(p=drop_rate))
            input_dim = dim
        mlp_layers.append(nn.Linear(input_dim, 1))
        self.mlp = nn.Sequential(*mlp_layers)

    def forward(self, x):
        embed_x = self.embedding(x)
        square_of_sum = embed_x.sum(dim=1) ** 2
        sum_of_square = (embed_x ** 2).sum(dim=1)
        inputs = embed_x.reshape(-1, self.embed_output_dim)
        x = self.linear_layer(self.fc(x).sum(dim=1)) \
            + 0.5 * (square_of_sum - sum_of_square).sum(dim=1, keepdim=True) \
            + self.mlp(inputs)
        return x
```

## Training and Evaluating the Model
数据加载过程与 FM 相同。我们将 DeepFM 的 MLP 分量设为一个金字塔结构（30-20-10）的三层稠密网络。其他所有超参数与 FM 保持一致。

```{.python .input #deepfm-training-and-evaluating-the-model  n=4}
#@tab mxnet
batch_size = 2048
data_dir = d2l.download_extract('ctr')
train_data = d2l.CTRDataset(os.path.join(data_dir, 'train.csv'))
test_data = d2l.CTRDataset(os.path.join(data_dir, 'test.csv'),
                           feat_mapper=train_data.feat_mapper,
                           defaults=train_data.defaults)
field_dims = train_data.field_dims
train_iter = gluon.data.DataLoader(
    train_data, shuffle=True, last_batch='rollover', batch_size=batch_size,
    num_workers=d2l.get_dataloader_workers())
test_iter = gluon.data.DataLoader(
    test_data, shuffle=False, last_batch='rollover', batch_size=batch_size,
    num_workers=d2l.get_dataloader_workers())
devices = d2l.try_all_gpus()
net = DeepFM(field_dims, num_factors=10, mlp_dims=[30, 20, 10])
net.initialize(init.Xavier(), device=devices)
lr, num_epochs, optimizer = 0.01, 30, 'adam'
trainer = gluon.Trainer(net.collect_params(), optimizer,
                        {'learning_rate': lr})
loss = gluon.loss.SigmoidBinaryCrossEntropyLoss()
d2l.train_ch13(net, train_iter, test_iter, loss, trainer, num_epochs, devices)
```

```{.python .input #deepfm-training-and-evaluating-the-model  n=4}
#@tab pytorch
batch_size = 2048
data_dir = d2l.download_extract('ctr')
train_data = d2l.CTRDataset(os.path.join(data_dir, 'train.csv'))
test_data = d2l.CTRDataset(os.path.join(data_dir, 'test.csv'),
                           feat_mapper=train_data.feat_mapper,
                           defaults=train_data.defaults)
field_dims = train_data.field_dims
train_iter = torch.utils.data.DataLoader(
    train_data, shuffle=True, drop_last=True, batch_size=batch_size,
    num_workers=d2l.get_dataloader_workers())
test_iter = torch.utils.data.DataLoader(
    test_data, shuffle=False, drop_last=True, batch_size=batch_size,
    num_workers=d2l.get_dataloader_workers())
devices = d2l.try_all_gpus()
net = DeepFM(field_dims, num_factors=10, mlp_dims=[30, 20, 10])

def init_weights(m):
    if type(m) == nn.Linear:
        nn.init.xavier_uniform_(m.weight)
    if type(m) == nn.Embedding:
        nn.init.xavier_uniform_(m.weight)

net.apply(init_weights)
lr, num_epochs = 0.01, 30
optimizer = torch.optim.Adam(net.parameters(), lr=lr)
loss = nn.BCEWithLogitsLoss(reduction='none')
d2l.train_ch13(net, train_iter, test_iter, loss, optimizer, num_epochs, devices)
```

在这一特定的数据划分和优化设置下，图中所示 DeepFM 的运行比 FM 更快地达到更低的损失。这只是一个示意性对比，并不能证明 DeepFM 在所有数据集或超参数对齐的搜索中都优于 FM。

## Summary

* DeepFM 将一个 FM 分支与一个共享字段嵌入的 MLP 分支的 logit 相加。
* FM 提供显式的成对项；MLP 则允许所有嵌入字段之间存在联合的非线性依赖。

## Exercises

1. 将 FM 的成对项
   $\sum_{a<b}\langle\mathbf e_a,\mathbf e_b\rangle$ 写成关于拼接嵌入的二次型
   $\mathbf z^{(0)\top}\mathbf A\,\mathbf z^{(0)}$，并给出 $\mathbf A$。ReLU MLP
   计算的是 $\mathbf z^{(0)}$ 的分段线性函数。证明：在半径为
   $\rho$ 的球上，任何此类函数作为成对项的近似，其最大误差在
   $\rho\to\infty$ 时至少按 $\rho^2$ 的比例增长。这对
   "在 MLP 之上加入显式 FM 项"有什么启示？
1. 上一节的 `FM` 运行使用 $k=20$ 和 0.02 的学习率，而 DeepFM
   运行使用 $k=10$ 和 0.01。用 $k=10$ 和 0.01 的学习率
   重跑两者，并添加第三个模型，它保留线性项
   和 MLP 但去掉成对项。报告各模型在各个 epoch 中的最低测试
   log loss。在设置一致的情况下，
   训练运行之后所述的比较是否仍然成立？
1. DeepFM 让两个分支共享同一组嵌入，而 NeuMF 给它的
   两个分支各自独立的表。修改 `DeepFM`，使 MLP 拥有自己的
   嵌入表，并按上述设置报告两个版本的参数量
   和最低测试 log loss。共享这张表
   约束了什么？
1. 出现在 $n$ 个训练曝光中的特征值的嵌入行，只在包含其中之一的
   小批量中才收到来自数据的梯度，而 MLP 的每个权重在
   每个小批量中都会收到梯度。在 15,000 条训练曝光、
   批大小为 2,048 且丢弃不完整最后一批的条件下，计算每个 epoch 中更新 $n=4$
   （默认 `min_threshold`）的某个值所在行的
   期望小批量数。
   收集所有稀有值的每个字段的默认行又有何不同？
   这两类参数中哪一类从 Adam 的
   逐坐标步长中获益更多？
1. 将 `mlp_dims` 分别设为 `[30, 20, 10]`、`[100, 100]` 和
   `[400, 400, 400]`（:cite:`Guo.Tang.Ye.ea.2017` 的设置）来训练 DeepFM。对每种设置，
   报告 MLP 参数量以及训练损失和最低测试
   log loss。哪种设置对 15,000 条训练曝光过拟合，
   dropout 率取 0.5 会改变结论吗？

:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/407)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/407)
:end_tab:

<!-- slides -->

::: {.slide title="DeepFM"}
**DeepFM**（Guo 等，2017）——将因子分解机
与深度 MLP 相结合，并共享嵌入表。

- **FM 分支**——线性 + 成对双线性交互
  （与上一张幻灯片相同）。
- **深度分支**——拼接所有字段嵌入，送入
  一个 MLP。捕捉双线性 FM
  遗漏的*高阶*非线性交互。

最终预测：$\sigma(\hat y_{FM} + \hat y_{Deep})$。
端到端训练。自 2017 年起，这成为 CTR 模型
广泛使用的模板：显式交互项加上
学到的非线性特征混合。
:::

::: {.slide title="Shared embeddings feed two distinct score branches"}
共享嵌入同时馈入 FM 头和深度 MLP
头：

![DeepFM 架构：共享的字段嵌入同时馈入 FM 分支和深度 MLP 分支。](../img/rec-deepfm.svg)

$$\hat y = \sigma(\hat y^{(FM)} + \hat y^{(DNN)})$$
:::

::: {.slide title="The implementation adds logits before the sigmoid"}
@deepfm-implementation-of-deepfm
:::

::: {.slide title="A controlled comparison must hold the protocol fixed"}
与 FM 一节相同的 CTR 流水线——只有模型
改变：

@-deepfm-training-and-evaluating-the-model
:::

::: {.slide title="A controlled comparison (cont.)"}
训练各 epoch 上的损失与精度：

@!deepfm-training-and-evaluating-the-model
:::

::: {.slide title="Explicit pair terms and an MLP encode different biases"}
- DeepFM = FM（低阶）+ 深度 MLP（高阶），
  共享同一张嵌入表。
- 与 FM 相同的输入格式；仅多一个分支。
- wide/deep 交互模型家族的
  一员：显式低阶项加上非线性特征混合器
  和 sigmoid 头。
- 与对独立编码的用户和物品分别打分的检索架构不同，
  DeepFM 在对单个候选打分之前
  融合所有曝光特征。
:::
