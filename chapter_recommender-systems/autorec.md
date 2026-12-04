# AutoRec：用自编码器进行评分预测

矩阵分解为每个用户和每个物品各分配一个向量，并用双线性函数为其交互打分。AutoRec 则用一个非线性重构映射来取代这一打分（:cite:`Sedhain.Menon.Sanner.ea.2015`）。它的输入是评分矩阵中一条部分可观测的行或列，其输出预测同一用户或同一物品的评分。决定哪些重构误差进入损失函数的，是观测掩码，而不是为缺失条目填入的填充值。

与普通自编码器一样，AutoRec 包含一个编码器、一个隐藏表示和一个解码器。它的独特之处在于所重构的数据：稀疏的评分向量，而不是完整观测的样本。隐藏表示与解码器根据观测到的输出坐标上的误差联合学习得到；未观测坐标处的预测则提供推荐结果。

基于物品的 AutoRec 在用户维度上重构单个物品的评分列。基于用户的变体将同样的构造应用于用户行。我们这里开发基于物品的版本。


## 模型

设 $\mathbf R\in\mathbb R^{m\times n}$ 包含 $m$ 个用户对 $n$ 个物品的评分，并令 $M_{ui}=1$ 表示 $R_{ui}$ 已观测，否则为 $0$。对物品 $i$，网络输入是填充后的向量 $\mathbf x_i=\mathbf M_{*i}\odot\mathbf R_{*i}\in\mathbb R^m$。零只是计算上的填充值；$\mathbf M$ 决定哪些条目缺失。设隐藏层宽度为 $h$，基于物品的 AutoRec 计算

$$
h_\theta(\mathbf x_i)
=f\!\left(\mathbf Wg(\mathbf V\mathbf x_i+\boldsymbol\mu)+\mathbf b\right),
$$

其中 $\mathbf V\in\mathbb R^{h\times m}$、
$\boldsymbol\mu\in\mathbb R^h$、$\mathbf W\in\mathbb R^{m\times h}$、
$\mathbf b\in\mathbb R^m$。输出对每个用户包含一个重构出的评分。

观测掩码作用在输出误差上：

$$
\underset{\theta}{\operatorname{minimize}}\quad
\sum_{i=1}^n\sum_{u=1}^m
M_{ui}\big(R_{ui}-h_\theta(\mathbf x_i)_u\big)^2
+\lambda\big(\|\mathbf W\|_F^2+\|\mathbf V\|_F^2\big).
$$

掩码操作移除了未观测*输出*对应的损失项。它并不把参数更新限制在某个参数子集上：每一个影响了已观测重构的编码器或解码器参数都可能收到梯度。

```{.python .input #autorec-model  n=3}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #autorec-model  n=3}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #autorec-model-1}
#@tab mxnet
import mxnet as mx
```

## 实现模型

该实现使用 sigmoid 编码器、线性解码器，并在隐藏表示上施加 dropout。训练时，将预测乘以二值观测掩码，使平方损失与上式逐元素目标等价。评估时则需要未经掩码的输出，因为其未观测坐标正是我们关心的预测。这段代码假设所有已记录的评分都是正数，因此 `sign(input)` 就是二值掩码。

```{.python .input #autorec-implementing-the-model  n=2}
#@tab mxnet
class AutoRec(nn.Block):
    def __init__(self, num_hidden, num_users, dropout=0.05):
        super(AutoRec, self).__init__()
        self.encoder = nn.Dense(num_hidden, activation='sigmoid',
                                use_bias=True)
        self.decoder = nn.Dense(num_users, use_bias=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input):
        hidden = self.dropout(self.encoder(input))
        pred = self.decoder(hidden)
        if autograd.is_training():  # Mask unobserved output errors
            return pred * mnp.sign(input)
        else:
            return pred
```

```{.python .input #autorec-implementing-the-model  n=2}
#@tab pytorch
class AutoRec(nn.Module):
    def __init__(self, num_hidden, num_users, dropout=0.05):
        super().__init__()
        self.encoder = nn.Linear(num_users, num_hidden)
        self.decoder = nn.Linear(num_hidden, num_users)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input):
        hidden = self.dropout(torch.sigmoid(self.encoder(input)))
        pred = self.decoder(hidden)
        if self.training:  # Mask unobserved output errors
            return pred * torch.sign(input)
        else:
            return pred
```

## 重新实现评估函数

由于输入和输出都发生了变化，我们需要重新实现评估函数，同时仍以 RMSE 作为精度度量。

```{.python .input #autorec-reimplementing-the-evaluator  n=3}
#@tab mxnet
def evaluator(network, inter_matrix, test_data, devices):
    scores = []
    for values in inter_matrix:
        feat = gluon.utils.split_and_load(values, devices, even_split=False)
        scores.extend([network(i).asnumpy() for i in feat])
    recons = mnp.array([item for sublist in scores for item in sublist])
    # Calculate the test RMSE
    rmse = mnp.sqrt(mnp.sum(mnp.square(test_data - mnp.sign(test_data) * recons))
                   / mnp.sum(mnp.sign(test_data)))
    return float(rmse)
```

```{.python .input #autorec-reimplementing-the-evaluator  n=3}
#@tab pytorch
def evaluator(network, inter_matrix, test_data, devices):
    network.eval()
    scores = []
    with torch.no_grad():
        for values in inter_matrix:
            values = values.to(devices[0])
            scores.append(network(values).cpu().numpy())
    recons = np.concatenate(scores, axis=0)
    # Calculate the test RMSE
    rmse = np.sqrt(
        np.sum(np.square(test_data - np.sign(test_data) * recons))
        / np.sum(np.sign(test_data)))
    return float(rmse)
```

## 训练与评估模型

我们在前面定义的 MovieLens 划分上训练 AutoRec，并在留出的已观测评分上报告 RMSE。在这一轮运行中，其 RMSE 与矩阵分解运行的结果只能作为局部结果比较：二者的架构、调参预算和随机波动都没有得到足够好的控制，无法把差异单独归因于非线性。

```{.python .input #autorec-training-and-evaluating-the-model  n=4}
#@tab mxnet
devices = d2l.try_all_gpus()
# Load the MovieLens 100K dataset
df, num_users, num_items = d2l.read_data_ml100k()
train_data, test_data = d2l.split_data_ml100k(df, num_users, num_items)
_, _, _, train_inter_mat = d2l.load_data_ml100k(train_data, num_users,
                                                num_items)
_, _, _, test_inter_mat = d2l.load_data_ml100k(test_data, num_users,
                                               num_items)
train_iter = gluon.data.DataLoader(train_inter_mat, shuffle=True,
                                   last_batch="rollover", batch_size=256,
                                   num_workers=d2l.get_dataloader_workers())
test_iter = gluon.data.DataLoader(mnp.array(train_inter_mat), shuffle=False,
                                  last_batch="keep", batch_size=1024,
                                  num_workers=d2l.get_dataloader_workers())
# Model initialization, training, and evaluation
net = AutoRec(500, num_users)
net.initialize(device=devices, force_reinit=True, init=mx.init.Normal(0.01))
lr, num_epochs, wd, optimizer = 0.002, 25, 1e-5, 'adam'
loss = gluon.loss.L2Loss()
trainer = gluon.Trainer(net.collect_params(), optimizer,
                        {"learning_rate": lr, 'wd': wd})
d2l.train_recsys_rating(net, train_iter, test_iter, loss, trainer, num_epochs,
                        devices, evaluator, inter_mat=test_inter_mat)
```

```{.python .input #autorec-training-and-evaluating-the-model  n=4}
#@tab pytorch
devices = d2l.try_all_gpus()
# Load the MovieLens 100K dataset
df, num_users, num_items = d2l.read_data_ml100k()
train_data, test_data = d2l.split_data_ml100k(df, num_users, num_items)
_, _, _, train_inter_mat = d2l.load_data_ml100k(train_data, num_users,
                                                num_items)
_, _, _, test_inter_mat = d2l.load_data_ml100k(test_data, num_users,
                                               num_items)
train_inter_mat_t = torch.tensor(train_inter_mat, dtype=torch.float32)
test_inter_mat_np = np.array(test_inter_mat)
train_iter = torch.utils.data.DataLoader(train_inter_mat_t, shuffle=True,
                                         drop_last=True, batch_size=256,
                                         num_workers=d2l.get_dataloader_workers())
test_iter = torch.utils.data.DataLoader(train_inter_mat_t, shuffle=False,
                                        batch_size=1024,
                                        num_workers=d2l.get_dataloader_workers())
# Model initialization, training, and evaluation
net = AutoRec(500, num_users)
nn.init.normal_(net.encoder.weight, std=0.01)
nn.init.normal_(net.decoder.weight, std=0.01)
net = net.to(devices[0])
lr, num_epochs, wd = 0.002, 25, 1e-5
loss = nn.MSELoss(reduction='sum')
optimizer = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
timer = d2l.Timer()
animator = d2l.Animator(xlabel='epoch', xlim=[1, num_epochs], ylim=[0, 2],
                        legend=['train loss', 'test RMSE'])
for epoch in range(num_epochs):
    net.train()
    total_loss, n = 0., 0
    for i, values in enumerate(train_iter):
        timer.start()
        values = values.to(devices[0])
        optimizer.zero_grad()
        preds = net(values)
        # The model already zeros out predictions where the input rating is
        # 0 (unobserved). Comparing against `values` directly therefore
        # gives a loss that only penalizes observed entries, matching the
        # masked-loss formulation used in the MXNet branch.
        l = loss(preds, values)
        l.backward()
        optimizer.step()
        total_loss += l.item()
        n += values.shape[0]
        timer.stop()
    test_rmse = evaluator(net, test_iter, test_inter_mat_np, devices)
    train_l = total_loss / n
    animator.add(epoch + 1, (train_l, test_rmse))
print(f'train loss {total_loss / n:.3f}, test RMSE {test_rmse:.3f}')
```

## 小结

* AutoRec 学习一个从部分观测的评分向量到其重构的非线性映射；观测掩码把训练误差限制在已知评分上。
* 在此处使用的 MovieLens 划分和超参数下，AutoRec 的测试 RMSE 低于矩阵分解运行的结果。这一局部比较并非对两类模型的一般性排序。



## 练习

1. 证明本节的基于物品的 AutoRec 在没有训练评分时对每个物品预测出相同的向量
   $f(\mathbf W g(\boldsymbol\mu)+\mathbf b)$，因此每个用户给所有这样的物品打出相同的分数。
   将其与 `MF` 对训练中从未出现的物品的预测进行比较。模型需要什么样的输入才能给新物品
   打出不同的分数？
1. 评估器从每个物品的*训练*列出发重构它，并将重构结果与测试评分比较。预测如果把
   `test_inter_mat` 的列输入网络，测试 RMSE 会如何变化，然后用训练好的 `net` 计算它。
   为什么这个数值并不能度量预测能力？
1. AutoRec 在 `split_data_ml100k` 上以其默认的
   `split_mode='random'` 训练，而矩阵分解实验使用 `split_and_load_ml100k`，
   其默认值是 `'seq-aware'`。请在本文使用的随机划分上训练 `MF`，在
   `seq-aware` 划分上训练 AutoRec，并把四个测试 RMSE 列成表格。小结中的比较在共享
   划分上还成立吗？
1. 以隐藏层宽度 $h\in\{50, 200, 500, 1000\}$ 和 dropout
   率 $0.05$ 与 $0.5$ 训练 AutoRec，并把测试 RMSE 列成表格。将每个宽度下的参数量与
   训练评分数目进行比较。哪种设置过拟合？更大的 dropout 率会改变最佳宽度吗？
1. 通过转置评分矩阵实现基于用户的 AutoRec，使每个输入是长度为 $n$ 的用户行。
   将参数量、每个 epoch 的输入向量数目以及每个输入向量中已观测条目的平均数目
   与基于物品的模型进行比较，并在同一划分上报告其测试 RMSE。

:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/401)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/401)
:end_tab:

<!-- slides -->

::: {.slide title="AutoRec"}
**AutoRec**（Sedhain 等，2015）——把协同过滤重新表述为
自编码器重构。

输入是单个物品的*部分观测*评分向量（评分矩阵的
1 列，长度 = 用户数，未观测条目
填 0）。自编码器对它进行重构。损失只在*已观测*
位置计算——未观测条目被忽略。

$$\mathcal{L} = \sum_{(u,i) \in \Omega} (r_{ui} - h(\mathbf{r}_{*i}; \theta)_u)^2 + \lambda \|\theta\|^2.$$

补上了纯矩阵分解所缺少的非线性。两种变体：
**基于用户**（输入 = 该用户给出的评分）与
**基于物品**（输入 = 该物品收到的评分）。本章幻灯片实现
基于物品的版本。
:::

::: {.slide title="观测掩码区分缺失与零"}
设置单元选择后端专属的 `d2l` 包与
张量库。两种后缀中的模型本身是同一个想法：
在掩码损失下重构物品评分向量。

@autorec-model
:::

::: {.slide title="AutoRec 重构稀疏评分向量"}
编码器：线性 -> 激活 -> 瓶颈层。解码器：线性
-> 评分。训练时，前向传播会掩掉未观测的
条目，使梯度只来自已知评分：

@autorec-implementing-the-model
:::

::: {.slide title="带掩码的评估器"}
只在已观测位置计算 RMSE（把 0 掩掉）：

@autorec-reimplementing-the-evaluator
:::

::: {.slide title="只有已观测评分参与重构误差"}
标准 SGD；掩码损失是把自编码器损失
变成推荐器的关键技巧：

@-autorec-training-and-evaluating-the-model
:::

::: {.slide title="只有已观测评分参与（续）"}
在图中观察两个信号：训练损失应当下降，而
测试 RMSE 应当趋于稳定而不是发散。当重构持续
变好但留出 RMSE 变差时，就出现了过拟合。

@!autorec-training-and-evaluating-the-model
:::

::: {.slide title="AutoRec 用非线性重构取代双线性打分"}
- AutoRec = 带掩码损失的评分向量自编码器。
- 在矩阵分解与完整神经协同过滤之间的
  一座非线性桥梁。
- 基于用户或基于物品；在 MovieLens 上
  基于物品通常略优。
- 稠密神经协同过滤模型（NeuMF，下一组幻灯片）以显式的用户/物品嵌入
  取代原始评分向量，建立在同一思想之上。
:::
