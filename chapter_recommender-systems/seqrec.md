# 序列感知推荐系统

交互矩阵记录了哪些交互发生过，却丢弃了它们的顺序。当最近的行为透露出一种短期意图时，这种省略就会产生影响：一个正在比较相机的读者接下来可能想要一张存储卡，即使其长期历史都与书籍有关。序列感知推荐器则条件于一个有序的、通常带时间戳的交互历史 :cite:`Quadrana.Cremonesi.Jannach.2018`。

Caser :cite:`Tang.Wang.2018` 将最近 $L$ 个物品表示为一个矩阵，并应用两种卷积。水平滤波器检测跨越若干连续物品的局部模式；垂直滤波器在整个窗口上组合同一嵌入坐标。得到的短期表示与表示长期偏好的用户嵌入相连接。

## 模型架构

设 $S^u=(S_1^u,\ldots,S_{|S^u|}^u)$ 为用户 $u$ 按时间顺序排列的交互。为了对时刻 $t$ 的物品打分，Caser 将其前面 $L$ 个物品嵌入为如下矩阵的行：

$$
\mathbf{E}^{(u, t)} = \begin{bmatrix} \mathbf{q}_{S_{t-L}^u} \\ \vdots \\ \mathbf{q}_{S_{t-2}^u} \\ \mathbf{q}_{S_{t-1}^u} \end{bmatrix},
$$

其中 $\mathbf{Q}\in\mathbb{R}^{n\times k}$ 是物品嵌入矩阵，$\mathbf{q}_i$ 是它的第 $i$ 行。因此 $\mathbf{E}^{(u,t)}\in\mathbb{R}^{L\times k}$ 的行对应时间，列对应嵌入坐标。图像的类比只用于说明滤波器的形状；两个轴都不是空间意义上的。

对于水平滤波器 $j$，选取高度 $h_j\in\{1,\ldots,L\}$ 和权重 $\mathbf{F}^j\in\mathbb{R}^{h_j\times k}$。该滤波器对每个连续的 $h_j$ 个物品的块打分，最大池化保留其最强的响应：

$$
\begin{aligned}
c_{j,s} &= \rho\!\left(\langle\mathbf{F}^j,\mathbf{E}^{(u,t)}_{s:s+h_j-1,:}\rangle+a_j\right),\\
o_j &= \max_s c_{j,s}, \qquad j=1,\ldots,d,
\end{aligned}
$$

这里 $\rho$ 是激活函数，$\langle\cdot,\cdot\rangle$ 是 Frobenius 内积。$d$ 个池化后的响应构成 $\mathbf{o}\in\mathbb{R}^d$。垂直滤波器 $\mathbf{G}^j\in\mathbb{R}^{L\times1}$ 则对每个嵌入坐标分别组合全部 $L$ 个时间步。将 $d'$ 个这样的滤波器的输出拼接起来得到

$$
\mathbf{o}'=[\rho((\mathbf{E}^{(u,t)})^\top\mathbf{G}^1+a'_1);\ldots;\rho((\mathbf{E}^{(u,t)})^\top\mathbf{G}^{d'}+a'_{d'})]\in\mathbb{R}^{kd'}.
$$

两个分支被拼接起来并映射为一个 $k$ 维表示：

$$
\mathbf{z} = \phi(\mathbf{W}[\mathbf{o};\mathbf{o}'] + \mathbf{b}),
$$

其中 $\mathbf{W}\in\mathbb{R}^{k\times(d+kd')}$，$\mathbf{b}\in\mathbb{R}^k$。向量 $\mathbf{z}\in\mathbb{R}^k$ 概括了最近的窗口。

为了保留最近窗口之外的信息，最终得分还包含一个用户嵌入 $\mathbf{p}_u\in\mathbb{R}^k$：

$$
\hat{y}_{uit} = \mathbf{v}_i^\top[\mathbf{z};\mathbf{p}_u] + b'_i.
$$

这里 $\mathbf{v}_i\in\mathbb{R}^{2k}$ 和 $b'_i$ 是物品特有的输出参数。该得分可以用 BPR 损失或成对 hinge 损失来训练；无论哪种情况，负样本物品都是作为训练比较而采样的，而不是被观测到的不喜欢。


![Caser 将最近 $L$ 次交互嵌入为一个矩阵。水平滤波器检测连续物品之间的模式，垂直滤波器在整个窗口上聚合一个嵌入坐标，用户嵌入为物品得分提供更长期的信息。](../img/rec-caser.svg)

我们首先导入所需的库。

```{.python .input #seqrec-model-architectures  n=3}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #seqrec-model-architectures  n=3}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #seqrec-model-architectures-1}
#@tab mxnet
import mxnet as mx
import random
```

```{.python .input #seqrec-model-architectures-1}
#@tab pytorch
import random
```

## 模型实现
下面的代码实现了 Caser 模型。它由一个垂直卷积层、一个水平卷积层和一个全连接层组成。

```{.python .input #seqrec-model-implementation  n=4}
#@tab mxnet
class Caser(nn.Block):
    def __init__(self, num_factors, num_users, num_items, L=5, d=16,
                 d_prime=4, drop_ratio=0.05):
        super().__init__()
        self.P = nn.Embedding(num_users, num_factors)
        self.Q = nn.Embedding(num_items, num_factors)
        self.d_prime, self.d = d_prime, d
        # Vertical convolution layer
        self.conv_v = nn.Conv2D(d_prime, (L, 1), in_channels=1)
        # Horizontal convolution layer
        h = [i + 1 for i in range(L)]
        self.conv_h, self.max_pool = nn.Sequential(), nn.Sequential()
        for i in h:
            self.conv_h.add(nn.Conv2D(d, (i, num_factors), in_channels=1))
            self.max_pool.add(nn.MaxPool1D(L - i + 1))
        # Fully connected layer
        self.fc1_dim_v, self.fc1_dim_h = d_prime * num_factors, d * len(h)
        self.fc = nn.Dense(in_units=d_prime * num_factors + d * L,
                           activation='relu', units=num_factors)
        self.Q_prime = nn.Embedding(num_items, num_factors * 2)
        self.b = nn.Embedding(num_items, 1)
        self.dropout = nn.Dropout(drop_ratio)

    def forward(self, user_id, seq, item_id):
        item_embs = mnp.expand_dims(self.Q(seq), 1)
        user_emb = self.P(user_id)
        out, out_h, out_v, out_hs = None, None, None, []
        if self.d_prime:
            out_v = self.conv_v(item_embs)
            out_v = out_v.reshape(out_v.shape[0], self.fc1_dim_v)
        if self.d:
            for conv, maxp in zip(self.conv_h, self.max_pool):
                conv_out = mnp.squeeze(npx.relu(conv(item_embs)), axis=3)
                t = maxp(conv_out)
                pool_out = mnp.squeeze(t, axis=2)
                out_hs.append(pool_out)
            out_h = mnp.concatenate(out_hs, axis=1)
        out = mnp.concatenate([out_v, out_h], axis=1)
        z = self.fc(self.dropout(out))
        x = mnp.concatenate([z, user_emb], axis=1)
        # batch_size is 4096 here, so bare squeeze (collapsing all singleton
        # axes) is safe and produces matched shapes for the positive
        # (item_id shape (B,1)) and negative (item_id shape (B,)) paths.
        q_prime_i = mnp.squeeze(self.Q_prime(item_id))
        b = mnp.squeeze(self.b(item_id))
        res = (x * q_prime_i).sum(1) + b
        return res
```

```{.python .input #seqrec-model-implementation  n=4}
#@tab pytorch
class Caser(nn.Module):
    def __init__(self, num_factors, num_users, num_items, L=5, d=16,
                 d_prime=4, drop_ratio=0.05):
        super().__init__()
        self.P = nn.Embedding(num_users, num_factors)
        self.Q = nn.Embedding(num_items, num_factors)
        self.d_prime, self.d = d_prime, d
        # Vertical convolution layer
        self.conv_v = nn.Conv2d(1, d_prime, (L, 1))
        # Horizontal convolution layer
        h = [i + 1 for i in range(L)]
        self.conv_h = nn.ModuleList(
            [nn.Conv2d(1, d, (i, num_factors)) for i in h])
        self.max_pool = nn.ModuleList(
            [nn.MaxPool1d(L - i + 1) for i in h])
        # Fully connected layer
        self.fc1_dim_v, self.fc1_dim_h = d_prime * num_factors, d * len(h)
        self.fc = nn.Sequential(
            nn.Linear(d_prime * num_factors + d * L, num_factors),
            nn.ReLU())
        self.Q_prime = nn.Embedding(num_items, num_factors * 2)
        self.b = nn.Embedding(num_items, 1)
        self.dropout = nn.Dropout(drop_ratio)

    def forward(self, user_id, seq, item_id):
        item_embs = self.Q(seq).unsqueeze(1)
        user_emb = self.P(user_id)
        out, out_h, out_v, out_hs = None, None, None, []
        if self.d_prime:
            out_v = self.conv_v(item_embs)
            out_v = out_v.reshape(out_v.shape[0], self.fc1_dim_v)
        if self.d:
            for conv, maxp in zip(self.conv_h, self.max_pool):
                conv_out = torch.relu(conv(item_embs)).squeeze(3)
                t = maxp(conv_out)
                pool_out = t.squeeze(2)
                out_hs.append(pool_out)
            out_h = torch.cat(out_hs, dim=1)
        out = torch.cat([out_v, out_h], dim=1)
        z = self.fc(self.dropout(out))
        x = torch.cat([z, user_emb], dim=1)
        # batch_size is 4096 here, so bare squeeze (collapsing all singleton
        # axes) is safe and produces matched shapes for the positive
        # (item_id shape (B,1)) and negative (item_id shape (B,)) paths.
        q_prime_i = self.Q_prime(item_id).squeeze()
        b = self.b(item_id).squeeze()
        res = (x * q_prime_i).sum(1) + b
        return res
```

## 带负采样的序列数据集
`SeqDataset` 将每个用户按时间顺序排列的历史转换为下一物品样本。在窗口长度为 $L$ 时，一个样本包含用户标识、$L$ 个连续物品，以及紧随其后的那个物品。该实现将最后一次交互保留用于测试，并且只从更早的事件构造训练窗口，防止未来的物品进入训练输入。它还为每个正样本目标采样一个未被观测的物品，以构造成对损失。

与 NeuMF 实验一样，负样本池排除已知的保留正样本。这避免了自相矛盾的采样标签，但在训练期间用到了评估事件的身份；由此得到的数值是为了说明模型和指标，而非严格的测试集完全隔离协议。

![九次按时间的交互且 $L=5$ 时，最后一个物品被保留用于测试。在前八次交互上滑动长度为五的窗口产生三个训练输入，每个输入与其观测到的下一物品以及一个采样的未观测物品配对。](../img/rec-seq-data.svg)

```{.python .input #seqrec-sequential-dataset-with-negative-sampling  n=5}
#@tab mxnet
class SeqDataset(gluon.data.Dataset):
    def __init__(self, user_ids, item_ids, L, num_users, num_items,
                 candidates, test_items=None):
        user_ids, item_ids = mnp.array(user_ids), mnp.array(item_ids)
        sort_idx = mnp.array(sorted(range(len(user_ids)),
                                   key=lambda k: user_ids[k]))
        u_ids, i_ids = user_ids[sort_idx], item_ids[sort_idx]
        temp, u_ids = {}, u_ids.asnumpy()
        # Precompute each user's negative pool once: items the user has not
        # interacted with in train, excluding the known held-out positive.
        # This is a disclosed protocol shortcut; see the surrounding text.
        all_items = set(range(num_items))
        test_items = test_items or {}
        self.neg_pool = {
            u: list(all_items - set(candidates.get(u, [])) - set(test_items.get(u, [])))
            for u in candidates}
        [temp.setdefault(u_ids[i], []).append(i) for i, _ in enumerate(u_ids)]
        temp = sorted(temp.items(), key=lambda x: x[0])
        u_ids = mnp.array([i[0] for i in temp])
        idx = mnp.array([i[1][0] for i in temp])
        self.ns = ns = int(sum([c - L if c >= L + 1 else 1 for c
                                in mnp.array([len(i[1]) for i in temp])]))
        self.seq_items = mnp.zeros((ns, L))
        self.seq_users = mnp.zeros(ns, dtype='int32')
        self.seq_tgt = mnp.zeros((ns, 1))
        self.test_seq = mnp.zeros((num_users, L))
        test_users, _uid = mnp.empty(num_users), None
        for i, (uid, i_seq) in enumerate(self._seq(u_ids, i_ids, idx, L + 1)):
            if uid != _uid:
                self.test_seq[uid][:] = i_seq[-L:]
                test_users[uid], _uid = uid, uid
            self.seq_tgt[i][:] = i_seq[-1:]
            self.seq_items[i][:], self.seq_users[i] = i_seq[:L], uid

    def _win(self, tensor, window_size, step_size=1):
        if len(tensor) - window_size >= 0:
            for i in range(len(tensor), 0, - step_size):
                if i - window_size >= 0:
                    yield tensor[i - window_size:i]
                else:
                    break
        else:
            yield tensor

    def _seq(self, u_ids, i_ids, idx, max_len):
        for i in range(len(idx)):
            stop_idx = None if i >= len(idx) - 1 else int(idx[i + 1])
            for s in self._win(i_ids[int(idx[i]):stop_idx], max_len):
                yield (int(u_ids[i]), s)

    def __len__(self):
        return self.ns

    def __getitem__(self, idx):
        neg = self.neg_pool[int(self.seq_users[idx])]
        i = random.randint(0, len(neg) - 1)
        return (self.seq_users[idx], self.seq_items[idx], self.seq_tgt[idx],
                neg[i])
```

```{.python .input #seqrec-sequential-dataset-with-negative-sampling  n=5}
#@tab pytorch
class SeqDataset(torch.utils.data.Dataset):
    def __init__(self, user_ids, item_ids, L, num_users, num_items,
                 candidates, test_items=None):
        user_ids = torch.tensor(user_ids, dtype=torch.long)
        item_ids = torch.tensor(item_ids, dtype=torch.long)
        sort_idx = sorted(range(len(user_ids)),
                          key=lambda k: user_ids[k].item())
        sort_idx = torch.tensor(sort_idx, dtype=torch.long)
        u_ids, i_ids = user_ids[sort_idx], item_ids[sort_idx]
        temp, u_ids_np = {}, u_ids.numpy()
        # Precompute each user's negative pool once: items the user has not
        # interacted with in train, excluding the known held-out positive.
        # This is a disclosed protocol shortcut; see the surrounding text.
        all_items = set(range(num_items))
        test_items = test_items or {}
        self.neg_pool = {
            u: list(all_items - set(candidates.get(u, [])) - set(test_items.get(u, [])))
            for u in candidates}
        [temp.setdefault(u_ids_np[i], []).append(i)
         for i, _ in enumerate(u_ids_np)]
        temp = sorted(temp.items(), key=lambda x: x[0])
        u_ids = torch.tensor([i[0] for i in temp], dtype=torch.long)
        idx = torch.tensor([i[1][0] for i in temp], dtype=torch.long)
        self.ns = ns = int(sum([c - L if c >= L + 1 else 1 for c
                                in [len(i[1]) for i in temp]]))
        self.seq_items = torch.zeros(ns, L, dtype=torch.long)
        self.seq_users = torch.zeros(ns, dtype=torch.long)
        self.seq_tgt = torch.zeros(ns, 1, dtype=torch.long)
        self.test_seq = torch.zeros(num_users, L, dtype=torch.long)
        test_users, _uid = torch.empty(num_users), None
        for i, (uid, i_seq) in enumerate(self._seq(u_ids, i_ids, idx, L + 1)):
            if uid != _uid:
                self.test_seq[uid][:] = i_seq[-L:]
                test_users[uid], _uid = uid, uid
            self.seq_tgt[i][:] = i_seq[-1:]
            self.seq_items[i][:], self.seq_users[i] = i_seq[:L], uid

    def _win(self, tensor, window_size, step_size=1):
        if len(tensor) - window_size >= 0:
            for i in range(len(tensor), 0, - step_size):
                if i - window_size >= 0:
                    yield tensor[i - window_size:i]
                else:
                    break
        else:
            yield tensor

    def _seq(self, u_ids, i_ids, idx, max_len):
        for i in range(len(idx)):
            stop_idx = None if i >= len(idx) - 1 else int(idx[i + 1])
            for s in self._win(i_ids[int(idx[i]):stop_idx], max_len):
                yield (int(u_ids[i]), s)

    def __len__(self):
        return self.ns

    def __getitem__(self, idx):
        neg = self.neg_pool[int(self.seq_users[idx])]
        i = random.randint(0, len(neg) - 1)
        return (self.seq_users[idx], self.seq_items[idx], self.seq_tgt[idx],
                neg[i])
```

## 加载 MovieLens 100K 数据集

接下来，我们以序列感知模式读取并划分 MovieLens 100K 数据集，并用上面实现的序列数据加载器加载训练数据。

```{.python .input #seqrec-load-the-movielens-100k-dataset  n=6}
#@tab mxnet
TARGET_NUM, L, batch_size = 1, 5, 4096
df, num_users, num_items = d2l.read_data_ml100k()
train_data, test_data = d2l.split_data_ml100k(df, num_users, num_items,
                                              'seq-aware')
users_train, items_train, ratings_train, candidates = d2l.load_data_ml100k(
    train_data, num_users, num_items, feedback="implicit")
users_test, items_test, ratings_test, test_iter = d2l.load_data_ml100k(
    test_data, num_users, num_items, feedback="implicit")
train_seq_data = SeqDataset(users_train, items_train, L, num_users,
                            num_items, candidates, test_items=test_iter)
train_iter = gluon.data.DataLoader(train_seq_data, batch_size, True,
                                   last_batch="rollover",
                                   num_workers=d2l.get_dataloader_workers())
test_seq_iter = train_seq_data.test_seq
train_seq_data[0]
```

```{.python .input #seqrec-load-the-movielens-100k-dataset  n=6}
#@tab pytorch
TARGET_NUM, L, batch_size = 1, 5, 4096
df, num_users, num_items = d2l.read_data_ml100k()
train_data, test_data = d2l.split_data_ml100k(df, num_users, num_items,
                                              'seq-aware')
users_train, items_train, ratings_train, candidates = d2l.load_data_ml100k(
    train_data, num_users, num_items, feedback="implicit")
users_test, items_test, ratings_test, test_iter = d2l.load_data_ml100k(
    test_data, num_users, num_items, feedback="implicit")
train_seq_data = SeqDataset(users_train, items_train, L, num_users,
                            num_items, candidates, test_items=test_iter)
train_iter = torch.utils.data.DataLoader(train_seq_data, batch_size,
                                         shuffle=True, drop_last=True,
                                         num_workers=d2l.get_dataloader_workers())
test_seq_iter = train_seq_data.test_seq
train_seq_data[0]
```

训练数据的结构如上所示。第一个元素是用户的身份，第二个是该用户最近喜欢的五个物品的列表，第三个是该用户在这五个之后喜欢的目标物品，第四个是随机采样的负样本物品。

## 训练模型
现在，让我们训练模型。我们使用与上一节 NeuMF 相同的设置，包括学习率、优化器和 $k$，以便结果具有可比性。

```{.python .input #seqrec-train-the-model  n=7}
#@tab mxnet
devices = d2l.try_all_gpus()
net = Caser(10, num_users, num_items, L)
net.initialize(device=devices, force_reinit=True, init=mx.init.Normal(0.01))
lr, num_epochs, wd, optimizer = 0.04, 8, 1e-5, 'adam'
loss = d2l.BPRLoss()
trainer = gluon.Trainer(net.collect_params(), optimizer,
                        {"learning_rate": lr, 'wd': wd})

# `evaluate_ranking` (which scores every (user, item) pair) is the
# bottleneck. Run it once at the end of training, rather than every
# epoch, so the cell completes in well under an hour.
d2l.train_ranking(net, train_iter, test_iter, loss, trainer,
                  test_seq_iter, num_users, num_items, num_epochs,
                  devices, d2l.evaluate_ranking, candidates,
                  eval_step=num_epochs)
```

```{.python .input #seqrec-train-the-model  n=7}
#@tab pytorch
devices = d2l.try_all_gpus()
net = Caser(10, num_users, num_items, L)
def _init(m):
    # Match MX's `init.Normal(0.01)` semantics: initialize weights *and*
    # biases, so biases don't keep their default uniform fan-in init.
    if hasattr(m, 'weight') and m.weight is not None:
        nn.init.normal_(m.weight, 0, 0.01)
    if hasattr(m, 'bias') and m.bias is not None:
        nn.init.zeros_(m.bias)
net.apply(_init)
net = net.to(devices[0])
lr, num_epochs, wd, optimizer = 0.04, 8, 1e-5, 'adam'
loss = d2l.BPRLoss()
trainer = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)

# `evaluate_ranking` is the bottleneck — it scores every (user, item)
# pair that the user has not interacted with, so per-epoch evaluation
# dominates total runtime. Setting `eval_step=num_epochs` defers
# evaluation to the final epoch only, which keeps the cell well under
# an hour while still reporting hit-rate / AUC for the trained model.
d2l.train_ranking(net, train_iter, test_iter, loss, trainer,
                  test_seq_iter, num_users, num_items, num_epochs,
                  devices, d2l.evaluate_ranking, candidates,
                  eval_step=num_epochs)
```

## 小结
* 序列感知推荐从有序的交互历史而非无序的用户--物品矩阵预测下一个物品。
* Caser 将最近窗口的卷积特征与表示长期偏好的用户嵌入相结合。

## 练习

1. 基于会话的推荐 :cite:`Hidasi.Karatzoglou.Baltrunas.ea.2015`
   在匿名浏览会话内预测下一个物品，没有用户标识。列出 Caser 在此
   设定下无法获得的输入，说明没有 $\mathbf p_u$ 时得分 $\hat y_{uit}$
   退化成什么，并描述一种对会话数据起 `seq-aware` 模式作用的
   训练/测试划分方式。
1. 证明带一个滤波器和恒等激活的垂直分支计算的是 $L$ 个物品嵌入的
   加权和，并且当滤波器权重全相等时它完全不依赖于窗口的顺序。高度
   为 1 的水平滤波器的输出对窗口的哪些重排不变？然后将每一行的
   $L$ 个物品 `test_seq_iter` 打乱，再次评估训练好的模型。它的命中率
   和 AUC 有多少依赖于窗口内的顺序？
1. 一阶马尔可夫基线为用户 $u$ 对候选 $j$ 的打分是：在所有用户按时间
   顺序的训练序列中，$j$ 紧跟在 $u$ 最近一次训练物品之后出现的次数。
   实现它，用 `evaluate_ranking` 评估，并将其命中率与 AUC 同 Caser
   以及按物品流行度排序的方法进行比较。
1. 去掉水平分支，再单独去掉垂直分支。全连接层的输入大小必须跟随
   保留的分支；按现有写法，代码在 `d=0` 或 `d_prime=0` 时会失败。
   报告完整模型和两个消融模型的命中率与 AUC。它们之间的差异是否大于
   你用不同随机种子重新训练完整模型时观察到的变化？
1. 用 $L\in\{1, 3, 5, 10\}$ 训练 Caser。当 $L=1$ 时窗口只包含上一个
   物品，因此模型是一个一阶马尔可夫模型加用户嵌入。报告每个 $L$ 的
   命中率、AUC 和训练窗口数 `len(train_seq_data)`，并解释为什么准确率
   随 $L$ 的变化不能单独归因于历史长度。


:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/404)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/404)
:end_tab:

<!-- slides -->

::: {.slide title="Sequential Recommendation with Caser"}
矩阵分解把用户历史当作一个*袋*——顺序无关紧要。但会话揭示了
袋会遗漏的短期意图：刚看完两部科幻电影的人很可能想看第三部，
而不论其全时期的平均偏好如何。

**Caser**（Tang & Wang, 2018）——卷积序列推荐器。把用户最近的
交互构造成一个 $L \times d$ 矩阵（最近 $L$ 个物品 × 嵌入维度）；
应用*水平*卷积（捕捉序列模式）和*垂直*卷积（捕捉逐点模式）；
结合每用户的隐向量来预测下一个物品。

它是基于会话的 RNN 模型与协同过滤之间的桥梁。把"你最近在做什么"
的信号与"你是谁"的信号结合起来。

训练使用与 NeuMF 相同的成对排序目标：

$$\mathcal{L}_{BPR} = -\sum_{(u,i,j)}
\log \sigma(\hat y_{uit} - \hat y_{ujt}).$$
:::

::: {.slide title="Two filter shapes summarize complementary patterns"}
作用于最近物品矩阵的两个并行 CNN 分支——水平滤波器扫描
多物品序列，垂直滤波器混合物品嵌入：

@seqrec-model-architectures
:::

::: {.slide title="Caser joins recent and long-term representations"}
嵌入表 + 并行卷积分支 + 每用户 MF 分量 → 最终得分：

@seqrec-model-implementation
:::

::: {.slide title="Chronological windows define the next-item task"}
每个样本：(用户, 最近 $L$ 个物品, 目标物品, 负样本目标)，来自每个用户的滑动窗口：

@seqrec-sequential-dataset-with-negative-sampling
:::

::: {.slide title="Each training window excludes future events"}
保留每个用户最近一次交互。一行 `(user, history, pos, neg)` 提供身份与上下文：

@seqrec-load-the-movielens-100k-dataset
:::

::: {.slide title="Pairwise loss trains next-item scores"}
与 NeuMF 相同的优化器和 BPR 损失；代价高昂的部分是为每个用户对众多候选物品排序：

@-seqrec-train-the-model
:::

::: {.slide title="Pairwise loss trains next-item scores (cont.)"}
逐轮次的训练损失与排序指标：

@!seqrec-train-the-model
:::

::: {.slide title="Order supplies evidence absent from an interaction matrix"}
- 序列感知推荐器使用最近交互的*顺序*，而不仅仅是频率。
- Caser：对最近 $L$ 个物品做 CNN + 每用户 MF 分量 + BPR 损失。
- 现代后继者：SASRec（自注意力）、BERT4Rec（BERT 式的
  掩码物品预测）。同样的思想，更具表达力的序列建模。
:::
