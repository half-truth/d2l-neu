# 基于神经协同过滤的个性化排序

点击、购买和浏览事件比显式评分更容易记录，但它们构成了一个不同的统计问题。被观测到的事件是兴趣的证据；而未被观测到的事件可能仅仅反映了缺乏曝光。因此，我们寻求一个能为每位用户对候选物品进行排序的分数，并用采样得到的未观测物品来训练它。神经矩阵分解（NeuMF）:cite:`He.Liao.Zhang.ea.2017` 用两个互补的特征映射来构造这个分数：一个与矩阵分解密切相关的逐元素交互，以及一个作用于用户和物品嵌入的多层网络。

## NeuMF 模型

广义矩阵分解（GMF）分支将用户 $u$ 和物品 $i$ 关联到向量 $\mathbf{p}_u,\mathbf{q}_i\in\mathbb{R}^k$，并构造

$$
\begin{aligned}
\mathbf{x}_{\mathrm{GMF}} = \mathbf{p}_u \odot \mathbf{q}_i,
\end{aligned}
$$

其中 $\odot$ 表示逐元素相乘。与点积 $\mathbf{p}_u^\top\mathbf{q}_i$ 不同，这一运算保留了全部 $k$ 个坐标方向的乘积，供最终预测层使用。

多层感知机（MLP）分支使用另一组嵌入 $\mathbf{U}_u$ 和 $\mathbf{V}_i$。从二者的拼接出发，它计算

$$
\begin{aligned}
\mathbf{z}^{(1)} &= [\mathbf{U}_u;\mathbf{V}_i], \\
\mathbf{z}^{(\ell)} &= \alpha_\ell\!\left(\mathbf{W}^{(\ell)}\mathbf{z}^{(\ell-1)}+\mathbf{b}^{(\ell)}\right), \qquad \ell=2,\ldots,L,
\end{aligned}
$$

其中 $[\cdot;\cdot]$ 表示拼接，$\alpha_\ell$ 是第 $\ell$ 层的激活函数。分开的嵌入让两个分支能够用各自计算所需要的坐标系来表示用户和物品。

NeuMF 将两个特征向量拼接起来，并施加一个可学习的线性读出。由于 BPR 只依赖分数之差，实现中直接返回原始分数
$$
s_{ui} = \mathbf{h}^\top[\mathbf{x}_{\mathrm{GMF}};\mathbf{z}^{(L)}].
$$
在一个单独校准的模型中，可以用 sigmoid 把这个 logit 转换为逐点概率，但不应把它插在 BPR 分数差之前。

![NeuMF 将保留逐坐标乘积的 GMF 分支与变换拼接用户和物品嵌入的 MLP 分支结合起来。线性读出将组合后的特征映射为隐式反馈分数。](../img/rec-neumf.svg)

```{.python .input #neumf-the-neumf-model  n=1}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #neumf-the-neumf-model  n=1}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #neumf-the-neumf-model-1}
#@tab mxnet
import mxnet as mx
import random
```

```{.python .input #neumf-the-neumf-model-1}
#@tab pytorch
import random
```

## 模型实现
下面的代码实现了 NeuMF 模型。它由一个广义矩阵分解模型和一个使用不同用户与物品嵌入向量的 MLP 组成。MLP 的结构由参数 `nums_hiddens` 控制。默认使用 ReLU 作为激活函数。

```{.python .input #neumf-model-implementation  n=2}
#@tab mxnet
class NeuMF(nn.Block):
    def __init__(self, num_factors, num_users, num_items, nums_hiddens):
        super().__init__()
        self.P = nn.Embedding(num_users, num_factors)
        self.Q = nn.Embedding(num_items, num_factors)
        self.U = nn.Embedding(num_users, num_factors)
        self.V = nn.Embedding(num_items, num_factors)
        self.mlp = nn.Sequential()
        for num_hiddens in nums_hiddens:
            self.mlp.add(nn.Dense(num_hiddens, activation='relu',
                                  use_bias=True))
        # Output raw logits; BPRLoss applies sigmoid internally, so adding
        # a sigmoid here would compose with it and squash gradients.
        self.prediction_layer = nn.Dense(1, use_bias=False)

    def forward(self, user_id, item_id):
        p_mf = self.P(user_id)
        q_mf = self.Q(item_id)
        gmf = p_mf * q_mf
        p_mlp = self.U(user_id)
        q_mlp = self.V(item_id)
        mlp = self.mlp(mnp.concatenate([p_mlp, q_mlp], axis=1))
        con_res = mnp.concatenate([gmf, mlp], axis=1)
        return self.prediction_layer(con_res)
```

```{.python .input #neumf-model-implementation  n=2}
#@tab pytorch
class NeuMF(nn.Module):
    def __init__(self, num_factors, num_users, num_items, nums_hiddens):
        super().__init__()
        self.P = nn.Embedding(num_users, num_factors)
        self.Q = nn.Embedding(num_items, num_factors)
        self.U = nn.Embedding(num_users, num_factors)
        self.V = nn.Embedding(num_items, num_factors)
        mlp_layers = []
        input_size = num_factors * 2
        for num_hiddens in nums_hiddens:
            mlp_layers.append(nn.Linear(input_size, num_hiddens))
            mlp_layers.append(nn.ReLU())
            input_size = num_hiddens
        self.mlp = nn.Sequential(*mlp_layers)
        # Output raw logits; BPRLoss applies sigmoid internally, so adding
        # a sigmoid here would compose with it and squash gradients.
        self.prediction_layer = nn.Linear(num_factors + nums_hiddens[-1], 1,
                                          bias=False)

    def forward(self, user_id, item_id):
        p_mf = self.P(user_id)
        q_mf = self.Q(item_id)
        gmf = p_mf * q_mf
        p_mlp = self.U(user_id)
        q_mlp = self.V(item_id)
        mlp = self.mlp(torch.cat([p_mlp, q_mlp], dim=1))
        con_res = torch.cat([gmf, mlp], dim=1)
        return self.prediction_layer(con_res)
```

## 带负采样的自定义数据集

对于成对排序而言，采样分布是目标函数的一部分。下面的数据集从每位用户已观测训练物品的补集中均匀采样。样本在每次访问时重新抽取，因此重复的每一个 epoch 都会把已观测物品与不同的未观测物品进行比较。

这个紧凑的实验同时把留出的正样本从采样池中剔除。这避免了给同一物品赋予相反的标签，但也在训练期间查询了评估事件的身份。严格的最终测试应当改为在验证用户上调整这一选择，或者定义一个不使用测试标签的提议分布，然后把测试物品的身份保留到评估阶段。

```{.python .input #neumf-customized-dataset-with-negative-sampling  n=3}
#@tab mxnet
class PRDataset(gluon.data.Dataset):
    def __init__(self, users, items, candidates, num_items, test_items=None):
        self.users = users
        self.items = items
        # Precompute each user's negative pool once: items the user has not
        # interacted with in train, excluding the known held-out positive.
        # This avoids a contradictory sampled label but uses evaluation identity;
        # see the protocol limitation in the surrounding text.
        all_items = set(range(num_items))
        test_items = test_items or {}
        self.neg_pool = {
            u: list(all_items - set(candidates.get(u, [])) - set(test_items.get(u, [])))
            for u in candidates}

    def __len__(self):
        return len(self.users)

    def __getitem__(self, idx):
        neg_items = self.neg_pool[int(self.users[idx])]
        indices = random.randint(0, len(neg_items) - 1)
        return self.users[idx], self.items[idx], neg_items[indices]
```

```{.python .input #neumf-customized-dataset-with-negative-sampling  n=3}
#@tab pytorch
class PRDataset(torch.utils.data.Dataset):
    def __init__(self, users, items, candidates, num_items, test_items=None):
        self.users = users
        self.items = items
        # Precompute each user's negative pool once: items the user has not
        # interacted with in train, excluding the known held-out positive.
        # This avoids a contradictory sampled label but uses evaluation identity;
        # see the protocol limitation in the surrounding text.
        all_items = set(range(num_items))
        test_items = test_items or {}
        self.neg_pool = {
            u: list(all_items - set(candidates.get(u, [])) - set(test_items.get(u, [])))
            for u in candidates}

    def __len__(self):
        return len(self.users)

    def __getitem__(self, idx):
        neg_items = self.neg_pool[int(self.users[idx])]
        indices = random.randint(0, len(neg_items) - 1)
        return self.users[idx], self.items[idx], neg_items[indices]
```

## 基于时间先后留出的评估

对每位用户 $u$，最后一个被观测到的物品 $g_u$ 被留出，并在包含 $g_u$ 以及训练历史中未观测物品的评估候选集 $C_u$ 内进行排序。候选集是评估协议的一部分：对全部物品排序与对采样子集排序通常会产生不同的数值。截断值为 $\ell$ 的命中率是

$$
\operatorname{Hit}@\ell = \frac{1}{|\mathcal{U}|}\sum_{u\in\mathcal{U}}\mathbf{1}\{\operatorname{rank}_u(g_u)\leq\ell\}.
$$

它记录留出物品是否出现在前 $\ell$ 个候选之中，然后对用户取平均。相应的逐用户 AUC 是其他候选物品得分低于留出物品的比例：

$$
\operatorname{AUC}=\frac{1}{|\mathcal{U}|}\sum_{u\in\mathcal{U}}\frac{1}{|C_u|-1}\sum_{j\in C_u\setminus\{g_u\}}\mathbf{1}\{\hat y_{u g_u}>\hat y_{uj}\}.
$$

该公式不给并列情况记分；一个给并列记半分的协议必须明确说明这一点。命中率与 AUC 回答的是不同的问题，二者都无法纠正这样的事实：一次留出的点击同时反映了曝光与偏好。

下面的函数计算每位用户的命中数与 AUC。

```{.python .input #neumf-evaluator-1  n=4}
#@tab mxnet
#@save
def hit_and_auc(rankedlist, test_matrix, k):
    hits_k = [(idx, val) for idx, val in enumerate(rankedlist[:k])
              if val in set(test_matrix)]
    hits_all = [(idx, val) for idx, val in enumerate(rankedlist)
                if val in set(test_matrix)]
    max = len(rankedlist) - 1
    auc = 1.0 * (max - hits_all[0][0]) / max if len(hits_all) > 0 else 0
    return len(hits_k), auc
```

```{.python .input #neumf-evaluator-1  n=4}
#@tab pytorch
#@save
def hit_and_auc(rankedlist, test_matrix, k):
    hits_k = [(idx, val) for idx, val in enumerate(rankedlist[:k])
              if val in set(test_matrix)]
    hits_all = [(idx, val) for idx, val in enumerate(rankedlist)
                if val in set(test_matrix)]
    max = len(rankedlist) - 1
    auc = 1.0 * (max - hits_all[0][0]) / max if len(hits_all) > 0 else 0
    return len(hits_k), auc
```

然后，按如下方式计算整体的 Hit rate 与 AUC。注意，为了清晰起见，`evaluate_ranking` 在一个逐用户的 Python 循环中重建并按 `sorted` 排序每位用户的候选分数；高效的做法应当批量地为所有用户打分，并用一次 top-k 调用选出头部物品。

```{.python .input #neumf-evaluator-2  n=5}
#@tab mxnet
#@save
def evaluate_ranking(net, test_input, seq, candidates, num_users, num_items,
                     devices):
    ranked_list, ranked_items, hit_rate, auc = {}, {}, [], []
    all_items = set([i for i in range(num_items)])
    for u in range(num_users):
        neg_items = list(all_items - set(candidates[int(u)]))
        user_ids, item_ids, x, scores = [], [], [], []
        [item_ids.append(i) for i in neg_items]
        [user_ids.append(u) for _ in neg_items]
        x.extend([mnp.array(user_ids)])
        if seq is not None:
            x.append(seq[user_ids, :])
        x.extend([mnp.array(item_ids)])
        test_data_iter = gluon.data.DataLoader(
            gluon.data.ArrayDataset(*x), shuffle=False, last_batch="keep",
            batch_size=1024)
        for index, values in enumerate(test_data_iter):
            x = [gluon.utils.split_and_load(v, devices, even_split=False)
                 for v in values]
            scores.extend([list(net(*t).asnumpy()) for t in zip(*x)])
        scores = [item for sublist in scores for item in sublist]
        item_scores = list(zip(item_ids, scores))
        ranked_list[u] = sorted(item_scores, key=lambda t: t[1], reverse=True)
        ranked_items[u] = [r[0] for r in ranked_list[u]]
        temp = hit_and_auc(ranked_items[u], test_input[u], 50)
        hit_rate.append(temp[0])
        auc.append(temp[1])
    return mnp.mean(mnp.array(hit_rate)), mnp.mean(mnp.array(auc))
```

```{.python .input #neumf-evaluator-2  n=5}
#@tab pytorch
#@save
def evaluate_ranking(net, test_input, seq, candidates, num_users, num_items,
                     devices):
    ranked_list, ranked_items, hit_rate, auc = {}, {}, [], []
    all_items = set([i for i in range(num_items)])
    for u in range(num_users):
        neg_items = list(all_items - set(candidates[int(u)]))
        user_ids, item_ids, scores = [], [], []
        [item_ids.append(i) for i in neg_items]
        [user_ids.append(u) for _ in neg_items]
        x = [torch.tensor(user_ids)]
        if seq is not None:
            x.append(seq[user_ids, :])
        x.extend([torch.tensor(item_ids)])
        test_data_iter = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(*x), shuffle=False,
            batch_size=1024)
        for values in test_data_iter:
            values = [v.to(devices[0]) for v in values]
            # `net` returns a 1-D tensor of logits per batch; ravel
            # ensures we always extend with scalars regardless of whether
            # the model emits shape (B,) or (B, 1).
            scores.extend(net(*values).detach().cpu().numpy().ravel().tolist())
        item_scores = list(zip(item_ids, scores))
        ranked_list[u] = sorted(item_scores, key=lambda t: t[1], reverse=True)
        ranked_items[u] = [r[0] for r in ranked_list[u]]
        temp = hit_and_auc(ranked_items[u], test_input[u], 50)
        hit_rate.append(temp[0])
        auc.append(temp[1])
    return sum(hit_rate) / len(hit_rate), sum(auc) / len(auc)
```

## 模型的训练与评估

训练函数定义如下。我们以成对的方式训练模型。

```{.python .input #neumf-training-and-evaluating-the-model-1  n=6}
#@tab mxnet
#@save
def train_ranking(net, train_iter, test_iter, loss, trainer, test_seq_iter,
                  num_users, num_items, num_epochs, devices, evaluator,
                  candidates, eval_step=1):
    timer, hit_rate, auc = d2l.Timer(), 0, 0
    animator = d2l.Animator(xlabel='epoch', xlim=[1, num_epochs], ylim=[0, 1],
                            legend=['test hit rate', 'test AUC'])
    for epoch in range(num_epochs):
        metric = d2l.Accumulator(3)
        for i, values in enumerate(train_iter):
            input_data = []
            for v in values:
                input_data.append(gluon.utils.split_and_load(v, devices))
            with autograd.record():
                p_pos = [net(*t) for t in zip(*input_data[:-1])]
                p_neg = [net(*t) for t in zip(*input_data[:-2],
                                              input_data[-1])]
                ls = [loss(p, n) for p, n in zip(p_pos, p_neg)]
            [l.backward(retain_graph=False) for l in ls]
            # Per-batch loss only; accumulating across batches inside `l`
            # turned the printed train-loss into a quadratic sum.
            batch_loss = sum([l.asnumpy() for l in ls]).mean()
            trainer.step(values[0].shape[0])
            metric.add(batch_loss, values[0].shape[0], values[0].size)
            timer.stop()
        with autograd.predict_mode():
            if (epoch + 1) % eval_step == 0:
                hit_rate, auc = evaluator(net, test_iter, test_seq_iter,
                                          candidates, num_users, num_items,
                                          devices)
                animator.add(epoch + 1, (hit_rate, auc))
    print(f'train loss {metric[0] / metric[1]:.3f}, '
          f'test hit rate {float(hit_rate):.3f}, test AUC {float(auc):.3f}')
    print(f'{metric[2] * num_epochs / timer.sum():.1f} examples/sec '
          f'on {str(devices)}')
```

```{.python .input #neumf-training-and-evaluating-the-model-1  n=6}
#@tab pytorch
#@save
def train_ranking(net, train_iter, test_iter, loss, optimizer, test_seq_iter,
                  num_users, num_items, num_epochs, devices, evaluator,
                  candidates, eval_step=1):
    timer, hit_rate, auc = d2l.Timer(), 0, 0
    animator = d2l.Animator(xlabel='epoch', xlim=[1, num_epochs], ylim=[0, 1],
                            legend=['test hit rate', 'test AUC'])
    for epoch in range(num_epochs):
        metric = d2l.Accumulator(3)
        for i, values in enumerate(train_iter):
            input_data = [v.to(devices[0]) for v in values]
            p_pos = net(*input_data[:-1])
            p_neg = net(*input_data[:-2], input_data[-1])
            ls = loss(p_pos, p_neg)
            optimizer.zero_grad()
            ls.backward()
            optimizer.step()
            # Per-batch loss only; accumulating across batches inside `l`
            # turned the printed train-loss into a quadratic sum.
            metric.add(ls.item(), values[0].shape[0], values[0].numel())
            timer.stop()
        with torch.no_grad():
            if (epoch + 1) % eval_step == 0:
                hit_rate, auc = evaluator(net, test_iter, test_seq_iter,
                                          candidates, num_users, num_items,
                                          devices)
                animator.add(epoch + 1, (hit_rate, auc))
    print(f'train loss {metric[0] / metric[1]:.3f}, '
          f'test hit rate {float(hit_rate):.3f}, test AUC {float(auc):.3f}')
    print(f'{metric[2] * num_epochs / timer.sum():.1f} examples/sec '
          f'on {str(devices)}')
```

现在，我们可以加载 MovieLens 100k 数据集并训练模型。由于 MovieLens 数据集中只有评分，我们把这些评分二值化为 0 和 1（会有一定的精度损失）。如果用户对某物品评过分，我们认为其隐式反馈为 1，否则为 0。对物品评分这一动作可以视为提供隐式反馈的一种形式。这里我们以 `seq-aware` 模式划分数据集，将每个用户最近交互的物品留出用于测试。

```{.python .input #neumf-training-and-evaluating-the-model-2  n=11}
#@tab mxnet
batch_size = 1024
df, num_users, num_items = d2l.read_data_ml100k()
train_data, test_data = d2l.split_data_ml100k(df, num_users, num_items,
                                              'seq-aware')
users_train, items_train, ratings_train, candidates = d2l.load_data_ml100k(
    train_data, num_users, num_items, feedback="implicit")
users_test, items_test, ratings_test, test_iter = d2l.load_data_ml100k(
    test_data, num_users, num_items, feedback="implicit")
train_iter = gluon.data.DataLoader(
    PRDataset(users_train, items_train, candidates, num_items,
              test_items=test_iter), batch_size,
    True, last_batch="rollover", num_workers=d2l.get_dataloader_workers())
```

```{.python .input #neumf-training-and-evaluating-the-model-2  n=11}
#@tab pytorch
batch_size = 1024
df, num_users, num_items = d2l.read_data_ml100k()
train_data, test_data = d2l.split_data_ml100k(df, num_users, num_items,
                                              'seq-aware')
users_train, items_train, ratings_train, candidates = d2l.load_data_ml100k(
    train_data, num_users, num_items, feedback="implicit")
users_test, items_test, ratings_test, test_iter = d2l.load_data_ml100k(
    test_data, num_users, num_items, feedback="implicit")
train_iter = torch.utils.data.DataLoader(
    PRDataset(users_train, items_train, candidates, num_items,
              test_items=test_iter), batch_size,
    True, num_workers=d2l.get_dataloader_workers())
```

然后我们创建并初始化模型。我们使用一个隐藏大小恒为 10 的三层 MLP。

```{.python .input #neumf-training-and-evaluating-the-model-3  n=8}
#@tab mxnet
devices = d2l.try_all_gpus()
net = NeuMF(10, num_users, num_items, nums_hiddens=[10, 10, 10])
# Xavier gives the GMF and MLP branches comparable initial activation scales.
# The model returns raw scores; BPR applies a sigmoid to their difference.
net.initialize(device=devices, force_reinit=True, init=mx.init.Xavier())
```

```{.python .input #neumf-training-and-evaluating-the-model-3  n=8}
#@tab pytorch
devices = d2l.try_all_gpus()
net = NeuMF(10, num_users, num_items, nums_hiddens=[10, 10, 10])
def init_weights(m):
    if type(m) == nn.Linear or type(m) == nn.Embedding:
        nn.init.normal_(m.weight, std=0.01)
net.apply(init_weights)
net = net.to(devices[0])
```

下面的代码训练模型。

```{.python .input #neumf-training-and-evaluating-the-model-4  n=12}
#@tab mxnet
lr, num_epochs, wd, optimizer = 0.01, 10, 1e-5, 'adam'
loss = d2l.BPRLoss()
trainer = gluon.Trainer(net.collect_params(), optimizer,
                        {"learning_rate": lr, 'wd': wd})
train_ranking(net, train_iter, test_iter, loss, trainer, None, num_users,
              num_items, num_epochs, devices, evaluate_ranking, candidates,
              eval_step=5)
```

```{.python .input #neumf-training-and-evaluating-the-model-4  n=12}
#@tab pytorch
lr, num_epochs, wd = 0.01, 10, 1e-5
loss = d2l.BPRLoss()
optimizer = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
train_ranking(net, train_iter, test_iter, loss, optimizer, None, num_users,
              num_items, num_epochs, devices, evaluate_ranking, candidates)
```

## 小结

* NeuMF 将逐坐标的隐因子交互与由拼接的用户、物品嵌入计算得到的非线性特征结合起来。
* 两个分支使用相互独立的嵌入，并且只在预测层汇合。

## 练习

1. 用训练集中交互次数给每个候选物品打分（对每位用户给出相同的分数），
   并将这个流行度排序包装在一个前向传播忽略用户的模块中，用
   `evaluate_ranking` 进行评估。把它的 hit rate 和 AUC 与 NeuMF 的结果并列
   报告。NeuMF 高于 0.5 的 AUC 中，流行度一项能解释多少？
1. 证明仅有 GMF 分支（读出为 $\mathbf h$）时，其计算为
   $\mathbf p_u^\top\operatorname{diag}(\mathbf h)\,\mathbf q_i$，因此它恰好
   表示一个具有 $k$ 个隐因子的点积模型的分数。然后证明：如果 MLP 分支没有
   激活函数，它对分数的贡献具有 $f(u)+g(i)$ 的形式，且 $f(u)$ 会从 BPR
   使用的每一个分数差中消去。要让 MLP 分支刻画用户与物品之间的交互，它需要
   什么？
1. 用 `HingeLossbRec` 替换 `BPRLoss` 训练 NeuMF，保持其他设置不变，并报告
   hit rate 与 AUC。在训练结束时，测量 hinge 损失为零的训练三元组所占的
   比例，并解释这一比例对其余 epoch 收到的梯度意味着什么。
1. 分别单独训练 GMF 分支、单独训练 MLP 分支，以及以 `num_factors=10` 和
   上述优化器设置训练完整的 NeuMF，并报告各自的 hit rate 与 AUC。统计每个
   模型的参数量。NeuMF 的参数大部分位于哪个分支？消融实验是否表明 MLP
   分支带来了精度提升？
1. `evaluate_ranking` 将留出物品与全部未观测物品一起排序。
   :cite:`He.Liao.Zhang.ea.2017` 的评估则是将其与 100 个采样的未观测物品
   一起排序。实现这个采样协议，并报告在两种协议下 NeuMF 以及第一题的流行度
   排序在截断值 10 处的 hit rate。两个模型的先后次序会改变吗？解释为什么在
   采样候选上计算的指标未必保持其在完整候选集上的次序。

:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/403)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/403)
:end_tab:

<!-- slides -->

::: {.slide title="神经矩阵分解"}
**NeuMF**（He 等，2017）——基于隐式反馈的神经协同
过滤。两条并行的通路汇入同一个预测：

- **GMF**（广义矩阵分解）——用户与物品嵌入的
  逐元素乘积。即"线性"通路。
- **MLP**——用户与物品嵌入的拼接，送入
  全连接 MLP。即"非线性"通路。

将两条通路的输出拼接并投影为一个标量分数。
用 BPR 损失 + 采样负例进行训练。

$$\mathcal{L}_{BPR} = -\sum_{(u,i,j)}
\log \sigma(\hat y_{ui} - \hat y_{uj}), \quad j \notin I_u^+.$$

本节幻灯片整合了：NeuMF 模型 + 带负采样的
自定义数据集 + 留一法排序评估器
（Hit@50、AUC）——推荐系统评估的经典组合。
:::

::: {.slide title="GMF 与 MLP 提供互补的特征映射"}
每侧各两张嵌入表（GMF 一张、MLP 一张）；
一侧做逐元素乘积，另一侧做拼接→MLP；
最后拼接 → 线性原始分数：

![NeuMF 架构：GMF 与 MLP 两条通路在给用户-物品对打分之前融合。](../img/rec-neumf.svg)
:::

::: {.slide title="GMF 与 MLP 特征映射（续）"}
实现中每个分支、每一侧各保留一张嵌入表：

@neumf-model-implementation
:::

::: {.slide title="未观测物品是被采样的比较对象，而非不喜欢"}
每个训练实例：一个（用户，正样本物品）加上采样负例，由数据集即时抽取：

@neumf-customized-dataset-with-negative-sampling
:::

::: {.slide title="Hit@50 与 AUC"}
标准排序指标：

- **Hit@50**——留出的正样本是否落在了前
  50 个推荐之中？
- **AUC**——留出的正样本是否排在
  未观测物品之前？这是成对排序的视角，
  而不是校准评分的指标。

$$\textrm{Hit@}K = \mathbf{1}\{\textrm{rank}(i^+) \le K\}.$$

@neumf-evaluator-1
:::

::: {.slide title="Hit@50 与 AUC（续）"}
`evaluate_ranking` 为每位用户对候选物品排序，并对两个指标取平均：

@neumf-evaluator-2
:::

::: {.slide title="训练与评估使用不同的候选角色"}
BPR 损失 + Adam：每次更新都把一个正样本物品的分数抬到高于一个采样负例：

@neumf-training-and-evaluating-the-model-1
:::

::: {.slide title="时间先后留出回答的是前瞻性问题"}
把 MovieLens 评分二值化为隐式反馈，然后留出
每位用户最近的一次交互，做留一法排序：

@neumf-training-and-evaluating-the-model-2
:::

::: {.slide title="分支嵌入各自独立地特化"}
模型对 GMF 与 MLP 使用各自独立的嵌入。Xavier 初始化使
两个分支的初始尺度大致相当：

@neumf-training-and-evaluating-the-model-3
:::

::: {.slide title="指标取决于评估候选集"}
::: {.cols .vc}
::: {.col}
最后的输出应当按排序质量来解读：更高的
Hit@50 与 AUC 意味着留出物品被排在了更多
未观测候选之上。它们不是评分预测指标：

@-neumf-training-and-evaluating-the-model-4
:::

::: {.col .fig}
@!neumf-training-and-evaluating-the-model-4
:::
:::
:::

::: {.slide title="NeuMF 从两个交互映射中学习分数"}
- NeuMF = GMF（逐元素乘积）+ MLP（拼接）→
  融合分数。
- 基于隐式反馈的训练，使用 BPR + 负采样。
- Hit@50 / AUC 对应排序行为；当 0 大多意味着"未观测"而非明确的
  不喜欢时，RMSE 是一个糟糕的优化目标。
- 它是"如何把 MF 与 MLP 结合起来"的标准参考文献；
  请在概念上与 DeepFM、AutoInt 这类 CTR 架构区分开，
  后者对特征丰富的曝光记录打分。
:::