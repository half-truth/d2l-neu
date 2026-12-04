#  MovieLens 数据集

推荐系统研究有不少可用数据集，其中 [MovieLens](https://movielens.org/) 数据集可能是最受欢迎的数据集之一。MovieLens 是一个非商业的基于 Web 的电影推荐系统，由明尼苏达大学的研究实验室 GroupLens 于 1997 年创建并维护，目的是收集电影评分数据用于研究。MovieLens 数据对个性化推荐和社会心理学等多项研究都至关重要。


## 获取数据


MovieLens 100K 包含 943 位用户对 1,682 部电影的 $100{,}000$ 条评分，评分范围为 1 到 5 :cite:`Herlocker.Konstan.Borchers.ea.1999`。每个被纳入的用户至少评了 20 部电影，因此该数据集无法评估全新用户。压缩包中还包含时间戳以及有限的人口统计学和流派字段；本章使用 `u.data` 中的评分和时间戳。其余文件的说明见 [GroupLens 文档](http://files.grouplens.org/datasets/movielens/ml-100k-README.txt)。

首先，导入运行本节实验所需的包。

```{.python .input #movielens-getting-the-data-1  n=1}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #movielens-getting-the-data-1  n=1}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #movielens-getting-the-data-3}
#@tab mxnet, pytorch
import os
import pandas as pd
import random
```

然后，下载 MovieLens 100k 数据集，并将交互数据加载为 `DataFrame`。

```{.python .input #movielens-getting-the-data-2  n=2}
#@tab mxnet
#@save
d2l.DATA_HUB['ml-100k'] = (
    'https://files.grouplens.org/datasets/movielens/ml-100k.zip',
    'cd4dcac4241c8a4ad7badc7ca635da8a69dddb83')

#@save
def read_data_ml100k():
    data_dir = d2l.download_extract('ml-100k')
    names = ['user_id', 'item_id', 'rating', 'timestamp']
    data = pd.read_csv(os.path.join(data_dir, 'u.data'), sep='\t',
                       names=names, engine='python')
    num_users = data.user_id.unique().shape[0]
    num_items = data.item_id.unique().shape[0]
    return data, num_users, num_items
```

```{.python .input #movielens-getting-the-data-2  n=2}
#@tab pytorch
#@save
d2l.DATA_HUB['ml-100k'] = (
    'https://files.grouplens.org/datasets/movielens/ml-100k.zip',
    'cd4dcac4241c8a4ad7badc7ca635da8a69dddb83')

#@save
def read_data_ml100k():
    data_dir = d2l.download_extract('ml-100k')
    names = ['user_id', 'item_id', 'rating', 'timestamp']
    data = pd.read_csv(os.path.join(data_dir, 'u.data'), sep='\t',
                       names=names, engine='python')
    num_users = data.user_id.unique().shape[0]
    num_items = data.item_id.unique().shape[0]
    return data, num_users, num_items
```

## 数据集的统计信息

查看几条记录，可以在下游索引把标识符转换为数组位置之前，同时确认分隔符和列顺序。

```{.python .input #movielens-statistics-of-the-dataset-1  n=3}
#@tab mxnet
data, num_users, num_items = read_data_ml100k()
sparsity = 1 - len(data) / (num_users * num_items)
print(f'number of users: {num_users}, number of items: {num_items}')
print(f'matrix sparsity: {sparsity:f}')
print(data.head(5))
```

```{.python .input #movielens-statistics-of-the-dataset-1  n=3}
#@tab pytorch
data, num_users, num_items = read_data_ml100k()
sparsity = 1 - len(data) / (num_users * num_items)
print(f'number of users: {num_users}, number of items: {num_items}')
print(f'matrix sparsity: {sparsity:f}')
print(data.head(5))
```

每条记录包含用户标识符、条目标识符、评分和时间戳。把观测到的评分放入 $m\times n$ 的用户—条目矩阵后，大多数条目都是缺失的：观测到的比例为 $100{,}000/(943\cdot1{,}682)$，约 $6.3\%$。缺失既不是数值零，也不意味着不喜欢。因此，只要以稠密方式表示该矩阵，就需要一个单独的观测掩码。

接下来我们绘制不同评分的数量分布图。不出所料，它近似正态分布，大多数评分集中在 3-4 分之间。

```{.python .input #movielens-statistics-of-the-dataset-2  n=4}
#@tab mxnet
d2l.plt.hist(data['rating'], bins=5, ec='black')
d2l.plt.xlabel('Rating')
d2l.plt.ylabel('Count')
d2l.plt.title('Distribution of Ratings in MovieLens 100K')
d2l.plt.show()
```

```{.python .input #movielens-statistics-of-the-dataset-2  n=4}
#@tab pytorch
d2l.plt.hist(data['rating'], bins=5, ec='black')
d2l.plt.xlabel('Rating')
d2l.plt.ylabel('Count')
d2l.plt.title('Distribution of Ratings in MovieLens 100K')
d2l.plt.show()
```

## 划分数据集

划分方式定义了预测问题。在 `random` 模式下，每条交互被独立地分配到训练集或测试集，默认 90% 用于训练。因此相同的用户和条目可能同时出现在两个集合中，而且较晚的交互可能被用来预测较早的交互。这是一种热启动的插值协议，不应被解读为前瞻性的推荐测试。

在 `seq-aware` 模式下，每个用户最近的一次交互被留出，较早的交互按时间排序用于训练。这一协议考察的是历史能否预测之后的事件，尽管它仍然不包含冷启动的用户和条目。生产环境的评估还应保留一个验证集用于模型选择，并把测试集留作最终报告之用。下文的精简实验只使用单个留出集以保持实现简短，因此它们演示的是这些指标的机制，但并不能给出超参数选择之后的干净估计。

```{.python .input #movielens-splitting-the-dataset  n=5}
#@tab mxnet
#@save
def split_data_ml100k(data, num_users, num_items,
                      split_mode='random', test_ratio=0.1):
    """Split the dataset in random mode or seq-aware mode."""
    if split_mode == 'seq-aware':
        train_items, test_items, train_list = {}, {}, []
        for line in data.itertuples():
            u, i, rating, time = line[1], line[2], line[3], line[4]
            train_items.setdefault(u, []).append((u, i, rating, time))
            if u not in test_items or test_items[u][-1] < time:
                test_items[u] = (i, rating, time)
        for u in range(1, num_users + 1):
            train_list.extend(sorted(train_items[u], key=lambda k: k[3]))
        test_data = [(key, *value) for key, value in test_items.items()]
        # O(N) set-membership filter instead of O(N^2) list-membership.
        test_set = set(test_data)
        train_data = [item for item in train_list if item not in test_set]
        train_data = pd.DataFrame(train_data)
        test_data = pd.DataFrame(test_data)
    else:
        # Seed for deterministic splits across frameworks. Use Python's
        # `random` module rather than `np.random.default_rng` because
        # mxnet.numpy.random doesn't expose the modern numpy RNG API.
        rng = random.Random(0)
        mask = [rng.random() < 1 - test_ratio for _ in range(len(data))]
        neg_mask = [not x for x in mask]
        train_data, test_data = data[mask], data[neg_mask]
    return train_data, test_data
```

```{.python .input #movielens-splitting-the-dataset  n=5}
#@tab pytorch
#@save
def split_data_ml100k(data, num_users, num_items,
                      split_mode='random', test_ratio=0.1):
    """Split the dataset in random mode or seq-aware mode."""
    if split_mode == 'seq-aware':
        train_items, test_items, train_list = {}, {}, []
        for line in data.itertuples():
            u, i, rating, time = line[1], line[2], line[3], line[4]
            train_items.setdefault(u, []).append((u, i, rating, time))
            if u not in test_items or test_items[u][-1] < time:
                test_items[u] = (i, rating, time)
        for u in range(1, num_users + 1):
            train_list.extend(sorted(train_items[u], key=lambda k: k[3]))
        test_data = [(key, *value) for key, value in test_items.items()]
        # O(N) set-membership filter instead of O(N^2) list-membership.
        test_set = set(test_data)
        train_data = [item for item in train_list if item not in test_set]
        train_data = pd.DataFrame(train_data)
        test_data = pd.DataFrame(test_data)
    else:
        # Seed for deterministic splits across frameworks; uses Python's
        # `random` for cross-framework portability (some frameworks' numpy
        # shim lacks `np.random.default_rng`).
        rng = random.Random(0)
        mask = [rng.random() < 1 - test_ratio for _ in range(len(data))]
        neg_mask = [not x for x in mask]
        train_data, test_data = data[mask], data[neg_mask]
    return train_data, test_data
```

返回的第二个划分被命名为 `test_data`，以便与本章代码保持一致。如果它的指标被用来指导架构或超参数的选择，它实际上就在充当验证数据，此时仍需要一个单独的、未被触碰的测试划分来给出最终估计。

## 加载数据

划分之后，`load_data_ml100k` 把从 1 开始的标识符映射为从 0 开始的数组下标，并返回对齐的用户、条目和评分列表。对于显式反馈，它还会构造一个稠密的评分矩阵；对于隐式反馈，它记录每个用户观测到的条目集合。这些表示保留了上文选择的划分，在评估之前不得重新混合。

```{.python .input #movielens-loading-the-data-1  n=6}
#@tab mxnet
#@save
def load_data_ml100k(data, num_users, num_items, feedback='explicit'):
    users, items, scores = [], [], []
    inter = mnp.zeros((num_items, num_users)) if feedback == 'explicit' else {}
    for line in data.itertuples():
        user_index, item_index = int(line[1] - 1), int(line[2] - 1)
        score = int(line[3]) if feedback == 'explicit' else 1
        users.append(user_index)
        items.append(item_index)
        scores.append(score)
        if feedback == 'implicit':
            inter.setdefault(user_index, []).append(item_index)
        else:
            inter[item_index, user_index] = score
    return users, items, scores, inter
```

```{.python .input #movielens-loading-the-data-1  n=6}
#@tab pytorch
#@save
def load_data_ml100k(data, num_users, num_items, feedback='explicit'):
    users, items, scores = [], [], []
    inter = np.zeros((num_items, num_users)) if feedback == 'explicit' else {}
    for line in data.itertuples():
        user_index, item_index = int(line[1] - 1), int(line[2] - 1)
        score = int(line[3]) if feedback == 'explicit' else 1
        users.append(user_index)
        items.append(item_index)
        scores.append(score)
        if feedback == 'implicit':
            inter.setdefault(user_index, []).append(item_index)
        else:
            inter[item_index, user_index] = score
    return users, items, scores, inter
```

之后，我们把上述步骤整合在一起，它将在下一节中使用。结果用 `Dataset` 和 `DataLoader` 包装。我们保留不满一个批次的末尾批次，以免每个 epoch 静默丢失训练样本，并打乱样本顺序。

:begin_tab:`mxnet`
训练 `DataLoader` 以 `last_batch='keep'` 创建。
:end_tab:

:begin_tab:`pytorch`
训练 `DataLoader` 以 `drop_last=False` 创建。
:end_tab:

```{.python .input #movielens-loading-the-data-2  n=7}
#@tab mxnet
#@save
def split_and_load_ml100k(split_mode='seq-aware', feedback='explicit',
                          test_ratio=0.1, batch_size=256):
    data, num_users, num_items = read_data_ml100k()
    train_data, test_data = split_data_ml100k(
        data, num_users, num_items, split_mode, test_ratio)
    train_u, train_i, train_r, _ = load_data_ml100k(
        train_data, num_users, num_items, feedback)
    test_u, test_i, test_r, _ = load_data_ml100k(
        test_data, num_users, num_items, feedback)
    train_set = gluon.data.ArrayDataset(
        mnp.array(train_u), mnp.array(train_i), mnp.array(train_r))
    test_set = gluon.data.ArrayDataset(
        mnp.array(test_u), mnp.array(test_i), mnp.array(test_r))
    train_iter = gluon.data.DataLoader(
        train_set, shuffle=True, last_batch='keep',
        batch_size=batch_size)
    test_iter = gluon.data.DataLoader(
        test_set, batch_size=batch_size)
    return num_users, num_items, train_iter, test_iter
```

```{.python .input #movielens-loading-the-data-2  n=7}
#@tab pytorch
#@save
def split_and_load_ml100k(split_mode='seq-aware', feedback='explicit',
                          test_ratio=0.1, batch_size=256):
    data, num_users, num_items = read_data_ml100k()
    train_data, test_data = split_data_ml100k(
        data, num_users, num_items, split_mode, test_ratio)
    train_u, train_i, train_r, _ = load_data_ml100k(
        train_data, num_users, num_items, feedback)
    test_u, test_i, test_r, _ = load_data_ml100k(
        test_data, num_users, num_items, feedback)
    train_set = torch.utils.data.TensorDataset(
        torch.tensor(train_u), torch.tensor(train_i),
        torch.tensor(train_r).float())
    test_set = torch.utils.data.TensorDataset(
        torch.tensor(test_u), torch.tensor(test_i),
        torch.tensor(test_r).float())
    train_iter = torch.utils.data.DataLoader(
        train_set, shuffle=True, drop_last=False,
        batch_size=batch_size)
    test_iter = torch.utils.data.DataLoader(
        test_set, batch_size=batch_size)
    return num_users, num_items, train_iter, test_iter
```

## 小结

* MovieLens 数据集被广泛用于推荐系统研究，公开可用且免费使用。
* 我们定义了下载并预处理 MovieLens 100k 数据集的函数，供后续各节使用。


## 练习

1. `load_data_ml100k` 把显式评分存储在一个稠密数组中，每个条目—用户对占一个元素。分别计算 MovieLens 100K，以及一个约 16 万用户、6 万条目、2500 万评分（大致是 MovieLens 25M 的规模）的数据集在 32 位浮点数下该数组的兆字节大小。再分别与只存储观测到的评分，即 32 位数的 (用户, 条目, 评分) 三元组，所需的空间进行比较。当观测条目的比例是多少时，两种表示所需的内存相同？
1. 计算每个用户和每个条目的评分数。报告各自的最小值、中位数和最大值，以及评给评分次数最多的 10% 条目的评分占全部评分的比例。两个分布中哪个更偏斜？这对一个仅凭评分学习每条目一个参数向量的模型意味着什么？
1. 以默认 `test_ratio=0.1` 用 `random` 模式调用 `split_data_ml100k` 划分数据。统计测试评分中条目在训练划分中没有评分的数量，以及这类条目的个数。在 `seq-aware` 模式下重复该统计，并解释为什么两种协议留出的是不同种类的条目。
1. 对 `random` 划分的每条测试评分，检查同一用户在训练集中是否有一条时间戳更晚的评分。报告满足这一条件的测试评分比例，并验证该比例在 `seq-aware` 模式下为零。在 `random` 模式下，模型能从用户身上学到哪些在测试评分发生时刻做出预测时不可能知道的信息？
1. 在训练任何模型之前，分别在两种划分模式下计算三个预测器的测试 RMSE：训练评分的全局均值 $\mu$；每个条目的训练均值（无训练评分的条目用 $\mu$）；以及加性基线 $\mu + b_u + b_i$，其中 $b_i$ 是该条目训练残差 $r_{ui}-\mu$ 的均值，$b_u$ 是该用户残差 $r_{ui}-\mu-b_i$ 的均值。哪种协议更难？难多少？这些数值就是任何已学习的评分模型必须超越的参考线。

:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/399)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/399)
:end_tab:

<!-- slides -->

::: {.slide title="MovieLens Dataset"}
**MovieLens** — 推荐系统领域最经典的基准数据集。
100k 版本：943 位用户、1682 部电影、100k 条 1–5 分的
显式评分。稀疏：用户×条目矩阵中仅约 6% 被填充。

本节幻灯片加载 MovieLens-100k 并搭建：

- **随机划分** — 用于评分预测（矩阵分解风格）。
- **序列划分** — 用于序列化推荐（见本章后文）。

输出：`(user, item, rating)` 三元组的小批次。后续
幻灯片将在此基础上构建矩阵分解、AutoRec 和
神经协同过滤。
:::

::: {.slide title="MovieLens supplies ratings, identifiers, and time"}
@movielens-getting-the-data-1

. . .

@movielens-getting-the-data-2
:::

::: {.slide title="Most user--item entries are unobserved"}
稀疏度计算与评分分布直方图 —
推荐数据集最富信息量的两项诊断：

@movielens-statistics-of-the-dataset-1
:::

::: {.slide title="Most user--item entries are unobserved (cont.)"}
观测条目的评分分布：

::: {.cols .vc}
::: {.col}
@-movielens-statistics-of-the-dataset-2
:::

::: {.col .fig .big}
@!movielens-statistics-of-the-dataset-2
:::
:::
:::

::: {.slide title="Random and chronological splits estimate different tasks"}
::: {.cols}
::: {.col .narrow}
两种划分支持不同的评估协议：

- *随机* — 均匀随机划分各行。用于评分预测。
- *序列感知* — 留出每个用户*最近*一次交互。
  更接近"预测他接下来会评什么"。
:::

::: {.col}
@movielens-splitting-the-dataset
:::
:::
:::

::: {.slide title="Explicit and implicit tasks require different examples"}
`load_data_ml100k` 把评分行转换为显式分数或隐式交互：

@movielens-loading-the-data-1
:::

::: {.slide title="Explicit and implicit tasks (cont.)"}
`split_and_load_ml100k` 划分数据并把两部分包装进加载器：

@movielens-loading-the-data-2
:::

::: {.slide title="The evaluation protocol is part of the problem"}
- MovieLens-100k：小而理解充分的评分数据集
  — 适合教学，对 SOTA 级声明而言太小。
- 稀疏性（约 94% 缺失）是本章每种方法
  面临的核心挑战。
- 输出格式：`(user, item, rating)` 小批次 +
  框架原生加载器。
:::
