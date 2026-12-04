# 特征丰富的推荐系统

在点击率（CTR）预测中，一个样本就是一次曝光：即在某个特定上下文中向用户展示了一个物品。其输入 $\mathbf{x}$ 包含用户、物品和上下文特征，标签 $y\in\{0,1\}$ 记录这次曝光是否产生了点击。模型输出一个 logit 值 $s(\mathbf{x})$ 或概率 $\hat p(\mathbf{x})=\sigma(s(\mathbf{x}))$，通常使用二元对数损失进行训练。与只使用交互信息的协同过滤不同，这种表述可以使用物品属性、设备类型、时间以及其他特征，当用户—物品历史稀疏时，这些特征仍可能为预测提供支持 :cite:`McMahan.Holt.Sculley.ea.2013`。


对于一组曝光，经验点击率定义为

$$ \textrm{CTR} = \frac{\#\textrm{Clicks}} {\#\textrm{Impressions}} \times 100 \% .$$

这个聚合比率本身并不是模型质量的度量：它还会随人群、候选选择策略和展示位置而变化。预测任务是为每次曝光估计一个条件概率。因此，评估应当使用适当的评分规则，例如留出集上的对数损失，并且任何训练/测试划分都应尊重模型预期面对的时间或策略变化。

```{.python .input #ctr-feature-rich-recommender-systems}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #ctr-feature-rich-recommender-systems}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #ctr-feature-rich-recommender-systems-1}
#@tab mxnet, pytorch
import os
from collections import defaultdict
```

## 在线广告数据集

匿名广告数据集包含一个二元点击标签，后跟 34 个类别型字段。这些未公开命名的字段可能编码了广告、站点、应用、设备、时间段或用户群体等量；由于其语义是隐藏的，实验可以检验特征交互模型，但无法支持对各个系数的实质性解释。每个类别型取值被映射为其字段内的一个整数索引，并为罕见或未见过的取值保留一个额外的索引。

下面的代码从我们的服务器下载数据集并保存到本地 data 文件夹。

```{.python .input #ctr-an-online-advertising-dataset  n=15}
#@tab mxnet
#@save
d2l.DATA_HUB['ctr'] = (d2l.DATA_URL + 'ctr.zip',
                       'e18327c48c8e8e5c23da714dd614e390d369843f')

data_dir = d2l.download_extract('ctr')
```

```{.python .input #ctr-an-online-advertising-dataset  n=15}
#@tab pytorch
#@save
d2l.DATA_HUB['ctr'] = (d2l.DATA_URL + 'ctr.zip',
                       'e18327c48c8e8e5c23da714dd614e390d369843f')

data_dir = d2l.download_extract('ctr')
```

其中有一个训练集和一个测试集，分别包含 15000 和 3000 个样本（行）。

## 数据集包装器

为了方便数据加载，我们实现一个 `CTRDataset`，它从 CSV 文件加载广告数据集，并且可以被标准的数据加载器使用。

```{.python .input #ctr-dataset-wrapper-1  n=13}
#@tab mxnet
#@save
class CTRDataset(gluon.data.Dataset):
    def __init__(self, data_path, feat_mapper=None, defaults=None,
                 min_threshold=4, num_feat=34):
        self.NUM_FEATS, self.count, self.data = num_feat, 0, {}
        feat_cnts = defaultdict(lambda: defaultdict(int))
        self.feat_mapper, self.defaults = feat_mapper, defaults
        self.field_dims = mnp.zeros(self.NUM_FEATS, dtype=mnp.int64)
        with open(data_path) as f:
            for line in f:
                instance = {}
                values = line.rstrip('\n').split('\t')
                if len(values) != self.NUM_FEATS + 1:
                    continue
                instance['y'] = [float(values[0])]
                for i in range(1, self.NUM_FEATS + 1):
                    feat_cnts[i][values[i]] += 1
                    instance.setdefault('x', []).append(values[i])
                self.data[self.count] = instance
                self.count = self.count + 1
        if self.feat_mapper is None and self.defaults is None:
            feat_mapper = {i: {feat for feat, c in cnt.items() if c >=
                               min_threshold} for i, cnt in feat_cnts.items()}
            self.feat_mapper = {i: {feat_v: idx for idx, feat_v in enumerate(sorted(feat_values))}
                                for i, feat_values in feat_mapper.items()}
            self.defaults = {i: len(feat_values) for i, feat_values in feat_mapper.items()}
        for i, fm in self.feat_mapper.items():
            self.field_dims[i - 1] = len(fm) + 1
        self.offsets = mnp.array((0, *mnp.cumsum(self.field_dims).asnumpy()
                                 [:-1]))
        
    def __len__(self):
        return self.count
    
    def __getitem__(self, idx):
        feat = mnp.array([self.feat_mapper[i + 1].get(v, self.defaults[i + 1])
                         for i, v in enumerate(self.data[idx]['x'])])
        # Wrap label in mnp.array so DataLoader batching yields an ndarray
        # (not a list-of-lists), matching the pytorch tab's torch.tensor(...).
        return feat + self.offsets, mnp.array(self.data[idx]['y'])
```

```{.python .input #ctr-dataset-wrapper-1  n=13}
#@tab pytorch
#@save
class CTRDataset(torch.utils.data.Dataset):
    def __init__(self, data_path, feat_mapper=None, defaults=None,
                 min_threshold=4, num_feat=34):
        self.NUM_FEATS, self.count, self.data = num_feat, 0, {}
        feat_cnts = defaultdict(lambda: defaultdict(int))
        self.feat_mapper, self.defaults = feat_mapper, defaults
        self.field_dims = torch.zeros(self.NUM_FEATS, dtype=torch.long)
        with open(data_path) as f:
            for line in f:
                instance = {}
                values = line.rstrip('\n').split('\t')
                if len(values) != self.NUM_FEATS + 1:
                    continue
                instance['y'] = [float(values[0])]
                for i in range(1, self.NUM_FEATS + 1):
                    feat_cnts[i][values[i]] += 1
                    instance.setdefault('x', []).append(values[i])
                self.data[self.count] = instance
                self.count = self.count + 1
        if self.feat_mapper is None and self.defaults is None:
            feat_mapper = {i: {feat for feat, c in cnt.items() if c >=
                               min_threshold} for i, cnt in feat_cnts.items()}
            self.feat_mapper = {i: {feat_v: idx for idx, feat_v in enumerate(sorted(feat_values))}
                                for i, feat_values in feat_mapper.items()}
            self.defaults = {i: len(feat_values) for i, feat_values in feat_mapper.items()}
        for i, fm in self.feat_mapper.items():
            self.field_dims[i - 1] = len(fm) + 1
        self.offsets = torch.tensor(
            (0, *torch.cumsum(self.field_dims, dim=0).numpy()[:-1]))

    def __len__(self):
        return self.count

    def __getitem__(self, idx):
        feat = torch.tensor([self.feat_mapper[i + 1].get(v, self.defaults[i + 1])
                             for i, v in enumerate(self.data[idx]['x'])])
        return feat + self.offsets, torch.tensor(self.data[idx]['y'])
```

下面的示例加载训练数据并打印第一条记录。

```{.python .input #ctr-dataset-wrapper-2  n=16}
#@tab mxnet
train_data = CTRDataset(os.path.join(data_dir, 'train.csv'))
train_data[0]
```

```{.python .input #ctr-dataset-wrapper-2  n=16}
#@tab pytorch
train_data = CTRDataset(os.path.join(data_dir, 'train.csv'))
train_data[0]
```

编码后的样本在每个类别型字段上包含一个整数索引，以及一个二元标签；它并未显式生成相应的高维 one-hot 向量。这个包装器可以适配其他基于字段的数据集，但包含连续变量的数据集需要单独的数值预处理路径，而不是类别词表查找。

## 小结
* CTR 预测是以观测到的曝光及其用户、物品和上下文特征为条件的二元概率预测。
* 按字段的类别索引允许稀疏输入共享紧凑的嵌入表；聚合 CTR 不应与模型评估指标相混淆。

## 练习

1. 计算训练集和测试集的点击率。对于对每次曝光都输出训练集点击率的预测器，报告其在测试集上的准确率和
   对数损失。在这些数据上训练的
   CTR 模型必须超越的正是这些数值。
1. 广告日志中的点击率通常只有百分之几。假设这个数据集来自一个点击率为 2% 的
   日志，构造方式是保留所有点击和非点击中的
   比例 $r$。请根据上一题的点击率求出 $r$。证明在欠采样数据上校准的模型
   预测的是 $q=p/(p+r(1-p))$，其中 $p$ 是原始日志下的
   点击概率，并证明恢复 $p$ 等价于在模型的 logit 上加
   $\ln r$。
1. 将 `min_threshold` 分别设为 1、4（默认值）和
   16 来构建词表。对每一种情况，报告嵌入表的行数 `sum(field_dims)`
   以及回退到其字段默认索引的测试特征值所占的比例。阈值对哪些字段影响最大？
1. 除了使用词表，模型还可以把每个（字段，取值）对哈希到
   共享表的 $B$ 行之一。证明把 $n$ 个不同取值对均匀哈希
   期望占用 $B\big(1-(1-1/B)^n\big)$ 行，因此约有
   $n-B(1-e^{-n/B})$ 个取值对落入已被另一个取值对
   占据的行。对
   训练集计算 $n$，并对 $B=2^{14}$ 和 $B=2^{18}$ 求值。哈希对训练之后才首次出现的特征值
   意味着什么？
1. 为 `CTRDataset` 扩展一个处理连续字段的显式路径。你将如何
   拟合归一化或分箱边界，而不从测试集泄漏信息？

:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/405)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/405)
:end_tab:

<!-- slides -->

::: {.slide title="CTR 预测"}
纯（用户，物品）协同过滤在冷启动时会失效 —— 新用户和新物品没有
历史记录。真实的推荐系统会整合**辅助特征**：物品属性、
用户画像、时间、设备、查询上下文等。

本节建立**在线广告 CTR 预测**问题：从稀疏的类别型特征
向量预测点击概率。这是最纯粹形式的特征丰富的推荐。
接下来两节（FM 和 DeepFM）将在这个加载器上训练模型。

@ctr-feature-rich-recommender-systems
:::

::: {.slide title="每次曝光带有二元点击标签"}
制表符分隔；每行包含许多 one-hot 类别型
字段和一个二元点击标签。稀疏性极其严重 ——
想象"每个 10000 个取值中只有 1 个"：

@ctr-an-online-advertising-dataset
:::

::: {.slide title="按字段构建词表，避免稠密 one-hot 向量"}
按字段构建词表，把每一行编码为稀疏的
特征索引向量，产出（特征，标签）对：

@ctr-dataset-wrapper-1
:::

::: {.slide title="按字段构建词表（续）"}
一个训练样本：特征索引向量及其点击标签：

@ctr-dataset-wrapper-2
:::

::: {.slide title="CTR 以观测到的曝光为条件"}
- CTR 预测 = 稀疏类别型特征上的
  二元分类。
- 辅助特征能处理冷启动；纯协同
  过滤做不到。
- 本节的产出：经索引编码的类别型
  小批量数据，供 FM / DeepFM 两节使用。
- 真实世界的系统在此基础上扩展出连续
  特征、多任务头，以及
  数十亿量级条目的嵌入表。
:::
