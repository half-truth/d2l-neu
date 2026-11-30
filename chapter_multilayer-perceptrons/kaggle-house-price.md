```{.python .input  n=1}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 在 Kaggle 上预测房价
:label:`sec_kaggle_house`

像 Fashion-MNIST 这样的干净图像基准自带 $[0, 1]$ 中均匀的像素网格与零缺失值。真实世界的表格数据很少如此整洁。在本章的收官一节，我们挑战 Kaggle 的[House Prices: Advanced Regression Techniques](https://www.kaggle.com/c/house-prices-advanced-regression-techniques)竞赛，它由 :citet:`De-Cock.2011` 从 Ames, Iowa（2006–2010 年）的房产交易整理而来：$1{,}460$ 套带标签的训练房屋与 $1{,}459$ 套无标签的测试房屋，每套由 $79$ 个异构的数值与类别属性描述，尺度横跨五个数量级，且 $19$ 列存在缺失。

走完这条端到端的表格流水线，汇集了 :numref:`chap_preliminaries` 到 :numref:`chap_perceptrons` 的工具：不泄漏数据的 `pandas` 预处理、对数目标变换、共享折上的 $K$ 折交叉验证、线性回归基线，以及用权重衰减正则化的 He 初始化 MLP。

```{.python .input #kaggle-house-price-predicting-house-prices-on-kaggle}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #kaggle-house-price-predicting-house-prices-on-kaggle}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #kaggle-house-price-predicting-house-prices-on-kaggle}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #kaggle-house-price-predicting-house-prices-on-kaggle}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #kaggle-house-price-predicting-house-prices-on-kaggle-1}
import pandas as pd
```


## 数据集与 log-RMSE 指标

用 `d2l.download` 下载并缓存训练与测试 CSV 文件，加载进 `pandas` 的 DataFrame（:numref:`sec_pandas`）：

```{.python .input #kaggle-house-price-accessing-and-reading-the-dataset-1  n=30}
def read_house_prices(root='../data'):
    """Download and read the training and test tables of the competition."""
    train = pd.read_csv(d2l.download(
        d2l.DATA_URL + 'kaggle_house_pred_train.csv', root,
        sha1_hash='585e9cc93e70b39160e7921475f9bcd7d31219ce'))
    test = pd.read_csv(d2l.download(
        d2l.DATA_URL + 'kaggle_house_pred_test.csv', root,
        sha1_hash='fa19780a7b011d9b009e8bff8e99922a8ee2eb90'))
    return train, test
```

调用 `read_house_prices()` 把两张表加载进 `raw_train` 与 `raw_test`，其形状确认了 $81$ 列（含 `SalePrice`）的 $1{,}460$ 套训练房屋与 $80$ 列的 $1{,}459$ 套测试房屋：

```{.python .input #kaggle-house-price-accessing-and-reading-the-dataset-2  n=31}
raw_train, raw_test = read_house_prices()
print(raw_train.shape, raw_test.shape)
```

检视 `raw_train` 前四行在首尾几列上的内容：整数编码（`Id`、`MSSubClass`）、字符串类别（`MSZoning`、`SaleType`、`SaleCondition`）、连续测量（`LotFrontage`）与美元计的目标 `SalePrice` 混在一起，颇具代表性。

在 $79$ 个预测属性中（去掉无信息量的行索引 `Id` 之后），$36$ 个以数字存储、$43$ 个以字符串存储；缺失值常常编码着特征的缺失（如没有游泳池的房屋 `PoolQC = NaN`）。

房价从 $\$34{,}900$ 到 $\$755{,}000$ 不等，$\$50{,}000$ 的误差对起步房是灾难、对豪宅却算温和。因此 Kaggle 用*对数*均方根误差以*相对*准确度计分：

$$\textrm{log-RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^n\left(\log y_i - \log \hat{y}_i\right)^2}.$$

对小的 $\delta = |\log \hat{y} - \log y|$，$\hat{y}/y = e^{\pm \delta} \approx 1 \pm \delta$，故 $0.135$ 的 log-RMSE 对应约 $13.5\%$ 的典型百分比误差。用平方误差损失训练模型预测 $\log y$，就直接优化了竞赛指标的平方。

## 无泄漏的预处理

把原始 DataFrame 变成 float32 特征矩阵需要四步细致的操作，实现为下方的 `preprocess(train, *others)`：

1. **把数字型的类别编码改回字符串：** `MSSubClass` 用数字（$20, 60, 90, \ldots$）命名住宅样式（一层、二层、双拼）；转成 `str` 防止模型把编码 $90$ 当作编码 $20$ 的线性倍数。
2. **只用*训练集*统计量标准化数值特征：** 只在 `train` 上计算均值 $\mu$ 与标准差 $s$，把 $(x - \mu)/s$ 同时应用于训练与验证/测试表，让所有数值特征处在单位尺度上以利于 SGD 与权重衰减，同时防止来自验证/测试行的*数据泄漏*。
3. **用 $0$（训练均值）填补缺失的数值：** 把标准化后的 `NaN` 条目填成 `0`，相当于用训练集均值替代缺失的数值测量（练习 :exref:`ex_kaggle-house-mean-imputation`）。
4. **对类别变量独热编码（`pd.get_dummies(..., dummy_na=True)`）：** 把每个类别列展开成二值指示列（含显式的 `NaN` 指示列），并用 `reindex(..., fill_value=0)` 把验证/测试列对齐到训练列的精确词表：

```{.python .input #kaggle-house-price-data-preprocessing-1  n=10}
print(raw_train.iloc[:4, [0, 1, 2, 3, -3, -2, -1]])
```

Of the $79$ predictive attributes (after dropping the non-informative row index `Id`), $36$ are stored as numbers and $43$ as strings, with missing values often encoding the absence of a feature (such as `PoolQC = NaN` for homes without a swimming pool).

Because home prices range from $\$34{,}900$ to $\$755{,}000$, a $\$50{,}000$ error is catastrophic on a starter home yet modest on a mansion. Kaggle therefore scores predictions by *relative* accuracy via the root-mean-squared error of the *logarithms* of the prices:

$$\textrm{log-RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^n\left(\log y_i - \log \hat{y}_i\right)^2}.$$

For small $\delta = |\log \hat{y} - \log y|$, $\hat{y}/y = e^{\pm \delta} \approx 1 \pm \delta$, so a log-RMSE of $0.135$ corresponds to roughly a $13.5\%$ typical percentage error. By training our models to predict $\log y$ under squared error loss, we optimize the square of the competition metric directly.

## Leakage-Free Preprocessing

Turning the raw DataFrames into float32 feature matrices requires four careful steps, implemented in `preprocess(train, *others)` below:

1. **Recast numeric category codes to strings:** `MSSubClass` uses numbers ($20, 60, 90, \ldots$) to name dwelling styles (1-story, 2-story, duplex); converting it to `str` prevents the model from treating code $90$ as a linear multiple of code $20$.
2. **Standardize numerical features using *training-set* statistics only:** Computing means $\mu$ and standard deviations $s$ exclusively on `train` and applying $(x - \mu)/s$ to both training and validation/test tables puts all numerical features on a unit scale for SGD and weight decay while preventing *data leakage* from validation or test rows.
3. **Impute missing numerical values with $0$ (the training mean):** Filling standardized `NaN` entries with `0` replaces missing numerical measurements by their training-set mean (Exercise :exref:`ex_kaggle-house-mean-imputation`).
4. **One-hot encode categoricals (`pd.get_dummies(..., dummy_na=True)`):** Expands each categorical column into binary indicators (including an explicit indicator for `NaN`) and aligns validation/test columns to the exact training column vocabulary via `reindex(..., fill_value=0)`:

```{.python .input #kaggle-house-price-data-preprocessing-2  n=32}
def preprocess(train, *others):
    """Fit the feature preprocessing on train; apply it to all tables."""
    frames = [df.drop(columns=['Id', 'SalePrice'], errors='ignore')
                .astype({'MSSubClass': str})  # A code, not a quantity
              for df in (train, *others)]
    numeric = frames[0].select_dtypes(include='number').columns
    mean, std = frames[0][numeric].mean(), frames[0][numeric].std()
    for df in frames:
        df[numeric] = ((df[numeric] - mean) / std).fillna(0)
    frames = [pd.get_dummies(df, dummy_na=True) for df in frames]
    return [df.reindex(columns=frames[0].columns, fill_value=0)
              .to_numpy(dtype=np.float32) for df in frames]
```

在完整的竞赛表上运行 `preprocess(raw_train, raw_test)`，把 $79$ 个原始属性展开成对齐的 `float32` 设计矩阵 `X_train` 与 `X_test`，每套房屋 $345$ 个特征：

```{.python .input #kaggle-house-price-data-preprocessing-3  n=33}
X_train, X_test = preprocess(raw_train, raw_test)
X_train.shape, X_test.shape
```

最后，`KaggleHouse(d2l.DataModule)` 把 `preprocess` 与对数目标的中心化配对：从 $\log(\textrm{SalePrice})$ 中减去训练切分的平均对数价格 `self.offset`（约 $12.02$），让网络从第 1 步就站在正确的基线上（练习 :exref:`ex_kaggle-house-scaling`）：

```{.python .input #kaggle-house-price-error-measure  n=60}
class KaggleHouse(d2l.DataModule):
    """Features and centered log prices, fitted on the training rows."""
    def __init__(self, raw_train, raw_val, batch_size=64):
        super().__init__()
        self.save_hyperparameters(ignore=['raw_train', 'raw_val'])
        self.X_train, self.X_val = preprocess(raw_train, raw_val)
        self.num_inputs = self.X_train.shape[1]
        log_price = lambda df: np.log(
            df['SalePrice'].to_numpy(np.float32)).reshape(-1, 1)
        self.offset = log_price(raw_train).mean()  # Mean log price
        self.y_train = log_price(raw_train) - self.offset
        self.y_val = (log_price(raw_val) - self.offset
                      if 'SalePrice' in raw_val else None)

    def get_dataloader(self, train):
        X, y = ((self.X_train, self.y_train) if train
                else (self.X_val, self.y_val))
        if y is None:  # No prices to validate against
            return None
        return self.get_tensorloader((d2l.tensor(X), d2l.tensor(y)), train)
```

## 经 $K$ 折交叉验证的模型选择

### 共享的 5 折切分与线性基线

只有 $1{,}460$ 套带标签房屋时，单个 $20\%$ 验证切分（$292$ 套）的折间 log-RMSE 标准误就有百分之几。我们的 `k_fold_data(raw, k)` 辅助函数把 `raw` 划成 $K$ 个随机折，并为每一轮构建独立的 `KaggleHouse` 数据模块，使验证折绝不泄漏进训练特征统计量：

```{.python .input #kaggle-house-price-k-fold-cross-validation-1}
def k_fold_data(raw, k):
    """Split the table raw into k random folds; one data module per round."""
    folds = np.array_split(np.random.default_rng().permutation(len(raw)), k)
    return [KaggleHouse(raw.drop(index=raw.index[f]), raw.iloc[f])
            for f in folds]
```

给定预建的 `folds` 列表与模型工厂 `make_model`，`k_fold` 在每个折上训练一个新模型 `max_epochs` 个 epoch，先对最后五个 epoch 的平方损失取平均再开方以抑制单轮抖动，并打印所有折上训练与验证 log-RMSE 的均值：

```{.python .input #kaggle-house-price-k-fold-cross-validation-2}
def k_fold(folds, make_model, max_epochs=100):
    """Train a fresh model in each round; return the RMSEs of every fold."""
    rmse = []
    for fold in folds:
        trainer = d2l.Trainer(max_epochs=max_epochs)
        trainer.board.display = False
        trainer.fit(make_model(fold.num_inputs), fold)
        rmse.append([np.mean(trainer.history[f'{split}_loss'][-5:]) ** 0.5
                     for split in ('train', 'val')])  # Last five epochs
    train, val = np.array(rmse).T
    print(f'training RMSE {train.mean():.3f}, validation RMSE '
          f'{val.mean():.3f} (folds {val.min():.3f} to {val.max():.3f})')
    return train, val
```

现在一次性生成共享的 5 折划分 `folds`，让下文每个候选模型都在完全相同的五个训练与验证切分上评估：

```{.python .input #kaggle-house-price-k-fold-cross-validation-3}
folds = k_fold_data(raw_train, 5)
```

首先为 `d2l.LinearRegression` 基线定义 `make_linear`（$100$ 个 epoch、批量 $64$、学习率 $\eta = 0.02$）：

```{.python .input #kaggle-house-price-model-selection-linear}
%%tab mxnet, pytorch, tensorflow
make_linear = lambda num_inputs: d2l.LinearRegression(lr=0.02)
```

```{.python .input #kaggle-house-price-model-selection-linear}
%%tab jax
make_linear = lambda num_inputs: d2l.LinearRegression(num_inputs, lr=0.02)
```

运行 `k_fold(folds, make_linear)`，在全部五个折上训练未正则化的线性基线，并把训练与验证 log-RMSE 向量记录在 `linear` 中：

```{.python .input #kaggle-house-price-a-linear-baseline-1}
linear = k_fold(folds, make_linear)
```

线性基线取得 5 折验证 log-RMSE 约 $0.15$（典型价格误差约 $15\%$），训练 log-RMSE 约 $0.11$。

### 带权重衰减的 MLP

现在构建 `HouseMLP`：一个 $64$ 个 ReLU 单元的单隐藏层 MLP（约 $22{,}000$ 个参数，相当于每折中每套训练房屋约 $19$ 个参数），He 初始化的权重，以及只施加在权重矩阵上（不含偏置）的 $\ell_2$ 权重衰减 `wd`：

```{.python .input #kaggle-house-price-mlp-model}
%%tab mxnet
class HouseMLP(d2l.Module):
    """An MLP with one hidden layer, squared loss, and weight decay."""
    loss = d2l.LinearRegression.loss

    def __init__(self, num_hiddens, wd, lr):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.Sequential()
        self.net.add(nn.Dense(num_hiddens, activation='relu'), nn.Dense(1))
        self.net.initialize(init.Xavier(rnd_type='gaussian', factor_type='in',
                                        magnitude=2))

    def configure_optimizers(self):
        for p in self.collect_params('.*bias').values():
            p.wd_mult = 0
        return gluon.Trainer(self.collect_params(), 'sgd',
                             {'learning_rate': self.lr, 'wd': self.wd})

make_mlp = lambda num_inputs, wd: HouseMLP(num_hiddens=64, wd=wd, lr=0.02)
```

```{.python .input #kaggle-house-price-mlp-model}
%%tab pytorch
class HouseMLP(d2l.Module):
    """An MLP with one hidden layer, squared loss, and weight decay."""
    loss = d2l.LinearRegression.loss

    def __init__(self, num_hiddens, wd, lr):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.Sequential(nn.LazyLinear(num_hiddens), nn.ReLU(),
                                 nn.LazyLinear(1))

    def weight_init(self, module):
        if isinstance(module, nn.Linear):
            nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
            nn.init.zeros_(module.bias)

    def configure_optimizers(self):
        weights = [p for p in self.parameters() if p.dim() > 1]
        biases = [p for p in self.parameters() if p.dim() == 1]
        return torch.optim.SGD([{'params': weights, 'weight_decay': self.wd},
                                {'params': biases}], lr=self.lr)

make_mlp = lambda num_inputs, wd: HouseMLP(num_hiddens=64, wd=wd, lr=0.02)
```

```{.python .input #kaggle-house-price-mlp-model}
%%tab tensorflow
class HouseMLP(d2l.Module):
    """An MLP with one hidden layer, squared loss, and weight decay."""
    loss = d2l.LinearRegression.loss

    def __init__(self, num_hiddens, wd, lr):
        super().__init__()
        self.save_hyperparameters()
        # One initializer per layer: an instance repeats its random values
        he = lambda: tf.keras.initializers.VarianceScaling(
            2.0, 'fan_in', 'untruncated_normal')
        self.net = tf.keras.models.Sequential([
            tf.keras.layers.Dense(num_hiddens, activation='relu',
                                  kernel_initializer=he()),
            tf.keras.layers.Dense(1, kernel_initializer=he())])

    def configure_optimizers(self):
        optimizer = tf.keras.optimizers.SGD(self.lr, weight_decay=self.wd)
        optimizer.exclude_from_weight_decay(var_names=['bias'])
        return optimizer

make_mlp = lambda num_inputs, wd: HouseMLP(num_hiddens=64, wd=wd, lr=0.02)
```

```{.python .input #kaggle-house-price-mlp-model}
%%tab jax
def is_matrix(params):
    """Mask that selects the parameters with more than one dimension."""
    return jax.tree.map(lambda p: p.ndim > 1, params)

class HouseMLP(d2l.Module):
    """An MLP with one hidden layer, squared loss, and weight decay."""
    loss = d2l.LinearRegression.loss

    def __init__(self, num_inputs, num_hiddens, wd, lr, rngs=None):
        super().__init__()
        self.save_hyperparameters(ignore=['rngs'])
        rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
        he = nnx.initializers.variance_scaling(2.0, 'fan_in', 'normal')
        self.net = nnx.Sequential(
            nnx.Linear(num_inputs, num_hiddens, kernel_init=he, rngs=rngs),
            nnx.relu,
            nnx.Linear(num_hiddens, 1, kernel_init=he, rngs=rngs))

    def configure_optimizers(self):
        return optax.chain(
            optax.masked(optax.add_decayed_weights(self.wd), is_matrix),
            optax.sgd(self.lr))

make_mlp = lambda num_inputs, wd: HouseMLP(num_inputs, num_hiddens=64,
                                           wd=wd, lr=0.02)
```

现在在共享的 5 折切分 `folds` 上把 `wd` 扫过 `wds = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3]`，把平均训练与验证 RMSE 对照线性基线作图：

```{.python .input #kaggle-house-price-mlp-select}
wds = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3]
mlp = {}
for wd in wds:
    print(f'weight decay {wd}: ', end='')
    mlp[wd] = k_fold(folds, lambda num_inputs: make_mlp(num_inputs, wd))
d2l.plot(wds, [[mlp[wd][0].mean() for wd in wds],
               [mlp[wd][1].mean() for wd in wds], [linear[1].mean()] * 6],
         'weight decay', 'RMSE', xscale='log', fmts=('C0-o', 'C1-o', 'k:'),
         legend=['MLP, training', 'MLP, validation', 'linear, validation'],
         legend_loc='outside', figsize=(4.5, 3))
```

选出 5 折平均验证 RMSE 最低的权重衰减 `best`，再查看逐折的配对差 `mlp[best][1] - linear[1]`——那里折抽样噪声会相互抵消：

```{.python .input #kaggle-house-price-mlp-paired}
best = min(wds, key=lambda wd: mlp[wd][1].mean())
print(f'weight decay {best}: MLP minus linear, per fold',
      np.round(mlp[best][1] - linear[1], 3))
```

交叉验证曲线画出教科书式的 U 形：弱权重衰减（`wd = 0.001`）过拟合训练折（训练 RMSE 约 $0.09$，验证 RMSE 约 $0.15$–$0.18$，比线性回归还差），中等权重衰减（`wd = 0.03` 或 `0.1`）落在最佳点，验证 RMSE 约 $0.13$–$0.14$（在多数折上胜过线性基线），过度的衰减（`wd = 0.3`）则欠拟合。

## 提交预测
:label:`subsec_kaggle_submission`

选定 5 折交叉验证挑出的获胜权重衰减 `best` 后，在全部 $1{,}460$ 套带标签房屋上重新训练 `HouseMLP`（或集成 5 个折模型；见练习 :exref:`ex_kaggle-house-fold-ensemble`），加回训练集的平均对数价格 `data.offset`，取指数还原成美元预测，并保存 `submission.csv`：

```{.python .input #kaggle-house-price-submitting-predictions-on-kaggle}
data = KaggleHouse(raw_train, raw_test)
model = make_mlp(data.num_inputs, wd=best)
trainer = d2l.Trainer(max_epochs=100)
trainer.board.display = False
trainer.fit(model, data)
log_price = d2l.numpy(model(d2l.tensor(data.X_val))).reshape(-1) + data.offset
submission = pd.DataFrame({'Id': raw_test['Id'],
                           'SalePrice': np.exp(log_price)})
submission.to_csv('submission.csv', index=False)
submission.head()
```

## 小结

真实世界的表格回归取决于有纪律的、无泄漏的预处理：丢弃任意的行标识符、把数字型类别编码改回字符串、在零填补缺失条目之前用训练切分的均值与标准差标准化数值列、带显式缺失指示列的独热编码，以及围绕训练均值中心化的对数目标。让所有候选模型在同一 $K = 5$ 交叉验证折上评估——每个模型在自己的四个训练折上重新拟合预处理器——在正面对比时抵消折抽样噪声。在 Ames Housing 上，调 $\ell_2$ 权重衰减把 22,000 参数的 ReLU MLP 从过拟合（log-RMSE 约 $0.15$–$0.18$）拉过线性基线（约 $0.15$），到达约 $0.13$–$0.14$；不过在异构的表格特征上，梯度提升决策树仍是强劲的对手（练习 :exref:`ex_kaggle-house-trees`）。

## 练习

1. [code] **均值填补。** `preprocess` 把每个缺失的数值替换为其列的训练集均值。它调用 `pd.get_dummies` 时带 `dummy_na=True`，还为每个类别特征添加缺失值指示列。
    1. 找出本数据集中的一个数值特征，其缺失相对于售价并非随机。
    1. 解释仅用均值填补会给该特征引入什么偏倚、把受影响房屋的预测往哪个方向偏。然后判定 `preprocess` 已经创建的指示列能否让线性模型消除该偏倚。
    1. 把均值填补换成中位数填补，并单独为每个被填补的特征添加二值缺失指示列。比较三种变体的交叉验证误差。

    *改编自 Kaggle Learn，
    [Intermediate Machine Learning](https://www.kaggle.com/learn/intermediate-machine-learning)，练习 2。*

1. [code] **特征与目标的缩放。** 去掉 `preprocess` 中的标准化。因为 `fillna(0)` 只对标准化后的列填列均值，改为显式用训练集列均值填补缺失的数值。
    1. 以本节学习率 $0.02$ 重跑线性模型的交叉验证，并描述训练损失。
    1. 找出（一个数量级以内）未标准化的线性模型不发散训练的最大学习率。比较其 $100$ 个 epoch 后的交叉验证误差与标准化流水线的，并解释两个观察。
    1. 恢复标准化，但在不减去均值的对数价格上训练。比较其 $100$ 个 epoch 后的交叉验证误差与中心化目标的，并解释差异。
    1. 用本节流水线，逐 epoch 记录线性模型的验证 RMSE 及其在验证折上残差的均值。在 RMSE 跳变的那些 epoch，是什么动了？每套房屋恰有 44 个等于 1 的独热特征（算上偏置则 45 个输入为 1）。解释为什么 SGD 的一步改变平均预测的幅度超过它改变任何单个权重的幅度，并检验把学习率减半是否能消除跳变。
   :exlabel:`ex_kaggle-house-scaling`
1. [code] **梯度提升树。** 在这样的表格数据上，决策树集成往往比神经网络预测得更好 :cite:`Grinsztajn.Oyallon.Varoquaux.2022,Shwartz-Ziv.Armon.2022`。对 `folds` 中每折的训练行上中心化的对数价格拟合梯度提升树模型（例如 scikit-learn 的 `GradientBoostingRegressor`，装了的话也可用 XGBoost 或 LightGBM），并在每折上计算其验证 RMSE。把平均值与本节模型的比较。数据的哪些性质偏向树模型？
   :exlabel:`ex_kaggle-house-trees`
1. [code] **目标泄漏。** 只有在待预测事件发生之后（或因其而发生）才被记录的特征，会虚高验证分数而对部署的模型毫无帮助。
    1. 找出本数据集中至少一个说得通地只能在销售之后才填写原始特征，并解释为什么交叉验证抓不到这个问题。
    1. 经验地验证该机制：添加一个等于对数售价加小幅高斯噪声的合成特征，重跑交叉验证，并报告验证 RMSE 的变化。

    *改编自 Kaggle Learn，
    [Intermediate Machine Learning](https://www.kaggle.com/learn/intermediate-machine-learning)，练习 7。*
1. [code] **折集成 vs. 重新训练。** :numref:`subsec_kaggle_submission` 在全部房屋上重新训练选定的 MLP。另一种做法：让交叉验证期间训练的五个模型各自以其所在轮次的预处理预测测试房屋，再平均其对数价格预测。
    1. 实现这个折集成，把它与重新训练模型的预测都提交。比较两个排行榜分数，并与交叉验证 RMSE 比较。
    1. 集成中的每个模型只在五分之四的房屋上训练过。为什么这个集成反而可能比在全部房屋上重新训练的模型预测得更好？
    1. 解释为什么重新训练模型的训练误差不能替代交叉验证估计。
   :exlabel:`ex_kaggle-house-fold-ensemble`
1. [code] **目标编码。** ● *目标编码*（target encoding）把类别列的每个类别替换为该类别中训练行的平均对数售价，使特征占据一列，而不是 `preprocess` 生成的每类别一列。
    1. 对类别数超过十的每个类别列改用目标编码而非独热编码，类别均值取每折的训练行。给那些行中不出现的类别取总体均值，并像数值特征那样标准化编码后的列。把交叉验证误差与独热编码的比较。
    1. 上面的编码计算每个训练行的值时，均值里包含了该行自己的标签。改为折外编码：把每折的训练行分成五份，每份用其余四份计算的类别均值来编码。把交叉验证误差与样本内编码的比较，并解释类别的大小如何影响两种编码的差异。

1. **几何平均。** ● 预测某房屋对数价格 $z_1, \ldots, z_K$ 的 $K$ 个模型集成，可以在取指数前对它们求平均，这相当于价格空间的几何平均。
    1. 比较 $\exp\bigl(\frac{1}{K}\sum_{k=1}^K z_k\bigr)$ 与价格空间的平均 $\frac{1}{K}\sum_{k=1}^K e^{z_k}$。证明哪一个永不超过另一个，并给出两者相等的条件。
    1. 设 $\log y$ 为该房屋的真实对数价格。证明对数空间的平均满足

       $$\Bigl(\log y - \frac{1}{K}\sum_{k=1}^K z_k\Bigr)^2 \leq \frac{1}{K}\sum_{k=1}^K \left(\log y - z_k\right)^2.$$

       判定价格空间平均的对数是否对一切预测 $z_1, \ldots, z_K$ 满足同样的界。

:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/106)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/107)
:end_tab:

:begin_tab:`tensorflow`
[Discussions](https://d2l.discourse.group/t/237)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/17988)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §4.7]{.kicker}

在 Kaggle 上预测房价：端到端表格机器学习<br>**log-RMSE 指标 · 无泄漏预处理 · 共享 5 折交叉验证 · 权重衰减 MLP · 提交**
:::
:::

::: {.slide title="从干净的图像网格到杂乱的表格数据"}
[收官挑战]{.kicker}

::: {.cols .vc}
::: {.col}
- **稀缺、异构的数据：** 只有 $1{,}460$ 套带标签的 Ames 房屋（另有 $1{,}459$ 套测试房屋），$79$ 个混合列（`MSSubClass` 改型后 $35$ 个数值列横跨 $10^0$–$10^5$、$44$ 个类别列，$19$ 列有 `NaN`）。
- **相对的评估指标：** 售价横跨 $\$34.9\textrm{k}$–$\$755\textrm{k}$（$22\times$ 区间），按 **log-RMSE** 计分。
- **过拟合风险（约 19 参数/房屋）：** 345 个独热展开特征下，无泄漏预处理、5 折交叉验证与 $\ell_2$ 权重衰减缺一不可。
:::

::: {.col .fig .big}
@fig:ch04-mlp-images-vs-tabular
:::
:::
:::

::: {.slide title="检视原始的 Ames Housing 表"}
[原始数据解剖]{.kicker}

用 `read_house_prices()` 加载 CSV 表：$1{,}460 \times 81$ 的训练行（`Id`、$79$ 个特征、`SalePrice`）与 $1{,}459 \times 80$ 的测试行：

@!kaggle-house-price-data-preprocessing-1

- **数值 vs. 伪装的类别编码：** `LotFrontage` 是以英尺计的物理长度（含 $259$ 行 `NaN`），而 `MSSubClass` 用整数（$20, 60, 90, \ldots$）编码住宅样式（一层、二层、双拼），必须转成 `str`。
- **有信息量的缺失：** 在许多类别属性（如 `PoolQC` 或 `Alley`）中，`NaN` 并非记录错误，它编码的是泳池或小巷在物理上的不存在。
- **行标识符陷阱：** 列 `Id`（$1, 2, \ldots, 1460$）不携带任何预测信号，必须在训练前丢弃，防止模型记住行序号。
:::

::: {.slide title="Kaggle 为何用 log-RMSE 而非美元 RMSE 计分"}
[竞赛指标]{.kicker}

::: {.cols .vc}
::: {.col}
$$\textrm{log-RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^n \bigl(\log y_i - \log \hat{y}_i\bigr)^2}$$

- **百分比误差的解读：** 由于 $\log(\hat{y}/y) \approx (\hat{y} - y)/y$，log-RMSE $0.135$ 意味着在所有价格档位上预测典型地落在真实价格的 $e^{\pm 0.135} \approx \pm 14\%$ 之内。
- **与损失直接对齐：** 在均方误差下预测 $z_i = \log y_i$，优化的恰是竞赛指标的平方。
:::

::: {.col .fig}
@fig:ch04-mlp-log-rmse-metric
:::
:::
:::

::: {.slide title="第 1 与 2 步：标准化与均值填补"}
[无泄漏预处理]{.kicker}

::: {.cols .vc}
::: {.col}
$$x_{ij} \leftarrow \frac{x_{ij} - \hat{\mu}_j}{\hat{s}_j}, \qquad \hat{\mu}_j, \hat{s}_j \textrm{ 仅由训练集计算}$$

- **单位方差缩放：** 把每个数值特征标准化到零均值、单位方差，让全部权重 $w_j$ 在 $\frac{\lambda}{2}\|\mathbf{W}\|_{\textrm{F}}^2$ 下站在同一起跑线上。
- **零填补即均值填补：** 用 $\hat{\mu}_j, \hat{s}_j$ 标准化之后，替换缺失条目（`fillna(0)`）恰好以训练集均值填补，且不泄漏。
:::

::: {.col .fig}
@fig:ch04-mlp-leakage-free-std
:::
:::
:::

::: {.slide title="第 3 与 4 步：带缺失列的独热编码"}
[无泄漏预处理]{.kicker}

::: {.cols .vc}
::: {.col}
- **保留有信息量的 `NaN`：** `pd.get_dummies(df, dummy_na=True)` 为每个观测到的类别创建二值指示列，外加一列显式的 `_nan`（如无泳池的房屋 `PoolQC_nan = 1`）。
- **词表对齐（`reindex`）：** 测试集中 `train` 从未见过的类别被丢弃，`train` 中测试集缺失的类别填 $0$（`reindex(columns=train_cols, fill_value=0)`）。
:::

::: {.col .fig .big}
@fig:ch04-mlp-onehot-nan
:::
:::
:::

::: {.slide title="完整的无泄漏预处理流水线"}
[预处理代码]{.kicker}

四个步骤都只拟合在 `train` 上、并以相同方式变换 `*others`（`val` 或 `test`），把 $79$ 个原始属性展开成 $345$ 个 `float32` 特征：

@kaggle-house-price-data-preprocessing-2

@!kaggle-house-price-data-preprocessing-3
:::

::: {.slide title="KaggleHouse 中的目标中心化"}
[目标归一化]{.kicker}

::: {.cols .vc}
::: {.col}
- **为什么中心化 $\log y \approx 12.02$？** 初始化的网络输出在 $0$ 附近。若目标在 $12.02$ 附近，初始 MSE 为 $12^2 = 144$，头几个 epoch 都浪费在挪动输出偏置上。
- **零均值目标（$y_i - \bar{y}_{\textrm{train}}$）：** 减去 `self.offset` 使第 0 步的 RMSE 从约 $0.40$ 起步；预测时先加回 `self.offset` 再 `np.exp(pred + data.offset)`。
:::

::: {.col .fig .big}
@fig:ch04-mlp-target-centering
:::
:::
:::

::: {.slide title="无泄漏的共享 5 折交叉验证"}
[模型选择协议]{.kicker}

只有 $1{,}460$ 套带标签房屋时，单个 $20\%$ 验证切分（$292$ 套）的折间 log-RMSE 标准误就有百分之几，比候选模型之间的差距还大。

::: {.cols .vc}
::: {.col}
- **5 折划分（`k_fold_data`）：** 把 `raw_train` 一次性打乱并切成 $K = 5$ 折、每折 $292$ 套。
- **折内局部预处理：** 每折实例化自己的 `KaggleHouse(train_4_folds, val_1_fold)`，只在它的 $1{,}168$ 套训练房屋上重新拟合 $\hat{\mu}, \hat{s}$、哑变量列与 `offset`。
- **共享折做配对比较：** 让每个候选模型都在*完全相同的 5 折*上评估，取逐折差时抵消折抽样噪声。
:::

::: {.col .fig .big}
![](../img/mdl-mlp-kfold.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="给线性回归基线做基准测试"}
[基线模型]{.kicker}

调 MLP 之前，先在 $5$ 个折上给 `d2l.LinearRegression` 做基准（$100$ 个 epoch、批量 $64$、学习率 $\eta = 0.02$，对最后 $5$ 个 epoch 取平均以抹平单轮 SGD 噪声）：

@!kaggle-house-price-a-linear-baseline-1

- **基线表现：** 训练 log-RMSE 约 $0.11$、**验证 log-RMSE 约 $0.15$**（典型价格误差约 $15\%$），单折从约 $0.12$ 到约 $0.19$（源于某一折里的少数豪宅离群值）。
:::

::: {.slide title="构建 HouseMLP：64 个 ReLU 单元带权重衰减"}
[正则化的 MLP 架构]{.kicker}

`HouseMLP`（$345 \to 64 \to 1$，约 $22{,}200$ 个参数）：He 初始化，权重衰减只作用于权重：

@kaggle-house-price-mlp-model
:::

::: {.slide title="交叉验证权重衰减：U 形曲线登场"}
[超参数扫描]{.kicker}

::: {.cols .vc}
::: {.col}
- 在 $5$ 个共享折上把 `wd` 扫过 $\{0.001, \ldots, 0.3\}$，走出教科书式的 U 形曲线：
- **正则不足（`wd = 0.001`）：** 过拟合 $1{,}168$ 套训练房屋（训练 RMSE 约 $0.09$），验证 RMSE 推到约 $0.15$–$0.18$，不比线性回归好。
- **最佳区间（`wd = 0.03` 或 `0.1`）：** 约束权重范数，验证 RMSE 降到**约 $0.13$–$0.15$**，胜过线性基线。
- **正则过度（`wd = 0.3`）：** 权重被压缩得太狠，训练与验证都欠拟合（约 $0.17$）。
:::

::: {.col .fig}
@!kaggle-house-price-mlp-select[out=2]
:::
:::
:::

::: {.slide title="交叉验证权重衰减（续）"}
[打印出的扫描结果]{.kicker}

每个权重衰减：$5$ 折的平均训练与验证 RMSE，以及逐折验证 RMSE 的范围：

@!kaggle-house-price-mlp-select[out=1]
:::

::: {.slide title="与线性基线的逐折配对比较"}
[统计验证]{.kicker}

因为两个模型都在完全相同的 $5$ 折上评估，可以检视每折上的配对差 $\textrm{RMSE}_{\textrm{MLP}} - \textrm{RMSE}_{\textrm{linear}}$：

@!kaggle-house-price-mlp-paired

- **配对带来的方差缩减：** 即便逐折的验证 RMSE 跨切分波动 $\pm 0.04$（取决于哪一折留出了不寻常的豪宅交易），配对差在几乎每个折上都偏向正则化的 MLP，把平均验证 RMSE 降低约 $0.006$–$0.014$。
- **表格数据的现实检验：** 正则化的 64 单元 MLP 平均只比线性回归好约 $0.01$ log-RMSE；在异构表格数据上，梯度提升决策树（XGBoost / LightGBM）仍是劲敌（见练习）。
:::

::: {.slide title="在全部 1,460 套房屋上重训并写出 submission.csv"}
[最终提交流水线]{.kicker}

5 折交叉验证选出最佳权重衰减 `best` 后，拟合新的 `KaggleHouse(raw_train, raw_test)` 预处理器，并在**全部 $1{,}460$ 套带标签房屋**上重训 `HouseMLP` 共 $100$ 个 epoch：

@!kaggle-house-price-submitting-predictions-on-kaggle

- **去中心化并取指数：** 把 `data.offset` 加回预测的中心化对数价格，再 `np.exp(...)`，把对数预测还原成 `submission.csv` 的美元数值。
:::

::: {.slide title="概念自查：泄漏、log-RMSE 与选择偏倚"}
[检查]{.kicker}

检验你对端到端表格建模的掌握：

1. **log-RMSE 的相对性：** 房屋 A 售价 $\$100{,}000$、预测 $\$125{,}000$；房屋 B 售价 $\$400{,}000$、预测 $\$500{,}000$。比较两者的美元平方误差与对数价格平方误差。
2. **隐蔽的数据泄漏 bug：** 假设有人在切成 5 个交叉验证折*之前*就对全部 $1{,}460$ 行跑了一次 `preprocess(raw_train)`。哪两种统计量从验证折泄漏进了训练？
3. **模型选择中的赢家诅咒：** 当我们在 5 折上从 $M$ 个超参数候选中挑验证 RMSE 最低者时，这个获胜分数是测试集 RMSE 的无偏估计吗？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **对数误差相等：** 美元平方误差相差 $16\times$（$\$25\textrm{k}^2$ 对 $\$100\textrm{k}^2$），但两者的比值都是 $\hat{y}/y = 1.25$，对数平方误差完全相同：$(\log 1.25)^2 \approx 0.223^2 \approx 0.050$。
2. **泄漏的统计量：** 验证折的特征均值/标准差（用于缩放与均值填补的 $\hat{\mu}_j, \hat{s}_j$）与类别词表泄漏进每个训练折。
3. **向下的选择偏倚：** 不是——$\mathbb{E}[\min_{m=1\dots M} \hat{R}_m] \le \min_m \mathbb{E}[\hat{R}_m]$。$5$ 折上 $M = 6$ 个候选的乐观偏倚很小，但数百次超参数尝试之后就需要单独留出的测试切分。
:::
:::

::: {.slide title="小结：Kaggle 上的端到端表格流水线"}
[要点]{.kicker}

| 流水线阶段 | 实现选择 | 数学 / 统计依据 | 预防的陷阱 |
|:--|:--|:--|:--|
| **指标与目标** | 在 MSE 下预测 $z_i = \log y_i - \bar{z}_{\textrm{train}}$ | $\sqrt{\textrm{MSE}(\log y, \log \hat{y})} = \textrm{log-RMSE}$（约百分比误差） | 美元 MSE 过度加权豪宅；未中心化的 $\log y \approx 12$ 拖慢第 1 个 epoch |
| **类型卫生** | 丢弃 `Id`；`MSSubClass` 转 `str` | 行 ID 是任意的；数字编码是名义类别 | 防止记住行序或把双拼编码当成 $90 = 4.5 \times 20$ |
| **数值缩放** | $x_{ij} \leftarrow (x_{ij} - \hat{\mu}_{\textrm{train}}) / \hat{s}_{\textrm{train}}$，再 `fillna(0)` | 均衡特征尺度以利于 SGD 与 $\ell_2$ 惩罚；$0 =$ 训练均值 | 在整张表上算 $\hat{\mu}, \hat{s}$ 会泄漏验证/测试分布 |
| **类别变量** | `get_dummies(dummy_na=True)` + `reindex` | 每类别一个二值指示列 + 显式 `_nan` 列（共 $345$ 列） | 保留有信息量的缺失（如 `PoolQC = NaN` 意味着无泳池） |
| **模型选择** | 共享折上的 5 折 CV（`k_fold`） | $5$ 个验证切分（各 $292$ 套）取平均；配对差 | 单个 $292$ 套的切分波动百分之几；未正则的 MLP 过拟合（$0.16$） |
| **提交** | 以 `wd = best` 在全部 $1{,}460$ 套上重训 | $\hat{y} = \exp(\hat{z} + \bar{z}_{\textrm{train}})$ 还原美元尺度 | 重训模型的训练误差不是有效的泛化估计 |
:::

