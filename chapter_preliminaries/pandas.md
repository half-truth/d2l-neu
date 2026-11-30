```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# Data Preprocessing
:label:`sec_pandas`

到目前为止，我们处理的都是合成数据，它们以我们指定的形状和数据类型直接以现成张量的形式到来。然而，要在真实世界中应用深度学习，我们必须提取存储在任意文件格式中的杂乱数据，并把它们预处理成干净的张量。把一张原始记录表变成模型可用的张量，所需的统计判断远比"预处理"这个朴素的词所暗示的要多。

以本节的贯穿示例为例：一张记录十次住宅销售的小表，包含房间数（`NumRooms`）、屋顶材料（`RoofType`）、以平方英尺计的面积（`Area`）和以美元计的售价（`Price`）。表虽小，却体现了阻止原始表格数据直接喂给神经网络的三大障碍：

1. **缺失值：** 十所房屋中有三所缺少房间数，四所缺少屋顶类型。
2. **分类文本字段：** 屋顶类型记录为单词（`Slate` 或 `Tile`），而神经网络只用数字进行计算。
3. **量纲悬殊：** 以平方英尺计的面积在数值上大约是房间数的 $500$ 倍。

每个障碍都需要一个统计决策：丢弃不完整的行会扔掉大半张表；把无序的屋顶类型编码为 `0, 1, 2` 会凭空捏造错误的顺序；不对面积做缩放则会让它支配距离和梯度。[pandas](https://pandas.pydata.org/) 库 :cite:`McKinney.2010` 是 Python 处理表格数据的标准工具；下面我们沿 :numref:`fig_pandas_pipeline` 的预处理流水线，把一个原始 CSV 文件变成 `float32` 的特征张量和目标张量。

![从文件到张量。`read_csv` 把文本文件加载成带缺口和文本列的 DataFrame；插补、编码和缩放让每个条目都成为数字；`to_numpy` 把结果作为张量 `X` 和 `y` 交给框架。](../img/pandas-pipeline.svg)
:label:`fig_pandas_pipeline`

我们首先按惯例以别名 `pd` 导入 `pandas`，导入 Python 的 `os` 模块用于文件路径处理，再导入我们的深度学习框架（最后一步把清洗后的表转换成张量时会用到）。

:begin_tab:`mxnet`
与上一节一样，MXNet 的数组模块被导入为 `mnp`，从而 `np` 继续表示标准 NumPy。
:end_tab:

```{.python .input #pandas-data-preprocessing}
%%tab mxnet
import os
import pandas as pd
from mxnet import np as mnp, npx
npx.set_np()
```

```{.python .input #pandas-data-preprocessing}
%%tab pytorch
import os
import pandas as pd
import torch
```

```{.python .input #pandas-data-preprocessing}
%%tab tensorflow
import os
import pandas as pd
import tensorflow as tf
```

```{.python .input #pandas-data-preprocessing}
%%tab jax
import os
import pandas as pd
from jax import numpy as jnp
```

## Loading and Inspecting

### CSV Files

*逗号分隔值*（CSV）文件以纯文本存储表格数据：第一行是列标题，其后每行是一条以逗号分隔的记录。我们把十所房屋的数据集写入 `../data/house_tiny.csv`，其中相邻逗号之间的空字段（例如 `,Tile,2100,290000`）表示未记录的值：

```{.python .input #pandas-reading-the-dataset-1}
os.makedirs(os.path.join('..', 'data'), exist_ok=True)
data_file = os.path.join('..', 'data', 'house_tiny.csv')
with open(data_file, 'w') as f:
    f.write('''NumRooms,RoofType,Area,Price
3,Slate,1500,210000
,Tile,2100,290000
2,,850,127500
4,Slate,1940,258000
,,1200,168000
3,Tile,1650,225000
5,Slate,2600,375000
2,,900,142000
,Tile,1750,240000
4,,2050,295000''')
```

调用 `pd.read_csv` 把文件解析成 pandas 的 *DataFrame*：一个带行索引（左边距上的 $0$ 到 $9$）的二维表，各列有名字、有类型：

```{.python .input #pandas-reading-the-dataset-2}
data = pd.read_csv(data_file)
data
```

注意 `pandas` 自动把每个空字段（以及 `NA` 等标准记号）替换成了 `NaN`（*not a number*，非数值），这是它表示*缺失值*的哨兵值。

### Data Types and Summaries

修改新加载的数据集之前，先用 `data.info()` 检查其行数、列数、非缺失条目和推断出的类型：

```{.python .input #pandas-knowing-your-data-1}
data.info()
```

在 $10$ 行中，`Area` 和 `Price` 是完整的（`int64`），`NumRooms` 有 $7$ 个观测条目（`float64`），`RoofType` 有 $6$ 个（`str`，在旧版 pandas 中为 `object`）。注意 `NumRooms` 计的是整数房间数，却被提升成了 `float64`：在 IEEE 754 下，`NaN` 是一种浮点位模式，因此标准整数数组无法表示缺失条目。

对数值列，`data.describe()` 报告观测条目的计数、均值、样本标准差（`std`）、最小值、四分位数和最大值：

```{.python .input #pandas-knowing-your-data-2}
data.describe()
```

`NumRooms` 的范围是 $2$ 到 $5$（均值 $3.29$），而 `Area` 的范围是 $850$ 到 $2{,}600$ 平方英尺（均值 $1{,}654$），`Price` 从 $\$127{,}500$ 到 $\$375{,}000$。

### Separating Inputs and Targets

在监督学习里，我们从其余的*输入*（*特征*）列（`NumRooms`、`RoofType`、`Area`）预测指定的*目标*（或*标签*）列，这里是 `Price`。预先把特征与目标分开，可以防止后续的特征变换触到目标或泄露目标。用基于 $0$ 的位置切片 `.iloc`，`data.iloc[:, :3]` 选出前三列，`data.iloc[:, 3]` 选出第四列：

```{.python .input #pandas-separating-inputs-and-targets-1}
inputs, targets = data.iloc[:, :3], data.iloc[:, 3]
list(inputs.columns), targets.name
```

位置切片很紧凑，但在生产流水线中，如果 CSV 列被插入或重排，`data.iloc[:, 3]` 会悄悄拿错目标；按名字选择（`targets = data['Price']` 与 `inputs = data.drop(columns='Price')`）可以避免这一风险（见习题 1）。

## Cleaning and Encoding

### Missing Values

传感器掉线、问卷受访者跳过问题、历史记录未被录入时，缺失值会经常出现。把 `.isna()` 与 `.sum()` 串联起来即可统计每列的缺失条目数（`True` 计为 $1$）：

```{.python .input #pandas-handling-missing-values-1}
inputs.isna().sum()
```

有三种标准策略，各有不同的统计权衡（:numref:`fig_pandas_missing`）：

* **删除**丢弃所有含缺失值的行（或列）。实现毫不费力，但当值并非完全随机缺失时，它会牺牲数据并使存活的样本产生偏倚（例如，单间公寓不成比例地省略房间数）。
* **插补**用列均值或中位数等估计值替换每个 `NaN`，保住每一行，代价是代入的近似值会缩小该列表观的离散程度。
* **缺失指示列**在插补的同时附加一个二值（$0/1$）列，记录每个条目*原本是否*缺失，让模型能够利用有信息量的缺失（例如，未报告房间数的多是豪宅），代价是每个被插补的列多出一个特征。

![对缺失房间数的三种处理，作用于 `NumRooms` 的前四行。删除会丢掉该行。插补填入七个观测值的均值 $23/7 \approx 3.29$。缺失指示列填入同样的均值，并增加一列记录缺口的位置。](../img/pandas-missing.svg)
:label:`fig_pandas_missing`

在我们的十所房屋表上，按行删除（`inputs.dropna()`）之后几乎不剩什么数据：

```{.python .input #pandas-handling-missing-values-2}
len(inputs.dropna()), len(inputs)
```

丢弃不完整的行会扔掉十所房屋中的 $6$ 所（数据集的 $60\%$），因此我们改用插补。调用 `inputs.fillna(inputs.mean(numeric_only=True))` 会把每个数值型 `NaN` 替换为该列观测条目的均值（当离群值使均值偏斜时，中位数更可取），同时把文本列 `RoofType` 留给下一步的分类编码：

```{.python .input #pandas-handling-missing-values-3}
inputs = inputs.fillna(inputs.mean(numeric_only=True))
inputs
```

第 $1$、$4$、$8$ 行现在的值是 $23/7 \approx 3.285714$，即七个观测房间数的平均。现实中没有一栋房子有 $3.29$ 个房间；插补的均值只是一个中性的统计占位符。

### Categorical Features

把缺失条目也算作一种独立状态的话，`RoofType` 落在三个无序类别中：`Slate`、`Tile` 或 `NaN`。赋予单个整数编码，如 $\textrm{Slate} = 0$、$\textrm{Tile} = 1$、$\textrm{missing} = 2$，会迫使特征的任何线性组合把 `Tile` 视为介于 `Slate` 与"未记录屋顶"之间的中间态，强行施加一个人造的度量与顺序。

*独热编码*（*哑变量编码*）避开了这个陷阱：它把一个 $k$ 类别的列替换成 $k$ 个二值（$0/1$）指示列，把激活类别的条目设为 $1.0$，其余 $k - 1$ 个条目设为 $0.0$。在 `pandas` 中，`pd.get_dummies` 对所有字符串/分类列做编码而保持数值列不变；`dummy_na=True` 会添加一个显式的缺失指示列 `RoofType_nan`，`dtype=float` 则存储 $0.0/1.0$ 浮点值而非布尔值：

```{.python .input #pandas-encoding-categorical-features-1}
inputs = pd.get_dummies(inputs, dummy_na=True, dtype=float)
inputs
```

在每一行中，`RoofType_Slate`、`RoofType_Tile` 与 `RoofType_nan` 之和为 $1.0$（与截距偏置并列时，其中一列是冗余的；同理，一个无缺失值的二状态列只需一个 $0/1$ 指示列）。独热编码适合类别数不多的情况，而拥有数万个类别的列（如邮政编码、用户 ID 或词汇词）则改用紧凑的可学习*嵌入*（embedding）（:numref:`sec_rnn`）。

## Scaling and Converting

### Standardization

虽然 `inputs` 的每一列现在都是数值型，但 `NumRooms` 与 `Area` 处在不兼容的量纲上：按原始单位，$2$ 个房间之差在数值上小于 $3$ 平方英尺。未缩放的面积会支配欧氏距离和权重惩罚；而且正如 :numref:`sec_linear_scratch` 与 :numref:`chap_optimization` 将要看到的，相差多个数量级的尺度差距会把损失面拉成狭长的山谷，拖慢梯度下降。

*标准化*（*z-score 归一化*）通过把每个条目 $x$ 映射为

$$\frac{x - \mu}{\sigma},$$

将连续特征放到共同的尺度上，其中 $\mu$ 是该列的样本均值，$\sigma = \sqrt{\frac{1}{n-1}\sum_{i=1}^n (x_i - \mu)^2}$ 是它的样本标准差（Bessel 的 $n - 1$ 分母在 :numref:`sec_prob` 中推导）。每个标准化后的列均值为 $0$、标准差为 $1$，以无单位的"标准差"来度量观测，无论面积原来是用平方英尺还是平方米记录。由于我们的独热指示列本就取值于 $\{0, 1\}$，我们只标准化 `['NumRooms', 'Area']`：

```{.python .input #pandas-numerical-features-1}
numerical = ['NumRooms', 'Area']
mu, sigma = inputs[numerical].mean(), inputs[numerical].std()
inputs[numerical] = (inputs[numerical] - mu) / sigma
inputs
```

第 $6$ 行（$5$ 个房间、$2{,}600$ 平方英尺）现在是 $(1.89, 1.70)$，即在两个维度上都高出平均水平约 $1.7$ 到 $1.9$ 个标准差；而第 $1$、$4$、$8$ 行中三个以均值插补的房间数正好落在 $0.0$。注意 :numref:`fig_pandas_imputation_spread` 所示的副作用：把三个插补行放到 $\mu$ 处，虽然给 $\sigma$ 的分子加的是零，却把 $n$ 从 $7$ 提到 $10$，使房间数的标准差从 $1.11$ 缩到 $0.91$，从而抬高了观测到的 $z$ 分数（第 $6$ 行从 $1.54$ 升到 $1.89$）。

![均值插补前后的房间数。三个插补值（橙色）都落在七个观测值的均值 $\mu$ 上，因此这一列比生成它的数据更"集中"：标准差从 $1.11$ 降到 $0.91$。](../img/pandas-imputation-spread.svg)
:label:`fig_pandas_imputation_spread`

只要数据集被划分为*训练集*与*测试集*，就有一条至上的方法论规则：**所有预处理统计量——包括插补用的均值或中位数、类别词表、标准化的 $(\mu, \sigma)$——都必须只在训练集上拟合**，并原封不动地应用于测试集（:numref:`fig_pandas_leakage`）。在合并后的数据集上拟合统计量，会把留出测试划分的信息泄露到训练中（*数据泄露*），抬高测试分数；我们会在 :numref:`sec_kaggle_house` 的一个完整的房地产基准上执行这条规则（另见习题 4）。

![拟合与划分的先后次序。(a) 在所有行上拟合的统计量已经见过测试集，测试分数因此过于乐观。(b) 只在训练划分上拟合的统计量被原样应用到两个划分上，测试集保持"未被看见"。](../img/pandas-leakage-split.svg)
:label:`fig_pandas_leakage`

### Conversion to Tensors

最后，`.to_numpy(dtype='float32')` 把清洗后的列提取为连续的 32 位浮点 NumPy 数组（从 pandas 默认的 `float64` 降型），供我们框架的张量构造器使用（:numref:`sec_ndarray`）：

```{.python .input #pandas-conversion-to-tensor-format}
%%tab mxnet
X = mnp.array(inputs.to_numpy(dtype='float32'))
y = mnp.array(targets.to_numpy(dtype='float32'))
X.shape, X.dtype, y.shape, y.dtype
```

```{.python .input #pandas-conversion-to-tensor-format}
%%tab pytorch
X = torch.tensor(inputs.to_numpy(dtype='float32'))
y = torch.tensor(targets.to_numpy(dtype='float32'))
X.shape, X.dtype, y.shape, y.dtype
```

```{.python .input #pandas-conversion-to-tensor-format}
%%tab tensorflow
X = tf.constant(inputs.to_numpy(dtype='float32'))
y = tf.constant(targets.to_numpy(dtype='float32'))
X.shape, X.dtype, y.shape, y.dtype
```

```{.python .input #pandas-conversion-to-tensor-format}
%%tab jax
X = jnp.array(inputs.to_numpy(dtype='float32'))
y = jnp.array(targets.to_numpy(dtype='float32'))
X.shape, X.dtype, y.shape, y.dtype
```

特征矩阵 `X` 的形状为 `(10, 5)`（$10$ 所房屋 × $2$ 个标准化数值特征加 $3$ 个屋顶类型指示列），目标向量 `y` 的形状为 `(10,)`，二者均为 `float32`。生产流水线在到达这一步之前，通常要连接多张关系表，并筛查损坏的记录或哨兵编码（如用 `-9999` 表示未知坐标）；一旦组装成设计矩阵 $\mathbf{X}$，数据便流入下一节的线性代数运算。

## Summary

真实世界的表格数据集几乎总是带有缺失值、分类文本字段，以及量纲千差万别的数值列，而神经网络需要干净的 `float32` 张量。使用 `pandas`，我们用 `read_csv` 把 CSV 文件加载成 DataFrame，用 `info()` 和 `describe()` 检查列类型、缺失值数量和取值分布，并在一开始就把目标列与输入特征分开。缺失值可以通过删除、插补（例如用训练集的均值或中位数填补数值缺口）或缺失指示列来处理。无序的分类列通过独热编码（`get_dummies`）转换为二值（$0/1$）指示列，以避免凭空捏造数值顺序；连续数值列则使用仅在训练划分上计算的统计量标准化为零均值、单位方差（$x \mapsto (x - \mu)/\sigma$）。最后，`.to_numpy(dtype='float32')` 把清洗后的 DataFrame 直接桥接到深度学习框架的张量。

## Exercises

1. [code] **Selecting columns by name versus position.** 在本节中，我们用整数位置 `data.iloc[:, :3]` 与 `data.iloc[:, 3]` 把 `data` 分成特征和目标。假设更新版的 `house_tiny.csv` 在 `Area` 与 `Price` 之间插入了一个新列 `YearBuilt`。
    1. 在更新后的文件上，位置切分 `data.iloc[:, :3]` 与 `data.iloc[:, 3]` 会把什么放进 `inputs` 和 `targets`？本节后续的代码会抛出异常，还是流水线会悄悄训练出一个预测错误目标的模型？
    1. 用列名（例如 `data['Price']` 与 `data.drop(...)`）重写特征/目标的切分，使 `targets` 总是提取 `Price`、`inputs` 保留所有其他列，不受列顺序或新增特征的影响。细节请查阅 pandas 用户指南的[索引与选取数据](https://pandas.pydata.org/docs/user_guide/indexing.html)一节。

1. [code] **Comparing imputation strategies.** 分别在三种方案下对 `NumRooms` 的缺失条目做插补：(i) 均值插补；(ii) 中位数插补；(iii) 均值插补并附加二值指示列 `NumRooms_isna`。
    1. 对均值插补和中位数插补，分别计算填补后 `NumRooms` 列的样本均值和样本标准差，与最初 $7$ 个观测值的均值和标准差比较，并解释标准差为什么朝那个方向变化。
    1. 假设在一个更大的房地产数据集中，`NumRooms` 主要因豪宅而未上报。在只用均值插补时，模型看到的这些豪宅的房间数是多少？解释线性模型（把价格预测为输入列的加权和加偏置）如何利用额外的 `NumRooms_isna` 指示列来补偿这种系统性的低估。
    1. 清楚地陈述三种处理（删除、单独均值插补、带指示列的插补）各自对缺失发生机制做了什么统计假设。

    *Adapted from Kaggle Learn, [Intermediate Machine Learning](https://www.kaggle.com/learn/intermediate-machine-learning), Exercise 2.*

1. **High-cardinality categorical features.** 独热编码把一个有 $k$ 个不同类别的分类列扩展成 $k$ 个二值列（`dummy_na=True` 时为 $k + 1$ 列）。
    1. 假设一张 $n = 10^6$ 所房屋的表包含一个 `ZipCode` 列，有 $k = 10^4$ 个不同的邮政编码且无缺失值。计算所得独热编码矩阵若以 64 位浮点（`float64`）稠密存储会占多少吉字节，并说明其非零元素的比例。
    1. 假设表中还有一个 `ListingID` 列，每一行都有一个唯一的标识字符串。比较处理 `ListingID` 的三种可能方式：(i) 独热编码；(ii) 把每个 ID 映射到可学习的嵌入向量；(iii) 完全丢弃该列。在每种处理下，模型能从 `ListingID` 中学到什么可泛化到"新上市、其 `ListingID` 从未出现在训练集中"的房屋的东西？你会选择哪种处理？

    *Adapted from Kaggle Learn, [Intermediate Machine Learning](https://www.kaggle.com/learn/intermediate-machine-learning), Exercise 3.*

1. [code] **Quantifying data leakage.** 在正文中，我们对缺失的 `NumRooms` 做了插补，并用跨全部 $10$ 行计算的样本均值和标准差标准化了 `NumRooms` 与 `Area`。现在把 `data` 划分为前 $8$ 行构成的训练集（`data.iloc[:8]`）和最后 $2$ 行构成的测试集（`data.iloc[8:]`）。
    1. 重新运行预处理流水线，使插补均值和标准化参数（$\mu$ 与 $\sigma$）*只在 $8$ 个训练行上*计算，然后把这些训练参数原封不动地用于训练划分和测试划分的插补与标准化。把所得的标准化测试行与用全部 $10$ 行计算 $\mu$、$\sigma$ 时的结果比较。
    1. 精确解释在整表配方下，留出测试房屋的哪些信息泄露进了训练特征。
    1. 假设某个分类或数值特征在所有训练行上恰好取常数（其训练标准差为 $\sigma = 0$），但在测试行上变化。只在训练集上标准化的公式 $(x - \mu)/\sigma$ 在训练划分和测试划分上分别产生什么？稳健的预处理流水线应如何处理零方差特征？

:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/28)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/29)
:end_tab:

:begin_tab:`tensorflow`
[Discussions](https://d2l.discourse.group/t/195)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/17967)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §1.2]{.kicker}

From Raw Tabular Data to Clean Tensors<br>**模式检查 · 缺失数据机制 · 独热编码 · z-score 标准化 · 数据泄露**
:::
:::

::: {.slide title="Why Raw Tabular Data Cannot Go Straight into a Neural Network"}
[预处理流水线]{.kicker}

@fig:pandas-pipeline

::: {.cols}
::: {.col}
- **类型异构且有缺口：** 真实世界的 CSV 日志混杂着数值列（`int64`、`float64`）、自由文本分类列（`"Slate"`、`"Tile"`）和未记录的 `NaN` 条目——而张量核函数要求稠密、同质的浮点缓冲区。
- **量纲悬殊：** 在我们的房价数据集中，`Area`（$\sim 10^3\text{ sq ft}$）约比 `NumRooms`（$\sim 10^0$）大 $500$ 倍，若不缩放会扭曲距离与梯度。
:::

::: {.col}
- **统计判断，而非模板套用：** 每个预处理选择——删除还是插补 `NaN`、整数还是独热编码、整表还是训练划分缩放——都对下游模型能学到什么施加了显式的统计假设。
:::
:::
:::

::: {.slide title="Ingesting Raw CSV Records into a DataFrame" layout="tall-output"}
[加载表格数据]{.kicker}

::: {.cols .vc}
::: {.col}
- **纯文本表格存储：** 逗号分隔值（CSV）文件每行存一条记录、字段以逗号分隔；相邻逗号之间的空字段（如 `,Tile,2100,290000`）表示未记录的测量值。
- **自动解析哨兵值：** `pd.read_csv` 把文本文件解析成有名字、有类型的二维 `DataFrame`，并把空白条目替换为 `NaN`（*Not a Number*）。
- **运行数据集（`house_tiny.csv`）：** 10 条住宅销售记录，含 `NumRooms`、`RoofType`、面积 `Area`（平方英尺）和售价 `Price`（$）。
:::

::: {.col}
@pandas-reading-the-dataset-2
:::
:::
:::

::: {.slide title="Auditing Schema Types and Summary Statistics"}
[探索性检查]{.kicker}

::: {.cols}
::: {.col}
- **`data.info()` 揭示一个 IEEE 754 效应：** 尽管房间数是整数，`NumRooms` 还是被提升为 `float64`，因为标准整数数组无法表示浮点的 `NaN` 位模式。

@-pandas-knowing-your-data-1

| Column | Non-Null | Dtype | 预处理角色 |
| :--- | :---: | :---: | :--- |
| `NumRooms` | 7 / 10 | `float64` | 连续特征（3 个 `NaN`） |
| `RoofType` | 6 / 10 | `str` | 分类特征（4 个 `NaN`） |
| `Area` | 10 / 10 | `int64` | 连续特征（完整） |
| `Price` | 10 / 10 | `int64` | 监督目标标签 $y$ |
:::

::: {.col}
- **`data.describe()` 暴露尺度差异**（观测条目间 $\bar{x}_{\text{Area}} = 1{,}654\text{ sq ft}$ vs. $\bar{x}_{\text{Rooms}} = 3.29$）：

@pandas-knowing-your-data-2
:::
:::
:::

::: {.slide title="Separating Input Features (X) from Target Labels (y) First"}
[流水线卫生]{.kicker}

::: {.cols .vc}
::: {.col}
- **先分离 $y$ 再变换 $X$：** 在插补或缩放*之前*就把特征与目标 `Price` 分开，使目标统计量永远不泄入 $\mathbf{X}$。
- **按列名而非位置选取：** `data.drop(columns='Price')` 能在上游模式变更后幸存，而 `.iloc[:, :3]` 会因此出错。

@pandas-separating-inputs-and-targets-1
:::

::: {.col .fig}
@fig:pandas-xy-split
:::
:::
:::

::: {.slide title="Diagnosing Missing Values: Why Row Deletion Is Dangerous"}
[缺失数据]{.kicker}

::: {.cols .vc}
::: {.col}
- **统计缺口（`isna().sum()`）：** 对每列的布尔缺失掩码求和（`NumRooms` 缺 3 个，`RoofType` 缺 4 个）。
- **实践中 `dropna()` 为何失败：**
  1. **样本毁灭：** 丢弃不完整的行（`inputs.dropna()`）只留下 **10 所房屋中的 4 所**，扔掉数据集的 $60\%$。
  2. **选择偏倚：** 每当值*并非*完全随机缺失（例如单间公寓或豪宅不成比例地省略房间数）时，按行删除会让存活的样本产生偏倚。

@pandas-handling-missing-values-1
:::

::: {.col .fig}
@fig:pandas-missing

@pandas-handling-missing-values-2
:::
:::
:::

::: {.slide title="Numerical Imputation and Missingness Indicator Features" layout="tall-output"}
[插补策略]{.kicker}

::: {.cols .vc}
::: {.col}
- **均值 / 中位数插补：** 用 $\mu_{\text{Rooms}} \approx 3.29$ 填补数值 `NaN`，但把插补行堆在 $\mu$ 处会缩小样本离散度 $\sigma$（$1.11 \to 0.91$）。
- **缺失指示列（`is_na`）：** 添加一个二值 $0/1$ 标志，当未记录的值携带信号时（如豪宅），线性权重可以借此调整预测。

@pandas-handling-missing-values-3
:::

::: {.col .fig}
@fig:pandas-imputation-shrinkage
:::
:::
:::

::: {.slide title="Encoding Categorical Features as Orthogonal One-Hot Vectors"}
[分类表示]{.kicker}

::: {.cols .vc}
::: {.col}
- **为什么整数 ID 在无序类别上会失败：** 赋值 $\textrm{Slate}=0, \textrm{Tile}=1, \textrm{missing}=2$ 会迫使任何线性层 $\mathbf{x}^\top \mathbf{w}$ 把 `Tile` 视为介于 `Slate` 与"未记录屋顶"之间的中间态，凭空捏造错误的顺序和度量距离。
- **$\mathbb{R}^K$ 中的独热基向量：** `pd.get_dummies(..., dummy_na=True, dtype=float)` 把 $K$ 个类别展开成 $K$ 个正交的 $0/1$ 列（包括专用的缺失通道 `RoofType_nan`），使每个类别之间的欧氏距离都等于 $\sqrt{2}$。
:::

::: {.col .fig .big}
@fig:pandas-onehot
:::
:::
:::

::: {.slide title="The Expanded One-Hot Table and High-Cardinality Limits"}
[分类表示]{.kicker}

::: {.cols .vc}
::: {.col}
- **行和不变：** 在每一行中，`Slate + Tile + nan = 1.0`，把类别放到 $\mathbb{R}^K$ 的正交角点上。
- **高基数极限：** 对 $K = 50{,}000$ 个邮编或词元，独热向量 $99.99\%$ 是零；应改用可学习的**嵌入** $\mathbf{E} \in \mathbb{R}^{K \times d}$（$d \ll K$）。
:::

::: {.col .fig}
@fig:pandas-categorical-pitfalls
:::
:::
:::

::: {.slide title="The Expanded One-Hot Table (cont.)"}
[代码中的独热编码]{.kicker}

带 `dummy_na=True` 的 `pd.get_dummies` 为 `RoofType` 的每个类别（包括 `NaN`）各给一列 $0/1$：

@pandas-encoding-categorical-features-1
:::

::: {.slide title="Feature Scaling: Why Unscaled Units Distort Optimization"}
[标准化]{.kicker}

::: {.cols .vc}
::: {.col}
- **单位错配：** 按原始单位，$\Delta\text{Area} = 3\text{ sq ft}$ 与 $\Delta\text{NumRooms} = 2\text{ rooms}$ 相比显得微不足道，扭曲了欧氏距离、$L_2$ 权重衰减和梯度。
- **病态山谷：** $500\times$ 的尺度差距会拉长损失的 Hessian $\nabla^2 \mathcal{L}$，迫使梯度 descent 以极小的学习率锯齿状前进。
- **Z-score 标准化** 把每个连续列居中到**均值 $0$** 与**单位方差（$1$）**：
  $$z_i = \frac{x_i - \mu}{\sigma}, \qquad \sigma = \sqrt{\frac{1}{n-1}\sum_{i=1}^n (x_i - \mu)^2}$$
:::

::: {.col .fig .big}
@fig:pandas-scale
:::
:::
:::

::: {.slide title="Standardizing Continuous Features While Preserving Binary Indicators"}
[代码中的标准化]{.kicker}

::: {.cols .vc}
::: {.col}
- **只缩放连续特征：** 我们标准化 `['NumRooms', 'Area']`，而保持独热列 `RoofType_*` 停留在 $\{0.0, 1.0\}$，使二值"在/不在"的语义保持完整。
- **解读 $z$ 分数：** 第 6 行（5 个房间、$2{,}600\text{ sq ft}$）映射到 $(+1.89, +1.70)$，说明该房屋在两个维度上都高出均值约 $1.7\text{--}1.9\sigma$。
- **插补条目映射到 $0$：** 第 1、4、8 行以 $\mu_{\text{Rooms}}$ 填补，因此其标准化后的房间数恒为 $0.0$。
:::

::: {.col}
@-pandas-numerical-features-1
:::
:::
:::

::: {.slide title="Standardizing Continuous Features (cont.)"}
[标准化后的表]{.kicker}

`NumRooms` 与 `Area` 现在保存的是 $z$ 分数；`RoofType_*` 指示列保持其 $0/1$ 值：

@!pandas-numerical-features-1
:::

::: {.slide title="The Golden Rule of Preprocessing: Fit on Train, Apply to Test"}
[方法论不变量]{.kicker}

::: {.cols .vc}
::: {.col}
- **泄露如何发生：** 在划分之前于整表上计算插补均值、类别模式或 $(\mu, \sigma)$，会把测试分布的统计量泄露进训练特征。
- **只在 $\mathcal{D}_{\text{train}}$ 上拟合：** 冻结 $(\mu_{\text{train}}, \sigma_{\text{train}})$，并原样应用于 $\mathcal{D}_{\text{val}}$ 与 $\mathcal{D}_{\text{test}}$。
- **零方差防护：** 若 $\sigma_{\text{train}} = 0$，则钳位 $\sigma \leftarrow \max(\sigma, \epsilon)$，避免除零。
:::

::: {.col .fig .big}
@fig:pandas-leakage-split
:::
:::
:::

::: {.slide title="Concept Check: Spotting Data Leakage and Encoding Bugs"}
[检验理解]{.kicker}

找出每个预处理片段中的统计或系统 bug：

1. **片段 A：** 先标准化整个 DataFrame `df[num] = (df[num] - df[num].mean()) / df[num].std()`，然后划分 `train, test = df.iloc[:800], df.iloc[800:]`。
2. **片段 B：** 在喂入线性回归模型 $\hat{y} = \mathbf{x}^\top \mathbf{w} + b$ 之前，把 `Neighborhood`（`"Downtown"`、`"Suburb"`、`"Rural"`）编码为整数 `0, 1, 2`。
3. **片段 C：** 当 `"Slate"` 出现在 `train_df` 但从未出现在 `test_df` 时，分别独立调用 `pd.get_dummies(train_df)` 与 `pd.get_dummies(test_df)`。

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **数据泄露：** 测试行 $800\ldots N$ 影响了 $\mu$ 与 $\sigma$。应只在 `train` 上计算 `mu, sigma`，然后用这些训练参数变换 `train` 与 `test`。
2. **虚假的度量顺序：** 单一权重 $w_{\text{neigh}}$ 强制 $\hat{y}(\text{Suburb}) - \hat{y}(\text{Downtown}) = \hat{y}(\text{Rural}) - \hat{y}(\text{Suburb})$。应改用独热编码。
3. **特征维度不匹配：** `test_df` 将缺少 `RoofType_Slate` 列，导致矩阵乘法时形状不匹配（或权重错位）。应把 `test_df` 对齐到 `train_df` 的列。
:::
:::

::: {.slide title="Bridging Clean DataFrames to Contiguous float32 Tensors"}
[张量转换]{.kicker}

::: {.cols .vc}
::: {.col}
- **把 `float64` 降型为 `float32`：** pandas 默认使用 64 位浮点（8 B）或 `bool`/`object` 混合列；`.to_numpy(dtype='float32')` 把内存减半（4 B），并与 GPU 层权重匹配。

@pandas-conversion-to-tensor-format
:::

::: {.col .fig}
@fig:pandas-dtype-cast
:::
:::
:::

::: {.slide title="Summary: From Messy Tables to Model-Ready Design Matrices"}
[要点回顾]{.kicker}

| 预处理阶段 | pandas / 框架原语 | 统计目的 | 生产与泄露不变量 |
| :--- | :--- | :--- | :--- |
| **模式与尺度检查** | `df.info()`, `df.describe()` | 发现 `NaN` 浮点提升、文本列、尺度差距 | 建模前检查分布与哨兵编码 |
| **目标隔离** | `df.drop(columns='Price')`, `df['Price']` | 把设计矩阵 $\mathbf{X}$ 与目标标签 $\mathbf{y}$ 分开 | 按列名选取，绝不依赖脆弱的 `.iloc` 位置 |
| **数值缺失** | `fillna(train_mean)` + `isna()` 标志 | 保留行而不引入选择偏倚；捕捉缺失信号 | 插补均值/中位数**只在 $\mathcal{D}_{\text{train}}$ 上拟合** |
| **无序类别** | `pd.get_dummies(..., dummy_na=True)` | 把 $K$ 个类别映射为 $\mathbb{R}^K$ 中的正交基向量 | 在 **$\mathcal{D}_{\text{train}}$** 上锁定类别模式；$K \gg 10^2$ 时用嵌入 |
| **连续缩放** | $(x - \mu_{\text{train}}) / \sigma_{\text{train}}$ | 统一特征单位（$\mu=0, \sigma=1$）；改善损失曲率 | $(\mu, \sigma)$ **只在 $\mathcal{D}_{\text{train}}$ 上拟合**；$0/1$ 独热列不缩放 |
| **张量构造** | `tensor(df.to_numpy(dtype='float32'))` | 把异构列打包进连续的 `float32` 缓冲区 | 核对 `(N, D)` 特征与 `(N,)` 目标形状 |
:::
