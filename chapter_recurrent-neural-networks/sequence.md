# 处理序列
:label:`sec_sequence`

当邮件客户端看到前缀 "Thank you for your" 时，它会自然地提示 "help" 或 "time" 之类的续写。同样，每小时记录一次温度的气象服务会依赖最近的读数来预测下一次读数。在这两种情形中，好的预测不仅取决于此前出现过什么，还取决于它们出现的顺序：把词打乱成 "your thank for you" 会彻底改变续写，而一条下降的温度曲线所需要的预测与上升曲线截然不同。前几章的模型都无法直接捕捉这种结构，因为它们把固定形状的单个输入——一个向量 $\mathbf{x} \in \mathbb{R}^d$——映射为输出，并把每个样本视为彼此独立。一句话、一段录音或一串传感器读数同时违反这两个假设：它的长度因样本而异，且其条目之间强烈相关。

在本节中，我们把序列建模重新表述为一个我们已经会解的问题：回归。我们用前面的条目预测每一个条目，并通过保留最近观测的窗口或维护一个对迄今所见一切的滚动摘要，把不断增长的历史压缩成固定大小的输入。为了在已知精确真值的环境中检验这些想法，我们在一条含噪正弦波上拟合一个基于固定窗口的线性自回归模型。我们将会发现，预测向前一步很简单，而把模型自己的预测喂回去、预测很多步则难得多。本章余下的部分把这些相同的原则迁移到文本上。

```{.python .input  n=6}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

```{.python .input #sequence-working-with-sequences  n=7}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #sequence-working-with-sequences  n=8}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #sequence-working-with-sequences  n=9}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #sequence-working-with-sequences  n=9}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 序列数据

*序列*是特征向量的有序列表 $\mathbf{x}_1, \ldots, \mathbf{x}_T$，或在标量情形下是
值 $x_1, \ldots, x_T$，其中下标 $t \in \mathbb{Z}^+$ 表示*时间步*，长度 $T$ 可因
序列而异。熟悉的例子比比皆是：文本是字符、子词或词的序列；音频（无论语音还是音
乐）是波形采样或频谱帧的序列；而股价、传感器读数和病人生命体征等时间序列则一次
到达一个测量值。

我们继续假设*整个*序列（例如完整文档或整段住院记录）是从序列上的单一底层分布中
独立抽取的，但我们当然不能假设序列*内部*的条目相互独立。病人在住院第十天服用的
药物，很大程度上取决于前九天发生了什么。这种内部依赖性远非麻烦，恰恰是过去之所
以具有信息量的原因：如果相邻条目相互独立，那么以更早的观测为条件对下一个条目毫
无提示。我们也不需要假设序列中每个位置共享相同的边缘分布；一份文档的结尾段落通
常与开篇句子看起来相当不同，病人的状况也会随治疗进程向康复或恶化演变。

序列预测任务以几种不同的形式出现。我们可能想给整个序列赋予单个标签（例如分类电
影评论的情感），从固定输入生成序列（例如为图像配文字），或把输入序列映射为输出
序列（例如翻译句子或转写语音）。然而在着手任何类型的监督目标之前，先对序列本身
建模、估计其联合概率 $P(x_1, \ldots, x_T)$ 是富有启发性的。估计这个分布不需要任
何外部标签，因为每个条目天然地充当其前序条目的目标。此外，一个能为序列赋予概率的
模型既能生成新序列，也能为竞争的候选排序——例如在同一段音频的两个转写之间选择更
合理的那一个。

## 自回归模型

考虑一个数值序列，例如股票指数或每小时温度记录。一位决定如何依据下一个测量值行
动的预报者，最关心的是给定迄今所见全部观测时，即将到来的值的条件分布：

$$P(x_t \mid x_1, \ldots, x_{t-1}).$$

由于前缀 $x_1, \ldots, x_{t-1}$ 贯穿本章，我们把它简写为 $x_{<t}$。即便估计完整的
条件分布很困难，其条件期望 $\mathbb{E}[x_t \mid x_{<t}]$ 已经是一个有用的摘要——
我们不妨尝试用线性回归（:numref:`sec_linear_regression`）去拟合。任何把信号回归
到其自身过去值上的模型都称为*自回归模型*，因为特征与目标都来自同一条序列。

然而立刻有个障碍：$x_{<t}$ 中用于条件的输入个数随 $t$ 增长，意味着每个时间步都
具有不同数目的特征，无法直接喂入固定输入的模型。两种通用策略通过把历史压缩成固
定大小的表示来解决这一错配（:numref:`fig_ar-vs-latent`）。二者仍是自回归的，区别
只在于保留了多少过去。

### 固定窗口

第一种策略只以最近的 $m$ 个观测 $x_{t-m}, \ldots, x_{t-1}$ 为条件，丢弃所有更早的
历史。对每个 $t > m$，训练样本恰好有 $m$ 个特征，因此任何固定输入架构——线性或
深层——都能直接适用。这是自回归的经典形式，其中 $m$ 称为*窗口长度*。固定窗口实现
简单，也容易跨时间步并行，因为每个预测只依赖序列中自己那一小段。它的缺点是地平
线是硬的：超过 $m$ 步之前的一切对模型完全不可见。

### 潜摘要

第二种策略维护一个对全部观测 $x_1, \ldots, x_t$ 的固定大小滚动摘要 $\mathbf{h}_t$，
每当新值到达就通过 $\mathbf{h}_t = g(\mathbf{h}_{t-1}, x_t)$ 递归更新它，并依据该
摘要通过 $\hat{x}_{t+1} = f(\mathbf{h}_t)$ 预测下一个条目。由于 $\mathbf{h}_t$ 从
不被直接观测，这类模型称为*潜自回归模型*。无论序列变得多长，状态向量
$\mathbf{h}_t$ 都占用同样固定的内存量，使模型能在有界空间中概括任意长的历史。循
环神经网络（:numref:`sec_rnn`）就是转移函数 $g$ 可学习的潜自回归模型，
:numref:`chap_modern_rnn` 的状态空间模型也是如此。隐状态应当记住什么、如何可靠
地更新它，正是那些章节的核心设计问题。

![为序列模型提供固定大小输入的两种方式。（左）固定窗口以最后 $m$ 个观测为条件并丢弃其余部分。（右）潜摘要携带一个以固定大小概括整个过去的状态 $\mathbf{h}_t$。](../img/mdl-rnn-ar-vs-latent.svg)
:label:`fig_ar-vs-latent`

### 从条件分布到序列

无论选择哪种表示，一步条件分布都完全确定整个序列上的概率模型。由*概率的链式法
则*，任何联合分布都可分解为多个条件分布的乘积，每个时间步一个，每个都以全部前序
条目为条件：

$$P(x_1, \ldots, x_T) = \prod_{t=1}^T P(x_t \mid x_{<t}).$$
:eqlabel:`eq_chain_rule`

对 $t = 1$，前缀 $x_{<1}$ 为空，第一个因子就是 $P(x_1)$。由于这一恒等式对序列上
的每个联合分布都精确成立，对下一个条目建模在数学上等价于对整个序列建模。例如对
一个三词短语，

$$P(\textrm{the}, \textrm{cat}, \textrm{sat}) =
P(\textrm{the})\, P(\textrm{cat} \mid \textrm{the})\,
P(\textrm{sat} \mid \textrm{the}, \textrm{cat}),$$

因此若模型给这三个因子赋予概率 $0.05$、$0.01$ 和 $0.2$，该句子的联合概率就是
$10^{-4}$。实践中我们对各条件分布的对数求和而不是直接相乘，以避免长序列上的数值
下溢。要生成新序列，我们逆转这一过程：采样 $x_1$，再在给定 $x_1$ 下采样 $x_2$，
不断把新抽到的值喂入下一个条件分布。

注意 :eqref:`eq_chain_rule` 隐含地选择了一种顺序：我们从左到右分解序列。原则上，
下标的任意置换都能给出数学上有效的分解。然而在因果领域中，前向方向通常更容易建
模，因为从原因预测结果一般比反推过程更简单 :cite:`Peters.Janzing.Scholkopf.2017`。
既然实践中我们想要的也正是从过去预测未来，本章始终从左到右分解序列。

当序列条目是离散 token 时，每个条件分布都是词表上的分类器，估计
$P(x_1, \ldots, x_T)$ 即所谓*语言建模*（:numref:`sec_language-model`）。本节余下
部分仍停留在连续值上，以便直接聚焦自回归预测的机制。

## 马尔可夫模型与平稳性

使用固定窗口隐含地假设更早的观测可以被安全忽略，而在所有时间步上拟合单一模型则假
设底层预测规则不随时间漂移。这两个假设都是概率与时间序列分析中的经典概念。

### 马尔可夫条件
:label:`subsec_markov-models`

当以最近 $m$ 步为条件所提供的预测能力与以整个历史为条件一样强时，我们说该序列满
足*马尔可夫条件*：给定近期的过去，未来与遥远的过去条件独立。当 $m = 1$ 时，过程
是*一阶*马尔可夫模型；一般而言是 $m^{\textrm{th}}$ 阶马尔可夫模型。在一阶条件下，
:eqref:`eq_chain_rule` 中的每个因子只依赖其紧邻的前驱，联合概率简化为相邻对的乘
积：

$$P(x_1, \ldots, x_T) = P(x_1) \prod_{t=2}^T P(x_t \mid x_{t-1}).$$

现实世界的序列很少精确服从马尔可夫条件。在自然文本中，延长上下文仍能带来有用的
信息，尽管每多加一个 token 的收益递减。即便如此，假设 $m^{\textrm{th}}$ 阶马尔可
夫条件往往是一种实用的必要，因为它使模型在有限数据上仍可计算和估计；即便现代大语
言模型也是在有界的上下文窗口上而非无限历史上运行。对离散序列，最简单的马尔可夫
模型通过统计每个后继在每种上下文之后出现的次数，直接估计
$P(x_t \mid x_{t-1})$——这正是我们在 :numref:`sec_language-model` 中构建的
$n$-gram 语言模型背后的原理。

### 平稳性
:label:`subsec_stationarity`

在所有时间步上拟合单一预测器依赖于第二个假设：由前驱生成每个条目的*动力学*不随
时间改变。动力学不随时间变化的过程称为*时间齐次*——或者，在机器学习中更宽松也更
常用的说法，*平稳*。观测值本身仍可能剧烈波动；保持不变的是条件分布
$P(x_t \mid x_{t-m}, \ldots, x_{t-1})$。关键在于，固定的转移规则并不强制条目同分
布：文档的结尾仍与开头表现不同，因为同一条规则被施加在不同的上下文上。平稳性正
是为把不同位置（或不同序列）的样本汇聚起来提供了依据——沿序列滑动窗口即可拼出
一份共享的训练集。

## 预测含噪正弦波

为了在已知精确真值的环境中亲眼看到这些概念如何运作，让我们在一个合成数据上拟合
一个简单的自回归模型，并对比单步预测与多步推演。

### 数据与模型

我们由一条含噪正弦波生成 $T = 1000$ 个时间步的序列，
$x_t = \sin(0.01\, t) + \epsilon_t$，其中加性噪声
$\epsilon_t \sim \mathcal{N}(0, 0.2^2)$ 在每一步独立抽取。在这一频率下，一个完整
周期跨度为 $2\pi / 0.01 \approx 628$ 步。

```{.python .input #sequence-training-1  n=10}
%%tab mxnet, pytorch
class Data(d2l.DataModule):
    def __init__(self, batch_size=16, T=1000, num_train=600, m=4):
        self.save_hyperparameters()
        self.time = d2l.arange(1, T + 1, dtype=d2l.float32)
        self.x = d2l.sin(0.01 * self.time) + d2l.randn(T) * 0.2
```

```{.python .input #sequence-training-1  n=10}
%%tab tensorflow
class Data(d2l.DataModule):
    def __init__(self, batch_size=16, T=1000, num_train=600, m=4):
        self.save_hyperparameters()
        self.time = d2l.arange(1, T + 1, dtype=d2l.float32)
        self.x = d2l.sin(0.01 * self.time) + d2l.normal([T]) * 0.2
```

```{.python .input #sequence-training-1  n=10}
%%tab jax
class Data(d2l.DataModule):
    def __init__(self, batch_size=16, T=1000, num_train=600, m=4):
        self.save_hyperparameters()
        self.time = d2l.arange(1, T + 1, dtype=d2l.float32)
        noise = jax.random.normal(d2l.get_key(), (T,))
        self.x = d2l.sin(0.01 * self.time) + noise * 0.2
```

实例化 `Data` 并把 `data.x` 对 `data.time` 作图，可以看到约一个半周期的含噪振荡。

```{.python .input #sequence-training-2}
data = Data()
d2l.plot(data.time, data.x, 'time', 'x', xlim=[1, 1000], figsize=(6, 3))
```

为了把这条序列变成有监督的训练样本，我们采用窗口长度为 $m$ 的固定窗口策略：每个
样本把特征向量 $(x_{t-m}, \ldots, x_{t-1})$ 与目标标签 $y = x_t$ 配对。这样共得
$T - m$ 个样本，因为前 $m$ 个条目缺乏足够的历史而被直接丢弃（补零填充是常见的替
代做法）。`lag_features` 方法一次性构建整个特征矩阵，每个滞后一列；数据加载器用
前 600 个样本——略少于正弦波的一个完整周期——做训练。:numref:`fig_lag-matrix` 给
出我们 $m = 4$、$T = 1000$ 设置下的结果表格。

![$m = 4$、$T = 1000$ 的滞后特征与标签。第 $i$ 行把四个值 $(x_i, \ldots, x_{i+3})$ 与标签 $x_{i+4}$ 配对，因此 996 行止于 $x_{1000}$。前 600 行用于训练，其余 396 行用于验证。](../img/mdl-rnn-lag-matrix.svg)
:label:`fig_lag-matrix`

```{.python .input #sequence-training-3}
@d2l.add_to_class(Data)
def lag_features(self):
    """Features (x_{t-m}, ..., x_{t-1}) and labels x_t for t > m."""
    features = [self.x[i : self.T-self.m+i] for i in range(self.m)]
    return d2l.stack(features, 1), d2l.reshape(self.x[self.m:], (-1, 1))

@d2l.add_to_class(Data)
def get_dataloader(self, train):
    i = slice(0, self.num_train) if train else slice(self.num_train, None)
    return self.get_tensorloader(self.lag_features(), train, i)
```

我们的预测器就是对 $m = 4$ 个滞后特征做一个普通的线性回归——大概是想得出来的最简单的自回归模型。

```{.python .input #sequence-training-4}
%%tab mxnet, pytorch, tensorflow
model = d2l.LinearRegression(lr=0.01)
trainer = d2l.Trainer(max_epochs=5)
trainer.fit(model, data)
```

```{.python .input #sequence-training-4}
%%tab jax
model = d2l.LinearRegression(num_inputs=data.m, lr=0.01)
trainer = d2l.Trainer(max_epochs=5)
trainer.fit(model, data)
```

### 单步预测

我们从简单情形开始：在每个时间步 $t > m$，由*观测到的*前 $m$ 个值预测
$\hat{x}_t$。

```{.python .input #sequence-prediction-1}
%%tab mxnet, tensorflow, jax
features, labels = data.lag_features()
onestep_preds = d2l.numpy(model(features))
```

```{.python .input #sequence-prediction-1}
%%tab pytorch
features, labels = data.lag_features()
with torch.inference_mode():  # prediction only: record no gradients
    onestep_preds = d2l.numpy(model(features))
```

我们把单步预测 `onestep_preds` 叠加在全部 $T - m = 996$ 个时间步的真值 `labels` 上。

```{.python .input #sequence-one-step-ahead-prediction-1}
d2l.plot(data.time[data.m:], [labels, onestep_preds], 'time', 'x',
         legend=['labels', '1-step preds'], figsize=(6, 3))
```

单步预测紧紧跟随底层的波形，甚至在第 600 步之后模型被评估在训练划分之外的数据上时也是如此。

### 多步推演

向前预测多步要困难得多。假设观测在时间步 $t$ 停止，而我们希望预测
$\hat{x}_{t+5}$。我们无法直接使用单步预测器，因为 $x_{t+1}, \ldots, x_{t+4}$ 尚未
被观测到。于是我们把模型自己的预测当作真实观测喂回去，一次向前迈一个时间步：

$$
\begin{aligned}
\hat{x}_{t+1} &= f(x_{t-3}, x_{t-2}, x_{t-1}, x_{t}), \\
\hat{x}_{t+2} &= f(x_{t-2}, x_{t-1}, x_{t}, \hat{x}_{t+1}), \\
\hat{x}_{t+3} &= f(x_{t-1}, x_{t}, \hat{x}_{t+1}, \hat{x}_{t+2}),\\
\hat{x}_{t+4} &= f(x_{t}, \hat{x}_{t+1}, \hat{x}_{t+2}, \hat{x}_{t+3}),\\
\hat{x}_{t+5} &= f(\hat{x}_{t+1}, \hat{x}_{t+2}, \hat{x}_{t+3}, \hat{x}_{t+4}).
\end{aligned}
$$

从第五步起，模型完全依赖它自己此前的预测。我们把 $\hat{x}_{t+k}$ 称为*向前第
$k$ 步的预测*，把串联单步预测往前推的过程称为*推演*（rollout）。下面的代码从
$t = 604$——训练划分所用的最后一个值——把线性模型一路推演到序列末尾。

```{.python .input #sequence-prediction-2}
%%tab mxnet
multistep_preds = data.x.copy()
for i in range(data.num_train + data.m, data.T):
    multistep_preds[i] = model(multistep_preds[i-data.m : i].reshape(1, -1))
multistep_preds = d2l.numpy(multistep_preds)
```

```{.python .input #sequence-prediction-2}
%%tab pytorch
multistep_preds = data.x.clone()
with torch.inference_mode():
    for i in range(data.num_train + data.m, data.T):
        multistep_preds[i] = model(
            multistep_preds[i-data.m : i].reshape(1, -1))
multistep_preds = d2l.numpy(multistep_preds)
```

```{.python .input #sequence-prediction-2}
%%tab tensorflow
multistep_preds = tf.Variable(data.x)
for i in range(data.num_train + data.m, data.T):
    multistep_preds[i].assign(tf.reshape(model(
        tf.reshape(multistep_preds[i-data.m : i], (1, -1))), ()))
multistep_preds = d2l.numpy(multistep_preds)
```

```{.python .input #sequence-prediction-2}
%%tab jax
def rollout_step(window, _):
    pred = model(window[None])[0, 0]  # window: the last m values
    return jnp.append(window[1:], pred), pred

start = data.num_train + data.m
_, preds = jax.lax.scan(rollout_step, data.x[start-data.m : start],
                        length=data.T - start)
multistep_preds = d2l.numpy(data.x.at[start:].set(preds))
```

:begin_tab:`jax`
在 JAX 中，跨时间步的循环就是 `jax.lax.scan`：它把窗口从一步携带到下一步，并把预测堆叠起来。
:end_tab:

```{.python .input #sequence-prediction-3}
start = data.num_train + data.m
d2l.plot([data.time, data.time[start:]], [data.x, multistep_preds[start:]],
         'time', 'x', figsize=(6, 3))
ax = d2l.plt.gca()
ax.lines[0].set(color='0.6', linewidth=0.8)  # The series: thin and grey
ax.legend(['observed', 'rollout']);
```

推演完全无法跟随振荡：它从最后一个观测窗口的水平附近出发，逐渐漂向一个常数，而真实波形继续起落。一个单步误差如此低的模型，怎么会崩得这么彻底？看看学得的权重就能立刻明白原因。

```{.python .input #sequence-multistep-rollout-1}
w, b = model.get_w_b()
print(f'weights on x[t-{data.m}], ..., x[t-1]:',
      d2l.numpy(d2l.reshape(w, -1)).round(3))
```

四个权重都接近 $1/4$，也就是说模型只是学会了把下一个观测预测为前四个的平均。对单步预测而言这是合理的策略：正弦波每步移动至多 $0.01$，而加性噪声标准差为 $0.2$。对四个含噪测量取平均把噪声方差削减为四分之一（从 $0.04$ 降到 $0.01$），而把缓慢变化的曲线滞后一两步带来的偏差可以忽略。然而一旦把自己的输出喂回去，滑动平均只能保持当前水平——而且由于权重之和略小于 1，这个水平会缓慢衰减到推演的不动点 $b / (1 - \sum_i w_i)$，其中 $b$ 是偏置（两个小数字之比，因此确切的渐近值每次运行都不相同）。模型从未学到正弦波的曲率，因为单步目标几乎不奖励这么做，而在长地平线下这一遗漏主导了误差。

重要的是，线性本身并非罪魁。没有噪声时，正弦波满足精确的二阶递推
$x_t = 2\cos(0.01)\, x_{t-1} - x_{t-2}$，因此只需两个权重接近 $2$ 和 $-1$ 的滞后即可无限重现振荡。但在有噪声时，这些权重会把噪声方差放大五倍，于是最小化单步平方误差反而把拟合推向取平均（习题 :exref:`ex_sequence-window-length`）。

### 误差随地平线增长
:label:`subsec_error_accumulation`

为了度量预报随地平线 $k$ 增长而退化的速度，我们同时从序列中每个有效位置出发计算
向前 $k$ 步的预测。辅助函数 `k_step_pred` 维护一个列列表，每个起始下标一列：它
从观测到的 $m$ 个滞后开始，之后每轮用最近的 $m$ 列算出预测并追加，返回的列表中第
$(j-1)^{\textrm{th}}$ 个元素包含向前 $j$ 步的预报。

```{.python .input #sequence-prediction-4}
def k_step_pred(model, x, m, k):
    """Predictions 1, 2, ..., k steps ahead from every start position."""
    n = len(x) - m - k + 1                       # number of start positions
    columns = [x[i : i + n] for i in range(m)]   # observed lags
    for j in range(k):
        preds = model(d2l.stack(columns[j : j + m], 1))
        columns.append(d2l.reshape(preds, -1))
    return columns[m:]                           # entry j-1: j steps ahead
```

借助 `k_step_pred`，我们让训练好的模型从 `data.x` 中每个有效起始窗口出发，一路向前推演到 $k = 64$ 步。

```{.python .input #sequence-prediction-5}
%%tab mxnet, tensorflow, jax
steps = (1, 4, 16, 64)
preds = k_step_pred(model, data.x, data.m, steps[-1])
```

```{.python .input #sequence-prediction-5}
%%tab pytorch
steps = (1, 4, 16, 64)
with torch.inference_mode():
    preds = k_step_pred(model, data.x, data.m, steps[-1])
```

我们现在把 `preds` 中地平线 $k \in \{1, 4, 16, 64\}$ 的预报曲线画出来，看看误差如何随地平线长度累积。

```{.python .input #sequence-error-accumulation-1}
d2l.plot([data.time[data.m+k-1 : data.T-steps[-1]+k] for k in steps],
         [d2l.numpy(preds[k-1]) for k in steps], 'time', 'x',
         legend=[f'{k}-step preds' for k in steps], figsize=(6, 3))
```

1 步和 4 步的预报紧贴序列，而 16 步预报明显滞后，64 步预报看起来像是整条波形被平移了大约 64 步、且振幅明显被衰减的副本（衰减程度取决于权重之和低于 1 的幅度）。我们可以用相对于观测值的均方误差来量化这种退化，并以序列的方差——即预测均值的平凡常数预报的误差——作为基线。

```{.python .input #sequence-error-accumulation-2}
x = d2l.numpy(data.x)
for k in steps:
    err = d2l.numpy(preds[k-1]) - x[data.m+k-1 : data.T-steps[-1]+k]
    print(f'{k:2d} steps ahead: mean squared error {(err**2).mean():.3f}')
print(f'variance of the series: {x.var():.3f}')
```

向前一步时，均方误差约为 $0.05$：这是不可约的噪声方差 $0.2^2 = 0.04$ 加上四个观测取平均后残留的 $0.01$ 噪声方差。随后随 $k$ 的增长几乎完全由相位滞后解释。因为 $k$ 步预报大致复现的是序列 $k$ 步之前的水平，它的额外误差等于正弦波在 $k$ 步内的移动量。对波形的相位 $a$ 取平均，该平方变化为

$$\frac{1}{2\pi}\int_0^{2\pi} \bigl(\sin(a + 0.01\,k) - \sin a\bigr)^2 \, da
= 1 - \cos(0.01\,k),$$

它在 $k = 4$ 时为 $0.001$，$k = 16$ 时为 $0.013$，$k = 64$ 时为 $0.20$。加上 $0.05$ 的基线地板，得到约 $0.05$、$0.05$、$0.065$ 和 $0.25$ 的预测误差——与我们的测量高度吻合。到向前 64 步时，误差已是单步误差的四到六倍，并且已接近整条序列方差的一半。

请注意一个重要的微妙之处：这些误差没有一处来自失控的累积。由于平均模型会阻尼任何喂回给它的东西，它的推演平滑地衰减向常数而非发散；$k$ 步预报之所以偏离目标，是因为真实波形已经走远，而不是小误差指数式地复合放大。更一般地说，严格在单步目标上训练的模型，只学到对一步有用的东西。当被推演多步时，性能取决于能否捕捉到真实的底层动力学，而低的单步损失并不保证这些动力学已被学到。

多步推演还面临第二种更著名的失效模式，而这条被阻尼的线性模型并未表现出它：因为每个预测误差都会成为其后所有步骤的输入，一个放大而非阻尼扰动的模型可能逐步漂离数据分布。在语言建模中，几个不幸的采样 token 就能把生成器引向训练时从未见过的非自然措辞，使其跑题或陷入重复循环；可学习的物理模拟器在长轨迹上失去稳定性，原因大致相同。有两种宽泛的策略有助于缓解这种错配。训练时，可以让模型在真实历史之外也接触自己的预测，使不完美的前缀不再处于分布之外。推断时，可以把把每个预测分布转成具体输出的解码规则设计成抑制那些会让推演翻车的低概率选择——这个话题我们将在 :numref:`sec_decoding` 中针对文本继续讨论。但在此之前，我们需要先把原始文本转换成序列模型能处理的表示。

## 小结

自回归模型把序列建模表述为有监督预测：用前驱估计每个条目，要么使用最近 $m$ 个观测的固定窗口（$n$-gram 背后的原理），要么使用概括整个过去的有界大小潜状态（循环网络背后的原理）。由概率的链式法则，把一步条件分布相乘就得到序列的完整概率模型，既能给序列打分也能生成序列。在所有时间步上拟合单一模型依赖于平稳性——即由历史生成每个条目的条件规则不随时间改变的假设。最后，强的单步精度并不能确保强的多步预报，因为单步训练只奖励短程特征：在我们的含噪正弦波上，一个取平均的线性模型逼近单步噪声地板，却在向前 64 步时产生四到六倍于单步的误差，这还没算上那些在推演中误差被放大的模型所遭受的复合漂移。

## Exercises

1. [code] **Window length.** `Data` supplies `m=4` lag features and
   `d2l.LinearRegression` fits them.
    1. Increase `m` and retrain. How many past observations are needed
       before the validation error stops improving?
    1. Remove the noise term in `Data` and fit `m=2`. Compare the two
       weights with $2\cos(0.01)$ and $-1$, and roll the model out. Then
       restore the noise at standard deviations between $0.001$ and $0.2$.
       At what noise level do the weights give up the curvature and turn
       to averaging?
   :exlabel:`ex_sequence-window-length`

1. [code] **Nonlinear autoregressor.** Replace `d2l.LinearRegression` by a
   small MLP on the same four lag features and retrain, possibly for more
   epochs. How do the one-step and the multistep predictions change?

1. [code] **Error growth with the horizon.** For each $k$, the last entry
   of the list that `k_step_pred(model, data.x, data.m, k)` returns holds
   the $k$-step-ahead predictions of `data.x[data.m+k-1:]`.
    1. For $k \in \{1, 2, 4, \ldots, 256\}$, plot the mean squared
       $k$-step error against $k$ on a logarithmic axis. Where does the
       curve bend upward, and how does the bend relate to the damping of
       the 16-step and 64-step forecasts?
    1. Find the smallest $k$ at which the mean squared $k$-step error
       exceeds the variance of the series. What does a forecast beyond
       this horizon offer over the constant forecast?

1. [code] **Dilated and averaged lags.** ● Keep four features for
   `d2l.LinearRegression` but let them reach further back: once as the
   lags $x_{t-1}, x_{t-2}, x_{t-4}, x_{t-8}$, and once as the four block
   means $\frac{1}{4}\sum_{i=0}^{3} x_{t-4j+i}$ for $j = 1, \ldots, 4$.
   Compare their validation errors with those for $m = 4$ and
   $m = 16$. Which construction helps, and why?

1. [code] **Regime switching.** ● Replace the single sine in `Data` by a
   series that alternates between $\sin(0.01\,t)$ and $\sin(0.05\,t)$
   every 200 time steps, and keep the additive noise. Both regimes then
   occur among the training examples and among the validation examples.
   The switching series violates the stationarity assumption
   of :numref:`subsec_stationarity`. Does one linear model with $m = 4$
   nevertheless fit both regimes, and why? Report training and validation
   error for each regime separately and locate the positions along the
   series where the fit is worst.

:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/113)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/114)
:end_tab:

:begin_tab:`tensorflow`
[Discussions](https://d2l.discourse.group/t/1048)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/18010)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §8.1]{.kicker}

Working with Sequences<br>**自回归 · 固定窗口对比潜状态 · 链式法则 · 马尔可夫模型 · 平稳性 · 多步推演误差**
:::
:::

::: {.slide title="为什么序列数据打破了 i.i.d. 假设"}
[动机与核心心智模型]{.kicker}

::: {.cols .vc}
::: {.col}
- **长度可变且严格有序：** 文档、语音波形或生命体征流的长度 $T$ 因样本而异，打乱顺序（*"Thank you for your"* $\to$ *"your thank for you"*）就会毁掉其含义。
- **内部统计依赖：** 虽然不同轨迹可能独立抽取，但序列*内部*的相邻条目 $x_t$ 强烈依赖其前缀 $x_{<t} = (x_1, \ldots, x_{t-1})$。
- **多步预报鸿沟：** 在 $x_t = \sin(0.01t) + \epsilon_t$ 上，基于 4 个过去值的线性模型单步 MSE 接近最优（$\approx 0.05$），但向前推演 64 步就失效（MSE $\approx 0.25$）。
:::

::: {.col .fig}
@fig:ch08-rnn-iid-vs-temporal
:::
:::
:::

::: {.slide title="序列学习问题的分类"}
[问题表述]{.kicker}

::: {.cols .vc}
::: {.col}
- **有监督序列映射：** 任务可以变长序列映射到单个类别（**序列到标签**），把固定输入展开为序列（**固定到序列**），或把输入序列 $\mathbf{x}_{1:T}$ 转换为未对齐的目标序列 $\mathbf{y}_{1:T'}$（**序列到序列**）。
- **无监督密度估计：** 对联合概率 $P(x_1, \ldots, x_T)$ 建模需要**零外部标签**，因为每个条目 $x_t$ 都充当其自身前缀 $x_{<t}$ 的有监督目标。
- **双重用途：** 序列联合分布既支持候选似然排序（例如 ASR 重打分），也支持祖先采样生成。
:::

::: {.col .fig .big}
@fig:ch08-rnn-task-taxonomy
:::
:::
:::

::: {.slide title="自回归预报与不断增长的前缀"}
[自回归模型]{.kicker}

::: {.cols .vc}
::: {.col}
$$P(x_t \mid x_1, \ldots, x_{t-1}) = P(x_t \mid x_{<t}), \qquad \hat{x}_t = \mathbb{E}[x_t \mid x_{<t}]$$

- **为什么叫"自回归"：** 条件特征 $x_{<t}$ 与回归目标 $x_t$ 都来自*完全相同*的底层序列。
- **维度可变障碍：** 在 $t = 2$ 时 $x_{<2}$ 有 1 个特征；在 $t = 500$ 时 $x_{<500}$ 有 499 个特征。固定输入的预测器要求特征维度恒定。
- **两种压缩策略：** 要么把 $x_{<t}$ **截断**为最近 $m$ 步的固定窗口，要么更新一个**递归潜状态** $\mathbf{h}_{t-1}$。
:::

::: {.col .fig}
@fig:ch08-rnn-growing-prefix
:::
:::
:::

::: {.slide title="固定窗口对比潜自回归状态"}
[两种压缩策略]{.kicker}

两种策略都把序列预报表述为固定输入预测，区别在于如何界定内存：

::: {.cols .vc}
::: {.col}
- **策略 1——固定 $m$ 步窗口：** 严格以最近 $m$ 个观测 $(x_{t-m}, \ldots, x_{t-1})$ 为条件，丢弃 $x_{\le t-m-1}$：
  $$\hat{x}_t = f(x_{t-m}, \ldots, x_{t-1})$$
  简单且可跨所有 $t$ 并行，但强加 $m$ 步的**硬记忆地平线**（$n$-gram 模型的基础）。
- **策略 2——潜自回归摘要：** 维护一个固定维度的向量 $\mathbf{h}_t \in \mathbb{R}^h$，每步递归更新：
  $$\mathbf{h}_t = g(\mathbf{h}_{t-1}, x_t)$$
  预测由 $\hat{x}_{t+1} = f(\mathbf{h}_t)$ 读出，以 $O(1)$ 空间概括任意长的历史（RNN 与状态空间模型的基础）。
:::

::: {.col .fig}
![](../img/mdl-rnn-ar-vs-latent.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="链式法则分解序列的联合概率"}
[概率基础]{.kicker}

::: {.cols .vc}
::: {.col}
$$P(x_1, \ldots, x_T) = \prod_{t=1}^T P(x_t \mid x_{<t})$$

- **精确等价：** 对一步条件分布 $P(x_t \mid x_{<t})$ 建模，就完全确定了整个序列上的联合概率。
- **对数域打分：** 把几百个 $(0, 1)$ 内的概率直接相乘会让 `float32` 下溢为 $0.0$；我们改为对对数概率求和 $\sum_{t=1}^T \log P(x_t \mid x_{<t})$。
- **因果的从左到右顺序：** 沿时间前向分解符合物理因果性，并支持逐步的祖先采样。
:::

::: {.col .fig}
@fig:ch08-rnn-chain-rule
:::
:::
:::

::: {.slide title="马尔可夫条件：有界的记忆地平线"}
[统计假设]{.kicker}

::: {.cols .vc}
::: {.col}
$$P(x_t \mid x_1, \ldots, x_{t-1}) = P(x_t \mid x_{t-m}, \ldots, x_{t-1})$$

- **$m^\textrm{th}$ 阶马尔可夫条件：** 给定最近 $m$ 个观测，未来 $x_t$ 与遥远的过去 $x_{\le t-m-1}$ 条件独立。
- **一阶情形（$m = 1$）：** 每个条目只依赖其紧邻前驱，$P(x_{1:T}) = P(x_1)\prod_{t=2}^T P(x_t \mid x_{t-1})$。
- **近似对比可算性：** 自然语言从不真正马尔可夫，但有界窗口使计数表和有限上下文模型变得可计算。
:::

::: {.col .fig}
@fig:ch08-rnn-markov-horizon
:::
:::
:::

::: {.slide title="平稳性：时间齐次的转移动力学"}
[统计假设]{.kicker}

::: {.cols .vc}
::: {.col}
- **时不变的条件律：** 在所有步 $t \in \{m+1, \ldots, T\}$ 上拟合*单一*共享预测器 $f$，假设转移分布 $P(x_t \mid x_{t-m:t-1})$ 不随 $t$ 漂移。
- **平稳动力学对比演化的取值：** 固定的转移规则并*不*强制边缘 $P(x_t)$ 保持恒定——小说的结尾段落与开头句不同，因为同一条规则被施加在不同的上下文上。
- **汇集滑动窗口：** 平稳性使从单条长度 $T$ 的轨迹中抽取 $T - m$ 个训练对成为正当。
:::

::: {.col .fig .big}
@fig:ch08-rnn-stationarity-pooling
:::
:::
:::

::: {.slide title="合成基准：一条含噪正弦波"}
[受控真值实验]{.kicker}

为了在真实动力学可解析已知的条件下检验固定窗口自回归，我们生成 $T = 1000$ 步、周期为 $2\pi / 0.01 \approx 628$ 步的含噪正弦波：

::: {.cols .vc}
::: {.col}
- **数据生成过程：**
  $$x_t = \sin(0.01\,t) + \epsilon_t, \qquad \epsilon_t \stackrel{\textrm{i.i.d.}}{\sim} \mathcal{N}(0, 0.2^2)$$
- **信噪尺度：** 无噪波形每步至多变化 $0.01$（$|\cos(0.01t)| \cdot 0.01 \le 0.01$），而加性白噪声标准差为 $\sigma = 0.2$（比单步信号增量大 $20\times$），不可约方差 $\sigma^2 = 0.04$。
- **训练/验证划分：** 前 `num_train = 600` 个窗口（约 1 个完整周期）构成训练集；其余窗口检验样本之外（out-of-sample）的预报能力。
:::

::: {.col .fig}
@!sequence-training-2
:::
:::
:::

::: {.slide title="把时间序列变成滑动滞后窗口"}
[有监督特征构造]{.kicker}

::: {.cols .vc}
::: {.col}
@-sequence-training-3

- **向量化的滞后堆叠：** 对 `self.x` 的四个平移视图切片，构建 $(T - m) \times m = 996 \times 4$ 的特征矩阵，配对目标列 $\mathbf{y} \in \mathbb{R}^{996 \times 1}$。
- **按时间顺序划分：** 第 $1\text{--}600$ 行（$t = 5\text{--}604$）训练模型；第 $601\text{--}996$ 行（$t = 605\text{--}1000$）评估样本外的预报。
:::

::: {.col .fig}
@fig:ch08-rnn-lag-matrix
:::
:::
:::

::: {.slide title="用四个滞后训练线性自回归器"}
[模型与单步评估设置]{.kicker}

我们通过在小批量 SGD（$\eta = 0.01$、批量 16）上最小化单步均方误差、训练 5 个 epoch，拟合一个普通线性回归模型 $\hat{x}_t = w_1 x_{t-4} + w_2 x_{t-3} + w_3 x_{t-2} + w_4 x_{t-1} + b$：

@-sequence-training-4

@-sequence-prediction-1

::: {.d2l-note}
**单步评估协议：** 在 `onestep_preds = model(features)` 中，每个预测 $\hat{x}_t$（即使在验证区 $t > 604$）都是以数据集中四个**真实观测值** $(x_{t-4}, x_{t-3}, x_{t-2}, x_{t-1})$ 为条件的。
:::
:::

::: {.slide title="单步预报紧贴真值"}
[单步结果]{.kicker}

以每步之前四个真实测量为条件，线性模型在训练与验证划分上都干净地跟随底层正弦波：

::: {.cols .vc}
::: {.col}
- **接近最优的单步去噪：** 在整条轨迹 $t \in [5, 1000]$ 上，单步预测（品红虚线）平滑掉了 $\sigma = 0.2$ 的高斯波动，并跟随真实波形的相位。
- **在 $t = 604$ 之外的泛化：** 由于正弦波的转移动力学是平稳的，在前 600 步上拟合的线性规则，只要提供真值滞后窗口，就能无缝迁移到第 $605\text{--}1000$ 步。
:::

::: {.col .fig .big}
@!sequence-one-step-ahead-prediction-1
:::
:::
:::

::: {.slide title="多步推演：把预测喂回去"}
[自回归推演机制]{.kicker}

当真实观测在 $t = 604$ 停止后，预报 $\hat{x}_{605}, \ldots, \hat{x}_{1000}$ 就需要一次自回归**推演**：把每个预测值 $\hat{x}_{t+k}$ 代入其后所有步骤的输入窗口：

::: {.cols .vc}
::: {.col}
$$\begin{aligned}
\hat{x}_{t+1} &= f(x_{t-3}, x_{t-2}, x_{t-1}, x_t) \\
\hat{x}_{t+2} &= f(x_{t-2}, x_{t-1}, x_t, \hat{x}_{t+1}) \\
\hat{x}_{t+3} &= f(x_{t-1}, x_t, \hat{x}_{t+1}, \hat{x}_{t+2}) \\
\hat{x}_{t+4} &= f(x_t, \hat{x}_{t+1}, \hat{x}_{t+2}, \hat{x}_{t+3}) \\
\hat{x}_{t+5} &= f(\hat{x}_{t+1}, \hat{x}_{t+2}, \hat{x}_{t+3}, \hat{x}_{t+4})
\end{aligned}$$

- **自条件地平线：** 到第 $t + m + 1$ 步（$m = 4$ 时 $k = 5$），窗口里已无任何真实观测；模型完全靠自己的输出运行。
:::

::: {.col .fig}
@-sequence-prediction-2
:::
:::
:::

::: {.slide title="第 604 步之后的推演灾难性失败"}
[多步推演结果]{.kicker}

尽管单步验证误差很低，把同一个线性模型从 $t = 604$ 起在没有新观测的情况下向前推演，却完全无法重现正弦波：

::: {.cols .vc}
::: {.col}
- **不再振荡：** 从最后一个观测窗口 $(x_{601}, x_{602}, x_{603}, x_{604})$ 的水平出发，推演曲线（品红）再也不会随波形上下翻转。
- **缓慢指数衰减到不动点：** 轨迹没有以周期 $628$ 振荡，而是立刻走平，并单调地漂向一个常数渐近值，与此同时真实序列又走完了半个周期。
:::

::: {.col .fig .big}
@!sequence-prediction-3
:::
:::
:::

::: {.slide title="为什么单步 MSE 学到的是滑动平均"}
[对失败的统计诊断]{.kicker}

::: {.cols .vc}
::: {.col}
@sequence-multistep-rollout-1

- **单步 MSE 奖励噪声平均：** 权重 $w_i \approx 0.25$ 把白噪声方差削减为四分之一（$\sigma^2/4 = 0.01$），而单步相位偏差可忽略（$\sim 10^{-4}$）。
- **为什么单步 MSE 排斥真正的振荡器：** 精确的无噪递推 $x_t = 2\cos(0.01)x_{t-1} - x_{t-2}$ 会把噪声方差放大 $5\times$（$5\sigma^2 = 0.20$）。
- **不动点推演坍塌：** 一旦喂入自己的输出，滑动平均无法振荡，只能衰减向 $x^* = b / (1 - \sum w_i)$。
:::

::: {.col .fig}
@fig:ch08-rnn-averaging-vs-oscillator
:::
:::
:::

::: {.slide title="向量化的跨起点 k 步推演"}
[度量跨地平线的退化]{.kicker}

为了把预报质量度量为前瞻地平线 $k \in \{1, 4, 16, 64\}$ 的函数，`k_step_pred` 从序列中每个有效起始下标出发，同时向前推演 $k$ 步：

::: {.cols .vc}
::: {.col}
@-sequence-prediction-4

- **相位延迟与振幅衰减：** 在 $k = 1$ 和 $k = 4$ 时，预报紧贴波形；到 $k = 16$ 和 $k = 64$ 时，预报已是序列明显衰减、并延迟约 $k$ 步的副本。
:::

::: {.col .fig}
@!sequence-error-accumulation-1
:::
:::
:::

::: {.slide title="相位滞后误差随地平线 k 的解析增长"}
[定量的地平线分析]{.kicker}

由于 4 滞后滑动平均预测的近似是序列 $k$ 步之前的水平（$\hat{x}_{t+k} \approx \sin(0.01\,t)$），它的 $k$ 步 MSE 等于 1 步噪声地板（$0.05$）加上正弦波在 $k$ 步内行进距离的均方值：

$$\textrm{MSE}(k) \approx 0.05 + \frac{1}{2\pi}\int_0^{2\pi} \bigl(\sin(a + 0.01\,k) - \sin a\bigr)^2\,da = 0.05 + 1 - \cos(0.01\,k)$$

::: {.cols .vc}
::: {.col}
@sequence-error-accumulation-2
:::

::: {.col}
::: {.d2l-note .warn}
**两种截然不同的推演失效模式：**

1. **短地平线下的目标错配（此处所见）：** 平均模型*阻尼*扰动（$\sum w_i < 1$），所以误差不会爆炸；真正的原因是单步训练从未奖励学出 $k = 64$ 时所需的曲率。
2. **复合推演漂移（暴露偏差）：** 在那些*放大*扰动的模型中（例如自回归文本生成器或物理模拟器），每一步的预测误差都会改变第 $t+1$ 步的输入分布，使误差在长推演中迅速复合。
:::
:::
:::
:::

::: {.slide title="概念检验：自回归与推演动力学"}
[检验你的理解]{.kicker}

完成这三道计算，验证你对自回归分解与推演行为的掌握：

1. **链式法则对比马尔可夫分解：** 分别写出 (a) 一般链式法则与 (b) $2^\textrm{nd}$ 阶马尔可夫模型（$m = 2$）下 $P(x_1, x_2, x_3, x_4)$ 的精确四步分解。哪个因子发生了变化？
2. **滑动平均推演的精确极限：** 设一个 4 滞后线性模型的权重恰为 $w_1 = w_2 = w_3 = w_4 = 1/4$、偏置 $b = 0$，且最后 4 个观测为 $(0.2, 0.4, 0.6, 0.8)$。单步预测 $\hat{x}_{t+1}$ 是多少？无限推演收敛到哪个精确常数？
3. **噪声与曲率的权衡：** 若把噪声标准差从 $\sigma = 0.2$ 降到 $\sigma = 0$，并拟合 $m = 2$ 个滞后，线性回归会学到 $(x_{t-2}, x_{t-1})$ 上的什么权重 $(w_1, w_2)$？它的 400 步推演又会如何表现？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **(a)** $P(x_1)\,P(x_2 \mid x_1)\,P(x_3 \mid x_1, x_2)\,P(x_4 \mid x_1, x_2, x_3)$。**(b)** 只有第四个因子改变，丢掉 $x_1$ 变成 $P(x_4 \mid x_2, x_3)$。
2. **$\hat{x}_{t+1} = 0.5$**（立即反转了上升趋势）。由于在 $\hat{x}_t = \frac{1}{4}\sum_{i=1}^4 x_{t-i}$ 下 $x_{t-3} + 2x_{t-2} + 3x_{t-1} + 4\hat{x}_t$ 是守恒不变量，推演收敛到 $(1(0.2) + 2(0.4) + 3(0.6) + 4(0.8)) / 10 = 6.0 / 10 = 0.60$。
3. **精确振荡器权重：** 在 $\sigma = 0$ 时，$w_1 = -1$（作用于 $x_{t-2}$）、$w_2 = 2\cos(0.01) \approx 1.9999$（作用于 $x_{t-1}$），单步误差为零，推演中永远完美振荡。
:::
:::

::: {.slide title="小结：序列建模的核心概念"}
[本节要点]{.kicker}

| 概念 | 数学形式 | 关键性质/复杂度 | 实践陷阱 |
|---|---|---|---|
| **链式法则分解** | $P(x_{1:T}) = \prod_{t=1}^T P(x_t \mid x_{<t})$ | 对任意联合分布都精确；用 $\sum_t \log P(x_t \mid x_{<t})$ 打分 | 直接相乘 $\prod_t P(x_t \mid x_{<t})$ 在长序列上会让 `float32` 下溢 |
| **固定窗口马尔可夫 AR** | $P(x_t \mid x_{<t}) = P(x_t \mid x_{t-m:t-1})$ | 输入宽度固定为 $m$；可跨全部 $T - m$ 个窗口并行 | 对超过 $m$ 步的任何依赖完全失明 |
| **潜自回归状态** | $\mathbf{h}_t = g(\mathbf{h}_{t-1}, x_t)$，$\hat{x}_{t+1} = f(\mathbf{h}_t)$ | $O(1)$ 的状态维度 $h$ 概括无界前缀 $x_{\le t}$ | 跨 $t$ 的串行更新依赖；有损的状态瓶颈 |
| **平稳性（时间齐次）** | $P(x_t \mid x_{t-m:t-1})$ 与 $t$ 无关 | 使把所有 $t$ 的滑动窗口汇入同一数据集成为正当 | 若转移动力学随时间漂移，在分布切换下失效 |
| **单步对比 $k$ 步推演** | $\hat{x}_{t+k} = f(\hat{x}_{t+k-m}, \ldots, \hat{x}_{t+k-1})$ | 经过 $k > m$ 步后，预测器完全跑在自生成输入上 | 低单步损失会奖励局部噪声平滑而非长程动力学 |
:::

