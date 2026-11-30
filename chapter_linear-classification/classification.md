```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 度量分类器
:label:`sec_classification`

我们的 Fashion-MNIST softmax 回归模型对验证图像的分类正确率约为 $83\%$。更高的准确率一定意味着更好的分类器吗？只有当每个类别同等重要、且每种错误的代价完全相同时才成立。在真实部署中，三个常见的条件会打破这种对称性：

1. **类别不均衡：** 当所关心的正类很稀少（比如 $1\%$ 的病人患某疾病，或 $0.1\%$ 的交易是欺诈），一个永远预测多数类的无用分类器能拿到 $99\%$ 或 $99.9\%$ 的准确率，却抓不到任何一个正样本。
2. **不对称的错误代价：** 漏诊一种致命疾病（假阴性）的代价远高于安排一次复查（假阳性）。
3. **由概率驱动的决策：** 下游的决策规则直接作用于数值形式的预测概率 $\hat{\mathbf{y}}$，只有当分类器*校准*（calibrated）时这些概率才可信。

本节为这三点发展指标与诊断手段：*查准率*与*查全率*、*代价敏感的决策阈值*、*可靠性图*（reliability diagram）与*期望校准误差*（ECE），以及事后（post-hoc）的*温度缩放*。

```{.python .input #classification-the-base-classification-model}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #classification-the-base-classification-model}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #classification-the-base-classification-model}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #classification-the-base-classification-model}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 准确率的局限
:label:`subsec_beyond-accuracy`


### 类别不均衡

假设我们筛查 $100{,}000$ 人，疾病的患病率为 $1\%$（$1{,}000$ 人生病、$99{,}000$ 人健康）。一条无视所有检查结果、永远预测*健康*的平凡规则能拿到 $99\%$ 的准确率，却一个病人也查不出来。现在把它与一个真实的筛查测试对比：后者能检出 $90\%$ 的病人，同时误报 $5\%$ 的健康人：

| | 生病（阳性） | 健康（阴性） |
|:--|--:|--:|
| **预测生病** | $900$ (TP) | $4{,}950$ (FP) |
| **预测健康** | $100$ (FN) | $94{,}050$ (TN) |

在这个 $2 \times 2$ 的二元混淆矩阵中，四个格子是*真阳性*（$\textrm{TP} = 900$）、*假阳性*（$\textrm{FP} = 4{,}950$）、*假阴性*（$\textrm{FN} = 100$）与*真阴性*（$\textrm{TN} = 94{,}050$）。对角线求和得 $94{,}950 / 100{,}000 = 95\%$ 的准确率，于是裸准确率把无用的"永远健康"规则（$99\%$）排在了一个救命测试（$95\%$）前面。

为了专门评估正类上的表现，我们配对两个比值：*查全率*（recall，或*灵敏度* / *真阳性率*），即真阳性中被抓住的比例；以及*查准率*（precision，或*阳性预测值*），即阳性警报中确实为阳性的比例：

$$\textrm{recall} = \frac{\textrm{TP}}{\textrm{TP} + \textrm{FN}}, \qquad \textrm{precision} = \frac{\textrm{TP}}{\textrm{TP} + \textrm{FP}}.$$

沿第一列往下读，$\textrm{recall} = 900 / 1{,}000 = 0.90$（对比"永远健康"的 $0$）。沿第一行往右读，$\textrm{precision} = 900 / 5{,}850 \approx 0.15$：被标记的人中只有 $15\%$ 真的生病，因为庞大健康人群的 $5\%$ 误报（$4{,}950$）压过了 $900$ 个真阳性（即 :numref:`subsec_probability_hiv_app` 的贝叶斯定理效应）。在两阶段的临床筛查中，$90\%$ 查全率配 $15\%$ 查准率是理想情形：便宜的第一道测试抓住几乎每个病人，只把 $5{,}850$ 名被标记者送去决定性的复查。

让我们固定测试固有的查全率（$0.90$）与误报率（$0.05$），把患病率扫过 $\{0.1\%, 1\%, 10\%, 50\%\}$：

```{.python .input #classification-beyond-accuracy}
recall, false_alarms = 0.9, 0.05  # Properties of the test
for prevalence in [0.001, 0.01, 0.1, 0.5]:
    tp, fp = recall * prevalence, false_alarms * (1 - prevalence)
    accuracy = tp + (1 - false_alarms) * (1 - prevalence)
    print(f'{prevalence:5.1%} sick: accuracy {accuracy:.3f}, '
          f'recall {recall:.2f}, precision {tp / (tp + fp):.3f}')
```

注意哪些变了、哪些没变：查全率与误报率是*分类器自身*的性质，而查准率严重依赖*总体患病率*。

### 不对称的代价

设漏掉一个病人的代价为 $\kappa_{\textrm{FN}} = 100$，而一次误报的代价为 $\kappa_{\textrm{FP}} = 1$（判断正确的代价为 $0$）。按这些惩罚加权，"永远健康"规则的期望代价是每人 $100 \times 1{,}000 / 100{,}000 = 1.00$，而我们的筛查测试是每人 $(100 \times 100 + 1 \times 4{,}950) / 100{,}000 \approx 0.15$，低了近七倍。

更一般地，若分类器为个体估计概率 $p = P(\textrm{sick} \mid \mathbf{x})$，预测*健康*的期望代价为 $p\,\kappa_{\textrm{FN}}$，预测*生病*的期望代价为 $(1 - p)\,\kappa_{\textrm{FP}}$。只要

$$p \, \kappa_\textrm{FN} > (1 - p)\, \kappa_\textrm{FP}, \quad \textrm{that is,} \quad p > \frac{\kappa_\textrm{FP}}{\kappa_\textrm{FP} + \kappa_\textrm{FN}},$$
:eqlabel:`eq_cost-threshold`

预测*生病*就最小化期望代价。代价相等（$\kappa_{\textrm{FN}} = \kappa_{\textrm{FP}}$）时恢复熟悉的 $1/2$ 阈值（argmax 分类）。而取 $\kappa_{\textrm{FN}} = 100$、$\kappa_{\textrm{FP}} = 1$ 时，最优阈值降到 $1/101 \approx 0.01$：哪怕只有 $2\%$ 的预测风险，也值得标记该病人。调低阈值以牺牲查准率为代价提高查全率（当代价未指明时，实践者常用查准率与查全率的调和平均——*F1 分数* $= 2\,\textrm{precision}\cdot\textrm{recall}/(\textrm{precision} + \textrm{recall})$——来概括这一权衡，或通过 ROC 与查准率—查全率曲线扫描所有阈值；见练习 :exref:`ex_classification-roc-curves` 与 :exref:`ex_classification-auc-ranking-probability`）。

## 校准

### 可靠性图

像 :eqref:`eq_cost-threshold` 这样的代价敏感决策规则直接作用于 $p$ 的数值，这意味着它们依赖分类器*经过校准*：在分类器给出置信度 $\hat{p} \approx 0.80$ 的所有样本中，应当大约有 $80\%$ 确实正确。

在 $q$ 分类问题中，我们这样检查最高类校准：记录每个验证预测的*置信度* $\hat{p}^{(i)} = \max_j \hat{y}^{(i)}_j$ 与正确性指示 $c^{(i)} = \mathbf{1}(\operatorname{argmax}_j \hat{y}^{(i)}_j = y^{(i)})$，把样本分进等宽的置信度区间 $[0, 0.1), [0.1, 0.2), \ldots, [0.9, 1.0]$，再把每个区间的平均置信度 $\bar{p}_b$ 与其经验准确率 $a_b$ 比较。把 $a_b$ 对 $\bar{p}_b$ 作图即得*可靠性图*（完美校准的模型落在对角线 $a_b = \bar{p}_b$ 上），两者的样本加权平均差距定义为*期望校准误差*（expected calibration error，ECE）：

$$\textrm{ECE} = \sum_b \frac{n_b}{n} \left| a_b - \bar{p}_b \right|.$$

让我们在 Fashion-MNIST 上训练简洁版 `SoftmaxRegression` 模型，收集其验证 logits `O` 与标签 `y`，并计算其逐区间的可靠性统计量、ECE 与可靠性图：

```{.python .input #classification-calibration-1}
data = d2l.FashionMNIST(batch_size=256)
model = d2l.SoftmaxRegression(num_outputs=10, lr=0.1)
trainer = d2l.Trainer(max_epochs=10)
trainer.board.display = False
trainer.fit(model, data)
O, y = [], []
for X, Y in data.val_dataloader():
    O.append(d2l.numpy(model(X)))
    y.append(d2l.numpy(Y))
O, y = np.concatenate(O), np.concatenate(y)
print(f'validation accuracy {(O.argmax(axis=1) == y).mean():.3f}')
```

为了计算每个预测的置信度，我们在 NumPy 中对 logits 施加数值平移版的 softmax（:numref:`sec_softmax_scratch`），并逐行取最大概率。

```{.python .input #classification-calibration-2}
def softmax(O):
    """Row-wise softmax of a NumPy array of logits."""
    E = np.exp(O - O.max(axis=1, keepdims=True))
    return E / E.sum(axis=1, keepdims=True)

conf = softmax(O).max(axis=1)  # Confidence of each prediction
correct = (O.argmax(axis=1) == y).astype(float)
```

接下来，`reliability(conf, correct, num_bins=10)` 用 `np.bincount` 把验证预测分进十个等宽的置信度区间，返回逐区间的样本数 `n`、平均置信度 `mean_conf`、经验准确率 `acc` 以及样本加权的 `ece`：

```{.python .input #softmax-regression-concise-calibration-2}
def reliability(conf, correct, num_bins=10):
    """Count, mean confidence, and accuracy per confidence bin; the ECE."""
    bins = np.minimum((conf * num_bins).astype(int), num_bins - 1)
    n = np.bincount(bins, minlength=num_bins)
    mean_conf = np.bincount(bins, conf, num_bins) / np.maximum(n, 1)
    acc = np.bincount(bins, correct, num_bins) / np.maximum(n, 1)
    return n, mean_conf, acc, np.sum(n * np.abs(acc - mean_conf)) / len(conf)

n, mean_conf, acc, ece = reliability(conf, correct)
for b in np.flatnonzero(n):
    print(f'confidence {b / 10:.1f} to {(b + 1) / 10:.1f}: {n[b]:4d} '
          f'predictions, mean {mean_conf[b]:.3f}, accuracy {acc[b]:.3f}')
print(f'ECE: {ece:.3f}')
```

只保留样本数至少 $100$ 的高度数区间（`used = n >= 100`），免得噪声大的小样本比值扭曲曲线，再把 `acc[used]` 对 `mean_conf[used]` 作图，并排画出理想的 $y = x$ 对角线：

```{.python .input #softmax-regression-concise-calibration-3}
used = n >= 100  # Fewer predictions give too noisy an accuracy
d2l.plot([mean_conf[used], [0, 1]], [acc[used], [0, 1]], 'mean confidence',
         'accuracy', legend=['softmax regression', 'calibrated'],
         fmts=('o-', 'k:'), figsize=(3.5, 3.5))
```

在所有高度数区间（$n_b \geq 100$）中，经验准确率与平均置信度的差距在八个百分点以内，并且略*高于*对角线（平均置信度约 $81\%$ 对准确率约 $83\%$，ECE 低于 $0.03$）。与经常变得严重过度自信的深度过参数化网络不同，Fashion-MNIST 上的浅层 softmax 回归已经校准得很好（略微信心不足）。

### 温度缩放

当可靠性图揭示出校准失配时，*温度缩放*（temperature scaling）:cite:`Guo.Pleiss.Sun.Weinberger.2017` 提供一个单参数的事后修正：固定训练好的权重，把 logits 除以标量温度 $T > 0$（:numref:`sec_softmax`），再拟合 $T$ 以最小化留出验证切分上的交叉熵。由于除以 $T > 0$ 保持 logit 的次序，温度缩放从不改变任何一个类别预测、也不改变准确率；它只重新缩放置信度（$T > 1$ 抑制过度自信；$T < 1$ 加剧信心不足）。让我们在 Fashion-MNIST 验证集的前一半上拟合 $T$，再在后一半上检查 ECE：

```{.python .input #classification-temperature-scaling}
def nll(O, y, T):
    """Mean cross-entropy of softmax(O / T), computed from the logits."""
    Z = O / T
    m = Z.max(axis=1)
    lse = m + np.log(np.exp(Z - m[:, None]).sum(axis=1))
    return np.mean(lse - Z[np.arange(len(y)), y])

half = len(y) // 2
Ts = np.linspace(0.5, 2, 151)
T = Ts[np.argmin([nll(O[:half], y[:half], t) for t in Ts])]
ece = lambda Z: reliability(softmax(Z).max(axis=1), correct[half:])[3]
print(f'T = {T:.2f}; ECE on the second half: {ece(O[half:]):.3f} before, '
      f'{ece(O[half:] / T):.3f} after scaling')
```

与我们略微信心不足的可靠性曲线一致，拟合出的温度略低于 $1$（$T \approx 0.9$），本已很小的 ECE 基本保持不变。

## 小结

只有当类别均衡且所有错误代价相同时，裸准确率才是合格的品质因数。当正样本稀少时，真阴性主导总体准确率，因此要把正类检测拆成*查全率*（$\textrm{TP}/(\textrm{TP}+\textrm{FN})$，分类器的固有性质）与*查准率*（$\textrm{TP}/(\textrm{TP}+\textrm{FP})$，经贝叶斯定理随总体患病率伸缩）。当假阴性与假阳性的代价 $\kappa_{\textrm{FN}}$、$\kappa_{\textrm{FP}}$ 不同时，只要 $p > \kappa_{\textrm{FP}}/(\kappa_{\textrm{FP}} + \kappa_{\textrm{FN}})$ 就预测为正，可最小化期望代价；这条规则依赖预测概率经过校准。可靠性图与期望校准误差审查这种一致性；在留出数据上拟合一个事后温度 $T > 0$，即可重新缩放置信度而不改变准确率。

## 练习

1. **最优决策与弃权。** 在多分类问题中，设 $\kappa_{ij}$ 为真类是 $j$ 时预测类别 $i$ 的代价，$p(j \mid x)$ 为给定输入 $x$ 时类别 $j$ 的概率。
    1. 用代价与 $p(j \mid x)$ 写出预测 $i$ 的期望代价，并陈述选出最优 $i$ 的规则。核对它在两类时退化为 :eqref:`eq_cost-threshold`。
    1. 设猜对的代价为 $0$、猜错的代价为 $\lambda_s$，并允许分类器*弃权*而不猜，代价固定为 $\lambda_r < \lambda_s$。推导最高类概率的阈值：高于它时猜优于弃权。
    1. 在医学诊断中，把不确定的病例交给专科医生相对误诊要便宜得多，比如 $\lambda_r/\lambda_s = 0.05$。计算该阈值，并说明分类器对一个 $0.9$ 置信度的预测该怎么做。再描述一种情形：报告完整的分布 $p(y \mid x)$ 比猜或弃权都更有助于医生。

    *改编自 Kevin Murphy，
    [Probabilistic Machine Learning: An Introduction](https://probml.github.io/pml-book/book1.html)，习题 5.1。*

1. **类别加权损失。** 在 :numref:`subsec_beyond-accuracy` 的筛查例子里，漏掉一个病人的代价远高于一次误报。给每个类别 $j$ 赋权重 $w_j > 0$，在类别加权平均损失上训练 $f$：

   $$\frac{1}{n} \sum_{i=1}^n w_{y^{(i)}}\, l\big(f(\mathbf{x}^{(i)}), y^{(i)}\big),$$

   其中 $l$ 是交叉熵损失、$y^{(i)}$ 是样本 $i$ 的类别，于是类别 $j$ 的每个样本都算 $w_j$ 次。
    1. 设训练样本按类先验 $p(y)$ 与类条件密度 $p(\mathbf{x} \mid y)$ 抽取。证明期望的类别加权损失正比于在"类条件不变、类先验正比于 $w_y\, p(y)$"的分布下期望的无加权损失。指出对训练数据（而非损失）做什么改动会有同样效果。
    1. 固定一个输入 $\mathbf{x}$，其类别概率为 $p(j \mid \mathbf{x})$，设模型可以输出任意分布 $\hat{\mathbf{y}}$。证明期望加权损失
       $$-\sum_j w_j\, p(j \mid \mathbf{x}) \log \hat{y}_j$$
       在 $\hat{y}_j \propto w_j\, p(j \mid \mathbf{x})$ 时最小。
    1. 对健康与生病两类，求出 $\hat{\mathbf{y}}$ 的 $\arg\max$ 为"生病"时 $p(\textrm{sick} \mid \mathbf{x})$ 的阈值，并选权重使该阈值等于 :eqref:`eq_cost-threshold` 的阈值。解释为什么选 $w_\textrm{sick} > w_\textrm{healthy}$ 会提高查全率，以及它对假阳性数量有何影响。
1. **校准与有用性。** 一个十分类问题在每个类别上的样本数相同。
    1. 某分类器忽略输入，对每个类别都输出概率 $0.1$，平局时随机选。证明它是校准的，并计算其准确率。
    1. 另一个分类器在 95% 的样本上正确，且总是报告置信度 $1$。画出其可靠性图并计算其期望校准误差。
    1. 解释为什么校准与准确率度量的是不同的东西，以及当决策使用阈值 :eqref:`eq_cost-threshold` 时为什么两者都不能替代对方。
1. [code] **ROC 曲线。** 输出正类分数 $s \in (0, 1)$ 的二元分类器可以在任意 $\tau \in [0, 1]$ 上设阈值，而不仅限于 $\frac{1}{2}$：只要 $s > \tau$ 就预测为正。*受试者工作特征*（ROC）曲线把真阳性率（查全率）对假阳性率 $\textrm{FP}/(\textrm{FP}+\textrm{TN})$ 作图，$\tau$ 从 $1$ 扫到 $0$。模拟 $1000$ 个正样本与 $1000$ 个负样本，分数 $s = \sigma(z)$，其中 $\sigma(z) = 1/(1 + \exp(-z))$ 是 sigmoid，正样本 $z \sim \mathcal{N}(\mu, 1)$，负样本 $z \sim \mathcal{N}(0, 1)$。
    1. 对 $\mu \in \{0, 1, 2\}$ 计算并绘制 ROC 曲线，指出端点 $\tau = 1$ 与 $\tau = 0$ 给出图上的哪些点。
    1. 证明分数与标签无关的分类器在期望中描出对角线。
    1. 对 $\mu = 2$，绘制*查准率—查全率曲线*：$\tau$ 扫过时的查准率对查全率，一次用相等的正负样本数，一次让正样本只占 1%（保留 1000 个负样本、抽 10 个正样本，或重新加权）。解释为什么 ROC 曲线不随患病率变化而查准率—查全率曲线会下降，以及哪一个更能描述本节的筛查测试。
   :exlabel:`ex_classification-roc-curves`
1. [code] **AUC 即排序概率。** ● 本题使用练习 :exref:`ex_classification-roc-curves` 的 ROC 曲线与模拟分数。
    1. 证明当没有两个分数并列时，ROC 曲线下的面积等于"随机选一个正样本的分数高于随机选的一个负样本"的概率，这使它成为排序质量的无阈值概要。
    1. 对模拟分数以闭式计算该概率，并与每条曲线的梯形面积比较。
    1. 把 ROC 曲线与 AUC 应用于训练好的 softmax 回归在两类 $a$、$b$ 验证图像上的表现，$a$ 为正类、分数 $s = \sigma(o_a - o_b)$（两 logit 之差的 sigmoid）：运动鞋对凉鞋，以及衬衫对 T 恤。把两个 AUC 的大小关系与 :numref:`sec_softmax_scratch` 中相同类别对的混淆矩阵 $\mathbf{C}$ 的对应项比较，并解释为什么这两种诊断不必一致。
   :exlabel:`ex_classification-auc-ranking-probability`

1. [code] **温度缩放。** 正文在验证图像的前一半上拟合 $T$。
    1. 画出后一半在缩放前后的可靠性图，并证明准确率不变。
    1. 改为在训练图像上拟合 $T$，与正文的 $T$ 比较。解释为什么拟合应使用模型没有训练过的数据。
    1. 用 5、10、20 个区间计算未缩放模型的期望校准误差。该数值对分箱的依赖有多大？

:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/6808)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/6809)
:end_tab:

:begin_tab:`tensorflow`
[Discussions](https://d2l.discourse.group/t/6810)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/17981)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §3.4]{.kicker}

度量分类器：查准率、查全率、代价与校准<br>**类别不均衡 · 查全率与查准率 · 贝叶斯患病率效应 · 代价敏感阈值 · 可靠性图 · ECE · 温度缩放**
:::
:::

::: {.slide title="何时更高的准确率反而意味着更差的分类器"}
[裸准确率的局限]{.kicker}

::: {.cols .vc}
::: {.col}
我们的 Fashion-MNIST 分类器在 $10$ 个均衡类别、每种错误代价相同的设定下达到约 $83\%$ 的准确率。三个条件会打破这种对称性：

- **严重的类别不均衡：** 在 $1\%$ 患病率下，永远预测*健康*拿到 $99\%$ 准确率，却检出**零**个阳性病例。
- **不对称的错误代价：** 漏诊疾病（$\mathrm{FN}$）远贵于安排一次确认检查（$\mathrm{FP}$）。
- **概率驱动的决策：** 阈值规则直接作用于 $\hat{p} = P(y \mid \mathbf{x})$，要求预测置信度匹配经验准确率（*校准*）。
:::

::: {.col .fig .big}
@fig:ch03-cls-accuracy-limits
:::
:::
:::

::: {.slide title="类别不均衡下的二元混淆矩阵"}
[1% 患病率基准]{.kicker}

::: {.cols .vc}
::: {.col}
在 $1\%$ 患病率下筛查 $100{,}000$ 人（$1{,}000$ 人生病、$99{,}000$ 人健康），测试检出 $90\%$ 的病人（$\mathrm{TP}=900, \mathrm{FN}=100$）、误报 $5\%$ 的健康人（$\mathrm{FP}=4{,}950, \mathrm{TN}=94{,}050$）：

- **准确率悖论：** 对角线求和得 $(900 + 94{,}050) / 100{,}000 = 94.95\%$，于是裸准确率把无用的*"永远健康"*规则（$99.0\%$）排在了一个能抓住 $90\%$ 病人的测试前面。
- **准确率为何失效：** 真阴性（$\mathrm{TN} = 94{,}050$）淹没了分母，而 $1{,}000$ 个病人至多贡献 $1\%$。
:::

::: {.col .fig .big}
@fig:ch03-cls-imbalance-matrix
:::
:::
:::

::: {.slide title="孤立正类检测：查全率与查准率"}
[列比值 vs. 行比值]{.kicker}

::: {.cols .vc}
::: {.col}
为了在不被 $\mathrm{TN}$ 淹没的情况下评估正类检测，我们配对两个互补的比值：

$$\mathrm{recall} = \frac{\mathrm{TP}}{\mathrm{TP} + \mathrm{FN}}, \qquad \mathrm{precision} = \frac{\mathrm{TP}}{\mathrm{TP} + \mathrm{FP}}$$

- **查全率（$900/1{,}000 = 0.90$）：** 真正的病人中被抓住的比例（对比*"永远健康"*的 $0.00$）。
- **查准率（$900/5{,}850 \approx 0.154$）：** 阳性警报中真正生病的比例——只把总体的 $5.85\%$ 送去确认检查。
:::

::: {.col .fig}
@fig:ch03-cls-recall-vs-precision
:::
:::
:::

::: {.slide title="查准率如何随总体患病率伸缩"}
[分类器评估中的贝叶斯定理]{.kicker}

固定固有的查全率（$0.90$）与误报率（$\mathrm{FPR} = 0.05$），把患病率 $\pi = P(\text{sick})$ 扫过各值：

@classification-beyond-accuracy
:::

::: {.slide title="经贝叶斯法则，查准率依赖患病率"}
[分类器评估中的贝叶斯定理]{.kicker}

::: {.cols .vc}
::: {.col}
- **固有 vs. 随患病率：** 查全率与 $\mathrm{FPR}$ 属于*分类器自身*，而查准率
  $$P(\text{sick} \mid \text{flagged}) = \frac{\text{recall}\cdot\pi}{\text{recall}\cdot\pi + \mathrm{FPR}\cdot(1-\pi)}$$
  经贝叶斯法则随总体患病率 $\pi$ 伸缩。
:::

::: {.col .fig}
@fig:ch03-cls-prevalence-bayes
:::
:::
:::

::: {.slide title="不对称的错误代价与期望风险"}
[代价敏感的评估]{.kicker}

::: {.cols .vc}
::: {.col}
当假阴性与假阳性的惩罚 $\kappa_{\mathrm{FN}}$、$\kappa_{\mathrm{FP}}$ 不同时，我们用**每人的期望代价**评估分类器：

$$\text{Expected Cost} = \frac{\kappa_{\mathrm{FN}}\cdot\mathrm{FN} + \kappa_{\mathrm{FP}}\cdot\mathrm{FP}}{n}$$

- **数值对比（$\kappa_{\mathrm{FN}} = 100,\; \kappa_{\mathrm{FP}} = 1$）：**
  - *"永远健康"*（$\mathrm{FN} = 1{,}000,\; \mathrm{FP} = 0$）：每人 $1.00$。
  - *筛查测试*（$\mathrm{FN} = 100,\; \mathrm{FP} = 4{,}950$）：每人 $0.1495$，准确率虽低 $4$ 个百分点，**代价却低 $6.7\times$**。
:::

::: {.col .fig}
@fig:ch03-cls-asymmetric-cost
:::
:::
:::

::: {.slide title="推导贝叶斯最优的决策阈值"}
[从概率到最优动作]{.kicker}

::: {.cols .vc}
::: {.col}
给定校准的概率 $p = P(\text{sick} \mid \mathbf{x})$，预测*健康*的期望代价为 $p\,\kappa_{\mathrm{FN}}$，预测*生病*的期望代价为 $(1 - p)\,\kappa_{\mathrm{FP}}$：

$$p\,\kappa_{\mathrm{FN}} > (1 - p)\,\kappa_{\mathrm{FP}} \quad \Longleftrightarrow \quad p > \tau^* = \frac{\kappa_{\mathrm{FP}}}{\kappa_{\mathrm{FP}} + \kappa_{\mathrm{FN}}}$$

- **代价相等（$\kappa_{\mathrm{FN}} = \kappa_{\mathrm{FP}}$）：** 恢复标准的 $\tau^* = 1/2$（$\operatorname{argmax}$）。
- **100:1 的代价比：** 阈值降到 $\tau^* = 1/101 \approx 0.01$，哪怕 $2\%$ 的预测风险也值得标记。
:::

::: {.col .fig}
@fig:ch03-cls-cost-threshold
:::
:::
:::

::: {.slide title="阈值权衡：查准率、查全率、F1 与 ROC"}
[扫描决策阈值]{.kicker}

::: {.cols .vc}
::: {.col}
变动决策阈值 $\tau \in [0, 1]$，是查全率与查准率、误报之间的直接交换：

- **调低 $\tau$（$\tau \downarrow$）：** 单调地**提高查全率**（$\mathrm{TP} \uparrow$），同时**降低查准率**（$\mathrm{FP} \uparrow$）。
- **F1 分数：** 调和平均 $\mathrm{F1} = \frac{2\,\mathrm{precision}\cdot\mathrm{recall}}{\mathrm{precision} + \mathrm{recall}}$，只要查准率或查全率有一方小，它就小。
- **无阈值曲线：** **ROC**（$\mathrm{TPR}$ 对 $\mathrm{FPR}$，AUC 不随患病率变化）与**查准率—查全率**（在 $1\%$ 不均衡下信息量大得多）。
:::

::: {.col .fig .big}
@fig:ch03-cls-threshold-sweep
:::
:::
:::

::: {.slide title="分类器'校准'是什么意思？"}
[可信的概率估计]{.kicker}

::: {.cols .vc}
::: {.col}
对 $q$ 分类器，定义每个预测的**置信度**与**正确性**：

$$\hat{p}^{(i)} = \max_{j} \hat{y}^{(i)}_j, \qquad c^{(i)} = \mathbf{1}\!\Big(\operatorname*{argmax}_j \hat{y}^{(i)}_j = y^{(i)}\Big)$$

- **最高类校准：** 在模型报告置信度 $\hat{p} \approx \alpha$ 的样本中，经验准确率满足 $P(c = 1 \mid \hat{p} = \alpha) = \alpha$。
- **与准确率正交：** 在 $10$ 个均衡类别上输出均匀分布 $(0.1, \ldots, 0.1)$ 是完美校准的（$0.10$ 置信度配 $10\%$ 准确率），却毫无信息量。
:::

::: {.col .fig}
@fig:ch03-cls-calibration-meaning
:::
:::
:::

::: {.slide title="可靠性区间与期望校准误差（ECE）"}
[量化校准失配]{.kicker}

::: {.cols .vc}
::: {.col}
把 $[0, 1]$ 分成 $B = 10$ 个置信度区间 $I_b = [\frac{b-1}{B}, \frac{b}{B})$，把每个区间的平均置信度 $\bar{p}_b$ 与经验准确率 $a_b$ 比较：

$$\mathrm{ECE} = \sum_{b=1}^B \frac{n_b}{n}\,\big|a_b - \bar{p}_b\big|$$

- **空置的低区间：** 由抽屉原理，$\max_j \hat{y}_j \ge 1/10$，故区间 $[0, 0.1)$ 恒有 $n_1 = 0$。
:::

::: {.col .fig}
@fig:ch03-cls-ece-bins
:::
:::
:::

::: {.slide title="计算可靠性区间与 ECE"}
[量化校准失配]{.kicker}

@-classification-calibration-1

@classification-calibration-2
:::

::: {.slide title="审计 softmax 回归的校准"}
[Fashion-MNIST 上的逐区间可靠性表]{.kicker}

对 $10{,}000$ 条 Fashion-MNIST 验证预测计算 `reliability(conf, correct)`：

@-softmax-regression-concise-calibration-2
:::

::: {.slide title="读懂逐区间的可靠性表"}
[Fashion-MNIST 上的逐区间可靠性表]{.kicker}

@!softmax-regression-concise-calibration-2

- **解读区间计数：** 从区间 $[0.4, 0.5)$ 到 $[0.9, 1.0]$（约 $97\%$ 的预测），经验准确率与平均置信度的差距在约 $6$ 个百分点内，整体 $\mathrm{ECE} < 0.03$。
:::

::: {.slide title="可视化可靠性图"}
[过度自信 vs. 信心不足]{.kicker}

::: {.cols .vc}
::: {.col}
- **可靠性图：** 对所有 $n_b \ge 100$ 的区间把 $a_b$ 对 $\bar{p}_b$ 作图。
- **对角参考（$a_b = \bar{p}_b$）：** 完美校准的分类器落在虚线对角线上。
- **对角线上方 vs. 下方：** 点*高于*对角线表示模型**信心不足**（$a_b > \bar{p}_b$）；点*低于*对角线表示模型**过度自信**（$a_b < \bar{p}_b$）。
- **浅层 vs. 深层网络：** 我们的线性模型略高于对角线（置信度 $\approx 81\%$ 对准确率 $\approx 83\%$）；深度网络通常远低于对角线（需要 $T > 1$）。
:::

::: {.col .fig}
@!softmax-regression-concise-calibration-3
:::
:::
:::

::: {.slide title="经温度缩放的事后重新校准"}
[单参数的凸校准修正]{.kicker}

::: {.cols .vc}
::: {.col}
**温度缩放**（Guo et al., 2017）冻结训练好的权重，在留出的验证切分上拟合单个标量 $T > 0$，最小化 $\mathrm{softmax}(\mathbf{o} / T)$ 的验证 NLL。

- **为何用留出数据且准确率零损失：** 在验证数据上拟合 $T$ 反映的是泛化的间隔；由于 $T > 0$ 保持 logit 排序，每个类别预测与总体准确率都**100% 不变**。
:::

::: {.col .fig}
@fig:ch03-cls-temp-recalibration
:::
:::
:::

::: {.slide title="在留出数据上拟合温度"}
[单参数的凸校准修正]{.kicker}

@classification-temperature-scaling
:::

::: {.slide title="概念自查：筛查查准率、弃权选项与 ECE"}
[概念自查]{.kicker}

推演这三道诊断与决策题：

1. **更干净的筛查测试：** 在 $1\%$ 患病率的疾病例子中（$1{,}000$ 生病、$99{,}000$ 健康），设升级后的测试保持 $90\%$ 查全率（$\mathrm{TP} = 900$），同时把对健康人的误报从 $5\%$ 降到 $1\%$。它的新准确率与查准率是多少？准确率能超过*"永远健康"*（$99.0\%$）吗？
2. **弃权 / 转诊专科（练习 1）：** 设正确诊断代价 $0$、误诊代价 $\lambda_s = 100$、把不确定病例转给人类专科医生的代价 $\lambda_r = 5$。最高类置信度 $\hat{p}$ 高于多少时，自动分类器应当下诊断而非弃权？
3. **温度移动：** 若把我们这个略微信心不足的 Fashion-MNIST 模型的所有 logits 除以 $T = 2$，其验证准确率与 ECE 会怎样？

::: {.d2l-note .fragment .fade-up}
**答案：** **(1)** $\mathrm{FP} = 0.01 \times 99{,}000 = 990$、$\mathrm{TN} = 98{,}010$，准确率 $(900 + 98{,}010)/100{,}000 = 98.91\%$（仍低于 $99.0\%$），而查准率从 $15.4\%$ 跳到 $900 / (900 + 990) \approx 47.6\%$。**(2)** 猜的期望错误代价为 $(1 - \hat{p})\lambda_s$；当 $(1 - \hat{p})\lambda_s < \lambda_r$ $\iff$ $\hat{p} > 1 - \lambda_r/\lambda_s = 1 - 5/100 = 0.95$ 时，猜优于弃权。**(3)** 准确率不变（logit 次序保持），而 $T = 2$ 把置信度进一步压向 $0.10$，加重信心不足、抬高 ECE。
:::
:::

::: {.slide title="小结：指标、决策与校准"}
[本节小结]{.kicker}

| 诊断 / 工具 | 数学定义 | 解决什么 |
|:--|:--|:--|
| **查全率（灵敏度 / TPR）** | $\mathrm{TP} / (\mathrm{TP} + \mathrm{FN}) = P(\hat{y}=1 \mid y=1)$ | 抓住的真阳性比例；对类别患病率不变 |
| **查准率（PPV）** | $\mathrm{TP} / (\mathrm{TP} + \mathrm{FP}) = P(y=1 \mid \hat{y}=1)$ | 阳性警报中真为阳性的比例；经贝叶斯法则随患病率伸缩 |
| **贝叶斯代价阈值** | 当且仅当 $p > \frac{\kappa_{\mathrm{FP}}}{\kappa_{\mathrm{FP}} + \kappa_{\mathrm{FN}}}$ 预测为正 | 最小化期望的不对称代价（$\kappa_{\mathrm{FN}}=100, \kappa_{\mathrm{FP}}=1$ $\implies$ $\tau^* = 1/101$） |
| **可靠性图与 ECE** | $\mathrm{ECE} = \sum_{b=1}^B \frac{n_b}{n}\big|a_b - \bar{p}_b\big|$ | 审计预测置信度 $\bar{p}_b$ 是否匹配区间的经验准确率 $a_b$ |
| **温度缩放** | $\hat{\mathbf{y}}(T) = \mathrm{softmax}(\mathbf{o}/T),\; T^* = \operatorname{argmin}_T \mathrm{NLL}_{\mathrm{val}}(T)$ | 留出数据上的 1 维凸事后重校准；从不改变准确率 |
:::
