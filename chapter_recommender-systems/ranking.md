# 推荐系统中的个性化排序

显式评分模型只从有记录分数的用户--物品对中学习。隐式反馈数据则带来一个
不同的问题。一次被观测到的点击或购买是交互的证据，但一个未被观测到的对
可能代表不喜欢、缺乏曝光，或者一次未来的交互。因此更稳妥的做法是把这类
对称为*未观测物品*，而不是负例。把它们当作负例采样的训练过程是在做出一个
显式的建模假设。

排序目标函数在比较的单位上各不相同。**逐点（pointwise）**目标一次拟合一个
用户--物品分数或标签。**成对（pairwise）**目标要求对给定用户而言，被观测到的
物品比一个采样的未观测物品获得更高的分数。**列表（listwise）**目标作用于
候选列表，并可能近似某种排序指标，例如归一化折损累计增益（NDCG）。成对
目标与局部排序约束直接对应，且比大多数列表级替代方案更廉价，但它们本身
并不能判定哪些未观测物品是真正的负例。本节将展开贝叶斯个性化排序（BPR）
与 hinge 目标函数。

## 贝叶斯个性化排序损失及其实现

贝叶斯个性化排序（BPR）
:cite:`Rendle.Freudenthaler.Gantner.ea.2009` 从一个最大后验模型导出成对
目标函数。一个训练三元组 $(u,i,j)$ 断言用户 $u$ 偏好被观测到的物品 $i$
甚于采样的未观测物品 $j$。

令 $D$ 表示这类三元组的集合。后验分解为一个成对似然与一个参数先验的乘积，

$$
p(\Theta \mid >_u )  \propto  p(>_u \mid \Theta) p(\Theta)
$$

这里 $\Theta$ 包含推荐系统的参数，$>_u$ 表示用户 $u$ 的潜在排序。对每个被
观测到的排序约束使用 logistic 似然，则对数后验为

$$
\begin{aligned}
\textrm{BPR-OPT} : &= \ln p(\Theta \mid >_u) \\
         & \propto \ln p(>_u \mid \Theta) p(\Theta) \\
         &= \ln \prod_{(u, i, j) \in D} \sigma(\hat{y}_{ui} - \hat{y}_{uj}) p(\Theta) \\
         &= \sum_{(u, i, j) \in D} \ln \sigma(\hat{y}_{ui} - \hat{y}_{uj}) + \ln p(\Theta) \\
         &= \sum_{(u, i, j) \in D} \ln \sigma(\hat{y}_{ui} - \hat{y}_{uj}) - \lambda_\Theta \|\Theta \|^2
\end{aligned}
$$


这里 $I_u^+$ 是被观测到的正例物品集合，$I$ 是物品目录，$j$ 从
$I\setminus I_u^+$ 中采样。分数 $\hat y_{ui}$ 与 $\hat y_{uj}$ 来自任意可微的
推荐模型。我们采用均值为零的各向同性高斯先验，其精度为 $2\lambda_\Theta$，
等价于 $p(\Theta)\propto\exp(-\lambda_\Theta\|\Theta\|^2)$。如果
$\lambda_\Theta$ 表示的却是先验方差，那么正则化系数将是它的倒数，最多相差
一个因子 $1/2$。

![BPR 针对同一用户 $u$，将被观测到的物品 $i$ 与一个采样的未观测物品 $j$ 进行比较。分数差 $\hat y_{ui}-\hat y_{uj}$ 进入 logistic 成对损失；这一比较是一种采样假设，而不是对 $j$ 的已观测的 dislikes。](../img/rec-ranking.svg)

:begin_tab:`mxnet`
我们将实现基类 `mxnet.gluon.loss.Loss` 并重写 `forward` 方法来构造贝叶斯个性化排序损失。先导入 Loss 类和 np 模块。
:end_tab:

:begin_tab:`pytorch`
我们将继承 `nn.Module`，并在其 `forward` 方法中实现 BPR 损失。
:end_tab:

```{.python .input #ranking-bayesian-personalized-ranking-loss-and-its-implementation-1  n=5}
#@tab mxnet
from mxnet import gluon, np, npx
npx.set_np()
```

```{.python .input #ranking-bayesian-personalized-ranking-loss-and-its-implementation-1  n=5}
#@tab pytorch
import torch
from torch import nn
```

BPR 损失的实现如下。

```{.python .input #ranking-bayesian-personalized-ranking-loss-and-its-implementation-2  n=2}
#@tab mxnet
#@save
class BPRLoss(gluon.loss.Loss):
    def __init__(self, weight=None, batch_axis=0, **kwargs):
        super(BPRLoss, self).__init__(weight=None, batch_axis=0, **kwargs)

    def forward(self, positive, negative):
        distances = positive - negative
        loss = - np.sum(np.log(npx.sigmoid(distances)), 0, keepdims=True)
        return loss
```

```{.python .input #ranking-bayesian-personalized-ranking-loss-and-its-implementation-2  n=2}
#@tab pytorch
#@save
class BPRLoss(nn.Module):
    def __init__(self):
        super(BPRLoss, self).__init__()

    def forward(self, positive, negative):
        distances = positive - negative
        loss = -torch.sum(torch.log(torch.sigmoid(distances)), dim=0,
                          keepdim=True)
        return loss
```

## Hinge 损失及其实现

用于排序的 hinge 损失与 SVM 等分类器中常用的标准 hinge 损失形式不同。推荐系统中用于排序的损失具有如下形式。

$$
 \sum_{(u, i, j) \in D} \max( m - \hat{y}_{ui} + \hat{y}_{uj}, 0)
$$

其中 $m>0$ 是要求的分数间隔（margin）。对每个采样的三元组而言，一旦被观测
物品的分数比采样的未观测物品的分数高出至少 $m$，损失即为零。与 BPR 一样，
这是由采样过程诱导的约束，并不是未观测物品不被喜欢的证据。

```{.python .input #ranking-hinge-loss-and-its-implementation  n=3}
#@tab mxnet
#@save
class HingeLossbRec(gluon.loss.Loss):
    def __init__(self, weight=None, batch_axis=0, **kwargs):
        super(HingeLossbRec, self).__init__(weight=None, batch_axis=0,
                                            **kwargs)

    def forward(self, positive, negative, margin=1):
        distances = positive - negative
        loss = np.sum(np.maximum(- distances + margin, 0))
        return loss
```

```{.python .input #ranking-hinge-loss-and-its-implementation  n=3}
#@tab pytorch
#@save
class HingeLossbRec(nn.Module):
    def __init__(self):
        super(HingeLossbRec, self).__init__()

    def forward(self, positive, negative, margin=1):
        distances = positive - negative
        loss = torch.sum(torch.clamp(-distances + margin, min=0))
        return loss
```

两种损失表达的是同一个排序目标，但它们的梯度不同。BPR 是光滑的，并且会持续
奖励更大的分数差距；hinge 损失具有固定间隔，一旦间隔得到满足，梯度即为零。

## 小结

- 逐点、成对与列表级目标比较的单位各不相同：单个物品、一个有序对，或一个
  候选列表。
- BPR 损失与 hinge 损失以不同的梯度行为编码成对排序约束。二者都不会把未
  观测物品变成经过验证的负例。

## 练习

1. 对分数差 $d=\hat y_{ui}-\hat y_{uj}$ 求 BPR 损失与 hinge 损失的导数。
   比较它们在 $d\to-\infty$、$d=0$ 以及 hinge 间隔满足之后的梯度。
2. `BPRLoss` 对 sigmoid 取对数。在 32 位浮点数下，对
   $d\in\{-10, -50, -90, -100, -120\}$ 逐一计算该损失及其关于 $d$ 的梯度，
   并找出各自从哪里开始变为非有限值或不正确。利用恒等式
   $-\ln\sigma(d)=\ln(1+e^{-d})$（以 $-d$ 的 softplus 稳定求值）重写该损失，
   并验证两个版本在中等大小的 $d$ 处一致。
3. 对某个用户，令 $I^+$ 为被观测物品、$I^-$ 为未观测物品，并把 AUC 定义为
   $(i,j)\in I^+\times I^-$ 中满足 $\hat y_{ui}>\hat y_{uj}$ 的对所占比例。
   证明对每个 $d$ 都有 $\mathbf 1\{d\le 0\}\le-\log_2\sigma(d)$。由此得出
   结论：对所有这类对求和并除以 $|I^+|\,|I^-|\ln 2$ 的 BPR 损失是 $1-\textrm{AUC}$
   的一个上界。该界在哪些分数差处取等？
4. 假设未观测物品按均匀分布或按物品流行度比例采样。写出每种提案所优化的
   期望。哪种提案更可能采到一个已曝光但被跳过的物品？哪种提案需要重要性
   权重才能估计均匀物品目标？
5. 构造一个用户历史，使得某个留出的正例被当作训练负例采样。解释这种标签
   矛盾如何影响 BPR，以及严格的训练/验证/测试协议如何在模型拟合期间避免
   查阅测试身份。

:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/402)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/402)
:end_tab:

<!-- slides -->

::: {.slide title="个性化排序"}
大多数真实的推荐系统数据是**隐式**的——
点击、观看、购买。没有显式评分，
而未观测的（用户，物品）对是"不喜欢它"
和"还没看到它"的*混合*。对 0/1
目标使用 MSE 是错的。

更好的框架是：**个性化排序**——给定一个
被观测到的正例（用户，$i$），模型应当把 $i$
排在采样的未观测物品*之上*。把每个未观测
对都当作字面意义上的负目标通常与排序目标不一致，
因为曝光是缺失非随机的。

为此有两种成对损失：

- **BPR**（贝叶斯个性化排序，Rendle et al. 2009）——
  分数间隔的 log-sigmoid：
  对采样的负例 $j$ 为
  $-\log \sigma(\hat r_{ui} - \hat r_{uj})$。
- **Hinge**——最大间隔变体：
  $\max(0, m - (\hat r_{ui} - \hat r_{uj}))$。

二者都把隐式反馈转化为成对比较；模型
学会把正例排在负例之上。
:::

::: {.slide title="训练三元组"}
对每个用户 $u$，令 $I_u^+$ 为被观测到的正例
（点击、观看、购买），并从物品目录中采样负例
$j \notin I_u^+$。训练样本是三元组：

$$D = \{(u,i,j): i\in I_u^+,\, j\notin I_u^+\}.$$

模型从不需要绝对评分目标。它只需要分数差

$$\Delta_{uij} = \hat r_{ui} - \hat r_{uj}.$$

大的正分数差意味着正例物品排在采样的
负例之前。采样的负例是一种训练对比，
而不是用户会不喜欢该物品的证据。
:::

::: {.slide title="BPR 损失"}
每个正例 $(u, i)$ 采样负例 $j$；损失是
分数间隔的 log-sigmoid：

@ranking-bayesian-personalized-ranking-loss-and-its-implementation-1

. . .

@ranking-bayesian-personalized-ranking-loss-and-its-implementation-2
:::

::: {.slide title="Hinge 损失"}
硬间隔替代方案——等价于分数差之上的
最大间隔分类器：

@ranking-hinge-loss-and-its-implementation
:::

::: {.slide title="BPR 与 hinge 的对比"}
两种损失都奖励正的分数差，但它们的梯度
行为不同：

$$\ell_\textrm{BPR}(\Delta) = -\log \sigma(\Delta), \qquad
  \ell_\textrm{hinge}(\Delta) = \max(0, m-\Delta).$$

- BPR 对每个采样对都保持光滑、非零的梯度。
- Hinge 一旦间隔满足就停止更新。
- 最重要的实现选择往往是负例采样器，
  而不是损失的代数形式。
:::

::: {.slide title="成对目标编码不同的间隔行为"}
- 个性化排序把隐式反馈转化为一个
  成对比较任务。
- BPR：（正例 - 负例）分数间隔的
  log-sigmoid。柔和、可微、最常被使用。
- Hinge：硬间隔；在极不均衡的数据上
  有时更优。
- 负例采样是实现的利器，它使任何一种损失
  都能在大型物品目录上可行。
:::
