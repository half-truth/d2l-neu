# 探索
:label:`sec_exploration`

回到一家钟爱的餐厅，总能吃到大体不错的饭菜；换一家新店，也许更好，也许更糟，而永远
守着老店，就永远无从得知。每当我们在一批只有亲自选择才能了解其价值的选项之间反复
抉择时，同样的问题便会出现：
该多常尝试新事物，
又何时可以停下？

1933 年，William Thompson 在医学的背景下提出了这个问题：已知前面患者的治疗
效果，下一位患者应当接受两种疗法中的哪一种 :cite:`Thompson.1933`？1952 年，
Herbert Robbins 将其重述为从两个总体中反复采样、每次选择采样哪一个的问题
:cite:`Robbins.1952`。这一问题很快得名 *two-armed
bandit*（双臂老虎机问题），得名于绰号“独臂大盗”的老虎机（one-armed bandit）；
当选项多于两个时，它就是 *multi-armed bandit*（多臂老虎机问题）。1985 年，Tze
Leung Lai 与 Robbins 证明：学习的代价必然随试验次数增长，
但可以将其控制在试验次数的对数级别
:cite:`Lai.Robbins.1985`。

:numref:`sec_qlearning` 中的 Q-learning 面临过同样的问题，但回答得很粗糙。它学习
的只是自己尝试过的那些表项，而为了继续尝试表中评价不佳的命令，
它以概率 $\epsilon$ 随机行动。这条规则有明显的代价：
被迫每二十步就随机行动一步时，滑冰湖上的最优策略
只有约 54% 的成功率，而非 73%。这是合适的尝试量吗？
换一条规则，能否在少损失的前提下学到同样多？

这个问题在用验证器训练的语言模型中再次变得重要。模型对同一提示
采样多个答案，检查器为其打分，模型便向得分更高的答案靠拢。
若每个答案得分都相同，便无从靠拢，而模型自身的随机性
是它找到更好答案的唯一途径。

我们先在单状态的问题——老虎机问题——中研究这一权衡，在那里它的代价可以被
精确度量。然后我们回到 MDP，那里尝试一个未试过的对可能需要一长串动作，
最后我们以
:numref:`sec_mdp` 的验证器任务收尾。

```{.python .input #exploration}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #exploration}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #exploration-1}
%%tab pytorch, jax
import gymnasium as gym
```

## 多臂老虎机问题

老虎机问题（bandit）是只有单个状态的 MDP。每一轮，智能体拉动若干摇臂中的一个，
并获得一份随机奖励。它的任何行为都不会改变接下来发生什么，也没有奖励被延迟，
于是只剩下一个问题：哪条摇臂最好？
智能体只能靠拉动摇臂来回答它，
而每一次拉到较差的摇臂，就是一次没有花在最优摇臂上的拉动。

### 摇臂与遗憾

我们使用十条带伯努利奖励的摇臂：摇臂 $a$ 以概率 $\mu_a$ 返回 $1$，否则返回
$0$。最优的是第三条摇臂，$\mu^* = \max_a \mu_a = 0.90$；
次优的为 $0.60$。智能体并不知道各个 $\mu_a$。在拉动摇臂 $a$ 共 $n(a)$ 次之后，
它知道经验均值 $\hat\mu(a)$，即这些拉动中返回 $1$ 的比例。
一条*老虎机规则*将这些统计量映射为下一条摇臂。
函数 `bandit_run` 用一条规则玩 `num_pulls` 轮，
所有随机性都取自生成器 `rng`；
它为每条摇臂保存统计量 `wins` 与 `count`，
并把它们传给该规则：

```{.python .input #qlearning-a-bandit-is-an-mdp-with-one-state}
%%tab pytorch, jax
arms = np.array([0.50, 0.42, 0.90, 0.25, 0.55, 0.38, 0.60, 0.32, 0.50, 0.45])

def bandit_run(arms, rule, num_pulls, rng):
    """One state, one step: pull an arm, log the shortfall, update tallies.
    Returns the cumulative regret after each pull."""
    wins, count = np.zeros(len(arms)), np.zeros(len(arms))
    gap = np.empty(num_pulls)
    for t in range(num_pulls):
        a = rule(wins, count, t, rng)
        count[a] += 1
        wins[a] += float(rng.random() < arms[a])
        gap[t] = arms.max() - arms[a]
    return np.cumsum(gap)
```

该函数记录的是每次拉动的差距（shortfall），而非其奖励。成功率说明一个策略有多好；
而对于学习者，我们想知道的是学习付出了多少代价。第 $u$ 轮对摇臂 $a_u$ 的拉动
在期望上比最优摇臂少 $\mu^* - \mu_{a_u}$，
而 $t$ 次拉动后的*遗憾*（regret）
将这些差距累加起来：

$$
\textrm{Regret}(t) = \sum_{u=1}^{t} \big(\mu^* - \mu_{a_u}\big)
= \sum_a \Delta_a\, n_t(a), \qquad \Delta_a = \mu^* - \mu_a.
$$
:eqlabel:`eq_regret`

第二种形式按摇臂归类拉动：每条摇臂的差距 $\Delta_a$ 乘以它的拉动次数
$n_t(a)$。遗憾衡量的是智能体相对于一个从一开始就知道最优摇臂者损失了多少。
若一条规则永远只拉均值为 $0.50$ 的摇臂，它每次拉动损失 $0.40$，
$2000$ 次拉动后损失 $800$，其遗憾随 $t$ 线性增长。
如果一条规则的遗憾增长慢于 $t$，
它拉较差摇臂的次数就会越来越稀少，
其每次拉动的平均遗憾便趋于零。

### 贪心与 epsilon 贪心规则

:numref:`sec_qlearning` 的规则在这里原封不动地可用。
`d2l.epsilon_greedy(q, epsilon, rng)` 接收一行价值估计，这里是十个经验均值。
它以概率 $\epsilon$ 均匀随机挑选一条摇臂；否则挑选估计值最大的摇臂，
平局时随机打破。从未被拉过的摇臂经验均值为 $0$。
$\epsilon = 0$ 时该规则是*贪心*的。
固定的 $\epsilon$ 会永远以相同速率探索，而*退火*（annealed）规则随时间降低 $\epsilon$。
我们在第 $t$ 轮使用 $\epsilon_t = \min(1, 20/t)$，
它在前二十轮随机拉动，之后越来越稀少。
这个调度只取决于轮数，
而不取决于智能体学到的任何东西。

这些规则中的每一个都把一行价值估计转化为动作上的一个分布，正如
:numref:`fig_rl_exploration` 针对四个动作值
（对应湖面的四种移动）所示。
贪心把全部概率放在最大估计值上，
$\epsilon$ 贪心把其中的 $\epsilon$ 比例均匀摊到所有动作上。
第三条规则，*Boltzmann 探索*，
使每个动作的概率正比于 $\exp(\hat Q(s, a)/\beta)$。
这就是 :numref:`sec_softmax` 中带温度 $\beta$ 的 softmax：
$\beta$ 大时趋近均匀分布，$\beta$ 小时趋近贪心规则。
与 $\epsilon$ 贪心不同，它尝试一个接近最优的动作的频率高于一个明显很差的动作。

![应用于一行动作值 $\hat Q(s, \cdot) = (0.20, 0.90, 0.55, 0.10)$（对应湖面的四种移动）的三种探索规则。贪心把全部概率放在最大值上。$\epsilon = 0.3$ 的 $\epsilon$ 贪心给每个动作 $0.075$，其余归最大值。温度为 $0.3$ 的 softmax 按值大小对动作排序。](../img/mdl-rl-exploration.svg)
:label:`fig_rl_exploration`

函数 `eps_rule` 把调度 $t \mapsto \epsilon_t$ 变成一条将 `d2l.epsilon_greedy`
应用于经验均值的老虎机规则。函数 `regret_runs` 在二十次独立运行中执行一条规则，
并返回它们的遗憾曲线；每次运行都由流编号与运行索引播种自己的生成器，
使不同规则得到独立的运行。函数 `report`
打印最终遗憾在诸运行中的中位数与四分位数。
我们报告中位数，因为少数几次运行可以主导均值：

```{.python .input #qlearning-regret-and-the-linear-tax}
%%tab pytorch, jax
def eps_rule(schedule):
    """Epsilon-greedy on the empirical means, with epsilon = schedule(t)."""
    return lambda wins, count, t, rng: d2l.epsilon_greedy(
        wins / np.maximum(count, 1), schedule(t), rng)

def regret_runs(arms, rule, stream, num_runs=20, num_pulls=2000):
    """Regret curves of `num_runs` independent runs, shape [run, pull]."""
    return np.array([bandit_run(arms, rule, num_pulls,
                                np.random.default_rng([2026, stream, s]))
                     for s in range(num_runs)])

def report(name, r):
    q25, q50, q75 = np.percentile(r[:, -1], [25, 50, 75])
    print(f'{name:>16}: regret after {r.shape[1]} pulls: median {q50:3.0f}'
          f' (quartiles {q25:.0f} to {q75:.0f})')

rules = {'greedy': eps_rule(lambda t: 0.0),
         'epsilon = 0.1': eps_rule(lambda t: 0.1),
         'epsilon = 20/t': eps_rule(lambda t: min(1.0, 20 / (t + 1)))}
regret = {name: regret_runs(arms, rule, i)
          for i, (name, rule) in enumerate(rules.items())}
for name, r in regret.items():
    report(name, r)
```

贪心规则表现最差，其原因可以精确算出。所有经验均值都从 $0$ 开始，所以第一次拉动
随机落在某条摇臂上。如果它返回 $0$，该摇臂的均值仍是 $0$，
十条摇臂依旧并列。如果它返回 $1$，
其均值变为正并永远保持为正：一次成功就使胜率分数保持在零以上，
而其他所有摇臂仍读作 $0$。因此贪心随机拉动各摇臂直到某次返回奖励，
然后便再也不拉别的。在那些随机拉动中，摇臂 $a$ 以概率 $1/10$ 被选中，
并以概率 $\mu_a$ 返回 $1$，
所以它落脚在摇臂 $a$ 上的概率是 $\mu_a / \sum_b \mu_b$。最优摇臂
以概率 $0.90/4.87$ 赢得这场彩票，约五次运行中一次。
落在摇臂 $a$ 上的运行几乎每次拉动损失 $\Delta_a$，
总计约 $2000\,\Delta_a$，于是期望遗憾为

$$\mathbb{E}\big[\textrm{Regret}(2000)\big] \approx 2000 \sum_a \frac{\mu_a}{\sum_b \mu_b}\, \Delta_a \approx 707.$$

单次运行损失的是 $2000\,\Delta_a$ 诸值之一，从 $0$（约五次运行中一次）
到 $1300$；约 $800$ 的中位数，属于落在均值为 $0.50$ 的摇臂上的那些运行。

固定 $\epsilon = 0.1$ 的规则几乎每次运行都能找到最优摇臂，但从不停止探索。
一次随机拉动在期望上比最优摇臂少平均差距
$0.90 - 0.487 = 0.41$，其中 $0.487$ 是十个 $\mu_a$ 的均值。
因此仅探索本身每次拉动就花费 $0.1 \times 0.41 \approx 0.04$，
约占其 $106$ 中位遗憾中的 $83$，
而且这个代价不会缩小：固定 $\epsilon$ 的遗憾随 $t$ 线性增长。

退火规则在 $2000$ 轮中约做 $112$ 次随机拉动：开头二十次，
之后约 $20 \ln(2000/20) \approx 92$ 次。每次按 $0.41$ 计，
它们共花费 $46$，与其中位遗憾 $46$ 相符。
它的遗憾几乎全部花在探索上，而夹在其间的贪心拉动都给了最优摇臂。
由于到第 $t$ 轮为止随机拉动次数的增长如 $20 \ln t$，
遗憾也如此：与 $1/t$ 成比例的 $\epsilon_t$ 给出对数级遗憾。
常数很重要。如果它太小，规则会在还未能区分最优与次优摇臂之前就停止探索。
:citet:`Auer.CesaBianchi.Fischer.2002` 的分析保证，对任一具有 $m$ 条摇臂、
最小差距为 $\Delta_{\min}$ 的老虎机，取 $\epsilon_t = \min(1, c\,m/(\Delta_{\min}^2 t))$
与任意 $c > 5$ 都有对数级遗憾。
对这里的摇臂，$\Delta_{\min} = 0.30$，那几乎是我们 $20/t$ 的三十倍。
我们的常数是为这些摇臂挑选的，该保证并不覆盖它。

## 乐观与后验采样

$\epsilon$ 贪心规则是盲目的。一次随机拉动落在最差摇臂上的可能性
与落在次优摇臂上一样大，被拉动过一百次的摇臂
与被拉动过两次的摇臂同样可能被再次尝试。更好的规则会把探索引向
那些均值仍不确定、可能成为最优的摇臂，
因为只有那些拉动才能改变决策。

### 置信上界

做到这一点的一种途径是乐观：把每条摇臂当作数据仍允许的那样好来对待。
未试过的摇臂什么都有可能，所以要试它。
被频繁拉动的摇臂有精确的估计，只有当估计很高时才会被再次拉动。
*置信上界*（upper confidence bound，UCB）规则在每条经验均值上加一个
度量其不确定性的奖金，并拉动总和最大的摇臂
:cite:`Auer.CesaBianchi.Fischer.2002`：

$$a_t = \underset{a}{\mathrm{argmax}} \Big[ \hat{\mu}(a) + \kappa \sqrt{\log t \,/\, n(a)} \Big].$$
:eqlabel:`eq_ucb`

奖金像 $1/\sqrt{n(a)}$ 一样收缩，这正是 $n(a)$ 份奖励的平均值的误差收缩的速率；
而当摇臂 $a$ 未被拉动时它随 $t$ 缓慢增长，
所以没有任何摇臂会被永久放弃。一条摇臂被拉动，或是因为它的均值高，
或是因为它的均值不确定。规则开始前每条摇臂都被拉动一次，
因为奖金在 $n(a) = 0$ 时未定义。
:numref:`fig_rl_ucb` 展示了一次运行中的奖金与指数。

![不确定性下的乐观，$\kappa = 0.5$。(a) 奖金 $\kappa\sqrt{\log t/n(a)}$ 随摇臂的计数 $n(a)$ 收缩，随时间 $t$ 缓慢增长。(b) UCB 规则在十条摇臂上运行 2,000 次拉动后：每根柱是一条摇臂的估计 $\hat\mu(a)$，顶部叠加其奖金，按该摇臂的拉动次数标注，黑色刻度是真实均值。几乎所有拉动都给了指数最大的最优摇臂；很少被尝试的摇臂的指数仍紧随其后，因此随着 $\log t$ 增长，每条都会再次被尝试。](../img/mdl-rl-ucb.svg)
:label:`fig_rl_ucb`

奖金的大小来自 Hoeffding 不等式
:cite:`Hoeffding.1963`：$n$ 份独立的 $[0, 1]$ 区间奖励的均值 $\hat\mu_n$
超过真实均值 $\mu$ 达 $h$ 以上的概率至多为 $e^{-2 n h^2}$，低于它的情形同理。
取 $h = \kappa \sqrt{\log t / n}$，对于固定的计数 $n$，
真实均值高于指数的概率至多为 $t^{-2\kappa^2}$。
更大的 $\kappa$ 使这种失误更罕见，并把更多拉动花在差的摇臂上。
$\kappa = \sqrt{2}$ 时，该规则就是
:citet:`Auer.CesaBianchi.Fischer.2002` 的 UCB1，它在每条奖励属于
$[0, 1]$ 的老虎机上的遗憾随 $t$ 对数增长；对每个
$\kappa > 1$ 同理 :cite:`Bubeck.CesaBianchi.2012`，
练习 :exref:`ex_qlearning-ucb-logarithmic-regret` 推导该界。

### Thompson 采样

Thompson 在 1933 年提出的规则用信念取代奖金。它为每条摇臂保存其均值上的
一个后验分布，从每个后验中抽取一个样本，并拉动抽得值最大的摇臂。
对于 $\{0, 1\}$ 中的奖励与 $[0, 1]$ 上的均匀先验，
$n$ 次拉动中获胜 $w$ 次后的后验是 Beta 分布
$\mathrm{Beta}(1 + w, 1 + n - w)$。一条 $4$ 次拉动中获胜 $3$ 次的摇臂
具有后验 $\mathrm{Beta}(4, 2)$，均值为 $2/3$ 但很宽。
未试过的摇臂具有均匀的 $\mathrm{Beta}(1, 1)$，
它的抽样以概率 $1/3$ 胜过来自 $\mathrm{Beta}(4, 2)$ 的抽样。
:numref:`fig_rl_thompson` 展示了这样一轮，其中未试过的摇臂甚至
胜过了在 $20$ 次拉动中获胜 $18$ 次的摇臂。随着拉动积累，
各后验变窄，每条摇臂以其为最优的后验概率被拉动。
Thompson 采样同样具有对数级遗憾
:cite:`Agrawal.Goyal.2012`，而且它没有需要挑选的常数。

![三条摇臂的一轮 Thompson 采样：一条未试过的摇臂、一条 $4$ 次拉动中获胜 $3$ 次的摇臂，以及一条 $20$ 次拉动中获胜 $18$ 次的摇臂。曲线是各摇臂均值的 Beta 后验，摇臂被拉得越频繁，曲线越窄。该规则从每个后验中抽取一个值（三角形），并拉动抽得值最大的摇臂，本轮中即那条未试过的摇臂。](../img/mdl-rl-thompson.svg)
:label:`fig_rl_thompson`

### UCB 与 Thompson 采样的比较

函数 `ucb(kappa)` 返回带系数 $\kappa$ 的 UCB 规则，`thompson`
则从 Beta 后验中抽样。我们以 $\kappa = 0.5$ 运行 UCB——这个值是为这些摇臂
挑选的，我们稍后考察它——以及 Thompson 采样，然后绘制全部五条规则。
`d2l.plot_curves` 绘制诸运行的中位数并带上四分位数之间的带，
这里在 100 个拉动点、按对数轴均匀分布：

```{.python .input #qlearning-optimism-ucb-and-thompson-sampling}
%%tab pytorch, jax
def ucb(kappa):
    """The UCB rule with coefficient kappa: each arm once, then the largest
    index mean + kappa * sqrt(log t / n)."""
    def rule(wins, count, t, rng):
        if (count == 0).any():          # play each arm once before pricing any
            return int(np.argmax(count == 0))
        bonus = kappa * np.sqrt(np.log(t + 1) / count)  # t + 1: round number
        return int(np.argmax(wins / count + bonus))
    return rule

def thompson(wins, count, t, rng):
    """Draw each arm's mean from its Beta posterior; play the largest draw."""
    return int(rng.beta(1 + wins, 1 + count - wins).argmax())

for i, (name, rule) in enumerate([('UCB, kappa = 0.5', ucb(0.5)),
                                  ('Thompson', thompson)], 3):
    regret[name] = regret_runs(arms, rule, i)
    report(name, regret[name])
pulls = np.unique(np.geomspace(1, 2000, 100).astype(int))  # even on a log axis
d2l.plot_curves({name: r[:, pulls - 1] for name, r in regret.items()},
                xlabel='pulls', ylabel='cumulative regret', x=pulls,
                xscale='log', yscale='log', band='iqr')
```

两条规则最终的中位遗憾约在 $30$ 到 $40$ 之间，约为固定 $\epsilon$
的三分之一，并低于退火规则。它们彼此接近：两者之差小于运行之间的波动。
在对数轴上，线性增长的遗憾是斜率为 1 的直线。贪心
与固定 $\epsilon$ 正在逼近该斜率，而 UCB、Thompson 采样与
退火规则则弯离了它。$2000$ 次拉动无法确立渐近速率，但这个弯
正是对数增长的样子。

### UCB 系数

$\kappa = 0.5$ 落在理论覆盖的 $\kappa > 1$ 范围之下。这个系数有多要紧？
该单元为三个系数各运行四十次，并打印遗憾的中位数与极值：

```{.python .input #exploration-optimism-ucb-and-thompson-sampling-1}
%%tab pytorch, jax
for j, kappa in enumerate([0.15, 0.5, np.sqrt(2)]):
    r = regret_runs(arms, ucb(kappa), 10 + j, num_runs=40)[:, -1]
    print(f'kappa = {kappa:.2f}: regret after 2000 pulls over 40 runs: median '
          f'{np.median(r):3.0f}, min {r.min():3.0f}, max {r.max():3.0f}')
```

在 $2000$ 次拉动处，系数决定结果。UCB1（$\kappa = \sqrt{2}$）
停在 $200$ 附近，是 $\kappa = 0.5$ 的遗憾的五到六倍。
$\kappa = 0.15$ 的中位数最小，约为十，
但最大值很大。奖金如此之小时，最优摇臂若开头几次拉动运气不佳，
该次运行可能落脚在一条较差的摇臂上，
并每轮持续损失 $0.3$ 或更多。这大约十分之一的运行会发生；中位数
隐藏了这些运行，而均值不会。

人们也许会期望，只要视界足够长，理论的 $\kappa$ 终会胜出。
在这些摇臂上并非如此：在 $10^5$ 次拉动及更长的运行中——练习
:exref:`ex_exploration-long-horizons` 复现了这一点——$\kappa = \sqrt{2}$
的遗憾始终是 $\kappa = 0.5$ 的六到八倍，且二者都如
$\log t$ 增长。奖金解释了这个倍数。UCB 会持续拉动较差的摇臂
$a$，直到其奖金 $\kappa\sqrt{\log t / n(a)}$ 缩到约
$\Delta_a$，即约 $\kappa^2 \log t / \Delta_a^2$ 次拉动，因此
在长运行中两个遗憾之比趋近
$(\sqrt{2}/0.5)^2 = 8$。理论保证的是另一回事：$\kappa = \sqrt{2}$
在每条奖励属于 $[0, 1]$ 的老虎机上都有对数级遗憾，
而 $\kappa = 0.5$ 没有这样的保证。Hoeffding 不等式必须对
最坏情形——方差为 $1/4$ 的摇臂——成立。这里最优摇臂的方差为
$0.9 \times 0.1 = 0.09$，其经验均值比该不等式假设的更精确，
于是在这个问题上更小的奖金就足够了。
Thompson 采样在无需调常数的情况下与调好的 UCB 规则相当。

### 遗憾的下界

遗憾能低到什么程度？Lai 与 Robbins 证明，任何在某一族老虎机的每一条上
都表现良好的规则，在 $t$ 次拉动中拉动每条较差摇臂 $a$ 的次数
至少约为 $\ln t / D(\mu_a \,\|\, \mu^*)$ 次 :cite:`Lai.Robbins.1985`。其中

$$D(p \,\|\, q) = p \ln \frac{p}{q} + (1 - p) \ln \frac{1 - p}{1 - q}$$

是均值为 $p$ 与 $q$ 的伯努利分布之间的相对熵。当两个均值接近时它很小，
所以一条几乎与最优一样好的摇臂难以分辨，必须被更频繁地拉动。
对于均值为 $0.60$ 的摇臂，$D(0.60 \,\|\, 0.90) = 0.31$，
到第 $2000$ 轮为止它必须被拉动约 $\ln 2000 / 0.31 \approx 24$ 次。
结合 :eqref:`eq_regret`，每条这样的规则的遗憾增长至少如
$\ln t$。UCB 与 Thompson 采样以这个速率增长，因此在长运行中
没有任何规则能以超过常数倍的优势胜过它们；固定 $\epsilon$ 的遗憾
线性增长，达不到这个速率。

## MDP 中的探索

在老虎机中，每条摇臂在每一轮都可以被拉动。在 MDP 中，
一个状态-动作对只能从其状态出发被尝试，而到达那个状态
可能需要一串特定的动作。随机动作以随序列长度几何衰减的概率
产生给定的序列：有两个动作时，
一串特定的 $k$ 个动作序列出现的概率为 $2^{-k}$。

### 一串状态

状态链把这一点变得精确。它有排成一行的 $N$ 个状态，从状态 $0$ 开始。
动作 $1$ 前进一个状态，动作 $0$ 返回起点，
进入最后一个状态获得奖励 $1$ 并结束回合，回合在 $2N$
步后被截断。要成功，智能体必须在 $N - 1$ 个连续步骤中选择动作 $1$，
因为单独一个动作 $0$ 就会把它送回起点
(:numref:`fig_rl_chain`)。

![$N$ 个状态的链。动作 $1$（蓝色）前进一个状态，动作 $0$（橙色）从任意位置返回状态 $0$，唯一的奖励是进入最后一个状态所得的 $1$，它结束回合。](../img/mdl-rl-chain.svg)
:label:`fig_rl_chain`

函数 `chain` 将这个 MDP 构造为
`d2l.TabularMDP(P, r, gamma)`，即 :numref:`sec_mdp` 的那些数组：
`P[s, a]` 是下一状态的分布，`r[s, a]` 是期望奖励。
函数 `success_random` 计算均匀随机动作在 `horizon` 步内到达终点的
精确概率。它把核在两个动作上取平均，
$P_\pi(s' \mid s) = \frac12 \sum_a P(s' \mid s, a)$，
并从状态 $0$ 出发经 $P_\pi$ 一步一步传播状态分布。
最后一个状态是吸收态，所以 `horizon` 步后它的概率
就是已经到达过的概率：

```{.python .input #exploration-exploration-in-mdps-1}
%%tab pytorch, jax
def chain(N, gamma):
    """N states in a row: action 1 moves one state on, action 0 returns to
    the start; entering the last state pays 1 and ends the episode."""
    P, r = np.zeros((N, 2, N)), np.zeros((N, 2))
    P[:, 0, 0] = 1
    P[np.arange(N - 1), 1, np.arange(1, N)] = 1
    P[N - 1] = 0
    P[N - 1, :, N - 1] = 1              # the last state is absorbing
    r[N - 2, 1] = 1
    return d2l.TabularMDP(P, r, gamma)

def success_random(mdp, horizon):
    """Exact probability that uniformly random actions, started in state 0,
    reach the last state within `horizon` steps."""
    P_pi, d = mdp.P.mean(axis=1), np.eye(mdp.num_states)[0]
    for _ in range(horizon):
        d = d @ P_pi
    return d[-1]
```

:numref:`sec_qlearning` 的
`d2l.q_learning(seed, Q, visits, env, num_episodes, gamma, alpha, epsilon)`
用 $\epsilon$ 贪心动作收集的转移就地更新表 `Q`，在 `visits` 中统计
访问次数，并产出每个回合的回报。它只通过
`env.reset` 与 `env.step` 触碰环境，而类 `ModelEnv` 为 `TabularMDP`
提供了这两个方法：`reset` 把智能体放到状态 $0$，
`step` 从 `P[s, a]` 中抽取下一状态，
并在终止状态或 `max_steps` 步后报告截断。

```{.python .input #exploration-exploration-in-mdps-2}
%%tab pytorch, jax
class ModelEnv:
    """Gymnasium's reset/step on a TabularMDP: start in state 0, draw s'
    from P[s, a], end in a terminal state or after max_steps steps."""
    def __init__(self, mdp, terminal, max_steps):
        self.mdp, self.terminal, self.max_steps = mdp, terminal, max_steps
        self.rng = np.random.default_rng(0)

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.s, self.t = 0, 0
        return self.s, {}

    def step(self, a):
        s, self.t = self.s, self.t + 1
        self.s = int(self.rng.choice(self.mdp.num_states, p=self.mdp.P[s, a]))
        return (self.s, self.mdp.r[s, a], self.s in self.terminal,
                self.t >= self.max_steps, {})
```

学习者是 :numref:`sec_qlearning` 的 Q-learning，只改一处：
表的每个表项都从 $1$ 开始，这是任何回报的上界，
且智能体贪心行动，$\epsilon = 0$。这就是*乐观初始化*
（optimistic initialization），把 UCB 背后的思想应用到一张表上：
一个未试过的对看起来好得不能再好。作为对照，
该单元打印随机动作首次成功前所需的期望回合数，
即 `success_random` 中概率的倒数。
从零表出发的 Q-learning 在首次成功之前的行为与此完全相同，
无论其 $\epsilon$ 为何，因为每一行都是平局
且被随机打破（练习 :exref:`ex_qlearning-exploration-schedule`）：

```{.python .input #exploration-a-chain-of-states-1}
%%tab pytorch, jax
def first_success(env, gamma, seed, max_episodes=100):
    """Episodes until greedy Q-learning from an optimistic table first
    reaches the goal (inf if it never does within max_episodes)."""
    # Optimistic: every entry starts at 1, an upper bound on every return
    Q = np.ones((env.mdp.num_states, env.mdp.num_actions))
    returns = d2l.q_learning(seed, Q, np.zeros_like(Q), env, max_episodes,
                             gamma, epsilon=lambda episode: 0.0)
    return next((k + 1 for k, ret in enumerate(returns) if ret > 0), np.inf)

for N in (4, 8, 12, 16, 20):
    mdp = chain(N, gamma=0.95)
    env = ModelEnv(mdp, terminal={N - 1}, max_steps=2 * N)
    first = [first_success(env, mdp.gamma, seed) for seed in range(20)]
    print(f'N = {N:2d}: episodes to the first success: random '
          f'{1 / success_random(mdp, 2 * N):5.0f} (mean), optimistic '
          f'{np.median(first):2.0f} (median, max {max(first):.0f})')
```

每增加一个状态，随机动作约需要多一倍的回合数：
$N = 8$ 时 $23$，$N = 16$ 时约 $3{,}400$，$N = 20$ 时约 $46{,}000$。乐观学习者
只需要几个回合，$N = 20$ 时约八个，
这个数字大致与 $N$ 成比例增长。乐观之所以奏效，是因为试过的对
会被标记为试过。对一个没有任何回报的对尝试一次后，其表项
向至多 $\gamma < 1$ 的目标 $r + \gamma \max_{a'} Q(s', a')$ 移动，
于是它落到所有仍读作 $1$ 的未试表项之下。贪心规则
因此偏爱它未试过的对，学习者得以系统地、而非凭运气地
推进这条链。回合数按 $N$ 的多项式而非指数增长。

### 基于计数的奖金

乐观初始化会探索一个对，直到它的第一次尝试压低其价值。
在随机的 MDP 中，一次尝试说明不了什么，
一个对需要反复访问其价值才能被了解。*基于计数的奖金*
（count-based bonuses）把 UCB 规则移植到 MDP 上。
它们在每个对的奖励上加入一项随其访问计数像
$1/\sqrt{n(s, a)}$ 收缩的奖金，并让价值备份把奖金
带回到通向它的那些状态，于是智能体规划自己通向
那些它知之甚少的对。基于模型的区间估计用学到的模型
做到这一点 :cite:`Strehl.Littman.2008`，而带这类奖金的
Q-learning 的遗憾随步数的平方根增长，
只差 MDP 规模的多项式因子 :cite:`Jin.AllenZhu.Bubeck.ea.2018`。
用网络代替表时，状态很少被访问两次，
实用的智能体用学到的新颖性度量取代计数，例如
训练一个网络去预测状态的固定随机函数，
以其预测误差为新颖性 :cite:`Burda.Edwards.Storkey.ea.2019`。

### 冰湖上的覆盖率

这个湖需要用到这些吗？在 :numref:`sec_qlearning` 中，平静湖面
（每一步都到达命令的位置）上的 Q-learning 用步长
$\alpha = 0.9$ 训练 $512$ 个回合，其贪心表解决了这个湖。
我们用 $256$ 个回合在三种调度下重复该运行：贪心，$\epsilon = 0$；永远随机，
$\epsilon = 1$；以及 `q_learning` 的默认调度
`d2l.linear_schedule(1.0, 0.05, 128)`，它在训练的前半程
把 $\epsilon$ 从 $1$ 线性降到 $0.05$。在二十次运行的每一次中，该单元
在每个回合后记录 $44$ 个对（$11$ 个可行动的格子，每个四个动作）
中被至少尝试过一次的比例。它还记录
到达目标的训练回合的比例，以及最终表的贪心策略是否到达目标，
这由 :numref:`sec_valueiter` 的 `d2l.evaluate` 在
这个确定性湖面上用一个回合检查：

```{.python .input #exploration-exploration-in-mdps-3}
%%tab pytorch, jax
def coverage_run(env, live, epsilon, seed, num_episodes=256, gamma=0.95):
    """One run of Q-learning with step size 0.9: the fraction of live pairs
    tried after each episode, the fraction of episodes won, and whether the
    final greedy policy reaches the goal."""
    Q = np.zeros((env.observation_space.n, env.action_space.n))
    visits, tried, returns = np.zeros_like(Q), [], []
    for ret in d2l.q_learning(seed, Q, visits, env, num_episodes, gamma,
                              alpha=lambda n: 0.9, epsilon=epsilon):
        tried.append((visits[live] > 0).mean())  # visits is updated in place
        returns.append(ret)
    solved = d2l.evaluate(env, lambda s, rng: int(Q[s].argmax()), 1)
    return tried, np.mean(returns), solved

calm = gym.make('FrozenLake-v1', is_slippery=False)
live = np.array([c not in b'HG' for c in calm.unwrapped.desc.flatten()])
schedules = {'greedy': lambda k: 0.0,
             'epsilon = 1': lambda k: 1.0,
             'linear, 1 to 0.05': d2l.linear_schedule(1.0, 0.05, 128)}
num_seeds, coverage = 20, {}
for name, epsilon in schedules.items():
    tried, won, solved = zip(*[coverage_run(calm, live, epsilon, seed)
                               for seed in range(num_seeds)])
    coverage[name] = np.array(tried)                  # (seed, episode)
    print(f'{name:>17}: pairs tried {np.median(coverage[name][:, -1]):.0%}, '
          f'episodes won {np.median(won):.0%} (medians); greedy policy '
          f'solves {np.sum(solved):.0f}/{num_seeds}')
d2l.plot_curves(coverage, xlabel='episode', ylabel='fraction of pairs tried',
                band='iqr')
```

在平静湖面上，仅随机的平局打破就让贪心规则去探索：它
约尝试十分之九的对，其最终贪心表几乎在每次运行中都解决了这个湖，
另外两种调度的表也是如此。$\epsilon = 1$ 时，
智能体尝试每一个对，但几乎在其训练回合中都到不了目标。
学好一张表与在学习的同时收集奖励是两个不同的目标，
$\epsilon$ 在两者之间做交换。限制这三种调度的
是首次成功。在那之前每个表项都是零，每种调度都在随机行动，
所以对给定种子，首次成功在每种调度下
都发生在同一回合。目标距离起点六步，
随机游走会在几十个回合内找到它。这个湖太小，
显示不出链的困难。在滑冰上——本节开头的那片湖——
对一个对的一次访问说明不了什么，
把每个对都试一遍也不够（练习
:exref:`ex_qlearning-exploration-schedule`）。

## 验证器任务上的探索

:numref:`sec_mdp` 的验证器任务有四个算术提示 $x$、九条由它们共享的
候选回答 $y$，以及一个验证器：当 $y$ 是提示的答案时 $r(x, y) = 1$，
否则为 $0$。参考策略 $\pi_{\textrm{ref}}$ 是每个提示一行偏好的 softmax，
把概率均匀摊在八个普通候选上。它几乎不分配给第九个候选——
那是一个列出所有答案、而精确匹配的验证器从不接受的兜底选项。
两个提示 $2+2$ 与 $3 \times 4$ 的答案在候选之中；
对 $8 \times 8$ 与 $9 \times 9$ 没有候选匹配。平均而言，
一条采样得到的回答以概率 $0.062$ 正确。

每一轮到来一个提示，对一条回答打分，然后回合结束。
提示是智能体只能观察而无法影响的环境上下文，回答就是摇臂。
最优摇臂取决于观察到的上下文的老虎机是*上下文老虎机*
（contextual bandit）：智能体面对每个提示一台老虎机，
若有模型，还能把学到的知识跨提示共享。

语言模型探索这类任务的方式与上面的规则不同。
:numref:`sec_baselines` 中推导的一种常见训练方式是：
从当前策略对同一提示采样一组 $K$ 条回答，为其打分，
提高得分高于组平均的回答的概率，同时降低低于平均的。
若一组中每条回答得分相同，就没有高于或低于平均的东西，
更新便什么也不做。若策略以概率
$p = \pi(\textrm{correct} \mid x)$ 正确回答一个提示，
则 $K$ 条独立回答的一组完全相同的概率为

$$(1 - p)^K + p^K,$$

即全部 $K$ 条都错的概率加上全部都对的概率。该单元每个提示
采样 $1{,}000$ 组，把相同组的比例与该公式比较。
它在参考策略处，以及在一个几乎解决了两个有答案提示的策略处
这样做——后者通过把每个正确答案的偏好提高 $5$ 手工构造，
并非训练得到的策略。数组 `R[x, y]`
保存验证器对每一对的打分：

```{.python .input #exploration-exploration-on-the-verifier-task}
%%tab pytorch, jax
task = d2l.VerifierTask()
R, rng = task.R, np.random.default_rng(0)     # R[x, y] = r(x, y)
for name, pi in [('reference', task.pi_ref),
                 ('solved', task.policy(task.theta_ref + 5 * R))]:
    p = (pi * R).sum(axis=1)            # chance that one response is right
    for K in (2, 8, 32):
        same = []                       # per prompt: all K rewards equal
        for x in range(len(task.prompts)):
            ys = rng.choice(len(task.resp), (1000, K), p=pi[x])
            same.append((R[x, ys] == R[x, ys[:, :1]]).all(axis=1).mean())
        print(f'{name:>9}, K = {K:2d}: identical {np.round(same, 2)}, '
              f'mean {np.mean(same):.2f}, '
              f'exact {np.mean((1 - p) ** K + p ** K):.2f}')
```

采样得到的比例与公式一致。在所有 $K$ 下都有一半的组是相同的：
在两个没有正确候选的提示上每条回答都失败，
再多的采样也找不出策略产生不了的答案。
在两个有答案的提示上，参考策略以概率 $p \approx 0.125$ 正确，
更大的组更常混合：两组的约 $78\%$ 相同，八组的约三分之一相同，
$32$ 组的几乎没有。一旦一个提示几乎被解决，
组又变得相同，$K = 8$ 时约三分之二，
现在是因为几乎每条回答都是对的，该提示上的学习随之变慢。

学习者只通过自身的采样来探索。一组中至少含一条正确回答的概率
$1 - (1 - p)^K$，正是用于评估代码与推理模型的
*pass@$K$* 分数
:cite:`Chen.Tworek.Jun.ea.2021`。在一个策略通常失败的提示上，
它几乎就是“一组能教点什么”的概率。
以更高的温度采样把概率摊到更多的回答上，
在策略几乎解决的提示上使更多的组混合起来，
代价是更多的错误回答。在没有候选正确的提示上，它无能为力。

本节的每条规则都通过尝试来学习哪些动作是好的，而尝试的代价是
拉动较差的摇臂、随机游走的回合，或什么都教不了的小组。
在链上，未试过的对难以到达；在验证器任务上，
策略从不产生的正确答案永远不会被发现。
一位展示好动作的专家可以为智能体省去这一切，
而 :numref:`sec_imitation` 正是学习自这样的示范。

## 小结

从自身动作中学习的智能体必须尝试那些看起来更差的动作，
才能弄清它们是否真的更差，而遗憾相对于一个从一开始就知道最优动作的
智能体衡量这一切的代价。在十条摇臂的老虎机上，
贪心规则落脚在第一条有回报的摇臂上，
固定 $\epsilon$ 永远损失同样的数量。
像 $1/t$ 一样衰减的 $\epsilon$、UCB 与 Thompson 采样
使遗憾只随拉动次数的对数增长，
而 Lai 与 Robbins 证明这是可能的最佳速率。UCB 的
系数决定它在给定问题上的遗憾：理论的系数在每台老虎机上都安全，
但在这个问题上更慢。在 MDP 中，随机动作以随序列长度几何衰减的概率
找到所需的动作序列，而乐观的值使智能体主动寻找未试过的对。
当验证器为采样回答的小组打分时，得分雷同的小组不携带任何信号，
而策略自身的采样是它唯一的探索。

## 练习

1. [code] **探索调度。** ●● 在零初始化的表上，
   `epsilon_greedy` 均匀随机地打破所有平局，
   而 FrozenLake 的所有奖励都非负。
    1. 证明表的每个表项都精确地保持为零，直到
       第一个成功的回合为止，且在那之前每个 $\epsilon$
       都产生相同的行为。这对“以首次成功的回合数作为选择
       $\epsilon$ 的标准”意味着什么？
    1. 首次成功之后，哪些表项是正的？证明一个表项
       一旦为正就保持为正，并证明贪心规则（$\epsilon = 0$）
       再也不会尝试一行中含正表项的
       那些零表项。本节的覆盖率实验显示该规则
       在平静湖面上尝试约十分之九的对，并学会在那里成功。
       预测它在滑冰上是否也能学到好的策略。
    1. `q_learning` 的可选参数 `epsilon` 是一个从
       回合索引到探索率的函数，例如 `linear_schedule`
       返回的那些函数。在滑冰湖上，按 :numref:`sec_qlearning` 的
       $4000$ 个回合，运行五个种子，分别把 $\epsilon$ 固定为
       $0$、$0.1$、$0.5$ 和 $1$，再运行 `q_learning`
       在 :numref:`sec_qlearning` 中使用的调度
       `linear_schedule(1.0, 0.05, num_episodes // 2)`。
       对每个设置，报告平均训练回报、最终贪心策略在
       `d2l.evaluate` 下 $1000$ 个回合中的成功率、
       尝试过的对的比例，以及
       $\max_s |\max_a \hat{Q}(s, a) - V^*(s)|$。你的预测对吗？
    1. 把各设置按训练回报与贪心成功率分别排序。
       两处排序在哪里不一致，又是什么解释了
       这种不一致？
   :exlabel:`ex_qlearning-exploration-schedule`

1. **UCB 的对数遗憾。** ●● 取 $\kappa = \sqrt{2}$ 时，规则
   :eqref:`eq_ucb` 就是 :citet:`Auer.CesaBianchi.Fischer.2002` 的 UCB1，
   其定理 1 把奖励属于 $[0, 1]$ 的摇臂在 $t$ 次拉动后的期望遗憾
   界定为
   $$\sum_{a:\, \Delta_a > 0} \frac{8 \ln t}{\Delta_a} + \Big(1 + \frac{\pi^2}{3}\Big) \sum_a \Delta_a, \qquad \Delta_a = \mu^* - \mu_a.$$
   推导这个界。工具是 Hoeffding 不等式：$n$ 份独立的、均值 $\mu$、
   属于 $[0, 1]$ 的奖励的均值
   $\hat{\mu}_n$ 满足
   $$P(\hat{\mu}_n \geq \mu + h) \leq e^{-2 n h^2},$$
   对下尾同理。
    1. 固定一条次优摇臂 $a$，令
       $n_0 = \lceil 8 \ln t / \Delta_a^2 \rceil$。证明：若摇臂 $a$ 在
       某步 $u \leq t$ 被拉动而此时 $n(a) \geq n_0$，那么
       最优摇臂的指数或位于 $\mu^*$ 之上或恰为 $\mu^*$，
       或摇臂 $a$ 的经验均值超过 $\mu_a$ 的量大于其奖金。
    1. 固定两条摇臂的拉动次数，把第 $u$ 步这两个事件各自的概率
       以 $u^{-4}$ 为界。对各计数取并界并对 $u$ 求和，证明
       $t$ 次拉动后 $\mathbb{E}[n(a)] \leq n_0 + \pi^2/3$。
    1. 把 (b) 与遗憾分解 :eqref:`eq_regret` 结合，
       得到该定理。对 `arms` 在 $t = 2000$ 处求值这个界，
       并与本节系数扫描打印的约 $200$ 的中位遗憾比较。
       证明的哪一步损失最大？
    1. 对一般的系数 $\kappa$ 重复该论证。对哪些
       $\kappa$，(b) 中对步数的求和仍然收敛，
       答案对本节的选择
       $\kappa = 0.5$ 说明了什么？（对各计数的并界是松的；
       :cite:`Bubeck.CesaBianchi.2012` 的一个逐层论证
       覆盖每个 $\kappa > 1$。）
   :exlabel:`ex_qlearning-ucb-logarithmic-regret`

1. **Thompson 后验。** ● Thompson 采样在 $n$ 次拉动中获胜 $w$ 次后，
   从 $\mathrm{Beta}(1 + w, 1 + n - w)$ 中抽取每条摇臂的均值。
    1. 证明这就是 $[0, 1]$ 上均匀先验下伯努利均值的
       后验。
    1. 摇臂 A 在 $4$ 次拉动中获胜 $3$ 次，摇臂 B 未试过。证明
       Thompson 采样以概率 $1/3$ 拉动 B。更一般地，
       证明面对一条未试过的摇臂时，它以
       “一减另一摇臂的后验均值”的概率拉动未试过的那条。
    1. 证明在给定数据的条件下，Thompson 采样以
       “该摇臂具有最大均值”的后验概率拉动每条摇臂。
    1. [code] 把均匀先验换成预期摇臂较差的 $\mathrm{Beta}(1, 9)$，
       以及预期摇臂较好的 $\mathrm{Beta}(9, 1)$。
       $2000$ 次拉动后的中位遗憾如何变化？
       两个先验中哪一个的作用像乐观初始化，为什么？
   :exlabel:`ex_exploration-thompson-posterior`

1. [code] **长视界。** ●● `bandit_run` 一次只玩一次运行。
    1. 编写一个同时玩多次运行的版本：把 `wins` 与
       `count` 保存为形状 (runs, arms) 的数组，一步中为所有
       运行选择摇臂，分别对 UCB 与 Thompson 采样实现。
       检查其在 $2000$ 次拉动处的中位数与本节的结果
       在运行间波动的范围内一致。
    1. 以 $\kappa \in \{0.15, 0.3, 0.5, \sqrt{2}\}$ 运行 $200$ 次
       UCB 运行，并运行 Thompson 采样至 $10^5$ 次拉动，
       在对数轴上绘制中位遗憾。$\kappa = \sqrt{2}$ 会追上
       $\kappa = 0.5$ 吗？
    1. 对 $\kappa = 0.15$，同时绘制均值遗憾与中位数。
       为什么它们以不同的速率增长，二者中哪一个描述了
       只运行一次该规则的用户所面临的风险？
   :exlabel:`ex_exploration-long-horizons`

1. [extended] **深度探索。** ●● 取本节的状态链：
   状态 $0, \ldots, N-1$，从状态 $0$ 开始，动作 $0$ 返回状态
   $0$，动作 $1$ 前进一个状态，到达状态 $N-1$ 获得奖励
   $1$ 并终止，回合在 $2N$ 步后被截断。
    1. 证明均匀随机策略在单个回合中成功的概率至多为
       $2N \cdot 2^{-(N-1)}$，于是到首次成功为止的期望
       回合数至少为 $2^{N-2}/N$，
       并把该界与链单元打印的精确值比较。由练习
       :exref:`ex_qlearning-exploration-schedule` 的 (a) 部分，
       零表出发的 $\epsilon$ 贪心
       Q-learning 在首次成功前的行为是均匀随机的，
       因此无论 $\epsilon$ 取何值，该界对它都成立。
    1. 在 $N = 4$ 的链上追踪乐观贪心学习器的
       前几个回合：每个回合压低了哪些表项？
       用这个模式论证它所需的回合数
       至多以 $N$ 的多项式增长。
    1. 把两个学习者都移到
       `gym.make('FrozenLake-v1', map_name='8x8', is_slippery=True)`——它
       在 $100$ 步处截断。在 $4000$ 与
       $20000$ 个回合下、每个设置五个种子，比较乐观贪心学习器与
       零初始化学习器（使用调度
       `linear_schedule(1.0, 0.05, num_episodes // 2)`）。
       报告贪心策略在 `d2l.evaluate` 下的成功率、
       使用的环境步数，以及作为参照的、由值迭代算出的
       最优策略成功率。乐观在随机的地图上仍保持其优势吗，
       它的代价是什么？

   本项目需要几分钟的 CPU 时间。
   :exlabel:`ex_exploration-deep-exploration`

1. **什么都教不了的小组。** ● 在一个策略以概率 $p$ 正确回答的提示上，
   $K$ 条独立回答的一组完全相同的概率为 $(1 - p)^K + p^K$。
    1. 对固定的 $K \geq 2$，哪个 $p$ 使混合组最可能出现，
       此时它的可能性有多大？
    1. 对小的 $p$，证明：若一组以至少 $1/2$ 的概率混合，
       则最小的 $K$ 约为 $\ln 2 / p$。对验证器任务的参考策略
       $p \approx 0.125$，以及 $p = 0.01$，分别求值。
    1. 一个训练集的提示的成功概率 $p$ 均匀分布在 $[0, 1]$ 上。
       大小为 $K = 8$ 的小组中有多大比例是相同的，
       哪些提示产生它们？
    1. 在 `VerifierTask` 的两个没有正确候选的提示上，
       每个小组对每个 $K$ 与每个采样温度都相同。
       说出对任务或对学习器的两处改动，使其能在这些提示上学习，
       并说明每一处各需要验证器单独无法提供的什么。
   :exlabel:`ex_exploration-identical-groups`

[Discussions](https://d2l.discourse.group/t/36871)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §14.4]{.kicker}

Multi-Armed Bandits and Exploration<br>**累积遗憾 · 贪心与 epsilon 贪心 · UCB 与乐观 · Thompson 采样 · Lai-Robbins 界 · MDP 深度探索 · pass@K**
:::
:::

::: {.slide title="探索的税：随机步进损失 19 个百分点"}
[动机与思维模型]{.kicker}

::: {.cols .vc}
::: {.col}
- **在 FrozenLake 上盲目探索的代价：** 强迫最优策略 $\pi^*$ 以概率 $\epsilon = 0.05$ 随机行动，会使其 100 步成功率从 **$73.0\%$ 降到 $53.7\%$**。
- **盲目与有向探索：** $\epsilon$ 贪心把试验浪费在已知是灾难性的动作上的次数，与花在有希望的替代动作上的一样多。
- **LLM 后训练中的探索：** 当一个提示的全部 $K$ 条采样回答得到相同的验证器得分时，组间相对更新便消失了。
:::

::: {.col .fig .big}
@fig:ch14-rl-exploration-tax
:::
:::
:::

::: {.slide title="多臂老虎机与累积遗憾"}
[在单个状态中隔离探索]{.kicker}

::: {.cols .vc}
::: {.col}
$$\textrm{Regret}(t) = \sum_{u=1}^{t} \big(\mu^* - \mu_{a_u}\big) = \sum_{a=1}^{m} \Delta_a\,n_t(a)$$

- **十臂基准：** 最优摇臂 $\mu^* = \mu_3 = 0.90$，最小差距 $\Delta_{\min} = 0.90 - 0.60 = 0.30$（摇臂 7）。
- **线性与次线性遗憾：** 永远拉动一条 $0.50$ 的摇臂每次拉动损失 $\Delta_a = 0.40$；次线性遗憾（$\textrm{Regret}(t)/t \to 0$）要求拉动次优摇臂的次数越来越稀少。
:::

::: {.col .fig}
@fig:ch14-rl-bandit-regret
:::
:::
:::

::: {.slide title="老虎机仿真框架"}
[追踪经验胜数、计数与差距]{.kicker}

`bandit_run` 为每条摇臂维护统计量 `wins` 与 `count`（因此经验均值为 $\hat{\mu}(a) = \textrm{wins}[a]/\textrm{count}[a]$），并在每轮累积期望差距 $\mu^* - \mu_{a_t}$：

@qlearning-a-bandit-is-an-mdp-with-one-state

::: {.d2l-note}
记录期望差距 `arms.max() - arms[a]` 而非带噪声的二元奖励，在不让学习者看到 `arms` 的前提下，从评估指标中去除了奖励翻转带来的方差。
:::
:::

::: {.slide title="贪心、epsilon 贪心与 Boltzmann 选择"}
[把价值估计变成动作概率]{.kicker}

给定一行估计值 $\hat{Q}(s, \cdot) = (0.20, 0.90, 0.55, 0.10)$，三种启发式规则以不同方式分配探索概率：

::: {.cols .vc}
::: {.col}
- **贪心（$\epsilon = 0$）：** 把 $100\%$ 的概率放在当前经验最大者 $\mathrm{argmax}_a \hat{\mu}(a)$ 上。
- **$\epsilon$ 贪心：** 为每个动作预留 $\epsilon/m$ 的概率（$0.3/4 = 0.075$），不管它表现得多差。
- **Boltzmann（softmax）$\propto \exp(\hat{Q}/\beta)$：** 按估计值平滑地对动作排序，尝试接近最优的动作多于尝试极差的动作。
:::

::: {.col .fig}
![](../img/mdl-rl-exploration.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="为什么纯贪心会锁死在第一条有回报的摇臂上"}
[零探索的失效模式]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbb{E}\big[\textrm{Regret}_{\textrm{greedy}}(2000)\big] \approx 2000 \sum_{a=1}^{m} \frac{\mu_a}{\sum_b \mu_b}\,\Delta_a \approx 707$$

- **首次获胜彩票：** 从 $\hat{\mu}_0(a) = 0$ 出发，一旦任何摇臂 $a$ 返回 $1$，其经验均值 $\hat{\mu}(a) > 0$ 便永远胜过所有未试过的摇臂（$0$）。
- **彩票赔率：** 最优摇臂 $\mu_3 = 0.90$ 只有 $0.90 / 4.87 \approx 18.5\%$ 的运行赢得首次抽取。
:::

::: {.col .fig}
@fig:ch14-rl-greedy-lottery
:::
:::
:::

::: {.slide title="固定与退火 epsilon 贪心的遗憾"}
[线性税与对数衰减]{.kicker}

在 20 次 $2{,}000$ 拉动的运行中比较纯贪心、固定 $\epsilon = 0.1$ 与调和退火 $\epsilon_t = \min(1, 20/(t+1))，可以看清无向探索的代价：

@!qlearning-regret-and-the-linear-tax

- **固定 $\epsilon = 0.1$ 付出线性税：** 一次随机拉动损失平均差距 $0.90 - 0.487 = 0.413$，每次拉动花费 $0.1 \times 0.413 \approx 0.041$（其 $106$ 中位遗憾中的约 $83$），永不停止。
- **调和退火 $\epsilon_t = 20/t$ 达到 $O(\ln t)$ 遗憾：** 总共只做 $20 + 20\ln(2000/20) \approx 112$ 次随机拉动（约 $46$ 的探索代价，中位遗憾 $46$），但其常数 $20$ 必须针对 $\Delta_{\min}^{-2}$ 调好。
:::

::: {.slide title="不确定性下的乐观：置信上界"}
[用 Hoeffding 奖金引导探索]{.kicker}

不再盲目探索，**置信上界**（UCB）在每条经验均值上加一个不确定性奖金，并确定性地拉动最乐观的指数（Auer et al., 2002）：

$$a_t = \underset{a \in \mathcal{A}}{\mathrm{argmax}}\Bigg[\hat{\mu}(a) + \kappa\sqrt{\frac{\log t}{n(a)}}\Bigg]$$

- **Hoeffding 集中基础：** 对 $n$ 份独立的 $[0, 1]$ 奖励，$\Pr(\mu_a > \hat{\mu}_n(a) + h) \leq e^{-2nh^2}$；取 $h = \kappa\sqrt{\log t / n(a)}$，低估摇臂 $a$ 的概率被界定为 $t^{-2\kappa^2}$。
- **拉动摇臂的两个理由：** 或是其经验均值 $\hat{\mu}(a)$ 大（利用），或是其拉动计数 $n(a)$ 相对 $\log t$ 小（有向探索）。
:::

::: {.slide title="可视化 UCB 指数与拉动分配"}
[乐观如何淘汰差摇臂]{.kicker}

每条摇臂先拉一次以初始化 $n(a) \geq 1$ 后，UCB 把几乎全部拉动集中在最优摇臂上，同时让次优指数保持在 $\mu^*$ 之下：

::: {.cols .vc}
::: {.col}
- **收缩的不确定性条：** 在 (a) 中，奖金 $\kappa\sqrt{\log t / n(a)}$ 随拉动按 $n(a)^{-1/2}$ 衰减，空闲时只随 $\sqrt{\log t}$ 增长。
- **自平衡的指数：** 在 (b) 中，$\kappa = 0.5$ 下 $2{,}000$ 次拉动后，摇臂 3（$\mu^* = 0.90$）获得 $1{,}951$ 次拉动，而差摇臂在其置信上界降到 $0.90$ 以下后便不再被拉。
:::

::: {.col .fig}
![](../img/mdl-rl-ucb.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="后验采样（Thompson 采样）"}
[贝叶斯概率匹配]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mu_a \mid (w_a, n_a) \sim \mathrm{Beta}(1 + w_a,\; 1 + n_a - w_a)$$

- **共轭 Beta-Bernoulli 更新：** 均匀先验 $\mathrm{Beta}(1, 1)$ 在计入 $w_a$ 次胜与 $n_a - w_a$ 次负后得到 $\mathrm{Beta}(1 + w_a, 1 + n_a - w_a)$。
- **无需调参的概率匹配：** 每条摇臂抽取一个样本 $\tilde{\mu}_a$，拉动 $\mathrm{argmax}_a \tilde{\mu}_a$，与各摇臂为最优的后验概率相匹配。
:::

::: {.col .fig}
@fig:ch14-rl-thompson-beta
:::
:::
:::

::: {.slide title="在对数坐标上比较全部五条老虎机规则" layout="tight"}
[经验遗憾曲线]{.kicker}

::: {.cols .vc}
::: {.col}
在对数轴上绘制累积遗憾，把线性遗憾的规则（斜率 $1$）与对数遗憾的规则（趋于平坦）区分开来：

- **三倍的改进：** UCB（$\kappa = 0.5$）与 Thompson 采样最终的中位遗憾为 $30$–$38$，约为固定 $\epsilon = 0.1$（$106$）的三分之一，并低于退火 $\epsilon_t = 20/t$（$46$）。
:::

::: {.col}
@!qlearning-optimism-ucb-and-thompson-sampling
:::
:::
:::

::: {.slide title="对 UCB 探索系数的敏感性"}
[最坏情形保证与经验方差的对比]{.kicker}

在 40 次运行中扫描 $\kappa \in \{0.15, 0.50, \sqrt{2}\}$，解释了为什么理论上的 UCB1（$\kappa = \sqrt{2}$）在这个基准上落后于 $\kappa = 0.5$：

@!exploration-optimism-ucb-and-thompson-sampling-1

- **为什么 UCB1（$\kappa = \sqrt{2}$）在这里多花 $5\times$：** UCB 拉动摇臂 $a$ 直到 $\kappa\sqrt{\log t / n(a)} \approx \Delta_a$，故 $n(a) \propto \kappa^2 \log t / \Delta_a^2$；Hoeffding 界定的是最坏情形的伯努利方差 $1/4$，而这里的最优摇臂方差只有 $0.9 \times 0.1 = 0.09$。
- **为什么 $\kappa = 0.15$ 危险：** 虽然其中位遗憾只有 $8$，一次不走运的开局会让慢速运行陷在一条次优摇臂上（最大遗憾 $709$）；Thompson 采样无需调 $\kappa$ 即可自动适应。
:::

::: {.slide title="Lai-Robbins 信息论下界"}
[为什么没有算法能超越对数遗憾]{.kicker}

Lai 与 Robbins（1985）证明，任何一致的老虎机算法拉动每条次优摇臂 $a$ 的次数至少与 $\ln t$ 除以 KL 散度 $D(\mu_a \,\|\, \mu^*)$ 成比例：

$$\liminf_{t \to \infty} \frac{\mathbb{E}[n_t(a)]}{\ln t} \geq \frac{1}{D(\mu_a \,\|\, \mu^*)}, \qquad D(p \,\|\, q) = p\ln\frac{p}{q} + (1 - p)\ln\frac{1 - p}{1 - q}$$

- **区分接近最优的摇臂：** 对次优摇臂（$\mu_7 = 0.60$ vs. $\mu^* = 0.90$），$D(0.60 \,\|\, 0.90) = 0.311$，到 $t = 2000$ 时至少需要 $\ln(2000)/0.311 \approx 24.4$ 次拉动（约 $7.3$ 遗憾）。
- **速率最优性：** 对 $\Delta_a n_t(a)$ 求和可知 $\textrm{Regret}(t) = \Omega(\ln t)$ 不可再改进；UCB 与 Thompson 采样都达到这一最优的 $\Theta(\ln t)$ �长速率。
:::

::: {.slide title="MDP 中的深度探索：N 状态链"}
[当到达未知状态需要 k 步时]{.kicker}

::: {.cols .vc}
::: {.col}
- **随机游走的几何衰减：** 当动作 $1$ 前进、动作 $0$ 重置回状态 $0$ 时，到达状态 $N-1$ 需要连续 $N - 1$ 次正确移动（随机游走概率 $2^{-(N-1)}$）。
- **零初始化的 Q-learning：** 在收到第一个目标奖励之前，所有表项都是 $0$，$\epsilon$ 贪心如盲目的随机游走般徘徊。
:::

::: {.col .fig .big}
@fig:ch14-rl-chain-mdp
:::
:::
:::

::: {.slide title="乐观初始化与随机游走规模的对比"}
[多项式与指数探索]{.kicker}

把所有表项乐观地初始化为 $Q_0(s, a) = 1.0$（回报的上界）并纯贪心选择（$\epsilon = 0$），消除了指数级的随机游走瓶颈：

@!exploration-a-chain-of-states-1

- **为什么乐观系统地推进：** 对零奖励对的一次访问把 $Q(s, a)$ 更新到 $\gamma \max_{a'} Q(s', a') = \gamma < 1$ 附近，使其低于每个未试过的对（$1.0$），于是贪心选择系统地扫过整条链（$N = 20$ 时 $8$ 个回合，随机则需 $46{,}000$）。
:::

::: {.slide title="计数奖金与 FrozenLake 上的覆盖率" layout="tight"}
[从确定性链到随机网格]{.kicker}

::: {.cols .vc}
::: {.col}
在随机的 MDP 上，一次访问无法识别 $P(\cdot \mid s, a)$；而在小的确定性网格上，即使随机的平局打破也能覆盖大多数对：

- **基于计数的 UCB 奖金：** 在 Bellman 备份的奖励中加入 $c / \sqrt{n(s, a)}$，驱使智能体走向访问不足的对，达到 $\tilde{O}(\sqrt{T})$ 遗憾（Jin et al., 2018）。
- **平静 FrozenLake 的覆盖率：** 由于目标只有 6 步之遥，贪心的平局打破尝试了 $93\%$ 的可用对，在 $19/20$ 个种子中解决平静湖面，同时赢得 $60\%$ 的训练回合。
:::

::: {.col}
@!exploration-exploration-in-mdps-3
:::
:::
:::

::: {.slide title="验证器任务上的分组探索"}
[上下文老虎机与 LLM 后训练中的 pass@K]{.kicker}

在基于分组的策略优化中（例如 §{sec_baselines} 中的 GRPO），学习器对每个提示 $x$ 从 $\pi_\theta(\cdot \mid x)$ 采样 $K$ 个回答，并朝胜过组平均的回答更新：

$$P(\text{所有 } K \text{ 个回答得分相同}) = (1 - p)^K + p^K, \qquad p = \pi_\theta(\textrm{正确} \mid x)$$

@!exploration-exploration-on-the-verifier-task

- **零信号分组：** 当全部 $K$ 个回答都失败（$(1-p)^K$）或全部成功（$p^K$）时，每个优势都为零；策略只能通过自身的采样概率 $\text{pass@}K = 1 - (1 - p)^K$ 进行探索。
:::

::: {.slide title="概念检查：遗憾界与探索"}
[检验你的理解]{.kicker}

完成这三道定量的探索问题：

1. **近处与远处的次优臂：** 在 $t = 2000$ 的 Lai-Robbins 界下（$\ln 2000 \approx 7.6$），$0.60$ 臂（$D = 0.31$）需要约 $24$ 次拉动。$0.25$ 臂有 $D(0.25 \,\|\, 0.90) \approx 1.19$；它需要多少次拉动，哪条臂贡献的累积遗憾更多？
2. **Thompson 采样的概率：** 臂 A 在 $4$ 次拉动中胜出 $3$ 次（$\mathrm{Beta}(4, 2)$），臂 B 未被尝试（$\mathrm{Beta}(1, 1)$）。Thompson 采样拉动未尝试臂 B 的概率是多少？
3. **LLM 探索的分组大小：** 在一个可回答的提示上 $p = 0.125$，最小的分组大小 $K$ 是多少，使得 $K$ 个回答的组至少有 $50\%$ 的时间得分混合（并非全部相同）？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. $0.25$ 臂需要约 $7.6 / 1.19 \approx 6.4$ 次拉动。其遗憾为 $6.4 \times 0.65 \approx 4.2$，而 $0.60$ 臂的代价为 $24.4 \times 0.30 \approx 7.3$——接近最优的臂反而带来更多总遗憾，因为它们需要更长时间才能被区分。
2. 对 $X \sim \mathrm{Beta}(4, 2)$ 与 $U \sim \mathrm{Uniform}(0, 1)$，$\Pr(U > X) = \mathbb{E}[1 - X] = 1 - \frac{4}{4+2} = 1/3$。
3. 需要 $1 - (0.875^K + 0.125^K) \geq 0.5$：当 $K = 5$ 时，$1 - 0.513 = 0.487 < 0.5$；当 $K = 6$ 时，$1 - 0.449 = 0.551 \geq 0.5$，故 $K = 6$（或经由 $\ln 2 / p \approx 5.5$）。
:::
:::

::: {.slide title="小结：多臂老虎机与探索"}
[核心要点]{.kicker}

| 策略 | 动作选择规则 | 遗憾缩放与实际权衡 |
|:--|:--|:--|
| **纯贪心** | $\mathrm{argmax}_a \hat{\mu}(a)$ | $\Theta(t)$ 线性遗憾；锁定在第一条有回报的臂上 |
| **固定 $\epsilon$ 贪心** | 以概率 $\epsilon$ 随机，否则 $\mathrm{argmax}_a \hat{\mu}(a)$ | $\Theta(\epsilon t)$ 线性遗憾；永远在已知的差臂上浪费拉动 |
| **退火 $\epsilon_t \propto 1/t$** | 以概率 $\min(1, c/t)$ 随机 | 若 $c \gtrsim m/\Delta_{\min}^2$ 则 $O(\ln t)$，但需要知道 $\Delta_{\min}$ |
| **UCB** | $\mathrm{argmax}_a [\hat{\mu}(a) + \kappa\sqrt{\log t / n(a)}]$ | $O(\ln t)$，与 Lai-Robbins 界匹配；对尺度 $\kappa$ 敏感 |
| **Thompson 采样** | 采样 $\tilde{\mu}_a \sim \mathrm{Beta}(1+w_a, 1+n_a-w_a)$，拉动最大者 | $O(\ln t)$ 最优速率，零调参超参数 |
| **乐观初始化 / 奖励** | $Q_0(s, a) = R_{\max}$ 或 $r + c/\sqrt{n(s, a)}$ | 在链上以 $O(N)$ 定向扫描取代 $\Theta(2^N)$ 随机游走时间 |
:::

