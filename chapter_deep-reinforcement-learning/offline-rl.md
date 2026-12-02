# 离线强化学习
:label:`sec_offline`

本章到目前为止每种方法都还能尝试各种操作。当 Q-learning 高估了一个动作时，智能体最终会尝试它，看到发生了什么，并纠正自己的表格；:numref:`sec_model_based` 的规划者只在它自己回合访问过的那些状态附近信任它学到的模型，并在需要时收集更多回合。现在假设再也没有新的回合了。一家医院有几年的治疗记录，却不会对患者实验。一家公司有去年部署的推荐器留下的日志。一个机器人实验室有数小时的遥操作演示。能不能仅从这样的固定记录学习出一个策略，它有多好？

一条记录是由某个*行为策略* $\pi_e$ 收集的，Q-learning 的目标并不依赖于是谁选择了那个动作，所以我们可以对这些被记录的转移使用 Q-learning。难点在下一步。要优于行为策略，学习到的策略必须更偏好那些行为策略很少尝试过的动作，而这些动作的价值只基于最少的样本。目标中的最大值挑选了最大的估计，而最大的估计往往是最幸运的，而且永远不会有新的试验去检验它们。解决办法叫作*pessimism*，它会根据一个估计所依赖的数据有多少而保持怀疑；它正是 :numref:`sec_exploration` 中推动探索的那种乐观的镜像。

我们在 :numref:`sec_valueiter` 的湿滑冰面上工作，那里已知精确的最优解，以便任何学习到表预测的值都能与真值核对。我们先问哪些更新规则能在任何程度上使用另一个策略的数据；然后我们在两条固定日志上学习，量化预测超过任何策略能获得的程度，并看看悲观主义能修复什么、何时又没有必要。

```{.python .input #offline-rl-which-data-may-drive-which-update}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #offline-rl-which-data-may-drive-which-update}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #offline-rl-offline-reinforcement-learning-1}
%%tab pytorch, jax
import gymnasium as gym
```

## 从固定记录中学习

### 可以使用另一个策略数据的目标

前两章的更新规则归入两类。策略梯度是在当前策略自身轨迹上的一个期望，所以来自另一个策略的样本估计的是不同的量。因此 REINFORCE 和 actor-critic 是*在策略*（on-policy），而 PPO 只是用批次上的概率比去修正每个动作的概率，才把一个批次跨越几轮。Q-learning 的目标 $r + \gamma \max_{a'} \hat{Q}(s', a')$ 取决于环境对 $(s, a)$ 的回应，而不取决于选择了 $a$ 的策略。因此，由较早策略、另一个智能体或一条固定日志收集的转移，是同一备份的一个有效样本，而 Q-learning 是*离策略*（off-policy）。 :numref:`fig_rl_data_rules` 把三种数据使用方式并排展示。

![三种数据状况。（a）同策略：每个批次来自当前策略，更新后就过期了；PPO 的比例允许复用几轮。（b）异策略：缓冲保留更早的转移，因为贝尔曼目标不依赖收集它的策略。（c）离线：用固定数据集反复遍历，没有新的转移能检验部署策略选择的那些动作。](../img/mdl-rl-data-rules.svg)
:label:`fig_rl_data_rules`

SARSA 是 :numref:`sec_qlearning` 中 Q-learning 的同策略近亲，它在 $s'$ 时行为策略实际采取的那个动作 $a'$ 上做自举，而不是最优那个。我们从 :numref:`sec_qlearning` 再陈述它的时序差分误差：

$$\delta_{\textrm{SARSA}} = r + \gamma\, Q(s', a') - Q(s, a).$$
:eqlabel:`eq_sarsa`

对 $a' \sim \pi_e(\cdot \mid s')$ 求平均，这个目标就是 $\pi_e$ 的贝尔曼期望备份，因此 SARSA 学习的是 $Q^{\pi_e}$，即收集数据时那个策略的价值。一条来自别人的日志只能教 SARSA 关于那个人。Q-learning 从任何日志都能学到 $Q^*$，而 :numref:`sec_qlearning` 中的练习 :exref:`ex_qlearning-cliff-walking` 在悬崖上把两者并排展示。

异策略并不意味着任何数据都可以用。Q-learning 表格中的一项，只有其后面的转移足够好，它才好；所以贪心策略在它到达的每个状态上选择的那对，都必须被尝试过，并且尝试得足够多以便估计。这个要求被称为*覆盖条件*。在线上，智能体会通过前往估计不确定的地方来修复覆盖不足。而在*离线强化学习*中，智能体拿到的是一份固定的数据集，别的什么也没有 :cite:`Levine.Kumar.Tucker.ea.2020`，所以日志的覆盖就是全部。

### 两条湿滑冰面的日志

湿滑冰面有 16 个格子和 4 个动作。有 11 个格子既不是洞也不是目标，所以智能体可以在 44 个状态-动作对中行动，而且约有三分之二的移动会横向滑两下。实验者知道冰面的转移表，把它读入 `d2l.TabularMDP`，即 :numref:`sec_mdp` 中的数组 $P(s' \mid s, a)$ 和 $r(s, a)$；下面的学习者从不看到它。我们画出两类各 40 条日志：

```{.python .input #offline-rl-sarsa-one-symbol-the-opposite-rule-1}
%%tab pytorch, jax
gamma, num_datasets = 0.95, 40      # discount; logs of each kind
env = gym.make('FrozenLake-v1', is_slippery=True)
mdp = d2l.TabularMDP.from_gym(env, gamma)
```

由 :numref:`sec_valueiter` 在真实模型上做价值迭代，给出了标尺：任何策略都无法从起始格子赚得超过 $V^*(s_0)$。 `greedy` 把动作价值表变成贪心策略，写成动作概率表，并像 `d2l.epsilon_greedy` 一样把平局平均分摊；如果一个规则把所有平局都送到第一个动作，那么从每一行全零都会向左走。 `mdp.policy_value` 通过求解 :numref:`sec_valueiter` 的线性贝尔曼方程 $V^\pi = (I - \gamma P_\pi)^{-1} r_\pi$ 来精确评估这样一个表。一个策略*能赚到*的任何值，都是这样算出来的，而且不需要 rollout。

```{.python .input #offline-rl-the-experiment-with-a-behavior-cloning-bar-3}
%%tab pytorch, jax
V_star = d2l.value_iteration(mdp, num_iters=1000)[-1]
Q_star = mdp.backup(V_star)

def greedy(Q):
    """The greedy policy of Q as a table of probabilities, ties split
    evenly, the rule of d2l.epsilon_greedy."""
    best = Q == Q.max(axis=1, keepdims=True)
    return best / best.sum(axis=1, keepdims=True)

print(f'V*(s0) = {V_star[0]:.3f}')
```

第一种日志来自一个完全不称职的智能体：500 个均匀随机动作的回合。它到处尝试所有动作，却很少到达目标。第二种来自一个称职但不够完美的操作者：100 个在 $Q^*$ 上以 $\epsilon = 0.2$ 做 $\epsilon$-greedy 动作的回合，所以操作者以概率 $0.8 + 0.2/4 = 0.85$ 采取最佳动作，其余随机。我们称它为*narrow*日志，因为它把样本集中在操作者的选择上。 `make_log` 用 `d2l.rollout` 收集日志，后者运行一个策略完成整个回合，并返回作为 `d2l.Batch` 的转移，其字段为 `obs`、`act`、`rew`、`next_obs` 和 `term`；种子固定了日志。 `count` 统计 $n(s, a)$，即日志尝试每个状态-动作对的次数。每个 `logs` 条目也带有行为者的动作概率表，以便我们能评估行为本身：

```{.python .input #offline-rl-distribution-shift-measured}
%%tab pytorch, jax
def make_log(env, behavior, num_episodes, seed):
    """A fixed log: complete episodes of behavior(obs, rng), seeded."""
    env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    return d2l.rollout(env, behavior, num_episodes, rng)

def count(batch, shape=(16, 4)):
    """n(s, a): how often the log tried each state-action pair."""
    n = np.zeros(shape)
    np.add.at(n, (batch.obs, batch.act), 1)
    return n

def uniform(s, rng):
    return int(rng.integers(4))

def expert_eps(s, rng):          # the operator: epsilon-greedy on Q*, 0.2
    return d2l.epsilon_greedy(Q_star[s], 0.2, rng)

logs = {'uniform': (uniform, np.full((16, 4), 1 / 4), 500),
        'narrow': (expert_eps, 0.8 * greedy(Q_star) + 0.2 / 4, 100)}
live = np.isin(env.unwrapped.desc.flatten(), [b'S', b'F'])  # 11 cells
for name, (behavior, pi_e, num_episodes) in logs.items():
    batch = make_log(env, behavior, num_episodes, seed=0)
    n = count(batch)[live]
    print(f'{name:>7}: {len(batch):,} transitions, {(n > 0).sum()}/{n.size} '
          f'pairs tried, median support {np.median(n):.0f}; '
          f'behavior earns {mdp.policy_value(pi_e)[0]:.3f}')
```

随机智能体从起始格子赚得 $0.008$，约为最优解 $0.180$ 的五分之一，但它 500 个回合尝试了每一个可行的对，一个典型对约尝试了四十次。操作者从一半长度的日志赚得 $0.087$，大约是一半的最优解；它把样本堆在自己的选择上，留下两个对没试，给典型对只放了八个样本。覆盖与胜任正好相反，两个日志就卡在两端。

### 对精确最优解的分布偏移

`offline_q_sweeps` 打乱被记录的转移，用 `d2l.q_learning` 中的递减步长 $1/(1 + 0.1\, n)$ 应用 :numref:`sec_qlearning` 的更新，其中 $n$ 统计这个对已有的更新次数，然后重复 200 次扫描：

```{.python .input #offline-rl-the-experiment-with-a-behavior-cloning-bar-1}
%%tab pytorch, jax
def offline_q_sweeps(batch, gamma, num_sweeps=200, shape=(16, 4), seed=0):
    """The Q-learning loop of d2l.q_learning, step 1 / (1 + 0.1 n(s, a)),
    swept over the fixed log in a fresh random order each time."""
    Q, visits = np.zeros(shape), np.zeros(shape)
    rng = np.random.default_rng(seed)
    for _ in range(num_sweeps):
        for i in rng.permutation(len(batch)):
            s, a, s2 = batch.obs[i], batch.act[i], batch.next_obs[i]
            visits[s, a] += 1
            Q[s, a] += (batch.rew[i] + gamma * (1 - batch.term[i])
                        * Q[s2].max() - Q[s, a]) / (1 + 0.1 * visits[s, a])
    return Q
```

每次扫描都回访同样的转移，因此表收敛到一个只依赖日志本身的不动点。把日志数到一组估计模型：$\hat{P}(s' \mid s, a)$ 是 $(s, a)$ 的尝试中落入 $s'$ 的比例，$\hat{r}(s, a)$ 是它们的平均奖励。不动点就是这个*经验 MDP*的最佳动作价值表，即 :numref:`sec_qlearning` 中的确定性等价表。`offline_q` 直接通过在统计好的模型上做价值迭代来算它。它的参数 `kappa` 是每对的惩罚，在每次备份中减去，在我们转向悲观主义之前它是零。一个从未尝试过的对有一行全零，所以它通向任何地方也无从是价值。把惩罚钳到零，即这个湖上任何策略能有的最小价值（因为奖励不会为负），就能让惩罚不把值压下去。有了正的 `kappa`，函数还会对从未尝试过的对施加无限惩罚，但钳子会把它还到同一零的地板上，所以悲观主义让从未尝试过的对留在天真表已经放在那里的位置：

```{.python .input #offline-rl-distribution-shift-against-the-exact-optimum-1}
%%tab pytorch, jax
def offline_q(batch, gamma, kappa=0.0, num_iters=500, shape=(16, 4)):
    """Where offline Q-learning with decaying steps converges: value
    iteration on the log's empirical MDP. kappa > 0 subtracts
    kappa / sqrt(n(s, a)) inside every backup, distrusts untried pairs
    entirely, and clips at zero, the floor this environment guarantees."""
    n = count(batch, shape)
    P, r = np.zeros(shape + shape[:1]), np.zeros(shape)
    np.add.at(P, (batch.obs, batch.act, batch.next_obs), 1)
    np.add.at(r, (batch.obs, batch.act), batch.rew)
    m = np.maximum(n, 1)                         # untried: rows of zeros
    mdp_hat = d2l.TabularMDP(P / m[..., None], r / m, gamma)
    penalty = np.where(n > 0, kappa / np.sqrt(m),
                       np.inf if kappa > 0 else 0.0)
    Q = np.zeros(shape)
    for _ in range(num_iters):
        Q = np.maximum(mdp_hat.backup(Q.max(axis=1)) - penalty, 0.0)
    return Q
```

循环和直接解法会一致吗？我们在第一条均匀日志上运行两者：

```{.python .input #offline-rl-distribution-shift-against-the-exact-optimum-2}
%%tab pytorch, jax
batch = make_log(env, uniform, 500, seed=0)
Q_loop, Q_solve = offline_q_sweeps(batch, gamma), offline_q(batch, gamma)
print(f'largest difference between the two tables: '
      f'{np.abs(Q_loop - Q_solve).max():.3f}')
print(f'their greedy policies earn {mdp.policy_value(greedy(Q_loop))[0]:.3f}'
      f' and {mdp.policy_value(greedy(Q_solve))[0]:.3f}')
```

两个表在每一项上差不到百分之一，而它们的贪心策略赚得相同。循环每次对一条日志要花秒，直接解法只要毫秒，所以下面的实验都调用 `offline_q`。练习 :exref:`ex_offline-rl-dataset-size` 问表剩下的误差如何随日志大小收缩。

第二个学习器来自 :numref:`sec_imitation` 的行为克隆，它拟合收集了日志的那条策略。在一个表上，交叉熵训练能恢复日志在每个状态上的动作频率，因此 `clone_policy` 会统计它们，并在日志从未访问过的状态上以均匀方式行动。克隆预测的是日志取得的结果，也就是其回合的平均折扣回报：

```{.python .input #offline-rl-the-experiment-with-a-behavior-cloning-bar-2}
%%tab pytorch, jax
def clone_policy(batch, shape=(16, 4)):
    """Behavior cloning on a table: the log's empirical action
    distribution, uniform wherever the log is silent."""
    n = count(batch, shape)
    total = n.sum(axis=1, keepdims=True)
    return np.where(total > 0, n / np.maximum(total, 1), 1 / shape[1])
```

对每种日志的 40 条，我们都拟合了无惩罚的天真表和克隆，并记录每个在起始格子上的预测以及它的策略能赚多少。 `fit_and_score` 对表格做这些事，可用任意惩罚 `kappa`，而 `Batch` 方法 `episode_returns` 给出每条日志回合的折扣回报，也就是克隆的预测：

```{.python .input #offline-rl-the-experiment-with-a-behavior-cloning-bar-4}
%%tab pytorch, jax
def fit_and_score(batches, kappa=0.0):
    """Per log: the table's own prediction max_a Q(s0, a) and the exact
    value of its greedy policy."""
    fits = [offline_q(batch, gamma, kappa) for batch in batches]
    return (np.array([Q[0].max() for Q in fits]),
            np.array([mdp.policy_value(greedy(Q))[0] for Q in fits]))

datasets, pred, value = {}, {}, {}   # predicted and earned values
for name, (behavior, _, num_episodes) in logs.items():
    datasets[name] = [make_log(env, behavior, num_episodes, seed)
                      for seed in range(num_datasets)]
    pred[name, 'naive'], value[name, 'naive'] = fit_and_score(datasets[name])
    pred[name, 'clone'] = np.array(
        [batch.episode_returns(gamma).mean() for batch in datasets[name]])
    value[name, 'clone'] = np.array(
        [mdp.policy_value(clone_policy(batch))[0]
         for batch in datasets[name]])
```

`summary` 在 40 条日志上打印中位数，以及预测超过最优值和学习者自身精确值的那些日志；`tally` 统计在多少条日志上，一个学习者的策略能比另一个赚得多、更少，还是一样多：

```{.python .input #offline-rl-the-experiment-with-a-behavior-cloning-bar-5}
%%tab pytorch, jax
def summary(pred, value, v_star):
    """Medians; on how many logs the prediction exceeds V*(s0) and the
    exact value of the learner's own policy."""
    return (f'predicts {np.median(pred):.2f}, earns '
            f'{np.median(value):.2f}; above V* on {(pred > v_star).sum():2d}'
            f', above own value on {(pred > value + 1e-9).sum():2d}')

def tally(value, other):
    """On how many logs value is higher, lower, equal to other."""
    diff = value - other
    return (diff > 1e-9).sum(), (diff < -1e-9).sum(), (abs(diff) <= 1e-9).sum()

for name in logs:
    for arm in ['clone', 'naive']:
        print(f'{name:>7} {arm}: ' + summary(pred[name, arm],
                                             value[name, arm], V_star[0]))
    wins = tally(value[name, 'naive'], value[name, 'clone'])[0]
    print(f'{"":>7} the naive table beats the clone on {wins} of '
          f'{num_datasets} logs')
```

在均匀日志上，天真表在 40 条中的 36 条上比它自己的策略赚得多，在 28 条上比任何策略能赚得多；中位数预测约为 $0.20$，超过最优值 $0.18$。在窄日志上差距更大：预测在 39 条中超过 $V^*$，中位数是 $0.25$，而策略只能赚约 $0.1$。把学习者预测的与它自己的策略能赚得相比，是离线强化学习的标准诊断，而在深度网络中这个差距可能大得多 :cite:`Fujimoto.Meger.Precup.2019`。

膨胀的预测从哪里来？我们取第一条窄日志，把每个被尝试过的可行对，在其支持度 $n(s, a)$ 上，与天真表的误差 $\hat{Q}(s, a) - Q^*(s, a)$ 一起画出，并标记贪心策略在每个格子上选择的对（两个动作平局时 `argmax` 标第一个，而 `greedy` 分摊平局；在这些日志上，平局很少）：

```{.python .input #offline-rl-the-experiment-with-a-behavior-cloning-bar-6}
%%tab pytorch, jax
batch = datasets['narrow'][0]
n, Q = count(batch), offline_q(batch, gamma)
err, tried = Q - Q_star, live[:, None] & (n > 0)
cells = np.flatnonzero(live)
picks = Q[cells].argmax(axis=1)
print('picks with n <= 5: ' + ', '.join(
    f'cell {s} (n = {n[s, a]:.0f}, {err[s, a]:+.2f})'
    for s, a in zip(cells, picks) if n[s, a] <= 5))
d2l.plot([n[tried], n[cells, picks]], [err[tried], err[cells, picks]],
         xlabel='samples of the pair in the log, n(s, a)',
         ylabel='error of the naive table', legend=['pair', 'greedy pick'],
         xscale='log', fmts=('C0o', 'C1^'), figsize=(5, 3.5))
```

有超过二十个样本的每一对都在向上出错，大约每处错 $0.05$ 到 $0.15$。它们自己的转移估计得很好，但它们的目标从后续格子的价值自举，而那些价值带有后面的格子们的误差，而每次后续备份中的最大值又把它们往上调。约十个样本以下，误差在两个方向上扩散，从 $-0.15$ 到 $+0.26$，而贪心策略薄支持的选择包含了图中最大的两个误差：有两个选择只基于两个样本，一个基于五个，而它们被高估了 $0.26$ 和 $0.20$，超过了本身的最优值。一次日志可能是巧合，所以我们将所有 40 条窄日志的选择池起来，把那些基于一到五个样本的选择与所有样本很少被支持的对比较：

```{.python .input #offline-rl-distribution-shift-against-the-exact-optimum-3}
%%tab pytorch, jax
pick_n, pick_err, all_n, all_err = [], [], [], []
for batch in datasets['narrow']:
    n, Q = count(batch), offline_q(batch, gamma)
    picks = Q[cells].argmax(axis=1)
    pick_n.append(n[cells, picks])
    pick_err.append((Q - Q_star)[cells, picks])
    all_n.append(n[live].ravel())
    all_err.append((Q - Q_star)[live].ravel())
pick_n, pick_err, all_n, all_err = map(
    np.concatenate, (pick_n, pick_err, all_n, all_err))
thin, thin_all = (pick_n >= 1) & (pick_n <= 5), (all_n >= 1) & (all_n <= 5)
print(f'greedy picks resting on 1 to 5 samples: {thin.mean():.0%} of picks')
print(f'their median error {np.median(pick_err[thin]):+.2f}; all pairs '
      f'with 1 to 5 samples {np.median(all_err[thin_all]):+.2f}')
```

大约四分之一的贪心策略选择只基于五个或更少的样本，而这些选择被高估了约 $0.2$，是只有很少样本时典型误差的两到三倍。最大值不会随机选择薄支持的对。它选择那些错误碰巧为正的薄支持对，即 :numref:`subsec_dqn-max-bias` 中的最大化偏差，而下一次备份把这些膨胀后的值传给前面的格子。日志包含的那些动作与学习后策略采取的那些动作之间的不匹配，就叫作*分布偏移*。在线上，它自己会纠正：智能体会尝试那个被高估的动作，收集那些让它的价值下降的转移，然后继续。离线时，日志不会改变，所以误差就留在那里了。

### 克隆与拼接

克隆几乎校准了。它的预测是日志自己的平均回报，是对行为价值的无偏估计，而克隆的价值很接近；预测在约一半日志上高于克隆的价值，在其余上低于。在均匀日志上，同样的性质正是它的弱点：它复现了一条随机游走，赚得 $0.01$。

天真表在所有 40 条均匀日志上都超过克隆，并从那些收集者赚得 $0.008$ 的数据上赚得约 $0.14$，即最优解的三分之二。原因在于每转移的备份。假设一条随机回合到达第 10 格然后掉进洞，而另一条从不同路线到达第 10 格并滑向目标 (:numref:`fig_rl_stitching`)。备份把第 10 格用第二条回合的延续来估值，并把它沿第一条回合的路径往回传，合成了一条没有一条回合走过的路径。这种合成叫作*拼接*，正是它让离线 Q-learning 能优于收集自己数据的策略。在窄日志上，克隆成了强基线：它复制了一个赚得 $0.087$ 的操作者，自己也赚约 $0.09$，而天真表由于被薄支持的选择误导，只在 40 条中 27 条上超过它。

![在冰面上拼接。 (a) 两条被记录的回合都通过第 10 格（以方框标出）。第一条（蓝色）从左边边缘下来，掉进洞 11；第二条（橙色）从最上面一行来，继续到目标。 (b) 每转移的备份把第一条回合的路径和第二条回合的延续拼接起来，一条没有被记录的回合走过。](../img/mdl-rl-stitching.svg)
:label:`fig_rl_stitching`

## 悲观主义

### 双臂老虎机的手工演算

在改动湖上学习器之前，我们先处理最小的那个例子。一条双臂老虎机的离线日志包含对第一条臂的 100 次拉动，每次总是带来 $1/2$；还有对第二条臂的 1 次拉动，以概率 $1/4$ 带来 $1$，否则带来 $0$。假设那次拉动带来 $1$，而这件事发生的概率是四分之一。经验均值最高的臂于是是第二条，以 $1$ 对 $0.5$；选择它平均能赚得 $0.25$。

一个*置信下界*会从每个经验均值 $\hat{r}(a)$ 减去一个随该臂拉动次数 $n(a)$ 收缩的半径。用奖励在 $[0, 1]$ 上的 Hoeffding 不等式，得到半径

$$b(a) = \sqrt{\frac{\log(2K/q)}{2\, n(a)}}$$

在 $K$ 条臂与失败概率 $q$ 下：在至少有概率 $1 - q$ 时，每条臂的真实均值都与其经验均值之差不超过 $b(a)$。当 $K = 2$ 且 $q = 0.1$ 时，$b(1) = \sqrt{\log 40 / 200} \approx 0.136$，$b(2) = \sqrt{\log 40 / 2} \approx 1.358$。于是臂 1 的下界是 $0.5 - 0.136 = 0.364$，臂 2 的下界是 $1 - 1.358 = -0.358$，该规则于是选择了臂 1 :cite:`Rashidinejad.Zhu.Ma.ea.2021`。把那次拉动可能带来的收益平均起来，经验最好的臂能赚得 $\frac34 \cdot 0.5 + \frac14 \cdot 0.25 \approx 0.44$，而下界规则每次都能赚得 $0.5$。

悲观主义是有代价的。如果臂 2 平均带来 $0.7$，而它的经验均值是 $0.7$，该规则会一直拒绝它，直到 $0.7 - \sqrt{\log 40 / (2 n_2)}$ 超过 $0.364$，这第一次发生在 $n_2 = 17$ 次拉动时。一个悲观学习者会放弃好的动作，直到数据为它们担保。

### 惩罚一行

湖上学习器接受同样的治疗。天真表的每一项都平均了 $n(s, a)$ 个噪声目标，因此它的采样误差像 $1/\sqrt{n(s, a)}$ 一样缩小。有了 $\kappa > 0$，`offline_q` 在每次备份中减去 $\kappa/\sqrt{n(s, a)}$ 并把结果钳到零，

$$Q(s, a) \leftarrow \max\Big( \hat{r}(s, a) + \gamma \sum_{s'} \hat{P}(s' \mid s, a) \max_{a'} Q(s', a') - \frac{\kappa}{\sqrt{n(s, a)}},\ 0 \Big).$$
:eqlabel:`eq_offline_pessimistic`

更新本身是天真的；唯一的区别是惩罚，它在日志最薄的地方最大。一个从未尝试过的对，有惩罚与否，都停在零的地板上。这种形式是悲观价值迭代 :cite:`Jin.Yang.Wang.2021` 的表格版本。这里 $\kappa$ 是一个自由尺度，而不是 Hoeffding 不等式的常数，因为一条对的目标从同一条估计出来的后继自举，彼此并不独立。

惩罚映照出 :numref:`sec_exploration` 中上界奖金规则的那个奖金，而后者选出最大的 $\hat{\mu}(a) + \kappa\sqrt{\log t / n(a)}$. 两个项都像 $1/\sqrt{n}$ 一样收缩；它们符号相反，因为它们的反馈相反。在线上，乐观估计把智能体送到去尝试那个动作，而试验修正了估计。离线时不可能有试验，于是同样的不确定性被减去，只有在数据支持时才选择动作。

### 窄数据与均匀数据

现在我们在同一条 80 条日志上，重新运行 `offline_q`，即那个带 $\kappa = 0.1$ 的备份 :eqref:`eq_offline_pessimistic`：

```{.python .input #offline-rl-kappa-over-root-n}
%%tab pytorch, jax
kappa = 0.1
for name in logs:
    pred[name, kappa], value[name, kappa] = fit_and_score(datasets[name],
                                                          kappa)
    print(f'{name:>7} kappa {kappa}: ' + summary(
        pred[name, kappa], value[name, kappa], V_star[0]))
    better, worse, tied = tally(value[name, kappa], value[name, 'naive'])
    print(f'{"":>7} against naive: better on {better}, worse on {worse}, '
          f'tied on {tied}; beats the clone on '
          f'{tally(value[name, kappa], value[name, "clone"])[0]}')
```

在窄日志上，悲观主义做了那个老虎机承诺的事。预测从 $0.25$ 降到约 $0.13$，只在 4 条日志上超过最优值。策略在 40 条日志中 29 条上比天真表赚得多，1 条少，中位数约为 $0.14$，并在 40 条中 39 条上超过克隆。

在均匀日志上，同一个惩罚消除了高估，没有预测超过最优值，但它在 40 条日志中 28 条上降低了回报，在 4 条上提高了。由于每个动作都被尝试了好几十次，很少有幸运的估计值得保护，而一个逐对不同的惩罚只改变哪个被充分支持的动作看起来最好。悲观离线学习的理论说，期望在哪个结果：下界学习者的保证需要日志覆盖*最优*策略的那些对，而不是所有对 :cite:`Rashidinejad.Zhu.Ma.ea.2021`。窄日志覆盖最优策略的选择很厚，其他都很薄，这就是悲观主义有帮助的地方；均匀日志覆盖一切，天真表不需要保护。

### 选择惩罚

$\kappa$ 应该多大？更大的数值让表更保守，我们在同一条日志上试了 $\kappa = 0.3$：

```{.python .input #offline-rl-choosing-the-penalty}
%%tab pytorch, jax
kappa = 0.3
for name in logs:
    p, v = fit_and_score(datasets[name], kappa)
    better, worse, _ = tally(v, value[name, 'naive'])
    print(f'{name:>7} kappa {kappa}: predicts {np.median(p):.2f}, earns '
          f'{np.median(v):.2f}; against naive better on {better}, '
          f'worse on {worse}')
```

在 $\kappa = 0.3$ 时，起始值在近乎每条日志上都被驱动到零，策略在 40 条窄日志中输给天真表，也在全部 40 条均匀日志上输给它。原因在于惩罚在每次备份中都被收取，而一个值是一条路径上的折扣和。即使在路径上每个对都有超过一千个样本时，即使界也保持在 $\kappa = 0.3$ 时的 $V^*(s_0) = 0.18$ 以下。而 100 个回合的日志在起始格子上持有几百个样本，更后面则更少。虽然有了来自同一操作者的五倍数据，每步收取也会缩小 $\sqrt{5}$；在最优路径上大多数对只持有几百个样本，少于界所要求的千，而即便如此，正如练习 :exref:`ex_offline-rl-how-much-pessimism` 所显示的，$\kappa = 0.3$ 在那里并不造成多少伤害：实际收取的已经很少。惩罚必须与数据的量相称，所以选择 $\kappa$ 是一个模型选择问题。

### 校准与模型选择

上面所有的比较都用了实验者的对冰面精确的模型，而没有离线部署有。一次部署有日志，它必须从那条日志本身，为每个 $\kappa$ 或每个学习表，估计一个候选策略会有多好。一个估计器把被记录的回合按每个动作在候选策略与行为策略下的概率比加权。它的权重是一条回合内这些比的连乘积，就是 :numref:`sec_ppo` 中连乘积方差会随 horizon 增长的那一个，而对于贪心候选，多数回合得到权重零。另一个在日志中留出部分的经验 MDP 上评估候选，这只有在该部分覆盖候选选择的地方是可靠的。可以部分检查校准：一个预测超过它自己日志中最好折扣回报的表就有问题。在冰面上这个检查从不触发：每条日志最好的回合都大约带来 $0.5$ 或更多，高于本节的每一个预测。练习 :exref:`ex_offline-rl-what-you-cannot-measure` 在均匀日志上试两种估计。

## 超越表格

### 约束策略或约束价值

连续状态与动作就没有计数了，但本节的两个回应仍然是：把策略保持在日志支持的那些动作附近，或把那些动作的价值压下来。第一个是 :numref:`sec_regularized` 的 KL 正则化目标，以行为策略为参考。在每个状态，策略最大化

$$\mathbb{E}_{a \sim \pi(\cdot \mid s)}\big[\hat{Q}(s, a)\big] - \beta\, D_{\textrm{KL}}\big(\pi(\cdot \mid s) \,\Vert\, \pi_e(\cdot \mid s)\big),$$

而一个日志从未采取的动作带有无限惩罚。在实践中 $\pi_e$ 是未知的，于是被日志取代。以 TD3+BC 为例，它给演员的目标加了一个项：该项是策略动作与日志中动作之间的平方距离 :cite:`Fujimoto.Gu.2021`。去掉一个常数，平方距离就是日志动作在以策略动作为中心的高斯下的负对数似然，因此该项是另一方向的样本估计，即 $D_{\textrm{KL}}(\pi_e \Vert \pi)$。直接偏好优化，它关闭了下一节，从一对响应之间在同一约束下的固定数据集学习，把一个参考策略放在 $\pi_e$ 的角色上。

第二个回应把 $\kappa/\sqrt{n}$，需要计数，换成一个只需要网络输出的惩罚。保守 Q-learning（CQL）在时序差分损失上加了一个项，把某条被记录状态的各动作价值拉下来，同时把被记录动作的价值拉上来；在离散动作下，该项是 $\alpha_{\textrm{c}}\big(\log\sum_{a'} e^{Q(s, a')} - Q(s, a)\big)$ :cite:`Kumar.Zhou.Tucker.ea.2020`。该项的第一部分是对各动作的软最大，因此它的梯度按 softmax 权重把每个价值降下去：看起来最好的那些动作被降得最多，无论日志是否支持它们，只有被记录的动作被抬起来 (:numref:`fig_rl_cql_push_pull`)。:numref:`tab_rl_offline_families` 把两类方法与本节是怎么用计数对照。

![保守惩罚作用于一条被记录的状态，该状态有六个动作，其中日志持有第 3 个动作。 (a) 惩罚是从各动作价值上的软最大 $\log\sum_{a'} e^{Q(s, a')}$（以虚线表示）与被记录动作的价值之间的差。 (b) 对惩罚做一次大小为一的梯度步，把每个价值都按其 softmax 权重降下去，最大的最多，并且给被记录的那个价值加一，即唯一上升的那个；这些变化加起来为零。](../img/mdl-rl-cql-push-pull.svg)
:label:`fig_rl_cql_push_pull`

:两类离线方法，以及它们在冰面上的对应。
:label:`tab_rl_offline_families`

| 方法 | 约束什么 | 本节做法 | 代表方法 |
|:--|:--|:--|:--|
| 策略约束 | 策略保持在被记录的动作附近 | 克隆，处于极端 | TD3+BC |
| 价值惩罚 | 不支持动作的价值被压下 | 在 `offline_q` 中的 $\kappa/\sqrt{n}$ | CQL |

一个在最大值内只允许被记录动作的硬规则，在冰面上不会改变任何事情：一个未尝试过的对已经有价值零，即地板，所以它永远不会赢。那里难点是薄支持，而不是没有支持。本章的延伸阅读 (:numref:`sec_deep_rl-further-reading`) 对比了这两条思路构建的深度方法。

### 条件化回报

第三种方法完全避免使用最大值。决策变换器把每条被记录的轨迹当作回报到go、状态与动作的序列，训练一个自回归模型预测每个动作，在测试时再用一个高期望回报来条件它 :cite:`Chen.Lu.Rajeswaran.ea.2021`。一个很小的网络用普通监督学习在回报上做条件，就能恢复很多性能，所以大部分收益来自在回报上做条件，而不是来自序列架构 :cite:`Emmons.Eysenbach.Kostrikov.ea.2022`。条件化回报的方法在那些在日志中存在好轨迹的基准上，表现与基于价值的方法差不多。它们在必须把好策略拼接自不同回合片段的地方落后，而且在随机环境上可能失败，在那里日志中的高回报可能只是运气 :cite:`Paster.McIlraith.Ba.2022,Brandfonbrener.Bietti.Buckman.ea.2022`。

最小的例子展示了失败。在一个一步任务上，动作 A 以概率 $1/2$ 带来 $1$，否则带来 $0$，动作 B 总是带来 $0.6$；一个均匀随机行为记录了两次。每一个带来回报 $1$ 的被记录回合都采取了动作 A，因此一个在日志中最高回报上做条件的策略总是采取 A 并赚得 $0.5$，不到 B 的 $0.6$。条件化回报的策略模仿那些幸运的回合，而 Q 学习者则对每个动作的结果平均，并选择 B。

现在我们可以从一条固定日志中学习一个策略，比较它预测的与它赚得的，并区分有支持的估计与幸运的估计。当日志狭窄时，悲观主义优于天真表，而当日志覆盖一切时，它应该被弃用。计数显示日志覆盖对的均匀程度，但不知道它是否覆盖最优策略的对，而且日志中没有任何东西能固定 $\kappa$。常见的实践答案是：停止纯粹地离线，从日志中学习，然后收集一点新数据并微调。本节有一个想法到达了 :numref:`sec_rl_sequences`：在那里，DPO 在上述 KL 约束下，从一组固定的数据集中学习语言模型。

## 小结

离线强化学习从一条固定日志中学习一个策略，而只有诸如 Q-learning 这样的异策略目标能用，并且只在日志覆盖了学习后策略所选对的地方能用。没有交互，备份中的最大值会选那些估计碰巧太高的薄支持动作，而没有新的试验能纠正它们：在湿滑冰面上，天真表在大多数日志上预测超过最优值，却远没它预测那么多。悲观主义在备份中减去一个不确定性惩罚 $\kappa/\sqrt{n}$，它是探索奖金的镜像。当日志狭窄时它改善策略，当日志已经覆盖每个动作时它消耗回报，而且它的尺度必须不依赖这里实验所依赖的评估而被选择。深度离线方法把策略拉向被记录的动作，或惩罚不支持的价值，而条件化回报的方法以拼接和信任幸运回合为代价避免使用最大值。

## 练习

1. [code] **悲观程度有多大。** 用以下取值在均匀日志和窄日志上重跑 `offline_q`：
   $\kappa \in \{0, 0.02, 0.05, 0.1, 0.2, 0.3, 1\}$；并在另外两类各 40 条的日志上重跑：
   一类是 500 个 $\epsilon = 0.2$ 操作者的回合，
   另一类是 100 个 $\epsilon = 0.1$
   操作者的回合。
    1. 对每类日志，画出贪心策略的中位数精确值随 $\kappa$ 的变化，
       并把克隆的价值画成一条水平线。
       惩罚在哪里有帮助，在哪里无害，
       又在哪里有害？
    1. 在 $\kappa = 1$ 时贪心策略会怎么做，它的预测校准得有多好？
       这个例子对把校准作为选择 $\kappa$ 的标准
       说明了什么？
    1. 当同一操作者的日志从 100 个回合增长到 500 个时，最佳的 $\kappa$ 如何变化？
       把你的回答与累积惩罚的界 $\kappa / (\sqrt{n}\,(1 - \gamma))$ 联系起来，
       并解释为什么实际收取的惩罚
       比这个界更小。
    1. 你为了找到最佳 $\kappa$ 所利用的信息中，
       有哪些是离线部署所没有的？
   :exlabel:`ex_offline-rl-how-much-pessimism`

1. **以运气为条件。** 回报条件化监督学习是决策变换器最简单的表格形式，它在状态 $s$
   下针对目标回报 $g$，按照日志中那些达到 $g$ 的回合里的动作分布来行动，
   即 $\pi(a \mid s, g) = P_{\mathcal{D}}(a \mid s, G = g)$
   :cite:`Brandfonbrener.Bietti.Buckman.ea.2022`。取正文中的一步任务，
   其中动作 A 以概率 $p$ 带来 $1$，
   否则为 0。
    1. 对哪些 $p$，在日志中最高的回报上做条件
       能选出最优动作？
    1. 离线 Q-learning 从同样的数据中学到什么？为什么那些幸运的回合
       不会误导它？
    1. [code] 在湿滑冰面上，只保留每条均匀日志中
       到达目标的回合，用 `clone_policy` 克隆它们，
       并精确评估所得策略。它与整条日志的克隆
       以及天真表相比如何？这个对比显示了正文中
       提到的回报条件化的两个局限
       中的哪一个？

1. [code] **数据集规模与误差下限。** 天真表的每一项都平均了 $n(s, a)$ 个目标，
   这提示误差会像 $1/\sqrt{n}$ 一样下降。
   分别抽取五个含 $100$ 个回合、五个含 $500$ 个回合
   和五个含 $2{,}000$ 个回合的均匀日志。
   把可行对的支持度 $n$ 与绝对误差 $e = |\hat{Q} - Q^*|$ 汇总，
   计算 $e\sqrt{n}$：对 $n$ 在 $[1, 10)$、
   $[10, 30)$、$[30, 100)$ 与 $[100, \infty)$ 各段分别求 $e\sqrt{n}$ 的中位数。它是否保持常数？
   如果它随 $n$ 上升，说明误差下降得比 $1/\sqrt{n}$ 更慢。
   用一个采样充分的对的目标解释残差：除了该对自身的样本，
   那个目标还包含什么？随着日志增长，它的误差如何缩小？
   :exlabel:`ex_offline-rl-dataset-size`

1. **双臂老虎机中的悲观主义。** ● 一条双臂老虎机的离线日志包含对臂 1 的 $n_1$ 次
   拉动（总是带来 $1/2$）和对臂 2 的 $n_2$ 次拉动（以概率 $1/4$ 带来 $1$，否则带来 $0$）。
   用 $r(a)$ 表示臂 $a$ 的平均奖励，$\hat{r}(a)$ 表示其经验均值，
   $a^*$ 表示最优臂。
   平局判给臂 1。
    1. 经验最优臂使 $\hat{r}(a)$ 最大。
       对 $n_2 \in \{1, 5, 20\}$，计算它是臂 2 的概率，
       以及期望损失 $r(a^*) - r(\hat{a})$。答案如何
       依赖于 $n_1$？
    1. 正文中的置信下界规则选择
       $\hat{a} = \operatorname{argmax}_a \hat{r}(a) - b(a)$，
       其中 $b(a) = \sqrt{\log(2K/q) / (2 n(a))}$。
       假设每条臂至少被拉动一次。使用 :numref:`sec_exploration` 中练习
       :exref:`ex_qlearning-ucb-logarithmic-regret` 所述的 Hoeffding 不等式，
       以及一个联合界，证明
       $r(a^*) - r(\hat{a}) \leq 2 b(a^*)$ 至少以概率
       $1 - q$ 成立。
    1. 乐观规则 $\operatorname{argmax}_a \hat{r}(a) + b(a)$ 具有
       置信上界规则的形式。为它推导类似的界。
       现在这个界依赖于谁的计数？为什么这种依赖在线上无害、
       而在离线时有害？
    1. 改为让臂 2 以概率 $0.7$ 带来 $1$，并取 $n_1 = 100$、$q = 0.1$。
       对 $n_2 \in \{5, 10, 17, 30\}$，计算经验最优臂与下界规则
       各自选中臂 2 的精确概率，
       以及每条规则的期望奖励。
       与 (a) 部分（臂 2 曾是较差的臂）比较：悲观主义防范的是什么，
       它又付出了什么代价？

1. [code] **没有模拟器的评估。** ● 本节中的每一次比较都是在真实模型中
   精确评估所学策略，而真正的离线部署做不到这一点。
   普通重要性采样用行为策略 $\pi_e$ 的 $m$ 个回合
   估计目标策略 $\pi$ 的价值，
   得到 $\frac{1}{m} \sum_i w_i G_i$；
   加权重要性采样则给出 $\sum_i w_i G_i / \sum_i w_i$，
   其中 $G_i$ 是回合 $i$ 的折扣回报，
   而 $w_i = \prod_t \pi(a_t \mid s_t) / \pi_e(a_t \mid s_t)$
   是该回合各步上概率比的连乘积。
    1. 对第一条均匀日志中天真表的贪心策略，
       该日志的 500 个回合里有多少获得非零权重？
       用回合的长度解释这个数目。
    1. 改为在每条均匀日志上，用训练它的那条日志评估天真表的
       $\epsilon$-greedy 版本（$\epsilon = 0.3$）。
       计算两种估计以及权重的有效样本量
       $(\sum_i w_i)^2 / \sum_i w_i^2$，
       并把它们与只有实验者能计算的精确值
       `mdp.policy_value(pi)[0]` 比较。对固定的目标策略，
       普通重要性采样是无偏的。
       权重的散布如何解释两种估计的误差？
    1. 这两种估计器中的任何一个，能否可靠地选出练习
       :exref:`ex_offline-rl-how-much-pessimism` 中的 $\kappa$？

    *改编自 Richard S. Sutton 与 Andrew G. Barto，
    [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf)，
    第 5.5 节。*
   :exlabel:`ex_offline-rl-what-you-cannot-measure`

1. **表格中的保守 Q-learning。** ●● 保守 Q-learning（CQL）
   :cite:`Kumar.Zhou.Tucker.ea.2020` 在平方贝尔曼误差上加了一项，
   该项在选定的动作分布 $\mu(a \mid s)$ 下压低价值，
   而在日志的经验动作分布
   $\hat{\pi}_e(a \mid s) = n(s, a) / n(s)$ 下抬高价值，
   其中 $n(s) = \sum_a n(s, a)$。在表格中，一次迭代选择
   $$
   \begin{aligned}
   \hat{Q}_{k+1} &= \operatorname*{argmin}_Q\; \alpha_{\textrm{c}} \Big( \mathbb{E}_{s \sim \mathcal{D},\, a \sim \mu(\cdot \mid s)}\big[Q(s, a)\big] - \mathbb{E}_{(s, a) \sim \mathcal{D}}\big[Q(s, a)\big] \Big) \\
   &\quad + \frac{1}{2} \mathbb{E}_{(s, a) \sim \mathcal{D}} \Big[ \big( Q(s, a) - \hat{\mathcal{T}} \hat{Q}_k(s, a) \big)^2 \Big],
   \end{aligned}
   $$
   其中 $\mathbb{E}_{\mathcal{D}}$ 对日志中的转移求平均，
   $\alpha_{\textrm{c}} > 0$ 设定惩罚的强度，而
   $\hat{\mathcal{T}} \hat{Q}_k(s, a)$ 对日志中从
   $(s, a)$ 出发的转移上的 Q-learning 目标
   $r + \gamma \max_{a'} \hat{Q}_k(s', a')$ 求平均。假设 $\mu(a \mid s) > 0$
   只在 $n(s, a) > 0$ 处成立；否则目标无下界。
    1. 证明每个满足 $n(s, a) > 0$ 的对都有
       $$\hat{Q}_{k+1}(s, a) = \hat{\mathcal{T}} \hat{Q}_k(s, a) - \alpha_{\textrm{c}} \Big( \frac{\mu(a \mid s)}{\hat{\pi}_e(a \mid s)} - 1 \Big).$$
       哪些对的价值被惩罚压低，哪些被抬高？
    1. 令 $\mu = \pi$，其中 $\pi$ 是某个策略。
       证明一次迭代相对于备份的同一平均，
       会把 $\sum_a \pi(a \mid s) \hat{Q}_{k+1}(s, a)$ 降低
       $\alpha_{\textrm{c}} \big( \sum_a \pi(a \mid s)^2 / \hat{\pi}_e(a \mid s) - 1 \big)$，
       并证明这个量非负。
    1. 取 $\mu$ 为第一条窄日志中天真表的贪心策略。
       对其可行对，把 (a) 部分的 CQL 惩罚与 `offline_q` 的惩罚
       $\kappa / \sqrt{n(s, a)}$ 对 $n(s, a)$ 作图。
       每种惩罚回应的是数据的哪种性质？两种惩罚
       对哪些对的处理不同？

[Discussions](https://d2l.discourse.group/t/36806)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §15.7]{.kicker}

离线强化学习：分布偏移与悲观主义<br>**固定数据集 · 轨迹拼接 · 分布外外推 · 置信下界 · CQL 与策略约束**
:::
:::

::: {.slide title="当不能再尝试新动作时如何学习"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **纯离线场景：** 临床日志、推荐器和机器人遥操作日志给出一个固定的数据集 $\mathcal{D}$，**与环境完全没有进一步交互**。
- **未受遏制的最大化偏差：** 在 100 条窄的 FrozenLake 日志上（$V^*(s_0) = 0.180$），天真的离线 Q-learning 预测 **$0.25$**，却只赚得 **$0.11$**，因为没有任何 rollout 去反驳那些幸运的薄支持动作。
:::

::: {.col .fig .big}
@fig:ch15-drl-online-vs-offline
:::
:::
:::

::: {.slide title="三种数据体制：同策略、异策略与离线"}
[数据与目标的兼容性]{.kicker}

::: {.cols .vc}
::: {.col}
- **同策略（REINFORCE、A2C、PPO）：** 需要来自当前策略 $\pi_\theta$ 的轨迹；概率比 $\rho_t$ 只能把一个批次延长几轮。
- **同策略 TD（$\delta_{\textrm{SARSA}} = r + \gamma Q(s', a') - Q(s, a)$）：** 因为 $a' \sim \pi_e(\cdot \mid s')$，在固定日志上的 SARSA 收敛到 $Q^{\pi_e}$（评估收集者，而不是改进它）。
- **异策略最优性（$r + \gamma \max_{a'} Q(s', a')$）：** 不依赖 $\pi_e$，以 $Q^*$ 为目标——前提是 $\mathcal{D}$ 对贪心策略访问的所有对满足**覆盖条件**。
:::

::: {.col .fig}
![](../img/mdl-rl-data-rules.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="湿滑冰面上的两条固定日志"}
[实验基准]{.kicker}

在 $4 \times 4$ 的湿滑冰面上（$11$ 个非终止格子 $\times 4$ 个动作 $= 44$ 个可行对，精确的最优起始价值 $V^*(s_0) = 0.180$），我们为两种对比鲜明的行为策略各生成 40 个数据集：

@!offline-rl-distribution-shift-measured

- **覆盖与胜任的权衡：**
  - **均匀日志（500 个随机回合）：** 行为回报很差（$0.008$），但尝试了全部 $44/44$ 个可行对，中位支持度 $n(s, a) = 42$。
  - **窄日志（100 个 $\epsilon$-greedy 专家回合，$\epsilon = 0.2$）：** 行为回报很高（$0.087$），但把 $85\%$ 的动作集中在 $\pi^*$ 上，每对的中位支持度只有 $8$ 个样本。
:::

::: {.slide title="在固定日志上遍历表格 Q-learning"}
[增量式离线 Q]{.kicker}

我们可以把记录的转移打乱，以递减步长 $\alpha_n = 1/(1 + 0.1 n(s, a))$ 遍历 200 轮，从而在固定日志 $\mathcal{D}$ 上运行标准的表格 Q-learning（`offline_q_sweeps`）：

@offline-rl-the-experiment-with-a-behavior-cloning-bar-1
:::

::: {.slide title="确定性等价：求解经验 MDP"}
[经验不动点]{.kicker}

由于每次遍历都回访完全相同的被记录转移，增量 Q-learning 收敛到日志的**经验 MDP** 的最优价值表（$\hat{P}(s' \mid s, a) = n(s, a, s')/n(s, a)$，$\hat{r}(s, a) = \sum r / n(s, a)$）：

@offline-rl-distribution-shift-against-the-exact-optimum-1
:::

::: {.slide title="确定性等价：求解经验 MDP（检验）"}
[经验不动点]{.kicker}

在来自均匀策略的 500 个回合（约 4,000 个转移）的日志上，增量遍历与直接求解一致：

@offline-rl-distribution-shift-against-the-exact-optimum-2
:::

::: {.slide title="行为克隆与轨迹拼接"}
[拼接子轨迹]{.kicker}

::: {.cols .vc}
::: {.col}
- **行为克隆（`clone_policy`）：** 复制经验频率 $\hat{\pi}_e(a \mid s) = n(s, a)/n(s)$，不作改进。
- **轨迹拼接：** 贝尔曼备份把回合 2 在第 10 格通往目标的后续，沿回合 1 的快速前缀往回传播。

@offline-rl-the-experiment-with-a-behavior-cloning-bar-2
:::

::: {.col .fig}
@fig:ch15-drl-trajectory-stitching
:::
:::
:::

::: {.slide title="天真的离线 Q-learning 与行为克隆"}
[实证比较]{.kicker}

在 40 条均匀日志与 40 条窄日志上，把每个学习者**预测**的起始格子价值（$\max_a \hat{Q}(s_0, a)$）与其策略**实际赚得**的价值（在真实 MDP 中精确求解的 $V^\pi(s_0)$）做比较：

@!offline-rl-the-experiment-with-a-behavior-cloning-bar-5

- **均匀日志上的轨迹拼接：** 行为克隆复现了一条随机游走，只赚得 **$0.01$**；而天真 Q-learning 把不同随机回合的好片段拼接起来，赚得 **$0.14$**（在 $40/40$ 条日志上胜过克隆）。
- **窄日志上的高估：** 天真 Q-learning 在 $39/40$ 条窄日志上预测 **$0.25 > V^* = 0.18$**，却只赚得 **$0.11$**（仅在 $27/40$ 条日志上勉强超过克隆的 $0.09$）。
:::

::: {.slide title="膨胀的预测从何而来"}
[分布外选择]{.kicker}

::: {.cols .vc}
::: {.col}
- 在第一条窄日志上，把估计误差 $\hat{Q}(s, a) - Q^*(s, a)$ 对该对的样本数 $n(s, a)$ 作图，就能看出天真 Q-learning 为何失败：
- 对样本稀少的对（$n \le 10$），经验转移的方差很大，误差散布在 $-0.15$ 到 **$+0.26$** 之间。
- 贪心算子 $\operatorname{argmax}_a \hat{Q}(s, a)$ 会系统性地挑出那些恰好有幸运正误差的薄支持对（$n = 2$ 或 $n = 5$）。
:::

::: {.col .fig}
@!offline-rl-the-experiment-with-a-behavior-cloning-bar-6
:::
:::
:::

::: {.slide title="汇总全部 40 条窄日志中的贪心选择"}
[分布偏移的度量]{.kicker}

把全部 40 个窄数据集中贪心策略所选的状态-动作对汇总起来，证实 $\max_a$ 算子充当了针对稀薄、被高估动作的选择过滤器：

@!offline-rl-distribution-shift-against-the-exact-optimum-3

::: {.d2l-note .warn}
**离线分布偏移：** 足足有 **$23\%$ 的贪心策略选择**只依赖 $1$ 到 $5$ 条被记录的转移，其中位向上误差为 **$+0.22$**（甚至大于真实最优价值 $V^*(s_0) = 0.180$ 本身）。由于日志是固定的，没有任何线上 rollout 会反驳这些幽灵价值。
:::
:::

::: {.slide title="不确定性下的悲观主义：双臂老虎机"}
[置信下界]{.kicker}

::: {.cols .vc}
::: {.col}
$$\hat{r}_{\textrm{LCB}}(a) = \hat{r}(a) - \sqrt{\frac{\log(2K/q)}{2\,n(a)}}$$

- **天真的经验 argmax：** 被臂 2 的一次幸运拉动欺骗（$\hat{r}(2) = 1.0$，真实均值 $0.25$），期望回报只有 $0.4375$。
- **置信下界（LCB）：** 减去不确定性半径 $b(1) = 0.136$ 与 $b(2) = 1.358$，安全地选择了支持充分的臂 1（$+0.364 > -0.358$）。
:::

::: {.col .fig}
@fig:ch15-drl-lcb-bandit
:::
:::
:::

::: {.slide title="冰面上的悲观价值迭代"}
[表格化悲观主义]{.kicker}

在 MDP 中，**悲观价值迭代**（Jin、Yang 与 Wang，2021）在每次贝尔曼备份中减去一个与计数平方根成反比的惩罚 $\kappa / \sqrt{n(s, a)}$（并钳到环境已知的地板 $0$）：

$$Q(s, a) \leftarrow \max\Big(\hat{r}(s, a) + \gamma \sum_{s'} \hat{P}(s' \mid s, a) \max_{a'} Q(s', a') - \frac{\kappa}{\sqrt{n(s, a)}},\ 0\Big)$$

- **UCB 探索的镜像（§{sec_exploration}）：** 线上 UCB *加上* $+\kappa \sqrt{\log t / n(s, a)}$，诱使智能体访问不确定的对并收集纠正性数据；离线 LCB 则*减去* $-\kappa / \sqrt{n(s, a)}$，使策略远离那些永远不会有新数据的无支持对。
:::

::: {.slide title="悲观主义何时有帮助——又何时有害"}
[窄日志与均匀日志]{.kicker}

在全部 40 条窄日志和 40 条均匀日志上以 $\kappa = 0.1$ 运行悲观价值迭代，展示了离线悲观主义确切的理论边界（Rashidinejad 等，2021）：

@!offline-rl-kappa-over-root-n

- **窄专家日志上（$\kappa = 0.1$ 胜出）：** 消除了高估（$0.25 \to 0.13$），在 **$29/40$ 条日志**上胜过天真 Q-learning（只输 $1$ 条），并在 **$39/40$ 条日志**上胜过行为克隆。
- **均匀随机日志上（$\kappa = 0.1$ 有害）：** 当每个对都已被充分覆盖（$n \approx 42$）时，没有稀薄的幸运异常值可剪除，而因计数不均施加的惩罚会扭曲真实的价值差异（在 $28/40$ 条日志上输给天真 Q）。
:::

::: {.slide title="过度悲观与离线模型选择的困境"}
[Kappa 的选择]{.kicker}

如果在 100 个回合的窄日志上把惩罚调大到 $\kappa = 0.3$，会发生什么？

@!offline-rl-choosing-the-penalty

- **累积的视界收费：** 由于 $-\kappa/\sqrt{n(s,a)}$ 在*每一步*备份中都被收取，惩罚沿轨迹累积最多可达 $\sim \frac{\kappa}{\sqrt{n}(1 - \gamma)} = 20 \frac{\kappa}{\sqrt{n}}$，在 $\kappa = 0.3$ 时把起始价值压到 $0.00$。
- **为什么离线调 $\kappa$ 很难：** 没有模拟器时，通过轨迹重要性权重 $\prod_t \frac{\pi(a_t \mid s_t)}{\pi_e(a_t \mid s_t)}$ 做异策略评估，会在确定性策略下给大多数回合分配权重 $0$，而在其余回合上方差爆炸。
:::

::: {.slide title="深度离线强化学习：策略约束与价值惩罚"}
[超越表格计数]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 策略约束（TD3+BC、IQL、DPO）：** 通过 KL 或 $L_2$ 动作惩罚，让 $\pi(\cdot \mid s)$ 保持在行为策略 $\pi_e(\cdot \mid s)$ 附近。
- **2. 保守 Q-learning（CQL；Kumar 等，2020）：** 加上 $\alpha_{\textrm{c}}\mathbb{E}_s[\log\sum_{a'} e^{Q_w(s,a')} - Q_w(s, a_{\textrm{log}})]$，压低所有动作价值（抑制 OOD 峰），同时按 $\hat{\pi}_e(a \mid s)$ 的比例抬高被记录的动作。
:::

::: {.col .fig .big}
@fig:ch15-drl-cql-push-pull
:::
:::
:::

::: {.slide title="回报条件化的序列建模及其陷阱"}
[回报条件化]{.kicker}

**决策变换器**（Chen 等，2021）完全绕开贝尔曼备份与 $\max_{a'}$：它在 $(g_0, s_0, a_0, g_1, s_1, a_1, \dots)$ 上训练一个自回归序列模型，在给定期望的剩余回报 $g_t$ 时预测 $a_t$：

::: {.cols}
::: {.col}
- **优点（没有致命三要素）：** 在被记录序列上只用纯监督的交叉熵/MSE 损失——没有自举，也没有分布外价值发散。
- **局限 1（拼接能力弱）：** 在高回报 $g$ 上做条件时，模型模仿的是那些实现了 $g$ 的完整轨迹，而不是跨失败回合拼接子轨迹。
:::

::: {.col}
- **局限 2（随机运气的陷阱）：** 在一个一步老虎机中，**动作 A** 以概率 $0.5$ 带来 $1$（否则 $0$，均值 $0.5$），而**动作 B** 确定地带来 $0.6$：
  - 每条回报为 $g = 1.0$ 的被记录回合都采取了动作 A。
  - 因此在最高回报 $g = 1.0$ 上做条件会选出动作 A（$0.50$），而不是最优的动作 B（$0.60$）。
:::
:::
:::

::: {.slide title="概念检查：拼接、LCB 阈值与 CQL"}
[检查你的理解]{.kicker}

检验你对离线强化学习基础的掌握：

1. **校准与回报：** 在均匀随机的 FrozenLake 日志上，为什么行为克隆校准得很好（$\text{pred } 0.01 \approx \text{earned } 0.01$），回报却比天真的离线 Q-learning（$\text{earned } 0.14$）差十倍以上？
2. **LCB 的最小支持度：** 在我们的双臂老虎机中（$b(a) = \sqrt{\log 40 / (2n(a))}$，臂 1 的 LCB $= 0.364$），如果臂 2 的经验均值是 $\hat{r}(2) = 0.70$，为什么 LCB 在 $n(2) = 10$ 次拉动时拒绝臂 2，却在 $n(2) = 17$ 次时接受它？
3. **表格 CQL 的不动点：** 在表格 CQL 中，一步更新设定 $\hat{Q}(s, a) = \hat{\mathcal{T}}\hat{Q}(s, a) - \alpha_{\textrm{c}}\big(\frac{\mu(a \mid s)}{\hat{\pi}_e(a \mid s)} - 1\big)$。哪些状态-动作对的价值被压低，哪些被抬高？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 行为克隆估计的是随机收集者的平均回报，没有任何 $\max_a$ 偏差；离线 Q-learning 则**拼接**一条到达中间格子的随机回合与*另一条*从该格子到达目标的回合。
2. 在 $n(2) = 10$ 时，$0.70 - \sqrt{\log 40 / 20} = 0.70 - 0.430 = \mathbf{0.270 < 0.364}$；在 $n(2) = 17$ 时，$0.70 - \sqrt{\log 40 / 34} = 0.70 - 0.329 = \mathbf{0.371 > 0.364}$。
3. 被 $\mu$ *更频繁*选择的动作（$\mu(a \mid s) > \hat{\pi}_e(a \mid s)$）会被**压低**，而在日志中常见的动作（$\mu(a \mid s) < \hat{\pi}_e(a \mid s)$）会被**抬高**。
:::
:::

::: {.slide title="小结：离线强化学习方法"}
[关键要点]{.kicker}

| 方法 | 优化什么 | 拼接能力 | 对分布外动作的保护 | 在窄日志与均匀日志上的表现 |
| :--- | :--- | :---: | :--- | :--- |
| **行为克隆（BC）** | 监督式 $\max_\pi \mathbb{E}_{\mathcal{D}}[\log \pi(a \mid s)]$ | **无** | 完全（停留在 $\hat{\pi}_e$ 上） | 在窄专家日志上表现强（$0.09$），在均匀日志上失败（$0.01$） |
| **离线 SARSA** | 同策略 TD $r + \gamma Q(s', a'_{\textrm{log}})$ | **无** | 只评估 $Q^{\pi_e}$ | 收敛到收集者的价值，没有改进 |
| **天真的离线 Q** | 经验贝尔曼 $\max_{a'} \hat{Q}(s', a')$ | **高** | **无**（挑选稀薄的幸运对） | 在均匀日志上出色（$0.14$），在窄日志上高估（$0.25$ 对 $0.11$） |
| **悲观 Q / CQL** | 用 $-\kappa/\sqrt{n}$ 或 log-sum-exp 惩罚备份 | **高** | **强**（抑制稀薄的对） | 在窄日志上胜出（$0.14$，在 $39/40$ 条上胜过 BC）；过度使用则有害 |
| **回报条件化（DT）** | 自回归 $\pi(a_t \mid s_{\le t}, g_{\le t})$ | **有限** | 避开 $\max_{a'}$ 算子 | 易受随机“幸运轨迹”偏差影响 |
:::
