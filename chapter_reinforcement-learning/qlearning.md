# 时序差分学习
:label:`sec_qlearning`

上一节通过读取转移表找到了穿越湿滑湖面的最佳路径：对每个格子、每条指令，它都对智能体可能滑向的三个位置求和。而被丢到真实湖面上的智能体并没有这样一张表。它只能行动、观察自己落到哪里、收获随之而来的奖励。每一步都只向它展示一个由环境选出的后继，而不是可能后继及其概率的列表。仅凭这样的单次抽样，智能体还能学会每条指令的好坏，进而学到最优策略吗？

答案由 Richard Sutton 在 1988 年针对价值预测、由 Chris Watkins 在 1989 年针对动作选择给出 :cite:`Sutton.1988,Watkins.1989,Watkins.Dayan.1992`。把智能体看到的那一个后继当作它无法计算的和的单样本估计，并把表项向该估计方向挪动一小步。经过多次访问，这些步长会对样本取平均，而平均正是动态规划的回溯（backup）。由此得到的方法称为 *Q-learning*，它不需要环境模型。把表换成神经网络，它就成为下一章的深度 Q-learning。

从样本中学习引出了两个问题。样本带有噪声，因此步长必须随访问次数的累积而缩小；该多快？而智能体从未尝试过的指令对应的表项永远不会被更新，所以智能体必须不断尝试那些表中被低估的指令。本节回答第一个问题，并用最简单的规则应对第二个问题：以一个很小的概率随机行动；:numref:`sec_exploration` 研究这一规则的代价。本节最后把同样的转移以另一种方式再使用一次，即估计转移表本身并在估计出的模型中做规划。

```{.python .input #qlearning-temporal-differences-q-learning-and-exploration}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #qlearning-temporal-differences-q-learning-and-exploration}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #qlearning-temporal-difference-learning-1}
%%tab pytorch, jax
import gymnasium as gym
```

## 抽样回溯

我们从价值迭代所求解的方程出发，问其中哪一部分需要模型。

### 从贝尔曼算子到一个样本

:numref:`sec_valueiter` 中的价值迭代重复同一个操作，即贝尔曼最优性回溯。将它写成针对动作价值而非状态价值的形式，贝尔曼算子 $\mathcal{T}$ 把表 $Q$ 映射为表

$$
\begin{aligned}
(\mathcal{T}Q)(s, a) &= r(s, a) + \gamma \sum_{s' \in \mathcal{S}} P(s' \mid s, a) \max_{a' \in \mathcal{A}} Q(s', a'), \\
&\quad \textrm{for all } s \in \mathcal{S},\ a \in \mathcal{A}.
\end{aligned}
$$
:eqlabel:`eq_qlearning_operator`

$\mathcal{T}Q$ 的每一项都是期望即时奖励加上在智能体落地之处贪心作用于 $Q$ 的折扣价值。它的不动点是 $Q^*$，且从任意表出发反复应用都会收敛到 $Q^*$，因为 $\mathcal{T}$ 以因子 $\gamma$ 缩小两张表之间的最大差值——这正是 :numref:`sec_valueiter` 的压缩论证应用于动作价值的结果。

模型只在回溯中的一处进入，即对后继 $s'$ 的平均。而平均可以由样本估计。假设智能体位于 $s$，发出指令 $a$，收到奖励 $r$ 并落在 $s'$。数 $r + \gamma \max_{a'} Q(s', a')$ 是随机的。在湖面上，奖励同样取决于智能体落在哪里。对后继和奖励取平均后，这个数等于 $(\mathcal{T}Q)(s, a)$。因此一次转移是回溯中一个表项的无偏单样本估计。

这就是为什么无模型控制学习 $Q$ 而非 $V$。状态价值回溯 $V(s) \leftarrow \max_a [r(s, a) + \gamma \sum_{s'} P(s' \mid s, a) V(s')]$ 把最大值放在了对 $s'$ 的平均之外。一次转移只显示一个动作的作用，对其余动作的括号内的量一无所知，因此无法估计它们的最大值。而在 $Q$ 的形式中，每个动作有自己的表项，平均位于该表项之内，最大值只作用于表已经持有的数字。同样的形式使得贪心策略 $\mathrm{argmax}_a Q(s, a)$ 成为对表的一行的查找，同样无需模型。

Q-learning 把被访问的表项向样本方向移动比例 $\alpha$ 的距离，该样本被称为它的*目标*（target）：

$$Q(s, a) \leftarrow (1 - \alpha)\, Q(s, a) + \alpha \big( r + \gamma \max_{a'} Q(s', a') \big).$$
:eqlabel:`q_learning`

步长 $\alpha \in (0, 1]$ 决定移动多远：$\alpha = 1$ 用目标替换表项，而较小的 $\alpha$ 对许多目标取平均。因为目标是根据表在下一状态的自身估计构建的，所以这一更新被称为*自举*（bootstrap）。重排之后，这个改变正比于单个数，

$$\delta = r + \gamma \max_{a'} Q(s', a') - Q(s, a), \qquad Q(s, a) \leftarrow Q(s, a) + \alpha\, \delta.$$
:eqlabel:`eq_td_error`

数 $\delta$ 是*时序差分误差*（temporal-difference error） :cite:`Sutton.1988`：这一对量在一步之后看似的价值，减去该步之前表所声称的价值。:numref:`fig_rl_backups` 的面板 (d) 画出了这种替换。精确回溯对每个后继求和；抽样回溯则沿着唯一被观测到的转移进行，并在下一状态保留最大值。

自举是一种选择。*蒙特卡洛*估计等到回合结束，用已实现的回报作为 $Q(s_t, a_t)$ 的目标。该目标对生成这一回合的策略的价值而言是无偏的，但它带有之后每一次转移的随机性。*时序差分*目标只向前看一步，其余部分信任这张表。当表不准确时它是有偏的，但方差通常小得多 :cite:`Sutton.1988,Sutton.Barto.2018`。Q-learning 在单步目标之上再加最大值，从而估计的是 $Q^*$，而不是采集数据的策略的价值。

### 一次转移的手工演算

在湿滑湖面上从全零表开始，取 $\gamma = 0.95$，并且为了便于计算取 $\alpha = 0.5$。在智能体首次到达终点之前，每个目标都是零，因为别处的奖励为零，而它能自举到的每个表项也都是零。假设第一次成功来自格子 $14$：指令*右*以概率 $1/3$ 滑入终点格子 $15$。终点是终止状态，所以目标只是奖励本身，于是

$$Q(14, \textrm{right}) \leftarrow 0.5 \cdot 0 + 0.5 \cdot 1 = 0.5.$$

表中的其他项均不改变。稍后智能体站上格子 $13$，发出指令*右*，滑到 $14$。它的目标是 $0 + 0.95 \cdot \max_{a'} Q(14, a') = 0.95 \cdot 0.5 = 0.475$，所以 $Q(13, \textrm{right}) \leftarrow 0.5 \cdot 0.475 \approx 0.24$。如果在 $14$ 被更新之前，从 $13$ 发生同样的转移，将什么也教不会智能体。于是价值沿着智能体恰好走过的转移，从终点每次访问向回流动一格。价值迭代则沿所有转移同时进行，每次扫描流动一格。

目标是有噪声的。如果智能体接下来在 $14$ 上发出指令*右*却上滑到格子 $10$——那里的表项仍是零——则目标为 $0$，且 $Q(14, \textrm{right}) \leftarrow 0.25$。该表项在目标 $1$ 和 $0$ 之间跳动，随后又在由格子 $10$ 和 $14$ 自举出的值之间跳动。只有这些目标的平均值才是回溯，而步长应当多快地缩小才能形成这一平均，正是下文步长一节的主题。

### 最小二乘与双采样

为什么这样带噪声的步长会通向某处？固定这张表，对时序差分误差在后继与奖励上取平均：

$$\mathbb{E}[\delta \mid s, a] = (\mathcal{T}Q)(s, a) - Q(s, a).$$

期望更新 $Q(s, a) \leftarrow Q(s, a) + \alpha \big((\mathcal{T}Q)(s, a) - Q(s, a)\big)$ 正是价值迭代在这一表项上的阻尼步。Q-learning 就是一次执行一个抽样表项的价值迭代，每一步都被均值为零的噪声所扰动。

拟合过回归模型的读者会提出异议：把一张表拟合到目标上的自然方式是最小二乘。给定 $N$ 条记录在案的转移 $(s_i, a_i, r_i, s_i')$，我们本可以用梯度下降最小化平方时序差分误差，

$$\ell(Q) = \frac{1}{N} \sum_{i=1}^{N} \Big( Q(s_i, a_i) - r_i - \gamma \max_{a'} Q(s_i', a') \Big)^2.$$
:eqlabel:`q_learning_optimization_problem`

其中一项的梯度有两个部分：一个穿过 $Q(s_i, a_i)$，另一个穿过目标内的最大值。更新 :eqref:`eq_td_error` 保留了前者而丢弃了后者，把目标固定住。因此它被称为*半梯度*（semi-gradient）步，它并不是对 $\ell$ 的梯度下降。

丢弃第二个部分恰恰是 Q-learning 正确的原因。假设数据以频率 $d(s, a)$——采集数据的策略的访问分布——包含每一对 $(s, a)$，并且这样的样本有无穷多个。在 $(s, a)$ 上条件化后，每个期望平方项分解为均值的平方与目标的方差：

$$
\begin{aligned}
L(Q) &= \mathbb{E}_{(s, a) \sim d} \Big[ \big( Q(s, a) - (\mathcal{T}Q)(s, a) \big)^2 \Big] \\
&\quad + \mathbb{E}_{(s, a) \sim d} \Big[ \textrm{Var} \big( r + \gamma \max_{a'} Q(s', a') \bigm| s, a \big) \Big].
\end{aligned}
$$
:eqlabel:`eq_double_sampling`

第一项是平方贝尔曼残差，在 $Q^*$ 处为零。第二项是目标在后继与奖励上的方差，只要转移是随机的它就依赖 $Q$。最小化 $L$ 是用较小的残差去交换一个方差更小的目标，所以它的最小化者不必是 $Q^*$。三个状态说明了这种失真的方向。从 $s$ 出发，唯一的动作各以 $1/2$ 的概率到达付出 $1$ 并终止的 $u_1$，或付出 $0$ 并终止的 $u_2$；所以 $Q^*(u_1) = 1$，$Q^*(u_2) = 0$，$Q^*(s) = \gamma/2$。在 $s$ 处目标的方差是 $\gamma^2 (Q(u_1) - Q(u_2))^2/4$，$L$ 的最小化者通过把两个后继的值彼此拉近、偏离 $1$ 和 $0$ 来降低它。练习 :exref:`ex_qlearning-double-sampling-counterexample` 计算了究竟偏离多远。

残差梯度方法沿着平方残差的完整梯度下降，它们会遇到同样的困难 :cite:`Baird.1995`。该梯度的无偏估计需要同一对 $(s, a)$ 的两个独立后继——一个用于目标，一个用于导数——而生活在一条轨迹中的智能体只能看到一次。这就是*双采样问题*（double-sampling problem）。在确定性转移与确定性奖励下，方差项消失，两种方法一致。把目标固定住，在换成网络之后则表现为第二个缓慢更新的网络副本，它负责计算目标——即 :numref:`sec_dqn` 的目标网络。

### 步长与收敛

前文演算的转移展示了一个表项接收一串带噪声的目标 $y_1, y_2, \ldots$。把它们合并的最朴素方式就是取平均。取步长 $\alpha_n = 1/n$ 为该对第 $n$ 次访问时的步长，更新式为 $Q_n = Q_{n-1} + (y_n - Q_{n-1})/n = \big((n-1) Q_{n-1} + y_n\big)/n$，由归纳法可得

$$Q_n = \frac{1}{n} \sum_{k=1}^{n} y_k,$$

即目标的样本均值，与初始值无关。如果这些目标是均值守恒的独立抽样，那么根据大数定律，该表项会收敛到这个均值。Robbins 与 Monro 给出了递减步长在一般情形下产生这一效果的条件 :cite:`Robbins.Monro.1951`：

$$\sum_{n=1}^{\infty} \alpha_n = \infty, \qquad \sum_{n=1}^{\infty} \alpha_n^2 < \infty.$$

第一个条件允许步长走过任意距离，从而初始值被遗忘。第二个条件使累积噪声有限。样本均值 $\alpha_n = 1/n$ 同时满足两者。常数步长违反第二个条件，其表项会围绕均值持续波动，方差在 $\alpha$ 较小时为 $\alpha$ 的量级。

**命题（表格型 Q-learning 的收敛性）。** *设状态集与动作集有限，奖励有界且 $\gamma < 1$。若每一对 $(s, a)$ 被无穷多次更新，且其步长满足 Robbins–Monro 条件，则 $Q$ 以概率一收敛到 $Q^*$* :cite:`Watkins.Dayan.1992,Jaakkola.Jordan.Singh.1994,Tsitsiklis.1994`。

仅凭平均并不能证明这一点，因为目标是从正在学习的表中计算出来的，没有固定的均值。残差梯度下降也有一个期望步在某个不动点处消失——但那是错误的不动点。Q-learning 的独特之处在于压缩性：无论当前的误差是什么，期望步都会缩小其中最大者，而步长条件使这些步周围的噪声得以平均掉。

在平静的冰面上，每条指令都按其所述移动，每一对只有一个后继，目标不带转移噪声。此时取常数 $\alpha$ 的更新就是一个阻尼回溯 $Q(s, a) \leftarrow (1 - \alpha) Q(s, a) + \alpha (\mathcal{T}Q)(s, a)$，对所有表项应用时以模 $(1 - \alpha) + \alpha \gamma < 1$ 收缩。于是大到 $\alpha = 0.9$ 的步长也是安全的。

这些条件关注的是极限，而非有限的预算。样本均值给每个目标相同的权重，其中包括早期由几乎全零的表计算出的目标，而在湖面上这些目标小得离谱。取 $\alpha_n = 1/n$ 时，Q-learning 所需的更新次数可能在 $1/(1 - \gamma)$——这里是 $20$——内呈指数增长；而取 $1/2 < \omega < 1$ 的 $\alpha_n = 1/n^\omega$ 时它只按多项式增长 :cite:`EvenDar.Mansour.2003`。下文我们将测试 $\alpha_n = 1/(1 + n)$，即把零初始值也算作一个额外目标的样本均值。我们的默认值 $\alpha_n = 1/(1 + 0.1\, n)$ 同样满足两个条件，且其步长约为样本均值的十倍。它更重地加权较晚的目标，第 $k$ 个目标的权重约正比于 $k^9$（练习 :exref:`ex_qlearning-step-sizes`），因此估计会跟随不断改善的目标。

### 终止掩码

在回合式任务上，目标需要一处修正。终止状态——此处是冰洞或终点——没有未来，所以其延续价值为零，目标中只包含即时奖励：

$$
\begin{aligned}
Q(s, a) &\leftarrow Q(s, a) \\
&\quad + \alpha \Big( r + \gamma\, \big(1 - \mathbf{1}(s' \textrm{ terminal})\big) \max_{a' \in \mathcal{A}} Q(s', a') - Q(s, a) \Big).
\end{aligned}
$$

掩码使用的是 `terminated` 而不是 `truncated`。正如 :numref:`sec_mdp` 所解释的，时限只是在一个本会继续进行的状态处停止记录，所以那里的延续价值并不为零。把截断当作终止，会教会这张表：每个长回合的最后一步都毫无价值。在代码中，该修正就是一个因子 `gamma * (1 - terminated) * Q[s_next].max()`。

## 湿滑湖面上的 Q-Learning

现在我们在 :numref:`sec_mdp` 的湿滑湖面上以 $\gamma = 0.95$ 运行这一更新，并将结果与 :numref:`sec_valueiter` 的精确解对照评分。学习器只通过 `reset` 和 `step` 触碰环境。模型 `mdp`、最优价值 `V_star`、最优动作价值 `Q_star`（即 $V^*$ 的一次回溯）与最优策略 `pi_star` 仅用于评分。

```{.python .input #qlearning-the-implementation-1}
%%tab pytorch, jax
gamma, num_episodes, num_seeds = 0.95, 4000, 5
env = gym.make('FrozenLake-v1', is_slippery=True)
mdp = d2l.TabularMDP.from_gym(env, gamma)
V_star = d2l.value_iteration(mdp, num_iters=1000)[-1]
Q_star = mdp.backup(V_star)
pi_star = Q_star.argmax(axis=1)
```

### 行为策略

Q-learning 在学习时需要一个选择动作的规则，即它的*行为策略*（behavior policy）$\pi_e$。在当前表上贪心行动会在两方面失败。在一张全零表上每一行都是四方平局，而 `np.argmax` 返回第一个索引，于是贪心的智能体将永远发出*左*指令，永远找不到终点。而一个当前表项很低的动作永远不会被尝试，其表项就永远不会被更新，低估成为永久性的。最简单的补救是以小概率 $\epsilon$ 随机行动：

$$\pi_e(a \mid s) = \begin{cases} 1 - \epsilon + \epsilon/|\mathcal{A}| & a = \mathrm{argmax}_{a'} Q(s, a'), \\ \epsilon/|\mathcal{A}| & \textrm{otherwise}. \end{cases}$$
:eqlabel:`epsilon_greedy`

这就是 *$\epsilon$ 贪心*策略。它以概率 $\epsilon$ 探索，否则采取贪心动作，并在 argmax 出现平局时均匀随机地打破平局。该函数先抽一个均匀数来决定走哪条路，然后挑选一个随机动作，或从最大值集合中随机挑一个成员：

```{.python .input #qlearning-the-implementation-3}
%%tab pytorch, jax
def epsilon_greedy(q, epsilon, rng):  #@save
    """Explore with probability epsilon, else act greedily on the values q."""
    if rng.random() < epsilon:
        return int(rng.integers(len(q)))
    # Ties are coin flips: np.argmax would always pick action 0 on a zero
    # table, and an agent that only ever moves left never finds the goal.
    return int(rng.choice(np.flatnonzero(q == q.max())))
```

一无所知的表应当大量探索，而近乎正确的表应当以利用为主。因此我们让 $\epsilon$ 随训练下降。`linear_schedule` 把一个起始值、一个终止值和一个步数变成步的函数，它先线性插值，之后保持终止值：

```{.python .input #qlearning-the-implementation-2}
%%tab pytorch, jax
def linear_schedule(start, end, num_steps):  #@save
    """step -> value, interpolated from start to end, then held at end."""
    return lambda step: end + (start - end) * max(0.0, 1.0 - step / num_steps)
```

### 学习循环

`q_learning` 运行带终止掩码的更新 :eqref:`q_learning`。它接收表 `Q` 和访问计数表 `visits`，并对两者就地修改。计数通过函数 `alpha(n)` 决定每一对的步长，随后它们记录哪些对被尝试过。探索率是回合的函数 `epsilon(k)`，默认在前半段训练中从 $1$ 降到 $0.05$，之后保持在 $0.05$。循环体选择一个动作、观测一次转移，并按 $\alpha\delta$ 修改一个表项；该函数产出（yield）每个回合的回报：

```{.python .input #qlearning-the-implementation-4}
%%tab pytorch, jax
def q_learning(seed, Q, visits, env, num_episodes, gamma,  #@save
               alpha=lambda n: 1 / (1 + 0.1 * n), epsilon=None):
    """Tabular Q-learning; updates Q in place, yields each episode's return.
    `alpha(n)` is the step size at the n-th visit of a pair; `epsilon(k)` is
    the exploration rate in episode k (default: 1 to 0.05 over the first
    half of the episodes, then held)."""
    rng = np.random.default_rng(seed)
    if epsilon is None:
        epsilon = linear_schedule(1.0, 0.05, num_episodes // 2)
    env.reset(seed=seed)
    for episode in range(num_episodes):
        s, done, ret = env.reset()[0], False, 0.0
        while not done:
            a = epsilon_greedy(Q[s], epsilon(episode), rng)
            s_next, r, terminated, truncated, _ = env.step(a)
            visits[s, a] += 1
            delta = r + gamma * (1 - terminated) * Q[s_next].max() - Q[s, a]
            Q[s, a] += alpha(visits[s, a]) * delta
            s, done, ret = s_next, terminated or truncated, ret + r
        yield ret
```

本节的每个单元都是纯 NumPy，因为一张表只需要索引运算。我们为每个种子训练一张表，共 $4{,}000$ 个回合，并画出每个回合的回报：

```{.python .input #qlearning-the-implementation-5}
%%tab pytorch, jax
Q = np.zeros((num_seeds, mdp.num_states, mdp.num_actions))
visits = np.zeros_like(Q)
returns = np.array([list(q_learning(k, Q[k], visits[k], env, num_episodes,
                                    gamma)) for k in range(num_seeds)])
d2l.plot_curves({'Q-learning': returns}, xlabel='episode',
                ylabel='return per episode', smooth=200)
```

曲线上的每个点都对以该处收尾的 $200$ 个回合取平均，因此曲线从第 $200$ 个回合开始；带宽跨越各枚种子。在成功还很少时回报徘徊在零附近，随着价值从终点回流而上升，并在探索率于第 $2{,}000$ 个回合触底后趋平于 $0.5$ 附近。

### 学到的表与精确解

回报接近 $0.5$ 算好吗？:numref:`sec_valueiter` 的最优策略在 $100$ 步限制内约有 $73\%$ 的时间到达终点。它最大化的是折扣回报，而折扣奖励速度，所以一个忽略折扣的策略的成功率还要高出约一个百分点。此外，训练曲线度量的是行为策略，它仍以二十分之一的概率随机行动，因此曲线并没有给表本身评分。

由于这里模型是已知的，我们可以对表做精确评分。取 $\gamma = 1$ 且只有终点处奖励为 $1$ 时，起始状态的价值就是到达终点的概率。从零开始运行 $100$ 轮扫描，:numref:`sec_valueiter` 的 `policy_evaluation` 计算出 $100$ 步内到达终点的概率，而 `success` 把它包装成对以“每个状态一行动作概率”给出的策略的评分。掩码 `live` 标记智能体会行动的格子，`greedy` 保存每张表的贪心策略。该单元打印每张表的价值误差与动作价值误差、贪心动作在 $Q^*$ 下损失的最大价值、精确成功率、$\pi^*$ 以概率 $0.05$ 随机行动时的成功率，以及一次运行所用的步数：

```{.python .input #qlearning-reading-the-curve-honestly-1}
%%tab pytorch, jax
lake1 = d2l.TabularMDP.from_gym(env, 1.0)    # gamma = 1: V(s0) = P(goal)
success = lambda pi: d2l.policy_evaluation(lake1, pi, 100)[-1][0]
live = ~np.isin(env.unwrapped.desc.flatten(), [b'H', b'G'])  # agent acts
greedy = np.eye(mdp.num_actions)[Q.argmax(axis=-1)]    # (seed, s, a)
optimal = np.eye(mdp.num_actions)[pi_star]
taxed = 0.95 * optimal + 0.05 / mdp.num_actions        # pi* at epsilon = 0.05
v_err = np.abs(Q.max(axis=-1) - V_star).max(axis=-1)   # one entry per seed
q_err = np.abs(Q - Q_star)[:, live].max(axis=(1, 2))
regret = (V_star - (greedy * Q_star).sum(-1)).max(-1)  # what greedy gives up
wins = [success(g) for g in greedy]
for name, per_seed in [('max_s |V_Qhat(s) - V*(s)|', v_err),
                       ('max_(s,a) |Qhat - Q*|', q_err),
                       ('max_s V*(s) - Q*(s, greedy)', regret),
                       ('greedy success in 100 steps', wins)]:
    print(f'{name:>27}: {np.round(per_seed, 3)}')
steps = np.median(visits.sum(axis=(1, 2)))
print(f'success of pi* {success(optimal):.3f}, of pi* at epsilon = 0.05 '
      f'{success(taxed):.3f}; median environment steps {steps:,.0f}')
```

第三行对每个种子都是零：没有任何格子里学到的贪心动作会在 $Q^*$ 下损失价值，所以每张贪心策略至多在平局范围内次优，并取得与 $\pi^*$ 完全相同的 $73\%$ 成功率。这是典型的一次运行，而非该预算下的保证。大约每八次运行中会有一次，在 $4{,}000$ 个回合后仍有某个贪心动作次优，但通常代价很小（成功率 $71\%$ 到 $74\%$）。在罕见的坏情况下，智能体在起点仍偏好*右*，成功率不到一半。那里两个最好的动作在 $Q^*$ 下相差不足 $0.01$，这次运行的估计偏低，而偏低的估计修正得很慢，因为贪心规则只在探索时才会尝试那个动作。跨种子来看，价值误差保持在 $V^*$ 的约 $0.03$ 以内。动作价值误差要大几倍，约 $0.05$ 到 $0.17$：贪心策略不采取的那些动作的表项主要在智能体探索时才被更新，因此它们平均的目标更少。

被迫以二十分之一的概率随机行动时，$\pi^*$ 本身的成功率也只有约 $54\%$。训练曲线在 $0.5$ 附近的平台正是这份探索的代价，而不是表的缺陷。

一次运行通常使用约 $96{,}000$ 个环境步。价值迭代在 $164$ 轮扫描、共 $64$ 次备份后认证了 $V^*$，约 $10{,}500$ 次备份，但这两个计数度量的东西不同：一次备份读取转移表的整行，而一个步只揭示一个抽样的后继。练习 :exref:`ex_qlearning-samples-backups` 在把这些信息需求显式化的前提下比较两者。

第一个种子学到的价值与箭头，旁边是精确解：

```{.python .input #qlearning-reading-the-curve-honestly-2}
%%tab pytorch, jax
d2l.show_grid(env.unwrapped.desc, np.stack([Q[0].max(-1), V_star]),
              np.stack([Q[0].argmax(-1), pi_star]),
              titles=['Q-learning, seed 0', 'value iteration'])
```

学到的箭头复现了 :numref:`sec_valueiter` 中感知滑动的策略，唯独格子 $6$ 例外：Q-learning 在此发出*右*指令，而 $\pi^*$ 发出*左*。格子 $6$ 位于冰洞 $5$ 与 $7$ 之间，两条指令在 $Q^*$ 下价值相等，所以这次分歧只是对一个精确平局的不同裁决。价值在智能体常访的格子里最精确，而在很少访问的右上角则较粗糙。

### 步长调度对比

在平静的冰面上，目标不带转移噪声，前文的压缩论证允许常数步长 $\alpha = 0.9$。此时回合预算的八分之一几乎总是足够，且在这里最终表的贪心策略在每个回合都到达终点：

```{.python .input #qlearning-reading-the-curve-honestly-3}
%%tab pytorch, jax
calm = gym.make('FrozenLake-v1', is_slippery=False)
table = np.zeros((mdp.num_states, mdp.num_actions))
calm_visits = np.zeros_like(table)
list(q_learning(0, table, calm_visits, calm, 512, gamma,  # fills table
                alpha=lambda n: 0.9))
print(f'calm ice, 512 episodes ({calm_visits.sum():,.0f} steps), alpha = 0.9: '
      f'greedy policy succeeds '
      f'{d2l.evaluate(calm, lambda s, rng: int(table[s].argmax()), 100):.0%}')
```

平静冰面上的一次运行大约花费 $3{,}500$ 个环境步，而湿滑冰面上的一次运行约为 $96{,}000$ 步。在少数失败的运行中，智能体到达终点的次数太少，价值无法回流到起点，这是 :numref:`sec_exploration` 所研究的探索失败。设定大部分成本的是转移噪声，而不是学习规则本身。在湿滑冰面上，步长就有影响了。我们通过跟踪一个表项 $Q(s_0, \textrm{left})$ 在相同种子上比较三种日程，其精确值 $0.180$ 即 $\pi^*$ 下起点的价值。图中画的是跨种子的中位数，带宽从最小值到最大值：

```{.python .input #qlearning-reading-the-curve-honestly-4}
%%tab pytorch, jax
a0 = int(pi_star[0])          # FrozenLake's actions: left, down, right, up
trace = {}
for name, alpha in [('0.9 (constant)', lambda n: 0.9),
                    ('1/(1 + 0.1 n)', lambda n: 1 / (1 + 0.1 * n)),
                    ('1/(1 + n)', lambda n: 1 / (1 + n))]:
    runs = []
    for seed in range(num_seeds):
        Qa = np.zeros_like(Q[0])  # updated in place: read after each episode
        runs.append([Qa[0, a0] for _ in q_learning(
            seed, Qa, np.zeros_like(Qa), env, num_episodes, gamma, alpha)])
    trace[f'alpha = {name}'] = np.array(runs)
    print(f'alpha = {name:>14}: final estimates {np.round(runs, 3)[:, -1]}')
print(f'peak of each 1/(1 + 0.1 n) run:  '
      f'{np.round(trace["alpha = 1/(1 + 0.1 n)"].max(axis=1), 3)}')
d2l.plot_curves(trace, xlabel='episode', ylabel='estimate of Q(s0, left)',
                reference=Q_star[0, a0])
```

常数步长从不落定。每个目标都把估计朝其误差方向移动 $90\%$，因此在 $4{,}000$ 个回合后，最终估计围绕 $0.180$ 大幅散布，从接近 $0.05$ 到超过 $0.25$。默认日程在典型运行中收敛到距精确值约 $0.02$ 之内。日程 $1/(1 + n)$ 同样满足 Robbins–Monro 条件，但在这一预算下每次运行都停在 $0.03$ 以下——精确值的六分之一——因为由全零表算出的早期目标保有完整的权重。这正是 Even-Dar 与 Mansour 预言的慢速率。条件保证的是极限；它们并不为有限的预算挑选日程。

### 估计与数据采集之间的反馈

行为策略取决于当前的估计，所以估计中的误差会改变接下来采集到哪些数据。如果 $Q(s, a)$ 过大，$\epsilon$ 贪心策略会更常选择 $a$，从而采集到把估计往下拉的目标的转移。如果 $Q(s, a)$ 过小，该动作只有在智能体探索时才会被尝试，而且正如上面的运行所示，误差修正得很慢。于是高估会自我纠正，而低估不会——这就是上面那次偏低运行的第一步动作迟迟不变的原因。

在更新的不动点处，期望修正对行为策略所访问的每一对 $(s, a)$ 都消失：在那里 $Q(s, a) = (\mathcal{T}Q)(s, a)$。这还不是最优性方程，因为 $\mathcal{T}Q$ 中的最大值仍在从未被访问、因而从未受到约束的表项上取。一张表可以在被访问过的对上满足这些方程而仍然是错的，这就是为什么收敛结论要求每一对都被尝试。从固定的转移日志中学习的智能体会完全失去这种反馈；下一章会回到这种情况。

## 离策略学习

目标中的最大值让 Q-learning 在遵循一个策略的同时学习另一个策略。下面两个小节将为这一性质以及随之而来的偏差命名。

### 离策略目标与 SARSA

在 :eqref:`eq_td_error` 中，$\max_{a'}$ 评估的是贪心的延续，而不论行为策略在 $s'$ 处接下来采取什么动作。因此 Q-learning 是*离策略*（off-policy）的：它在数据来自探索策略 $\pi_e$ 的同时估计贪心策略的价值。同策略的替代方法从行为策略在 $s'$ 处实际选中的动作 $a'$ 自举，

$$\delta = r + \gamma\, Q(s', a') - Q(s, a).$$
:eqlabel:`eq_qlearning_sarsa`

该方法称为 *SARSA*，得名于每次更新使用的元组 $(s, a, r, s', a')$ :cite:`Rummery.Niranjan.1994,Sutton.Barto.2018`。对于固定的行为策略，SARSA 更新的期望以 $\pi_e$ 的贝尔曼期望方程为其不动点，所以 SARSA 学习的是 $Q^{\pi_e}$，即包含随机动作在内的探索策略的价值。在湿滑湖面上，保持 $\epsilon = 0.05$ 的 SARSA 智能体会把冰洞旁的格子估得低于 $\pi^*$ 在那里的价值，因为它自己的随机步伐有时会掉进去。Q-learning 可以持续探索，同时仍然报告出与 $\pi^*$ 一致的贪心策略，就像上面那样。同样的性质使它能够从更早的经验、从另一个智能体或从固定日志中学习，只要数据覆盖了贪心策略所需的对。把表换成网络后，这种灵活性会让学习变得不稳定，下一章将展示这一点。

### 最大化偏差

带噪估计的最大值倾向于超过其期望的最大值，因为最大值挑出的是误差恰好为正的那些表项。由于最大值是凸的，$\mathbb{E}[\max_{a'} \hat{Q}(s', a')] \geq \max_{a'} \mathbb{E}[\hat{Q}(s', a')]$，而每一个从带噪行自举的目标都继承了这种*最大化偏差*。上面的步长轨迹展示了它。在默认日程下，$Q(s_0, \textrm{left})$ 的估计先爬升到 $0.180$ 以上，然后才落定。没有噪声时估计不可能这样做。从一张全零表出发，在奖励从不为负的情况下，每一次精确回溯都只能把价值朝 $Q^*$ 抬高，因此价值迭代是从下方逼近 $0.180$ 的。而中位数轨迹在第 $500$ 到第 $1{,}500$ 个回合之间保持在约 $0.22$ 或更高；噪声经过最大值被推了上去。所打印各次运行的峰值约在 $0.2$ 与 $0.33$ 之间，在十二个种子上大多数运行都以这种方式过冲，幅度从百分之几到超过十分之一。常数步长的估计更嘈杂，过冲得更远，在最初一千个回合的大部分时间里达到约 $0.5$。

随着表格估计收敛，偏差会缩小，但在函数近似下它可以持续存在，因为那里的噪声不会消失。双 Q-learning 维护两个估计器，用一个挑选最大化动作、用另一个评估它，从而消除向上偏差，尽管它的估计可能偏低 :cite:`vanHasselt.2010`。练习 :exref:`ex_qlearning-maximization-bias` 在一个偏差会误导智能体的任务上构造了它。

## 在学习到的模型中规划

Q-learning 对每个转移只使用一次。它移动一个表项然后丢弃样本，当下次目标的价值发生变化时，那个旧转移已不在那里把变化传回去。同样的转移可以改为被计数。令 $N(s, a, s')$ 统计在 $a$ 下从 $s$ 到 $s'$ 的观测转移数，并令 $N(s, a) = \sum_{s'} N(s, a, s')$。这些计数给出一个估计模型，

$$
\begin{aligned}
\hat{P}(s' \mid s, a) &= \frac{N(s, a, s')}{N(s, a)}, \\
\hat{r}(s, a) &= \frac{1}{N(s, a)} \sum_{\textrm{visits of } (s, a)} r,
\end{aligned}
$$

即每个后继的经验频率和每一对的平均奖励。在 $(\hat{P}, \hat{r})$ 上做价值迭代——把估计当作精确值——称为*确定性等价*（certainty equivalence）。它把无模型的问题重新变回 :numref:`sec_valueiter` 的问题。

`Counts` 包装一个环境：它让每一步原样通过，并记录 $N(s, a, s')$ 与奖励之和。由于 `q_learning` 只通过 `reset` 和 `step` 接触环境，它在这个包装器上原样运行，学到与不用包装器时相同的表。`learned_model` 把计数化为 $\hat{P}$ 与 $\hat{r}$，并以 `d2l.TabularMDP` 返回。从未尝试过的对的那些行保持为零，所以规划器把它们当作毫无价值的死路：

```{.python .input #qlearning-planning-in-a-learned-model-1}
%%tab pytorch, jax
class Counts(gym.Wrapper):
    """Pass every step through and count it: N[s, a, s'] and summed rewards."""
    def __init__(self, env):
        super().__init__(env)
        n_s, n_a = env.observation_space.n, env.action_space.n
        self.N, self.R = np.zeros((n_s, n_a, n_s)), np.zeros((n_s, n_a))

    def reset(self, **kwargs):
        self.s, info = self.env.reset(**kwargs)
        return self.s, info

    def step(self, a):
        s_next, r, terminated, truncated, info = self.env.step(a)
        self.N[self.s, a, s_next] += 1
        self.R[self.s, a] += r
        self.s = s_next
        return s_next, r, terminated, truncated, info

def learned_model(counts, gamma):
    """Certainty equivalence: the empirical kernel and mean rewards."""
    n = np.maximum(counts.N.sum(axis=-1), 1)   # unvisited pairs: zero rows
    return d2l.TabularMDP(counts.N / n[..., None], counts.R / n, gamma)
```

模型对数据的利用能好多少？我们给 Q-learning 一个 $500$ 回合的短预算和一个 $2{,}000$ 回合的较长预算，各自是一次带完整探索日程的独立运行。在每次运行的转移上，我们比较两张表：Q-learning 学到的表，以及估计模型的动作价值——它是模型价值迭代解的一次回溯。`grade` 返回一张表相对于 `V_star` 的 sup 范数价值误差，以及它的贪心策略的精确成功率，由 `success` 计算：

```{.python .input #qlearning-planning-in-a-learned-model-2}
%%tab pytorch, jax
def grade(Q, V_star, success):   # sup-norm error, success of greedy policy
    return (np.abs(Q.max(axis=-1) - V_star).max(),
            success(np.eye(Q.shape[-1])[Q.argmax(axis=-1)]))

for budget in [500, 2000]:
    rows = []
    for seed in range(num_seeds):
        counts, Qs = Counts(env), np.zeros((mdp.num_states, mdp.num_actions))
        list(q_learning(seed, Qs, np.zeros_like(Qs), counts, budget,
                        gamma))                    # fills Qs and the counts
        model = learned_model(counts, gamma)
        Q_model = model.backup(d2l.value_iteration(model, 500)[-1])
        rows.append([counts.N.sum(), *grade(Qs, V_star, success),
                     *grade(Q_model, V_star, success)])
    n, err_q, win_q, err_m, win_m = np.median(rows, axis=0)
    print(f'{budget} episodes, median {n:,.0f} steps '
          f'(medians over {num_seeds} seeds)')
    print(f'  Q-learning:        max |V - V*| {err_q:.3f}, success {win_q:.3f}')
    print(f'  planning in model: max |V - V*| {err_m:.3f}, success {win_m:.3f}')
```

数据很少时，即约 $10{,}000$ 步，规划出的贪心策略更好。它通常约每三次中有两次到达目标，而 Q-learning 的策略约每两次中有一次，并且在十次运行中约有九次至少同样好。这一预算下的最坏价值误差由少数很少被访问的格子决定。对模型而言它通常更小，但并不总是如此，这里打印的五次运行恰好偏向 Q-learning。在约 $47{,}000$ 步时，两个贪心策略在大多数运行中都是最优的，而规划出的价值准确度约为两倍。它们在几乎每个种子上都更好，并且在回合数翻倍之后仍与 Q-learning 的表大致同样精确。原因正是那个手工演算的转移所展示的。Q-learning 每次访问只把一个转移的价值传回一步，所用目标来自该转移到达时还是错的表。模型保留每一个转移，价值迭代的几百轮扫描中的每一轮都会把目标的奖励传遍它们全部。练习 :exref:`ex_qlearning-batch-td-monte-carlo` 在一个两状态过程中展示了同样的效应。

模型有它自己的代价。它要存储 $|\mathcal{S}|^2 |\mathcal{A}|$ 个计数，这里是约一千个数，而对于大的状态空间则太多了，并且每一批新数据都意味着要重新求解它。规划器还完全信任估计：从未尝试过的对看起来毫无价值，而尝试过一次恰好走运的对看起来比实际更好。:numref:`sec_model_based` 在 Pendulum 上用回归代替计数拟合这样的模型，并在其中做规划。

智能体现在可以仅凭样本学到最优动作价值并据此行动，也可以把同样的样本变成一个模型并在其中规划。两者都取决于它如何采集数据，而这里使用的 $\epsilon$ 贪心规则很粗糙。被迫每二十步随机行动一次时，即使是 $\pi^*$ 也只有约 $54\%$ 的成功率，而不是 $73\%$，而且贪心表需要一个有限的动作集来取最大值。:numref:`sec_exploration` 追问另一种规则能否在损失更少的同时学到同样多；本章后文中，策略本身成为被学习的对象。

## 小结

Q-learning 用一次观测到的转移替换贝尔曼回溯中的期望，并把被访问的表项沿时序差分误差 $\delta$ 移动一步 $\alpha$。期望步是一次阻尼的价值迭代步，并且由于贝尔曼算子收缩，当每一对都被尝试无穷多次且步长满足 Robbins–Monro 条件时，表格型 Q-learning 收敛到 $Q^*$。它是一种半梯度方法：在转移随机时，对平方时序差分误差做梯度下降会收敛到别处，即双采样问题。在湿滑湖面上，它的贪心表在典型运行中是最优的，步长日程决定它多快到达，而目标中的最大值使它成为离策略的，并在估计带噪时把它们向上偏。统计同样的转移并在估计模型中规划，可以从同样的数据得到更准确的价值，代价是存储和求解模型。

## Exercises

1. **批量 TD 与蒙特卡洛。** 马尔可夫奖励过程是一个没有
   动作的 MDP：每个状态在奖励与后继状态上都有固定的
   分布。这样一个过程有两个非终止状态 $x$ 和 $y$，且
   $\gamma = 1$。一批数据包含八个回合：一个从 $x$ 移动到
   $y$、奖励为 $0$，然后以奖励 $0$ 终止；六个从 $y$ 出发
   并以奖励 $1$ 终止；一个从 $y$ 出发并以奖励 $0$ 终止。
   TD(0) 是 :eqref:`eq_td_error` 去掉最大值后的
   状态价值形式，
   $V(s) \leftarrow V(s) + \alpha \big(r + \gamma V(s') - V(s)\big)$。
    1. 从该批数据计算 $V(x)$ 与 $V(y)$ 的蒙特卡洛估计，
       以及 TD(0) 以较小步长把该批数据重放多次时
       所收敛到的值。
    1. 哪一对估计在八个观测回报上具有更小的
       平方误差？
    1. 通过计数估计该过程的转移概率与期望奖励，
       并精确求解其贝尔曼方程。解重现了
       这两对估计中的哪一对？
    1. 你预期哪一对能更好地预测从 $x$ 出发的
       未来回合的回报，以及在对该过程的
       哪一种假设之下？

    *改编自 Richard S. Sutton 与 Andrew G. Barto，
    [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf)，
    Example 6.4.*
   :exlabel:`ex_qlearning-batch-td-monte-carlo`

1. **把截断当作终止。** 一个任务只有一个状态和一个
   动作，每步支付奖励 $1$，且永不终止。时间限制会在 $H$
   步之后截断每个回合，`FrozenLake-v1` 就是在 $100$ 步后
   这样做。一个有缺陷的实现用 `terminated or truncated`
   而不是 `terminated` 来屏蔽自举项。
    1. 在步长衰减时，估计会收敛到使一个回合 $H$ 个转移
       上的期望更新为零的那个值。求这个值作为 $\gamma$ 与
       $H$ 的函数，并把它与 $\gamma = 0.95$、$H = 100$
       时的正确值 $1/(1 - \gamma)$ 相比较。
       有缺陷的实现实际上用了多大的
       折扣因子？
    1. 反过来，假设时间限制是任务的一部分，回报确实在
       $H$ 步后结束。证明不存在某个单一数字是该状态的
       正确价值。如 :numref:`sec_mdp` 中问题
       :exref:`ex_mdp-time-limits` 所做的那样，把剩余的
       步数 $h$ 加入状态。求每个状态 $(s, h)$ 的价值，
       并证明此时掩码 `terminated or truncated` 是正确的。
   :exlabel:`ex_qlearning-truncation-termination`

1. **贪心 SARSA 与 Q-learning。** SARSA 把
   :eqref:`eq_td_error` 中的最大值替换为行为策略在 $s'$ 处
   选中的动作 $a'$ 的价值，如 :eqref:`eq_qlearning_sarsa`
   所示。一种实现在更新 $Q(s, a)$ 之前先选出 $a'$，然后
   在下一步采取 $a'$。假设两种方法都在当前表上贪心
   选择动作，并按相同的固定规则打破平局。那么 SARSA
   与 Q-learning 是同一个算法吗，做出相同的动作选择、
   相同的更新？如果不同，请构造平静湖面上的一个转移
   和一组表值，使得两种方法在下一步选择
   不同的动作。

    *改编自 Richard S. Sutton 与 Andrew G. Barto，
    [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf)，
    Exercise 6.12.*
   :exlabel:`ex_qlearning-greedy-sarsa`

1. [code] **双采样反例。** ● 构造一个三状态
   MDP，每个状态只有一个动作。从状态 $s$ 出发，该动作给出奖励
   $0$ 并以 $1/2$ 的概率各自移动到 $u_1$ 或 $u_2$。从 $u_1$
   出发，它给出奖励 $1$ 并终止；从 $u_2$ 出发，它给出奖励 $0$
   并终止。用 $Q(s)$、$Q(u_1)$ 与 $Q(u_2)$ 表示这三个表项。
    1. 对采样目标 :eqref:`q_learning_optimization_problem` 的一项
       关于表求导。哪些表项的导数非零，半梯度更新
       :eqref:`eq_td_error` 又丢掉了其中的
       哪些导数？
    1. 写出这三个表项的 $Q^*$。
    1. 令 $d$ 在三个对上均匀，显式写出总体目标
       :eqref:`eq_double_sampling`，并把它作为 $\gamma$ 的
       函数以闭式最小化。最小化者相对于 $Q^*$ 扭曲了
       哪些表项，朝哪个方向扭曲？
    1. 等频地访问这三个对，用衰减步长分别运行半梯度
       更新与对 (a) 部分完整导数的随机梯度下降。
       确认两者都收敛到 (b) 与 (c) 部分所预言的
       那个点。
    1. 假设环境可以重置到 $s$，使每次访问 $s$ 都产生
       两个独立的后继。把其中一个用于目标，另一个
       用于 (a) 部分的导数。证明由此得到的随机梯度
       是平方贝尔曼残差梯度的无偏估计，
       并通过模拟确认
       它收敛到 $Q^*$。
   :exlabel:`ex_qlearning-double-sampling-counterexample`

1. [code] **有限预算下的步长。** ● 本节把一个常数步长
   与日程 $\alpha = 1/(1 + c\, n)$ 作了比较，其中
   $c = 0.1$ 与 $c = 1$，而 $n$ 统计对该表项的访问次数，
   包括当前这一次。在分析中，把某个表项收到的目标
   视为均值为 $m$、方差为 $\sigma^2$ 的
   独立抽样。
    1. 对常数 $\alpha$，求多次更新之后估计的方差。对
       $Q(s_0, \textrm{left})$ 在 $\alpha = 0.9$ 时求值，取目标
       $r + \gamma V^*(s')$，其中 $s'$ 取自 `mdp.P[0, a0]`、
       `V_star` 取自本节，并把所得标准差与该节打印的
       常数步长最终估计围绕精确值 $0.180$ 的散布相比较。
       这一表项破坏了分析的哪一条假设，其余
       散布又从何而来？
    1. 对 $c = 1$，把 $n$ 次访问后的估计写成初始值
       与 $n$ 个目标的加权和。零初始值获得
       多大的权重？
    1. 对一般的 $c$，把 $n$ 次访问后第 $k$ 个目标的权重
       写成一个乘积，并把该乘积的对数与一个积分
       相比较，
       说明在 $k$ 很大且 $k \leq n$ 时该权重像 $k^{1/c - 1}$
       那样随 $k$ 增长。$c = 0.1$ 如何对待那些由早期
       不准确的表计算出的目标？
    1. 在湿滑湖面上扫描 $c \in \{0.01, 0.03, 0.1, 0.3, 1\}$，
       每个值五个种子，并针对 $c$ 画出最终误差
       $|\hat{Q}(s_0, \textrm{left}) - Q^*(s_0, \textrm{left})|$ 与所有表项上的
       sup 范数误差 $\|\hat{Q} - Q^*\|_\infty$。用 (a) 与 (c)
       部分解释曲线的形状。两种误差度量是否选出
       相同的 $c$？
   :exlabel:`ex_qlearning-step-sizes`

1. [code] **样本与回溯的比较。** ● 把 `Q_star` 作为真值。
    1. 记录湿滑湖面上 `q_learning` 每个回合之后的
       $\|\hat{Q} - Q^*\|_\infty$，并针对 `visits` 台账统计的
       环境步数画图。在同一坐标轴上，画出价值迭代的误差，
       其中 $Q_k$ = `d2l.value_iteration` 第 $k$ 次迭代的
       `mdp.backup`，针对每轮扫描 $64$ 次贝尔曼回溯的
       总次数作图。价值迭代需要多少次回溯才能
       达到 Q-learning 在 $4000$ 个回合后
       达到的误差？
    1. 在 `Counts(env)` 上运行 `q_learning`，并在 $100$、
       $400$、$1000$ 与 $4000$ 个回合之后用 `d2l.value_iteration`
       求解 `learned_model`，如本节所做。在同一环境步处
       把模型动作价值的误差加入图中。
       模型需要多少
       环境步才能达到 Q-learning 在 $4000$ 个回合后的
       误差，每次求解模型又需要
       多少次回溯？
    1. 价值迭代消耗模型回溯，Q-learning 消耗环境步，
       而 (b) 部分的估计模型两者都消耗。假设一次环境步
       的计算量与 $b$ 次回溯相当。用你的测量结果，
       找出对哪些 $b$ 的范围，三种方法各自以
       最低总成本达到 Q-learning 在 $4000$ 个回合
       后的误差。哪些方法对无法读取转移核的
       智能体仍然可用？
   :exlabel:`ex_qlearning-samples-backups`

1. [code] **两状态任务中的最大化偏差。** ● 每个回合
   都从状态 $s_0$ 开始，它提供两个动作：*右*以奖励 $0$
   终止，*左*以奖励 $0$ 移动到状态 $s_1$。在 $s_1$ 中，
   $m$ 个动作中的每一个都以从 $\mathcal{N}(-0.1, 1)$
   抽取的奖励终止，所以*左*是个错误。取
   $\gamma = 1$、常数步长 $\alpha = 0.1$、
   零初始值，以及 $\epsilon = 0.1$ 的
   `epsilon_greedy`。
    1. 对 $m = 10$ 实现表格型 Q-learning，并针对回合
       序号画出在 $s_0$ 处采取*左*的运行比例，对
       $1000$ 次、每次 $300$ 个回合的运行取平均。一个
       按 $Q^*$ 行动的 $\epsilon$ 贪心智能体会显示多大比例？
    1. 双 Q-learning :cite:`vanHasselt.2010` 维护两张表 $Q_1$ 与
       $Q_2$，在 $Q_1 + Q_2$ 上 $\epsilon$ 贪心地行动，并在每个
       转移处以一枚公平硬币决定。正面时更新
       $$Q_1(s, a) \leftarrow Q_1(s, a) + \alpha \big( r + \gamma\, Q_2(s', \mathrm{argmax}_{a'} Q_1(s', a')) - Q_1(s, a) \big),$$
       反面时对调两张表应用同样的更新。把它的曲线
       加入图中。
    1. 通过*左*可达的每个奖励均值都是负的。解释
       Q-learning 对 $Q(s_0, \textrm{left})$ 的估计为什么仍会
       变成正的。预测 $m = 1$ 与 $m = 100$ 时 Q-learning
       曲线如何变化，并加以检验。$m = 100$ 时的效应中，
       哪一部分来自带噪估计，哪一部分来自从未被尝试的动作？

    *改编自 Richard S. Sutton 与 Andrew G. Barto，
    [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf)，
    Example 6.7.*
   :exlabel:`ex_qlearning-maximization-bias`

1. [code] **悬崖上的 SARSA 与 Q-learning。** ● 在
   `CliffWalking-v1` 中，智能体从 $4 \times 12$ 网格的
   左下角走到右下角。每步花费 $-1$，而沿底边走进
   悬崖的一步花费 $-100$ 并让智能体回到起点。取
   $\gamma = 1$、常数步长 $\alpha = 0.5$ 以及常数
   $\epsilon = 0.1$。
    1. 编写 `sarsa`，即 `q_learning` 的副本：在更新前用
       `d2l.epsilon_greedy` 选出下一个动作 $a'$，把它用于
       目标 :eqref:`eq_qlearning_sarsa`，然后采取它。在十个
       种子上把两种方法各训练 $500$ 个回合，并画出每回合的回报。
    1. 从起点出发，沿着每张最终表的贪心策略走一遍。每种
       方法学到哪条路径，它有多长？哪种方法在学习过程中
       收集到更多奖励，为什么这两个答案
       不同？
    1. 让 $\epsilon$ 在训练中降到零。两条学到的路径
       会发生什么变化，每种方法在极限下学到的值
       又是哪些？

    *改编自 Richard S. Sutton 与 Andrew G. Barto，
    [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf)，
    Example 6.6.*
   :exlabel:`ex_qlearning-cliff-walking`

[Discussions](https://d2l.discourse.group/t/36797)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §14.3]{.kicker}

时序差分学习<br>**抽样回溯 · Q-learning 与 SARSA · 双采样偏差 · Robbins-Monro 步长 · 最大化偏差 · 确定性等价规划**
:::
:::

::: {.slide title="Learning to Act Without the Transition Table P"}
[动机与思维模型]{.kicker}

动态规划利用已知的张量 $P(s' \mid s, a)$ 对所有可能的滑动求和，而被放到未知湖面上的智能体每一步只观测到一个已实现的转移：

::: {.cols .vc}
::: {.col}
- **单样本现实：** 在格子 9 处发出*下*指令，只会从环境中得到一次抽样 $(r, s')$，而绝不是格子 8、13 和 10 上的完整分布 $(1/3, 1/3, 1/3)$。
- **随机近似：** Sutton（1988）与 Watkins（1989）把贝尔曼回溯中的精确期望替换为单个观测到的后继，并向它迈出一个小阻尼步 $\alpha$。
:::

::: {.col .fig}
![](../img/mdl-rl-gridworld.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="Why Model-Free Control Learns Action Values Q"}
[状态价值与动作价值]{.kicker}

::: {.cols .vc}
::: {.col}
$$(\mathcal{T}Q)(s, a) = r(s, a) + \gamma \sum_{s' \in \mathcal{S}} P(s' \mid s, a) \max_{a' \in \mathcal{A}} Q(s', a')$$

- **为什么 $V^*(s)$ 无法被采样：** 在 $\max_a \mathbb{E}_{s'}[r + \gamma V(s')]$ 中，$\max_a$ 位于期望*之外*。
- **为什么 $Q^*(s, a)$ 可以被采样：** 对固定的 $(s, a)$，$\mathbb{E}_{s'}$ 位于 $\max_{a'} Q(s', a')$ *之外*，因此 $r + \gamma \max_{a'} Q(s', a')$ 是 $(\mathcal{T}Q)(s, a)$ 的无偏样本。
:::

::: {.col .fig}
@fig:ch14-rl-max-expectation-order
:::
:::
:::

::: {.slide title="From Exact Bellman Backups to Sampled Targets"}
[Q-learning 回溯]{.kicker}

面板 (c) 与面板 (d) 的对比展示了 Q-learning 如何用单个观测转移替换环境平均，同时保留下一个状态 $s'$ 处的贪心最大化：

![](../img/mdl-rl-backups.svg){.nostretch width=95%}

$$\delta_t = r_t + \gamma \max_{a' \in \mathcal{A}} Q(s_{t+1}, a') - Q(s_t, a_t), \qquad Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha\,\delta_t$$

- **时序差分（TD）误差 $\delta_t$：** 度量一步自举目标 $y_t = r_t + \gamma \max_{a'} Q(s_{t+1}, a')$ 与当前估计 $Q(s_t, a_t)$ 之间的差距。
:::

::: {.slide title="Bootstrapping vs. Monte Carlo Estimation"}
[价值目标的偏差-方差权衡]{.kicker}

::: {.cols .vc}
::: {.col}
- **蒙特卡洛目标（$R_t = \sum_{k \geq 0} \gamma^k r_{t+k}$）：** 必须等到回合终止；对行为策略的值 $Q^{\pi_e}$ 无偏，但在整个回合尾段累积了很高的转移方差。
- **一步 TD 目标（$y_t = r_t + \gamma \max_{a'} Q(s_{t+1}, a')$）：** 在每个转移之后在线更新，单步方差低，以当前表的偏差换取尾段噪声的消除，同时离策略地估计 $Q^*$。
:::

::: {.col .fig .big}
@fig:ch14-rl-mc-vs-td
:::
:::
:::

::: {.slide title="Tracing Backward Value Flow Across Visits"}
[手工演算示例]{.kicker}

::: {.cols .vc}
::: {.col}
- **第一个目标表项（$14 \xrightarrow{\textrm{right}} 15$）：** 终止目标 $y = 1$ 把 $Q(14, \textrm{right})$ 更新为 $0.500$。
- **步入 14（$13 \xrightarrow{\textrm{right}} 14$）：** 自举得到 $y = 0.95(0.500) = 0.475$，令 $Q(13, \textrm{right}) \leftarrow 0.238$。
- **滑向未访问的 10（$14 \xrightarrow{\textrm{right}} 10$）：** 目标 $y = 0$ 把 $Q(14, \textrm{right})$ 拉到 $0.250$，说明为什么 $\alpha_n$ 必须衰减。
:::

::: {.col .fig .big}
@fig:ch14-rl-visit-propagation
:::
:::
:::

::: {.slide title="Why Q-Learning Is Semi-Gradient, Not Least Squares"}
[双采样问题]{.kicker}

::: {.cols .vc}
::: {.col}
$$L(Q) = \mathbb{E}_d\big[(Q - \mathcal{T}Q)^2\big] + \mathbb{E}_d\big[\textrm{Var}(y \mid s, a)\big]$$

- **为什么对 $\delta^2$ 求全梯度会失败（Baird, 1995）：** 最小化经验的 $\delta_i^2$ 会惩罚转移方差 $\textrm{Var}(y \mid s, a)$，把随机分支的价值 $Q(u_1), Q(u_2)$ 彼此拉近。
- **半梯度修正：** 在更新步中把 $y_i = r_i + \gamma \max_{a'} Q(s_i', a')$ 固定住，使得 $\mathbb{E}[\delta \mid s, a] = (\mathcal{T}Q)(s, a) - Q(s, a)$。
:::

::: {.col .fig}
@fig:ch14-rl-double-sampling
:::
:::
:::

::: {.slide title="Robbins-Monro Step Sizes and Convergence"}
[平均掉转移噪声]{.kicker}

在对 $(s, a)$ 的第 $n$ 次访问时，取 $\alpha_n = 1/n$ 计算的是目标的精确样本均值；更一般地，Robbins 与 Monro（1951）要求：

$$\sum_{n=1}^{\infty} \alpha_n = \infty, \qquad \sum_{n=1}^{\infty} \alpha_n^2 < \infty$$

- **渐近收敛定理（Watkins 与 Dayan, 1992）：** 在 $\gamma < 1$ 的有限 MDP 中，若每一对 $(s, a)$ 都被访问无穷多次且 $\alpha_n(s, a)$ 满足 Robbins-Monro 条件，则 $Q_n \to Q^*$ 以概率 $1$ 成立。
- **$\alpha_n = 1/n$ 的有限预算陷阱：** 等权重让早期目标（在 $Q$ 还基本全零时自举得到）获得与后期目标相同的权重，所需更新次数在 $1/(1-\gamma)$ 中呈指数增长（Even-Dar 与 Mansour, 2003）。
- **多项式权重的默认值：** 我们的日程 $\alpha_n = 1/(1 + 0.1\,n)$ 满足 Robbins-Monro 条件，同时让第 $k$ 个目标的权重正比于 $\approx k^9$，从而迅速遗忘早期那些零目标。
:::

::: {.slide title="Masking Bootstraps on Termination Only"}
[正确处理回合结束]{.kicker}

当一步落在 $s'$ 时，我们必须在物理终止（`terminated=True`）时把自举项 $\max_{a'} Q(s', a')$ 置零，但在时钟截断（`truncated=True`）时保留它：

::: {.cols .vc}
::: {.col}
$$\delta = r + \gamma\big(1 - \mathbf{1}(s'\text{ terminal})\big)\max_{a'} Q(s', a') - Q(s, a)$$

- **终止的冰洞与目标：** 它们的未来回报为零，所以 `(1 - terminated)` 屏蔽掉 `Q[s_next].max()`。
- **100 步时限：** 它只是在仍可继续的冰面上停止记录；若按 `truncated` 屏蔽，就会错误地把第 100 步附近的价值推向零。
:::

::: {.col .fig}
![](../img/mdl-rl-termination.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="Epsilon-Greedy Behavior Policy with Tie-Breaking"}
[确保每一对都被尝试]{.kicker}

为了防止贪心选择卡在未访问的零表上，或永久忽略某个被低估的动作，行为策略 $\pi_e$ 以概率 $\epsilon$ 进行探索：

$$\pi_e(a \mid s) = \begin{cases} 1 - \epsilon + \epsilon / |\mathcal{A}| & \text{if } a = \mathrm{argmax}_{a'} Q(s, a') \\ \epsilon / |\mathcal{A}| & \text{otherwise} \end{cases}$$

@qlearning-the-implementation-3

- **为什么随机打破平局必不可少：** 在全零表上，`np.argmax` 会确定性地返回索引 `0`（*左*），而均匀地打破平局则即使在 $\epsilon$ 很小时也能探索。
:::

::: {.slide title="The Tabular Q-Learning Training Loop"}
[NumPy 实现]{.kicker}

`q_learning` 在训练的前一半把 $\epsilon$ 从 $1.0$ 线性衰减到 $0.05$，并按每一对的访问计数 `visits[s, a]` 缩放其步长：

```{.python #qlearning-exercises}
for episode in range(num_episodes):
    s, done, ret = env.reset()[0], False, 0.0
    while not done:
        a = epsilon_greedy(Q[s], epsilon(episode), rng)
        s_next, r, terminated, truncated, _ = env.step(a)
        visits[s, a] += 1
        delta = r + gamma * (1 - terminated) * Q[s_next].max() - Q[s, a]
        Q[s, a] += alpha(visits[s, a]) * delta
        s, done, ret = s_next, terminated or truncated, ret + r
```

- **纯索引运算：** 每个环境步只更新一个表项 `Q[s, a]`，使用 `(s, a, r, s_next, terminated)` 在 $O(|\mathcal{A}|)$ 时间内完成。
:::

::: {.slide title="Why the Training Curve Plateaus Near 0.50"}
[行为回报与贪心评估]{.kicker}

在湿滑 FrozenLake 上，跨 5 个种子、每个 $4{,}000$ 个回合，训练回报的 200 回合移动平均上升并在 $0.50$ 附近趋平：

::: {.cols .vc}
::: {.col}
- **这条曲线实际度量的是什么：** 训练回报评价的是*行为策略* $\pi_e$，它在第 $2{,}000$ 个回合之后仍每二十步随机行动一次（$\epsilon = 0.05$）。
- **探索的代价：** 即使是精确的最优策略 $\pi^*$，被迫以 $\epsilon = 0.05$ 随机行动时，其 100 步成功率也从 **$73.0\%$ 降到 $53.7\%$**。
:::

::: {.col .fig}
@!qlearning-the-implementation-5
:::
:::
:::

::: {.slide title="Grading Learned Tables Against Exact V* and Q*"}
[精确模型评估]{.kicker}

以 $\epsilon = 0$ 通过精确策略评估来评估学到的贪心策略 $\mathrm{argmax}_a \hat{Q}(s, a)$，结果显示每个种子都恢复出了最优策略：

@!qlearning-reading-the-curve-honestly-1

- **贪心遗憾为零：** 每个种子在 $Q^*$ 下的遗憾均为 $0.000$，并在中位数约 $96{,}000$ 个环境步之后达到完整的 **$73.0\%$** 成功率。
- **不对称的误差：** 状态价值 $\max_a \hat{Q}(s, a)$ 与 $V^*$ 的差距在 $0.03$ 以内，而次优动作表项的误差更大（$0.05$–$0.17$），因为这些表项只在随机探索步中被访问。
:::

::: {.slide title="Learned Q-Table vs. Exact Value Iteration"}
[可视化贪心策略]{.kicker}

把种子 0 学到的价值 $\max_a \hat{Q}(s, a)$ 和它的贪心指令与精确价值迭代相对照，印证了考虑滑动的最优策略：

@!qlearning-reading-the-curve-honestly-2

- **格子 6 处的精确平局判定：** 种子 0 在格子 6 处发出*右*（`>`），而价值迭代选择了*左*（`<`）；两个动作的 $Q^*(6, \textrm{left}) = Q^*(6, \textrm{right})$ 完全相同，掉入冰洞的风险也都是 $1/3$。
:::

::: {.slide title="Step-Size Schedules on Calm vs. Slippery Ice" layout="tight"}
[有限预算下的收敛动力学]{.kicker}

::: {.cols .vc}
::: {.col}
在确定性的平静冰面上，目标没有转移方差，因此常数 $\alpha = 0.9$ 能在 $3{,}500$ 步内解出湖面；在湿滑冰面上，用 $Q(s_0, \textrm{left})$ 对照 $Q^*(s_0, \textrm{left}) = 0.180$ 来跟踪，可以把三种日程区分开：

- **常数 $\alpha = 0.9$：** 从不落定，随着一次次滑动在 $0.05$ 与 $0.25+$ 之间剧烈振荡。
- **样本均值 $1/(1+n)$：** 始终困在 $0.03$ 以下，因为早期的零目标保有完整的 $1/n$ 权重。
- **默认值 $1/(1+0.1n)$：** 衰减得足够慢，能遗忘早期的零目标，并落定在 $0.180$ 附近。
:::

::: {.col}
@!qlearning-reading-the-curve-honestly-4[out=2]
:::
:::

@!qlearning-reading-the-curve-honestly-4[out=1]
:::

::: {.slide title="Off-Policy Q-Learning vs. On-Policy SARSA"}
[目标策略与行为策略]{.kicker}

::: {.cols .vc}
::: {.col}
$$\delta_{\textrm{Q}} = r + \gamma \max_{a'} Q(s', a') - Q(s, a)$$
$$\delta_{\textrm{SARSA}} = r + \gamma\,Q(s', a') - Q(s, a)$$

- **离策略（Q-learning）：** 无论哪个行为策略生成了 $(s, a, r, s')$，都为贪心目标策略学习 $Q^*$。
- **同策略（SARSA）：** 从接下来实际采取的动作 $a' \sim \pi_e(\cdot \mid s')$ 自举，收敛到 $Q^{\pi_e}$。
:::

::: {.col .fig}
@fig:ch14-rl-q-vs-sarsa
:::
:::
:::

::: {.slide title="Maximization Bias and Double Q-Learning"}
[为什么带噪的最大值会过冲]{.kicker}

在上面 $Q(s_0, \textrm{left})$ 的步长轨迹中，从零出发的精确回溯从下方单调逼近 $0.180$，而 Q-learning 却在第 500 与 1,500 个回合之间过冲到 $0.22$–$0.33$：

$$\mathbb{E}\Big[\max_{a' \in \mathcal{A}} \hat{Q}(s', a')\Big] \geq \max_{a' \in \mathcal{A}} \mathbb{E}\big[\hat{Q}(s', a')\big]$$

- **关于 $\max$ 的 Jensen 不等式：** 对带噪估计取最大值，会选中当前估计误差为正的那个动作，从而把每个自举目标向上偏。
- **双 Q-learning（van Hasselt, 2010）：** 维护两个独立的表 $\hat{Q}_A$ 与 $\hat{Q}_B$，用 $\hat{Q}_A$ 选出 $a^* = \mathrm{argmax}_{a'} \hat{Q}_A(s', a')$，用 $\hat{Q}_B(s', a^*)$ 评估其目标，从而消除向上的最大化偏差。
:::

::: {.slide title="Certainty-Equivalent Planning in a Learned Model"}
[样本效率：无模型与基于模型]{.kicker}

与其在一次 TD 步之后丢弃每个转移 $(s, a, r, s')$，我们可以把经验转移计数 $N(s, a, s')$ 汇总成 $\hat{P}(s' \mid s, a) = N(s, a, s')/N(s, a)$，并在 $(\hat{P}, \hat{r})$ 上做价值迭代：

@!qlearning-planning-in-a-learned-model-2

- **全局与局部传播：** 在 500 个回合（约 $10{,}000$ 步）时，在 $\hat{P}$ 中规划的中位成功率为 $63.9\%$，而 Q-learning 为 $48.6\%$，因为价值迭代同时把奖励扫过所有已记录的转移。
:::

::: {.slide title="Concept Check: Temporal-Difference Control"}
[检验你的理解]{.kicker}

检验你对 TD 更新、步长和经验模型的理解：

1. **手工 TD 更新：** 设 $Q(14, \textrm{right}) = 0.25$，下一次访问时*右*滑入终止目标（$r = 1$）。取 $\alpha = 0.5$，TD 误差 $\delta$ 是多少？更新后的表项是多少？
2. **Robbins-Monro 条件：** 为什么 $\alpha_n = 1/(1 + n)$ 满足 Robbins-Monro 收敛定理，却在湿滑 FrozenLake 上经过 $4{,}000$ 个回合后表现很差？
3. **基于模型的陷阱：** 在确定性等价规划中，对于只尝试过一次且恰好滑入冰洞的状态-动作对 $(s, a)$，经验核 $\hat{P}$ 假设了什么？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 由于目标是终止状态，目标为 $y = 1.0$，TD 误差为 $\delta = 1.0 - 0.25 = +0.75$，且 $Q(14, \textrm{right}) \leftarrow 0.25 + 0.5(0.75) = 0.625$。
2. $\alpha_n = 1/(1+n)$ 对所有目标等权（$1/n$ 样本均值）；由于早期目标是从全零表自举得到的，要在 $1/(1-\gamma) = 20$ 的量级上经过指数多次访问才能冲掉这些零值。
3. 当 $N(s, a) = 1$ 时，$\hat{P}(\textrm{hole} \mid s, a) = 1/1 = 1.0$；规划器完全信任经验估计，把 $(s, a)$ 当作必然掉入冰洞，直到探索迫使它再次访问。
:::
:::

::: {.slide title="Summary: Model-Free and Model-Based Tabular Control"}
[要点回顾]{.kicker}

| 方法 | 目标 / 更新规则 | 策略类型与关键性质 |
|:--|:--|:--|
| **蒙特卡洛** | $Q(s_t, a_t) \leftarrow Q + \alpha(R_t - Q(s_t, a_t))$ | 无偏目标；在整个回合尾段方差较高 |
| **SARSA** | $Q(s, a) \leftarrow Q + \alpha(r + \gamma Q(s', a') - Q(s, a))$ | 同策略 TD；学到包含探索风险的 $Q^{\pi_e}$ |
| **Q-Learning** | $Q(s, a) \leftarrow Q + \alpha(r + \gamma \max_{a'} Q(s', a') - Q(s, a))$ | 离策略半梯度 TD；在 Robbins-Monro 条件下收敛到 $Q^*$ |
| **Double Q-Learning** | $y = r + \gamma Q_B(s', \mathrm{argmax}_{a'} Q_A(s', a'))$ | 把动作选择与评估解耦，以消除最大值偏差 |
| **经验规划** | 在 $\hat{P} = N(s,a,s')/N(s,a)$ 上求解 $V = \mathcal{T}_{\hat{P}, \hat{r}} V$ | 样本效率高；需要 $O(|\mathcal{S}|^2|\mathcal{A}|)$ 的模型存储 |
:::

