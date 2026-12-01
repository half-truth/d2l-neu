# 动态规划
:label:`sec_valueiter`

上一节把冰湖写成了两个数组和一个折扣因子，并留下了一个未决的问题。在单元格 9 中，*down* 是唯一不会让智能体滑进旁边洞里的指令，但它有三分之二的概率使智能体横向滑动。这种安全性值得损失的那些步数吗？在平静的冰面上这本无可权衡：通往目标的最短路径需要六步，沿它行走就是最优。而在湿滑的冰面上，最短路径会从洞旁经过，一步前进的指令可能在一次打滑中终结整个回合。哪条指令最好，无法从下一个单元格直接读出。它取决于智能体若从此处继续良好行动，落到它可能到达的每个单元格后还能期望多少奖励。

Richard Bellman 在 20 世纪 50 年代研究了这类多阶段决策，发现这个分数——一个状态的*价值*——满足一个局部方程 :cite:`BellmanDPBook`。一个单元格的价值是一步移动的奖励加上该移动所到达单元格的折后价值，并在各次打滑上取平均。价值由整个未来定义，但每一个只与它邻居的价值相关联，因此可以通过不断重复一步前瞻把它们全部一起算出来。Bellman 把这个方法称为*动态规划*。它给出的正是后续各节的学习方法试图逼近的精确答案，而在小问题上，它们让我们能够检验那些方法。

本节为固定策略和最好的策略定义价值，推导 Bellman 方程，并证明重复前瞻会收敛，同时给出一条说明何时停止的规则。在湿滑的湖面上，它找到的策略到达目标的频率约为最短路径的十六倍，并且在四个单元格中它背离目标而行；我们会算出原因。最后我们回到上一节的接近加成奖励，计算它对最优策略的影响。这里的一切都读取已知的转移表 $P$。

```{.python .input #value-iter-dynamic-programming}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #value-iter-dynamic-programming}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #value-iter-dynamic-programming-1}
%%tab pytorch, jax
import gymnasium as gym
```

## 价值与贝尔曼方程

### 策略与价值

:numref:`sec_mdp` 把任何选择动作的规则称为策略。一般地，*策略* $\pi(a \mid s)$ 是给定状态 $s \in \mathcal{S}$ 时动作 $a \in \mathcal{A}$ 上的条件分布：在湖面的某个单元格上，*left*、*down*、*right* 和 *up* 的概率可能是 $(0.4, 0.2, 0.1, 0.3)$。我们用 $\pi(\cdot \mid s)$ 表示 $s$ 处的整个分布。*确定性*策略把它的全部概率放在一个动作上，记作 $\pi(s)$。

固定一个策略。从 $s_0$ 出发的智能体抽取 $a_t \sim \pi(\cdot \mid s_t)$，移动到 $s_{t+1} \sim P(\cdot \mid s_t, a_t)$，并收集 :numref:`sec_mdp` 的折扣回报 $\sum_t \gamma^t r(s_t, a_t)$。不同的运行给出不同的轨迹，因此我们用平均回报为起始状态打分，

$$V^\pi(s_0) = \mathbb{E}_{a_t \sim \pi(\cdot \mid s_t),\ s_{t+1} \sim P(\cdot \mid s_t, a_t)} \Big[ \sum_{t=0}^\infty \gamma^t r(s_t, a_t) \Big].$$

这是 $\pi$ 的*价值函数*。起始状态是任意的，因此 $V^\pi$ 为每个状态赋予一个数：从那里遵循 $\pi$ 行动的智能体可以期望收集的奖励。在湖面上唯一的奖励是进入目标的那一次，所以 $V^\pi(s)$ 就是从 $s$ 到达目标的概率，每次成功按进入目标那一步的 $t$ 以 $\gamma^t$ 加权。

单元格 9 处的问题比较的是各条指令，而 $V^\pi$ 是对它们的平均。*动作价值*固定第一个动作，其后遵循策略：

$$
\begin{aligned}
Q^\pi(s_0, a_0) &= r(s_0, a_0) \\
&\quad + \mathbb{E}_{a_t \sim \pi(\cdot \mid s_t),\ s_{t+1} \sim P(\cdot \mid s_t, a_t)} \Big[ \sum_{t=1}^\infty \gamma^t r(s_t, a_t) \Big].
\end{aligned}
$$

求和从 $t = 1$ 开始，因为第一个奖励已由 $a_0$ 固定：先按给定的动作走一步，然后永远遵循策略。把动作价值对策略自己的第一个动作取平均，就还原出价值，

$$V^\pi(s) = \sum_{a \in \mathcal{A}} \pi(a \mid s)\, Q^\pi(s, a) \quad \textrm{for all } s \in \mathcal{S}.$$

因此 $V^\pi(s)$ 是数 $Q^\pi(s, \cdot)$ 的加权平均，且不会超过其中最大者：$\max_a Q^\pi(s, a) \geq V^\pi(s)$，仅当策略把全部概率放在取得最大值的动作上时取等号。本节中每一个改进步骤都从这不等式出发。

### 期望形式

这些价值由无穷和定义，但马尔可夫性质把每一个与它的邻居联系在一起。在轨迹的第一次转移之后把它切开。前一部分包含动作 $a_0$、奖励 $r(s_0, a_0)$ 和下一状态 $s_1$；其余是从 $s_1$ 开始的一条轨迹。由马尔可夫性质，其余部分的期望回报只通过 $s_1$ 依赖过去，且等于 $V^\pi(s_1)$。因此 $s_0$ 处的价值是期望的即时奖励加上下一状态的折后期望价值：

$$V^\pi(s_0) = \mathbb{E}_{a_0 \sim \pi(\cdot \mid s_0)} \Big[ r(s_0, a_0) + \gamma\ \mathbb{E}_{s_1 \sim P(\cdot \mid s_0, a_0)} \Big[ V^\pi(s_1) \Big] \Big].$$
:eqlabel:`eq_dynamic_programming`

外层期望对策略对 $a_0$ 的选择取平均；内层期望在给定该动作的条件下对环境的下一状态 $s_1$ 取平均。对于有限的状态与动作空间，期望就是求和：

$$
\begin{aligned}
V^\pi(s) &= \sum_{a \in \mathcal{A}} \pi(a \mid s) \Big[ r(s, a) + \gamma\ \sum_{s' \in \mathcal{S}} P(s' \mid s, a) V^\pi(s') \Big], \\
&\quad \textrm{for all } s \in \mathcal{S}.
\end{aligned}
$$
:eqlabel:`eq_dynamic_programming_val`

再对第一个动作取条件，就得到动作价值的相应方程：

$$
\begin{aligned}
Q^\pi(s, a) &= r(s, a) + \gamma \sum_{s' \in \mathcal{S}} P(s' \mid s, a) \sum_{a' \in \mathcal{A}} \pi(a' \mid s')\ Q^\pi(s', a'), \\
&\quad \textrm{for all } s \in \mathcal{S}, a \in \mathcal{A}.
\end{aligned}
$$
:eqlabel:`eq_dynamic_programming_q`

这些就是 *Bellman 期望方程*。对固定策略而言，:eqref:`eq_dynamic_programming_val` 是以 $|\mathcal{S}|$ 个未知数 $V^\pi(s)$ 构成的 $|\mathcal{S}|$ 个线性方程组：无穷视界消失在了递归之中。

湖面的一个单元格可以说明这是什么样的方程组。取一个在单元格 14——紧邻目标——下令 *down* 的策略。*Down* 撞上底部的墙，智能体留在单元格 14，而两次打滑分别把它带到左边的单元格 13 或右边进入目标，后者支付 1。每种结果的概率各为 $1/3$，而目标作为终止状态价值为零，所以在单元格 14 处 :eqref:`eq_dynamic_programming_val` 读作

$$V^\pi(14) = \frac{1}{3} + \frac{\gamma}{3} \big[ V^\pi(13) + V^\pi(14) \big].$$

未知数 $V^\pi(14)$ 出现在等式两边，因为一次打滑可能让智能体留在原地，而 $V^\pi(13)$ 又依次依赖它自己的邻居，其中包括单元格 14。在博弈树中，价值可以从叶子向根逐个填入。湿滑的湖面有环路，它的方程必须联立求解：作为一个线性方程组，或者从一个猜测出发反复应用右端。下文两种方式都会出现。

上面每个右端都在为同一个状态-动作对计算同一个括号：即时奖励加上下一状态的折后期望价值。这个一步前瞻被称为一次*回溯*（backup），因为它把价值从后继状态带回到该状态。对 :numref:`sec_mdp` 的 `TabularMDP` 数组而言，所有状态-动作对的回溯就是一个矩阵乘积，它把 `P[s, a, s']` 的最后一个轴与一个价值向量 `V` 收缩。我们把它作为方法 `backup` 加入该类，它返回按 $(s, a)$ 索引的括号数组：

```{.python .input #value-iter-the-expectation-form}
%%tab pytorch, jax
@d2l.add_to_class(d2l.TabularMDP)  #@save
def backup(self, V):
    """Q(s, a) = r(s, a) + gamma * sum_{s'} P(s'|s, a) V(s') for every
    state-action pair: the bracket of the Bellman equations."""
    return self.r + self.gamma * self.P @ V
```

### 最优性方程
:label:`subsec_vi_optimality`

*最优*策略使价值最大化。原则上，最好的策略可能依赖起始状态、查看回合的整个历史，或进行随机化。对折扣有限 MDP 而言这些都用不着，正如 :numref:`sec_mdp` 所述：

**命题（存在一致最优的策略）。** *在折扣 $0 \leq \gamma < 1$ 的有限 MDP 中，存在一个确定性的平稳策略 $\pi^*$，它在每个状态同时最优：$V^{\pi^*}(s) \geq V^\pi(s)$ 对所有 $s \in \mathcal{S}$ 和所有策略 $\pi$ 成立，包括随机策略和依赖历史的策略* :cite:`Puterman.1994`。

依赖历史的策略的价值由同样的期望回报定义。我们记 $V^* \equiv V^{\pi^*}$、$Q^* \equiv Q^{\pi^*}$，并问 $V^*$ 满足什么方程。两次比较给出答案。第一，$\pi^*$ 的期望方程说 $V^*(s)$ 等于动作 $a = \pi^*(s)$ 的括号 $r(s, a) + \gamma \sum_{s'} P(s' \mid s, a) V^*(s')$，所以 $V^*(s)$ 不会超过最大的括号。第二，一个在 $s$ 处先取某动作 $a$ 一次、其后遵循 $\pi^*$ 的策略，其价值等于 $a$ 的括号；由命题，没有策略胜过 $\pi^*$，所以没有括号超过 $V^*(s)$。合起来，两次比较说明 $V^*(s)$ 就是最大的括号：

$$
\begin{aligned}
V^*(s) &= \max_{a \in \mathcal{A}} \Big[ r(s, a) + \gamma\ \sum_{s' \in \mathcal{S}} P(s' \mid s, a)\ V^*(s') \Big], \\
&\quad \textrm{for all } s \in \mathcal{S}.
\end{aligned}
$$
:eqlabel:`eq_bellman_optimality`

这就是 *Bellman 最优性方程* :cite:`BellmanDPPaper,BellmanDPBook`。用文字说，最优玩法下一个状态的价值，是最好的第一步的价值加上从该步所到之处继续最优玩法所得的价值。与期望形式不同，这个方程不提及任何策略：它是关于未知表 $V^*$ 的方程，且因最大值而非线性。第一次比较还表明动作 $\pi^*(s)$ 取得最大值。给定 $V^*$，最优动作因此通过用模型做一次前瞻得到：

$$\pi^*(s) = \underset{a \in \mathcal{A}}{\mathrm{argmax}} \Big[ r(s, a) + \gamma \sum_{s' \in \mathcal{S}} P(s' \mid s, a)\ V^*(s') \Big].$$
:eqlabel:`eq_optimal_policy`

把 $V^*(s') = \max_{a'} Q^*(s', a')$ 代入括号，就得到 :eqref:`eq_bellman_optimality` 的动作价值形式：

$$Q^*(s, a) = r(s, a) + \gamma \sum_{s' \in \mathcal{S}} P(s' \mid s, a) \max_{a' \in \mathcal{A}} Q^*(s', a').$$
:eqlabel:`eq_bellman_optimality_q`

两种形式的差别在于提取动作的需要。从 $Q^*$ 出发，最优动作是 $\pi^*(s) = \mathrm{argmax}_a Q^*(s, a)$，不需要模型；而从 $V^*$ 出发，经 :eqref:`eq_optimal_policy` 的提取需要 $P$ 和 $r$。一旦模型未知，这个差别就重要起来。当模型已知时，:eqref:`eq_optimal_policy` 的一步前瞻也可以扩展到多步。下棋的程序会向前搜索许多步，用游戏规则作模型 :cite:`Silver.Hubert.Schrittwieser.ea.2018`，或用它们学到的模型 :cite:`Schrittwieser.Antonoglou.Hubert.ea.2020`。

### 回溯图

四个方程共享一个结构：根处的价值由它下方一步的价值组装而成。:numref:`fig_rl_backups` 把它们并排画出。最后一幅图显示了学习者在没有模型时必须做的事：它无法对环境的下一状态取平均，于是使用它观察到的那一次转移。

![回溯图。空心圆是状态，实心点是状态-动作对，每幅图显示根处的价值如何由它下方一步的价值组装而成。从左到右：(a) 价值函数对策略的动作和环境的下一状态取平均；(b) 动作价值函数固定第一个动作，其后取平均；(c) 最优性算子把对动作的平均换成最大值，画成弧线；(d) 采样的回溯无法取环境的平均，于是使用单次观察到的转移（蓝色），并在下一状态处保留最大值。](../img/mdl-rl-backups.svg)
:label:`fig_rl_backups`

## 价值迭代
:label:`subsec_vi_value_iteration`

我们以 $\gamma = 0.95$ 加载 :numref:`sec_mdp` 的湿滑湖面为一个 `TabularMDP`，并为每个动作配一个箭头字符用于打印：

```{.python .input #value-iter-three-algorithms}
%%tab pytorch, jax
gamma = 0.95
ARROWS = '<v>^'                    # left, down, right, up: actions 0 to 3
env = gym.make('FrozenLake-v1', is_slippery=True)
mdp = d2l.TabularMDP.from_gym(env, gamma)
```

### 算法

最优性方程只隐式地定义了 $V^*$。要计算它，把 :eqref:`eq_bellman_optimality` 的右端读作一个映射：*Bellman 最优性算子* $\mathcal{T}$ 取任意表 $V: \mathcal{S} \to \mathbb{R}$，返回由最好的括号构成的表，

$$(\mathcal{T}V)(s) = \max_{a \in \mathcal{A}} \Big[ r(s, a) + \gamma \sum_{s' \in \mathcal{S}} P(s' \mid s, a)\ V(s') \Big].$$
:eqlabel:`eq_bellman_operator`

最优性方程说 $V^* = \mathcal{T}V^*$：最优价值函数是 $\mathcal{T}$ 的一个*不动点*。寻找不动点最简单的办法是反复应用这个映射。从 $V_0 = 0$ 出发，进行扫描

$$
\begin{aligned}
V_{k+1}(s) &= \max_{a \in \mathcal{A}} \Big[ r(s, a) + \gamma\ \sum_{s' \in \mathcal{S}} P(s' \mid s, a)\ V_k(s') \Big], \\
&\quad \textrm{for all } s \in \mathcal{S},
\end{aligned}
$$
:eqlabel:`eq_value_iteration`

即 $V_{k+1} = \mathcal{T}V_k$。这就是*价值迭代* :cite:`BellmanDPBook`。每次扫描对每个状态-动作对执行一次回溯，并为每个状态保留最好的一个。在代码中扫描只有一行，因为 `backup` 一次算出所有括号。这个函数返回每一次迭代的结果，让我们可以看着价值移动：

```{.python .input #value-iter-value-iteration-1}
%%tab pytorch, jax
def value_iteration(mdp, num_iters):  #@save
    """Sweep V <- max_a backup(V); return the whole history of iterates."""
    V, history = np.zeros(mdp.num_states), []
    for _ in range(num_iters):
        V = mdp.backup(V).max(axis=1)
        history.append(V)
    return np.array(history)
```

这些迭代结果不只是通往 $V^*$ 路上的垫脚石。每一个都回答着它自己的问题。假设智能体只剩下 $k$ 步可以行动，且之后不再有任何支付。一步不剩时它一无所获，即 $V_0 = 0$。剩一步时它能做到的最好是最大的期望即时奖励 $\mathcal{T}V_0$，而由归纳法，$V_k = \mathcal{T}V_{k-1}$ 是 $k$ 步内最好的期望回报。这就是*有限视界*动态规划。一个在 $H$ 步后结束的问题从它的末尾倒着求解：若 $V_t$ 表示从第 $t$ 步起的最好回报，则 $V_H = 0$（若支付终止奖励则取之），且 $V_t = \mathcal{T}V_{t+1}$。与平稳情形相比有一点不同。价值不仅依赖状态也依赖时间，最好的动作也是如此：长远最优的安全绕路，在剩余步数不多时可能不值得。:numref:`sec_optimal_control` 就是以这种倒序形式求解它的控制问题的。

### 平静的冰面

最小的情形是没有打滑的湖面，每条指令都照它说的做。目标的奖励在进入目标的那一步支付，所以距目标一个移动的单元格价值为 1。距两个移动的单元格价值为 $\gamma$，因为它最好的移动在一步之后到达价值为 1 的单元格。一般地，绕过洞的最短路线需要 $j$ 个移动的单元格价值为 $V^*(s) = \gamma^{j-1}$。从 $V_0 = 0$ 出发的价值迭代一圈一圈地找出这些值。第 $k$ 次扫描后，距目标 $k$ 个移动以内的单元格有了非零值且已是终值，其余的仍为零。:numref:`fig_rl_value_wavefront` 展示了前六次扫描。

![平静 FrozenLake 上的价值迭代，其价值有闭式。第 $k$ 次扫描到达距目标 $k$ 个移动以内的单元格，橙色轮廓标出新近到达的那些，距目标 $j$ 个移动的单元格价值为 $\gamma^{j-1}$。起点单元格距目标六个移动，所以它的估计在前五次扫描保持为零，从第六次起等于 $\gamma^5 = 0.774$。](../img/mdl-rl-value-wavefront.svg)
:label:`fig_rl_value_wavefront`

下面的单元格在平静湖面上运行十次扫描，统计每次扫描后价值非零的单元格数，并按 :eqref:`eq_optimal_policy` 提取贪心策略 `shortest`：

```{.python .input #value-iter-what-the-optimal-policy-looks-like-on-ice-4}
%%tab pytorch, jax
calm = d2l.TabularMDP.from_gym(
    gym.make('FrozenLake-v1', is_slippery=False), gamma)
history_calm = value_iteration(calm, num_iters=10)
V_calm = history_calm[-1]
shortest = calm.backup(V_calm).argmax(axis=1)  # ties go to the lower action
print(f'cells with nonzero value after each sweep: '
      f'{(history_calm > 0).sum(axis=1)}')
print(f'V*(s0) on calm ice: {V_calm[0]:.4f};  gamma^5 = {gamma ** 5:.4f}')
```

计数按 1、3、5、7、10、11 增长，然后停在 11，即除目标外冻结单元格的数目。六次扫描后每个价值都到达终值，起点单元格取值 $\gamma^5 = 0.774$。在平静的冰面上，价值迭代是一个最短路径算法：价值每次扫描从目标往回传播一个移动。它的贪心策略 `shortest` 从每个单元格沿一条最短路线移动。在单元格 0 和 9 处有两个移动同样短，`argmax` 取其中第一个，*down*。

打滑改变了一件事。一次打滑可能把智能体带回它来过的单元格，或让它留在原地，如上面的单元格 14，于是价值相互反馈。任何有限次扫描都无法到达终值，我们必须问：迭代究竟是否收敛、有多快、何时停止。

### 借助压缩证明收敛
:label:`subsec_vi_contraction`

这三个答案都立足于 $\mathcal{T}$ 的一个性质：它把任意两个表拉近。我们用上确界范数 $\|V\|_\infty = \max_{s} |V(s)|$ 度量表之间的距离，即任一状态处的最大分歧。

**命题（Bellman 算子是 $\gamma$-压缩）。** *对任意两个表 $V, V': \mathcal{S} \to \mathbb{R}$，*

$$\|\mathcal{T}V - \mathcal{T}V'\|_\infty \leq \gamma\, \|V - V'\|_\infty.$$

**证明。** 固定 $s$，记 $(\mathcal{T}V)(s)$ 与 $(\mathcal{T}V')(s)$ 中括号内的项为 $f(a)$ 与 $g(a)$。对每个 $a$，$|f(a) - g(a)| = \gamma\, |\sum_{s'} P(s' \mid s, a)(V(s') - V'(s'))| \leq \gamma \|V - V'\|_\infty$，因为概率非负且和为一。两个最大值之差不超过其输入的最大差，$|\max_a f(a) - \max_a g(a)| \leq \max_a |f(a) - g(a)|$，所以对每个 $s$ 都有 $|(\mathcal{T}V)(s) - (\mathcal{T}V')(s)| \leq \gamma \|V - V'\|_\infty$。$\blacksquare$

因此无论两张表是什么，一次扫描都把任意两表之间的最大分歧至少缩小因子 $\gamma$。把它应用于 $V_k$ 和被 $\mathcal{T}$ 保持不动的 $V^*$，说明每次扫描至少把价值迭代的误差缩小 $\gamma$ 倍。:numref:`fig_rl_contraction` 在一个两状态 MDP 上展示了这一点，其中一张表是平面上的一个点。

![价值迭代收敛，因为 Bellman 算子 $\mathcal T$ 是上确界范数下的压缩。该 MDP 有两个状态；在每个状态中智能体可以留下或切换，留在 $s_1$ 支付 1，其余选择支付 0，且 $\gamma = 0.8$，故 $V^* = (5, 4)$。方块是以 $V^*$ 为中心、半径 $\gamma^k r_0$ 的上确界范数球，其中对起点 $V_0 = (-2, 3)$ 有 $r_0 = \|V_0 - V^*\|_\infty = 7$，第 $k$ 次扫描落在第 $k$ 个方块之内。](../img/mdl-rl-contraction.svg)
:label:`fig_rl_contraction`

由此得到四个推论。第一个是不动点唯一。若 $V$ 与 $V'$ 都是不动点，则 $\|V - V'\|_\infty = \|\mathcal{T}V - \mathcal{T}V'\|_\infty \leq \gamma \|V - V'\|_\infty$，当 $\gamma < 1$ 时这迫使 $V = V'$。所以 $V^*$ 是最优性方程唯一的解。

第二个是价值迭代从任意起点以几何速率收敛。记 $k$ 次扫描后的误差为 $e_k = \|V_k - V^*\|_\infty$。那么

$$e_k = \|\mathcal{T}V_{k-1} - \mathcal{T}V^*\|_\infty \leq \gamma\, e_{k-1} \leq \cdots \leq \gamma^k e_0,$$

所以误差在至多 $\log(e_0/10^{-6})/\log(1/\gamma)$ 次扫描后降到 $10^{-6}$ 以下。当 $\gamma$ 接近 1 时分母约为 $1-\gamma$，扫描次数与 :numref:`sec_mdp` 的有效视界 $1/(1-\gamma)$ 成比例增长。

第三个是迭代结果自证其精度。误差 $e_k$ 无法观测，因为 $V^*$ 正是我们要计算的，但相邻迭代之间的变化可以观测，且它给出误差的界（练习 :exref:`ex_value-iter-certificate` 推导该界）：

$$\|V_k - V^*\|_\infty \leq \frac{\gamma}{1 - \gamma}\, \|V_k - V_{k-1}\|_\infty.$$
:eqlabel:`eq_vi_certificate`

右端只依赖最后两次迭代，所以一旦它降到目标以下，价值迭代就可以停止。

第四个关于策略。把 $\mathcal{T}$ 中的最大值换成固定策略 $\pi$ 下的平均，得到算子 $\mathcal{T}^\pi$，它把表 $V$ 映到 :eqref:`eq_dynamic_programming_val` 的右端（$V$ 替换 $V^\pi$）。上面的证明把最大值换成平均后表明 $\mathcal{T}^\pi$ 也是 $\gamma$-压缩，所以 $V^\pi$ 是它唯一的不动点 :cite:`Puterman.1994,Bertsekas.2025`。现在取 $\pi$ 为关于 $V^*$ 贪心的策略，如 :eqref:`eq_optimal_policy`。则 $\mathcal{T}^\pi V^* = \mathcal{T}V^* = V^*$，所以 $V^*$ 是 $\mathcal{T}^\pi$ 的不动点，即 $V^\pi$。因此 $V^*$ 的每个贪心策略都是最优的，无论最大化动作之间的并列如何打破，用 `argmax` 提取策略都是安全的。

这四个推论都需要 $\gamma < 1$。在 $\gamma = 1$ 时，证明只表明 $\mathcal{T}$ 不增大距离，唯一性和收敛都可能失效（练习 :exref:`ex_value-iter-undiscounted-lake`）。:numref:`sec_mdp` 中永远*up*、永不结束其回合的策略说明了原因：在每步奖励 $0.05$ 下，它的无折扣价值会每次扫描增长 $0.05$，永不收敛。每个策略都以概率一结束其回合的问题，称为随机最短路径问题，只要终止状态的价值固定为零，就在 $\gamma = 1$ 时仍保有唯一解 :cite:`Bertsekas.2025`。

### 湿滑的冰面

我们现在在湿滑的湖面上运行价值迭代。1,000 次扫描后，保证界 $\gamma^{1000} e_0$ 低于 $10^{-22}$，于是取最后一次迭代为 $V^*$，并按 :eqref:`eq_optimal_policy` 提取它的贪心策略 $\pi^*$。该单元格用计算出的值检验单元格 14 的方程，打印单元格 9 之问的动作价值 $Q^*(9, \cdot)$，并画出两个湖面的价值与贪心指令：

```{.python .input #value-iter-value-iteration-2}
%%tab pytorch, jax
history = value_iteration(mdp, num_iters=1000)
V_star = history[-1]
Q_star = mdp.backup(V_star)
pi_star = Q_star.argmax(axis=1)
print(f'V*(s0) = {V_star[0]:.4f}, V*(13) = {V_star[13]:.4f}')
print(f'state 14: V* = {V_star[14]:.4f};  1/3 + gamma (V*(13) + V*(14)) / 3 = '
      f'{1 / 3 + gamma * (V_star[13] + V_star[14]) / 3:.4f}')
print(f'cell 9: Q*(9, a) for a = {", ".join(ARROWS)}: {Q_star[9].round(3)}')
d2l.show_grid(env.unwrapped.desc, [V_calm, V_star], [shortest, pi_star],
              titles=['calm ice', 'slippery ice'])
```

单元格 14 的方程在 $V^*(13) = 0.509$ 下成立：$\tfrac13 + 0.95\,(0.509 + 0.724)/3 = 0.724$，两边是同一个数。单元格 9 的问题有了答案。下令 *down* 价值 $0.375$，而冒洞风险的指令中较好的那个 *right* 为 $0.289$：*down* 的安全性值得那两次横向的打滑。与平静冰面相比，打滑降低了所有价值。起点单元格从 $0.774$ 跌到 $0.180$，连紧邻目标的单元格 14 也只值 $0.724$ 而非 $1$。指令也变了。有四个单元格的湿滑最优方向背离目标，另有几个指向墙壁；:numref:`subsec_vi_slippery_ice` 会逐一解释。

扫描收敛得有多快？下面的单元格把前 170 次扫描的误差 $e_k$ 对照保证界 $\gamma^k e_0$ 画出，以容差 $10^{-6}$ 为虚线，并断言保证界从未被违反：

```{.python .input #value-iter-value-iteration-3}
%%tab pytorch, jax
err = np.concatenate([[np.abs(V_star).max()],
                      np.abs(history - V_star).max(axis=1)])
k = np.arange(171)
assert (err[k] <= err[0] * gamma ** k + 1e-12).all()
d2l.plot_curves({'value iteration': err[k],
                 r'guarantee $\gamma^k e_0$': err[0] * gamma ** k},
                xlabel='sweep k', ylabel='sup-norm distance to V*',
                yscale='log', reference=1e-6)
```

在对数尺度上，几何衰减是一条直线。保证界每次扫描下降因子 $\gamma = 0.95$；从 $e_0 = V^*(14) = 0.724$ 出发，它在第 264 次扫描达到 $10^{-6}$。实测误差下降得更快，每次约 $0.92$ 倍，在第 158 次扫描越过虚线。保证界对每个取此折扣的 MDP 都成立，因此单元格的数目和它们距目标的远近都不影响它（练习 :exref:`ex_value-iter-contraction-rate` 解释更快的速率）。

### 停止规则

实现无法盯着真实误差，因为它并不知道 $V^*$。它必须凭借看得见的东西停止。该单元格把两条可观测规则与真值比较：当逐次扫描的变化 $\|V_k - V_{k-1}\|_\infty$ 降到 $10^{-6}$ 以下时停止，或当证书 :eqref:`eq_vi_certificate` 降到时停止：

```{.python .input #value-iter-value-iteration-4}
%%tab pytorch, jax
gap = np.abs(np.diff(history, axis=0)).max(axis=1)
true_err = np.abs(history[1:] - V_star).max(axis=1)
certified = gamma / (1 - gamma) * gap
assert (true_err <= certified + 1e-12).all()
for name, e in [('sweep-to-sweep change', gap),
                ('certified error bound', certified),
                ('distance to V*', true_err)]:
    print(f'{name} first below 1e-6 at sweep {np.argmax(e <= 1e-6) + 2}')
print(f'distance to V* when the change first falls below 1e-6: '
      f'{true_err[np.argmax(gap <= 1e-6)]:.1e}')
k_cert = np.argmax(certified <= 1e-6) + 2
```

关于变化的规则在第 128 次扫描停止。那里真实误差仍是 $1.1 \times 10^{-5}$，是容差的十一倍多，而这条规则看得见的任何东西都揭示不了这一点。证书在第 164 次扫描停止，比真实误差在第 158 次扫描首次降到 $10^{-6}$ 以下晚六次。它是保守的，但只是略微保守。

## 策略评估与策略迭代

价值迭代在每次扫描中隐式地改进策略。第二类方法把两项工作分开：先衡量一个给定策略有多好，再改进它。衡量本身也有用，因为它给任何策略打分，包括我们未曾优化的那些。

### 策略评估

把扫描中的最大值换成策略自己的平均，即用 $\mathcal{T}^\pi$ 替代 $\mathcal{T}$：

$$
\begin{aligned}
V^\pi_{k+1}(s) &= \sum_{a \in \mathcal{A}} \pi(a \mid s) \Big[ r(s, a) + \gamma\ \sum_{s' \in \mathcal{S}} P(s' \mid s, a)\ V^\pi_k(s') \Big], \\
&\quad \textrm{for all } s \in \mathcal{S}.
\end{aligned}
$$
:eqlabel:`eq_policy_eval`

这就是*策略评估*。它从任意起点收敛到 $V^\pi$，因为 $\mathcal{T}^\pi$ 是 $\gamma$-压缩。代码就是价值迭代的扫描，把最大值换成 `pi[s, a]` 下的平均；我们把它用于均匀随机策略：

```{.python .input #value-iter-policy-evaluation}
%%tab pytorch, jax
def policy_evaluation(mdp, pi, num_iters):  #@save
    """Same sweep with the max replaced by an average under pi(a|s)."""
    V, history = np.zeros(mdp.num_states), []
    for _ in range(num_iters):
        V = (pi * mdp.backup(V)).sum(axis=1)
        history.append(V)
    return np.array(history)

uniform = np.ones((mdp.num_states, mdp.num_actions)) / mdp.num_actions
print(f'V(s0) for the uniformly random policy: '
      f'{policy_evaluation(mdp, uniform, 400)[-1][0]:.4f}')
```

均匀随机策略的起始价值是 $0.0078$，约为最优值 $0.180$ 的百分之四：一个随机挑指令的行走者很难到达目标，即使到达也很晚。

没有最大值时方程是线性的，一张表可以有直接解。记 $P_\pi(s' \mid s) = \sum_a \pi(a \mid s) P(s' \mid s, a)$ 为 $\pi$ 下的核，即动作从 $\pi$ 抽取时一步内从 $s$ 移到 $s'$ 的概率；并记 $r_\pi(s) = \sum_a \pi(a \mid s) r(s, a)$ 为它的期望奖励。那么 :eqref:`eq_dynamic_programming_val` 读作 $V^\pi = r_\pi + \gamma P_\pi V^\pi$，其解为

$$V^\pi = (I - \gamma P_\pi)^{-1} r_\pi.$$
:eqlabel:`eq_policy_value_solve`

矩阵 $I - \gamma P_\pi$ 在 $\gamma < 1$ 时可逆，因为 $\gamma P_\pi$ 在上确界范数下收缩每个向量；练习 :exref:`ex_value-iter-linear-system` 把它的逆读作折扣访问计数。对一张表，一次线性求解就精确给出 $V^\pi$。扫描做的是同样的工作，一次压缩做一点，而它们是可以推广到太大而无法直接求解的问题的形式。我们把求解加入 `TabularMDP`：

```{.python .input #value-iter-policy-evaluation-1}
%%tab pytorch, jax
@d2l.add_to_class(d2l.TabularMDP)  #@save
def policy_value(self, pi):
    """V^pi = (I - gamma P_pi)^{-1} r_pi exactly, for pi[s, a] the
    probability of action a at state s (one-hot rows: deterministic).
    Needs gamma < 1 here: from_gym's terminal states loop on themselves."""
    P_pi = np.einsum('sa,sat->st', pi, self.P)
    r_pi = (pi * self.r).sum(axis=1)
    return np.linalg.solve(np.eye(self.num_states) - self.gamma * P_pi,
                           r_pi)

print(f'V(s0) for the uniformly random policy, solved exactly: '
      f'{mdp.policy_value(uniform)[0]:.4f}')
```

两种方法都给出 $0.0078$。`einsum` 用策略的概率对核的行按动作取平均，构成 $P_\pi$。在这些数组上求解需要 $\gamma < 1$：`from_gym` 把每个终止状态存成一个其动作指向自身的状态，所以在 $\gamma = 1$ 时矩阵 $I - P_\pi$ 在那里有一行全零，是奇异的。因此 $\gamma = 1$ 处的量——如到达目标的概率——要用扫描来计算。

### 策略迭代与广义策略迭代
:label:`subsec_vi_policy_iteration`

评估与贪心步骤合起来提示了另一个算法，出自 :citet:`Howard.1960`：精确评估当前策略，对它的价值贪心行动，然后重复。贪心步骤立足于本节开头的 $\max_a Q^\pi(s, a) \geq V^\pi(s)$ 不等式，同时在每个状态上应用。

**命题（策略改进）。** *设 $\pi$ 是任意策略，$\pi'$ 关于 $V^\pi$ 贪心，即 $\pi'(s) = \mathrm{argmax}_a \big[ r(s, a) + \gamma \sum_{s'} P(s' \mid s, a) V^\pi(s') \big]$。则 $V^{\pi'}(s) \geq V^\pi(s)$ 在每个状态成立；若处处取等号，则两个策略都是最优的。*

**证明。** 贪心性说，$\pi'$ 的一步接上 $\pi$ 的价值，不劣于 $\pi$ 的一步：$\mathcal{T}^{\pi'} V^\pi = \mathcal{T} V^\pi \geq \mathcal{T}^\pi V^\pi = V^\pi$。算子 $\mathcal{T}^{\pi'}$ 是单调的，因为它的系数是概率：在每个状态 $V \leq U$ 蕴含 $\mathcal{T}^{\pi'} V \leq \mathcal{T}^{\pi'} U$。反复应用得 $V^\pi \leq \mathcal{T}^{\pi'} V^\pi \leq (\mathcal{T}^{\pi'})^2 V^\pi \leq \cdots$，而该序列收敛到 $\mathcal{T}^{\pi'}$ 唯一的不动点，即 $V^{\pi'}$。若 $V^{\pi'} = V^\pi$，则第一行读作 $\mathcal{T}V^\pi = V^\pi$，所以 $V^\pi$ 解最优性方程；其唯一解是 $V^*$，所以 $\pi$ 是最优的。$\blacksquare$

因此*策略迭代*的每一轮要么提高某个状态的价值，要么让每个价值都不变；在后一种情形，策略已是最优。价值从不下降，所以没有策略会在到达最优之前重现，而有限 MDP 只有有限个确定性策略：策略迭代在有限轮后结束 :cite:`Puterman.1994`。结束的判据是命题中的等号条件：贪心步骤在任何状态都无所得。若改为检验贪心策略是否停止变化，在有并列时可能失效，湿滑湖面就有并列：在单元格 6，*left* 和 *right* 的动作价值相同，舍入可能让 `argmax` 从一轮到下一轮在两者之间来回跳。下面的循环从均匀策略出发，用 `policy_value` 评估每个策略，并在没有动作胜过当前价值超过舍入误差时停止：

```{.python .input #value-iter-policy-iteration-and-generalized-policy-iteration-1}
%%tab pytorch, jax
pi, num_outer = uniform, 0
while True:
    V = mdp.policy_value(pi)                           # evaluate pi exactly
    Q = mdp.backup(V)
    num_outer += 1
    if (Q.max(axis=1) <= V + 1e-12).all():             # greedy gains nothing:
        break                                          # pi is optimal
    pi = np.eye(mdp.num_actions)[Q.argmax(axis=1)]     # improve
assert np.abs(V - V_star).max() < 1e-12
```

断言检验策略迭代与价值迭代在 $V^*$ 上到小数点后十二位一致。下一个单元格统计两者各自做的工作。一次回溯是对一个状态-动作对计算一次括号，所以价值迭代一次扫描花费 $|\mathcal{S}||\mathcal{A}| = 64$ 次回溯：

```{.python .input #value-iter-policy-iteration-and-generalized-policy-iteration-2}
%%tab pytorch, jax
ok = [(mdp.backup(V_k).argmax(axis=1) == pi_star).all() for V_k in history]
assert all(ok[np.argmax(ok):])     # once optimal, the greedy policy stays so
first = mdp.backup(mdp.policy_value(uniform)).argmax(axis=1)
per_sweep = mdp.num_states * mdp.num_actions          # backups in one sweep
print(f'policy iteration: {num_outer} exact solves; the first greedy step '
      f'gives pi*: {(first == pi_star).all()}')
print(f'value iteration: certified at sweep {k_cert} '
      f'({k_cert * per_sweep:,} backups)')
print(f'its greedy policy already equals pi* from sweep {np.argmax(ok) + 1} '
      f'on ({(np.argmax(ok) + 1) * per_sweep:,} backups)')
```

策略迭代只需要两次精确求解。均匀策略的价值的贪心策略已是 $\pi^*$，第二轮只是确认贪心步骤无所得。价值迭代需要 10,496 次回溯来证明其价值，但它的贪心策略在 14 次扫描（即 896 次回溯）后已是 $\pi^*$。策略只取决于哪个动作价值最大，因此它可以远远先于价值而定下来。策略迭代每轮解一个 16 个未知数的线性方程组，在这里很便宜；状态很多时，求解的三次方开销正是扫描更可取的原因（练习 :exref:`ex_value-iter-backup-budgets` 比较两种开销）。

评估与改进不必以完整的阶段交替进行。*广义策略迭代*是任何交替进行“把价值推向 $V^\pi$ 的步骤”与“把策略推向贪心策略的步骤”的方案的统称 :cite:`Sutton.Barto.2018`。策略迭代在每次改进前完成一次完整评估；价值迭代在单次评估扫描后就改进。从经验中学习的方法走的是同样两类更小更嘈杂的步骤，由采样到的转移而非模型计算。:numref:`fig_rl_gpi` 画出了四种这样的方案。

![广义策略迭代。直线 $V = V^\pi$ 上是其策略的价值估计精确的价值估计，直线 $\pi = \mathrm{greedy}(V)$ 上是对其估计贪心的策略，两者只在 $(V^*, \pi^*)$ 处同时成立。从同一起点出发，策略迭代在每次改进前一路评估到第一条直线，价值迭代朝它走一次扫描，采样的回溯走短而嘈杂的步，而同时更新策略及其价值估计的方法一次把两个坐标都稍微移动一点。坐标轴代表价值函数与策略的空间；图为示意。](../img/mdl-rl-gpi.svg)
:label:`fig_rl_gpi`

## 湿滑冰面上的最优策略
:label:`subsec_vi_slippery_ice`

价值说明 $\pi^*$ 是最好的策略。它比显然的替代方案——平静冰面的最短路径——好多少？为什么它在四个单元格中背离目标？我们从模型精确回答这两个问题，并通过模拟检验答案。

### 蒙特卡洛评估

一种不使用模型的检验让策略在模拟器中运行并对回报取平均。为此我们把策略表示为从观察量到动作的函数 `policy(obs, rng)`，当策略随机时从随机数生成器 `rng` 抽取。函数 `evaluate` 返回若干回合上的平均折扣回报：

```{.python .input #value-iter-what-the-optimal-policy-looks-like-on-ice-1}
%%tab pytorch, jax
def evaluate(env, policy, num_episodes, gamma=1.0, rng=None):  #@save
    """Mean discounted return of an acting policy over Monte Carlo episodes.

    A policy is any function `policy(obs, rng) -> action`; a deterministic
    policy ignores `rng`, a stochastic one draws from it."""
    total = 0.0
    for _ in range(num_episodes):
        obs, done, discount = env.reset()[0], False, 1.0
        while not done:
            obs, reward, terminated, truncated, _ = env.step(policy(obs, rng))
            done = terminated or truncated
            total, discount = total + discount * reward, discount * gamma
    return total / num_episodes
```

变量 `discount` 保存当前一步的 $\gamma^t$，回合在 `terminated` 或 `truncated` 时结束。取默认的 $\gamma = 1$ 且湖面唯一的奖励是进入目标时，平均回报就是在模拟器的 100 步限制内到达目标的回合比例。

### 成功率

同一概率可以从模型算出。在 $\gamma = 1$ 时，从 $V_0 = 0$ 出发的 $k$ 次策略评估扫描把前 $k$ 步的期望奖励加在一起。唯一的奖励是进入目标的那一次，所以 $s_0$ 处的第 $k$ 次迭代就是 $k$ 步内到达目标的概率，而 $k = 100$ 与模拟器的限制一致。我们以 $\gamma = 1$ 建立模型 `lake1`，为 $\pi^*$、`shortest` 和均匀策略计算该概率，每个旁边附一个 2,000 回合的蒙特卡洛估计：

```{.python .input #value-iter-what-the-optimal-policy-looks-like-on-ice-2}
%%tab pytorch, jax
lake1 = d2l.TabularMDP.from_gym(env, 1.0)    # gamma = 1: V(s0) = P(goal)
rng = np.random.default_rng(0)
env.reset(seed=0)
for name, p in [('slip-aware optimum', np.eye(4)[pi_star]),
                ('shortest-path policy', np.eye(4)[shortest]),
                ('uniformly random policy', uniform)]:
    exact = policy_evaluation(lake1, p, 100)[-1][0]   # within 100 steps
    mc = evaluate(env, lambda s, rng: int(rng.choice(4, p=p[s])), 2000,
                  rng=rng)
    print(f'{name:>23}: goal within 100 steps {exact:.3f} exactly, '
          f'{mc:.3f} in 2000 episodes')
```

最优策略在 100 步内以概率 $0.730$ 到达目标，最短路径策略以概率 $0.045$，约为前者的十六分之一；随机行走者为 $0.014$。每个蒙特卡洛估计与其精确值之差不超过采样噪声所能解释的：2,000 回合的标准误在 $0.73$ 处约为一个百分点，在 $0.014$ 处约为四分之一。时间限制让 $\pi^*$ 吃了点亏，因为它谨慎的指令使回合变长，一些本会在 100 步之后到达目标的回合被截断了。

### 背离目标的指令

为什么最短路径失败得这么惨？我们逐一查看智能体行动的十一个冻结单元格，问两件事：$\pi^*$ 的指令指向哪里，以及每个策略的指令在下一步把智能体推进洞的可能性有多大。方向从平静冰面的价值读出：若某指令在平静冰面上的后继有更大的价值 `V_calm`，则它朝向目标；若后继是单元格本身，则它指向墙壁；否则背离目标；进洞或进目标的移动算作背离，因为两者在平静冰面上价值都是零。数组 `risk[s, a]` 保存一步进洞概率 $\sum_{s' \textrm{ a hole}} P(s' \mid s, a)$：

```{.python .input #value-iter-what-the-optimal-policy-looks-like-on-ice-3}
%%tab pytorch, jax
desc = env.unwrapped.desc.flatten()
hole, end = desc == b'H', np.isin(desc, [b'H', b'G'])
risk = mdp.P[:, :, hole].sum(axis=-1)       # risk[s, a] = P(hole next | s, a)
move = calm.P[np.arange(16), pi_star] @ V_calm - V_calm   # on calm ice
for s in np.flatnonzero(~end):
    kind = ('toward the goal' if move[s] > 1e-9 else
            'into a wall' if move[s] > -1e-9 else 'away from the goal')
    print(f's={s:>2}: pi* {ARROWS[pi_star[s]]} {kind:<18}  hole risk: pi* '
          f'{risk[s, pi_star[s]]:.2f}, shortest {risk[s, shortest[s]]:.2f}, '
          f'least {risk[s].min():.2f}')
```

最优策略只在两个单元格——9 和 13——朝向目标移动。在五个单元格——0、1、3、4 和 14——它下令撞墙。这样的指令把想要的移动变成原地不动，剩下两次打滑成为实际发生的移动。例如在单元格 4，*left* 让智能体沿墙向上或向下滑，永远不会恰好滑进单元格 5 的洞。在单元格 14，*down* 和 *right* 都以三分之一的概率到达目标、三分之一的概率留在单元格 14。第三个结果是 *down* 到单元格 13、*right* 到单元格 10，而单元格 10 价值更低（0.40 对上图网格中的 0.51）。

在四个单元格——2、6、8 和 10——最优策略背离目标。在单元格 8 和 10，朝向目标的指令可能进洞：分别是单元格 8 之下的 12 和单元格 10 旁边的 11；而 8 处的 *up* 与 10 处的 *left* 不会，且 10 处的 *left* 仍以三分之一的概率把智能体滑到单元格 14。在单元格 6，每条指令都有进洞风险，因为两侧都有洞。*Left* 和 *right* 风险为三分之一，*up* 和 *down* 为三分之二，$\pi^*$ 取两条风险最小的指令之一，两者并列；`argmax` 选 *left*，而 *right* 会朝向目标。它下令走进洞 5 的移动，这以三分之一的概率发生，因为它的两次打滑都落在安全单元格上，而 *up* 和 *down* 的打滑都落进洞里。在单元格 2，没有指令有进洞风险，*left* 胜出是因为它不会把智能体滑进角落的单元格 3——顶排价值最低的单元格，从那里每条路线都要再次经过单元格 2。

跨全部十一个单元格，最优指令的风险都是可得的最小值，且除单元格 6 外处处为零。最短路径策略在单元格 1、3、4、8 和 10 冒三分之一的险，在单元格 6 冒三分之二的险。这些一步风险还说不清回合在哪里终结，因为那也取决于每个单元格被访问的频率。对确定性策略 $\pi$，记 $P_\pi$ 为 $\pi$ 下的核并把终止状态的行清零，使过程在那里停止。这里研究的两个策略都以概率一结束每个回合，所以 $I - P_\pi$ 可逆，且从 $s_0 = 0$ 出发对各状态的期望访问次数构成 $(I - P_\pi)^{-1}$ 中属于 $s_0$ 的那一行，函数 `falls` 通过解转置的系统得到它。每个单元格的访问次数乘以该指令的进洞风险，即回合从该单元格以进洞告终的概率：

```{.python .input #value-iter-the-optimal-policy-on-slippery-ice-1}
%%tab pytorch, jax
def falls(mdp, pi, risk, end):
    """P(the episode falls into a hole from s), for each s, without a time
    limit: expected visits to s before the end, times the hole risk at s."""
    S, I = np.arange(mdp.num_states), np.eye(mdp.num_states)
    P_pi = mdp.P[S, pi] * ~end[:, None]                # stop at the end
    visits = np.linalg.solve(I - P_pi.T, I[0])         # starting from s0 = 0
    return visits * risk[S, pi] * ~end

for name, p in [('pi*', pi_star), ('shortest', shortest)]:
    f = falls(mdp, p, risk, end)
    print(f'{name:>8}: P(falls into a hole) {f.sum():.2f}, from ' +
          ', '.join(f'{s}: {f[s]:.2f}' for s in np.argsort(-f) if f[s] > 0))
```

没有时间限制时，最优策略以 $0.22$ 的概率进洞，全部发生在单元格 6，并在其余 $78\%$ 的回合中到达目标；100 步限制把上述概率降到上面的 $0.730$。最短路径策略在其 $96\%$ 的回合中进洞。约三分之一的进洞从单元格 4 开始——它在它的路线上；另有三分之一从单元格 1 开始，它根本不在路线上。第一条指令——单元格 0 的 *down*——以三分之一的概率把智能体滑到单元格 1，在那里 `shortest` 下令 *right*，又以三分之一的概率滑进单元格 5 的洞。其余的进洞从单元格 8、6、3 和 10 开始。最短路径在自己的路线上失败得较少，失败更多发生在打滑把它带去的单元格；而最优策略在每个有指令能避开洞的单元格都避开了洞。

## 奖励塑形与最优策略
:label:`subsec_vi_shaping`

:numref:`sec_mdp` 提议在稀疏湖面上帮助学习者：对每个按曼哈顿距离 $\ell(s)$ 更接近目标的移动给予 $0.3$ 的加成，并用平静冰面的算术表明这一加成是在为兜圈子买单。有了价值迭代和精确的策略评估，我们现在可以计算这个加成对湿滑冰面上最优策略的影响，并证明那里提出的势函数形式使最优策略不变。

### 一个接近加成

对下一状态取平均后，这个加成增加 $0.3$ 倍“向期望奖励更靠近一步”的移动概率：

$$\tilde r(s, a) = r(s, a) + 0.3 \sum_{s'} P(s' \mid s, a)\, \mathbf{1}\big(\ell(s') < \ell(s)\big).$$

该单元格为加成 $0.3$、$0.1$ 和 $0$ 构造这一奖励，用价值迭代找出每个塑形后 MDP 的最优策略，并用 `policy_value` 在原始奖励下评估该策略。加成为 $0$ 的那一行就是原问题：

```{.python .input #mdp-model-based-versus-model-free}
%%tab pytorch, jax
row, col = np.divmod(np.arange(16), 4)
dist = abs(row - 3) + abs(col - 3)     # l(s): grid steps to the goal at (3, 3)
closer = dist < dist[:, None, None]    # closer[s, :, s'] = 1 iff l(s') < l(s)

for bonus in [0.3, 0.1, 0.0]:
    shaped = d2l.TabularMDP(mdp.P, mdp.r + bonus * (mdp.P * closer).sum(-1),
                            gamma)
    V_shaped = value_iteration(shaped, num_iters=500)[-1]
    pi_shaped = shaped.backup(V_shaped).argmax(axis=1)
    V_true = mdp.policy_value(np.eye(mdp.num_actions)[pi_shaped])
    print(f'bonus {bonus}: at s=14 goes {ARROWS[pi_shaped[14]]}, shaped V(0) '
          f'{V_shaped[0]:.2f}, V(13) {V_shaped[13]:.2f}, V(14) '
          f'{V_shaped[14]:.2f}; true V(0) {V_true[0]:.3f}')
```

加成为 $0.3$ 时，塑形后的最优策略在单元格 14 下令 *left*，它到达单元格 13、10 或 14，永远到不了目标。在塑形奖励下它的起始价值是 $2.15$，远高于原最优的 $0.180$；在原始奖励下它的价值为零，因为它从未到达目标。塑形后的价值说明了原因。在塑形奖励下单元格 13 比单元格 14 更值钱，$1.71$ 对 $1.52$，因为从 13 向 14 的一步能收获加成，而从 14 智能体总能回到 13 再收一次。这就是 :numref:`sec_mdp` 的那个环加上了价值：在单元格 13 和 14 之间穿梭，每圈都能赚得加成，其价值超过进入目标一次性获得的奖励与加成。加成为 $0.1$ 时，环的价值低于目标，塑形后的最优策略重新到达目标，但其真实价值是 $0.115$ 而非 $0.180$，所以是一个不同且更差的策略。一个看似合理的加成完全改变了最优策略，而更小的加成仍然改变它。

### 基于势函数的塑形

:numref:`sec_mdp` 提议的替代加成是势函数之差，

$$\tilde r(s, a, s') = r(s, a) + \gamma \Phi(s') - \Phi(s),$$

其中 $\Phi$ 是状态上一个有界的函数。绕环一周时它的各项在折扣之外互相抵消，而下面的命题表明它把每个策略的价值改变相同的量。

**命题（基于势函数的塑形）。** *设 $0 \leq \gamma < 1$，设终止状态为吸收的（如 `TabularMDP` 中那样），并设 $\tilde V^\pi$ 与 $\tilde Q^\pi$ 为塑形奖励下的价值。则对每个策略 $\pi$、状态 $s$ 与动作 $a$，*

$$\tilde V^\pi(s) = V^\pi(s) - \Phi(s), \qquad \tilde Q^\pi(s, a) = Q^\pi(s, a) - \Phi(s).$$

*特别地，$\tilde V^* = V^* - \Phi$ 且 $\tilde Q^*(s, a) = Q^*(s, a) - \Phi(s)$，塑形后的 MDP 与原 MDP 有相同的最优策略* :cite:`Ng.Harada.Russell.1999`。

**证明。** 沿任何轨迹，前 $T$ 步的塑形项是裂项求和：

$$\sum_{t=0}^{T-1} \gamma^t \big( \gamma \Phi(s_{t+1}) - \Phi(s_t) \big) = \gamma^T \Phi(s_T) - \Phi(s_0).$$

当 $T \to \infty$ 时第一项消失，因为 $\Phi$ 有界且 $\gamma < 1$。因此每条轨迹的塑形回报是原回报减去 $\Phi(s_0)$。在 $\pi$ 下从 $s$ 取期望得第一式，从 $(s, a)$ 取期望得第二式。在每个状态，位移 $\Phi(s)$ 对每个策略、每个动作都相同，所以策略的排序与 $Q^*(s, \cdot)$ 的最大化动作都不变。$\blacksquare$

因此势函数改变每个价值，但每个策略感受到的改变都一样，而策略之间的比较——优化所用的全部——保持不变。练习 :exref:`ex_mdp-reward-design-its-failure`c 在湖面上检验 $\tilde V^* = V^* - \Phi$。:citet:`Ng.Harada.Russell.1999` 还证明了一个逆命题。若增加的项 $F(s, a, s')$ 不是势函数之差，则存在同一状态与动作集上的核和奖励，使塑形后 MDP 的最优策略没有一个对原 MDP 是最优的。接近加成就是这样的项，湿滑湖面就是这样的 MDP。

如果势函数不能改变最优策略，为什么还要用它？对精确规划而言没有理由，因为价值迭代有无它都找到同一个策略。它的用途在于只见到采样转移的学习者。一个朝目标上升的势函数，如 $\Phi = -0.3\,\ell$，把目标的奖励铺展到整条路线上，使学习者在每一次移动都能收到信号，而不只是最后一步。

证明用到了 `TabularMDP` 的一个性质：其终止状态是吸收的，所以轨迹永远继续，项 $\gamma^T \Phi(s_T)$ 在极限中消失。模拟器则会在第一个终止状态停下。若这发生在 $T$ 步之后，该回合的塑形回报是原回报加上 $\gamma^T \Phi(s_T) - \Phi(s_0)$。项 $\gamma^T \Phi(s_T)$ 依赖回合在哪个终止状态、何时结束，因此它可能改变哪个策略最好，除非 $\Phi$ 在每个终止状态都为零。这正是 :numref:`sec_mdp` 用文字陈述的条件。势函数 $\Phi = -0.3\,\ell$ 在目标处为零但在洞处为负。在模拟器中它会因此为掉进洞收费，早掉收得多、晚掉收得少，而原始任务中并没有这样的惩罚。

本节的一切都读取表 $P$：每次回溯都按精确的概率对下一状态取平均。我们现在可以为已知有限 MDP 计算每个状态、每条指令的价值，找出带证书的最优策略，并检验奖励的改变对它有什么影响。学习中的智能体很少拿到这张表。它一次只看到一次转移——它自己的动作产生的那一次。:numref:`sec_qlearning` 要问的是：仅凭这样的样本，能否学出价值和最优策略。

## 总结

动态规划从状态的价值出发计算已知 MDP 的最优策略。价值 $V^\pi(s)$ 是在 $\pi$ 下从 $s$ 出发的期望折扣回报，Bellman 方程把每个价值与其后继的价值联系在一起：对固定策略是对动作取平均，对最优策略是取最大值。对 $\gamma < 1$，Bellman 算子 $\mathcal{T}$ 是 $\gamma$-压缩，所以价值迭代从任意起点几何式地收敛到唯一的 $V^*$，且相邻扫描之间的变化为其误差提供证书；策略迭代交替进行精确评估（一次线性求解）与贪心改进。在湿滑湖面上，最优策略到达目标的频率约为最短路径的十六倍，因为它在每个单元格都选择进洞风险最小的指令，哪怕该指令背离目标。为接近目标而支付的加成可能改变最优策略，而作为势函数之差的加成则不会。

## Exercises

1. [code] **作为线性方程组的策略评估。** 由
   :eqref:`eq_policy_value_solve`，$V^\pi = M_\pi r_\pi$，其中
   $M_\pi = (I - \gamma P_\pi)^{-1}$。
    1. 证明 $I - \gamma P_\pi$ 对 $0 \leq \gamma < 1$ 可逆，且
       $M_\pi = \sum_{t \geq 0} \gamma^t P_\pi^t$。
    1. 用访问次数解读 $M_\pi(s, s')$：一个从 $s$ 出发、遵循 $\pi$ 的智能体在
       :numref:`sec_mdp` 的问题 :exref:`ex_mdp-discount-as-termination`b 的
       终止过程中对 $s'$ 的访问次数。由此得出 $M_\pi$ 的每一行之和为
       $1/(1-\gamma)$，于是 $(1 - \gamma) M_\pi(s, \cdot)$ 是一个
       状态上的分布，即 $\pi$ 从 $s$ 出发的*折扣状态访问
       分布*。把 $V^\pi(s)$ 写成 $1/(1-\gamma)$
       乘以 $r_\pi$ 在该分布
       下的期望。
    1. 对湿滑湖面上的策略 `uniform` 计算 $M_\pi$，并检验
       $M_\pi r_\pi$ 复现 `policy_evaluation` 打印的起始状态
       价值 $0.0078$。这个策略的回合平均不足八步，
       然而起始状态那一行之和为 $20$。其余的概率
       质量落在哪里？
   :exlabel:`ex_value-iter-linear-system`
1. **停止证书。** 证书 :eqref:`eq_vi_certificate` 用可观测的变化
   $\|V_k - V_{k-1}\|_\infty$ 界住不可观测的误差
   $\|V_k - V^*\|_\infty$。
    1. 从 :numref:`subsec_vi_contraction` 的压缩命题出发，通过界住裂项
       求和的尾部
       $\sum_{j \geq k} \|V_{j+1} - V_j\|_\infty$ 来推导它。逐次扫描的
       变化必须多小，才能保证误差低于
       给定的容差？
    1. 推导一个先验界：它在价值迭代开始之前就定下扫描次数，且只使用
       $\gamma$、容差与
       $\|V_1 - V_0\|_\infty$。对湿滑湖面取 $V_0 = 0$、容差 $10^{-6}$
       求值，并与 :numref:`subsec_vi_value_iteration` 的价值迭代中证书
       在该湖面上所需的 $164$ 次
       扫描比较。
   :exlabel:`ex_value-iter-certificate`
1. **无折扣的湖面。** :numref:`subsec_vi_contraction` 的压缩命题
   需要 $\gamma < 1$，然而 FrozenLake 上的价值迭代在 $\gamma = 1$ 时
   也会收敛。在 FrozenLake 中，洞与目标都是零奖励的吸收状态，
   唯一的非零奖励 $1$ 在进入目标时收集。
    1. 取 $\gamma = 1$ 重复该命题的证明。它还能说明什么？然后证明：只要
       :eqref:`eq_bellman_operator` 的算子 $\mathcal{T}$ 在 $\gamma = 1$ 时
       有一个不动点，它就有
       无穷多个。
    1. 证明在 $\gamma = 1$ 时从 $V_0 = 0$ 出发的价值迭代产生一个
       不减序列 $V_0 \leq V_1 \leq V_2 \leq \cdots$，它以一为
       上界，因此收敛。$V_k(s)$ 度量的是什么？
    1. 构造一个只有单个动作的两状态 MDP，使 $V_k$ 在 $\gamma = 1$ 时
       无界增长。它缺少 FrozenLake 在
       b 问中被用到的
       哪个性质？
   :exlabel:`ex_value-iter-undiscounted-lake`
1. [code] **原地扫描。** ● `value_iteration` 从 $V_k$ 一起算出 $V_{k+1}$
   的全部。*原地*扫描则按固定顺序访问各状态并立即覆盖 $V(s)$，使同一
   扫描中靠后的状态已经用上
   新的价值。
    1. 证明原地扫描在上确界范数下对状态的每种顺序都是 $\gamma$-压缩，
       且与 :eqref:`eq_bellman_operator` 的 $\mathcal{T}$ 有相同的不动点。
       由此得出证书 :eqref:`eq_vi_certificate` 对它的迭代结果
       仍然有效。
    1. 实现原地扫描，统计证书达到 $10^{-6}$ 所需的扫描次数：按状态的
       升序与降序，在湿滑与平静的 $4 \times 4$ 和
       $8 \times 8$ 地图上。把这些次数与 `value_iteration` 的
       比较。
    1. 为什么顺序在平静冰面上比在湿滑冰面上重要得多？用
       :numref:`fig_rl_value_wavefront` 解释平静冰面的计数。

    *改编自 Sutton and Barto,
    [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf),
    2nd edition, Sections 4.1 and 4.5.*
1. [code] **实测压缩速率。** ● 在
   :numref:`subsec_vi_value_iteration` 中，价值迭代的误差每次扫描
   缩小约 $0.92$ 倍，快于保证的
   $\gamma = 0.95$。从第 14 次扫描起，每次迭代的贪心
   策略都是 `pi_star`。
    1. 证明从那时起误差服从线性递推
       $V_{k+1} - V^* = \gamma P_{\pi^*} (V_k - V^*)$，其中 $P_{\pi^*}$ 是
       :eqref:`eq_policy_value_solve` 中 $\pi^*$ 下的核，且误差在洞与目标处
       为零。由此得出渐近速率是 $\gamma P_{\pi^*}$ 限制在非终止状态上的
       谱半径 $\rho$，并计算 $\rho$。
    1. 在 $\gamma = 0.999$ 时用该折扣下的最优策略计算 $\rho$，并预测价值
       迭代达到 $10^{-6}$ 误差所需的扫描次数。保证界
       $\gamma^k \|V_0 - V^*\|_\infty$ 需要多于 $13{,}000$ 次扫描。用
       `value_iteration` 验证预测。FrozenLake 的哪个性质使
       $\rho$ 小于 $\gamma$？
    1. :numref:`subsec_vi_value_iteration` 中规则
       $\|V_k - V_{k-1}\|_\infty \leq 10^{-6}$ 在第 128 次扫描停止。那里
       真实误差是逐次扫描变化的 $11.7$ 倍，远低于
       证书的因子 $\gamma/(1-\gamma) = 19$。证明按比率 $\rho$ 几何收缩的
       误差给出因子
       $\rho/(1-\rho)$。为什么
       证书 :eqref:`eq_vi_certificate` 不能
       用 $\rho$ 替代
       $\gamma$？
   :exlabel:`ex_value-iter-contraction-rate`
1. [code] **量化的改进。** ● :numref:`subsec_vi_policy_iteration` 的策略
   改进命题说，贪心步不会降低价值。下面的恒等式是性能差引理
   :cite:`Kakade.Langford.2002` 的矩阵形式，
   它度量
   增益。对策略 $\pi'$，记 $\mathcal{T}^{\pi'}$ 为 :eqref:`eq_policy_eval`
   中 $\pi'$ 的策略评估算子，并记 $M_{\pi'}$ 为问题
   :exref:`ex_value-iter-linear-system` 的矩阵。
    1. 证明对任意两个策略 $\pi$ 与 $\pi'$

       $$V^{\pi'} - V^\pi = M_{\pi'} \big( \mathcal{T}^{\pi'} V^\pi - V^\pi \big),$$

       且
       $(\mathcal{T}^{\pi'} V^\pi - V^\pi)(s) = \sum_a \pi'(a \mid s)\, \big[ Q^\pi(s, a) - V^\pi(s) \big]$。
    1. 用该恒等式重新证明策略改进命题。证明对每个满足
       $Q^\pi(s, \pi'(s)) > V^\pi(s)$ 的状态 $s$，
       改进都是
       严格的。
    1. 用 $\pi^*$ 扮演 $\pi$ 代入该恒等式，证明对每个平稳策略 $\pi'$——
       包括随机的——都有 $V^{\pi'} \leq V^*$。
    1. 在起始状态对 $\pi$ =
       `uniform` 与 $\pi' = \pi^*$ 数值检验该恒等式。
   :exlabel:`ex_value-iter-improvement-quantified`
1. [code] **基于势函数的塑形。** ● :numref:`subsec_vi_shaping` 的命题在
   终止状态为吸收态时（如 `TabularMDP` 中那样）对每个势函数
   都成立，但当
   回合在终止状态停下时（如模拟器中那样），它只对在终止状态处
   为零的势函数成立。
    1. 给 `mdp.r` 的每个条目加一个常数 $c$，吸收状态
       也包括在内。证明每条轨迹的折扣回报改变相同的量，
       并求出该量。
       哪个常数势函数 $\Phi$ 满足 $\gamma \Phi(s') - \Phi(s) = c$？
    1. 现在只在回合进行期间收取该常数：只给非终止状态的
       $r(s, a)$ 加上 $c$。对
       $c \in \{-0.02, -0.01, 0.01, 0.05\}$，用
       `value_iteration` 计算最优策略，并报告它在状态 0 的动作、它用
       `mdp.policy_value` 在原始奖励下的价值，以及它在 100 步内到达目标的
       概率（算法如 :numref:`subsec_vi_slippery_ice`）。用常数势函数与
       终止条件解释 $c$ 的每种符号的效果。
    1. 把 `shaped` 的接近加成换成势函数
       $\Phi(s) = -0.3\, \ell(s)$，其中 $\ell$ 是曼哈顿距离
       `dist`，并把塑形奖励对下一状态取平均，
       这在每个状态
       给出

        $$\tilde r(s, a) = r(s, a) + \sum_{s'} P(s' \mid s, a)\,[\gamma \Phi(s') - \Phi(s)].$$

       检验 `value_iteration` 返回的价值 $\tilde V$ 在每个状态满足
       $\tilde V(s) = V^*(s) - \Phi(s)$，且塑形后的最优策略在原始奖励下的
       价值与 `pi_star` 相同；在 *left* 与 *right* 并列的单元格 6，
       两个策略可以不同。然后像会在终止状态停下的模拟器那样，
       把终止状态处的塑形项去掉，重新计算最优策略
       在原始奖励下的价值。最后把 $\Phi$ 在
       终止状态处置零，
       再重复一遍。

    *改编自 Sutton and Barto,
    [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf),
    Exercises 3.15 and 3.16.*
   :exlabel:`ex_mdp-reward-design-its-failure`
1. [extended] **回溯预算。** ●● :numref:`subsec_vi_policy_iteration` 中的
   策略迭代只需要两轮，每轮一次精确线性求解，而价值迭代需要 164 次扫描才
   能证明其价值。状态很多时求解太贵，
   评估改由扫描完成。
   用*回溯*度量
   开销：一次回溯对一对状态-动作计算 :eqref:`eq_value_iteration` 的
   括号，所以一次价值迭代扫描花费 $|\mathcal{S}||\mathcal{A}|$ 次回溯，
   而一个确定性策略的一次评估扫描花费 $|\mathcal{S}|$ 次。
   *修改的策略迭代* :cite:`Puterman.1994` 在两个算法之间插值。
   它从
   $U_0 = 0$ 出发。第 $k$ 轮执行一次价值迭代扫描（它同时给出 $U_k$ 的
   贪心策略 $\pi_k$），随后是从当前表出发、为 $\pi_k$ 做的 $m$ 次
   :eqref:`eq_policy_eval` 扫描。用 :eqref:`eq_policy_eval` 的算子
   $\mathcal{T}^{\pi_k}$，一轮读作
   $U_{k+1} = (\mathcal{T}^{\pi_k})^{m+1} U_k$。$m = 0$ 时它是价值
   迭代，$m \to \infty$ 时它成为策略迭代。
    1. 设 $V_k = \mathcal{T}^k U_0$ 是价值迭代的迭代结果。证明
       $\mathcal{T} U_0 \geq U_0$ 蕴含
       $V_k \leq U_k \leq U_{k+1} \leq V^*$ 对每个 $k$ 与每个 $m$ 成立，
       并检验该前提在 FrozenLake 上成立。由此得出：相同的轮数下，
       修改的策略迭代
       离 $V^*$ 从不比价值迭代更远。
    1. 实现修改的策略迭代，对湿滑的 $4 \times 4$ 与
       $8 \times 8$ 地图在 $\gamma = 0.95$、
       $m \in \{0, 1, 5, 20, 100\}$ 下，把每次扫描后当前表 $U$ 的误差
       $\|U - V^*\|_\infty$ 对累计回溯次数画出曲线。
    1. 解释 $m$ 很大时曲线的形状。为什么误差在两次贪心步之间
       停滞？
    1. 在 $\gamma = 0.99$ 时重复 b 问。以最少回溯达到 $10^{-6}$ 误差的
       $m$ 随 $\gamma \to 1$
       如何移动？
   :exlabel:`ex_value-iter-backup-budgets`

[Discussions](https://d2l.discourse.group/t/36795)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §14.2]{.kicker}

动态规划<br>**状态与动作价值 · 贝尔曼期望与最优性方程 · 压缩与证书 · 策略迭代 · 风险规避的控制**
:::
:::

::: {.slide title="为什么局部距离在湿滑冰面上失效"}
[动机与心智模型]{.kicker}

在平静的冰面上，沿 6 步的最短路径总能到达目标；而在湿滑的冰面上，同样的最短路径策略只有 **$4.5\%$** 的回合成功：

::: {.cols .vc}
::: {.col}
- **耦合的多阶段决策：** 在单元格 9，*right* 在平静冰面上向目标更近一步，但在湿滑冰面上它有三分之一的概率落进洞 5。
- **安全与延迟的权衡：** *Down* 永远不进洞 5，却以三分之二的概率横向滑进单元格 8 或 10。
- **Bellman 的核心洞见：** 我们不能用一步的距离为动作排序；必须用从每个单元格出发仍可获得的总未来回报为它打分。
:::

::: {.col .fig}
![](../img/mdl-rl-gridworld.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="状态价值函数与动作价值函数"}
[为状态与指令打分]{.kicker}

::: {.cols .vc}
::: {.col}
$$V^\pi(s_0) = \mathbb{E}_{\pi, P}\Big[\sum_{t=0}^{\infty} \gamma^t r(s_t, a_t)\Big]$$

- **在 FrozenLake 上的解读：** $V^\pi(s)$ 是从 $s$ 到达目标的概率，按到达步 $t$ 以 $\gamma^t$ 加权。
- **动作价值 $Q^\pi(s, a)$：** 在第 $0$ 步承诺动作 $a$，其后遵循 $\pi$，并满足 $V^\pi(s) = \sum_a \pi(a \mid s) Q^\pi(s, a)$。
:::

::: {.col .fig}
@fig:ch14-rl-v-vs-q
:::
:::
:::

::: {.slide title="贝尔曼期望方程与张量回溯"}
[递归的一步前瞻]{.kicker}

在轨迹的第一步之后把它切开并调用马尔可夫性质，就把无穷视界的和变成了跨相邻状态的耦合线性系统：

$$V^\pi(s) = \sum_{a \in \mathcal{A}} \pi(a \mid s)\Big[r(s, a) + \gamma \sum_{s' \in \mathcal{S}} P(s' \mid s, a)\,V^\pi(s')\Big]$$

- **一步回溯括号：** 对任意价值向量 $\mathbf{V} \in \mathbb{R}^{|\mathcal{S}|}$，跨所有 $(s, a)$ 对的括号前瞻是一次矩阵-向量乘积：

@value-iter-the-expectation-form
:::

::: {.slide title="贝尔曼最优性方程"}
[刻画最优玩法]{.kicker}

::: {.cols .vc}
::: {.col}
$$V^*(s) = \max_{a \in \mathcal{A}} \Big[r(s, a) + \gamma \sum_{s' \in \mathcal{S}} P(s' \mid s, a)\,V^*(s')\Big]$$

- **动作价值的最优性：** $Q^*(s, a) = r(s, a) + \gamma \sum_{s'} P(s' \mid s, a) \max_{a'} Q^*(s', a')$。
- **基于模型与无模型的提取：** 从 $V^*$ 提取 $\pi^*$ 需要用 $P$ 和 $r$ 做前瞻，而 $\pi^*(s) = \mathrm{argmax}_a Q^*(s, a)$ 不需要模型。
:::

::: {.col .fig}
@fig:ch14-rl-bellman-optimality
:::
:::
:::

::: {.slide title="精确与采样贝尔曼回溯的可视化"}
[回溯树图]{.kicker}

每一条贝尔曼方程都把根节点处的价值由它下方一步的价值组装而成：

![](../img/mdl-rl-backups.svg){.nostretch width=95%}

- **期望与最优性（a–c）：** $V^\pi$ 与 $Q^\pi$ 对策略动作 $\pi(a \mid s)$ 取平均，而最优性算子把动作平均换成 $\max_a$（画成弧线）。
- **采样回溯（d）：** 当 $P$ 未知时（§{sec_qlearning}），学习者遵循单次实际发生的环境转移（蓝色），而不是对 $P(s' \mid s, a)$ 求和。
:::

::: {.slide title="价值迭代：扫过贝尔曼算子"}
[不动点迭代]{.kicker}

**贝尔曼最优性算子** $\mathcal{T}$ 把任意价值表 $V$ 映到它最好的一步前瞻 $(\mathcal{T}V)(s) = \max_a \big[r(s, a) + \gamma \sum_{s'} P(s' \mid s, a)V(s')\big]$：

@value-iter-value-iteration-1

- **不动点刻画：** 最优价值表 $V^*$ 满足 $V^* = \mathcal{T}V^*$；价值迭代从 $V_0 = \mathbf{0}$ 出发，反复应用 $V_{k+1} = \mathcal{T}V_k$。
:::

::: {.slide title="平静冰面上的波前传播"}
[确定性最短路径极限]{.kicker}

当转移是确定的时，价值迭代从目标往回传播精确的价值，每次扫描一圈：

::: {.cols .vc}
::: {.col}
- **闭式的平静冰面价值：** 绕过洞的最短路径需要 $j$ 步的单元格有精确价值 $V^*(s) = \gamma^{j-1}$。
- **6 次扫描内有限终止：** 第 $k$ 次扫描定下距离为 $k$ 的所有单元格；起点单元格（$j = 6$）在前五次扫描保持为 $0$，并在第 6 次扫描锁定为 $\gamma^5 = 0.774$。
- **为何打滑需要分析：** 随机的打滑产生环（如 $14 \leftrightarrow 13$），把所有状态跨无穷多次扫描耦合在一起。
:::

::: {.col .fig}
![](../img/mdl-rl-value-wavefront.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="贝尔曼算子在上确界范数下的压缩"}
[价值迭代为何总收敛]{.kicker}

在上确界范数 $\|V\|_\infty = \max_s |V(s)|$ 下，$\mathcal{T}$ 把任意两张价值表之间的差距至少缩小 $\gamma$ 倍：

::: {.cols .vc}
::: {.col}
$$\|\mathcal{T}V - \mathcal{T}V'\|_\infty \leq \gamma\,\|V - V'\|_\infty$$

- **两个不等式的证明：** 第一，对 $P(\cdot \mid s, a)$ 取平均不会超过 $\max_{s'} |V(s') - V'(s')|$；第二，$|\max_a f(a) - \max_a g(a)| \leq \max_a |f(a) - g(a)|$。
- **几何式嵌套的球：** 从距离 $r_0 = \|V_0 - V^*\|_\infty$ 出发，第 $k$ 次扫描落在以 $V^*$ 为中心、半径 $\gamma^k r_0$ 的上确界范数方块之内。
:::

::: {.col .fig}
![](../img/mdl-rl-contraction.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="唯一性、收敛速率与证书"}
[压缩的四个推论]{.kicker}

::: {.cols .vc}
::: {.col}
$$\|V_k - V^*\|_\infty \leq \frac{\gamma}{1 - \gamma}\,\|V_k - V_{k-1}\|_\infty$$

1. **不动点唯一：** $V = \mathcal{T}V$ 且 $V' = \mathcal{T}V'$ 蕴含 $V = V' = V^*$。
2. **几何式衰减：** 误差 $e_k \leq \gamma^k e_0$ 每次扫描缩小 $\gamma$ 倍。
3. **可观测的停止证书：** 用相邻迭代与视界因子 $\gamma/(1-\gamma)$ 界住真实距离。
:::

::: {.col .fig}
@fig:ch14-rl-stopping-certificate
:::
:::
:::

::: {.slide title="平静与湿滑的最优价值和策略" layout="tight"}
[精确求解 FrozenLake]{.kicker}

在湿滑的 FrozenLake 上运行价值迭代回答了单元格 9 的问题，并揭示随机打滑如何在根本上重塑最优行为：

::: {.cols .vc}
::: {.col}
- **安全性在单元格 9 获胜：** $Q^*(9, \textrm{down}) = 0.375$ 胜过 $Q^*(9, \textrm{right}) = 0.289$；避开洞 5 值得那三分之二概率的横向滑动。
- **所有价值都更低：** 打滑把起点状态的价值 $V^*(s_0)$ 从 $0.774$ 削到 $0.180$，连紧邻目标的单元格 14 也从 $1.000$ 跌到 $0.724$。
:::

::: {.col .fig}
@!value-iter-value-iteration-2
:::
:::
:::

::: {.slide title="实证收敛与停止规则" layout="tight"}
[为精度出具证书]{.kicker}

::: {.cols .vc}
::: {.col}
把真实距离 $\|V_k - V^*\|_\infty$ 与先验界 $\gamma^k e_0$ 和可观测的证书对比，凸显一个常见的停止陷阱：

- **只看原始变化就停止为时过早：** 当 $\|V_k - V_{k-1}\|_\infty \leq 10^{-6}$ 时停止会在第 128 次扫描停下，那里真实误差仍是 $1.1 \times 10^{-5}$（超出容差 $11\times$）。
- **证书的可靠性：** 等到 $\frac{\gamma}{1-\gamma}\|V_k - V_{k-1}\|_\infty \leq 10^{-6}$ 在第 164 次扫描停下，只比真实误差在第 158 次扫描越过 $10^{-6}$ 晚 6 次扫描。
:::

::: {.col}
@!value-iter-value-iteration-3
:::
:::
:::

::: {.slide title="策略评估：扫描与直接线性求解" layout="tight"}
[为固定策略打分]{.kicker}

::: {.cols .vc}
::: {.col}
- **线性的贝尔曼系统：** 在固定策略 $\pi$ 下，$V^\pi = r_\pi + \gamma P_\pi V^\pi$，其中 $P_\pi(s' \mid s) = \sum_a \pi(a \mid s)P(s' \mid s, a)$。
- **精确的矩阵求解：** 对 $\gamma < 1$，$V^\pi = (I - \gamma P_\pi)^{-1}r_\pi$ 用一次 $O(|\mathcal{S}|^3)$ 求解给出均匀策略的起始价值 $V(s_0) = 0.0078$。

:::

::: {.col .fig}
@fig:ch14-rl-linear-solve
:::
:::
:::

::: {.slide title="策略评估：扫描与直接线性求解（代码）" layout="tight"}
[固定策略打分]{.kicker}

@value-iter-policy-evaluation-1

:::

::: {.slide title="策略改进与策略迭代"}
[Howard 的单调改进循环]{.kicker}

经由 $\pi'(s) = \mathrm{argmax}_a Q^\pi(s, a)$ 对 $V^\pi$ 贪心行动，保证在每个状态单调改进 $V^{\pi'}(s) \geq V^\pi(s)$：

@value-iter-policy-iteration-and-generalized-policy-iteration-1

- **经单调性的证明：** 贪心性保证 $\mathcal{T}^{\pi'}V^\pi = \mathcal{T}V^\pi \geq \mathcal{T}^\pi V^\pi = V^\pi$；反复应用单调算子 $\mathcal{T}^{\pi'}$ 得 $V^\pi \leq (\mathcal{T}^{\pi'})^k V^\pi \to V^{\pi'}$。
- **对并列安全的终止判据：** 当 $\max_a Q^\pi(s, a) \leq V^\pi(s) + \varepsilon$ 处处成立时停止，而不是检验 `argmax` 索引是否变化（在单元格 6 这样的并列动作上可能循环）。
:::

::: {.slide title="广义策略迭代（GPI）"}
[评估与改进的交替]{.kicker}

策略迭代与价值迭代是**广义策略迭代**的两个极端，后者交替进行朝 $V^\pi$ 推进的价值评估步骤与朝 $\textrm{greedy}(V)$ 推进的贪心改进步骤：

::: {.cols .vc}
::: {.col}
- **策略迭代：** 在每次贪心步之前完成精确评估（$V = V^\pi$）；在 FrozenLake 上，对均匀策略的价值做的第一个贪心步就已给出 $\pi^*$（共 2 次求解）。
- **价值迭代：** 每次改进前只做一次评估扫描；为 $V^*$ 出具证书需要 164 次扫描（$10{,}496$ 次回溯），而它的贪心策略在第 14 次扫描（$896$ 次回溯）时已锁定 $\pi^*$。
:::

::: {.col .fig}
![](../img/mdl-rl-gpi.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="感知打滑的最优策略以 16 比 1 胜过最短路径"}
[精确与蒙特卡洛成功率]{.kicker}

在 $\gamma = 1$ 下对策略做 100 次扫描的评估，给出在 Gymnasium 的 100 步限制内到达目标的精确概率，与 2,000 回合的蒙特卡洛推演相吻合：

@!value-iter-what-the-optimal-policy-looks-like-on-ice-2

- **悬殊的存活差距：** 感知打滑的最优策略 $\pi^*$ 在 **$73.0\%$** 的回合中到达目标，而平静冰面的最短路径为 **$4.5\%$**，随机玩法为 **$1.4\%$**。
:::

::: {.slide title="最优策略为何背离目标"}
[跨单元格的风险分析]{.kicker}

求解 $(I - P_\pi^\top)\,\mathbf{v} = \mathbf{e}_{s_0}$ 得到终止前对各单元格的期望访问次数，精确揭示回合在哪些地方落进洞里：

@!value-iter-the-optimal-policy-on-slippery-ice-1

- **撞墙作为护盾：** 在五个单元格（0、1、3、4、14）中，$\pi^*$ 下令*撞墙*，使想要的方向原地不动，而两次垂直的打滑都远离洞。
- **背离目标：** 在四个单元格（2、6、8、10）中，$\pi^*$ 背离目标，使一步进洞风险除单元格 6（两侧是洞 5 和 7）外处处降为 $0$，而它全部 $22\%$ 的进洞都发生在单元格 6。
:::

::: {.slide title="朴素的接近加成如何败坏最优玩法"}
[奖励塑形检验]{.kicker}

对塑形后的 MDP $\tilde{r}(s, a) = r(s, a) + b \sum_{s'} P(s' \mid s, a)\mathbf{1}(\ell(s') < \ell(s))$ 运行价值迭代，证明朴素的进度加成会在湿滑冰面上破坏 $\pi^*$：

@!mdp-model-based-versus-model-free

- **灾难性的兜圈（$b = 0.3$）：** 塑形后的最优策略在单元格 14 下令 *left*（`<`）往返单元格 13 刷加成，塑形价值高达 $2.15$，但**真实目标价值为 $0.000$**。
- **基于势函数的不变性（Ng et al., 1999）：** 经 $\tilde{r} = r + \gamma\Phi(s') - \Phi(s)$ 的塑形把每个策略的价值平移相同的 $-\Phi(s)$（$\tilde{V}^\pi = V^\pi - \Phi$），使 $\pi^*$ 保持不变。
:::

::: {.slide title="概念自测：贝尔曼方程与压缩"}
[检验你的理解]{.kicker}

完成下面三道关于动态规划的题目：

1. **单元格 14 的贝尔曼方程：** 单元格 14 位于目标左侧的底边墙上。若 $\pi$ 在单元格 14 下令 *down*，写出 $V^\pi(14)$ 用 $V^\pi(13)$ 与 $V^\pi(14)$ 表示的贝尔曼期望方程。
2. **压缩与证书：** 若 $\gamma = 0.95$ 且相邻的价值迭代扫描满足 $\|V_k - V_{k-1}\|_\infty = 10^{-5}$，证书给 $\|V_k - V^*\|_\infty$ 的上界是多少？
3. **动作价值与状态价值：** 收敛到最优表之后，为什么智能体可以在不知道 $P(s' \mid s, a)$ 的情况下从 $Q^*$ 最优行动，而从 $V^*$ 行动仍需要 $P$？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 下令 *down* 会撞上底部的墙（留在 14），或向左滑到 13，或向右滑进目标（奖励 1、价值 0），概率各为 $1/3$：$V^\pi(14) = \frac{1}{3} + \frac{\gamma}{3}[V^\pi(13) + V^\pi(14)]$。
2. 由证书不等式，$\|V_k - V^*\|_\infty \leq \frac{\gamma}{1-\gamma}\|V_k - V_{k-1}\|_\infty = 19 \times 10^{-5} = 1.9 \times 10^{-4}$。
3. 因为 $Q^*(s, a)$ 已经对转移分布 $P(\cdot \mid s, a)$ 取过平均，贪心提取就是 $\mathrm{argmax}_a Q^*(s, a)$；而 $V^*$ 需要计算 $r(s, a) + \gamma \sum_{s'} P(s' \mid s, a)V^*(s')$。
:::
:::

::: {.slide title="总结：动态规划方法"}
[要点回顾]{.kicker}

| 方法 / 算子 | 数学更新 | 计算开销与保证 |
|:--|:--|:--|
| **贝尔曼期望 $\mathcal{T}^\pi$** | $(\mathcal{T}^\pi V)(s) = \sum_a \pi(a \mid s)[r + \gamma \sum_{s'} P V(s')]$ | 线性 $\gamma$-压缩；不动点 $V^\pi = (I - \gamma P_\pi)^{-1}r_\pi$ |
| **贝尔曼最优性 $\mathcal{T}$** | $(\mathcal{T}V)(s) = \max_a [r(s, a) + \gamma \sum_{s'} P(s' \mid s, a)V(s')]$ | $\|\cdot\|_\infty$ 下的非线性 $\gamma$-压缩；唯一不动点 $V^*$ |
| **价值迭代** | $V_{k+1} = \mathcal{T}V_k$，从 $V_0 = \mathbf{0}$ 出发 | 每次扫描 $O(|\mathcal{S}|^2|\mathcal{A}|)$；误差 $\leq \frac{\gamma}{1-\gamma}\|V_k - V_{k-1}\|_\infty$ |
| **策略迭代** | 解 $V^{\pi_k} = \mathcal{T}^{\pi_k}V^{\pi_k}$，取 $\pi_{k+1} = \mathrm{argmax}_a Q^{\pi_k}$ | 每次精确求解 $O(|\mathcal{S}|^3)$；在此湖面上 2 轮外层迭代收敛 |
| **势函数塑形** | $\tilde{r}(s, a, s') = r(s, a) + \gamma\Phi(s') - \Phi(s)$ | 平移 $\tilde{Q}^*(s, a) = Q^*(s, a) - \Phi(s)$，精确保持 $\pi^*$ |
:::

