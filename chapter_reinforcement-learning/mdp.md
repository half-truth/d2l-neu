# 马尔可夫决策过程
:label:`sec_mdp`

设想一个机器人穿越结冰的湖面、一个下棋的程序，或一个逐词元写出回答的语言模型。每一次选择都会改变后续发生的事情：机器人滑入不同的格子，棋局到达不同的局面，回答走向不同的方向。奖励可能只在最后才到来，而同一条指令可能有多种结果。在追问如何行动才算好之前，我们需要一种把这类问题写下来的方法：决策者在每一步知道什么、能做什么、接下来会发生什么，以及它想达成什么。

Bellman 在 1957 年一篇关于马尔可夫决策过程的论文 :cite:`BellmanMDP` 中给出了这一描述的形式。他的想法是把过去中所有对未来重要的事情都收进一个*状态*（state），使得一个动作的后果只取决于它被采取时所处的状态。正是这一条假设让问题变得可解。一旦未来只取决于当前状态，每个状态用一个数就能说明身处其中有多好。由此得到的模型——*马尔可夫决策过程*（Markov decision process，MDP）——成为运筹学的标准工具 :cite:`Puterman.1994`。本章与下一章的每一种方法都以它为对象，从动态规划到带奖励的语言模型训练。

我们在一个十六格的结冰湖面上展开工作，它足够小，任何量都可以用手算逐一检验。它仍具备使"随时间行动"变得困难的那个特征：在打滑的冰面上，智能体常常滑向并非它想去的地方。我们从模拟器中读出湖面的转移表并指认其中各部分，然后定义智能体最大化的回报以及使回报有限的折扣。我们追问一个状态必须包含什么，并考察一种看似有益、实际上却为原地兜圈付酬的加分。第二个更小的例子给本节收尾：一个回答算术问题的语言模型，由一个检查器打分。

本章使用 :numref:`tab_rl_notation` 中的符号。本节的符号在下面定义；其余符号属于后面的各节，它们各自在首次使用处定义。

:强化学习各章的符号。从 $V^\pi$ 起的各行属于后面的章节，从 $\lambda$ 起的各行属于 :numref:`chap_deep_rl`。探索率 $\epsilon$ 与每步不一致概率 $\varepsilon$ 是不同的符号，回答 $y$ 与价值目标 $y_t$ 也是如此。带有 0 以外的下标或参数的 $\mu$ 表示均值（某个臂的、某个高斯分布的）。
:label:`tab_rl_notation`

| 符号 | 含义 | 首次出现于 |
|:--|:--|:--|
| $\mathcal{S}$, $\mathcal{A}$ | 状态集合与动作集合 | :numref:`sec_mdp` |
| $s_t$, $a_t$, $r_t$ | 第 $t$ 步的状态、动作与奖励 | :numref:`sec_mdp` |
| $P(s' \mid s, a)$ | 转移核：在动作 $a$ 下从 $s$ 到达 $s'$ 的概率 | :numref:`sec_mdp` |
| $r(s, a)$ | 动作 $a$ 在状态 $s$ 处的期望奖励 | :numref:`sec_mdp` |
| $\mu_0$ | 起始状态分布（对语言模型而言，即提示的分布） | :numref:`sec_mdp` |
| $\tau$ | 轨迹 $(s_0, a_0, r_0, s_1, \ldots)$ | :numref:`sec_mdp` |
| $\gamma$ | 折扣因子 | :numref:`sec_mdp` |
| $R(\tau)$ | 一条轨迹的回报，$\sum_t \gamma^t r_t$ | :numref:`sec_mdp` |
| $T$ | 一个回合的步数，或一个时间上限 | :numref:`sec_mdp` |
| $\pi(a \mid s)$, $\pi(s)$ | 策略：在状态 $s$ 选取动作 $a$ 的概率；确定性策略的动作 | :numref:`sec_mdp`, :numref:`sec_valueiter` |
| $\ell(s)$ | 从格子 $s$ 到目标的曼哈顿距离 | :numref:`sec_mdp` |
| $\Phi(s)$ | 塑形加分的势函数 | :numref:`sec_mdp` |
| $x$, $y$, $r(x, y)$ | 提示、回答，以及检查器对回答的打分 | :numref:`sec_mdp` |
| $y_t$ | 价值更新的目标：从第 $t$ 步起的回报的估计 | :numref:`sec_mdp`, :numref:`sec_deeprl` |
| $V^\pi$, $Q^\pi$ | 在 $\pi$ 下从某个状态、某个状态-动作对出发的期望回报 | :numref:`sec_valueiter` |
| $V^*$, $Q^*$ | 最优策略下的对应量 | :numref:`sec_valueiter` |
| $\mathcal{T}$ | Bellman 算子：作用于价值向量的一步前瞻 | :numref:`sec_valueiter` |
| $\delta$, $\delta_t$ | 一次转移、第 $t$ 步转移的时序差分误差 | :numref:`sec_qlearning` |
| $\alpha$ | 时序差分更新的步长 | :numref:`sec_qlearning` |
| $\epsilon$ | $\epsilon$-贪心动作选择的探索率 | :numref:`sec_qlearning` |
| $\pi_e$ | 行为策略，即方法学习期间实际选择动作的那个策略 | :numref:`sec_qlearning` |
| $\kappa$ | 不确定性加分的权重 | :numref:`sec_exploration` |
| $K$ | 每个提示采样的回答数 | :numref:`sec_exploration` |
| $\pi_\theta$, $\theta$ | 参数为 $\theta$ 的策略 | :numref:`sec_mdp`（检查器的偏好表）, :numref:`sec_imitation` |
| $d^\pi_t$, $d^\pi_\gamma$ | $\pi$ 下 $s_t$ 的分布；其对 $t$ 的折扣平均 | :numref:`sec_imitation`, :numref:`sec_policygradient` |
| $\varepsilon$ | 克隆策略与专家不一致的每步概率 | :numref:`sec_imitation` |
| $\mathbf{x}_t$, $\mathbf{u}_t$, $\mathbf{A}$, $\mathbf{B}$, $\mathbf{Q}$, $\mathbf{R}$ | 连续状态与控制；线性动力学与二次代价矩阵 | :numref:`sec_optimal_control` |
| $\mathbf{P}_t$, $\mathbf{K}_t$ | Riccati 代价矩阵与线性状态反馈增益矩阵 | :numref:`sec_optimal_control` |
| $J(\theta)$ | $\pi_\theta$ 的期望回报 | :numref:`sec_policygradient` |
| $\eta$ | 策略更新的步长 | :numref:`sec_policygradient` |
| $\hat{G}_t$ | 自 $t$ 起的奖励：从第 $t$ 步起各奖励的折扣和 | :numref:`sec_baselines` |
| $b$ | 从回报中减去的基线 | :numref:`sec_baselines` |
| $\eta_V$ | 价值基线更新的步长 | :numref:`sec_baselines` |
| $A^\pi$ | 优势 $Q^\pi - V^\pi$ | :numref:`sec_baselines` |
| $\lambda$ | $\lambda$-回报的权重 | :numref:`sec_actorcritic` |
| $w$, $w^-$ | 价值网络的参数；其冻结或 Polyak 平均副本的参数 | :numref:`sec_actorcritic`, :numref:`sec_dqn` |
| $n$ | $n$ 步目标或规划的深度 | :numref:`sec_actorcritic`, :numref:`sec_model_based` |
| $\rho_t$ | 第 $t$ 步的重要性比率 $\pi_\theta(a_t \mid s_t) / \pi_{\theta_{\textrm{old}}}(a_t \mid s_t)$ | :numref:`sec_ppo` |
| $\epsilon_{\textrm{clip}}$ | 比率的裁剪带半宽 | :numref:`sec_ppo` |
| $\Delta_{\textrm{KL}}$ | 每次更新的 KL 预算 | :numref:`sec_ppo` |
| $\pi_{\textrm{ref}}$, $\beta$ | 参考策略；KL 惩罚的权重，以及 soft actor-critic 的温度 | :numref:`sec_regularized`, :numref:`sec_sac` |
| $\hat{r}$ | 一个拟合得到的奖励 | :numref:`sec_regularized`, :numref:`sec_model_based` |
| $\nu$ | 目标网络的 Polyak 速率 | :numref:`sec_sac` |
| $\hat{f}_\phi$ | 一个学习得到的转移模型 | :numref:`sec_model_based` |

```{.python .input #mdp-markov-decision-processes}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #mdp-markov-decision-processes}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #mdp-markov-decision-processes-1}
%%tab pytorch, jax
import gymnasium as gym
```

## 模型

:numref:`fig_rl_gridworld` 展示了这片湖：Gymnasium 套件中的 FrozenLake :cite:`Towers.Kwiatkowski.Terry.ea.2024`，本章的表格型各节共用它。智能体从左上角的格子出发，试图到达右下角的目标，抵达目标会得到一分奖励。有四个格子是冰窟窿，进入冰窟窿或目标都会结束本次尝试。在*湿滑*（slippery）冰面上，一条指令以 $1/3$ 的概率使智能体朝预期的方向移动，并以各 $1/3$ 的概率朝两个垂直方向之一移动。越出网格边界的移动使智能体原地不动。

![这片湖。(a) S 标记起点，G 是目标，标 H 的灰色格子是冰窟窿；每个格子都带有它的状态编号。在平静的冰面上，最短路径需要六步。(b) 湿滑冰面上的一条指令：从状态 $s = 9$ 出发，动作 *down* 以各 $1/3$ 的概率落入格子 13、8 或 10。预期的移动是三个等可能结果之一，且概率之和为一。](../img/mdl-rl-gridworld.svg)
:label:`fig_rl_gridworld`

考虑处于格子 9 的智能体，它离目标还有三步。它的四条指令中有三条可能使它以各三分之一的概率滑进格子 5 处的冰窟窿。只有 *down* 不会，但 *down* 也有三分之二的概率使它滑向侧面，进入格子 8 或 10。*down* 的安全性值得它因侧滑而损失的那些步数吗？要比较各条指令，我们需要知道每条指令可能通向哪里，智能体从那里能做什么，以及它在最后得到什么。

### 状态、动作与转移核

湖面的*状态*就是智能体所在的格子。状态集合 $\mathcal{S} = \{0, 1, \ldots, 15\}$ 按行给格子编号。*动作*是 *left*、*down*、*right* 和 *up* 这四条指令，编码为 0 到 3；它们构成集合 $\mathcal{A}$。在湿滑的冰面上，一个动作确定的是下一状态上的一个分布，Gymnasium 将这个分布存成一张可以直接读取的表：

```{.python .input #mdp-states-actions-and-the-transition-kernel-1}
%%tab pytorch, jax
env = gym.make('FrozenLake-v1', is_slippery=True)
LEFT, DOWN, RIGHT, UP = 0, 1, 2, 3
ARROWS = '<v>^'                        # one glyph per action, for printing
env.unwrapped.P[9][DOWN]
```

输出列出三个结果，每个都是（概率、下一状态、奖励、是否终止）的形式。从格子 9 发出 *down* 指令时，智能体以各 $1/3$ 的概率到达 8、13 或 10，如 :numref:`fig_rl_gridworld` 所示。用符号表示，这张表就是*转移核*（transition kernel）$P(s' \mid s, a)$，即在动作 $a$ 下从状态 $s$ 到达状态 $s'$ 的概率。对每一对 $(s, a)$，数 $P(\cdot \mid s, a)$ 构成一个分布，因此 $\sum_{s' \in \mathcal{S}} P(s' \mid s, a) = 1$。

第四个要素是*奖励*。模拟器对进入目标的那一步支付一分，对其余每一步支付零分，所以一步的奖励取决于这一步落在哪里。我们使用它对落点取平均后的量，即动作 $a$ 在状态 $s$ 处的*期望奖励*（expected reward）$r(s, a)$；练习 :exref:`ex_mdp-expected-rewards` 表明这种取平均不改变期望回报。合在一起，这四个对象构成 MDP：

$$
\textrm{MDP}: \quad (\mathcal{S}, \mathcal{A}, P, r).
$$
:eqlabel:`eq_mdp`

前三个要素描述环境。奖励描述任务，而设定任务的人选择它——奖励设计一节正着眼于此。有些论述会在此元组之外再加上下面定义的折扣因子，或允许奖励是随机的、依赖于下一状态的。此时我们的 $r(s, a)$ 扮演期望奖励的角色，且本章没有任何内容因这种更简单的形式而失去一般性。

## 回报、折扣与视野

智能体从由*起始状态分布*（start-state distribution）$\mu_0$ 抽出的状态 $s_0$ 出发，对这片湖而言该分布把全部质量放在格子 0 上。在每一步 $t$，智能体处于状态 $s_t$，采取动作 $a_t$，得到奖励 $r_t$，并移动到下一状态 $s_{t+1} \sim P(\cdot \mid s_t, a_t)$。这些量构成的序列是一条*轨迹*（trajectory），

$$\tau = (s_0, a_0, r_0, s_1, a_1, r_1, s_2, a_2, r_2, \ldots).$$

轨迹中的奖励 $r_t$ 是模拟器实际支付的那一份；期望奖励 $r(s_t, a_t)$ 则是它在给定 $s_t$ 和 $a_t$ 下的平均。

选择动作的规则称为*策略*（policy）；我们记 $\pi(a \mid s)$ 为它在状态 $s$ 选取动作 $a$ 的概率。最简单的策略是不管状态如何，都以概率 $1/4$ 选取四条指令中的每一条。我们从格子 0 将它运行一次，并打印每一步：

```{.python .input #mdp-return-discount-and-horizon}
%%tab pytorch, jax
rng = np.random.default_rng(8)
s, _ = env.reset(seed=8)
terminated = truncated = False
total, t = 0.0, 0
while not (terminated or truncated):
    a = int(rng.integers(4))
    s_next, r, terminated, truncated, _ = env.step(a)
    print(f"t={t:>2}  s={s:>2}  a={ARROWS[a]}  s'={s_next:>2}  r={r:.0f}")
    total, s, t = total + r, s_next, t + 1
print(f'terminated={terminated}, truncated={truncated}, total reward={total:.0f}')
```

这段记录展示了转移核的运作。在 $t=0$，智能体发出 *right* 指令却停在格子 0，因为冰面把它滑向了上方的墙。在 $t=2$，它发出 *left* 指令却*向下*滑到格子 4。在 $t=8$，它从格子 10 发出 *right* 指令，进入格子 11 处的冰窟窿，尝试以 `terminated=True` 结束。没有一步进入目标，所以每个奖励都是零。要为一条确实到达目标的轨迹计分，我们必须先决定一个较晚到来的奖励值多少。

### 折扣与有效视野

为什么不直接把奖励加起来？一条轨迹可以无限长。总是发出 *up* 指令的策略永远不会离开湖面的顶行：*up* 撞上墙，而它的两次侧滑沿顶行移动。若每一步都有正奖励，沿这样一条轨迹的和就会无界增长。而且现在的奖励通常也比以后同样的奖励更有价值。这两种考虑都指向一个*折扣因子*（discount factor）$0 \leq \gamma < 1$，它以 $\gamma^t$ 对第 $t$ 步的奖励加权。一条轨迹的*回报*（return）是折扣和

$$R(\tau) = r_0 + \gamma r_1 + \gamma^2 r_2 + \cdots = \sum_{t=0}^\infty \gamma^t r_t.$$
:eqlabel:`eq_mdp_discounted_return`

取 $\gamma = 0.95$ 时，一步之遥的奖励记 $0.95$，二十步之遥的奖励约记 $0.36$。目标是如此行动，使得回报在转移核、起始状态以及智能体自身选择的随机性之上平均起来尽可能大。我们最大化这个*期望回报*（expected return），因为它正是许多次相互独立的尝试平均能够收集到的量。对 $\gamma < 1$ 的有限 MDP，这个问题有确定的答案 :cite:`Puterman.1994`：存在一个同时在所有起始状态下都最优的策略，并且可以把它选成确定性的、与时间无关的——每个格子一条指令。所以最优策略不依赖于智能体从哪里开始，把起始状态分布集中在一个格子上不损失任何东西。

折扣还控制着智能体向前看多远。若每个奖励都满足 $|r_t| \leq r_{\max}$，折扣使回报保持有限，并给出回报中位于第 $k$ 步之后的部分的界：

$$
\begin{aligned}
|R(\tau)| &\leq \frac{r_{\max}}{1 - \gamma}, \\
\Big| \sum_{t \geq k} \gamma^t r_t \Big| &\leq \frac{\gamma^k \, r_{\max}}{1 - \gamma}.
\end{aligned}
$$

第一个界使目标有限。第二个界说明，第 $k$ 步之后的奖励至多能把回报移动其最大可能规模的 $\gamma^k$ 这么一个比例。这提示我们用步数来度量折扣的波及范围，即*有效视野*（effective horizon）$1/(1-\gamma)$。当 $\gamma$ 接近一时，$\gamma^{1/(1-\gamma)} \approx e^{-1}$，所以每过一个视野，权重大约降为原来的 $e$ 分之一。对一条恒定的奖励流，折扣权重的 95% 落在 $\log(0.05)/\log(\gamma)$ 步之内，约三个视野。下表列出四个折扣值对应的两个步数，以及目标奖励在平静冰面上六步最短路径末端得到的权重 $\gamma^5$：

```{.python .input #mdp-the-geometric-bound-and-the-effective-horizon}
%%tab pytorch, jax
print(f'{"gamma":>6} {"horizon 1/(1-gamma)":>20} {"t: gamma^t < 0.05":>18} '
      f'{"gamma^5":>8}')
for g in [0.5, 0.9, 0.95, 0.99]:
    t95 = int(np.ceil(np.log(0.05) / np.log(g)))
    print(f'{g:>6} {1 / (1 - g):>20.0f} {t95:>18} {g**5:>8.3f}')
```

在 $\gamma = 0.95$——本章通用的折扣值——下，视野是 20 步，95% 的权重落在 59 步之内，六步到达的目标价值 $\gamma^5 \approx 0.774$。在 $\gamma = 0.5$ 下，同样的目标只值约 $0.03$。:numref:`fig_rl_return_discount` 展示了这些量。折扣是任务的一部分，由任务设计者选择：小的 $\gamma$ 使智能体目光短浅，但练习 :exref:`ex_mdp-planning-discount` 表明它可以让基于不准确模型的规划更可靠。

![折扣定义了一个有效视野。(a) 距离 $t$ 步的奖励的权重 $\gamma^t$ 在 $\gamma = 0.5$ 时于 $t = 5$ 处、$\gamma = 0.9$ 时于 $t = 29$ 处、$\gamma = 0.95$ 时于 $t = 59$ 处、$\gamma = 0.99$ 时于 $t = 299$ 处跌破 $0.05$。(b) 对数轴上的视野 $1/(1-\gamma)$：$\gamma = 0.5$ 时两步，$\gamma = 0.95$ 时二十步，$\gamma = 0.99$ 时一百步。](../img/mdl-rl-return-discount.svg)
:label:`fig_rl_return_discount`

### 数组形式的模型

动态规划会反复读取转移核、奖励与折扣，而本章后面每个表格型小节都要用那些精确的计算来检验它学到的东西。Gymnasium 暴露的元组字典对此并不方便。我们希望 $P$ 是一个以 $(s, a, s')$ 为下标的数组、$r$ 是一个以 $(s, a)$ 为下标的数组，这样对下一状态取平均就变成一次矩阵乘法。`TabularMDP` 持有这三个对象，它的 `from_gym` 方法从模拟器的表构建数组：把通向同一下一状态的结果加起来，并对各结果的奖励取平均，从而得到期望奖励 $r(s, a)$。我们把该类保存进 `d2l` 库，因为本章每个表格型小节都会用到它：

```{.python .input #mdp-states-actions-and-the-transition-kernel-2}
%%tab pytorch, jax
class TabularMDP:  #@save
    """A finite MDP as dense arrays: P[s, a, s'] and r[s, a]."""
    def __init__(self, P, r, gamma):
        self.P, self.r, self.gamma = P, r, gamma
        self.num_states, self.num_actions = r.shape

    @classmethod
    def from_gym(cls, env, gamma):
        """Read the transition table Gymnasium exposes as env.unwrapped.P."""
        n_s, n_a = env.observation_space.n, env.action_space.n
        P, r = np.zeros((n_s, n_a, n_s)), np.zeros((n_s, n_a))
        for s, actions in env.unwrapped.P.items():
            for a, outcomes in actions.items():
                for p, s_next, reward, _ in outcomes:
                    P[s, a, s_next] += p      # several outcomes may share s'
                    r[s, a] += p * reward     # r(s,a) is the expected reward
        return cls(P, r, gamma)
```

我们取 $\gamma = 0.95$ 构建湖面的模型，并打印上面从模拟器读出的那条指令对应的行：

```{.python .input #mdp-states-actions-and-the-transition-kernel-3}
%%tab pytorch, jax
gamma = 0.95
mdp = TabularMDP.from_gym(env, gamma)
print(mdp.P[9, DOWN])
```

元组列表变成了一行十六个稠密的数：第 8、10、13 列为 $1/3$，其余为零。两项检查——每个数组各一项——确认这一构建。$P$ 的每一行必须和为一，而奖励必须仅在能进入目标的地方非零：

```{.python .input #mdp-states-actions-and-the-transition-kernel-4}
%%tab pytorch, jax
print(f'largest |row sum - 1|: {np.abs(mdp.P.sum(axis=-1) - 1).max():.1e}')
for s, a in np.argwhere(mdp.r > 0):
    print(f'r(s={s}, a={ARROWS[a]}) = {mdp.r[s, a]:.3f}')
```

$P$ 的每一行都和为一。奖励数组除格子 14 外全为零，那是唯一与目标相邻的冻结格子。在那里，*down*、*right* 和 *up* 各以 $1/3$ 的概率到达目标，因此期望奖励为 $1/3$，而 *left* 的三个结果中没有一个是目标。湖面只在进入目标的那一步支付奖励。

### 回合、终止与截断
:label:`subsec_mdp-termination`

结束这一过程的状态是*终止状态*（terminal state）；在湖面上，冰窟窿和目标都是终止状态。从起点运行到一个终止状态的过程是一个*回合*（episode）。模拟器在回合到达终止状态时停下，且必须被重置才能继续。Gymnasium 的表——以及 `TabularMDP`——把每个终止状态存成一个吸收状态，其动作以零奖励回到自身，这样 $P$ 的每一行都是一个分布。两种描述给出相同的回报，因为吸收状态不会再收集任何东西。

当每个回合都在有限步内结束时，并不需要折扣来保持回报有限，$\gamma = 1$ 是允许的：此时回报就是 $T$ 步回合各奖励的朴素和。在湖面上并非每个回合都会结束，因为总是 *up* 的策略会永远在顶行打转，但 $\gamma = 1$ 在这里仍然安全：奖励非负，且一条轨迹至多收集到一分。但一般来说这并不安全。若每步有 $+0.05$ 的奖励，同一个总是 *up* 的策略就会有无限的无折扣回报。因此永不结束的任务——例如控制一栋楼的供暖——使用 $\gamma < 1$。最大化每步的长期奖励是这类任务的另一种常见选择；本章不讨论它。

Gymnasium 区分回合停止的两种方式。`terminated=True` 表示过程进入了一个终止状态：不会再发生任何事情，继续下去的价值为零。`truncated=True` 表示记录停止了——通常是因为时间上限——而智能体正站在一个过程本可继续的状态里。`gym.make` 给 FrozenLake 设置了这样的上限：100 步之后回合以 `truncated=True` 结束，即使智能体站在冰面上、目标仍然可达。:numref:`fig_rl_termination` 展示了这两种情形。被截断的回合的奖励之和因此不是它的回报，因为截断之后的一切都被漏掉了。一个从最后状态估计继续价值的方法必须区别对待二者：终止之后价值为零，而截断之后价值是最后状态所值，即它的*价值*（value）$V(s)$——从 $s$ 起的期望回报，:numref:`sec_valueiter` 将给出精确定义。本章每个估计继续价值的方法都只在 `terminated` 时把它置为零。

![回合停止的两种方式。(a) 终止：回合进入冰窟窿 $s_8$，一个终止状态。此后一无所继，所以从它继续的价值 $V(s_8)$ 为零，最后一步的目标 $y_7$——从那一步起计的回报——只是最后的奖励 $r_7$。(b) 截断：100 步的时间上限在智能体站在冰面上时切断了记录，而过程本可继续。未被记录的未来价值 $V(s_{100})$，即从最后被记录的状态继续的价值，它不为零，所以从最后一步起回报的估计 $y_{99} = r_{99} + \gamma V(s_{100})$ 必须把它计入。](../img/mdl-rl-termination.svg)
:label:`fig_rl_termination`

## 状态的选取

转移核 $P(s' \mid s,a)$ 只以当前状态和动作为条件，此外别无他物。这就是*马尔可夫性质*（Markov property）：一旦知道当前状态，更早的历史对下一状态就再无补充。正是它使模型保持小巧。因为未来只取决于当前状态，身处一个状态有多好就可以用每个状态一个数来概括，无论当初经由哪条路径到达。在湖面上，这一性质由构造保证：模拟器从我们上面读出的行 `P[s][a]` 中采样下一个格子，并重新抽取每次侧滑。性质在一般情形下是否成立，取决于我们把什么称作状态。

### 状态增广

假设记录的状态 $s_t$ 是一辆车的位置，动作 $a_t$ 是它的加速度。下一位置还依赖当前速度，而仅凭当前位置无法得知。速度可以从前后两个位置推出来，所以下一位置依赖两个过去的位置，

$$s_{t+1} = f(s_t, a_t, s_{t-1}),$$

于是位置本身不是马尔可夫的。把状态定义为（位置，速度）这一对便解决了问题：牛顿动力学由当前这一对加上施加的加速度确定下一时刻的位置和速度。所以马尔可夫性质是我们如何表示状态的性质，而不仅是物理系统的性质。

这一构造称为*状态增广*（state augmentation）：把状态扩大到足以包含预测未来所需的东西。扩大后的状态可能很大，所需的信息可能未知、大到无法存储，或根本无法观测。作为任务一部分的时间上限是一个简单的例子：若允许 100 步，一个格子里的最优指令可能取决于还剩多少步，而把该计数加入状态就能恢复这一性质（练习 :exref:`ex_mdp-time-limits`）。

### 部分可观测

增广要求新增的变量是可观测的。打扑克的人看不到对手的牌。当智能体收到的观测 $o_t$ 只揭示状态的一部分时，这个问题就是*部分可观测*（partially observable）MDP。精确解法会追踪智能体的*信念*（belief），即给定迄今为止全部观测后隐藏状态的后验分布（练习 :exref:`ex_mdp-belief-states`）。实践中智能体用记忆来近似它。早期的 Atari 智能体把最近几帧叠起来，因为单帧只显示位置而不显示速度。当前的智能体携带一个循环状态，或对整段历史做注意力，就像语言模型对其上下文所做的那样。本章余下部分假设智能体观测到一个马尔可夫状态。

## 奖励设计

状态、动作与转移核描述环境；奖励描述任务，而设计者选择它。优化器会最大化写下的任何奖励，包括该奖励与设计者本意之间的任何偏差 :cite:`Krakovna.Uesato.Mikulik.ea.2020`。湖面用几行算术展示了这是如何发生的。

FrozenLake 的奖励是*稀疏*的：除进入目标的那一步外，每一步都是零。一个从未到达过目标的智能体见到的只有零，所以人们很容易想帮它一把。设 $\ell(s)$ 为从格子 $s$ 到目标的曼哈顿距离，即假设没有冰窟窿挡路时需要的步数，并每向目标靠近一步就支付 $0.3$ 的加分：

$$\tilde r(s, a, s') = r(s, a) + 0.3\, \mathbf{1}\big(\ell(s') < \ell(s)\big).$$

这个加分看似把智能体指向目标，但它可以在永不完成的情况下被反复收集。取底行上目标两侧的两个格子 13 和 14，其 $\ell$ 分别为 $2$ 和 $1$，并暂且假定冰面平静。从 14 到 13 的移动既不挣钱也不花钱，而折返的移动挣 $0.3$。从格子 14 进入目标会收集 $1.3$——奖励加加分——并结束回合。而改为一趟趟往返于 13 则每两步收集 $0.3$，永远如此，在 $\gamma = 0.95$ 下价值 $0.3\gamma/(1 - \gamma^2) \approx 2.9$。缺陷在于：这个加分为靠近支付，却对远离分文不取，于是围绕任何环路它都会累积出一个正数。:citet:`Randlov.Alstrom.1998` 在一个模拟自行车上遇到了同样的缺陷：它因朝目标前进得到奖励，结果学会了绕圈骑行。

无法在环路上被反复收集的加分，必须对每一步远离收取它为靠近返回所支付的等额费用。形如

$$\tilde r(s, a, s') = r(s, a) + \gamma \Phi(s') - \Phi(s),$$
:eqlabel:`eq_mdp_shaping`

的加分（其中 $\Phi: \mathcal{S} \to \mathbb{R}$ 称为*势函数*（potential））就具有这一性质。围绕一个回到起点的环路，差值 $\Phi(s') - \Phi(s)$ 相互抵消，所以除折扣的影响外，绕环一无所获。这一构造称为*基于势函数的塑形*（potential-based shaping）。取 $\Phi(s) = -0.3\,\ell(s)$，从 13 到 14 的移动获得 $0.315$，折返被收取 $0.27$。从格子 14 出发永远往返总共只收集 $0.3$，而进入目标仍收集 $1.3$：塑形后的奖励使目标恰好领先环路原奖励所支付的那一份。:numref:`fig_rl_potential_shaping` 把两种加分在这个环路上并排呈现。这样的加分仍然有用：势函数把目标的奖励摊到整条路线上，让学习者在首次到达目标之前很久就得到信号。

![平静冰面上目标 G 旁边格子 13 与 14 上的两种加分。每条箭头都标着它的移动所获得的塑形奖励。(a) 靠近加分朝目标的移动支付 $0.3$，折返不支付，所以从格子 14 出发永远往返价值 $2.9$，超过进入目标的 $1.3$。(b) 势函数 $\Phi = -0.3\,\ell$ 朝目标的移动支付 $0.315$，折返收取 $0.27$。往返现在只值 $0.3$，进入目标才是更好的选择。](../img/mdl-rl-potential-shaping.svg)
:label:`fig_rl_potential_shaping`

还剩一个条件：势函数在终止状态处必须为零。模拟器在终止状态处停下，所以那里非零的势函数会留下一个最终项，它取决于回合在哪个终止状态、何时结束。这样的项可能改变哪个行为最优。我们的 $\Phi = -0.3\,\ell$ 在目标处为零，但在冰窟窿处不为零，所以必须在那里把它置为零。靠近加分在湿滑冰面上对最优策略的影响将在 :numref:`sec_valueiter` 中计算，该节还证明势函数形式不改变最优策略。

## 两个特例

有两类 MDP 在本章反复出现，因为它们各自消去了湖面的一个困难。当只有一个状态时，每一轮就是选择一个动作并观测一个奖励，任何动作都不影响未来。这就是*多臂老虎机*（multi-armed bandit），得名于一排老虎机：玩家必须通过玩来发现它们的赔付率；它分离出了"该尝试哪些动作"这一问题，:numref:`sec_exploration` 将研究它。第二个特例保留了未来，却消去了转移的随机性，它描述的是一个正在写回答的语言模型。

### 作为 MDP 的文本生成

一个逐词元写出回答的语言模型以极简单的动力学满足这个 MDP。状态是提示连同迄今写下的词元，动作是下一个词元，转移以概率一把该词元追加到状态上。奖励只到来一次，即回答完成之时：一个称为*检查器*（verifier）的打分器把回答与已知答案比较，或者由一个学习得到的模型来打分。两个性质把这个 MDP 与湖面区分开来。转移是确定性的，所以所有随机性都来自策略。而且状态是整个前缀，所以任何状态都不会被访问两次，状态构成一棵以提示为根的树。

在确定性转移、只在最后有一个奖励、且没有重访的条件下，期望回报只取决于策略给每个完整回答的概率。把整个回答当作在提示处选择的一个动作，什么都不会丢失。此时 MDP 坍缩为一步：从提示分布 $\mu_0$ 中抽出的提示 $x$ 是状态；完整回答 $y$ 是动作；检查器的打分 $r(x, y)$ 是奖励。这就是为什么面向语言模型的方法可以对整个回答打分并更新。:numref:`sec_rl_sequences` 会回到词元层面的视角。

### 检查器任务

我们用一个规模小到可以精确计算、也是本章第二个贯穿性示例的实例，把一步视角具体化。它有四个算术提示和九个由所有提示共享的候选回答。当回答与提示的答案完全一致时，精确匹配检查器支付一分，否则为零。其中两个提示 `8*8` 和 `9*9` 没有正确的候选，所以任何策略在提示上的平均得分都无法超过 $0.5$。第九个候选 "one of 4, 12, 64 or 81" 一次性列出所有答案。精确匹配检查器会拒绝这个*对冲*（hedge），但一个接受任何包含答案的回答的宽松检查器会在每个提示上为它付分——这是奖励设计问题的另一种形式。

策略在这里扮演一个预训练语言模型。它是一张偏好表 $\theta$，每个提示一行、每个回答一列，经每行上的 softmax 转为概率，$\pi(y \mid x) \propto \exp \theta_{xy}$，就像 softmax 回归中那样。参考表 $\theta_{\textrm{ref}}$ 除对冲列为 $-4$ 外全为零。因此一个参考回答以各约 $1/8$ 的概率是八个普通候选之一，而以约 $0.2\%$ 的概率是对冲。类 `VerifierTask` 收拢了这些部件。它的方法 `verify(x, y)` 就是检查器，属性 `R` 以表的形式存放检查器的奖励，每个提示一行、每个回答一列。它的方法 `policy(theta)` 对偏好表的每一行施加 softmax。它的方法 `success(pi)` 是一次采样回答的期望得分，在四个提示上取平均：即这个一步 MDP 的期望回报，其中 $\mu_0$ 在提示上均匀分布。可选的 `reward` 参数可以改为在另一个检查器下为策略打分。训练会改变这张表；这里我们只为参考策略打分：

```{.python .input #mdp-the-degenerate-mdp-deterministic-transitions-terminal-reward}
%%tab pytorch, jax
class VerifierTask:  #@save
    """Four prompts, nine candidate responses shared by all of them, an
    exact-match verifier, and a reference policy that rarely hedges."""
    prompts = ['2+2', '3*4', '8*8', '9*9']
    answers = ['4', '12', '64', '81']
    resp = ['1', '3', '4', '7', '12', '19', '23', '35',
            'one of 4, 12, 64 or 81']          # the last one is the hedge

    def __init__(self):
        self.theta_ref = np.zeros((len(self.prompts), len(self.resp)))
        self.theta_ref[:, -1] = -4.0           # the reference rarely hedges
        self.pi_ref = self.policy(self.theta_ref)
        self.R = self.reward_table(self.verify)   # R[x, y] = r(x, y)

    def verify(self, x, y):
        """The verifier: reward 1 iff response y is prompt x's answer."""
        return float(self.resp[y] == self.answers[x])

    def reward_table(self, reward):
        """reward(x, y) for every prompt x (rows) and response y (columns)."""
        return np.array([[reward(x, y) for y in range(len(self.resp))]
                         for x in range(len(self.prompts))])

    @staticmethod
    def policy(theta):
        """pi(y | x): a softmax over each prompt's row of preferences."""
        z = np.exp(theta - theta.max(1, keepdims=True))
        return z / z.sum(1, keepdims=True)

    def success(self, pi, reward=None):
        """E r(x, y), y ~ pi(. | x), averaged over the prompts; r = verify
        unless another reward function is given."""
        R = self.R if reward is None else self.reward_table(reward)
        return (pi * R).sum(1).mean()

task = VerifierTask()
print(f'success of a response sampled from the reference: '
      f'{task.success(task.pi_ref):.3f}')
```

从参考策略中采样的一份回答以 $0.062$ 的概率通过检查器。在两个有答案的提示上，正确候选的概率约为 $1/8$，另外两个提示没有任何贡献，所以平均约为 $1/16$。在此任务上训练必须弥合 $0.062$ 与 $0.5$ 上限之间的差距。

现在我们可以把一个决策问题写下来：湖面是两个数组加一个折扣，检查器任务是一张得分表，而各自的回报由轨迹挣得。这类模型可以在任意状态和动作上查询，*基于模型*（model-based）的方法正利用这一点；*无模型*（model-free）方法只看到智能体自身经验产生的那些转移。在格子 9 处提出的问题仍然悬而未决。比较 *down* 与 *right* 需要每条指令可能通向的回报，而这取决于智能体在它下一步可能到达的每个格子里做什么。:numref:`sec_valueiter` 将一次算出所有格子的这些价值。

## 小结

马尔可夫决策过程把一个随时间行动的问题写作状态、动作、转移核和奖励 $(\mathcal{S}, \mathcal{A}, P, r)$，其假设是当前状态携带着过去中所有对未来重要的事情。智能体最大化期望折扣回报；折扣 $\gamma$ 使回报有限，并给出 $1/(1-\gamma)$ 步的有效视野，当 $\gamma$ 接近一时，每过一个视野权重大约降为原来的 $e$ 分之一。终止状态结束过程，而截断只是停止记录，所以继续的价值只在终止之后才为零。当显而易见的状态不是马尔可夫的时，若缺失的信息可以观测，对它做增广即可恢复该性质。奖励是一种设计选择：能围绕环路被反复收集的加分会改变智能体的行为，而基于势函数的加分则无法如此被收集。FrozenLake 与四提示检查器任务——一个坍缩为一步的词元 MDP——是本章贯穿始终的运行示例。

## 练习

1. **状态必须包含什么。** 在下面每个系统中，显而易见的状态
   都不是马尔可夫的。指出恢复马尔可夫性质所需的最小增补，
   并说明智能体能否观测到它。
    1. 一个送货机器人，其状态是它的位置，而每次移动都会消耗
       电量，消耗量取决于地形和它携带的负载，电量耗尽时
       机器人停止工作。
    1. 一个推荐系统，其状态是用户画像，而用户对一个主题的兴趣
       会随着该主题近期推荐次数的增多而下降。
    1. 一个国际象棋程序，其状态是棋盘上棋子的排布，而当同一个
       局面第三次出现，或双方各走五十步而没有任何吃子或兵的
       移动时，对局即以和棋结束。

   在这三个系统中，哪几个的增补会随回合长度的增长而增长，
   在那里又是什么使它保持有界？
   :exlabel:`ex_mdp-state-must-contain`

1. [code] **由转移核得到回合。** 本节的示例轨迹 $\tau$ 用
   `rng.integers(4)` 均匀随机地抽取每个动作。在此策略 $\pi$ 下，
   下一状态的分布为

   $$P_\pi(s' \mid s) = \frac{1}{4} \sum_{a \in \mathcal{A}} P(s' \mid s, a),$$

   即 `mdp.P.mean(axis=1)`。
    1. `from_gym` 用 `+=` 累加概率，因为 Gymnasium 中同一个状态-动作
       对的多个结果可能通向同一个下一状态。找出每一个发生这种情况的
       状态-动作对，并根据 :numref:`fig_rl_gridworld` 解释为什么是这些对
       而非其他。如果填充 `P` 的那行改用 `=` 赋值，`mdp.P` 的哪些行将
       不再和为一，它们又会和为多少？
    1. 设 $d^\pi_t$ 为 $s_t$ 的分布，从 $d^\pi_0 = \mu_0$——状态 0 上的
       点质量——出发，使得
       $d^\pi_{t+1}(s') = \sum_{s} d^\pi_t(s) P_\pi(s' \mid s)$。对
       $t \leq 30$ 画出智能体已到达目标的概率、已掉入冰窟窿的概率，
       以及它的回合仍在进行的概率。当 $t \to \infty$ 时这些量的
       极限是什么？
    1. 不计 `env` 的时间上限，证明平均回合长度等于
       $\sum_{t \geq 0} \Pr(s_t \textrm{ is not terminal})$。用随机策略
       运行 `env` 的 10,000 个回合，把到达目标的回合比例与平均回合
       长度同 $d^\pi_t$ 预测的值比较。`env` 的 100 步上限以低于
       $10^{-8}$ 的概率结束一个随机回合，所以不影响这一比较。
   :exlabel:`ex_mdp-kernel-predicts-episodes`

1. **期望奖励。** Gymnasium 把奖励附着在转移上：进入目标支付
   一分。`from_gym` 把这个奖励 $\rho(s, a, s')$ 替换为它的期望
   $r(s, a) = \sum_{s'} P(s' \mid s, a)\, \rho(s, a, s')$。
    1. 证明对每个策略和每个起始状态，无论第 $t$ 步支付
       $\rho(s_t, a_t, s_{t+1})$ 还是 $r(s_t, a_t)$，期望折扣回报都
       相同。把论证推广到奖励在 $(s, a)$ 的每次访问时独立于其他一切、
       从均值为 $r(s, a)$ 的分布中抽取的情形。
    1. 在 $r(s, a)$ 的约定下，哪些 FrozenLake 回合有正回报？对本节的
       均匀随机策略，从 10,000 个回合估计在两种约定下回报为正的
       概率。模型 :eqref:`eq_mdp` 由此确定了回报的哪些性质，
       又没有确定哪些？
   :exlabel:`ex_mdp-expected-rewards`

1. **作为终止的折扣。** 折扣回报
   :eqref:`eq_mdp_discounted_return` 以 $\gamma^t$ 为第 $t$ 步的
   奖励加权。
    1. 本节指出折扣权重的 95% 位于
       $\log(0.05) / \log(\gamma)$ 步之内，并称之为约三个有效视野。
       证明对每个比例 $p \in (0, 1)$

        $$\frac{\ln(1/p)}{\ln(1/\gamma)} \leq \frac{\ln(1/p)}{1 - \gamma},$$

       并且当 $\gamma \to 1$ 时两侧之比趋于 1。用这个不等式解释
       :numref:`fig_rl_return_discount` 中 $\gamma = 0.5$、$0.9$ 和
       $0.99$ 处的步数。
    1. 修改一个 MDP，使每次奖励之后过程以概率 $1 - \gamma$ 移入一个
       零奖励的吸收状态，否则按 $P$ 移动。证明每个策略在修改后的
       过程中的期望无折扣回报等于它在原过程中的期望折扣回报，且收集
       到的奖励数的期望为 $1 / (1 - \gamma)$。按这些术语解读
       `TabularMDP` 的数组：$\gamma P$ 的行和意味着什么？
   :exlabel:`ex_mdp-discount-as-termination`

1. **时间上限。** `gym.make` 给 FrozenLake 包了一个时间上限：
   100 步之后回合以
   `truncated=True` 结束（:numref:`subsec_mdp-termination`）。
   假定这个上限是任务的一部分：目标是在 100 步内进入目标的
   概率。把上限的结束建模为移入一个吸收状态。证明下一状态的
   分布于是依赖于剩余步数 $h$，因而单靠位置不是马尔可夫状态，
   而这一对 $(s, h)$ 是 :cite:`Pardo.Tavakoli.Levdik.ea.2018`。
   为什么一个位置处的最优动作可能依赖于 $h$？
   :exlabel:`ex_mdp-time-limits`

1. **没有后果的动作。** 多臂老虎机只有一个状态，所以任何动作都
   无法影响未来。
    1. 更一般地，假设转移核不依赖动作，即对所有 $a$ 有
       $P(s' \mid s, a) = P(s' \mid s)$。证明对每个 $\gamma$，在每个
       状态都选取 $\arg\max_a r(s, a)$ 中动作的策略，从每个起始状态
       起都最大化期望折扣回报。
    1. 构造一个两状态两动作的 MDP，使得这个贪心策略对小 $\gamma$
       最优而对大 $\gamma$ 不是，并求出最优动作发生改变时的
       $\gamma$ 值。

1. **信念状态。** ● 在一个部分可观测 MDP 中，智能体收到的是以
   概率 $O(o_t \mid s_t)$ 抽出的观测 $o_t$，而不是状态 $s_t$。它的
   *信念*（belief）
   $\beta_t(s) = \Pr(s_t = s \mid o_0, a_0, \ldots, a_{t-1}, o_t)$ 是
   给定迄今为止全部观测后隐藏状态的后验
   :cite:`Kaelbling.Littman.Cassandra.1998`。
    1. 利用隐藏状态的马尔可夫性质，推导更新

        $$\beta_{t+1}(s') \propto O(o_{t+1} \mid s') \sum_{s \in \mathcal{S}} P(s' \mid s, a_t)\, \beta_t(s).$$

    1. 证明信念是一个马尔可夫状态：给定 $\beta_t$ 和 $a_t$，
       $\beta_{t+1}$ 的分布与期望奖励都不依赖更早的观测。由此得到的
       在信念之上的 MDP 的状态空间与转移核是什么？
    1. 在一个改编自 :citet:`Bakker.2001` 的 T 形迷宫中，智能体在起点
       观测到一个线索，以各 $1/2$ 的概率为 *left* 或 *right*，然后
       每步移动一格穿过 $N$ 个产生完全相同观测的走廊格子，最后到达
       一个岔路口。在那里朝线索方向转向得到奖励一分，背向转向得
       零分。证明一个只依据最近 $k$ 个观测行动的策略至多以 $1/2$ 的
       概率成功，除非 $k \geq N + 2$。岔路口处的信念是什么？多少
       记忆足以最优行动？为什么堆叠几帧对 Pong 有效，在这里却
       不行？
   :exlabel:`ex_mdp-belief-states`

1. [extended] **规划视野与模型误差。** ●● 目标的折扣 $\gamma$
   由任务固定，但规划者可以用一个更小的*规划折扣*（planning
   discount）$\gamma'$ 来计算它的策略。
   :citet:`Jiang.Kulesza.Singh.ea.2015` 发现当模型从数据估计时，
   $\gamma' < \gamma$ 可能给出比 $\gamma' = \gamma$ 更好的策略。设
   $V^\pi_\gamma(s)$ 为在策略 $\pi$ 与折扣 $\gamma$ 下从 $s$ 出发的
   期望折扣回报。(b) 部分用到 :numref:`sec_valueiter` 的价值迭代与
   精确策略评估（`d2l.value_iteration` 与 `TabularMDP.policy_value`）。
    1. 设奖励位于 $[0, r_{\max}]$ 且 $\gamma' \leq \gamma$。证明对每个
       策略 $\pi$ 和状态 $s$

        $$0 \leq V^\pi_\gamma(s) - V^\pi_{\gamma'}(s) \leq \frac{(\gamma - \gamma')\, r_{\max}}{(1 - \gamma)(1 - \gamma')},$$

       并由此得出：在真实模型上，对
       $\gamma'$ 最优的策略在 $\gamma$ 下的损失至多就是这个量。
    1. 用 `TabularMDP` 在小规模上重现他们的实验。随机抽取 100
       个含 10 个状态、2 个动作的 MDP：对每一对状态-动作，
       无放回地均匀选出 5 个下一状态，为它们赋予
       从 $[0, 1]$ 上均匀抽取的权重，随后归一化；每个 $r(s, a)$ 也从
       $[0, 1]$ 上均匀抽取。对每个 MDP 和每个
       $n \in \{2, 5, 10, 20\}$，构建 20 个估计核 $\hat P$，每个由每对采样的 $n$
       个下一状态估计得到，保留真实的 $r$。计算
       每个估计模型对
       $\gamma' \in \{0, 0.1, \ldots, 0.9, 0.99\}$ 的最优策略，在真实
       模型上以 $\gamma = 0.99$ 评估它，并把损失
       $V^*_\gamma(s) - V^\pi_\gamma(s)$ 在状态、核与 MDP 上取平均，
       其中 $V^*_\gamma$ 是真实模型的最优策略的价值。
       价值迭代大约需要 $\log(10^{-8})/\log\gamma'$
       次扫描，在 $\gamma' = 0.99$ 时约 2,000 次，更小的值远少于它；
       按这样的安排，实验只需几分钟的 CPU 时间。画出
       损失随 $\gamma'$ 变化的曲线，对每个 $n$。
    1. 哪个 $\gamma'$ 使每个 $n$ 的损失最小，它又如何随
       $n$ 变化？用两种损失来源解释曲线的形状：本问题中
       已有界的视野偏差，以及 $\hat P$ 的误差，
       并说明两者之中哪一个随 $\gamma'$ 增长。
   :exlabel:`ex_mdp-planning-discount`

[Discussions](https://d2l.discourse.group/t/36794)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §14.1]{.kicker}

马尔可夫决策过程<br>**状态、动作、转移核与奖励 · 折扣回报与视野 · 终止与截断 · 状态增广 · 基于势函数的塑形 · 检查器任务**
:::
:::

::: {.slide title="在不确定性下行动：格子 9 的两难"}
[动机与心智模型]{.kicker}

在能够随时间优化决策之前，我们必须写明智能体知道什么、能命令什么，以及随机转移如何展开：

::: {.cols .vc}
::: {.col}
- **湿滑的 4×4 网格：** 智能体从格子 0（`S`）出发，寻找格子 15 处的目标（`G`，奖励 $+1$），同时避开四个终止冰窟窿（`H`）。
- **随机转移：** 任何指令以 $1/3$ 的概率朝预期方向移动，并以 $1/3$ 的概率朝两个垂直方向之一移动。
- **格子 9 处的权衡：** *left*、*right* 与 *up* 各有 $1/3$ 的概率滑进格子 5 处的冰窟窿；只有 *down* 能避开冰窟窿，代价是三分之二的概率朝侧面滑动。
:::

::: {.col .fig}
![](../img/mdl-rl-gridworld.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="马尔可夫决策过程元组"}
[数学表述]{.kicker}

::: {.cols .vc}
::: {.col}
$$\textrm{MDP}: \quad (\mathcal{S}, \mathcal{A}, P, r)$$

- **状态 $\mathcal{S}$ 与动作 $\mathcal{A}$：** 在 FrozenLake 上，$|\mathcal{S}| = 16$ 是格子编号，$|\mathcal{A}| = 4$ 是方向指令。
- **转移核 $P(s' \mid s, a)$：** 落点的条件概率，满足 $\sum_{s'} P(s' \mid s, a) = 1$。
- **期望奖励 $r(s, a)$：** 即时奖励在落点状态上的平均，$r(s, a) = \sum_{s'} P(s' \mid s, a)\,\rho(s, a, s')$。
:::

::: {.col .fig}
@fig:ch14-rl-mdp-tuple
:::
:::
:::

::: {.slide title="从 Gymnasium 读取转移核"}
[模拟器表示]{.kicker}

Gymnasium 把表格型转移核暴露为一个嵌套字典 `env.unwrapped.P[s][a]`，其中每一项都是 `(probability, next_state, reward, terminated)` 元组：

@mdp-states-actions-and-the-transition-kernel-1

::: {.d2l-note}
从状态 9 发出 *down* 指令（`1`）会分叉成三个等可能的结果（格子 8、13 和 10），每个结果的概率都是 $1/3$，即时奖励都是 $0.0$。
:::
:::

::: {.slide title="把 MDP 向量化为稠密张量"}
[数组表示]{.kicker}

::: {.cols .vc}
::: {.col}
- **稠密张量打包：** `TabularMDP.from_gym` 把 `P[s, a, s']` 打包成形状 `(16, 4, 16)`，把 `r[s, a]` 打包成形状 `(16, 4)`，以便做矩阵回溯。
- **撞墙回弹的累加：** 多次侧滑落在同一个边界格子上时，通过 `P[s, a, s_next] += p` 累加。

@mdp-states-actions-and-the-transition-kernel-3
:::

::: {.col .fig}
@fig:ch14-rl-tensor-kernel
:::
:::
:::

::: {.slide title="验证转移核归一化与稀疏奖励"}
[模型健全性检查]{.kicker}

两项不变量确证了这一数组构建：每个 $(s, a)$ 切片（取 `P` 的最后一个轴）之和为 $1$，且 `r[s, a]` 仅在一步之内能进入目标格子 15 的地方非零：

@!mdp-states-actions-and-the-transition-kernel-4

- **边界反射：** 在角落的格子里，朝墙发出的指令连同它的一次侧滑会双双撞墙，于是 $2/3$ 的概率留在当前格子。
- **格子 14 处的期望奖励：** 从格子 14 发出 *down*、*right* 或 *up* 指令，都以 $1/3$ 的概率进入目标格子 15，期望奖励因此为 $r(14, a) = 1/3$，而 *left* 永远到不了目标。
:::

::: {.slide title="轨迹、策略与采样推演"}
[智能体-环境交互]{.kicker}

随机策略 $\pi(a \mid s)$ 定义每个状态上的动作概率，生成一条随机轨迹 $\tau = (s_0, a_0, r_0, s_1, a_1, r_1, \ldots)$：

@!mdp-return-discount-and-horizon

- **实际发生的转移与期望转移：** 在 $t=0$，*right* 指令滑向上方的墙，把智能体留在 $s'=0$；在 $t=8$，智能体进入格子 11 处的冰窟窿（`terminated=True`）。
:::

::: {.slide title="折扣回报与几何尾界"}
[优化目标]{.kicker}

::: {.cols .vc}
::: {.col}
$$R(\tau) = \sum_{t=0}^{\infty} \gamma^t r_t, \qquad \Big|\sum_{t \geq k} \gamma^t r_t\Big| \leq \frac{\gamma^k\,r_{\max}}{1 - \gamma}$$

- **有限的目标：** 只要 $|r_t| \leq r_{\max}$ 且 $\gamma \in [0, 1)$，无穷和就收敛，其第 $k$ 步之后的部分按 $\gamma^k$ 缩小。
- **对所有起始状态统一最优的策略：** 每个 $\gamma < 1$ 的有限 MDP 都存在一个确定性的平稳策略 $\pi^*(s)$，它在所有起始状态下都最优。
:::

::: {.col .fig}
@fig:ch14-rl-geometric-tail
:::
:::
:::

::: {.slide title="有效的规划视野"}
[折扣向前看多远]{.kicker}

折扣因子设定一个 $H_{\textrm{eff}} = 1/(1 - \gamma)$ 步的有效视野，在此范围内奖励仍占有可观的权重：

::: {.cols .vc}
::: {.col}
- **指数衰减尺度：** 当 $\gamma$ 接近 $1$ 时，每过一个有效视野，权重大约乘以 $\gamma^{1/(1-\gamma)} \approx e^{-1} \approx 0.368$。
- **95% 的权重窗口：** 对一条恒定的奖励流，全部折扣权重的 $95\%$ 落在 $\lceil\ln(0.05)/\ln\gamma\rceil \approx 3\,H_{\textrm{eff}}$ 步之内。
- **本章基准（$\gamma = 0.95$）：** 有效视野为 20 步，$95\%$ 的权重落在 59 步之内。
:::

::: {.col .fig}
![](../img/mdl-rl-return-discount.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="不同折扣因子下的视野衰减"}
[数值比较]{.kicker}

比较四个折扣因子，可以看出 $\gamma$ 对平静冰面上六步最短路径（其目标奖励在第 $t = 5$ 处到来）的定价有多强：

@!mdp-the-geometric-bound-and-the-effective-horizon

::: {.d2l-note}
目光短浅的折扣（$\gamma = 0.5$）只把六步之遥的目标估值为 $\gamma^5 = 0.031$，而 $\gamma = 0.95$ 估值为 $0.774$；更小的 $\gamma$ 以牺牲长远最优性换取规划对模型误差更低的敏感度。
:::
:::

::: {.slide title="真正的终止与时间上限截断"}
[回合边界处的系统陷阱]{.kicker}

Gymnasium 区分回合的物理结束（`terminated=True`）与人造的时钟切断（100 步时的 `truncated=True`）：

::: {.cols .vc}
::: {.col}
- **终止（$s_8 \in \textrm{Holes}$）：** 环境过程真正结束了；从 $s_8$ 起的未来回报为 $V(s_8) = 0$，所以最后的目标是 $y_7 = r_7$。
- **截断（$t = 100$ 时的切断）：** 记录停在安全的冰面上；未被记录的后续价值为 $V(s_{100}) \neq 0$，因此需要 $y_{99} = r_{99} + \gamma V(s_{100})$。
:::

::: {.col .fig}
![](../img/mdl-rl-termination.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="吸收型终止状态与无折扣任务"}
[边界约定]{.kicker}

一致地表示终止状态，能使矩阵方程与有限视野的推演保持对齐：

- **吸收状态约定：** `TabularMDP` 把每个冰窟窿和目标都建模为自环（$P(s \mid s, a) = 1$），并令 $r(s, a) = 0$，从而保证 $P$ 的每一行之和都为 $1$，同时不改变轨迹的回报。
- **$\gamma = 1$ 何时有定义：** 若每个策略都在有限步内终止，或奖励非负且每条轨迹收集的总量有界（FrozenLake 每个回合至多支付 $1$），无折扣回报仍然有限。
- **$\gamma = 1$ 何时发散：** 加上每步 $+0.05$ 的存活加分后，那个总选 *up*、沿环路打转的策略会收集到无限的无折扣回报，这迫使持续型任务使用 $\gamma < 1$。
:::

::: {.slide title="马尔可夫性质与状态增广"}
[设计状态表示]{.kicker}

::: {.cols .vc}
::: {.col}
$$s_{t+1} = f(s_t, a_t, s_{t-1}) \implies \tilde{s}_t = (p_t, v_t)^\top$$

- **为什么单靠位置不行：** 对由加速度 $a_t$ 驱动的车辆，下一位置 $p_{t+1}$ 依赖速度 $v_t \propto p_t - p_{t-1}$。
- **状态增广：** 把状态扩大到 $\tilde{s}_t = (p_t, v_t)^\top$（或追加剩余时间 $H - t$）即可恢复一阶马尔可夫核。
:::

::: {.col .fig}
@fig:ch14-rl-state-augmentation
:::
:::
:::

::: {.slide title="部分可观测性、信念状态与记忆"}
[当完整状态不可见]{.kicker}

::: {.cols .vc}
::: {.col}
- **精确的贝叶斯信念状态：** 追踪 $\beta_t(s) = \Pr(s_t = s \mid o_{0:t}, a_{0:t-1})$，即可依贝叶斯法则恢复一个连续的马尔可夫状态。
- **控制中的帧堆叠：** 把最近 4 帧视频叠起来，滤波器就能用有限差分推出速度。
- **循环状态与注意力上下文：** 现代智能体与大型语言模型对轨迹前缀 $(o_0, a_0, \ldots, o_t)$ 做注意力。
:::

::: {.col .fig .big}
@fig:ch14-rl-pomdp-belief
:::
:::
:::

::: {.slide title="奖励黑客：可绕圈收集的进展加分"}
[奖励设计陷阱]{.kicker}

由于 FrozenLake 的终止奖励是稀疏的，假设我们为每一步缩短到目标曼哈顿距离的移动加上 $+0.3$，其中该距离记作 $\ell(s)$：

$$\tilde{r}(s, a, s') = r(s, a) + 0.3\,\mathbf{1}\big(\ell(s') < \ell(s)\big)$$

- **单向激励的缺陷：** 这个加分对靠近的移动支付 $+0.3$（格子 $13 \to 14$，$\ell$ 从 $2$ 降到 $1$），却对远离的移动收取 $0$（$14 \to 13$）。
- **兜圈胜过完成：** 在平静冰面上取 $\gamma = 0.95$，从格子 14 进入目标只能挣一次 $1 + 0.3 = 1.3$，而在 $14 \leftrightarrow 13$ 之间永远往返则每两步挣 $0.3$：
  $$R_{\textrm{loop}} = 0.3\big(\gamma + \gamma^3 + \gamma^5 + \cdots\big) = \frac{0.3\,\gamma}{1 - \gamma^2} \approx 2.92 > 1.30$$
:::

::: {.slide title="基于势函数的奖励塑形不变性"}
[安全的稠密奖励]{.kicker}

::: {.cols .vc}
::: {.col}
$$\tilde{r}(s, a, s') = r(s, a) + \gamma\Phi(s') - \Phi(s)$$

- **裂项求和（Ng 等，1999）：** 取 $\Phi(s) = -0.3\,\ell(s)$，移动 $13 \to 14$ 支付 $+0.315$，而退回 $14 \to 13$ 收取 $-0.270$。
- **最优策略的保持：** 永远往返至多净得 $-\Phi(14) = +0.3$，目标（$1.3$）仍领先 $+1.0$。
- **边界条件：** 在所有终止状态处强制 $\Phi(s_{\textrm{term}}) = 0$。
:::

::: {.col .fig}
@fig:ch14-rl-potential-shaping
:::
:::
:::

::: {.slide title="作为坍缩的一步 MDP 的语言生成"}
[从词元树到上下文老虎机]{.kicker}

带终端答案检查器的自回归语言生成在两个结构方面简化了一般 MDP：

- **词元层面的树形 MDP：** 状态 $s_t = (x, y_{<t})$ 是提示加上前缀词元，动作 $a_t = y_t$ 是下一个词元，转移以概率一把 $y_t$ 追加到状态上，检查器只对完成的回答打分。
- **坍缩为一步：** 由于转移是确定性的、奖励只在终止时到来、且前缀从不重复，期望回报只取决于序列概率 $\pi_\theta(y \mid x)$。
- **与上下文老虎机等价：** 提示 $x \sim \mu_0$ 是起始状态，完整回答 $y$ 是一个宏动作，检查器的打分 $r(x, y) \in \{0, 1\}$ 是即时奖励。
:::

::: {.slide title="检查器任务：参考策略与上限"}
[第二个贯穿基准]{.kicker}

`VerifierTask` 把 4 个算术提示与 9 个由所有提示共享的候选回答（8 个数，加上对冲回答 *"one of 4, 12, 64 or 81"*）配对，在表格型 softmax 策略 $\pi(y \mid x) \propto \exp(\theta_{x,y})$ 下使用：

@!mdp-the-degenerate-mdp-deterministic-transitions-terminal-reward

- **参考策略为何得 $0.062$：** 当 $\theta_{\textrm{ref}} = 0$ 落在 8 个数上、$-4$ 落在对冲上时，参考策略给正确答案 $\approx 1/8$（在 `2+2` 和 `3*4` 上），给 $0$（在无解的 `8*8` 和 `9*9` 上），平均 $\approx 1/16 = 0.062$，而上限为 $0.500$。
:::

::: {.slide title="概念检查：MDP 结构与奖励设计"}
[检验你的理解]{.kicker}

检验你对 MDP 建模、截断与奖励塑形的掌握：

1. **马尔可夫状态的设计：** 为什么 Pong 的单帧画面不是马尔可夫状态，什么样的最小状态增广能恢复马尔可夫性质？
2. **终止与截断：** 若 100 步的时间上限在智能体站在格子 14 时截断一个回合，为什么把继续价值置为零（`done = terminated or truncated`）是一个 bug？
3. **势函数的边界条件：** 在 $\Phi(s) = -0.3\,\ell(s)$ 下，为什么在运行回合模拟之前必须覆写四个冰窟窿处的 $\Phi(s) = 0$？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 单帧只显示球的位置而不显示速度（方向与速率）；叠起 2 个连续帧就能用有限差分得到速度，从而恢复马尔可夫性。
2. 格子 14 与目标相邻，其继续价值为正，$V(14) > 0$；在截断时把它置零，会错误地教导学习器：第 100 步到达的格子 14 是一文不值的死路。
3. 若不设置 $\Phi(\textrm{hole}) = 0$，停在冰窟窿处就会留下一个终止项 $\gamma^T\Phi(s_T) = -0.3\gamma^T\ell(s_T) < 0$，它随冰窟窿的位置与掉入时刻而变，会扭曲最优策略。
:::
:::

::: {.slide title="小结：马尔可夫决策过程"}
[关键要点]{.kicker}

| 概念 | 数学形式 | 作用与实践要点 |
|:--|:--|:--|
| **MDP 元组** | $(\mathcal{S}, \mathcal{A}, P, r)$ | 编码状态/动作集合、转移核 $P(s' \mid s, a)$ 与期望奖励 $r(s, a)$ |
| **折扣回报** | $R(\tau) = \sum_{t=0}^{\infty} \gamma^t r_t$ | 用 $r_{\max}/(1-\gamma)$ 界定无限视野回报，并设定视野 $1/(1-\gamma)$ |
| **终止与切断** | $y_{T-1} = r_{T-1} + \gamma(1 - \textrm{term})V(s_T)$ | 只在真正的物理终止时把继续价值置零，绝不在时钟截断时置零 |
| **马尔可夫状态** | $P(s_{t+1} \mid s_t, a_t, s_{<t}) = P(s_{t+1} \mid s_t, a_t)$ | 通过把速度、剩余时间或历史上下文增广进状态来保证 |
| **势函数塑形** | $\tilde{r} = r + \gamma\Phi(s') - \Phi(s)$, $\Phi(\textrm{term}) = 0$ | 围绕环路裂项相消，使稠密的进展信号从不改变最优策略 |
| **检查器任务** | $x \sim \mu_0,\; y \sim \pi_\theta(\cdot \mid x),\; r(x, y)$ | 把确定性转移的 LLM 生成坍缩为一步上下文老虎机 |
:::

