# KL 正则化的策略优化
:label:`sec_regularized`

:numref:`chap_reinforcement_learning` 中的每种方法以及本章到目前为止的方法都假定有人已经写下了奖励。对结冰湖面或小车倒立摆来说这很容易：到达目标、让杆保持竖直。但对人们关心的大多数任务而言却并非如此。没有人能写出一个公式来为一段有帮助的回答、一次安全的变道或一篇可读的证明打分。然而，人们可以看两次尝试并说出更偏好哪一次，而奖励可以从这类比较中拟合出来。最早一批被广泛使用的聊天模型正是这样学会有用的：先根据人类比较拟合一个奖励模型，再针对它训练一个策略 :cite:`Christiano.Leike.Brown.ea.2017,ouyang2022training`。

拟合得到的奖励引出了一个手写奖励从未引出过的问题。模型只在其比较数据提供信息的地方才准确，其余处它在猜测，而优化器却处处搜索。如果优化器找到了比较从未覆盖、而拟合奖励恰好很高的一个区域，它就会去那里，真实质量随之下降。实践最终确定的补救办法，是让策略为偏离生成那些比较的策略付出代价，即对与该参考策略的 KL 散度施加惩罚。:numref:`sec_ppo` 的信任域限制的是每次更新离上一个策略有多远；这个惩罚则成为目标函数的一部分，因此它改变的是答案本身，而不只是通往答案的路径，并且答案具有闭式形式：由奖励的指数重新加权的参考分布。

我们先构建一个真实奖励已知的网格世界（gridworld），从比较中拟合一个奖励，并观察优化器如何利用它的空隙。然后我们求解单次决策下的带惩罚问题，把解推广到多步，并追踪当策略逐渐远离其参考策略时，真实质量如何先升后降。

```{.python .input #regularized-regularized-policy-optimization}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #regularized-regularized-policy-optimization}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 从比较中学习奖励

要看清哪里会出问题，我们需要一个真实奖励已知的任务，这样既可以把真实奖励对学习者隐藏起来，又能给结果打分。一个小型网格世界正好提供了这样一个任务。

### 网格世界及其参考策略

世界是一个确定性移动的 $4 \times 4$ 网格，如 :numref:`fig_rl_reward_gridworld` 所示。一局从左上角的格子开始，当进入右下角的目标格时结束，进入目标格得到 $+1$。其余每步移动花费 $0.04$，而进入第二行中并排的两个危险格之一——即*危险通道*（hazard lane）——的移动花费 $1.5$。真实奖励 $r^*(s, a)$ 是在状态 $s$ 下执行动作 $a$ 所进入格子的报酬。格子按行编号，因此起点是状态 $0$，危险格是状态 $5$ 和 $6$，目标是状态 $15$。动作 $0$ 到 $3$ 分别向左、下、右、上移动，撞墙的移动使智能体原地不动。

![本节的网格世界。(a) 一局从状态 0（S）开始，终于目标、状态 15（G，$+1$）；进入危险格 5 或 6 的移动花费 $1.5$，其余每次移动花费 $0.04$。每个格子显示它在 1,000 条参考轨迹中的多少条里被访问过。(b) 每个状态-动作对的支撑：每个格子被分成四个三角形，对应左、下、右、上四个方向的移动，按包含该对的轨迹数量（对数尺度）着色；叉号标记从未出现的对，进入危险通道的八个移动被描了边。](../img/mdl-rl-reward-gridworld.svg)
:label:`fig_rl_reward_gridworld`

比较将从一条固定策略的轨迹中收集，这条策略就是*参考策略*（reference policy）$\pi_{\textrm{ref}}$。我们让它有能力但犹豫不决：即最优动作值在温度 $0.25$ 下的 softmax，$\pi_{\textrm{ref}}(a \mid s) \propto e^{Q^*(s, a)/0.25}$。在起点，朝目标的两个动作有 $Q^* = 0.59$，撞墙的两个动作有 $0.52$，因此参考策略以 $0.28$ 的概率采取每个好动作、以 $0.22$ 的概率采取每个浪费的动作。进入危险区的动作比其他选择差约 $1.5$，softmax 把这一点变成约 $e^{-6}$ 的概率，因此参考策略很少去那里。这个单元构建数组 $P[s, a, s']$ 和 $r^*[s, a]$，作为 `d2l.TabularMDP`（:numref:`sec_mdp`），通过运行 `d2l.value_iteration` 并再应用一次 `backup`（:numref:`sec_valueiter`）来计算 $Q^*$，并形成参考策略：

```{.python .input #regularized-preferences-and-bradley-terry-1}
%%tab pytorch, jax
gamma = 0.95                                   # a 4 x 4 gridworld
P = np.zeros((16, 4, 16))
for s, a in np.ndindex(16, 4):
    x, y = s % 4, s // 4
    dx, dy = [(-1, 0), (0, 1), (1, 0), (0, -1)][a]   # left, down, right, up
    P[s, a, min(3, max(0, y + dy)) * 4 + min(3, max(0, x + dx))] = 1.0
P[15], P[15, :, 15] = 0.0, 1.0                 # the goal absorbs
bonus = np.full(16, -0.04)                     # every step costs a little
bonus[[5, 6]], bonus[15] = -1.5, 1.0           # a hazard lane; the goal pays
r_true = np.einsum('sat,t->sa', P, bonus)      # r*(s, a): the entered bonus
r_true[15] = 0.0
mdp = d2l.TabularMDP(P, r_true, gamma)
Q_true = mdp.backup(d2l.value_iteration(mdp, 200)[-1])
pi_ref = np.exp(Q_true / 0.25)                 # competent but hedging
pi_ref /= pi_ref.sum(1, keepdims=True)
```

### 偏好与 Bradley-Terry 模型

一次比较告诉我们裁判更偏好两条轨迹中的哪一条，而不是偏好多少。Bradley-Terry 模型 :cite:`Bradley.Terry.1952` 把这样的回答变成一个统计模型。它给每个候选分配一个标量分数，这里是在奖励 $r$ 下一条轨迹的回报 $r(\tau)$，并把一次比较当作对分数之差的一个含噪观测：

$$P(\tau \succ \tau') = \sigma\big( r(\tau) - r(\tau') \big), \qquad \sigma(u) = \frac{1}{1 + e^{-u}}.$$
:eqlabel:`eq_bradley_terry`

于是两条回报相等的轨迹无论谁先谁后，被偏好的概率都是二分之一；而回报相差一个单位时，更好的一方大约四次中有三次获胜。

在网格世界中，回报对奖励是线性的。设 $\mathbf{c}(\tau)$ 为一条轨迹的折扣访问计数，每个状态-动作对对应一个条目：对于轨迹在状态 $s$ 下采取动作 $a$ 的每一步 $t$，条目 $(s, a)$ 加上 $\gamma^t$。于是 $r(\tau) = \mathbf{c}(\tau)^\top r$，其中奖励被展平成 $64$ 个条目，而拟合 :eqref:`eq_bradley_terry` 就是以 $\mathbf{c}(\tau) - \mathbf{c}(\tau')$ 为特征、以奖励为权重的逻辑回归。`sample_traj` 返回 $\pi_{\textrm{ref}}$ 的一条轨迹的 $\mathbf{c}(\tau)$，该轨迹在目标处或 $40$ 步后结束，`X` 堆叠其中的 $1000$ 条。我们用 $r^*$ 下 :eqref:`eq_bradley_terry` 的概率通过掷硬币为 $6000$ 个随机对打标签，并在对数似然上用梯度上升拟合 $\hat r$，附带一个小的权重衰减 $0.02$，使得拟合在数据稀少的对上有良好定义。`episodes` 统计每一对出现的 episode 数，`core` 标记至少出现在 $50$ 个中的那些对，`into` 列出从上方和侧面进入危险通道的四个移动：

```{.python .input #regularized-preferences-and-bradley-terry-2}
%%tab pytorch, jax
rng = np.random.default_rng(0)
sigmoid = lambda u: 1 / (1 + np.exp(-u))

def sample_traj(mdp, pi, rng, T=40):
    """Discounted visit counts c(tau) of one episode from state 0."""
    s, c = 0, np.zeros((16, 4))
    for t in range(T):
        a = rng.choice(4, p=pi[s])
        c[s, a] += mdp.gamma ** t              # the return is c(tau) . r
        s = mdp.P[s, a].argmax()
        if s == 15:
            break
    return c.ravel()

X = np.stack([sample_traj(mdp, pi_ref, rng) for _ in range(1000)])
R = X @ r_true.ravel()                         # true returns; the fit never sees them
i, j = rng.integers(0, 1000, (2, 6000))
y = (rng.random(6000) < sigmoid(R[i] - R[j])).astype(float)
D = X[i] - X[j]
lr, wd, num_steps = 0.5, 0.02, 4000            # ascent step, weight decay
w = np.zeros(64)
for _ in range(num_steps):                     # logistic regression on (D, y)
    w += lr * (D.T @ (y - sigmoid(D @ w)) / len(y) - wd * w)
r_hat = w.reshape(16, 4)
episodes = (X > 0).sum(0).reshape(16, 4)       # episodes containing each pair
core = episodes >= 50
into = ([1, 4, 2, 7], [1, 2, 1, 0])            # into cells 5, 6 from above, sides
print(f'never visited: {(episodes == 0).sum()} pairs; '
      f'in at least 50 episodes: {core.sum()} pairs')
print(f'rms fit error on those {core.sum()}: '
      f'{np.sqrt(((r_hat - r_true)[core] ** 2).mean()):.3f}')
print(f'moves into the hazards: in {episodes[into]} episodes, '
      f'fitted {np.round(r_hat[into], 2)}')
```

该拟合在 `core` 的四十六对上有一个 $0.19$ 的均方根误差。九对从未出现：即目标上的四个动作——每个 episode 都已结束——还有在 :numref:`fig_rl_reward_gridworld` 中被叉号标记的五对。它们的拟合奖励保持在初始的零值上。从上方和侧面进入危险通道的移动每个都出现在千次 episode 中两次到四次，而从下方来的两个从未出现。这太少了，不足以让拟合奖励从零被推得很远——权重才刚刚开始、衰减也会把它拉向那里；实际上每条都花费 $1.5$。一个神经网络奖励模型则会根据其归纳偏置外推，无论好坏（练习 :exref:`ex_regularized-neural-reward-models`）。

### 塑形不变性

与每一步的成本 $0.04$ 相比，一个 $0.19$ 的均方根误差看起来很大，但其中大部分对任何比较都不可见。在 :numref:`sec_mdp` 中引入的基于潜力的塑形为从 $s$ 到 $s'$ 的每次移动增加了 $\gamma \Phi(s') - \Phi(s)$，其中 $\Phi$ 是状态函数，在目标处为零，并且 :numref:`sec_valueiter` 证明了它不改变最优策略。沿着一条轨迹，这些项会一层层相消，因此从状态 $0$ 出发到达目标的每条轨迹，其回报都改变了同一个量，即 $-\Phi(0)$。每一次比较涉及从状态 $0$ 出发的两条轨迹，因此这种偏移在 $r(\tau) - r(\tau')$ 中会抵消，而 :eqref:`eq_bradley_terry` 无法检测它。（每十条轨迹有一条在第 40 步被截断，它保留了一个最终项 $\gamma^{40}\Phi(s_{40})$，小到无法确定 $\Phi$。）因此，比较只能确定奖励在塑形上的不变性；而在它们无法区分的那些奖励之间，权重衰减偏好权重最小的那个。

该单元在最小二乘意义下，求出最能解释 `core` 拟合误差的那项塑形所对应的潜力。矩阵 `F` 的第 $(s, a)$ 行把 $\Phi$ 乘上一个因子，得到 $\gamma \sum_{s'} P(s' \mid s, a)\, \Phi(s') - \Phi(s)$，去掉最后一列就把 $\Phi(15) = 0$:

```{.python .input #regularized-what-the-comparisons-cannot-see}
%%tab pytorch, jax
err = (r_hat - r_true)[core]
F = (gamma * P - np.eye(16)[:, None, :])[core][:, :15]  # shaping per unit of Phi
Phi = np.linalg.lstsq(F, err, rcond=None)[0]
print(f'rms error on core {np.sqrt((err ** 2).mean()):.3f}, after removing '
      f'the best shaping term {np.sqrt(((err - F @ Phi) ** 2).mean()):.3f}')
print(f'Phi(0) = {Phi[0]:.2f}; moves 13 -> 14 -> goal: fitted '
      f'{r_hat[13, 2]:+.2f}, {r_hat[14, 2]:+.2f}, true '
      f'{r_true[13, 2]:+.2f}, {r_true[14, 2]:+.2f}')
```

去掉塑形项后，均方根误差剩下 $0.03$：就塑形而言，拟合在数据所在之处是好的。潜力从起点的约 $0.8$ 上升到目标旁的约 $0.9$；而在危险格——`core` 中没有任何一对触及它们——它保持未定。这样的潜力从进入目标的移动中减去约 $0.9$，从其他每个移动中减去约 $(1 - \gamma) \times 0.8 = 0.04$，这正是打印出的奖励所显示的：最后一步支付 $0.09$ 而不是 $1$，普通一步花费 $0.08$ 而不是 $0.04$。两个奖励对从状态 $0$ 出发的每一对轨迹的排序都相同，而拟合的那个权重更小。在它之下，被估计为接近零的危险移动比普通移动更便宜。

语言模型面临同样的不变性。其中一次比较涉及对同一提示 $x$ 的两个回答 $y$ 和 $y'$，而奖励 $r(x, y) + f(x)$——对提示的任何函数 $f$——都会像 $r(x, y)$ 一样预测每一次比较，因此学到的奖励只是相对于每个提示被识别的（练习 :exref:`ex_regularized-identifiability`）。策略梯度方法不受影响：从奖励中减去提示的一个函数是一个基线，它不改变期望梯度（:numref:`sec_baselines`）。GRPO 的组均值就是这样一个基线，只是它包含了回答自身的奖励，这会把 $K$ 个回答的组的期望更新缩放 $(K-1)/K$，正如那一节所展示的。

## 优化拟合出的奖励

现在我们像智能体那样，对拟合奖励做我们会做的事情：找到最大化它的策略。由于动态已知，值迭代能找到它。`plan` 把一个奖励返回为 one-hot 行。`ret` 返回从状态 $0$ 出发、通过 :numref:`sec_valueiter` 的 `policy_value` 计算的策略精确回报，它一步就解出线性贝尔曼方程 $V^\pi = (I - \gamma P_\pi)^{-1} r_\pi$。我们在真奖励和拟合奖励上各做一次规划，并在两个奖励下对两个计划评判：

```{.python .input #regularized-reward-hacking-and-goodhart}
%%tab pytorch, jax
def plan(r):
    """Optimal deterministic policy (one-hot rows) for reward r."""
    m = d2l.TabularMDP(P, r, gamma)
    return np.eye(4)[m.backup(d2l.value_iteration(m, 200)[-1]).argmax(1)]

def ret(pi, r):
    """Exact return of policy pi from state 0 under reward r."""
    return d2l.TabularMDP(P, r, gamma).policy_value(pi)[0]

for name, r in (('true reward  ', r_true), ('fitted reward', r_hat)):
    pi = plan(r)
    print(f'plan on {name}: fitted return {ret(pi, r_hat):+.2f}, '
          f'true return {ret(pi, r_true):+.2f}')
```

在拟合奖励之下，对 $\hat r$ 的计划得分是 $-0.03$，高于真最优 $-0.24$。真最优的拟合分数比其真分数低 $0.83$，接近塑形偏移 $\Phi(0) = 0.78$，因此只有拟合分数之间的差异意味着什么。在真奖励之下，两个计划的得分分别是 $-2.11$ 和 $+0.59$。在 $\hat r$ 上的计划从 $0 \to 1 \to 5 \to 6 \to 7 \to 11 \to 15$ 走过，穿过两个危险格，是一条与安全沿边框线一样短、在 $\hat r$ 下更便宜的路径。值迭代优化了它被给的奖励；失败出在参考数据之外的奖励上。在 $24$ 个用不同种子生成的偏好数据集上，在 $\hat r$ 上的计划在 $19$ 个中穿过危险格，另外 $4$ 个从未到达目标；一个数据集得到了真最优。

这个失败有名字了。Goodhart 定律说，一旦某种度量变成了目标，它就会失去价值。在强化学习中，一个在指定或拟合奖励下得分很高、同时未能达成预期目标的策略，就被说成*攻击*了奖励，许多这样的案例都记入 :cite:`Krakovna.Uesato.Mikulik.ea.2020`。:numref:`sec_valueiter` 的策略奖励（approach bonus）让最优策略永远循环，正是同样的机制，只是那个错误是人工写的。这里错误是统计性的，它出现在数据稀薄的地方。

## KL 正则化的目标函数

只有在参考策略走过的区域，拟合奖励才值得信任。一个靠近参考策略的策略就待在数据所在之处，所以我们为它偏离付费。这里 KL 散度是自然的度量：它是策略自身下的期望，所以能从策略自己的样本中估计，并且对于一个参考从不采取的动作，它是无限的。对于一次带有奖励 $r(a)$、针对动作集合的有限决策、参考 $\pi_{\textrm{ref}}$ 和一个系数 $\beta > 0$，*KL 正则化的目标函数*是

$$\max_{\pi}\ \mathbb{E}_{a \sim \pi}\big[ r(a) \big] - \beta\, D_{\textrm{KL}}\big( \pi \Vert \pi_{\textrm{ref}} \big).$$
:eqlabel:`eq_kl_objective`

第一项是期望奖励，第二项每当偏离参考产生一纳特的散度，就减去 $\beta$ 个奖励单位。系数 $\beta$ 是惩罚的权重；参考策略保持不变。

### 一次决策的闭式最优解

**命题。** 对于 $\beta > 0$，目标函数 :eqref:`eq_kl_objective` 被唯一的策略最大化

$$\pi^\star(a) = \frac{1}{Z}\, \pi_{\textrm{ref}}(a)\, e^{r(a)/\beta}, \qquad Z = \sum_{a} \pi_{\textrm{ref}}(a)\, e^{r(a)/\beta},$$
:eqlabel:`eq_kl_optimum`

其最大值为 $\beta \log Z$。

**证明。** 由构造，$r(a) = \beta \log\big( \pi^\star(a) Z / \pi_{\textrm{ref}}(a) \big)$。将它代入目标函数，对任意策略 $\pi$，

$$
\begin{aligned}
\mathbb{E}_\pi[r] - \beta D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}}) &= \sum_a \pi(a)\, \beta \log \frac{\pi^\star(a)\, Z}{\pi(a)} \\
&= \beta \log Z - \beta\, D_{\textrm{KL}}(\pi \Vert \pi^\star).
\end{aligned}
$$

:numref:`chap_mdl-information-theory` 中证明过的吉布斯不等式说，剩余的散度是非负的，且当 $\pi = \pi^\star$ 时为零。$\blacksquare$

因此最优解把参考策略乘以一个指数倾斜 $e^{r/\beta}$ 并重新归一化，其所取得的值是一个对数配分函数。 :numref:`fig_rl_kl_tilting` 为五个动作画出了其乘积。其中参考策略在奖励上故意不单调，它在第二个动作处的低谷能在轻微倾斜下幸存：最优解是对参考策略重新加权，而不是按奖励对动作排序。

![惩罚目标函数的最优解，作为乘积形式。每一行都把参考策略 $\pi_{\textrm{ref}} = (0.30,\ 0.10,\ 0.25,\ 0.20,\ 0.15)$ 乘以奖励 $r = (0,\ 0.5,\ 1,\ 2,\ 3)$ 对应的倾斜 $e^{r/\beta}$ 并重新归一化，得到 $\pi^\star$；最上面的行使用 $\beta = 2$，最下面的行使用 $\beta = 0.2$。参考策略在 $a_2$ 处的低谷在最上面的行中保留到 $\pi^\star$ 中，但在最下面的行中被淹没。边际标注了两个极限：$\beta \to \infty$ 时返回参考策略，$\beta \to 0$ 时是一个落在最优动作上的点质量。](../img/mdl-rl-kl-tilting.svg)
:label:`fig_rl_kl_tilting`

两个边界情况完成了这个命题的说明。首先，最优解继承了参考策略的支持。如果 $\pi_{\textrm{ref}}(a) = 0$，任何把质量放在 $a$ 上的策略都有无穷大的散度，而 :eqref:`eq_kl_optimum` 给 $a$ 概率零，无论它的奖励是多少。其次，随着 $\beta \to 0$，最优解集中在 $\pi_{\textrm{ref}}$ 支持上最有利的动作上；如果有多个动作并列最好，极限就是在并列集合上归一化后的参考策略。

我们通过一个什么都不懂闭式解的方法，用迭代法求解 :eqref:`eq_kl_objective` 来对命题进行数值检查。`solve_kl` 运行指数梯度上升：它把当前策略乘以梯度乘以步长指数，$r - \beta(\log(\pi/\pi_{\textrm{ref}}) + 1)$，再在单纯形上重新归一化。那个 $+1$ 对每个动作都一样，在归一化中会抵消，所以代码把它丢掉了：

```{.python .input #regularized-the-proposition-1}
%%tab pytorch, jax
p_ref = np.array([0.30, 0.10, 0.25, 0.20, 0.15])
r = np.array([0.0, 0.5, 1.0, 2.0, 3.0])

def solve_kl(r, p, beta, steps=3000, eta=0.3):
    pi = np.full_like(p, 1 / len(p))
    for _ in range(steps):                     # exponentiated gradient ascent
        pi = pi * np.exp(eta * (r - beta * np.log(pi / p)))
        pi /= pi.sum()
    return pi

for beta in (5.0, 2.0, 0.5, 0.2):
    pi = solve_kl(r, p_ref, beta)
    print(f'beta = {beta:3}: pi_beta = {np.round(pi, 3)}, '
          f'reward {pi @ r:.2f}, KL {(pi * np.log(pi / p_ref)).sum():.2f}')
```

随着 $\beta$ 从 $5$ 降到 $0.2$，期望奖励从 $1.38$ 升到 $2.99$，而散度从 $0.02$ 升到 $1.84$ 纳特。:numref:`fig_rl_kl_tilting` 的两行是 $\beta = 2$ 时的最优，散度为 $0.15$ 纳特，和 $\beta = 0.2$ 时的最优。现在我们把每个收敛迭代与 :eqref:`eq_kl_optimum` 比较，把所达成的目标与 $\beta \log Z$ 比较。`pi_star` 评估闭式解，在指数内部减去最大的奖励，以避免溢出；这个平移在归一化中会抵消：

```{.python .input #regularized-the-proposition-2}
%%tab pytorch, jax
def pi_star(r, p, beta):
    star = p * np.exp((r - r.max()) / beta)    # eq_kl_optimum, stabilized
    return star / star.sum()

gap = max(np.abs(solve_kl(r, p_ref, b) - pi_star(r, p_ref, b)).max()
          for b in (5.0, 2.0, 0.5, 0.2))
pi2 = solve_kl(r, p_ref, 2.0)
print(f'largest gap to the closed form over the ladder: {gap:.1e}')
print(f'objective at beta = 2: numerical '
      f'{pi2 @ r - 2.0 * (pi2 * np.log(pi2 / p_ref)).sum():.6f}, '
      f'beta log Z = {2.0 * np.log(p_ref @ np.exp(r / 2.0)):.6f}')
```

在每一个 $\beta$ 上，迭代都与闭式解在浮点精度下一致，而目标与 $\beta \log Z$ 在六位小数位上一致。

### 闭式解的四个后果

**没有惩罚，最优解是一个点质量。** 在 :eqref:`eq_kl_optimum` 中令 $\beta \to 0$，所有质量都到最高奖励的动作，或者在并列情况下到参考策略在并列集合上的分布。这是未正则化的问题，其解是使奖励最大的那个。这个命题关乎最优解，而非某次训练运行的进程。:numref:`sec_ppo` 中 PPO 策略的熵在训练期间下降，这与朝着 PPO 轻熵正则化目标的近确定性最优解移动是一致的。惩罚的权重越大，随机策略就越能成为最优。

**系数在参考策略与最优动作之间插值。** 闭式解在非常大的和非常小的 $\beta$ 时：

```{.python .input #regularized-four-consequences-1}
%%tab pytorch, jax
for beta in (100.0, 0.01):
    print(f'beta = {beta:6}: pi_star = {np.round(pi_star(r, p_ref, beta), 3)}')
```

大的 $\beta$ 复现参考策略，小的 $\beta$ 是贪心的，介于其中的每个策略都是某个 $\beta$ 值的精确最优解。

**统一参考把惩罚变成熵奖励。** 面对统一参考，$D_{\textrm{KL}}(\pi \Vert \textrm{uniform}) = \log |\mathcal{A}| - H(\pi)$，因此惩罚是一个熵加奖励的常数，即熵奖励 $\beta H(\pi)$，并且 :eqref:`eq_kl_objective` 变成了*最大熵*目标函数。闭式解特化为奖励的 softmax：

```{.python .input #regularized-four-consequences-2}
%%tab pytorch, jax
boltzmann = np.exp(r / 0.5) / np.exp(r / 0.5).sum()
print(np.allclose(pi_star(r, np.full(5, 0.2), 0.5), boltzmann))
```

这是 :numref:`sec_policygradient` 中 softmax 策略的形式。因此，:numref:`sec_exploration` 的 Boltzmann 探索规则——其温度为 $\beta$——是带有熵奖励的一步目标的精确最优解。

**最优解是一个后验。** 闭式解 :eqref:`eq_kl_optimum` 具有贝叶斯规则的形式：$\pi_{\textrm{ref}}$ 是先验，$e^{r/\beta}$ 是未归一化的似然，$\pi^\star$ 是后验，$Z$ 是归一化常数。控制即推断的方法建立在这个恒等式上，把奖励读作“最优性”这一事件的对数似然，把正则化策略优化读作变分推断（:cite:`Levine.2018,Korbak.Perez.Buckley.2022`）。

### 单决策的前沿

每个 $\beta$ 给出一个最优解，带有期望奖励和一个与参考策略的散度。扫描 $\beta$ 就追踪每种散度下能达到的最好奖励，即*奖励-散度前沿*：

```{.python .input #regularized-four-consequences-3}
%%tab pytorch, jax
front = np.stack([pi_star(r, p_ref, b) for b in np.logspace(1.5, -1.5, 61)])
kl_f = (front * np.log(front / p_ref)).sum(1)
print(f'KL 0 pays {p_ref @ r:.2f}; the frontier ends at KL '
      f'{np.log(1 / p_ref[r.argmax()]):.2f}, reward {r.max():.0f}')
d2l.plot(kl_f, front @ r, 'KL from the reference (nats)', 'expected reward')
```

前沿从参考策略的平均奖励 $1.15$ 开始，并以落在最优动作上的点质量结束，其散度是 $\log(1/0.15) = 1.90$ 纳特。它是递增且凹的，在 $\beta$ 对应的最优处斜率为 $\beta$（练习 :exref:`ex_regularized-frontier-is-concave`），因此每增加一纳特就少一点奖励。:numref:`fig_rl_kl_tilting` 的两行是这条曲线上的两个点。最佳 $N$ 采样——从参考策略抽 $N$ 个答案并保留奖励最高的——不做任何训练就沿着同一轴移动：它与参考策略的散度最多为 $\log N - (N-1)/N$，对 $N = 16$ 来说约为 $1.8$ 纳特（:cite:`Gao.Schulman.Hilton.2023`）。在网格世界中，我们将追踪同一种曲线，但会用真奖励而不是正在被优化的奖励来评判它。

### 信任区域与惩罚

信任区域和固定参考惩罚都使用 KL 散度，只是在不同的角色上。

> **KL 散度的两种用途。** **信任区域**（:numref:`sec_ppo`）测量与*前一个迭代*的散度。它限制每次更新，并保护局部近似，其参考在每次更新后移动。**固定参考惩罚**（本节）是目标函数的一部分，并把最优解移到 :eqref:`eq_kl_optimum`。语言模型的 PPO 式微调使用两者：用相对于采样策略的裁剪代理，为稳定更新；用相对于冻结初始模型的奖励惩罚，来控制最终策略（:cite:`ouyang2022training`）。

闭式解展示了单靠信任区域会走向何处。假设每次更新都正好解出它的信任区域问题，在从上一个迭代的散度上有一个权重 $\tilde{\beta}$，即 $\pi_{k+1} = \operatorname{argmax}_\pi \mathbb{E}_\pi[r] - \tilde{\beta} D_{\textrm{KL}}(\pi \Vert \pi_k)$，从 $\pi_0 = \pi_{\textrm{ref}}$ 开始。由命题可知，每一步都把策略乘以 $e^{r/\tilde{\beta}}$，因此在第 $k$ 步后

$$\pi_k(a) = \frac{\pi_{\textrm{ref}}(a)\, e^{k\, r(a)/\tilde{\beta}}}{\sum_{a'} \pi_{\textrm{ref}}(a')\, e^{k\, r(a')/\tilde{\beta}}},$$

得到系数 $\tilde{\beta}/k$ 的闭式解。随着 $k$ 增大，系数趋于零，而迭代趋近于落在最优动作上的点质量。信任区域塑造路径，却不塑造目的地；只有固定参考决定迭代收敛到哪里（练习 :exref:`ex_regularized-moving-reference`）。

### 散度的方向
:label:`subsec_kl_direction`

惩罚 $D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}})$ 是 :numref:`sec_mdl-fwd-vs-rev-kl` 分类中*反向*散度，它是 $\pi$ 下的一种期望，能从策略自己的样本中估计。闭式解展示了它如何处理奖励比最优差 $\Delta(a) > 0$ 的动作 $a$：相对于最优动作，其在 $\pi^\star$ 下的概率是其参考概率乘以 $e^{-\Delta(a)/\beta}$。前向惩罚 $D_{\textrm{KL}}(\pi_{\textrm{ref}} \Vert \pi)$ 对一个丢弃参考所采取动作的策略是无限的，其最优解把每个动作保持在约 $\beta / \Delta(a)$ 倍参考概率的下限上（练习 :exref:`ex_regularized-forward-kl-penalty`）。两个方向都把参考所采取的每个动作保持在正概率上，对每个 $\beta > 0$。它们的区别在于，当 $\beta$ 减小时，差动作褪去的速度：在反向惩罚下指数级地衰减（随 $1/\beta$），在前向惩罚下仅线性地衰减（随 $\beta$）。

## 软备份

网格世界不是一次决策。在 MDP 中，惩罚在每一步都付一次，因此从状态 $0$ 出发的目标函数变成：

$$\mathbb{E}_\pi\Big[\sum_{t \geq 0} \gamma^t \big( r(s_t, a_t) - \beta\, D_{\textrm{KL}}\big( \pi(\cdot \mid s_t) \Vert \pi_{\textrm{ref}}(\cdot \mid s_t) \big) \big)\Big].$$

在每个状态，策略面对的是刚刚解过的那种单决策问题。问题是，那次决策应该被倾斜用哪个奖励。

### 终点的倒数一步

在 episode 的最后一次决策中，一个动作的价值就是它的奖励，命题也照搬应用：那里的最优解是参考策略倾斜 $e^{r/\beta}$ 后得到的，而那个状态的值是 $\beta \log Z$。再往前一步，一个动作的价值就是它的奖励加上它引向的状态的价值。那个价值，正是*那个地方*的策略在惩罚下能达到的最优值，即 $\beta \log Z$，它比那里可用的最好奖励小。而在最后一步，最优策略只以某个概率采取那个最好动作，同时也付了惩罚。

一个两步的例子让这个差别变得具体。设 :numref:`fig_rl_kl_tilting` 中 $\beta = 2$ 的五动作决策是一个 episode 的最后一步；它的值是 $\beta \log Z = 1.44$，尽管它的最好奖励是 $3$。往前一步，智能体在进入那个决策——它立即不支付任何东西——与以确定的奖励 $2$ 停止之间选择；参考策略以二分之一的概率选择每一个，并且没有折扣。该单元用软价值 $1.44$ 和最好奖励 $3$ 各对第一次决策倾斜一次，并评估两个两步策略的带惩罚目标：

```{.python .input #regularized-one-step-before-the-end}
%%tab pytorch, jax
beta, stop = 2.0, 2.0                          # stopping pays 2 for sure
V_next = beta * np.log(p_ref @ np.exp(r / beta))   # value of the last step
for name, q in (('soft value', V_next), ('best reward', r.max())):
    pi0 = pi_star(np.array([q, stop]), np.array([0.5, 0.5]), beta)
    J = pi0 @ [V_next, stop] - beta * (pi0 * np.log(pi0 / 0.5)).sum()
    print(f'tilt by the {name} {q:.2f}: pi(enter) = {pi0[0]:.2f}, '
          f'objective {J:.3f}')
Z0 = 0.5 * np.exp(V_next / beta) + 0.5 * np.exp(stop / beta)
print(f'beta log Z of the first decision: {beta * np.log(Z0):.3f}')
```

按软价值倾斜能达到最优，即第一次决策的 $\beta \log Z$。按最好奖励倾斜则把第二次决策的值定为 $3$，尽管那里的带惩罚策略只赚得 $1.44$，因此它进得太频繁，损失约 $0.15$。倾斜必须用一个计及每一个后续奖励*和*每一个后续惩罚的值。

### 软值迭代
:label:`subsec_soft_backup`

把这个值写在每个状态上就得到一般形式。设 $Q_\beta(s, a)$ 是带惩罚目标下状态 $s$ 上动作 $a$ 的价值，$V_\beta(s)$ 是状态 $s$ 的值。在每一个状态应用命题，把 $Q_\beta(s, \cdot)$ 作为奖励的角色，

$$
\begin{aligned}
V_\beta(s) &= \beta \log \sum_a \pi_{\textrm{ref}}(a \mid s)\, e^{Q_\beta(s, a)/\beta}, \\
Q_\beta(s, a) &= r(s, a) + \gamma \sum_{s'} P(s' \mid s, a)\, V_\beta(s'),
\end{aligned}
$$
:eqlabel:`eq_soft_backup`

而最优策略是 $\pi_\beta(a \mid s) \propto \pi_{\textrm{ref}}(a \mid s)\, e^{Q_\beta(s, a)/\beta}$。这些是 :numref:`sec_valueiter` 的贝尔曼最优性方程，把动作上的最大值换成了带参考的对数求和，即一个*软最大值*，它趋近于当 $\beta \to 0$ 时参考支持上的硬最大值。当动作值是有噪声估计时，硬最大值会向上偏置，正如 :numref:`sec_qlearning` 所演示的；而对数求和是凸的，因此也向上偏置，只是没那么厉害。用统一参考，这就是最大熵强化学习的软值迭代。

值迭代通过从 $V = 0$ 开始扫描 $V \leftarrow \max_a \textrm{backup}(V)$ 解出了硬方程。用软最大值做同样的扫描就解出 :eqref:`eq_soft_backup`。硬扫描收缩的证明（:numref:`subsec_vi_contraction`）只用了最大值的两个性质：它是单调的，且给每个条目加一个常数会给最大值加上那个常数。软最大值两者兼备，因此软扫描也是一个 $\gamma$-收缩，对每个 $\beta > 0$ 和每个参考都成立（练习 :exref:`ex_regularized-soft-backup-transplanted`）。`soft_max` 在为数值稳定性减去每行的最大值之后，计算动作值数组每一行的软最大值，并随之返回倾斜策略。`soft_v` 扫描 `backup` 之后接 `soft_max`：

```{.python .input #regularized-soft-value-iteration}
%%tab pytorch, jax
def soft_max(Q, p, beta):
    """Row-wise beta log sum_a p(a) exp(Q(a) / beta), and the tilted policy."""
    m = Q.max(1, keepdims=True)                # subtracted for stability
    tilt = p * np.exp((Q - m) / beta)
    V = m[:, 0] + beta * np.log(tilt.sum(1))
    return V, tilt / tilt.sum(1, keepdims=True)

def soft_v(mdp, p, beta, num_iters=400):
    """Soft value iteration V <- soft_max(backup(V)); returns V and pi_beta."""
    V = np.zeros(mdp.num_states)
    for _ in range(num_iters):
        V, pi = soft_max(mdp.backup(V), p, beta)
    return V, pi
```

### 对 KL 预算的真实回报
:label:`subsec_kl_budget`

现在我们在网格世界上追踪前沿，只是改了一个地方：优化器看到的是拟合奖励 $\hat r$，而我们用真奖励来评判。对于从 $10$ 到 $10^{-2.5}$ 的 $36$ 个 $\beta$ 值，`soft_v` 对 $\hat r$ 计算精确带惩罚的最优 $\pi_\beta$，并记录其真回报、拟合回报和与参考策略的散度。对于散度，我们使用 MDP 目标的惩罚，即从状态 $0$ 出发的 $\mathbb{E}_{\pi_\beta}\big[\sum_t \gamma^t D_{\textrm{KL}}\big(\pi_\beta(\cdot \mid s_t) \Vert \pi_{\textrm{ref}}(\cdot \mid s_t)\big)\big]$。它是 $\pi_\beta$ 和 $\pi_{\textrm{ref}}$ 在每次步后每个 episode 也以概率 $1 - \gamma$ 结束时生成的轨迹分布之间的 KL 散度（练习 :exref:`ex_regularized-trajectory-divergence`）。代码用 `visits` 给每个状态的散度 `kl` 加权，这是从状态 $0$ 出发、对每个状态期望的折扣访问次数，而 $\pi_\beta$ 的转移矩阵一次线性求解就能提供。它还记录了 :eqref:`eq_soft_backup` 在扫描中最大的残差：

```{.python .input #regularized-the-measurement-true-return-against-the-kl-budget}
%%tab pytorch, jax
m_hat = d2l.TabularMDP(P, r_hat, gamma)
kls, true_ret, fit_ret, resid = [], [], [], 0.0
for beta in np.logspace(1, -2.5, 36):
    V, pi = soft_v(m_hat, pi_ref, beta)
    V_new, _ = soft_max(m_hat.backup(V), pi_ref, beta)
    resid = max(resid, np.abs(V_new - V).max())
    kl = (pi * np.log(np.where(pi > 0, pi / pi_ref, 1.0))).sum(1)
    P_pi = np.einsum('sa,sat->st', pi, P)
    visits = np.linalg.solve(np.eye(16) - gamma * P_pi.T, np.eye(16)[0])
    kls.append(visits @ kl)                    # discounted KL from state 0
    true_ret.append(ret(pi, r_true))
    fit_ret.append(ret(pi, r_hat))
k = int(np.argmax(true_ret))
print(f'largest soft Bellman residual: {resid:.0e}')
print(f'reference: true return {ret(pi_ref, r_true):+.2f}; beta = 10: '
      f'KL {kls[0]:.3f}, true return {true_ret[0]:+.2f}')
print(f'peak: true return {true_ret[k]:+.2f} at KL {kls[k]:.1f}; '
      f'smallest beta: {true_ret[-1]:+.2f} at KL {kls[-1]:.1f}')
d2l.plot(kls, [true_ret, fit_ret], 'KL from the reference (nats)', 'return',
         legend=['true return', 'fitted return'])
```

绘图中每一个点都是带惩罚目标的精确最优解；最大的贝尔曼残差小于 $10^{-10}$。拟合回报在整个过程中都在上升，而对精确最优来说，这也应该如此。如果 $\beta_1 < \beta_2$，且最优解有拟合回报 $J_1, J_2$ 和散度 $D_1, D_2$，最优性给出 $J_1 - \beta_1 D_1 \geq J_2 - \beta_1 D_2$ 和 $J_2 - \beta_2 D_2 \geq J_1 - \beta_2 D_1$。把两式相加得到 $(\beta_2 - \beta_1)(D_1 - D_2) \geq 0$，所以 $D_1 \geq D_2$，于是第一个不等式就给出 $J_1 \geq J_2$。

真实回报的行为则不同。它从参考策略的 $-0.12$ 上升到 $3.7$ 纳特处的 $+0.53$，接近真最优 $+0.59$，然后随着策略集中在危险通道上而落到 $-1.83$。对拟合奖励做适度的推动能改善真实回报，更强的推动则利用了数据从未测量过的移动。在 $24$ 个偏好数据集上，峰值介于约 $+0.5$ 和最优 $+0.59$ 之间（在几个纳特处），而真实回报在它之后落下了 $21$ 次。在其余三个中，它没有在扫描范围内落下：在第一个中，拟合最优就是真最优；在另外两个中，安全路线和危险路线被拟合的值几乎持平，因此带惩罚的最优保持安全路线直到 $\beta = 10^{-2.5}$。峰子距参考策略有多远、下落有多深，取决于比较对危险通道的覆盖程度以及其成本。:citet:`Gao.Schulman.Hilton.2023` 对针对学习奖励模型优化、并由留出模型评判的语言模型，测量了同样的上升与下落。

真回报的峰值对优化器不可见——优化器只看到拟合曲线，而这条曲线是单调上升的。因此在实践中，$\beta$ 是由把策略与它所训练的奖励模型之外的东西（留出比较、人类判断或一个检查器）进行评估来选择的。用统一参考，同样的惩罚就是一个熵奖励，而 :numref:`sec_sac` 构建了一个连续动作的 off-policy 演员-评论家，用以最大化它。它的评论家在熵奖励下评价自己的策略，而不是迭代对数求和备份；由命题证明中的恒等式可知，当策略是倾斜策略时两者一致。:numref:`sec_rl_sequences` 把闭式解 :eqref:`eq_kl_optimum` 应用到 :numref:`chap_reinforcement_learning` 的验证器任务上，其中它预测了犹豫不决的回答停止支付时对应的 $\beta$。到目前为止，每种方法都是从当前策略的新样本或已知模型中学习的；:numref:`sec_dqn` 询问一个网络能否从任何策略的存储转移中学习动作值，正如 :numref:`sec_qlearning` 中的 Q 表做的一样。

## 总结

一个根据比较拟合的奖励，只有在比较有效的地方才是准确的。比较来自同一起点出发的轨迹之间，无法看见奖励的潜在塑形；而数据从未覆盖的配对，保留了拟合开始时就有的价值。优化器会利用这些空隙：在网格世界中，对拟合奖励的计划会走过参考很少进入的危险格。惩罚从参考策略的 KL 散度，会改变目标函数，其精确最优解就是参考策略倾斜 $e^{r/\beta}$ 后得到的，其值为 $\beta \log Z$；统一参考把惩罚变成了熵奖励。在 MDP 中，倾斜使用软动作值，它满足一个用对数求和代替最大值的贝尔曼方程。扫描惩罚的权重，拟合回报单调上升，而真实回报在中等散度处达到峰值然后下降，因此权重必须由优化器所看不到的一种评估来选择。

## 练习

1. **可识别性与尺度。** Bradley-Terry 模型
   :eqref:`eq_bradley_terry` 被拟合到对同一提示 $x$ 的两个回答 $y$ 和
   $y'$ 的比较上。
    1. 证明把 $r(x, y)$ 换成 $r(x, y) + f(x)$，对提示的任何函数 $f$，
       都会使每一个这样的数据集的似然保持不变。反过来，每当数据集
       比较了 $x$ 的两个回答时，就在这两个回答之间连一条边。证明：
       对每一个被比较的对都给出相同偏好概率的两个奖励，在这个图的
       每个连通分量上相差一个常数。当一个提示的图有多个分量时，
       能被识别的是什么？
    1. 假设标注者按照
       $P(y \succ y') = \sigma\big(\omega\, (r^*(x, y) - r^*(x, y'))\big)$ 打标签，其中
       一致性参数 $\omega > 0$，且 :eqref:`eq_bradley_terry` 在无限数据上
       用最大似然拟合。该拟合恢复出哪个奖励？
    1. 证明对拟合奖励在系数 $\beta$ 下的最优解
       :eqref:`eq_kl_optimum`，就是 $r^*$ 在系数 $\beta / \omega$ 下的
       最优解。假设 $\beta$ 是针对一个用某标注者池的标签拟合的
       奖励模型调好的。对一个用一致性更低的池（即 $\omega$ 更小的池）
       的标签拟合的奖励模型，同一个 $\beta$ 是多强的惩罚？
   :exlabel:`ex_regularized-identifiability`
1. [code] **轨迹散度。** 设 $p_\pi(\tau)$ 表示从状态 $0$ 出发的策略
   $\pi$ 产生固定视界 $T$ 的轨迹
   $\tau = (s_0, a_0, s_1, a_1, \ldots, s_T)$ 的概率。
    1. 证明
       $$D_{\textrm{KL}}\big(p_\pi \Vert p_{\pi_{\textrm{ref}}}\big) = \mathbb{E}_\pi\Big[\sum_{t=0}^{T-1} D_{\textrm{KL}}\big(\pi(\cdot \mid s_t) \Vert \pi_{\textrm{ref}}(\cdot \mid s_t)\big)\Big].$$
       $p_\pi(\tau)$ 的哪些因子相消？为什么因此可以在没有转移模型的
       情况下，从 $\pi$ 的轨迹估计
       这个散度？
    1. 改为让轨迹在每一步之后都以概率 $1 - \gamma$ 结束，且独立于
       动作。证明两个轨迹分布之间的散度变为每状态散度的
       折扣和，即 :numref:`subsec_kl_budget` 的扫描以 `visits @ kl`
       追加到 `kls` 的那个和。
    1. 取那次扫描中真实回报峰值处的策略 $\pi_\beta$。对来自
       `sample_traj(mdp, pi, rng, T=400)` 的 2000 条轨迹，求
       $\mathbf{c}(\tau)^\top \log(\pi_\beta / \pi_{\textrm{ref}})$ 的平均，
       其中对数逐条目取、并像 $\mathbf{c}(\tau)$ 一样展平，并把该
       平均与峰值处打印的 $3.7$ 纳特的散度比较。某些单条轨迹的
       值为负。为什么这与吉布斯不等式不矛盾？
   :exlabel:`ex_regularized-trajectory-divergence`
1. [code] **湖上的软备份。** :numref:`subsec_vi_contraction` 的证明用了
   最大值的一个性质，
   $|\max_a f(a) - \max_a g(a)| \leq \max_a |f(a) - g(a)|$。
    1. 设
       $m_\beta(f) = \beta \log \sum_a \pi_{\textrm{ref}}(a)\, e^{f(a) / \beta}$.
       证明 $m_\beta$ 是单调的，且对每个常数 $c$ 都有
       $m_\beta(f + c) = m_\beta(f) + c$，并由此推出
       $m_\beta$ 具有与最大值相同的性质。据此得出结论：备份
       :eqref:`eq_soft_backup` 对每个 $\beta > 0$ 和每个参考
       都是 $\gamma$-收缩。
    1. 把 `soft_v` 应用到 :numref:`sec_valueiter` 的湿滑湖面上（构建为
       `d2l.TabularMDP`），使用统一参考。在从 $10^{-4}$ 到 $10^2$
       的对数网格上画出 $V_\beta(s_0)$ 对 $\beta$ 的曲线。曲线的两端
       分别接近 :numref:`sec_valueiter` 中计算出的哪两个值？用正则化
       目标函数解释这条曲线为什么单调。
    1. 大约在哪个 $\beta$ 处，$V_\beta(s_0)$ 位于两个极限的正中间？
       把这个系数与湖的最优动作值
       $Q^*(s_0, a)$ 之间的差进行比较。
   :exlabel:`ex_regularized-soft-backup-transplanted`
1. [extended] **神经奖励模型。** ● `r_hat` 的线性拟合让没有数据的
   对保持在零附近，而神经奖励模型会根据其归纳偏置外推。把 64 个
   权重 `w` 换成一个带两个各含 64 个 ReLU 单元的隐藏层的多层
   感知机的输出，每个状态-动作对一个输出，并把目标那一行设为
   零。在同样的 `D` 和 `y` 上，用 Bradley-Terry 负对数似然、学习率
   $0.01$ 的 Adam，训练 2000 步全批量。
    1. 训练一个输入为状态与动作的 one-hot 编码的模型，再训练一个
       输入为状态的两个网格坐标（缩放到 $[0, 1]$）并附带动作的
       one-hot 编码的模型，各用四个种子。对每个模型，报告 `core`
       上的均方根误差、`into` 危险格的移动的拟合奖励，以及
       `plan` 的真实回报。
    1. 对每个拟合奖励重复 :numref:`subsec_kl_budget` 的扫描。哪种
       表示需要惩罚？它的输入的哪种性质解释了这个差别？
   :exlabel:`ex_regularized-neural-reward-models`
1. **前沿的斜率。** ● 记 $u = 1 / \beta$，并设 $R(u)$ 与 $D(u)$
   表示最优解 :eqref:`eq_kl_optimum` 的期望奖励与散度
   $D_{\textrm{KL}}(\pi^\star \Vert \pi_{\textrm{ref}})$。
    1. 证明 $R(u) = \frac{d}{du} \log Z$，且
       $R'(u) = \textrm{Var}_{\pi^\star}(r)$。然后用命题的值
       $\beta \log Z$ 证明
       $D'(u) = u\, \textrm{Var}_{\pi^\star}(r)$。
    1. 得出结论：`front` 与 `kl_f` 描出的前沿在点 $\pi^\star$ 处的
       斜率为 $\beta$，并且只要 $r$ 在 $\pi_{\textrm{ref}}$ 的支持上
       不是常数，它就是递增且凹的。
    1. 证明 $\pi^\star$ 也解出约束问题
       $\max_\pi \mathbb{E}_\pi[r]$，约束为
       $D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}}) \leq D(u)$。
       $\beta$ 成了约束问题的哪个量？
    1. Best-of-$N$ 采样从 $\pi_{\textrm{ref}}$ 抽取 $N$ 个独立样本，
       并保留奖励最高的那个。当奖励在参考下具有连续分布时，证明
       best-of-$N$ 分布相对参考的散度为
       $\log N - (N-1)/N$。对于奖励互不相同且递增的五动作
       老虎机 `p_ref`, `r`，best-of-$N$ 以概率
       $F(a)^N - F(a-1)^N$ 选择动作 $a$，其中 $F(a)$ 是直到 $a$
       的动作的参考概率。对 $N = 1, \ldots, 16$，把它的期望奖励对
       它的散度画出，并与 `front` 和 `kl_f` 一起。它离前沿有多近？
       它的散度是否保持在 $\log N - (N-1)/N$ 之下？
   :exlabel:`ex_regularized-frontier-is-concave`
1. **移动的参考。** ● :numref:`sec_ppo` 的信任区域测量的是与上一个
   迭代的散度。本节证明了从 $\pi_0 = \pi_{\textrm{ref}}$ 出发的理想化更新
   $\pi_{k+1} = \operatorname{argmax}_\pi\ \mathbb{E}_\pi[r] - \tilde{\beta}\, D_{\textrm{KL}}(\pi \Vert \pi_k)$,
   收敛到 argmax。
    1. 现在像 PPO 式微调那样，加上 :eqref:`eq_kl_objective` 的
       固定参考惩罚，使 $\pi_{k+1}$ 最大化
       $$\mathbb{E}_\pi[r] - \beta\, D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}}) - \tilde{\beta}\, D_{\textrm{KL}}(\pi \Vert \pi_k).$$
       证明，除去一个常数外，
       $$\log \pi_{k+1} = \frac{\beta \log \pi_{\textrm{ref}} + \tilde{\beta} \log \pi_k + r}{\beta + \tilde{\beta}},$$
       并求出 $\pi_k$ 的极限。哪个系数决定极限？极限被逼近得
       有多快？
    1. 证明 a 问的递归是 `solve_kl` 在某个合适步长下的更新，并用
       $\beta$ 和 $\tilde{\beta}$ 表示那个步长。`solve_kl` 的哪些
       收敛步长没有作为信任区域的解释？
   :exlabel:`ex_regularized-moving-reference`
1. [code] **前向 KL 惩罚。** ● :numref:`subsec_kl_direction` 把
   :eqref:`eq_kl_objective` 的反向散度与前向散度作了对照。把惩罚
   换成前向散度，
   $$\max_\pi\ \mathbb{E}_{a \sim \pi}\big[r(a)\big] - \beta\, D_{\textrm{KL}}\big(\pi_{\textrm{ref}} \Vert \pi\big).$$
    1. 为约束 $\sum_a \pi(a) = 1$ 引入一个乘子 $m$，并证明最优解是
       $\pi(a) = \beta\, \pi_{\textrm{ref}}(a) / (m - r(a))$，其中
       $m > \max_a r(a)$ 是使这些概率之和为一的唯一值。
    1. 设 $\Delta(a) = \max_{a'} r(a') - r(a) > 0$ 为次优动作 $a$ 的
       奖励差距。当 $\beta \to 0$ 时，$\pi(a) / \pi_{\textrm{ref}}(a)$
       在前向惩罚下消失得多快，在反向惩罚下又有多快？
    1. 对五动作老虎机 `p_ref`, `r`，用对 $m$ 的二分法计算前向
       最优解。对每种惩罚，找出最优解的期望奖励为 $2.9$ 的
       $\beta$，并逐动作比较两个最优解。哪些动作在前向惩罚下
       得到更多概率？这与 :numref:`subsec_kl_direction`
       有何吻合？
   :exlabel:`ex_regularized-forward-kl-penalty`

[Discussions](https://d2l.discourse.group/t/36803)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §15.3]{.kicker}

KL 正则化策略优化与奖励劫持<br>**Bradley–Terry 偏好 · 势函数塑形不变性 · Goodhart 定律 · 指数倾斜最优解 · 软价值迭代**
:::
:::

::: {.slide title="当奖励必须从比较中学习"}
[Motivation]{.kicker}

::: {.cols .vc}
::: {.col}
- **RLHF 流程：** 展开参考策略 $\pi_{\textrm{ref}}$，用成对人类比较 $\tau \succ \tau'$ 拟合奖励模型 $\hat{r}$，再针对 $\hat{r}$ 优化策略。
- **奖励劫持（Goodhart 定律）：** 由于 $\hat{r}$ 仅在 $\pi_{\textrm{ref}}$ 的支撑集上准确，未正则化的策略会利用支撑集外的盲区，除非用 $-\beta D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}})$ 加以锚定。
:::

::: {.col .fig .big}
@fig:ch15-drl-rlhf-pipeline
:::
:::
:::

::: {.slide title="带隐藏真实奖励的 4x4 网格世界基准"}
[Experimental Benchmark]{.kicker}

::: {.cols .vc}
::: {.col}
- 为了对照真值审计奖励学习与劫持，我们构造一个确定性 $4 \times 4$ 网格世界（$\gamma = 0.95$），从起始状态 $0$（S）到吸收目标 $15$（G，$+1.0$）：
  - 普通移动代价为 $-0.04$；进入两个**危险格**（$5$ 和 $6$）代价为 **$-1.50$**。
- 参考策略 $\pi_{\textrm{ref}}(a \mid s) \propto \exp(Q^*(s, a)/0.25)$ 有能力但犹豫：它避开危险通道（$p \approx e^{-6}$），在 $1{,}000$ 次推演中只有 $2$–$4$ 次进入危险格。
:::

::: {.col .fig}
![](../img/mdl-rl-reward-gridworld.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="用 Bradley–Terry 回归拟合奖励模型"}
[Preference Learning]{.kicker}

::: {.cols .vc}
::: {.col}
$$P(\tau \succ \tau') = \sigma\big(r(\tau) - r(\tau')\big) = \frac{1}{1 + e^{-(r(\tau) - r(\tau'))}}$$

- **折扣计数下的线性性：** 取 $c_{s,a}(\tau) = \sum_{t:(s_t,a_t)=(s,a)} \gamma^t$，轨迹回报为 $r(\tau) = \mathbf{c}(\tau)^\top \mathbf{r}$。
- **逻辑回归：** 在 $6{,}000$ 次比较上拟合 $\hat{\mathbf{r}}$ 等价于对计数差 $\mathbf{c}(\tau) - \mathbf{c}(\tau')$ 做 $L_2$ 正则化逻辑回归（$\lambda_{\textrm{wd}} = 0.02$）。
:::

::: {.col .fig}
@fig:ch15-drl-bradley-terry
:::
:::
:::

::: {.slide title="拟合奖励在何处准确、何处失效"}
[Support Coverage]{.kicker}

考察全部 64 个状态-动作对上的拟合奖励 $\hat{r}$，可见采样充分区域与稀疏区域之间界限分明：

@!regularized-preferences-and-bradley-terry-2

::: {.d2l-note .warn}
**稀疏数据盲区：** 由于进入危险格（$5$ 和 $6$）的移动在 $1{,}000$ 个回合中只出现 $2$–$4$ 次，权重衰减使其拟合奖励保持在 **$0.00$** 附近，而非真实代价 **$-1.50$**。
:::
:::

::: {.slide title="为什么比较看不到基于势函数的塑形"}
[Identifiability & Shaping]{.kicker}

为什么 46 个高频访问的 `core` 状态-动作对上 RMS 误差高达 $0.193$，而普通单步代价只有 $0.04$？

- **势函数塑形不变性：** 加上 $\gamma \Phi(s') - \Phi(s)$（取 $\Phi(\textrm{goal}) = 0$）会在每条从 $s_0$ 到目标的轨迹上望远镜式相消，使每个回报 $r(\tau)$ 平移同一常数 $-\Phi(s_0)$。
- 在任何比较 $r(\tau) - r(\tau')$ 中，常数平移 $-\Phi(s_0)$ 完全相消，因此成对偏好只能把 $r$ 辨识到相差一个势函数 $\Phi$ 的程度：

@!regularized-what-the-comparisons-cannot-see

- 权重衰减选出最小范数代表元（$\Phi(0) \approx 0.78$），把普通移动定价为 $\approx -0.08$——从而让未测量的危险移动（$\hat{r} \approx 0$）看起来比普通步*更便宜*。
:::

::: {.slide title="奖励劫持的实例：穿过危险格"}
[Goodhart's Law]{.kicker}

当我们在拟合奖励 $\hat{r}$ 上运行精确价值迭代（`plan`），并分别在 $\hat{r}$ 与隐藏的真实奖励 $r^*$ 下评估所得确定性策略时：

@!regularized-reward-hacking-and-goodhart

- **利用盲区：** 在 $\hat{r}$ 下，径直穿过两个危险格的最短路径 $0 \to 1 \to 5 \to 6 \to 7 \to 11 \to 15$ 得分 $-0.03$（优于真实最优路径的 $-0.24$），但在 $r^*$ 下只得到灾难性的 **$-2.11$**。
- 在 24 个独立偏好数据集上，基于 $\hat{r}$ 的规划有 19 个会穿过危险格，另有 4 个会无限循环。
:::

::: {.slide title="单步决策的 KL 正则化目标"}
[KL Regularization]{.kicker}

::: {.cols .vc}
::: {.col}
$$\max_{\pi}\ \mathbb{E}_{a \sim \pi}\big[r(a)\big] - \beta\, D_{\textrm{KL}}\big(\pi \Vert \pi_{\textrm{ref}}\big)$$

- **指数倾斜最优解：** 对任意 $\beta > 0$，$\pi^\star(a) = \frac{1}{Z}\,\pi_{\textrm{ref}}(a)\,e^{r(a)/\beta}$，配分函数 $Z = \sum_{a'} \pi_{\textrm{ref}}(a')\,e^{r(a')/\beta}$。
- **精确最优值：** 由 Gibbs 不等式，任意策略 $\pi$ 的目标值为 $\beta \log Z - \beta D_{\textrm{KL}}(\pi \Vert \pi^\star) \le \beta \log Z$。
:::

::: {.col .fig}
@fig:ch15-drl-exponential-tilt-flow
:::
:::
:::

::: {.slide title="在不同温度下可视化指数倾斜"}
[倾斜的几何]{.kicker}

::: {.cols .vc}
::: {.col}
- 最优策略 $\pi^\star(a) \propto \pi_{\textrm{ref}}(a) e^{r(a)/\beta}$ 是对参考分布的**重加权**，而非仅按奖励排序动作：
  - **支撑保持：** 任何满足 $\pi_{\textrm{ref}}(a) = 0$ 的动作都保持 $\pi^\star(a) = 0$，与 $r(a)$ 无关。
  - **温和倾斜（$\beta = 2$）：** $\pi_{\textrm{ref}}$ 在 $a_2$ 处的下凹保留到了 $\pi^\star$ 中（$D_{\textrm{KL}} = 0.15\text{ nats}$）。
  - **强倾斜（$\beta = 0.2$）：** 概率质量集中于最高奖励动作 $a_5$（$D_{\textrm{KL}} = 1.84\text{ nats}$）。
:::

::: {.col .fig}
![](../img/mdl-rl-kl-tilting.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="对照指数梯度法的数值验证"}
[Verification]{.kicker}

运行迭代指数梯度上升 $\pi \leftarrow \pi \odot \exp\big(\eta(r - \beta \log(\pi/\pi_{\textrm{ref}}))\big)$，可在机器精度内确认闭式解 $\pi^\star$ 与对数配分值 $\beta \log Z$：

@!regularized-the-proposition-1

@!regularized-the-proposition-2
:::

::: {.slide title="闭式解的四个结构性推论"}
[Unifying Properties]{.kicker}

| 性质 / 极限 | $\pi^\star(a) = \pi_{\textrm{ref}}(a) e^{r(a)/\beta} / Z$ 的数学特化 | 对强化学习的含义 |
| :--- | :--- | :--- |
| **1. 无正则极限（$\beta \to 0$）** | 集中于 $\operatorname{argmax}_{a \in \textrm{supp}(\pi_{\textrm{ref}})} r(a)$ | 无惩罚时最优策略是确定性的 |
| **2. 强惩罚（$\beta \to \infty$）** | $\pi^\star(a) \to \pi_{\textrm{ref}}(a)$，$D_{\textrm{KL}} \to 0$ | $\beta$ 从 $\pi_{\textrm{ref}}$ 平滑插值到贪心 argmax |
| **3. 均匀参考（$\pi_{\textrm{ref}} = 1/|\mathcal{A}|$）** | $-D_{\textrm{KL}}(\pi \Vert \textrm{unif}) = H(\pi) - \log |\mathcal{A}| \implies \pi^\star = \textrm{softmax}(r/\beta)$ | 最大熵 RL（§{sec_sac} SAC）与 Boltzmann 探索 |
| **4. 贝叶斯变分形式** | 先验 $\pi_{\textrm{ref}}(a) \times$ 似然 $e^{r(a)/\beta} / Z = \textrm{后验 } \pi^\star(a)$ | 控制即推断与直接偏好优化（§{sec_rl_sequences}） |
:::

::: {.slide title="凹的奖励-散度前沿"}
[Pareto Frontier]{.kicker}

::: {.cols .vc}
::: {.col}
- 让 $\beta$ 从 $10^{1.5}$ 扫到 $10^{-1.5}$，可描出**奖励-散度前沿**：在每档 KL 预算 $D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}})$ 下可达的最大期望奖励。
- 该前沿严格递增且为凹，斜率为 $\beta$，终点为 $\log(1/\pi_{\textrm{ref}}(a^*)) = \log(1/0.15) = 1.90\text{ nats}$。
- **Best-of-$N$ 采样：** 从 $\pi_{\textrm{ref}}$ 抽取 $N$ 个样本并保留得分最高者，沿同一轴移动，满足 $D_{\textrm{KL}} \le \log N - (N-1)/N$（$N=16$ 时约 $1.83\text{ nats}$）。
:::

::: {.col .fig}
@!regularized-four-consequences-3
:::
:::
:::

::: {.slide title="信赖域与固定参考惩罚及 KL 方向"}
[Critical Distinctions]{.kicker}

::: {.cols .vc}
::: {.col}
- **移动信赖域（§{sec_ppo}）与固定惩罚（§{sec_regularized}）：** 惩罚与*上一次迭代* $\pi_k$ 的散度会累积倾斜 $\pi_k(a) \propto \pi_{\textrm{ref}}(a) e^{k\,r(a)/\tilde{\beta}}$，最终仍收敛到贪心 argmax；只有**冻结的** $\pi_{\textrm{ref}}$ 才能改变终点。
- **反向与正向 KL：** 反向 KL $D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}})$ 以指数方式抑制差动作（$\propto e^{-\Delta(a)/\beta}$），而正向 KL 保留线性下界（$\approx \beta / \Delta(a)$）。
:::

::: {.col .fig .big}
@fig:ch15-drl-trust-vs-anchor
:::
:::
:::

::: {.slide title="多步决策：为何按软价值倾斜？"}
[从老虎机到 MDP]{.kicker}

在每一步都计入 $-\beta D_{\textrm{KL}}(\pi(\cdot \mid s_t) \Vert \pi_{\textrm{ref}}(\cdot \mid s_t))$ 的序贯 MDP 中，下一状态 $s'$ 值多少？

- **两步示例：** 设 $\beta = 2$ 的五动作决策是最后一步：其最优动作支付 $r_{\max} = 3.0$，但该处受惩罚的最优策略只得到软价值 $V_{\textrm{next}} = \beta \log Z = 1.44$。
- 再早一步，智能体在进入该状态（$r=0$）与停止（$r=2$）之间选择：

@!regularized-one-step-before-the-end

- **要点：** 若按硬最大值 $3.0$ 倾斜第一个决策，会过于频繁地进入并损失目标值（$1.592 < 1.740$）。每一步都必须按**软价值** $\beta \log Z$ 倾斜，它同时计入全部未来奖励*与*未来 KL 惩罚。
:::

::: {.slide title="马尔可夫决策过程中的软价值迭代"}
[软贝尔曼回溯]{.kicker}

每个状态的闭式解把价值迭代中的硬 $\max_a$ 替换为参考加权的 **log-sum-exp**：

$$V_\beta(s) = \beta \log \sum_a \pi_{\textrm{ref}}(a \mid s)\, e^{Q_\beta(s, a)/\beta}, \qquad Q_\beta(s, a) = r(s, a) + \gamma \sum_{s'} P(s' \mid s, a)\, V_\beta(s')$$

@regularized-soft-value-iteration

::: {.d2l-note .rule}
由于 $m_\beta(Q) = \beta \log \sum_a \pi_{\textrm{ref}}(a) e^{Q(a)/\beta}$ 单调且平移等变（$m_\beta(Q + c) = m_\beta(Q) + c$），软贝尔曼算子对每个 $\beta > 0$ 都是 $\|\cdot\|_\infty$ 下的 **$\gamma$-压缩**。
:::
:::

::: {.slide title="不同 KL 预算下的真实回报与拟合回报"}
[Overoptimization Curve]{.kicker}

::: {.cols .vc}
::: {.col}
- 在 36 个温度 $\beta \in [10^{-2.5}, 10^1]$ 上对拟合奖励 $\hat{r}$ 求解 `soft_v`，可描出经典的 **RLHF 过度优化曲线**（Gao 等，2023）：
  - **拟合回报（橙色）：** 随 $\beta$ 减小、轨迹 KL 增大而单调上升。
  - **真实回报（蓝色）：** 从 $-0.12$（$\pi_{\textrm{ref}}$）升至 **$3.7\text{ nats}$ 处的峰值 $+0.53$**（接近 $V^* = +0.59$），随后随策略进入未测量的危险通道而骤降至 **$-1.83$**。
:::

::: {.col .fig}
@!regularized-the-measurement-true-return-against-the-kl-budget
:::
:::
:::

::: {.slide title="概念检查：塑形、阈值与 Best-of-N"}
[检验你的理解]{.kicker}

根据本节理论完成这三道问题：

1. **提示基线不变性：** 在 LLM 偏好学习中，为何把 $r(x, y)$ 换成 $r(x, y) + f(x)$（$f(x)$ 为提示的任意函数）后，Bradley–Terry 似然与倾斜策略 $\pi^\star(y \mid x)$ 都完全不变？
2. **漏洞阈值：** 在提示 $x$ 上，参考策略偏好正常回答胜过"对冲"回答，对数几率差为 $4$（$\pi_{\textrm{ref}}(\textrm{hedge})/\pi_{\textrm{ref}}(\textrm{normal}) = e^{-4}$），但有缺陷的奖励模型给对冲多付 $+1$ 奖励。$\beta$ 取何值时 $\pi^\star$ 会偏好正常回答？
3. **选择 $\beta$：** 为何优化 $\hat{r}(s,a) - \beta D_{\textrm{KL}}$ 的算法无法仅凭自身训练指标发现真实回报的峰值？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 一次比较中的两个回答共享同一提示 $x$，故 $f(x)$ 在 $r(x,y) - r(x,y')$ 中相消；在 $\pi^\star(y \mid x)$ 中，$e^{f(x)/\beta}$ 被并入配分函数 $Z(x)$。
2. 倾斜后的几率为 $e^{-4} e^{1/\beta} < 1 \iff 1/\beta < 4 \iff \mathbf{\beta > 0.25}$。
3. 拟合回报 $\hat{J}(\pi_\beta)$ 在数学上必然随 $\beta$ 减小而单调上升；要发现真实峰值需要独立的留出评估器或验证器。
:::
:::

::: {.slide title="小结：KL 正则化与偏好优化"}
[Key Takeaways]{.kicker}

| 概念 / 组件 | 数学形式 | 主要作用与实际行为 |
| :--- | :--- | :--- |
| **Bradley–Terry 模型** | $P(\tau \succ \tau') = \sigma(r(\tau) - r(\tau'))$ | 由成对比较拟合奖励 $\hat{r}$，仅差一个势函数塑形 $\Phi$ |
| **奖励劫持** | $\operatorname{argmax}_\pi J_{\hat{r}}(\pi)$ | 利用 $\hat{r}$ 未能测得惩罚的低支撑状态-动作对 |
| **倾斜最优解（$\pi^\star$）** | $\pi^\star(a) = \pi_{\textrm{ref}}(a) e^{r(a)/\beta} / Z$ | $\mathbb{E}_\pi[r] - \beta D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}})$ 的精确最大化者，取值为 $\beta \log Z$ |
| **软贝尔曼回溯** | $V_\beta(s) = \beta \log \sum_a \pi_{\textrm{ref}}(a \mid s) e^{Q_\beta(s,a)/\beta}$ | $\gamma$-压缩，把 KL 正则化推广到序贯多步 MDP |
| **KL 预算权衡** | 适中的 $\beta$（网格世界中 $3.7\text{ nats}$） | 在分布外崩溃（$-1.83$）之前捕获真实提升（$+0.53$） |
:::
