# 基线与方差缩减
:label:`sec_baselines`

上一节中，我们按照每条轨迹的回报，等比例地抬高每个被采样动作的对数概率来训练策略，

$$\hat{u} = \frac{1}{n} \sum_{i=1}^n R(\tau_i) \sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t^i \mid s_t^i).$$

平均而言，这个估计是期望回报 $J(\theta)$ 的梯度。但在单次抽样中它并非如此：每次更新用四个回合时，在一个只训练了一部分的策略上，单次估计通常会偏离到梯度长度的三倍以上，而一个没有成功的批则完全不给出更新。其中的原因大多可以从权重上找到。在平静的冰面上，每个回报要么是零，要么是 $\gamma^{T-1}$，所以一个动作要么被忽略，要么被奖赏。成功回合中绕的弯路被抬高，而失败回合中踏进冰洞的那一步则永远不会被压低。

Williams 在 1992 年引入 REINFORCE 的论文中就看到了这个问题，并在那里提出了补救办法：在加权之前从回报中减去一个参考水平，即*基线* :cite:`Williams.1992`。统计学家称之为控制变量。减去一个你知道其均值的量，估计就会保持自己的均值，而方差却可能下降。本节从一个事实出发——策略自身动作的得分平均为零——推导出哪些量可以被减去，以及每个量能消除多少方差（以精确梯度为参照）。下一章的 actor-critic 方法，以及用来后训练语言模型的基于组的更新，都是这个估计量配上其他基线。

```{.python .input #baselines-setup}
%%tab jax
# Deterministic XLA kernels. On an accelerator XLA otherwise picks each
# matrix product's kernel by timing candidates, and kernels that add in
# different orders differ in the last bits; training runs at large step
# sizes can turn such differences into different outcomes. JAX reads
# XLA_FLAGS once, when it starts, so this cell runs before the imports.
import os
os.environ['XLA_FLAGS'] = (os.environ.get('XLA_FLAGS', '') +
                           ' --xla_gpu_deterministic_ops=true').strip()
```

```{.python .input #baselines-baselines-advantages-and-variance-reduction-1}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #baselines-baselines-advantages-and-variance-reduction-1}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #baselines-baselines-and-variance-reduction-1}
%%tab pytorch, jax
import gymnasium as gym
```

我们沿用平静的冰面、$\gamma = 0.95$ 以及 :numref:`sec_policygradient` 的 softmax 表。在平静的冰面上，每个动作都可见地影响回报；在湿滑的冰面上，成功多半靠运气，回报对任何单个动作都说明不了什么（在均匀起点处，:numref:`sec_policygradient` 发现，要达到同样的精度，那里的批必须大约大九倍）。每次更新使用四个回合，少到足以让方差的差异显现出来，而每个训练对比都跑二十个种子，在最大步长处则跑一百个。回合在 200 步后被截断。只有陷入循环的策略才会走那么久，而它的价值接近零，所以截断不会明显改变任何权重；没有截断的话，下文使用的大步长会产生长达数千步的回合。

```{.python .input #baselines-baselines-advantages-and-variance-reduction-2}
%%tab pytorch, jax
gamma, eta_v = 0.95, 0.1               # discount; value-table step size
num_updates, batch_episodes = 150, 4   # small batches, to expose variance
num_seeds = 20                         # twenty seeds per arm
num_seeds_large = 100                  # at the large step size, eta = 16
env = gym.make('FrozenLake-v1', is_slippery=False, max_episode_steps=200)
```

## 零均值恒等式

本节中的每种方法都改变得分的权重，同时必须保持均值不变。一个已在策略梯度定理证明中（:numref:`sec_policygradient`）用到的恒等式保证了这一点；我们在这里对所有可微策略陈述它。

### 零均值引理

对 softmax 表而言，动作 $a$ 在状态 $s$ 处的得分只有一块非零，位于状态 $s$ 的偏好上：

$$\frac{\partial \log \pi_\theta(a \mid s)}{\partial \theta_{s,a'}} = \mathbf{1}(a' = a) - \pi_\theta(a' \mid s).$$

对策略在 $s$ 处自身采取的动作取平均，指示函数平均为 $\pi_\theta(a' \mid s)$，与第二项相消。这一相消对每个可微策略都成立。

**引理.** 对每个状态 $s$，$\ \sum_{a \in \mathcal{A}} \pi_\theta(a \mid s)\ \nabla_\theta \log \pi_\theta(a \mid s) = 0$。

**证明.** $\sum_a \pi_\theta(a \mid s) \nabla_\theta \log \pi_\theta(a \mid s) = \sum_a \nabla_\theta\, \pi_\theta(a \mid s) = \nabla_\theta \sum_a \pi_\theta(a \mid s) = \nabla_\theta 1 = 0.$ $\blacksquare$

换句话说：在任何状态下，被采样动作的得分均值都为零。一个动作获得的概率质量，正是其他动作失去的。

### 条件恒等式

一个有用的推论稍强一些。假设 $c$ 是任何在智能体站到状态 $s_t$ 时就已确定的量：轨迹中较早收集的奖励、一个常数，或 $s_t$ 自身的函数。在轨迹前缀 $(s_0, a_0, r_0, \ldots, s_t)$ 的条件下，$c$ 已经固定，而动作 $a_t$ 仍然是随机的；又因为策略只查看 $s_t$，所以内层期望正是引理所覆盖的那个：

$$
\begin{aligned}
\mathbb{E}\big[ c\ \nabla_\theta \log \pi_\theta(a_t \mid s_t) \big] &= \mathbb{E}\Big[ c\ \underbrace{\mathbb{E}\big[ \nabla_\theta \log \pi_\theta(a_t \mid s_t) \mid s_0, a_0, \ldots, s_t \big]}_{=\,0 \textrm{ by the lemma}} \Big] \\
&= 0.
\end{aligned}
$$

因此，我们可以把 REINFORCE 估计量中的任何得分乘以这样的量，或从其权重中减去这样的量，而不会移动平均值。条件针对的是前缀：依赖于 $a_t$ 或其后发生的任何事情的量不在其中。

## 剩余回报、基线与控制变量

这个恒等式许可对第 $t$ 步的权重做两种操作：去掉在 $a_t$ 之前就已固定的项，以及减去一个在 $a_t$ 之前就已固定的量。两者都不移动均值。它们是否降低方差则是另一个问题。

### 剩余回报与因果性

在 REINFORCE 估计量中，第 $t$ 步的得分乘以整条轨迹的回报 $R(\tau_i)$，其中包含动作 $a_t^i$ 被抽出之前收集的奖励。这些奖励由前缀固定，所以由条件恒等式，它们与第 $t$ 步得分的乘积均值为零。去掉它们后剩下

$$\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim P(\cdot;\, \theta)} \Big[ \sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t \mid s_t)\ \sum_{t'=t}^{T-1} \gamma^{t'} r_{t'} \Big].$$

这就是*因果性*：动作可以影响未来，不能影响过去。内层和等于 $\gamma^t \hat{G}_t$，其中

$$\hat{G}_t = \sum_{t'=t}^{T-1} \gamma^{t'-t}\, r_{t'}$$

是自第 $t$ 步起的*剩余回报*，即回合余下部分的折扣回报。朴素估计量把一个 $T$ 项得分之和乘以一个本身是 $T$ 步之和的回报，所以当每一步都有奖励到来时，它的方差随回合长度迅速增长；去掉较早的奖励会缩短与每个得分相乘的那个和。不过，去掉一个均值为零的项本身并不会降低方差，因为被去掉的项可能与剩余部分相关；下文的测量两种结果都会出现。

各种实现（包括我们的）还会丢掉因子 $\gamma^t$，只用 $\hat{G}_t$ 给第 $t$ 步的得分加权：

$$\hat{u} = \frac{1}{n} \sum_{i=1}^n \sum_{t=0}^{T-1} \hat{G}_t^i\ \nabla_\theta \log \pi_\theta(a_t^i \mid s_t^i).$$
:eqlabel:`eq_rtg`

丢掉 $\gamma^t$ 并不是这个恒等式所许可的。它把对某状态的晚访问与早访问看得同样重，因此当 $\gamma < 1$ 时，:eqref:`eq_rtg` 的均值会偏离 $\nabla_\theta J$。:citet:`Thomas.2014` 在 actor-critic 算法中指出了这种偏差，:citet:`Nota.Thomas.2020` 则表明该更新根本不是任何目标的梯度。在下文研究的策略上，偏斜约为八度（余弦为 $0.991$），均值长度约为 $1.4$ 倍（练习 :exref:`ex_baselines-reward-to-go-taken-apart`）。我们保留这一惯例——建立在估计量之上的方法共享它——并测量两个版本。

每一步的剩余回报都可以由每个回合一次反向扫描得到，$\hat{G}_t = r_t + \gamma \hat{G}_{t+1}$，从最后一步之后的零开始。`backward_scan` 对任意向量与因子（后面的小节会以其他因子扫描其他量）在 :numref:`sec_policygradient` 的 `Batch.episodes` 报告的每个回合上执行这一递推，而 `reward_to_go` 以因子 $\gamma$ 把它作用于奖励：

```{.python .input #baselines-reward-to-go-and-causality}
%%tab pytorch, jax
@d2l.add_to_class(d2l.Batch)  #@save
def backward_scan(self, x, factor):
    """y_t = x_t + factor * y_{t+1}, restarted at every episode boundary."""
    y = np.zeros_like(x)
    for ep in self.episodes():
        running = 0.0
        for t in reversed(range(ep.start, ep.stop)):
            running = x[t] + factor * running
            y[t] = running
    return y

@d2l.add_to_class(d2l.Batch)  #@save
def reward_to_go(self, gamma):
    """G_t: the discounted return of the rest of its episode, by one scan."""
    return self.backward_scan(self.rew, gamma)
```

### 基线

第二种操作是相减。任何由截至 $s_t$ 的轨迹前缀决定的量 $b$，无论是常数还是当前状态的函数 $b(s_t)$，都可以从剩余回报中减去：

$$\hat{u} = \frac{1}{n} \sum_{i=1}^n \sum_{t=0}^{T-1} \big( \hat{G}_t^i - b(s_t^i) \big)\ \nabla_\theta \log \pi_\theta(a_t^i \mid s_t^i).$$
:eqlabel:`eq_pg_baseline`

这样的 $b$ 称为*基线*。多出来的项是 $b(s_t)$ 乘以得分，由条件恒等式其均值为零，所以 :eqref:`eq_pg_baseline` 与 :eqref:`eq_rtg` 有相同的均值。

在湖面上，剩余回报没有负值，所以没有基线时，被采样的动作永远不会被压低。减去一个接近典型剩余回报的值，会给出比典型更好的延续以正权重，给出更差的延续以负权重。如果均值没有改变，学习又如何会改变？通过方差，这正是下一小节要计算的。那么为什么不减去 $Q(s_t, a_t)$ 的估计呢——它才是权重的最佳预测者？因为它依赖 $a_t$，恒等式不再适用，均值会移动（练习 :exref:`ex_baselines-admissible`）。

### 控制变量

基线相减是蒙特卡洛估计中一种一般方法的实例。假设我们要求 $\mathbb{E}[X]$，而每个样本还包含一个与之相关的量 $Y$，其期望已知。对任意标量 $c$，定义

$$X_c = X - c\, \big( Y - \mathbb{E}[Y] \big).$$
:eqlabel:`eq_control_variate`

由于 $\mathbb{E}[Y-\mathbb{E}[Y]]=0$，对每个 $c$，估计量 $X_c$ 的期望都与 $X$ 相同。它的方差为

$$\textrm{Var}(X_c) = \textrm{Var}(X) - 2c\, \textrm{Cov}(X, Y) + c^2\, \textrm{Var}(Y),$$

这是 $c$ 的二次函数，其最小值在

$$c^* = \frac{\textrm{Cov}(X, Y)}{\textrm{Var}(Y)}.$$

把 $c^*$ 代回，方差降为 $(1 - \mathrm{corr}^2)\, \textrm{Var}(X)$，其中 $\mathrm{corr}$ 是 $X$ 与 $Y$ 之间的相关系数。强相关允许大幅缩减：当 $\mathrm{corr}=0.9$ 时方差下降约五倍，而当 $\mathrm{corr}=0$ 时保持不变。量 $Y$ 称为 $X$ 的*控制变量*。

对策略梯度而言，取 $X = \hat{G}_t\, \nabla_\theta \log \pi_\theta(a_t \mid s_t)$、$Y = \nabla_\theta \log \pi_\theta(a_t \mid s_t)$。由引理 $\mathbb{E}[Y\mid s_t]=0$，而 $c=b(s_t)$ 就回到 :eqref:`eq_pg_baseline`：基线是由得分构造的控制变量。最佳系数是 $c^*$，对每个状态分别计算；对向量值得分，内积取代乘积，给出练习 :exref:`ex_baselines-optimal-constant-baseline` 中的最优基线 $b^*$。:citet:`Greensmith.Bartlett.Baxter.2004` 为策略梯度发展了这套分析。

最小的例子显示了效应的大小。取 :numref:`fig_rl_score_ascent` 的一步问题：一个动作 $a$ 从 $\mu = 0$ 处的正态分布 $\mathcal{N}(a; \mu, 1)$ 中抽出，奖励为 $R(a)=0.4+2e^{-(a-2)^2/2}$。期望奖励是 $J = \mathbb{E}[R] = 0.92$，关于 $\mu$ 的得分是 $a - \mu = a$，而精确梯度是 $\mathrm{d}J/\mathrm{d}\mu = 0.52$。单样本估计 $R(a)\,a$ 具有这个均值，标准差为 $1.34$，是它所估计的量的两倍半还多。减去平均奖励，即 $(R(a) - 0.92)\,a$，把标准差降到 $0.69$。最佳常数是 $b^* = \mathbb{E}[R(a)\,a^2] / \mathbb{E}[a^2] = 1.18$，高于平均奖励，因为远离零的动作得分大，而且在这里奖励也大；它把没有基线时的方差留下 $1-\mathrm{corr}^2 = 0.23$（:numref:`fig_rl_variance_reduction`）。

![让得分函数估计量安静下来的两种方式。(a) 在多步回合中，动作之前收集的奖励与其得分的期望乘积为零，因此只剩下剩余回报 $\hat G_3$。(b) 在 :numref:`fig_rl_score_ascent` 的一步问题上，减去平均奖励把单样本估计的标准差从 $1.34$ 降到 $0.69$；两个直方图都截断在第 1 与第 95 百分位。(c) 方差作为常数基线 $b$ 的函数是抛物线，在 $b^* = 1.18$ 处最小，此时 $b = 0$ 处方差的 $0.23$ 仍然保留。](../img/mdl-rl-variance-reduction.svg)
:label:`fig_rl_variance_reduction`

### 优势与学习到的基线

在湖面上，一个常数无法拟合所有状态：目标旁边的格子期望剩余回报远高于起点。自然的状态相关基线是状态的价值。由 :numref:`sec_valueiter`，$V^\pi(s) = \sum_a \pi(a \mid s)\, Q^\pi(s, a)$，即策略对其各动作价值的平均。一个动作的*优势*衡量它比该平均好多少，

$$
A^\pi(s, a) = Q^\pi(s, a) - V^\pi(s), \qquad \mathbb{E}_{a \sim \pi(\cdot \mid s)} \big[ A^\pi(s, a) \big] = 0.
$$
:eqlabel:`eq_advantage`

由刚才陈述的关系，其均值为零。正的优势标记出在 $s$ 处胜过策略平均的动作。由于 $\mathbb{E}[\hat{G}_t \mid s_t, a_t] = Q^{\pi_\theta}(s_t, a_t)$，权重 $\hat G_t - V^{\pi_\theta}(s_t)$ 是所采取动作优势的一个样本，所以这一更新抬高胜过状态平均的动作，压低其余动作。

我们不知道 $V^{\pi_\theta}$，但可以从同样的批中估计它。维护一张表 $\hat{V}(s)$，并在每批之后把每个被访问状态的表项朝在那里观测到的剩余回报移动，

$$\hat{V}(s_t) \leftarrow \hat{V}(s_t) + \eta_V \big( \hat{G}_t - \hat{V}(s_t) \big),$$
:eqlabel:`eq_value_baseline`

步长为 $\eta_V$。这就是带基线的 REINFORCE :cite:`Williams.1992`。这张表通过对蒙特卡洛回报——完整回合的剩余回报值——做回归来拟合。若目标改由 $\hat{V}$ 自身一步之后的预测构建，就得到 :numref:`chap_deep_rl` 的 actor-critic 方法，其优势估计在完全不使用自举时就退化为 $\hat{G}_t - \hat{V}(s_t)$。

## 中心化、缩放与归一化

实践者常常对每批的权重做标准化，或把组内样本互相比较；每个实现都必须决定用什么去除一个求和后的损失。每种选择要么改变估计量，要么只改变其尺度，而两者很容易混淆。要区分它们，需要一个我们知道其精确梯度的固定策略。

我们完全按 :numref:`sec_policygradient` 的方式重建 `probe`，使用 `d2l.train_reinforce_tabular` 以及同样的十六次、每次十六个回合的更新。它的价值 $J(\theta)=V^{\pi_\theta}(s_0)$ 是 :numref:`sec_valueiter` 的线性系统 $V = r_\pi + \gamma P_\pi V$ 的解的第一个表项，其中 $P_\pi(s' \mid s) = \sum_a \pi_\theta(a \mid s)\, P(s' \mid s, a)$、$r_\pi(s) = \sum_a \pi_\theta(a \mid s)\, r(s, a)$。`probe.probs` 从探针中读出 $\pi_\theta$，`mdp.policy_value(pi_np)` 在 NumPy 中求解该系统并返回每个状态上的 $V^{\pi_\theta}$，即精确的状态基线：

```{.python .input #baselines-centering-scaling-and-normalization-1}
%%tab pytorch, jax
mdp = d2l.TabularMDP.from_gym(env, gamma)
probe = d2l.Policy.tabular(16, 4)        # the probe of sec_policygradient
list(d2l.train_reinforce_tabular(probe, env, gamma, 3, num_updates=16))
pi_np = probe.probs(16, 4)
V_pi = mdp.policy_value(pi_np)           # the exact state baseline
```

`exact_gradient` 在探针的偏好表处对 :numref:`sec_policygradient` 的 `d2l.policy_objective` 求导——那是用框架数组写出的同一个系统。它以奖励表 `r` 为参数，所以稍后也能服务于修改过的奖励：

```{.python .input #baselines-estimator-hygiene}
%%tab pytorch
theta_probe, P = probe.policy.weight.detach(), torch.as_tensor(mdp.P).float()

def exact_gradient(r):
    """grad J at the probe for the rewards r[s, a], flattened."""
    return torch.func.grad(d2l.policy_objective)(
        theta_probe, P, torch.as_tensor(r).float(), gamma).numpy().ravel()

g_exact = exact_gradient(mdp.r)
print(f'J(theta) = {V_pi[0]:.3f}, |grad J| = {np.linalg.norm(g_exact):.3f}')
```

```{.python .input #baselines-estimator-hygiene}
%%tab jax
theta_probe, P = probe.policy.embedding[...], jnp.asarray(mdp.P, jnp.float32)

def exact_gradient(r):
    """grad J at the probe for the rewards r[s, a], flattened."""
    return np.asarray(jax.grad(d2l.policy_objective)(
        theta_probe, P, jnp.asarray(r, jnp.float32), gamma)).ravel()

g_exact = exact_gradient(mdp.r)
print(f'J(theta) = {V_pi[0]:.3f}, |grad J| = {np.linalg.norm(g_exact):.3f}')
```

打印出的 $J(\theta) = 0.313$ 对应最好可能的 $\gamma^5 \approx 0.77$，它正是 :numref:`sec_policygradient` 中探针的价值。它的精确梯度是下文每项测量的参照。

### 批中心化与方差缩放

一个常见的变体在每个批内对剩余回报值做标准化。收集当前批中的每个 $\hat{G}_t^i$，计算它们的均值 $\bar{R}$ 与标准差 $\sigma$，并用

$$\tilde{G}_t^i = \frac{\hat{G}_t^i - \bar{R}}{\sigma + 10^{-8}}$$
:eqlabel:`eq_pg_normalized`

替代 $\hat{G}_t^i$，其中常数 $10^{-8}$ 避免除以零。减去 $\bar{R}$ 是一种基线：它改变样本的相对权重，并可能改变估计的方向。由于 $\bar{R}$ 来自同一个批，它微弱地依赖被采样的动作；下一小节为逐轨迹权重计算由此产生的偏差，练习 :exref:`ex_baselines-batch-centering` 则为这里使用的逐步骤权重计算。

除以 $\sigma + 10^{-8}$ 把整个批估计乘以同一个正数，所以在批内它起的是适应奖励离散程度的步长作用，而不是基线。跨批来看，这个因子是随机的且与批相关，所以期望更新也会偏斜；练习 :exref:`ex_baselines-sigma-objective` 推导了 $\sigma$ 随提示不同而变化的相关效应。在湖面上，$0\leq\hat{G}_t\leq1$ 蕴含 $\sigma\leq1/2$，因此在固定步长下，归一化所走的步至少是中心化的两倍长；下文测得约为三倍。`standardize` 实现了 :eqref:`eq_pg_normalized`：

```{.python .input #baselines-centering-is-a-baseline-dividing-by-sigma-is-a-step-size-rescaling}
%%tab pytorch, jax
def standardize(x, eps=1e-8):  #@save
    """Center a NumPy batch of weights and divide by its standard deviation
    (NumPy's std, which divides by the batch size)."""
    return (x - x.mean()) / (x.std() + eps)
```

### 留一基线
:label:`subsec_leave_one_out`

批均值包含它所要减去的那个样本本身。留一中心化通过把*其他*轨迹的均值作为每条轨迹的基线，消除这种自我依赖，

$$b_i = \frac{1}{n-1} \sum_{j \neq i} R(\tau_j).$$

轨迹是独立抽出的，所以 $b_i$ 与轨迹 $i$ 独立，条件零均值恒等式无需任何修正即可适用：该估计量在任何批大小下都无偏。它的权重是用 $\bar{R}$ 中心化的权重再缩放，

$$R_i-b_i=\frac{n}{n-1}(R_i-\bar{R}),$$

所以对逐轨迹权重做朴素中心化会把估计量的均值乘以 $(n-1)/n$，在 $n = 2$ 时是一半。我们在一个小到可以枚举的问题上验证这两个论断：两个按顺序访问的状态、每个状态两个动作、奖励来自一张表。`leave_one_out` 计算一个批的权重 $R_i - b_i$：

```{.python .input #baselines-leave-one-out}
%%tab pytorch, jax
def leave_one_out(R):
    """R_i - b_i, with b_i the mean of the other n - 1 returns: n/(n-1)
    times the centered returns."""
    return (R - R.mean()) * len(R) / (len(R) - 1)
```

下一个单元从四种可能的轨迹计算精确梯度 `g`，并计算两个估计量在所有十六个有序的二元素批上的精确均值：

```{.python .input #baselines-the-leave-one-out-baseline-2}
%%tab pytorch, jax
rng = np.random.default_rng(0)
th = rng.standard_normal((2, 2))               # a generic two-state table
pi2 = np.exp(th) / np.exp(th).sum(1, keepdims=True)
r2 = np.array([[0.3, 1.0], [0.6, 0.1]])        # r[s, a]; s0 -> s1 -> done
trajs = [(a0, a1) for a0 in range(2) for a1 in range(2)]
p = np.array([pi2[0, a0] * pi2[1, a1] for a0, a1 in trajs])
R = np.array([r2[0, a0] + r2[1, a1] for a0, a1 in trajs])
S = np.zeros((4, 2, 2))                        # the score of each trajectory
for i, (a0, a1) in enumerate(trajs):
    S[i] = -pi2
    S[i, 0, a0] += 1
    S[i, 1, a1] += 1
g = (p[:, None, None] * R[:, None, None] * S).sum(0)    # exact gradient
u_loo = u_cen = 0.0
for i in range(4):
    for j in range(4):                         # every batch of n = 2
        w, wc = leave_one_out(R[[i, j]]), R[[i, j]] - R[[i, j]].mean()
        u_loo += p[i] * p[j] * (w[0] * S[i] + w[1] * S[j]) / 2
        u_cen += p[i] * p[j] * (wc[0] * S[i] + wc[1] * S[j]) / 2
print(f'E[leave-one-out] equals the exact gradient: {np.allclose(u_loo, g)}')
print(f'E[centered] equals (n-1)/n of it:           {np.allclose(u_cen, g / 2)}')
```

两个恒等式都精确到机器精度。:citet:`Kool.Hoof.Welling.2019` 为每个输入取多个样本的 REINFORCE 提出了留一基线，而它现在以 RLOO 之名用于后训练语言模型 :cite:`Ahmadian.Cremer.Galle.ea.2024`：对某个提示采样 $n$ 个回答，每个回答用其奖励减去其他 $n-1$ 个回答的平均奖励来加权。

### 把组当作批
:label:`subsec_baselines_group`

在湖面上，每个回合都从同一个格子开始，所以一个批均值对它们统统适用。:numref:`sec_mdp` 的检查器任务则不同：四个算术提示、九个共享的候选回答，以及一个对正确答案付一分的检查器；参考策略以 $0.062$ 的概率成功，而任何策略都无法超过 $0.5$，因为有两个提示没有正确的候选。每个提示都是自己的起始状态，各有自己的成功率，所以基线必须按提示给出。:numref:`sec_policygradient` 的 `verifier_step` 对每个提示采样 $K$ 个回答，并用 $K$ 个奖励的某个函数给每个回答 $y$ 的得分 $\mathbf{e}_y - \pi(\cdot \mid x)$ 加权。针对一个提示的这 $K$ 个回答——即*组*——提供基线。

当奖励为零和一时，按组均值中心化的形式很简单。如果 $K$ 个回答中有 $k$ 个正确，组均值就是 $k/K$，于是正确的回答得到权重 $1 - k/K$，错误的回答得到 $-k/K$。没有基线时，错误回答的权重为零；现在它被压低，而且策略在该提示上越是已经经常成功，压得越狠。再除以组的标准差 $\sqrt{\hat p(1 - \hat p)}$（其中 $\hat p = k/K$），两个权重就变成

$$+\sqrt{\frac{1-\hat p}{\hat p}} \quad \textrm{and} \quad -\sqrt{\frac{\hat p}{1-\hat p}}.$$

当 $K = 16$、有两个正确答案时，每个正确回答得到约 $+2.65$，每个错误回答得到约 $-0.38$：难题上的稀缺成功获得了很大的推动。如果组内每个回答得分都相同——全错或全对——就没有可比的东西，每个回答的权重都是零；:numref:`sec_exploration` 统计过这种情况发生的频率。

回答 $j$ 在其组内的标准化权重为

$$\hat{A}_j = \frac{r_j - \bar{R}}{\sigma + 10^{-8}},$$

其中 $\bar{R}$ 与 $\sigma$ 是组内 $K$ 个奖励的均值与标准差。它是 :eqref:`eq_pg_normalized` 的逐轨迹形式，以提示为起始状态、以组为批：标准化的是每个回答的一个奖励，而不是每步的一个剩余回报。这就是组相对策略优化（Group Relative Policy Optimization，GRPO）的权重 :cite:`Shao.Wang.Zhu.ea.2024`，而 `group_step` 就是以 `standardize` 作为加权的 `verifier_step`：

```{.python .input #baselines-the-leave-one-out-baseline-1}
%%tab pytorch, jax
def group_step(task, theta, K, reward, rng, lr=2.0):  #@save
    """verifier_step with the group-normalized weight (GRPO): the rewards
    of each prompt's K responses, standardized within the group."""
    return d2l.verifier_step(task, theta, K, reward, rng, standardize, lr)
```

组均值包含回答自身的奖励，所以按留一的计算，期望的组中心化更新是梯度的 $(K-1)/K$。我们在二元组上不带 $\sigma$ 除法地精确验证这一点。该单元计算每个回答的得分（`Sv`）、每个提示成功率的精确梯度（写成九项之和 $\sum_y \pi(y \mid x)\, r(x, y)\, (\mathbf{e}_y - \pi(\cdot \mid x))$，`gv`），以及中心化更新在所有有序回答对上的精确均值（`u`）：

```{.python .input #rl-sequences-the-group-is-the-baseline-3}
%%tab pytorch, jax
task = d2l.VerifierTask()                  # the instance of sec_mdp
K, pi, Rv = 2, task.policy(task.theta_ref), task.R
Sv = np.eye(len(task.resp))[None, :, :] - pi[:, None, :]  # eq_softmax_score
gv = np.einsum('xy,xy,xyv->xv', pi, Rv, Sv)          # the exact gradient
u = np.zeros_like(gv)
for y1, y2 in np.ndindex(len(task.resp), len(task.resp)):  # groups of K = 2
    w = (Rv[:, y1] - Rv[:, y2]) / 2                  # reward minus group mean
    u += (pi[:, y1] * pi[:, y2] * w)[:, None] * (Sv[:, y1] - Sv[:, y2]) / K
print(f'E of the group-centered update is (K-1)/K of the gradient: '
      f'{np.allclose(u, gv * (K - 1) / K)}')
print(f'rescaled by K/(K-1), leave-one-out, it is exact: '
      f'{np.allclose(u * K / (K - 1), gv)}')
```

这个偏差影响多大？当 $K=1$ 时因子为零：组均值等于回答自身的奖励，每个权重都是零，策略永远不动，尽管它的梯度并不为零。当 $K \geq 2$ 时，因子只是缩小步长。扫描把预算固定为每个提示 $6{,}400$ 个被打分的回答，所以更小的组需要更多步（$K = 2$ 时 $3{,}200$ 步，$K = 32$ 时 $200$ 步）：

```{.python .input #rl-sequences-the-group-is-the-baseline-2}
%%tab pytorch, jax
budget = 6400                    # scored responses per prompt, matched
for K in (1, 2, 4, 8, 32):
    rng, theta = np.random.default_rng(1), task.theta_ref.copy()
    for _ in range(budget // K):
        theta = group_step(task, theta, K, task.verify, rng)
    print(f'K = {K:2d}: success of a sampled response '
          f'{task.success(task.policy(theta)):.3f}')
```

如预测的那样，$K=1$ 时策略保持参考得分 $0.062$；而每个 $K\geq2$ 都在同样的预算内达到 $0.5$ 的天花板，我们尝试的十个种子无一例外。组提供了按提示的比较，否则这要由学到的价值表来提供。按提示除以 $\sigma$ 还有一个这个实例没有显示的进一步效应：它改变更新偏爱哪些提示（练习 :exref:`ex_baselines-sigma-objective`）。

### 损失除数
:label:`subsec_pg_loss_divisor`

:eqref:`eq_rtg` 中的双重和遍历回合与步骤，而实现必须用它除以某个东西。除以回合数 $n$ 就得到那个方程。除以总步数会把每个批按回合平均长度的倒数重新缩放，而这个长度随策略改进而变化。把每个回合除以其自身长度会重新加权各回合，并可能改变方向。固定常数只改变尺度。我们在一批四个长度不同的回合上计算全部四种；`agg` 用 :numref:`sec_policygradient` 的 `d2l.tabular_score` 在策略 `pi` 下对批 `b` 的得分求和，每个得分乘以它的剩余回报再乘以逐步骤因子 `scale`：

```{.python .input #baselines-summing-over-episodes-of-different-lengths}
%%tab pytorch, jax
b = d2l.rollout(env, probe.act, 4, np.random.default_rng(6))
G, T = b.reward_to_go(gamma), np.diff(b.ep_ends, prepend=0)
print(f'episode lengths {T}, successes {int(b.rew.sum())}')

def agg(b, G, pi, scale):  # sum_t scale_t G_t score_t
    return d2l.tabular_score(b.obs, b.act, G * scale, pi).ravel()

grads = {'episodes': agg(b, G, pi_np, np.full(len(b), 1 / len(T))),
         'own length': agg(b, G, pi_np, np.repeat(1 / T, T) / len(T)),
         'total steps': agg(b, G, pi_np, np.full(len(b), 1 / len(b))),
         'a constant': agg(b, G, pi_np, np.full(len(b), 1 / 32))}
for k, u in grads.items():
    cos = u @ grads['episodes'] / (np.linalg.norm(u)
                                   * np.linalg.norm(grads['episodes']))
    print(f'{k:>12}: |grad| = {np.linalg.norm(u):.3f}, '
          f'cos to episodes = {cos:.3f}')
```

四个梯度中有三个彼此平行，大小相差一个数量级；按长度缩放的版本则偏离其余三个。:numref:`sec_imitation` 的 `policy_step` 除以总步数，即第三种选择，所以下文的训练循环会重新缩放其权重以回到第一种。语言模型训练面临同样的选择，只是以回答为回合、以词元为步骤：GRPO 把每个回答除以其自身长度，DAPO 除以词元总数 :cite:`Yu.Zhang.Zhu.ea.2025`，而 Dr. GRPO 除以一个常数——这是唯一能让每个批都乘以同一个因子重新缩放的选择 :cite:`Liu.Chen.Li.ea.2025`。

## 五个估计量的比较

现在，对第 $t$ 步的得分我们有五种加权方式。其中哪些能降低方差，又降低多少？我们先在精确梯度已知的固定策略上回答，然后在训练中回答。

### 冻结策略下的估计量
:label:`subsec_five_estimators`

五种加权是：

1. **轨迹回报** $R(\tau)$，即本节开头展示的无偏 REINFORCE 估计量。
2. **剩余回报** $\hat{G}_t$，如 :eqref:`eq_rtg`，丢掉了因子 $\gamma^t$。
3. **中心化**的剩余回报 $\hat{G}_t - \bar{R}$，其中 $\bar{R}$ 是批内各步的均值。
4. **归一化**的剩余回报 :eqref:`eq_pg_normalized`。
5. **价值基线** $\hat{G}_t - V(s_t)$：在固定策略下是线性求解得到的精确 $V^{\pi_\theta}$，在这里我们算得起；在训练中则是 :eqref:`eq_value_baseline` 的学到的表 $\hat{V}$。

第六行，**因果**，用 $\gamma^t \hat{G}_t$ 给第 $t$ 步的得分加权，即因果性论证给出的无偏估计量；它把去掉过去的奖励与去掉 $\gamma^t$ 分离开来。

固定探针不动，我们抽出 $2{,}000$ 个各含四个回合的批，并在每个批上计算每个估计量。`estimate` 用 `d2l.tabular_score` 对一个批的加权得分求和并除以回合数，与 :eqref:`eq_rtg` 一致；`discounted` 把每个剩余回报乘以 $\gamma^t$，$t$ 从其回合开始计数；`weightings` 把每个名字映射为批、其剩余回报与价值表的函数（`per_step` 把每个回合的回报重复到它的各步上）。`stats` 计算打印出的三列。`|mean|/|grad J|` 与 `cos` 给出估计量均值的尺度与方向：抽样均值相对于 $\nabla_\theta J$ 的长度，以及两者之间的余弦。`noise` 列是相对方差，即抽样协方差的迹除以它们自身均值的平方长度。它以每个估计量自身的均值为基准，因为归一化权重是中心化权重除以 $\sigma$，而一个被重新缩放的估计量不应因尺度而受罚。

```{.python .input #baselines-estimators-at-a-frozen-policy-1}
%%tab pytorch, jax
def estimate(b, w, pi):
    """One draw of the estimator: weighted scores, averaged over episodes."""
    return d2l.tabular_score(b.obs, b.act, w, pi).ravel() / len(b.ep_ends)

def discounted(b, G, gamma):
    """gamma^t G_t: reward-to-go with the factor gamma^t of the gradient kept."""
    t = np.concatenate([np.arange(ep.stop - ep.start) for ep in b.episodes()])
    return gamma ** t * G

weightings = {                   # V: exact V^pi here, the learned table later
    'return': lambda b, G, V: b.per_step(b.episode_returns(gamma)),
    'causal': lambda b, G, V: discounted(b, G, gamma),
    'reward-to-go': lambda b, G, V: G,
    'centered': lambda b, G, V: G - G.mean(),
    'normalized': lambda b, G, V: standardize(G),
    'value baseline': lambda b, G, V: G - V[b.obs]}

def stats(u, g):
    """The scale and direction of the mean of the draws u against g, and
    the variance of the draws relative to their own mean."""
    m = u.mean(axis=0)
    size_m, size_g = np.linalg.norm(m), np.linalg.norm(g)
    return (size_m / size_g, m @ g / (size_m * size_g),
            ((u - m) ** 2).sum(axis=1).mean() / (m @ m))
```

湖面只有一个奖励，位于终点，所以没有过去的奖励可去掉。为了看到因果性起作用，该单元用每次从存活格子移动收费 $0.1$ 的方式重复测量。每个被记录的步都是这样的移动，所以从批中每个奖励减去 $0.1$，就给出新奖励下的相同回合；`costly` 是核相同、奖励带费的 MDP，它提供精确梯度与 $V^\pi$：

```{.python .input #baselines-five-estimators-1}
%%tab pytorch, jax
step_cost = 0.1                  # charged for every move from a live cell
live = ~np.isin(env.unwrapped.desc.ravel(), [b'H', b'G'])
costly = d2l.TabularMDP(mdp.P, mdp.r - step_cost * live[:, None], gamma)
cases = {'lake': (0.0, g_exact, V_pi),
         'step cost': (step_cost, exact_gradient(costly.r),
                       costly.policy_value(pi_np))}
rng = np.random.default_rng(4)
batches = [d2l.rollout(env, probe.act, 4, rng) for _ in range(2000)]
for case, (c, g, V) in cases.items():
    bs = [d2l.Batch(b.obs, b.act, b.rew - c, b.next_obs, b.term, b.ep_ends)
          for b in batches]
    for k, fn in weightings.items():
        u = np.stack([estimate(b, fn(b, b.reward_to_go(gamma), V), pi_np)
                      for b in bs])
        scale, cos, noise = stats(u, g)
        print(f'{case:>9} {k:>14}: |mean|/|grad J| = {scale:.2f}, '
              f'cos = {cos:.3f}, noise = {noise:5.1f}')
```

在湖面上，回报行与因果行逐抽样完全一致：成功回合末尾只有一个奖励时，$\gamma^t \hat{G}_t = \gamma^{T-1}$ 在每一步都正是回报本身。剩余回报与它们只差在丢掉的 $\gamma^t$ 上，均值长度约为 $1.4$ 倍，余弦略低。一个无偏估计量在 $2{,}000$ 次抽样上平均，余弦接近 $0.997$，所以那一列显示的正是这种偏斜，几乎没有别的东西。噪声列给出的是用其他种子重复抽样时成立的排序：价值基线最安静，中心化与归一化次之且彼此一致，回报与剩余回报噪声最大。中心化消除剩余回报约 40% 的噪声，价值基线消除约一半。中心化还把均值缩短到剩余回报的约 0.8 倍，接近逐轨迹中心化的因子 $(n-1)/n = 3/4$。除以 $\sigma$ 把均值拉长约三倍，而把噪声留在中心化所处的位置，正如步长应有的作用。

有了逐移动收费，去掉过去的奖励在这里把回报的噪声削减了约三倍。但这并非必然。被去掉的项均值为零，却与剩余部分相关，而 $\textrm{Var}(X+Y) = \textrm{Var}(X) + \textrm{Var}(Y) + 2\,\textrm{Cov}(X, Y)$ 可以比 $\textrm{Var}(X)$ 更小：当每次移动收费 $0.01$ 时，去掉它们反而使噪声增加约六分之一（练习 :exref:`ex_baselines-reward-to-go-taken-apart`）。其他几行的排序也属于这个策略；在均匀策略下，中心化没有帮助（练习 :exref:`ex_baselines-variance-ordering`）。

### 训练中的步长与方差

训练会把许多步叠加起来，而步长也会参与其中。下面各实验组使用相同的种子，只在传给 `policy_step` 的权重上不同。它们用步长为 $\eta$ 的普通 SGD 更新，因为 Adam 会重新缩放每个坐标，从而部分抵消所研究的尺度差异。每次运行都按 :eqref:`eq_value_baseline` 更新 $\hat{V}$，尽管只有价值基线组使用它。`entropy` 把一个批各状态上的熵 $-\sum_a \pi(a \mid s) \log \pi(a \mid s)$（以 nat 为单位）取平均，所以每个状态按其被智能体访问的次数计权：

```{.python .input #baselines-step-size-and-variance-in-training-1}
%%tab pytorch, jax
def entropy(theta, obs):
    """Entropy of pi(.|s) in nats, averaged over the states the batch visited."""
    logp = theta - np.logaddexp.reduce(theta, axis=1, keepdims=True)
    return float(-(np.exp(logp) * logp).sum(axis=1)[obs].mean())
```

`train` 是用 `weightings` 之一与步长 `eta` 做普通 SGD 的 REINFORCE。它的其他参数是环境以及本节开头固定的设置。`policy_step` 对一个批的 $N$ 步取平均，而冻结表是在其 $n$ 个回合上取平均；把每个权重乘以 $N/n$ 就把前一种平均变成后一种，所以每个实验组跑的正是表中测量的那个估计量。没有这个因子时，有效步长会是 $\eta\, n/N$，它随回合变短而增大。给定 MDP 为 `exact` 时，`train` 用即将被更新的策略的精确 $V^{\pi_\theta}$ 取代学到的表，并在每次更新前像冻结策略时那样重新求解；我们把这个实验组称为*精确基线*。每次更新记录该批的成功率、参数步的长度，以及沿该批的熵。

:begin_tab:`pytorch`
`table` 把偏好表从策略中复制出来，`d2l.plain_sgd`（:numref:`sec_utils`）把策略的 Adam 优化器换成普通 SGD，而 `d2l.run_seeds`（:numref:`sec_utils`）对每个种子调用一次 `train` 并把结果堆叠起来：
:end_tab:

:begin_tab:`jax`
`train` 一次运行所有种子。每个种子保留自己的随机数生成器、环境与价值表，而 rollout 在种子上循环，因为环境在 Python 中一次只走一个状态。更新是单个 JAX 计算：`sgd_step` 是在一张偏好表上做普通 SGD 的 `policy_step`，`jax.vmap` 把它映射到种子的前导轴上，所以一次编译后的调用会更新每一张表。每个种子抽到的随机数与自己单独运行时相同：
:end_tab:

```{.python .input #baselines-five-estimators-2}
%%tab pytorch
def table(ac):
    """The policy's preference table, copied out to numpy."""
    return ac.policy.weight.detach().numpy().copy()
```

```{.python .input #baselines-five-estimators-2}
%%tab jax
def sgd_step(theta, obs, act, w, mask, eta):
    """policy_step by plain SGD on one preference table: a step on
    -(1/N) sum_t w_t log pi(a_t|s_t) over the N real rows of the batch."""
    def loss(theta):
        logp = jax.nn.log_softmax(theta[obs])[jnp.arange(len(act)), act]
        return -(mask * w * logp).sum() / mask.sum()
    return theta - eta * jax.grad(loss)(theta)

# Many independent runs at once: map the step over a leading axis of seeds
sgd_steps = jax.jit(jax.vmap(sgd_step, in_axes=(0, 0, 0, 0, 0, None)))
```

这些辅助函数就位后，`train` 对
`num_updates` 个批运行普通 SGD 的 REINFORCE 循环：
把来自 `weighting(batch, G, V)` 的逐步骤权重乘以 `len(batch) / batch_episodes`，
按 :eqref:`eq_value_baseline` 更新价值表 `V`（在提供 `exact` 时精确求解
$V^\pi$），并记录平均回报、参数步范数与
策略熵：

```{.python .input #baselines-five-estimators-3}
%%tab pytorch
def train(seed, weighting, eta, env, gamma, num_updates, batch_episodes,
          eta_v, exact=None):
    """REINFORCE by plain SGD; the arms differ in one line, the weight. With
    an MDP as `exact`, V is the exact V^pi of the current policy."""
    S, A = env.observation_space.n, env.action_space.n
    rng, V = np.random.default_rng(seed), np.zeros(S, np.float32)
    ac = d2l.Policy.tabular(S, A, seed=seed)
    ac.opt_pi = d2l.plain_sgd(ac.policy, eta)
    env.reset(seed=seed)
    for _ in range(num_updates):
        batch = d2l.rollout(env, ac.act, batch_episodes, rng)
        G, before = batch.reward_to_go(gamma), table(ac)
        if exact is not None:              # V^pi of the policy that acted
            V = exact.policy_value(ac.probs(S, A))
        w = weighting(batch, G, V) * len(batch) / batch_episodes
        d2l.policy_step(ac, batch.obs, batch.act, w)  # sum over steps / n
        for s, g in zip(batch.obs, G):     # eq_value_baseline, every arm
            V[s] += eta_v * (g - V[s])
        yield (float(batch.episode_returns().mean()),
               float(np.linalg.norm(table(ac) - before)),
               entropy(before, batch.obs))
```

```{.python .input #baselines-five-estimators-3}
%%tab jax
def train(seeds, weighting, eta, env, gamma, num_updates, batch_episodes,
          eta_v, exact=None):
    """REINFORCE by plain SGD for all seeds at once; the arms differ in one
    line, the weight. With an MDP as `exact`, V is the exact V^pi of the
    current policy. Returns the curves, of shape (seeds, updates, 3)."""
    S, A = env.observation_space.n, env.action_space.n
    n, size = len(seeds), batch_episodes * env.spec.max_episode_steps
    rngs = [np.random.default_rng(seed) for seed in seeds]
    envs = [gym.make(env.spec) for _ in seeds]
    for e, seed in zip(envs, seeds):
        e.reset(seed=seed)
    theta = np.zeros((n, S, A), np.float32)  # Policy.tabular starts at zero
    Vs = [np.zeros(S, np.float32) for _ in seeds]
    curves = np.zeros((n, num_updates, 3))
    for k in range(num_updates):
        pi = np.exp(theta - theta.max(-1, keepdims=True))
        pi /= pi.sum(-1, keepdims=True)
        obs, act = (np.zeros((n, size), np.int32) for _ in range(2))
        w, mask = (np.zeros((n, size), np.float32) for _ in range(2))
        batches = []
        for i in range(n):                 # padded batches, one row per seed
            batch = d2l.rollout(envs[i], lambda s, rng: int(rng.choice(
                A, p=pi[i, s])), batch_episodes, rngs[i])
            G, N = batch.reward_to_go(gamma), len(batch)
            if exact is not None:          # V^pi of the policy that acted
                Vs[i] = exact.policy_value(pi[i])
            obs[i, :N], act[i, :N], mask[i, :N] = batch.obs, batch.act, 1
            w[i, :N] = weighting(batch, G, Vs[i]) * N / batch_episodes
            batches.append((batch, G))
        new = np.asarray(sgd_steps(theta, obs, act, w, mask, eta))
        for i, (batch, G) in enumerate(batches):
            for s, g in zip(batch.obs, G):  # eq_value_baseline, every arm
                Vs[i][s] += eta_v * (g - Vs[i][s])
            curves[i, k] = (batch.episode_returns().mean(),
                            np.linalg.norm(new[i] - theta[i]),
                            entropy(theta[i], batch.obs))
        theta = new
    return curves
```

各种加权的尺度不同，所以共享的 $\eta$ 让它们走的步长各不相同，而仅步长本身就会改变运行学习的快慢。匹配平均步长并不能消除这一点。一步的长度包含其噪声，而且带基线的实验组一旦策略成功，步长就会缩小，而不带基线的实验组会继续抬高它已经在做的动作；因此，平均步长相同的实验组在学习过程中走的步仍长短不一。干净的测试改为固定期望更新。精确的 $V^{\pi_\theta}$ 在抽出批之前就已固定，学到的 $\hat{V}$ 也是如此，后者只拟合在更早的批上。因此由条件恒等式，剩余回报、价值基线与精确基线在每个 $\theta$ 处具有相同的期望更新，在同一个 $\eta$ 下它们只在噪声上不同。我们在 $\eta = 2$ 下运行全部六个实验组（`shared`），并在 `num_seeds_large` 个种子上以 $\eta = 16$ 再运行其中这三个（`large`）。`setup` 收集每次运行共享的设置，每个实验组的运行被堆叠成形状为 (种子, 更新, 3) 的数组：

```{.python .input #baselines-five-estimators-4}
%%tab pytorch
variants = ['return', 'reward-to-go', 'centered', 'normalized',
            'value baseline']
arms = {v: dict(weighting=weightings[v]) for v in variants}
arms['exact baseline'] = dict(weighting=weightings['value baseline'],
                              exact=mdp)
setup = dict(env=env, gamma=gamma, num_updates=num_updates,
             batch_episodes=batch_episodes, eta_v=eta_v)
shared = {v: d2l.run_seeds(train, num_seeds, eta=2.0, **kw, **setup)
          for v, kw in arms.items()}
large = {v: d2l.run_seeds(train, num_seeds_large, eta=16.0, **arms[v],
                          **setup)
         for v in ('reward-to-go', 'value baseline', 'exact baseline')}
```

```{.python .input #baselines-five-estimators-4}
%%tab jax
variants = ['return', 'reward-to-go', 'centered', 'normalized',
            'value baseline']
arms = {v: dict(weighting=weightings[v]) for v in variants}
arms['exact baseline'] = dict(weighting=weightings['value baseline'],
                              exact=mdp)
setup = dict(env=env, gamma=gamma, num_updates=num_updates,
             batch_episodes=batch_episodes, eta_v=eta_v)
shared = {v: train(range(num_seeds), eta=2.0, **kw, **setup)
          for v, kw in arms.items()}
large = {v: train(range(num_seeds_large), eta=16.0, **arms[v], **setup)
         for v in ('reward-to-go', 'value baseline', 'exact baseline')}
```

在 $\eta = 16$ 下三个均值相同的实验组的成功率，在十个更新的窗口上平滑，每个色带跨越各种子围绕其中位数的四分位范围：

```{.python .input #baselines-five-estimators-5}
%%tab pytorch, jax
d2l.plot_curves({v: r[:, :, 0] for v, r in large.items()}, xlabel='update',
                ylabel='batch success rate', smooth=10, band='iqr')
```

`to90` 找出最近十个更新的成功率首次达到 90% 的那个更新；容差吸收了十次中有九次的舍入。该单元对两个步长分别打印：种子中位数以及最快与最慢的种子、在 150 次更新内从未达到 90% 的运行数，以及一次运行达到 90% 之前各更新的平均步长：

```{.python .input #baselines-five-estimators-6}
%%tab pytorch, jax
def to90(curve):
    """Last update of the first 10-update window whose mean success is 0.9."""
    hit = np.convolve(curve, np.ones(10) / 10, 'valid') >= 0.9 - 1e-9
    return hit.argmax() + 9 if hit.any() else len(curve)

for name, runs in (('eta = 2', shared), ('eta = 16', large)):
    print(name)
    for v, r in runs.items():
        reach = np.array([to90(c) for c in r[:, :, 0]])
        climb = np.mean([c[:t, 1].mean() for c, t in zip(r, reach)])
        print(f'{v:>14}: to 90%: median {np.median(reach):5.1f} '
              f'[{reach.min():3d}, {reach.max():3d}], never '
              f'{(reach == num_updates).sum():2d}, |step| {climb:.2f}')
```

在共享步长下，这种排序是步长效应。归一化需要的更新最少，约 30 次，而其他是 50 到 70 次；但在达到 90% 之前，它的步长约是中心化的三倍、剩余回报的一点五倍以上。中心化与朴素回报差不多快，却比它所中心化的权重——剩余回报——更慢，因为它缩小了步长。三个均值相同的实验组在这个步长下无法区分：每个都需要约 50 次更新。

在 $\eta = 16$ 下它们分开了。三者的学习都比 $\eta = 2$ 时快，但精确基线获益最多：它的中位数从 50 次更新降到约 20 次，剩余回报则从 51 次降到约 35 次。更大的差别在失败上。约七次剩余回报运行中有一次永远达不到 90%，而精确基线运行则一次也没有。几乎每次这样的运行都停滞了：沿着噪声方向的长步使策略在一条路径上近乎确定——这条路径要么一直循环到时间上限，要么以掉进冰洞告终——此后每个回合的回报都是零，每个权重都是零，策略再也不动。学到的表介于两者之间（中位数为 26 次更新，二十次运行中有一次永远达不到 90%），因为在这个步长下，策略变化得比 $\hat{V}$ 跟得上的更快。步长列表明这一收益并非来自更长的步：在达到 90% 之前，精确基线每次更新比剩余回报多走的距离至多约为六分之一。更低的方差并不会让小的步变得更好，因为许多小的步会把噪声平均掉；它让更长的步变得可用（练习 :exref:`ex_baselines-step-size-confound-quantified`）。

在 $\eta = 2$ 下，每个实验组最慢的种子需要的更新是最快种子的二到六倍；在 $\eta = 16$ 下，没有精确基线的运行分散得更宽。因此二十个种子可能把彼此接近的中位数重新排序。在一个每个实验组 200 个种子、随机抽取其中二十个的单独实验中，$\eta = 2$ 下剩余回报与精确基线的中位数相差超过六次更新的情况约七次中有一次；而在 $\eta = 16$ 下，精确基线在 50 次抽样中约 49 次中位数更低，但只要有一个改变走向的剩余回报种子，就能把二十个种子的中位数移动超过十五次更新。因此 $\eta = 16$ 的实验组跑 100 个种子。我们报告中位数与范围，并在依赖某个论断之前用更多种子检验它 :cite:`Henderson.Islam.Bachman.ea.2018,Agarwal.Schwarzer.Castro.ea.2021`。

沿智能体访问的状态看，策略变得有多确定？

```{.python .input #baselines-five-estimators-7}
%%tab pytorch, jax
d2l.plot_curves({v: large[v][:, :, 2] for v in ('reward-to-go',
                                                 'exact baseline')},
                xlabel='update', ylabel='entropy along the batch (nats)',
                reference=np.log(4), smooth=10, band='iqr')
```

在 $\eta = 16$ 下，两个实验组的中位数都在最初 20 到 40 次更新内从均匀策略的 $\ln 4 \approx 1.39$ nat 降到沿批低于 $0.1$ nat，剩余回报通常更早。停滞的运行与成功的运行同样确定，在其重复的路径上接近零 nat。若在全部十六个状态上取平均，则会保持在 $0.4$ nat 以上，因为四个冰洞与终点从不被采取动作，始终保留 $\ln 4$。

现在我们可以说清哪些权重可以被使用、每个消除多少方差，以及如何把更好的估计量与更长的步区分开。这里的每个估计量都索引一张表，十六行偏好与十六个 $\hat{V}$ 表项。轨道上的小车由四个实数描述，从不两次访问同一个状态；:numref:`sec_deeprl` 把两张表都换成网络。

## 小结

策略自身动作的得分均值为零，它与动作之前任何固定量的乘积同样如此。这让我们可以去掉较早的奖励，并减去一个基线，而不改变期望梯度。基线是一种控制变量；状态价值 $V^\pi$ 把权重变成采样的优势，在我们测量的策略上消除了约一半的噪声。把每条轨迹的回报按批均值或组均值中心化，会把期望梯度乘以 $(n-1)/n$，留一法消除这一因子；逐步中心化则以另一个因子缩小它。除以散布改变步长，而在二元奖励下，GRPO 的组归一化权重把失败压低；只含一个回答的组无法学习。共享步长会偏向走得最长的那种加权。在同一个步长、同一均值下比较，精确价值基线与剩余回报在小步长下学得一样快，而在大步长下基线学得更快且不会停滞。

## 练习

1. **可容许的基线。** 条件零均值恒等式允许把任何在智能体站到 $s_t$ 时
   已经确定的量从 $\hat{G}_t$ 中减去。对下面每个候选，
   判断在 :eqref:`eq_pg_baseline` 中减去它是否
   保持期望梯度不变，
   并用该条件论证你的答案：
    1. 时间下标 $t$；
    1. 在第 $t$ 步之前收集的奖励之和
       $r_0 + \cdots + r_{t-1}$；
    1. 回合中剩余的步数 $T - t$；
    1. 下一状态 $s_{t+1}$ 的函数；
    1. 动作价值估计 $\hat{Q}(s_t, a_t)$。

   对最后一个候选，取 $\hat{Q} = Q^{\pi_\theta}$，计算减去之后
   第 $t$ 步的期望贡献。结果对依赖动作的基线
   说明了什么？
   :exlabel:`ex_baselines-admissible`
1. **最优常数基线。** 固定一个状态 $s$，把
   $\boldsymbol{\psi} = \nabla_\theta \log \pi_\theta(a \mid s)$ 写作被采样动作的
   得分，并考虑带常数 $b$ 的单步估计量
   $(\hat{G} - b)\, \boldsymbol{\psi}$。它的均值不
   依赖 $b$，所以我们用其协方差的迹来度量噪声，

   $$\mathbb{E}\big[\|(\hat{G} - b)\, \boldsymbol{\psi}\|^2\big] - \big\|\mathbb{E}[\hat{G}\, \boldsymbol{\psi}]\big\|^2.$$

    1. 在 $b$ 上最小化该迹，并证明最小化者是

       $$b^* = \frac{\mathbb{E}\big[\|\boldsymbol{\psi}\|^2\, \hat{G}\big]}{\mathbb{E}\big[\|\boldsymbol{\psi}\|^2\big]}.$$

       证明任何其他 $b$ 都恰好给迹增加
       $\mathbb{E}\big[\|\boldsymbol{\psi}\|^2\big]\, (b - b^*)^2$，并
       证明 $b^*$ 就是 :eqref:`eq_control_variate` 中
       对应 $X = \hat{G}\, \boldsymbol{\psi}$ 与 $Y = \boldsymbol{\psi}$ 的系数 $c^*$，
       只是把乘积换成内积。
    1. 在 :numref:`fig_rl_variance_reduction` 的一步问题中，
       动作是在 $\mu = 0$ 处的 $a \sim \mathcal{N}(\mu, 1)$，所以
       关于 $\mu$ 的得分是 $a$。对
       $R(a) = 0.4 + 2e^{-(a-2)^2/2}$ 计算 $b^*$，并确认数值 $b^* = 1.18$。标准正态密度与
       $e^{-(a-2)^2/2}$ 的乘积正比于另一个正态密度。为什么
       $b^*$ 会超过 $\mathbb{E}[R] = 0.92$？
   :exlabel:`ex_baselines-optimal-constant-baseline`
1. [code] **批中心化的偏差。** ● :numref:`subsec_leave_one_out`
   从留一恒等式得到逐轨迹批中心化
   使期望梯度缩小的因子 $(n-1)/n$：
   $R_i - b_i = \frac{n}{n-1}(R_i - \bar{R})$。该论证只适用于
   逐轨迹权重。
    1. 不使用留一基线，直接推导该因子。把
       中心化估计写成
       $\frac{1}{n}\sum_{i=1}^n \big(R(\tau_i) - \bar{R}\big)\, \mathbf{S}_i$，
       其中 $\mathbf{S}_i$ 是轨迹 $i$ 的得分之和，$\bar{R}$
       是批的平均回报；把 $\mathbb{E}[\bar{R}\, \mathbf{S}_i]$ 展开成它的
       $n$ 项，并利用轨迹的独立性。其中哪些
       项的期望非零？
    1. `train` 的中心化实验组改为逐步减去批中所有
       剩余回报值的均值。把枚举扩展到
       这种加权。两状态问题的每条轨迹都有
       $\hat{G}_0 = r_0 + r_1$ 与 $\hat{G}_1 = r_1$，因为
       枚举不使用折扣；而 `S[i]` 的第 $s$ 行是在状态 $s$ 处
       所走那一步的得分。对
       $n \in \{2, 4, 8\}$ 计算期望估计，并通过范数之比
       与余弦把它同 `g` 比较。
    1. 解释这一比较。对两步中的每一步，批均值内哪些
       剩余回报值与该步的得分有非零的期望
       乘积？
   :exlabel:`ex_baselines-batch-centering`
1. **$\sigma$ 归一化的目标。** ● GRPO 把每个组中心化后的
   奖励除以它们的标准差 $\sigma$，这一选择
   由 :citet:`Liu.Chen.Li.ea.2025` 分析。考虑一个
   带二元奖励的提示 $x$：回答正确时 $r = 1$，否则 $r = 0$，
   而当前策略在其中成功的概率为 $p_x$。
   取组大到足以让 $\bar{R}$ 与 $\sigma$ 等于其
   总体值 $p_x$ 与 $\sqrt{p_x (1 - p_x)}$。
    1. 对 $p_x = 0.5$ 与 $p_x = 0.9$ 计算 $\sigma$。相对于
       第一个提示，除法把第二个提示的更新
       放大了多少倍？
    1. 令 $y$ 表示被采样的回答。证明

       $$\mathbb{E}\big[(r - p_x)\, \nabla_\theta \log \pi_\theta(y \mid x)\big] = \nabla_\theta\, p_x.$$

       并由此得出：$\sigma$ 归一化更新沿
       满足 $h'(p) = 1/\sqrt{p(1-p)}$ 的函数 $h$ 上升 $\sum_x h(p_x)$，
       并求出 $h$。
    1. 把 $h$ 与未归一化更新的目标 $\sum_x p_x$ 作比较。相对于它，
       哪些提示获得更大权重？当训练集的多数提示
       要么几乎总能解出、要么几乎从不解出时，
       这真是实践者想要的加权吗？
    1. 在一个提示的 $K$ 个回答组成的有限组中，若 $K$ 个奖励全部相同，
       它不贡献任何梯度。计算 $p_x = 0.9$、$K = 8$ 时这一
       事件的概率，并解释它如何限制 $\sigma$ 很小的提示
       的放大。
   :exlabel:`ex_baselines-sigma-objective`
1. [code] **跨策略的方差排序。** ● :numref:`subsec_five_estimators` 的
   冻结策略比较只探测一个策略，即十六次更新后的
   `probe`，其 $J(\theta) = 0.313$。把这一比较在
   经 $k \in \{0, 8, 32, 64\}$ 次探针更新后到达的策略上重复：
   改变训练 `probe` 的循环迭代次数，
   并在抽取 $2{,}000$ 个批之前重新计算
   `theta_probe`、`pi_np`、`g_exact` 与 `V_pi`。
    1. 把五个估计量的噪声对 $k$ 列成表。在十六次更新时发现的
       排序在每个策略上都成立吗？在哪个策略上中心化
       不再有帮助，为什么？
    1. 当 $J(\theta)$ 趋近其最大值 $\gamma^5 \approx 0.77$ 时，两个
       没有基线的估计量表现如何，为什么？
    1. 在 $k = 0$ 处，数一数有多少批不含成功，并
       解释这样的批对五个估计量各自贡献什么。
   :exlabel:`ex_baselines-variance-ordering`
1. [code] **步长混杂。** ● 在共享步长下，`train` 的
   归一化实验组以最少的更新达到 90% 成功率，但
   它也走了最长的步。对一个 $\sigma > 0$ 的批，
   归一化权重 :eqref:`eq_pg_normalized` 产生的是中心化权重
   在步长 $\eta / (\sigma + 10^{-8})$ 下的 SGD 更新。
    1. 在归一化实验组中记录每批的 $\sigma$，并画出 $1/(\sigma + 10^{-8})$ 在
       各种子上的中位数对更新序号的曲线，跳过
       不含成功的批。这个步长乘数随策略改进
       如何变化？若想通过让归一化实验组以 $\eta$ 除以
       $1/(\sigma + 10^{-8})$ 的运行平均值来运行，
       从而使两个实验组持平，上述现象意味着什么？
    1. 在 $\eta \in \{4, 8, 32\}$ 处重复剩余回报、价值基线与
       精确基线的比较，并对每个实验组画出
       对 $\eta$ 的达到 90% 的更新中位数，以及从未
       达到的运行比例。每个实验组的最佳步长是哪个？
       解释为什么最佳步长随估计量噪声的下降
       而增大。
    1. 改为匹配步长，则噪声更大的实验组得到更小的 $\eta$。
       对 `shared` 的五个实验组各选一个步长，使其
       前 40 次更新的平均步长约为 $0.6$，并分别记录
       每次运行达到 90% 之前与之后的平均步长。
       哪些实验组在学习过程中走的步更长，为什么
       在匹配平均步长的比较中，方差与步长仍然
       混在一起？
   :exlabel:`ex_baselines-step-size-confound-quantified`
1. [code] **最优状态基线。** ●● 练习
   :exref:`ex_baselines-optimal-constant-baseline` 推导了单个状态上的
   方差最优常数基线。逐状态地应用，
   它给出 :citet:`Greensmith.Bartlett.Baxter.2004` 的最优基线函数，
   后者最小化单步项的方差。
   本题为表格型 softmax 策略把它推导出来，
   并追问它何时对回合制估计
   `estimate` 也是最优的。
    1. 从 softmax 得分证明

       $$\|\nabla_\theta \log \pi_\theta(a \mid s)\|^2 = 1 - 2\pi_\theta(a \mid s) + \sum_{a'} \pi_\theta(a' \mid s)^2.$$

       利用 $\mathbb{E}[\hat{G}_t \mid s_t = s, a_t = a] = Q^{\pi_\theta}(s, a)$，
       把最优基线 $b^*(s)$ 写成
       $\pi_\theta(\cdot \mid s)$ 与 $Q^{\pi_\theta}(s, \cdot)$ 的表达式。
    1. 一个回合的估计对其所有步骤的加权得分求和。
       证明在表格型参数化中，不同状态处两步的得分
       彼此正交，因此估计的平方范数
       分解为每步一项，再加上对同一状态
       多次访问之间的交叉项。在关于回合的什么条件下，
       $b^*(s)$ 恰好最小化 `estimate` 协方差的迹？
       FrozenLake 满足它吗？
    1. 在 `probe` 处计算 $b^*(s)$，$Q^{\pi_\theta}$ 取
       `mdp.backup(V_pi)`，并把加权 `G - b_star[b.obs]` 作为
       `lambda b, G, V: G - b_star[b.obs]` 加入
       :numref:`subsec_five_estimators` 的 `weightings`。把它与
       精确基线的噪声作比较，分别在 `probe` 处与
       64 次探针更新后的策略处。
    1. 在哪些状态上 $b^*(s)$ 与 $V^{\pi_\theta}(s)$ 差别最大？
       用权重
       $\|\nabla_\theta \log \pi_\theta(a \mid s)\|^2$ 解释为什么近乎
       确定的状态会把 $b^*(s)$ 拉向它很少被选中的
       动作的动作价值，并把两种基线之间的差距
       与练习
       :exref:`ex_baselines-optimal-constant-baseline`a 中发现的超额方差联系起来。
   :exlabel:`ex_baselines-optimal-state-baseline`
1. [code] **拆解剩余回报。** ● :eqref:`eq_rtg` 的剩余回报权重
   对轨迹回报做了两处改动：它去掉每个动作之前
   收集的奖励，这是条件恒等式所允许的；以及
   它丢掉因子 $\gamma^t$，而这并不被允许。
    1. 令 $\rho(s) = \mathbb{E}\big[\sum_t \mathbf{1}(s_t = s)\big]$ 为
       一个回合中对 $s$ 的期望访问次数。与练习
       :exref:`ex_policy-gradient-discount-that-implementations-drop`a 一样，
       :eqref:`eq_rtg` 的均值是
       $\sum_s \rho(s) \sum_a \nabla_\theta \pi_\theta(a \mid s)\,
       Q^{\pi_\theta}(s, a)$，而策略梯度对状态加权用的是
       $\sum_t \gamma^t \Pr(s_t = s)$。对哪些 $\gamma$ 两者
       一致？
    1. 在 `probe` 处，通过求解
       $\rho = \mathbf{e}_{s_0} + P_\pi^\top \rho$ 来计算 $\rho$，
       范围限定在十一个既非冰洞也非终点的格子上；从
       `mdp.backup(V_pi)` 取 $Q^{\pi_\theta}$，并精确求值 :eqref:`eq_rtg` 的均值。
       把它的余弦与 `g_exact` 比较，并把它的相对 `g_exact` 的长度
       与冻结策略表的剩余回报行比较。
    1. 去掉较早的奖励，是从估计 $X + Y$ 中移除一个
       均值为零的项 $Y$。证明 $\textrm{Var}(X) < \textrm{Var}(X + Y)$
       当且仅当 $\textrm{Var}(Y) + 2\,\textrm{Cov}(X, Y) > 0$。把回报行与因果行的
       比较改用每次移动 $0.01$ 的收费（而不是 $0.1$），
       并在 64 次探针更新后到达的策略处重复。
       因果性是否总能降低噪声？用过去奖励与
       剩余回报之间协方差的符号
       解释每种情形。
   :exlabel:`ex_baselines-reward-to-go-taken-apart`

[Discussions](https://d2l.discourse.group/t/36799)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §14.8]{.kicker}

基线与方差缩减<br>**零均值得分恒等式 · 剩余回报 · 控制变量基线 · 优势与学习到的 V · RLOO 与 GRPO 组归一化**
:::
:::

::: {.slide title="为什么直接用回报加权的噪声太大"}
[动机与思维模型]{.kicker}

::: {.cols .vc}
::: {.col}
$$\hat{u} = \frac{1}{n}\sum_{i=1}^n R(\tau_i) \sum_{t=0}^{T_i-1} \nabla_\theta \log \pi_\theta(a_t^i \mid s_t^i)$$

- **全有或全无的权重：** 非负回报 $R(\tau) \in \{0, \gamma^{T-1}\}$ 把获胜回合内部浪费的兜圈*抬高*，而踏入冰洞的致命一步得到权重 $0$，永远不会被*压低*。
- **控制变量解法：** 减去 $b(s_t)$ 把高于平均的动作抬高、低于平均的动作压低，而不改变 $\mathbb{E}[\hat{u}]$。
:::

::: {.col .fig}
@fig:ch14-rl-all-or-nothing
:::
:::
:::

::: {.slide title="零均值得分引理与前缀恒等式"}
[为什么减去基线是无偏的]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbb{E}_{a \sim \pi_\theta(\cdot \mid s)}\big[\nabla_\theta \log \pi_\theta(a \mid s)\big] = \nabla_\theta \sum_{a \in \mathcal{A}} \pi_\theta(a \mid s) = \mathbf{0}$$

- **条件前缀恒等式：** 对任何在 $a_t$ 被采样之前就已确定的量 $c(s_{0:t}, a_{0:t-1})$，$\mathbb{E}[c\,\nabla_\theta \log \pi_\theta(a_t \mid s_t)] = \mathbf{0}$。
- **可容许规则：** 任何前缀量都可以无偏地减去；依赖 $a_t$ 或 $s_{t+1}$ 的任何量都会使期望产生偏差。
:::

::: {.col .fig}
@fig:ch14-rl-prefix-admissibility
:::
:::
:::

::: {.slide title="因果性与剩余回报"}
[用反向扫描去掉过去的奖励]{.kicker}

去掉 $R(\tau)$ 的前缀 $\sum_{t'<t} \gamma^{t'} r_{t'}$（它与第 $t$ 步得分的期望乘积为零）后剩下**剩余回报**：

$$\hat{G}_t = \sum_{t'=t}^{T-1} \gamma^{t'-t}\,r_{t'} = r_t + \gamma\,\hat{G}_{t+1}$$

@baselines-reward-to-go-and-causality

- **实用惯例与精确的 $\gamma^t\hat{G}_t$：** 多数实现用 $\hat{G}_t$ 而不是 $\gamma^t\hat{G}_t$ 给第 $t$ 步加权（把晚访问与早访问看得一样重，在我们冻结的探针上使均值偏斜 $\approx 8^\circ$）。
:::

::: {.slide title="基线即统计控制变量"}
[最小化估计量方差]{.kicker}

在 $\mathbb{E}[X]$ 的蒙特卡洛估计中，减去一个均值为零的相关变量 $c\,(Y - \mathbb{E}[Y])$ 保持均值不变，同时把方差降为 $c$ 的抛物线：

$$\textrm{Var}\big(X - c(Y - \mathbb{E}[Y])\big) = \textrm{Var}(X) - 2c\,\textrm{Cov}(X, Y) + c^2\,\textrm{Var}(Y)$$

- **最优系数 $c^* = \textrm{Cov}(X, Y)/\textrm{Var}(Y)$：** 把方差削减到 $(1 - \textrm{corr}^2)\,\textrm{Var}(X)$（当 $\textrm{corr} = 0.9$ 时是 $5\times$ 的缩减）。
- **策略梯度特化：** 取 $X = \hat{G}_t\nabla_\theta \log \pi_\theta(a_t \mid s_t)$ 与 $Y = \nabla_\theta \log \pi_\theta(a_t \mid s_t)$（其中 $\mathbb{E}[Y \mid s_t] = \mathbf{0}$），就得到状态相关基线估计量：
  $$\hat{u} = \frac{1}{n}\sum_{i=1}^n \sum_{t=0}^{T_i-1} \big(\hat{G}_t^i - b(s_t^i)\big)\,\nabla_\theta \log \pi_\theta(a_t^i \mid s_t^i)$$
:::

::: {.slide title="可视化一步任务上的方差缩减"}
[因果性与方差抛物线]{.kicker}

在 $\mu = 0$ 处 $a \sim \mathcal{N}(\mu, 1)$、奖励 $R(a) = 0.4 + 2e^{-(a-2)^2/2}$ 的一步高斯问题上（$\mathbb{E}[R] = 0.92$，精确梯度 $0.52$），减去常数基线 $b$ 会显著缩小估计量的散布：

![](../img/mdl-rl-variance-reduction.svg){.nostretch width=77%}

- **超过 $4\times$ 的方差缩减：** 原始的 $R(a)\,a$ 标准差为 $1.34$；减去平均奖励 $b = 0.92$ 把散布减半到 $0.69$，而按得分加权的最优值 $b^* = \mathbb{E}[R(a)a^2]/\mathbb{E}[a^2] = 1.18$ 只留下原始方差的 $23\%$。
:::

::: {.slide title="状态价值与优势函数"}
[学习状态相关的基线]{.kicker}

::: {.cols .vc}
::: {.col}
$$A^\pi(s, a) = Q^\pi(s, a) - V^\pi(s), \qquad \mathbb{E}_{a \sim \pi}\big[A^\pi(s, a)\big] = 0$$

- **采样优势 $\hat{G}_t - V^{\pi_\theta}(s_t)$：** 减去 $V^{\pi_\theta}(s_t)$ 让每个状态以零为中心——把 $Q^\pi(s_t, a_t) > V^\pi(s_t)$ 的动作抬高，把更差的动作压低。
- **在线价值表基线：** 维护 $\hat{V}(s)$，每批之后按 $\hat{V}(s_t) \leftarrow \hat{V}(s_t) + \eta_V(\hat{G}_t - \hat{V}(s_t))$ 更新。
:::

::: {.col .fig}
@fig:ch14-rl-advantage-centering
:::
:::
:::

::: {.slide title="批中心化与标准差缩放的对比"}
[把基线相减与步长缩放分开]{.kicker}

实践者常常通过 $\tilde{G}_t^i = (\hat{G}_t^i - \bar{R})/(\sigma + 10^{-8})$ 在每个批内标准化所有剩余回报权重：

@baselines-centering-is-a-baseline-dividing-by-sigma-is-a-step-size-rescaling

- **减去 $\bar{R}$ 是基线：** 它移动相对权重，使低于平均的轨迹得到负权重（带有小的 $(n-1)/n$ 自我包含收缩因子）。
- **除以 $\sigma$ 是自适应步长乘数：** 它把整个批梯度乘以 $1/\sigma$；在 $\hat{G}_t \in [0, 1]$、$\sigma \leq 0.5$ 的 FrozenLake 上，除以 $\sigma$ 把 SGD 步长放大 $\approx 3\times$。
:::

::: {.slide title="留一（RLOO）消除中心化偏差"}
[精确无偏的批中心化]{.kicker}

由于批均值 $\bar{R} = \frac{1}{n}\sum_{j=1}^n R_j$ 包含轨迹 $i$ 自身的回报 $R_i$，朴素中心化把期望梯度缩小 $(n-1)/n$；**留一（Leave-One-Out，RLOO）**（Kool 等，2019；Ahmadian 等，2024）改用*其他* $n-1$ 条轨迹的均值：

$$b_i = \frac{1}{n - 1}\sum_{j \neq i} R(\tau_j), \qquad R_i - b_i = \frac{n}{n - 1}\big(R_i - \bar{R}\big)$$

@!baselines-the-leave-one-out-baseline-2

- **对任何 $n \geq 2$ 都精确无偏：** 由于独立的轨迹 $j \neq i$ 不依赖 $\tau_i$ 的动作，$\mathbb{E}[b_i \nabla_\theta \log P(\tau_i; \theta)] = \mathbf{0}$ 精确成立。
:::

::: {.slide title="组相对策略优化（GRPO）"}
[语言模型的无评价函数基线]{.kicker}

在 LLM 后训练中，每个提示 $x$ 有自己的难度 $p_x$，所以 **GRPO**（Shao 等，2024）对提示 $x$ 采样一组 $K$ 个回答，并用该组自身的均值与散布作为基线：

$$\hat{A}_j = \frac{r(x, y_j) - \bar{R}_x}{\sigma_x + 10^{-8}}, \qquad \text{binary rewards } (k \text{ of } K \text{ right}): \quad +\sqrt{\frac{1-\hat{p}}{\hat{p}}} \;\;\text{vs.}\;\; -\sqrt{\frac{\hat{p}}{1-\hat{p}}}$$

@!rl-sequences-the-group-is-the-baseline-2

- **为什么 $K = 1$ 永远学不会而 $K \geq 2$ 能触及天花板：** 在 $K = 1$ 时，$r_1 - \bar{R}_x = 0$ 恒成立；对任何 $K \geq 2$，组中心化把错误回答压低（$-k/K$）、把正确回答抬高（$1 - k/K$），无需价值网络就能达到 $0.500$ 的天花板。
:::

::: {.slide title="损失除数如何影响方向与尺度"}
[回合、总步数与逐回合长度]{.kicker}

当把加权得分在长度各异的回合 $T_i$ 上求和时（总步数 $N = \sum_{i=1}^n T_i$），四种常见除数表现不同：

@!baselines-summing-over-episodes-of-different-lengths

- **三个平行，一个偏斜：** 除以回合数 $n$、总步数 $N$（DAPO）或固定常数（Dr. GRPO）产生彼此平行的梯度（`cos = 1.000`），只在尺度上不同；而把每个回合除以其自身长度 $T_i$（GRPO）会重新加权短回合与长回合，使方向偏斜（`cos = 0.937`）。
:::

::: {.slide title="在冻结策略上比较六个估计量" layout="tall-output"}
[尺度、方向与相对方差]{.kicker}

在我们冻结的探针上（$J = 0.313$，其中精确的 $\nabla_\theta J$ 与 $V^{\pi_\theta}$ 可由线性求解得到）评估 $2{,}000$ 个各含 4 个回合的批，比较偏差与相对噪声 $\textrm{tr}(\textrm{Cov})/\|\textrm{mean}\|^2$：

@!baselines-five-estimators-1
:::

::: {.slide title="解读冻结策略的方差表"}
[什么能降低噪声，因果性何时有用]{.kicker}

::: {.cols .vc}
::: {.col}
- **状态价值基线最安静：** 减去 $V^{\pi_\theta}(s_t)$ 使相对噪声减少一半以上（从约 $12$ 降到 $6$ 以下），同时保持均值尺度（$1.38$）与方向（`cos = 0.990`）。
- **中心化与归一化：** 批中心化以 $(n-1)/n$ 的收缩把噪声削减 $\approx 40\%$；除以 $\sigma$ 保持相对噪声不变（$7.5$），却把步长拉长为三倍（$3.28$）。
- **去掉过去的奖励：** 在每步 $-0.1$ 的收费下，因果性把噪声削减 **$3\times$** 以上（$19.5 \to 5.8$）。
:::

::: {.col .fig .big}
@fig:ch14-rl-variance-mechanisms
:::
:::
:::

::: {.slide title="在训练中把步长与方差分开" layout="tall-output"}
[共享小步长与大步长]{.kicker}

在普通 SGD 下比较 $\eta = 2$（20 个种子）时的全部六个估计量与 $\eta = 16$（100 个种子）时的三个均值相同估计量，就暴露出步长混杂：

@!baselines-five-estimators-6

- **在 $\eta = 2$ 下，归一化纯粹靠走 $3\times$ 更大的步取胜：** 归一化的步长范数为 $0.93$，而中心化是 $0.32$、剩余回报是 $0.53$，因此它以 $32.0$ 次更新的中位数达到 $90\%$ 成功率。
:::

::: {.slide title="更低的方差解锁更大而稳定的步长"}
[为什么价值基线在 eta = 16 时胜出]{.kicker}

在 $\eta = 16$ 下让 `reward-to-go`、`value baseline`（学到的 $\hat{V}$）与 `exact baseline`（$V^{\pi_\theta}$）三者保持相同的期望更新向量，展示了方差缩减真正买到了什么：

::: {.cols .vc}
::: {.col}
- **没有停滞、收敛更快：** 在 $\eta = 16$ 下，`exact baseline` 以**约 $20$ 次更新的中位数、$0/100$ 次停滞运行**达到 $90\%$ 成功率。
- **没有基线时的灾难性停滞：** `reward-to-go` 在**约七次运行中有一次**达不到 $90\%$，因为一个带噪声的大步把策略锁定在一个零回报的循环上，此后所有权重都是 $0$。
:::

::: {.col .fig}
@!baselines-five-estimators-5
:::
:::
:::

::: {.slide title="大步长下策略熵的坍缩"}
[通过批内熵诊断停滞的运行]{.kicker}

追踪沿被访问状态平均的香农熵 $\mathcal{H}(\pi_\theta(\cdot \mid s)) = -\sum_a \pi_\theta(a \mid s)\log\pi_\theta(a \mid s)$，可以看出大步多快就把策略变得确定：

::: {.cols .vc}
::: {.col}
- **从均匀（$\ln 4 \approx 1.39$ nat）到确定（$< 0.1$ nat）：** 在 $\eta = 16$ 下，两个实验组都在 20 到 40 次更新内坍缩到一条近乎确定的轨迹上。
- **为什么停滞的运行永远无法恢复：** 一次停滞的 `reward-to-go` 运行与一次获胜运行同样确定（$\approx 0$ nat）——它以零熵、零梯度重复着掉进冰洞的循环。
:::

::: {.col .fig}
@!baselines-five-estimators-7
:::
:::
:::

::: {.slide title="概念检查：基线与方差缩减"}
[检查你的理解]{.kicker}

检验你对可容许基线、RLOO 与步长混杂的理解：

1. **可容许的基线：** 下列哪个量可以在第 $t$ 步从 $\hat{G}_t$ 中减去而不使期望梯度产生偏差：(a) 步下标 $t$，(b) 回合剩余长度 $T - t$，还是 (c) 动作价值估计 $\hat{Q}(s_t, a_t)$？
2. **中心化与 RLOO：** 在一个 $n = 4$ 的回合批中，一个到达终点（$R_1 = 0.77$），三个掉进冰洞（$R_2 = R_3 = R_4 = 0$），批中心化（$R_i - \bar{R}$）与 RLOO（$R_i - b_i$）给获胜与失败的回合各分配什么权重？
3. **评估归一化：** 在 $\eta = 2$ 下，为什么仅凭 `normalized` 用更少的更新达到 $90\%$ 成功率，就断定它比 `value baseline` 是方差更低的梯度估计量，是一个错误？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 只有 **(a) 步下标 $t$** 可容许，因为它在 $a_t$ 被采样之前就已确定；$T - t$ 与 $\hat{Q}(s_t, a_t)$ 都依赖被采样的动作 $a_t$，会使期望产生偏差。
2. 当 $\bar{R} = 0.77/4 = 0.1925$ 时，批中心化给获胜回合 $+0.5775$、给每个失败回合 $-0.1925$；RLOO 把它们乘以 $\frac{n}{n-1} = \frac{4}{3}$，给获胜回合 $0.77 - 0 = +0.77$、给每个失败回合 $0 - 0.77/3 = -0.2567$。
3. 除以 $\sigma \leq 0.5$ 把有效 SGD 学习率乘以 $\approx 3\times$；在冻结的探针上，`normalized` 的相对噪声（$7.5$）实际上高于 `value baseline`（$5.7$）。
:::
:::

::: {.slide title="小结：策略梯度的方差缩减"}
[要点]{.kicker}

| 估计量 / 技术 | 权重公式 $w_t^i$ | 期望与方差性质 |
|:--|:--|:--|
| **轨迹回报** | $R(\tau_i) = \sum_{t'=0}^{T_i-1} \gamma^{t'} r_{t'}^i$ | 无偏（$\nabla_\theta J$）；整条轨迹上方差最高 |
| **因果剩余回报** | $\gamma^t \hat{G}_t^i$，其中 $\hat{G}_t^i = \sum_{t' \geq t} \gamma^{t'-t} r_{t'}^i$ | 无偏（$\nabla_\theta J$）；通过零均值引理去掉过去的奖励 $r_{<t}$ |
| **状态价值基线** | $\hat{G}_t^i - V(s_t^i)$（采样优势 $A_t^i$） | 保持期望；在湖面上把相对方差削减 $\approx 50\%$ |
| **留一（RLOO）** | $R(\tau_i) - \frac{1}{n-1}\sum_{j \neq i} R(\tau_j) = \frac{n}{n-1}(R_i - \bar{R})$ | 无偏的批/组中心化，不含 $(n-1)/n$ 收缩因子 |
| **GRPO 组权重** | 在 $K \geq 2$ 次抽样上取 $(r(x, y_j) - \bar{R}_x)/(\sigma_x + \varepsilon)$ | 无评价函数的逐提示基线 + 自适应 $\sigma_x^{-1}$ 步长缩放 |
:::

