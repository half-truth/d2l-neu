# 策略梯度
:label:`sec_policygradient`

在 :numref:`sec_imitation` 中，策略向专家学习：对每个被示范动作的对数概率做一次上升步，每个动作都按 1 加权。在 :numref:`sec_optimal_control` 中，规划器对已知的转移方程 $f(\mathbf{x}_t, \mathbf{u}_t)$ 求导，以计算反向的 Riccati 增益。现在假设既没有专家，也没有关于环境的已知可微模型——只有智能体自己的尝试以及每次尝试所赚得的奖励。一个显而易见的猜测保留克隆更新而改变权重：把智能体采取的每个动作的对数概率都推高，以其所属回合的回报加权，这样来自有收益的回合的动作就变得更可能。这个猜测有道理吗？当策略的参数 $\theta$ 移动时，期望回报如何变化？

罗纳德·威廉姆斯（Ronald Williams）在 1992 年回答了这个问题 :cite:`Williams.1992`。这个猜测更新的平均值正是期望回报的梯度，因此该猜测就是随机梯度上升，他把这个算法称为 REINFORCE。一个回合的回报取决于环境的转移概率，而智能体并不知道这些概率，然而估计只需要采样得到的回合以及策略自身的对数概率。把策略写成函数 $\pi_\theta(a \mid s)$ 还解除了 :numref:`sec_qlearning` 的价值表的一个限制。在表上贪心地行动需要对一个有限动作列表取最大值，而参数化策略可以输出一个力矩，或者一个词表上 token 的分布。把同一个恒等式应用于语言模型的下一个词元分布，就能用给予完整答案的单一奖励来训练推理模型。

我们从最小的策略梯度问题出发推导这个估计量，并在 :numref:`sec_mdp` 的验证器任务（其中每个梯度都能精确计算）和湖面上运行它。它在平均意义上是正确的，但每次更新之后都需要新的回合，而小批量会留下大量噪声。

```{.python .input #policy-gradient-setup}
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

```{.python .input #policy-gradient-policy-gradient}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #policy-gradient-policy-gradient}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #policy-gradient-1}
%%tab pytorch, jax
import gymnasium as gym
```

## 参数化策略

梯度上升需要一个随参数平滑变化的策略。确定性策略是一个 argmax，它是分段常数的：参数的微小变化要么什么都不改变，要么切换动作。随机策略的概率则可以任意小地移动。

### softmax 偏好

:numref:`sec_imitation` 中的 `Policy.tabular` 为每个状态-动作对存储一个参数 $\theta_{s,a}$，称为*偏好*（preference）。对动作做 softmax，就把状态 $s$ 处的偏好变成概率：

$$\pi_\theta(a \mid s) = \frac{e^{\theta_{s,a}}}{\sum_{a'} e^{\theta_{s,a'}}}.$$
:eqlabel:`eq_softmax_policy`

这就是 :numref:`sec_softmax` 的 softmax 回归，以状态索引作为输入，也正是行为克隆所拟合的同一个策略。全零表给出均匀策略。与 $Q(s,a)$ 不同，偏好不是对回报的估计；给某个状态处的每个偏好加上同一个常数，策略保持不变。

### 得分函数

softmax 很容易求导。由于 $\log \pi_\theta(a \mid s) = \theta_{s,a} - \log \sum_{a''} e^{\theta_{s,a''}}$，对同一状态处任意动作 $a'$ 的偏好 $\theta_{s,a'}$ 的导数是

$$\frac{\partial \log \pi_\theta(a \mid s)}{\partial \theta_{s,a'}} = \mathbf{1}(a' = a) - \pi_\theta(a' \mid s),$$
:eqlabel:`eq_softmax_score`

而对其他每个状态处偏好的导数都是零。向量 $\nabla_\theta\log\pi_\theta(a\mid s)$ 称为*得分函数*（score function）。用直白的话说，提高 $a$ 的对数概率意味着抬高它自己的偏好，并按概率比例降低 $s$ 处每一个偏好。记 $e_a$ 为动作 $a$ 的指示向量，则 $s$ 处得分的那一行是 $e_a - \pi_\theta(\cdot \mid s)$。它的各分量之和为零，因此得分在“给 $s$ 处每个偏好加上一个常数”这个保持策略不变的方向上没有分量。我们在一个随机表上把该公式与 `Policy.log_prob` 的自动求导结果对照：

```{.python .input #policy-gradient-the-score-function}
%%tab pytorch
rng = np.random.default_rng(0)
check = d2l.Policy.tabular(16, 4)
with torch.no_grad():   # move to a generic table, off the uniform start
    check.policy.weight.copy_(torch.as_tensor(rng.standard_normal((16, 4))))
check.log_prob(torch.tensor([6]), torch.tensor([2])).backward()
probs = np.exp(check.log_prob_np(np.repeat(6, 4), np.arange(4)))
hand = np.zeros((16, 4), dtype=np.float32)
hand[6], hand[6, 2] = -probs, 1 - probs[2]
print(bool(torch.allclose(check.policy.weight.grad, torch.as_tensor(hand),
                          atol=1e-6)))
```

```{.python .input #policy-gradient-the-score-function}
%%tab jax
rng = np.random.default_rng(0)
check = d2l.Policy.tabular(16, 4)
check.policy.embedding[...] = jnp.asarray(rng.standard_normal((16, 4)),
                                          jnp.float32)   # a generic table
score = nnx.grad(lambda policy: check.log_prob(
    jnp.array([6]), jnp.array([2]), policy).sum())(check.policy)
probs = np.exp(check.log_prob_np(np.repeat(6, 4), np.arange(4)))
hand = np.zeros((16, 4), dtype=np.float32)
hand[6], hand[6, 2] = -probs, 1 - probs[2]
print(bool(np.allclose(score.embedding[...], hand, atol=1e-6)))
```

:begin_tab:`jax`
JAX 对一个函数求导，而不是对一个就地修改的模块求导，所以检查把策略网络传回 `log_prob`，并对它取 `nnx.grad`，正如 `policy_step` 所做的那样。
:end_tab:

库中 `log_prob` 在状态 6 和动作 2 处的梯度与 :eqref:`eq_softmax_score` 一致，并且在表的其他每一行都为零。

## 策略梯度

期望回报的梯度是什么，能否从智能体自己的回合中估计？回答在一个状态的情形下最为清晰，而且它对轨迹保持同样的形式。

### 最小情形

取一个状态、两个动作，偏好为 $\theta_1$ 和 $\theta_2$。动作 1 赚得奖励 $1$，动作 2 赚得 $0$。记 $p = \pi_\theta(1)$。期望奖励是 $J(\theta) = p$，由 :eqref:`eq_softmax_score`，它对 $\theta_1$ 的导数是 $p(1 - p)$。假设我们无法计算 $p$，只能尝试动作。导数仍然可以写成对该策略自身动作的平均。把每一项乘以并除以 $\pi_\theta(a)$：

$$
\begin{aligned}
\frac{\partial J}{\partial \theta_1} &= \sum_a r(a)\, \frac{\partial \pi_\theta(a)}{\partial \theta_1} = \sum_a \pi_\theta(a)\, r(a)\, \frac{\partial \log \pi_\theta(a)}{\partial \theta_1} \\
&= \mathbb{E}_{a \sim \pi_\theta}\Big[ r(a)\, \frac{\partial \log \pi_\theta(a)}{\partial \theta_1} \Big].
\end{aligned}
$$

于是一个采样得到的动作、其奖励乘以它的得分，就是导数的一个估计。以概率 $p$ 样本是动作 1，其奖励为 $1$、得分为 $1 - p$；以概率 $1 - p$ 奖励为零，估计也为零。均值是 $p(1 - p)$，正是导数本身。二阶矩是 $p(1-p)^2$，所以标准差是 $(1-p)\sqrt{p(1-p)}$，它是均值的

$$\sqrt{\frac{1 - p}{p}}$$

倍。当能获益的动作很少见时，估计平均而言正确，但在几乎每一次单独抽样中都没用：它通常是零，偶尔又大了约 $1/p$ 倍。对 $n$ 个独立抽样取平均，把这一比值除以 $\sqrt n$。

湖面在学习开始时具有同样的结构。均匀策略在约 $1.4\%$ 的回合中到达目标（:numref:`sec_valueiter`），在平静冰面与湿滑冰面上都是如此，因为一条均匀随机的命令就是一次均匀随机的移动。没有到达目标的回合什么也赚不到。在 $p = 0.014$ 时该比值是 $8.4$，而一个 16 回合的批以概率 $(1 - 0.014)^{16} \approx 0.80$ 完全不包含成功。于是每五个批中有四个给出的估计为零。本节的其余部分用轨迹代替这两个动作，做同样的计算。

### 轨迹上的优化问题

在湖面上，一个回合是一条轨迹 $\tau = (s_0, a_0, r_0, s_1, a_1, r_1, \ldots, s_T)$，它在第一个终止状态 $s_T$ 结束，所以其长度 $T$ 是随机的。智能体选择每个动作，环境选择每个后继状态，因此一条轨迹的概率是策略的因子、转移核的因子与 :numref:`sec_mdp` 的起始分布 $\mu_0$ 的乘积：

$$P(\tau; \theta) = \mu_0(s_0) \prod_{t=0}^{T-1} \pi_\theta(a_t \mid s_t)\ P(s_{t+1} \mid s_t, a_t).$$
:eqlabel:`eq_traj_prob`

只有策略的因子依赖于 $\theta$。目标是在这些轨迹上的期望回报，其中 $R(\tau) = \sum_{t=0}^{T-1} \gamma^t r_t$：

$$J(\theta) = \mathbb{E}_{\tau \sim P(\cdot;\, \theta)} \big[ R(\tau) \big] = \sum_{\tau} R(\tau)\ P(\tau; \theta).$$
:eqlabel:`eq_pg_objective`

湖面的起始状态固定，所以在 :numref:`sec_valueiter` 的记号下 $J(\theta) = V^{\pi_\theta}(s_0)$。在验证器任务上，$\mu_0$ 是四个提示上的均匀分布。

### 对数导数技巧

最小情形的那一步原封不动地适用。固定轨迹的回报 $R(\tau)$ 不依赖于 $\theta$；只有它的概率依赖于 $\theta$。把梯度移入求和内部，并乘以再除以 $P(\tau;\theta)$，得到

$$
\begin{aligned}
\nabla_\theta J(\theta) &= \sum_\tau R(\tau)\ \nabla_\theta P(\tau; \theta) = \sum_\tau P(\tau; \theta)\ R(\tau)\ \frac{\nabla_\theta P(\tau; \theta)}{P(\tau; \theta)} \\
&= \sum_\tau P(\tau; \theta)\ R(\tau)\ \nabla_\theta \log P(\tau; \theta),
\end{aligned}
$$

也就是说，

$$\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim P(\cdot;\, \theta)} \Big[ R(\tau)\ \nabla_\theta \log P(\tau; \theta) \Big].$$
:eqlabel:`eq_pg_gradient`

恒等式 $\nabla \log P = \nabla P / P$ 称为*对数导数技巧*（log-derivative trick）。它把梯度变回当前策略所产生的轨迹上的平均，而这些轨迹我们可以采样。对轨迹的求和是无限的，因为一个回合可以持续任意步数。把梯度移到内部仍然是允许的：在 softmax 策略下，每个状态都有正概率在若干步内到达终止状态，因此长回合呈指数级罕见，而每一步都加上一个长度有界的得分。

### 转移概率的抵消
:label:`subsec_pg-cancellation`

梯度中仍然含有 $\log P(\tau;\theta)$，而 $P(\tau;\theta)$ 含有转移核，智能体并不知道它。乘积 :eqref:`eq_traj_prob` 的对数是一个和，求导后只剩策略的项：

$$
\begin{aligned}
\nabla_\theta \log P(\tau; \theta) &= \nabla_\theta \Big[ \log \mu_0(s_0) + \sum_{t=0}^{T-1} \log \pi_\theta(a_t \mid s_t) + \sum_{t=0}^{T-1} \log P(s_{t+1} \mid s_t, a_t) \Big] \\
&= \sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t \mid s_t).
\end{aligned}
$$

:numref:`fig_rl_trajectory_chain` 画出了这条因子链。起始分布和转移核不依赖于 $\theta$，所以它们的对数梯度为零。核仍然决定了我们采样哪些轨迹，但估计量从不求值它。这正是该方法*无模型*的原因，也点明了推导所需的假设：动力学不得依赖于策略的参数（练习 :exref:`ex_policy-gradient-parameter-dependent-dynamics` 去掉了这一假设）。

![一条轨迹的概率作为一条因子链，$P(\tau;\theta) = \mu_0(s_0)\prod_t \pi_\theta(a_t \mid s_t)\,P(s_{t+1} \mid s_t, a_t)$。只有策略因子（蓝色，在链上方）依赖于 $\theta$。起始分布与转移核（灰色，在下方）不依赖，因此它们的对数梯度为零，而一条轨迹的得分是策略的得分之和，无需知道 $P$ 即可计算。](../img/mdl-rl-trajectory-chain.svg)
:label:`fig_rl_trajectory_chain`

### REINFORCE 估计量

把得分之和代入 :eqref:`eq_pg_gradient`，并用当前策略采样的 $n$ 条轨迹 $\tau_1, \ldots, \tau_n$ 上的平均替换期望，得到

$$\hat{u} = \frac{1}{n} \sum_{i=1}^n R(\tau_i) \sum_{t=0}^{T_i-1} \nabla_\theta \log \pi_\theta(a_t^i \mid s_t^i).$$
:eqlabel:`eq_reinforce`

每条轨迹都推高它采取的每个动作的对数概率，推高的幅度与其回报成正比。这就是开头那个猜测，每一项的期望都是 $\nabla_\theta J(\theta)$，所以 $\hat u$ 是梯度的无偏估计。REINFORCE :cite:`Williams.1992` 以步长 $\eta$ 取上升步 $\theta \leftarrow \theta + \eta\, \hat u$，然后从更新后的策略采样一个新的批。在湖面上每个回报都非负，所以每个被采样的动作都被推高。未被采样的动作通过得分中 $-\pi_\theta(\cdot\mid s)$ 的部分失去概率，而回报为零的回合什么也不改变。

:numref:`fig_rl_score_ascent` 为一个具有连续动作的一步问题画出了一步，这是四个动作上的 softmax 无法画成曲线的。策略是高斯分布 $\mathcal{N}(a; \mu, 1)$，它关于均值的得分是 $a - \mu$。一个回合就是单个动作 $a$，所以它的回报 $R(a)$ 就是该动作的奖励，而这一步读作 $\mu \leftarrow \mu + \eta\, \frac{1}{n}\sum_i R(a_i)(a_i - \mu)$：均值朝着那些收益最多的采样动作移动。十二个样本把它移到 $0.32$，而精确梯度会把它移到 $0.52$。

![一步问题上的一个 REINFORCE 步。策略是 $\pi_\theta(a) = \mathcal{N}(a; \mu, 1)$，$\mu = 0$，奖励是 $R(a) = 0.4 + 2e^{-(a-2)^2/2}$，所以期望奖励是 $J = 0.92$，精确梯度是 $\mathrm{d}J/\mathrm{d}\mu = 0.52$。(a) 十二个采样动作各自推高自己的对数概率，以各自的奖励加权；所有奖励都为正，所以每个箭头都朝上。(b) 取 $\eta = 1$ 的步 $\mu \leftarrow \mu + \eta\,\frac{1}{12}\sum_i R(a_i)(a_i - \mu)$ 把均值从 $0$ 移到 $0.32$，朝奖励更高的动作方向；精确梯度则会把它移到 $0.52$。](../img/mdl-rl-score-ascent.svg)
:label:`fig_rl_score_ascent`

## 在运行示例上的 REINFORCE

验证器任务每个回合只有一步，也没有转移，所以每个量都能精确计算。湖面的回合有若干步，还有一个更新从不读取的转移核。

### 验证器任务

:numref:`sec_mdp` 的验证器任务有四个算术提示 $x$，以及九个由所有提示共用的候选回答 $y$。策略是一张表 $\theta$，每个提示一行偏好，$\pi_\theta(y \mid x)$ 是第 $x$ 行的 softmax，验证器对正确答案支付 $r(x, y) = 1$，否则支付 $0$。一条轨迹就是对某个提示的单个回答，概率为 $\mu_0(x)\,\pi_\theta(y \mid x)$，完全没有核。$\theta$ 的第 $x$ 行只影响提示 $x$ 的期望得分 $J_x(\theta) = \sum_y \pi_\theta(y \mid x)\, r(x, y)$，并且把 :eqref:`eq_softmax_score` 中的状态换成提示后，它的精确梯度是九项之和：

$$\nabla_{\theta_x} J_x(\theta) = \sum_{y} \pi_\theta(y \mid x)\, r(x, y)\, \big( e_y - \pi_\theta(\cdot \mid x) \big).$$

REINFORCE 用 $K$ 个采样回答上的平均替换这个和。`verifier_step` 为每个提示采样 $K$ 个回答，用函数 `weighting` 把它们的奖励变成权重，并用 `lr` $= \eta$ 乘以 $K$ 个得分的加权平均来移动 $\theta$ 的对应行。取 `weighting = lambda r: r` 时权重就是奖励，这一步就是 :eqref:`eq_reinforce`；:numref:`sec_baselines` 会传入其他加权方式。检查器是参数 `reward`，所以同一个步骤可以对着不同的验证器训练。

```{.python .input #policy-gradient-the-reinforce-estimator-4}
%%tab pytorch, jax
def verifier_step(task, theta, K, reward, rng, weighting, lr=2.0):  #@save
    """One REINFORCE step on a VerifierTask: K responses per prompt, each
    score e_y - pi(.|x) (eq_softmax_score) weighted by weighting(rewards of
    the prompt's K responses), averaged over the K, one ascent step."""
    pi, g = task.policy(theta), np.zeros_like(theta)
    eye = np.eye(len(task.resp))
    for x in range(len(task.prompts)):         # one group of K per prompt
        ys = rng.choice(len(task.resp), K, p=pi[x])
        w = weighting(np.array([reward(x, y) for y in ys]))
        g[x] = (eye[ys] - pi[x]).T @ w / K
    return theta + lr * g
```

精确匹配验证器只对正确回答 $y^*$ 支付，所以对提示 $x$ 的估计是 $\frac{c}{K}\big(e_{y^*} - \pi_\theta(\cdot \mid x)\big)$，其中 $c$ 统计 $K$ 个回答中正确的个数。计数 $c$ 是成功概率 $p = \pi_\theta(y^* \mid x)$ 的二项随机变量，所以该估计的均值是 $p\,(e_{y^*} - \pi_\theta(\cdot\mid x))$，即精确梯度，相对标准差是 $\sqrt{(1-p)/(Kp)}$：它是最小情形中那个比值除以 $\sqrt K$ 的结果。在参考表上，两个可回答提示的 $p \approx 1/8$，所以 $K = 16$ 的一组应当偏离梯度长度约 $0.66$。

下一个单元检验这个预测。它在参考表上抽取 10,000 个估计（在 `lr=1.0` 时，步减去 $\theta$ 就是估计），并以 $\eta = 2$ 走一步：

```{.python .input #policy-gradient-the-reinforce-estimator-5}
%%tab pytorch, jax
task = d2l.VerifierTask()
theta0, pi0, R = task.theta_ref, task.policy(task.theta_ref), task.R
exact = pi0 * R - pi0 * (pi0 * R).sum(axis=1, keepdims=True)  # nine terms
rng = np.random.default_rng(0)
U = np.stack([verifier_step(task, theta0, 16, task.verify, rng, lambda r: r,
                            lr=1.0) - theta0 for _ in range(10_000)])
err = lambda u: np.linalg.norm(u - exact) / np.linalg.norm(exact)
print(f'one K=16 estimate is off by '
      f'{np.sqrt(np.mean([err(u) ** 2 for u in U])):.2f} of the gradient (RMS)')
print('the mean of M of them: ' + ', '.join(
    f'M={M}: {err(U[:M].mean(axis=0)):.3f}' for M in (10, 100, 1000, 10_000)))
print(f'groups without a success, per prompt: '
      f'{np.round((U == 0).all(axis=-1).mean(axis=0), 2)}')
after = [task.success(task.policy(theta0 + 2.0 * u)) for u in U]
print(f'success {task.success(pi0):.3f}; one step with lr = 2 gives '
      f'{task.success(task.policy(theta0 + 2.0 * exact)):.3f} (exact gradient),'
      f' median {np.median(after):.3f} (sampled)')
```

单个估计偏离梯度长度 $0.66$，与预测一致。$M$ 个估计的均值的误差随 $M$ 增大而持续下降，平均而言如同 $0.66/\sqrt M$，并且看不出下限：该估计量是无偏的。每个估计相当于每个可回答提示上的一次二项计数，所以单次平均可能远低于该速率，也可能高达其两倍左右。在每个可回答提示上，约 $12\%$ 的组不含正确回答，$(7/8)^{16} \approx 0.12$，因而贡献为零。在 `8*8` 和 `9*9` 上没有任何候选能通过验证器，每个组都是空的：无论采样多少，都无法为没有任何回答能解决的提示产生梯度。以 $\eta = 2$ 走一个精确步，把成功率从 $0.062$ 提升到 $0.077$，而采样步在中位数上表现大致相同。在这个任务上采样步从不会降低成功率，因为唯一带权重的得分来自正确回答。

### 湖面

在湖面上，一个回合有多步，核也参与进来。我们使用平静的冰面，那里每条命令都按意图移动智能体，而不是前面各节的湿滑冰面。原因在于一个回合能说明单个动作多少信息。在均匀起点上，两张地图给出相同的行走和相同的约 $1.4\%$ 的成功概率。但在湿滑冰面上，一条命令以各 $1/3$ 的概率让智能体沿其自身方向或任一垂直方向移动，所以它唯一能控制的是智能体不朝相反方向移动。在均匀起点上，这使得湿滑冰面上的精确梯度只有平静冰面上的三分之一长，而单回合估计的噪声却大致相同，因此要达到同样的精度，批必须大九倍（练习 :exref:`ex_policy-gradient-theorem-table` 推导这个系数）。

随着策略改进，差距会扩大：湿滑冰面上成功的回合持续几十步而不是六步，所以每次成功要在更多动作之间分摊，并被 $\gamma^{T-1}$ 折扣。REINFORCE 在湿滑冰面上仍然能学，只是很慢（练习 :exref:`ex_policy-gradient-softmax-plateaus`）。

我们为这张地图去掉了 Gymnasium 默认的 100 步上限。目标 :eqref:`eq_pg_objective` 定义在完整回合上，而被截断回合的奖励之和并不是它的回报（:numref:`sec_mdp`）。softmax 策略给每个动作正概率，所以在这张地图上每个回合都以概率一结束，而 10,000 步的上限只是一层保险，远高于这些运行所产生的任何回合：

```{.python .input #policy-gradient-parameterizing-the-policy}
%%tab pytorch, jax
gamma = 0.95
env = gym.make('FrozenLake-v1', is_slippery=False, max_episode_steps=10_000)
```

`Batch` 用平坦数组存储若干回合的转移，并记录每个回合最后一步之后的下标。`episode_returns` 为每个回合计算 $R(\tau)$，`per_step` 把每个回合的一个值重复到该回合的各步上，从而把回报变成其每个动作的权重。这个容器还记录后继状态和一个标志 `term`，它标记的是*终止*，绝不是*截断*：按 :numref:`sec_mdp` 的规则，被截断的回合并未到达终止状态。这里每个湖面回合都会终止，所以只有在回合被截断之后这个标志才起作用。

```{.python .input #policy-gradient-an-optimization-problem-over-trajectories-1}
%%tab pytorch, jax
class Batch:  #@save
    """A flat batch of transitions, plus the episode boundaries."""
    def __init__(self, obs, act, rew, next_obs, term, ep_ends):
        self.obs, self.act, self.rew = obs, act, rew
        self.next_obs, self.term = next_obs, term
        self.ep_ends = ep_ends    # one past the last step of each episode

    def __len__(self):
        return len(self.rew)

    def episodes(self):
        """Yield one slice per episode."""
        start = 0
        for end in self.ep_ends:
            yield slice(start, end)
            start = end

    def episode_returns(self, gamma=1.0):
        """R(tau), the discounted return, one number per episode."""
        return np.array([(gamma ** np.arange(ep.stop - ep.start)
                          * self.rew[ep]).sum() for ep in self.episodes()])

    def per_step(self, values):
        """Repeat one value per episode over that episode's steps."""
        return np.repeat(values, np.diff(self.ep_ends, prepend=0))
```

`rollout` 填充一个批。它用任何写成函数 `policy(obs, rng) -> action` 的策略玩完整回合，即 :numref:`sec_valueiter` 中 `evaluate` 的行动协议，并追加每一步的状态、动作、奖励、后继状态和终止标志。智能体的所有随机性都来自 NumPy 生成器 `rng`，所以种子固定了每个被采样的回合。

```{.python .input #policy-gradient-an-optimization-problem-over-trajectories-2}
%%tab pytorch, jax
def rollout(env, policy, num_episodes, rng):  #@save
    """Collect complete episodes from `policy(obs, rng) -> action` as a
    Batch. `term` records `terminated`, never `truncated`: a time-limit cut
    is not a terminal state. All sampling runs through the numpy `rng`."""
    cols, ep_ends = [[] for _ in range(5)], []
    for _ in range(num_episodes):
        obs, done = env.reset()[0], False
        while not done:
            act = policy(obs, rng)
            next_obs, reward, terminated, truncated, _ = env.step(act)
            done = terminated or truncated
            for col, val in zip(cols, (obs, act, reward, next_obs,
                                       float(terminated))):
                col.append(val)
            obs = next_obs
        ep_ends.append(len(cols[0]))
    obs, act, rew, next_obs, term = (np.asarray(c) for c in cols)
    return Batch(obs, act, rew.astype(np.float32), next_obs,
                 term.astype(np.float32), np.asarray(ep_ends))
```

训练循环复用 :numref:`sec_imitation` 的 `policy_step`，它在一个批的 $N$ 步上对 $\frac{1}{N}\sum_t w_t \log \pi_\theta(a_t \mid s_t)$ 执行一次优化器步。行为克隆传入 $w_t = 1$；REINFORCE 传入包含第 $t$ 步的回合的回报。在内部，`policy_step` 最小化这个和的负值，即*代理损失*，它的值并不能说明策略表现如何；只有它在当前 $\theta$ 处的梯度，也就是那个估计，才重要。

有两处细节与 :eqref:`eq_reinforce` 不同。第一，`policy_step` 除以步数 $N$ 而不是回合数 $n$，这把估计除以该批的回合平均长度，一个逐批变化的因子。第二，优化器是 `Policy.tabular` 的学习率为 $0.1$ 的 Adam，而不是朴素步 $\theta \leftarrow \theta + \eta\hat u$。朴素的上升在动作概率很小的任何地方都爬得很慢，因为由 :eqref:`eq_softmax_score`，其偏好的梯度带着该概率作为因子，而 Adam 把每个坐标移动约等于其学习率的量（练习 :exref:`ex_policy-gradient-softmax-plateaus` 比较二者）。循环收集一个新批，用各步所属回合的回报给每步加权，走一步，并产出该批的平均回报及其步数：

```{.python .input #policy-gradient-the-reinforce-estimator-1}
%%tab pytorch, jax
def train_reinforce_tabular(ac, env, gamma, seed, num_updates=256,  #@save
                            batch_episodes=16):
    """REINFORCE: a fresh batch from the current policy, every step of a
    trajectory weighted by that trajectory's return, one ascent step.
    Yields the batch's mean return and its number of steps."""
    rng = np.random.default_rng(seed)      # one stream for all sampling
    env.reset(seed=seed)
    for _ in range(num_updates):
        batch = rollout(env, ac.act, batch_episodes, rng)
        R = batch.episode_returns(gamma)
        d2l.policy_step(ac, batch.obs, batch.act, batch.per_step(R))
        yield float(R.mean()), len(batch)
```

我们从均匀策略训练十二个智能体，每个都有自己的种子，并画出每个训练批的平均回报（$J(\theta)$ 的一个估计）相对于六步路径的天花板 $\gamma^5 \approx 0.774$ 的位置：

```{.python .input #policy-gradient-the-reinforce-estimator-2}
%%tab pytorch, jax
agents = [d2l.Policy.tabular(16, 4) for _ in range(12)]  # uniform policies
runs = np.array([list(train_reinforce_tabular(ac, env, gamma, seed))
                 for seed, ac in enumerate(agents)])     # (seed, update, 2)
curves, steps = runs[..., 0], runs[..., 1].astype(int)
d2l.plot_curves({'REINFORCE': curves}, xlabel='update',
                ylabel='mean return of the batch', reference=gamma ** 5)
```

图中显示十二次运行的中位数，并配一条从最慢到最快的范围带。中位数起初是平的，因为正如最小情形所预言的，大多数早期批不含成功，估计为零。一旦某个批成功，它的动作变得更可能，成功变得更频繁，平均回报迅速上升。每次运行都在几十次更新内接近虚线天花板，并停留在略低于它的位置，因为策略仍然是随机的，有时会离开最短路径。下一个单元显示第一个智能体学到的策略，以及每个格子最可能的动作及其概率：

```{.python .input #policy-gradient-the-reinforce-estimator-3}
%%tab pytorch, jax
probs = agents[0].probs(16, 4)
d2l.show_grid(env.unwrapped.desc, probs.max(axis=1), probs.argmax(axis=1))
```

策略集中到通往目标的三条最短路径之一，由恰好最先成功的那些回合选出。洞和目标处保持均匀，因为从不采取任何动作。所选路径之外的格子保留它们从经过这些格子的早期成功回合中获得的多数偏好。只有当某个回合途经它们时它们才改变，而随着路径逐渐稳定，这种情况变得罕见；在两次访问之间，Adam 的动量把上一次改变延续几十次更新，然后就停下不动。这个循环里没有任何东西对转移核求值：`rollout` 记录了模拟器采样的后继状态，而更新只读取状态、动作和回报。这正是 :numref:`subsec_pg-cancellation` 的抵消在起作用，而验证器任务因为没有核，无法展示这一点。

## 策略梯度定理

REINFORCE 用整条轨迹的回报给每个动作的得分加权，包括在该动作之前就已到达的奖励。一个动作不可能影响已经收集到的奖励，所以这些奖励平均而言不应有所贡献。策略梯度定理 :cite:`Sutton.McAllester.Singh.ea.2000` 把这一点精确化，并把梯度重写成策略所访问状态上的平均，而不是整条轨迹上的平均。为陈述它，令回合结束之后链停留在其终止状态、奖励为零，于是 $s_t$ 对每个 $t$ 都有定义。记 $d^{\pi_\theta}_t(s) = \Pr(s_t = s)$ 为 $s_t$ 在 $\pi_\theta$ 下的分布，并记

$$d^{\pi_\theta}_\gamma(s) = (1 - \gamma) \sum_{t \geq 0} \gamma^t\, d^{\pi_\theta}_t(s)$$

为它随时间的折扣平均，即*折扣状态占用分布*。因子 $1-\gamma$ 使权重 $\gamma^t$ 之和为一，所以 $d^{\pi_\theta}_\gamma$ 是状态上的概率分布。

### 陈述与证明

**命题（策略梯度定理）。** *对于目标 $J(\theta) = \mathbb{E}_{s_0 \sim \mu_0} [V^{\pi_\theta}(s_0)]$，*

$$
\begin{aligned}
\nabla_\theta J(\theta) &= \mathbb{E}_{\tau \sim P(\cdot;\, \theta)} \Big[ \sum_{t \geq 0} \gamma^t\, \nabla_\theta \log \pi_\theta(a_t \mid s_t)\ Q^{\pi_\theta}(s_t, a_t) \Big] \\
&= \frac{1}{1 - \gamma}\, \mathbb{E}_{s \sim d^{\pi_\theta}_\gamma,\ a \sim \pi_\theta(\cdot \mid s)} \Big[ \nabla_\theta \log \pi_\theta(a \mid s)\ Q^{\pi_\theta}(s, a) \Big]
\end{aligned}
$$
:eqlabel:`eq_pg_theorem`

**证明。** 由 :eqref:`eq_pg_gradient` 与抵消，$\nabla_\theta J = \mathbb{E}\big[\sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)\, R(\tau)\big]$。在每个 $t$ 处，把回报拆成 $t$ 之前的奖励与从 $t$ 起的奖励。$t$ 之前的奖励在智能体站到 $s_t$ 时就已固定，而 $a_t$ 仍待抽取，并且在给定 $s_t$ 时 $a_t$ 的得分均值为零：$\sum_a \pi_\theta(a \mid s)\nabla_\theta \log\pi_\theta(a\mid s) = \sum_a \nabla_\theta \pi_\theta(a\mid s) = \nabla_\theta 1 = 0$。所以较早的奖励贡献为零。对从 $t$ 起的奖励，以 $(s_t, a_t)$ 为条件：由马尔可夫性质，其期望折扣和为 $\gamma^t Q^{\pi_\theta}(s_t, a_t)$。这给出第一种形式。对第二种形式，按所访问的状态对 $t$ 上的和分组：对任意函数 $f$，$\mathbb{E}\big[\sum_t \gamma^t f(s_t, a_t)\big] = \sum_s \sum_t \gamma^t d^{\pi_\theta}_t(s)\ \mathbb{E}_{a \sim \pi_\theta(\cdot\mid s)} f(s, a)$，再代入 $d^{\pi_\theta}_\gamma$ 的定义。在终止状态处 $Q^{\pi_\theta} = 0$，所以回合结束之后的各步没有贡献。$\blacksquare$

### 推论

该定理有三点推论。第一，时刻 $t$ 的得分只需要从 $t$ 起的奖励，因为证明已把较早的奖励作为零均值噪声去掉，所以去掉它们的估计量有相同的均值，而且通常噪声更小。第二，梯度是策略所访问状态上的平均，以访问的频繁程度和早晚加权，所以策略很少到达的状态获得很小的梯度，而一个从不访问它的批给它的行一个恰好为零的估计；这就是为什么上面学到的路径之外的格子几乎不变。第三，许多实现从第一种形式中去掉了因子 $\gamma^t$。这把 $d^{\pi_\theta}_\gamma$ 换成状态的未折扣访问频次，改变了较晚访问的状态的相对权重，一般会得到一个不是任何目标函数梯度的更新 :cite:`Nota.Thomas.2020`。练习 :exref:`ex_policy-gradient-discount-that-implementations-drop` 考察这一差别。

## 代价与局限

### 在策略数据的要求

估计量 :eqref:`eq_reinforce` 对从*当前*策略抽取的轨迹取平均。一次更新之后参数已经改变，已经收集的轨迹不再服从 $P(\tau;\theta)$。具有这种要求的方法称为*在策略*（on-policy），它们为每次更新收集一个新批。Q-learning 是*离策略*（off-policy）的：它的更新从任何行为策略产生的转移中学习贪心策略（:numref:`sec_qlearning`）。我们用环境步来统计 REINFORCE 使用的数据：

```{.python .input #policy-gradient-on-policy-fresh-data-after-every-update}
%%tab pytorch, jax
hit = (curves >= 0.7).argmax(axis=1) + 1   # batches until the mean is 0.7
to_hit = np.array([s[:k].sum() for s, k in zip(steps, hit)])
for name, x in [('batches until a batch mean reaches 0.7', hit),
                ('environment steps until then', to_hit),
                ('environment steps of the full run', steps.sum(axis=1))]:
    print(f'{name:>38}: median {np.median(x):>6,.0f}, '
          f'range {x.min():,} to {x.max():,}')
```

一个批的平均回报在 25 到 50 次更新后首次达到 $0.7$，大约是天花的 $90\%$，即 3,000 到 7,000 个环境步。256 次更新的完整运行使用约 27,000 步，因为策略停止改进之后很久，每次更新仍在继续收集新批。在同一张地图上，$\alpha = 0.9$ 的表格型 Q-learning 在几乎每次运行中都找到了能到达目标的贪心表，整个运行约需 3,500 步（:numref:`sec_qlearning`）。把一批复用于若干次更新是显而易见的补救，但如果不加修正就不可靠（练习 :exref:`ex_policy-gradient-breaking-policy-rule-purpose`）。

### 无偏性与方差

湖面像验证器任务一样允许与精确梯度对照，因为它的模型是已知的。在 :numref:`sec_valueiter` 中，一个策略的价值解线性系统 $V^\pi = r_\pi + \gamma P_\pi V^\pi$，其中 $P_\pi(s' \mid s) = \sum_a \pi(a \mid s) P(s' \mid s, a)$，$r_\pi(s) = \sum_a \pi(a \mid s)\, r(s, a)$。因此目标是

$$J(\theta) = V^{\pi_\theta}(s_0) = \Big[ \big(I - \gamma P_{\pi_\theta}\big)^{-1} r_{\pi_\theta} \Big]_{s_0}.$$
:eqlabel:`eq_pg_exact_objective`

$P_{\pi_\theta}$ 与 $r_{\pi_\theta}$ 的每个元素都是 $\theta$ 的平滑函数，所以穿过线性求解的自动微分给出精确的 $\nabla_\theta J$。在 `TabularMDP.from_gym` 中，洞和目标是以零奖励吸收的状态，所以求解也计入了终止。我们在种子 3 的运行经过 16 次更新之后冻结一个策略 `probe`，那时它已经开始爬升：

```{.python .input #policy-gradient-unbiasedness-and-variance-1}
%%tab pytorch, jax
probe = d2l.Policy.tabular(16, 4)
list(train_reinforce_tabular(probe, env, gamma, 3, num_updates=16))  # train
mdp = d2l.TabularMDP.from_gym(env, gamma)
```

`policy_objective` 按 :eqref:`eq_pg_exact_objective`，从一张偏好表、一个核 `P[s, a, s']` 和奖励 `r[s, a]` 计算 $J(\theta)$，而框架的 `grad` 穿过求解对它求导。我们在 probe 处计算 $J$ 及其精确梯度：

```{.python .input #policy-gradient-unbiased-and-how-noisy-1}
%%tab pytorch
def policy_objective(theta, P, r, gamma):  #@save
    """J(theta) = V(s0) of the softmax policy, a differentiable linear solve."""
    pi = torch.softmax(theta, -1)
    P_pi = torch.einsum('sa,sat->st', pi, P)
    return torch.linalg.solve(torch.eye(len(P)) - gamma * P_pi,
                              (pi * r).sum(-1))[0]

P, r = torch.as_tensor(mdp.P).float(), torch.as_tensor(mdp.r).float()
theta = probe.policy.weight.detach()
g_exact = torch.func.grad(policy_objective)(theta, P, r, gamma).numpy()
print(f'J(theta) after 16 updates = '
      f'{float(policy_objective(theta, P, r, gamma)):.3f}, '
      f'against the ceiling gamma^5 = {gamma ** 5:.3f}')
```

```{.python .input #policy-gradient-unbiased-and-how-noisy-1}
%%tab jax
def policy_objective(theta, P, r, gamma):  #@save
    """J(theta) = V(s0) of the softmax policy, a differentiable linear solve."""
    pi = jax.nn.softmax(theta, -1)
    P_pi = jnp.einsum('sa,sat->st', pi, P)
    return jnp.linalg.solve(jnp.eye(len(P)) - gamma * P_pi,
                            (pi * r).sum(-1))[0]

P, r = jnp.asarray(mdp.P, jnp.float32), jnp.asarray(mdp.r, jnp.float32)
theta = probe.policy.embedding[...]
g_exact = np.asarray(jax.grad(policy_objective)(theta, P, r, gamma))
print(f'J(theta) after 16 updates = '
      f'{float(policy_objective(theta, P, r, gamma)):.3f}, '
      f'against the ceiling gamma^5 = {gamma ** 5:.3f}')
```

probe 位于均匀策略与天花板之间的中途。现在固定 $\theta$，多次抽取估计量。`tabular_score` 按 :eqref:`eq_softmax_score` 把一个批的加权得分 $w_t\,(e_{a_t} - \pi_\theta(\cdot \mid s_t))$ 求和，每一项进入其状态所在的行。`reinforce_estimate` 用它计算 :eqref:`eq_reinforce` 的一次抽样，正如 `verifier_step` 所做：每一步以其所属回合的回报加权，和再除以 $n$。对每个批量 $n$，我们抽取五十个估计，并打印相对于 $\|\nabla_\theta J\|$ 的三个数：单次抽样的均方根误差、五十次抽样的均值的误差，以及无偏估计量会在该均值中留下的误差，即第一个数除以 $\sqrt{50}$：

```{.python .input #policy-gradient-unbiased-and-how-noisy-2}
%%tab pytorch, jax
def tabular_score(obs, act, w, pi):  #@save
    """sum_t w_t (e_{a_t} - pi(.|s_t)), each term added into row s_t: the
    weighted softmax score (eq_softmax_score) of a batch, the shape of pi."""
    u = np.zeros(pi.shape)
    np.add.at(u, obs, w[:, None] * (np.eye(pi.shape[1])[act] - pi[obs]))
    return u

def reinforce_estimate(env, probe, gamma, n, rng):
    """One draw of eq_reinforce at the frozen tabular policy `probe`: each
    step adds its trajectory's return times its score to row s; the sum is
    divided by n."""
    pi = probe.probs(env.observation_space.n, env.action_space.n)
    batch = rollout(env, probe.act, n, rng)
    w = batch.per_step(batch.episode_returns(gamma))
    return tabular_score(batch.obs, batch.act, w, pi).ravel() / n

rng, g = np.random.default_rng(4), g_exact.ravel()
for n in [4, 16, 64]:
    U = np.stack([reinforce_estimate(env, probe, gamma, n, rng)
                  for _ in range(50)])
    zero = int((U == 0).all(axis=1).sum())
    one = np.sqrt(((U - g) ** 2).sum(axis=1).mean()) / np.linalg.norm(g)
    mean = np.linalg.norm(U.mean(axis=0) - g) / np.linalg.norm(g)
    print(f'n={n:>2}: {zero:>2}/50 zero; one draw off by {one:.2f}, the mean '
          f'of 50 by {mean:.2f} (if unbiased: {one / np.sqrt(50):.2f})')
```

在 $n = 4$ 时，单次抽样偏离它所估计的梯度长度三倍以上，而且有些抽样可能为零，因为批中没有任何回合到达目标。$n$ 每翻两番误差就减半，即最小情形的 $1/\sqrt n$ 规律。在每个 $n$ 上，五十次抽样的均值偏离的程度都与无偏估计量大致相当，所以检验没有发现偏差；练习 :exref:`ex_policy-gradient-testing-unbiasedness` 把它推到多得多的抽样上，那时很小的偏差也会显现。

### 平台与收敛
:label:`subsec_pg-nonconcavity`

目标函数在 $\theta$ 上不是凹的。即使在最小情形中，$J = p$ 也是 $\theta_1 - \theta_2$ 的逻辑函数，两侧都是平的。对非凹函数做梯度上升，一般可能停在糟糕的驻点。对表格型 softmax 策略则不会：不存在次优驻点，而当起始分布给每个状态正概率时，步长足够小的精确梯度上升会收敛到最优策略 :cite:`Agarwal.Kakade.Lee.ea.2021,Mei.Xiao.Szepesvari.ea.2020`。收敛仍可能很慢。当一个状态处更好的动作概率很小时，其偏好的梯度带着该概率作为因子，于是上升沿着平台爬行，而且存在这样的 MDP：精确的 softmax 上升所需的步数随状态数指数增长 :cite:`Li.Wei.Chi.ea.2021`。

固定步长的采样更新还增加第二重风险。少数幸运的批可能使某个状态处的策略在较差的动作上几乎确定，此后能撤销该选择的梯度极小，运行会在很长时间内保持这一承诺 :cite:`Mei.Dai.Xiao.ea.2021`。在平静冰面上，十二次运行都在天花板的几个百分点之内结束；在湿滑冰面上，同样的配方会随着种子停在不同水平，有些远低于最优，练习 :exref:`ex_policy-gradient-softmax-plateaus` 会查明原因。

我们现在只凭一个策略自身的回合及其奖励——不需要模型、专家或价值表——就能改进它，而在验证器任务上，同一个更新已经具有对语言模型进行后训练（post-training）的形态：一个回答就是一条轨迹，它的奖励在末尾到来。估计平均而言是正确的，但在 probe 策略上、每批四个回合时，单次抽样偏离梯度长度三倍以上，而每个失败的回合贡献为零。:numref:`sec_baselines` 会追问，在不移动均值的前提下能去掉多少这种噪声。

## 小结

策略梯度方法通过对期望回报 $J(\theta)$ 做梯度上升，直接改进参数化策略 $\pi_\theta$。对数导数技巧把 $\nabla_\theta J$ 写成策略自身轨迹上的平均，即回报乘以轨迹的得分，而转移核从得分中消失，因此梯度可以在没有模型的情况下从采样回合中估计。REINFORCE 用其回合的回报给每个动作的得分加权，即行为克隆的更新，只是把单位权重换成了回报。在验证器任务和平静冰面上，估计平均而言与精确梯度一致，但在湖面上，小批会偏离梯度长度数倍，而误差只按 $1/\sqrt n$ 缩小。策略梯度定理表明，在一个动作之前收集的奖励只贡献噪声；每次更新都需要来自当前策略的新批。

## 练习

1. **依赖于参数的动力学。** :numref:`subsec_pg-cancellation` 的推导假设
   转移概率不依赖于 $\theta$。当用户看到某物品越频繁、
   点击它的可能反而越低时，推荐系统就违反了这一
   假设。
    1. 假设动力学是 $P_\theta(s_{t+1} \mid s_t, a_t)$。重做
       $\nabla_\theta \log P(\tau; \theta)$ 的推导，并指出那个
       不再消失的项。智能体需要知道什么才能计算
       它？
    1. 在一个单步模型中，推荐系统以概率 $\pi_\theta(1) = \sigma(\theta)$
       展示物品 1，否则展示物品 0，其中 $\sigma$ 是逻辑函数。
       被展示的物品 1 以概率 $1 - \sigma(\theta)$ 被点击，物品 0
       从不被点击，一次点击赚得奖励 $1$。计算 $J(\theta)$ 与
       $\mathrm{d}J/\mathrm{d}\theta$。把这个导数与 REINFORCE 估计
       :eqref:`eq_reinforce` 的期望相比较，后者丢掉了该项。
       在两种情形下，朴素梯度上升分别收敛到
       哪里？
   :exlabel:`ex_policy-gradient-parameter-dependent-dynamics`
1. [code] **稀疏奖励。** 正文的最小情形有一个状态、
   两个动作，动作 1 的奖励为 $1$、动作 2 为 $0$，且
   $p = \pi_\theta(1)$；单样本估计的标准差是其均值的
   $\sqrt{(1-p)/p}$ 倍。在湖面上，类似量是均匀策略的
   回合到达目标的概率 $p_0 \approx 0.014$，它在
   :numref:`subsec_vi_slippery_ice` 中由 $\gamma = 1$ 处的策略
   评估计算得出。
    1. 没有成功的批给出零估计，随后 `policy_step`
       让零表保持不变，所以策略在第一次成功之前
       一直是均匀的。直到并包括第一个非零估计
       为止的更新次数服从什么分布？对 16 回合的批，
       它的均值是多少？为十二次训练运行中的每一次
       记录这个数，并与预测以及训练曲线的平坦
       起点相比较。
    1. 证明 $n$ 个独立单样本估计的均值，其标准差是
       均值的 $\sqrt{(1-p)/(np)}$ 倍。在 $p = p_0$ 时，
       每批多少个回合会让标准差等于均值？
       随着训练提高成功概率，答案如何
       变化？
   :exlabel:`ex_policy-gradient-sparse-rewards`
1. [code] **表中的定理。** ● 对表格型 softmax 策略，记
   $\rho_\gamma(s) = \sum_{t \geq 0} \gamma^t d^{\pi_\theta}_t(s)$ 为
   对 $s$ 的折扣访问次数，于是 :eqref:`eq_pg_theorem` 中
   $d^{\pi_\theta}_\gamma = (1 - \gamma)\rho_\gamma$。
    1. 把 :eqref:`eq_pg_theorem` 的占用形式与
       :eqref:`eq_softmax_score` 结合，证明
       $$\frac{\partial J}{\partial \theta_{s,a'}} = \rho_\gamma(s)\, \pi_\theta(a' \mid s) \big( Q^{\pi_\theta}(s,a') - V^{\pi_\theta}(s) \big).$$
    1. 由 :numref:`sec_valueiter` 的习题
       :exref:`ex_value-iter-linear-system`b，$\rho_\gamma^\top$ 是
       $(I - \gamma P_{\pi_\theta})^{-1}$ 中属于 $s_0$ 的那一行。用
       `mdp.P` 和 `mdp.r` 通过线性求解在 `probe` 的参数处计算
       $\rho_\gamma$、$V^{\pi_\theta}$ 与 $Q^{\pi_\theta}$，拼出
       该公式，并与 `g_exact` 比较结果。
    1. 在湿滑冰面上，命令 $a$ 各以 $1/3$ 的概率让智能体沿
       方向 $a$ 或任一垂直方向移动。证明在均匀策略下
       两张地图诱导出同样的链，因而有相同的
       $\rho_\gamma$ 与 $V$，并且湿滑的 $Q(s, a)$ 满足
       $Q_\textrm{slip}(s,a) - V(s) =
       -\tfrac{1}{3}\big(Q_\textrm{calm}(s, \bar a) - V(s)\big)$，其中
       $\bar a$ 是与 $a$ 相反的命令。由此得出在 $\theta = 0$ 处
       湿滑冰面上的精确梯度只有三分之一长，并在
       两张转移表上用 `policy_objective` 检验它。
   :exlabel:`ex_policy-gradient-theorem-table`
1. [code] **复用一批。** ● 修改 `train_reinforce_tabular`，
   对每个批不加任何修正地调用 `policy_step` $k$ 次，
   $k \in \{1, 2, 5, 20\}$。记 $\theta_\textrm{old}$ 为收集该批
   时的参数。
    1. 在平静冰面上，记录批平均回报，以及在第 $k$ 步
       之后、整批上比值
       $\pi_\theta(a_t \mid s_t) / \pi_{\theta_\textrm{old}}(a_t \mid s_t)$
       的均值与最大值；`log_prob_np` 求出两个策略。
       每个 $k$ 在批平均回报达到 $0.7$ 之前需要多少个
       环境步，该比值会长到多大？
    1. 随着 $k$ 增大，各步趋近于固定批上代理目标
       $\sum_t w_t \log \pi_\theta(a_t \mid s_t)$ 的一个极大化点，
       其中 $w_t$ 是包含第 $t$ 步的回合的回报。以闭式
       求出使该目标最大的表格型策略，并用它解释
       (a) 部分的结果。
    1. 在湿滑地图上（`is_slippery=True`），按最终
       $J(\theta)$ 比较 $k = 1$ 与 $k = 20$，该值由湿滑转移表
       按 :eqref:`eq_pg_exact_objective` 计算。
       每次运行只需几秒。用 (b) 部分的闭式解释
       它与平静冰面上的差异。
   :exlabel:`ex_policy-gradient-breaking-policy-rule-purpose`
1. [code] **检验无偏性。** ● 正文的五十次抽样检验
   无法揭示小于五十次抽样噪声的偏差。更敏锐的
   检验对 $M$ 个估计取平均：对无偏估计量，平均的
   误差随 $M$ 增大而持续缩小，而对有偏的估计量，
   它会停在偏差处。
    1. 在 `probe` 的参数处，用 `reinforce_estimate` 在
       $n = 1$ 时抽取 $M = 25{,}600$ 个估计。在对数坐标
       下画出运行平均的误差相对于 $\|$`g_exact`$\|$ 随 $M$
       的变化。解释该曲线的斜率。
    1. 用把 `max_episode_steps` 降到 $20$ 和 $10$ 后重建
       的环境重复测量，把它传给 `reinforce_estimate`，
       使 `rollout` 通过截断结束一些回合。每条曲线
       稳定在什么水平？被截断的估计是哪一目标的
       梯度的无偏估计？
   :exlabel:`ex_policy-gradient-testing-unbiasedness`
1. **softmax 平台。** ● 考虑一个状态、两个动作，
   奖励为 $1$ 和 $0$，初始偏好 $\theta = (0, L)$，
   $L > 0$，于是更好的动作一开始的概率为
   $1/(1 + e^L)$。这就是 :numref:`subsec_pg-nonconcavity` 的
   平台在最小形式下的样子。
    1. 证明 $J$ 只通过 $x = \theta_1 - \theta_2$ 依赖于
       $\theta$，即 $J = \sigma(x)$，其中 $\sigma$ 是逻辑函数。
       由此得出 $J$ 不是凹的。
    1. 证明步长为 $\eta$ 的朴素梯度上升走一步会令 $x$
       增加 $2\eta\, \sigma(x)(1 - \sigma(x))$。把它当作
       一个微分方程，并证明从 $x = -L$ 到达
       $\pi_\theta(1) = 1/2$ 在 $L$ 很大时约需
       $e^L / (2\eta)$ 步。
    1. Adam 被喂以同样的精确梯度，在梯度符号保持
       不变时每步把每个坐标移动约等于其学习率
       $\eta$。估计它需要的步数，并在 $L = 10$、
       $\eta = 0.1$ 时与 (b) 部分的答案比较。
       这一比较对在 `Policy.tabular` 中使用 Adam 有何启示？
    1. [code] 在湿滑地图上用若干种子把
       `train_reinforce_tabular` 运行 1,024 次更新，并用
       :eqref:`eq_pg_exact_objective` 计算最终的 $J(\theta)$。
       在一次远低于 $V^*(s_0)$ 结束的运行中，最终策略
       在哪些状态上几乎确定，对应哪些动作？在那里
       以及在均匀起点计算 $\|\nabla_\theta J\|$。最终
       $\theta$ 是驻点吗？从它以及从 $\theta = 0$ 出发运行
       精确梯度上升，并把所见与 (b)、(c) 两部分联系起来。
   :exlabel:`ex_policy-gradient-softmax-plateaus`
1. [code] **被丢掉的折扣。** ●● 许多实现省略了
   :eqref:`eq_pg_theorem` 轨迹形式中的因子 $\gamma^t$，
   这给出更新场

   $$F(\theta) = \mathbb{E}_{\tau \sim P(\cdot;\, \theta)} \Big[ \sum_{t \geq 0} \nabla_\theta \log \pi_\theta(a_t \mid s_t)\ Q^{\pi_\theta}(s_t, a_t) \Big].$$

   :citet:`Nota.Thomas.2020` 证明 $F$ 不必是任何函数的
   梯度，并构造了一个 MDP，其中沿 $F$ 的精确更新
   会把策略推向最坏的可能策略。下面各部分先在
   FrozenLake 上检验第一个发现，再构造一个小 MDP，
   使沿 $F$ 走一步会降低 $J$，即第二个发现的起点。
    1. 仿照习题 :exref:`ex_policy-gradient-theorem-table`a，
       证明

       $$F_{s,a'}(\theta) = \rho_1(s)\, \pi_\theta(a' \mid s) \big( Q^{\pi_\theta}(s,a') - V^{\pi_\theta}(s) \big),$$

       其中 $\rho_1(s) = \sum_{t \geq 0} \Pr(s_t = s,\ t < T)$ 是
       回合结束前对 $s$ 的期望访问次数。通过一个
       线性求解计算 $\rho_1$，其中把策略转移矩阵中
       属于终止状态的那些行设为零。
    1. 连续可微梯度场的 Jacobian 是 Hessian，因而
       对称。用自动微分在零表和 `probe` 的参数处
       计算 Jacobian $DF$，并以 Frobenius 范数报告
       $\|DF - DF^\top\| / \|DF\|$。
       对 $\nabla_\theta J$ 做同样的检查作为对照。
    1. 在同两个点上测量 $F$ 与 $\nabla_\theta J$ 之间的
       余弦。给出一个实际理由，说明实现为何仍然
       接受 $F$。
    1. 证明对表格型 softmax 策略，在每个 $\theta$ 处都有
       $F(\theta)^\top \nabla_\theta J(\theta) \geq 0$，因此沿 $F$ 走
       一小步绝不会降低 FrozenLake 上的 $J$。然后
       构造一个小型回合制 MDP，其中单个参数控制
       两个依次访问的状态处的策略，并给出一个
       使 $F(\theta)\, \mathrm{d}J/\mathrm{d}\theta < 0$ 的 $\theta$。
   :exlabel:`ex_policy-gradient-discount-that-implementations-drop`

[Discussions](https://d2l.discourse.group/t/36798)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §14.7]{.kicker}

策略梯度与 REINFORCE<br>**softmax 偏好与得分函数 · 对数导数技巧 · 核抵消 · REINFORCE · 策略梯度定理 · 在策略方差**
:::
:::

::: {.slide title="直接从回合回报学习策略"}
[动机与心智模型]{.kicker}

::: {.cols .vc}
::: {.col}
- **从克隆权重到回报权重：** 行为克隆在专家数据上以 $w_t = 1$ 上升 $\frac{1}{N}\sum_t w_t \log \pi_\theta(a_t \mid s_t)$；REINFORCE 展开 $\pi_\theta$ 自身的轨迹，并令 $w_t = R(\tau)$。
- **Williams 的洞见（1992 年）：** 用 $R(\tau)$ 给每个采样动作的得分 $\nabla_\theta \log \pi_\theta(a_t \mid s_t)$ 加权，就得到 $J(\theta) = \mathbb{E}[R(\tau)]$ 的无偏随机梯度。
:::

::: {.col .fig .big}
@fig:ch14-rl-cloning-to-reinforce
:::
:::
:::

::: {.slide title="softmax 偏好与得分函数"}
[对随机策略求导]{.kicker}

因为确定性的 $\mathrm{argmax}$ 策略几乎处处梯度为零且不连续跳跃，策略梯度方法参数化一个平滑的随机策略 $\pi_\theta(a \mid s)$：

$$\pi_\theta(a \mid s) = \frac{e^{\theta_{s,a}}}{\sum_{a''} e^{\theta_{s,a''}}}, \qquad \frac{\partial \log \pi_\theta(a \mid s)}{\partial \theta_{s,a'}} = \mathbf{1}(a' = a) - \pi_\theta(a' \mid s)$$

- **得分向量 $\nabla_\theta \log \pi_\theta(a \mid s)$：** 在状态 $s$ 处，梯度是 $\mathbf{e}_a - \pi_\theta(\cdot \mid s)$——把所选动作的偏好提高 $1 - \pi_\theta(a \mid s)$，并按各动作当前的概率比例降低其他每个动作的偏好。
- **行和为零：** 因为 $\sum_{a'} (\mathbf{1}(a' = a) - \pi_\theta(a' \mid s)) = 0$，得分与常数行平移正交。

@!policy-gradient-the-score-function
:::

::: {.slide title="最小情形：稀有奖励意味着高方差"}
[单状态估计量的偏差与方差]{.kicker}

::: {.cols .vc}
::: {.col}
$$\frac{\partial J}{\partial \theta_1} = \mathbb{E}_{a \sim \pi_\theta}\Big[r(a)\,\frac{\partial \log \pi_\theta(a)}{\partial \theta_1}\Big] = p(1 - p)$$

- **无偏但尖刺：** 以概率 $p$，动作 $1$ 返回估计 $1 - p$；以概率 $1 - p$，动作 $2$ 返回 $0$。
- **相对标准差 $\sqrt{(1 - p)/p}$：** 在 FrozenLake 上 $p \approx 0.014$，单回合噪声是真实梯度的 $8.4\times$。
:::

::: {.col .fig}
@fig:ch14-rl-rare-reward-variance
:::
:::
:::

::: {.slide title="轨迹概率与对数导数技巧"}
[穿过期望求导]{.kicker}

::: {.cols .vc}
::: {.col}
$$P(\tau; \theta) = \mu_0(s_0) \prod_{t=0}^{T-1} \pi_\theta(a_t \mid s_t)\,P(s_{t+1} \mid s_t, a_t)$$

- **对数导数技巧（$\nabla_\theta P = P\,\nabla_\theta \log P$）：** 乘以并除以 $P(\tau; \theta)$，把 $\nabla_\theta \sum_\tau P(\tau; \theta)R(\tau)$ 变回一个可采样的期望 $\mathbb{E}_{\tau \sim P}[R(\tau)\,\nabla_\theta \log P(\tau; \theta)]$。
:::

::: {.col .fig}
@fig:ch14-rl-log-derivative
:::
:::
:::

::: {.slide title="未知转移核为何消失"}
[无模型抵消]{.kicker}

对轨迹乘积 $P(\tau; \theta)$ 取对数，把它变成一个和，其中只有策略项依赖于 $\theta$：

![](../img/mdl-rl-trajectory-chain.svg){.nostretch width=95%}

$$\nabla_\theta \log P(\tau; \theta) = \nabla_\theta\Big[\log \mu_0(s_0) + \sum_{t=0}^{T-1} \log \pi_\theta(a_t \mid s_t) + \sum_{t=0}^{T-1} \log P(s_{t+1} \mid s_t, a_t)\Big] = \sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t \mid s_t)$$

- **无模型梯度估计：** 环境动力学 $P(s_{t+1} \mid s_t, a_t)$ 决定采样哪些轨迹，但它们关于 $\theta$ 的导数恒为零。
:::

::: {.slide title="REINFORCE 估计量与几何直觉"}
[蒙特卡洛策略梯度]{.kicker}

把 $R(\tau)\sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)$ 对 $n$ 条采样轨迹 $\tau_1, \ldots, \tau_n$ 取平均，得到 Williams 的 **REINFORCE** 估计量：

::: {.cols .vc}
::: {.col}
$$\hat{u} = \frac{1}{n}\sum_{i=1}^n R(\tau_i) \sum_{t=0}^{T_i-1} \nabla_\theta \log \pi_\theta(a_t^i \mid s_t^i)$$

- **高斯单步示例：** 对 $\pi_\theta(a) = \mathcal{N}(a; \mu, 1)$，得分是 $\partial_\mu \log \pi_\theta(a) = a - \mu$。
- **奖励加权的拉拽：** 每个采样动作 $a_i$ 按 $R(a_i)$ 的比例把 $\mu$ 拉向 $a_i$，在 12 个样本中把 $\mu$ 从 $0$ 移到 $0.32$（精确梯度为 $0.52$）。
:::

::: {.col .fig}
![](../img/mdl-rl-score-ascent.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="在验证器任务上的 REINFORCE"}
[单步语言模型后训练]{.kicker}

在 `VerifierTask`（4 个提示、9 个回答）上，一条轨迹是单个回答 $y \sim \pi_\theta(\cdot \mid x)$，而 `verifier_step` 为每个提示平均 $K$ 个奖励加权的得分 $\mathbf{e}_y - \pi_\theta(\cdot \mid x)$：

@policy-gradient-the-reinforce-estimator-4

- **灵活的加权钩子：** 传入 `weighting = lambda r: r` 执行的是原版 REINFORCE；在 §{sec_baselines} 中，传入组标准化的奖励，就会把同一个函数变成 GRPO。
:::

::: {.slide title="在验证器任务上检验无偏性"}
[采样估计与精确的九项梯度对比]{.kicker}

把 $10{,}000$ 个独立的 $K = 16$ 组估计与精确的 9 项梯度 $\nabla_{\theta_x} J_x = \sum_y \pi_\theta(y \mid x)r(x, y)(\mathbf{e}_y - \pi_\theta(\cdot \mid x))$ 相比较，证实了我们的理论方差公式：

@!policy-gradient-the-reinforce-estimator-5

- **与 $\sqrt{(1-p)/(Kp)}$ 精确吻合：** 在 $p \approx 1/8$、$K = 16$ 时，单组估计的 RMS 相对误差为 $\sqrt{7 / 16} = 0.66$，而对 $M$ 组取平均会把误差大致缩减为 $0.66/\sqrt{M}$（单次平均可能高达其两倍左右），且不会停在某个偏差水平上。
- **无解提示得到零梯度：** 在 `8*8` 和 `9*9` 上（所有候选的 $r = 0$），$100\%$ 的组都给出 $\hat{u} = \mathbf{0}$。
:::

::: {.slide title="在 FrozenLake 上实现回合式 REINFORCE"}
[轨迹批量与代理损失上升]{.kicker}

`train_reinforce_tabular` 把 $n = 16$ 个完整回合收集进一个平坦的 `Batch`，通过 `batch.per_step(R)` 把每个回合的回报 $R(\tau_i)$ 重复到它的各步上，然后调用 `d2l.policy_step`：

@policy-gradient-the-reinforce-estimator-1

- **为什么先选平静冰面：** 在均匀起点上，湿滑冰面把每个动作的方向控制削弱到 $1/3$，使 $\|\nabla_\theta J\|$ 缩小三倍，为了相同的信噪比需要 $9\times$ 大的批。
:::

::: {.slide title="训练轨迹与学到的策略网格" layout="tight"}
[从平坦探索到确定的最短路径]{.kicker}

在平静的 FrozenLake 上把 `Policy.tabular(16, 4)` 的 12 个种子训练 256 次更新，显示出策略梯度学习特有的 S 形曲线：

::: {.cols .vc}
::: {.col}
@!policy-gradient-the-reinforce-estimator-2
:::

::: {.col}
@!policy-gradient-the-reinforce-estimator-3
:::
:::

- **逃出初始平台：** 早期批大多失败（$\hat{u} = \mathbf{0}$）；一旦某个批到达目标，Adam 就放大那 6 个动作，并锁定到某条 6 步最短路径上（$\gamma^5 \approx 0.774$）。
:::

::: {.slide title="策略梯度定理"}
[因果性与折扣状态占用]{.kicker}

::: {.cols .vc}
::: {.col}
$$\nabla_\theta J(\theta) = \mathbb{E}_\tau\Big[\sum_{t \geq 0} \gamma^t\,\nabla_\theta \log \pi_\theta(a_t \mid s_t)\,Q^{\pi_\theta}(s_t, a_t)\Big]$$

- **因果性抵消：** 过去的奖励 $r_{<t}$ 在 $s_t$ 处已经固定，而 $\mathbb{E}_{a_t}[\nabla_\theta \log \pi_\theta(a_t \mid s_t)] = \mathbf{0}$。
- **状态占用加权：** 按 $d_\gamma^{\pi_\theta}(s) = (1-\gamma)\sum_{t \geq 0} \gamma^t \Pr(s_t = s)$ 缩放 $s$ 处的更新。
:::

::: {.col .fig}
@fig:ch14-rl-causality-credit
:::
:::
:::

::: {.slide title="在策略数据采集的样本代价"}
[REINFORCE 为何每步都需要新回合]{.kicker}

因为期望 $\mathbb{E}_{\tau \sim P(\cdot; \theta)}$ 是在*当前*参数 $\theta$ 下取的，旧的轨迹在单次参数更新之后就已过时：

@!policy-gradient-on-policy-fresh-data-after-every-update

- **在策略的样本税：** 让批回报达到 $0.70$，中位数需要 $32$ 次更新（$4{,}313$ 步），而 256 次更新消耗约 $27{,}000$ 步——相比之下，同一平静湖面上离策略的 Q-learning 约需 $3{,}500$ 步。
:::

::: {.slide title="经由可微线性求解的精确策略梯度"}
[FrozenLake 上的真值参考]{.kicker}

因为 $J(\theta) = V^{\pi_\theta}(s_0) = [(I - \gamma P_{\pi_\theta})^{-1}r_{\pi_\theta}]_{s_0}$ 是 $\theta$ 的光滑有理函数，我们可以穿过 `linalg.solve` 求导，得到精确梯度 $\nabla_\theta J(\theta)$：

@!policy-gradient-unbiased-and-how-noisy-1

- **冻结的 probe 策略：** 种子 3 经过 16 次更新后，probe 达到 $J(\theta) = 0.313$（大致位于均匀策略的 $0.008$ 与 $0.774$ 天花板之间的一半处），为度量估计量噪声提供了一个参考点。
:::

::: {.slide title="对照精确梯度度量 REINFORCE 方差"}
[1/sqrt(n) 缩放规律]{.kicker}

在冻结的 probe 上，对批量 $n \in \{4, 16, 64\}$ 各抽取 50 个独立的 REINFORCE 批估计，量化了原始回报加权的严重噪声：

@!policy-gradient-unbiased-and-how-noisy-2

- **$n = 4$ 时噪声近四个梯度长度：** 单次 4 回合抽样偏离 $\nabla_\theta J$ 达**梯度范数的 $3.85\times$**（且有 $3/50$ 个批完全为零）；把 $n$ 翻两番大致把误差减半（$3.85 \to 1.78 \to 0.96$），而 50 次抽样的均值与 $\textrm{one}/\sqrt{50}$ 相符，证实偏差为零。
:::

::: {.slide title="非凹性、softmax 平台与锁定"}
[策略梯度的优化景观]{.kicker}

尽管 $J(\theta)$ 在 $\theta$ 上非凹（即使一个状态、两个动作，$J(\theta) = \sigma(\theta_1 - \theta_2)$ 也有平坦的 sigmoid 尾部），表格型 softmax 策略梯度具有良性的全局几何，但带有一些实践上的注意事项：

- **没有次优驻点（Agarwal 等，2021；Mei 等，2020）：** 当处处 $\mu_0(s) > 0$ 时，精确的表格型 softmax 梯度上升全局收敛到 $\pi^*$。
- **稀有最优动作上的梯度消失（Li 等，2021）：** 因为 $\partial_{\theta_{s,a}} J \propto \pi_\theta(a \mid s)$，如果最优动作 $a^*$ 当前的概率极小（$\pi_\theta(a^* \mid s) \ll 1$），朴素 SGD 会沿着指数级平台爬行（Adam 的二阶矩归一化会缓解这一点）。
- **噪声下的过早承诺（Mei 等，2021）：** 大的噪声步可能在足够的样本到来以逆转之前，把 $\pi_\theta(\cdot \mid s)$ 推向在次优动作上几乎确定。
:::

::: {.slide title="概念检查：策略梯度与 REINFORCE"}
[检验你的理解]{.kicker}

检验你对得分函数、对数导数抵消以及方差缩放的掌握：

1. **一条幸运的轨迹：** 在均匀策略（$\pi_\theta(a \mid s) = 1/4$）、批量 $n = 16$ 下，假设 15 个回合掉进洞（$R = 0$）、1 个回合用 6 步到达目标（$R = \gamma^5 \approx 0.774$）。在 6 个被访问状态中的每一个，REINFORCE 更新向量 $\hat{u}$ 是多少？
2. **无模型性质：** 如果转移概率 $P(s_{t+1} \mid s_t, a_t)$ 从 $\nabla_\theta \log P(\tau; \theta)$ 中消失了，它们又从哪里进入 $\nabla_\theta J(\theta)$？
3. **批量缩放：** 在冻结的 probe 上，$n = 4$ 个回合的批相对 RMS 误差为 $3.85$。要让单批相对误差降到 $0.50$ 以下，每批大约需要多少个回合？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 只有那一个成功的回合有贡献：在它访问的 6 个状态中的每一个，$\hat{u}_s = \frac{\gamma^5}{16}(\mathbf{e}_{a_t} - \frac{1}{4}\mathbf{1})$，即所取动作上为 $+0.0363$，其他三个动作上为 $-0.0121$。
2. $P(s_{t+1} \mid s_t, a_t)$ 决定了期望 $\mathbb{E}_{\tau \sim P(\cdot; \theta)}[\cdots]$ 所取的采样分布 $P(\tau; \theta)$，而这个分布是由环境模拟器为我们执行的。
3. 因为 RMS 误差按 $1/\sqrt{n}$ 缩放，我们需要每批 $n \approx 4 \times (3.85 / 0.50)^2 \approx 4 \times 59.3 \approx 237$ 个回合，这促使我们在 §{sec_baselines} 中用基线来降低方差。
:::
:::

::: {.slide title="小结：策略梯度基础"}
[要点回顾]{.kicker}

| 概念 | 数学公式 | 作用与实践要点 |
|:--|:--|:--|
| **softmax 得分函数** | $\nabla_{\theta_s} \log \pi_\theta(a \mid s) = \mathbf{e}_a - \pi_\theta(\cdot \mid s)$ | 零和向量，抬高所选动作 $a$ 并抑制其他动作 |
| **对数导数技巧** | $\nabla_\theta P(\tau; \theta) = P(\tau; \theta)\,\nabla_\theta \log P(\tau; \theta)$ | 把期望的梯度转换成得分的期望 |
| **核抵消** | $\nabla_\theta \log P(\tau; \theta) = \sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t \mid s_t)$ | 从梯度估计量中消去未知动力学 $P(s' \mid s, a)$ |
| **REINFORCE 估计量** | $\hat{u} = \frac{1}{n}\sum_{i=1}^n R(\tau_i)\sum_{t=0}^{T_i-1} \nabla_\theta \log \pi_\theta(a_t^i \mid s_t^i)$ | 无偏的在策略蒙特卡洛梯度；高方差（$O(1/\sqrt{n})$） |
| **策略梯度定理** | $\nabla_\theta J = \mathbb{E}_\tau[\sum_{t \geq 0} \gamma^t \nabla_\theta \log \pi_\theta(a_t \mid s_t) Q^{\pi_\theta}(s_t, a_t)]$ | 证明过去的奖励 $r_{<t}$ 与第 $t$ 步得分的期望乘积为零 |
:::

