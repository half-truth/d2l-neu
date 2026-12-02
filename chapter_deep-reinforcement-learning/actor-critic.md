# actor-critic 方法与多步回报
:label:`sec_actorcritic`

:numref:`sec_deeprl` 中的智能体学会了平衡杆，但它学得很慢。它的每次更新都要等待整整八个片段、最多 4,000 步的平衡，然后才对每个动作追问：其所在片段的剩余部分是否比预期更好。:numref:`sec_qlearning` 中的 Q-learning 智能体则无需这样的耐心：它在每次转移之后修改表格中的一个条目，用它对后继状态的估计代替片段的剩余部分。策略梯度智能体能以同样的方式学习吗？

它可以，而且所需的部件已经就在手边。:numref:`sec_deeprl` 中学到的基线 $\hat{V}$ 被训练来预测剩余回报（reward-to-go），即一个状态之后所有奖励的折扣和。既然它预测的是片段的剩余部分，智能体便无须等待：一个奖励加上下一状态处的预测，就可以顶替采样得到的尾部。于是策略成了*执行者*（actor），价值估计成了它的*评价函数*（critic）。:citet:`Barto.Sutton.Anderson.1983` 正是针对这个 cart-pole 问题构建了第一对这样的组合，他们论文中的“自适应评价单元”（adaptive critic element）给了评价函数这个名字。

这种替换用评价函数的误差换取未来的随机性。本节就来算清这笔交易：单次转移能告诉执行者什么、采样尾部要保留多少、以及在 CartPole 上这笔交易的结果如何——在那里，评价函数的误差最终比它所消除的方差更要紧。本章余下的大多数方法都带有某种评价函数，而这里构造的估计量——一步目标与多步目标的几何混合——正是 PPO 所用的那个。

```{.python .input #actor-critic-setup}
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

```{.python .input #actor-critic-actor-critic-and-the-credit-assignment-dial-1}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #actor-critic-actor-critic-and-the-credit-assignment-dial-1}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #actor-critic-actor-critic-methods-and-multi-step-returns-1}
%%tab pytorch, jax
import gymnasium as gym
```

```{.python .input #actor-critic-actor-critic-methods-and-multi-step-returns-2}
%%tab pytorch
torch.set_num_threads(1)
```

我们沿用 :numref:`sec_deeprl` 的任务与智能体。CartPole 的状态是四个数：小车的位置与速度、杆的角度与角速度；它的两个动作是把小车向左或向右推；杆不倒的每一步都支付 $1$；一个片段在 500 步后被截断，因此可能的回报最大为 500。折扣因子为 $\gamma = 0.99$。智能体是 `ActorCritic.mlp`，一个策略网络加一个价值网络，各有一层 64 个单元的隐藏层，并各自配有 Adam 优化器。下面的主训练运行各取 150 次更新、每次八个片段，最多 600,000 个环境步。新超参数 `critic_steps` 设定评价函数每批做多少轮回归，`grad_clip` 限制执行者梯度的范数；两者都会结合训练循环来解释。

```{.python .input #actor-critic-actor-critic-and-the-credit-assignment-dial-2}
%%tab pytorch, jax
gamma, num_updates, batch_episodes = 0.99, 150, 8
num_seeds, critic_steps, grad_clip = 3, 20, 0.5
def cartpole_agent(seed):
    return d2l.ActorCritic.mlp(4, 2, seed=seed)
```

## 时序差分优势

### 自举剩余回报

为了看清评价函数能替代什么，把剩余回报展开一步：

$$\hat{G}_t = r_t + \gamma\, \hat{G}_{t+1}.$$

学到的基线朝剩余回报回归，所以 $\hat{V}(s_{t+1})$ 预测的正是 $\hat{G}_{t+1}$ 所采样的量。与其等待采样，不如代入预测，$\hat{G}_t \approx r_t + \gamma \hat{V}(s_{t+1})$。第 $t$ 步得分上的权重原来是 $\hat{G}_t - \hat{V}(s_t)$；代入后变为

$$\delta_t = r_t + \gamma\, \hat{V}(s_{t+1}) - \hat{V}(s_t),$$
:eqlabel:`eq_td_error_v`

其中 $s_{t+1}$ 为终止状态时 $\hat{V}(s_{t+1}) = 0$。这个*时序差分（TD）误差*比较的是对同一回报的两个预测：一个在 $s_t$ 处作出，另一个晚一步、手握真实奖励时作出。

:numref:`sec_qlearning` 的 TD 误差形式与此相同，只有一处差别。Q-learning 在最优延续上自举，$\max_{a'} \hat{Q}(s', a')$，因为它估计的是最优价值；这里的自举是当前策略自己的延续价值，如同该节的 SARSA 目标。终止掩码跟随 `terminated` 而非 `truncated`：时限只是停止观测而不结束任务，因此被截断处的状态价值不为零（:numref:`sec_mdp`）。`td_target` 从任何把状态映射为价值的函数出发，为 `Batch` 的每一次转移计算目标 $r_t + \gamma \hat{V}(s_{t+1})$；`Batch` 是 `d2l.rollout` 填充的转移与片段边界的扁平记录（:numref:`sec_policygradient`）。它返回一个 NumPy 数组，因此评价函数的梯度不会流经目标。

```{.python .input #actor-critic-the-td-error}
%%tab pytorch, jax
@d2l.add_to_class(d2l.Batch)  #@save
def td_target(self, bootstrap, gamma):
    """r_t + gamma (1 - terminated) V(s'), by a numpy bootstrap."""
    return self.rew + gamma * (1 - self.term) * bootstrap(self.next_obs)
```

与 :numref:`sec_baselines` 的剩余回报估计量一样，执行者的更新省去了因子 $\gamma^t$——它会把片段中靠后的步相对靠前的步打折。

### 手工推演一次转移

三个数字就能说明新权重的含义。假设评价函数在每个状态都预测 $100$，即在 $\gamma = 0.99$ 下永远平衡的价值 $1/(1-\gamma)$。在杆保持不倒的那一步上，$\delta_t = 1 + 0.99 \cdot 100 - 100 = 0$：这一步如预测所料，所采取的动作既不受鼓励也不受打击。在杆倒下的那一步上，片段终止，自举被掩码，$\delta_t = 1 - 100 = -99$：结束片段的动作被狠狠压低。

刚初始化的评价函数在所有状态都预测接近 $0$ 的价值。这时每一步都给出 $\delta_t \approx 1$，无论其动作让杆保持直立还是让它倒下。每个被采取的动作都被推高同样的量，执行者几乎学不到东西，直到评价函数能区分这两种情形。

### 精确评价函数给出优势

在评价函数完美时，TD 误差估计的量与蒙特卡洛权重估计的量相同。暂且假设 $\hat{V} = V^\pi$。动作价值满足 $Q^\pi(s, a) = r(s, a) + \gamma \sum_{s'} P(s' \mid s, a)\, V^\pi(s')$，即用 $V^\pi$ 写出的 :numref:`sec_valueiter` 的贝尔曼方程。因此，将 :eqref:`eq_td_error_v` 对下一状态取平均便得到

$$
\begin{aligned}
\mathbb{E}\big[ \delta_t \mid s_t, a_t \big] &= r(s_t, a_t) + \gamma \sum_{s'} P(s' \mid s_t, a_t)\, V^{\pi}(s') - V^{\pi}(s_t) \\
&= Q^{\pi}(s_t, a_t) - V^{\pi}(s_t).
\end{aligned}
$$

右端就是优势 $A^\pi(s_t, a_t)$：所采取的动作比该状态下策略的平均好多少。:numref:`sec_baselines` 学到的基线用 $\hat{G}_t - \hat{V}(s_t)$ 估计它。一次转移——一个奖励、两次评价函数求值——就给出优势的一个无偏样本，而蒙特卡洛权重需要整个片段的剩余部分。

训练时 $\hat{V}$ 并不等于 $V^\pi$，此时 $\delta_t$ 是优势的有偏估计。:numref:`sec_baselines` 的条件零均值恒等式说：任何在动作之前就固定的量都可以从权重中减去，而不改变梯度的均值。它覆盖 $\hat{V}(s_t)$，后者只依赖当前状态。它不覆盖 $\hat{V}(s_{t+1})$，后者通过下一状态依赖动作，因此评价函数在动作所到达状态处的误差以偏置的形式进入更新（练习 :exref:`ex_actor-critic-why-baseline-argument-does`）。这一偏置叠加在省去 $\gamma^t$ 已经引入的倾斜之上（:numref:`sec_baselines`）。

评价函数自身的更新是采样的策略评估。:numref:`sec_valueiter` 中的策略评估应用贝尔曼期望回溯，其不动点是 $V^\pi$。把 $\hat{V}(s_t)$ 向 $r_t + \gamma \hat{V}(s_{t+1})$ 回归，用一次采样的转移代替了这个期望，正如 Q-learning 用一个样本代替最优性回溯。评价函数估计当前策略的价值，执行者针对该估计改进策略，所以 actor-critic 是 :numref:`sec_valueiter` 广义策略迭代的近似形式。因为回归目标包含 $\hat{V}$ 自身，梯度只取自预测 $\hat{V}(s_t)$ 而不取自目标。这样的更新被称为*半梯度*（semi-gradient）步：其期望更新不是任何固定目标函数的梯度。

### 链式示例

自举能去掉多少方差，又会带来多少偏置？一个小型链式问题可以对两者给出闭式答案。取十个状态 $0, 1, \ldots, 9$。从状态 $s$ 智能体总是移动到 $s+1$，从状态 $9$ 出发的转移结束片段并支付 $1$。每个奖励都带有标准差 $\sigma = 0.15$ 的独立高斯噪声，$\gamma = 0.97$。评价函数的误差为 $e(s) = 0.5\,(1 - s/9)^2$：开头很差，末尾则完全没有。从零初始化出发的 TD 学习往往产生这种形状的误差，因为末端的奖励最先到达靠后的状态。

一个采样 $n$ 个奖励、然后从评价函数在状态 $n$ 处自举的目标，继承了评价函数在那里（经折扣的）误差，以及 $n$ 个奖励的噪声。它的偏置与方差为

$$\textrm{bias} = \gamma^n e(n), \qquad \textrm{variance} = \sigma^2\, \frac{1 - \gamma^{2n}}{1 - \gamma^2},$$

对于 $n \leq 9$；蒙特卡洛目标 $n = 10$ 无偏。$n = 1$ 时偏置为 $0.38$，方差为 $0.02$；$n = 10$ 时偏置为零，方差为 $0.17$。均方误差（偏差的平方加方差）从 $n = 1$ 处的 $0.17$ 降到 $n = 4$ 处的 $0.10$，再回升到 $n = 10$ 处的 $0.17$。

最佳深度落在内部，因为更深的目标从更了解的状态自举。若评价函数在每个状态的误差都是同样的 $0.5$，误差将随自举深度单调变化（练习 :exref:`ex_actor-critic-optimal-bootstrap-depth`）。:numref:`fig_rl_td_mc_spectrum` 画出了这一族目标及实测曲线。

![自举目标族。左：深度为一、二、$n$ 及到终止的回溯图，其中绿色节点标记目标停止采样、转而信任评价函数的状态，并标出本节 $\lambda$-return 在 $\lambda = 0.9$ 时放在其上的权重 $(1-\lambda)\lambda^{n-1}$；右：深度 $n$ 目标在文中十状态链上的偏差、方差与均方误差，在 $20{,}000$ 次 rollout 上测得，最小误差在 $n = 4$ 处。](../img/mdl-rl-td-mc-spectrum.svg)
:label:`fig_rl_td_mc_spectrum`

## actor-critic 更新

### 同一个数驱动的两个更新

两个学习者现在从同一个标量更新。记 $w$ 为评价函数的参数，$\hat{V}_w$ 为评价函数。在转移 $(s_t, a_t, r_t, s_{t+1})$ 之后，两个更新为

$$w \leftarrow w + \alpha\, \delta_t\, \nabla_w \hat{V}_w(s_t), \qquad \theta \leftarrow \theta + \eta\, \delta_t\, \nabla_\theta \log \pi_\theta(a_t \mid s_t),$$
:eqlabel:`eq_actor_critic`

其中 $\alpha$ 是评价函数的步长，与 :numref:`sec_qlearning` 的 TD 学习一样；$\eta$ 是执行者的步长，与 :numref:`sec_policygradient` 的策略梯度一样。评价函数的更新是朝一步目标的半梯度步。执行者的更新是 :numref:`sec_baselines` 的策略梯度步，以 $\delta_t$ 为权重。一个数承担两份工作：$\delta_t$ 告诉评价函数它的预测错了多少，也告诉执行者刚采取的动作最终比评价函数预期的更好还是更差（:numref:`fig_rl_actor_critic_loop`）。由于 $\delta_t$ 只需一次转移，:eqref:`eq_actor_critic` 可以在智能体行动的每一步应用，就像 Q-learning 更新它的表那样，学习不必等任何东西终止才开始。

![actor-critic 循环：一次转移产生一个 TD 误差，它修正评价函数的预测并为执行者的更新加权。](../img/mdl-rl-actor-critic-loop.svg)
:label:`fig_rl_actor_critic_loop`

评价函数的目标随两个网络而动。执行者一步会改变评价函数本应预测的价值，评价函数一步又会改变它自己的目标。如果执行者跑得比评价函数能跟上的更快，执行者就被一个陈旧评价函数的误差加权。:citet:`Konda.Tsitsiklis.2000` 证明了在线性评价函数与衰减步长下 actor-critic 收敛的条件：评价函数的步长必须比执行者的衰减得更慢，使评价函数跟得上当前策略。下面的循环通过让评价函数每批多做几轮回归达到同样的效果。

### 批式循环

代码并没有在每次转移后应用 :eqref:`eq_actor_critic`。它保留了 :numref:`sec_deeprl` 的八片段批次，改变的是对每个批次的处理。评价函数先朝批次的一步目标做 `critic_steps` 轮回归，且在每轮之前用当前评价函数重算目标。朝着包含回归量自身预测的目标做回归被称为*拟合 TD*（fitted TD），而重算目标使其成为移动的目标。执行者随后以重拟合后评价函数的 TD 误差为权重走一步。我们把这个循环称为批式一步 actor-critic。它最有名的近亲是 :citet:`Mnih.Badia.Mirza.ea.2016` 的优势 actor-critic，后者用 $n$ 步优势给同样的得分加权，并加上熵奖励。最早的 A3C 让许多工作线程异步运行；如今的实现所用的同步形式 *A2C* 每收集一次 rollout——来自许多并行环境——就做一次联合梯度步。

执行者的权重是原始 TD 误差，不像 :numref:`sec_deeprl` 的蒙特卡洛权重那样在批次内标准化，原因在于 Adam 缩放步子的方式。Adam 把每个梯度坐标除以其过去平方的滑动平均的平方根——在默认衰减率下这个平均记住大约一千步，比我们的 150 次更新还长。因此无论权重的量级如何，Adam 起初几步的步长大致相同；而后来的步子只有在梯度缩到低于其早期水平时才缩小。随着评价函数改进，TD 误差从训练早期约 $3$ 的标准差降到接近天花板时的 $0.1$ 或更少——到那时多半只是评价函数自己的噪声——Adam 的步子也随之缩小，一次运行约缩到八分之一。若把 TD 误差标准化，梯度会保持在早期水平附近，Adam 会继续沿着由这些噪声决定的方向迈大步（练习 :exref:`ex_actor-critic-gradient-norms`）。

训练早期，原始权重以及随之的执行者梯度都比标准化权重给出的大。我们把梯度范数限制在常见的 $0.5$。在 Adam 下这个上限并不限制一步的大小；它限制的是这些大的早期批次在 Adam 的滑动平均里占多少分量。`policy_step_clip` 就是 :numref:`sec_imitation` 的 `policy_step`——对批次动作的加权对数概率做一次梯度步——再加上这个上限；它返回加上限之前测得的范数。

```{.python .input #actor-critic-a2c-by-name-1}
%%tab pytorch
def actor_loss(ac, obs, act, weight):
    """-(1/n) sum_t w_t log pi(a_t|s_t), the loss of d2l.policy_step."""
    w, obs, act = (torch.as_tensor(x) for x in (weight, obs, act))
    return -(w * ac.log_prob(obs, act)).mean()

def policy_step_clip(ac, obs, act, weight, clip=grad_clip):
    """d2l.policy_step with the actor's gradient norm capped at `clip`;
    returns the norm measured before the cap."""
    loss = actor_loss(ac, obs, act, weight)
    ac.opt_pi.zero_grad()
    loss.backward()
    gnorm = nn.utils.clip_grad_norm_(ac.policy.parameters(), clip)
    ac.opt_pi.step()
    return float(gnorm)
```

```{.python .input #actor-critic-a2c-by-name-1}
%%tab jax
@nnx.jit
def actor_grads(ac, obs, act, w, mask):
    """Gradient of -(1/n) sum_t w_t log pi(a_t|s_t) over the n real rows,
    the loss of d2l.policy_step."""
    return nnx.grad(lambda policy: -(mask * w * ac.log_prob(
        obs, act, policy)).sum() / mask.sum())(ac.policy)

@nnx.jit
def _actor_pass(ac, obs, act, w, mask, clip):
    """One actor step with the gradient norm capped at `clip`; returns the
    norm before the cap."""
    grads = actor_grads(ac, obs, act, w, mask)
    gnorm = optax.global_norm(grads)
    grads = jax.tree.map(lambda g: g * jnp.minimum(1.0, clip / gnorm), grads)
    ac.opt_pi.update(ac.policy, grads)
    return gnorm

def policy_step_clip(ac, obs, act, weight, clip=grad_clip):
    """d2l.policy_step with the actor's gradient norm capped at `clip`;
    returns the norm measured before the cap."""
    return float(_actor_pass(ac, *d2l.padded(obs, act, np.float32(weight)),
                             clip))
```

:begin_tab:`pytorch`
单独的损失是 `actor_loss`，本节末尾的探针会复用它。
:end_tab:

:begin_tab:`jax`
`policy_step_clip` 用 `d2l.padded` 把批次填充到桶长度，正如 `d2l.policy_step` 所做的那样，使编译后的 `_actor_pass` 能在不同长度的批次间复用；掩码把填充行排除在损失之外。单独的梯度是 `actor_grads`，本节末尾的探针会复用它。
:end_tab:

`train` 是主循环。每次更新用 `d2l.rollout` 收集一个批次，向函数 `weight(ac, b)` 询问批次 `b` 每一步执行者的权重，用这些权重做一次带上限的执行者更新，并产出迄今的环境步数、批次的平均回报，以及执行者加上限之前的梯度范数。权重函数还会拟合评价函数，因此对本节的每个估计量循环都保持不变，变的只有权重。actor-critic 的权重是 `td_weight`：`d2l.fit_value`（:numref:`sec_deeprl`）对评价函数的预测与一个目标向量之间的平方误差做一次 Adam 步，`ac.value_np` 在一批状态上求值评价函数，而在评价函数的各轮回归之后，权重就是重拟合后评价函数的原始 TD 误差。

```{.python .input #actor-critic-a2c-by-name-5}
%%tab pytorch, jax
def train(seed, ac, weight, num_updates=num_updates,
          batch_episodes=batch_episodes):
    """Batched policy gradient with the per-step weights weight(ac, b);
    yields (env steps, mean return of the batch, actor grad norm)."""
    rng, env = np.random.default_rng(seed), gym.make('CartPole-v1')
    env.reset(seed=seed)
    steps = 0
    for _ in range(num_updates):
        b = d2l.rollout(env, ac.act, batch_episodes, rng)
        gnorm = policy_step_clip(ac, b.obs, b.act, weight(ac, b))
        steps += len(b)
        yield steps, float(b.episode_returns().mean()), gnorm

def td_weight(ac, b):
    """Actor-critic: refit the critic toward its one-step target, then
    weight each step by the raw TD error of the refitted critic."""
    for _ in range(critic_steps):   # fresh target, one pass, repeat
        d2l.fit_value(ac, b.obs, b.td_target(ac.value_np, gamma))
    return b.td_target(ac.value_np, gamma) - ac.value_np(b.obs)
```

在计算执行者的权重之前先拟合评价函数，这是一个选择。A2C 与多数 GAE 实现都用收集批次时的评价函数计算 TD 误差，然后同时更新两个网络。每次 rollout 只做一步评价函数更新时（如 A2C），先后顺序无关紧要；每批二十轮回归时则可能有关：重拟合后的评价函数在批次自身的状态上要接近 $V^\pi$ 得多，因此完全建立在评价函数之上的执行者权重就带有更少的误差（练习 :exref:`ex_actor-critic-critic-passes` 比较了两种顺序）。

新鲜批次还以第二种方式帮助评价函数。每个批次都来自当前策略及其访问的状态，因此对当前行为有影响的评价函数误差，很可能在下一个批次中遇到相关的转移。这种反馈并不保证收敛：带非线性评价函数的半梯度 TD 即使在自身策略的数据上也可能发散 :cite:`Tsitsiklis.VanRoy.1997`。若在旧策略重放的转移上训练，同样的更新就同时组合了函数近似、自举与离线策略数据，即 :citet:`Sutton.Barto.2018` 所说的*致命三要素*（deadly triad），发散便很常见；:numref:`sec_dqn` 会处理那种情形。

### CartPole 上的自举权重与蒙特卡洛权重

自举权重会学得比它所替代的蒙特卡洛权重更快吗？参照是带学习基线的 REINFORCE，即 :numref:`sec_deeprl` 的循环，写成了第二个权重函数 `mc_weight`，使两臂共享其余每一行。另外两个细节让二者只剩权重的差别：执行者的更新走 `policy_step_clip`，评价函数每批也做同样的 `critic_steps` 轮回归，只是朝着固定的蒙特卡洛目标 $\hat{G}_t$。与 :numref:`sec_deeprl` 一样，`truncation_bootstrap` 把评价函数在时限截断处的折扣价值加到剩余回报上，`d2l.standardize` 在批次内标准化权重，且权重在评价函数的各轮回归之前计算；执行者与评价函数是两个独立的网络，所以这个顺序不改变执行者的更新。

```{.python .input #actor-critic-a2c-by-name-4}
%%tab pytorch, jax
def mc_weight(ac, b):
    """REINFORCE with a learned baseline: the standardized Monte Carlo
    advantage G - V, after which the critic fits G."""
    G = (b.reward_to_go(gamma)
         + b.truncation_bootstrap(gamma, ac.value_np))   # time limits
    w = d2l.standardize(G - ac.value_np(b.obs))
    d2l.fit_value(ac, b.obs, G, num_steps=critic_steps)
    return w
```

我们对每个设置训练三个种子，把批次的平均回报对环境步数作图——这是本章余下部分使用的代价度量。`d2l.plot_curves`（:numref:`sec_utils`）画出种子间的中位数曲线，并以最低种子到最高种子为界画出带状区域。各种子每次更新所花的步数不同，所以 `d2l.on_grid` 先把每次运行插值到共同的步数网格上。

```{.python .input #actor-critic-a2c-by-name-6}
%%tab pytorch, jax
runs = {'REINFORCE + baseline': np.array(
    [list(train(s, cartpole_agent(s), mc_weight)) for s in range(num_seeds)])}
```

现在我们在同样三个种子上用 `td_weight` 训练 `'actor-critic'` 一臂，
用 `d2l.on_grid` 把两臂都插值到共同的步数 `grid` 上，并画出
种子间批次回报的中位数与最小-最大带：

```{.python .input #actor-critic-a2c-by-name-9}
%%tab pytorch, jax
runs['actor-critic'] = np.array(
    [list(train(s, cartpole_agent(s), td_weight)) for s in range(num_seeds)])
grid = np.arange(0, 250_001, 5_000)
d2l.plot_curves({name: d2l.on_grid(r, grid, 1) for name, r in runs.items()},
                xlabel='environment steps', ylabel='mean return of the batch',
                x=grid, reference=500)
```

为了逐种子读图，我们统计每次运行到其最后十个批次的平均回报首次达到 450 所花的步数，以及执行者梯度上限生效的频率。`steps_to` 在一次运行的行中找出第一个这样的步；:numref:`sec_sac` 会再次用到它。

```{.python .input #actor-critic-bootstrapped-and-monte-carlo-weights-on-cartpole-2}
%%tab pytorch, jax
def steps_to(run, level, window):  #@save
    """Env steps at which the mean return of the last `window` rows of
    run = [(env step, return, ...), ...] first reaches `level`; inf if it
    never does."""
    mean = np.convolve(run[:, 1], np.ones(window) / window, 'valid')
    hit = np.flatnonzero(mean >= level)
    return run[hit[0] + window - 1, 0] if len(hit) else np.inf
```

把 `steps_to(run, 450, 10)` 应用于 `runs` 中的每个种子，可以概括
每臂需要多少千个环境步才能把 450 的平均回报维持住十个批次，
以及执行者梯度范数超过 `grad_clip` 的更新
所占的比例：

```{.python .input #actor-critic-bootstrapped-and-monte-carlo-weights-on-cartpole-1}
%%tab pytorch, jax
for name, r in runs.items():
    k = [f'{steps_to(run, 450, 10) / 1000:.0f}' for run in r]
    print(f'{name:>20}: 450 after {", ".join(k)} thousand steps; '
          f'cap active {(r[:, :, 2] > grad_clip).mean():.0%}')
```

在所示的三个种子中，至少有两个是蒙特卡洛权重先到天花板。三个种子只是小样本；在 40 个种子、同样每批二十轮评价函数回归的设置下，REINFORCE 至少在 35 个种子上先达到 450，通常少用大约六分之一到三分之一的环境步，且没有一次 REINFORCE 运行远低于天花板，而 actor-critic 有两次如此。上限在五分之一到五分之二的 actor-critic 更新上生效，在 REINFORCE 的更新上则从不生效——后者的标准化权重把梯度保持得很小。

在 CartPole 上，自举甚至没能让运行更平稳。奖励是每步确定的 $+1$，而时限处的自举已经用评价函数的价值代替了每个被截断片段的长尾，所以蒙特卡洛权重远没有其最坏情形那么嘈杂。剩下的就是评价函数的偏置，而它在评价函数尚年轻时最大——正是 actor-critic 落后的阶段。未训练评价函数的均匀 $\delta_t \approx 1$ 是极端情形。

### 共享批次上的两种权重

如果自举在这里并不能加速学习，那它到底改变了什么？我们在相同的批次上度量两种权重。下面的单元为单个种子重跑 actor-critic 一臂，所用权重会调用 `td_weight`，并在每次更新时同时记录 TD 误差与蒙特卡洛优势 `A_mc`（`mc_weight` 在标准化之前的权重）的标准差。

```{.python .input #actor-critic-why-the-critic-s-moving-target-is-survivable-here-and-fatal-later}
%%tab pytorch, jax
trace = []   # per update: std of the TD error, std of the MC advantage

def traced_td_weight(ac, b):
    """td_weight, recording the spread of both weights on its batch."""
    delta = td_weight(ac, b)
    A_mc = (b.reward_to_go(gamma)   # G of mc_weight, minus V
            + b.truncation_bootstrap(gamma, ac.value_np) - ac.value_np(b.obs))
    trace.append((delta.std(), A_mc.std()))
    return delta

for _ in train(0, cartpole_agent(0), traced_td_weight):
    pass
trace = np.array(trace)
```

从 `trace` 出发，我们把 TD 误差的中位标准差与蒙特卡洛优势
在最初 10 次与最后 50 次更新上的中位标准差相比，
计算两者的中位方差比，并把两种逐批次
方差画在对数尺度上：

```{.python .input #actor-critic-why-the-critic-s-moving-target-is-survivable-here-and-fatal-later-1}
%%tab pytorch, jax
for name, rows in (('first 10', trace[:10]), ('last 50', trace[-50:])):
    print(f'{name:>8} updates: std of the TD error {np.median(rows[:, 0]):.2f}'
          f', of the MC advantage {np.median(rows[:, 1]):.2f}')
print(f'median variance ratio, MC over TD: '
      f'{np.median((trace[:, 1] / trace[:, 0]) ** 2):.0f}x')
d2l.plot_curves({'TD error': trace[:, 0] ** 2, 'MC advantage': trace[:, 1] ** 2},
                xlabel='update', ylabel='variance of the weight', smooth=10,
                yscale='log')
```

在同样的转移上，最初几次更新中蒙特卡洛优势的标准差是 TD 误差的两到三倍，方差大五到十倍；在整个运行中，其方差是 TD 误差的几十倍；图的坐标是对数的。TD 误差只依赖一个奖励和一次转移；蒙特卡洛优势依赖片段中剩下的每一个奖励和每一次转移。一旦几乎每个片段都能到达 500 步截断点，两种方差都急剧下降：TD 误差是因为评价函数那时已足够准确，蒙特卡洛优势是因为自举用评价函数的价值代替了每个被截断片段的尾部。

方差的节省是真实的，但在 CartPole 上限制学习的并不是它。REINFORCE 每次更新平均八个片段并标准化其权重，在基线拟合良好的情况下这就够了；相比之下，评价函数的偏置拖慢每一次更新，直到评价函数赶上为止。

自举持久的优势是结构性的：TD 误差只需一次转移，所以更新可以在片段结束之前到来。在连续型任务中回报永远不会到来；在片段长达数千步的任务中，每次更新八个片段要花掉数万步。在那里，评价函数是唯一的选择（练习 :exref:`ex_actor-critic-fully-online` 构造完全在线的形式）。在这两个极端之间是一个旋钮：不止一步、而是几步之后再自举，就能在承担更少评价函数偏置的同时，保住大部分方差的节省。

## 多步回报与 GAE

### n 步回报

一步目标与蒙特卡洛回报是一个家族的两个端点。纳入 $n$ 个采样奖励，然后再从评价函数自举：

$$\hat{G}^{(n)}_t = r_t + \gamma\, r_{t+1} + \cdots + \gamma^{n-1} r_{t+n-1} + \gamma^n\, \hat{V}(s_{t+n}),$$
:eqlabel:`eq_nstep_return`

并用 $\hat{G}^{(n)}_t-\hat{V}(s_t)$ 作为优势估计。$n=1$ 时这就是 $\delta_t$；$n$ 到达片段末尾时，它就是蒙特卡洛优势。每多一步都把评价函数的误差再折扣一个因子 $\gamma$、并在更靠后的状态处求值，同时多纳入一个采样奖励和一次转移。这就是链式示例中的那笔交易，在那里 $n = 4$ 平衡了二者。

### $\lambda$-回报与伸缩恒等式

与其挑一个深度，我们可以把所有深度平均起来，并取使平均可计算的几何权重：

$$\hat{A}^{\textrm{GAE}}_t = (1 - \lambda) \sum_{n=1}^{\infty} \lambda^{n-1} \big( \hat{G}^{(n)}_t - \hat{V}(s_t) \big), \qquad \lambda \in [0, 1].$$
:eqlabel:`eq_lambda_return`

权重 $(1-\lambda)\lambda^{n-1}$ 之和为一。$\lambda = 0$ 时全部权重都在一步估计上。在一个会终止的片段上，超出末尾的每个深度都等于蒙特卡洛优势，因此当 $\lambda \to 1$ 时混合趋于蒙特卡洛优势。这样写出的估计量似乎要把每个深度分别算出来。其实不必，因为混合会坍缩。

**命题。** 该混合是 TD 误差的折扣和：

$$
\hat{A}^{\textrm{GAE}}_t = \sum_{l=0}^{\infty} (\gamma\lambda)^l\, \delta_{t+l}.
$$
:eqlabel:`eq_gae_deltas`

**证明。** 每个深度都伸缩为 TD 误差：$\sum_{l=0}^{n-1} \gamma^l \delta_{t+l} = \sum_{l=0}^{n-1} \gamma^l r_{t+l} + \gamma^n \hat{V}(s_{t+n}) - \hat{V}(s_t) = \hat{G}^{(n)}_t - \hat{V}(s_t)$，中间的 $\hat{V}$ 项两两相消。把它代入 :eqref:`eq_lambda_return` 并交换两个求和的次序：满足 $l < n$ 的数对 $(n, l)$ 贡献 $(1-\lambda)\lambda^{n-1} \gamma^l \delta_{t+l}$，于是 $\hat{A}^{\textrm{GAE}}_t = \sum_{l \ge 0} \gamma^l \delta_{t+l}\, (1-\lambda) \sum_{n \ge l+1} \lambda^{n-1}$。内层几何级数为 $\lambda^l$。$\blacksquare$

这个恒等式把对所有深度的平均变成对片段的一次反向遍历，复杂度与其长度成线性，实现也正是这样计算的 :cite:`Schulman.Moritz.Levine.ea.2016`。在情景型任务上，各求和止于终止处——那里 $\hat{V} = 0$ 且不再有奖励——所以末尾之后的每个 $\delta$ 都是零，无穷和也就是有限和。

### GAE 的反向扫描

和式 :eqref:`eq_gae_deltas` 就是*广义优势估计*（generalized advantage estimation，GAE）的算法：先算出 TD 误差，再以因子 $\gamma\lambda$ 向后累加，在每个片段边界处重新开始。:numref:`sec_baselines` 的方法 `Batch.backward_scan`——用递推 $\hat{G}_t = r_t + \gamma \hat{G}_{t+1}$ 计算剩余回报——已经实现了这个递推；变的只是它的输入与因子。

```{.python .input #actor-critic-gae-in-one-old-function-1}
%%tab pytorch, jax
@d2l.add_to_class(d2l.Batch)  #@save
def gae(self, value_fn, gamma, lam):
    """GAE(gamma, lam): the reward-to-go scan, run on the TD errors."""
    delta = self.td_target(value_fn, gamma) - value_fn(self.obs)
    return self.backward_scan(delta, gamma * lam)
```

两个端点都是我们能在一批上检验的恒等式。$\lambda = 0$ 时扫描返回 TD 误差本身。$\lambda = 1$ 时，在会终止的片段上，伸缩一路跑到终止，返回剩余回报减去基线，即 :numref:`sec_baselines` 的蒙特卡洛优势。

```{.python .input #actor-critic-gae-in-one-old-function-2}
%%tab pytorch, jax
env = gym.make('CartPole-v1')
env.reset(seed=0)
fresh = cartpole_agent(0)
b = d2l.rollout(env, fresh.act, 8, np.random.default_rng(0))
V = fresh.value_np(b.obs)
delta = b.td_target(fresh.value_np, gamma) - V
assert np.allclose(b.gae(fresh.value_np, gamma, 0.0), delta)
assert np.allclose(b.gae(fresh.value_np, gamma, 1.0),
                   b.reward_to_go(gamma) - V, atol=1e-4)
print('lambda = 0 is the TD error; lambda = 1 is the Monte Carlo advantage')
```

$\lambda = 1$ 的恒等式需要会终止的片段。在按时限截断的片段上，`gae` 通过其最后一个 TD 误差对缺失的未来自举，而 `reward_to_go` 在 `truncation_bootstrap` 把未来加回来之前把它当作空；上面未训练的策略在截断点之前很久就让杆倒下，所以断言成立。同一个反向和还有在线形式 TD($\lambda$)，它为评价函数的每个参数维护一个衰减的*资格迹*（eligibility trace），适合从数据流中学习而不存储片段的智能体 :cite:`Sutton.1988,Elsayed.Vasan.Mahmood.2024`。

## $\lambda$-回报的偏差与方差

### $\lambda$ 扫描

哪个 $\lambda$ 训练得最好？这个旋钮需要新的权重和新的评价函数目标。执行者由 GAE 优势加权，评价函数则朝 $\lambda$-回报拟合——即优势加上它所测自的价值——由 `lambda_return` 计算；$\lambda = 0$ 时它就是 `td_weight` 的一步目标。:numref:`sec_ppo` 用同样的方式拟合它的评价函数。

```{.python .input #actor-critic-the-lambda-sweep-1}
%%tab pytorch, jax
@d2l.add_to_class(d2l.Batch)  #@save
def lambda_return(self, value_fn, gamma, lam):
    """The critic's target for GAE: the advantage plus the value it is
    measured from."""
    return self.gae(value_fn, gamma, lam) + value_fn(self.obs)
```

`gae_weight(lam)` 返回旋钮的一个设置所对应的权重函数，`gae_run` 用它训练一个种子。与 `td_weight` 不同，这里的权重是标准化的：因为接近 $\lambda = 1$ 时它具有蒙特卡洛优势的量级（方差达几十），原始权重会在大 $\lambda$ 处撞上上限而在小 $\lambda$ 处不会。预算很短：50 次更新、每次四个片段，所以这个比较展示的是哪个估计量对一个评价函数仍在学习中的智能体更有帮助。

```{.python .input #actor-critic-measuring-the-dial-1}
%%tab pytorch, jax
lams = [0.0, 0.5, 0.9, 0.95, 1.0]

def gae_weight(lam):
    """The weight of GAE(gamma, lam), standardized so that every lam steps
    alike; the critic first fits the lambda-return."""
    def weight(ac, b):
        for _ in range(critic_steps):
            d2l.fit_value(ac, b.obs, b.lambda_return(ac.value_np, gamma, lam))
        return d2l.standardize(b.gae(ac.value_np, gamma, lam))
    return weight

def gae_run(seed, lam):
    """The returns of one short run: 50 updates of four episodes."""
    return [ret for _, ret, _ in train(seed, cartpole_agent(seed),
                                       gae_weight(lam), num_updates=50,
                                       batch_episodes=4)]

sweep = {lam: d2l.run_seeds(gae_run, 5, lam=lam) for lam in lams}
```

对 `sweep` 中的每个 $\lambda$，我们报告每个种子
最好的 20 次更新移动平均回报（以及种子间的中位数），
并画出 50 次更新中批次回报的中位数：

```{.python .input #actor-critic-measuring-the-dial-2}
%%tab pytorch, jax
for lam, r in sweep.items():
    best = np.array([np.convolve(c, np.ones(20) / 20, 'valid').max()
                     for c in r])
    print(f'lambda = {lam:4}: best 20-update window, '
          f'median {np.median(best):5.1f}, seeds {np.round(np.sort(best))}')
d2l.plot_curves({f'lambda = {lam:g}': np.median(r, axis=0)
                 for lam, r in sweep.items()},
                xlabel='update', ylabel='median return of the batch',
                smooth=10, reference=500)
```

在种子间的中位数上，$\lambda = 0$ 与 $\lambda = 0.5$ 最好的 20 次更新移动平均约为 150 到 250，远低于天花板；而 $\lambda \geq 0.9$ 约达到两倍之高。各个种子在这条分界线两侧相互重叠，所以我们比较中位数。在短预算下，评价函数在大部分训练时间里都是错的，最不依赖它的估计量学得最快。这就是把上面的 CartPole 比较从另一头看：在 CartPole 上，年轻评价函数的偏置比它消除的方差代价更大。

### 冻结策略探针

训练曲线把估计量的质量与优化和变化的数据混在一起。为了单独考察估计量，我们冻结一个训练了部分的智能体，在其固定参数下抽取许多批次，并把每个 $\lambda$ 的策略梯度估计与一个参照比较。参照是 $\lambda = 1$ 的估计在所有抽取上的均值。当片段在时限之前终止时，这近似于无环境的无偏蒙特卡洛梯度（练习 :exref:`ex_actor-critic-lambda-return-recursion` 处理被截断的片段）。`grad_vec` 把一个批次的加权对数概率的梯度以扁平向量返回。

```{.python .input #actor-critic-measuring-the-dial-3}
%%tab pytorch
def grad_vec(ac, b, w):
    """The actor's gradient on batch b with weights w, as one flat vector."""
    g = torch.autograd.grad(actor_loss(ac, b.obs, b.act, w),
                            list(ac.policy.parameters()))
    return np.concatenate([x.numpy().ravel() for x in g])
```

```{.python .input #actor-critic-measuring-the-dial-3}
%%tab jax
def grad_vec(ac, b, w):
    """The actor's gradient on batch b with weights w, as one flat vector."""
    g = actor_grads(ac, *d2l.padded(b.obs, b.act, np.float32(w)))
    return np.concatenate([np.asarray(x).ravel()
                           for x in jax.tree.leaves(g)])
```

接下来，`freeze` 用 `td_weight` 训练一个新智能体 `warmup=40`
次 actor-critic 更新（约为完整运行的四分之一），以便在其评价函数仍不
准确时检查它的策略梯度估计：

```{.python .input #actor-critic-a-frozen-policy-probe-2}
%%tab pytorch, jax
def freeze(seed, warmup=40):
    """An agent after `warmup` actor-critic updates: its critic still
    wrong."""
    ac = cartpole_agent(seed)
    for _ in train(seed, ac, td_weight, num_updates=warmup):
        pass
    return ac
```

`probe` 在一个冻结智能体处抽取 200 个四片段批次，并为每个 $\lambda$ 返回均值估计的偏差与单次估计的方差——偏差相对于参照的长度、方差相对于其长度的平方。二者之和（偏差的平方加方差）就是一次抽取的期望平方误差。

```{.python .input #actor-critic-measuring-the-dial-4}
%%tab pytorch, jax
def probe(ac, seed, num_draws=200):
    """Relative bias and variance of the batch gradient for every lambda,
    against the mean of the lambda = 1 estimates."""
    rng, env = np.random.default_rng(seed), gym.make('CartPole-v1')
    env.reset(seed=seed)
    draws = {lam: [] for lam in lams}
    for _ in range(num_draws):
        b = d2l.rollout(env, ac.act, 4, rng)
        for lam in lams:
            draws[lam].append(grad_vec(ac, b, b.gae(ac.value_np, gamma, lam)))
    u = {lam: np.stack(d) for lam, d in draws.items()}
    u_ref = u[1.0].mean(axis=0)   # the many-rollout reference
    bias = [np.linalg.norm(u[l].mean(0) - u_ref) for l in lams]
    var = [((u[l] - u[l].mean(0)) ** 2).sum(1).mean() for l in lams]
    return (np.array(bias) / np.linalg.norm(u_ref),
            np.array(var) / (u_ref ** 2).sum())
```

一个冻结智能体只是众多可能智能体中的一次抽取，而最好的 $\lambda$ 取决于它特定的评价函数错得多厉害。因此我们冻结八个智能体，并为每个 $\lambda$ 报告偏差、方差以及误差除以同一智能体在 $\lambda = 1$ 处误差之后的中位数：

```{.python .input #actor-critic-a-frozen-policy-probe-1}
%%tab pytorch, jax
stats = np.array([probe(freeze(s), s) for s in range(8)])  # agent, stat, lam
err = stats[:, 0] ** 2 + stats[:, 1]
ratio = err / err[:, -1:]
for i, lam in enumerate(lams):
    print(f'lambda = {lam:4}: bias {np.median(stats[:, 0, i]):4.2f}, '
          f'variance {np.median(stats[:, 1, i]):4.2f}, '
          f'error / error at 1: {np.median(ratio[:, i]):4.2f}')
hits = np.isin(np.array(lams)[err.argmin(axis=1)], [0.9, 0.95]).sum()
print(f'{hits} of {len(stats)} agents have their smallest error at lambda = 0.9 '
      f'or 0.95')
```

跨八个冻结智能体，中位误差在 $\lambda = 0.9$ 或 $0.95$ 处最小，约为 $\lambda = 1$ 处误差的一半到五分之三。它也低于 $\lambda = 0$ 处的误差，但裕量因运行而异、相差很大。从 $\lambda = 0$ 到 $\lambda = 1$，偏差降到零，方差上升十倍以上，其中大部分升幅在最后一步——那里远处 TD 误差的权重 $(\gamma\lambda)^l$ 不再衰减。各个智能体有所不同：大多数的最小误差在 $0.9$ 或 $0.95$，其余的则是更小的 $\lambda$ 胜出，正如上文的命题对已经准确的评价函数所预言的。$\lambda = 1$ 那一行按构造偏差为零，因为其自身的均值就是参照。PPO 实现中的常见默认值是 $\lambda = 0.95$ :cite:`Schulman.Wolski.Dhariwal.ea.2017`。

### 内部最优的来源

为什么最好的 $\lambda$ 应当严格落在两个端点之间？用完美的评价函数作对比便知答案。

**命题。** 设评价函数精确，$\hat{V} = V^\pi$，且片段没有时限。那么每个 $\lambda$ 都给出 $A^\pi(s_t, a_t)$ 的无偏估计，且

$$
\mathbb{E}\big[ (\hat{A}^{\textrm{GAE}}_t)^2 \mid s_t, a_t \big] = \sum_{l \geq 0} (\gamma\lambda)^{2l}\, \mathbb{E}\big[ \delta_{t+l}^2 \mid s_t, a_t \big],
$$

所以估计的误差在 $\lambda = 0$ 处最小。

**证明。** 在精确评价函数下，TD 误差在给定任一状态时均值为零：$\mathbb{E}[\delta_{t+l} \mid s_{t+l}] = \sum_a \pi(a \mid s_{t+l})\, Q^\pi(s_{t+l}, a) - V^\pi(s_{t+l}) = 0$，这是把上一节的恒等式对动作取平均的结果。由马尔可夫性，这在给定直至 $s_{t+l}$ 的整条历史的条件下也成立，而当 $l \geq 1$ 时该历史包含 $s_t$、$a_t$ 以及此前所有的 TD 误差。因此 :eqref:`eq_gae_deltas` 中每个 $l \geq 1$ 的项在给定 $(s_t, a_t)$ 时均值为零，估计的均值为 $\mathbb{E}[\delta_t \mid s_t, a_t] = A^\pi(s_t, a_t)$。对 $k < l$，交叉项 $\mathbb{E}[\delta_{t+k}\, \delta_{t+l} \mid s_t, a_t]$ 因同样的原因消失，只剩下平方项之和。每个平方项非负，其权重 $(\gamma\lambda)^{2l}$ 随 $\lambda$ 增大，而均值不变，所以均方误差随 $\lambda$ 增大。$\blacksquare$

在精确评价函数下，采样的尾部只添噪声，一步 TD 误差最好。因此内部最优度量的是评价函数的误差：它之所以存在是因为评价函数错了；随着评价函数改进，它应当向 $\lambda = 0$ 移动，练习 :exref:`ex_actor-critic-bias-of-gae` 在冻结策略下检验这一点。默认的 $\lambda = 0.95$ 在这个意义上是对训练中评价函数通常有多准确的一个陈述。

### 评价函数还是群组基线

学到的评价函数是估计优势的一种方式。:numref:`sec_baselines` 还见过另一种：群组基线，它把来自同一初始状态的几个样本相互比较。用哪一个，由本节的交易决定。在奖励每步都到、片段长、且求值状态廉价的地方，评价函数是更好的估计量：它的误差随学习而缩小，并且让更新可以在片段结束之前到来。在每个片段以单一奖励结束、且采样昂贵的地方——比如语言模型回答一个提示、再由检查器给答案打分——群组基线是更好的估计量。评价函数将不得不从每个回答的每个前缀预测最终得分，这本身就是一道困难的回归题；而同一提示的其他回答则给出了一个不需要第二个网络的基线。:numref:`sec_baselines` 推导过其权重的 GRPO 做的就是这个选择。

已部署的 actor-critic 实现同样不收集完整的片段。它们并行推进许多环境固定的步数，无论片段是否结束都在那里截断每个区段，然后更新。截断的处理与时限相同：未完成区段的最后一个 TD 误差从评价函数在截断处的价值自举——`td_target` 在被截断的片段上做的正是这个——而 `gae` 的反向扫描在每个截断处重新开始。定长区段使更新之间的间隔与片段长度无关，这是自举的结构性性质，而整片段批次把它闲置了。

我们现在可以从单次转移更新一个策略，并选择保留多少采样尾部：一步用 TD 误差，所有深度的几何混合用 $\lambda$-回报，一次反向扫描算出这个混合则用 GAE。在 CartPole 上，最好的选择保留大部分尾部，$\lambda$ 接近 $0.95$，因为评价函数在大部分训练时间里都还年轻。:numref:`sec_deeprl` 的两个限制依然存在：每个批次只用于一次执行者更新然后被丢弃，而且没有任何东西约束那一步把策略移动多远。:numref:`sec_ppo` 会处理这两点。

## 小结

actor-critic 方法用学到的评价函数的 TD 误差、而不是采样回报来为策略梯度加权。评价函数精确时，TD 误差是优势的无偏单转移样本；评价函数是学到的时，它用评价函数的偏置换取采样尾部的方差，而评价函数自身的更新是采样策略评估的半梯度步。在评价函数预算相同的 CartPole 上，蒙特卡洛权重用更少的环境步到达天花板，因为年轻评价函数的偏置比它消除的方差危害更大；自举持久的优势在于更新不需要跑完的片段。$n$ 步回报与 $\lambda$-回报在两种权重之间插值，GAE 则把 $\lambda$-回报算成 TD 误差的反向扫描。在冻结策略下误差在 $\lambda = 0.9$ 到 $0.95$ 附近最小；评价函数精确时会在 $\lambda = 0$ 处最小，所以内部最优度量的是评价函数的误差。

## Exercises

1. **自举权重的偏差。** :numref:`sec_baselines` 的条件零均值恒等式允许把
   当前状态的任意函数 $b(s_t)$ 从得分的权重中减去，
   而不使梯度产生偏差。记
   $\boldsymbol{\psi}_t = \nabla_\theta \log \pi_\theta(a_t \mid s_t)$
   $e(s) = \hat{V}(s) - V^{\pi}(s)$ 为评价函数的误差，
   在终止状态处 $e = 0$，
   那里两个价值都为零。
    1. 证明 :eqref:`eq_td_error_v` 的 TD 误差可分解为
       $\delta_t = \delta^{\pi}_t + \gamma\, e(s_{t+1}) - e(s_t)$，
       其中 $\delta^{\pi}_t$ 是精确评价函数 $V^{\pi}$ 的 TD 误差。
       该恒等式消去了两个误差项之一。对另一项，
       恒等式证明的哪一步失效了？
    1. 证明第 $t$ 步项的偏差：
       $\mathbb{E}[\delta_t\, \boldsymbol{\psi}_t]$ 相对于
       $\mathbb{E}[A^{\pi}(s_t, a_t)\, \boldsymbol{\psi}_t]$ 为
       $\gamma\, \mathbb{E}\big[\bar{e}(s_t, a_t)\, \boldsymbol{\psi}_t\big]$，
       其中 $\bar{e}(s, a) = \mathbb{E}[e(s_{t+1}) \mid s_t = s, a_t = a]$。
       在 $e$ 的什么条件下偏差消失？
       $\hat{V} = V^{\pi}$ 对它是必要的吗？
    1. 设评价函数把每个非终止状态高估同样的
       常数 $c > 0$。在一个动作结束片段、
       另一个不结束的状态处，偏差偏向哪个动作，$c < 0$ 时
       有何变化？每步支付 $1$ 的 CartPole 上，刚初始化的评价函数
       预测接近零的价值，而 $V^{\pi}$ 为正。
       该模型预言这一偏差在训练早期
       把策略往哪个方向推？
   :exlabel:`ex_actor-critic-why-baseline-argument-does`
1. [code] **最优自举深度。** 取本节的链式示例：
   $\sigma = 0.15$，$\gamma = 0.97$，评价函数误差
   $e(s) = 0.5\,(1 - s/9)^2$。
    1. 推导深度 $n$ 目标自状态 $0$ 出发的偏差 $\gamma^n e(n)$ 与方差
       $\sigma^2 (1 - \gamma^{2n}) / (1 - \gamma^2)$。然后对每个
       深度模拟 $20{,}000$ 次 rollout，
       把实测均方误差与公式比较，
       并确认最优值为 $n = 4$。
    1. 把评价函数误差换成在每个非终止状态都为常数 $e(s) = 0.5$。证明
       对 $n \leq 9$，均方误差
       为

       $$\frac{\sigma^2}{1 - \gamma^2} + \gamma^{2n} \Big( 0.25 - \frac{\sigma^2}{1 - \gamma^2} \Big),$$

       从而它对每个 $\sigma$ 都随自举深度单调变化。把蒙特卡洛目标
       $n = 10$ 纳入后它仍单调吗？对这样的评价函数，
       哪些深度可能是最优的？在 $\sigma = 0.15$ 时
       哪个深度最优？
    1. 回到递减的误差，对 $\sigma = 0.04$ 与 $\sigma = 0.3$ 求最优深度，
       并解释最优值移动的
       方向。
   :exlabel:`ex_actor-critic-optimal-bootstrap-depth`
1. [code] **评价函数回归轮数与更新的顺序。** `td_weight` 让评价函数每批做
   `critic_steps` 轮回归，并在每轮之前重算
   `td_target`。
    1. 在 $\{1, 5, 20\}$ 中取 `critic_steps`、每个取两个种子，
       重跑 actor-critic 一臂并画出曲线。轮数如何改变学习速度
       以及在 $500$ 天花板附近的行为？
    1. 改为每批只计算一次目标，并用
       `d2l.fit_value(ac, b.obs, target, num_steps=critic_steps)` 拟合。
       用同样的两个种子在 $20$ 轮下训练。忽略状态之间的泛化，
       目标固定时，一个奖励对 $\hat{V}$ 的影响
       在一次批次内能沿片段回溯多少步？
       若目标在每轮之前重算，它至多能回溯多少步？
       用这两个答案解释 $20$ 轮时固定目标曲线与
       重算目标曲线之间的差别。
    1. 把计算 `delta` 的那行移到评价函数各轮回归之前，使执行者
       由收集批次时的评价函数的 TD 误差加权。
       在每种顺序下各训练十个种子，统计最后十个批次
       平均低于 300 的运行次数。
       为什么二十轮时顺序比一轮时更重要？
   :exlabel:`ex_actor-critic-critic-passes`
1. **$\lambda$-回报递推。** 记
   $G^{\lambda}_t = \hat{A}^{\textrm{GAE}}_t + \hat{V}(s_t)$ 为 `gae_weight`
   拟合评价函数所用的目标。
    1. 由 :eqref:`eq_gae_deltas` 证明
       $\hat{A}^{\textrm{GAE}}_t = \delta_t + \gamma \lambda\, \hat{A}^{\textrm{GAE}}_{t+1}$
       在片段内成立，并得出：在非终止、也不是其片段
       最后一步的步上

       $$G^{\lambda}_t = r_t + \gamma \big( (1 - \lambda)\, \hat{V}(s_{t+1}) + \lambda\, G^{\lambda}_{t+1} \big).$$

       在会终止的片段的最后一步，以及被时限
       截断的片段的最后一步，这个递推
       变成什么？
    1. 设一个片段在 $T$ 步后被截断，$s_T$ 是它的
       最后一个 `next_obs`。证明在该片段的第 $t$ 步，
       `b.gae(value_fn, gamma, 1.0)` 恰好比
       `b.reward_to_go(gamma) - value_fn(b.obs)` 大
       $\gamma^{T-t}\, \hat{V}(s_T)$。对一般的 $\lambda$，计算
       $G^{\lambda}_t$ 对 $\hat{V}(s_T)$ 的导数。当 $\lambda < 1$ 时，
       评价函数在截断点处的价值影响被截断片段的
       哪些步？
    1. :eqref:`eq_gae_deltas` 中 $\delta_{t+l}$ 的权重是
       $(\gamma \lambda)^l$。推导半衰期 $\tau$——该权重降到其在
       $l = 0$ 处取值的一半所需的步数——并在 $\gamma = 0.99$、
       $\lambda \in \{0.5, 0.9, 0.95, 1\}$ 时求其值。
       冻结策略探针打印的方差在 $\lambda = 0.95$ 与
       $\lambda = 1$ 之间增长最多。
       把这一点与各半衰期联系起来。

   *改编自 Richard S. Sutton and Andrew G. Barto,
   [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf)，
   Exercises 12.1 and 12.2。*
   :exlabel:`ex_actor-critic-lambda-return-recursion`
1. [extended] **完全在线。** ● 更新 :eqref:`eq_actor_critic` 可以
   在每次转移后应用，完全不用批次：评价函数朝单一目标
   $r_t + \gamma\, \hat{V}(s_{t+1})$（在终止处掩码）走一步，
   执行者以 $\delta_t$ 本身为权重走一步，如同
   `td_weight`。
    1. 用 `d2l.fit_value` 与 `policy_step_clip` 应用于长度为一的数组
       来实现这一变体。统计 `train` 的一次 actor-critic 运行的环境步数，
       并让在线变体使用相同的步数。
       在 `ActorCritic.mlp` 的默认学习率下，
       以及在学习率缩小十倍、作为 `lr` 传入 `cartpole_agent` 的情况下，
       各训练三个种子，并把曲线
       与批式循环的曲线比较。
    1. 相继的更新现在来自同一片段
       相继的状态。会出什么问题？重放缓冲区存储过去的转移，
       并从其中均匀抽取小批量来训练。
       它能解决哪些失败？为什么执行者的得分函数更新
       不能直接在重放的转移上训练？
    1. 并行环境无须重放缓冲区就能使数据去相关
       :cite:`Mnih.Badia.Mirza.ea.2016`。让八个 CartPole 环境齐步推进，
       并在每片八个转移——每个环境一个——上更新。
       这能修复哪些失败，
       又留下哪些？
   :exlabel:`ex_actor-critic-fully-online`
1. [code] **梯度范数与上限。** ● `policy_step_clip` 报告的
   是 $\hat{\mathbf{g}} = \frac{1}{N} \sum_t \hat{A}_t\, \boldsymbol{\psi}_t$
   的范数，其中 $\hat{A}_t$ 是执行者的权重——即 `mc_weight` 的
   标准化蒙特卡洛优势或 `td_weight` 的原始 TD 误差——且
   $\boldsymbol{\psi}_t = \nabla_\theta \log \pi_\theta(a_t \mid s_t)$。
   `runs` 的最后一列
   记录了每次更新的这个量。
    1. 比较 `runs` 中两臂的中位范数。把 $N$ 个项视为
       独立同分布并证明

       $$\mathbb{E}\big[\|\hat{\mathbf{g}}\|^2\big] = \big\|\mathbb{E}[\hat{A}_t\, \boldsymbol{\psi}_t]\big\|^2 + \frac{1}{N} \Big( \mathbb{E}\big[\|\hat{A}_t\, \boldsymbol{\psi}_t\|^2\big] - \big\|\mathbb{E}[\hat{A}_t\, \boldsymbol{\psi}_t]\big\|^2 \Big).$$

       把权重拆成其信号 $\mathbb{E}[\hat{A}_t \mid s_t, a_t] - \mathbb{E}[\hat{A}_t \mid s_t]$
       与其余部分，并证明只有信号对
       $\mathbb{E}[\hat{A}_t\, \boldsymbol{\psi}_t]$ 有贡献。单位方差权重的一个大的
       余项对范数有什么影响？
    1. 在智能体 `freeze(0)` 处，用 `d2l.rollout`
       抽取 50 个八片段批次。对每个批次，
       分别对 TD 误差与蒙特卡洛优势
       `b.reward_to_go(gamma) - ac.value_np(b.obs)` 计算
       `grad_vec(ac, b, d2l.standardize(w))` 的范数，
       并在把每个权重向量在批内随机置换后再次计算。
       把两个权重都标准化，消除了 `td_weight` 的原始 TD 误差
       所带有的量级差别。置换消除了什么？
       每个估计量的范数与其置换后的版本相比如何？
    1. 修改 actor-critic 一臂，使它在每个批次记录 `delta` 的标准差
       （在 `td_weight` 中）以及该步给执行者参数带来的改动的范数
       （在 `train` 中）。在三种规则下各训练十个种子：
       照原样、用 `clip=float('inf')`，
       以及用 `d2l.standardize(delta)` 作为权重。
       在每种规则下比较最初十次与最后五十次更新中的参数改动，
       并统计达到 475 之后跌破 300 的滑动平均的运行次数。
       用记录下的标准差与 Adam 的逐坐标缩放解释：
       把一个正在缩向评价函数噪声的权重标准化，
       为什么会在训练后期造成伤害？
       上限在 Adam 下改变了什么？
   :exlabel:`ex_actor-critic-gradient-norms`
1. [code] **GAE 的偏差。** ● 练习
   :exref:`ex_actor-critic-why-baseline-argument-does` 用评价函数的误差
   $e = \hat{V} - V^{\pi}$ 求出了权重 $\delta_t$ 的偏差。本题
   把该结果推广到每个 $\lambda$；
   取会终止的片段，且在终止处及其后
   $e = 0$。
    1. 证明

       $$\hat{A}^{\textrm{GAE}}_t = \sum_{l \geq 0} (\gamma \lambda)^l\, \delta^{\pi}_{t+l} - e(s_t) + (1 - \lambda) \sum_{k \geq 1} \gamma^k \lambda^{k-1}\, e(s_{t+k}),$$

       其中 $\delta^{\pi}$ 是 $V^{\pi}$ 的 TD 误差。结合关于内部最优的
       命题得出：梯度估计第 $t$ 步项的偏差
       为
       $\mathbf{b}(\lambda) = (1 - \lambda) \sum_{k \geq 1} \gamma^k \lambda^{k-1}\, \mathbf{c}_k$，
       其中 $\mathbf{c}_k = \mathbb{E}[e(s_{t+k})\, \boldsymbol{\psi}_t]$。
    1. 设对固定向量 $\mathbf{c}_1$ 与某个 $0 \leq q \leq 1$ 有
       $\mathbf{c}_k = q^{k-1} \mathbf{c}_1$：动作对评价函数在
       靠后状态处误差的影响几何衰减。证明
       $\|\mathbf{b}(\lambda)\| / \|\mathbf{b}(0)\| = (1 - \lambda) / (1 - \gamma \lambda q)$，
       并在 $\gamma = 0.99$、$q = 1$ 与 $q = 0.9$ 时对 `lams` 中的
       各值求这个比值。对冻结策略探针的八个智能体，
       把每个 $\lambda$ 处的偏差除以 $\lambda = 0$ 处的偏差，
       并把结果与预测的比值比较。哪个 $q$ 符合？
       若某个比值超过 $1$，这对向量 $\mathbf{c}_k$
       说明了什么？
    1. 保持 `freeze(0)` 的策略固定，
       只继续拟合其评价函数：不做执行者的更新、
       再跑 50 批评价函数的回归，然后重复探针。
       当评价函数在固定策略下拟合更久时，
       相对偏差与单次抽取误差最小的 $\lambda$ 如何移动？
       实测的最优值是否向命题为精确评价函数
       预言的 $\lambda = 0$ 移动？
   :exlabel:`ex_actor-critic-bias-of-gae`

[Discussions](https://d2l.discourse.group/t/36801)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §15.1]{.kicker}

actor-critic 方法与广义优势估计<br>**作为优势的 TD 误差 · 半梯度评价函数 · 偏差–方差权衡 · n 步回报 · GAE 反向扫描**
:::
:::

::: {.slide title="为什么不等片段结束再更新？"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **蒙特卡洛瓶颈：** 用 $\hat{G}_t - \hat{V}(s_t)$ 加权要等到终止，并在其余所有步上累积很高的尾部方差。
- **actor-critic 的综合：** 既然 $\hat{V}(s_{t+1})$ 已经预测了 $\hat{G}_{t+1}$，就用评价函数的预测代替采样的尾部——用片段剩余部分的方差换取年轻评价函数的偏置。
:::

::: {.col .fig .big}
@fig:ch15-drl-mc-tail-vs-critic
:::
:::
:::

::: {.slide title="用评价函数自举剩余回报"}
[TD 优势]{.kicker}

把剩余回报递推 $\hat{G}_t = r_t + \gamma \hat{G}_{t+1}$ 展开一步，并把 $\hat{V}(s_{t+1})$ 代入 $\hat{G}_{t+1}$，就把去掉基线的权重 $\hat{G}_t - \hat{V}(s_t)$ 变成了**时序差分（TD）误差**：

$$\delta_t = r_t + \gamma\, \hat{V}(s_{t+1}) - \hat{V}(s_t)$$

@actor-critic-the-td-error

::: {.d2l-note .rule}
**终止 vs. 截断：** 只有当 `terminated` 为真时自举才置零（$\hat{V}(s_{\textrm{term}}) = 0$）；在 500 步时限的 `truncated` 截断处，杆并未倒下，未来价值非零。
:::
:::

::: {.slide title="在 CartPole 上手工推演一次转移"}
[具体直观]{.kicker}

::: {.cols .vc}
::: {.col}
- **校准好的评价函数（$\hat{V}(s) = 100$）：** 存活给出 $\delta_t = 1 + 0.99(100) - 100 = 0$；杆倒下（`terminated`）给出 $\delta_t = 1 + 0 - 100 = -99$。
- **刚初始化的评价函数（$\hat{V}(s) \approx 0$）：** 存活与倒下产生完全相同的正 TD 误差 $\delta_t \approx +1$，在评价函数赶上之前对执行者毫无教益。
:::

::: {.col .fig .big}
@fig:ch15-drl-cartpole-td-trace
:::
:::
:::

::: {.slide title="精确评价函数给出无偏的优势样本"}
[理论基础]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbb{E}\big[\delta_t \mid s_t, a_t\big] = Q^\pi(s_t, a_t) - V^\pi(s_t) = A^\pi(s_t, a_t)$$

- **当前状态的误差消失：** 误差 $e(s_t) = \hat{V}(s_t) - V^\pi(s_t)$ 只依赖 $s_t$，在策略梯度中平均为零。
- **下一状态的耦合：** 误差 $\gamma e(s_{t+1})$ 经由 $s_{t+1} \sim P(\cdot \mid s_t, a_t)$ 依赖动作 $a_t$，使执行者更新产生偏差。
:::

::: {.col .fig}
@fig:ch15-drl-critic-error-decomp
:::
:::
:::

::: {.slide title="评价函数中的半梯度策略评估"}
[评价函数的机制]{.kicker}

::: {.cols .vc}
::: {.col}
$$\Delta w = \alpha\, \delta_t\, \nabla_w \hat{V}_w(s_t)$$

- **采样的贝尔曼回溯：** 把 $\hat{V}_w(s_t)$ 向一步目标 $y_t = r_t + \gamma \hat{V}_w(s_{t+1})$ 回归。
- **为什么是半梯度？** `td_target` 阻断经由 $y_t$ 的梯度，因此导数只取自预测 $\hat{V}_w(s_t)$。
:::

::: {.col .fig}
@fig:ch15-drl-semi-gradient-stop
:::
:::
:::

::: {.slide title="十状态链上的偏差–方差权衡"}
[闭式分析]{.kicker}

::: {.cols .vc}
::: {.col}
- 考虑一条 10 状态的确定性链（$s \to s+1$，奖励噪声 $\sigma = 0.15$，$\gamma = 0.97$），年轻评价函数的误差为递减的 $e(s) = 0.5(1 - s/9)^2$。
- 一个 $n$ 步目标采样 $n$ 个奖励、并在状态 $n$ 处自举：
  $$\textrm{Bias}(n) = \gamma^n e(n), \quad \textrm{Var}(n) = \sigma^2 \frac{1 - \gamma^{2n}}{1 - \gamma^2}$$
- **内部最优（$n = 4$）：** $\textrm{MSE} = \textrm{Bias}^2 + \textrm{Var}$ 从 $n=1$ 处的 $0.17$ 降到 $n=4$ 处的 $0.10$，再回升到 $n=10$（蒙特卡洛）处的 $0.17$。
:::

::: {.col .fig}
![](../img/mdl-rl-td-mc-spectrum.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="由一个标量驱动的两次参数更新"}
[actor-critic 循环]{.kicker}

::: {.cols .vc}
::: {.col}
- 每次转移 $(s_t, a_t, r_t, s_{t+1})$ 都产生一个标量 TD 误差 $\delta_t = r_t + \gamma \hat{V}_w(s_{t+1}) - \hat{V}_w(s_t)$，它同时驱动两个网络：
  $$w \leftarrow w + \alpha\, \delta_t\, \nabla_w \hat{V}_w(s_t)$$
  $$\theta \leftarrow \theta + \eta\, \delta_t\, \nabla_\theta \log \pi_\theta(a_t \mid s_t)$$
- **双时间尺度要求（Konda & Tsitsiklis, 2000）：** 若执行者比评价函数快，它就在陈旧的价值估计上爬坡；评价函数必须更新得更快（每批 `critic_steps = 20` 轮）才能跟上 $V^{\pi_\theta}$。
:::

::: {.col .fig}
![](../img/mdl-rl-actor-critic-loop.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="在 Adam 下限制执行者梯度" only="pytorch"}
[优化机制]{.kicker}

我们在原始（未标准化）的 TD 误差上更新执行者，并把梯度范数限制在 `grad_clip = 0.5`：

@actor-critic-a2c-by-name-1

::: {.d2l-note}
**为什么在 Adam 下用原始 $\delta_t$？** 随评价函数收敛，$\textrm{std}(\delta_t)$ 从 $\sim 3.0$ 缩到 $\le 0.1$（多半是评价函数噪声）。由于 Adam 除以平方梯度的长滑动平均（$\beta_2 = 0.999$），缩小的原始 TD 误差在接近天花板时自然把有效步长退火约 $\sim 8\times$，而按批次标准化的 TD 误差会放大后期的评价函数噪声。
:::
:::

::: {.slide title="在 Adam 下限制执行者梯度" only="jax"}
[优化机制]{.kicker}

我们在原始（未标准化）的 TD 误差上更新执行者，并把梯度范数限制在 `grad_clip = 0.5`：

@-actor-critic-a2c-by-name-1[1-16]
:::

::: {.slide title="在 Adam 下限制执行者梯度（续）" only="jax"}
[优化机制]{.kicker}

`policy_step_clip` 填充批次并运行编译好的带上限的一步：

@actor-critic-a2c-by-name-1[17-]

::: {.d2l-note}
**为什么在 Adam 下用原始 $\delta_t$？** 随评价函数收敛，$\textrm{std}(\delta_t)$ 从 $\sim 3.0$ 缩到 $\le 0.1$（多半是评价函数噪声）。由于 Adam 除以平方梯度的长滑动平均（$\beta_2 = 0.999$），缩小的原始 TD 误差在接近天花板时自然把有效步长退火约 $\sim 8\times$，而按批次标准化的 TD 误差会放大后期的评价函数噪声。
:::
:::

::: {.slide title="批式拟合 TD 的 actor-critic 循环"}
[实现]{.kicker}

每次更新收集一次 8 片段的 rollout，把评价函数朝新重算的一步目标重新拟合 `critic_steps = 20` 轮（*拟合 TD*），然后做一次带上限的执行者更新：

@actor-critic-a2c-by-name-5
:::

::: {.slide title="批式 actor-critic 的三个系统选择"}
[设计决策]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 在给执行者打分*之前*重拟合评价函数：** `b` 上的 20 轮拟合 TD 在求值 $\delta_t$ 之前运行，因此执行者的权重带有更少的评价函数误差。
- **2. 每轮重算目标：** 在 20 步循环内调用 `b.td_target` 使奖励每批最多向后传播 20 步。
- **3. 原始 $\delta_t$ + 梯度上限 $0.5$：** 避免放大后期的评价函数噪声，同时在 Adam 下限制早期的大 TD 步。
:::

::: {.col .fig .big}
@fig:ch15-drl-fitted-td-loop
:::
:::
:::

::: {.slide title="CartPole 上的自举权重 vs. 蒙特卡洛权重"}
[实验比较]{.kicker}

::: {.cols .vc}
::: {.col}
- 为只考察权重本身的影响，`mc_weight` 给 REINFORCE 完全相同的 `critic_steps = 20` 轮回归和梯度范数上限 `0.5`。
- 在 40 个种子上，**REINFORCE + baseline** 至少在 35 个种子上先达到回报 450，比一步 actor-critic 少用 $15\%$–$35\%$ 的环境步。
- 梯度上限在 $20\%$–$40\%$ 的 actor-critic 更新上触发（因未标准化的早期 $\delta_t$），在 REINFORCE 的更新上为 $0\%$。
:::

::: {.col .fig}
@!actor-critic-a2c-by-name-9

@!actor-critic-bootstrapped-and-monte-carlo-weights-on-cartpole-1
:::
:::
:::

::: {.slide title="为什么年轻评价函数的偏置拖慢 CartPole 的早期学习"}
[诊断分析]{.kicker}

::: {.cols .vc}
::: {.col}
- 在完全相同的轨迹上度量两种权重，证实 TD 误差的方差比蒙特卡洛优势的方差**小 $25\times$ 到 $60\times$**。
- **为什么更低的方差在 CartPole 上不能获胜？** CartPole 的奖励是每步确定的 $+1$，而 500 步截断处的自举已经去除了无穷尾部的方差。
- 每批 8 个片段时，蒙特卡洛方差本已可控，而年轻评价函数的**偏置**却把早期的执行者更新带偏。
:::

::: {.col .fig}
@!actor-critic-why-the-critic-s-moving-target-is-survivable-here-and-fatal-later-1
:::
:::
:::

::: {.slide title="用 n 步回报插值视野"}
[多步回报]{.kicker}

::: {.cols .vc}
::: {.col}
$$\hat{G}^{(n)}_t = \sum_{l=0}^{n-1} \gamma^l r_{t+l} + \gamma^n\, \hat{V}(s_{t+n})$$
$$\hat{A}^{\textrm{GAE}}_t = (1 - \lambda) \sum_{n=1}^{\infty} \lambda^{n-1} \big( \hat{G}^{(n)}_t - \hat{V}(s_t) \big)$$

- **端点 $\lambda = 0$：** 全部权重放在 $n = 1$ 上，还原一步 TD 误差 $\delta_t$。
- **端点 $\lambda \to 1$：** 全部权重放在完整片段回报上，还原 $\hat{G}_t - \hat{V}(s_t)$。
:::

::: {.col .fig}
@fig:ch15-drl-gae-mixture
:::
:::
:::

::: {.slide title="把 $\lambda$-回报伸缩成 TD 误差"}
[数学推导]{.kicker}

::: {.cols .vc}
::: {.col}
$$\hat{A}^{\textrm{GAE}}_t = \sum_{l=0}^{\infty} (\gamma\lambda)^l\, \delta_{t+l}$$

- **伸缩相消：** 每个 $n$ 步优势 $\hat{G}^{(n)}_t - \hat{V}(s_t)$ 都坍缩为 $\sum_{l=0}^{n-1} \gamma^l \delta_{t+l}$，中间的 $\pm \gamma^l \hat{V}(s_{t+l})$ 项两两相消。
- **几何级数：** 项 $\gamma^l \delta_{t+l}$ 出现在每个深度 $n \ge l + 1$ 中，总权重为 $(1 - \lambda) \sum_{n > l} \lambda^{n-1} = \lambda^l$。
:::

::: {.col .fig}
@fig:ch15-drl-gae-telescoping
:::
:::
:::

::: {.slide title="两行写出广义优势估计"}
[GAE 实现]{.kicker}

因为 $\hat{A}^{\textrm{GAE}}_t = \delta_t + \gamma\lambda\, \hat{A}^{\textrm{GAE}}_{t+1}$，GAE 与第 §{num:chap_reinforcement_learning} 章用于剩余回报的 `backward_scan` 完全相同，只是改为在 $\delta_t$ 上、以折扣因子 $\gamma\lambda$ 运行：

@actor-critic-gae-in-one-old-function-1

@!actor-critic-gae-in-one-old-function-2
:::

::: {.slide title="在短预算的 CartPole 运行上扫描 $\lambda$" layout="tight"}
[实证扫描]{.kicker}

::: {.cols .vc}
::: {.col}
- 使用 GAE 时，评价函数拟合 **$\lambda$-回报** $G^\lambda_t = \hat{A}^{\textrm{GAE}}_t + \hat{V}(s_t)$；执行者使用标准化后的优势。
- 在短预算下（50 次更新、每次 4 个片段、5 个种子），重自举的估计量（$\lambda = 0$ 与 $\lambda = 0.5$）停在中位回报 $150$–$250$ 处。
- 更长视野的混合（$\lambda \in \{0.9, 0.95, 1.0\}$）约达到两倍之高（中位数约 $350$–$450$），因为压低年轻评价函数的偏置比额外的奖励噪声更划算。
:::

::: {.col .narrow}
@!actor-critic-measuring-the-dial-2[out=2]
:::
:::

@!actor-critic-measuring-the-dial-2[out=1]
:::

::: {.slide title="在冻结策略处度量梯度偏差与方差"}
[冻结策略探针]{.kicker}

为了把估计量的质量与训练动力学解耦，我们冻结 8 个训练了部分的智能体（40 次更新处），每个抽取 200 批、每批 4 个片段，并以 $\lambda = 1$ 的 200 批均值为参照度量相对梯度偏差与方差：

@!actor-critic-a-frozen-policy-probe-1

::: {.d2l-note}
跨 8 个冻结智能体，把 $\lambda$ 从 $0$ 增到 $1$ 使偏差降到 $0$，同时方差增大超过 $10\times$（在 $0.95$ 与 $1.0$ 之间最陡：$(\gamma\lambda)^l$ 的半衰期从 $11$ 步跳到 $69$ 步）。总误差 $\textrm{Bias}^2 + \textrm{Var}$ 在 **$\lambda \in [0.9, 0.95]$** 处最小。
:::
:::

::: {.slide title="为什么精确评价函数使 $\lambda = 0$ 最优"}
[理论 vs. 实践]{.kicker}

- **命题（精确评价函数 $\hat{V} = V^\pi$）：** 由马尔可夫性，$\mathbb{E}[\delta_{t+l} \mid s_t, a_t, \delta_t, \dots, \delta_{t+l-1}] = 0$ 对所有 $l \ge 1$ 成立，所有交叉项消失，于是：
  $$\mathbb{E}\big[(\hat{A}^{\textrm{GAE}}_t)^2 \mid s_t, a_t\big] = \sum_{l=0}^{\infty} (\gamma\lambda)^{2l}\, \mathbb{E}\big[\delta_{t+l}^2 \mid s_t, a_t\big]$$
  它严格在 **$\lambda = 0$** 处最小。因此内部最优（$\lambda \approx 0.95$）*仅仅*因为评价函数并不完美而存在。

| 估计量架构 | 奖励结构 | 片段视野 | 额外代价 | 典型用例 |
| :--- | :--- | :--- | :--- | :--- |
| **学到的评价函数 + GAE** | 每步稠密奖励 | 长或连续型 | 价值网络 + 评价函数偏置 | 机器人、游戏、PPO（§{sec_ppo}） |
| **群组基线（GRPO）** | 单一终止判定 | 单次完成 | 每个提示 $K$ 个并行 rollout | 带验证器的 LLM 推理（§{sec_rl_sequences}） |
:::

::: {.slide title="概念检查：TD 误差、GAE 视野与评价函数偏差"}
[检查你的理解]{.kicker}

请思考以下三个诊断性问题：

1. **有效视野：** 在 $\gamma = 0.99$ 下，GAE 权重 $(\gamma\lambda)^l$ 衰减到 $0.5$ 需要多少步 $l$？$\lambda = 0.95$ 与 $\lambda = 1.0$ 时分别是多少？
2. **调度调整：** 在一次长时间训练的后期，你的评价函数 $\hat{V}_w$ 在所有已访问状态上都已近乎精确。你应该把 $\lambda$ 增大到 $1$ 还是减小到 $0$？
3. **常数高估：** 设在每个非终止状态（终止状态处 $\hat{V} = 0$）都有 $\hat{V}(s) = V^\pi(s) + c$，其中 $c > 0$ 为常数。$\delta_t$ 还保持无偏吗？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 半衰期 $l_{1/2} = \ln 2 / (-\ln(\gamma\lambda))$：$\lambda = 0.95$（$\gamma\lambda = 0.9405$）时 **$l_{1/2} \approx 11.3$ 步**；$\lambda = 1.0$（$\gamma\lambda = 0.99$）时 **$l_{1/2} \approx 69.0$ 步**。
2. **把 $\lambda$ 减小到 $0$：** 一旦评价函数的偏差消失，未来的 TD 误差 $\delta_{t+l}$（$l \ge 1$）条件均值为零，只会增加方差。
3. **仅在非终止转移上无偏：** 那里 $\gamma c - c = (\gamma - 1)c$ 与状态无关；在任何存在以终止为结局的动作的状态处（$e(s') = 0$），$+c$ 都使执行者*不愿*终止。
:::
:::

::: {.slide title="小结：TD–MC 谱系上的优势估计量"}
[要点回顾]{.kicker}

| 估计量 | 优势权重 $\hat{A}_t$ 的公式 | 偏差（当 $\hat{V} \neq V^\pi$） | 单样本方差 | 需要跑完的片段？ |
| :--- | :--- | :--- | :--- | :--- |
| **一步 TD（$\lambda = 0$）** | $\delta_t = r_t + \gamma \hat{V}(s_{t+1}) - \hat{V}(s_t)$ | **最高**（$\gamma \mathbb{E}[e(s_{t+1})]$） | **最低**（$1$ 次转移） | **否**（完全在线 / 1 步） |
| **$n$ 步回报** | $\sum_{l=0}^{n-1} \gamma^l r_{t+l} + \gamma^n \hat{V}(s_{t+n}) - \hat{V}(s_t)$ | 按 $\gamma^n \mathbb{E}[e(s_{t+n})]$ 衰减 | 随视野 $n$ 增长 | **否**（$n$ 步前瞻） |
| **GAE（$\lambda \in (0, 1)$）** | $\sum_{l=0}^{\infty} (\gamma\lambda)^l \delta_{t+l}$（`backward_scan`） | 经由 $1 - \lambda$ 可调 | 在 $\lambda \approx 0.95$ 处平衡 | 区段截断 + 自举 |
| **蒙特卡洛（$\lambda = 1$）** | $\hat{G}_t - \hat{V}(s_t) = \sum_{l=0}^{T-t-1} \gamma^l r_{t+l} - \hat{V}(s_t)$ | **零**（精确基线） | **最高**（完整尾部求和） | **是**（或截断处） |
:::
