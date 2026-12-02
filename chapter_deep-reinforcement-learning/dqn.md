# 深度 Q 网络
:label:`sec_dqn`

在 :numref:`sec_qlearning` 中，智能体一次经历一个转移，从任何行为策略都可能产生的转移中学习一张动作价值表。在 :numref:`sec_deeprl` 中，我们用网络取代策略表，并在 CartPole 上训练它。对 Q-learning 做同样的事看起来只是改一行：让网络输出两个动作价值，更新方式保持不变。对策略梯度而言，这个替换没有代价，因为它的推导从未用到表。对 Q-learning 而言，表就坐在目标里面，$r + \gamma \max_{a'} Q(s', a')$。一旦表换成了网络，每次更新都会把目标连同预测一起移动，一次更新会改变它从未访问过的状态的价值，而使表格型方法收敛的收缩论证也不再适用。网络还能保有表那种从任何转移中学习的资格吗？

2013 年，DeepMind 的一组研究者让这个替换奏效：一个网络仅凭屏幕像素就学会了玩七款 Atari 游戏，训练用的是过去转移的存储库 :cite:`mnih2013playing`。他们称之为深度 Q 网络（Deep Q-Network，DQN）。到 2015 年，同一个网络与同一套超参数——现在多了一份用于计算目标的网络冻结副本——玩了 49 款游戏，其中半数以上玩得和一个人类测试员差不多好 :cite:`mnih2015human`。让它保持稳定的两个装置，即转移存储库与冻结副本，此后几乎出现在每一个离策略深度方法中。它们还给了智能体前面几节没有的东西：演员-评论家对每批数据只用一次，PPO 只用几个轮（epoch），而 DQN 会对它存储的每一个转移反复训练许多遍。

我们首先用一个七状态例子说明朴素的替换为何可能失败：尽管没有采样噪声，它的权重也会无界增长。然后我们在 CartPole 上搭建 DQN，去掉冻结副本以看清它防止了什么，最后讨论目标中的最大值所造成的偏差以及一个能减轻它的小改动。:numref:`sec_regularized` 曾把那个最大值替换成软最大值；这里它保持为硬最大值。

```{.python .input #dqn-setup}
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

```{.python .input #dqn-deep-q-networks-1}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #dqn-deep-q-networks-1}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #dqn-deep-q-networks-4}
%%tab pytorch
import copy
import gymnasium as gym
```

```{.python .input #dqn-deep-q-networks-4}
%%tab jax
import gymnasium as gym
```

```{.python .input #dqn-deep-q-networks-5}
%%tab pytorch
torch.set_num_threads(1)
```

我们再次使用折扣为 $0.99$ 的 CartPole，但把训练预算定为 $50{,}000$ 个环境步，因为回合长度会随策略改进而变化。智能体每两个环境步做一次梯度步，用小批量 128 个已存储的转移。它的 Q 网络把状态经两个 128 单元的隐藏层映射为每个动作一个价值，贪心动作就是 argmax。探索采用 $\epsilon$ 贪心，$\epsilon$ 在前 10,000 步内从 1 线性降到 0.05，即 :numref:`sec_qlearning` 的 `linear_schedule`。`make_env` 构建环境，其可选参数 `copies` 把每个动作提供多份（它服务于本节的最后一个实验，在那之前一直为 1）。

```{.python .input #dqn-deep-q-networks-2}
%%tab pytorch, jax
gamma, num_env_steps, num_seeds = 0.99, 50_000, 3
buffer_size, batch_size, lr = 200_000, 128, 1e-3
train_freq, sync_every, warmup, grad_clip = 2, 250, 1_000, 10.0
epsilon = d2l.linear_schedule(1.0, 0.05, 10_000)

def make_env(copies=1):
    """CartPole; with copies > 1 each of its two actions is offered `copies`
    times (action a moves the cart as action a % 2), which leaves Q* as is."""
    env = gym.make('CartPole-v1')
    return env if copies == 1 else gym.wrappers.TransformAction(
        env, lambda a: a % 2, gym.spaces.Discrete(2 * copies))
```

接下来，`make_qnet(seed, copies=1)` 构建一个带随机种子、含两个隐藏层的
多层感知机，把 4 维的 CartPole 状态映射为 $2 \times \text{copies}$ 个动作
价值：

```{.python .input #dqn-deep-q-networks-3}
%%tab pytorch
def make_qnet(seed, copies=1):
    """A seeded Q-network with one output per action."""
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(4, 128), nn.ReLU(),
                         nn.Linear(128, 128), nn.ReLU(),
                         nn.Linear(128, 2 * copies))
```

```{.python .input #dqn-deep-q-networks-3}
%%tab jax
def make_qnet(seed, copies=1):
    """A seeded Q-network with one output per action."""
    rngs = nnx.Rngs(seed)
    return nnx.Sequential(d2l.Linear(4, 128, rngs=rngs), jax.nn.relu,
                          d2l.Linear(128, 128, rngs=rngs), jax.nn.relu,
                          d2l.Linear(128, 2 * copies, rngs=rngs))
```

:begin_tab:`jax`
Q 网络的各层是 `d2l.Linear`，其均匀初始化由 :numref:`sec_deeprl` 描述。若用 Flax 的默认初始化，在我们的运行中这个 DQN 能在更少的种子上解决 CartPole。
:end_tab:

## 不稳定的来源

### 半梯度更新

把 :numref:`sec_qlearning` 的表换成一个参数为 $w$ 的网络 $Q_w$，更新规则本身不变，仍是指向自举目标的半梯度步。采样一个转移 $(s, a, r, s')$，构造目标

$$y = r + \gamma\, \big(1 - \mathbf{1}(s' \textrm{ terminal})\big) \max_{a'} Q_w(s', a'),$$

保持 $y$ 不变，并执行一次优化器步，把 $Q_w(s, a)$ 移向 $y$。当 $s'$ 结束回合时，指示函数去掉自举。每一步都是朝着一个固定数值的普通回归步。不过，这串步骤并不是在任何固定目标函数上的下降，因为这个数值会随 $w$ 移动——:numref:`sec_deeprl` 对每一个自举目标都观察到了这一点。因此损失下降只说明网络拟合了它当前的目标，并不说明这些目标是对的。

对表格而言，期望更新是价值迭代的一个阻尼步，而 Bellman 回溯是一个收缩（:numref:`sec_valueiter`）：它把所有状态上的最大误差按因子 $\gamma$ 缩小。网络无法表示每一个回溯后的函数，因此每次回归都返回其函数类中离目标最近的那个函数。"最近"由训练数据上的最小二乘度量，其中某状态上的误差按其被数据访问的频繁程度加权；对线性特征，这种拟合是一个投影。回溯缩小的是最大误差，而拟合缩小的是按访问加权平均的误差。这两种度量并不一致，一次降低加权误差的拟合可能放大某个很少被访问的状态上的误差，而下一次回溯会把它带进通往该状态的那些状态的目标中。当数据来自正在被评估的策略时，对线性特征而言两种度量一致到足以收敛 :cite:`Tsitsiklis.VanRoy.1997`。若数据来自另一个策略，即便是线性特征也可能发散。

### 相关数据与移动的目标

有两个耦合使网络情形在实践中比表格情形更难。第一个在数据里。同一回合中相继的转移几乎相同，因为小车与杆从一步到下一步只移动一点点，所以直接按到达顺序训练会连续多次更新状态空间中一个很窄的区域。表只改变被访问的那一项，因此相关性只会让它变慢。而网络每走一步都会改变许多状态上的预测（:numref:`fig_rl_table_vs_network`），所以一连串相似的更新可能覆盖掉它在别处学到的东西。

第二个耦合在目标里。目标 $y$ 含有 $Q_w$，所以每次优化器步都同时改变预测和它所要回归到的那个数值。:numref:`sec_actorcritic` 的评论家也有同样的耦合，但它在每次更新后都用当前策略的新鲜转移重新拟合，因此策略所访问状态上的误差很快会被暴露并纠正。

### 致命三要素与 Baird 反例
:label:`subsec_dqn-deadly-triad`

在 Q-learning 的网络版本中，三种成分相遇：*函数近似*、*自举*与*离策略数据*，即由学习其价值的策略之外的策略所收集的数据。:numref:`fig_rl_deadly_triad` 按所用成分摆出本章与上一章的算法。只含两种成分的每个区域都有一个在各自条件下收敛的方法。表格型 Q-learning 从离策略数据自举，并在 :numref:`sec_qlearning` 的步长条件下收敛。线性时序差分学习——演员-评论家的评论家最简单的形式——在函数近似下自举，当数据来自被评估的策略时对线性特征收敛。行为克隆在不自举的情况下用离策略数据拟合网络，即对固定标签的监督回归。这些都是充分条件，而不是关于成对的定理：非线性时序差分学习即使在策略上也可能发散 :cite:`Tsitsiklis.VanRoy.1997`。*致命三要素*（deadly triad）这个名字同时指这三种成分 :cite:`Sutton.Barto.2018,vanHasselt.Doron.Strub.ea.2018`。

Baird 反例用一个七状态的线性问题把三要素孤立出来 :cite:`Baird.1995`。所有奖励都是零，因此真实价值函数为零，并被 $w = 0$ 精确表示。该计算使用期望的时序差分更新，因此没有采样噪声。它把七个状态均匀加权，这是一个离策略分布，同时评估一个总是转移到状态 7 的策略：

```{.python .input #dqn-the-deadly-triad}
%%tab pytorch, jax
w = np.ones(8)                             # eight weights for seven states
w[6] = 10.0                                # the classic starting point
Phi = np.zeros((7, 8))                     # linear values v = Phi w
Phi[:6, :6], Phi[:6, 7] = 2 * np.eye(6), 1.0   # v(i) = 2 w_i + w_8
Phi[6, 6], Phi[6, 7] = 1.0, 2.0                # v(7) = w_7 + 2 w_8
sup = []
for _ in range(1000):
    v = Phi @ w                            # every reward is 0
    delta = gamma * v[6] - v               # the next state is always state 7
    w += 0.01 * (delta[:, None] * Phi).mean(0)   # uniform state weighting
    sup.append(np.abs(w).max())
print(f'sup norm of w after 0, 500, 1000 sweeps: 10, {sup[499]:.0f}, '
      f'{sup[-1]:.0f}')
print(f'the value the weights claim for state 7: {(Phi @ w)[6]:.0f}, '
      f'true value 0')
d2l.plot(np.arange(1, 1001), sup, 'sweeps over all seven states',
         'sup norm of w', yscale='log')
```

经过一段暂态之后，权重每轮的增长率趋于一个常数：一千轮之后，它们的上确界范数从 $10$ 长到 $335$，而权重为状态 7 声称的价值是 $677$，尽管其真实价值为零。这里不涉及任何采样误差，更小的步长会减慢发散，但不会消除它。既然真实价值函数是可表示的，原因也不是近似误差。在离策略加权下，期望更新沿一个权重增长的方向进行 :cite:`Sutton.Barto.2018`。改用被评估策略自身访问来加权状态则会止住发散，尽管在那种加权从不访问的状态上它得到的价值是错的（练习 :exref:`ex_dqn-baird-on-policy`）。

回放与目标网络并没有移除三要素中的任何一种。它们降低了时序相关性、减慢了目标的变化，这在实践中让训练稳定得多，但并没有恢复一般的收敛保证。

![致命三要素。每个圆是一种成分，每个区域都由这两章讲过的一个算法占据；中心是三种成分同时出现之处，DQN 与离线 Q-learning 就住在这里，Baird 反例则表明这里可能发散。去掉任何一种成分，就能得到一个收敛论证，各自依赖自己的步长、覆盖与表示条件：三要素是一种警示模式，而不是当且仅当的定理。](../img/mdl-rl-deadly-triad.svg)
:label:`fig_rl_deadly_triad`

## 回放与目标网络

DQN 用两个装置回答这两种耦合，一个对应一种。:numref:`fig_rl_dqn_dataflow` 展示了它们如何配合。

![深度 Q-learning 的数据流。行为策略用在线网络行动；转移进入回放缓冲区，均匀采样的小批量把时间打乱，使数据近乎独立且可重用。回归目标由网络的一个冻结副本计算，每 $C$ 步刷新一次，因此两次同步之间目标保持不动。梯度只沿一条路径流入在线网络；从冻结副本引出的那条带标记的边不携带梯度。每个存储的转移都带标记 $\mathrm{term}$，目标中的掩码 $1 - \mathrm{term}$ 只在真正的终止处停止自举。图中画出的缓冲区是满的、正在逐出最旧的项，这是长时间运行的稳态；在本节的运行中，50,000 步的预算从未填满 200,000 个槽的环形缓冲，所以没有发生逐出。](../img/mdl-rl-dqn-dataflow.svg)
:label:`fig_rl_dqn_dataflow`

### 经验回放

对相关数据的补救是一个*经验回放缓冲区*（experience replay buffer）:cite:`Lin.1992`。每个转移都存入一个大数组，每个训练小批量都从该数组中均匀抽取。这样一个小批量就混合了不同时刻收集的转移，而每个转移会被用于许多次更新。Q-learning 允许这样做，因为 $(s, a, r, s')$ 的目标不依赖于选择 $a$ 的策略。回放有一个缺点：大多数存储的转移是由更旧的策略收集的，因此目标中的误差可能在许多次更新中一直存在，直到当前行为重新访问误差所在的状态。

`ReplayBuffer` 把转移的五个字段存放在预分配的数组中：状态、动作、奖励、下一状态，以及记录终止的标记 `term`。`add` 把转移写入下一个空闲槽，数组一旦填满就覆盖最旧的一个；`sample` 均匀抽取 `batch_size` 个槽，并把它们作为 :numref:`sec_policygradient` 的 `Batch` 返回：

```{.python .input #dqn-replay-and-the-off-policy-licence}
%%tab pytorch, jax
class ReplayBuffer:  #@save
    """A ring of transitions in preallocated numpy; sample() returns a Batch."""
    def __init__(self, capacity, obs_dim):
        self.obs = np.zeros((capacity, obs_dim), np.float32)
        self.act = np.zeros(capacity, np.int64)
        self.rew = np.zeros(capacity, np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), np.float32)
        self.term = np.zeros(capacity, np.float32)
        self.capacity, self.size, self.ptr = capacity, 0, 0

    def add(self, obs, act, rew, next_obs, term):
        i = self.ptr
        self.obs[i], self.act[i], self.rew[i] = obs, act, rew
        self.next_obs[i], self.term[i] = next_obs, term
        self.ptr, self.size = (i + 1) % self.capacity, min(self.size + 1,
                                                           self.capacity)

    def __len__(self):
        return self.size

    def sample(self, batch_size, rng):
        """batch_size transitions drawn uniformly, each a one-step
        fragment: ep_ends marks every transition as its own episode."""
        i = rng.integers(self.size, size=batch_size)
        return d2l.Batch(self.obs[i], self.act[i], self.rew[i],
                         self.next_obs[i], self.term[i],
                         np.arange(1, batch_size + 1))
```

本节的容量是 $200{,}000$ 个转移，大于 $50{,}000$ 步的预算，因此没有转移被逐出；练习 :exref:`ex_dqn-shrink-buffer` 研究一个更小的缓冲区。`sample` 把每个转移都声明为长度为一的回合片段，因为均匀抽取没有回合顺序。在这样一批数据上，`reward_to_go` 就是奖励本身，而 :numref:`sec_deeprl` 的 `truncation_bootstrap` 对给定的价值估计 $\hat V$ 再加上 $\gamma (1 - \mathrm{term})\, \hat{V}(s')$，所以两者之和就是 :numref:`sec_actorcritic` 的 `td_target` 所计算的一步目标。回放只留下一阶目标，这就是它与一步自举配对的原因。$n$ 步目标需要相继的转移，因此缓冲区必须保留它们的顺序（练习 :exref:`ex_dqn-nstep-replay`）。

### 目标网络

对移动目标的补救是*目标网络*（target network）:cite:`mnih2015human`。在线网络的一个冻结副本 $Q_{w^-}$ 计算每一次自举，

$$y = r + \gamma\, \big(1 - \mathbf{1}(s' \textrm{ terminal})\big) \max_{a'} Q_{w^-}(s', a'),$$
:eqlabel:`eq_dqn_target`

并且副本每 $C$ 个环境步与在线权重同步一次，$w^- \leftarrow w$，这里为 250。两次同步之间目标保持不动，在线网络求解的是一个普通的回归问题。预测反馈到目标的频率从每个梯度步一次降到每次同步一次。:numref:`sec_actorcritic` 的评论家从它最新的权重自举，因为每批数据都是新鲜的；回放去掉了这种新鲜性，DQN 则接受几百步之前的目标，换来一个变化缓慢的回归问题。

另外两个控制量约束了单步的大小。Huber 损失在残差小于 1 时是二次的、大于 1 时是线性的，因此它对预测的导数从不超过 1。完整梯度还含有 $\nabla_w Q_w(s, a)$，Huber 损失并不约束它，所以更新把参数梯度的范数裁剪到 10——这是 Stable-Baselines3 的默认值，而不是原论文的默认值 :cite:`Raffin.Hill.Gleave.ea.2021`。在代码中，`q_values` 在 NumPy 状态上运行网络且不记录梯度，`fit_q` 把 $Q_w(s, a)$ 朝着固定目标 $y$ 走一步带裁剪的 Huber 步，而 `q_step` 就是 DQN 的更新：目标为 `batch.td_target`，用冻结副本提供的自举 $\max_{a'} Q_{w^-}(s', a')$。

```{.python .input #dqn-the-target-network-1}
%%tab pytorch
def q_values(qnet, obs):
    """The acting forward: numpy in, numpy out, no gradient recorded."""
    with torch.inference_mode():
        return qnet(torch.as_tensor(obs)).numpy()

def fit_q(qnet, opt, batch, y):
    """One clipped Huber regression step of Q_w(s, a) toward the fixed y."""
    pred = qnet(torch.as_tensor(batch.obs)).gather(
        -1, torch.as_tensor(batch.act)[:, None]).squeeze(-1)
    loss = nn.functional.huber_loss(pred, torch.as_tensor(y))
    opt.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(qnet.parameters(), grad_clip)
    opt.step()

def q_step(qnet, target, opt, batch):
    """The DQN update: the critic's own td_target, bootstrapped by the copy."""
    fit_q(qnet, opt, batch, batch.td_target(
        lambda s: q_values(target, s).max(-1), gamma))
```

```{.python .input #dqn-the-target-network-1}
%%tab jax
def fit_q(qnet, opt, obs, act, y):
    """One Huber regression step of Q_w(s, a) toward the fixed y; traced
    inside the jitted steps, with the norm clip in the optimizer chain."""
    _, grads = nnx.value_and_grad(lambda q: optax.huber_loss(
        jnp.take_along_axis(q(obs), act[:, None], -1).squeeze(-1),
        y).mean())(qnet)
    opt.update(qnet, grads)

@nnx.jit
def q_step(qnet, target, opt, obs, act, rew, next_obs, term):
    """The DQN update: the critic's own td_target, bootstrapped by the copy."""
    batch = d2l.Batch(obs, act, rew, next_obs, term, None)
    fit_q(qnet, opt, obs, act,
          batch.td_target(lambda s: target(s).max(-1), gamma))

q_values = d2l.forward_np   # the acting forward: numpy in, numpy out
```

:begin_tab:`jax`
`q_values` 就是 `d2l.forward_np`，它按每种网络结构编译一次前向（:numref:`sec_utils`）。范数裁剪是优化器链的一部分，`q_step` 在编译时把 `td_target` 的计算也包含在内。编译后的函数接受数组而不是 `d2l.Batch`，因此 `q_step` 接收批的各列，只在内部重建一个 `Batch` 用来调用 `td_target`。
:end_tab:

### 训练循环

各框架不同部分的学习器来自 `make_learner`：冻结副本、优化器、`update`（在采样的批上按更新规则 `step` 走一步）以及 `sync`（把在线权重拷贝进冻结副本）。

```{.python .input #dqn-the-target-network-3}
%%tab pytorch
def make_learner(qnet, step):
    """DQN's moving parts: the frozen copy, Adam, the update and the sync."""
    target = copy.deepcopy(qnet)
    opt = torch.optim.Adam(qnet.parameters(), lr=lr)
    update = lambda b: step(qnet, target, opt, b)
    sync = lambda: target.load_state_dict(qnet.state_dict())
    return update, sync
```

```{.python .input #dqn-the-target-network-3}
%%tab jax
def make_learner(qnet, step):
    """DQN's moving parts: the frozen copy, Adam with the norm clip, the
    update and the sync; the jitted step is bound to them once per run."""
    target = nnx.clone(qnet)
    opt = nnx.Optimizer(qnet, optax.chain(
        optax.clip_by_global_norm(grad_clip), optax.adam(lr)), wrt=nnx.Param)
    step_fn = nnx.cached_partial(step, qnet, target, opt)
    update = lambda b: step_fn(*map(jnp.asarray, (b.obs, b.act, b.rew,
                                                  b.next_obs, b.term)))
    sync = lambda: nnx.update(target, nnx.state(qnet, nnx.Param))
    return update, sync
```

:begin_tab:`jax`
`nnx.cached_partial` 把网络、它的副本与优化器一次性绑定到编译后的步上，因此循环在每次调用时不必再遍历各模块。
:end_tab:

循环用 :numref:`sec_qlearning` 的 `epsilon_greedy` 以 $\epsilon$ 贪心方式行动：以概率 $\epsilon$ 取随机动作，否则取 argmax；存储每个转移；在 1,000 步的预热之后，每隔一步对采样的一个小批量调用 `update`。一个开关就搭起本节的实验。`use_target=True` 时，副本每 `sync_every` 步刷新一次。`use_target=False` 时，它在每一步之后都刷新，于是目标由在线网络自己计算，这就是没有目标网络的朴素配方。参数 `step` 选择更新规则，`copies` 选择每个动作的副本数。每个回合结束时，生成器产出步数、该回合的回报，以及网络在居中的起始状态 $s_0 = \mathbf{0}$ 处的估计 $\max_a Q_w(s_0, a)$。

```{.python .input #dqn-the-training-loop-1}
%%tab pytorch, jax
def train_dqn(seed, qnet, use_target=True, step=q_step, copies=1):
    """DQN on CartPole; yields (env step, episode return, max_a Q(s0, a))."""
    rng, env = np.random.default_rng(seed), make_env(copies)
    update, sync = make_learner(qnet, step)
    buffer, s0 = ReplayBuffer(buffer_size, 4), np.zeros(4, np.float32)
    obs, ep_return = env.reset(seed=seed)[0], 0.0
    for t in range(1, num_env_steps + 1):
        a = d2l.epsilon_greedy(q_values(qnet, obs), epsilon(t), rng)
        next_obs, rew, terminated, truncated, _ = env.step(a)
        buffer.add(obs, a, rew, next_obs, float(terminated))
        obs, ep_return = next_obs, ep_return + rew
        if terminated or truncated:
            yield t, ep_return, q_values(qnet, s0).max()
            obs, ep_return = env.reset()[0], 0.0
        if len(buffer) >= warmup and t % train_freq == 0:
            update(buffer.sample(batch_size, rng))
        if t % (sync_every if use_target else 1) == 0:
            sync()
```

缓冲区存储的是 `terminated`，绝不是 `truncated`。在 500 步处被截断的 CartPole 回合终止于一个有未来的状态，而 :numref:`sec_qlearning` 表明在那里屏蔽自举会教网络认为存活下去毫无价值；练习 :exref:`ex_dqn-terminated-not-done` 追踪了会出什么问题。

### 目标网络消融
:label:`subsec_dqn-ablation`

冻结副本是必需的吗？每一组我们训练三个种子，除开关外完全相同。下文关于某事在种子间发生频率的陈述，是在每组二十个种子上核对过的。网络在训练循环之外构建，以便后面的单元能评估训练好的智能体。`train_checked` 包装 `train_dqn`。它收集逐回合的记录，并在每越过 5,000 个环境步的整数倍后的第一个回合结束时，在环境的一个单独副本上让*贪心策略*（总是取 $\mathrm{argmax}_a Q_w(s, a)$）运行十个回合，在预算结束时再运行一次；`d2l.evaluate` 是 :numref:`sec_valueiter` 的蒙特卡洛评估，它对一个策略在一批回合上的回报取平均，而 `greedy` 把一个 Q 网络变成这样的策略。这些检查不改变训练；等价值估计讲清楚之后我们再读它们。

```{.python .input #dqn-the-ablation-1}
%%tab pytorch, jax
def greedy(qnet):
    """The greedy policy of a Q-network, (obs, rng) -> argmax_a Q(obs, a)."""
    return lambda s, rng: int(q_values(qnet, s).argmax())

def train_checked(seed, qnet, every=5_000, episodes=10, **kwargs):
    """train_dqn, plus a greedy evaluation over a few episodes at the first
    episode end past every multiple of `every` steps, and one at the end."""
    env, run, checks = make_env(kwargs.get('copies', 1)), [], []
    env.reset(seed=10_000 + seed)
    for t, ret, v0 in train_dqn(seed, qnet, **kwargs):
        run.append((t, ret, v0))
        if t >= every * (len(checks) + 1):
            checks.append(d2l.evaluate(env, greedy(qnet), episodes))
    checks.append(d2l.evaluate(env, greedy(qnet), episodes))
    return run, checks
```

用 `train_checked`，我们现在为
`arms = ('DQN', 'no target network')` 中的每一组训练三个种子，把逐回合的
训练记录存进 `runs`，把周期性的贪心评估得分存进 `checks`：

```{.python .input #dqn-the-target-network-ablation-1}
%%tab pytorch, jax
arms = ('DQN', 'no target network')
qnets = {arm: [make_qnet(seed) for seed in range(num_seeds)] for arm in arms}
runs, checks = {}, {}
for arm in arms:
    out = [train_checked(seed, qnets[arm][seed], use_target=arm == 'DQN')
           for seed in range(num_seeds)]
    runs[arm], checks[arm] = [r for r, _ in out], [c for _, c in out]
```

不同种子完成的回合数不同，因此我们以环境步为横轴绘图，这也是预算所用的单位。`d2l.on_grid` 把每次运行的逐回合记录重采样到共同的环境步网格上，`d2l.plot_curves` 画出种子间的中位数，并附上从最低到最高种子的带：

```{.python .input #dqn-the-ablation-2}
%%tab pytorch, jax
grid = np.arange(1, num_env_steps // 1000 + 1) * 1000
d2l.plot_curves({arm: d2l.on_grid(runs[arm], grid, 1) for arm in runs},
                x=grid / 1000, xlabel='thousand environment steps',
                ylabel='return of the behavior policy', smooth=5,
                reference=500)
```

有目标网络时，每个种子都从随机策略约 20 的回报提升到数百的回报，尽管曲线仍然毛糙。行为策略的回报低估了策略，因为最终的探索率 $\epsilon = 0.05$ 仍迫使每二十步中出现一步随机动作。没有目标网络时，回报从未超过随机策略，并且很快降到约 9，也就是每一步都以同一方向推小车时一个回合的长度。

价值估计揭示了问题所在。训练循环记录居中的起始状态处的 $\max_a Q_w(s_0, a)$，而我们可以事先说出它最终应当是多少。缓冲区只在 `terminated` 上屏蔽自举，所以更新会越过 500 步的时限继续自举，而状态里没有时钟。因此网络学的是一个持续任务的价值：时限停止的是数据收集，而不是过程本身。一个永远让杆保持平衡的策略从起点起可赚得 $\sum_t \gamma^t = 1/(1-\gamma) = 100$，没有策略能赚得更多，因为每一步都付 1。虚线标出这个上限：

```{.python .input #dqn-the-ablation-5}
%%tab pytorch, jax
ceiling = 1 / (1 - gamma)
d2l.plot_curves({'DQN': d2l.on_grid(runs['DQN'], grid, 2)},
                x=grid / 1000, xlabel='thousand environment steps',
                ylabel='value estimate at the start state',
                reference=ceiling)
print(f'continuing-task ceiling: {ceiling:.0f}; the no-target arm ends at ' +
      ', '.join(f'{np.asarray(r)[-1, 2]:.0e}' for r in
                runs['no target network']))
```

DQN 的估计向这个上限攀升，而没有目标网络的估计越过了 $10^8$。这种失控是向上走的，而不是朝任意方向，因为 CartPole 每一步都付 1。不结束回合的转移，其目标都是 $1 + \gamma \max_{a'} Q_w(s', a')$，比网络自身输出的折扣值多 1，而把 $Q_w(s, a)$ 抬向该目标的共享参数也同时抬高了 $Q_w(s', \cdot)$，因为 $s'$ 离 $s$ 很近。每一步目标都领先于预测，没有什么能止住攀升。:numref:`fig_rl_target_feedback` 画出了这个循环，以及冻结副本切断的那一条边。

![没有目标网络的 Q-learning，在 CartPole 上。一步梯度把 $Q_w(s, a)$ 抬向它的目标 $y$；共享权重也抬高了 $Q_w(s', \cdot)$；下一个目标由 $Q_w(s', \cdot)$ 计算，随之升高，下一步又跟随更高的目标。冻结副本 $Q_{w^-}$ 改为计算目标，从而切断那条带标记的边，直到下一次同步。](../img/mdl-rl-target-feedback.svg)
:label:`fig_rl_target_feedback`

冻结副本让目标在 125 个梯度步内保持不动，因此价值一次只能爬升一个同步周期。假设每个价值都从零开始，且在线网络在两次同步之间精确拟合它的目标。那么 $n$ 次同步之后，没有价值超过

$$\sum_{k=0}^{n-1} \gamma^k = \frac{1 - \gamma^n}{1 - \gamma},$$

即 $n$ 步奖励 1 的折现回报。预算在第一个梯度步之后约含 196 次同步，这把起始状态的价值上界约束在约 86。图中画出的估计紧贴这个界，从约 10,000 步起高出几点，并在每个种子上最终都超过 86，因为网络会泛化：抬高一个状态价值的步也抬高了它的邻居，所以价值的扩散快于每次同步一次回溯（练习 :exref:`ex_dqn-sync-period`）。

目标网络是对这种反馈的一种修补，而不是唯一的。PQN :cite:`Gallici.Fellows.Ellis.ea.2025` 同时去掉了冻结副本与回放缓冲区，对每个隐藏层的激活做归一化，并从许多环境并行收集数据；练习 :exref:`ex_dqn-layernorm` 在 CartPole 上试这种归一化。

### 对贪心策略的评估

回报曲线是对一次运行很差的总结。它包含探索动作，它的终值取决于运行恰好何时停止，而它的最佳值是在看过整条曲线之后挑出来的，这对每种方法都有所抬举。因此我们在事先固定的预算上评估贪心策略。这就是 `train_checked` 记录的检查：每 5,000 个环境步之后一个十回合的贪心回报，以及预算结束时的一个：

```{.python .input #dqn-the-ablation-3}
%%tab pytorch, jax
print('greedy return (10 episodes) every 5,000 environment steps')
for arm in arms:
    for seed, c in enumerate(checks[arm]):
        print(f'{arm:>17}, seed {seed}: ' + ' '.join(f'{x:3.0f}' for x in c))
```

这样检查下来，DQN 的贪心策略在前 30,000 步大多处在约 50 到 250 的回报之间，偶尔有一次早期检查到 500，然后在 35,000 到 45,000 步之间，多数种子达到 500。一次好成绩并非定局：有些种子后来会回落数百点，正如打印输出中的一个种子那样，二十个里约有一半如此。没有目标网络时，贪心策略在任何一次检查中都从未撑过约 10 步，所以训练更久也救不了它。尽管 DQN 对每个存储的转移训练许多次，它要让杆在整个回合中保持平衡所需的环境步数仍多于 :numref:`sec_ppo` 中每批训练四个轮（epoch）的 PPO。

贪心回报说明的是策略有多好，而不是网络是否知道它有多好。:citet:`Hasselt.Guez.Silver.2016` 把价值估计与贪心策略实际赚得的折现回报相对照，后者正是该估计声称要预测的量。`audit` 为一个训练好的网络计算三个数：100 个回合上的贪心回报、贪心策略在 20 个回合上的折现回报（带 `gamma` 的 `d2l.evaluate`），以及估计 $\max_a Q_w(s_0, a)$。回合从接近居中状态处开始，所以折现回报度量的是 $s_0$ 的价值。在 500 步的时限下，即使是完美策略也只能赚得 $(1 - \gamma^{500})/(1 - \gamma) \approx 99.3$，略低于持续任务的上限。

```{.python .input #dqn-the-ablation-4}
%%tab pytorch, jax
def audit(qnet, seed, copies=1):
    """Greedy return over 100 episodes, its discounted return over 20, and
    the network's own estimate max_a Q(s0, a) of the latter."""
    env = make_env(copies)
    env.reset(seed=100 + seed)
    score = d2l.evaluate(env, greedy(qnet), 100)
    env.reset(seed=100 + seed)
    disc = d2l.evaluate(env, greedy(qnet), 20, gamma=gamma)
    return score, disc, q_values(qnet, np.zeros(4, np.float32)).max()

audits = {arm: [audit(qnets[arm][seed], seed) for seed in range(num_seeds)]
          for arm in arms}
for arm in arms:
    for seed, (score, disc, v0) in enumerate(audits[arm]):
        print(f'{arm:>17}, seed {seed}: return {score:3.0f}, discounted '
              f'{disc:5.1f}, max_a Q(s0) {v0:8.3g}')
```

在贪心策略能让杆保持平衡的地方，估计与策略赚得的折现回报相差约八点以内，通常低于后者，因为在预算结束时价值仍在攀升：上面起始状态价值的图还没有走平。在贪心策略失败的地方——大约每五个种子里有两例——估计高于策略的实际所得，在这类运行中约有一半高出 20 点以上。只有两个动作时，这些失败的运行是网络许诺多于其策略所能兑现的唯一迹象，样本太少，又与其他误差混在一起，无法度量这一效应。更干净的检验需要一个在更多动作上取的最大值。

## 高估

### 用数字看最大化偏差
:label:`subsec_dqn-max-bias`

目标 :eqref:`eq_dqn_target` 对估计的动作价值取最大化。对带噪的估计，$\mathbb{E}[\max_{a'}\hat{Q}(s',a')]\geq\max_{a'}\mathbb{E}[\hat{Q}(s',a')]$，当噪声能改变哪个动作最大时取严格不等号。:numref:`sec_qlearning` 在一张表上演示过这种偏差，:numref:`sec_regularized` 则表明硬最大值是带均匀参考的软回溯在 $\beta\to0$ 时的极限。有函数近似时，一个状态上的偏差会汇入通向它的那些状态的目标中 :cite:`Thrun.Schwartz.1993`。

下面的模拟给四个动作相同的真值零，并给每个估计加上独立的单位噪声。单估计器用同一组带噪值来选择并评估一个动作。双估计器用一组带噪值来选择、用独立的第二组来评估 :cite:`vanHasselt.2010`：

```{.python .input #dqn-the-max-bias-measured}
%%tab pytorch, jax
rng = np.random.default_rng(0)
est = rng.standard_normal((100_000, 4))     # four values, all truly zero
second = rng.standard_normal((100_000, 4))  # an independent second estimate
sel = est.argmax(1)
print(f'single estimator, E[max of the estimates]: {est.max(1).mean():.3f}')
print(f'select with one, evaluate with the other: '
      f'{second[np.arange(100_000), sel].mean():+.3f}')
```

四个单位噪声估计的最大值有约一个单位的上偏。当选择与评估使用独立的估计时，无论选中哪个动作，评估者的噪声均值为零，测得的偏差接近零。:numref:`fig_rl_max_bias` 表明单估计器的偏差随动作数增长，而独立的双估计器始终为零。一个语言模型若要在 $10^5$ 个动作中挑选下一个词元，就要面对带噪估计取最大值带来的大得多的偏差——这是语言模型后训练使用策略梯度而非 Q 网络的几个原因之一。固定的数据集让偏差更糟，因为没有新的交互去纠正一个被高估的动作（:numref:`sec_offline`）。

![带噪估计的最大值有上偏。左：同一真值零的四个独立估计中最大者的分布，与单个估计的分布相对照；最大值带有 $1.03$ 的实测偏差。右：单估计器的偏差随动作数增长，而独立双估计器——一组估计选动作、另一组独立估计给它打分——的偏差自始至终与零难以区分。](../img/mdl-rl-max-bias.svg)
:label:`fig_rl_max_bias`

### Double DQN：双估计器
:label:`subsec_dqn-double-dqn`

双估计器需要两个价值估计，而 DQN 已经有两个网络。Double DQN :cite:`Hasselt.Guez.Silver.2016` 用在线网络选择动作，用目标网络评估它：

$$y = r + \gamma\, \big(1 - \mathbf{1}(s' \textrm{ terminal})\big)\ Q_{w^-}\big(s',\ \underset{a'}{\mathrm{argmax}}\ Q_w(s', a')\big).$$
:eqlabel:`eq_double_dqn`

在线网络碰巧高估的动作，随后由另一个网络来打分。这个改动不需要新网络，只需要在线网络在 $s'$ 上多做一次前向。两个网络并不独立，因为副本是最多 125 个梯度步之前的在线网络，所以 Double DQN 只去掉了一部分偏差。若评估估计与选择估计的相关系数为 $\rho$，残余偏差就是单估计器偏差的 $\rho$ 倍（练习 :exref:`ex_dqn-max-bias-closed-form`）。对 `q_step` 的改动只有三行：

```{.python .input #dqn-double-dqn-in-three-lines-1}
%%tab pytorch
def q_step_double(qnet, target, opt, batch):
    """q_step with selection split from evaluation, eq_double_dqn."""
    sel = q_values(qnet, batch.next_obs).argmax(-1)
    fit_q(qnet, opt, batch, batch.td_target(
        lambda s: q_values(target, s)[np.arange(len(s)), sel], gamma))
```

```{.python .input #dqn-double-dqn-in-three-lines-1}
%%tab jax
@nnx.jit
def q_step_double(qnet, target, opt, obs, act, rew, next_obs, term):
    """q_step with selection split from evaluation, eq_double_dqn."""
    sel = qnet(next_obs).argmax(-1)
    batch = d2l.Batch(obs, act, rew, next_obs, term, None)
    fit_q(qnet, opt, obs, act, batch.td_target(lambda s: jnp.take_along_axis(
        target(s), sel[:, None], -1).squeeze(-1), gamma))
```

### 重复的动作

CartPole 让最大值几乎无从选择。两个独立单位噪声估计中较大者的偏差是 $1/\sqrt{\pi} \approx 0.56$，约为四动作情形的一半，而消融中两动作的估计又被同步的滞后拉向另一个方向。为了在不改变任务的前提下在训练好的网络上看到这种偏差，我们把 CartPole 的每个动作提供九份。`make_env(copies=9)` 给出 18 个动作，正是完整 Atari 动作集的大小，动作 $a$ 推小车的方式与动作 $a \bmod 2$ 相同；`make_qnet(seed, copies=9)` 有 18 个输出。这些重复既不改最优价值，也不改 100 的上限。18 个输出就是两个价值各九个带噪估计，目标中的最大值挑出九个中最幸运的那个，也就是把 :numref:`fig_rl_max_bias` 的右图搬到真实网络上。下一个单元用 18 个动作训练 DQN 与 Double DQN，用两个动作训练 Double DQN，并对每个训练好的网络做审计；两个动作的 DQN 就是消融中的那一组：

```{.python .input #dqn-double-dqn-in-three-lines-2}
%%tab pytorch, jax
arms2 = {'Double DQN, 2 actions': (q_step_double, 1),   # (update, copies)
         'DQN, 18 actions': (q_step, 9),
         'Double DQN, 18 actions': (q_step_double, 9)}
names = ('DQN, 2 actions', *arms2)
qnets[names[0]], runs[names[0]] = qnets['DQN'], runs['DQN']
audits[names[0]] = audits['DQN']
for name, (step, copies) in arms2.items():
    qnets[name] = [make_qnet(seed, copies) for seed in range(num_seeds)]
    runs[name] = [list(train_dqn(seed, qnets[name][seed], step=step,
                                 copies=copies)) for seed in range(num_seeds)]
    audits[name] = [audit(qnets[name][seed], seed, copies)
                    for seed in range(num_seeds)]
```

对每一组，我们按种子打印贪心回报、贪心策略的折现回报以及起始状态的估计：

```{.python .input #dqn-double-dqn-in-three-lines-3}
%%tab pytorch, jax
print(f'{"per seed:":>22} {"greedy return":>17}   {"discounted":>17}'
      f'   {"max_a Q(s0)":>17}')
for name in names:
    res = np.array(audits[name]).T
    print(f'{name:>22} ' + '   '.join(' '.join(f'{x:5.1f}' for x in row)
                                     for row in res))
```

18 动作这一对在整个训练过程中的起始状态估计，与上限对照：

```{.python .input #dqn-duplicated-actions-1}
%%tab pytorch, jax
d2l.plot_curves({name: d2l.on_grid(runs[name], grid, 2) for name in names[2:]},
                x=grid / 1000, xlabel='thousand environment steps',
                ylabel='value estimate at the start state',
                reference=ceiling)
```

在每个动作都提供九份时，DQN 的起始状态估计在每个种子上最终都高于上限，通常高出 10 到 30 点。在它的贪心策略能让杆平衡、赚得约 99 的地方，估计超出该回报的程度也差不多。任务允许的价值没有一个能高过这个上限，所以无须再做任何评估就能确定这是高估。图中 DQN 的估计在 40,000 步之前就越过上限并持续上升，而 Double DQN 的估计则贴近或低于它。Double DQN 的估计在几乎每个种子上都低 10 到 25 点，接近上限，尽管策略失败的种子仍可能冲过头。二十次 18 动作 DQN 运行中有几次在 50,000 步时仍在攀升，这是偏差通过自举在回流。只有两个动作时，两种目标在几点之内一致，在这个预算下，两组的贪心回报除种子间差异之外没有区别。在 CartPole 上，双估计器让价值更准确，却不改变贪心策略让杆保持平衡的好坏。

现在，我们可以用来自任何策略、被回放许多次的转移来训练一个价值网络，靠冻结副本让目标保持不动，靠第二个估计防止最大值把目标吹大。这两种修补都假设动作上的最大值可以算出来：CartPole 的两个推力和 Atari 的 18 个摇杆动作构成一个列表。而马达的扭矩是区间中的一个数，对它求 argmax 在每一步都是一个独立的优化问题。下一节保留回放与冻结副本，并把最大值换成一个训练来提出最佳动作的第二个网络，从而补全 :numref:`fig_rl_roadmap` 的离策略一列。

## 小结

用网络取代 Q 表就同时有了函数近似、自举与离策略数据，而 Baird 的七个状态表明，即使真实价值可表示、且不存在采样噪声，这种组合也可能发散。DQN 保留全部三种成分，并修补两种耦合：回放缓冲区打破相继转移之间的相关性，把每个转移重用许多次；冻结的目标网络让回归目标在两次同步之间保持不动。在 CartPole 上，去掉冻结副本会让起始状态的价值冲过 $10^8$；保留它，价值一次同步爬升一截，趋向 100 的上限，而贪心策略在多数种子上于 35,000 到 45,000 个环境步之后会让杆在整个 500 步中保持平衡。目标中的最大值把价值向上偏，可选择的动作越多偏得越厉害；当每个动作提供九份时，DQN 的估计在每个种子上都收在上限之上。Double DQN 用在线网络选择动作、用冻结副本评估它，以多做一次前向的代价去掉了大部分这种偏差。

## 习题

1. [code] **在策略加权下的 Baird。** :numref:`subsec_dqn-deadly-triad` 中
   Baird 反例的计算通过 `.mean(0)` 把七个状态等权重。写成矩阵形式，
   一轮扫描是 $\mathbf{w} \leftarrow \mathbf{w} + \alpha A \mathbf{w}$，
   其中 $\alpha = 0.01$，且

   $$A = \Phi^\top D (\gamma P - I) \Phi,$$

   其中 $D$ 是状态权重的对角矩阵，$P$ 是被评估策略的转移矩阵，它的每一行都把全部概率放在状态 7 上。
    1. 对 $D = I/7$ 计算 $A$ 的特征值。对实部最大的特征值 $\lambda$，把 $1 + \alpha\lambda$ 与一次 $20{,}000$ 轮扫描的运行后期 $\mathbf{w}$ 上确界范数的每轮增长因子作比较。
    1. 被评估的策略会移到状态 7 并留在那里，所以它的访问分布把全部权重放在状态 7 上。用这种加权重跑迭代。它收敛到哪些权重、哪些状态价值？这些价值与真实价值相比如何？
    1. 混合两种加权，$\mathbf{d} = (1 - p)\,\mathbf{1}/7 + p\,\mathbf{e}_7$，并用二分法求出使 $A$ 没有正实部特征值的最小 $p$，对 $\gamma \in \{0.9, 0.95, 0.99\}$ 各求一次。迭代所能容忍的离策略权重如何随折扣变化？
   :exlabel:`ex_dqn-baird-on-policy`

1. **终止，而非结束。** `train_dqn` 存储 `float(terminated)`，因此进入
   CartPole 500 步时限的那次转移仍然自举。考虑一个改为存储
   `float(terminated or truncated)` 的实现。
    1. 在贪心策略仍在几百步内失败时，这个改动影响哪些存储的转移？当每个回合都达到时限时，又影响哪些？
    1. 观测里没有时钟，所以网络无法把第 499 步的状态与第 50 步时一个相似的平衡状态区分开。用一个数 $q$ 来建模它在平衡状态上的估计：一个单状态任务，每一步都付奖励 1，并在 $H$ 步后截断。在有缺陷的掩码下，一个回合的 $H$ 个转移中有 $H - 1$ 个目标为 $1 + \gamma q$，最后一个目标为 $1$。证明平均更新的不动点是 $q = H / \big(H - \gamma (H - 1)\big)$，并在 $H = 500$、$\gamma = 0.99$ 处求值。:numref:`subsec_dqn-ablation` 的起始状态价值图把 $1/(1 - \gamma)$ 标为上限。把 $q$ 与已知剩余时间时 500 步回合起始状态的价值 $(1 - \gamma^{H})/(1 - \gamma)$ 作比较。两者中哪一个才是无时钟网络下这个有缺陷实现的上限？最终估计为 $94$ 说明了什么？
   :exlabel:`ex_dqn-terminated-not-done`

1. [code] **最大化偏差的闭式形式。** 设 $m$ 个动作的估计
   $X_1, \ldots, X_m$ 真值同为 $0$，且联合正态、各自的方差为 $\sigma^2$。
    1. 对 $m = 2$ 且估计相互独立，利用 $\max(x, y) = (x + y)/2 + |x - y|/2$ 证明 $\mathbb{E}[\max(X_1, X_2)] = \sigma/\sqrt{\pi}$。
    1. 一个网络的各输出共享它的隐藏层，所以它们的误差相关。对 $m = 2$，$X_1$ 与 $X_2$ 的相关系数为 $c$ 时，证明偏差变为 $\sigma \sqrt{(1 - c)/\pi}$。
    1. 在 Double DQN 中，目标网络评估在线网络所选的动作，两个网络的误差相关。把动作 $a$ 的评估估计建模为 $Y_a = \rho X_a + \sqrt{1 - \rho^2}\, Z_a$，其中 $Z_1, \ldots, Z_m$ 各自均值为零、方差为 $\sigma^2$，且与 $X_1, \ldots, X_m$ 独立，于是 $Y_a$ 的方差为 $\sigma^2$，与 $X_a$ 的相关系数为 $\rho$。证明 $Y_{\mathrm{argmax}_a X_a}$ 的偏差为 $\rho\, \mathbb{E}[\max_a X_a]$。
    1. 修改 :numref:`subsec_dqn-max-bias` 的模拟来检验 (a)、(c) 两部分：改用两个动作，并把第二份估计抽为 `rho * est + np.sqrt(1 - rho**2) * noise`，其中 `noise` 为新的标准正态样本，对 $\rho \in \{0, 0.5, 0.9\}$ 各做一次。
   :exlabel:`ex_dqn-max-bias-closed-form`

1. [code] **回放重用与缓冲区容量。** ● 一旦缓冲区持有
   `warmup` 个转移，`train_dqn` 每 `train_freq`
   $= 2$ 个环境步就在 `batch_size` $= 128$ 个均匀采样的转移上做一个梯度步。采用默认容量时，没有转移被逐出。
    1. 证明在步 $t_0 \geq 1000$ 存入的转移，在整个运行中期望被抽取约 $64 \ln(50{,}000/t_0)$ 次，并对 $t_0 \in \{1000, 25{,}000, 49{,}000\}$ 求值。训练中哪个阶段的数据在更新中占主导？
    1. 容量为 500 个转移时，一个转移在它留在满缓冲区期间期望被抽取多少次？与 (a) 比较。
    1. 把 `buffer_size` 分别设为 $500$ 与 $5000$，并对较小的容量把 `warmup` 降到 500，因为 `train_dqn` 要等到缓冲区持有 `warmup` 个转移。为每种容量训练一个种子，把回报曲线与起始状态价值轨迹同默认运行比较。损害出现在训练的哪个阶段？
    1. 小缓冲区既让小批量内的转移彼此相关，也丢弃旧状态。为分离这两种效应，保留默认容量，把 `ReplayBuffer.sample` 改为从均匀抽取的起始下标返回 `batch_size` 个相继的转移。把这次运行与容量 500 的运行比较。(c) 中的损害由这两种效应中的哪一种造成？
   :exlabel:`ex_dqn-shrink-buffer`

1. [code] **同步周期。** ● `train_dqn` 每 `sync_every` $= 250$ 个环境步
   把在线权重拷贝进目标网络，即每 125 个梯度步一次。
    1. :numref:`subsec_dqn-ablation` 把 $n$ 次同步之后的价值上界约束为 $(1 - \gamma^n)/(1 - \gamma)$。对 `sync_every` $\in \{10, 50, 250, 1000, 5000\}$，在预算结束时求出这个界，只计入第一个梯度步之后的同步。
    1. 用这五个值重跑 DQN 那一组，每个两个种子，记录预算结束后的贪心评估与起始状态价值轨迹。这一串取值的哪一端表现得像没有目标网络的运行？(a) 的界在哪一端限制了运行所能达到的水平？
    1. 这个界假设每个价值都从零开始，且在线网络在两次同步之间精确拟合其目标。取 `sync_every` $= 250$，记录一个种子前 40 次同步每次之前一刻的 $\max_a Q_w(s_0, a)$，并把它与界画在一起。运行首次在哪里越过这个界？越界违反了两个假设中的哪一个？
   :exlabel:`ex_dqn-sync-period`

1. **来自回放的 n 步目标。** ● DQN 的若干后继方法把一步目标 :eqref:`eq_dqn_target` 换成 $n$ 步目标，即 :numref:`sec_actorcritic` 的 $n$ 步回报，末尾带一个最大值，

   $$y^{(n)}_t = \sum_{i=0}^{n-1} \gamma^i r_{t+i} + \gamma^n \max_{a'} Q_{w^-}(s_{t+n}, a'),$$

   这里写的是越过第 $t + n$ 步仍在继续的回合。
    1. `ReplayBuffer.sample` 返回孤立的转移。缓冲区必须存储什么、`sample` 必须如何选取下标，才能构造出 $y^{(n)}_t$？
    1. 对在第 $t + j$ 步终止、且 $j < n$ 的回合写出 $y^{(n)}_t$。若该回合改为在第 $t + j$ 步被截断，它如何变化？
    1. 动作 $a_{t+1}, \ldots, a_{t+n-1}$ 由一个更旧网络的 $\epsilon$ 贪心行为策略选出。对 $n = 2$ 且 $Q_{w^-} = Q^*$，写出 $\mathbb{E}[y^{(2)}_t \mid s_t, a_t]$，并证明只有当 $a_{t+1}$ 以概率一为 $Q^*$ 的贪心动作时，它才等于 $Q^*$ 的一步目标。$n$ 步目标估计的是哪个策略的价值？
    1. :numref:`sec_actorcritic` 的 $n$ 步回报并没有引出 (c) 中的问题。为什么？
   :exlabel:`ex_dqn-nstep-replay`

1. [code] **带目标网络的 Baird。** ●● DQN 从权重的冻结副本计算自举。在
   :numref:`subsec_dqn-deadly-triad` 的 Baird 反例计算中，用副本 `w_target`
   把 `delta` 算作 `gamma * (Phi @ w_target)[6] - Phi @ w`，并每 $k$ 轮扫描设置一次
   `w_target = w.copy()`。
    1. 对 $k \in \{1, 10, 30, 100, 300, 1000\}$ 各跑 $100{,}000$ 轮扫描，同时画出 $\mathbf{w}$ 的上确界范数与最大价值误差 $\max_i |(\Phi \mathbf{w})_i|$。对哪些 $k$ 迭代收敛？它的速度如何依赖 $k$？为什么在价值趋零之处 $\mathbf{w}$ 的上确界范数不趋近零？
    1. 证明 `Phi` 的七行线性无关，因此每个目标值向量都能被某个 $\mathbf{w}$ 精确表示。由此推出：若两次同步之间的回归被精确求解，则在任何正的状态加权下，每次同步都把价值 $\mathbf{v}$ 映射为 $\gamma P \mathbf{v}$。用这一点解释 (a) 的两端。
    1. 在 Tsitsiklis 与 Van Roy 的反例中，两个非终止状态的价值为 $w$ 与 $2w$（只有一个权重 $w$），且所有奖励为零。第一个状态移到第二个，第二个以概率 $1 - \xi$ 留在原地，否则终止。把两个状态等权重。证明：对冻结权重 $w_k$ 的目标做精确最小二乘回归得到 $w_{k+1} = \gamma (6 - 4\xi)\, w_k / 5$，并且在同一 $\gamma$ 与 $\xi$ 的条件下，没有目标网络的半梯度迭代发散。
    1. 两个例子都含有三要素的全部三种成分。函数类的哪个性质把目标网络能修补的例子与它修补不了的例子区分开？

    *改编自 Richard S. Sutton 与 Andrew G. Barto，
    [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf)，
    例 11.1。*
   :exlabel:`ex_dqn-baird-target-network`

1. [extended] **用 LayerNorm 取代目标网络。** ●●
   :citet:`Gallici.Fellows.Ellis.ea.2025` 证明，一个足够宽、带 LayerNorm 的
   Q 网络，在对其末层权重施加 $\ell_2$ 惩罚的情况下训练，就能满足无目标网络的
   时序差分学习的稳定性条件，即使在离策略数据上也是如此。在他们的实验中，
   除 Baird 反例外，LayerNorm 单独就足够。
    1. 在 `make_qnet` 的每个隐藏线性层之后、ReLU 之前插入一个 LayerNorm，用三个种子重跑没有目标网络的那一组。把起始状态价值轨迹与贪心评估同 :numref:`subsec_dqn-ablation` 的两组比较。
    1. 把同样的层加到保留目标网络的 DQN 那一组。LayerNorm 在那里改变了什么？
    1. 若 (a) 中有种子仍然发散，对最后一个线性层的权重加上 $\ell_2$ 惩罚，并找出能防止发散的最小系数。系数过大时对学到的价值有什么影响？
    1. 该定理针对足够宽的网络与带正则化的更新。你的实验满足它的哪些假设？(a) 到 (c) 的哪些结果会与该论文的主张矛盾，哪些只是落在其适用范围之外？
   :exlabel:`ex_dqn-layernorm`

[Discussions](https://d2l.discourse.group/t/36804)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §15.4]{.kicker}

深度 Q 网络、回放缓冲区与 Double DQN<br>**致命三要素 · Baird 反例 · 经验回放 · 目标网络 · 最大化偏差 · Double DQN**
:::
:::

::: {.slide title="为什么朴素的神经 Q-learning 会冲过 10^8"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **失控的反馈回路：** 在 CartPole 上（$\gamma = 0.99$ 时 $V^\infty = 100$），把 $Q_w(s, a)$ 直接回归到 $1 + \gamma \max_{a'} Q_w(s', a')$ 会通过共享权重抬高 $Q_w(s', \cdot)$，使预测冲过 **$10^8$**，而贪心回报崩到 $\sim 9$。
- **DQN 的突破（Mnih 等，2015）：** 经验回放与冻结的目标网络 $Q_{w^-}$ 稳定了离策略的价值学习。
:::

::: {.col .fig .big}
@fig:ch15-drl-naive-q-explosion
:::
:::
:::

::: {.slide title="为什么半梯度回溯与最小二乘相冲突"}
[不稳定的来源]{.kicker}

::: {.cols .vc}
::: {.col}
$$y = r + \gamma\, \big(1 - \mathbf{1}(s' \textrm{ terminal})\big) \max_{a'} Q_w(s', a')$$

- **移动的目标：** 半梯度步在更新 $w$ 时把 $y$ 固定住，因此它们不是在任何固定损失上的梯度下降。
- **范数失配：** Bellman 回溯在上确界范数 $\|\cdot\|_\infty$ 下收缩，而神经回归在一个按访问加权的 $L_2(d)$ 范数下投影，该范数可能放大 $\|\cdot\|_\infty$。
:::

::: {.col .fig}
@fig:ch15-drl-norm-mismatch
:::
:::
:::

::: {.slide title="致命三要素与 Baird 反例"}
[基础理论]{.kicker}

::: {.cols .vc}
::: {.col}
- **致命三要素（Sutton & Barto，2018）：** 当**函数近似**、**自举**与**离策略数据**同时出现时，就会产生不稳定。
- **Baird 的七状态反例（1995）：** 线性价值函数 $v = \Phi \mathbf{w}$（8 个权重、7 个状态），处处奖励为零（$V^* = \mathbf{0}$，可被 $\mathbf{w} = \mathbf{0}$ 精确表示），并使用精确的期望更新（零噪声）。
- 在评估一个总是跳到状态 7 的策略时，采用均匀的离策略状态加权，$\|\mathbf{w}\|_\infty$ 会指数式发散，从 $10 \to 335$。
:::

::: {.col .fig}
@!dqn-the-deadly-triad
:::
:::
:::

::: {.slide title="各算法在致命三要素中的位置"}
[算法分类]{.kicker}

::: {.cols .vc}
::: {.col}
- **任意两种成分都可以收敛：**
  - *自举 + 离策略（无网络）：* **表格型 Q-learning** 通过 $\|\cdot\|_\infty$ 收缩收敛。
  - *函数近似 + 自举（在策略）：* **线性 TD($0$) / 演员-评论家** 在被评估策略的稳态分布下收敛（Tsitsiklis 与 Van Roy，1997）。
  - *函数近似 + 离策略（不自举）：* **行为克隆** 就是针对固定目标的普通监督学习。
- **中心交集：** DQN 与离线强化学习把三者合在一起，需要架构上的稳定化。
:::

::: {.col .fig}
![](../img/mdl-rl-deadly-triad.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="两个架构装置：回放与目标网络"}
[DQN 架构]{.kicker}

::: {.cols .vc}
::: {.col}
- **装置 1——经验回放缓冲区：** 把转移 $(s, a, r, s', \textrm{term})$ 存进环形缓冲，并均匀采样小批量，打破时序相关性，让每个转移被重用几十次。
- **装置 2——冻结的目标网络（$Q_{w^-}$）：** 从权重的冻结副本计算自举 $\max_{a'} Q_{w^-}(s', a')$，该副本每 $C = 250$ 个环境步才同步一次，使目标在 $125$ 个梯度步内保持不动。
:::

::: {.col .fig}
![](../img/mdl-rl-dqn-dataflow.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="经验回放：预分配的环形缓冲区" layout="tight"}
[回放机制]{.kicker}

::: {.cols .vc}
::: {.col}
- **环形缓冲区（$200{,}000$ 个槽）：** 在 `ptr = (ptr + 1) % cap` 处覆盖最旧的转移，并采样 $128$ 个互不相关的 1 步片段组成均匀小批量。

:::

::: {.col .fig}
@fig:ch15-drl-ring-buffer
:::
:::
:::

::: {.slide title="经验回放：预分配的环形缓冲区（代码）" layout="tight"}
[回放机制]{.kicker}

@dqn-replay-and-the-off-policy-licence

:::

::: {.slide title="带裁剪 Huber 损失的目标网络回归"}
[更新实现]{.kicker}

在两次同步之间（每 $C = 250$ 步），$Q_w$ 求解一个平稳的 Huber 回归，梯度范数裁剪在 `10.0`：

@dqn-the-target-network-1
:::

::: {.slide title="CartPole 上的 DQN 训练循环" layout="tight"}
[训练循环]{.kicker}

经过 $1{,}000$ 步的预热后，`train_dqn` 以 $\epsilon$ 贪心方式行动（$\epsilon: 1.0 \to 0.05$，用时 $10\text{k}$ 步），每 `train_freq = 2` 步更新一次，并每 `sync_every = 250` 步同步 $w^- \leftarrow w$（`use_target=False` 时每一步都同步）：

@-dqn-the-training-loop-1[1-6]
:::

::: {.slide title="CartPole 上的 DQN 训练循环（续）" layout="tight"}
[训练循环]{.kicker}

每个环境步先行动、存储转移，然后按各自的日程训练与同步：

@dqn-the-training-loop-1[7-]

::: {.d2l-note .rule}
始终存储 `float(terminated)`，绝不要存 `terminated or truncated`，这样到达 CartPole 500 步时限的回合仍会自举其延续价值。
:::
:::

::: {.slide title="消融：有目标同步与无目标同步时的行为回报"}
[目标网络消融]{.kicker}

::: {.cols .vc}
::: {.col}
- 冻结目标网络每 $250$ 步刷新一次（**DQN**）时，每个种子都从随机策略的回报（$\sim 20$）攀升到数百步（此时 $\epsilon = 0.05$ 的探索仍让 $20$ 个动作中有 $1$ 个随机）。
- **没有目标网络**（`use_target=False`，每步之后都同步）时，策略在每个种子上都崩溃到 $\sim 9$ 步，并且再也恢复不了。
:::

::: {.col .fig}
@!dqn-the-ablation-2
:::
:::
:::

::: {.slide title="界定跨越目标同步的价值传播"}
[目标网络为何有效]{.kicker}

::: {.cols .vc}
::: {.col}
- 没有目标网络时，共享权重在抬高 $Q_w(s, a)$ 的同时抬高 $Q_w(s', \cdot)$，使 $\max_a Q_w(s_0, a) > 10^8$。
- **同步界：** 若价值从 $0$ 开始，且两次同步之间精确拟合目标，则在 $r=1$ 的情况下，$n$ 次同步后没有价值能超过：
  $$Q \le \sum_{k=0}^{n-1} \gamma^k = \frac{1 - \gamma^n}{1 - \gamma}$$
- 在 $50{,}000$ 步上（预热后 $n \approx 196$ 次同步），这个界为 $\approx 86$；神经网络的泛化把 $\max_a Q_w(s_0, a)$ 抬到这条曲线略上方，趋向真正的上限 $100$。
:::

::: {.col .fig}
@!dqn-the-ablation-5
:::
:::
:::

::: {.slide title="在固定步数预算上的周期性贪心评估"}
[策略评估]{.kicker}

训练回报曲线把探索性的 $\epsilon$ 贪心动作与策略改进混在一起。在固定的 $5{,}000$ 步里程碑上对确定性的**贪心策略**（$\operatorname{argmax}_a Q_w(s, a)$）评估 10 个回合，能得到一条无偏的进展轨迹：

@!dqn-the-ablation-3

- **DQN 的进展：** 前 $30{,}000$ 步贪心回报在 $50$–$250$ 附近，随后多数种子在 $35{,}000$ 到 $45{,}000$ 步之间达到 $500$ 步的上限（不过有些种子会暂时回落）。
- **没有目标网络：** 在整整 $50{,}000$ 步的运行中，任何评估检查点的步数都从未超过 $\sim 10$。
:::

::: {.slide title="用实际回报审计价值估计"}
[价值校准]{.kicker}

贪心回报高说明 *argmax 排序* 好，并不说明 *价值预测* 准确。按照 van Hasselt、Guez 与 Silver（2016），`audit` 把 $\max_a Q_w(s_0, a)$ 与策略实际的 500 步折现回报（上限 $(1 - 0.99^{500})/0.01 \approx 99.3$）作比较：

@!dqn-the-ablation-4

- 在解决了的种子上，$Q_w(s_0, a)$ 与 $99.3$ 相差 $\sim 8$ 点以内；在失败的种子上（策略早早掉杆），网络常常把自己的折现回报**高估** $20+$ 点。
:::

::: {.slide title="最大化偏差：为什么取最大值会高估"}
[高估偏差]{.kicker}

::: {.cols .vc}
::: {.col}
- 由 Jensen 不等式，带噪估计的最大值向上偏：$\mathbb{E}[\max_a \hat{Q}(s', a)] \ge \max_a \mathbb{E}[\hat{Q}(s', a)]$（Thrun & Schwartz，1993）。
- 对 $m = 4$ 个真值为 $0$ 的动作、加上独立的 $\mathcal{N}(0, 1)$ 噪声，单估计器 $\max_a \hat{Q}(a)$ 的平均值为 **$+1.03$**。
- **双估计器（van Hasselt，2010）：** 用一组估计选出 $a^\star = \operatorname{argmax}_a \hat{Q}^{(1)}(a)$，再用独立的第二组估计评估 $\hat{Q}^{(2)}(a^\star)$，对任意动作数 $m$ 其期望都是 **$0.000$**。
:::

::: {.col .fig}
![](../img/mdl-rl-max-bias.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="Double DQN：把选择与评估解耦"}
[Double DQN：双估计器]{.kicker}

::: {.cols .vc}
::: {.col}
$$y^{\textrm{DDQN}} = r + \gamma\,(1 - \textrm{term})\, Q_{w^-}\Big(s',\ \underset{a'}{\operatorname{argmax}}\, Q_w(s', a')\Big)$$

- **解耦的选择与评估（van Hasselt 等，2016）：** 复用在线网络 $Q_w$ 来*选择* $a^\star$，用目标网络 $Q_{w^-}$ 来*评估*它。

@dqn-double-dqn-in-three-lines-1
:::

::: {.col .fig}
@fig:ch15-drl-double-dqn-split
:::
:::
:::

::: {.slide title="用 18 个重复动作暴露高估"}
[18 动作审计]{.kicker}

把 CartPole 的 2 个推力各提供 $9$ 份（`copies=9`，共 18 个动作——正是 Atari 动作集的大小），既不改 $Q^*$，也不改上限 $V^\infty = 100$，却迫使 $\max_{a'}$ 从 $9$ 个带噪的动作头中挑出最幸运的那个：

@!dqn-double-dqn-in-three-lines-3

- 有 18 个动作时，**标准 DQN 在每个种子上都收在不可能的上限 $100$ 之上 $10$ 到 $30$ 点**，而 **Double DQN** 把估计拉低 $10$–$25$ 点，保持在 $100$ 附近。
:::

::: {.slide title="Double DQN 让 18 动作的估计贴近上限"}
[价值轨迹比较]{.kicker}

::: {.cols .vc}
::: {.col}
- 跟踪 18 动作 CartPole 任务训练中 $\max_a Q_w(s_0, a)$ 的变化，可以看到标准 DQN 在 $40{,}000$ 步之前就越过理论上的上限 $100$，并随着最大化偏差通过自举回流而继续攀升。
- Double DQN 解耦后的目标让价值轨迹保持在真正的持续任务上限 $100$ 附近。
:::

::: {.col .fig}
@!dqn-duplicated-actions-1
:::
:::
:::

::: {.slide title="概念检查：三要素、同步频率与词元空间"}
[检查你的理解]{.kicker}

逐一推演这三个设计问题：

1. **识别三要素：** 下列方法分别缺少致命三要素中的哪种成分？(a) 表格型 Q-learning；(b) 带神经网络的在策略 REINFORCE；(c) 行为克隆。
2. **放慢同步周期：** 在 $50{,}000$ 步的预算上（$1{,}000$ 步预热），把 `sync_every` 从 $C = 250$ 增到 $C = 1{,}000$，在 $\gamma = 0.99$ 下经过 $n = 49$ 次同步后，$Q(s_0, a)$ 的理论上界 $(1 - \gamma^n)/(1 - \gamma)$ 是多少？
3. **面向 LLM 的 Q-learning：** 为什么我们不在语言模型 $m = 10^5$ 个词元的词表上训练标准 DQN？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. (a) 没有**函数近似**；(b) 没有**自举**，也没有**离策略数据**；(c) 没有**自举**。
2. $n = 49$ 次同步时，$(1 - 0.99^{49}) / 0.01 \approx \mathbf{38.9}$——目标同步过慢会让回归更稳定，却让价值传播挨饿。
3. $m = 10^5$ 个单位方差噪声变量的期望最大值 $\approx \mathbf{4.4\sigma}$（受 $\sqrt{2 \ln 10^5} \approx 4.8\sigma$ 约束，而且 $Q_{w^-}$ 与 $Q_w$ 仍高度相关），在 $10^5$ 个头上造成巨大的最大化偏差。
:::
:::

::: {.slide title="小结：稳定离策略的深度价值学习"}
[关键要点]{.kicker}

| 组件 / 变体 | 机制 | 防止的失效模式 | 代价 / 权衡 |
| :--- | :--- | :--- | :--- |
| **经验回放** | 从环形缓冲区均匀采样小批量 | 时序相关性与灾难性遗忘 | 需要离策略目标；使用 1 步片段 |
| **目标网络（$Q_{w^-}$）** | 每 $C = 250$ 步同步一次的冻结副本 | 失控的反馈回路（$Q(s_0) > 10^8$） | 每次同步把奖励 $1$ 向前传播一个时间步 |
| **终止掩码** | 在 `terminated` 上屏蔽自举，而非 `truncated` | 错误地教网络认为活到第 500 步价值为 $0$ | 学到持续价值 $V^\infty = 1/(1-\gamma) = 100$ |
| **Double DQN** | $Q_{w^-}(s', \operatorname{argmax}_{a'} Q_w(s', a'))$ | 跨多个动作的向上最大化偏差 | 每次更新多 $1$ 次在线前向 |
:::
