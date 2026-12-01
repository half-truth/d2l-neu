# 强化学习中的函数近似
:label:`sec_deeprl`

除了 :numref:`sec_optimal_control` 中那些从已知运动方程出发的规划器之外，我们迄今学到的每个量都住在一条表里：湖面的格子有十六行，验证器任务的每个提示占一行。现在设想一辆小车，它要平衡铰接在车顶上的一根杆。它的状态是四个实数——小车的位置与速度、杆的角度与角速度——而在上千个回合中，智能体绝不会两次看到同样的四个数。为这类状态建表，意味着每访问一次就要新增一行，而一次访问学到的东西对下一次毫无用处。我们想要一个函数，让相近的状态给出相近的值，这样智能体在杆以某个速度向左倾斜时学到的东西，就能沿用到它以略有不同的速度向左倾斜的那一刻。

这个问题和这一领域一样古老。Bellman 把表随状态变量数目而增长的现象称为*维数灾难* :cite:`BellmanDPBook`；1959 年，Arthur Samuel 的跳棋程序就已经用特征的加权和对棋盘局面打分，而不是查表 :cite:`Samuel.1959`。用参数化函数取代表，称为*函数近似*。以神经网络作为该函数，它把强化学习带到了西洋双陆棋 :cite:`Tesauro.1995`、Atari 游戏 :cite:`mnih2015human` 和围棋 :cite:`Silver.Huang.Maddison.ea.2016`。

对策略梯度来说，这一步很短，因为 :numref:`sec_policygradient` 与 :numref:`sec_baselines` 的推导没有用到表。REINFORCE 只需要得分 $\nabla_\theta \log \pi_\theta(a \mid s)$，网络提供它和提供一行表一样容易。变化在于，现在一次更新会移动每个状态上的估计。这种共享让连续状态上的学习成为可能，也带来了一种新的出错方式。我们在两个小型控制任务上迈出这一步——带杆的小车，以及由连续力矩驱动的单摆——测量一次更新能扩散多远，最后说明由此得到的智能体仍有哪些做不到的事。

```{.python .input #deep-rl-setup}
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

```{.python .input #deep-rl-from-tables-to-networks}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #deep-rl-from-tables-to-networks}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #deep-rl-function-approximation-in-reinforcement-learning-1}
%%tab pytorch, jax
import gymnasium as gym
```

## 用网络取代表

前几节的表在两个地方变成网络：策略，以及曾作为基线的价值估计。在写这两个网络之前，我们先以一种网络可以扩展的形式来看一张表。

### 把表看作独热状态上的线性网络

:numref:`sec_imitation` 的 `Policy.tabular` 把偏好存进一张 $16 \times 4$ 的嵌入表 $\theta$，状态 $s$ 处的偏好就是该表的第 $s$ 行。第 $s$ 行等于 $\theta^\top \mathbf{e}_s$，其中 $\mathbf{e}_s$ 是状态 $s$ 的独热向量。因此，一张表就是输入特征固定为独热向量的线性网络。针对连续状态的经典对策具有同样的形式：把状态空间切成一个个盒子，令 $\mathbf{e}_s$ 为包含 $s$ 的那个盒子的独热向量。下文带杆小车的一个早期学习控制器用了 162 个这样的盒子，那是一份手工设计的分区 :cite:`Barto.Sutton.Anderson.1983`。带一个隐藏层的网络保持这一形式，并把固定特征换成学到的特征：偏好变为 $\mathbf{W}_2 \tanh(\mathbf{W}_1 \mathbf{s} + \mathbf{b}_1) + \mathbf{b}_2$，其中 $\mathbf{s}$ 现在就是实值观测向量本身。

两种形式的区别在于一次更新做了什么。取参数为 $w$ 的价值估计 $\hat{V}_w$，对 $\frac{1}{2}\big(y - \hat{V}_w(s_0)\big)^2$ 做一步大小为 $\eta_V$ 的梯度步，它把单个状态 $s_0$ 处的估计朝目标 $y$ 移动。在 $\eta_V$ 的一阶近似下，任意状态 $s$ 处的估计变化为

$$\Delta \hat{V}(s) = \eta_V \big(y - \hat{V}(s_0)\big)\, k(s, s_0), \qquad k(s, s_0) = \nabla_w \hat{V}(s)^\top \nabla_w \hat{V}(s_0).$$
:eqlabel:`eq_deeprl_kernel`

于是 $s$ 处的变化，就是 $s_0$ 处所请求的变化乘以两个状态的梯度重叠程度。对表而言，$\nabla_w \hat{V}(s) = \mathbf{e}_s$，所以 $s = s_0$ 时 $k(s, s_0)$ 为 $1$，否则为 $0$：在一个状态上的梯度步不会改动任何其他表项。（`Policy` 的默认优化器 Adam 仍可能借助存储的动量，移动在当前批中梯度为零的表项，所以这个结论针对的是梯度，而不是每一次优化器步。）对网络而言，$k$ 是两个状态的平滑函数，即网络的*切线核*（tangent kernel）:cite:`Jacot.Gabriel.Hongler.2018`。此时在 $s_0$ 处的一步会连带移动相近状态上的估计。练习 :exref:`ex_deep-rl-tangent-kernel` 推导了 :eqref:`eq_deeprl_kernel`，而 :numref:`subsec_deeprl_coupling` 测量了我们所训练网络的 $k$ 的形状。

### 策略网络与价值网络

:numref:`sec_imitation` 的 `Policy` 容器持有一个策略网络及其优化器。在 :numref:`sec_baselines` 中，学到的基线是一张独立的 NumPy 表：每处理完一批，它就把 $\hat{V}(s_t)$ 朝每个被访问状态上观测到的剩余回报 $\hat{G}_t$ 移动一步 $\eta_V$。这里基线也变成网络，并搬进容器。`ActorCritic` 继承 `Policy`，并增加一个价值模块 `value` 及其自带的 Adam 优化器 `opt_v`。`V` 以框架数组的形式返回值，也就是损失函数可以求导的形式；`value_np` 接受并返回 NumPy 数组，与 `Policy` 的边界方法一致。这个名字指的就是这两个部分：策略常被称为*演员*（actor），价值估计则称为*评论家*（critic）。它的 `tabular` 构造函数把二者都构建为零初始化的表，从而一张表可以代替任一网络，正如本节末尾的测量所示：

```{.python .input #deep-rl-replacing-the-table-with-a-network-1}
%%tab pytorch
class ActorCritic(d2l.Policy):  #@save
    """A policy and a value function, each with its own optimizer."""
    def __init__(self, policy, value, lr=1e-2):
        super().__init__(policy, lr)
        self.value = value
        self.opt_v = torch.optim.Adam(value.parameters(), lr=lr)

    def V(self, obs):
        """V(s) for a batch of states, as a tensor."""
        return self.value(obs).squeeze(-1)

    def value_np(self, obs):
        """V(s) for a numpy batch of states, as numpy."""
        with torch.inference_mode():
            return self.V(torch.as_tensor(obs)).numpy()

    @classmethod
    def tabular(cls, num_states, num_actions, lr=0.1, seed=None):
        """Preference and value tables: two zero-initialized embeddings."""
        with d2l.seeded(seed):
            policy, value = (nn.Embedding(num_states, num_actions),
                             nn.Embedding(num_states, 1))
        nn.init.zeros_(policy.weight), nn.init.zeros_(value.weight)
        return cls(policy, value, lr)
```

```{.python .input #deep-rl-replacing-the-table-with-a-network-1}
%%tab jax
class ActorCritic(d2l.Policy):  #@save
    """A policy and a value function, each with its own optimizer."""
    def __init__(self, policy, value, lr=1e-2):
        super().__init__(policy, lr)
        self.value = value
        self.opt_v = nnx.Optimizer(value, d2l.shared_adam(lr), wrt=nnx.Param)

    def V(self, obs, value=None):
        """V(s) for a batch of states; `value` plays the part of `policy`
        in log_prob, for the update that differentiates it."""
        value = self.value if value is None else value
        return value(obs).squeeze(-1)

    def value_np(self, obs):
        """V(s) for a numpy batch of states, as numpy, through a forward
        pass on the batch padded to a bucket length."""
        obs_p, _ = d2l.padded(obs)
        return d2l.forward_np(self.value, obs_p)[:len(obs), 0]

    @classmethod
    def tabular(cls, num_states, num_actions, lr=0.1, seed=None):
        """Preference and value tables: two zero-initialized embeddings."""
        rngs = nnx.Rngs(d2l.get_key() if seed is None else seed)
        zeros = nnx.initializers.zeros_init()
        return cls(d2l.Embed(num_states, num_actions,
                             embedding_init=zeros, rngs=rngs),
                   d2l.Embed(num_states, 1, embedding_init=zeros, rngs=rngs),
                   lr)
```

构造函数 `mlp` 提供网络而非表，二者都由 `tanh_mlp` 构建：一个接收 `obs_dim` 个输入、为每个动作给出一项偏好的策略网络，以及一个形状相同、只有一个输出的价值网络。两者都含一个 64 单元的隐藏层——对这么小的任务来说这是常见的宽度——并使用 tanh 激活，一项针对在策略方法的大型研究发现它对策略网络效果最好 :cite:`Andrychowicz.Raichuk.Stanczyk.ea.2021`。:numref:`sec_policygradient` 的 softmax，$\pi_\theta(a \mid s) \propto \exp(\textrm{preference}_a)$，作用于网络输出，一如它曾经作用于表行。得分现在包含了隐藏层，自动微分会补上多出来的链式法则：

```{.python .input #deep-rl-the-swap-as-a-three-line-diff-1}
%%tab pytorch
def tanh_mlp(in_dim, hidden, out_dim):  #@save
    """A network with one tanh hidden layer."""
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.Tanh(),
                         nn.Linear(hidden, out_dim))

@d2l.add_to_class(ActorCritic)  #@save
@classmethod
def mlp(cls, obs_dim, num_actions, hidden=64, lr=1e-2, seed=None):
    """The same container with the tables replaced by one-hidden-layer nets."""
    with d2l.seeded(seed):
        policy, value = (tanh_mlp(obs_dim, hidden, num_actions),
                         tanh_mlp(obs_dim, hidden, 1))
    return cls(policy, value, lr)
```

```{.python .input #deep-rl-the-swap-as-a-three-line-diff-1}
%%tab jax
def tanh_mlp(in_dim, hidden, out_dim, *, rngs):  #@save
    """A network with one tanh hidden layer."""
    return nnx.Sequential(d2l.Linear(in_dim, hidden, rngs=rngs), jnp.tanh,
                          d2l.Linear(hidden, out_dim, rngs=rngs))

@d2l.add_to_class(ActorCritic)  #@save
@classmethod
def mlp(cls, obs_dim, num_actions, hidden=64, lr=1e-2, seed=None):
    """The same container with the tables replaced by one-hidden-layer nets."""
    rngs = nnx.Rngs(d2l.get_key() if seed is None else seed)
    return cls(tanh_mlp(obs_dim, hidden, num_actions, rngs=rngs),
               tanh_mlp(obs_dim, hidden, 1, rngs=rngs), lr)
```

:begin_tab:`jax`
这些层是 `d2l.Linear`（:numref:`sec_multihead-attention`），即一个 `nnx.Linear`，其权重和偏置对 $n_\textrm{in}$ 个输入从 $[-1/\sqrt{n_\textrm{in}}, 1/\sqrt{n_\textrm{in}}]$ 中均匀抽取。Flax 的默认设置抽取 lecun-normal 权重，其离散程度约大 1.7 倍，并把偏置设为零。本章和下一章的每个网络都用均匀初始化，因为它训练这些小型网络更可靠。在 :numref:`sec_dqn` 的 DQN 中，每种初始化各跑 50 个种子，它在大约三分之二的运行中解决 CartPole，而 Flax 默认设置只有约四分之一。
:end_tab:

### 价值回归

对表而言，学到的基线的更新只把一项朝一个观测到的目标移动。对网络而言，对应的做法是回归：对整个批的目标与 $\hat{V}(s_t)$ 之间的均方误差做优化器步。`fit_value` 在上文 `ActorCritic` 的价值网络 `ac.value` 上，朝一个固定目标向量做 `num_steps` 步这样的更新。

基线每批需要走多少步？下文两个任务的目标都是量级约 $100$ 的折扣回报，而一步 Adam 大致把每个参数移动一个学习率的量，即 $0.01$。若每批只走一步，基线会落后于它的目标。在下面的单摆任务上，基线所解释的目标方差比例 $1 - \textrm{Var}(\hat{G} - \hat{V}) / \textrm{Var}(\hat{G})$，在大多数种子的一次运行结束时只爬到 $0.4$ 到 $0.8$ 之间，有些种子还更低。权重 $\hat{G}_t - \hat{V}(s_t)$ 剩下的部分本可被一个好的基线消除，如今却是噪声。每批四十步把这个比例提高到约 $0.99$，下文的训练循环用的正是四十步。

```{.python .input #deep-rl-the-swap-as-a-three-line-diff-2}
%%tab pytorch
def fit_value(ac, obs, target, num_steps=1):  #@save
    """Regress the value head on a fixed target: eq_value_baseline for nets."""
    obs, target = torch.as_tensor(obs), torch.as_tensor(target)
    for _ in range(num_steps):
        loss = ((ac.V(obs) - target) ** 2).mean()
        ac.opt_v.zero_grad()
        loss.backward()
        ac.opt_v.step()
    return loss.item()
```

```{.python .input #deep-rl-the-swap-as-a-three-line-diff-2}
%%tab jax
@nnx.jit  #@save
def _value_pass(ac, obs, target, mask):
    """One step on the mean squared error of V over the real rows."""
    loss, grads = nnx.value_and_grad(lambda value: (
        mask * (ac.V(obs, value) - target) ** 2).sum() / mask.sum())(ac.value)
    ac.opt_v.update(ac.value, grads)
    return loss

def fit_value(ac, obs, target, num_steps=1):  #@save
    """Regress the value head on a fixed target: eq_value_baseline for nets.
    The batch is padded to a bucket length, so the compiled pass is reused."""
    batch = d2l.padded(obs, np.float32(target))
    for _ in range(num_steps):
        loss = _value_pass(ac, *batch)
    return float(loss)
```

:begin_tab:`jax`
`value_np` 通过 `d2l.forward_np` 运行价值网络，`fit_value` 则像 `policy_step` 那样，对用 `d2l.padded` 填充到桶长度的批运行其编译后的 `_value_pass`；掩码把损失限制在真实行上。这些辅助函数位于 :numref:`sec_utils`。
:end_tab:

### 时间限制

本节的两个任务都用时钟结束回合：CartPole 在 500 步之后，单摆在 200 步之后。:numref:`sec_mdp` 已经指出后果：被时间限制截断的回合，其奖励之和不是它的回报，因为过程本会继续下去。剩余回报把这种截断当作回合结束。考虑一个一直平衡到限制的 CartPole 回合。临近截断时，它的剩余回报缩减到接近 $1$，而价值网络看到的不过是又一根平衡的杆，给出的预测和回合早期直立状态差不多。于是最后几步的权重 $\hat{G}_t - \hat{V}(s_t)$ 强烈为负，更新反而压低那些把杆保持竖立的动作。取 $\gamma = 0.99$、$T = 500$，并设价值网络预测 $1/(1-\gamma) = 100$，即永远平衡的价值。在 $t = 490$ 处，剩余回报为 $\hat{G}_t = (1 - 0.99^{10})/0.01 \approx 9.6$，权重约为 $-90$。练习 :exref:`ex_deep-rl-time-limit` 计算了整个回合上的这些权重。

这一修正把截断所遮挡的未来价值加回来 :cite:`Pardo.Tavakoli.Levdik.ea.2018`。它把限制当作训练上的便利，而不是任务的一部分；如果限制是任务的一部分，剩余时间就应当属于状态（:numref:`sec_mdp`）。设一个回合的步为 $t = 0, \ldots, T-1$，设 $s_T$ 为其最后一个动作到达的状态，并设 $\mathrm{term} \in \{0, 1\}$ 记录该状态是否终止。第 $t$ 步的目标变为

$$y_t = \hat{G}_t + (1 - \mathrm{term})\, \gamma^{T-t}\, \hat{V}(s_T).$$

对自然终止的回合，什么也不加。对被截断的回合，每一步都得到记录停止处那个状态的折扣价值，就好像回合从那里继续了下去。在上面的 $t = 490$ 处，修正加上 $0.99^{10} \cdot 100 \approx 90.4$，因此 $y_t \approx 100$，权重回到 $0$ 附近。:numref:`sec_policygradient` 的 `Batch` 已经记录了这一修正所需的一切：`next_obs` 存有每一步的 $s_{t+1}$，而 `term` 只记录自然终止、从不记录截断，这正是 :numref:`sec_mdp` 的规则。`truncation_bootstrap` 构造一个向量，除每个回合的最后一步外全为零，在最后一步上放置 $\gamma (1 - \mathrm{term}) \hat{V}(s_T)$，再对它运行 :numref:`sec_baselines` 中的反向扫描 $x_t + \gamma x_{t+1} + \gamma^2 x_{t+2} + \cdots$，该扫描以因子 $\gamma^{T-t}$ 把这个值带回更早的每一步：

```{.python .input #deep-rl-replacing-the-table-with-a-network-2}
%%tab pytorch, jax
@d2l.add_to_class(d2l.Batch)  #@save
def truncation_bootstrap(self, gamma, V):
    """gamma^(T-t) (1 - term_T) V(s_T) for every step t of each episode:
    the discounted value of the future that a time-limit cut did not see.
    V maps a batch of numpy states to numpy values."""
    tail = np.zeros_like(self.rew)
    last = self.ep_ends - 1
    tail[last] = gamma * (1 - self.term[last]) * V(self.next_obs[last])
    return self.backward_scan(tail, gamma)
```

## 在 CartPole 上的 REINFORCE

有了策略网络、价值网络和目标，我们把训练循环组装起来，在带杆的小车上运行。

### 训练循环

`train_reinforce` 是对任意策略对象使用学习基线的 REINFORCE：`make_agent(seed)` 构建智能体，`env_name` 给出环境名。每次更新用 `rollout` 收集八个回合，计算目标 $y_t$，用由 $y_t - \hat{V}(s_t)$ 算出的权重做一次策略步，然后用四十步回归把 $\hat{V}$ 拟合到目标上。除了网络之外，还有四处与 :numref:`sec_baselines` 的学习基线运行不同。优化器是每个 `Policy` 自带的 Adam，而不是普通 SGD。权重经过 `d2l.standardize`，减去批均值并除以批标准差。基线靠回归拟合，而不是逐项更新。被截断的回合会做自举。

在 Adam 下，把每个权重除以同一个正数几乎不改变所走的步，因为 Adam 本来就把每个坐标除以其自身尺度的滑动估计（练习 :exref:`ex_deep-rl-normalization-adam` 会说明这一点）。归一化仍然起两个作用。它的中心化充当第二个基线，由批自身算出。它的除法让权重的尺度在回报随训练增长时保持稳定，而 Adam 缓慢衰减的平均只能滞后地跟上这种漂移。

由此得到的更新并不是目标 $J(\theta)$ 的梯度。设批中有 $N$ 步、归一化后的权重为 $\tilde{w}_t$，策略步遵循

$$\hat{g} = \frac{1}{N} \sum_{t} \tilde{w}_t\, \nabla_\theta \log \pi_\theta(a_t \mid s_t), \qquad \tilde{w} = \mathrm{standardize}\big(y - \hat{V}(s)\big).$$

有四处使 $\hat{g}$ 不同于 $\nabla_\theta J$。因子 $\gamma^t$ 被丢掉了，所以较晚一步的得分与较早一步一样重要；这是 :numref:`sec_baselines` 的剩余回报估计量，它一般不是任何目标的梯度 :cite:`Nota.Thomas.2020`。被截断回合的目标 $y_t$ 含有 $\hat{V}(s_T)$，所以评论家在截断处的误差以偏差的形式进入权重。中心化使用的是批自身的均值，而它微弱地依赖于采样到的动作。除以 $N$ 与批标准差，是用每个批自身的数据对它重新缩放，之后 Adam 迈出的步长大致固定。没有任何随机近似定理直接适用于这一组合，因此循环有效的证据来自运行，而不是收敛性证明。

```{.python .input #deep-rl-the-swap-as-a-three-line-diff-3}
%%tab pytorch, jax
def train_reinforce(seed, make_agent, env_name, gamma=0.99, num_updates=60,
                    batch_episodes=8, value_steps=40):
    """REINFORCE with a learned baseline for the agent `make_agent` builds."""
    rng, env = np.random.default_rng(seed), gym.make(env_name)
    ac = make_agent(seed)
    env.reset(seed=seed)
    for _ in range(num_updates):
        batch = d2l.rollout(env, ac.act, batch_episodes, rng)
        G = (batch.reward_to_go(gamma)
             + batch.truncation_bootstrap(gamma, ac.value_np))   # time limits
        w = d2l.standardize(G - ac.value_np(batch.obs))
        L = d2l.policy_step(ac, batch.obs, batch.act, w)
        fit_value(ac, batch.obs, G, num_steps=value_steps)  # fit V-hat well
        yield float(batch.episode_returns().mean()), L
```

### CartPole

CartPole 是经典的平衡杆问题 :cite:`Barto.Sutton.Anderson.1983`。它的状态就是开头提到的四个数，它的两个动作推动小车向左或向右。杆保持竖立的每一步获得奖励 $1$。当杆倾斜得太多或小车驶离轨道时回合终止，并在 500 步后被截断，因此可能的最大回报是 500。与湖面上的运行相比，有三处设置改变：构造函数是 `ActorCritic.mlp(4, 2)` 而不是 `Policy.tabular(16, 4)`，环境是 `'CartPole-v1'`，折扣是 $0.99$，这把 :numref:`sec_mdp` 的有效视野 $1/(1-\gamma)$ 从 20 步提高到 100 步。`d2l.run_seeds`（:numref:`sec_utils`）为每个种子运行一次训练生成器，并把产出堆叠起来。我们用三个种子训练 60 次更新：

```{.python .input #deep-rl-the-swap-as-a-three-line-diff-4}
%%tab pytorch, jax
def cartpole_agent(seed):
    return ActorCritic.mlp(4, 2, seed=seed)

runs = d2l.run_seeds(train_reinforce, 3, make_agent=cartpole_agent,
                     env_name='CartPole-v1')
d2l.plot_curves({'REINFORCE + learned baseline': runs[:, :, 0]},
                xlabel='update', ylabel='mean return of the batch',
                reference=500)
```

未训练的策略大约能平衡 20 步。每个种子的批均值在约第 50 次更新时达到 500 步的天花板，此后大多停在那里，尽管单个批偶尔仍会跌下去。在这个任务上，时间限制修正在我们运行中几乎没改变平均回报，因为只有成功的回合才被截断；但没有它时，策略在训练后期更频繁地离开天花板。

### 代理损失

`train_reinforce` 在每次更新时还会产出第二个数，即 `policy_step` 所最小化的代理损失的值 `L`（:numref:`sec_policygradient`）。深度学习框架通过标量损失来表达更新，所以 `policy_step` 并不显式组装 $\hat{g}$，而是最小化

$$L(\theta) = -\frac{1}{N} \sum_{t} \tilde{w}_t\, \log \pi_\theta(a_t \mid s_t),$$
:eqlabel:`eq_pg_surrogate_loss`

其中权重 $\tilde{w}_t$ 固定不变。它们以 NumPy 数组的形式传入，不携带梯度图。$L$ 的梯度是 $-\hat{g}$，所以在 $L$ 上的下降步就是沿 $\hat{g}$ 的一步。然而 $L$ 的值并不估计策略的表现有多好。$L$ 的构造只保证在当前参数处有正确的导数，仅此而已，因此 $L$ 下降未必意味着回报上升。CartPole 的运行把两者都记录了下来：

```{.python .input #deep-rl-the-estimator-written-as-a-loss}
%%tab pytorch, jax
d2l.plot_curves({'CartPole': runs[:, :, 1]}, xlabel='update',
                ylabel='policy loss L')
```

在回报从 20 升到 500 的过程中，$L$ 一直很小，幅度低于 $0.1$，而且在第一次之后的几乎每次更新上都是负数。因为归一化权重的均值为零、离散程度为一，$L$ 等于批中对数概率的标准差乘以它们与权重的相关系数的相反数（练习 :exref:`ex_deep-rl-surrogate-value`）。当权重为正的动作本来就具有高于平均的概率时，它是负的；它的大小与回报无关。要跟踪训练，请盯住回报，以及描述更新本身的量，例如策略移动了多远。

## 连续动作

softmax 需要一份有限的动作清单。许多控制问题的动作却是实值的，例如力矩或转向角。:numref:`sec_policygradient` 的得分函数推导从未用到动作集合的有限性；它只需要 $\log \pi_\theta(a \mid s)$ 能对 $\theta$ 求导。所以，只要一个策略在实值动作上的密度具备这一性质，就可以用同一个循环来训练。

### 高斯策略

我们回到 :numref:`sec_optimal_control` 的单摆（`Pendulum-v1`）。单摆悬挂在一个带马达的支点上，动作是力矩 $u \in [-2, 2]$。我们用 $\vartheta$ 表示单摆偏离竖直方向的角度，把 $\theta$ 留给策略参数。:numref:`sec_optimal_control` 的规划器知道运动方程并对它求导。策略梯度智能体对此一无所知：它只看到观测 $(\cos\vartheta, \sin\vartheta, \dot{\vartheta})$，以及每一步的奖励 $-(\vartheta^2 + 0.1\,\dot{\vartheta}^2 + 0.001\,u^2)$，其中 $\vartheta$ 被折算到 $[-\pi, \pi]$，因此单摆静止在顶端时代价最低。每个回合从随机角度开始，并在 200 步后被截断。不受控的单摆收集到的回报接近 $-1200$，而一个把它摆起并稳住的控制器能拿到约 $-200$ 或更好。

我们使用高斯策略 $\pi_\theta(a \mid s) = \mathcal{N}\big(a; \mu_\theta(s), \sigma^2\big)$，其网络输出平均动作。`GaussianHead` 就是这个网络。一个*主干*计算隐藏特征，默认是一层 tanh；`trunk` 参数可以用任何输出 `hidden` 维的模块替换它。一个线性层把特征映射到均值 $\mu_\theta(s)$；取 `zero_mean=True` 时，它的权重和偏置从零开始，下文的单摆运行正是如此。对数标准差 $\log \sigma$ 默认是一个学到的向量，所以 $\sigma$ 在每个状态上都相同。取 `state_std=True` 时，它变成作用于特征的第二个线性层，并截断到 $[-5, 2]$，从而 $\sigma$ 依赖状态；练习 :exref:`ex_deep-rl-gaussian-score` 用到了这个选项。因为 $\log \sigma$ 属于策略模块，策略步会连同均值一起更新它：

```{.python .input #deep-rl-the-gaussian-policy-1}
%%tab pytorch
class GaussianHead(nn.Module):  #@save
    """A Gaussian over actions: a trunk of hidden features, a linear mean,
    and a log standard deviation that is one learned vector or, with
    `state_std=True`, a second linear head clamped to [-5, 2]. The default
    trunk is one tanh layer; any module with `hidden` outputs will do.
    `zero_mean=True` sets the mean layer to zero, so that mu = 0 at first."""
    def __init__(self, obs_dim, act_dim, hidden, state_std=False, trunk=None,
                 zero_mean=False):
        super().__init__()
        self.trunk = trunk if trunk is not None else nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh())
        self.mean = nn.Linear(hidden, act_dim)
        if zero_mean:
            nn.init.zeros_(self.mean.weight), nn.init.zeros_(self.mean.bias)
        self.state_std = state_std
        self.log_std = (nn.Linear(hidden, act_dim) if state_std
                        else nn.Parameter(torch.zeros(act_dim)))

    def forward(self, obs):
        h = self.trunk(obs)
        if self.state_std:
            return self.mean(h), self.log_std(h).clamp(-5, 2).exp()
        return self.mean(h), self.log_std.exp()
```

```{.python .input #deep-rl-the-gaussian-policy-1}
%%tab jax
class GaussianHead(nnx.Module):  #@save
    """A Gaussian over actions: a trunk of hidden features, a linear mean,
    and a log standard deviation that is one learned vector or, with
    `state_std=True`, a second linear head clamped to [-5, 2]. The default
    trunk is one tanh layer; any module with `hidden` outputs will do.
    `zero_mean=True` sets the mean layer to zero, so that mu = 0 at first."""
    def __init__(self, obs_dim, act_dim, hidden, state_std=False, trunk=None,
                 zero_mean=False, *, rngs):
        self.trunk = trunk if trunk is not None else nnx.Sequential(
            d2l.Linear(obs_dim, hidden, rngs=rngs), jnp.tanh)
        self.mean = d2l.Linear(hidden, act_dim, rngs=rngs)
        if zero_mean:
            self.mean.kernel[...] = 0.0
            self.mean.bias[...] = 0.0
        self.state_std = state_std
        self.log_std = (d2l.Linear(hidden, act_dim, rngs=rngs) if state_std
                        else nnx.Param(jnp.zeros(act_dim)))

    def __call__(self, obs):
        h = self.trunk(obs)
        if self.state_std:
            return self.mean(h), jnp.exp(jnp.clip(self.log_std(h), -5, 2))
        return self.mean(h), jnp.exp(self.log_std[...])
```

`GaussianPolicy` 继承 `ActorCritic`，用 `tanh_mlp` 构建一个 `GaussianHead` 和一个价值网络，与 `mlp` 的相同，并覆盖依赖该分布的三个方法：`log_prob`、`act` 和 `act_greedy`。`rollout`、`policy_step`、`fit_value` 与 `train_reinforce` 只使用这个接口，无需改动：

```{.python .input #deep-rl-the-gaussian-policy-3}
%%tab pytorch
class GaussianPolicy(ActorCritic):  #@save
    """The same interface over a Normal instead of a softmax; nothing that
    consumes the interface changes. `head_args` go to GaussianHead."""
    def __init__(self, obs_dim, act_dim, hidden=64, lr=1e-2, seed=None,
                 **head_args):
        with d2l.seeded(seed):
            policy = GaussianHead(obs_dim, act_dim, hidden, **head_args)
            value = tanh_mlp(obs_dim, hidden, 1)
        super().__init__(policy, value, lr)

    def log_prob(self, obs, act):
        """log pi(a|s): the Normal density, summed over action dimensions."""
        mean, std = self.policy(obs)
        return torch.distributions.Normal(mean, std).log_prob(act).sum(-1)

    def act(self, obs, rng):
        """Sample mu(s) + sigma(s) z, z ~ N(0, I) from the numpy rng."""
        with torch.inference_mode():
            mean, std = self.policy(torch.as_tensor(obs))
        return mean.numpy() + std.numpy() * rng.standard_normal(
            mean.shape, dtype=np.float32)

    def act_greedy(self, obs, rng=None):
        """The mean action mu(s)."""
        with torch.inference_mode():
            return self.policy(torch.as_tensor(obs))[0].numpy()
```

```{.python .input #deep-rl-the-gaussian-policy-3}
%%tab jax
class GaussianPolicy(ActorCritic):  #@save
    """The same interface over a Normal instead of a softmax; nothing that
    consumes the interface changes. `head_args` go to GaussianHead."""
    def __init__(self, obs_dim, act_dim, hidden=64, lr=1e-2, seed=None,
                 **head_args):
        rngs = nnx.Rngs(d2l.get_key() if seed is None else seed)
        super().__init__(GaussianHead(obs_dim, act_dim, hidden, **head_args,
                                      rngs=rngs),
                         tanh_mlp(obs_dim, hidden, 1, rngs=rngs), lr)

    def log_prob(self, obs, act, policy=None):
        """log pi(a|s): the Normal density, summed over action dimensions."""
        mean, std = (self.policy if policy is None else policy)(obs)
        return jax.scipy.stats.norm.logpdf(act, mean, std).sum(-1)

    def act(self, obs, rng):
        """Sample mu(s) + sigma(s) z, z ~ N(0, I) from the numpy rng."""
        mean, std = d2l.forward_np(self.policy, obs)   # compiled, as in tabular
        return mean + std * rng.standard_normal(mean.shape, dtype=np.float32)

    def act_greedy(self, obs, rng=None):
        """The mean action mu(s)."""
        return d2l.forward_np(self.policy, obs)[0]
```

环境把每个采样到的力矩裁剪到 $[-2, 2]$，所以 `act` 可以返回无界的高斯抽样；`log_prob` 对未裁剪的样本计分，练习 :exref:`ex_deep-rl-gaussian-score` 说明了为什么估计仍然无偏。更新只通过 `log_prob` 的梯度——即得分——来使用它。令 $z = (a - \mu)/\sigma$，高斯分布的得分为

$$\frac{\partial \log \pi}{\partial \mu} = \frac{z}{\sigma}, \qquad \frac{\partial \log \pi}{\partial \log \sigma} = z^2 - 1.$$

在权重为正时，高于均值的样本把 $\mu$ 往上拉，偏离均值任一方向的样本把 $\sigma$ 拉大，靠近均值的样本则把 $\sigma$ 压小。我们在 $\sigma = 0.5$ 和五个随机状态与动作上，把 `log_prob` 与高斯密度公式对照，并把它的梯度与这两个公式对照。均值层的偏置以导数 $1$ 进入 $\mu$，所以它的梯度是 $\mu$ 方向上的得分在五个样本上的求和：

```{.python .input #deep-rl-the-gaussian-policy-2}
%%tab pytorch
sigma = 0.5
gp = GaussianPolicy(3, 1, seed=1)
gp.policy.log_std.data.fill_(np.log(sigma))
rng = np.random.default_rng(1)
obs = rng.standard_normal((5, 3)).astype(np.float32)
act = rng.standard_normal((5, 1)).astype(np.float32)
z = (act - np.stack([gp.act_greedy(o) for o in obs])) / sigma
hand = -0.5 * z ** 2 - np.log(sigma) - 0.5 * np.log(2 * np.pi)
print('density:', np.allclose(gp.log_prob_np(obs, act), hand.sum(-1), atol=1e-5))
gp.log_prob(torch.as_tensor(obs), torch.as_tensor(act)).sum().backward()
g_mu, g_ls = gp.policy.mean.bias.grad.numpy(), gp.policy.log_std.grad.numpy()
print('score in mu:', np.allclose(g_mu, (z / sigma).sum(0), atol=1e-4),
      '| score in log sigma:', np.allclose(g_ls, (z ** 2 - 1).sum(0), atol=1e-4))
```

```{.python .input #deep-rl-the-gaussian-policy-2}
%%tab jax
sigma = 0.5
gp = GaussianPolicy(3, 1, seed=1)
gp.policy.log_std[...] = jnp.full(1, np.log(sigma))
rng = np.random.default_rng(1)
obs = rng.standard_normal((5, 3)).astype(np.float32)
act = rng.standard_normal((5, 1)).astype(np.float32)
z = (act - np.stack([gp.act_greedy(o) for o in obs])) / sigma
hand = -0.5 * z ** 2 - np.log(sigma) - 0.5 * np.log(2 * np.pi)
print('density:', np.allclose(gp.log_prob_np(obs, act), hand.sum(-1), atol=1e-5))
g = nnx.grad(lambda p: gp.log_prob(obs, act, p).sum())(gp.policy)
g_mu, g_ls = np.asarray(g.mean.bias[...]), np.asarray(g.log_std[...])
print('score in mu:', np.allclose(g_mu, (z / sigma).sum(0), atol=1e-4),
      '| score in log sigma:', np.allclose(g_ls, (z ** 2 - 1).sum(0), atol=1e-4))
```

三项检验全部打印 `True`：`log_prob` 就是高斯密度，它的梯度正是更新所用的得分。

### 单摆

曲线报告的是未折扣的 200 步回报，而更新按 $\gamma = 0.95$ 折扣，有效视野为 20 步。这里的折扣是我们的选择，不是任务的一部分。力矩对接下来几十步的影响远大于一百步之后的一步代价，而较短的视野给出方差更低、但相对所报告目标有偏差的目标；在我们的运行中 $\gamma = 0.9$ 训练得差不多好。

`pendulum_agent` 把均值层的权重和偏置设为零（`zero_mean=True`），使每个种子都从 $\mu = 0$、$\sigma = 1$ 出发，无论其他层抽到什么。均值落在 $[-2, 2]$ 之外会让学习停滞。环境会把几乎每个样本都裁剪到同一个边界，奖励不再依赖抽到的是哪个样本，得分会被乘上不携带任何动作信息的权重。我们各层的初始化让初始均值稳稳落在边界之内，但权重较大的初始化会在某些种子上把它推到外面，那些种子就会停滞。让策略最后一层的权重很小或为零，是在策略方法中给出的一条标准建议 :cite:`Andrychowicz.Raichuk.Stanczyk.ea.2021`。策略必须先学会把单摆摆起来，才能把它稳住，因此我们训练 300 次更新，每次八个回合：

```{.python .input #deep-rl-the-score-does-not-care-that-the-action-is-real}
%%tab pytorch, jax
def pendulum_agent(seed):   # every seed starts at mu = 0
    return GaussianPolicy(3, 1, seed=seed, zero_mean=True)

runs_p = d2l.run_seeds(train_reinforce, 3, make_agent=pendulum_agent,
                       env_name='Pendulum-v1', gamma=0.95, num_updates=300)
d2l.plot_curves({'REINFORCE + learned baseline': runs_p[:, :, 0]},
                xlabel='update', ylabel='mean return of the batch',
                reference=-200, smooth=10)
```

回报从接近 $-1200$ 开始。每次运行都学会了把单摆摆起并保持平衡。其十次更新的平均值在约 150 到 300 次更新之后越过 $-200$，也就是在几十万步环境交互之后，而其最好值维持在约 $-150$ 到 $-200$ 之间。之后的更新大多停留在这一水平附近，不过某次运行可能在几步内回落几百。整段运行中 $\sigma$ 降到约初始值的一半，这正是练习 :exref:`ex_deep-rl-gaussian-score` 在好动作附近所预测的方向。这里时间限制修正很关键：每个单摆回合都被截断，没有它时，我们运行中只有约一半的种子在同样预算内达到 $-200$。

对这么小的任务来说，几十万步是大量的经验。每批 1,600 步驱动一次更新，随后就被丢弃，而权重来自整段回报，而不是对每个动作价值的学得估计。soft actor-critic（:numref:`sec_sac`）在同样的任务上约 5,000 到 11,000 步内就能达到 $-200$。一种方法如何能从每个样本中学到多得多，正是 :numref:`chap_deep_rl` 要处理的问题。

### 得分函数梯度与路径梯度

连续动作还允许第二种对期望奖励求导的方式。考虑单个状态、高斯策略 $a \sim \mathcal{N}(\mu, \sigma^2)$，以及已知的可微奖励 $Q(a)$。$\mathbb{E}[Q(a)]$ 对 $\mu$ 的梯度有两种等价形式：

$$
\begin{aligned}
\nabla_\mu\, \mathbb{E}\big[ Q(a) \big] &= \mathbb{E}\Big[ Q(a)\, \frac{a - \mu}{\sigma^2} \Big] = \mathbb{E}\big[ Q'(\mu + \sigma z) \big], \\
z &\sim \mathcal{N}(0, 1).
\end{aligned}
$$
:eqlabel:`eq_score_vs_pathwise`

第一个等式是本章通篇使用的得分函数恒等式。第二个等式代入 $a = \mu + \sigma z$，把 $\mu$ 从分布移进 $Q$，再穿过样本求导。这就是*路径*梯度或称重参数化梯度 :cite:`Kingma.Welling.2014`，:numref:`fig_rl_score_vs_pathwise` 展示了每个估计量的梯度流向。当 $Q$ 已知时，两者都是无偏的。我们在 $\mu = 0$、$\sigma = 0.5$（此时精确梯度为 $2$）比较它们在 $Q(a) = -(a - 1)^2$ 上的噪声：

```{.python .input #deep-rl-score-function-versus-pathwise-gradients}
%%tab pytorch
def Q(a):                     # a stand-in critic, differentiable in the action
    return -(a - 1.0) ** 2

sigma, N = 0.5, 100000
a = sigma * np.random.default_rng(2).standard_normal(N, dtype=np.float32)
g_score = Q(a) * a / sigma ** 2               # score-function samples, mu = 0
at = torch.as_tensor(a).requires_grad_(True)  # pathwise: grad through a
Q(at).sum().backward()
g_path = at.grad.numpy()                      # per-sample dQ/da (da/dmu = 1)
print(f'score:    mean {g_score.mean():.2f}, variance {g_score.var():.1f}')
print(f'pathwise: mean {g_path.mean():.2f}, variance {g_path.var():.2f}')
print(f'score variance if Q gains a constant +10: '
      f'{((Q(a) + 10) * a / sigma ** 2).var():.0f}; pathwise is unchanged')
```

```{.python .input #deep-rl-score-function-versus-pathwise-gradients}
%%tab jax
def Q(a):                     # a stand-in critic, differentiable in the action
    return -(a - 1.0) ** 2

sigma, N = 0.5, 100000
a = sigma * np.random.default_rng(2).standard_normal(N, dtype=np.float32)
g_score = Q(a) * a / sigma ** 2               # score-function samples, mu = 0
g_path = np.asarray(jax.vmap(jax.grad(Q))(jnp.asarray(a)))  # per-sample dQ/da
print(f'score:    mean {g_score.mean():.2f}, variance {g_score.var():.1f}')
print(f'pathwise: mean {g_path.mean():.2f}, variance {g_path.var():.2f}')
print(f'score variance if Q gains a constant +10: '
      f'{((Q(a) + 10) * a / sigma ** 2).var():.0f}; pathwise is unchanged')
```

两个样本均值都接近 $2$。精确的单样本方差在得分函数下是 $21.75$，在路径估计量下是 $1.0$，相差约二十倍；给 $Q$ 加上常数 $10$ 会把得分函数的方差提高到 $281.75$，因为 $Q$ 是乘在得分上的。路径估计量只依赖 $Q'$，所以常数不改变它。练习 :exref:`ex_deep-rl-score-pathwise-variance` 推导了这些方差；比值取决于 $Q$、$\sigma$ 以及偏移量。低方差的代价是，必须把 $Q$ 作为动作的可微函数来访问。实践中 $Q$ 是学到的评论家 $Q_w$，于是它的动作梯度 $\partial Q_w / \partial a$ 的误差就变成策略梯度中的偏差。

![同一梯度的两种估计量。(a) 得分函数估计量只通过返回的奖励来使用环境，因此环境无需可微。(b) 路径估计量把样本写成 $a = \mu_\theta(s) + \sigma_\theta z$，这里只有一个学到的 $\sigma_\theta$，并穿过 $\partial Q_w / \partial a$ 与 $\partial a / \partial \theta$ 求导。评论家 $Q_w$ 必须对动作可微。它可以靠在回放数据上回归来训练，而它在 $\partial Q_w / \partial a$ 上的误差会变成梯度中的偏差。](../img/mdl-rl-score-vs-pathwise.svg)
:label:`fig_rl_score_vs_pathwise`

路径形式也是连续控制避开对动作求最大化的方式。基于价值的方法通过计算 $\max_a Q(s, a)$ 来行动，在湖面上这是在四个动作中查找，而对 $a \in \mathbb{R}^d$ 来说，每一步都是一个优化问题。确定性策略梯度则训练一个演员网络输出高价值的动作，穿过学到的评论家沿 $\partial Q_w / \partial a$ 前进 :cite:`Silver.Lever.Heess.ea.2014`。

## 跨状态泛化

开头要求一个函数，让相近的状态给出相近的值。:eqref:`eq_deeprl_kernel` 说明一步梯度按核 $k$ 在各状态间扩散。我们现在对一个新构建、与训练 CartPole 时同构的价值网络测量这种扩散。

### 状态耦合探针
:label:`subsec_deeprl_coupling`

探针在 $[-1, 1]^4$ 中 256 个随机状态之一上抬高 $\hat{V}$，做法是朝比当前估计高一个单位的目标走一步梯度，并记录全部 256 个状态上的变化。随后它对一张十六项的表做同样的事。每个探针都把 Adam 优化器 `opt_v` 换成普通 SGD（`d2l.plain_sgd`，:numref:`sec_utils`），好让这一步服从 :eqref:`eq_deeprl_kernel`；Adam 会用每个参数自身的滑动尺度重新缩放。`fit_value` 最小化均方误差，它的梯度是半个平方误差梯度的两倍，所以表上 $0.25$ 的一步会把表项移动 $0.5$。该单元把其余 255 个探针按它们与被推动状态的距离排序：

```{.python .input #deep-rl-generalization-couples-states-measured}
%%tab pytorch, jax
net_probe = ActorCritic.mlp(4, 2, seed=0)
tab_probe = ActorCritic.tabular(16, 4, seed=0)
for ac, lr in ((net_probe, 0.02), (tab_probe, 0.25)):  # one plain step
    ac.opt_v = d2l.plain_sgd(ac.value, lr)
S = np.random.default_rng(0).uniform(-1, 1, (256, 4)).astype(np.float32)
before = net_probe.value_np(S)
fit_value(net_probe, S[:1], before[:1] + 1.0)      # raise ONE state
dV = net_probe.value_np(S) - before
order = 1 + np.argsort(np.linalg.norm(S[1:] - S[0], axis=1))  # nearest first
before_t = tab_probe.value_np(np.arange(16))
fit_value(tab_probe, np.arange(1), before_t[:1] + 1.0)
dV_t = tab_probe.value_np(np.arange(16)) - before_t
print(f'network: nudged state {dV[0]:+.2f}; 10 nearest probes '
      f'{dV[order[:10]].mean():+.2f}, 10 farthest {dV[order[-10:]].mean():+.2f}; '
      f'{(dV[1:] < 0).sum()} of 255 moved down')
print(f'table:   nudged entry {dV_t[0]:+.2f}; '
      f'largest move among the other fifteen: {np.abs(dV_t[1:]).max():.6f}')
```

被推动的状态上升了，离它最近的十个探针也几乎同样上升，升幅超过其变化的 80%。变化随距离衰减，在最远的探针处接近零或略为负：有些探针朝相反方向移动。表把被推动的那一项移动了 $+0.50$，其他项分毫未动。最远的探针下降多少、有多少个探针下降，取决于网络的随机初始化；形状则不然。:numref:`fig_rl_table_vs_network` 在一维状态上画出了同样的对比。

![一次价值更新触及了什么。一维状态上的价值估计分别被拟合为一张十六项的表和一张带 64 个 tanh 单元的网络，二者各朝比在标记状态 $x_0$ 处的估计高一个单位的目标走一步梯度，步长 $\eta_V$ 各自选取，使 $x_0$ 移动 $+0.50$。(a) 表只移动一项，别的都不动。(b) 网络移动整条曲线，因为每个状态的估计都与 $x_0$ 共享参数。(c) 两种变化并排展示。在一阶近似下，对于目标 $y$，网络的变化为 $\eta_V\,\big(y - \hat{V}(x_0)\big)\,k(x, x_0)$，其中 $k$ 是 $x$ 与 $x_0$ 处参数梯度的内积：$x_0$ 周围的一个峰，越过 $x \approx 0.7$ 后转为负值，在远端达到 $-0.20$。](../img/mdl-rl-table-vs-network.svg)
:label:`fig_rl_table_vs_network`

正的一侧突起是泛化：一个状态上的经验会为相近状态的估计提供信息，正因如此，网络无需手工划分状态空间就能学会 CartPole。负的远场是干扰：拟合状态空间的某个区域会改变批中并不包含的区域里的估计。平衡得好的 CartPole 策略收集到的批几乎都由直立状态组成，拟合它们会移动批从未访问过的大杆角处的估计（练习 :exref:`ex_deep-rl-tangent-kernel` 会追踪这一点）。即便每次更新都很好地拟合了它自己的批，这类变化也能让训练曲线下探。

### 蒙特卡洛智能体的局限

本节的价值网络拟合的是观测到的回报，唯有时间限制截断处例外，那里的目标含有它自己的估计 $\hat{V}(s_T)$。离开截断处，拟合它就是普通的回归。每一步都进行*自举*、把下一状态处的估计放进每个目标的方法会失去这一性质。它们的目标随每次更新而移动，更新不再是一个固定目标的梯度，而且在非线性近似器或来自另一策略的数据下，迭代可能发散 :cite:`Tsitsiklis.VanRoy.1997`。

现在，用 REINFORCE 估计量、拟合的基线和时间限制修正，我们可以在连续状态和连续动作上训练策略网络了。这个智能体仍有三处局限。它等待每个回合结束，因为它的目标是整段回报；:numref:`sec_actorcritic` 用自举更早地学习。它把每批只用一步就丢弃；:numref:`sec_ppo` 在若干受控的步内复用一批，而 :numref:`sec_dqn` 回放旧转移。它不限制一次更新能把策略移动多远，尽管大幅移动可能同时毁掉当前回报和下一步收集的数据。:numref:`chap_deep_rl` 处理这三处局限，并一并处理这里的几十万步与 soft actor-critic 的一万步之间的差距。

## 方法地图

本章和下一章介绍许多方法。两个问题可以定位每一个方法：它学习什么，以及哪些数据可以驱动它的更新？:numref:`fig_rl_roadmap` 就按这两个问题来排布这些方法。

![本章与 :numref:`chap_deep_rl` 的方法，按它们学到什么以及哪些数据可以驱动其更新来排布。实线框是本章的方法；虚线框和灰色的名字属于 :numref:`chap_deep_rl`。行为克隆从一组固定的示范中学习，而 DAgger 从学习者自己的状态出发学习、由专家重新标注，因此把它放在在策略一列。值迭代位于离策略一列，因为它的更新使用已知的核而不是来自任何单一策略的数据。从在策略方法的策略框引出的箭头表示复用近期批，这需要一个修正，因为策略自这些批被收集以来已经改变。离策略一列中的学得模型由智能体自己存储的经验拟合而成，智能体在其中做规划（:numref:`sec_model_based`）。](../img/mdl-rl-roadmap.svg)
:label:`fig_rl_roadmap`

:numref:`tab_rl_map` 列出了两章的全部算法，以及各自估计什么、能使用哪些数据、在哪里介绍。

这两章的算法地图。“提及于”标出本书描述但不实现的方法。
:label:`tab_rl_map`

| 算法 | 估计什么 | 哪些数据可以驱动更新 | 出处 |
|:--|:--|:--|:--|
| 值迭代、策略迭代 | 通过扫描 Bellman 算子精确得到 $V^*$；通过策略评估得到 $V^\pi$ | 无：它消耗核 $P$ 与奖励 $r$ | :numref:`sec_valueiter` |
| 行为克隆 | 在示教数据上用交叉熵拟合 $\pi(a \mid s)$ | 固定的专家数据集 | :numref:`sec_imitation` |
| DAgger | 相同的拟合 | 学习者自己的状态，由按需调用的专家重新标注 | :numref:`sec_imitation` |
| LQR、iLQR、滚动时域 MPC | 通过 Riccati 递推得到精确的二次剩余代价 $V_t(\mathbf{x}) = \mathbf{x}^\top\mathbf{P}_t\mathbf{x}$ 与线性反馈 $\mathbf{u}_t^* = -\mathbf{K}_t\mathbf{x}_t$ | 无：它对已知动力学 $f(\mathbf{x}, \mathbf{u})$ 与二次代价求导 | :numref:`sec_optimal_control` |
| Q-learning（表格型） | 由采样回溯得到 $Q^*$ | 任意行为策略的转移（离策略） | :numref:`sec_qlearning` |
| SARSA | 行为策略自身的 $Q$，含探索在内 | 它自己的转移（在策略） | :numref:`sec_qlearning` |
| 确定性等价规划 | 用样本计数出的模型的 $Q^*$ | 任意行为策略的转移，计数得到 | :numref:`sec_qlearning` |
| UCB、汤普森采样 | 臂均值及其不确定性 | 它自己的拉动（多臂老虎机） | :numref:`sec_exploration` |
| REINFORCE | 用得分函数估计 $\nabla_\theta J$ | 仅来自当前策略的新鲜轨迹 | :numref:`sec_policygradient` |
| 带基线的 REINFORCE、RLOO | 同样的梯度，方差更低 | 来自当前策略的新鲜轨迹 | :numref:`sec_baselines` |
| GRPO | 组归一化的优势，无需价值网络 | 每个提示一组新鲜轨迹，每组被复用于若干裁剪步 | 权重在 :numref:`sec_baselines`；机制在 :numref:`sec_rl_sequences` |
| 作用于网络的、带学习基线的 REINFORCE | 以网络表示的 $\pi_\theta$ 与 $\hat{V}$ | 来自当前策略的新鲜轨迹 | :numref:`sec_deeprl` |
| 演员-评论家（A2C） | $\pi_\theta$ 加上一个自举式评论家 | 新鲜的、接近当前的轨迹 | :numref:`sec_actorcritic` |
| PPO | 在裁剪的概率比下优化 $\pi_\theta$ | 一个批，复用若干步 | :numref:`sec_ppo` |
| KL 正则化策略优化（RLHF 背后的目标） | 由奖励牵引、相对参考策略偏移的策略 | 由学到的奖励打分的轨迹 | :numref:`sec_regularized`；大规模 RLHF 留给语言模型部分，那里会更深入地讨论 |
| DQN、Double DQN | 以网络表示的 $Q$ | 存放陈旧经验的经验回放缓冲区 | :numref:`sec_dqn` |
| Rainbow | DQN 加上它测量过的各个组件 | 经验回放缓冲区 | :numref:`sec_deep_rl-further-reading` 中提及 |
| DDPG、TD3 | 一个评论家，以及一个训练来最大化它的确定性演员 | 经验回放缓冲区（离策略） | :numref:`sec_sac` 中提及 |
| SAC | 一对软评论家，以及一个最大化奖励加熵的随机挤压演员 | 经验回放缓冲区（离策略） | :numref:`sec_sac` |
| 学得模型中的模型预测控制；蒸馏进策略的搜索 | 用回归拟合的动力学与奖励模型，以及在其中搜索的规划 | 智能体自己存储的经验，重新拟合进模型 | :numref:`sec_model_based` |
| Dyna、MBPO | 同一个模型，用来为离策略学习器想象额外的转移 | 经验回放缓冲区加上模型生成的轨迹 | :numref:`sec_model_based` 中提及 |
| 带悲观性的离线 Q-learning、CQL | 在数据稀疏处受惩罚的 $Q$ | 固定的日志数据集，完全不与环境交互 | :numref:`sec_offline` |
| Decision Transformer | 以回报为条件的序列模型 | 固定的日志数据集 | :numref:`sec_offline` 中提及 |
| MuZero、Dreamer | 学到的环境模型，用于在其中规划或想象 | 它自己的交互，经模型回放 | :numref:`sec_deep_rl-further-reading` 中提及 |
| DPO | 直接从偏好得到正则化最优解 | 固定的偏好数据集 | :numref:`sec_rl_sequences`；大规模偏好优化留给语言模型部分，那里会更深入地讨论 |

## 小结

连续状态上的表需要为每次访问新增一行，所以策略和价值估计都变成网络；表只是独热状态上线性网络的特例。策略梯度的推导只需要得分，因此带学习基线的 REINFORCE 带着三项实用补充就能迁移到网络：基线要用足够的回归步拟合以跟住目标，权重要做归一化，被时间限制截断的回合要用其最后状态的价值做自举。这个循环运行的更新是逐步的代理量，而不是 $J$ 的无偏梯度，其损失值也说明不了表现。高斯策略把循环扩展到连续力矩，有了它，每次单摆运行都能在几十万步之后摆起并保持平衡。一次更新会移动每个状态上的估计，抬高相近状态、压低遥远状态。智能体等待整段回合、每批只用一次、也不限制步长，这正是 :numref:`chap_deep_rl` 的起点。

## 练习

1. **时间限制处的折扣。** `train_reinforce` 产出
   每批中回合的未折扣平均回报，而它的更新
   按 $\gamma = 0.99$ 的剩余回报给每一步加权。每个 CartPole
   步获得奖励 $1$，环境会截断任何达到
   500 步的回合。
    1. 证明长度为 $T$ 的回合的折扣回报为
       $(1 - \gamma^T)/(1 - \gamma)$，并对
       $T \in \{20, 100, 200, 500\}$ 求值。由此说明未折扣的回报
       与折扣回报对回合的排序完全相同。当回合从 200 步
       延长到 500 步时，两者各增长多少倍？
    1. 没有时间限制修正时，计算一个到达
       限制的回合在 $t \in \{0, 400, 450, 490\}$ 处的
       剩余回报 $\hat{G}_t$。价值网络只看状态，而成功回合
       后段的状态与它前段的状态相似。成功回合最后几步的
       权重倾向于取什么符号，
       策略更新对那些步上采取的动作做了什么？
    1. `train_reinforce` 把 `batch.truncation_bootstrap(gamma, ac.value_np)`
       加进这些目标。假设 $\hat{V}$ 在杆竖立的
       每个状态上都预测 $1/(1 - \gamma)$。证明被截断回合每一步
       的目标 $y_t$ 此时都是 $1/(1 - \gamma)$，无论它离
       限制有多远。为什么一个以杆倒下结束的回合，其目标在
       接近结尾时仍会缩小，而为什么这是正确的？
    1. 单摆的每个回合都被截断，而在 CartPole 上只有
       成功的回合才被截断。用这一点解释为什么去掉修正
       对单摆的拖累远大于 CartPole。
   :exlabel:`ex_deep-rl-time-limit`

1. [code] **高斯得分。** `GaussianHead` 用一个一维动作的
   均值 $\mu$ 与对数标准差 $\ell = \log \sigma$ 来参数化该动作，后者即 `log_std`。
   对采样到的动作 $a$ 记 $z = (a - \mu)/\sigma$。
    1. 证明 $\partial \log \pi / \partial \mu = z / \sigma$ 与
       $\partial \log \pi / \partial \ell = z^2 - 1$，并证明二者在策略下
       均为零均值。
    1. 设 $Q$ 是动作的二次函数，二阶导数为
       $Q''$。证明 $\mathbb{E}\big[Q(a)\,(z^2 - 1)\big] = \sigma^2 Q''$，利用
       $\mathbb{E}[z^4] = 3$。在 $Q$ 的极大点附近，期望的
       策略梯度步把 $\sigma$ 往哪个方向移动？这对一个均值趋近最佳动作的
       策略的探索意味着什么？
    1. 单摆把每个采样到的力矩裁剪到 $[-2, 2]$，而 `log_prob`
       对未裁剪的样本计分。解释为什么得分函数估计
       对裁剪后环境的回报仍然无偏。
    1. 用 `GaussianPolicy(3, 1, state_std=True)` 构建
       `pendulum_agent` 中的智能体，使 $\sigma$ 依赖
       状态，并像单摆运行那样用 `train_reinforce` 训练三个种子。
       每 25 次更新，记录悬挂状态
       $(\cos\vartheta, \sin\vartheta, \dot{\vartheta}) = (-1, 0, 0)$ 与
       直立状态 $(1, 0, 0)$ 处的 $\sigma$。$\sigma$ 先在哪里收缩，这与
       b 问的结论如何一致？把回报曲线与 `runs_p` 比较。

    *改编自 Richard S. Sutton 与 Andrew G. Barto 的
    [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf) 一书
    的练习 13.4。*
   :exlabel:`ex_deep-rl-gaussian-score`

1. [code] **不连续奖励。** :eqref:`eq_score_vs_pathwise` 的
   第二个等式是穿过 $Q$ 求导的。取 $\mu = 0$
   与 $\sigma = 0.5$，如同 `g_score` 与 `g_path` 的计算，并取
   阈值奖励：$a > 1$ 时 $Q(a) = 1$，其他情况 $Q(a) = 0$。
    1. 计算精确梯度 $\nabla_\mu \mathbb{E}[Q(a)]$。路径估计量对
       每个样本返回什么？第二个等式的推导中
       哪一步失效了？
    1. 把该计算中的 `Q` 换成平滑阶跃
       $Q_k(a) = 1 / \big(1 + e^{-k(a - 1)}\big)$，取
       $k \in \{1, 10, 100, 1000\}$，并记录
       `g_score` 与 `g_path` 的均值与方差。样本是单精度，所以在
       $k \geq 100$ 时，因子 $e^{-k(a - 1)}$ 在最小的样本处
       溢出，公式按字面写出的导数在那里是 NaN；
       请用数值稳定的 sigmoid 实现 $Q_k$。把两种方差
       对 $k$ 作图。$k$ 较大时哪个估计量的方差更低？
       解释 `g_path` 的方差如何通过 $Q_k'$ 的
       高度与宽度依赖于 $k$，以及 `g_score` 的方差
       如何通过 $Q_k$ 依赖于 $k$。
    1. 单摆把每个采样到的力矩裁剪到 $[-2, 2]$。穿过裁剪后力矩的路径
       估计，在这个区间之外的样本上返回什么？为什么
       上一题 :exref:`ex_deep-rl-gaussian-score` 的得分函数估计
       不会丢掉这些样本？

1. **代理损失的值。** `policy_step` 在当前策略刚刚
   收集到的批上计算代理目标
   :eqref:`eq_pg_surrogate_loss`。`d2l.standardize` 给出的权重在批的
   $N$ 步上均值为 $0$、标准差为 $1$。
    1. 证明 $L(\theta) = -s\, c$，其中 $s$ 是
       $\log \pi_\theta(a_t \mid s_t)$ 在批上的标准差，$c$ 是
       权重与这些对数概率之间的
       相关系数。由此推出 $|L(\theta)| \leq s$。
    1. 对只有一个动作维度的 `GaussianPolicy`，证明
       对任意均值网络与任意 $\sigma$ 都有 $s \approx 1/\sqrt{2}$。这对
       单摆运行的策略损失意味着什么？
    1. 当策略变得近乎确定性时，$s$ 在 CartPole 上
       如何变化？这对训练后期的 $L$ 值
       意味着什么？
   :exlabel:`ex_deep-rl-surrogate-value`

1. [code] **Adam 下的归一化。** ● 在普通 SGD 下，把
   权重除以它们的标准差会改变有效学习率
   （:numref:`sec_baselines` 的练习
   :exref:`ex_baselines-step-size-confound-quantified`）。`train_reinforce` 改用 Adam 更新。
   它对每个坐标的步为
   $-\eta\, \hat{m}_t / (\sqrt{\hat{v}_t} + \epsilon_0)$，其中 $\hat{m}_t$ 与
   $\hat{v}_t$ 是梯度 $g_t$ 及其平方 $g_t^2$ 的
   偏差修正滑动平均，衰减率为 $\beta_1 = 0.9$ 与 $\beta_2 = 0.999$。
    1. 证明当 $\epsilon_0 = 0$ 时，把每个梯度乘以同一个
       常数 $c > 0$ 不会改变任何一步 Adam。
    1. 证明

       $$\hat{v}_t = \frac{1 - \beta_2}{1 - \beta_2^t} \sum_{i=1}^{t} \beta_2^{t-i} g_i^2.$$

       最旧与最新的梯度平方在权重上相差多少倍
       （$t = 300$，即单摆运行的长度）？
       假设某个坐标的梯度保持固定符号，并在
       300 次更新进行到一半时尺度降为十分之一。结束时
       的一步比开始时的一步
       小多少倍？
    1. 在 `train_reinforce` 中保留 `d2l.standardize` 的中心化，但去掉
       它的除法，使权重为 `A - A.mean()`，其中
       `A = G - ac.value_np(batch.obs)`，两个变体只在尺度上
       不同。记录每个批权重的标准差，
       并在 CartPole 与单摆上各训练两个变体的三个种子。
       权重的尺度在每个任务上如何演变？b 问预测
       在哪个任务上去掉除法
       对回报曲线的改变更大？
   :exlabel:`ex_deep-rl-normalization-adam`

1. **得分与路径方差。** ● 对 $\mu = 0$ 处的 $Q(a) = -(a - 1)^2$，样本 `g_score` 与
   `g_path` 分别估计 :eqref:`eq_score_vs_pathwise` 的两种形式。
   对 $z \sim \mathcal{N}(0, 1)$，使用 $\mathbb{E}[z^4] = 3$ 与
   $\mathbb{E}[z^6] = 15$。
    1. 证明得分函数估计的单样本方差为
       $15\sigma^2 + 14 + 1/\sigma^2$，路径估计的为
       $4\sigma^2$。在 $\sigma = 0.5$ 处对两者求值，并与
       打印出的方差比较。
    1. 给 $Q$ 加上常数 $c$，等同于减去基线
       $b = -c$。把得分 $a/\sigma^2$ 代入
       :numref:`sec_baselines` 中 $b^*$ 的公式
       （练习 :exref:`ex_baselines-optimal-constant-baseline`），证明 $b^* = -(1 + 3\sigma^2)$，且
       得分函数方差的最小值为 $6\sigma^2 + 8$。用你的公式核对
       $c = 10$ 时打印出的方差。
    1. 令 $\sigma \to 0$。有无最优基线时，两种方差
       各自如何表现？用 $Q$ 在 $\mu$ 附近的泰勒展开解释得分函数
       方差的极限 $8$。两个估计量中
       哪一个对确定性演员仍然可用？
   :exlabel:`ex_deep-rl-score-pathwise-variance`

1. [code] **切线核。** ● `dV` 的测量用 `fit_value` 的一步普通 SGD
   在一个探针状态上抬高 $\hat{V}$。记价值网络的
   参数为 $w$，

   $$k(s, s') = \nabla_w \hat{V}(s)^\top \nabla_w \hat{V}(s')$$

   即它的切线核，如 :eqref:`eq_deeprl_kernel` 所述。
    1. 证明在 $\frac{1}{2}\big(y - \hat{V}(s_0)\big)^2$ 上一步大小为 $\eta$ 的
       梯度步，会把 $s$ 处的估计改变
       $\eta\, \big(y - \hat{V}(s_0)\big)\, k(s_0, s) + O(\eta^2)$。
       而 `fit_value` 最小化的是 $\big(y - \hat{V}(s_0)\big)^2$；此时
       预测如何变化？
    1. 对一个新构建的 `net_probe`，计算 256 个探针状态 `S`
       处的梯度
       $\nabla_w \hat{V}$，以及 $s_0$ = `S[0]` 的核值 $k(s_0, s)$。用
       $\eta = 10^{-3}$ 朝 $y = \hat{V}(s_0) + 1$ 走一步普通
       梯度步，不使用 Adam，并把每个探针上测得的变化与
       预测比较。
    1. 把 $k(s_0, s) / k(s_0, s_0)$ 对距离
       $\|s - s_0\|$ 作图。有多少探针的核值为负，这个数目与
       单元报告的
       向下移动的探针数目相比如何？
    1. 平衡良好的 CartPole 策略收集到的批大多由
       接近竖直的状态组成。用核来解释拟合这样的批如何
       改变批从未包含的大杆角处
       的价值估计与策略。为什么这种变化会在那些角度上让策略
       变得更差？
   :exlabel:`ex_deep-rl-tangent-kernel`

[Discussions](https://d2l.discourse.group/t/36800)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §14.9]{.kicker}

强化学习中的函数近似<br>**把表看作独热线性网络 · 神经切线核 · ActorCritic MLP · 截断自举 · 高斯策略 · 得分梯度与路径梯度**
:::
:::

::: {.slide title="为什么连续控制需要函数近似"}
[动机与心智模型]{.kicker}

::: {.cols .vc}
::: {.col}
- **`CartPole-v1` 上的状态零重复：** 因为 $\mathbf{s}_t = (x_t, \dot{x}_t, \vartheta_t, \dot{\vartheta}_t)^\top \in \mathbb{R}^4$ 是连续的，智能体在 $1{,}000$ 个回合中绝不会两次访问完全相同的状态向量。
- **共享权重的泛化：** 在 $\vartheta$ 处的一次更新对 $\vartheta + 10^{-4}$ 处的查表毫无作用，而神经网络在整个状态空间上共享权重 $\theta$。
:::

::: {.col .fig .big}
@fig:ch14-rl-continuous-generalization
:::
:::
:::

::: {.slide title="把表看作独热线性网络与切线核"}
[一次更新如何跨状态扩散]{.kicker}

::: {.cols .vc}
::: {.col}
$$\Delta \hat{V}_w(s) \approx \eta_V\big(y - \hat{V}_w(s_0)\big)\,k(s, s_0)$$

- **表格的隔离性（$k(s, s_0) = \mathbf{1}(s = s_0)$）：** 独热特征 $\nabla_w \hat{V}_w(s) = \mathbf{e}_s$ 让每个未访问状态保持不动。
- **神经网络的耦合（$k(s, s_0) = \nabla_w \hat{V}_w(s)^\top \nabla_w \hat{V}_w(s_0)$）：** 对相近状态 $s \approx s_0$ 为正（泛化），但在遥远状态处非零或为负（干扰）。
:::

::: {.col .fig}
@fig:ch14-rl-ntk-coupling
:::
:::
:::

::: {.slide title="ActorCritic 容器与 tanh MLP"}
[用网络替换策略表与价值表]{.kicker}

::: {.cols .vc}
::: {.col}
- **两个独立的 64 单元 `tanh` MLP：** `ActorCritic` 把一个演员网络（`opt_pi`）与一个评论家基线网络（`opt_v`）配在一起。
- **为什么用 `tanh` 激活：** 在低维在策略控制基准上，平滑的激活曲面优于 ReLU（Andrychowicz 等，2021）。

@deep-rl-the-swap-as-a-three-line-diff-1
:::

::: {.col .narrow}
@fig:ch14-rl-actor-critic-mlps
:::
:::
:::

::: {.slide title="每批多步价值回归"}
[让评论家基线保持准确]{.kicker}

与原地进行的表格更新（$\eta_V = 0.1$）不同，价值网络通过 $10^{-2}$ 的 Adam 步拟合量级约 $100$ 的目标 $y_t$：

@deep-rl-the-swap-as-a-three-line-diff-2

- **为什么每批只走一步梯度会落后：** 在单摆上，每批取 `num_steps=1` 只能解释 $40\%$–$80\%$ 的回报方差（$1 - \textrm{Var}(y - \hat{V})/\textrm{Var}(y)$），策略权重中留下大量噪声；`num_steps=40` 把解释方差提高到 $\approx 99\%$。
:::

::: {.slide title="为时间限制截断做自举"}
[避免对长回合施加人为惩罚]{.kicker}

::: {.cols .vc}
::: {.col}
$$y_t = \hat{G}_t + (1 - \textrm{term}_T)\,\gamma^{T - t}\,\hat{V}_w(s_T)$$

- **CartPole 上的数值严重性（$\gamma = 0.99$）：** 在 500 步获胜局面的第 $t = 490$ 步（$\hat{V} \approx 100$），未自举的 $\hat{G}_{490} \approx 9.6$ 给出优势 $-90.4$，惩罚了平衡表现。

@deep-rl-replacing-the-table-with-a-network-2
:::

::: {.col .fig}
@fig:ch14-rl-truncation-bootstrap
:::
:::
:::

::: {.slide title="神经 REINFORCE 训练循环"}
[结合轨迹采样、截断自举与价值回归]{.kicker}

`train_reinforce` 每次更新收集 8 个回合，把 `truncation_bootstrap` 加到 `reward_to_go` 上，对经验优势 $y_t - \hat{V}_w(s_t)$ 做标准化，更新演员一次，并拟合评论家 40 步：

@deep-rl-the-swap-as-a-three-line-diff-3

- **偏离精确 $\nabla_\theta J$ 的四个实际之处：** (1) 丢掉 $\gamma^t$ 使所有步等权；(2) 对 $s_T$ 做自举会在截断处引入评论家偏差；(3) 批中心化使样本相互耦合；(4) 除以批 $\sigma$ 与 $N$ 会在 Adam 的坐标归一化之前重新缩放梯度。
:::

::: {.slide title="在 CartPole 上使用学习基线的 REINFORCE"}
[达到 500 步天花板]{.kicker}

在 `CartPole-v1` 上以 $\gamma = 0.99$（有效视野 100 步）训练 3 个种子的 `ActorCritic.mlp(4, 2)`，50 次更新内即可解决该任务（$\approx 120{,}000$ 步环境交互）：

::: {.cols .vc}
::: {.col}
- **从随机玩法的快速攀升：** 未训练的 MLP 在 $\approx 20$ 步后就掉了杆；3 个种子都在第 50 次更新时达到 $500$ 步天花板。
- **截断自举的作用：** 没有 `truncation_bootstrap` 时，成功的轨迹会惩罚自己的最后几步，使后期更新频繁跌到 $500$ 以下。
:::

::: {.col .fig}
@!deep-rl-the-swap-as-a-three-line-diff-4
:::
:::
:::

::: {.slide title="为什么代理策略损失的值不提供信息"}
[正确地监控强化学习训练]{.kicker}

深度学习框架通过对标量**代理损失** $L(\theta) = -\frac{1}{N}\sum_t \tilde{w}_t \log \pi_\theta(a_t \mid s_t)$ 求导来计算策略梯度，其中 $\tilde{w}_t$ 已分离：

::: {.cols .vc}
::: {.col}
$$L(\theta) = -\frac{1}{N}\sum_{t=1}^N \tilde{w}_t\,\log \pi_\theta(a_t \mid s_t) = -s_{\log\pi}\,\textrm{corr}(\tilde{w}, \log\pi)$$

- **梯度对得上，标量值对不上：** 在 CartPole 回报从 $20$ 攀升到 $500$ 的过程中，$L(\theta)$ 一直在 $-0.05$ 附近徘徊，因为标准化后的权重 $\tilde{w}_t$ 均值为 $0$、方差为单位方差。
- **调试守则：** 始终监控回合回报、价值的解释方差与策略熵——绝不要盯 $L(\theta)$ 的标量值。
:::

::: {.col .fig}
@!deep-rl-the-estimator-written-as-a-loss
:::
:::
:::

::: {.slide title="连续动作：高斯策略"}
[参数化实值力矩]{.kicker}

对连续控制（`Pendulum-v1`，力矩 $u \in [-2, 2]$），`GaussianPolicy` 用 MLP 均值头 $\mu_\theta(s)$ 与可学习的对数标准差参数 $\log\sigma$ 建模 $\pi_\theta(a \mid s) = \mathcal{N}(a;\; \mu_\theta(s), \sigma^2)$：

$$\log \pi_\theta(a \mid s) = -\frac{1}{2}z^2 - \log\sigma - \frac{1}{2}\log(2\pi), \qquad \frac{\partial \log \pi_\theta}{\partial \mu} = \frac{z}{\sigma}, \qquad \frac{\partial \log \pi_\theta}{\partial \log\sigma} = z^2 - 1$$

其中 $z = (a - \mu_\theta(s))/\sigma$。

@!deep-rl-the-gaussian-policy-2

- **$\mu$ 与 $\sigma$ 如何适应：** 正的优势权重 $\tilde{w}_t > 0$ 会把均值 $\mu_\theta(s)$ 拉向 $a_t$（经由 $z/\sigma$），在离群样本 $|z| > 1$ 成功时放大 $\sigma$，在接近均值的动作 $|z| < 1$ 成功时缩小 $\sigma$。
:::

::: {.slide title="用神经 REINFORCE 把单摆摆起"}
[零均值初始化与样本复杂度]{.kicker}

在 `Pendulum-v1` 上训练 `GaussianPolicy(3, 1, zero_mean=True)`，共 300 次更新、每次 8 个回合（总计 $480{,}000$ 步），所有种子都能把单摆摆起并保持平衡：

::: {.cols .vc}
::: {.col}
- **为什么 `zero_mean=True` 重要：** 把最后的均值层初始化为零（$\mu_0(s) = 0, \sigma_0 = 1$），可以避免早期的力矩撞到 $[-2, 2]$ 的裁剪边界，在那里奖励反馈会消失。
- **在策略方法的高样本代价，对比 §{sec_optimal_control} 与 §{sec_sac}：** 与 §{sec_optimal_control} 的 iLQR 规划器（它直接对已知物理求导）不同，无模型 REINFORCE 只从三角观测 $(\cos\vartheta, \sin\vartheta, \dot{\vartheta})$ 与标量奖励中学习——需要 $150$–$300$ 次更新（$\sim 300{,}000$ 步）才能越过 §{sec_optimal_control} 的 $-200$ 平衡线，而离策略的 SAC（§{sec_sac}）只需 $5{,}000$–$11{,}000$ 步即可解决。
:::

::: {.col .fig}
@!deep-rl-the-score-does-not-care-that-the-action-is-real
:::
:::
:::

::: {.slide title="得分函数梯度与路径动作梯度"}
[穿过连续动作求导的两种方式]{.kicker}

当回报或评论家 $Q(a)$ 是连续动作 $a = \mu + \sigma z$（$z \sim \mathcal{N}(0, 1)$）的可微函数时，我们可以把得分函数梯度与**路径梯度**（Kingma 与 Welling，2014）作比较：

$$\nabla_\mu\,\mathbb{E}_{a \sim \mathcal{N}(\mu, \sigma^2)}\big[Q(a)\big] = \underbrace{\mathbb{E}\Big[Q(a)\,\frac{a - \mu}{\sigma^2}\Big]}_{\text{score-function estimator}} = \underbrace{\mathbb{E}_{z \sim \mathcal{N}(0, 1)}\big[Q'(\mu + \sigma z)\big]}_{\text{pathwise (reparameterization) estimator}}$$

@!deep-rl-score-function-versus-pathwise-gradients

- **方差低 20×，且具有平移不变性：** 在 $\mu = 0, \sigma = 0.5$ 处对 $Q(a) = -(a-1)^2$，路径估计量的方差为 $1.00$，得分函数为 $21.5$（精确值 $21.75$），并且对给 $Q(a)$ 加 $+10$ 完全不变（这会把得分函数方差膨胀到 $281$）。
:::

::: {.slide title="信息流：得分函数与路径评论家"}
[黑箱奖励与评论家偏差之间的取舍]{.kicker}

比较计算图可以看出，为什么在策略的 REINFORCE 使用得分函数，而离策略的连续演员-评论家方法（DDPG、TD3、SAC）使用路径梯度：

![](../img/mdl-rl-score-vs-pathwise.svg){.nostretch width=76%}

- **得分函数 (a)：** 把环境当作返回标量 $R$ 的不可微黑箱，因此适用于离散动作与未知动力学，也不会带上评论家斜率带来的偏差。
- **路径梯度 (b)：** 穿过学到的神经评论家 $Q_w(s, a)$ 对 $\partial Q_w / \partial a \cdot \partial a / \partial \theta$ 求导，用巨大的方差缩减换取对 $\partial Q_w / \partial a$ 误差的敏感性。
:::

::: {.slide title="用切线核测量状态耦合"}
[价值 MLP 中的泛化与干扰]{.kicker}

用一个普通 SGD 步把某个状态 $s_0 \in [-1, 1]^4$ 处的 $\hat{V}_w(s_0)$ 抬高 $+0.50$，测量 64 单元的 `tanh` MLP 如何移动其余 255 个按欧氏距离 $\|s - s_0\|$ 排序的随机状态：

@!deep-rl-generalization-couples-states-measured

- **局部泛化与远场漂移：** $\mathbb{R}^4$ 中最近的 10 个状态上升 $+0.43$ 到 $+0.49$（约为 $s_0$ 的 $+0.49$ 到 $+0.55$ 变化的 $90\%$），而最远的 10 个状态轻微地朝负方向漂移（$-0.01$ 到 $-0.06$，255 个状态中有 $6$–$15$ 个*向下*移动），查表则在 $s_0$ 处移动 $+0.50$，在其他所有位置移动 $0.000000$。
:::

::: {.slide title="可视化表格隔离与网络耦合"}
[函数近似的双刃剑]{.kicker}

画出价值函数在 $x_0$ 处一次 $+0.50$ 更新前后的 1D 切片，可以说明为什么神经强化学习既强大又脆弱：

![](../img/mdl-rl-table-vs-network.svg){.nostretch width=62%}

- **泛化（$x_0$ 周围的正向突起）：** 在 $x_0$ 处的经验无须访问就能立刻为附近状态提供信息。
- **干扰与致命三要素：** 拟合由直立 CartPole 状态组成的批会改变大倾角处的 $\hat{V}_w(s)$；当它与自举和离策略数据结合时（§{sec_dqn} 的**致命三要素**；Tsitsiklis 与 Van Roy 在 1997 年证明了这种发散），全局参数耦合会让自举式价值学习发散。
:::

::: {.slide title="综合：第 §{num:chap_reinforcement_learning} 章与第 §{num:chap_deep_rl} 章的路线图"}
[每个方法学什么、消费哪些数据]{.kicker}

第 §{num:chap_reinforcement_learning} 章和第 §{num:chap_deep_rl} 章中的每个算法都由两条轴定位：**它参数化什么对象**（价值、策略或动力学模型），以及**哪种数据分布驱动它的更新**：

::: {.cols .vc}
::: {.col}
- **实线框（第 §{num:chap_reinforcement_learning} 章）：** 在 $P$ 上的精确动态规划、表格型 TD（Q-learning/SARSA）、多臂老虎机（UCB/Thompson）、模仿学习（BC/DAgger）、最优控制（LQR/iLQR/MPC），以及在策略的蒙特卡洛策略梯度（REINFORCE/RLOO/GRPO）。
- **虚线框（第 §{num:chap_deep_rl} 章）：** 自举式演员-评论家（A2C）、带裁剪的批复用（PPO）、基于经验回放缓冲区的价值网络（DQN、SAC）、学得的动力学模型，以及悲观的离线强化学习。
:::

::: {.col .fig}
![](../img/mdl-rl-roadmap.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="概念检验：强化学习中的函数近似"}
[检验你的理解]{.kicker}

检验你对时间限制自举、高斯得分与路径梯度的理解：

1. **截断自举：** 在一个 500 步的 CartPole 回合的第 $t = 490$ 步（$\gamma = 0.99$），所有直立状态都有 $\hat{V}_w(s) \approx 100$，未自举的剩余回报 $\hat{G}_{490}$ 是多少，自举后的目标 $y_{490}$ 又是多少？
2. **高斯探索的衰减：** 在高斯得分 $\partial_{\log\sigma} \log \pi_\theta(a \mid s) = z^2 - 1$ 下，为什么当均值网络 $\mu_\theta(s)$ 收敛到最优动作 $a^*(s)$ 时 $\sigma$ 会自动缩小？
3. **不连续奖励上的得分与路径：** 如果检查器支付阶跃函数奖励 $Q(a) = \mathbf{1}(a > 1)$，路径估计量 $\mathbb{E}[Q'(\mu + \sigma z)]$ 返回什么梯度，而为什么得分函数估计仍然有效？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 不做自举时，$\hat{G}_{490} = \sum_{k=0}^9 0.99^k = (1 - 0.99^{10})/0.01 \approx 9.56$，给出虚假的负优势 $9.56 - 100 = -90.44$。加上 $\gamma^{10}\hat{V}_w(s_{500}) = 0.99^{10}(100) \approx 90.44$ 后，$y_{490} \approx 100.0$，优势回到零。
2. 一旦 $\mu_\theta(s) \approx a^*(s)$，靠近均值的样本（$|z| < 1$，此时 $z^2 - 1 < 0$）回报最高，得到正的优势权重 $\tilde{w}_t > 0$，而远离的样本（$|z| > 1$）得到负权重——两者都把 $\log\sigma$ 往下推。
3. 因为除 $a = 1$ 处的跳跃外处处 $Q'(a) = 0$，路径估计量对每个样本都返回 $0$，完全失效；得分函数估计求导的是 $\log \pi_\theta(a)$ 而不是 $Q(a)$，对不连续奖励仍然无偏。
:::
:::

::: {.slide title="小结：从表格型强化学习到函数近似"}
[要点回顾]{.kicker}

| 组件 | 数学形式 | 作用与系统行为 |
|:--|:--|:--|
| **切线核** | $k(s, s_0) = \nabla_w \hat{V}_w(s)^\top \nabla_w \hat{V}_w(s_0)$ | 决定 $s_0$ 处的一步如何泛化到附近的 $s$，又如何干扰远处 |
| **截断自举** | $y_t = \hat{G}_t + (1 - \textrm{term}_T)\gamma^{T-t}\hat{V}_w(s_T)$ | 在回合撞上时钟限制时恢复未被记录的未来价值 |
| **代理损失** | $L(\theta) = -\frac{1}{N}\sum_t \tilde{w}_t \log \pi_\theta(a_t \mid s_t)$ | 通过自动微分生成 $-\hat{g}$；其标量值 $-s_{\log\pi}\textrm{corr}$ 并不跟随回报 |
| **高斯策略** | $\pi_\theta(a \mid s) = \mathcal{N}(a;\; \mu_\theta(s), \sigma^2)$ | 通过 $\partial_\mu \log\pi = z/\sigma$ 与 $\partial_{\log\sigma}\log\pi = z^2 - 1$ 为连续动作计分 |
| **路径梯度** | $\nabla_\mu \mathbb{E}[Q(a)] = \mathbb{E}_{z \sim \mathcal{N}(0, 1)}[Q'(\mu + \sigma z)]$ | 方差比得分函数低 $20\times$，但需要一个可微的评论家 $Q_w$ |
:::

