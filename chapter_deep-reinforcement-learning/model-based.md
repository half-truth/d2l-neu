# 学到的模型与规划
:label:`sec_model_based`

Soft actor-critic 在几千次转移后把钟摆摆起，而它对每一次转移的用法都一样：作为评论家一次回归的目标——奖励加上下一状态的折扣价值。一次转移记录的信息不止于此。它展示了钟摆在某个力矩下如何运动，而这次运动背后的物理规律在每一次经过时都相同。一个被推过几次秋千的孩子，能说出秋千片刻后会在哪里，以及要推多重才能把它送得更高。智能体能否只凭几百步就学到钟摆的物理规律，并在没有评论家、没有策略的情况下规划出摆起的路径？

:numref:`sec_qlearning` 在湖面上做过这件事。它把见过的转移计数成一个估计模型，并在这个估计上做价值迭代，把它当作精确模型。:numref:`sec_optimal_control` 则在 Pendulum 的连续状态上规划：在 iLQR 中对已知物理求导，并用滚动时域的模型预测控制（Model Predictive Control，MPC）在每一步重新规划。当物理规律未知时，Pendulum 的连续状态无法计数，于是回归取代了计数：网络学会从当前状态和力矩预测下一状态与奖励。滚动时域搜索取代了价值迭代或 iLQR：智能体在学到的模型中尝试许多力矩序列，并执行最好序列的第一个力矩。Sutton 的 Dyna 架构早在 1990 年就把学到的模型与规划结合起来 :cite:`Sutton.1990`，而以这种方式搜索的神经网络模型能用几分钟的经验控制仿真机器人 :cite:`Nagabandi.Kahn.Fearing.ea.2018`。

模型让智能体用计算代替经验：每一个真实步之后都可以跟上数千个想象步。搜索也可以从策略给出的建议出发，再把结果教给策略。AlphaZero 和 MuZero 就是这样学会了超越人类水平的棋类游戏 :cite:`Silver.Hubert.Schrittwieser.ea.2018,Schrittwieser.Antonoglou.Hubert.ea.2020`，而由学到的策略引导的搜索，也是语言模型在测试时花费额外计算的一种方式。本节中，我们用一个随机回合拟合 Pendulum 的模型，测量它的误差如何沿一条规划增长，用它来做规划，并把搜索变成一个更好的策略。有一个问题贯穿始终：一个模型在离它的数据多远的地方仍可信任？

```{.python .input #model-based-setup}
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

```{.python .input #model-based-learned-models-and-planning}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #model-based-learned-models-and-planning}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #model-based-learned-models-and-planning-1}
%%tab pytorch, jax
import gymnasium as gym
```

```{.python .input #model-based-learned-models-and-planning-2}
%%tab pytorch
torch.set_num_threads(1)
```

## 从数据得到的动力学模型

### 用回归取代计数

Pendulum（`Pendulum-v1`）是 :numref:`sec_optimal_control` 中以已知物理引入的连续控制基准，并在 :numref:`sec_deeprl` 和 :numref:`sec_sac` 中以无模型方法处理过。钟摆悬挂在一个由电机驱动的支点上；状态为 $s = (\cos\vartheta, \sin\vartheta, \dot\vartheta)$，其中 $\vartheta$ 是相对竖直向上的角度，动作是力矩 $a \in [-2, 2]$。每一步给出的奖励为 $-(\vartheta^2 + 0.1\,\dot\vartheta^2 + 0.001\,a^2)$，其中 $\vartheta$ 被折返到 $[-\pi, \pi]$，一个回合持续 200 步。静止悬在最低点的钟摆每步损失 $\pi^2 \approx 9.9$，每个回合约 $2{,}000$；随机力矩约损失 $900$ 到 $1{,}700$；能把钟摆摆起并保持平衡的控制器会越过 :numref:`sec_optimal_control` 和 :numref:`sec_deeprl` 的 $-200$ 门槛，根据起始位置不同，损失在零到几百之间。

环境的*模型*预测环境会做什么。我们用 $\hat f_\phi$ 表示一个参数为 $\phi$ 的网络，它把状态与动作映射到预测的下一状态和奖励，

$$(\hat s', \hat r) = \hat f_\phi(s, a).$$

在湖面上，模型是一张频率表，每一项只根据对它自己那个状态--动作对的访问来估计。网络在各状态间共享参数，因此某个角度上的一次转移也会教会模型关于附近角度的知识。我们在存储的转移 $(s_i, a_i, r_i, s'_i)$ 上用最小二乘拟合它，

$$
\min_\phi \sum_i \big\| \hat f_\phi(s_i, a_i) - (s'_i, r_i) \big\|^2.
$$
:eqlabel:`eq_model_least_squares`

拟合要求模型复现每一条存储转移中记录下的下一状态和奖励。若用表格代替网络，每一对上的极小值点就是那里观测到的结果的平均值：即 :numref:`sec_qlearning` 中的计数模型取均值后的形式。Pendulum 是确定性的，所以均值结果就是结果本身。随机环境则需要一个刻画下一状态整个分布的模型，就像湖面上的计数所提供的那样。

有两个选择让回归变得容易。网络预测状态的变化 $s' - s$ 而不是 $s'$ 本身，因为在 0.05 秒的一步里钟摆只移动一点点，而变化才是值得学习的部分。此外，每个输入与目标坐标都在存储数据上被标准化为均值零、方差一，因为这些坐标的量纲不同：余弦和正弦落在 $[-1, 1]$，角速度在 $[-8, 8]$，奖励大约在 $[-16, 0]$。若不标准化，最小二乘基本上只会拟合奖励。

先给出贯穿整节的设置：力矩上界 $c = 2$，规划深度 $n = 25$，搜索尝试的候选规划数，每次模型拟合的 Adam 步数，种子数，以及固定我们测试起始状态的那个种子。

```{.python .input #model-based-regression-in-place-of-counting-1}
%%tab pytorch, jax
c, horizon, num_cand = 2.0, 25, 500   # torque bound, depth n, candidates
fit_steps, num_seeds, test_seed = 1_000, 5, 1_000
```

数据来自完整的回合。`run_episode` 在一个*向量环境*中行动——这是 gymnasium 的容器，它让多个 Pendulum 副本同步步进，于是一次调用就能让控制器从十个起始状态同时运行。控制器就是把一批观测映射为一批动作的任意函数，而 `random_controller` 返回的是一个均匀随机抽取力矩的控制器。`score` 让控制器从十个固定起点运行一个回合，这些起点来自环境种子 1000 到 1009，并返回平均回报；它是本节中每个控制器的测试。这些转移被放入 `d2l.ReplayBufferC`，即 :numref:`sec_sac` 中带有浮点动作列的回放缓冲区。这里它只用作数组的存储；我们从不从中采样批。

```{.python .input #model-based-regression-in-place-of-counting-2}
%%tab pytorch, jax
def run_episode(envs, controller, buffer=None, seed=None, num_steps=200):
    """One episode in every environment of a vector env, acting by
    controller(obs) -> actions. Returns the returns; records transitions."""
    obs, total = envs.reset(seed=seed)[0], 0.0
    for _ in range(num_steps):
        act = controller(obs)
        next_obs, rew, term, _, _ = envs.step(act)
        for i in range(envs.num_envs if buffer is not None else 0):
            buffer.add(obs[i], act[i], rew[i], next_obs[i], float(term[i]))
        obs, total = next_obs, total + rew
    return total

def random_controller(rng, scale=c):
    """Uniformly random torques: the data of the first episode."""
    return lambda obs: rng.uniform(-scale, scale, (len(obs), 1)).astype(
        np.float32)

def score(controller, num_starts=10, seed=test_seed):
    """Mean return of a controller over ten fixed Pendulum starts."""
    envs = gym.make_vec('Pendulum-v1', num_envs=num_starts,
                        vectorization_mode='sync')
    return run_episode(envs, controller, seed=seed).mean()
```

`model_data` 把存储的转移转换成回归的输入 $(s, a)$ 与目标 $(s' - s, r)$，并给出它们的均值与标准差。

```{.python .input #model-based-regression-in-place-of-counting-5}
%%tab pytorch, jax
def model_data(buffer):
    """Inputs (s, a) and targets (s' - s, r) of the stored transitions,
    with their means and standard deviations."""
    n = buffer.size
    x = np.concatenate([buffer.obs[:n], buffer.act[:n]], -1)
    y = np.concatenate([buffer.next_obs[:n] - buffer.obs[:n],
                        buffer.rew[:n, None]], -1)
    return x, y, (x.mean(0), x.std(0) + 1e-6, y.mean(0), y.std(0) + 1e-6)
```

`DynamicsModel` 是一个多层感知机，含两个各 64 个单元的隐藏层，并使用平滑的 SiLU 激活函数（:numref:`sec_mlp`）。它把标准化统计量作为参数之外的状态的一部分保存；前向传播先标准化输入，再撤销输出的标准化，并把预测的变化加到状态上。`fit_model` 从所有存储数据重新计算统计量，然后在 256 条转移的小批量上做 Adam 步。它的优化器在 `make_model` 中与模型一起只创建一次，因此之后的每次拟合都从上次的参数继续，而不是从头开始。

```{.python .input #model-based-regression-in-place-of-counting-3}
%%tab pytorch
class DynamicsModel(nn.Module):
    """(s', r) from (s, a): an MLP that maps standardized inputs to the
    standardized change of state and reward."""
    def __init__(self, obs_dim=3, act_dim=1, hidden=64):
        super().__init__()
        d_in, d_out = obs_dim + act_dim, obs_dim + 1
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, d_out))
        self.register_buffer('mu_x', torch.zeros(d_in))   # standardization
        self.register_buffer('sd_x', torch.ones(d_in))
        self.register_buffer('mu_y', torch.zeros(d_out))
        self.register_buffer('sd_y', torch.ones(d_out))

    def forward(self, obs, act):
        x = (torch.cat([obs, act], -1) - self.mu_x) / self.sd_x
        y = self.net(x) * self.sd_y + self.mu_y   # (s' - s, r) in data units
        return obs + y[..., :-1], y[..., -1]

def make_model(seed, lr=1e-3):
    torch.manual_seed(seed)
    model = DynamicsModel()
    return model, torch.optim.Adam(model.parameters(), lr=lr)

def fit_model(model, opt, buffer, rng, num_steps=fit_steps, batch_size=256):
    """Least squares on all stored transitions, in standardized units."""
    x, y, stats = model_data(buffer)
    model.mu_x, model.sd_x, model.mu_y, model.sd_y = map(torch.as_tensor,
                                                         stats)
    mu_x, sd_x, mu_y, sd_y = stats
    x = torch.as_tensor((x - mu_x) / sd_x)
    y = torch.as_tensor((y - mu_y) / sd_y)
    for _ in range(num_steps):
        i = torch.as_tensor(rng.integers(len(x), size=batch_size))
        loss = ((model.net(x[i]) - y[i]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return float(loss.detach())
```

```{.python .input #model-based-regression-in-place-of-counting-3}
%%tab jax
class DynamicsModel(nnx.Module):
    """(s', r) from (s, a): an MLP that maps standardized inputs to the
    standardized change of state and reward."""
    def __init__(self, obs_dim=3, act_dim=1, hidden=64, rngs=None):
        d_in, d_out = obs_dim + act_dim, obs_dim + 1
        self.net = nnx.Sequential(
            d2l.Linear(d_in, hidden, rngs=rngs), jax.nn.silu,
            d2l.Linear(hidden, hidden, rngs=rngs), jax.nn.silu,
            d2l.Linear(hidden, d_out, rngs=rngs))
        self.stats = nnx.Variable((jnp.zeros(d_in), jnp.ones(d_in),
                                   jnp.zeros(d_out), jnp.ones(d_out)))

    def __call__(self, obs, act):
        mu_x, sd_x, mu_y, sd_y = self.stats.get_value()
        x = (jnp.concatenate([obs, act], -1) - mu_x) / sd_x
        y = self.net(x) * sd_y + mu_y          # (s' - s, r) in data units
        return obs + y[..., :-1], y[..., -1]

def make_model(seed, lr=1e-3):
    model = DynamicsModel(rngs=nnx.Rngs(seed))
    return model, nnx.Optimizer(model, optax.adam(lr), wrt=nnx.Param)

@nnx.jit
def model_step(model, opt, x, y):
    loss = lambda m: ((m.net(x) - y) ** 2).mean()
    value, grads = nnx.value_and_grad(loss)(model)
    opt.update(model, grads)
    return value

def fit_model(model, opt, buffer, rng, num_steps=fit_steps, batch_size=256):
    """Least squares on all stored transitions, in standardized units."""
    x, y, stats = model_data(buffer)
    model.stats.set_value(tuple(jnp.asarray(v) for v in stats))
    mu_x, sd_x, mu_y, sd_y = stats
    x, y = (x - mu_x) / sd_x, (y - mu_y) / sd_y
    step = nnx.cached_partial(model_step, model, opt)
    for _ in range(num_steps):
        i = rng.integers(len(x), size=batch_size)
        loss = step(x[i], y[i])
    return float(loss)
```

:begin_tab:`jax`
各层是 `d2l.Linear`，即这两章中所有 JAX 网络使用的初始化方式（:numref:`sec_deeprl`）。统计量存放在一个 `nnx.Variable` 中，因此下面的编译函数会在每次重新拟合后读取它们的当前值。`model_step` 是一个编译好的 Adam 步，`nnx.cached_partial` 在每次拟合时把模型和优化器绑定一次。
:end_tab:

我们从种子 0 收集一个随机力矩的回合，并用它的 200 条转移拟合模型：

```{.python .input #model-based-regression-in-place-of-counting-4}
%%tab pytorch, jax
env = gym.make_vec('Pendulum-v1', num_envs=1, vectorization_mode='sync')
rng = np.random.default_rng(0)
buffer = d2l.ReplayBufferC(200, 3, 1)
print(f'return of the random episode: '
      f'{run_episode(env, random_controller(rng), buffer, seed=0)[0]:.0f}')
model, opt = make_model(0)
print(f'final minibatch loss (standardized units): '
      f'{fit_model(model, opt, buffer, rng):.4f}')
```

这个随机回合损失约一千，而拟合结束时的损失只是目标方差的一小部分——在标准化单位下方差为 1。

### 手动推演一步

很小的训练损失并不能告诉我们模型预测了什么。我们用问题本身的单位查看该回合中的一条转移。`rollout_model` 把一个状态和一串动作送过模型，每个预测出的状态都成为下一步的输入；只有一个动作时它就是一次预测。

```{.python .input #model-based-one-step-by-hand-1}
%%tab pytorch
@torch.inference_mode()
def rollout_model(model, obs, actions):
    """Open-loop rollout in the model: obs (..., 3) and actions (..., n, 1)
    give the predicted states (..., n, 3) and rewards (..., n), numpy in
    and out."""
    s, actions = torch.as_tensor(obs), torch.as_tensor(actions)
    states, rewards = [], []
    for t in range(actions.shape[-2]):
        s, r = model(s, actions[..., t, :])
        states.append(s)
        rewards.append(r)
    return torch.stack(states, -2).numpy(), torch.stack(rewards, -1).numpy()
```

```{.python .input #model-based-one-step-by-hand-1}
%%tab jax
@nnx.jit
def _rollout_model(model, obs, actions):
    def step(s, a):
        s, r = model(s, a)
        return s, (s, r)
    _, (states, rewards) = jax.lax.scan(step, obs,
                                        jnp.moveaxis(actions, -2, 0))
    return jnp.moveaxis(states, 0, -2), jnp.moveaxis(rewards, 0, -1)

def rollout_model(model, obs, actions):
    """Open-loop rollout in the model: obs (..., 3) and actions (..., n, 1)
    give the predicted states (..., n, 3) and rewards (..., n), numpy in
    and out."""
    return jax.tree.map(np.asarray, _rollout_model(model, obs, actions))
```

:begin_tab:`jax`
`rollout_model` 在编译的 `_rollout_model` 中用 `jax.lax.scan` 运行各步，它针对输入的每种形状只编译一次，而本节只用少数几种形状调用它；结果像另一个标签页中一样以 NumPy 数组返回。
:end_tab:

```{.python .input #model-based-one-step-by-hand-2}
%%tab pytorch, jax
def angle(s):
    """Angle from upright in degrees, from states (cos, sin, velocity)."""
    return np.degrees(np.arctan2(s[..., 1], s[..., 0]))

i = 100
pred, r_hat = rollout_model(model, buffer.obs[i], buffer.act[i][None])
print('s       ', buffer.obs[i].round(4), f'a = {buffer.act[i, 0]:.4f}')
print("true s' ", buffer.next_obs[i].round(4), f'r = {buffer.rew[i]:.4f}')
print("model s'", pred[0].round(4), f'r = {r_hat[0]:.4f}')
print(f'angle error {abs(angle(pred[0]) - angle(buffer.next_obs[i])):.3f} '
      f'degrees')
```

在第 100 步，钟摆位于 $\vartheta = \operatorname{atan2}(-0.3394, -0.9407) = -2.795$ 弧度，距竖直向上约 $160$ 度，并以每秒 $5.69$ 弧度摆动，而力矩几乎为零。奖励为 $-(2.795^2 + 0.1 \cdot 5.690^2 + 0.001 \cdot 0.08^2) = -11.05$，与打印结果一致。在一步的 0.05 秒内，角度变到 $\operatorname{atan2}(-0.5789, -0.8154) = -144.6$ 度，约 $5.6 \times 0.05 = 0.28$ 弧度即 16 度，模型对这一变化的预测误差只有零点几度。它的奖励偏差不到 0.3。一步很容易：这只是对刚给模型看过的状态做一点小修正。

### 误差累积

一条规划不止一步。要给一个力矩序列打分，模型必须向前预测 25 步，而从第二步起，它的输入就是自己上一步的预测。模型只在真实状态上训练过，从未在自己略有偏差的预测上训练，因此某一步的误差会改变下一步的输入：角度上的小误差会改变重力施加的力矩，进而改变速度，再进一步改变角度。我们用*开环*推演来测量这一点——它沿着一个回合中记录的动作，让模型预测状态，并把 $k$ 步后的预测角度与记录的角度比较。

`kstep_error` 在一个回合中每个距末尾还剩 25 步的位置开始一次推演，报告 $k = 1, 5, 10, 25$ 步后角度的均方根误差；角度经过折返处理，因此 $+179$ 度与 $-179$ 度相差两度。

```{.python .input #model-based-compounding-error-1}
%%tab pytorch, jax
def kstep_error(model, buffer, first=0, ks=(1, 5, 10, 25), T=200):
    """RMS angle error (degrees) of open-loop model rollouts along the
    recorded actions, from every step of the stored T-step episodes (rows
    first onward) that leaves max(ks) steps before the episode ends."""
    n = max(ks)
    ep = lambda x: x[first:buffer.size].reshape(-1, T, *x.shape[1:])
    obs, act, nxt = ep(buffer.obs), ep(buffer.act), ep(buffer.next_obs)
    windows = lambda x: np.stack([x[:, t:t + n]
                                  for t in range(T - n + 1)], 1)
    pred = rollout_model(model, obs[:, :T - n + 1], windows(act))[0]
    d = np.radians(angle(pred) - angle(windows(nxt)))
    d = np.arctan2(np.sin(d), np.cos(d))         # wrapped to (-pi, pi]
    return [np.degrees(np.sqrt(np.mean(d[..., k - 1] ** 2))) for k in ks]
```

对五个种子中的每一个，我们用一个随机回合拟合模型，并在同一种子的另一个随机回合上测试：

```{.python .input #model-based-compounding-error-2}
%%tab pytorch, jax
models = []
print('seed   k=1    k=5   k=10   k=25   (degrees, held-out random episode)')
for seed in range(num_seeds):
    rng = np.random.default_rng(seed)
    train, test = d2l.ReplayBufferC(200, 3, 1), d2l.ReplayBufferC(200, 3, 1)
    run_episode(env, random_controller(rng), train, seed=seed)
    run_episode(env, random_controller(rng), test)
    m, o = make_model(seed)
    fit_model(m, o, train, rng)
    models.append((m, test))
    errors = kstep_error(m, test)
    print(f'{seed:4d} ' + ' '.join(f'{e:6.2f}' for e in errors))
```

在每个种子上，十步后的误差都是一步后误差的好几倍，而一步后在大多数种子上只有零点几度。25 步后的误差取决于种子，但在这些留出回合上都保持在约 20 度以内：在随机力矩下，钟摆一直在最低点附近摆动，而训练回合也是在那里走过的。等规划器把钟摆带到别处之后，我们再回到这个前提。

规划深度就像 :numref:`sec_actorcritic` 中 $n$ 步回报里的 $n$ 一样是一个旋钮。更深的规划能看到一个力矩更远处的后果；摆起需要几十步，而在钟摆升起之前就结束的规划，分不清好的蓄力序列与坏的。但每多一步，都会给预测添上模型的误差。我们取 $n = 25$ 步，即 1.25 秒，练习 :exref:`ex_model-based-horizon` 会转动这个旋钮。

## 在模型中规划

### 随机射击

在模型内部，尝试一个力矩序列只需几次矩阵乘法，不消耗任何真实步。最简单的搜索直接利用了这一点。假设钟摆静止悬在最低点。我们抽取五条各含 25 个力矩的随机序列，在上面拟合的模型中逐条推演，并把预测的奖励加起来：

```{.python .input #model-based-random-shooting-1}
%%tab pytorch, jax
rng = np.random.default_rng(0)
s = np.array([[-1.0, 0.0, 0.0]], np.float32)      # hanging down, at rest
A = rng.uniform(-c, c, (1, 5, horizon, 1)).astype(np.float32)
_, r_hat = rollout_model(model, np.repeat(s[:, None], 5, axis=1), A)
real = gym.make('Pendulum-v1').unwrapped         # the same sequences, for real
for a, ret in zip(A[0], r_hat[0].sum(-1)):
    real.reset()
    real.state = np.array([np.pi, 0.0])          # angle, velocity
    true = sum(real.step(a_t)[1] for a_t in a)
    print(f'first actions {a[:3, 0].round(2)}  predicted {ret:7.1f}  '
          f'true {true:7.1f}')
```

静止悬垂 25 步会损失约 $25 \times 9.9 \approx 247$，而这五个预测都远高于这个值，且彼此只差几分。最后一列在真实环境中从同一状态重放这五条序列。它们的损失在 223 到 242 之间：相比静止悬垂，把钟摆稍微晃离最低点能省下 5 到 24 分，而不是模型预测的 60 到 80 分。模型在每条序列上都乐观了 40 到 70 分。最可能的原因是覆盖范围。在那个随机回合里，钟摆快速扫过最低点，所以模型从未见过它几乎静止地悬在那里，于是给该状态的奖励过高。即便如此，预测回报最高的序列在真实环境中也是五条里最好的，而在候选之间选择只需要它们的排序，不需要它们的数值。五条中我们会挑那条序列并执行它的第一个力矩。在这个最小的例子里，模型能信任到什么程度已经是问题所在：它的数值是错的，但它的选择是对的。

这就是*随机射击*：抽取许多候选序列 $(a_0^{(j)}, \ldots, a_{n-1}^{(j)})$，预测它们的回报

$$\hat G^{(j)} = \sum_{t=0}^{n-1} \hat r_t^{(j)},$$

其中 $\hat r_t^{(j)}$ 是模型对候选 $j$ 第 $t$ 步的奖励，然后保留最好的一个。这个和没有折扣，因为在 25 步上取 $\gamma = 0.99$，折扣最多也只把权重改变约五分之一。只执行最好序列的第一个力矩。下一步，智能体观测真实状态并从那里重新规划。这就是 :numref:`sec_optimal_control` 中的滚动时域*模型预测控制*（MPC）——那里用钟摆已知的运动方程规划；这里的搜索则在学到的模型 $\hat f_\phi$ 内部进行。每一步重新规划，使模型的误差不会沿已执行的轨迹累积，因为下一次真实观测会在预测误差累积起来之前取代它；但规划中后几步的误差仍会影响哪个第一个力矩胜出。

`plan` 一次性为一批 $B$ 个状态完成这件事。它用高斯噪声把每个状态给定的规划扰动成 500 个候选，把给定规划本身也作为其中之一，把力矩裁剪到 $[-c, c]$，用 `rollout_model` 推演所有候选，并返回每个状态最好的序列及其预测回报。由于给定规划也是候选之一，返回的规划其预测回报绝不会低于它出发时的那个规划。一个动作要花费 $500 \times 25 = 12{,}500$ 次模型求值。

```{.python .input #model-based-random-shooting-2}
%%tab pytorch, jax
def plan(model, obs, init, rng, noise=c, num_cand=num_cand, scale=c):
    """Random shooting around a plan for each of B states: obs (B, 3), init
    (B, n, 1). Each plan is perturbed into num_cand candidates (the plan
    itself is one), all are rolled out in the model, and the candidate with
    the highest predicted return is returned with that return."""
    B = len(obs)
    A = init[:, None] + noise * rng.standard_normal(
        (B, num_cand) + init.shape[1:], dtype=np.float32)
    A[:, 0] = init
    A = np.clip(A, -scale, scale)
    s = np.repeat(obs[:, None], num_cand, axis=1)          # (B, num_cand, 3)
    ret = rollout_model(model, s, A)[1].sum(-1)            # (B, num_cand)
    best = ret.argmax(1)
    return A[np.arange(B), best], ret[np.arange(B), best]
```

### 热启动

搜索应该从哪条规划开始？在没有任何先验时，它会在每一步重新抽取随机序列。这会把一步之前找到的、大概不错的规划扔掉，并迫使搜索在每一步都从 500 条随机序列中重新找出一次摆起。于是相邻的力矩来自互不相关的规划。*热启动*则复用上一条规划：它的第一个力矩刚刚执行过，所以把剩下 24 个向前平移一步，末尾补一个零力矩，搜索再对这个平移后的规划做扰动。这样，好的规划只需找到一次，之后逐步精修即可。:numref:`fig_rl_model_planning` 展示了这样一次搜索。

![在学到的模型中用带热启动的随机射击做规划。(a) 在状态 $s_t$ 处，围绕上一条规划平移一步后得到的序列（虚线）抽取候选动作序列，经由 $\hat f_\phi$ 推演 25 步，并按预测奖励之和打分（右侧数字）；只执行最好序列的第一个动作（蓝色）。(b) 真实的下一状态与预测状态（空心圆）略有差别，规划器从它重新开始，围绕 (a) 中最好的规划平移一步后的版本展开。(c) 模型的开环误差随时域增长，这是每一步都要重新规划的一个原因。纵轴与分数来自一个示意性的一维模型，而非 Pendulum；分数把每一步的奖励相加，包含速度与力矩惩罚，因此最终离竖直向上最近的序列未必得分最高。](../img/mdl-rl-model-planning.svg)
:label:`fig_rl_model_planning`

`mpc` 用模型构造这样一个控制器。规划存放在控制器的闭包里，每个环境一条，在首次调用时创建；扰动的标准差等于力矩上界 $c = 2$。在五个种子的独立运行中，用另一组十个起点打分，我们把它与每步都抽取 500 条全新均匀随机序列的规划器做了比较。600 个真实步后，带热启动的规划器在每次运行中都得到约 $-115$ 到 $-155$，而全新的规划器为约 $-165$ 到 $-555$；1,000 个真实步后，全新规划器在每个种子上仍差 40 到 110 分。

```{.python .input #model-based-warm-starts}
%%tab pytorch, jax
def mpc(model, rng, horizon=horizon, noise=c):
    """Model-predictive control: at every step plan in the model, starting
    from the previous plan shifted by one step, and execute its first
    action."""
    plans = None
    def controller(obs):
        nonlocal plans
        if plans is None:
            plans = np.zeros((len(obs), horizon, 1), np.float32)
        shifted = np.concatenate([plans[:, 1:], np.zeros_like(plans[:, :1])],
                                 1)
        plans = plan(model, obs, shifted, rng, noise)[0]
        return plans[:, 0]
    return controller
```

### 用少数几个回合摆起

规划器需要多少真实步？`mpc_run` 从一个随机回合开始。然后重复三次：在目前所有数据上重新拟合模型，在十个测试起点上给规划器打分，再用规划器跑一个回合收集更多数据；最后再做一次拟合与打分。因此这些分数衡量的是分别由 200、400、600 和 800 个真实步构建出的规划器。

```{.python .input #model-based-swing-up-from-a-few-episodes-1}
%%tab pytorch, jax
def mpc_run(seed, num_rounds=3):
    """One random episode, then rounds of: refit the model on all data,
    score the planner on the ten test starts, collect one MPC episode."""
    env = gym.make_vec('Pendulum-v1', num_envs=1, vectorization_mode='sync')
    rng, (model, opt) = np.random.default_rng(seed), make_model(seed)
    buffer = d2l.ReplayBufferC(200 * (num_rounds + 1), 3, 1)
    run_episode(env, random_controller(rng), buffer, seed=seed)
    scores = []
    for r in range(num_rounds + 1):
        fit_model(model, opt, buffer, rng)
        scores.append(score(mpc(model, rng)))
        if r < num_rounds:
            run_episode(env, mpc(model, rng), buffer)
    return scores, buffer
```

打印结果给出了五个种子下四个收集到的回合的回报和四个分数：

```{.python .input #model-based-swing-up-from-a-few-episodes-2}
%%tab pytorch, jax
runs = [mpc_run(seed) for seed in range(num_seeds)]
print('seed  episode returns: random, MPC x 3 |'
      '  test score at 200/400/600/800 steps')
for seed, (scores, buf) in enumerate(runs):
    rets = buf.rew[:buf.size].reshape(-1, 200).sum(1)
    print(f'{seed:4d} ' + ''.join(f'{r:7.0f}' for r in rets) + '  | '
          + ''.join(f'{s:7.0f}' for s in scores))
```

什么样的分数算好？从十个测试起点看，一个能摆起并保持平衡的控制器，在最接近顶部的起点上几乎不损失，而在最低点附近的五个起点上各损失约 250 到 320，平均约 170。:numref:`sec_sac` 中的 soft actor-critic，若在每个回合后以同样方式给它的贪心演员打分，会稳定在 $-170$ 附近，并在每步一次更新时约 5,000 到 7,500 步后首次达到 $-200$。

600 个真实步（三个回合）后，规划器在每次运行中都得到约 $-165$ 到 $-215$，已接近这一水平；800 步后为约 $-170$ 到 $-195$。它在 200 到 800 个真实步后首次达到 $-200$，多数运行在 600 步时就达到了。五个种子中有三个，仅凭那个随机回合的模型就已经给出一个得分约 $-175$ 到 $-340$ 的规划器，远高于随机策略的 $-1{,}000$。另外两个种子 3 和 4 上，第一个规划器失败了，分数接近 $-1{,}500$；它最初的一两个回合也失败，但在 600 个真实步后同一个规划器成功了。

### 覆盖范围

这两个较慢的种子，正是随机回合损失最大的两个，约 $1{,}500$ 和 $1{,}700$：随机力矩从未把钟摆抬到水平线以上。我们取每个种子上只用那一个随机回合拟合出的模型，和上面误差表中一样，不过改为沿规划器自己的回合来测试，而不是第二个随机回合：

```{.python .input #model-based-coverage}
%%tab pytorch, jax
print('seed   k=1    k=5   k=10   k=25   (degrees, the planner\'s episodes)')
for seed, ((m, _), (_, buf)) in enumerate(zip(models, runs)):
    errors = kstep_error(m, buf, first=200)      # skip the random episode
    print(f'{seed:4d} ' + ' '.join(f'{e:6.1f}' for e in errors))
```

在种子 0 到 2 上，沿规划器回合的误差一开始和在随机数据上一样小，一步后只有零点几度，25 步后增长到几十度。这些回合大部分时间都在竖直向上的位置附近度过，那里钟摆不稳定，预测角度上的一点小误差就决定它倒向哪一侧。在种子 3 和 4 上，一步后误差就有好几度，五步后达到几十度。模型在数据到过的地方准确，在别处则是错的。在湖面上，一对从未尝试过的状态--动作对在计数模型看来毫无价值；而这里网络会外推到它从未见过的上半圆，且外推是错的。修复它的正是规划器那些失败的尝试：一次摆起的尝试，哪怕失败了，也会把钟摆带到比随机力矩更高的位置，并记录那里发生的事。下一次拟合时模型就有了来自那些状态的数据，基于它构建的规划也就奏效了。规划器没有任何显式的探索规则却在探索，因为它走向模型承诺有奖励的地方，而模型在它出错的地方被纠正。

### 真实一步的代价

规划器在 200 到 800 个真实步后首次达到 $-200$。在同样的分数（十个测试起点的均值）上，soft actor-critic 在每环境步一次梯度更新时约 5,000 到 7,500 个真实步后才首次达到 $-200$，在每环境步十次梯度更新时约 1,600 到 4,000 步。这些都是 :numref:`sec_sac` 代码的运行，带着它学到的温度，每种设置五个种子，且计数包含了它最初一千步的随机预热。按环境步数衡量，规划器所需的步数大约比前者少一个数量级，比后者少几倍。

另一个维度是计算。规划器的每个动作都是一次搜索：12,500 次模型求值，对这个小网络在单个 CPU 核上只需几毫秒，而每个回合还要增加一次一千个 Adam 步的重新拟合。soft actor-critic 每个真实步对三个小网络做一次或十次梯度更新，行动时只需其演员的一次前向传播。真实机器人还必须在它的控制周期内完成搜索，这里是 0.05 秒。模型并没有让学习变得免费。它把代价从经验——这在机器人上很稀缺——转移到了计算，而计算在机器人的控制器上同样稀缺。

## 搜索作为策略改进

### 由演员引导的搜索

规划器没有策略。每个动作都需要一次完整的搜索，而它找到的东西除了通过模型和上一步平移后的规划之外，都不会被记住。策略网络一次前向传播就能行动，并能跨状态泛化，但它必须被训练，而 :numref:`sec_sac` 需要几千步才能通过评论家训练出一个。能不能反过来让搜索来训练策略？

让搜索从策略自己的规划出发。设演员是一个把状态映射为力矩的网络 $\bar a_\theta(s)$。在模型中，演员从状态 $s$ 出发的规划，就是它沿自己预测的轨迹所选择的力矩序列：$a_0 = \bar a_\theta(s)$，由 $\hat f_\phi(s, a_0)$ 得到 $\hat s_1$，$a_1 = \bar a_\theta(\hat s_1)$，如此持续 $n$ 步。`actor_plan` 为一批状态计算这个规划。`improve` 把这条规划交给 `plan`，取代上一步平移后的规划，仍用同样的 500 个候选和同样的扰动，并返回最好候选的第一个力矩。

```{.python .input #model-based-search-seeded-by-the-actor}
%%tab pytorch, jax
def actor_plan(model, actor, obs, horizon=horizon):
    """The actor's own deterministic plan for each state, imagined in the
    model: (B, n, 1)."""
    acts = []
    for _ in range(horizon):
        acts.append(actor.act_greedy(obs))
        obs = rollout_model(model, obs, acts[-1][:, None])[0][:, 0]
    return np.stack(acts, 1)

def improve(model, actor, obs, rng, noise=c):
    """Search seeded by the actor: the best first action for each state."""
    return plan(model, obs, actor_plan(model, actor, obs), rng, noise)[0][:, 0]
```

由于演员自己的规划也是候选之一，搜索返回的动作，其规划的预测回报至少与演员的规划一样高。在模型内、在 $n$ 步范围内，由策略引导的搜索绝不比该策略差。这正是 :numref:`subsec_vi_policy_iteration` 中策略迭代的贪心步：它在每个状态选择一个至少不差于当前策略的动作，裁判是策略自己的价值；这里的裁判则是模型对未来 25 步的预测。这个保证只在模型内部、只在该时域内成立。错误的模型可能认可一个更差的动作，而一条在 25 步后结束的规划无法评估之后发生的事。

### 蒸馏到演员中

如果搜索优于演员，我们就可以训练演员去模仿搜索。这就是 :numref:`sec_imitation` 中的行为克隆，只不过专家是搜索：用 `improve` 给状态打标签，并用平方误差把演员的力矩回归到标签上，因为力矩是连续的。演员是 :numref:`sec_sac` 中的 `d2l.SquashedGaussianPolicy`，一个两层网络，其高斯均值经 $c \tanh$ 压缩进力矩范围；我们只训练它压缩后的均值 $\bar a_\theta(s) = c \tanh \mu_\theta(s)$，其中 $\mu_\theta$ 与那里一样是高斯均值，也正是其 `act_greedy` 返回的值。`make_actor` 用 Adam 优化器构建演员，`distill` 对这个回归做 1,000 个 Adam 步。

```{.python .input #model-based-distillation-into-the-actor-1}
%%tab pytorch
def make_actor(seed, lr=1e-3):
    actor = d2l.SquashedGaussianPolicy(3, 1, scale=c, seed=seed)
    return actor, torch.optim.Adam(actor.parameters(), lr=lr)

def distill(actor, opt, obs, labels, rng, num_steps=1_000, batch_size=256):
    """Regress the actor's mean action, scale * tanh(mean), onto labels."""
    obs, labels = torch.as_tensor(obs), torch.as_tensor(labels)
    for _ in range(num_steps):
        i = torch.as_tensor(rng.integers(len(obs), size=batch_size))
        a = actor.scale * torch.tanh(actor.policy(obs[i])[0])
        loss = ((a - labels[i]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return float(loss.detach())
```

```{.python .input #model-based-distillation-into-the-actor-1}
%%tab jax
def make_actor(seed, lr=1e-3):
    actor = d2l.SquashedGaussianPolicy(3, 1, scale=c, seed=seed)
    return actor, nnx.Optimizer(actor, optax.adam(lr), wrt=nnx.Param)

@nnx.jit
def distill_step(actor, opt, obs, labels):
    loss = lambda m: ((m.scale * jnp.tanh(m.policy(obs)[0]) - labels)
                      ** 2).mean()
    value, grads = nnx.value_and_grad(loss)(actor)
    opt.update(actor, grads)
    return value

def distill(actor, opt, obs, labels, rng, num_steps=1_000, batch_size=256):
    """Regress the actor's mean action, scale * tanh(mean), onto labels."""
    step = nnx.cached_partial(distill_step, actor, opt)
    for _ in range(num_steps):
        i = rng.integers(len(obs), size=batch_size)
        loss = step(obs[i], labels[i])
    return float(loss)
```

:begin_tab:`jax`
`distill_step` 是这个回归的一个编译好的 Adam 步，由 `nnx.cached_partial` 在每次调用 `distill` 时把它与演员及其优化器绑定一次，就像 `model_step` 被绑定到模型上那样。
:end_tab:

`search_and_distill` 的每一轮（:numref:`fig_rl_search_distill`）都重新拟合模型，用搜索给随机抽取的 200 个存储状态打标签，把这些标签蒸馏进演员，再收集一个用搜索行动的真实回合。只有当前这一轮的标签用于训练演员；更早轮次的标签不保留。用搜索行动使每个回合都达到当前模型与演员所能达到的最好水平，于是数据能够到达一个好的控制器会访问的状态。若再加上一个同时预测各状态价值的网络、在离散动作上做的树搜索，以及一个跨多局保存搜索目标的缓冲区，这个“用搜索行动、打标签、蒸馏”的循环就是 AlphaZero 的循环。

![搜索与蒸馏的一轮。模型在所有存储的转移上重新拟合；由演员引导的搜索给 200 个存储状态打标签；演员被回归到这些标签上；再用搜索行动收集一个真实回合，为下一轮提供新的转移。](../img/mdl-rl-search-distill.svg)
:label:`fig_rl_search_distill`

这个循环逐轮记录：用搜索收集的那个回合的回报，以及完全不用搜索、仅由演员单独行动的分数；最后再在十个起点上给用搜索行动打分。两条曲线衡量的是不同的东西。第一条是每轮一个训练回合，其起点取决于该回合恰好从哪里开始，因此它随起始状态变化，也随智能体变化；一个特别难的起点会表现为一次下坠。第二条是十个测试起点的均值，也就是本节其他地方一直使用的分数。

```{.python .input #model-based-distillation-into-the-actor-2}
%%tab pytorch, jax
def search_and_distill(seed, num_rounds=8, num_labels=200):
    """One random episode, then rounds of: refit the model, label stored
    states with the search, regress the actor onto the labels, collect one
    episode acting with search. Returns per round the collected return and
    the actor's score alone, and the final score acting with search."""
    env = gym.make_vec('Pendulum-v1', num_envs=1, vectorization_mode='sync')
    rng, (model, opt) = np.random.default_rng(seed), make_model(seed)
    actor, actor_opt = make_actor(seed)
    buffer = d2l.ReplayBufferC(200 * (num_rounds + 1), 3, 1)
    run_episode(env, random_controller(rng), buffer, seed=seed)
    search = lambda obs: improve(model, actor, obs, rng)
    rounds = []
    for _ in range(num_rounds):
        fit_model(model, opt, buffer, rng)
        obs = buffer.obs[rng.choice(buffer.size, num_labels, replace=False)]
        distill(actor, actor_opt, obs, search(obs), rng)
        rounds.append([run_episode(env, search, buffer)[0],
                       score(actor.act_greedy)])
    return np.array(rounds), score(search)
```

八轮从一个随机回合开始，因此第 $r$ 轮的演员已经见过 $200 r$ 个真实步。我们运行三个种子，并画出中位数及种子间的范围：

```{.python .input #model-based-distillation-into-the-actor-3}
%%tab pytorch, jax
results = [search_and_distill(seed) for seed in range(3)]
rounds = np.array([r for r, _ in results])
d2l.plot_curves({'episode acting with search': rounds[:, :, 0],
                 'actor alone, ten starts': rounds[:, :, 1]},
                'real environment steps', 'return',
                x=200 * np.arange(1, 9), reference=-200)
print('final score on the ten starts, acting with search:',
      ' '.join(f'{s:.0f}' for _, s in results))
```

### 搜索与蒸馏的轮次

用搜索行动时，所示三次运行中的每一次都在两到三轮内把钟摆摆起，八轮后在十个起点上得到约 $-185$ 到 $-245$，在多数运行中都接近上文带热启动的规划器。演员单独行动在每次运行上都有进步，从第一轮后的约 $-900$ 到 $-1{,}600$ 变为第八轮后的约 $-190$ 到 $-1{,}100$，但它的分数可能从一轮到下一轮下跌几百分。网络学到了搜索所知道的一部分；单独行动时，它仍有所欠缺。

这些运行没有说明它为何欠缺，可能有三个原因。第一个是 :numref:`sec_imitation` 在湖面上测量过的分布偏移。标签从存储状态中抽取，除随机回合外，这些都是搜索访问过的状态。一个模仿得不完美的演员，在单独行动时会漂移到标签稀少的状态，并在那里让误差累积。DAgger（:numref:`subsec_il_dagger`）在湖面上通过给学习者自己的状态打标签修复了这一点。第二个是训练集的大小：每轮只用 200 个新标签训练演员，并丢弃更早的标签，而 DAgger 把所有轮次的标签聚合起来，AlphaZero 则把搜索目标保存在缓冲区里。第三个是标签本身：每个标签都是 500 个随机候选中最优者的第一个力矩，是一个带噪声的目标。练习 :exref:`ex_model-based-dagger` 把前两个原因分开。AlphaZero 在测试时也会搜索，因此它的网络只需把搜索的起点做好。于是搜索与网络相互促进：更好的演员引导出更好的搜索，更好的搜索又教会演员。

### 把想象的转移当作数据

模型也可以为没有规划器的学习者提供数据。Dyna :cite:`Sutton.1990` 把真实步与在模型采样出的转移上的更新交错进行，而基于模型的策略优化（model-based policy optimization，MBPO） :cite:`Janner.Fu.Zhang.ea.2019` 为 soft actor-critic 做了这件事：每隔几百步重新拟合模型，从回放缓冲区中的状态出发，让当前演员在模型里推演几步，并用这些想象的转移填满每个训练批的大部分（:numref:`fig_rl_branched_rollouts`）。想象的数据想要的有多少就有多少，只受计算限制。然而模型的误差会进入评论家的目标，而短推演正是 MBPO 限制上文所测误差累积的办法。

![示意性画出的分支推演。短的想象推演（橙色虚线），这里每条为三个模型步，从回放缓冲区中的真实状态（蓝色）出发，因此模型的误差——阴影带——只在几步内累积。从第一个状态出发的一条长想象推演（灰色点线）则漂离了数据。](../img/mdl-rl-branched-rollouts.svg)
:label:`fig_rl_branched_rollouts`

这能减少 Pendulum 上的真实步数吗？我们运行 soft actor-critic，把温度固定为 0.2，每环境步十次梯度更新，批由 5% 的真实转移和 95% 来自三步推演的想象转移组成，每 250 步重新拟合一次模型。五个种子上，它的贪心演员在 1,500 到 3,000 步后首次达到 $-200$ 或更好；不用模型时，在同样每步十次更新下用了 1,500 到 2,500 步。这些运行使用了另一组十个固定起点，好的控制器在那组起点上损失比我们这组小，因此它们比上面引用的运行更早达到 $-200$。在更新比一致时，想象转移并没有减少真实步数。MBPO 相对每步一次更新的 soft actor-critic 所获得的大部分收益，可能来自每个真实步上额外的更新——而不需要模型的回放就能提供这些更新；一个采用高更新比、并用评论家集成来抑制这种更新比所导致的高估的无模型学习者，达到了与 MBPO 相当的样本效率 :cite:`Chen.Wang.Zhou.ea.2021`。练习 :exref:`ex_model-based-dyna` 重复了这一比较。模型在本节使用它的地方帮助最大：行动前先向前看，并把搜索变成策略。知道自己在何处不确定的模型集成、对学到的潜状态建模的模型，以及以学到的价值作为终点的搜索，把这些想法推得更远；:numref:`sec_deep_rl-further-reading` 描述了它们。

现在我们已经能用几百步拟合出动力学模型，在模型中规划，并把搜索的发现教给策略。每一步只在其自己的回合到过的地方、且只在 25 步之内信任模型，并且可以通过行动与重新拟合来检验这种信任。:numref:`sec_offline` 则拿走了行动：数据是一份固定的日志，模型或价值函数在日志之外承诺的任何东西都无法被检验。

## 小结

一条转移记录了环境如何变化，而通过最小二乘在转移上拟合出的网络 $\hat f_\phi(s, a) \to (\hat s', \hat r)$，把湖面上的计数模型推广到了连续状态。它的一步误差很小，但会沿推演累积，而且在数据从未到过的地方很大。模型预测控制在模型中搜索力矩序列，执行第一个力矩，并在下一步重新规划；借助热启动，一个由一到三个回合构建出的规划器只需几百个真实步就能把钟摆摆起，而 soft actor-critic 需要几千步，不过它的每个动作都需要几千次模型求值。由策略引导的搜索预测的回报绝不比该策略低，因此它改进了策略；把演员回归到搜索的动作上，能迁移其中一部分改进；但单独行动时，演员仍然落后。它的标签大多落在搜索的状态上、每轮数量少且有噪声，这些运行并没有说明三者中哪一个最重要。在每步更新数一致时，把想象转移当作训练数据并没有减少 soft actor-critic 的真实步数。

## 练习

1. [code] **规划的深度。** 规划器向前看 $n = 25$ 步。
    1. 在运行任何东西之前，用本节的两张误差表预测，在保持 500 个候选时，
       测试分数在 $n = 10$ 和
       $n = 50$ 下分别会怎样变化。
    1. 用两种深度各跑三个种子的 `mpc_run`，并比较 600 个真实步后的分数
       与 $n = 25$ 时的分数。
    1. 从最低点摆起需要几十步的蓄力。请通过预测回报能区分与
       不能区分什么来解释 $n = 10$ 的结果，
       并用误差表解释 $n = 50$ 的结果。一个动作的代价
       如何随 $n$ 变化？
   :exlabel:`ex_model-based-horizon`

1. [code] **需要多少随机数据。** 种子 3 和 4 需要规划器自己失败的回合，
   模型才能覆盖上半圆。
    1. 对两个种子，分别用一个、两个和五个随机回合拟合模型。报告数据中
       钟摆到达的最高点（最大的 $\cos\vartheta$），以及沿规划器回合的每个
       模型的 25 步误差，
       与覆盖范围表中的做法一致。
    1. 一个仅由随机数据构建的规划器，
       要从大多数测试起点摆起需要多少个随机回合？
       与规划器自己的回合所需的 600 步比较，并解释
       这一差异。
   :exlabel:`ex_model-based-data`

1. [code] **交叉熵方法。** *交叉熵方法*
   :cite:`Rubinstein.Kroese.2004` 每个动作重复多次随机射击，
   并把采样分布重新拟合到最好的候选上。
    1. 修改 `plan`，让它运行五轮：每轮之后，把规划中每个力矩的均值与
       标准差设为 500 个候选中最好 50 个的均值与标准差，
       并从这个高斯分布中抽取下一批 500 个。
    1. 把 600 个真实步后的测试分数和每个动作的模型求值次数，
       与本节带热启动的随机射击做比较。
    1. 在不用热启动的情况下运行该方法，
       每一步都从力矩均值为零、标准差为 $c$ 的分布开始。
       单步内的精修能否取代跨步的精修？
   :exlabel:`ex_model-based-cem`

1. [code] **用分歧作为信任信号。** ● 模型集成能指出它在何处不知道
   :cite:`Chua.Calandra.McAllister.ea.2018`。
    1. 对种子 3 和 4，用不同种子在随机回合上拟合
       三个模型。沿规划器的回合，
       比较三个模型的分歧（它们预测角度的标准差）
       与它们均值预测在 1、5 和 25 步后的误差。
       分歧大是否意味着误差大？
    1. 对 `plan` 中的每个候选打分：用三个模型的平均预测回报，
       减去 $\kappa$ 乘以其各步分歧之和，其中
       $\kappa \in \{0, 1, 10\}$。种子 3 和 4 的第一个 MPC 回合
       会怎样变化？
    1. 用 $-\kappa$ 重复第 (b) 问，即把分歧当作奖励。哪种符号适合
       仍能收集数据的智能体，哪种适合不能收集数据的智能体？
   :exlabel:`ex_model-based-ensemble`

1. [code] **在演员自己的状态上打标签。** ● 本节的循环用搜索行动收集回合，
   并且每轮只在该轮的 200 个标签上
   训练演员。
    1. 仍用搜索收集数据，但把标签聚合起来：
       把每轮打过标签的状态与力矩追加到一个不断增长的集合中，
       并在整个集合上蒸馏演员。运行五个种子，
       把演员每轮的分数与本节的结果比较。
    1. 现在每轮都用演员单独收集回合，
       即 `actor.act_greedy`，用 `improve` 给演员回合中的状态
       打标签，并按第 (a) 问那样聚合标签。
       这就是 :numref:`sec_imitation` 中的 DAgger，
       只不过专家是搜索。三个版本中哪一个让演员更稳定？
       这一比较对正文所列举的原因说明了什么？
    1. 在某些种子上，DAgger 版本可能始终
       无法把钟摆摆起。检查这样一次运行的数据，
       并用本节的覆盖范围表解释其失败。
       这两种收集数据的方式可以怎样结合？
   :exlabel:`ex_model-based-dagger`

1. [extended] **为 soft actor-critic 准备想象转移。** ●● 基于模型的策略优化
   :cite:`Janner.Fu.Zhang.ea.2019` 在模型想象出的转移上训练 soft
   actor-critic。
    1. 把 :numref:`sec_sac` 中的 `train_sac` 复制到你的 notebook。
       预热之后，每 250 个环境步，在回放缓冲区上重新拟合一个
       `DynamicsModel`，并从缓冲区抽取 2,000 个状态，
       让当前演员在模型中推演三步。把最近四次拟合产生的想象转移
       保存在第二个 `d2l.ReplayBufferC` 中，
       并从其中抽取每个批的 95%。
    1. 在每环境步十次更新下，运行五个种子各 4,000 步，
       并每 250 步在十个测试起点上给贪心演员打分。用同样的种子
       运行对照组——不含模型的同一循环。报告每次运行首次达到
       $-200$ 或更好分数的步数。
    1. 对照组为什么必须使用相同的每环境步更新次数？
       用每步一次更新重复两组实验，
       并解释其差异。
    1. 把推演长度改为一步和十步。本节的误差表预测哪个结果？
       你又观察到了什么？
   :exlabel:`ex_model-based-dyna`

1. [code] **带价值函数的前瞻。** 本节的规划器在一个固定时域内
   累加奖励，而忽略它之后发生的事。有了价值函数，
   时域可以缩短为一步。
    1. 在 CartPole 上，用一个四维状态的 `DynamicsModel` 对
        5,000 条随机动作的转移做拟合；让杆的角度与小车的位置
        按 CartPole 的已知规则决定终止。
    1. 把 :numref:`sec_dqn` 中的 DQN 训练 10,000 步，并用两种方式贪心行动：
       按 $\operatorname{argmax}_a Q(s, a)$，以及按一步前瞻
       $\operatorname{argmax}_a \big[\hat r(s, a) + \gamma \max_{a'} Q(\hat s'(s, a), a')\big]$。
       对五个种子比较 20 个回合的回报。
    1. 在训练 40,000 步后重复上述实验。前瞻何时有帮助？
       模型的误差何时超过它带来的收益？
   :exlabel:`ex_model-based-cartpole`

[Discussions](https://d2l.discourse.group/t/36872)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §15.6]{.kicker}

基于模型的深度强化学习：学到的世界模型与规划<br>**动力学回归 · 推演误差累积 · 随机射击 MPC · 热启动 · 策略蒸馏 · Dyna 与 MBPO**
:::
:::

::: {.slide title="为什么每次转移教给的不止一个标量价值"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **更丰富的监督信号：** 无模型的 SAC 从每一步只提取一个一维标量评论家目标 $y_t \in \mathbb{R}$，而世界模型则回归到完整的四维物理向量 $(s_{t+1} - s_t, r_t) \in \mathbb{R}^4$ 上。
- **从几千步到几百步：** 在学到的动力学模型 $\hat{f}_\phi$ 中规划，只需 **1 到 3 个回合（$200$–$600$ 个真实步）** 就能把 Pendulum 摆起。
:::

::: {.col .fig .big}
@fig:ch15-drl-scalar-vs-physics
:::
:::
:::

::: {.slide title="用最小二乘拟合神经动力学模型"}
[世界模型回归]{.kicker}

::: {.cols .vc}
::: {.col}
$$\min_{\phi} \sum_{i=1}^{N} \big\|\hat{f}_\phi(s_i, a_i) - (s'_i, r_i)\big\|^2$$

- **1. 预测状态增量（$s' - s$）：** 在 $\Delta t = 0.05\text{ s}$ 内，$s' \approx s$；用残差连接 $\hat{s}' = s + \Delta\hat{s}$ 预测残差 $\Delta s = s' - s$，可把容量集中在变化上。
- **2. 坐标标准化：** 对每个输入与目标维度做 Z 分数标准化，可防止高方差的奖励 $r \in [-16.2, 0]$ 主导 $L_2$ 损失。
:::

::: {.col .fig}
@fig:ch15-drl-delta-residual-net
:::
:::
:::

::: {.slide title="DynamicsModel 的架构与标准化" only="pytorch"}
[模型实现]{.kicker}

`DynamicsModel` 使用一个含 $64$ 个平滑 `SiLU` 单元的两层 MLP，并把数据集的标准化统计量 $(\mu_x, \sigma_x, \mu_y, \sigma_y)$ 直接存放在模块内部：

@-model-based-regression-in-place-of-counting-3[1-13]
:::

::: {.slide title="DynamicsModel 的架构与标准化（续）" only="pytorch"}
[模型实现]{.kicker}

`forward` 把网络输出映射回数据单位，`make_model` 把模型与它的 Adam 优化器配对：

@-model-based-regression-in-place-of-counting-3[14-23]
:::

::: {.slide title="DynamicsModel 的架构与标准化（拟合）" only="pytorch"}
[模型实现]{.kicker}

`fit_model` 把数据统计量复制到模块中，然后在标准化的输入与目标上回归网络：

@model-based-regression-in-place-of-counting-3[24-]
:::

::: {.slide title="DynamicsModel 的架构与标准化" only="jax"}
[模型实现]{.kicker}

`DynamicsModel` 使用一个含 $64$ 个平滑 `SiLU` 单元的两层 MLP，并把数据集的标准化统计量 $(\mu_x, \sigma_x, \mu_y, \sigma_y)$ 直接存放在模块内部：

@-model-based-regression-in-place-of-counting-3[1-12]
:::

::: {.slide title="DynamicsModel 的架构与标准化（续）" only="jax"}
[模型实现]{.kicker}

`__call__` 把网络输出映射回数据单位；`make_model` 与编译的 `model_step` 搭建起训练：

@-model-based-regression-in-place-of-counting-3[13-28]
:::

::: {.slide title="DynamicsModel 的架构与标准化（拟合）" only="jax"}
[模型实现]{.kicker}

`fit_model` 把数据统计量复制到模块中，然后在标准化的输入与目标上回归网络：

@model-based-regression-in-place-of-counting-3[29-]
:::

::: {.slide title="单个随机回合上的一步精度"}
[单步验证]{.kicker}

仅用 **一个随机回合（$200$ 条转移）** 对 `DynamicsModel` 做 $1{,}000$ 个 Adam 步的拟合，并在物理单位下查看转移 $i = 100$：

@!model-based-regression-in-place-of-counting-4

@!model-based-one-step-by-hand-2

::: {.d2l-note}
在第 100 步（$\vartheta = -160.2^\circ$，$\dot\vartheta = 5.69\text{ rad/s}$），钟摆在 $0.05\text{ s}$ 内转过 $15.6^\circ$；学到的模型对下一角度的预测误差在 **$0.4^\circ$** 以内（$0.30^\circ$–$0.39^\circ$），对奖励（$-11.05$）的误差在 $0.25$ 以内。
:::
:::

::: {.slide title="自回归推演与模型误差累积" layout="tight"}
[时域瓶颈]{.kicker}

要评估一条含 $n = 25$ 个力矩的候选序列，模型必须**自回归地**（开环）推演，把每个预测状态 $\hat{s}_{t+1}$ 反馈为第 $t+1$ 步的输入：

@model-based-one-step-by-hand-1

:::

::: {.slide title="自回归推演与模型误差累积（续）" layout="tight"}
[时域瓶颈]{.kicker}

@!model-based-compounding-error-2

- **误差为何累积：** 模型只在真实状态上训练过，从未在自己略有扰动的预测上训练；角度上的一点小误差会改变预测出的重力力矩，进而扰动速度，并在 $k = 10 \to 25$ 步上像滚雪球一样变大。

:::

::: {.slide title="随机射击：在想象中给候选排序"}
[通过搜索规划]{.kicker}

在状态 $s$ 处，**随机射击**抽取 $J$ 条候选动作序列 $A^{(j)} = (a_0^{(j)}, \dots, a_{n-1}^{(j)})$，把所有 $J$ 条序列经由 $\hat{f}_\phi$ 并行推演，并按各自的预测 $n$ 步回报 $\hat{G}^{(j)} = \sum_{t=0}^{n-1} \hat{r}_t^{(j)}$ 打分：

@!model-based-random-shooting-1

::: {.d2l-note}
**排序与校准：** 从静止的最低点状态（$\vartheta = \pi$，在那里静止 25 步损失 $-247$）出发，模型把每条序列都高估了 $40$–$70$ 分，因为随机训练回合快速扫过了最低点——然而模型仍然**把真实世界中最好的序列排在第一位**。
:::
:::

::: {.slide title="带平移热启动的滚动时域 MPC"}
[模型预测控制]{.kicker}

::: {.cols .vc}
::: {.col}
- **滚动时域执行（MPC，§{sec_optimal_control}）：** 与 §{sec_optimal_control} 中的解析 MPC 一样，只执行胜出的 25 步规划中*第一个力矩* $a_0^\star$，观测真实的下一状态 $s_{t+1}$，并从零重新开始规划——防止开环模型误差沿真实轨迹累积。
- **热启动搜索：** 不在第 $t+1$ 步抽取 500 条全新的随机序列，而是把第 $t$ 步胜出的规划向前平移 1 步，末尾补 $0$，再用高斯噪声扰动它（$\sigma = c = 2$，并把未扰动的平移规划保留为候选 $0$）。
:::

::: {.col .fig}
![](../img/mdl-rl-model-planning.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="实现向量化的随机射击搜索"}
[搜索实现]{.kicker}

对一批 $B$ 个状态，`plan` 把一条初始 $n$ 步动作序列扰动成 `num_cand = 500` 个候选（未扰动的序列保留在索引 $0$），把力矩裁剪到 $[-c, c]$，并在一次批量的 `rollout_model` 调用中求值全部 $B \times 500 \times 25$ 步：

@model-based-random-shooting-2
:::

::: {.slide title="实现带热启动的滚动时域 MPC"}
[MPC 控制器]{.kicker}

`mpc` 在一个闭包中维护上一步胜出的规划，把它向前平移一步（`plans[:, 1:]` 后接一个零力矩），并只执行新精修规划的第一个力矩 `plans[:, 0]`：

@model-based-warm-starts

::: {.d2l-note}
在 5 个种子上、600 个真实步处，热启动把 10 起点测试回报从 $[-555, -165]$（每步都做全新随机射击）提升到 **$[-155, -115]$**。
:::
:::

::: {.slide title="用 200 到 600 个环境步把 Pendulum 摆起"}
[少回合摆起]{.kicker}

从 1 个随机回合（200 步）开始，`mpc_run` 交替执行：在所有收集到的转移上重新拟合模型、在 10 个固定测试起点上给 MPC 规划器打分、再用 MPC 收集 1 个新回合：

@!model-based-swing-up-from-a-few-episodes-2

- **10 起点基准（上限约 $\approx -170$）：** 到 **600 个真实步（3 个回合）** 时，每个种子都得到 $-165$ 到 $-215$——而且 5 个种子中有 3 个仅凭**那个随机回合（200 步）** 就已摆起。
:::

::: {.slide title="分布外外推与自我纠正"}
[覆盖范围分析]{.kicker}

为什么种子 3 和 4 在第一个随机回合（200 步）后得分约 $\sim -1{,}500$，但到 600 步时就成功了？沿规划器*后来*的摆起轨迹评估那个 200 步模型，就能看出原因：

@!model-based-coverage

::: {.d2l-note}
**通过模型乐观性实现的隐式探索：** 在种子 3 和 4 上，初始随机回合从未把钟摆抬到水平线以上，因此那个 200 步模型在上半平面 **5 步内就有 $40^\circ$–$72^\circ$ 的误差**。然而即使一次失败的 MPC 摆起，也会把钟摆推入那些未访问过的较高角度，记录下那里的真实物理，于是下一次拟合就能成功。
:::
:::

::: {.slide title="经验与计算：MPC 规划器对比 SAC"}
[系统权衡]{.kicker}

::: {.cols .vc}
::: {.col}
- **带热启动的 MPC 规划器：** 用 **$200$–$800$ 个真实步** 解决 Pendulum，但在每个测试时控制步都要求值 $500 \times 25 = 12{,}500$ 次模型（$\sim\text{ms}$）。
- **无模型 SAC（`UTD = 1` 到 `10`）：** 需要 **$1{,}600$–$7{,}500$ 个真实步**，但在测试时只需一次演员前向传播（$\sim\mu\text{s}$），因为它把规划摊销进了策略权重 $\theta$。
:::

::: {.col .fig .big}
@fig:ch15-drl-experience-vs-compute
:::
:::
:::

::: {.slide title="搜索作为策略改进算子"}
[由演员引导的搜索]{.kicker}

::: {.cols .vc}
::: {.col}
- **在 $\hat{f}_\phi$ 内部的单调改进：** 用演员自己未经扰动的推演作为 `plan` 的候选 $0$，可保证胜出候选的预测回报至少与演员的规划一样高。

@model-based-search-seeded-by-the-actor
:::

::: {.col .fig}
@fig:ch15-drl-actor-seeded-search
:::
:::
:::

::: {.slide title="把搜索标签蒸馏进演员网络" layout="tight"}
[策略蒸馏]{.kicker}

::: {.cols .vc}
::: {.col}
- **把搜索摊销进 $\pi_\theta$：** 通过 $L_2$ 损失（`distill`），把演员的确定性均值 $c\tanh\mu_\theta(s)$ 回归到 500 候选搜索动作 `improve(model, actor, obs)` 上。

:::

::: {.col .fig}
@fig:ch15-drl-search-distillation
:::
:::
:::

::: {.slide title="把搜索标签蒸馏进演员网络（代码）" layout="tight"}
[策略蒸馏]{.kicker}

@model-based-distillation-into-the-actor-1

:::

::: {.slide title="迭代的搜索与蒸馏（AlphaZero 循环）"}
[搜索与蒸馏]{.kicker}

::: {.cols .vc}
::: {.col}
- `search_and_distill` 的每轮都重新拟合 $\hat{f}_\phi$，用由演员引导的搜索 `improve` 给 200 个缓冲区状态打标签，把 $\bar{a}_\theta(s)$ 回归到这些标签上（`distill`），再收集 1 个用搜索行动的回合。
- **用搜索行动（蓝色）：** 稳定地在 $2$–$3$ 轮（$400$–$600$ 步）内摆起。
- **演员单独行动（橙色）：** 从 $-1{,}400$ 向 $-200$ 改善，但由于协变量偏移（未做 DAgger 聚合的模仿）和 500 样本射击标签的噪声，仍落后于实时搜索。
:::

::: {.col .fig}
@!model-based-distillation-into-the-actor-3
:::
:::
:::

::: {.slide title="Dyna 与 MBPO：想象转移对比高 UTD"}
[模型生成的数据]{.kicker}

::: {.cols .vc}
::: {.col}
- **短的分支推演（Janner 等，2019）：** 在 $\hat{f}_\phi$ 内从真实缓冲区状态分出 $k = 3$ 步的推演，使合成数据锚定在真实状态分布附近，不会随时域漂移。
- **匹配 UTD 的消融实验（我们的运行）：** 在匹配的 `UTD = 10` 下，含 $95\%$ 想象转移的批用了 $1{,}500$–$3{,}000$ 个真实步达到 $-200$，而仅用真实回放用了 $1{,}500$–$2{,}500$：模型并没有减少真实步数。一个无模型的高 UTD 评论家集成（REDQ，Chen 等，2021）同样达到了 MBPO 的水平。
:::

::: {.col .fig .big}
@fig:ch15-drl-mbpo-branched-rollout
:::
:::
:::

::: {.slide title="概念检查：时域、增量与集成"}
[检查你的理解]{.kicker}

请推演以下三个基于模型的设计问题：

1. **规划时域的权衡：** 在 Pendulum 上（$\Delta t = 0.05\text{ s}$），把随机射击的时域从 $n = 25$ 缩短到 $n = 5$ 会出什么问题？延长到 $n = 100$ 又会出什么问题？
2. **为什么要预测状态增量？** 为什么要训练 MLP 预测标准化残差 $(s' - s)/\sigma_{\Delta s}$，而不是直接在原始坐标中预测 $s'$？
3. **模型集成：** 如果在种子 4 的单个随机回合上，用不同的随机初始化训练一个由 $M = 5$ 个动力学网络 $\hat{f}_{\phi_1}, \dots, \hat{f}_{\phi_5}$ 组成的集成，它们的预测在哪里分歧最大？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 在 **$n = 5$（$0.25\text{ s}$）** 时，规划器过于短视，看不到在最低点蓄力会在 $20$ 步之后、接近竖直时得到回报；在 **$n = 100$（$5.0\text{ s}$）** 时，累积的开环误差使后期的预测奖励变成纯噪声。
2. 当 $\Delta t = 0.05\text{ s}$ 时，$s' \approx s$，直接预测会把大部分容量花在学习恒等映射 $s' = s$ 上；而未标准化的 MSE 由奖励 $r \in [-16, 0]$（$\text{var} \sim 20$）主导，而非 $\Delta\cos\vartheta$（$\text{var} \sim 0.01$）。
3. 这 5 个网络在下半圆（训练数据所在处）高度一致，而在未访问的上半圆**分歧很大**——这使得集成方差成为有效的认知不确定性信号（PETS；Chua 等，2018）。
:::
:::

::: {.slide title="小结：基于模型的深度强化学习"}
[关键要点]{.kicker}

| 方法 / 组件 | 数学机制 | 主要优势 | 主要局限 |
| :--- | :--- | :--- | :--- |
| **状态增量 MLP（$\hat{f}_\phi$）** | $\hat{s}' = s + \sigma_{\Delta s} f_\phi((s,a-\mu_x)/\sigma_x) + \mu_{\Delta s}$ | 从 $200$ 步中学到全局物理 | $k$ 步推演上的误差累积 |
| **随机射击 MPC** | $\operatorname{argmax}_{A^{(j)}} \sum_{t=0}^{n-1} \hat{r}_t^{(j)}$，只执行 $a_0^\star$ | 重新规划防止误差累积 | 测试时计算量大（$J \times n$ 次模型调用） |
| **平移热启动** | 把候选集中在第 $t-1$ 步的 $A^\star_{1:n}$ 周围 | 让好的多步规划跨时间延续 | 可能陷入局部轨迹模式 |
| **搜索蒸馏** | 把演员 $\bar{a}_\theta(s)$ 回归到由演员引导的 `improve(s)` | 测试时 $O(1)$ 的快速策略推断 | 除非聚合标签，否则存在协变量偏移（DAgger） |
| **Dyna / MBPO 推演** | 在短的 $k$ 步模型推演上训练评论家 | 成倍增加评论家更新的数据 | 在真实回放上匹配 `UTD` 往往同样好 |
:::
