# 从示范中学习
:label:`sec_imitation`

Basics 部分中的每个模型都从带标签的样本中学习：一张图像及其类别，一个句子及其下一个词。上一节展示了当没有人提供标签、智能体必须通过尝试糟糕的动作来找到好动作时，它会损失多少。而往往有人可以向我们示范。假设我们记录一位熟练司机在每个时刻看到的和做的事——那一刻的摄像头图像，以及随之选择的方向盘角度。我们能否像在 Fashion-MNIST 上训练分类器那样，用这些配对训练一个驾驶策略，以图像为输入、以方向盘角度为标签？

Dean Pomerleau 在 1980 年代末于卡内基梅隆大学构建了这样一个网络。他的网络 ALVINN 只有单隐藏层，把道路图像映射为行驶方向，并让一辆面包车沿道路行驶 :cite:`Pomerleau.1989`；后来一个版本通过观察人类驾驶，仅用几分钟就学会了开车 :cite:`Pomerleau.1991`。这种方法如今称为*行为克隆*。它既不需要环境模型，也不需要奖励，只需要一个其选择可以被记录的专家；它是今天从专家学习的最普遍方式：在精选的回复上微调语言模型就是行为克隆，把迄今写下的文本当作状态、把下一个词元当作动作。

Pomerleau 也看到了它的弱点。司机始终把面包车保持在车道中央，因此录音中没有路边的画面，也没有把车开回来的示范。一旦网络偏离了，它看到的是从未见过的图像，他不得不合成偏移的道路视图，并用能把面包车开回来的方向盘去标注它们。分类器在与训练数据类似的输入上被测试，而策略决定它接下来看到什么输入。本节在湖上度量这代价有多大，说明代价如何随任务长度增长，并改变数据，让专家去标注学习者自己到达的状态。

```{.python .input #imitation-setup}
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

```{.python .input #imitation-learning-from-demonstrations}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #imitation-learning-from-demonstrations}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #imitation-learning-from-demonstrations-1}
%%tab pytorch, jax
import gymnasium as gym
```

## 行为克隆

一条*示范*是从专家那里记录下来的轨迹。行为克隆只保留专家访问过的状态和在那里采取的动作；它不使用奖励，也不使用转移模型。在湖上，专家就是价值迭代在 :numref:`sec_valueiter` 中算出的最优策略 $\pi^*$，因此在本节中 $\pi^*$ 既指最优策略，也指专家。我们使用平静的冰面，那里每个命令都让智能体朝预期方向移动。专家于是每个回合都沿同样的六步路径从起点走到目标，它的状态在湖中形成一条狭窄的管道，就像 Pomerleau 录音中的车道中央。由于湖的模型是已知的，我们可以精确计算每一个成功率，并在没有采样噪声的情况下把学习者与专家作比较。

### 化为分类问题

下面的单元构建平静的湖作为 `TabularMDP`，即 :numref:`sec_mdp` 中带折扣 $\gamma$ 的数组 $P$ 与 $r$，用 `d2l.value_iteration` 求解，并从 `mdp.backup`（作用于 $V^*$ 的 Bellman 算子）读取专家：在每个状态取最优动作。`demonstrations` 在环境中滚动专家，只记录它看到什么、做了什么：

```{.python .input #imitation-the-reduction-to-classification-1}
%%tab pytorch, jax
gamma = 0.95
env = gym.make('FrozenLake-v1', is_slippery=False)
mdp = d2l.TabularMDP.from_gym(env, gamma)
V_star = d2l.value_iteration(mdp, num_iters=1000)[-1]
pi_star = mdp.backup(V_star).argmax(axis=1)

def demonstrations(env, expert, num_episodes):
    """Roll the expert; record only what it saw and what it did."""
    states, actions = [], []
    for _ in range(num_episodes):
        s, done = env.reset()[0], False
        while not done:
            states.append(s)
            actions.append(int(expert[s]))
            s, _, terminated, truncated, _ = env.step(actions[-1])
            done = terminated or truncated
    return np.array(states), np.array(actions)

demo_s, demo_a = demonstrations(env, pi_star, 3)
print(f'{demo_s.size} state-action pairs from 3 expert episodes, '
      f'covering states {np.unique(demo_s)}')
```

三个回合给出 18 个带标签的配对，同样的六对重复三次，因为在平静的冰面上每个专家回合都一样：*下*、*下*、*右*、*下*、*右*、*右*。在状态 0 与 9，*下*与*右*一样短，平局判给*下*。专家从不访问结冰的格子 1、2、3、6 和 10。

行为克隆把这些配对当作 :numref:`sec_softmax` 处理图像与标签那样对待：状态是输入，专家的动作是类别，我们通过最大化对数似然 $\sum_i \log \pi_\theta(a_i \mid s_i)$，也就是最小化交叉熵，来拟合带参数 $\theta$ 的条件分布 $\pi_\theta(a \mid s)$。我们需要的只是一个带参数的策略，以及对它取梯度步的方法。

### 策略容器

`Policy` 持有一个网络 `policy`，把状态映射为每个动作一个分数，使得 $\pi_\theta(\cdot \mid s)$ 是 $s$ 处分数的 softmax，连同一个用于其参数的 Adam 优化器 `opt_pi`。`log_prob` 对一批状态及在那里采取的动作返回 $\log \pi_\theta(a \mid s)$，正是行为克隆要最大化的量：

```{.python .input #imitation-the-reduction-to-classification-2}
%%tab pytorch
class seeded:  #@save
    """In a `with seeded(seed):` block, PyTorch's CPU generator starts from
    seed; on exit it resumes its previous state, so the seed affects only
    the draws inside the block. seed=None draws from the global stream."""
    def __init__(self, seed):
        self.seed = seed

    def __enter__(self):
        if self.seed is not None:
            self.state = torch.get_rng_state()
            torch.default_generator.manual_seed(self.seed)

    def __exit__(self, *exc):
        if self.seed is not None:
            torch.set_rng_state(self.state)

class Policy(nn.Module):  #@save
    """A policy network and its optimizer; pi(.|s) is the softmax of the
    network's outputs at s."""
    def __init__(self, policy, lr=1e-2):
        super().__init__()
        self.policy = policy
        self.opt_pi = torch.optim.Adam(policy.parameters(), lr=lr)

    def log_prob(self, obs, act):
        """log pi(a|s) for a batch of states and the actions taken there."""
        return torch.log_softmax(self.policy(obs), dim=-1) \
                    .gather(-1, act[:, None]).squeeze(-1)

    @classmethod
    def tabular(cls, num_states, num_actions, lr=0.1, seed=None):
        """One preference theta_{s,a} per state-action pair: an embedding."""
        with seeded(seed):
            policy = nn.Embedding(num_states, num_actions)
        nn.init.zeros_(policy.weight)
        return cls(policy, lr)
```

```{.python .input #imitation-the-reduction-to-classification-2}
%%tab jax
class Policy(nnx.Module):  #@save
    """A policy network and its optimizer; pi(.|s) is the softmax of the
    network's outputs at s."""
    def __init__(self, policy, lr=1e-2):
        self.policy = policy
        self.opt_pi = nnx.Optimizer(policy, d2l.shared_adam(lr),
                                    wrt=nnx.Param)

    def log_prob(self, obs, act, policy=None):
        """log pi(a|s). Gradients flow w.r.t. the module you differentiate;
        the update functions pass that module back in as `policy`."""
        policy = self.policy if policy is None else policy
        logp = jax.nn.log_softmax(policy(obs), axis=-1)
        return jnp.take_along_axis(logp, act[:, None], axis=-1).squeeze(-1)

    @classmethod
    def tabular(cls, num_states, num_actions, lr=0.1, seed=None):
        """One preference theta_{s,a} per state-action pair: an embedding."""
        rngs = nnx.Rngs(d2l.get_key() if seed is None else seed)
        return cls(d2l.Embed(num_states, num_actions, rngs=rngs,
                             embedding_init=nnx.initializers.zeros_init()),
                   lr)
```

`tabular` 构造函数是一个 softmax 回归模型：嵌入表为每一对状态--动作持有一个偏好 $\theta_{s,a}$，一个整数状态索引它的行，softmax 给出 $\pi_\theta(\cdot\mid s)$。零初始化使初始策略均匀。

:begin_tab:`pytorch`
参数 `seed` 固定本构造函数及后续构造函数所建网络的随机初始化。
`seeded` 在 `with` 块内把 PyTorch 的 CPU 生成器从 `seed` 启动，
并在之后恢复生成器的状态，
因此种子不影响构造函数之外的任何随机抽取。
:end_tab:

:begin_tab:`jax`
这张表是 `d2l.Embed`（:numref:`subsec_utils_embed`），一个 `nnx.Embed`，
其梯度是一次矩阵乘法，而不是加速器上的原子加法。
发往同一行的原子加法到达顺序各不相同，因此一步的最后几位、
乃至大步长下许多步之后的整次训练运行，
都会随每次执行而改变。
:end_tab:

环境交换 NumPy 的整数与数组，因此三个方法在边界处做转换。`act` 用调用方传入的一个 NumPy 生成器从 $\pi_\theta(\cdot \mid s)$ 采样一个动作，因此到达环境的随机性全部来自一个可见的源头。它遵循 :numref:`sec_valueiter` 中 `d2l.evaluate` 的行动协议，即对采样的回合求回报均值。`act_greedy` 返回最可能的动作，`log_prob_np` 以 NumPy 数组返回对数概率：

```{.python .input #imitation-the-reduction-to-classification-3}
%%tab pytorch
@d2l.add_to_class(Policy)  #@save
def act(self, obs, rng):
    """Sample an action; numpy in, int out, the acting protocol of evaluate."""
    with torch.inference_mode():
        probs = torch.softmax(self.policy(torch.as_tensor(obs)), -1).numpy()
    return int(rng.choice(len(probs), p=probs))

@d2l.add_to_class(Policy)  #@save
def act_greedy(self, obs, rng=None):
    """The most probable action; the same protocol as act."""
    with torch.inference_mode():
        return int(self.policy(torch.as_tensor(obs)).argmax())

@d2l.add_to_class(Policy)  #@save
def log_prob_np(self, obs, act):
    """log pi(a|s) for numpy batches of states and actions, as numpy."""
    with torch.inference_mode():
        return self.log_prob(torch.as_tensor(obs),
                             torch.as_tensor(act)).numpy()
```

```{.python .input #imitation-the-reduction-to-classification-3}
%%tab jax
@d2l.add_to_class(Policy)  #@save
def act(self, obs, rng):
    """Sample an action; numpy in, int out, the acting protocol of evaluate."""
    logits = d2l.forward_np(self.policy, obs)
    probs = np.exp(logits - logits.max())
    return int(rng.choice(len(probs), p=probs / probs.sum()))

@d2l.add_to_class(Policy)  #@save
def act_greedy(self, obs, rng=None):
    """The most probable action; the same protocol as act."""
    return int(d2l.forward_np(self.policy, obs).argmax())

@d2l.add_to_class(Policy)  #@save
def log_prob_np(self, obs, act):
    """log pi(a|s) for numpy batches of states and actions, as numpy. The
    batch is padded to a bucket length, so that each operation compiles
    once per bucket rather than once per batch length."""
    obs_p, act_p, _ = d2l.padded(obs, act)
    return np.asarray(self.log_prob(jnp.asarray(obs_p),
                                    jnp.asarray(act_p)))[:len(act)]
```

:begin_tab:`pytorch`
这三个方法在 `torch.inference_mode` 下运行，因为它们计算的东西都不做微分。
:end_tab:

:begin_tab:`jax`
`act` 与 `act_greedy` 通过 `d2l.forward_np` 运行网络；`log_prob_np` 与下面的 `policy_step` 用 `d2l.padded` 把批填充到一个桶长，使编译代码可以在批大小之间复用；`d2l.shared_adam` 给每个学习率相同的智能体同一个优化器，使编译更新共享。这些辅助函数在 :numref:`sec_utils` 中。`log_prob` 接受一个可选的 `policy` 参数，因为 `nnx.value_and_grad` 相对于它被给定的模块微分，更新时把该模块传回来。JAX 只在这种变换内部计算梯度。
:end_tab:

对于小状态集上的策略，`probs` 把整张表 $\pi_\theta(a \mid s)$ 从学习者那里读成一个数组，供本章的精确计算：

```{.python .input #imitation-the-policy-container-1}
%%tab pytorch, jax
@d2l.add_to_class(Policy)  #@save
def probs(self, num_states, num_actions):
    """pi(a|s) for every pair, as a (num_states, num_actions) numpy array."""
    s, a = np.divmod(np.arange(num_states * num_actions), num_actions)
    return np.exp(self.log_prob_np(s, a)).reshape(num_states, num_actions)
```

### 拟合克隆

拟合克隆是对 $\frac{1}{n}\sum_i w_i \log \pi_\theta(a_i \mid s_i)$ 的梯度上升，其中每个权重 $w_i$ 都等于一。`policy_step` 对一批状态、动作与权重在这个目标上取一步优化：

```{.python .input #imitation-the-reduction-to-classification-5}
%%tab pytorch
def policy_step(ac, obs, act, weight):  #@save
    """One ascent step on (1/n) sum_t w_t log pi(a_t|s_t) over a batch of
    n states and actions; the weights w arrive as numpy, that is, as data."""
    w = torch.as_tensor(weight)
    loss = -(w * ac.log_prob(torch.as_tensor(obs),
                             torch.as_tensor(act))).mean()
    ac.opt_pi.zero_grad()
    loss.backward()
    ac.opt_pi.step()
    return loss.item()
```

```{.python .input #imitation-the-reduction-to-classification-5}
%%tab jax
@nnx.jit  #@save
def _policy_pass(ac, obs, act, w, mask):
    """One step on -(1/n) sum_t w_t log pi(a_t|s_t) over the n real rows."""
    loss, grads = nnx.value_and_grad(lambda policy: -(
        mask * w * ac.log_prob(obs, act, policy)).sum() / mask.sum())(ac.policy)
    ac.opt_pi.update(ac.policy, grads)
    return loss

def policy_step(ac, obs, act, weight):  #@save
    """One ascent step on (1/n) sum_t w_t log pi(a_t|s_t) over a batch of
    n states and actions; the weights w arrive as numpy, that is, as data.
    The batch is padded to a bucket length, so the compiled pass is reused."""
    return float(_policy_pass(ac, *d2l.padded(obs, act, np.float32(weight))))
```

权重以 NumPy 数组到达，也就是说，作为数据，没有梯度流向它们。行为克隆中它们全为一。

拟合应跑多久？训练到收敛后，每个状态一行的表会精确复制那六个示范动作，在平静的冰面上克隆随后每次都走专家的路。真实的分类器并不精确：相似的输入、有限的容量与带噪声的标签会在训练分布上留下一些误差。为了给克隆这样的误差，`clone` 以单位权重调用 `policy_step`，直到 $\pi_\theta$ 与示范动作的分歧概率不超过 $\varepsilon = 0.2$（对配对取平均）。停止规则固定了 $\varepsilon$，因此本节中每个比较都保持拟合误差不变：

```{.python .input #imitation-the-reduction-to-classification-4}
%%tab pytorch, jax
def clone(mdp, states, actions, eps=0.2):
    """Behavior cloning: cross-entropy fit of pi(a|s) to the expert's
    choices (policy_step with every weight equal to one), stopped once pi
    disagrees with the demonstrated actions with probability at most eps."""
    learner = Policy.tabular(mdp.num_states, mdp.num_actions)
    weight = np.ones(len(states), np.float32)
    while 1 - np.exp(learner.log_prob_np(states, actions)).mean() > eps:
        policy_step(learner, states, actions, weight)
    return learner

bc = clone(mdp, demo_s, demo_a)
pi_bc = bc.probs(mdp.num_states, mdp.num_actions)
for s in (9, 10):
    print(f'clone pi(.|s={s}): {np.round(pi_bc[s], 3)}')
```

十四个 Adam 步把分歧降到 0.182。每个被示范的状态出现得一样频繁，收到同样的梯度，所以六行中的每一行都以 0.818 的概率落在专家的动作上、以 0.061 的概率落在其余三个动作上，如状态 9 的行所示。状态 10 从未被示范。它的行收不到梯度，保持均匀，因此在那里克隆以四分之三的概率与专家分歧。重复数据不改变拟合：六对的三份拷贝上的平均损失与一份拷贝上的平均损失相同，所以一个专家回合的克隆与一百个专家回合的克隆是同一张表。

## 分布偏移
:label:`subsec_il_distribution_shift`

### 训练与部署

分类器的保证指向其训练数据来自的分布。行为克隆在专家访问的状态上训练，部署在它自己的动作产生的状态上。我们以两种方式部署克隆：贪心地，取最可能的动作；以及用 `act` 从 $\pi_\theta$ 采样，就像语言模型采样下一个词元。

由于湖是已知的，策略的状态分布可以计算而非采样。设 $d^\pi_t(s)$ 为策略 $\pi$ 在 $t$ 步后处于状态 $s$ 的概率。它一开始把全部质量放在起始状态，一步通过策略与核把质量移走：

$$d^\pi_{t+1}(s') = \sum_{s} d^\pi_t(s) \sum_a \pi(a \mid s)\, P(s' \mid s, a).$$

下一步 $s'$ 中的质量，是每个状态在策略所选的动作下送往那里的质量。`visitation` 为湖的 100 步时限执行这一递归；目标与洞结束一个回合并留住其质量，因此 100 步后目标处的质量就是成功概率。`d2l.evaluate` 的一次蒙特卡洛运行检验采样克隆的精确数值：

```{.python .input #imitation-what-the-reduction-quietly-assumes-1}
%%tab pytorch, jax
def visitation(mdp, pi, absorbing=None, T=100):
    """d_0, ..., d_T: the state distributions of the policy pi[s, a] from the
    start state, propagated exactly through P for FrozenLake's 100-step
    limit. Mass that enters an `absorbing` state stays there."""
    P_pi = np.einsum('sa,sat->st', pi, mdp.P)
    if absorbing is not None:
        P_pi[absorbing] = np.eye(mdp.num_states)[absorbing]
    d = [np.eye(mdp.num_states)[0]]
    for _ in range(T):
        d.append(d[-1] @ P_pi)
    return np.array(d)

desc = env.unwrapped.desc.ravel()
goal, holes = desc == b'G', desc == b'H'
expert = np.eye(mdp.num_actions)[pi_star]                # one-hot rows
greedy = np.eye(mdp.num_actions)[pi_bc.argmax(axis=1)]
for name, pi in [('expert', expert), ('greedy clone', greedy),
                 ('sampling clone', pi_bc)]:
    d_T = visitation(mdp, pi)[-1]
    print(f'{name:>14}: reaches the goal {d_T[goal].sum():.3f}, '
          f'falls into a hole {d_T[holes].sum():.3f}')
rate = d2l.evaluate(env, bc.act, num_episodes=1000,
                    rng=np.random.default_rng(0))
print(f'sampling clone, 1000 episodes of bc.act: reaches the goal {rate:.3f}')
```

专家每次都到达目标，贪心克隆也是：每个被示范行的最可能动作就是专家的，所以贪心克隆走专家的路。采样克隆在 66% 的回合中到达目标，其余则掉进洞里；1000 个采样回合在其噪声范围内一致。平静的冰面上除了克隆自己的选择外没有任何随机，所以它偏离路径的每一步都是它自己的某个错误动作。

该怪分类器吗？下一个单元在三类状态集上度量克隆与专家分歧的频率：它的训练配对、100 个新鲜专家回合的状态，以及克隆自己访问的状态（按它访问的频率加权）。然后它克隆 1、10 与 100 个专家回合：

```{.python .input #imitation-what-the-reduction-quietly-assumes-2}
%%tab pytorch, jax
disagree = 1 - pi_bc[np.arange(mdp.num_states), pi_star]   # per state
fresh_s, _ = demonstrations(env, pi_star, 100)
occupancy = (visitation(mdp, pi_bc)[:-1] * ~(goal | holes)).sum(axis=0)
print('disagreement with the expert')
print(f'  on the training pairs:        {disagree[demo_s].mean():.3f}')
print(f'  on 100 fresh expert episodes: {disagree[fresh_s].mean():.3f}')
print(f"  on the clone's own states:    "
      f'{occupancy @ disagree / occupancy.sum():.3f}')
for n in [1, 10, 100]:
    pi_n = clone(mdp, *demonstrations(env, pi_star, n)).probs(
        mdp.num_states, mdp.num_actions)
    print(f'clone of {n:>3} expert episodes: reaches the goal '
          f'{visitation(mdp, pi_n)[-1][goal].sum():.3f}')
```

在新专家回合上克隆和它在训练配对上一样常出错，18% 的时间，所以没有泛化差距：示范覆盖了专家的分布。这里更多的专家数据帮不上忙：它不增加新状态，而重复六对的每个克隆都是同一张表，成功率 66%。在它自己的状态上克隆更常出错，22% 的时间，因为其中一些是它没有数据的格子，在那里它以 3/4 的概率分歧。策略被测试的状态已经移动了，而移动它们的是它自己的动作。这就是*分布偏移*。在一个六步任务上偏移很小，:numref:`subsec_il_state_divergence` 度量它造成的损失有多少。

### 缺失覆盖

缺失覆盖是另一种失败。在打滑的冰面上专家自己也会滑，所以它访问的状态集是随机的，几个回合可能漏掉一个正确动作很重要的状态。下一个单元构建打滑的湖与其最优策略，为每个 $n$ 抽取 200 个含 $n$ 个专家回合的数据集，并精确评估每个数据集的贪心克隆。该克隆在每个被示范状态取专家的动作；在其他每个状态它的行是均匀的，平局判给动作 0。这个单元直接写下这张表，而不拟合 600 个克隆：

```{.python .input #imitation-distribution-shift-between-training-and-deployment-1}
%%tab pytorch, jax
ice = gym.make('FrozenLake-v1', is_slippery=True)
mdp_ice = d2l.TabularMDP.from_gym(ice, gamma)
V_ice = d2l.value_iteration(mdp_ice, num_iters=1000)[-1]
pi_ice = mdp_ice.backup(V_ice).argmax(axis=1)
one_hot = np.eye(mdp_ice.num_actions)
expert_ice = visitation(mdp_ice, one_hot[pi_ice])[-1][goal].sum()
ice.reset(seed=5)
print(f'share of 200 datasets whose greedy clone is below half the expert '
      f'({expert_ice:.3f}):')
for n in [1, 3, 10]:
    rates = []
    for _ in range(200):
        seen = np.isin(np.arange(mdp_ice.num_states),
                       demonstrations(ice, pi_ice, n)[0])
        # the greedy clone: the expert's action where it has data; elsewhere
        # its row is untouched and uniform, and the tie goes to action 0
        tab = np.where(seen, pi_ice, 0)
        rates.append(visitation(mdp_ice, one_hot[tab])[-1][goal].sum())
    failed = np.mean(np.array(rates) < expert_ice / 2)
    print(f'  expert episodes per dataset {n:>2}: {failed:.1%}')
```

只有一个回合时，大约三个数据集中有一个给出的克隆低于专家成功率的一半；三个回合时，一百个里一两个；十个回合时，200 个里没有一个。缺失覆盖随专家数据积累而消失。分布偏移则不会，因为克隆因自己的错误而到达的状态是专家从不访问的状态。

## 误差复合

### 二次与线性误差增长
:label:`subsec_il_error_bounds`

专家在湖上的路径长六步。当任务更长时，每步误差的成本如何增长？监督学习给出的是单个决策出错概率的界。在序贯任务中，早期误差改变所有后续状态，可能损失所有后续奖励。示范从专家的分布 $d^{\pi^*}_t$ 中采样状态，因此行为克隆只在那些地方控制克隆的误差率，别处都不控制。

**命题（误差复合）。** *考虑一个 $T$ 步的回合任务，每步奖励在 $[0, 1]$ 内，以及一个策略 $\hat\pi$，它当状态从专家的分布 $d^{\pi^*}_t$ 中抽取时，在每一步 $t$ 以至多 $\varepsilon$ 的概率与专家分歧。(i) $\hat\pi$ 的期望回报与专家的差距至多为 $\varepsilon T(T+1)/2 \leq \varepsilon T^2$，并且存在这样的任务：只要 $\varepsilon T \leq 1$，差距就具有这个量级。(ii) 若 $\hat\pi$ 当状态从它自己的分布 $d^{\hat\pi}_t$ 中抽取时，最多以 $\varepsilon$ 的概率分歧，且一个错误动作之后跟随专家的行为至多代价 $u$，则差距至多为 $u \varepsilon T$* :cite:`Ross.Bagnell.2010`。

**证明。** (i) 从同一个起点、同样的环境随机性运行 $\hat\pi$ 与专家，使它们的轨迹在 $\hat\pi$ 第一次采取一个专家不会采取的动作之前一致。专家在步 $t$ 的状态从 $d^{\pi^*}_t$ 中抽取，首次分歧能落在步 $t$ 上，当且仅当 $\hat\pi$ 在那个状态上分歧，其概率至多为 $\varepsilon$。从那之后 $\hat\pi$ 至多损失步 $t, \ldots, T$ 的奖励，共 $T-t+1$ 个。对 $t$ 求和，差距至多为 $\sum_{t=1}^{T} \varepsilon (T-t+1) = \varepsilon T(T+1)/2$。(ii) 设 $\pi_k$ 前 $k$ 步遵循 $\hat\pi$，之后遵循专家，于是 $\pi_0$ 是专家而 $\pi_T$ 是 $\hat\pi$。两个相邻的混合体 $\pi_{k-1}$ 与 $\pi_k$ 只在步 $k$ 的动作上不同，该动作取自 $d^{\hat\pi}_k$ 中抽取的状态。该动作以至多 $\varepsilon$ 的概率与专家分歧，而一次分歧之后跟随专家的行为至多代价 $u$。专家的回报减去 $\hat\pi$ 的回报，是相邻混合体之间 $T$ 个差之和，因此至多为 $u \varepsilon T$。$\blacksquare$

第二部分是 :citet:`Kakade.Langford.2002` 的伸缩论证。若 $\varepsilon$ 是 $T$ 步上每步误差率的平均而非其最大值，则 (i) 中的求和仍至多为 $\varepsilon T^2$。(i) 把第一次错误与之后的一切一起计费，因为之后策略处于没有任何东西控制其误差的状态。(ii) 把 $\varepsilon$ 的度量移到策略自己的状态上，只有当 $u$ 小时它才有用，即当任务允许从一个错误的动作恢复时。若一个错误就是致命的，$u$ 与剩余视野一样大，(ii) 又给出 $\varepsilon T^2$ 的量级。

湖的视野是固定的，所以我们改在一条 $T$ 步的链上观察随 $T$ 的增长。专家每步向右移动，每步赚一。两个模仿者每步独立地以概率 $\varepsilon$ 与它分歧。对*被克隆的*模仿者，一个错误是永久的：它离开链，进入从未见过的状态，之后什么也赚不到，所以它以概率 $(1-\varepsilon)^t$ 赚到步 $t$ 的奖励。*可恢复的*模仿者一步后回到链上，所以一个错误恰好代价一个奖励，即 $u = 1$ 的 (ii)，它以概率 $1-\varepsilon$ 赚到步 $t$ 的奖励。这个单元对 $\varepsilon = 0.01$ 与 $T$ 至 64 精确计算损失的回报：

```{.python .input #imitation-the-proposition}
%%tab pytorch, jax
eps, T_max = 0.01, 64
T = np.arange(1, T_max + 1)
# probability of earning the reward of step t: the cloned imitator only if
# it has agreed at every step up to t, the recovering one if it agrees at t
earn_bc = np.cumprod(np.full(T_max, 1 - eps))
earn_rec = np.full(T_max, 1 - eps)
gap_bc, gap_rec = T - earn_bc.cumsum(), T - earn_rec.cumsum()
d2l.plot([T] * 3, [gap_bc, eps * T * (T + 1) / 2, gap_rec],
         xlabel='horizon T', ylabel='return lost to the expert',
         legend=['cloned', '$\\varepsilon T(T+1)/2$',
                 'recovering ($=\\varepsilon T$)'],
         xscale='log', yscale='log', figsize=(5, 3.5))
print(f'lost return at T={T_max}: cloned {gap_bc[-1]:.2f} '
      f'(eps T(T+1)/2 = {eps * T_max * (T_max + 1) / 2:.2f}), '
      f'recovering {gap_rec[-1]:.2f} (eps T = {eps * T_max:.2f})')
```

在对数坐标轴上，被克隆的模仿者保持在二次参考 $\varepsilon T(T+1)/2$ 附近，在 $T = 10$ 处在 3% 以内、在 $T = 30$ 处在 10% 以内，并随 $\varepsilon T$ 增长逐渐落到其下，因为第一次错误只能发生一次：首次分歧以概率 $\varepsilon(1-\varepsilon)^{t-1}$ 落在步 $t$，小于界所计的 $\varepsilon$。它从不高于参考，正如 (i) 所要求。可恢复的模仿者恰好损失 $\varepsilon T$。在 $T = 64$ 处，被克隆的模仿者损失约 17 个奖励，可恢复的那个损失 0.64，约少 27 倍。练习 :exref:`ex_imitation-chain-closed-form` 以闭式推导两条曲线。

### 克隆损失分解
:label:`subsec_il_state_divergence`

回到湖上，克隆 34 分的损失中有多少来自分布偏移？克隆可能以两种方式失败。它可以从专家路径直接掉进洞，通过在它被训练的六个状态之一上采取错误动作；这是专家分布上的误差 $\varepsilon$，只有更好的拟合才能消除。或者它离开路径，进入一个没有数据的格子并从那里失败；这就是偏移。下一个单元把路径外的格子设为吸收态，使 `visitation` 度量克隆离开路径的频率，并比较留在路径上的回合与离开它的回合到达目标的频率。它的最后一行评估一个在每个格子——路径上或路径外——都以克隆 18% 误差行动的学习者：

```{.python .input #imitation-why-this-is-not-a-defect-of-the-fit}
%%tab pytorch, jax
path = np.isin(np.arange(mdp.num_states), demo_s)    # the expert's cells
off_path = ~path & ~(goal | holes)
d_T = visitation(mdp, pi_bc, absorbing=off_path)[-1]
left = d_T[off_path].sum()
stay_goal = d_T[goal].sum()
clone_goal = visitation(mdp, pi_bc)[-1][goal].sum()
print(f'the clone leaves the expert path in {left:.3f} of its episodes, '
      f'entering cells {np.flatnonzero(d_T * off_path)}')
print(f'it reaches the goal in {stay_goal / (1 - left):.3f} of the episodes '
      f'that stay on the path, {(clone_goal - stay_goal) / left:.3f} of '
      f'those that leave it')
# the clone's demonstrated rows, with their error, at every cell
p_agree = pi_bc[demo_s[0], demo_a[0]]
labeled = np.where(expert == 1, p_agree, (1 - p_agree) / 3)
print(f'a learner with the same error at every cell reaches the goal '
      f'{visitation(mdp, labeled)[-1][goal].sum():.3f}')
```

克隆在 17% 的回合中离开路径，总是经状态 0 的一步错误动作进入格子 1，或经状态 9 或 14 进入格子 10（:numref:`fig_rl_compounding_error`）。留在路径上的回合 72% 的时间到达目标，离开它的回合 39% 的时间。损失相应分割。34 分中，24 分是路径本身的跌落（$0.828 \times 0.285$），10 分是离开之后的失败（$0.172 \times 0.606$）。在每个格子都有克隆误差的学习者将 73.5% 的时间到达目标，因此路径外的标签可以挽回 34 分中的约 7.5 分，少于 10，因为一个有标签的格子仍会以 18% 的时间出错。在这个湖上，分布偏移约占克隆损失的五分之一。其余是 18% 的误差本身，路径上或路径外，没有任何数据变更能消除。在更长的路径上克隆会远更频繁地离开它；练习 :exref:`ex_imitation-dagger-s-budget` 找出这在 8×8 湖上对损失两部分的影响。

![本节克隆在平静的湖上的去向。蓝色箭头标出专家六步的路径。每个格子显示部署的克隆——它采样自己的动作，在专家的状态上以 $\varepsilon = 0.18$ 的概率与专家分歧——在 100 步时限内进入该格子的概率；较深的格子进入得更频繁。虚线箭头是克隆离开路径、进入它没有数据而均匀行事的格子的出口：从 0 进入 1，从 9 或 14 进入 10。克隆以 0.66 的概率到达目标；路径旁的洞 5 与 12 带走了其余的大部分。](../img/mdl-rl-compounding-error.svg)
:label:`fig_rl_compounding_error`

## 交互式数据收集

### 数据集聚合
:label:`subsec_il_dagger`

更多的示范修不了偏移，因为专家从不访问克隆犯错的地方。学习者必须访问它们，专家必须标注它们。*DAgger*，即数据集聚合（dataset aggregation）的缩写，正是这样做的 :cite:`Ross.Gordon.Bagnell.2011`：它运行当前的学习者，请专家说出它在学习者访问的每个状态上会采取什么动作，把这些配对加入数据集，并重新拟合（:numref:`fig_rl_dagger_loop`）。模型、损失、优化器与停止规则保持不变；只有数据改变。

![DAgger 的一轮。学习者选择状态，专家提供标签：运行学习者，专家为学习者访问的每个状态说出它将采取的动作，这些配对加入学习者重新拟合的数据集。第一份数据集是专家自己的示范。](../img/mdl-rl-dagger-loop.svg)
:label:`fig_rl_dagger_loop`

`relabel` 用 `act` 滚动学习者——像部署时那样采样——并用专家的动作标注它的状态：

```{.python .input #imitation-dagger-collect-from-the-learner-relabel-with-the-expert}
%%tab pytorch, jax
def relabel(env, expert, learner, num_episodes, rng):
    """Roll the learner, sampling its actions; label its states with the
    expert's actions."""
    visited = []
    for _ in range(num_episodes):
        s, done = env.reset()[0], False
        while not done:
            visited.append(s)
            s, _, terminated, truncated, _ = env.step(learner.act(s, rng))
            done = terminated or truncated
    visited = np.array(visited)
    return visited, expert[visited]
```

`dagger` 从三个示范出发，运行四轮、每轮十个学习者回合，每轮之后用 `clone` 重新拟合，并精确评估每个学习者。:numref:`sec_utils` 中的 `d2l.run_seeds` 用十个种子运行它并堆叠结果：

```{.python .input #imitation-dataset-aggregation-1}
%%tab pytorch, jax
def dagger(seed, env, mdp, expert, demo_s, demo_a, num_rounds=4,
           num_episodes=10):
    """Yield (labels, distinct states, success) for behavior cloning and
    each DAgger round after it."""
    rng = np.random.default_rng(seed)
    goal = env.unwrapped.desc.ravel() == b'G'
    S, A = demo_s, demo_a                      # the aggregated dataset
    for k in range(num_rounds + 1):
        learner = clone(mdp, S, A)
        pi = learner.probs(mdp.num_states, mdp.num_actions)
        yield S.size, np.unique(S).size, visitation(mdp, pi)[-1][goal].sum()
        if k < num_rounds:            # the learner visits, the expert labels
            new_s, new_a = relabel(env, expert, learner, num_episodes, rng)
            S, A = np.concatenate([S, new_s]), np.concatenate([A, new_a])

runs = d2l.run_seeds(dagger, num_seeds=10, env=env, mdp=mdp, expert=pi_star,
                     demo_s=demo_s, demo_a=demo_a)   # (seed, round, quantity)
for k, (n, m, rate) in enumerate(np.median(runs, axis=0)):
    print(f'round {k}: {n:>3.0f} labels at {m:>2.0f} states, success '
          f'{rate:.3f} (seeds: {runs[:, k, 2].min():.3f} to '
          f'{runs[:, k, 2].max():.3f}; medians over 10 seeds)')
```

第 0 轮是行为克隆，成功率 0.66。每轮增加约 65 个标签，其中大部分在路径的六个状态上，偶尔有一个路径外的格子。在四轮之内，在几百个标签下，十个种子的中位数达到 0.70 到 0.735 之间，取决于选哪十个，在或接近每个格子都有克隆误差的学习者的 0.735；在每个种子上，第四轮的学习者都高于行为克隆。无论专家标签有多少，行为克隆都停在 0.66。DAgger 挽回了来自路径外状态的那部分损失。与专家的剩余差距是拟合本身的 18% 误差，DAgger 并不触及。学习者恰好落在 0.735，而不是近似：Adam 把每个参数的步长除以该参数自身梯度的大小，而被标注行的梯度是其标签数乘以一个所有被标注行共享的因子，所以每个被标注行无论被标注多少次都落在同样的 0.818。因此学习者由哪些格子带有标签决定，而一旦它到达的每个格子都有一个标签，它就是那个 0.735 的学习者。

各轮不必单调改善。在某些种子上，某轮把成功率略微降低，最坏到 0.649，练习 :exref:`ex_imitation-dagger-guarantee` 找出原因。:citet:`Ross.Gordon.Bagnell.2011` 的保证涉及序列中最好的学习者，或从中随机抽取的一个，而不是最后一个。它假定多轮数据收集、在累积数据集上训练的无悔学习者，以及原始分析中的采集期间专家与学习者动作的混合。它还需要专家随时可用来标注学习者到达的任何状态。保留所有先前轮次的数据防止拟合的策略只依赖它最近的轨迹。

### 监督微调即行为克隆
:label:`subsec_il_sft`

:numref:`sec_mdp` 中的词元 MDP 使语言模型的监督微调成为行为克隆的一个实例。状态是上下文，即迄今写下的词元加上提示；动作是下一个词元；转移以概率一追加它；精选的回复是专家的示范。微调的交叉熵是行为克隆的负对数似然，对每条回复的词元求和。视野 $T$ 是回复的长度，$u$ 是模型在此之后表现良好时一个错误词元的代价：对一个不常见但无害的词很小，对一个算术计算中早期写错的数字很大，而后面每一步都建立在它之上。在部署时模型采样自己的词元并以它们为条件，所以随着回复变长，它的上下文偏离精选回复的上下文。

语言模型的 DAgger 需要一个专家来标注模型自己的前缀：对学生生成的每个上下文，下一个词元应该是什么。人无法对几百万个前缀这样做，但更大的模型可以。在策略蒸馏在学生自己的样本上训练学生，以教师模型的下一个词元分布为标签 :cite:`Agarwal.Vieillard.Zhou.ea.2024`；它是把教师当作随时可叫的专家的 DAgger。行为克隆也是离线强化学习的标准首个基线，那里只有固定的数据集可用，:numref:`sec_offline` 把离线方法与它比较。

行为克隆把专家记录的选择变成一个策略，除此之外什么都不需要，而 DAgger 只靠改变数据就消除了它损失中来自学习者自己状态的部分。两者都需要专家：一个做示范的，一个随时可用来标注学习者所做的一切。当没有专家可用时，还剩两条路。如果环境的规则已知且可微分，好动作可以从规则中算出，:numref:`sec_optimal_control` 对连续状态与动作这样做。如果规则也未知，一旦权重 $w_i = 1$ 被替换为一个说明动作效果如何的数字，克隆更新仍然适用。:numref:`sec_policygradient` 从奖励推导那个权重。

## 小结

行为克隆用交叉熵把策略 $\pi_\theta(a \mid s)$ 拟合到专家的状态--动作对上，作为 softmax 回归，既不需要转移模型也不需要奖励；每个拟合步都是以单位权重在对数概率上的一步梯度。拟合控制策略在专家状态分布上的误差，而部署的策略访问的是它自己的动作产生的状态。专家状态上每步误差 $\varepsilon$ 在 $T$ 步上可至多损失 $\varepsilon T(T+1)/2$ 的回报，而在策略自己的状态上同样的误差至多代价 $u \varepsilon T$（当一步错误至多代价 $u$）。在平静湖的六步路径上，更多的专家数据改变不了克隆，而向专家从不访问的状态的偏移约占其损失的五分之一。DAgger 用专家的动作标注学习者自己的状态，只靠改变数据就挽回了那部分损失。

## 练习

1. **链的闭式解。** 在 :numref:`subsec_il_error_bounds` 的链实验中，
   模仿者在每一步 $t = 1, \ldots, T$ 独立地以概率 $\varepsilon$ 与专家分歧。
   被克隆的模仿者只有当它在到 $t$ 为止的每一步都一致，
   才赚到步 $t$ 的奖励。
   可恢复的模仿者只要在步 $t$ 一致，
   就赚到该奖励。
    1. 推导被克隆的模仿者损失给专家的期望回报 $G(T)$ 的闭式，
       并证明可恢复的模仿者损失 $\varepsilon T$。
       把两者与打印的值比较：
       $\varepsilon = 0.01$ 与 $T = 64$。
    1. 把 $G(T)$ 按 $\varepsilon$ 展开到二阶。证明
       一阶项就是命题的界 $\varepsilon T(T+1)/2$，
       并求出二阶项。它的符号说明
       被克隆曲线相对参考落在哪里？对
       $\varepsilon = 0.01$，一阶项在多大视野内
       与 $G(T)$ 相差在 10% 以内？
    1. 一旦 $\varepsilon T \gg 1$，$G(T)$ 如何增长，
       二次区间因此要求 $\varepsilon T$ 满足什么条件？
       计算图中右端 $\varepsilon = 0.01$、
       $T = 64$ 处两种损失之比，
       并与两个参考之比 $(T+1)/2$ 比较。
   :exlabel:`ex_imitation-chain-closed-form`

1. **微调即行为克隆。** :numref:`subsec_il_sft` 把语言模型的
   监督微调识别为行为克隆：上下文是状态，
   下一个词元是动作，
   精选的回复就是示范。
    1. :numref:`subsec_il_error_bounds` 的命题假定每一步的
       误差率同为 $\varepsilon$。一个微调过的模型可能在精选回复上
       以小的常数率出错，而在它自己的回复上，
       出错率随位置增长。解释为什么，并说明
       此时命题的哪一部分描述该模型。
    1. 除了数量之外，为什么人不是语言模型 DAgger
       标签的好来源？在策略蒸馏用教师的整个
       下一词元分布、而非单个词元，
       标注学生的每个前缀。写出由此得到的损失，并证明
       当教师把全部概率放在一个词元上时，
       它退化为行为克隆损失。

1. [code] **覆盖所需的示范。** ● :numref:`subsec_il_distribution_shift`
   的覆盖单元构建了打滑的湖 `mdp_ice`
   及其最优策略 `pi_ice`。确定性策略 `pi`
   到达目标的概率，是 `visitation(mdp_ice, one_hot[pi])`
   之后目标处的质量。
    1. 对每个非终止状态 $s$，计算如下策略的成功概率：
       它在除 $s$ 之外都遵循 `pi_ice`，
       而在 $s$ 处取动作 0。若该偏离把成功概率降到
       `pi_ice` 的一半以下，则称 $s$ 为关键。哪些状态是关键？
    1. 设 $q_s$ 是一个专家回合访问 $s$ 的概率。
       用 `visitation` 的 `absorbing` 参数精确计算 $q_s$：
       把 $s$ 设为吸收态，读出 100 步后 $s$ 处的质量。哪个
       非终止状态的 $q_s = 0$，这对任何数量的
       专家数据意味着什么？一个由三个回合组成、
       从不访问状态 13 的数据集有多大概率？
    1. 把关键状态当作相互独立，由它们的 $q_s$
       预测 $n \in \{1, 3, 10\}$ 个专家回合
       留下某个关键状态未被示范的概率，
       并把预测与该单元打印的比率比较。预测偏高还是偏低，
       这对不同关键状态的访问说明了什么？
   :exlabel:`ex_imitation-demonstrations-coverage`

1. [code] **更长路径上的 DAgger。** ● 在 $4 \times 4$ 的平静湖上，
   分布偏移约占克隆损失的五分之一。在 $8 \times 8$ 的平静湖上
   重复该实验：
   `gym.make('FrozenLake-v1', map_name='8x8', is_slippery=False)`，
   其最优路径要走 14 步：重建 `env`、`mdp`、`pi_star`、`demo_s`
   与 `demo_a`，并重跑本节的各个单元。
    1. 计算采样克隆的成功概率、
       它离开专家路径的概率，以及一个
       在每个格子都有克隆误差的学习者的成功概率。克隆损失的
       哪一部分是在它离开路径之后发生的，
       哪一部分可以由路径外的标签挽回？为什么前者
       随路径长度增长而后者不？
    1. 用十个种子运行 DAgger，把成功率对专家查询次数
       作图，并与至少用同样多
       专家标签的行为克隆并列。
    1. 表格策略至多每个状态需要一个标签。统计 DAgger
       每轮之后已标注的不同状态数，并估计：如果它只在
       尚无标签的状态上询问专家，
       需要多少次查询。
   :exlabel:`ex_imitation-dagger-s-budget`

1. **DAgger 的保证。** ● 在 :citet:`Ross.Gordon.Bagnell.2011` 的分析中，
   第 $i$ 次迭代的数据收集策略 $\pi_i$ 在每一步
   以概率 $\beta_i$ 取专家的动作，
   否则取当前学习者 $\hat\pi_i$ 的动作。
   下一个学习者 $\hat\pi_{i+1}$ 最小化迭代 $1, \ldots, i$
   累积数据上的损失，正如用 `clone` 重新拟合那样。记
   $d_\pi = \frac{1}{T}\sum_{t=1}^T d^\pi_t$ 为 $\pi$ 的
   平均状态分布，设 $c(s, \pi) \in [0, c_{\max}]$ 为
   $\pi$ 在 $s$ 处的一个分类损失，例如
   $\mathbf{1}(\pi(s) \neq \pi^*(s))$，并令
   $c_i(\pi) = \mathbb{E}_{s \sim d_{\pi_i}}[c(s, \pi)]$。
    1. 证明 $\|d_{\pi_i} - d_{\hat\pi_i}\|_1 \leq 2\min(1, T\beta_i)$。
    1. 设 $\varepsilon_N = \min_\pi \frac{1}{N}\sum_{i=1}^N c_i(\pi)$ 为
       事后最优策略的损失，并设学习者的
       平均遗憾至多为 $\delta_N$：
       $$\frac{1}{N}\sum_{i=1}^N c_i(\hat\pi_i) - \varepsilon_N \leq \delta_N.$$
       证明序列中某个学习者 $\hat\pi_j$ 满足
       $$\mathbb{E}_{s \sim d_{\hat\pi_j}}[c(s, \hat\pi_j)] \leq \varepsilon_N + \delta_N + \frac{2c_{\max}}{N}\sum_{i=1}^N \min(1, T\beta_i).$$
       该论文定理 4.1 的证明在化简
       最后一个求和之前先推出这个界。
    1. :numref:`subsec_il_dagger` 的循环取 $\beta_1 = 1$，且
       对 $i \geq 2$ 取 $\beta_i = 0$。把界特化到这个调度
       与 0-1 损失，并与 :numref:`subsec_il_error_bounds` 中
       命题的 (ii) 部分结合。不涉及 $\varepsilon_N$ 或 $\delta_N$
       的那个项要保持有界，
       $N$ 必须随 $T$ 如何增长？
    1. 在打印运行的某些种子上，第一轮的学习者
       比行为克隆更差。证明只标注状态 1
       会降低平静湖克隆的精确成功率，并从状态 1 处
       专家的动作、以及标注前后状态 1 和 2 处
       学习者的行，解释这一下降。要识别序列中
       最好的学习者需要什么？
   :exlabel:`ex_imitation-dagger-guarantee`

1. **示范背后的奖励。** ● 正文从专家的动作学习。
   *逆强化学习* 则推断一个奖励，
   使示范在其下最优，然后用该奖励规划。
    1. 由 :numref:`subsec_vi_shaping` 的伸缩论证，
       $r$ 的每个基于势函数的塑形 $\tilde r(s, a, s') = r(s, a) + \gamma
        \Phi(s') - \Phi(s)$ 在终止状态处 $\Phi = 0$ 时都保持
       专家最优。证明零奖励同样
       使专家最优。这两个事实对从示范中
       恢复 $r$ 意味着什么？
    1. 最大熵逆强化学习
       :cite:`Ziebart.Maas.Bagnell.ea.2008` 把一个
       固定起始状态的确定性回合任务的轨迹，
       建模为可行轨迹上的
       $P_\theta(\tau) \propto \exp\big(\sum_t r_\theta(s_t, a_t)\big)$，
       并通过最大化示范的
       似然来拟合 $\theta$。为什么这个准则
       对一个到达目标的专家要拒绝零奖励？
       假设每条可行轨迹都终止于一个终止状态。
       为什么此时该准则无法区分 $r$ 与它在 $\gamma = 1$ 下的塑形，而你的论证中
       哪一步对被时间限制截断的轨迹失效？

[Discussions](https://d2l.discourse.group/t/36796)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §14.5]{.kicker}

从示范中学习<br>**行为克隆 · 共变量与分布偏移 · 二次复合误差 · DAgger · 监督微调与蒸馏**
:::
:::

::: {.slide title="为什么 82% 准确的克隆只成功 66% 的回合"}
[动机与思维模型]{.kicker}

::: {.cols .vc}
::: {.col}
- **Pomerleau 的 ALVINN（1989）：** 因为人类司机保持在中央，道路摄像头的示范中没有从路边恢复的示例。
- **平静的 FrozenLake 基准：** 一个在被示范状态上与 $\pi^*$ 以 0.818 的概率一致的克隆，只在 **$66.0\%$** 的回合中成功——无论用 3 个专家回合还是 1000 个训练。
:::

::: {.col .fig .big}
@fig:ch14-rl-alvinn-shift
:::
:::
:::

::: {.slide title="在平静冰面上记录专家示范"}
[化为监督分类问题]{.kicker}

一条 **示范** 是专家轨迹 $(s_0, a_0^*, s_1, a_1^*, \ldots)$；**行为克隆** 丢弃奖励与动态，只保留 $(s_i, a_i^*)$ 配对：

@!imitation-the-reduction-to-classification-1

- **狭窄的状态空间管道：** 在平静冰面上，每个专家回合都走完全相同的 6 格轨迹 $[0, 4, 8, 9, 13, 14]$（*下、下、右、下、右、右*），使结冰格子 $1, 2, 3, 6, 10$ 完全没被访问。
:::

::: {.slide title="可微的策略容器" only="pytorch"}
[状态--动作偏好上的 softmax 回归]{.kicker}

`Policy` 把神经或表格的分数模型与一个 Adam 优化器打包，并经 `log_softmax` 计算 $\log \pi_\theta(a \mid s)$：

```{.python #imitation-exercises}
class Policy(nn.Module):
    def __init__(self, policy, lr=1e-2):
        super().__init__()
        self.policy = policy
        self.opt_pi = torch.optim.Adam(policy.parameters(), lr=lr)

    def log_prob(self, obs, act):
        return torch.log_softmax(self.policy(obs), dim=-1) \
                    .gather(-1, act[:, None]).squeeze(-1)
```

- **表格特化（`Policy.tabular`）：** 用零初始化的 $16 \times 4$ 偏好 $\theta_{s,a}$ 嵌入表，使 $\pi_\theta(a \mid s) = \exp(\theta_{s,a}) / \sum_{a'} \exp(\theta_{s,a'})$ 从均匀的 $1/4$ 开始。
:::

::: {.slide title="可微的策略容器" only="jax"}
[状态--动作偏好上的 softmax 回归]{.kicker}

`Policy` 把神经或表格的分数模型与一个 Adam 优化器打包，并经 `log_softmax` 计算 $\log \pi_\theta(a \mid s)$：

```py
class Policy(nnx.Module):
    def __init__(self, policy, lr=1e-2):
        self.policy = policy
        self.opt_pi = nnx.Optimizer(policy, d2l.shared_adam(lr),
                                    wrt=nnx.Param)

    def log_prob(self, obs, act, policy=None):
        policy = self.policy if policy is None else policy
        logp = jax.nn.log_softmax(policy(obs), axis=-1)
        return jnp.take_along_axis(logp, act[:, None], axis=-1).squeeze(-1)
```

- **表格特化（`Policy.tabular`）：** 用零初始化的 $16 \times 4$ 偏好 $\theta_{s,a}$ 嵌入表，使 $\pi_\theta(a \mid s) = \exp(\theta_{s,a}) / \sum_{a'} \exp(\theta_{s,a'})$ 从均匀的 $1/4$ 开始。
:::

::: {.slide title="加权对数似然上升步"}
[共享的策略优化原语]{.kicker}

行为克隆与策略梯度方法（§{sec_policygradient}–§{sec_deeprl}）都调用 `policy_step`，在 $\frac{1}{n}\sum_{i=1}^n w_i \log \pi_\theta(a_i \mid s_i)$ 上取一步上升：

@imitation-the-reduction-to-classification-5

- **克隆的单位权重：** 行为克隆对每对被示范的配对传 $w_i = 1$，最小化标准多类交叉熵损失。
:::

::: {.slide title="把克隆拟合到固定的分歧率"}
[控制训练集分类误差]{.kicker}

为了建模不完美的现实分类器（容量有限、特征混叠或带噪声的人工标签），`clone` 在平均训练分歧降到 $\varepsilon = 0.20$ 以下时停下：

@!imitation-the-reduction-to-classification-4

- **被示范与未被示范的行：** 十四个 Adam 步把每个被示范的格子（如 $s = 9$）推到 $\pi_{\textrm{bc}}(a^* \mid s) = 0.818$（$\varepsilon = 0.182$），而未被示范的格子 $s = 10$ 收不到梯度，保持均匀（$0.250$，以 $3/4$ 的概率与 $\pi^*$ 分歧）。
:::

::: {.slide title="精确的状态访问传播"}
[无采样噪声地评估策略]{.kicker}

::: {.cols .vc}
::: {.col}
$$d_{t+1}^\pi(s') = \sum_{s \in \mathcal{S}} d_t^\pi(s)\,P_\pi(s' \mid s) = \big(d_t^\pi P_\pi\big)(s')$$

- **精确的 100 步成功概率：** 在 $P_\pi$ 中把终止的洞与目标设为吸收态，使 $d_{100}^\pi(\textrm{goal})$ 等于精确的 100 步成功率。
:::

::: {.col .fig}
@fig:ch14-rl-visitation-markov
:::
:::
:::

::: {.slide title="克隆的贪心与采样部署"}
[度量部署成功率]{.kicker}

拟合好的克隆要么贪心地部署（$\mathrm{argmax}_a \pi_{\textrm{bc}}(a \mid s)$），要么从 $\pi_{\textrm{bc}}(\cdot \mid s)$ 采样（$a_t \sim \pi_{\textrm{bc}}(\cdot \mid s)$，如语言模型采样词元），暴露出 34 个百分点的落差：

@!imitation-what-the-reduction-quietly-assumes-1

- **为什么贪心部署成功 $100\%$：** 在六步路径的每个格子上，专家动作的概率最高（$0.818 > 0.061$），所以 `argmax` 永远留在管道内。
- **为什么采样部署降到 $66.0\%$：** 一个错误动作（每步 $\varepsilon = 0.182$）只在洞 5 与 12 旁边是致命的；在别处它撞墙、退回路径，或进入格子 1 与 10，那里的行是均匀的 $1/4$。
:::

::: {.slide title="诊断策略引起的分布偏移"}
[为什么更多的专家数据帮不上忙]{.kicker}

在三个状态分布上比较克隆的分歧率 $1 - \pi_{\textrm{bc}}(\pi^*(s) \mid s)$，证明失败是**分布偏移**，而非过拟合：

@!imitation-what-the-reduction-quietly-assumes-2

- **在 $d^{\pi^*}$ 上零泛化差距：** 克隆在其 18 个训练配对上出错 $18.2\%$，在 100 个新鲜专家回合上也出错 $18.2\%$，所以克隆 1、10 或 100 个专家回合产生完全相同的 $66.0\%$ 表。
- **在 $d^{\pi_{\textrm{bc}}}$ 上更高的误差：** 按它自己的状态占据加权，克隆的误差跳到 **$21.6\%$**，因为自己的错误把它带进未访问的格子，在那里它的误差率是 $75\%$。
:::

::: {.slide title="分布偏移与缺失的专家覆盖"}
[两种不同的数据缺陷]{.kicker}

在*打滑的*冰面上，专家自己会在不同回合滑进不同格子，使我们能把有限样本的缺失覆盖与分布偏移对照：

@!imitation-distribution-shift-between-training-and-deployment-1

- **缺失覆盖随 $n$ 消失：** 在打滑的冰面上，1 个专家回合有 $32.0\%$ 的时间漏掉关键格子，3 个回合有 $1.5\%$ 的时间失败，而 10 个回合完全覆盖专家可达的状态（$0.0\%$ 失败）。
- **分布偏移对所有 $n$ 持续：** 即使有无限的专家数据（$n \to \infty$），专家支撑之外的状态（$d^{\pi^*}(s) = 0$）也从不获得标签。
:::

::: {.slide title="复合误差定理"}
[二次与线性视野伸缩]{.kicker}

::: {.cols .vc}
::: {.col}
$$J(\pi^*) - J(\hat{\pi}) \leq \begin{cases} \varepsilon\,T(T + 1)/2 & \text{误差 } \varepsilon \text{ 在 } d_t^{\pi^*} \\ u\,\varepsilon\,T & \text{误差 } \varepsilon \text{ 在 } d_t^{\hat{\pi}} \end{cases}$$

- **行为克隆下 $O(\varepsilon T^2)$：** 步 $t$ 的第一次错误可至多损失之后全部 $T - t + 1$ 步。
- **经混合伸缩 $O(u\varepsilon T)$：** 相邻混合体 $\pi_{k-1}, \pi_k$ 只在 $d_k^{\hat{\pi}}$ 上的步 $k$ 不同，每步至多损失 $u\varepsilon$。
:::

::: {.col .fig}
@fig:ch14-rl-hybrid-telescoping
:::
:::
:::

::: {.slide title="64 步链上的二次与线性误差增长"}
[可视化视野惩罚]{.kicker}

在一条 $T$ 步的链上（专家每步赚 1，模仿者以 $\varepsilon = 0.01$ 出错），克隆与恢复（$u = 1$）分岔：

::: {.cols .vc}
::: {.col}
- **被克隆的模仿者：** 以概率 $(1-\varepsilon)^t$ 赚到步 $t$ 的奖励，在 $T = 64$ 时损失 **$17.03$** 个奖励（跟踪 $\varepsilon T(T+1)/2 = 20.80$）。
- **可恢复的模仿者：** 一步惩罚（$u = 1$）后回到路径，恰好损失 $\varepsilon T = \mathbf{0.64}$ 个奖励——**$27\times$ 的削减**。
:::

::: {.col .fig}
@!imitation-the-proposition
:::
:::
:::

::: {.slide title="克隆在平静 FrozenLake 上的偏离"}
[状态访问图]{.kicker}

追踪部署的克隆跨 16 个格子的状态访问概率，恰能看到它从哪里离开专家六步的管道：

::: {.cols .vc}
::: {.col}
- **三个路径外的出口（虚线箭头）：** 克隆在 **$17.2\%$** 的回合中离开蓝色的专家路径——从格子 0 向右进入格子 1，或从格子 9 与 14 向上/向右进入格子 10。
- **无标签漂移：** 一旦进入格子 1 或 10，克隆均匀随机行动（每个方向 $1/4$），常游荡进洞 5、7 与 11。
:::

::: {.col .fig}
![](../img/mdl-rl-compounding-error.svg){.nostretch width=80%}
:::
:::
:::

::: {.slide title="分解克隆 34 分的表现落差"}
[路径内拟合误差与路径外分布偏移]{.kicker}

把路径外的格子设为吸收态，把克隆的 $34.0$ 分损失（$1.000 \to 0.660$）分割为路径内误差与路径外分布偏移：

@!imitation-why-this-is-not-a-defect-of-the-fit

- **路径内掉洞（$23.6$ 分）：** 在从不离开路径的 $82.8\%$ 的回合中，克隆 $71.5\%$ 的时间到达目标（$0.828 \times 0.285 = 0.236$ 损失给相邻的洞 5 与 12）。
- **路径外失败（$10.4$ 分）：** 在离开路径的 $17.2\%$ 的回合中，只有 $39.4\%$ 恢复（$0.172 \times 0.606 = 0.104$ 损失）；用同样的 $18.2\%$ 误差标注所有路径外的格子，把总成功率从 **$0.660$ 抬到 $0.735$**。
:::

::: {.slide title="DAgger：数据集聚合"}
[状态取自学习者，标签取自专家]{.kicker}

::: {.cols .vc}
::: {.col}
- **交互式重标注（Ross 等，2011）：** 展开当前的学习者 $\hat{\pi}_k$，并在学习者实际访问的状态上查询专家 $\pi^*$。
- **聚合所有轮次：** 把重标注的配对追加到 $\mathcal{D}_k = \mathcal{D}_{k-1} \cup \mathcal{D}_{\textrm{new}}$，并重新拟合 $\hat{\pi}_{k+1}$，使早先的状态永不被遗忘。

@imitation-dagger-collect-from-the-learner-relabel-with-the-expert
:::

::: {.col .fig}
@fig:ch14-rl-dagger-loop
:::
:::
:::

::: {.slide title="四轮 DAgger 挽回路径外的损失"}
[经验收敛到全覆盖上限]{.kicker}

运行 4 轮 DAgger（每轮 10 个学习者回合，跨 10 个种子）把分布偏移的差距从 $0.660$ 闭合到 $0.735$ 的全覆盖上限：

@!imitation-dataset-aggregation-1

- **为什么 DAgger 达到 $0.735$ 并停在那里：** 一旦学习者在格子 1、2、3、6 与 10 访问并收到专家标签，每个可达状态都有 $\varepsilon = 0.182$；剩余差距（$0.735$ 对 $1.000$）是分类器的每步误差 $\varepsilon$。
:::

::: {.slide title="监督微调与在策略蒸馏"}
[大语言模型中的模仿学习]{.kicker}

在 §{sec_mdp} 的词元级 MDP 中，大语言模型的标准后训练阶段直接对应行为克隆与 DAgger：

| 模仿学习概念 | 语言模型后训练对应物 |
|:--|:--|
| **状态 $s_t$ 与动作 $a_t$** | 提示加上生成的前缀 $(x, y_{<t})$ 与下一个词元 $y_t$ |
| **在 $\mathcal{D}^*$ 上的行为克隆** | **监督微调（SFT）：** 在精选的专家回复上做交叉熵 |
| **部署分布偏移** | 模型以自己采样的词元为条件时的自回归暴露偏差 |
| **恢复代价 $u$ 对视野 $T$** | 对风格上的同义词 $u$ 很小，而对早期算术符号错误 $u \approx T - t$ |
| **带交互式专家的 DAgger** | **在策略蒸馏：** 学生展开前缀 $y_{<t} \sim \pi_\theta$，教师标注 $\pi^*(\cdot \mid x, y_{<t})$ |
:::

::: {.slide title="概念检验：模仿学习与 DAgger"}
[检验你的理解]{.kicker}

检验你对分布偏移、复合误差与 DAgger 的理解：

1. **数据缩放：** 在平静的 FrozenLake 上，为什么把行为克隆数据集从 3 个专家回合增加到 1000 个专家回合，采样克隆的成功率完全不变，仍为 $0.660$？
2. **二次与线性界：** 在什么任务条件下，复合误差命题的 (ii) 部分（$u\,\varepsilon\,T$）即使 $\varepsilon$ 在 $d_t^{\hat{\pi}}$ 上很小，也塌回二次的 $O(\varepsilon\,T^2)$ 率？
3. **闭合剩余差距：** 在平静的 FrozenLake 上 4 轮 DAgger 之后，学习者的成功率饱和在 $0.735$。要使成功率从 $0.735$ 推向 $1.000$，必须改变什么？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 在确定性的平静冰面上，专家在每个回合都走完全相同的 6 格路径；增加 1000 个回合只是重复那 6 对，从不标注路径外的格子 $1, 2, 3, 6, 10$。
2. 当单个错误是致命的或不可恢复的（如掉进洞），一步恢复代价 $u$ 等于剩余视野 $\approx T - t$，使 $u\,\varepsilon\,T = \Theta(\varepsilon\,T^2)$。
3. 我们必须把分类器的每步拟合误差 $\varepsilon$ 降到 $0.182$ 以下（例如训练更多步或贪心部署）；DAgger 只移除分布偏移，不移除基础分类误差 $\varepsilon$。
:::
:::

::: {.slide title="小结：模仿学习方法"}
[要点]{.kicker}

| 方法 / 体制 | 训练分布 | 期望回报差距与关键性质 |
|:--|:--|:--|
| **行为克隆（BC）** | 专家状态 $s \sim d_t^{\pi^*}$ | $\leq \varepsilon T(T+1)/2 = O(\varepsilon T^2)$；不需要环境交互或奖励 |
| **贪心 BC 部署** | 专家状态 $s \sim d_t^{\pi^*}$ | 若 $\mathrm{argmax}_a \hat{\pi}(a \mid s) = \pi^*(s)$ 在路径上，在确定性任务上成功 |
| **DAgger** | 聚合的学习者状态 $s \sim d_t^{\hat{\pi}_k}$ | 对可恢复任务 $\leq u\,\varepsilon\,T = O(u\varepsilon T)$；需要随时可叫的交互式专家 |
| **语言模型 SFT** | 精选的人/教师前缀 | 在长推理链上随误差移动上下文而受暴露偏差之苦 |
| **在策略蒸馏** | 教师重标注的学生前缀 | 用教师 logits $\pi^*(\cdot \mid x, y_{<t})$ 为 LLM 实现 DAgger |

::: {.d2l-note}
**接下来（§{sec_optimal_control} 最优控制与 §{sec_policygradient} 策略梯度）：** 当没有专家可供模仿时，我们要么通过 LQR、iLQR 与 MPC（§{sec_optimal_control}）直接穿过已知的连续物理 $\mathbf{x}_{t+1} = f(\mathbf{x}_t, \mathbf{u}_t)$ 做微分，要么用得分函数策略梯度从采样的标量奖励优化参数化策略 $\pi_\theta(a \mid s)$（§{sec_policygradient}）。
:::
:::

