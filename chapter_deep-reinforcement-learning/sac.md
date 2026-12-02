# 软演员–评论家（Soft Actor-Critic）
:label:`sec_sac`

在 :numref:`sec_deeprl` 的末尾，一个策略网络学会了把单摆甩起并保持平衡，但那是在数十万个环境步之后。每批 1,600 步只驱动一次更新，随后便被丢弃。模拟器让这样的步骤变得廉价，机械臂则不然：每一步都要耗费真实时间、磨损硬件，还有损坏器件的风险。本节要问的是：智能体如何才能从几千步中学到同样的控制器。

收益的大头来自我们已经见过的两个想法。经验回放——即 :numref:`sec_dqn` 训练所用的历史转移缓冲——让每条转移驱动多次而非一次更新，前提是评价函数能够从旧策略所选的动作中学习。随后，:numref:`sec_deeprl` 的路径梯度通过对动作本身求评价函数的微分来移动演员。DDPG :cite:`Lillicrap.Hunt.Pritzel.ea.2016` 将二者与确定性演员相结合，但事实证明它很脆弱，因为沿着自己的评价函数爬升的演员同样会放大评价函数的误差。TD3 :cite:`Fujimoto.vanHoof.Meger.2018` 将其中大部分问题追溯到 :numref:`subsec_dqn-max-bias` 的最大化偏差，并训练两个评价函数、采信其中较低的那个。Soft Actor-Critic（SAC）:cite:`Haarnoja.Zhou.Abbeel.ea.2018,Haarnoja.Zhou.Hartikainen.ea.2018` 保留了这两项修补，并加入第三个想法——:numref:`sec_regularized` 的熵奖励。策略因保持随机而获得回报，因此对着自己的评价函数训练的演员会持续探索，而不是坍缩到评价函数当前偏好的任何一个动作上。

一句话概括：SAC 把策略的熵加进奖励，从回放的转移中离策略地学习相应的价值，并通过对评价函数在动作本身处求微分来移动演员。有两处细节需要小心。被限制在 $[-2, 2]$ 内的力矩需要一个具有正确密度的有界策略，因为梯度此刻要流经动作。而熵的权重必须与奖励的量级相称，所以 SAC 选择学习它而非固定它。我们将推导熵正则化目标的评估与改进两步，构建并检验有界策略，组装整个更新，然后测量单摆需要多少步，以及评价函数的预测能在多大程度上被信任。

```{.python .input #sac-setup}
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

```{.python .input #sac-soft-actor-critic-1}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #sac-soft-actor-critic-1}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #sac-soft-actor-critic-3}
%%tab pytorch
import copy
import gymnasium as gym
```

```{.python .input #sac-soft-actor-critic-3}
%%tab jax
import gymnasium as gym
```

```{.python .input #sac-soft-actor-critic-4}
%%tab pytorch
torch.set_num_threads(1)
```

贯穿全节的运行示例是 :numref:`sec_deeprl` 的 Pendulum。单摆悬挂在一个由电机驱动的转轴上。智能体观测 $(\cos\vartheta, \sin\vartheta, \dot\vartheta)$，其中 $\vartheta$ 是偏离竖直方向的角，并施加力矩 $u \in [-2, 2]$。每一步的代价是 $\vartheta^2 + 0.1\,\dot\vartheta^2 + 0.001\,u^2$，因此静止垂在底部的单摆（$\vartheta = \pi$）每步耗费 $\pi^2 \approx 9.9$，比任何其他静止位置都高。一个回合持续 200 步。均匀随机力矩的回报约为 $-1{,}200$，而能甩起并保持平衡的控制器的回报约为 $-200$ 或更好。下文的每次运行至多使用 20,000 个环境步，每个配置都用三个种子训练；$c = 2$ 是动作的尺度。关于步数范围以及某件事在多次运行中发生频率的陈述，均经过每个配置二十次运行的核实。

```{.python .input #sac-soft-actor-critic-2}
%%tab pytorch, jax
num_env_steps, num_seeds, c = 20_000, 3, 2.0
```

## 最大熵目标

### 熵作为奖励

:numref:`sec_regularized` 通过从期望奖励中减去 $\beta\, D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}})$，使策略保持在固定参考策略 $\pi_{\textrm{ref}}$ 附近，其中 $\beta > 0$ 权衡散度与奖励。当参考分布在 $|\mathcal{A}|$ 个动作上均匀时，$D_{\textrm{KL}}(\pi \Vert \textrm{uniform}) = \log|\mathcal{A}| - H(\pi)$，其中 $H(\pi) = -\mathbb{E}_{a \sim \pi}[\log \pi(a)]$ 是策略的熵。此时惩罚便是一份熵加成加上一个任何策略都无法改变的常数。对 Pendulum 的力矩区间也一样：$[-2, 2]$ 上的均匀密度的熵为 $\log 4 \approx 1.39$ nat，是该区间上任何密度中最大的，$\log 4$ 便取代了 $\log|\mathcal{A}|$ 的位置。SAC 在每一步都施加这份加成：

$$
J(\pi) = \mathbb{E}_{\pi}\Big[ \sum_t \gamma^t \big( r_t + \beta\, H(\pi(\cdot \mid s_t)) \big) \Big].
$$
:eqlabel:`eq_maxent_objective`

智能体在其访问的每个状态上，每获得一 nat 的熵就收集 $\beta$ 单位的奖励，因此*温度* $\beta$ 的单位是每 nat 的奖励。我们沿用 :numref:`sec_regularized` 中的字母 $\beta$。SAC 论文写的是 $\alpha$，而在本书中 $\alpha$ 是时序差分学习的步长。

与 :numref:`sec_ppo` 演员损失中可选的熵加成不同，这一项是目标函数的一部分。它会改变最优解，并且在若干动作几乎一样好的任何状态上，最优策略都保持随机。对连续动作而言，$H$ 是微分熵，即 $-\pi \log \pi$ 在一个密度上的积分；当密度集中在一个长度小于 1 的区间上时，它为负。最大熵强化学习比深度学习更古老 :cite:`Ziebart.Maas.Bagnell.ea.2008`；SAC 就是它的离策略演员-评论家版本。

如同本章的其他方法，SAC 交替进行两类步骤，正如广义策略迭代那样（:numref:`fig_rl_gpi`）：评估把价值估计移向当前策略的价值，而改进把策略移向这些估计所偏好的动作。熵同时改变了这两步。在任何网络出现之前，一个含两个动作的状态就能展示其原理。

### 手算两个动作

取一个含两个动作、价值为 $Q = (1, 0)$ 的状态，并令 $\beta = 0.5$。:numref:`sec_regularized` 证明了 KL 正则化的最优解等于参考分布乘以 $e^{Q/\beta}$ 再重新归一化，且其价值为 $\beta \log Z$。在均匀参考分布下，

$$
\begin{aligned}
\pi^\star(a) &= \frac{e^{Q(a)/\beta}}{Z}, \qquad Z = \sum_a e^{Q(a)/\beta}, \\
\max_\pi \big(\mathbb{E}_\pi[Q] + \beta H(\pi)\big) &= \beta \log Z.
\end{aligned}
$$

这里 $\pi^\star = (e^2, 1)/(e^2 + 1) = (0.88, 0.12)$。它的熵为 $0.37$ nat，$\mathbb{E}_{\pi^\star}[Q] = 0.88$，因此软价值为 $0.88 + 0.5 \cdot 0.37 = 1.06$，恰等于 $0.5 \log(e^2 + 1)$。软价值超过了硬最大值 $1$：倾斜的策略放弃了 $0.12$ 的期望价值，换来 $0.18$ 的熵加成。第二点对后文很重要。括号 $Q(a) - \beta \log \pi^\star(a)$ 对两个动作取相同的值，即 $1 + 0.5 \cdot 0.13$ 与 $0 + 0.5 \cdot 2.13$，均为 $1.06$。在最优解处，单个采样动作便能无误地给出软价值。下面的单元把 $\pi^\star$ 与均匀策略以及一个近乎贪心的策略进行比较：

```{.python .input #sac-soft-evaluation-one-new-term-in-the-target}
%%tab pytorch, jax
Q, beta = np.array([1.0, 0.0]), 0.5
pi_star = np.exp(Q / beta) / np.exp(Q / beta).sum()   # the tilted optimum
for name, pi in (('tilted', pi_star), ('uniform', np.array([0.5, 0.5])),
                 ('nearly greedy', np.array([0.99, 0.01]))):
    bracket = Q - beta * np.log(pi)        # one sampled action's soft value
    print(f'{name:>13}: pi = {pi.round(2)}, E[Q] + beta H = '
          f'{pi @ bracket:.3f}, bracket = {bracket.round(2)}')
print(f'beta log Z = {beta * np.log(np.exp(Q / beta).sum()):.3f}')
```

倾斜策略达到 $\beta \log Z = 1.063$，另外两个策略都达不到它：近乎贪心的策略为 $1.018$，均匀策略为 $0.847$。在它们之下，括号在两个动作之间不相等——均匀策略相差一个单位——因此单个采样动作给出的软价值估计带有噪声。只有在最优解处，这个估计才是精确的。

### 软策略评估
:label:`subsec_sac-soft-evaluation`

一个状态的软价值把在该处收集的熵与未来奖励一并计入，$V^\pi(s) = \mathbb{E}_{a \sim \pi}\big[Q^\pi(s, a) - \beta \log \pi(a \mid s)\big]$，其中 $Q^\pi(s, a)$ 包含所有后续状态的熵加成，但不包含 $s$ 本身的。:numref:`sec_actorcritic` 的评价函数回归到一步目标 $r + \gamma V(s')$ 上，并在终止状态处截断为 $r$。SAC 的评价函数学习的是 $Q$，因此它需要用 $Q$ 来表示下一状态的价值，而它通过上面的恒等式、用一次采样动作便能得到。令 $Q_{w^-}$ 是评价函数 $Q_w$ 的一份变化缓慢的副本，即 :numref:`sec_dqn` 的目标网络，它使回归目标不至于随每次更新而移动。目标是

$$
\begin{aligned}
y &= r + \gamma\, \big(1 - \mathbf{1}(s' \textrm{ terminal})\big) \Big( Q_{w^-}(s', \tilde{a}') - \beta \log \pi_\theta(\tilde{a}' \mid s') \Big), \\
\tilde{a}' &\sim \pi_\theta(\cdot \mid s').
\end{aligned}
$$
:eqlabel:`eq_sac_target`

其中唯一的新项 $-\beta \log \pi_\theta(\tilde{a}' \mid s')$ 是 $s'$ 处的熵加成，通过刚抽出的动作来估计。转移 $(s, a, r, s')$ 来自经验回放缓冲，但 $\tilde{a}'$ 是从当前策略新抽取的，因为 $V^\pi$ 是在被评估的策略之下的期望。缓冲提供已发生的事，策略提供它接下来会做的事。

单次抽取估计的是当前策略的软价值，因此这一步叫软策略评估。它不是 :numref:`sec_regularized` 的 log-sum-exp 回溯，后者计算的是倾斜最优解的价值。二者只在当前策略恰为该最优解时一致，此时括号对每个动作都相同，正如双动作例子那样。软评估就是针对一份被熵加成增广的奖励所做的普通策略评估，因此 :numref:`sec_valueiter` 的论证适用：评估算子的每一次应用都把最大误差按因子 $\gamma$ 缩小，反复应用便收敛到 $Q^\pi$。该论证需要增广奖励有界，因此熵也必须和奖励一样有界。这对有限个动作成立，也对密度保持有界的连续策略成立，我们假定这一点。

### 软策略改进
:label:`subsec_sac-soft-improvement`

改进步同样来自 :numref:`sec_regularized`，那里证明了任何策略的正则化目标都比最优解的价值低一个 KL 散度：

$$
\mathbb{E}_{\pi}[r] - \beta\, D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}}) = \beta \log Z - \beta\, D_{\textrm{KL}}(\pi \Vert \pi^\star),
$$
:eqlabel:`eq_sac_kl_identity`

其中 $\pi^\star \propto \pi_{\textrm{ref}}\, e^{r/\beta}$ 是倾斜最优解。把 $r$ 换成 $Q(s, \cdot)$ 并取均匀参考分布后，在某个状态上最大化 $\mathbb{E}_\pi[Q] + \beta H(\pi)$ 就等价于最小化 $D_{\textrm{KL}}\big(\pi \Vert e^{Q/\beta}/Z\big)$，因为二者只相差与 $\pi$ 无关的 $\beta \log Z$。网络策略通常无法表示这个倾斜分布，于是 SAC 把它移向其函数族中在该散度下最近的成员，即*反向 KL 投影*（reverse-KL projection）。在这个方向上，散度会惩罚策略放在 $e^{Q/\beta}$ 较小处的任何概率质量，因此当倾斜分布有两个分离的峰时，高斯会落在其中一个峰上，而不是摊开在两个峰上（:numref:`subsec_kl_direction`）。把动作写成噪声的可微函数，就得到演员损失

$$
\begin{aligned}
L_{\pi}(\theta) &= \mathbb{E}_{s \sim \mathcal{D},\, z}\Big[ \beta \log \pi_\theta\big(\tilde{a}_\theta(s, z) \mid s\big) - Q_{w}\big(s, \tilde{a}_\theta(s, z)\big) \Big], \\
\tilde{a}_\theta(s, z) &= c \tanh\big(\mu_\theta(s) + \sigma_\theta(s)\, z\big),
\end{aligned}
$$
:eqlabel:`eq_sac_actor`

其中 $z \sim \mathcal{N}(0, I)$，状态取自经验回放缓冲 $\mathcal{D}$。这个损失是一个新鲜动作的负软价值，因此降低它会同时抬高评价函数给出的价值与熵；保持动作在范围内的挤压 $c \tanh$ 是下一部分的主题。它的梯度就是 :numref:`sec_deeprl` 的路径梯度。对高斯动作 $a = \mu + \sigma z$，该梯度为 $\nabla_\mu \mathbb{E}[Q(a)] = \mathbb{E}[Q'(\mu + \sigma z)]$：它对动作本身求微分，而不是给得分加权，并且在该节的例子中，它的单样本方差是 $1.0$，而得分函数是 $21.75$。它需要一个对动作可微的评价函数。在离散动作下，把期望改为对动作求和即可。

如果每个状态上的最大化都是精确的，改进步就会处处提高软价值。

**命题。** 设奖励与熵有界，并设函数族 $\Pi$ 包含 $\pi_{\textrm{old}}$ 且允许每个状态上的策略被独立选取，如同表格型方法那样。若 $\pi_{\textrm{new}}(\cdot \mid s)$ 在每个 $s$ 上最大化 $\mathbb{E}_{a \sim \pi}\big[ Q^{\pi_{\textrm{old}}}(s, a) \big] + \beta H(\pi(\cdot \mid s))$，则 $V^{\pi_{\textrm{new}}} \geq V^{\pi_{\textrm{old}}}$ 处处成立。

**证明。** 记 $H_t$ 为 $\pi_{\textrm{new}}$ 在 $s_t$ 处的熵。由于 $\pi_{\textrm{old}} \in \Pi$，在 $s_0 = s$ 处取最优，再用 $Q^{\pi_{\textrm{old}}}(s, a) = r(s, a) + \gamma\, \mathbb{E}[V^{\pi_{\textrm{old}}}(s_1)]$，得到

$$
\begin{aligned}
V^{\pi_{\textrm{old}}}(s) &\leq \mathbb{E}_{a \sim \pi_{\textrm{new}}}\big[ Q^{\pi_{\textrm{old}}}(s, a) - \beta \log \pi_{\textrm{new}}(a \mid s) \big] \\
&= \mathbb{E}_{\pi_{\textrm{new}}}\big[ r_0 + \beta H_0 + \gamma\, V^{\pi_{\textrm{old}}}(s_1) \big].
\end{aligned}
$$

对 $V^{\pi_{\textrm{old}}}(s_1)$ 应用同样的不等式，再对 $V^{\pi_{\textrm{old}}}(s_2)$ 应用，如此进行 $n$ 次，得到 $V^{\pi_{\textrm{old}}}(s) \leq \mathbb{E}_{\pi_{\textrm{new}}}\big[ \sum_{t < n} \gamma^t (r_t + \beta H_t) \big] + \gamma^n\, \mathbb{E}\big[V^{\pi_{\textrm{old}}}(s_n)\big]$。价值有界，故当 $n \to \infty$ 时最后一项消失，而和趋于 $V^{\pi_{\textrm{new}}}(s)$。$\blacksquare$

SAC 在评价函数仍在学习时就对每个损失各取一步梯度，因此该命题描述的是精确算法，而非我们运行的循环；:citet:`Haarnoja.Zhou.Abbeel.ea.2018` 在其附录 B 中给出了完整论证。

## 挤压高斯策略

### 裁剪与路径梯度

:numref:`sec_deeprl` 的高斯策略抽出一个无界力矩，再让环境把它裁剪到 $[-2, 2]$。这对得分函数估计器没有影响，因为它从不对动作求微分。SAC 的路径估计器则要求微分，而裁剪带来两个问题。区间之外裁剪的导数为零，因此落在边界之外的样本不会给演员任何梯度，即使在边界力矩恰为最优动作的状态上也是如此。而且裁剪把每个边界之外的全部概率都挪到边界本身上，于是被裁剪的分布在该处没有密度，:eqref:`eq_sac_target` 与 :eqref:`eq_sac_actor` 中的 $\log \pi$ 便没有定义。用一个从高斯出发的光滑可逆映射构造有界分布，可以同时消除这两个问题。:numref:`fig_rl_clip_vs_tanh` 把裁剪与我们即将使用的映射 $2 \tanh u$ 并排放在一起。

![把高斯样本 $u$ 裁剪或挤压到 $[-2, 2]$。(a) 裁剪在边界之外斜率为零，因此落在那里的样本不会给演员任何梯度；$2 \tanh u$ 则处处斜率为正。(b) 对 $u \sim \mathcal{N}(0.7, 0.8^2)$，裁剪把上边界之外约 $0.05$ 的概率挪到单个动作 $a = 2$ 上，而被裁剪的分布在该处没有密度；挤压则在整个区间上给出一个密度。](../img/mdl-rl-clip-vs-tanh.svg)
:label:`fig_rl_clip_vs_tanh`

### tanh 变量替换

抽取 $u \sim \mathcal{N}\big(\mu_\theta(s), \sigma_\theta(s)^2\big)$ 并将它挤压为 $a = c \tanh u$。这个映射光滑且递增，因此 $u$ 附近的一个小区间与它在 $a$ 附近的像具有相同的概率，而像的长度按因子 $da/du = c\,(1 - \tanh^2 u)$ 缩短。于是 $a$ 的密度便是高斯密度除以这个因子，逐坐标进行：

$$
\log \pi(a \mid s) = \sum_i \Big[ \log \mathcal{N}\big(u_i;\, \mu_i, \sigma_i\big) - \log\big(1 - \tanh^2 u_i\big) - \log c \Big].
$$
:eqlabel:`eq_tanh_logdet`

和式的每一项都对一个坐标的压缩修正高斯对数密度。:numref:`fig_rl_squashed_density` 展示了某一组均值与幅度下的效果。在 $a = 2$ 附近，挤压把 $u$ 的整个上尾塞进一小段动作区间，于是密度在那里升高。若没有这一修正，表达式便遗漏了这种压缩，积分结果是 $1.13$ 而非 $1$。

![挤压后的高斯。(a) $u \sim \mathcal{N}(0.7, 0.8^2)$ 的密度。(b) 动作 $a = 2\tanh u$ 的密度。有 :eqref:`eq_tanh_logdet` 的雅可比项时，密度积分为 1，并在 $a = 2$ 附近升高，挤压在那里把 $u$ 的上尾压缩进一小段区间。没有它时，表达式就是高斯密度在 $\operatorname{arctanh}(a/2)$ 处的取值，积分为 1.13，并漏掉了这种堆积。](../img/mdl-rl-squashed-density.svg)
:label:`fig_rl_squashed_density`

$\log c$ 这一项不改变演员的梯度，但它平移每个对数密度，进而平移报告的熵以及目标里的 $\beta \log \pi$ 项，幅度为 $\log 2 \approx 0.69$ nat。我们保留它，使报告的熵就是实际力矩分布的熵。

策略网络是 :numref:`sec_deeprl` 的 `GaussianHead`。一个*主干*（trunk）计算特征，一个线性层把它们映射到均值 $\mu_\theta(s)$，而在 `state_std=True` 下，第二个线性层给出 $\log \sigma_\theta(s)$，并被夹在 $[-5, 2]$。SAC 需要一个依赖于状态的幅度，因为它的熵加成是在每个状态上支付的：一个在顶端保持平衡的单摆需要窄的策略，而正在被甩起的单摆可以用宽的策略，单一的共享 $\sigma$ 无法同时提供两者。主干我们用两层 64 单元的 ReLU 层，与下文评价函数的形状相同，以替代 :numref:`sec_deeprl` 的单个 tanh 层；已发表的 SAC 实现也用同样的形状，只是 256 个单元。在我们的运行中这个夹取从不生效，$\log \sigma$ 始终保持在约 $-3.5$ 以上，去掉它也不会改变结果。我们保留它作为保护：它使 $\sigma$ 远离零，从而目标中的 $\log\pi$ 不会因幅度坍缩而爆炸。它并不能限制挤压后动作的熵，因为远离挤压区的均值仍会把熵压低。常见的实现夹取到 $[-20, 2]$。

`SquashedGaussianPolicy` 包装了这个头。`sample` 抽取 $u = \mu + \sigma z$ 并返回挤压后的动作及其对数概率，二者都可微，供各损失使用。`log_prob_u` 从采样器保留的挤压前 $u$ 出发求 :eqref:`eq_tanh_logdet`，因此可微路径上不出现反双曲正切。`act` 为环境抽取一个 NumPy 动作，`act_logp` 返回这样的动作及其对数概率，供本节末尾的测量使用，二者的采样 $u$ 都来自 `_draw`；`act_greedy` 返回挤压后的均值 $c \tanh \mu_\theta(s)$。该类被保存到库中，因为下一节会复用它。

```{.python .input #sac-the-change-of-variables}
%%tab pytorch
class SquashedGaussianPolicy(nn.Module):  #@save
    """d2l.GaussianHead with SAC's network (two ReLU layers and a
    state-dependent standard deviation), squashed through
    a = scale * tanh(u)."""
    def __init__(self, obs_dim, act_dim, hidden=64, scale=2.0, seed=None):
        super().__init__()
        with d2l.seeded(seed):
            trunk = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU(),
                                  nn.Linear(hidden, hidden), nn.ReLU())
            self.policy = d2l.GaussianHead(obs_dim, act_dim, hidden,
                                           state_std=True, trunk=trunk)
        self.scale = scale

    def log_prob_u(self, u, mean, std):
        """log pi at a = scale tanh(u), from the pre-squash u the sampler
        keeps."""
        logdet = 2 * (np.log(2) - u - nn.functional.softplus(-2 * u))
        return (torch.distributions.Normal(mean, std).log_prob(u)
                - logdet - np.log(self.scale)).sum(-1)

    def sample(self, obs):
        """A reparameterized action and its log-probability, differentiable."""
        mean, std = self.policy(obs)
        u = mean + std * torch.randn_like(std)
        return self.scale * torch.tanh(u), self.log_prob_u(u, mean, std)

    @torch.inference_mode()
    def _draw(self, obs, rng):
        """A pre-squash sample u with the head's mean and std, from numpy
        states and the noise of rng."""
        mean, std = self.policy(torch.as_tensor(obs))
        noise = rng.standard_normal(mean.shape, dtype=np.float32)
        return mean + std * torch.as_tensor(noise), mean, std

    def act(self, obs, rng):
        """A sampled action, numpy in and out."""
        return self.scale * np.tanh(self._draw(obs, rng)[0].numpy())

    @torch.inference_mode()
    def act_logp(self, obs, rng):
        """A sampled action and its log-probability, numpy in and out."""
        u, mean, std = self._draw(obs, rng)
        return (self.scale * np.tanh(u.numpy()),
                self.log_prob_u(u, mean, std).numpy())

    @torch.inference_mode()
    def act_greedy(self, obs, rng=None):
        """The squashed mean scale * tanh(mean), numpy in and out."""
        mean = self.policy(torch.as_tensor(obs))[0].numpy()
        return self.scale * np.tanh(mean)
```

```{.python .input #sac-the-change-of-variables}
%%tab jax
class SquashedGaussianPolicy(nnx.Module):  #@save
    """d2l.GaussianHead with SAC's network (two ReLU layers and a
    state-dependent standard deviation), squashed through
    a = scale * tanh(u)."""
    def __init__(self, obs_dim, act_dim, hidden=64, scale=2.0, seed=None):
        rngs = nnx.Rngs(d2l.get_key() if seed is None else seed)
        trunk = nnx.Sequential(
            d2l.Linear(obs_dim, hidden, rngs=rngs), jax.nn.relu,
            d2l.Linear(hidden, hidden, rngs=rngs), jax.nn.relu)
        self.policy = d2l.GaussianHead(obs_dim, act_dim, hidden,
                                       state_std=True, trunk=trunk, rngs=rngs)
        self.scale = scale

    def log_prob_u(self, u, mean, std):
        """log pi at a = scale tanh(u), from the pre-squash u the sampler
        keeps."""
        logdet = 2 * (jnp.log(2.0) - u - jax.nn.softplus(-2 * u))
        return (jax.scipy.stats.norm.logpdf(u, mean, std)
                - logdet - jnp.log(self.scale)).sum(-1)

    def sample(self, obs, key):
        """A reparameterized action and its log-probability, differentiable."""
        mean, std = self.policy(obs)
        u = mean + std * jax.random.normal(key, std.shape)
        return self.scale * jnp.tanh(u), self.log_prob_u(u, mean, std)

    def _draw(self, obs, rng):
        """A pre-squash sample u with the head's mean and std, from numpy
        states and the noise of rng."""
        mean, std = d2l.forward_np(self.policy, obs)   # compiled forward
        noise = rng.standard_normal(mean.shape, dtype=np.float32)
        return mean + std * noise, mean, std

    def act(self, obs, rng):
        """A sampled action, numpy in and out."""
        return self.scale * np.tanh(self._draw(obs, rng)[0])

    def act_logp(self, obs, rng):
        """A sampled action and its log-probability, numpy in and out."""
        u, mean, std = self._draw(obs, rng)
        return (self.scale * np.tanh(u),
                np.asarray(self.log_prob_u(u, mean, std)))

    def act_greedy(self, obs, rng=None):
        """The squashed mean scale * tanh(mean), numpy in and out."""
        return self.scale * np.tanh(d2l.forward_np(self.policy, obs)[0])
```

:begin_tab:`jax`
`_draw`——`act` 与 `act_logp` 共用它——以及 `act_greedy` 都通过 `d2l.forward_np` 运行这个头，后者为每个网络编译一次前向传递，并在每次调用时读取当前参数（:numref:`sec_utils`），因此逐状态行动在更新之后不需要重新编译。
:end_tab:

在 `log_prob_u` 内部，高斯项与雅可比项先在动作坐标上求和，然后才做批上的平均。一个求和而另一个求平均，对 Pendulum 的单一坐标恰好给出正确答案，但对任何更大的动作空间都是错的。

### 一个数值稳定的对数行列式

直接形式 `log(1 - tanh(u)**2)` 在 $\tanh u$ 接近 $1$ 时会让两个几乎相等的数相减，并且当 float32 把 $\tanh u$ 舍入为恰好 $1$ 时会失效。由于 $1 - \tanh^2 u = 4 e^{-2u} / (1 + e^{-2u})^2$，取对数便得到

$$
\log\big(1 - \tanh^2 u\big) = 2\, \big( \log 2 - u - \operatorname{softplus}(-2u) \big),
$$
:eqlabel:`eq_tanh_logdet_stable`

这个恒等式对每个 $u$ 都成立，且不涉及几乎相等的数相减；`log_prob_u` 用的就是它。下面的 float32 计算比较直接形式、一个常见的加了 $10^{-6}$ 的防护版本，以及稳定形式：

```{.python .input #sac-the-stable-form-and-what-the-epsilon-hides-1}
%%tab pytorch, jax
u = np.float32([0, 3, 8, 10, 20])
t = np.tanh(u)
with np.errstate(divide='ignore'):
    naive = np.log(1 - t ** 2)
guarded = np.log(1 - t ** 2 + np.float32(1e-6))
stable = 2 * (np.log(np.float32(2)) - u - np.logaddexp(np.float32(0), -2 * u))
print(f'{"u":>4} {"naive":>10} {"guarded":>10} {"stable":>10}')
for row in zip(u, naive, guarded, stable):
    print(f'{row[0]:4.0f} {row[1]:10.4f} {row[2]:10.4f} {row[3]:10.4f}')
```

直接形式在 $u = 8$ 处已经略有偏差——那里 float32 留给 $1 - \tanh^2 u$ 的有效位很少——并且从 $u = 10$ 起就是 $-\infty$。防护版本避免了无穷大，但它在 $u = 8$ 处比真值高出一 nat 多，且从 $u = 10$ 起停在 $\log 10^{-6} = -13.8155$，因此不再反映进一步的饱和。此时报告的熵与 :eqref:`eq_sac_actor` 的熵项都会出错，而回报曲线看起来却一切正常。

归一化给出了变量替换的第二个独立检验。我们在一张细密的动作网格上求密度的值，在该网格上反演挤压，然后用梯形法则对 :eqref:`eq_tanh_logdet` 积分，分别带与不带雅可比项：

```{.python .input #sac-the-stable-form-and-what-the-epsilon-hides-2}
%%tab pytorch, jax
def squashed_logp(a, mu, sigma, logdet=True):
    up = np.arctanh(a / c)          # only here: the training path keeps u
    lp = (-0.5 * ((up - mu) / sigma) ** 2 - np.log(sigma)
          - 0.5 * np.log(2 * np.pi))
    if logdet:
        lp -= 2 * (np.log(2) - up - np.logaddexp(0, -2 * up)) + np.log(c)
    return lp

a_grid = np.linspace(-c + 1e-6, c - 1e-6, 200_001)
for m, s in ((0.0, 0.5), (0.7, 0.8)):
    w = np.trapezoid(np.exp(squashed_logp(a_grid, m, s)), a_grid)
    wo = np.trapezoid(np.exp(squashed_logp(a_grid, m, s, False)), a_grid)
    print(f'mu = {m}, sigma = {s}: integrates to {w:.6f} with the '
          f'log-det, {wo:.3f} without')
```

有修正时，密度在两组参数下都积分为 $1.000000$；没有修正时，积分结果是 $1.65$ 与 $1.13$。这个误差在 Pendulum 上几乎不会改变回报，却让每个报告的熵都出错，而该检验无需任何训练就把它找了出来。网格在 $\pm c$ 之内、距离 $10^{-6}$ 处停止，那里 $\operatorname{arctanh}$ 为无穷，这也是该检验使用适中 $\sigma$ 的原因。

## 算法

### 双评价函数与 Polyak 目标

噪声估计的最大值是有向上偏的（:numref:`subsec_dqn-max-bias`）：同一数值的两个相互独立的估计，各自带有零均值、标准差为 $\sigma$ 的噪声，其最大值平均而言超过真值约 $0.56\sigma$。沿着评价函数梯度攀爬的演员则连续不断地做着同样的事：它朝那些评价函数恰好高估其价值的动作移动，而自举又把误差带进下一个目标。仿照 TD3，SAC 用不同初始化训练两个评价函数 $Q_{w_1}$ 和 $Q_{w_2}$，并在目标中使用它们的逐点最小值，

$$
y = r + \gamma\, \big(1 - \mathbf{1}(s' \textrm{ terminal})\big) \Big( \min_{j=1,2} Q_{w_j^-}(s', \tilde{a}') - \beta \log \pi_\theta(\tilde{a}' \mid s') \Big),
$$
:eqlabel:`eq_sac_target_twin`

并且在演员损失 :eqref:`eq_sac_actor` 中，用 $\min_j Q_{w_j}$ 替换 $Q_w$。两个评价函数都回归到同一个目标 $y$。在它们不一致之处，最小值采信较低的那个，因此这是一个刻意的悲观估计。在本节末尾，我们会测量这种悲观付出了什么代价、又防止了什么。

每个评价函数都有一个目标副本 $w_j^-$，与 DQN 中一样，但副本不再像 :numref:`sec_dqn` 那样每 250 个环境步整体覆写一次。每次更新后，它朝在线权重移动一小部分 $\nu$：

$$w_j^- \leftarrow \nu\, w_j + (1 - \nu)\, w_j^-, \qquad \nu = 0.005.$$

这种 *Polyak 平均*是半衰期为 $\ln 2/\nu \approx 139$ 次更新的指数移动平均，因此回归目标缓慢漂移，而不是站着不动然后猛跳。只有评价函数有副本。目标中的动作 $\tilde{a}'$ 来自当前策略，目标不需要对该动作做额外的平滑，因为随机策略自己会把目标在其幅度上取平均。:numref:`fig_rl_sac_update` 展示了一次更新的各个部分如何连接。

![一次 SAC 更新。上排：软目标 $y$，由目标评价函数在从当前演员于 $s'$ 处新抽出的动作 $\tilde a'$ 上计算（取两者的最小值，再减去 $\beta \log \pi_\theta(\tilde a' \mid s')$）。中排：评价函数把 $Q_{w_j}(s, a)$ 回归到 $y$ 上。下排：演员损失经由评价函数和新鲜动作 $\tilde a$ 传到演员（红色，路径梯度），温度则在同一个对数概率上有自己的损失；橙色虚线箭头是 Polyak 更新，是唯一一条写入目标评价函数的边。](../img/mdl-rl-sac-update.svg)
:label:`fig_rl_sac_update`

### 自动温度
:label:`subsec_sac-temperature`

固定的 $\beta$ 固定了奖励与熵之间的兑换率，而正确的兑换率取决于奖励的单位。把每个奖励都乘以 $10$，对最优策略的影响等同于把 $\beta$ 除以 $10$（练习 :exref:`ex_sac-quadratic-critic`），因此为某个任务调好的温度，换成其他单位度量的同一任务就不再正确。第二篇 SAC 论文 :cite:`Haarnoja.Zhou.Hartikainen.ea.2018` 改为固定熵。它要求在所访问状态上的熵至少为目标 $\bar H$ 的最优策略，

$$\max_\pi \; \mathbb{E}_\pi\Big[\sum_t \gamma^t r_t\Big] \quad \textrm{subject to} \quad \mathbb{E}_{s}\big[H(\pi(\cdot \mid s))\big] \geq \bar H,$$

并把 $\beta$ 视为该约束的拉格朗日乘子。常见的选择是 $\bar H = -\dim \mathcal{A}$，此处即 $-1$ nat。乘子通过对下式的梯度下降来学习，

$$J(\beta) = -\log\beta \; \mathbb{E}_{s \sim \mathcal{D},\, a \sim \pi_\theta}\big[\log \pi_\theta(a \mid s) + \bar H\big],$$

它对 $\log\beta$ 的导数是 $\hat H - \bar H$，即批上的熵估计 $\hat H = -\mathbb{E}[\log \pi_\theta]$ 超出目标的量。因此，只要策略比目标更随机，一步就会降低 $\beta$，使放弃随机性变得更便宜；而只要策略比目标更确定，一步就会抬高 $\beta$。我们学习 $\log\beta$ 以使 $\beta$ 保持为正，从 $\beta = 1$（常见实现的默认值）出发，并使用学习率与网络相同的 Adam，即 $3 \times 10^{-4}$。只要梯度保持符号，Adam 每步移动参数的幅度约为其学习率，所以只要熵保持在目标之上，$\log \beta$ 每次更新约下降 $3 \times 10^{-4}$。6,000 次更新后，这预测 $\beta \approx e^{-1.8} \approx 0.17$，我们将与实测轨迹比较。

第一篇 SAC 论文已经训练了两个评价函数，外加一个单独的状态价值网络。这里构建的算法没有价值网络，并且如第二篇论文那样学习温度；它就是常见实现所用的版本。

### 更新步与循环

:numref:`sec_dqn` 的经验回放缓冲 `d2l.ReplayBuffer` 把转移 $(s, a, r, s', \textrm{term})$ 存放在预分配的数组中。`add` 存储一条转移，并在缓冲满时覆写最旧的一条；`sample` 均匀地抽取一个批并返回为 `d2l.Batch`。它的动作列存的是整数。`ReplayBufferC` 把这一列加宽为浮点向量，其余一概不动。与策略一样，它也被保存，因为下一节会复用。

```{.python .input #sac-nothing-here-needs-a-ratio-1}
%%tab pytorch, jax
class ReplayBufferC(d2l.ReplayBuffer):  #@save
    """d2l.ReplayBuffer with the action column widened to float vectors."""
    def __init__(self, capacity, obs_dim, act_dim):
        super().__init__(capacity, obs_dim)
        self.act = np.zeros((capacity, act_dim), np.float32)
```

SAC 无需重要性比率就能离策略地学习。评价函数目标 :eqref:`eq_sac_target_twin` 不依赖于收集该转移的策略，因为下一个动作是新抽取的，而演员损失也抽取自己的动作。回放仍然改变了损失所平均的状态分布——缓冲中的状态是被旧策略访问过的——而任何动作概率的比率都修正不了这一点。

:numref:`sec_deeprl` 的 `ActorCritic` 容器——一个策略加一个状态价值网络及其优化器——不适合 SAC，后者有动作价值评价函数、它们的目标副本和一个温度。`SoftActorCritic` 保存演员、一个评价函数列表和一个目标副本列表、$\log\beta$，以及分别为演员、评价函数和 $\log\beta$ 配备的各一个 Adam 优化器。`beta=None` 时温度被学习，从 $\beta = 1$ 出发；给一个数则将其固定。`beta` 以标量数组返回温度。`min_q` 在一列评价函数上求最小值，默认是在线的那些；`q_np` 对 NumPy 输入做同样的事，供末尾的测量使用。

```{.python .input #sac-nothing-here-needs-a-ratio-2}
%%tab pytorch
class SoftActorCritic:
    """One actor, a list of action-value critics, their frozen copies, and
    the temperature beta = exp(log_beta), learned if beta is None."""
    def __init__(self, actor, qs, targets, lr, beta=None):
        self.actor, self.qs, self.targets = actor, qs, targets
        self.opt_pi = torch.optim.Adam(actor.parameters(), lr=lr)
        self.opt_q = torch.optim.Adam(
            [p for q in qs for p in q.parameters()], lr=lr)
        start = 1.0 if beta is None else beta   # a learned beta starts at 1
        self.log_beta = torch.tensor(float(np.log(start)),
                                     requires_grad=beta is None)
        self.opt_beta = (torch.optim.Adam([self.log_beta], lr=lr)
                         if beta is None else None)

    @property
    def beta(self):
        """The temperature exp(log_beta), a scalar tensor without gradient."""
        return self.log_beta.detach().exp()

    def min_q(self, obs, act, nets=None):
        """min_j Q_j(s, a) over the online critics, or over `nets`."""
        x = torch.cat([obs, act], -1)
        return torch.min(torch.stack(
            [q(x).squeeze(-1) for q in (self.qs if nets is None else nets)]),
            0).values

    def q_np(self, obs, act):
        """min_j Q_j(s, a), numpy in and out."""
        with torch.inference_mode():
            return self.min_q(torch.as_tensor(obs),
                              torch.as_tensor(act)).numpy()
```

```{.python .input #sac-nothing-here-needs-a-ratio-2}
%%tab jax
class SoftActorCritic(nnx.Module):
    """One actor, a list of action-value critics, their frozen copies, and
    the temperature beta = exp(log_beta), learned if beta is None."""
    def __init__(self, actor, qs, targets, lr, beta=None):
        self.actor = actor
        self.qs, self.targets = nnx.List(qs), nnx.List(targets)
        self.opt_pi = nnx.Optimizer(actor, optax.adam(lr), wrt=nnx.Param)
        self.opt_q = nnx.Optimizer(self.qs, optax.adam(lr), wrt=nnx.Param)
        self.learn_beta = beta is None
        start = 1.0 if beta is None else beta   # a learned beta starts at 1
        self.temp = nnx.Dict(log_beta=nnx.Param(jnp.log(start)))
        self.opt_beta = nnx.Optimizer(self.temp, optax.adam(lr),
                                      wrt=nnx.Param)

    @property
    def beta(self):
        """The temperature exp(log_beta), a scalar array."""
        return jnp.exp(self.temp.log_beta[...])

    def min_q(self, obs, act, nets=None):
        """min_j Q_j(s, a) over the online critics, or over `nets`."""
        nets = self.qs if nets is None else nets
        x = jnp.concatenate([obs, act], -1)
        return jnp.min(jnp.stack([q(x).squeeze(-1) for q in nets]), 0)

    def q_np(self, obs, act):
        """min_j Q_j(s, a), numpy in and out, through compiled forwards."""
        x = np.concatenate([obs, act], -1)
        return np.min([d2l.forward_np(q, x) for q in self.qs], 0)[..., 0]
```

`make_critic` 构建一个评价函数，即一个从拼接的状态和动作到一个数的网络，含两层 64 单元的 ReLU 层。`make_sac` 构建一个智能体，其目标副本一开始与评价函数完全相同。

```{.python .input #sac-the-update-step-and-the-loop-1}
%%tab pytorch
def make_critic(in_dim):
    """Q(s, a) from the concatenated state and action."""
    return nn.Sequential(nn.Linear(in_dim, 64), nn.ReLU(),
                         nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))

def make_sac(seed, obs_dim, act_dim, num_critics=2, lr=3e-4, beta=None):
    """A seeded agent whose target critics start as copies of the critics."""
    torch.manual_seed(seed)
    actor = SquashedGaussianPolicy(obs_dim, act_dim)
    qs = [make_critic(obs_dim + act_dim) for _ in range(num_critics)]
    return SoftActorCritic(actor, qs, [copy.deepcopy(q) for q in qs], lr,
                           beta)
```

```{.python .input #sac-the-update-step-and-the-loop-1}
%%tab jax
def make_critic(in_dim, *, rngs):
    """Q(s, a) from the concatenated state and action."""
    return nnx.Sequential(d2l.Linear(in_dim, 64, rngs=rngs), jax.nn.relu,
                          d2l.Linear(64, 64, rngs=rngs), jax.nn.relu,
                          d2l.Linear(64, 1, rngs=rngs))

def make_sac(seed, obs_dim, act_dim, num_critics=2, lr=3e-4, beta=None):
    """A seeded agent whose target critics start as copies of the critics."""
    rngs = nnx.Rngs(seed)          # one stream: the actor's key, then critics
    actor = SquashedGaussianPolicy(obs_dim, act_dim, seed=rngs())
    qs = [make_critic(obs_dim + act_dim, rngs=rngs)
          for _ in range(num_critics)]
    return SoftActorCritic(actor, qs, [nnx.clone(q) for q in qs], lr, beta)
```

一次更新遵循 :numref:`fig_rl_sac_update`，它的三个损失由三个函数承载。`soft_target` 在来自在线策略的新鲜动作上计算目标 :eqref:`eq_sac_target_twin`；它是回归的数据，因此没有梯度流入。`critic_loss` 把每个评价函数都回归到这同一个目标上，而 `actor_loss` 是 :eqref:`eq_sac_actor` 用评价函数最小值、在新鲜的重参数化动作上的版本；它还返回对数概率，供温度的损失复用。

```{.python .input #sac-the-update-step-and-the-loop-2}
%%tab pytorch
def soft_target(agent, rew, next_obs, term, beta, gamma):
    """eq_sac_target_twin at a fresh action from the live policy."""
    with torch.no_grad():                     # the critic target is data
        a2, logp2 = agent.actor.sample(next_obs)
        return rew + gamma * (1 - term) * (
            agent.min_q(next_obs, a2, agent.targets) - beta * logp2)

def critic_loss(qs, obs, act, y):
    """Squared error of every critic against the one shared target y."""
    x = torch.cat([obs, act], -1)
    return sum(((q(x).squeeze(-1) - y) ** 2).mean() for q in qs)

def actor_loss(actor, min_q, obs, beta):
    """beta log pi - min_j Q_j at a fresh reparameterized action; also
    returns log pi."""
    a, logp = actor.sample(obs)
    return (beta * logp - min_q(obs, a)).mean(), logp
```

```{.python .input #sac-the-update-step-and-the-loop-2}
%%tab jax
def soft_target(agent, rew, next_obs, term, beta, gamma, key):
    """eq_sac_target_twin at a fresh action from the live policy."""
    a2, logp2 = agent.actor.sample(next_obs, key)
    return rew + gamma * (1 - term) * (
        agent.min_q(next_obs, a2, agent.targets) - beta * logp2)

def critic_loss(qs, obs, act, y):
    """Squared error of every critic against the one shared target y."""
    x = jnp.concatenate([obs, act], -1)
    return sum(((q(x).squeeze(-1) - y) ** 2).mean() for q in qs)

def actor_loss(actor, min_q, obs, beta, key):
    """beta log pi - min_j Q_j at a fresh reparameterized action; also
    returns log pi."""
    a, logp = actor.sample(obs, key)
    return (beta * logp - min_q(obs, a)).mean(), logp
```

`sac_step` 执行这次更新。评价函数在 `critic_loss` 上走一步，然后演员在 `actor_loss` 上走一步。若智能体学习 $\beta$，温度就用演员的对数概率在 $J(\beta)$ 上走一步。最后目标评价函数按 $\nu$ 移动，在代码里叫 `polyak`。这一步返回 $\log\pi_\theta$ 的批均值，其负值估计策略的熵，并把它留在设备上，使训练循环不必等待每次更新。

```{.python .input #sac-one-update-1}
%%tab pytorch
def descend(opt, loss):
    """One optimizer step on a loss."""
    opt.zero_grad()
    loss.backward()
    opt.step()

def sac_step(agent, obs, act, rew, next_obs, term, gamma, polyak,
             target_entropy):
    """One SAC update: soft critic regression, pathwise actor step, Polyak
    averaging, and, if the agent learns beta, one temperature step toward
    the target entropy. Returns the batch mean of log pi."""
    beta = agent.beta
    y = soft_target(agent, rew, next_obs, term, beta, gamma)
    descend(agent.opt_q, critic_loss(agent.qs, obs, act, y))
    loss_pi, logp = actor_loss(agent.actor, agent.min_q, obs, beta)
    descend(agent.opt_pi, loss_pi)
    if agent.opt_beta is not None:   # entropy above target: beta falls
        descend(agent.opt_beta, -agent.log_beta * (logp.detach().mean()
                                                   + target_entropy))
    with torch.no_grad():                     # Polyak: the drifting copy
        for q, tnet in zip(agent.qs, agent.targets):
            for pt, pq in zip(tnet.parameters(), q.parameters()):
                pt.lerp_(pq, polyak)
    return logp.detach().mean()
```

```{.python .input #sac-one-update-1}
%%tab jax
@nnx.jit
def sac_step(agent, obs, act, rew, next_obs, term, key, gamma, polyak,
             target_entropy):
    """One SAC update: soft critic regression, pathwise actor step, Polyak
    averaging, and, if the agent learns beta, one temperature step toward
    the target entropy. Returns the batch mean of log pi."""
    k1, k2 = jax.random.split(key)
    beta = agent.beta
    y = soft_target(agent, rew, next_obs, term, beta, gamma, k1)
    agent.opt_q.update(agent.qs, nnx.grad(critic_loss)(agent.qs, obs, act, y))
    grads, logp = nnx.grad(actor_loss, has_aux=True)(agent.actor,
                                                     agent.min_q, obs, beta, k2)
    agent.opt_pi.update(agent.actor, grads)
    if agent.learn_beta:          # entropy above target: beta falls
        grads = nnx.grad(lambda temp: -temp.log_beta[...] * (
            logp.mean() + target_entropy))(agent.temp)
        agent.opt_beta.update(agent.temp, grads)
    for q, tnet in zip(agent.qs, agent.targets):   # Polyak: the drifting copy
        nnx.update(tnet, optax.incremental_update(
            nnx.state(q, nnx.Param), nnx.state(tnet, nnx.Param), polyak))
    return logp.mean()
```

:begin_tab:`pytorch`
`descend` 在一个损失上走一步优化器；`lerp_` 把每个目标权重朝其评价函数的权重移动分数 `polyak` 的距离。
:end_tab:

:begin_tab:`jax`
`sac_step` 用 `nnx.jit` 编译，因此它接收批的数组和一个随机键，而不是 `d2l.Batch`。`nnx.grad` 对每个损失关于其第一个参数——评价函数或演员——求微分；目标 `y` 作为数据进入评价函数的损失。批的形状从不改变，因此这一步只编译一次。`optax.incremental_update` 计算每个评价函数的参数与其副本的 Polyak 平均。
:end_tab:

`train_sac` 在 Pendulum 上运行一个智能体。最初的 `warmup` 步使用均匀随机力矩；此后由演员行动，并且每个环境步之后跟着 `utd` 次更新。这个*更新-数据比*是每个环境步所走的梯度步数。循环存储的是 `terminated` 而非 `truncated`。Pendulum 从不终止，其回合只在 200 步的时间限制处结束，因此存储的标志始终为零，评价函数跨过截断点自举，这正是时间限制所要求的（:numref:`sec_deeprl`）。每个回合结束时，循环产出步数、该回合的回报、该回合各次更新上 $-\log\pi_\theta$ 的均值（作为熵的估计），以及当前的 $\beta$。更新比和缓冲是参数，这样下面的每个实验都用这同一个循环，它就是 :numref:`sec_dqn` 中 `train_dqn` 的离策略循环换成连续动作。`make_update` 把 `sac_step` 绑定到智能体上，并把采样的 `d2l.Batch` 转成数组。它还为本次运行的采样噪声设置种子，因此一次运行无论单独运行还是跟在其他运行之后，结果都相同。

```{.python .input #sac-one-update-2}
%%tab pytorch
def make_update(agent, seed, **hp):
    """sac_step bound to the agent, on a d2l.Batch; seeds this run's
    sampling noise."""
    torch.manual_seed(seed)
    def update(b):
        return sac_step(agent, *map(torch.as_tensor, (
            b.obs, b.act, b.rew, b.next_obs, b.term)), **hp)
    return update
```

```{.python .input #sac-one-update-2}
%%tab jax
def make_update(agent, seed, **hp):
    """sac_step bound to the agent, on a d2l.Batch; every update folds its
    count into this run's key, for fresh sampling noise."""
    step_fn = nnx.cached_partial(sac_step, agent)
    key, n = jax.random.key(seed), 0
    def update(b):
        nonlocal n
        n += 1
        return step_fn(*map(jnp.asarray, (b.obs, b.act, b.rew, b.next_obs,
                                          b.term)),
                       jax.random.fold_in(key, n), **hp)
    return update
```

:begin_tab:`jax`
`nnx.cached_partial` 把智能体一次性绑定到已编译的步上，因此循环不必在每次调用时遍历智能体的模块。
:end_tab:

```{.python .input #sac-the-update-step-and-the-loop-3}
%%tab pytorch, jax
def train_sac(seed, agent, buffer, num_env_steps, utd=1, warmup=1_000,
              batch_size=256, gamma=0.99, polyak=0.005, target_entropy=-1.0):
    """SAC on Pendulum: `warmup` uniformly random steps, then `utd` updates
    per environment step. Yields (env step, episode return, policy
    entropy, beta) at the end of every episode."""
    update = make_update(agent, seed, gamma=gamma, polyak=polyak,
                         target_entropy=target_entropy)
    rng, env = np.random.default_rng(seed), gym.make('Pendulum-v1')
    scale, act_dim = agent.actor.scale, buffer.act.shape[1]
    obs, ep_return = env.reset(seed=seed)[0], 0.0
    logp_sum, n_upd = 0.0, 0
    for t in range(1, num_env_steps + 1):
        a = (rng.uniform(-scale, scale, act_dim).astype(np.float32)
             if t <= warmup else agent.actor.act(obs, rng))
        next_obs, rew, terminated, truncated, _ = env.step(a)
        buffer.add(obs, a, rew, next_obs, float(terminated))
        obs, ep_return = next_obs, ep_return + rew
        for _ in range(utd if t >= warmup else 0):
            logp_sum = logp_sum + update(buffer.sample(batch_size, rng))
            n_upd += 1
        if terminated or truncated:   # read the device sum once per episode
            yield (t, ep_return, float(-logp_sum / n_upd) if n_upd else np.nan,
                   float(agent.beta))
            obs, ep_return = env.reset()[0], 0.0
            logp_sum, n_upd = 0.0, 0
```

`run_arm` 在多个种子上训练一个配置，并保留智能体以供后续测量。它的缓冲保存一次运行的全部转移。我们从双评价函数加学习温度的两个配置开始：20,000 步每环境步一次更新，以及 4,000 步每步十次更新。

```{.python .input #sac-one-update-3}
%%tab pytorch, jax
def run_arm(seeds, num_env_steps, utd=1, num_critics=2, beta=None):
    """Train one SAC configuration per seed. Returns the agents and, per
    seed, an array of per-episode rows (step, return, entropy, beta)."""
    agents = [make_sac(seed, 3, 1, num_critics, beta=beta) for seed in seeds]
    runs = [np.array(list(train_sac(seed, agent,
                                    ReplayBufferC(num_env_steps, 3, 1),
                                    num_env_steps, utd=utd)))
            for seed, agent in zip(seeds, agents)]
    return agents, runs

seeds, agents, runs = range(num_seeds), {}, {}
agents['UTD 1'], runs['UTD 1'] = run_arm(seeds, num_env_steps)
agents['UTD 10'], runs['UTD 10'] = run_arm(seeds, 4_000, utd=10)
```

## 样本效率与校准

### 回报随环境步的变化
:label:`subsec_sac-sample-efficiency`

图中画出每个回合的回报（对最后五个回合取平均）随环境步的变化，并标出 $-200$ 作为能甩起并保持平衡的控制器的水平。`crossings` 对一个臂的每个种子列出该运行的五回合平均首次达到该水平的步数，由 :numref:`sec_actorcritic` 的 `d2l.steps_to` 求得；若某个运行从未达到，则标记为 `inf`。

```{.python .input #sac-sample-efficiency-on-the-axis-that-bills}
%%tab pytorch, jax
def crossings(arm):
    """Per seed of an arm, the env step at which the five-episode average
    return first reaches -200."""
    return ', '.join(f'{d2l.steps_to(r, -200, 5):.0f}' for r in runs[arm])

grid = np.arange(1_000, num_env_steps + 1, 200)
curves = {arm: d2l.on_grid(runs[arm], grid, 1, smooth=5) for arm in runs}
curves['UTD 10'][:, grid > 4_000] = np.nan      # those runs end at 4,000
d2l.plot_curves(curves, x=grid / 1000, xlabel='thousand environment steps',
                ylabel='episode return', reference=-200)
for arm in runs:
    print(f'{arm}: steps to a five-episode average of -200, per seed '
          f'{crossings(arm)}')
```

在每环境步一次更新下，每个种子都在约五千到一万一千个环境步后越过 $-200$。带学习基线的 REINFORCE 在同一任务上越过同一水平，是在几十万步之后（:numref:`sec_deeprl`），多出一到两个数量级。三个改动解释了这一差距。回放让每个环境步都能驱动一次梯度步，而 REINFORCE 花了 1,600 步才做一次更新。自举的目标让评价函数能从单条转移而不是整个回报中学习。路径梯度则把评价函数关于价值如何随力矩变化的知识直接送进演员。

在曲线上升之前，它们先下降。随机预热力矩下的回合回报约为 $-1{,}200$；一旦演员接管，回报在 1,500 到 3,000 步之间跌到约 $-1{,}600$，比随机还差，然后才开始爬升。有两种行为都可能付出这么大代价：演员可能让单摆旋转而招致速度代价，或者把单摆按在底部而招致最大的角度代价。为了区分它们，我们测量一个策略对单摆做了什么：`behavior` 运行十个回合，报告平均回报、$\cos\vartheta$ 的均值——在底部为 $-1$、在顶端为 $1$——以及平均速度 $|\dot\vartheta|$。三个固定控制器作为参照：零力矩、一个总是沿运动方向以力矩 $2\,\mathrm{sign}(\dot\vartheta)$ 推进的旋转控制器，以及一个对抗一切运动的阻尼控制器 $-2\tanh(2\dot\vartheta)$。

```{.python .input #sac-return-against-environment-steps-1}
%%tab pytorch, jax
def behavior(policy, num_episodes=10, seed=0):
    """Mean return, cos(theta) and |theta dot| over a policy's episodes."""
    env, rng = gym.make('Pendulum-v1'), np.random.default_rng(seed)
    env.reset(seed=seed)
    ret, states = 0.0, []
    for _ in range(num_episodes):
        obs, done = env.reset()[0], False
        while not done:
            obs, rew, terminated, truncated, _ = env.step(policy(obs, rng))
            done, ret = terminated or truncated, ret + rew
            states.append(obs)
    s = np.array(states)
    return ret / num_episodes, s[:, 0].mean(), np.abs(s[:, 2]).mean()

policies = {'zero torque': lambda obs, rng: np.zeros(1, np.float32),
            'spin': lambda obs, rng: 2 * np.sign(obs[2:]),
            'damp': lambda obs, rng: -2 * np.tanh(2 * obs[2:])}
```

我们把它们与每个种子在 2,000 步——处于下凹之中——的演员，以及一个训练好的智能体相比较。由于每次运行都设置自己的种子，把一个种子再训练 2,000 步会重走上图中它运行的起点。我们测量演员的平均动作 $c \tanh \mu_\theta(s)$：

```{.python .input #sac-return-against-environment-steps-2}
%%tab pytorch, jax
for seed in seeds:
    agent = make_sac(seed, 3, 1)
    for _ in train_sac(seed, agent, ReplayBufferC(2_000, 3, 1), 2_000):
        pass
    policies[f'SAC at 2k, seed {seed}'] = agent.actor.act_greedy
policies['SAC at 20k, seed 0'] = agents['UTD 1'][0].actor.act_greedy
print(f'{"policy":>18} {"return":>8} {"cos theta":>10} {"|theta dot|":>12}')
for name, policy in policies.items():
    ret, cos, speed = behavior(policy)
    print(f'{name:>18} {ret:8.0f} {cos:10.2f} {speed:12.2f}')
```

2,000 步之后，每个演员都把单摆保持在底部附近（$\cos\vartheta$ 约 $-0.9$），并且几乎静止（速度约每秒一弧度或更低）。它的表现像阻尼控制器——三个参照中得分最差的那个——而训练好的智能体则把单摆保持在顶端附近。旋转控制器以截然不同的运动获得相近的回报：快速且 $\cos\vartheta$ 接近零，而没有一个演员表现出这种行为。所以演员先学会阻尼摆动，让单摆挂在代价最高的位置，之后才学会向它注入能量并把它甩起。在全部二十次运行中，2,000 步时演员的平均动作都以同样的方式把单摆按在底部。一个可能的原因（我们未单独验证）是：年轻评价函数只把代价向前传播了几步，而在几步之内，动作能改变的主要是速度与力矩代价，于是阻尼看起来最优。

第二条曲线是每环境步十次更新。它在 2,400 到 4,000 个环境步后越过 $-200$，而每步一次更新是 5,400 到 11,200，少了约 2.5 倍。它的下凹来得更早，在 1,200 步附近，1,600 步时已经消失。省下的环境步是用计算换来的：直到越过阈值，更高的比率要多走约三倍的梯度步，而整个 4,000 步的运行共走 30,000 步梯度，约为 20,000 步运行 19,000 步的 1.6 倍。更高的更新比用计算交换交互，这正是机械臂想要的交换。低于 2,400 步时这条路几乎没有可图的余地，因为前 1,000 步是随机的，而五回合平均在 2,000 步之前不可能达到 $-200$。在更难的任务上，这种交换会撞上两个限制。其一是下文要考察的高估。其二是*首因偏差*（primacy bias）：一个在最初几条转移上更新了很多次的网络会把它们拟合得过紧，以至于从之后的数据中学习得很差，定期重置网络同时保留缓冲是一种标准补救 :cite:`Nikishin.Schwarzer.DOro.ea.2022`。

### 熵与温度
:label:`subsec_sac-entropy`

为了看学习到的温度做了什么，我们把它与固定的 $\beta = 0.2$——许多实现使用的值——比较，在每环境步一次更新下再跑三组：

```{.python .input #sac-entropy-and-temperature-1}
%%tab pytorch, jax
agents['beta = 0.2'], runs['beta = 0.2'] = run_arm(seeds, num_env_steps,
                                                    beta=0.2)
print(f'beta = 0.2: steps to -200, per seed {crossings("beta = 0.2")}')
```

固定温度与学习温度在同样的步数范围内越过 $-200$，且二者都没有一致地更早。二者的熵估计（对照目标 $-1$ nat）：

```{.python .input #sac-the-entropy-the-policy-keeps-1}
%%tab pytorch, jax
pair = {'learned beta': runs['UTD 1'], 'beta = 0.2': runs['beta = 0.2']}
grid = np.arange(2_000, num_env_steps + 1, 200)
d2l.plot_curves({arm: d2l.on_grid(r, grid, 2, smooth=5)
                 for arm, r in pair.items()},
                x=grid / 1000, xlabel='thousand environment steps',
                ylabel='policy entropy (nats)', reference=-1)
for arm, r in pair.items():
    print(f'{arm}: entropy over the last 20 episodes, per seed '
          f'{np.round([np.nanmean(x[-20:, 2]) for x in r], 2)}')
```

学习温度下，熵从一 nat 之上稳步落到目标附近，并从约 15,000 步起保持在附近。固定 $\beta = 0.2$ 时，熵在学习甩起的过程中下凹到零以下几个十分之一 nat，然后再度回升。单摆一旦平衡，评价函数在最优力矩附近几乎平坦，于是幅度几乎不损失价值：对在动作上二次、曲率为 $h$ 的评价函数，最优高斯的方差为 $\beta/h$（练习 :exref:`ex_sac-quadratic-critic`），而更平坦的评价函数允许更宽的策略。到 20,000 步时回升仍在进行，因此固定温度下最终的熵取决于运行在何时停止。两种配置的温度，对数尺度：

```{.python .input #sac-entropy-and-temperature-2}
%%tab pytorch, jax
d2l.plot_curves({arm: d2l.on_grid(r, grid, 3) for arm, r in pair.items()},
                x=grid / 1000, xlabel='thousand environment steps',
                ylabel='temperature beta', yscale='log')
print('learned beta, median over seeds at 2k, 7k and 20k steps:',
      np.median(d2l.on_grid(pair['learned beta'], [2_000, 7_000, 20_000], 3),
                axis=0).round(3))
```

直到约 10,000 步，学习到的 $\beta$ 在对数尺度上沿一条直线从 $1$ 下降：这正是熵超过目标期间、Adam 每次更新约一个学习率的步。当运行越过 $-200$ 时它约为 $0.2$，接近 6,000 次更新后 $0.17$ 的预测。熵一旦达到目标，下降便放缓，$\beta$ 最终停在百分之几。随着评价函数变平而调低 $\beta$，学习到的温度消除了熵的下凹与反弹；它并不改变单摆学得多快。

训练回报来自随机策略，因为熵是该策略所最大化目标的一部分。我们还对每个训练好的智能体评估其平均动作 $c\tanh\mu_\theta(s)$，各测二十个回合：

```{.python .input #sac-the-entropy-the-policy-keeps-2}
%%tab pytorch, jax
env = gym.make('Pendulum-v1')
for arm in runs:
    greedy_return, cost = [], []
    for seed, agent in zip(seeds, agents[arm]):
        env.reset(seed=100 + seed)
        g = d2l.evaluate(env, agent.actor.act_greedy, num_episodes=20)
        env.reset(seed=100 + seed)
        s = d2l.evaluate(env, agent.actor.act, num_episodes=20,
                         rng=np.random.default_rng(1000 + seed))
        greedy_return.append(g)
        cost.append(g - s)
    print(f'{arm:>10}: mean action {np.round(greedy_return)}, '
          f'cost of sampling {np.round(cost, 1)}')
```

每个智能体的平均动作的回报在约 $-120$ 到 $-190$ 之间，而改用从策略中采样，至多改变约十点的回报。学习到的、依赖状态的幅度以极小的回报代价保持了策略的随机性。

### 评价函数校准
:label:`subsec_sac-calibration`

演员沿着自己的评价函数攀爬，因此评价函数的误差就成了演员的误差。为了看两个评价函数的最小值是否达到了它的设计目的，我们把一个回合起始状态处的预测，与策略随后实际收集到的回报相比较。对每个智能体，我们运行二十个随机回合，记录 $\min_j Q_{w_j}(s_0, a_0)$ 与实际实现的折扣软回报 $r_0 + \sum_{t \geq 1} \gamma^t \big(r_t - \beta \log \pi_\theta(a_t \mid s_t)\big)$——后者正是软评价函数所预测的量。实际实现的回报还计入 $-\beta \log \pi_\theta(a_0 \mid s_0)$，其均值为 $s_0$ 处熵的 $\beta$ 倍，对这些智能体而言量级在 $0.1$ 以下。它在第 200 步停止，而评价函数跨过时间限制自举、预测一个没有终点的回报；缺失的尾部是第 200 步价值的 $\gamma^{200} \approx 0.13$ 倍，而平衡的单摆在该处的价值接近零。

为了得到没有最小值的评价函数，我们在每环境步十次更新下——即上文双评价函数学得最快的那种设置——训练单评价函数的智能体：

```{.python .input #sac-critic-calibration-1}
%%tab pytorch, jax
agents['single'], runs['single'] = run_arm(seeds, 4_000, utd=10,
                                            num_critics=1)
print(f'single critic, UTD 10: steps to -200, per seed '
      f'{crossings("single")}')
```

在这个比率下，单评价函数与双评价函数在同样的步数范围内达到 $-200$，因此回报区分不开二者。校准可以：

```{.python .input #sac-honest-promises-predicted-against-delivered}
%%tab pytorch, jax
def calibration(agent, seed, gamma=0.99, num_episodes=20):
    """Mean predicted min_j Q(s0, a0) and mean realized discounted soft
    return, at the agent's temperature beta."""
    rng, env = np.random.default_rng(seed), gym.make('Pendulum-v1')
    env.reset(seed=seed)
    beta, preds, softs = float(agent.beta), [], []
    for _ in range(num_episodes):
        obs, done, disc, soft = env.reset()[0], False, 1.0, 0.0
        a, logp = agent.actor.act_logp(obs, rng)
        preds.append(float(agent.q_np(obs, a)))
        while not done:
            obs, rew, terminated, truncated, _ = env.step(a)
            done = terminated or truncated
            soft += disc * (rew - beta * logp)
            disc *= gamma
            if not done:
                a, logp = agent.actor.act_logp(obs, rng)
        softs.append(soft)
    return np.mean(preds), np.mean(softs)

for name, arm in (('twin, UTD 1', 'UTD 1'), ('twin, UTD 10', 'UTD 10'),
                  ('single, UTD 10', 'single')):
    for seed, agent in zip(seeds, agents[arm]):
        pred, soft = calibration(agent, 200 + seed)
        print(f'{name:>14}, seed {seed}: predicted {pred:7.1f}, '
              f'realized {soft:7.1f}, gap {pred - soft:+6.1f}')
```

双评价函数的最小值在几乎每次运行中都低于实际实现的回报，在其他运行中也至多高出几个点。单评价函数在每次运行中的预测都高于双最小值，并在大多数运行中高于实际回报。在每个配置的二十次运行中，这些符号都与上述一致，而差距的大小逐次运行在几十点之间波动。因此，最小值防止了单评价函数在此表现出的高估，而最小值本身又预测得过低；在 Pendulum 上，两者都不改变回报。更高的更新比是否会让单评价函数高估得更多，是练习 :exref:`ex_sac-update-ratio` 的主题。

如今单摆从几千个环境步中就学会了，而更高的更新比则用计算换取更多的环境步。每条转移仍然只教评价函数一个数——一次回归的目标——即便每步十次更新，甩起也用去了几千条转移。推过几次秋千的人就能预测它接下来会往哪儿去。:numref:`sec_model_based` 要问的是：一个从转移中学到单摆物理的智能体，能否从几百步起就规划出上摆的路径。

## 小结

SAC 用离策略的演员-评论家最大化奖励加熵。软策略评估在评价函数的自举目标中加入 $-\beta \log \pi$，软策略改进通过穿过评价函数的路径梯度把演员移向 $e^{Q/\beta}$ 的反向 KL 投影。tanh 挤压保持动作有界，其对数密度需要变量替换项，并以稳定的形式计算。带 Polyak 平均副本的双评价函数防止评价函数高估，学习到的温度把熵保持在目标上，而不是固定奖励与熵之间的兑换率。在 Pendulum 上，SAC 在每步一次更新时约五千到一万一千个环境步内甩起，每步十次更新时约三千步内，比 REINFORCE 尽一至两个数量级。

## 练习

1. **目标中的熵。** :eqref:`eq_sac_target` 中的项 $-\beta \log \pi_\theta$ 使评价函数重视在后续状态收集的熵，而 :numref:`sec_ppo` 的熵加成只在演员损失中起作用。考虑一个起始状态 $s_0$，它有两个动作 L 和 R，奖励都是 $0$。动作 L 通向只有一个可用动作的状态 $s_L$，动作 R 通向有 $n$ 个可用动作的状态 $s_R$。$s_L$ 和 $s_R$ 处的每个动作奖励都是 $0$ 并结束回合。
    1. 在 :eqref:`eq_maxent_objective` 下，计算 $s_L$ 与 $s_R$ 的最优软价值，以及 $s_0$ 处选择 R 的最优概率。对 $n = 10$、$\gamma = 0.99$ 求出该概率。它如何依赖于 $\beta$？
    1. 假设评价函数目标省略 $-\beta \log \pi_\theta$，而演员损失保留 $\beta \log \pi_\theta$。演员会收敛到 R 的哪个概率？这个变体优化的是哪个目标？
    1. :numref:`sec_regularized` 的 KL 惩罚若取在每个状态可用动作上的均匀参考分布，则与熵加成相差一个常数而等价。用这一惩罚重做 a 问。为什么这个常数在这里会改变最优策略，而在 Pendulum 上却不会？
   :exlabel:`ex_sac-entropy-in-target`

1. [code] **二次评价函数。** 在其最优动作 $a^\star$ 附近，设评价函数在一维动作上是二次的，$Q(s, a) = Q(s, a^\star) - \frac{h}{2} (a - a^\star)^2$，曲率 $h > 0$，并设策略为未挤压的高斯 $\mathcal{N}(\mu, \sigma^2)$。
    1. 在 $\mu$ 与 $\sigma$ 上最大化 $\mathbb{E}_{a \sim \pi}[Q(s, a)] + \beta H(\pi)$。证明最大化者是倾斜分布 $e^{Q(s, \cdot)/\beta}/Z$，从而 :numref:`subsec_sac-soft-improvement` 的反向 KL 投影对这个函数族是精确的。
    1. 证明最优策略损失 $Q(s, a^\star) - \mathbb{E}_{a \sim \pi}[Q(s, a)] = \beta/2$，与 $h$ 无关。
    1. :numref:`sec_regularized` 的练习 :exref:`ex_regularized-identifiability`c 曾对一个单次决策证明：缩放奖励与把 KL 系数除以同一因子等效。证明在任何 MDP 中，把每个奖励乘以 $k > 0$，与把 $\beta$ 除以 $k$ 在 :eqref:`eq_maxent_objective` 下给出相同的最优策略。为什么当奖励的单位改变时，固定的 $\beta$ 必须重新调整？
    1. 令 $\beta \to 0$。$\sigma$ 会怎样？在 $\beta = 0$、$\sigma_\theta = 0$ 时，损失 :eqref:`eq_sac_actor` 变为 $-Q_w\big(s, c \tanh \mu_\theta(s)\big)$，即 DDPG :cite:`Lillicrap.Hunt.Pritzel.ea.2016` 的确定性演员的损失。这样的智能体的探索从何而来？这一限制与 :numref:`sec_deeprl` 的问题 :exref:`ex_deep-rl-gaussian-score`b 有何关联？
    1. 在每个奖励进入缓冲之前都乘以 $10$，保持报告的回合回报不缩放，并用固定 $\beta = 0.2$ 和学习温度各训练一个种子。先用 c 问预测第一次运行的熵与第二次运行的最终 $\beta$ 相对 :numref:`subsec_sac-entropy` 的运行如何变化，再进行检验。:citet:`Haarnoja.Zhou.Abbeel.ea.2018` 在其图 3(b) 中展示了固定温度的 SAC 对奖励尺度的敏感性。
   :exlabel:`ex_sac-quadratic-critic`

1. [code] **挤压策略的熵。** 设 $u \sim \mathcal{N}(\mu, \sigma^2)$ 且 $a = c \tanh u$，$c = 2$，如 `SquashedGaussianPolicy` 中那样。
    1. 用 :eqref:`eq_tanh_logdet` 证明

       $$H(\pi) = \tfrac{1}{2} \log(2 \pi e \sigma^2) + \mathbb{E}_u\big[\log(1 - \tanh^2 u)\big] + \log c.$$

       在 $\mu = 0$ 时，哪一项随 $\sigma$ 增长，哪一项收缩？
    1. 把 $H$ 作为对 $u$ 的期望，在 $\mu = 0$ 处对 $\sigma \in \{0.1, 0.3, 1, 3\}$ 求值：用 `log_prob_u` 做蒙特卡罗，或对 $u$ 做数值积分。$H$ 在哪个 $\sigma$ 附近达到峰值？把峰值与 $\log 2c$ 比较，后者是 $[-c, c]$ 上均匀分布的熵，该区间上没有任何密度能超过它。
    1. 为 Pendulum 构造一个新初始化的 `SquashedGaussianPolicy`。用 `sample` 做蒙特卡罗估计其熵，在均匀随机力矩下访问的 $1{,}000$ 个状态上取平均，如同 `train_sac` 的预热。估计值与 b 问在 $\mu = 0$、$\sigma = 1$ 处的值有多接近？新网络在这些状态上的哪些输出能解释任何差异？若演员损失只保留其 $\beta \log \pi_\theta$ 项，:numref:`subsec_sac-entropy` 的熵轨迹会趋近哪个值？

    *改编自 Berkeley CS 285,
    [Assignment 3](https://rail.eecs.berkeley.edu/deeprlcourse/static/homeworks/hw3.pdf),
    第 3.3 节。*
   :exlabel:`ex_sac-squashed-entropy`

1. **没有比率的离策略。** `train_sac` 的缓冲保存一次运行的全部转移，包括 $1{,}000$ 个均匀随机的预热动作，而 :eqref:`eq_sac_target` 与 :eqref:`eq_sac_actor` 都从当前策略抽取新鲜动作。
    1. `sac_step` 的一个变体把 $\tilde{a}'$ 换成收集策略在 $s'$ 处实际采取的下一个动作。评价函数此时估计的是哪个策略的价值？项 $-\beta \log \pi_\theta(a' \mid s')$在这样的动作上度量什么？哪个比率能修正目标，又为什么无法从这个缓冲中计算它？
    1. 两个损失都在来自缓冲而非来自当前策略的状态上取平均。:numref:`subsec_sac-soft-improvement` 的命题在每个状态上改进策略。为什么状态的加权对逐状态的精确最大化无关紧要，而对容量有限的演员网络却很重要？
   :exlabel:`ex_sac-off-policy-without-ratios`

1. [code] **雅可比的恢复力。** ● 在演员损失 :eqref:`eq_sac_actor` 中，项 $\beta \log \pi_\theta$ 对每个动作坐标含有 $-\beta \log(1 - \tanh^2 u)$，其中 $u = \mu_\theta(s) + \sigma_\theta(s) z$。
    1. 用 :eqref:`eq_tanh_logdet_stable` 证明这一项对损失的梯度贡献 $2 \beta \tanh(u)\, \partial u / \partial \theta$。它把 $u$ 朝哪个方向移动，这个推力最多能有多强？
    1. 在 float32 下用自动微分，求稳定形式与防护表达式 `log(1 - tanh(u)**2 + 1e-6)` 关于 $u$ 的导数在 $u \in \{3, 5, 7, 10, 20\}$ 处的取值，并把二者与 $-2 \tanh u$ 比较。从哪个 $|u|$ 开始，用防护表达式训练的演员会失去 a 问的推力？
    1. 从 `log_prob_u` 中删去 `logdet`。证明剩下的熵项以每单位 $\sigma$ 变化 $-\beta/\sigma$ 的速率改变损失，且不依赖于 $\mu$。为什么一旦 $u$ 饱和，损失中的评价函数项就无法阻止 $\sigma$ 增大？若 $\sigma$ 达到夹取限 $e^2$，轨迹报告的是哪个熵？该值与问题 :exref:`ex_sac-squashed-entropy`b 的界相比如何？
    1. 删去该项后重新训练一个种子。记录回报曲线、熵轨迹，以及对修改后的密度施加 `squashed_logp` 的数值积分检验。三处读数中哪些暴露了这个错误？
   :exlabel:`ex_sac-jacobian-force`

1. [code] **更新比。** :numref:`subsec_sac-sample-efficiency` 的运行取了每环境步一次与十次更新。
    1. 用 `utd=20` 训练三个种子，各 3,000 个环境步，分别用双评价函数和单评价函数。越过阈值是否比每步十次更新更早？用 `warmup=200` 重复一遍。
    1. 用 `calibration` 测量 a 问的智能体。单评价函数的差距是否从每步十次更新到二十次更新而增大？双最小值是否保持在实现回报之下或相等？
    1. 数一数每次运行在越过 $-200$ 之前走的梯度步数，分别按每步一、十、二十次更新。更高的比率用什么交换环境步？又是什么限制了这种交换能走多远？
   :exlabel:`ex_sac-update-ratio`

1. [extended] **离散软演员-评论家。** ● 在有限动作集上，策略网络通过 softmax 输出概率 $\pi_\theta(\cdot \mid s)$，每个评价函数像 :numref:`sec_dqn` 的 Q 网络那样为每个动作输出一个值 :cite:`Christodoulou.2019`。
    1. 写出评价函数目标与演员损失，把对 $\tilde{a}'$ 与 $\tilde{a}$ 的期望改为对动作求和的精确计算。`SquashedGaussianPolicy` 的哪些部分不再需要？为什么演员梯度不再要求评价函数对动作可微？
    1. 为什么 :numref:`subsec_sac-temperature` 中自动温度的目标 $\bar{H} = -\dim \mathcal{A}$ 对离散策略没有意义？对 $|\mathcal{A}|$ 个动作，目标必须落在哪个区间内？
    1. 在 CartPole 上用双评价函数与 Polyak 目标实现该方法，并在相同预算与种子下，将其回报随环境步的变化与 :numref:`sec_dqn` 的 `train_dqn` 比较。
   :exlabel:`ex_sac-discrete`

[Discussions](https://d2l.discourse.group/t/36805)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §15.5]{.kicker}

连续控制：DDPG、TD3 与 Soft Actor–Critic<br>**最大熵 RL · 路径梯度 · 挤压高斯雅可比 · 双评价函数 · 自动温度 · 更新-数据比**
:::
:::

::: {.slide title="为什么连续控制需要回放与路径斜率"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **为什么 DQN 不能直接套用：** 对连续力矩 $u \in [-2, 2]$，在每个 Bellman 目标内求 $\max_{u'} Q_w(s', u')$ 意味着每一步都要解一个内层优化问题。
- **路径演员 + 回放：** 我们保留 DQN 的经验回放缓冲与目标网络，并训练演员 $\tilde{a}_\theta(s, z)$ 直接沿 $\partial Q_w(s, a)/\partial a$ 攀升——把 Pendulum 的样本代价从 $\sim 300{,}000$ 步降到 $\sim 3{,}000$ 步。
:::

::: {.col .fig .big}
@fig:ch15-drl-dqn-vs-sac-actor
:::
:::
:::

::: {.slide title="从 DDPG 与 TD3 到 Soft Actor–Critic（SAC）"}
[算法演进]{.kicker}

::: {.cols .vc}
::: {.col}
- **DDPG（2016）：** 确定性演员 $\mu_\theta(s)$ + 单一评价函数 $Q_{w^-}$；脆弱，因为演员会钻评价函数误差的狭窄尖峰。
- **TD3（2018）：** 加入**双评价函数** $\min_{j=1,2} Q_{w_j^-}(s', \tilde{a}')$ 以消除向上的最大化偏差，但仍依赖临时的探索噪声。
- **SAC（2018）：** 将双评价函数与**随机的挤压高斯演员**及最大熵奖励 $-\beta \log \pi_\theta$ 相结合。
:::

::: {.col .fig .big}
@fig:ch15-drl-ddpg-td3-sac
:::
:::
:::

::: {.slide title="最大熵强化学习目标"}
[最大熵 RL]{.kicker}

::: {.cols .vc}
::: {.col}
$$J(\pi) = \mathbb{E}_{\pi}\Big[\sum_{t \ge 0} \gamma^t \big(r_t + \beta\, H(\pi(\cdot \mid s_t))\big)\Big]$$

- **温度 $\beta > 0$：** 以每 nat 微分熵 $H(\pi) = -\mathbb{E}[\log \pi(a \mid s)]$ 的奖励为单位设定兑换率。
- **未来熵的信用：** 在评价函数目标内支付 $\beta H(\pi(\cdot \mid s'))$，奖励那些通向高熵、多选择的未来状态的动作。
:::

::: {.col .fig}
@fig:ch15-drl-maxent-objective
:::
:::
:::

::: {.slide title="手算两个动作：精确的单样本软价值"}
[具体直觉]{.kicker}

考虑一个状态、两个动作、价值 $Q = (1, 0)$、温度 $\beta = 0.5$。由 §{sec_regularized}，倾斜最优解为 $\pi^\star \propto e^{Q/\beta} = (e^2, 1)/(e^2 + 1) = (0.88, 0.12)$，软价值 $\beta \log(e^2 + 1) = 1.063$：:

@!sac-soft-evaluation-one-new-term-in-the-target

::: {.d2l-note .rule}
**$\pi^\star$ 处的零方差性质：** 在倾斜最优解 $\pi^\star(a) = e^{Q(a)/\beta}/Z$ 处，软括号 $Q(a) - \beta \log \pi^\star(a) = \beta \log Z = 1.063$ 对**每个动作 $a$ 取完全相同的值**。
:::
:::

::: {.slide title="软策略评估：目标中的一个新鲜动作"}
[软策略评估]{.kicker}

::: {.cols .vc}
::: {.col}
$$y = r + \gamma\,(1 - \textrm{term})\Big(Q_{w^-}(s', \tilde{a}') - \beta \log \pi_\theta(\tilde{a}' \mid s')\Big)$$

- **无需重要性比率：** 转移 $(s, a, r, s')$ 来自回放，而延续动作 $\tilde{a}' \sim \pi_\theta(\cdot \mid s')$ 由在线策略*新鲜*采样。
- **压缩保证：** 对有界的奖励与熵，精确的软策略评估是一个 $\gamma$-压缩。
:::

::: {.col .fig}
@fig:ch15-drl-soft-target-sampling
:::
:::
:::

::: {.slide title="经反向 KL 投影的软策略改进"}
[软策略改进]{.kicker}

在每个状态 $s$ 上，最大化 $\mathbb{E}_{a \sim \pi}[Q_w(s, a)] + \beta H(\pi(\cdot \mid s))$ 等价于最小化到 Boltzmann 分布 $e^{Q_w(s, \cdot)/\beta} / Z(s)$ 的**反向 KL 散度**：

$$L_\pi(\theta) = \mathbb{E}_{s \sim \mathcal{D},\, z \sim \mathcal{N}(0, I)}\Big[\beta \log \pi_\theta\big(\tilde{a}_\theta(s, z) \mid s\big) - Q_w\big(s, \tilde{a}_\theta(s, z)\big)\Big]$$

- **寻峰行为：** 当 $Q_w(s, \cdot)$ 有两个分离的峰时，最小化反向 KL $D_{\textrm{KL}}(\pi_\theta \Vert e^{Q/\beta}/Z)$ 会惩罚把概率质量放在两峰之间的谷里，因此单峰策略会干脆锁定在其中一个峰上。
- **重参数化（路径梯度）：** 写成 $\tilde{a}_\theta(s, z) = c \tanh\big(\mu_\theta(s) + \sigma_\theta(s) z\big)$ 使 $\nabla_\theta L_\pi(\theta)$ 能经链式法则直接流过 $\partial Q_w(s, a) / \partial a$。
- **软策略改进定理：** 若每个状态上的反向 KL 投影都优于 $\pi_{\textrm{old}}$，则 $V^{\pi_{\textrm{new}}}(s) \ge V^{\pi_{\textrm{old}}}(s)$ 在所有状态 $s$ 上成立。
:::

::: {.slide title="为什么硬裁剪会破坏路径梯度"}
[有界连续动作]{.kicker}

::: {.cols .vc}
::: {.col}
- **硬裁剪为何失效：** 对 $|u| > c$，$\frac{d}{du}\textrm{clip}(u, -c, c) = 0$ 杀死了路径演员梯度；而堆积在 $\pm c$ 处的尾部质量使连续密度 $\log \pi(a \mid s)$ 无定义。
- **光滑的挤压高斯：** 抽取 $u \sim \mathcal{N}(\mu_\theta(s), \sigma_\theta(s)^2)$ 并取 $a = c\tanh(u) \in (-c, c)$，则 $da/du = c(1 - \tanh^2 u) > 0$ 处处成立。
:::

::: {.col .fig .big}
@fig:ch15-drl-clip-vs-tanh
:::
:::
:::

::: {.slide title="tanh 变量替换的雅可比"}
[密度推导]{.kicker}

::: {.cols .vc}
::: {.col}
- 由于 $a_i = c \tanh(u_i)$ 按雅可比因子 $da_i / du_i = c(1 - \tanh^2 u_i)$ 压缩边界 $\pm c$ 附近的区间，概率守恒 $\pi(a)\,da = \mathcal{N}(u; \mu, \sigma)\,du$ 给出：
  $$\log \pi(a \mid s) = \sum_{i=1}^d \Big[\log \mathcal{N}(u_i; \mu_i, \sigma_i) - \log(1 - \tanh^2 u_i) - \log c\Big]$$
- 在 $a = \pm 2$ 附近，压缩 $u$ 的上尾产生边界密度尖峰；漏掉雅可比就漏掉这种堆积，积分结果为 $1.13 \neq 1$。
:::

::: {.col .fig}
![](../img/mdl-rl-squashed-density.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="实现挤压高斯策略"}
[策略实现]{.kicker}

`SquashedGaussianPolicy` 包装一个 2 层 ReLU 主干以及依赖状态的均值与对数标准差头（`state_std=True`），直接从挤压前的抽取 $u$ 计算 $\log \pi(a \mid s)$，从不调用 `arctanh`：

@-sac-the-change-of-variables[1-12]
:::

::: {.slide title="实现挤压高斯策略（续）"}
[策略实现]{.kicker}

变量替换：`log_prob_u` 给挤压前的抽取 $u$ 打分，`sample` 抽取一个重参数化的动作及其对数概率：

@-sac-the-change-of-variables[14-25]
:::

::: {.slide title="实现挤压高斯策略（行动）"}
[策略实现]{.kicker}

在环境中行动接收 numpy 状态：`_draw` 用 `rng` 的噪声从头部采样 $u$，`act` 将其挤压：

@-sac-the-change-of-variables[27-37]
:::

::: {.slide title="实现挤压高斯策略（行动，续）"}
[策略实现]{.kicker}

`act_logp` 还返回 $\log \pi(a \mid s)$，`act_greedy` 挤压均值用于评估：

@sac-the-change-of-variables[38-]
:::

::: {.slide title="数值稳定的对数行列式与求积检验"}
[数值精度]{.kicker}

在 `float32` 中，$\tanh(u)$ 在 $|u| \ge 10$ 时舍入为 $1.000000$，使 $\log(1 - \tanh^2 u) = -\infty$（而朴素的 $+10^{-6}$ 防护冻结在 $-13.82$，并杀死 $-2\tanh u$ 的恢复梯度）。代数改写消除了灾难性抵消：

$$\log\big(1 - \tanh^2 u\big) = \log \frac{4 e^{-2u}}{(1 + e^{-2u})^2} = 2\big(\log 2 - u - \operatorname{softplus}(-2u)\big)$$

@!sac-the-stable-form-and-what-the-epsilon-hides-1

@!sac-the-stable-form-and-what-the-epsilon-hides-2
:::

::: {.slide title="双评价函数与 Polyak 平均的目标网络"}
[评价函数结构]{.kicker}

::: {.cols .vc}
::: {.col}
- **裁剪双 Q（双评价函数）：** 由于沿 $\nabla_a Q_w(s, a)$ 攀升的演员会系统性地找出被高估的动作，SAC 训练两个独立评价函数 $Q_{w_1}, Q_{w_2}$，并在目标与演员损失中都取其**逐点最小值**：
  $$y = r + \gamma(1 - \textrm{term})\Big(\min_{j=1,2} Q_{w_j^-}(s', \tilde{a}') - \beta \log \pi_\theta(\tilde{a}' \mid s')\Big)$$
- **Polyak 平均（$\nu = 0.005$）：** 不再每 $250$ 步硬跳一次，目标权重在每次更新后漂移：$w_j^- \leftarrow \nu w_j + (1 - \nu) w_j^-$（半衰期 $\ln 2 / \nu \approx 139$ 次更新）。
:::

::: {.col .fig}
![](../img/mdl-rl-sac-update.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="经对偶梯度下降的自动温度调节"}
[熵约束]{.kicker}

::: {.cols .vc}
::: {.col}
$$J(\beta) = -\log \beta\, \mathbb{E}_{s \sim \mathcal{D},\, a \sim \pi_\theta}\big[\log \pi_\theta(a \mid s) + \bar{H}\big]$$

- **目标熵 $\bar{H} = -\dim(\mathcal{A})$：** 在 Pendulum 上强制 $-1.0\text{ nat}$，且与奖励缩放无关。
- **自动反馈回路：** 由 $\partial J / \partial \log\beta = \hat{H}_{\textrm{batch}} - \bar{H}$，多余的随机性（$\hat{H} > \bar{H}$）降低 $\log\beta$，而过窄的熵（$\hat{H} < \bar{H}$）抬高 $\log\beta$。
:::

::: {.col .fig}
@fig:ch15-drl-dual-temperature
:::
:::
:::

::: {.slide title="SoftActorCritic 容器与损失函数"}
[模块化组件]{.kicker}

`SoftActorCritic` 打包挤压高斯演员、双动作价值评价函数 $Q_{w_1}, Q_{w_2}$（接收拼接的 $[s, a] \in \mathbb{R}^4$）、它们的 Polyak 目标副本以及 $\log \beta$：

@sac-the-update-step-and-the-loop-2
:::

::: {.slide title="执行一次完整的 SAC 更新步" layout="tight" only="pytorch"}
[更新步]{.kicker}

每次调用 `sac_step` 都把两个评价函数回归到共享的双最小值软目标 $y$ 上，经 $\beta \log \pi_\theta - \min_j Q_{w_j}$ 的路径梯度更新演员，更新 $\log \beta$ 使策略熵跟踪 $\bar{H} = -1$，并以 $\nu = 0.005$ 混合目标网络：

@-sac-one-update-1[1-16]
:::

::: {.slide title="执行一次完整的 SAC 更新步（续）" layout="tight" only="pytorch"}
[更新步]{.kicker}

温度步调整 $\log \beta$，把策略熵推向其目标；Polyak 平均则使目标评价函数漂移：

@sac-one-update-1[17-]
:::

::: {.slide title="执行一次完整的 SAC 更新步" layout="tight" only="jax"}
[更新步]{.kicker}

每次调用 `sac_step` 都把两个评价函数回归到共享的双最小值软目标 $y$ 上，经 $\beta \log \pi_\theta - \min_j Q_{w_j}$ 的路径梯度更新演员，更新 $\log \beta$ 使策略熵跟踪 $\bar{H} = -1$，并以 $\nu = 0.005$ 混合目标网络：

@-sac-one-update-1[1-13]
:::

::: {.slide title="执行一次完整的 SAC 更新步（续）" layout="tight" only="jax"}
[更新步]{.kicker}

温度步调整 $\log \beta$，把策略熵推向其目标；Polyak 平均则使目标评价函数漂移：

@sac-one-update-1[14-]
:::

::: {.slide title="离策略的连续控制训练循环"}
[训练循环]{.kicker}

在 `warmup = 1000` 个均匀随机步之后，`train_sac` 每个环境步执行 `utd`（**更新-数据比**）次梯度步——让我们用计算换取真实世界的交互：

@-sac-the-update-step-and-the-loop-3[1-11]
:::

::: {.slide title="离策略的连续控制训练循环（续）"}
[训练循环]{.kicker}

每个环境步都行动（预热期间均匀随机）、存储转移并运行 `utd` 次更新；回合结束时报出回报、熵与 $\beta$：

@sac-the-update-step-and-the-loop-3[12-]
:::

::: {.slide title="Pendulum 上的样本效率：UTD 1 与 UTD 10"}
[样本效率]{.kicker}

::: {.cols .vc}
::: {.col}
- **每步 1 次更新（`UTD 1`）：** 20 个种子中在 **$5{,}400$ 到 $11{,}200$ 步**间越过 $-200$（图中三条为 $5{,}400$–$6{,}600$）——步数几乎比 REINFORCE 少 $50\times$。
- **每步 10 次更新（`UTD 10`）：** 20 个种子中在 **$2{,}400$ 到 $4{,}000$ 步**间越过 $-200$（图中三条为 $2{,}400$–$2{,}600$，接近 $2{,}000$ 步预热 + 窗口的下限），直到越过阈值要多付约 $3\times$ 的梯度步。
:::

::: {.col .fig}
@!sac-sample-efficiency-on-the-axis-that-bills
:::
:::
:::

::: {.slide title="诊断早期回报下凹：先阻尼后泵能"}
[行为分析]{.kicker}

为什么回报先从随机策略的 $-1{,}200$ 跌到第 $2{,}000$ 步附近的 $-1{,}700$，然后才升到 $-170$？把 $2{,}000$ 步的演员与三个解析控制器对比，可以解释这次下凹：

@!sac-return-against-environment-steps-2

::: {.d2l-note}
**短视的阻尼阶段：** 在 $2{,}000$ 步时，年轻的评价函数只把奖励向前传播了几步，而在这几步里，降低角速度代价 $0.1\dot\vartheta^2$ 占主导。因此演员**阻尼运动**（$|\dot\vartheta| < 1\text{ rad/s}$），让单摆静止垂在底部（$\cos\vartheta \approx -0.93$，每步代价 $\pi^2 \approx 9.9$），直到多步甩起价值传播过来。
:::
:::

::: {.slide title="策略熵轨迹：学习温度 vs 固定温度"}
[熵轨迹]{.kicker}

::: {.cols .vc}
::: {.col}
- **学习到的 $\beta$（蓝）：** 平滑地把策略熵从约 $+1.3\text{ nats}$ 降到目标 $\bar{H} = -1.0\text{ nat}$ 上，并从 $15{,}000$ 步起保持平坦。
- **固定 $\beta = 0.2$（橙）：** 熵在学习甩起期间下凹到零以下几个十分之一 nat，一旦掌握平衡便**向上反弹**——因为平衡时评价函数的曲率 $h$ 平坦，而二次评价函数的最优高斯方差按 $\sigma^2 = \beta / h$ 缩放。
:::

::: {.col .fig}
@!sac-the-entropy-the-policy-keeps-1
:::
:::
:::

::: {.slide title="对偶温度轨迹与采样代价" layout="tight"}
[温度与评估]{.kicker}

::: {.cols .vc}
::: {.col}
- **对数线性衰减：** 当 $\hat{H} > -1$ 时，Adam 每次更新把 $\log \beta$ 向下推约其学习率 $\approx 3 \times 10^{-4}$，在 $6{,}000$ 次更新（$7\text{k}$ 环境步）处与预测的 $e^{-1.8} \approx 0.17$ 吻合，随后稳定在 $0.03$ 附近。
:::

::: {.col}
@!sac-entropy-and-temperature-2
:::
:::
:::

::: {.slide title="对偶温度轨迹与采样代价（续）" layout="tight"}
[温度与评估]{.kicker}

::: {.cols .vc}
::: {.col}
- **收敛时的零代价探索：** 对确定性平均动作 $c\tanh\mu_\theta(s)$ 与随机采样的评估表明，依赖状态的幅度至多损失约 $10$ 点回报。
:::

::: {.col}
@!sac-the-entropy-the-policy-keeps-2
:::
:::
:::

::: {.slide title="评价函数校准：双最小值 vs 单评价函数"}
[价值校准]{.kicker}

把起始状态的预测 $\min_j Q_{w_j}(s_0, a_0)$ 与实际实现的 200 步折扣软回报 $\sum_{t=0}^{199} \gamma^t (r_t - \beta \log \pi_\theta(a_t \mid s_t))$ 相比较，揭示了双评价函数最小值防止了什么：

@!sac-honest-promises-predicted-against-delivered

::: {.d2l-note}
虽然二者在 Pendulum 上都达到 $-200$，但**单评价函数在几乎每个种子上都系统性地高估**真实软回报，而**双最小值**在几乎每次运行中都低于实现回报（至多高出几个点）。
:::
:::

::: {.slide title="概念检查：极限、曲率与雅可比力"}
[检验你的理解]{.kicker}

检验你对 SAC 数学机制的理解：

1. **确定性极限：** 若在 SAC 的演员损失与双评价函数目标中同时令温度 $\beta = 0$、策略标准差 $\sigma_\theta = 0$，你恢复出哪个算法？它必须如何探索？
2. **奖励重缩放：** 若把所有 Pendulum 奖励乘以 $10$，$\beta$ 必须如何变化才能保持精确最优策略 $\pi^\star$ 不变？自动温度调节又会如何响应？
3. **雅可比恢复力：** 用 $\log(1 - \tanh^2 u) = 2(\log 2 - u - \operatorname{softplus}(-2u))$，演员损失中的 $\frac{\partial}{\partial u}\big[-\beta \log(1 - \tanh^2 u)\big]$ 是多少？在 `float32` 下 $u = 12$ 处使用防护公式 $\log(1 - \tanh^2 u + 10^{-6})$ 会发生什么？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 演员损失变为 $-\min_{j=1,2} Q_{w_j}(s, c\tanh\mu_\theta(s))$：**带 TD3 双评价函数的 DDPG**。由于策略是确定性的，收集数据时必须给动作外加噪声。
2. 缩放 $r \to 10r$ 要求 **$\beta \to 10\beta$** 以保持 $r/\beta$ 不变；自动温度调节会自动稳定在 $10\times$ 更大的 $\beta$，因为 $\partial J(\beta)/\partial \log\beta = \hat{H} - \bar{H}$ 只依赖于熵。
3. 精确的导数是 **$+2\beta \tanh(u)$**，它把饱和的挤压前激活值 $u$ 拉回 $0$；在 `float32` 下 $u = 12$ 处，$1 - \tanh^2(12)$ 下溢为 $0$，因此防护公式的导数退化为 **$0$**。
:::
:::

::: {.slide title="小结：Soft Actor–Critic 的组件与作用"}
[要点回顾]{.kicker}

| SAC 组件 | 数学表达 | 解决的问题 | 在 Pendulum 上的实测效果 |
| :--- | :--- | :--- | :--- |
| **软评价函数目标** | $r + \gamma(1-\textrm{term})\big(\min_j Q_{w_j^-}(s', \tilde{a}') - \beta \log \pi_\theta(\tilde{a}' \mid s')\big)$ | 无需重要性比率的离策略价值估计 | 从 1 个新鲜抽取 $\tilde{a}'$ 评估奖励 + 未来熵 |
| **路径演员损失** | $\mathbb{E}_{s, z}\big[\beta \log \pi_\theta(\tilde{a}_\theta \mid s) - \min_j Q_{w_j}(s, \tilde{a}_\theta)\big]$ | 得分函数梯度的高方差 | 直接的 $\partial Q / \partial a$ 斜率；步数比 REINFORCE 少约 $50\times$ |
| **tanh 对数行列式雅可比** | $-2\big(\log 2 - u - \operatorname{softplus}(-2u)\big) - \log c$ | 硬裁剪的无定义密度与死梯度 | 密度积分为 $1.000000$，无 `float32` 下溢 |
| **双评价函数 + Polyak** | $\min(Q_{w_1^-}, Q_{w_2^-})$，$w_j^- \leftarrow 0.005 w_j + 0.995 w_j^-$ | 演员沿 $Q$ 攀升时的持续最大化偏差 | 几乎每次运行中预测的软价值都保持在实现回报之下或相等 |
| **对偶温度（$\beta$）** | $\min_{\log\beta} -\log\beta\, \mathbb{E}[\log \pi_\theta(a \mid s) + \bar{H}]$ | 固定 $\beta$ 对奖励尺度与评价函数曲率的敏感性 | 评价函数变平时把策略熵锁定在 $\bar{H} = -1\text{ nat}$ |
:::
