# 信任区域与近端策略优化
:label:`sec_ppo`

:numref:`sec_deeprl` 和 :numref:`sec_actorcritic` 中的智能体采集八个回合，做一次梯度更新，然后把这批数据丢弃。一旦智能体已经能很好地平衡杆，这八个回合就是四千步的经验，而它们全部只用于一次更新。这一步还是毫无防护的：没有任何机制阻止一次大的更新把策略推得很远，而下一批数据又恰好由更新后得到的那 个策略来采集。我们能否在同一批数据上走多步？又能走多远？

答案始于关于参数的一个事实。同样的参数变化可能让策略的行为几乎不变，也可能让它完全改变，取决于变化的起点，因此参数空间中的步长并不能控制真正要紧的量——行为的变化。2015 年，John Schulman 及其同事把这种变化本身变成了受控的对象。信任区域策略优化（TRPO）在其访问过的状态上约束新旧动作分布之间的散度，其依据是关于这样一步能保证多大改进的一个定理 :cite:`Schulman.Levine.Abbeel.ea.2015`。两年后，近端策略优化（PPO）用任何一个梯度优化器都能运行的裁剪目标取代了这一约束 :cite:`Schulman.Wolski.Dhariwal.ea.2017`。PPO 成为了默认的策略梯度方法，从仿真机器人到基于人类反馈的语言模型微调皆然 :cite:`ouyang2022training`。

本节将亲手构建这两者。一个双动作策略展示了为什么参数距离不是合适的量。随后的一次测度变换让旧策略采集的批能够精确地评估新策略，但其方差随回合长度增长；每步只保留一个比值使这种复用变得可行。一条简短的引理说明了这一近似丢掉了什么；TRPO 对误差加以约束，PPO 则对它进行裁剪。在 CartPole 上，我们随后测量复用能节省多少环境步数、没有裁剪会出什么问题，以及在策略训练时应当盯住哪些数字。

```{.python .input #ppo-setup}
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

```{.python .input #ppo-trust-regions-and-proximal-policy-optimization-1}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #ppo-trust-regions-and-proximal-policy-optimization-1}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #ppo-trust-regions-and-proximal-policy-optimization-2}
%%tab pytorch, jax
import gymnasium as gym
```

```{.python .input #ppo-trust-regions-and-proximal-policy-optimization-3}
%%tab pytorch
torch.set_num_threads(1)
```

:begin_tab:`pytorch`
`torch.set_num_threads(1)` 防止 PyTorch 把这些网络的小矩阵乘积分散到多个核上，那样只会更慢。
:end_tab:

## 参数空间与策略空间

既然我们更新的是策略的参数，就该问一问参数更新对策略本身做了什么。一个只有单个参数 $\theta$、两个动作的策略族可以回答这个问题；这个例子出自 Joshua Achiam 关于策略优化的讲义 :cite:`Achiam.2017`。设

$$\pi_\theta(a) = \begin{cases} \sigma(\theta) & a = 1 \\ 1 - \sigma(\theta) & a = 2, \end{cases} \qquad \textrm{where } \sigma(\theta) = \frac{1}{1 + e^{-\theta}}.$$

从两个不同起点出发，做两次同样大小的参数更新，$\Delta\theta = 2$：

$$
\begin{aligned}
\pi_{\theta=0}(a{=}1) &= \sigma(0) = 0.50 \ \xrightarrow{\ \Delta\theta = 2\ }\ \sigma(2) = 0.88, \\
\pi_{\theta=6}(a{=}1) &= \sigma(6) = 0.9975 \ \xrightarrow{\ \Delta\theta = 2\ }\ \sigma(8) = 0.9997.
\end{aligned}
$$

第一次更新让智能体从对两个动作的无偏好变成强烈偏好其中一个。第二次更新则没有产生旁观者能察觉到的任何变化。从参数到策略的映射的斜率说明了原因：$\sigma'(\theta)=\sigma(\theta)(1-\sigma(\theta))$ 在 $\theta=0$ 处为 $0.25$，在 $\theta=6$ 处约为 $0.0025$。:numref:`fig_rl-policy-vs-parameter` 画出了这两次更新。

![两次同样大小的参数更新，$\Delta\theta = 2$。左：映射 $\pi_\theta(a{=}1) = \sigma(\theta)$，标出了两次更新及其起点处的斜率。右：每次更新前后的两个动作分布。](../img/mdl-rl-policy-vs-parameter.svg)
:label:`fig_rl-policy-vs-parameter`

这一差异使同策略（on-policy）训练变得脆弱。$\theta=0$ 附近一次大的带噪声更新可能把策略推入饱和区。在那里，常被选中的动作的分数几乎为零，在 $\theta = 6$ 处 $\nabla_\theta \log \pi_\theta(a{=}1) = 1 - \sigma(\theta) \approx 0.0025$，而另一个动作的分数接近 $-1$，却每四百步才被采样一次。此后的同策略批次于是携带的证据太少，不足以逆转这次更新。对参数步的欧氏长度设限并不能防止这一点，因为同样的长度在 $\theta = 6$ 处无害，在 $\theta = 0$ 处却后果严重。

因此，更新应当限制的是策略之间的距离，而不是参数之间的距离。在这样的限制内，优化器可以在策略变化很小的地方走很长的参数步；而且正如我们将看到的，它可以在同一批数据上走多步。

## 重要性采样

### 测度变换

自 :numref:`sec_policygradient` 以来的每个估计器都使用从当前策略采样的轨迹，因此一批数据在做完一次梯度更新后就没用了。不妨换个角度想：假设这批数据是由更早的一个策略 $\pi_{\theta_{\textrm{old}}}$ 采集的，它还能告诉我们更新后的策略 $\pi_\theta$ 表现如何吗？

重要性采样给出了精确的答案。对轨迹的任意函数 $f$，

$$
\begin{aligned}
\mathbb{E}_{\tau \sim P(\cdot;\, \theta)} \big[ f(\tau) \big] &= \sum_\tau P(\tau; \theta)\, f(\tau) = \sum_\tau P(\tau; \theta_{\textrm{old}})\ \frac{P(\tau; \theta)}{P(\tau; \theta_{\textrm{old}})}\, f(\tau) \\
&= \mathbb{E}_{\tau \sim P(\cdot;\, \theta_{\textrm{old}})} \Big[ \frac{P(\tau; \theta)}{P(\tau; \theta_{\textrm{old}})}\, f(\tau) \Big],
\end{aligned}
$$
:eqlabel:`eq_change_of_measure`

只要新策略能产生的每条轨迹在旧策略下都有正概率，该式就成立。softmax 策略满足这一条件，因为它从不给任何动作分配零概率。取 $f = R$（回报），这个恒等式就把目标函数改写成了在*旧*策略下的期望：

$$J(\theta) = \mathbb{E}_{\tau \sim P(\cdot;\, \theta)} \big[ R(\tau) \big] = \mathbb{E}_{\tau \sim P(\cdot;\, \theta_{\textrm{old}})} \Big[ \frac{P(\tau; \theta)}{P(\tau; \theta_{\textrm{old}})}\, R(\tau) \Big].$$
:eqlabel:`eq_offpolicy_objective`

于是，旧策略的数据在每条轨迹按其似然比加权后，可以无偏地估计新策略的回报。轨迹的概率是初始状态概率、策略的动作概率与环境转移概率的乘积，如 :numref:`sec_policygradient` 所述。在这个比值里，除策略以外的一切都消去了，因此这个权重不需要环境模型：

$$\frac{P(\tau; \theta)}{P(\tau; \theta_{\textrm{old}})} = \prod_{t=0}^{T-1} \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\textrm{old}}}(a_t \mid s_t)}.$$
:eqlabel:`eq_traj_ratio`

### 爆炸的连乘积

这个估计器是无偏的，但它的方差随回合长度增长。考虑一个忽略状态的策略，用 $\pi_{\theta_{\textrm{old}}} = (0.5, 0.5)$ 采集数据，并在 $\pi_\theta = (0.6, 0.4)$ 处评估。:eqref:`eq_traj_ratio` 的每个因子以相等概率取 $1.2$ 或 $0.8$，因此其均值为 $1$，均方为 $(1.44 + 0.64)/2 = 1.04$。不同时间步的因子相互独立，所以 $T$ 步回合的轨迹权重 $W_T$ 均值为 $1$，方差为

$$\textrm{Var}[W_T] = 1.04^T - 1,$$

在 $T = 10$ 时它约为 $0.5$，$T = 100$ 时约为 $50$，而在 CartPole 的 $500$ 步下约为 $3 \times 10^8$。因此，一个每个决策都与数据策略相差十个百分点的策略，无法用完整的 CartPole 回合来评估：少数几条权重大的轨迹就决定了估计结果。

### 逐步代理目标

第 $t$ 步的奖励只取决于截至第 $t$ 步所采取的动作，因此精确的修正对这一奖励只需要比值 $\rho_0 \cdots \rho_t$，其中

$$\rho_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\textrm{old}}}(a_t \mid s_t)}.$$

早先比值的乘积 $\rho_0 \cdots \rho_{t-1}$ 修正的是状态：它把旧策略下 $s_t$ 的分布变成新策略下的分布。把它丢弃，只为 $s_t$ 处的动作保留 $\rho_t$，得到的权重方差就不再随 $t$ 增长。正是这一近似让新策略的动作在旧策略的状态上被评估。记轨迹 $i$ 第 $t$ 步的优势估计为 $\hat{A}_t^i$，所得的*代理目标*（surrogate objective）在 $n$ 条轨迹组成的批的全部 $N = \sum_i T_i$ 步上取平均：

$$\hat{L}(\theta) = \frac{1}{N} \sum_{i=1}^n \sum_{t=0}^{T_i-1} \rho_t^i(\theta)\ \hat{A}_t^i.$$
:eqlabel:`eq_surrogate`

代码计算的是对步骤而非对轨迹的平均，这也让下面的散度约束成为状态上的均值。在 $\theta = \theta_{\textrm{old}}$ 处每个比值都等于一，且 $\nabla_\theta \rho_t = \nabla_\theta \log \pi_\theta(a_t \mid s_t)$，因此 $\hat{L}$ 在该处的梯度与 :numref:`sec_baselines` 的估计器指向同一方向：每个分数按其优势加权，并像此后的所有实现一样丢弃因子 $\gamma^t$。当优势被标准化为零均值后，恰好有 $\hat{L}(\theta_{\textrm{old}}) = 0$。离开 $\theta_{\textrm{old}}$ 后，代理目标变得不那么准确，下一个问题是它能被信任到多远。

## 信任区域

### 性能差分引理

代理目标把新策略的动作放在旧策略的状态上评估。要看清这一替换改变了什么，我们精确地比较两个回报。记 $A^{\textrm{old}}(s,a)=Q^{\pi_{\theta_{\textrm{old}}}}(s,a)-V^{\pi_{\theta_{\textrm{old}}}}(s)$ 为旧策略的优势：当此后由旧策略行动时，动作 $a$ 在 $s$ 处比旧策略的平均好多少。下面的引理对在终止状态结束的回合成立，也对 $\gamma < 1$ 的持续型任务成立。我们的 CartPole 运行像 :numref:`sec_deeprl` 中一样在 500 步时限处自举，因此它们优化的目标是持续型的。

**命题**（性能差分引理，:citet:`Kakade.Langford.2002`）。

$$
J(\theta) - J(\theta_{\textrm{old}}) = \mathbb{E}_{\tau \sim P(\cdot;\, \theta)} \Big[ \sum_{t \geq 0} \gamma^t\, A^{\textrm{old}}(s_t, a_t) \Big].
$$
:eqlabel:`eq_perf_diff`

**证明。** 记 $V$ 为 $V^{\pi_{\theta_{\textrm{old}}}}$。沿任意轨迹，和式 $\sum_t \gamma^t \big( r_t + \gamma V(s_{t+1}) - V(s_t) \big)$ 逐项相消：内部的 $V$ 项成对抵消，最后一项在终止状态处为零，或在 $\gamma < 1$ 时当 $t \to \infty$ 趋于零。剩下的是 $R(\tau) - V(s_0)$。现在在 $\tau \sim P(\cdot;\, \theta)$ 下取期望。给定 $(s_t, a_t)$，$r_t + \gamma V(s_{t+1})$ 在下一状态上的期望是 $Q^{\pi_{\theta_{\textrm{old}}}}(s_t, a_t)$，这由旧策略的贝尔曼方程给出，于是第 $t$ 步的项变为 $\gamma^t\, \mathbb{E}\big[ A^{\textrm{old}}(s_t, a_t) \big]$。另一方面，$\mathbb{E}[R(\tau)] = J(\theta)$，而 $\mathbb{E}[V(s_0)] = J(\theta_{\textrm{old}})$，因为两个策略从同一初始分布抽取 $s_0$。$\blacksquare$

这条引理说，新策略的改进量等于旧策略的优势沿着新策略自身轨迹的累加。把这些项按状态分组后，与代理目标的比较就变得精确。令 $d^{\pi}_\gamma(s) = (1 - \gamma) \sum_{t \geq 0} \gamma^t \Pr(s_t = s)$ 为 :numref:`sec_policygradient` 的折扣状态占据分布，即策略在步 $t$ 访问的状态的分布并按 $\gamma^t$ 加权。那么

$$J(\theta) - J(\theta_{\textrm{old}}) = \frac{1}{1-\gamma} \sum_s d^{\pi_\theta}_\gamma(s) \sum_a \pi_\theta(a \mid s)\, A^{\textrm{old}}(s, a).$$

代理目标计算这个和时，用旧策略的占据分布 $d^{\pi_{\theta_{\textrm{old}}}}_\gamma$ 代替了新策略的；这一替换是它唯一的误差。误差取决于状态分布移动了多少，而这取决于策略变化了多少，与参数移动了多远无关。

### 单调改进界

把上一条公式中的占据分布替换掉，就得到代理目标的总体（population）版本，

$$\bar{L}(\theta) = \frac{1}{1-\gamma} \sum_s d^{\pi_{\theta_{\textrm{old}}}}_\gamma(s) \sum_a \pi_\theta(a \mid s)\, A^{\textrm{old}}(s, a),$$
:eqlabel:`eq_pop_surrogate`

$\hat{L}$ 就是它的采样估计（不带因子 $\gamma^t$）。由于旧策略的优势在每个状态处平均为零，$\bar{L}(\theta_{\textrm{old}}) = 0$。$\theta$ 可以移动多远而 $\bar{L}$ 不再能预测改进？答案是一个用任意状态处动作分布的最大变化表示的界。

**命题**（:citet:`Kakade.Langford.2002,Schulman.Levine.Abbeel.ea.2015`）。*对 $\gamma < 1$ 与 $A_{\max} = \max_{s, a} \lvert A^{\textrm{old}}(s, a) \rvert$，*

$$
\begin{aligned}
J(\theta)\ &\geq\ J(\theta_{\textrm{old}}) + \bar{L}(\theta) \\
&\quad -\ \frac{4 \gamma A_{\max}}{(1-\gamma)^2}\ \max_s\, D_{\textrm{KL}}\big( \pi_{\theta_{\textrm{old}}}(\cdot \mid s)\ \Vert\ \pi_\theta(\cdot \mid s) \big).
\end{aligned}
$$
:eqlabel:`eq_trpo_bound`

代理目标的偏差与任意状态处新旧动作分布之间最大的 Kullback--Leibler 散度成正比。练习 :exref:`ex_ppo-monotonic-bound` 通过让两个策略携带耦合动作并排运行来推导它。在 $\theta = \theta_{\textrm{old}}$ 处，界的两边都等于 $J(\theta_{\textrm{old}})$，因此任何提高右边的步骤都提高真实回报：最大化这个界就得到单调改进。但这个常数太大，无法按原样使用。在 $\gamma = 0.99$ 时它是 $4 \cdot 0.99 / 0.01^2 \approx 40{,}000$ 倍 $A_{\max}$，因此它所保证的步骤微乎其微。

TRPO 保留这个界的形状，把其中的各部分换成一批数据能够估计的量。它在预算 $\Delta_{\textrm{KL}}$ 约束批状态上平均散度的条件下最大化采样代理目标，

$$
\begin{aligned}
\max_\theta\ &\hat{L}(\theta) \\
\textrm{subject to}\ &\frac{1}{N}\sum_{i,t} D_{\textrm{KL}}\big( \pi_{\theta_{\textrm{old}}}(\cdot \mid s_t^i)\ \Vert\ \pi_\theta(\cdot \mid s_t^i) \big) \leq \Delta_{\textrm{KL}},
\end{aligned}
$$
:eqlabel:`eq_trpo_constraint`

用均值代替对所有状态的最大值，用选定的预算（通常 $\Delta_{\textrm{KL}} = 0.01$）代替保守的系数。它用一种二阶方法求解这个问题，练习 :exref:`ex_ppo-trpo` 将用本节的零件把它搭出来。:numref:`fig_rl_trust_region` 展示了这个约束为何住在策略空间里。

![对策略更新加界。左：代理目标 $L$ 在 $\theta_{\textrm{old}}$ 处与真实目标 $J$ 相切，但在一次大的策略变化后变得不准确。$L$ 的无约束最大值点把 $J$ 从 $0.82$ 降到 $-0.38$，而阴影信任区域内（$D_{\textrm{KL}} \leq \Delta_{\textrm{KL}}$，对单个参数即区间 $\theta_{\textrm{old}} \pm \delta$）最好的点把 $J$ 提升到 $1.52$。右：对一个三动作 softmax 策略，散度约束的二阶近似 $\frac{1}{2}\Delta\theta^\top F \Delta\theta \leq 0.02$（$F$ 为散度在 $\theta_{\textrm{old}}$ 处的 Hessian）在参数空间中是一个椭圆。两次欧氏长度相同的参数步造成的策略散度变化分别为 $0.009$ 与 $0.062$：同样的参数距离在一个方向上把策略移动的距离约为另一方向的七倍。](../img/mdl-rl-trust-region.svg)
:label:`fig_rl_trust_region`

### 裁剪后的目标函数

PPO 用一个内置限制的一阶目标函数取代了带约束的二阶问题。它并不裁剪比值本身；一旦某个样本的比值移出了以一为中心、半宽为 $\epsilon_{\textrm{clip}}$ 的区间，它就不再奖励这个样本：

$$
\begin{aligned}
L^{\textrm{CLIP}}(\theta) &= \frac{1}{N} \sum_{i,t} \min\Big( \rho_t^i(\theta)\, \hat{A}_t^i, \\
&\qquad\qquad \textrm{clip}\big(\rho_t^i(\theta),\ 1-\epsilon_{\textrm{clip}},\ 1+\epsilon_{\textrm{clip}}\big)\, \hat{A}_t^i \Big).
\end{aligned}
$$
:eqlabel:`eq_ppo_clip`

考虑单个样本。若 $\hat{A}_t > 0$，它的贡献随 $\rho_t$ 增长，直到 $\rho_t = 1+\epsilon_{\textrm{clip}}$；超过这一点，被裁剪的项成为较小的那项，梯度为零。若 $\hat{A}_t < 0$，阈值是 $1-\epsilon_{\textrm{clip}}$。取常见的 $\epsilon_{\textrm{clip}} = 0.2$，并设旧策略以概率 $0.5$ 选中某动作，则优势为正的样本一旦使新策略给该动作的概率达到 $0.6$，就不再奖励更新；优势为负时，则是概率降到 $0.4$ 之时。取最小值使这一限制是单侧的：降低目标的改动总会被计入，而沿有利方向的进一步移动不再有任何增益。:numref:`fig_rl_ppo_clip` 画出了单个样本在两种优势符号下的贡献。

![单个样本对裁剪目标 :eqref:`eq_ppo_clip` 的贡献随比值 $\rho_t$ 的变化。优势为正时，它在 $1+\epsilon_{\textrm{clip}}$ 之上停止增长；优势为负时，在 $1-\epsilon_{\textrm{clip}}$ 之下停止增长。在一的另一侧，最小值保留未裁剪的项，因此降低目标的改动永远不会被掩盖。](../img/mdl-rl-ppo-clip.svg)
:label:`fig_rl_ppo_clip`

由于比值本身并未被裁剪，它仍可能离开这个区间，原因有二：所有样本共享网络的参数，为一个样本走出的一步也会移动其他样本的比值；而且 Adam 的动量会在某个样本的梯度变为零之后继续推动参数几步。:citet:`Engstrom.Ilyas.Santurkar.ea.2020` 测量发现，PPO 的比值确实会离开区间，且其每次更新的散度并不被保持在任何固定预算之下。因此，裁剪是一种激励而不是约束，与 :eqref:`eq_trpo_bound` 不同，它不保证任何改进。它所允许的是对同一批数据做几轮优化，而不奖励单个动作概率越来越大的变化。

### 熵奖励

实现中常常加上一个小的*熵奖励*（entropy bonus），即权重 `entropy_coef` 乘以批状态处动作分布的平均熵。这个奖励把概率推离 $0$ 和 $1$——正如双动作例子中那样，在那里常被选中的动作分数很小，恢复起来很慢。$K$ 个动作上分布的熵是 $\log K$ 减去它与均匀分布的散度，因此这个奖励是对偏离均匀策略的距离的一种惩罚。

## PPO 实战

### 优势估计

:eqref:`eq_ppo_clip` 中 $\hat{A}$ 的位置可以填入任何优势估计。我们使用 :numref:`sec_actorcritic` 的广义优势估计（GAE）：`Batch.gae` 沿每个回合从后向前对评论家的 TD 误差 $\delta_t = r_t + \gamma \hat{V}(s_{t+1}) - \hat{V}(s_t)$ 以权重 $(\gamma\lambda)^k$ 求和，$\lambda$ 决定每个优势向前看多远。那一节发现这个估计的误差在 $\lambda = 0.9$ 到 $0.95$ 附近最小；$0.95$ 也是 PPO 论文的设置。优势是在评论家被拟合到这批数据之前、按其当时的状态计算的，这是 GAE 论文的顺序 :cite:`Schulman.Moritz.Levine.ea.2016`。:numref:`sec_actorcritic` 的 `td_weight` 用的是相反的顺序，因为它的演员权重是单步 TD 误差，完全依赖于评论家。在 $\lambda = 0.95$ 下，优势主要来自批自身采到的奖励，很少依赖评论家，因此顺序不改变本节的任何结果，我们遵循论文。

### 实现

我们沿用 :numref:`sec_actorcritic` 的 CartPole 设置。智能体是 :numref:`sec_deeprl` 的 `ActorCritic.mlp(4, 2)`：一个策略网络和一个价值网络，各有一个 64 个 tanh 单元的隐藏层和各自学习率为 $10^{-2}$ 的 Adam 优化器。每次更新采集八个回合组成的批，评论家在其上做 `critic_steps = 20` 轮回归。三个超参数是新的：演员对每批数据过 `num_epochs = 20` 遍、区间的半宽 `epsilon_clip = 0.2`，以及熵权重 `entropy_coef = 0.01`。二十遍也是 RL Baselines3 Zoo 中 CartPole 的设置 :cite:`Raffin.Hill.Gleave.ea.2021`，不过该库的学习率是 $10^{-3}$，比我们的小十倍。在我们的学习率下，每一遍都会把策略移动很远，这让训练很快，也正是裁剪起作用的设置；下面的消融实验展示了没有它会怎样。

```{.python .input #ppo-the-implementation-1}
%%tab pytorch, jax
gamma, lam, num_updates, batch_episodes = 0.99, 0.95, 60, 8
num_seeds, num_epochs, critic_steps = 8, 20, 20
epsilon_clip, entropy_coef = 0.2, 0.01
def cartpole_agent(seed):
    return d2l.ActorCritic.mlp(4, 2, seed=seed)
```

逐样本目标以函数的形式传入更新。`clipped_surrogate` 就是 :eqref:`eq_ppo_clip`，而 `plain_surrogate`——单独的项 $\rho_t \hat{A}_t$——服务于下面的消融实验；二者都接受区间的半宽 $\epsilon_{\textrm{clip}}$，但只有前者使用它。

```{.python .input #ppo-the-implementation-3}
%%tab pytorch
def clipped_surrogate(rho, adv, epsilon):  #@save
    """PPO's per-sample objective eq_ppo_clip: min(rho A, clip(rho) A)."""
    return torch.minimum(rho * adv,
                         rho.clamp(1 - epsilon, 1 + epsilon) * adv)

def plain_surrogate(rho, adv, epsilon):  #@save
    """The unclipped per-sample objective rho A."""
    return rho * adv
```

```{.python .input #ppo-the-implementation-3}
%%tab jax
def clipped_surrogate(rho, adv, epsilon):  #@save
    """PPO's per-sample objective eq_ppo_clip: min(rho A, clip(rho) A)."""
    return jnp.minimum(rho * adv,
                       jnp.clip(rho, 1 - epsilon, 1 + epsilon) * adv)

def plain_surrogate(rho, adv, epsilon):  #@save
    """The unclipped per-sample objective rho A."""
    return rho * adv
```

`ppo_epochs` 接收一批状态和动作，以及复用前被冻结的两个量：优势和采集策略的对数概率 `logp_old`。它在取负后的平均代理目标减去熵奖励上，用演员的优化器 `opt_pi` 走 `num_epochs` 步。熵需要每个状态处的整个分布，因此更新对全部动作计算一次 log-softmax，并从中读出 $\log\pi_\theta(a_t \mid s_t)$。每遍之前它记录一行诊断信息：区间外的比值所占比例、$\log\pi_{\theta_{\textrm{old}}}-\log\pi_\theta$ 的样本均值，以及平均熵。第二个数被称为*近似 KL*：它在旧策略下的期望是访问状态处的散度 $D_{\textrm{KL}}(\pi_{\theta_{\textrm{old}}} \Vert \pi_\theta)$，尽管在有限的批上它可能算出负值。由于这一行是在遍之前记录的，第一行总是零、零和旧策略的熵。

```{.python .input #ppo-the-implementation-4}
%%tab pytorch
def ppo_epochs(ac, obs, act, adv, logp_old, epsilon, num_epochs,  #@save
               entropy_coef=0.01, surrogate=clipped_surrogate):
    """num_epochs passes on the mean surrogate plus an entropy bonus, on one
    frozen batch of states and actions; returns [num_epochs, 3] numpy
    diagnostics, recorded before each pass: fraction of ratios outside the
    band, approximate KL, mean policy entropy."""
    obs, act, adv, logp_old = (torch.as_tensor(x)
                               for x in (obs, act, adv, logp_old))
    diag = []
    for _ in range(num_epochs):
        logp_all = torch.log_softmax(ac.policy(obs), dim=-1)
        logp = logp_all.gather(-1, act[:, None]).squeeze(-1)
        rho = torch.exp(logp - logp_old)
        entropy = -(logp_all.exp() * logp_all).sum(-1).mean()
        loss = -surrogate(rho, adv, epsilon).mean() - entropy_coef * entropy
        ac.opt_pi.zero_grad()
        loss.backward()
        ac.opt_pi.step()
        diag.append(torch.stack([((rho - 1).abs() > epsilon).float().mean(),
                                 (logp_old - logp).mean(), entropy]).detach())
    return torch.stack(diag).numpy()
```

```{.python .input #ppo-the-implementation-4}
%%tab jax
@nnx.jit(static_argnames='surrogate')  #@save
def _ppo_step(policy, opt, obs, act, adv, logp_old, mask, epsilon,
              entropy_coef, surrogate):
    """One step on the mean surrogate plus an entropy bonus over the real
    rows of a padded batch; returns, measured before the step, the fraction
    of ratios outside the band, the approximate KL and the mean entropy."""
    mean = lambda x: (mask * x).sum() / mask.sum()
    def loss_fn(policy):
        logp_all = jax.nn.log_softmax(policy(obs), axis=-1)
        logp = jnp.take_along_axis(logp_all, act[:, None], -1).squeeze(-1)
        rho = jnp.exp(logp - logp_old)
        entropy = -(jnp.exp(logp_all) * logp_all).sum(-1)
        loss = -mean(surrogate(rho, adv, epsilon) + entropy_coef * entropy)
        return loss, (rho, logp, entropy)
    (_, (rho, logp, entropy)), grads = nnx.value_and_grad(
        loss_fn, has_aux=True)(policy)
    opt.update(policy, grads)
    return jnp.stack([mean(jnp.abs(rho - 1) > epsilon),
                      mean(logp_old - logp), mean(entropy)])

def ppo_epochs(ac, obs, act, adv, logp_old, epsilon, num_epochs,  #@save
               entropy_coef=0.01, surrogate=clipped_surrogate):
    """num_epochs passes on the mean surrogate plus an entropy bonus, on one
    frozen batch of states and actions; returns [num_epochs, 3] numpy
    diagnostics, recorded before each pass: fraction of ratios outside the
    band, approximate KL, mean policy entropy."""
    batch = d2l.padded(obs, act, adv, logp_old)
    step = nnx.cached_partial(_ppo_step, ac.policy, ac.opt_pi)
    return np.asarray(jnp.stack([
        step(*batch, epsilon, entropy_coef, surrogate=surrogate)
        for _ in range(num_epochs)]))
```

:begin_tab:`jax`
`ppo_epochs` 用 `d2l.padded`（:numref:`sec_utils`）把批填充到桶长度，它还返回真实行的掩码；`_ppo_step` 把填充行排除在所有均值之外，因此编译后的步骤可跨不同长度的批复用。代理目标是编译后步骤的静态参数，因此两个代理目标各编译一次。诊断信息在所有遍完成之前都留在设备上。
:end_tab:

训练循环就是 :numref:`sec_actorcritic` 的演员-评论家循环，只是把单步演员更新换成了 `ppo_epochs`，并把优势的计算放在评论家的各遍之前。`rollout` 把八个回合播放进一个 `Batch`。循环随后用 `Batch.gae` 和当前评论家计算优势，并用 `standardize` 在批上标准化。它还用 `log_prob_np` 读出 `logp_old`，该函数以 NumPy 数组返回给定状态和动作的 $\log \pi(a \mid s)$。接着，评论家朝 $\lambda$-回报目标做回归，用 :numref:`sec_actorcritic` 的 `Batch.lambda_return` 和 :numref:`sec_deeprl` 的 `fit_value`；最后演员做它的那几遍。每次更新产出迄今花费的环境步数和批的平均回报。每批的诊断信息进入调用者传入的列表 `diag`；`CLIPPED`、`KL` 和 `ENTROPY` 是其三列的名字。

```{.python .input #ppo-the-implementation-5}
%%tab pytorch, jax
CLIPPED, KL, ENTROPY = 0, 1, 2   # the columns of ppo_epochs' diagnostics

def train_ppo(seed, ac, diag, surrogate=clipped_surrogate,
              num_epochs=num_epochs):
    """PPO on CartPole: freeze the advantages and the collecting policy's
    log-probs, then take num_epochs surrogate passes on each batch. Appends
    each batch's diagnostics to diag; yields (env steps, mean return)."""
    rng, env = np.random.default_rng(seed), gym.make('CartPole-v1')
    env.reset(seed=seed)
    steps = 0
    for _ in range(num_updates):
        b = d2l.rollout(env, ac.act, batch_episodes, rng)
        adv = d2l.standardize(b.gae(ac.value_np, gamma, lam))  # pre-fit critic
        logp_old = ac.log_prob_np(b.obs, b.act)
        for _ in range(critic_steps):   # fresh lambda-return target, per pass
            d2l.fit_value(ac, b.obs, b.lambda_return(ac.value_np, gamma, lam))
        diag.append(ppo_epochs(ac, b.obs, b.act, adv, logp_old, epsilon_clip,
                               num_epochs, entropy_coef, surrogate))
        steps += len(b)
        yield steps, float(b.episode_returns().mean())
```

### 复用与环境步数
:label:`subsec_ppo_reuse`

复用能节省多少环境步数？我们用每批一、四、二十遍训练裁剪版 PPO，每个设置八个随机种子，每个运行在花完 50,000 环境步后停止，并把批的平均回报对迄今花费的步数作图。一遍时每个比值都是一，裁剪从不生效，因此该臂接近 :numref:`sec_actorcritic` 的 $\lambda$ 扫描，只是加了熵奖励、对梯度不设上限，并且优势在评论家各遍之前计算。与那里一样，`d2l.on_grid` 把每个运行放到公共的步数网格上。这些运行不需要诊断信息，所以各自拿到一个空列表。

```{.python .input #ppo-reuse-against-environment-steps-1}
%%tab pytorch, jax
budget = 50_000
grid = np.arange(0, budget + 1, 1000)
reuse = {}
for e in (1, 4, 20):
    runs_e = []
    for s in range(num_seeds):
        run = []
        for row in train_ppo(s, cartpole_agent(s), [], num_epochs=e):
            run.append(row)                   # (env steps, mean return)
            if row[0] >= budget:
                break
        runs_e.append(np.array(run))
    reuse[f'{e} epoch' + 's' * (e > 1)] = d2l.on_grid(runs_e, grid, 1)
```

把 `reuse` 中插值后的回报曲线对 `grid` 作图，可以看到
批复用如何用额外的梯度遍数换取更少的环境交互：

```{.python .input #ppo-reuse-against-environment-steps-2}
%%tab pytorch, jax
d2l.plot_curves(reuse, xlabel='environment steps',
                ylabel='mean return of the batch', x=grid, reference=500)
```

每批复用四个轮次（epoch），到达天花板所需的环境步数约为单个轮次的一半，约 25,000 对 50,000 或更多，更新次数也约为一半；在 50,000 步预算内，单轮次的中位数停留在略低于天花板处。继续加到二十个轮次相比之下变化不大，且没有任何裁剪运行崩溃。收益来自批本身：几千步的批所含的信息比一次梯度更新能提取的更多，而裁剪让优化器可以走多步而不把任何动作概率移动得太远。

### 裁剪消融实验
:label:`subsec_ppo_ablation`

四轮已足以收获大部分收益；在我们的学习率下，二十轮会在一批之内把策略移动很远。此时裁剪还重要吗？我们在同样的八个种子上训练二十轮的 PPO、开启裁剪，保留训练好的智能体供后面检查，并保留完整诊断信息给下一小节：

```{.python .input #ppo-the-ablation-1}
%%tab pytorch, jax
arms = {'clipped (PPO)': clipped_surrogate, 'no clip': plain_surrogate}
agents = {arm: [cartpole_agent(s) for s in range(num_seeds)] for arm in arms}
runs, diag = {}, {arm: [] for arm in arms}
runs['clipped (PPO)'] = np.array(
    [list(train_ppo(s, agents['clipped (PPO)'][s], diag['clipped (PPO)']))
     for s in range(num_seeds)])
```

然后是对照组，除代理目标未裁剪外每一行都相同。随后把每个臂的诊断信息重塑为 (seed, update, epoch, column)：

```{.python .input #ppo-the-ablation-2}
%%tab pytorch, jax
runs['no clip'] = np.array(
    [list(train_ppo(s, agents['no clip'][s], diag['no clip'],
                    surrogate=plain_surrogate))
     for s in range(num_seeds)])
diag = {arm: np.reshape(d, (num_seeds, num_updates, num_epochs, 3))
        for arm, d in diag.items()}
```

两个标准概括每个运行。如果一个运行的批回报一旦首次达到 475 就再也不降到 250（最大值的一半）以下，就称它*守住*（holds）了任务。如果一个运行最后十次更新的平均回报低于 100，就称它*死掉*（dead）而终止：

```{.python .input #ppo-the-ablation-3}
%%tab pytorch, jax
def holds(ret):   # reaches 475, then never falls below 250 again
    hit = np.flatnonzero(ret >= 475)
    return len(hit) > 0 and ret[hit[0]:].min() >= 250

for name, r in runs.items():
    held = sum(holds(ret) for ret in r[:, :, 1])
    dead = r[:, -10:, 1].mean(axis=1) < 100
    print(f'{name:>13}: {held} of {num_seeds} seeds hold the task, '
          f'{int(dead.sum())} end dead')
```

把所有更新上的批回报轨迹 `r[:, :, 1]` 作图，
对比 `'clipped (PPO)'` 的稳定平台与
`'no clip'` 的崩溃：

```{.python .input #ppo-the-ablation-4}
%%tab pytorch, jax
d2l.plot_curves({name: r[:, :, 1] for name, r in runs.items()},
                xlabel='update', ylabel='mean return of the batch',
                reference=500)
```

在二十轮和学习率 $10^{-2}$ 下，每个裁剪种子都到达天花板并守住。没有裁剪时，几乎没有种子守住，有些还死掉了。在笔记本之外的 64 个种子上，约二十分之一的运行守住任务，约一半死掉，其中大多停在约 9 的回报上，即小车每一步都被推向同一方向的回合长度。八个种子太少，无法可靠地展示这些比率，而且上面打印的死掉运行数可能远低于一半。反复的未裁剪轮次把策略推进饱和区——正如双动作例子中那样，被选中动作的对数概率的梯度很小；随后的批于是由饱和的策略采集，里面几乎不含能逆转它的动作。PPO 论文自己的消融也发现了同样的事：它那既无裁剪也无惩罚的变体是所有测试变体中最差的 :cite:`Schulman.Wolski.Dhariwal.ea.2017`。正是大的学习率使裁剪成为必要。把演员学习率缩小十倍到 $10^{-3}$ 后，未裁剪的 PPO 在十个种子上都不再崩溃，且与裁剪版一样快地到达天花板；在 $3 \times 10^{-4}$ 下裁剪几乎从不生效。不过这两个学习率都比我们的慢：它们分别需要约 35,000 到 40,000 步和约 85,000 到 90,000 步才能到达天花板，而这里约 24,000 步即可。大的学习率让训练快，而裁剪让大的学习率安全。

裁剪多久生效一次？每次更新对每个样本在每轮各检查一次，而第一轮开始时每个样本都有 $\rho_t=1$。我们报告所有逐轮检查中落在区间外的比例，以及每批最后一轮时的同一比例：

```{.python .input #ppo-the-ablation-5}
%%tab pytorch, jax
for name, d in diag.items():
    print(f'{name:>13}: ratio checks outside the band: '
          f'{d[..., CLIPPED].mean():.1%} across all epochs')
    print(f'{"":>13}  {d[:, :, -1, CLIPPED].mean():.1%} at the last epoch '
          f'of each batch')
```

对裁剪运行，两个计数都接近二十次检查中的一次。在未裁剪的对照组中，比值离开区间的频率是其数倍，且在每批最后一轮比平均更频繁，因为没有任何东西阻止它们在每一轮中进一步移动。

### 训练诊断
:label:`subsec_ppo_diagnostics`

:numref:`sec_deeprl` 曾表明，策略梯度损失的数值对进展毫无说明：当回报从 20 爬到 500 时它始终在零附近。值得监视的是对更新本身的度量，而 `diag` 已经为每个运行、种子、更新和轮保存了它们。我们先对更新取平均，看一批数据的二十轮：

```{.python .input #ppo-how-to-know-your-rl-is-broken-1}
%%tab pytorch, jax
clipped = diag['clipped (PPO)']
d2l.plot_curves({'ratio checks outside the band':
                 clipped[..., CLIPPED].mean(1)},
                xlabel='epoch within the batch', ylabel='fraction',
                x=np.arange(1, num_epochs + 1))
kl = np.median(clipped[..., KL].mean(1), axis=0)
print(f'approximate KL: peak {kl.max():.4f} at epoch {kl.argmax() + 1}, '
      f'{kl[-1]:.4f} at epoch {num_epochs}')
for name, d in diag.items():
    print(f'{name:>13}: approximate KL at the last epoch, median '
          f'{np.median(d[:, :, -1, KL]):.3f}')
```

在批内，区间外比例在第一轮恰好为零，因为每个比值都等于一。它在第五或第六轮附近升到一个峰值，到第二十轮时降到峰值的一半左右。下降来自单侧的最小值：比值在失利一侧离开区间的样本保留其未裁剪项的梯度，该梯度把比值拉回来；而比值在有利一侧越过区间的样本没有梯度，停在原地。近似 KL 形状相同，约小十倍；代码单元会打印它的峰值。没有裁剪时，散度在每一轮都持续增长，在每批最后一轮处通常是裁剪运行的几十倍。

跨更新来看，裁剪策略的熵说明它们变得多么果断：

```{.python .input #ppo-training-diagnostics-1}
%%tab pytorch, jax
d2l.plot_curves({name: d[..., ENTROPY].mean(-1) for name, d in diag.items()},
                xlabel='update', ylabel='policy entropy (nats)')
print(f'clipped: entropy {clipped[:, :5, :, ENTROPY].mean():.2f} over the '
      f'first five updates, {clipped[:, -5:, :, ENTROPY].mean():.2f} over the '
      f'last five')
```

裁剪运行的熵从约 $0.65$ nats 降到约 $0.25$：策略在学习过程中变得更果断，熵奖励减慢但没有阻止这一过程。未裁剪运行的熵损失得快得多，这正是让那些运行死掉的饱和。

汇总的比例掩盖了比值的分布。我们取两个完全相同的全新智能体（此时批内漂移最大），给两者同一批数据、同样的冻结优势和对数概率，一个开裁剪、一个关裁剪各做二十轮，并在每轮之后读取所有比值。第三个孪生体 `collector` 负责采集这批数据并保持原样，它是每个比值的旧策略：

```{.python .input #ppo-how-to-know-your-rl-is-broken-2}
%%tab pytorch, jax
probe = {arm: cartpole_agent(2) for arm in arms}   # twins
collector = cartpole_agent(2)                     # a third twin, kept fresh
env = gym.make('CartPole-v1')
env.reset(seed=2)
batch = d2l.rollout(env, collector.act, batch_episodes,
                    np.random.default_rng(2))
adv = d2l.standardize(batch.gae(collector.value_np, gamma, lam))
logp_old = collector.log_prob_np(batch.obs, batch.act)
rhos = {}
for arm, surrogate in arms.items():
    R = []
    for _ in range(num_epochs):   # one pass at a time, ratios read after
        ppo_epochs(probe[arm], batch.obs, batch.act, adv, logp_old,
                   epsilon_clip, 1, entropy_coef, surrogate)
        R.append(np.exp(probe[arm].log_prob_np(batch.obs, batch.act)
                        - logp_old))
    rhos[arm] = np.array(R)
```

`d2l.plot_hist`（:numref:`sec_utils`）把两组比值在最后一轮后的直方图叠加，并用虚线标出区间的边界：

```{.python .input #ppo-how-to-know-your-rl-is-broken-3}
%%tab pytorch, jax
d2l.plot_hist({arm: r[-1] for arm, r in rhos.items()},
              xlabel=rf'ratio $\rho_t(\theta)$ after {num_epochs} passes',
              ylabel='ratio checks',
              vlines=(1 - epsilon_clip, 1 + epsilon_clip))
```

二十轮之后，裁剪智能体的比值仍聚集在一附近，少数超出虚线的区间边界。未裁剪的比值堆积在零附近，其余大多数远在区间之上，达到大约二或三。二或三的比值是 $1/\pi_{\theta_{\textrm{old}}}(a)$，对应一个全新策略以二分之一或三分之一概率选中、而新策略几乎总是选择的动作；接近零的比值属于另一个动作。这样一个重新加权的批还值多少？$n$ 个重要性权重的*有效样本量*（effective sample size）回答了这个问题：$N_{\textrm{eff}} = 1 / \sum_j \bar{w}_j^2$，其中 $\bar{w}_j$ 是第 $j$ 步的比值除以批中所有比值之和。所有权重相等时它等于 $n$，单一权重占主导时等于一。

```{.python .input #ppo-how-to-know-your-rl-is-broken-4}
%%tab pytorch, jax
ess = {}
for arm, r in rhos.items():
    w = r / r.sum(axis=1, keepdims=True)   # normalized weights per epoch
    ess[arm] = 1 / (w ** 2).sum(axis=1) / r.shape[1]
d2l.plot_curves(ess, xlabel='epoch within the batch',
                ylabel='effective sample size / n',
                x=np.arange(1, num_epochs + 1))
print(f'after {num_epochs} epochs the batch is worth '
      + ' vs '.join(f'{v[-1]:.0%} ({k})' for k, v in ess.items())
      + f' of its {len(batch)} steps')
```

有裁剪时，权重直到第二十轮都几乎相等。没有裁剪时，有效样本量降到远低于裁剪臂的水平，约为批的一半。饱和解释了这个值。假设新策略以确定性选择某动作 $a^*(s)$。那么 $s$ 处的样本若其动作是 $a^*$（发生概率为 $\pi_{\theta_{\textrm{old}}}(a^* \mid s)$），权重就是 $1/\pi_{\theta_{\textrm{old}}}(a^* \mid s)$，否则权重为零。平均权重是一，均方权重是 $1/\pi_{\theta_{\textrm{old}}}(a^* \mid s)$，因此随着批增大，$N_{\textrm{eff}}/n$ 趋近于 $\pi_{\theta_{\textrm{old}}}(a^* \mid s)$ 在访问状态上的调和平均。对一个在两个动作上近乎均匀的全新策略，这约为二分之一。要验证这一点，我们需要所有动作的概率，而不只是被采样的那个；`action_probs` 以 NumPy 数组返回它们，而未训练的孪生体 `collector` 就是采集策略。

```{.python .input #ppo-the-implementation-2}
%%tab pytorch
def action_probs(ac, obs):
    """pi(.|s) for a numpy batch of states, as numpy."""
    with torch.inference_mode():
        return torch.softmax(ac.policy(torch.as_tensor(obs)), -1).numpy()
```

```{.python .input #ppo-the-implementation-2}
%%tab jax
def action_probs(ac, obs):
    """pi(.|s) for a numpy batch of states, as numpy."""
    return np.asarray(jax.nn.softmax(d2l.forward_np(ac.policy, obs), -1))
```

:begin_tab:`jax`
`action_probs` 通过 `d2l.forward_np`（:numref:`sec_utils`）运行策略，这是 `act` 所用的编译好的前向传播。
:end_tab:

```{.python .input #ppo-training-diagnostics-2}
%%tab pytorch, jax
p_old = action_probs(collector, batch.obs)     # the collecting policy
p_new = action_probs(probe['no clip'], batch.obs)
a_star = p_new.argmax(axis=1)                  # the unclipped choice
p_star = p_old[np.arange(len(batch)), a_star]
print(f'unclipped policy: median probability of its choice '
      f'{np.median(p_new.max(axis=1)):.3f}')
print(f'harmonic mean of the old probability of that choice: '
      f'{1 / (1 / p_star).mean():.2f}')
```

未裁剪的策略已接近确定性，而调和平均与未裁剪臂的有效样本量相差约十分之一以内，略低于后者，因为策略并非完全确定。有效样本量衡量权重分布的均匀程度；它忽略了优势和新策略将会访问的状态，因此它是对散度和裁剪比例的补充，而非替代。

最后，训练好的裁剪智能体若贪心地选最可能的动作以去除采样噪声，应当能把杆平衡到时限：

```{.python .input #ppo-how-to-know-your-rl-is-broken-5}
%%tab pytorch, jax
ac, env = agents['clipped (PPO)'][0], gym.make('CartPole-v1')
env.reset(seed=2)
score = d2l.evaluate(env, ac.act_greedy, num_episodes=100)
print(f'greedy mean return over 100 episodes: {score:.0f}')
```

### 向量化采集与小批量
:label:`subsec_ppo_vectorized`

我们的循环在单个环境中播放完整回合，并做全批的轮次。`cleanrl/ppo.py` :cite:`Huang.Dossa.Ye.ea.2022` 等生产级实现并行推进 $N$ 份环境副本固定 $T$ 步，得到一个 $N\times T$ 的转移矩形，并把仍在矩形边缘运行的每个回合切断。在切断处，评论家提供未记录未来的价值，与 :numref:`sec_deeprl` 在 CartPole 时限处使用的自举相同。我们用训练好的智能体采集一个这样的矩形：八个环境各 32 步：

```{.python .input #ppo-from-a-teaching-loop-to-a-real-one-1}
%%tab pytorch, jax
envs = gym.vector.SyncVectorEnv([lambda: gym.make('CartPole-v1')] * 8)
obs, _ = envs.reset(seed=0)
rng, steps = np.random.default_rng(3), []
for _ in range(32):                       # the fixed 32 x 8 rectangle
    u = rng.random((len(obs), 1))         # inverse-CDF sampling, per env
    act = (u > action_probs(ac, obs).cumsum(1)[:, :-1]).sum(1)
    obs, rew, term, trunc, _ = envs.step(act)
    steps.append((rew, term | trunc))
rew, done = map(np.array, zip(*steps))
print(f'a fixed {rew.shape} rectangle of steps, '
      f'{int(done.sum())} episode boundaries inside it')
print(f'V at the cut, the value of the unrecorded future: '
      f'{ac.value_np(obs).round(0)}')
```

训练好的智能体在 32 步内不会摔倒，因此全部八条轨迹都终止在切断处，它们的价值接近 $1/(1-\gamma)=100$，即永远保持平衡的折扣价值。没有自举的话，GAE 会把每次切断当作一次摔倒，给切断前最后几个动作很大的负优势。Gymnasium 的向量化环境还会自行重启已结束的回合：回合结束后的下一步返回新回合的第一个观测、奖励为零，并忽略动作，因此实现都把这一步从优势和损失中掩掉。最后，生产代码把矩形打乱成小批量，并在其上做几轮（通常四轮），因此每个比值被检查四次而不是二十次；更小的步只需更少内存，还带来梯度噪声。练习 :exref:`ex_ppo-standard-recipe` 构建这个循环。

向量化采集也改变了样本的代价。本章按环境步数计数，因为在机械臂上每一步都是真实的。运行在 GPU 上的物理模拟器可以同时推进数千个机器人副本 :cite:`Makoviychuk.Wawrzyniak.Guo.ea.2021`，因此数千个环境宽的矩形转瞬即至，要紧的代价变成了墙上时钟时间。PPO 适合这种情形，因为非常大的批让它的少数几次更新都很精确。再把模拟器的参数随机化，使策略能迁移到真实机器上——这种做法称为*域随机化*（domain randomization）:cite:`Tobin.Fong.Ray.ea.2017`——腿式机器人便能在几分钟的训练内学会走路 :cite:`Rudin.Hoeller.Reist.ea.2022`。这就是 PPO 在那里仍是默认方法的原因，尽管后面几节的方法需要的步数少得多。当每一步都是真实的时候，它们才占优。

PPO 让智能体在每批数据上走多步，在 CartPole 上四轮用单个轮次一半的环境步数到达天花板。它的裁剪限制了每一步移动动作概率的幅度，但它约束的是路径，不是终点。裁剪运行的熵仍从 $0.65$ 降到 $0.25$ nats，因为目标仍是带一点熵奖励的回报，其最优点近乎确定。:numref:`sec_regularized` 则改变目标函数本身：它让策略保持在一个固定参照附近，这移动的是最优点，而不只是路径。

## 小结

一条由数千个环境步组成的同策略批应当能支持不止一次梯度更新，但参数空间中相等的步长对策略的改变量可能大相径庭。重要性采样在旧数据上精确评估新策略，方差随回合长度指数增长；每步只保留一个比值消除了这种增长，改为在旧策略的状态上评估新策略的动作。性能差分引理表明这一替换是代理目标唯一的误差，TRPO 通过约束新旧动作分布的散度来限制它。PPO 则在每个样本的比值离开一附近的区间后裁剪它对目标的贡献，从而让少数几轮复用每批数据：在 CartPole 上四轮用约一半的环境步数到达天花板，而裁剪防止大的学习率使策略崩溃。裁剪比例、近似 KL、熵以及比值的有效样本量显示了每次更新把策略移动了多远。

## 练习题

1. **单个 logit 的步长限制。** ● 取双动作策略
   $\pi_\theta(a{=}1) = \sigma(\theta)$，它出自
   :numref:`fig_rl-policy-vs-parameter`，并取限制一次更新
   $\theta \to \theta + \Delta$ 的三种方式：散度上的信任区域、PPO 的裁剪，
   以及对 $|\Delta|$ 的上限。
    1. 把 $D_{\textrm{KL}}\big(\pi_\theta \Vert \pi_{\theta+\Delta}\big)$
       在 $\Delta$ 上展开到二阶，证明它等于
       $\frac{1}{2}\sigma'(\theta)\,\Delta^2$。计算图中画出的 $\Delta = 2$ 的
       两次更新（分别从 $\theta = 0$ 与
       $\theta = 6$ 出发）的精确散度。哪一个停留在
       $\Delta_{\textrm{KL}} = 0.02$ 的信任区域内？
    1. 用二阶形式求出该信任区域在 $\theta = 0$ 和
       $\theta = 6$ 处允许的最大 $|\Delta|$。在 $\theta = 6$ 处，
       计算两个该大小的步（各朝一个方向）的
       精确散度。为什么二阶形式在那里远不如在
       $\theta = 0$ 处准确？
    1. 现在让 :eqref:`eq_ppo_clip` 的裁剪（取
       $\epsilon_{\textrm{clip}} = 0.2$）来限制这个步，针对一个优势为正的
       样本。该更新提高被采样动作的概率，因此当样本是 $a = 1$ 时
       $\Delta > 0$，当它是 $a = 2$ 时 $\Delta < 0$。求出被裁剪目标
       仍然增大的最大 $|\Delta|$，分别在 $\theta = 0$ 和
       $\theta = 6$ 处
       对两个动作求解。
    1. 三种限制中，哪一种在策略对 $\theta$ 不敏感处允许大的参数步，
       而只在敏感处只允许小步？在 $\theta = 6$ 处，对哪个被采样的
       动作来说裁剪比信任区域更宽松，对哪个又更
       严格？
   :exlabel:`ex_ppo-step-limits`

1. **比值的爆炸连乘积。** 一个忽略状态的策略用
   $\pi_{\theta_{\textrm{old}}}$ 采集回合，数据被用来评估 $\pi_\theta$。
   记 $T$ 步回合的轨迹比值 :eqref:`eq_traj_ratio`
   为 $W_T$。
    1. 证明在旧策略下 $\mathbb{E}[W_T] = 1$ 且
       $\textrm{Var}[W_T] = (1 + \chi^2)^T - 1$，其中
       $\chi^2 = \sum_a \big(\pi_\theta(a) - \pi_{\theta_{\textrm{old}}}(a)\big)^2 / \pi_{\theta_{\textrm{old}}}(a)$。
       对 $\pi_{\theta_{\textrm{old}}} = (0.5, 0.5)$ 与 $\pi_\theta = (0.6, 0.4)$
       验证正文中的值 $1.04^T - 1$。
    1. 随着回合数 $n$ 增大，权重 $W_T$ 的有效样本量趋近于
       $n / \mathbb{E}[W_T^2]$。对 (a) 中的两个策略，
       在 $T = 200$ 时 $n$ 取多少会使该极限等于一？模拟一个具有该回合数的批
       （一个回合中 $a = 1$ 的步数服从二项分布），
       并计算它的有效样本量。为什么这个批报告出的
       有效样本量远大于该极限？
       二者中哪一个才描述了重要性加权估计的
       方差？
    1. 逐步代理目标 :eqref:`eq_surrogate` 用单个比值 $\rho_t$ 加权每一步。
       这里该权重的方差是多少，
       :eqref:`eq_surrogate` 中的哪个近似使它
       与 $T$ 无关？
   :exlabel:`ex_ppo-exploding-product`

1. **诊断量估计的是什么。** ● 固定一个状态 $s$，抽取
   $a \sim \pi_{\theta_{\textrm{old}}}(\cdot \mid s)$，并令
   $\rho = \pi_\theta(a \mid s) / \pi_{\theta_{\textrm{old}}}(a \mid s)$。
    1. `ppo_epochs` 的近似 KL 在批上平均 $k_1 = -\log \rho$。证明
       $\mathbb{E}[k_1] = D_{\textrm{KL}}\big(\pi_{\theta_{\textrm{old}}}(\cdot \mid s) \Vert \pi_\theta(\cdot \mid s)\big)$。
       再证明 $k_3 = (\rho - 1) - \log \rho$ 有相同的期望，
       且对每个样本都非负。把两个估计器都在
       $\rho - 1$ 上展开到二阶。当策略变化很小时，
       为什么 $k_3$ 的方差远小于
       $k_1$？`cleanrl/ppo.py` 同时记录这两个量。
    1. 练习 :exref:`ex_ppo-exploding-product`b 用了 $n$ 个独立的、
       $\mathbb{E}[w] = 1$ 的权重 $w$ 的有效样本量极限
       $n / \mathbb{E}[w^2]$。用大数定律推导这个极限。
       再证明 $\mathbb{E}[\rho^2] = 1 + \chi^2$，于是
       权重 $\rho$ 的有效样本量除以
       $n$ 趋近于 $1 / (1 + \chi^2)$，其中

       $$\chi^2 = \sum_a \frac{\big(\pi_\theta(a \mid s) - \pi_{\theta_{\textrm{old}}}(a \mid s)\big)^2}{\pi_{\theta_{\textrm{old}}}(a \mid s)}.$$

       证明在策略变化的二阶近似下
       $\chi^2 \approx 2 D_{\textrm{KL}}$。
    1. 当状态取自一个批时，$\chi^2$ 变成它在访问状态上的平均。
       :numref:`subsec_ppo_diagnostics` 的两个比例
       `ess[name][-1]` 蕴含哪些 $\chi^2$ 值？(b) 的二阶关系对每个
       比例预测出多大的近似 KL？把每个预测与同一批比值的
       $k_1$ 估计（对每个 `arm` 的
       `(-np.log(rhos[arm][-1])).mean()`）比较。对哪个智能体
       二阶关系会失效？除了策略变化的幅度，
       对于在策略刚训练过的那批数据上测得的比值，
       (b) 的哪个假设还被违反？

   *改编自 John Schulman 的
   [近似 KL 散度](http://joschu.net/blog/kl-approx.html)，
   估计器 $k_1$ 与 $k_3$。*
   :exlabel:`ex_ppo-diagnostics-estimate`

1. [code] **KL 早停。** ● 除裁剪外，实现还可以在策略移动得足够远之后
   停止复用一批数据。Spinning Up 的 PPO 在每一遍之前计算近似 KL，
   一旦它超过 `target_kl` 的 $1.5$ 倍（默认 $0.01$）就结束这批数据上的
   各遍。
    1. 把 `train_ppo` 中的 `ppo_epochs` 调用换成单遍循环
       `ppo_epochs(..., 1, ...)`，就像 :numref:`subsec_ppo_diagnostics` 中
       收集 `rhos` 的那个循环一样。在每一遍之前，用 `log_prob_np` 计算
       近似 KL 并应用停止规则。记录每批数据花费的
       遍数。
    1. 在消融实验的八个种子上运行带早停的未裁剪变体。单靠停止规则能否
       防止崩溃？每批的遍数在训练过程中如何
       变化？
    1. 同样地运行带早停的裁剪变体。在这个运行中，两种机制里是哪一个限制了
       一批数据的策略变化？这个答案对“把裁剪描述为信任区域”有什么
       看法？

   *改编自 Joshua Achiam 的
   [Deep RL 中的 Spinning Up](https://github.com/openai/spinningup/blob/master/spinup/algos/pytorch/ppo/ppo.py)
   PPO 实现，基于 `target_kl` 的早停。*

1. [code] **标准配方。** ●● 构建 :numref:`subsec_ppo_vectorized` 描述的循环：
   八个环境放进一个 `gym.vector.SyncVectorEnv`，每次更新推进 32 步，
   在 $32 \times 8$ 矩形上做 GAE，在每处切断取评论家的价值，并把
   自动重置的那一步掩掉；然后对矩形做四轮训练，用打乱过的、
   大小为 64 的小批量，每个小批量带各自标准化后的优势
   做一次 `ppo_epochs`，并朝 $\lambda$-回报目标做一步
   `fit_value`，该目标在轮次开始前计算。
   两个网络的学习率都用
   $10^{-3}$。
    1. 训练三个种子，记录直到最后八个已完成回合的平均值至少达到 475 所需的
       环境步数。一个正确的实现约需 45,000 步，在多数种子上介于 35,000 与
       55,000 之间：多于 :numref:`subsec_ppo_reuse` 中复用实验的四轮臂，
       后者约需
       25,000 步。
    1. 把评论家的学习率提高到 $10^{-2}$（我们循环的速率），演员的保持
       $10^{-3}$。正确的实现现在约 15,000 到 20,000 步就到达
       475，少于复用实验的任何一个臂。
       是哪个网络限制了 (a) 的运行？我们的循环在同样两个速率
       下、不用向量化或小批量时，约需 35,000 到 40,000 步。
       这些短的矩形
       对每个环境步的策略更新频率有什么
       改变？
    1. 去掉自动重置那一步上的掩码。运行还能学会吗？未加掩码的版本给
       评论家的目标额外加入了哪些转移，为什么 CartPole 几乎
       注意不到它们？
   :exlabel:`ex_ppo-standard-recipe`

1. **单调改进界。** ●● 本题用 :citet:`Schulman.Levine.Abbeel.ea.2015` 的耦合
   论证推导 :eqref:`eq_trpo_bound`。取 $\gamma < 1$ 的无限时域任务，记
   $\pi = \pi_{\theta_{\textrm{old}}}$、
   $\tilde{\pi} = \pi_\theta$、$A = A^{\textrm{old}}$，以及
   $\bar{A}(s) = \sum_a \tilde{\pi}(a \mid s)\, A(s, a)$。令
   $\Delta_{\textrm{TV}} = \max_s D_{\textrm{TV}}\big(\pi(\cdot \mid s), \tilde{\pi}(\cdot \mid s)\big)$，
   其中总变差距离为
   $D_{\textrm{TV}}(p, q) = \frac{1}{2} \sum_a |p(a) - q(a)|$。
    1. 由 :eqref:`eq_perf_diff` 证明
       $J(\theta) - J(\theta_{\textrm{old}}) = \sum_t \gamma^t \mathbb{E}_{s_t \sim \tilde{\pi}}\big[\bar{A}(s_t)\big]$，
       并证明总体代理目标 :eqref:`eq_pop_surrogate` 是
       $\bar{L}(\theta) = \sum_t \gamma^t \mathbb{E}_{s_t \sim \pi}\big[\bar{A}(s_t)\big]$，
       其中 $s_t \sim \pi$ 表示 $\pi$ 在时刻 $t$ 的状态
       分布。
    1. 总变差距离为 $\Delta_{\textrm{TV}}$ 的两个分布可以被耦合：存在
       $(a, \tilde{a})$ 的一个联合分布，其边缘分布为
       $\pi(\cdot \mid s)$ 与 $\tilde{\pi}(\cdot \mid s)$，且在每个状态处
       $P(a \neq \tilde{a}) \leq \Delta_{\textrm{TV}}$。用
       $\mathbb{E}_{a \sim \pi}[A(s, a)] = 0$ 证明
       $|\bar{A}(s)| \leq 2\Delta_{\textrm{TV}} A_{\max}$。
    1. 让两个策略从同一初始状态出发、每一步都带耦合动作地运行，
       并让 $m_t$ 计数 $t$ 之前两策略动作不同的步数。
       在事件 $m_t = 0$ 上，
       两条轨迹直到时刻 $t$ 都重合。证明

       $$\big|\mathbb{E}_{s_t \sim \tilde{\pi}}[\bar{A}(s_t)] - \mathbb{E}_{s_t \sim \pi}[\bar{A}(s_t)]\big| \leq 4\Delta_{\textrm{TV}} \big(1 - (1 - \Delta_{\textrm{TV}})^t\big) A_{\max}.$$
    1. 对 $t$ 求和，得到

       $$\big|J(\theta) - J(\theta_{\textrm{old}}) - \bar{L}(\theta)\big| \leq \frac{4 \Delta_{\textrm{TV}}^2 \gamma A_{\max}}{(1-\gamma)^2},$$

       并用 $D_{\textrm{TV}}^2 \leq D_{\textrm{KL}}$ 完成证明。
    1. 在 $\gamma = 0.99$ 处计算系数 $4\gamma / (1-\gamma)^2$。
       用 (b) 证明
       $\bar{L}(\theta) \leq 2\Delta_{\textrm{TV}} A_{\max} / (1-\gamma)$。
       再结合 Pinsker 不等式 $D_{\textrm{KL}} \geq 2 D_{\textrm{TV}}^2$，证明
       这个界只在 $\Delta_{\textrm{TV}} < (1-\gamma) / (4\gamma)$ 时才保证一次
       改进。此时被保证的步骤的
       $\bar{L}(\theta)$ 最大能到多少（以 $A_{\max}$ 为单位）？
       把这个对 $\Delta_{\textrm{TV}}$ 的限制，
       与 Pinsker 不等式在
       散度等于预算
       $\Delta_{\textrm{KL}} = 0.01$ 的状态处允许的总变差
       $\sqrt{\Delta_{\textrm{KL}} / 2}$ 比较——:citet:`Schulman.Levine.Abbeel.ea.2015` 在
       他们的全部实验中都用这个预算。
   :exlabel:`ex_ppo-monotonic-bound`

1. [extended] **用零件搭出 TRPO。** ●● 把 `train_ppo` 中的 `ppo_epochs` 调用
   换成对带约束问题 :eqref:`eq_trpo_constraint`（取 $\Delta_{\textrm{KL}} = 0.01$）的一次
   TRPO 更新 :cite:`Schulman.Levine.Abbeel.ea.2015`，评论家与优势保持
   不变。把 `ac.policy` 的参数当作一个扁平向量，
   并把采集策略的动作概率
   `action_probs(ac, b.obs)` 连同 `logp_old` 一起
   冻结。
    1. 计算代理目标 :eqref:`eq_surrogate` 在 $\theta_{\textrm{old}}$ 处的梯度
       $\mathbf{g}$。写一个返回 Fisher-向量积 $F\mathbf{v}$ 的函数——即批状态上
       平均散度在 $\theta_{\textrm{old}}$ 处的 Hessian
       作用于 $\mathbf{v}$——做法是对该散度的
       梯度再微分一次。
       用梯度的有限差分校验它。
    1. 用十次共轭梯度迭代近似求解 $F\mathbf{x} = \mathbf{g}$，并把步长缩放为
       $\xi\mathbf{x}$，其中
       $\xi = \sqrt{2\Delta_{\textrm{KL}} / \mathbf{x}^\top F \mathbf{x}}$。
       把 $\xi$ 减半，直到实测的平均散度不超过
       $\Delta_{\textrm{KL}}$ 且代理目标已经增大。
    1. 训练三个种子，并与 :numref:`subsec_ppo_ablation` 的裁剪运行比较：
       学习曲线、每次更新的实测散度，以及减半的次数。每种方法在每批
       数据上要花费多少次
       梯度计算和 Fisher-向量计算？
    1. :citet:`Engstrom.Ilyas.Santurkar.ea.2020` 发现，当代码级选择一致时，
       PPO 与 TRPO 的表现相近。这里两者共享除策略更新外的所有选择。
       你的比较
       是否同意这一结论？
   :exlabel:`ex_ppo-trpo`

[Discussions](https://d2l.discourse.group/t/36802)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §15.2]{.kicker}

Trust Regions and Proximal Policy Optimization<br>**参数距离 vs. 策略距离 · 重要性采样 · 性能差分引理 · TRPO · PPO 裁剪 · 批诊断**
:::
:::

::: {.slide title="为什么一次梯度更新浪费了 4000 步的批"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **未被榨取的信息：** 数千个转移所包含的信号远多于单个一阶步骤能吸收的量。
- **为什么朴素的多轮复用会失败：** 一旦 $\theta$ 哪怕只更新一次，批数据就来自更旧的策略 $\pi_{\theta_{\textrm{old}}}$，而反复的、毫无防护的轮次会把动作概率推向不可逆的崩溃。
:::

::: {.col .fig .big}
@fig:ch15-drl-single-vs-multi-epoch
:::
:::
:::

::: {.slide title="参数距离并不能控制策略距离"}
[策略空间的几何]{.kicker}

::: {.cols .vc}
::: {.col}
- 考虑单参数伯努利策略 $\pi_\theta(a{=}1) = \sigma(\theta) = (1 + e^{-\theta})^{-1}$ 在两次等大的参数步 $\Delta \theta = 2$ 下的表现（Achiam, 2017）：
  - 在 $\theta = 0$ 处（斜率 $\sigma'(0) = 0.25$）：$\pi(a{=}1)$ 从 **$0.50 \to 0.88$** 大幅跳变。
  - 在 $\theta = 6$ 处（斜率 $\sigma'(6) \approx 0.0025$）：$\pi(a{=}1)$ 从 **$0.9975 \to 0.9997$** 几乎不动。
- **饱和陷阱：** 在 $\theta = 6$ 处，分数 $\nabla_\theta \log \pi_\theta(a{=}1) = 1 - \sigma(6) \approx 0.0025$ 几乎为零，而 $a{=}2$ 每 $400$ 次才被采样一次，同策略学习器因此被困住。
:::

::: {.col .fig}
![](../img/mdl-rl-policy-vs-parameter.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="测度变换：在旧数据上评估新策略"}
[重要性采样]{.kicker}

::: {.cols .vc}
::: {.col}
$$J(\theta) = \mathbb{E}_{\tau \sim P(\cdot;\, \theta_{\textrm{old}})}\Big[\frac{P(\tau; \theta)}{P(\tau; \theta_{\textrm{old}})}\, R(\tau)\Big]$$

- **物理量相消：** 初始分布 $\mu_0(s_0)$ 与转移动力学 $P(s_{t+1} \mid s_t, a_t)$ 在 $P(\tau; \theta) / P(\tau; \theta_{\textrm{old}})$ 中完全相消，只留下 $\prod_{t=0}^{T-1} \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\textrm{old}}}(a_t \mid s_t)}$。
:::

::: {.col .fig}
@fig:ch15-drl-importance-cancellation
:::
:::
:::

::: {.slide title="为什么整条轨迹的重要性权重会爆炸"}
[时域的诅咒]{.kicker}

::: {.cols .vc}
::: {.col}
- **方差指数增长：** 即使每步比值 $\rho_t \in \{0.8, 1.2\}$ 只有 $0.04$ 的微小方差，乘积 $W_T = \prod_{t=0}^{T-1} \rho_t$ 的方差也有 $\textrm{Var}(W_T) = 1.04^T - 1$。
- **500 步 CartPole 崩溃：** 在 $T = 500$ 时，$\textrm{Var}(W_T) = 3.3 \times 10^8$，单条轨迹就会主导整个批；PPO 改为只保留单步比值 $\rho_t(\theta)$。
:::

::: {.col .fig .big}
@fig:ch15-drl-ratio-explosion
:::
:::
:::

::: {.slide title="逐步代理目标"}
[局部近似]{.kicker}

为了消除随时域的指数增长，我们丢掉历史的乘积 $\rho_0 \cdots \rho_{t-1}$（它修正时刻 $t$ 的状态分布），只保留**单步概率比值** $\rho_t(\theta)$：

$$\rho_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\textrm{old}}}(a_t \mid s_t)}, \qquad \hat{L}(\theta) = \frac{1}{N} \sum_{i=1}^n \sum_{t=0}^{T_i-1} \rho_t^i(\theta)\, \hat{A}_t^i$$

- **一阶一致性：** 在 $\theta = \theta_{\textrm{old}}$ 处，每个比值 $\rho_t(\theta_{\textrm{old}}) = 1$ 且 $\nabla_\theta \rho_t(\theta_{\textrm{old}}) = \nabla_\theta \log \pi_\theta(a_t \mid s_t)$，因此 $\nabla_\theta \hat{L}(\theta_{\textrm{old}})$ 等于标准策略梯度。
- **丢掉了什么：** 代理目标 $\hat{L}(\theta)$ 把*新*策略的动作概率放在*旧*策略的状态访问分布上评估。
:::

::: {.slide title="性能差分引理"}
[回报的精确分解]{.kicker}

::: {.cols .vc}
::: {.col}
$$J(\theta) - J(\theta_{\textrm{old}}) = \frac{1}{1-\gamma} \sum_s d^{\pi_\theta}_\gamma(s) \sum_a \pi_\theta(a \mid s)\, A^{\textrm{old}}(s, a)$$

- **逐项相消的证明（Kakade & Langford, 2002）：** 把 $\gamma^t(r_t + \gamma V^{\textrm{old}}(s_{t+1}) - V^{\textrm{old}}(s_t))$ 求和后逐项相消，得到 $R(\tau) - V^{\textrm{old}}(s_0)$。
- **代理目标的误差：** 总体代理目标 $\bar{L}(\theta)$ 只是把新的状态占据分布 $d^{\pi_\theta}_\gamma(s)$ 换成了旧的 $d^{\pi_{\theta_{\textrm{old}}}}_\gamma(s)$。
:::

::: {.col .fig}
@fig:ch15-drl-perf-diff-lemma
:::
:::
:::

::: {.slide title="单调改进与信任区域界（TRPO）"}
[从理论到 TRPO]{.kicker}

::: {.cols .vc}
::: {.col}
- **Kakade–Langford / Schulman 界：** 真实改进 $J(\theta) - J(\theta_{\textrm{old}})$ 与 $\bar{L}(\theta)$ 之间的差距被各状态上最坏情况的 KL 散度所约束：
  $$J(\theta) \ge J(\theta_{\textrm{old}}) + \bar{L}(\theta) - \frac{4\gamma A_{\max}}{(1-\gamma)^2} \max_s D_{\textrm{KL}}(\pi_{\theta_{\textrm{old}}} \Vert \pi_\theta)$$
- **TRPO（Schulman 等，2015）：** 由于 $\gamma=0.99$ 时 $4\gamma/(1-\gamma)^2 \approx 40{,}000$ 过于保守，TRPO 改为在平均 KL 约束 $\bar{D}_{\textrm{KL}} \le \Delta_{\textrm{KL}} = 0.01$ 下最大化 $\hat{L}(\theta)$，用共轭梯度求解。
:::

::: {.col .fig}
![](../img/mdl-rl-trust-region.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="PPO：策略比值空间中的一阶裁剪"}
[近端策略优化]{.kicker}

::: {.cols .vc}
::: {.col}
- **PPO（Schulman 等，2017）** 用一阶的裁剪代理目标（$\epsilon_{\textrm{clip}} = 0.2$）取代了 TRPO 的二阶 Fisher-向量约束：
  $$L^{\textrm{CLIP}}(\theta) = \frac{1}{N} \sum_{i,t} \min\Big(\rho_t^i \hat{A}_t^i,\ \textrm{clip}(\rho_t^i, 1-\epsilon_{\textrm{clip}}, 1+\epsilon_{\textrm{clip}})\hat{A}_t^i\Big)$$
- **悲观的下界：** 当 $\hat{A}_t > 0$ 时，目标在 $\rho_t = 1 + \epsilon_{\textrm{clip}}$ 之上变平（梯度为零）；当 $\hat{A}_t < 0$ 时，在 $1 - \epsilon_{\textrm{clip}}$ 之下变平，从而消除把比值推出 $[0.8, 1.2]$ 的激励。
:::

::: {.col .fig}
![](../img/mdl-rl-ppo-clip.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="比值为何仍会离开区间——以及熵奖励"}
[优化的细节]{.kicker}

::: {.cols .vc}
::: {.col}
- **共享网络的耦合与动量：** 一批中未裁剪的转移会为已被裁剪的转移移动共享权重 $\theta$，且 Adam 的一阶矩累加器 $m_t$ 会继续惯性滑行。
- **失利侧的斜率与熵奖励（`0.01`）：** 越过失利侧（$\hat{A} > 0$ 时 $\rho < 0.8$）的样本保留其恢复性斜率，而 $+\beta_H H(\pi_\theta)$ 让概率远离 $0$ 和 $1$。
:::

::: {.col .fig .big}
@fig:ch15-drl-clip-drift-entropy
:::
:::
:::

::: {.slide title="实现裁剪与未裁剪的代理目标"}
[代码原语]{.kicker}

我们同时实现裁剪的 PPO 目标与未裁剪的重要性加权目标（$\rho_t \hat{A}_t$），让消融实验能在完全相同的条件下比较二者：

@ppo-the-implementation-3

::: {.d2l-note}
在我们的 CartPole 设置（`ActorCritic.mlp(4, 2)`，64 单元 `tanh` 层，Adam 学习率 $10^{-2}$）中，我们使用 GAE，取 $\gamma = 0.99$、$\lambda = 0.95$、`critic_steps = 20`，每个 8 回合的批做 `num_epochs = 20` 次演员遍。
:::
:::

::: {.slide title="多轮演员更新与实时诊断" layout="tight" only="pytorch"}
[内层轮次循环]{.kicker}

在每遍对冻结批 `(obs, act, adv, logp_old)` 的处理之前，`ppo_epochs` 记录三个诊断标量——**裁剪比例**、**近似 KL** $\frac{1}{N}\sum (\log \pi_{\theta_{\textrm{old}}} - \log \pi_\theta)$，以及**策略熵**：

@-ppo-the-implementation-4[1-9]
:::

::: {.slide title="多轮演员更新与实时诊断（续）" layout="tight" only="pytorch"}
[内层轮次循环]{.kicker}

每一遍都在平均裁剪代理目标加熵奖励上推进演员，并记录三个诊断量：

@ppo-the-implementation-4[10-]
:::

::: {.slide title="多轮演员更新与实时诊断" layout="tight" only="jax"}
[内层轮次循环]{.kicker}

在每遍对冻结批 `(obs, act, adv, logp_old)` 的处理之前，`ppo_epochs` 记录三个诊断标量——**裁剪比例**、**近似 KL** $\frac{1}{N}\sum (\log \pi_{\theta_{\textrm{old}}} - \log \pi_\theta)$，以及**策略熵**：

@-ppo-the-implementation-4[1-14]
:::

::: {.slide title="多轮演员更新与实时诊断（续）" layout="tight" only="jax"}
[内层轮次循环]{.kicker}

一次编译后的步骤返回它在更新之前测得的诊断量；`ppo_epochs` 在填充后的批上运行 `num_epochs` 次这样的步骤：

@ppo-the-implementation-4[15-]
:::

::: {.slide title="完整的 PPO 训练循环"}
[外层循环]{.kicker}

每次外层迭代采集 8 个回合，冻结标准化后的 GAE 优势（用拟合前的评论家计算）和旧对数概率，把评论家朝 $\lambda$-回报重新拟合 20 步，然后运行 `ppo_epochs`：

@-ppo-the-implementation-5[1-10]
:::

::: {.slide title="完整的 PPO 训练循环（续）"}
[外层循环]{.kicker}

每次迭代：回放采集，冻结优势与旧对数概率，重新拟合评论家，然后运行演员的各轮：

@ppo-the-implementation-5[11-]
:::

::: {.slide title="批复用把所需环境步数减半"}
[样本效率]{.kicker}

::: {.cols .vc}
::: {.col}
- 在 8 个种子、上限 $50{,}000$ 环境步下，每批**4 轮**在 **$\sim 25{,}000$ 步**内到达回报天花板（$475+$），是单轮（$\ge 50{,}000$ 步）所需步数与回放次数的一半。
- �批 1 轮时每个比值都是 $\rho_t = 1$，裁剪从不生效，PPO 退化为 GAE 演员–评论家。
- 把复用从 4 轮加到 20 轮只带来很小的额外加速，且在裁剪下始终完全稳定。
:::

::: {.col .fig}
@!ppo-reuse-against-environment-steps-2
:::
:::
:::

::: {.slide title="消融：20 轮下没有裁剪会怎样？"}
[裁剪消融]{.kicker}

::: {.cols .vc}
::: {.col}
- 学习率 $10^{-2}$、每批 20 轮时，**每个裁剪 PPO 种子（8/8）**都到达 500 并把任务守在 250 以上。
- **没有裁剪时**，反复的、毫无防护的轮次把策略推进饱和区：64 个种子中只有约 $1/20$ 守住任务，**一半死掉**，停在约 9 的回报上（一直朝一个方向推车直到杆倒下）。
- 把演员学习率降低 $10\times$ 到 $10^{-3}$ 可避免未裁剪的崩溃，但把收敛从 $24\text{k}$ 步减慢到约 $40\text{k}$ 步。
:::

::: {.col .fig}
@!ppo-the-ablation-4

@!ppo-the-ablation-3
:::
:::
:::

::: {.slide title="监视 PPO：裁剪比例与近似 KL"}
[训练诊断]{.kicker}

::: {.cols .vc}
::: {.col}
- 由于策略梯度损失无论表现如何都停留在零附近，我们改为一批内 20 轮上监视**裁剪比例**与**近似 KL**。
- 第 1 轮时 $\rho_t = 1$，两者都是 $0$。裁剪 PPO 的区间外比例在第 5–6 轮附近达到峰值（约 $8$–$10\%$），到第 20 轮**回落一半**。
- **为什么回落？** 在*失利*侧越过区间（$\hat{A} > 0$ 时 $\rho < 0.8$）的样本保留其未裁剪的梯度，被拉回区间内。
:::

::: {.col .fig}
@!ppo-how-to-know-your-rl-is-broken-1
:::
:::
:::

::: {.slide title="策略熵的衰减：裁剪 vs. 未裁剪运行"}
[饱和诊断]{.kicker}

::: {.cols .vc}
::: {.col}
- **受控的果断化：** 裁剪 PPO 在 60 次更新中把策略熵从 $0.65$ 逐渐降到 $0.25\text{ nats}$，`entropy_coef = 0.01` 的奖励减慢了这一过程。
- **未裁剪的饱和：** 没有裁剪时，策略熵迅速跌向 $0\text{ nats}$，反复的轮次把动作概率推到 $0$ 和 $1$。
:::

::: {.col .fig}
@!ppo-training-diagnostics-1
:::
:::
:::

::: {.slide title="比值崩溃与有效样本量" layout="tight"}
[重要性权重诊断]{.kicker}

::: {.cols .vc}
::: {.col}
- 在同一初始批上 20 遍之后，裁剪的比值仍聚集在 $1.0$ 附近，而未裁剪的比值堆积在 $0$ 附近以及 $2 \approx 1/\pi_{\theta_{\textrm{old}}}(a^*)$ 处。
:::

::: {.col .fig}
@!ppo-how-to-know-your-rl-is-broken-3
:::
:::
:::

::: {.slide title="比值崩溃与有效样本量（续）" layout="tight"}
[重要性权重诊断]{.kicker}

::: {.cols .vc}
::: {.col}
- **有效样本量（$N_{\textrm{eff}} = 1 / \sum_j \bar{w}_j^2$）：** 裁剪 PPO 在第 20 轮仍保留批的 **$N_{\textrm{eff}}/N \approx 96\%$–$97\%$**，而未裁剪的饱和把 $N_{\textrm{eff}}/N$ 砍到约一半（$\approx 47\%$–$55\%$，接近 $\pi_{\theta_{\textrm{old}}}(a^* \mid s)$ 的调和平均）。
:::

::: {.col .fig}
@!ppo-how-to-know-your-rl-is-broken-4
:::
:::
:::

::: {.slide title="生产级 PPO：向量化回放与切断处自举"}
[系统架构]{.kicker}

生产级实现（`cleanrl/ppo.py`）并行推进 $N = 8$ 个环境，固定时域 $T = 32$，形成 $32 \times 8$ 的回放矩形，在边缘处自举，并在打乱的小批量上训练：

@!ppo-from-a-teaching-loop-to-a-real-one-1

::: {.d2l-note .warn}
**两个生产陷阱：** (1) 步 $T$ 处未结束的回合必须自举 $\hat{V}(s_T) \approx 100$ 而不是零；(2) Gymnasium 的 `SyncVectorEnv` 在终止*之后*的下一步自动重置，因此该转移必须从 GAE 中掩掉。
:::
:::

::: {.slide title="概念检查：裁剪阈值与截断切断"}
[检验你的理解]{.kicker}

在三个具体计算上检验你的直觉：

1. **第一遍恒等式：** 在新鲜批的第 1 轮，优势 $\hat{A}_t$ 被标准化为零均值、单位方差，那么 $\rho_t(\theta_{\textrm{old}})$、$L^{\textrm{CLIP}}(\theta_{\textrm{old}})$ 与 $\nabla_\theta L^{\textrm{CLIP}}(\theta_{\textrm{old}})$ 各是多少？
2. **相对区间宽度：** 取 $\epsilon_{\textrm{clip}} = 0.2$ 且 $\hat{A}_t > 0$，目标奖励把动作概率从 $\pi_{\theta_{\textrm{old}}} = 0.01$ 与 $\pi_{\theta_{\textrm{old}}} = 0.60$ 分别提高到多大的新概率 $\pi_\theta(a_t \mid s_t)$ 为止？
3. **被遗忘的切断自举：** 在一个 32 步回放的切断处，$\hat{V}(s_T) = 100$、$\gamma = 0.99$、$\lambda = 0.95$。若切断被误当作终止（$\hat{V}(s_T) = 0$）处理，GAE 优势在步 $T-1$ 与步 $T-11$ 处分别会下降多少？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 每个 $\rho_t = 1$，所以 $L^{\textrm{CLIP}}(\theta_{\textrm{old}}) = \frac{1}{N}\sum \hat{A}_t = 0$，且 $\nabla_\theta L^{\textrm{CLIP}}(\theta_{\textrm{old}}) = \frac{1}{N}\sum \hat{A}_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)$（精确的单步策略梯度）。
2. 稀有动作可提高到 $1.2 \times 0.01 = \mathbf{0.012}$（绝对增益 $+0.002$），常见动作则可到 $1.2 \times 0.60 = \mathbf{0.72}$（增益 $+0.12$）。
3. 在步 $T-1$ 处下降 $\gamma \hat{V}(s_T) = \mathbf{99}$；早十步（$T-11$）下降 $(\gamma\lambda)^{10} \cdot 99 \approx \mathbf{54}$，错误地惩罚了切断前的好的动作。
:::
:::

::: {.slide title="Summary: Policy Optimization From REINFORCE to PPO"}
[Key Takeaways]{.kicker}

| 方法 | 每批数据复用 | 步长约束机制 | 优化代价 | CartPole 上的表现（$50\text{k}$ 预算） |
| :--- | :--- | :--- | :--- | :--- |
| **演员–评论家 + GAE** | $1$ 遍（$\rho_t = 1$） | 可选的梯度范数裁剪 | $1$ 个一阶步 | 约 $50{,}000$ 步时到达 $\sim 450$ |
| **未裁剪的重要性比值** | 对 $\rho_t \hat{A}_t$ 做 $K$ 遍 | 无（毫无防护的比值） | $K$ 个一阶步 | $K=20, \eta=10^{-2}$ 时崩溃到回报 $\sim 9$ |
| **TRPO** | $1$ 次线搜索步 | 硬性平均 KL $\bar{D}_{\textrm{KL}} \le \Delta_{\textrm{KL}}$ | 共轭梯度（$F\mathbf{x}=\mathbf{g}$） | 单调推进，每次更新计算量更大 |
| **裁剪 PPO** | 对 $L^{\textrm{CLIP}}$ 做 $4$–$20$ 轮 | 单侧比值裁剪 $1 \pm \epsilon_{\textrm{clip}}$ | $K$ 个一阶 Adam 步 | 约 $25{,}000$ 步解出 CartPole（$475+$） |
:::
