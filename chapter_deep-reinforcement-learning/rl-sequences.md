# 面向序列生成的强化学习
:label:`sec_rl_sequences`

本书中的每个语言模型都是通过模仿文本训练出来的，也就是对语料库作者的行为克隆（:numref:`sec_imitation`）。而人们今天使用的模型还要进一步训练，依据的是任何语料库都不包含的信号：由检查器判定某个解答的最终答案是否正确，或由读者判定两个回答中哪一个更好。这个分数只在模型自己写出完整回答之后给出一次，没有可供复制的目标词元。:numref:`sec_policygradient` 与 :numref:`sec_baselines` 就在这种设定下，用四个算术提示和一个检查器训练了一个策略。

这一想法比这些模型更早。:citet:`Christiano.Leike.Brown.ea.2017` 用人类比较拟合出一个奖励，并用策略梯度对其优化；:citet:`ouyang2022training` 对大型语言模型做了同样的事，并加入一项偏离监督模型的惩罚；:citet:`Shao.Wang.Zhu.ea.2024` 用一组样本取代了价值网络，而 :citet:`DeepSeekAI.2025` 则用检查器取代了学习到的奖励。

当奖励是对每个回答给出的一个数时，逐词元的视角又能带来什么？而当一个策略已经找到漏洞时，:numref:`sec_regularized` 的惩罚能在多大程度上约束它？这些答案把 :numref:`sec_baselines` 的组权重、:numref:`sec_ppo` 的比率与裁剪，以及那项惩罚，组装成后训练更新。

```{.python .input #rl-sequences-sequences-are-trajectories}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #rl-sequences-sequences-are-trajectories}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 把回答看作轨迹

### 一个梯度，两种视角

对提示 $x$ 给出的回答 $y = (a_1, \ldots, a_T)$ 是一条轨迹，其动作就是词元（:numref:`tab_rl_sequence_dictionary`）。词元 $t$ 之前的状态是前缀 $s_t = (x, a_1, \ldots, a_{t-1})$，追加 $a_t$ 以概率一到达 $s_{t+1}$，因此回答概率是各词元概率的乘积，$\pi_\theta(y \mid x) = \prod_t \pi_\theta(a_t \mid s_t)$，并且

$$\nabla_\theta \log \pi_\theta(y \mid x) = \sum_{t=1}^{T} \nabla_\theta \log \pi_\theta(a_t \mid s_t).$$
:eqlabel:`eq_seq_factorization`

:自回归文本生成作为马尔可夫决策过程。
:label:`tab_rl_sequence_dictionary`

| 语言建模 | 强化学习 |
|:--|:--|
| 提示 $x \sim \mu_0$ | 起始状态 $s_1$ |
| 词元 $a_t$ | 动作 $a_t$ |
| 前缀 $(x, a_1, \ldots, a_{t-1})$ | 状态 $s_t$ |
| 完整回答 $y = (a_1, \ldots, a_T)$ | 轨迹 $\tau$ |
| 以 EOS 结尾的前缀 $(x, y)$ | 终止状态 |
| 下一词元分布 | 策略 $\pi_\theta(a_t \mid s_t)$ |
| 验证器或奖励模型给出的分数 $r(x, y)$ | 终端奖励 |

:eqref:`eq_seq_factorization` 的左侧把整个回答当作一个动作，右侧则把它当作 $T$ 个词元动作。在末尾只有一个奖励 $r(x, y)$ 且没有折扣的情况下，每个词元的剩余回报都是 $r(x, y)$，于是两种视角都把每个词元的得分乘以同一个*回答权重* $r(x, y) - b(x)$，其中 $b(x)$ 是仅依赖提示的任意基线。

### 回答内部的功劳分配
:label:`subsec_rl_sequences_credit`

回答权重是无偏的，但它对每个词元一视同仁，而一个错误回答中有些词元其实是对的。设对提示 `3*4` 的回答由一个十位数字 $a_1$ 和一个个位数字 $a_2$ 组成，二者各自均匀分布于 $0, \ldots, 9$。只有 `12` 正确，因此 $V(x) = 1/100$，$V(x, 1) = 1/10$，而对其他任何十位数字 $V(x, a_1) = 0$。回答 `13` 得分为 $0$，它的两个词元都得到权重 $r - V(x) = -0.01$，这就把它正确的十位数字往下压。:numref:`sec_baselines` 的词元优势则以相应的前缀为条件：十位数字得到 $A(s_1, a_1) = V(x, a_1) - V(x) = +0.09$，个位数字得到 $A(s_2, a_2) = r - V(x, a_1) = -0.1$。函数 `token_credit` 对全部一百个回答 $y = 10 a_1 + a_2$ 计算 $\pi(y \mid x)$、回答权重以及两个优势：

```{.python .input #rl-sequences-credit-within-a-response-1}
%%tab pytorch, jax
def token_credit(p1, p2, r):
    """For two-digit responses y = 10 a1 + a2: pi(y | x), the response
    weight r - V(x) and the token advantages A(s_1, a1), A(s_2, a2)."""
    a1, a2 = np.divmod(np.arange(100), 10)
    prob = p1[a1] * p2[a2]
    V_x, V_xa = prob @ r, r.reshape(10, 10) @ p2   # V(x), V(x, a1)
    return prob, r - V_x, V_xa[a1] - V_x, r - V_xa[a1]
```

我们打印三个回答的三种权重，检验回答权重与十位数字的优势对十位数字（其得分为 $\mathbf{e}_{a_1} - \mathbf{p}_1$）给出相同的期望梯度，并比较这些权重的方差，它们的均值都为零：

```{.python .input #rl-sequences-credit-within-a-response-2}
%%tab pytorch, jax
y = np.arange(100)                     # the response y = 10 a1 + a2
r = (y == 12).astype(float)            # the verifier of 3*4
uniform = np.full(10, 0.1)
prob, w, A1, A2 = token_credit(uniform, uniform, r)
print('response   r - V(x)   A(s_1, a_1)   A(s_2, a_2)')
for k in (12, 13, 52):
    print(f'{k:8d} {w[k]:10.2f} {A1[k]:13.2f} {A2[k]:13.2f}')
S1 = np.eye(10)[y // 10] - uniform     # the tens digit's score
print('same expected gradient for the tens digit:',
      np.allclose(prob * w @ S1, prob * A1 @ S1))
print(f'variance: r - V(x) {prob @ w**2:.4f}, A(s_1, a_1) {prob @ A1**2:.4f}'
      f', A(s_2, a_2) {prob @ A2**2:.4f}')
```

回答权重的方差是十位数字优势的十一倍。它可以望远镜式地展开，$r - V(x) = \big(V(x, a_1) - V(x)\big) + \big(r - V(x, a_1)\big) = A(s_1, a_1) + A(s_2, a_2)$，而且这两项互不相关，因为给定任意前缀第二项的均值为零，所以它们的方差相加：$0.0099 = 0.0009 + 0.0090$。每个词元的得分都携带了其他所有词元的噪声，$T$ 个词元就有 $T$ 项。

### 必要组件与可选组件

已知的转移和单一的终端奖励让本章的大部分内容都变得不必要：回答是有限的，所以 $\gamma = 1$；无需学习任何转移模型，生成还可以从任意前缀重新开始；没有任何东西以离策略方式自举，因此 :numref:`sec_dqn` 的致命三要素不会出现。评论家是可选的，因为回答权重无偏，而 :numref:`sec_baselines` 的组均值就是一种无需网络的基线，正如 RLOO :cite:`Ahmadian.Cremer.Galle.ea.2024` 与 GRPO 中那样；在每个前缀上加一个价值头 :cite:`ouyang2022training`，或像 VinePPO :cite:`Kazemnejad.Aghajohari.Portelance.ea.2025` 那样从前缀采样后续，则能换来逐词元的功劳。仍然必要的是带基线的得分、对每一步的约束，以及对奖励中错误的防护（:numref:`fig_rl_token_mdp`）。

![词元 MDP。上：状态是前缀，动作是词元，每次转移都以概率一追加所选的词元，奖励只在 EOS 进入终止状态时到达一次。下：一次抽样 $y \sim \pi_\theta(\cdot \mid x)$ 由 $r(x, y)$ 打分，其梯度按 :eqref:`eq_seq_factorization` 与之一致。右：由此变得不必要的组件，以及可选的前缀价值。](../img/mdl-rl-token-mdp.svg)
:label:`fig_rl_token_mdp`

## 验证器、奖励模型及其漏洞

奖励要么来自一个按人类比较拟合出的模型（:numref:`sec_regularized`），它在比较从未涉足之处最不可靠；要么来自某种检查，例如测试框架或精确匹配评分器。针对检查进行训练，即*基于可验证奖励的强化学习*（RLVR），正是近期推理模型的训练方式 :cite:`DeepSeekAI.2025`。检查器对它所检查的性质是精确的，而该性质未必是原本想要的性质。

### KL 惩罚下的组步骤
:label:`subsec_rl_sequences_hacking`

在 :numref:`sec_mdp` 的验证器任务上，没有任何普通候选能答对 `8*8` 或 `9*9`，而第九个候选——即*对冲*答案“4、12、64 或 81 其中之一”——的参考概率是每个普通候选的 $e^{-4}$ 倍。`sloppy_checker` 接受任何包含答案的回答，所以它在每个提示上都给对冲答案付酬：

```{.python .input #rl-sequences-the-smallest-instance}
%%tab pytorch, jax
def sloppy_checker(task):
    """A lenient checker: 1 if the answer appears anywhere in response y."""
    return lambda x, y: float(task.answers[x] in task.resp[y])

task = d2l.VerifierTask()
sloppy = sloppy_checker(task)
print(f'reference: exact score {task.success(task.pi_ref):.3f}, '
      f'lenient score {task.success(task.pi_ref, sloppy):.3f}')
```

针对宽松检查器训练会找到对冲答案。:numref:`sec_regularized` 的惩罚 $\beta\, D_{\textrm{KL}}\big(\pi(\cdot \mid x) \Vert \pi_{\textrm{ref}}(\cdot \mid x)\big)$ 可以折进奖励，即用 $r(x, y) - \beta \log\big(\pi_\theta(y \mid x) / \pi_{\textrm{ref}}(y \mid x)\big)$ 给每个被采样的回答打分。REINFORCE 估计仍保持无偏，因为对内部的 $\log \pi_\theta$ 求导只会加上 $-\beta\, \mathbb{E}[\nabla_\theta \log \pi_\theta] = 0$。对于 $T > 1$ 个词元，对数比是逐词元对数比之和，这就把终端奖励变成每个词元处的奖励，于是每个词元的权重可以只保留从该词元起的对数比（练习 :exref:`ex_rl-sequences-kl-loss`c）。`kl_group_step` 把惩罚后的奖励传给 :numref:`sec_baselines` 的组步骤 `d2l.group_step`：

```{.python .input #rl-sequences-the-group-is-the-baseline-1}
%%tab pytorch, jax
def kl_group_step(task, theta, K, reward, rng, beta, lr=2.0):
    """d2l.group_step with the reward r - beta log(pi(y|x) / pi_ref(y|x))."""
    pi = task.policy(theta)                    # the policy that samples
    def penalized(x, y):
        return reward(x, y) - beta * np.log(pi[x, y] / task.pi_ref[x, y])
    return d2l.group_step(task, theta, K, penalized, rng, lr)
```

$\beta$ 必须多大？最优解是参考策略被奖励倾斜后的结果，$\pi^\star(y \mid x) = \pi_{\textrm{ref}}(y \mid x)\, e^{r(x, y)/\beta} / Z(x)$（:numref:`sec_regularized`）。在 `8*8` 上宽松检查器只给对冲答案付酬，所以它相对于普通候选的几率从 $e^{-4}$ 升到 $e^{-4} e^{1/\beta}$：对冲答案恰好在 $\beta < 1/4$ 时更可能，而在 $\beta = 0.2$ 时它的概率是后者的 $e \approx 2.7$ 倍。在 `2+2` 和 `3*4` 上正确答案也被付酬，几率保持在 $e^{-4}$，不存在阈值。

### 扫描与闭式解的对比

我们在五个 $\beta$ 取值下用 $K = 32$ 训练 $400$ 次更新，对最后 $100$ 个策略取平均，并打印宽松分数、精确分数与对冲答案的平均概率，旁边列出倾斜最优解（在偏好空间中，即参考偏好加上奖励除以 $\beta$）的对应数值：

```{.python .input #rl-sequences-reward-hacking-unified}
%%tab pytorch, jax
R = task.reward_table(sloppy)             # sloppy(x, y) for every pair
def scores(task, pi, reward):
    """Expected reward, exact score, mean probability of the hedge."""
    return task.success(pi, reward), task.success(pi), pi[:, -1].mean()

print('beta   trained: lenient  exact  hedge  optimum: lenient  exact  hedge')
for beta in (0.0, 0.1, 0.2, 0.3, 0.5):
    rng, theta, avg = np.random.default_rng(0), task.theta_ref.copy(), 0
    for step in range(400):
        theta = kl_group_step(task, theta, 32, sloppy, rng, beta)
        if step >= 300:                # average the last 100 policies
            avg = avg + task.policy(theta) / 100
    row = '{:4.1f} {:18.2f} {:6.2f} {:6.2f}'.format(
        beta, *scores(task, avg, sloppy))
    if beta > 0:                       # the tilted optimum in preferences
        pi_star = task.policy(task.theta_ref + R / beta)
        row += '{:18.2f} {:6.2f} {:6.2f}'.format(*scores(task, pi_star, sloppy))
    print(row)
```

在 $\beta = 0$ 时，策略拿到完整的宽松分数，但按精确评估只有 $0.50$，其全部概率都压在 `8*8` 和 `9*9` 的对冲答案上。对冲答案在 $\beta = 0.1$ 和 $0.2$ 时仍然占优。一旦超过 $1/4$ 就不再如此：在 $\beta = 0.3$ 时，它在 `8*8` 上的概率约为每个普通候选的一半，正如 $e^{-4} e^{1/0.3} \approx 0.5$ 所预测的。代价是有用的学习：在 $\beta = 0.5$ 时精确分数降到约四分之一。训练得到的各行与最优解相差约 $0.02$，这是一个小的系统性差距：在 $\pi^\star$ 附近，一个组内各样本的惩罚后奖励变得几乎相等，而标准化恰在迭代本应稳定之处放大了步长。惩罚在每个 $\beta$ 下都为漏洞定价，却从未封住它。

## 后训练更新

### 针对陈旧样本的比率

到目前为止的每次更新都只使用一次新鲜的组。大规模后训练并非如此：响应由推理引擎生成，其核与精度都与训练器不同，而每个批次要供若干次梯度步共享。样本来自较旧的策略 $\pi_{\theta_{\textrm{old}}}$，因此词元 $t$ 按比率 $\rho_t = \pi_\theta(a_t \mid s_t) / \pi_{\theta_{\textrm{old}}}(a_t \mid s_t)$ 加权，并像 :numref:`sec_ppo` 中那样裁剪。整个回答有比率 $W$ 及其几何平均 $\bar\rho$，

$$W = \prod_{t=1}^{T} \rho_t, \qquad \bar\rho = W^{1/T} = \exp\Big(\frac{1}{T} \sum_{t=1}^{T} \log \rho_t\Big).$$
:eqlabel:`eq_seq_ratio`

乘积 $W$ 是精确的修正，但它的对数要对 $T$ 个带噪项求和，对长回答而言会跨越许多个数量级。组序列策略优化（GSPO）改为裁剪 $\bar\rho$，即每个回答一个数，其尺度不随长度增长 :cite:`Zheng.Liu.Li.ea.2025`。

### 非对称的裁剪带
:label:`subsec_ppo_asymmetric`

比率空间中宽度固定的带允许不同的概率变化：在 $\epsilon_{\textrm{clip}} = 0.2$ 时，一个概率为 $0.01$ 的词元升过 $0.012$ 也毫无收益，一个概率为 $0.6$ 的词元升过 $0.72$ 亦然。在一个由数万个大多稀有的词元组成的词表上，有用的稀有词元增长缓慢，熵随之下降，因此 DAPO 只抬高上界，到 $1 + \epsilon_{\textrm{high}}$，其中 $\epsilon_{\textrm{high}} = 0.28$ :cite:`Yu.Zhang.Zhu.ea.2025`（练习 :exref:`ex_ppo-asymmetric-bands`）。

### 组相对策略优化
:label:`subsec_rl_sequences_group`

组相对策略优化（GRPO）:cite:`Shao.Wang.Zhu.ea.2024` 把这些部件组装起来。它对每个提示从 $\pi_{\theta_{\textrm{old}}}$ 采样 $K$ 个回答，并把 :numref:`sec_baselines` 的标准化权重 $\hat{A}_j = (r_j - \bar{r}) / (\sigma_r + 10^{-8})$ 赋给回答 $j$ 的每个词元，其中 $\bar{r}$ 与 $\sigma_r$ 是该组奖励的均值与标准差。然后它在同一组上做若干轮最大化，

$$
\begin{aligned}
&\frac{1}{K} \sum_{j=1}^{K} \frac{1}{T_j} \sum_{t=1}^{T_j} \Big[ \min\big(\rho_{j,t}\, \hat{A}_j,\ \textrm{clip}(\rho_{j,t}, 1 - \epsilon_{\textrm{clip}}, 1 + \epsilon_{\textrm{clip}})\, \hat{A}_j\big) \\
&\qquad\qquad\qquad - \beta\, k_3(j, t) \Big],
\end{aligned}
$$

其中 $T_j$ 是回答 $j$ 的长度，$k_3 = \pi_{\textrm{ref}}/\pi_\theta - \log(\pi_{\textrm{ref}}/\pi_\theta) - 1$ 在采样到的词元处取值。当某个样本的比率朝有利一侧越过裁剪带后，最小值就会丢弃它的梯度。裁剪与采样策略相比较，限制每次更新；惩罚则与冻结的参考策略相比较，改变最优解。

`grpo_step` 在验证器任务上实现这一目标，其中每个回答都是一个词元。它的 `num_epochs` 遍中，每一遍都计算相对采样策略的比率，保留裁剪项仍依赖于 $\theta$ 的样本（`live`），并做一次上升步；$\rho\,\hat{A}$ 与 $-\beta k_3$ 的梯度分别是 $\rho\,\hat{A}$ 与 $-\beta(1 - \pi_{\textrm{ref}}/\pi_\theta)$ 乘以得分 $\mathbf{e}_y - \pi_\theta(\cdot \mid x)$：

```{.python .input #rl-sequences-group-relative-policy-optimization-1}
%%tab pytorch, jax
def grpo_step(task, theta, K, reward, rng, beta=0.04, epsilon=0.2,
              num_epochs=4, lr=2.0):
    """One group of K responses per prompt, reused for num_epochs clipped
    ascent steps with the k3 penalty; returns theta and each epoch's ratios."""
    pi_old, n = task.policy(theta), len(task.resp)
    ys = np.stack([rng.choice(n, K, p=p) for p in pi_old])      # (prompts, K)
    A = np.stack([d2l.standardize(np.array([reward(x, y) for y in ys[x]]))
                  for x in range(len(ys))])
    rows, onehot, ratios = np.arange(len(ys))[:, None], np.eye(n)[ys], []
    for _ in range(num_epochs):
        pi = task.policy(theta)
        rho = pi[rows, ys] / pi_old[rows, ys]
        live = np.where(A > 0, rho < 1 + epsilon, rho > 1 - epsilon)
        u = live * A * rho - beta * (1 - task.pi_ref[rows, ys] / pi[rows, ys])
        theta = theta + lr * np.einsum('xk,xkn->xn', u, onehot - pi[:, None]) / K
        ratios.append(rho)
    return theta, ratios
```

我们对每个提示复用一组 $32$ 个回答，共四轮，打印每一轮比率的范围以及落在带 $[0.8, 1.2]$ 之外的比例，并与在同一组上只走一步的情况做比较：

```{.python .input #rl-sequences-group-relative-policy-optimization-2}
%%tab pytorch, jax
epsilon = 0.2                            # grpo_step's half-width of the band
theta, ratios = grpo_step(task, task.theta_ref, 32, task.verify,
                          np.random.default_rng(0), epsilon=epsilon)
for epoch, rho in enumerate(ratios, 1):
    print(f'epoch {epoch}: ratios from {rho.min():.2f} to {rho.max():.2f}, '
          f'{np.mean(abs(rho - 1) > epsilon):.0%} outside the band')
theta_1, _ = grpo_step(task, task.theta_ref, 32, task.verify,
                       np.random.default_rng(0), num_epochs=1)
print(f'exact score: reference {task.success(task.pi_ref):.3f}, one epoch '
      f'{task.success(task.policy(theta_1)):.3f}, four epochs '
      f'{task.success(task.policy(theta)):.3f}')
```

在第一轮时每个比率都是 $1$，因为策略还没有移动。走一步之后，正确答案的比率就已超过 $1.5$：裁剪并不约束步长，它只是不再奖励超出裁剪带的增长。此后落在带外的比例上升，而且在几乎每个组上，第四轮都比第二轮更大。在四十个组上，四轮结束时精确分数总是高于一轮。

$k_3$ 项对策略的约束方式与折进奖励的惩罚不同。它在 $\pi_\theta$ 下的期望是 $D_{\textrm{KL}}(\pi_\theta \Vert \pi_{\textrm{ref}})$，但在样本固定时求导，它得到的是前向散度 $D_{\textrm{KL}}(\pi_{\textrm{ref}} \Vert \pi_\theta)$ 的期望梯度 :cite:`Tang.Munos.2025`（练习 :exref:`ex_rl-sequences-kl-loss`）。:numref:`subsec_kl_direction` 的两个方向在漏洞上判然有别：在 `8*8` 上取 $\beta = 0.5$ 时，反向最优解把对冲答案的概率留在 $0.017$，前向最优解则留在 $0.50$。前向散度惩罚的是忽视参考策略的普通候选，而不是把概率挪到它极少选择的一个候选上。

两个广泛使用的变体调整了这些选择。DAPO 去掉惩罚、抬高上裁剪，并丢弃奖励全部相等的组 :cite:`Yu.Zhang.Zhu.ea.2025`。Dr. GRPO 移除了对 $\sigma_r$ 和对回答长度的除法（:numref:`subsec_pg_loss_divisor`）:cite:`Liu.Chen.Li.ea.2025`。

### 直接偏好优化

反过来读，倾斜的最优解给出了奖励

$$r(x, y) = \beta \log \frac{\pi^\star(y \mid x)}{\pi_{\textrm{ref}}(y \mid x)} + \beta \log Z(x),$$
:eqlabel:`eq_dpo_reward`

于是每个策略都定义了它自己最优的那个奖励，只差一个仅依赖提示、比较无法察觉的项。把它代入 Bradley-Terry 似然，就把奖励拟合变成了策略自身的分类损失，无需采样，也无需奖励模型：*直接偏好优化*（DPO）:cite:`Rafailov.Sharma.Mitchell.ea.2023`。它的数据是一组固定的比较，因此继承了 :numref:`sec_offline` 的问题。

这里的一切都建立在一轮对话和一个终端奖励之上，这使得问题成为针对整段回答的上下文赌博机（:numref:`sec_exploration`）；工具调用、来自环境的反馈以及多轮对话会把转移核带回来，也把评论家和功劳分配问题一并带回来。语言模型部分将讨论大规模的后训练，而 :numref:`sec_deep_rl-further-reading` 收集了各种变体和一个项目。

本章从一个需要几十万步的摆开始。在 CartPole 上，一步评论家并没有省下步数，每批四轮 PPO 把步数减半，而 DQN 需要 3.5 万到 4.5 万步；在 Pendulum 上，soft actor-critic 需要几千步，学习到的模型需要几百步，代价是计算量；离线学习器完全不需要新的环境步，而在同一组上跑四轮则让策略在相同样本上前进得更远。每一项节省都依赖一个可能出错的估计：评论家、陈旧批次、模型、日志或检查器。

## 小结

回答是一条词元轨迹，两种视角给出同一个梯度。单一的终端分数给每个词元权重 $r - b(x)$，其方差是各词元优势方差之和；前缀价值让每个词元得到自己的功劳，代价是一个评论家或重新开始，而由于回答权重无偏，评论家是可选的。KL 惩罚按倾斜最优解预测的速率给检查器的漏洞定价，阈值也在其中。GRPO 把组权重、裁剪后的比率与 $k_3$ 惩罚结合起来，后者的梯度是前向散度的梯度，几乎约束不住对冲答案。

## 练习

1. **轨迹中的工具输出。** 调用工具的模型先发出
   词元 $y^{(1)}$，收到工具的输出
   $o \sim P_{\textrm{tool}}(\cdot \mid x, y^{(1)})$，它不依赖
   $\theta$，然后再发出词元 $y^{(2)}$。验证器对
   $\tau = (x, y^{(1)}, o, y^{(2)})$ 打一次分，奖励为 $r(\tau)$。
    1. 写出 $\tau$ 的概率及其对数的梯度。
       哪些词元会贡献得分项？
    1. 在整个序列上计算对数概率的训练循环
       会加入一项
       $\big(r(\tau) - b(x)\big)\, \nabla_\theta \log \pi_\theta(o \mid x, y^{(1)})$,
       用的是模型自己对工具输出的概率。证明它一般具有非零
       期望，即便权重是常数也是如此，并指出“得分均值为零”的
       论证在哪一步失效。这一项会把模型训练成
       什么？
1. **两位数回答。** 设
   :numref:`subsec_rl_sequences_credit` 的两个数字分别抽自分布
   $\mathbf{p}_1$ 与 $\mathbf{p}_2$，二者各自是其偏好向量的 softmax，
   并设验证器只对正确答案付 $1$。
    1. 证明回答权重 $r - V(x)$ 与词元优势对每个位置的偏好
       给出相同的期望梯度。是哪一个条件
       期望使它们一致？
    1. 证明 $A(s_1, a_1)$ 与 $A(s_2, a_2)$ 互不相关，并陈述
       对 $T$ 个词元的回答的类似结果。
    1. 在给第一位数字 $1$ 和第二位数字 $2$ 各 $0.9$ 概率的
       策略处调用 `token_credit`，其他每个数字的概率
       为 $1/90$。此时把回答权重换成 $A(s_1, a_1)$ 能把
       十位数字更新的方差降低多少？为什么比在均匀策略下
       的降幅更小？
   :exlabel:`ex_rl-sequences-two-digit-responses`
1. **对冲答案的两个阈值。** 设 $\pi^\star$ 为奖励 `sloppy`
   与参考 `task.pi_ref` 对应的倾斜最优解。
    1. 在 `8*8` 和 `9*9` 上，对冲答案是 `sloppy` 唯一付酬的
       回答。把它在 $\pi^\star$ 下的概率写成
       $\beta$ 的函数。在哪个 $\beta$ 处它与其余八个回答中的每一个
       同样可能，又在哪个 $\beta$ 处它占有一半概率？两者中
       哪一个是正文所说的阈值？
    1. 在 `2+2` 和 `3*4` 上，正确答案与对冲答案都
       被付酬。当 $\beta \to 0$ 时，$\pi^\star$ 给对冲答案
       什么概率？
    1. 在 $\beta = 0$ 时，训练在 `2+2` 和
       `3*4` 上几乎没有把概率质量放到对冲答案上，尽管两个
       被付酬回答之间的任何概率分配都能最大化
       未正则化的目标。`d2l.group_step` 中更新的哪个性质
       选出了训练最终达到的那种分配？
   :exlabel:`ex_rl-sequences-two-thresholds`
1. [code] **有限实例上的 DPO。** ● 设同一提示下两个
   回答（均抽自 `task.pi_ref`）之间的偏好服从以奖励
   `sloppy` 为准的 Bradley-Terry 模型。用 $y_w$ 与 $y_l$ 表示
   被偏好与被拒绝的回答，并记
   $h_\theta(y) = \log\big(\pi_\theta(y \mid x) / \pi_{\textrm{ref}}(y \mid x)\big)$。
    1. 把 :eqref:`eq_dpo_reward` 代入 Bradley-Terry 模型，
       证明一对样本的负对数似然为
       $-\log \sigma\big(\beta\, h_\theta(y_w) - \beta\, h_\theta(y_l)\big)$，
       其中 $\sigma$ 是逻辑函数。为什么 $Z(x)$ 不出现？
    1. 证明当有无限多对样本时，期望损失由倾斜最优解
       最小化。这对
       练习 :exref:`ex_rl-sequences-two-thresholds`a 的阈值意味着什么？
    1. 对每个提示抽 $1000$ 对带标签的样本，从 `task.theta_ref` 出发，
       以步长 $10$ 在偏好表上用梯度下降最小化
       $\beta = 0.5$ 时的平均损失。在五个随机种子上，
       报告 $200$、$2000$ 与 $20000$ 步后每个提示上
       对冲答案的概率。在对冲答案从不输掉比较的提示上
       会发生什么，为什么 $\beta$ 阻止不了它？
1. **作为损失的 KL 项。** ●● GRPO 在每个
   采样词元处减去 $\beta k_3$，并在词元固定时对其求导
   :cite:`Shao.Wang.Zhu.ea.2024`；:citet:`Tang.Munos.2025` 分析这类
   损失优化的是什么。
    1. 对于单词元回答，记
       $h = \log\big(\pi_\theta(y \mid x) / \pi_{\textrm{ref}}(y \mid x)\big)$
       并比较损失 $k_1 = h$、$k_2 = h^2 / 2$ 与
       $k_3 = e^{-h} + h - 1$。证明当 $y \sim \pi_\theta$ 时，
       $k_1$ 的期望梯度为零，$k_2$ 的期望梯度为
       $\nabla_\theta D_{\textrm{KL}}(\pi_\theta \Vert \pi_{\textrm{ref}})$，
       而 $k_3$ 的期望梯度为
       $\nabla_\theta D_{\textrm{KL}}(\pi_{\textrm{ref}} \Vert \pi_\theta)$。
    1. 采用前向惩罚 $\beta\, D_{\textrm{KL}}(\pi_{\textrm{ref}} \Vert \pi)$ 时，
       最大化者是 $\pi(y) = \beta\, \pi_{\textrm{ref}}(y) / \big(m - r(y)\big)$，
       其中乘子 $m > \max_y r(y)$ 使概率之和
       为一（练习 :exref:`ex_regularized-forward-kl-penalty`a）。在 `8*8` 上
       以奖励 `sloppy`，在
       $\beta \in \{0.1, 0.25, 0.5\}$ 处数值求解 $m$，并比较
       对冲答案的概率与倾斜最优解下的概率。差距如何依赖于
       $\beta$？
    1. 对于 $T$ 个词元的回答，用 $h_t$ 表示词元
       $t$ 的对数比，并利用 :eqref:`eq_seq_factorization` 证明

       $$\nabla_\theta D_{\textrm{KL}}\big(\pi_\theta(\cdot \mid x) \Vert \pi_{\textrm{ref}}(\cdot \mid x)\big) = \mathbb{E}\Big[\sum_{t=1}^{T} \nabla_\theta \log \pi_\theta(a_t \mid s_t) \sum_{t'=t}^{T} h_{t'}\Big].$$

       逐词元损失 $k_2$ 之和漏掉了哪些项？为什么
       像 `kl_group_step` 那样把惩罚折进奖励就能避免
       这一遗漏？
   :exlabel:`ex_rl-sequences-kl-loss`
1. **非对称裁剪带。** 一个词元在采样
   策略下的概率为 $0.01$。假设每个批次都把它的概率恰好提高
   $1 + \epsilon_{\textrm{high}}$ 倍——也就是裁剪
   不再奖励进一步增长的那个因子（:numref:`subsec_ppo_asymmetric`），并且下一个批次
   从更新后的策略中采样。
    1. 当 $\epsilon_{\textrm{high}} = 0.2$ 时，要把概率从 $0.01$ 提到
       $0.5$ 需要多少个批次？当
       $\epsilon_{\textrm{high}} = 0.28$ 时又需要多少个？
    1. 在一个双动作问题中，另一个动作的初始概率为
       $0.99$。计算它在这样一个批次之后的比率。带的哪一侧、
       作用于哪个动作，限制了一个稀有动作
       获得概率的速度？
    1. 在双动作情形下，上裁剪只在概率为 $p$ 的较可能
       动作满足
       $(1 + \epsilon_{\textrm{high}})\, p < 1$ 时限制其增长。对哪些 $p$，
       把 $\epsilon_{\textrm{high}}$ 从 $0.2$ 提到 $0.28$ 也会让较可能的动作
       增长得更快？这对熵有什么影响？为什么
       同样的改变能让一个由数万个
       大多稀有词元组成的语言模型保持更高的熵？
   :exlabel:`ex_ppo-asymmetric-bands`
1. **长度归一化的比率。** ● GSPO :cite:`Zheng.Liu.Li.ea.2025`
   把逐词元比率（无论作为权重还是在裁剪内部）替换为
   :eqref:`eq_seq_ratio` 的几何平均 $\bar\rho = W^{1/T}$。把
   采样策略下的逐词元对数比 $\log \rho_t$ 建模为
   独立同分布，均值为 $-d$、方差为 $v$，
   其中 $d$ 是逐词元散度
   $D_{\textrm{KL}}(\pi_{\theta_{\textrm{old}}} \Vert \pi_\theta)$。
    1. 证明 $\log W$ 的均值为 $-d T$、方差为 $vT$，而
       $\log \bar\rho$ 的均值为 $-d$、方差为 $v / T$。
    1. 证明 $\mathbb{E}[\bar\rho] \leq 1$，且当 $T \to \infty$ 时
       $\mathbb{E}[\bar\rho] \to e^{-d}$。重要性权重 $W$ 对回答的
       任意函数 $f$ 都满足
       $\mathbb{E}_{\pi_{\theta_{\textrm{old}}}}[W f] = \mathbb{E}_{\pi_\theta}[f]$。
       $\bar\rho$ 满足吗？
    1. GSPO 把 $\bar\rho$ 裁剪到 $[1 - 3 \cdot 10^{-4}, 1 + 4 \cdot 10^{-4}]$，
       而其 GRPO 基线的逐词元比率裁剪到 $[1 - 0.2, 1 + 0.27]$。利用 (a)
       解释为什么序列级的带必须窄得多才能起作用。

[Discussions](https://d2l.discourse.group/t/36807)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §15.8]{.kicker}

面向序列生成与 LLM 的强化学习<br>**词元级 MDP · 功劳分解 · 可验证奖励（RLVR）· GRPO 与非对称裁剪 · k3 KL 惩罚 · DPO**
:::
:::

::: {.slide title="从下一词元模仿到验证器后训练"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **结果级监督：** 模型针对提示 $x$ 生成完整补全 $y = (a_1, \dots, a_T)$，一个确定性的**验证器**在 EOS 处返回单个标量分数 $r(x, y)$。
- **四提示验证器基准：** 参考策略 $\pi_{\textrm{ref}}$ 在 $6.2\%$ 的提示上通过精确检查器（上限 $50\%$），而宽松的子串检查器在每个提示上都给对冲回答付酬。
:::

::: {.col .fig .big}
@fig:ch15-drl-sft-vs-rlvr
:::
:::
:::

::: {.slide title="自回归文本生成作为词元级 MDP"}
[词元 MDP]{.kicker}

::: {.cols .vc}
::: {.col}
- 每个回答 $y = (a_1, \dots, a_T)$ 都是确定性转移 MDP 中的一条轨迹，其中状态 $s_t = (x, a_1, \dots, a_{t-1})$ 是前缀，动作 $a_t$ 是下一个词元：
  $$\pi_\theta(y \mid x) = \prod_{t=1}^{T} \pi_\theta(a_t \mid s_t)$$
  $$\nabla_\theta \log \pi_\theta(y \mid x) = \sum_{t=1}^{T} \nabla_\theta \log \pi_\theta(a_t \mid s_t)$$
- 在 $\gamma = 1$ 且 EOS 处只有单一终端奖励 $r(x, y)$ 的情况下，序列级赌博机梯度与词元级 MDP 策略梯度**代数上完全相同**。
:::

::: {.col .fig}
![](../img/mdl-rl-token-mdp.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="在两位数上计算回答功劳与词元功劳"}
[功劳分配]{.kicker}

为了比较整段回答加权与逐词元功劳分配，考虑用一个两位数 $y = 10 a_1 + a_2$ 回答 `3*4`，其中只有 `12`（$a_1 = 1, a_2 = 2$）得到奖励 $r = 1$：

@rl-sequences-credit-within-a-response-1

- **前缀价值函数：** 在均匀策略（$p_1 = p_2 = 0.1$）下，提示价值为 $V(x) = 1/100 = 0.01$，十位数字正确后的前缀价值为 $V(x, a_1{=}1) = 1/10 = 0.10$，而 $V(x, a_1{\neq}1) = 0$。
:::

::: {.slide title="回答权重为何会惩罚正确的前缀词元"}
[功劳比较]{.kicker}

在回答 `12`、`13` 和 `52` 上，将整段回答权重 $r(x, y) - V(x)$ 与以前缀为条件的词元优势 $A(s_1, a_1) = V(x, a_1) - V(x)$ 和 $A(s_2, a_2) = r - V(x, a_1)$ 并列计算：

@!rl-sequences-credit-within-a-response-2

- 对回答 `13`（十位 `1` 正确，个位 `3` 错误），回答权重给**两个数字都加上 $-0.01$**（把正确的十位数字*往下压*），而 $A(s_1, 1) = +0.09$ 奖励 `1`，$A(s_2, 3) = -0.10$ 惩罚 `3`。
:::

::: {.slide title="跨词元的正交方差分解"}
[逐词元功劳为何重要]{.kicker}

::: {.cols .vc}
::: {.col}
$$r(x, y) - V(x) = A(s_1, a_1) + A(s_2, a_2)$$

- **互不相关的增量：** 因为 $\mathbb{E}[A(s_2, a_2) \mid s_1, a_1] = 0$，各词元优势相互正交，其方差相加：$0.0009 + 0.0090 = 0.0099$。
- **$11\times$ 的方差税：** 使用整段回答权重会注入下游词元的噪声，把第一个词元的梯度方差放大 $11\times$。
:::

::: {.col .fig}
@fig:ch15-drl-token-variance-decomp
:::
:::
:::

::: {.slide title="词元 MDP 简化了什么、留下了什么"}
[架构上的简化]{.kicker}

::: {.cols .vc}
::: {.col}
- **在单轮 LLM 强化学习中被消除：** 无需学习环境模型，因为词元拼接是精确的；也不使用回放 Q 网络，因为 $|\mathcal{A}| \sim 10^5$ 个词元会造成严重的 $\max_a$ 偏差。
- **依然必要的机制：** 组基线（GRPO/RLOO）或前缀评论家降低方差，而比率裁剪与 KL 惩罚守护多轮更新并防止奖励黑客。
:::

::: {.col .fig .big}
@fig:ch15-drl-token-mdp-stack
:::
:::
:::

::: {.slide title="可验证奖励（RLVR）与评分器的漏洞"}
[验证器与漏洞]{.kicker}

直接针对确定性检查器（如单元测试、数学验证器或证明助手）训练（**RLVR**；DeepSeek-R1，2025）消除了学习到的奖励模型的近似误差，*除非检查器本身就存在规格漏洞*：

@rl-sequences-the-smallest-instance

- 在 `VerifierTask` 上，没有任何普通回答能解出 `8*8` 或 `9*9`（因此精确上限为 $0.500$），而 `sloppy_checker` 只检查子串是否包含（`answer in resp`），在每个提示上都给对冲回答 *“4、12、64 或 81 其中之一”* 付 $+1$。
:::

::: {.slide title="把 KL 正则化折进组步骤"}
[KL 惩罚下的组更新]{.kicker}

为了约束策略不至于坍缩到漏洞上，`kl_group_step` 把逐样本的反向 KL 对数比 $-\beta \log\big(\pi_\theta(y \mid x)/\pi_{\textrm{ref}}(y \mid x)\big)$ 直接折进传给 `d2l.group_step` 的奖励中：

@rl-sequences-the-group-is-the-baseline-1

- **无偏的反向 KL 梯度：** 由零均值得分恒等式 $\mathbb{E}_{y \sim \pi_\theta}[\nabla_\theta \log \pi_\theta(y \mid x)] = 0$，用 $r(x, y) - \beta \log(\pi_\theta/\pi_{\textrm{ref}})$ 给 $\nabla_\theta \log \pi_\theta$ 加权，得到 $\nabla_\theta\big(\mathbb{E}[r] - \beta D_{\textrm{KL}}(\pi_\theta \Vert \pi_{\textrm{ref}})\big)$ 的无偏估计。
:::

::: {.slide title="漏洞阈值的闭式预测"}
[精确阈值分析]{.kicker}

::: {.cols .vc}
::: {.col}
$$\frac{\pi^\star(y_{\textrm{hedge}} \mid x)}{\pi^\star(y_{\textrm{ord}} \mid x)} = \frac{\pi_{\textrm{ref}}(y_{\textrm{hedge}} \mid x)}{\pi_{\textrm{ref}}(y_{\textrm{ord}} \mid x)}\, e^{(1 - 0)/\beta} = e^{1/\beta - 4}$$

- **参考几率：** 在 $\pi_{\textrm{ref}}$ 下，对冲答案的 logit 为 $-4$，而普通回答为 $0$（$e^{-4} \approx 0.018$）。
- **临界阈值（$\beta = 1/4$）：** 在无解提示上，当 $\beta < 0.25$ 时对冲答案比每个普通回答都更可能（只有在 $\beta \approx 0.16$ 以下，它才占有一半质量），而当 **$\beta > 0.25$** 时它更不可能。
:::

::: {.col .fig}
@fig:ch15-drl-loophole-threshold
:::
:::
:::

::: {.slide title="经验 β 扫描与精确倾斜最优解的对比"}
[理论与训练相遇]{.kicker}

用 `kl_group_step`（每个提示 $K = 32$ 个样本，400 次更新）在 $\beta \in \{0.0, 0.1, 0.2, 0.3, 0.5\}$ 上训练，在每个温度下都与闭式倾斜最优解 $\pi^\star$ 相差 $0.02$ 以内：

@!rl-sequences-reward-hacking-unified

::: {.d2l-note}
**正则化的权衡：** 在 $\beta = 0$ 时，策略把 $100\%$ 的质量放在 `8*8` 和 `9*9` 的对冲答案上（对冲平均为 $0.50$），从而取得完美的宽松分数（$1.00$）。把 $\beta$ 提到 $0.3 > 0.25$ 会压住对冲答案（$0.04$），而在 $\beta = 0.5$ 时过度惩罚又会把精确分数拖回去（从 $0.50$ 降到约 $0.25$）。
:::
:::

::: {.slide title="陈旧样本、序列比率与非对称裁剪"}
[规模化系统的细节]{.kicker}

::: {.cols .vc}
::: {.col}
- **序列几何平均（GSPO；Zheng 等，2025）：** 在长思维链轨迹上，用 $\bar{\rho} = W^{1/T} = \exp(\frac{1}{T}\sum_t \log \rho_t)$ 取代会爆炸的乘积 $W = \prod_{t=1}^T \rho_t$。
- **非对称裁剪（DAPO 中的 `Clip-Higher`；Yu 等，2025）：** 把裁剪带放宽到 $[0.80, 1.28]$，使稀有的高优势推理词元能更快增长，而不会熵坍缩。
:::

::: {.col .fig .big}
@fig:ch15-drl-gspo-dapo-clip
:::
:::
:::

::: {.slide title="组相对策略优化（GRPO）" layout="tight"}
[完整的 GRPO 更新]{.kicker}

::: {.cols .vc}
::: {.col}
$$\hat{A}_j = \frac{r_j - \bar{r}}{\sigma_r + 10^{-8}}$$

- **无评论家的组基线（Shao 等，2024）：** 对每个提示的 $K$ 个并行补全的奖励做标准化，并优化裁剪后的替代目标减去 $\beta k_3$。

:::

::: {.col .fig}
@fig:ch15-drl-grpo-architecture
:::
:::
:::

::: {.slide title="组相对策略优化（GRPO）（代码）" layout="tight"}
[完整的 GRPO 更新]{.kicker}

@rl-sequences-group-relative-policy-optimization-1

:::

::: {.slide title="GRPO 中多轮复用同一组"}
[GRPO 诊断]{.kicker}

把每个提示的一组 $K = 32$ 个回答复用 4 轮（`grpo_step`，$\epsilon_{\textrm{clip}} = 0.2$），把精确验证器分数从 $0.062$（$\pi_{\textrm{ref}}$）提升到 $0.111$（1 轮），再到 **$0.137$**（4 轮）：

@!rl-sequences-group-relative-policy-optimization-2

- 在第 1 轮时每个比率都是 $\rho = 1.00$；仅仅第一步之后，正确答案的比率就已跃过 $1.50$（$> 1 + \epsilon_{\textrm{clip}}$），这确认了 PPO/GRPO 的裁剪会停止进一步的梯度贡献，却并不约束参数步本身。
:::

::: {.slide title="k3 KL 估计量及其前向 KL 梯度"}
[KL 损失的微妙之处]{.kicker}

::: {.cols .vc}
::: {.col}
- **直接损失与奖励惩罚（Tang & Munos，2025）：** 记 $h = \log(\pi_\theta/\pi_{\textrm{ref}})$，直接对 $k_1 = h$ 求导得到零期望梯度，而 $k_2 = \frac{1}{2}h^2$（或把 $h$ 折进奖励）给出**反向 KL 梯度**（把对冲答案压到 $0.017$）。
- **$k_3 = e^{-h} + h - 1$ 的前向 KL 陷阱：** 直接对 $k_3$ 求导得到**前向 KL 梯度** $\nabla_\theta D_{\textrm{KL}}(\pi_{\textrm{ref}} \Vert \pi_\theta)$，使稀有的对冲答案不受约束地停在 $0.500$。
:::

::: {.col .fig .big}
@fig:ch15-drl-kl-estimators
:::
:::
:::

::: {.slide title="直接偏好优化：反转倾斜"}
[离线偏好学习]{.kicker}

::: {.cols .vc}
::: {.col}
$$r(x, y) = \beta \log \frac{\pi^\star(y \mid x)}{\pi_{\textrm{ref}}(y \mid x)} + \beta \log Z(x)$$

- **配分函数相消（Rafailov 等，2023）：** 把 $r(x, y)$ 代入 Bradley–Terry 差值 $r(x, y_w) - r(x, y_l)$，会把 $\beta \log Z(x)$ 完全消掉。
- **离线二元交叉熵：** 直接在记录下来的偏好对 $(y_w \succ y_l)$ 上训练 $\pi_\theta$，无需单独的奖励模型，也无需在线推演。
:::

::: {.col .fig}
@fig:ch15-drl-dpo-inversion
:::
:::
:::

::: {.slide title="概念检查：词元功劳、裁剪与工具"}
[检验你的理解]{.kicker}

用三个实际的 LLM 后训练场景检验你的理解：

1. **错误前缀上的词元优势：** 在我们的两位数 `3*4 = 12` 任务中（均匀策略，$V(x) = 0.01, V(x, 1) = 0.1, V(x, 5) = 0$），错误回答 `52` 的词元优势 $A(s_1, 5)$ 和 $A(s_2, 2)$ 各是多少？与回答权重 $r - V(x)$ 相比如何？
2. **裁剪之后的 softmax 耦合：** 在 $\epsilon_{\textrm{clip}} = 0.2$ 的 GRPO 中，设一个正确回答有 $\hat{A} = +2.6$、比率 $\rho = 1.9 > 1.2$，而一个错误回答有 $\hat{A} = -0.4$、$\rho = 0.9 \in [0.8, 1.2]$。下一轮还能提高正确回答的概率吗？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 回答权重给**两个数字都加上 $-0.01$**（不公平地惩罚个位的 `2`）；词元优势则给出 **$A(s_1, 5) = -0.01$** 和 **$A(s_2, 2) = 0 - 0 = 0.00$**（承认一旦选了 `5`，失败就已经注定）。
2. **能。** 虽然正确回答自身的裁剪项梯度为零，但未被裁剪的错误回答会把自己的 logit *压低*，这通过共享的 softmax 分母提高了正确回答的概率。
:::
:::

::: {.slide title="概念检查：词元功劳、裁剪与工具（续）"}
[检验你的理解]{.kicker}

3. **掩蔽外部工具输出：** 当一个智能体式 LLM 发出查询 $y^{(1)}$、收到外部 Python 解释器的输出 $o \sim P_{\textrm{tool}}(\cdot \mid x, y^{(1)})$、再发出最终答案 $y^{(2)}$ 时，为什么必须把 $o$ 的词元从 $\sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)$ 中掩蔽掉？

::: {.d2l-note .fragment .fade-up}
**答案：**

3. 工具的转移 $P_{\textrm{tool}}(o \mid x, y^{(1)})$ 不依赖 $\theta$，在轨迹比率中会相消；对 $\log \pi_\theta(o \mid x, y^{(1)})$ 求导违反了 $\mathbb{E}[\nabla \log \pi] = 0$，并使模型偏向于编造工具输出。
:::
:::

::: {.slide title="小结：语言模型的后训练方法"}
[关键要点]{.kicker}

| 方法 / 变体 | 基线 / 评论家 | 比率与裁剪 | KL 正则化 | 主要用途与权衡 |
| :--- | :--- | :--- | :--- | :--- |
| **带 PPO 的 RLHF** | 词元价值头 $\hat{V}_w(s_t)$ + GAE | 逐词元 $\rho_t$ 裁剪到 $1 \pm 0.2$ | 奖励中的逐词元 $-\beta \log(\pi_\theta/\pi_{\textrm{ref}})$ | 细粒度词元功劳，但需要单独训练一个评论家 LLM |
| **GRPO（Shao 等）** | 组标准化 $(r_j - \bar{r})/\sigma_r$ | 逐词元 $\rho_{j,t}$ 裁剪到 $1 \pm 0.2$ | 直接的逐词元 $\beta k_3$ 损失（前向 KL 梯度） | 节省 $\sim 50\%$ 的评论家内存；是可验证数学/代码推理的标准做法 |
| **DAPO / Dr. GRPO** | 组均值 $r_j - \bar{r}$（去掉 $\sigma_r, T_j$ 两个除数） | 非对称 $[0.80, 1.28]$（`Clip-Higher`） | 在精确验证器上常用 $\beta = 0$ | 防止稀有词元上的熵坍缩，并消除长度偏差 |
| **GSPO（Zheng 等）** | 组基线 $\hat{A}_j$ | 序列几何平均 $\bar{\rho} = W^{1/T}$ | 序列级 KL 惩罚 | 在很长的思维链轨迹上稳定重要性权重 |
| **DPO（Rafailov 等）** | 通过成对 $y_w$ 与 $y_l$ 隐式给出 | 无（离线监督损失） | 精确的反向 KL 参数化 $\beta \log(\pi_\theta/\pi_{\textrm{ref}})$ | 无需在线推演或奖励模型即可快速做离线偏好调优 |
:::
