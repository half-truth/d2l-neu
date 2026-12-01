# 深度强化学习
:label:`chap_deep_rl`

:numref:`chap_reinforcement_learning` 的最后一个智能体花了数十万步才把摆锤荡上去。在模拟器里，这样的代价还算便宜；换作机械臂，恐怕它早就磨损了；而一个用自身回答来训练的语言模型，无法在每次更新后就丢弃每一批回答。那个智能体要等每个回合结束，每批数据只用一次，也从不限制一次更新能把策略推动多远。一个样本能教给我们多少东西？当我们逼它教得更多时，又会出什么问题？

四种思路给出了回答，而每一种都自带一类误差。智能体可以不去等待回合的剩余部分，而是信任一个学到的估计 :cite:`Samuel.1959,Sutton.1988`；在尚不成熟时，这个估计是有偏的。它可以复用旧策略的数据，重新加权或回放 :cite:`Lin.1992`；但数据会过时，目标会漂移。它可以用策略行为的变化来约束每次更新 :cite:`Kakade.Langford.2002,Schulman.Wolski.Dhariwal.ea.2017`；但这个界限制的只是每一步，而不是这些步最终走向何处。它还可以学一个环境模型并在其中规划 :cite:`Sutton.1990`，从而继承模型的误差，且每一步都要付出计算。合在一起，学习得来的目标、跨状态共享的网络与别的策略的数据，能让价值发散——查表法从不会这样。控制器、游戏玩家与经后训练的语言模型，都由这些思路构成。

本章分三个乐章展开这些思路。我们首先讨论同策略与正则化的策略优化：:numref:`sec_actorcritic` 用自举的评论员与多步优势取代对整个回合的等待，:numref:`sec_ppo` 通过概率比裁剪把每条 rollout 复用到多次受约束的更新中，而 :numref:`sec_regularized` 在奖励本身由比较数据拟合而来时，把策略锚定在一个参考分布上。接下来转向异策略回放与规划：:numref:`sec_dqn` 用冻结的目标副本与 Double DQN 在回放的转移上稳定化神经 Q-learning，:numref:`sec_sac` 将孪生评论员与最大熵的连续动作执行器配对，几千步内便把摆锤荡起，而 :numref:`sec_model_based` 从几百步中学习物理规律并在模型内规划。最后，我们研究没有在线探索或转移不确定性的场景：:numref:`sec_offline` 从固定的日志中保守地学习，而 :numref:`sec_rl_sequences` 把本章的工具特化到词元级的语言模型后训练。

CartPole 上的离散动作方法共用一条环境步数轴，Pendulum 承载 soft actor-critic 与学得的模型，验证器任务和两个小型 gridworld 则提供精确的闭式检验。所有示例都以 CPU 分钟级的开销在 PyTorch 与 JAX 上运行。:numref:`fig_rl_roadmap` 与 :numref:`tab_rl_map` 摆出这两章的每个方法，:numref:`sec_deep_rl-further-reading` 综述超出本书范围的扩展，而语言模型部分则讨论大规模的基于偏好的后训练。

```toc
:maxdepth: 2

actor-critic
ppo
regularized
dqn
sac
model-based
offline-rl
rl-sequences
further-reading
```

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §15]{.kicker}

深度强化学习：样本效率与函数近似<br>**自举评论员 · 信赖域 · KL 惩罚 · 回放缓冲区 · 世界模型 · 离线日志 · LLM 后训练**
:::
:::

::: {.slide title="为什么朴素的策略梯度浪费交互"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **整回合等待：** Monte Carlo 回报 $\hat{G}_t$ 使学习停滞，直到回合终止或触及时间上限。
- **一次性经验：** 每批 $1{,}600$ 条转移只驱动一步梯度，随即被丢弃。
- **无约束的参数更新：** 没有任何东西约束一步带噪更新会把动作概率推移多远，存在不可逆策略崩溃的风险。
:::

::: {.col .fig .big}
@fig:ch15-drl-naive-pg-waste
:::
:::
:::

::: {.slide title="从每个样本中榨取更多的四种机制"}
[核心思想]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 自举一个评论员（§{sec_actorcritic}、§{sec_dqn}–§{num:sec_sac}）：** 用评论员尚幼的偏差 $e(s')$ 为代价，换掉回合尾部 $\hat{G}_{t+1}$。
- **2. 复用旧转移（§{sec_ppo}、§{sec_dqn}–§{num:sec_offline}）：** 以分布偏移与目标漂移为代价，替代新鲜的 rollout。
- **3. 约束策略偏移（§{sec_ppo}–§{num:sec_regularized}、§{sec_rl_sequences}）：** 用比例裁剪或拴向 $\pi_{\textrm{ref}}$ 的 KL 缰绳来约束每一步。
- **4. 在世界模型中规划（§{sec_model_based}）：** 以累积的 rollout 误差为代价，用测试时的想象替代真实尝试。
:::

::: {.col .fig .big}
@fig:ch15-drl-four-mechanisms
:::
:::
:::

::: {.slide title="致命三要素：价值网络何时发散"}
[根本性危险]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 自举：** 目标 $y = r + \gamma \hat{V}_w(s')$ 随网络自身的预测而移动。
- **2. 函数近似：** 共享参数 $w$ 将所有状态全局耦合。
- **3. 异策略数据：** 转移来自回放缓冲区或固定日志而非当前策略，即使在 Baird 的线性 MDP 上也会令 $\|\mathbf{w}\|_\infty \to \infty$（§{sec_dqn}）。
:::

::: {.col .fig .big}
@fig:ch15-drl-triad-overview
:::
:::
:::

::: {.slide title="深度强化学习的分类路线图"}
[算法地图]{.kicker}

::: {.cols .vc}
::: {.col}
- **两条组织轴：** 第 §{num:chap_reinforcement_learning} 章与第 §{num:chap_deep_rl} 章中的每个方法，都按*它学什么*（策略、动作价值或动力学模型）与*什么数据驱动更新*（同策略、异策略回放，或固定的离线日志）来定位。
- **从左到右的递进：** 我们从严格的同策略 rollout（§{sec_actorcritic}）出发，经过有界的多轮批次复用（§{sec_ppo}）、异策略回放缓冲区（§{sec_dqn}–§{num:sec_model_based}），直到纯离线数据集（§{sec_offline}–§{num:sec_rl_sequences}）。
:::

::: {.col .fig .big}
![](../img/mdl-rl-roadmap.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="运行基准与样本效率提升"}
[实验一览]{.kicker}

::: {.cols .vc}
::: {.col}
- **连续控制 Pendulum-v1（$\ge -200$ 目标）：** 采样成本从 $\sim 300\text{k}$ 步（REINFORCE）降到 $2.4\text{k}$–$11\text{k}$ 步（SAC，§{sec_sac}）与 $200$–$800$ 步（世界模型 MPC，§{sec_model_based}）。
- **离散 CartPole-v1（$500$ 上限）：** 多轮 PPO（§{sec_ppo}）把单轮更新的采样成本减半（$\gtrsim 50\text{k} \to \sim 25\text{k}$ 步），DQN（§{sec_dqn}）在 $\sim 40\text{k}$ 步内解决。
- **精确表格与验证器审计：** 对照闭式最优解诊断奖励破解（reward hacking，§{sec_regularized}、§{sec_rl_sequences}）与离线过估计（§{sec_offline}）。
:::

::: {.col .fig .big}
@fig:ch15-drl-benchmark-gains
:::
:::
:::

::: {.slide title="第 §{num:chap_deep_rl} 章路线图：八个核心问题"}
[学习指南]{.kicker}

| 小节 | 核心问题 | 核心数学机制 |
| :--- | :--- | :--- |
| **§{sec_actorcritic} Actor-Critic 与 GAE** | 策略必须等到回合结束吗？ | TD 误差 $\delta_t = r_t + \gamma \hat{V}(s_{t+1}) - \hat{V}(s_t)$ 与反向扫描 $\sum_l (\gamma\lambda)^l \delta_{t+l}$ |
| **§{sec_ppo} 信赖域与 PPO** | 一批数据能安全驱动多少次更新？ | 逐步重要性比 $\rho_t(\theta)$ 与裁剪代理目标 $\min(\rho_t \hat{A}_t, \textrm{clip}(\rho_t)\hat{A}_t)$ |
| **§{sec_regularized} KL 正则化 RL** | 策略可以偏离偏好数据多远？ | 参考倾斜 $\pi^\star(a) \propto \pi_{\textrm{ref}}(a) e^{r(a)/\beta}$ 与软备份 $V_\beta = \beta \log \sum_a \pi_{\textrm{ref}} e^{Q_\beta/\beta}$ |
| **§{sec_dqn} 深度 Q 网络** | 网络能从任意转移中学到价值吗？ | 均匀经验回放、冻结目标网络 $Q_{w^-}$ 与 Double DQN 解耦 |
| **§{sec_sac} Soft Actor-Critic** | 如何在 $3{,}000$ 步内学会连续控制？ | 最大熵目标 $-\beta \log \pi$、压扁高斯的 Jacobian、孪生评论员 $\min_j Q_j$ |
| **§{sec_model_based} 世界模型与 MPC** | 学得的物理模型能规划出一次荡起吗？ | 状态增量回归 $\hat{f}_\phi(s,a)$、热启动的随机射击、策略蒸馏 |
| **§{sec_offline} 离线 RL** | 不允许新的尝试时能学到什么？ | 经验 MDP 拼接与悲观惩罚 $-\kappa/\sqrt{n(s,a)}$（CQL / TD3+BC） |
| **§{sec_rl_sequences} 序列 RL** | 当动作是词元时什么仍然成立？ | 词元信用分解、可验证奖励、带 $k_3$ KL 损失的 GRPO 与 DPO |
:::
