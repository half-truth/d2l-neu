# 强化学习
:label:`chap_reinforcement_learning`

本书到目前为止的每个模型，都在一个静止不变的数据集上训练：模型预测什么，都不会改变下一个样本是什么。现在考虑一个正在解一道数学题的语言模型。它写出一千个推理词元，直到最后才有检查器判定答案是否正确。没有任何词元拥有自己的标签，而每一个词元都会改变模型接下来能写什么。在移动的小车上平衡一根杆子的控制器也处于同样的境地：每一次推动都会改变它下一步要纠正的角度，而唯一的奖励是杆子保持竖立的时间。:numref:`fig_rl_agent_env` 描绘了决策者——*智能体*（agent）——与其作用对象——*环境*（environment）——之间的这一循环。

![智能体与其环境之间的循环。在步骤 $t$，智能体依其策略 $\pi$ 选择动作 $a_t$（蓝色）；环境按其转移概率 $P$ 与奖励 $r$ 返回奖励 $r_t$ 和下一状态 $s_{t+1}$（橙色）。不断重复这一交换便产生轨迹 $\tau = (s_0, a_0, r_0, s_1, a_1, r_1, \ldots)$。](../img/mdl-rl-agent-env.svg)
:label:`fig_rl_agent_env`

随之而来有两个问题：当奖励迟迟才到来时，哪些决策值得记功？以及当没有人向学习者示范什么是好决策时，它如何找到好决策？Richard Bellman 在 20 世纪 50 年代回答了第一个问题（在规则已知的情形下）：用尚未到来的奖励为每个状态打分，把漫长的视野变成一串一步前瞻 :cite:`BellmanDPBook`。20 世纪 80 年代，Andrew Barto、Richard Sutton 和 Chris Watkins 通过试错学出了这些分数 :cite:`Barto.Sutton.Anderson.1983,Sutton.1988,Watkins.1989`，而 Ronald Williams 展示了如何直接根据决策规则——*策略*（policy）——的尝试所赚得的奖励来改进它 :cite:`Williams.1992`。由于学习者自己收集数据，它的错误会改变它接下来从中学到的东西，这也解释了为什么当模型从未练习过从自身错误中恢复时，仅靠模仿是不够的。

本章分三个阶段推进。首先，我们形式化马尔可夫决策过程（:numref:`sec_mdp`），在规则已知时计算精确的最优策略（:numref:`sec_valueiter`），从采样的转移中学习动作价值（:numref:`sec_qlearning`），并量化探索的遗憾（:numref:`sec_exploration`）。接着，我们研究专家示范在长视野下遗漏了什么（:numref:`sec_imitation`），以及当物理规律已知时，连续动态规划如何化为线性二次调节器（LQR）、迭代 LQR（iLQR）与滚动时域模型预测控制（MPC）（:numref:`sec_optimal_control`）。最后，我们通过得分函数梯度直接优化策略（:numref:`sec_policygradient`），用基线和组相对权重削减其方差（:numref:`sec_baselines`），并在梳理本章与下一章的方法图谱之前，把查找表换成神经网络（:numref:`sec_deeprl`）。

所有示例都在 PyTorch 和 JAX 上运行，且大多数都小到可以把每个估计值与精确解对照。:numref:`chap_deep_rl` 将继续讨论自举评论家、经验回放、学得的动力学模型与固定的离线数据集，而语言模型部分会更深入地讨论基于偏好的后训练。

```toc
:maxdepth: 2

mdp
value-iter
qlearning
exploration
imitation
optimal-control
policy-gradient
baselines
deep-rl
```

## 资源与延伸阅读 {.unnumbered}

以下免费资源提供理论阐述、课程、实现与实证指导。

**教科书**

- Sutton 和 Barto 的 *Reinforcement Learning: An Introduction* :cite:`Sutton.Barto.2018` 全面介绍了价值方法、策略方法、规划与函数逼近。Sutton 和 Barto 因对强化学习的奠基性贡献获得了 2024 年图灵奖。
- Szepesvári 的 *Algorithms for Reinforcement Learning* :cite:`Szepesvari.2010` 用不到一百页阐述了本章的算法及其保证。
- Bertsekas 的 *A Course in Reinforcement Learning* :cite:`Bertsekas.2025` 从最优控制与动态规划的角度发展强化学习。
- Agarwal、Jiang、Kakade 和 Sun 的 *Reinforcement Learning: Theory and Algorithms* :cite:`Agarwal.Jiang.Kakade.ea.2019` 给出了本章定性陈述的样本复杂度速率。
- Lattimore 和 Szepesvári 的 *Bandit Algorithms* :cite:`Lattimore.Szepesvari.2020` 是 :numref:`sec_exploration` 背后的完整理论。
- 关于 :numref:`sec_optimal_control`，:citet:`Kalman.1960` 与 :citet:`Anderson.Moore.2007` 发展了线性二次调节器（LQR），微分动态规划 :cite:`Mayne.1966` 与迭代 LQR :cite:`Li.Todorov.2004` 把反向 Riccati 迭代推广到非线性轨迹优化，:citet:`Rawlings.Mayne.Diehl.2017` 论述了带约束的滚动时域模型预测控制，:citet:`Tedrake.2023` 则讨论欠驱动机器人与轨迹优化。

**课程**

- [Berkeley CS285: Deep Reinforcement Learning](https://rail.eecs.berkeley.edu/deeprlcourse/) 在研究生水平上涵盖策略梯度、价值方法、基于模型的学习与离线强化学习。
- [Stanford CS234: Reinforcement Learning](https://web.stanford.edu/class/cs234/) 是与本章范围最接近的课程：基础、探索与策略梯度及其理论保证。
- [Stanford CS224R: Deep Reinforcement Learning](https://cs224r.stanford.edu/) 涵盖实践，包括模仿学习与离线方法。
- [CMU 10-703: Deep Reinforcement Learning and Control](https://cmudeeprl.github.io/703website/) 将这些算法与控制及物理具身相结合。
- [MIT 6.7920: Reinforcement Learning: Foundations and Methods](https://web.mit.edu/6.7920/www/) 发展了 :numref:`sec_valueiter` 中介绍的动态规划理论。

**带注释的实现**

- [CleanRL](https://github.com/vwxyzjn/cleanrl) :cite:`Huang.Dossa.Ye.ea.2022` 为 :numref:`sec_deeprl` 之后讨论的主要深度强化学习算法提供了单文件、经过基准测试的实现。
- [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) :cite:`Raffin.Hill.Gleave.ea.2021` 提供同样算法的库实现，并在配套的 zoo 中给出调好的超参数。
- [Gymnasium](https://gymnasium.farama.org/) :cite:`Towers.Kwiatkowski.Terry.ea.2024` 文档化了这些章节通用的环境接口。

**实践经验**

- [Spinning Up in Deep RL](https://spinningup.openai.com/) :cite:`Achiam.2018` 是一份从得分函数到 SAC 的简短教程，写作时便意在配合运行中的代码阅读。
- [The 37 Implementation Details of Proximal Policy Optimization](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/) :cite:`Huang.Dossa.Raffin.ea.2022` 记录了算法描述中被略去的实现选择如何影响 PPO 的性能与可复现性。

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §14]{.kicker}

强化学习基础<br>**马尔可夫决策过程 · 动态规划 · 时序差分 · 探索 · 模仿学习 · 最优控制 · 策略梯度 · 方差削减**
:::
:::

::: {.slide title="行动改变学习者接下来看到的数据"}
[顺序决策循环]{.kicker}

在监督学习中数据集静止不动，而顺序决策的智能体其动作会改变未来状态，并决定接下来到达哪些数据：

::: {.cols .vc}
::: {.col}
- **策略 $\pi(a_t \mid s_t)$：** 将当前状态 $s_t$ 映射为动作 $a_t$（如电机扭矩、棋盘落子或生成的词元）。
- **环境动力学 $P(s_{t+1} \mid s_t, a_t)$：** 随机地演化状态并发出标量奖励 $r_t$。
- **闭环反馈：** 不断重复的交互生成轨迹 $\tau = (s_0, a_0, r_0, s_1, a_1, r_1, \ldots)$，其分布依赖于 $\pi$。
:::

::: {.col .fig}
![](../img/mdl-rl-agent-env.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="延迟的功劳分配与试错搜索"}
[两大核心挑战]{.kicker}

::: {.cols .vc}
::: {.col}
$$R(\tau) = \sum_{t=0}^{\infty} \gamma^t r_t, \qquad \gamma \in [0, 1)$$

- **时序功劳分配：** 当奖励只在长长的一次 rollout 末尾才出现时，哪些更早的决策值得记功或受过？
- **Bellman 原理（1957）：** 用期望的折扣未来回报为每个状态打分，把视野为 $1/(1-\gamma)$ 的问题化为一步前瞻。
- **没有教师的探索：** 在利用高价值动作与探索不确定动作之间取得平衡。
:::

::: {.col .fig}
@fig:ch14-rl-delayed-credit
:::
:::
:::

::: {.slide title="基准 1：湿滑冰面逆转最短路径逻辑"}
[表格型 MDP 基准]{.kicker}

我们的第一个贯穿基准是 $4 \times 4$ 的 `FrozenLake-v1`，它小到可以解到机器精度，又足够随机，能让朴素的贪心启发式失手：

::: {.cols .vc}
::: {.col}
- **湿滑转移核：** 每条指令以 $1/3$ 的概率朝预期方向移动，并各以 $1/3$ 的概率向两侧垂直滑动。
- **最短路径与考虑打滑的最优：** 沿无打滑时的 6 步最短路径行走，仅有 **$4.5\%$** 的回合成功，因为滑动会把它送进相邻的洞。
- **风险最小化控制：** 最优策略 $\pi^*$ 在 **$73.0\%$** 的回合到达目标——它在四个格子中指向*远离*目标的方向，以最小化落入洞中的风险。
:::

::: {.col .fig}
![](../img/mdl-rl-gridworld.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="基准 2：作为验证器 MDP 的语言生成"}
[语言模型后训练基准]{.kicker}

::: {.cols .vc}
::: {.col}
- **坍缩的一步视角：** 在确定性词元追加与终止奖励 $r(x, y) \in \{0, 1\}$ 下，整条回复 $y$ 相当于提示 $x$ 上的一个动作。
- **参考与上限：** 均匀 softmax 参考策略的通过率为 $6.2\%$（`2+2` 与 `3*4` 上约 $1/8$，无解的 `8*8` 与 `9*9` 上为 $0$），而上限为 $50\%$。
- **奖励作弊隐患：** 第九个候选回答含糊其辞（*"4, 12, 64 or 81"*）；精确检查器给它 $0$ 分，而宽松的子串检查器在每个提示上都付给 $1.0$。
:::

::: {.col .fig .big}
@fig:ch14-rl-verifier-benchmark
:::
:::
:::

::: {.slide title="第 §{num:chap_reinforcement_learning} 章路线图：从精确表格到神经评论家"}
[架构与算法的演进]{.kicker}

::: {.cols .vc}
::: {.col}
- **从物理未知到已知（§§{sec_mdp}–§{num:sec_exploration}）：** 形式化 MDP，求解 Bellman 压缩扫描，从单个样本学习 $Q^*$，并用 UCB 与 Thompson 采样为探索遗憾定界。
- **示范与连续物理（§§{sec_imitation}–§{num:sec_optimal_control}）：** 诊断 $O(\varepsilon T^2)$ 的行为克隆偏移（DAgger），并通过 Riccati LQR、iLQR 与滚动时域 MPC 求解连续线性/非线性控制。
- **策略梯度与神经评论家（§§{sec_policygradient}–§{num:sec_deeprl}）：** 通过 REINFORCE、基线、RLOO、GRPO 与 `tanh` MLP 评论家对随机策略求导。
:::

::: {.col .fig .big}
@fig:ch14-rl-chapter-roadmap
:::
:::
:::

::: {.slide title="概念检验：为顺序决策问题建模"}
[检验你的理解]{.kicker}

在深入 §{sec_mdp} 之前，先完成这三道基础问题：

1. **功劳分配与折扣：** 折扣因子 $\gamma$ 取何值时有效规划视野 $1/(1-\gamma)$ 为 $50$ 步？$50$ 步之外的奖励又占多少权重？
2. **随机控制：** 在湿滑 FrozenLake 的 9 号格（正上方是洞 5），为什么最优策略命令*向下*，尽管*向下*有三分之二的概率滑向侧面？
3. **奖励设定：** 为什么一个只检查正确答案是否作为子串出现的宽松验证器，在这个 4 提示算术任务上会失败？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 令 $1/(1-\gamma) = 50$ 得 $\gamma = 0.98$，一个视野之外的奖励的权重为 $0.98^{50} \approx e^{-1} \approx 0.368$。
2. 在 9 号格命令*向左*、*向右*或*向上*都会以 $1/3$ 的概率滑入洞 5，而*向下*的一步入洞风险为 $0$，并落在安全的 8、13 或 10 号格上。
3. 优化器利用了这个设定：在每个提示上都输出含糊的*"one of 4, 12, 64 or 81"*，不做算术也能拿到 $1.0$。
:::
:::

