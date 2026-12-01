# 延伸阅读
:label:`sec_deep_rl-further-reading`

本章的每一节都讲授了一种方法，并在一个小任务上对其进行了评测。读者翻开一篇近期的论文，会见到这些方法的种种变体，而其中大多数只改变了一件事：更新中的某个细节、更新可以使用的数据，或它所约束的对象。本页按章节顺序列出读者最可能遇到的变体，说明各自针对的问题与所做的改变，最后给出参考文献资源和一个完整构建 :numref:`sec_rl_sequences` 后训练循环的项目。

## 实践中的策略优化

:numref:`sec_ppo` 中的 PPO 已达到 CartPole 的上限，然而一个能在更难任务上复现已发表结果的实现，与它的差别在于许多论文很少提及的细小选择。:citet:`Huang.Dossa.Raffin.ea.2022` 把其中的 37 项追溯到了参考代码的具体行。对更新影响最大的几项如下：

| 细节 | 它改变的内容 |
|:--|:--|
| 观测与奖励归一化 | 运行统计量使网络的输入与评论家的目标保持在与 1 相近的量级 |
| 每个小批量的优势归一化 | 把 :numref:`sec_baselines` 的按批标准化应用到每个小批量 |
| 退火到零的学习率 | 训练临近结束时步长变小 |
| 正交初始化、较小的策略头 | 初始策略接近均匀分布，因此最初的比率保持在 1 附近 |
| 对全局梯度范数裁剪 | 同时也在参数空间中约束每一步 |
| 演员与评论家共用一个损失 | 策略、价值和熵三项共享每个小批量的一次前向，而 :numref:`sec_ppo` 先拟合评论家 |
| 价值损失裁剪 | 对评论家的变化加一个裁剪带，有的实现带此选项，有的没有 |
| 基于近似 KL 的早停 | 一旦测得的 KL 越过阈值，一个批次的各轮即告结束 |

两项研究衡量了这些细节中哪些真正重要。:citet:`Engstrom.Ilyas.Santurkar.ea.2020` 发现，缺少这些细节时 PPO 的比率会自由地跑出裁剪带，而配上相同细节的 TRPO 表现得与 PPO 大致相当，因此 PPO 的许多优势来自其目标函数周围的代码。:citet:`Andrychowicz.Raichuk.Stanczyk.ea.2021` 在这些选择构成的网格上训练了数十万个智能体，并把结果整理成建议：归一化观测在大多数任务上都有帮助，而两项研究都没有发现价值损失裁剪有益。对照 :numref:`sec_ppo` 阅读一个持续维护的单文件实现，就能把这张表对应到代码上。

PPO 论文给出了约束步长的第二种方式 :cite:`Schulman.Wolski.Dhariwal.ea.2017`：对相对旧策略的变化施加 KL 惩罚，当一批数据越出目标 KL 时权重加倍，不足时减半。在他们的实验中它不如裁剪，但它是 :numref:`sec_regularized` 中对固定参考的惩罚的近亲。

在分布式训练中，许多演员用落后学习器若干次更新的策略副本来收集数据。IMPALA 的 V-trace 目标 :cite:`Espeholt.Soyer.Munos.ea.2018` 用截断于 1 的重要性比率修正 :numref:`sec_actorcritic` 的 $n$ 步目标。截断使方差有界，作为交换，这些目标估计的是介于演员与学习器的策略之间的某个策略的价值。

当模拟器本身在 GPU 上运行时，数千个环境并行推进，此时按挂钟时间而非样本数计成本 :cite:`Makoviychuk.Wawrzyniak.Guo.ea.2021`。超大批量的 PPO 加上域随机化于是成为足式与灵巧机器人的标准配方 :cite:`Rudin.Hoeller.Reist.ea.2022`；而当步进发生在真实硬件上时，人们更倾向于使用下文的离策略（off-policy）与基于模型的方法。

## DQN 之后的价值学习

:numref:`sec_dqn` 中的 DQN 需要数万个 CartPole 步，而且它对带噪估计取最大值会导致过高估计。它的后继者各自改变其中一个环节。多步目标把 :numref:`sec_actorcritic` 的 $n$ 步回报放进 Q 学习的目标之中，使奖励用更少的更新就能传导到更早的状态。优先回放 :cite:`Schaul.Quan.Antonoglou.ea.2016` 按转移的 TD 误差成比例地采样转移，并重新加权以抵消由此引入的偏差。决斗网络 :cite:`Wang.Schaul.Hessel.ea.2016` 把输出拆分为状态价值与逐动作优势，使共享的价值从每个动作的转移中学习。

分布型（distributional）方法学习回报的整个分布而非其均值，使用针对分布的贝尔曼方程 :cite:`Bellemare.Dabney.Munos.2017`。:citet:`Lyle.Castro.Bellemare.2019` 证明，在表格与线性情形下，它们学到的期望值与普通更新所得相同，因此其收益来自更丰富的目标训练深度网络的方式。Rainbow :cite:`Hessel.Modayil.vanHasselt.ea.2018` 组合了其中的六项改动，:numref:`sec_dqn` 的双重估计器也在其中。它在 Atari 上的消融实验把优先回放和多步目标排为最重要的部分，把双重估计器与决斗头排为最不重要的部分。一个稍后的发现与 Lyle 等人的结论指向一致：用交叉熵损失训练的评论家——其标量目标被摊到离散化回报的相邻若干个 bin 上——能够扩展到大网络，而平方损失则不能 :cite:`Farebrother.Orbay.Vuong.ea.2024`。下文出现的 Dreamer 与 TD-MPC2 就用这样的损失训练它们的价值函数。

:citet:`vanHasselt.Doron.Strub.ea.2018` 测量了 :numref:`sec_dqn` 的致命三要素（deadly triad）在多种设置下训练的深度 Q 网络中造成麻烦的频率。无界的发散很少见，但估计值一度升到任何可达成回报之上却很常见；多步目标和目标网络使这类情况更少发生。最近有两个设计干脆放弃了 :numref:`sec_dqn` 的这些修补。PQN :cite:`Gallici.Fellows.Ellis.ea.2025` 在来自许多并行环境的批次上训练，并在网络中使用层归一化，既不用回放缓冲区也不用目标网络。流式（streaming）方法 :cite:`Elsayed.Vasan.Mahmood.2024` 在归一化观测与奖励、并限制每次更新的大小之后，对每个转移只学习一次、随到随学。因此，回放和冻结副本只是对相关数据与移动目标的一种修补，而非唯一的一种。

## 2018 年以来的连续控制

TD3 :cite:`Fujimoto.vanHoof.Meger.2018` 对 DDPG :cite:`Lillicrap.Hunt.Pritzel.ea.2016` 做了三处改动——后者的确定性演员会沿着其评论家的误差向上爬——即：:numref:`sec_sac` 采用的孪生评论家、更新频率低于评论家的演员，以及施加在目标动作上的噪声，这样演员就无法利用评论家狭窄的峰。

此后的多数进展来自在每个环境步中做更多次梯度更新——即 :numref:`sec_sac` 的更新比（update ratio）——同时不让评论家的估计失控。REDQ :cite:`Chen.Wang.Zhou.ea.2021` 保留一个很大的评论家集成，并取随机一对评论家中的最小值，从而维持每步多次更新。DroQ :cite:`Hiraoka.Imagawa.Hashimoto.ea.2022` 用两个评论家中的 dropout 与层归一化取代集成。CrossQ :cite:`Bhatt.Palenicek.Belousov.ea.2024` 是例外：它在每步一次更新的条件下达到 REDQ 的水平，且没有目标网络；其评论家使用批归一化，并把当前与下一个状态-动作对放进同一个批次通过网络，使二者看到相同的统计量。BRO :cite:`Nauman.Ostaszewski.Jankowski.ea.2024` 把评论家扩展成带层归一化的宽残差网络，并加入乐观探索。与 PQN 的共同线索是评论家内部的归一化。

过高估计并非更新比的唯一限制。:citet:`Nikishin.Schwarzer.DOro.ea.2022` 发现，以高更新比训练的智能体会对最早的数据过拟合，此后从后续数据中学得很差——这是一种首因偏差（primacy bias）；而在保留回放缓冲区的同时周期性重置网络，可以恢复学习能力。有了这样的重置，在回报停止提升之前，更新比还能提高得多 :cite:`DOro.Schwarzer.Nikishin.ea.2023`。

## 模型、想象与搜索

:numref:`sec_model_based` 中的规划器每个真实步要花费数千次模型评估，并且只在数据附近信任其模型；下面的方法以别的方式使用学习到的模型。Dyna :cite:`Sutton.1990` 用模型为无模型学习器想象额外的转移，由 :numref:`sec_qlearning` 的计数模型在真实步之间驱动 Q 学习更新。MBPO :cite:`Janner.Fu.Zhang.ea.2019` 把想象的推演保持得很短——从回放缓冲区中的状态出发分叉出几步——并把它们混入 soft actor-critic 的批次，使模型的复合误差保持很小。上一节提到的 REDQ 不用模型就达到了 MBPO 的样本效率，这表明 MBPO 的许多收益来自每个真实步更多的更新。

PETS :cite:`Chua.Calandra.McAllister.ea.2018` 拟合一个概率网络集成，并用交叉熵方法通过它的样本进行规划。集成成员在数据稠密处一致、在别处分歧，因此它们的分歧标记了不应信任规划之处。Dreamer :cite:`Hafner.Pasukonis.Ba.ea.2025` 从图像出发，在学习到的潜空间中学习动力学的循环模型，其演员与评论家完全在想象的潜轨迹上训练，且一套超参数设置跨越许多领域。

结合学习到的价值进行搜索闭合了 :numref:`sec_model_based` 的循环。AlphaZero :cite:`Silver.Schrittwieser.Simonyan.ea.2017,Silver.Hubert.Schrittwieser.ea.2018` 以游戏规则为模型、以价值网络置于叶节点进行搜索，并把搜索的选择蒸馏进策略。MuZero :cite:`Schrittwieser.Antonoglou.Hubert.ea.2020` 学习一个只预测奖励、价值与策略而非观测的模型，并在其中搜索。TD-MPC2 :cite:`Hansen.Su.Wang.2024` 在潜空间模型上做短视界的规划，并用学习到的价值收束每个规划。

在不允许收集新数据时，学习到的模型同样有帮助，前提是离线学习者在数据稀薄处不信任它。MOPO :cite:`Yu.Thomas.Yu.ea.2020` 与 MOReL :cite:`Kidambi.Rajeswaran.Netrapalli.ea.2020` 在模型集成分歧之处惩罚想象的奖励：也就是把 :numref:`sec_offline` 的悲观主义用在模型上。

## 规模化的离线方法

:numref:`sec_offline` 的惩罚按日志中状态-动作对计数的平方根缩小。在连续动作下，学习到的策略提出的几乎每个动作的计数都是零，因此深度离线方法用网络能够估计的量替代了计数。它们的差别在于各自约束什么：

| 方法 | 约束的对象 | 方式 |
|:--|:--|:--|
| BCQ :cite:`Fujimoto.Meger.Precup.2019` | 策略可以采取的动作 | 用日志动作的生成模型提出候选，再由策略从中挑选 |
| CQL :cite:`Kumar.Zhou.Tucker.ea.2020` | 价值 | 一个损失项降低 $Q$ 在策略动作上的取值，并提高它在日志动作上的取值 |
| IQL :cite:`Kostrikov.Nair.Levine.2022` | 回溯（backup）查询哪些动作 | $V$ 拟合到仅在日志动作上取的 $Q$ 的上分位数（upper expectile），策略则通过优势加权回归提取 |
| TD3+BC :cite:`Fujimoto.Gu.2021` | 策略与数据的距离 | 在 TD3 的演员损失中加入一个克隆项 |

另一族方法——回报条件序列模型——连同它们的局限一起在 :numref:`sec_offline` 中讨论。

这些方法大多拟合高斯或确定性策略，而示范往往不是这种形状：人类操作者会以几种方式解决同一任务，把拟合两种方式的一个高斯平均成一个没人采取过的动作。扩散策略 :cite:`Chi.Feng.Du.ea.2023` 用 :numref:`chap_diffusion` 的生成模型克隆示范——这类模型能同时表示多个模态——并已成为机器人学中行为克隆的通常形式。离线方法随后把这样的模型当作策略，并如上文那样朝日志方向约束它 :cite:`Wang.Hunt.Zhou.2023`，之后常常接着进行下文所述的在线微调。

许多应用既有日志，也能再收集一点新数据。Cal-QL :cite:`Nakamoto.Zhai.Singh.ea.2023` 校准悲观价值，使其不致低于某个参考策略（如日志策略）的价值，从而消除开始在线微调时过低的价值原本会导致的回报下降。RLPD :cite:`Ball.Smith.Kostrikov.ea.2023` 跳过离线训练，从一开始就在线运行一个离策略学习器，每个批次的一半取自日志，并使用前几节提到的归一化评论家。

## 后训练的变体

:numref:`sec_rl_sequences` 用 :numref:`sec_baselines` 的组权重、PPO 的裁剪比率和 :numref:`sec_regularized` 的 KL 惩罚组装出后训练更新，并提到了 DAPO、Dr. GRPO 与 GSPO。当以推理模型的规模训练 :cite:`Shao.Wang.Zhu.ea.2024,DeepSeekAI.2025` 时，这种更新遇到了单词元任务无法显现的问题，而这些变体正是对它们的回应。DAPO :cite:`Yu.Zhang.Zhu.ea.2025` 把损失对所有词元平均，而不是先在每个响应内平均，使长响应按其长度计入；它还对在长度上限处被截断的响应的奖励做了整形。Dr. GRPO :cite:`Liu.Chen.Li.ea.2025` 把两个偏差追溯到它所移除的除法上：除以响应长度会缩小长错误答案的逐词元惩罚，从而使训练把答案拉长；除以组的标准差则给那些组内几乎全对或几乎全错的提示最大的权重。GSPO :cite:`Zheng.Liu.Li.ea.2025` 的提出是为了大型混合专家（mixture-of-experts）模型的稳定性，其逐词元比率尤其嘈杂。

过程奖励改变了奖励的来源。:citet:`Lightman.Kosaraju.Burda.ea.2024` 在人类对各个推理步骤的标注上训练了一个奖励模型，它评判解答的效果优于只在最终答案上训练的模型。学习到的过程奖励给每一步各自的功劳——正如 :numref:`sec_rl_sequences` 的前缀价值所做的——同时也带来了 :numref:`sec_regularized` 所测量的学习到的奖励中可被利用的误差。

## 本章之外

这两章的四个假设都可能失效。当多个智能体同时学习时，每个智能体的环境中都包含其他智能体，一切都非平稳；自博弈结合搜索已在单挑无限注扑克中达到超人类水平 :cite:`Brown.Sandholm.2017`。当智能体看到的是观测而非状态时，:numref:`sec_mdp` 的马尔可夫性失效，策略需要记忆——一个循环网络或对状态的信念 :cite:`Kaelbling.Littman.Cassandra.1998`。当任务变化时，智能体可以从少量片段（episode）中学习适应新任务（元学习），或学习在多步上协同行动的子策略，再由一个策略在它们之中选择（分层学习）。当奖励稀疏到随机动作几乎永远碰不到奖励时，$\epsilon$-greedy 与熵加项的探索都太慢，智能体必须主动寻找它未曾见过的东西。网络不会保存访问计数来转成 :numref:`sec_exploration` 的加项，因此深度方法改用网络能够提供的量：密度模型的伪计数 :cite:`Bellemare.Srinivasan.Ostrovski.ea.2016`，或预测下一状态的网络误差 :cite:`Pathak.Agrawal.Efros.ea.2017`，或固定随机网络的输出 :cite:`Burda.Edwards.Storkey.ea.2019`，各自加在智能体经验稀薄之处的奖励上。另一种做法是让智能体在整段片段中跟随从价值函数集成中随机抽取的一个成员行动，而集成成员在数据稀薄处彼此分歧 :cite:`Osband.Blundell.Pritzel.ea.2016`。Murphy 的综述 :cite:`Murphy.2025` 对这四种情形都有论述。

## 参考书、基准与代码库

除 :numref:`chap_reinforcement_learning` 的基础资源（包括 CleanRL 的单文件实现 :cite:`Huang.Dossa.Ye.ea.2022` 与 PPO 实现细节目录 :cite:`Huang.Dossa.Raffin.ea.2022`）之外，以下资源对应本章的具体各节：

- Sutton 和 Barto :cite:`Sutton.Barto.2018` 的第 11 至 13 章讨论 :numref:`sec_actorcritic` 的 $\lambda$ 回报与资格迹（eligibility traces）、建立在其上的演员-评论家方法，以及 :numref:`sec_dqn` 的致命三要素和当其三个成分之一被去掉后能够证明什么；第 8 章展开了 Dyna 与用学习到的模型进行规划（:numref:`sec_model_based`）。
- :citet:`Engstrom.Ilyas.Santurkar.ea.2020` 的对照研究可配合 :numref:`sec_ppo` 阅读：在代码级选择对齐的情况下，PPO 与 TRPO 的表现几乎相当，因此 PPO 在实践中的许多优势来自其目标函数未曾提及的细节。
- [RL Baselines3 Zoo](https://github.com/DLR-RM/rl-baselines3-zoo) :cite:`Raffin.Hill.Gleave.ea.2021` 为 PPO（:numref:`sec_ppo`）、DQN（:numref:`sec_dqn`）和 SAC（:numref:`sec_sac`）提供按环境调好的超参数配置。
- [rliable](https://github.com/google-research/rliable) :cite:`Agarwal.Schwarzer.Castro.ea.2021` 提供分层自助（stratified bootstrap）置信区间与性能剖面，用于在少数种子之间比较深度强化学习运行。
- :citet:`Levine.Kumar.Tucker.ea.2020` 的综述把 :numref:`sec_offline` 从表格情形的诊断延续到深度离线方法。
- [The RLHF Book](https://rlhfbook.com/) :cite:`Lambert.2026` 展开那些其更新由 :numref:`sec_regularized` 与 :numref:`sec_rl_sequences` 组装的后训练方法，并放到完整语言模型的规模上。

## 一个项目

:numref:`sec_rl_sequences` 组装了后训练更新并将其应用于单个组。本项目围绕它构建训练循环，并用本章能够精确计算的内容对其进行检验。

1. **任务。** 使用验证器任务的四个提示，如 :numref:`sec_rl_sequences` 中那样以两个数字词元作答，使 `04`、`12`、`64` 与 `81` 为正确响应。策略是一张偏好表：按提示给出十位数字的偏好，再按提示与十位数字给出个位数字的偏好；参考策略为均匀分布。
2. **更新。** 把 `grpo_step` 扩展到两个词元的响应。对每个提示，采样一组 16 个响应，记录它们的词元对数概率，并在组内对奖励标准化。然后以步长 1 运行 $E$ 轮梯度上升，目标是对组内词元取平均的裁剪逐词元替代目标（其中 $\epsilon_{\textrm{clip}} = 0.2$），再减去 :numref:`sec_rl_sequences` 的 $k_3$ 项的 $\beta$ 倍；记录每轮的裁剪比例。
3. **检验。** 第一轮中每个比率都等于 1 且裁剪比例为零，因此当 $E = 1$ 时，更新就是带组标准化权重的 REINFORCE 步。
4. **复用的门槛。** 在 $\beta = 0$ 与相同步长下，每组四个轮应当用大约一个轮所需采样响应的一半就达到 0.9 的成功率——在你尝试的每个种子上皆然——同时裁剪比例从第一轮到第四轮上升。
5. **惩罚的门槛。** 在带 :numref:`sec_rl_sequences` 宽松检查器的单词元验证器任务上，使用 :numref:`sec_baselines` 的留一权重与 $\beta = 1/2$，训练到策略稳定为止。在 $k_3$ 损失下，这种对冲应把大约一半的概率留在 `8*8` 上——它是把 KL 反向放入目标后的最大化者（练习 :exref:`ex_rl-sequences-kl-loss`）；而把惩罚折进奖励时，它应保持在百分之二以下，即那个倾斜的最优解。解释为什么这两个数字需要留一权重，以及组标准化会改变什么。

[Discussions](https://d2l.discourse.group/t/36873)
