# 中英翻译术语表（简体中文）

翻译 `chapter_*/**.md` 散文时的统一译法。以 d2l 官方中文版与
`smolix/d2l-localization` 仓库 `glossary/` 的既有译法为基准。
新术语随译随补，保持全书一致。

## 一、不译清单（原样保留）

- 代码 fence、代码内标识符与注释（注释不译，经用户确认）
- 单元 ID `#<id>`、`#@save`、`#@tab-*`、`%%tab` 等所有 `#`/`%%` 指令
- 标签与交叉引用：`:label:`、`:numref:`、`:ref:`、`@<id>`、`fig_*`、`sec_*`
- 数学公式（行内 `$…$` 与显示 `$$…$$`）、`$` 定界符
- 链接 URL、图片路径、`![alt]` 的路径部分（alt 文本可译）
- 文件名、模块名、函数/类/参数名（`nn.Sequential`、`lr`、`num_epochs` 等）
- 框架名：PyTorch、TensorFlow、JAX、MXNet、CUDA、GPU、TPU
- 专有名词人名（首次出现可括注中译： lecun → LeCun）

## 二、核心术语

| English | 简体中文 |
|---|---|
| deep learning | 深度学习 |
| machine learning | 机器学习 |
| neural network | 神经网络 |
| artificial neural network (ANN) | 人工神经网络 |
| (artificial) neuron | （人工）神经元 |
| layer | 层 |
| hidden layer | 隐藏层 |
| hidden unit | 隐藏单元 |
| weight | 权重 |
| bias | 偏置 |
| activation function | 激活函数 |
| affine transformation | 仿射变换 |
| linear model | 线性模型 |
| linear regression | 线性回归 |
| classification | 分类 |
| regression | 回归 |
| softmax | softmax（不译） |
| softmax regression | softmax 回归 |
| logistic regression | 逻辑回归 |
| cross-entropy | 交叉熵 |
| loss function | 损失函数 |
| objective function | 目标函数 |
| cost function | 代价函数 |
| squared error | 平方误差 |
| mean squared error (MSE) | 均方误差 |
| label | 标签 |
| ground truth | 真值 |
| feature | 特征 |
| example / instance | 样本 |
| batch | 批 |
| minibatch (stochastic) gradient descent | 小批量随机梯度下降 |
| (stochastic) gradient descent | （随机）梯度下降 |
| learning rate | 学习率 |
| epoch | 轮（epoch） |
| iteration | 迭代 |
| convergence | 收敛 |
| generalization | 泛化 |
| generalization gap | 泛化差距 |
| overfitting / underfitting | 过拟合 / 欠拟合 |
| regularization | 正则化 |
| weight decay | 权重衰减 |
| dropout | 暂退法（dropout） |
| batch normalization | 批量归一化 |
| normalization | 归一化 |
| standardization | 标准化 |
| hyperparameter | 超参数 |
| parameter | 参数 |
| validation set | 验证集 |
| training set / test set | 训练集 / 测试集 |
| distribution shift | 分布偏移 |
| dataset | 数据集 |
| data augmentation | 数据增广 |
| multilayer perceptron (MLP) | 多层感知机 |
| perceptron | 感知机 |
| convolutional neural network (CNN) | 卷积神经网络 |
| convolution | 卷积 |
| kernel / filter | 卷积核 / 滤波器 |
| padding | 填充 |
| stride | 步幅 |
| channel | 通道 |
| pooling | 汇聚 |
| max pooling | 最大汇聚 |
| downsampling | 下采样 |
| residual connection / skip connection | 残差连接 |
| residual block | 残差块 |
| recurrent neural network (RNN) | 循环神经网络 |
| recurrent | 循环 |
| hidden state | 隐藏状态 |
| time step | 时间步 |
| sequence | 序列 |
| long short-term memory (LSTM) | 长短期记忆网络 |
| gated recurrent unit (GRU) | 门控循环单元 |
| gate | 门 |
| gradient clipping | 梯度裁剪 |
| perplexity | 困惑度 |
| language model | 语言模型 |
| attention (mechanism) | 注意力（机制） |
| query / key / value | 查询 / 键 / 值 |
| attention score | 注意力分数 |
| attention weight | 注意力权重 |
| self-attention | 自注意力 |
| multi-head attention | 多头注意力 |
| masking | 掩码 / 掩蔽 |
| positional encoding | 位置编码 |
| transformer | Transformer（不译） |
| encoder / decoder | 编码器 / 解码器 |
| token | 词元 |
| embedding | 嵌入 |
| pretraining | 预训练 |
| fine-tuning | 微调 |
| optimization | 优化 |
| optimizer | 优化器 |
| momentum | 动量 |
| momentum method | 动量法 |
| AdaGrad / RMSProp / Adam | AdaGrad / RMSProp / Adam（不译） |
| second moment | 二阶矩 |
| exponential weighted moving average | 指数加权移动平均 |
| decay | 衰减 |
| convex(ity) | 凸（性） |
| local/global minimum | 局部/全局最小值 |
| saddle point | 马鞍点 |
| condition number | 条件数 |
| Lipschitz | Lipschitz（不译） |
| variance | 方差 |
| bias (statistical) | 偏差 |
| bias-variance tradeoff | 偏差-方差权衡 |
| covariance | 协方差 |
| eigenvalue / eigenvector | 特征值 / 特征向量 |
| matrix / tensor | 矩阵 / 张量 |
| rank | 秩 |
| norm | 范数 |
| derivative / gradient | 导数 / 梯度 |
| partial derivative | 偏导数 |
| chain rule | 链式法则 |
| Hessian matrix | Hessian 矩阵 |
| Jacobian | Jacobian 矩阵 |
| Taylor expansion | 泰勒展开 |
| automatic differentiation | 自动微分 |
| backpropagation | 反向传播 |
| computational graph | 计算图 |
| symbolic / imperative programming | 符号式 / 命令式编程 |
| probability | 概率 |
| random variable | 随机变量 |
| expectation | 期望 |
| distribution | 分布 |
| sampling | 采样 |
| maximum likelihood estimation | 最大似然估计 |
| naive Bayes | 朴素贝叶斯 |
| conditional independence | 条件独立 |
| entropy | 熵 |
| information theory | 信息论 |
| mutual information | 互信息 |
| KL divergence | KL 散度 |
| Gaussian / normal distribution | 高斯分布 / 正态分布 |
| generative adversarial network (GAN) | 生成对抗网络 |
| generator / discriminator | 生成器 / 判别器 |
| reinforcement learning (RL) | 强化学习 |
| agent / environment | 智能体 / 环境 |
| reward | 奖励 |
| policy | 策略 |
| value function | 价值函数 |
| state / action | 状态 / 动作 |
| exploration / exploitation | 探索 / 利用 |
| Markov decision process (MDP) | 马尔可夫决策过程 |
| diffusion model | 扩散模型 |
| denoising | 去噪 |
| sampler | 采样器 |
| latent | 潜（变量/空间） |
| Gaussian process | 高斯过程 |
| kernel (GP) | 核函数 |
| variational inference | 变分推断 |
| inference | 推断 |
| benchmark | 基准测试 |
| throughput / latency | 吞吐量 / 延迟 |
| roofline model | 屋顶线模型 |
| mixed precision | 混合精度 |
| hardware | 硬件 |
| multi-GPU training | 多 GPU 训练 |
| data parallelism / model parallelism | 数据并行 / 模型并行 |
| sharding | 分片 |
| node | 节点 |
| edge | 边 |
| tensor (framework object) | 张量 |
| ndarray | 数组（指 `ndarray` 对象时保留原文） |
| lookup | 查找 |
| orchestrator | 调度器 |
| fine-grained | 细粒度 |

## 三、句式约定

- "Note that…" → “值得注意的是，”；"In other words" → “换言之”；
- "As we will see in Section X" → 用 `:numref:` 引用，译为“如 ：numref:`sec_x` 所述”；
- 首次出现的英文术语在括号中给出原文，之后用中文：
  例：批量归一化（batch normalization）→ 后文只写“批量归一化”；
- 数字与单位之间加空格（10 GB、2×速度），与原文排版一致；
- 图注（caption）翻译时不改动 `:label:` 与平衡括号结构。
