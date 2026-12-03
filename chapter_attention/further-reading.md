# 延伸阅读
:label:`sec_attention-further-reading`

前面各节为每个层组件发展了一种代表性设计：softmax 查找（:numref:`sec_queries-keys-values`）、缩放点积打分与掩码（:numref:`sec_attention-scoring-functions`）、多头与分组查询自注意力（:numref:`sec_multihead-attention`）、位置编码（:numref:`sec_positional-information`）、分块在线 softmax（:numref:`sec_attention-at-scale`）、滑窗与线性注意力（:numref:`sec_windowed-linear-attention`），以及机制电路（:numref:`sec_what-attention-computes`）。本节综述密切相关的变体、现代开放权重模型的架构精修，以及原始文献。

## 查找及其归一化

### 注意力作为关联记忆

:citet:`Ramsauer.Schafl.Lehner.ea.2021` 把 softmax 注意力与经典关联记忆联系起来，表明 softmax 注意力的一步对应于连续*现代 Hopfield 网络*的一次更新，其存储的模式即键/值行。逆温度（核回归中的 $1/\sigma^2$、点积注意力中的 $1/\sqrt{d}$）决定不动点是单个存储模式（高逆温度）还是多模式的亚稳平均（低逆温度）。借这一视角，他们观察到预训练编码器（如 BERT）的早期层主要在宽泛平均区间运行，而更深层在锐利检索区间运行。自适应核带宽 :cite:`Silverman86` 对应于查询或头相关的 softmax 温度。

### 单调对齐

在 :citet:`Bahdanau.Cho.Bengio.2014` 为机器翻译引入无约束的内容对齐前一年，:citet:`Graves.2013` 为手写合成引入了一个可微分的*单调*基于位置的注意力机制，把 Gaussian 窗口的混合参数化，使其均值位置随每一笔笔划单调前进——这一归纳偏置适合语音与手写（:cite:`rabiner1993fundamentals`），但对翻译中的词序倒置过于限制（:numref:`subsec_learned-alignment`）。

### 无需和为 1 的权重
:label:`subsec_attention-fr-sinks`

由于 softmax 行必须和为 1，一个没有相关键的查询常把概率质量倾倒到初始 token——即 :numref:`subsec_cross-attention-alignment` 与 :numref:`sec_what-attention-computes` 中的*注意力沉*（另见 :numref:`subsec_kv-cache-sinks`）。:citet:`Sun.Chen.Kolter.ea.2024` 把注意力沉与残差流中充当隐式偏置项的大离群激活联系起来，而 :citet:`Barbero.Arroyo.Gu.ea.2025` 论证沉通过提供一个无操作目标、防止深度长上下文 transformer 中的表示坍缩。

若干近期设计放宽单位求和约束，使头可以在没有输入 token 沉的情况下闲置：

* **Sigmoid 注意力** :cite:`Ramapuram.Danieli.Dhekane.ea.2025` 用平移 $-\log n$ 的逐元素 logistic sigmoid 取代行 softmax，把权重初始化在 $1/(n + 1)$ 附近。
* **门控注意力** :cite:`Qiu.Wang.Zheng.ea.2025`（用于 Qwen3-Next :cite:`Qwen.Team.2025`）把每个头的 softmax 输出乘以输入相关的 sigmoid 门。
* **可学习沉 logit**（用于 `gpt-oss` :cite:`OpenAI.2025`）在 softmax 分母中附加一个可训练的虚拟键分数，不带关联的值向量。
* **差分注意力** :cite:`Ye.Dong.Xia.ea.2025` 每头减去两个 softmax 分布，以抵消无关键上的共模背景权重。

## 自注意力与头

### 起源与头冗余

自注意力从*内部注意力*递推 :cite:`Cheng.Dong.Lapata.2016`、无递推的可分解注意力 :cite:`Parikh.Tackstrom.Das.ea.2016`、以及带多样性惩罚的多行句子嵌入 :cite:`Lin.Feng.Santos.ea.2017` 演化而来，直到 :citet:`Vaswani.Shazeer.Parmar.ea.2017` 在 Transformer 中统一了投影式多头自注意力。

尽管多个头对克服单混合瓶颈是必需的（:numref:`subsec_one-mixture-bottleneck`），训练好的模型在测试时往往表现出大量头冗余：:citet:`Michel.Levy.Neubig.2019` 与 :citet:`Voita.Talbot.Moiseev.ea.2019` 证明 BERT 与 NMT 模型中的大头比例可在事后剪枝而几乎不降性能，留下位置、句法与稀有词头的内核。在现代架构中，参数与缓存效率在训练前经分组查询注意力实现（:numref:`subsec_kv-head-sharing`、:numref:`sec_kv-cache-reduction`）。

## 位置

### 可学习相对位置

在 RoPE 之前，相对偏移经可训练的逐偏移键嵌入注入 :cite:`shaw2018self`、Music Transformer 中的斜索引相对 logit :cite:`huang2018music`、或 T5 中的对数距离桶标量偏置 :cite:`raffel2020exploring`。ALiBi 用固定线性斜率取代可学习桶，而 RoPE 经无参数坐标旋转实现精确的偏移-only 得分依赖。

### 训练模型中的 RoPE
:label:`subsec_attention-fr-rope`

开放权重模型逐步提高 RoPE 基频 $b$ 以支持更长上下文：从 Llama 2 的 $b = 10^4$，到 Llama 2 Long :cite:`Xiong.Liu.Molybog.ea.2024` 与 Llama 3 :cite:`Grattafiori.Dubey.Jauhri.ea.2024` 的 $5 \times 10^5$，再到 Gemma 3 全局层的 $10^6$ :cite:`Gemma.Team.2025`。提高 $b$ 使更多坐标对进入波长超过训练窗口的慢区间（:numref:`subsec_pos-context-extension`）。:citet:`Barbero.Vitvitskyi.Perivolaropoulos.ea.2025` 证明训练模型用高频 RoPE 对给位置头（如前驱 token 头），用低频对作近乎位置不变的语义通道——这引出 *p-RoPE*：把最低频率整段清零，使语义通道在极端距离处不漂移。对 YaRN :cite:`Peng.Quesnelle.Fan.ea.2024` 之外的训练后上下文扩展，*LongRoPE* :cite:`Ding.Zhang.Zhang.ea.2024` 经逐维度缩放因子的进化搜索把上下文窗口扩展到至多 2M token。

### 长度泛化与长上下文利用

:citet:`Chi.Fan.Rudnicky.ea.2023` 分析了 ALiBi 的有效感受野，
印证了 :numref:`subsec_pos-experiment` 中的发现：平坦的
困惑度外推反映的是局部窗口化而非长程检索。
对于没有位置编码的因果模型（NoPE，
:cite:`Haviv.Ram.Press.ea.2022`），
:citet:`Wang.Ji.Wu.ea.2024` 表明注意力熵随序列长度增长，
且可通过逐头温度缩放来抵消——Llama 4 的 NoPE 全局层在推理时即采用这一机制
:cite:`Meta.2025`。最后，长文档上较低的整体困惑度
并不保证在整个窗口内有效检索：
:citet:`Liu.Lin.Hewitt.ea.2024` 展示了一种
*“迷失在中间”*现象，当相关事实出现在长上下文中部
而非开头或结尾时，准确率显著下降[（见
:numref:`sec_lm_long_context`）]{.content-visible when-profile="staging"}。

## 代价

### 早期线性复杂度近似

在 FlashAttention 之前，许多架构近似了 $n \times n$ 注意力矩阵：*Performer* :cite:`Choromanski.Likhosherstov.Dohan.ea.2021` 用正正交随机特征近似指数核；*Linformer* :cite:`Wang.Li.Khabsa.ea.2020` 施加低秩序列投影；*Reformer* :cite:`Kitaev.Kaiser.Levskaya.2020` 用局部敏感哈希；*Longformer* :cite:`beltagy2020longformer` 与 *Sparse Transformer* :cite:`child2019generating` 组合局部窗口与跨步或全局 token（综述 :citet:`Tay.Dehghani.Bahri.ea.2020`）。

### 发布模型中的窗口与内容自适应稀疏性

Mistral 7B :cite:`Jiang.Sablayrolles.Mensch.ea.2023` 在每层施加滑窗（后在 :cite:`Mistral.AI.2023` 中弃用），后续架构把局部窗口与周期性全局层交错：Gemma 2 为 1:1 :cite:`Gemma.Team.2024`、Gemma 3 为 5:1（$w = 1{,}024$，:cite:`Gemma.Team.2025`）、`gpt-oss` 为 1:1 且 $w = 128$ :cite:`OpenAI.2025`、Llama 4 为分块局部层配 NoPE 全局层 :cite:`Meta.2025`。

超出固定的位置窗口之外，面向硬件的*基于内容的稀疏
注意力*已用于长上下文训练与解码[\ (:numref:`sec_lm_sparse_attention`)]{.content-visible when-profile="staging"}，包括*原生稀疏注意力*
（NSA，:cite:`Yuan.Gao.Dai.ea.2025`）、*块混合注意力*（MoBA，
:cite:`Lu.Jiang.Liu.ea.2025`）与 *DeepSeek 稀疏注意力*
:cite:`Liu.Mei.Lin.ea.2025`。

### FlashAttention-2、FlashAttention-3 与 FlexAttention

继 FlashAttention :cite:`Dao.Fu.Ermon.ea.2022` 之后，*FlashAttention-2*
:cite:`Dao.2024` 沿查询序列维度并行化，并把归一化推迟到键循环结束时。
在 Hopper GPU 上，*FlashAttention-3*
:cite:`Shah.Bikshandi.Zhang.ea.2024` 将异步 Tensor Core 矩阵乘法与
warp 专用 softmax 指数计算重叠，并经非相干正交预旋转支持 FP8。
*FlexAttention*
:cite:`Dong.Feng.Guessous.ea.2025` 把任意分数修改闭包与块掩码编译为
融合的 Triton 内核，而并行 KV-cache
解码内核[\ (:numref:`sec_lm_decode_kernels`)]{.content-visible when-profile="staging"} 沿键轴切分，
经在线 softmax 归约部分 $(m_B, s_B, \mathbf{o}_B)$ 状态。

### 门控递推与混合架构
:label:`subsec_attention-fr-gated`

现代线性注意力后裔经 :numref:`chap_modern_rnn` 中教的两个升级解决内存容量：(1) 数据相关遗忘门（*Gated Linear Attention*，:cite:`Yang.Wang.Shen.ea.2024`，:numref:`sec_matrix-state`）与 (2) 纠错式增量更新（*DeltaNet*，:cite:`Schlag.Irie.Schmidhuber.2021,Yang.Wang.Zhang.ea.2024`，与 *Gated DeltaNet*，:cite:`Yang.Kautz.Hatamizadeh.2024`，:numref:`sec_deltanet`）。生产架构把这些循环层与周期性全 softmax 注意力层（通常每 4 到 8 层一个）组合，以保留精确关联召回 :cite:`Qwen.Team.2025,Kimi.Team.2025b,MiniMax.2025`（:numref:`sec_hybrids`）。

## 大模型中的电路

### 激活修补、叠加与解释

为超越零/均值消融（:numref:`subsec_head-ablation`），*激活
修补*把一次干净运行的激活代入一次被破坏的运行，以隔离因果通路
:cite:`Meng.Bau.Andonian.ea.2022,Wang.Variengien.Conmy.ea.2023`，
并通过 ACDC :cite:`Conmy.MavorParker.Lynch.ea.2023` 或一阶
*归因修补*
:cite:`Nanda.2023,Kramar.Lieberum.Shah.ea.2024,Zhang.Nanda.2024,Heimersheim.Nanda.2024` 自动化。
当特征数量超过残差流维度时（*叠加*，
:cite:`Elhage.Hume.Olsson.ea.2022`），*稀疏自编码器*与归因图把多语义方向
解耦为单语义特征
[（:numref:`sec_lm_interpretability`）]{.content-visible when-profile="staging"}
:cite:`Bricken.Templeton.Batson.ea.2023,Cunningham.Ewart.Riggs.ea.2024,Ameisen.Lindsey.Pearce.ea.2025`。这些干预工具也解决了
:citet:`Jain.Wallace.2019` 与
:citet:`Wiegreffe.Pinter.2019` 之间关于注意力权重是否构成
忠实解释的经典争论。

### 上下文学习作为算法

除归纳头复制外（:cite:`Olsson.Elhage.Nanda.ea.2022`），在上下文回归族上训练的 transformer 可在其前向传播中直接实现梯度下降、岭回归与最小二乘求解器 :cite:`Garg.Tsipras.Liang.ea.2022,Oswald.Niklasson.Randazzo.ea.2023,Akyurek.Schuurmans.Andreas.ea.2023`，尽管通用文本预训练在多大程度上诱发隐式梯度下降仍有争议 :cite:`Shen.Mishra.Khashabi.2024`。

## 推荐资源

* **可视化入门：** 3Blue1Brown 的 [*Attention in Transformers, Step-by-Step*](https://www.3blue1brown.com/lessons/attention)（2024）；Jay Alammar 的 [*The Illustrated Transformer*](https://jalammar.github.io/illustrated-transformer/)（2018）；Peter Bloem 的 [*Transformers from Scratch*](https://peterbloem.nl/blog/transformers)（2019）；Lilian Weng 的 [*The Transformer Family Version 2.0*](https://lilianweng.github.io/posts/2023-01-27-the-transformer-family-v2/)（2023）。
* **奠基与电路专著：** Elhage 等，[*A Mathematical Framework for Transformer Circuits*](https://transformer-circuits.pub/2021/framework/index.html)（2021）；Olsson 等，[*In-Context Learning and Induction Heads*](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html)（2022）；Weiss、Goldberg 与 Yahav，[*Thinking Like Transformers*](https://arxiv.org/abs/2106.06981)（2021）与 Sasha Rush 的配套 [*Transformer Puzzles*](https://github.com/srush/Transformer-Puzzles)。

[Discussions](https://d2l.discourse.group/t/36852)
