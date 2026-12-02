# 编码器、嵌入与检索
:label:`chap_lm_encoders`

上一章结束时，我们已能对一个已发布的语言模型
做不少事情：加载它，确认它在我们的机器上算出
与其作者在他们机器上相同的结果，向它提问，
并为它的分数给出误差条。但两个普通请求仍会让它败下阵来。问它本书古老的
`load_array` 辅助函数如何决定是否打乱数据，它便凭训练时
吸收的一切作答。我们将看到的答案流畅而
错误，尽管说出真相的那段话就在本书某处。再请它
按主题整理客服台的消息，每小时一万条，
而它对每条消息都要重读一遍已解出的示例。前一个
请求需要一种找到段落的方法。后一个需要一种从标签中
学一次、然后廉价打标签的模型。

这两个请求都能由把文本转化为向量的模型满足：含义相近的
文本在向量空间中彼此靠近。这一思想比神经网络还要古老。
20 世纪 50 年代的语言学家提出，一个词的含义由它周围的
伙伴决定，而 word2vec 让基于这一思想的向量得以廉价地从
数十亿词中学习。BERT 为每个词元计算一个向量，
以它两侧的词为依据，其上的一个小层把这些向量变成标签。
对比训练随后教会这样的*编码器*把问题放在
回答它的段落旁边。时至今日，搜索、过滤和打标签的日常工作中，
编码器仍承担着大量任务；而一旦找到了段落，
解码器便可从训练中从未见过的文档里作答。在这场变迁中，
一件老工具始终守住了阵地。搜索引擎的词索引，
只不过是清点问题与段落共享了哪些词，
却被证明是本书中最难击败的基线。

本章分三步推进。首先我们计算向量：词的向量来自
共现计数（:numref:`sec_lm_word_embeddings`）；上下文中词元的向量来自
一个预训练编码器，我们对它微调，并让它与一个经提示的解码器对垒
（:numref:`sec_lm_bert`）；整篇文本的向量则来自对比训练
（:numref:`sec_lm_text_embeddings`）。随后我们用词索引与向量索引
联手寻找段落，并追问近似索引为换取速度
舍弃了什么（:numref:`sec_lm_retrieval`）。最后我们把找到的内容交给生成器，
当答案出错时，我们追问是哪个环节
弄丢了它（:numref:`sec_lm_rag`, :numref:`sec_lm_rag_fixes`）。

从第三节起，每个实验都在同一个语料集上运行：即去掉
语言模型部分的本书，切成段落，并配上
我们已知其答案与来源段落的问题。这些问题由语言模型而非
人来起草与核查，:numref:`sec_lm_rag` 说明了
这样做会漏掉什么。`load_array` 问题就是其中之一。
我们将跟随它：从一次找不到其段落的搜索出发，
经过一个把该段落排在首位的检索器，
直到从该页面回答它的生成器。语料集、检索器与这些问题
在本部分的后面还会回来；例如，:numref:`chap_lm_agents` 的
智能体就用这个检索器检索本书，并自行决定何时这样做。

我们从已发布的编码器出发，不自行预训练；
:numref:`sec_transformer` 已在小尺度上展示了那是如何工作的。图像——
同样的对比方法可以把它与文本放进同一个空间——
不在讨论之列。

我们假设读者已掌握 :numref:`chap_transformers` 的 Transformer，以及
:numref:`chap_lm_pretrained` 的提示、评分与成对误差条。我们在一块
24 GB 显存的 GPU 上运行这些 notebook，为答案评分的裁判模型
用了两块，但没有任何 notebook 必须依赖 GPU。耗时的计算
只做过一次，其结果随本书发布。每个 notebook 会取回它们，
并把其中一小部分重算一遍作为校验；没有 GPU 时，它会走
更廉价的路径，减少样本或缩小搜索规模，并在输出中
说明自己走的是哪条。问题经付费 API 起草与核查，
生成器的答案与裁判的判定则耗费了数小时的 GPU 时间。
所有这些都只记录一次，因此 notebook 只回放它们，
而不调用任何 API。

```toc
:maxdepth: 2

word-embeddings
bert
text-embeddings
retrieval
rag
rag-failures
further-reading
```

## 资源与延伸阅读 {.unnumbered}

下面的资源配合本章各节使用，每个资源都标注了
它对应的节。它们都可以在网上免费获取。如果只读三份，
请读 Sentence Transformers 的训练概览、Faiss wiki，以及 Jason Liu
关于改进 RAG 系统的文章：三者合起来覆盖了嵌入器如何训练、
索引如何选择，以及如何决定下一步修什么。
有些方法建立在本章之上但并非本章所教，例如可学习的稀疏检索、
后期交互（late interaction），以及改进检索增强管线的种种手段，
它们收集在
:numref:`sec_lm_encoders_fr` 中。

**课程**

- [Stanford CS224N: Natural Language Processing with Deep Learning](https://web.stanford.edu/class/cs224n/) 以词向量及其首个作业开篇，即 :numref:`sec_lm_word_embeddings` 的内容。其预训练一讲覆盖 :numref:`sec_lm_bert` 的掩码词元编码器，其关于智能体、工具使用与检索增强生成的一讲则对应 :numref:`sec_lm_rag` 的系统。
- [Berkeley CS288](https://cal-cs288.github.io/sp26) 有关于文本分类（:numref:`sec_lm_bert` 的任务）、检索与 RAG，以及实验设计的课程，后者为 :numref:`sec_lm_rag_fixes` 的逐次单变量测量提供了框架。
- [CMU 11-711: Advanced Natural Language Processing](https://cmu-l3.github.io/anlp-spring2026) 有一讲专门讲检索与 RAG，其关于检索式语言模型的阅读材料扩展了 :numref:`sec_lm_retrieval` 与 :numref:`sec_lm_rag`。

**图解入门**

- Jay Alammar 的 [The Illustrated Word2vec](https://jalammar.github.io/illustrated-word2vec/) 画出了 skip-gram 的滑动窗口与负采样，是阅读 :numref:`sec_lm_word_embeddings` 时可并读的图解。
- 他的 [The Illustrated BERT](https://jalammar.github.io/illustrated-bert/) 画出了掩码词元编码器的输入布局与任务头，正如 :numref:`sec_lm_bert` 中所使用的那样。
- 由模型作者撰写的 [ModernBERT 公告](https://huggingface.co/blog/modernbert) 解释了 :numref:`sec_lm_bert` 所用编码器的设计，包括该节略去的两个选择：unpadding 与其注意力核。

**库及其文档**

- [Sentence Transformers 文档](https://sbert.net/)及其[训练概览](https://sbert.net/docs/sentence_transformer/training_overview.html)描述了 :numref:`sec_lm_text_embeddings` 用以核验其推导的库，包括该节中的对比损失、Matryoshka 训练与量化向量。
- [Faiss wiki](https://github.com/facebookresearch/faiss/wiki) 解释了 :numref:`sec_lm_retrieval` 中的倒排文件、乘积量化器与图，如何为它们的组合命名，以及如何为一个给定规模的语料集选择组合。
- [Pyserini](https://github.com/castorini/pyserini) 提供了 BM25 及其他可复现设置的词索引基线；[BEIR](https://github.com/beir-cellar/beir) 在多种类型的语料集上评测检索器，这正是 :numref:`sec_lm_retrieval` 中那条警示的依据——在一个语料集上训练的稠密检索器，在另一个语料集上可能落到 BM25 之下。

**构建检索增强系统**

- Jason Liu 的 [Systematically Improving Your RAG](https://jxnl.co/writing/2024/05/22/systematically-improving-your-rag/) 与 Eugene Yan 的 [Patterns for Building LLM-based Systems and Products](https://eugeneyan.com/writing/llm-patterns/) 把管线中的检索与生成分开并分别测量，这正是 :numref:`sec_lm_rag` 与 :numref:`sec_lm_rag_fixes` 在本书上所做的分解。
- Hugging Face cookbook 的 [Advanced RAG](https://huggingface.co/learn/cookbook/advanced_rag) 在一个 notebook 中构建完整管线，可与 :numref:`sec_lm_rag` 的管线并排逐环节对比。

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §19]{.kicker}

编码器、嵌入与检索<br>
**词向量 · 预训练编码器 · 文本嵌入 · 稀疏、稠密与近似检索 · 检索增强生成**
:::
:::

::: {.slide title="寻找段落与标注消息流是编码器的工作"}
[问题]{.kicker}

| 请求 | 经提示的解码器 |
|---|---|
| 本书的 `load_array` 如何决定是否打乱数据？ | 没有本书时，Qwen3.5-9B 编造出一个 `shuffle` 参数；而答案只是 5,324 个段落中的一段 |
| 每小时标注 10,000 条客服消息 | 对每条消息都重读它的 8 个已解示例：每条约 1,500 个词元，而微调后的编码器只需 40 个 |

::: {.d2l-note}
两个任务都需要把相关文本放得彼此靠近的向量：每段
一个用于检索的段落向量，每个词元一个供小型标注头使用的向量。
:::
:::

::: {.slide title="学完本章你将能够"}
[目标]{.kicker}

- 说出词向量分解了文本的哪个统计量，并加以验证；
- 为句子、句对与标签微调编码器，并说明它何时
  胜过提示；
- 以对比方式训练文本嵌入器，并解释为何原始池化向量
  检索效果不佳；
- 构建 BM25 与稠密检索，融合二者的排序并重排；
- 依据召回率、延迟与字节数选择近似索引；
- 逐环节测量检索增强生成器，并定位其
  失败之处。

**运行示例：**本书、5,324 个段落，以及 220 个来源已知、由模型
起草并核查的问题；`load_array` 问题将
贯穿各份幻灯片。

**核心思想：**把文本转化为让相关文本彼此靠近的向量，
然后快速找到那些相近的。
:::

::: {.slide title="三个乐章：向量、寻找、用其所寻"}
[章节地图]{.kicker}

| 乐章 | 节 | 问题 |
|---|---|---|
| 向量 | 词嵌入 | 词向量分解哪个统计量？ |
| | 预训练编码器 | 微调后的编码器何时胜过提示？ |
| | 来自对比训练的文本嵌入 | 为什么池化状态未经训练便难以用于检索？ |
| 寻找 | 稀疏、稠密与近似检索 | 向量必须胜过什么底线？索引用什么换取速度？ |
| 用其所寻 | 检索增强生成 | 系统的每个环节如何测量？ |
| | RAG 的失败与修复 | 每个错误答案丢在哪个环节？事先选定的修复有用吗？ |

- **用到：**Transformer；提示、评分与误差条。
- **略去：**预训练编码器、自主搜索的智能体、图像。
:::
