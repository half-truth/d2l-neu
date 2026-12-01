# 解码与生成
:label:`sec_decoding`

本章到目前为止，我们严格按语言模型给下一个 token 赋予概率的水平来评判它。然而要
*生成*文本，模型还必须在每一步从其预测分布中选出一个具体 token——而这个决定的重
要性远超想象，因为不同的选择规则会让同一个模型生成截然不同的文章。在
:numref:`sec_rnn-scratch` 中我们看到最简单的规则不够用：每步贪心地挑选单个最可能
的 token，会迅速把生成器困进重复循环。那么，我们该如何把下一 token 分布变成流畅的
文本？

把一串下一 token 分布转换成输出 token 的算法称为*解码*（decoding）
:cite:`Graves.2013,Holtzman.Buys.Du.ea.2020`，解码策略分为两大族。*最大化*算法搜
索在模型下具有高联合概率的输出序列，而*采样*算法在重塑或裁剪分布中不可靠的尾部之
后随机抽取每个 token。下面我们依次开发并比较这两族方法。关键在于，每条解码规则都
只通过下一 token 分布与语言模型交互，因此我们在此构建的算法可原封不动地用于任何
自回归语言模型——无论是 RNN、状态空间模型还是 Transformer。

```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

```{.python .input #decoding-decoding-and-generation}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #decoding-decoding-and-generation}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #decoding-decoding-and-generation}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #decoding-decoding-and-generation}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 解码问题

训练好的语言模型给出下一 token 条件分布：给定任意前缀
$x_{<t} = x_1, \ldots, x_{t-1}$，它输出 $P(x_t \mid x_{<t})$，而由概率的链式法
则（:numref:`sec_sequence`），这些条件分布通过
$P(x_1, \ldots, x_T) = \prod_{t=1}^{T} P(x_t \mid x_{<t})$ 确定任何完整序列的联
合概率。

解码提出的是反问题：给定这些条件分布，我们应当输出哪条序列？乍看之下，寻找*最可
能*的序列似乎是显然的目标，然而精确最大化完全不可行。在词表 $\mathcal{V}$ 与地平
线 $T$ 上，有 $|\mathcal{V}|^T$ 种可能的延续——对我们 1,027 token 的词表与 50 token
的延续而言就是 $1027^{50} > 10^{150}$ 个候选，远超我们所能枚举的范围。因此每个实
用的解码器都只能探索搜索树的极小一片，在每一步决定保留哪些前缀。

即便精确搜索可行，单一最高概率序列也常常*不是*我们想要的。当任务只容许一小段正
确输出时（例如语音转写或技术句子的翻译），寻找高概率序列效果很好。相反，当许多
延续同样合理时——例如对话或创意写作——每个单独延续必然只承载极小的概率质量，因为
一个校准良好的模型会把概率分散到许多合理的轨迹上。强迫模型挑选唯一最可能的路径会
破坏这种天然的多样性，而采样则通过直接从学到的分布中抽取来保留它。

:numref:`fig_decoding-taskmap` 沿这条分界线组织了各种解码策略。最大化方法（贪心解
码与束搜索）仍是输出受限、有效答案很少的任务的标准选择，而辅以温度缩放或截断的采
样方法则是开放式生成的默认选择。

![两族解码规则。搜索高概率序列适合可接受输出很少的任务；采样在开放式生成中保留多样性。](../img/mdl-rnn-decoding-taskmap.svg)
:label:`fig_decoding-taskmap`

### 用于解码的模型

我们的实验使用 :numref:`sec_rnn-concise` 中的简洁 RNN 语言模型：512 维嵌入、128 个隐藏单元、嵌入与隐状态上都加 dropout，以及覆盖《时间机器》1,027 个 BPE token 的输出层。我们先加载 `d2l.TimeMachine` 的 32 token 训练与验证窗口。

```{.python .input #decoding-a-model-to-decode-from-1}
data = d2l.TimeMachine(batch_size=1024, num_steps=32)
```

接下来，我们以 $d = 512$、$h = 128$、dropout 与学习率 `lr=4` 构造简洁循环单元 `d2l.RNN` 与语言模型 `d2l.RNNLM`。

```{.python .input #decoding-a-model-to-decode-from-2}
%%tab pytorch, mxnet, jax
rnn = d2l.RNN(num_inputs=512, num_hiddens=128)
model = d2l.RNNLM(rnn, vocab_size=len(data.vocab), lr=4, dropout=0.5,
                  emb_dropout=0.1)
```

```{.python .input #decoding-a-model-to-decode-from-2}
%%tab tensorflow
with d2l.try_gpu():
    rnn = d2l.RNN(num_inputs=512, num_hiddens=128)
    model = d2l.RNNLM(rnn, vocab_size=len(data.vocab), lr=4, dropout=0.5,
                      emb_dropout=0.1)
```

以 `gradient_clip_val=1` 的梯度裁剪把 `model` 训练 10 个 epoch，即可在《时间机器》上复现接近 60 的验证困惑度。

```{.python .input #decoding-a-model-to-decode-from-3}
trainer = d2l.Trainer(max_epochs=10, gradient_clip_val=1, num_gpus=1)
trainer.fit(model, data)
print(f'validation perplexity {math.exp(trainer.history["val_loss"][-1]):.1f}')
```

本节每个解码算法都通过单一、与模型无关的接口 `step_fn(ids)` 访问语言模型：它接收迄今的前缀 token id，返回下一个 token logit 的 1 维 NumPy 向量。返回纯 NumPy 数组让我们只需写一遍解码器就能覆盖四个框架；而有意省略显式隐状态：任何自回归模型——循环的还是 Transformer——都符合这个签名。

```{.python .input #decoding-a-model-to-decode-from-4}
%%tab mxnet
def seq_logits(ids):  # Token ids in, NumPy logits at every position out
    return d2l.numpy(model(d2l.tensor([ids], ctx=d2l.try_gpu())))[0]

def step_fn(ids):  # Token ids in, NumPy logits for the next token out
    return seq_logits(ids)[-1]
```

```{.python .input #decoding-a-model-to-decode-from-4}
%%tab pytorch
model.eval()  # Dropout off

def seq_logits(ids):  # Token ids in, NumPy logits at every position out
    with torch.inference_mode():
        logits = model(d2l.tensor([ids], device=d2l.try_gpu()))
    return d2l.numpy(logits)[0]

def step_fn(ids):  # Token ids in, NumPy logits for the next token out
    return seq_logits(ids)[-1]
```

```{.python .input #decoding-a-model-to-decode-from-4}
%%tab tensorflow
forward = tf.function(lambda X: model(X, training=False), jit_compile=True)

def seq_logits(ids):  # Token ids in, NumPy logits at every position out
    padded = ids + [0] * (-len(ids) % 32)  # Few distinct lengths to compile
    logits = forward(tf.constant([padded], dtype=tf.int32))
    return d2l.numpy(logits)[0, :len(ids)]

def step_fn(ids):  # Token ids in, NumPy logits for the next token out
    return seq_logits(ids)[-1]
```

```{.python .input #decoding-a-model-to-decode-from-4}
%%tab jax
@nnx.jit
def forward(model, X):
    return model(X)

model_eval = nnx.view(model, deterministic=True, raise_if_not_found=False)

def seq_logits(ids):  # Token ids in, NumPy logits at every position out
    padded = ids + [0] * (-len(ids) % 32)  # Few distinct lengths to compile
    logits = forward(model_eval, d2l.tensor([padded]))  # Dropout off
    return d2l.numpy(logits)[0, :len(ids)]

def step_fn(ids):  # Token ids in, NumPy logits for the next token out
    return seq_logits(ids)[-1]
```

:begin_tab:`tensorflow`
带 `jit_compile=True` 的 `tf.function` 会用 XLA 为每种输入形状编译一次前向传播，因此我们把每个前缀补零到 32 个 token 的倍数，只需编译少数几种形状。网络从左到右读取序列，所以补零不会改变最后一个真实位置（也是我们读取的那个位置）的 logit。
:end_tab:

:begin_tab:`jax`
`nnx.jit` 为每种输入形状编译一次前向传播，因此我们把每个前缀补零到 32 个 token 的倍数，只需编译少数几种形状。网络从左到右读取序列，所以补零不会改变最后一个真实位置（也是我们读取的那个位置）的 logit。
:end_tab:

代价是效率：每次调用都要在整个前缀上重新评估网络，只为取出一个 logit 向量。对 RNN 而言这份额外工作是能避免的，我们在本节末尾再回到它的计算代价。

## 贪心解码

最简单的解码器在每一步都锁定条件概率最高的单个 token：

$$x_t = \operatorname*{argmax}_{x \in \mathcal{V}} P(x \mid x_{<t}).$$

给前缀打分，取 argmax，追加它，重复。贪心解码对每个生成的 token 只需一次模型评估，并且完全确定——同样的前缀总是给出完全相同的续写。下面的辅助函数 `show` 把 token id 解码为带引号的字符串，把换行显示为 `\n`，并把任何不可打印字节替换为 `U+FFFD`。

```{.python .input #decoding-greedy-decoding}
def show(ids):  # Decoded text as a literal; control characters -> U+FFFD
    text = data.tokenizer.decode(ids)
    return repr(''.join(c if c.isprintable() or c == '\n' else '\ufffd'
                        for c in text))

def decode_greedy(text, num_tokens=50):
    ids = data.tokenizer.encode(text)
    for _ in range(num_tokens):
        ids.append(int(step_fn(ids).argmax()))
    return ids

for text in ('The Time Traveller', 'It seemed to me that'):
    d2l.print_wrapped(show(decode_greedy(text)))
```

正如 :numref:`sec_rnn-scratch` 中那样，两段续写都很快坍缩成重复循环。贪心解码内建两个结构性弱点。第一个是*短视*：把局部最优的选择串起来，并不必然得到全局最优序列。设想模型给第一个 token 的概率是 $P(A) = 0.5$、$P(B) = 0.4$，$A$ 之后第二步不确定（最优延续概率 $0.3$），而 $B$ 之后第二步高度自信（最优概率 $0.9$）。贪心解码立刻锁定 $A$，最终联合概率为 $0.5 \times 0.3 = 0.15$，错过了从 $B$ 开始、概率更高的 $0.4 \times 0.9 = 0.36$ 序列（:numref:`fig_greedy-myopia`）。

![两步例子中贪心解码的短视。贪心解码选择概率更高的第一个 token $A$，最终序列 $AC$ 的联合概率为 $0.5 \times 0.3 = 0.15$。它从未探索的经过 $B$ 的路径达到 $0.4 \times 0.9 = 0.36$。](../img/mdl-rnn-greedy-myopia.svg)
:label:`fig_greedy-myopia`

第二个弱点是重复本身。由于贪心解码每步都把自己的确定性 argmax 喂回递推，下一个隐状态是当前状态的确定性函数；一旦轨迹落入吸引环，就没有任何随机性把它踢出去。这也不只是我们小 RNN 的怪癖：:citet:`Holtzman.Buys.Du.ea.2020` 在大一千倍的语言模型中展示了完全相同的*神经文本退化*，表明在开放式文本上做似然最大化总是一致地产生重复、平淡、明显不像人类写作的文章。

## 束搜索
:label:`sec_beam-search`

贪心解码立刻锁定单一路径，穷举搜索保留所有可能路径，而*束搜索*在两者之间取一个
由单一超参数——*束宽* $w$——控制的中间地带。每一步，束搜索让得分最高的 $w$ 个前缀
保持存活。从最可能的 $w$ 个起始 token 出发，之后每步把每个存活前缀在词表上扩展，
按累积对数概率为全部 $w \cdot |\mathcal{V}|$ 个候选扩展打分，再剪回得分最高的 $w$ 条
序列。取 $w = 1$ 即恢复贪心解码；让 $w$ 大到任何候选都不会被剪掉，即恢复穷举搜索。

![束宽为 2、词表五个 token 的束搜索。每一步都把每个存活前缀在整个词表上扩展，只保留得分最高的两个前缀；此处存活者依次是 $A$ 与 $C$、$AB$ 与 $CE$、$ABD$ 与 $CED$。](../img/mdl-rnn-beam-tree.svg)
:label:`fig_beam-search`

:numref:`fig_beam-search` 展示了 $w = 2$、词表 $\mathcal{V} = \{A, B, C, D, E\}$、跨三
步的束搜索（记号中省略了共享的提示）。设 $A$ 与 $C$ 是最可能的两个首 token。第 2
步我们为全部十个扩展 $x' \in \mathcal{V}$ 打分，

$$
\begin{aligned}
P(A, x') &= P(A)\, P(x' \mid A),\\
P(C, x') &= P(C)\, P(x' \mid C),
\end{aligned}
$$

并保留前两个，设为 $AB$ 与 $CE$，在第 3 步重复同样的扩展以保留 $ABD$ 与 $CED$。
束搜索不评估全部 $5^3 = 125$ 条序列，只评估 $5 + 10 + 10 = 25$ 条。一般而言，生成
$T$ 个 token 的代价为 $O(w |\mathcal{V}| T)$——只是贪心解码的 $w$ 倍，比穷举搜索少
指数级。

当序列被允许通过发出序列结束 token 而提前终止时，比较不同长度的候选就需要一个长度
修正。由于每个 token 的对数概率都非正，原始累积对数概率会随序列增长而单调下降，从
而不公平地偏向短假设。标准补救是*长度归一化*
:cite:`Wu.Schuster.Chen.ea.2016`：对给长度为 $t_0$ 的前缀追加 $T$ 个 token 的候选，
按下式打分

$$\frac{1}{T^\beta} \sum_{t=t_0+1}^{t_0+T} \log P(x_t \mid x_{<t}),$$
:eqlabel:`eq_beam-search-score`

其中指数 $\beta$（通常约 $0.75$）在未归一化的对数概率（$\beta = 0$）与每 token 平均
对数概率（$\beta = 1$）之间插值；下面的代码沿用
:citet:`Wu.Schuster.Chen.ea.2016` 的命名，把这个参数叫 `alpha`。

下面的 `beam_search` 实现把已完成的假设（以 `eos_id` 结尾的）原样向前携带，只扩展
活跃的束。注意一个干净的优化：因为整体的前 $w$ 个候选至多包含任一前缀的 $w$ 个扩展，
我们只需从每个活跃束中取前 $w$ 个下一 token，而不必对全部 $|\mathcal{V}|$ 个扩展排
序。

```{.python .input #decoding-beam-search-1}
def beam_search(step_fn, prefix, num_tokens, beam_size=4,  #@save
                alpha=0.75, eos_id=None):
    """Length-normalized beam search (score = log P / len^alpha).
    Returns candidates sorted best-first; [0][1] is the argmax sequence."""
    def log_softmax(logits):
        logits = [float(l) for l in logits]
        m = max(logits)
        lse = m + math.log(sum(math.exp(l - m) for l in logits))
        return [l - lse for l in logits]
    score = lambda logp, ids: logp / max(1, len(ids) - len(prefix))**alpha
    beams = [(0.0, list(prefix), False)]  # (log-prob, sequence, finished)
    for _ in range(num_tokens):
        if all(done for _, _, done in beams):
            break
        candidates = [b for b in beams if b[2]]  # Finished pass through
        for logp, ids, _ in (b for b in beams if not b[2]):
            logprobs = log_softmax(step_fn(ids))
            best = sorted(range(len(logprobs)),
                          key=lambda i: -logprobs[i])[:beam_size]
            candidates += [(logp + logprobs[i], ids + [i], i == eos_id)
                           for i in best]
        beams = sorted(candidates, key=lambda b: score(b[0], b[1]),
                       reverse=True)[:beam_size]
    return sorted([(score(logp, ids), ids) for logp, ids, _ in beams],
                  reverse=True)
```

让我们用 $w = 1$（复现贪心解码）与 $w = 4$ 解码同样的两个提示，并打印 :eqref:`eq_beam-search-score` 中第一名假设的长度归一化得分。由于我们的语料没有序列结束 token，所有候选都到达长度 30，常数分母 $30^{0.75} \approx 12.8$ 不改变它们的相对排序。

```{.python .input #decoding-beam-search-2}
for text in ('The Time Traveller', 'It seemed to me that'):
    prefix = data.tokenizer.encode(text)
    for w in (1, 4):
        score, ids = beam_search(step_fn, prefix, 30, beam_size=w)[0]
        d2l.print_wrapped(f'w={w}, score {score:.2f}: {show(ids)}')
```

扩大束通常能发现比贪心解码概率更高的续写——但并不保证，因为近似剪枝仍可能丢掉一个
本会在后面见效的前缀。然而概率更高并不自动等于*更好的*文章：在开放式生成中，大语
言模型里的束搜索产生的文本明显比人类写作更重复 :cite:`Holtzman.Buys.Du.ea.2020`，
这一对比我们马上量化。相反，在语音识别与机器翻译这类约束很紧的任务上，宽度适中
（通常 4 到 10）的束搜索仍是标准解码器
:cite:`Sutskever.Vinyals.Le.2014,Wu.Schuster.Chen.ea.2016`。

## 采样

如果模型已学到合理的续写分布，那么最大化最自然的替代就是直接的*祖先采样*：抽取
$x_t \sim P(x_t \mid x_{<t})$，追加它，重复。采样恢复了最大化所压制的丰富多样性，
但朴素采样会直接撞上一个尾部问题。因为 softmax 给词表中每个条目都赋予非零概率
（这里是几千个 token，现代 LLM 则超过十万个），成千上万个不合理 token 的微小概率在
每一步加总起来就是相当可观的一团质量。因此纯采样经常会抽到一个极其离谱的 token，
而把它喂回作为上下文又会带偏后面整段文字——正是 :numref:`sec_sequence` 中讨论的推
演误差复合。:citet:`Holtzman.Buys.Du.ea.2020` 称之为*不可靠的尾部*：语言模型的概率
在分布头部附近校准良好，越往尾部越嘈杂。实用的补救是在采样之前重塑或截断分布，四
种广泛使用的控制手段以不同方式做到这一点。

**温度缩放**（temperature scaling）在 softmax 之前把每个 logit $o_x$ 除以一个正常
数 $\tau > 0$：

$$P_\tau(x \mid x_{<t}) = \frac{\exp(o_x / \tau)}{\sum_{x' \in \mathcal{V}} \exp(o_{x'} / \tau)} \propto P(x \mid x_{<t})^{1/\tau}.$$
:eqlabel:`eq_temperature`

把 $\tau$ 降到 1 以下会锐化分布（$\tau \to 0$ 时收敛到贪心解码），而把 $\tau$ 提到 1
以上则向均匀分布压平。然而由于温度是均匀地重新缩放整个分布，它是一件钝器：把
softmax 冷却到足以压制不可靠尾部时，同时也会压塌合理头部 token 之间的正当多样性。

**Top-$k$ 采样**按名次截断，只保留最可能的 $k$ 个 token，重新归一化并采样
:cite:`Fan.Lewis.Dauphin.2018,Radford.Wu.Child.ea.2019`。**Top-$p$**（又称*核*）采
样则按累积概率质量截断，保留概率之和至少为 $p$（常用 $p = 0.9$）的最小头部
:cite:`Holtzman.Buys.Du.ea.2020`。这个区别很重要，因为模型的熵在 token 之间剧烈波
动：当下一个词几乎确定时，固定的 $k = 20$ 会放进十九个糟糕候选；而当几十个词同样
自然时，$k = 20$ 又可能裁掉真正的多样性。Top-$p$ 动态自适应，在尖锐分布上收缩候选
集、在平坦分布上放宽，不过当单个头部 token 概率超过 $p$ 时它仍可能表现得过于贪心
（例如 $p = 0.9$ 而最高 token 概率 $0.95$，会把一个扎实的次优候选排除在外）。

**Min-$p$ 采样**把阈值设为相对模型最高概率 :cite:`Nguyen.Baker.Neo.ea.2025`，保留所
有概率至少为最可能 token 的 $p_{\min}$ 倍（例如 $p_{\min} = 0.05$）的 token。当模型
自信时，截断线自动抬高，只接纳强劲竞争者；当模型不确定时，截断线降低，允许更广的
探索。:citet:`Nguyen.Baker.Neo.ea.2025` 表明，在较高的温度下，这个相对阈值比
top-$p$ 退化得平缓得多——绝对质量阈值会扫进压平后的尾部一大片。

### 统一的采样器

由于温度、top-$k$、top-$p$ 与 min-$p$ 都作用于完全相同的下一 token 分布，一个紧凑
函数就能处理所有组合。下面 `sample_next` 在 `temperature == 0` 时返回贪心 argmax，
否则按 :eqref:`eq_temperature` 形成 $P_\tau$，把 token 按概率降序排序，算出每个生效
截断允许的前缀长度，取最紧的界，重新归一化，并用 NumPy 随机生成器 `rng` 抽取一个
token。

```{.python .input #decoding-a-unified-sampler-1}
def sample_next(logits, temperature=1.0, k=None, p=None, min_p=None,
                rng=None):
    """Draw a token id from 1-D NumPy logits; temperature 0 is greedy.
    Top-k, top-p, and min-p truncate the temperature-scaled distribution."""
    logits = np.asarray(logits, dtype=np.float64)
    if temperature == 0:
        return int(logits.argmax())
    probs = np.exp((logits - logits.max()) / temperature)
    order = np.argsort(-probs)               # token ids, most probable first
    probs = probs[order] / probs.sum()
    keep = len(probs)
    if k is not None:                        # top-k: a fixed count
        keep = min(keep, k)
    if p is not None:                        # top-p: smallest head of mass p
        keep = min(keep, int(np.searchsorted(probs.cumsum(), p)) + 1)
    if min_p is not None:                    # min-p: a fraction of the top
        keep = min(keep, int((probs >= min_p * probs[0]).sum()))
    rng = np.random.default_rng() if rng is None else rng
    return int(order[rng.choice(keep, p=probs[:keep] / probs[:keep].sum())])
```

包装函数 `generate` 把自回归解码循环打包起来：调用 `step_fn`，用 `sample_next` 抽取下一个 token（转发任何策略关键字参数），追加它，并在发出 `eos_id` 时提前终止。由于《时间机器》的开放式文章没有序列结束 token，我们的例子生成固定数量的 token。

```{.python .input #decoding-a-unified-sampler-2}
def generate(step_fn, prefix, num_tokens, eos_id=None, **strategy):
    """Extend prefix by up to num_tokens ids, each chosen by sample_next
    from step_fn(ids), the next-token logits; stop early at eos_id."""
    ids = list(prefix)
    for _ in range(num_tokens):
        ids.append(sample_next(step_fn(ids), **strategy))
        if eos_id is not None and ids[-1] == eos_id:
            break
    return ids
```

一个概率为 $0.45, 0.25, 0.15, 0.10, 0.05$ 的五 token 玩具分布可以让我们直接验证每个截断：$k = 2$ 的 top-$k$ 只保留 token 0 与 1；$p = 0.8$ 的 top-$p$ 保留 token 0、1、2（累积质量为 $0.85$）；$p_{\min} = 0.5$ 的 min-$p$ 保留概率至少为 $0.5 \times 0.45 = 0.225$ 的 token，同样是 0 与 1。每种规则下抽 1,000 个样本即可确认其确切的支撑集。

```{.python .input #decoding-a-unified-sampler-3}
logits = np.log([0.45, 0.25, 0.15, 0.10, 0.05])
print('greedy:', sample_next(logits, temperature=0))
for cutoff in (dict(k=2), dict(p=0.8), dict(min_p=0.5)):
    drawn = {sample_next(logits, **cutoff) for _ in range(1000)}
    print(cutoff, 'tokens drawn:', sorted(drawn))
```

正如所料，每条规则都严格从其存活支撑集中采样：top-$k$ 与 min-$p$ 为 token 0 与 1，top-$p$ 为 token 0 到 2。

### 训练好的模型上的截断

为了看清这三条规则在真实语言模型上的行为，让我们把 RNN 在 `"The Time Traveller"` 之后排序好的下一 token 分布画在对数--对数坐标上。这样看，每种截断规则都有干净的几何解释：top-$k$ 无论曲线形状如何都在名次 $k$ 处画一条固定的竖线；top-$p$ 在累积概率质量达到 $p$ 的那个名次处画竖线；min-$p$ 在最高概率的 $p_{\min}$ 倍处画一条*水平*线，随模型的置信度上下移动。竖线右侧（或水平线之下）的一切都被剪掉。

```{.python .input #decoding-one-distribution-three-cutoffs-1}
def next_probs(text):  # Next-token probabilities after text, sorted
    logits = step_fn(data.tokenizer.encode(text))
    probs = np.exp(logits - logits.max())
    return np.sort(probs / probs.sum())[::-1]

def cutoffs(probs, p=0.9, min_p=0.05):  # Tokens kept by top-p and min-p
    return (int(np.searchsorted(probs.cumsum(), p)) + 1,
            int((probs >= min_p * probs[0]).sum()))

probs = next_probs('The Time Traveller')
n_p, n_m = cutoffs(probs)
lo, hi = probs[-1], probs[0]
d2l.plot([np.arange(1, len(probs) + 1), [20, 20], [n_p, n_p],
          [1, len(probs)]], [probs, [lo, hi], [lo, hi], [0.05 * hi] * 2],
         xlabel='token rank', ylabel='probability', xscale='log',
         yscale='log', figsize=(5.5, 3),
         legend=['model', 'top-k, k=20', f'top-p=0.9: keep {n_p}',
                 f'min-p=0.05: keep {n_m}'])
```

在��数--对数坐标上，排序后的概率从名次 1 处的 $0.1$ 到 $0.25$ 之间稳步下降，到名次 100 附近约为 $10^{-3}$，随后在剩下的几百个 token 上更陡地下坠——这正是截断要移除的广袤低概率尾部。为了观察每条规则如何自适应地响应模型置信度，我们把 `"The Time Traveller"` 与更短的前缀 `"The Time"` 作比较：后者在小说中的 13 次出现里有 11 次后面跟着 `" Traveller"`，因此给出一个极其尖锐的分布。

```{.python .input #decoding-one-distribution-three-cutoffs-2}
for text in ('The Time Traveller', 'The Time'):
    probs = next_probs(text)
    n_p, n_m = cutoffs(probs)
    print(f'{text!r}: top probability {probs[0]:.2f}; kept: top-k 20, '
          f'top-p {n_p}, min-p {n_m}')
```

top-$k$ 无论上下文如何都僵化地保留 20 个 token，而两条自适应规则在模型自信时都急剧收缩：在 `"The Time"` 之后（最高 token 占主导），两者都激进剪枝，min-$p$ 只保留寥寥几个候选。然而在 `"The Time Traveller"` 之后模型不确定时，两者就分道扬镳了：top-$p$ 必须深探尾部才能累积到 90% 的质量——放进远超一百个 token，其中多数单个低于 1%——而 min-$p$ 只锚定在领先候选上，保留至多几十个处于最高概率二十倍以内的 token。

### 同一前缀下的策略比较

让我们检视各策略实际产生的续写，先从 $\tau = 0.5$、$1.0$、$2.0$ 的纯温度缩放开始。

```{.python .input #decoding-the-same-prefix-under-every-strategy-1}
prefix = data.tokenizer.encode('The Time Traveller')
for tau in (0.5, 1.0, 2.0):
    out = generate(step_fn, prefix, 50, temperature=tau)
    d2l.print_wrapped(f'tau={tau}: {show(out)}')
```

在 $\tau = 0.5$ 时，采样器保守地贴近高概率 token；在 $\tau = 1.0$ 时，输出明显更多样，偶尔滑入乱码词；而在 $\tau = 2.0$ 时，被压平的分布让尾部 token 淹没整段文本，脱离英语，甚至吐出无法构成合法 UTF-8 字符的字节序列。接下来，我们在同一提示上按各自的标准设置正面比较主要解码策略。

```{.python .input #decoding-the-same-prefix-under-every-strategy-2}
strategies = {'greedy': dict(temperature=0), 'tau=1': dict(),
              'top-k=20': dict(k=20), 'top-p=0.9': dict(p=0.9),
              'min-p=0.05': dict(min_p=0.05)}
for name, strategy in strategies.items():
    out = generate(step_fn, prefix, 50, **strategy)
    d2l.print_wrapped(f'{name:>10}: {show(out)}')
```

当然，一个只在一部中篇小说上训练的小型单层 RNN 在任何解码器下都无法产出完美的文章，而每条规则只取一个样本也是嘈杂的证据。即便如此，定性对比依然鲜明：贪心解码是确定性的，会落入重复循环，而每个采样器在每次调用中都产出新鲜、不循环的文本。实践中，把适中的温度与 top-$p$ 或 min-$p$ 截断结合，能很好地平衡流畅与多样，是开放式生成的默认做法。

## 评估与代价

### 生成文本的质量
:label:`subsec_evaluating-generated-text`

除了用肉眼端详个别段落，我们该如何系统地比较解码策略？困惑度回答不了这个问题：困惑度评估的是*模型*在留出的人类文本上的表现，而非某条具体的解码规则；而用样本自身在模型下的似然来打分，会循环论证地把最大化封为赢家——尽管采样是刻意用峰值似然换取多样性。

不过自动诊断仍能定位具体的失效模式。为了量化重复，我们使用 *distinct-3*——生成续写中不同 3-gram 与全部 3-gram 之比；当没有任何三 token 片段重复时它等于 1，当文本锁进循环时它趋近 0。下面我们从 20 个随机的六 token 验证前缀出发，在贪心解码、束搜索（$w = 4$）与各采样器下各生成 100 token 的续写，报告模型下的平均每 token 对数概率与平均 distinct-3。

```{.python .input #decoding-evaluating-generated-text}
def log_prob(ids, start):  # Mean log-probability of ids[start:] in one pass
    logits = seq_logits(ids[:-1])[start - 1:]
    lse = logits.max(1) + np.log(np.exp(logits - logits.max(1, keepdims=True)).sum(1))
    return float(np.mean(logits[np.arange(len(logits)), ids[start:]] - lse))

def distinct(ids, n=3):  # Fraction of distinct n-grams in ids
    grams = [tuple(ids[i:i + n]) for i in range(len(ids) - n + 1)]
    return len(set(grams)) / len(grams)

val = d2l.numpy(data.X[data.num_train:data.num_train + data.num_val])
rows = np.random.default_rng().choice(len(val), 20, replace=False)
prefixes = [[int(i) for i in val[r, :6]] for r in rows]
decoders = {
    'greedy': lambda pre: generate(step_fn, pre, 100, temperature=0),
    'beam, w=4': lambda pre: beam_search(step_fn, pre, 100, beam_size=4)[0][1],
    'tau=1': lambda pre: generate(step_fn, pre, 100),
    'top-k=20': lambda pre: generate(step_fn, pre, 100, k=20),
    'top-p=0.9': lambda pre: generate(step_fn, pre, 100, p=0.9),
    'min-p=0.05': lambda pre: generate(step_fn, pre, 100, min_p=0.05)}
for name, decode in decoders.items():
    outs = [decode(pre) for pre in prefixes]
    print(f'{name:>10}: log-prob per token '
          f'{np.mean([log_prob(o, 6) for o in outs]):.2f}, distinct-3 '
          f'{np.mean([distinct(o[6:]) for o in outs]):.2f}')
```

这两个指标干净地朝相反方向拉扯。两种最大化策略的每 token 对数概率都明显高于任何采样器（束搜索通常略胜贪心解码），然而它们的 distinct-3 分数骤降，因为它们重复了大部分的 3-gram。四个采样器的 distinct-3 都接近 1，在小尺度上复现了 :citet:`Holtzman.Buys.Du.ea.2020` 记录的似然与多样性权衡。

在采样家族内部，多样性在四条规则上几乎都已饱和，而每 token 对数概率却把它们干净地分开。纯祖先采样（$\tau = 1$）的平均对数概率最低（约每 token $-4$ nats），而三个截断采样器都在不牺牲 distinct-3 的情况下显著提高似然。与我们之前的截断计数一致，top-$p$（$0.9$）最接近纯采样，因为它保留的支撑集最宽；而 top-$k$（$20$）与 min-$p$（$0.05$）剪得更激进，把每 token 对数概率提升大约整整一个 nat——直接证明尾部截断正如预期地起作用。

像 distinct-3 这样的自动指标对捕捉具体失效模式很有价值，但它们无法度量连贯性、事实性或风格。归根到底，开放式文本生成由人类读者（或校准过的代理评估器）来评判，而有真值参考的受约束任务（例如翻译）可以对照参考输出度量。简言之，困惑度指引*模型*选择，而人类偏好——或任务特定基准——指引*解码器*选择。

### 生成的代价
:label:`subsec_cost-of-generation`

由于我们让 `step_fn` 保持无状态，以便它能包住任何自回归模型，每生成一个新 token 都要在整个前缀上重跑 RNN，使 $T$ 个 token 的续写花费 $O(T^2)$ 次单元更新。自回归生成还天然是*串行*的：不同于教师强迫训练中各位置都事先已知，token $t + 1$ 要等 token $t$ 选定之后才能打分。这个串行依赖是根本性的，但二次方重算对 RNN 而言完全没有必要：因为隐状态已经概括了前缀，逐步携带该状态（如 :numref:`sec_rnn-scratch` 中 `predict` 所做）能把代价降到每个 token 恰好一次单元更新，与序列长度无关。没有循环状态的模型则通过缓存它为每个过去 token 算过的东西来避免同样的重算，代价是内存随前缀长度增长（:numref:`chap_attention`）。

每个生成 token 的常量计算与常量内存，是循环语言模型决定性的效率优势。然而同一个固定大小的状态也是模型的瓶颈，它迫使从前缀记住的一切都穿过仅仅 128 个浮点数（:numref:`subsec_rnn-constant-memory`）。没有哪种解码技巧能从下一 token 分布抓不住长程结构的模型里榨出细微之处——不过由于我们的解码器把模型当作纯黑盒，这里开发的每个算法都能原封不动地迁移到强得多的模型上。

至此，*Basics* 部分画上句号——而且它正好收束在一条鲜明的架构分界线上。我们的 RNN 以恒定代价一次预测一个 token，却实际只用了历史的最后两三个 token（:numref:`sec_rnn-scratch`），而梯度在寥寥几步之内就消失（:numref:`sec_bptt`），它几乎没有机会学会利用更多历史。往前走有两条路。第一条保留固定大小的状态，但重新设计递推，使梯度能在长地平线上存活（:numref:`chap_modern_rnn`）。第二条则彻底放弃固定大小的压缩，保留每个过去 token 的表示并直接在其上做注意力计算，代价随序列长度增长——即现代大语言模型核心的*注意力*机制（:numref:`chap_attention`）。无论底层是哪种架构，本章的子词分词器、每字节比特数评估和解码算法都直接沿用。

## 小结

解码把语言模型的下一 token 分布转换为具体的 token 序列。最大化方法寻求高概率输出：贪心解码每步在局部锁定，既受短视之苦又会陷入重复循环，而束搜索以 $w$ 倍代价跟踪前 $w$ 个假设（候选可提前终止时使用长度归一化），在输出空间狭窄的受约束任务上表现出色。对开放式生成，采样保留了天然的多样性，而温度缩放（:eqref:`eq_temperature`）与 top-$k$、top-$p$ 或 min-$p$ 的尾部截断防止低概率尾部 token 带偏推演——产生的文本在 distinct-3 多样性上与纯采样相当，却明显更可能。最后，困惑度评估的是模型而不是解码器；而携带循环隐状态能避免朴素无状态解码的 $O(T^2)$ 重算。

## 习题

1. **束搜索的性质。**
    1. 取束宽 2、:numref:`fig_beam-search` 的五 token 词表、三步。给出一组条件概率，使束搜索不返回最可能的三 token 序列，并算出两条序列的概率。你的构造说明束搜索会怎样错过最可能的序列？
    1. 无论模型如何，保证束搜索在 $T$ 步后返回全部 $|\mathcal{V}|^T$ 条序列中最可能那一条的最小束宽是多少？
    1. 设 $w \leq |\mathcal{V}|$，并假设不出现序列结束 token。数一数 `beam_search` 在 $T$ 步中共调用 `step_fn` 多少次。再数一数穷举搜索在每条前缀只评估一次时的调用次数。对 $|\mathcal{V}| = 1{,}027$、$T = 50$、$w = 4$ 求两个数值。

1. [code] **长度归一化。** 在 `'The Time Traveller'` 与 `'It seemed to me that'` 之后，用 $w = 4$、至多 40 个 token 运行 `beam_search`。把换行符的 id `data.tokenizer.encode('\n')[0]` 作为 `eos_id` 传入，并让 $\beta$（参数 `alpha`）在 $\{0, 0.75, 1.5\}$ 上变化。比较胜出候选的长度与总对数概率，并用 :eqref:`eq_beam-search-score` 解释这一趋势。

1. **温度下的截断。** `sample_next` 把每个截断都施加于 :eqref:`eq_temperature` 的温度缩放分布 $P_\tau$。把 min-$p$ 条件 $P_\tau(x \mid x_{<t}) \geq p_{\min} \max_{x'} P_\tau(x' \mid x_{<t})$ 写成关于未加温度概率的条件。对五 token 分布 0.45、0.25、0.15、0.10、0.05，算出在 $\tau = 2$ 时 $k = 2$ 的 top-$k$、$p = 0.85$ 的 top-$p$、$p_{\min} = 0.5$ 的 min-$p$ 各保留哪些集合。三条规则中哪一条在每个温度下保留相同的集合？

1. [code] **Top-$p$ 对比 min-$p$。** ● 在 $\tau = 1.5$、一组取值网格上分别扫描 top-$p$ 的 $p$ 与 min-$p$ 的 $p_{\min}$。对每个设置，为你选定的五个前缀各生成 50 token 的续写，并在生成 token 上记录两个平均值：规则保留的 token 数，以及所抽 token 在未加温度模型下的对数概率。把第二个平均值对第一个作图，每条规则一条曲线。在保留 token 的平均数相同时，哪条规则抽到的 token 更可能？把你的发现与 :citet:`Nguyen.Baker.Neo.ea.2025` 的结论比较。
   of tokens the rule keeps, and the log-probability of the drawn token
   under the untempered model. Plot the second average against the
   first, one curve per rule. Which rule draws more probable tokens at
   the same average number of kept tokens? Compare your finding with
   those of :citet:`Nguyen.Baker.Neo.ea.2025`.

1. [code] **Constant cost per token.** ● `step_fn` re-runs the network over
   the entire prefix for every generated token, so a $T$-token
   continuation costs $O(T^2)$ cell
   updates (:numref:`subsec_cost-of-generation`).
    1. Write a stateful replacement for `step_fn` that keeps the hidden
       state of `model.rnn` and consumes only the newest token, so that
       each call performs one cell update. Verify that `generate` produces
       the same greedy continuation with both versions.
    1. Time `generate` for 50, 200, and 800 tokens with both versions.
       Estimate from the ratios how each time grows with the number of
       tokens, and explain any departure from the quadratic and linear
       growth that the count of cell updates predicts.
    1. Why does the same replacement not carry over directly to
       `beam_search`, and what bookkeeping would make it work?

[Discussions](https://d2l.discourse.group/t/338)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §8.6]{.kicker}

Decoding and Generation<br>**贪心搜索 · 束搜索与长度归一化 · 温度缩放 · top-k、核（top-p）与 min-p 采样 · distinct-n 与复杂度**
:::
:::

::: {.slide title="解码问题：10¹⁵⁰ 个候选续写"}
[动机与组合搜索空间]{.kicker}

::: {.cols .vc}
::: {.col}
$$P(x_1, \ldots, x_T) = \prod_{t=1}^T P(x_t \mid x_{<t})$$

- **精确全局最大化不可行：** 在我们 1,027 token 的 BPE 词表与 50 token 的地平线上，存在 $1027^{50} > 10^{150}$ 种续写——没有解码器能枚举整棵搜索树。
- **最大化与采样的两难：** 贪心 argmax 很快把生成器困进确定性的重复循环，而不加剪枝的采样会抽到低概率尾部 token，把推演带偏。
:::

::: {.col .fig}
@fig:ch08-rnn-search-space-explosion
:::
:::
:::

::: {.slide title="两族解码器：最大化对比采样"}
[由任务驱动的解码器选择]{.kicker}

我们应当搜索高概率序列还是随机采样，根本上取决于**目标任务���熵**：

::: {.cols .vc}
::: {.col}
- **最大化解码器（贪心与束搜索）：** 近似 $\operatorname*{argmax}_{x_{1:T}} P(x_{1:T})$。最适合**受约束、低熵的任务**（语音识别、机器翻译、OCR），那里输入只容许窄窄的一条正确输出带。
- **截断采样解码器（温度、Top-$k$、Top-$p$、Min-$p$）：** 重塑或剪掉 $P(x_t \mid x_{<t})$ 中不可靠的低概率尾部，再随机抽取。是**开放式生成**（对话、创意写作）的标准做法，那里校准良好的模型会把质量分散到许多合理续写上。
:::

::: {.col .fig .big}
![](../img/mdl-rnn-decoding-taskmap.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="与模型无关的下一 token Logit 接口"}
[统一的解码器边界]{.kicker}

本节每个解码算法都只通过黑盒函数 `step_fn(ids) -> logits` 与我们训练好的 RNN 语言模型（`RNNLM`，$d = 512, h = 128$，验证困惑度 $\approx 60$）交互；该函数返回长度为 $|\mathcal{V}| = 1{,}027$ 的 1 维 NumPy 向量：

@-decoding-a-model-to-decode-from-4

- **架构与框架无关：** 由于 `step_fn` 接收整数 token ID 列表并返回 NumPy 数组形式的下一 token logit，完全相同的解码器代码可以驱动任意框架下的 RNN、状态空间模型或 Transformer。
:::

::: {.slide title="贪心解码与短视陷阱"}
[最大化家族 I：贪心搜索]{.kicker}

::: {.cols .vc}
::: {.col}
$$x_t = \operatorname*{argmax}_{x \in \mathcal{V}} P(x \mid x_{<t})$$

- **每 token 一次模型调用：** 确定性且快速，在每一步不可逆地锁定最高 token。
- **为什么局部 argmax 短视：** 第 1 步锁定 $A$（$0.50 > 0.40$）导致第 2 步分散（$0.50 \times 0.30 = 0.15$），剪掉了 $B$ 分支——后者自信的续写给出 $0.40 \times 0.90 = 0.36$（高 $2.4\times$）。
:::

::: {.col .fig}
@fig:ch08-rnn-greedy-myopia-tree
:::
:::
:::

::: {.slide title="神经文本退化：确定性的极限环"}
[为什么贪心推演会循环]{.kicker}

在 `'The Time Traveller'` 与 `'It seemed to me that'` 之后跑 50 个 token 的贪心解码，会暴露它第二种更严重的失效模式——**重复循环**：

@!decoding-greedy-decoding

- **确定性的状态空间吸引子：** 在贪心解码下的自回归 RNN 中，$\mathbf{H}_t = g(\mathbf{H}_{t-1}, x_t)$ 与 $x_t = \operatorname*{argmax} \mathbf{O}_{t-1}$ 都是确定性映射。一旦轨迹落到它几个 token 之前访问过的一个隐状态附近，它在数学上就被永久锁进一个周期极限环。
- **不只是小 RNN 的产物：** Holtzman 等（2020）在 GPT-2 Large（774M 参数）中展示了同样的**神经文本退化**——只要用似然最大化解码开放式文本就会出现。
:::

::: {.slide title="束搜索：保留前 w 个部分假设"}
[最大化家族 II：束搜索]{.kicker}

::: {.cols .vc}
::: {.col}
**束搜索**在每一步维护 $w$ 个得分最高的部分前缀组成的束，从而缓解贪心的短视（**束宽** $w = 1$ 即恢复贪心搜索，$w \to \infty$ 逼近穷举搜索）：

- **扩展--剪枝循环（宽度 $w = 2$，$|\mathcal{V}| = 5$）：**
  1. **第 1 步：** 保留最可能的 $w = 2$ 个首 token（$A$ 与 $C$）。
  2. **第 2 步：** 把每个活跃束在全部 $|\mathcal{V}|$ 个 token 上扩展（$w|\mathcal{V}| = 10$ 个候选），按累积对数概率 $\log P(x_1) + \log P(x_2 \mid x_1)$ 打分，再剪回前 $w = 2$ 个（$AB$ 与 $CE$）。
  3. **第 $T$ 步：** 总评估次数按 $O(w|\mathcal{V}|T)$ 线性增长（$5 + 10 + 10 = 25$ 而非 $|\mathcal{V}|^3 = 125$）。
:::

::: {.col .fig .narrow}
![](../img/mdl-rnn-beam-tree.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="提前终止束的长度归一化"}
[比较变长假设]{.kicker}

::: {.cols .vc}
::: {.col}
$$\textrm{score}\bigl(x_{t_0+1:t_0+T}\bigr) = \frac{1}{T^\beta}\sum_{t=t_0+1}^{t_0+T} \log P(x_t \mid x_{<t})$$

- **为什么原始对数似然（$\beta = 0$）偏向短：** 每一项 $\log P \le 0$ 都非正，所以每加一个 token 都会单调降低累积对数概率，偏向过早的 `<eos>`。
- **插值指数 $\beta \in [0, 1]$（Wu 等，2016）：** $\beta \approx 0.75$ 在累积似然与每 token 平均（$\beta = 1$）之间取得平衡。
:::

::: {.col .fig}
@fig:ch08-rnn-length-norm-curves
:::
:::
:::

::: {.slide title="实现长度归一化的束搜索"}
[从零实现与评估]{.kicker}

每个束至多只有 $w$ 个扩展能存活，所以每个束只保留自己的前 $w$ 个 token：

@-decoding-beam-search-1
:::

::: {.slide title="实现长度归一化的束搜索（续）"}
[从零实现与评估]{.kicker}

@!decoding-beam-search-2

- **模型似然更高，重复依旧：** 把束从 $w = 1 \to 4$ 加宽能找到对数概率得分更高（长度归一化得分更不负）的续写，然而开放式文章仍会坍缩成重复的从句。
:::

::: {.slide title="祖先采样与不可靠尾部问题"}
[采样家族：动机]{.kicker}

::: {.cols .vc}
::: {.col}
$$x_t \sim P(x_t \mid x_{<t})$$

- **为什么纯采样会翻车（Holtzman 等，2020）：** Softmax 给全部 $|\mathcal{V}| = 1{,}027$ 个 token 赋予正概率。在 `'The Time Traveller'` 之后，最可能的 140–174 个 token 占 $90\%$ 的质量；其余约 850–890 个不合理尾部 token **每一步共享多达 $10\%$**。
- **50 步的复合失效：** 以每步 $10\%$ 的尾部抽取率，50 token 推演中只有 $(1 - 0.1)^{50} \approx 0.005$ 能避免抽到把后续上下文带偏的尾部 token。
:::

::: {.col .fig}
@fig:ch08-rnn-unreliable-tail-rollout
:::
:::
:::

::: {.slide title="温度缩放：重塑 softmax 熵"}
[采样控制 I：温度]{.kicker}

**温度缩放**在施加 softmax 之前把 logit 向量 $\mathbf{o} \in \mathbb{R}^{|\mathcal{V}|}$ 除以 $\tau > 0$：

$$P_\tau(x \mid x_{<t}) = \frac{\exp(o_x / \tau)}{\sum_{x' \in \mathcal{V}} \exp(o_{x'} / \tau)} \propto P(x \mid x_{<t})^{1/\tau}$$

@!decoding-the-same-prefix-under-every-strategy-1

- **三种情形：** $\tau \to 0^+$ 收敛到确定性贪心 argmax；$\tau = 1$ 恢复未改动的祖先采样；$\tau > 1$ 把分布压平向均匀（在 $\tau = 2.0$ 时，尾部字节脱离英语，甚至破坏合法 UTF-8）。
- **为什么单靠温度是钝器：** 降低 $\tau$（例如 $\tau = 0.5$）压制不可靠尾部的同时，也会把最可能的 3–5 个头部 token 之间的正当多样性一并压碎。
:::

::: {.slide title="三种尾部截断规则：Top-k、Top-p 与 Min-p"}
[采样控制 II：尾部截断]{.kicker}

与其扭曲分布头部，**截断采样器**把 token 按概率降序排列 $P(x_{(1)}) \ge P(x_{(2)}) \ge \cdots \ge P(x_{(|\mathcal{V}|)})$，把秩 $K$ 之外的一切置零，对存活的头部重新归一化，再采样：

| 截断规则 | 存活支撑集 $\mathcal{S}$ | 玩具分布 $(0.45, 0.25, 0.15, 0.10, 0.05)$ | 对模型熵的适应性 |
|---|---|---|---|
| **Top-$k$**（Fan 等，2018） | 固定秩计数：$\{x_{(1)}, \ldots, x_{(k)}\}$ | $k = 2 \implies \{0, 1\}$（质量 $0.70$） | **无（僵硬）：** 无论熵接近 0 还是很高都保留 $k$ 个 token |
| **Top-$p$ / 核**（Holtzman 等，2020） | 概率之和 $\sum_{i=1}^K P(x_{(i)}) \ge p$ 的最小头部 | $p = 0.80 \implies \{0, 1, 2\}$（累积质量 $0.85 \ge 0.80$） | **累积质量：** 尖锐时收缩、扁平时放宽 |
| **Min-$p$**（Nguyen 等，2025） | 相对底线：$\{x : P(x) \ge p_{\min}\,P(x_{(1)})\}$ | $p_{\min} = 0.50 \implies P(x) \ge 0.225 \implies \{0, 1\}$ | **相对领先者：** 阈值随最高置信度 $P(x_{(1)})$ 直接缩放 |

@!decoding-a-unified-sampler-3
:::

::: {.slide title="十五行统一可组合的采样器"}
[统一采样器实现]{.kicker}

每条规则都归结为决定有多少个排序后的头部 token 在重新归一化后存活：

@-decoding-a-unified-sampler-1
:::

::: {.slide title="十五行统一可组合的采样器（续）"}
[统一采样器实现]{.kicker}

@-decoding-a-unified-sampler-2
:::

::: {.slide title="训练好的模型上截断的几何视角"}
[对数--对数坐标上的可视化]{.kicker}

把 RNN 在 `'The Time Traveller'` 之后排序好的下一 token 概率画在对数--对数坐标上，给每条截断规则一个清晰的几何含义：

::: {.cols .vc}
::: {.col}
- **Head vs. tail structure:** Probabilities decay gently across ranks $1\text{--}100$ ($\approx 0.1 \to 10^{-3}$) before plunging into a 900-token noise tail.
- **Vertical vs. horizontal cutoffs:**
  - **Top-$k$ ($k = 20$, magenta dashed):** Fixed vertical wall at rank 20.
  - **Top-$p$ ($p = 0.9$, green):** Vertical wall placed dynamically where cumulative area reaches $90\%$.
  - **Min-$p$ ($p_{\min} = 0.05$, red):** Horizontal floor at $5\%$ of the rank-1 peak ($0.05\,P(x_{(1)})$); everything below the bar is pruned.
:::

::: {.col .fig}
@!decoding-one-distribution-three-cutoffs-1
:::
:::
:::

::: {.slide title="自适应截断如何响应模型置信度"}
[尖锐对比不确定的上下文]{.kicker}

把不确定的前缀 `'The Time Traveller'` 与高度可预测的前缀 `'The Time'`（在小说中 13 次出现里有 11 次后面跟着 `' Traveller'`）作比较，凸显了三种截断在不同熵区间下的行为：

@!decoding-one-distribution-three-cutoffs-2

- **模型自信时（`'The Time'`，高 $P_{\max}$）：** Top-$k = 20$ 愚蠢地放进 19 个不合理的 token，而 top-$p$ 与 min-$p$ 都急剧收缩到只有寥寥几个候选。
- **模型不确定时（`'The Time Traveller'`，平坦头部）：** 要累积 $90\%$ 的概率质量，**top-$p = 0.9$ 必须保留约 140–175 个 token，深探尾部**，而**min-$p = 0.05$ 只保留处于领先者二十倍以内的 token**（约 10 到 30 个合理选择）。
:::

::: {.slide title="各解码策略下的正面生成对比" layout="tall-output"}
[定性推演比较]{.kicker}

在贪心解码、纯采样（$\tau = 1$）与三个截断采样器下，从 `'The Time Traveller'` 生成 50 token 的续写，定性改进立竿见影：

@!decoding-the-same-prefix-under-every-strategy-2

- **打破循环而不引入尾部乱码：** 贪心解码锁进确定性循环，纯 $\tau = 1$ 采样偶尔滑入不合理的子词拼接，而 `top-k=20`、`top-p=0.9` 与 `min-p=0.05` 都生成多样、不循环的续写。
:::

::: {.slide title="量化似然对比多样性（distinct-3）"}
[20 个提示上的系统基准]{.kicker}

为了在**模型似然**（每生成 token 的平均对数概率）与**词汇多样性**之间量化权衡，我们在 20 次随机的 100 token 推演上度量 **$\textrm{distinct-}3$**（不同 3-gram 与全部 3-gram 之比，$1.00$ 表示零重复）：

@!decoding-evaluating-generated-text

- **最大化的坍缩：** 贪心解码与束搜索（$w = 4$）取得最高的每 token 对数概率（$\approx -1.5$ 到 $-2.2$ nats，束搜索高于贪心），然而它们的 `distinct-3` 分数坍缩（$\approx 0.15\text{--}0.30$），因为超过 $70\%$ 的输出由重复的 3-gram 构成。
- **截断采样的甜点：** 纯采样（$\tau = 1$）达到 `distinct-3` $\approx 0.99$，却似然很低（$\approx -4.0$ nats）；`top-k=20` 与 `min-p=0.05` 保留几乎相同的多样性（`distinct-3` $\approx 0.97\text{--}0.99$），同时把每 token 对数概率提升整整一个 nat（$\approx -2.9$ nats）。
:::

::: {.slide title="为什么困惑度评估的是模型而非解码器"}
[区分模型质量与解码器选择]{.kicker}

语言建模中常见的陷阱，是试图用困惑度（或模型对生成文本的似然）来给解码算法排名：

- **困惑度在人类文本上给模型打分：** $\textrm{PPL} = \exp(-\frac{1}{T}\sum_t \log P(x_t \mid x_{<t}))$ 度量模型的分布给**留出的真值篇章**赋予了多少概率质量——在任何解码器被调用之前。
- **为什么用模型似然给生成文本打分是循环论证：** 用 $\frac{1}{T}\sum_t \log P(\hat{x}_t \mid \hat{x}_{<t})$ 给生成输出打分，永远会把贪心或束搜索封为"赢家"，哪怕结果文本是一个退化循环（*"and the time traveller and the time traveller..."*）。
- **正确的解码器评估：** 用表面诊断（`distinct-n`、重复率）捕捉退化；受约束任务上用参考指标（BLEU、COMET、WER）；开放式生成上用盲测人类偏好（或校准过的评委评估）。
:::

::: {.slide title="推断复杂度：无状态 $O(T^2)$ 对比缓存 $O(T)$"}
[自回归生成的系统代价]{.kicker}

::: {.cols .vc}
::: {.col}
- **无状态的前缀重评估（`step_fn(ids)`）：** 在第 $t$ 步重跑网络要过 $x_{1:t}$，共做 $\sum_{t=1}^T t = O(T^2)$ 次单元更新。
- **有状态的循环携带（`predict`）：** 向前传递 $\mathbf{H}_{t-1} \in \mathbb{R}^h$ 使**每 token 恰好 1 次单元更新**（$O(T)$ 总计），任意序列长度下状态固定 $512$ 字节。
- **下一地平线（第 §{num:chap_attention}–§{num:chap_modern_rnn} 章）：** 用门控/SSM 升级 $\mathbf{H}_t$，使梯度在 $O(1)$ 空间内存中存活（§{chap_modern_rnn}）；或以 $O(T)$ 内存代价通过自注意力保留全部过去 token 的 K/V 向量（§{chap_attention}–§{num:chap_transformers}）。
:::

::: {.col .fig .big}
@fig:ch08-rnn-stateless-vs-stateful-decode
:::
:::
:::

::: {.slide title="概念检验：束搜索、截断与复杂度"}
[检验你的掌握]{.kicker}

检验你对解码算法及其计算性质的掌握：

1. **束搜索的模型调用次数：** 设词表大小 $|\mathcal{V}| = 1{,}027$、生成长度 $T = 50$、束宽 $w = 4$（假设无提前 `<eos>`），`beam_search` 在 50 步中一共调用 `step_fn` 多少次？与穷举全部 $|\mathcal{V}|^T$ 条序列相比呢？
2. **尖锐分布上的 top-$p$ 对比 min-$p$：** 设第 $t$ 步最高 token 概率 $P(x_{(1)}) = 0.95$，第二名 $P(x_{(2)}) = 0.04$，其余 1,025 个 token 合计 $0.01$。(a) $p = 0.90$ 的 top-$p$ 与 (b) $p_{\min} = 0.05$ 的 min-$p$ 各保留哪些确切 token？
3. **截断对温度的无关性：** `sample_next` 在温度缩放 $P_\tau(x) \propto P(x)^{1/\tau}$ *之后*施加 top-$k$、top-$p$ 与 min-$p$。三条规则中哪一条在每个温度 $\tau > 0$ 下都保留**完全相同的 token 支撑集**？

:::

::: {.slide title="概念检验：束搜索、截断与复杂度（答案）"}
[检验你的掌握]{.kicker}

::: {.d2l-note}
**答案：**

1. **`beam_search` 共调用 `step_fn` $1 + 49 \times 4 = 197$ 次**（第 1 步对初始提示调用 1 次，随后第 $2, \ldots, 50$ 步每步 $w = 4$ 次，共对 $1027 + 49 \times 4 \times 1027 = 202{,}319$ 个候选扩展打分），而穷举搜索面对 $> 10^{150}$ 条序列。
2. **(a) Top-$p$（$p = 0.90$）只保留 $1$ 个 token（$x_{(1)}$）**，因为 $0.95 \ge 0.90$ 已达阈值，行为纯粹贪心，把占 $4\%$ 的第二名排除在外。**(b) Min-$p$（$p_{\min} = 0.05$）保留 $1$ 个 token（$x_{(1)}$）**，因为截断线为 $0.05 \times 0.95 = 0.0475 > 0.04$（当 $P(x_{(2)}) \ge 0.0475$ 时也会保留 $x_{(2)}$）。
3. **Top-$k$ 对 $\tau > 0$ 不变：** 由于 $p \mapsto p^{1/\tau}$ 对所有 $\tau > 0$ 严格递增，它保持所有 token 的名次顺序，因此前 $k$ 个 token 永不改变（而 top-$p$ 与 min-$p$ 会随 $\tau$ 压平或锐化分布而改变支撑集大小）。
:::
:::

::: {.slide title="小结：解码策略对比"}
[本节要点]{.kicker}

| 策略 | 选择/截断规则 | 关键超参数 | 对分布形状的适应性 | 每步模型调用 | 主要用途与失效模式 |
|---|---|---|---|---|---|
| **贪心解码** | $x_t = \operatorname*{argmax}_{x} P(x \mid x_{<t})$ | 无（$\tau = 0$） | 确定性单峰 | $1$ | 快速基线；短视且锁进确定性重复循环 |
| **束搜索** | 按 $\frac{1}{T^\beta}\sum \log P$ 保留前 $w$ 个前缀 | 宽度 $w$、长度指数 $\beta \approx 0.75$ | 并行跟踪 $w$ 条路径 | $w$ | 受约束任务（MT、ASR）的标准；开放式文本上仍会循环 |
| **温度采样** | 从 $P_\tau(x) \propto \exp(o_x / \tau)$ 采样 | 温度 $\tau > 0$ | 均匀锐化（$\tau < 1$）或压平（$\tau > 1$） | $1$ | 全局重塑熵；冷却尾部同时杀死头部多样性 |
:::

::: {.slide title="小结：解码策略对比（续）"}
[本节要点]{.kicker}

| 策略 | 选择/截断规则 | 关键超参数 | 对分布形状的适应性 | 每步模型调用 | 主要用途与失效模式 |
|---|---|---|---|---|---|
| **Top-$k$ 采样** | 从 $P_\tau$ 的前 $k$ 个秩采样 | 计数 $k \in \{1, \ldots, \lvert\mathcal{V}\rvert\}$ | **固定大小 $k$**，与模型置信度无关 | $1$ | 剪掉秩 $k$ 之外的尾部；分布尖锐时放进 $k-1$ 个差 token |
| **Top-$p$（核）** | 保留 $\sum_{i=1}^K P_\tau(x_{(i)}) \ge p$ 的最小头部 | 累积质量 $p \in (0, 1)$（如 $0.9$） | **按质量自适应**（尖锐时收缩、扁平时放宽） | $1$ | 适应熵；高 $\tau$ 时可探入平坦尾部数百个 token |
| **Min-$p$ 采样** | 保留 $\{x : P_\tau(x) \ge p_{\min} P_\tau(x_{(1)})\}$ | 相对底线 $p_{\min}$（如 $0.05$） | **按置信度自适应**（随领先者 $P_{\max}$ 直接缩放） | $1$ | 跨温度稳健；防止平坦分布扫入噪声尾部 |
:::
