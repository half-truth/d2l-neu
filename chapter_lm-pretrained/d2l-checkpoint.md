# 在书中自有代码里使用一个已发布的检查点
:label:`sec_lm_d2l_checkpoint`

当我们把 GPT-2 加载到自己写的 `GPT` 类里时，我们只做了两项检查：模型给一句英语赋予了合理的概率，
并且生成了流畅的文本（:numref:`subsec_gpt-loading`）。我们没有提出更严格的要求。随后在
:numref:`sec_lm_hf_models` 中，Transformers 库替我们运行了一个当下的模型，我们也默认相信它的建模代码。
这样的模型能否在我们自己写的代码里也运行起来？若能运行，我们又该如何知道它运行得
*正确*：与什么相同，以及达到什么精度？

在独立实现中运行已发布的权重，称为*移植*。推理引擎和从零开始的重新实现
:cite:`Raschka.2024` 会为它们支持的每一种架构做这件事。一次移植分为两部分。第一部分是一份清单：
列出已发布的模块与我们已有的模块在何处不同。以我们的例子 Qwen3-0.6B
:cite:`Yang.Li.Yang.ea.2025` 为例，这份清单很短：注意力头更宽、查询和键会被归一化、旋转位置的另一种约定，
以及一些常数。第二部分是与*参考实现*对比：也就是权重发布时所附带的代码，在这里就是
Transformers。对比应尽可能紧（在舍入允许的范围内），也不必更紧：两个正确的程序并不会在最后一位上也一致，而一个错误的程序反而很可能在第三位小数上仍然一致。

第二部分才是最需要用心的地方。后面的章节会在本节的代码中对这一类模型进行微调、量化、服务化和拆解分析。
一个让 logits 偏移百分之零点几的错误常数，在一段生成文本中看不出来，却会改变所有建立在该模型之上的测量。
本节中，我们把 Qwen3-0.6B 写成 `d2l.GPT` 的子类，建立其权重映射，并把结果与 Transformers 在 logits、
生成文本以及逐层输出上进行对比。我们移植的是 Qwen3 而不是上一节中的 Qwen3.5，因为 Qwen3.5 把注意力层与
:numref:`chap_modern_rnn` 中的线性递归混在了一起；:numref:`sec_lm_hybrids_at_scale` 会移植那些部分。
本节最后会展示一个移植 bug：即便半精度 logits 的对比也能通过，尽管权重正是以半精度发布且通常也以半精度运行。
只想使用该模型的读者，读到 :numref:`subsec_lm_port_name_map` 末尾完成权重加载后即可停止。后半部分（更长）讨论的则是：加载后的模型是否值得信任。

```{.python .input #d2l-checkpoint-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #d2l-checkpoint-imports-extra}
%%tab pytorch
import collections
import gc
import huggingface_hub
import itertools
import json
import os
import sys
import transformers
from safetensors.torch import load_file
```

下面所有对比都在同一组固定输入上进行，这些输入以词元 id 的形式存储在下一个单元格注册的文件中。

```{.python .input #d2l-checkpoint-data-hub}
%%tab pytorch
#@save
d2l.DATA_HUB['lm-qwen3-port-prompts-v1'] = (
    d2l.LM_DATA_URL + 'lm-qwen3-port-prompts-v1.json',
    'b5840fad4ad3d8d1897c12d522def18f6eb8fa06')
```

该文件包含 32 个长度为 64 个词元的提示以及一个长度为 4,096 个词元的提示。短提示分为 8 组，每组 4 条：
英文散文、Python 代码、中文、LaTeX、算式行、另外四种语言、32 个随机词元后跟其自身的重复（模型只能通过复制来续写），
以及由聊天模板渲染的问题。如果某个移植只在罕见词元上出错，或只在一次聊天轮次内部出错，却因为缺少这些输入而“通过”，
那就不应被放过。在没有 GPU 的情况下，笔记本会缩减为 3 个长度为 32 个词元的提示。

```{.python .input #d2l-checkpoint-setup}
%%tab pytorch
QWEN, QWEN_17B_BASE, QWEN_8B = (
    'Qwen/Qwen3-0.6B', 'Qwen/Qwen3-1.7B-Base', 'Qwen/Qwen3-8B')
device = d2l.try_gpu()
SMALL = device.type == 'cpu'  # no GPU: 3 prompts of 32 tokens
# A job given a GPU (CUDA_VISIBLE_DEVICES set) must not fall back to SMALL
assert not (SMALL and os.environ.get('CUDA_VISIBLE_DEVICES')), (
    'a GPU is assigned, but PyTorch sees none')
# The tolerance rule below assumes IEEE fp32 matrix products (no TF32),
# which is PyTorch's default
assert torch.get_float32_matmul_precision() == 'highest'
transformers.logging.set_verbosity_error()  # no notices or progress bars
transformers.logging.disable_progress_bar()
huggingface_hub.utils.disable_progress_bars()
huggingface_hub.utils.logging.set_verbosity_error()
with open(d2l.download('lm-qwen3-port-prompts-v1',
                       os.path.join('..', 'data', 'lm'))) as f:
    prompts = json.load(f)
ids = torch.tensor(prompts['ids'])  # (32, 64): 8 categories of 4 prompts
texts = prompts['texts']  # the 28 prompts that are text (not random ids)
long_ids = torch.tensor(prompts['long']['ids'])
if SMALL:  # the first prompt of three categories, cut to 32 tokens
    rows = [0, 4, 8]
    texts = [texts[prompts['text_rows'].index(r)] for r in rows]
    ids, long_ids = ids[rows, :32], None
NEW_TOKENS = 16 if SMALL else 64  # generated per prompt
print(f'{len(ids)} prompts of {ids.shape[1]} tokens, {len(texts)} of them '
      f'as text; long prompt: '
      f'{"none" if long_ids is None else f"{len(long_ids):,} tokens"}')
```

## Qwen3 模块的差异视角
:label:`subsec_lm_port_recipe_gaps`

:numref:`tab_modern-recipe` 用“配方”的方式描述了 Qwen3：分组查询注意力、每个子层前的 RMSNorm、QK 归一化（QK-norm）、
RoPE，以及一个 SwiGLU 前馈网络。除了 QK-norm 外，`d2l.GPT` 都已具备。然而，一份配方并不能给出具体形状，
而检查点只有在所有形状都匹配时才能加载。

### 与书中 GPT 的差异

我们用 Qwen3-0.6B 的宽度构建书中的 `GPT`（28 个块，宽度 1,024，16 个查询头和 8 个键—值头），
然后把它的张量与已发布文件中的张量并排比较。这里不会下载任何权重，也不会分配真实内存。
该模型在 PyTorch 的 meta 设备上构建，只记录形状而不保存数据（:numref:`subsec_count_without_alloc`），
而 :numref:`sec_lm_hf_models` 中的 `d2l.safetensors_header` 则从文件头读取名称和形状。

```{.python .input #d2l-checkpoint-recipe-diff}
%%tab pytorch
with torch.device('meta'):  # shapes only: no memory is allocated
    gpt_meta = d2l.GPT(151936, num_hiddens=1024, num_heads=16, num_blks=28,
                       num_kv_heads=8)
gpt_shapes = {k: tuple(v.shape) for k, v in gpt_meta.state_dict().items()}
header = d2l.safetensors_header(QWEN)  # name -> (shape, dtype)
roles = [('query, key, value', ['attention.W_qkv'],
          ['self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj']),
         ('attention output', ['attention.W_o'], ['self_attn.o_proj']),
         ('query, key norms', [], ['self_attn.q_norm', 'self_attn.k_norm']),
         ('FFN gate', ['ffn.W_g'], ['mlp.gate_proj']),
         ('FFN up', ['ffn.W_1'], ['mlp.up_proj']),
         ('FFN down', ['ffn.W_2'], ['mlp.down_proj']),
         ('norms', ['norm1', 'norm2'],
          ['input_layernorm', 'post_attention_layernorm'])]
print(f'{"role":19}{"d2l.GPT":21}Qwen3-0.6B (layer 0)')
for role, gpt_names, qwen_names in roles:
    left = [f'{n.split(".")[-1]} {gpt_shapes[f"blks.0.{n}.weight"]}'
            for n in gpt_names] or ['(no counterpart)']
    right = [f'{n.split(".")[-1]} {header[f"model.layers.0.{n}.weight"][0]}'
             for n in qwen_names]
    for i, (a, b) in enumerate(itertools.zip_longest(left, right,
                                                     fillvalue='')):
        print(f'{role if i == 0 else "":19}{a:21}{b}')
```

形状按（输出，输入）来读，只有两个块归一化层的形状能对上。第一行看起来像是对应，其实并不是。
我们 `W_qkv` 的 2,048 行是三个矩阵堆叠而成：1,024 行给查询，另外各 512 行给键和值，
其中 8 个头、每个头宽 64。在已发布文件里，查询本身就占满 2,048 行，是模型宽度的两倍，
因为 16 个头、每个头宽 128，而我们这里是 64。输出投影 `o_proj` 由于同样的原因读作 2,048 列。
键和值各自有独立的矩阵，都是 1,024 行。两个长度为 128 的增益向量 `q_norm` 和 `k_norm` 没有对应：
它们正是 :numref:`subsec_qk-norm` 中的 QK 归一化，而我们的块把它留作了练习。
前馈网络的宽度则是 3,072，是模型宽度的三倍。我们的 SwiGLU 取宽度的八分之三再四舍五入，得到 2,731。

另一些差异是形状无法揭示的设置。部分来自配置文件：RoPE 的基数 $\theta$、归一化的 $\epsilon$，
以及输出层是否与嵌入层绑定。还有两项只能从参考实现的源代码中得知：QK 归一化应用在何处，
以及 RoPE 把哪些坐标配对在一起。:numref:`tab_lm_qwen3_gaps` 列出了这两类。
其中 $d$ 是模型宽度，$H$ 是查询头数量，$d_h$ 是单个头的宽度，$\theta$ 是 RoPE 频率 $\omega_i = \theta^{-2i/d_h}$ 的基数。

:Qwen3-0.6B 相对同等宽度、深度和头数的 `d2l.GPT` 所不同的设置。最后一行在 Qwen3 系列内部也有差异。
:label:`tab_lm_qwen3_gaps`

| 设置 | `d2l.GPT` | Qwen3-0.6B |
|:--|:--|:--|
| 头宽 $d_h$ | $d/H = 64$ | 128 |
| 查询宽度 $H d_h$ | 1,024 | 2,048 |
| 投影 | 单个融合的 `W_qkv` | `q_proj`、`k_proj`、`v_proj` |
| QK 归一化 | 无 | 每个头一个 RMSNorm，施加在 RoPE 之前 |
| RoPE 基数 $\theta$ | $10^4$ | $10^6$ |
| RoPE 坐标配对 | $(2i, 2i+1)$ | $(i, i + d_h/2)$ |
| 前馈宽度 | $\mathrm{round}(8d/3) = 2{,}731$ | 3,072 |
| RMSNorm $\epsilon$ | $10^{-5}$ | $10^{-6}$ |
| 输出层 | 与嵌入层绑定 | 绑定；Qwen3-8B 中不绑定 |

这九行设置里，没有一行改变了 Transformer 块的本质；其中大多数会在下面成为构造函数参数。
唯一的例外是 RoPE 坐标的配对方式。这是权重存储方式所决定的属性，
:numref:`subsec_lm_port_name_map` 会处理它。

### 带 QK 归一化和更宽头的注意力

`Qwen3Attention` 是书中 `CausalAttention`（:numref:`sec_gpt`）的变体，只替换了投影部分。
它保留父类的 `forward`（调用 `qkv` 并把结果交给融合注意力核 `F.scaled_dot_product_attention`），
只改变 `qkv` 的计算方式。`qkv` 的 14 行代码承载了该移植模型代码的核心思想，其余构造函数部分是“管道工程”。
三个矩阵 `W_q`、`W_k`、`W_v` 分别产生 $H$ 个查询头和 $H_\textrm{kv}$ 个键/值头，
每个头的宽度由显式参数 `head_dim` 给出，因此查询宽度 $H d_h$ 不必等于模型宽度。
当启用 `qk_norm` 时，每个头的查询和键在被旋转之前会经过一个 RMSNorm，这可以防止注意力 logits 随权重增长而变大。
所有头共享同一个长度为 $d_h$ 的增益向量。

第二个方法 `forward_step` 用于带 KV 缓存的生成，和 :numref:`subsec_kv-cache-cached-forward` 中一样：
它把新词元的键和值写入预分配的缓冲区，并对迄今存储的全部内容进行注意力计算。

类之前还有一个函数，看起来似乎多余。`qwen3_rope_tables` 是该移植使用的旋转角表。
它与书中的 `d2l.rope_tables` 只差一个表达式：频率按 $1/\theta^{2i/d_h}$ 计算，
也就是 Transformers 的计算方式，而不是书中用的 $\theta^{-2i/d_h}$。在数学上两者是同一个数，
仅仅为了这点差别再保留一个函数似乎有些吹毛求疵。但 :numref:`subsec_lm_port_end_to_end` 会测量这种差别在 fp32 中造成的影响。

```{.python .input #d2l-checkpoint-qwen3-attention}
%%tab pytorch
#@save
def qwen3_rope_tables(n, head_dim, theta, offset=0, device=None):
    """Cosines and sines, each (n, head_dim / 2) in fp32, of the RoPE angles
    of positions offset, ..., offset + n - 1, with the frequencies computed
    as Transformers computes them."""
    # 1 / theta^(2i/d) on the CPU, as Transformers builds its buffer; the
    # book's theta^(-2i/d) is equal in exact arithmetic but not in fp32
    inv = 1.0 / float(theta) ** (torch.arange(
        0, head_dim, 2, dtype=torch.float32, device='cpu') / head_dim)
    pos = torch.arange(n, dtype=torch.float32, device=device) + offset
    angles = pos[:, None] * inv.to(pos.device)[None, :]
    return torch.cos(angles), torch.sin(angles)

#@save
class Qwen3Attention(d2l.CausalAttention):
    """Causal attention with separate projections, an explicit head width,
    optional RMSNorm of queries and keys per head before RoPE (QK-norm),
    and a step that reads and writes a key-value cache."""
    def __init__(self, num_hiddens, num_heads, num_kv_heads, *, head_dim=None,
                 qk_norm=False, rope_theta=10000.0, norm_eps=1e-6, bias=False,
                 rope=True, causal=True):
        nn.Module.__init__(self)  # CausalAttention's would allocate W_qkv
        if not causal:
            raise ValueError('Qwen3Attention is causal only')
        self.num_heads, self.num_kv_heads = num_heads, num_kv_heads
        self.head_dim = head_dim or num_hiddens // num_heads
        self.qk_norm, self.rope, self.rope_theta = qk_norm, rope, rope_theta
        self.kv_hiddens = num_kv_heads * self.head_dim
        q_hiddens = num_heads * self.head_dim  # may differ from num_hiddens
        self.W_q = nn.Linear(num_hiddens, q_hiddens, bias=bias)
        self.W_k = nn.Linear(num_hiddens, self.kv_hiddens, bias=bias)
        self.W_v = nn.Linear(num_hiddens, self.kv_hiddens, bias=bias)
        self.W_o = nn.Linear(q_hiddens, num_hiddens, bias=bias)
        if qk_norm:  # one gain per coordinate of a head, shared by the heads
            self.q_norm = nn.RMSNorm(self.head_dim, eps=norm_eps)
            self.k_norm = nn.RMSNorm(self.head_dim, eps=norm_eps)

    def qkv(self, X, offset=0, tables=None):
        B, T, _ = X.shape
        q = self.W_q(X).reshape(B, T, self.num_heads, self.head_dim)
        k = self.W_k(X).reshape(B, T, self.num_kv_heads, self.head_dim)
        v = self.W_v(X).reshape(B, T, self.num_kv_heads, self.head_dim)
        if self.qk_norm:  # normalize each head's query and key
            q, k = self.q_norm(q), self.k_norm(k)
        q, k, v = (u.transpose(1, 2) for u in (q, k, v))  # (B, heads, T, d_h)
        if self.rope:
            if tables is None:
                tables = qwen3_rope_tables(T, self.head_dim, self.rope_theta,
                                           offset, X.device)
            q, k = (d2l.rope(u, tables=tables) for u in (q, k))
        return q, k, v

    def forward_step(self, X, cache, tables=None):
        """Attention output for X at positions t, ..., t + T - 1, where cache
        = (ks, vs, t) holds this block's buffers, each (batch, kv heads,
        max_len, head_dim); writes the keys and values of X into them."""
        ks, vs, t = cache
        T = X.shape[1]
        q, k, v = self.qkv(X, t, tables)
        ks[:, :, t:t + T], vs[:, :, t:t + T] = k, v
        Y = F.scaled_dot_product_attention(
            q, ks[:, :, :t + T], vs[:, :, :t + T],
            attn_mask=d2l.causal_mask(T, t + T, X.device),
            enable_gqa=self.num_kv_heads < self.num_heads)
        return self.W_o(Y.transpose(1, 2).flatten(2))
```

### 前馈宽度与组装后的模型

`SwiGLU` 是书中 `FeedForward` 的变体，只是把宽度作为参数传入。
`Qwen3GPT` 通过 `d2l.GPT` 自 :numref:`sec_gpt` 起就有的两个“开放点”来组装模型。其一是参数 `ffn_factory`；
其二是类属性 `CausalAttention`，子类可以替换它。我们在这里用一个返回 `Qwen3Attention` 的方法来替换它。
父类构造函数建好各个块之后，子类会把每个归一化层的 $\epsilon$ 设置好；
若检查点是未绑定（untied）的输出层，则再增加一个输出层 `lm_head`。其 `forward` 可以只对最后若干位置
应用输出层（`logits_to_keep`）。当词表有 151,936 个词元时，若对 4,096 个词元的整段提示都计算 logits，
在 fp32 下会占用 2.5 GB。

```{.python .input #d2l-checkpoint-swiglu-gpt}
%%tab pytorch
#@save
class SwiGLU(d2l.FeedForward):
    """SwiGLU feed-forward network with an explicit hidden width."""
    def __init__(self, num_hiddens, hidden, bias=False):
        nn.Module.__init__(self)  # FeedForward's would allocate width 8d/3
        self.act = 'swiglu'
        self.W_g = nn.Linear(num_hiddens, hidden, bias=bias)
        self.W_1 = nn.Linear(num_hiddens, hidden, bias=bias)
        self.W_2 = nn.Linear(hidden, num_hiddens, bias=bias)

#@save
class Qwen3GPT(d2l.GPT):
    """d2l.GPT with Qwen3's head width, QK-norm, RoPE base, feed-forward
    width and normalization epsilon, and an optional untied output head."""
    def __init__(self, vocab_size, num_hiddens, num_heads, num_kv_heads,
                 num_blks, *, head_dim=None, qk_norm=True, rope_theta=1e6,
                 ffn_hidden=None, norm_eps=1e-6, tie_embeddings=True,
                 max_len=40960, bias=False):
        head_dim = head_dim or num_hiddens // num_heads
        ffn_hidden = ffn_hidden or round(8 * num_hiddens / 3)
        # read by CausalAttention below while GPT builds the blocks; a plain
        # attribute may be set before nn.Module.__init__ runs
        self.attn_options = dict(head_dim=head_dim, qk_norm=qk_norm,
                                 rope_theta=rope_theta, norm_eps=norm_eps)
        super().__init__(
            vocab_size, num_hiddens=num_hiddens, num_heads=num_heads,
            num_blks=num_blks, max_len=max_len, bias=bias,
            num_kv_heads=num_kv_heads,
            ffn_factory=lambda: SwiGLU(num_hiddens, ffn_hidden, bias))
        for blk in self.blks:
            blk.norm1.eps = blk.norm2.eps = norm_eps
        self.norm.eps = norm_eps
        self.head_width, self.rope_theta = head_dim, rope_theta
        if not tie_embeddings:
            self.lm_head = nn.Linear(num_hiddens, vocab_size, bias=False)
            nn.init.normal_(self.lm_head.weight, std=0.02)

    def CausalAttention(self, d, H, *, bias, rope, num_kv_heads):
        """The attention GPT builds in each block (a method, not a lambda,
        so that the model can be pickled)."""
        return Qwen3Attention(d, H, num_kv_heads, bias=bias, rope=rope,
                              **self.attn_options)

    def forward(self, X, logits_to_keep=None, tables=None):
        if tables is None:  # RoPE angles of positions 0, ..., T - 1
            tables = qwen3_rope_tables(X.shape[1], self.head_width,
                                       self.rope_theta, device=X.device)
        H = self.token_emb(X)
        for blk in self.blks:
            H = blk(H, tables=tables)
        if logits_to_keep is not None:  # the head only where logits are read
            H = H[:, -logits_to_keep:]
        H = self.norm(H)
        if hasattr(self, 'lm_head'):
            return self.lm_head(H)
        return F.linear(H, self.token_emb.weight)
```

另外三个方法构成带缓存的路径，它们并没有新东西：本质上就是 :numref:`sec_kv-cache` 中的缓存，
只是针对新的注意力实现重写了一遍。`init_cache` 为每个块分配键和值，
`forward_cached` 用 `forward_step` 把新词元送过各个块，
`generate_cached` 则从给定的词元 id 提示出发，运行该小节中的循环。
它用 `d2l.sample_logits`（本节后面定义的采样器）抽取每个词元，
并与父类的 `generate` 相对应，我们接下来会用它来做测试。面向文本和批量提示的接口 `d2l.generate`
会在本节后面基于 `forward_cached` 构建。

```{.python .input #d2l-checkpoint-cached-path}
%%tab pytorch
@d2l.add_to_class(Qwen3GPT)  #@save
def init_cache(self, batch_size, max_len):
    """Zeroed keys and values for every block, each (blocks, batch, kv
    heads, max_len, head_dim)."""
    attn = self.blks[0].attention
    shape = (len(self.blks), batch_size, attn.num_kv_heads, max_len,
             attn.head_dim)
    p = self.token_emb.weight
    return (torch.zeros(shape, device=p.device, dtype=p.dtype),
            torch.zeros(shape, device=p.device, dtype=p.dtype))

@d2l.add_to_class(Qwen3GPT)  #@save
@torch.inference_mode()
def forward_cached(self, X, ks, vs, t):
    """Logits after the last of the new tokens X, which sit at positions
    t, t + 1, ...; writes their keys and values into the cache."""
    tables = qwen3_rope_tables(X.shape[1], self.head_width, self.rope_theta,
                               t, X.device)
    H = self.token_emb(X)
    for i, blk in enumerate(self.blks):  # the modules of blk.forward
        H = H + blk.attention.forward_step(blk.norm1(H), (ks[i], vs[i], t),
                                           tables)
        H = H + blk.ffn(blk.norm2(H))
    H = self.norm(H[:, -1])
    if hasattr(self, 'lm_head'):
        return self.lm_head(H), ks, vs
    return F.linear(H, self.token_emb.weight), ks, vs

@d2l.add_to_class(Qwen3GPT)  #@save
@torch.inference_mode()
def generate_cached(self, prefix, num_tokens, temperature=1.0, top_k=None):
    """Sample as generate does, but never recompute the prefix."""
    assert len(prefix) + num_tokens <= self.max_len, 'cache overflow'
    X = torch.tensor(prefix, device=self.token_emb.weight.device)[None]
    ks, vs = self.init_cache(1, len(prefix) + num_tokens)
    logits, ks, vs = self.forward_cached(X, ks, vs, 0)
    tokens = []
    for t in range(len(prefix), len(prefix) + num_tokens):
        tokens.append(d2l.sample_logits(logits, 'sample', temperature,
                                        k=top_k))
        if t + 1 < len(prefix) + num_tokens:  # logits for the next draw
            logits, ks, vs = self.forward_cached(tokens[-1][:, None], ks, vs,
                                                 t)
    return list(prefix) + torch.cat(tokens).tolist()
```

这个子类是否仍然计算 `d2l.GPT` 所计算的函数？让我们从唯一可以精确检验的情形开始，
在下载任何东西之前：当关闭所有 Qwen3 特有的设置时，该子类应当就是书中的模型。
单元格把一个小型 `d2l.GPT` 的权重复制到具有书中设置的 `Qwen3GPT` 中，
并按行拆分融合的 `W_qkv`。然后进行三项对比：两个模型的 logits、移植版带缓存路径与完整前向的对比，
以及两个模型写出的贪心续写。对于 logits，我们期望达到舍入误差级别或更好：
按 `W_q`、`W_k`、`W_v` 乘法得到的结果正是按 `W_qkv` 乘法得到结果的行块，其他运算都相同。
带缓存路径中注意力的求值顺序不同，因此最多只能要求舍入误差量级的一致。

```{.python .input #d2l-checkpoint-generalization}
%%tab pytorch
torch.manual_seed(0)
gpt = d2l.GPT(100, num_hiddens=64, num_heads=4, num_blks=2).eval()
port = Qwen3GPT(100, num_hiddens=64, num_heads=4, num_kv_heads=4,
                num_blks=2, qk_norm=False, rope_theta=1e4, norm_eps=1e-5,
                ffn_hidden=round(8 * 64 / 3)).eval()
state = {}
for name, W in gpt.state_dict().items():  # the fused W_qkv, split by rows
    if 'W_qkv' in name:
        for part, rows in zip(('W_q', 'W_k', 'W_v'), W.split(64)):
            state[name.replace('W_qkv', part)] = rows
    else:
        state[name] = W
port.load_state_dict(state, strict=True)
X = torch.randint(0, 100, (4, 32))
with torch.no_grad():
    book_tables = d2l.rope_tables(32, port.head_width)  # GPT's angles
    full = (port(X, tables=book_tables) - gpt(X)).abs().max().item()
    ks, vs = port.init_cache(4, 32)  # 16 tokens at once, then one by one
    steps = [port.forward_cached(X[:, :16], ks, vs, 0)[0]] + [
        port.forward_cached(X[:, t:t + 1], ks, vs, t)[0]
        for t in range(16, 32)]
    cached = (torch.stack(steps, 1) - port(X)[:, 15:]).abs().max().item()
prefix = X[0, :8].tolist()
same_greedy = (port.generate_cached(prefix, 16, top_k=1)
               == gpt.generate(prefix, 16, top_k=1))
print(f'max |logit difference| from d2l.GPT: {full:.1e}')
print(f'forward_cached against forward: {cached:.1e}')
print(f'same greedy tokens: {same_greedy}')
assert full <= 1e-5 and cached <= 1e-5 and same_greedy
```

logits 达到了逐位一致，带缓存路径与完整前向的偏差小于百万分之一的 logit，并且两个模型写出的词元完全相同。
`Qwen3GPT` 是对书中模型的推广，而不是替代：先前章节为 `d2l.GPT` 编写的代码仍可在其上运行。

构造函数的参数来自检查点的配置文件。`qwen3_gpt_kwargs` 把其字段名翻译成我们使用的名称。
同样重要的是，它会拒绝本移植尚未实现的设置：例如 Qwen3-0.6B 不使用的滑动窗口或注意力偏置，
以及该家族中的混合专家（MoE）版本和 Qwen3.5 系列成员。一个忽略未知字段的移植，很可能在不知不觉中出错。

```{.python .input #d2l-checkpoint-gpt-kwargs}
%%tab pytorch
#@save
def qwen3_gpt_kwargs(cfg):
    """Qwen3GPT's arguments from a Qwen3 configuration (a dict or a
    Transformers config); raises on settings the port does not implement.
    A dict without head_dim, tie_word_embeddings or a RoPE base gets
    Transformers' Qwen3Config defaults (128, untied, 10,000)."""
    c = cfg if isinstance(cfg, dict) else cfg.to_dict()
    kind = c.get('model_type')
    if kind == 'qwen3_moe':
        raise NotImplementedError('qwen3_moe: expert layers are not ported')
    if kind and kind.startswith('qwen3_5'):
        raise NotImplementedError(
            f'{kind}: Qwen3GPT has no Gated DeltaNet layers; '
            'load this model with d2l.load_hf')
    if kind != 'qwen3':
        raise ValueError(f'not a Qwen3 configuration: {kind!r}')
    rope = c.get('rope_parameters') or {}  # where Transformers 5 keeps theta
    for name, value in [('use_sliding_window', c.get('use_sliding_window')),
                        ('rope_scaling', c.get('rope_scaling')),
                        ('rope_type', rope.get('rope_type', 'default')
                         != 'default'),
                        ('attention_bias', c.get('attention_bias'))]:
        if value:
            raise ValueError(f'{name} is not implemented in Qwen3GPT')
    return dict(
        vocab_size=c['vocab_size'], num_hiddens=c['hidden_size'],
        num_heads=c['num_attention_heads'],
        num_kv_heads=c['num_key_value_heads'],
        num_blks=c['num_hidden_layers'], head_dim=c.get('head_dim', 128),
        qk_norm=True, rope_theta=float(c.get('rope_theta') or rope.get(
            'rope_theta', 1e4)),
        ffn_hidden=c['intermediate_size'], norm_eps=c['rms_norm_eps'],
        tie_embeddings=c.get('tie_word_embeddings', False),
        max_len=c['max_position_embeddings'], bias=False)
```

与已发布版本的第一次对照是参数数量，我们可以用三种方式得到它。首先计算移植模型的参数数量；
其次用 :numref:`sec_lm_hf_models` 中的 `d2l.config_params` 从配置计算数量；
再者对文件头中列出的各张量形状求和。Qwen3-0.6B 的文件把输出层存成了嵌入层的副本，我们要把它减去；
Qwen3-8B 则有独立的输出层。

```{.python .input #d2l-checkpoint-param-count}
%%tab pytorch
def config_json(model_id):
    """The configuration file of a pinned Hub checkpoint, as a dict."""
    with open(huggingface_hub.hf_hub_download(
            model_id, 'config.json',
            revision=d2l.HF_REVISIONS[model_id])) as f:
        return json.load(f)

cfg, cfg_8b = config_json(QWEN), config_json(QWEN_8B)
header_8b = d2l.safetensors_header(QWEN_8B)  # an index and 5 shards
print(f'{"model":7}{"port":>15}{"configuration":>15}{"header":>15}  head')
for name, c, hdr in (('0.6B', cfg, header), ('8B', cfg_8b, header_8b)):
    kwargs = qwen3_gpt_kwargs(c)
    with torch.device('meta'):
        meta_port = Qwen3GPT(**kwargs)
    in_file = sum(math.prod(shape) for shape, _ in hdr.values())
    if kwargs['tie_embeddings'] and 'lm_head.weight' in hdr:
        in_file -= math.prod(hdr['lm_head.weight'][0])  # a stored copy
    counts = d2l.num_params(meta_port), d2l.config_params(c), in_file
    print(f'{name:7}' + ''.join(f'{n:>15,}' for n in counts) + '  '
          + ('tied' if kwargs['tie_embeddings'] else 'lm_head (untied)'))
    assert counts[0] == counts[1] == counts[2]
```

两种检查点上，这三种计数都一致到最后一个参数。但这句话听起来比实际更强：因为一个矩阵和它的转置计数是一样的。
每个张量的形状是否都正确、正确的数值是否进入了正确的位置，才是权重映射要解决的问题。

## 权重映射
:label:`subsec_lm_port_name_map`

对于 GPT-2，从发布文件到我们模型的映射只是一个名称字典加上一条规则（转置）（:numref:`subsec_gpt-loading`）。
Qwen3 则需要一个名称字典，以及每层对四个张量进行的置换。:numref:`fig_lm_weight_map` 展示了这两部分。
其中大多数是直接重命名，四个标记的张量才是移植中最棘手的部分，因为弄错它们不会产生任何报错信息。

![The weight map from the checkpoint of Qwen3-0.6B (left) to `d2l.Qwen3GPT` (right). Most tensors are renamed. The rows of `q_proj` and `k_proj` and the gains of `q_norm` and `k_norm` are also permuted within each head (P), because Transformers rotates the coordinate pairs $(i, i + d_h/2)$ and the book rotates the pairs $(2i, 2i+1)$. The inset shows the permutation for one head of width $d_h = 8$.](../img/mdl-lm-pretrained-weight-map.svg)
:label:`fig_lm_weight_map`

### RoPE 的配对约定

RoPE 会把每个查询和键的坐标配对，并按与位置成比例的角度旋转（:numref:`subsec_pos-rope`）。
哪些坐标组成一对是一种约定，而模型的权重是在某一种约定下训练出来的。
书中采用相邻配对：在位置 $t$ 处的旋转 $\mathbf{R}_t$ 把 $(x_{2i}, x_{2i+1})$ 这一对旋转角度 $t\,\omega_i$。
Transformers 则把向量的前后两半配对：其旋转 $\mathbf{R}'_t$ 把 $(x_i, x_{i+d_h/2})$ 这一对旋转同样的角度。
在一种约定下训练的权重若在另一种约定下使用，就会把错误的坐标配对在一起旋转，而所有形状依然“看起来”都对。

补救的办法是在权重中一次性重排坐标。设 $\mathbf{P}$ 为把 Transformers
配对的两员移到相邻位置的置换，即 $(\mathbf{P}\mathbf{x})_{2i} = x_i$
且 $(\mathbf{P}\mathbf{x})_{2i+1} = x_{i+d_h/2}$。当 $d_h = 4$ 时，它把
$(x_0, x_1, x_2, x_3)$ 变为 $(x_0, x_2, x_1, x_3)$：Transformers 的配对
$(x_0, x_2)$ 和 $(x_1, x_3)$ 落到了书中期望的位置。
置换之后按书中方式旋转，就等价于置换之前按 Transformers 的方式旋转。
由于置换矩阵是正交的，位置 $s$ 处的查询 $\mathbf{q}$ 与位置 $t$ 处的键
$\mathbf{k}$ 的分数保持不变：

$$
\mathbf{R}_t \mathbf{P} = \mathbf{P} \mathbf{R}'_t,
\qquad
(\mathbf{R}_s \mathbf{P}\mathbf{q})^\top (\mathbf{R}_t \mathbf{P}\mathbf{k})
= (\mathbf{R}'_s \mathbf{q})^\top \mathbf{P}^\top \mathbf{P}\, \mathbf{R}'_t \mathbf{k}
= (\mathbf{R}'_s \mathbf{q})^\top (\mathbf{R}'_t \mathbf{k}).
$$
:eqlabel:`eq_lm_rope_layout`

置换后的查询和键在书中的旋转下，得到的正是 Transformers
计算的注意力分数。由于
$\mathbf{P}\mathbf{q} = (\mathbf{P}\mathbf{W}_q)\mathbf{x}$，我们只需在
每个头内置换 `q_proj` 与 `k_proj` 的行即可。

在投影与旋转之间还隔着一个操作，即 QK-norm。RMSNorm 将输入除以
坐标的均方根（任何置换都不改变它），并把每个坐标乘以各自的增益。
它仅当增益 $\boldsymbol{\gamma}$ 随坐标一起移动时才与 $\mathbf{P}$
可交换：
$\mathbf{P}\,\mathrm{RMSNorm}_{\boldsymbol{\gamma}}(\mathbf{x}) =
\mathrm{RMSNorm}_{\mathbf{P}\boldsymbol{\gamma}}(\mathbf{P}\mathbf{x})$，
因此 `q_norm` 与 `k_norm` 的增益也必须被置换。值永远不会被旋转，
`v_proj` 与 `o_proj` 保持原样。

该单元定义了置换的索引，并在带随机增益的随机查询和键上，对照
逐行写出的 Transformers 旋转，检验了 :eqref:`eq_lm_rope_layout`。
作为对照，
实验还会在增益保持文件原序的情况下重复一次。

```{.python .input #d2l-checkpoint-rope-permutation}
%%tab pytorch
#@save
def qwen3_rope_permutation(head_dim):
    """Index idx with idx[2i] = i and idx[2i + 1] = i + head_dim / 2: taking
    row idx[j] of a head's rows as row j turns Transformers' split-half
    RoPE pairs into the book's interleaved pairs."""
    half = torch.arange(head_dim // 2)
    return torch.stack([half, half + head_dim // 2], 1).flatten()

# Check: the book's rotation of permuted queries and keys gives the scores
# of Transformers' rotation, if the QK-norm gain is permuted too
def rotate_half(x, cos, sin):  # Transformers' RoPE: pairs (i, i + d_h / 2)
    x1, x2 = x.chunk(2, -1)
    cos, sin = torch.cat([cos, cos], -1), torch.cat([sin, sin], -1)
    return x * cos + torch.cat([-x2, x1], -1) * sin

print('idx for d_h = 8:', qwen3_rope_permutation(8).tolist())
torch.manual_seed(0)
d_h, T = 128, 64
idx = qwen3_rope_permutation(d_h)
q, k = torch.randn(T, d_h), torch.randn(T, d_h)
gamma = 1 + 0.5 * torch.randn(d_h)  # a QK-norm gain
norm = lambda x, g: F.rms_norm(x, (d_h,), g, 1e-6)
tables = qwen3_rope_tables(T, d_h, 1e6)  # positions 0, ..., 63
hf_scores = (rotate_half(norm(q, gamma), *tables)
             @ rotate_half(norm(k, gamma), *tables).T)
port_scores = lambda g: (d2l.rope(norm(q[:, idx], g), tables=tables)
                         @ d2l.rope(norm(k[:, idx], g), tables=tables).T)
scale = hf_scores.abs().max()
with_p, without = ((port_scores(g) - hf_scores).abs().max() / scale
                   for g in (gamma[idx], gamma))
print(f'max |score difference| / max |score|: rows and gain permuted '
      f'{with_p:.1e}, gain not permuted {without:.1e}')
assert with_p <= 1e-5 and without > 1e-2
```

输出的第一行是头宽为 8 时的索引，即 :numref:`fig_lm_weight_map` 插图
所画的情况：文件的第 0 和 4 行成为移植的第 0 和 1 行。行与增益都被
置换后，分数在 fp32 舍入意义下一致。若忘记置换增益，最大差异约为
最大分数的 80%。这是一个容易犯的错误，因为由 128 个增益组成的
向量在两种顺序下形状相同。

后面的章节深入观察注意力头时，会用到这样一个推论。移植的查询和键
坐标采用的是书中的交错顺序，因此在与从 Transformers 记录的激活
比较之前，必须先把它们置换回去。

### 严格核对与加载

`map_qwen3_state_dict` 把从文件中读出的张量变成 `Qwen3GPT` 的
状态字典。其核心是表 `layer`，它把每个已发布的名称与我们的名称
以及一个函数（`keep` 或 `permute`）配对。应用该表之后，函数会在
两个方向上核对自己的工作，任何一侧剩下的东西都会以 `KeyError`
点名。函数唯一可以丢弃的张量，是名为 `lm_head.weight` 的嵌入层
存储副本，而且只在验证它确实是副本之后才丢弃。

PyTorch 用户会问，为什么 `load_state_dict(strict=True)` 不够用。
要对一个检查点做到心中有数，需要三组比较，而严格加载只是其中
最后一组。

1. *文件对表：不剩任何张量。* 假如我们在模型和表中同样忘记了
QK-norm，严格加载仍会悄无声息地成功。只有这项检查能看见每层
两个无人索要的张量。
1. *表对文件：没有名称留空。* 它能抓住文件缺失的张量，如下面的
测试所示。
1. *生成的名称对模型的参数。* 这才是严格加载。映射器自己无法做
这项比较，因为它根据配置构建自己的表，从不接触模型。

我们把这三者合称为*严格核对*。它代价低廉，能在算出任何一个数
之前就抓住最常见的移植错误（重命名的张量、被遗忘的模块、
多出的一层）。

```{.python .input #d2l-checkpoint-map-load}
%%tab pytorch
#@save
def map_qwen3_state_dict(hf_state, cfg, rope_layout='permute'):
    """A Qwen3GPT state dict from a Transformers Qwen3 state dict. Renames
    every tensor and, per head, permutes the rows of q_proj and k_proj and
    the gains of q_norm and k_norm into the book's RoPE pairing
    (rope_layout='none' skips this). A KeyError lists every tensor not
    consumed and every key not produced."""
    assert rope_layout in ('permute', 'none'), rope_layout
    kw = qwen3_gpt_kwargs(cfg)
    d_h = kw['head_dim'] or kw['num_hiddens'] // kw['num_heads']
    idx = qwen3_rope_permutation(d_h)

    def permute(W):  # W: (heads * d_h, ...) rows, or one head's (d_h,) gains
        if rope_layout == 'none':
            return W
        return W.unflatten(0, (-1, d_h))[:, idx.to(W.device)].flatten(0, 1)

    keep = lambda W: W
    layer = {'input_layernorm': ('norm1', keep),
             'self_attn.q_proj': ('attention.W_q', permute),
             'self_attn.k_proj': ('attention.W_k', permute),
             'self_attn.v_proj': ('attention.W_v', keep),
             'self_attn.o_proj': ('attention.W_o', keep),
             'self_attn.q_norm': ('attention.q_norm', permute),
             'self_attn.k_norm': ('attention.k_norm', permute),
             'post_attention_layernorm': ('norm2', keep),
             'mlp.gate_proj': ('ffn.W_g', keep),
             'mlp.up_proj': ('ffn.W_1', keep),
             'mlp.down_proj': ('ffn.W_2', keep)}
    names = {'model.embed_tokens': ('token_emb', keep)}
    for i in range(kw['num_blks']):
        names.update({f'model.layers.{i}.{hf}': (f'blks.{i}.{ours}', f)
                      for hf, (ours, f) in layer.items()})
    names['model.norm'] = ('norm', keep)
    if not kw['tie_embeddings']:
        names['lm_head'] = ('lm_head', keep)
    left, state, missing = dict(hf_state), {}, []
    head = left.get('lm_head.weight')
    emb = left.get('model.embed_tokens.weight')
    if kw['tie_embeddings'] and head is not None:  # a stored copy of emb
        if not (head.is_meta or emb is None or torch.equal(head, emb)):
            raise ValueError('lm_head.weight differs from the tied embedding')
        del left['lm_head.weight']
    for hf, (ours, f) in names.items():
        if hf + '.weight' in left:
            state[ours + '.weight'] = f(left.pop(hf + '.weight'))
        else:
            missing.append(f'{ours}.weight (from {hf}.weight)')
    if left or missing:
        raise KeyError(f'not consumed: {sorted(left)}; '
                       f'not produced: {missing}')
    return state
```

`load_qwen3` 读取固定修订版的配置和权重文件（库函数
`d2l._qwen3_files` 负责下载），构建模型，映射权重，并返回处于
评估模式的模型。两处细节使它不必为模型分配两次内存。它在 meta
设备上构建 `Qwen3GPT`，因此构造函数不会初始化那些马上要被下一行
覆盖的权重。并且它以 `assign=True` 加载，使每个参数直接*就是*
映射后的张量。默认方式会向已有参数中拷贝，而 meta 张量没有可
拷入的存储。对拥有 80 亿参数的 Qwen3-8B 来说，这避免了先用
32 GB 随机数填充。

```{.python .input #d2l-checkpoint-load-qwen3}
%%tab pytorch
#@save
def load_qwen3(model_id='Qwen/Qwen3-0.6B', revision=None, *,
               dtype=torch.bfloat16, device=None):
    """A pinned Qwen3 checkpoint from the Hugging Face Hub as a Qwen3GPT in
    eval mode: built on the meta device, then its mapped weights assigned.
    The tokenizer is loaded separately, at model.revision."""
    from safetensors.torch import load_file  # lazy, as in load_gpt2
    revision = revision or d2l.HF_REVISIONS[model_id]
    config_file, generation_file, weight_files = d2l._qwen3_files(
        model_id, revision)
    with open(config_file) as fh:
        cfg = json.load(fh)
    with torch.device('meta'):  # shapes only: no memory is allocated
        model = Qwen3GPT(**qwen3_gpt_kwargs(cfg))
    hf_state = {}
    for path in weight_files:
        hf_state.update(load_file(path))
    device = device or d2l.try_gpu()
    state = {name: W.to(device, dtype)
             for name, W in map_qwen3_state_dict(hf_state, cfg).items()}
    # assign=True: meta tensors cannot be copied into, so take the tensors
    model.load_state_dict(state, strict=True, assign=True)
    model.hf_config, model.revision = cfg, revision
    model.generation_config = None
    if generation_file is not None:
        import transformers
        with open(generation_file) as fh:
            model.generation_config = transformers.GenerationConfig.from_dict(
                json.load(fh))
    return model.eval()
```

在加载模型之前，我们先对 Qwen3-0.6B 的发布文件运行映射器，
并在删除一个张量后再运行一次。

```{.python .input #d2l-checkpoint-strict-accounting}
%%tab pytorch
hf_state = load_file(huggingface_hub.hf_hub_download(
    QWEN, 'model.safetensors', revision=d2l.HF_REVISIONS[QWEN]))
state = map_qwen3_state_dict(hf_state, cfg)
print(f'consumed {len(hf_state)} tensors, produced {len(state)} keys')
print('stored lm_head.weight equals the embedding (dropped):', torch.equal(
    hf_state['lm_head.weight'], hf_state['model.embed_tokens.weight']))
assert (len(hf_state), len(state)) == (311, 310)
del hf_state['model.layers.3.self_attn.k_norm.weight']
try:
    map_qwen3_state_dict(hf_state, cfg)
    raise AssertionError('a missing tensor went unnoticed')
except KeyError as e:
    print('KeyError:', e.args[0].replace('; ', '\n  '))
del hf_state, state
```

文件共含 311 个张量：28 层每层 11 个、嵌入层、最终归一化层，以及
映射器验证并丢弃的嵌入层存储副本。剩下的是移植所期望的 310 个
张量。删去一个 `k_norm` 后，报错会点出无法填充的参数，既给出
我们的名称，也给出文件的名称。

## 端到端的一致性
:label:`subsec_lm_port_end_to_end`

模型加载成功了。它计算的函数与 Transformers 从同一文件算出的
函数相同吗？貌似合理的损失和流畅的文本都说明不了问题，因为
稍有偏差的移植同样两者兼备。所以我们比较 logits。

这是本节最长的部分，其六个步骤中有三个构成主线。我们先确定
“相同”应当意味着什么，并把答案化为一条规则，然后在小舍入的
fp32 下、在权重通常运行的单精度下分别应用该规则。其余三步是
支线：一条长提示解决了悬而未决的两种角度公式之争，接着对比
生成的文本，并加载两个更大的模型。

### 一个参考与一个容差

同一模型的两个正确实现不会产生相同的浮点数。它们以不同的顺序
相加、融合不同的操作、在不同的位置舍入。最直觉的检查——用
Transformers 的 logits 减去移植的并允许一个小容差——因此需要一个
数值，而手工挑的数值是站不住的。取 $10^{-3}$，这是 Transformers
自己的贡献者指南对新加入模型的要求。我们会看到它对 fp32 过松、
对 bf16 过紧。所以我们改为在更高精度下运行，实测这个容差。

从同一文件加载的三个模型各司一职，从现在起我们固定它们的
名称。移植是我们的 `Qwen3GPT`。
*fp64 参考*是以 fp64（即双精度，53 个有效位，而 fp32 是
24 个）运行的 Transformers，其结果充当精确值的替身。
而以工作精度（fp32 或 bf16）运行的 Transformers 则是那把
标尺：它展示了一个正确的程序离 fp64 参考可以有多远。

标尺需要一个决定。Transformers 有多种注意力实现，其中两种在此
至关重要。它的 *eager* 注意力把分数矩阵、softmax 和加权和写成
一个个独立的张量操作。另一种因其调用的函数而得名 SDPA，即
`F.scaled_dot_product_attention`，是移植同样使用的融合核
（:numref:`subsec_lm_hf_kernels`）。作为标尺我们选择 eager
注意力，一个理由就足以记住：它与移植不共享任何注意力代码。
在这个选择至关重要的 bf16 中，我们也打印 SDPA 的结果。只有
fp64 参考使用 SDPA，因为 eager 代码在任何精度下都以 fp32 计算
其 softmax。

```{.python .input #d2l-checkpoint-load-models}
%%tab pytorch
def release():  # return the memory of deleted models to the GPU
    gc.collect()
    torch.cuda.empty_cache()

ours32 = load_qwen3(QWEN, dtype=torch.float32, device=device)
hf32, tok = d2l.load_hf(QWEN, dtype=torch.float32,
                        attn_implementation='eager')
hf64, _ = d2l.load_hf(QWEN, dtype=torch.float64)  # SDPA keeps fp64 softmax
print(f'port: {d2l.num_params(ours32):,} parameters, a d2l.GPT: '
      f'{isinstance(ours32, d2l.GPT)}; Transformers: '
      f'{hf32.num_parameters():,}')
assert d2l.num_params(ours32) == hf32.num_parameters() == 596_049_920
```

加载报告点出了每个 Transformers 模型所用的注意力代码，移植的
参数量与 Transformers 统计的 596,049,920 一致。

设 $\mathbf{L}^{64}$ 为 fp64 参考的 logits。对工作精度 $b$（fp32 为
32，bf16 为 16），我们测量 Transformers 自己（下标 HF，代表
Hugging Face）离它们有多远，
以及我们的移植离它们有多远：

$$
e^b_\textrm{HF} = \textrm{mean}\,\bigl|\mathbf{L}^b_\textrm{HF} - \mathbf{L}^{64}\bigr|,
\qquad
e^b_\textrm{ours} = \textrm{mean}\,\bigl|\mathbf{L}^b_\textrm{ours} - \mathbf{L}^{64}\bigr|,
\qquad
\textrm{accept if } e^b_\textrm{ours} \le 1.5\, e^b_\textrm{HF}.
$$
:eqlabel:`eq_lm_port_rule`

均值遍历一条提示的所有位置和整个词表。该规则要求：在同精度下，
移植离 fp64 参考的距离不得超过 Transformers，最多容许一个因子。
因子 1.5 是一个约定，正如显著性检验中的 5%。

这 32 条提示是一个样本，换一批提示会给出另一个比值
$e^b_\textrm{ours} / e^b_\textrm{HF}$。它能差多少？我们没有第二个
样本，于是从第一个样本中重抽：对我们的 32 条提示有放回地抽取
2,000 次，每次两个误差使用相同的提示。所得比值的中央 95% 就是
我们的区间。这一做法称为*自助法*（bootstrap，
:numref:`subsec_mdl-bootstrap`）。保持配对很重要：两个误差都在
同一些提示上偏大，其比值的波动小于其中任何一个
（:numref:`subsec_mdl-paired-comparisons`）。只有整个区间不高于
1.5 时规则才*通过*，只有整个区间都高于它时才*失败*。下面的函数
只是临时版本；:numref:`sec_lm_eval_suites` 会正式处理自助法，并
构建本部分其余章节所用的版本。

```{.python .input #d2l-checkpoint-ratio-interval}
%%tab pytorch
def ratio_interval(a, b, num_samples=2000, seed=0):
    """a.mean() / b.mean() for paired per-item errors a, b, and the 95%
    percentile interval of the ratio over items resampled in pairs."""
    a, b = np.asarray(a), np.asarray(b)
    rows = np.random.default_rng(seed).integers(0, len(a),
                                                (num_samples, len(a)))
    ratios = a[rows].mean(1) / b[rows].mean(1)
    return a.mean() / b.mean(), np.percentile(ratios, [2.5, 97.5])

Rule = collections.namedtuple('Rule', 'ratio lo hi verdict')

def port_rule(e_ours, e_ref, factor=1.5):
    """The rule: passes if the whole interval of the ratio is at most
    factor, fails if it is above it, else undecided."""
    ratio, (lo, hi) = ratio_interval(e_ours, e_ref)
    verdict = ('passes' if hi <= factor else 'fails' if lo > factor
               else 'undecided')
    return Rule(ratio, lo, hi, verdict)

def rule_text(rule):
    """The ratio, its interval and the verdict, to two digits."""
    return f'{rule.ratio:.2g} [{rule.lo:.2g}, {rule.hi:.2g}] {rule.verdict}'
```

四个小助手完成测量。`logits` 读取两类模型中任一类的 logits，
`cached_logits` 则通过缓存读取 Transformers 模型的 logits，一次
一段提示。`mean_abs` 对每条提示计算 :eqref:`eq_lm_port_rule` 的
误差，
`batched_errors` 在给定的批大小下应用它。

```{.python .input #d2l-checkpoint-read-logits}
%%tab pytorch
def logits(model, X, **kwargs):
    """Logits of the port or of a Transformers model for the ids X."""
    with torch.inference_mode():
        out = model(X.to(next(model.parameters()).device), **kwargs)
    return getattr(out, 'logits', out)

def cached_logits(model, X, keep, chunk=1024):
    """The last keep logits of a Transformers model for the ids X, fed
    through its own cache chunk tokens at a time."""
    cache = None
    with torch.inference_mode():
        for s in range(0, X.shape[1], chunk):
            out = model(X[:, s:s + chunk].to(model.device), use_cache=True,
                        past_key_values=cache, logits_to_keep=keep)
            cache = out.past_key_values
    return out.logits

def mean_abs(L, R):
    """Per prompt: mean |L - R| over positions and vocabulary, in fp64."""
    return (L.double() - R.double()).abs().mean((1, 2)).cpu().numpy()

def batched_errors(model, ref, ids, batch_size):
    """mean_abs per prompt, model in batches of batch_size, ref in 4s."""
    e = []
    for X in ids.split(batch_size):
        L = logits(model, X)
        e += [mean_abs(L[j:j + 4], logits(ref, X[j:j + 4]))
              for j in range(0, len(X), 4)]
    return np.concatenate(e)
```

现在是 fp32 检验，对 32 条提示以每批四条运行。若移植正确，比值
应接近 1。该单元还打印最差的单个 logit，并测试同一批上两次运行
是否给出相同的比特。接下来是一个对照实验：在一个不触动模型的
改变下，比值会移动多少？为此，该单元以批大小 1、4 和 16 重复该
规则。

```{.python .input #d2l-checkpoint-fp32-check}
%%tab pytorch
e32_hf, e32_ours, delta32, ours_vs_hf = [], [], 0, 0
for X in ids.split(4):  # batches of 4 prompts
    L64, L_hf, L_ours = (logits(m, X) for m in (hf64, hf32, ours32))
    e32_hf.append(mean_abs(L_hf, L64))
    e32_ours.append(mean_abs(L_ours, L64))
    delta32 = max(delta32, (L_hf - L64).abs().max().item())
    ours_vs_hf = max(ours_vs_hf, (L_ours - L_hf).abs().max().item())
del L64, L_hf, L_ours  # per-batch logits: free their GPU memory
e32_hf, e32_ours = np.concatenate(e32_hf), np.concatenate(e32_ours)
rule32 = port_rule(e32_ours, e32_hf)
L1, L2 = logits(ours32, ids[:4]), logits(ours32, ids[:4])  # twice
deterministic, rerun = torch.equal(L1, L2), (L1 - L2).abs().max().item()
del L1, L2
print(f'fp32: e_HF {e32_hf.mean():.2e}, e_ours {e32_ours.mean():.2e}, '
      f'ratio {rule_text(rule32)}')
print(f'max |L_HF - L_64| {delta32:.1e}, max |L_ours - L_HF| '
      f'{ours_vs_hf:.1e}, deterministic: '
      + ('True' if deterministic else f'to within {rerun:.1e}'))
print(f'{"batch":>5}  {"ratio, Transformers in 4s":28}'
      'ratio, Transformers in the same batches')
batch_rules = {}
for b in (1, 4, 16):  # batch composition alone
    e_ours = batched_errors(ours32, hf64, ids, b)
    e_hf = batched_errors(hf32, hf64, ids, b)
    batch_rules[b] = port_rule(e_ours, e32_hf), port_rule(e_ours, e_hf)
    print(f'{b:5}  {rule_text(batch_rules[b][0]):28}'
          f'{rule_text(batch_rules[b][1])}')
if not SMALL:
    assert rule32.verdict == 'passes'
    assert all(r.verdict == 'passes' for rules in batch_rules.values()
               for r in rules)
```

两种实现平均都在 fp64 参考的 $4\times10^{-6}$ 之内。最坏情况下，
Transformers 的单个 fp32 logit 距其 fp64 值约 $10^{-4}$，移植的
logit 与 Transformers 同一 logit 的最大差异也是这个量级。移植
通过了检验，而且是确定性的：在同一批上运行两次，得到的
是相同的比特。

表格回答了批处理的问题，而答案是一个警告。它的左列只改变移植
提示的分批方式，Transformers 仍保持每批四条，比值却从约 0.8
移动到约 1.2，尽管模型是同一个。形状不同的矩阵乘积由不同的
加法序列执行，其舍入误差各不相同 :cite:`He.2025`。这里连误差的
大小都不同：一次一条提示时移植的误差比四条时小约五分之一，
十六条时则大约五分之一，原因我们尚未查明。那一列的区间只有
百分之几宽。它们本警告不了我们，因为它们是由提示的选取构造的。
区间只回答它为之构造的问题，别的什么也回答不了。

在右列中，两种实现以相同方式分批，
每个批大小下比值都约为 1：批的形状对移植的舍入做了什么，
对 Transformers 的也同样如此。
规则本应这样应用，本节其余部分也都是这样应用的。这样
因子 1.5 就留有充裕余地，而一个比值为 1.2 或 1.3 的正确
移植会逼近到令人不安的程度。
无论如何，比值的第二位数字说明不了什么。

### 长距离下的旋转角度

移植用 Transformers 的表达式 $1/\theta^{2i/d_h}$ 计算旋转频率，
而不是书中的 $\theta^{-2i/d_h}$。我们曾把这称为学究气，并许诺
要实测一次。在 fp32 中，两个表达式的舍入未必相同，
而角度等于频率乘以位置，因此频率最后一位的差异会随位置
增长。短提示止于位置 63。
要看到这个效应，我们需要那条 4,096 个词元的
长提示。

该单元先统计不同的频率个数，并打印三个位置上最大的角度差。
然后用三张不同的角度表，把长提示在移植中运行三次。输出的
`transformers` 一行是按原样构建的移植，使用 Transformers 的
公式；`book` 一行使用书中的公式；`exact` 一行以 fp64 计算角度
及其正弦余弦，只在两张表算完之后才舍入到 fp32。按常理，最
精确的角度应当表现最好。

这项测量与短提示上的有两点不同。首先，
长提示只有一条，自助法无法对提示重采样。规则应用于
最后 256 个位置上的 logits，其条目是 16 个由 16 个连续位置
组成的块：以块而非单个位置为单位，
因为相邻位置的误差并不独立。

其次，每个变体被评判两次，原因在于 Transformers 的 Qwen3 代码的
一个细节：无论模型是什么精度，它的旋转角度以及它的 RMSNorm 都
以 fp32 计算。归一化可以不管——它在每个位置上以同样的方式舍入
一个向量；角度却不能。fp64 参考携带的是 fp32 角度，所以第一列
比值以原样的 fp64 参考为基准测量所有误差，第二列则以同一模型
但给定 fp64 角度为基准。

有一点与之前一样。fp32 下的移植和 Transformers 都一次性读入
提示，因此两者分批方式相同。只有 fp64 参考经其缓存逐段读取，
而两个误差都以这同一个参考为基准，所以分段并不偏袒任何一方。

```{.python .input #d2l-checkpoint-long-prompt}
%%tab pytorch
two_i = torch.arange(0, 128, 2, dtype=torch.float32) / 128
inv_hf, inv_book = 1.0 / 1e6 ** two_i, 1e6 ** -two_i  # equal in exact math
print(f'frequencies that differ: {(inv_hf != inv_book).sum()} of 64')
print('largest angle difference at position ' + ', '.join(
    f'{p:,}: {p * (inv_hf.double() - inv_book).abs().max():.1e}'
    for p in (63, 4095, 32767)))
inv64 = 1 / 1e6 ** (torch.arange(0, 128, 2, dtype=torch.float64) / 128)

class ExactRotary(nn.Module):
    """Transformers' rotary-embedding interface, with the angles in fp64."""
    def forward(self, x, position_ids):
        a = position_ids[..., None].double() * inv64.to(x.device)
        a = torch.cat((a, a), -1)
        return a.cos().to(x.dtype), a.sin().to(x.dtype)

if long_ids is not None:  # the last 256 of 4,096 positions, 16 blocks
    X = long_ids[None]
    blocks = lambda L, R: (L.double() - R).abs().mean(-1).reshape(
        16, 16).mean(1).cpu().numpy()
    exact = torch.arange(4096, dtype=torch.float64)[:, None] * inv64
    angles = {'transformers': None,  # the port's default, qwen3_rope_tables
              'book': d2l.rope_tables(4096, 128, base=1e6),
              'exact': (exact.cos().float(), exact.sin().float())}
    L_ours = {name: logits(ours32, X, logits_to_keep=256, tables=None
                           if t is None else tuple(u.to(device) for u in t))
              for name, t in angles.items()}
    L_hf = logits(hf32, X, logits_to_keep=256)  # one pass, as the port
    L64 = cached_logits(hf64, X, 256, chunk=512)  # Transformers: fp32 angles
    rotary, hf64.model.rotary_emb = hf64.model.rotary_emb, ExactRotary()
    L64_exact = cached_logits(hf64, X, 256, chunk=512)
    hf64.model.rotary_emb = rotary  # restore the reference
    refs = (L64, L64_exact)
    e_hf = [blocks(L_hf, R).mean() for R in refs]
    print(f'long prompt: e_HF {e_hf[0]:.1e} against the reference, '
          f'{e_hf[1]:.1e} against it with exact angles')
    print(f'{"port angles":14}{"ratio, fp64":28}'
          'ratio, fp64 with exact angles')
    for name, L in L_ours.items():
        rules = [port_rule(blocks(L, R), blocks(L_hf, R)) for R in refs]
        print(f'{name:14}{rule_text(rules[0]):28}{rule_text(rules[1])}')
        if name == 'transformers':
            assert rules[0].verdict == 'passes'
    del L_ours, L_hf, L64, L64_exact
```

64 个频率中有 24 个在最后一位上不同。
于是在 64 个词元的提示末尾，角度只差百万分之几弧度，
这就是短提示区分不开两个公式的原因。在位置 4,095 处差
$2.4\times10^{-4}$；在 32,767 处——仍在此模型的上下文之内
——差 $2\times10^{-3}$。

表格的第一列是我们规则的判决，它把预期整个颠倒过来。用
Transformers 的公式，移植以约 1 的比值通过，与短提示上一样。
用书中的公式，它在约 2 处失败；而用三者中最精确的角度，它在
约 4.5 处失败。

第二列解释了这一古怪的排名。一旦 fp64 参考拥有了精确角度，三个
变体全部通过：两个公式的比值约为 1，精确角度约为四分之一。
Transformers 自己的 fp32 误差从另一面讲述了同一个故事。对照
原样的 fp64 参考它约为 $7\times10^{-6}$；对照给定精确角度的
参考则约为 $3\times10^{-5}$，是前者的四倍多。可见在 4,096 个
词元处，角度的舍入是 Transformers fp32 计算中最大的误差。fp64
参考分享着这一误差，所以我们的规则看不见它。而任何携带其他
角度的移植——包括更优的角度——都会被记上这整笔差额，仿佛
那是它自己的错误。

由此可见，第二个函数并不是学究气。书中的公式不比 Transformers
的精确度差，只是舍入的方式不同。而规则度量的是与参考实现的
一致性——连同其舍入习惯——这与精确度不是一回事。对移植而言，
一致性才是正确的目标，因为如此一来，任何残余的差异都指向一个
错误。所以要用参考实现的表达式、在其精度下计算移植的常数，
无论一次改写看起来多么无害；至于算术方式是否如你所愿，则另行
决定。

### 半精度

已发布的权重以 bf16 存储并通常以 bf16 运行，所以移植必须经得起
这种精度的考验。规则不变，取 $b = 16$，而且误差应当大得多，因为
bf16 只保留 8 个有效位，而 fp32 保留 24 个
（:numref:`sec_numerics`）。该单元还回答三个支线问题。
Transformers 的 fp32 logits 能否代替 fp64 参考，从而省去对更大
模型的 fp64 运行？现在批处理会使比值移动多少？当 Transformers
使用其默认的 SDPA 时，又会有什么变化？

```{.python .input #d2l-checkpoint-bf16-check}
%%tab pytorch
del ours32
release()
ours16 = load_qwen3(QWEN, dtype=torch.bfloat16, device=device)
hf16, _ = d2l.load_hf(QWEN, dtype=torch.bfloat16,
                      attn_implementation='eager')
e16_hf, e16_ours, e16_ours_ref32 = [], [], []
for X in ids.split(4):
    L64, L32, L_hf, L_ours = (logits(m, X)
                              for m in (hf64, hf32, hf16, ours16))
    e16_hf.append(mean_abs(L_hf, L64))
    e16_ours.append(mean_abs(L_ours, L64))
    e16_ours_ref32.append(mean_abs(L_ours, L32))
del L64, L32, L_hf, L_ours
e16_hf, e16_ours, e16_ours_ref32 = map(np.concatenate,
                                       (e16_hf, e16_ours, e16_ours_ref32))
rule16 = port_rule(e16_ours, e16_hf)
change = e16_ours_ref32.mean() / e16_ours.mean() - 1
print(f'bf16: e_HF {e16_hf.mean():.2e}, e_ours {e16_ours.mean():.2e}, '
      f'ratio {rule_text(rule16)}')
print('e_ours against the fp32 instead of the fp64 reference: relative '
      f'change {change:.1e}')
print('ratio with the port in batches of ' + ', '.join(
    f'{b}: {batched_errors(ours16, hf64, ids, b).mean() / e16_hf.mean():.2f}'
    for b in (1, 4, 16)))
hf16.set_attn_implementation('sdpa')  # Transformers' default attention
e16_sdpa = np.concatenate([mean_abs(logits(hf16, X), logits(hf64, X))
                           for X in ids.split(4)])
hf16.set_attn_implementation('eager')  # eager again, as in e16_hf
print(f'Transformers bf16 with SDPA attention: e_HF {e16_sdpa.mean():.2e}, '
      f'ratio {rule_text(port_rule(e16_ours, e16_sdpa))}')
if not SMALL:
    assert rule16.verdict == 'passes'
```

如今的误差是百分之几个 logit，比 fp32 的高出四个数量级，移植
通过了。这一下算清了手工挑选的容差 $10^{-3}$ 的账：在 fp32 中
Transformers 最差的 logit 距其 fp64 值比它近十倍；而在这里，其
平均 logit 距它五十倍之远。

第一个支线问题的答案很直白。面对这种量级的误差，Transformers
的 fp32 logits 可以顶替 fp64 参考：移植的误差只在第七位数字上
变化。下面对更大的模型我们正是利用了这一点。

比值约为 0.7，批处理使它移动百分之几。低于 1 的比值并不是移植
的优点，它反映的是两个程序在哪里舍入。eager 注意力把它的分数和
注意力权重各自舍入成 bf16 张量写入内存，而融合核不必如此。
若两侧都用融合核，即对照使用 SDPA 的 Transformers，比值升到约
0.9，可见距 1 的距离大半属于注意力代码。第二个差异在 RMSNorm。
PyTorch 的 `nn.RMSNorm` 把结果舍入到 bf16 一次；Transformers 的
归一化先舍入归一化后的向量，乘以增益之后再舍入一次。两个程序
都是对同一组权重的合法 bf16 求值，这正是规则只设单侧的原因：
它约束移植离 fp64 参考可以远多少，对更近的移植则不置一词。

### 一个解码循环通用于所有模型

logits 是逐个数比较的。要比较两个实现*写出*的文本，就必须用
同一个解码循环驱动它们，否则文本差异可能来自采样器而非
模型。`d2l.generate` 就是这个循环。它服务于移植、
Transformers 模型，以及任何把词元 id 映射到 logits 的模块，
本章后面的各节都从这里取文本。提示以字符串传入，
每条提示各输出一条
`Generation` 记录。

接下来五个单元是库代码，不打印任何东西。
其中只有两处包含思想：一个隐藏模型如何取得下一步 logits 的
函数 `step`，以及当提示被左侧填充时位置的编号方式。
跟着验证走的读者可以先跳到下一小节的贪心对比，
等到后面的章节再次调用 `d2l.generate` 时，
再回过头来读它们。

先看采样器。`truncated_probs` 与 `sample_logits` 把
:numref:`sec_decoding` 的温度、top-$k$、top-$p$ 和 min-$p$ 规则
应用于一批 logit 行。在一点上它们跟随 Transformers 而非我们的
`sample_next`：当 top-$k$ 与 top-$p$ 组合使用时，top-$p$ 在前
$k$ 名之内计量概率质量（:numref:`subsec_lm_hf_generate`），因为
随检查点附带的采样设置就是按这一约定写成的。

```{.python .input #d2l-checkpoint-sampler}
%%tab pytorch
#@save
Generation = collections.namedtuple(  # finish_reason: 'eos', 'stop', 'length'
    'Generation', 'text token_ids logprobs finish_reason')

#@save
def truncated_probs(logits, temperature=1.0, k=None, p=None, min_p=None):
    """Rows of logits (batch, vocab) -> the temperature-scaled distribution
    truncated by top-k, top-p and min-p and renormalized; ties in rank go
    to the smaller token id. As in Transformers and vLLM (and unlike
    sample_next of the book's section on decoding), top-p measures mass
    within the top k."""
    probs = F.softmax(logits.float() / temperature, -1)
    ranked, order = torch.sort(probs, dim=-1, descending=True, stable=True)
    keep = torch.full_like(order[:, :1], probs.shape[-1])  # tokens kept
    if k is not None:  # top-k: a fixed count
        keep = keep.clamp(max=k)
    if p is not None:  # top-p: the smallest head of mass at least p of
        cum = ranked.double().cumsum(-1)  # the top-k mass (1 without k)
        head = (cum < p * cum.gather(-1, keep - 1)).sum(-1, keepdim=True) + 1
        keep = torch.minimum(keep, head)
    if min_p is not None:  # min-p: a fraction of the top probability
        keep = torch.minimum(keep, (ranked >= min_p * ranked[:, :1]).sum(
            -1, keepdim=True))
    ranked = ranked * (torch.arange(probs.shape[-1], device=probs.device)
                       < keep)
    probs = torch.zeros_like(probs).scatter(-1, order, ranked)
    return probs / probs.sum(-1, keepdim=True)

#@save
def sample_logits(logits, strategy='greedy', temperature=1.0, k=None,
                  p=None, min_p=None, generator=None):
    """One token id per row of logits (batch, vocab): the argmax (ties to
    the smaller id), or a draw from truncated_probs by inverting its
    distribution function at a uniform from generator (a torch.Generator,
    or one per row)."""
    if strategy == 'greedy':
        return logits.argmax(-1)
    if strategy != 'sample':
        raise ValueError(f'unknown strategy: {strategy!r}')
    cdf = truncated_probs(logits, temperature, k, p, min_p).double().cumsum(-1)
    if isinstance(generator, (list, tuple)):  # one uniform per row
        u = torch.cat([torch.rand(1, generator=g, dtype=torch.float64)
                       for g in generator])
    else:
        u = torch.rand(len(cdf), generator=generator, dtype=torch.float64)
    u = u.to(cdf.device)[:, None] * cdf[:, -1:]  # in [0, total mass)
    return torch.searchsorted(cdf, u, right=True)[:, 0]
```

模型在如何取得下一行 logits 上各不相同。接下来三个函数各自
返回提示之后的 logits，以及一个把所选词元映射到下一步 logits
的函数 `step`。对我们的移植，`_lm_cached_steps` 先用提示填满
KV 缓存，然后一次喂入一个词元。对任何其他把词元 id 映射到
logits 的模块——包括 `d2l.GPT`——`_lm_recompute_steps` 在每一步
都重新运行整个序列。

```{.python .input #d2l-checkpoint-generate-paths}
%%tab pytorch
#@save
def _lm_cached_steps(model, ids, num_new):
    """Prefill equal-length prompts ids (lists of token ids) into the
    model's cache; returns the last logits and step(next_ids) -> logits."""
    X = torch.tensor(ids, device=model.token_emb.weight.device)
    ks, vs = model.init_cache(len(ids), X.shape[1] + num_new)
    t = X.shape[1]
    logits = model.forward_cached(X, ks, vs, 0)[0]

    def step(next_ids):  # next_ids: (batch,), at position t
        nonlocal t
        logits = model.forward_cached(next_ids[:, None], ks, vs, t)[0]
        t += 1
        return logits
    return logits, step

#@save
def _lm_recompute_steps(model, ids):
    """For any model mapping token ids to logits: each step runs the whole
    sequence again."""
    X = torch.tensor(ids, device=next(model.parameters()).device)

    def step(next_ids):
        nonlocal X
        X = torch.cat([X, next_ids[:, None]], 1)
        return model(X)[:, -1]
    return model(X)[:, -1], step
```

Transformers 模型自带缓存，并且与我们不同，还带一个注意力掩码，
因此不同长度的提示可以共享一个批。`_lm_hf_steps` 把它们在左侧
填充，这使每行的最后一个位置始终是预测的位置。旋转位置不能随
填充移动，所以该函数从每行第一个真实词元起对位置编号——即
掩码的累计计数。

```{.python .input #d2l-checkpoint-generate-hf}
%%tab pytorch
#@save
def _lm_hf_steps(model, ids, pad_id):
    """Prompts of any lengths through a Transformers model and its cache:
    padded on the left, with positions counted from each prompt's first
    token, and logits computed at the last position only."""
    T = max(map(len, ids))
    X = torch.tensor([[pad_id] * (T - len(r)) + r for r in ids],
                     device=model.device)
    mask = torch.tensor([[0] * (T - len(r)) + [1] * len(r) for r in ids],
                        device=model.device)
    cache = None

    def run(X):
        nonlocal cache
        pos = (mask.cumsum(-1) - 1).masked_fill(mask == 0, 1)[:, -X.shape[1]:]
        out = model(input_ids=X, attention_mask=mask, position_ids=pos,
                    past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = out.past_key_values
        return out.logits[:, -1]

    def step(next_ids):
        nonlocal mask
        mask = torch.cat([mask, mask.new_ones(len(ids), 1)], 1)
        return run(next_ids[:, None])
    return run(X), step
```

最后两个单元为一行收尾并驱动循环。`_lm_finish` 记录一行结束的
原因。`generate` 选择路径，把提示分批（对不带掩码的模型按等长
分组），并运行循环：采样、记录、前进一步。未展示的库助手提供
其参数的默认值，经分词器的模板渲染对话提示，并设置随机流。

```{.python .input #d2l-checkpoint-finish}
%%tab pytorch
#@save
def _lm_finish(tokens, logprobs, tokenizer, eos_ids, stop):
    """One row's Generation: a final end token is dropped, and the text is
    cut before the first stop string."""
    reason = 'length'
    if tokens and tokens[-1] in eos_ids:
        tokens, reason = tokens[:-1], 'eos'
    text = tokenizer.decode(tokens)
    cuts = [text.find(s) for s in stop or () if s in text]
    if cuts:
        text, reason = text[:min(cuts)], 'stop'
    if logprobs is not None:
        logprobs = logprobs[:len(tokens)]
    return Generation(text, tokens, logprobs, reason)
```

```{.python .input #d2l-checkpoint-generate}
%%tab pytorch
#@save
@torch.inference_mode()
def generate(model, tokenizer, prompts, max_new_tokens=None, *,
             strategy='greedy', temperature=1.0, k=None, p=None, min_p=None,
             seed=0, eos_token_ids=None, stop=None, chat=False,
             enable_thinking=None, return_logprobs=False, batch_size=8):
    """Continue each prompt (a string, or with chat=True also a list of
    messages) and return one Generation per prompt, in input order.
    strategy is 'greedy' or 'sample' (with truncated_probs's temperature,
    k, p and min_p). stop and eos_token_ids take one item or a list. seed
    is an int or a torch.Generator (one stream for the call) or a list of
    one int per prompt (each prompt's draws then depend only on its seed).
    A sampled text can still depend on the batch: batch and padding change
    the logits by rounding, which can flip a near-tie."""
    max_new_tokens, eos_ids, stop = d2l._lm_stopping(
        model, tokenizer, max_new_tokens, eos_token_ids, stop)
    ids = d2l._lm_prompt_ids(tokenizer, prompts, chat, enable_thinking)
    generators = d2l._lm_generators(seed, len(ids))
    hf = sys.modules.get('transformers')  # loaded if model is one of its
    if hf is not None and isinstance(d2l._lm_unwrap(model),
                                     hf.PreTrainedModel):
        pad = getattr(tokenizer, 'pad_token_id', None) or 0
        start = lambda rows: _lm_hf_steps(model, rows, pad)
        groups = [list(range(len(ids)))]  # left padding: input order
    else:  # no attention mask: batch only prompts of equal length
        if hasattr(model, 'forward_cached'):
            start = lambda rows: _lm_cached_steps(model, rows, max_new_tokens)
        else:
            start = lambda rows: _lm_recompute_steps(model, rows)
        groups = [[i for i in range(len(ids)) if len(ids[i]) == n]
                  for n in sorted({len(r) for r in ids})]
    out = [None] * len(ids)
    for rows in (g[j:j + batch_size] for g in groups
                 for j in range(0, len(g), batch_size)):
        logits, step = start([ids[i] for i in rows])
        gen = generators(rows)
        tokens = [[] for _ in rows]
        logprobs = [[] for _ in rows] if return_logprobs else None
        active = set(range(len(rows)))
        for n in range(max_new_tokens):
            nxt = sample_logits(logits, strategy, temperature, k, p, min_p,
                                gen)
            if return_logprobs:  # under the untruncated distribution
                lp = F.log_softmax(logits.float(), -1).gather(
                    -1, nxt[:, None])[:, 0].tolist()
            for j, token in enumerate(nxt.tolist()):
                if j in active:
                    tokens[j].append(token)
                    if return_logprobs:
                        logprobs[j].append(lp[j])
                    text = tokenizer.decode(tokens[j]) if stop else ''
                    if token in eos_ids or any(s in text for s in stop or ()):
                        active.discard(j)
            if not active or n == max_new_tokens - 1:
                break
            logits = step(nxt)
        for j, i in enumerate(rows):
            out[i] = _lm_finish(tokens[j], logprobs and logprobs[j],
                                tokenizer, eos_ids, stop)
    return out
```

### 贪心一致性与毫厘之差

与 logits 的比较相比，贪心文本的比较还能增加什么？它毫不留情，
因为一个不同的词元会改变其后的所有内容。但它并不灵敏：词元
只在两个最优候选几乎相等的地方才会改变，而移植完全可能
在它很少发生的情况下出错。
我们用它达成两个更窄的目的：
以 Transformers 自己的 `generate` 方法检验我们的解码循环，
并看看单凭舍入会对文本造成什么。

我们对 28 条文本提示，用四个模型——fp32 与 bf16 下的移植和
Transformers——各生成 64 个词元。在两段续写出现分歧的地方，该
单元查出第一个分歧词元处 Transformers 最大的两个 fp32 logits
之间的差距。若移植正确，差异只可能出现在*毫厘之差*（near-tie）
处，即该差距与舍入误差同一量级。在 fp32 中这是低于约 $10^{-4}$
的差距，很少见；在 bf16 中是 0.05 左右的差距，很常见。

```{.python .input #d2l-checkpoint-greedy}
%%tab pytorch
del hf64
release()
ours32 = load_qwen3(QWEN, dtype=torch.float32, device=device)
models = {'ours32': ours32, 'hf32': hf32, 'ours16': ours16, 'hf16': hf16}
gen = {name: [g.token_ids for g in generate(m, tok, texts, NEW_TOKENS)]
       for name, m in models.items()}
eos, agree = set(hf32.generation_config.eos_token_id), 0
for s in range(0, len(texts), 8):  # Transformers' own greedy loop
    batch = tok(texts[s:s + 8], padding=True, padding_side='left',
                return_tensors='pt').to(device)
    with torch.inference_mode():
        out = hf32.generate(**batch, do_sample=False,
                            max_new_tokens=NEW_TOKENS)
    for row, ours in zip(out[:, batch['input_ids'].shape[1]:].tolist(),
                         gen['hf32'][s:s + 8]):
        agree += row[:next((i for i, t in enumerate(row) if t in eos),
                           len(row))] == ours
print(f'generate on hf32 equals hf32.generate: {agree} of {len(texts)}')
assert agree == len(texts)

def first_split(a, b):
    """Index of the first token where two continuations differ, or None."""
    return None if a == b else next(
        (i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a),
                                                                len(b)))

def top2_gap(model, tokenizer, text, tokens):
    """The gap between the two largest logits after text and tokens."""
    X = torch.tensor([tokenizer(text, add_special_tokens=False).input_ids
                      + tokens])
    top = logits(model, X)[0, -1].float().topk(2).values
    return (top[0] - top[1]).item()

ref, bf16_error = gen['hf32'], e16_hf.mean()  # Transformers' bf16 error
for name in ('ours32', 'ours16', 'hf16'):
    split = [first_split(g, r) for g, r in zip(gen[name], ref)]
    diverged = [(i, n) for i, n in enumerate(split) if n is not None]
    gaps = [top2_gap(hf32, tok, texts[i], ref[i][:n])
            for i, n in diverged]
    print(f'{name}: {len(texts) - len(diverged)} of {len(texts)} identical '
          f'to hf32 over {NEW_TOKENS} tokens')
    if diverged:  # where the others first differ, and how close a tie
        print(f'  the others first differ at token '
              f'{np.median([n for _, n in diverged]):g} (median); top-2 gap '
              f'there {min(gaps):.1e} to {max(gaps):.1e},')
        print(f'  below the bf16 logit error ({bf16_error:.1e}) for '
              f'{sum(g < bf16_error for g in gaps)} of {len(gaps)}')
    if name == 'ours32':  # in fp32 only a near-tie may flip a token
        for (i, n), g in zip(diverged, gaps):
            print(f'  prompt {i}: token {n}, near-tie {g < 10 * delta32}')
        assert all(g < 10 * delta32 for g in gaps)
```

我们的循环在全部 28 条提示上复现了 Transformers 的贪心循环，
且在 fp32 下移植在每一条上写出的 64 个词元都与 Transformers
相同。在 bf16 下，约一半的续写会在中途偏离 fp32 文本，移植与
Transformers 皆是如此，而分道的续写中又有一半在前二十个词元内
就已分道。这两个计数取决于批处理，并不能给实现排出高下。要紧
的是分道处的差距：在超过一半的情况中它小于 0.05 的平均 bf16
logit 误差，且从不超过约 0.2。正如 fp32 的运行所示，单个 logit
的误差可以远大于均值。这就是 bf16 推断的本性：同一个模型，凡
两个词元几乎打平之处都交由舍入决断。凡逐词元比较两次 bf16
运行的人——无论是两个库、两种批大小还是两块 GPU——都应当
先看看差距，再去怀疑有 bug。

一致性确立之后，我们让移植通过对话模板回答两个问题，并关闭
模板的思考模式（:numref:`sec_lm_hf_models`）。模型卡为带
思考与不带思考的回复各推荐一组采样设置。检查点的
`generation_config.json` 中的默认值是第一组，
因此该单元自己传入第二组：
温度 0.7、top-$k$ 为 20，
top-$p$ 为 0.8。

```{.python .input #d2l-checkpoint-chat}
%%tab pytorch
questions = ['What does a key-value cache store, in one sentence?',
             'Name two differences between a base model and a chat model.']
for q, g in zip(questions, generate(  # the card's settings without thinking
        ours16, tok, questions, 32 if SMALL else 128, chat=True,
        enable_thinking=False, strategy='sample', temperature=0.7, k=20,
        p=0.8, seed=0)):
    print(q)
    for line in g.text.splitlines():  # the reply, wrapped
        if line.strip():
            d2l.print_wrapped('  ' + line, width=96)
    print(f'  ({g.finish_reason})')
```

回答很流畅，而第一个回答其实答非所问。没有任何东西告诉这个
规模的模型，我们指的是 :numref:`sec_kv-cache` 的缓存而非键值
存储；而一个正确的移植，会把模型的误解连同其能力一样忠实地
复现出来。

### 更大的检查点

同一个加载器也服务于这个家族的其他成员。对 Qwen3-1.7B-Base，
我们用 Transformers 的 fp32 logits 代替 fp64 参考来重复 bf16
规则——上面的 bf16 结果允许这样做。Qwen3-8B 带有 16 GB 的
bf16 权重，超出了我们想在此加载的规模，但它的结构可以在不碰其
数值的情况下接受检验。我们按文件头列出的形状创建 meta 张量，
映射它们，并把它们赋给一个由其配置构建的 `Qwen3GPT`。

```{.python .input #d2l-checkpoint-ladder}
%%tab pytorch
del models, ours32, hf32, ours16, hf16  # models held them too
release()
if not SMALL:  # Qwen3-1.7B-Base: fp32 reference logits kept on the CPU
    hf32, _ = d2l.load_hf(QWEN_17B_BASE, dtype=torch.float32,
                          attn_implementation='eager')
    ref = [logits(hf32, X).cpu() for X in ids.split(4)]
    del hf32
    release()
    hf16, _ = d2l.load_hf(QWEN_17B_BASE, dtype=torch.bfloat16,
                          attn_implementation='eager')
    ours16 = load_qwen3(QWEN_17B_BASE, dtype=torch.bfloat16, device=device)
    e = {name: np.concatenate([mean_abs(logits(m, X), R.to(device))
                               for X, R in zip(ids.split(4), ref)])
         for name, m in (('hf', hf16), ('ours', ours16))}
    rule = port_rule(e['ours'], e['hf'])
    print(f'Qwen3-1.7B-Base, bf16, {len(ids)} prompts: ratio '
          f'{rule_text(rule)}')
    assert rule.verdict == 'passes'
    del hf16, ours16, ref
    release()
# Qwen3-8B: meta tensors with the header's shapes, mapped and assigned
dtypes = {'BF16': torch.bfloat16, 'F16': torch.float16, 'F32': torch.float32}
meta = {name: torch.empty(shape, dtype=dtypes[dtype], device='meta')
        for name, (shape, dtype) in header_8b.items()}
with torch.device('meta'):
    port_8b = Qwen3GPT(**qwen3_gpt_kwargs(cfg_8b))
state_8b = map_qwen3_state_dict(meta, cfg_8b)
port_8b.load_state_dict(state_8b, strict=True, assign=True)
print(f'Qwen3-8B dry run: {len(meta)} tensors consumed, {len(state_8b)} '
      f'keys produced, untied lm_head: {"lm_head.weight" in state_8b}, '
      f'all on meta: {all(p.is_meta for p in port_8b.parameters())}')
assert len(meta) == len(state_8b) and hasattr(port_8b, 'lm_head')
```

1.7B 模型以约 0.9 的比值通过了对照 eager 注意力的检验。对 0.6B
模型，同样的对比给出约 0.7。我们未曾深究这一差异；规则是单侧
的，它不会追问。8B 模型的干运行消费了全部 399 个张量，其独立的
输出层也包括在内。干运行能证明名称与形状都吻合，却证明不了
任何关于数值的事，一个被遗忘的置换也能通过它。

## 定位一个失败的移植
:label:`subsec_lm_port_layerwise`

假设 logit 规则失败了。它只能告诉我们有问题，藏在 310 个张量和
十几项设置的某处。然而 transformer 是一个层序列，误差不可能在
造成它的那一层之前出现。按执行顺序把移植的中间结果与 fp64
参考的相比较，就能找出那个层。

### 每层的相对误差

我们在每个块中按计算顺序记录四个张量：注意力的输出
（`attn_out`）、加上该输出之后的残差流（`resid_mid`）、前馈网络
的输出（`mlp_out`），以及块之后的流（`resid_post`）。
`collect_hiddens` 用前向钩子捕获它们，`layer_errors` 对每条提示、
每个层和每个捕获点，计算每个被捕获张量 $\mathbf{A}$ 相对 fp64
参考 $\mathbf{A}^{64}$ 的相对误差 $\|\mathbf{A} - \mathbf{A}^{64}\|_F /
\|\mathbf{A}^{64}\|_F$。这一度量是相对的，因为流从第一个块到最后
一个块会增长几个数量级。

范数在位置 1 到 $T-1$ 上取。位置 0 被排除，有两个原因。其一，
第一个词元是 :numref:`subsec_kv-cache-sinks` 所说的注意力汇
（attention sink），是各头在无物可读时倾注其权重的位置，在这个
模型的大多数块中，它的隐藏状态远大于其他所有位置，单凭它就能
左右 Frobenius 范数。其二，第一个词元只注意它自己，其注意力
输出不依赖查询或键，二者之中任何一处的 bug 都不会影响它。

还剩一个定义，也是最该记住的一个。`first_divergence` 返回执行
顺序中第一个使提示上的中位误差超过某个*地板*十倍的层和捕获点：
地板即正确实现在同一点、同精度下的误差。

```{.python .input #d2l-checkpoint-hooks}
%%tab pytorch
#@save
_HIDDEN_POINTS = ('attn_out', 'resid_mid', 'mlp_out', 'resid_post')

#@save
def collect_hiddens(model, input_ids):
    """Per layer, in execution order: the attention output, the residual
    stream after it, the FFN output, and the stream after the block; each
    (layers, batch, T, d) on the CPU, fp64 for an fp64 model, else fp32.
    model is a d2l.GPT or a Transformers Qwen3 model."""
    if isinstance(model, d2l.GPT):
        layers = [(b.attention, b.norm2, b.ffn, b) for b in model.blks]
    else:  # Transformers: attention, second norm and MLP of each layer
        layers = [(b.self_attn, b.post_attention_layernorm, b.mlp, b)
                  for b in model.model.layers]
    dtype = (torch.float64 if next(model.parameters()).dtype == torch.float64
             else torch.float32)
    caps = {name: [] for name in _HIDDEN_POINTS}

    def save(name, x):  # Transformers modules may return tuples
        x = x[0] if isinstance(x, tuple) else x
        caps[name].append(x.detach().to('cpu', dtype))

    handles = []
    try:
        for attn, norm2, ffn, blk in layers:
            handles += [
                attn.register_forward_hook(
                    lambda m, a, y: save('attn_out', y)),
                norm2.register_forward_pre_hook(  # the stream entering norm2
                    lambda m, a: save('resid_mid', a[0])),
                ffn.register_forward_hook(lambda m, a, y: save('mlp_out', y)),
                blk.register_forward_hook(
                    lambda m, a, y: save('resid_post', y))]
        with torch.inference_mode():
            model(input_ids)
    finally:
        for handle in handles:
            handle.remove()
    return {name: torch.stack(caps[name]) for name in _HIDDEN_POINTS}

#@save
def layer_errors(ref, ours, skip_first=1):
    """Relative Frobenius error of each capture of collect_hiddens against a
    reference over positions skip_first, ..., T - 1, per layer, capture
    point and prompt: an array (layers, 4, batch)."""
    errors = []
    for name in _HIDDEN_POINTS:
        r, o = (u[:, :, skip_first:].double().flatten(2)
                for u in (ref[name], ours[name]))
        errors.append(((o - r).norm(dim=-1) / r.norm(dim=-1)).numpy())
    return np.stack(errors, 1)

#@save
def first_divergence(errors, floor, factor=10.0):
    """The first (layer, capture point) in execution order whose median
    error over prompts exceeds factor times the median floor there (the
    clean port's error); None if there is none."""
    above = np.median(errors, -1) > factor * np.median(floor, -1)
    if not above.any():
        return None
    layer, point = np.argwhere(above)[0]  # row-major: layer by layer
    return int(layer), _HIDDEN_POINTS[point]
```

对正确的移植，我们预期没有发散：它的误差应当在每一层都与
Transformers 自身的相当。该单元在两种精度下测量两个实现。它
打印 28 个块中五个块之后的流的误差，然后打印所有层和捕获点上
移植中位误差与 Transformers 中位误差之比的范围。凡比值离开
0.5 到 2 这个带（上下各两倍）之处，该行会点名这些层及其偏向的
一侧。与之前一样，移植也以批 1 和 16 运行，并在 bf16 下与使用
SDPA 的 Transformers 比较。

```{.python .input #d2l-checkpoint-layer-errors}
%%tab pytorch
def errors_against(ref_model, models, ids, batch_size=4):
    """layer_errors of each model against ref_model on the ids, in batches
    of batch_size: a dict of arrays (layers, capture points, prompts)."""
    errors = {name: [] for name in models}
    for X in ids.split(batch_size):
        X = X.to(next(ref_model.parameters()).device)
        ref = collect_hiddens(ref_model, X)
        for name, m in models.items():
            errors[name].append(layer_errors(ref, collect_hiddens(m, X)))
    return {name: np.concatenate(e, -1) for name, e in errors.items()}

hf64, _ = d2l.load_hf(QWEN, dtype=torch.float64)
err, err_batch = {}, {}  # err_batch[bits, b]: the port in batches of b
for dtype, bits in ((torch.float32, 32), (torch.bfloat16, 16)):
    ours = load_qwen3(QWEN, dtype=dtype, device=device)
    hf, _ = d2l.load_hf(QWEN, dtype=dtype, attn_implementation='eager')
    err.update(errors_against(hf64, {f'ours{bits}': ours, f'hf{bits}': hf},
                              ids))
    for b in (1, 16):  # batch composition alone
        err_batch[bits, b] = errors_against(hf64, {'': ours}, ids, b)['']
    if bits == 16:  # Transformers' default attention instead of eager
        hf.set_attn_implementation('sdpa')
        err_sdpa16 = errors_against(hf64, {'': hf}, ids)['']
    del ours, hf
    release()
median = {k: np.median(e, -1) for k, e in err.items()}  # (layers, points)
layers = [0, 7, 14, 21, len(median['ours32']) - 1]
print('median relative error of resid_post at layer')
print(' ' * 6 + ''.join(f'{l:>9}' for l in layers))
for k, m in median.items():
    print(f'{k:6}' + ''.join(f'{m[l, 3]:9.1e}' for l in layers))

def ratio_range(e_ours, e_hf):
    """Port over Transformers, medians over prompts: its range over every
    layer and point, and the layers where it falls below 0.5 or rises
    above 2."""
    r = np.median(e_ours, -1) / np.median(e_hf, -1)
    low = sorted(set(np.nonzero(r < 0.5)[0].tolist()))
    high = sorted(set(np.nonzero(r > 2)[0].tolist()))
    return (f'{r.min():.2f} to {r.max():.2f}'
            + (f', below 0.5 at layers {low}' if low else '')
            + (f', above 2 at layers {high}' if high else ''))

print('port / Transformers (eager) over every layer and point')
for bits, name in ((32, 'fp32'), (16, 'bf16')):
    for b, e in ((1, err_batch[bits, 1]), (4, err[f'ours{bits}']),
                 (16, err_batch[bits, 16])):
        print(f'{name}, port in batches of {b:2}: '
              + ratio_range(e, err[f'hf{bits}']))
print('bf16, Transformers with SDPA:   '
      + ratio_range(err['ours16'], err_sdpa16))
```

在 fp32 下，两种实现从第一个块到最后一个块都保持在 $10^{-6}$
附近，其比值在每一层、每个捕获点和每个批大小下都待在带内。
移植自始至终与 Transformers 一致。

在 bf16 下误差接近 $10^{-2}$，且在每一层都是移植的误差更小：
前几层约为 Transformers eager 代码的一半，某些捕获点略低于
一半，最后一层约为四分之三。输出把它列为低于 0.5 的，正是这些
前几层。这个清单并不是警报。在这些层中，移植比 eager 注意力更
接近 fp64 参考，正如 bf16 logits 中那样，原因也相同。对照使用
SDPA 的 Transformers，每个比值都落在约 0.85 到 0.95 之间。于是
在每一层，bf16 移植离 fp64 参考都不比 Transformers 的两种注意力
实现更远。

输出的 fp32 各行还承担第二项工作，而对后文来说它是更重要的一
项。手握失败移植的人，并没有正确的移植可用来测量地板。所幸
fp32 下的 Transformers 触手可及，而且无论提示如何分批，它在每
一层、每个捕获点上对照 fp64 参考的误差都在正确移植的两倍
之内。Transformers 自己就可以充当地板。

### 五个移植 bug

要看这种方法如何工作，我们需要会失败的移植。我们制造五个，每个
只靠一个疲惫的程序员可能犯下的小改动，且每一个都选得让严格
核对看不出来。每个张量仍被消费，每个形状仍然吻合。

- **B1** 跳过 :eqref:`eq_lm_rope_layout` 的 RoPE 置换。
- **B2** 把 RoPE 基数留在书中的 $10^4$。
- **B3** 互换每个前馈网络的门控和上投影，
两个形状相同的矩阵。
- **B4** 按名称按字符串排序的顺序枚举各层，于是 `layers.10` 跟在
`layers.1` 之后，块 2 得到的是层 10 的权重。
- **B5** 在每个归一化层中把 $\epsilon$ 留在书中的 $10^{-5}$。

彻底忘记 QK-norm 不在清单之内，因为正如所见，核对会立刻拒绝
它：`q_norm` 与 `k_norm` 的增益会留在那里无人消费。该单元把每个
变体构建为一个状态字典加一组改动后的构造参数，与正确移植
并列；表格把后者称为*干净的*（clean）。

```{.python .input #d2l-checkpoint-bug-states}
%%tab pytorch
def build(state, cfg, dtype, device, **changes):
    """A Qwen3GPT with some arguments changed and its weights assigned from
    state; load_state_dict(strict=True) does the strict accounting."""
    with torch.device('meta'):
        model = Qwen3GPT(**{**qwen3_gpt_kwargs(cfg), **changes})
    model.load_state_dict({k: v.to(device, dtype) for k, v in state.items()},
                          strict=True, assign=True)
    return model.eval()

def swap_gate_up(state):
    """The gate projection's weights in W_1, the up projection's in W_g."""
    swap = {'W_g': 'W_1', 'W_1': 'W_g'}
    return {'.'.join(swap.get(part, part) for part in k.split('.')): v
            for k, v in state.items()}

def reorder_blocks(state, order):
    """Block j gets the weights of layer order[j]."""
    renamed = {}
    for k, v in state.items():
        parts = k.split('.')
        if parts[0] == 'blks':
            parts[1] = str(order.index(int(parts[1])))
        renamed['.'.join(parts)] = v
    return renamed

hf_state = load_file(huggingface_hub.hf_hub_download(
    QWEN, 'model.safetensors', revision=d2l.HF_REVISIONS[QWEN]))
clean = map_qwen3_state_dict(hf_state, cfg)
order = sorted(range(cfg['num_hidden_layers']), key=str)  # 0, 1, 10, ...
bugs = {  # name: (state dict, changed arguments of Qwen3GPT)
    'clean': (clean, {}),
    'B1 RoPE rows not permuted': (
        map_qwen3_state_dict(hf_state, cfg, rope_layout='none'), {}),
    'B2 rope_theta 1e4': (clean, {'rope_theta': 1e4}),
    'B3 gate and up swapped': (swap_gate_up(clean), {}),
    'B4 layers in string order': (reorder_blocks(clean, order), {}),
    'B5 every epsilon 1e-5': (clean, {'norm_eps': 1e-5})}
del hf_state
```

每个 bug 应当最先在哪里显形？B1 和 B2 作用于第一个注意力层，
B5 作用于其前的归一化层，因此三者都应当在第 0 块的注意力输出
处发散，那是我们捕获的第一个点。B3 不碰注意力，所以它应当最先
在第 0 块的第三个捕获点——前馈网络的输出——处发散。B4 是最有
启发性的：块 0 和 1 持有正确的权重，因此这个移植应当精确到最后
一位，直到块 2 的注意力为止。

对每个变体，该单元报告首次发散的位置及该处误差相对地板的
倍数。我们确实拥有一个正确的移植，所以该单元取它的 fp32 误差
作为地板。移植者则会取 Transformers 的，因此该单元以那个地板
重复搜索，并统计答案保持不变的移植个数。表格附上两条 logit
规则的判决。它的最后一列自问一问：在 32 条提示的 2,048 个位置
中，变体的最可能下一词元与 fp64 参考一致的有多少个？

```{.python .input #d2l-checkpoint-bugs}
%%tab pytorch
floor, found = err['ours32'], {}  # floor: the clean port's layer errors
for name, (state, changes) in bugs.items():
    bug32, bug16 = (build(state, cfg, dtype, device, **changes)
                    for dtype in (torch.float32, torch.bfloat16))
    errors, e32, e16, top1 = [], [], [], 0
    for X in ids.split(4):
        X = X.to(device)
        errors.append(layer_errors(collect_hiddens(hf64, X),
                                   collect_hiddens(bug32, X)))
        L64, L32 = logits(hf64, X), logits(bug32, X)
        e32.append(mean_abs(L32, L64))
        e16.append(mean_abs(logits(bug16, X), L64))
        top1 += (L32.argmax(-1) == L64.argmax(-1)).sum().item()
    del bug32, bug16, L64, L32
    release()
    errors = np.concatenate(errors, -1)  # (layers, points, prompts)
    e32, e16 = np.concatenate(e32), np.concatenate(e16)
    found[name] = dict(errors=errors, where=first_divergence(errors, floor),
                       rules=(port_rule(e32, e32_hf), port_rule(e16, e16_hf)),
                       e16=e16, top1=top1)
del hf64
release()
print('every state dict passes strict accounting (load_state_dict)')
print(f'{"":26}{"diverges at":14}{"x clean":>9}  {"fp32 rule":15}'
      f'{"bf16 rule":15}top-1 of {ids.numel():,}')
for name, f in found.items():
    there, times = 'none', '-'
    if f['where'] is not None:
        layer, point = f['where']
        j = _HIDDEN_POINTS.index(point)
        over = np.median(f['errors'][layer, j]) / np.median(floor[layer, j])
        there, times = f'{layer}, {point}', f'{over:.2g}'
    print(f'{name:26}{there:14}{times:>9}  ' + ''.join(
        f'{f"{r.ratio:.2g} {r.verdict}":15}' for r in f['rules'])
        + f'{f["top1"]:>5}')
same = {name: first_divergence(f['errors'], err['hf32']) == f['where']
        for name, f in found.items()}  # the floor a porter has
print('the same first divergence with Transformers fp32 as the floor: '
      f'{sum(same.values())} of {len(same)}')
b4 = found['B4 layers in string order']
exact = np.array_equal(b4['errors'][:2], found['clean']['errors'][:2])
print(f'B4: blocks 0 and 1 bitwise equal to the clean port: {exact}')
# blocks 0 and 1 are correct; bitwise only on a deterministic device
assert b4['where'] == (2, 'attn_out') and (exact or not deterministic)
assert found['clean']['where'] is None
if not SMALL:  # the clean port passes both logit rules, B1-B4 fail both
    assert all(r.verdict == 'passes' for r in found['clean']['rules'])
    assert all(r.verdict == 'fails' for name, f in found.items()
               if name[:2] in ('B1', 'B2', 'B3', 'B4') for r in f['rules'])
```

每个预言都成立。每个 bug 都在它首次起作用之处最先发散，且其
误差在该处比干净移植高四到六个数量级。因此，无论是十倍这个
阈值还是地板，都不是微妙的选择。尤其移植者手头那个地板同样
好用：以 fp32 下的 Transformers 代替干净移植，输出为全部六个
移植——包括干净移植的“无处”——报告了相同的首次发散位置。事情
不可能不是这样：fp32 下的 Transformers 在每一层都在干净移植的
两倍之内，而面对四个数量级，两倍根本无关紧要。前四个 bug 也
在两条 logit 规则上双双失败，fp32 规则下比值高于 $10^5$，bf16
规则下比值在 11 到 77 之间。

最后一列显示了文本能证明的东西何其少。带着错误的 RoPE 基数，
B2 在五分之四的位置上，其最可能下一词元仍与 fp64 参考一致。
若只凭少数采样句子评判，这样的移植很容易通过。B5 在 2,048 个
位置中只有不到十个不一致，几乎不比干净移植更频繁。流畅的文本
表明移植的大部分是对的，而移植必须处处都对。

### Logit 检验的局限

B5 与其他 bug 不同。fp32 规则在约 2,000 的比值处拒绝它。bf16
规则在 0.77 的比值处接受它，旁边是干净移植的 0.73。为什么错误
的 $\epsilon$ 在 bf16 中不可见？既然 $\epsilon$ 只是为数值安全
而加的一个小数，它又为什么重要？

RMSNorm 将输入 $\mathbf{x}$ 除以 $\sqrt{m + \epsilon}$，其中 $m$
是 $\mathbf{x}$ 各坐标的均方。把 $\epsilon$ 换成 $\epsilon'$ 会把
输出按 $\sqrt{(m + \epsilon)/(m + \epsilon')}$ 重新缩放。当
$m \gg \epsilon'$ 时，这是一个约为

$$\frac{\epsilon' - \epsilon}{2m}.$$

的相对变化。

错误的 $\epsilon$ 在输入大的地方无害，在输入小的地方要紧。该
单元打印第一个和最后一个块中每个归一化层输入处的 $m$，以及
评判 B5 所需的那些数字。

```{.python .input #d2l-checkpoint-b5}
%%tab pytorch
def mean_square(m, key):  # a hook: mean of x^2 per token, its median
    def hook(module, args):  # over the tokens after the first
        m[key] = (args[0][:, 1:].float() ** 2).mean(-1).median().item()
    return hook

clean32, m = build(clean, cfg, torch.float32, device), {}
norms, last = ('norm1', 'q_norm', 'k_norm', 'norm2'), len(clean32.blks) - 1
for layer in (0, last):  # the input of every norm of the first, last block
    blk = clean32.blks[layer]
    for n, module in zip(norms, (blk.norm1, blk.attention.q_norm,
                                 blk.attention.k_norm, blk.norm2)):
        module.register_forward_pre_hook(mean_square(m, (layer, n)))
logits(clean32, ids[:4])
del clean32, clean
release()
print('m, the mean square of the input of each norm (clean port, fp32)')
print(f'{"layer":>5}' + ''.join(f'{n:>9}' for n in norms))
for layer in (0, last):
    print(f'{layer:5}' + ''.join(f'{m[layer, n]:9.1e}' for n in norms))
b5, ok = found['B5 every epsilon 1e-5'], found['clean']
print(f'median relative error of resid_post at layer 0 and layer {last}')
for name, e in (('B5, fp32', b5['errors']), ('clean, fp32', ok['errors']),
                ('clean, bf16', err['ours16'])):
    print(f'  {name:12}' + ''.join(f'{np.median(e[l, 3]):9.1e}'
                                   for l in (0, last)))
for name, f in (('clean', ok), ('B5', b5)):
    print(f'{name}: fp32 rule {rule_text(f["rules"][0])}; bf16 rule '
          f'{rule_text(f["rules"][1])}')
ratio, (lo, hi) = ratio_interval(b5['e16'], ok['e16'])
print(f"B5's bf16 logit error against the clean port's: {ratio - 1:+.0%} "
      f'[{lo - 1:+.0%}, {hi - 1:+.0%}]')
```

模型的第一个归一化层读入的是词元嵌入，其均方为
$7.3\times10^{-4}$。在那里公式给出
$4.5\times10^{-6} / 7.3\times10^{-4} \approx 0.6\%$，而实测的块 0
之后流的误差是 0.45%，与预测的量级相符。在最后一个块中，$m$ 是
几百的量级，公式给出约 $10^{-8}$，不足一次 fp32 舍入。错误的
$\epsilon$ 在网络的入口——流还很小的地方——造成伤害，其后的块
则把这份伤害带了下去。逐层比较正是在这里发现它的：B5 最先在
块 0 的注意力输出处发散，那是我们在 `norm1` 之后捕获的
第一个点。

现在与舍入比较。一次 bf16 舍入至多把一个数改变
$2^{-8} \approx 0.4\%$，而 bf16 下的干净移植在块 0 之后距 fp64
参考 0.5%，块 27 之后 1%。B5 的误差在第一个块与此相当，在最后
一个块则更小。在其 bf16 logits 中，B5 距 fp64 参考比干净移植远
约 6%，且区间不含零。因此这个 bug 在 bf16 中是可检出的，但只对
已经拥有一个正确移植可资比较的人而言——而这样的人手里没有
bug 可找。对照 Transformers 时，仅批处理就能让一个正确移植在
0.71 与 0.76 之间移动，0.77 的比值引不起怀疑。我们说过，比值的
第二位数字说明不了什么。在这里，它却要独自扛起整个判决。

六个移植分布在正确实现的 fp32 误差与 bf16 之间的什么位置？最后
一个单元在同一尺度下画出每个块之后流的误差，左边是两种精度，
右边是各个 bug。

```{.python .input #d2l-checkpoint-divergence-plot}
%%tab pytorch
resid_post = lambda e: np.median(e[:, 3], -1)  # median over prompts
precision = [resid_post(err[k]) for k in ('ours32', 'hf32', 'ours16', 'hf16')]
# right: the clean port in fp32 (from the bug cell) and in bf16, then B1-B5
porting = [resid_post(f['errors']) for f in found.values()]
porting.insert(1, precision[2])
names = ['clean fp32', 'clean bf16'] + [name.split()[0] for name in found][1:]
ylim = (min(map(min, precision + porting)) / 2,  # one scale for both
        max(map(max, precision + porting)) * 2)
# black and grey: a correct implementation in fp32 and bf16, in both panels
_, axes = d2l.plt.subplots(1, 2, figsize=(6.4, 3), sharey=True)
left = ['port fp32', 'Transformers fp32', 'port bf16', 'Transformers bf16']
with d2l.plt.rc_context({'legend.fontsize': 'small'}):
    d2l.plot(np.arange(len(floor)), precision, 'layer', 'relative error',
             left, ylim=ylim, yscale='log',
             fmts=('k-', 'k--', 'C7-', 'C7--'), axes=axes[0])
    d2l.plot(np.arange(len(floor)), porting, 'layer', None, names,
             ylim=ylim, yscale='log',
             fmts=('k-', 'C7-', 'C0-', 'C1-', 'C2-', 'C3-', 'C4-'),
             axes=axes[1])
    for ax, labels, ncol in ((axes[0], left, 2), (axes[1], names, 4)):
        ax.legend(labels, ncol=ncol, loc='lower center', frameon=False,
                  bbox_to_anchor=(0.5, 1), columnspacing=0.7,
                  handlelength=1.3)  # above the panel, clear of the curves
```

黑色曲线属于 fp32 下的正确实现，灰色曲线属于 bf16 下的正确
实现，两幅图皆然。左图中，移植（实线）与使用 eager 注意力的
Transformers（虚线）在 fp32 下重合，在 bf16 下也相距不远。右图
中，黑色与灰色曲线再次是干净移植，各 bug 以彩色绘出。B1、B2
和 B3 从第一个块起就远高于两者，B3 最终高于 100。到那时，它
产生的流比它本应复现的流大一百倍以上。B4 沿黑色曲线走了两个
块然后离开。B5 几乎走平，高出黑色曲线数千倍。要与之比较的是
灰色曲线：B5 起点在它的高度，终点约在它下方五倍处——在任何
深度上，错误的 $\epsilon$ 都不会超过一次正确的 bf16 运行的舍入
误差。

一个不大于正确运行之舍入的误差，我们该在意吗？只在 bf16 下采样
文本的读者几乎不必在意，装作在意反而是错的。但舍入没有偏好的
方向，而错误的 $\epsilon$ 有：它在每一次运行中都把第一个归一化
层的输出缩短约半个百分点，对每个词元皆然。以 fp32 运行权重的
人背负的误差是一个正确移植的 2,000 倍。而想测量某个小效应——
比如量化给模型带来多大代价——而在许多提示上取平均的人，会把
大部分舍入平均掉，却把偏差留下来。B5 那个单元正是这样做的：
它在多次放大的舍入之下分辨出了一个 6% 的差异。所以要用 fp32
对照 fp64 来检验移植，哪怕它将只在 bf16 下运行。半精度足以运行
一个模型，却不足以检验一个模型。

移植验证完毕之后，这个模型不再有来自我们自己这边的意外。它
写出什么，由它的权重和交给它读的词元决定。我们所谓模型能力中
有多大份额由后者——提示——决定，是下一个问题。

## 小结

后面的章节会在本书自有代码中对 Qwen3 模型进行微调、量化和拆解分析，因此本节确保了这些代码计算的是已发布的模型，
而不是某个“近亲”。一次移植包括：从 `d2l.GPT` 出发列出差异并转化为子类，以及带有严格核对的权重映射。
对于 Qwen3，该映射还包含在两种旋转坐标配对方式之间的置换。移植是否计算了正确的函数，由与 fp64 下的 Transformers
对比来裁定：在工作精度下，移植相对该参考的误差不得超过 Transformers 自身误差的 1.5 倍，并且两者必须使用相同的批处理方式。
匹配参考实现还包括匹配其舍入行为，甚至细致到旋转频率的表达式形式。Qwen3-0.6B 在 fp32 和 bf16 下均通过检验，
无论是在 logits 上还是在逐层输出上都如此。它在 fp32 下的贪心文本与 Transformers 在全部 28 条提示上完全一致，
而在 bf16 下，文本会在两个词元几乎并列时分道扬镳。对于失败的移植，可以通过“误差首次偏离正确实现”的那一层来定位。
在 bf16（发布权重通常运行的精度）下对比 logits，无法看见与 bf16 舍入量级相当的错误，例如错误的 $\epsilon$。
fp32 检查会拒绝它，而逐层对比则能在第一个块中找到它。因此，无论最终运行在什么精度，都应当在 fp32 下对比 fp64 来检查移植。

## 练习

1. [code] **未绑定的输出层。** Qwen3-8B 有自己独立的输出层，本节只在形状层面检验了移植对它的处理。
    1. 根据 Qwen3-0.6B 和 Qwen3-8B 的文件头（`d2l.safetensors_header`），计算嵌入层和输出层在各模型中参数所占比例，并把绑定的层只计一次。对 0.6B 模型来说，若改为不绑定，参数数量和 bf16 下的字节数会各增加多少？为什么大模型比小模型更容易“负担得起”独立的输出层？
    1. 可选：在有 20 GB 以上空闲显存和约 40 GB 主内存的 GPU 上，在 CPU 上为 8 条提示计算 Qwen3-8B 的 Transformers fp32 logits，然后依次加载 `d2l.load_qwen3(QWEN_8B)` 和 bf16 下的 Transformers，并应用 bf16 规则。这是唯一一次用真实权重检验未绑定输出层。
    1. 举出一种对 `lm_head.weight` 的错误处理方式：本节的干运行可以接受它，但用真实权重的测试会拒绝它。你不必实际运行上一小问也能回答。

1. **头宽为 4 时的置换。** 设 $d_h = 4$，两个频率为 $\omega_0$ 和 $\omega_1$。
    1. 把书中的旋转 $\mathbf{R}_t$、Transformers 的旋转 $\mathbf{R}'_t$ 以及置换 $\mathbf{P}$ 写成 $4\times 4$ 矩阵，并验证 $\mathbf{R}_t \mathbf{P} = \mathbf{P} \mathbf{R}'_t$。
    1. 假设 `q_proj` 的行被置换了，但 `k_proj` 的行没有。说明查询 $\mathbf{q}$（在位置 $s$）与键 $\mathbf{k}$（在位置 $t$）的分数仍然只通过 $t-s$ 依赖位置，但等于 $\mathbf{q}^\top \mathbf{P}^\top \mathbf{R}_{t-s}\, \mathbf{k}$，而正确的移植应计算 $\mathbf{q}^\top \mathbf{P}^\top \mathbf{R}_{t-s}\, \mathbf{P}\mathbf{k}$。即使 $s=t$ 分数也是错误的。它会把查询和键的哪些坐标相乘？
    1. 解释为什么 `v_proj` 和 `o_proj` 不需要置换，以及为什么若一致地对 `v_proj` 的行和 `o_proj` 的列做置换，该移植仍然是正确的。

1. **错误 $\epsilon$ 的影响大小。**
    1. 推导 RMSNorm 输出的相对变化 $(\epsilon' - \epsilon)/(2m)$。本节已对模型的第一个归一化层做了评估。请对 B5 单元格打印出的其余七个 $m$ 值进行评估。第一个归一化层比次大的那个大多少倍？据此估计一个在除第一个归一化层外其余都用了错误 $\epsilon$ 的移植会有多大误差。
    1. 对于什么样的 $m$，把 $\epsilon = 10^{-6}$ 改为 $\epsilon' = 10^{-5}$ 会等于一次 fp32 舍入（$2^{-24}$），对于什么样的 $m$ 会等于一次 bf16 舍入（$2^{-8}$）？用第二个值解释为什么 B5 在第一个块处于 bf16 下处于“临界”状态。
    1. 块 0 中 `norm1` 的输出偏小了因子 $1-\delta$。说明在有 QK 归一化的情况下，注意力权重几乎不变，且注意力输出在一阶近似下也按同样的因子 $1-\delta$ 变化。把 $\delta$ 与你从 `found` 中读到的 B5 在块 0 的 `attn_out` 处的中位误差做比较。

1. [code] **错误配对随位置的变化。** 用 `map_qwen3_state_dict(..., rope_layout='none')` 构建 bug B1，并在 fp32 下对长提示的一个 512 词元片段运行它。
    1. 绘制它的 logits 与正确移植 logits 之间的平均绝对差随位置的变化图。解释为什么位置 0 是精确的。
    1. 描述在前几个词元之后，误差如何依赖位置。用最大频率 $\omega_0 = 1$ 解释：为什么错误配对不像长提示实验中那种因舍入方式不同而产生的误差那样，需要很长的范围才会造成伤害。

1. [code] **分组提示。** 32 条提示分为 8 组、每组 4 条同类提示（第 $4c$ 到 $4c+3$ 行构成第 $c$ 组），而 `ratio_interval` 像处理独立样本一样对它们重采样。
    1. 把 `ratio_interval` 改为按整组重采样，并应用于 `e32_ours` 与 `e32_hf` 以及 `e16_ours` 与 `e16_hf`。区间会变宽吗？规则的结论会改变吗？
    1. 打印移植和 Transformers 在每组上的平均 bf16 误差。哪些类型的提示误差最大？两种误差的比值在各组之间是否比任一单独误差更稳定？

1. [code] **采样与舍入。** 用 `strategy='sample'`、`p=0.95`、`batch_size=1` 且每条提示各自一个种子调用 `d2l.generate`。
    1. 用 fp32 移植和 fp32 Transformers 模型为 28 条文本提示各生成 64 个词元。两者生成相同文本的提示有多少条？对两个 bf16 模型重复此实验。
    1. 现在单独运行 bf16 Transformers 模型，分别用 `batch_size=1` 和 `batch_size=8`。28 条提示都只有 64 个词元，因此两次运行都没有填充。解释为什么某些提示的采样结果会改变，尽管随机数相同且采样器正确。
    1. 采样文本比本节中的贪心文本更早还是更晚分道扬镳？用 bf16 logits 误差的大小来解释你的发现。

1. [code] **移植者所拥有的“地板”。** 移植者没有正确的移植，只能用 Transformers 的 fp32 误差 `err['hf32']` 作为 `first_divergence` 的地板。本节用该地板和因子 10，对全部六个移植都得到了与用正确移植的地板相同的首次发散位置。
    1. 把因子调到多小，才会把一个用批量 1、4 或 16 运行的正确移植（`err['ours32']` 与 `err_batch`）误判为“发散”？与五个 bug 中最早发散所需的地板倍数相比如何？因子 10 在两侧各留出了多少余量？
    1. 根据本节中的数值预测：若移植和地板都运行在 bf16 下，逐层比较是否会报告 B5？然后检验：重新加载 fp64 参考，从 `bugs` 中取出 B5 的 bf16 版本，并使用 `err['hf16']` 作为地板。

1. [code] **RMSNorm 中的两次舍入。** ● 本节将 bf16 下相对 Transformers 融合核约 0.9 的比值部分归因于 RMSNorm 的舍入顺序。请检验这一解释。
    1. 写一个接口与 `nn.RMSNorm` 相同的模块：在 fp32 中归一化，舍入到输入精度，再乘以增益；在随机 bf16 输入上与 `nn.RMSNorm` 比较误差，以 fp64 计算为真值。
    1. 把 bf16 移植中的每个归一化层替换为你的模块，并在带 SDPA 注意力的 Transformers 上重复 bf16 规则。该比值偏离 1 的部分有多大由归一化解释？
    1. 用干净的 bf16 移植作为地板运行 `first_divergence`，会报告你修改后的移植吗？说明因子 10 能定位什么、不能定位什么。

1. [extended] **另一个模型家族。** ●● 选择 :numref:`tab_modern-recipe` 中除 Qwen3 外你能访问文件的一个稠密模型家族，读取其最小已发布检查点的配置和文件头。
    1. 按 :numref:`tab_lm_qwen3_gaps` 的格式列出它相对 `d2l.GPT` 的差异。哪些行可由 `Qwen3Attention` 和 `Qwen3GPT` 的参数覆盖，哪些需要新参数或新子类？
    1. 编写带严格核对的权重映射，并根据参考实现的代码判断 RoPE 配对是否需要置换。
    1. 应用 fp32 规则和逐层比较。若规则失败，报告首次发散位置以及由此引出的结论。

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §18.2]{.kicker}

在书中自有代码里使用一个已发布的检查点<br>
**模块差异清单 · 严格权重映射 · 两种精度下的容差规则 · 定位失败的移植**
:::
:::

::: {.slide title="一个能加载、能写出流畅文本的移植也可能是错的"}
[问题]{.kicker}

Qwen3-0.6B 有 596,049,920 个数，随 Transformers 库一起发布。我们把它们加载到自己的 `d2l.GPT` 代码中，所有形状都能对上。两个错误的常数，却能让“最可能的下一个词元”有多大比例仍然与 Transformers 相同：

| 常数 | 错误值 | 正确值 | 保持最可能词元不变的比例 |
|:--|:--|:--|:--|
| RoPE 基数 | $10^4$ | $10^6$ | 五次中有四次位置 |
| RMSNorm $\epsilon$ | $10^{-5}$ | $10^{-6}$ | 超过 99% |

::: {.d2l-note .warn}
“正确”指与什么相同，以及达到什么精度？
:::
:::

::: {.slide title="读完本节你应当能做到"}
[目标]{.kicker}

- 列出已发布模块相对 `d2l.GPT` 的差异，并把清单转化为子类；
- 编写能核对每个张量的权重映射，并处理两种 RoPE 布局之间的置换；
- 用实测容差而非拍脑袋决定是否一致；
- 把失败的移植定位到首次发散的那一层；
- 说明 bf16 下的 logits 检查看不到什么，以及应改用什么方法。

**运行示例：** Qwen3-0.6B（28 个块，宽度 1,024，16 个头宽 128，8 个键—值头），在 32 条长度为 64 的提示上。
:::

::: {.slide title="后续章节在该模型上做测量，因此我们先把它检查清楚"}
[在全书中的位置]{.kicker}

::: {.cols .vc}
::: {.col}
| 流程 | 章节 |
|---|---|
| 打开一个检查点 | 使用 Hugging Face 的预训练模型 |
| | **在书中自有代码里使用一个已发布的检查点** |
| 测量它 | 提示与上下文学习 |
| | 为语言模型打分 |
| | 评测套件、评判器与误差条 |
| 从内到外拆解 | 可解释性 |
| | API 背后的模型 |
:::

::: {.col .narrow}
- **用到：** `d2l.GPT`、RoPE、KV 缓存、GPT-2 的名称映射、safetensors 文件头。
- **跳过：** Qwen3.5 等混合模型，其循环层在架构章节中移植。
- **为什么现在做：** 一个偏差百分之零点几的常数会改变后续所有测量。
:::
:::
:::

::: {.slide title="在 Qwen3 这个规模下，书中模块只有归一化层能对上"}
用 Qwen3-0.6B 的宽度构建的 `d2l.GPT`，与已发布文件的第 0 层对比。形状写为（输出，输入）。

| 角色 | `d2l.GPT` | Qwen3-0.6B |
|:--|:--|:--|
| 查询、键、值 | `W_qkv` (2048, 1024) | `q_proj` (2048, 1024)、`k_proj`、`v_proj` (1024, 1024) |
| 注意力输出 | `W_o` (1024, 1024) | `o_proj` (1024, 2048) |
| 查询、键归一化 | 无 | `q_norm`、`k_norm` (128) |
| FFN 门控、上投影 | `W_g`、`W_1` (2731, 1024) | `gate_proj`、`up_proj` (3072, 1024) |
| FFN 下投影 | `W_2` (1024, 2731) | `down_proj` (1024, 3072) |
| 块归一化 | `norm1`、`norm2` (1024) | 两个归一化层 (1024) |

**检查：** `W_qkv` 和 `q_proj` 都是 (2048, 1024)。它们能对应吗？

::: {.fragment .fade-up}
不能。`W_qkv` 把 1,024 行查询堆在 512 行键和 512 行值之上；`q_proj` 只装查询：16 个头、每个头宽 128。
:::
:::

::: {.slide title="九项设置把两个模型区分开来"}
| 设置 | `d2l.GPT` | Qwen3-0.6B |
|:--|:--|:--|
| 头宽 $d_h$ | 1,024 / 16 = 64 | 128 |
| 查询宽度，16 个头 | 1,024 | 2,048 |
| 投影 | 融合的 `W_qkv` | `q_proj`、`k_proj`、`v_proj` |
| QK 归一化 | 无 | 每个头一个 RMSNorm，施加在 RoPE 之前 |
| RoPE 基数 $\theta$ | $10^4$ | $10^6$ |
| RoPE 配对 | $(2i, 2i+1)$ | $(i, i + d_h/2)$ |
| FFN 宽度 | 2,731 | 3,072 |
| RMSNorm $\epsilon$ | $10^{-5}$ | $10^{-6}$ |
| 输出层 | 绑定 | 绑定；Qwen3-8B 中不绑定 |

::: {.d2l-note}
前八行是两个子类的设置；RoPE 配对是权重存储的属性，由权重映射处理。
:::
:::

::: {.slide title="QK 归一化和更宽的头构成一个注意力子类"}
```{.python #d2l-checkpoint-exercises-1}
def qkv(self, X, offset=0, tables=None):
    B, T, _ = X.shape
    q = self.W_q(X).reshape(B, T, self.num_heads, self.head_dim)
    k = self.W_k(X).reshape(B, T, self.num_kv_heads, self.head_dim)
    v = self.W_v(X).reshape(B, T, self.num_kv_heads, self.head_dim)
    q, k = self.q_norm(q), self.k_norm(k)   # QK-norm, per head
    q, k, v = (u.transpose(1, 2) for u in (q, k, v))
    q, k = (d2l.rope(u, tables=tables) for u in (q, k))
    return q, k, v                          # (B, heads, T, d_h)
```

- QK 归一化：在旋转之前，对每个头的查询和键各做一次 RMSNorm，防止注意力 logits 随权重增长。
- `head_dim` = 128 是一个参数：16 个头给出宽度为 2,048 的查询。
- 融合注意力核继承自 `d2l.CausalAttention`。
:::

::: {.slide title="关闭这些特性后，该子类就是书中的 GPT"}
@!d2l-checkpoint-generalization

- `Qwen3GPT(d2l.GPT)` 替换父类的 `CausalAttention`，通过 `ffn_factory` 传入 SwiGLU，设置 $\epsilon$，若不绑定则加入 `lm_head`。
- 测试：把一个小型 `d2l.GPT` 的权重放进关闭 QK 归一化且使用书中常数的 `Qwen3GPT`。第 1 行比较 logits，第 2 行比较带缓存路径与完整前向。

::: {.d2l-note}
该子类是对书中模型的推广：为 `d2l.GPT` 编写的代码仍可运行。
:::
:::

::: {.slide title="严格映射会核对每一个张量"}
@!d2l-checkpoint-strict-accounting

- 311 = 28 层 × 11 个张量 + 嵌入层 + 最终归一化层 + 一份嵌入层的存储副本（已验证并丢弃）。
- **严格核对：** 不留未消费的张量、不留未填充的名称（此处删除了一个 `k_norm`），然后再做严格加载。
- 移植、配置和文件头各自计得 596,049,920 个参数。

::: {.d2l-note .warn}
`load_state_dict(strict=True)` 只看模型一侧。没有 QK 归一化的移植会严格加载成功，却把每层的两个张量留在文件里。
:::
:::

::: {.slide title="两种 RoPE 布局由四个张量的置换区分"}
::: {.cols .vc}
::: {.col .fig .big}
![](../img/mdl-lm-pretrained-weight-map.svg){height=520px}
:::

::: {.col}
- Transformers 旋转 $(i, i + d_h/2)$ 配对；书中旋转 $(2i, 2i+1)$ 配对，角度相同。
- 橙色：`q_proj`、`k_proj` 的行以及 `q_norm`、`k_norm` 的增益在每个头内被置换。
- 其余全部是重命名。
:::
:::
:::

::: {.slide title="置换后的查询和键可复现 Transformers 的分数"}
$$\mathbf{R}_t \mathbf{P} = \mathbf{P} \mathbf{R}'_t
\;\Longrightarrow\;
(\mathbf{R}_s \mathbf{P}\mathbf{q})^\top (\mathbf{R}_t \mathbf{P}\mathbf{k})
= (\mathbf{R}'_s \mathbf{q})^\top (\mathbf{R}'_t \mathbf{k})$$

$\mathbf{R}_t$、$\mathbf{R}'_t$：书中与 Transformers 在位置 $t$ 的旋转。$\mathbf{P}$：$(\mathbf{P}\mathbf{x})_{2i} = x_i$、$(\mathbf{P}\mathbf{x})_{2i+1} = x_{i + d_h/2}$，且 $\mathbf{P}^\top \mathbf{P} = \mathbf{I}$。

- 同时置换 `q_proj`、`k_proj` 的行和两者的增益后，分数与 Transformers 在 fp32 舍入意义下一致。
- 若不置换 QK 归一化的增益，最大差异可达最大分数的 80%。

::: {.d2l-note .warn}
QK 归一化位于投影与旋转之间，因此其增益必须随坐标一起移动。忘记置换不会改变任何形状。
:::
:::

::: {.slide title="检查：头宽为 4 时的置换"}
[检查]{.kicker}

$d_h = 4$。Transformers 旋转 $(x_0,x_2)$ 和 $(x_1,x_3)$ 配对；书中旋转坐标 $(0,1)$ 与 $(2,3)$。应使用哪个索引 `idx` 重排 `q_proj` 的行？`v_proj` 也需要置换吗？

::: {.fragment .fade-up}
- `idx = [0, 2, 1, 3]`：移植中的第 $j$ 行是文件中的第 `idx[j]` 行。
- 不需要。值永远不会被旋转，因此 `v_proj` 和 `o_proj` 保持原顺序。
:::
:::

::: {.slide title="规则：与 fp64 的偏差不超过 Transformers 自身的 1.5 倍"}
$$e^b_\textrm{ours} \le 1.5\, e^b_\textrm{HF},
\qquad e^b = \textrm{mean}\,\bigl|\mathbf{L}^b - \mathbf{L}^{64}\bigr|$$

$\mathbf{L}^{64}$：fp64 下 Transformers 的 logits，作为 fp64 参考。$b$：工作精度，32（fp32）或 16（bf16）。HF：按操作逐步写出的注意力（eager）下的 Transformers。ours：移植。

- 两个正确程序因舍入而不同，因此容差需要实测。
- 比值的区间：对 32 条提示成对重采样 2,000 次（自举法）。仅当整个 95% 区间不超过 1.5 时通过。
:::

::: {.slide title="在 fp32 下，移植与 fp64 的接近程度与 Transformers 相当"}
@!d2l-checkpoint-fp32-check

- 两者误差约 $4\times 10^{-6}$；没有 logits 偏差超过约 $10^{-4}$；两次运行得到相同的比特。
- 左列：仅改变移植的批大小，比值从 0.8 变到 1.2。右列：批处理相同，比值约为 1。

::: {.d2l-note .warn}
只对提示做重采样的区间不能说明批处理的影响。应用规则时，两边都应使用相同的批处理方式。
:::
:::

::: {.slide title="匹配参考实现也包括匹配其角度的舍入方式"}
对一条 4,096 词元的长提示，用三种方式计算移植中 RoPE 配对 $i$ 的频率。相对两种 fp64 参考的规则比值：

| 移植的频率计算方式 | fp32 角度下的 fp64 Transformers | 带 fp64 角度的同一参考 |
|:--|:--|:--|
| $1/\theta^{2i/d_h}$，与 Transformers 相同 | 约 1，通过 | 约 1，通过 |
| $\theta^{-2i/d_h}$，与书中相同 | 约 2，**失败** | 约 1，通过 |
| 角度与表都用 fp64 计算 | 约 4.5，**失败** | 约 0.25，通过 |

- 在 fp32 中，64 个频率里有 24 个在最后一位不同；位置 4,095 处角度差约 $2.4\times 10^{-4}$。
- 该规则衡量的是与 Transformers 的一致性，包括其舍入方式。

::: {.d2l-note}
移植的常数应按参考实现的表达式、在其精度下计算。
:::
:::

::: {.slide title="在 bf16 下误差大 10,000 倍，但移植仍然通过"}
在 32 条提示上，bf16 下相对 fp64 参考的平均 logits 误差：

| Transformers 的注意力实现 | 其误差 | 移植误差 | 比值 |
|:--|:--|:--|:--|
| 逐操作写出（eager） | 0.05 | 0.035 | 约 0.7，通过 |
| 融合核（SDPA，默认） | 0.04 | 0.035 | 约 0.9，通过 |

- 在 fp32 下两者误差都约为 $4\times 10^{-6}$。
- 两边在不同位置舍入，比值小于 1 并非移植的优点。
- 批处理会使比值在 0.71 到 0.76 之间变化。

::: {.d2l-note .warn}
固定为 $10^{-3}$ 的容差对两种精度都不合适：fp32 最差 logits 仍比它小 10 倍，bf16 平均 logits 却比它大 50 倍。
:::
:::

::: {.slide title="检查：舍入能否翻转一个贪心词元？"}
[检查]{.kicker}

在 fp32 下没有哪个 logits 的偏差超过约 $10^{-4}$。在 bf16 下平均 logits 误差
为 0.05。在某一步，两个最优词元仅相差 0.01。在哪种精度下移植和
Transformers 会做出不同选择，这对 64 个词元的贪心续写意味着什么？

::: {.fragment .fade-up}
- 仅在 bf16 下。一个不同的词元会改变其后的所有词元。
- fp32：除非差距低于 $10^{-4}$，否则文本相同。bf16：文本正是在这种
毫厘之差处分道扬镳。
:::
:::

::: {.slide title="一个解码循环同时驱动移植、Transformers 和任何模块"}
| 模型 | 下一步 logits 来自 | 批 |
|:--|:--|:--|
| `Qwen3GPT` | 它的 KV 缓存 | 等长的提示 |
| Transformers | 它自己的缓存、左侧填充、位置从掩码起计 | 任意长度 |
| 任意 `ids -> logits` 模块 | 完整重算 | 等长的提示 |

```{.python #d2l-checkpoint-exercises-2}
logits, step = start(prompt_ids)          # logits after the prompt
for n in range(max_new_tokens):
    nxt = sample_logits(logits, strategy, temperature, k, p, min_p)
    logits = step(nxt)                    # one new token per row
```

`d2l.generate`：输入词元字符串，每条提示输出一条记录（文本、词元 id、
对数概率、结束原因）。两种实现共用一个循环，因此文本差异来自模型
而非采样器。
:::

::: {.slide title="贪心文本在 fp32 下完全一致，在 bf16 下于毫厘之差处分道扬镳"}
28 条文本提示，各生成 64 个新词元，全部经过 `d2l.generate`。
与 fp32 下 Transformers 相同的续写：

| 模型 | 一致 | 分道扬镳者 |
|:--|:--|:--|
| fp32 下 Transformers 用自己的 `generate` | 28 条中的 28 条 | |
| fp32 下的移植 | 28 条中的 28 条 | |
| bf16 下的移植 | 约一半 | 一半在 20 个词元内分道 |
| bf16 下的 Transformers | 约一半 | 一半在 20 个词元内分道 |

- 分道处两个最优 fp32 logits 的差距：$4 \times 10^{-4}$ 到 0.2，
大多低于 0.05 的平均 bf16 logits 误差。
- bf16 的计数随批处理而变，并不能给两个程序排出高下。

::: {.d2l-note}
在怀疑两个 bf16 运行的对比中有 bug 之前，先看看差距。
:::
:::

::: {.slide title="误差不会出现在造成它的那一层之前"}
按执行顺序在每个块中记录四个张量，对移植和 fp64 下的 Transformers 做比较：

| 记录点 | 张量 |
|:--|:--|
| `attn_out` | 注意力输出 |
| `resid_mid` | 注意力后的残差流 |
| `mlp_out` | 前馈网络输出 |
| `resid_post` | 块后的残差流 |

- 张量 $\mathbf{A}$ 相对其 fp64 值 $\mathbf{A}^{64}$ 的误差：$\|\mathbf{A}-\mathbf{A}^{64}\|_F/\|\mathbf{A}^{64}\|_F$，对 32 条提示取中位数。
- 地板：正确实现该点的误差。发散：首次超过地板 10 倍的点。

::: {.d2l-note}
移植者没有正确的移植可作地板；Transformers fp32 可以：它在每个点都与正确移植的误差相差不到 2 倍。
:::
:::

::: {.slide title="检查：五个通过严格核对的一行 bug"}
[检查]{.kicker}

每个张量都被消费，每个形状都吻合。每个移植最初在哪一步
偏离了正确的那个？

| bug | 唯一改动 |
|:--|:--|
| B1 | 跳过了 RoPE 置换 |
| B2 | RoPE 基数留在 $10^4$ |
| B3 | 每个 FFN 的门控和上投影被互换 |
| B4 | 按字符串顺序取层，块 2 拿到了层 10 |
| B5 | 每个归一化层中 $\epsilon = 10^{-5}$ |

::: {.fragment .fade-up}
B1、B2、B5：块 0 的 `attn_out`。B3：块 0 的 `mlp_out`。B4：
块 2 的 `attn_out`，块 0 和 1 精确到最后一位。
:::
:::

::: {.slide title="每个 bug 首次在它起作用之处发散"}
| 移植 | 发散的块与记录点 | 误差/地板 | fp32 规则 | bf16 规则 | 最优词元保留 |
|:--|:--|:--|:--|:--|:--|
| 正确 | 无处 | | 通过 | 通过 | 99.9% |
| B1 | 0, `attn_out` | $10^6$ | 失败 | 失败 | 3 中 1 |
| B2 | 0, `attn_out` | $10^5$ | 失败 | 失败 | 5 中 1 |
| B3 | 0, `mlp_out` | $10^6$ | 失败 | 失败 | 从不 |
| B4 | 2, `attn_out` | $10^6$ | 失败 | 失败 | 25 中 1 |
| B5 | 0, `attn_out` | $10^4$ | 失败 | **通过** | 99.7% |

- 地板：正确移植的 fp32 误差。fp32 下的 Transformers 与它相差
不到 2 倍，给出相同的六个答案。
- 最优词元保留：2,048 个位置中，下一个词元与 fp64 参考的
最可能词元一致的比例。B2 会通过基于采样句子的检验。
:::

::: {.slide title="检查：错误的 epsilon 有多大"}
[检查]{.kicker}

RMSNorm 除以 $\sqrt{m + \epsilon}$，其中 $m$ 是输入的均方。用
$\epsilon' = 10^{-5}$ 代替 $\epsilon = 10^{-6}$ 会使输出改变约
$(\epsilon' - \epsilon)/(2m)$。对词元嵌入评估它，$m = 7.3 \times 10^{-4}$；
对最后一个块，$m \approx 350$。一次舍入在 bf16 中是
$2^{-8} \approx 0.4\%$，在 fp32 中是 $2^{-24} \approx 6 \times 10^{-8}$。

::: {.fragment .fade-up}
- 嵌入层：$4.5 \times 10^{-6} / 7.3 \times 10^{-4} \approx 0.6\%$，
约一次 bf16 舍入。
- 最后一个块：约 $10^{-8}$，不足一次 fp32 舍入。
:::
:::

::: {.slide title="错误的 epsilon 通过 bf16 logits 检验，却在 fp32 下失败"}
残差流相对 fp64 下 Transformers 的相对误差：

| 移植 | 块 0 之后 | 块 27 之后 |
|:--|:--|:--|
| 正确，fp32 | $10^{-6}$ | $10^{-6}$ |
| B5（错误的 $\epsilon$），fp32 | 0.45% | 0.2% |
| 正确，bf16 | 0.5% | 1% |

- fp32 规则：B5 在约 2,000 的比值处失败，而限值是 1.5。
- bf16 规则：B5 以 0.77 通过，正确移植为 0.73。仅批处理本身
就会使正确移植的比值在 0.71 到 0.76 之间变动。
- 只有在正确移植旁边，bug 才会在 bf16 中显形：它的 logits 误差
大约大 6%。

::: {.d2l-note .warn}
错误 $\epsilon$ 的误差在其产生之处是一次 bf16 舍入，
在其后的每一层都更小。
:::
:::

::: {.slide title="在任何深度，错误的 epsilon 都不会超过 bf16 舍入"}
::: {.cols .vc}
::: {.col .fig .big}
@!d2l-checkpoint-divergence-plot
:::

::: {.col}
- 每个块之后残差流的相对误差，32 条提示的中位数。
- 黑色：fp32 下正确。灰色：bf16 下正确。左图：移植（实线）
叠于 Transformers（虚线）之上。
- 右图：B1、B2、B3 在块 0 偏离正确移植，B4 在块 2。B5
走平，从灰色曲线到其下方 5 倍处。
:::
:::

::: {.d2l-note .warn}
舍入没有方向；错误的 $\epsilon$ 以同样的方式偏移每个词元。
用 fp32 对照 fp64 检验移植，哪怕它只会在 bf16 下运行。
:::
:::

::: {.slide title="小结"}
[小结]{.kicker}

- **移植：** `d2l.GPT` 的两个子类中的九项设置，对 311 个张量
的严格映射，每层一个四张量的置换。
- **规则：** 在相同批处理下，与 fp64 相比至多为 Transformers 自身
误差的 1.5 倍。Qwen3-0.6B：fp32 下约 1，bf16 下约 0.7。
- **常数：** 按参考实现计算它们的方式计算。书中的角度公式在
4,096 个词元处比值约为 2，失败。
- **失败的移植：** 以 fp32 下的 Transformers 为地板，找到首次
发散之处。五个 bug 都在首次起作用之处发散。
- **精度：** 在 fp32 下检验。错误的 $\epsilon$ 在那里于约 2,000 处
失败，在 bf16 下以 0.77 通过。

**下一步：** 提示在多大程度上决定了一个模型的行为。
:::

