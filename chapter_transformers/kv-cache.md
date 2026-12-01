# 键--值缓存与缓存缩减
:label:`sec_kv-cache`

仔细审视 `GPT.generate`（:numref:`subsec_gpt-sampling`）在解码步 $t$ 上做了什么：为采样词元 $t+1$，它对长度为 $t$ 的整个前缀 $x_{1:t}$ 跑一遍完整的前向传播，只读取最后一个 logit 向量 $\mathbf{z}_t \in \mathbb{R}^V$，追加 $x_{t+1}$，而在步 $t+1$ 又要把 $x_{1:t+1}$ 重新送入全部 $L$ 个块。由于因果注意力是下三角的，每一层中位置 $s \le t$ 的表示只依赖词元 $1, \dots, s$，因此在步 $t$ 重新计算位置 $1, \dots, t-1$ 的键和值，得到的正是步 $t-1$ 上算出的完全相同的张量。在生成的 $T$ 个词元上，这种冗余的重复计算让 $O(T^2)$ 个词元穿过权重矩阵，而其实 $T$ 个就够。

把过去的键和值存入**键--值（key--value, KV）缓存**（:numref:`fig_kv-cache`）即可消除这种冗余：在步 $t$，每层只把单个新词元 $x_t$ 投影为 $(\mathbf{q}_t, \mathbf{k}_t, \mathbf{v}_t)$，把 $(\mathbf{k}_t, \mathbf{v}_t)$ 写入预分配缓冲区的槽 $t$，并让 $\mathbf{q}_t$ 对已缓存的前缀 $(\mathbf{K}_{1:t}, \mathbf{V}_{1:t})$ 做注意力。

然而，消除冗余的浮点运算会暴露出一个硬件瓶颈：**内存容量与内存带宽**。在单词元解码时，每个生成的词元都必须把模型权重和整个键--值缓存从 GPU 内存（HBM）流式读入，才能完成寥寥几次矩阵--向量乘法。在长上下文或大批下，键--值缓存会增长到数十 GB，从而限制解码吞吐量。本节前半部分构建带缓存的前向传播，并在硬件屋顶线上分析 **prefill**、**decode** 与**批处理**。后半部分（:numref:`sec_kv-cache-reduction`）沿三个维度压缩键--值缓存：头数（**GQA/MQA**）、通道宽度（**低秩键--值投影**）以及序列长度（**带注意力汇聚点的滑动窗口**）。

```{.python .input #kv-cache-generation-and-the-kv-cache}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #kv-cache-generation-and-the-kv-cache}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #kv-cache-generation-and-the-kv-cache-1}
%%tab jax
from functools import partial
```

## 从重复计算到缓存

![位置 $t$ 处的一步解码。朴素生成重新计算前缀的每一个键、值和分数行，然后只使用最后一行。使用键--值缓存时，过去的键和值从内存读取，该步只计算一个新的键、值和分数行。](../img/mdl-transformers-kv-cache.svg)
:label:`fig_kv-cache`

### 带缓存的前向传播
:label:`subsec_kv-cache-cached-forward`

为什么我们在每个块缓存键和值 $(\mathbf{K}_{1:t}, \mathbf{V}_{1:t})$，而不是查询 $\mathbf{Q}_{1:t}$ 或残差状态 $\mathbf{H}_{1:t}$？在因果掩码下，查询 $\mathbf{q}_s$（$s < t$）只在发出词元 $s+1$ 时使用，之后再也不会被引用。而缓存*经 RoPE 之后*的键 $\mathbf{k}_s$ 和值 $\mathbf{v}_s$（每个形状为 $(B, H_{\textrm{kv}}, 1, d_h)$）意味着过去的词元永远不需要再由 $\mathbf{W}_k, \mathbf{W}_v$ 投影，也不需要再由 RoPE 旋转。

`init_cache` 为 $L$ 个块中的每一个预分配形状为 $(B, H_{\textrm{kv}}, T_{\max}, d_h)$ 的零值键缓冲和值缓冲 `ks, vs`。:numref:`fig_mdl-transformers-kv-buffer` 展示了生成过程中间的一个这样的缓冲区：位置 $t$ 之前的槽已被填充，当前步写入槽 $t$，其余槽仍为零并被掩码隐藏。

![位置 $t$ 处该步中一个块的缓存缓冲区（一条序列、一个键--值头）。槽 $0, \dots, t-1$ 保存更早各步的键和值。该步把 $\mathbf{k}_t$ 和 $\mathbf{v}_t$ 写入槽 $t$。$t$ 之后的槽仍为零，掩码会将它们隐藏，因此查询 $t$ 只注意到槽 $0, \dots, t$。](../img/mdl-transformers-kv-buffer.svg)
:label:`fig_mdl-transformers-kv-buffer`

`forward_cached(model, X, ks, vs, t)` 处理从位置偏移 `t` 开始的 $n$ 个新词元的切片 `X`（把 `offset=t` 传给 RoPE，或索引 `pos_emb[t:t+n]`），把它们的键和值写入 `[:, :, t:t+n, :]`，并对 `[:, :, :t+n, :]` 做注意力：:

```{.python .input #kv-cache-the-cached-forward-pass-1}
%%tab pytorch
def init_cache(model, batch_size, max_len):
    """Zeroed keys and values: for every block one buffer of each, of
    shape (batch, kv heads, max_len, head width)."""
    attn = model.blks[0].attention
    shape = (batch_size, attn.num_kv_heads, max_len,
             attn.kv_hiddens // attn.num_kv_heads)
    p = next(model.parameters())
    cache = [torch.zeros(shape, device=p.device, dtype=p.dtype)
             for _ in range(2 * len(model.blks))]
    for u in cache:  # Fixed addresses, which a compiled step writes into
        torch._dynamo.mark_static_address(u)
    return cache[::2], cache[1::2]

def forward_cached(model, X, ks, vs, t):
    """Logits after the last of the new tokens X, which sit at positions
    t, t + 1, ...; writes their keys and values into the cache."""
    assert all(blk.pre_norm for blk in model.blks), 'pre-norm blocks only'
    T = X.shape[1]
    pos = t + torch.arange(T, device=X.device)  # t: an int or a tensor
    H, tables = model.token_emb(X), None
    if model.pos == 'learned':
        H = H + model.pos_emb(pos)
    else:  # RoPE angles of positions t, ..., t + T - 1, for every block
        tables = d2l.rope_tables(T, model.head_width, t, device=X.device)
    # Query t + i sees the filled positions 0, ..., t + i of the buffer
    mask = torch.arange(ks[0].shape[2], device=X.device) <= pos[:, None]
    for i, blk in enumerate(model.blks):  # Pre-norm, as in d2l.GPT
        attn = blk.attention
        q, k, v = attn.qkv(blk.norm1(H), t, tables)  # Rotated at t, ...
        ks[i][:, :, pos], vs[i][:, :, pos] = k, v    # Written in place
        # Attention over the whole buffer; each group of query heads
        # reads one key-value head: (batch, kv heads, group, T, max_len)
        q = q.unflatten(1, (attn.num_kv_heads, -1))
        S = q @ ks[i][:, :, None].transpose(-1, -2) / math.sqrt(q.shape[-1])
        Y = d2l.masked_softmax(S, mask) @ vs[i][:, :, None]
        H = H + attn.W_o(Y.flatten(1, 2).transpose(1, 2).flatten(2))
        H = H + blk.ffn(blk.norm2(H))
    return F.linear(model.norm(H[:, -1]), model.token_emb.weight), ks, vs
```

```{.python .input #kv-cache-the-cached-forward-pass-1}
%%tab jax
def init_cache(model, batch_size, max_len):
    """Zeroed keys and values: for every block one buffer of each, of
    shape (batch, max_len, kv heads, head width)."""
    attn = model.blks[0].attention
    shape = (batch_size, max_len, attn.num_kv_heads,
             attn.kv_hiddens // attn.num_kv_heads)
    dtype = model.token_emb.embedding[...].dtype
    cache = [jnp.zeros(shape, dtype) for _ in range(2 * len(model.blks))]
    return cache[::2], cache[1::2]

def forward_cached(model, X, ks, vs, t):
    """Logits after the last of the new tokens X, which sit at positions
    t, t + 1, ...; writes their keys and values into the cache."""
    assert all(blk.pre_norm for blk in model.blks), 'pre-norm blocks only'
    B, T = X.shape
    pos = t + jnp.arange(T)  # t: an int or a traced value
    H, tables = model.token_emb(X), None
    if model.pos == 'learned':
        H = H + model.pos_emb(pos)
    else:  # RoPE angles of positions t, ..., t + T - 1, for every block
        tables = d2l.rope_tables(T, model.head_width, t)
    # Query t + i sees the filled positions 0, ..., t + i of the buffer
    mask = jnp.arange(ks[0].shape[1]) <= pos[:, None]
    ks, vs = list(ks), list(vs)
    for i, blk in enumerate(model.blks):  # Pre-norm, as in d2l.GPT
        attn = blk.attention
        q, k, v = (u.swapaxes(1, 2)  # (batch, T, heads, head width)
                   for u in attn.qkv(blk.norm1(H), t, tables))
        # A write past the end of the buffer would not fail: XLA moves the
        # start back, so the caller keeps t + T within max_len
        ks[i] = jax.lax.dynamic_update_slice(ks[i], k, (0, t, 0, 0))
        vs[i] = jax.lax.dynamic_update_slice(vs[i], v, (0, t, 0, 0))
        Y = jax.nn.dot_product_attention(q, ks[i], vs[i], mask=mask)
        H = H + attn.W_o(Y.reshape(B, T, -1))
        H = H + blk.ffn(blk.norm2(H))
    return model.token_emb.attend(model.norm(H[:, -1])), ks, vs
```

借助 `forward_cached`，`generate_cached` 把生成拆成两个阶段：(1) **prefill**，一次并行调用处理整个长度为 $T_p$ 的提示（`t = 0, n = T_p`）；(2) **decode**，每步处理一个最新采样的词元（在偏移 `t = T_p, T_p+1, ...` 处 `n = 1`）：

```{.python .input #kv-cache-the-cached-forward-pass-2}
%%tab pytorch
def sample(logits, temperature=1.0, top_k=None):
    """One token per row of logits (batch, vocab), as generate draws it."""
    logits = logits / temperature
    if top_k is not None:
        cutoff = torch.topk(logits, top_k).values[:, -1:]
        logits = logits.masked_fill(logits < cutoff, -torch.inf)
    return torch.multinomial(F.softmax(logits, -1), 1)

# One-token steps of fixed shape, compiled once and replayed as CUDA graphs
# (mode='reduce-overhead' sets the first option; the second turns off a
# one-pass softmax that does not apply to a single query over a long cache)
decode_step = torch.compile(forward_cached, dynamic=True, options={
    'triton.cudagraphs': True, 'online_softmax': False})

@torch.inference_mode()
def decode(model, logits, ks, vs, t, num_tokens, temperature=1.0,
           top_k=None):
    """Sample num_tokens tokens per sequence, the first from logits and
    each next one after a step at positions t, t + 1, ...; returns them as
    (batch, num_tokens), and the cache."""
    pos = torch.arange(t, t + num_tokens, device=logits.device)
    tokens = [sample(logits, temperature, top_k)]
    for i in range(num_tokens - 1):  # No step after the last token
        logits, ks, vs = decode_step(model, tokens[-1], ks, vs, pos[i])
        tokens.append(sample(logits, temperature, top_k))
    return torch.cat(tokens, 1), ks, vs

@d2l.add_to_class(d2l.GPT)
def generate_cached(self, prefix, num_tokens, temperature=1.0, top_k=None):
    """Sample as generate does, but never recompute the prefix."""
    assert len(prefix) + num_tokens <= self.max_len, 'cache overflow'
    X = torch.tensor(prefix, device=next(self.parameters()).device)[None]
    ks, vs = init_cache(self, 1, len(prefix) + num_tokens)
    with torch.inference_mode():  # Prefill: the whole prompt in one call
        logits, ks, vs = forward_cached(self, X, ks, vs, 0)
    tokens = decode(self, logits, ks, vs, len(prefix), num_tokens,
                    temperature, top_k)[0]
    return list(prefix) + tokens[0].tolist()
```

```{.python .input #kv-cache-the-cached-forward-pass-2}
%%tab jax
def sample(logits, key, temperature=1.0, top_k=None):
    """One token per row of logits (batch, vocab), as generate draws it."""
    logits = logits / temperature
    if top_k is not None:
        cutoff = jax.lax.top_k(logits, top_k)[0][:, -1:]
        logits = jnp.where(logits < cutoff, -jnp.inf, logits)
    return jax.random.categorical(key, logits)[:, None]

@partial(jax.jit, static_argnames=('graphdef', 'num_tokens', 'top_k'),
         donate_argnames=('ks', 'vs'))
def decode(graphdef, params, X, ks, vs, t, num_tokens, key,
           temperature=1.0, top_k=None):
    """Feed X at positions t, t + 1, ..., then sample num_tokens tokens
    per sequence; returns them as (batch, num_tokens), and the cache."""
    model = nnx.merge(graphdef, params)
    logits, ks, vs = forward_cached(model, X, ks, vs, t)  # Prefill
    first = sample(logits, jax.random.fold_in(key, 0), temperature, top_k)
    tokens = jnp.zeros((X.shape[0], num_tokens), jnp.int32).at[:, 0].set(
        first[:, 0])
    def step(i, carry):  # Feed token i - 1, sample token i
        ks, vs, tokens = carry
        logits, ks, vs = forward_cached(model, tokens[:, i - 1, None], ks, vs,
                                        t + X.shape[1] + i - 1)
        token = sample(logits, jax.random.fold_in(key, i), temperature, top_k)
        return ks, vs, tokens.at[:, i].set(token[:, 0])
    ks, vs, tokens = jax.lax.fori_loop(1, num_tokens, step, (ks, vs, tokens))
    return tokens, ks, vs

@d2l.add_to_class(d2l.GPT)
def generate_cached(self, prefix, num_tokens, temperature=1.0, top_k=None):
    """Sample as generate does, but never recompute the prefix."""
    assert len(prefix) + num_tokens <= self.max_len, 'cache overflow'
    ks, vs = init_cache(self, 1, len(prefix) + num_tokens)
    tokens = decode(*nnx.split(self), jnp.asarray(prefix)[None], ks, vs, 0,
                    num_tokens, d2l.get_key(), temperature, top_k)[0]
    return list(prefix) + jax.device_get(tokens)[0].tolist()
```

### 验证精确等价
:label:`subsec_kv-cache-same-logits`

在计时 `generate_cached` 之前，我们先验证：对一个提示做 prefill、再逐词元步进缓存，所得 logits 与对完整序列一次性运行 `model(X)` 的结果**完全相同**（在浮点舍入误差 $\sim 10^{-6}$ 之内），这对 `pos='rope'` 与 `pos='learned'` 均成立：

```{.python .input #kv-cache-checking-the-cache-2}
%%tab pytorch
gpt = d2l.GPT
```

```{.python .input #kv-cache-checking-the-cache-2}
%%tab jax
def gpt(*args, **kwargs):  # Fresh random weights for every model
    return d2l.GPT(*args, **kwargs, rngs=nnx.Rngs(d2l.get_key()))
```

现在我们分别在旋转位置编码（`pos='rope'`）与可学习的绝对位置编码（`pos='learned'`）下实例化一个 3 块的 `GPT`，一次调用对一条 48 词元序列的前 $16$ 个词元做 prefill，再逐词元步进剩余的 $32$ 个位置，并测量相对完整无缓存前向传播 `model(x)` 的最大绝对偏差：

```{.python .input #kv-cache-same-logits-measured-1}
%%tab pytorch
for pos in ('rope', 'learned'):
    model = gpt(vocab_size=97, num_hiddens=128, num_heads=4, num_blks=3,
                pos=pos).eval()
    x = torch.randint(0, 97, (1, 48))
    ks, vs = init_cache(model, 1, 48)
    with torch.inference_mode():
        full = model(x)[0, 15:]  # Logits after positions 15, ..., 47
        logits, ks, vs = forward_cached(model, x[:, :16], ks, vs, 0)
        outs = [logits]
        for t in range(16, 48):
            logits, ks, vs = forward_cached(model, x[:, t:t + 1], ks, vs, t)
            outs.append(logits)
    err = (torch.cat(outs) - full).abs().max()
    print(f'{pos}: max |full - cached| = {err:.1e}')
```

```{.python .input #kv-cache-same-logits-measured-1}
%%tab jax
with jax.default_matmul_precision('highest'):
    for pos in ('rope', 'learned'):
        model = gpt(vocab_size=97, num_hiddens=128, num_heads=4,
                    num_blks=3, pos=pos)
        model.eval()
        x = jax.random.randint(d2l.get_key(), (1, 48), 0, 97)
        full = model(x)[0, 15:]  # Logits after positions 15, ..., 47
        ks, vs = init_cache(model, 1, 48)
        logits, ks, vs = forward_cached(model, x[:, :16], ks, vs, 0)
        outs = [logits]
        for t in range(16, 48):
            logits, ks, vs = forward_cached(model, x[:, t:t + 1], ks, vs, t)
            outs.append(logits)
        err = jnp.abs(jnp.concatenate(outs) - full).max()
        print(f'{pos}: max |full - cached| = {err:.1e}')
```

### 测量从二次到线性的加速
:label:`subsec_kv-cache-speedup`

在一个 12 层的 GPT-2 规模模型（$d = 768, H = 12, L = 12$）上，把对 $n$ 个词元的一次无缓存前向传播的墙钟时间（`time_forward`，朴素解码在*每一*步都重复它）与上下文长度为 $n$ 时一次带缓存的解码步（`time_decode`）相比较，说明了为什么长上下文生成必须使用缓存：

```{.python .input #kv-cache-same-logits-measured-2}
%%tab pytorch
torch.set_float32_matmul_precision('high')  # fp32 matmuls may use tf32
device = d2l.try_gpu()
model = gpt(vocab_size=50257, num_hiddens=768, num_heads=12, num_blks=12,
            max_len=4096).to(device).eval()  # GPT-2's vocabulary and size
print(f'{d2l.num_params(model) / 1e6:.0f}M parameters')
```

```{.python .input #kv-cache-same-logits-measured-2}
%%tab jax
model = gpt(vocab_size=50257, num_hiddens=768, num_heads=12, num_blks=12,
            max_len=4096)  # GPT-2's vocabulary and size
model.eval()
print(f'{d2l.num_params(model) / 1e6:.0f}M parameters')
```

接下来，我们用 `d2l.Benchmark` 定义两个计时辅助函数：`time_forward(model, n)` 测量对 $n$ 个词元的一次编译后完整前缀前向传播，`time_decode(model, batch_size, n)` 则对从上下文长度 $n$ 开始的 $32$ 个单词元带缓存解码步的墙钟延迟取平均：

```{.python .input #kv-cache-checking-the-cache-3}
%%tab pytorch
def time_forward(model, n):
    """Seconds for a compiled forward pass over n random tokens."""
    device = next(model.parameters()).device
    x = torch.randint(0, model.token_emb.num_embeddings, (1, n),
                      device=device)
    forward = torch.compile(model)
    with torch.inference_mode():
        return d2l.Benchmark(lambda: forward(x)[:, -1]).time

def time_decode(model, batch_size, n):
    """Seconds per decode step for batch_size sequences at context n,
    averaged over 32 steps."""
    device = next(model.parameters()).device
    logits = torch.zeros(batch_size, model.token_emb.num_embeddings,
                         device=device)  # Uniform: random first tokens
    ks, vs = init_cache(model, batch_size, n + 32)
    return d2l.Benchmark(
        lambda: decode(model, logits, ks, vs, n, 33)).time / 32
```

```{.python .input #kv-cache-checking-the-cache-3}
%%tab jax
@partial(jax.jit, static_argnames='graphdef')
def last_logits(graphdef, params, X):
    """The step of naive generation: a forward pass over all of X."""
    return nnx.merge(graphdef, params)(X)[:, -1]

def time_forward(model, n):
    """Seconds for a forward pass over n random tokens."""
    graphdef, params = nnx.split(model)
    x = jax.random.randint(d2l.get_key(), (1, n), 0,
                           model.token_emb.num_embeddings)
    return d2l.Benchmark(lambda: last_logits(graphdef, params, x)).time

def time_decode(model, batch_size, n):
    """Seconds per decode step for batch_size sequences at context n,
    averaged over 32 steps."""
    graphdef, params = nnx.split(model)
    x = jax.random.randint(d2l.get_key(), (batch_size, 1), 0,
                           model.token_emb.num_embeddings)
    cache = init_cache(model, batch_size, n + 32)
    def run():
        nonlocal cache  # decode consumes the cache and returns it updated
        tokens, *cache = decode(graphdef, params, x, *cache, n - 1, 32,
                                d2l.get_key())
        return tokens
    return d2l.Benchmark(run).time / 32
```

把上下文长度 $n$ 从 $256$ 到 $4{,}032$ 词元按 2 的幂次扫描，对比每个无缓存步的线性增长与带缓存解码步近乎平坦的延迟：

```{.python .input #kv-cache-checking-the-cache-4}
%%tab pytorch, jax
lengths, t_naive, t_cached = [256, 512, 1024, 2048, 4032], [], []
for n in lengths:
    t_naive.append(time_forward(model, n))
    t_cached.append(time_decode(model, 1, n))
    print(f'n={n:4d}: naive {1e3 * t_naive[-1]:5.1f} ms, '
          f'cached {1e3 * t_cached[-1]:4.1f} ms per token')
```

在对数--对数坐标上绘制两条每词元延迟曲线，可以看到朴素步的开销与上下文长度 $n$ 成正比地增长，而带缓存的步几乎平坦（新查询仍要与全部 $n$ 个缓存键打分，但这一开销的常数很小）：

```{.python .input #kv-cache-checking-the-cache-1}
%%tab pytorch, jax
d2l.plot(lengths, [[1e3 * t for t in t_naive], [1e3 * t for t in t_cached]],
         'context length', 'ms per token', legend=['naive', 'cached'],
         xscale='log', yscale='log')
```

在一条 $3{,}584$ 词元提示之后端到端生成 $256$ 个新词元，把 `model.generate` 替换为 `model.generate_cached` 累计可带来一个数量级以上的墙钟加速：

```{.python .input #kv-cache-same-logits-measured-3}
%%tab pytorch, jax
prefix = list(range(3584))  # Any token ids will do for timing
for name, gen in (('naive ', model.generate),
                  ('cached', model.generate_cached)):
    t = d2l.Benchmark(lambda: gen(prefix, 256), warmup=1, repeats=1).time
    print(f'{name}: 256 tokens in {t:4.1f} s = {256 / t:5.1f} tokens/s')
```

## 内存容量与硬件屋顶线
:label:`subsec_kv-cache-memory`

对一个含 $L$ 个块、批大小 $B$、序列长度 $n$、以及 $H_{\textrm{kv}}$ 个宽度为 $d_h$ 的键--值头、每个数按 $b$ 字节存储（$b = 4$ 对应 FP32，$2$ 对应 BF16/FP16，$1$ 对应 FP8）的模型，每个块存储两个形状为 $(B, H_{\textrm{kv}}, n, d_h)$ 的张量（$\mathbf{K}$ 和 $\mathbf{V}$）。因此键--值缓存的总占用为

$$
M_{\textrm{KV}}(n, B) \;=\; 2 \, b \, B \, L \, n \, H_{\textrm{kv}} \, d_h \;\;\textrm{bytes}.
$$
:eqlabel:`eq_kv-cache-bytes`

```{.python .input #kv-cache-memory-required-by-the-kv-cache-1}
%%tab pytorch, jax
#@save
def kv_cache_bytes(model, num_tokens, batch_size=1, bytes_per_elem=4):
    """Bytes of the keys and values of num_tokens positions in every block
    of a GPT, for batch_size sequences."""
    attn = model.blks[0].attention
    return (2 * len(model.blks) * attn.kv_hiddens * num_tokens * batch_size
            * bytes_per_elem)
```

在 $n = 4{,}096$ 词元上对我们这个 124M 参数的 FP32 模型求值 `kv_cache_bytes`，证实已分配的缓存缓冲区与 :eqref:`eq_kv-cache-bytes` 一致（$288\textrm{ MiB}$），并且已超过模型权重 $471\textrm{ MiB}$ 占用量的一半：

```{.python .input #kv-cache-the-memory-bill}
%%tab pytorch, jax
bytes_per_param = 4  # fp32 weights
weight_bytes = bytes_per_param * d2l.num_params(model)
ks, vs = init_cache(model, 1, 4096)
print(f'cache buffers {sum(u.nbytes for u in ks + vs) / 2**20:.0f} MiB, '
      f'formula {kv_cache_bytes(model, 4096) / 2**20:.0f} MiB, '
      f'weights {weight_bytes / 2**20:.0f} MiB')
```

### 屋顶线上的 prefill 与 decode
:label:`subsec_kv-cache-prefill-decode`

为什么一次 2,048 词元的 prefill 单次调用的耗时，竟与约十五个单词元的 decode 步处于同一数量级？**屋顶线模型**（:numref:`fig_kv-cache-roofline`）用**算术强度**（每在 HBM 与计算单元之间搬运 1 字节所执行的 FLOPs）解释了这一差异：

- **Prefill（$n = 2048$ 词元并行，受算力约束）：** 每个权重矩阵 $\mathbf{W}$ 从 HBM 读入一次，与 $B n$ 个词元向量相乘（$b_w N_{\textrm{params}}$ 个权重字节对应 $2 B n N_{\textrm{params}}$ 次 FLOPs），算术强度约为 $\sim 2 B n / b_w \gg 80\textrm{ FLOPs/byte}$——远高于 GPU 的脊点，使张量核心饱和。
- **单流 decode（$B = 1$，每步 1 个词元，受内存带宽约束）：** 每一步只做 $2 N_{\textrm{params}}$ 次矩阵--向量 FLOPs，同时却要把**全部** $b_w N_{\textrm{params}}$ 个权重字节加上 $M_{\textrm{KV}}(n, 1)$ 个缓存字节从 HBM 流式读入，算术强度不超过 $2 / b_w \approx 0.5\textrm{ FLOPs/byte}$（FP32 下；BF16 下为 $1.0\textrm{ FLOP/byte}$）——比算力顶线低 $100\times$ 以上。

![RTX 4090 的 fp32 屋顶线。可达吞吐量是算力顶线（约 83 TFLOP/s）与算术强度乘以内存带宽（约 1 TB/s）两者中的较小者；两者在约 82 FLOPs/byte 的脊点处相交。在上下文为 2,048 词元时，GPT-2 规模模型的一个 decode 步每字节执行 0.38 FLOPs，位于带宽斜面的远下方；而一次 2,048 词元的 prefill（按 780 计，仅计权重与缓存）位于顶线之下。](../img/mdl-transformers-roofline.svg)
:label:`fig_kv-cache-roofline`

```{.python .input #kv-cache-prefill-is-compute-bound-decode-is-memory-bound}
%%tab pytorch, jax
t_prefill = time_forward(model, 2048)
t_decode = time_decode(model, 1, 2048)
```

把所得的词元吞吐量与算术强度同 $1\textrm{ TB/s}$ 的 HBM 带宽预算比较，可以说明为什么单流 decode 受内存带宽约束、而一次 $2{,}048$ 词元的 prefill 的吞吐量能高出 $100\times$ 以上：

```{.python .input #kv-cache-prefill-and-decode-1}
%%tab pytorch, jax
bandwidth = 1e12  # bytes/s, about an RTX 4090
flops = 2 * d2l.num_params(model)  # One decode step at context 2048
moved = weight_bytes + kv_cache_bytes(model, 2048)
print(f'prefill: {2048 / t_prefill:6.0f} tokens/s')
print(f'decode:  {1 / t_decode:6.0f} tokens/s, bandwidth ceiling '
      f'{bandwidth / moved:.0f} tokens/s')
print(f'FLOPs per byte: decode {flops / moved:.2f}, '
      f'prefill about {2048 * flops / moved:.0f}')
```

### 批式解码
:label:`subsec_kv-cache-batching`

由于单流 decode 步（$B = 1$）的耗时都花在从 HBM 流式读取模型的权重字节 $M_{\textrm{weights}} = b_w N_{\textrm{params}}$ 上，同时对 $B$ 条序列解码时，每次权重读取都可在全部 $B$ 个词元之间复用，而只需读取 $B$ 个各不相同的键--值缓存（$B \, M_{\textrm{KV}}(n, 1)$ 字节）。在内存带宽 $\mathcal{B}_{\textrm{HBM}}$（字节/秒）下，受带宽约束的解码吞吐量（词元/秒）为

$$
\textrm{Throughput}(B, n) \;\le\; \frac{B \, \mathcal{B}_{\textrm{HBM}}}{M_{\textrm{weights}} + B \, M_{\textrm{KV}}(n, 1)}.
$$
:eqlabel:`eq_kv-cache-batch-throughput`

在较小的批大小下（$B \, M_{\textrm{KV}} \ll M_{\textrm{weights}}$），吞吐量随 $B$ 近线性增长（"免费批处理"）；当 $B$ 或 $n$ 变得很大（$B \, M_{\textrm{KV}} \gg M_{\textrm{weights}}$）时，键--值缓存读取主导 HBM 流量，吞吐量饱和于**键--值带宽顶线** $\mathcal{B}_{\textrm{HBM}} / M_{\textrm{KV}}(n, 1)$：

```{.python .input #kv-cache-batched-decoding}
%%tab pytorch, jax
batches, measured, bounds = [1, 4, 16, 64], [], []
for n in (128, 1024):
    measured.append([b / time_decode(model, b, n) for b in batches])
    nc = kv_cache_bytes(model, n)  # One sequence's cache
    bounds.append([b * bandwidth / (weight_bytes + b * nc) for b in batches])
    print(f'n={n}: ' + ', '.join(f'{r:.0f}' for r in measured[-1])
          + ' tokens/s')
d2l.plot(batches, measured + bounds, 'batch size', 'tokens per second',
         legend=['n=128', 'n=1024'], fmts=('C0-o', 'C1-s', 'C0:', 'C1:'),
         xscale='log', yscale='log', legend_loc='lower right')
```

## 缩减键--值缓存
:label:`sec_kv-cache-reduction`

由于内存容量（:eqref:`eq_kv-cache-bytes`）与大批解码吞吐量顶线（:eqref:`eq_kv-cache-batch-throughput`）都由每条序列的缓存大小 $M_{\textrm{KV}}(n, 1) = 2 b L n H_{\textrm{kv}} d_h$ 决定，现代 Transformer 架构沿三个相互正交的轴压缩乘积 $n \cdot H_{\textrm{kv}} \cdot d_h$：

1. **更少的键--值头（$H_{\textrm{kv}} < H$）：** 分组查询注意力（GQA） :cite:`Ainslie.Lee-Thorp.Jong.ea.2023` 与多查询注意力（MQA） :cite:`Shazeer.2019` 让每个键--值头被 $G = H / H_{\textrm{kv}}$ 个查询头共享（:numref:`fig_gqa`）。
2. **更窄的每词元表示（$2 H_{\textrm{kv}} d_h \to r$）：** 低秩键--值投影与多头潜注意力（MLA） :cite:`Liu.Feng.Xue.ea.2024` 把所有头的键和值压缩成一个低维潜向量（:numref:`subsec_kv-cache-low-rank`）。
3. **更短的缓存上下文（$n \to w + s$）：** 滑动窗口注意力淘汰超过窗口 $w$ 的旧词元，同时保留 $s \ge 1$ 个初始的**注意力汇聚点**词元 :cite:`Xiao.Tian.Chen.ea.2024`，使 softmax 分母保持稳定（:numref:`subsec_kv-cache-sinks`）。

![查询头与其所读取的键--值头。多头注意力给每个查询头一个自己的键--值头；分组查询注意力在每组查询头间共享一个；多查询注意力在全部查询头间共享单一一个。缓存随键--值头的数量而缩放。](../img/mdl-transformers-gqa.svg)
:label:`fig_gqa`

### 轴 1：分组查询注意力与检查点上训练
:label:`subsec_kv-cache-gqa-quality`

我们的 `CausalAttention` 类（:numref:`sec_gpt`）已接受 `num_kv_heads` 参数：令 $H_{\textrm{kv}} = H / G$ 即可缩小 $\mathbf{W}_{qkv}$，并把 $M_{\textrm{KV}}$ 削减为原来的 $1/G$（$G = H / H_{\textrm{kv}}$）。此外，:citet:`Ainslie.Lee-Thorp.Jong.ea.2023` 证明，一个已有的多头检查点（$H_{\textrm{kv}} = H$）可以通过对每组 $G$ 个键与值投影头做**均值池化**（`pool_heads`）、再以原始训练预算的一小部分（$\sim 5\text{--}10\%$）做**上训练**（uptraining），转换为 GQA 或 MQA 模型。

我们在两组实验中对比：从头训练我们的 6 块字节级 `GPT`（$H = 8$）1,000 步（$H_{\textrm{kv}} \in \{8, 2\}$，其中 $H_{\textrm{kv}} = 2$ 只训练 50 步），与把训练好的 $H_{\textrm{kv}} = 8$ 检查点转换为 $H_{\textrm{kv}} = 2$——分别采用均值池化与保留每组第一个头——两者均在零样本（0 步）以及 50 和 100 步（$10\%$）上训练后比较：

```{.python .input #kv-cache-reduction-cache-size-and-validation-loss-1}
%%tab pytorch
def pool_heads(target, source, pool):
    """Load the weights of source into target, which has fewer key-value
    heads. Each key (and value) projection of target is the mean of those
    of a group of consecutive heads of source (pool='mean'), or the first
    of them (pool='first')."""
    src, tgt = source.blks[0].attention, target.blks[0].attention
    group = src.num_kv_heads // tgt.num_kv_heads
    state = source.state_dict()
    for name, W in state.items():
        if name.endswith('W_qkv.weight'):  # Rows: d queries, keys, values
            q, k, v = W.split([W.shape[1], src.kv_hiddens, src.kv_hiddens])
            k, v = (u.unflatten(0, (tgt.num_kv_heads, group, -1))
                    for u in (k, v))
            k, v = ((u.mean(1) if pool == 'mean' else u[:, 0]).flatten(0, 1)
                    for u in (k, v))
            state[name] = torch.cat([q, k, v])
    target.load_state_dict(state)
    return target.to(next(source.parameters()).device)
```

```{.python .input #kv-cache-reduction-cache-size-and-validation-loss-1}
%%tab jax
def pool_heads(target, source, pool):
    """Load the weights of source into target, which has fewer key-value
    heads. Each key (and value) projection of target is the mean of those
    of a group of consecutive heads of source (pool='mean'), or the first
    of them (pool='first')."""
    src, tgt = source.blks[0].attention, target.blks[0].attention
    group = src.num_kv_heads // tgt.num_kv_heads
    def convert(path, W):
        if 'W_qkv' not in jax.tree_util.keystr(path):
            return W
        d = W.shape[0]  # Kernel columns: d queries, keys, values
        q, k, v = jnp.split(W, [d, d + src.kv_hiddens], axis=1)
        k, v = (u.reshape(d, tgt.num_kv_heads, group, -1) for u in (k, v))
        k, v = ((u.mean(2) if pool == 'mean' else u[:, :, 0]).reshape(d, -1)
                for u in (k, v))
        return jnp.concatenate([q, k, v], axis=1)
    nnx.update(target, jax.tree_util.tree_map_with_path(
        convert, nnx.state(source, nnx.Param)))
    return target
```

现在我们在 `WikiText103` 上以 $H_{\textrm{kv}} \in \{8, 2\}$ 训练这个 6 块字节级 `GPT`，并在 $0$、$50$、$100$ 步上训练期间，用 `'mean'` 与 `'first'` 两种头池化评估 `pool_heads`：

```{.python .input #kv-cache-cache-against-quality}
%%tab pytorch, jax
data = d2l.WikiText103(batch_size=64, num_steps=128)

def trained(num_kv_heads, num_steps=1000):
    """A d2l.GPT trained from scratch with the recipe of the GPT section."""
    lm = gpt(len(data.vocab), num_kv_heads=num_kv_heads)
    optimizer = d2l.LMOptimizer(lm, lr=2e-3, num_steps=num_steps,
                                warmup=min(100, num_steps // 10))
    d2l.train_steps(lm, data, optimizer, num_steps)
    return lm

def val_loss(lm):
    return math.log(d2l.lm_perplexity(lm, data.val_dataloader()))

for run in (1, 2):
    mha = trained(8)
    print(f'run {run}, trained from scratch: H_kv=8 {val_loss(mha):.2f}, '
          f'H_kv=2 {val_loss(trained(2)):.2f}, '
          f'H_kv=2 for 50 steps only {val_loss(trained(2, 50)):.2f}')
    for pool in ('mean', 'first'):
        lm = pool_heads(gpt(len(data.vocab), num_kv_heads=2), mha, pool)
        losses = [val_loss(lm)]
        optimizer = d2l.LMOptimizer(lm, lr=3e-4, num_steps=10**9, warmup=0)
        for _ in range(2):  # Uptraining at a constant rate
            d2l.train_steps(lm, data, optimizer, 50)
            losses.append(val_loss(lm))
        print(f'  H_kv=8 converted by {pool:5s}: {losses[0]:.2f}, after 50 '
              f'steps {losses[1]:.2f}, after 100 steps {losses[2]:.2f}')
```

在 4 个查询头之间共享键和值（$H_{\textrm{kv}} = 2$，键--值缓存缩小为 $1/4$）时，从头训练不会带来可测得的质量损失（1.34--1.35 对 1.34 nats/byte）。头池化从约 2.8 nats/byte 起步，100 步上训练可把均值池化模型恢复到约 1.47，相当于回到原点的约 90%；而从头只训练 50 步仅能达到约 2.7，且上训练后保留每组第一个头的方式落后于均值池化。

### 轴 2：低秩键--值投影
:label:`subsec_kv-cache-low-rank`

能否不减少头的数量 $H_{\textrm{kv}}$，而把第 $i$ 层中每个词元拼接而成的 $2 d$ 维键--值向量 $[\mathbf{k}_t; \mathbf{v}_t] \in \mathbb{R}^{2d}$ 压缩到一个秩为 $r$ 的子空间（$r \ll 2d$）？我们在预训练好的 **GPT-2 Small**（`124M`，其中 $d = 768$、$2d = 1536$）上，针对《时间机器》（The Time Machine）的一段 $T = 1024$ 词元文本直接检验这一点：

```{.python .input #kv-cache-compressing-the-cache-further-1}
%%tab pytorch
gpt2, enc = d2l.load_gpt2().to(device), d2l.gpt2_tokenizer()
fname = d2l.download(d2l.DATA_URL + 'timemachine.txt', '../data',
                     '090b5e7e70c295757f55df93cb0a180b9691891a')
tokens = torch.tensor(enc.encode(open(fname).read()), device=device)
x, calib = tokens[None, :1024], tokens[None, 1024:2048]
print(f'{len(tokens)} tokens of The Time Machine')
```

```{.python .input #kv-cache-compressing-the-cache-further-1}
%%tab jax
gpt2, enc = d2l.load_gpt2(), d2l.gpt2_tokenizer()
fname = d2l.download(d2l.DATA_URL + 'timemachine.txt', '../data',
                     '090b5e7e70c295757f55df93cb0a180b9691891a')
tokens = jnp.asarray(enc.encode(open(fname).read()))
x, calib = tokens[None, :1024], tokens[None, 1024:2048]
print(f'{len(tokens)} tokens of The Time Machine')
```

为在不重写 `GPT` 的情况下拦截并变换每一层内部的键和值，我们定义了 `forward_blocks(model, X, attn_fn)`，它把第 $i$ 块的注意力委托给回调 `attn_fn(q, k, v, i)`；我们验证标准因果注意力与 `gpt2(x)` 在 $10^{-5}$ 以内一致，同时在位置 $512 \dots 1023$ 上确立基准 `tail_loss`：

```{.python .input #kv-cache-compressing-the-cache-further-2}
%%tab pytorch
def forward_blocks(model, X, attn_fn):
    """The forward pass of a d2l.GPT with attention computed by
    attn_fn(q, k, v, i) in block i, on inputs of shape (batch, heads,
    length, head width)."""
    assert all(blk.pre_norm for blk in model.blks), 'pre-norm blocks only'
    H = model.token_emb(X)
    if model.pos == 'learned':
        H = H + model.pos_emb(torch.arange(X.shape[1], device=X.device))
    for i, blk in enumerate(model.blks):
        attn = blk.attention
        Y = attn_fn(*attn.qkv(blk.norm1(H)), i)
        H = H + attn.W_o(Y.transpose(1, 2).flatten(2))
        H = H + blk.ffn(blk.norm2(H))
    return F.linear(model.norm(H), model.token_emb.weight)

def tail_loss(logits, X):
    """Mean loss of the next-token predictions from position 512 on."""
    return F.cross_entropy(logits[0, 512:-1], X[0, 513:])

causal = lambda q, k, v, i: F.scaled_dot_product_attention(
    q, k, v, is_causal=True)
with torch.inference_mode():
    logits = forward_blocks(gpt2, x, causal)
    print(f'helper vs model: max deviation '
          f'{(logits - gpt2(x)).abs().max():.1e}')
    full = tail_loss(logits, x)
print(f'full attention: loss {full:.2f}, perplexity {full.exp():.0f}')
```

```{.python .input #kv-cache-compressing-the-cache-further-2}
%%tab jax
def forward_blocks(model, X, attn_fn):
    """The forward pass of a d2l.GPT with attention computed by
    attn_fn(q, k, v, i) in block i, on inputs of shape (batch, heads,
    length, head width)."""
    assert all(blk.pre_norm for blk in model.blks), 'pre-norm blocks only'
    H = model.token_emb(X)
    if model.pos == 'learned':
        H = H + model.pos_emb(jnp.arange(X.shape[1]))
    for i, blk in enumerate(model.blks):
        attn = blk.attention
        Y = attn_fn(*attn.qkv(blk.norm1(H)), i)
        H = H + attn.W_o(Y.swapaxes(1, 2).reshape(*X.shape, -1))
        H = H + blk.ffn(blk.norm2(H))
    return model.token_emb.attend(model.norm(H))

def tail_loss(logits, X):
    """Mean loss of the next-token predictions from position 512 on."""
    return optax.softmax_cross_entropy_with_integer_labels(
        logits[0, 512:-1], X[0, 513:]).mean()

def causal(q, k, v, i):
    """Fused causal attention; the kernel wants (batch, length, ...)."""
    return jax.nn.dot_product_attention(
        *(u.swapaxes(1, 2) for u in (q, k, v)), is_causal=True).swapaxes(1, 2)

logits = forward_blocks(gpt2, x, causal)
print(f'helper vs model: max deviation '
      f'{jnp.abs(logits - gpt2(x)).max():.1e}')
full = tail_loss(logits, x)
print(f'full attention: loss {full:.2f}, perplexity {jnp.exp(full):.0f}')
```

我们用该书的后续 1,024 个词元（`calib`）为每一层拼接的键--值行拟合一个经验 PCA/SVD 基 $\mathbf{U}_i \in \mathbb{R}^{2d \times r}$（`fit_bases`），并把被评估段落 `x` 的键和值投影到前 $r \in \{512, 256, 128\}$ 个方向（`projected`），以此衡量即便不重新训练，GPT-2 的键--值缓存有多可压缩：

```{.python .input #kv-cache-low-rank-keys-and-values}
%%tab pytorch
def kv_rows(k, v):
    """Keys and values of all heads of each token as one row: (T, 2d)."""
    return torch.cat([u[0].transpose(0, 1).flatten(1) for u in (k, v)], 1)

def fit_bases(model, X):
    """Right singular vectors of the key-value rows of X in every block."""
    bases = []
    def fit(q, k, v, i):
        bases.append(torch.linalg.svd(kv_rows(k, v), full_matrices=False)[2])
        return causal(q, k, v, i)
    forward_blocks(model, X, fit)
    return bases

def projected(bases, r):
    """Attention with keys and values projected onto the top r bases."""
    def attn_fn(q, k, v, i):
        P = bases[i][:r]  # (r, 2d), orthonormal rows
        KV = kv_rows(k, v) @ P.T @ P
        k, v = (u.unflatten(1, (k.shape[1], -1)).transpose(0, 1)[None]
                for u in KV.chunk(2, 1))
        return causal(q, k, v, i)
    return attn_fn

with torch.inference_mode():
    bases = fit_bases(gpt2, calib)
    for r in (512, 256, 128):
        loss = tail_loss(forward_blocks(gpt2, x, projected(bases, r)), x)
        print(f'rank {r} of 768: loss {loss:.2f}, '
              f'perplexity {loss.exp():.0f}')
```

```{.python .input #kv-cache-low-rank-keys-and-values}
%%tab jax
def kv_rows(k, v):
    """Keys and values of all heads of each token as one row: (T, 2d)."""
    return jnp.concatenate(
        [u[0].swapaxes(0, 1).reshape(u.shape[2], -1) for u in (k, v)], 1)

def fit_bases(model, X):
    """Right singular vectors of the key-value rows of X in every block."""
    bases = []
    def fit(q, k, v, i):
        bases.append(jnp.linalg.svd(kv_rows(k, v), full_matrices=False)[2])
        return causal(q, k, v, i)
    forward_blocks(model, X, fit)
    return bases

def projected(bases, r):
    """Attention with keys and values projected onto the top r bases."""
    def attn_fn(q, k, v, i):
        P = bases[i][:r]  # (r, 2d), orthonormal rows
        KV = kv_rows(k, v) @ P.T @ P
        k, v = (u.reshape(u.shape[0], k.shape[1], -1).swapaxes(0, 1)[None]
                for u in jnp.split(KV, 2, axis=1))
        return causal(q, k, v, i)
    return attn_fn

bases = fit_bases(gpt2, calib)
for r in (512, 256, 128):
    loss = tail_loss(forward_blocks(gpt2, x, projected(bases, r)), x)
    print(f'rank {r} of 768: loss {loss:.2f}, '
          f'perplexity {jnp.exp(loss):.0f}')
```

由于每个块用同一个矩阵与一个偏置、从 $d$ 维输入算出它的 $2d$ 个键和值，它们位于一个仅 $d = 768$ 维的仿射子空间中——这正是输出中"of 768"的含义。即便是事后线性投影，也能把 GPT-2 的键--值向量压缩 $6\times$（$r = 256$，取自 $2d = 1536$）而无可测得的质量下降（3.61 对 3.58 nats），而 $r = 128$ 则要付出超过半个 nat 的代价；当低秩瓶颈像 DeepSeek-V2/V3 的**多头潜注意力（MLA）** :cite:`Liu.Feng.Xue.ea.2024` 那样端到端训练时，一个 512 维的潜向量即可替代所有头的键和值，压缩比 $>16\times$。

### 轴 3：滑动窗口与注意力汇聚点
:label:`subsec_kv-cache-sinks`

我们的第三个轴把缓存中存储的序列长度 $n$ 限制为最近 $w$ 个词元的滚动窗口（:numref:`sec_windowed-linear-attention`）。然而，如果对预训练好的 GPT-2 在一个 1,024 词元段落上施加纯滑动窗口（$w = 256$），尾部词元（$t \ge 512$）上的交叉熵会从约 $3.6$ nats 跳升到 $8$ nats 以上。

为理解原因，`sink_mass` 度量了 GPT-2 的 12 层中，位置 $t \ge 64$ 的查询分配给**词元 0**（序列的第一个词元）的平均注意力概率：

```{.python .input #kv-cache-a-window-needs-a-sink-1}
%%tab pytorch
def sink_mass(model, X):
    """Mean attention weight on token 0 of the queries from position 64
    on, one entry per block."""
    masses = []
    def watch(q, k, v, i):  # Explicit causal attention
        scores = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
        alpha = d2l.masked_softmax(scores, d2l.causal_mask(
            q.shape[2], device=q.device))
        masses.append(alpha[..., 64:, 0].mean())
        return alpha @ v
    forward_blocks(model, X, watch)
    return masses

with torch.inference_mode():
    masses = sink_mass(gpt2, x)
print('mean attention weight on token 0 (uniform would be about 0.003)')
print('block ' + ''.join(f'{i:6d}' for i in range(len(masses))))
print('weight' + ''.join(f'{m:6.2f}' for m in torch.stack(masses).tolist()))
```

```{.python .input #kv-cache-a-window-needs-a-sink-1}
%%tab jax
def sink_mass(model, X):
    """Mean attention weight on token 0 of the queries from position 64
    on, one entry per block."""
    masses = []
    def watch(q, k, v, i):  # Explicit causal attention
        scores = q @ k.swapaxes(-1, -2) / math.sqrt(q.shape[-1])
        alpha = d2l.masked_softmax(scores, d2l.causal_mask(q.shape[2]))
        masses.append(alpha[..., 64:, 0].mean())
        return alpha @ v
    forward_blocks(model, X, watch)
    return masses

masses = sink_mass(gpt2, x)
print('mean attention weight on token 0 (uniform would be about 0.003)')
print('block ' + ''.join(f'{i:6d}' for i in range(len(masses))))
print('weight' + ''.join(f'{m:6.2f}' for m in jax.device_get(masses)))
```

在 GPT-2 的中层和上层，查询会把其全部注意力权重的 **30% 到接近 60% 放在词元 0 上**，无论位置 0 上是哪个词。由于 softmax 概率之和必须为 $1$，当没有局部词元匹配时，注意力头便利用最早的词元（唯一对每个因果查询都可见的位置）作为默认的**注意力汇聚点** :cite:`Xiao.Tian.Chen.ea.2024`。一旦纯滑动窗口越过位置 0（$t \ge w$），把词元 0 从 softmax 分母中移除，就会迫使那 $30\text{--}60\%$ 的概率质量落到剩余的窗口词元上，扰乱残差流。

在缓存最前端固定保留 $s \in \{1, 4\}$ 个初始汇聚点词元，与最近 $w = 256$ 个词元并列（共缓存 $w + s$ 个词元），几乎把 GPT-2 的验证损失完全恢复到全上下文基线：

```{.python .input #kv-cache-a-window-needs-a-sink-2}
%%tab pytorch
j = torch.arange(x.shape[1], device=device)
allowed = d2l.causal_mask(x.shape[1], device=device)
w = 256  # The window: each query sees itself and the 255 tokens before it
window = allowed & (j[:, None] - j[None, :] < w)
with torch.inference_mode():
    for nsink in (0, 1, 4):
        mask = window | (allowed & (j[None, :] < nsink))
        loss = tail_loss(forward_blocks(
            gpt2, x, lambda q, k, v, i: F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask)), x)
        print(f'window {w} + {nsink} sink tokens: loss {loss:.2f}, '
              f'perplexity {loss.exp():.0f}')
print(f'full attention:            loss {full:.2f}, '
      f'perplexity {full.exp():.0f}')
```

```{.python .input #kv-cache-a-window-needs-a-sink-2}
%%tab jax
j = jnp.arange(x.shape[1])
allowed = d2l.causal_mask(x.shape[1])
w = 256  # The window: each query sees itself and the 255 tokens before it
window = allowed & (j[:, None] - j[None, :] < w)
for nsink in (0, 1, 4):
    mask = window | (allowed & (j[None, :] < nsink))
    loss = tail_loss(forward_blocks(
        gpt2, x, lambda q, k, v, i: jax.nn.dot_product_attention(
            *(u.swapaxes(1, 2) for u in (q, k, v)),
            mask=mask).swapaxes(1, 2)), x)
    print(f'window {w} + {nsink} sink tokens: loss {loss:.2f}, '
          f'perplexity {jnp.exp(loss):.0f}')
print(f'full attention:            loss {full:.2f}, '
      f'perplexity {jnp.exp(full):.0f}')
```

## 缓存缩减方法的比较

:沿 $M_{\textrm{KV}} = 2 b B L n H_{\textrm{kv}} d_h$ 三个因子的键--值缓存缩减机制汇总。
:label:`tab_kv-cache-reduction`

| 方法 | 缩减的因子 | 每条序列存储的数值数 | 需要训练吗？ |
|:--|:--|:--|:--|
| **共享键--值头（GQA、MQA）** :cite:`Shazeer.2019,Ainslie.Lee-Thorp.Jong.ea.2023` | 头数 $H_{\textrm{kv}} < H$ | $2 L n H_{\textrm{kv}} d_h$ | 是：从头训练或上训练（$\sim 5\text{--}10\%$） |
| **低秩潜变量（MLA）** :cite:`Liu.Feng.Xue.ea.2024` | 宽度 $2 H_{\textrm{kv}} d_h \to r$ | $\approx L n r$（另加一个小的旋转键） | MLA 需要训练；事后 SVD 基可做到约 $6\times$ |
| **带汇聚点的滑动窗口** :cite:`Xiao.Tian.Chen.ea.2024` | 长度 $n \to w + s$ | $2 L (w + s) H_{\textrm{kv}} d_h$ | 当 $s \ge 1$ 时对预训练模型零样本可用 |

## 小结

**键--值缓存**存储过去词元经 RoPE 之后的键和值，使每个解码步只投影单个新词元（`n = 1`），在产生相同 logits 的同时，把 $T$ 个生成词元上的投影工作量从 $O(T^2)$ 降为 $O(T)$ 次词元求值（注意力打分从 $O(T^3)$ 降为 $O(T^2)$）。在硬件屋顶线上（:numref:`fig_kv-cache-roofline`），推理服务分为受算力约束的 **prefill**（$n = T_p$ 个提示词元以高算术强度并行处理）与受内存带宽约束的 **decode**（每步 $n = 1$ 个词元、算术强度低）。**批式解码**把权重读取摊到 $B$ 条并发序列上（:eqref:`eq_kv-cache-batch-throughput`），使吞吐量随 $B$ 线性提升，直到键--值缓存流量占主导、吞吐量饱和于 $\mathcal{B}_{\textrm{HBM}} / M_{\textrm{KV}}(n, 1)$。为同时提高容量与大批吞吐量，现代架构沿三个正交轴压缩 $M_{\textrm{KV}} = 2 b L n H_{\textrm{kv}} d_h$（:eqref:`eq_kv-cache-bytes`）（:numref:`tab_kv-cache-reduction`）：头数（**GQA/MQA**）、通道宽度（**低秩 KV / MLA**）与序列长度（**带注意力汇聚点的滑动窗口**）。

## 练习

1. **70B 模型的缓存内存与批上限。** Llama 3.1 70B 有 $L = 80$ 层、隐藏大小 $d = 8192$、$H = 64$ 个查询头（$d_h = 128$）以及 $H_{\textrm{kv}} = 8$ 个键--值头，以 BF16 存储（$b = 2$ 字节）。
   1. 用 :eqref:`eq_kv-cache-bytes` 计算单条序列在完整上下文长度 $n = 131{,}072$（$128\textrm{K}$）下的键--值缓存大小 $M_{\textrm{KV}}(n, 1)$，并与标准 MHA（$H_{\textrm{kv}} = 64$）下的缓存开销作比较。
   2. 在一个 8 GPU 节点上，总 HBM 为 $8 \times 80 = 640\textrm{ GB}$（其中 $140\textrm{ GB}$ 存放 BF16 模型权重），在剩余的 $500\textrm{ GB}$ 内存下，GQA（$H_{\textrm{kv}} = 8$）与 MHA（$H_{\textrm{kv}} = 64$）分别最多能容纳多少条 $128\textrm{K}$ 词元序列（即最大批大小 $B$）？
   :exlabel:`ex_kv-cache-70b`

2. **批式解码吞吐量与键--值带宽顶线。** 在聚合 HBM 带宽 $\mathcal{B}_{\textrm{HBM}} = 24\textrm{ TB/s}$、$M_{\textrm{weights}} = 140\textrm{ GB}$ 的系统上，以上下文长度 $n = 32{,}768$ 服务 :exref:`ex_kv-cache-70b` 中的 70B 模型。
   1. 在批大小 $B \in \{1, 8, 32, 128, 512\}$ 下，分别对 GQA（$H_{\textrm{kv}} = 8$）与 MHA（$H_{\textrm{kv}} = 64$）求带宽上界 :eqref:`eq_kv-cache-batch-throughput` 的值。
   2. 各配置在批大小 $B_{1/2}$ 处达到其渐近顶线 $\lim_{B \to \infty} \textrm{Throughput}(B, n) = \mathcal{B}_{\textrm{HBM}} / M_{\textrm{KV}}(n, 1)$ 的一半，这个 $B_{1/2}$ 是多少？
   :exlabel:`ex_kv-cache-70b-batch`

3. **跨 $K$ 个补全的前缀共享。** 设一个批中 $K = 16$ 条序列共享一段 $n_{\textrm{shared}} = 4096$ 词元的公共系统提示，且每条已生成 $n_{\textrm{unique}} = 256$ 个各自独有的词元。当共享前缀的键--值缓存在每一步对所有 $K$ 条序列只存储并读取**一次**时，修改 :eqref:`eq_kv-cache-batch-throughput` 的分母，并计算 70B GQA 模型在 $K = 16$ 时由此产生的吞吐量加速。
   :exlabel:`ex_kv-cache-shared-reads`

4. **INT8 / FP8 键--值缓存量化。** 在 `forward_blocks` 中，用对称的逐词元 8 位整数量化存储 GPT-2 的缓存键和值：对每个词元向量 $\mathbf{u} \in \mathbb{R}^d$，计算缩放因子 $s = \max_j |u_j| / 127$，量化 $\tilde{\mathbf{u}} = s \cdot \textrm{round}(\mathbf{u} / s)$，并在注意力中使用 $\tilde{\mathbf{u}}$。在 `x` 上测量把键和值量化为 8 位（比我们的 FP32 缓存小 $4\times$、比 BF16 小 $2\times$）与量化为 4 位（`max / 7`，小 $8\times$ / $4\times$）时 `tail_loss` 的变化。
   :exlabel:`ex_kv-cache-quantization`

5. **注意力汇聚点与虚拟汇聚 logit（$\textrm{softmax}_1$）。** :citet:`Xiao.Tian.Chen.ea.2024` 与 gpt-oss（:numref:`tab_modern-recipe`）指出，一个头需要注意力汇聚点，是因为标准 softmax 迫使注意力权重之和为 $1$。
   1. 把 `forward_blocks` 中的 softmax 替换为 $\textrm{softmax}_1(\mathbf{s})_j = \frac{e^{s_j}}{e^{b} + \sum_{m} e^{s_m}}$（在分母中加入一个非词元的汇聚 logit $b = 5.0$，而不添加任何值向量）。
   2. 在 GPT-2 上以 $b = 5.0$ 评估纯滑动窗口（$w = 256$，保留 $s = 0$ 个汇聚点词元）。虚拟的分母 logit 消除了 $s = 0$ 时损失激增的多大部分？
   :exlabel:`ex_kv-cache-sink-logit`

6. **把低秩键--值重构吸收进 $\mathbf{W}_q$ 与 $\mathbf{W}_o$。** 设第 $\ell$ 层把每个词元 $j$ 压缩成单个潜向量 $\mathbf{c}_j \in \mathbb{R}^r$（$r \ll d_h H$），再由它重构头 $m$ 的键和值：$\mathbf{k}_{j,m} = \mathbf{c}_j \mathbf{B}_{k,m}$ 与 $\mathbf{v}_{j,m} = \mathbf{c}_j \mathbf{B}_{v,m}$（$\mathbf{B}_{k,m}, \mathbf{B}_{v,m} \in \mathbb{R}^{r \times d_h}$）。
   1. 证明 $\mathbf{q}_{t,m}\mathbf{k}_{j,m}^\top = (\mathbf{x}_t \mathbf{W}_{q,m} \mathbf{B}_{k,m}^\top)\mathbf{c}_j^\top$ 以及 $\bigl(\sum_j \alpha_{t,j}^{(m)} \mathbf{v}_{j,m}\bigr)\mathbf{W}_{o,m} = \bigl(\sum_j \alpha_{t,j}^{(m)} \mathbf{c}_j\bigr)(\mathbf{B}_{v,m}\mathbf{W}_{o,m})$。
   2. 解释为什么在解码时把 $\mathbf{B}_{k,m}^\top$ 吸收进 $\mathbf{W}_{q,m}$、把 $\mathbf{B}_{v,m}$ 吸收进 $\mathbf{W}_{o,m}$，可以避免在 HBM 中真正物化完整的键 $\mathbf{k}_{j,m}$ 或值 $\mathbf{v}_{j,m}$；并解释为什么 DeepSeek-V2/V3 对一个单独的窄解耦键 $\mathbf{k}_j^{\textrm{RoPE}}$ 施加 RoPE，而不是旋转 $\mathbf{c}_j \mathbf{B}_{k,m}$。
   :exlabel:`ex_kv-cache-absorbed`

7. **实现固定大小的流式环形缓冲缓存。** 编写 `init_cache` 与 `forward_cached` 的一个 `StreamingCache` 变体，每层只预分配 $s + w$ 个词元槽（在槽 $0 \dots s-1$ 保留最前面的 $s = 4$ 个汇聚点位置，并对 $t \ge s$ 以环形缓冲方式覆写槽 $s + ((t - s) \bmod w)$），并验证它以恒定的 $O(s + w)$ 缓存内存生成了 2,048 个词元。`gpt2` 只有 1,024 个可学习位置，因此要么使用带旋转位置的模型（`pos='rope'`，其位置索引可无限增长），要么像 :citet:`Xiao.Tian.Chen.ea.2024` 那样，给 `gpt2` 的每个词元赋予其缓存槽的位置。
   :exlabel:`ex_kv-cache-streaming`

[Discussions](https://d2l.discourse.group/t/36776)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §11.3]{.kicker}

键--值缓存、硬件屋顶线与缓存缩减<br>**键--值缓存 · prefill 与 decode · 算术强度 · 批式吞吐 · GQA 与上训练 · 低秩 MLA · 注意力汇聚点**
:::
:::

::: {.slide title="朴素生成做了 250× 的冗余工作"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **朴素 `GPT.generate`（$O(T^2)$ 工作量）：** 每生成一个词元都把完整前缀 $3{,}584, 3{,}585, \dots, 3{,}839$ 重新跑一遍（共 $950{,}144$ 次词元求值）。
- **为什么重复计算是冗余的：** 在因果掩码下，当词元 $t$ 到来时，位置 $s < t$ 处的 $(\mathbf{k}_s, \mathbf{v}_s)$ 永不改变。
- **带缓存的生成（$O(T)$ 工作量）：** 提示只处理一次，每个新词元也只处理一次（$3{,}840$ 次求值——**工作量减少 $250\times$**）。
:::

::: {.col .fig .big}
@fig:ch11-tf-kv-recompute-vs-cache
:::
:::
:::

::: {.slide title="因果性冻结了过去的键和值"}
[缓存原理]{.kicker}

::: {.cols .vc}
::: {.col}
- **每个块缓存什么：** 查询 $\mathbf{q}_s$（$s < t$）只在发出词元 $s+1$ 时使用，之后再不需要。只有经 RoPE 之后的键 $\mathbf{K}_{1:t}$ 和值 $\mathbf{V}_{1:t}$ 会被后续步骤读取。
- **阶段 1 —— Prefill（$n = T_p$ 个词元）：** 在一次并行前向传播中处理整个提示（`offset = 0`），填充缓存的槽 $0, \dots, T_p - 1$。
- **阶段 2 —— Decode（每步 $n = 1$ 个词元）：** 只把最新词元 $x_t$ 投影为 $(\mathbf{q}_t, \mathbf{k}_t, \mathbf{v}_t)$，写入槽 $t$，并让 $\mathbf{q}_t$ 对缓存的 $(\mathbf{K}_{0:t}, \mathbf{V}_{0:t})$ 做注意力。
:::

::: {.col .fig}
@fig:mdl-transformers-kv-cache
:::
:::
:::

::: {.slide title="预分配的静态缓冲区与位置偏移"}
[缓冲架构]{.kicker}

::: {.cols .vc}
::: {.col}
- **固定形状的缓冲区分配（`init_cache`）：** 生成开始前，为每个块预分配形状为 $(B, H_{\text{kv}}, T_{\max}, d_h)$ 的零值张量 `ks[i], vs[i]`。
- **位置偏移 `t` 与布尔掩码：** 在偏移 $t$ 处旋转查询/键，并掩掉未写入的槽 $> t$（`arange(T_max) <= pos[:, None]`），使张量形状保持静态，从而编译器对 decode 步只编译**一次**。
:::

::: {.col .fig .big}
@fig:ch11-tf-kv-static-ring-buffer
:::
:::
:::

::: {.slide title="带缓存的步：写一个槽，读整个前缀" only="pytorch"}
[实现]{.kicker}

在 `forward_cached` 内部，每个前置范数块只投影新词元 `X`，把 `k, v` 原地写入 `pos = t + arange(T)`，并对整个缓冲区做注意力：

```{.python #kv-cache-exercises-1}
H = model.token_emb(X)                                # New tokens at pos = t, t+1, ...
for i, blk in enumerate(model.blks):
    q, k, v = blk.attention.qkv(blk.norm1(H), t, tables)  # RoPE rotated at offset t
    ks[i][:, :, pos], vs[i][:, :, pos] = k, v             # In-place cache update
    q = q.unflatten(1, (attn.num_kv_heads, -1))           # Group query heads per KV head
    S = q @ ks[i][:, :, None].transpose(-1, -2) / math.sqrt(q.shape[-1])
    Y = d2l.masked_softmax(S, mask) @ vs[i][:, :, None]
    H = H + attn.W_o(Y.flatten(1, 2).transpose(1, 2).flatten(2))
    H = H + blk.ffn(blk.norm2(H))
```

::: {.d2l-note}
用 `torch._dynamo.mark_static_address(u)` 标记缓存张量，可以让带 `triton.cudagraphs=True` 的 `torch.compile` 以近乎为零的 Python 调度开销重放整个 decode 步。
:::
:::

::: {.slide title="带缓存的步：写一个槽，读整个前缀" only="jax"}
[实现]{.kicker}

在 `forward_cached` 内部，每个前置范数块只投影新词元 `X`，更新 `ks[i], vs[i]` 的切片 `(0, t, 0, 0)`，并对整个缓冲区做注意力：

```{.python #kv-cache-exercises-2}
H = model.token_emb(X)                                # New tokens at pos = t, t+1, ...
for i, blk in enumerate(model.blks):
    q, k, v = (u.swapaxes(1, 2) for u in blk.attention.qkv(blk.norm1(H), t, tables))
    ks[i] = jax.lax.dynamic_update_slice(ks[i], k, (0, t, 0, 0))
    vs[i] = jax.lax.dynamic_update_slice(vs[i], v, (0, t, 0, 0))
    Y = jax.nn.dot_product_attention(q, ks[i], vs[i], mask=mask)
    H = H + blk.attention.W_o(Y.reshape(B, T, -1))
    H = H + blk.ffn(blk.norm2(H))
```

::: {.d2l-note}
在 `jax.lax.fori_loop` 周围给 `@jax.jit` 传 `donate_argnames=('ks', 'vs')`，可以让 XLA 就地修改捐赠的键--值缓存缓冲区，而无需分配副本。
:::
:::

::: {.slide title="验证精确的 logit 等价性"}
[正确性验证]{.kicker}

键--值缓存**不是近似**：对 $16$ 个词元做 prefill、再逐词元步进 $32$ 个，所得 logits 与对全部 $48$ 个词元一次无缓存前向传播的结果**相同**（在舍入误差 $\sim 10^{-6}$ 之内），对旋转与可学习位置均成立：

@kv-cache-same-logits-measured-1
:::

::: {.slide title="实测加速：4,000 词元时快 20× 以上"}
[实际耗时基准]{.kicker}

::: {.cols .vc}
::: {.col}
- **朴素步耗时随上下文 $n$ 线性增长：** 在 124M 参数模型上重算整个前缀，在 $n = 4{,}032$ 处达到 $33\text{--}53\text{ ms/词元}$，使一次 256 词元的续写耗时超过 $8\text{ 秒}$。
- **带缓存步耗时保持平坦（$\sim 1\text{ ms/词元}$）：** 投影单个词元在整个 $4{,}096$ 词元范围内只需 $0.8\text{--}1.3\text{ ms}$。

@!kv-cache-same-logits-measured-3
:::

::: {.col .fig}
@!kv-cache-checking-the-cache-1
:::
:::
:::

::: {.slide title="键--值缓存的内存占用公式"}
[内存核算]{.kicker}

::: {.cols .vc}
::: {.col}
- 在 $L$ 个块、批大小 $B$、长度 $n$ 以及 $H_{\text{kv}}$ 个宽度为 $d_h$ 的头上，以每个元素 $b$ 字节同时存储 $\mathbf{K}$ 和 $\mathbf{V}$，所需：
  $$M_{\mathrm{KV}}(n, B) = 2 \, b \, B \, L \, n \, H_{\mathrm{kv}} \, d_h \;\;\text{字节}$$
- 在 GPT-2 Small 中（FP32，$72\text{ KiB/词元}$），$n = 4{,}096$ 在 $B = 1$ 时占用 $288\text{ MiB}$，在 $B = 16$ 时占用 **$4.5\text{ GiB}$**（是权重的 $10\times$）。

@kv-cache-the-memory-bill
:::

::: {.col .fig}
@fig:ch11-tf-kv-footprint-formula
:::
:::
:::

::: {.slide title="为什么单词元解码受内存带宽约束"}
[带宽下限]{.kicker}

::: {.cols .vc}
::: {.col}
- **计算 vs. 内存传输：** 在 GPT-2 Small（$B = 1$）上，$2N \approx 2.5 \times 10^8\text{ FLOPs}$ 在 $83\text{ TFLOP/s}$ 下只需 $0.003\text{ ms}$，然而以 $1\text{ TB/s}$ 的 HBM 流式读取 $498\text{ MB}$ 的 FP32 权重，却带来一道硬性的 **$0.50\text{ ms/词元}$** 传输下限。
- **实测延迟（$0.8\text{--}1.3\text{ ms/词元}$）：** 约为权重流式下限的 $1.6\text{--}2.6\times$（一旦计入长上下文的缓存字节，这个差距还会更小）。
:::

::: {.col .fig .big}
@fig:ch11-tf-kv-bandwidth-floor
:::
:::
:::

::: {.slide title="硬件屋顶线上的 prefill 与 decode"}
[屋顶线模型]{.kicker}

::: {.cols .vc}
::: {.col}
- **算术强度（$I = \text{FLOPs} / \text{Bytes}$）：** 峰值算力（$83\text{ TFLOP/s}$）与 HBM 带宽（$1\text{ TB/s}$）之比定义了硬件上的**脊点** $I^* \approx 82\text{ FLOPs/byte}$。
- **Decode（$n = 1, B = 1$）：** 执行 $2N$ 次 FLOPs 的同时读取 $4N + M_{\text{KV}}$ 字节（在上下文 $2{,}048$ 处 $I \approx 0.38\text{ FLOPs/byte}$）——比脊点低 $200\times$（**受带宽约束**）。
- **Prefill（$n = 2{,}048$ 并行）：** 每次权重读取复用于 $2{,}048$ 个词元（$I \approx 780\text{ FLOPs/byte}$）——远高于脊点（**受算力约束**）。
:::

::: {.col .fig}
@fig:mdl-transformers-roofline
:::
:::
:::

::: {.slide title="测量 prefill 与 decode 的吞吐量"}
[屋顶线验证]{.kicker}

::: {.cols .vc}
::: {.col}
- 以上下文 $2{,}048$ 处的一次 2,048 词元 prefill 与一个单词元 decode 步做基准测试，确认了两种服务模式之间 $100\times$ 的差距：
- **TTFT** 受算力约束的 prefill 支配，而 **ITL** 受内存带宽约束的 decode 支配。

@kv-cache-prefill-and-decode-1
:::

::: {.col .fig}
@fig:ch11-tf-kv-ttft-vs-itl
:::
:::
:::

::: {.slide title="批式解码与键--值带宽顶线"}
[分摊权重读取]{.kicker}

同时解码 $B$ 条序列时，每一步对全部 $B$ 个词元只读取一次模型权重 $M_{\text{weights}}$，但仍须读取 $B$ 个各不相同的键--值缓存（$B \cdot M_{\text{KV}}(n, 1)$ 字节）：

$$\mathrm{Throughput}(B, n) \le \frac{B \, \mathcal{B}_{\mathrm{HBM}}}{M_{\mathrm{weights}} + B \, M_{\mathrm{KV}}(n, 1)} \;\xrightarrow{\;B \to \infty\;}\; \frac{\mathcal{B}_{\mathrm{HBM}}}{M_{\mathrm{KV}}(n, 1)}$$

- **小批区（$B \, M_{\text{KV}} \ll M_{\text{weights}}$）：** 权重读取主导 HBM 流量，因此总吞吐量随 $B$ 近线性扩展（"免费批处理"）。
- **半饱和批大小（$B_{1/2} = M_{\text{weights}} / M_{\text{KV}}(n, 1)$）：** 键--值缓存字节总量等于模型权重字节的那个批大小（$n = 128$ 时 $B_{1/2} \approx 53$，而 $n = 1{,}024$ 时 $B_{1/2} \approx 6.6$）。
:::

::: {.slide title="实测解码吞吐量与批大小"}
[分摊权重读取]{.kicker}

@!kv-cache-batched-decoding
:::

::: {.slide title="缩减键--值缓存的三个正交轴"}
[缓存压缩概览]{.kicker}

::: {.cols .vc}
::: {.col}
- 由于 VRAM 容量与大批吞吐量顶线 $\mathcal{B}_{\text{HBM}} / M_{\text{KV}}(n, 1)$ 都随 $M_{\text{KV}}(n, 1) = 2 b L n H_{\text{kv}} d_h$ 成反比，现代大语言模型压缩全部三个因子：
  1. **头数（$H_{\text{kv}}$）：** GQA 与 MQA（$4\text{--}8\times$）。
  2. **特征宽度（$2 H_{\text{kv}} d_h$）：** 低秩 SVD / MLA（$6\text{--}16\times$）。
  3. **序列长度（$n$）：** 滑动窗口 $w$ 加 $s$ 个汇聚点。
:::

::: {.col .fig .big}
@fig:ch11-tf-kv-three-axes
:::
:::
:::

::: {.slide title="轴 1：分组查询（GQA）与多查询注意力"}
[共享键–值头]{.kicker}

::: {.cols .vc}
::: {.col}
- **多头注意力（MHA，$H_{\text{kv}} = H$）：** 每个查询头都有自己私有的键和值头。
- **多查询注意力（MQA，$H_{\text{kv}} = 1$，Shazeer 2019）：** 全部 $H$ 个查询头共享一个键和值头，缓存缩小 $H\times$。
- **分组查询注意力（GQA，$1 < H_{\text{kv}} < H$，Ainslie et al. 2023）：** 把 $H$ 个查询头划分为 $H_{\text{kv}}$ 个大小为 $G = H / H_{\text{kv}}$ 的组，缓存缩小 $G\times$ 同时保持与 MHA 相当的质量（Llama 3 与 Qwen3 中使用）。
:::

::: {.col .fig}
@fig:mdl-transformers-gqa
:::
:::
:::

::: {.slide title="通过 GQA 上训练转换 MHA 检查点"}
[检查点上训练]{.kicker}

能否把一个已经训练好的多头检查点（$H_{\text{kv}} = H$）转换为 GQA 模型（$H_{\text{kv}} = H/G$），而不从头重新训练？

$$\mathbf{W}_k^{(\mathcal{G})} = \frac{1}{G}\sum_{h \in \mathcal{G}} \mathbf{W}_k^{(h)}, \qquad \mathbf{W}_v^{(\mathcal{G})} = \frac{1}{G}\sum_{h \in \mathcal{G}} \mathbf{W}_v^{(h)}$$

@!kv-cache-cache-against-quality

- **从头训练：** GQA（$H_{\text{kv}} = 2$，缓存小 $4\times$）在 **$1.34\text{ nats/byte}$** 处与 MHA（$H_{\text{kv}} = 8$）持平。
- **均值池化 + $5\text{--}10\%$ 上训练：** 零样本转换从约 $2.8\text{ nats}$ 起步，但仅 $100$ 步（$10\%$）上训练即可恢复到 **$1.47\text{--}1.48\text{ nats}$**——远优于只保留第一个头（`first`）或从头训练 50 步（$2.7\text{ nats}$）。
:::

::: {.slide title="轴 2：低秩 KV 子空间与潜注意力（MLA）"}
[低秩 KV 压缩]{.kicker}

::: {.cols .vc}
::: {.col}
- **事后 SVD 投影（$6\times$）：** 把 GPT-2 的 $1{,}536$ 维 $[\mathbf{k}_t; \mathbf{v}_t]$ 投影到其前 $r = 256$ 个奇异向量，困惑度得以保持（$37$ 对 $36$）。
- **多头潜注意力（MLA，DeepSeek-V2/V3）：** 缓存一个共享的潜向量 $\mathbf{c}_t \in \mathbb{R}^{r}$（$r = 512$），并在解码时把上投影吸收进 $\mathbf{W}_q$ 与 $\mathbf{W}_o$。

@!kv-cache-low-rank-keys-and-values
:::

::: {.col .fig}
@fig:ch11-tf-kv-mla-absorption
:::
:::
:::

::: {.slide title="轴 3：缺少注意力汇聚点的滑动窗口会失败"}
[注意力汇聚点现象]{.kicker}

::: {.cols .vc}
::: {.col}
- 在预训练好的 GPT-2 上，纯滑动窗口（$w = 256, s = 0$）使尾部困惑度从 **$36$ 跳到约 $3{,}840$**。
- **为什么？** 因为 softmax 权重之和必须为 $1$，空闲的头会把 $30\%\text{--}57\%$ 的权重放在**词元 0** 上。一旦 $t \ge w$ 淘汰词元 0，就会扰乱残差流。

@!kv-cache-a-window-needs-a-sink-1
:::

::: {.col .fig}
@fig:ch11-tf-kv-sink-window
:::
:::
:::

::: {.slide title="用汇聚点词元恢复滑动窗口的困惑度"}
[StreamingLLM 与汇聚点]{.kicker}

在 $w = 256$ 个滚动窗口槽（与 $w + s$ 个缓存词元总计）旁，把 $s \in \{1, 4\}$ 个初始**注意力汇聚点**词元永久保留在缓存槽 $0 \dots s-1$（Xiao et al. 2024），即可零样本治愈崩溃：

@!kv-cache-a-window-needs-a-sink-2

::: {.d2l-note}
只保留一个汇聚点词元（$s = 1$）即可把困惑度从约 $3{,}840$ 拉回 $47$（$s = 4$ 达到 $43$，而完整 $1{,}024$ 词元注意力为 $36$）。现代架构（如 `gpt-oss`）更进一步，为每个注意力头在 softmax 分母中加入一个可学习的虚拟汇聚点偏置。
:::
:::

::: {.slide title="概念检查：屋顶线与键--值缓存尺寸"}
[检验你的理解]{.kicker}

逐一推演这三个服务计算：

1. **70B GQA 缓存占用：** Llama 3.1 70B 有 $L = 80$ 层、$H = 64$ 个查询头、$H_{\text{kv}} = 8$ 个宽度为 $d_h = 128$ 的 KV 头，以及 BF16 权重（$140\text{ GB}$）与缓存（$b = 2\text{ B}$）。它的键--值缓存每词元用多少 KB？在什么上下文长度 $n$ 处单条序列的缓存等于 $140\text{ GB}$ 的权重（GQA 对比 MHA）？
2. **半饱和批大小：** 对于 FP32 的 GPT-2 Small（$M_{\text{weights}} \approx 498\text{ MB}$，$72\text{ KiB/词元}$），在上下文 $n = 4{,}096$ 处键--值缓存流量等于权重流量的批大小 $B_{1/2}$ 是多少？在 $1\text{ TB/s}$ 下的渐近解码吞吐量顶线是多少？
3. **窗口 + 汇聚点内存：** 在 GPT-2 Small（FP32）上生成 $100{,}000$ 个词元时，一个窗口 $w = 256$ 且带 $s = 4$ 个汇聚点的流式缓存使用多少内存？
:::

::: {.slide title="概念检查：屋顶线与键--值缓存尺寸（答案）"}
[检验你的理解]{.kicker}

::: {.d2l-note}
**答案：**

1. GQA 下为 **$2 \times 2 \times 80 \times 8 \times 128 = 327{,}680\text{ B} = 320\text{ KiB/词元}$**（比 MHA 的 $2.5\text{ MiB/词元}$ 小 $8\times$）。GQA 下单条序列在 **$n \approx 427\text{K}$ 词元**处等于 $140\text{ GB}$ 的权重，而 MHA 下仅 **$53\text{K}$ 词元**。
2. 在 $n = 4{,}096$ 处，一份缓存为 $302\text{ MB}$，故 **$B_{1/2} = 498 / 302 \approx 1.6$ 条序列**，且任何批大小下吞吐量都不可能超过 $10^{12} / (3.02 \times 10^8) \approx \mathbf{3{,}310\text{ 词元/秒}}$。
3. **恒定 $(256 + 4) \times 72\text{ KiB} = 18.3\text{ MiB}$**，与序列长度无关（而无窗口的 $100\text{K}$ 缓存为 $6.9\text{ GiB}$）。
:::
:::

::: {.slide title="小结：服务模式与键--值缓存压缩"}
[核心要点]{.kicker}

| 概念 / 方法 | 数学关系 / 规则 | 系统与架构要点 |
| :--- | :--- | :--- |
| **带缓存的解码** | 缓存经 RoPE 之后的 $(\mathbf{K}_{1:t}, \mathbf{V}_{1:t})$，以 $n = 1$ 步进 | 在 logits 相同的前提下，把 $T$ 词元生成的权重 FLOPs 从 $O(T^2)$ 降到 $O(T)$ |
| **键--值缓存占用** | $M_{\text{KV}}(n, B) = 2 b B L n H_{\text{kv}} d_h$ | 随批 $B$ 与上下文 $n$ 线性增长（GPT-2 在 $n = 4096$ 处为 $288\text{ MiB}$） |
| **Prefill 与 decode** | $I_{\text{prefill}} \approx \frac{2Bn}{b_w} \gg I^*$；$I_{\text{decode}} \le \frac{2}{b_w} \ll I^*$ | Prefill **受算力约束**（$>10^5\text{ 词元/秒}$）；decode **受带宽约束**（$\sim 10^3\text{ 词元/秒}$） |
| **批式解码** | $\text{Throughput}(B,n) \le \frac{B \mathcal{B}_{\text{HBM}}}{M_{\text{weights}} + B M_{\text{KV}}(n,1)}$ | $B \ll B_{1/2}$ 时线性加速；饱和于 $\mathcal{B}_{\text{HBM}} / M_{\text{KV}}(n,1)$ |
| **GQA / MQA** | 1 个 KV 头被 $G = H / H_{\text{kv}}$ 个查询头共享 | 缓存缩小 $G\times$；MHA 检查点可经均值池化 + $5\text{--}10\%$ 上训练转换 |
| **低秩 / MLA 与汇聚点** | 秩为 $r$ 的潜向量 $\mathbf{c}_t \in \mathbb{R}^r$；窗口 $w + s$ 个汇聚点 | 宽度压缩 $6\text{--}16\times$；$s \ge 1$ 个汇聚点词元可防止滑动窗口 softmax 崩溃 |
:::
