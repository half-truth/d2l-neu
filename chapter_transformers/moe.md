# 专家混合（MoE）
:label:`sec_moe`

在稠密 Transformer（:numref:`sec_scaling-laws`）中，每个词元都用到每一个参数：把模型容量 $N \approx 12 L d^2$ 翻倍，训练成本（每个词元 $6 N$ FLOPs）就翻倍，推理计算量（每个词元 $2 N$ FLOPs）也翻倍。我们能否扩大模型存储的参数容量 $N_{\textrm{total}}$，而不增加每个词元实际执行的活跃参数 $N_{\textrm{active}}$？

回顾 :numref:`sec_transformer-block`：前馈网络占稠密块参数的三分之二（$12 d^2$ 中的 $8 d^2$），且**逐位置**地独立作用于每个词元向量 $\mathbf{x} \in \mathbb{R}^d$。**稀疏专家混合（Sparse Mixture-of-Experts，MoE）** 层 :cite:`Jacobs.Jordan.Nowlan.ea.1991,Shazeer.Mirhoseini.Maziarz.ea.2017,Lepikhin.Lee.Xu.ea.2021,fedus2022switch` 正是利用这种独立性（:numref:`fig_moe-layer`）：它用一组 $E$ 个并行 FFN **专家** $\{\textrm{FFN}_1, \dots, \textrm{FFN}_E\}$ 取代块中单个 FFN，并用一个轻量的线性**路由器** $\mathbf{W}_r \in \mathbb{R}^{d \times E}$，把每个词元 $\mathbf{x}$ 只分派给它得分最高的前 $k$ 个专家（$1 \le k \ll E$）。

```{.python .input #moe-mixture-of-experts}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #moe-mixture-of-experts}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 条件计算：存储参数与活跃参数
:label:`subsec_moe-conditional`

在一个 $L$ 层的 MoE Transformer 中，设每个块有注意力参数 $P_{\textrm{attn}}$、$E$ 个经路由的 SwiGLU 专家（中间宽度为 $w$，每个专家 $P_{\textrm{exp}} = 3 d w$ 个参数），以及 $E_{\textrm{shared}}$ 个始终激活的共享专家 :cite:`Dai.Deng.Zhao.ea.2024`。全部 $E + E_{\textrm{shared}}$ 个专家都必须存储在内存中（$N_{\textrm{total}}$），但每个词元只执行 $k + E_{\textrm{shared}}$ 个专家（$N_{\textrm{active}}$）：

```{.python .input #moe-conditional-computation}
%%tab pytorch, jax
def moe_accounting(name, d, width, num_experts, num_active, num_layers,
                   shared=0, unit=1e9):
    """Expert parameters stored, and expert and router parameters active
    per token, in a stack of SwiGLU expert layers."""
    per_expert = 3 * d * width          # SwiGLU: three d x width matrices
    store = num_layers * (num_experts + shared) * per_expert
    active = num_layers * ((num_active + shared) * per_expert
                           + d * num_experts)      # + the router
    tag = 'B' if unit == 1e9 else 'M'
    print(f'{name:>12}: {store/unit:5.3g}{tag} in experts, '
          f'{active/unit:5.3g}{tag} active per token, '
          f'ratio {store/active:4.1f}x')
    return store, active

moe_accounting('ours', 128, 341, 8, 1, 2, unit=1e6)
moe_accounting('DeepSeek-V3', 7168, 2048, 256, 8, 58, shared=1)
store, active = moe_accounting('Mixtral 8x7B', 4096, 14336, 8, 2, 32)
attn = 32 * (2 * 4096 * 4096 + 2 * 4096 * 1024)  # GQA: 32 Q, 8 KV heads
emb = 2 * 32000 * 4096                           # embedding + output head
print(f'{"":>12}  with attention and embeddings: '
      f'{(store + attn + emb)/1e9:.1f}B stored, '
      f'{(active + attn + emb)/1e9:.1f}B active')
```

值得注意的是，$N_{\textrm{total}}$ 与 $N_{\textrm{active}}$ 支配着不同的系统资源：

- **每词元 FLOPs（训练与预填充）** 随 **$N_{\textrm{active}}$** 缩放（$C_{\textrm{train}} \approx 6 N_{\textrm{active}} D$）。
- **显存容量** 随 **$N_{\textrm{total}}$** 缩放，因为全部 $E$ 个专家都必须驻留在设备内存中。
- **批量解码带宽：** 在批大小 $B = 1$ 时，一个词元只从 HBM 流式读取 $k$ 个专家（$N_{\textrm{active}}$ 个权重字节）。然而在一个含 $B$ 个词元的批上，不同词元会激活不同的专家：一旦 $B \gg E / k$，几乎全部 $E$ 个专家都会被批中至少一个词元触及，因此每个解码步都要从 HBM 流式读取接近 **$N_{\textrm{total}}$** 个权重字节，而只执行 $2 B N_{\textrm{active}}$ FLOPs。

## 专家混合层

### 前 $k$ 路由

对每个词元 $\mathbf{x} \in \mathbb{R}^d$，路由器计算概率 $\mathbf{p}(\mathbf{x}) = \textrm{softmax}(\mathbf{x}\mathbf{W}_r) \in \Delta^{E-1}$，选出得分最高的 $k$ 个专家构成的集合 $T(\mathbf{x}) \subset \{1, \dots, E\}$，保留它们的原始概率作为权重，$g_e(\mathbf{x}) = p_e(\mathbf{x})$（若在 $T(\mathbf{x})$ 上重新归一化，top-1 路由器将得不到梯度；见练习 :exref:`ex_moe-router-gradient`），再形成加权和：

$$
\textrm{MoE}(\mathbf{x}) \;=\; \sum_{e \in T(\mathbf{x})} g_e(\mathbf{x}) \, \textrm{FFN}_e(\mathbf{x}).
$$
:eqlabel:`eq_moe-layer`

![一个含八个专家的专家混合层，每个词元激活其中两个。路由器为每个专家打分。概率最高的两个专家运行，其输出按各自概率加权后相加。其余六个专家虽然被存储，但对这个词元不做任何工作。](../img/mdl-transformers-moe.svg)
:label:`fig_moe-layer`

### 把词元分派到固定容量的专家缓冲区

在编译式或分布式训练中，对含 $n$ 个词元的批，每个专家 $e \in \{1, \dots, E\}$ 都预分配一个容量为 $S = \lceil \gamma \cdot n k / E \rceil$ 个槽位的固定缓冲区，其中 $n k / E$ 是每个专家的完全均衡负载，$\gamma \ge 1$ 是**容量因子**（$\gamma = E$ 时 $S = n k$，从而禁用丢弃）。若有超过 $S$ 个词元--专家分配指向专家 $e$，超出的分配就会被**丢弃**（在 :eqref:`eq_moe-layer` 中贡献零，因此这些词元经由所在块的残差跳连直接通过）。:numref:`fig_mdl-transformers-moe-capacity` 追踪了六个词元经过这一分派过程的情形。

![在容量因子 $\gamma = 1.25$（即每个专家 $S = 4$ 个槽位）下，把六个词元分派到四个专家，每个词元取前 2 个。分配按词元顺序在各专家的队列中排队。指向专家 1 的第 5、第 6 个分配超出了它的 $S$ 个槽位而被丢弃，因此词元 5 和词元 6 只得到它们的第二个专家。若一个词元的所有分配都被丢弃，它就只保留残差。](../img/mdl-transformers-moe-capacity.svg)
:label:`fig_mdl-transformers-moe-capacity`

`MoELayer` 实现了路由器、向 $S$ 槽位缓冲区分派以及丢弃规则：

```{.python .input #moe-a-mixture-of-experts-layer-1}
%%tab pytorch
class MoELayer(nn.Module):
    """Token-choice top-k mixture of SwiGLU d2l.FeedForward experts, each
    with a buffer of S = capacity_factor * n k / E slots for n tokens."""
    def __init__(self, num_hiddens, num_experts, num_active,
                 capacity_factor=1.25):
        super().__init__()
        self.num_experts, self.num_active = num_experts, num_active
        self.capacity_factor = capacity_factor
        self.router = nn.Linear(num_hiddens, num_experts, bias=False)
        self.experts = nn.ModuleList([d2l.FeedForward(num_hiddens)
                                      for _ in range(num_experts)])
        # Added to the probabilities for the selection only; zero until a
        # balancing method moves it
        self.register_buffer('expert_bias', torch.zeros(num_experts))
        # Assignments per expert, dropped or not, and the dropped ones,
        # counted by record() until reset_stats()
        self.register_buffer('load', torch.zeros(num_experts))
        self.register_buffer('dropped', torch.zeros(()))

    def forward(self, X):
        x = X.reshape(-1, X.shape[-1])                 # (n, d): the tokens
        (n, d), E, k = x.shape, self.num_experts, self.num_active
        S = math.ceil(self.capacity_factor * n * k / E)  # slots per expert
        P = F.softmax(self.router(x), -1)              # (n, E)
        idx = (P + self.expert_bias).topk(k).indices   # (n, k)
        e = idx.flatten()                              # expert of each pair
        onehot = F.one_hot(e, E)                       # (n k, E)
        rank = (onehot.cumsum(0) * onehot).sum(1) - 1  # place in its queue
        slot = torch.where(rank < S, e * S + rank, E * S)  # E S: dropped
        buf = x.new_zeros(E * S + 1, d)                # + an overflow row
        buf[slot] = x.repeat_interleave(k, 0)
        Y = self.run_experts(buf[:-1].reshape(E, S, d)).reshape(E * S, d)
        Y = torch.cat([Y, Y.new_zeros(1, d)])[slot]    # dropped: zeros
        weights = P.gather(-1, idx)                    # (n, k): the p_i
        out = (weights[..., None] * Y.reshape(n, k, d)).sum(1)
        self.record(onehot.sum(0), (rank >= S).sum(), P)
        return out.reshape(X.shape)

    def run_experts(self, H):
        """Each expert's SwiGLU on its own buffer: (E, S, d) -> (E, S, d)."""
        W = lambda name: torch.stack(  # (E, d_in, d_out): one per expert
            [getattr(e, name).weight for e in self.experts]).mT
        return (F.silu(H @ W('W_g')) * (H @ W('W_1'))) @ W('W_2')

    def record(self, counts, num_dropped, P):
        """Add a batch's assignments per expert and drops to the totals,
        and keep its balancing loss, a measure of imbalance."""
        self.load += counts
        self.dropped += num_dropped
        f = counts / counts.sum()                      # this batch's shares
        self.aux_loss = self.num_experts * (f * P.mean(0)).sum()

    def reset_stats(self):
        self.load.zero_()
        self.dropped.zero_()
```

```{.python .input #moe-a-mixture-of-experts-layer-1}
%%tab jax
class MoELayer(nnx.Module):
    """Token-choice top-k mixture of SwiGLU d2l.FeedForward experts, each
    with a buffer of S = capacity_factor * n k / E slots for n tokens."""
    def __init__(self, num_hiddens, num_experts, num_active,
                 capacity_factor=1.25, *, rngs):
        self.num_experts, self.num_active = num_experts, num_active
        self.capacity_factor = capacity_factor
        self.router = d2l.Linear(num_hiddens, num_experts, use_bias=False,
                                 rngs=rngs)
        self.experts = nnx.List([d2l.FeedForward(num_hiddens, rngs=rngs)
                                 for _ in range(num_experts)])
        # Added to the probabilities for the selection only; zero until a
        # balancing method moves it
        self.expert_bias = nnx.Variable(jnp.zeros(num_experts))
        # Assignments per expert, dropped or not, and the dropped ones,
        # counted by record() until reset_stats(); the last batch's
        # balancing loss
        self.load = nnx.Variable(jnp.zeros(num_experts))
        self.dropped = nnx.Variable(jnp.zeros(()))
        self.aux_loss = nnx.Variable(jnp.zeros(()))

    def __call__(self, X):
        x = X.reshape(-1, X.shape[-1])                 # (n, d): the tokens
        (n, d), E, k = x.shape, self.num_experts, self.num_active
        S = math.ceil(self.capacity_factor * n * k / E)  # slots per expert
        P = jax.nn.softmax(self.router(x), -1)         # (n, E)
        _, idx = jax.lax.top_k(P + self.expert_bias[...], k)  # (n, k)
        e = idx.ravel()                                # expert of each pair
        onehot = jax.nn.one_hot(e, E, dtype=jnp.int32)  # (n k, E)
        rank = (onehot.cumsum(0) * onehot).sum(1) - 1  # place in its queue
        slot = jnp.where(rank < S, e * S + rank, E * S)  # E S: dropped
        buf = jnp.zeros((E * S, d), x.dtype).at[slot].set(
            jnp.repeat(x, k, 0), mode='drop')
        Y = self.run_experts(buf.reshape(E, S, d)).reshape(E * S, d)
        Y = Y.at[slot].get(mode='fill', fill_value=0)  # dropped: zeros
        weights = jnp.take_along_axis(P, idx, -1)      # (n, k): the p_i
        out = (weights[..., None] * Y.reshape(n, k, d)).sum(1)
        self.record(onehot.sum(0), (rank >= S).sum(), P)
        return out.reshape(X.shape)

    def run_experts(self, H):
        """Each expert's SwiGLU on its own buffer: (E, S, d) -> (E, S, d)."""
        W = lambda name: jnp.stack(  # (E, d_in, d_out): one per expert
            [getattr(e, name).kernel[...] for e in self.experts])
        return (jax.nn.silu(H @ W('W_g')) * (H @ W('W_1'))) @ W('W_2')

    def record(self, counts, num_dropped, P):
        """Add a batch's assignments per expert and drops to the totals,
        and keep its balancing loss, a measure of imbalance."""
        self.load[...] += counts
        self.dropped[...] += num_dropped
        f = counts / counts.sum()                      # this batch's shares
        self.aux_loss[...] = self.num_experts * (f * P.mean(0)).sum()

    def reset_stats(self):
        self.load[...] = jnp.zeros_like(self.load[...])
        self.dropped[...] = jnp.zeros(())
```

两个小工具 `moe_layers(model)` 与 `active_params(model)`，分别收集网络中的全部 `MoELayer` 子模块，以及统计有多少参数参与单个词元的前向传播（专家组的 $k / E$ 加上全部共享参数）：

```{.python .input #moe-dispatching-tokens-to-experts-1}
%%tab pytorch
def moe_layers(model):
    """The MoELayer modules of a model."""
    return [m for m in model.modules() if isinstance(m, MoELayer)]

def active_params(model):
    """Parameters used per token: all but the unselected experts."""
    return d2l.num_params(model) - sum(
        d2l.num_params(l.experts) * (l.num_experts - l.num_active)
        // l.num_experts for l in moe_layers(model))
```

```{.python .input #moe-dispatching-tokens-to-experts-1}
%%tab jax
def moe_layers(model):
    """The MoELayer modules of a model."""
    return [m for _, m in nnx.iter_graph(model) if isinstance(m, MoELayer)]

def active_params(model):
    """Parameters used per token: all but the unselected experts."""
    return d2l.num_params(model) - sum(
        d2l.num_params(l.experts) * (l.num_experts - l.num_active)
        // l.num_experts for l in moe_layers(model))
```

由于 `d2l.TransformerBlock`（:numref:`sec_transformer-block`）接受一个 `ffn_factory` 挂钩，要把稠密 FFN 换成 8 专家 Top-2 的 `MoELayer`，只需传入一个 lambda：

```{.python .input #moe-a-mixture-of-experts-layer-2}
%%tab pytorch
blk = d2l.TransformerBlock(256, num_heads=8,
                           ffn_factory=lambda: MoELayer(256, 8, 2))
X = torch.randn(4, 100, 256)
d2l.check_shape(blk(X), X.shape)  # The expert layer fits into the block
moe = MoELayer(256, num_experts=8, num_active=2)
print(f'{d2l.num_params(moe)} parameters stored, '
      f'{active_params(moe)} active per token')
```

```{.python .input #moe-a-mixture-of-experts-layer-2}
%%tab jax
blk = d2l.TransformerBlock(
    256, num_heads=8, rngs=nnx.Rngs(d2l.get_key()),
    ffn_factory=lambda rngs: MoELayer(256, 8, 2, rngs=rngs))
X = jax.random.normal(d2l.get_key(), (4, 100, 256))
d2l.check_shape(blk(X), X.shape)  # The expert layer fits into the block
moe = MoELayer(256, num_experts=8, num_active=2,
               rngs=nnx.Rngs(d2l.get_key()))
print(f'{d2l.num_params(moe)} parameters stored, '
      f'{active_params(moe)} active per token')
```

## 路由塌缩与负载均衡

### 不均衡负载与正反馈
:label:`subsec_moe-init-load`

即便在初始化时，随机的路由器权重也会把更多词元送往某些专家。在没有任何负载均衡机制的训练过程中，一个**正反馈循环**会把这种不对称放大为**路由塌缩** :cite:`Shazeer.Mirhoseini.Maziarz.ea.2017`：在第 1 步收到更多词元的专家获得更大的梯度更新，在第 2 步更快地降低语言建模损失，又在第 3 步被 $\nabla_{\mathbf{W}_r}\mathcal{L}$ 以更高的路由器 logit 加以奖励。若不加干预，循环最终可能只剩少数几个专家占据大部分前 $k$ 槽位，而其余专家分到的词元太少，学不到任何东西。

### 两种解法：辅助均衡损失与无损失偏置控制

1. **Switch 辅助负载均衡损失** :cite:`fedus2022switch`：令 $f_e = \frac{1}{n k} \sum_{t=1}^n \mathbb{I}[e \in T(\mathbf{x}_t)]$ 为含 $n$ 个词元的批中分派到专家 $e$ 的被路由槽位的经验比例，令 $\bar{p}_e = \frac{1}{n}\sum_{t=1}^n p_e(\mathbf{x}_t)$ 为分配给专家 $e$ 的平均路由器概率。把 $\alpha \mathcal{L}_{\textrm{aux}}$ 加入训练损失，其中

   $$
   \mathcal{L}_{\textrm{aux}} \;=\; E \sum_{e=1}^{E} f_e \, \bar{p}_e,
   $$
   :eqlabel:`eq_moe-aux`

   这一项惩罚负载很重（$f_e$ 很大）的专家上的高概率 $\bar{p}_e$，并在所有 $e$ 都满足 $f_e = 1/E$ 时达到最小值 $\mathcal{L}_{\textrm{aux}} = 1$。

2. **无损失动态路由器偏置控制**（:citet:`Wang.Gao.Zeng.ea.2024`，用于 DeepSeek-V3 :cite:`Liu.Feng.Xue.ea.2024`）：由于即便特化能降低语言建模损失，$\nabla \mathcal{L}_{\textrm{aux}}$ 也会把词元表示推向均匀路由，该方法不借助辅助梯度来均衡负载（DeepSeek-V3 只在其旁边保留一个非常小的序列级均衡损失）。取而代之，每个专家维护一个不可微的选择偏置 $b_e$，*只*在前 $k$ 选择中加上（$T(\mathbf{x}) = \textrm{argtop}_k(\mathbf{p}(\mathbf{x}) + \mathbf{b})$，门控权重 $g_e(\mathbf{x})$ 保持无偏），并在每步之后由速率为 $\eta_b$ 的符号控制器更新：

   $$
   b_e \;\leftarrow\; b_e \;+\; \eta_b \, \textrm{sign}\!\left(\frac{1}{E} - f_e\right).
   $$
   :eqlabel:`eq_moe-bias`

### 负载均衡方法对比
:label:`subsec_moe-balance-comparison`

我们为 `MoELayer` 添加 `balance(rate)`，并在一个 2 块字节级 `GPT`（$E = 8, k = 1$，每个专家都是全宽 FFN，因此 1 个活跃专家等价于 1 个稠密 FFN）上，于 WikiText-103 训练 800 步，比较五种配置：(1) 初始化，(2) 不做均衡，(3) **冻结路由器**对照（检验塌缩是否依赖路由器--专家之间的反馈），(4) Switch 辅助损失（$\alpha = 0.01$），以及 (5) 无损失偏置控制（$\eta_b = 10^{-2}$）：

```{.python .input #moe-three-runs-one-budget-1}
%%tab pytorch
@d2l.add_to_class(MoELayer)
@torch.no_grad()  # Not a gradient step
def balance(self, rate):
    """The controller: move each bias one step toward the even load, then
    count the next batch's assignments afresh."""
    self.expert_bias += rate * torch.sign(self.load.mean() - self.load)
    self.load.zero_()

def train_moe_lm(model, data, optimizer, num_steps, aux_weight=0.0,
                 bias_rate=0.0):
    """d2l.train_steps with a balancing loss and the bias controller."""
    device = d2l.try_gpu()
    model.to(device)
    layers, losses = moe_layers(model), []
    for l in layers:
        l.reset_stats()
    while len(losses) < num_steps:
        for X, Y in data.train_dataloader():
            ce = F.cross_entropy(model(X.to(device)).flatten(0, 1),
                                 Y.to(device).flatten())
            optimizer.zero_grad()
            (ce + aux_weight * sum(l.aux_loss for l in layers)).backward()
            optimizer.step()
            for l in layers:
                l.balance(bias_rate)
            losses.append(ce.detach())
            if len(losses) == num_steps:
                return torch.stack(losses).tolist()
```

```{.python .input #moe-three-runs-one-budget-1}
%%tab jax
@d2l.add_to_class(MoELayer)
def balance(self, rate):
    """The controller: move each bias one step toward the even load, then
    count the next batch's assignments afresh."""
    load = self.load[...]
    self.expert_bias[...] += rate * jnp.sign(load.mean() - load)
    self.load[...] = jnp.zeros_like(load)

@nnx.jit  # aux_weight and bias_rate are traced: one compilation for all
def moe_train_step(model, optimizer, X, Y, aux_weight, bias_rate):
    def loss_fn(model):
        ce = optax.softmax_cross_entropy_with_integer_labels(
            model(X), Y).mean()
        aux = sum(l.aux_loss[...] for l in moe_layers(model))
        return ce + aux_weight * aux, ce
    (_, ce), grads = nnx.value_and_grad(loss_fn, has_aux=True)(model)
    optimizer.update(model, grads)
    for l in moe_layers(model):  # The controller: not a gradient step
        l.balance(bias_rate)
    return ce

def train_moe_lm(model, data, optimizer, num_steps, aux_weight=0.0,
                 bias_rate=0.0):
    """d2l.train_steps with a balancing loss and the bias controller."""
    for l in moe_layers(model):
        l.reset_stats()
    losses = []
    while len(losses) < num_steps:
        for X, Y in data.train_dataloader():
            losses.append(moe_train_step(model, optimizer, jnp.asarray(X),
                                         jnp.asarray(Y), aux_weight,
                                         bias_rate))
            if len(losses) == num_steps:
                return [float(l) for l in jax.device_get(losses)]
```

为了在验证集上检查路由均衡情况，`evaluate_moe` 记录验证交叉熵、按序排列的每个专家所占词元份额，以及被丢弃分配的比例；而 `measure` 则把配置容量因子下的验证损失与无裁剪缓冲区（$S = n k$，零丢弃）下的验证损失作对比：

```{.python .input #moe-three-runs-one-budget-2}
%%tab pytorch, jax
def evaluate_moe(model, data):
    """Validation loss; each expert layer's shares of the validation
    tokens, busiest expert first; and the fraction of assignments dropped."""
    layers = moe_layers(model)
    for l in layers:
        l.reset_stats()
    loss = math.log(d2l.lm_perplexity(model, data.val_dataloader()))
    shares = [sorted((l.load / l.load.sum()).tolist(), reverse=True)
              for l in layers]
    dropped = sum(float(l.dropped) for l in layers) / sum(
        float(l.load.sum()) for l in layers)
    return loss, shares, dropped

def measure(model, data):
    """The validation loss, the same with buffers that drop nothing, the
    busiest expert's load in units of the even share, and the fraction
    dropped; and the shares."""
    layers = moe_layers(model)
    val, shares, dropped = evaluate_moe(model, data)
    peak = max(l.num_experts * s[0] for l, s in zip(layers, shares))
    capacity = [l.capacity_factor for l in layers]
    for l in layers:  # S = n k slots: room for every assignment
        l.capacity_factor = l.num_experts
    val_all = evaluate_moe(model, data)[0]
    for l, c in zip(layers, capacity):
        l.capacity_factor = c
    return (val, val_all, peak, dropped), shares
```

接下来，我们加载 `WikiText103` 并定义 `small_gpt`：一个宽度 $d = 128$ 的 2 块字节级 `GPT`，当 `capacity_factor=None` 时使用稠密 FFN，否则使用 8 专家 Top-1 的 `MoELayer`；同时定义用于冻结路由器对照组的 `freeze_router`：

```{.python .input #moe-balancing-methods-compared-1}
%%tab pytorch
data = d2l.WikiText103(batch_size=64, num_steps=128)

def small_gpt(vocab_size, capacity_factor=None):
    """Two blocks of width 128; with a capacity factor, each feed-forward
    network becomes eight experts with one active per token."""
    experts = lambda: MoELayer(128, 8, 1, capacity_factor=capacity_factor)
    model = d2l.GPT(vocab_size, num_hiddens=128, num_heads=4, num_blks=2,
                    ffn_factory=None if capacity_factor is None else experts)
    return model.to(d2l.try_gpu())

def freeze_router(model):
    """Keep every router at its initial weights: no gradient, no update."""
    for l in moe_layers(model):
        l.router.weight.requires_grad_(False)
```

```{.python .input #moe-balancing-methods-compared-1}
%%tab jax
data = d2l.WikiText103(batch_size=64, num_steps=128)

def small_gpt(vocab_size, capacity_factor=None):
    """Two blocks of width 128; with a capacity factor, each feed-forward
    network becomes eight experts with one active per token."""
    experts = lambda rngs: MoELayer(128, 8, 1,
                                    capacity_factor=capacity_factor, rngs=rngs)
    return d2l.GPT(vocab_size, num_hiddens=128, num_heads=4, num_blks=2,
                   ffn_factory=None if capacity_factor is None else experts,
                   rngs=nnx.Rngs(d2l.get_key()))

def freeze_router(model):
    """Keep every router at its initial weights: a Variable that is not a
    Param gets no gradient and no update."""
    for l in moe_layers(model):
        l.router.kernel = nnx.Variable(l.router.kernel[...])
```

驱动函数 `balancing_run` 在选定的均衡机制下，以容量因子 $\gamma = 1.25$ 训练一个新的 `small_gpt` 共 `num_steps=800` 步，并返回 `measure` 的汇总结果：

```{.python .input #moe-balancing-methods-compared-2}
%%tab pytorch, jax
def balancing_run(data, num_steps=800, frozen=False, aux_weight=0.0,
                  bias_rate=0.0):
    """Measure a fresh small MoE GPT after num_steps steps of training with
    one balancing setting."""
    model = small_gpt(len(data.vocab), capacity_factor=1.25)
    if frozen:
        freeze_router(model)
    if num_steps:
        optimizer = d2l.LMOptimizer(model, lr=2e-3, num_steps=num_steps,
                                    warmup=100)
        train_moe_lm(model, data, optimizer, num_steps, aux_weight,
                     bias_rate)
    return measure(model, data)
```

对五种均衡方案各运行两个独立随机种子，把它们的验证损失（有缓冲区丢弃与无丢弃两种情形）、峰值专家负载以及丢弃率制成表格：

```{.python .input #moe-three-runs-one-budget-3}
%%tab pytorch, jax
arms = {'initialization': dict(num_steps=0), 'no balancing': {},
        'frozen router': dict(frozen=True),
        'auxiliary loss': dict(aux_weight=0.01),
        'bias controller': dict(bias_rate=0.01)}
print(f'spaces: {(data.val == ord(" ")).mean():.1%} of the validation bytes')
print(f'{"two runs each":>15}  {"loss":^9}  {"no drops":^9}  '
      f'{"busiest":^9}  {"dropped":^7}')
shares = {}  # The first run's shares
for name, kwargs in arms.items():
    (a, shares[name]), (b, _) = [balancing_run(data, **kwargs)
                                 for _ in range(2)]
    print(f'{name:>15}  {a[0]:.2f} {b[0]:.2f}  {a[1]:.2f} {b[1]:.2f}  '
          f'{a[2]:3.1f}x {b[2]:3.1f}x  {a[3]:3.0%} {b[3]:3.0%}')
```

把两个 MoE 层平均后、按排名排列的专家词元份额，与均匀的 $1/8 = 12.5\%$ 参考线一起作图，可以直观地看到两种均衡机制如何防止路由塌缩：

```{.python .input #moe-three-runs-one-budget-4}
%%tab pytorch, jax
ranks = list(range(1, 9))
mean_shares = [[sum(rank) / len(rank) for rank in zip(*s)]
               for s in shares.values()]  # Mean over the layers
d2l.plot(ranks, mean_shares + [[1 / 8] * 8], 'expert, busiest first',
         'share of tokens', legend=list(shares) + ['even share'],
         fmts=('C7x:', 'C0o-', 'C4v:', 'C1s--', 'C2^-.', 'k-'),
         legend_loc='outside')
```

在不做均衡（`no balancing`）时，最忙的 3 个专家吞下了全部被路由词元的约 $70\%$，而最闲的专家几乎分不到词元；并且在容量因子 $\gamma = 1.25$ 下，全部分配中有四分之一到三分之一被丢弃。冻结路由器（`frozen router`）之后，偏斜程度略有降低，但新初始化的模型（`initialization`）本就与不均衡训练后的模型一样偏斜，因此在这个规模下，大部分偏斜来自输入，而非专家学习与路由器更新之间的反馈；每行只有两次运行，无法把二者区分开（练习 :exref:`ex_moe-feedback`）。Switch 辅助损失与无损失偏置控制器都能让每个专家保持在理想的 $1/E = 12.5\%$ 份额附近（最忙的专家低于其两倍，在 $\gamma = 1.25$ 下至多丢弃百分之几）。

## 专家混合语言模型

### 活跃参数匹配下的 MoE GPT 与稠密 GPT
:label:`subsec_moe-gpt`

在 WikiText-103 上训练 6,000 步，把均衡后的 8 专家 Top-1 MoE GPT（$N_{\textrm{active}} = 0.43\textrm{M}$，$N_{\textrm{total}} = 2.26\textrm{M}$）与一个**活跃参数和每词元 FLOPs 完全相同**的稠密 GPT（$N_{\textrm{active}} = N_{\textrm{total}} = 0.43\textrm{M}$）作对比，展示了稀疏条件容量在等 FLOPs 下的优势：

```{.python .input #moe-a-mixture-of-experts-gpt-1}
%%tab pytorch, jax
capacity = {'dense': None, 'MoE': 2}  # The dense model has no buffers
models = {name: small_gpt(len(data.vocab), capacity_factor=c)
          for name, c in capacity.items()}
for name, model in models.items():
    print(f'{name:>5}: {d2l.num_params(model) / 1e6:5.2f}M parameters, '
          f'{active_params(model) / 1e6:.2f}M active per token')
```

在 Switch 辅助损失（$\alpha = 0.01$）下把两个模型各训练两个独立运行共 $6{,}000$ 步，并每隔 $250$ 步评估一次验证损失，从而追踪稀疏模型何时反超稠密基线：

```{.python .input #moe-a-mixture-of-experts-gpt}
%%tab pytorch, jax
num_steps, every = 6000, 250
curves = {name: [] for name in capacity}  # Validation loss every 250 steps
for run in range(2):
    for name, c in capacity.items():  # Dense first, then MoE
        model = small_gpt(len(data.vocab), capacity_factor=c)
        optimizer = d2l.LMOptimizer(model, lr=2e-3, num_steps=num_steps,
                                    warmup=100)
        curve = []
        for _ in range(num_steps // every):  # Dense: no aux loss to add
            train_moe_lm(model, data, optimizer, every, aux_weight=0.01)
            curve.append(
                math.log(d2l.lm_perplexity(model, data.val_dataloader())))
        curves[name].append(curve)
    dense, moe = curves['dense'][-1], curves['MoE'][-1]
    ahead = next((every * (i + 1) for i, (m, d) in enumerate(zip(moe, dense))
                  if m < d), None)
    print(f'run {run + 1}: dense {dense[-1]:.3f}, MoE {moe[-1]:.3f}; '
          + (f'MoE ahead from step {ahead}, ' if ahead else 'MoE never ahead, ')
          + f'{evaluate_moe(model, data)[2]:.1%} dropped at the end')
d2l.plot(list(range(every, num_steps + 1, every)),
         [curves['dense'][0], curves['MoE'][0]], 'step',
         'validation loss (nats)', legend=['dense', 'MoE'], fmts=('-', '--'))
```

MoE 模型起步时落后于稠密模型，但在前 2,000 步内就已反超，并最终在每词元 FLOP 成本相同的情况下，验证交叉熵比稠密模型低约 0.05 nats。

### 已发布模型中的细粒度专家与共享专家
:label:`subsec_moe-fine-grained`

近期的前沿 MoE 家族（:numref:`tab_moe-experts`）从两个方面改进了 Mixtral 8x7B 那种粗糙的 8 专家 Top-2 配方（:numref:`fig_moe-fine-grained`）：

1. **细粒度专家切分：** 把 $E$ 个全宽专家各切成 $m$ 个宽度为 $w / m$ 的专家，并把每个词元路由到 $m E$ 个叶子专家中的 $m k$ 个，这样存储参数与活跃参数的数量都不变，却扩大了不同的活跃专家组合数，例如在 $m = 4$ 时从 $\binom{16}{2} = 120$ 扩大到 $\binom{64}{8} \approx 4.4 \times 10^9$。已发布的模型走得更远，$128$–$256$ 个专家中只激活 $4$–$8$ 个，这也降低了活跃比例。
2. **共享专家** :cite:`Dai.Deng.Zhao.ea.2024`：专门分配 $E_{\textrm{shared}} \ge 1$ 个窄专家，让它们在*每个*词元上执行而不经过路由，这样共享专家可以吸收常见的语法与格式变换，而被路由的专家则能专心特化而不必重复。

![消耗同等专家参数的三种方式。每个方框是一个专家，宽度与其规模成正比，高亮的专家是某个词元所选中的专家。上：16 个专家，一个词元使用其中 2 个。中：同样的参数切成 64 个四分之一宽度的专家，一个词元使用其中 8 个。下：其中一个窄专家变成每个词元都会使用的共享专家，每个词元再从其余 63 个中选 7 个。三行存储的专家参数与每个词元使用的参数数都相同。](../img/mdl-transformers-moe-fine.svg)
:label:`fig_moe-fine-grained`

:已发布的 MoE 语言模型的被路由专家配置。
:label:`tab_moe-experts`

| 模型 | 每层专家数（$E$） | 活跃 $k$ | 专家宽度 / $d$ | 共享专家 | 存储 / 活跃参数 |
|:--|:--:|--:|--:|:--:|--:|
| Mixtral 8x7B :cite:`Jiang.Sablayrolles.Roux.ea.2024` | 8 | 2 | 3.5 | 无 | 46.7B / 12.9B = 3.6 |
| DeepSeek-V3 :cite:`Liu.Feng.Xue.ea.2024` | 256 | 8 | 0.29 | 1 | 671B / 37B = 18 |
| Qwen3-235B :cite:`Yang.Li.Yang.ea.2025` | 128 | 8 | 0.38 | 无 | 235B / 22B = 11 |
| gpt-oss-120b :cite:`OpenAI.2025` | 128 | 4 | 1.0 | 无 | 117B / 5.1B = 23 |

## 小结

**专家混合（MoE）** 层（:eqref:`eq_moe-layer`）用 $E$ 个经路由的专家 FFN 取代稠密 FFN，每个词元只激活得分最高的 $k \ll E$ 个专家，从而把**存储参数 $N_{\textrm{total}}$**（内存容量）与**活跃参数 $N_{\textrm{active}}$**（每词元 FLOPs）解耦。没有负载均衡时，专家利用率会严重偏斜：其中很大一部分偏斜在初始化时就已存在，而路由器与专家之间的正反馈又会把它放大为**路由塌缩**；而 **Switch 辅助损失** $\mathcal{L}_{\textrm{aux}} = E \sum_e f_e \bar{p}_e$（:eqref:`eq_moe-aux`）与**无损失动态路由器偏置** $b_e \leftarrow b_e + \eta_b \textrm{sign}(1/E - f_e)$（:eqref:`eq_moe-bias`）都能把专家负载维持在 $1/E$ 附近。在活跃参数与训练 FLOPs 相同的前提下，均衡的 MoE 语言模型能达到比稠密 GPT 更低的验证交叉熵。近期的开放权重 MoE 架构（:numref:`tab_moe-experts`）进一步把专家细分为**细粒度**专家组（$E \in [128, 256], k \in [4, 8]$），以扩大组合式特化的空间，并且往往同时配一个始终活跃的**共享专家**（:numref:`fig_moe-fine-grained`）。

## 练习

1. **$k = 1$ 与 $k > 1$ 重归一化下的路由器梯度。** 许多 MoE 层会把选中的概率按它们的和重新归一化：$g_e(\mathbf{x}) = p_e(\mathbf{x}) / \sum_{j \in T(\mathbf{x})} p_j(\mathbf{x})$。
   1. 证明：若在 $k = 1$ 时施加同样的重归一化，则 $g_{e^*}(\mathbf{x}) = p_e(\mathbf{x}) / p_e(\mathbf{x}) \equiv 1$ 为常数，于是 $\partial \textrm{MoE}(\mathbf{x}) / \partial \mathbf{W}_r = \mathbf{0}$，路由器永远得不到任务损失的梯度。
   2. 用代码验证我们的 `MoELayer` 通过以原始概率为每个选中专家加权避免了这一问题（因此 $g_{e^*}(\mathbf{x}) = p_{e^*}(\mathbf{x})$，与 Switch Transformer 一致 :cite:`fedus2022switch`）。
   :exlabel:`ex_moe-router-gradient`

2. **Switch 辅助损失的最小值与梯度。** 考虑 $\mathcal{L}_{\textrm{aux}} = E \sum_{e=1}^E f_e \bar{p}_e$（:eqref:`eq_moe-aux`），其中 $f_e$ 被当作停止梯度的常数，且 $\sum_e \bar{p}_e = 1$。
   1. 计算 $\mathcal{L}_{\textrm{aux}}$ 关于词元 $t$ 的路由器 logit $s_{t,e} = (\mathbf{x}_t \mathbf{W}_r)_e$ 的偏导 $\partial \mathcal{L}_{\textrm{aux}} / \partial s_{t,e}$，并证明它当且仅当所有经验负载相等（$f_1 = \dots = f_E = 1/E$）时为零。
   2. 用 Cauchy--Schwarz 不等式证明：当 $\bar{p}_e = f_e$ 时 $\mathcal{L}_{\textrm{aux}} \ge 1$，且等号成立当且仅当 $f_e = 1/E$；并求完全塌缩到单一专家（$f_1 = \bar{p}_1 = 1$）时它的最大值 $E$。

3. **区分正反馈与输入分布偏斜。** 在 `balancing_run` 中，把 `frozen router` 组与 `no balancing` 组在第 $100, 200, 400, 800$ 步时作对比。从新初始化模型的最忙专家份额（在我们的字节级模型中已约占三分之一）出发，在足够多的随机种子下，可训练路由器的最忙专家份额是否会比冻结路由器的偏离得更远？如果把所有专家的输出投影 `W_2` 都初始化为零，使早期所有专家的输出完全相同，又会发生什么？
   :exlabel:`ex_moe-feedback`

4. **无损失偏置控制器的步长动力学。** 用 `bias_rate` $\eta_b \in \{10^{-4}, 10^{-3}, 10^{-2}, 10^{-1}\}$ 运行 `balancing_run`，并绘制训练各步中最忙专家份额与验证损失的曲线。为什么控制器步长过大（$\eta_b = 10^{-1}$）会导致专家负载逐步振荡？
   :exlabel:`ex_moe-bias-controller`

5. **小数据情形下 MoE 的过拟合。** 重复 6,000 步的 `dense` 与 `MoE` 对比（:numref:`subsec_moe-gpt`），但把 `data.train` 限制为前 $65{,}536$ 字节（$64\textrm{ KB}$），使模型反复上百次地经过同一段文本。绘制 `dense` 与 `MoE` 的训练损失与验证损失曲线：尽管每词元 FLOPs 完全相同，为什么 $2.26\textrm{M}$ 参数的 MoE 比 $0.43\textrm{M}$ 参数的稠密模型更快记住这个小语料，并更早开始过拟合？
   :exlabel:`ex_moe-data-regime`

6. **固定预算下的共享专家与细粒度。** 实现一个 `SharedMoELayer`，它运行 1 个宽度为 $w$ 的始终激活共享专家，再加 $E$ 个宽度为 $w$ 的被路由专家中的 Top-$k$ 个，并在存储与活跃专家宽度均匹配的条件下（每块存储 $16 \times 170$、活跃 $2 \times 170$），比较 `small_gpt` 中的三种 FFN 配置：(a) 粗粒度 $E = 8, k = 1, w = 340$，(b) 中等 $E = 16, k = 2, w = 170$，以及 (c) 细粒度加共享 $E_{\textrm{shared}} = 1, E = 15, k = 1, w = 170$。比较它们训练 800 步后的验证损失。
   :exlabel:`ex_moe-granularity`

[Discussions](https://d2l.discourse.group/t/36779)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §11.7]{.kicker}

稀疏专家混合（MoE）Transformer<br>**存储容量与活跃容量 · top-k 路由 · 固定容量缓冲区 · 辅助损失与偏置控制 · 细粒度与共享专家**
:::
:::

::: {.slide title="打破容量与 FLOPs 之间的步调锁定"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **稠密 Transformer：** 每个词元都要乘以每一个权重矩阵（$N_{\text{active}} = N_{\text{total}}$）。
- **稀疏专家混合（MoE）：** 把每个块的 FFN（占 $12d^2$ 参数中的 $8d^2$）换成一组 $E$ 个并行 FFN **专家**，并把每个词元只路由到它得分最高的 $k$ 个专家（$1 \le k \ll E$）。
- **前沿规模：** `DeepSeek-V3` 存储 **$671\text{B}$** 个参数，而每个词元只激活 **$37\text{B}$** 个。
:::

::: {.col .fig .big}
@fig:ch11-tf-moe-dense-vs-sparse
:::
:::
:::

::: {.slide title="专家混合层内部的 top-k 路由"}
[MoE 层解剖]{.kicker}

::: {.cols .vc}
::: {.col}
- **线性路由器（$\mathbf{W}_r \in \mathbb{R}^{d \times E}$）：** 把词元 $\mathbf{x} \in \mathbb{R}^d$ 映射为专家概率 $\mathbf{p}(\mathbf{x}) = \mathrm{softmax}(\mathbf{x}\mathbf{W}_r) \in \Delta^{E-1}$。
- **稀疏 top-$k$ 选择：** 选出得分最高的 $k$ 个专家的索引集合 $\mathcal{T}_k(\mathbf{x}) \subset \{1, \dots, E\}$，并形成加权和：
  $$\mathrm{MoE}(\mathbf{x}) = \sum_{e \in \mathcal{T}_k(\mathbf{x})} p_e(\mathbf{x}) \, \mathrm{FFN}_e(\mathbf{x})$$
- **未选中专家零工作量：** 其余 $E - k$ 个专家只是驻留在内存中，对词元 $\mathbf{x}$ 不执行哪怕一次 FLOP。
:::

::: {.col .fig}
@fig:mdl-transformers-moe
:::
:::
:::

::: {.slide title="存储参数（N_total）与活跃参数（N_active）"}
[参数核算]{.kicker}

在一个含 $E$ 个经路由的 SwiGLU 专家（中间宽度 $w$，每个专家 $3 d w$ 个权重）和 $E_{\text{shared}}$ 个始终激活共享专家的 $L$ 块 MoE 中：

@!moe-conditional-computation

| 资源 / 瓶颈 | 由谁支配 | 原因 |
| :--- | :---: | :--- |
| **训练与预填充 FLOPs** | **$N_{\text{active}}$** | 每个词元只执行 $k + E_{\text{shared}}$ 个专家（$C \approx 6 N_{\text{active}} D$） |
| **GPU 显存容量** | **$N_{\text{total}}$** | 全部 $E + E_{\text{shared}}$ 个专家都必须驻留在设备 HBM 中 |
| **批量解码带宽** | **$N_{\text{active}} \to N_{\text{total}}$** | 在批大小 $B \gg E/k$ 时，批中词元的并集几乎触及全部 $E$ 个专家 |
:::

::: {.slide title="路由器如何穿过离散的 top-k 选择学习"}
[路由器梯度]{.kicker}

::: {.cols .vc}
::: {.col}
- **可微门 $p_e(\mathbf{x})$：** 对每个选中的专家 $e \in \mathcal{T}_k(\mathbf{x})$，链式法则会穿过标量权重 $p_e(\mathbf{x})$ 求导：
  $$\frac{\partial \mathcal{L}}{\partial p_e(\mathbf{x})} = \bigl(\nabla_{\mathrm{MoE}(\mathbf{x})} \mathcal{L}\bigr)^\top \mathrm{FFN}_e(\mathbf{x})$$
- **$k = 1$ 重归一化的关键陷阱：** 若在**$k = 1$** 时做重归一化，则 $g_{e^*} = p_{e^*} / p_{e^*} \equiv 1$，使 $\partial \mathrm{MoE}(\mathbf{x}) / \partial \mathbf{W}_r = \mathbf{0}$，路由器永远学不到东西。
:::

::: {.col .fig}
@fig:ch11-tf-moe-router-gradient
:::
:::
:::

::: {.slide title="固定容量缓冲区与词元丢弃"}
[编译分派]{.kicker}

::: {.cols .vc}
::: {.col}
- **静态缓冲区容量 $S$（$\gamma \ge 1$）：** 编译后的 GPU/TPU 核分配一个形状为 $(E, S, d)$ 的静态缓冲区，其中：
  $$S = \left\lceil \gamma \cdot \frac{n k}{E} \right\rceil$$
  取 $\gamma = 1.25$ 即在均匀负载之上留出 $25\%$ 的余量。
- **溢出与词元丢弃：** 队列位置 $\text{rank} \ge S$ 的任何分配都会被丢进一个占位的溢出槽，并原样穿过的残差流。
:::

::: {.col .fig}
@fig:ch11-tf-moe-capacity-buffer
:::
:::
:::

::: {.slide title="向量化分派、批量 SwiGLU 与收集" only="pytorch"}
[MoELayer 实现]{.kicker}

`MoELayer.forward` 用 one-hot 累加和给每个词元的队列位置编号，把词元散射进 `buf`（槽位 `E * S` 作为占位的溢出汇），在一次批量 `bmm` 中运行全部 $E$ 个专家，再把结果收集回来：

```{.python #moe-exercises-1}
e = idx.flatten()                              # (n*k,) selected expert indices
onehot = F.one_hot(e, E)                       # (n*k, E) assignment indicator
rank = (onehot.cumsum(0) * onehot).sum(1) - 1  # Queue position 0, 1, ... in expert e
slot = torch.where(rank < S, e * S + rank, E * S)  # Slot E*S absorbs dropped tokens
buf = x.new_zeros(E * S + 1, d)
buf[slot] = x.repeat_interleave(k, 0)
Y = self.run_experts(buf[:-1].reshape(E, S, d)).reshape(E * S, d)
Y = torch.cat([Y, Y.new_zeros(1, d)])[slot]    # Dropped slots read zero row
weights = P.gather(-1, idx)                    # (n, k) raw probabilities p_e(x)
out = (weights[..., None] * Y.reshape(n, k, d)).sum(1)
```
:::

::: {.slide title="向量化分派、批量 SwiGLU 与收集" only="jax"}
[MoELayer 实现]{.kicker}

`MoELayer.__call__` 用 one-hot 累加和给每个词元的队列位置编号，把词元散射进 `buf`（`mode='drop'` 会忽略越界的槽位 `E * S`），并行运行全部 $E$ 个专家，再收集结果（`mode='fill', fill_value=0`）：

```{.python #moe-exercises-2}
e = idx.ravel()                                # (n*k,) selected expert indices
onehot = jax.nn.one_hot(e, E, dtype=jnp.int32) # (n*k, E) assignment indicator
rank = (onehot.cumsum(0) * onehot).sum(1) - 1  # Queue position 0, 1, ... in expert e
slot = jnp.where(rank < S, e * S + rank, E * S)  # Out-of-bounds E*S is dropped
buf = jnp.zeros((E * S, d), x.dtype).at[slot].set(jnp.repeat(x, k, 0), mode='drop')
Y = self.run_experts(buf.reshape(E, S, d)).reshape(E * S, d)
Y = Y.at[slot].get(mode='fill', fill_value=0)  # Dropped slots read zeros
weights = jnp.take_along_axis(P, idx, -1)      # (n, k) raw probabilities p_e(x)
out = (weights[..., None] * Y.reshape(n, k, d)).sum(1)
```
:::

::: {.slide title="把 MoELayer 插入 TransformerBlock"}
[MoELayer 实现]{.kicker}

@moe-a-mixture-of-experts-layer-2
:::

::: {.slide title="不均衡路由为何发生：偏斜与反馈"}
[路由塌缩]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 输入分布偏斜（$t = 0$）：** 高频字节（`' '` 占 WikiText-103 的 $18.9\%$，超过 $\gamma / E = 15.6\%$）以及共享的均值表示，会把初始 logit 推向 1–2 个专家。
- **2. 强者愈强的正反馈：** 最忙的专家获得更多梯度更新、更快降低损失，并被 $\nabla_{\mathbf{W}_r}\mathcal{L}$ 以更高的 $p_e(\mathbf{x})$ 加以奖励，这可能导致空闲专家分到的词元太少而学不到东西。
:::

::: {.col .fig .big}
@fig:ch11-tf-moe-collapse-loop
:::
:::
:::

::: {.slide title="补救 1：Switch 辅助负载均衡损失"}
[辅助损失均衡]{.kicker}

::: {.cols .vc}
::: {.col}
- Switch Transformer（Fedus 等，2022）加入一个辅助惩罚项 $\alpha \mathcal{L}_{\text{aux}}$（$\alpha = 0.01$）：
  $$\mathcal{L}_{\mathrm{aux}} = E \sum_{e=1}^{E} f_e \, \bar{p}_e$$
- 由于 $f_e$ 停止梯度而 $\bar{p}_e$ 可微，$\partial \mathcal{L}_{\text{aux}} / \partial \bar{p}_e = E f_e$ 会压低过载专家（$f_e > 1/E$），并在均匀路由时达到最小值 $\mathcal{L}_{\text{aux}} = 1$。
:::

::: {.col .fig}
@fig:ch11-tf-moe-switch-aux
:::
:::
:::

::: {.slide title="补救 2：无损失动态路由器偏置控制"}
[无损失均衡]{.kicker}

::: {.cols .vc}
::: {.col}
- **DeepSeek-V3 无损失偏置控制器（Wang 等，2024）：**
  $$\mathcal{T}_k(\mathbf{x}) = \operatorname{argtop}_k\bigl(\mathbf{p}(\mathbf{x}) + \mathbf{b}\bigr), \qquad b_e \leftarrow b_e + \eta_b \, \mathrm{sign}\!\left(\frac{1}{E} - f_e\right)$$
- 它*只*平移 $\operatorname{argtop}_k$ 的选择阈值，同时让 $\sum_{e \in \mathcal{T}_k} p_e(\mathbf{x})\,\mathrm{FFN}_e(\mathbf{x})$ 中的门控权重 $p_e(\mathbf{x})$ 完全无偏（零梯度干扰）。
:::

::: {.col .fig}
@fig:ch11-tf-moe-aux-vs-bias
:::
:::
:::

::: {.slide title="在 WikiText-103 上比较五种路由机制"}
[负载均衡消融]{.kicker}

我们在五种路由配置（每种两个种子）下，把一个 2 块、8 专家 Top-1 的字节级 GPT（$d = 128, \gamma = 1.25$）训练 $800$ 步：

@!moe-three-runs-one-budget-3

- **不均衡与初始偏斜：** `initialization` 与 `no balancing` 都会把繁忙程度的 $2.4\text{--}3.9\times$（占全部词元的 $30\%\text{--}49\%$）分配给最忙的单个专家，并丢弃 **$20\%\text{--}36\%$** 的分配。
- **两种补救都能治愈塌缩：** `auxiliary loss`（$\alpha = 0.01$）与 `bias controller`（$\eta_b = 0.01$）都把最忙专家压在理想份额的 $2\times$ 以下，至多丢弃百分之几的分配，并让验证损失降低约 **$0.1\text{--}0.25\text{ nats/byte}$**。
:::

::: {.slide title="可视化各方法的专家负载份额"}
[负载分布]{.kicker}

::: {.cols .vc}
::: {.col}
- **排序后的专家份额（最忙专家 1 到最闲专家 8）：** 在 `no balancing`（`C0`）下，前 3 个专家占据约 $70\%$ 的词元，而最闲的专家几乎分不到。
- **均匀利用率（$1/8 = 12.5\%$）：** Switch 辅助损失（`C1`）与无损失偏置控制器（`C2`）在所有 8 个专家上都紧贴均匀 $12.5\%$ 利用率的水平黑线。
:::

::: {.col .fig}
@!moe-three-runs-one-budget-4
:::
:::
:::

::: {.slide title="等 FLOPs 实验设置：8 专家 MoE 与匹配的稠密 GPT"}
[受控基准设置]{.kicker}

在**完全相同的活跃参数与每词元 FLOPs** 下，稀疏条件容量能否击败稠密 Transformer？我们在 $6{,}000$ 步（$49\text{M}$ 字节）上，把 2 块稠密 GPT 与 8 专家 Top-1 的 MoE GPT（$\gamma = 2$）作对比：

@moe-a-mixture-of-experts-gpt-1

- **完全相同的活跃计算量（$0.43\text{M}$ 个活跃参数/词元）：** 两个模型中每个词元执行的注意力与 FFN 矩阵乘法次数完全相同。
- **$5.3\times$ 的存储参数容量：** MoE 模型存储 $2.26\text{M}$ 个参数（每层 $8$ 个专家 FFN 而非 $1$ 个），同时采用容量因子 $\gamma = 2$，使训练早期的高频字节突涌也不会丢弃任何分配。
:::

::: {.slide title="MoE 在相同活跃 FLOPs 下反超稠密 GPT"}
[IsoFLOP 学习曲线]{.kicker}

::: {.cols .vc}
::: {.col}
- **早期预热滞后（第 $0\text{--}1{,}500$ 步）：** MoE 模型起步略慢，因为 $8$ 个专家每个每步只看到约 $\sim 1/8$ 的梯度更新，且其输出要乘以 $p_e(\mathbf{x}) \approx 1/8$。
- **交叉点与约 $\sim 0.05\text{-nat}$ 的收益：** 在前 $2{,}000$ 步内，特化的专家反超稠密 FFN，并在各随机种子下最终**低 $0.05\text{ nats/byte}$**——相当于把稠密模型的 FLOPs 增加两倍带来的收益。
:::

::: {.col .fig}
@!moe-a-mixture-of-experts-gpt
:::
:::
:::

::: {.slide title="细粒度专家切分与共享专家"}
[现代 MoE 设计]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 细粒度切分（DeepSeekMoE，Dai 等，2024）：** 把 $E = 16$ 个全宽专家（$k = 2$）切成 $m E = 64$ 个四分之一宽度的专家（$m k = 8$），存储参数与活跃参数都不变，却把活跃组合数从 $\binom{16}{2} = 120$ 提升到 $\binom{64}{8} \approx 4.4 \times 10^9$。
- **2. 始终激活的共享专家：** 专门分配 $E_{\text{shared}} \ge 1$ 个专家在*每个*词元上运行，以吸收常见的句法变换，从而让被路由的专家不必重复。
:::

::: {.col .fig}
@fig:mdl-transformers-moe-fine
:::
:::
:::

::: {.slide title="前沿开放权重 MoE 的专家配置"}
[前沿对比]{.kicker}

::: {.cols .vc}
::: {.col}
- **粗粒度路由（Mixtral 8x7B，2024）：** $E = 8$ 个全宽专家，激活 top-$2$（总计 $47\text{B}$ / 活跃 $13\text{B}$，容量比 $3.6\times$）。
- **细粒度专家（Qwen3、DeepSeek-V3、gpt-oss）：** $128\text{--}256$ 个窄专家（$w/d \in [0.29, 1.0]$）配 top-$4$ 或 top-$8$ 路由，达到 **$11\times\text{--}23\times$ 的存储与活跃容量比**；DeepSeek-V3 还额外加了一个共享专家。
:::

::: {.col .fig .big}
@fig:ch11-tf-moe-frontier-spectrum
:::
:::
:::

::: {.slide title="概念检查：MoE 的容量、损失与数据预算"}
[检验你的理解]{.kicker}

请逐一完成以下三项 MoE 设计计算：

1. **活跃专家比例：** 某一层有 $E = 64$ 个宽度为 $w$ 的被路由专家，每个词元激活 $k = 6$ 个，并包含 $E_{\text{shared}} = 2$ 个同样宽度 $w$ 的始终激活共享专家。单个词元执行了该层专家参数的几分之几？
2. **计算 Switch 辅助损失：** 在一个 $4$ 专家层（$E = 4$）中，一个小批量把 $50\%$ 的槽位路由到专家 1（$f_1 = \bar{p}_1 = 1/2$），把 $1/6$ 分别路由到专家 2、3、4（$f_e = \bar{p}_e = 1/6$）。$\mathcal{L}_{\text{aux}} = E \sum_{e=1}^4 f_e \bar{p}_e$ 是多少？
3. **每个专家看到的词元数：** 在我们 $6{,}000$ 步的 WikiText-103 运行中（每步 $64 \times 128 = 8{,}192$ 字节），有多少训练字节经过稠密 FFN，又有多少经过 8 专家 Top-1 MoE 层中每个均衡后的专家？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **$(k + E_{\text{shared}}) / (E + E_{\text{shared}}) = (6 + 2) / (64 + 2) = 8 / 66 \approx \mathbf{12.1\%}$**（另加轻量的 $d \times 64$ 路由器矩阵）。
2. **$\mathcal{L}_{\text{aux}} = 4 \times \bigl(\frac{1}{2}\cdot\frac{1}{2} + 3 \cdot \frac{1}{6}\cdot\frac{1}{6}\bigr) = 4 \times \bigl(\frac{1}{4} + \frac{1}{12}\bigr) = 4 \times \frac{1}{3} \approx \mathbf{1.333}$**（高于均衡时的最小值 $1.000$）。
3. **$6{,}000 \times 8{,}192 \approx \mathbf{49.2\text{M}\text{ bytes}}$** 经过稠密 FFN，而每个 Top-1 专家只看到 $49.2\text{M} / 8 \approx \mathbf{6.1\text{M}\text{ bytes}}$——这也解释了为什么 MoE 在小数据集上过拟合很快，并需要大规模的预训练语料。
:::
:::

::: {.slide title="小结：稀疏专家混合 Transformer"}
[核心要点]{.kicker}

::: {.cols .vc}
::: {.col}
- **Top-$k$ 条件计算：** $\mathrm{MoE}(\mathbf{x}) = \sum_{e \in \mathcal{T}_k(\mathbf{x})} p_e(\mathbf{x})\,\mathrm{FFN}_e(\mathbf{x})$ 把存储容量 $N_{\text{total}}$ 与每词元 FLOPs $N_{\text{active}}$ 解耦。
- **静态缓冲区与均衡：** 固定容量 $S = \lceil \gamma n k / E \rceil$，再配合 Switch 辅助损失或无损失动态偏置控制 $b_e$。
- **细粒度专家：** 把 $E \to mE, k \to mk$ 是前沿 MoE 的范式；DeepSeek-V3 还加了一个共享专家。
:::

::: {.col .fig .big}
@fig:ch11-tf-moe-summary
:::
:::
:::
