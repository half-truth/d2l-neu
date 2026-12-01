# Delta 规则
:label:`sec_deltanet`

:numref:`sec_matrix-state` 的加性矩阵记忆通过把 $\mathbf{v}_t \mathbf{k}_t^\top$ 加到 $\mathbf{S}_{t-1}$ 中已有的内容上来存储每个新对。只要每个键只被绑定一次，这种做法就有效。真实的文本和代码经常会*重绑定*（rebind）键：一个程序先赋值 `rate = 0.05`，之后又更新为 `rate = 0.07`；一个故事把角色从巴黎搬到罗马。在加性写入下，查询一个被写过两次的键会返回其新旧值之和，而反复更新会把最新值埋在过时值之下。固定大小的矩阵记忆怎样才能覆盖某个键下存储的值呢？

答案是*先读后写*：先算出记忆当前对 $\mathbf{k}_t$ 的预测（$\hat{\mathbf{v}}_t = \mathbf{S}_{t-1}\mathbf{k}_t$），然后只写入预测误差 $\beta_t(\mathbf{v}_t - \hat{\mathbf{v}}_t)\mathbf{k}_t^\top$。这条 *delta 规则* :cite:`Widrow.Hoff.1960,Schlag.Irie.Schmidhuber.2021` 在前向传播中，对平方召回损失 $\frac{1}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$ 执行一步在线梯度下降。下面我们先推导 delta 规则的投影几何，在随机键与相关键上分别度量它的重绑定收益与信号侵蚀代价，再把它与 `GatedDeltaNet` :cite:`Yang.Kautz.Hatamizadeh.2024` 中的标量衰减结合（后者通过分块三角求解 :cite:`Yang.Wang.Zhang.ea.2024` 求值），最后以“序列记忆即在线回归求解器”的统一视角收尾。

```{.python .input #deltanet-the-delta-rule}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #deltanet-the-delta-rule}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 加性写入

### 被写两次的键

首先我们量化一下：当一个键被重绑定时，加性写入为何失效。若单位键 $\mathbf{k}$ 被写入 $R$ 次，值为 $\mathbf{v}^{(1)}, \ldots, \mathbf{v}^{(R)}$，加性记忆返回的是它们的无权求和：

$$
\mathbf{S}\mathbf{k} = \mathbf{v}^{(1)} + \mathbf{v}^{(2)} + \cdots +
\mathbf{v}^{(R)},
$$
:eqlabel:`eq_dn-superposition`

再加上跨键干扰 $\sum_i (\mathbf{k}_i^\top \mathbf{k})\mathbf{v}_i$。标量衰减 $a_t \in (0, 1)$ 会相对于较新的值削弱较旧的值，但它会不加区分地衰减*所有*同龄的键——把只写过一次的事实与重绑定键的过时值以同样快的速度淡出（练习 :exref:`ex_dn-decay`）。

为了把重绑定与跨键干扰分开，`overwrite_recall` 在 $\mathbb{R}^{64}$ 中测试 8 个相互正交归一的键，把每个键写 $R \in \{1, 2, 4, 8\}$ 次，其值取自一个含 32 个单位向量的码本，并统计 $\mathbf{S}\mathbf{k}$ 在码本中的最近邻与最新值 $\mathbf{v}^{(R)}$ 相符的频率。

```{.python .input #deltanet-a-key-written-twice-1}
%%tab pytorch, jax
def overwrite_recall(write, num_writes, d=64, num_keys=8, num_values=32,
                     trials=200, seed=0):
    """Recall of the latest value after every key is written num_writes
    times."""
    rng = np.random.default_rng(seed)
    codebook = rng.standard_normal((num_values, d))
    codebook /= np.linalg.norm(codebook, axis=1, keepdims=True)
    recall = 0
    for _ in range(trials):
        keys = np.linalg.qr(rng.standard_normal((d, num_keys)))[0].T  # Rows
        S = np.zeros((d, d))
        for _ in range(num_writes):
            ids = rng.integers(0, num_values, num_keys)
            for k, v in zip(keys, codebook[ids]):
                S = write(S, k, v)
        reads = keys @ S.T  # Row j is S k_j
        recall += ((reads @ codebook.T).argmax(1) == ids).mean() / trials
    return recall

additive = lambda S, k, v: S + np.outer(v, k)
writes = [1, 2, 4, 8]
print('additive:', ' '.join(f'{overwrite_recall(additive, R):.2f}'
                            for R in writes))
```

即便 $\mathbb{R}^{64}$ 中这 8 个正交归一键之间毫无干扰，加性召回率仍从 $R = 1$ 时的 $1.00$ 降到 $R = 2$ 时的 $0.51$（在两个相加值之间相当于掷硬币），并在 $R = 8$ 时降到 $0.21$（练习 :exref:`ex_dn-order`）。

## 写入即梯度步

### Delta 规则

为了替换绑定在 $\mathbf{k}_t$ 上的值、同时尽量少扰动其他方向，我们度量记忆在到来对 $(\mathbf{k}_t, \mathbf{v}_t)$ 上的平方预测误差：

$$
\ell_t(\mathbf{S}) = \tfrac{1}{2}\, \|\mathbf{S}\mathbf{k}_t -
\mathbf{v}_t\|^2,
$$
:eqlabel:`eq_dn-recall-loss`

并取一步梯度下降 $\mathbf{S}_t = \mathbf{S}_{t-1} - \beta_t \nabla_{\mathbf{S}} \ell_t(\mathbf{S}_{t-1})$，步长（*写入强度*）为 $\beta_t$：

$$
\mathbf{S}_t = \mathbf{S}_{t-1} - \beta_t (\mathbf{S}_{t-1}\mathbf{k}_t -
\mathbf{v}_t)\mathbf{k}_t^\top.
$$
:eqlabel:`eq_dn-delta`

这就是 *delta 规则* :cite:`Widrow.Hoff.1960,Schlag.Irie.Schmidhuber.2021`：先读出当前预测 $\hat{\mathbf{v}}_t = \mathbf{S}_{t-1}\mathbf{k}_t$，再加上秩一修正 $\beta_t(\mathbf{v}_t - \hat{\mathbf{v}}_t)\mathbf{k}_t^\top$。注意，这一步梯度发生在*前向传播内部*，无论训练还是推理，每个词元都要执行一次。对于单位键 $\|\mathbf{k}_t\| = 1$，在 :eqref:`eq_dn-delta` 之后立即查询 $\mathbf{k}_t$ 会得到 $\mathbf{S}_t \mathbf{k}_t = (1 - \beta_t)\hat{\mathbf{v}}_t + \beta_t \mathbf{v}_t$——$\beta_t = 1$ 时是精确替换，$\beta_t \in (0, 1)$ 时是凸组合。（相比之下，加性写入 $\mathbf{v}_t \mathbf{k}_t^\top$ 是对线性对齐度 $\mathbf{v}_t^\top \mathbf{S}\mathbf{k}_t$ 的一步梯度上升，它没有饱和点。）

### 转移矩阵

把 $\mathbf{S}_{t-1}$ 从 :eqref:`eq_dn-delta` 中提出，即可看到作用在既有记忆上的矩阵转移：

$$
\mathbf{S}_t = \mathbf{S}_{t-1}(\mathbf{I} - \beta_t \mathbf{k}_t
\mathbf{k}_t^\top) + \beta_t \mathbf{v}_t \mathbf{k}_t^\top.
$$
:eqlabel:`eq_dn-transition`

对于单位键 $\mathbf{k}_t$，对称矩阵 $\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top$ 固定与 $\mathbf{k}_t$ 正交的每个子空间（特征值为 $1$），并把 $\mathbf{k}_t$ 方向按特征值 $1 - \beta_t$ 缩放（:numref:`fig_dn-geometry`）：

- $\beta_t = 0$：恒等（不写入）；
- $\beta_t \in (0, 1)$：沿 $\mathbf{k}_t$ 的部分收缩；
- $\beta_t = 1$：正交投影 $\mathbf{I} - \mathbf{k}_t \mathbf{k}_t^\top$，在写入 $\mathbf{v}_t \mathbf{k}_t^\top$ 之前彻底抹去 $\mathbf{k}_t$ 分量；
- $\beta_t = 2$：Householder 反射 $\mathbf{I} - 2\mathbf{k}_t \mathbf{k}_t^\top$（特征值为 $-1$），沿 $\mathbf{k}_t$ 翻转符号。

![转移 $\mathbf{I} - \beta\mathbf{k}\mathbf{k}^\top$ 在由单位键 $\mathbf{k}$ 与一个正交方向张成的平面上作用于向量 $\mathbf{s}$。沿 $\mathbf{k}$ 的分量乘以 $1 - \beta$：$\beta = 0$ 时保留，$\beta = 0.5$ 时减半，$\beta = 1$ 时移除，$\beta = 2$ 时反向。正交分量保持不变。](../img/mdl-modernrnn-delta-geometry.svg)
:label:`fig_dn-geometry`

由特征值 $1 - \beta_t\|\mathbf{k}_t\|^2$ 可得到两个推论：

1. **单位范数键可防止不稳定：** 当 $\|\mathbf{k}_t\| = 1$ 且 $\beta_t \in [0, 2]$ 时，转移的所有特征值都落在 $[-1, 1]$ 内，因此齐次记忆状态不会按几何级数爆炸。
2. **负特征值使模 2 计数（奇偶性）成为可能：** 当 $\beta_t \in [0, 1]$ 时，转移的所有特征值非负，在有限精度下无法在任意序列长度上跟踪奇偶性 :cite:`Grazzi.Siems.Franke.ea.2025`。把 $\beta_t$ 扩展到 $2$ 就允许反射（特征值 $-1$），可在每个被计数的词元上翻转某个已存状态，从而在任意长度上精确计算奇偶性。:numref:`subsec_dn-state-tracking` 检验训练出的层能否找到这一解。

### 修正的代价

在正交归一键上，$\beta_t = 1$ 会抹掉重绑定键上的过时值，而完全不碰其他键。那么当 $n > d_k$，或者键是随机单位向量、使得不同键 $\mathbf{k}_i$ 与 $\mathbf{k}_t$ 有非零重叠 $\mathbf{k}_t^\top \mathbf{k}_i$ 时，又会怎样？此后每一次沿 $\mathbf{k}_t$ 的 delta 步都会投影掉 $\mathbf{v}_i \mathbf{k}_i^\top$ 的 $\mathbf{k}_t$ 分量，使键 $i$ 存储的信号每步缩小 $1 - (\mathbf{k}_t^\top \mathbf{k}_i)^2 \approx 1 - 1/d_k$——因此在之后的 $m$ 次写入后，旧对只剩 $(1 - 1/d_k)^m \approx e^{-m/d_k}$ 的信号。

为了看清定向抹除何时有益、何时有害，`delta_rule(beta)` 实现在线 delta 写入，`correction_cost` 则在宽度 $d = 64$ 上度量多轮写入与多种键相关性下的平方读出误差和最近邻召回率：

```{.python .input #deltanet-what-correction-costs-1}
%%tab pytorch, jax
def delta_rule(beta):
    """The memory after writing the pairs in order with the delta rule."""
    def fit(K, V):
        S = np.zeros((V.shape[1], K.shape[1]))
        for k, v in zip(K, V):
            S = S + beta * np.outer(v - S @ k, k)
        return S
    return fit

def correction_cost(memories, num_keys, writes=1, orthonormal=False, rho=0,
                    d=64, num_values=256, trials=20, seed=0):
    """Squared read error and recall of the latest value when each of
    num_keys keys is written `writes` times, for each memory."""
    rng = np.random.default_rng(seed)
    unit = lambda X: X / np.linalg.norm(X, axis=-1, keepdims=True)
    codebook = unit(rng.standard_normal((num_values, d)))
    error, recall = dict.fromkeys(memories, 0), dict.fromkeys(memories, 0)
    for _ in range(trials):
        if orthonormal:
            keys = np.linalg.qr(rng.standard_normal((d, num_keys)))[0].T
        else:  # Random unit keys that share one direction with weight rho
            keys = unit(np.sqrt(1 - rho**2) * unit(rng.standard_normal(
                (num_keys, d))) + rho * unit(rng.standard_normal(d)))
        ids = rng.integers(0, num_values, (writes, num_keys))  # Row = round
        K, V = np.tile(keys, (writes, 1)), codebook[ids.ravel()]
        for name, fit in memories.items():
            reads = keys @ fit(K, V).T  # Row j is S k_j
            error[name] += ((reads - codebook[ids[-1]]) ** 2).sum(1).mean()
            recall[name] += ((reads @ codebook.T).argmax(1) == ids[-1]).mean()
    return ({name: e / trials for name, e in error.items()},
            {name: r / trials for name, r in recall.items()})
```

我们在三种场景下比较四条记忆规则（`additive`、`delta, β = 1`、`delta, β = 0.5`，以及离线 `least squares`，其中 `np.linalg.lstsq` 同时对所有对最小化 $\sum_{s} \|\mathbf{S}\mathbf{k}_s - \mathbf{v}_s\|^2$）：(1) 8 个正交归一键各写 4 次；(2) $n \in \{32, 64, 128, 256\}$ 个相互独立的随机单位键各写一次；(3) 64 个相关键（$\rho = 0.5$）各写一次：

```{.python .input #deltanet-what-correction-costs-2}
%%tab pytorch, jax
memories = {'additive': lambda K, V: V.T @ K,  # Sum of the v k^T
            'delta, β = 1': delta_rule(1), 'delta, β = 0.5': delta_rule(0.5),
            'least squares': lambda K, V: np.linalg.lstsq(K, V)[0].T}
cases = {'8 orthonormal keys, 4 writes': dict(num_keys=8, writes=4,
                                              orthonormal=True),
         **{f'{n} keys': dict(num_keys=n) for n in (32, 64, 128, 256)},
         '64 keys, ρ = 0.5': dict(num_keys=64, rho=0.5)}
results = {case: correction_cost(memories, **args)
           for case, args in cases.items()}
for i, measure in enumerate(['squared read error', 'recall']):
    print(f'{measure:28s}', ''.join(f'{name:>15s}' for name in memories))
    for case, result in results.items():
        print(f'{case:28s}', ''.join(f'{result[i][name]:15.2f}'
                                     for name in memories))
```

表中凸显了在线投影的权衡：

- **重绑定（`8 orthonormal keys, 4 writes`）：** `delta` 在 $\beta = 1$ 与 $\beta = 0.5$ 时都达到 $1.00$ 的召回率（平方误差为 $0.00$ 与 $0.33$），而 `additive` 与无权 `least squares` 把每个键上绑定的 4 个值取平均，只有 $0.28$。
- **相关键（`64 keys, ρ = 0.5`）：** 由于每个键都共享一个公共方向，`additive` 把所有值都堆到该共享分量上（平方误差 $5.82$，召回率 $0.54$），而 `delta` 在写入前先减去沿共享方向的预测（$\beta = 1$ 时召回率 $0.77$，$\beta = 0.5$ 时 $0.89$）。
- **拥挤的独立键（`128 keys`、`256 keys`）：** 这里 `delta, β = 1` 的平方误差比 `additive` 更低（$n = 128$ 时为 $1.06$ 对 $1.99$），但最近邻召回率却*更低*（$0.53$ 对 $0.96$）。为什么？因为把旧的读出值压缩向 $\mathbf{0}$，会让它们的平方误差趋近 $\|\mathbf{0} - \mathbf{v}_j\|^2 = 1$，同时又侵蚀了早期对的信号。采用更温和的步长 $\beta = 0.5$ 既能得到更低的平方误差（$0.67$），又能得到高得多的召回率（$0.82$）；这促使我们把 $\beta_t$ 做成依赖输入的门控，使网络可以用 $\beta_t \approx 1$ 覆盖被重绑定的键，而在累积事实时使用更小的 $\beta_t$。

## 门控 DeltaNet

### 衰减与修正

由于 delta 规则只沿当前键 $\mathbf{k}_t$ 修改 $\mathbf{S}_{t-1}$，与近期键正交的方向永远不会自行衰减。*门控 DeltaNet* :cite:`Yang.Kautz.Hatamizadeh.2024` 把依赖输入的标量衰减 $a_t \in (0, 1)$（用于全局遗忘）与 delta 规则的秩一方向更新（用于定向覆盖键）结合起来：

$$
\mathbf{S}_t = a_t\, \mathbf{S}_{t-1}(\mathbf{I} - \beta_t
\mathbf{k}_t\mathbf{k}_t^\top) + \beta_t \mathbf{v}_t \mathbf{k}_t^\top.
$$
:eqlabel:`eq_dn-gated`

两个门各司其职，它们的联合设置让该层有三种方式处理新到的对（:numref:`fig_dn-gate-modes`）。当 $a_t$ 接近零时，该层清空已存储的一切，只保留新的对，这正是话题切换时应有的反应。当 $a_t \approx 1$ 且 $\beta_t = 1$ 时，它替换当前键下的值而不动正交键，正如上面的重绑定实验。当 $a_t \approx 1$ 且 $\beta_t$ 较小时，它只把读出值向新值移动一部分，于是相似键下的多次写入会被平均，而不是最后一次获胜。

![门控 DeltaNet 在其门的三种设置下、于 $2 \times 2$ 记忆上的一步。箭头是沿当前键 $\mathbf{k}_t$（蓝色）与沿一个正交键（紫色）的读出，分别在步前（虚线）与步后（实线）测量。接近零的衰减 $a_t$ 会冲刷记忆，只留下新的对。当 $a_t \approx 1$ 时，写入强度 $\beta_t = 1$ 把 $\mathbf{k}_t$ 下的值替换为 $\mathbf{v}_t$ 且不动另一个键，而较小的 $\beta_t$ 只把读出值向 $\mathbf{v}_t$ 移动一部分。](../img/mdl-modernrnn-gated-delta-modes.svg)
:label:`fig_dn-gate-modes`

### 分块计算

由于转移 $a_t(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top)$ 是一个 $d_k \times d_k$ 矩阵而非标量，朴素的词元级扫描需要以 $O(T d_k^3)$ 的代价做 $d_k \times d_k$ 矩阵乘法。:citet:`Yang.Wang.Zhang.ea.2024` 说明了如何借助 *WY 表示*，以大小为 $m$ 的块来计算 :eqref:`eq_dn-gated`。把 :eqref:`eq_dn-gated` 改写为加性衰减更新 $\mathbf{S}_t = a_t \mathbf{S}_{t-1} + \mathbf{u}_t \mathbf{k}_t^\top$，其中*有效修正值*为 $\mathbf{u}_t = \beta_t(\mathbf{v}_t - a_t \mathbf{S}_{t-1}\mathbf{k}_t)$。在长度为 $m$、从初始状态 $\mathbf{S}_0$ 出发的块内，展开 $a_t \mathbf{S}_{t-1}\mathbf{k}_t = \gamma_t \mathbf{S}_0 \mathbf{k}_t + \sum_{s < t} L_{ts}(\mathbf{k}_s^\top \mathbf{k}_t)\mathbf{u}_s$（其中 $L_{ts} = \prod_{r=s+1}^t a_r$，$\gamma_t = \prod_{r=1}^t a_r$），就得到关于该块修正值 $\mathbf{u}_1, \ldots, \mathbf{u}_m$ 的严格下三角 $m \times m$ 线性方程组：

$$
\mathbf{u}_t + \beta_t \sum_{s < t} L_{ts}\, (\mathbf{k}_s^\top
\mathbf{k}_t)\, \mathbf{u}_s = \beta_t\big(\mathbf{v}_t - \gamma_t
\mathbf{S}_0\mathbf{k}_t\big).
$$

由于右端关于 $\mathbf{S}_0$ 是仿射的，`delta_rule_writes` 可对所有块和所有头并行地求解单位下三角 $m \times m$ 方程组 $\mathbf{M} = \mathbf{I} + \textrm{diag}(\boldsymbol{\beta})\,\textrm{tril}_{-1}(\mathbf{L} \odot \mathbf{K}\mathbf{K}^\top)$（针对两个右端）：$\mathbf{W} = \mathbf{M}^{-1}(\boldsymbol{\beta} \odot \mathbf{V})$ 与 $\mathbf{Z} = \mathbf{M}^{-1}((\boldsymbol{\beta} \odot \boldsymbol{\gamma}) \odot \mathbf{K})$，从而一旦 $\mathbf{S}_0$ 已知，就有 $\mathbf{U} = \mathbf{W} - \mathbf{Z}\mathbf{S}_0^\top$。

```{.python .input #deltanet-chunked-computation-1}
%%tab pytorch
def delta_rule_writes(K, V, beta, log_a):  #@save
    """W and Z with corrected values U = W - Z S_0^T, for every chunk.

    K: (..., m, d_k); V: (..., m, d_v); beta, log_a: (..., m)
    """
    L = d2l.decay_mask(log_a)  # Products of decays within the chunk
    gamma = torch.exp(log_a.cumsum(-1)).unsqueeze(-1)  # Decay since start
    beta = beta.unsqueeze(-1)
    M = torch.eye(K.shape[-2], device=K.device) + (
        beta * L.tril(-1) * (K @ K.mT))  # Lower triangular
    W = torch.linalg.solve_triangular(M, beta * V, upper=False)
    Z = torch.linalg.solve_triangular(M, beta * gamma * K, upper=False)
    return W, Z
```

```{.python .input #deltanet-chunked-computation-1}
%%tab jax
def delta_rule_writes(K, V, beta, log_a):  #@save
    """W and Z with corrected values U = W - Z S_0^T, for every chunk.

    K: (..., m, d_k); V: (..., m, d_v); beta, log_a: (..., m)
    """
    L = d2l.decay_mask(log_a)  # Products of decays within the chunk
    gamma = jnp.exp(log_a.cumsum(-1))[..., None]  # Decay since start
    beta = beta[..., None]
    M = jnp.eye(K.shape[-2]) + (
        beta * jnp.tril(L, -1) * (K @ K.mT))  # Lower triangular
    W = jax.scipy.linalg.solve_triangular(M, beta * V, lower=True)
    Z = jax.scipy.linalg.solve_triangular(M, beta * gamma * K, lower=True)
    return W, Z
```

把 $\mathbf{U} = \mathbf{W} - \mathbf{Z}\mathbf{S}_0^\top$ 代入块末状态 $\mathbf{S}_m = \gamma_m \mathbf{S}_0 + \mathbf{U}^\top \mathbf{D}\mathbf{K}$（其中 $\mathbf{D}$ 是到块末为止各衰减构成的对角矩阵），就把块转移表示成跨 $T / m$ 个块的仿射矩阵递推：

$$
\mathbf{S}_m = \mathbf{S}_0 \mathbf{A} + \mathbf{W}^\top \mathbf{D}
\mathbf{K}, \qquad \mathbf{A} = \gamma_m \mathbf{I} - \mathbf{Z}^\top
\mathbf{D} \mathbf{K}.
$$

在 $T / m$ 个块上扫描 $(\mathbf{A}, \mathbf{W}^\top \mathbf{D}\mathbf{K})$ 只需 $(T/m) d_k^3$ 次运算（当 $m \approx d_k$ 时与块内 $O(T d_k^2)$ 的矩阵乘法相当），随后用一次批量矩阵乘法即可得到 $\mathbf{U} = \mathbf{W} - \mathbf{Z}\mathbf{S}_0^\top$ 与全部输出 $\mathbf{Y}$。

```{.python .input #deltanet-chunked-computation-2}
%%tab pytorch
def chunked_delta_rule(Q, K, V, beta, log_a, chunk_size):  #@save
    """Outputs y_t = S_t q_t of the gated delta rule, computed in chunks.

    Q, K: (batch_size, T, d_k); V: (batch_size, T, d_v);
    beta, log_a: (batch_size, T)
    """
    B, T, m = Q.shape[0], Q.shape[1], chunk_size
    Q, K, V = (X.reshape(B, T // m, m, -1) for X in (Q, K, V))
    beta, log_a = beta.reshape(B, T // m, m), log_a.reshape(B, T // m, m)
    W, Z = delta_rule_writes(K, V, beta, log_a)
    L, cum = d2l.decay_mask(log_a), log_a.cumsum(-1)
    # Each chunk maps the memory S at its start to S A + W^T D K at its end
    to_end = torch.exp(cum[..., -1:] - cum).unsqueeze(-1)
    I = torch.eye(K.shape[-1], device=K.device)
    A = torch.exp(cum[..., -1, None, None]) * I - (Z * to_end).mT @ K
    def combine(earlier, later):  # A scan over chunks, with matrix products
        (A1, W1), (A2, W2) = earlier, later
        return A1 @ A2, W1 @ A2 + W2
    W_end = d2l.associative_scan(combine, (A, (W * to_end).mT @ K))[1]
    S = torch.cat([torch.zeros_like(W_end[:, :1]), W_end[:, :-1]], 1)
    U = W - Z @ S.mT  # Corrected values, with the memory at each start
    Y = torch.exp(cum).unsqueeze(-1) * (Q @ S.mT) + (L * (Q @ K.mT)) @ U
    return Y.reshape(B, T, -1)
```

```{.python .input #deltanet-chunked-computation-2}
%%tab jax
def chunked_delta_rule(Q, K, V, beta, log_a, chunk_size):  #@save
    """Outputs y_t = S_t q_t of the gated delta rule, computed in chunks.

    Q, K: (batch_size, T, d_k); V: (batch_size, T, d_v);
    beta, log_a: (batch_size, T)
    """
    B, T, m = Q.shape[0], Q.shape[1], chunk_size
    Q, K, V = (X.reshape(B, T // m, m, -1) for X in (Q, K, V))
    beta, log_a = beta.reshape(B, T // m, m), log_a.reshape(B, T // m, m)
    W, Z = delta_rule_writes(K, V, beta, log_a)
    L, cum = d2l.decay_mask(log_a), log_a.cumsum(-1)
    # Each chunk maps the memory S at its start to S A + W^T D K at its end
    to_end = jnp.exp(cum[..., -1:] - cum)[..., None]
    I = jnp.eye(K.shape[-1])
    A = jnp.exp(cum[..., -1, None, None]) * I - (Z * to_end).mT @ K
    def combine(earlier, later):  # A scan over chunks, with matrix products
        (A1, W1), (A2, W2) = earlier, later
        return A1 @ A2, W1 @ A2 + W2
    W_end = jax.lax.associative_scan(combine, (A, (W * to_end).mT @ K),
                                     axis=1)[1]
    S = jnp.concatenate([jnp.zeros_like(W_end[:, :1]), W_end[:, :-1]], 1)
    U = W - Z @ S.mT  # Corrected values, with the memory at each start
    Y = jnp.exp(cum)[..., None] * (Q @ S.mT) + (L * (Q @ K.mT)) @ U
    return Y.reshape(B, T, -1)
```

为了验证 `chunked_delta_rule`，我们先实现逐词元的串行参考实现 `delta_rule_recurrent`：

```{.python .input #deltanet-chunked-computation-4}
%%tab pytorch
def delta_rule_recurrent(Q, K, V, beta, a):
    """The same outputs, one step at a time."""
    S, outputs = Q.new_zeros(V.shape[-1], K.shape[-1]), []
    for q, k, v, b, a_t in zip(Q, K, V, beta, a):
        S = a_t * S
        S = S + b * torch.outer(v - S @ k, k)
        outputs.append(S @ q)
    return torch.stack(outputs)
```

```{.python .input #deltanet-chunked-computation-4}
%%tab jax
def delta_rule_recurrent(Q, K, V, beta, a):
    """The same outputs, one step at a time."""
    def step(S, inputs):
        q, k, v, b, a_t = inputs
        S = a_t * S
        S = S + b * jnp.outer(v - S @ k, k)
        return S, S @ q
    S = jnp.zeros((V.shape[-1], K.shape[-1]))
    return jax.lax.scan(step, S, (Q, K, V, beta, a))[1]
```

现在我们在长度为 $T = 256$、键为单位归一化的随机序列上，把块大小 $m \in \{16, 64\}$ 的 `chunked_delta_rule` 与 `delta_rule_recurrent` 做对比：

```{.python .input #deltanet-chunked-computation-3}
%%tab pytorch
gen = torch.Generator().manual_seed(0)  # Local: later training stays unseeded
T, d_k, d_v = 256, 32, 32
Q, V = torch.randn(T, d_k, generator=gen), torch.randn(T, d_v, generator=gen)
K = F.normalize(torch.randn(T, d_k, generator=gen), dim=-1)
beta = torch.rand(T, generator=gen)
a = 0.8 + 0.19 * torch.rand(T, generator=gen)
Y = delta_rule_recurrent(Q, K, V, beta, a)
for m in [16, 64]:
    Y_chunked = chunked_delta_rule(Q[None], K[None], V[None], beta[None],
                                   torch.log(a)[None], m)[0]
    print(f'chunk size {m}: relative deviation '
          f'{(Y_chunked - Y).abs().max() / Y.abs().max():.1e}')
```

```{.python .input #deltanet-chunked-computation-3}
%%tab jax
T, d_k, d_v = 256, 32, 32
keys = jax.random.split(jax.random.key(0), 5)
Q = jax.random.normal(keys[0], (T, d_k))
V = jax.random.normal(keys[1], (T, d_v))
K = jax.random.normal(keys[2], (T, d_k))
K = K / jnp.linalg.norm(K, axis=-1, keepdims=True)
beta = jax.random.uniform(keys[3], (T,))
a = 0.8 + 0.19 * jax.random.uniform(keys[4], (T,))
with jax.default_matmul_precision('highest'):  # Full float32, not TF32
    Y = delta_rule_recurrent(Q, K, V, beta, a)
    for m in [16, 64]:
        Y_chunked = chunked_delta_rule(Q[None], K[None], V[None], beta[None],
                                       jnp.log(a)[None], m)[0]
        print(f'chunk size {m}: relative deviation '
              f'{jnp.abs(Y_chunked - Y).max() / jnp.abs(Y).max():.1e}')
```

分块算法与词元级递推的相对误差约为 $10^{-7}$，二者一致。

### 该层

`GatedDeltaNet` 继承 `d2l.GatedLinearAttention`（:numref:`sec_matrix-state`），只增加了写入强度投影 `W_beta`（每个头 $\beta_{t,h} = \sigma(\mathbf{w}_{\beta,h}^\top \mathbf{x}_t + b_{\beta,h}) \in (0, 1)$），并重写 `memory` 以调用 `chunked_delta_rule`。其余组件（宽度为 4 的因果卷积、$\ell_2$ 归一化的查询与键、逐头的标量衰减、RMS 头归一化以及 SiLU 输出门）完全相同。

```{.python .input #deltanet-the-layer}
%%tab pytorch
class GatedDeltaNet(d2l.GatedLinearAttention):  #@save
    """Gated linear attention whose memory is written by the delta rule."""
    def __init__(self, num_hiddens, num_heads, chunk_size=32, conv_width=4,
                 timescales=(4, 256)):
        super().__init__(num_hiddens, num_heads, chunk_size, conv_width,
                         timescales)
        self.W_beta = nn.Linear(num_hiddens, num_heads)  # Write strength
        d2l.init_lecun(self.W_beta)

    def memory(self, X, Q, K, V, log_a):
        beta = d2l.heads_to_batch(torch.sigmoid(self.W_beta(X)),
                                  self.num_heads).squeeze(-1)
        return chunked_delta_rule(Q, K, V, beta, log_a, self.chunk_size)
```

```{.python .input #deltanet-the-layer}
%%tab jax
class GatedDeltaNet(d2l.GatedLinearAttention):  #@save
    """Gated linear attention whose memory is written by the delta rule."""
    def __init__(self, num_hiddens, num_heads, chunk_size=32, conv_width=4,
                 timescales=(4, 256), *, rngs):
        super().__init__(num_hiddens, num_heads, chunk_size, conv_width,
                         timescales, rngs=rngs)
        self.W_beta = nnx.Linear(num_hiddens, num_heads, rngs=rngs)

    def memory(self, X, Q, K, V, log_a):
        beta = d2l.heads_to_batch(jax.nn.sigmoid(self.W_beta(X)),
                                  self.num_heads)[..., 0]
        return chunked_delta_rule(Q, K, V, beta, log_a, self.chunk_size)
```

### 重绑定

训练好的 `GatedDeltaNet` 层能否在 `GatedLinearAttention` 力所不及之处覆盖被重绑定的键？我们在 `d2l.associative_recall` 上测试单块 `SeqLM`（$d = 64$，4 个维度为 16 的头，初始衰减时间尺度 $[256, 2048]$），其中 16 个键从 128 个中抽取、值从 16 个中抽取，且 16 个键里有 8 个在初次绑定仅仅 2 次写入之后就被重绑定到新值（`num_rebound=8, gap=2`）。让间隔保持很短，可确保两次绑定年龄几乎相同，于是基于年龄的全局衰减无法轻易把新值与过时值分开，除非连只写过一次的键也一并遗忘。（我们使用单块，是因为双块加性模型可以跨深度近似一步 delta；见练习 :exref:`ex_dn-rebinding`。）

```{.python .input #deltanet-rebinding-1}
%%tab pytorch
def rebinding_model(layer, num_hiddens=64, num_heads=4,
                    vocab_size=16 + 128 + 1):
    """One block of `layer`; tokens: 16 values, 128 keys, the filler."""
    return d2l.SeqLM(vocab_size, num_hiddens, [layer(
        num_hiddens, num_heads, chunk_size=16, timescales=(256, 2048))])
```

```{.python .input #deltanet-rebinding-1}
%%tab jax
def rebinding_model(layer, num_hiddens=64, num_heads=4,
                    vocab_size=16 + 128 + 1):
    """One block of `layer`; tokens: 16 values, 128 keys, the filler."""
    rngs = nnx.Rngs(d2l.get_key())  # A new initialization each call
    return d2l.SeqLM(vocab_size, num_hiddens, [layer(
        num_hiddens, num_heads, chunk_size=16, timescales=(256, 2048),
        rngs=rngs)], rngs=rngs)
```

我们用 `recall_by_kind` 把重绑定键（`rebound`）上的准确率与只写过一次的键（`~rebound`）上的准确率分开，在 16 对的重绑定任务上各训练 `GatedLinearAttention` 与 `GatedDeltaNet` 的两个随机种子：

```{.python .input #deltanet-rebinding-2}
%%tab pytorch, jax
def recall_by_kind(model, X, Y, rebound):
    """Recall on the queries for keys written twice and for keys written
    once; a label of -1 matches no prediction."""
    accuracy = lambda mask: float(d2l.query_accuracy(
        model, X, np.where(mask, Y, -1))) / mask.mean()
    return accuracy(rebound), accuracy(~rebound)

task = dict(num_keys=128, num_values=16, num_rebound=8, gap=2)
test = d2l.associative_recall(np.random.default_rng(1), 2048, 16,
                              num_steps=64, **task)
print(f'{"":24s}{"parameters":>12s}{"written twice":>16s}'
      f'{"written once":>16s}')
for name, layer in (('gated linear attention', d2l.GatedLinearAttention),
                    ('Gated DeltaNet', d2l.GatedDeltaNet)):
    models = [rebinding_model(layer) for _ in range(2)]  # Two runs
    for model in models:
        d2l.train_recall(model, pairs=(16,), **task)
    twice, once = zip(*[recall_by_kind(model, *test) for model in models])
    print(f'{name:24s}{d2l.num_params(models[0]):12,d}'
          f'{twice[0]:11.3f} {twice[1]:.3f}{once[0]:11.3f} {once[1]:.3f}')
```

加入这个含 260 个参数的 `W_beta` 头，把重绑定键上的召回率从约 $0.9$（`gated linear attention`）提升到 $0.96$ 及以上（`Gated DeltaNet`），使重绑定键与只写过一次的键相差不到约 $2$ 个百分点。

### 状态跟踪
:label:`subsec_dn-state-tracking`

到目前为止的每个实验都要求记忆存下某样东西，之后再取回。另一种不同的要求是*跟踪*一个每个词元都可能改变的状态：一系列交换之后球藏在哪个杯子下、一个引号是否处于打开状态，或者在最简单的情形下，至今读到的 1 的个数是奇数还是偶数。奇偶性只需一个比特的状态：遇到 1 就翻转它，遇到 0 就保持不变。没有什么需要长期保存，但也不能跳过任何一步，因为漏掉一个比特就会让之后的所有答案都出错。

GRU 解决这个任务的方式就像一段程序。它的门能看到前一状态 $\mathbf{h}_{t-1}$，因此一步就能算出“若输入为 1 则翻转”。本章的线性递推为了并行训练放弃了这一点：它们的衰减和写入只依赖输入（:numref:`sec_linear-recurrence`）。要翻转一个已存的比特，这类递推必须把状态的某个坐标乘以一个负数，而 minGRU 的衰减 $\mathbf{z}_t \in (0, 1)$ 只能缩小坐标，永远无法改变其符号。只要写入强度是 sigmoid，delta 规则就受同样的限制，因为此时转移 :eqref:`eq_dn-transition` 沿键方向的特征值为 $1 - \beta_t \in (0, 1)$。当 $\beta_t \in (0, 2)$ 时，特征值可以到达 $-1$。若某层在每遇到一个 1 时，就在某个固定键 $\mathbf{k}$ 下以 $\beta_t = 2$ 写入值 $\mathbf{v}$，遇到 0 时不写入，那么每遇到 1，它的读出就改变 $\mathbf{S}_t\mathbf{k} = 2\mathbf{v} - \mathbf{S}_{t-1}\mathbf{k}$。从空记忆出发，读出在 $2\mathbf{v}$ 与 $\mathbf{0}$ 之间交替，这正是奇偶性。

那么这套构造是存在的，但训练能找到它吗？我们训练一个两层、宽度 64 的 `d2l.SeqLM`（:citet:`Grazzi.Siems.Franke.ea.2025` 在本任务中使用的深度），在 64 位的随机串上要求它在每一步输出截至当时的比特奇偶性。随后我们在 256 位的串上测试它，这能把真正学会规则的模型与只拟合了训练长度的模型区分开。四种混合器同台竞争：GRU、minGRU、`GatedDeltaNet`，以及 `GatedDeltaNetReflect`——后者把写入强度的 sigmoid 加倍，其余完全相同。如果上面的论证正确，GRU 与 $\beta_t \in (0, 2)$ 的那一层应在每个位置都正确，包括超出训练长度的位置；而 minGRU 与 sigmoid 型 delta 规则应当失败，并在串长超过训练长度后跌到 $0.5$ 的随机水平。

```{.python .input #deltanet-state-tracking-1}
%%tab pytorch
class GatedDeltaNetReflect(d2l.GatedDeltaNet):
    """Gated DeltaNet with write strengths in (0, 2), so that the transition
    can reflect the memory along the key."""
    def memory(self, X, Q, K, V, log_a):
        beta = 2 * d2l.heads_to_batch(torch.sigmoid(self.W_beta(X)),
                                      self.num_heads).squeeze(-1)
        return chunked_delta_rule(Q, K, V, beta, log_a, self.chunk_size)

def running_parity(rng, batch_size, num_steps):
    """Random bits and, at every step, the parity of the bits so far."""
    X = rng.integers(0, 2, (batch_size, num_steps))
    return X, np.cumsum(X, 1) % 2

def train_parity(model, num_updates=1000):
    """Train on strings of 64 bits; return the accuracy on positions 1-64
    and on positions 65-256 of new strings of 256 bits."""
    rng = np.random.default_rng()
    model.to(d2l.try_gpu())
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2,
                                  weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda t: (
        d2l.cosine_warmup(t, num_updates, num_updates // 10)))
    d2l.train_queries(model, lambda step: running_parity(rng, 128, 64),
                      num_updates, optimizer, scheduler)
    X, Y = running_parity(np.random.default_rng(1), 1024, 256)
    return (float(d2l.query_accuracy(model, X[:, :64], Y[:, :64])),
            float(d2l.query_accuracy(model, X, Y[:, 64:])))

d = 64  # Width; the delta rules have 4 heads of size 16
parity_mixers = {
    'GRU': lambda: d2l.Recurrent(d2l.init_lecun(
        nn.GRU(d, d, batch_first=True))),
    'minGRU': lambda: d2l.MinGRU(d, d),
    'Gated DeltaNet': lambda: d2l.GatedDeltaNet(
        d, 4, chunk_size=32, timescales=(256, 2048)),
    'Gated DeltaNet, 2σ': lambda: GatedDeltaNetReflect(
        d, 4, chunk_size=32, timescales=(256, 2048))}

def parity_model(mixer):  # Tokens and outputs: the bits 0 and 1
    return d2l.SeqLM(2, d, [mixer(), mixer()])  # Two blocks
```

```{.python .input #deltanet-state-tracking-1}
%%tab jax
class GatedDeltaNetReflect(d2l.GatedDeltaNet):
    """Gated DeltaNet with write strengths in (0, 2), so that the transition
    can reflect the memory along the key."""
    def memory(self, X, Q, K, V, log_a):
        beta = 2 * d2l.heads_to_batch(jax.nn.sigmoid(self.W_beta(X)),
                                      self.num_heads)[..., 0]
        return chunked_delta_rule(Q, K, V, beta, log_a, self.chunk_size)

def running_parity(rng, batch_size, num_steps):
    """Random bits and, at every step, the parity of the bits so far."""
    X = rng.integers(0, 2, (batch_size, num_steps))
    return X, np.cumsum(X, 1) % 2

def train_parity(model, num_updates=1000):
    """Train on strings of 64 bits; return the accuracy on positions 1-64
    and on positions 65-256 of new strings of 256 bits."""
    rng = np.random.default_rng()
    schedule = lambda t: 1e-2 * d2l.cosine_warmup(t, num_updates,
                                                  num_updates // 10)
    optimizer = nnx.Optimizer(model, optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(schedule, weight_decay=0.01)), wrt=nnx.Param)
    X, Y = running_parity(np.random.default_rng(1), 1024, 256)
    with jax.default_matmul_precision('highest'):  # Full float32, not TF32
        d2l.train_queries(model, lambda step: running_parity(rng, 128, 64),
                          num_updates, optimizer)
        return (float(d2l.query_accuracy(model, X[:, :64], Y[:, :64])),
                float(d2l.query_accuracy(model, X, Y[:, 64:])))

d = 64  # Width; the delta rules have 4 heads of size 16
lecun = nnx.initializers.lecun_normal()  # For the recurrent matrix
parity_mixers = {
    'GRU': lambda rngs: nnx.RNN(nnx.GRUCell(
        d, d, recurrent_kernel_init=lecun, rngs=rngs), unroll=8),
    'minGRU': lambda rngs: d2l.MinGRU(d, d, rngs=rngs),
    'Gated DeltaNet': lambda rngs: d2l.GatedDeltaNet(
        d, 4, chunk_size=32, timescales=(256, 2048), rngs=rngs),
    'Gated DeltaNet, 2σ': lambda rngs: GatedDeltaNetReflect(
        d, 4, chunk_size=32, timescales=(256, 2048), rngs=rngs)}

def parity_model(mixer):  # Tokens and outputs: the bits 0 and 1
    rngs = nnx.Rngs(d2l.get_key())  # A new initialization each call
    return d2l.SeqLM(2, d, [mixer(rngs), mixer(rngs)],  # Two blocks
                     rngs=rngs)
```

我们为每种混合器训练两次，并报告在位置 1–64（训练中见过的长度）与位置 65–256 上的准确率：

```{.python .input #deltanet-state-tracking-2}
%%tab pytorch, jax
print(f'{"":24s}{"positions 1-64":>16s}{"65-256":>12s}')
for name, mixer in parity_mixers.items():
    (a, b), (c, e) = [train_parity(parity_model(mixer)) for _ in range(2)]
    print(f'{name:24s}{a:11.2f}/{c:.2f}{b:7.2f}/{e:.2f}')
```

在两次运行中，GRU 在训练长度之内与之外都于每个位置正确。minGRU 与 sigmoid 型 delta 规则则不然。在前 64 个位置上它们高于随机水平——minGRU 略高于 $0.5$，Gated DeltaNet 约为 $0.75$ 到 $0.8$——但两者都没有学会规则：越过位置 64 后，二者都只答对 $0.50$，相当于掷硬币。把写入强度加倍改变了这一点。`GatedDeltaNetReflect` 在训练长度上达到 $1.00$，并把该准确率保持到 256 位。这是典型结果，而非运气好的两次运行：在另外约五十次运行中，除一次外都以这种方式泛化，而那一次例外在位置 64 之后仍取得了约 $0.9$ 的准确率。可见线性并不是障碍。线性递推放弃的是依赖状态的更新，而矩阵记忆能否照样跟踪状态，取决于其转移特征值的取值范围。minGRU 既没有负特征值，也没有能看到自身状态的门。第二块并不能补上缺失的符号，于是模型失败。

不过这种反射很脆弱。加倍的 sigmoid 只能逼近 $\beta_t = 2$，因此每次翻转也会稍微缩小已存的比特，未能达到 2 的运行会在长串上损失准确率（练习 :exref:`ex_dn-parity`）。更难的状态跟踪——比如在多次交换中跟踪几个杯子——每个词元需要不止一次反射。

## 记忆即回归

退一步看，本章的每一种矩阵记忆，以及 softmax 注意力，都可以理解为在读取序列的过程中即时拟合一个从键 $\mathbf{K}_t \in \mathbb{R}^{t \times d_k}$ 到值 $\mathbf{V}_t \in \mathbb{R}^{t \times d_v}$ 的回归预测器 :cite:`Wang.Shi.Fox.2025`。$\sum_{s \le t} \|\mathbf{S}\mathbf{k}_s - \mathbf{v}_s\|^2$ 的精确线性最小二乘解为：

$$
\mathbf{S}_t^\star = \mathbf{V}_t^\top \mathbf{K}_t\,
(\mathbf{K}_t^\top \mathbf{K}_t)^{-1},
$$
:eqlabel:`eq_dn-least-squares`

其中当 $t < d_k$ 时，$(\mathbf{K}_t^\top \mathbf{K}_t)^{-1}$ 由伪逆代替。来看 :eqref:`eq_dn-least-squares` 的两个因子（:numref:`tab_dn-regression`）：

- **线性注意力**只保留第一个因子，即未归一化的互矩 $\mathbf{V}_t^\top \mathbf{K}_t = \sum_{s \le t} \mathbf{v}_s \mathbf{k}_s^\top$，而略去了对重叠键做去相关的 Gram 逆 $(\mathbf{K}_t^\top \mathbf{K}_t)^{-1}$。
- **delta 规则**每个词元朝 :eqref:`eq_dn-least-squares` 走一步在线随机梯度，而 **Gated DeltaNet** 在每步之前加入权重衰减（$a_t < 1$）。把显式梯度步替换为近端隐式步 $\arg\min_{\mathbf{S}} \frac{1}{2}\|\mathbf{S} - \mathbf{S}_{t-1}\|^2 + \frac{\beta_t}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$，就得到 Longhorn :cite:`Liu.Wang.Wu.ea.2024` 的归一化步长 $\beta_t / (1 + \beta_t\|\mathbf{k}_t\|^2)$（练习 :exref:`ex_dn-implicit`）；而显式携带 $(\mathbf{K}_t^\top \mathbf{K}_t + \lambda\mathbf{I})^{-1}$ 则得到递归最小二乘（练习 :exref:`ex_dn-rls`）。
- **softmax 注意力**在查询时对所有已存对执行*非参数*的 Nadaraya–Watson 核回归（:numref:`sec_attention-pooling`），避免了参数化压缩，代价是需要 $O(t)$ 的 KV 缓存。

精确拟合也可以每次一对地保持最新。每一对都以秩一项 $\mathbf{k}_t\mathbf{k}_t^\top$ 改变 $\mathbf{K}_t^\top \mathbf{K}_t$，因此 Sherman–Morrison 公式（:numref:`subsec_mdl-block-matrices`）无需重新求逆就能更新逆矩阵。这就是递归最小二乘。它在记忆之外还携带一个大小为 $d_k \times d_k$ 的第二状态（练习 :exref:`ex_dn-rls`）。

:记忆即对已读各对的回归。
:label:`tab_dn-regression`

| 记忆 | 拟合什么 | 如何做 | 状态 |
| :-- | :-- | :-- | :-- |
| softmax 注意力 | 所有值的核加权平均 | 查询时 | 所有对 |
| 线性注意力 | $\mathbf{V}^\top\mathbf{K}$，不含键修正的最小二乘 | 每对一次加法 | $d_v \times d_k$ |
| 门控线性注意力 | 同上，但偏向较新的对 | 每对一次加法 | $d_v \times d_k$ |
| delta 规则 | 近似最小二乘 | 每对一步梯度 | $d_v \times d_k$ |
| 门控 DeltaNet | 带权重衰减的近似最小二乘 | 每对一步梯度 | $d_v \times d_k$ |

在所有这些架构中，学习都在两个时间尺度上进行：状态 $\mathbf{S}_t$ 的*快速权重*在前向传播中拟合当前上下文的键--值关联，而网络的*慢速权重*（$\mathbf{W}_{qkv}, \mathbf{W}_a, \mathbf{W}_\beta, \ldots$）则通过反向传播跨序列训练，以产生让这种在线拟合有效的键、值、查询与步长。然而，即便写入规则最优，一个 $d_v \times d_k$ 矩阵的秩与比特容量也都是有限的；:numref:`sec_hybrids` 度量了这一硬性上限，并展示了穿插少量全注意力层如何提升它。

## 小结

由于加性矩阵记忆把对同一个键的每次写入都叠加起来，查询一个被重绑定的键会返回其新旧值之和。delta 规则在写入之前先读出当前预测 $\mathbf{S}_{t-1}\mathbf{k}_t$，只加入误差修正 $\beta_t(\mathbf{v}_t - \mathbf{S}_{t-1}\mathbf{k}_t)\mathbf{k}_t^\top$——这是在 $\frac{1}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$ 上的一步在线梯度下降，其转移 $\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top$ 沿 $\mathbf{k}_t$ 选择性地收缩记忆。每当键被重绑定或相互相关时，定向抹除都优于加性写入；但当大量随机键重叠时，激进的抹除（$\beta_t = 1$）会侵蚀早先的信号。`GatedDeltaNet` 把依赖输入的写入强度 $\beta_t$ 与逐头的标量衰减 $a_t$ 配对，并通过下三角求解（`delta_rule_writes`）与块级扫描（`chunked_delta_rule`）在并行块中计算该递推，在联想召回上可靠地找回被重绑定的键。

## 练习

1. **顺序无关。** 证明一串写入之后的加性记忆
   与写入的先后顺序无关。由此得出：无论读出规则多么巧妙，
   都无法仅凭加性记忆找回同一个键下写入的 $R$ 个值中
   最新的那一个；并计算当这 $R$ 个值互不相同时
   最好的规则能达到的召回率。
   当码本从 32 个值增大到 1,024 个值时，八次写入之后
   测得的召回率会如何变化，为什么？
   :exlabel:`ex_dn-order`

1. [code] **用衰减代替修正。** 给 `overwrite_recall` 的加性写入
   加一个恒定衰减，$\mathbf{S} \leftarrow a\mathbf{S} +
   \mathbf{v}\mathbf{k}^\top$。
    1. 对 $R = 2, 4, 8$，求使最新值至少在 95% 的情况下被召回的
       最大衰减 $a$。为什么答案取决于同一个键的两次写入之间
       隔了多少次写入，又为什么在这个测试中更小的衰减从不会
       带来坏处？
    1. 现在把正交归一键换成宽度 64 下的 16 个随机单位键。像前面那样
       把其中 8 个重写 $R$ 次，另外 8 个只在开头写一次，最后再度量两类
       键的召回率。
       哪种写入规则能同时适用于两类键？
   :exlabel:`ex_dn-decay`

1. **隐式步。** 证明
   $\tfrac{1}{2}\|\mathbf{S} - \mathbf{S}_{t-1}\|^2 +
   \tfrac{\beta}{2}\|\mathbf{S}\mathbf{k} - \mathbf{v}\|^2$ 的最小值点为
   $\mathbf{S}_{t-1} - \frac{\beta}{1 + \beta\|\mathbf{k}\|^2}
   (\mathbf{S}_{t-1}\mathbf{k} - \mathbf{v})\mathbf{k}^\top$。（提示：令
   梯度为零，并把结果乘以 $\mathbf{k}$ 以先求出
   $\mathbf{S}\mathbf{k}$。）给出其转移的特征值，
   并证明只有当
   $\beta \to \infty$ 时，该步才会精确召回新对。
   :exlabel:`ex_dn-implicit`

1. [code] **递归最小二乘。** 正则化最小二乘拟合
   在 $\lambda \to 0$ 时趋近 :eqref:`eq_dn-least-squares`；只要记忆还保存
   $\mathbf{P}_t =
   (\mathbf{K}_t^\top \mathbf{K}_t + \lambda\mathbf{I})^{-1}$，就能一次一对地更新。
    1. 使用
       :numref:`subsec_mdl-block-matrices` 的 Sherman–Morrison 公式，推导在加入
       一个新对之后 $\mathbf{P}_t$ 与 $\mathbf{S}_t$ 的更新，并证明
       $\mathbf{S}_t$ 的更新是一条 delta 规则，它沿
       $\mathbf{P}_t\mathbf{k}_t$ 而不是沿 $\mathbf{k}_t$ 写入。那么此时状态保存了
       多少个数？作为对比，delta 规则只保存
       $d_v d_k$ 个。
    1. 实现它，并在覆盖测试上把它与 delta 规则做对比。为什么递归最小二乘
       作为所有对的最佳拟合，对最新值的召回反而很差？
       怎样才能修正这一点？
   :exlabel:`ex_dn-rls`

1. [code] **奇偶性。** ● `GatedDeltaNet` 的写入强度是 sigmoid，
   所以其转移沿键方向的特征值 $1 - \beta_t$ 落在
   $(0, 1)$ 内。若把 $\sigma(\cdot)$ 换成 $2\sigma(\cdot)$，它就落在
   $(-1, 1)$ 内。
    1. 即便如此，训练出的层也只能逼近 $\beta_t = 2$。在
       :numref:`subsec_dn-state-tracking` 的奇偶性构造中，在每个被计数
       的词元上取 $\beta = 2 - \epsilon$，并证明在 $n$ 个被计数的词元之后，
       读出为
       $\big(1 - (\epsilon - 1)^n\big)\mathbf{v}$。奇数次计数与偶数次计数之后
       的读出之间的差异以多快的速度缩小？
       对 $\epsilon = 0.01$，在多少个被计数的词元之后它低于 $\|\mathbf{v}\|$
       的 1%？
       这对有限精度的读出又意味着什么？
    1. :numref:`subsec_dn-state-tracking` 在四倍于训练长度的串上
       测试了它的模型。再次训练 `Gated DeltaNet, 2σ`，并在
       1,024 位与 4,096 位的串上测试它。准确率从哪个长度开始
       下降，该长度又是否与你对
       第一部分的回答一致？
   :exlabel:`ex_dn-parity`

1. [code] **通往重绑定的其他路径。** 重绑定实验固定了
   三个选择，好让只有写入规则能修正值。请逐一放宽它们，
   并解释每一个结果。
    1. 通过重写门控线性注意力的方法 `decays`（它返回 $\log a_t$）
       使其返回同形状的零，从而关掉它的衰减，让每个 $a_t = 1$，
       然后重新训练。它在被重写的键上与只写过一次的键上的
       召回率如何变化？
    1. 恢复衰减，并让每次重写都发生在之后的任意位置（`task` 中
       设 `gap=None`）。两层的差距会缩小吗？请结合
       两个值的年龄来解释。
    1. 用两个块而非一个块来训练这两层。两个加性层如何
       协同修正一个值？
   :exlabel:`ex_dn-rebinding`

[Discussions](https://d2l.discourse.group/t/36784)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §12.7]{.kicker}

Delta 规则与门控 DeltaNet<br>**先读后写的误差修正 · Householder 投影几何 · 分块 WY 三角求解 · 记忆即在线回归**
:::
:::

::: {.slide title="加性矩阵记忆为何在重绑定键上失效"}
[动机]{.kicker}

程序与叙事不断更新状态（`rate = 0.05` $\to$ `rate = 0.07`，或一个角色从巴黎前往罗马）。当单位键 $\mathbf{k}$ 被写入 $R$ 次、值分别为 $\mathbf{v}^{(1)}, \ldots, \mathbf{v}^{(R)}$ 时，加性记忆返回它们的无权叠加：

$$\mathbf{S}\mathbf{k} = \mathbf{v}^{(1)} + \mathbf{v}^{(2)} + \cdots + \mathbf{v}^{(R)}$$

在 $\mathbb{R}^{64}$ 中测试 $8$ 个相互正交归一的键（跨键干扰为零），每个键写 $R \in \{1, 2, 4, 8\}$ 次：

@!deltanet-a-key-written-twice-1

::: {.d2l-note .warn}
即便维度比键多 $8\times$，对最新值的加性召回也会在 $R = 2$ 时跌到掷硬币水平（$0.51$），在 $R = 8$ 时跌到 $0.21$。全局衰减 $a_t < 1$ 只能通过不加区分地让*所有*键老化来淡出旧值。
:::
:::

::: {.slide title="Delta 规则：召回损失上的一步在线梯度"}
[先读后写]{.kicker}

::: {.cols .vc}
::: {.col}
$$\ell_t(\mathbf{S}) = \tfrac{1}{2}\,\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2 \implies \mathbf{S}_t = \mathbf{S}_{t-1} + \beta_t(\mathbf{v}_t - \mathbf{S}_{t-1}\mathbf{k}_t)\mathbf{k}_t^\top$$

- **先读后写：** 先读出预测 $\hat{\mathbf{v}}_t = \mathbf{S}_{t-1}\mathbf{k}_t$，再写入缩放后的误差残差 $\beta_t(\mathbf{v}_t - \hat{\mathbf{v}}_t)\mathbf{k}_t^\top$。
- **$\beta_t = 1$ 时的精确替换：** 当 $\|\mathbf{k}_t\| = 1$ 时，一步即得 $\mathbf{S}_t \mathbf{k}_t = \mathbf{v}_t$。
:::

::: {.col .fig}
@fig:ch12-mrnn-delta-read-before-write
:::
:::
:::

::: {.slide title="Delta 转移矩阵的投影几何"}
[定向抹除]{.kicker}

::: {.cols .vc}
::: {.col}
把 $\mathbf{S}_{t-1}$ 从 delta 更新中提出，即可看到右乘的状态转移矩阵：

$$\mathbf{S}_t = \mathbf{S}_{t-1}(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top) + \beta_t \mathbf{v}_t \mathbf{k}_t^\top$$

对于单位键 $\|\mathbf{k}_t\| = 1$，$\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top$ 在 $(d_k - 1)$ 维子空间 $\mathbf{k}_t^\perp$ 上的特征值为 **$1$**，沿 $\mathbf{k}_t$ 的特征值为 **$1 - \beta_t$**：

- **$\beta_t = 0$：** 恒等 $\mathbf{I}$（记忆不变）。
- **$\beta_t \in (0, 1)$：** 沿 $\mathbf{k}_t$ 的部分收缩。
- **$\beta_t = 1$：** 正交投影 $\mathbf{I} - \mathbf{k}_t\mathbf{k}_t^\top$（写入 $\mathbf{v}_t \mathbf{k}_t^\top$ 之前先彻底抹去 $\mathbf{k}_t$）。
- **$\beta_t = 2$：** Householder 反射 $\mathbf{I} - 2\mathbf{k}_t\mathbf{k}_t^\top$（特征值 $-1$，沿 $\mathbf{k}_t$ 翻转符号）。
:::

::: {.col .fig}
![](../img/mdl-modernrnn-delta-geometry.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="单位键稳定性与 Householder 奇偶反射"}
[谱性质]{.kicker}

::: {.cols .vc}
::: {.col}
- **键的 $\ell_2$ 归一化是必需的：** 只有当 $\|\mathbf{k}_t\| = 1$ 时，沿 $\mathbf{k}_t$ 的特征值 $\lambda_{\mathbf{k}} = 1 - \beta_t\|\mathbf{k}_t\|^2$ 才会在 $\beta_t \in [0, 2]$ 时保持在 $[-1, 1]$ 内。
- **负特征值解锁奇偶性：** 正的衰减 $a_t > 0$ 无法按模 $2$ 计数；在 $\beta_t = 2$ 时，Householder 反射（$\lambda_{\mathbf{k}} = -1$）会在 $\mathbf{0} \leftrightarrow 2\mathbf{v}$ 之间翻转读出。
:::

::: {.col .fig .big}
@fig:ch12-mrnn-eigenvalue-parity
:::
:::
:::

::: {.slide title="修正的隐性代价：信号侵蚀"}
[拥挤的随机键]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbb{E}[\mathbf{S}_t \mathbf{k}_i] = \Big(1 - \frac{1}{d_k}\Big)^m \mathbf{v}_i \approx e^{-m / d_k}\mathbf{v}_i$$

- **连带收缩：** 之后每个随机单位键 $\mathbf{k}_s$ 与 $\mathbf{k}_i$ 的期望平方重叠为 $1/d_k$，使 $\mathbf{v}_i$ 每步缩小 $1 - 1/d_k$。
- **拥挤衰减：** 在 $\beta = 1$ 下经过 $m = 2d_k$ 次随机写入后，早期信号侵蚀到 $e^{-2} \approx 13.5\%$。
:::

::: {.col .fig}
@fig:ch12-mrnn-signal-erosion
:::
:::
:::

::: {.slide title="在三种场景下基准测试四种写入规则" layout="code"}
[加性、delta 与最小二乘的对比]{.kicker}

在宽度 $d = 64$ 下比较 `additive`、`delta, β = 1`、`delta, β = 0.5` 与离线 `least squares`（$\mathbf{S}^\star = \mathbf{V}^\top \mathbf{K}(\mathbf{K}^\top \mathbf{K})^+$，同时拟合所有对）：

@!deltanet-what-correction-costs-2
:::

::: {.slide title="定向抹除何时有益——以及为何 βt 必须可学"}
[解读写入规则表]{.kicker}

该基准揭示了三种截然不同的场景，正是它们促使我们把 $\beta_t \in (0, 1)$ 学成一个依赖输入的门：

1. **键重绑定（`8 orthonormal keys, 4 writes`）：** `delta`（$\beta = 1$ 或 $0.5$）对最新值的召回率达到 **$1.00$**，而 `additive` 与无权 `least squares` 把每个键上绑定的全部 $4$ 个值取平均（$0.28$）。
2. **相关键（`64 keys, ρ = 0.5`）：** `additive` 把每个值都堆到共享的键方向上（误差 $5.82$，召回率 $0.54$），而 `delta` 在写入前先减去沿该共享方向的预测（$\beta = 0.5$ 时召回率 **$0.89$**）。
3. **拥挤的独立键（`128 keys`、`256 keys`）：** 在 $n = 128$ 时，`delta, β = 1` 的平方误差比 `additive` *更低*（$1.06$ 对 $1.99$），召回率却*更差*（$0.53$ 对 $0.96$），因为把旧的读出值压缩向 $\mathbf{0}$ 会让平方误差在 $\|\mathbf{0} - \mathbf{v}_j\|^2 = 1$ 附近封顶，同时又侵蚀早期信号。把步长减半到 $\beta = 0.5$，即可恢复 **$0.82$ 的召回率**与 **$0.67$ 的平方误差**。
:::

::: {.slide title="门控 DeltaNet：全局衰减加定向覆盖"}
[门控 DeltaNet 的递推]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{S}_t = a_t\,\mathbf{S}_{t-1}(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top) + \beta_t \mathbf{v}_t \mathbf{k}_t^\top$$

- **三种工作模式（Yang 等，2024）：**
  1. **全局冲刷（$a_t \to 0$）：** 在话题边界处清空整个矩阵。
  2. **定向键更新（$a_t \approx 1, \beta_t \to 1$）：** 覆盖 $\mathbf{k}_t$，同时保留 $\mathbf{k}_t^\perp$。
  3. **温和累积（$a_t \approx 1, \beta_t \approx 0.2$）：** 低侵蚀的联想写入。
:::

::: {.col .fig}
@fig:ch12-mrnn-gated-deltanet-modes
:::
:::
:::

::: {.slide title="借助下三角求解的分块计算（WY 形式）"}
[块内三角方程组]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{u}_t + \beta_t \sum_{s < t} L_{ts}\,(\mathbf{k}_s^\top \mathbf{k}_t)\,\mathbf{u}_s = \beta_t\big(\mathbf{v}_t - \gamma_t \mathbf{S}_0 \mathbf{k}_t\big)$$

- **WY 表示：** 把 delta 递推改写为 $\mathbf{S}_t = a_t \mathbf{S}_{t-1} + \mathbf{u}_t \mathbf{k}_t^\top$，其中 $\mathbf{u}_t$ 为修正值。
- **并行 $m \times m$ 三角求解：** 对所有块并行求解 $\mathbf{M}\mathbf{W} = \boldsymbol{\beta} \odot \mathbf{V}$ 与 $\mathbf{M}\mathbf{Z} = (\boldsymbol{\beta} \odot \boldsymbol{\gamma}) \odot \mathbf{K}$，得到 $\mathbf{U} = \mathbf{W} - \mathbf{Z}\mathbf{S}_0^\top$。
:::

::: {.col .fig}
@fig:ch12-mrnn-wy-triangular-solve
:::
:::
:::

::: {.slide title="块间矩阵扫描与数值验证"}
[分块算法已验证]{.kicker}

把 $\mathbf{U} = \mathbf{W} - \mathbf{Z}\mathbf{S}_0^\top$ 代入块末状态，可得到跨 $T/m$ 个块的仿射矩阵递推：

$$\mathbf{S}_m = \mathbf{S}_0\,\underbrace{(\gamma_m \mathbf{I} - \mathbf{Z}^\top \mathbf{D}\mathbf{K})}_{\mathbf{A}^{(c)} \in \mathbb{R}^{d_k \times d_k}} + \mathbf{W}^\top \mathbf{D}\mathbf{K}$$

- **均衡的复杂度：** 跨 $T/m$ 个块复合 $\mathbf{A}^{(c)}$ 需 $(T/m)d_k^3$ 次 FLOPs——当块大小 $m \approx d_k$ 时，与块内 $O(T d_k^2)$ 的 GEMM 相当。

@!deltanet-chunked-computation-3
:::

::: {.slide title="把 GatedDeltaNet 实现为可直接替换的 GLA 子类"}
[简洁的面向对象设计]{.kicker}

由于 `GatedLinearAttention`（§{sec_matrix-state}）把状态递推隔离在 `memory(X, Q, K, V, log_a)` 之内，`GatedDeltaNet` 只增加一个线性投影 `W_beta`（$d \to h$）并重写 `memory`：

@-deltanet-the-layer

::: {.d2l-note}
其余组件（宽度为 4 的因果卷积、$\ell_2$ 归一化的查询与键、对数均匀的逐头衰减初始化、逐头 RMSNorm 以及 SiLU 输出门控）都原样继承。
:::
:::

::: {.slide title="键重绑定实验：短间隔覆盖"}
[重绑定基准结果]{.kicker}

我们在 $16$ 对的联想召回任务上，把 1 块的 `GatedLinearAttention` 模型与 1 块的 `GatedDeltaNet` 模型（$d = 64$，$4$ 个 $16 \times 16$ 的头）做对比，其中 $16$ 个键里有 $8$ 个在初次绑定后仅 **`gap=2` 次写入**就被重绑定到新值：

@!deltanet-rebinding-2

- **为何 `gap=2` 能隔离出 delta 规则：** 当一个键在首次绑定后仅 $2$ 对就被覆盖时，两次绑定的年龄几乎相同——因此全局衰减 $a_t$ 无法在淡出旧值的同时不把该步之前只写过一次的键也抹掉。
- **可靠的覆盖：** 加入这个含 $260$ 个参数的 `W_beta` 投影，可在各次运行中把重绑定键的准确率提升到 **$0.96$ 及以上**，超过 `GatedLinearAttention`（约 $0.9$），并与单次写入的准确率相差约 $2$ 个点以内。
:::

::: {.slide title="为何只测 1 块：深度可近似一步 delta"}
[多层交互]{.kicker}

::: {.cols .vc}
::: {.col}
- **两个加性层可模拟一步 delta：** 第 1 块（`GLA`）可以把 $\hat{\mathbf{v}}_t = \mathbf{S}_{t-1}^{(1)}\mathbf{k}_t$ 查询进残差流，好让第 2 块（`GLA`）写入 $(\mathbf{v}_t - \hat{\mathbf{v}}_t)\mathbf{k}_t^\top$。
- **为何层内 delta 更胜一筹：** 对任意的重绑定次数 $R$，`GatedDeltaNet` 都在*每一层内部*完成先读后写，从而把更深的层留给推理。
:::

::: {.col .fig .big}
@fig:ch12-mrnn-two-block-emulation
:::
:::
:::

::: {.slide title="隐式近端 delta 步（Longhorn）"}
[无需键归一化的无条件稳定性]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{S}_t = \mathbf{S}_{t-1} + \frac{\beta_t}{1 + \beta_t \|\mathbf{k}_t\|^2}\,(\mathbf{v}_t - \mathbf{S}_{t-1}\mathbf{k}_t)\mathbf{k}_t^\top$$

- **隐式近端目标（Liu 等，2024）：** 在*新*状态 $\mathbf{S}_t$ 处最小化 $\frac{1}{2}\|\mathbf{S} - \mathbf{S}_{t-1}\|_F^2 + \frac{\beta_t}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$。
- **无条件稳定性：** 对任意 $\|\mathbf{k}_t\|$ 与 $\beta_t > 0$，方向特征值 $\frac{1}{1 + \beta_t\|\mathbf{k}_t\|^2} \in (0, 1)$。
:::

::: {.col .fig}
@fig:ch12-mrnn-explicit-vs-implicit-step
:::
:::
:::

::: {.slide title="把序列混合器统一为在线回归求解器"}
[测试时回归视角]{.kicker}

::: {.cols .vc}
::: {.col}
$$\min_{\mathbf{S} \in \mathbb{R}^{d_v \times d_k}} \sum_{s=1}^{t} \tfrac{1}{2}\,\|\mathbf{S}\mathbf{k}_s - \mathbf{v}_s\|^2$$

- **快速权重（$\mathbf{S}_t$）：** 在前向传播中跨词元 $1\ldots t$ 求解一个上下文内的线性回归 $\mathbf{S}_t \mathbf{k}_s \approx \mathbf{v}_s$。
- **慢速权重（$\theta$）：** 由外层 AdamW 训练，用来塑造 $(\mathbf{q}_t, \mathbf{k}_t, \mathbf{v}_t, a_t, \beta_t)$。
:::

::: {.col .fig}
@fig:ch12-mrnn-fast-slow-weights
:::
:::
:::

::: {.slide title="序列记忆作为回归算法的分类"}
[回归表]{.kicker}

| 序列记忆 | 上下文内的回归目标 / 估计器 | 每个词元对 $(\mathbf{k}_t, \mathbf{v}_t)$ 的在线更新 | 携带的状态 |
| :--- | :--- | :--- | :---: |
| **线性注意力** | 未归一化的互矩 $\mathbf{V}_t^\top \mathbf{K}_t$（略去 $(\mathbf{K}_t^\top\mathbf{K}_t)^{-1}$） | $\mathbf{S}_t = \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top$ | $d_v \times d_k$ |
| **门控线性注意力** | 指数加权的互矩 | $\mathbf{S}_t = a_t \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top$ | $d_v \times d_k$ |
| **DeltaNet** | 在 $\frac{1}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$ 上的在线 SGD | $\mathbf{S}_t = \mathbf{S}_{t-1} + \beta_t(\mathbf{v}_t - \mathbf{S}_{t-1}\mathbf{k}_t)\mathbf{k}_t^\top$ | $d_v \times d_k$ |
| **门控 DeltaNet** | 带权重衰减 $a_t \in (0, 1)$ 的在线 SGD | $\mathbf{S}_t = a_t\mathbf{S}_{t-1}(\mathbf{I} - \beta_t\mathbf{k}_t\mathbf{k}_t^\top) + \beta_t\mathbf{v}_t\mathbf{k}_t^\top$ | $d_v \times d_k$ |
| **Longhorn（隐式步）** | 近端步 $\min_{\mathbf{S}} \frac{1}{2}\|\mathbf{S} - \mathbf{S}_{t-1}\|^2 + \frac{\beta_t}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$ | 步长归一化的 delta 规则 $\frac{\beta_t}{1 + \beta_t\|\mathbf{k}_t\|^2}$ | $d_v \times d_k$ |
| **递归最小二乘** | 精确岭回归 $\mathbf{V}_t^\top\mathbf{K}_t(\mathbf{K}_t^\top\mathbf{K}_t + \lambda\mathbf{I})^{-1}$ | 沿 $\mathbf{P}_t\mathbf{k}_t$ 的 Sherman–Morrison 更新 | $d_v d_k + d_k^2$ |
| **softmax 注意力** | 非参数 Nadaraya–Watson 核回归 | 把 $(\mathbf{k}_t, \mathbf{v}_t)$ 追加到缓存；在查询时求值 | $t \times (d_k + d_v)$ |
:::

::: {.slide title="概念自测：delta 转移与分块求解"}
[检验你的理解]{.kicker}

用下面三个问题检验你对 delta 规则的掌握：

1. 设 $\mathbf{S}_{t-1}\mathbf{k}_t = \hat{\mathbf{v}}_t$。若以单位键 $\|\mathbf{k}_t\| = 1$ 和写入强度 $\beta_t = 0.5$ 应用 delta 规则，紧接着读出 $\mathbf{S}_t \mathbf{k}_t$ 会得到什么？对于任意与 $\mathbf{k}_t$ 正交的查询 $\mathbf{q} \perp \mathbf{k}_t$，$\mathbf{S}_t \mathbf{q}$ 又会怎样？
2. 隐式近端更新（Longhorn）为何要用 $\tilde{\beta}_t = \beta_t / (1 + \beta_t\|\mathbf{k}_t\|^2)$ 替换 $\beta_t$？又为什么隐式步无法算出精确的奇偶性？
3. 在 `chunked_delta_rule` 中，为什么块内方程组矩阵 $\mathbf{M} = \mathbf{I} + \textrm{diag}(\boldsymbol{\beta})\,\textrm{tril}_{-1}(\mathbf{L} \odot \mathbf{K}\mathbf{K}^\top)$ 是单位下三角的？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. $\mathbf{S}_t \mathbf{k}_t = (1 - 0.5)\hat{\mathbf{v}}_t + 0.5\mathbf{v}_t = \mathbf{\tfrac{1}{2}(\hat{\mathbf{v}}_t + \mathbf{v}_t)}$（折中的混合）；对 $\mathbf{q} \perp \mathbf{k}_t$ 有 $\mathbf{k}_t^\top \mathbf{q} = 0$，因此 $\mathbf{S}_t \mathbf{q} = \mathbf{\mathbf{S}_{t-1}\mathbf{q}}$（**完全不变**）。
2. 求解 $\mathbf{S} - \mathbf{S}_{t-1} + \beta_t(\mathbf{S}\mathbf{k}_t - \mathbf{v}_t)\mathbf{k}_t^\top = \mathbf{0}$ 时用的是*更新后*的预测 $\mathbf{S}\mathbf{k}_t$，由此得到方向特征值 $1 - \tilde{\beta}_t\|\mathbf{k}_t\|^2 = \frac{1}{1 + \beta_t\|\mathbf{k}_t\|^2} \in (0, 1)$（对一切 $\beta_t > 0$ 成立）——这既在无需键归一化的情况下防止了过冲，又排除了奇偶反射所需的负特征值（$\lambda = -1$）。
3. 因为因果性保证第 $t$ 步的修正值 $\mathbf{u}_t$ 只依赖于块内更早的写入 $s < t$（$\textrm{tril}_{-1}$ 在对角线及之上为零，所以 $\mathbf{M}$ 的对角线全为 $1$）。
:::
:::

::: {.slide title="小结：Delta 规则与门控 DeltaNet"}
[要点回顾]{.kicker}

| 概念 / 组件 | 数学形式 | 关键能力与权衡 |
| :--- | :--- | :--- |
| **Delta 规则** | $\mathbf{S}_t = \mathbf{S}_{t-1} + \beta_t(\mathbf{v}_t - \mathbf{S}_{t-1}\mathbf{k}_t)\mathbf{k}_t^\top$ | 在 $\frac{1}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$ 上的在线梯度步；先读后写 |
| **转移几何** | $\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top$ ($\|\mathbf{k}_t\| = 1$) | 在 $\mathbf{k}_t^\perp$ 上特征值为 $1$，沿 $\mathbf{k}_t$ 为 $1 - \beta_t$（$\beta=1$ 时为投影，$\beta=2$ 时为反射） |
| **信号侵蚀代价** | $m$ 次随机写入后 $(1 - 1/d_k)^m \approx e^{-m/d_k}$ | 激进的 $\beta_t = 1$ 会侵蚀早期重叠键；学到的 $\beta_t \in (0, 1)$ 可兼顾两者 |
| **门控 DeltaNet** | $\mathbf{S}_t = a_t\mathbf{S}_{t-1}(\mathbf{I} - \beta_t\mathbf{k}_t\mathbf{k}_t^\top) + \beta_t\mathbf{v}_t\mathbf{k}_t^\top$ | 把逐头全局衰减 $a_t$ 与定向键覆盖 $\beta_t$ 结合（重绑定任务上 $0.96+$） |
| **分块 WY 算法** | 三角求解 $\mathbf{M}\mathbf{W}, \mathbf{M}\mathbf{Z}$ + 块扫描 | 通过并行 Tensor Core GEMM 以 $O(T d_k^2)$ 的工作量计算 $d_k \times d_k$ 的矩阵转移 |
:::

