# 批量大小
:label:`sec_batch_size`

在实践中，最小批量大小 $b$ 通常被选用来填满加速器内存，然后就不再改动。然而，一旦我们跨多个 GPU 扩展训练，或要在墙钟训练时间与总计算 FLOPs 之间权衡，就会面临一个根本问题：如果我们把最小批量大小 $b$ 翻倍（每步的并行计算也翻倍），运行是否能在步数减半的情况下达到目标损失？

在 :numref:`sec_sgd` 中，我们看到一个大小为 $b$ 个样本的最小批能将梯度采样方差降低到 $\operatorname{tr}(\boldsymbol{\Sigma})/b$。这意味着两种截然不同的区间：

1. **小批量（噪声主导）区间：** 当采样噪声大于真实梯度时，把 $b$ 翻倍会使噪声方差减半，从而允许使用更大的学习率，在保持总处理样本数 $E(b) = b\,S(b)$ 不变的同时，将所需步数 $S(b)$ 减半（*完美线性缩放*）。
2. **大批量（曲率主导）区间：** 一旦 $b$ 大到最小批梯度已逼近真实全批梯度，继续增大 $b$ 对 $S(b)$ 的减少作用递减，而数据与计算代价 $E(b)$ 却线性增长。

:citet:`McCandlish.Kaplan.Amodei.ea.2018` 表明，这两个区间之间的转变发生在**临界批量大小** $b_{\text{crit}}$ 处，它由**梯度噪声尺度** $b_{\text{noise}} = \operatorname{tr}(\boldsymbol{\Sigma}) / \|\nabla f\|^2$ 预测。在本节中，我们为 $b_{\text{noise}}$ 构建一个双批估计量，推导 SGD（$\eta \propto b$）与 Adam（$\eta \propto \sqrt{b}$）的步数—数据权衡前沿和学习率缩放规则，并在 `TinyLM` 与 `FashionCNN` 上检验这两项预测。

```{.python .input #batch-size}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #batch-size}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #batch-size-1}
%%tab pytorch
import random
```

## 梯度噪声尺度

### 信号、噪声与双批估计量
:label:`subsec_batch-size-estimator`

设 $\nabla f(\mathbf{x})$ 为精确的全数据集梯度，$\hat{\mathbf{g}}_b$ 为在 $b$ 个独立样本上取平均的最小批梯度，其样本级梯度协方差为 $\boldsymbol{\Sigma}$。由于 $\mathbb{E}[\hat{\mathbf{g}}_b] = \nabla f$ 且 $\mathbb{E}[\|\hat{\mathbf{g}}_b - \nabla f\|^2] = \operatorname{tr}(\boldsymbol{\Sigma})/b$，最小批梯度的期望平方范数可分解为信号功率 $\|\nabla f\|^2$ 与噪声功率 $\operatorname{tr}(\boldsymbol{\Sigma})/b$ 之和：

$$\mathbb{E}\big[\|\hat{\mathbf{g}}_b\|^2\big] = \|\nabla f\|^2 + \frac{\operatorname{tr} \boldsymbol{\Sigma}}{b}.$$
:eqlabel:`eq_sqnorm-bias`

信号功率与噪声功率相等之处即为**简单梯度噪声尺度** :cite:`McCandlish.Kaplan.Amodei.ea.2018`：

$$b_{\textrm{noise}} = \frac{\operatorname{tr} \boldsymbol{\Sigma}}{\|\nabla f\|^2}.$$
:eqlabel:`eq_noise-scale`

我们无需对数据集进行完整遍历，即可通过在两个批量大小 $b_{\text{s}} < b_{\text{l}}$ 处测量平均梯度平方范数 $N_b = \mathbb{E}[\|\hat{\mathbf{g}}_b\|^2]$ 并求解二元线性方程组 :eqref:`eq_sqnorm-bias` 来同时估计 $\operatorname{tr}\boldsymbol{\Sigma}$ 与 $\|\nabla f\|^2$：

$$
\operatorname{tr} \boldsymbol{\Sigma} \approx
\frac{N_{b_{\textrm{s}}} - N_{b_{\textrm{l}}}}{1/b_{\textrm{s}} - 1/b_{\textrm{l}}},
\qquad
\|\nabla f\|^2 \approx
\frac{b_{\textrm{l}} N_{b_{\textrm{l}}} - b_{\textrm{s}} N_{b_{\textrm{s}}}}{b_{\textrm{l}} - b_{\textrm{s}}}.
$$

我们首先把 WikiText-103 与 Fashion-MNIST 加载到加速器上，并定义随机最小批采样器 `sample_fashion(b)` 和 `sample_lm(b)`：

```{.python .input #batch-size-a-two-batch-estimator-1}
%%tab pytorch
device = d2l.try_gpu()
data = d2l.WikiText103(batch_size=64, num_steps=64)
fashion = d2l.FashionMNIST(batch_size=256)
X_f = (fashion.train.data.float() / 255).unsqueeze(1).to(device)
y_f = fashion.train.targets.to(device)

def sample_fashion(b):  # b random training images
    i = torch.randint(len(y_f), (b,), device=device)
    return X_f[i], y_f[i]

def sample_lm(b):  # b windows at random offsets in the training text
    starts = torch.randint(len(data.train) - data.num_steps, (b,))
    X, Y = data.windows(data.train, starts.numpy())
    return X.to(device), Y.to(device)
```

```{.python .input #batch-size-a-two-batch-estimator-1}
%%tab jax
data = d2l.WikiText103(batch_size=64, num_steps=64)
fashion = d2l.FashionMNIST(batch_size=256)
X_f = jnp.asarray(fashion.train[0], jnp.float32)[..., None] / 255
y_f = jnp.asarray(fashion.train[1], jnp.int32)
rng = np.random.default_rng(d2l.get_seed())

def sample_fashion(b):  # b random training images
    i = rng.integers(len(y_f), size=b)
    return X_f[i], y_f[i]

def sample_lm(b):  # b windows at random offsets in the training text
    return data.windows(data.train,
                        rng.integers(len(data.train) - data.num_steps, size=b))
```

利用这些采样器，我们在 `d2l` 中保存交叉熵辅助函数 `ce_loss`、参数级平方梯度范数 `grad_sq_norm`，以及双批估计量 `noise_scale`：

```{.python .input #batch-size-a-two-batch-estimator-2}
%%tab pytorch
def ce_loss(model, X, Y):  #@save
    """Mean cross-entropy of the logits model(X) for the labels Y."""
    logits = model(X)
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                           Y.reshape(-1))

def grad_sq_norm(model, X, Y):  #@save
    """Squared norm of the gradient of ce_loss over all parameters."""
    grads = torch.autograd.grad(ce_loss(model, X, Y),
                                list(model.parameters()))
    return sum((g ** 2).sum() for g in grads)

def noise_scale(model, sample, b_small=16, b_big=2048, m=400):  #@save
    """Gradient-noise scale from the mean squared gradient norms of m
    minibatches of size b_small and m // 8 of size b_big from sample(b)."""
    def mean_sq_norm(b, m):  # N_b, averaged over m random minibatches
        return torch.stack([grad_sq_norm(model, *sample(b))
                            for _ in range(m)]).mean()
    n_small, n_big = mean_sq_norm(b_small, m), mean_sq_norm(b_big, m // 8)
    tr_sigma = (n_small - n_big) / (1 / b_small - 1 / b_big)
    sq_norm = (b_big * n_big - b_small * n_small) / (b_big - b_small)
    return (tr_sigma / sq_norm).item()
```

```{.python .input #batch-size-a-two-batch-estimator-2}
%%tab jax
def ce_loss(model, X, Y):  #@save
    """Mean cross-entropy of the logits model(X) for the labels Y."""
    logits = model(X)
    return optax.softmax_cross_entropy_with_integer_labels(
        logits.reshape(-1, logits.shape[-1]), Y.reshape(-1)).mean()

@nnx.jit  #@save
def grad_sq_norm(model, X, Y):
    """Squared norm of the gradient of ce_loss over all parameters."""
    grads = nnx.grad(ce_loss)(model, X, Y)
    return sum((g ** 2).sum() for g in jax.tree.leaves(grads))

def noise_scale(model, sample, b_small=16, b_big=2048, m=400):  #@save
    """Gradient-noise scale from the mean squared gradient norms of m
    minibatches of size b_small and m // 8 of size b_big from sample(b)."""
    def mean_sq_norm(b, m):  # N_b, averaged over m random minibatches
        return jnp.stack([grad_sq_norm(model, *sample(b))
                          for _ in range(m)]).mean()
    n_small, n_big = mean_sq_norm(b_small, m), mean_sq_norm(b_big, m // 8)
    tr_sigma = (n_small - n_big) / (1 / b_small - 1 / b_big)
    sq_norm = (b_big * n_big - b_small * n_small) / (b_big - b_small)
    return float(tr_sigma / sq_norm)
```

现在我们在初始化和 $500$ 步 Adam（$\eta = 3 \times 10^{-3}$）训练之后，对 `TinyLM`（$b_{\text{s}} = 8, b_{\text{l}} = 256$）评估 `noise_scale`：

```{.python .input #batch-size-a-two-batch-estimator-4}
%%tab pytorch
lm = d2l.TinyLM(len(data.vocab)).to(device)
print(f'noise scale at initialization: '
      f'{noise_scale(lm, sample_lm, b_small=8, b_big=256):.1f}')
optimizer = torch.optim.Adam(lm.parameters(), lr=0.003)
d2l.train_steps(lm, data, optimizer, num_steps=500)
print(f'after 500 steps of Adam: '
      f'{noise_scale(lm, sample_lm, b_small=8, b_big=256):.0f}')
```

```{.python .input #batch-size-a-two-batch-estimator-4}
%%tab jax
lm = d2l.TinyLM(len(data.vocab), rngs=nnx.Rngs(d2l.get_key()))
print(f'noise scale at initialization: '
      f'{noise_scale(lm, sample_lm, b_small=8, b_big=256):.1f}')
optimizer = nnx.Optimizer(lm, optax.adam(0.003), wrt=nnx.Param)
d2l.train_steps(lm, data, optimizer, num_steps=500)
print(f'after 500 steps of Adam: '
      f'{noise_scale(lm, sample_lm, b_small=8, b_big=256):.0f}')
```

卷积网络在图像上的噪声尺度是否以同样的方式增长？我们用 `FashionCNN` 重复上述测量，使用默认的 $b_{\text{s}} = 16$ 与 $b_{\text{l}} = 2{,}048$ 张图像，分别在初始化和 $200$ 步 Adam（$\eta = 0.004$，即下文扫描在 $b = 256$ 时采用的速率）之后：

```{.python .input #batch-size-signal-noise-and-a-two-batch-estimator-1}
%%tab pytorch
cnn = d2l.FashionCNN().to(device)
print(f'noise scale at initialization: {noise_scale(cnn, sample_fashion):.0f}')
optimizer = torch.optim.Adam(cnn.parameters(), lr=0.004)
d2l.train_steps(cnn, fashion, optimizer, num_steps=200)
print(f'after 200 steps of Adam: {noise_scale(cnn, sample_fashion):.0f}')
```

```{.python .input #batch-size-signal-noise-and-a-two-batch-estimator-1}
%%tab jax
cnn = d2l.FashionCNN(rngs=nnx.Rngs(d2l.get_key()))
print(f'noise scale at initialization: {noise_scale(cnn, sample_fashion):.0f}')
optimizer = nnx.Optimizer(cnn, optax.adam(0.004), wrt=nnx.Param)
d2l.train_steps(cnn, fashion, optimizer, num_steps=200)
print(f'after 200 steps of Adam: {noise_scale(cnn, sample_fashion):.0f}')
```

在初始化的 `TinyLM` 上，每个窗口都要求相同的粗略一元调整，因此信号 $\|\nabla f\|^2$ 很大，$b_{\text{noise}} \approx 2$ 个序列。一旦常见的字节统计被学到（在第 $500$ 步时），$\|\nabla f\|^2$ 会下降而序列间方差 $\operatorname{tr}\boldsymbol{\Sigma}$ 依然存在，使 $b_{\text{noise}}$ 增长十倍以上，达到约 $50\text{--}150$ 个序列。

`FashionCNN` 的表现则不同。它的十个类别是平衡的，因此未训练的网络找不到所有图像都认同的调整方向，从第一步起噪声尺度就在 $100$ 张图像的量级。在 $200$ 步内，估计量至多变化不到两倍（方向取决于具体运行），并保持在 $100$ 张图像的量级。

## 批量大小、步数与学习率缩放

### 最优步长与效率前沿

对 $L$-光滑下降界 $f(\mathbf{x} - \eta\hat{\mathbf{g}}_b) - f(\mathbf{x}) \le -\eta\nabla f^\top \hat{\mathbf{g}}_b + \frac{L}{2}\eta^2\|\hat{\mathbf{g}}_b\|^2$ 取期望并代入 :eqref:`eq_sqnorm-bias`，可得

$$
\mathbb{E}\big[f(\mathbf{x} - \eta\, \hat{\mathbf{g}}_b)\big] - f(\mathbf{x})
\leq -\eta\, \|\nabla f\|^2
+ \frac{L}{2}\, \eta^2 \Big(\|\nabla f\|^2 + \frac{\operatorname{tr} \boldsymbol{\Sigma}}{b}\Big).
$$
:eqlabel:`eq_noisy-step`

对右侧关于 $\eta$ 求最小值，可得最优步长 $\eta_{\text{opt}}(b)$ 与单步保证下降量：

$$
\begin{aligned}
\eta_{\textrm{opt}}(b) &= \frac{1}{L} \cdot \frac{1}{1 + b_{\textrm{noise}} / b}, \\
f(\mathbf{x}) - \mathbb{E}\big[f(\mathbf{x} - \eta_{\textrm{opt}}\, \hat{\mathbf{g}}_b)\big]
&\geq \frac{\|\nabla f\|^2}{2L} \cdot \frac{1}{1 + b_{\textrm{noise}} / b}.
\end{aligned}
$$
:eqlabel:`eq_best-step`

*（用局部 Hessian $\mathbf{H}$ 替换标量光滑界 $L\mathbf{I}$，可得完全相同的表达式，只是噪声尺度变为曲率加权的 $\operatorname{tr}(\mathbf{H}\boldsymbol{\Sigma}) / (\nabla f^\top\mathbf{H}\nabla f)$ :cite:`McCandlish.Kaplan.Amodei.ea.2018`；此时 :eqref:`eq_noise-scale` 中的 $b_{\text{noise}}$ 可作为一个无需 Hessian 的近似。）*

由于批量大小为 $b$ 的每一步只完成精确全批步进展的 $(1 + b_{\text{noise}}/b)^{-1}$ 比例，达到需要 $S_{\min}$ 个全批步的目标损失就需要 $S(b)$ 步、共 $E(b) = b\,S(b)$ 个训练样本：

$$
\frac{S(b)}{S_{\min}} = 1 + \frac{b_{\textrm{noise}}}{b},
\qquad
\frac{E(b)}{E_{\min}} = 1 + \frac{b}{b_{\textrm{noise}}},
$$
:eqlabel:`eq_steps-examples`

其中 $E_{\min} = b_{\text{noise}} S_{\min}$ 是小批量极限 $b \ll b_{\text{noise}}$ 下达到的最小数据预算。在**临界批量大小** $b_{\text{crit}} = b_{\text{noise}}$ 处，步数与样本数都等于其理论最小值的两倍（$S = 2S_{\min}, E = 2E_{\min}$），这标出了 Pareto 前沿 $((E/E_{\min} - 1)(S/S_{\min} - 1) = 1)$ 的拐点。

### 线性与平方根学习率缩放
:label:`subsec_batch-size-limits`

在噪声主导区间（$b_0, b \ll b_{\text{noise}}$）中把批量大小从 $b_0$ 增大到 $b$ 时，学习率 $\eta$ 应如何缩放？

* **SGD 与 Momentum（线性缩放）：** 由 :eqref:`eq_best-step` 可知，当 $b \ll b_{\text{noise}}$ 时，$\eta_{\text{opt}}(b) \approx \frac{b}{L b_{\text{noise}}} \propto b$。等价地，在批量大小 $b_0$ 上以 $\eta_0$ 走 $k$ 步，等价于在批量大小 $k b_0$ 上以 $k\eta_0$ 走一步，同时保持平稳噪声底 $\propto \eta / b$ :cite:`Goyal.Dollar.Girshick.ea.2017,Smith.Kindermans.Ying.ea.2018`。
* **Adam 与 AdamW（平方根缩放）：** 在噪声主导区间中，某一坐标梯度的均值为 $\bar{g}$、标准差为 $\sigma / \sqrt{b}$，Adam 用其 RMS 尺度 $\sqrt{\hat{v}_t} \approx \sigma / \sqrt{b}$ 对梯度做归一化，得到单步漂移 $-\eta(\sqrt{b}/\sigma)\bar{g}$ 与步噪声 $-\eta z$（$z \sim \mathcal{N}(0, 1)$）。由于分母 $\sigma/\sqrt{b}$ 已提供了 $\sqrt{b/b_0}$ 的因子，要在单步大批量中匹配 $k = b/b_0$ 个小步的漂移与累积方差，需要把 $\eta$ 缩放为 $\sqrt{b/b_0}$ :cite:`Malladi.Lyu.Panigrahi.ea.2022`：

$$
\begin{aligned}
\eta(b) &= \frac{b}{b_0}\, \eta_0 \;\; \textrm{(SGD)}, \\
\eta(b) &= \sqrt{\frac{b}{b_0}}\, \eta_0 \;\; \textrm{(Adam / AdamW)}.
\end{aligned}
$$
:eqlabel:`eq_lr-rules`

一旦 $b$ 超过 $b_{\text{crit}}$，梯度噪声不再主导分母，最优学习率饱和于确定性曲率极限，而不再随 $b$ 继续增长 :cite:`Shallue.Lee.Antognini.ea.2019`。

## 实证检验：达到目标所需步数与缩放规则
:label:`subsec_batch-size-steps`

为了测量达到固定留出损失目标所需的步数 $S(b)$，我们首先定义 `eval_loss`，以 $4{,}096$ 个样本为块在验证张量上评估 `ce_loss`：

```{.python .input #batch-size-steps-to-a-target}
%%tab pytorch
def eval_loss(model, X, Y, chunk=4096):
    with torch.inference_mode():
        return torch.stack([ce_loss(model, X[i:i + chunk], Y[i:i + chunk])
                            for i in range(0, len(Y), chunk)]).mean().item()
```

```{.python .input #batch-size-steps-to-a-target}
%%tab jax
eval_chunk = nnx.jit(ce_loss)

def eval_loss(model, X, Y, chunk=4096):
    return float(jnp.stack([eval_chunk(model, X[i:i + chunk], Y[i:i + chunk])
                            for i in range(0, len(Y), chunk)]).mean())
```

停止测试装置 `train_to_target` 在 `d2l.train_steps` 内部每隔 `eval_every` 步检查一次 `eval_loss`，并在达到 `target` 时返回步数（若耗尽 `max_steps` 则返回 `inf`）：

```{.python .input #batch-size-steps-to-a-target-1}
%%tab pytorch, jax
def train_to_target(model, data, optimizer, X_eval, Y_eval, target,
                    max_steps, eval_every=10):
    """Return the number of steps until the eval loss reaches target."""
    def reached(step):
        return (step % eval_every == 0
                and eval_loss(model, X_eval, Y_eval) <= target)
    steps = len(d2l.train_steps(model, data, optimizer, max_steps,
                                stop=reached))
    return steps if reached(steps) else float('inf')
```

我们首先在 `TinyLM` 上运行 `train_to_target`（目标验证损失 $1.9$ nats/byte），在共享初始化下跨越 $b \in \{4, 16, 64, 256\}$ 个序列，并按 $\eta = 0.003\sqrt{b / 64}$ 缩放 Adam 学习率：

```{.python .input #batch-size-the-language-model}
%%tab pytorch
starts = np.arange(0, len(data.val) - data.num_steps, data.num_steps)
X_val, Y_val = (t.to(device) for t in data.windows(data.val,
                                                   starts[::8][:2048]))
lm_bs, lm_steps = [4, 16, 64, 256], []
seed = random.getrandbits(32)  # One initialization for all batch sizes
for b in lm_bs:
    torch.manual_seed(seed)
    data.batch_size = b
    model = d2l.TinyLM(len(data.vocab)).to(device)
    optimizer = torch.optim.Adam(model.parameters(),
                                 lr=0.003 * math.sqrt(b / 64))
    lm_steps.append(train_to_target(model, data, optimizer, X_val, Y_val,
                                    target=1.9, max_steps=8000))
    print(f'b={b:4d}  steps={lm_steps[-1]:6.0f}  '
          f'examples={b * lm_steps[-1]:8.0f}')
d2l.plot(lm_bs, [lm_steps, [lm_steps[0] * lm_bs[0] / b for b in lm_bs]],
         'batch size (sequences)', 'steps to loss 1.9', xscale='log',
         yscale='log', legend=['measured', 'perfect scaling'])
```

```{.python .input #batch-size-the-language-model}
%%tab jax
starts = np.arange(0, len(data.val) - data.num_steps, data.num_steps)
X_val, Y_val = data.windows(data.val, starts[::8][:2048])
lm_bs, lm_steps = [4, 16, 64, 256], []
seed = d2l.get_seed()  # One initialization for all batch sizes
for b in lm_bs:
    data.batch_size = b
    model = d2l.TinyLM(len(data.vocab), rngs=nnx.Rngs(seed))
    optimizer = nnx.Optimizer(model,
                              optax.adam(0.003 * math.sqrt(b / 64)),
                              wrt=nnx.Param)
    lm_steps.append(train_to_target(model, data, optimizer, X_val, Y_val,
                                    target=1.9, max_steps=8000))
    print(f'b={b:4d}  steps={lm_steps[-1]:6.0f}  '
          f'examples={b * lm_steps[-1]:8.0f}')
d2l.plot(lm_bs, [lm_steps, [lm_steps[0] * lm_bs[0] / b for b in lm_bs]],
         'batch size (sequences)', 'steps to loss 1.9', xscale='log',
         yscale='log', legend=['measured', 'perfect scaling'])
```

我们在 `FashionCNN` 上重复步—目标扫描（目标损失 $0.35$），跨越 $b \in \{8, 32, 128, 512, 2048\}$ 张图像，并把 $\eta = 0.004\sqrt{\min(b, 512)/256}$ 一直缩放到 $b = 512$：

```{.python .input #batch-size-the-cnn}
%%tab pytorch
cnn_bs, cnn_steps = [8, 32, 128, 512, 2048], []
seed = random.getrandbits(32)  # One initialization for all batch sizes
for b in cnn_bs:
    torch.manual_seed(seed)
    fashion_b = d2l.FashionMNIST(batch_size=b)
    model = d2l.FashionCNN().to(device)
    lr = 0.004 * math.sqrt(min(b, 512) / 256)  # Held fixed above 512
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    cnn_steps.append(train_to_target(model, fashion_b, optimizer,
                                     X_f[:8192], y_f[:8192], target=0.35,
                                     max_steps=8000))
    print(f'b={b:4d}  steps={cnn_steps[-1]:6.0f}  '
          f'examples={b * cnn_steps[-1]:8.0f}')
d2l.plot(cnn_bs, [cnn_steps,
                  [cnn_steps[0] * cnn_bs[0] / b for b in cnn_bs]],
         'batch size', 'steps to loss 0.35', xscale='log', yscale='log',
         legend=['measured', 'perfect scaling'])
```

```{.python .input #batch-size-the-cnn}
%%tab jax
cnn_bs, cnn_steps = [8, 32, 128, 512, 2048], []
seed = d2l.get_seed()  # One initialization for all batch sizes
for b in cnn_bs:
    fashion_b = d2l.FashionMNIST(batch_size=b)
    model = d2l.FashionCNN(rngs=nnx.Rngs(seed))
    lr = 0.004 * math.sqrt(min(b, 512) / 256)  # Held fixed above 512
    optimizer = nnx.Optimizer(model, optax.adam(lr), wrt=nnx.Param)
    cnn_steps.append(train_to_target(model, fashion_b, optimizer,
                                     X_f[:8192], y_f[:8192], target=0.35,
                                     max_steps=8000))
    print(f'b={b:4d}  steps={cnn_steps[-1]:6.0f}  '
          f'examples={b * cnn_steps[-1]:8.0f}')
d2l.plot(cnn_bs, [cnn_steps,
                  [cnn_steps[0] * cnn_bs[0] / b for b in cnn_bs]],
         'batch size', 'steps to loss 0.35', xscale='log', yscale='log',
         legend=['measured', 'perfect scaling'])
```

由于 $S(b) = S_{\min}(1 + b_{\text{crit}}/b)$ 关于 $1/b$ 是线性的，`fit_steps` 通过加权最小二乘为两个模型提取渐近步数底线 $S_{\min}$ 与经验临界批量大小 $b_{\text{crit}}$：

```{.python .input #batch-size-the-critical-batch-size-1}
%%tab pytorch, jax
def fit_steps(bs, steps):
    """Fit S(b) = S_min (1 + b_crit / b) by least squares in 1/b."""
    b, S = np.array(bs, dtype=float), np.array(steps, dtype=float)
    ok = np.isfinite(S)  # Leave out runs that never reached the target
    slope, S_min = np.polyfit(1 / b[ok], S[ok], 1, w=1 / S[ok])
    assert S_min > 0, 'step counts never level off: no floor to fit'
    return S_min, slope / S_min

fits = {'TinyLM': fit_steps(lm_bs, lm_steps),
        'FashionCNN': fit_steps(cnn_bs, cnn_steps)}
for name, (S_min, b_crit) in fits.items():
    print(f'{name:10s}  S_min = {S_min:4.0f} steps  b_crit = {b_crit:4.0f}')
```

将每次运行的样本数 $E(b) = b\,S(b)$ 归一化除以 $E_{\min} = b_{\text{crit}} S_{\min}$、步数归一化除以 $S_{\min}$ 后，两个模型都能绘制到普适 Pareto 前沿 :eqref:`eq_steps-examples` 上：

```{.python .input #batch-size-the-bill-in-examples}
%%tab pytorch, jax
x = np.logspace(0.005, 1.3, 100)  # E / E_min along the model curve
xs, ys = [x], [1 + 1 / (x - 1)]
for (S_min, b_crit), bs, steps in zip(fits.values(), (lm_bs, cnn_bs),
                                      (lm_steps, cnn_steps)):
    xs.append([b * S / (b_crit * S_min) for b, S in zip(bs, steps)])
    ys.append([S / S_min for S in steps])
d2l.plot(xs, ys, 'examples / minimum', 'steps / minimum', xscale='log',
         yscale='log', fmts=('-', 'o', 's'),
         legend=['model', 'TinyLM', 'FashionCNN'])
```

两种架构都落在普适曲线 $(E/E_{\min} - 1)(S/S_{\min} - 1) = 1$ 附近（一个接近 $E = E_{\min}$ 的点位于曲线的陡壁上，测量步数的微小误差会使其在纵向上大幅移动），拟合得到的临界批量大小为 `TinyLM` 的 $b_{\text{crit}} \sim 100$ 个序列、`FashionCNN` 的 $b_{\text{crit}} \sim 200\text{--}400$ 张图像。对 `TinyLM` 而言，拟合结果与上文测得的双批估计 $b_{\text{noise}}$ 相符，略低于 $100$ 个序列。对 `FashionCNN` 而言，拟合值是约 $100$ 张图像估计的二到四倍。简单噪声尺度忽略了曲率，因此它给出的是 $b_{\text{crit}}$ 的数量级而非其值。

最后，我们在 `FashionCNN` 上以固定的 $12{,}800$ 张图像（$1/5$ 个 epoch）数据预算直接验证线性（$\eta \propto b$）与平方根（$\eta \propto \sqrt{b}$）学习率缩放规则 :eqref:`eq_lr-rules`。辅助函数 `final_loss_at` 在批量大小 `b` 下运行 `d2l.lr_sweep` 共 `num_examples // b` 步，并返回每次运行最后四分之一步的平均终端损失：

```{.python .input #batch-size-learning-rate-rules-1}
%%tab pytorch
def final_loss_at(make_optimizer, lrs, b, seed, num_examples=12800):
    """Train the CNN once per learning rate; return the final losses."""
    curves, _ = d2l.lr_sweep(d2l.FashionCNN, make_optimizer,
                             d2l.FashionMNIST(batch_size=b), lrs, seed,
                             num_examples // b, verbose=False)
    return [d2l.final_loss(c, k=len(c) // 4) for c in curves.values()]
```

```{.python .input #batch-size-learning-rate-rules-1}
%%tab jax
def final_loss_at(make_tx, lrs, b, seed, num_examples=12800):
    """Train the CNN once per learning rate; return the final losses."""
    init_key, order_key = jax.random.split(jax.random.key(seed))
    data = d2l.DataModule()  # Every run sees the images in one order
    data.train_dataloader = lambda: d2l.ArrayLoader(
        (X_f, y_f), b, shuffle=True, key=order_key)
    curves, _ = d2l.lr_sweep(d2l.FashionCNN, make_tx, data, lrs, init_key,
                             num_examples // b, verbose=False)
    return [d2l.final_loss(c, k=len(c) // 4) for c in curves.values()]
```

在带动量 SGD（$\beta = 0.9$）下，把批量大小 $8\times$ 从 $b = 8$ 增至 $b = 64$（在 `sgd_lrs` 网格上），最优学习率右移 $4\text{--}8\times$（在 $b = 64$ 时，$\eta = 0.05$ 与 $0.1$ 之间的最终损失几乎持平）：

```{.python .input #batch-size-learning-rate-rules-2}
%%tab pytorch
sgd_lrs = [0.003125, 0.00625, 0.0125, 0.025, 0.05, 0.1, 0.2]
make_sgd = lambda model, lr: torch.optim.SGD(model.parameters(), lr,
                                             momentum=0.9)
seed = random.getrandbits(32)
sgd_small = final_loss_at(make_sgd, sgd_lrs, b=8, seed=seed)
sgd_big = final_loss_at(make_sgd, sgd_lrs, b=64, seed=seed)
for b, loss in ((8, sgd_small), (64, sgd_big)):
    print(f'b={b:2d}: best lr {sgd_lrs[np.nanargmin(loss)]:g}')
d2l.plot(sgd_lrs, [sgd_small, sgd_big], 'learning rate', 'final loss',
         xscale='log', legend=['b=8', 'b=64'])
```

```{.python .input #batch-size-learning-rate-rules-2}
%%tab jax
sgd_lrs = [0.003125, 0.00625, 0.0125, 0.025, 0.05, 0.1, 0.2]
make_sgd = lambda lr: optax.sgd(lr, momentum=0.9)
seed = d2l.get_seed()
sgd_small = final_loss_at(make_sgd, sgd_lrs, b=8, seed=seed)
sgd_big = final_loss_at(make_sgd, sgd_lrs, b=64, seed=seed)
for b, loss in ((8, sgd_small), (64, sgd_big)):
    print(f'b={b:2d}: best lr {sgd_lrs[np.nanargmin(loss)]:g}')
d2l.plot(sgd_lrs, [sgd_small, sgd_big], 'learning rate', 'final loss',
         xscale='log', legend=['b=8', 'b=64'])
```

相比之下，在 Adam 下把批量大小 $64\times$ 从 $b = 2$ 增至 $b = 128$（在 `adam_lrs` 网格上），最优学习率只右移 $4\text{--}8\times$（即网格上 $2$ 到 $3$ 个 $2\times$ 步），与 $\sqrt{64} = 8\times$ 而非 $64\times$ 相符：

```{.python .input #batch-size-learning-rate-rules-3}
%%tab pytorch
adam_lrs = [0.0001 * 2 ** k for k in range(13)]  # 0.0001 to 0.4096
make_adam = lambda model, lr: torch.optim.Adam(model.parameters(), lr)
seed = random.getrandbits(32)
adam_small = final_loss_at(make_adam, adam_lrs, b=2, seed=seed)
adam_big = final_loss_at(make_adam, adam_lrs, b=128, seed=seed)
i, j = int(np.nanargmin(adam_small)), int(np.nanargmin(adam_big))
print(f'best lr: {adam_lrs[i]:g} at b=2; {adam_lrs[j]:g} at b=128, '
      f'final loss {adam_big[j]:.3f}')
for rule, k in (('no scaling', 0), ('square root', 3), ('linear', 6)):
    if i + k < len(adam_lrs):
        print(f'{rule:11s}: lr {adam_lrs[i + k]:g} at b=128, '
              f'final loss {adam_big[i + k]:.3f}')
    else:
        print(f'{rule:11s}: lr {adam_lrs[i] * 2 ** k:g}, beyond the grid')
d2l.plot(adam_lrs, [adam_small, adam_big], 'learning rate', 'final loss',
         xscale='log', legend=['b=2', 'b=128'])
```

```{.python .input #batch-size-learning-rate-rules-3}
%%tab jax
adam_lrs = [0.0001 * 2 ** k for k in range(13)]  # 0.0001 to 0.4096
make_adam = optax.adam
seed = d2l.get_seed()
adam_small = final_loss_at(make_adam, adam_lrs, b=2, seed=seed)
adam_big = final_loss_at(make_adam, adam_lrs, b=128, seed=seed)
i, j = int(np.nanargmin(adam_small)), int(np.nanargmin(adam_big))
print(f'best lr: {adam_lrs[i]:g} at b=2; {adam_lrs[j]:g} at b=128, '
      f'final loss {adam_big[j]:.3f}')
for rule, k in (('no scaling', 0), ('square root', 3), ('linear', 6)):
    if i + k < len(adam_lrs):
        print(f'{rule:11s}: lr {adam_lrs[i + k]:g} at b=128, '
              f'final loss {adam_big[i + k]:.3f}')
    else:
        print(f'{rule:11s}: lr {adam_lrs[i] * 2 ** k:g}, beyond the grid')
d2l.plot(adam_lrs, [adam_small, adam_big], 'learning rate', 'final loss',
         xscale='log', legend=['b=2', 'b=128'])
```

### 选择批量大小的实践流程

1. **先饱和硬件算力：** 增大 $b$，至少使每步执行时间开始随 $b$ 线性增长为止（:numref:`sec_sgd`）。
2. **预热后估计 $b_{\text{noise}}$：** 在初始损失下降之后（例如训练开始几百步）进行 `noise_scale` 测量，因为 $b_{\text{noise}}$ 在初始化时可能非常小、训练中增长 $1\text{--}2$ 个数量级，正如 `TinyLM` 那样（这促使 GPT-3 :cite:`brown2020language` 等大规模预训练运行采用批量大小预热爬坡）。
3. **将 $b$ 相对 $b_{\text{crit}} \approx b_{\text{noise}}$ 定位：** 当计算/数据是瓶颈时，取 $b \lesssim 0.3\,b_{\text{crit}}$；当跨并行加速器的墙钟时间是瓶颈时，取 $b \approx b_{\text{crit}}$（此时 $S = 2S_{\min}$ 且 $E = 2E_{\min}$），并避免 $b \gg b_{\text{crit}}$。
4. **按 :eqref:`eq_lr-rules` 缩放 $\eta$：** 在达到 $b_{\text{crit}}$ 之前，SGD/Momentum 按 $\eta \propto b$、AdamW 按 $\eta \propto \sqrt{b}$ 缩放，并配合线性预热（:numref:`subsec_scheduler-warmup`）。

## 小结

**梯度噪声尺度** $b_{\text{noise}} = \operatorname{tr}(\boldsymbol{\Sigma}) / \|\nabla f\|^2$ 标出采样噪声功率等于信号功率的批量大小，并且可以从两个批量大小 $b_{\text{s}} < b_{\text{l}}$ 处的梯度平方范数在线估计，无需对数据集全量遍历（:eqref:`eq_sqnorm-bias`）。在调好的学习率下，达到目标损失所需的步数 $S(b)$ 与样本数 $E(b) = b\,S(b)$ 遵循双曲权衡 $S(b)/S_{\min} = 1 + b_{\text{crit}}/b$ 与 $E(b)/E_{\min} = 1 + b/b_{\text{crit}}$，拐点位于 $b_{\text{crit}} \approx b_{\text{noise}}$ 处，从而把数据高效的小批量区间（$b \ll b_{\text{crit}}$）与步数饱和的大批量区间（$b \gg b_{\text{crit}}$）分开。在 $b_{\text{crit}}$ 以下，SGD 与 momentum 的最优学习率按线性（$\eta \propto b$）缩放，Adam 与 AdamW 按平方根（$\eta \propto \sqrt{b}$）缩放，一旦 $b$ 越过 $b_{\text{crit}}$ 即趋于平台。

## 习题

1. **学习率不变时增大批量大小。** 利用 :eqref:`eq_noisy-step` 与 :eqref:`eq_best-step`，证明若在批量大小增至 $b > b_0$ 时把 $\eta$ 固定于 $\eta_0 = \eta_{\text{opt}}(b_0)$，则保证的单步下降改善因子为 $2 - (1 + b_{\text{noise}}/b)/(1 + b_{\text{noise}}/b_0) < 2$，即便 $b \to \infty$ 也至多翻倍。
   :exlabel:`ex_batch-size-fixed-rate`

1. **时间最优与计算最优的批量大小。** 若批量大小 $b$ 的一步耗时墙钟时间 $t(b) = t_0(1 + b/b_{\text{sat}})$，利用 :eqref:`eq_steps-examples` 推导使总墙钟时间 $T(b) = t(b)S(b)$ 最小的批量大小 $b^\star$，并计算其数据开销 $E(b^\star)/E_{\min}$。
   :exlabel:`ex_batch-size-time-optimal-compute-optimal`

1. [code] **训练中信号与噪声的演化。** 修改 `noise_scale`，使其分别返回 $\operatorname{tr}\boldsymbol{\Sigma}$、$\|\nabla f\|^2$ 与它们的比值 $b_{\text{noise}}$，在 `TinyLM` 的第 $0, 25, 50, 100, 200, 500, 1000, 2000, 3000$ 步跟踪三者，并验证 $b_{\text{noise}}$ 的 $100\times$ 增长主要由信号 $\|\nabla f\|^2$ 的下降（而非 $\operatorname{tr}\boldsymbol{\Sigma}$ 的增长）驱动。
   :exlabel:`ex_batch-size-noise-scale-over-training`

1. [code] **越过临界批量大小缩放。** 把 :numref:`subsec_batch-size-steps` 中的 `TinyLM` 步—目标扫描扩展到 $b = 1{,}024$，对比平方根规则 $\eta \propto \sqrt{b}$ 与把 $\eta$ 钳制在 $b = 256$ 处的取值，并解释为何在 $b_{\text{crit}}$ 以上继续放大 $\eta$ 会损害收敛。
   :exlabel:`ex_batch-size-past-elbow`

[Discussions](https://d2l.discourse.group/t/36765)

<!-- slides -->

::: {.slide title="批量大小、梯度噪声尺度与临界批量大小"}
::: {.cover}
[Dive into Deep Learning · §9.8]{.kicker}

批量大小、梯度噪声尺度与临界批量大小<br>**信号功率 vs. 噪声功率 · 双批估计量 · 步数—样本 Pareto 前沿 · 临界批量大小 · 线性与 √b 学习率法则**
:::
:::

::: {.slide title="批量大小翻倍时步数减半的条件是什么？"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **小批量（$b: 4 \to 16$，$4\times$）：** 噪声主导；平均化削减采样方差 $\operatorname{tr}(\boldsymbol{\Sigma})/b$，在数据代价几乎不变（$\approx 1.1\text{--}1.3\times E(4)$）的情况下**减少约 $3\times$ 步数**。
- **大批量（$b: 64 \to 256$，$4\times$）：** 曲率主导；最小批梯度已接近 $\nabla f$，只**减少约 $2\times$ 步数**，同时数据量与 FLOP 代价翻倍。
- **拐点（$b_{\text{crit}} \approx b_{\text{noise}}$）：** 由梯度噪声尺度 $b_{\text{noise}} = \operatorname{tr}(\boldsymbol{\Sigma}) / \|\nabla f\|^2$（McCandlish et al., 2018）决定。
:::

::: {.col .fig .big}
@fig:ch09-opt-bs-two-regimes
:::
:::
:::

::: {.slide title="信号功率、噪声功率与梯度噪声尺度"}
[最小批的信噪比]{.kicker}

::: {.cols .vc}
::: {.col}
- **期望平方范数分解：**
  $$\mathbb{E}\big[\|\hat{\mathbf{g}}_b\|^2\big] = \underbrace{\|\nabla f\|^2}_{\text{信号功率}} + \underbrace{\frac{\operatorname{tr}\boldsymbol{\Sigma}}{b}}_{\text{噪声功率}}$$
- **简单梯度噪声尺度：** 噪声功率等于信号功率的批量大小：
  $$b_{\text{noise}} = \frac{\operatorname{tr}\boldsymbol{\Sigma}}{\|\nabla f\|^2}$$
- 当 $b \ll b_{\text{noise}}$ 时，$\hat{\mathbf{g}}_b$ 主要是采样噪声；当 $b \gg b_{\text{noise}}$ 时，$\hat{\mathbf{g}}_b \approx \nabla f$。
:::

::: {.col .fig}
@fig:ch09-opt-bs-snr-crossover
:::
:::
:::

::: {.slide title="无需全量遍历的双批 $b_{\text{noise}}$ 估计量"}
[在线噪声尺度估计]{.kicker}

::: {.cols .vc}
::: {.col}
- 直接计算 $\|\nabla f\|^2$ 需要对数据集做一次全量遍历。
- 改为在两个最小批大小 $b_{\text{s}} < b_{\text{l}}$ 处测量平均梯度平方范数 $N_b = \mathbb{E}[\|\hat{\mathbf{g}}_b\|^2]$，并求解 $2 \times 2$ 线性方程组 $N_b = \|\nabla f\|^2 + \frac{\operatorname{tr}\boldsymbol{\Sigma}}{b}$：
  $$\operatorname{tr}\boldsymbol{\Sigma} \approx \frac{N_{b_{\text{s}}} - N_{b_{\text{l}}}}{1/b_{\text{s}} - 1/b_{\text{l}}}$$
- 信号范数即为 $\|\nabla f\|^2 \approx \frac{b_{\text{l}} N_{b_{\text{l}}} - b_{\text{s}} N_{b_{\text{s}}}}{b_{\text{l}} - b_{\text{s}}}$。例如，若 $N_{16} = 0.50$ 且 $N_{2048} = 0.103$，则 $\operatorname{tr}\boldsymbol{\Sigma} \approx 6.4$、\|\nabla f\|^2 \approx 0.10$、$b_{\text{noise}} \approx 64$。
:::

::: {.col .fig}
@-batch-size-a-two-batch-estimator-2
:::
:::
:::

::: {.slide title="How b_noise Grows Over Training on TinyLM"}
[Dynamic Evolution of the Noise Scale]{.kicker}

::: {.cols .vc}
::: {.col}
- Measuring `noise_scale` on `TinyLM` ($b_{\text{s}} = 8, b_{\text{l}} = 256$ sequences) before and after $500$ steps of Adam ($\eta = 3 \times 10^{-3}$):
  - **At initialization (step 0):** $b_{\text{noise}} \approx 2$ sequences. Because every untrained window demands the same global byte-frequency shift, the coherent signal $\|\nabla f\|^2$ is huge.
  - **After 500 steps:** $b_{\text{noise}}$ grows **$>30\times$ to $\sim 50\text{--}150$ sequences** as $\|\nabla f\|^2$ falls while inter-sequence disagreement $\operatorname{tr}\boldsymbol{\Sigma}$ persists.
:::

::: {.col .fig}
@!batch-size-a-two-batch-estimator-4
:::
:::
:::

::: {.slide title="Optimal Step Size and Single-Step Progress Under Noise"}
[The Noisy Descent Bound]{.kicker}

::: {.cols .vc}
::: {.col}
- **Noisy $L$-smooth descent bound:**
  $$\mathbb{E}[f(\mathbf{x} - \eta\hat{\mathbf{g}}_b)] - f(\mathbf{x}) \le -\eta\|\nabla f\|^2 + \frac{L}{2}\eta^2\|\nabla f\|^2\Big(1 + \frac{b_{\text{noise}}}{b}\Big)$$
- **Optimal step size & single-step drop:**
  $$\eta_{\text{opt}}(b) = \frac{1}{L\,(1 + b_{\text{noise}}/b)}, \quad \Delta f_{\text{opt}}(b) = \frac{\|\nabla f\|^2}{2L\,(1 + b_{\text{noise}}/b)}$$
- At $b = b_{\text{noise}}$, both $\eta_{\text{opt}}$ and $\Delta f_{\text{opt}}$ equal **exactly half** of their full-batch ($b \to \infty$) values.
:::

::: {.col .fig}
@fig:ch09-opt-bs-noisy-descent
:::
:::
:::

::: {.slide title="The Step–Data Pareto Frontier and Critical Batch Size"}
[Universal Trade-Off Law]{.kicker}

::: {.cols .vc}
::: {.col}
- **Steps $S(b)$ vs. examples $E(b) = b\,S(b)$ ($E_{\min} = b_{\text{crit}}S_{\min}$):**
  $$\frac{S(b)}{S_{\min}} = 1 + \frac{b_{\text{crit}}}{b}, \qquad \frac{E(b)}{E_{\min}} = 1 + \frac{b}{b_{\text{crit}}}$$
- **Small batch ($b = 0.1\,b_{\text{crit}}$):** $11\,S_{\min}$ steps, only $1.10\,E_{\min}$ data.
- **Critical knee ($b = b_{\text{crit}}$):** Balanced **$2\,S_{\min}$ steps and $2\,E_{\min}$ data**.
- **Oversized ($b = 10\,b_{\text{crit}}$):** Saves $<50\%$ steps vs. $b_{\text{crit}}$ at $5.5\times$ the data bill ($11\,E_{\min}$).
:::

::: {.col .fig}
@fig:ch09-opt-bs-pareto-regimes
:::
:::
:::

::: {.slide title="Why SGD Uses Linear LR Scaling (η ∝ b) Below b_crit"}
[Linear Scaling Rule for Unnormalized Optimizers]{.kicker}

::: {.cols .vc}
::: {.col}
- **Small-batch limit ($b \ll b_{\text{noise}}$):**
  $$\eta_{\text{opt}}(b) = \frac{1}{L\,(1 + b_{\text{noise}}/b)} \approx \frac{b}{L\,b_{\text{noise}}} \implies \eta(b) = \frac{b}{b_0}\eta_0$$
- **Trajectory & noise-floor equivalence (Goyal et al., 2017):** $k = b/b_0$ small steps at $(\eta_0, b_0)$ equal one step at $(k\eta_0, kb_0)$ while holding $\eta/b$ (and excess loss $\frac{\eta\operatorname{tr}\boldsymbol{\Sigma}}{4b}$) constant.
- **Saturation past $b_{\text{crit}}$:** For $b \gg b_{\text{crit}}$, $\eta_{\text{opt}} \to 1/L$; linear scaling past $b_{\text{crit}}$ violates $\eta < 2/L$.
:::

::: {.col .fig}
@fig:ch09-opt-bs-linear-vs-sqrt
:::
:::
:::

::: {.slide title="Why Adam Uses Square-Root Scaling (η ∝ √b) Below b_crit"}
[Square-Root Scaling Rule for Adaptive Optimizers]{.kicker}

Why does **Adam / AdamW** require **square-root scaling** $\eta(b) = \sqrt{b/b_0}\,\eta_0$ instead of linear scaling in the noise-dominated regime (Malladi et al., 2022)?

- Consider a coordinate whose minibatch gradient has true mean $\bar{g}$ and sampling noise $z\,\frac{\sigma}{\sqrt{b}}$ ($z \sim \mathcal{N}(0, 1)$) with $\frac{\sigma}{\sqrt{b}} \gg |\bar{g}|$.
- **Adam's denominator already scales with $\sqrt{b}$:** Because $\sqrt{\hat{v}_t} \approx \sqrt{\bar{g}^2 + \sigma^2/b} \approx \frac{\sigma}{\sqrt{b}}$, dividing by $\sqrt{\hat{v}_t}$ automatically amplifies the signal drift by $\sqrt{b}$:
  $$\Delta x_t \approx -\eta\,\frac{\bar{g} + z\,\sigma/\sqrt{b}}{\sigma/\sqrt{b}} = \underbrace{-\eta\,\frac{\sqrt{b}}{\sigma}\,\bar{g}}_{\text{Deterministic drift}} \;-\; \underbrace{\eta\,z}_{\text{Unit-variance step noise}}$$
- **Matching $k = b/b_0$ small steps in $1$ large step:** Over $k$ small steps at $(\eta_0, b_0)$, cumulative drift is $k \cdot \eta_0\frac{\sqrt{b_0}}{\sigma}\bar{g}$ and cumulative noise variance is $k\,\eta_0^2$. A single step at batch size $b = k b_0$ matches **both** the cumulative drift and cumulative variance when:
  $$\eta(b) = \sqrt{k}\,\eta_0 = \sqrt{\frac{b}{b_0}}\;\eta_0$$
:::

::: {.slide title="Empirical Step-to-Target Scaling on TinyLM"}
[Language Model Sweep]{.kicker}

::: {.cols .vc}
::: {.col}
- Training `TinyLM` with Adam ($\eta = 0.003\sqrt{b/64}$) to a held-out validation loss of $1.9$ nats across $b \in \{4, 16, 64, 256\}$ sequences:
  - **$b = 4 \to 16$ ($4\times$):** Steps drop about **$3\times$** ($\approx 4{,}000 \to 1{,}200$), closely tracking the dashed perfect-scaling line ($S \propto 1/b$).
  - **$b = 64 \to 256$ ($4\times$):** Steps drop by only about **$2\times$** ($\approx 430 \to 215$), doubling the total sequences processed ($\approx 27{,}000 \to 55{,}000$) as $b$ crosses $b_{\text{crit}} \sim 100$.
:::

::: {.col .fig}
@!batch-size-the-language-model
:::
:::
:::

::: {.slide title="Empirical Step-to-Target Scaling on FashionCNN"}
[Image Classifier Sweep]{.kicker}

::: {.cols .vc}
::: {.col}
- Training `FashionCNN` with Adam to loss $0.35$ across $b \in \{8, 32, 128, 512, 2048\}$ images:
  - **$b = 8 \to 32 \to 128$:** Near-linear step reductions (from $2{,}300\text{--}3{,}000$ steps to about $700$ and then about $240$) with slowly rising total example cost ($\sim 19{,}000\text{--}32{,}000$ images).
  - **$b = 512 \to 2{,}048$ ($4\times$):** Saves only about a third of the steps ($\approx 120 \to 80$) while nearly tripling the data bill to $163{,}840$ images.
:::

::: {.col .fig}
@!batch-size-the-cnn
:::
:::
:::

::: {.slide title="Fitting S_min and b_crit by Least Squares in 1/b"}
[Extracting the Critical Batch Size]{.kicker}

::: {.cols .vc}
::: {.col}
- Because $S(b) = S_{\min}\!\left(1 + \frac{b_{\text{crit}}}{b}\right) = S_{\min} + (S_{\min}b_{\text{crit}})\frac{1}{b}$ is linear in $1/b$, weighted linear regression extracts both asymptotes directly from the step counts:
  - **Intercept:** Minimum full-batch step floor $S_{\min}$.
  - **Slope / Intercept:** Empirical critical batch size $b_{\text{crit}}$.
- The fitted values ($b_{\text{crit}} \sim 80\text{--}110$ sequences on `TinyLM` and $b_{\text{crit}} \sim 200\text{--}350$ images on `FashionCNN`) match the order of magnitude of our two-batch gradient-noise estimator $b_{\text{noise}}$.
:::

::: {.col .fig}
@!batch-size-the-critical-batch-size-1
:::
:::
:::

::: {.slide title="Collapse onto the Universal Normalized Pareto Curve"}
[Steps vs. Examples Frontier]{.kicker}

::: {.cols .vc}
::: {.col}
- Eliminating $b / b_{\text{crit}}$ between $\frac{S(b)}{S_{\min}} = 1 + \frac{b_{\text{crit}}}{b}$ and $\frac{E(b)}{E_{\min}} = 1 + \frac{b}{b_{\text{crit}}}$ (where $E_{\min} = b_{\text{crit}}S_{\min}$) yields an architecture-independent hyperbola:
  $$\left(\frac{E}{E_{\min}} - 1\right)\left(\frac{S}{S_{\min}} - 1\right) = 1$$
- Rescaling `TinyLM` and `FashionCNN` by their fitted $(S_{\min}, E_{\min})$ collapses both models onto this single curve:
  - **Upper-left arm ($b \ll b_{\text{crit}}$):** Data-efficient ($E \approx E_{\min}$), many serial steps.
  - **Knee ($b = b_{\text{crit}}$):** $(2E_{\min}, 2S_{\min})$.
  - **Lower-right arm ($b \gg b_{\text{crit}}$):** Step count saturates ($S \approx S_{\min}$) while data cost explodes.
:::

::: {.col .fig}
@!batch-size-the-bill-in-examples
:::
:::
:::

::: {.slide title="Verifying the Linear Scaling Rule (η ∝ b) for SGD"}
[SGD with Momentum on FashionCNN]{.kicker}

::: {.cols .vc}
::: {.col}
- At a fixed data budget of $E = 12{,}800$ images ($1/5$ epoch), we sweep SGD with momentum ($\beta = 0.9$) across a factor-of-$2$ learning-rate grid at $b = 8$ ($1{,}600$ steps) and $b = 64$ ($200$ steps):
  - Increasing the batch size by **$8\times$ ($8 \to 64$)** shifts the U-shaped loss curve and its optimal learning rate rightward by **$4\text{--}8\times$** ($0.0125 \to 0.05\text{--}0.10$).
  - Leaving $\eta$ unscaled at $0.0125$ when moving to $b = 64$ severely under-budgets the $200$-step run.
:::

::: {.col .fig}
@!batch-size-learning-rate-rules-2
:::
:::
:::

::: {.slide title="Verifying the Square-Root Rule (η ∝ √b) for Adam"}
[Adam on FashionCNN Across a 64× Batch Increase]{.kicker}

::: {.cols .vc}
::: {.col}
- At the same $12{,}800$-image budget, we increase the batch size by **$64\times$ ($b = 2 \to 128$)** under Adam across a $13$-point factor-of-$2$ grid:
  - **No scaling ($1\times$):** $\eta$ is $4\text{--}8\times$ too small at $b = 128$, losing roughly $0.1$ nats.
  - **Square-root rule ($\sqrt{64} = 8\times = 2^3$, $+3$ grid steps):** Lands at the empirical optimum ($\eta = 0.0064$) or within one grid step of it.
  - **Linear rule ($64\times = 2^6$, $+6$ grid steps):** Overshoots onto the unstable right wall: the loss is the worst of the three, and at this rate or one grid step above it the loss stays at $\log 10 \approx 2.3$, so the network learns nothing.
:::

::: {.col .fig .narrow}
@!batch-size-learning-rate-rules-3
:::
:::
:::

::: {.slide title="Dynamic Batch Size Ramps and Practical Selection Recipe"}
[Engineering Playbook]{.kicker}

::: {.cols .vc}
::: {.col}
- **Why ramp $b$ over training?** Because $b_{\text{noise}}$ can grow $10\text{--}100\times$ from step 0 to mid-training, frontier runs ramp $b$ up dynamically (e.g., Llama 3: $4\text{M} \to 16\text{M}$ tokens).
- **Four-step selection protocol:**
  1. Set $b \ge b_{\text{sat}}$ so GPU tensor cores saturate.
  2. Measure post-warmup $b_{\text{noise}}$ at step $300\text{--}500$.
  3. Choose $b \lesssim 0.3\,b_{\text{crit}}$ (compute-bound) or $b \approx b_{\text{crit}}$ (wall-clock bound).
  4. Scale $\eta \propto b$ (SGD) or $\eta \propto \sqrt{b}$ (AdamW) with linear warmup.
:::

::: {.col .fig .big}
@fig:ch09-opt-bs-ramp-playbook
:::
:::
:::

::: {.slide title="Concept Check: Two-Batch Estimator and Scaling Rules"}
[Check Your Understanding]{.kicker}

算出每个批量大小场景下的定量预测：

1. **Two-batch estimator:** At step $500$, measuring mean squared gradient norms at $b_{\text{s}} = 10$ and $b_{\text{l}} = 100$ gives $N_{10} = 1.0$ and $N_{100} = 0.19$. What are $\operatorname{tr}\boldsymbol{\Sigma}$, $\|\nabla f\|^2$, and $b_{\text{noise}}$?
2. **Adding GPUs near $b_{\text{crit}}$:** `TinyLM` trains with AdamW at $b = 64$ and $\eta = 3 \times 10^{-3}$ where $b_{\text{crit}} = 100$. If you double the batch size to $b = 128$ across two GPUs, what learning rate does the square-root rule recommend, by what factor does the step count $S(b)$ fall, and by what factor does total data $E(b)$ increase?
3. **Why warmup is mandatory at large $b$:** If $b_{\text{crit}} = 256$ in mid-training, why can't we apply the $\sqrt{256/16} = 4\times$ scaled-up learning rate at step $t = 1$ without warmup?

::: {.d2l-note .fragment .fade-up}
**Answers:**

1. $\operatorname{tr}\boldsymbol{\Sigma} = \frac{1.0 - 0.19}{1/10 - 1/100} = \frac{0.81}{0.09} =$ **$9.0$**; $\|\nabla f\|^2 = 0.19 - \frac{9.0}{100} =$ **$0.10$**; and **$b_{\text{noise}} = \frac{9.0}{0.10} = 90$**.
2. Square-root scaling gives **$\eta = \sqrt{2} \times 3 \times 10^{-3} \approx 4.24 \times 10^{-3}$**. Step count drops by $\frac{1 + 100/64}{1 + 100/128} = \frac{2.5625}{1.78125} \approx$ **$1.44\times$** (taking $69\%$ of wall-clock time across 2 GPUs), while total data processed rises by $\frac{1 + 128/100}{1 + 64/100} = \frac{2.28}{1.64} \approx$ **$1.39\times$ ($+39\%$ data)**.
3. At step $t = 0$, $b_{\text{noise}}(0) \approx 2 \ll 256$, so $b = 256$ is initially deep in the curvature-dominated regime ($b \gg b_{\text{noise}}(0)$) where a $4\times$ scaled-up learning rate exceeds the initial stability ceiling.
:::
:::

::: {.slide title="Summary: Gradient-Noise Scale and Critical Batch Size"}
[Key Takeaways]{.kicker}

| Quantity / Law | Mathematical Formula | Regime / Scaling Behavior | Practical Implication |
| :--- | :--- | :--- | :--- |
| **Minibatch Squared Norm** | $\mathbb{E}\|\hat{\mathbf{g}}_b\|^2 = \|\nabla f\|^2 + \frac{\operatorname{tr}\boldsymbol{\Sigma}}{b}$ | Signal power $+\; 1/b$ noise power | Allows estimating $\operatorname{tr}\boldsymbol{\Sigma}$ and $\|\nabla f\|^2$ from two batch sizes $b_{\text{s}} < b_{\text{l}}$ |
| **Gradient-Noise Scale** | $b_{\text{noise}} = \frac{\operatorname{tr}\boldsymbol{\Sigma}}{\|\nabla f\|^2}$ | Can grow $10\text{--}100\times$ during training as $\|\nabla f\|^2$ drops | Hessian-free predictor of the critical batch size $b_{\text{crit}}$ |
| **Step–Data Pareto Curve** | $\frac{S(b)}{S_{\min}} = 1 + \frac{b_{\text{crit}}}{b},\; \frac{E(b)}{E_{\min}} = 1 + \frac{b}{b_{\text{crit}}}$ | Universal hyperbola $(E/E_{\min}-1)(S/S_{\min}-1) = 1$ | At $b = b_{\text{crit}}$, $S = 2S_{\min}$ and $E = 2E_{\min}$; diminishing returns above $b_{\text{crit}}$ |
| **SGD LR Scaling** | $\eta(b) = \frac{b}{b_0}\,\eta_0$ ($b \ll b_{\text{crit}}$) | Linear growth up to $b_{\text{crit}}$, then saturates at $1/L$ | Matches $k$ small steps to $1$ large step at constant noise floor $\eta/b$ |
| **AdamW LR Scaling** | $\eta(b) = \sqrt{\frac{b}{b_0}}\,\eta_0$ ($b \ll b_{\text{crit}}$) | Square-root growth because $\sqrt{\hat{v}_t} \approx \sigma/\sqrt{b}$ supplies $\sqrt{b}$ | Pair with linear warmup (or batch-size ramp) to handle small initial $b_{\text{noise}}(0)$ |
:::

