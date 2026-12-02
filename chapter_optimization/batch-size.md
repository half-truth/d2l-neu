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

::: {.slide title="训练中 b_noise 在 TinyLM 上的增长"}
[噪声尺度的动态演化]{.kicker}

::: {.cols .vc}
::: {.col}
- 在 `TinyLM`（$b_{\text{s}} = 8, b_{\text{l}} = 256$ 序列）上，测量 Adam（$\eta = 3 \times 10^{-3}$）$500$ 步前后的 `noise_scale`：
  - **初始化时（第 0 步）：** $b_{\text{noise}} \approx 2$ 序列。因为每个未训练窗口都要求同样的全局字节频移，相干信号 $\|\nabla f\|^2$ 非常大。
  - **500 步之后：** 当 $\|\nabla f\|^2$ 下降而序列间分歧 $\operatorname{tr}\boldsymbol{\Sigma}$ 持续存在时，$b_{\text{noise}}$ 增长 **$>30\times$，达 $\sim 50\text{--}150$ 序列**。
:::

::: {.col .fig}
@!batch-size-a-two-batch-estimator-4
:::
:::
:::

::: {.slide title="噪声下的最优步长与单步进展"}
[含噪声的下降界]{.kicker}

::: {.cols .vc}
::: {.col}
- **带噪声的 $L$-光滑下降界：**
  $$\mathbb{E}[f(\mathbf{x} - \eta\hat{\mathbf{g}}_b)] - f(\mathbf{x}) \le -\eta\|\nabla f\|^2 + \frac{L}{2}\eta^2\|\nabla f\|^2\Big(1 + \frac{b_{\text{noise}}}{b}\Big)$$
- **最优步长与单步下降量：**
  $$\eta_{\text{opt}}(b) = \frac{1}{L\,(1 + b_{\text{noise}}/b)}, \quad \Delta f_{\text{opt}}(b) = \frac{\|\nabla f\|^2}{2L\,(1 + b_{\text{noise}}/b)}$$
- 在 $b = b_{\text{noise}}$ 处，$\eta_{\text{opt}}$ 与 $\Delta f_{\text{opt}}$ 都恰好等于全批（$b \to \infty$）取值的**一半**。
:::

::: {.col .fig}
@fig:ch09-opt-bs-noisy-descent
:::
:::
:::

::: {.slide title="步数–数据量帕累托前沿与临界批量大小"}
[通用权衡定律]{.kicker}

::: {.cols .vc}
::: {.col}
- **步数 $S(b)$ 与样本数 $E(b) = b\,S(b)$（$E_{\min} = b_{\text{crit}}S_{\min}$）：**
  $$\frac{S(b)}{S_{\min}} = 1 + \frac{b_{\text{crit}}}{b}, \qquad \frac{E(b)}{E_{\min}} = 1 + \frac{b}{b_{\text{crit}}}$$
- **小批量（$b = 0.1\,b_{\text{crit}}$）：** $11\,S_{\min}$ 步，仅需 $1.10\,E_{\min}$ 数据。
- **临界拐点（$b = b_{\text{crit}}$）：** 平衡点——**$2\,S_{\min}$ 步与 $2\,E_{\min}$ 数据**。
- **超大批量（$b = 10\,b_{\text{crit}}$）：** 相比 $b_{\text{crit}}$ 只省下 $<50\%$ 的步数，数据开销却是 $5.5\times$（$11\,E_{\min}$）。
:::

::: {.col .fig}
@fig:ch09-opt-bs-pareto-regimes
:::
:::
:::

::: {.slide title="SGD 为何在 b_crit 以下用线性学习率缩放（η ∝ b）"}
[非自适应优化器的线性缩放规则]{.kicker}

::: {.cols .vc}
::: {.col}
- **小批量极限（$b \ll b_{\text{noise}}$）：**
  $$\eta_{\text{opt}}(b) = \frac{1}{L\,(1 + b_{\text{noise}}/b)} \approx \frac{b}{L\,b_{\text{noise}}} \implies \eta(b) = \frac{b}{b_0}\eta_0$$
- **轨迹与噪声底的等价（Goyal et al., 2017）：** 在 $(\eta_0, b_0)$ 下走 $k = b/b_0$ 个小步，等价于在 $(k\eta_0, kb_0)$ 下走一步，同时保持 $\eta/b$（以及超额损失 $\frac{\eta\operatorname{tr}\boldsymbol{\Sigma}}{4b}$）不变。
- **越过 $b_{\text{crit}}$ 后的饱和：** 当 $b \gg b_{\text{crit}}$ 时，$\eta_{\text{opt}} \to 1/L$；越过 $b_{\text{crit}}$ 继续线性缩放会违反 $\eta < 2/L$。
:::

::: {.col .fig}
@fig:ch09-opt-bs-linear-vs-sqrt
:::
:::
:::

::: {.slide title="Adam 为何在 b_crit 以下用平方根缩放（η ∝ √b）"}
[自适应优化器的平方根缩放规则]{.kicker}

在噪声主导区（Malladi et al., 2022），为什么 **Adam / AdamW** 要求**平方根缩放** $\eta(b) = \sqrt{b/b_0}\,\eta_0$ 而不是线性缩放？

- 考虑一个坐标，其小批量梯度具有真实均值 $\bar{g}$ 和采样噪声 $z\,\frac{\sigma}{\sqrt{b}}$（$z \sim \mathcal{N}(0, 1)$），且 $\frac{\sigma}{\sqrt{b}} \gg |\bar{g}|$。
- **Adam 的分母已经随 $\sqrt{b}$ 缩放：** 由于 $\sqrt{\hat{v}_t} \approx \sqrt{\bar{g}^2 + \sigma^2/b} \approx \frac{\sigma}{\sqrt{b}}$，除以 $\sqrt{\hat{v}_t}$ 会自动把信号漂移放大 $\sqrt{b}$ 倍：
  $$\Delta x_t \approx -\eta\,\frac{\bar{g} + z\,\sigma/\sqrt{b}}{\sigma/\sqrt{b}} = \underbrace{-\eta\,\frac{\sqrt{b}}{\sigma}\,\bar{g}}_{\text{Deterministic drift}} \;-\; \underbrace{\eta\,z}_{\text{Unit-variance step noise}}$$
- **$k = b/b_0$ 个小步匹配 $1$ 个大步：** 在 $(\eta_0, b_0)$ 下经过 $k$ 个小步，累计漂移为 $k \cdot \eta_0\frac{\sqrt{b_0}}{\sigma}\bar{g}$，累计噪声方差为 $k\,\eta_0^2$。当批量大小 $b = k b_0$ 时，单步要**同时**匹配累计漂移与累计方差，需要：
  $$\eta(b) = \sqrt{k}\,\eta_0 = \sqrt{\frac{b}{b_0}}\;\eta_0$$
:::

::: {.slide title="TinyLM 上步数到目标的经验缩放"}
[语言模型扫描]{.kicker}

::: {.cols .vc}
::: {.col}
- 用 Adam 训练 `TinyLM`（$\eta = 0.003\sqrt{b/64}$），在 $b \in \{4, 16, 64, 256\}$ 序列下训练到留出验证损失 $1.9$ nats：
  - **$b = 4 \to 16$（$4\times$）：** 步数约下降 **$3\times$**（$\approx 4{,}000 \to 1{,}200$），紧贴虚线的完美缩放线（$S \propto 1/b$）。
  - **$b = 64 \to 256$（$4\times$）：** 步数只下降约 **$2\times$**（$\approx 430 \to 215$），总处理序列数翻倍（$\approx 27{,}000 \to 55{,}000$），此时 $b$ 越过了 $b_{\text{crit}} \sim 100$。
:::

::: {.col .fig}
@!batch-size-the-language-model
:::
:::
:::

::: {.slide title="FashionCNN 上步数到目标的经验缩放"}
[图像分类器扫描]{.kicker}

::: {.cols .vc}
::: {.col}
- 用 Adam 训练 `FashionCNN`，在 $b \in \{8, 32, 128, 512, 2048\}$ 张图像下训练到损失 $0.35$：
  - **$b = 8 \to 32 \to 128$：** 步数近乎线性地减少（从 $2{,}300\text{--}3{,}000$ 步降到约 $700$ 步、再降到约 $240$ 步），总样本开销缓慢上升（$\sim 19{,}000\text{--}32{,}000$ 张图像）。
  - **$b = 512 \to 2{,}048$（$4\times$）：** 只省下约三分之一的步数（$\approx 120 \to 80$），而数据开销几乎增至三倍，达到 $163{,}840$ 张图像。
:::

::: {.col .fig}
@!batch-size-the-cnn
:::
:::
:::

::: {.slide title="在 1/b 上用最小二乘拟合 S_min 与 b_crit"}
[提取临界批量大小]{.kicker}

::: {.cols .vc}
::: {.col}
- 由于 $S(b) = S_{\min}\!\left(1 + \frac{b_{\text{crit}}}{b}\right) = S_{\min} + (S_{\min}b_{\text{crit}})\frac{1}{b}$ 在 $1/b$ 下是线性的，加权线性回归可以直接从步数中提取两条渐近线：
  - **截距：** 全批步数下限的最小值 $S_{\min}$。
  - **斜率 / 截距：** 经验临界批量大小 $b_{\text{crit}}$。
- 拟合值（`TinyLM` 上 $b_{\text{crit}} \sim 80\text{--}110$ 序列，`FashionCNN` 上 $b_{\text{crit}} \sim 200\text{--}350$ 图像）与我们的两批梯度噪声估计器 $b_{\text{noise}}$ 在数量级上一致。
:::

::: {.col .fig}
@!batch-size-the-critical-batch-size-1
:::
:::
:::

::: {.slide title="坍缩到统一的归一化帕累托曲线"}
[步数与数据量的前沿]{.kicker}

::: {.cols .vc}
::: {.col}
- 在 $\frac{S(b)}{S_{\min}} = 1 + \frac{b_{\text{crit}}}{b}$ 与 $\frac{E(b)}{E_{\min}} = 1 + \frac{b}{b_{\text{crit}}}$ 之间消去 $b / b_{\text{crit}}$（其中 $E_{\min} = b_{\text{crit}}S_{\min}$），得到一条与架构无关的双曲线：
  $$\left(\frac{E}{E_{\min}} - 1\right)\left(\frac{S}{S_{\min}} - 1\right) = 1$$
- 用拟合得到的 $(S_{\min}, E_{\min})$ 对 `TinyLM` 和 `FashionCNN` 重标度后，两个模型都坍缩到这条单一曲线上：
  - **左上臂（$b \ll b_{\text{crit}}$）：** 数据高效（$E \approx E_{\min}$），串行步数很多。
  - **膝点（$b = b_{\text{crit}}$）：** $(2E_{\min}, 2S_{\min})$。
  - **右下臂（$b \gg b_{\text{crit}}$）：** 步数饱和（$S \approx S_{\min}$），而数据开销爆炸式增长。
:::

::: {.col .fig}
@!batch-size-the-bill-in-examples
:::
:::
:::

::: {.slide title="验证 SGD 的线性缩放规则（η ∝ b）"}
[带动量的 SGD 在 FashionCNN 上]{.kicker}

::: {.cols .vc}
::: {.col}
- 在固定的数据预算 $E = 12{,}800$ 张图像（$1/5$ 轮）下，我们在 $b = 8$（$1{,}600$ 步）和 $b = 64$（$200$ 步）处，对带动量的 SGD（$\beta = 0.9$）扫过一个步长为 $2$ 倍的学习率网格：
  - 将批量大小增大 **$8\times$（$8 \to 64$）** 会使 U 形损失曲线及其最优学习率右移 **$4\text{--}8\times$**（$0.0125 \to 0.05\text{--}0.10$）。
  - 换到 $b = 64$ 时若把 $\eta$ 保持在 $0.0125$ 不缩放，会严重低估 $200$ 步训练所需的量。
:::

::: {.col .fig}
@!batch-size-learning-rate-rules-2
:::
:::
:::

::: {.slide title="验证 Adam 的平方根规则（η ∝ √b）"}
[Adam 在批量增大 64× 的 FashionCNN 上]{.kicker}

::: {.cols .vc}
::: {.col}
- 在同样的 $12{,}800$ 张图像预算下，我们在 Adam 下将批量大小增大 **$64\times$（$b = 2 \to 128$）**，扫过一个 $13$ 点、步长为 $2$ 倍的学习率网格：
  - **不缩放（$1\times$）：** 在 $b = 128$ 处 $\eta$ 小了 $4\text{--}8\times$，损失约 $0.1$ nats。
  - **平方根规则（$\sqrt{64} = 8\times = 2^3$，$+3$ 格）：** 落在经验最优点（$\eta = 0.0064$）或与其相差一格之内。
  - **线性规则（$64\times = 2^6$，$+6$ 格）：** 过冲到不稳定的右墙：三者中损失最差，且在这个学习率或再高一格处，损失一直停在 $\log 10 \approx 2.3$，网络什么也学不到。
:::

::: {.col .fig .narrow}
@!batch-size-learning-rate-rules-3
:::
:::
:::

::: {.slide title="动态批量大小爬坡与实用选择配方"}
[工程实战手册]{.kicker}

::: {.cols .vc}
::: {.col}
- **为什么要在训练中爬升 $b$？** 因为 $b_{\text{noise}}$ 从第 0 步到训练中期可以增长 $10\text{--}100\times$，前沿的大规模训练会动态上调 $b$（例如 Llama 3：$4\text{M} \to 16\text{M}$ token）。
- **四步选择流程：**
  1. 设 $b \ge b_{\text{sat}}$，让 GPU 张量核心饱和。
  2. 在步 $300\text{--}500$ 处测量预热后的 $b_{\text{noise}}$。
  3. 选择 $b \lesssim 0.3\,b_{\text{crit}}$（算力受限）或 $b \approx b_{\text{crit}}$（墙钟时间受限）。
  4. 按 $\eta \propto b$（SGD）或 $\eta \propto \sqrt{b}$（AdamW）缩放学习率，并配合线性预热。
:::

::: {.col .fig .big}
@fig:ch09-opt-bs-ramp-playbook
:::
:::
:::

::: {.slide title="概念检验：两批估计器与缩放规则"}
[检验你的理解]{.kicker}

算出每个批量大小场景下的定量预测：

1. **两批估计器：** 在步 $500$ 处，测得 $b_{\text{s}} = 10$ 和 $b_{\text{l}} = 100$ 下的平均平方梯度范数为 $N_{10} = 1.0$ 和 $N_{100} = 0.19$。$\operatorname{tr}\boldsymbol{\Sigma}$、$\|\nabla f\|^2$ 和 $b_{\text{noise}}$ 各是多少？
2. **在 $b_{\text{crit}}$ 附近增加 GPU：** `TinyLM` 以 AdamW 在 $b = 64$、$\eta = 3 \times 10^{-3}$ 下训练，其中 $b_{\text{crit}} = 100$。如果跨两块 GPU 把批量大小翻倍到 $b = 128$，平方根规则建议用什么学习率？步数 $S(b)$ 下降为原来的多少分之一？总数据量 $E(b)$ 增加为原来的多少倍？
3. **为什么大 $b$ 下预热必不可少：** 若训练中期 $b_{\text{crit}} = 256$，为什么不能在步 $t = 1$ 就直接使用放大 $\sqrt{256/16} = 4\times$ 的学习率而不加预热？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. $\operatorname{tr}\boldsymbol{\Sigma} = \frac{1.0 - 0.19}{1/10 - 1/100} = \frac{0.81}{0.09} =$ **$9.0$**；$\|\nabla f\|^2 = 0.19 - \frac{9.0}{100} =$ **$0.10$**；以及 **$b_{\text{noise}} = \frac{9.0}{0.10} = 90$**。
2. 平方根缩放给出 **$\eta = \sqrt{2} \times 3 \times 10^{-3} \approx 4.24 \times 10^{-3}$**。步数下降为 $\frac{1 + 100/64}{1 + 100/128} = \frac{2.5625}{1.78125} \approx$ **$1.44\times$**（在 2 块 GPU 上占 $69\%$ 的实际耗时），而处理的总数据量上升为 $\frac{1 + 128/100}{1 + 64/100} = \frac{2.28}{1.64} \approx$ **$1.39\times$（数据 $+39\%$）**。
3. 在步 $t = 0$ 时，$b_{\text{noise}}(0) \approx 2 \ll 256$，因此 $b = 256$ 起初深陷曲率主导区（$b \gg b_{\text{noise}}(0)$），此时放大 $4\times$ 的学习率已超过初始稳定性上限。
:::
:::

::: {.slide title="小结：梯度噪声尺度与临界批量大小"}
[要点回顾]{.kicker}

| 量 / 定律 | 数学公式 | 区制 / 缩放行为 | 实践含义 |
| :--- | :--- | :--- | :--- |
| **小批量平方范数** | $\mathbb{E}\|\hat{\mathbf{g}}_b\|^2 = \|\nabla f\|^2 + \frac{\operatorname{tr}\boldsymbol{\Sigma}}{b}$ | 信号功率 $+\; 1/b$ 噪声功率 | 允许从两个批量大小 $b_{\text{s}} < b_{\text{l}}$ 估计 $\operatorname{tr}\boldsymbol{\Sigma}$ 与 $\|\nabla f\|^2$ |
| **梯度噪声尺度** | $b_{\text{noise}} = \frac{\operatorname{tr}\boldsymbol{\Sigma}}{\|\nabla f\|^2}$ | 训练过程中可增长 $10\text{--}100\times$，同时 $\|\nabla f\|^2$ 下降 | 无需 Hessian 即可预测临界批量大小 $b_{\text{crit}}$ |
| **步数–数据量帕累托曲线** | $\frac{S(b)}{S_{\min}} = 1 + \frac{b_{\text{crit}}}{b},\; \frac{E(b)}{E_{\min}} = 1 + \frac{b}{b_{\text{crit}}}$ | 通用双曲线 $(E/E_{\min}-1)(S/S_{\min}-1) = 1$ | 在 $b = b_{\text{crit}}$ 处，$S = 2S_{\min}$ 且 $E = 2E_{\min}$；超过 $b_{\text{crit}}$ 后收益递减 |
| **SGD 学习率缩放** | $\eta(b) = \frac{b}{b_0}\,\eta_0$ ($b \ll b_{\text{crit}}$) | 线性增长直至 $b_{\text{crit}}$，随后在 $1/L$ 处饱和 | 在噪声底 $\eta/b$ 恒定的条件下，把 $k$ 个小步等价为 $1$ 个大步 |
| **AdamW 学习率缩放** | $\eta(b) = \sqrt{\frac{b}{b_0}}\,\eta_0$ ($b \ll b_{\text{crit}}$) | 平方根增长，因为 $\sqrt{\hat{v}_t} \approx \sigma/\sqrt{b}$ 自带 $\sqrt{b}$ | 与线性预热（或批量大小爬坡）搭配，以应对较小的初始 $b_{\text{noise}}(0)$ |
:::

